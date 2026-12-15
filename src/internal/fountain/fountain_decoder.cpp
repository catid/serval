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
    // Unified K-slot physical payload pool (4 planes * K * row_stride = ~1.004x block size).
    // Strictly read-only during decode() (supports repeated decode() calls cleanly).
    // Allocated in stateful reset(); left nullptr in zero-copy borrowed decode_block().
    uint8_t* pool_plane[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* src_slot = nullptr;       // [K]: physical pool row in [0, K) for present sources
    uint32_t* rep_phys_slot = nullptr;  // [K]: physical pool row in [0, K), or kNoPhysSlot
    uint32_t* phys_heap = nullptr;      // [K]: max-heap of logical repair indices with resident payload
    uint32_t* phys_heap_pos = nullptr;  // [K]: position in phys_heap, or kNoPhysSlot
    uint32_t phys_count = 0u;           // number of repairs currently holding a physical slot
    uint32_t pool_used = 0u;            // physical slots assigned so far (0..K)
    bool phys_heap_built = false;       // lazy O(n) build on first physical eviction/lookup

    uint8_t* src_present = nullptr;

    // Logical repair set (<= K entries) — preserves exact admission, dedup, counter & tier semantics.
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

    // Live Workspace byte span owned by this initialized decoder (strict aliasing checks in
    // read-only const methods such as verify_extra_packet()).
    const uint8_t* live_ws_begin = nullptr;
    size_t live_ws_bytes = 0u;

    uint32_t k = 0u;
    uint32_t domain_t = 0u;
    uint32_t log_t = 0u;
    size_t packet_bytes = 0u;
    size_t plane_bytes = 0u;
    size_t simd_bytes = 0u;
    size_t row_stride = 0u;
    bool planes_populated = true;
};

struct BlockRange {
    uint32_t blk = 0u;
    uint32_t start_idx = 0u;
    uint32_t count = 0u;
};

enum class PlanScalarKind : uint8_t {
    ZeroLoss = 0u,
    DirectE1,
    DirectGeneral,
    Residual,
    CompleteBlock,
    RaggedDyadic,
    Midpoint2Way,
    SwapRatioBC,
};

struct FountainDecodePlanState {
    uint32_t k = 0u;
    uint32_t domain_t = 0u;
    uint32_t log_t = 0u;
    uint32_t input_packet_count = 0u;
    uint32_t num_sys = 0u;
    uint32_t e0 = 0u;
    uint32_t total_blocks = 0u;
    uint32_t num_dense_blocks = 0u;
    uint32_t k_s = 0u;
    uint32_t max_coord = 0u;
    Tier active_tier = Tier::Tier8;
    FountainDecodeRegime regime = FountainDecodeRegime::None;
    PlanScalarKind scalar_kind = PlanScalarKind::ZeroLoss;
    FountainConfig cfg{};

    // Persistent Workspace byte span occupied by this plan (enforces strict aliasing checks
    // in lock-free concurrent decode_stripe() calls).
    const uint8_t* plan_ws_begin = nullptr;
    size_t plan_ws_bytes = 0u;

    // Canonical coordinate / input-index tables (all carved from persistent `ws`, immutable):
    //   input_flags[i]: bit 0 = is_src_or_t1, bit 1 = is_repair
    uint8_t* src_present = nullptr;         // [K]
    uint32_t* src_input_idx = nullptr;      // [K], valid for src_present[m] != 0
    uint32_t* S0 = nullptr;                 // [num_sys]
    uint32_t* L0 = nullptr;                 // [e0]
    uint32_t* sel_coords = nullptr;         // [e0]
    uint32_t* sel_slots = nullptr;          // [e0] = {0, 1, ..., e0-1}
    uint32_t* sel_rep_input_idx = nullptr;  // [e0], index into caller packet_ptrs[]
    uint8_t* input_flags = nullptr;         // [input_packet_count]
    BlockRange* all_blocks = nullptr;       // [total_blocks]
    BlockRange* dense_blocks = nullptr;     // [num_dense_blocks]
    uint32_t* sparse_indices = nullptr;     // [k_s]

    // Pointer to PlanScalars<uint8_t / uint16_t / uint32_t> matching `active_tier`.
    void* scalars = nullptr;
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
//   6 = regb_block_wave_calls
//   7 = midpoint_bypass_calls
//   8 = midpoint_fallback_calls
//   9 = swap_ratio_c2_calls
//  10 = fuse_pure_c2_calls
//  11 = last_sparse_slabs
//  12 = last_sparse_first_w
//  13 = last_sparse_last_w
//  14 = phys_heap_build_calls
//  15 = midpoint_par_scalar_calls
//  16 = last_sparse_tasks
//  17 = regb_fused_4b_calls
//  18 = last_compact_w_slab
//  19 = last_compact_plane_stagger
//  20 = last_compact_chunks
//  21 = regb_fused_4b_upper_pruned_calls
//  22 = t32_dual_occ_pruned_calls
//  23 = t32_dual_occ_full_calls
//  24 = last_bypass_tile_cap
//  25 = last_bypass_eff_threads
//  26 = last_bypass_dual_packed
//  27 = direct_packed_calls
//  28 = direct_packed_fallback_calls
static constexpr uint32_t kDiagRegbFftTargets = 0u;
static constexpr uint32_t kDiagRegbFullFft = 1u;
static constexpr uint32_t kDiagRegbCompact = 2u;
static constexpr uint32_t kDiagRegbFullStride = 3u;
static constexpr uint32_t kDiagResidualLogDirect = 4u;
static constexpr uint32_t kDiagResidualTiledFallback = 5u;
static constexpr uint32_t kDiagRegbBlockWave = 6u;
static constexpr uint32_t kDiagMidpointBypass = 7u;
static constexpr uint32_t kDiagMidpointFallback = 8u;
static constexpr uint32_t kDiagSwapRatioC2 = 9u;
static constexpr uint32_t kDiagFusePureC2 = 10u;
static constexpr uint32_t kDiagLastSparseSlabs = 11u;
static constexpr uint32_t kDiagLastSparseFirstW = 12u;
static constexpr uint32_t kDiagLastSparseLastW = 13u;
static constexpr uint32_t kDiagPhysHeapBuild = 14u;
static constexpr uint32_t kDiagMidpointParScalar = 15u;
static constexpr uint32_t kDiagLastSparseTasks = 16u;
static constexpr uint32_t kDiagRegbFused4B = 17u;
static constexpr uint32_t kDiagLastCompactWSlab = 18u;
static constexpr uint32_t kDiagLastCompactPlaneStagger = 19u;
static constexpr uint32_t kDiagLastCompactChunks = 20u;
static constexpr uint32_t kDiagFused4BUpperPruned = 21u;
static constexpr uint32_t kDiagT32DualOccPruned = 22u;
static constexpr uint32_t kDiagT32DualOccFull = 23u;
static constexpr uint32_t kDiagLastBypassTileCap = 24u;
static constexpr uint32_t kDiagLastBypassEffThreads = 25u;
static constexpr uint32_t kDiagLastBypassDualPacked = 26u;
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
static constexpr uint32_t kDiagDirectPacked = 27u;
static constexpr uint32_t kDiagDirectPackedFallback = 28u;
static constexpr uint32_t kDiagFiberQuotient = 29u;
static constexpr uint32_t kDiagOnGridAdjoint = 30u;
static constexpr uint32_t kDiagUnsplitGrid = 31u;    // h=1 single-run aligned grid
static constexpr uint32_t kDiagUnsplitGridH2 = 32u;  // h=2 closed-form equal-2-run grid
static constexpr uint32_t kFountainDiagCounterCount = 33u;

static std::atomic<bool> g_fountain_diag_enabled{false};
static std::atomic<uint64_t> g_fountain_diag_counters[kFountainDiagCounterCount]{};
static std::atomic<size_t> g_test_residual_step3_cap_bytes{0u};
static std::atomic<size_t> g_test_cauchy_matmul_cap_bytes{0u};
static std::atomic<int> g_test_unsplit_grid_mode{0};

static inline void fountain_diag_inc(uint32_t id) noexcept {
    if (g_fountain_diag_enabled.load(std::memory_order_relaxed) &&
        id < kFountainDiagCounterCount) {
        g_fountain_diag_counters[id].fetch_add(1u, std::memory_order_relaxed);
    }
}

static inline void fountain_diag_set(uint32_t id, uint64_t val) noexcept {
    if (g_fountain_diag_enabled.load(std::memory_order_relaxed) &&
        id < kFountainDiagCounterCount) {
        g_fountain_diag_counters[id].store(val, std::memory_order_relaxed);
    }
}

[[nodiscard]] static inline size_t fountain_test_residual_step3_cap() noexcept {
    return g_test_residual_step3_cap_bytes.load(std::memory_order_relaxed);
}

[[nodiscard]] static inline size_t fountain_test_cauchy_matmul_cap() noexcept {
    return g_test_cauchy_matmul_cap_bytes.load(std::memory_order_relaxed);
}

[[nodiscard]] static inline int fountain_test_unsplit_grid_mode() noexcept {
    return g_test_unsplit_grid_mode.load(std::memory_order_relaxed);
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

void fountain_set_test_unsplit_grid_mode(int mode) noexcept {
    g_test_unsplit_grid_mode.store(mode, std::memory_order_relaxed);
}
#else
static constexpr uint32_t kDiagUnsplitGrid = 31u;
static constexpr uint32_t kDiagUnsplitGridH2 = 32u;
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#elif defined(_MSC_VER)
__forceinline
#endif
static inline void fountain_diag_inc(uint32_t) noexcept {}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#elif defined(_MSC_VER)
__forceinline
#endif
static inline void fountain_diag_set(uint32_t, uint64_t) noexcept {}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#elif defined(_MSC_VER)
__forceinline
#endif
static inline size_t fountain_test_residual_step3_cap() noexcept {
    return 0u;
}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#elif defined(_MSC_VER)
__forceinline
#endif
static inline size_t fountain_test_cauchy_matmul_cap() noexcept {
    return 0u;
}

[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#elif defined(_MSC_VER)
__forceinline
#endif
static inline int fountain_test_unsplit_grid_mode() noexcept {
    return 0;
}
#endif

}  // namespace detail

namespace {

// ============================================================================
// Overflow-Safe Size & Workspace Budget Helpers
// ============================================================================

inline constexpr size_t kMaxCauchyTileElems = 65536u;
inline constexpr uint32_t kMaxThreadsBudget = 128u;
inline constexpr size_t kMinParallelSlabAlign = kCacheLineBytes;
inline constexpr size_t kSparseMergeMaxTileBytes = 256u;
inline constexpr uint32_t kNoPhysSlot = 0xFFFFFFFFu;
inline constexpr uint32_t kMidpointMinLossPct = 65u;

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

[[nodiscard]] inline uint64_t add_sat_u64(uint64_t a, uint64_t b) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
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
    bool already_sorted = true;
    for (uint32_t i = 1u; i < n; ++i) {
        if (a[i - 1u].coord > a[i].coord) {
            already_sorted = false;
            break;
        }
    }
    if (already_sorted) {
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
inline void block_cost_min_heap_sift(BlockCostEntry* a,
                                     uint32_t start,
                                     uint32_t count,
                                     Less less) noexcept {
    uint32_t root = start;
    for (;;) {
        const uint32_t left = root * 2u + 1u;
        if (left >= count) {
            break;
        }
        uint32_t smallest = root;
        if (less(a[left], a[smallest])) {
            smallest = left;
        }
        const uint32_t right = left + 1u;
        if (right < count && less(a[right], a[smallest])) {
            smallest = right;
        }
        if (smallest == root) {
            break;
        }
        std::swap(a[root], a[smallest]);
        root = smallest;
    }
}

template <typename Less>
inline void make_block_cost_min_heap(BlockCostEntry* a, uint32_t n, Less less) noexcept {
    for (uint32_t start = n / 2u; start-- > 0u;) {
        block_cost_min_heap_sift(a, start, n, less);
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

// ISA- & subtree-occupancy-aware input IFFT promotion over a size-2^tree_log tree whose
// aligned occupancy sits in a[base_j .. base_j + tree_log] (a[base_j] = live leaves,
// a[base_j + j] = occupied 2^j-subtrees for j = 1..tree_log).
// Returns true iff memset + full fused IFFT beats input-pruned IFFT:
//   - GFNI (Avx512Gfni, Avx2Gfni): bfly_sum * 4  >= 3  * full_bfly (>= 75%)
//   - Non-GFNI SIMD:               bfly_sum * 20 >= 17 * full_bfly (>= 85%)
//   - Scalar (base_j == 0):        only when all 2^tree_log leaves are live (count == T)
//   - Scalar (base_j > 0, GF8):    when bfly_sum == full_bfly (100% upper-tree occupancy)
[[nodiscard]] inline bool promote_full_ifft_from_subtrees(const uint32_t a[25],
                                                          uint32_t base_j,
                                                          uint32_t tree_log,
                                                          IsaLevel isa) noexcept {
    if (tree_log == 0u || base_j + tree_log > 24u) {
        return true;
    }
    const uint32_t n_leaves = uint32_t{1u} << tree_log;
    if (a[base_j] == 0u) {
        return false;
    }
    if (a[base_j] >= n_leaves) {
        return true;
    }
    if (isa == IsaLevel::Scalar && base_j == 0u) {
        return false;
    }
    uint64_t bfly_sum = 0ull;
    for (uint32_t j = 1u; j <= tree_log; ++j) {
        bfly_sum += (uint64_t{1u} << (j - 1u)) * static_cast<uint64_t>(a[base_j + j]);
    }
    const uint64_t full_bfly =
        (uint64_t{1u} << (tree_log - 1u)) * static_cast<uint64_t>(tree_log);
    if (isa == IsaLevel::Scalar) {
        return bfly_sum >= full_bfly;
    }
    const bool is_gfni = (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx2Gfni);
    return is_gfni ? (bfly_sum * 4ull >= 3ull * full_bfly)
                   : (bfly_sum * 20ull >= 17ull * full_bfly);
}

[[nodiscard]] inline bool should_promote_full_ifft_by_occupancy(const uint32_t* sorted_vals,
                                                                uint32_t count,
                                                                uint32_t log_t,
                                                                IsaLevel isa) noexcept {
    if (log_t == 0u || count == 0u || sorted_vals == nullptr) {
        return false;
    }
    if (log_t > 24u) {
        return (static_cast<uint64_t>(count) * 4ull >= (uint64_t{1u} << log_t));
    }
    const uint32_t T = uint32_t{1u} << log_t;
    if (count >= T) {
        return true;
    }
    if (isa == IsaLevel::Scalar) {
        return false;
    }
    uint32_t a[25]{};
    count_aligned_subtrees(sorted_vals, count, T - 1u, log_t, a);
    return promote_full_ifft_from_subtrees(a, 0u, log_t, isa);
}

[[nodiscard]] inline uint64_t tier_full_mul_weight(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8:  return 1ull;
        case Tier::Tier16: return 3ull;
        case Tier::Tier32: return 9ull;
    }
    return 9ull;
}

// Shared output-pruned fft_targets density + 16-row leaf-occupancy gate (used identically by
// Regime B/C2 cost estimation and Regime B execution to avoid scattered-L0 regressions).
[[nodiscard]] inline bool should_use_fft_targets_regb(const uint32_t* L0,
                                                      uint32_t e0,
                                                      uint32_t log_t) noexcept {
    if (log_t == 0u || e0 == 0u) {
        return false;
    }
    const uint32_t T = uint32_t{1u} << log_t;
    if (e0 * 4u >= T) {
        return false;
    }
    if (log_t < 4u) {
        return true;
    }
    uint32_t a_l0[25]{};
    count_aligned_subtrees(L0, e0, T - 1u, log_t, a_l0);
    return (a_l0[4] * 4u <= (T >> 4u));
}

// Exact Theorem 1.0 shift-0 FFT cost for the bottom `num_stages` stages (0..num_stages-1)
// on a size-2^log_n domain (in GF8-mul-equivalent pair units).
[[nodiscard]] uint64_t estimate_shift0_fft_stages(uint32_t log_n,
                                                  uint32_t num_stages,
                                                  Tier work_tier) noexcept {
    if (log_n == 0u || num_stages == 0u) {
        return 0ull;
    }
    const uint32_t n_st = std::min<uint32_t>(log_n, num_stages);
    const uint64_t N = uint64_t{1u} << log_n;
    const uint64_t half = N >> 1u;
    if (work_tier == Tier::Tier8) {
        return mul_sat_u64(half, static_cast<uint64_t>(n_st));
    }
    uint64_t cost = 0ull;
    for (uint32_t s = 0u; s < n_st; ++s) {
        const uint64_t lim8 =
            (s + 8u < 63u) ? (uint64_t{1u} << (s + 8u)) : std::numeric_limits<uint64_t>::max();
        const uint64_t cut8 = std::min<uint64_t>(lim8, N);
        const uint64_t pairs8 = cut8 >> 1u;
        if (work_tier == Tier::Tier16) {
            const uint64_t pairs16 = half - pairs8;
            cost = add_sat_u64(cost, add_sat_u64(mul_sat_u64(pairs8, 2ull),
                                                 mul_sat_u64(pairs16, 3ull)));
        } else {
            const uint64_t lim16 = (s + 16u < 63u) ? (uint64_t{1u} << (s + 16u))
                                                   : std::numeric_limits<uint64_t>::max();
            const uint64_t cut16 = std::min<uint64_t>(lim16, N);
            const uint64_t pairs_le16 = cut16 >> 1u;
            const uint64_t pairs16 = pairs_le16 - pairs8;
            const uint64_t pairs32 = half - pairs_le16;
            cost = add_sat_u64(cost, add_sat_u64(add_sat_u64(mul_sat_u64(pairs8, 4ull),
                                                             mul_sat_u64(pairs16, 6ull)),
                                                 mul_sat_u64(pairs32, 9ull)));
        }
    }
    return cost;
}

// Exact mask-geometry (unary vs binary pruned nodes) + Theorem 1.0 stage-tier cost of processing
// repair block `blk` via dense input-pruned IFFT_{blk} + T-row XOR accumulation
// (in GF8-mul-equivalent pair units).
[[nodiscard]] uint64_t estimate_dense_block_cost(uint32_t blk,
                                                 const uint32_t* sel_coords,
                                                 uint32_t start_idx,
                                                 uint32_t count,
                                                 uint32_t log_t,
                                                 Tier work_tier,
                                                 IsaLevel isa) noexcept {
    const uint64_t T = uint64_t{1u} << log_t;
    const uint64_t p = static_cast<uint64_t>(tier_planes(work_tier));
    const uint64_t fmul = tier_full_mul_weight(work_tier);
    if (log_t == 0u) {
        return add_sat_u64(mul_sat_u64(static_cast<uint64_t>(count), fmul), 2ull * p);
    }
    const uint32_t r = (blk > 0u) ? (log_t + floor_log2(blk)) : 0u;
    // [M1-PGO-3]: Match Tier-32 dual compact (log_t <= 16) subtree-occupancy promotion;
    // preserve exact flat count*4 >= T pricing on Tier-8/Tier-16 and log_t > 16.
    const uint32_t* const slice_ptr =
        (count > 0u && sel_coords != nullptr) ? (sel_coords + start_idx) : nullptr;
    const bool promoted_full_ifft =
        (work_tier == Tier::Tier32 && log_t <= 16u)
            ? should_promote_full_ifft_by_occupancy(slice_ptr, count, log_t, isa)
            : (static_cast<uint64_t>(count) * 4ull >= T);

    uint64_t cost = mul_sat_u64(static_cast<uint64_t>(count), fmul);
    if (promoted_full_ifft) {
        // Execution promotes count*4 >= T to full fused kt.ifft (T/2 pairs/stage) + zero-fill of
        // T - count inactive rows. For blk == 0 (shift 0), pairs split by Theorem 1.0 coordinate
        // cutoffs 2^(st+8) / 2^(st+16) via estimate_shift0_fft_stages.
        if (blk == 0u) {
            cost = add_sat_u64(cost, estimate_shift0_fft_stages(log_t, log_t, work_tier));
        } else {
            const uint64_t full_pairs = T >> 1u;
            for (uint32_t j = 1u; j <= log_t; ++j) {
                const uint32_t st = j - 1u;
                uint64_t sw = 1ull;
                if (work_tier == Tier::Tier16) {
                    sw = (r >= st + 8u) ? 3ull : 2ull;
                } else if (work_tier == Tier::Tier32) {
                    sw = (r >= st + 16u) ? 9ull : ((r >= st + 8u) ? 6ull : 4ull);
                }
                cost = add_sat_u64(cost, mul_sat_u64(full_pairs, sw));
            }
        }
        if (static_cast<uint64_t>(count) < T) {
            cost = add_sat_u64(cost, mul_sat_u64(p, T - static_cast<uint64_t>(count)));
        }
    } else if (blk == 0u && work_tier != Tier::Tier8 && log_t > 8u && log_t <= 24u) {
        // Shift-0 pruned IFFT_0 on sorted S0: weight occupied unary (5/8 * sw) and binary
        // (9/8 * sw) nodes at each stage st = j - 1 by exact Theorem 1.0 aligned cutoffs
        // 2^(st + 8) and 2^(st + 16) in one O(count + log_t^2) pass (0 allocations).
        if (count > 0u) {
            const uint32_t mask_t = static_cast<uint32_t>(T - 1u);
            uint32_t hist[25][25]{};
            const uint32_t c0 = sel_coords[start_idx] & mask_t;
            const uint32_t b0 = (c0 == 0u) ? 0u : (floor_log2(c0) + 1u);
            uint32_t prev = c0;
            for (uint32_t i = 1u; i < count; ++i) {
                const uint32_t cur = sel_coords[start_idx + i] & mask_t;
                if (cur <= prev) {
                    continue;
                }
                const uint32_t b_cur = floor_log2(cur) + 1u;
                const uint32_t msb = floor_log2(cur ^ prev);
                ++hist[b_cur][msb];
                prev = cur;
            }
            for (uint32_t b = 1u; b <= log_t; ++b) {
                for (uint32_t m = 0u; m < log_t; ++m) {
                    hist[b][m] += hist[b - 1u][m];
                }
            }
            auto prefix_nodes = [&](uint32_t L_cut, uint32_t j, uint64_t& out_un,
                                    uint64_t& out_bin) noexcept {
                const uint32_t L = std::min<uint32_t>(L_cut, log_t);
                if (b0 > L) {
                    out_un = 0ull;
                    out_bin = 0ull;
                    return;
                }
                const uint64_t bn = static_cast<uint64_t>(hist[L][j - 1u]);
                uint64_t aj = 1ull;
                for (uint32_t m = j; m < L; ++m) {
                    aj += static_cast<uint64_t>(hist[L][m]);
                }
                out_bin = bn;
                out_un = (aj >= bn) ? (aj - bn) : 0ull;
            };
            const uint64_t sw8 = (work_tier == Tier::Tier16) ? 2ull : 4ull;
            const uint64_t sw16 = (work_tier == Tier::Tier16) ? 3ull : 6ull;
            const uint64_t sw32 = 9ull;
            for (uint32_t j = 1u; j <= log_t; ++j) {
                const uint32_t st = j - 1u;
                const uint64_t half = uint64_t{1u} << st;
                uint64_t u_le8 = 0ull;
                uint64_t b_le8 = 0ull;
                uint64_t u_all = 0ull;
                uint64_t b_all = 0ull;
                prefix_nodes(st + 8u, j, u_le8, b_le8);
                prefix_nodes(log_t, j, u_all, b_all);
                uint64_t w_nodes = mul_sat_u64(
                    add_sat_u64(mul_sat_u64(u_le8, 5ull), mul_sat_u64(b_le8, 9ull)), sw8);
                if (work_tier == Tier::Tier16) {
                    const uint64_t u16 = (u_all >= u_le8) ? (u_all - u_le8) : 0ull;
                    const uint64_t b16 = (b_all >= b_le8) ? (b_all - b_le8) : 0ull;
                    w_nodes = add_sat_u64(
                        w_nodes,
                        mul_sat_u64(add_sat_u64(mul_sat_u64(u16, 5ull), mul_sat_u64(b16, 9ull)),
                                    sw16));
                } else {
                    uint64_t u_le16 = 0ull;
                    uint64_t b_le16 = 0ull;
                    prefix_nodes(st + 16u, j, u_le16, b_le16);
                    const uint64_t u16 = (u_le16 >= u_le8) ? (u_le16 - u_le8) : 0ull;
                    const uint64_t b16 = (b_le16 >= b_le8) ? (b_le16 - b_le8) : 0ull;
                    const uint64_t u32 = (u_all >= u_le16) ? (u_all - u_le16) : 0ull;
                    const uint64_t b32 = (b_all >= b_le16) ? (b_all - b_le16) : 0ull;
                    w_nodes = add_sat_u64(
                        w_nodes,
                        mul_sat_u64(add_sat_u64(mul_sat_u64(u16, 5ull), mul_sat_u64(b16, 9ull)),
                                    sw16));
                    w_nodes = add_sat_u64(
                        w_nodes,
                        mul_sat_u64(add_sat_u64(mul_sat_u64(u32, 5ull), mul_sat_u64(b32, 9ull)),
                                    sw32));
                }
                cost = add_sat_u64(cost, mul_sat_u64(half, w_nodes) / 8ull);
            }
        }
    } else {
        uint32_t a[25]{};
        const uint32_t mask_t = static_cast<uint32_t>(T - 1u);
        count_aligned_subtrees(sel_coords + start_idx, count, mask_t, log_t, a);
        for (uint32_t j = 1u; j <= log_t; ++j) {
            const uint32_t st = j - 1u;
            const uint64_t half = uint64_t{1u} << st;
            const uint64_t aj = static_cast<uint64_t>(a[j]);
            const uint64_t prev = static_cast<uint64_t>(a[j - 1u]);
            // Exact tree conservation: binary + unary = a[j], 2*binary + unary = a[j-1].
            // Unary pruned nodes run 1-read copy+scale (~5/8 * sw); binary pruned nodes run
            // unfused recursive R2 bfly_r2_inv (~9/8 * sw vs fused R4/R8 1.0 * sw).
            const uint64_t bin_nodes = (prev >= aj) ? (prev - aj) : 0ull;
            const uint64_t un_nodes = (aj >= bin_nodes) ? (aj - bin_nodes) : 0ull;
            uint64_t sw = 1ull;
            if (work_tier == Tier::Tier16) {
                sw = (r >= st + 8u) ? 3ull : 2ull;
            } else if (work_tier == Tier::Tier32) {
                sw = (r >= st + 16u) ? 9ull : ((r >= st + 8u) ? 6ull : 4ull);
            }
            const uint64_t weighted_nodes =
                add_sat_u64(mul_sat_u64(un_nodes, 5ull), mul_sat_u64(bin_nodes, 9ull));
            const uint64_t stage_u = mul_sat_u64(half, mul_sat_u64(weighted_nodes, sw)) / 8ull;
            cost = add_sat_u64(cost, stage_u);
        }
    }
    // T-row XOR accumulation pass into g_slab (subtracted for 1st dense block when num_sys == 0).
    cost = add_sat_u64(cost, mul_sat_u64(p, T));
    return cost;
}

// Exact Wave B-2C Shift-0 SparsePayloadTree merge cost for k_sp sparse repairs:
// mirrors `poly_trees.cpp` balanced-tree split (kMaxLeaf = 8) and Radix-4 supernode pairing
// (`S = next_pow2(deg) >= 32 && lc > 8 && rc > 8`) in GF8-mul-equivalent pair units.
// Iterative O(log k_sp) bucket aggregation (at most 2 distinct sizes per depth <= 50 < 64).
[[nodiscard]] uint64_t estimate_c2_merge_cost(uint32_t k_sp, Tier work_tier) noexcept {
    if (k_sp == 0u) {
        return 0ull;
    }
    const uint64_t p = static_cast<uint64_t>(tier_planes(work_tier));
    const uint64_t fmul = tier_full_mul_weight(work_tier);
    constexpr uint32_t kLeafMax = 8u;
    constexpr uint64_t kMinR4Size = 32ull;

    struct DegBucket {
        uint32_t deg = 0u;
        uint64_t mult = 0ull;
    };
    DegBucket buckets[64]{};
    uint32_t num_buckets = 1u;
    buckets[0] = DegBucket{k_sp, 1ull};

    auto push_bucket = [&](uint32_t deg, uint64_t mult) noexcept {
        for (uint32_t i = 0u; i < num_buckets; ++i) {
            if (buckets[i].deg == deg) {
                buckets[i].mult = add_sat_u64(buckets[i].mult, mult);
                return;
            }
        }
        if (num_buckets < 64u) {
            buckets[num_buckets++] = DegBucket{deg, mult};
        }
    };

    uint64_t cost = 0ull;
    while (num_buckets > 0u) {
        uint32_t best_i = 0u;
        for (uint32_t i = 1u; i < num_buckets; ++i) {
            if (buckets[i].deg > buckets[best_i].deg) {
                best_i = i;
            }
        }
        const uint32_t deg = buckets[best_i].deg;
        const uint64_t mult = buckets[best_i].mult;
        buckets[best_i] = buckets[--num_buckets];

        if (deg <= kLeafMax) {
            if (deg >= 2u) {
                const uint64_t leaf_u =
                    mul_sat_u64(mul_sat_u64(static_cast<uint64_t>(deg),
                                            static_cast<uint64_t>(deg - 1u)),
                                mul_sat_u64(fmul, 3ull)) /
                    4ull;
                cost = add_sat_u64(cost, mul_sat_u64(mult, leaf_u));
            }
            continue;
        }
        const uint32_t log_s = ceil_log2(deg);
        const uint64_t S = uint64_t{1u} << log_s;
        const uint32_t lc = deg >> 1u;
        const uint32_t rc = deg - lc;
        if (S >= kMinR4Size && lc > kLeafMax && rc > kLeafMax) {
            // Streaming Radix-4 supernode: 4 grandchildren x 4 quarter-coset FFTs (Q = S/4)
            // + 1 parent size-S IFFT + 4*S*fmul pointwise + (S - deg)*p zero-pad.
            const uint64_t child_fft =
                mul_sat_u64(4ull, estimate_shift0_fft_stages(log_s, log_s - 2u, work_tier));
            const uint64_t par_ifft = estimate_shift0_fft_stages(log_s, log_s, work_tier);
            const uint64_t pw = mul_sat_u64(mul_sat_u64(4ull, S), fmul);
            const uint64_t pad = mul_sat_u64(S - static_cast<uint64_t>(deg), p);
            const uint64_t node_u =
                add_sat_u64(add_sat_u64(child_fft, par_ifft), add_sat_u64(pw, pad));
            cost = add_sat_u64(cost, mul_sat_u64(mult, node_u));
            const uint32_t g0 = lc >> 1u;
            const uint32_t g1 = lc - g0;
            const uint32_t g2 = rc >> 1u;
            const uint32_t g3 = rc - g2;
            push_bucket(g0, mult);
            push_bucket(g1, mult);
            push_bucket(g2, mult);
            push_bucket(g3, mult);
        } else {
            // Binary merge node: 2 child size-S FFTs + 1 parent size-S IFFT + 2*S*fmul + pad.
            const uint64_t one_fft = estimate_shift0_fft_stages(log_s, log_s, work_tier);
            const uint64_t pw = mul_sat_u64(mul_sat_u64(2ull, S), fmul);
            const uint64_t pad = mul_sat_u64(mul_sat_u64(2ull, S) - static_cast<uint64_t>(deg), p);
            const uint64_t node_u =
                add_sat_u64(mul_sat_u64(3ull, one_fft), add_sat_u64(pw, pad));
            cost = add_sat_u64(cost, mul_sat_u64(mult, node_u));
            push_bucket(lc, mult);
            push_bucket(rc, mult);
        }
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

// Exact shift-0 output evaluation cost matching execution's density + 16-row leaf-occupancy gate.
[[nodiscard]] uint64_t estimate_shift0_eval_cost(const uint32_t* L0,
                                                 uint32_t e0,
                                                 uint32_t log_t,
                                                 Tier work_tier) noexcept {
    if (log_t == 0u || e0 == 0u) {
        return 0ull;
    }
    if (should_use_fft_targets_regb(L0, e0, log_t)) {
        return estimate_shift0_fft_targets_rec(L0, 0u, e0, log_t, 0u, work_tier);
    }
    return estimate_shift0_fft_stages(log_t, log_t, work_tier);
}

// Output-finish cost of Swap-Ratio Regime C2:
// zero-pad [k_sp .. T) + shift-0 evaluation onto L_0 + e_0 mul_add combine.
[[nodiscard]] uint64_t estimate_c2_finish_base_cost(uint64_t shift0_eval_cost,
                                                    uint32_t e0,
                                                    uint32_t log_t,
                                                    Tier work_tier) noexcept {
    const uint64_t T = uint64_t{1u} << log_t;
    const uint64_t p = static_cast<uint64_t>(tier_planes(work_tier));
    const uint64_t fmul = tier_full_mul_weight(work_tier);
    return add_sat_u64(add_sat_u64(mul_sat_u64(T, p), mul_sat_u64(static_cast<uint64_t>(e0), fmul)),
                       shift0_eval_cost);
}

// Strict baseline x86-64 plain-BSF count-trailing-zeros (zero `tzcnt` / `rep bsf` emission,
// AT&T and `-masm=intel` portable, non-zero input precondition `x != 0u`).
[[nodiscard]] inline uint32_t baseline_ctz_u32(uint32_t x) noexcept {
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_M_ARM64EC) && \
    (defined(__GNUC__) || defined(__clang__))
    uint32_t r = 0u;
    __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x));
    return r;
#else
    uint32_t r = 0u;
    while ((x & 1u) == 0u) {
        x >>= 1u;
        ++r;
    }
    return r;
#endif
}

// Bit-identical baseline-x86-64 mirror of tower.hpp::eval_s_omega without std::countr_zero
// so fountain_decoder.cpp.o emits strictly 0 `tzcnt` mnemonics under GCC 13 and Clang 20.
[[nodiscard]] inline uint32_t eval_s_omega_baseline(uint32_t j, uint32_t idx) noexcept {
    if (j >= kMaxTowerDim) {
        return 0u;
    }
    uint32_t acc = 0u;
    uint32_t bits = idx >> j;
    while (bits != 0u) {
        const uint32_t k = baseline_ctz_u32(bits);
        acc ^= kTowerLchTables.s_basis[j][j + k];
        bits &= bits - 1u;
    }
    return acc;
}

// Shifted size-(1<<log_h) FFT over the upper half-coset [H, 2*H) at shift = omega(H),
// where H = 1 << log_h: by Theorem 1.0, every butterfly pair at stage s in [0, log_h) has
// uniform twiddle tier stage_twiddle_weight(H, s, work_tier).
[[nodiscard]] uint64_t estimate_upper_half_fft_cost(uint32_t log_h, Tier work_tier) noexcept {
    if (log_h == 0u) {
        return 0ull;
    }
    const uint32_t H = uint32_t{1u} << log_h;
    const uint64_t half_h = uint64_t{1u} << (log_h - 1u);
    uint64_t cost = 0ull;
    for (uint32_t s = 0u; s < log_h; ++s) {
        cost = add_sat_u64(cost, mul_sat_u64(half_h, stage_twiddle_weight(H, s, work_tier)));
    }
    return cost;
}

// Midpoint Shortened-Lagrange + Root-Spectrum-Bypass cost (pure-sparse high-loss fastpath):
//   Prices each half (deg_l = floor(K/2), deg_r = ceil(K/2)) independently using actual
//   Wave C-4 root-spectrum eligibility (`next_pow2(deg) == H = T/2`):
//     - Eligible half: `merge_sparse_slab_root_spectrum` skips the root H-point IFFT_0(H)
//       (already charged inside `estimate_c2_merge_cost(deg)`). When `need_upper_half`
//       (`e0 > 0 && L0[e0 - 1] >= H`), upper-half reconstruction runs `copy(H) + IFFT_0(H) +
//       FFT_{omega_H}(H)` (net transform delta = `+upper_fft_h`, since `-IFFT_0(H)` and
//       `+IFFT_0(H)` cancel identically); when `!need_upper_half`, both upper-half transforms
//       and copy are omitted (net = `merge_cost(deg) - root_ifft_h`).
//     - Ineligible half (`next_pow2(deg) != H`, e.g. deg_l == 512 at K = 1025, H = 1024):
//       retains full zero-padded shift-0 size-T FFT_0(T) accounting.
//   Plus `(K + 2*e_0) * fmul` load/output scaling and per-half pad/copy/combine memory traffic.
[[nodiscard]] uint64_t estimate_midpoint_cost(uint32_t K,
                                              uint32_t e0,
                                              uint32_t log_t,
                                              bool need_upper_half,
                                              Tier work_tier) noexcept {
    const uint32_t deg_l = K >> 1u;
    const uint32_t deg_r = K - deg_l;
    const uint64_t T = uint64_t{1u} << log_t;
    const uint32_t H = (log_t >= 1u) ? (uint32_t{1u} << (log_t - 1u)) : 0u;
    const uint64_t p = static_cast<uint64_t>(tier_planes(work_tier));
    const uint64_t fmul = tier_full_mul_weight(work_tier);
    const uint64_t one_fft0 = estimate_shift0_fft_stages(log_t, log_t, work_tier);
    const uint64_t root_ifft_h =
        (log_t >= 1u) ? estimate_shift0_fft_stages(log_t - 1u, log_t - 1u, work_tier) : 0ull;
    const uint64_t upper_fft_h =
        (log_t >= 1u) ? estimate_upper_half_fft_cost(log_t - 1u, work_tier) : 0ull;

    auto half_cost = [&](uint32_t deg) noexcept -> uint64_t {
        const uint64_t m_cost = estimate_c2_merge_cost(deg, work_tier);
        const bool root_spec = (H > 0u && deg > 8u && next_pow2(deg) == H);
        if (root_spec) {
            if (need_upper_half) {
                return add_sat_u64(add_sat_u64(m_cost, upper_fft_h), mul_sat_u64(p, T));
            }
            const uint64_t net_merge = (m_cost >= root_ifft_h) ? (m_cost - root_ifft_h) : 0ull;
            return add_sat_u64(net_merge, mul_sat_u64(p, static_cast<uint64_t>(H)));
        }
        return add_sat_u64(add_sat_u64(m_cost, one_fft0), mul_sat_u64(p, T));
    };

    const uint64_t halves = add_sat_u64(half_cost(deg_l), half_cost(deg_r));
    const uint64_t scales = mul_sat_u64(
        add_sat_u64(static_cast<uint64_t>(K), mul_sat_u64(2ull, static_cast<uint64_t>(e0))), fmul);
    return add_sat_u64(halves, scales);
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

// Indexed binary max-heap over logical repair slots currently holding a physical pool row,
// ordered by rep_coord[log_slot]. Maintains phys_heap_pos[log_slot] = index in phys_heap.
void phys_heap_sift_up(uint32_t* heap,
                       uint32_t* pos,
                       const uint32_t* coords,
                       uint32_t idx) noexcept {
    const uint32_t slot = heap[idx];
    const uint32_t key = coords[slot];
    while (idx > 0u) {
        const uint32_t parent = (idx - 1u) >> 1u;
        const uint32_t pslot = heap[parent];
        if (coords[pslot] >= key) {
            break;
        }
        heap[idx] = pslot;
        pos[pslot] = idx;
        idx = parent;
    }
    heap[idx] = slot;
    pos[slot] = idx;
}

void phys_heap_sift_down(uint32_t* heap,
                         uint32_t* pos,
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
        const uint32_t bslot = heap[best];
        heap[idx] = bslot;
        pos[bslot] = idx;
        idx = best;
    }
    heap[idx] = slot;
    pos[slot] = idx;
}

void phys_heap_build(uint32_t* heap,
                     uint32_t* pos,
                     const uint32_t* coords,
                     uint32_t n) noexcept {
    for (uint32_t i = 0u; i < n; ++i) {
        pos[heap[i]] = i;
    }
    if (n <= 1u) {
        return;
    }
    for (uint32_t i = n >> 1u; i > 0u; --i) {
        phys_heap_sift_down(heap, pos, coords, n, i - 1u);
    }
}

inline void ensure_phys_heap(detail::FountainDecoderState* st) noexcept {
    if (!st->phys_heap_built) {
        phys_heap_build(st->phys_heap, st->phys_heap_pos, st->rep_coord, st->phys_count);
        st->phys_heap_built = true;
        detail::fountain_diag_inc(detail::kDiagPhysHeapBuild);
    }
}

inline void phys_heap_push(uint32_t* heap,
                           uint32_t* pos,
                           const uint32_t* coords,
                           uint32_t& n,
                           uint32_t log_slot) noexcept {
    const uint32_t idx = n++;
    heap[idx] = log_slot;
    pos[log_slot] = idx;
    phys_heap_sift_up(heap, pos, coords, idx);
}

[[nodiscard]] inline uint32_t phys_heap_pop_max(uint32_t* heap,
                                                uint32_t* pos,
                                                const uint32_t* coords,
                                                uint32_t& n) noexcept {
    const uint32_t top = heap[0];
    pos[top] = kNoPhysSlot;
    --n;
    if (n > 0u) {
        const uint32_t last = heap[n];
        heap[0] = last;
        pos[last] = 0u;
        phys_heap_sift_down(heap, pos, coords, n, 0u);
    }
    return top;
}

[[nodiscard]] inline size_t aligned_remaining_bytes(const Workspace& ws) noexcept {
    const size_t rem = ws.remaining();
    const uint8_t* const base = ws.data();
    if (base == nullptr || rem == 0u) {
        return 0u;
    }
    const std::uintptr_t cur_addr = reinterpret_cast<std::uintptr_t>(base) + ws.used();
    const size_t pad = (kWorkspaceAlignment -
                        static_cast<size_t>(cur_addr & (kWorkspaceAlignment - 1u))) &
                       (kWorkspaceAlignment - 1u);
    return (rem > pad) ? (rem - pad) : size_t{0u};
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

// Regime C O(K log^2 K) merge is compute-bound even at S = 1,408 B (L = 352 B).
// Default parallel_min_slab_bytes (256 B) narrows to 64 B cache-line strips for Regime C,
// while honoring any explicit caller override (including SIZE_MAX - 63).
[[nodiscard]] inline size_t effective_sparse_strip_bytes(const FountainConfig& cfg) noexcept {
    if (cfg.parallel_min_slab_bytes == size_t{256u}) {
        return kCacheLineBytes;
    }
    return effective_min_slab_bytes(cfg);
}

[[nodiscard]] inline size_t compute_sparse_strip_count(size_t width_bytes,
                                                       size_t strip_bytes,
                                                       uint32_t target_slabs) noexcept {
    if (width_bytes == 0u || target_slabs <= 1u || strip_bytes == 0u) {
        return 1u;
    }
    // For 64 B cache-line strip policies (default 256 -> 64 and explicit <= 64 overrides),
    // use overflow-safe ceiling division so e.g. S = 1,408 B (L = 352 B) fans out to 6 strips
    // (5 x 64 B + 1 x 32 B). Explicit caller overrides > 64 B (e.g. 128 B, SIZE_MAX - 63)
    // strictly preserve floor semantics (matching fountain.hpp::parallel_min_slab_bytes).
    const size_t max_slabs =
        (strip_bytes <= kCacheLineBytes)
            ? ceil_div_size(width_bytes, strip_bytes)
            : std::max<size_t>(size_t{1u}, width_bytes / strip_bytes);
    return std::min<size_t>(static_cast<size_t>(target_slabs), max_slabs);
}

// L2-resident vertical column-tile cap for Regime C2 / Midpoint subproduct merge.
// Single-thread workers always get full 256 B AVX2/AVX-512 width; multi-thread pools cap
// large-T tile widths to 128 B / 64 B so total RAM stays ~1.10-1.20 GiB at K=16384, S=64 KiB!
[[nodiscard]] inline size_t effective_sparse_tile_cap(uint32_t T,
                                                      size_t planes,
                                                      size_t workers) noexcept {
    if (workers <= 1u) {
        return kSparseMergeMaxTileBytes;
    }
    const size_t tp = static_cast<size_t>(T) * planes;
    if (workers == 2u) {
        return (tp > size_t{16384u}) ? size_t{128u} : kSparseMergeMaxTileBytes;
    }
    if (tp >= size_t{16384u}) {
        return kCacheLineBytes;
    }
    if (tp > size_t{4096u}) {
        return size_t{128u};
    }
    return kSparseMergeMaxTileBytes;
}

// [W2-P2] L3-aware tile cap strictly for Midpoint Root-Spectrum-Bypass (+0 B change to
// required_workspace_bytes; tight custom workspaces automatically step down 384->256->128->64):
//   - 1T, T*planes <= 16,384 (e.g. Tier-32 T <= 4,096) & L <= 384: single-walk 384 B tile.
//   - 1T, T*planes >  16,384 (e.g. Tier-32 K = 16K/50K): balanced <= 192 B ceiling split
//     (e.g. 192+160 B @ S=1408, keeping 16K subtrees < 32 MiB CCD L3 with 0 extra walks).
//   - Multi-worker: preserves effective_sparse_tile_cap().
[[nodiscard]] inline size_t bypass_sparse_tile_cap(uint32_t T,
                                                   size_t planes,
                                                   size_t workers,
                                                   size_t max_slab_w) noexcept {
    if (workers > 1u) {
        return effective_sparse_tile_cap(T, planes, workers);
    }
    const size_t tp = static_cast<size_t>(T) * planes;
    if (tp <= size_t{16384u}) {
        return (max_slab_w <= size_t{384u}) ? size_t{384u} : kSparseMergeMaxTileBytes;
    }
    const size_t walks =
        std::max<size_t>(size_t{1u}, ceil_div_size(max_slab_w, size_t{192u}));
    const size_t bal = align_up(ceil_div_size(max_slab_w, walks), kCacheLineBytes);
    return std::clamp<size_t>(bal, kCacheLineBytes, size_t{192u});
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
    const size_t sparse_strip = effective_sparse_strip_bytes(cfg);
    uint32_t threads = std::clamp<uint32_t>(max_threads == 0u ? 1u : max_threads,
                                            1u, kMaxThreadsBudget);
    if (cfg.max_parallel_threads > 0u && cfg.max_parallel_threads < threads) {
        threads = cfg.max_parallel_threads;
    }

    size_t total = 0u;

    // Small index, sort, block descriptor, dense-mask, and pointer tables (checked arithmetic).
    const size_t k_sz = static_cast<size_t>(K);
    const size_t t_sz = static_cast<size_t>(T);
    size_t m1 = 0u, m2 = 0u, m3 = 0u, m4 = 0u;
    if (!mul_checked(k_sz, sizeof(uint32_t) * 20u, m1) ||
        !mul_checked(t_sz, sizeof(uint32_t) * 4u, m2) ||
        !mul_checked(k_sz, sizeof(void*) * 16u, m3) ||
        !mul_checked(t_sz, sizeof(uint8_t) * 4u, m4) ||
        !aligned_add_checked(total, m1) ||
        !aligned_add_checked(total, m2) ||
        !aligned_add_checked(total, m3) ||
        !aligned_add_checked(total, m4)) {
        return 0u;
    }

    // Up to 16 dense block masks (capped at 1 MiB, matching runtime).
    const size_t dense_masks_cap = std::min<size_t>(size_t{1u} << 20u, t_sz * size_t{16u});
    if (!aligned_add_checked(total, dense_masks_cap)) {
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

    // Vertical column-slab worker pool bound across ALL regimes (RegimeA_Direct odd-S,
    // RegimeA_Residual 1/2-block, Compact/Hybrid Regime B+C1/C2, Pure C2, and Midpoint
    // Root-Spectrum-Bypass). Every regime tiles vertically at <= kSparseMergeMaxTileBytes (256 B)
    // with zero full-width two_slabs or delta_slab allocations!
    auto tier_worker_pool_bytes = [&](Tier tier, uint32_t groups, size_t& out) noexcept -> bool {
        // Explicitly guard the historical untiled merge recursion bound once against the unsplit
        // simd_bytes (independent of threads) so pathological (K, S) such as (9, 2^58) / (9, 2^26)
        // continue to return 0 / Status::InvalidSize for ALL max_threads, without falsely rejecting
        // representable 32-bit multi-thread tiled workspaces (e.g. K=8193, S=65024, 4T).
        const size_t planes = static_cast<size_t>(tier_planes(tier));
        size_t est_rows = 0u;
        size_t est_planes = 0u;
        size_t untiled_est_bytes = 0u;
        if (!mul_checked(size_t{4u}, t_sz, est_rows) ||
            !mul_checked(est_rows, planes, est_planes) ||
            !mul_checked(est_planes, simd_bytes, untiled_est_bytes) ||
            !add_checked(untiled_est_bytes, size_t{16384u}, untiled_est_bytes) ||
            untiled_est_bytes > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
            return false;
        }

        const uint32_t target_slabs = ceil_div_u32(threads, groups);
        const size_t max_num_slabs =
            compute_sparse_strip_count(simd_bytes, sparse_strip, target_slabs);
        size_t max_out = 0u;

        // Per-worker vertically-tiled arena upper-bounds every tiled regime via union:
        //   - C2 / Midpoint / Hybrid B+C2 Step 3: (T + K) rows + sparse merge scratch (at c2_cap)
        //   - Dense B / Hybrid B+C1 / Residual:   (2*T + K + min(K, tau_c1)) rows, ZERO merge scratch (at b_cap)
        // Step 2 (dense B) and Step 3 (C2 merge) share the same per-worker arena in Hybrid B+C2!
        const size_t dense_rows_2tp = size_t{2u} * t_sz * planes;
        const size_t raw_b_cap =
            (dense_rows_2tp > 0u)
                ? ((size_t{2u * 1024u * 1024u} / dense_rows_2tp) & ~size_t{63u})
                : kCacheLineBytes;
        const size_t b_cap = std::clamp<size_t>(raw_b_cap, kCacheLineBytes, kSparseMergeMaxTileBytes);
        const size_t c1_extra_rows =
            std::min<size_t>(k_sz, static_cast<size_t>(cfg.sparse_direct_max_count));

        size_t c2_rows = 0u;
        size_t c2_row_planes = 0u;
        size_t b_rows = 0u;
        size_t b_row_planes = 0u;
        size_t worker_ptr_bytes = 0u;
        if (!add_checked(t_sz, k_sz, c2_rows) ||
            !mul_checked(c2_rows, planes, c2_row_planes) ||
            !mul_checked(size_t{2u}, t_sz, b_rows) ||
            !add_checked(b_rows, k_sz, b_rows) ||
            !add_checked(b_rows, c1_extra_rows, b_rows) ||
            !mul_checked(b_rows, planes, b_row_planes) ||
            !mul_checked(k_sz, planes * sizeof(void*) * size_t{3u}, worker_ptr_bytes)) {
            return false;
        }

        for (size_t slabs = 1u; slabs <= max_num_slabs; ++slabs) {
            size_t active_tasks = 0u;
            if (!mul_checked(static_cast<size_t>(groups), slabs, active_tasks)) {
                return false;
            }
            const size_t max_slab_w = max_slab_width(simd_bytes, slabs);
            const size_t c2_cap = effective_sparse_tile_cap(T, planes, active_tasks);

            const size_t c2_tiled_w = std::min<size_t>(max_slab_w, c2_cap);
            const size_t c2_stride =
                std::max<size_t>(kCacheLineBytes, align_up(c2_tiled_w, kCacheLineBytes));
            size_t c2_tile_bytes = 0u;
            if (!mul_checked(c2_row_planes, c2_stride, c2_tile_bytes)) {
                return false;
            }
            const size_t raw_merge = poly::sparse_payload_merge_scratch_bytes(tier, K, c2_tiled_w);
            if (is_saturated_size(raw_merge)) {
                return false;
            }
            size_t c2_arena = 0u;
            if (!aligned_add_checked(c2_arena, c2_tile_bytes) ||
                !aligned_add_checked(c2_arena, raw_merge)) {
                return false;
            }

            const size_t b_tiled_w = std::min<size_t>(max_slab_w, b_cap);
            const size_t b_stride =
                std::max<size_t>(kCacheLineBytes, align_up(b_tiled_w, kCacheLineBytes));
            size_t b_arena = 0u;
            if (!mul_checked(b_row_planes, b_stride, b_arena)) {
                return false;
            }

            size_t per_worker_raw = 0u;
            if (!aligned_add_checked(per_worker_raw, std::max(c2_arena, b_arena)) ||
                !aligned_add_checked(per_worker_raw, t_sz) ||  // private >16-block mask
                !aligned_add_checked(per_worker_raw, worker_ptr_bytes) ||
                !aligned_add_checked(per_worker_raw, size_t{4096u})) {
                return false;
            }
            const size_t per_worker =
                std::max<size_t>(kWorkspaceAlignment, align_up(per_worker_raw, kWorkspaceAlignment));

            size_t pool_req = 0u;
            size_t task_meta = 0u;
            size_t cand = 0u;
            if (!mul_checked(active_tasks, per_worker, pool_req) ||
                !mul_checked(active_tasks, sizeof(uint8_t*) + sizeof(size_t) * 2u, task_meta) ||
                task_meta > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) ||
                !add_checked(pool_req, align_up(task_meta, kWorkspaceAlignment), cand)) {
                return false;
            }
            if (cand > max_out) {
                max_out = cand;
            }
        }
        out = max_out;
        return true;
    };

    size_t worker_pool_bytes = 0u;
    if (!tier_worker_pool_bytes(Tier::Tier32, 1u, worker_pool_bytes)) {
        return 0u;
    }
    if (T <= 32768u) {
        size_t b16 = 0u;
        if (!tier_worker_pool_bytes(Tier::Tier16, 2u, b16)) {
            return 0u;
        }
        worker_pool_bytes = std::max(worker_pool_bytes, b16);
    }
    if (T <= 128u) {
        size_t b8 = 0u;
        if (!tier_worker_pool_bytes(Tier::Tier8, 4u, b8)) {
            return 0u;
        }
        worker_pool_bytes = std::max(worker_pool_bytes, b8);
    }

    size_t sub_tree_bytes = std::max(
        poly::subproduct_tree_workspace_bytes(Tier::Tier32, K),
        poly::multipoint_eval_workspace_bytes(Tier::Tier32, K, static_cast<size_t>(K) + 1u));
    if (T <= 32768u) {
        const size_t mp16 =
            poly::multipoint_eval_workspace_bytes(Tier::Tier16, K, static_cast<size_t>(K) + 1u);
        if (is_saturated_size(mp16)) {
            return 0u;
        }
        sub_tree_bytes = std::max(sub_tree_bytes, mp16);
    }
    if (is_saturated_size(sub_tree_bytes)) {
        return 0u;
    }
    size_t asp_eval_bytes = 0u;
    if (!add_checked(sub_tree_bytes, align_up(m2, kWorkspaceAlignment), asp_eval_bytes)) {
        return 0u;
    }

    // Swap-Ratio scalar + worker pool peak (eval_scope rewinds BEFORE worker_pool allocation!).
    size_t swap_sparse_total = 0u;
    if (!add_checked(sp_tree_bytes, std::max(worker_pool_bytes, asp_eval_bytes), swap_sparse_total)) {
        return 0u;
    }
    const size_t swap_regime_extra = std::max(swap_sparse_total, cauchy_wt_bytes);
    size_t swap_total = 0u;
    if (!add_checked(loc_bytes, swap_regime_extra, swap_total)) {
        return 0u;
    }

    // Midpoint Shortened-Lagrange Root-Spectrum-Bypass scalar + worker pool peak:
    //   2 half SparsePayloadTrees (deg_l = K/2, deg_r = K - K/2) + odd-K cross-eval
    //   (2x half-eval scratch when threads >= 2 for 2-way parallel scalar phase) + worker_pool_bytes.
    size_t midpoint_total = 0u;
    if (K >= 2u) {
        const uint32_t deg_l = K >> 1u;
        const uint32_t deg_r = K - deg_l;
        const size_t lt_bytes = poly::sparse_payload_tree_workspace_bytes(Tier::Tier32, deg_l);
        const size_t rt_bytes = poly::sparse_payload_tree_workspace_bytes(Tier::Tier32, deg_r);
        size_t cross_l =
            poly::multipoint_eval_workspace_bytes(Tier::Tier32, deg_l, static_cast<size_t>(deg_r) + 1u);
        size_t cross_r =
            poly::multipoint_eval_workspace_bytes(Tier::Tier32, deg_r, static_cast<size_t>(deg_l) + 1u);
        size_t deriv_r = poly::subproduct_tree_workspace_bytes(Tier::Tier32, deg_r);
        if (T <= 32768u) {
            const size_t cl16 = poly::multipoint_eval_workspace_bytes(
                Tier::Tier16, deg_l, static_cast<size_t>(deg_r) + 1u);
            const size_t cr16 = poly::multipoint_eval_workspace_bytes(
                Tier::Tier16, deg_r, static_cast<size_t>(deg_l) + 1u);
            const size_t dr16 = poly::subproduct_tree_workspace_bytes(Tier::Tier16, deg_r);
            if (is_saturated_size(cl16) || is_saturated_size(cr16) || is_saturated_size(dr16)) {
                return 0u;
            }
            cross_l = std::max(cross_l, cl16);
            cross_r = std::max(cross_r, cr16);
            deriv_r = std::max(deriv_r, dr16);
        }
        if (is_saturated_size(lt_bytes) || is_saturated_size(rt_bytes) ||
            is_saturated_size(cross_l) || is_saturated_size(cross_r) ||
            is_saturated_size(deriv_r)) {
            return 0u;
        }
        const size_t scalar_tmp_one = std::max({cross_l, cross_r, deriv_r});
        size_t scalar_tmp = 0u;
        if (!aligned_add_checked(scalar_tmp, scalar_tmp_one) ||
            !aligned_add_checked(scalar_tmp, m2)) {
            return 0u;
        }
        if (threads >= 2u) {
            size_t scalar_tmp_2 = 0u;
            if (!mul_checked(scalar_tmp, size_t{2u}, scalar_tmp_2)) {
                return 0u;
            }
            scalar_tmp = scalar_tmp_2;
        }
        size_t trees_sum = 0u;
        if (!aligned_add_checked(trees_sum, lt_bytes) ||
            !aligned_add_checked(trees_sum, rt_bytes) ||
            !aligned_add_checked(trees_sum, m1) ||
            !aligned_add_checked(trees_sum, m2) ||
            !add_checked(trees_sum, std::max(scalar_tmp, worker_pool_bytes), midpoint_total)) {
            return 0u;
        }
    }

    const size_t peak_body = std::max(swap_total, midpoint_total);
    if (!aligned_add_checked(total, peak_body)) {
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
        return static_cast<uint8_t>(eval_s_omega_baseline(log_t, coord));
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

    static void lch_ifft_scalar(Elem* buf, uint32_t size, Elem shift) noexcept {
        poly::lch_ifft_scalar_gf8(buf, size, shift);
    }

    static bool eval_multipoint(const Elem* poly_c,
                                size_t poly_len,
                                const Elem* eval_elems,
                                uint32_t num_evals,
                                Elem* out_vals,
                                Workspace& ws) noexcept {
        return poly::eval_multipoint_gf8(poly_c, poly_len, eval_elems, num_evals, out_vals, ws);
    }

    static bool eval_multipoint_with_tree(const Elem* poly_c,
                                          size_t poly_len,
                                          const poly::SubproductTree<Elem>& tree,
                                          Elem* out_vals,
                                          Workspace& ws) noexcept {
        return poly::eval_multipoint_with_tree_gf8(poly_c, poly_len, tree, out_vals, ws);
    }

    static bool eval_derivative_at_roots(const poly::SubproductTree<Elem>& tree,
                                         Elem* out_deriv,
                                         Workspace& ws) noexcept {
        return poly::eval_derivative_at_roots_gf8(tree, out_deriv, ws);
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

    static void fft_subcoset(const KernelTable& kt,
                             uint8_t* const dst[4],
                             const uint8_t* const src[4],
                             size_t row_stride,
                             uint32_t g,
                             uint32_t log_n,
                             uint32_t sub_log_n,
                             uint32_t sub_offset,
                             Elem shift,
                             size_t b0,
                             size_t b1) noexcept {
        kt.fft_subcoset_gf8(dst[g], row_stride, src[g], row_stride,
                            log_n, sub_log_n, sub_offset, shift, b0, b1);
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
                                  Workspace& local_ws,
                                  uint32_t dst_row_cap = 0u) noexcept {
        return poly::merge_sparse_payload_slab_gf8(tree, weighted_ptrs[g], out_N_planes[g],
                                                   out_row_stride, b0, b1, local_ws, &kt,
                                                   dst_row_cap);
    }

    static bool merge_sparse_slab_root_spectrum(const KernelTable& kt,
                                                const poly::SparsePayloadTree<Elem>& tree,
                                                const uint8_t* const* const weighted_ptrs[4],
                                                uint8_t* const out_N_planes[4],
                                                size_t out_row_stride,
                                                uint32_t g,
                                                size_t b0,
                                                size_t b1,
                                                Workspace& local_ws,
                                                uint32_t dst_row_cap = 0u) noexcept {
        return poly::merge_sparse_payload_slab_root_spectrum_gf8(
            tree, weighted_ptrs[g], out_N_planes[g], out_row_stride, b0, b1, local_ws, &kt,
            dst_row_cap);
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
        get_kernels().batch_inv_gf16(in, out, n);
    }
    static Elem omega(uint32_t coord) noexcept { return omega16(static_cast<uint16_t>(coord)); }
    static Elem eval_s_coord(uint32_t log_t, uint32_t coord) noexcept {
        return static_cast<uint16_t>(eval_s_omega_baseline(log_t, coord));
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

    static void lch_ifft_scalar(Elem* buf, uint32_t size, Elem shift) noexcept {
        poly::lch_ifft_scalar_gf16(buf, size, shift);
    }

    static bool eval_multipoint(const Elem* poly_c,
                                size_t poly_len,
                                const Elem* eval_elems,
                                uint32_t num_evals,
                                Elem* out_vals,
                                Workspace& ws) noexcept {
        return poly::eval_multipoint_gf16(poly_c, poly_len, eval_elems, num_evals, out_vals, ws);
    }

    static bool eval_multipoint_with_tree(const Elem* poly_c,
                                          size_t poly_len,
                                          const poly::SubproductTree<Elem>& tree,
                                          Elem* out_vals,
                                          Workspace& ws) noexcept {
        return poly::eval_multipoint_with_tree_gf16(poly_c, poly_len, tree, out_vals, ws);
    }

    static bool eval_derivative_at_roots(const poly::SubproductTree<Elem>& tree,
                                         Elem* out_deriv,
                                         Workspace& ws) noexcept {
        return poly::eval_derivative_at_roots_gf16(tree, out_deriv, ws);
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

    static void fft_subcoset(const KernelTable& kt,
                             uint8_t* const dst[4],
                             const uint8_t* const src[4],
                             size_t row_stride,
                             uint32_t g,
                             uint32_t log_n,
                             uint32_t sub_log_n,
                             uint32_t sub_offset,
                             Elem shift,
                             size_t b0,
                             size_t b1) noexcept {
        const uint32_t p0 = g * 2u;
        kt.fft_subcoset_gf16(make_slab2(dst[p0], dst[p0 + 1u], row_stride),
                             make_const_slab2(src[p0], src[p0 + 1u], row_stride),
                             log_n, sub_log_n, sub_offset, shift, b0, b1);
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
                                  Workspace& local_ws,
                                  uint32_t dst_row_cap = 0u) noexcept {
        const uint32_t p0 = g * 2u;
        return poly::merge_sparse_payload_slab_gf16(
            tree,
            make_const_plane_rows2(weighted_ptrs[p0], weighted_ptrs[p0 + 1u]),
            make_slab2(out_N_planes[p0], out_N_planes[p0 + 1u], out_row_stride),
            b0, b1, local_ws, &kt, dst_row_cap);
    }

    static bool merge_sparse_slab_root_spectrum(const KernelTable& kt,
                                                const poly::SparsePayloadTree<Elem>& tree,
                                                const uint8_t* const* const weighted_ptrs[4],
                                                uint8_t* const out_N_planes[4],
                                                size_t out_row_stride,
                                                uint32_t g,
                                                size_t b0,
                                                size_t b1,
                                                Workspace& local_ws,
                                                uint32_t dst_row_cap = 0u) noexcept {
        const uint32_t p0 = g * 2u;
        return poly::merge_sparse_payload_slab_root_spectrum_gf16(
            tree,
            make_const_plane_rows2(weighted_ptrs[p0], weighted_ptrs[p0 + 1u]),
            make_slab2(out_N_planes[p0], out_N_planes[p0 + 1u], out_row_stride),
            b0, b1, local_ws, &kt, dst_row_cap);
    }
};

template <>
struct FieldTraits<Tier::Tier32> {
    using Elem = uint32_t;
    static constexpr Tier kTier = Tier::Tier32;
    static constexpr uint32_t kPlaneGroups = 1u;

    static Elem mul(Elem a, Elem b) noexcept { return gf32_mul_log(a, b); }
    static Elem square(Elem a) noexcept { return gf32_square(a); }
    static Elem inv(Elem a) noexcept { return gf32_inv_log(a); }
    static Elem div(Elem a, Elem b) noexcept {
        return (a == 0u || b == 0u) ? 0u : gf32_mul_log(a, gf32_inv_log(b));
    }
    static void batch_inv(const Elem* in, Elem* out, size_t n) noexcept {
        get_kernels().batch_inv_gf32(in, out, n);
    }
    static Elem omega(uint32_t coord) noexcept { return omega32(coord); }
    static Elem eval_s_coord(uint32_t log_t, uint32_t coord) noexcept {
        return eval_s_omega_baseline(log_t, coord);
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

    static void lch_ifft_scalar(Elem* buf, uint32_t size, Elem shift) noexcept {
        poly::lch_ifft_scalar_gf32(buf, size, shift);
    }

    static bool eval_multipoint(const Elem* poly_c,
                                size_t poly_len,
                                const Elem* eval_elems,
                                uint32_t num_evals,
                                Elem* out_vals,
                                Workspace& ws) noexcept {
        return poly::eval_multipoint_gf32(poly_c, poly_len, eval_elems, num_evals, out_vals, ws);
    }

    static bool eval_multipoint_with_tree(const Elem* poly_c,
                                          size_t poly_len,
                                          const poly::SubproductTree<Elem>& tree,
                                          Elem* out_vals,
                                          Workspace& ws) noexcept {
        return poly::eval_multipoint_with_tree_gf32(poly_c, poly_len, tree, out_vals, ws);
    }

    static bool eval_derivative_at_roots(const poly::SubproductTree<Elem>& tree,
                                         Elem* out_deriv,
                                         Workspace& ws) noexcept {
        return poly::eval_derivative_at_roots_gf32(tree, out_deriv, ws);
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

    static void fft_subcoset(const KernelTable& kt,
                             uint8_t* const dst[4],
                             const uint8_t* const src[4],
                             size_t row_stride,
                             uint32_t /*g*/,
                             uint32_t log_n,
                             uint32_t sub_log_n,
                             uint32_t sub_offset,
                             Elem shift,
                             size_t b0,
                             size_t b1) noexcept {
        if (log_n <= 16u && (shift >> 16u) == 0u) {
            const uint16_t s16 = static_cast<uint16_t>(shift);
            kt.fft_subcoset_gf16(make_slab2(dst[0], dst[1], row_stride),
                                 make_const_slab2(src[0], src[1], row_stride),
                                 log_n, sub_log_n, sub_offset, s16, b0, b1);
            kt.fft_subcoset_gf16(make_slab2(dst[2], dst[3], row_stride),
                                 make_const_slab2(src[2], src[3], row_stride),
                                 log_n, sub_log_n, sub_offset, s16, b0, b1);
            return;
        }
        kt.fft_subcoset_gf32(make_slab4(dst[0], dst[1], dst[2], dst[3], row_stride),
                             make_const_slab4(src[0], src[1], src[2], src[3], row_stride),
                             log_n, sub_log_n, sub_offset, shift, b0, b1);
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
                                  Workspace& local_ws,
                                  uint32_t dst_row_cap = 0u) noexcept {
        return poly::merge_sparse_payload_slab_gf32(
            tree,
            make_const_plane_rows4(weighted_ptrs[0], weighted_ptrs[1],
                                   weighted_ptrs[2], weighted_ptrs[3]),
            make_slab4(out_N_planes[0], out_N_planes[1],
                       out_N_planes[2], out_N_planes[3], out_row_stride),
            b0, b1, local_ws, &kt, dst_row_cap);
    }

    static bool merge_sparse_slab_root_spectrum(const KernelTable& kt,
                                                const poly::SparsePayloadTree<Elem>& tree,
                                                const uint8_t* const* const weighted_ptrs[4],
                                                uint8_t* const out_N_planes[4],
                                                size_t out_row_stride,
                                                uint32_t /*g*/,
                                                size_t b0,
                                                size_t b1,
                                                Workspace& local_ws,
                                                uint32_t dst_row_cap = 0u) noexcept {
        return poly::merge_sparse_payload_slab_root_spectrum_gf32(
            tree,
            make_const_plane_rows4(weighted_ptrs[0], weighted_ptrs[1],
                                   weighted_ptrs[2], weighted_ptrs[3]),
            make_slab4(out_N_planes[0], out_N_planes[1],
                       out_N_planes[2], out_N_planes[3], out_row_stride),
            b0, b1, local_ws, &kt, dst_row_cap);
    }
};

// ============================================================================
// Common Decode Context & Block Descriptor
// ============================================================================

using detail::BlockRange;
using detail::PlanScalarKind;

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

struct AdditiveRebasePlan {
    uint32_t* w = nullptr;        // [T], w[0] == 1
    uint32_t* w_inv = nullptr;    // [T], w_inv[0] == 1
    uint32_t active_bits[16]{};   // bit indices i in [0, log_t) with lambda_i != 0
    uint32_t num_active = 0u;
    uint32_t T = 0u;
};

template <typename Elem>
struct PlanScalars {
    // DirectE1:
    Elem* e1_coeffs = nullptr;

    // DirectGeneral (e0 >= 2):
    Elem* direct_dst_omega = nullptr;
    Elem* direct_src_omega = nullptr;
    Elem* direct_row_scale = nullptr;
    Elem* direct_col_scale = nullptr;
    Elem* direct_mat = nullptr;

    // Residual:
    uint32_t* res_local_targets = nullptr;
    Elem res_blk_shifts[2]{};
    Elem* res_L_omega = nullptr;
    Elem* res_R_omega = nullptr;
    Elem* res_st_r_arr = nullptr;
    Elem* res_full_mat = nullptr;
    uint32_t res_full_mat_diag = 0u;

    // CompleteBlock (Tier32 optional rebase):
    bool complete_has_rebase = false;
    AdditiveRebasePlan complete_rebase{};

    // RaggedDyadic (F1-A1, m in {3, 4}):
    uint32_t ragged_m = 0u;
    uint32_t ragged_d[4]{};
    uint32_t ragged_off[4]{};
    poly::SparsePayloadTree<Elem> ragged_trees[4]{};
    Elem* ragged_w_scale[4]{};
    Elem* ragged_c_eval[4]{};

    // Midpoint2Way:
    uint32_t mid_deg_l = 0u;
    uint32_t mid_deg_r = 0u;
    poly::SparsePayloadTree<Elem> mid_left_tree{};
    poly::SparsePayloadTree<Elem> mid_right_tree{};
    Elem* mid_w_scale_L = nullptr;
    Elem* mid_w_scale_R = nullptr;
    Elem* mid_c_L = nullptr;
    Elem* mid_c_R = nullptr;

    // SwapRatioBC:
    Elem* sys_scale = nullptr;
    Elem* dense_rep_scale = nullptr;
    Elem* sparse_rep_scale = nullptr;
    Elem* inv_L_deriv = nullptr;
    Elem* post_scale = nullptr;
    bool use_fft_targets_regb = false;
    EpochPlan epoch_plan{};
    uint32_t num_chain_plans = 0u;
    AdditiveRebasePlan chain_plans[kMaxEpochRuns]{};
    uint8_t* dense_masks = nullptr;
    uint32_t* dense_valid_counts = nullptr;
    Elem* dense_shifts = nullptr;
    Elem* c1_mat = nullptr;
    bool use_c2 = false;
    bool c2_direct_inv_l_deriv = false;
    poly::SparsePayloadTree<Elem> c2_sp_tree{};
    Elem* c2_inv_Asp_at_L0 = nullptr;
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
    const uint8_t* const* src_wire_ptrs = nullptr;
    const uint8_t* const* rep_wire_ptrs = nullptr;
    const size_t* rep_wire_lens = nullptr;
    uint8_t* const* out_src_ptrs = nullptr;

    // Optional immutable precomputed scalar tables from FountainDecodePlan (7.5a).
    const void* plan_scalars = nullptr;
    PlanScalarKind plan_kind = PlanScalarKind::ZeroLoss;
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
    if (w == 0u) {
        return;
    }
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
    if (w == 0u) {
        return;
    }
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

inline void load_scale_wire_gf32(const KernelTable& kt,
                                 uint8_t* const d[4],
                                 const uint8_t* wire_ptr,
                                 size_t copy_len,
                                 size_t L,
                                 size_t sb,
                                 size_t w,
                                 uint32_t coeff) noexcept {
    if (w == 0u) {
        return;
    }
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
    if (w == 0u) {
        return;
    }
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

inline void xor_scale_wire_gf8(const KernelTable& kt,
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
        kt.mul_add_gf8(out_wire + q_off + sb, src, coeff, avail);
    }
}

inline void xor_scale_pair_wire_gf16(const KernelTable& kt,
                                     uint8_t* out_wire,
                                     size_t S,
                                     size_t L,
                                     uint32_t p0,
                                     size_t sb,
                                     const uint8_t* s0,
                                     const uint8_t* s1,
                                     size_t w,
                                     uint16_t coeff) noexcept {
    if (w == 0u) {
        return;
    }
    const size_t off0 = static_cast<size_t>(p0) * L;
    const size_t off1 = off0 + L;
    const size_t valid0 = (off0 < S) ? std::min<size_t>(L, S - off0) : size_t{0u};
    const size_t valid1 = (off1 < S) ? std::min<size_t>(L, S - off1) : size_t{0u};
    if (sb + w <= valid1) {
        kt.mul_add_gf16(out_wire + off0 + sb, out_wire + off1 + sb, s0, s1, coeff, w);
        return;
    }
    const size_t common = (sb < valid1) ? std::min<size_t>(w, valid1 - sb) : size_t{0u};
    if (common > 0u) {
        kt.mul_add_gf16(out_wire + off0 + sb, out_wire + off1 + sb, s0, s1, coeff, common);
    }
    size_t pos = common;
    while (pos < w) {
        const size_t chunk = std::min<size_t>(size_t{64u}, w - pos);
        uint8_t t0[64];
        uint8_t t1[64];
        kt.scale_gf16(t0, t1, s0 + pos, s1 + pos, coeff, chunk);
        const size_t cur_sb = sb + pos;
        if (cur_sb < valid0) {
            kt.xor_buf(out_wire + off0 + cur_sb, t0, std::min<size_t>(chunk, valid0 - cur_sb));
        }
        if (cur_sb < valid1) {
            kt.xor_buf(out_wire + off1 + cur_sb, t1, std::min<size_t>(chunk, valid1 - cur_sb));
        }
        pos += chunk;
    }
}

inline void xor_scale_wire_gf32(const KernelTable& kt,
                                uint8_t* out_wire,
                                size_t S,
                                size_t L,
                                const uint8_t* const s[4],
                                size_t sb,
                                size_t w,
                                uint32_t coeff) noexcept {
    if (w == 0u) {
        return;
    }
    const size_t off3 = size_t{3u} * L;
    const size_t valid3 = (off3 < S) ? std::min<size_t>(L, S - off3) : size_t{0u};
    if (sb + w <= valid3) {
        uint8_t* const d[4] = {
            out_wire + sb,
            out_wire + L + sb,
            out_wire + size_t{2u} * L + sb,
            out_wire + off3 + sb,
        };
        kt.mul_add_gf32(d, s, coeff, w);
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
        kt.mul_add_gf32(d, s, coeff, common);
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
                kt.xor_buf(out_wire + q_off + cur_sb, tbuf[q],
                           std::min<size_t>(chunk, valid_q - cur_sb));
            }
        }
        pos += chunk;
    }
}

// ============================================================================
// Unified Vertical-Tile Load / Store / Scale / XOR Helpers
//   Reads seamlessly from borrowed wire pointers (direct_wire) OR read-only
//   stateful pool_plane[src_slot / sel_slots], and writes directly into caller
//   out_src_ptrs clamped by BOTH L and S (zero pool mutation, zero odd-S overrun).
// ============================================================================

template <typename Traits>
inline void load_src_tile(const DecodeContext& ctx,
                          uint8_t* const dst[4],
                          uint32_t dst_row,
                          size_t dst_stride,
                          uint32_t src_id,
                          uint32_t g,
                          size_t sb,
                          size_t w) noexcept {
    constexpr uint32_t kPlanes = tier_planes(Traits::kTier);
    const uint32_t p0 = g * kPlanes;
    const size_t doff = static_cast<size_t>(dst_row) * dst_stride;
    if (ctx.direct_wire) {
        const uint8_t* const wptr = ctx.src_wire_ptrs[src_id];
        const size_t S = ctx.st->packet_bytes;
        const size_t L = ctx.st->plane_bytes;
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            copy_wire_plane_slice(dst[p0 + q] + doff, wptr, S, L, p0 + q, sb, w);
        }
    } else {
        const uint32_t pslot = ctx.st->src_slot[src_id];
        const size_t soff = static_cast<size_t>(pslot) * ctx.st->row_stride + sb;
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            std::memcpy(dst[p0 + q] + doff, ctx.st->pool_plane[p0 + q] + soff, w);
        }
    }
}

template <typename Traits>
inline void load_rep_tile(const DecodeContext& ctx,
                          uint8_t* const dst[4],
                          uint32_t dst_row,
                          size_t dst_stride,
                          uint32_t sel_idx,
                          uint32_t g,
                          size_t sb,
                          size_t w) noexcept {
    constexpr uint32_t kPlanes = tier_planes(Traits::kTier);
    const uint32_t p0 = g * kPlanes;
    const size_t doff = static_cast<size_t>(dst_row) * dst_stride;
    const uint32_t slot = ctx.sel_slots[sel_idx];
    if (ctx.direct_wire) {
        const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
        const size_t rlen = ctx.rep_wire_lens[slot];
        const size_t L = ctx.st->plane_bytes;
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            copy_wire_plane_slice(dst[p0 + q] + doff, rptr, rlen, L, p0 + q, sb, w);
        }
    } else {
        const size_t soff = static_cast<size_t>(slot) * ctx.st->row_stride + sb;
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            std::memcpy(dst[p0 + q] + doff, ctx.st->pool_plane[p0 + q] + soff, w);
        }
    }
}

template <typename Traits>
inline void xor_rep_tile(const DecodeContext& ctx,
                         uint8_t* const dst[4],
                         uint32_t dst_row,
                         size_t dst_stride,
                         uint32_t sel_idx,
                         uint32_t g,
                         size_t sb,
                         size_t w) noexcept {
    constexpr uint32_t kPlanes = tier_planes(Traits::kTier);
    const uint32_t p0 = g * kPlanes;
    const size_t doff = static_cast<size_t>(dst_row) * dst_stride;
    const uint32_t slot = ctx.sel_slots[sel_idx];
    if (ctx.direct_wire) {
        const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
        const size_t rlen = ctx.rep_wire_lens[slot];
        const size_t L = ctx.st->plane_bytes;
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            xor_wire_plane_slice(*ctx.kt, dst[p0 + q] + doff, rptr, rlen, L, p0 + q, sb, w);
        }
    } else {
        const size_t soff = static_cast<size_t>(slot) * ctx.st->row_stride + sb;
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            ctx.kt->xor_buf(dst[p0 + q] + doff, ctx.st->pool_plane[p0 + q] + soff, w);
        }
    }
}

template <typename Traits>
inline void load_scale_src_tile(const DecodeContext& ctx,
                                uint8_t* const dst[4],
                                uint32_t dst_row,
                                size_t dst_stride,
                                uint32_t src_id,
                                uint32_t g,
                                size_t sb,
                                size_t w,
                                typename Traits::Elem coeff) noexcept {
    const size_t doff = static_cast<size_t>(dst_row) * dst_stride;
    if (ctx.direct_wire) {
        const uint8_t* const wptr = ctx.src_wire_ptrs[src_id];
        const size_t S = ctx.st->packet_bytes;
        const size_t L = ctx.st->plane_bytes;
        if constexpr (Traits::kTier == Tier::Tier8) {
            load_scale_wire_gf8(*ctx.kt, dst[g] + doff, wptr, S, L, g, sb, w, coeff);
        } else if constexpr (Traits::kTier == Tier::Tier16) {
            const uint32_t p0 = g * 2u;
            load_scale_pair_wire_gf16(*ctx.kt, dst[p0] + doff, dst[p0 + 1u] + doff,
                                      wptr, S, L, p0, sb, w, coeff);
        } else {
            uint8_t* const d4[4] = {
                dst[0] + doff, dst[1] + doff, dst[2] + doff, dst[3] + doff,
            };
            load_scale_wire_gf32(*ctx.kt, d4, wptr, S, L, sb, w, coeff);
        }
    } else {
        const uint32_t pslot = ctx.st->src_slot[src_id];
        Traits::scale_row_strided(*ctx.kt, dst, dst_row, dst_stride, 0u,
                                  ctx.st->pool_plane, pslot, ctx.st->row_stride, sb,
                                  g, coeff, w);
    }
}

template <typename Traits>
inline void load_scale_rep_tile(const DecodeContext& ctx,
                                uint8_t* const dst[4],
                                uint32_t dst_row,
                                size_t dst_stride,
                                uint32_t sel_idx,
                                uint32_t g,
                                size_t sb,
                                size_t w,
                                typename Traits::Elem coeff) noexcept {
    const size_t doff = static_cast<size_t>(dst_row) * dst_stride;
    const uint32_t slot = ctx.sel_slots[sel_idx];
    if (ctx.direct_wire) {
        const uint8_t* const rptr = ctx.rep_wire_ptrs[slot];
        const size_t rlen = ctx.rep_wire_lens[slot];
        const size_t L = ctx.st->plane_bytes;
        if constexpr (Traits::kTier == Tier::Tier8) {
            load_scale_wire_gf8(*ctx.kt, dst[g] + doff, rptr, rlen, L, g, sb, w, coeff);
        } else if constexpr (Traits::kTier == Tier::Tier16) {
            const uint32_t p0 = g * 2u;
            load_scale_pair_wire_gf16(*ctx.kt, dst[p0] + doff, dst[p0 + 1u] + doff,
                                      rptr, rlen, L, p0, sb, w, coeff);
        } else {
            uint8_t* const d4[4] = {
                dst[0] + doff, dst[1] + doff, dst[2] + doff, dst[3] + doff,
            };
            load_scale_wire_gf32(*ctx.kt, d4, rptr, rlen, L, sb, w, coeff);
        }
    } else {
        Traits::scale_row_strided(*ctx.kt, dst, dst_row, dst_stride, 0u,
                                  ctx.st->pool_plane, slot, ctx.st->row_stride, sb,
                                  g, coeff, w);
    }
}

template <typename Traits>
inline void store_out_tile(const DecodeContext& ctx,
                           uint8_t* out_wire,
                           const uint8_t* const src[4],
                           uint32_t src_row,
                           size_t src_stride,
                           uint32_t g,
                           size_t sb,
                           size_t w) noexcept {
    constexpr uint32_t kPlanes = tier_planes(Traits::kTier);
    const uint32_t p0 = g * kPlanes;
    const size_t soff = static_cast<size_t>(src_row) * src_stride;
    const size_t S = ctx.st->packet_bytes;
    const size_t L = ctx.st->plane_bytes;
    for (uint32_t q = 0u; q < kPlanes; ++q) {
        store_wire_plane_slice(out_wire, S, L, p0 + q, sb, src[p0 + q] + soff, w);
    }
}

template <typename Traits>
inline void store_scale_out_tile(const DecodeContext& ctx,
                                 uint8_t* out_wire,
                                 const uint8_t* const src[4],
                                 uint32_t src_row,
                                 size_t src_stride,
                                 uint32_t g,
                                 size_t sb,
                                 size_t w,
                                 typename Traits::Elem coeff) noexcept {
    const size_t soff = static_cast<size_t>(src_row) * src_stride;
    const size_t S = ctx.st->packet_bytes;
    const size_t L = ctx.st->plane_bytes;
    if constexpr (Traits::kTier == Tier::Tier8) {
        store_scale_wire_gf8(*ctx.kt, out_wire, S, L, g, sb, src[g] + soff, w, coeff);
    } else if constexpr (Traits::kTier == Tier::Tier16) {
        const uint32_t p0 = g * 2u;
        store_scale_pair_wire_gf16(*ctx.kt, out_wire, S, L, p0, sb,
                                   src[p0] + soff, src[p0 + 1u] + soff, w, coeff);
    } else {
        const uint8_t* const s4[4] = {
            src[0] + soff, src[1] + soff, src[2] + soff, src[3] + soff,
        };
        store_scale_wire_gf32(*ctx.kt, out_wire, S, L, s4, sb, w, coeff);
    }
}

template <typename Traits>
inline void xor_scale_out_tile(const DecodeContext& ctx,
                               uint8_t* out_wire,
                               const uint8_t* const src[4],
                               uint32_t src_row,
                               size_t src_stride,
                               uint32_t g,
                               size_t sb,
                               size_t w,
                               typename Traits::Elem coeff) noexcept {
    const size_t soff = static_cast<size_t>(src_row) * src_stride;
    const size_t S = ctx.st->packet_bytes;
    const size_t L = ctx.st->plane_bytes;
    if constexpr (Traits::kTier == Tier::Tier8) {
        xor_scale_wire_gf8(*ctx.kt, out_wire, S, L, g, sb, src[g] + soff, w, coeff);
    } else if constexpr (Traits::kTier == Tier::Tier16) {
        const uint32_t p0 = g * 2u;
        xor_scale_pair_wire_gf16(*ctx.kt, out_wire, S, L, p0, sb,
                                 src[p0] + soff, src[p0 + 1u] + soff, w, coeff);
    } else {
        const uint8_t* const s4[4] = {
            src[0] + soff, src[1] + soff, src[2] + soff, src[3] + soff,
        };
        xor_scale_wire_gf32(*ctx.kt, out_wire, S, L, s4, sb, w, coeff);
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

// [W2-MT] Sparse O(K log^2 K) work-aware CCD thread cap: floors CCD footprint with
// min(estimated_work_bytes, 15 MiB) so small-S sparse blocks (e.g. K=1024, S=64 -> 64 KiB
// payload, ~6.25 MiB sparse work) unlock 1-CCD 8T without spilling onto 2+ CCDs (>= 16 MiB).
[[nodiscard]] inline uint32_t effective_sparse_parallel_threads(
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
    const uint64_t sparse_1ccd_floor =
        std::min<uint64_t>(estimated_work_bytes, uint64_t{15u * 1024u * 1024u});
    uint64_t eff_footprint = std::max<uint64_t>(payload_footprint, sparse_1ccd_floor);
    if (static_cast<uint64_t>(ctx.cfg->parallel_min_work_bytes) < min_par_fp) {
        eff_footprint = std::max<uint64_t>(eff_footprint, min_par_fp);
    }
    const uint32_t cap = thresholds::ccd_thread_cap(eff_footprint, avail, zero_barrier_slabs);
    return std::max<uint32_t>(1u, cap);
}

// Zero-allocation stack adapter bounding any dispatched range [begin, end) to at most
// `max_threads` logical chunks so downstream `poly::*_par` helpers never wake more than
// `eff_threads` workers on a larger ThreadPool (e.g., max_parallel_threads < pool size
// or AUTO 1-CCD 8T on a 16T+ multi-CCD pool).
struct CappedParallelFor {
    ParallelForFn inner{};
    uint32_t max_threads = 1u;

    static void dispatch_fn(void* user_ctx,
                            size_t begin,
                            size_t end,
                            ParallelRangeFn task,
                            void* task_ctx) noexcept {
        if (begin >= end) {
            return;
        }
        const auto* self = static_cast<const CappedParallelFor*>(user_ctx);
        const size_t total = end - begin;
        const uint32_t cap = std::min<uint32_t>(self->max_threads, self->inner.num_threads);
        if (!self->inner.enabled() || cap <= 1u || total <= 1u) {
            task(task_ctx, uint32_t{0u}, begin, end);
            return;
        }
        if (total <= static_cast<size_t>(cap) && self->inner.num_threads <= cap) {
            self->inner.dispatch(self->inner.user_ctx, begin, end, task, task_ctx);
            return;
        }
        const size_t n_chunks = std::min<size_t>(total, static_cast<size_t>(cap));
        struct ChunkBridge {
            size_t orig_begin = 0u;
            size_t orig_total = 0u;
            size_t num_chunks = 1u;
            ParallelRangeFn inner_task = nullptr;
            void* inner_ctx = nullptr;
        } bridge{begin, total, n_chunks, task, task_ctx};

        auto run_chunks = [](void* bctx, uint32_t /*wid*/, size_t cb, size_t ce) noexcept {
            if (cb >= ce) {
                return;
            }
            const auto* br = static_cast<const ChunkBridge*>(bctx);
            const size_t quot = br->orig_total / br->num_chunks;
            const size_t rem = br->orig_total % br->num_chunks;
            const size_t ib = br->orig_begin + cb * quot + std::min<size_t>(cb, rem);
            const size_t ie = br->orig_begin + ce * quot + std::min<size_t>(ce, rem);
            if (ib < ie) {
                br->inner_task(br->inner_ctx, static_cast<uint32_t>(cb), ib, ie);
            }
        };
        self->inner.dispatch(self->inner.user_ctx, size_t{0u}, n_chunks, run_chunks, &bridge);
    }

    [[nodiscard]] ParallelForFn fn() noexcept {
        const uint32_t cap = std::min<uint32_t>(max_threads, inner.num_threads);
        if (!inner.enabled() || cap <= 1u) {
            return ParallelForFn{};
        }
        return ParallelForFn(&CappedParallelFor::dispatch_fn, this, cap);
    }
};

// Parallel helper over (plane_group, byte_slab) pairs with Exp 6 CCD thread capping.
template <typename Traits, typename Fn>
void dispatch_plane_slabs_width(const DecodeContext& ctx,
                                size_t total_width,
                                uint64_t estimated_work_bytes,
                                Fn&& fn) noexcept {
    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);

    const uint32_t eff_threads =
        effective_parallel_threads(ctx, estimated_work_bytes, /*zero_barrier_slabs=*/true);
    if (eff_threads <= 1u) {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            fn(g, size_t{0u}, total_width);
        }
        return;
    }

    const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kGroups);
    const size_t num_slabs = compute_slab_count(total_width, min_slab, target_slabs);
    const size_t total_tasks = static_cast<size_t>(kGroups) * num_slabs;
    if (total_tasks <= 1u) {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            fn(g, size_t{0u}, total_width);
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
            compute_slab_bounds(total_width, num_slabs, s, b0, b1);
            if (b0 < b1) {
                fn(g, b0, b1);
            }
        }
    });
}

template <typename Traits, typename Fn>
void dispatch_plane_slabs(const DecodeContext& ctx,
                          uint64_t estimated_work_bytes,
                          Fn&& fn) noexcept {
    dispatch_plane_slabs_width<Traits>(ctx, ctx.st->simd_bytes, estimated_work_bytes,
                                       static_cast<Fn&&>(fn));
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

// Execute base-tier unweighted IFFT_0 locally on a worker's compact tile [0, w)
// owned by plane group `g` (zero cross-thread barrier even when base_tier < Traits::kTier!).
template <typename Traits>
inline void run_base_tier_ifft_local(const KernelTable& kt,
                                     Tier base_tier,
                                     uint8_t* const local_g[4],
                                     size_t tile_stride,
                                     uint32_t g,
                                     uint32_t log_t,
                                     uint32_t valid_count,
                                     const uint8_t* active_mask,
                                     bool use_full_ifft,
                                     size_t w) noexcept {
    if (log_t == 0u || w == 0u) {
        return;
    }
    constexpr uint32_t kPlanes = tier_planes(Traits::kTier);
    const uint32_t p0 = g * kPlanes;
    if (base_tier == Tier::Tier8) {
        for (uint32_t q = 0u; q < kPlanes; ++q) {
            if (use_full_ifft) {
                kt.ifft_gf8(local_g[p0 + q], tile_stride, log_t, uint8_t{0u}, 0u, w);
            } else {
                kt.ifft_pruned_gf8(local_g[p0 + q], tile_stride, log_t, uint8_t{0u},
                                   valid_count, active_mask, 0u, w);
            }
        }
    } else if (base_tier == Tier::Tier16) {
        for (uint32_t q = 0u; q < kPlanes; q += 2u) {
            if (use_full_ifft) {
                kt.ifft_gf16(make_slab2(local_g[p0 + q], local_g[p0 + q + 1u], tile_stride),
                             log_t, uint16_t{0u}, 0u, w);
            } else {
                kt.ifft_pruned_gf16(make_slab2(local_g[p0 + q], local_g[p0 + q + 1u], tile_stride),
                                    log_t, uint16_t{0u}, valid_count, active_mask, 0u, w);
            }
        }
    } else {
        if (use_full_ifft) {
            kt.ifft_gf32(make_slab4(local_g[0], local_g[1], local_g[2], local_g[3], tile_stride),
                         log_t, uint32_t{0u}, 0u, w);
        } else {
            kt.ifft_pruned_gf32(
                make_slab4(local_g[0], local_g[1], local_g[2], local_g[3], tile_stride),
                log_t, uint32_t{0u}, valid_count, active_mask, 0u, w);
        }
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
#if !defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) || !CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    (void)test_cap;
    return fn(scratch);
#else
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
#endif
}

// ============================================================================
// Tiled Cauchy Matrix Multiply Helper:
//   dst[a] = (init_accum ? dst[a] : 0) ^ sum_c (row_scale[a] * col_scale[c] / (dst_omega[a] ^ src_omega[c])) * src[c]
// ============================================================================

// Conflict-free L1-resident consecutive-vector streaming for low-NR (E == 1) large-width
// RegimeA_Direct: streams 4-8 KiB consecutive bytes from one source at a time into L1-resident
// destination tiles, eliminating 4 KiB/64 KiB set-conflict & DTLB storms with 0 extra scratch!
template <typename Traits>
void direct_low_nr_stream(const kernels::KernelTable& kt,
                          uint8_t* const* const dst_ptrs[4],
                          uint32_t num_dst,
                          const uint8_t* const* const src_ptrs[4],
                          uint32_t num_src,
                          const typename Traits::Elem* mat_rm,
                          uint32_t g,
                          size_t b0,
                          size_t b1,
                          bool accum) noexcept {
    if (num_dst == 0u || num_src == 0u || b0 >= b1) {
        return;
    }
    constexpr size_t kLowNrTile =
        (Traits::kTier == Tier::Tier8) ? size_t{8192u} : size_t{4096u};
    for (size_t tb = b0; tb < b1; tb += kLowNrTile) {
        const size_t tw = std::min<size_t>(kLowNrTile, b1 - tb);
        for (uint32_t c = 0u; c < num_src; ++c) {
            const bool do_acc = accum || (c > 0u);
            if constexpr (Traits::kTier == Tier::Tier8) {
                const uint8_t* const sp = src_ptrs[g][c] + tb;
                for (uint32_t a = 0u; a < num_dst; ++a) {
                    const uint8_t coef = mat_rm[static_cast<size_t>(a) * num_src + c];
                    uint8_t* const dp = dst_ptrs[g][a] + tb;
                    if (do_acc) {
                        kt.mul_add_gf8(dp, sp, coef, tw);
                    } else {
                        kt.scale_gf8(dp, sp, coef, tw);
                    }
                }
            } else if constexpr (Traits::kTier == Tier::Tier16) {
                const uint32_t p0 = g * 2u;
                const uint8_t* const sp0 = src_ptrs[p0][c] + tb;
                const uint8_t* const sp1 = src_ptrs[p0 + 1u][c] + tb;
                for (uint32_t a = 0u; a < num_dst; ++a) {
                    const uint16_t coef = mat_rm[static_cast<size_t>(a) * num_src + c];
                    uint8_t* const dp0 = dst_ptrs[p0][a] + tb;
                    uint8_t* const dp1 = dst_ptrs[p0 + 1u][a] + tb;
                    if (do_acc) {
                        kt.mul_add_gf16(dp0, dp1, sp0, sp1, coef, tw);
                    } else {
                        kt.scale_gf16(dp0, dp1, sp0, sp1, coef, tw);
                    }
                }
            } else {
                const uint8_t* const s4[4] = {
                    src_ptrs[0][c] + tb, src_ptrs[1][c] + tb,
                    src_ptrs[2][c] + tb, src_ptrs[3][c] + tb,
                };
                for (uint32_t a = 0u; a < num_dst; ++a) {
                    const uint32_t coef = mat_rm[static_cast<size_t>(a) * num_src + c];
                    uint8_t* const d4[4] = {
                        dst_ptrs[0][a] + tb, dst_ptrs[1][a] + tb,
                        dst_ptrs[2][a] + tb, dst_ptrs[3][a] + tb,
                    };
                    if (do_acc) {
                        kt.mul_add_gf32(d4, s4, coef, tw);
                    } else {
                        kt.scale_gf32(d4, s4, coef, tw);
                    }
                }
            }
        }
    }
}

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
                                             size_t max_bytes_clamp = 0u,
                                             size_t explicit_width = 0u) noexcept {
    using Elem = typename Traits::Elem;
    if (num_dst == 0u) {
        return Status::Ok;
    }
    if (num_src == 0u) {
        if (!initial_accumulate) {
            const size_t base_w = (explicit_width > 0u) ? explicit_width : ctx.st->simd_bytes;
            const size_t clear_w =
                (max_bytes_clamp > 0u) ? std::min<size_t>(base_w, max_bytes_clamp) : base_w;
            if (clear_w > 0u) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (dst_ptrs[q] != nullptr) {
                        for (uint32_t a = 0u; a < num_dst; ++a) {
                            std::memset(dst_ptrs[q][a], 0, clear_w);
                        }
                    }
                }
            }
        }
        return Status::Ok;
    }

    const size_t test_cap = detail::fountain_test_cauchy_matmul_cap();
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

            const size_t dispatch_w =
                (explicit_width > 0u) ? explicit_width : ctx.st->simd_bytes;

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
                                    static_cast<uint64_t>(dispatch_w)),
                        4ull);

                    // Conflict-free L2 micro-panel path (a63-2 P1-2) for large borrowed-wire
                    // packets (L >= 2048 B, e.g. S >= 8 KiB) with cur_r in [2, 32]: packs 32
                    // sources at a time with alias-free pitch inside existing active_scratch
                    // (+0 B required_workspace_bytes; falls back cleanly on tight scratch).
                    bool ran_packed_panels = false;
                    if (test_cap == 0u && ctx.direct_wire && dispatch_w >= size_t{2048u} &&
                        cur_r >= 2u && cur_r <= 32u && cur_c >= 4u) {
                        constexpr uint32_t kGroups = Traits::kPlaneGroups;
                        constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
                        constexpr uint32_t kPanelCols = 32u;
                        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
                        const uint32_t eff_threads = effective_parallel_threads(
                            ctx, work_bytes, /*zero_barrier_slabs=*/true);
                        size_t num_slabs = 1u;
                        size_t total_tasks = static_cast<size_t>(kGroups);
                        size_t dispatch_chunks = 1u;
                        if (eff_threads > 1u) {
                            const uint32_t target_slabs =
                                std::max<uint32_t>(1u, eff_threads / kGroups);
                            num_slabs = compute_slab_count(dispatch_w, min_slab, target_slabs);
                            total_tasks = static_cast<size_t>(kGroups) * num_slabs;
                            if (total_tasks > 1u) {
                                dispatch_chunks = std::min<size_t>(
                                    total_tasks, static_cast<size_t>(eff_threads));
                            }
                        }
                        const size_t max_w = max_slab_width(dispatch_w, num_slabs);
                        if (max_w >= size_t{2048u}) {
                            const size_t tw_cap =
                                (Traits::kTier == Tier::Tier32) ? size_t{2048u} : size_t{4096u};
                            const size_t panel_tw = std::min<size_t>(tw_cap, max_w);
                            const size_t pitch = alias_free_row_stride(
                                align_up(panel_tw, kCacheLineBytes), kCacheLineBytes);
                            const size_t w_pack_plane = static_cast<size_t>(kPanelCols) * pitch;
                            const size_t w_pack_bytes = kPlanes * w_pack_plane;
                            const size_t w_sub_elems =
                                static_cast<size_t>(cur_r) * static_cast<size_t>(kPanelCols);
                            const size_t w_dst_ptrs_n = kPlanes * static_cast<size_t>(cur_r);
                            const size_t w_src_ptrs_n = kPlanes * static_cast<size_t>(kPanelCols);
                            size_t need_bytes = 0u;
                            const bool fit_ok =
                                pitch > 0u &&
                                aligned_add_checked(need_bytes, dispatch_chunks * w_pack_bytes) &&
                                aligned_add_checked(
                                    need_bytes, dispatch_chunks * w_sub_elems * sizeof(Elem)) &&
                                aligned_add_checked(
                                    need_bytes,
                                    dispatch_chunks * w_dst_ptrs_n * sizeof(uint8_t*)) &&
                                aligned_add_checked(
                                    need_bytes,
                                    dispatch_chunks * w_src_ptrs_n * sizeof(const uint8_t*)) &&
                                need_bytes <= aligned_remaining_bytes(active_scratch);
                            if (fit_ok) {
                                Workspace::Scope pack_scope(active_scratch);
                                uint8_t* const pack_pool =
                                    active_scratch.alloc<uint8_t>(dispatch_chunks * w_pack_bytes);
                                Elem* const sub_mat_pool =
                                    active_scratch.alloc<Elem>(dispatch_chunks * w_sub_elems);
                                uint8_t** const dst_ptr_pool =
                                    active_scratch.alloc<uint8_t*>(dispatch_chunks * w_dst_ptrs_n);
                                const uint8_t** const src_ptr_pool =
                                    active_scratch.alloc<const uint8_t*>(
                                        dispatch_chunks * w_src_ptrs_n);
                                if (pack_pool && sub_mat_pool && dst_ptr_pool && src_ptr_pool) {
                                    auto run_packed_worker = [&](size_t wid, uint32_t g,
                                                                 size_t b0, size_t b1) noexcept {
                                        const size_t eff_b1 =
                                            (max_bytes_clamp > 0u)
                                                ? std::min(b1, max_bytes_clamp)
                                                : b1;
                                        if (b0 >= eff_b1) {
                                            return;
                                        }
                                        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
                                        uint8_t* const wp_base = pack_pool + wid * w_pack_bytes;
                                        Elem* const w_sub_mat = sub_mat_pool + wid * w_sub_elems;
                                        uint8_t** const wd_base =
                                            dst_ptr_pool + wid * w_dst_ptrs_n;
                                        const uint8_t** const ws_base =
                                            src_ptr_pool + wid * w_src_ptrs_n;

                                        uint8_t* w_pack[4] = {nullptr, nullptr, nullptr, nullptr};
                                        uint8_t* const* w_dst_arr[4] = {
                                            nullptr, nullptr, nullptr, nullptr};
                                        const uint8_t* const* w_src_arr[4] = {
                                            nullptr, nullptr, nullptr, nullptr};
                                        for (size_t q = 0u; q < kPlanes; ++q) {
                                            w_pack[q] = wp_base + q * w_pack_plane;
                                            uint8_t** const dq =
                                                wd_base + q * static_cast<size_t>(cur_r);
                                            const uint8_t** const sq =
                                                ws_base + q * static_cast<size_t>(kPanelCols);
                                            for (uint32_t j = 0u; j < kPanelCols; ++j) {
                                                sq[j] = w_pack[q] + static_cast<size_t>(j) * pitch;
                                            }
                                            w_dst_arr[p0 + q] = dq;
                                            w_src_arr[p0 + q] = sq;
                                        }

                                        for (size_t tb = b0; tb < eff_b1; tb += panel_tw) {
                                            const size_t tw =
                                                std::min<size_t>(panel_tw, eff_b1 - tb);
                                            for (size_t q = 0u; q < kPlanes; ++q) {
                                                uint8_t** const dq =
                                                    wd_base + q * static_cast<size_t>(cur_r);
                                                for (uint32_t a = 0u; a < cur_r; ++a) {
                                                    dq[a] = tile_dst_ptrs[p0 + q][a] + tb;
                                                }
                                            }
                                            for (uint32_t bc0 = 0u; bc0 < cur_c;
                                                 bc0 += kPanelCols) {
                                                const uint32_t bc =
                                                    std::min<uint32_t>(kPanelCols, cur_c - bc0);
                                                for (uint32_t a = 0u; a < cur_r; ++a) {
                                                    std::memcpy(
                                                        w_sub_mat + static_cast<size_t>(a) * bc,
                                                        mat_tile +
                                                            static_cast<size_t>(a) * cur_c + bc0,
                                                        static_cast<size_t>(bc) * sizeof(Elem));
                                                }
                                                for (size_t q = 0u; q < kPlanes; ++q) {
                                                    for (uint32_t j = 0u; j < bc; ++j) {
                                                        std::memcpy(
                                                            w_pack[q] +
                                                                static_cast<size_t>(j) * pitch,
                                                            tile_src_ptrs[p0 + q][bc0 + j] + tb,
                                                            tw);
                                                    }
                                                }
                                                const bool sub_accum = accum || (bc0 > 0u);
                                                Traits::matmul(*ctx.kt, w_dst_arr, cur_r,
                                                               w_src_arr, bc, w_sub_mat, g, 0u, tw,
                                                               sub_accum);
                                            }
                                        }
                                    };

                                    if (dispatch_chunks <= 1u) {
                                        for (uint32_t g = 0u; g < kGroups; ++g) {
                                            run_packed_worker(0u, g, 0u, dispatch_w);
                                        }
                                    } else {
                                        ctx.parallel_for.run(
                                            dispatch_chunks, [&](size_t cb, size_t ce) noexcept {
                                                if (cb >= ce) return;
                                                const size_t q = total_tasks / dispatch_chunks;
                                                const size_t r = total_tasks % dispatch_chunks;
                                                const size_t tb_t = cb * q + std::min(cb, r);
                                                const size_t te_t = ce * q + std::min(ce, r);
                                                for (size_t task = tb_t; task < te_t; ++task) {
                                                    const uint32_t g =
                                                        static_cast<uint32_t>(task / num_slabs);
                                                    const size_t s = task % num_slabs;
                                                    size_t b0 = 0u;
                                                    size_t b1 = 0u;
                                                    compute_slab_bounds(dispatch_w, num_slabs, s,
                                                                        b0, b1);
                                                    run_packed_worker(cb, g, b0, b1);
                                                }
                                            });
                                    }
                                    ran_packed_panels = true;
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                                    detail::fountain_diag_inc(detail::kDiagDirectPacked);
#endif
                                } else {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                                    detail::fountain_diag_inc(detail::kDiagDirectPackedFallback);
#endif
                                }
                            } else {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                                detail::fountain_diag_inc(detail::kDiagDirectPackedFallback);
#endif
                            }
                        }
                    }

                    if (!ran_packed_panels) {
                        dispatch_plane_slabs_width<Traits>(
                            ctx, dispatch_w, work_bytes,
                            [&](uint32_t g, size_t b0, size_t b1) noexcept {
                                const size_t eff_b1 =
                                    (max_bytes_clamp > 0u) ? std::min(b1, max_bytes_clamp) : b1;
                                if (b0 < eff_b1) {
                                    if (cur_r == 1u && eff_b1 - b0 >= size_t{2048u}) {
                                        direct_low_nr_stream<Traits>(
                                            *ctx.kt, tile_dst_ptrs, 1u, tile_src_ptrs, cur_c,
                                            mat_tile, g, b0, eff_b1, accum);
                                    } else {
                                        Traits::matmul(*ctx.kt, tile_dst_ptrs, cur_r,
                                                       tile_src_ptrs, cur_c, mat_tile, g, b0,
                                                       eff_b1, accum);
                                    }
                                }
                            });
                    }
                }
            }

            return Status::Ok;
        });
}

// ============================================================================
// Regime A: Direct Swap-Ratio Eq. (2) Tiled Cauchy Solve (1 <= e_0 <= tau_direct)
//   - 4B-aligned S: zero-copy direct wire/pool -> out_src_ptrs[L_0] matmul.
//   - Odd S: zero-copy vertical <= 256 B column-slab matmul -> clamped out_src_ptrs[L_0].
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
    const bool aligned_s = ((S & size_t{3u}) == 0u);
    const auto* const ps = static_cast<const PlanScalars<Elem>*>(ctx.plan_scalars);

    // ------------------------------------------------------------------------
    // Ultra-fast e_0 == 1 closed-form path:
    //   D_l = ((wr ^ wl) / s_t(wr)) * R_r  ^  sum_{m in S_0} ((wr ^ wl) / (wm ^ wr)) * D_m
    // ------------------------------------------------------------------------
    if (e0 == 1u) {
        const Elem* coeffs = nullptr;
        if (ps != nullptr && ctx.plan_kind == PlanScalarKind::DirectE1 && ps->e1_coeffs != nullptr) {
            coeffs = ps->e1_coeffs;
        } else {
            const Elem wl = Traits::omega(ctx.L0[0]);
            const Elem wr = Traits::omega(ctx.sel_coords[0]);
            const Elem diff_lr = static_cast<Elem>(wl ^ wr);
            const Elem st_r = Traits::eval_s_coord(log_t, ctx.sel_coords[0]);

            Elem* const denom = ctx.scratch->alloc<Elem>(K);
            Elem* const coeffs_mut = ctx.scratch->alloc<Elem>(K);
            if (denom == nullptr || coeffs_mut == nullptr) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t i = 0u; i < num_sys; ++i) {
                denom[i] = static_cast<Elem>(Traits::omega(ctx.S0[i]) ^ wr);
            }
            denom[num_sys] = st_r;
            Traits::batch_inv(denom, coeffs_mut, K);
            for (uint32_t c = 0u; c < K; ++c) {
                coeffs_mut[c] = Traits::mul(diff_lr, coeffs_mut[c]);
            }
            coeffs = coeffs_mut;
        }

        if (aligned_s) {
            uint8_t* dst_row_storage[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* const* dst_ptrs[4] = {
                &dst_row_storage[0], &dst_row_storage[1], &dst_row_storage[2], &dst_row_storage[3],
            };
            const uint8_t** src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (uint32_t q = 0u; q < 4u; ++q) {
                dst_row_storage[q] = ctx.out_src_ptrs[ctx.L0[0]] + static_cast<size_t>(q) * L;
                src_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(K);
                if (!src_ptrs[q]) {
                    return Status::WorkspaceTooSmall;
                }
                if (ctx.direct_wire) {
                    const size_t q_off = static_cast<size_t>(q) * L;
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        src_ptrs[q][i] = ctx.src_wire_ptrs[ctx.S0[i]] + q_off;
                    }
                    src_ptrs[q][num_sys] = ctx.rep_wire_ptrs[ctx.sel_slots[0]] + q_off;
                } else {
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        src_ptrs[q][i] = ctx.st->pool_plane[q] +
                                         static_cast<size_t>(ctx.st->src_slot[ctx.S0[i]]) * row_stride;
                    }
                    src_ptrs[q][num_sys] = ctx.st->pool_plane[q] +
                                           static_cast<size_t>(ctx.sel_slots[0]) * row_stride;
                }
            }
            const uint64_t work_bytes = mul_sat_u64(
                mul_sat_u64(static_cast<uint64_t>(K), static_cast<uint64_t>(L)), 4ull);
            dispatch_plane_slabs_width<Traits>(
                ctx, L, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                    if (b0 < b1) {
                        if (b1 - b0 >= size_t{2048u}) {
                            direct_low_nr_stream<Traits>(*ctx.kt, dst_ptrs, 1u, src_ptrs, K,
                                                         coeffs, g, b0, b1, false);
                        } else {
                            Traits::matmul(*ctx.kt, dst_ptrs, 1u, src_ptrs, K, coeffs, g, b0, b1,
                                           false);
                        }
                    }
                });
            return Status::Ok;
        }

        // Odd-S e0 == 1: vertical <= 256 B tile -> clamped store to out_src_ptrs[L0[0]].
        constexpr uint32_t kGroups = Traits::kPlaneGroups;
        constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
        const uint64_t work_bytes = mul_sat_u64(
            mul_sat_u64(static_cast<uint64_t>(K), static_cast<uint64_t>(L)), 4ull);
        const uint32_t eff_threads =
            effective_parallel_threads(ctx, work_bytes, /*zero_barrier_slabs=*/true);
        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
        size_t num_slabs = 1u;
        size_t total_tasks = static_cast<size_t>(kGroups);
        size_t dispatch_chunks = 1u;
        if (eff_threads > 1u) {
            const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kGroups);
            num_slabs = compute_slab_count(L, min_slab, target_slabs);
            total_tasks = static_cast<size_t>(kGroups) * num_slabs;
            if (total_tasks > 1u) {
                dispatch_chunks =
                    std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
            }
        }

        const size_t max_w = max_slab_width(L, num_slabs);
        size_t w_tile = std::min<size_t>(max_w, kSparseMergeMaxTileBytes);
        size_t w_stride = std::max<size_t>(kCacheLineBytes, align_up(w_tile, kCacheLineBytes));
        const size_t src_rows_per_worker = ctx.direct_wire ? static_cast<size_t>(K) : size_t{0u};
        static_assert(kWorkspaceAlignment % sizeof(uint8_t*) == 0u,
                      "Workspace alignment must be a multiple of pointer size");
        constexpr size_t kPtrsPerLine =
            std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));
        const size_t ptr_elems_per_worker =
            align_up(kPlanes * static_cast<size_t>(K), kPtrsPerLine);
        size_t per_worker_data = 0u;
        size_t data_pool_bytes = 0u;
        size_t all_ptr_elems = 0u;
        for (;;) {
            size_t data_bytes = 0u;
            size_t ptr_bytes = 0u;
            size_t req_total = 0u;
            const size_t avail_aligned = aligned_remaining_bytes(*ctx.scratch);
            const bool ok =
                mul_checked(kPlanes * (src_rows_per_worker + size_t{1u}), w_stride, data_bytes) &&
                data_bytes <= std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) &&
                mul_checked(dispatch_chunks, align_up(data_bytes, kWorkspaceAlignment),
                            data_pool_bytes) &&
                mul_checked(dispatch_chunks, ptr_elems_per_worker, all_ptr_elems) &&
                mul_checked(all_ptr_elems, sizeof(const uint8_t*), ptr_bytes) &&
                aligned_add_checked(req_total, data_pool_bytes) &&
                aligned_add_checked(req_total, ptr_bytes) &&
                req_total <= avail_aligned;
            if (ok) {
                per_worker_data = align_up(data_bytes, kWorkspaceAlignment);
                break;
            }
            if (w_tile > kCacheLineBytes) {
                w_tile = std::max<size_t>(kCacheLineBytes, (w_tile / 2u) & ~size_t{63u});
                w_stride = align_up(w_tile, kCacheLineBytes);
            } else if (dispatch_chunks > 1u) {
                dispatch_chunks = 1u;
                num_slabs = 1u;
                total_tasks = static_cast<size_t>(kGroups);
            } else {
                return Status::WorkspaceTooSmall;
            }
        }

        uint8_t* const worker_pool =
            static_cast<uint8_t*>(ctx.scratch->alloc_bytes(data_pool_bytes, kWorkspaceAlignment));
        const uint8_t** const src_ptr_pool = ctx.scratch->alloc<const uint8_t*>(all_ptr_elems);
        if (!worker_pool || !src_ptr_pool) {
            return Status::WorkspaceTooSmall;
        }
        const size_t one_src_plane = src_rows_per_worker * w_stride;

        auto run_e1_worker = [&](size_t wid, uint32_t g, size_t b0, size_t b1) noexcept {
            uint8_t* const wbase = worker_pool + wid * per_worker_data;
            const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
            uint8_t* dst_slab[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* src_slab[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* dst_one[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* const* dst_ptrs[4] = {&dst_one[0], &dst_one[1], &dst_one[2], &dst_one[3]};
            const uint8_t** src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            const uint8_t** const pbase = src_ptr_pool + wid * ptr_elems_per_worker;
            for (size_t q = 0u; q < kPlanes; ++q) {
                dst_slab[p0 + q] = wbase + q * w_stride;
                dst_one[p0 + q] = dst_slab[p0 + q];
                src_ptrs[p0 + q] = pbase + q * static_cast<size_t>(K);
                if (ctx.direct_wire) {
                    src_slab[p0 + q] = wbase + kPlanes * w_stride + q * one_src_plane;
                    for (uint32_t c = 0u; c < K; ++c) {
                        src_ptrs[p0 + q][c] = src_slab[p0 + q] + static_cast<size_t>(c) * w_stride;
                    }
                }
            }
            for (size_t sb = b0; sb < b1; sb += w_tile) {
                const size_t w = std::min<size_t>(w_tile, b1 - sb);
                if (ctx.direct_wire) {
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        load_src_tile<Traits>(ctx, src_slab, i, w_stride, ctx.S0[i], g, sb, w);
                    }
                    load_rep_tile<Traits>(ctx, src_slab, num_sys, w_stride, 0u, g, sb, w);
                } else {
                    for (size_t q = 0u; q < kPlanes; ++q) {
                        const uint8_t* const pl = ctx.st->pool_plane[p0 + q];
                        for (uint32_t i = 0u; i < num_sys; ++i) {
                            src_ptrs[p0 + q][i] =
                                pl + static_cast<size_t>(ctx.st->src_slot[ctx.S0[i]]) * row_stride +
                                sb;
                        }
                        src_ptrs[p0 + q][num_sys] =
                            pl + static_cast<size_t>(ctx.sel_slots[0]) * row_stride + sb;
                    }
                }
                Traits::matmul(*ctx.kt, dst_ptrs, 1u, src_ptrs, K, coeffs, g, 0u, w, false);
                store_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[0]], dst_slab, 0u, w_stride,
                                       g, sb, w);
            }
        };

        if (dispatch_chunks <= 1u) {
            for (uint32_t g = 0u; g < kGroups; ++g) {
                run_e1_worker(0u, g, 0u, L);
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
                    compute_slab_bounds(L, num_slabs, s, b0, b1);
                    if (b0 < b1) {
                        run_e1_worker(cb, g, b0, b1);
                    }
                }
            });
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // General e_0 >= 2 scalar locator weights (identical across aligned & odd S)
    // ------------------------------------------------------------------------
    const Elem* dst_omega = nullptr;
    const Elem* src_omega = nullptr;
    const Elem* row_scale = nullptr;
    const Elem* col_scale = nullptr;
    const Elem* precomp_direct_mat = nullptr;
    if (ps != nullptr && ctx.plan_kind == PlanScalarKind::DirectGeneral &&
        ps->direct_dst_omega != nullptr) {
        dst_omega = ps->direct_dst_omega;
        src_omega = ps->direct_src_omega;
        row_scale = ps->direct_row_scale;
        col_scale = ps->direct_col_scale;
        precomp_direct_mat = ps->direct_mat;
    } else {
        Elem* const dst_omega_mut = ctx.scratch->alloc<Elem>(e0);
        Elem* const src_omega_mut = ctx.scratch->alloc<Elem>(K);
        Elem* const row_scale_mut = ctx.scratch->alloc<Elem>(e0);
        Elem* const col_scale_mut = ctx.scratch->alloc<Elem>(K);
        Elem* const tmp_in = ctx.scratch->alloc<Elem>(std::max<uint32_t>(K, e0));
        Elem* const tmp_inv = ctx.scratch->alloc<Elem>(std::max<uint32_t>(K, e0));
        if (!dst_omega_mut || !src_omega_mut || !row_scale_mut || !col_scale_mut ||
            !tmp_in || !tmp_inv) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t a = 0u; a < e0; ++a) {
            dst_omega_mut[a] = Traits::omega(ctx.L0[a]);
        }
        for (uint32_t i = 0u; i < num_sys; ++i) {
            src_omega_mut[i] = Traits::omega(ctx.S0[i]);
        }
        for (uint32_t b = 0u; b < e0; ++b) {
            src_omega_mut[num_sys + b] = Traits::omega(ctx.sel_coords[b]);
        }

        if (e0 <= 8u) {
            Workspace::Scope loc8_scope(*ctx.scratch);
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
                const Elem wm = src_omega_mut[i];
                Elem lv = 1u;
                Elem rv = 1u;
                for (uint32_t a = 0u; a < e0; ++a) {
                    lv = Traits::mul(lv, static_cast<Elem>(wm ^ dst_omega_mut[a]));
                    rv = Traits::mul(rv, static_cast<Elem>(wm ^ src_omega_mut[num_sys + a]));
                }
                L_sys_val[i] = lv;
                R_sys_val[i] = rv;
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                const Elem wl = dst_omega_mut[a];
                Elem ld = 1u;
                Elem rl = 1u;
                for (uint32_t j = 0u; j < e0; ++j) {
                    if (j != a) {
                        ld = Traits::mul(ld, static_cast<Elem>(wl ^ dst_omega_mut[j]));
                    }
                    rl = Traits::mul(rl, static_cast<Elem>(wl ^ src_omega_mut[num_sys + j]));
                }
                L_deriv[a] = ld;
                R_at_L[a] = rl;
            }
            for (uint32_t b = 0u; b < e0; ++b) {
                const Elem wr = src_omega_mut[num_sys + b];
                Elem lr = 1u;
                Elem rd = 1u;
                for (uint32_t j = 0u; j < e0; ++j) {
                    lr = Traits::mul(lr, static_cast<Elem>(wr ^ dst_omega_mut[j]));
                    if (j != b) {
                        rd = Traits::mul(rd, static_cast<Elem>(wr ^ src_omega_mut[num_sys + j]));
                    }
                }
                L_at_R[b] = lr;
                R_deriv[b] = rd;
            }

            Traits::batch_inv(L_deriv, tmp_inv, e0);
            for (uint32_t a = 0u; a < e0; ++a) {
                row_scale_mut[a] = Traits::mul(R_at_L[a], tmp_inv[a]);
            }
            if (num_sys > 0u) {
                Traits::batch_inv(R_sys_val, tmp_inv, num_sys);
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    col_scale_mut[i] = Traits::mul(L_sys_val[i], tmp_inv[i]);
                }
            }
            for (uint32_t b = 0u; b < e0; ++b) {
                const Elem st_r = Traits::eval_s_coord(log_t, ctx.sel_coords[b]);
                tmp_in[b] = Traits::mul(st_r, R_deriv[b]);
            }
            Traits::batch_inv(tmp_in, tmp_inv, e0);
            for (uint32_t b = 0u; b < e0; ++b) {
                col_scale_mut[num_sys + b] = Traits::mul(L_at_R[b], tmp_inv[b]);
            }
        } else {
            Workspace::Scope loc_scope(*ctx.scratch);
            poly::SwapRatioLocators<Elem> loc{};
            if (!Traits::compute_swap_ratio_locators(T, ctx.L0, ctx.sel_coords, e0, loc, *ctx.scratch)) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                tmp_in[a] = loc.L_sys[ctx.L0[a]];
            }
            Traits::batch_inv(tmp_in, tmp_inv, e0);
            for (uint32_t a = 0u; a < e0; ++a) {
                row_scale_mut[a] = Traits::mul(loc.R_sys[ctx.L0[a]], tmp_inv[a]);
            }
            if (num_sys > 0u) {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    tmp_in[i] = loc.R_sys[ctx.S0[i]];
                }
                Traits::batch_inv(tmp_in, tmp_inv, num_sys);
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    col_scale_mut[i] = Traits::mul(loc.L_sys[ctx.S0[i]], tmp_inv[i]);
                }
            }
            for (uint32_t b = 0u; b < e0; ++b) {
                const Elem st_r = Traits::eval_s_coord(log_t, ctx.sel_coords[b]);
                tmp_in[b] = Traits::mul(st_r, loc.R_deriv_rep[b]);
            }
            Traits::batch_inv(tmp_in, tmp_inv, e0);
            for (uint32_t b = 0u; b < e0; ++b) {
                col_scale_mut[num_sys + b] = Traits::mul(loc.L_rep[b], tmp_inv[b]);
            }
        }
        dst_omega = dst_omega_mut;
        src_omega = src_omega_mut;
        row_scale = row_scale_mut;
        col_scale = col_scale_mut;
    }

    // 4B-aligned S: zero-copy direct matmul into out_src_ptrs[L_0]!
    if (aligned_s) {
        uint8_t** dst_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        const uint8_t** src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        for (uint32_t q = 0u; q < 4u; ++q) {
            dst_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
            src_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(K);
            if (!dst_ptrs[q] || !src_ptrs[q]) {
                return Status::WorkspaceTooSmall;
            }
            const size_t q_off = static_cast<size_t>(q) * L;
            for (uint32_t a = 0u; a < e0; ++a) {
                dst_ptrs[q][a] = ctx.out_src_ptrs[ctx.L0[a]] + q_off;
            }
            if (ctx.direct_wire) {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    src_ptrs[q][i] = ctx.src_wire_ptrs[ctx.S0[i]] + q_off;
                }
                for (uint32_t b = 0u; b < e0; ++b) {
                    src_ptrs[q][num_sys + b] = ctx.rep_wire_ptrs[ctx.sel_slots[b]] + q_off;
                }
            } else {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    src_ptrs[q][i] = ctx.st->pool_plane[q] +
                                     static_cast<size_t>(ctx.st->src_slot[ctx.S0[i]]) * row_stride;
                }
                for (uint32_t b = 0u; b < e0; ++b) {
                    src_ptrs[q][num_sys + b] =
                        ctx.st->pool_plane[q] + static_cast<size_t>(ctx.sel_slots[b]) * row_stride;
                }
            }
        }
        if (precomp_direct_mat != nullptr && detail::fountain_test_cauchy_matmul_cap() == 0u) {
            const uint64_t work_bytes = mul_sat_u64(
                mul_sat_u64(static_cast<uint64_t>(e0), static_cast<uint64_t>(K)),
                static_cast<uint64_t>(L) * 4ull);
            dispatch_plane_slabs_width<Traits>(
                ctx, L, work_bytes, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                    if (b0 < b1) {
                        if (e0 <= 4u && b1 - b0 >= size_t{2048u}) {
                            direct_low_nr_stream<Traits>(*ctx.kt, dst_ptrs, e0, src_ptrs, K,
                                                         precomp_direct_mat, g, b0, b1, false);
                        } else {
                            Traits::matmul(*ctx.kt, dst_ptrs, e0, src_ptrs, K, precomp_direct_mat,
                                           g, b0, b1, false);
                        }
                    }
                });
            return Status::Ok;
        }
        return run_tiled_cauchy_matmul<Traits>(
            ctx, dst_ptrs, dst_omega, row_scale, e0, src_ptrs, src_omega, col_scale, K, false, L,
            L);
    }

    // Odd-S e0 >= 2: vertical <= 256 B column-slab matmul -> clamped store to out_src_ptrs[L_0].
    const uint64_t full_elems = static_cast<uint64_t>(e0) * static_cast<uint64_t>(K);
    const size_t test_cap = detail::fountain_test_cauchy_matmul_cap();
    if (test_cap == 0u && full_elems <= static_cast<uint64_t>(kMaxCauchyTileElems)) {
        // Precompute e0 x K matrix in a scoped arena so any fallback rewinds mat_rm cleanly!
        Workspace::Scope odd_direct_mat_scope(*ctx.scratch);
        const Elem* mat_rm = precomp_direct_mat;
        bool mat_ready = (mat_rm != nullptr);
        if (!mat_ready) {
            Elem* const mat_rm_mut = ctx.scratch->alloc<Elem>(static_cast<size_t>(full_elems));
            if (mat_rm_mut) {
                Workspace::Scope dscope(*ctx.scratch);
                Elem* const denom = ctx.scratch->alloc<Elem>(static_cast<size_t>(full_elems));
                if (denom) {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const Elem da = dst_omega[a];
                        Elem* const drow = denom + static_cast<size_t>(a) * K;
                        for (uint32_t c = 0u; c < K; ++c) {
                            drow[c] = static_cast<Elem>(da ^ src_omega[c]);
                        }
                    }
                    Traits::batch_inv(denom, mat_rm_mut, static_cast<size_t>(full_elems));
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const Elem rs = row_scale[a];
                        Elem* const mrow = mat_rm_mut + static_cast<size_t>(a) * K;
                        for (uint32_t c = 0u; c < K; ++c) {
                            mrow[c] = Traits::mul(Traits::mul(rs, col_scale[c]), mrow[c]);
                        }
                    }
                    mat_rm = mat_rm_mut;
                    mat_ready = true;
                }
            }
        }
        if (mat_rm != nullptr) {

            if (mat_ready) {
                constexpr uint32_t kGroups = Traits::kPlaneGroups;
                constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
                const uint64_t work_bytes = mul_sat_u64(full_elems, static_cast<uint64_t>(L) * 4ull);
                const uint32_t eff_threads =
                    effective_parallel_threads(ctx, work_bytes, /*zero_barrier_slabs=*/true);
                const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
                size_t num_slabs = 1u;
                size_t total_tasks = static_cast<size_t>(kGroups);
                size_t dispatch_chunks = 1u;
                if (eff_threads > 1u) {
                    const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kGroups);
                    num_slabs = compute_slab_count(L, min_slab, target_slabs);
                    total_tasks = static_cast<size_t>(kGroups) * num_slabs;
                    if (total_tasks > 1u) {
                        dispatch_chunks =
                            std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
                    }
                }

                const size_t max_w = max_slab_width(L, num_slabs);
                size_t w_tile = std::min<size_t>(max_w, kSparseMergeMaxTileBytes);
                size_t w_stride =
                    std::max<size_t>(kCacheLineBytes, align_up(w_tile, kCacheLineBytes));
                const size_t src_rows = ctx.direct_wire ? static_cast<size_t>(K) : size_t{0u};
                const size_t dst_rows = static_cast<size_t>(e0);
                constexpr size_t kPtrsPerLine =
                    std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));
                const size_t dst_ptr_elems_w = align_up(kPlanes * dst_rows, kPtrsPerLine);
                const size_t src_ptr_elems_w =
                    align_up(kPlanes * static_cast<size_t>(K), kPtrsPerLine);
                size_t per_worker_data = 0u;
                size_t data_pool_bytes = 0u;
                size_t all_dst_ptr_elems = 0u;
                size_t all_src_ptr_elems = 0u;
                const size_t avail_aligned = aligned_remaining_bytes(*ctx.scratch);
                bool fits = false;
                for (;;) {
                    size_t data_bytes = 0u;
                    size_t dptr_bytes = 0u;
                    size_t sptr_bytes = 0u;
                    size_t req_total = 0u;
                    const bool ok =
                        mul_checked(kPlanes * (dst_rows + src_rows), w_stride, data_bytes) &&
                        data_bytes <=
                            std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) &&
                        mul_checked(dispatch_chunks, align_up(data_bytes, kWorkspaceAlignment),
                                    data_pool_bytes) &&
                        mul_checked(dispatch_chunks, dst_ptr_elems_w, all_dst_ptr_elems) &&
                        mul_checked(all_dst_ptr_elems, sizeof(uint8_t*), dptr_bytes) &&
                        mul_checked(dispatch_chunks, src_ptr_elems_w, all_src_ptr_elems) &&
                        mul_checked(all_src_ptr_elems, sizeof(const uint8_t*), sptr_bytes) &&
                        aligned_add_checked(req_total, data_pool_bytes) &&
                        aligned_add_checked(req_total, dptr_bytes) &&
                        aligned_add_checked(req_total, sptr_bytes) &&
                        req_total <= avail_aligned;
                    if (ok) {
                        per_worker_data = align_up(data_bytes, kWorkspaceAlignment);
                        fits = true;
                        break;
                    }
                    if (w_tile > kCacheLineBytes) {
                        w_tile = std::max<size_t>(kCacheLineBytes, (w_tile / 2u) & ~size_t{63u});
                        w_stride = align_up(w_tile, kCacheLineBytes);
                    } else if (dispatch_chunks > 1u) {
                        dispatch_chunks = 1u;
                        num_slabs = 1u;
                        total_tasks = static_cast<size_t>(kGroups);
                    } else {
                        break;
                    }
                }
                if (fits) {
                    uint8_t* const worker_pool = static_cast<uint8_t*>(
                        ctx.scratch->alloc_bytes(data_pool_bytes, kWorkspaceAlignment));
                    uint8_t** const dst_ptr_pool = ctx.scratch->alloc<uint8_t*>(all_dst_ptr_elems);
                    const uint8_t** const src_ptr_pool =
                        ctx.scratch->alloc<const uint8_t*>(all_src_ptr_elems);
                    if (!worker_pool || !dst_ptr_pool || !src_ptr_pool) {
                        return Status::WorkspaceTooSmall;
                    }
                    const size_t one_dst_plane = dst_rows * w_stride;
                    const size_t one_src_plane = src_rows * w_stride;

                    auto run_dir_worker = [&](size_t wid, uint32_t g, size_t b0,
                                              size_t b1) noexcept {
                        uint8_t* const wbase = worker_pool + wid * per_worker_data;
                        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
                        uint8_t* dst_slab[4] = {nullptr, nullptr, nullptr, nullptr};
                        uint8_t* src_slab[4] = {nullptr, nullptr, nullptr, nullptr};
                        uint8_t** dptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                        const uint8_t** sptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                        uint8_t** const d_pbase = dst_ptr_pool + wid * dst_ptr_elems_w;
                        const uint8_t** const s_pbase = src_ptr_pool + wid * src_ptr_elems_w;
                        for (size_t q = 0u; q < kPlanes; ++q) {
                            dst_slab[p0 + q] = wbase + q * one_dst_plane;
                            dptrs[p0 + q] = d_pbase + q * dst_rows;
                            for (uint32_t a = 0u; a < e0; ++a) {
                                dptrs[p0 + q][a] =
                                    dst_slab[p0 + q] + static_cast<size_t>(a) * w_stride;
                            }
                            sptrs[p0 + q] = s_pbase + q * static_cast<size_t>(K);
                            if (ctx.direct_wire) {
                                src_slab[p0 + q] =
                                    wbase + kPlanes * one_dst_plane + q * one_src_plane;
                                for (uint32_t c = 0u; c < K; ++c) {
                                    sptrs[p0 + q][c] =
                                        src_slab[p0 + q] + static_cast<size_t>(c) * w_stride;
                                }
                            }
                        }
                        for (size_t sb = b0; sb < b1; sb += w_tile) {
                            const size_t w = std::min<size_t>(w_tile, b1 - sb);
                            if (ctx.direct_wire) {
                                for (uint32_t i = 0u; i < num_sys; ++i) {
                                    load_src_tile<Traits>(ctx, src_slab, i, w_stride, ctx.S0[i], g,
                                                          sb, w);
                                }
                                for (uint32_t b = 0u; b < e0; ++b) {
                                    load_rep_tile<Traits>(ctx, src_slab, num_sys + b, w_stride, b,
                                                          g, sb, w);
                                }
                            } else {
                                for (size_t q = 0u; q < kPlanes; ++q) {
                                    const uint8_t* const pl = ctx.st->pool_plane[p0 + q];
                                    for (uint32_t i = 0u; i < num_sys; ++i) {
                                        sptrs[p0 + q][i] =
                                            pl +
                                            static_cast<size_t>(ctx.st->src_slot[ctx.S0[i]]) *
                                                row_stride +
                                            sb;
                                    }
                                    for (uint32_t b = 0u; b < e0; ++b) {
                                        sptrs[p0 + q][num_sys + b] =
                                            pl +
                                            static_cast<size_t>(ctx.sel_slots[b]) * row_stride + sb;
                                    }
                                }
                            }
                            Traits::matmul(*ctx.kt, dptrs, e0, sptrs, K, mat_rm, g, 0u, w, false);
                            for (uint32_t a = 0u; a < e0; ++a) {
                                store_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], dst_slab,
                                                       a, w_stride, g, sb, w);
                            }
                        }
                    };

                    if (dispatch_chunks <= 1u) {
                        for (uint32_t g = 0u; g < kGroups; ++g) {
                            run_dir_worker(0u, g, 0u, L);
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
                                compute_slab_bounds(L, num_slabs, s, b0, b1);
                                if (b0 < b1) {
                                    run_dir_worker(cb, g, b0, b1);
                                }
                            }
                        });
                    }
                    return Status::Ok;
                }
            }
        }
    }

    // Fallback for large explicit direct_cauchy_max_erasures or active test_cauchy_matmul_cap_bytes
    // on odd S: outer vertical strips of <= 256 B calling run_tiled_cauchy_matmul directly.
    {
        size_t w_tile = std::min<size_t>(L, kSparseMergeMaxTileBytes);
        size_t w_stride = std::max<size_t>(kCacheLineBytes, align_up(w_tile, kCacheLineBytes));
        const size_t avail_aligned = aligned_remaining_bytes(*ctx.scratch);
        const size_t ptr_tbl_bytes =
            size_t{4u} *
            (align_up(static_cast<size_t>(e0) * sizeof(uint8_t*), kWorkspaceAlignment) +
             align_up(static_cast<size_t>(K) * sizeof(const uint8_t*), kWorkspaceAlignment));
        const size_t cauchy_min_reserve = size_t{2u} * kWorkspaceAlignment + size_t{256u};
        auto odd_fb_req = [&](size_t ws_stride) noexcept -> size_t {
            size_t req = ptr_tbl_bytes + cauchy_min_reserve;
            req += size_t{4u} * align_up(static_cast<size_t>(e0) * ws_stride, kWorkspaceAlignment);
            if (ctx.direct_wire) {
                req +=
                    size_t{4u} * align_up(static_cast<size_t>(K) * ws_stride, kWorkspaceAlignment);
            }
            return req;
        };
        while (w_tile > kCacheLineBytes && odd_fb_req(w_stride) > avail_aligned) {
            w_tile = std::max<size_t>(kCacheLineBytes, (w_tile / 2u) & ~size_t{63u});
            w_stride = align_up(w_tile, kCacheLineBytes);
        }

        uint8_t* tile_dst[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* tile_src[4] = {nullptr, nullptr, nullptr, nullptr};
        if (!alloc_4plane_slab(*ctx.scratch, e0, w_stride, tile_dst)) {
            return Status::WorkspaceTooSmall;
        }
        if (ctx.direct_wire && !alloc_4plane_slab(*ctx.scratch, K, w_stride, tile_src)) {
            return Status::WorkspaceTooSmall;
        }

        uint8_t** dst_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        const uint8_t** src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        for (uint32_t q = 0u; q < 4u; ++q) {
            dst_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
            src_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(K);
            if (!dst_ptrs[q] || !src_ptrs[q]) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                dst_ptrs[q][a] = tile_dst[q] + static_cast<size_t>(a) * w_stride;
            }
            if (ctx.direct_wire) {
                for (uint32_t c = 0u; c < K; ++c) {
                    src_ptrs[q][c] = tile_src[q] + static_cast<size_t>(c) * w_stride;
                }
            }
        }

        for (size_t sb = 0u; sb < L; sb += w_tile) {
            const size_t w = std::min<size_t>(w_tile, L - sb);
            if (ctx.direct_wire) {
                for (uint32_t g = 0u; g < Traits::kPlaneGroups; ++g) {
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        load_src_tile<Traits>(ctx, tile_src, i, w_stride, ctx.S0[i], g, sb, w);
                    }
                    for (uint32_t b = 0u; b < e0; ++b) {
                        load_rep_tile<Traits>(ctx, tile_src, num_sys + b, w_stride, b, g, sb, w);
                    }
                }
            } else {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint8_t* const pl = ctx.st->pool_plane[q];
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        src_ptrs[q][i] =
                            pl + static_cast<size_t>(ctx.st->src_slot[ctx.S0[i]]) * row_stride + sb;
                    }
                    for (uint32_t b = 0u; b < e0; ++b) {
                        src_ptrs[q][num_sys + b] =
                            pl + static_cast<size_t>(ctx.sel_slots[b]) * row_stride + sb;
                    }
                }
            }
            const Status st = run_tiled_cauchy_matmul<Traits>(
                ctx, dst_ptrs, dst_omega, row_scale, e0, src_ptrs, src_omega, col_scale, K, false,
                w, w);
            if (!is_ok(st)) {
                return st;
            }
            for (uint32_t g = 0u; g < Traits::kPlaneGroups; ++g) {
                for (uint32_t a = 0u; a < e0; ++a) {
                    store_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], tile_dst, a, w_stride,
                                           g, sb, w);
                }
            }
        }
        return Status::Ok;
    }
}

// ============================================================================
// Regime A Residual Fastpath (Zero-Copy Vertical Column-Slab Forward Residual, Eq. 1)
//   Fuses Step 2 (base-tier IFFT_0 + fft_targets + repair XOR -> local_delta[e0])
//   and Step 3 (e_0 x e_0 Cauchy inverse -> clamped out_src_ptrs[L_0]) in L2-resident
//   vertical column tiles (zero full-width two_slabs, zero full-width delta_slab!).
// ============================================================================

template <typename Traits>
[[nodiscard]] Status decode_regime_a_residual(DecodeContext& ctx) noexcept {
    using Elem = typename Traits::Elem;
    Workspace::Scope scope(*ctx.scratch);

    const uint32_t K = ctx.st->k;
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t L = ctx.st->plane_bytes;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;
    const bool single_block = (ctx.total_blocks == 1u);
    const uint32_t mask_t = T - 1u;
    const Tier base_tier = FountainEncoder::base_tier_for_k(K);
    const bool use_full_ifft = (num_sys * 4u >= T);
    const auto* const ps = static_cast<const PlanScalars<Elem>*>(ctx.plan_scalars);

    const size_t step3_cap = detail::fountain_test_residual_step3_cap();
    const size_t cauchy_cap = detail::fountain_test_cauchy_matmul_cap();
    const uint64_t ee64 = static_cast<uint64_t>(e0) * static_cast<uint64_t>(e0);

    // Step 1: Scalar setup (targets, block shifts, L/R omegas, s_t(omega_r), e_0 x e_0 inverse).
    const uint32_t* local_targets = nullptr;
    const Elem* L_omega = nullptr;
    const Elem* R_omega = nullptr;
    const Elem* st_r_arr = nullptr;
    Elem blk_shifts[2] = {Elem{0u}, Elem{0u}};
    const Elem* full_mat = nullptr;
    uint32_t full_mat_diag = detail::kDiagResidualLogDirect;
    Workspace::Mark mat_mark = ctx.scratch->mark();
    bool full_mat_in_scratch = false;

    if (ps != nullptr && ctx.plan_kind == PlanScalarKind::Residual &&
        ps->res_local_targets != nullptr) {
        local_targets = ps->res_local_targets;
        blk_shifts[0] = ps->res_blk_shifts[0];
        blk_shifts[1] = ps->res_blk_shifts[1];
        L_omega = ps->res_L_omega;
        R_omega = ps->res_R_omega;
        st_r_arr = ps->res_st_r_arr;
        if (step3_cap == 0u && cauchy_cap == 0u) {
            full_mat = ps->res_full_mat;
            full_mat_diag = ps->res_full_mat_diag;
        }
    } else {
        uint32_t* const local_targets_mut = ctx.scratch->alloc<uint32_t>(e0);
        Elem* const L_omega_mut = ctx.scratch->alloc<Elem>(e0);
        Elem* const R_omega_mut = ctx.scratch->alloc<Elem>(e0);
        Elem* const st_r_arr_mut = ctx.scratch->alloc<Elem>(e0);
        if (!local_targets_mut || !L_omega_mut || !R_omega_mut || !st_r_arr_mut) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t bi = 0u; bi < ctx.total_blocks; ++bi) {
            const BlockRange br = ctx.all_blocks[bi];
            blk_shifts[bi] = Traits::omega(br.blk << log_t);
            for (uint32_t j = 0u; j < br.count; ++j) {
                local_targets_mut[br.start_idx + j] = ctx.sel_coords[br.start_idx + j] & mask_t;
            }
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            L_omega_mut[i] = Traits::omega(ctx.L0[i]);
            R_omega_mut[i] = Traits::omega(ctx.sel_coords[i]);
            st_r_arr_mut[i] = Traits::eval_s_coord(log_t, ctx.sel_coords[i]);
        }
        local_targets = local_targets_mut;
        L_omega = L_omega_mut;
        R_omega = R_omega_mut;
        st_r_arr = st_r_arr_mut;

        // Try precomputing full e_0 x e_0 inverse Cauchy matrix once (100% of production e_0 <= 256):
        // enables a SINGLE L2-fused parallel pass across Step 2 + Step 3!
        mat_mark = ctx.scratch->mark();

        if (step3_cap == 0u && cauchy_cap == 0u && ee64 <= static_cast<uint64_t>(kMaxCauchyTileElems)) {
            const size_t ee = static_cast<size_t>(ee64);
            Elem* const mat_cand = ctx.scratch->alloc<Elem>(ee);
            if (mat_cand != nullptr) {
                bool built = false;
                if constexpr (Traits::kTier == Tier::Tier8 || Traits::kTier == Tier::Tier16) {
                    if (e0 <= 256u) {
                        if (build_log_cauchy_inverse_matrix<Elem>(L_omega, R_omega, st_r_arr, e0,
                                                                  mat_cand, *ctx.scratch)) {
                            built = true;
                            full_mat_diag = detail::kDiagResidualLogDirect;
                        }
                    }
                }
                if (!built) {
                    Workspace::Scope wt_scope(*ctx.scratch);
                    Elem* const inv_st_r = ctx.scratch->alloc<Elem>(e0);
                    Elem* const col_scale = ctx.scratch->alloc<Elem>(e0);
                    Elem* const denom = ctx.scratch->alloc<Elem>(ee);
                    poly::CauchyBurstWeights<Elem> cw{};
                    if (inv_st_r && col_scale && denom &&
                        Traits::compute_cauchy_burst_weights(L_omega, R_omega, e0, cw, *ctx.scratch)) {
                        Traits::batch_inv(st_r_arr, inv_st_r, e0);
                        for (uint32_t b = 0u; b < e0; ++b) {
                            col_scale[b] = Traits::mul(cw.col_scale[b], inv_st_r[b]);
                        }
                        for (uint32_t a = 0u; a < e0; ++a) {
                            const Elem la = L_omega[a];
                            Elem* const drow = denom + static_cast<size_t>(a) * e0;
                            for (uint32_t b = 0u; b < e0; ++b) {
                                drow[b] = static_cast<Elem>(la ^ R_omega[b]);
                            }
                        }
                        Traits::batch_inv(denom, mat_cand, ee);
                        for (uint32_t a = 0u; a < e0; ++a) {
                            const Elem rs = cw.row_scale[a];
                            Elem* const mrow = mat_cand + static_cast<size_t>(a) * e0;
                            for (uint32_t b = 0u; b < e0; ++b) {
                                mrow[b] = Traits::mul(Traits::mul(rs, col_scale[b]), mrow[b]);
                            }
                        }
                        built = true;
                        full_mat_diag = detail::kDiagResidualTiledFallback;
                    }
                }
                if (built) {
                    full_mat = mat_cand;
                    full_mat_in_scratch = true;
                } else {
                    ctx.scratch->rewind(mat_mark);
                }
            } else {
                ctx.scratch->rewind(mat_mark);
            }
        }
    }

    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
    static_assert(kWorkspaceAlignment % sizeof(uint8_t*) == 0u,
                  "Workspace alignment must be a multiple of pointer size");
    constexpr size_t kPtrsPerLine =
        std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));

    const uint64_t fft_work = mul_sat_u64(
        mul_sat_u64(static_cast<uint64_t>(T), static_cast<uint64_t>(L)),
        mul_sat_u64(8ull, static_cast<uint64_t>(std::max<uint32_t>(1u, log_t))));
    const uint64_t mat_work = mul_sat_u64(ee64, static_cast<uint64_t>(L) * 4ull);
    const uint64_t total_work = std::max(fft_work, mat_work);

    // ------------------------------------------------------------------------
    // Path A (Fused single-dispatch vertical column-slab Step 2 + Step 3)
    // ------------------------------------------------------------------------
    if (full_mat != nullptr) {
        const uint32_t eff_threads =
            effective_parallel_threads(ctx, total_work, /*zero_barrier_slabs=*/true);
        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
        size_t num_slabs = 1u;
        size_t total_tasks = static_cast<size_t>(kGroups);
        size_t dispatch_chunks = 1u;
        if (eff_threads > 1u) {
            const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kGroups);
            num_slabs = compute_slab_count(L, min_slab, target_slabs);
            total_tasks = static_cast<size_t>(kGroups) * num_slabs;
            if (total_tasks > 1u) {
                dispatch_chunks =
                    std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
            }
        }

        const size_t max_w = max_slab_width(L, num_slabs);
        // For small packets (L <= 384 B, e.g. S = 1,408 B -> L = 352 B), allow a single 384 B
        // pass so S = 1,408 B avoids a 2-tile split; for larger packets cap at 256 B L2 tiles.
        const size_t pref_tile_cap =
            (max_w <= size_t{384u}) ? size_t{384u} : kSparseMergeMaxTileBytes;
        size_t w_tile = std::min<size_t>(max_w, pref_tile_cap);
        size_t w_stride = std::max<size_t>(kCacheLineBytes, align_up(w_tile, kCacheLineBytes));

        // Per-worker tile rows:
        //   - num_sys > 0, single_block: local_g(T) + local_delta(e0)  (local_g reused as Step-3 out)
        //   - num_sys > 0, 2-block:      local_g(T) + local_y(T) + local_delta(e0)
        //   - num_sys == 0:              local_delta(e0) + local_out(e0)
        const bool need_y = (num_sys > 0u) && !single_block;
        const size_t g_rows = (num_sys > 0u) ? static_cast<size_t>(T) : static_cast<size_t>(e0);
        const size_t y_rows = need_y ? static_cast<size_t>(T) : size_t{0u};
        const size_t d_rows = static_cast<size_t>(e0);
        const size_t rows_per_plane = g_rows + y_rows + d_rows;
        const size_t mut_ptr_elems_w =
            align_up(kPlanes * static_cast<size_t>(e0) * size_t{2u}, kPtrsPerLine);
        const size_t cptr_elems_w = align_up(kPlanes * static_cast<size_t>(e0), kPtrsPerLine);

        size_t per_worker_data = 0u;
        size_t data_pool_bytes = 0u;
        size_t all_mut_ptr_elems = 0u;
        size_t all_cptr_elems = 0u;
        bool path_a_fits = false;
        for (;;) {
            size_t data_bytes = 0u;
            size_t mptr_bytes = 0u;
            size_t cptr_bytes = 0u;
            size_t req_total = 0u;
            const size_t avail_aligned = aligned_remaining_bytes(*ctx.scratch);
            const bool ok =
                mul_checked(kPlanes * rows_per_plane, w_stride, data_bytes) &&
                data_bytes <= std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) &&
                mul_checked(dispatch_chunks, align_up(data_bytes, kWorkspaceAlignment),
                            data_pool_bytes) &&
                mul_checked(dispatch_chunks, mut_ptr_elems_w, all_mut_ptr_elems) &&
                mul_checked(all_mut_ptr_elems, sizeof(uint8_t*), mptr_bytes) &&
                mul_checked(dispatch_chunks, cptr_elems_w, all_cptr_elems) &&
                mul_checked(all_cptr_elems, sizeof(const uint8_t*), cptr_bytes) &&
                aligned_add_checked(req_total, data_pool_bytes) &&
                aligned_add_checked(req_total, mptr_bytes) &&
                aligned_add_checked(req_total, cptr_bytes) &&
                req_total <= avail_aligned;
            if (ok) {
                per_worker_data = align_up(data_bytes, kWorkspaceAlignment);
                path_a_fits = true;
                break;
            }
            if (w_tile > kSparseMergeMaxTileBytes) {
                w_tile = kSparseMergeMaxTileBytes;
                w_stride = align_up(w_tile, kCacheLineBytes);
            } else if (w_tile > kCacheLineBytes) {
                w_tile = std::max<size_t>(kCacheLineBytes, (w_tile / 2u) & ~size_t{63u});
                w_stride = align_up(w_tile, kCacheLineBytes);
            } else if (dispatch_chunks > 1u) {
                dispatch_chunks = 1u;
                num_slabs = 1u;
                total_tasks = static_cast<size_t>(kGroups);
            } else {
                break;
            }
        }

        uint8_t* worker_pool = nullptr;
        uint8_t** mut_ptr_pool = nullptr;
        const uint8_t** cptr_pool = nullptr;
        if (path_a_fits) {
            worker_pool = static_cast<uint8_t*>(
                ctx.scratch->alloc_bytes(data_pool_bytes, kWorkspaceAlignment));
            mut_ptr_pool = ctx.scratch->alloc<uint8_t*>(all_mut_ptr_elems);
            cptr_pool = ctx.scratch->alloc<const uint8_t*>(all_cptr_elems);
        }
        if (path_a_fits && worker_pool && mut_ptr_pool && cptr_pool) {
        const size_t g_plane_bytes = g_rows * w_stride;
        const size_t y_plane_bytes = y_rows * w_stride;
        const size_t d_plane_bytes = d_rows * w_stride;

        auto run_res_worker = [&](size_t wid, uint32_t g, size_t b0, size_t b1) noexcept {
            uint8_t* const wbase = worker_pool + wid * per_worker_data;
            const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
            uint8_t* local_g[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* local_y[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* local_d[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t** delta_dst_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            const uint8_t** delta_src_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t** out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};

            uint8_t* cur = wbase;
            for (size_t q = 0u; q < kPlanes; ++q) {
                local_g[p0 + q] = cur;
                cur += g_plane_bytes;
            }
            if (need_y) {
                for (size_t q = 0u; q < kPlanes; ++q) {
                    local_y[p0 + q] = cur;
                    cur += y_plane_bytes;
                }
            }
            for (size_t q = 0u; q < kPlanes; ++q) {
                local_d[p0 + q] = cur;
                cur += d_plane_bytes;
            }
            uint8_t** const d_pbase = mut_ptr_pool + wid * mut_ptr_elems_w;
            uint8_t** const o_pbase = d_pbase + kPlanes * static_cast<size_t>(e0);
            const uint8_t** const ds_pbase = cptr_pool + wid * cptr_elems_w;
            for (size_t q = 0u; q < kPlanes; ++q) {
                delta_dst_ptrs[p0 + q] = d_pbase + q * static_cast<size_t>(e0);
                delta_src_ptrs[p0 + q] = ds_pbase + q * static_cast<size_t>(e0);
                out_ptrs[p0 + q] = o_pbase + q * static_cast<size_t>(e0);
                for (uint32_t b = 0u; b < e0; ++b) {
                    uint8_t* const dp = local_d[p0 + q] + static_cast<size_t>(b) * w_stride;
                    delta_dst_ptrs[p0 + q][b] = dp;
                    delta_src_ptrs[p0 + q][b] = dp;
                    out_ptrs[p0 + q][b] = local_g[p0 + q] + static_cast<size_t>(b) * w_stride;
                }
            }

            for (size_t sb = b0; sb < b1; sb += w_tile) {
                const size_t w = std::min<size_t>(w_tile, b1 - sb);
                if (num_sys > 0u) {
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        const uint32_t m = ctx.S0[i];
                        load_src_tile<Traits>(ctx, local_g, m, w_stride, m, g, sb, w);
                    }
                    if (use_full_ifft) {
                        for (uint32_t a = 0u; a < e0; ++a) {
                            Traits::zero_row(local_g, ctx.L0[a], w_stride, g, 0u, w);
                        }
                        for (uint32_t r = K; r < T; ++r) {
                            Traits::zero_row(local_g, r, w_stride, g, 0u, w);
                        }
                    }
                    run_base_tier_ifft_local<Traits>(*ctx.kt, base_tier, local_g, w_stride, g,
                                                     log_t, K, ctx.st->src_present, use_full_ifft,
                                                     w);
                    for (uint32_t bi = 0u; bi < ctx.total_blocks; ++bi) {
                        const BlockRange br = ctx.all_blocks[bi];
                        uint8_t* const* const work_buf =
                            (bi + 1u == ctx.total_blocks) ? local_g : local_y;
                        uint8_t* const* const blk_out[4] = {
                            delta_dst_ptrs[0] ? (delta_dst_ptrs[0] + br.start_idx) : nullptr,
                            delta_dst_ptrs[1] ? (delta_dst_ptrs[1] + br.start_idx) : nullptr,
                            delta_dst_ptrs[2] ? (delta_dst_ptrs[2] + br.start_idx) : nullptr,
                            delta_dst_ptrs[3] ? (delta_dst_ptrs[3] + br.start_idx) : nullptr,
                        };
                        Traits::fft_targets(*ctx.kt, work_buf, local_g, w_stride, g, log_t,
                                            blk_shifts[bi], local_targets + br.start_idx, br.count,
                                            blk_out, 0u, w);
                        for (uint32_t j = 0u; j < br.count; ++j) {
                            const uint32_t b = br.start_idx + j;
                            xor_rep_tile<Traits>(ctx, local_d, b, w_stride, b, g, sb, w);
                        }
                    }
                } else {
                    for (uint32_t b = 0u; b < e0; ++b) {
                        load_rep_tile<Traits>(ctx, local_d, b, w_stride, b, g, sb, w);
                    }
                }

                // Step 3: out_ptrs (reusing dead local_g[0..e0-1]) = full_mat * local_d[0..e0-1].
                Traits::matmul(*ctx.kt, out_ptrs, e0, delta_src_ptrs, e0, full_mat, g, 0u, w,
                               false);
                for (uint32_t a = 0u; a < e0; ++a) {
                    store_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], local_g, a, w_stride,
                                           g, sb, w);
                }
            }
        };

        if (dispatch_chunks <= 1u) {
            for (uint32_t g = 0u; g < kGroups; ++g) {
                run_res_worker(0u, g, 0u, L);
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
                    compute_slab_bounds(L, num_slabs, s, b0, b1);
                    if (b0 < b1) {
                        run_res_worker(cb, g, b0, b1);
                    }
                }
            });
        }
        detail::fountain_diag_inc(full_mat_diag);
        return Status::Ok;
        }
        // Rewind speculative full_mat so Path B receives the full remaining workspace!
        if (full_mat_in_scratch) {
            ctx.scratch->rewind(mat_mark);
        }
        full_mat = nullptr;
    }

    // ------------------------------------------------------------------------
    // Path B (e_0 > 256 or active test step3_cap / cauchy_cap):
    //   Outer vertical <= 256 B strip loop over shared_delta[e0] & shared_out[e0],
    //   running Step 3 inside with_optional_test_cap(*ctx.scratch, step3_cap, ...).
    // ------------------------------------------------------------------------
    const size_t pref_tile_b = (L <= size_t{384u}) ? size_t{384u} : kSparseMergeMaxTileBytes;
    size_t w_tile = std::min<size_t>(L, pref_tile_b);
    size_t w_stride = std::max<size_t>(kCacheLineBytes, align_up(w_tile, kCacheLineBytes));
    const bool need_y = (num_sys > 0u) && !single_block;
    const size_t ptr_tbl_bytes =
        size_t{12u} * align_up(static_cast<size_t>(e0) * sizeof(uint8_t*), kWorkspaceAlignment);
    const size_t avail_aligned = aligned_remaining_bytes(*ctx.scratch);
    const size_t step3_est =
        (step3_cap > 0u)
            ? step3_cap
            : (align_up(static_cast<size_t>(e0) * sizeof(Elem), kWorkspaceAlignment) * size_t{2u} +
               poly::cauchy_burst_weights_workspace_bytes(Traits::kTier, e0) +
               size_t{2u} *
                   align_up(std::min<size_t>(static_cast<size_t>(e0) * static_cast<size_t>(e0),
                                             kMaxCauchyTileElems) *
                                sizeof(Elem),
                            kWorkspaceAlignment));
    auto res_b_req = [&](size_t ws_stride) noexcept -> size_t {
        size_t req = ptr_tbl_bytes + step3_est;
        if (num_sys > 0u) {
            const size_t t_slab =
                size_t{4u} * align_up(static_cast<size_t>(T) * ws_stride, kWorkspaceAlignment);
            req += need_y ? (size_t{2u} * t_slab) : t_slab;
        }
        req += size_t{8u} * align_up(static_cast<size_t>(e0) * ws_stride, kWorkspaceAlignment);
        return req;
    };
    while (w_tile > kCacheLineBytes && res_b_req(w_stride) > avail_aligned) {
        w_tile = (w_tile > kSparseMergeMaxTileBytes)
                     ? kSparseMergeMaxTileBytes
                     : std::max<size_t>(kCacheLineBytes, (w_tile / 2u) & ~size_t{63u});
        w_stride = align_up(w_tile, kCacheLineBytes);
    }

    uint8_t* shared_g[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* shared_y[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* shared_delta[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* shared_out[4] = {nullptr, nullptr, nullptr, nullptr};
    if (num_sys > 0u) {
        if (!alloc_4plane_slab(*ctx.scratch, T, w_stride, shared_g)) {
            return Status::WorkspaceTooSmall;
        }
        if (need_y && !alloc_4plane_slab(*ctx.scratch, T, w_stride, shared_y)) {
            return Status::WorkspaceTooSmall;
        }
    }
    if (!alloc_4plane_slab(*ctx.scratch, e0, w_stride, shared_delta) ||
        !alloc_4plane_slab(*ctx.scratch, e0, w_stride, shared_out)) {
        return Status::WorkspaceTooSmall;
    }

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
            delta_dst_ptrs[q][b] = shared_delta[q] + static_cast<size_t>(b) * w_stride;
            delta_src_ptrs[q][b] = delta_dst_ptrs[q][b];
            out_dst_ptrs[q][b] = shared_out[q] + static_cast<size_t>(b) * w_stride;
        }
    }

    auto fill_shared_delta_strip = [&](size_t sb, size_t w) noexcept {
        if (num_sys > 0u) {
            dispatch_plane_slabs_width<Traits>(
                ctx, w, fft_work, [&](uint32_t g, size_t lb0, size_t lb1) noexcept {
                    const size_t lw = lb1 - lb0;
                    if (lw == 0u) return;
                    // Load into shared_g at offset lb0.
                    uint8_t* sub_g[4] = {nullptr, nullptr, nullptr, nullptr};
                    uint8_t* sub_d[4] = {nullptr, nullptr, nullptr, nullptr};
                    const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
                    for (size_t q = 0u; q < kPlanes; ++q) {
                        sub_g[p0 + q] = shared_g[p0 + q] + lb0;
                        sub_d[p0 + q] = shared_delta[p0 + q] + lb0;
                    }
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        const uint32_t m = ctx.S0[i];
                        load_src_tile<Traits>(ctx, sub_g, m, w_stride, m, g, sb + lb0, lw);
                    }
                    if (use_full_ifft) {
                        for (uint32_t a = 0u; a < e0; ++a) {
                            Traits::zero_row(shared_g, ctx.L0[a], w_stride, g, lb0, lb1);
                        }
                        for (uint32_t r = K; r < T; ++r) {
                            Traits::zero_row(shared_g, r, w_stride, g, lb0, lb1);
                        }
                    }
                    run_base_tier_ifft_local<Traits>(*ctx.kt, base_tier, sub_g, w_stride, g, log_t,
                                                     K, ctx.st->src_present, use_full_ifft, lw);
                    for (uint32_t bi = 0u; bi < ctx.total_blocks; ++bi) {
                        const BlockRange br = ctx.all_blocks[bi];
                        uint8_t* const* const work_buf =
                            (bi + 1u == ctx.total_blocks) ? shared_g : shared_y;
                        uint8_t* const* const blk_out[4] = {
                            delta_dst_ptrs[0] + br.start_idx,
                            delta_dst_ptrs[1] + br.start_idx,
                            delta_dst_ptrs[2] + br.start_idx,
                            delta_dst_ptrs[3] + br.start_idx,
                        };
                        Traits::fft_targets(*ctx.kt, work_buf, shared_g, w_stride, g, log_t,
                                            blk_shifts[bi], local_targets + br.start_idx, br.count,
                                            blk_out, lb0, lb1);
                        for (uint32_t j = 0u; j < br.count; ++j) {
                            const uint32_t b = br.start_idx + j;
                            xor_rep_tile<Traits>(ctx, sub_d, b, w_stride, b, g, sb + lb0, lw);
                        }
                    }
                });
        } else {
            for (uint32_t g = 0u; g < kGroups; ++g) {
                for (uint32_t b = 0u; b < e0; ++b) {
                    load_rep_tile<Traits>(ctx, shared_delta, b, w_stride, b, g, sb, w);
                }
            }
        }
    };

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
                        for (size_t sb = 0u; sb < L; sb += w_tile) {
                            const size_t w = std::min<size_t>(w_tile, L - sb);
                            fill_shared_delta_strip(sb, w);
                            dispatch_plane_slabs_width<Traits>(
                                ctx, w, mat_work,
                                [&](uint32_t g, size_t lb0, size_t lb1) noexcept {
                                    if (lb0 < lb1) {
                                        Traits::matmul(*ctx.kt, out_dst_ptrs, e0, delta_src_ptrs,
                                                       e0, mat_rm, g, lb0, lb1, false);
                                    }
                                });
                            for (uint32_t g = 0u; g < kGroups; ++g) {
                                for (uint32_t a = 0u; a < e0; ++a) {
                                    store_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]],
                                                           shared_out, a, w_stride, g, sb, w);
                                }
                            }
                        }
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
            for (size_t sb = 0u; sb < L; sb += w_tile) {
                const size_t w = std::min<size_t>(w_tile, L - sb);
                fill_shared_delta_strip(sb, w);
                const Status st = run_tiled_cauchy_matmul<Traits>(
                    ctx, out_dst_ptrs, L_omega, cw.row_scale, e0, delta_src_ptrs, R_omega,
                    col_scale, e0, false, w, w);
                if (!is_ok(st)) {
                    return st;
                }
                for (uint32_t g = 0u; g < kGroups; ++g) {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        store_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], shared_out, a,
                                               w_stride, g, sb, w);
                    }
                }
            }
            detail::fountain_diag_inc(detail::kDiagResidualTiledFallback);
            return Status::Ok;
        });

    return mat_st;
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
        const uint32_t lam = eval_s_omega_baseline(i, epoch_coord);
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
// Upgrade 2: Packet-Midpoint Shortened-Lagrange + Astra Root-Spectrum-Bypass
//   Splits K received packets U = S_0 U R_set into U_L (deg_l = floor(K/2)) and
//   U_R (deg_r = ceil(K/2)), bypassing Swap-Ratio locators and the root-level
//   size-T polynomial convolution completely:
//     P(omega_l) = (D_G(omega_l) * A_R(omega_l)) * N_L(omega_l)
//                ^ (D_G(omega_l) * A_L(omega_l)) * N_R(omega_l)
//   where D_G(x) = prod_{g in [K, T)} (x ^ omega_g) is evaluated in O(popcount(T-K))
//   closed form via aligned dyadic s_b(omega_{c ^ cur}) factors.
//   Uses ONE T-row transform tile per worker (Pass L stores -> Pass R XORs) and
//   64 B ceiling-strip dispatch for multi-core scaling even at S = 1,408 B.
//   Returns true on success (outputs written directly to out_src_ptrs[L_0]),
//   or false on tight custom workspace (rewinds scratch cleanly for Swap-Ratio fallback).
// ============================================================================

// ============================================================================
// Wave D Track D-2 (F1-A1): Ragged Dyadic Top Partition for Non-Pow2 K
//   For non-pow2 K (T/2 < K < T, T >= 16), partitions the K received packets U
//   into m in {3, 4} dyadic subtrees U_0 .. U_{m-1} with 1 <= d[i] <= Q = T/4
//   (e.g. K=50,000 -> [16384, 16384, 16384, 848]; K=32,769 -> [16384, 16384, 1];
//   K=49,153 -> [16384, 16384, 16384, 1]), eliminating power-of-two dummy doubling
//   and halving per-worker payload working set (buf_Q + tmp_Q = T/2 <= T rows):
//     P(omega_l) = XOR_{i=0}^{m-1} (D_G(omega_l) * B_i(omega_l)) * N_i(omega_l)
//   where B_i = prod_{j != i} A_j (deg = K - d[i] <= T - 2 < T).
//   Full Q-sized subtrees use root-spectrum bypass (q=0 FREE!) + subcoset-pruned
//   final quarter; tiny remainder subtrees use 0 FFTs (d[i]==1) or L2-hot M_i cosets.
//   Strictly <= 1.00x existing workspace HWM (rewinds cleanly on tight WS fallback).
// ============================================================================

template <typename Elem>
inline void compute_ragged_partition(uint32_t K,
                                     uint32_t Q,
                                     uint32_t (&d)[4],
                                     uint32_t (&off)[4],
                                     uint32_t& m) noexcept {
    uint32_t cur = 0u;
    uint32_t rem = K;
    d[0] = Q;
    off[0] = 0u;
    cur += Q;
    rem -= Q;
    d[1] = Q;
    off[1] = cur;
    cur += Q;
    rem -= Q;
    m = 2u;
    if (rem > Q) {
        d[2] = Q;
        off[2] = cur;
        cur += Q;
        rem -= Q;
        d[3] = rem;
        off[3] = cur;
        m = 4u;
    } else {
        const uint32_t fp2 = uint32_t{1u} << floor_log2(rem);
        const bool keep_single =
            (rem <= poly::SparsePayloadTree<Elem>::kMaxLeaf) ||
            ((rem & (rem - 1u)) == 0u) ||
            (fp2 >= 2u && rem > fp2 + (fp2 >> 1u));
        if (keep_single) {
            d[2] = rem;
            off[2] = cur;
            m = 3u;
        } else {
            d[2] = fp2;
            off[2] = cur;
            cur += fp2;
            d[3] = rem - fp2;
            off[3] = cur;
            m = 4u;
        }
    }
}

template <typename Traits>
[[nodiscard]] bool build_ragged_dyadic_scalars(
    uint32_t K,
    uint32_t T,
    uint32_t Q,
    uint32_t num_sys,
    uint32_t e0,
    const uint32_t* S0,
    const uint32_t* L0,
    const uint32_t* sel_coords,
    const KernelTable* kt,
    ParallelForFn parallel_for,
    uint32_t eff_threads,
    Workspace& out_ws,
    Workspace& tmp_ws,
    uint32_t& out_m,
    uint32_t (&out_d)[4],
    uint32_t (&out_off)[4],
    poly::SparsePayloadTree<typename Traits::Elem> (&out_trees)[4],
    typename Traits::Elem* (&out_w_scale)[4],
    typename Traits::Elem* (&out_c_eval)[4],
    bool& out_ran_par_scalar) noexcept {
    using Elem = typename Traits::Elem;
    const bool separate_ws = (&out_ws != &tmp_ws);
    const Workspace::Mark tmp_entry = tmp_ws.mark();
    auto fail = [&]() noexcept -> bool {
        if (separate_ws) {
            tmp_ws.rewind(tmp_entry);
        }
        return false;
    };

    compute_ragged_partition<Elem>(K, Q, out_d, out_off, out_m);
    const uint32_t m = out_m;
    const uint32_t* const d = out_d;
    const uint32_t* const off = out_off;

    const bool want_par = (eff_threads > 1u);
    CappedParallelFor capped_pf_adapter{parallel_for, eff_threads};
    const ParallelForFn capped_par_for = capped_pf_adapter.fn();

    // Assemble ordered received coordinates U = [S_0[0..num_sys-1], sel_coords[0..e0-1]].
    uint32_t* const u_coords = tmp_ws.alloc<uint32_t>(K);
    if (!u_coords) {
        return fail();
    }
    for (uint32_t i = 0u; i < num_sys; ++i) {
        u_coords[i] = S0[i];
    }
    for (uint32_t b = 0u; b < e0; ++b) {
        u_coords[num_sys + b] = sel_coords[b];
    }

    // Build m independent SparsePayloadTrees into out_ws (parallel when want_par & K >= 256).
    size_t tree_need[4]{};
    size_t all_trees_need = 0u;
    bool tree_sizes_ok = true;
    for (uint32_t i = 0u; i < m; ++i) {
        tree_need[i] = poly::sparse_payload_tree_workspace_bytes(Traits::kTier, d[i]);
        if (is_saturated_size(tree_need[i]) || !aligned_add_checked(all_trees_need, tree_need[i])) {
            tree_sizes_ok = false;
            break;
        }
    }
    if (!tree_sizes_ok) {
        return fail();
    }

    bool built_par_trees = false;
    if (want_par && K >= 256u && all_trees_need + size_t{4096u} <= out_ws.remaining()) {
        const Workspace::Mark par_tree_mark = out_ws.mark();
        uint8_t* t_buf[4]{};
        bool alloc_ok = true;
        for (uint32_t i = 0u; i < m; ++i) {
            t_buf[i] = static_cast<uint8_t*>(
                out_ws.alloc_bytes(tree_need[i], kWorkspaceAlignment));
            if (!t_buf[i]) {
                alloc_ok = false;
                break;
            }
        }
        if (alloc_ok) {
            if constexpr (Traits::kTier == Tier::Tier32) {
                if (m == 4u && d[3] >= 256u) {
                    Workspace ws0 = Workspace::from_external(t_buf[0], tree_need[0]);
                    Workspace ws1 = Workspace::from_external(t_buf[1], tree_need[1]);
                    Workspace ws2 = Workspace::from_external(t_buf[2], tree_need[2]);
                    Workspace ws3 = Workspace::from_external(t_buf[3], tree_need[3]);
                    if (!poly::build_two_sparse_payload_trees_gf32_par(
                            u_coords + off[0], d[0], u_coords + off[1], d[1],
                            out_trees[0], ws0, out_trees[1], ws1, capped_par_for, eff_threads) ||
                        !poly::build_two_sparse_payload_trees_gf32_par(
                            u_coords + off[2], d[2], u_coords + off[3], d[3],
                            out_trees[2], ws2, out_trees[3], ws3, capped_par_for, eff_threads)) {
                        out_ws.rewind(par_tree_mark);
                        return fail();
                    }
                    built_par_trees = true;
                } else {
                    uint8_t tok[4]{};
                    capped_par_for.run(static_cast<size_t>(m), [&](size_t cb, size_t ce) noexcept {
                        for (size_t i = cb; i < ce; ++i) {
                            Workspace wsi = Workspace::from_external(t_buf[i], tree_need[i]);
                            tok[i] = poly::build_sparse_payload_tree_gf32_fused(
                                         u_coords + off[i], d[i], out_trees[i], wsi)
                                         ? uint8_t{1u}
                                         : uint8_t{0u};
                        }
                    });
                    bool all_ok = true;
                    for (uint32_t i = 0u; i < m; ++i) {
                        if (tok[i] == 0u) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (!all_ok) {
                        out_ws.rewind(par_tree_mark);
                        return fail();
                    }
                    built_par_trees = true;
                }
            } else {
                uint8_t tok[4]{};
                capped_par_for.run(static_cast<size_t>(m), [&](size_t cb, size_t ce) noexcept {
                    for (size_t i = cb; i < ce; ++i) {
                        Workspace wsi = Workspace::from_external(t_buf[i], tree_need[i]);
                        tok[i] = Traits::build_sparse_payload_tree(
                                     u_coords + off[i], d[i], out_trees[i], wsi)
                                     ? uint8_t{1u}
                                     : uint8_t{0u};
                    }
                });
                bool all_ok = true;
                for (uint32_t i = 0u; i < m; ++i) {
                    if (tok[i] == 0u) {
                        all_ok = false;
                        break;
                    }
                }
                if (!all_ok) {
                    out_ws.rewind(par_tree_mark);
                    return fail();
                }
                built_par_trees = true;
            }
        } else {
            out_ws.rewind(par_tree_mark);
        }
    }
    if (!built_par_trees) {
        for (uint32_t i = 0u; i < m; ++i) {
            if constexpr (Traits::kTier == Tier::Tier32) {
                if (!poly::build_sparse_payload_tree_gf32_fused(
                        u_coords + off[i], d[i], out_trees[i], out_ws)) {
                    return fail();
                }
            } else {
                if (!Traits::build_sparse_payload_tree(
                        u_coords + off[i], d[i], out_trees[i], out_ws)) {
                    return fail();
                }
            }
        }
    }
    for (uint32_t i = 0u; i < m; ++i) {
        if (!out_trees[i].valid() || out_trees[i].A_sp_len() != static_cast<size_t>(d[i]) + 1u) {
            return fail();
        }
    }

    for (uint32_t i = 0u; i < m; ++i) {
        out_w_scale[i] = out_ws.alloc<Elem>(d[i]);
        out_c_eval[i] = out_ws.alloc<Elem>(e0);
        if (!out_w_scale[i] || !out_c_eval[i]) {
            return fail();
        }
    }

    out_ran_par_scalar = false;
    // Transient scalar phase (reclaimed completely from tmp_ws before payload phase!).
    {
        Workspace::Scope scalar_scope(tmp_ws);

        uint32_t ghost_b[24]{};
        uint32_t ghost_cur[24]{};
        uint32_t num_ghost_blks = 0u;
        for (uint32_t cur = K; cur < T;) {
            uint32_t b = 0u;
            while (((cur & (uint32_t{1u} << b)) == 0u) &&
                   (cur + (uint32_t{2u} << b) <= T)) {
                ++b;
            }
            ghost_b[num_ghost_blks] = b;
            ghost_cur[num_ghost_blks] = cur;
            ++num_ghost_blks;
            cur += (uint32_t{1u} << b);
        }
        const Gf16LogExpTables* const tbl16 =
            (Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32)
                ? &gf16_log_exp_tables()
                : nullptr;
        auto eval_ghost = [&](uint32_t coord) noexcept -> Elem {
            if (num_ghost_blks == 0u) {
                return Elem{1u};
            }
            if constexpr (Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32) {
                if (T <= 65536u && coord < 65536u) {
                    uint32_t log_sum = 0u;
                    for (uint32_t gi = 0u; gi < num_ghost_blks; ++gi) {
                        const uint16_t f = static_cast<uint16_t>(
                            eval_s_omega_baseline(ghost_b[gi], coord ^ ghost_cur[gi]));
                        if (f == 0u) {
                            return Elem{0u};
                        }
                        log_sum += static_cast<uint32_t>(tbl16->log_table[f]);
                    }
                    return static_cast<Elem>(tbl16->exp_table[log_sum % kMod65535]);
                }
            }
            if constexpr (Traits::kTier == Tier::Tier32) {
                uint32_t prod = 1u;
                for (uint32_t gi = 0u; gi < num_ghost_blks; ++gi) {
                    prod = gf32_mul_log_with_tables(
                        prod, eval_s_omega_baseline(ghost_b[gi], coord ^ ghost_cur[gi]), *tbl16);
                }
                return prod;
            } else {
                Elem prod = Elem{1u};
                for (uint32_t gi = 0u; gi < num_ghost_blks; ++gi) {
                    prod = Traits::mul(
                        prod, Traits::eval_s_coord(ghost_b[gi], coord ^ ghost_cur[gi]));
                }
                return prod;
            }
        };

        auto finish_weight_denoms = [&](Elem* den_out,
                                        Elem* deriv_scratch,
                                        const Elem* cross_in,
                                        const uint32_t* coords_in,
                                        uint32_t count,
                                        Elem* scale_out) noexcept {
            if constexpr (Traits::kTier == Tier::Tier32) {
                kt->mul_vec_gf32(den_out, deriv_scratch, cross_in, count);
                if (num_ghost_blks > 0u) {
                    for (uint32_t i = 0u; i < count; ++i) {
                        deriv_scratch[i] = eval_ghost(coords_in[i]);
                    }
                    kt->mul_vec_gf32(den_out, den_out, deriv_scratch, count);
                }
                kt->batch_inv_gf32(den_out, scale_out, count);
            } else {
                for (uint32_t i = 0u; i < count; ++i) {
                    den_out[i] = Traits::mul(eval_ghost(coords_in[i]),
                                             Traits::mul(deriv_scratch[i], cross_in[i]));
                }
                Traits::batch_inv(den_out, scale_out, count);
            }
        };

        Elem* fft_A[4]{};
        for (uint32_t j = 0u; j < m; ++j) {
            fft_A[j] = tmp_ws.alloc<Elem>(T);
            if (!fft_A[j]) {
                return fail();
            }
        }
        auto eval_fft_a = [&](uint32_t j) noexcept {
            const size_t len_j = out_trees[j].A_sp_len();
            std::memcpy(fft_A[j], out_trees[j].A_sp_poly(), len_j * sizeof(Elem));
            if (len_j < static_cast<size_t>(T)) {
                std::memset(fft_A[j] + len_j, 0,
                            (static_cast<size_t>(T) - len_j) * sizeof(Elem));
            }
            Traits::lch_fft_scalar(fft_A[j], T, Elem{0u});
        };
        if (want_par && K >= 256u) {
            capped_par_for.run(static_cast<size_t>(m), [&](size_t cb, size_t ce) noexcept {
                for (size_t j = cb; j < ce; ++j) {
                    eval_fft_a(static_cast<uint32_t>(j));
                }
            });
        } else {
            for (uint32_t j = 0u; j < m; ++j) {
                eval_fft_a(j);
            }
        }

        const Workspace::Mark dg_mark = tmp_ws.mark();
        uint32_t* dg_at_l0 = nullptr;
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (num_ghost_blks > 0u) {
                dg_at_l0 = tmp_ws.alloc<uint32_t>(e0);
            }
        }
        auto fill_c_range = [&](uint32_t a_begin, uint32_t a_end) noexcept {
            if constexpr (Traits::kTier == Tier::Tier32) {
                for (uint32_t a = a_begin; a < a_end; ++a) {
                    const uint32_t l = L0[a];
                    const uint32_t dg = eval_ghost(l);
                    if (dg_at_l0 != nullptr) {
                        dg_at_l0[a] = dg;
                    }
                    const uint32_t a0 = fft_A[0][l];
                    const uint32_t a1 = fft_A[1][l];
                    const uint32_t a2 = fft_A[2][l];
                    if (m == 3u) {
                        const uint32_t dg2 = gf32_mul_log_with_tables(dg, a2, *tbl16);
                        out_c_eval[0][a] = gf32_mul_log_with_tables(dg2, a1, *tbl16);
                        out_c_eval[1][a] = gf32_mul_log_with_tables(dg2, a0, *tbl16);
                        out_c_eval[2][a] = gf32_mul_log_with_tables(
                            dg, gf32_mul_log_with_tables(a0, a1, *tbl16), *tbl16);
                    } else {
                        const uint32_t a3 = fft_A[3][l];
                        const uint32_t p01 = gf32_mul_log_with_tables(a0, a1, *tbl16);
                        const uint32_t p23 = gf32_mul_log_with_tables(a2, a3, *tbl16);
                        const uint32_t dg_p23 = gf32_mul_log_with_tables(dg, p23, *tbl16);
                        const uint32_t dg_p01 = gf32_mul_log_with_tables(dg, p01, *tbl16);
                        out_c_eval[0][a] = gf32_mul_log_with_tables(dg_p23, a1, *tbl16);
                        out_c_eval[1][a] = gf32_mul_log_with_tables(dg_p23, a0, *tbl16);
                        out_c_eval[2][a] = gf32_mul_log_with_tables(dg_p01, a3, *tbl16);
                        out_c_eval[3][a] = gf32_mul_log_with_tables(dg_p01, a2, *tbl16);
                    }
                }
            } else {
                for (uint32_t a = a_begin; a < a_end; ++a) {
                    const uint32_t l = L0[a];
                    const Elem dg = eval_ghost(l);
                    const Elem a0 = fft_A[0][l];
                    const Elem a1 = fft_A[1][l];
                    const Elem a2 = fft_A[2][l];
                    if (m == 3u) {
                        const Elem dg2 = Traits::mul(dg, a2);
                        out_c_eval[0][a] = Traits::mul(dg2, a1);
                        out_c_eval[1][a] = Traits::mul(dg2, a0);
                        out_c_eval[2][a] = Traits::mul(dg, Traits::mul(a0, a1));
                    } else {
                        const Elem a3 = fft_A[3][l];
                        const Elem p01 = Traits::mul(a0, a1);
                        const Elem p23 = Traits::mul(a2, a3);
                        const Elem dg_p23 = Traits::mul(dg, p23);
                        const Elem dg_p01 = Traits::mul(dg, p01);
                        out_c_eval[0][a] = Traits::mul(dg_p23, a1);
                        out_c_eval[1][a] = Traits::mul(dg_p23, a0);
                        out_c_eval[2][a] = Traits::mul(dg_p01, a3);
                        out_c_eval[3][a] = Traits::mul(dg_p01, a2);
                    }
                }
            }
        };
        if (want_par && e0 >= 1024u) {
            const size_t chunks =
                std::min<size_t>(static_cast<size_t>(eff_threads), static_cast<size_t>(e0));
            capped_par_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                if (cb >= ce) return;
                const size_t q = static_cast<size_t>(e0) / chunks;
                const size_t r = static_cast<size_t>(e0) % chunks;
                const uint32_t ab = static_cast<uint32_t>(cb * q + std::min(cb, r));
                const uint32_t ae = static_cast<uint32_t>(ce * q + std::min(ce, r));
                fill_c_range(ab, ae);
            });
        } else {
            fill_c_range(0u, e0);
        }

        bool fast_full_deriv_done = false;
        if constexpr (Traits::kTier == Tier::Tier32) {
            // R2-1A §4 On-Grid Adjoint Weights (sigma == 0 always; zero empty-coset search,
            // zero shifted GF32 FFTs, zero off-grid eval_ghost on repairs).
            if (num_ghost_blks == 0u || dg_at_l0 != nullptr) {
                Workspace::Scope og_scope(tmp_ws);
                uint32_t* fd_out[4]{};
                bool og_alloc = true;
                for (uint32_t i = 0u; i < m; ++i) {
                    fd_out[i] = tmp_ws.alloc<uint32_t>(d[i]);
                    if (!fd_out[i]) {
                        og_alloc = false;
                        break;
                    }
                }
                if (og_alloc) {
                    const poly::SparsePayloadTree<uint32_t>* tree_ptrs[4]{};
                    const uint32_t* coord_ptrs[4]{};
                    const uint32_t* fft_ptrs[4]{};
                    for (uint32_t i = 0u; i < m; ++i) {
                        tree_ptrs[i] = &out_trees[i];
                        coord_ptrs[i] = u_coords + off[i];
                        fft_ptrs[i] = fft_A[i];
                    }
                    if (poly::eval_ongrid_adjoint_weights_gf32_par(
                            tree_ptrs, coord_ptrs, m, T, fft_ptrs, L0, e0, dg_at_l0, fd_out,
                            tmp_ws, capped_par_for, eff_threads)) {
                        if (want_par && K >= 1024u) {
                            capped_par_for.run(static_cast<size_t>(m),
                                               [&](size_t cb, size_t ce) noexcept {
                                                   for (size_t i = cb; i < ce; ++i) {
                                                       kt->batch_inv_gf32(fd_out[i], out_w_scale[i],
                                                                          d[i]);
                                                   }
                                               });
                        } else {
                            for (uint32_t i = 0u; i < m; ++i) {
                                kt->batch_inv_gf32(fd_out[i], out_w_scale[i], d[i]);
                            }
                        }
                        if (want_par && K >= 256u) {
                            out_ran_par_scalar = true;
                        }
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                        detail::fountain_diag_inc(detail::kDiagOnGridAdjoint);
#endif
                        fast_full_deriv_done = true;
                    }
                }
            }
            // Reclaim dg_at_l0 before legacy fallbacks so tight custom init_scratch never regresses.
            tmp_ws.rewind(dg_mark);
        }
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (!fast_full_deriv_done) {
                Workspace::Scope fd_scope(tmp_ws);
                uint32_t* fd_out[4]{};
                uint32_t* dg_tmp[4]{};
                bool fd_alloc = true;
                for (uint32_t i = 0u; i < m; ++i) {
                    fd_out[i] = tmp_ws.alloc<uint32_t>(d[i]);
                    dg_tmp[i] = (num_ghost_blks > 0u) ? tmp_ws.alloc<uint32_t>(d[i]) : nullptr;
                    if (!fd_out[i] || (num_ghost_blks > 0u && !dg_tmp[i])) {
                        fd_alloc = false;
                        break;
                    }
                }
                if (fd_alloc) {
                    const poly::SparsePayloadTree<uint32_t>* tree_ptrs[4]{};
                    const uint32_t* fft_ptrs[4]{};
                    for (uint32_t i = 0u; i < m; ++i) {
                        tree_ptrs[i] = &out_trees[i];
                        fft_ptrs[i] = fft_A[i];
                    }
                    if (poly::eval_full_product_deriv_multi_tree_gf32_par(
                            tree_ptrs, m, T, fft_ptrs, fd_out, tmp_ws,
                            capped_par_for, eff_threads)) {
                        auto finish_one_fd = [&](uint32_t i) noexcept {
                            const uint32_t di = d[i];
                            if (num_ghost_blks > 0u) {
                                const uint32_t* uc = u_coords + off[i];
                                uint32_t* dg = dg_tmp[i];
                                for (uint32_t r = 0u; r < di; ++r) {
                                    dg[r] = eval_ghost(uc[r]);
                                }
                                kt->mul_vec_gf32(fd_out[i], fd_out[i], dg, di);
                            }
                            kt->batch_inv_gf32(fd_out[i], out_w_scale[i], di);
                        };
                        if (want_par && K >= 256u) {
                            if (K >= 1024u) {
                                capped_par_for.run(static_cast<size_t>(m),
                                                   [&](size_t cb, size_t ce) noexcept {
                                                       for (size_t i = cb; i < ce; ++i) {
                                                           finish_one_fd(static_cast<uint32_t>(i));
                                                       }
                                                   });
                            } else {
                                for (uint32_t i = 0u; i < m; ++i) {
                                    finish_one_fd(i);
                                }
                            }
                            out_ran_par_scalar = true;
                        } else {
                            for (uint32_t i = 0u; i < m; ++i) {
                                finish_one_fd(i);
                            }
                        }
                        fast_full_deriv_done = true;
                    }
                }
            }
        }

        if (!fast_full_deriv_done) {
            auto build_b_poly = [&](uint32_t i, Elem* b_buf) noexcept {
                bool init = false;
                for (uint32_t j = 0u; j < m; ++j) {
                    if (j == i) continue;
                    if (!init) {
                        std::memcpy(b_buf, fft_A[j], static_cast<size_t>(T) * sizeof(Elem));
                        init = true;
                    } else {
                        if constexpr (Traits::kTier == Tier::Tier32) {
                            kt->mul_vec_gf32(b_buf, b_buf, fft_A[j], T);
                        } else {
                            for (uint32_t r = 0u; r < T; ++r) {
                                b_buf[r] = Traits::mul(b_buf[r], fft_A[j][r]);
                            }
                        }
                    }
                }
                Traits::lch_ifft_scalar(b_buf, T, Elem{0u});
            };

            auto eval_subtree_weights = [&](uint32_t i, Elem* b_buf, Elem* deriv_i, Elem* cross_i,
                                            Elem* den_i, Workspace& ws_i) noexcept -> bool {
                const uint32_t di = d[i];
                const size_t b_len = static_cast<size_t>(K - di) + 1u;
                if (di == 1u && u_coords[off[i]] < T) {
                    const uint32_t uc = u_coords[off[i]];
                    deriv_i[0] = Elem{1u};
                    Elem prod = Elem{1u};
                    for (uint32_t j = 0u; j < m; ++j) {
                        if (j == i) continue;
                        prod = Traits::mul(prod, fft_A[j][uc]);
                    }
                    cross_i[0] = prod;
                    finish_weight_denoms(den_i, deriv_i, cross_i, u_coords + off[i], 1u,
                                         out_w_scale[i]);
                    return true;
                }
                build_b_poly(i, b_buf);
                if constexpr (Traits::kTier == Tier::Tier32) {
                    Workspace::Scope s(ws_i);
                    if (!poly::eval_deriv_and_cross_with_sparse_tree_gf32(
                            out_trees[i], b_buf, b_len, deriv_i, cross_i, ws_i)) {
                        return false;
                    }
                } else {
                    {
                        Workspace::Scope s(ws_i);
                        if (!Traits::eval_derivative_at_roots(out_trees[i].scalar_tree, deriv_i,
                                                              ws_i)) {
                            return false;
                        }
                    }
                    {
                        Workspace::Scope s(ws_i);
                        if (!Traits::eval_multipoint_with_tree(
                                b_buf, b_len, out_trees[i].scalar_tree, cross_i, ws_i)) {
                            return false;
                        }
                    }
                }
                finish_weight_denoms(den_i, deriv_i, cross_i, u_coords + off[i], di,
                                     out_w_scale[i]);
                return true;
            };

            size_t per_sub_ws[4]{};
            size_t max_sub_ws = 0u;
            bool sub_ws_ok = true;
            for (uint32_t i = 0u; i < m; ++i) {
                const uint32_t di = d[i];
                const size_t b_len = static_cast<size_t>(K - di) + 1u;
                const size_t mp_b = poly::multipoint_eval_workspace_bytes(Traits::kTier, di, b_len);
                const size_t sub_b = poly::subproduct_tree_workspace_bytes(Traits::kTier, di);
                const size_t dpoly_b =
                    align_up((static_cast<size_t>(di) + 1u) * sizeof(Elem), kWorkspaceAlignment);
                size_t extra_b = 0u;
                if constexpr (Traits::kTier == Tier::Tier32) {
                    extra_b = align_up(
                        static_cast<size_t>(next_pow2(di)) * size_t{6u} * sizeof(Elem) +
                            size_t{4096u},
                        kWorkspaceAlignment);
                } else {
                    extra_b = align_up(dpoly_b + size_t{2048u}, kWorkspaceAlignment);
                }
                if (is_saturated_size(mp_b) || is_saturated_size(sub_b) ||
                    !add_checked(std::max(mp_b, sub_b), extra_b, per_sub_ws[i])) {
                    sub_ws_ok = false;
                    break;
                }
                per_sub_ws[i] = align_up(per_sub_ws[i], kWorkspaceAlignment);
                max_sub_ws = std::max(max_sub_ws, per_sub_ws[i]);
            }

            if (want_par && K >= 256u && sub_ws_ok) {
                const size_t per_slot_arrs =
                    align_up(static_cast<size_t>(T) * sizeof(Elem), kWorkspaceAlignment) +
                    size_t{3u} * align_up(static_cast<size_t>(Q) * sizeof(Elem), kWorkspaceAlignment);
                const size_t rem_avail = aligned_remaining_bytes(tmp_ws);
                uint32_t par_wave = 0u;
                size_t slot_total = 0u;
                if (add_checked(per_slot_arrs, max_sub_ws, slot_total) && slot_total > 0u) {
                    const size_t max_slots = rem_avail / slot_total;
                    if (max_slots >= m) {
                        par_wave = m;
                    } else if (max_slots >= 2u) {
                        par_wave = 2u;
                    }
                }
                if (par_wave >= 2u) {
                    Workspace::Scope par_w_scope(tmp_ws);
                    Elem* b_slot[4]{};
                    Elem* drv_slot[4]{};
                    Elem* crs_slot[4]{};
                    Elem* den_slot[4]{};
                    uint8_t* ws_slot[4]{};
                    bool slot_alloc_ok = true;
                    for (uint32_t s = 0u; s < par_wave; ++s) {
                        b_slot[s] = tmp_ws.alloc<Elem>(T);
                        drv_slot[s] = tmp_ws.alloc<Elem>(Q);
                        crs_slot[s] = tmp_ws.alloc<Elem>(Q);
                        den_slot[s] = tmp_ws.alloc<Elem>(Q);
                        ws_slot[s] = static_cast<uint8_t*>(
                            tmp_ws.alloc_bytes(max_sub_ws, kWorkspaceAlignment));
                        if (!b_slot[s] || !drv_slot[s] || !crs_slot[s] || !den_slot[s] || !ws_slot[s]) {
                            slot_alloc_ok = false;
                            break;
                        }
                    }
                    if (slot_alloc_ok) {
                        bool all_ok = true;
                        for (uint32_t base = 0u; base < m && all_ok; base += par_wave) {
                            const uint32_t wcnt = std::min<uint32_t>(par_wave, m - base);
                            uint8_t wok[4]{};
                            capped_par_for.run(static_cast<size_t>(wcnt),
                                               [&](size_t cb, size_t ce) noexcept {
                                                 for (size_t s = cb; s < ce; ++s) {
                                                     const uint32_t idx =
                                                         base + static_cast<uint32_t>(s);
                                                     Workspace wsi = Workspace::from_external(
                                                         ws_slot[s], max_sub_ws);
                                                     wok[s] = eval_subtree_weights(
                                                                  idx, b_slot[s], drv_slot[s],
                                                                  crs_slot[s], den_slot[s], wsi)
                                                                  ? uint8_t{1u}
                                                                  : uint8_t{0u};
                                                 }
                                             });
                            for (uint32_t s = 0u; s < wcnt; ++s) {
                                if (wok[s] == 0u) {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if (!all_ok) {
                            return fail();
                        }
                        out_ran_par_scalar = true;
                    }
                }
            }

            if (!out_ran_par_scalar) {
                Elem* const b_buf = tmp_ws.alloc<Elem>(T);
                Elem* const deriv_i = tmp_ws.alloc<Elem>(Q);
                Elem* const cross_i = tmp_ws.alloc<Elem>(Q);
                Elem* const den_i = tmp_ws.alloc<Elem>(Q);
                if (!b_buf || !deriv_i || !cross_i || !den_i) {
                    return fail();
                }
                for (uint32_t i = 0u; i < m; ++i) {
                    if (!eval_subtree_weights(i, b_buf, deriv_i, cross_i, den_i, tmp_ws)) {
                        return fail();
                    }
                }
            }
        }
    }

    if (separate_ws) {
        tmp_ws.rewind(tmp_entry);
    }
    return true;
}

template <typename Traits>
[[nodiscard]] bool decode_regime_c_ragged_dyadic(DecodeContext& ctx) noexcept {
    using Elem = typename Traits::Elem;
    Workspace::Scope ragged_scope(*ctx.scratch);

    const uint32_t K = ctx.st->k;
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t L = ctx.st->plane_bytes;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;

    if (T < 16u || log_t < 4u || K <= (T >> 1u) || K >= T || e0 == 0u) {
        return false;
    }

    const uint32_t Q = T >> 2u;
    const uint32_t log_q = log_t - 2u;
    const auto* const ps = static_cast<const PlanScalars<Elem>*>(ctx.plan_scalars);
    const bool use_plan = (ps != nullptr && ctx.plan_kind == PlanScalarKind::RaggedDyadic);

    const uint64_t log_k = std::max<uint32_t>(1u, ceil_log2(K));
    const uint64_t est_work = mul_sat_u64(
        mul_sat_u64(static_cast<uint64_t>(K), static_cast<uint64_t>(L)),
        mul_sat_u64(4ull, log_k * log_k));
    const uint32_t eff_threads =
        effective_sparse_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/true);
    const bool want_par = (eff_threads > 1u);

    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    const size_t strip_bytes = effective_sparse_strip_bytes(*ctx.cfg);
    size_t num_slabs = 1u;
    bool par_groups = want_par;
    if (want_par) {
        const uint32_t target_slabs = ceil_div_u32(eff_threads, kGroups);
        num_slabs = compute_sparse_strip_count(L, strip_bytes, target_slabs);
    }
    // Preserve 8-way dual-packed parallel path for even non-pow2 K on tiny packets (S <= 128)
    // when building fresh trees (precomputed plans already committed to RaggedDyadic!).
    if constexpr (Traits::kTier == Tier::Tier32) {
        if (!use_plan && L <= size_t{32u} && num_slabs == size_t{1u} && ((K & 1u) == 0u)) {
            return false;
        }
    }

    uint32_t d[4]{};
    uint32_t off[4]{};
    uint32_t m = 0u;
    poly::SparsePayloadTree<Elem> trees[4]{};
    const Elem* w_scale[4]{};
    const Elem* c_eval[4]{};
    bool ran_par_scalar = false;

    if (use_plan) {
        m = ps->ragged_m;
        for (uint32_t i = 0u; i < m; ++i) {
            d[i] = ps->ragged_d[i];
            off[i] = ps->ragged_off[i];
            trees[i] = ps->ragged_trees[i];
            w_scale[i] = ps->ragged_w_scale[i];
            c_eval[i] = ps->ragged_c_eval[i];
        }
    } else {
        Elem* w_scale_mut[4]{};
        Elem* c_eval_mut[4]{};
        if (!build_ragged_dyadic_scalars<Traits>(
                K, T, Q, num_sys, e0, ctx.S0, ctx.L0, ctx.sel_coords, ctx.kt,
                ctx.parallel_for, eff_threads, *ctx.scratch, *ctx.scratch,
                m, d, off, trees, w_scale_mut, c_eval_mut, ran_par_scalar)) {
            return false;
        }
        for (uint32_t i = 0u; i < m; ++i) {
            w_scale[i] = w_scale_mut[i];
            c_eval[i] = c_eval_mut[i];
        }
    }

    // Precompute quarter slices of sorted ctx.L0[0..e0-1] for q = 0..3.
    uint32_t qa_begin[4]{};
    uint32_t qa_end[4]{};
    uint32_t q_out_pow2[4]{};
    uint32_t last_active_q = 0u;
    {
        uint32_t a = 0u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            qa_begin[q] = a;
            const uint32_t q_hi = (q + 1u) * Q;
            while (a < e0 && ctx.L0[a] < q_hi) {
                ++a;
            }
            qa_end[q] = a;
            if (qa_begin[q] < qa_end[q]) {
                const uint32_t max_rel = ctx.L0[qa_end[q] - 1u] - q * Q;
                q_out_pow2[q] = next_pow2(max_rel + 1u);
                last_active_q = q;
            }
        }
    }

    // Payload Phase: Q-row working set (buf_Q + tmp_Q + w_rows = 3*Q = 0.75*T rows, half of B0!).
    constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
    constexpr size_t kPtrsPerLine =
        std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));

    const size_t init_workers =
        par_groups ? std::min<size_t>(static_cast<size_t>(kGroups) * num_slabs,
                                      static_cast<size_t>(eff_threads))
                   : size_t{1u};
    const size_t init_max_slab_w = max_slab_width(L, num_slabs);
    size_t tile_cap = bypass_sparse_tile_cap(T >> 1u, kPlanes, init_workers, init_max_slab_w);
    const size_t w_ptr_elems_w = align_up(kPlanes * static_cast<size_t>(Q), kPtrsPerLine);

    struct RaggedLayout {
        size_t w_stride = 0u;
        size_t q_plane_bytes = 0u;
        size_t acc_plane_bytes = 0u;
        size_t per_merge_bytes = 0u;
        size_t per_worker_data = 0u;
        size_t workers = 0u;
        size_t active_tasks = 0u;
        size_t data_pool_bytes = 0u;
        size_t all_w_ptr_elems = 0u;
        bool use_acc_out = false;
    };

    auto check_ragged_fit = [&](size_t slabs, bool parallel_groups, size_t cur_tile_cap,
                                bool want_acc_out, RaggedLayout& out) noexcept -> bool {
        const size_t max_w = max_slab_width(L, slabs);
        const size_t tiled_w = std::min<size_t>(max_w, cur_tile_cap);
        const size_t w_stride =
            std::max<size_t>(kCacheLineBytes, align_up(tiled_w, kCacheLineBytes));

        size_t raw_merge = 0u;
        for (uint32_t i = 0u; i < m; ++i) {
            const size_t rm = poly::sparse_payload_merge_scratch_bytes(Traits::kTier, d[i], tiled_w);
            if (is_saturated_size(rm)) {
                return false;
            }
            raw_merge = std::max(raw_merge, rm);
        }
        if (raw_merge > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
            return false;
        }
        const size_t per_merge =
            std::max<size_t>(kWorkspaceAlignment, align_up(raw_merge, kWorkspaceAlignment));

        size_t q_plane = 0u;
        size_t acc_plane = 0u;
        size_t q_tile_bytes = 0u;
        size_t acc_tile_bytes = 0u;
        size_t tile_bytes = 0u;
        size_t per_worker_raw = 0u;
        // 3 Q-row slabs per plane: buf_Q, tmp_Q, w_rows (+ optional worker-private acc_out[e0]
        // eliminating 4-pass false sharing & strided DRAM RMWs on out_src_ptrs!).
        if (!mul_checked(static_cast<size_t>(Q), w_stride, q_plane) ||
            !mul_checked(kPlanes * size_t{3u}, q_plane, q_tile_bytes)) {
            return false;
        }
        if (want_acc_out) {
            if (!mul_checked(static_cast<size_t>(e0), w_stride, acc_plane) ||
                !mul_checked(kPlanes, acc_plane, acc_tile_bytes)) {
                return false;
            }
        }
        if (!add_checked(q_tile_bytes, acc_tile_bytes, tile_bytes) ||
            !aligned_add_checked(per_worker_raw, tile_bytes) ||
            !aligned_add_checked(per_worker_raw, per_merge)) {
            return false;
        }
        const size_t active_tasks =
            (parallel_groups ? static_cast<size_t>(kGroups) : size_t{1u}) * slabs;
        const size_t workers = parallel_groups
                                   ? std::min<size_t>(active_tasks, static_cast<size_t>(eff_threads))
                                   : size_t{1u};
        size_t data_pool = 0u;
        size_t all_ptrs = 0u;
        size_t ptr_bytes = 0u;
        size_t total_req = 0u;
        if (!mul_checked(workers, per_worker_raw, data_pool) ||
            !mul_checked(workers, w_ptr_elems_w, all_ptrs) ||
            !mul_checked(all_ptrs, sizeof(const uint8_t*), ptr_bytes) ||
            !aligned_add_checked(total_req, data_pool) ||
            !aligned_add_checked(total_req, ptr_bytes) ||
            !aligned_add_checked(total_req, workers) ||
            !aligned_add_checked(total_req, size_t{256u}) ||
            total_req > ctx.scratch->remaining()) {
            return false;
        }
        out.w_stride = w_stride;
        out.q_plane_bytes = q_plane;
        out.acc_plane_bytes = acc_plane;
        out.per_merge_bytes = per_merge;
        out.per_worker_data = per_worker_raw;
        out.workers = workers;
        out.active_tasks = active_tasks;
        out.data_pool_bytes = data_pool;
        out.all_w_ptr_elems = all_ptrs;
        out.use_acc_out = want_acc_out;
        return true;
    };

    auto step_down_tile_cap = [](size_t cap) noexcept -> size_t {
        if (cap > size_t{256u}) return size_t{256u};
        if (cap > size_t{128u}) return size_t{128u};
        return kCacheLineBytes;
    };
    // Prefer worker-private acc_out whenever it fits at the initial parallelism/tile_cap
    // (eliminates m-pass false sharing on non-64B-aligned S=1408 and turns 4 DRAM RMWs into 1 store!).
    RaggedLayout lay{};
    bool fits = check_ragged_fit(num_slabs, par_groups, tile_cap, /*want_acc_out=*/true, lay);
    if (!fits) {
        fits = check_ragged_fit(num_slabs, par_groups, tile_cap, /*want_acc_out=*/false, lay);
    }
    while (!fits && tile_cap > kCacheLineBytes) {
        tile_cap = step_down_tile_cap(tile_cap);
        fits = check_ragged_fit(num_slabs, par_groups, tile_cap, /*want_acc_out=*/false, lay);
    }
    while (!fits && num_slabs > 1u) {
        num_slabs >>= 1u;
        fits = check_ragged_fit(num_slabs, par_groups, tile_cap, /*want_acc_out=*/false, lay);
    }
    if (!fits && par_groups) {
        par_groups = false;
        num_slabs = 1u;
        fits = check_ragged_fit(num_slabs, par_groups, tile_cap, /*want_acc_out=*/false, lay);
    }
    if (!fits) {
        return false;
    }

    uint8_t* const worker_pool =
        static_cast<uint8_t*>(ctx.scratch->alloc_bytes(lay.data_pool_bytes, kWorkspaceAlignment));
    const uint8_t** const w_ptr_pool = ctx.scratch->alloc<const uint8_t*>(lay.all_w_ptr_elems);
    uint8_t* const worker_ok = ctx.scratch->alloc<uint8_t>(lay.workers);
    if (!worker_pool || !w_ptr_pool || !worker_ok) {
        return false;
    }
    std::memset(worker_ok, 1, lay.workers);

    const size_t tile_section = align_up(
        kPlanes * (size_t{3u} * lay.q_plane_bytes + lay.acc_plane_bytes), kWorkspaceAlignment);

    auto run_ragged_worker = [&](size_t wid, uint32_t g, size_t b0, size_t b1) noexcept -> bool {
        uint8_t* const wbase = worker_pool + wid * lay.per_worker_data;
        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
        uint8_t* buf_Q[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* tmp_Q[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* w_rows[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* acc_out[4] = {nullptr, nullptr, nullptr, nullptr};
        const uint8_t** w_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};

        uint8_t* cur = wbase;
        for (size_t q = 0u; q < kPlanes; ++q) {
            buf_Q[p0 + q] = cur;
            cur += lay.q_plane_bytes;
        }
        for (size_t q = 0u; q < kPlanes; ++q) {
            tmp_Q[p0 + q] = cur;
            cur += lay.q_plane_bytes;
        }
        for (size_t q = 0u; q < kPlanes; ++q) {
            w_rows[p0 + q] = cur;
            cur += lay.q_plane_bytes;
        }
        if (lay.use_acc_out) {
            for (size_t q = 0u; q < kPlanes; ++q) {
                acc_out[p0 + q] = cur;
                cur += lay.acc_plane_bytes;
            }
        }
        const uint8_t** const pbase = w_ptr_pool + wid * w_ptr_elems_w;
        for (size_t q = 0u; q < kPlanes; ++q) {
            w_ptrs[p0 + q] = pbase + q * static_cast<size_t>(Q);
            for (uint32_t r = 0u; r < Q; ++r) {
                w_ptrs[p0 + q][r] = w_rows[p0 + q] + static_cast<size_t>(r) * lay.w_stride;
            }
        }
        Workspace merge_ws = Workspace::from_external(wbase + tile_section, lay.per_merge_bytes);

        auto load_u_row = [&](uint32_t u_idx, uint32_t dst_row, size_t sb, size_t w,
                              Elem coeff) noexcept {
            if (u_idx < num_sys) {
                load_scale_src_tile<Traits>(ctx, w_rows, dst_row, lay.w_stride, ctx.S0[u_idx], g,
                                            sb, w, coeff);
            } else {
                load_scale_rep_tile<Traits>(ctx, w_rows, dst_row, lay.w_stride, u_idx - num_sys, g,
                                            sb, w, coeff);
            }
        };

        auto emit_slice = [&](uint32_t a_begin, uint32_t a_end, uint8_t* const src_slab[4],
                              uint32_t base_row, bool first_pass, const Elem* ci, size_t sb,
                              size_t w) noexcept {
            const uint8_t* const csrc[4] = {src_slab[0], src_slab[1], src_slab[2], src_slab[3]};
            if (lay.use_acc_out) {
                if (first_pass) {
                    for (uint32_t a = a_begin; a < a_end; ++a) {
                        Traits::scale_row(*ctx.kt, acc_out, a, csrc, ctx.L0[a] - base_row,
                                          lay.w_stride, g, ci[a], 0u, w);
                    }
                } else {
                    for (uint32_t a = a_begin; a < a_end; ++a) {
                        Traits::mul_add_row(*ctx.kt, acc_out, a, csrc, ctx.L0[a] - base_row,
                                            lay.w_stride, g, ci[a], 0u, w);
                    }
                }
                return;
            }
            if (first_pass) {
                for (uint32_t a = a_begin; a < a_end; ++a) {
                    const uint32_t l = ctx.L0[a];
                    store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], csrc, l - base_row,
                                                 lay.w_stride, g, sb, w, ci[a]);
                }
            } else {
                for (uint32_t a = a_begin; a < a_end; ++a) {
                    const uint32_t l = ctx.L0[a];
                    xor_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], csrc, l - base_row,
                                               lay.w_stride, g, sb, w, ci[a]);
                }
            }
        };

        for (size_t sb = b0; sb < b1; sb += tile_cap) {
            const size_t w = std::min<size_t>(tile_cap, b1 - sb);
            for (uint32_t i = 0u; i < m; ++i) {
                const bool first_pass = (i == 0u);
                const uint32_t di = d[i];
                const uint32_t base_u = off[i];
                const Elem* const wi = w_scale[i];
                const Elem* const ci = c_eval[i];

                if (di == 1u) {
                    // Constant polynomial N_i(x) = w_0: 0 FFTs!
                    load_u_row(base_u, 0u, sb, w, wi[0]);
                    const uint8_t* const cwr[4] = {w_rows[0], w_rows[1], w_rows[2], w_rows[3]};
                    if (lay.use_acc_out) {
                        if (first_pass) {
                            for (uint32_t a = 0u; a < e0; ++a) {
                                Traits::scale_row(*ctx.kt, acc_out, a, cwr, 0u, lay.w_stride, g,
                                                  ci[a], 0u, w);
                            }
                        } else {
                            for (uint32_t a = 0u; a < e0; ++a) {
                                Traits::mul_add_row(*ctx.kt, acc_out, a, cwr, 0u, lay.w_stride, g,
                                                    ci[a], 0u, w);
                            }
                        }
                    } else if (first_pass) {
                        for (uint32_t a = 0u; a < e0; ++a) {
                            const uint32_t l = ctx.L0[a];
                            store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], cwr, 0u,
                                                         lay.w_stride, g, sb, w, ci[a]);
                        }
                    } else {
                        for (uint32_t a = 0u; a < e0; ++a) {
                            const uint32_t l = ctx.L0[a];
                            xor_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], cwr, 0u,
                                                       lay.w_stride, g, sb, w, ci[a]);
                        }
                    }
                    continue;
                }

                for (uint32_t r = 0u; r < di; ++r) {
                    load_u_row(base_u + r, r, sb, w, wi[r]);
                }

                const uint32_t Mi = next_pow2(di);
                if (Mi == Q) {
                    // Full Q-row subtree: root-spectrum bypass gives quarter q = 0 FREE!
                    {
                        Workspace::Scope ms(merge_ws);
                        if (!Traits::merge_sparse_slab_root_spectrum(
                                *ctx.kt, trees[i], w_ptrs, buf_Q, lay.w_stride, g, 0u, w,
                                merge_ws, Q)) {
                            return false;
                        }
                    }
                    if (qa_begin[0] < qa_end[0]) {
                        emit_slice(qa_begin[0], qa_end[0], buf_Q, 0u, first_pass, ci, sb, w);
                    }
                    if (last_active_q >= 1u) {
                        Traits::ifft(*ctx.kt, buf_Q, lay.w_stride, g, log_q, Elem{0u}, 0u, w);
                        const uint8_t* const cbuf[4] = {buf_Q[0], buf_Q[1], buf_Q[2], buf_Q[3]};
                        for (uint32_t q = 1u; q <= last_active_q; ++q) {
                            if (qa_begin[q] >= qa_end[q]) {
                                continue;
                            }
                            const uint32_t q_base = q * Q;
                            const Elem shift_q = Traits::omega(q_base);
                            const uint32_t out_m = q_out_pow2[q];
                            if (out_m < Q) {
                                const uint32_t sub_log = floor_log2(out_m);
                                Traits::fft_subcoset(*ctx.kt, tmp_Q, cbuf, lay.w_stride, g, log_q,
                                                     sub_log, 0u, shift_q, 0u, w);
                                emit_slice(qa_begin[q], qa_end[q], tmp_Q, q_base, first_pass, ci,
                                           sb, w);
                            } else if (q == last_active_q) {
                                Traits::fft(*ctx.kt, buf_Q, lay.w_stride, g, log_q, shift_q, 0u, w);
                                emit_slice(qa_begin[q], qa_end[q], buf_Q, q_base, first_pass, ci,
                                           sb, w);
                            } else {
                                Traits::fft_subcoset(*ctx.kt, tmp_Q, cbuf, lay.w_stride, g, log_q,
                                                     log_q, 0u, shift_q, 0u, w);
                                emit_slice(qa_begin[q], qa_end[q], tmp_Q, q_base, first_pass, ci,
                                           sb, w);
                            }
                        }
                    }
                } else {
                    // Small remainder subtree (2 <= di, Mi = next_pow2(di) < Q): L2-hot Mi cosets!
                    {
                        Workspace::Scope ms(merge_ws);
                        if (!Traits::merge_sparse_slab(
                                *ctx.kt, trees[i], w_ptrs, buf_Q, lay.w_stride, g, 0u, w,
                                merge_ws, Mi)) {
                            return false;
                        }
                    }
                    for (uint32_t r = di; r < Mi; ++r) {
                        Traits::zero_row(buf_Q, r, lay.w_stride, g, 0u, w);
                    }
                    const uint32_t log_m = floor_log2(Mi);
                    const uint8_t* const cbuf[4] = {buf_Q[0], buf_Q[1], buf_Q[2], buf_Q[3]};
                    uint32_t a = 0u;
                    while (a < e0) {
                        const uint32_t c_lo = ctx.L0[a] & ~(Mi - 1u);
                        const uint32_t c_hi = c_lo + Mi;
                        const uint32_t a_begin = a;
                        while (a < e0 && ctx.L0[a] < c_hi) {
                            ++a;
                        }
                        const uint32_t a_end = a;
                        const uint32_t max_rel = ctx.L0[a_end - 1u] - c_lo;
                        const uint32_t out_m = next_pow2(max_rel + 1u);
                        const uint32_t sub_log = floor_log2(out_m);
                        const Elem shift_c = Traits::omega(c_lo);
                        if (a_end == e0 && out_m == Mi) {
                            Traits::fft(*ctx.kt, buf_Q, lay.w_stride, g, log_m, shift_c, 0u, w);
                            emit_slice(a_begin, a_end, buf_Q, c_lo, first_pass, ci, sb, w);
                        } else {
                            Traits::fft_subcoset(*ctx.kt, tmp_Q, cbuf, lay.w_stride, g, log_m,
                                                 sub_log, 0u, shift_c, 0u, w);
                            emit_slice(a_begin, a_end, tmp_Q, c_lo, first_pass, ci, sb, w);
                        }
                    }
                }
            }
            if (lay.use_acc_out) {
                const uint8_t* const cacc[4] = {acc_out[0], acc_out[1], acc_out[2], acc_out[3]};
                for (uint32_t a = 0u; a < e0; ++a) {
                    store_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], cacc, a,
                                           lay.w_stride, g, sb, w);
                }
            }
        }
        return true;
    };

    bool ok = true;
    if (!par_groups || lay.active_tasks <= 1u) {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            if (!run_ragged_worker(0u, g, 0u, L)) {
                ok = false;
                break;
            }
        }
    } else {
        ctx.parallel_for.run(lay.workers, [&](size_t cb, size_t ce) noexcept {
            if (cb >= ce) return;
            const size_t q = lay.active_tasks / lay.workers;
            const size_t r = lay.active_tasks % lay.workers;
            const size_t tb = cb * q + std::min(cb, r);
            const size_t te = ce * q + std::min(ce, r);
            for (size_t task = tb; task < te; ++task) {
                const uint32_t g = static_cast<uint32_t>(task / num_slabs);
                const size_t s = task % num_slabs;
                size_t b0 = 0u;
                size_t b1 = 0u;
                compute_slab_bounds(L, num_slabs, s, b0, b1);
                if (b0 < b1) {
                    if (!run_ragged_worker(cb, g, b0, b1)) {
                        worker_ok[cb] = 0u;
                        break;
                    }
                }
            }
        });
        for (size_t w = 0u; w < lay.workers; ++w) {
            if (worker_ok[w] == 0u) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        return false;
    }
    detail::fountain_diag_inc(detail::kDiagMidpointBypass);
    if (ran_par_scalar) {
        detail::fountain_diag_inc(detail::kDiagMidpointParScalar);
    }
    {
        const bool par_dispatched = par_groups && (lay.active_tasks > 1u);
        const size_t actual_slabs = par_dispatched ? num_slabs : size_t{1u};
        const size_t actual_tasks = par_dispatched ? lay.active_tasks : size_t{1u};
        size_t f0 = 0u, f1 = 0u, l0 = 0u, l1 = 0u;
        compute_slab_bounds(L, actual_slabs, 0u, f0, f1);
        compute_slab_bounds(L, actual_slabs, actual_slabs - 1u, l0, l1);
        detail::fountain_diag_set(detail::kDiagLastSparseSlabs, static_cast<uint64_t>(actual_slabs));
        detail::fountain_diag_set(detail::kDiagLastSparseFirstW, static_cast<uint64_t>(f1 - f0));
        detail::fountain_diag_set(detail::kDiagLastSparseLastW, static_cast<uint64_t>(l1 - l0));
        detail::fountain_diag_set(detail::kDiagLastSparseTasks, static_cast<uint64_t>(actual_tasks));
        detail::fountain_diag_set(detail::kDiagLastBypassTileCap, static_cast<uint64_t>(tile_cap));
        detail::fountain_diag_set(detail::kDiagLastBypassEffThreads,
                                  static_cast<uint64_t>(eff_threads));
        detail::fountain_diag_set(detail::kDiagLastBypassDualPacked, uint64_t{0u});
    }
    return true;
}

template <typename Traits>
[[nodiscard]] bool build_midpoint_2way_scalars(
    uint32_t K,
    uint32_t T,
    uint32_t num_sys,
    uint32_t e0,
    const uint32_t* S0,
    const uint32_t* L0,
    const uint32_t* sel_coords,
    const KernelTable* kt,
    ParallelForFn parallel_for,
    uint32_t eff_threads,
    Workspace& out_ws,
    Workspace& tmp_ws,
    uint32_t& out_deg_l,
    uint32_t& out_deg_r,
    poly::SparsePayloadTree<typename Traits::Elem>& out_left_tree,
    poly::SparsePayloadTree<typename Traits::Elem>& out_right_tree,
    typename Traits::Elem*& out_w_scale_L,
    typename Traits::Elem*& out_w_scale_R,
    typename Traits::Elem*& out_c_L,
    typename Traits::Elem*& out_c_R,
    bool& out_ran_par_scalar) noexcept {
    using Elem = typename Traits::Elem;
    const bool separate_ws = (&out_ws != &tmp_ws);
    const Workspace::Mark tmp_entry = tmp_ws.mark();
    auto fail = [&]() noexcept -> bool {
        if (separate_ws) {
            tmp_ws.rewind(tmp_entry);
        }
        return false;
    };

    const uint32_t deg_l = K >> 1u;
    const uint32_t deg_r = K - deg_l;
    if (deg_l == 0u || deg_r == 0u ||
        static_cast<size_t>(deg_l) + 1u > static_cast<size_t>(T) ||
        static_cast<size_t>(deg_r) + 1u > static_cast<size_t>(T)) {
        return fail();
    }
    out_deg_l = deg_l;
    out_deg_r = deg_r;

    const bool want_par = (eff_threads > 1u);
    CappedParallelFor capped_pf_adapter{parallel_for, eff_threads};
    const ParallelForFn capped_par_for = capped_pf_adapter.fn();

    uint32_t* const u_coords = tmp_ws.alloc<uint32_t>(K);
    if (!u_coords) {
        return fail();
    }
    for (uint32_t i = 0u; i < num_sys; ++i) {
        u_coords[i] = S0[i];
    }
    for (uint32_t b = 0u; b < e0; ++b) {
        u_coords[num_sys + b] = sel_coords[b];
    }

    const size_t lt_need = poly::sparse_payload_tree_workspace_bytes(Traits::kTier, deg_l);
    const size_t rt_need = poly::sparse_payload_tree_workspace_bytes(Traits::kTier, deg_r);
    bool built_par_trees = false;
    if (want_par && K >= 256u && !is_saturated_size(lt_need) && !is_saturated_size(rt_need)) {
        size_t both_trees_need = 0u;
        if (aligned_add_checked(both_trees_need, lt_need) &&
            aligned_add_checked(both_trees_need, rt_need) &&
            both_trees_need + size_t{4096u} <= out_ws.remaining()) {
            const Workspace::Mark par_tree_mark = out_ws.mark();
            uint8_t* const lt_buf =
                static_cast<uint8_t*>(out_ws.alloc_bytes(lt_need, kWorkspaceAlignment));
            uint8_t* const rt_buf =
                static_cast<uint8_t*>(out_ws.alloc_bytes(rt_need, kWorkspaceAlignment));
            if (lt_buf && rt_buf) {
                if constexpr (Traits::kTier == Tier::Tier32) {
                    Workspace ws_l = Workspace::from_external(lt_buf, lt_need);
                    Workspace ws_r = Workspace::from_external(rt_buf, rt_need);
                    if (!poly::build_two_sparse_payload_trees_gf32_par(
                            u_coords, deg_l, u_coords + deg_l, deg_r, out_left_tree, ws_l,
                            out_right_tree, ws_r, capped_par_for, eff_threads)) {
                        out_ws.rewind(par_tree_mark);
                        return fail();
                    }
                    built_par_trees = true;
                } else {
                    uint8_t tree_ok[2] = {0u, 0u};
                    capped_par_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                        for (size_t h = cb; h < ce; ++h) {
                            if (h == 0u) {
                                Workspace ws_l = Workspace::from_external(lt_buf, lt_need);
                                tree_ok[0] = Traits::build_sparse_payload_tree(u_coords, deg_l,
                                                                               out_left_tree, ws_l)
                                                 ? uint8_t{1u}
                                                 : uint8_t{0u};
                            } else {
                                Workspace ws_r = Workspace::from_external(rt_buf, rt_need);
                                tree_ok[1] = Traits::build_sparse_payload_tree(
                                                 u_coords + deg_l, deg_r, out_right_tree, ws_r)
                                                 ? uint8_t{1u}
                                                 : uint8_t{0u};
                            }
                        }
                    });
                    if (tree_ok[0] == 0u || tree_ok[1] == 0u) {
                        out_ws.rewind(par_tree_mark);
                        return fail();
                    }
                    built_par_trees = true;
                }
            } else {
                out_ws.rewind(par_tree_mark);
            }
        }
    }
    if (!built_par_trees) {
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (!poly::build_sparse_payload_tree_gf32_fused(u_coords, deg_l, out_left_tree,
                                                            out_ws) ||
                !poly::build_sparse_payload_tree_gf32_fused(u_coords + deg_l, deg_r, out_right_tree,
                                                            out_ws)) {
                return fail();
            }
        } else {
            if (!Traits::build_sparse_payload_tree(u_coords, deg_l, out_left_tree, out_ws) ||
                !Traits::build_sparse_payload_tree(u_coords + deg_l, deg_r, out_right_tree,
                                                   out_ws)) {
                return fail();
            }
        }
    }
    if (!out_left_tree.valid() || !out_right_tree.valid() ||
        out_left_tree.A_sp_len() != static_cast<size_t>(deg_l) + 1u ||
        out_right_tree.A_sp_len() != static_cast<size_t>(deg_r) + 1u) {
        return fail();
    }

    Elem* const w_scale_L = out_ws.alloc<Elem>(deg_l);
    Elem* const w_scale_R = out_ws.alloc<Elem>(deg_r);
    Elem* const c_L = out_ws.alloc<Elem>(e0);
    Elem* const c_R = out_ws.alloc<Elem>(e0);
    if (!w_scale_L || !w_scale_R || !c_L || !c_R) {
        return fail();
    }
    out_w_scale_L = w_scale_L;
    out_w_scale_R = w_scale_R;
    out_c_L = c_L;
    out_c_R = c_R;

    out_ran_par_scalar = false;
    {
        Workspace::Scope scalar_scope(tmp_ws);

        uint32_t ghost_b[24]{};
        uint32_t ghost_cur[24]{};
        uint32_t num_ghost_blks = 0u;
        for (uint32_t cur = K; cur < T;) {
            uint32_t b = 0u;
            while (((cur & (uint32_t{1u} << b)) == 0u) &&
                   (cur + (uint32_t{2u} << b) <= T)) {
                ++b;
            }
            ghost_b[num_ghost_blks] = b;
            ghost_cur[num_ghost_blks] = cur;
            ++num_ghost_blks;
            cur += (uint32_t{1u} << b);
        }
        const Gf16LogExpTables* const tbl16 =
            (Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32)
                ? &gf16_log_exp_tables()
                : nullptr;
        auto eval_ghost = [&](uint32_t coord) noexcept -> Elem {
            if (num_ghost_blks == 0u) {
                return Elem{1u};
            }
            if constexpr (Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32) {
                if (T <= 65536u && coord < 65536u) {
                    uint32_t log_sum = 0u;
                    for (uint32_t gi = 0u; gi < num_ghost_blks; ++gi) {
                        const uint16_t f = static_cast<uint16_t>(
                            eval_s_omega_baseline(ghost_b[gi], coord ^ ghost_cur[gi]));
                        if (f == 0u) {
                            return Elem{0u};
                        }
                        log_sum += static_cast<uint32_t>(tbl16->log_table[f]);
                    }
                    return static_cast<Elem>(tbl16->exp_table[log_sum % kMod65535]);
                }
            }
            if constexpr (Traits::kTier == Tier::Tier32) {
                uint32_t prod = 1u;
                for (uint32_t gi = 0u; gi < num_ghost_blks; ++gi) {
                    prod = gf32_mul_log_with_tables(
                        prod, eval_s_omega_baseline(ghost_b[gi], coord ^ ghost_cur[gi]), *tbl16);
                }
                return prod;
            } else {
                Elem prod = Elem{1u};
                for (uint32_t gi = 0u; gi < num_ghost_blks; ++gi) {
                    prod = Traits::mul(
                        prod, Traits::eval_s_coord(ghost_b[gi], coord ^ ghost_cur[gi]));
                }
                return prod;
            }
        };

        auto finish_weight_denoms = [&](Elem* den_out,
                                        Elem* deriv_scratch,
                                        const Elem* cross_in,
                                        const uint32_t* coords_in,
                                        uint32_t count,
                                        Elem* scale_out) noexcept {
            if constexpr (Traits::kTier == Tier::Tier32) {
                kt->mul_vec_gf32(den_out, deriv_scratch, cross_in, count);
                if (num_ghost_blks > 0u) {
                    for (uint32_t i = 0u; i < count; ++i) {
                        deriv_scratch[i] = eval_ghost(coords_in[i]);
                    }
                    kt->mul_vec_gf32(den_out, den_out, deriv_scratch, count);
                }
                kt->batch_inv_gf32(den_out, scale_out, count);
            } else {
                for (uint32_t i = 0u; i < count; ++i) {
                    den_out[i] = Traits::mul(eval_ghost(coords_in[i]),
                                             Traits::mul(deriv_scratch[i], cross_in[i]));
                }
                Traits::batch_inv(den_out, scale_out, count);
            }
        };

        bool ongrid_2way_done = false;
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (T >= 4u && deg_l <= (T >> 1u) && deg_r <= (T >> 1u)) {
                Workspace::Scope og_scope(tmp_ws);
                uint32_t* const fft_l = tmp_ws.alloc<uint32_t>(T);
                uint32_t* const fft_r = tmp_ws.alloc<uint32_t>(T);
                uint32_t* const fd_l = tmp_ws.alloc<uint32_t>(deg_l);
                uint32_t* const fd_r = tmp_ws.alloc<uint32_t>(deg_r);
                uint32_t* const dg_l0 =
                    (num_ghost_blks > 0u) ? tmp_ws.alloc<uint32_t>(e0) : nullptr;
                if (fft_l && fft_r && fd_l && fd_r && (num_ghost_blks == 0u || dg_l0 != nullptr)) {
                    auto eval_half_fft = [&](uint32_t h) noexcept {
                        const auto& tr = (h == 0u) ? out_left_tree : out_right_tree;
                        uint32_t* const dst = (h == 0u) ? fft_l : fft_r;
                        const size_t len = tr.A_sp_len();
                        std::memcpy(dst, tr.A_sp_poly(), len * sizeof(uint32_t));
                        if (len < static_cast<size_t>(T)) {
                            std::memset(dst + len, 0,
                                        (static_cast<size_t>(T) - len) * sizeof(uint32_t));
                        }
                        Traits::lch_fft_scalar(dst, T, uint32_t{0u});
                    };
                    if (want_par && K >= 256u) {
                        capped_par_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                            for (size_t h = cb; h < ce; ++h) {
                                eval_half_fft(static_cast<uint32_t>(h));
                            }
                        });
                    } else {
                        eval_half_fft(0u);
                        eval_half_fft(1u);
                    }

                    auto fill_2way_c = [&](uint32_t ab, uint32_t ae) noexcept {
                        if (num_ghost_blks == 0u) {
                            for (uint32_t a = ab; a < ae; ++a) {
                                const uint32_t l = L0[a];
                                c_L[a] = fft_r[l];
                                c_R[a] = fft_l[l];
                            }
                        } else {
                            for (uint32_t a = ab; a < ae; ++a) {
                                const uint32_t l = L0[a];
                                const uint32_t dg = eval_ghost(l);
                                dg_l0[a] = dg;
                                c_L[a] = gf32_mul_log_with_tables(dg, fft_r[l], *tbl16);
                                c_R[a] = gf32_mul_log_with_tables(dg, fft_l[l], *tbl16);
                            }
                        }
                    };
                    if (want_par && e0 >= 1024u) {
                        const size_t chunks = std::min<size_t>(static_cast<size_t>(eff_threads),
                                                               static_cast<size_t>(e0));
                        capped_par_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                            if (cb >= ce) return;
                            const size_t q = static_cast<size_t>(e0) / chunks;
                            const size_t r = static_cast<size_t>(e0) % chunks;
                            const uint32_t ab = static_cast<uint32_t>(cb * q + std::min(cb, r));
                            const uint32_t ae = static_cast<uint32_t>(ce * q + std::min(ce, r));
                            fill_2way_c(ab, ae);
                        });
                    } else {
                        fill_2way_c(0u, e0);
                    }

                    const poly::SparsePayloadTree<uint32_t>* const tree_ptrs[2] = {
                        &out_left_tree, &out_right_tree};
                    const uint32_t* const coord_ptrs[2] = {u_coords, u_coords + deg_l};
                    const uint32_t* const fft_ptrs[2] = {fft_l, fft_r};
                    uint32_t* const fd_ptrs[2] = {fd_l, fd_r};
                    if (poly::eval_ongrid_adjoint_weights_gf32_par(
                            tree_ptrs, coord_ptrs, 2u, T, fft_ptrs, L0, e0, dg_l0, fd_ptrs,
                            tmp_ws, capped_par_for, eff_threads)) {
                        if (want_par && K >= 1024u) {
                            capped_par_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                                for (size_t h = cb; h < ce; ++h) {
                                    if (h == 0u) {
                                        kt->batch_inv_gf32(fd_l, w_scale_L, deg_l);
                                    } else {
                                        kt->batch_inv_gf32(fd_r, w_scale_R, deg_r);
                                    }
                                }
                            });
                        } else {
                            kt->batch_inv_gf32(fd_l, w_scale_L, deg_l);
                            kt->batch_inv_gf32(fd_r, w_scale_R, deg_r);
                        }
                        if (want_par && K >= 256u) {
                            out_ran_par_scalar = true;
                        }
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                        detail::fountain_diag_inc(detail::kDiagOnGridAdjoint);
#endif
                        ongrid_2way_done = true;
                    }
                }
            }
        }

        if (!ongrid_2way_done) {
            Elem* const A_L_deriv = tmp_ws.alloc<Elem>(deg_l);
            Elem* const A_R_deriv = tmp_ws.alloc<Elem>(deg_r);
            Elem* const A_R_at_L = tmp_ws.alloc<Elem>(deg_l);
            Elem* const A_L_at_R = tmp_ws.alloc<Elem>(deg_r);
            Elem* const den_L = tmp_ws.alloc<Elem>(deg_l);
            Elem* const den_R = tmp_ws.alloc<Elem>(deg_r);
            Elem* const eval_buf_L = tmp_ws.alloc<Elem>(T);
            if (!A_L_deriv || !A_R_deriv || !A_R_at_L || !A_L_at_R ||
                !den_L || !den_R || !eval_buf_L) {
                return fail();
            }

            const size_t dpoly_l =
                align_up((static_cast<size_t>(deg_l) + 1u) * sizeof(Elem), kWorkspaceAlignment);
            const size_t dpoly_r =
                align_up((static_cast<size_t>(deg_r) + 1u) * sizeof(Elem), kWorkspaceAlignment);
            const size_t sub_l = poly::subproduct_tree_workspace_bytes(Traits::kTier, deg_l);
            const size_t sub_r = poly::subproduct_tree_workspace_bytes(Traits::kTier, deg_r);
            const size_t mp_deriv_l = poly::multipoint_eval_workspace_bytes(Traits::kTier, deg_l, deg_l);
            const size_t mp_deriv_r = poly::multipoint_eval_workspace_bytes(Traits::kTier, deg_r, deg_r);
            const size_t mp_cross_l = poly::multipoint_eval_workspace_bytes(
                Traits::kTier, deg_l, static_cast<size_t>(deg_r) + 1u);
            const size_t mp_cross_r = poly::multipoint_eval_workspace_bytes(
                Traits::kTier, deg_r, static_cast<size_t>(deg_l) + 1u);
            size_t deriv_need_l = 0u;
            size_t deriv_need_r = 0u;
            const bool par_sizes_ok =
                !is_saturated_size(sub_l) && !is_saturated_size(sub_r) &&
                !is_saturated_size(mp_deriv_l) && !is_saturated_size(mp_deriv_r) &&
                !is_saturated_size(mp_cross_l) && !is_saturated_size(mp_cross_r) &&
                add_checked(dpoly_l, mp_deriv_l, deriv_need_l) &&
                add_checked(dpoly_r, mp_deriv_r, deriv_need_r);
            size_t tmp_l = par_sizes_ok ? std::max({sub_l, mp_cross_l, deriv_need_l}) : size_t{0u};
            size_t tmp_r = par_sizes_ok ? std::max({sub_r, mp_cross_r, deriv_need_r}) : size_t{0u};
            if constexpr (Traits::kTier == Tier::Tier32) {
                if (par_sizes_ok) {
                    const size_t min_8way_l = align_up(
                        static_cast<size_t>(next_pow2(deg_l)) * size_t{10u} * sizeof(Elem) +
                            size_t{8192u},
                        kWorkspaceAlignment);
                    const size_t min_8way_r = align_up(
                        static_cast<size_t>(next_pow2(deg_r)) * size_t{10u} * sizeof(Elem) +
                            size_t{8192u},
                        kWorkspaceAlignment);
                    tmp_l = std::max(tmp_l, min_8way_l);
                    tmp_r = std::max(tmp_r, min_8way_r);
                }
            }
            if (want_par && K >= 256u && par_sizes_ok) {
                Workspace::Scope par_eval_scope(tmp_ws);
                size_t par_need = 0u;
                if (aligned_add_checked(par_need, static_cast<size_t>(T) * sizeof(Elem)) &&
                    aligned_add_checked(par_need, tmp_l) &&
                    aligned_add_checked(par_need, tmp_r) &&
                    par_need <= aligned_remaining_bytes(tmp_ws)) {
                    Elem* const eval_buf_R = tmp_ws.alloc<Elem>(T);
                    uint8_t* const buf_l =
                        static_cast<uint8_t*>(tmp_ws.alloc_bytes(tmp_l, kWorkspaceAlignment));
                    uint8_t* const buf_r =
                        static_cast<uint8_t*>(tmp_ws.alloc_bytes(tmp_r, kWorkspaceAlignment));
                    if (eval_buf_R && buf_l && buf_r) {
                        if constexpr (Traits::kTier == Tier::Tier32) {
                            Workspace ws0 = Workspace::from_external(buf_l, tmp_l);
                            Workspace ws1 = Workspace::from_external(buf_r, tmp_r);
                            if (poly::eval_deriv_and_cross_two_trees_gf32_par(
                                    out_left_tree, out_right_tree, A_L_deriv, A_R_at_L, A_R_deriv,
                                    A_L_at_R, T, eval_buf_L, eval_buf_R, ws0, ws1, capped_par_for,
                                    eff_threads)) {
                                if (K >= 1024u) {
                                    capped_par_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                                        for (size_t h = cb; h < ce; ++h) {
                                            if (h == 0u) {
                                                finish_weight_denoms(den_L, A_L_deriv, A_R_at_L,
                                                                     u_coords, deg_l, w_scale_L);
                                            } else {
                                                finish_weight_denoms(den_R, A_R_deriv, A_L_at_R,
                                                                     u_coords + deg_l, deg_r,
                                                                     w_scale_R);
                                            }
                                        }
                                    });
                                } else {
                                    finish_weight_denoms(den_L, A_L_deriv, A_R_at_L, u_coords, deg_l,
                                                         w_scale_L);
                                    finish_weight_denoms(den_R, A_R_deriv, A_L_at_R, u_coords + deg_l,
                                                         deg_r, w_scale_R);
                                }
                                for (uint32_t a = 0u; a < e0; ++a) {
                                    const uint32_t l = L0[a];
                                    c_L[a] = eval_buf_R[l];
                                    c_R[a] = eval_buf_L[l];
                                }
                                if (num_ghost_blks > 0u) {
                                    for (uint32_t a = 0u; a < e0; ++a) {
                                        eval_buf_L[a] = eval_ghost(L0[a]);
                                    }
                                    kt->mul_vec_gf32(c_L, c_L, eval_buf_L, e0);
                                    kt->mul_vec_gf32(c_R, c_R, eval_buf_L, e0);
                                }
                                out_ran_par_scalar = true;
                            }
                        } else {
                            uint8_t half_ok[2] = {1u, 1u};
                            capped_par_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                                for (size_t h = cb; h < ce; ++h) {
                                    if (h == 0u) {
                                        Workspace ws0 = Workspace::from_external(buf_l, tmp_l);
                                        {
                                            Workspace::Scope s(ws0);
                                            if (!Traits::eval_derivative_at_roots(
                                                    out_left_tree.scalar_tree, A_L_deriv, ws0)) {
                                                half_ok[0] = 0u;
                                                continue;
                                            }
                                        }
                                        {
                                            Workspace::Scope s(ws0);
                                            if (!Traits::eval_multipoint_with_tree(
                                                    out_right_tree.A_sp_poly(),
                                                    out_right_tree.A_sp_len(),
                                                    out_left_tree.scalar_tree, A_R_at_L, ws0)) {
                                                half_ok[0] = 0u;
                                                continue;
                                            }
                                        }
                                        const size_t len_l = out_left_tree.A_sp_len();
                                        std::memcpy(eval_buf_L, out_left_tree.A_sp_poly(),
                                                    len_l * sizeof(Elem));
                                        if (len_l < static_cast<size_t>(T)) {
                                            std::memset(eval_buf_L + len_l, 0,
                                                        (static_cast<size_t>(T) - len_l) *
                                                            sizeof(Elem));
                                        }
                                        Traits::lch_fft_scalar(eval_buf_L, T, Elem{0u});
                                        finish_weight_denoms(den_L, A_L_deriv, A_R_at_L, u_coords,
                                                             deg_l, w_scale_L);
                                    } else {
                                        Workspace ws1 = Workspace::from_external(buf_r, tmp_r);
                                        {
                                            Workspace::Scope s(ws1);
                                            if (!Traits::eval_derivative_at_roots(
                                                    out_right_tree.scalar_tree, A_R_deriv, ws1)) {
                                                half_ok[1] = 0u;
                                                continue;
                                            }
                                        }
                                        {
                                            Workspace::Scope s(ws1);
                                            if (!Traits::eval_multipoint_with_tree(
                                                    out_left_tree.A_sp_poly(),
                                                    out_left_tree.A_sp_len(),
                                                    out_right_tree.scalar_tree, A_L_at_R, ws1)) {
                                                half_ok[1] = 0u;
                                                continue;
                                            }
                                        }
                                        const size_t len_r = out_right_tree.A_sp_len();
                                        std::memcpy(eval_buf_R, out_right_tree.A_sp_poly(),
                                                    len_r * sizeof(Elem));
                                        if (len_r < static_cast<size_t>(T)) {
                                            std::memset(eval_buf_R + len_r, 0,
                                                        (static_cast<size_t>(T) - len_r) *
                                                            sizeof(Elem));
                                        }
                                        Traits::lch_fft_scalar(eval_buf_R, T, Elem{0u});
                                        finish_weight_denoms(den_R, A_R_deriv, A_L_at_R,
                                                             u_coords + deg_l, deg_r, w_scale_R);
                                    }
                                }
                            });
                            if (half_ok[0] == 0u || half_ok[1] == 0u) {
                                return fail();
                            }
                            for (uint32_t a = 0u; a < e0; ++a) {
                                const uint32_t l = L0[a];
                                const Elem dg_l = eval_ghost(l);
                                c_L[a] = Traits::mul(dg_l, eval_buf_R[l]);
                                c_R[a] = Traits::mul(dg_l, eval_buf_L[l]);
                            }
                            out_ran_par_scalar = true;
                        }
                    }
                }
            }

            if (!out_ran_par_scalar) {
                if constexpr (Traits::kTier == Tier::Tier32) {
                    {
                        Workspace::Scope s(tmp_ws);
                        if (!poly::eval_deriv_and_cross_with_sparse_tree_gf32(
                                out_left_tree, out_right_tree.A_sp_poly(), out_right_tree.A_sp_len(),
                                A_L_deriv, A_R_at_L, tmp_ws)) {
                            return fail();
                        }
                    }
                    {
                        Workspace::Scope s(tmp_ws);
                        if (!poly::eval_deriv_and_cross_with_sparse_tree_gf32(
                                out_right_tree, out_left_tree.A_sp_poly(), out_left_tree.A_sp_len(),
                                A_R_deriv, A_L_at_R, tmp_ws)) {
                            return fail();
                        }
                    }
                } else {
                    {
                        Workspace::Scope s(tmp_ws);
                        if (!Traits::eval_derivative_at_roots(out_left_tree.scalar_tree, A_L_deriv,
                                                              tmp_ws)) {
                            return fail();
                        }
                    }
                    {
                        Workspace::Scope s(tmp_ws);
                        if (!Traits::eval_derivative_at_roots(out_right_tree.scalar_tree, A_R_deriv,
                                                              tmp_ws)) {
                            return fail();
                        }
                    }
                    {
                        Workspace::Scope s(tmp_ws);
                        if (!Traits::eval_multipoint_with_tree(out_right_tree.A_sp_poly(),
                                                               out_right_tree.A_sp_len(),
                                                               out_left_tree.scalar_tree, A_R_at_L,
                                                               tmp_ws)) {
                            return fail();
                        }
                    }
                    {
                        Workspace::Scope s(tmp_ws);
                        if (!Traits::eval_multipoint_with_tree(out_left_tree.A_sp_poly(),
                                                               out_left_tree.A_sp_len(),
                                                               out_right_tree.scalar_tree, A_L_at_R,
                                                               tmp_ws)) {
                            return fail();
                        }
                    }
                }

                const size_t len_l = out_left_tree.A_sp_len();
                std::memcpy(eval_buf_L, out_left_tree.A_sp_poly(), len_l * sizeof(Elem));
                if (len_l < static_cast<size_t>(T)) {
                    std::memset(eval_buf_L + len_l, 0,
                                (static_cast<size_t>(T) - len_l) * sizeof(Elem));
                }
                Traits::lch_fft_scalar(eval_buf_L, T, Elem{0u});
                for (uint32_t a = 0u; a < e0; ++a) {
                    c_R[a] = eval_buf_L[L0[a]];
                }

                const size_t len_r = out_right_tree.A_sp_len();
                std::memcpy(eval_buf_L, out_right_tree.A_sp_poly(), len_r * sizeof(Elem));
                if (len_r < static_cast<size_t>(T)) {
                    std::memset(eval_buf_L + len_r, 0,
                                (static_cast<size_t>(T) - len_r) * sizeof(Elem));
                }
                Traits::lch_fft_scalar(eval_buf_L, T, Elem{0u});
                if constexpr (Traits::kTier == Tier::Tier32) {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        c_L[a] = eval_buf_L[L0[a]];
                    }
                    if (num_ghost_blks > 0u) {
                        for (uint32_t a = 0u; a < e0; ++a) {
                            eval_buf_L[a] = eval_ghost(L0[a]);
                        }
                        kt->mul_vec_gf32(c_L, c_L, eval_buf_L, e0);
                        kt->mul_vec_gf32(c_R, c_R, eval_buf_L, e0);
                    }
                } else {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const uint32_t l = L0[a];
                        const Elem dg_l = eval_ghost(l);
                        c_L[a] = Traits::mul(dg_l, eval_buf_L[l]);
                        c_R[a] = Traits::mul(dg_l, c_R[a]);
                    }
                }

                finish_weight_denoms(den_L, A_L_deriv, A_R_at_L, u_coords, deg_l, w_scale_L);
                finish_weight_denoms(den_R, A_R_deriv, A_L_at_R, u_coords + deg_l, deg_r, w_scale_R);
            }
        }
    }

    if (separate_ws) {
        tmp_ws.rewind(tmp_entry);
    }
    return true;
}

template <typename Traits>
[[nodiscard]] bool decode_regime_c_root_bypass(DecodeContext& ctx) noexcept {
    using Elem = typename Traits::Elem;
    const auto* const ps = static_cast<const PlanScalars<Elem>*>(ctx.plan_scalars);

    if (ps != nullptr && ctx.plan_kind == PlanScalarKind::RaggedDyadic) {
        return decode_regime_c_ragged_dyadic<Traits>(ctx);
    }

    // Wave D (F1-A1): Route non-pow2 K in (T/2, 7/8 * T] (T >= 16) to ragged dyadic top
    // partition (strictly fewer padded tree rows than 2-way midpoint: sum next_pow2(d[i]) < T).
    if (ps == nullptr && ctx.st->domain_t >= 16u && ctx.st->k > (ctx.st->domain_t >> 1u) &&
        ctx.st->k <= ctx.st->domain_t - (ctx.st->domain_t >> 3u) && ctx.e0 > 0u) {
        if (decode_regime_c_ragged_dyadic<Traits>(ctx)) {
            return true;
        }
    }

    Workspace::Scope bypass_scope(*ctx.scratch);

    const uint32_t K = ctx.st->k;
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t L = ctx.st->plane_bytes;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;

    if (K < 2u || log_t == 0u || e0 == 0u) {
        return false;
    }

    const uint64_t log_k = std::max<uint32_t>(1u, ceil_log2(K));
    const uint64_t est_work = mul_sat_u64(
        mul_sat_u64(static_cast<uint64_t>(K), static_cast<uint64_t>(L)),
        mul_sat_u64(4ull, log_k * log_k));
    const uint32_t eff_threads =
        effective_sparse_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/true);
    const bool want_par = (eff_threads > 1u);
    CappedParallelFor capped_pf_adapter{ctx.parallel_for, eff_threads};
    const ParallelForFn capped_par_for = capped_pf_adapter.fn();

    uint32_t deg_l = K >> 1u;
    uint32_t deg_r = K - deg_l;
    poly::SparsePayloadTree<Elem> left_tree{};
    poly::SparsePayloadTree<Elem> right_tree{};
    const Elem* w_scale_L = nullptr;
    const Elem* w_scale_R = nullptr;
    const Elem* c_L = nullptr;
    const Elem* c_R = nullptr;
    bool ran_par_scalar = false;

    if (ps != nullptr && ctx.plan_kind == PlanScalarKind::Midpoint2Way) {
        deg_l = ps->mid_deg_l;
        deg_r = ps->mid_deg_r;
        left_tree = ps->mid_left_tree;
        right_tree = ps->mid_right_tree;
        w_scale_L = ps->mid_w_scale_L;
        w_scale_R = ps->mid_w_scale_R;
        c_L = ps->mid_c_L;
        c_R = ps->mid_c_R;
    } else {
        Elem* w_scale_L_mut = nullptr;
        Elem* w_scale_R_mut = nullptr;
        Elem* c_L_mut = nullptr;
        Elem* c_R_mut = nullptr;
        if (!build_midpoint_2way_scalars<Traits>(
                K, T, num_sys, e0, ctx.S0, ctx.L0, ctx.sel_coords, ctx.kt,
                ctx.parallel_for, eff_threads, *ctx.scratch, *ctx.scratch,
                deg_l, deg_r, left_tree, right_tree,
                w_scale_L_mut, w_scale_R_mut, c_L_mut, c_R_mut, ran_par_scalar)) {
            return false;
        }
        w_scale_L = w_scale_L_mut;
        w_scale_R = w_scale_R_mut;
        c_L = c_L_mut;
        c_R = c_R_mut;
    }

    // Payload Phase: 64 B ceiling-strip dispatch + single T-row tile per worker!
    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
    static_assert(kWorkspaceAlignment % sizeof(uint8_t*) == 0u,
                  "Workspace alignment must be a multiple of pointer size");
    constexpr size_t kPtrsPerLine =
        std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));

    const size_t strip_bytes = effective_sparse_strip_bytes(*ctx.cfg);

    size_t num_slabs = 1u;
    bool par_groups = want_par;
    if (want_par) {
        const uint32_t target_slabs = ceil_div_u32(eff_threads, kGroups);
        num_slabs = compute_sparse_strip_count(L, strip_bytes, target_slabs);
    }

    const bool use_dual_packed =
        (Traits::kTier == Tier::Tier32) && (L <= size_t{32u}) && (deg_l == deg_r) &&
        (num_slabs == size_t{1u});
    const size_t dual_r_off = (L <= size_t{16u}) ? size_t{16u} : size_t{32u};
    const size_t dual_span = dual_r_off + L;

    const size_t init_workers =
        par_groups ? std::min<size_t>(static_cast<size_t>(kGroups) * num_slabs,
                                      static_cast<size_t>(eff_threads))
                   : size_t{1u};
    const size_t init_max_slab_w = max_slab_width(L, num_slabs);
    size_t tile_cap = bypass_sparse_tile_cap(T, kPlanes, init_workers, init_max_slab_w);
    const size_t w_ptr_elems_w = align_up(kPlanes * static_cast<size_t>(deg_r), kPtrsPerLine);

    struct BypassLayout {
        size_t w_stride = 0u;
        size_t buf_t_plane_bytes = 0u;
        size_t w_rows_plane_bytes = 0u;
        size_t per_merge_bytes = 0u;
        size_t per_worker_data = 0u;
        size_t workers = 0u;
        size_t active_tasks = 0u;
        size_t data_pool_bytes = 0u;
        size_t all_w_ptr_elems = 0u;
    };

    auto check_bypass_fit = [&](size_t slabs, bool parallel_groups, size_t cur_tile_cap,
                                BypassLayout& out) noexcept -> bool {
        const size_t max_w = max_slab_width(L, slabs);
        const size_t tiled_w = std::min<size_t>(max_w, cur_tile_cap);
        const size_t merge_w = use_dual_packed ? dual_span : tiled_w;
        const size_t w_stride =
            std::max<size_t>(kCacheLineBytes, align_up(merge_w, kCacheLineBytes));

        // Prove BOTH Left and Right merge scratch fit BEFORE committing Left!
        const size_t raw_ml = poly::sparse_payload_merge_scratch_bytes(Traits::kTier, deg_l, merge_w);
        const size_t raw_mr = poly::sparse_payload_merge_scratch_bytes(Traits::kTier, deg_r, merge_w);
        if (is_saturated_size(raw_ml) || is_saturated_size(raw_mr)) {
            return false;
        }
        const size_t raw_merge = std::max(raw_ml, raw_mr);
        if (raw_merge > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
            return false;
        }
        const size_t per_merge =
            std::max<size_t>(kWorkspaceAlignment, align_up(raw_merge, kWorkspaceAlignment));

        size_t bt_plane = 0u;
        size_t wr_plane = 0u;
        size_t tile_bytes = 0u;
        size_t per_worker_raw = 0u;
        if (!mul_checked(static_cast<size_t>(T), w_stride, bt_plane) ||
            !mul_checked(static_cast<size_t>(deg_r), w_stride, wr_plane) ||
            !mul_checked(kPlanes, bt_plane + wr_plane, tile_bytes) ||
            !aligned_add_checked(per_worker_raw, tile_bytes) ||
            !aligned_add_checked(per_worker_raw, per_merge)) {
            return false;
        }
        const size_t active_tasks =
            (parallel_groups ? static_cast<size_t>(kGroups) : size_t{1u}) * slabs;
        const size_t workers = parallel_groups
                                   ? std::min<size_t>(active_tasks, static_cast<size_t>(eff_threads))
                                   : size_t{1u};
        size_t data_pool = 0u;
        size_t all_ptrs = 0u;
        size_t ptr_bytes = 0u;
        size_t total_req = 0u;
        if (!mul_checked(workers, per_worker_raw, data_pool) ||
            !mul_checked(workers, w_ptr_elems_w, all_ptrs) ||
            !mul_checked(all_ptrs, sizeof(const uint8_t*), ptr_bytes) ||
            !aligned_add_checked(total_req, data_pool) ||
            !aligned_add_checked(total_req, ptr_bytes) ||
            !aligned_add_checked(total_req, workers) ||
            !aligned_add_checked(total_req, size_t{256u}) ||
            total_req > ctx.scratch->remaining()) {
            return false;
        }
        out.w_stride = w_stride;
        out.buf_t_plane_bytes = bt_plane;
        out.w_rows_plane_bytes = wr_plane;
        out.per_merge_bytes = per_merge;
        out.per_worker_data = per_worker_raw;
        out.workers = workers;
        out.active_tasks = active_tasks;
        out.data_pool_bytes = data_pool;
        out.all_w_ptr_elems = all_ptrs;
        return true;
    };

    auto step_down_tile_cap = [](size_t cap) noexcept -> size_t {
        if (cap > size_t{256u}) return size_t{256u};
        if (cap > size_t{128u}) return size_t{128u};
        return kCacheLineBytes;
    };
    BypassLayout lay{};
    bool fits = check_bypass_fit(num_slabs, par_groups, tile_cap, lay);
    while (!fits && tile_cap > kCacheLineBytes) {
        tile_cap = step_down_tile_cap(tile_cap);
        fits = check_bypass_fit(num_slabs, par_groups, tile_cap, lay);
    }
    while (!fits && num_slabs > 1u) {
        num_slabs >>= 1u;
        fits = check_bypass_fit(num_slabs, par_groups, tile_cap, lay);
    }
    if (!fits && par_groups) {
        par_groups = false;
        num_slabs = 1u;
        fits = check_bypass_fit(num_slabs, par_groups, tile_cap, lay);
    }
    if (!fits) {
        return false;
    }

    uint8_t* const worker_pool =
        static_cast<uint8_t*>(ctx.scratch->alloc_bytes(lay.data_pool_bytes, kWorkspaceAlignment));
    const uint8_t** const w_ptr_pool = ctx.scratch->alloc<const uint8_t*>(lay.all_w_ptr_elems);
    uint8_t* const worker_ok = ctx.scratch->alloc<uint8_t>(lay.workers);
    if (!worker_pool || !w_ptr_pool || !worker_ok) {
        return false;
    }
    std::memset(worker_ok, 1, lay.workers);

    const size_t tile_section = align_up(
        kPlanes * (lay.buf_t_plane_bytes + lay.w_rows_plane_bytes), kWorkspaceAlignment);

    auto run_bypass_worker = [&](size_t wid, uint32_t g, size_t b0, size_t b1) noexcept -> bool {
        uint8_t* const wbase = worker_pool + wid * lay.per_worker_data;
        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
        uint8_t* buf_T[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* w_rows[4] = {nullptr, nullptr, nullptr, nullptr};
        const uint8_t** w_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};

        uint8_t* cur = wbase;
        for (size_t q = 0u; q < kPlanes; ++q) {
            buf_T[p0 + q] = cur;
            cur += lay.buf_t_plane_bytes;
        }
        for (size_t q = 0u; q < kPlanes; ++q) {
            w_rows[p0 + q] = cur;
            cur += lay.w_rows_plane_bytes;
        }
        const uint8_t** const pbase = w_ptr_pool + wid * w_ptr_elems_w;
        for (size_t q = 0u; q < kPlanes; ++q) {
            w_ptrs[p0 + q] = pbase + q * static_cast<size_t>(deg_r);
            for (uint32_t r = 0u; r < deg_r; ++r) {
                w_ptrs[p0 + q][r] = w_rows[p0 + q] + static_cast<size_t>(r) * lay.w_stride;
            }
        }
        Workspace merge_ws = Workspace::from_external(wbase + tile_section, lay.per_merge_bytes);

        auto load_u_row = [&](uint32_t u_idx, uint32_t dst_row, size_t sb, size_t w,
                              Elem coeff) noexcept {
            if (u_idx < num_sys) {
                load_scale_src_tile<Traits>(ctx, w_rows, dst_row, lay.w_stride, ctx.S0[u_idx], g,
                                            sb, w, coeff);
            } else {
                load_scale_rep_tile<Traits>(ctx, w_rows, dst_row, lay.w_stride, u_idx - num_sys, g,
                                            sb, w, coeff);
            }
        };

        if constexpr (Traits::kTier == Tier::Tier32) {
            if (use_dual_packed) {
                // [W2-P3] + [W2-MT] Horizontal Joint L+R Packed Dual-Tree GF(2^32) Merge:
                // Left occupies [0..L), Right occupies [dual_r_off..dual_span) inside w_stride=64 B
                // (+0 B extra workspace!), halving all FFTs/IFFTs/zero-pads and unlocking
                // intra-slab parallel merge when eff_threads > 1 while preserving slabs==1, tasks==1!
                uint8_t* const w_rows_r[4] = {
                    w_rows[0] + dual_r_off, w_rows[1] + dual_r_off,
                    w_rows[2] + dual_r_off, w_rows[3] + dual_r_off,
                };
                auto load_dual_range = [&](size_t i_begin, size_t i_end) noexcept {
                    for (size_t idx = i_begin; idx < i_end; ++idx) {
                        const uint32_t i = static_cast<uint32_t>(idx);
                        load_u_row(i, i, 0u, L, w_scale_L[i]);
                        const uint32_t r_u = deg_l + i;
                        if (r_u < num_sys) {
                            load_scale_src_tile<Traits>(ctx, w_rows_r, i, lay.w_stride,
                                                        ctx.S0[r_u], 0u, 0u, L, w_scale_R[i]);
                        } else {
                            load_scale_rep_tile<Traits>(ctx, w_rows_r, i, lay.w_stride,
                                                        r_u - num_sys, 0u, 0u, L, w_scale_R[i]);
                        }
                    }
                };
                if (want_par && deg_l >= 256u) {
                    const size_t chunks =
                        std::min<size_t>(static_cast<size_t>(eff_threads), static_cast<size_t>(deg_l));
                    ctx.parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                        if (cb >= ce) return;
                        const size_t q = static_cast<size_t>(deg_l) / chunks;
                        const size_t r = static_cast<size_t>(deg_l) % chunks;
                        const size_t ib = cb * q + std::min(cb, r);
                        const size_t ie = ce * q + std::min(ce, r);
                        load_dual_range(ib, ie);
                    });
                } else {
                    load_dual_range(0u, deg_l);
                }

                // Wave C-4 (a63-2 §3.5): Midpoint Root-Spectrum Preservation (-53% root FFT, +0 B RAM):
                // When next_pow2(deg_l) == H = T/2 (always true for even K >= 32 in dual-packed),
                // merge directly into N(V_H) in buf_T[0..H-1] (skipping root IFFT_0!), then copy
                // to buf_T[H..2H-1] and run IFFT_0(H) + FFT_{omega_H}(H) ONLY if any L0 >= H!
                const uint32_t H = T >> 1u;
                const uint32_t log_h = log_t - 1u;
                const bool use_root_spec =
                    (next_pow2(deg_l) == H) && (next_pow2(deg_r) == H);
                const bool need_upper_half = (e0 > 0u && ctx.L0[e0 - 1u] >= H);

                if (use_root_spec) {
                    {
                        Workspace::Scope ms(merge_ws);
                        if (!poly::merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
                                left_tree, right_tree,
                                make_const_plane_rows4(w_ptrs[0], w_ptrs[1], w_ptrs[2], w_ptrs[3]),
                                make_slab4(buf_T[0], buf_T[1], buf_T[2], buf_T[3], lay.w_stride),
                                L, dual_r_off, merge_ws, ctx.kt, T, capped_par_for, eff_threads)) {
                            return false;
                        }
                    }

                    if (need_upper_half) {
                        const size_t h_off = static_cast<size_t>(H) * lay.w_stride;
                        const uint32_t shift_H = omega32(H);
                        uint8_t* const up_T[4] = {
                            buf_T[0] + h_off, buf_T[1] + h_off,
                            buf_T[2] + h_off, buf_T[3] + h_off,
                        };
                        auto copy_dual_half = [&](uint32_t q_begin, uint32_t q_end,
                                                  size_t fb0, size_t fb1) noexcept {
                            const size_t n = fb1 - fb0;
                            if (fb0 == 0u && n == lay.w_stride) {
                                for (uint32_t q = q_begin; q < q_end; ++q) {
                                    std::memcpy(up_T[q], buf_T[q], h_off);
                                }
                            } else {
                                for (uint32_t q = q_begin; q < q_end; ++q) {
                                    for (uint32_t r = 0u; r < H; ++r) {
                                        const size_t roff =
                                            static_cast<size_t>(r) * lay.w_stride + fb0;
                                        std::memcpy(up_T[q] + roff, buf_T[q] + roff, n);
                                    }
                                }
                            }
                        };

                        if (log_t <= 16u) {
                            const uint16_t shift_H16 = static_cast<uint16_t>(shift_H);
                            if (want_par && T >= 1024u) {
                                if (L == size_t{32u} && eff_threads >= 4u) {
                                    ctx.parallel_for.run(
                                        size_t{4u}, [&](size_t cb, size_t ce) noexcept {
                                            for (size_t t = cb; t < ce; ++t) {
                                                const uint32_t p0_q =
                                                    static_cast<uint32_t>((t >> 1u) * 2u);
                                                const size_t fb0 =
                                                    (t & 1u) ? dual_r_off : size_t{0u};
                                                const size_t fb1 = fb0 + L;
                                                copy_dual_half(p0_q, p0_q + 2u, fb0, fb1);
                                                auto sl = make_slab2(up_T[p0_q], up_T[p0_q + 1u],
                                                                     lay.w_stride);
                                                ctx.kt->ifft_gf16(sl, log_h, uint16_t{0u}, fb0,
                                                                  fb1);
                                                ctx.kt->fft_gf16(sl, log_h, shift_H16, fb0, fb1);
                                            }
                                        });
                                } else {
                                    ctx.parallel_for.run(
                                        size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                                            for (size_t t = cb; t < ce; ++t) {
                                                const uint32_t p0_q =
                                                    static_cast<uint32_t>(t * 2u);
                                                copy_dual_half(p0_q, p0_q + 2u, 0u, dual_span);
                                                auto sl = make_slab2(up_T[p0_q], up_T[p0_q + 1u],
                                                                     lay.w_stride);
                                                ctx.kt->ifft_gf16(sl, log_h, uint16_t{0u}, 0u,
                                                                  dual_span);
                                                ctx.kt->fft_gf16(sl, log_h, shift_H16, 0u,
                                                                 dual_span);
                                            }
                                        });
                                }
                            } else {
                                copy_dual_half(0u, 4u, 0u, dual_span);
                                Traits::ifft(*ctx.kt, up_T, lay.w_stride, 0u, log_h, Elem{0u}, 0u,
                                             dual_span);
                                Traits::fft(*ctx.kt, up_T, lay.w_stride, 0u, log_h, shift_H, 0u,
                                            dual_span);
                            }
                        } else {
                            if (want_par) {
                                ctx.parallel_for.run(
                                    size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                                        for (size_t t = cb; t < ce; ++t) {
                                            const size_t fb0 = (t == 0u) ? size_t{0u} : dual_r_off;
                                            const size_t fb1 = fb0 + L;
                                            copy_dual_half(0u, 4u, fb0, fb1);
                                            if (t == 0u && L < dual_r_off) {
                                                // Preserve P0-3 zero-gap [L, dual_r_off) in upper
                                                // half (TSan-disjoint from t==1's [dual_r_off..)).
                                                const size_t gap = dual_r_off - L;
                                                for (uint32_t q = 0u; q < 4u; ++q) {
                                                    for (uint32_t r = 0u; r < H; ++r) {
                                                        std::memset(
                                                            up_T[q] +
                                                                static_cast<size_t>(r) *
                                                                    lay.w_stride +
                                                                L,
                                                            0, gap);
                                                    }
                                                }
                                            }
                                            Traits::ifft(*ctx.kt, up_T, lay.w_stride, 0u, log_h,
                                                         Elem{0u}, fb0, fb1);
                                            Traits::fft(*ctx.kt, up_T, lay.w_stride, 0u, log_h,
                                                        shift_H, fb0, fb1);
                                        }
                                    });
                            } else {
                                copy_dual_half(0u, 4u, 0u, dual_span);
                                Traits::ifft(*ctx.kt, up_T, lay.w_stride, 0u, log_h, Elem{0u}, 0u,
                                             dual_span);
                                Traits::fft(*ctx.kt, up_T, lay.w_stride, 0u, log_h, shift_H, 0u,
                                            dual_span);
                            }
                        }
                    }
                } else {
                    {
                        Workspace::Scope ms(merge_ws);
                        if (!poly::merge_sparse_dual_payload_slab_par_gf32(
                                left_tree, right_tree,
                                make_const_plane_rows4(w_ptrs[0], w_ptrs[1], w_ptrs[2], w_ptrs[3]),
                                make_slab4(buf_T[0], buf_T[1], buf_T[2], buf_T[3], lay.w_stride),
                                L, dual_r_off, merge_ws, ctx.kt, T, capped_par_for, eff_threads)) {
                            return false;
                        }
                    }

                    if (deg_l < T) {
                        const size_t zoff = static_cast<size_t>(deg_l) * lay.w_stride;
                        const size_t zbytes = static_cast<size_t>(T - deg_l) * lay.w_stride;
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            std::memset(buf_T[q] + zoff, 0, zbytes);
                        }
                    }

                    if (log_t <= 16u) {
                        if (want_par && T >= 1024u) {
                            if (L == size_t{32u} && eff_threads >= 4u) {
                                ctx.parallel_for.run(
                                    size_t{4u}, [&](size_t cb, size_t ce) noexcept {
                                        for (size_t t = cb; t < ce; ++t) {
                                            const uint32_t p0_q =
                                                static_cast<uint32_t>((t >> 1u) * 2u);
                                            const size_t fb0 = (t & 1u) ? dual_r_off : size_t{0u};
                                            const size_t fb1 = fb0 + L;
                                            ctx.kt->fft_gf16(
                                                make_slab2(buf_T[p0_q], buf_T[p0_q + 1u],
                                                           lay.w_stride),
                                                log_t, uint16_t{0u}, fb0, fb1);
                                        }
                                    });
                            } else {
                                ctx.parallel_for.run(
                                    size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                                        for (size_t t = cb; t < ce; ++t) {
                                            const uint32_t p0_q = static_cast<uint32_t>(t * 2u);
                                            ctx.kt->fft_gf16(
                                                make_slab2(buf_T[p0_q], buf_T[p0_q + 1u],
                                                           lay.w_stride),
                                                log_t, uint16_t{0u}, 0u, dual_span);
                                        }
                                    });
                            }
                        } else {
                            Traits::fft(*ctx.kt, buf_T, lay.w_stride, 0u, log_t, Elem{0u}, 0u,
                                        dual_span);
                        }
                    } else {
                        if (want_par) {
                            ctx.parallel_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                                for (size_t t = cb; t < ce; ++t) {
                                    const size_t fb0 = (t == 0u) ? size_t{0u} : dual_r_off;
                                    const size_t fb1 = fb0 + L;
                                    ctx.kt->fft_gf32(
                                        make_slab4(buf_T[0], buf_T[1], buf_T[2], buf_T[3],
                                                   lay.w_stride),
                                        log_t, Elem{0u}, fb0, fb1);
                                }
                            });
                        } else {
                            Traits::fft(*ctx.kt, buf_T, lay.w_stride, 0u, log_t, Elem{0u}, 0u,
                                        dual_span);
                        }
                    }
                }

                const uint8_t* const buf_T_r[4] = {
                    buf_T[0] + dual_r_off, buf_T[1] + dual_r_off,
                    buf_T[2] + dual_r_off, buf_T[3] + dual_r_off,
                };
                auto store_dual_range = [&](size_t a_begin, size_t a_end) noexcept {
                    for (size_t idx = a_begin; idx < a_end; ++idx) {
                        const uint32_t a = static_cast<uint32_t>(idx);
                        const uint32_t l = ctx.L0[a];
                        store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], buf_T, l,
                                                     lay.w_stride, 0u, 0u, L, c_L[a]);
                        xor_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], buf_T_r, l,
                                                   lay.w_stride, 0u, 0u, L, c_R[a]);
                    }
                };
                if (want_par && e0 >= 512u) {
                    const size_t chunks =
                        std::min<size_t>(static_cast<size_t>(eff_threads), static_cast<size_t>(e0));
                    ctx.parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                        if (cb >= ce) return;
                        const size_t q = static_cast<size_t>(e0) / chunks;
                        const size_t r = static_cast<size_t>(e0) % chunks;
                        const size_t ab = cb * q + std::min(cb, r);
                        const size_t ae = ce * q + std::min(ce, r);
                        store_dual_range(ab, ae);
                    });
                } else {
                    store_dual_range(0u, e0);
                }
                return true;
            }
        }

        const uint32_t H = T >> 1u;
        const uint32_t log_h = log_t - 1u;
        const Elem shift_H = Traits::omega(H);
        const bool use_root_spec_l = (next_pow2(deg_l) == H);
        const bool use_root_spec_r = (next_pow2(deg_r) == H);
        const bool need_upper_half = (e0 > 0u && ctx.L0[e0 - 1u] >= H);
        const size_t h_off = static_cast<size_t>(H) * lay.w_stride;
        uint8_t* up_T[4] = {nullptr, nullptr, nullptr, nullptr};
        for (size_t q = 0u; q < kPlanes; ++q) {
            up_T[p0 + q] = buf_T[p0 + q] + h_off;
        }

        auto merge_and_eval_half = [&](const poly::SparsePayloadTree<Elem>& tree,
                                       uint32_t deg,
                                       bool use_spec,
                                       size_t w) noexcept -> bool {
            if (use_spec) {
                {
                    Workspace::Scope ms(merge_ws);
                    if (!Traits::merge_sparse_slab_root_spectrum(*ctx.kt, tree, w_ptrs, buf_T,
                                                                 lay.w_stride, g, 0u, w, merge_ws,
                                                                 T)) {
                        return false;
                    }
                }
                if (need_upper_half) {
                    if (w == lay.w_stride) {
                        for (size_t q = 0u; q < kPlanes; ++q) {
                            std::memcpy(up_T[p0 + q], buf_T[p0 + q], h_off);
                        }
                    } else {
                        for (size_t q = 0u; q < kPlanes; ++q) {
                            for (uint32_t r = 0u; r < H; ++r) {
                                const size_t roff = static_cast<size_t>(r) * lay.w_stride;
                                std::memcpy(up_T[p0 + q] + roff, buf_T[p0 + q] + roff, w);
                            }
                        }
                    }
                    Traits::ifft(*ctx.kt, up_T, lay.w_stride, g, log_h, Elem{0u}, 0u, w);
                    Traits::fft(*ctx.kt, up_T, lay.w_stride, g, log_h, shift_H, 0u, w);
                }
                return true;
            }
            {
                Workspace::Scope ms(merge_ws);
                if (!Traits::merge_sparse_slab(*ctx.kt, tree, w_ptrs, buf_T, lay.w_stride, g,
                                               0u, w, merge_ws, T)) {
                    return false;
                }
            }
            for (uint32_t r = deg; r < T; ++r) {
                Traits::zero_row(buf_T, r, lay.w_stride, g, 0u, w);
            }
            Traits::fft(*ctx.kt, buf_T, lay.w_stride, g, log_t, Elem{0u}, 0u, w);
            return true;
        };

        for (size_t sb = b0; sb < b1; sb += tile_cap) {
            const size_t w = std::min<size_t>(tile_cap, b1 - sb);

            // PASS L: Merge left_tree (root-spectrum bypass when next_pow2(deg_l) == H)
            //         -> store c_L[a] * N_L(omega_l).
            for (uint32_t i = 0u; i < deg_l; ++i) {
                load_u_row(i, i, sb, w, w_scale_L[i]);
            }
            if (!merge_and_eval_half(left_tree, deg_l, use_root_spec_l, w)) {
                return false;
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                const uint32_t l = ctx.L0[a];
                store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], buf_T, l, lay.w_stride, g,
                                             sb, w, c_L[a]);
            }

            // PASS R (reusing exact same buf_T!): Merge right_tree (root-spectrum bypass when
            //         next_pow2(deg_r) == H) -> XOR c_R[a] * N_R(omega_l) into out_src_ptrs[L_0].
            for (uint32_t j = 0u; j < deg_r; ++j) {
                load_u_row(deg_l + j, j, sb, w, w_scale_R[j]);
            }
            if (!merge_and_eval_half(right_tree, deg_r, use_root_spec_r, w)) {
                return false;
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                const uint32_t l = ctx.L0[a];
                xor_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], buf_T, l, lay.w_stride, g,
                                           sb, w, c_R[a]);
            }
        }
        return true;
    };

    bool ok = true;
    if (!par_groups || lay.active_tasks <= 1u) {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            if (!run_bypass_worker(0u, g, 0u, L)) {
                ok = false;
                break;
            }
        }
    } else {
        ctx.parallel_for.run(lay.workers, [&](size_t cb, size_t ce) noexcept {
            if (cb >= ce) return;
            const size_t q = lay.active_tasks / lay.workers;
            const size_t r = lay.active_tasks % lay.workers;
            const size_t tb = cb * q + std::min(cb, r);
            const size_t te = ce * q + std::min(ce, r);
            for (size_t task = tb; task < te; ++task) {
                const uint32_t g = static_cast<uint32_t>(task / num_slabs);
                const size_t s = task % num_slabs;
                size_t b0 = 0u;
                size_t b1 = 0u;
                compute_slab_bounds(L, num_slabs, s, b0, b1);
                if (b0 < b1) {
                    if (!run_bypass_worker(cb, g, b0, b1)) {
                        worker_ok[cb] = 0u;
                        break;
                    }
                }
            }
        });
        for (size_t w = 0u; w < lay.workers; ++w) {
            if (worker_ok[w] == 0u) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        return false;
    }
    detail::fountain_diag_inc(detail::kDiagMidpointBypass);
    if (ran_par_scalar) {
        detail::fountain_diag_inc(detail::kDiagMidpointParScalar);
    }
    {
        const bool par_dispatched = par_groups && (lay.active_tasks > 1u);
        const size_t actual_slabs = par_dispatched ? num_slabs : size_t{1u};
        const size_t actual_tasks = par_dispatched ? lay.active_tasks : size_t{1u};
        size_t f0 = 0u, f1 = 0u, l0 = 0u, l1 = 0u;
        compute_slab_bounds(L, actual_slabs, 0u, f0, f1);
        compute_slab_bounds(L, actual_slabs, actual_slabs - 1u, l0, l1);
        detail::fountain_diag_set(detail::kDiagLastSparseSlabs, static_cast<uint64_t>(actual_slabs));
        detail::fountain_diag_set(detail::kDiagLastSparseFirstW, static_cast<uint64_t>(f1 - f0));
        detail::fountain_diag_set(detail::kDiagLastSparseLastW, static_cast<uint64_t>(l1 - l0));
        detail::fountain_diag_set(detail::kDiagLastSparseTasks, static_cast<uint64_t>(actual_tasks));
        detail::fountain_diag_set(detail::kDiagLastBypassTileCap, static_cast<uint64_t>(tile_cap));
        detail::fountain_diag_set(detail::kDiagLastBypassEffThreads,
                                  static_cast<uint64_t>(eff_threads));
        detail::fountain_diag_set(detail::kDiagLastBypassDualPacked,
                                  use_dual_packed ? uint64_t{1u} : uint64_t{0u});
    }
    return true;
}

// ============================================================================
// Regime B (Dense Coset Swap-Ratio) + Regime C (Sparse Subproduct Tree) + Hybrid B+C
// ============================================================================

// ============================================================================
// CCD-Local Collaborative 2D-Blocked Tier-32 Dense Path (Wave C-4, a63-2 P1-3)
//   Splits T = M_top * 256 (log_t in [15, 18], i.e. T in {32K, 65K, 131K, 262K})
//   into L2-hot 256-row bottom-8 subblocks and L2-hot top-m_top chunks across
//   CCD-local teams (~32 MiB/CCD instead of 32-128 MiB/worker = 8x smaller L3
//   footprint!). Uses exact Cantor splits s_8(v_{8+k}) = v_k (k < 8) and
//   s_{16}(v_{16+k}) = v_k (k < 16) under 0x11D (splitting top stages 8..log_t-1
//   into 8-stage inner blocks + outer (m_top - 8)-stage butterflies at s_{16}(sh)
//   for log_t in {17, 18}) and Leibniz derivation deriv_T = (I \otimes deriv_256) ^ (deriv_top \otimes I).
//   Opportunistic (+0 B required_workspace_bytes; falls back cleanly on tight scratch).
// ============================================================================
[[nodiscard]] bool try_tier32_collab_2d_dense(const DecodeContext& ctx,
                                              uint32_t eff_threads,
                                              const uint32_t* sys_scale,
                                              const uint32_t* dense_rep_scale,
                                              const uint32_t* post_scale) noexcept {
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t S = ctx.st->packet_bytes;
    const size_t L = ctx.st->plane_bytes;
    const size_t row_stride = ctx.st->row_stride;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;
    const uint32_t D = ctx.num_dense_blocks;
    if (log_t < 15u || log_t > 18u || eff_threads < 2u || !ctx.parallel_for.enabled() ||
        D == 0u || L == 0u) {
        return false;
    }

    constexpr size_t w_step = kCacheLineBytes;           // 64 B
    constexpr size_t dual_stride = size_t{2u} * w_step;  // 128 B
    constexpr uint32_t M_bot = 256u;
    const uint32_t m_top = log_t - 8u;
    const uint32_t M_top = uint32_t{1u} << m_top;
    const uint32_t mask_t = T - 1u;

    constexpr size_t blk_data = static_cast<size_t>(M_bot) * dual_stride;  // 32 KiB
    // +64 B anti-aliasing breaks 32 KiB L1d set conflicts across top-m_top rows (+32 KiB / 16 MiB).
    constexpr size_t blk_stride = blk_data + kCacheLineBytes;
    const size_t one_dual_plane = static_cast<size_t>(M_top) * blk_stride;
    const bool need_y = (num_sys > 0u) || (D >= 2u);
    const size_t team_slab_bytes = (need_y ? size_t{4u} : size_t{2u}) * one_dual_plane;

    // Adaptive chunk rows keep per-worker deriv_top scratch strictly <= 128 KiB (L2-hot).
    const uint32_t ch_log = (M_top <= 128u) ? 3u
                            : ((M_top <= 256u) ? 2u
                               : ((M_top <= 512u) ? 1u : 0u));
    const size_t ch_rows = size_t{1u} << ch_log;
    const size_t n_chunks = static_cast<size_t>(M_bot) >> ch_log;
    const size_t ch_len = ch_rows * dual_stride;
    const size_t tmp_per_worker =
        (num_sys > 0u) ? (static_cast<size_t>(M_top) * ch_len) : size_t{0u};

    const size_t total_slices = (L + w_step - 1u) / w_step;
    const uint32_t team_shift = log_t - 13u;  // log_t in [15, 18] => team_shift in [2, 5], >= 4 cores
    const uint32_t cores_per_team = uint32_t{1u} << team_shift;
    size_t num_teams = std::max<size_t>(
        size_t{1u},
        std::min<size_t>(total_slices,
                         static_cast<size_t>((eff_threads + cores_per_team - 1u) >> team_shift)));

    const size_t d_shifts_bytes = static_cast<size_t>(D) * sizeof(uint32_t);
    const size_t d_masks_bytes = static_cast<size_t>(D) * static_cast<size_t>(T);
    const size_t idx_per_arr = static_cast<size_t>(M_top + 1u) * sizeof(uint32_t);
    const size_t d_blk_idx_bytes = static_cast<size_t>(D) * idx_per_arr;
    const size_t tmp_pool_bytes = static_cast<size_t>(eff_threads) * tmp_per_worker;

    size_t fixed_meta = 0u;
    const bool meta_ok =
        aligned_add_checked(fixed_meta, d_shifts_bytes) &&
        aligned_add_checked(fixed_meta, d_masks_bytes) &&
        aligned_add_checked(fixed_meta, idx_per_arr) &&      // s0_blk_start
        aligned_add_checked(fixed_meta, idx_per_arr) &&      // l0_blk_start
        aligned_add_checked(fixed_meta, d_blk_idx_bytes) &&  // rep_blk_start
        aligned_add_checked(fixed_meta, tmp_pool_bytes) &&
        aligned_add_checked(fixed_meta, size_t{4096u});
    if (!meta_ok) {
        return false;
    }

    const size_t avail = aligned_remaining_bytes(*ctx.scratch);
    if (avail <= fixed_meta) {
        return false;
    }
    const size_t slab_avail = avail - fixed_meta;
    while (num_teams > 1u && num_teams * team_slab_bytes > slab_avail) {
        num_teams /= 2u;
    }
    if (num_teams * team_slab_bytes > slab_avail) {
        return false;
    }

    Workspace::Scope collab_scope(*ctx.scratch);
    uint32_t* const dense_shifts = ctx.scratch->alloc<uint32_t>(D);
    uint8_t* const dense_masks = ctx.scratch->alloc_zeroed<uint8_t>(d_masks_bytes);
    uint32_t* const s0_blk_start = ctx.scratch->alloc<uint32_t>(M_top + 1u);
    uint32_t* const l0_blk_start = ctx.scratch->alloc<uint32_t>(M_top + 1u);
    uint32_t* const rep_blk_start =
        ctx.scratch->alloc<uint32_t>(static_cast<size_t>(D) * static_cast<size_t>(M_top + 1u));
    uint8_t* const tmp_pool =
        (tmp_pool_bytes > 0u) ? ctx.scratch->alloc<uint8_t>(tmp_pool_bytes) : nullptr;
    uint8_t* const team_pool = ctx.scratch->alloc<uint8_t>(num_teams * team_slab_bytes);
    if (!dense_shifts || !dense_masks || !s0_blk_start || !l0_blk_start || !rep_blk_start ||
        (tmp_pool_bytes > 0u && !tmp_pool) || !team_pool) {
        return false;
    }

    // Precompute O(1) subblock [start, end) ranges for S0, L0, and each dense repair block.
    {
        uint32_t cur = 0u;
        for (uint32_t b = 0u; b < M_top; ++b) {
            s0_blk_start[b] = cur;
            const uint32_t end = (b + 1u) << 8u;
            while (cur < num_sys && ctx.S0[cur] < end) {
                ++cur;
            }
        }
        s0_blk_start[M_top] = cur;
    }
    {
        uint32_t cur = 0u;
        for (uint32_t b = 0u; b < M_top; ++b) {
            l0_blk_start[b] = cur;
            const uint32_t end = (b + 1u) << 8u;
            while (cur < e0 && ctx.L0[cur] < end) {
                ++cur;
            }
        }
        l0_blk_start[M_top] = cur;
    }
    for (uint32_t d = 0u; d < D; ++d) {
        const BlockRange db = ctx.dense_blocks[d];
        dense_shifts[d] = omega32(db.blk << log_t);
        uint8_t* const mptr = dense_masks + static_cast<size_t>(d) * T;
        uint32_t* const rb = rep_blk_start + static_cast<size_t>(d) * (M_top + 1u);
        uint32_t cur = db.start_idx;
        const uint32_t db_end = db.start_idx + db.count;
        for (uint32_t i = db.start_idx; i < db_end; ++i) {
            mptr[ctx.sel_coords[i] & mask_t] = 1u;
        }
        for (uint32_t b = 0u; b < M_top; ++b) {
            rb[b] = cur;
            const uint32_t end = (b + 1u) << 8u;
            while (cur < db_end && (ctx.sel_coords[cur] & mask_t) < end) {
                ++cur;
            }
        }
        rb[M_top] = cur;
    }

    auto dispatch_collab = [&](size_t total_items, auto&& body) noexcept {
        const size_t chunks =
            std::min<size_t>(total_items, static_cast<size_t>(eff_threads));
        ctx.parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
            if (cb >= ce) return;
            const size_t q = total_items / chunks;
            const size_t r = total_items % chunks;
            const size_t tb = cb * q + std::min(cb, r);
            const size_t te = ce * q + std::min(ce, r);
            body(cb, tb, te);
        });
    };

    auto load_and_ifft_block0_subblock = [&](uint8_t* t_lo, uint8_t* t_hi, uint32_t b,
                                             size_t sb, size_t w) noexcept {
        const size_t two_w = size_t{2u} * w;
        const size_t off = static_cast<size_t>(b) * blk_stride;
        uint8_t* const blo = t_lo + off;
        uint8_t* const bhi = t_hi + off;
        const uint32_t s_start = s0_blk_start[b];
        const uint32_t s_end = s0_blk_start[b + 1u];
        const uint32_t cnt = s_end - s_start;
        if (cnt == 0u) {
            std::memset(blo, 0, blk_data);
            std::memset(bhi, 0, blk_data);
            return;
        }
        const bool tail_pad = (two_w < dual_stride);
        if (tail_pad) {
            std::memset(blo, 0, blk_data);
            std::memset(bhi, 0, blk_data);
        }
        const uint32_t base = b << 8u;
        if (ctx.direct_wire) {
            for (uint32_t i = s_start; i < s_end; ++i) {
                const uint32_t m = ctx.S0[i];
                const size_t roff = static_cast<size_t>(m - base) * dual_stride;
                uint8_t* const d4[4] = {blo + roff, bhi + roff, blo + roff + w, bhi + roff + w};
                load_scale_wire_gf32(*ctx.kt, d4, ctx.src_wire_ptrs[m], S, L, sb, w, sys_scale[i]);
            }
        } else {
            for (uint32_t i = s_start; i < s_end; ++i) {
                const uint32_t m = ctx.S0[i];
                const size_t roff = static_cast<size_t>(m - base) * dual_stride;
                const size_t soff = static_cast<size_t>(ctx.st->src_slot[m]) * row_stride + sb;
                uint8_t* const d4[4] = {blo + roff, bhi + roff, blo + roff + w, bhi + roff + w};
                const uint8_t* const s4[4] = {
                    ctx.st->pool_plane[0] + soff, ctx.st->pool_plane[1] + soff,
                    ctx.st->pool_plane[2] + soff, ctx.st->pool_plane[3] + soff,
                };
                ctx.kt->scale_gf32(d4, s4, sys_scale[i], w);
            }
        }
        const uint32_t sub_sh = omega32(base);
        const bool sub_gf16 = ((sub_sh >> 16u) == 0u);
        if (cnt < 64u) {
            const uint32_t local_vc = (ctx.S0[s_end - 1u] & 255u) + 1u;
            if (sub_gf16) {
                ctx.kt->ifft_pruned_gf16(make_slab2(blo, bhi, dual_stride), 8u,
                                         static_cast<uint16_t>(sub_sh), local_vc,
                                         ctx.st->src_present + base, 0u, two_w);
            } else {
                ctx.kt->ifft_pruned_gf32(
                    make_slab4(blo, bhi, blo + w, bhi + w, dual_stride), 8u, sub_sh, local_vc,
                    ctx.st->src_present + base, 0u, w);
            }
        } else {
            if (!tail_pad && cnt < M_bot) {
                uint32_t si = s_start;
                for (uint32_t r = 0u; r < M_bot; ++r) {
                    if (si < s_end && (ctx.S0[si] & 255u) == r) {
                        ++si;
                    } else {
                        const size_t roff = static_cast<size_t>(r) * dual_stride;
                        std::memset(blo + roff, 0, dual_stride);
                        std::memset(bhi + roff, 0, dual_stride);
                    }
                }
            }
            if (sub_gf16) {
                ctx.kt->ifft_gf16(make_slab2(blo, bhi, dual_stride), 8u,
                                  static_cast<uint16_t>(sub_sh), 0u, two_w);
            } else {
                ctx.kt->ifft_gf32(make_slab4(blo, bhi, blo + w, bhi + w, dual_stride), 8u, sub_sh,
                                  0u, w);
            }
        }
    };

    auto load_and_ifft_dense_subblock = [&](uint32_t d, uint8_t* t_lo, uint8_t* t_hi, uint32_t b,
                                            size_t sb, size_t w) noexcept {
        const size_t two_w = size_t{2u} * w;
        const size_t off = static_cast<size_t>(b) * blk_stride;
        uint8_t* const blo = t_lo + off;
        uint8_t* const bhi = t_hi + off;
        const uint32_t* const rb = rep_blk_start + static_cast<size_t>(d) * (M_top + 1u);
        const uint32_t r_start = rb[b];
        const uint32_t r_end = rb[b + 1u];
        const uint32_t cnt = r_end - r_start;
        if (cnt == 0u) {
            std::memset(blo, 0, blk_data);
            std::memset(bhi, 0, blk_data);
            return;
        }
        const bool tail_pad = (two_w < dual_stride);
        if (tail_pad) {
            std::memset(blo, 0, blk_data);
            std::memset(bhi, 0, blk_data);
        }
        if (ctx.direct_wire) {
            for (uint32_t i = r_start; i < r_end; ++i) {
                const uint32_t slot = ctx.sel_slots[i];
                const size_t roff = static_cast<size_t>(ctx.sel_coords[i] & 255u) * dual_stride;
                uint8_t* const d4[4] = {blo + roff, bhi + roff, blo + roff + w, bhi + roff + w};
                load_scale_wire_gf32(*ctx.kt, d4, ctx.rep_wire_ptrs[slot],
                                     ctx.rep_wire_lens[slot], L, sb, w, dense_rep_scale[i]);
            }
        } else {
            for (uint32_t i = r_start; i < r_end; ++i) {
                const size_t roff = static_cast<size_t>(ctx.sel_coords[i] & 255u) * dual_stride;
                const size_t soff = static_cast<size_t>(ctx.sel_slots[i]) * row_stride + sb;
                uint8_t* const d4[4] = {blo + roff, bhi + roff, blo + roff + w, bhi + roff + w};
                const uint8_t* const s4[4] = {
                    ctx.st->pool_plane[0] + soff, ctx.st->pool_plane[1] + soff,
                    ctx.st->pool_plane[2] + soff, ctx.st->pool_plane[3] + soff,
                };
                ctx.kt->scale_gf32(d4, s4, dense_rep_scale[i], w);
            }
        }
        const uint32_t base = b << 8u;
        const uint32_t sub_sh = dense_shifts[d] ^ omega32(base);
        const bool sub_gf16 = ((sub_sh >> 16u) == 0u);
        const uint8_t* const mptr = dense_masks + static_cast<size_t>(d) * T + base;
        if (cnt < 64u) {
            const uint32_t local_vc = (ctx.sel_coords[r_end - 1u] & 255u) + 1u;
            if (sub_gf16) {
                ctx.kt->ifft_pruned_gf16(make_slab2(blo, bhi, dual_stride), 8u,
                                         static_cast<uint16_t>(sub_sh), local_vc, mptr, 0u, two_w);
            } else {
                ctx.kt->ifft_pruned_gf32(make_slab4(blo, bhi, blo + w, bhi + w, dual_stride), 8u,
                                         sub_sh, local_vc, mptr, 0u, w);
            }
        } else {
            if (!tail_pad && cnt < M_bot) {
                uint32_t ri = r_start;
                for (uint32_t r = 0u; r < M_bot; ++r) {
                    if (ri < r_end && (ctx.sel_coords[ri] & 255u) == r) {
                        ++ri;
                    } else {
                        const size_t roff = static_cast<size_t>(r) * dual_stride;
                        std::memset(blo + roff, 0, dual_stride);
                        std::memset(bhi + roff, 0, dual_stride);
                    }
                }
            }
            if (sub_gf16) {
                ctx.kt->ifft_gf16(make_slab2(blo, bhi, dual_stride), 8u,
                                  static_cast<uint16_t>(sub_sh), 0u, two_w);
            } else {
                ctx.kt->ifft_gf32(make_slab4(blo, bhi, blo + w, bhi + w, dual_stride), 8u, sub_sh,
                                  0u, w);
            }
        }
    };

    // Exact top m_top stages (stages 8..log_t-1) on chunk c. For m_top <= 8, s_8(omega32(b<<8)) ==
    // omega8(b) directly. For m_top in {9, 10} (log_t in {17, 18}), s_8(v_16) = u + 1 under 0x11D/0x20,
    // so we split cleanly into exact 8-stage subblocks (shift = s_8(orig_shift ^ omega32(h<<16))) plus
    // exact (m_top-8)-stage outer butterflies (shift = s_16(orig_shift), where s_16(v_{16+j}) == v_j).
    auto run_top_lch_chunk = [&](uint8_t* t_lo, uint8_t* t_hi, uint32_t orig_shift, size_t c,
                                 size_t w, bool inverse) noexcept {
        const size_t j0 = c * ch_rows;
        const size_t bo = j0 * dual_stride;
        const size_t be = bo + ch_len;
        auto run_stage_block = [&](uint8_t* b_lo, uint8_t* b_hi, size_t stride, uint32_t dim,
                                   uint32_t sh) noexcept {
            if (dim <= 8u && (sh >> 8u) == 0u) {
                if (inverse) {
                    ctx.kt->ifft_gf8(b_lo, stride, dim, static_cast<uint8_t>(sh), bo, be);
                    ctx.kt->ifft_gf8(b_hi, stride, dim, static_cast<uint8_t>(sh), bo, be);
                } else {
                    ctx.kt->fft_gf8(b_lo, stride, dim, static_cast<uint8_t>(sh), bo, be);
                    ctx.kt->fft_gf8(b_hi, stride, dim, static_cast<uint8_t>(sh), bo, be);
                }
            } else if ((sh >> 16u) == 0u) {
                if (inverse) {
                    ctx.kt->ifft_gf16(make_slab2(b_lo, b_hi, stride), dim,
                                      static_cast<uint16_t>(sh), bo, be);
                } else {
                    ctx.kt->fft_gf16(make_slab2(b_lo, b_hi, stride), dim,
                                     static_cast<uint16_t>(sh), bo, be);
                }
            } else {
                for (size_t r = 0u; r < ch_rows; ++r) {
                    const size_t ro = (j0 + r) * dual_stride;
                    if (inverse) {
                        ctx.kt->ifft_gf32(
                            make_slab4(b_lo + ro, b_hi + ro, b_lo + ro + w, b_hi + ro + w, stride),
                            dim, sh, 0u, w);
                    } else {
                        ctx.kt->fft_gf32(
                            make_slab4(b_lo + ro, b_hi + ro, b_lo + ro + w, b_hi + ro + w, stride),
                            dim, sh, 0u, w);
                    }
                }
            }
        };
        if (m_top <= 8u) {
            run_stage_block(t_lo, t_hi, blk_stride, m_top, eval_s_gf32(8u, orig_shift));
            return;
        }
        const uint32_t m_hi = m_top - 8u;
        const uint32_t H = uint32_t{1u} << m_hi;
        const uint32_t s16 = eval_s_gf32(16u, orig_shift);
        const size_t outer_stride = size_t{256u} * blk_stride;
        if (!inverse) {
            for (uint32_t r_in = 0u; r_in < 256u; ++r_in) {
                const size_t roff = static_cast<size_t>(r_in) * blk_stride;
                run_stage_block(t_lo + roff, t_hi + roff, outer_stride, m_hi, s16);
            }
            for (uint32_t h = 0u; h < H; ++h) {
                const size_t hoff = static_cast<size_t>(h) * outer_stride;
                const uint32_t sh_h = eval_s_gf32(8u, orig_shift ^ omega32(h << 16u));
                run_stage_block(t_lo + hoff, t_hi + hoff, blk_stride, 8u, sh_h);
            }
        } else {
            for (uint32_t h = 0u; h < H; ++h) {
                const size_t hoff = static_cast<size_t>(h) * outer_stride;
                const uint32_t sh_h = eval_s_gf32(8u, orig_shift ^ omega32(h << 16u));
                run_stage_block(t_lo + hoff, t_hi + hoff, blk_stride, 8u, sh_h);
            }
            for (uint32_t r_in = 0u; r_in < 256u; ++r_in) {
                const size_t roff = static_cast<size_t>(r_in) * blk_stride;
                run_stage_block(t_lo + roff, t_hi + roff, outer_stride, m_hi, s16);
            }
        }
    };

    auto run_top_dense_chunk = [&](uint32_t d, uint8_t* t_lo, uint8_t* t_hi, size_t c,
                                   size_t w) noexcept {
        run_top_lch_chunk(t_lo, t_hi, dense_shifts[d], c, w, true);
    };

    auto run_top_block0_deriv_xor_chunk = [&](uint8_t* g_lo, uint8_t* g_hi, uint8_t* y_lo,
                                              uint8_t* y_hi, uint8_t* wtmp, size_t c,
                                              size_t w) noexcept {
        const size_t bo = c * ch_len;
        run_top_lch_chunk(y_lo, y_hi, 0u, c, w, true);
        uint8_t* const gp[2] = {g_lo, g_hi};
        uint8_t* const yp[2] = {y_lo, y_hi};
        for (uint32_t pl = 0u; pl < 2u; ++pl) {
            for (uint32_t b = 0u; b < M_top; ++b) {
                std::memcpy(wtmp + static_cast<size_t>(b) * ch_len,
                            yp[pl] + static_cast<size_t>(b) * blk_stride + bo, ch_len);
            }
            ctx.kt->deriv_novel_plane(wtmp, ch_len, M_top, 0u, ch_len);
            for (uint32_t b = 0u; b < M_top; ++b) {
                ctx.kt->xor_buf(gp[pl] + static_cast<size_t>(b) * blk_stride + bo,
                                wtmp + static_cast<size_t>(b) * ch_len, ch_len);
            }
        }
    };

    for (size_t wave_start = 0u; wave_start < total_slices; wave_start += num_teams) {
        const size_t cur_G = std::min<size_t>(num_teams, total_slices - wave_start);
        auto get_team = [&](size_t t, uint8_t*& g_lo, uint8_t*& g_hi, uint8_t*& y_lo,
                            uint8_t*& y_hi, size_t& sb, size_t& w) noexcept {
            uint8_t* const base = team_pool + t * team_slab_bytes;
            g_lo = base;
            g_hi = base + one_dual_plane;
            y_lo = need_y ? (base + size_t{2u} * one_dual_plane) : nullptr;
            y_hi = need_y ? (base + size_t{3u} * one_dual_plane) : nullptr;
            sb = (wave_start + t) * w_step;
            w = std::min<size_t>(w_step, L - sb);
        };

        if (D == 1u && num_sys > 0u) {
            // Fast 5-phase fused path for the dominant single-dense-block + survivors workload:
            // Phase 1: Bottom-8 for both Dense 0 (g) and Block 0 (y) in L2-hot 64 KiB subblocks.
            dispatch_collab(cur_G * static_cast<size_t>(M_top),
                            [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                for (size_t idx = tb; idx < te; ++idx) {
                                    const size_t t = idx / M_top;
                                    const uint32_t b = static_cast<uint32_t>(idx % M_top);
                                    uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                    size_t sb, w;
                                    get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                    load_and_ifft_dense_subblock(0u, g_lo, g_hi, b, sb, w);
                                    load_and_ifft_block0_subblock(y_lo, y_hi, b, sb, w);
                                }
                            });
            // Phase 2: Top-m_top IFFT(g) + IFFT(y) + deriv_top(y) ^= g.
            dispatch_collab(cur_G * n_chunks,
                            [&](size_t wid, size_t tb, size_t te) noexcept {
                                uint8_t* const wtmp = tmp_pool + wid * tmp_per_worker;
                                for (size_t idx = tb; idx < te; ++idx) {
                                    const size_t t = idx / n_chunks;
                                    const size_t c = idx % n_chunks;
                                    uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                    size_t sb, w;
                                    get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                    run_top_dense_chunk(0u, g_lo, g_hi, c, w);
                                    run_top_block0_deriv_xor_chunk(g_lo, g_hi, y_lo, y_hi, wtmp, c,
                                                                   w);
                                }
                            });
            // Phase 3: deriv_bot(y[b]) ^= g[b] per 256-row subblock (L2-hot).
            dispatch_collab(cur_G * static_cast<size_t>(M_top),
                            [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                for (size_t idx = tb; idx < te; ++idx) {
                                    const size_t t = idx / M_top;
                                    const uint32_t b = static_cast<uint32_t>(idx % M_top);
                                    uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                    size_t sb, w;
                                    get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                    const size_t off = static_cast<size_t>(b) * blk_stride;
                                    const size_t two_w = size_t{2u} * w;
                                    ctx.kt->deriv_novel_plane(y_lo + off, dual_stride, M_bot, 0u,
                                                              two_w);
                                    ctx.kt->xor_buf(g_lo + off, y_lo + off, blk_data);
                                    ctx.kt->deriv_novel_plane(y_hi + off, dual_stride, M_bot, 0u,
                                                              two_w);
                                    ctx.kt->xor_buf(g_hi + off, y_hi + off, blk_data);
                                }
                            });
        } else {
            // General D >= 1 (including num_sys == 0 and multi-dense-block D >= 2).
            dispatch_collab(cur_G * static_cast<size_t>(M_top),
                            [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                for (size_t idx = tb; idx < te; ++idx) {
                                    const size_t t = idx / M_top;
                                    const uint32_t b = static_cast<uint32_t>(idx % M_top);
                                    uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                    size_t sb, w;
                                    get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                    load_and_ifft_dense_subblock(0u, g_lo, g_hi, b, sb, w);
                                }
                            });
            dispatch_collab(cur_G * n_chunks,
                            [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                for (size_t idx = tb; idx < te; ++idx) {
                                    const size_t t = idx / n_chunks;
                                    const size_t c = idx % n_chunks;
                                    uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                    size_t sb, w;
                                    get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                    run_top_dense_chunk(0u, g_lo, g_hi, c, w);
                                }
                            });
            for (uint32_t d = 1u; d < D; ++d) {
                dispatch_collab(cur_G * static_cast<size_t>(M_top),
                                [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                    for (size_t idx = tb; idx < te; ++idx) {
                                        const size_t t = idx / M_top;
                                        const uint32_t b = static_cast<uint32_t>(idx % M_top);
                                        uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                        size_t sb, w;
                                        get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                        load_and_ifft_dense_subblock(d, y_lo, y_hi, b, sb, w);
                                    }
                                });
                dispatch_collab(cur_G * n_chunks,
                                [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                    for (size_t idx = tb; idx < te; ++idx) {
                                        const size_t t = idx / n_chunks;
                                        const size_t c = idx % n_chunks;
                                        uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                        size_t sb, w;
                                        get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                        run_top_dense_chunk(d, y_lo, y_hi, c, w);
                                        const size_t bo = c * ch_len;
                                        for (uint32_t b = 0u; b < M_top; ++b) {
                                            const size_t off =
                                                static_cast<size_t>(b) * blk_stride + bo;
                                            ctx.kt->xor_buf(g_lo + off, y_lo + off, ch_len);
                                            ctx.kt->xor_buf(g_hi + off, y_hi + off, ch_len);
                                        }
                                    }
                                });
            }
            if (num_sys > 0u) {
                dispatch_collab(cur_G * static_cast<size_t>(M_top),
                                [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                    for (size_t idx = tb; idx < te; ++idx) {
                                        const size_t t = idx / M_top;
                                        const uint32_t b = static_cast<uint32_t>(idx % M_top);
                                        uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                        size_t sb, w;
                                        get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                        load_and_ifft_block0_subblock(y_lo, y_hi, b, sb, w);
                                    }
                                });
                dispatch_collab(cur_G * n_chunks,
                                [&](size_t wid, size_t tb, size_t te) noexcept {
                                    uint8_t* const wtmp = tmp_pool + wid * tmp_per_worker;
                                    for (size_t idx = tb; idx < te; ++idx) {
                                        const size_t t = idx / n_chunks;
                                        const size_t c = idx % n_chunks;
                                        uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                        size_t sb, w;
                                        get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                        run_top_block0_deriv_xor_chunk(g_lo, g_hi, y_lo, y_hi,
                                                                       wtmp, c, w);
                                    }
                                });
                dispatch_collab(cur_G * static_cast<size_t>(M_top),
                                [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                                    for (size_t idx = tb; idx < te; ++idx) {
                                        const size_t t = idx / M_top;
                                        const uint32_t b = static_cast<uint32_t>(idx % M_top);
                                        uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                        size_t sb, w;
                                        get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                        const size_t off = static_cast<size_t>(b) * blk_stride;
                                        const size_t two_w = size_t{2u} * w;
                                        ctx.kt->deriv_novel_plane(y_lo + off, dual_stride, M_bot,
                                                                  0u, two_w);
                                        ctx.kt->xor_buf(g_lo + off, y_lo + off, blk_data);
                                        ctx.kt->deriv_novel_plane(y_hi + off, dual_stride, M_bot,
                                                                  0u, two_w);
                                        ctx.kt->xor_buf(g_hi + off, y_hi + off, blk_data);
                                    }
                                });
            }
        }

        // Phase 4: Top-m_top forward FFT on g.
        dispatch_collab(cur_G * n_chunks,
                        [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                            for (size_t idx = tb; idx < te; ++idx) {
                                const size_t t = idx / n_chunks;
                                const size_t c = idx % n_chunks;
                                uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                size_t sb, w;
                                get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                run_top_lch_chunk(g_lo, g_hi, 0u, c, w, false);
                            }
                        });

        // Phase 5: Bottom-8 forward FFT + post-scale & store (skips empty L0 subblocks!).
        dispatch_collab(cur_G * static_cast<size_t>(M_top),
                        [&](size_t /*wid*/, size_t tb, size_t te) noexcept {
                            for (size_t idx = tb; idx < te; ++idx) {
                                const size_t t = idx / M_top;
                                const uint32_t b = static_cast<uint32_t>(idx % M_top);
                                const uint32_t l_start = l0_blk_start[b];
                                const uint32_t l_end = l0_blk_start[b + 1u];
                                if (l_start == l_end) {
                                    continue;
                                }
                                uint8_t *g_lo, *g_hi, *y_lo, *y_hi;
                                size_t sb, w;
                                get_team(t, g_lo, g_hi, y_lo, y_hi, sb, w);
                                const size_t off = static_cast<size_t>(b) * blk_stride;
                                uint8_t* const blo = g_lo + off;
                                uint8_t* const bhi = g_hi + off;
                                const uint32_t sub_sh = omega32(b << 8u);
                                if ((sub_sh >> 16u) == 0u) {
                                    ctx.kt->fft_gf16(make_slab2(blo, bhi, dual_stride), 8u,
                                                     static_cast<uint16_t>(sub_sh), 0u,
                                                     size_t{2u} * w);
                                } else {
                                    ctx.kt->fft_gf32(
                                        make_slab4(blo, bhi, blo + w, bhi + w, dual_stride), 8u,
                                        sub_sh, 0u, w);
                                }
                                for (uint32_t a = l_start; a < l_end; ++a) {
                                    const uint32_t l = ctx.L0[a];
                                    const size_t soff =
                                        static_cast<size_t>(l & 255u) * dual_stride;
                                    const uint8_t* const s4[4] = {
                                        blo + soff, bhi + soff, blo + soff + w, bhi + soff + w,
                                    };
                                    store_scale_wire_gf32(*ctx.kt, ctx.out_src_ptrs[l], S, L, s4,
                                                          sb, w, post_scale[a]);
                                }
                            }
                        });
    }

    detail::fountain_diag_inc(detail::kDiagRegbCompact);
    detail::fountain_diag_set(detail::kDiagLastCompactWSlab, static_cast<uint64_t>(w_step));
    detail::fountain_diag_set(detail::kDiagLastCompactPlaneStagger,
                              static_cast<uint64_t>(kCacheLineBytes));
    detail::fountain_diag_set(detail::kDiagLastCompactChunks, static_cast<uint64_t>(num_teams));
    detail::fountain_diag_inc(detail::kDiagRegbFullFft);
    return true;
}

// R2-1A §5: Exact O(K) maximum aligned V_j-fiber detector (~3 ns early-exit on scattered/non-fiber).
// Returns largest j in [2, 8] (b = 2^j in {4, 8, 16, 32, 64, 128, 256}) such that b divides K,
// b <= T / 2, and BOTH S0 and sel_coords partition completely into aligned V_j-cosets [a, a + b).
// Returns 0 immediately on any non-aligned run.
[[nodiscard]] inline uint32_t detect_max_aligned_fiber_log(
    uint32_t K,
    uint32_t log_t,
    const uint32_t* S0,
    uint32_t num_sys,
    const uint32_t* sel_coords,
    uint32_t e0) noexcept {
    if (log_t < 3u || (K & 3u) != 0u || (e0 & 3u) != 0u || (num_sys & 3u) != 0u || e0 < 4u) {
        return 0u;
    }
    const uint32_t g_mask = K | e0 | num_sys;
    uint32_t max_j = 0u;
    while (((g_mask >> max_j) & 1u) == 0u && max_j < 8u && max_j + 1u < log_t) {
        ++max_j;
    }
    if (max_j < 2u) {
        return 0u;
    }
    uint32_t bad_bits = 0u;
    auto scan_runs = [&](const uint32_t* arr, uint32_t n) noexcept -> bool {
        uint32_t idx = 0u;
        while (idx < n) {
            const uint32_t start = arr[idx];
            if ((start & 3u) != 0u) {
                return false;
            }
            uint32_t end = idx + 1u;
            while (end < n && arr[end] == arr[end - 1u] + 1u) {
                ++end;
            }
            const uint32_t run_len = end - idx;
            if ((run_len & 3u) != 0u) {
                return false;
            }
            bad_bits |= start | run_len;
            idx = end;
        }
        return true;
    };
    if (!scan_runs(S0, num_sys) || !scan_runs(sel_coords, e0)) {
        return 0u;
    }
    uint32_t best_j = max_j;
    while (best_j >= 2u && (bad_bits & ((uint32_t{1u} << best_j) - 1u)) != 0u) {
        --best_j;
    }
    return (best_j >= 2u) ? best_j : 0u;
}

template <typename Traits>
[[nodiscard]] inline uint32_t fiber_y_coord(uint32_t fiber_j, uint32_t coord) noexcept {
    const uint32_t s_val = eval_s_omega_baseline(fiber_j, coord);
    if constexpr (Traits::kTier == Tier::Tier8) {
        return static_cast<uint32_t>(omega8_index(static_cast<uint8_t>(s_val)));
    } else if constexpr (Traits::kTier == Tier::Tier16) {
        return static_cast<uint32_t>(omega16_index(static_cast<uint16_t>(s_val)));
    } else {
        return omega32_index(s_val);
    }
}

// R2-1A §5: Subspace-Fiber Quotient Interpolation for aligned V_j-coset burst traces (b = 2^j >= 4).
// Writes P(X) = sum_{ell=0}^{b-1} X_bar_ell(X) * Q_ell(s_j(X)) with deg(Q_ell) < T / b
// (where Q_ell = D_G * R_ell, deg(R_ell) < C = K / b; for pow2 K == T, D_G == 1 and deg(Q_ell) < C).
// Since s_j(V_t) == V_{t-j} identically for every (j, t) and maps the shortening suffix [C, T/b)
// to aligned dyadic blocks in V_{t-j}, the b polynomials Q_0..Q_{b-1} share ONE degree-C scalar
// quotient solver (Direct Cauchy for C <= 32; Midpoint 2-Way + On-Grid Adjoint for C > 32)
// bracketed by L1-hot b-point shifted IFFT (Stage 1) and FFT (Stage 3).
// Rewinds ctx.scratch and returns false cleanly if workspace is insufficient.
template <typename Traits>
[[nodiscard]] bool decode_subspace_fiber_quotient(DecodeContext& ctx,
                                                  uint32_t fiber_j) noexcept {
    using Elem = typename Traits::Elem;
    Workspace::Scope fiber_scope(*ctx.scratch);

    const uint32_t K = ctx.st->k;
    const uint32_t T = ctx.st->domain_t;
    const uint32_t log_t = ctx.st->log_t;
    const size_t L = ctx.st->plane_bytes;
    const uint32_t e0 = ctx.e0;
    const uint32_t num_sys = ctx.num_sys;

    if (fiber_j < 2u || fiber_j > 8u || fiber_j >= log_t || L == 0u) {
        return false;
    }
    const uint32_t b = uint32_t{1u} << fiber_j;
    if ((K & (b - 1u)) != 0u || (e0 & (b - 1u)) != 0u || (num_sys & (b - 1u)) != 0u) {
        return false;
    }
    const uint32_t C = K >> fiber_j;
    const uint32_t Tb = T >> fiber_j;
    const uint32_t log_tb = log_t - fiber_j;
    const uint32_t c_sys = num_sys >> fiber_j;
    const uint32_t c0 = e0 >> fiber_j;
    if (C < 2u || Tb < 2u || c0 == 0u || c_sys + c0 != C) {
        return false;
    }

    const uint64_t log_c = std::max<uint32_t>(1u, ceil_log2(C));
    const uint64_t est_work = mul_sat_u64(
        mul_sat_u64(static_cast<uint64_t>(K), static_cast<uint64_t>(L)),
        mul_sat_u64(4ull, log_c * log_c + static_cast<uint64_t>(fiber_j) * 2ull));
    const uint32_t eff_threads =
        effective_sparse_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/true);
    const bool want_par = (eff_threads > 1u);
    CappedParallelFor capped_pf_adapter{ctx.parallel_for, eff_threads};
    const ParallelForFn capped_par_for = capped_pf_adapter.fn();

    // Assemble fiber descriptors and quotient coordinates in Y = s_j(X) space.
    uint32_t* const S_f = (c_sys > 0u) ? ctx.scratch->alloc<uint32_t>(c_sys) : nullptr;
    uint32_t* const L_f = ctx.scratch->alloc<uint32_t>(c0);
    uint32_t* const R_base = ctx.scratch->alloc<uint32_t>(c0);
    uint32_t* const U_Y = ctx.scratch->alloc<uint32_t>(C);
    uint32_t* const L_Y = ctx.scratch->alloc<uint32_t>(c0);
    if ((c_sys > 0u && !S_f) || !L_f || !R_base || !U_Y || !L_Y) {
        return false;
    }

    for (uint32_t i = 0u; i < c_sys; ++i) {
        const uint32_t base = ctx.S0[i * b];
        S_f[i] = base >> fiber_j;
        const uint32_t y_c = fiber_y_coord<Traits>(fiber_j, base);
        if (y_c >= Tb) {
            return false;
        }
        U_Y[i] = y_c;
    }
    for (uint32_t a = 0u; a < c0; ++a) {
        const uint32_t base_l = ctx.L0[a * b];
        L_f[a] = base_l >> fiber_j;
        const uint32_t y_l = fiber_y_coord<Traits>(fiber_j, base_l);
        if (y_l >= Tb) {
            return false;
        }
        L_Y[a] = y_l;
        const uint32_t base_r = ctx.sel_coords[a * b];
        R_base[a] = base_r;
        const uint32_t y_r = fiber_y_coord<Traits>(fiber_j, base_r);
        if (y_r < Tb) {
            return false;
        }
        U_Y[c_sys + a] = y_r;
    }

    // Aligned dyadic decomposition of shortened quotient zeros G_Y = q_idx([C, Tb)) subset V_{log_tb}.
    uint32_t gy_b[32]{};
    uint32_t gy_base[32]{};
    uint32_t num_gy = 0u;
    for (uint32_t cur = C; cur < Tb;) {
        uint32_t r = 0u;
        while (((cur & (uint32_t{1u} << r)) == 0u) && (cur + (uint32_t{2u} << r) <= Tb)) {
            ++r;
        }
        const uint32_t q_cur = fiber_y_coord<Traits>(fiber_j, cur << fiber_j);
        gy_b[num_gy] = r;
        gy_base[num_gy] = q_cur & ~((uint32_t{1u} << r) - 1u);
        ++num_gy;
        cur += (uint32_t{1u} << r);
    }

    const Gf16LogExpTables* const tbl16 =
        (Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32)
            ? &gf16_log_exp_tables()
            : nullptr;
    auto eval_ghost_y = [&](uint32_t y_coord) noexcept -> Elem {
        if (num_gy == 0u) {
            return Elem{1u};
        }
        if constexpr (Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32) {
            if (Tb <= 65536u && y_coord < 65536u) {
                uint32_t log_sum = 0u;
                for (uint32_t gi = 0u; gi < num_gy; ++gi) {
                    const uint16_t f = static_cast<uint16_t>(
                        eval_s_omega_baseline(gy_b[gi], y_coord ^ gy_base[gi]));
                    if (f == 0u) {
                        return Elem{0u};
                    }
                    log_sum += static_cast<uint32_t>(tbl16->log_table[f]);
                }
                return static_cast<Elem>(tbl16->exp_table[log_sum % kMod65535]);
            }
        }
        if constexpr (Traits::kTier == Tier::Tier32) {
            uint32_t prod = 1u;
            for (uint32_t gi = 0u; gi < num_gy; ++gi) {
                prod = gf32_mul_log_with_tables(
                    prod, eval_s_omega_baseline(gy_b[gi], y_coord ^ gy_base[gi]), *tbl16);
            }
            return prod;
        } else {
            Elem prod = Elem{1u};
            for (uint32_t gi = 0u; gi < num_gy; ++gi) {
                prod = Traits::mul(prod, Traits::eval_s_coord(gy_b[gi], y_coord ^ gy_base[gi]));
            }
            return prod;
        }
    };

    // Scalar Phase (degree C, amortized across all b fiber coefficients!).
    const bool use_direct_cauchy = (C <= 32u);
    Elem* mat_rm = nullptr;
    const uint32_t deg_l = C >> 1u;
    const uint32_t deg_r = C - deg_l;
    poly::SparsePayloadTree<Elem> left_tree{};
    poly::SparsePayloadTree<Elem> right_tree{};
    Elem* w_scale_L = nullptr;
    Elem* w_scale_R = nullptr;
    Elem* c_L = nullptr;
    Elem* c_R = nullptr;

    if (use_direct_cauchy) {
        const size_t mat_elems = static_cast<size_t>(c0) * static_cast<size_t>(C);
        mat_rm = ctx.scratch->alloc<Elem>(mat_elems);
        if (!mat_rm) {
            return false;
        }
        Workspace::Scope sc_dir(*ctx.scratch);
        Elem* const u_om = ctx.scratch->alloc<Elem>(C);
        Elem* const l_om = ctx.scratch->alloc<Elem>(c0);
        Elem* const hp_den = ctx.scratch->alloc<Elem>(C);
        Elem* const inv_hp = ctx.scratch->alloc<Elem>(C);
        Elem* const hy_l = ctx.scratch->alloc<Elem>(c0);
        Elem* const diff_mat = ctx.scratch->alloc<Elem>(mat_elems);
        if (!u_om || !l_om || !hp_den || !inv_hp || !hy_l || !diff_mat) {
            return false;
        }
        for (uint32_t i = 0u; i < C; ++i) {
            u_om[i] = Traits::omega(U_Y[i]);
        }
        for (uint32_t a = 0u; a < c0; ++a) {
            l_om[a] = Traits::omega(L_Y[a]);
        }
        for (uint32_t i = 0u; i < C; ++i) {
            Elem p = eval_ghost_y(U_Y[i]);
            const Elem ui = u_om[i];
            for (uint32_t k = 0u; k < C; ++k) {
                if (k == i) continue;
                p = Traits::mul(p, static_cast<Elem>(ui ^ u_om[k]));
            }
            if (p == Elem{0u}) {
                return false;
            }
            hp_den[i] = p;
        }
        Traits::batch_inv(hp_den, inv_hp, C);
        for (uint32_t a = 0u; a < c0; ++a) {
            const Elem la = l_om[a];
            Elem p = eval_ghost_y(L_Y[a]);
            Elem* const drow = diff_mat + static_cast<size_t>(a) * C;
            for (uint32_t i = 0u; i < C; ++i) {
                const Elem d_ai = static_cast<Elem>(la ^ u_om[i]);
                if (d_ai == Elem{0u}) {
                    return false;
                }
                drow[i] = d_ai;
                p = Traits::mul(p, d_ai);
            }
            hy_l[a] = p;
        }
        Traits::batch_inv(diff_mat, mat_rm, mat_elems);
        for (uint32_t a = 0u; a < c0; ++a) {
            const Elem ha = hy_l[a];
            Elem* const mrow = mat_rm + static_cast<size_t>(a) * C;
            for (uint32_t i = 0u; i < C; ++i) {
                mrow[i] = Traits::mul(mrow[i], Traits::mul(ha, inv_hp[i]));
            }
        }
    } else {
        if (deg_l == 0u || deg_r == 0u ||
            static_cast<size_t>(deg_l) + 1u > static_cast<size_t>(Tb) ||
            static_cast<size_t>(deg_r) + 1u > static_cast<size_t>(Tb)) {
            return false;
        }
        const size_t lt_need = poly::sparse_payload_tree_workspace_bytes(Traits::kTier, deg_l);
        const size_t rt_need = poly::sparse_payload_tree_workspace_bytes(Traits::kTier, deg_r);
        bool built_par_trees = false;
        if (want_par && C >= 256u && !is_saturated_size(lt_need) && !is_saturated_size(rt_need)) {
            size_t both_need = 0u;
            if (aligned_add_checked(both_need, lt_need) &&
                aligned_add_checked(both_need, rt_need) &&
                both_need + size_t{4096u} <= ctx.scratch->remaining()) {
                const Workspace::Mark pm = ctx.scratch->mark();
                uint8_t* const lb =
                    static_cast<uint8_t*>(ctx.scratch->alloc_bytes(lt_need, kWorkspaceAlignment));
                uint8_t* const rb =
                    static_cast<uint8_t*>(ctx.scratch->alloc_bytes(rt_need, kWorkspaceAlignment));
                if (lb && rb) {
                    if constexpr (Traits::kTier == Tier::Tier32) {
                        Workspace ws_l = Workspace::from_external(lb, lt_need);
                        Workspace ws_r = Workspace::from_external(rb, rt_need);
                        if (!poly::build_two_sparse_payload_trees_gf32_par(
                                U_Y, deg_l, U_Y + deg_l, deg_r, left_tree, ws_l, right_tree, ws_r,
                                capped_par_for, eff_threads)) {
                            ctx.scratch->rewind(pm);
                            return false;
                        }
                        built_par_trees = true;
                    } else {
                        uint8_t tok[2] = {0u, 0u};
                        capped_par_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                            for (size_t h = cb; h < ce; ++h) {
                                if (h == 0u) {
                                    Workspace ws_l = Workspace::from_external(lb, lt_need);
                                    tok[0] = Traits::build_sparse_payload_tree(U_Y, deg_l,
                                                                               left_tree, ws_l)
                                                 ? uint8_t{1u}
                                                 : uint8_t{0u};
                                } else {
                                    Workspace ws_r = Workspace::from_external(rb, rt_need);
                                    tok[1] = Traits::build_sparse_payload_tree(U_Y + deg_l, deg_r,
                                                                               right_tree, ws_r)
                                                 ? uint8_t{1u}
                                                 : uint8_t{0u};
                                }
                            }
                        });
                        if (tok[0] == 0u || tok[1] == 0u) {
                            ctx.scratch->rewind(pm);
                            return false;
                        }
                        built_par_trees = true;
                    }
                } else {
                    ctx.scratch->rewind(pm);
                }
            }
        }
        if (!built_par_trees) {
            if constexpr (Traits::kTier == Tier::Tier32) {
                if (!poly::build_sparse_payload_tree_gf32_fused(U_Y, deg_l, left_tree,
                                                                *ctx.scratch) ||
                    !poly::build_sparse_payload_tree_gf32_fused(U_Y + deg_l, deg_r, right_tree,
                                                                *ctx.scratch)) {
                    return false;
                }
            } else {
                if (!Traits::build_sparse_payload_tree(U_Y, deg_l, left_tree, *ctx.scratch) ||
                    !Traits::build_sparse_payload_tree(U_Y + deg_l, deg_r, right_tree,
                                                       *ctx.scratch)) {
                    return false;
                }
            }
        }
        if (!left_tree.valid() || !right_tree.valid() ||
            left_tree.A_sp_len() != static_cast<size_t>(deg_l) + 1u ||
            right_tree.A_sp_len() != static_cast<size_t>(deg_r) + 1u) {
            return false;
        }
        w_scale_L = ctx.scratch->alloc<Elem>(deg_l);
        w_scale_R = ctx.scratch->alloc<Elem>(deg_r);
        c_L = ctx.scratch->alloc<Elem>(c0);
        c_R = ctx.scratch->alloc<Elem>(c0);
        if (!w_scale_L || !w_scale_R || !c_L || !c_R) {
            return false;
        }

        // Transient scalar weight computation (reclaimed completely before Q_all allocation!).
        Workspace::Scope sc_mid(*ctx.scratch);
        Elem* const fft_l = ctx.scratch->alloc<Elem>(Tb);
        Elem* const fft_r = ctx.scratch->alloc<Elem>(Tb);
        if (!fft_l || !fft_r) {
            return false;
        }
        auto fill_fft = [&](const poly::SparsePayloadTree<Elem>& tr, Elem* dst) noexcept {
            const size_t len = tr.A_sp_len();
            std::memcpy(dst, tr.A_sp_poly(), len * sizeof(Elem));
            if (len < static_cast<size_t>(Tb)) {
                std::memset(dst + len, 0, (static_cast<size_t>(Tb) - len) * sizeof(Elem));
            }
            Traits::lch_fft_scalar(dst, Tb, Elem{0u});
        };
        if (want_par && C >= 256u) {
            capped_par_for.run(size_t{2u}, [&](size_t cb, size_t ce) noexcept {
                for (size_t h = cb; h < ce; ++h) {
                    if (h == 0u) {
                        fill_fft(left_tree, fft_l);
                    } else {
                        fill_fft(right_tree, fft_r);
                    }
                }
            });
        } else {
            fill_fft(left_tree, fft_l);
            fill_fft(right_tree, fft_r);
        }

        Elem* dg_l0 = (num_gy > 0u) ? ctx.scratch->alloc<Elem>(c0) : nullptr;
        if (num_gy > 0u && !dg_l0) {
            return false;
        }
        for (uint32_t a = 0u; a < c0; ++a) {
            const uint32_t ly = L_Y[a];
            if (num_gy == 0u) {
                c_L[a] = fft_r[ly];
                c_R[a] = fft_l[ly];
            } else {
                const Elem dg = eval_ghost_y(ly);
                dg_l0[a] = dg;
                c_L[a] = Traits::mul(dg, fft_r[ly]);
                c_R[a] = Traits::mul(dg, fft_l[ly]);
            }
        }

        bool weights_done = false;
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (Tb >= 4u && deg_l <= (Tb >> 1u) && deg_r <= (Tb >> 1u)) {
                Workspace::Scope og_sc(*ctx.scratch);
                uint32_t* const fd_l = ctx.scratch->alloc<uint32_t>(deg_l);
                uint32_t* const fd_r = ctx.scratch->alloc<uint32_t>(deg_r);
                if (fd_l && fd_r) {
                    const poly::SparsePayloadTree<uint32_t>* const tps[2] = {
                        &left_tree, &right_tree};
                    const uint32_t* const cps[2] = {U_Y, U_Y + deg_l};
                    const uint32_t* const fps[2] = {fft_l, fft_r};
                    uint32_t* const ops[2] = {fd_l, fd_r};
                    if (poly::eval_ongrid_adjoint_weights_gf32_par(
                            tps, cps, 2u, Tb, fps, L_Y, c0, dg_l0, ops, *ctx.scratch,
                            capped_par_for, eff_threads)) {
                        ctx.kt->batch_inv_gf32(fd_l, w_scale_L, deg_l);
                        ctx.kt->batch_inv_gf32(fd_r, w_scale_R, deg_r);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                        detail::fountain_diag_inc(detail::kDiagOnGridAdjoint);
#endif
                        weights_done = true;
                    }
                }
            }
        }
        if (!weights_done) {
            Elem* const d_l = ctx.scratch->alloc<Elem>(deg_l);
            Elem* const d_r = ctx.scratch->alloc<Elem>(deg_r);
            Elem* const c_at_l = ctx.scratch->alloc<Elem>(deg_l);
            Elem* const c_at_r = ctx.scratch->alloc<Elem>(deg_r);
            Elem* const den_l = ctx.scratch->alloc<Elem>(deg_l);
            Elem* const den_r = ctx.scratch->alloc<Elem>(deg_r);
            if (!d_l || !d_r || !c_at_l || !c_at_r || !den_l || !den_r) {
                return false;
            }
            if constexpr (Traits::kTier == Tier::Tier32) {
                {
                    Workspace::Scope s(*ctx.scratch);
                    if (!poly::eval_deriv_and_cross_with_sparse_tree_gf32(
                            left_tree, right_tree.A_sp_poly(), right_tree.A_sp_len(), d_l, c_at_l,
                            *ctx.scratch)) {
                        return false;
                    }
                }
                {
                    Workspace::Scope s(*ctx.scratch);
                    if (!poly::eval_deriv_and_cross_with_sparse_tree_gf32(
                            right_tree, left_tree.A_sp_poly(), left_tree.A_sp_len(), d_r, c_at_r,
                            *ctx.scratch)) {
                        return false;
                    }
                }
            } else {
                {
                    Workspace::Scope s(*ctx.scratch);
                    if (!Traits::eval_derivative_at_roots(left_tree.scalar_tree, d_l, *ctx.scratch)) {
                        return false;
                    }
                }
                {
                    Workspace::Scope s(*ctx.scratch);
                    if (!Traits::eval_derivative_at_roots(right_tree.scalar_tree, d_r,
                                                          *ctx.scratch)) {
                        return false;
                    }
                }
                {
                    Workspace::Scope s(*ctx.scratch);
                    if (!Traits::eval_multipoint_with_tree(
                            right_tree.A_sp_poly(), right_tree.A_sp_len(), left_tree.scalar_tree,
                            c_at_l, *ctx.scratch)) {
                        return false;
                    }
                }
                {
                    Workspace::Scope s(*ctx.scratch);
                    if (!Traits::eval_multipoint_with_tree(
                            left_tree.A_sp_poly(), left_tree.A_sp_len(), right_tree.scalar_tree,
                            c_at_r, *ctx.scratch)) {
                        return false;
                    }
                }
            }
            for (uint32_t i = 0u; i < deg_l; ++i) {
                den_l[i] = Traits::mul(eval_ghost_y(U_Y[i]), Traits::mul(d_l[i], c_at_l[i]));
            }
            for (uint32_t i = 0u; i < deg_r; ++i) {
                den_r[i] =
                    Traits::mul(eval_ghost_y(U_Y[deg_l + i]), Traits::mul(d_r[i], c_at_r[i]));
            }
            Traits::batch_inv(den_l, w_scale_L, deg_l);
            Traits::batch_inv(den_r, w_scale_R, deg_r);
        }
    }

    // Payload Phase: L3-hot column strips across [0, L) x plane group g in [0, kGroups).
    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
    constexpr size_t kPtrsPerLine =
        std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));

    const uint32_t half_tb = Tb >> 1u;
    const uint32_t log_htb = (log_tb > 0u) ? (log_tb - 1u) : 0u;
    bool need_upper_half_y = false;
    for (uint32_t a = 0u; a < c0; ++a) {
        if (L_Y[a] >= half_tb) {
            need_upper_half_y = true;
            break;
        }
    }
    const bool use_rs_left = (!use_direct_cauchy) && (log_tb >= 1u) && (next_pow2(deg_l) == half_tb);
    const bool use_rs_right =
        (!use_direct_cauchy) && (log_tb >= 1u) && (next_pow2(deg_r) == half_tb);

    // Choose L3-resident strip width (<= 16 MiB for Q_all) and horizontal packing factor `pack_b`.
    constexpr size_t kTargetQAllBytes = size_t{16u} * 1024u * 1024u;
    const size_t row_bytes_k = static_cast<size_t>(K) * kPlanes;
    size_t w_strip = L;
    if (row_bytes_k > 0u && L > kCacheLineBytes) {
        const size_t l3_w = (kTargetQAllBytes / row_bytes_k) & ~size_t{63u};
        w_strip = std::min<size_t>(L, std::max<size_t>(kCacheLineBytes, l3_w));
    }

    struct FiberLayout {
        size_t w_strip = 0u;
        size_t f_stride = 0u;
        uint32_t pack_log = 0u;
        uint32_t pack_b = 1u;
        uint32_t num_chunks = 0u;
        size_t pack_stride = 0u;
        size_t q_plane_bytes = 0u;
        size_t q_total_bytes = 0u;
        size_t s13_plane_bytes = 0u;
        size_t s2_buf_plane = 0u;
        size_t s2_wr_plane = 0u;
        size_t s2_acc_plane = 0u;
        size_t per_merge_bytes = 0u;
        size_t per_worker_data = 0u;
        size_t workers = 1u;
        size_t ptr_elems_per_w = 0u;
        size_t all_ptr_elems = 0u;
        size_t data_pool_bytes = 0u;
    };

    auto check_fiber_fit = [&](size_t cur_w, uint32_t cur_workers,
                               FiberLayout& out) noexcept -> bool {
        if (cur_w == 0u || cur_workers == 0u) {
            return false;
        }
        const size_t f_stride = std::max<size_t>(kCacheLineBytes, align_up(cur_w, kCacheLineBytes));
        uint32_t pack_log = 0u;
        while (pack_log < fiber_j && (b >> (pack_log + 1u)) >= cur_workers &&
               static_cast<size_t>(uint32_t{1u} << (pack_log + 1u)) * cur_w <= size_t{256u}) {
            ++pack_log;
        }
        const uint32_t pack_b = uint32_t{1u} << pack_log;
        const uint32_t num_chunks = b >> pack_log;
        const size_t max_pack_w = static_cast<size_t>(pack_b) * cur_w;
        const size_t pack_stride =
            std::max<size_t>(kCacheLineBytes, align_up(max_pack_w, kCacheLineBytes));

        size_t q_plane = 0u;
        size_t q_total = 0u;
        size_t s13_plane = 0u;
        size_t s13_bytes = 0u;
        if (!mul_checked(static_cast<size_t>(num_chunks) * static_cast<size_t>(C), pack_stride,
                         q_plane) ||
            !mul_checked(kPlanes, q_plane, q_total) ||
            q_total > kTargetQAllBytes ||
            !mul_checked(static_cast<size_t>(b), f_stride, s13_plane) ||
            !mul_checked(kPlanes, s13_plane, s13_bytes)) {
            return false;
        }

        size_t s2_buf_p = 0u;
        size_t s2_wr_p = 0u;
        size_t s2_acc_p = 0u;
        size_t per_merge = 0u;
        size_t s2_bytes = 0u;
        size_t ptr_elems_w = 0u;
        if (use_direct_cauchy) {
            if (!mul_checked(static_cast<size_t>(c0), pack_stride, s2_acc_p) ||
                !mul_checked(kPlanes, s2_acc_p, s2_bytes)) {
                return false;
            }
            ptr_elems_w = align_up(kPlanes * (static_cast<size_t>(C) + static_cast<size_t>(c0)),
                                   kPtrsPerLine);
        } else {
            const size_t rm_l =
                poly::sparse_payload_merge_scratch_bytes(Traits::kTier, deg_l, max_pack_w);
            const size_t rm_r =
                poly::sparse_payload_merge_scratch_bytes(Traits::kTier, deg_r, max_pack_w);
            if (is_saturated_size(rm_l) || is_saturated_size(rm_r)) {
                return false;
            }
            const size_t rm = std::max(rm_l, rm_r);
            if (rm > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                return false;
            }
            per_merge = std::max<size_t>(kWorkspaceAlignment, align_up(rm, kWorkspaceAlignment));
            size_t s2_planes_sum = 0u;
            size_t s2_tile = 0u;
            if (!mul_checked(static_cast<size_t>(Tb), pack_stride, s2_buf_p) ||
                !mul_checked(static_cast<size_t>(deg_r), pack_stride, s2_wr_p) ||
                !mul_checked(static_cast<size_t>(c0), pack_stride, s2_acc_p) ||
                !add_checked(s2_buf_p, s2_wr_p, s2_planes_sum) ||
                !add_checked(s2_planes_sum, s2_acc_p, s2_planes_sum) ||
                !mul_checked(kPlanes, s2_planes_sum, s2_tile) ||
                !aligned_add_checked(s2_bytes, s2_tile) ||
                !aligned_add_checked(s2_bytes, per_merge)) {
                return false;
            }
            ptr_elems_w = align_up(kPlanes * static_cast<size_t>(deg_r), kPtrsPerLine);
        }

        const size_t per_worker = align_up(std::max(s13_bytes, s2_bytes), kWorkspaceAlignment);
        const size_t workers = static_cast<size_t>(cur_workers);
        size_t data_pool = 0u;
        size_t all_ptrs = 0u;
        size_t ptr_bytes = 0u;
        size_t total_req = 0u;
        if (!mul_checked(workers, per_worker, data_pool) ||
            !mul_checked(workers, ptr_elems_w, all_ptrs) ||
            !mul_checked(all_ptrs, sizeof(uint8_t*), ptr_bytes) ||
            !aligned_add_checked(total_req, q_total) ||
            !aligned_add_checked(total_req, data_pool) ||
            !aligned_add_checked(total_req, ptr_bytes) ||
            !aligned_add_checked(total_req, workers) ||
            !aligned_add_checked(total_req, size_t{256u}) ||
            total_req > ctx.scratch->remaining()) {
            return false;
        }
        out.w_strip = cur_w;
        out.f_stride = f_stride;
        out.pack_log = pack_log;
        out.pack_b = pack_b;
        out.num_chunks = num_chunks;
        out.pack_stride = pack_stride;
        out.q_plane_bytes = q_plane;
        out.q_total_bytes = q_total;
        out.s13_plane_bytes = s13_plane;
        out.s2_buf_plane = s2_buf_p;
        out.s2_wr_plane = s2_wr_p;
        out.s2_acc_plane = s2_acc_p;
        out.per_merge_bytes = per_merge;
        out.per_worker_data = per_worker;
        out.workers = workers;
        out.ptr_elems_per_w = ptr_elems_w;
        out.all_ptr_elems = all_ptrs;
        out.data_pool_bytes = data_pool;
        return true;
    };

    uint32_t cur_workers = want_par ? eff_threads : 1u;
    FiberLayout lay{};
    bool fits = check_fiber_fit(w_strip, cur_workers, lay);
    while (!fits && w_strip > size_t{1u}) {
        w_strip = (w_strip > kCacheLineBytes)
                      ? std::max<size_t>(kCacheLineBytes, (w_strip / 2u) & ~size_t{63u})
                      : (w_strip / 2u);
        fits = check_fiber_fit(w_strip, cur_workers, lay);
    }
    while (!fits && cur_workers > 1u) {
        cur_workers >>= 1u;
        fits = check_fiber_fit(w_strip, cur_workers, lay);
    }
    if (!fits) {
        return false;
    }

    // Pre-mutation infallibility check: once the strip loop begins, strip 0 writes into
    // ctx.out_src_ptrs; verify every Stage 2 merge precondition up front so no strip can fail
    // mid-flight (already guaranteed by check_fiber_fit + scalar tree validation).
    if (!use_direct_cauchy) {
        const size_t max_pack_w_chk = static_cast<size_t>(lay.pack_b) * lay.w_strip;
        const size_t need_m_l =
            poly::sparse_payload_merge_scratch_bytes(Traits::kTier, deg_l, max_pack_w_chk);
        const size_t need_m_r =
            poly::sparse_payload_merge_scratch_bytes(Traits::kTier, deg_r, max_pack_w_chk);
        if (!left_tree.valid() || !right_tree.valid() ||
            next_pow2(deg_l) > Tb || next_pow2(deg_r) > Tb ||
            max_pack_w_chk > lay.pack_stride ||
            lay.per_merge_bytes < std::max(need_m_l, need_m_r)) {
            return false;
        }
    }

    uint8_t* const q_pool =
        static_cast<uint8_t*>(ctx.scratch->alloc_bytes(lay.q_total_bytes, kWorkspaceAlignment));
    uint8_t* const worker_pool =
        static_cast<uint8_t*>(ctx.scratch->alloc_bytes(lay.data_pool_bytes, kWorkspaceAlignment));
    uint8_t** const ptr_pool = ctx.scratch->alloc<uint8_t*>(lay.all_ptr_elems);
    uint8_t* const worker_ok = ctx.scratch->alloc<uint8_t>(lay.workers);
    if (!q_pool || !worker_pool || !ptr_pool || !worker_ok) {
        return false;
    }

    const size_t s2_tile_section =
        align_up(kPlanes * (lay.s2_buf_plane + lay.s2_wr_plane + lay.s2_acc_plane),
                 kWorkspaceAlignment);
    const size_t chunk_stride_bytes = static_cast<size_t>(C) * lay.pack_stride;
    const bool run_par = (lay.workers > 1u && want_par);

    for (uint32_t g = 0u; g < kGroups; ++g) {
        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
        uint8_t* q_all[4] = {nullptr, nullptr, nullptr, nullptr};
        for (size_t pl = 0u; pl < kPlanes; ++pl) {
            q_all[p0 + pl] = q_pool + pl * lay.q_plane_bytes;
        }

        for (size_t sb = 0u; sb < L; sb += lay.w_strip) {
            const size_t w = std::min<size_t>(lay.w_strip, L - sb);
            const size_t pack_w_cur = static_cast<size_t>(lay.pack_b) * w;

            // Stage 1: Shifted b-point IFFT on every received fiber i in [0, C).
            auto run_stage1 = [&](size_t wid, uint32_t fi_begin, uint32_t fi_end) noexcept {
                uint8_t* const wbase = worker_pool + wid * lay.per_worker_data;
                uint8_t* fbuf[4] = {nullptr, nullptr, nullptr, nullptr};
                for (size_t pl = 0u; pl < kPlanes; ++pl) {
                    fbuf[p0 + pl] = wbase + pl * lay.s13_plane_bytes;
                }
                for (uint32_t fi = fi_begin; fi < fi_end; ++fi) {
                    uint32_t base_coord = 0u;
                    if (fi < c_sys) {
                        base_coord = S_f[fi] << fiber_j;
                        for (uint32_t o = 0u; o < b; ++o) {
                            load_src_tile<Traits>(ctx, fbuf, o, lay.f_stride, base_coord + o, g, sb,
                                                  w);
                        }
                    } else {
                        const uint32_t r_fi = fi - c_sys;
                        base_coord = R_base[r_fi];
                        const uint32_t sel_off = r_fi * b;
                        for (uint32_t o = 0u; o < b; ++o) {
                            load_rep_tile<Traits>(ctx, fbuf, o, lay.f_stride, sel_off + o, g, sb, w);
                        }
                    }
                    Traits::ifft(*ctx.kt, fbuf, lay.f_stride, g, fiber_j, Traits::omega(base_coord),
                                 0u, w);
                    for (uint32_t ell = 0u; ell < b; ++ell) {
                        const uint32_t ck = ell >> lay.pack_log;
                        const uint32_t sub = ell & (lay.pack_b - 1u);
                        const size_t q_off = static_cast<size_t>(ck) * chunk_stride_bytes +
                                             static_cast<size_t>(fi) * lay.pack_stride +
                                             static_cast<size_t>(sub) * w;
                        const size_t f_off = static_cast<size_t>(ell) * lay.f_stride;
                        for (size_t pl = 0u; pl < kPlanes; ++pl) {
                            std::memcpy(q_all[p0 + pl] + q_off, fbuf[p0 + pl] + f_off, w);
                        }
                    }
                }
            };

            if (run_par && C > 1u) {
                const size_t nthr = std::min<size_t>(lay.workers, static_cast<size_t>(C));
                capped_par_for.run(nthr, [&](size_t cb, size_t ce) noexcept {
                    if (cb >= ce) return;
                    const size_t qq = static_cast<size_t>(C) / nthr;
                    const size_t rr = static_cast<size_t>(C) % nthr;
                    const uint32_t fb = static_cast<uint32_t>(cb * qq + std::min(cb, rr));
                    const uint32_t fe = static_cast<uint32_t>(ce * qq + std::min(ce, rr));
                    run_stage1(cb, fb, fe);
                });
            } else {
                run_stage1(0u, 0u, C);
            }

            // Stage 2: Degree-C Quotient Interpolation across all `num_chunks` packed ell-chunks!
            std::memset(worker_ok, 1, lay.workers);
            auto run_stage2 = [&](size_t wid, uint32_t ck_begin, uint32_t ck_end) noexcept -> bool {
                uint8_t* const wbase = worker_pool + wid * lay.per_worker_data;
                uint8_t** const pbase = ptr_pool + wid * lay.ptr_elems_per_w;

                if (use_direct_cauchy) {
                    uint8_t* tmp_out[4] = {nullptr, nullptr, nullptr, nullptr};
                    uint8_t** dptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    const uint8_t** sptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    uint8_t** pcur = pbase;
                    for (size_t pl = 0u; pl < kPlanes; ++pl) {
                        tmp_out[p0 + pl] = wbase + pl * lay.s2_acc_plane;
                        dptrs[p0 + pl] = pcur;
                        pcur += c0;
                        sptrs[p0 + pl] = const_cast<const uint8_t**>(pcur);
                        pcur += C;
                        for (uint32_t a = 0u; a < c0; ++a) {
                            dptrs[p0 + pl][a] =
                                tmp_out[p0 + pl] + static_cast<size_t>(a) * lay.pack_stride;
                        }
                    }
                    for (uint32_t ck = ck_begin; ck < ck_end; ++ck) {
                        const size_t ck_off = static_cast<size_t>(ck) * chunk_stride_bytes;
                        for (size_t pl = 0u; pl < kPlanes; ++pl) {
                            const uint8_t* const qbase = q_all[p0 + pl] + ck_off;
                            for (uint32_t i = 0u; i < C; ++i) {
                                sptrs[p0 + pl][i] = qbase + static_cast<size_t>(i) * lay.pack_stride;
                            }
                        }
                        Traits::matmul(*ctx.kt, dptrs, c0, sptrs, C, mat_rm, g, 0u, pack_w_cur,
                                       false);
                        for (size_t pl = 0u; pl < kPlanes; ++pl) {
                            uint8_t* const qbase = q_all[p0 + pl] + ck_off;
                            for (uint32_t a = 0u; a < c0; ++a) {
                                std::memcpy(qbase + static_cast<size_t>(a) * lay.pack_stride,
                                            tmp_out[p0 + pl] +
                                                static_cast<size_t>(a) * lay.pack_stride,
                                            pack_w_cur);
                            }
                        }
                    }
                    return true;
                }

                // Case B: Midpoint 2-way SparsePayloadTree merge at degree C.
                uint8_t* buf_Tb[4] = {nullptr, nullptr, nullptr, nullptr};
                uint8_t* w_rows[4] = {nullptr, nullptr, nullptr, nullptr};
                uint8_t* acc_out[4] = {nullptr, nullptr, nullptr, nullptr};
                const uint8_t** w_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                uint8_t* cur = wbase;
                for (size_t pl = 0u; pl < kPlanes; ++pl) {
                    buf_Tb[p0 + pl] = cur;
                    cur += lay.s2_buf_plane;
                }
                for (size_t pl = 0u; pl < kPlanes; ++pl) {
                    w_rows[p0 + pl] = cur;
                    cur += lay.s2_wr_plane;
                }
                for (size_t pl = 0u; pl < kPlanes; ++pl) {
                    acc_out[p0 + pl] = cur;
                    cur += lay.s2_acc_plane;
                }
                for (size_t pl = 0u; pl < kPlanes; ++pl) {
                    w_ptrs[p0 + pl] =
                        const_cast<const uint8_t**>(pbase + pl * static_cast<size_t>(deg_r));
                    for (uint32_t r = 0u; r < deg_r; ++r) {
                        w_ptrs[p0 + pl][r] = w_rows[p0 + pl] + static_cast<size_t>(r) * lay.pack_stride;
                    }
                }
                Workspace merge_ws =
                    Workspace::from_external(wbase + s2_tile_section, lay.per_merge_bytes);
                const uint32_t dst_cap_tb = Tb;
                const Elem shift_htb = Traits::omega(half_tb);
                const size_t h_plane_bytes = static_cast<size_t>(half_tb) * lay.pack_stride;
                uint8_t* up_Tb[4] = {nullptr, nullptr, nullptr, nullptr};
                for (size_t pl = 0u; pl < kPlanes; ++pl) {
                    up_Tb[p0 + pl] = buf_Tb[p0 + pl] + h_plane_bytes;
                }

                auto eval_half = [&](const poly::SparsePayloadTree<Elem>& tr, uint32_t deg_h,
                                     bool use_rs) noexcept -> bool {
                    if (use_rs) {
                        {
                            Workspace::Scope ms(merge_ws);
                            if (!Traits::merge_sparse_slab_root_spectrum(
                                    *ctx.kt, tr, w_ptrs, buf_Tb, lay.pack_stride, g, 0u, pack_w_cur,
                                    merge_ws, dst_cap_tb)) {
                                return false;
                            }
                        }
                        if (need_upper_half_y) {
                            for (size_t pl = 0u; pl < kPlanes; ++pl) {
                                std::memcpy(up_Tb[p0 + pl], buf_Tb[p0 + pl], h_plane_bytes);
                            }
                            Traits::ifft(*ctx.kt, up_Tb, lay.pack_stride, g, log_htb, Elem{0u}, 0u,
                                         pack_w_cur);
                            Traits::fft(*ctx.kt, up_Tb, lay.pack_stride, g, log_htb, shift_htb, 0u,
                                        pack_w_cur);
                        }
                    } else {
                        {
                            Workspace::Scope ms(merge_ws);
                            if (!Traits::merge_sparse_slab(*ctx.kt, tr, w_ptrs, buf_Tb,
                                                           lay.pack_stride, g, 0u, pack_w_cur,
                                                           merge_ws, dst_cap_tb)) {
                                return false;
                            }
                        }
                        for (uint32_t r = deg_h; r < Tb; ++r) {
                            Traits::zero_row(buf_Tb, r, lay.pack_stride, g, 0u, pack_w_cur);
                        }
                        Traits::fft(*ctx.kt, buf_Tb, lay.pack_stride, g, log_tb, Elem{0u}, 0u,
                                    pack_w_cur);
                    }
                    return true;
                };

                const uint8_t* const cbuf[4] = {buf_Tb[0], buf_Tb[1], buf_Tb[2], buf_Tb[3]};
                for (uint32_t ck = ck_begin; ck < ck_end; ++ck) {
                    const size_t ck_off = static_cast<size_t>(ck) * chunk_stride_bytes;
                    const uint8_t* q_ck[4] = {nullptr, nullptr, nullptr, nullptr};
                    for (size_t pl = 0u; pl < kPlanes; ++pl) {
                        q_ck[p0 + pl] = q_all[p0 + pl] + ck_off;
                    }
                    // Left half
                    for (uint32_t i = 0u; i < deg_l; ++i) {
                        Traits::scale_row(*ctx.kt, w_rows, i, q_ck, i, lay.pack_stride, g,
                                          w_scale_L[i], 0u, pack_w_cur);
                    }
                    if (!eval_half(left_tree, deg_l, use_rs_left)) {
                        return false;
                    }
                    for (uint32_t a = 0u; a < c0; ++a) {
                        Traits::scale_row(*ctx.kt, acc_out, a, cbuf, L_Y[a], lay.pack_stride, g,
                                          c_L[a], 0u, pack_w_cur);
                    }
                    // Right half
                    for (uint32_t i = 0u; i < deg_r; ++i) {
                        Traits::scale_row(*ctx.kt, w_rows, i, q_ck, deg_l + i, lay.pack_stride, g,
                                          w_scale_R[i], 0u, pack_w_cur);
                    }
                    if (!eval_half(right_tree, deg_r, use_rs_right)) {
                        return false;
                    }
                    for (uint32_t a = 0u; a < c0; ++a) {
                        Traits::mul_add_row(*ctx.kt, acc_out, a, cbuf, L_Y[a], lay.pack_stride, g,
                                            c_R[a], 0u, pack_w_cur);
                    }
                    // Write c0 recovered quotient rows back into q_all[ck, 0..c0-1].
                    for (size_t pl = 0u; pl < kPlanes; ++pl) {
                        uint8_t* const qbase = q_all[p0 + pl] + ck_off;
                        for (uint32_t a = 0u; a < c0; ++a) {
                            std::memcpy(qbase + static_cast<size_t>(a) * lay.pack_stride,
                                        acc_out[p0 + pl] + static_cast<size_t>(a) * lay.pack_stride,
                                        pack_w_cur);
                        }
                    }
                }
                return true;
            };

            if (run_par && lay.num_chunks > 1u) {
                const size_t nthr =
                    std::min<size_t>(lay.workers, static_cast<size_t>(lay.num_chunks));
                capped_par_for.run(nthr, [&](size_t cb, size_t ce) noexcept {
                    if (cb >= ce) return;
                    const size_t qq = static_cast<size_t>(lay.num_chunks) / nthr;
                    const size_t rr = static_cast<size_t>(lay.num_chunks) % nthr;
                    const uint32_t ckb = static_cast<uint32_t>(cb * qq + std::min(cb, rr));
                    const uint32_t cke = static_cast<uint32_t>(ce * qq + std::min(ce, rr));
                    if (!run_stage2(cb, ckb, cke)) {
                        worker_ok[cb] = 0u;
                    }
                });
                for (size_t wi = 0u; wi < nthr; ++wi) {
                    if (worker_ok[wi] == 0u) {
                        return false;
                    }
                }
            } else {
                if (!run_stage2(0u, 0u, lay.num_chunks)) {
                    return false;
                }
            }

            // Stage 3: Shifted b-point FFT on every missing source fiber a in [0, c0) -> store out!
            auto run_stage3 = [&](size_t wid, uint32_t fa_begin, uint32_t fa_end) noexcept {
                uint8_t* const wbase = worker_pool + wid * lay.per_worker_data;
                uint8_t* fbuf[4] = {nullptr, nullptr, nullptr, nullptr};
                for (size_t pl = 0u; pl < kPlanes; ++pl) {
                    fbuf[p0 + pl] = wbase + pl * lay.s13_plane_bytes;
                }
                const uint8_t* const cfbuf[4] = {fbuf[0], fbuf[1], fbuf[2], fbuf[3]};
                for (uint32_t fa = fa_begin; fa < fa_end; ++fa) {
                    for (uint32_t ell = 0u; ell < b; ++ell) {
                        const uint32_t ck = ell >> lay.pack_log;
                        const uint32_t sub = ell & (lay.pack_b - 1u);
                        const size_t q_off = static_cast<size_t>(ck) * chunk_stride_bytes +
                                             static_cast<size_t>(fa) * lay.pack_stride +
                                             static_cast<size_t>(sub) * w;
                        const size_t f_off = static_cast<size_t>(ell) * lay.f_stride;
                        for (size_t pl = 0u; pl < kPlanes; ++pl) {
                            std::memcpy(fbuf[p0 + pl] + f_off, q_all[p0 + pl] + q_off, w);
                        }
                    }
                    const uint32_t base_l = L_f[fa] << fiber_j;
                    Traits::fft(*ctx.kt, fbuf, lay.f_stride, g, fiber_j, Traits::omega(base_l), 0u,
                                w);
                    for (uint32_t o = 0u; o < b; ++o) {
                        store_out_tile<Traits>(ctx, ctx.out_src_ptrs[base_l + o], cfbuf, o,
                                               lay.f_stride, g, sb, w);
                    }
                }
            };

            if (run_par && c0 > 1u) {
                const size_t nthr = std::min<size_t>(lay.workers, static_cast<size_t>(c0));
                capped_par_for.run(nthr, [&](size_t cb, size_t ce) noexcept {
                    if (cb >= ce) return;
                    const size_t qq = static_cast<size_t>(c0) / nthr;
                    const size_t rr = static_cast<size_t>(c0) % nthr;
                    const uint32_t fab = static_cast<uint32_t>(cb * qq + std::min(cb, rr));
                    const uint32_t fae = static_cast<uint32_t>(ce * qq + std::min(ce, rr));
                    run_stage3(cb, fab, fae);
                });
            } else {
                run_stage3(0u, 0u, c0);
            }
        }
    }
    return true;
}

template <typename Traits>
[[nodiscard]] bool build_swap_ratio_weights(
    uint32_t K,
    uint32_t T,
    uint32_t log_t,
    uint32_t num_sys,
    uint32_t e0,
    const uint32_t* S0,
    const uint32_t* L0,
    const uint32_t* sel_coords,
    const BlockRange* dense_blocks,
    uint32_t num_dense_blocks,
    const uint32_t* sparse_indices,
    uint32_t k_s,
    bool want_reuse_r_tree,
    Workspace& out_ws,
    Workspace& tmp_ws,
    typename Traits::Elem*& out_sys_scale,
    typename Traits::Elem*& out_dense_rep_scale,
    typename Traits::Elem*& out_sparse_rep_scale,
    typename Traits::Elem*& out_inv_L_deriv,
    typename Traits::Elem*& out_post_scale,
    poly::SubproductTree<typename Traits::Elem>* out_reused_r_tree) noexcept {
    using Elem = typename Traits::Elem;
    const bool separate_ws = (&out_ws != &tmp_ws);
    const Workspace::Mark tmp_entry = tmp_ws.mark();
    auto fail = [&]() noexcept -> bool {
        if (separate_ws) {
            tmp_ws.rewind(tmp_entry);
        }
        return false;
    };

    Elem* const sys_scale = (num_sys > 0u) ? out_ws.alloc<Elem>(num_sys) : nullptr;
    Elem* const dense_rep_scale = out_ws.alloc<Elem>(e0);
    Elem* const sparse_rep_scale = (k_s > 0u) ? out_ws.alloc<Elem>(k_s) : nullptr;
    Elem* const inv_L_deriv = out_ws.alloc<Elem>(e0);
    Elem* const post_scale = out_ws.alloc<Elem>(e0);
    if ((num_sys > 0u && !sys_scale) ||
        !dense_rep_scale || (k_s > 0u && !sparse_rep_scale) || !inv_L_deriv || !post_scale) {
        return fail();
    }

    poly::SwapRatioLocators<Elem> loc{};
    if (!Traits::compute_swap_ratio_locators(
            T, L0, sel_coords, e0, loc, tmp_ws,
            (want_reuse_r_tree && !separate_ws) ? out_reused_r_tree : nullptr)) {
        return fail();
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

        for (uint32_t i = 0u; i < num_sys; ++i) {
            const uint32_t m = S0[i];
            const Elem num = loc.L_sys[m];
            const Elem den = loc.R_sys[m];
            sys_scale[i] = (num == 0u || den == 0u)
                               ? Elem{0u}
                               : exp_tbl[static_cast<uint32_t>(log_tbl[num]) + kMod -
                                         static_cast<uint32_t>(log_tbl[den])];
        }

        for (uint32_t d = 0u; d < num_dense_blocks; ++d) {
            const BlockRange db = dense_blocks[d];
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

        for (uint32_t j = 0u; j < k_s; ++j) {
            const uint32_t b = sparse_indices[j];
            const Elem lr = loc.L_rep[b];
            const Elem rd = loc.R_deriv_rep[b];
            const Elem st_r = Traits::eval_s_coord(log_t, sel_coords[b]);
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

        for (uint32_t a = 0u; a < e0; ++a) {
            const uint32_t l = L0[a];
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
        const bool l_in_gf16 = (T <= 65536u);
        const bool r_deriv_in_gf16 =
            (e0 > 0u) && ((sel_coords[0] >> 16u) == (sel_coords[e0 - 1u] >> 16u));
        const uint16_t* log16 = nullptr;
        const uint16_t* exp16 = nullptr;
        if (l_in_gf16 || r_deriv_in_gf16) {
            const auto& tbl16 = gf16_log_exp_tables();
            log16 = tbl16.log_table;
            exp16 = tbl16.exp_table;
        }

        Elem* const inv_R_deriv = tmp_ws.alloc<Elem>(e0);
        Elem* const tmp_in = tmp_ws.alloc<Elem>(std::max<uint32_t>(K, e0));
        Elem* const tmp_inv = tmp_ws.alloc<Elem>(std::max<uint32_t>(K, e0));
        if (!inv_R_deriv || !tmp_in || !tmp_inv) {
            return fail();
        }

        if (num_sys > 0u) {
            for (uint32_t i = 0u; i < num_sys; ++i) {
                tmp_in[i] = loc.R_sys[S0[i]];
            }
            Traits::batch_inv(tmp_in, tmp_inv, num_sys);
            if (l_in_gf16) {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    const uint32_t lv = loc.L_sys[S0[i]];
                    sys_scale[i] =
                        ((lv >> 16u) == 0u)
                            ? gf32_mul_gf16_tbl(tmp_inv[i], static_cast<uint16_t>(lv), log16, exp16)
                            : Traits::mul(lv, tmp_inv[i]);
                }
            } else {
                for (uint32_t i = 0u; i < num_sys; ++i) {
                    sys_scale[i] = Traits::mul(loc.L_sys[S0[i]], tmp_inv[i]);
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

        if (num_dense_blocks > 0u) {
            Elem* const cb_sq = tmp_ws.alloc<Elem>(num_dense_blocks);
            Elem* const inv_cb2 = tmp_ws.alloc<Elem>(num_dense_blocks);
            if (!cb_sq || !inv_cb2) {
                return fail();
            }
            for (uint32_t d = 0u; d < num_dense_blocks; ++d) {
                const Elem cb = Traits::eval_s_coord(log_t, dense_blocks[d].blk << log_t);
                cb_sq[d] = Traits::square(cb);
            }
            Traits::batch_inv(cb_sq, inv_cb2, num_dense_blocks);
            for (uint32_t d = 0u; d < num_dense_blocks; ++d) {
                const BlockRange db = dense_blocks[d];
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
                const uint32_t b = sparse_indices[j];
                tmp_in[j] = Traits::eval_s_coord(log_t, sel_coords[b]);
            }
            Traits::batch_inv(tmp_in, tmp_inv, k_s);
            for (uint32_t j = 0u; j < k_s; ++j) {
                const uint32_t b = sparse_indices[j];
                sparse_rep_scale[j] =
                    Traits::mul(Traits::mul(loc.L_rep[b], inv_R_deriv[b]), tmp_inv[j]);
            }
        }

        if (l_in_gf16) {
            for (uint32_t a = 0u; a < e0; ++a) {
                const uint32_t l = L0[a];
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
                tmp_in[a] = loc.L_sys[L0[a]];
            }
            Traits::batch_inv(tmp_in, inv_L_deriv, e0);
            for (uint32_t a = 0u; a < e0; ++a) {
                post_scale[a] = Traits::mul(loc.R_sys[L0[a]], inv_L_deriv[a]);
            }
        }
    }

    out_sys_scale = sys_scale;
    out_dense_rep_scale = dense_rep_scale;
    out_sparse_rep_scale = sparse_rep_scale;
    out_inv_L_deriv = inv_L_deriv;
    out_post_scale = post_scale;
    if (separate_ws) {
        tmp_ws.rewind(tmp_entry);
    }
    return true;
}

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
    const auto* const ps = static_cast<const PlanScalars<Elem>*>(ctx.plan_scalars);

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
            } else {
                const size_t soff = static_cast<size_t>(ctx.sel_slots[0]) * row_stride;
                fountain_pack_from_planes(ctx.st->pool_plane[0] + soff,
                                          ctx.st->pool_plane[1] + soff,
                                          ctx.st->pool_plane[2] + soff,
                                          ctx.st->pool_plane[3] + soff,
                                          S, S, ctx.out_src_ptrs[0]);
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
            if (w_slab > kCacheLineBytes) {
                w_slab = std::max<size_t>(kCacheLineBytes, (w_slab / 2u) & ~size_t{63u});
            } else if (dispatch_chunks > 1u) {
                dispatch_chunks = 1u;
                num_slabs = 1u;
                total_tasks = static_cast<size_t>(kEffGroups);
            } else {
                break;
            }
        }
        if (!fits) {
            return Status::WorkspaceTooSmall;
        }
        uint8_t* const pool =
            static_cast<uint8_t*>(ctx.scratch->alloc_bytes(all_bytes, kWorkspaceAlignment));
        if (pool == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        AdditiveRebasePlan complete_rebase{};
        bool use_complete_rebase = false;
        if (ps != nullptr && ctx.plan_kind == PlanScalarKind::CompleteBlock &&
            ps->complete_has_rebase) {
            complete_rebase = ps->complete_rebase;
            use_complete_rebase = true;
        } else if (want_complete_rebase &&
                   build_additive_rebase_plan(log_t, blk_epoch, complete_rebase, *ctx.scratch)) {
            use_complete_rebase = true;
        }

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
                                                  ctx.st->pool_plane, ctx.sel_slots[i],
                                                  row_stride, L, sb, w);
                        }
                    }
                    ctx.kt->ifft_gf16(make_slab2(g_lo, g_hi, w_slab), log_t, shift_b, 0u, w);
                    ctx.kt->fft_gf16(make_slab2(g_lo, g_hi, w_slab), log_t, uint16_t{0u}, 0u, w);
                    for (uint32_t i = 0u; i < T; ++i) {
                        store_dual_wire_gf16(ctx.out_src_ptrs[i], S, L,
                                             g_lo + static_cast<size_t>(i) * w_slab,
                                             g_hi + static_cast<size_t>(i) * w_slab, sb, w);
                    }
                } else if (tier32_dual) {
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
                            std::memcpy(g_lo + roff, ctx.st->pool_plane[0] + soff, w);
                            std::memcpy(g_hi + roff, ctx.st->pool_plane[1] + soff, w);
                            std::memcpy(g_lo + roff + w, ctx.st->pool_plane[2] + soff, w);
                            std::memcpy(g_hi + roff + w, ctx.st->pool_plane[3] + soff, w);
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
                        load_rep_tile<Traits>(ctx, lg, i, w_slab, i, g, sb, w);
                    }
                    Traits::ifft(*ctx.kt, lg, w_slab, g, log_t, shift_b, 0u, w);
                    Traits::fft(*ctx.kt, lg, w_slab, g, log_t, Elem{0u}, 0u, w);
                    for (uint32_t i = 0u; i < T; ++i) {
                        store_out_tile<Traits>(ctx, ctx.out_src_ptrs[i], lg, i, w_slab, g, sb, w);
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
        detail::fountain_diag_inc(detail::kDiagRegbFullFft);
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // R2-1A §5 Gate: Subspace-Fiber Quotient Interpolation for aligned V_j-coset
    //                burst traces (b = 2^j >= 4 dividing K; ~3 ns early-exit on
    //                uniform scattered / dense traces).
    // ------------------------------------------------------------------------
    if (ps == nullptr && !use_complete_block_fastpath &&
        ctx.cfg->dense_block_min_packets == 0u &&
        (ctx.num_dense_blocks == 0u || ctx.total_blocks >= 4u) &&
        K >= 16u && e0 >= 4u) {
        const uint32_t fiber_j = detect_max_aligned_fiber_log(
            K, log_t, ctx.S0, num_sys, ctx.sel_coords, e0);
        if (fiber_j >= 2u) {
            for (uint32_t j = fiber_j; j >= 2u; --j) {
                if (decode_subspace_fiber_quotient<Traits>(ctx, j)) {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                    detail::fountain_diag_inc(detail::kDiagFiberQuotient);
#endif
                    return Status::Ok;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Upgrade 2 Gate: Pure-Sparse High-Loss Midpoint Shortened-Lagrange +
    //                 Astra Root-Spectrum-Bypass (bypasses Swap-Ratio locators
    //                 and top-level size-T polynomial convolution!).
    // ------------------------------------------------------------------------
    bool midpoint_declined = false;
    if (ps != nullptr &&
        (ctx.plan_kind == PlanScalarKind::RaggedDyadic ||
         ctx.plan_kind == PlanScalarKind::Midpoint2Way)) {
        return decode_regime_c_root_bypass<Traits>(ctx) ? Status::Ok : Status::WorkspaceTooSmall;
    }
    if (ps == nullptr && ctx.num_dense_blocks == 0u && k_s == e0 &&
        k_s > ctx.cfg->sparse_direct_max_count && K >= 32u &&
        static_cast<uint64_t>(e0) * 100ull >=
            static_cast<uint64_t>(K) * static_cast<uint64_t>(kMidpointMinLossPct)) {
        if (decode_regime_c_root_bypass<Traits>(ctx)) {
            return Status::Ok;
        }
        midpoint_declined = true;
    }

    // ------------------------------------------------------------------------
    // Step 1: Compute full Swap-Ratio scalar locators (L_sys, L_rep, R_sys, R'_rep)
    //         and precompute scalar weights (or reuse immutable PlanScalars!).
    // ------------------------------------------------------------------------
    const bool use_plan_bc = (ps != nullptr && ctx.plan_kind == PlanScalarKind::SwapRatioBC);
    const bool want_reuse_r_tree =
        (!use_plan_bc && ctx.num_dense_blocks == 0u && k_s == e0 &&
         k_s > ctx.cfg->sparse_direct_max_count);
    poly::SubproductTree<Elem> reused_r_tree{};
    const Elem* sys_scale = nullptr;
    const Elem* dense_rep_scale = nullptr;
    const Elem* sparse_rep_scale = nullptr;
    const Elem* inv_L_deriv = nullptr;
    const Elem* post_scale = nullptr;

    if (use_plan_bc) {
        sys_scale = ps->sys_scale;
        dense_rep_scale = ps->dense_rep_scale;
        sparse_rep_scale = ps->sparse_rep_scale;
        inv_L_deriv = ps->inv_L_deriv;
        post_scale = ps->post_scale;
    } else {
        Elem* sys_mut = nullptr;
        Elem* dense_mut = nullptr;
        Elem* sparse_mut = nullptr;
        Elem* inv_l_mut = nullptr;
        Elem* post_mut = nullptr;
        if (!build_swap_ratio_weights<Traits>(
                K, T, log_t, num_sys, e0, ctx.S0, ctx.L0, ctx.sel_coords,
                ctx.dense_blocks, ctx.num_dense_blocks, ctx.sparse_indices, k_s,
                want_reuse_r_tree, *ctx.scratch, *ctx.scratch,
                sys_mut, dense_mut, sparse_mut, inv_l_mut, post_mut,
                want_reuse_r_tree ? &reused_r_tree : nullptr)) {
            return Status::WorkspaceTooSmall;
        }
        sys_scale = sys_mut;
        dense_rep_scale = dense_mut;
        sparse_rep_scale = sparse_mut;
        inv_L_deriv = inv_l_mut;
        post_scale = post_mut;
    }

    const bool has_poly_term = (num_sys > 0u) || (ctx.num_dense_blocks > 0u);
    const uint32_t mask_t = T - 1u;

    // Gate output-pruned fft_targets on 16-row leaf occupancy (<= 25% of leaves) AND e_0 * 4 < T,
    // shared identically with the cost estimator in choose_regime / partitioner.
    const bool use_fft_targets_regb =
        use_plan_bc ? ps->use_fft_targets_regb : should_use_fft_targets_regb(ctx.L0, e0, log_t);

    // Anchor-Epoch Basis Shift + Multi-Epoch Chained Rebase Plan (Tier32, T <= 65536):
    EpochPlan epoch_plan{};
    if constexpr (Traits::kTier == Tier::Tier32) {
        if (use_plan_bc) {
            epoch_plan = ps->epoch_plan;
        } else {
            epoch_plan = build_epoch_plan(ctx.dense_blocks, ctx.num_dense_blocks, ctx.sel_coords,
                                          log_t, T, ctx.S0, num_sys, ctx.L0, e0,
                                          use_fft_targets_regb, ctx.kt->isa);
        }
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
         detail::fountain_test_cauchy_matmul_cap() == 0u);
    if (compact_c1_allowed && has_poly_term && log_t > 0u && ctx.num_dense_blocks <= 16u) {
        Workspace::Scope compact_scope(*ctx.scratch);

        const size_t mask_bytes = static_cast<size_t>(ctx.num_dense_blocks) * T;
        const bool have_plan_masks =
            use_plan_bc && (ctx.num_dense_blocks == 0u || ps->dense_masks != nullptr);
        const bool masks_fit =
            have_plan_masks ||
            (ctx.num_dense_blocks == 0u) ||
            (mask_bytes <= (size_t{1u} << 20u) &&
             mask_bytes + size_t{4096u} <= ctx.scratch->remaining());

        const size_t one_full_slab_bytes = static_cast<size_t>(T) * row_stride * 4u;
        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
        constexpr bool kDualGf16 = (Traits::kTier == Tier::Tier16);
        constexpr uint32_t kEffGroups = kDualGf16 ? 1u : Traits::kPlaneGroups;
        constexpr size_t kPlanesPerGrp = static_cast<size_t>(tier_planes(Traits::kTier));
        const size_t total_width = kDualGf16 ? (size_t{2u} * L) : L;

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
            (row_stride <= kSparseMergeMaxTileBytes) &&
            (epoch_plan.num_qual_non_anchor == 0u) &&
            eff_wave_threads > 1u &&
            wave_group_slabs < eff_wave_threads &&
            ctx.num_dense_blocks >= 2u &&
            masks_fit &&
            ctx.scratch->remaining() >=
                mul_sat_u64(one_full_slab_bytes, 3ull) + size_t{4096u};

        // Wave C-4 (a63-2 P1-3): CCD-Local Collaborative 2D-Blocked Tier-32 Dense Path!
        // Placed before `prefer_block_wave` so D >= 2 at K = 65K, S = 1408 (e.g., 60%-75% loss)
        // also runs L3-resident (~32 MiB/CCD) instead of 300+ MiB full-slab block-wave thrashing.
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (masks_fit && log_t >= 15u && log_t <= 18u && ctx.parallel_for.enabled() &&
                !use_fft_targets_regb && k_s == 0u && ctx.num_dense_blocks >= 1u &&
                epoch_plan.anchor_shift_omega == 0u && epoch_plan.num_qual_non_anchor == 0u) {
                const uint32_t collab_threads =
                    effective_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/false);
                if (collab_threads >= 2u &&
                    try_tier32_collab_2d_dense(ctx, collab_threads, sys_scale, dense_rep_scale,
                                               post_scale)) {
                    return Status::Ok;
                }
            }
        }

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

            // R2-U4 Part 1: Size w_slab against ONE active transform buffer in CCD L3:
            //   - 1T: keep T <= 1024 at 512 KiB and 1024 < T < 8192 at 2 MiB (preserving exact
            //     w_slab = 256 B at K = 4096 per #1065 NO-GO #1), while raising T >= 8192 to 8 MiB
            //     so kDualGf16 at K = 16,384 uses w_slab = 256 B (16 MiB for g + y inside 32 MiB L3).
            //   - MT: for kDualGf16 at T >= 4096, split the L3 buffer budget (4 MiB at T = 4096,
            //     8 MiB at T >= 8192) across dispatch_chunks (min 512 KiB/worker) so aggregate
            //     g + y stays L3-safe across all concurrent workers.
            const size_t single_buf_budget =
                (dispatch_chunks <= 1u)
                    ? ((T <= 1024u)
                           ? (kDualGf16 ? size_t{512u * 1024u} : size_t{768u * 1024u})
                           : ((T >= 8192u)
                                  ? size_t{8u * 1024u * 1024u}
                                  : (kDualGf16 ? size_t{2048u * 1024u} : size_t{4u * 1024u * 1024u})))
                    : ((kDualGf16 && T >= 4096u)
                           ? std::max<size_t>(size_t{512u * 1024u},
                                              ((T >= 8192u) ? size_t{8u * 1024u * 1024u}
                                                            : size_t{4u * 1024u * 1024u}) /
                                                  dispatch_chunks)
                           : size_t{512u * 1024u});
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
            if (ctx.num_dense_blocks > 0u && !have_plan_masks) {
                meta_ok =
                    aligned_add_checked(
                        meta_bytes, static_cast<size_t>(ctx.num_dense_blocks) * sizeof(uint32_t)) &&
                    aligned_add_checked(
                        meta_bytes, static_cast<size_t>(ctx.num_dense_blocks) * sizeof(Elem)) &&
                    aligned_add_checked(meta_bytes, mask_bytes);
            }

            const bool have_plan_c1_mat =
                use_plan_bc && k_s > 0u && ps->c1_mat != nullptr;
            size_t c1_mat_elems = 0u;
            size_t c1_mat_bytes = 0u;
            size_t sp_omega_bytes = 0u;
            uint32_t c1_tile_rows = 0u;
            size_t c1_build_req = 0u;
            if (meta_ok && k_s > 0u && !have_plan_c1_mat) {
                meta_ok =
                    mul_checked(static_cast<size_t>(e0), static_cast<size_t>(k_s), c1_mat_elems) &&
                    mul_checked(c1_mat_elems, sizeof(Elem), c1_mat_bytes) &&
                    mul_checked(static_cast<size_t>(k_s), sizeof(Elem), sp_omega_bytes);
                if (meta_ok) {
                    c1_tile_rows = std::min<uint32_t>(
                        e0,
                        std::max<uint32_t>(1u, static_cast<uint32_t>(kMaxCauchyTileElems / k_s)));
                    const size_t rem_now = aligned_remaining_bytes(*ctx.scratch);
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

            const bool have_plan_chains =
                use_plan_bc && tier32_dual && compact_epoch_plan.active &&
                compact_epoch_plan.num_qual_non_anchor > 0u &&
                ps->num_chain_plans == compact_epoch_plan.num_qual_non_anchor;
            size_t chain_plans_bytes = 0u;
            if (tier32_dual && compact_epoch_plan.active &&
                compact_epoch_plan.num_qual_non_anchor > 0u && !have_plan_chains) {
                if (!mul_checked(static_cast<size_t>(compact_epoch_plan.num_qual_non_anchor),
                                 additive_rebase_plan_bytes(T), chain_plans_bytes)) {
                    demote_non_anchor_rebases(compact_epoch_plan);
                    chain_plans_bytes = 0u;
                }
            }

            struct CompactSlabLayout {
                size_t w_slab = 0u;
                bool use_fused_4b = false;
                size_t plane_stagger_bytes = 0u;
                size_t one_plane_stride = 0u;
                size_t worker_slab_bytes = 0u;
                size_t all_slabs_bytes = 0u;
                size_t one_sp_plane_bytes = 0u;
                size_t worker_sp_slab_bytes = 0u;
                size_t all_sp_slabs_bytes = 0u;
            };

            const bool fused_4b_eligible =
                kDualGf16 && log_t >= 9u && log_t <= 16u && !use_fft_targets && k_s == 0u &&
                ctx.num_dense_blocks >= 1u;

            auto try_compact_layout = [&](size_t cand_w,
                                          bool cand_fused_4b,
                                          size_t plane_stagger_bytes,
                                          size_t rem_avail,
                                          CompactSlabLayout& out) noexcept -> bool {
                CompactSlabLayout lay{};
                lay.w_slab = cand_w;
                lay.use_fused_4b = cand_fused_4b;
                lay.plane_stagger_bytes = plane_stagger_bytes;

                if (!mul_checked(static_cast<size_t>(T), cand_w, lay.one_plane_stride)) {
                    return false;
                }
                if (plane_stagger_bytes > 0u &&
                    !add_checked(lay.one_plane_stride, plane_stagger_bytes, lay.one_plane_stride)) {
                    return false;
                }

                size_t worker_slab_raw = 0u;
                if (!mul_checked(slabs_per_worker * kPlanesPerGrp, lay.one_plane_stride,
                                 worker_slab_raw) ||
                    worker_slab_raw >
                        std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                    return false;
                }

                if (k_s > 0u) {
                    size_t worker_sp_raw = 0u;
                    if (!mul_checked(static_cast<size_t>(k_s), cand_w, lay.one_sp_plane_bytes) ||
                        !mul_checked(kPlanesPerGrp, lay.one_sp_plane_bytes, worker_sp_raw) ||
                        worker_sp_raw >
                            std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                        return false;
                    }
                    lay.worker_sp_slab_bytes = align_up(worker_sp_raw, kWorkspaceAlignment);
                    if (!mul_checked(dispatch_chunks, lay.worker_sp_slab_bytes,
                                     lay.all_sp_slabs_bytes)) {
                        return false;
                    }
                }

                lay.worker_slab_bytes = align_up(worker_slab_raw, kWorkspaceAlignment);
                size_t req_total = 0u;
                if (!mul_checked(dispatch_chunks, lay.worker_slab_bytes, lay.all_slabs_bytes) ||
                    !aligned_add_checked(req_total, meta_bytes) ||
                    !aligned_add_checked(req_total, c1_mat_bytes) ||
                    !aligned_add_checked(req_total, lay.all_slabs_bytes) ||
                    !aligned_add_checked(req_total, lay.all_sp_slabs_bytes) ||
                    !aligned_add_checked(req_total, all_out_ptrs_bytes) ||
                    !aligned_add_checked(req_total, all_sp_ptrs_bytes) ||
                    !aligned_add_checked(req_total, chain_plans_bytes) ||
                    !aligned_add_checked(req_total, size_t{1024u}) ||
                    req_total > rem_avail || c1_build_req > rem_avail) {
                    return false;
                }
                out = lay;
                return true;
            };

            CompactSlabLayout compact_lay{};
            bool compact_fits = false;
            if (meta_ok) {
                const size_t rem_avail = aligned_remaining_bytes(*ctx.scratch);
                for (int pass = 0; pass < 2 && !compact_fits; ++pass) {
                    if (pass == 1) {
                        if (chain_plans_bytes == 0u) {
                            break;
                        }
                        demote_non_anchor_rebases(compact_epoch_plan);
                        chain_plans_bytes = 0u;
                    }
                    size_t cand_w = init_w_slab;
                    for (;;) {
                        // R2-U4 Part 2: Zero-copy 4-Boundary Fusion gate:
                        //   - Requires w_slab >= 128 B and single-plane >= 256 KiB (0 regressions
                        //     on S = 64 B or small L2-resident blocks).
                        //   - Prefers +192 B (3 cache lines) cross-plane stagger to break 4 KiB /
                        //     64 KiB / 4 MiB set-associative aliasing between g_lo/g_hi/y_lo/y_hi;
                        //     on tight custom workspaces falls back to 0 B stagger (still fused!)
                        //     and then unfused at the SAME w_slab before halving cand_w.
                        size_t plain_plane_b = 0u;
                        const bool plain_ok =
                            mul_checked(static_cast<size_t>(T), cand_w, plain_plane_b);
                        if (fused_4b_eligible && plain_ok && cand_w >= size_t{128u} &&
                            plain_plane_b >= size_t{256u * 1024u}) {
                            if (try_compact_layout(cand_w, /*cand_fused_4b=*/true,
                                                   /*plane_stagger_bytes=*/size_t{192u}, rem_avail,
                                                   compact_lay) ||
                                try_compact_layout(cand_w, /*cand_fused_4b=*/true,
                                                   /*plane_stagger_bytes=*/size_t{0u}, rem_avail,
                                                   compact_lay)) {
                                compact_fits = true;
                                break;
                            }
                        }
                        if (try_compact_layout(cand_w, /*cand_fused_4b=*/false,
                                               /*plane_stagger_bytes=*/size_t{0u}, rem_avail,
                                               compact_lay)) {
                            compact_fits = true;
                            break;
                        }
                        if (cand_w <= kCacheLineBytes) {
                            break;
                        }
                        cand_w = std::max<size_t>(kCacheLineBytes, (cand_w / 2u) & ~size_t{63u});
                    }
                }
            }
            const size_t w_slab = compact_lay.w_slab;
            const size_t one_plane_compact = compact_lay.one_plane_stride;
            const size_t worker_slab_bytes = compact_lay.worker_slab_bytes;
            const size_t all_slabs_bytes = compact_lay.all_slabs_bytes;
            const size_t one_sp_plane_bytes = compact_lay.one_sp_plane_bytes;
            const size_t worker_sp_slab_bytes = compact_lay.worker_sp_slab_bytes;
            const size_t all_sp_slabs_bytes = compact_lay.all_sp_slabs_bytes;

            if (compact_fits) {
                const uint8_t* dense_masks = nullptr;
                const uint32_t* dense_valid_counts = nullptr;
                const Elem* dense_shifts = nullptr;
                if (ctx.num_dense_blocks > 0u) {
                    if (have_plan_masks) {
                        dense_valid_counts = ps->dense_valid_counts;
                        dense_shifts = ps->dense_shifts;
                        dense_masks = ps->dense_masks;
                    } else {
                        uint32_t* const dvc_mut = ctx.scratch->alloc<uint32_t>(ctx.num_dense_blocks);
                        Elem* const ds_mut = ctx.scratch->alloc<Elem>(ctx.num_dense_blocks);
                        uint8_t* const dm_mut = ctx.scratch->alloc_zeroed<uint8_t>(mask_bytes);
                        if (!dvc_mut || !ds_mut || !dm_mut) {
                            return Status::WorkspaceTooSmall;
                        }
                        for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                            const BlockRange db = ctx.dense_blocks[d];
                            ds_mut[d] = Traits::omega(db.blk << log_t);
                            const uint32_t max_off =
                                ctx.sel_coords[db.start_idx + db.count - 1u] & mask_t;
                            dvc_mut[d] = max_off + 1u;
                            uint8_t* const mptr = dm_mut + static_cast<size_t>(d) * T;
                            for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                mptr[ctx.sel_coords[i] & mask_t] = 1u;
                            }
                        }
                        dense_valid_counts = dvc_mut;
                        dense_shifts = ds_mut;
                        dense_masks = dm_mut;
                    }
                }

                // Precompute row-major C1 Cauchy matrix [e0 * k_s] once via tiled batch_inv
                // (or reuse precomputed PlanScalars c1_mat!).
                const Elem* c1_mat = nullptr;
                if (k_s > 0u) {
                    if (have_plan_c1_mat) {
                        c1_mat = ps->c1_mat;
                    } else {
                        Elem* const c1_mat_mut = ctx.scratch->alloc<Elem>(c1_mat_elems);
                        if (!c1_mat_mut) {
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
                            Elem* const mbase = c1_mat_mut + static_cast<size_t>(r0) * k_s;
                            Traits::batch_inv(c1_denom, mbase, cur_elems);
                            for (uint32_t a = 0u; a < cur_r; ++a) {
                                Elem* const mrow = mbase + static_cast<size_t>(a) * k_s;
                                for (uint32_t j = 0u; j < k_s; ++j) {
                                    mrow[j] = Traits::mul(mrow[j], sparse_rep_scale[j]);
                                }
                            }
                        }
                        c1_mat = c1_mat_mut;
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
                        if (have_plan_chains) {
                            for (uint32_t q = 0u; q < compact_epoch_plan.num_qual_non_anchor; ++q) {
                                compact_chain_plans[q] = ps->chain_plans[q];
                            }
                        } else {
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
                }

                // [M1-PGO-3]: Precompute Tier-32 dual compact subtree-occupancy input IFFT
                // promotion once per block outside worker/slab loops (0 workspace bytes).
                bool t32_dual_block0_full_ifft = false;
                bool t32_dual_dense_full_ifft[16]{};
                if constexpr (Traits::kTier == Tier::Tier32) {
                    if (tier32_dual) {
                        const IsaLevel t32_isa = ctx.kt->isa;
                        if (num_sys > 0u) {
                            t32_dual_block0_full_ifft = should_promote_full_ifft_by_occupancy(
                                ctx.S0, num_sys, log_t, t32_isa);
                            detail::fountain_diag_inc(t32_dual_block0_full_ifft
                                                          ? detail::kDiagT32DualOccFull
                                                          : detail::kDiagT32DualOccPruned);
                        }
                        for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                            const BlockRange db = ctx.dense_blocks[d];
                            const uint32_t* const d_coords =
                                (db.count > 0u) ? (ctx.sel_coords + db.start_idx) : nullptr;
                            t32_dual_dense_full_ifft[d] = should_promote_full_ifft_by_occupancy(
                                d_coords, db.count, log_t, t32_isa);
                            detail::fountain_diag_inc(t32_dual_dense_full_ifft[d]
                                                          ? detail::kDiagT32DualOccFull
                                                          : detail::kDiagT32DualOccPruned);
                        }
                    }
                }

                // [M1-PGO-2]: Precompute R2-U4 B2/B3 upper GF(2^8) live-subblock masks,
                // valid_count = last_live + 1 (NEVER popcount), and structural upper-tree pair
                // occupancy (a[8+j]) once per dense block before run_b2 and worker/slab loops.
                struct Fused4BUpperPlan {
                    uint8_t live_mask[256];
                    uint32_t valid_count;
                    bool use_pruned;
                };
                Fused4BUpperPlan fused_upper[kDualGf16 ? 16u : 1u]{};
                if constexpr (kDualGf16) {
                    if (compact_lay.use_fused_4b) {
                        const uint32_t m_top = log_t - 8u;
                        const IsaLevel f4b_isa = ctx.kt->isa;
                        for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                            const BlockRange db = ctx.dense_blocks[d];
                            Fused4BUpperPlan& up = fused_upper[d];
                            if (db.count == 0u) {
                                up.valid_count = 0u;
                                up.use_pruned = false;
                                continue;
                            }
                            uint32_t last_live = 0u;
                            for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                const uint32_t sub = (ctx.sel_coords[i] & mask_t) >> 8u;
                                up.live_mask[sub] = 1u;
                                last_live = sub;
                            }
                            up.valid_count = last_live + 1u;
                            uint32_t a_sub[25]{};
                            count_aligned_subtrees(ctx.sel_coords + db.start_idx, db.count, mask_t,
                                                   log_t, a_sub);
                            up.use_pruned =
                                !promote_full_ifft_from_subtrees(a_sub, 8u, m_top, f4b_isa);
                            if (up.use_pruned) {
                                detail::fountain_diag_inc(detail::kDiagFused4BUpperPruned);
                            }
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
                                        const uint32_t pslot = ctx.st->src_slot[m];
                                        const size_t roff = static_cast<size_t>(m) * dual_stride;
                                        const size_t soff =
                                            static_cast<size_t>(pslot) * row_stride + sb;
                                        uint8_t* const d4[4] = {
                                            t_lo + roff, t_hi + roff,
                                            t_lo + roff + w, t_hi + roff + w,
                                        };
                                        const uint8_t* const s4[4] = {
                                            ctx.st->pool_plane[0] + soff,
                                            ctx.st->pool_plane[1] + soff,
                                            ctx.st->pool_plane[2] + soff,
                                            ctx.st->pool_plane[3] + soff,
                                        };
                                        ctx.kt->scale_gf32(d4, s4, sys_scale[i], w);
                                    }
                                }
                                const size_t two_w = size_t{2u} * w;
                                if (t32_dual_block0_full_ifft) {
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
                                            ctx.st->pool_plane[0] + soff,
                                            ctx.st->pool_plane[1] + soff,
                                            ctx.st->pool_plane[2] + soff,
                                            ctx.st->pool_plane[3] + soff,
                                        };
                                        ctx.kt->scale_gf32(d4, s4, dense_rep_scale[i], w);
                                    }
                                }
                                const size_t two_w = size_t{2u} * w;
                                const uint32_t sh = dense_shifts[d];
                                const uint32_t eff_sh =
                                    run_local_gf16 ? (sh & 0xFFFFu) : (sh ^ anchor_shift);
                                const bool run_gf16 = run_local_gf16 || ((eff_sh >> 16u) == 0u);
                                if (t32_dual_dense_full_ifft[d]) {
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
                                                            ctx.st->pool_plane[q] + soff, w);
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

                    if constexpr (kDualGf16) {
                        if (compact_lay.use_fused_4b) {
                            uint8_t* const g_lo = local_g[0];
                            uint8_t* const g_hi = local_g[1];
                            uint8_t* const y_lo = local_y[0];
                            uint8_t* const y_hi = local_y[1];
                            const uint32_t m_top = log_t - 8u;
                            const uint32_t M_top = uint32_t{1u} << m_top;
                            const uint32_t D = ctx.num_dense_blocks;
                            uint8_t* const gp[2] = {g_lo, g_hi};
                            uint8_t* const yp[2] = {y_lo, y_hi};

                            for (size_t sb = b0; sb < b1; sb += w_slab) {
                                const size_t w = std::min<size_t>(w_slab, b1 - sb);
                                const size_t cur_stride = align_up(w, kCacheLineBytes);
                                const size_t blk_data = size_t{256u} * cur_stride;
                                const bool has_tail_pad = (w < cur_stride);
                                const size_t pad_bytes = cur_stride - w;

                                // B1: Block 0 pre-scale + zeroing fused into bottom-8 ifft_gf16.
                                auto run_b1 = [&]() noexcept {
                                    uint32_t s0_cur = 0u;
                                    for (uint32_t b = 0u; b < M_top; ++b) {
                                        const uint32_t base = b << 8u;
                                        const uint32_t end = base + 256u;
                                        const uint32_t s_start = s0_cur;
                                        while (s0_cur < num_sys && ctx.S0[s0_cur] < end) {
                                            ++s0_cur;
                                        }
                                        const uint32_t cnt = s0_cur - s_start;
                                        uint8_t* const glo =
                                            g_lo + static_cast<size_t>(b) * blk_data;
                                        uint8_t* const ghi =
                                            g_hi + static_cast<size_t>(b) * blk_data;
                                        if (cnt == 0u) {
                                            std::memset(glo, 0, blk_data);
                                            std::memset(ghi, 0, blk_data);
                                            continue;
                                        }
                                        if (ctx.direct_wire) {
                                            for (uint32_t i = s_start; i < s0_cur; ++i) {
                                                const uint32_t m_idx = ctx.S0[i];
                                                const size_t roff =
                                                    static_cast<size_t>(m_idx - base) * cur_stride;
                                                load_scale_dual_wire_gf16(
                                                    *ctx.kt, glo + roff, ghi + roff,
                                                    ctx.src_wire_ptrs[m_idx], S, L, sb, w,
                                                    sys_scale[i]);
                                                if (has_tail_pad) {
                                                    std::memset(glo + roff + w, 0, pad_bytes);
                                                    std::memset(ghi + roff + w, 0, pad_bytes);
                                                }
                                            }
                                        } else {
                                            for (uint32_t i = s_start; i < s0_cur; ++i) {
                                                const uint32_t m_idx = ctx.S0[i];
                                                const size_t roff =
                                                    static_cast<size_t>(m_idx - base) * cur_stride;
                                                load_scale_dual_staged_gf16(
                                                    *ctx.kt, glo + roff, ghi + roff,
                                                    ctx.st->pool_plane, ctx.st->src_slot[m_idx],
                                                    row_stride, L, sb, w, sys_scale[i]);
                                                if (has_tail_pad) {
                                                    std::memset(glo + roff + w, 0, pad_bytes);
                                                    std::memset(ghi + roff + w, 0, pad_bytes);
                                                }
                                            }
                                        }
                                        const uint16_t sub_sh =
                                            omega16(static_cast<uint16_t>(base));
                                        if (cnt < 64u) {
                                            const uint32_t local_vc =
                                                (ctx.S0[s0_cur - 1u] & 255u) + 1u;
                                            ctx.kt->ifft_pruned_gf16(
                                                make_slab2(glo, ghi, cur_stride), 8u, sub_sh,
                                                local_vc, ctx.st->src_present + base, 0u,
                                                cur_stride);
                                        } else {
                                            if (cnt < 256u) {
                                                uint32_t si = s_start;
                                                for (uint32_t r = 0u; r < 256u; ++r) {
                                                    if (si < s0_cur &&
                                                        (ctx.S0[si] & 255u) == r) {
                                                        ++si;
                                                    } else {
                                                        const size_t roff =
                                                            static_cast<size_t>(r) * cur_stride;
                                                        std::memset(glo + roff, 0, cur_stride);
                                                        std::memset(ghi + roff, 0, cur_stride);
                                                    }
                                                }
                                            }
                                            ctx.kt->ifft_gf16(make_slab2(glo, ghi, cur_stride), 8u,
                                                              sub_sh, 0u, cur_stride);
                                        }
                                    }
                                };

                                // B2: Dense repair block pre-scale + zeroing fused into bottom-8
                                // ifft_gf16 (skips empty-subblock memset when B3 commits to pruned
                                // upper GF(2^8) IFFT).
                                auto run_b2 = [&](uint32_t d, uint8_t* tgt_lo,
                                                  uint8_t* tgt_hi) noexcept {
                                    const BlockRange db = ctx.dense_blocks[d];
                                    const uint32_t db_end = db.start_idx + db.count;
                                    const uint8_t* const mptr =
                                        dense_masks + static_cast<size_t>(d) * T;
                                    const uint16_t sh_d = dense_shifts[d];
                                    const bool skip_empty_zero = fused_upper[d].use_pruned;
                                    uint32_t i_cur = db.start_idx;
                                    for (uint32_t b = 0u; b < M_top; ++b) {
                                        const uint32_t base = b << 8u;
                                        const uint32_t end = base + 256u;
                                        const uint32_t i_start = i_cur;
                                        while (i_cur < db_end &&
                                               (ctx.sel_coords[i_cur] & mask_t) < end) {
                                            ++i_cur;
                                        }
                                        const uint32_t cnt = i_cur - i_start;
                                        uint8_t* const tlo =
                                            tgt_lo + static_cast<size_t>(b) * blk_data;
                                        uint8_t* const thi =
                                            tgt_hi + static_cast<size_t>(b) * blk_data;
                                        if (cnt == 0u) {
                                            if (!skip_empty_zero) {
                                                std::memset(tlo, 0, blk_data);
                                                std::memset(thi, 0, blk_data);
                                            }
                                            continue;
                                        }
                                        if (ctx.direct_wire) {
                                            for (uint32_t i = i_start; i < i_cur; ++i) {
                                                const uint32_t slot = ctx.sel_slots[i];
                                                const size_t roff =
                                                    static_cast<size_t>(ctx.sel_coords[i] & 255u) *
                                                    cur_stride;
                                                load_scale_dual_wire_gf16(
                                                    *ctx.kt, tlo + roff, thi + roff,
                                                    ctx.rep_wire_ptrs[slot],
                                                    ctx.rep_wire_lens[slot], L, sb, w,
                                                    dense_rep_scale[i]);
                                                if (has_tail_pad) {
                                                    std::memset(tlo + roff + w, 0, pad_bytes);
                                                    std::memset(thi + roff + w, 0, pad_bytes);
                                                }
                                            }
                                        } else {
                                            for (uint32_t i = i_start; i < i_cur; ++i) {
                                                const size_t roff =
                                                    static_cast<size_t>(ctx.sel_coords[i] & 255u) *
                                                    cur_stride;
                                                load_scale_dual_staged_gf16(
                                                    *ctx.kt, tlo + roff, thi + roff,
                                                    ctx.st->pool_plane, ctx.sel_slots[i],
                                                    row_stride, L, sb, w, dense_rep_scale[i]);
                                                if (has_tail_pad) {
                                                    std::memset(tlo + roff + w, 0, pad_bytes);
                                                    std::memset(thi + roff + w, 0, pad_bytes);
                                                }
                                            }
                                        }
                                        const uint16_t sub_sh = static_cast<uint16_t>(
                                            sh_d ^ omega16(static_cast<uint16_t>(base)));
                                        if (cnt < 64u) {
                                            const uint32_t local_vc =
                                                (ctx.sel_coords[i_cur - 1u] & 255u) + 1u;
                                            ctx.kt->ifft_pruned_gf16(
                                                make_slab2(tlo, thi, cur_stride), 8u, sub_sh,
                                                local_vc, mptr + base, 0u, cur_stride);
                                        } else {
                                            if (cnt < 256u) {
                                                uint32_t ii = i_start;
                                                for (uint32_t r = 0u; r < 256u; ++r) {
                                                    if (ii < i_cur &&
                                                        (ctx.sel_coords[ii] & 255u) == r) {
                                                        ++ii;
                                                    } else {
                                                        const size_t roff =
                                                            static_cast<size_t>(r) * cur_stride;
                                                        std::memset(tlo + roff, 0, cur_stride);
                                                        std::memset(thi + roff, 0, cur_stride);
                                                    }
                                                }
                                            }
                                            ctx.kt->ifft_gf16(make_slab2(tlo, thi, cur_stride), 8u,
                                                              sub_sh, 0u, cur_stride);
                                        }
                                    }
                                };

                                // B3: L2-hot top pure-GF(2^8) fusion (<= 256 KiB active across
                                // g + y slices per chunk).
                                size_t ch_a = size_t{131072u} / static_cast<size_t>(M_top);
                                if (ch_a < size_t{512u}) {
                                    ch_a = size_t{512u};
                                }
                                if (ch_a > size_t{16384u}) {
                                    ch_a = size_t{16384u};
                                }
                                if (ch_a > blk_data) {
                                    ch_a = blk_data;
                                }

                                if (num_sys > 0u) {
                                    run_b1();
                                    for (uint32_t q = 0u; q < 2u; ++q) {
                                        ctx.kt->ifft_gf8(gp[q], blk_data, m_top, uint8_t{0u}, 0u,
                                                         blk_data);
                                        ctx.kt->deriv_novel_plane(gp[q], cur_stride, T, 0u,
                                                                  cur_stride);
                                    }
                                }
                                for (uint32_t d = 0u; d < D; ++d) {
                                    const bool first_dir = (num_sys == 0u && d == 0u);
                                    const bool is_last = (d + 1u == D);
                                    const Fused4BUpperPlan& up = fused_upper[d];
                                    run_b2(d, first_dir ? g_lo : y_lo, first_dir ? g_hi : y_hi);
                                    const uint8_t s8_d =
                                        static_cast<uint8_t>(eval_s_gf16(8u, dense_shifts[d]));
                                    for (uint32_t q = 0u; q < 2u; ++q) {
                                        for (size_t c0 = 0u; c0 < blk_data; c0 += ch_a) {
                                            const size_t len =
                                                std::min<size_t>(ch_a, blk_data - c0);
                                            if (first_dir) {
                                                if (up.use_pruned) {
                                                    ctx.kt->ifft_pruned_gf8(
                                                        gp[q], blk_data, m_top, s8_d,
                                                        up.valid_count, up.live_mask, c0,
                                                        c0 + len);
                                                } else {
                                                    ctx.kt->ifft_gf8(gp[q], blk_data, m_top, s8_d,
                                                                     c0, c0 + len);
                                                }
                                                if (is_last) {
                                                    ctx.kt->fft_gf8(gp[q], blk_data, m_top,
                                                                    uint8_t{0u}, c0, c0 + len);
                                                }
                                            } else {
                                                if (up.use_pruned) {
                                                    ctx.kt->ifft_pruned_gf8(
                                                        yp[q], blk_data, m_top, s8_d,
                                                        up.valid_count, up.live_mask, c0,
                                                        c0 + len);
                                                } else {
                                                    ctx.kt->ifft_gf8(yp[q], blk_data, m_top, s8_d,
                                                                     c0, c0 + len);
                                                }
                                                for (uint32_t b = 0u; b < M_top; ++b) {
                                                    ctx.kt->xor_buf(
                                                        gp[q] + static_cast<size_t>(b) * blk_data +
                                                            c0,
                                                        yp[q] + static_cast<size_t>(b) * blk_data +
                                                            c0,
                                                        len);
                                                }
                                                if (is_last) {
                                                    ctx.kt->fft_gf8(gp[q], blk_data, m_top,
                                                                    uint8_t{0u}, c0, c0 + len);
                                                }
                                            }
                                        }
                                    }
                                }

                                // B4: Per-256-row L2-hot output bottom-8 fft_gf16 + post-scale +
                                // scatter (skips empty L_0 subblocks cleanly).
                                uint32_t l0_cur = 0u;
                                for (uint32_t b = 0u; b < M_top; ++b) {
                                    const uint32_t base = b << 8u;
                                    const uint32_t end = base + 256u;
                                    const uint32_t l_start = l0_cur;
                                    while (l0_cur < e0 && ctx.L0[l0_cur] < end) {
                                        ++l0_cur;
                                    }
                                    if (l_start == l0_cur) {
                                        continue;
                                    }
                                    uint8_t* const glo =
                                        g_lo + static_cast<size_t>(b) * blk_data;
                                    uint8_t* const ghi =
                                        g_hi + static_cast<size_t>(b) * blk_data;
                                    ctx.kt->fft_gf16(make_slab2(glo, ghi, cur_stride), 8u,
                                                     omega16(static_cast<uint16_t>(base)), 0u, w);
                                    for (uint32_t a = l_start; a < l0_cur; ++a) {
                                        const uint32_t l = ctx.L0[a];
                                        const size_t soff =
                                            static_cast<size_t>(l & 255u) * cur_stride;
                                        store_scale_dual_wire_gf16(
                                            *ctx.kt, ctx.out_src_ptrs[l], S, L, glo + soff,
                                            ghi + soff, sb, w, post_scale[a]);
                                    }
                                }
                            }
                            return;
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
                                        load_scale_dual_staged_gf16(
                                            *ctx.kt, g_lo + roff, g_hi + roff, ctx.st->pool_plane,
                                            ctx.st->src_slot[m], row_stride, L, sb, w,
                                            sys_scale[i]);
                                    }
                                }
                            } else {
                                for (uint32_t i = 0u; i < num_sys; ++i) {
                                    const uint32_t m = ctx.S0[i];
                                    load_scale_src_tile<Traits>(ctx, local_g, m, w_slab, m, g, sb,
                                                                w, sys_scale[i]);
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
                                                                    ctx.st->pool_plane,
                                                                    ctx.sel_slots[i], row_stride, L,
                                                                    sb, w, dense_rep_scale[i]);
                                    }
                                }
                            } else {
                                for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                                    const uint32_t off = ctx.sel_coords[i] & mask_t;
                                    load_scale_rep_tile<Traits>(ctx, target, off, w_slab, i, g, sb,
                                                                w, dense_rep_scale[i]);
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
                                                              ctx.st->pool_plane, slot, row_stride,
                                                              L, sb, w);
                                    }
                                }
                            } else {
                                for (uint32_t j = 0u; j < k_s; ++j) {
                                    load_rep_tile<Traits>(ctx, local_sp, j, w_slab,
                                                          ctx.sparse_indices[j], g, sb, w);
                                }
                            }
                            Traits::matmul(*ctx.kt, local_out_ptrs, e0, local_sp_ptrs, k_s, c1_mat,
                                           g, 0u, w, /*accumulate=*/true);
                        }

                        if constexpr (kDualGf16) {
                            const uint8_t* const s_lo = out_src_slab[0];
                            const uint8_t* const s_hi = out_src_slab[1];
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
                                store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], out_src_slab,
                                                             src_row, w_slab, g, sb, w,
                                                             post_scale[a]);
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
                detail::fountain_diag_set(detail::kDiagLastCompactWSlab,
                                          static_cast<uint64_t>(w_slab));
                detail::fountain_diag_set(detail::kDiagLastCompactPlaneStagger,
                                          static_cast<uint64_t>(compact_lay.plane_stagger_bytes));
                detail::fountain_diag_set(detail::kDiagLastCompactChunks,
                                          static_cast<uint64_t>(dispatch_chunks));
                if (compact_lay.use_fused_4b) {
                    detail::fountain_diag_inc(detail::kDiagRegbFused4B);
                }
                detail::fountain_diag_inc(use_fft_targets ? detail::kDiagRegbFftTargets
                                                          : detail::kDiagRegbFullFft);
                return Status::Ok;
            }
        }
    }

    // Non-compact path: narrow-row block wave (for S <= 256 B multi-block parallelism) OR
    // zero-copy vertical <= 256 B column-slab streaming (Pure C2, Hybrid B+C1/C2, >16 dense
    // blocks, T == 1). Zero full-width two_slabs and zero materialize_borrowed_planes()!
    // Diagnostics are incremented strictly at each sub-path's actual success exit.

    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    constexpr size_t kPlanes = static_cast<size_t>(tier_planes(Traits::kTier));
    static_assert(kWorkspaceAlignment % sizeof(uint8_t*) == 0u,
                  "Workspace alignment must be a multiple of pointer size");
    constexpr size_t kPtrsPerLine =
        std::max<size_t>(size_t{1u}, kWorkspaceAlignment / sizeof(uint8_t*));

    // Prebuild read-only dense block metadata & Tier-32 multi-epoch chained rebase plans.
    const uint8_t* dense_masks = nullptr;
    const uint32_t* dense_valid_counts = nullptr;
    const Elem* dense_shifts = nullptr;
    if (has_poly_term && ctx.num_dense_blocks > 0u) {
        if (use_plan_bc && ps->dense_valid_counts != nullptr && ps->dense_shifts != nullptr) {
            dense_valid_counts = ps->dense_valid_counts;
            dense_shifts = ps->dense_shifts;
            dense_masks = ps->dense_masks;
        } else {
            uint32_t* const dvc_mut = ctx.scratch->alloc<uint32_t>(ctx.num_dense_blocks);
            Elem* const ds_mut = ctx.scratch->alloc<Elem>(ctx.num_dense_blocks);
            if (!dvc_mut || !ds_mut) {
                return Status::WorkspaceTooSmall;
            }
            uint8_t* dm_mut = nullptr;
            const size_t mask_bytes = static_cast<size_t>(ctx.num_dense_blocks) * T;
            if (ctx.num_dense_blocks <= 16u &&
                mask_bytes <= (size_t{1u} << 20u) &&
                mask_bytes + size_t{4096u} <= ctx.scratch->remaining()) {
                dm_mut = ctx.scratch->alloc_zeroed<uint8_t>(mask_bytes);
            }
            for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                const BlockRange db = ctx.dense_blocks[d];
                ds_mut[d] = Traits::omega(db.blk << log_t);
                const uint32_t max_off = ctx.sel_coords[db.start_idx + db.count - 1u] & mask_t;
                dvc_mut[d] = max_off + 1u;
                if (dm_mut != nullptr) {
                    uint8_t* const mptr = dm_mut + static_cast<size_t>(d) * T;
                    for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                        mptr[ctx.sel_coords[i] & mask_t] = 1u;
                    }
                }
            }
            dense_valid_counts = dvc_mut;
            dense_shifts = ds_mut;
            dense_masks = dm_mut;
        }
    }

    EpochPlan full_epoch_plan = epoch_plan;
    AdditiveRebasePlan full_chain_plans[kMaxEpochRuns]{};
    if constexpr (Traits::kTier == Tier::Tier32) {
        if (has_poly_term && full_epoch_plan.active && full_epoch_plan.num_qual_non_anchor > 0u) {
            if (use_plan_bc && ps->num_chain_plans == full_epoch_plan.num_qual_non_anchor) {
                for (uint32_t q = 0u; q < full_epoch_plan.num_qual_non_anchor; ++q) {
                    full_chain_plans[q] = ps->chain_plans[q];
                }
            } else {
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
    }
    const Elem anchor_shift_elem = static_cast<Elem>(full_epoch_plan.anchor_shift_omega);

    // ------------------------------------------------------------------------
    // Sub-path 1: Narrow-row multi-block wave (S <= 256 B / row_stride <= 256 B)
    //   Parallelizes across (dense_block, plane_group, byte_slab) with bounded storage.
    // ------------------------------------------------------------------------
    if (has_poly_term && k_s == 0u && row_stride <= kSparseMergeMaxTileBytes &&
        ctx.num_dense_blocks >= 2u && dense_masks != nullptr &&
        full_epoch_plan.num_qual_non_anchor == 0u) {
        const size_t one_slab_bytes = static_cast<size_t>(T) * row_stride * size_t{4u};
        const size_t g_out_slab_bytes = static_cast<size_t>(e0) * row_stride * size_t{4u};
        const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
        const uint64_t est_work = mul_sat_u64(
            mul_sat_u64(static_cast<uint64_t>(static_cast<size_t>(num_sys > 0u ? 1u : 0u) +
                                              ctx.num_dense_blocks),
                        static_cast<uint64_t>(T)),
            mul_sat_u64(static_cast<uint64_t>(L),
                        mul_sat_u64(4ull, static_cast<uint64_t>(std::max<uint32_t>(1u, log_t)))));
        const uint32_t eff_block_threads =
            effective_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/false);
        const uint32_t target_slabs =
            (eff_block_threads > 1u) ? std::max<uint32_t>(1u, eff_block_threads / kGroups) : 1u;
        const size_t num_slabs = compute_slab_count(L, min_slab, target_slabs);
        const size_t num_group_slabs = static_cast<size_t>(kGroups) * num_slabs;
        const size_t wave_need = one_slab_bytes * size_t{3u} + g_out_slab_bytes + size_t{4096u};

        if (eff_block_threads > 1u && num_group_slabs < eff_block_threads &&
            ctx.scratch->remaining() >= wave_need) {
            Workspace::Scope wave_scope(*ctx.scratch);
            uint8_t* g_slab[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* y_slab[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t* g_out_slab[4] = {nullptr, nullptr, nullptr, nullptr};
            if (alloc_4plane_slab(*ctx.scratch, T, row_stride, g_slab) &&
                alloc_4plane_slab(*ctx.scratch, T, row_stride, y_slab) &&
                alloc_4plane_slab(*ctx.scratch, e0, row_stride, g_out_slab)) {
                uint8_t** G_out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                bool ptrs_ok = true;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    G_out_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
                    if (!G_out_ptrs[q]) {
                        ptrs_ok = false;
                        break;
                    }
                    for (uint32_t a = 0u; a < e0; ++a) {
                        G_out_ptrs[q][a] = g_out_slab[q] + static_cast<size_t>(a) * row_stride;
                    }
                }
                if (ptrs_ok) {
                    auto run_wave_block0 = [&](uint8_t* const target_slab[4], uint32_t g,
                                               size_t b0, size_t b1) noexcept {
                        const size_t w = b1 - b0;
                        uint8_t* sub[4] = {nullptr, nullptr, nullptr, nullptr};
                        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
                        for (size_t q = 0u; q < kPlanes; ++q) {
                            sub[p0 + q] = target_slab[p0 + q] + b0;
                        }
                        for (uint32_t i = 0u; i < num_sys; ++i) {
                            const uint32_t m = ctx.S0[i];
                            load_scale_src_tile<Traits>(ctx, sub, m, row_stride, m, g, b0, w,
                                                        sys_scale[i]);
                        }
                        if (log_t > 0u) {
                            if (num_sys * 4u >= T) {
                                for (uint32_t a = 0u; a < e0; ++a) {
                                    Traits::zero_row(target_slab, ctx.L0[a], row_stride, g, b0, b1);
                                }
                                for (uint32_t r = K; r < T; ++r) {
                                    Traits::zero_row(target_slab, r, row_stride, g, b0, b1);
                                }
                                Traits::ifft(*ctx.kt, target_slab, row_stride, g, log_t,
                                             anchor_shift_elem, b0, b1);
                            } else {
                                Traits::ifft_pruned(*ctx.kt, target_slab, row_stride, g, log_t,
                                                    anchor_shift_elem, K, ctx.st->src_present, b0,
                                                    b1);
                            }
                        }
                        Traits::deriv_novel(*ctx.kt, target_slab, row_stride, g, T, b0, b1);
                    };

                    auto run_wave_dense = [&](uint32_t d, const uint8_t* blk_mask,
                                              uint8_t* const target_slab[4], uint32_t g,
                                              size_t b0, size_t b1) noexcept {
                        const BlockRange db = ctx.dense_blocks[d];
                        const size_t w = b1 - b0;
                        uint8_t* sub[4] = {nullptr, nullptr, nullptr, nullptr};
                        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
                        for (size_t q = 0u; q < kPlanes; ++q) {
                            sub[p0 + q] = target_slab[p0 + q] + b0;
                        }
                        for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                            const uint32_t off = ctx.sel_coords[i] & mask_t;
                            load_scale_rep_tile<Traits>(ctx, sub, off, row_stride, i, g, b0, w,
                                                        dense_rep_scale[i]);
                        }
                        if (log_t > 0u) {
                            const Elem eff_shift =
                                static_cast<Elem>(dense_shifts[d] ^ anchor_shift_elem);
                            if (db.count * 4u >= T) {
                                if (db.count < T) {
                                    for (uint32_t r = 0u; r < T; ++r) {
                                        if (blk_mask[r] == 0u) {
                                            Traits::zero_row(target_slab, r, row_stride, g, b0, b1);
                                        }
                                    }
                                }
                                Traits::ifft(*ctx.kt, target_slab, row_stride, g, log_t, eff_shift,
                                             b0, b1);
                            } else {
                                Traits::ifft_pruned(*ctx.kt, target_slab, row_stride, g, log_t,
                                                    eff_shift, dense_valid_counts[d], blk_mask, b0,
                                                    b1);
                            }
                        }
                    };

                    if (num_sys > 0u) {
                        dispatch_plane_slabs_width<Traits>(
                            ctx, L, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                                run_wave_block0(g_slab, g, b0, b1);
                            });
                    } else {
                        dispatch_plane_slabs_width<Traits>(
                            ctx, L, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                                for (uint32_t r = 0u; r < T; ++r) {
                                    Traits::zero_row(g_slab, r, row_stride, g, b0, b1);
                                }
                            });
                    }

                    const size_t extra_possible =
                        (ctx.scratch->remaining() > size_t{4096u})
                            ? ((ctx.scratch->remaining() - size_t{4096u}) / one_slab_bytes)
                            : size_t{0u};
                    const uint32_t wave_cap = static_cast<uint32_t>(std::min<size_t>(
                        ctx.num_dense_blocks,
                        std::min<size_t>(static_cast<size_t>(eff_block_threads),
                                         size_t{1u} + extra_possible)));
                    uint8_t* (*wave_slabs)[4] = ctx.scratch->alloc<uint8_t*[4]>(wave_cap);
                    if (wave_slabs != nullptr) {
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            wave_slabs[0][q] = y_slab[q];
                        }
                        uint32_t actual_wave = 1u;
                        for (uint32_t wi = 1u; wi < wave_cap; ++wi) {
                            if (!alloc_4plane_slab(*ctx.scratch, T, row_stride, wave_slabs[wi])) {
                                break;
                            }
                            ++actual_wave;
                        }
                        for (uint32_t d0 = 0u; d0 < ctx.num_dense_blocks; d0 += actual_wave) {
                            const uint32_t cur_w =
                                std::min<uint32_t>(actual_wave, ctx.num_dense_blocks - d0);
                            const size_t total_wave_tasks =
                                static_cast<size_t>(cur_w) * num_group_slabs;
                            const size_t wave_chunks = std::min<size_t>(
                                total_wave_tasks, static_cast<size_t>(eff_block_threads));
                            ctx.parallel_for.run(
                                wave_chunks, [&](size_t cb, size_t ce) noexcept {
                                    const size_t q = total_wave_tasks / wave_chunks;
                                    const size_t r = total_wave_tasks % wave_chunks;
                                    const size_t tb = cb * q + std::min(cb, r);
                                    const size_t te = ce * q + std::min(ce, r);
                                    for (size_t task = tb; task < te; ++task) {
                                        const uint32_t wi =
                                            static_cast<uint32_t>(task / num_group_slabs);
                                        const size_t gs = task % num_group_slabs;
                                        const uint32_t g = static_cast<uint32_t>(gs / num_slabs);
                                        const size_t s = gs % num_slabs;
                                        size_t b0 = 0u, b1 = 0u;
                                        compute_slab_bounds(L, num_slabs, s, b0, b1);
                                        if (b0 < b1) {
                                            const uint32_t d = d0 + wi;
                                            run_wave_dense(d,
                                                           dense_masks + static_cast<size_t>(d) * T,
                                                           wave_slabs[wi], g, b0, b1);
                                        }
                                    }
                                });
                            dispatch_plane_slabs_width<Traits>(
                                ctx, L, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                                    for (uint32_t wi = 0u; wi < cur_w; ++wi) {
                                        for (uint32_t r = 0u; r < T; ++r) {
                                            Traits::xor_row(*ctx.kt, g_slab, r, wave_slabs[wi], r,
                                                            row_stride, g, b0, b1);
                                        }
                                    }
                                });
                        }
                        dispatch_plane_slabs_width<Traits>(
                            ctx, L, est_work, [&](uint32_t g, size_t b0, size_t b1) noexcept {
                                const size_t w = b1 - b0;
                                if (use_fft_targets_regb || log_t == 0u) {
                                    Traits::fft_targets(*ctx.kt, g_slab, g_slab, row_stride, g,
                                                        log_t, anchor_shift_elem, ctx.L0, e0,
                                                        G_out_ptrs, b0, b1);
                                    const uint8_t* sub_out[4] = {
                                        g_out_slab[0] + b0, g_out_slab[1] + b0,
                                        g_out_slab[2] + b0, g_out_slab[3] + b0,
                                    };
                                    for (uint32_t a = 0u; a < e0; ++a) {
                                        store_scale_out_tile<Traits>(
                                            ctx, ctx.out_src_ptrs[ctx.L0[a]], sub_out, a,
                                            row_stride, g, b0, w, post_scale[a]);
                                    }
                                } else {
                                    Traits::fft(*ctx.kt, g_slab, row_stride, g, log_t,
                                                anchor_shift_elem, b0, b1);
                                    const uint8_t* sub_g[4] = {
                                        g_slab[0] + b0, g_slab[1] + b0,
                                        g_slab[2] + b0, g_slab[3] + b0,
                                    };
                                    for (uint32_t a = 0u; a < e0; ++a) {
                                        const uint32_t l = ctx.L0[a];
                                        store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l],
                                                                     sub_g, l, row_stride, g, b0, w,
                                                                     post_scale[a]);
                                    }
                                }
                            });
                        detail::fountain_diag_inc(detail::kDiagRegbFullStride);
                        detail::fountain_diag_inc(detail::kDiagRegbBlockWave);
                        if (has_poly_term && log_t > 0u) {
                            detail::fountain_diag_inc(use_fft_targets_regb
                                                          ? detail::kDiagRegbFftTargets
                                                          : detail::kDiagRegbFullFft);
                        }
                        return Status::Ok;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Sub-path 2: Zero-Copy Vertically-Tiled General B+C1/C2 / Pure C2 / >16 Dense Blocks
    //   Streams vertical <= 256 B column tiles per worker with 64 B ceiling-strip dispatch
    //   for Regime C2, private per-worker masks for >16 dense blocks, and zero full-width slabs!
    // ------------------------------------------------------------------------
    const bool use_c1 = (k_s > 0u) && (std::min<uint32_t>(k_s, e0) <= ctx.cfg->sparse_direct_max_count);
    const bool use_c2 = (k_s > 0u) && !use_c1;
    const bool fuse_pure_c2 = use_c2 && (!has_poly_term && ctx.num_dense_blocks == 0u);
    // When num_dense_blocks == 0, A_sp(x) == R(x), so (R(omega_l) / L'(omega_l)) / A_sp(omega_l)
    // simplifies identically to 1 / L'(omega_l) == inv_L_deriv[a] even when Block-0 survivors exist!
    const bool c2_direct_inv_l_deriv = use_c2 && (ctx.num_dense_blocks == 0u);
    const Elem* const final_scale = fuse_pure_c2 ? inv_L_deriv : post_scale;

    // Scalar setup for C2 (SparsePayloadTree + inv_Asp_at_L0) or C1 (matrix / omegas).
    poly::SparsePayloadTree<Elem> sp_tree{};
    const Elem* inv_Asp_at_L0 = nullptr;
    if (use_c2) {
        if (use_plan_bc && ps->use_c2 && ps->c2_sp_tree.valid()) {
            sp_tree = ps->c2_sp_tree;
            inv_Asp_at_L0 = ps->c2_inv_Asp_at_L0;
        } else {
            bool built_sp = false;
            if (want_reuse_r_tree && reused_r_tree.valid()) {
                built_sp = Traits::build_sparse_payload_tree_from_tree(reused_r_tree, sp_tree,
                                                                       *ctx.scratch);
            }
            if (!built_sp) {
                uint32_t* const sp_coords = ctx.scratch->alloc<uint32_t>(k_s);
                if (!sp_coords) {
                    return Status::WorkspaceTooSmall;
                }
                for (uint32_t j = 0u; j < k_s; ++j) {
                    sp_coords[j] = ctx.sel_coords[ctx.sparse_indices[j]];
                }
                if (!Traits::build_sparse_payload_tree(sp_coords, k_s, sp_tree, *ctx.scratch)) {
                    return Status::WorkspaceTooSmall;
                }
            }
            if (!c2_direct_inv_l_deriv) {
                Elem* const inv_asp_mut = ctx.scratch->alloc<Elem>(e0);
                if (!inv_asp_mut) {
                    return Status::WorkspaceTooSmall;
                }
                Workspace::Scope eval_scope(*ctx.scratch);
                Elem* const Asp_at_L0 = ctx.scratch->alloc<Elem>(e0);
                if (!Asp_at_L0) {
                    return Status::WorkspaceTooSmall;
                }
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
                Traits::batch_inv(Asp_at_L0, inv_asp_mut, e0);
                inv_Asp_at_L0 = inv_asp_mut;
            }
        }
    }

    // For C1: try precomputing [e0 * k_s] matrix once for fused worker execution (or reuse PlanScalars).
    const Elem* c1_mat = nullptr;
    const size_t c1_test_cap = detail::fountain_test_cauchy_matmul_cap();
    if (use_c1 && c1_test_cap == 0u) {
        if (use_plan_bc && ps->c1_mat != nullptr) {
            c1_mat = ps->c1_mat;
        } else {
            const uint64_t ek64 = static_cast<uint64_t>(e0) * static_cast<uint64_t>(k_s);
            if (ek64 <= static_cast<uint64_t>(kMaxCauchyTileElems)) {
                const Workspace::Mark c1_mark = ctx.scratch->mark();
                Elem* const mat_cand = ctx.scratch->alloc<Elem>(static_cast<size_t>(ek64));
                if (mat_cand) {
                    Workspace::Scope c1_dscope(*ctx.scratch);
                    Elem* const sp_omega = ctx.scratch->alloc<Elem>(k_s);
                    Elem* const c1_denom = ctx.scratch->alloc<Elem>(static_cast<size_t>(ek64));
                    if (sp_omega && c1_denom) {
                        for (uint32_t j = 0u; j < k_s; ++j) {
                            sp_omega[j] = Traits::omega(ctx.sel_coords[ctx.sparse_indices[j]]);
                        }
                        for (uint32_t a = 0u; a < e0; ++a) {
                            const Elem la = Traits::omega(ctx.L0[a]);
                            Elem* const drow = c1_denom + static_cast<size_t>(a) * k_s;
                            for (uint32_t j = 0u; j < k_s; ++j) {
                                drow[j] = static_cast<Elem>(la ^ sp_omega[j]);
                            }
                        }
                        Traits::batch_inv(c1_denom, mat_cand, static_cast<size_t>(ek64));
                        for (uint32_t a = 0u; a < e0; ++a) {
                            Elem* const mrow = mat_cand + static_cast<size_t>(a) * k_s;
                            for (uint32_t j = 0u; j < k_s; ++j) {
                                mrow[j] = Traits::mul(mrow[j], sparse_rep_scale[j]);
                            }
                        }
                        c1_mat = mat_cand;
                    } else {
                        ctx.scratch->rewind(c1_mark);
                    }
                } else {
                    ctx.scratch->rewind(c1_mark);
                }
            }
        }
    }

    // Helper: run Step 2 (Block 0 + all dense blocks + evaluation) on local tile [0, w)
    // with pitch `w_stride`, writing G[L_0] into `local_G_out[0..e0-1]`.
    auto run_step2_on_tile = [&](uint8_t* const local_g[4],
                                 uint8_t* const local_y[4],
                                 uint8_t* const local_G_out[4],
                                 uint8_t* const* const local_G_ptrs[4],
                                 uint8_t* priv_mask,
                                 size_t w_stride,
                                 uint32_t g,
                                 size_t sb,
                                 size_t w) noexcept {
        auto tile_block0 = [&](uint8_t* const tgt[4]) noexcept {
            for (uint32_t i = 0u; i < num_sys; ++i) {
                const uint32_t m = ctx.S0[i];
                load_scale_src_tile<Traits>(ctx, tgt, m, w_stride, m, g, sb, w, sys_scale[i]);
            }
            if (log_t > 0u) {
                if (num_sys * 4u >= T) {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        Traits::zero_row(tgt, ctx.L0[a], w_stride, g, 0u, w);
                    }
                    for (uint32_t r = K; r < T; ++r) {
                        Traits::zero_row(tgt, r, w_stride, g, 0u, w);
                    }
                    Traits::ifft(*ctx.kt, tgt, w_stride, g, log_t, anchor_shift_elem, 0u, w);
                } else {
                    Traits::ifft_pruned(*ctx.kt, tgt, w_stride, g, log_t, anchor_shift_elem, K,
                                        ctx.st->src_present, 0u, w);
                }
            }
            Traits::deriv_novel(*ctx.kt, tgt, w_stride, g, T, 0u, w);
        };

        auto tile_dense_blk = [&](uint32_t d, uint8_t* const tgt[4],
                                  bool run_local_gf16) noexcept {
            const BlockRange db = ctx.dense_blocks[d];
            const uint8_t* mptr = nullptr;
            if (dense_masks != nullptr) {
                mptr = dense_masks + static_cast<size_t>(d) * T;
            } else {
                std::memset(priv_mask, 0, T);
                for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                    priv_mask[ctx.sel_coords[i] & mask_t] = 1u;
                }
                mptr = priv_mask;
            }
            for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                const uint32_t off = ctx.sel_coords[i] & mask_t;
                load_scale_rep_tile<Traits>(ctx, tgt, off, w_stride, i, g, sb, w,
                                            dense_rep_scale[i]);
            }
            if (log_t > 0u) {
                const Elem eff_shift =
                    run_local_gf16 ? static_cast<Elem>(dense_shifts[d] & 0xFFFFu)
                                   : static_cast<Elem>(dense_shifts[d] ^ anchor_shift_elem);
                if (db.count * 4u >= T) {
                    if (db.count < T) {
                        for (uint32_t r = 0u; r < T; ++r) {
                            if (mptr[r] == 0u) {
                                Traits::zero_row(tgt, r, w_stride, g, 0u, w);
                            }
                        }
                    }
                    Traits::ifft(*ctx.kt, tgt, w_stride, g, log_t, eff_shift, 0u, w);
                } else {
                    Traits::ifft_pruned(*ctx.kt, tgt, w_stride, g, log_t, eff_shift,
                                        dense_valid_counts[d], mptr, 0u, w);
                }
            }
        };

        auto xor_y_into_g = [&]() noexcept {
            for (uint32_t r = 0u; r < T; ++r) {
                Traits::xor_row(*ctx.kt, local_g, r, local_y, r, w_stride, g, 0u, w);
            }
        };

        bool g_init = false;
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (full_epoch_plan.active && full_epoch_plan.num_qual_non_anchor > 0u) {
                for (uint32_t qi = 0u; qi < full_epoch_plan.num_qual_non_anchor; ++qi) {
                    const EpochRun& run =
                        full_epoch_plan.runs[full_epoch_plan.qual_non_anchor_runs[qi]];
                    for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                        if (!g_init) {
                            tile_dense_blk(d, local_g, true);
                            g_init = true;
                        } else {
                            tile_dense_blk(d, local_y, true);
                            xor_y_into_g();
                        }
                    }
                    apply_additive_rebase_4plane(*ctx.kt, full_chain_plans[qi], local_g, w_stride,
                                                 0u, w);
                }
                if (full_epoch_plan.has_anchor_run) {
                    const EpochRun& anc = full_epoch_plan.runs[full_epoch_plan.num_runs - 1u];
                    for (uint32_t d = anc.d_begin; d < anc.d_end; ++d) {
                        if (!g_init) {
                            tile_dense_blk(d, local_g, true);
                            g_init = true;
                        } else {
                            tile_dense_blk(d, local_y, true);
                            xor_y_into_g();
                        }
                    }
                }
                for (uint32_t r = 0u; r < full_epoch_plan.num_runs; ++r) {
                    const EpochRun& run = full_epoch_plan.runs[r];
                    if (run.qualifies) continue;
                    for (uint32_t d = run.d_begin; d < run.d_end; ++d) {
                        if (!g_init) {
                            tile_dense_blk(d, local_g, false);
                            g_init = true;
                        } else {
                            tile_dense_blk(d, local_y, false);
                            xor_y_into_g();
                        }
                    }
                }
                if (num_sys > 0u) {
                    if (!g_init) {
                        tile_block0(local_g);
                        g_init = true;
                    } else {
                        tile_block0(local_y);
                        xor_y_into_g();
                    }
                }
            }
        }
        if (!g_init) {
            if (num_sys > 0u) {
                tile_block0(local_g);
                g_init = true;
            }
            for (uint32_t d = 0u; d < ctx.num_dense_blocks; ++d) {
                if (!g_init) {
                    tile_dense_blk(d, local_g, false);
                    g_init = true;
                } else {
                    tile_dense_blk(d, local_y, false);
                    xor_y_into_g();
                }
            }
        }

        if (use_fft_targets_regb || log_t == 0u) {
            Traits::fft_targets(*ctx.kt, local_g, local_g, w_stride, g, log_t, anchor_shift_elem,
                                ctx.L0, e0, local_G_ptrs, 0u, w);
            if (local_G_out == nullptr) {
                // Direct-write Hybrid B+C2 mode: local_G_ptrs pointed into dead local_y!
                for (uint32_t a = 0u; a < e0; ++a) {
                    store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], local_y, a,
                                                 w_stride, g, sb, w, post_scale[a]);
                }
            }
        } else {
            Traits::fft(*ctx.kt, local_g, w_stride, g, log_t, anchor_shift_elem, 0u, w);
            if (local_G_out == nullptr) {
                for (uint32_t a = 0u; a < e0; ++a) {
                    const uint32_t l = ctx.L0[a];
                    store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], local_g, l, w_stride, g,
                                                 sb, w, post_scale[a]);
                }
            } else {
                for (uint32_t a = 0u; a < e0; ++a) {
                    Traits::copy_row(local_G_out, a, local_g, ctx.L0[a], w_stride, g, 0u, w);
                }
            }
        }
    };

    // Rare C1 outer-tiled path (active g_test_cauchy_matmul_cap_bytes or giant e0 * k_s > 65536).
    if (use_c1 && c1_mat == nullptr) {
        size_t w_tile = std::min<size_t>(L, kSparseMergeMaxTileBytes);
        size_t w_stride = std::max<size_t>(kCacheLineBytes, align_up(w_tile, kCacheLineBytes));
        const size_t total_rows =
            (has_poly_term ? (static_cast<size_t>(T) * size_t{2u}) : size_t{0u}) +
            static_cast<size_t>(e0) + static_cast<size_t>(k_s);
        while (w_tile > kCacheLineBytes &&
               total_rows * size_t{4u} * w_stride + size_t{8192u} > ctx.scratch->remaining()) {
            w_tile = std::max<size_t>(kCacheLineBytes, (w_tile / 2u) & ~size_t{63u});
            w_stride = align_up(w_tile, kCacheLineBytes);
        }
        uint8_t* sg[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* sy[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* sG[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* ssp[4] = {nullptr, nullptr, nullptr, nullptr};
        if (has_poly_term &&
            (!alloc_4plane_slab(*ctx.scratch, T, w_stride, sg) ||
             !alloc_4plane_slab(*ctx.scratch, T, w_stride, sy))) {
            return Status::WorkspaceTooSmall;
        }
        if (!alloc_4plane_slab(*ctx.scratch, e0, w_stride, sG) ||
            !alloc_4plane_slab(*ctx.scratch, k_s, w_stride, ssp)) {
            return Status::WorkspaceTooSmall;
        }
        uint8_t* priv_mask =
            (has_poly_term && ctx.num_dense_blocks > 0u && dense_masks == nullptr)
                ? ctx.scratch->alloc<uint8_t>(T)
                : nullptr;
        if (has_poly_term && ctx.num_dense_blocks > 0u && dense_masks == nullptr && !priv_mask) {
            return Status::WorkspaceTooSmall;
        }
        Elem* const dst_omega = ctx.scratch->alloc<Elem>(e0);
        Elem* const sp_omega = ctx.scratch->alloc<Elem>(k_s);
        uint8_t** sG_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        const uint8_t** ssp_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        if (!dst_omega || !sp_omega) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t q = 0u; q < 4u; ++q) {
            sG_ptrs[q] = ctx.scratch->alloc<uint8_t*>(e0);
            ssp_ptrs[q] = ctx.scratch->alloc<const uint8_t*>(k_s);
            if (!sG_ptrs[q] || !ssp_ptrs[q]) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                sG_ptrs[q][a] = sG[q] + static_cast<size_t>(a) * w_stride;
            }
            for (uint32_t j = 0u; j < k_s; ++j) {
                ssp_ptrs[q][j] = ssp[q] + static_cast<size_t>(j) * w_stride;
            }
        }
        for (uint32_t a = 0u; a < e0; ++a) {
            dst_omega[a] = Traits::omega(ctx.L0[a]);
        }
        for (uint32_t j = 0u; j < k_s; ++j) {
            sp_omega[j] = Traits::omega(ctx.sel_coords[ctx.sparse_indices[j]]);
        }
        for (size_t sb = 0u; sb < L; sb += w_tile) {
            const size_t w = std::min<size_t>(w_tile, L - sb);
            for (uint32_t g = 0u; g < kGroups; ++g) {
                if (has_poly_term) {
                    run_step2_on_tile(sg, sy, sG, sG_ptrs, priv_mask, w_stride, g, sb, w);
                }
                for (uint32_t j = 0u; j < k_s; ++j) {
                    load_rep_tile<Traits>(ctx, ssp, j, w_stride, ctx.sparse_indices[j], g, sb, w);
                }
            }
            const Status st = run_tiled_cauchy_matmul<Traits>(
                ctx, sG_ptrs, dst_omega, nullptr, e0, ssp_ptrs, sp_omega, sparse_rep_scale, k_s,
                has_poly_term, w, w);
            if (!is_ok(st)) {
                return st;
            }
            for (uint32_t g = 0u; g < kGroups; ++g) {
                for (uint32_t a = 0u; a < e0; ++a) {
                    store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], sG, a, w_stride,
                                                 g, sb, w, final_scale[a]);
                }
            }
        }
        detail::fountain_diag_inc(detail::kDiagRegbFullStride);
        if (has_poly_term && log_t > 0u) {
            detail::fountain_diag_inc(use_fft_targets_regb ? detail::kDiagRegbFftTargets
                                                           : detail::kDiagRegbFullFft);
        }
        return Status::Ok;
    }

    // Fused vertically-tiled worker pool (100% of production Pure C2, Hybrid B+C2,
    // >16 dense blocks, fused C1, and T == 1).
    const uint64_t poly_work = has_poly_term
                                   ? mul_sat_u64(
                                         mul_sat_u64(static_cast<uint64_t>(
                                                         static_cast<size_t>(num_sys > 0u ? 1u : 0u) +
                                                         ctx.num_dense_blocks),
                                                     static_cast<uint64_t>(T)),
                                         mul_sat_u64(static_cast<uint64_t>(L),
                                                     mul_sat_u64(4ull,
                                                                 static_cast<uint64_t>(
                                                                     std::max<uint32_t>(1u, log_t)))))
                                   : 0ull;
    const uint64_t log_ks = (k_s > 0u) ? std::max<uint32_t>(1u, ceil_log2(k_s)) : 1u;
    const uint64_t sparse_work =
        use_c2 ? mul_sat_u64(mul_sat_u64(static_cast<uint64_t>(k_s), static_cast<uint64_t>(L)),
                             mul_sat_u64(4ull, log_ks * log_ks))
               : (use_c1 ? mul_sat_u64(mul_sat_u64(static_cast<uint64_t>(e0),
                                                   static_cast<uint64_t>(k_s)),
                                       static_cast<uint64_t>(L) * 4ull)
                         : 0ull);
    const uint64_t est_work = std::max(poly_work, sparse_work);
    const uint32_t eff_threads =
        (use_c1 || use_c2)
            ? effective_sparse_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/true)
            : effective_parallel_threads(ctx, est_work, /*zero_barrier_slabs=*/true);
    const bool want_par = (eff_threads > 1u);

    size_t num_slabs = 1u;
    bool par_groups = want_par;
    if (want_par) {
        if (use_c2) {
            // Upgrade 1: 64 B ceiling-strip dispatch synced with planner!
            const size_t strip_bytes = effective_sparse_strip_bytes(*ctx.cfg);
            const uint32_t target_slabs = ceil_div_u32(eff_threads, kGroups);
            num_slabs = compute_sparse_strip_count(L, strip_bytes, target_slabs);
        } else {
            const size_t min_slab = effective_min_slab_bytes(*ctx.cfg);
            const uint32_t target_slabs = std::max<uint32_t>(1u, eff_threads / kGroups);
            num_slabs = compute_slab_count(L, min_slab, target_slabs);
        }
    }

    const bool need_priv_mask =
        has_poly_term && (ctx.num_dense_blocks > 0u) && (dense_masks == nullptr);
    // In Hybrid B+C2, Step 2 writes post_scale[a] * G_B[a] directly to out_src_ptrs[L_0],
    // then Step 3 (C2) overlays the EXACT same worker arena and XORs into out_src_ptrs[L_0]!
    const bool hybrid_direct_c2 = has_poly_term && use_c2;
    const bool need_G_out = (has_poly_term && !use_c2) || use_c1;
    const size_t step2_g_rows = has_poly_term ? static_cast<size_t>(T) : size_t{0u};
    const size_t step2_y_rows = has_poly_term ? static_cast<size_t>(T) : size_t{0u};
    const size_t G_out_rows = need_G_out ? static_cast<size_t>(e0) : size_t{0u};
    const size_t sp_rows = use_c1 ? static_cast<size_t>(k_s) : size_t{0u};
    const size_t step2_total_rows = step2_g_rows + step2_y_rows + G_out_rows + sp_rows;

    const size_t c2_g_rows = use_c2 ? static_cast<size_t>(T) : size_t{0u};
    const size_t c2_y_rows = use_c2 ? static_cast<size_t>(std::max<uint32_t>(k_s, e0)) : size_t{0u};
    const size_t c2_total_rows = c2_g_rows + c2_y_rows;

    const size_t mut_ptrs_per_worker =
        align_up(kPlanes * static_cast<size_t>(e0) * (use_c2 ? size_t{2u} : size_t{1u}),
                 kPtrsPerLine);
    const size_t const_ptrs_per_worker =
        (k_s > 0u) ? align_up(kPlanes * static_cast<size_t>(k_s), kPtrsPerLine) : size_t{0u};

    struct TileBcLayout {
        size_t w_stride = 0u;
        size_t s2_g_plane = 0u;
        size_t s2_y_plane = 0u;
        size_t G_plane = 0u;
        size_t sp_plane = 0u;
        size_t c2_g_plane = 0u;
        size_t c2_y_plane = 0u;
        size_t c2_merge_off = 0u;
        size_t mask_off = 0u;
        size_t per_merge = 0u;
        size_t per_worker_data = 0u;
        size_t workers = 0u;
        size_t active_tasks = 0u;
        size_t data_pool_bytes = 0u;
        size_t all_mut_ptrs = 0u;
        size_t all_const_ptrs = 0u;
    };

    auto check_bc_fit = [&](size_t slabs, bool parallel_groups, size_t cur_tile_cap,
                            TileBcLayout& out) noexcept -> bool {
        const size_t max_w = max_slab_width(L, slabs);
        const size_t tiled_w = std::min<size_t>(max_w, cur_tile_cap);
        const size_t w_stride =
            std::max<size_t>(kCacheLineBytes, align_up(tiled_w, kCacheLineBytes));

        size_t per_merge = 0u;
        if (use_c2) {
            const size_t raw_m = poly::sparse_payload_merge_scratch_bytes(Traits::kTier, k_s, tiled_w);
            if (is_saturated_size(raw_m) ||
                raw_m > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                return false;
            }
            per_merge = std::max<size_t>(kWorkspaceAlignment, align_up(raw_m, kWorkspaceAlignment));
        }

        size_t s2gp = 0u, s2yp = 0u, Gp = 0u, spp = 0u, s2_bytes = 0u;
        size_t c2gp = 0u, c2yp = 0u, c2_tile_bytes = 0u;
        if (!mul_checked(step2_g_rows, w_stride, s2gp) ||
            !mul_checked(step2_y_rows, w_stride, s2yp) ||
            !mul_checked(G_out_rows, w_stride, Gp) ||
            !mul_checked(sp_rows, w_stride, spp) ||
            !mul_checked(kPlanes * step2_total_rows, w_stride, s2_bytes) ||
            !mul_checked(c2_g_rows, w_stride, c2gp) ||
            !mul_checked(c2_y_rows, w_stride, c2yp) ||
            !mul_checked(kPlanes * c2_total_rows, w_stride, c2_tile_bytes)) {
            return false;
        }
        size_t s2_arena = 0u;
        if (!aligned_add_checked(s2_arena, s2_bytes)) {
            return false;
        }
        size_t c2_merge_off = 0u;
        size_t c2_arena = 0u;
        if (use_c2) {
            if (!aligned_add_checked(c2_merge_off, c2_tile_bytes)) {
                return false;
            }
            c2_arena = c2_merge_off;
            if (!aligned_add_checked(c2_arena, per_merge)) {
                return false;
            }
        }
        size_t per_worker = std::max(s2_arena, c2_arena);
        const size_t mask_off = per_worker;
        if (need_priv_mask && !aligned_add_checked(per_worker, static_cast<size_t>(T))) {
            return false;
        }

        const size_t active_tasks =
            (parallel_groups ? static_cast<size_t>(kGroups) : size_t{1u}) * slabs;
        const size_t workers = parallel_groups
                                   ? std::min<size_t>(active_tasks, static_cast<size_t>(eff_threads))
                                   : size_t{1u};

        size_t data_pool = 0u;
        size_t all_mp = 0u, all_cp = 0u, mp_bytes = 0u, cp_bytes = 0u, total_req = 0u;
        if (!mul_checked(workers, per_worker, data_pool) ||
            !mul_checked(workers, mut_ptrs_per_worker, all_mp) ||
            !mul_checked(all_mp, sizeof(uint8_t*), mp_bytes) ||
            !mul_checked(workers, const_ptrs_per_worker, all_cp) ||
            !mul_checked(all_cp, sizeof(const uint8_t*), cp_bytes) ||
            !aligned_add_checked(total_req, data_pool) ||
            !aligned_add_checked(total_req, mp_bytes) ||
            !aligned_add_checked(total_req, cp_bytes) ||
            !aligned_add_checked(total_req, workers) ||
            !aligned_add_checked(total_req, size_t{256u}) ||
            total_req > ctx.scratch->remaining()) {
            return false;
        }

        out.w_stride = w_stride;
        out.s2_g_plane = s2gp;
        out.s2_y_plane = s2yp;
        out.G_plane = Gp;
        out.sp_plane = spp;
        out.c2_g_plane = c2gp;
        out.c2_y_plane = c2yp;
        out.c2_merge_off = c2_merge_off;
        out.mask_off = mask_off;
        out.per_merge = per_merge;
        out.per_worker_data = per_worker;
        out.workers = workers;
        out.active_tasks = active_tasks;
        out.data_pool_bytes = data_pool;
        out.all_mut_ptrs = all_mp;
        out.all_const_ptrs = all_cp;
        return true;
    };

    const size_t init_bc_workers =
        par_groups ? std::min<size_t>(static_cast<size_t>(kGroups) * num_slabs,
                                      static_cast<size_t>(eff_threads))
                   : size_t{1u};
    size_t tile_cap = use_c2 ? effective_sparse_tile_cap(T, kPlanes, init_bc_workers)
                             : kSparseMergeMaxTileBytes;
    TileBcLayout lay{};
    bool fits = check_bc_fit(num_slabs, par_groups, tile_cap, lay);
    while (!fits && tile_cap > kCacheLineBytes) {
        tile_cap = std::max<size_t>(kCacheLineBytes, (tile_cap / 2u) & ~size_t{63u});
        fits = check_bc_fit(num_slabs, par_groups, tile_cap, lay);
    }
    while (!fits && num_slabs > 1u) {
        num_slabs >>= 1u;
        fits = check_bc_fit(num_slabs, par_groups, tile_cap, lay);
    }
    if (!fits && par_groups) {
        par_groups = false;
        num_slabs = 1u;
        fits = check_bc_fit(num_slabs, par_groups, tile_cap, lay);
    }
    if (!fits) {
        return Status::WorkspaceTooSmall;
    }

    uint8_t* const worker_pool =
        static_cast<uint8_t*>(ctx.scratch->alloc_bytes(lay.data_pool_bytes, kWorkspaceAlignment));
    uint8_t** const mut_ptr_pool = ctx.scratch->alloc<uint8_t*>(lay.all_mut_ptrs);
    const uint8_t** const const_ptr_pool =
        (lay.all_const_ptrs > 0u) ? ctx.scratch->alloc<const uint8_t*>(lay.all_const_ptrs) : nullptr;
    uint8_t* const worker_ok = ctx.scratch->alloc<uint8_t>(lay.workers);
    if (!worker_pool || !mut_ptr_pool || (lay.all_const_ptrs > 0u && !const_ptr_pool) ||
        !worker_ok) {
        return Status::WorkspaceTooSmall;
    }
    std::memset(worker_ok, 1, lay.workers);

    auto run_bc_worker = [&](size_t wid, uint32_t g, size_t b0, size_t b1) noexcept -> bool {
        uint8_t* const wbase = worker_pool + wid * lay.per_worker_data;
        const uint32_t p0 = g * static_cast<uint32_t>(kPlanes);
        uint8_t* s2_g[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* s2_y[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* local_G[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* local_sp[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* c2_g[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* c2_y[4] = {nullptr, nullptr, nullptr, nullptr};

        if (has_poly_term || need_G_out || use_c1) {
            uint8_t* cur = wbase;
            if (step2_g_rows > 0u) {
                for (size_t q = 0u; q < kPlanes; ++q) {
                    s2_g[p0 + q] = cur;
                    cur += lay.s2_g_plane;
                }
            }
            if (step2_y_rows > 0u) {
                for (size_t q = 0u; q < kPlanes; ++q) {
                    s2_y[p0 + q] = cur;
                    cur += lay.s2_y_plane;
                }
            }
            if (G_out_rows > 0u) {
                for (size_t q = 0u; q < kPlanes; ++q) {
                    local_G[p0 + q] = cur;
                    cur += lay.G_plane;
                }
            }
            if (sp_rows > 0u) {
                for (size_t q = 0u; q < kPlanes; ++q) {
                    local_sp[p0 + q] = cur;
                    cur += lay.sp_plane;
                }
            }
        }
        if (use_c2) {
            uint8_t* cur = wbase;
            for (size_t q = 0u; q < kPlanes; ++q) {
                c2_g[p0 + q] = cur;
                cur += lay.c2_g_plane;
            }
            for (size_t q = 0u; q < kPlanes; ++q) {
                c2_y[p0 + q] = cur;
                cur += lay.c2_y_plane;
            }
        }
        uint8_t* const priv_mask = need_priv_mask ? (wbase + lay.mask_off) : nullptr;
        Workspace merge_ws =
            use_c2 ? Workspace::from_external(wbase + lay.c2_merge_off, lay.per_merge)
                   : Workspace();

        uint8_t** s2_out_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t** local_N_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        const uint8_t** local_w_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};

        uint8_t** const mpbase = mut_ptr_pool + wid * mut_ptrs_per_worker;
        for (size_t q = 0u; q < kPlanes; ++q) {
            if (need_G_out || hybrid_direct_c2) {
                s2_out_ptrs[p0 + q] = mpbase + q * static_cast<size_t>(e0);
                uint8_t* const tgt_plane = hybrid_direct_c2 ? s2_y[p0 + q] : local_G[p0 + q];
                for (uint32_t a = 0u; a < e0; ++a) {
                    s2_out_ptrs[p0 + q][a] = tgt_plane + static_cast<size_t>(a) * lay.w_stride;
                }
            }
            if (use_c2) {
                local_N_ptrs[p0 + q] =
                    mpbase + (kPlanes + q) * static_cast<size_t>(e0);
                for (uint32_t a = 0u; a < e0; ++a) {
                    local_N_ptrs[p0 + q][a] =
                        c2_y[p0 + q] + static_cast<size_t>(a) * lay.w_stride;
                }
            }
        }
        if (k_s > 0u) {
            const uint8_t** const cpbase = const_ptr_pool + wid * const_ptrs_per_worker;
            uint8_t* const* const sp_src_slab = use_c2 ? c2_y : local_sp;
            for (size_t q = 0u; q < kPlanes; ++q) {
                local_w_ptrs[p0 + q] = cpbase + q * static_cast<size_t>(k_s);
                for (uint32_t j = 0u; j < k_s; ++j) {
                    local_w_ptrs[p0 + q][j] =
                        sp_src_slab[p0 + q] + static_cast<size_t>(j) * lay.w_stride;
                }
            }
        }

        for (size_t sb = b0; sb < b1; sb += tile_cap) {
            const size_t w = std::min<size_t>(tile_cap, b1 - sb);

            if (has_poly_term) {
                run_step2_on_tile(s2_g, s2_y, hybrid_direct_c2 ? nullptr : local_G, s2_out_ptrs,
                                  priv_mask, lay.w_stride, g, sb, w);
            }

            if (use_c1) {
                for (uint32_t j = 0u; j < k_s; ++j) {
                    load_rep_tile<Traits>(ctx, local_sp, j, lay.w_stride, ctx.sparse_indices[j], g,
                                          sb, w);
                }
                Traits::matmul(*ctx.kt, s2_out_ptrs, e0, local_w_ptrs, k_s, c1_mat, g, 0u, w,
                               has_poly_term);
                for (uint32_t a = 0u; a < e0; ++a) {
                    store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], local_G, a,
                                                 lay.w_stride, g, sb, w, final_scale[a]);
                }
            } else if (use_c2) {
                for (uint32_t j = 0u; j < k_s; ++j) {
                    load_scale_rep_tile<Traits>(ctx, c2_y, j, lay.w_stride,
                                                ctx.sparse_indices[j], g, sb, w,
                                                sparse_rep_scale[j]);
                }
                {
                    Workspace::Scope tile_scope(merge_ws);
                    if (!Traits::merge_sparse_slab(*ctx.kt, sp_tree, local_w_ptrs, c2_g,
                                                   lay.w_stride, g, 0u, w, merge_ws, T)) {
                        return false;
                    }
                }
                for (uint32_t r = k_s; r < T; ++r) {
                    Traits::zero_row(c2_g, r, lay.w_stride, g, 0u, w);
                }
                const bool use_targets_c2 = use_fft_targets_regb || (log_t == 0u);
                if (use_targets_c2) {
                    Traits::fft_targets(*ctx.kt, c2_g, c2_g, lay.w_stride, g, log_t, Elem{0u},
                                        ctx.L0, e0, local_N_ptrs, 0u, w);
                } else {
                    Traits::fft(*ctx.kt, c2_g, lay.w_stride, g, log_t, Elem{0u}, 0u, w);
                }
                uint8_t* const* const eval_slab = use_targets_c2 ? c2_y : c2_g;
                if (hybrid_direct_c2) {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const uint32_t l = ctx.L0[a];
                        const uint32_t src_row = use_targets_c2 ? a : l;
                        const Elem sc =
                            c2_direct_inv_l_deriv ? inv_L_deriv[a]
                                                  : Traits::mul(inv_Asp_at_L0[a], final_scale[a]);
                        xor_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], eval_slab, src_row,
                                                   lay.w_stride, g, sb, w, sc);
                    }
                } else {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const uint32_t l = ctx.L0[a];
                        const uint32_t src_row = use_targets_c2 ? a : l;
                        const Elem sc =
                            c2_direct_inv_l_deriv ? inv_L_deriv[a]
                                                  : Traits::mul(inv_Asp_at_L0[a], final_scale[a]);
                        store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[l], eval_slab, src_row,
                                                     lay.w_stride, g, sb, w, sc);
                    }
                }
            } else {
                // Pure >16 dense blocks (k_s == 0).
                for (uint32_t a = 0u; a < e0; ++a) {
                    store_scale_out_tile<Traits>(ctx, ctx.out_src_ptrs[ctx.L0[a]], local_G, a,
                                                 lay.w_stride, g, sb, w, final_scale[a]);
                }
            }
        }
        return true;
    };

    bool ok = true;
    if (!par_groups || lay.active_tasks <= 1u) {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            if (!run_bc_worker(0u, g, 0u, L)) {
                ok = false;
                break;
            }
        }
    } else {
        ctx.parallel_for.run(lay.workers, [&](size_t cb, size_t ce) noexcept {
            if (cb >= ce) return;
            const size_t q = lay.active_tasks / lay.workers;
            const size_t r = lay.active_tasks % lay.workers;
            const size_t tb = cb * q + std::min(cb, r);
            const size_t te = ce * q + std::min(ce, r);
            for (size_t task = tb; task < te; ++task) {
                const uint32_t g = static_cast<uint32_t>(task / num_slabs);
                const size_t s = task % num_slabs;
                size_t b0 = 0u, b1 = 0u;
                compute_slab_bounds(L, num_slabs, s, b0, b1);
                if (b0 < b1) {
                    if (!run_bc_worker(cb, g, b0, b1)) {
                        worker_ok[cb] = 0u;
                        break;
                    }
                }
            }
        });
        for (size_t w = 0u; w < lay.workers; ++w) {
            if (worker_ok[w] == 0u) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        return Status::WorkspaceTooSmall;
    }
    detail::fountain_diag_inc(detail::kDiagRegbFullStride);
    if (has_poly_term && log_t > 0u) {
        detail::fountain_diag_inc(use_fft_targets_regb ? detail::kDiagRegbFftTargets
                                                       : detail::kDiagRegbFullFft);
    }
    if (use_c2) {
        if (midpoint_declined) {
            detail::fountain_diag_inc(detail::kDiagMidpointFallback);
        }
        detail::fountain_diag_inc(detail::kDiagSwapRatioC2);
        if (fuse_pure_c2) {
            detail::fountain_diag_inc(detail::kDiagFusePureC2);
        }
        const bool par_dispatched = par_groups && (lay.active_tasks > 1u);
        const size_t actual_slabs = par_dispatched ? num_slabs : size_t{1u};
        const size_t actual_tasks = par_dispatched ? lay.active_tasks : size_t{1u};
        size_t f0 = 0u, f1 = 0u, l0 = 0u, l1 = 0u;
        compute_slab_bounds(L, actual_slabs, 0u, f0, f1);
        compute_slab_bounds(L, actual_slabs, actual_slabs - 1u, l0, l1);
        detail::fountain_diag_set(detail::kDiagLastSparseSlabs, static_cast<uint64_t>(actual_slabs));
        detail::fountain_diag_set(detail::kDiagLastSparseFirstW, static_cast<uint64_t>(f1 - f0));
        detail::fountain_diag_set(detail::kDiagLastSparseLastW, static_cast<uint64_t>(l1 - l0));
        detail::fountain_diag_set(detail::kDiagLastSparseTasks, static_cast<uint64_t>(actual_tasks));
        detail::fountain_diag_set(detail::kDiagLastBypassTileCap, static_cast<uint64_t>(tile_cap));
        detail::fountain_diag_set(detail::kDiagLastBypassEffThreads,
                                  static_cast<uint64_t>(eff_threads));
        detail::fountain_diag_set(detail::kDiagLastBypassDualPacked, uint64_t{0u});
    }
    return Status::Ok;
}

// ============================================================================
// SV-T3-CORE (Experiment A): Unsplit Narrow-q Contraction + Single Aligned
// Repair-ID Grid with Partial-Coverage Native Residual Cauchy Multiply.
//   - Works for BOTH Tier16 and Tier32 (K in [256, 65536], e in [1, 128]).
//   - Consumes existing SwapRatioLocators, KernelTable, and Workspace (+0 B).
//   - Strict baseline ISA (uses baseline_ctz32, zero tzcnt, zero heap allocs).
//   - Falls back cleanly with zero mutation if workspace or geometry declines.
// ============================================================================
inline void lch_fft_1d_gf32_small(uint32_t* data, uint32_t log_n, uint32_t shift) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t s = log_n; s-- > 0u;) {
        const uint32_t half = uint32_t{1u} << s, step = half << 1u;
        const uint32_t s_shift = eval_s_gf32(s, shift);
        for (uint32_t i = 0u; i < n; i += step) {
            const uint32_t w = s_shift ^ eval_s_omega(s, i);
            for (uint32_t j = i; j < i + half; ++j) {
                if (w != 0u) data[j] ^= gf32_mul_log(w, data[j + half]);
                data[j + half] ^= data[j];
            }
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
#define CHEETAH_FOUNTAIN_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define CHEETAH_FOUNTAIN_NOINLINE __declspec(noinline)
#else
#define CHEETAH_FOUNTAIN_NOINLINE
#endif

template <typename Traits>
[[nodiscard]] CHEETAH_FOUNTAIN_NOINLINE bool try_decode_unsplit_aligned_grid(DecodeContext& ctx) noexcept {
    static_assert(Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32);
    using Elem = typename Traits::Elem;

    const int mode = detail::fountain_test_unsplit_grid_mode();
    if (mode < 0) return false;

    const uint32_t K = ctx.st->k, T = ctx.st->domain_t, log_t = ctx.st->log_t, e = ctx.e0;
    const size_t S = ctx.st->packet_bytes, L = ctx.st->plane_bytes, row_stride = ctx.st->row_stride;
    if (e < 1u || e > 128u || K < 256u || K > 65536u || T < 256u || S < 4u || (S & size_t{3u}) != 0u) {
        return false;
    }
    if (ctx.plan_scalars != nullptr ||
        detail::fountain_test_residual_step3_cap() != 0u ||
        detail::fountain_test_cauchy_matmul_cap() != 0u) {
        return false;
    }

    uint32_t q = 2u;
    while (q < e) q <<= 1u;
    const uint32_t lg = baseline_ctz32(q), mask_q = q - 1u;

    if (mode == 0) {
        if (ctx.cfg->direct_cauchy_max_erasures != FountainConfig::kAutoThreshold ||
            ctx.cfg->residual_fastpath_max_erasures != FountainConfig::kAutoThreshold ||
            ctx.parallel_for.enabled()) {
            return false;
        }
        // Independent stateful vs stateless gate: keep stateful 64 KiB OFF; avoid S=1200 q/2+1 dip.
        if (!ctx.direct_wire && (S < size_t{1408u} || S > size_t{4096u})) return false;
        if (ctx.direct_wire && (S < size_t{1200u} || (S < size_t{1408u} && e * 4u < 3u * q))) return false;
        if (e < 8u) return false;
    }

    // O(e) scan of sorted sel_coords for best single aligned q-coset (h=1) and top-2 aligned (q/2)-cosets (h=2).
    uint32_t best_base = 0u, best_cnt = 0u;
    for (uint32_t i = 0u; i < e;) {
        const uint32_t lo = ctx.sel_coords[i] & ~mask_q;
        uint32_t j = i + 1u;
        while (j < e && (ctx.sel_coords[j] & ~mask_q) == lo) ++j;
        if (j - i > best_cnt) { best_cnt = j - i; best_base = lo; }
        i = j;
    }

    uint32_t h_runs = 1u, m_run = q, d_run = lg;
    uint32_t grid_base[2] = {best_base, 0u};
    uint32_t grid_cnt[2] = {best_cnt, 0u};
    uint32_t covered = best_cnt;
    const bool h1_ok = (best_cnt * 4u >= 3u * e && (e - best_cnt) <= 24u);

    if (mode == 2 || (mode == 0 && !h1_ok && q >= 8u)) {
        const uint32_t m2 = q >> 1u, mask_m2 = m2 - 1u;
        uint32_t b0 = 0u, c0 = 0u, b1 = 0u, c1 = 0u;
        for (uint32_t i = 0u; i < e;) {
            const uint32_t lo = ctx.sel_coords[i] & ~mask_m2;
            uint32_t j = i + 1u;
            while (j < e && (ctx.sel_coords[j] & ~mask_m2) == lo) ++j;
            const uint32_t cnt = j - i;
            if (cnt > c0) { b1 = b0; c1 = c0; b0 = lo; c0 = cnt; }
            else if (cnt > c1) { b1 = lo; c1 = cnt; }
            i = j;
        }
        const uint32_t cov2 = c0 + c1;
        if (c1 > 0u && (mode == 2 || (cov2 > best_cnt && cov2 * 4u >= 3u * e && (e - cov2) <= 16u))) {
            h_runs = 2u; m_run = m2; d_run = lg - 1u;
            grid_base[0] = b0; grid_base[1] = b1;
            grid_cnt[0] = c0; grid_cnt[1] = c1;
            covered = cov2;
        } else if (mode == 2) {
            return false;
        }
    }
    if (mode == 0 && !(covered * 4u >= 3u * e && (e - covered) <= 24u)) return false;

    Workspace::Scope scope(*ctx.scratch);
    const kernels::KernelTable& kt = *ctx.kt;

    // 1. Reuse existing SwapRatioLocators and batch-invert R_sys[0..K-1].
    poly::SwapRatioLocators<Elem> loc{};
    if (!Traits::compute_swap_ratio_locators(T, ctx.L0, ctx.sel_coords, e, loc, *ctx.scratch, nullptr)) {
        return false;
    }
    Elem* const inv_r_sys = ctx.scratch->alloc<Elem>(K);
    if (inv_r_sys == nullptr) return false;
    Traits::batch_inv(loc.R_sys, inv_r_sys, K);

    // 2. Compute u[j], den[j] = Lambda(l_j), g[j], and h=2 scalars via Workspace (+0 B public ws, < 2 KiB stack).
    Elem* const u_vec = ctx.scratch->alloc<Elem>(e);
    Elem* const g_vec = ctx.scratch->alloc<Elem>(e);
    Elem* const den_vec = ctx.scratch->alloc<Elem>(e);
    Elem* const weight = ctx.scratch->alloc<Elem>(q);
    int16_t* const col = ctx.scratch->alloc<int16_t>(q);
    uint32_t* const other = ctx.scratch->alloc<uint32_t>(e);
    uint32_t* const sub_idx = ctx.scratch->alloc<uint32_t>(e);
    uint8_t** const out_rows = ctx.scratch->alloc<uint8_t*>(e);
    if (!u_vec || !g_vec || !den_vec || !weight || !col || !other || !sub_idx || !out_rows) return false;
    const Elem root0 = Traits::eval_s_coord(d_run, grid_base[0]);
    const Elem root1 = (h_runs == 2u) ? Traits::eval_s_coord(d_run, grid_base[1]) : Elem{0u};
    const Elem diff01 = (h_runs == 2u) ? static_cast<Elem>(root0 ^ root1) : Elem{1u};
    Elem inv_diff01 = Elem{1u};
    {
        Workspace::Scope inv_scope(*ctx.scratch);
        const size_t inv_cnt = static_cast<size_t>(2u) * e + 1u;
        Elem* const inv_in = ctx.scratch->alloc<Elem>(inv_cnt);
        Elem* const inv_out = ctx.scratch->alloc<Elem>(inv_cnt);
        if (inv_in == nullptr || inv_out == nullptr) return false;
        for (uint32_t j = 0u; j < e; ++j) {
            const Elem sl = Traits::eval_s_coord(d_run, ctx.L0[j]);
            const Elem d_l = (h_runs == 2u) ? Traits::mul(static_cast<Elem>(sl ^ root0), static_cast<Elem>(sl ^ root1))
                                            : static_cast<Elem>(sl ^ root0);
            den_vec[j] = d_l;
            inv_in[j] = Traits::mul(Traits::eval_s_coord(log_t, ctx.sel_coords[j]), loc.R_deriv_rep[j]);
            inv_in[e + j] = Traits::mul(loc.L_sys[ctx.L0[j]], d_l);
        }
        inv_in[2u * e] = diff01;
        Traits::batch_inv(inv_in, inv_out, inv_cnt);
        inv_diff01 = inv_out[2u * e];
        for (uint32_t j = 0u; j < e; ++j) {
            u_vec[j] = Traits::mul(loc.L_rep[j], inv_out[j]);
            g_vec[j] = Traits::mul(loc.R_sys[ctx.L0[j]], inv_out[e + j]);
        }
    }

    // 3. Partition selected repairs into grid slot col[0..q-1] vs unabsorbed other[0..n-1] & weight[0..q-1].
    for (uint32_t i = 0u; i < q; ++i) col[i] = -1;
    const uint32_t mask_m = m_run - 1u;
    uint32_t n = 0u;
    for (uint32_t j = 0u; j < e; ++j) {
        const uint32_t lo = ctx.sel_coords[j] & ~mask_m;
        if (lo == grid_base[0]) {
            const uint32_t idx = ctx.sel_coords[j] & mask_m;
            col[idx] = static_cast<int16_t>(j);
            weight[idx] = loc.L_rep[j];
        } else if (h_runs == 2u && lo == grid_base[1]) {
            const uint32_t idx = m_run + (ctx.sel_coords[j] & mask_m);
            col[idx] = static_cast<int16_t>(j);
            weight[idx] = loc.L_rep[j];
        } else {
            other[n++] = j;
        }
    }
    if (covered < q) {
        Workspace::Scope m_scope(*ctx.scratch);
        uint32_t p = 2u;
        while (p <= e) p <<= 1u;
        const uint32_t log_p = baseline_ctz32(p);
        uint16_t* const m_coeff = ctx.scratch->alloc<uint16_t>(p);
        Elem* const m_eval = ctx.scratch->alloc<Elem>(p);
        if (m_coeff == nullptr || m_eval == nullptr) return false;
        for (uint32_t i = 0u; i < p; ++i) m_coeff[i] = static_cast<uint16_t>(loc.L_sys[i]);
        for (uint32_t j = 0u; j < e && ctx.L0[j] < p; ++j) m_coeff[ctx.L0[j]] = 0u;
        kt.lch_ifft_1d_gf16(m_coeff, log_p, 0u);
        for (uint32_t g_i = 0u; g_i < h_runs; ++g_i) {
            if (grid_cnt[g_i] == m_run) continue;
            const uint32_t p_base = grid_base[g_i] & ~(p - 1u);
            const uint32_t sub_off = grid_base[g_i] - p_base;
            if constexpr (Traits::kTier == Tier::Tier16) {
                std::memcpy(m_eval, m_coeff, static_cast<size_t>(p) * sizeof(uint16_t));
                kt.lch_fft_1d_gf16(m_eval, log_p, omega16(p_base));
            } else {
                for (uint32_t i = 0u; i < p; ++i) m_eval[i] = static_cast<uint32_t>(m_coeff[i]);
                lch_fft_1d_gf32_small(m_eval, log_p, omega32(p_base));
            }
            for (uint32_t idx = 0u; idx < m_run; ++idx) weight[g_i * m_run + idx] = m_eval[sub_off + idx];
        }
    }

    // 4. Optional residual e x n Cauchy matrix & pointer tables (staged in scratch before tile sizing).
    Elem* res_mat = nullptr;
    uint8_t** d_ptrs = nullptr;
    const uint8_t** r_ptrs = nullptr;
    if (n > 0u) {
        const size_t en = static_cast<size_t>(e) * static_cast<size_t>(n);
        res_mat = ctx.scratch->alloc<Elem>(en);
        d_ptrs = ctx.scratch->alloc<uint8_t*>(static_cast<size_t>(4u) * e);
        r_ptrs = ctx.scratch->alloc<const uint8_t*>(static_cast<size_t>(4u) * n);
        if (!res_mat || !d_ptrs || !r_ptrs) return false;
        {
            Workspace::Scope den_scope(*ctx.scratch);
            Elem* const res_den = ctx.scratch->alloc<Elem>(en);
            if (res_den == nullptr) return false;
            for (uint32_t i = 0u; i < e; ++i) {
                const Elem wl = Traits::omega(ctx.L0[i]);
                Elem* const drow = res_den + static_cast<size_t>(i) * n;
                for (uint32_t k = 0u; k < n; ++k) {
                    drow[k] = static_cast<Elem>(wl ^ Traits::omega(ctx.sel_coords[other[k]]));
                }
            }
            Traits::batch_inv(res_den, res_mat, en);
        }
        for (uint32_t i = 0u; i < e; ++i) {
            const Elem dl = den_vec[i];
            Elem* const mrow = res_mat + static_cast<size_t>(i) * n;
            for (uint32_t k = 0u; k < n; ++k) mrow[k] = Traits::mul(Traits::mul(dl, u_vec[other[k]]), mrow[k]);
        }
    }

    // 5. L2-friendly tile width W_tile strictly inside existing Workspace (+0 B).
    size_t w_tile = std::min<size_t>(L, (q <= 64u) ? size_t{1024u} : size_t{512u});
    size_t pitch = 0u;
    const size_t total_rows = static_cast<size_t>(2u) * q + static_cast<size_t>(e);
    const size_t avail = aligned_remaining_bytes(*ctx.scratch);
    for (;;) {
        pitch = alias_free_row_stride(align_up(size_t{4u} * w_tile, kCacheLineBytes), kCacheLineBytes);
        size_t need = 0u;
        if (pitch > 0u && mul_checked(total_rows, pitch, need) && need + size_t{192u} <= avail) break;
        if (w_tile <= size_t{64u}) return false;
        w_tile = std::min<size_t>(L, std::max<size_t>(size_t{64u}, (w_tile / 2u) & ~size_t{63u}));
    }

    uint8_t* const A = ctx.scratch->alloc<uint8_t>(static_cast<size_t>(q) * pitch);
    uint8_t* const T_buf = ctx.scratch->alloc<uint8_t>(static_cast<size_t>(q) * pitch);
    uint8_t* const D_out = ctx.scratch->alloc<uint8_t>(static_cast<size_t>(e) * pitch);
    if (A == nullptr || T_buf == nullptr || D_out == nullptr) return false;

    for (uint32_t j = 0u; j < e; ++j) {
        sub_idx[j] = ctx.L0[j] & mask_q;
        out_rows[j] = D_out + static_cast<size_t>(j) * pitch;
    }

    const uint32_t num_chunks = (K + 255u) >> 8u;
    uint32_t gray_limit = 1u;
    while (gray_limit < num_chunks) gray_limit <<= 1u;

    auto load_planes = [&](bool is_rep, uint32_t idx, size_t b, const uint8_t* p[4]) noexcept {
        if (ctx.direct_wire) {
            const uint8_t* const base = (is_rep ? ctx.rep_wire_ptrs[ctx.sel_slots[idx]] : ctx.src_wire_ptrs[idx]) + b;
            p[0] = base; p[1] = base + L; p[2] = base + size_t{2u} * L; p[3] = base + size_t{3u} * L;
        } else {
            const uint32_t slot = is_rep ? ctx.sel_slots[idx] : ctx.st->src_slot[idx];
            const size_t roff = static_cast<size_t>(slot) * row_stride + b;
            p[0] = ctx.st->pool_plane[0] + roff; p[1] = ctx.st->pool_plane[1] + roff;
            p[2] = ctx.st->pool_plane[2] + roff; p[3] = ctx.st->pool_plane[3] + roff;
        }
    };

    // 6. Tiled payload pass over [0, L): interleaved row layout [p0(tw) | p2(tw) | p1(tw) | p3(tw)].
    for (size_t b = 0u; b < L; b += w_tile) {
        const size_t tw = std::min<size_t>(w_tile, L - b);
        const size_t H = size_t{2u} * tw, R = size_t{4u} * tw;

        auto row_scale_in = [&](uint8_t* d, const uint8_t* s, Elem c) noexcept {
            if constexpr (Traits::kTier == Tier::Tier16) {
                kt.scale_gf16(d, d + H, s, s + H, c, H);
            } else {
                uint8_t* const dd[4] = {d, d + H, d + tw, d + H + tw};
                const uint8_t* const ss[4] = {s, s + H, s + tw, s + H + tw};
                kt.scale_gf32(dd, ss, c, tw);
            }
        };
        auto row_madd_in = [&](uint8_t* d, const uint8_t* s, Elem c) noexcept {
            if constexpr (Traits::kTier == Tier::Tier16) {
                kt.mul_add_gf16(d, d + H, s, s + H, c, H);
            } else {
                uint8_t* const dd[4] = {d, d + H, d + tw, d + H + tw};
                const uint8_t* const ss[4] = {s, s + H, s + tw, s + H + tw};
                kt.mul_add_gf32(dd, ss, c, tw);
            }
        };
        auto shift_A = [&](uint32_t delta_coord) noexcept {
            const uint16_t delta16 = omega16(delta_coord);
            for (uint32_t j = 0u; j < lg; ++j) {
                const uint16_t w = eval_s_gf16(j, delta16);
                if (w == 0u) continue;
                const uint32_t h = uint32_t{1u} << j, step = h << 1u;
                for (uint32_t i = 0u; i < q; i += step) {
                    for (uint32_t v = i; v < i + h; ++v) {
                        uint8_t* const lo = A + static_cast<size_t>(v) * pitch;
                        const uint8_t* const up = lo + static_cast<size_t>(h) * pitch;
                        if ((w >> 8u) != 0u) kt.mul_add_gf16(lo, lo + H, up, up + H, w, H);
                        else kt.mul_add_gf8(lo, up, static_cast<uint8_t>(w), R);
                    }
                }
            }
        };

        // 6a. Gray-code 256-chunk source contraction into q-element novel-basis accumulator A.
        bool have_A = false;
        uint32_t cur_origin = 0u;
        for (uint32_t it = gray_limit; it-- > 0u;) {
            const uint32_t hi = (it ^ (it >> 1u)) << 8u;
            if (hi >= K) continue;
            const uint32_t chunk_end = std::min<uint32_t>(hi + 256u, K);
            for (uint32_t a = hi; a < chunk_end; a += q) {
                bool any_v = false;
                const uint32_t sub_end = std::min<uint32_t>(a + q, K);
                for (uint32_t y = a; y < sub_end; ++y) {
                    if (ctx.st->src_present[y] != 0u) { any_v = true; break; }
                }
                if (!any_v) continue;
                uint8_t* const V = have_A ? T_buf : A;
                for (uint32_t i = 0u; i < q; ++i) {
                    const uint32_t y = a + i;
                    uint8_t* const d = V + static_cast<size_t>(i) * pitch;
                    if (y < K && ctx.st->src_present[y] != 0u) {
#if defined(__GNUC__) || defined(__clang__)
                        if (y + 4u < sub_end && ctx.st->src_present[y + 4u] != 0u && ctx.direct_wire) {
                            const uint8_t* const pf = ctx.src_wire_ptrs[y + 4u] + b;
                            __builtin_prefetch(pf, 0, 3); __builtin_prefetch(pf + L, 0, 3);
                            __builtin_prefetch(pf + size_t{2u} * L, 0, 3); __builtin_prefetch(pf + size_t{3u} * L, 0, 3);
                        }
#endif
                        const uint8_t* sp[4];
                        load_planes(false, y, b, sp);
                        if constexpr (Traits::kTier == Tier::Tier16) {
                            kt.scale_gf16(d, d + H, sp[0], sp[1], inv_r_sys[y], tw);
                            kt.scale_gf16(d + tw, d + H + tw, sp[2], sp[3], inv_r_sys[y], tw);
                        } else {
                            uint8_t* const dd[4] = {d, d + H, d + tw, d + H + tw};
                            kt.scale_gf32(dd, sp, inv_r_sys[y], tw);
                        }
                    } else {
                        std::memset(d, 0, R);
                    }
                }
                kt.ifft_gf8(V, pitch, lg, omega8(a & 255u), 0u, R);
                if (!have_A) { have_A = true; cur_origin = hi; }
                else {
                    if (cur_origin != hi) { shift_A(hi ^ cur_origin); cur_origin = hi; }
                    for (uint32_t i = 0u; i < q; ++i) {
                        kt.xor_buf(A + static_cast<size_t>(i) * pitch, T_buf + static_cast<size_t>(i) * pitch, R);
                    }
                }
            }
        }
        if (!have_A) {
            for (uint32_t i = 0u; i < q; ++i) std::memset(A + static_cast<size_t>(i) * pitch, 0, R);
        } else if (cur_origin != 0u) {
            shift_A(cur_origin);
        }

        // 6b. Grid evaluation + repair injection + interpolation (h=1 identity, h=2 closed-form transport).
        uint8_t* const Z = (h_runs == 2u) ? T_buf : A;
        if (h_runs == 2u) {
            const Elem c0 = static_cast<Elem>(root1 ^ Elem{1u});
            const Elem c1 = static_cast<Elem>(root0 ^ Elem{1u});
            for (uint32_t t = 0u; t < m_run; ++t) {
                const uint8_t* const a0 = A + static_cast<size_t>(t) * pitch;
                const uint8_t* const a1 = A + static_cast<size_t>(m_run + t) * pitch;
                uint8_t* const z0 = Z + static_cast<size_t>(t) * pitch;
                uint8_t* const z1 = Z + static_cast<size_t>(m_run + t) * pitch;
                std::memcpy(z0, a0, R); row_madd_in(z0, a1, c0);
                std::memcpy(z1, a0, R); row_madd_in(z1, a1, c1);
            }
        }
        for (uint32_t g_i = 0u; g_i < h_runs; ++g_i) {
            uint8_t* const g_ptr = Z + static_cast<size_t>(g_i * m_run) * pitch;
            if (d_run > 0u) {
                if constexpr (Traits::kTier == Tier::Tier16) {
                    kt.fft_gf16(make_slab2(g_ptr, g_ptr + H, pitch), d_run, omega16(grid_base[g_i]), 0u, H);
                } else {
                    kt.fft_gf32(make_slab4(g_ptr, g_ptr + H, g_ptr + tw, g_ptr + H + tw, pitch),
                                d_run, omega32(grid_base[g_i]), 0u, tw);
                }
            }
            for (uint32_t r = 0u; r < m_run; ++r) {
                const uint32_t slot_j = g_i * m_run + r;
                uint8_t* const row = g_ptr + static_cast<size_t>(r) * pitch;
                row_scale_in(row, row, weight[slot_j]);
                if (col[slot_j] >= 0) {
                    const uint32_t ridx = static_cast<uint32_t>(col[slot_j]);
                    const Elem add_w = (h_runs == 2u) ? Traits::mul(u_vec[ridx], diff01) : u_vec[ridx];
                    const uint8_t* rp[4];
                    load_planes(true, ridx, b, rp);
                    if constexpr (Traits::kTier == Tier::Tier16) {
                        kt.mul_add_gf16(row, row + H, rp[0], rp[1], add_w, tw);
                        kt.mul_add_gf16(row + tw, row + H + tw, rp[2], rp[3], add_w, tw);
                    } else {
                        uint8_t* const dd[4] = {row, row + H, row + tw, row + H + tw};
                        kt.mul_add_gf32(dd, rp, add_w, tw);
                    }
                }
            }
            if (d_run > 0u) {
                if constexpr (Traits::kTier == Tier::Tier16) {
                    kt.ifft_gf16(make_slab2(g_ptr, g_ptr + H, pitch), d_run, omega16(grid_base[g_i]), 0u, H);
                } else {
                    kt.ifft_gf32(make_slab4(g_ptr, g_ptr + H, g_ptr + tw, g_ptr + H + tw, pitch),
                                 d_run, omega32(grid_base[g_i]), 0u, tw);
                }
            }
        }
        if (h_runs == 2u) {
            for (uint32_t t = 0u; t < m_run; ++t) {
                const uint8_t* const y0 = Z + static_cast<size_t>(t) * pitch;
                const uint8_t* const y1 = Z + static_cast<size_t>(m_run + t) * pitch;
                uint8_t* const j0 = A + static_cast<size_t>(t) * pitch;
                uint8_t* const j1 = A + static_cast<size_t>(m_run + t) * pitch;
                std::memcpy(j1, y0, R); kt.xor_buf(j1, y1, R); row_scale_in(j1, j1, inv_diff01);
                std::memcpy(j0, y0, R); row_madd_in(j0, j1, root0);
            }
        }

        // 6c. Evaluate J(X) at L0[0..e-1] via subfield fft_targets_gf16.
        const PlaneSlab work_t = make_slab2(T_buf, T_buf + H, pitch);
        const ConstPlaneSlab src_a = make_const_slab2(A, A + H, pitch);
        for (uint32_t i = 0u; i < e;) {
            const uint32_t hblk = ctx.L0[i] >> lg;
            uint32_t j = i + 1u;
            while (j < e && (ctx.L0[j] >> lg) == hblk) ++j;
            kt.fft_targets_gf16(work_t, src_a, lg, omega16(hblk << lg), sub_idx + i, j - i,
                                PlaneRows{{out_rows + i, nullptr, nullptr, nullptr}, H}, 0u, H);
            i = j;
        }

        // 6d. Partial-coverage native residual Cauchy multiply for the n unabsorbed repairs.
        if (n > 0u) {
            uint8_t** const d_p0 = d_ptrs; uint8_t** const d_p1 = d_ptrs + e;
            uint8_t** const d_p2 = d_ptrs + size_t{2u} * e; uint8_t** const d_p3 = d_ptrs + size_t{3u} * e;
            const uint8_t** const r_p0 = r_ptrs; const uint8_t** const r_p1 = r_ptrs + n;
            const uint8_t** const r_p2 = r_ptrs + size_t{2u} * n; const uint8_t** const r_p3 = r_ptrs + size_t{3u} * n;
            for (uint32_t i = 0u; i < e; ++i) {
                uint8_t* const row = D_out + static_cast<size_t>(i) * pitch;
                d_p0[i] = row; d_p1[i] = row + H; d_p2[i] = row + tw; d_p3[i] = row + H + tw;
            }
            for (uint32_t k = 0u; k < n; ++k) {
                const uint8_t* rp[4]; load_planes(true, other[k], b, rp);
                r_p0[k] = rp[0]; r_p1[k] = rp[1]; r_p2[k] = rp[2]; r_p3[k] = rp[3];
            }
            if constexpr (Traits::kTier == Tier::Tier16) {
                kt.matmul_gf16(PlaneRows{{d_p0, d_p1, nullptr, nullptr}, 0u}, e,
                               ConstPlaneRows{{r_p0, r_p1, nullptr, nullptr}, 0u}, n, res_mat, 0u, tw, true);
                kt.matmul_gf16(PlaneRows{{d_p2, d_p3, nullptr, nullptr}, 0u}, e,
                               ConstPlaneRows{{r_p2, r_p3, nullptr, nullptr}, 0u}, n, res_mat, 0u, tw, true);
            } else {
                kt.matmul_gf32(PlaneRows{{d_p0, d_p1, d_p2, d_p3}, 0u}, e,
                               ConstPlaneRows{{r_p0, r_p1, r_p2, r_p3}, 0u}, n, res_mat, 0u, tw, true);
            }
        }

        // 6e. Final output scaling D_{l_j} = g[j] * out[j] directly to out_src_ptrs[L0[j]].
        for (uint32_t j = 0u; j < e; ++j) {
            uint8_t* const out_pkt = ctx.out_src_ptrs[ctx.L0[j]] + b;
            const uint8_t* const row = D_out + static_cast<size_t>(j) * pitch;
            if constexpr (Traits::kTier == Tier::Tier16) {
                kt.scale_gf16(out_pkt, out_pkt + L, row, row + H, g_vec[j], tw);
                kt.scale_gf16(out_pkt + size_t{2u} * L, out_pkt + size_t{3u} * L,
                              row + tw, row + H + tw, g_vec[j], tw);
            } else {
                uint8_t* const dp[4] = {out_pkt, out_pkt + L, out_pkt + size_t{2u} * L, out_pkt + size_t{3u} * L};
                const uint8_t* const ss[4] = {row, row + H, row + tw, row + H + tw};
                kt.scale_gf32(dp, ss, g_vec[j], tw);
            }
        }
    }

    detail::fountain_diag_inc((h_runs == 2u) ? detail::kDiagUnsplitGridH2 : detail::kDiagUnsplitGrid);
    return true;
}

// Note: `regime` is the deterministic nominal regime classification (preserved across 1T/MT,
// stateful/borrowed, and opportunistic narrow-q aligned-grid acceleration; observed separately
// via kDiagUnsplitGrid / kDiagUnsplitGridH2 under test hooks).
template <typename Traits>
[[nodiscard]] Status dispatch_tier_decode(DecodeContext& ctx,
                                          FountainDecodeRegime regime,
                                          bool complete_block_fastpath) noexcept {
    if constexpr (Traits::kTier == Tier::Tier16 || Traits::kTier == Tier::Tier32) {
        if (!complete_block_fastpath && try_decode_unsplit_aligned_grid<Traits>(ctx)) {
            return Status::Ok;
        }
    }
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

// ============================================================================
// Pre-Mutation Borrowed Survivor-Overlap Preflight & Guaranteed-Safe Copy
//   Classifies surviving systematic copies in O(K log K) BEFORE writing a single
//   lost output byte, guaranteeing:
//     - Disjoint bounding boxes: zero-overhead parallel std::memcpy.
//     - Self-only partial overlaps: parallel std::memmove (0 staging RAM).
//     - Full two-pass staging in reclaimed post-decode scratch_ws whenever
//       need_copy * S fits (ALWAYS guaranteed at required_workspace_bytes;
//       handles arbitrary cross-row partial cycles like {A, B} -> {B+1, A+1}!).
//     - Exact buffer permutations on tight custom < 1x ws: O(K)-RAM stripe stage.
//     - Verified monotonic directional overlap on tight custom < 1x ws:
//       strictly 1T serial std::memmove in dependency-safe global order.
//     - Genuinely undersized custom ws on non-monotonic partial cross-row cycle:
//       returns WorkspaceTooSmall BEFORE mutating a single byte of out_src_ptrs!
// ============================================================================

struct DstInterval {
    std::uintptr_t da = 0u;
    std::uintptr_t de = 0u;
    uint32_t idx = 0u;
};

void sort_dst_intervals(DstInterval* a, uint32_t n) noexcept {
    if (n <= 1u) {
        return;
    }
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; ++i) {
            const DstInterval key = a[i];
            uint32_t j = i;
            while (j > 0u && a[j - 1u].da > key.da) {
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
            if (a[left].da > a[largest].da) {
                largest = left;
            }
            const uint32_t right = left + 1u;
            if (right < count && a[right].da > a[largest].da) {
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

enum class SurvivorCopyMode : uint8_t {
    None = 0u,
    DisjointMemcpy,
    SelfMemmove,
    FullStage,
    StripeStage,
    SerialDescMemmove,
    SerialAscMemmove,
};

struct SurvivorCopyPlan {
    SurvivorCopyMode mode = SurvivorCopyMode::None;
    uint32_t need_copy = 0u;
};

[[nodiscard]] Status preflight_borrowed_survivors(const detail::FountainDecoderState* state,
                                                  uint8_t* const* out_src_ptrs,
                                                  const BorrowedWireInputs* borrowed,
                                                  Workspace& scratch_ws,
                                                  SurvivorCopyPlan& out_plan) noexcept {
    out_plan = SurvivorCopyPlan{};
    if (borrowed == nullptr) {
        return Status::Ok;
    }
    const uint32_t K = state->k;
    const size_t S = state->packet_bytes;
    const size_t post_avail = aligned_remaining_bytes(scratch_ws);

    std::uintptr_t in_lo = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t in_hi = 0u;
    std::uintptr_t out_lo = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t out_hi = 0u;
    uint32_t need_copy = 0u;

    for (uint32_t m = 0u; m < K; ++m) {
        if (state->src_present[m] == 0u) {
            continue;
        }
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

    out_plan.need_copy = need_copy;
    if (need_copy == 0u) {
        out_plan.mode = SurvivorCopyMode::None;
        return Status::Ok;
    }
    if (!(out_lo < in_hi && in_lo < out_hi)) {
        out_plan.mode = SurvivorCopyMode::DisjointMemcpy;
        return Status::Ok;
    }

    // Fast O(K) per-buffer bounding-box test: handles scattered heap input buffers alongside a
    // contiguous output buffer (or vice versa) with ZERO O(K log K) sorting and ZERO scratch!
    bool any_in_hits_out_bbox = false;
    bool any_out_hits_in_bbox = false;
    for (uint32_t m = 0u; m < K; ++m) {
        if (state->src_present[m] == 0u) {
            continue;
        }
        uint8_t* const dst = out_src_ptrs[m];
        const uint8_t* const src = borrowed->src_ptrs[m];
        if (dst == nullptr || dst == src) {
            continue;
        }
        const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src);
        const std::uintptr_t se =
            (sa <= std::numeric_limits<std::uintptr_t>::max() - S)
                ? (sa + S)
                : std::numeric_limits<std::uintptr_t>::max();
        if (sa < out_hi && out_lo < se) {
            any_in_hits_out_bbox = true;
        }
        const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst);
        const std::uintptr_t de =
            (da <= std::numeric_limits<std::uintptr_t>::max() - S)
                ? (da + S)
                : std::numeric_limits<std::uintptr_t>::max();
        if (da < in_hi && in_lo < de) {
            any_out_hits_in_bbox = true;
        }
        if (any_in_hits_out_bbox && any_out_hits_in_bbox) {
            break;
        }
    }
    if (!any_in_hits_out_bbox || !any_out_hits_in_bbox) {
        out_plan.mode = SurvivorCopyMode::DisjointMemcpy;
        return Status::Ok;
    }

    size_t full_stage_bytes = 0u;
    const bool can_full_stage =
        mul_checked(static_cast<size_t>(need_copy), S, full_stage_bytes) &&
        full_stage_bytes <= post_avail;

    // Classify overlap graph in O(need_copy log need_copy) inside a transient scope.
    Workspace::Scope pf_scope(scratch_ws);
    uint32_t* const idx_arr = scratch_ws.alloc<uint32_t>(need_copy);
    DstInterval* const dst_iv = scratch_ws.alloc<DstInterval>(need_copy);
    if (!idx_arr || !dst_iv) {
        if (can_full_stage) {
            out_plan.mode = SurvivorCopyMode::FullStage;
            return Status::Ok;
        }
        return Status::WorkspaceTooSmall;
    }

    uint32_t pos = 0u;
    for (uint32_t m = 0u; m < K; ++m) {
        if (state->src_present[m] == 0u) {
            continue;
        }
        uint8_t* const dst = out_src_ptrs[m];
        const uint8_t* const src = borrowed->src_ptrs[m];
        if (dst == nullptr || dst == src) {
            continue;
        }
        const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst);
        const std::uintptr_t de =
            (da <= std::numeric_limits<std::uintptr_t>::max() - S)
                ? (da + S)
                : std::numeric_limits<std::uintptr_t>::max();
        idx_arr[pos] = m;
        dst_iv[pos] = DstInterval{da, de, pos};
        ++pos;
    }
    sort_dst_intervals(dst_iv, need_copy);

    bool dst_disjoint = true;
    for (uint32_t i = 1u; i < need_copy; ++i) {
        if (dst_iv[i - 1u].de > dst_iv[i].da) {
            dst_disjoint = false;
            break;
        }
    }
    if (!dst_disjoint) {
        if (can_full_stage) {
            out_plan.mode = SurvivorCopyMode::FullStage;
            return Status::Ok;
        }
        return Status::WorkspaceTooSmall;
    }

    bool any_cross = false;
    bool any_partial_overlap = false;
    bool desc_safe = true;
    bool asc_safe = true;
    for (uint32_t k = 0u; k < need_copy; ++k) {
        const uint32_t m = idx_arr[k];
        const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(borrowed->src_ptrs[m]);
        const std::uintptr_t se =
            (sa <= std::numeric_limits<std::uintptr_t>::max() - S)
                ? (sa + S)
                : std::numeric_limits<std::uintptr_t>::max();
        const std::uintptr_t da_self = reinterpret_cast<std::uintptr_t>(out_src_ptrs[m]);

        // Binary search first dst interval with de > sa.
        uint32_t lo = 0u;
        uint32_t hi = need_copy;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (dst_iv[mid].de <= sa) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        for (uint32_t p = lo; p < need_copy && dst_iv[p].da < se; ++p) {
            if (dst_iv[p].da != sa) {
                any_partial_overlap = true;
            }
            const uint32_t j = dst_iv[p].idx;
            if (j != k) {
                any_cross = true;
                if (dst_iv[p].da > da_self) {
                    desc_safe = false;
                }
                if (dst_iv[p].da < da_self) {
                    asc_safe = false;
                }
            }
        }
    }

    if (!any_cross) {
        out_plan.mode = SurvivorCopyMode::SelfMemmove;
        return Status::Ok;
    }
    if (can_full_stage) {
        out_plan.mode = SurvivorCopyMode::FullStage;
        return Status::Ok;
    }
    size_t iv_bytes = 0u;
    const bool can_iv =
        mul_checked(static_cast<size_t>(need_copy), sizeof(DstInterval), iv_bytes) &&
        iv_bytes <= std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) &&
        align_up(iv_bytes, kWorkspaceAlignment) <= post_avail;
    if (!any_partial_overlap &&
        align_up(static_cast<size_t>(need_copy), kWorkspaceAlignment) <= post_avail) {
        out_plan.mode = SurvivorCopyMode::StripeStage;
        return Status::Ok;
    }
    if (desc_safe && can_iv) {
        out_plan.mode = SurvivorCopyMode::SerialDescMemmove;
        return Status::Ok;
    }
    if (asc_safe && can_iv) {
        out_plan.mode = SurvivorCopyMode::SerialAscMemmove;
        return Status::Ok;
    }
    return Status::WorkspaceTooSmall;
}

[[nodiscard]] inline uint32_t compute_copy_threads_impl(const FountainConfig& config,
                                                        ParallelForFn parallel_for,
                                                        uint64_t total_bytes) noexcept {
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
}

inline void execute_borrowed_survivor_copy_impl(const detail::FountainDecoderState* state,
                                                const FountainConfig& config,
                                                uint8_t* const* out_src_ptrs,
                                                const BorrowedWireInputs* borrowed,
                                                const SurvivorCopyPlan& surv_plan,
                                                ParallelForFn parallel_for,
                                                Workspace& scratch_ws) noexcept {
    if (borrowed == nullptr || surv_plan.mode == SurvivorCopyMode::None) {
        return;
    }
    const uint32_t K = state->k;
    const size_t S = state->packet_bytes;
    const uint32_t need_copy = surv_plan.need_copy;
    const uint64_t total_copy_bytes =
        mul_sat_u64(static_cast<uint64_t>(need_copy), static_cast<uint64_t>(S));
    const uint32_t copy_threads = compute_copy_threads_impl(config, parallel_for, total_copy_bytes);

    if (surv_plan.mode == SurvivorCopyMode::DisjointMemcpy ||
        surv_plan.mode == SurvivorCopyMode::SelfMemmove) {
        const bool use_memmove = (surv_plan.mode == SurvivorCopyMode::SelfMemmove);
        auto copy_one = [&](uint32_t m) noexcept {
            uint8_t* const dst = out_src_ptrs[m];
            const uint8_t* const src = borrowed->src_ptrs[m];
            if (dst != nullptr && dst != src) {
                if (use_memmove) {
                    std::memmove(dst, src, S);
                } else {
                    std::memcpy(dst, src, S);
                }
            }
        };
        if (copy_threads > 1u && need_copy > 1u) {
            if (need_copy == K) {
                const size_t chunks = std::min<size_t>(static_cast<size_t>(K),
                                                       static_cast<size_t>(copy_threads));
                parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                    const size_t q = static_cast<size_t>(K) / chunks;
                    const size_t r = static_cast<size_t>(K) % chunks;
                    const size_t tb = cb * q + std::min(cb, r);
                    const size_t te = ce * q + std::min(ce, r);
                    for (size_t m = tb; m < te; ++m) {
                        copy_one(static_cast<uint32_t>(m));
                    }
                });
                return;
            }
            Workspace::Scope idx_scope(scratch_ws);
            uint32_t* const cidx = scratch_ws.alloc<uint32_t>(need_copy);
            if (cidx != nullptr) {
                uint32_t pos = 0u;
                for (uint32_t m = 0u; m < K; ++m) {
                    if (state->src_present[m] != 0u && out_src_ptrs[m] != nullptr &&
                        out_src_ptrs[m] != borrowed->src_ptrs[m]) {
                        cidx[pos++] = m;
                    }
                }
                const size_t chunks = std::min<size_t>(static_cast<size_t>(need_copy),
                                                       static_cast<size_t>(copy_threads));
                parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                    const size_t q = static_cast<size_t>(need_copy) / chunks;
                    const size_t r = static_cast<size_t>(need_copy) % chunks;
                    const size_t tb = cb * q + std::min(cb, r);
                    const size_t te = ce * q + std::min(ce, r);
                    for (size_t i = tb; i < te; ++i) {
                        copy_one(cidx[i]);
                    }
                });
                return;
            }
        }
        for (uint32_t m = 0u; m < K; ++m) {
            if (state->src_present[m] != 0u) {
                copy_one(m);
            }
        }
        return;
    }

    Workspace::Scope copy_scope(scratch_ws);

    if (surv_plan.mode == SurvivorCopyMode::FullStage) {
        const size_t stage_bytes = static_cast<size_t>(need_copy) * S;
        uint8_t* const stage_buf =
            static_cast<uint8_t*>(scratch_ws.alloc_bytes(stage_bytes, kWorkspaceAlignment));
        uint32_t* const copy_idx = (copy_threads > 1u && need_copy > 1u)
                                       ? scratch_ws.alloc<uint32_t>(need_copy)
                                       : nullptr;
        if (copy_idx != nullptr) {
            uint32_t pos = 0u;
            for (uint32_t m = 0u; m < K; ++m) {
                if (state->src_present[m] != 0u && out_src_ptrs[m] != nullptr &&
                    out_src_ptrs[m] != borrowed->src_ptrs[m]) {
                    copy_idx[pos++] = m;
                }
            }
            const size_t chunks = std::min<size_t>(static_cast<size_t>(need_copy),
                                                   static_cast<size_t>(copy_threads));
            parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t q = static_cast<size_t>(need_copy) / chunks;
                const size_t r = static_cast<size_t>(need_copy) % chunks;
                const size_t tb = cb * q + std::min(cb, r);
                const size_t te = ce * q + std::min(ce, r);
                for (size_t i = tb; i < te; ++i) {
                    std::memcpy(stage_buf + i * S, borrowed->src_ptrs[copy_idx[i]], S);
                }
            });
            parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                const size_t q = static_cast<size_t>(need_copy) / chunks;
                const size_t r = static_cast<size_t>(need_copy) % chunks;
                const size_t tb = cb * q + std::min(cb, r);
                const size_t te = ce * q + std::min(ce, r);
                for (size_t i = tb; i < te; ++i) {
                    std::memcpy(out_src_ptrs[copy_idx[i]], stage_buf + i * S, S);
                }
            });
        } else {
            size_t pos = 0u;
            for (uint32_t m = 0u; m < K; ++m) {
                if (state->src_present[m] != 0u && out_src_ptrs[m] != nullptr &&
                    out_src_ptrs[m] != borrowed->src_ptrs[m]) {
                    std::memcpy(stage_buf + pos * S, borrowed->src_ptrs[m], S);
                    ++pos;
                }
            }
            pos = 0u;
            for (uint32_t m = 0u; m < K; ++m) {
                if (state->src_present[m] != 0u && out_src_ptrs[m] != nullptr &&
                    out_src_ptrs[m] != borrowed->src_ptrs[m]) {
                    std::memcpy(out_src_ptrs[m], stage_buf + pos * S, S);
                    ++pos;
                }
            }
        }
        return;
    }

    if (surv_plan.mode == SurvivorCopyMode::StripeStage) {
        const size_t avail = aligned_remaining_bytes(scratch_ws);
        const size_t stripe_w = std::min<size_t>(
            S, std::max<size_t>(size_t{1u}, avail / static_cast<size_t>(need_copy)));
        uint8_t* const stage_buf = static_cast<uint8_t*>(scratch_ws.alloc_bytes(
            static_cast<size_t>(need_copy) * stripe_w, kWorkspaceAlignment));
        for (size_t off = 0u; off < S; off += stripe_w) {
            const size_t cw = std::min<size_t>(stripe_w, S - off);
            size_t pos = 0u;
            for (uint32_t m = 0u; m < K; ++m) {
                if (state->src_present[m] != 0u && out_src_ptrs[m] != nullptr &&
                    out_src_ptrs[m] != borrowed->src_ptrs[m]) {
                    std::memcpy(stage_buf + pos * cw, borrowed->src_ptrs[m] + off, cw);
                    ++pos;
                }
            }
            pos = 0u;
            for (uint32_t m = 0u; m < K; ++m) {
                if (state->src_present[m] != 0u && out_src_ptrs[m] != nullptr &&
                    out_src_ptrs[m] != borrowed->src_ptrs[m]) {
                    std::memcpy(out_src_ptrs[m] + off, stage_buf + pos * cw, cw);
                    ++pos;
                }
            }
        }
        return;
    }

    // SerialDescMemmove or SerialAscMemmove: strictly 1T serial global-ordered std::memmove!
    DstInterval* const dst_iv = scratch_ws.alloc<DstInterval>(need_copy);
    uint32_t pos = 0u;
    for (uint32_t m = 0u; m < K; ++m) {
        if (state->src_present[m] != 0u && out_src_ptrs[m] != nullptr &&
            out_src_ptrs[m] != borrowed->src_ptrs[m]) {
            const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(out_src_ptrs[m]);
            dst_iv[pos++] = DstInterval{da, da, m};
        }
    }
    sort_dst_intervals(dst_iv, need_copy);
    if (surv_plan.mode == SurvivorCopyMode::SerialDescMemmove) {
        for (uint32_t i = need_copy; i-- > 0u;) {
            const uint32_t m = dst_iv[i].idx;
            std::memmove(out_src_ptrs[m], borrowed->src_ptrs[m], S);
        }
    } else {
        for (uint32_t i = 0u; i < need_copy; ++i) {
            const uint32_t m = dst_iv[i].idx;
            std::memmove(out_src_ptrs[m], borrowed->src_ptrs[m], S);
        }
    }
}

inline void partition_repair_blocks_impl(uint32_t K,
                                         uint32_t T,
                                         uint32_t log_t,
                                         uint32_t num_sys,
                                         uint32_t e0,
                                         const uint32_t* S0,
                                         const uint32_t* L0,
                                         const uint32_t* sel_coords,
                                         const BlockRange* all_blocks,
                                         uint32_t total_blocks,
                                         Tier work_tier,
                                         IsaLevel isa,
                                         const FountainConfig& config,
                                         Workspace& scratch_ws,
                                         BlockRange* dense_blocks,
                                         uint32_t& num_dense_blocks,
                                         uint32_t* sparse_indices,
                                         uint32_t& k_s) noexcept {
    num_dense_blocks = 0u;
    k_s = 0u;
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
            uint64_t single_blk_memo[32]{};
            uint8_t single_blk_seen[32]{};
            uint64_t min_blk_cost = std::numeric_limits<uint64_t>::max();
            uint32_t max_blk_count = 0u;
            for (uint32_t bi = 0u; bi < total_blocks; ++bi) {
                const BlockRange br = all_blocks[bi];
                uint64_t blk_cost = 0ull;
                const uint32_t band = (br.blk > 0u) ? (log_t + floor_log2(br.blk)) : 0u;
                if (br.count == 1u && br.blk > 0u && T > 4u && band < 32u) {
                    if (single_blk_seen[band] != 0u) {
                        blk_cost = single_blk_memo[band];
                    } else {
                        blk_cost = estimate_dense_block_cost(
                            br.blk, sel_coords, br.start_idx, br.count, log_t, work_tier, isa);
                        single_blk_memo[band] = blk_cost;
                        single_blk_seen[band] = 1u;
                    }
                } else {
                    blk_cost = estimate_dense_block_cost(br.blk, sel_coords, br.start_idx,
                                                         br.count, log_t, work_tier, isa);
                }
                if (blk_cost < min_blk_cost) {
                    min_blk_cost = blk_cost;
                }
                if (br.count > max_blk_count) {
                    max_blk_count = br.count;
                }
                bcosts[bi] = BlockCostEntry{blk_cost, br.count, bi};
            }

            const uint64_t p_planes = static_cast<uint64_t>(tier_planes(work_tier));
            const uint64_t fmul = tier_full_mul_weight(work_tier);
            const uint64_t first_dense_xor_save =
                (num_sys == 0u) ? mul_sat_u64(p_planes, static_cast<uint64_t>(T)) : 0ull;
            const uint64_t out_eval_cost = estimate_shift0_eval_cost(L0, e0, log_t, work_tier);
            const uint64_t fin_base =
                estimate_c2_finish_base_cost(out_eval_cost, e0, log_t, work_tier);
            uint64_t block0_cost = 0ull;
            if (num_sys > 0u) {
                const uint64_t b0_raw =
                    estimate_dense_block_cost(0u, S0, 0u, num_sys, log_t, work_tier, isa);
                const uint64_t pt_u64 = mul_sat_u64(p_planes, static_cast<uint64_t>(T));
                const uint64_t b0_ifft = (b0_raw >= pt_u64) ? (b0_raw - pt_u64) : 0ull;
                block0_cost = add_sat_u64(b0_ifft, mul_sat_u64(2ull, pt_u64));
            }
            const uint64_t step2_fixed = add_sat_u64(
                block0_cost,
                add_sat_u64(out_eval_cost, mul_sat_u64(static_cast<uint64_t>(e0), fmul)));
            const uint32_t tau_c1 = config.sparse_direct_max_count;
            const bool midpoint_eligible =
                (K >= 32u && e0 > tau_c1 &&
                 static_cast<uint64_t>(e0) * 100ull >=
                     static_cast<uint64_t>(K) * static_cast<uint64_t>(kMidpointMinLossPct));
            const bool midpoint_need_upper = (e0 > 0u && L0[e0 - 1u] >= (T >> 1u));
            const uint64_t midpoint_cost =
                midpoint_eligible
                    ? estimate_midpoint_cost(K, e0, log_t, midpoint_need_upper, work_tier)
                    : 0ull;

            auto eval_partition_cost = [&](uint32_t num_d,
                                           uint64_t raw_d_cost,
                                           uint32_t k_dense) noexcept -> uint64_t {
                const uint32_t k_sp = e0 - k_dense;
                if (num_d == 0u && midpoint_eligible) {
                    return midpoint_cost;
                }
                uint64_t eff_d =
                    (num_d > 0u && raw_d_cost >= first_dense_xor_save)
                        ? (raw_d_cost - first_dense_xor_save)
                        : raw_d_cost;
                if (work_tier == Tier::Tier32 && num_d > 16u) {
                    eff_d = add_sat_u64(eff_d, eff_d >> 1u);
                }
                const bool has_poly = (num_sys > 0u) || (num_d > 0u);
                const uint64_t poly_fixed = has_poly ? step2_fixed : 0ull;

                uint64_t sp_cost = 0ull;
                if (k_sp > 0u) {
                    if (std::min<uint32_t>(k_sp, e0) <= tau_c1) {
                        sp_cost =
                            mul_sat_u64(mul_sat_u64(static_cast<uint64_t>(e0),
                                                    static_cast<uint64_t>(k_sp)),
                                        mul_sat_u64(fmul, 3ull)) /
                            4ull;
                    } else {
                        const uint64_t k_pad_save =
                            mul_sat_u64(static_cast<uint64_t>(k_sp), p_planes);
                        const uint64_t fin =
                            (fin_base > k_pad_save) ? (fin_base - k_pad_save) : 0ull;
                        const uint64_t hyb_asp =
                            (num_d > 0u) ? mul_sat_u64(static_cast<uint64_t>(T), p_planes) : 0ull;
                        sp_cost = add_sat_u64(
                            add_sat_u64(estimate_c2_merge_cost(k_sp, work_tier), fin), hyb_asp);
                    }
                }
                return add_sat_u64(poly_fixed, add_sat_u64(eff_d, sp_cost));
            };

            uint64_t best_cost = eval_partition_cost(0u, 0ull, 0u);
            uint32_t best_ratio_d = 0u;
            if (min_blk_cost < add_sat_u64(best_cost, first_dense_xor_save)) {
                make_block_cost_min_heap(bcosts, total_blocks, block_cost_ratio_less);
                uint64_t pref_d = 0ull;
                uint32_t k_dense = 0u;
                for (uint32_t num_d = 1u; num_d <= total_blocks; ++num_d) {
                    const uint32_t heap_end = total_blocks - num_d;
                    std::swap(bcosts[0], bcosts[heap_end]);
                    block_cost_min_heap_sift(bcosts, 0u, heap_end, block_cost_ratio_less);
                    pref_d = add_sat_u64(pref_d, bcosts[heap_end].cost);
                    k_dense += bcosts[heap_end].count;
                    if (pref_d >= add_sat_u64(best_cost, first_dense_xor_save)) {
                        break;
                    }
                    const uint64_t tot = eval_partition_cost(num_d, pref_d, k_dense);
                    if (tot < best_cost) {
                        best_cost = tot;
                        best_ratio_d = num_d;
                    }
                }
                for (uint32_t j = 0u; j < best_ratio_d; ++j) {
                    is_dense_blk[bcosts[total_blocks - 1u - j].blk_idx] = 1u;
                }
            }

            if (e0 > tau_c1 && tau_c1 > 0u) {
                bool use_single_blk = false;
                uint32_t best_single_blk_idx = 0u;
                if (e0 - max_blk_count <= tau_c1) {
                    for (uint32_t i = 0u; i < total_blocks; ++i) {
                        if (e0 - bcosts[i].count <= tau_c1) {
                            const uint64_t tot =
                                eval_partition_cost(1u, bcosts[i].cost, bcosts[i].count);
                            if (tot < best_cost ||
                                (tot == best_cost && use_single_blk &&
                                 bcosts[i].blk_idx < best_single_blk_idx)) {
                                best_cost = tot;
                                use_single_blk = true;
                                best_single_blk_idx = bcosts[i].blk_idx;
                            }
                        }
                    }
                }

                bool use_abs_prefix = false;
                uint32_t best_abs_d = 0u;
                if (max_blk_count > 1u &&
                    min_blk_cost < add_sat_u64(best_cost, first_dense_xor_save)) {
                    make_block_cost_min_heap(bcosts, total_blocks, block_cost_abs_less);
                    uint64_t abs_pref_d = 0ull;
                    uint32_t abs_k_dense = 0u;
                    for (uint32_t num_d = 1u; num_d <= total_blocks; ++num_d) {
                        const uint32_t heap_end = total_blocks - num_d;
                        std::swap(bcosts[0], bcosts[heap_end]);
                        block_cost_min_heap_sift(bcosts, 0u, heap_end, block_cost_abs_less);
                        abs_pref_d = add_sat_u64(abs_pref_d, bcosts[heap_end].cost);
                        abs_k_dense += bcosts[heap_end].count;
                        if (abs_pref_d >= add_sat_u64(best_cost, first_dense_xor_save)) {
                            break;
                        }
                        const uint64_t tot = eval_partition_cost(num_d, abs_pref_d, abs_k_dense);
                        if (tot < best_cost) {
                            best_cost = tot;
                            use_abs_prefix = true;
                            use_single_blk = false;
                            best_abs_d = num_d;
                        }
                    }
                }

                if (use_abs_prefix) {
                    std::memset(is_dense_blk, 0, total_blocks);
                    for (uint32_t j = 0u; j < best_abs_d; ++j) {
                        is_dense_blk[bcosts[total_blocks - 1u - j].blk_idx] = 1u;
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

    // 1. Validate output buffers for ALL lost source packets up front.
    for (uint32_t i = 0u; i < K; ++i) {
        if (state->src_present[i] == 0u && out_src_ptrs[i] == nullptr) {
            return Status::InvalidArgument;
        }
    }

    // 2. Pre-mutation survivor-overlap preflight (MUST succeed before writing a single output byte!).
    SurvivorCopyPlan surv_plan{};
    if (borrowed != nullptr) {
        const Status pf_st = preflight_borrowed_survivors(state, out_src_ptrs, borrowed,
                                                          scratch_ws, surv_plan);
        if (!is_ok(pf_st)) {
            return pf_st;
        }
    }

    // Pack surviving systematic packets from read-only pool_plane[src_slot[m]] into out_src_ptrs[m]
    // (skipping nullptr survivors). Shards densely over active S_0 indices so all threads stay busy!
    auto pack_survivors_from_pool = [&]() noexcept {
        if (received_source_count == 0u) {
            return;
        }
        const uint64_t total_pack_bytes =
            mul_sat_u64(static_cast<uint64_t>(received_source_count), static_cast<uint64_t>(S));
        const uint32_t pack_threads =
            compute_copy_threads_impl(config, parallel_for, total_pack_bytes);
        auto pack_one = [&](uint32_t m) noexcept {
            uint8_t* const dst = out_src_ptrs[m];
            if (dst == nullptr) {
                return;
            }
            const size_t row_off = static_cast<size_t>(state->src_slot[m]) * row_stride;
            fountain_pack_from_planes(state->pool_plane[0] + row_off,
                                      state->pool_plane[1] + row_off,
                                      state->pool_plane[2] + row_off,
                                      state->pool_plane[3] + row_off,
                                      S, S, dst);
        };
        if (pack_threads > 1u && received_source_count > 1u) {
            if (received_source_count == K) {
                const size_t chunks = std::min<size_t>(static_cast<size_t>(K),
                                                       static_cast<size_t>(pack_threads));
                parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                    const size_t q = static_cast<size_t>(K) / chunks;
                    const size_t r = static_cast<size_t>(K) % chunks;
                    const size_t tb = cb * q + std::min(cb, r);
                    const size_t te = ce * q + std::min(ce, r);
                    for (size_t m = tb; m < te; ++m) {
                        pack_one(static_cast<uint32_t>(m));
                    }
                });
                return;
            }
            Workspace::Scope idx_scope(scratch_ws);
            uint32_t* const s0_idx = scratch_ws.alloc<uint32_t>(received_source_count);
            if (s0_idx != nullptr) {
                uint32_t pos = 0u;
                for (uint32_t m = 0u; m < K; ++m) {
                    if (state->src_present[m] != 0u) {
                        s0_idx[pos++] = m;
                    }
                }
                const size_t chunks = std::min<size_t>(static_cast<size_t>(received_source_count),
                                                       static_cast<size_t>(pack_threads));
                parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
                    const size_t q = static_cast<size_t>(received_source_count) / chunks;
                    const size_t r = static_cast<size_t>(received_source_count) % chunks;
                    const size_t tb = cb * q + std::min(cb, r);
                    const size_t te = ce * q + std::min(ce, r);
                    for (size_t i = tb; i < te; ++i) {
                        pack_one(s0_idx[i]);
                    }
                });
                return;
            }
        }
        for (uint32_t m = 0u; m < K; ++m) {
            if (state->src_present[m] != 0u) {
                pack_one(m);
            }
        }
    };

    // Execute the preflight-verified borrowed survivor copy plan using reclaimed scratch_ws!
    auto execute_borrowed_survivor_copy = [&]() noexcept {
        execute_borrowed_survivor_copy_impl(state, config, out_src_ptrs, borrowed, surv_plan,
                                            parallel_for, scratch_ws);
    };

    // Zero-loss fastpath: e_0 == 0.
    if (e0 == 0u) {
        if (borrowed != nullptr) {
            execute_borrowed_survivor_copy();
        } else {
            pack_survivors_from_pool();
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

    FountainDecodeRegime regime = FountainDecodeRegime::RegimeB_Dense;
    Tier work_tier = Tier::Tier8;
    uint32_t num_dense_blocks = 0u;
    uint32_t k_s = 0u;
    uint32_t max_coord = 0u;

    // Inner decode scope: ALL transform scratch is reclaimed upon exit BEFORE
    // execute_borrowed_survivor_copy() runs, guaranteeing full scratch_ws availability!
    {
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
            if (borrowed != nullptr) {
                sel_slots[b] = pairs[b].slot;
            } else {
                const uint32_t pslot = state->rep_phys_slot[pairs[b].slot];
                if (pslot == kNoPhysSlot) {
                    return Status::InternalError;
                }
                sel_slots[b] = pslot;
            }
        }

        max_coord = std::max<uint32_t>(T - 1u, sel_coords[e0 - 1u]);
        work_tier = tier_for_coord(max_coord);
        const KernelTable& kt = get_kernels();

        BlockRange* const all_blocks = scratch_ws.alloc<BlockRange>(e0);
        BlockRange* const dense_blocks = scratch_ws.alloc<BlockRange>(e0);
        uint32_t* const sparse_indices = scratch_ws.alloc<uint32_t>(e0);
        if (!all_blocks || !dense_blocks || !sparse_indices) {
            return Status::WorkspaceTooSmall;
        }

        uint32_t total_blocks = 0u;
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
        partition_repair_blocks_impl(K, T, log_t, num_sys, e0, S0, L0, sel_coords, all_blocks,
                                     total_blocks, work_tier, kt.isa, config, scratch_ws,
                                     dense_blocks, num_dense_blocks, sparse_indices, k_s);

        const uint32_t eff_tau_direct =
            (config.direct_cauchy_max_erasures == FountainConfig::kAutoThreshold)
                ? thresholds::mode1_tau_direct(K, S, kt.isa)
                : config.direct_cauchy_max_erasures;
        const uint32_t eff_tau_residual =
            (config.residual_fastpath_max_erasures == FountainConfig::kAutoThreshold)
                ? thresholds::mode1_tau_residual(K, kt.isa)
                : config.residual_fastpath_max_erasures;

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

        if (work_tier == Tier::Tier16 || work_tier == Tier::Tier32) {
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
        ctx.out_src_ptrs = out_src_ptrs;
        if (borrowed != nullptr) {
            ctx.direct_wire = true;
            ctx.src_wire_ptrs = borrowed->src_ptrs;
            ctx.rep_wire_ptrs = borrowed->rep_ptrs;
            ctx.rep_wire_lens = borrowed->rep_lens;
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
    }

    // All lost packets L_0 are now written directly into out_src_ptrs[L_0], and decode_scope
    // has reclaimed 100% of scratch_ws! Now emit surviving systematic packets S_0.
    if (borrowed != nullptr) {
        execute_borrowed_survivor_copy();
    } else {
        pack_survivors_from_pool();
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

// Immortal .bss sentinel assigned to `state_` on successful borrowed `decode_block()` exit:
// guarantees zero dangling pointer into caller's one-shot `Workspace` if `ws` is destroyed or
// reused for another decoder (BUG-01 P0), while preserving `initialized() == true`,
// `can_decode() == false`, and inspectable diagnostics.
constexpr detail::FountainDecoderState make_borrowed_done_sentinel() noexcept {
    detail::FountainDecoderState s{};
    s.planes_populated = false;
    return s;
}
constinit detail::FountainDecoderState g_borrowed_done_sentinel = make_borrowed_done_sentinel();

// Shared borrowed one-shot workspace sizer for `required_workspace_bytes()` (with
// `overlap_stage_payload = K * S`) and `required_disjoint_decode_block_workspace_bytes()`
// (with `overlap_stage_payload = 0`, reserving only `DstInterval[K] + uint32_t[K]` overlap
// classification for interleaved-bounding-box disjoint buffers).
[[nodiscard]] size_t compute_borrowed_workspace_bytes_from_parts(
    size_t k_u8,
    size_t k_u32,
    size_t hash_bytes,
    size_t hash_used_bytes,
    size_t k_ptrs,
    size_t k_sizes,
    size_t k_iv,
    size_t scratch_bytes,
    size_t overlap_stage_payload) noexcept {
    size_t overlap_bytes = 0u;
    if (overlap_stage_payload > 0u && !aligned_add_checked(overlap_bytes, overlap_stage_payload)) {
        return 0u;
    }
    if (!aligned_add_checked(overlap_bytes, k_iv) ||
        !aligned_add_checked(overlap_bytes, k_u32) ||
        !aligned_add_checked(overlap_bytes, size_t{2048u})) {
        return 0u;
    }

    size_t borrowed_total = 0u;
    if (!aligned_add_checked(borrowed_total, sizeof(detail::FountainDecoderState)) ||
        !aligned_add_checked(borrowed_total, k_u8) ||             // src_present
        !aligned_add_checked(borrowed_total, k_u32) ||            // rep_packet_id
        !aligned_add_checked(borrowed_total, k_u32) ||            // rep_coord
        !aligned_add_checked(borrowed_total, k_u32) ||            // rep_heap
        !aligned_add_checked(borrowed_total, hash_bytes) ||       // rep_hash_keys
        !aligned_add_checked(borrowed_total, hash_used_bytes) ||  // rep_hash_used
        !aligned_add_checked(borrowed_total, k_ptrs) ||           // src_wire_ptrs
        !aligned_add_checked(borrowed_total, k_ptrs) ||           // rep_wire_ptrs
        !aligned_add_checked(borrowed_total, k_sizes) ||          // rep_wire_lens
        !aligned_add_checked(borrowed_total, std::max(scratch_bytes, overlap_bytes)) ||
        !aligned_add_checked(borrowed_total, size_t{2048u})) {
        return 0u;
    }
    return borrowed_total;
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
    // Unified K-slot physical payload pool: 4 * K * row_stride (~1.004x block size!).
    size_t four_k_planes = 0u;
    if (!mul_checked(one_k_plane, size_t{4u}, four_k_planes)) {
        return 0u;
    }

    const uint32_t hash_cap = repair_hash_capacity(K);
    size_t k_u8 = 0u, k_u32 = 0u, hash_bytes = 0u, hash_used_bytes = 0u;
    size_t k_ptrs = 0u, k_sizes = 0u, k_ks = 0u, k_iv = 0u;
    if (!mul_checked(static_cast<size_t>(K), sizeof(uint8_t), k_u8) ||
        !mul_checked(static_cast<size_t>(K), sizeof(uint32_t), k_u32) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint32_t), hash_bytes) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint8_t), hash_used_bytes) ||
        !mul_checked(static_cast<size_t>(K), sizeof(const uint8_t*), k_ptrs) ||
        !mul_checked(static_cast<size_t>(K), sizeof(size_t), k_sizes) ||
        !mul_checked(static_cast<size_t>(K), S, k_ks) ||
        !mul_checked(static_cast<size_t>(K), sizeof(DstInterval), k_iv)) {
        return 0u;
    }

    const size_t scratch_bytes = compute_decode_scratch_bytes(K, S, cfg, max_threads);
    if (scratch_bytes == 0u) {
        return 0u;
    }

    // 1. Stateful path (reset + add_packet + decode): unified K-slot pool + logical/phys metadata + scratch.
    size_t stateful_total = 0u;
    if (!aligned_add_checked(stateful_total, sizeof(detail::FountainDecoderState)) ||
        !aligned_add_checked(stateful_total, four_k_planes) ||    // pool_plane[4]
        !aligned_add_checked(stateful_total, k_u32) ||            // src_slot
        !aligned_add_checked(stateful_total, k_u32) ||            // rep_phys_slot
        !aligned_add_checked(stateful_total, k_u32) ||            // phys_heap
        !aligned_add_checked(stateful_total, k_u32) ||            // phys_heap_pos
        !aligned_add_checked(stateful_total, k_u8) ||             // src_present
        !aligned_add_checked(stateful_total, k_u32) ||            // rep_packet_id
        !aligned_add_checked(stateful_total, k_u32) ||            // rep_coord
        !aligned_add_checked(stateful_total, k_u32) ||            // rep_heap
        !aligned_add_checked(stateful_total, hash_bytes) ||       // rep_hash_keys
        !aligned_add_checked(stateful_total, hash_used_bytes) ||  // rep_hash_used
        !aligned_add_checked(stateful_total, scratch_bytes) ||
        !aligned_add_checked(stateful_total, size_t{2048u})) {
        return 0u;
    }

    // 2. Borrowed zero-copy path (decode_block): omits pool_plane[4], adds wire pointer tables,
    //    and guarantees reclaimed scratch_ws fits BOTH decode scratch AND worst-case full
    //    cross-row partial-cycle survivor staging (K * S + DstInterval[K])!
    const size_t borrowed_total = compute_borrowed_workspace_bytes_from_parts(
        k_u8, k_u32, hash_bytes, hash_used_bytes, k_ptrs, k_sizes, k_iv, scratch_bytes, k_ks);
    if (borrowed_total == 0u) {
        return 0u;
    }

    return std::max(stateful_total, borrowed_total);
}

size_t FountainDecoder::required_disjoint_decode_block_workspace_bytes(
    uint32_t K,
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

    const uint32_t hash_cap = repair_hash_capacity(K);
    size_t k_u8 = 0u, k_u32 = 0u, hash_bytes = 0u, hash_used_bytes = 0u;
    size_t k_ptrs = 0u, k_sizes = 0u, k_iv = 0u;
    if (!mul_checked(static_cast<size_t>(K), sizeof(uint8_t), k_u8) ||
        !mul_checked(static_cast<size_t>(K), sizeof(uint32_t), k_u32) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint32_t), hash_bytes) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint8_t), hash_used_bytes) ||
        !mul_checked(static_cast<size_t>(K), sizeof(const uint8_t*), k_ptrs) ||
        !mul_checked(static_cast<size_t>(K), sizeof(size_t), k_sizes) ||
        !mul_checked(static_cast<size_t>(K), sizeof(DstInterval), k_iv)) {
        return 0u;
    }

    const size_t scratch_bytes = compute_decode_scratch_bytes(K, S, cfg, max_threads);
    if (scratch_bytes == 0u) {
        return 0u;
    }

    return compute_borrowed_workspace_bytes_from_parts(
        k_u8, k_u32, hash_bytes, hash_used_bytes, k_ptrs, k_sizes, k_iv, scratch_bytes,
        /*overlap_stage_payload=*/0u);
}

// Overflow-safe closed-open byte-range overlap check.
[[nodiscard]] inline bool byte_ranges_overlap(const void* a,
                                              size_t len_a,
                                              const void* b,
                                              size_t len_b) noexcept {
    if (a == nullptr || b == nullptr || len_a == 0u || len_b == 0u) {
        return false;
    }
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t ub = reinterpret_cast<std::uintptr_t>(b);
    const std::uintptr_t ea =
        (ua <= std::numeric_limits<std::uintptr_t>::max() - len_a)
            ? (ua + len_a)
            : std::numeric_limits<std::uintptr_t>::max();
    const std::uintptr_t eb =
        (ub <= std::numeric_limits<std::uintptr_t>::max() - len_b)
            ? (ub + len_b)
            : std::numeric_limits<std::uintptr_t>::max();
    return (ua < eb) && (ub < ea);
}

// ============================================================================
// Wave D Track D-2 (7.4a): Opt-In K+1 Deterministic Barycentric Syndrome Check
//   Verifies whether an additional (K+1)-th packet `(packet_id, data)` lies on
//   the unique shortened degree-<T codeword polynomial P = D_G * Q interpolating
//   the canonical K physically resident packets (S_0 U R_set):
//     sum_{m in S_0}   [L(w_m) / (R(w_m) * (w_m ^ a_ex))] * P(w_m)
//   ^ sum_{r in R_set} [L(w_r) / (s_t(w_r) * R'(w_r) * (w_r ^ a_ex))] * P(w_r)
//   ^ [lambda_ex] * Y_ex == 0
//   where s_t'(x) == 1 identically across all 3 tower tiers (GF8/GF16/GF32),
//   and lambda_ex = L'(w_l)/R(w_l) for missing source l in L_0, or
//   L(a_ex)/(s_t(a_ex)*R(a_ex)) for extra repair c_ex >= T.
//   Ghost points [K, T) vanish identically (P(w_g) == 0 -> zero contribution!).
//   When e_0 == 0: L == R == 1 -> O(K) scalars, 0 subproduct trees, 0 FFTs!
// ============================================================================

template <typename Traits>
[[nodiscard]] Status verify_extra_packet_tier(const detail::FountainDecoderState* st,
                                              const FountainConfig& cfg,
                                              uint32_t num_sys,
                                              uint32_t e0,
                                              const uint32_t* S0,
                                              const uint32_t* L0,
                                              const uint32_t* sel_coords,
                                              const uint32_t* sel_phys_slots,
                                              uint32_t packet_id,
                                              uint32_t c_extra,
                                              uint8_t* const extra_plane[4],
                                              uint8_t* const syn_plane[4],
                                              Workspace& scratch,
                                              ParallelForFn parallel_for,
                                              bool& out_zero) noexcept {
    using Elem = typename Traits::Elem;
    const uint32_t K = st->k;
    const uint32_t T = st->domain_t;
    const uint32_t log_t = st->log_t;
    const size_t L = st->plane_bytes;
    const size_t row_stride = st->row_stride;
    const uint32_t kp1 = K + 1u;

    const KernelTable* const kt = &get_kernels();
    const Elem a_extra = Traits::omega(c_extra);

    Elem* const weights = scratch.alloc<Elem>(kp1);
    const uint8_t** const src_ptr_buf = scratch.alloc<const uint8_t*>(static_cast<size_t>(kp1) * 4u);
    if (!weights || !src_ptr_buf) {
        return Status::WorkspaceTooSmall;
    }

    // Step 1: Compute exact (K+1) barycentric syndrome weights inside a transient scope.
    {
        Workspace::Scope wt_scope(scratch);
        Elem* const den = scratch.alloc<Elem>(kp1);
        if (!den) {
            return Status::WorkspaceTooSmall;
        }
        if (e0 == 0u) {
            // Zero-loss O(K) fast path: L == R == 1, extra is necessarily a repair (c_extra >= T).
            for (uint32_t m = 0u; m < K; ++m) {
                den[m] = static_cast<Elem>(Traits::omega(m) ^ a_extra);
            }
            den[K] = Traits::eval_s_coord(log_t, c_extra);
            Traits::batch_inv(den, weights, kp1);
        } else {
            Elem* const num = scratch.alloc<Elem>(kp1);
            Elem* const inv_den = scratch.alloc<Elem>(kp1);
            if (!num || !inv_den) {
                return Status::WorkspaceTooSmall;
            }
            poly::SwapRatioLocators<Elem> loc{};
            if (!Traits::compute_swap_ratio_locators(T, L0, sel_coords, e0, loc, scratch, nullptr)) {
                return Status::WorkspaceTooSmall;
            }
            for (uint32_t i = 0u; i < num_sys; ++i) {
                const uint32_t m = S0[i];
                num[i] = loc.L_sys[m];
                den[i] = Traits::mul(loc.R_sys[m], static_cast<Elem>(Traits::omega(m) ^ a_extra));
            }
            for (uint32_t b = 0u; b < e0; ++b) {
                const uint32_t c = sel_coords[b];
                const Elem sc = Traits::eval_s_coord(log_t, c);
                const Elem diff = static_cast<Elem>(Traits::omega(c) ^ a_extra);
                num[num_sys + b] = loc.L_rep[b];
                den[num_sys + b] = Traits::mul(sc, Traits::mul(loc.R_deriv_rep[b], diff));
            }
            if (packet_id < K) {
                // Extra packet is a missing systematic source l in L_0:
                // loc.L_sys[l] holds L'(omega_l) and loc.R_sys[l] holds R(omega_l).
                num[K] = loc.L_sys[c_extra];
                den[K] = loc.R_sys[c_extra];
            } else {
                // Extra packet is a distinct repair c_extra >= T.
                Elem L_ex = Elem{1u};
                if (e0 == T) {
                    L_ex = Traits::eval_s_coord(log_t, c_extra);
                } else {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        L_ex = Traits::mul(L_ex, static_cast<Elem>(a_extra ^ Traits::omega(L0[a])));
                    }
                }
                Elem R_ex = Elem{1u};
                for (uint32_t b = 0u; b < e0; ++b) {
                    R_ex = Traits::mul(R_ex, static_cast<Elem>(a_extra ^ Traits::omega(sel_coords[b])));
                }
                num[K] = L_ex;
                den[K] = Traits::mul(Traits::eval_s_coord(log_t, c_extra), R_ex);
            }
            Traits::batch_inv(den, inv_den, kp1);
            if constexpr (Traits::kTier == Tier::Tier32) {
                kt->mul_vec_gf32(weights, num, inv_den, kp1);
            } else {
                for (uint32_t j = 0u; j < kp1; ++j) {
                    weights[j] = Traits::mul(num[j], inv_den[j]);
                }
            }
        }
    }

    // Step 2: Assemble 4-plane source pointer table [0..num_sys-1] U [num_sys..K-1] U [K].
    const uint8_t** src_ptrs[4]{};
    uint8_t* dst_row_arr[4] = {syn_plane[0], syn_plane[1], syn_plane[2], syn_plane[3]};
    uint8_t* const* dst_ptrs[4] = {&dst_row_arr[0], &dst_row_arr[1], &dst_row_arr[2], &dst_row_arr[3]};
    for (uint32_t q = 0u; q < 4u; ++q) {
        src_ptrs[q] = src_ptr_buf + static_cast<size_t>(q) * kp1;
        const uint8_t* const pq = st->pool_plane[q];
        for (uint32_t i = 0u; i < num_sys; ++i) {
            src_ptrs[q][i] = pq + static_cast<size_t>(st->src_slot[S0[i]]) * row_stride;
        }
        for (uint32_t b = 0u; b < e0; ++b) {
            src_ptrs[q][num_sys + b] = pq + static_cast<size_t>(sel_phys_slots[b]) * row_stride;
        }
        src_ptrs[q][K] = extra_plane[q];
    }

    // Step 3: 1 x (K + 1) SIMD weighted dot product across all 4 quarter-planes.
    constexpr uint32_t kGroups = Traits::kPlaneGroups;
    const uint64_t work_bytes = mul_sat_u64(static_cast<uint64_t>(kp1), static_cast<uint64_t>(L) * 4ull);
    uint32_t eff_threads = 1u;
    if (parallel_for.enabled() && work_bytes >= static_cast<uint64_t>(cfg.parallel_min_work_bytes)) {
        eff_threads = std::min<uint32_t>(parallel_for.num_threads, kMaxThreadsBudget);
        if (cfg.max_parallel_threads > 0u) {
            eff_threads = std::min<uint32_t>(eff_threads, cfg.max_parallel_threads);
        }
    }
    const uint32_t target_slabs = (eff_threads > 1u) ? ceil_div_u32(eff_threads, kGroups) : 1u;
    const size_t num_slabs =
        (eff_threads > 1u)
            ? compute_sparse_strip_count(L, kCacheLineBytes, target_slabs)
            : size_t{1u};
    const size_t total_tasks = static_cast<size_t>(kGroups) * num_slabs;
    if (eff_threads > 1u && total_tasks > 1u) {
        const size_t chunks = std::min<size_t>(total_tasks, static_cast<size_t>(eff_threads));
        parallel_for.run(chunks, [&](size_t cb, size_t ce) noexcept {
            if (cb >= ce) return;
            const size_t q_div = total_tasks / chunks;
            const size_t q_rem = total_tasks % chunks;
            const size_t tb = cb * q_div + std::min(cb, q_rem);
            const size_t te = ce * q_div + std::min(ce, q_rem);
            for (size_t task = tb; task < te; ++task) {
                const uint32_t g = static_cast<uint32_t>(task / num_slabs);
                const size_t s = task % num_slabs;
                size_t b0 = 0u;
                size_t b1 = 0u;
                compute_slab_bounds(L, num_slabs, s, b0, b1);
                if (b0 < b1) {
                    Traits::matmul(*kt, dst_ptrs, 1u, src_ptrs, kp1, weights, g, b0, b1,
                                   /*accumulate=*/false);
                }
            }
        });
    } else {
        for (uint32_t g = 0u; g < kGroups; ++g) {
            Traits::matmul(*kt, dst_ptrs, 1u, src_ptrs, kp1, weights, g, 0u, L,
                           /*accumulate=*/false);
        }
    }

    uint8_t acc = 0u;
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint8_t* const sp = syn_plane[q];
        for (size_t b = 0u; b < L; ++b) {
            acc |= sp[b];
        }
    }
    out_zero = (acc == 0u);
    return Status::Ok;
}

size_t FountainDecoder::required_verify_extra_scratch_bytes(
    uint32_t K,
    size_t S,
    const FountainConfig& cfg,
    uint32_t /*max_threads*/) noexcept {
    if (K == 0u || K > kMaxK || S == 0u || !is_valid_config(cfg)) {
        return 0u;
    }
    const uint32_t T = next_pow2(K);
    const size_t row_stride = fountain_plane_row_stride(S);
    if (T == 0u || row_stride == 0u || FountainEncoder::max_repair_wire_bytes(S) == 0u) {
        return 0u;
    }

    const size_t k_sz = static_cast<size_t>(K);
    const size_t kp1 = k_sz + 1u;
    size_t extra_and_syn = 0u;
    size_t idx_bytes = 0u;
    size_t ptr_bytes = 0u;
    size_t wt_bytes = 0u;
    if (!mul_checked(size_t{8u}, row_stride, extra_and_syn) ||
        !mul_checked(k_sz, sizeof(uint32_t) * 4u, idx_bytes) ||
        !mul_checked(kp1, sizeof(const uint8_t*) * 4u, ptr_bytes) ||
        !mul_checked(kp1, sizeof(uint32_t) * 4u, wt_bytes)) {
        return 0u;
    }
    const size_t loc_bytes = poly::swap_ratio_locators_workspace_bytes(Tier::Tier32, T, K);
    if (is_saturated_size(loc_bytes)) {
        return 0u;
    }

    size_t total = 0u;
    if (!aligned_add_checked(total, extra_and_syn) ||
        !aligned_add_checked(total, idx_bytes) ||
        !aligned_add_checked(total, ptr_bytes) ||
        !aligned_add_checked(total, wt_bytes) ||
        !aligned_add_checked(total, loc_bytes) ||
        !aligned_add_checked(total, size_t{4096u})) {
        return 0u;
    }
    return total;
}

Status FountainDecoder::verify_extra_packet(uint32_t packet_id,
                                            const uint8_t* data,
                                            size_t data_bytes,
                                            Workspace& scratch,
                                            bool* out_consistent,
                                            ParallelForFn parallel_for) const noexcept {
    Workspace::Scope scratch_scope(scratch);

    // 1. State / pointer / buffer aliasing preflight (*out_consistent untouched on error!).
    if (!planes_populated_ || state_ == nullptr || !state_->planes_populated || data == nullptr) {
        return Status::InvalidArgument;
    }
    const uint8_t* const scr_free =
        (scratch.data() != nullptr) ? (scratch.data() + scratch.used()) : nullptr;
    const size_t scr_rem = scratch.remaining();
    if (byte_ranges_overlap(scr_free, scr_rem, state_->live_ws_begin, state_->live_ws_bytes) ||
        byte_ranges_overlap(scr_free, scr_rem, this, sizeof(FountainDecoder)) ||
        byte_ranges_overlap(scr_free, scr_rem, &scratch, sizeof(Workspace)) ||
        byte_ranges_overlap(data, data_bytes, scr_free, scr_rem)) {
        return Status::InvalidArgument;
    }
    if (out_consistent != nullptr) {
        if (byte_ranges_overlap(out_consistent, sizeof(bool), state_->live_ws_begin,
                                state_->live_ws_bytes) ||
            byte_ranges_overlap(out_consistent, sizeof(bool), this, sizeof(FountainDecoder)) ||
            byte_ranges_overlap(out_consistent, sizeof(bool), &scratch, sizeof(Workspace)) ||
            byte_ranges_overlap(out_consistent, sizeof(bool), scr_free, scr_rem) ||
            byte_ranges_overlap(data, data_bytes, out_consistent, sizeof(bool))) {
            return Status::InvalidArgument;
        }
    }

    // 2. Must hold >= K distinct packets (`can_decode()`).
    const uint32_t K = state_->k;
    const uint32_t T = state_->domain_t;
    const size_t S = state_->packet_bytes;
    const size_t row_stride = state_->row_stride;
    if ((received_source_count_ + received_repair_count_) < K) {
        return Status::NeedMorePackets;
    }

    // 3. Coordinate horizon check.
    if (!FountainEncoder::is_valid_packet_id(K, packet_id)) {
        return Status::CapacityExceeded;
    }

    // 4. Canonical K physically resident duplicate check (arrival-order invariant per D-0 R2!).
    //    Any displaced surplus repair (rep_phys_slot == kNoPhysSlot) is NOT in the canonical K
    //    interpolation set and MUST be accepted as a distinct (K+1)-th verification point.
    if (packet_id < K) {
        if (state_->src_present[packet_id] != 0u) {
            return Status::DuplicatePacket;
        }
    } else {
        for (uint32_t r = 0u; r < received_repair_count_; ++r) {
            if (state_->rep_phys_slot[r] != kNoPhysSlot && state_->rep_packet_id[r] == packet_id) {
                return Status::DuplicatePacket;
            }
        }
    }

    // 5. Wire-size contract matching add_packet().
    const size_t wire_aligned = align_up(S, size_t{4u});
    const bool is_src_or_t1 =
        (packet_id < K) || (FountainEncoder::packet_tier(K, packet_id) == Tier::Tier8);
    if (is_src_or_t1) {
        if (data_bytes != S && data_bytes != wire_aligned) {
            return Status::InvalidSize;
        }
    } else {
        if (data_bytes != wire_aligned) {
            return Status::InvalidSize;
        }
    }

    const uint32_t c_extra =
        (packet_id < K) ? packet_id : static_cast<uint32_t>(T + (packet_id - K));
    const uint32_t num_sys = received_source_count_;
    if (num_sys > K) {
        return Status::InvalidArgument;
    }
    const uint32_t e0 = K - num_sys;

    // 7. Allocate extra/syndrome planes + canonical K coordinate tables from `scratch`.
    uint8_t* extra_plane[4]{};
    uint8_t* syn_plane[4]{};
    for (uint32_t q = 0u; q < 4u; ++q) {
        extra_plane[q] = static_cast<uint8_t*>(scratch.alloc_bytes(row_stride, kWorkspaceAlignment));
        syn_plane[q] = static_cast<uint8_t*>(scratch.alloc_bytes(row_stride, kWorkspaceAlignment));
        if (!extra_plane[q] || !syn_plane[q]) {
            return Status::WorkspaceTooSmall;
        }
    }

    uint32_t* const S0 = (num_sys > 0u) ? scratch.alloc<uint32_t>(num_sys) : nullptr;
    uint32_t* const L0 = (e0 > 0u) ? scratch.alloc<uint32_t>(e0) : nullptr;
    uint32_t* const sel_coords = (e0 > 0u) ? scratch.alloc<uint32_t>(e0) : nullptr;
    uint32_t* const sel_phys_slots = (e0 > 0u) ? scratch.alloc<uint32_t>(e0) : nullptr;
    if ((num_sys > 0u && !S0) || (e0 > 0u && (!L0 || !sel_coords || !sel_phys_slots))) {
        return Status::WorkspaceTooSmall;
    }

    uint32_t s_pos = 0u;
    uint32_t l_pos = 0u;
    for (uint32_t m = 0u; m < K; ++m) {
        if (state_->src_present[m] != 0u) {
            if (s_pos < num_sys) {
                S0[s_pos] = m;
            }
            ++s_pos;
        } else {
            if (l_pos < e0) {
                L0[l_pos] = m;
            }
            ++l_pos;
        }
    }
    if (s_pos != num_sys || l_pos != e0) {
        return Status::InvalidArgument;
    }

    uint32_t max_coord = (T > 0u) ? (T - 1u) : 0u;
    if (c_extra > max_coord) {
        max_coord = c_extra;
    }
    if (e0 > 0u) {
        Workspace::Scope sort_sc(scratch);
        RepairPair* const rpairs = scratch.alloc<RepairPair>(e0);
        if (!rpairs) {
            return Status::WorkspaceTooSmall;
        }
        uint32_t r_pos = 0u;
        for (uint32_t r = 0u; r < received_repair_count_; ++r) {
            const uint32_t pslot = state_->rep_phys_slot[r];
            if (pslot == kNoPhysSlot) {
                continue;
            }
            if (r_pos < e0) {
                const uint32_t rc = state_->rep_coord[r];
                rpairs[r_pos] = RepairPair{rc, pslot};
                if (rc > max_coord) {
                    max_coord = rc;
                }
            }
            ++r_pos;
        }
        if (r_pos != e0) {
            return Status::InvalidArgument;
        }
        sort_repair_pairs(rpairs, e0);
        for (uint32_t b = 0u; b < e0; ++b) {
            sel_coords[b] = rpairs[b].coord;
            sel_phys_slots[b] = rpairs[b].slot;
        }
    }

    // Unpack extra packet matching add_packet()'s odd-S slack zero-padding rule identically!
    const size_t effective_len = is_src_or_t1 ? S : data_bytes;
    fountain_unpack_to_planes(data, effective_len, S,
                              extra_plane[0], extra_plane[1], extra_plane[2], extra_plane[3],
                              row_stride);

    const Tier work_tier = tier_for_coord(max_coord);
    if (work_tier != Tier::Tier8) {
        (void)gf16_log_exp_tables();
    }
    bool syndrome_zero = false;
    Status st_eval = Status::Ok;
    if (work_tier == Tier::Tier8) {
        st_eval = verify_extra_packet_tier<FieldTraits<Tier::Tier8>>(
            state_, config_, num_sys, e0, S0, L0, sel_coords, sel_phys_slots,
            packet_id, c_extra, extra_plane, syn_plane, scratch, parallel_for, syndrome_zero);
    } else if (work_tier == Tier::Tier16) {
        st_eval = verify_extra_packet_tier<FieldTraits<Tier::Tier16>>(
            state_, config_, num_sys, e0, S0, L0, sel_coords, sel_phys_slots,
            packet_id, c_extra, extra_plane, syn_plane, scratch, parallel_for, syndrome_zero);
    } else {
        st_eval = verify_extra_packet_tier<FieldTraits<Tier::Tier32>>(
            state_, config_, num_sys, e0, S0, L0, sel_coords, sel_phys_slots,
            packet_id, c_extra, extra_plane, syn_plane, scratch, parallel_for, syndrome_zero);
    }
    if (!is_ok(st_eval)) {
        return st_eval;
    }

    if (out_consistent != nullptr) {
        *out_consistent = syndrome_zero;
    }
    return syndrome_zero ? Status::Ok : Status::InvalidArgument;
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
        // Optional full-budget multi-thread scratch overflowed (e.g. 32-bit size_t):
        // binary-search the largest representable thread budget in [1, kMaxThreadsBudget).
        uint32_t lo = 1u;
        uint32_t hi = kMaxThreadsBudget;
        max_scratch = min_scratch;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            const size_t cand = compute_decode_scratch_bytes(K, S, cfg, mid);
            if (cand != 0u) {
                lo = mid;
                max_scratch = cand;
            } else {
                hi = mid;
            }
        }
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

    // Unified K-slot physical payload pool (4 planes * K * row_stride = ~1.004x!).
    size_t one_k_plane = 0u;
    if (!mul_checked(static_cast<size_t>(K), row_stride, one_k_plane)) {
        return fail_rewind(Status::InvalidSize);
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        st->pool_plane[q] = static_cast<uint8_t*>(ws.alloc_bytes(one_k_plane, kWorkspaceAlignment));
        if (!st->pool_plane[q]) {
            return fail_rewind(Status::WorkspaceTooSmall);
        }
    }

    st->src_slot = ws.alloc<uint32_t>(K);
    st->rep_phys_slot = ws.alloc<uint32_t>(K);
    st->phys_heap = ws.alloc<uint32_t>(K);
    st->phys_heap_pos = ws.alloc<uint32_t>(K);
    st->src_present = ws.alloc_zeroed<uint8_t>(K);
    st->rep_packet_id = ws.alloc<uint32_t>(K);
    st->rep_coord = ws.alloc<uint32_t>(K);
    st->rep_heap = ws.alloc<uint32_t>(K);
    const uint32_t hash_cap = repair_hash_capacity(K);
    st->rep_hash_keys = ws.alloc<uint32_t>(hash_cap);
    st->rep_hash_used = ws.alloc_zeroed<uint8_t>(hash_cap);
    if (!st->src_slot || !st->rep_phys_slot || !st->phys_heap || !st->phys_heap_pos ||
        !st->src_present || !st->rep_packet_id || !st->rep_coord || !st->rep_heap ||
        !st->rep_hash_keys || !st->rep_hash_used) {
        return fail_rewind(Status::WorkspaceTooSmall);
    }
    for (uint32_t i = 0u; i < K; ++i) {
        st->rep_phys_slot[i] = kNoPhysSlot;
        st->phys_heap_pos[i] = kNoPhysSlot;
    }
    st->phys_count = 0u;
    st->pool_used = 0u;
    st->rep_hash_mask = hash_cap - 1u;
    st->rep_heap_built = false;
    st->phys_heap_built = false;

    // Carve decode scratch up to max_scratch (always at least min_scratch).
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
    st->live_ws_begin = (ws.data() != nullptr) ? (ws.data() + start_mark.offset) : nullptr;
    st->live_ws_bytes = (ws.used() >= start_mark.offset) ? (ws.used() - start_mark.offset) : 0u;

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
    if (!planes_populated_ || state_ == nullptr || !state_->planes_populated || data == nullptr) {
        return Status::InvalidArgument;
    }

    const uint32_t K = state_->k;
    const uint32_t T = state_->domain_t;
    const size_t S = state_->packet_bytes;
    const size_t wire_aligned = align_up(S, size_t{4u});
    const size_t row_stride = state_->row_stride;

    // Source packet: packet_id in [0, K).
    // Uses unified K-slot physical pool: if all K physical slots are occupied, reclaims the
    // highest-coord resident repair's physical slot while keeping its logical repair ID, hash,
    // counters, and active_tier_ 100% intact!
    if (packet_id < K) {
        if (len != S && len != wire_aligned) {
            return Status::InvalidSize;
        }
        if (state_->src_present[packet_id] != 0u) {
            return Status::DuplicatePacket;
        }
        uint32_t pslot = 0u;
        if (state_->pool_used < K) {
            pslot = state_->pool_used++;
        } else {
            ensure_phys_heap(state_);
            const uint32_t evict_log_r = phys_heap_pop_max(
                state_->phys_heap, state_->phys_heap_pos, state_->rep_coord, state_->phys_count);
            pslot = state_->rep_phys_slot[evict_log_r];
            state_->rep_phys_slot[evict_log_r] = kNoPhysSlot;
        }
        const size_t row_off = static_cast<size_t>(pslot) * row_stride;
        fountain_unpack_to_planes(data, S, S,
                                  state_->pool_plane[0] + row_off,
                                  state_->pool_plane[1] + row_off,
                                  state_->pool_plane[2] + row_off,
                                  state_->pool_plane[3] + row_off,
                                  row_stride);
        state_->src_slot[packet_id] = pslot;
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

    // Check duplicate against accepted logical repair hash table (full 32-bit key space).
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

    const bool already_enough = (received_source_count_ + received_repair_count_ >= K);
    if (already_enough && coord >= state_->max_rep_coord) {
        return Status::Ok;
    }

    const size_t copy_len = (pkt_tier == Tier::Tier8) ? S : len;
    if (received_repair_count_ < K) {
        const uint32_t slot = received_repair_count_;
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

        // Physical pool admission: resident repairs are always the exact lowest
        // min(received_repair_count_, K - received_source_count_) logically retained repairs.
        if (state_->pool_used < K) {
            const uint32_t pslot = state_->pool_used++;
            const size_t row_off = static_cast<size_t>(pslot) * row_stride;
            fountain_unpack_to_planes(data, copy_len, S,
                                      state_->pool_plane[0] + row_off,
                                      state_->pool_plane[1] + row_off,
                                      state_->pool_plane[2] + row_off,
                                      state_->pool_plane[3] + row_off,
                                      row_stride);
            state_->rep_phys_slot[slot] = pslot;
            if (state_->phys_heap_built) {
                phys_heap_push(state_->phys_heap, state_->phys_heap_pos, state_->rep_coord,
                               state_->phys_count, slot);
            } else {
                const uint32_t idx = state_->phys_count++;
                state_->phys_heap[idx] = slot;
                state_->phys_heap_pos[slot] = idx;
            }
        } else if (state_->phys_count > 0u) {
            ensure_phys_heap(state_);
            if (coord < state_->rep_coord[state_->phys_heap[0]]) {
                const uint32_t old_r = phys_heap_pop_max(
                    state_->phys_heap, state_->phys_heap_pos, state_->rep_coord, state_->phys_count);
                const uint32_t pslot = state_->rep_phys_slot[old_r];
                state_->rep_phys_slot[old_r] = kNoPhysSlot;
                const size_t row_off = static_cast<size_t>(pslot) * row_stride;
                fountain_unpack_to_planes(data, copy_len, S,
                                          state_->pool_plane[0] + row_off,
                                          state_->pool_plane[1] + row_off,
                                          state_->pool_plane[2] + row_off,
                                          state_->pool_plane[3] + row_off,
                                          row_stride);
                state_->rep_phys_slot[slot] = pslot;
                phys_heap_push(state_->phys_heap, state_->phys_heap_pos, state_->rep_coord,
                               state_->phys_count, slot);
            } else {
                state_->rep_phys_slot[slot] = kNoPhysSlot;
                state_->phys_heap_pos[slot] = kNoPhysSlot;
            }
        } else {
            state_->rep_phys_slot[slot] = kNoPhysSlot;
            state_->phys_heap_pos[slot] = kNoPhysSlot;
        }
    } else {
        // received_repair_count_ == K and coord < state_->max_rep_coord:
        // Replace highest-coord logical repair via O(log K) binary max-heap.
        if (!state_->rep_heap_built) {
            rep_heap_build(state_->rep_heap, state_->rep_coord, K);
            state_->rep_heap_built = true;
        }
        const uint32_t evict_slot = state_->rep_heap[0];
        const uint32_t evict_pid = state_->rep_packet_id[evict_slot];
        rep_hash_erase(state_->rep_hash_keys, state_->rep_hash_used, mask, evict_pid);
        rep_hash_insert(state_->rep_hash_keys, state_->rep_hash_used, mask, packet_id);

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

        // Update physical pool: if evict_slot was resident, reuse its slot directly and sift down
        // (its coordinate strictly decreased); otherwise check if coord beats phys_heap[0].
        if (state_->rep_phys_slot[evict_slot] != kNoPhysSlot) {
            const uint32_t pslot = state_->rep_phys_slot[evict_slot];
            const size_t row_off = static_cast<size_t>(pslot) * row_stride;
            fountain_unpack_to_planes(data, copy_len, S,
                                      state_->pool_plane[0] + row_off,
                                      state_->pool_plane[1] + row_off,
                                      state_->pool_plane[2] + row_off,
                                      state_->pool_plane[3] + row_off,
                                      row_stride);
            if (state_->phys_heap_built) {
                phys_heap_sift_down(state_->phys_heap, state_->phys_heap_pos, state_->rep_coord,
                                    state_->phys_count, state_->phys_heap_pos[evict_slot]);
            }
        } else if (state_->phys_count > 0u) {
            ensure_phys_heap(state_);
            if (coord < state_->rep_coord[state_->phys_heap[0]]) {
                const uint32_t old_r = phys_heap_pop_max(
                    state_->phys_heap, state_->phys_heap_pos, state_->rep_coord, state_->phys_count);
                const uint32_t pslot = state_->rep_phys_slot[old_r];
                state_->rep_phys_slot[old_r] = kNoPhysSlot;
                const size_t row_off = static_cast<size_t>(pslot) * row_stride;
                fountain_unpack_to_planes(data, copy_len, S,
                                          state_->pool_plane[0] + row_off,
                                          state_->pool_plane[1] + row_off,
                                          state_->pool_plane[2] + row_off,
                                          state_->pool_plane[3] + row_off,
                                          row_stride);
                state_->rep_phys_slot[evict_slot] = pslot;
                phys_heap_push(state_->phys_heap, state_->phys_heap_pos, state_->rep_coord,
                               state_->phys_count, evict_slot);
            }
        }
    }
    return Status::Ok;
}

Status FountainDecoder::decode(uint8_t* const* out_src_ptrs,
                               ParallelForFn parallel_for) noexcept {
    if (!planes_populated_ || state_ == nullptr || !state_->planes_populated ||
        out_src_ptrs == nullptr) {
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

    if (K == 0u || K > kMaxK || S == 0u || !is_valid_config(cfg) || out_src_ptrs == nullptr ||
        (packet_count > 0u && (packet_ids == nullptr || packet_ptrs == nullptr))) {
        return fail_rollback(Status::InvalidArgument);
    }
    const size_t plane_bytes = quarter_plane_bytes(S);
    const size_t simd_bytes = align_up(plane_bytes, kSimdAlignment);
    const size_t row_stride = fountain_plane_row_stride(S);
    if (plane_bytes == 0u || simd_bytes == 0u || row_stride == 0u ||
        FountainEncoder::max_repair_wire_bytes(S) == 0u) {
        return fail_rollback(Status::InvalidSize);
    }
    const uint32_t T = next_pow2(K);
    if (T == 0u) {
        return fail_rollback(Status::InvalidArgument);
    }
    if (compute_decode_scratch_bytes(K, S, cfg, 1u) == 0u) {
        return fail_rollback(Status::InvalidSize);
    }
    const uint32_t log_t = (K <= 1u) ? 0u : ceil_log2(K);

    // Zero-copy borrowed initialization: allocates ONLY lightweight O(K) metadata (NO pool_plane[4]!)
    // and exposes ALL remaining aligned bytes in `ws` as `scratch_ws` (so disjoint decodes run in
    // ~0.02x-0.13x RAM, while full-sized workspaces guarantee K * S overlap staging after decode!).
    auto* st = ws.alloc_zeroed<detail::FountainDecoderState>(1u);
    if (st == nullptr) {
        return fail_rollback(Status::WorkspaceTooSmall);
    }
    st->src_present = ws.alloc_zeroed<uint8_t>(K);
    st->rep_packet_id = ws.alloc<uint32_t>(K);
    st->rep_coord = ws.alloc<uint32_t>(K);
    st->rep_heap = ws.alloc<uint32_t>(K);
    const uint32_t hash_cap = repair_hash_capacity(K);
    st->rep_hash_keys = ws.alloc<uint32_t>(hash_cap);
    st->rep_hash_used = ws.alloc_zeroed<uint8_t>(hash_cap);
    const uint8_t** const src_wire_ptrs = ws.alloc<const uint8_t*>(K);
    const uint8_t** const rep_wire_ptrs = ws.alloc<const uint8_t*>(K);
    size_t* const rep_wire_lens = ws.alloc<size_t>(K);
    if (!st->src_present || !st->rep_packet_id || !st->rep_coord || !st->rep_heap ||
        !st->rep_hash_keys || !st->rep_hash_used ||
        !src_wire_ptrs || !rep_wire_ptrs || !rep_wire_lens) {
        return fail_rollback(Status::WorkspaceTooSmall);
    }
    st->rep_hash_mask = hash_cap - 1u;
    st->rep_heap_built = false;

    const size_t cur_used_aligned = align_up(ws.used(), kWorkspaceAlignment);
    if (cur_used_aligned < ws.used() || ws.capacity() < cur_used_aligned) {
        return fail_rollback(Status::WorkspaceTooSmall);
    }
    const size_t avail_scratch = ws.capacity() - cur_used_aligned;
    uint8_t* const scratch_ptr =
        (avail_scratch > 0u)
            ? static_cast<uint8_t*>(ws.alloc_bytes(avail_scratch, kWorkspaceAlignment))
            : nullptr;
    if (avail_scratch > 0u && scratch_ptr == nullptr) {
        return fail_rollback(Status::WorkspaceTooSmall);
    }
    st->scratch_buf = scratch_ptr;
    st->scratch_bytes = avail_scratch;
    st->k = K;
    st->domain_t = T;
    st->log_t = log_t;
    st->packet_bytes = S;
    st->plane_bytes = plane_bytes;
    st->simd_bytes = simd_bytes;
    st->row_stride = row_stride;
    st->planes_populated = false;

    const Tier base_tier = FountainEncoder::base_tier_for_k(K);
    state_ = st;
    k_ = K;
    domain_t_ = T;
    packet_bytes_ = S;
    received_source_count_ = 0u;
    received_repair_count_ = 0u;
    active_tier_ = base_tier;
    config_ = cfg;
    stats_ = FountainDecodeStats{};
    stats_.k = K;
    stats_.domain_t = T;
    stats_.active_tier = base_tier;
    planes_populated_ = false;

    const size_t wire_aligned = align_up(S, size_t{4u});
    const uint32_t mask = state_->rep_hash_mask;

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

    Workspace scratch_ws = Workspace::from_external(state_->scratch_buf, state_->scratch_bytes);
    const BorrowedWireInputs borrowed{src_wire_ptrs, rep_wire_ptrs, rep_wire_lens};
    const Status dec_st = run_fountain_decode_impl(state_, config_, received_source_count_,
                                                   received_repair_count_, out_src_ptrs,
                                                   parallel_for, scratch_ws, &borrowed,
                                                   active_tier_, stats_);
    if (!is_ok(dec_st)) {
        return fail_rollback(dec_st);
    }
    // Detach `state_` from caller's one-shot workspace (BUG-01 P0: prevents UAF on `ws`
    // destruction and cross-decoder corruption on `ws.reset()` + `other.reset(..., ws)`).
    state_ = &g_borrowed_done_sentinel;
    planes_populated_ = false;
    return Status::Ok;
}

Status FountainDecoder::decode_block_stateless(uint32_t K,
                                               size_t S,
                                               const uint32_t* packet_ids,
                                               const uint8_t* const* packet_ptrs,
                                               const size_t* packet_lens,
                                               uint32_t packet_count,
                                               uint8_t* const* out_src_ptrs,
                                               Workspace& ws,
                                               ParallelForFn parallel_for,
                                               const FountainConfig& cfg,
                                               FountainDecodeStats* out_stats) noexcept {
    Workspace::Scope scope(ws);
    FountainDecoder dec;
    const Status st = dec.decode_block(K, S, packet_ids, packet_ptrs, packet_lens,
                                       packet_count, out_src_ptrs, ws, parallel_for, cfg);
    if (is_ok(st) && out_stats != nullptr) {
        *out_stats = dec.last_stats();
    }
    return st;
}

// ============================================================================
// Wave D Track D-2 (7.5a): FountainDecodePlan (Immutable CCD-Shared Plan)
// ============================================================================

namespace {

[[nodiscard]] inline size_t tier_elem_bytes(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8: return sizeof(uint8_t);
        case Tier::Tier16: return sizeof(uint16_t);
        case Tier::Tier32: return sizeof(uint32_t);
    }
    return sizeof(uint32_t);
}

[[nodiscard]] inline uint32_t tier_plane_groups(Tier tier) noexcept {
    switch (tier) {
        case Tier::Tier8: return 4u;
        case Tier::Tier16: return 2u;
        case Tier::Tier32: return 1u;
    }
    return 1u;
}

struct PlanScanSummary {
    uint32_t num_sys = 0u;
    uint32_t e0 = 0u;
    uint32_t max_retained_coord = 0u;
};

// Zero-heap, bounded-stack (<= 9 KiB) exact duplicate check over all repair IDs (`pid >= K`)
// in `packet_ids[0..limit-1]`. Deterministic value-range split guarantees O(1) stack and zero
// hash-collision DoS for any K up to kMaxK.
[[nodiscard]] bool has_duplicate_repair_noheap(uint32_t K,
                                               const uint32_t* packet_ids,
                                               uint32_t limit,
                                               uint32_t rep_count) noexcept {
    if (rep_count <= 1u) {
        return false;
    }
    static constexpr uint32_t kHashCap = 2048u;
    static constexpr uint32_t kHashMask = kHashCap - 1u;
    static constexpr uint32_t kMaxLoad = 1024u;
    uint32_t keys[kHashCap];
    uint64_t used[kHashCap / 64u];

    auto check_range = [&](uint32_t lo, uint32_t hi, uint32_t stripe_mod,
                           uint32_t stripe_val, bool& out_overflow) noexcept -> bool {
        std::memset(used, 0, sizeof(used));
        uint32_t inserted = 0u;
        out_overflow = false;
        for (uint32_t i = 0u; i < limit; ++i) {
            const uint32_t pid = packet_ids[i];
            if (pid < K || pid < lo || pid > hi) {
                continue;
            }
            if (stripe_mod > 1u && (hash_u32(pid) % stripe_mod) != stripe_val) {
                continue;
            }
            uint32_t pos = hash_u32(pid ^ 0x9E3779B9u) & kHashMask;
            for (;;) {
                const uint64_t bit = uint64_t{1u} << (pos & 63u);
                if ((used[pos >> 6u] & bit) == 0u) {
                    if (inserted >= kMaxLoad) {
                        out_overflow = true;
                        return false;
                    }
                    used[pos >> 6u] |= bit;
                    keys[pos] = pid;
                    ++inserted;
                    break;
                }
                if (keys[pos] == pid) {
                    return true;
                }
                pos = (pos + 1u) & kHashMask;
            }
        }
        return false;
    };

    const uint32_t num_stripes = std::max<uint32_t>(1u, (rep_count + 511u) / 512u);
    struct PidRange {
        uint32_t lo;
        uint32_t hi;
    };
    PidRange stk[64];

    for (uint32_t s = 0u; s < num_stripes; ++s) {
        bool overflow = false;
        if (check_range(K, std::numeric_limits<uint32_t>::max(), num_stripes, s, overflow)) {
            return true;
        }
        if (overflow) {
            uint32_t sp = 0u;
            stk[sp++] = PidRange{K, std::numeric_limits<uint32_t>::max()};
            while (sp > 0u) {
                const PidRange cur = stk[--sp];
                bool sub_ov = false;
                if (check_range(cur.lo, cur.hi, num_stripes, s, sub_ov)) {
                    return true;
                }
                if (sub_ov && cur.lo < cur.hi && sp + 2u <= 64u) {
                    const uint32_t mid = cur.lo + ((cur.hi - cur.lo) >> 1u);
                    stk[sp++] = PidRange{mid + 1u, cur.hi};
                    stk[sp++] = PidRange{cur.lo, mid};
                }
            }
        }
    }
    return false;
}

// Extracted non-inlined Fast Path 1 helper (K <= 1024, 22.75 KiB stack): keeps the large
// hash table completely off the stack during General Path 2 (K > 1024) calls to
// `has_duplicate_repair_noheap` (~9 KiB), keeping all planner paths strictly <= 24 KiB.
[[nodiscard]] CHEETAH_FOUNTAIN_NOINLINE
Status plan_scan_packet_ids_fastpath_k1024(uint32_t K,
                                                         uint32_t T,
                                                         const uint32_t* packet_ids,
                                                         uint32_t packet_count,
                                                         PlanScanSummary& out) noexcept {
    constexpr uint32_t kFastPathMaxK = 1024u;
    constexpr uint32_t kFastPathHashCap = 4096u;
    uint64_t src_bits[16]{};
    uint32_t rep_coord[kFastPathMaxK];
    uint16_t rep_heap[kFastPathMaxK];
    uint32_t hash_keys[kFastPathHashCap];
    uint64_t hash_used[kFastPathHashCap / 64u]{};
    const uint32_t hash_cap = repair_hash_capacity(K);
    if (hash_cap > kFastPathHashCap) {
        return Status::InternalError;
    }
    const uint32_t hash_mask = hash_cap - 1u;
    uint32_t num_sys = 0u;
    uint32_t num_rep = 0u;
    uint32_t max_rep_coord = 0u;
    bool heap_built = false;

    auto h_get = [&](uint32_t p) noexcept -> bool {
        return (hash_used[p >> 6u] & (uint64_t{1u} << (p & 63u))) != 0u;
    };
    auto h_set = [&](uint32_t p) noexcept {
        hash_used[p >> 6u] |= (uint64_t{1u} << (p & 63u));
    };
    auto h_clr = [&](uint32_t p) noexcept {
        hash_used[p >> 6u] &= ~(uint64_t{1u} << (p & 63u));
    };
    auto h_erase = [&](uint32_t key) noexcept {
        uint32_t pos = hash_u32(key) & hash_mask;
        while (h_get(pos)) {
            if (hash_keys[pos] == key) {
                uint32_t hole = pos;
                uint32_t cur = (hole + 1u) & hash_mask;
                while (h_get(cur)) {
                    const uint32_t k_cur = hash_keys[cur];
                    const uint32_t home = hash_u32(k_cur) & hash_mask;
                    const uint32_t d_cur = (cur - home) & hash_mask;
                    const uint32_t d_hole = (hole - home) & hash_mask;
                    if (d_hole < d_cur) {
                        hash_keys[hole] = k_cur;
                        hole = cur;
                    }
                    cur = (cur + 1u) & hash_mask;
                }
                h_clr(hole);
                return;
            }
            pos = (pos + 1u) & hash_mask;
        }
    };
    auto h_insert = [&](uint32_t key) noexcept {
        uint32_t pos = hash_u32(key) & hash_mask;
        while (h_get(pos)) {
            pos = (pos + 1u) & hash_mask;
        }
        hash_keys[pos] = key;
        h_set(pos);
    };
    auto sift_down16 = [&](uint32_t n, uint32_t root) noexcept {
        for (;;) {
            const uint32_t left = root * 2u + 1u;
            if (left >= n) {
                break;
            }
            uint32_t largest = root;
            if (rep_coord[rep_heap[left]] > rep_coord[rep_heap[largest]]) {
                largest = left;
            }
            const uint32_t right = left + 1u;
            if (right < n && rep_coord[rep_heap[right]] > rep_coord[rep_heap[largest]]) {
                largest = right;
            }
            if (largest == root) {
                break;
            }
            std::swap(rep_heap[root], rep_heap[largest]);
            root = largest;
        }
    };

    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = packet_ids[i];
        if (!FountainEncoder::is_valid_packet_id(K, pid)) {
            return Status::CapacityExceeded;
        }
        if (pid < K) {
            const uint64_t bit = uint64_t{1u} << (pid & 63u);
            if ((src_bits[pid >> 6u] & bit) != 0u) {
                return Status::DuplicatePacket;
            }
            src_bits[pid >> 6u] |= bit;
            ++num_sys;
            continue;
        }
        const uint32_t coord = static_cast<uint32_t>(T + (pid - K));
        uint32_t pos = hash_u32(pid) & hash_mask;
        while (h_get(pos)) {
            if (hash_keys[pos] == pid) {
                return Status::DuplicatePacket;
            }
            pos = (pos + 1u) & hash_mask;
        }
        const bool already_enough = (num_sys + num_rep >= K);
        if (already_enough && coord >= max_rep_coord) {
            continue;
        }
        if (num_rep < K) {
            const uint32_t slot = num_rep++;
            rep_coord[slot] = coord;
            hash_keys[pos] = pid;
            h_set(pos);
            if (slot == 0u || coord > max_rep_coord) {
                max_rep_coord = coord;
            }
        } else {
            if (!heap_built) {
                for (uint32_t j = 0u; j < K; ++j) {
                    rep_heap[j] = static_cast<uint16_t>(j);
                }
                for (uint32_t j = K / 2u; j-- > 0u;) {
                    sift_down16(K, j);
                }
                heap_built = true;
            }
            const uint32_t evict_slot = rep_heap[0];
            const uint32_t evict_pid = static_cast<uint32_t>(K + (rep_coord[evict_slot] - T));
            h_erase(evict_pid);
            h_insert(pid);
            rep_coord[evict_slot] = coord;
            sift_down16(K, 0u);
            max_rep_coord = rep_coord[rep_heap[0]];
        }
    }
    if (num_sys + num_rep < K) {
        return Status::NeedMorePackets;
    }
    out.num_sys = num_sys;
    out.e0 = K - num_sys;
    if (out.e0 == 0u) {
        out.max_retained_coord = K - 1u;
    } else {
        // Zero-recursion iterative heapsort keeps worst-case Fast Path 1 stack strictly <= 23.5 KiB (< 24 KiB).
        auto sift_coord = [&](uint32_t n, uint32_t root) noexcept {
            for (;;) {
                const uint32_t left = root * 2u + 1u;
                if (left >= n) break;
                uint32_t largest = (rep_coord[left] > rep_coord[root]) ? left : root;
                const uint32_t right = left + 1u;
                if (right < n && rep_coord[right] > rep_coord[largest]) largest = right;
                if (largest == root) break;
                std::swap(rep_coord[root], rep_coord[largest]);
                root = largest;
            }
        };
        for (uint32_t j = num_rep / 2u; j-- > 0u;) sift_coord(num_rep, j);
        for (uint32_t end = num_rep; end > 1u; --end) {
            std::swap(rep_coord[0], rep_coord[end - 1u]);
            sift_coord(end - 1u, 0u);
        }
        out.max_retained_coord = std::max<uint32_t>(T - 1u, rep_coord[out.e0 - 1u]);
    }
    return Status::Ok;
}

// Extracted non-inlined 8 KiB chunked bitset scan so `src_chunk[1024]` is never live
// simultaneously with `has_duplicate_repair_noheap` (~9 KiB) during General Path 2.
[[nodiscard]] CHEETAH_FOUNTAIN_NOINLINE
uint32_t plan_scan_earliest_src_dup_noheap(uint32_t K,
                                                         const uint32_t* packet_ids,
                                                         uint32_t first_oob_idx) noexcept {
    uint32_t first_src_dup = first_oob_idx;
    uint64_t src_chunk[1024];  // 65,536 bits = 8 KiB
    for (uint32_t base = 0u; base < K && first_src_dup > 0u; base += 65536u) {
        std::memset(src_chunk, 0, sizeof(src_chunk));
        const uint32_t hi = (K - base < 65536u) ? K : (base + 65536u);
        for (uint32_t i = 0u; i < first_src_dup; ++i) {
            const uint32_t pid = packet_ids[i];
            if (pid >= base && pid < hi) {
                const uint32_t rel = pid - base;
                const uint64_t bit = uint64_t{1u} << (rel & 63u);
                if ((src_chunk[rel >> 6u] & bit) != 0u) {
                    first_src_dup = i;
                    break;
                }
                src_chunk[rel >> 6u] |= bit;
            }
        }
    }
    return first_src_dup;
}

// Zero-heap, bounded-stack (<= 24 KiB) exact left-to-right sequential scan matching
// `FountainDecoder::decode_block()` 1:1 on every input for all K in [1, kMaxK]:
//   - Fast Path 0 (O(N), < 512 B stack): strictly increasing sources & strictly increasing repairs.
//   - Fast Path 1 (O(N), <= 23.5 KiB stack via noinline helper): exact hash-table + max-heap for K <= 1024.
//   - General Path 2 (<= 10 KiB peak stack via noinline helpers, 0 heap): exact bitset + hash-stripe +
//     exact monotonic-M characterization R(i) = {r = packet_ids[j] >= K : j < i && coord(r) <= M(i)}.
[[nodiscard]] Status plan_scan_packet_ids_noheap(uint32_t K,
                                                 const uint32_t* packet_ids,
                                                 uint32_t packet_count,
                                                 PlanScanSummary& out) noexcept {
    out = PlanScanSummary{};
    const uint32_t T = next_pow2(K);
    if (T == 0u) {
        return Status::InvalidArgument;
    }
    if (packet_count == 0u) {
        return Status::NeedMorePackets;
    }

    // Pass 0: Find earliest out-of-horizon index AND check strict monotonicity of sources & repairs.
    uint32_t first_oob_idx = packet_count;
    bool src_strict_inc = true;
    bool rep_strict_inc = true;
    bool have_src = false;
    bool have_rep = false;
    uint32_t last_src = 0u;
    uint32_t last_rep = 0u;
    uint32_t mono_acc_src = 0u;
    uint32_t mono_acc_rep = 0u;
    uint32_t mono_max_rep_coord = 0u;

    for (uint32_t i = 0u; i < packet_count; ++i) {
        const uint32_t pid = packet_ids[i];
        if (!FountainEncoder::is_valid_packet_id(K, pid)) {
            first_oob_idx = i;
            break;
        }
        if (pid < K) {
            if (have_src && pid <= last_src) {
                src_strict_inc = false;
            }
            have_src = true;
            last_src = pid;
            ++mono_acc_src;
        } else {
            if (have_rep && pid <= last_rep) {
                rep_strict_inc = false;
            }
            have_rep = true;
            last_rep = pid;
            if (src_strict_inc && rep_strict_inc && (mono_acc_src + mono_acc_rep < K)) {
                ++mono_acc_rep;
                mono_max_rep_coord = static_cast<uint32_t>(T + (pid - K));
            }
        }
    }

    if (src_strict_inc && rep_strict_inc) {
        if (first_oob_idx < packet_count) {
            return Status::CapacityExceeded;
        }
        if (mono_acc_src + mono_acc_rep < K) {
            return Status::NeedMorePackets;
        }
        out.num_sys = mono_acc_src;
        out.e0 = K - mono_acc_src;
        if (out.e0 == 0u) {
            out.max_retained_coord = K - 1u;
        } else {
            uint32_t seen_r = 0u;
            uint32_t eth_coord = mono_max_rep_coord;
            for (uint32_t i = 0u; i < packet_count; ++i) {
                const uint32_t pid = packet_ids[i];
                if (pid >= K) {
                    ++seen_r;
                    if (seen_r == out.e0) {
                        eth_coord = static_cast<uint32_t>(T + (pid - K));
                        break;
                    }
                }
            }
            out.max_retained_coord = std::max<uint32_t>(T - 1u, eth_coord);
        }
        return Status::Ok;
    }

    // Fast Path 1: K <= 1024 exact O(N) decode_block() simulation (non-inlined 22.75 KiB leaf).
    if (K <= 1024u) {
        return plan_scan_packet_ids_fastpath_k1024(K, T, packet_ids, packet_count, out);
    }

    // General Path 2 (K > 1024, unsorted, zero heap, <= 10 KiB peak stack):
    // Step 2.1: Exact earliest duplicate source in [0, first_oob_idx) via non-inlined 8 KiB bitset.
    const uint32_t first_src_dup = plan_scan_earliest_src_dup_noheap(K, packet_ids, first_oob_idx);

    const uint32_t eff_limit = first_src_dup;
    uint32_t src_in_prefix = 0u;
    uint32_t rep_in_prefix = 0u;
    uint32_t max_rep_c = 0u;
    for (uint32_t i = 0u; i < eff_limit; ++i) {
        const uint32_t pid = packet_ids[i];
        if (pid < K) {
            ++src_in_prefix;
        } else {
            ++rep_in_prefix;
            const uint32_t c = static_cast<uint32_t>(T + (pid - K));
            if (c > max_rep_c) {
                max_rep_c = c;
            }
        }
    }

    // Case 2.2a: eff_limit <= K (every entry in [0, eff_limit) is unconditionally accepted).
    if (eff_limit <= K) {
        if (has_duplicate_repair_noheap(K, packet_ids, eff_limit, rep_in_prefix)) {
            return Status::DuplicatePacket;
        }
        if (first_src_dup < first_oob_idx) {
            return Status::DuplicatePacket;
        }
        if (first_oob_idx < packet_count) {
            return Status::CapacityExceeded;
        }
        if (eff_limit < K) {
            return Status::NeedMorePackets;
        }
        out.num_sys = src_in_prefix;
        out.e0 = K - src_in_prefix;
        out.max_retained_coord =
            (out.e0 == 0u) ? (K - 1u) : std::max<uint32_t>(T - 1u, max_rep_c);
        return Status::Ok;
    }

    // Case 2.2b: eff_limit > K. First check [0, K) for duplicate repairs:
    // because all sources in [0, eff_limit) are distinct, [0, K) has zero errors iff it has
    // zero duplicate repairs — in which case index K is the exact threshold i_0 where
    // num_sys + num_rep == K!
    uint32_t num_sys_cur = 0u;
    uint32_t num_rep_cur = 0u;
    uint32_t cur_M = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const uint32_t pid = packet_ids[i];
        if (pid < K) {
            ++num_sys_cur;
        } else {
            ++num_rep_cur;
            const uint32_t c = static_cast<uint32_t>(T + (pid - K));
            if (c > cur_M) {
                cur_M = c;
            }
        }
    }
    if (has_duplicate_repair_noheap(K, packet_ids, K, num_rep_cur)) {
        return Status::DuplicatePacket;
    }

    // For i in [K, eff_limit): by the exact Monotonic-M theorem,
    // R(i) = {r = packet_ids[j] >= K : j < i && coord(r) <= cur_M}.
    for (uint32_t i = K; i < eff_limit; ++i) {
        const uint32_t pid = packet_ids[i];
        if (pid < K) {
            ++num_sys_cur;
            continue;
        }
        const uint32_t coord = static_cast<uint32_t>(T + (pid - K));
        if (coord > cur_M) {
            continue;
        }
        if (coord == cur_M) {
            return Status::DuplicatePacket;
        }
        // coord < cur_M: in R(i) iff pid appeared anywhere in [0, i).
        for (uint32_t j = 0u; j < i; ++j) {
            if (packet_ids[j] == pid) {
                return Status::DuplicatePacket;
            }
        }
        if (num_rep_cur < K) {
            ++num_rep_cur;
        } else {
            // Evict cur_M and compute exact new_M = max {coord(packet_ids[j]) < cur_M : j <= i}.
            uint32_t new_M = coord;
            for (uint32_t j = 0u; j < i; ++j) {
                const uint32_t pj = packet_ids[j];
                if (pj >= K) {
                    const uint32_t cj = static_cast<uint32_t>(T + (pj - K));
                    if (cj < cur_M && cj > new_M) {
                        new_M = cj;
                    }
                }
            }
            cur_M = new_M;
        }
    }

    if (first_src_dup < first_oob_idx) {
        return Status::DuplicatePacket;
    }
    if (first_oob_idx < packet_count) {
        return Status::CapacityExceeded;
    }
    out.num_sys = num_sys_cur;
    out.e0 = K - num_sys_cur;
    if (out.e0 == 0u) {
        out.max_retained_coord = K - 1u;
    } else if (num_rep_cur == out.e0) {
        out.max_retained_coord = std::max<uint32_t>(T - 1u, cur_M);
    } else {
        // Exact e0-th smallest coordinate in R_final = {c <= cur_M} via <=32-step binary search.
        uint32_t lo = T;
        uint32_t hi = cur_M;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            uint32_t cnt = 0u;
            for (uint32_t j = 0u; j < eff_limit; ++j) {
                const uint32_t pj = packet_ids[j];
                if (pj >= K) {
                    const uint32_t cj = static_cast<uint32_t>(T + (pj - K));
                    if (cj <= mid) {
                        ++cnt;
                    }
                }
            }
            if (cnt >= out.e0) {
                hi = mid;
            } else {
                lo = mid + 1u;
            }
        }
        out.max_retained_coord = std::max<uint32_t>(T - 1u, lo);
    }
    return Status::Ok;
}

// Compute tight plan-specific or conservative per-stripe payload worker-pool bytes for one tier.
[[nodiscard]] bool compute_plan_tier_payload_bytes(Tier tier,
                                                   uint32_t K,
                                                   uint32_t T,
                                                   uint32_t e0,
                                                   uint32_t k_s,
                                                   bool need_b_arena,
                                                   bool need_c2_arena,
                                                   bool need_c1_cauchy,
                                                   bool need_direct_or_res,
                                                   uint32_t c2_tree_deg,
                                                   size_t S,
                                                   const FountainConfig& cfg,
                                                   uint32_t threads,
                                                   size_t& out_bytes) noexcept {
    out_bytes = 0u;
    const size_t plane_bytes = quarter_plane_bytes(S);
    const size_t simd_bytes = align_up(plane_bytes, kSimdAlignment);
    if (plane_bytes == 0u || simd_bytes == 0u) {
        return false;
    }
    const size_t k_sz = static_cast<size_t>(K);
    const size_t t_sz = static_cast<size_t>(T);
    const size_t e0_sz = static_cast<size_t>(e0);
    const size_t ks_sz = static_cast<size_t>(k_s);
    const size_t planes = static_cast<size_t>(tier_planes(tier));
    const uint32_t groups = tier_plane_groups(tier);

    if (e0 == 0u) {
        out_bytes = 0u;
        return true;
    }

    // Preserve historical untiled overflow guard on pathological huge S.
    size_t est_rows = 0u, est_planes = 0u, untiled_est = 0u;
    if (!mul_checked(size_t{4u}, t_sz, est_rows) ||
        !mul_checked(est_rows, planes, est_planes) ||
        !mul_checked(est_planes, simd_bytes, untiled_est) ||
        !add_checked(untiled_est, size_t{16384u}, untiled_est) ||
        untiled_est > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
        return false;
    }

    const size_t sparse_strip = effective_sparse_strip_bytes(cfg);
    const uint32_t target_slabs = ceil_div_u32(threads, groups);
    const size_t max_num_slabs =
        compute_sparse_strip_count(simd_bytes, sparse_strip, target_slabs);

    const size_t dense_rows_2tp = size_t{2u} * t_sz * planes;
    const size_t raw_b_cap =
        (dense_rows_2tp > 0u)
            ? ((size_t{2u * 1024u * 1024u} / dense_rows_2tp) & ~size_t{63u})
            : kCacheLineBytes;
    const size_t b_cap = std::clamp<size_t>(raw_b_cap, kCacheLineBytes, kSparseMergeMaxTileBytes);
    const size_t c1_extra = std::min<size_t>(ks_sz, static_cast<size_t>(cfg.sparse_direct_max_count));

    size_t c2_rows = 0u, c2_row_planes = 0u;
    size_t b_rows = 0u, b_row_planes = 0u;
    size_t d_rows = 0u, d_row_planes = 0u;
    size_t worker_ptr_bytes = 0u;
    if (!add_checked(t_sz, std::max<size_t>(k_sz, e0_sz), c2_rows) ||
        !mul_checked(c2_rows, planes, c2_row_planes) ||
        !mul_checked(size_t{2u}, t_sz, b_rows) ||
        !add_checked(b_rows, e0_sz, b_rows) ||
        !add_checked(b_rows, c1_extra, b_rows) ||
        !mul_checked(b_rows, planes, b_row_planes) ||
        !add_checked(k_sz, e0_sz, d_rows) ||
        !mul_checked(d_rows, planes, d_row_planes) ||
        !mul_checked(k_sz, planes * sizeof(void*) * size_t{3u}, worker_ptr_bytes)) {
        return false;
    }

    size_t max_pool = 0u;
    for (size_t slabs = 1u; slabs <= max_num_slabs; ++slabs) {
        size_t active_tasks = 0u;
        if (!mul_checked(static_cast<size_t>(groups), slabs, active_tasks)) {
            return false;
        }
        const size_t workers = std::min<size_t>(active_tasks, static_cast<size_t>(threads));
        const size_t max_slab_w = max_slab_width(simd_bytes, slabs);
        size_t arena = 0u;

        if (need_c2_arena) {
            const size_t c2_cap = effective_sparse_tile_cap(T, planes, active_tasks);
            const size_t c2_tiled_w = std::min<size_t>(max_slab_w, c2_cap);
            // Account for Tier32 dual-packed L <= 32 width (dual_span <= 64 B).
            const size_t merge_w =
                (tier == Tier::Tier32 && plane_bytes <= size_t{32u} && slabs == 1u)
                    ? size_t{64u}
                    : c2_tiled_w;
            const size_t c2_stride =
                std::max<size_t>(kCacheLineBytes, align_up(merge_w, kCacheLineBytes));
            size_t c2_tile_bytes = 0u;
            if (!mul_checked(c2_row_planes, c2_stride, c2_tile_bytes)) {
                return false;
            }
            const size_t raw_merge =
                poly::sparse_payload_merge_scratch_bytes(tier, c2_tree_deg, merge_w);
            if (is_saturated_size(raw_merge)) {
                return false;
            }
            size_t c2_arena = 0u;
            if (!aligned_add_checked(c2_arena, c2_tile_bytes) ||
                !aligned_add_checked(c2_arena, raw_merge)) {
                return false;
            }
            arena = std::max(arena, c2_arena);
        }

        if (need_b_arena) {
            const size_t b_tiled_w = std::min<size_t>(max_slab_w, b_cap);
            const size_t b_stride =
                std::max<size_t>(kCacheLineBytes, align_up(b_tiled_w, kCacheLineBytes));
            size_t b_arena = 0u;
            if (!mul_checked(b_row_planes, b_stride, b_arena)) {
                return false;
            }
            arena = std::max(arena, b_arena);
        }

        if (need_direct_or_res) {
            const size_t pref_cap =
                (max_slab_w <= size_t{384u}) ? size_t{384u} : kSparseMergeMaxTileBytes;
            const size_t d_tiled_w = std::min<size_t>(max_slab_w, pref_cap);
            const size_t d_stride =
                std::max<size_t>(kCacheLineBytes, align_up(d_tiled_w, kCacheLineBytes));
            size_t d_arena = 0u;
            if (!mul_checked(d_row_planes, d_stride, d_arena)) {
                return false;
            }
            arena = std::max(arena, d_arena);
        }

        size_t per_worker_raw = 0u;
        if (!aligned_add_checked(per_worker_raw, arena) ||
            !aligned_add_checked(per_worker_raw, need_b_arena ? t_sz : size_t{0u}) ||
            !aligned_add_checked(per_worker_raw, worker_ptr_bytes) ||
            !aligned_add_checked(per_worker_raw, size_t{4096u})) {
            return false;
        }
        const size_t per_worker =
            std::max<size_t>(kWorkspaceAlignment, align_up(per_worker_raw, kWorkspaceAlignment));

        size_t pool_req = 0u, task_meta = 0u, cand = 0u;
        if (!mul_checked(workers, per_worker, pool_req) ||
            !mul_checked(workers, sizeof(uint8_t*) + sizeof(size_t) * 2u, task_meta) ||
            task_meta > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) ||
            !add_checked(pool_req, align_up(task_meta, kWorkspaceAlignment), cand)) {
            return false;
        }
        if (cand > max_pool) {
            max_pool = cand;
        }
    }

    // R2-U4 compact Regime B / Hybrid B+C1 L3-optimal slab budget:
    // Match `decode_regime_bc` Step 1b (`single_buf_budget` + `kDualGf16` 4-Boundary Fusion
    // +192 B cross-plane stagger) across `1..max_compact_chunks` so `FountainDecodePlan`
    // NEVER silently steps down `w_slab` from 256 B -> 128 B on `RegimeB_Dense`, while
    // remaining strictly monotonic in `max_threads`!
    if (need_b_arena) {
        const bool is_dual_gf16 = (tier == Tier::Tier16);
        const uint32_t eff_groups = is_dual_gf16 ? 1u : groups;
        const size_t total_width = is_dual_gf16 ? (size_t{2u} * plane_bytes) : plane_bytes;
        const size_t min_slab = effective_min_slab_bytes(cfg);
        const uint32_t c_target_slabs =
            (threads > 1u) ? std::max<uint32_t>(1u, threads / eff_groups) : 1u;
        const size_t c_num_slabs = compute_slab_count(total_width, min_slab, c_target_slabs);
        const size_t max_compact_chunks = std::min<size_t>(
            static_cast<size_t>(eff_groups) * c_num_slabs, static_cast<size_t>(threads));
        const size_t single_rows = planes * t_sz;
        const size_t max_w64 = align_up(total_width, kCacheLineBytes);

        for (size_t c = 1u; c <= max_compact_chunks; ++c) {
            const size_t single_buf_budget =
                (c <= 1u)
                    ? ((T <= 1024u)
                           ? (is_dual_gf16 ? size_t{512u * 1024u} : size_t{768u * 1024u})
                           : ((T >= 8192u)
                                  ? size_t{8u * 1024u * 1024u}
                                  : (is_dual_gf16 ? size_t{2048u * 1024u}
                                                  : size_t{4u * 1024u * 1024u})))
                    : ((is_dual_gf16 && T >= 4096u)
                           ? std::max<size_t>(size_t{512u * 1024u},
                                              ((T >= 8192u) ? size_t{8u * 1024u * 1024u}
                                                            : size_t{4u * 1024u * 1024u}) /
                                                  c)
                           : size_t{512u * 1024u});
            size_t init_w =
                (single_rows > 0u) ? ((single_buf_budget / single_rows) & ~size_t{63u}) : size_t{64u};
            if (init_w < kCacheLineBytes) {
                init_w = kCacheLineBytes;
            } else if (init_w > size_t{512u}) {
                init_w = size_t{512u};
            }
            if (init_w > max_w64) {
                init_w = max_w64;
            }
            size_t one_plane = 0u, worker_slab_raw = 0u, all_slabs = 0u;
            if (!mul_checked(t_sz, init_w, one_plane) ||
                !add_checked(one_plane, size_t{192u}, one_plane) ||
                !mul_checked(size_t{2u} * planes, one_plane, worker_slab_raw) ||
                worker_slab_raw > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u)) {
                return false;
            }
            const size_t worker_slab = align_up(worker_slab_raw, kWorkspaceAlignment);
            if (!mul_checked(c, worker_slab, all_slabs)) {
                return false;
            }
            size_t all_sp = 0u;
            if (need_c1_cauchy && ks_sz > 0u) {
                size_t one_sp = 0u, sp_raw = 0u;
                if (!mul_checked(ks_sz, init_w, one_sp) ||
                    !mul_checked(planes, one_sp, sp_raw) ||
                    sp_raw > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1u) ||
                    !mul_checked(c, align_up(sp_raw, kWorkspaceAlignment), all_sp)) {
                    return false;
                }
            }
            size_t all_ptrs = 0u;
            if (!mul_checked(c, worker_ptr_bytes, all_ptrs)) {
                return false;
            }
            size_t compact_cand = 0u;
            if (!aligned_add_checked(compact_cand, all_slabs) ||
                !aligned_add_checked(compact_cand, all_sp) ||
                !aligned_add_checked(compact_cand, all_ptrs) ||
                !aligned_add_checked(compact_cand, size_t{4096u})) {
                return false;
            }
            if (compact_cand > max_pool) {
                max_pool = compact_cand;
            }
        }
    }

    size_t extra = 0u;
    if (need_c1_cauchy || need_direct_or_res) {
        const size_t elem_sz = tier_elem_bytes(tier);
        const size_t mat_cap_bytes = size_t{2u} * kMaxCauchyTileElems * elem_sz;
        if (!aligned_add_checked(extra, mat_cap_bytes)) {
            return false;
        }
    }
    // Pointer tables used inside Direct aligned_s / Compact C1 / Residual Path B.
    size_t ptr_tbl = 0u;
    if (!mul_checked(k_sz + e0_sz, sizeof(void*) * 8u, ptr_tbl) ||
        !aligned_add_checked(extra, ptr_tbl)) {
        return false;
    }

    if (!aligned_add_checked(max_pool, extra)) {
        return false;
    }
    out_bytes = max_pool;
    return true;
}

template <typename Traits>
[[nodiscard]] Status build_plan_scalars_tier(detail::FountainDecodePlanState* st,
                                             Workspace& ws,
                                             Workspace& init_scratch,
                                             ParallelForFn parallel_for) noexcept {
    using Elem = typename Traits::Elem;
    const uint32_t K = st->k;
    const uint32_t T = st->domain_t;
    const uint32_t log_t = st->log_t;
    const uint32_t num_sys = st->num_sys;
    const uint32_t e0 = st->e0;
    const uint32_t k_s = st->k_s;
    const uint32_t mask_t = T - 1u;
    const KernelTable* const kt = &get_kernels();

    auto* const ps = ws.alloc_zeroed<PlanScalars<Elem>>(1u);
    if (!ps) {
        return Status::WorkspaceTooSmall;
    }
    st->scalars = ps;

    if (st->scalar_kind == PlanScalarKind::ZeroLoss) {
        return Status::Ok;
    }

    if (st->scalar_kind == PlanScalarKind::DirectE1) {
        Elem* const coeffs = ws.alloc<Elem>(K);
        if (!coeffs) {
            return Status::WorkspaceTooSmall;
        }
        Workspace::Scope sc(init_scratch);
        Elem* const denom = init_scratch.alloc<Elem>(K);
        if (!denom) {
            return Status::WorkspaceTooSmall;
        }
        const Elem wl = Traits::omega(st->L0[0]);
        const Elem wr = Traits::omega(st->sel_coords[0]);
        const Elem diff_lr = static_cast<Elem>(wl ^ wr);
        const Elem st_r = Traits::eval_s_coord(log_t, st->sel_coords[0]);
        for (uint32_t i = 0u; i < num_sys; ++i) {
            denom[i] = static_cast<Elem>(Traits::omega(st->S0[i]) ^ wr);
        }
        denom[num_sys] = st_r;
        Traits::batch_inv(denom, coeffs, K);
        for (uint32_t c = 0u; c < K; ++c) {
            coeffs[c] = Traits::mul(diff_lr, coeffs[c]);
        }
        ps->e1_coeffs = coeffs;
        return Status::Ok;
    }

    if (st->scalar_kind == PlanScalarKind::DirectGeneral) {
        Elem* const dst_omega = ws.alloc<Elem>(e0);
        Elem* const src_omega = ws.alloc<Elem>(K);
        Elem* const row_scale = ws.alloc<Elem>(e0);
        Elem* const col_scale = ws.alloc<Elem>(K);
        if (!dst_omega || !src_omega || !row_scale || !col_scale) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t a = 0u; a < e0; ++a) {
            dst_omega[a] = Traits::omega(st->L0[a]);
        }
        for (uint32_t i = 0u; i < num_sys; ++i) {
            src_omega[i] = Traits::omega(st->S0[i]);
        }
        for (uint32_t b = 0u; b < e0; ++b) {
            src_omega[num_sys + b] = Traits::omega(st->sel_coords[b]);
        }

        {
            Workspace::Scope sc(init_scratch);
            Elem* const tmp_in = init_scratch.alloc<Elem>(std::max<uint32_t>(K, e0));
            Elem* const tmp_inv = init_scratch.alloc<Elem>(std::max<uint32_t>(K, e0));
            if (!tmp_in || !tmp_inv) {
                return Status::WorkspaceTooSmall;
            }
            if (e0 <= 8u) {
                Elem* const L_sys_val = init_scratch.alloc<Elem>(num_sys > 0u ? num_sys : 1u);
                Elem* const R_sys_val = init_scratch.alloc<Elem>(num_sys > 0u ? num_sys : 1u);
                Elem* const L_deriv = init_scratch.alloc<Elem>(e0);
                Elem* const R_at_L = init_scratch.alloc<Elem>(e0);
                Elem* const L_at_R = init_scratch.alloc<Elem>(e0);
                Elem* const R_deriv = init_scratch.alloc<Elem>(e0);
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
                Traits::batch_inv(L_deriv, tmp_inv, e0);
                for (uint32_t a = 0u; a < e0; ++a) {
                    row_scale[a] = Traits::mul(R_at_L[a], tmp_inv[a]);
                }
                if (num_sys > 0u) {
                    Traits::batch_inv(R_sys_val, tmp_inv, num_sys);
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        col_scale[i] = Traits::mul(L_sys_val[i], tmp_inv[i]);
                    }
                }
                for (uint32_t b = 0u; b < e0; ++b) {
                    tmp_in[b] = Traits::mul(Traits::eval_s_coord(log_t, st->sel_coords[b]),
                                            R_deriv[b]);
                }
                Traits::batch_inv(tmp_in, tmp_inv, e0);
                for (uint32_t b = 0u; b < e0; ++b) {
                    col_scale[num_sys + b] = Traits::mul(L_at_R[b], tmp_inv[b]);
                }
            } else {
                poly::SwapRatioLocators<Elem> loc{};
                if (!Traits::compute_swap_ratio_locators(T, st->L0, st->sel_coords, e0, loc,
                                                         init_scratch)) {
                    return Status::WorkspaceTooSmall;
                }
                for (uint32_t a = 0u; a < e0; ++a) {
                    tmp_in[a] = loc.L_sys[st->L0[a]];
                }
                Traits::batch_inv(tmp_in, tmp_inv, e0);
                for (uint32_t a = 0u; a < e0; ++a) {
                    row_scale[a] = Traits::mul(loc.R_sys[st->L0[a]], tmp_inv[a]);
                }
                if (num_sys > 0u) {
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        tmp_in[i] = loc.R_sys[st->S0[i]];
                    }
                    Traits::batch_inv(tmp_in, tmp_inv, num_sys);
                    for (uint32_t i = 0u; i < num_sys; ++i) {
                        col_scale[i] = Traits::mul(loc.L_sys[st->S0[i]], tmp_inv[i]);
                    }
                }
                for (uint32_t b = 0u; b < e0; ++b) {
                    tmp_in[b] = Traits::mul(Traits::eval_s_coord(log_t, st->sel_coords[b]),
                                            loc.R_deriv_rep[b]);
                }
                Traits::batch_inv(tmp_in, tmp_inv, e0);
                for (uint32_t b = 0u; b < e0; ++b) {
                    col_scale[num_sys + b] = Traits::mul(loc.L_rep[b], tmp_inv[b]);
                }
            }
        }

        ps->direct_dst_omega = dst_omega;
        ps->direct_src_omega = src_omega;
        ps->direct_row_scale = row_scale;
        ps->direct_col_scale = col_scale;

        const uint64_t full_elems = static_cast<uint64_t>(e0) * static_cast<uint64_t>(K);
        if (full_elems <= static_cast<uint64_t>(kMaxCauchyTileElems)) {
            const Workspace::Mark dm_mark = ws.mark();
            Elem* const mat = ws.alloc<Elem>(static_cast<size_t>(full_elems));
            if (mat) {
                Workspace::Scope dsc(init_scratch);
                Elem* const denom = init_scratch.alloc<Elem>(static_cast<size_t>(full_elems));
                if (denom) {
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const Elem da = dst_omega[a];
                        Elem* const drow = denom + static_cast<size_t>(a) * K;
                        for (uint32_t c = 0u; c < K; ++c) {
                            drow[c] = static_cast<Elem>(da ^ src_omega[c]);
                        }
                    }
                    Traits::batch_inv(denom, mat, static_cast<size_t>(full_elems));
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const Elem rs = row_scale[a];
                        Elem* const mrow = mat + static_cast<size_t>(a) * K;
                        for (uint32_t c = 0u; c < K; ++c) {
                            mrow[c] = Traits::mul(Traits::mul(rs, col_scale[c]), mrow[c]);
                        }
                    }
                    ps->direct_mat = mat;
                } else {
                    ws.rewind(dm_mark);
                }
            }
        }
        return Status::Ok;
    }

    if (st->scalar_kind == PlanScalarKind::Residual) {
        uint32_t* const local_targets = ws.alloc<uint32_t>(e0);
        Elem* const L_omega = ws.alloc<Elem>(e0);
        Elem* const R_omega = ws.alloc<Elem>(e0);
        Elem* const st_r_arr = ws.alloc<Elem>(e0);
        if (!local_targets || !L_omega || !R_omega || !st_r_arr) {
            return Status::WorkspaceTooSmall;
        }
        ps->res_blk_shifts[0] = Elem{0u};
        ps->res_blk_shifts[1] = Elem{0u};
        for (uint32_t bi = 0u; bi < st->total_blocks; ++bi) {
            const BlockRange br = st->all_blocks[bi];
            ps->res_blk_shifts[bi] = Traits::omega(br.blk << log_t);
            for (uint32_t j = 0u; j < br.count; ++j) {
                local_targets[br.start_idx + j] = st->sel_coords[br.start_idx + j] & mask_t;
            }
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            L_omega[i] = Traits::omega(st->L0[i]);
            R_omega[i] = Traits::omega(st->sel_coords[i]);
            st_r_arr[i] = Traits::eval_s_coord(log_t, st->sel_coords[i]);
        }
        ps->res_local_targets = local_targets;
        ps->res_L_omega = L_omega;
        ps->res_R_omega = R_omega;
        ps->res_st_r_arr = st_r_arr;

        const uint64_t ee64 = static_cast<uint64_t>(e0) * static_cast<uint64_t>(e0);
        if (ee64 <= static_cast<uint64_t>(kMaxCauchyTileElems)) {
            const size_t ee = static_cast<size_t>(ee64);
            const Workspace::Mark mat_mark = ws.mark();
            Elem* const mat_cand = ws.alloc<Elem>(ee);
            if (mat_cand) {
                bool built = false;
                uint32_t diag = detail::kDiagResidualLogDirect;
                if constexpr (Traits::kTier == Tier::Tier8 || Traits::kTier == Tier::Tier16) {
                    if (e0 <= 256u) {
                        Workspace::Scope lsc(init_scratch);
                        if (build_log_cauchy_inverse_matrix<Elem>(L_omega, R_omega, st_r_arr, e0,
                                                                  mat_cand, init_scratch)) {
                            built = true;
                            diag = detail::kDiagResidualLogDirect;
                        }
                    }
                }
                if (!built) {
                    Workspace::Scope wsc(init_scratch);
                    Elem* const inv_st_r = init_scratch.alloc<Elem>(e0);
                    Elem* const col_scale = init_scratch.alloc<Elem>(e0);
                    Elem* const denom = init_scratch.alloc<Elem>(ee);
                    poly::CauchyBurstWeights<Elem> cw{};
                    if (inv_st_r && col_scale && denom &&
                        Traits::compute_cauchy_burst_weights(L_omega, R_omega, e0, cw,
                                                             init_scratch)) {
                        Traits::batch_inv(st_r_arr, inv_st_r, e0);
                        for (uint32_t b = 0u; b < e0; ++b) {
                            col_scale[b] = Traits::mul(cw.col_scale[b], inv_st_r[b]);
                        }
                        for (uint32_t a = 0u; a < e0; ++a) {
                            const Elem la = L_omega[a];
                            Elem* const drow = denom + static_cast<size_t>(a) * e0;
                            for (uint32_t b = 0u; b < e0; ++b) {
                                drow[b] = static_cast<Elem>(la ^ R_omega[b]);
                            }
                        }
                        Traits::batch_inv(denom, mat_cand, ee);
                        for (uint32_t a = 0u; a < e0; ++a) {
                            const Elem rs = cw.row_scale[a];
                            Elem* const mrow = mat_cand + static_cast<size_t>(a) * e0;
                            for (uint32_t b = 0u; b < e0; ++b) {
                                mrow[b] = Traits::mul(Traits::mul(rs, col_scale[b]), mrow[b]);
                            }
                        }
                        built = true;
                        diag = detail::kDiagResidualTiledFallback;
                    }
                }
                if (built) {
                    ps->res_full_mat = mat_cand;
                    ps->res_full_mat_diag = diag;
                } else {
                    ws.rewind(mat_mark);
                }
            }
        }
        return Status::Ok;
    }

    if (st->scalar_kind == PlanScalarKind::CompleteBlock) {
        if constexpr (Traits::kTier == Tier::Tier32) {
            if (log_t > 0u && log_t <= 16u && st->total_blocks == 1u) {
                const uint32_t blk = st->all_blocks[0].blk;
                const uint32_t blk_epoch = (blk << log_t) >> 16u;
                if (blk_epoch >= 1u) {
                    const uint32_t shift_b = Traits::omega(blk << log_t);
                    const uint32_t saved_x8 = block_rebase_saved_x8(log_t, shift_b);
                    if (saved_x8 > complete_block_rebase_threshold_x8(kt->isa, log_t)) {
                        if (build_additive_rebase_plan(log_t, blk_epoch, ps->complete_rebase, ws)) {
                            ps->complete_has_rebase = true;
                        }
                    }
                }
            }
        }
        return Status::Ok;
    }

    uint32_t eff_threads = 1u;
    if (parallel_for.enabled()) {
        eff_threads = std::min<uint32_t>(parallel_for.num_threads, kMaxThreadsBudget);
        if (st->cfg.max_parallel_threads > 0u) {
            eff_threads = std::min<uint32_t>(eff_threads, st->cfg.max_parallel_threads);
        }
    }

    if (st->scalar_kind == PlanScalarKind::RaggedDyadic) {
        bool ran_par = false;
        if (!build_ragged_dyadic_scalars<Traits>(
                K, T, T >> 2u, num_sys, e0, st->S0, st->L0, st->sel_coords, kt,
                parallel_for, eff_threads, ws, init_scratch,
                ps->ragged_m, ps->ragged_d, ps->ragged_off, ps->ragged_trees,
                ps->ragged_w_scale, ps->ragged_c_eval, ran_par)) {
            return Status::WorkspaceTooSmall;
        }
        return Status::Ok;
    }

    if (st->scalar_kind == PlanScalarKind::Midpoint2Way) {
        bool ran_par = false;
        if (!build_midpoint_2way_scalars<Traits>(
                K, T, num_sys, e0, st->S0, st->L0, st->sel_coords, kt,
                parallel_for, eff_threads, ws, init_scratch,
                ps->mid_deg_l, ps->mid_deg_r, ps->mid_left_tree, ps->mid_right_tree,
                ps->mid_w_scale_L, ps->mid_w_scale_R, ps->mid_c_L, ps->mid_c_R, ran_par)) {
            return Status::WorkspaceTooSmall;
        }
        return Status::Ok;
    }

    // SwapRatioBC: precompute Swap-Ratio weights, dense masks/shifts, EpochPlan + chains,
    // C1 Cauchy matrix (if fits), and C2 SparsePayloadTree + inv_Asp_at_L0!
    if (!build_swap_ratio_weights<Traits>(
            K, T, log_t, num_sys, e0, st->S0, st->L0, st->sel_coords,
            st->dense_blocks, st->num_dense_blocks, st->sparse_indices, k_s,
            /*want_reuse_r_tree=*/false, ws, init_scratch,
            ps->sys_scale, ps->dense_rep_scale, ps->sparse_rep_scale,
            ps->inv_L_deriv, ps->post_scale, nullptr)) {
        return Status::WorkspaceTooSmall;
    }

    ps->use_fft_targets_regb = should_use_fft_targets_regb(st->L0, e0, log_t);
    if constexpr (Traits::kTier == Tier::Tier32) {
        ps->epoch_plan = build_epoch_plan(st->dense_blocks, st->num_dense_blocks, st->sel_coords,
                                          log_t, T, st->S0, num_sys, st->L0, e0,
                                          ps->use_fft_targets_regb, kt->isa);
        if (ps->epoch_plan.active && ps->epoch_plan.num_qual_non_anchor > 0u &&
            ps->epoch_plan.num_qual_non_anchor <= 4u) {
            const Workspace::Mark ch_mark = ws.mark();
            bool ok = true;
            for (uint32_t q = 0u; q < ps->epoch_plan.num_qual_non_anchor; ++q) {
                const uint32_t cur_ep =
                    ps->epoch_plan.runs[ps->epoch_plan.qual_non_anchor_runs[q]].epoch;
                const uint32_t next_ep =
                    (q + 1u < ps->epoch_plan.num_qual_non_anchor)
                        ? ps->epoch_plan.runs[ps->epoch_plan.qual_non_anchor_runs[q + 1u]].epoch
                        : ps->epoch_plan.anchor_ep;
                if (!build_additive_rebase_plan(log_t, cur_ep ^ next_ep, ps->chain_plans[q], ws)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                ps->num_chain_plans = ps->epoch_plan.num_qual_non_anchor;
            } else {
                ws.rewind(ch_mark);
                ps->num_chain_plans = 0u;
            }
        }
    }

    if (st->num_dense_blocks > 0u) {
        ps->dense_valid_counts = ws.alloc<uint32_t>(st->num_dense_blocks);
        ps->dense_shifts = ws.alloc<Elem>(st->num_dense_blocks);
        if (!ps->dense_valid_counts || !ps->dense_shifts) {
            return Status::WorkspaceTooSmall;
        }
        const size_t mask_bytes = static_cast<size_t>(st->num_dense_blocks) * T;
        if (st->num_dense_blocks <= 16u && mask_bytes <= (size_t{1u} << 20u)) {
            ps->dense_masks = ws.alloc_zeroed<uint8_t>(mask_bytes);
            if (!ps->dense_masks) {
                return Status::WorkspaceTooSmall;
            }
        }
        for (uint32_t d = 0u; d < st->num_dense_blocks; ++d) {
            const BlockRange db = st->dense_blocks[d];
            ps->dense_shifts[d] = Traits::omega(db.blk << log_t);
            const uint32_t max_off = st->sel_coords[db.start_idx + db.count - 1u] & mask_t;
            ps->dense_valid_counts[d] = max_off + 1u;
            if (ps->dense_masks != nullptr) {
                uint8_t* const mptr = ps->dense_masks + static_cast<size_t>(d) * T;
                for (uint32_t i = db.start_idx; i < db.start_idx + db.count; ++i) {
                    mptr[st->sel_coords[i] & mask_t] = 1u;
                }
            }
        }
    }

    const bool use_c1 =
        (k_s > 0u) && (std::min<uint32_t>(k_s, e0) <= st->cfg.sparse_direct_max_count);
    const bool use_c2 = (k_s > 0u) && !use_c1;
    ps->use_c2 = use_c2;
    ps->c2_direct_inv_l_deriv = use_c2 && (st->num_dense_blocks == 0u);

    if (use_c1) {
        const uint64_t ek64 = static_cast<uint64_t>(e0) * static_cast<uint64_t>(k_s);
        if (ek64 <= static_cast<uint64_t>(kMaxCauchyTileElems)) {
            const Workspace::Mark c1_mark = ws.mark();
            Elem* const mat = ws.alloc<Elem>(static_cast<size_t>(ek64));
            if (mat) {
                Workspace::Scope c1sc(init_scratch);
                Elem* const sp_omega = init_scratch.alloc<Elem>(k_s);
                Elem* const c1_denom = init_scratch.alloc<Elem>(static_cast<size_t>(ek64));
                if (sp_omega && c1_denom) {
                    for (uint32_t j = 0u; j < k_s; ++j) {
                        sp_omega[j] = Traits::omega(st->sel_coords[st->sparse_indices[j]]);
                    }
                    for (uint32_t a = 0u; a < e0; ++a) {
                        const Elem la = Traits::omega(st->L0[a]);
                        Elem* const drow = c1_denom + static_cast<size_t>(a) * k_s;
                        for (uint32_t j = 0u; j < k_s; ++j) {
                            drow[j] = static_cast<Elem>(la ^ sp_omega[j]);
                        }
                    }
                    Traits::batch_inv(c1_denom, mat, static_cast<size_t>(ek64));
                    for (uint32_t a = 0u; a < e0; ++a) {
                        Elem* const mrow = mat + static_cast<size_t>(a) * k_s;
                        for (uint32_t j = 0u; j < k_s; ++j) {
                            mrow[j] = Traits::mul(mrow[j], ps->sparse_rep_scale[j]);
                        }
                    }
                    ps->c1_mat = mat;
                } else {
                    ws.rewind(c1_mark);
                }
            }
        }
    } else if (use_c2) {
        Workspace::Scope sp_sc(init_scratch);
        uint32_t* const sp_coords = init_scratch.alloc<uint32_t>(k_s);
        if (!sp_coords) {
            return Status::WorkspaceTooSmall;
        }
        for (uint32_t j = 0u; j < k_s; ++j) {
            sp_coords[j] = st->sel_coords[st->sparse_indices[j]];
        }
        if (!Traits::build_sparse_payload_tree(sp_coords, k_s, ps->c2_sp_tree, ws)) {
            return Status::WorkspaceTooSmall;
        }
        if (!ps->c2_direct_inv_l_deriv) {
            Elem* const inv_asp = ws.alloc<Elem>(e0);
            if (!inv_asp) {
                return Status::WorkspaceTooSmall;
            }
            Workspace::Scope eval_sc(init_scratch);
            Elem* const Asp_at_L0 = init_scratch.alloc<Elem>(e0);
            if (!Asp_at_L0) {
                return Status::WorkspaceTooSmall;
            }
            if (e0 * 8u < T) {
                Elem* const L_omega = init_scratch.alloc<Elem>(e0);
                if (!L_omega) {
                    return Status::WorkspaceTooSmall;
                }
                for (uint32_t a = 0u; a < e0; ++a) {
                    L_omega[a] = Traits::omega(st->L0[a]);
                }
                if (!Traits::eval_multipoint(ps->c2_sp_tree.A_sp_poly(), ps->c2_sp_tree.A_sp_len(),
                                             L_omega, e0, Asp_at_L0, init_scratch)) {
                    return Status::WorkspaceTooSmall;
                }
            } else {
                Elem* const eval_buf = init_scratch.alloc<Elem>(T);
                if (!eval_buf) {
                    return Status::WorkspaceTooSmall;
                }
                Traits::fold_poly_to_coset(ps->c2_sp_tree.A_sp_poly(), ps->c2_sp_tree.A_sp_len(),
                                           log_t, Elem{0u}, eval_buf);
                Traits::lch_fft_scalar(eval_buf, T, Elem{0u});
                for (uint32_t a = 0u; a < e0; ++a) {
                    Asp_at_L0[a] = eval_buf[st->L0[a]];
                }
            }
            Traits::batch_inv(Asp_at_L0, inv_asp, e0);
            ps->c2_inv_Asp_at_L0 = inv_asp;
        }
    }
    return Status::Ok;
}

}  // namespace

size_t FountainDecodePlan::required_workspace_bytes(uint32_t K,
                                                    const uint32_t* packet_ids,
                                                    uint32_t packet_count,
                                                    const FountainConfig& cfg) noexcept {
    if (K == 0u || K > kMaxK || !is_valid_config(cfg) || packet_ids == nullptr) {
        return 0u;
    }
    if (packet_count > 0u) {
        size_t ids_bytes = 0u;
        if (!mul_checked(static_cast<size_t>(packet_count), sizeof(uint32_t), ids_bytes)) {
            return 0u;
        }
    }
    const uint32_t T = next_pow2(K);
    if (T == 0u) {
        return 0u;
    }
    PlanScanSummary scan{};
    if (!is_ok(plan_scan_packet_ids_noheap(K, packet_ids, packet_count, scan))) {
        return 0u;
    }

    const uint32_t num_sys = scan.num_sys;
    const uint32_t e0 = scan.e0;
    const uint32_t log_t = (K <= 1u) ? 0u : ceil_log2(K);
    const Tier size_tier =
        (e0 == 0u) ? FountainEncoder::base_tier_for_k(K) : tier_for_coord(scan.max_retained_coord);
    const size_t elem_sz = tier_elem_bytes(size_tier);

    size_t k_u8 = 0u, k_u32 = 0u, nsys_u32 = 0u, e0_u32 = 0u, e0_br = 0u, pkt_u8 = 0u;
    if (!mul_checked(static_cast<size_t>(K), sizeof(uint8_t), k_u8) ||
        !mul_checked(static_cast<size_t>(K), sizeof(uint32_t), k_u32) ||
        !mul_checked(static_cast<size_t>(num_sys), sizeof(uint32_t), nsys_u32) ||
        !mul_checked(static_cast<size_t>(e0), sizeof(uint32_t), e0_u32) ||
        !mul_checked(static_cast<size_t>(e0), sizeof(BlockRange), e0_br) ||
        !mul_checked(static_cast<size_t>(packet_count), sizeof(uint8_t), pkt_u8)) {
        return 0u;
    }

    size_t total = 0u;
    if (!aligned_add_checked(total, sizeof(detail::FountainDecodePlanState)) ||
        !aligned_add_checked(total, k_u8) ||     // src_present
        !aligned_add_checked(total, k_u32) ||    // src_input_idx
        !aligned_add_checked(total, nsys_u32) || // S0
        !aligned_add_checked(total, e0_u32) ||   // L0
        !aligned_add_checked(total, e0_u32) ||   // sel_coords
        !aligned_add_checked(total, e0_u32) ||   // sel_slots
        !aligned_add_checked(total, e0_u32) ||   // sel_rep_input_idx
        !aligned_add_checked(total, pkt_u8) ||   // input_flags
        !aligned_add_checked(total, e0_br) ||    // all_blocks
        !aligned_add_checked(total, e0_br) ||    // dense_blocks
        !aligned_add_checked(total, e0_u32)) {   // sparse_indices
        return 0u;
    }

    if (e0 == 0u) {
        if (!aligned_add_checked(total, sizeof(PlanScalars<uint32_t>)) ||
            !aligned_add_checked(total, size_t{2048u})) {
            return 0u;
        }
        return total;
    }

    if (!aligned_add_checked(total, sizeof(PlanScalars<uint32_t>))) {
        return 0u;
    }

    size_t k_elem = 0u, e0_elem = 0u, nsys_elem = 0u;
    if (!mul_checked(static_cast<size_t>(K), elem_sz, k_elem) ||
        !mul_checked(static_cast<size_t>(e0), elem_sz, e0_elem) ||
        !mul_checked(static_cast<size_t>(num_sys), elem_sz, nsys_elem)) {
        return 0u;
    }

    const IsaLevel isa = get_kernels().isa;
    const uint32_t eff_tau_direct =
        (cfg.direct_cauchy_max_erasures == FountainConfig::kAutoThreshold)
            ? thresholds::mode1_tau_direct(K, size_t{1408u}, isa)
            : cfg.direct_cauchy_max_erasures;
    const uint32_t eff_tau_residual =
        (cfg.residual_fastpath_max_erasures == FountainConfig::kAutoThreshold)
            ? thresholds::mode1_tau_residual(K, isa)
            : cfg.residual_fastpath_max_erasures;

    size_t scalar_peak = 0u;

    // 1. DirectE1 / DirectGeneral
    if (e0 <= eff_tau_direct) {
        size_t dir_b = 0u;
        if (e0 == 1u) {
            if (!aligned_add_checked(dir_b, k_elem)) {
                return 0u;
            }
        } else {
            const uint64_t ek64 = static_cast<uint64_t>(e0) * static_cast<uint64_t>(K);
            size_t dm_b = 0u;
            if (ek64 <= static_cast<uint64_t>(kMaxCauchyTileElems) &&
                !mul_checked(static_cast<size_t>(ek64), elem_sz, dm_b)) {
                return 0u;
            }
            if (!aligned_add_checked(dir_b, e0_elem) ||
                !aligned_add_checked(dir_b, k_elem) ||
                !aligned_add_checked(dir_b, e0_elem) ||
                !aligned_add_checked(dir_b, k_elem) ||
                !aligned_add_checked(dir_b, dm_b)) {
                return 0u;
            }
        }
        scalar_peak = std::max(scalar_peak, dir_b);
    }

    // 2. Residual
    if (e0 > eff_tau_direct && eff_tau_residual > eff_tau_direct && e0 <= eff_tau_residual) {
        size_t res_b = 0u;
        const uint64_t ee64 = static_cast<uint64_t>(e0) * static_cast<uint64_t>(e0);
        size_t fm_b = 0u;
        if (ee64 <= static_cast<uint64_t>(kMaxCauchyTileElems) &&
            !mul_checked(static_cast<size_t>(ee64), elem_sz, fm_b)) {
            return 0u;
        }
        if (!aligned_add_checked(res_b, e0_u32) ||
            !aligned_add_checked(res_b, e0_elem) ||
            !aligned_add_checked(res_b, e0_elem) ||
            !aligned_add_checked(res_b, e0_elem) ||
            !aligned_add_checked(res_b, fm_b)) {
            return 0u;
        }
        scalar_peak = std::max(scalar_peak, res_b);
    }

    // 3. CompleteBlock / RaggedDyadic / Midpoint2Way / SwapRatioBC
    if (e0 > eff_tau_direct) {
        if (e0 == K && K == T && size_tier == Tier::Tier32 && log_t <= 16u) {
            size_t cb_b = 0u;
            if (!aligned_add_checked(cb_b, additive_rebase_plan_bytes(T))) {
                return 0u;
            }
            scalar_peak = std::max(scalar_peak, cb_b);
        }

        const bool midpoint_elig =
            (K >= 32u && e0 > cfg.sparse_direct_max_count &&
             static_cast<uint64_t>(e0) * 100ull >=
                 static_cast<uint64_t>(K) * static_cast<uint64_t>(kMidpointMinLossPct));
        if (midpoint_elig) {
            if (T >= 16u && K > (T >> 1u) && K <= T - (T >> 3u)) {
                uint32_t d[4]{};
                uint32_t off[4]{};
                uint32_t m = 0u;
                compute_ragged_partition<uint32_t>(K, T >> 2u, d, off, m);
                size_t rag_b = 0u;
                for (uint32_t i = 0u; i < m; ++i) {
                    const size_t tb = poly::sparse_payload_tree_workspace_bytes(size_tier, d[i]);
                    size_t wi_b = 0u;
                    if (is_saturated_size(tb) ||
                        !mul_checked(static_cast<size_t>(d[i]), elem_sz, wi_b) ||
                        !aligned_add_checked(rag_b, tb) ||
                        !aligned_add_checked(rag_b, wi_b) ||
                        !aligned_add_checked(rag_b, e0_elem)) {
                        return 0u;
                    }
                }
                if (!aligned_add_checked(rag_b, size_t{4096u})) {
                    return 0u;
                }
                scalar_peak = std::max(scalar_peak, rag_b);
            } else {
                const uint32_t deg_l = K >> 1u;
                const uint32_t deg_r = K - deg_l;
                const size_t lt_b = poly::sparse_payload_tree_workspace_bytes(size_tier, deg_l);
                const size_t rt_b = poly::sparse_payload_tree_workspace_bytes(size_tier, deg_r);
                size_t mid_b = 0u, wl_b = 0u, wr_b = 0u;
                if (is_saturated_size(lt_b) || is_saturated_size(rt_b) ||
                    !mul_checked(static_cast<size_t>(deg_l), elem_sz, wl_b) ||
                    !mul_checked(static_cast<size_t>(deg_r), elem_sz, wr_b) ||
                    !aligned_add_checked(mid_b, lt_b) ||
                    !aligned_add_checked(mid_b, rt_b) ||
                    !aligned_add_checked(mid_b, wl_b) ||
                    !aligned_add_checked(mid_b, wr_b) ||
                    !aligned_add_checked(mid_b, e0_elem) ||
                    !aligned_add_checked(mid_b, e0_elem) ||
                    !aligned_add_checked(mid_b, size_t{4096u})) {
                    return 0u;
                }
                scalar_peak = std::max(scalar_peak, mid_b);
            }
        }

        // SwapRatioBC
        size_t bc_b = 0u;
        const size_t dense_mask_cap =
            std::min<size_t>(size_t{1u} << 20u,
                             static_cast<size_t>(std::min<uint32_t>(e0, 16u)) *
                                 static_cast<size_t>(T));
        size_t chain_b = 0u;
        if (size_tier == Tier::Tier32 && log_t <= 16u && scan.max_retained_coord >= 65536u) {
            if (!mul_checked(static_cast<size_t>(std::min<uint32_t>(e0, 4u)),
                             additive_rebase_plan_bytes(T), chain_b)) {
                return 0u;
            }
        }
        size_t c1_b = 0u;
        if (cfg.sparse_direct_max_count > 0u) {
            const uint64_t ek64 =
                static_cast<uint64_t>(e0) *
                static_cast<uint64_t>(std::min<uint32_t>(e0, cfg.sparse_direct_max_count));
            const size_t cap_e = static_cast<size_t>(
                std::min<uint64_t>(ek64, static_cast<uint64_t>(kMaxCauchyTileElems)));
            if (!mul_checked(cap_e, elem_sz, c1_b)) {
                return 0u;
            }
        }
        size_t c2_b = 0u;
        if (e0 > cfg.sparse_direct_max_count) {
            const size_t sp_tb = poly::sparse_payload_tree_workspace_bytes(size_tier, e0);
            if (is_saturated_size(sp_tb) ||
                !aligned_add_checked(c2_b, sp_tb) ||
                !aligned_add_checked(c2_b, e0_elem)) {
                return 0u;
            }
        }
        if (!aligned_add_checked(bc_b, nsys_elem) ||     // sys_scale
            !aligned_add_checked(bc_b, e0_elem) ||       // dense_rep_scale
            !aligned_add_checked(bc_b, e0_elem) ||       // sparse_rep_scale
            !aligned_add_checked(bc_b, e0_elem) ||       // inv_L_deriv
            !aligned_add_checked(bc_b, e0_elem) ||       // post_scale
            !aligned_add_checked(bc_b, e0_u32) ||        // dense_valid_counts
            !aligned_add_checked(bc_b, e0_elem) ||       // dense_shifts
            !aligned_add_checked(bc_b, dense_mask_cap) ||
            !aligned_add_checked(bc_b, chain_b) ||
            !aligned_add_checked(bc_b, std::max(c1_b, c2_b))) {
            return 0u;
        }
        scalar_peak = std::max(scalar_peak, bc_b);
    }

    if (!aligned_add_checked(total, scalar_peak) ||
        !aligned_add_checked(total, size_t{8192u})) {
        return 0u;
    }
    return total;
}

size_t FountainDecodePlan::required_init_scratch_bytes(uint32_t K,
                                                       const uint32_t* packet_ids,
                                                       uint32_t packet_count,
                                                       const FountainConfig& cfg,
                                                       uint32_t max_threads) noexcept {
    if (K == 0u || K > kMaxK || !is_valid_config(cfg) || packet_ids == nullptr) {
        return 0u;
    }
    if (packet_count > 0u) {
        size_t ids_bytes = 0u;
        if (!mul_checked(static_cast<size_t>(packet_count), sizeof(uint32_t), ids_bytes)) {
            return 0u;
        }
    }
    const uint32_t T = next_pow2(K);
    if (T == 0u) {
        return 0u;
    }
    PlanScanSummary scan{};
    if (!is_ok(plan_scan_packet_ids_noheap(K, packet_ids, packet_count, scan))) {
        return 0u;
    }

    uint32_t threads = std::clamp<uint32_t>(max_threads == 0u ? 1u : max_threads,
                                            1u, kMaxThreadsBudget);
    if (cfg.max_parallel_threads > 0u && cfg.max_parallel_threads < threads) {
        threads = cfg.max_parallel_threads;
    }

    const uint32_t e0 = scan.e0;
    const Tier size_tier =
        (e0 == 0u) ? FountainEncoder::base_tier_for_k(K) : tier_for_coord(scan.max_retained_coord);
    const size_t elem_sz = tier_elem_bytes(size_tier);
    const uint32_t hash_cap = repair_hash_capacity(K);

    // 1. Scan & block-partitioning scratch (reclaimed via Scope before scalar build!).
    size_t k_u32 = 0u, h_u32 = 0u, h_u8 = 0u, k_rp = 0u, e0_bc = 0u, e0_u8 = 0u;
    if (!mul_checked(static_cast<size_t>(K), sizeof(uint32_t), k_u32) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint32_t), h_u32) ||
        !mul_checked(static_cast<size_t>(hash_cap), sizeof(uint8_t), h_u8) ||
        !mul_checked(static_cast<size_t>(K), sizeof(RepairPair), k_rp) ||
        !mul_checked(static_cast<size_t>(e0), sizeof(BlockCostEntry), e0_bc) ||
        !mul_checked(static_cast<size_t>(e0), sizeof(uint8_t), e0_u8)) {
        return 0u;
    }
    size_t scan_bytes = 0u;
    if (!aligned_add_checked(scan_bytes, k_u32) ||  // rep_packet_id
        !aligned_add_checked(scan_bytes, k_u32) ||  // rep_coord
        !aligned_add_checked(scan_bytes, k_u32) ||  // rep_input_idx
        !aligned_add_checked(scan_bytes, k_u32) ||  // rep_heap
        !aligned_add_checked(scan_bytes, h_u32) ||  // rep_hash_keys
        !aligned_add_checked(scan_bytes, h_u8) ||   // rep_hash_used
        !aligned_add_checked(scan_bytes, k_rp) ||   // RepairPair[K]
        !aligned_add_checked(scan_bytes, e0_bc) ||  // BlockCostEntry[e0]
        !aligned_add_checked(scan_bytes, e0_u8) ||  // is_dense_blk[e0]
        !aligned_add_checked(scan_bytes, size_t{4096u})) {
        return 0u;
    }
    if (e0 == 0u) {
        return scan_bytes;
    }

    size_t k_elem = 0u, e0_elem = 0u, t_elem = 0u;
    if (!mul_checked(static_cast<size_t>(K), elem_sz, k_elem) ||
        !mul_checked(static_cast<size_t>(e0), elem_sz, e0_elem) ||
        !mul_checked(static_cast<size_t>(T), elem_sz, t_elem)) {
        return 0u;
    }

    size_t build_peak = 0u;

    // Direct / Residual / SwapRatioBC locator + eval scratch
    const size_t loc_b = poly::swap_ratio_locators_workspace_bytes(size_tier, T, e0);
    const size_t cw_b = poly::cauchy_burst_weights_workspace_bytes(size_tier, e0);
    const size_t mp_b = poly::multipoint_eval_workspace_bytes(
        size_tier, e0, static_cast<size_t>(e0) + 1u);
    if (is_saturated_size(loc_b) || is_saturated_size(cw_b) || is_saturated_size(mp_b)) {
        return 0u;
    }
    size_t sw_b = 0u;
    const size_t cauchy_tmp = kMaxCauchyTileElems * elem_sz;
    if (!aligned_add_checked(sw_b, loc_b) ||
        !aligned_add_checked(sw_b, k_elem) ||
        !aligned_add_checked(sw_b, k_elem) ||
        !aligned_add_checked(sw_b, e0_elem) ||
        !aligned_add_checked(sw_b, e0_elem) ||
        !aligned_add_checked(sw_b, e0_elem)) {
        return 0u;
    }
    size_t res_b = 0u;
    if (!aligned_add_checked(res_b, cw_b) ||
        !aligned_add_checked(res_b, e0_elem) ||
        !aligned_add_checked(res_b, e0_elem) ||
        !aligned_add_checked(res_b, cauchy_tmp) ||
        !aligned_add_checked(res_b, k_u32)) {
        return 0u;
    }
    size_t c2_eval_b = 0u;
    if (!aligned_add_checked(c2_eval_b, k_u32) ||
        !aligned_add_checked(c2_eval_b, e0_elem) ||
        !aligned_add_checked(c2_eval_b, std::max(t_elem, mp_b + e0_elem))) {
        return 0u;
    }
    build_peak = std::max({build_peak, sw_b, res_b, c2_eval_b});

    // Midpoint2Way / RaggedDyadic transient scalar scratch (trees live in ws, NOT init_scratch!).
    if (K >= 32u && e0 > cfg.sparse_direct_max_count &&
        static_cast<uint64_t>(e0) * 100ull >=
            static_cast<uint64_t>(K) * static_cast<uint64_t>(kMidpointMinLossPct)) {
        if (T >= 16u && K > (T >> 1u) && K <= T - (T >> 3u)) {
            uint32_t d[4]{};
            uint32_t off[4]{};
            uint32_t m = 0u;
            compute_ragged_partition<uint32_t>(K, T >> 2u, d, off, m);
            const uint32_t Q = T >> 2u;
            size_t q_elem = 0u;
            if (!mul_checked(static_cast<size_t>(Q), elem_sz, q_elem)) {
                return 0u;
            }
            size_t max_sub = 0u;
            for (uint32_t i = 0u; i < m; ++i) {
                const size_t mp_i = poly::multipoint_eval_workspace_bytes(
                    size_tier, d[i], static_cast<size_t>(K - d[i]) + 1u);
                const size_t sub_i = poly::subproduct_tree_workspace_bytes(size_tier, d[i]);
                if (is_saturated_size(mp_i) || is_saturated_size(sub_i)) {
                    return 0u;
                }
                size_t extra_i = 0u;
                if (!mul_checked(static_cast<size_t>(next_pow2(d[i])), elem_sz * size_t{6u},
                                 extra_i) ||
                    !aligned_add_checked(extra_i, size_t{4096u})) {
                    return 0u;
                }
                size_t cand = 0u;
                if (!aligned_add_checked(cand, std::max(mp_i, sub_i)) ||
                    !aligned_add_checked(cand, extra_i)) {
                    return 0u;
                }
                max_sub = std::max(max_sub, cand);
            }
            size_t fast_fd = 0u;
            if (!mul_checked(t_elem, size_t{24u}, fast_fd) ||
                !aligned_add_checked(fast_fd, k_elem) ||
                !aligned_add_checked(fast_fd, k_elem) ||
                !aligned_add_checked(fast_fd, size_t{16384u})) {
                return 0u;
            }
            size_t one_slot = 0u, slots_b = 0u;
            if (!aligned_add_checked(one_slot, t_elem) ||
                !aligned_add_checked(one_slot, q_elem) ||
                !aligned_add_checked(one_slot, q_elem) ||
                !aligned_add_checked(one_slot, q_elem) ||
                !aligned_add_checked(one_slot, max_sub) ||
                !mul_checked(one_slot, (threads >= 2u) ? size_t{2u} : size_t{1u}, slots_b)) {
                return 0u;
            }
            size_t rag_s = 0u;
            if (!aligned_add_checked(rag_s, k_u32) ||
                !aligned_add_checked(rag_s, t_elem) ||
                !aligned_add_checked(rag_s, t_elem) ||
                !aligned_add_checked(rag_s, t_elem) ||
                !aligned_add_checked(rag_s, t_elem) ||
                !aligned_add_checked(rag_s, std::max(fast_fd, slots_b))) {
                return 0u;
            }
            build_peak = std::max(build_peak, rag_s);
        } else {
            const uint32_t deg_l = K >> 1u;
            const uint32_t deg_r = K - deg_l;
            const size_t sub_l = poly::subproduct_tree_workspace_bytes(size_tier, deg_l);
            const size_t sub_r = poly::subproduct_tree_workspace_bytes(size_tier, deg_r);
            const size_t mp_cl = poly::multipoint_eval_workspace_bytes(
                size_tier, deg_l, static_cast<size_t>(deg_r) + 1u);
            const size_t mp_cr = poly::multipoint_eval_workspace_bytes(
                size_tier, deg_r, static_cast<size_t>(deg_l) + 1u);
            const size_t mp_dl = poly::multipoint_eval_workspace_bytes(size_tier, deg_l, deg_l);
            const size_t mp_dr = poly::multipoint_eval_workspace_bytes(size_tier, deg_r, deg_r);
            if (is_saturated_size(sub_l) || is_saturated_size(sub_r) ||
                is_saturated_size(mp_cl) || is_saturated_size(mp_cr) ||
                is_saturated_size(mp_dl) || is_saturated_size(mp_dr)) {
                return 0u;
            }
            size_t tmp_l = std::max({sub_l, mp_cl, mp_dl + k_elem});
            size_t tmp_r = std::max({sub_r, mp_cr, mp_dr + k_elem});
            if (size_tier == Tier::Tier32) {
                size_t min8_l = 0u, min8_r = 0u;
                if (!mul_checked(static_cast<size_t>(next_pow2(deg_l)),
                                 size_t{10u} * elem_sz, min8_l) ||
                    !mul_checked(static_cast<size_t>(next_pow2(deg_r)),
                                 size_t{10u} * elem_sz, min8_r) ||
                    !aligned_add_checked(min8_l, size_t{8192u}) ||
                    !aligned_add_checked(min8_r, size_t{8192u})) {
                    return 0u;
                }
                tmp_l = std::max(tmp_l, min8_l);
                tmp_r = std::max(tmp_r, min8_r);
            }
            size_t par_tmp = 0u;
            if (threads >= 2u) {
                if (!aligned_add_checked(par_tmp, t_elem) ||
                    !aligned_add_checked(par_tmp, tmp_l) ||
                    !aligned_add_checked(par_tmp, tmp_r)) {
                    return 0u;
                }
            } else {
                if (!aligned_add_checked(par_tmp, std::max(tmp_l, tmp_r))) {
                    return 0u;
                }
            }
            size_t mid_s = 0u;
            if (!aligned_add_checked(mid_s, k_u32) ||
                !aligned_add_checked(mid_s, k_elem) ||
                !aligned_add_checked(mid_s, k_elem) ||
                !aligned_add_checked(mid_s, k_elem) ||
                !aligned_add_checked(mid_s, t_elem) ||
                !aligned_add_checked(mid_s, par_tmp)) {
                return 0u;
            }
            build_peak = std::max(build_peak, mid_s);
        }
    }

    size_t total = std::max(scan_bytes, build_peak);
    if (!aligned_add_checked(total, size_t{8192u})) {
        return 0u;
    }
    return total;
}

size_t FountainDecodePlan::required_stripe_scratch_bytes(uint32_t K,
                                                         size_t S,
                                                         const FountainConfig& cfg,
                                                         uint32_t max_threads) noexcept {
    if (K == 0u || K > kMaxK || S == 0u || !is_valid_config(cfg)) {
        return 0u;
    }
    const uint32_t T = next_pow2(K);
    if (T == 0u || fountain_plane_row_stride(S) == 0u ||
        FountainEncoder::max_repair_wire_bytes(S) == 0u) {
        return 0u;
    }
    uint32_t threads = std::clamp<uint32_t>(max_threads == 0u ? 1u : max_threads,
                                            1u, kMaxThreadsBudget);
    if (cfg.max_parallel_threads > 0u && cfg.max_parallel_threads < threads) {
        threads = cfg.max_parallel_threads;
    }

    size_t k_ptrs = 0u, k_sizes = 0u, k_iv = 0u, k_u32 = 0u, k_ks = 0u;
    if (!mul_checked(static_cast<size_t>(K), sizeof(const uint8_t*), k_ptrs) ||
        !mul_checked(static_cast<size_t>(K), sizeof(size_t), k_sizes) ||
        !mul_checked(static_cast<size_t>(K), sizeof(DstInterval), k_iv) ||
        !mul_checked(static_cast<size_t>(K), sizeof(uint32_t), k_u32) ||
        !mul_checked(static_cast<size_t>(K), S, k_ks)) {
        return 0u;
    }

    size_t payload_peak = 0u;
    if (!compute_plan_tier_payload_bytes(Tier::Tier32, K, T, K, K, true, true, true, true, K, S,
                                         cfg, threads, payload_peak)) {
        return 0u;
    }
    if (T <= 32768u) {
        size_t p16 = 0u;
        if (!compute_plan_tier_payload_bytes(Tier::Tier16, K, T, K, K, true, true, true, true, K, S,
                                             cfg, threads, p16)) {
            return 0u;
        }
        payload_peak = std::max(payload_peak, p16);
    }
    if (T <= 128u) {
        size_t p8 = 0u;
        if (!compute_plan_tier_payload_bytes(Tier::Tier8, K, T, K, K, true, true, true, true, K, S,
                                             cfg, threads, p8)) {
            return 0u;
        }
        payload_peak = std::max(payload_peak, p8);
    }

    size_t overlap_bytes = 0u;
    if (!aligned_add_checked(overlap_bytes, k_ks) ||
        !aligned_add_checked(overlap_bytes, k_iv) ||
        !aligned_add_checked(overlap_bytes, k_u32) ||
        !aligned_add_checked(overlap_bytes, size_t{2048u})) {
        return 0u;
    }

    size_t total = 0u;
    if (!aligned_add_checked(total, k_ptrs) ||   // src_wire_ptrs[K]
        !aligned_add_checked(total, k_ptrs) ||   // rep_wire_ptrs[K]
        !aligned_add_checked(total, k_sizes) ||  // rep_wire_lens[K]
        !aligned_add_checked(total, k_iv) ||     // preflight DstInterval[K]
        !aligned_add_checked(total, std::max(payload_peak, overlap_bytes)) ||
        !aligned_add_checked(total, size_t{16u * 1024u})) {
        return 0u;
    }
    return total;
}

size_t FountainDecodePlan::stripe_scratch_bytes(size_t S, uint32_t max_threads) const noexcept {
    if (state_ == nullptr || S == 0u) {
        return 0u;
    }
    if (fountain_plane_row_stride(S) == 0u || FountainEncoder::max_repair_wire_bytes(S) == 0u) {
        return 0u;
    }
    const uint32_t K = state_->k;
    const uint32_t T = state_->domain_t;
    const uint32_t num_sys = state_->num_sys;
    const uint32_t e0 = state_->e0;
    const uint32_t k_s = state_->k_s;
    const FountainConfig& cfg = state_->cfg;

    uint32_t threads = std::clamp<uint32_t>(max_threads == 0u ? 1u : max_threads,
                                            1u, kMaxThreadsBudget);
    if (cfg.max_parallel_threads > 0u && cfg.max_parallel_threads < threads) {
        threads = cfg.max_parallel_threads;
    }

    size_t k_ptrs = 0u, e0_ptrs = 0u, e0_sizes = 0u, k_iv = 0u, nsys_u32 = 0u, nsys_s = 0u;
    if (!mul_checked(static_cast<size_t>(K), sizeof(const uint8_t*), k_ptrs) ||
        !mul_checked(static_cast<size_t>(e0), sizeof(const uint8_t*), e0_ptrs) ||
        !mul_checked(static_cast<size_t>(e0), sizeof(size_t), e0_sizes) ||
        !mul_checked(static_cast<size_t>(K), sizeof(DstInterval), k_iv) ||
        !mul_checked(static_cast<size_t>(num_sys), sizeof(uint32_t), nsys_u32) ||
        !mul_checked(static_cast<size_t>(num_sys), S, nsys_s)) {
        return 0u;
    }

    bool need_b = false;
    bool need_c2 = false;
    bool need_c1_cauchy = false;
    bool need_dir_or_res = false;
    uint32_t c2_deg = 0u;
    switch (state_->scalar_kind) {
        case PlanScalarKind::ZeroLoss:
            break;
        case PlanScalarKind::DirectE1:
            need_dir_or_res = ((S & size_t{3u}) != 0u);
            break;
        case PlanScalarKind::DirectGeneral:
            need_dir_or_res = true;
            break;
        case PlanScalarKind::Residual:
            need_b = true;
            need_dir_or_res = true;
            break;
        case PlanScalarKind::CompleteBlock:
            need_b = true;
            break;
        case PlanScalarKind::RaggedDyadic:
            need_c2 = true;
            c2_deg = T >> 2u;
            break;
        case PlanScalarKind::Midpoint2Way:
            need_c2 = true;
            c2_deg = K - (K >> 1u);
            break;
        case PlanScalarKind::SwapRatioBC: {
            const bool has_poly = (num_sys > 0u) || (state_->num_dense_blocks > 0u);
            const bool use_c1 =
                (k_s > 0u) && (std::min<uint32_t>(k_s, e0) <= cfg.sparse_direct_max_count);
            const bool use_c2 = (k_s > 0u) && !use_c1;
            need_b = has_poly;
            need_c2 = use_c2;
            need_c1_cauchy = use_c1;
            c2_deg = k_s;
            break;
        }
    }

    size_t payload_bytes = 0u;
    if (!compute_plan_tier_payload_bytes(state_->active_tier, K, T, e0, k_s, need_b, need_c2,
                                         need_c1_cauchy, need_dir_or_res, c2_deg, S, cfg, threads,
                                         payload_bytes)) {
        return 0u;
    }

    size_t overlap_bytes = 0u;
    if (num_sys > 0u) {
        if (!aligned_add_checked(overlap_bytes, nsys_s) ||
            !aligned_add_checked(overlap_bytes, k_iv) ||
            !aligned_add_checked(overlap_bytes, nsys_u32) ||
            !aligned_add_checked(overlap_bytes, size_t{2048u})) {
            return 0u;
        }
    }

    size_t total = 0u;
    if (!aligned_add_checked(total, k_ptrs) ||
        !aligned_add_checked(total, e0_ptrs) ||
        !aligned_add_checked(total, e0_sizes) ||
        !aligned_add_checked(total, k_iv) ||
        !aligned_add_checked(total, std::max(payload_bytes, overlap_bytes)) ||
        !aligned_add_checked(total, size_t{8192u})) {
        return 0u;
    }

    const size_t conservative = required_stripe_scratch_bytes(K, S, cfg, max_threads);
    if (conservative == 0u) {
        return 0u;
    }
    return std::min(total, conservative);
}

Status FountainDecodePlan::init(uint32_t K,
                                const uint32_t* packet_ids,
                                uint32_t packet_count,
                                const FountainConfig& cfg,
                                Workspace& ws,
                                Workspace& init_scratch,
                                ParallelForFn parallel_for) noexcept {
    Workspace::Scope init_scope(init_scratch);
    const Workspace::Mark ws_mark = ws.mark();
    auto fail_rewind = [&](Status err) noexcept -> Status {
        ws.rewind(ws_mark);
        return err;
    };

    // 1. InvalidArgument preflight (bad K/cfg, null packet_ids, or aliased ws/init_scratch/packet_ids).
    if (K == 0u || K > kMaxK || !is_valid_config(cfg) || packet_ids == nullptr) {
        return Status::InvalidArgument;
    }
    if (&ws == &init_scratch) {
        return Status::InvalidArgument;
    }
    const uint8_t* const ws_free = (ws.data() != nullptr) ? (ws.data() + ws.used()) : nullptr;
    const size_t ws_rem = ws.remaining();
    const uint8_t* const is_free =
        (init_scratch.data() != nullptr) ? (init_scratch.data() + init_scratch.used()) : nullptr;
    const size_t is_rem = init_scratch.remaining();
    if (byte_ranges_overlap(ws_free, ws_rem, is_free, is_rem) ||
        byte_ranges_overlap(ws_free, ws_rem, this, sizeof(FountainDecodePlan)) ||
        byte_ranges_overlap(ws_free, ws_rem, &ws, sizeof(Workspace)) ||
        byte_ranges_overlap(ws_free, ws_rem, &init_scratch, sizeof(Workspace)) ||
        byte_ranges_overlap(is_free, is_rem, this, sizeof(FountainDecodePlan)) ||
        byte_ranges_overlap(is_free, is_rem, &ws, sizeof(Workspace)) ||
        byte_ranges_overlap(is_free, is_rem, &init_scratch, sizeof(Workspace))) {
        return Status::InvalidArgument;
    }
    if (state_ != nullptr) {
        if (byte_ranges_overlap(ws_free, ws_rem, state_->plan_ws_begin, state_->plan_ws_bytes) ||
            byte_ranges_overlap(is_free, is_rem, state_->plan_ws_begin, state_->plan_ws_bytes)) {
            return Status::InvalidArgument;
        }
    }
    if (packet_count > 0u) {
        size_t ids_bytes = 0u;
        if (!mul_checked(static_cast<size_t>(packet_count), sizeof(uint32_t), ids_bytes)) {
            return Status::InvalidArgument;
        }
        if (byte_ranges_overlap(packet_ids, ids_bytes, ws_free, ws_rem) ||
            byte_ranges_overlap(packet_ids, ids_bytes, is_free, is_rem)) {
            return Status::InvalidArgument;
        }
    }

    const uint32_t T = next_pow2(K);
    if (T == 0u) {
        return Status::InvalidArgument;
    }
    const uint32_t log_t = (K <= 1u) ? 0u : ceil_log2(K);

    // 2 & 3. Exact sequential left-to-right scan BEFORE WorkspaceTooSmall!
    //        Try O(N) workspace-backed scan in `init_scratch` + `ws` first; if either workspace is
    //        too small for the scan tables, run our zero-heap exact scanner so CapacityExceeded,
    //        DuplicatePacket, and NeedMorePackets ALWAYS take precedence over WorkspaceTooSmall!
    auto* const st = ws.alloc_zeroed<detail::FountainDecodePlanState>(1u);
    uint8_t* const src_present = st ? ws.alloc_zeroed<uint8_t>(K) : nullptr;
    uint32_t* const src_input_idx = st ? ws.alloc<uint32_t>(K) : nullptr;
    uint8_t* const input_flags =
        (st && packet_count > 0u) ? ws.alloc<uint8_t>(packet_count) : nullptr;
    if (!st || !src_present || !src_input_idx || (packet_count > 0u && !input_flags)) {
        PlanScanSummary fallback_scan{};
        const Status scan_st =
            plan_scan_packet_ids_noheap(K, packet_ids, packet_count, fallback_scan);
        return fail_rewind(is_ok(scan_st) ? Status::WorkspaceTooSmall : scan_st);
    }

    uint32_t num_sys = 0u;
    uint32_t e0 = 0u;
    uint32_t total_blocks = 0u;
    uint32_t num_dense_blocks = 0u;
    uint32_t k_s = 0u;
    uint32_t max_coord = 0u;
    Tier work_tier = FountainEncoder::base_tier_for_k(K);
    FountainDecodeRegime regime = FountainDecodeRegime::ZeroLoss;
    PlanScalarKind scalar_kind = PlanScalarKind::ZeroLoss;

    // Inner scan scope: all scan/hash/heap/partitioning scratch in `init_scratch` is reclaimed
    // BEFORE allocating transient scalar build scratch!
    {
        Workspace::Scope scan_scope(init_scratch);
        const uint32_t hash_cap = repair_hash_capacity(K);
        uint32_t* const rep_packet_id = init_scratch.alloc<uint32_t>(K);
        uint32_t* const rep_coord = init_scratch.alloc<uint32_t>(K);
        uint32_t* const rep_input_idx = init_scratch.alloc<uint32_t>(K);
        uint32_t* const rep_heap = init_scratch.alloc<uint32_t>(K);
        uint32_t* const rep_hash_keys = init_scratch.alloc<uint32_t>(hash_cap);
        uint8_t* const rep_hash_used = init_scratch.alloc_zeroed<uint8_t>(hash_cap);
        if (!rep_packet_id || !rep_coord || !rep_input_idx || !rep_heap ||
            !rep_hash_keys || !rep_hash_used) {
            PlanScanSummary fallback_scan{};
            const Status scan_st =
                plan_scan_packet_ids_noheap(K, packet_ids, packet_count, fallback_scan);
            return fail_rewind(is_ok(scan_st) ? Status::WorkspaceTooSmall : scan_st);
        }

        const uint32_t hash_mask = hash_cap - 1u;
        uint32_t num_rep = 0u;
        uint32_t max_rep_coord = 0u;
        bool heap_built = false;

        for (uint32_t i = 0u; i < packet_count; ++i) {
            const uint32_t pid = packet_ids[i];
            if (pid < K) {
                if (src_present[pid] != 0u) {
                    return fail_rewind(Status::DuplicatePacket);
                }
                src_present[pid] = 1u;
                src_input_idx[pid] = i;
                input_flags[i] = uint8_t{1u};  // bit0=is_src_or_t1, bit1=0 (source)
                ++num_sys;
                continue;
            }
            const uint64_t coord64 = static_cast<uint64_t>(T) + static_cast<uint64_t>(pid - K);
            if (coord64 >= FountainEncoder::kMaxCoordCount) {
                return fail_rewind(Status::CapacityExceeded);
            }
            const uint32_t coord = static_cast<uint32_t>(coord64);
            const Tier pkt_tier = FountainEncoder::packet_tier(K, pid);
            input_flags[i] = static_cast<uint8_t>((pkt_tier == Tier::Tier8 ? 1u : 0u) | 2u);

            uint32_t pos = hash_u32(pid) & hash_mask;
            for (;;) {
                if (rep_hash_used[pos] == 0u) {
                    break;
                }
                if (rep_hash_keys[pos] == pid) {
                    return fail_rewind(Status::DuplicatePacket);
                }
                pos = (pos + 1u) & hash_mask;
            }
            const bool already_enough = (num_sys + num_rep >= K);
            if (already_enough && coord >= max_rep_coord) {
                continue;
            }
            if (num_rep < K) {
                const uint32_t slot = num_rep++;
                rep_packet_id[slot] = pid;
                rep_coord[slot] = coord;
                rep_input_idx[slot] = i;
                rep_hash_keys[pos] = pid;
                rep_hash_used[pos] = 1u;
                if (slot == 0u || coord > max_rep_coord) {
                    max_rep_coord = coord;
                }
            } else {
                if (!heap_built) {
                    rep_heap_build(rep_heap, rep_coord, K);
                    heap_built = true;
                }
                const uint32_t evict_slot = rep_heap[0];
                const uint32_t evict_pid = rep_packet_id[evict_slot];
                rep_hash_erase(rep_hash_keys, rep_hash_used, hash_mask, evict_pid);
                rep_hash_insert(rep_hash_keys, rep_hash_used, hash_mask, pid);
                rep_packet_id[evict_slot] = pid;
                rep_coord[evict_slot] = coord;
                rep_input_idx[evict_slot] = i;
                rep_heap_sift_down(rep_heap, rep_coord, K, 0u);
                max_rep_coord = rep_coord[rep_heap[0]];
            }
        }

        if (num_sys + num_rep < K) {
            return fail_rewind(Status::NeedMorePackets);
        }

        e0 = K - num_sys;
        st->src_present = src_present;
        st->src_input_idx = src_input_idx;
        st->input_flags = input_flags;
        st->S0 = (num_sys > 0u) ? ws.alloc<uint32_t>(num_sys) : nullptr;
        st->L0 = (e0 > 0u) ? ws.alloc<uint32_t>(e0) : nullptr;
        st->sel_coords = (e0 > 0u) ? ws.alloc<uint32_t>(e0) : nullptr;
        st->sel_slots = (e0 > 0u) ? ws.alloc<uint32_t>(e0) : nullptr;
        st->sel_rep_input_idx = (e0 > 0u) ? ws.alloc<uint32_t>(e0) : nullptr;
        if ((num_sys > 0u && !st->S0) ||
            (e0 > 0u && (!st->L0 || !st->sel_coords || !st->sel_slots || !st->sel_rep_input_idx))) {
            return fail_rewind(Status::WorkspaceTooSmall);
        }

        uint32_t s_idx = 0u;
        uint32_t l_idx = 0u;
        for (uint32_t m = 0u; m < K; ++m) {
            if (src_present[m] != 0u) {
                st->S0[s_idx++] = m;
            } else {
                st->L0[l_idx++] = m;
            }
        }

        if (e0 == 0u) {
            max_coord = K - 1u;
            work_tier = FountainEncoder::base_tier_for_k(K);
            regime = FountainDecodeRegime::ZeroLoss;
            scalar_kind = PlanScalarKind::ZeroLoss;
        } else {
            RepairPair* const pairs = init_scratch.alloc<RepairPair>(num_rep);
            if (!pairs) {
                return fail_rewind(Status::WorkspaceTooSmall);
            }
            for (uint32_t r = 0u; r < num_rep; ++r) {
                pairs[r] = RepairPair{rep_coord[r], r};
            }
            sort_repair_pairs(pairs, num_rep);
            for (uint32_t b = 0u; b < e0; ++b) {
                st->sel_coords[b] = pairs[b].coord;
                st->sel_slots[b] = b;
                st->sel_rep_input_idx[b] = rep_input_idx[pairs[b].slot];
            }
            max_coord = std::max<uint32_t>(T - 1u, st->sel_coords[e0 - 1u]);
            work_tier = tier_for_coord(max_coord);

            st->all_blocks = ws.alloc<BlockRange>(e0);
            st->dense_blocks = ws.alloc<BlockRange>(e0);
            st->sparse_indices = ws.alloc<uint32_t>(e0);
            if (!st->all_blocks || !st->dense_blocks || !st->sparse_indices) {
                return fail_rewind(Status::WorkspaceTooSmall);
            }

            uint32_t idx = 0u;
            while (idx < e0) {
                const uint32_t blk = st->sel_coords[idx] >> log_t;
                uint32_t end = idx + 1u;
                while (end < e0 && (st->sel_coords[end] >> log_t) == blk) {
                    ++end;
                }
                st->all_blocks[total_blocks++] = BlockRange{blk, idx, end - idx};
                idx = end;
            }

            const IsaLevel isa = get_kernels().isa;
            partition_repair_blocks_impl(K, T, log_t, num_sys, e0, st->S0, st->L0, st->sel_coords,
                                         st->all_blocks, total_blocks, work_tier, isa, cfg,
                                         init_scratch, st->dense_blocks, num_dense_blocks,
                                         st->sparse_indices, k_s);

            const uint32_t eff_tau_direct =
                (cfg.direct_cauchy_max_erasures == FountainConfig::kAutoThreshold)
                    ? thresholds::mode1_tau_direct(K, size_t{1408u}, isa)
                    : cfg.direct_cauchy_max_erasures;
            const uint32_t eff_tau_residual =
                (cfg.residual_fastpath_max_erasures == FountainConfig::kAutoThreshold)
                    ? thresholds::mode1_tau_residual(K, isa)
                    : cfg.residual_fastpath_max_erasures;

            const bool is_complete_single_block =
                (e0 == K && K == T && total_blocks == 1u && num_dense_blocks == 1u);
            if (e0 <= eff_tau_direct) {
                regime = FountainDecodeRegime::RegimeA_Direct;
                scalar_kind = (e0 == 1u) ? PlanScalarKind::DirectE1 : PlanScalarKind::DirectGeneral;
            } else if (is_complete_single_block &&
                       cfg.residual_fastpath_max_erasures == FountainConfig::kAutoThreshold) {
                regime = FountainDecodeRegime::RegimeB_Dense;
                scalar_kind = PlanScalarKind::CompleteBlock;
            } else if (eff_tau_residual > eff_tau_direct &&
                       e0 <= eff_tau_residual &&
                       total_blocks <= 2u) {
                regime = FountainDecodeRegime::RegimeA_Residual;
                scalar_kind = PlanScalarKind::Residual;
            } else if (is_complete_single_block) {
                regime = FountainDecodeRegime::RegimeB_Dense;
                scalar_kind = PlanScalarKind::CompleteBlock;
            } else if (num_dense_blocks == 0u) {
                regime = FountainDecodeRegime::RegimeC_Sparse;
                const bool use_midpoint =
                    (k_s == e0 && k_s > cfg.sparse_direct_max_count && K >= 32u &&
                     static_cast<uint64_t>(e0) * 100ull >=
                         static_cast<uint64_t>(K) * static_cast<uint64_t>(kMidpointMinLossPct));
                if (use_midpoint) {
                    scalar_kind = (T >= 16u && K > (T >> 1u) && K <= T - (T >> 3u))
                                      ? PlanScalarKind::RaggedDyadic
                                      : PlanScalarKind::Midpoint2Way;
                } else {
                    scalar_kind = PlanScalarKind::SwapRatioBC;
                }
            } else if (k_s == 0u) {
                regime = FountainDecodeRegime::RegimeB_Dense;
                scalar_kind = PlanScalarKind::SwapRatioBC;
            } else {
                regime = FountainDecodeRegime::RegimeBC_Hybrid;
                scalar_kind = PlanScalarKind::SwapRatioBC;
            }
        }
    }

    st->k = K;
    st->domain_t = T;
    st->log_t = log_t;
    st->input_packet_count = packet_count;
    st->num_sys = num_sys;
    st->e0 = e0;
    st->total_blocks = total_blocks;
    st->num_dense_blocks = num_dense_blocks;
    st->k_s = k_s;
    st->max_coord = max_coord;
    st->active_tier = work_tier;
    st->regime = regime;
    st->scalar_kind = scalar_kind;
    st->cfg = cfg;

    if (work_tier == Tier::Tier16 || work_tier == Tier::Tier32) {
        (void)gf16_log_exp_tables();
    }

    Status sc_st = Status::Ok;
    switch (work_tier) {
        case Tier::Tier8:
            sc_st = build_plan_scalars_tier<FieldTraits<Tier::Tier8>>(
                st, ws, init_scratch, parallel_for);
            break;
        case Tier::Tier16:
            sc_st = build_plan_scalars_tier<FieldTraits<Tier::Tier16>>(
                st, ws, init_scratch, parallel_for);
            break;
        case Tier::Tier32:
            sc_st = build_plan_scalars_tier<FieldTraits<Tier::Tier32>>(
                st, ws, init_scratch, parallel_for);
            break;
    }
    if (!is_ok(sc_st)) {
        return fail_rewind(sc_st);
    }

    st->plan_ws_begin = (ws.data() != nullptr) ? (ws.data() + ws_mark.offset) : nullptr;
    st->plan_ws_bytes = (ws.used() >= ws_mark.offset) ? (ws.used() - ws_mark.offset) : 0u;

    // Commit atomically ONLY after all allocations & precomputations succeed.
    state_ = st;
    return Status::Ok;
}

Status FountainDecodePlan::decode_stripe(uint32_t K,
                                         size_t packet_bytes,
                                         const uint8_t* const* packet_ptrs,
                                         uint8_t* const* out_src_ptrs,
                                         Workspace& stripe_scratch,
                                         ParallelForFn parallel_for,
                                         const size_t* packet_lens,
                                         FountainDecodeStats* out_stats) const noexcept {
    Workspace::Scope scratch_scope(stripe_scratch);

    // 1. State / argument / size validation (outputs & *out_stats untouched on error!).
    if (state_ == nullptr || K != state_->k || packet_ptrs == nullptr || out_src_ptrs == nullptr) {
        return Status::InvalidArgument;
    }
    const size_t S = packet_bytes;
    if (S == 0u) {
        return Status::InvalidSize;
    }
    const size_t wire_aligned = align_up(S, size_t{4u});
    const size_t plane_bytes = quarter_plane_bytes(S);
    const size_t simd_bytes = align_up(plane_bytes, kSimdAlignment);
    const size_t row_stride = fountain_plane_row_stride(S);
    if (wire_aligned == 0u || plane_bytes == 0u || simd_bytes == 0u || row_stride == 0u ||
        FountainEncoder::max_repair_wire_bytes(S) == 0u) {
        return Status::InvalidSize;
    }

    const uint32_t N = state_->input_packet_count;
    const uint8_t* const plan_beg = state_->plan_ws_begin;
    const size_t plan_len = state_->plan_ws_bytes;
    const uint8_t* const scr_free =
        (stripe_scratch.data() != nullptr) ? (stripe_scratch.data() + stripe_scratch.used())
                                           : nullptr;
    const size_t scr_rem = stripe_scratch.remaining();

    size_t ptr_arr_bytes = 0u, len_arr_bytes = 0u, out_arr_bytes = 0u;
    if (!mul_checked(static_cast<size_t>(N), sizeof(const uint8_t*), ptr_arr_bytes) ||
        !mul_checked(static_cast<size_t>(N), sizeof(size_t), len_arr_bytes) ||
        !mul_checked(static_cast<size_t>(K), sizeof(uint8_t*), out_arr_bytes)) {
        return Status::InvalidArgument;
    }
    if (packet_lens == nullptr) {
        len_arr_bytes = 0u;
    }

    // Disjointness of writable `stripe_scratch` & `out_stats` against persistent plan `ws`,
    // `this`, `&stripe_scratch`, each other, and caller control arrays.
    if (byte_ranges_overlap(scr_free, scr_rem, plan_beg, plan_len) ||
        byte_ranges_overlap(scr_free, scr_rem, this, sizeof(FountainDecodePlan)) ||
        byte_ranges_overlap(scr_free, scr_rem, &stripe_scratch, sizeof(Workspace)) ||
        byte_ranges_overlap(scr_free, scr_rem, packet_ptrs, ptr_arr_bytes) ||
        byte_ranges_overlap(scr_free, scr_rem, packet_lens, len_arr_bytes) ||
        byte_ranges_overlap(scr_free, scr_rem, out_src_ptrs, out_arr_bytes)) {
        return Status::InvalidArgument;
    }
    if (out_stats != nullptr) {
        if (byte_ranges_overlap(out_stats, sizeof(FountainDecodeStats), plan_beg, plan_len) ||
            byte_ranges_overlap(out_stats, sizeof(FountainDecodeStats), this,
                                sizeof(FountainDecodePlan)) ||
            byte_ranges_overlap(out_stats, sizeof(FountainDecodeStats), &stripe_scratch,
                                sizeof(Workspace)) ||
            byte_ranges_overlap(out_stats, sizeof(FountainDecodeStats), scr_free, scr_rem) ||
            byte_ranges_overlap(out_stats, sizeof(FountainDecodeStats), packet_ptrs,
                                ptr_arr_bytes) ||
            byte_ranges_overlap(out_stats, sizeof(FountainDecodeStats), packet_lens,
                                len_arr_bytes) ||
            byte_ranges_overlap(out_stats, sizeof(FountainDecodeStats), out_src_ptrs,
                                out_arr_bytes)) {
            return Status::InvalidArgument;
        }
    }

    // 2. Validate ALL input buffers packet_ptrs[0..N-1], wire lengths packet_lens[0..N-1],
    //    and disjointness against writable `stripe_scratch` & `out_stats`.
    std::uintptr_t in_lo = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t in_hi = 0u;
    std::uintptr_t rep_lo = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t rep_hi = 0u;

    for (uint32_t i = 0u; i < N; ++i) {
        const uint8_t* const p = packet_ptrs[i];
        if (p == nullptr) {
            return Status::InvalidArgument;
        }
        const uint8_t fl = state_->input_flags[i];
        const bool is_src_or_t1 = (fl & uint8_t{1u}) != 0u;
        const bool is_repair = (fl & uint8_t{2u}) != 0u;
        size_t in_len = is_src_or_t1 ? S : wire_aligned;
        if (packet_lens != nullptr) {
            const size_t len = packet_lens[i];
            if (is_src_or_t1) {
                if (len != S && len != wire_aligned) {
                    return Status::InvalidSize;
                }
            } else {
                if (len != wire_aligned) {
                    return Status::InvalidSize;
                }
            }
            in_len = len;
        }
        if (byte_ranges_overlap(p, in_len, scr_free, scr_rem) ||
            (out_stats != nullptr &&
             byte_ranges_overlap(p, in_len, out_stats, sizeof(FountainDecodeStats)))) {
            return Status::InvalidArgument;
        }
        const std::uintptr_t ia = reinterpret_cast<std::uintptr_t>(p);
        const std::uintptr_t ie =
            (ia <= std::numeric_limits<std::uintptr_t>::max() - in_len)
                ? (ia + in_len)
                : std::numeric_limits<std::uintptr_t>::max();
        if (ia < in_lo) in_lo = ia;
        if (ie > in_hi) in_hi = ie;
        if (is_repair) {
            if (ia < rep_lo) rep_lo = ia;
            if (ie > rep_hi) rep_hi = ie;
        }
    }

    // 3. Validate ALL output buffers out_src_ptrs[0..K-1]:
    //    - Lost sources MUST be non-null; surviving sources MAY be null.
    //    - All non-null outputs disjoint from plan_ws, stripe_scratch, out_stats, control arrays,
    //      pairwise disjoint from each other, and disjoint from ALL repair inputs.
    //    - Lost-source outputs disjoint from ALL inputs (both source and repair).
    std::uintptr_t out_lo = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t out_hi = 0u;
    std::uintptr_t lost_lo = std::numeric_limits<std::uintptr_t>::max();
    std::uintptr_t lost_hi = 0u;
    std::uintptr_t prev_de = 0u;
    bool out_strict_mono = true;
    uint32_t non_null_out = 0u;

    for (uint32_t m = 0u; m < K; ++m) {
        uint8_t* const dst = out_src_ptrs[m];
        const bool is_lost = (state_->src_present[m] == 0u);
        if (dst == nullptr) {
            if (is_lost) {
                return Status::InvalidArgument;
            }
            continue;
        }
        if (byte_ranges_overlap(dst, S, plan_beg, plan_len) ||
            byte_ranges_overlap(dst, S, this, sizeof(FountainDecodePlan)) ||
            byte_ranges_overlap(dst, S, &stripe_scratch, sizeof(Workspace)) ||
            byte_ranges_overlap(dst, S, scr_free, scr_rem) ||
            byte_ranges_overlap(dst, S, packet_ptrs, ptr_arr_bytes) ||
            byte_ranges_overlap(dst, S, packet_lens, len_arr_bytes) ||
            byte_ranges_overlap(dst, S, out_src_ptrs, out_arr_bytes) ||
            (out_stats != nullptr &&
             byte_ranges_overlap(dst, S, out_stats, sizeof(FountainDecodeStats)))) {
            return Status::InvalidArgument;
        }
        const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst);
        const std::uintptr_t de =
            (da <= std::numeric_limits<std::uintptr_t>::max() - S)
                ? (da + S)
                : std::numeric_limits<std::uintptr_t>::max();
        if (non_null_out > 0u && da < prev_de) {
            out_strict_mono = false;
        }
        prev_de = de;
        ++non_null_out;
        if (da < out_lo) out_lo = da;
        if (de > out_hi) out_hi = de;
        if (is_lost) {
            if (da < lost_lo) lost_lo = da;
            if (de > lost_hi) lost_hi = de;
        }
    }

    const bool need_exact_alias_check =
        (non_null_out > 0u) &&
        (!out_strict_mono ||
         (rep_lo < rep_hi && out_lo < rep_hi && rep_lo < out_hi) ||
         (lost_lo < lost_hi && in_lo < lost_hi && lost_lo < in_hi));
    if (need_exact_alias_check) {
        Workspace::Scope alias_sc(stripe_scratch);
        DstInterval stack_iv[64];
        DstInterval* const iv = (non_null_out <= 64u)
                                    ? stack_iv
                                    : stripe_scratch.alloc<DstInterval>(non_null_out);
        if (iv == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        uint32_t pos = 0u;
        for (uint32_t m = 0u; m < K; ++m) {
            uint8_t* const dst = out_src_ptrs[m];
            if (dst == nullptr) {
                continue;
            }
            const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst);
            const std::uintptr_t de =
                (da <= std::numeric_limits<std::uintptr_t>::max() - S)
                    ? (da + S)
                    : std::numeric_limits<std::uintptr_t>::max();
            iv[pos++] = DstInterval{da, de, m};
        }
        if (!out_strict_mono) {
            sort_dst_intervals(iv, non_null_out);
        }
        for (uint32_t j = 1u; j < non_null_out; ++j) {
            if (iv[j - 1u].de > iv[j].da) {
                return Status::InvalidArgument;
            }
        }
        for (uint32_t i = 0u; i < N; ++i) {
            const uint8_t fl = state_->input_flags[i];
            const bool is_src_or_t1 = (fl & uint8_t{1u}) != 0u;
            const bool is_repair = (fl & uint8_t{2u}) != 0u;
            const size_t in_len =
                (packet_lens != nullptr) ? packet_lens[i] : (is_src_or_t1 ? S : wire_aligned);
            const std::uintptr_t ia = reinterpret_cast<std::uintptr_t>(packet_ptrs[i]);
            const std::uintptr_t ie =
                (ia <= std::numeric_limits<std::uintptr_t>::max() - in_len)
                    ? (ia + in_len)
                    : std::numeric_limits<std::uintptr_t>::max();
            if (!is_repair && !(lost_lo < lost_hi && ia < lost_hi && lost_lo < ie)) {
                continue;
            }
            if (is_repair && !(ia < out_hi && out_lo < ie)) {
                continue;
            }
            uint32_t lo = 0u;
            uint32_t hi = non_null_out;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (iv[mid].de <= ia) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            for (uint32_t p = lo; p < non_null_out && iv[p].da < ie; ++p) {
                if (is_repair || state_->src_present[iv[p].idx] == 0u) {
                    return Status::InvalidArgument;
                }
            }
        }
    }

    // 4. Populate per-stripe borrowed wire pointers & preflight surviving-source overlap.
    const uint32_t num_sys = state_->num_sys;
    const uint32_t e0 = state_->e0;
    const uint8_t** const src_wire_ptrs = stripe_scratch.alloc<const uint8_t*>(K);
    const uint8_t** const rep_wire_ptrs =
        (e0 > 0u) ? stripe_scratch.alloc<const uint8_t*>(e0) : nullptr;
    size_t* const rep_wire_lens = (e0 > 0u) ? stripe_scratch.alloc<size_t>(e0) : nullptr;
    if (!src_wire_ptrs || (e0 > 0u && (!rep_wire_ptrs || !rep_wire_lens))) {
        return Status::WorkspaceTooSmall;
    }
    for (uint32_t i = 0u; i < num_sys; ++i) {
        const uint32_t m = state_->S0[i];
        src_wire_ptrs[m] = packet_ptrs[state_->src_input_idx[m]];
    }
    for (uint32_t b = 0u; b < e0; ++b) {
        const uint32_t in_idx = state_->sel_rep_input_idx[b];
        rep_wire_ptrs[b] = packet_ptrs[in_idx];
        const bool is_t1 = (state_->input_flags[in_idx] & uint8_t{1u}) != 0u;
        // Odd-S slack safety: Tier-1 repairs copy ONLY S bytes (zero-padding trailing slack)!
        rep_wire_lens[b] = is_t1 ? S : wire_aligned;
    }

    // Thread-private stack-local state descriptor (zero mutation of shared `state_`!).
    detail::FountainDecoderState local_st{};
    local_st.k = K;
    local_st.domain_t = state_->domain_t;
    local_st.log_t = state_->log_t;
    local_st.packet_bytes = S;
    local_st.plane_bytes = plane_bytes;
    local_st.simd_bytes = simd_bytes;
    local_st.row_stride = row_stride;
    local_st.src_present = state_->src_present;
    local_st.planes_populated = false;

    const BorrowedWireInputs borrowed{src_wire_ptrs, rep_wire_ptrs, rep_wire_lens};
    SurvivorCopyPlan surv_plan{};
    const Status pf_st =
        preflight_borrowed_survivors(&local_st, out_src_ptrs, &borrowed, stripe_scratch, surv_plan);
    if (!is_ok(pf_st)) {
        return pf_st;
    }

    // 5. Execute payload decode reusing 100% of immutable precomputed PlanScalars!
    if (e0 > 0u) {
        Workspace::Scope decode_scope(stripe_scratch);
        const KernelTable& kt = get_kernels();

        DecodeContext ctx{};
        ctx.st = &local_st;
        ctx.cfg = &state_->cfg;
        ctx.kt = &kt;
        ctx.parallel_for = parallel_for;
        ctx.scratch = &stripe_scratch;
        ctx.e0 = e0;
        ctx.num_sys = num_sys;
        ctx.L0 = state_->L0;
        ctx.S0 = state_->S0;
        ctx.sel_coords = state_->sel_coords;
        ctx.sel_slots = state_->sel_slots;
        ctx.all_blocks = state_->all_blocks;
        ctx.total_blocks = state_->total_blocks;
        ctx.dense_blocks = state_->dense_blocks;
        ctx.num_dense_blocks = state_->num_dense_blocks;
        ctx.sparse_indices = state_->sparse_indices;
        ctx.k_s = state_->k_s;
        ctx.direct_wire = true;
        ctx.src_wire_ptrs = src_wire_ptrs;
        ctx.rep_wire_ptrs = rep_wire_ptrs;
        ctx.rep_wire_lens = rep_wire_lens;
        ctx.out_src_ptrs = out_src_ptrs;
        ctx.plan_scalars = state_->scalars;
        ctx.plan_kind = state_->scalar_kind;

        const bool complete_fp = (state_->scalar_kind == PlanScalarKind::CompleteBlock);
        Status dec_st = Status::Ok;
        switch (state_->active_tier) {
            case Tier::Tier8:
                dec_st = dispatch_tier_decode<FieldTraits<Tier::Tier8>>(
                    ctx, state_->regime, complete_fp);
                break;
            case Tier::Tier16:
                dec_st = dispatch_tier_decode<FieldTraits<Tier::Tier16>>(
                    ctx, state_->regime, complete_fp);
                break;
            case Tier::Tier32:
                dec_st = dispatch_tier_decode<FieldTraits<Tier::Tier32>>(
                    ctx, state_->regime, complete_fp);
                break;
        }
        if (!is_ok(dec_st)) {
            return dec_st;
        }
    }

    // 6. All payload scratch reclaimed -> execute preflight-verified survivor copy!
    execute_borrowed_survivor_copy_impl(&local_st, state_->cfg, out_src_ptrs, &borrowed, surv_plan,
                                        parallel_for, stripe_scratch);

    if (out_stats != nullptr) {
        const bool hide_bc = (state_->regime == FountainDecodeRegime::RegimeA_Direct ||
                              state_->regime == FountainDecodeRegime::RegimeA_Residual ||
                              state_->regime == FountainDecodeRegime::ZeroLoss);
        *out_stats = FountainDecodeStats{
            state_->regime,
            state_->active_tier,
            K,
            state_->domain_t,
            e0,
            e0,
            hide_bc ? 0u : state_->num_dense_blocks,
            hide_bc ? 0u : state_->k_s,
            state_->max_coord,
        };
    }
    return Status::Ok;
}

uint32_t FountainDecodePlan::source_count() const noexcept {
    return (state_ != nullptr) ? state_->k : 0u;
}

uint32_t FountainDecodePlan::domain_size() const noexcept {
    return (state_ != nullptr) ? state_->domain_t : 0u;
}

uint32_t FountainDecodePlan::input_packet_count() const noexcept {
    return (state_ != nullptr) ? state_->input_packet_count : 0u;
}

uint32_t FountainDecodePlan::lost_source_count() const noexcept {
    return (state_ != nullptr) ? state_->e0 : 0u;
}

uint32_t FountainDecodePlan::dense_block_count() const noexcept {
    if (state_ == nullptr) {
        return 0u;
    }
    if (state_->regime == FountainDecodeRegime::RegimeA_Direct ||
        state_->regime == FountainDecodeRegime::RegimeA_Residual ||
        state_->regime == FountainDecodeRegime::ZeroLoss) {
        return 0u;
    }
    return state_->num_dense_blocks;
}

uint32_t FountainDecodePlan::sparse_repair_count() const noexcept {
    if (state_ == nullptr) {
        return 0u;
    }
    if (state_->regime == FountainDecodeRegime::RegimeA_Direct ||
        state_->regime == FountainDecodeRegime::RegimeA_Residual ||
        state_->regime == FountainDecodeRegime::ZeroLoss) {
        return 0u;
    }
    return state_->k_s;
}

Tier FountainDecodePlan::active_tier() const noexcept {
    return (state_ != nullptr) ? state_->active_tier : Tier::Tier8;
}

}  // namespace serval
