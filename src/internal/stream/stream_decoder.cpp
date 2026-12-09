// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Mode 2: 3-Stage Zero-Delay Causal Sliding-Window StreamDecoder
//   - Stage 1: Intact aligned chunk batch cancellation via Origin-Translated
//              GF(2^8) IFFT_{V_g} + fft_subcoset (V_4 cosets) + 1/s_g(h),
//              accelerated by a persistent 16-row coset accumulator.
//   - Stage 2: Damaged aligned chunk survivor cancellation via input-pruned
//              GF(2^8) IFFT_{V_g} + fft_subcoset + 1/s_g(h) when s > G / 3
//              (with LRU coset cache + delta direct Cauchy), falling back to
//              direct SIMD Cauchy matmul when s <= G / 3 or single-erasure.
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
#ifdef CHEETAH_STREAM_DECODER_TEST_DIAG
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
constexpr uint32_t kRrefExtraRows = 64u;
constexpr uint32_t kBatchChunkSize = 64u;
constexpr uint64_t kParallelMinWorkBytes = 65536ull;
constexpr size_t kParallelMinSlabBytes = 128u;
constexpr size_t kChunkParallelMinPlaneBytes = 4096u;
constexpr uint32_t kMaxKnownWords = 1024u;  // 65536 / 64

#ifdef CHEETAH_STREAM_DECODER_TEST_DIAG
// Test-only white-box `.bss` diagnostic counters (compiled ONLY into test targets, NEVER into
// production `cheetah_rateless` / `libserval` -> strictly 0 bytes / 0 instructions / 0 calls in
// both `-O3` Release and `-O0` Debug builds!).
constexpr uint32_t kDiagDtildeHits = 0u;
constexpr uint32_t kDiagDtildeMisses = 1u;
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
constexpr uint32_t kDecoderDiagCount = 18u;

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

[[nodiscard]] constexpr uint32_t compute_chunk_cache_slots(const StreamConfig& cfg) noexcept {
    if (cfg.packet_bytes > 16384u) {
        return 8u;
    }
    if (cfg.packet_bytes > 4096u) {
        return 12u;
    }
    const uint32_t g_max = stream_effective_max_chunk_size(cfg);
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

[[nodiscard]] constexpr uint32_t compute_dtilde_cache_slots(const StreamConfig& cfg,
                                                            uint32_t g_max,
                                                            uint32_t ring_cap,
                                                            uint32_t q_count,
                                                            size_t plane_stride) noexcept {
    if (g_max < 32u || plane_stride == 0u || q_count == 0u) {
        return 0u;
    }
    const size_t slot_bytes = mul_size(mul_size(q_count, g_max), plane_stride);
    if (slot_bytes == 0u || slot_bytes == std::numeric_limits<size_t>::max()) {
        return 0u;
    }
    constexpr size_t kMaxDtildeBytes = size_t{256u} * 1024u * 1024u;  // 256 MiB byte budget
    const uint32_t ring_chunks = ring_cap / g_max;
    uint32_t want = cfg.window_size / g_max;
    if (want < 1u) {
        want = 1u;
    }
    uint32_t slots = next_pow2(want);
    if (slots > ring_chunks) {
        slots = ring_chunks;
    }
    while (slots > 0u && mul_size(slots, slot_bytes) > kMaxDtildeBytes) {
        slots >>= 1u;
    }
    return slots;
}

[[nodiscard]] constexpr uint32_t compute_rref_limit(const StreamConfig& cfg) noexcept {
    return (cfg.window_size > kMaxRrefUnknowns) ? kMaxRrefUnknowns : cfg.window_size;
}

[[nodiscard]] constexpr uint32_t compute_max_m_rref(const StreamConfig& cfg) noexcept {
    const uint32_t max_eqs = compute_max_active_eqs(cfg);
    const uint32_t rref_lim = compute_rref_limit(cfg);
    const uint32_t cap = rref_lim + kRrefExtraRows;
    return (max_eqs < cap) ? max_eqs : cap;
}

// Trivially default-constructible private scratch/pool records (`#280` D1):
// `Workspace::alloc<T>` performs C++20 default-initialization with ZERO bulk stores
// while starting proper array object lifetimes (`alloc_zeroed<T>` zeroes when needed).
struct Equation {
    uint64_t win_start;
    uint64_t win_end;
    uint32_t repair_coord;
    uint32_t x_elem;
    uint32_t deg;
    uint32_t active_pos;
    uint8_t active;
    uint8_t in_deg1;
    uint8_t tentative;
    uint8_t tmp_mark;
    uint8_t ev_clamped;
};

struct ChunkCosetCacheSlot {
    uint64_t base = 0u;
    uint64_t mask[4]{};
    uint64_t lru_tick = 0u;
    uint32_t chunk_g = 0u;
    uint32_t gamma_coord = kInvalidCoord;
    uint8_t* planes[4]{};
};

struct DtildeCacheSlot {
    uint64_t base = 0u;
    uint64_t mask[4]{};
    uint8_t valid = 0u;
    uint8_t* planes[4]{};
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
    XorCommitted = 2u,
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

    void push(const TxOp& op) noexcept {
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
    uint32_t* slot_backup_idx = nullptr;
    uint8_t* slot_backup_planes[4]{};
    uint32_t num_slot_backups = 0u;
    ReusedEqBackup* reused_eqs = nullptr;
    uint8_t* reused_eq_planes[4]{};
    uint32_t num_reused_eqs = 0u;

    [[nodiscard]] uint32_t avail_reusable_slots() const noexcept {
        if (!active || num_evicted_eqs == 0u || num_reused_eqs >= max_backups) {
            return 0u;
        }
        const uint32_t rem = max_backups - num_reused_eqs;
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
        batch_inv_gf16(in, out, n);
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
        batch_inv_gf32(in, out, n);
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

[[nodiscard]] bool coord_collides_with_window(uint32_t repair_coord,
                                              uint64_t win_start,
                                              uint64_t win_end) noexcept {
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
    uint32_t max_eqs = 0u;
    uint32_t max_s1_chunks = 0u;
    uint32_t chunk_cache_slots = 0u;
    uint32_t dtilde_slots = 0u;
    uint32_t dtilde_mask = 0u;
    uint32_t rref_limit = 0u;
    uint32_t max_m_rref = 0u;
    size_t stage3_scratch_bytes = 0u;
    size_t min_evict_inner_scratch_bytes = 0u;

    bool has_horizon = false;
    bool stage3_quiescent = true;
    bool pure_mds_valid = false;
    bool max_active_win_end_dirty = false;
    StreamDecoder** active_owner_slot = nullptr;
    uint64_t highest_seq = 0u;
    uint64_t min_retained_seq = 0u;
    uint64_t max_active_win_end = 0u;
    uint64_t pure_mds_first_unk = 0u;
    uint64_t pure_mds_last_unk = 0u;
    uint32_t pure_mds_deg = 0u;
    uint32_t last_repair_gamma = kInvalidCoord;

    // Active transactional rollback contexts (non-null only inside ingest_repair_batch_typed).
    ComponentTx* active_tx = nullptr;
    EvictionTx* active_ev_tx = nullptr;

    // Source ring buffer (plane-major: src_planes[q] + slot * plane_stride).
    uint8_t* src_planes[4]{};
    uint64_t* slot_seq = nullptr;
    uint8_t* slot_state = nullptr;
    uint64_t* known_bits = nullptr;

    // Active equation pool (eq_planes[q] + eq_idx * plane_stride).
    Equation* eqs = nullptr;
    uint8_t* eq_planes[4]{};
    uint32_t* active_list = nullptr;
    uint32_t* free_stack = nullptr;
    uint32_t num_active = 0u;
    uint32_t num_free = 0u;

    // Stage 1 intact G_max coset accumulator (16 rows) + persistent unshifted GF(2^8) d_tilde cache.
    uint32_t s1_gamma_coord = kInvalidCoord;
    uint32_t s1_chunk_count = 0u;
    uint64_t* s1_chunk_bases = nullptr;
    uint8_t* s1_planes[4]{};
    DtildeCacheSlot* dtilde_cache = nullptr;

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

    [[nodiscard]] bool is_eq_residual_zero(uint32_t eq_idx) const noexcept {
        const size_t off = static_cast<size_t>(eq_idx) * plane_stride;
        for (uint32_t q = 0u; q < q_count; ++q) {
            if (!is_buffer_zero(eq_planes[q] + off, l_bytes)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool are_eq_residuals_equal(uint32_t eq_a, uint32_t eq_b) const noexcept {
        const size_t off_a = static_cast<size_t>(eq_a) * plane_stride;
        const size_t off_b = static_cast<size_t>(eq_b) * plane_stride;
        for (uint32_t q = 0u; q < q_count; ++q) {
            if (std::memcmp(eq_planes[q] + off_a, eq_planes[q] + off_b, l_bytes) != 0) {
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
                return cur + static_cast<uint64_t>(std::countr_zero(missing));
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
                const uint32_t tz = static_cast<uint32_t>(std::countr_zero(missing));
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
                const uint32_t tz = static_cast<uint32_t>(std::countr_zero(present));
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

    [[nodiscard]] uint32_t alloc_equation() noexcept {
        if (num_free == 0u) {
            return kInvalidCoord;
        }
        const uint32_t idx = free_stack[--num_free];
        Equation& e = eqs[idx];
        e.active = 1u;
        e.in_deg1 = 0u;
        e.tentative = 0u;
        e.tmp_mark = 0u;
        e.ev_clamped = 0u;
        e.active_pos = num_active;
        active_list[num_active++] = idx;
        return idx;
    }

    void invalidate_stage3_fast_state() noexcept {
        stage3_quiescent = false;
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
        s1_gamma_coord = kInvalidCoord;
        s1_chunk_count = 0u;
        last_repair_gamma = kInvalidCoord;
        for (uint32_t c = 0u; c < chunk_cache_slots; ++c) {
            chunk_cache[c].gamma_coord = kInvalidCoord;
        }
        for (uint32_t c = 0u; c < dtilde_slots; ++c) {
            dtilde_cache[c].valid = 0u;
        }
    }

    // Back up a previously-known evicted ring slot BEFORE overwriting src_planes[slot]
    // with a speculative candidate inside an active eviction transaction.
    [[nodiscard]] bool backup_evicted_slot_if_needed(uint32_t slot) noexcept {
        EvictionTx* ev = active_ev_tx;
        if (ev == nullptr || !ev->active) {
            return true;
        }
        if (((ev->saved_known_bits[slot >> 6u] >> (slot & 63u)) & 1u) == 0u) {
            return true;
        }
        for (uint32_t k = 0u; k < ev->num_slot_backups; ++k) {
            if (ev->slot_backup_idx[k] == slot) {
                return true;
            }
        }
        if (ev->num_slot_backups >= ev->max_backups) {
            return false;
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
        const uint32_t r_idx = ev.num_reused_eqs++;
        ev.reused_eqs[r_idx] = ReusedEqBackup{idx, eqs[idx]};
        const size_t src_off = static_cast<size_t>(idx) * plane_stride;
        const size_t dst_off = static_cast<size_t>(r_idx) * plane_stride;
        for (uint32_t q = 0u; q < q_count; ++q) {
            std::memcpy(ev.reused_eq_planes[q] + dst_off, eq_planes[q] + src_off, l_bytes);
        }
        Equation& e = eqs[idx];
        e.active = 1u;
        e.in_deg1 = 0u;
        e.tentative = 0u;
        e.tmp_mark = 0u;
        e.ev_clamped = 0u;
        e.active_pos = num_active;
        active_list[num_active++] = idx;
        return idx;
    }

    void retire_equation(uint32_t idx) noexcept {
        Equation& e = eqs[idx];
        if (e.active == 0u) {
            return;
        }
        const uint32_t old_deg = e.deg;
        const uint64_t old_we = e.win_end;
        const uint8_t was_tentative = e.tentative;
        const uint32_t pos = e.active_pos;
        const uint32_t last_idx = active_list[--num_active];
        if (pos < num_active) {
            active_list[pos] = last_idx;
            eqs[last_idx].active_pos = pos;
        }
        e.active = 0u;
        e.deg = 0u;
        e.tmp_mark = 0u;
        if (active_tx != nullptr && was_tentative == 0u) {
            // Defer pushing committed eq onto free_stack until ComponentTx commits!
            active_tx->push(TxOp{TxOpKind::Retire, idx, 0u, old_deg, 0u, 0u});
        } else {
            e.tentative = 0u;
            e.ev_clamped = 0u;
            free_stack[num_free++] = idx;
        }
        if (num_active == 0u && active_tx == nullptr) {
            max_active_win_end = 0u;
            max_active_win_end_dirty = false;
            stage3_quiescent = true;
            pure_mds_valid = false;
        } else {
            if (old_we >= max_active_win_end) {
                max_active_win_end_dirty = true;
            }
            pure_mds_valid = false;
        }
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
            free_stack[num_free++] = idx;
        }
        ev.num_evicted_eqs = 0u;
        ev.num_clamped_eqs = 0u;
        ev.num_slot_backups = 0u;
        ev.num_reused_eqs = 0u;
        prune_expired_fifo(min_retained_seq);
        ev.active = false;
    }

    void rollback_ev_tx(EvictionTx& ev) noexcept {
        if (!ev.active) {
            return;
        }
        // 1. Restore any overwritten known evicted ring slot payloads.
        for (uint32_t k = 0u; k < ev.num_slot_backups; ++k) {
            const uint32_t slot = ev.slot_backup_idx[k];
            const size_t dst_off = static_cast<size_t>(slot) * plane_stride;
            const size_t src_off = static_cast<size_t>(k) * plane_stride;
            for (uint32_t q = 0u; q < q_count; ++q) {
                std::memcpy(src_planes[q] + dst_off, ev.slot_backup_planes[q] + src_off, l_bytes);
            }
        }
        // 2. Restore any reused evicted equation slots (tentative users already retired).
        for (uint32_t k = ev.num_reused_eqs; k-- > 0u;) {
            const uint32_t idx = ev.reused_eqs[k].eq_idx;
            // Remove idx from free_stack if tentative retirement pushed it there!
            for (uint32_t f = 0u; f < num_free; ++f) {
                if (free_stack[f] == idx) {
                    free_stack[f] = free_stack[--num_free];
                    break;
                }
            }
            eqs[idx] = ev.reused_eqs[k].meta;
            const size_t dst_off = static_cast<size_t>(idx) * plane_stride;
            const size_t src_off = static_cast<size_t>(k) * plane_stride;
            for (uint32_t q = 0u; q < q_count; ++q) {
                std::memcpy(eq_planes[q] + dst_off, ev.reused_eq_planes[q] + src_off, l_bytes);
            }
            eqs[idx].active = 1u;
            eqs[idx].in_deg1 = 0u;
            eqs[idx].tmp_mark = 0u;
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
        invalidate_chunk_caches();
        ev.num_evicted_eqs = 0u;
        ev.num_clamped_eqs = 0u;
        ev.num_slot_backups = 0u;
        ev.num_reused_eqs = 0u;
        ev.active = false;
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
                    if (ev.active && e.tentative == 0u) {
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
                if (ev.active && e.tentative == 0u && e.ev_clamped == 0u) {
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
        if (new_min - old_min >= ring_cap) {
            std::memset(slot_state, 0, ring_cap * sizeof(uint8_t));
            std::memset(known_bits, 0, known_words * sizeof(uint64_t));
        } else {
            for (uint64_t s = old_min; s < new_min; ++s) {
                const uint32_t slot = static_cast<uint32_t>(s & ring_mask);
                if (slot_state[slot] != 0u && slot_seq[slot] == s) {
                    slot_state[slot] = 0u;
                    clear_known_bit(slot);
                }
            }
        }
        min_retained_seq = new_min;

        // 3. Invalidate cached Stage 1 / Stage 2 chunks referencing < new_min.
        if (s1_gamma_coord != kInvalidCoord) {
            for (uint32_t c = 0u; c < s1_chunk_count; ++c) {
                if (s1_chunk_bases[c] < new_min) {
                    s1_gamma_coord = kInvalidCoord;
                    s1_chunk_count = 0u;
                    break;
                }
            }
        }
        for (uint32_t c = 0u; c < chunk_cache_slots; ++c) {
            if (chunk_cache[c].gamma_coord != kInvalidCoord && chunk_cache[c].base < new_min) {
                chunk_cache[c].gamma_coord = kInvalidCoord;
            }
        }
        // `dtilde_cache` is tagged with absolute `base` and checked against `min_retained_seq` on
        // lookup/replacement, so horizon advances of any size incur O(1) (zero!) `dtilde` work;
        // explicit invalidation stays in `invalidate_chunk_caches()` for rollbacks (`#457` P2-2).
        if (num_active == 0u) {
            max_active_win_end = 0u;
            max_active_win_end_dirty = false;
            stage3_quiescent = true;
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
            const uint8_t* ptrs[4]{};
            for (uint32_t q = 0u; q < q_count; ++q) {
                ptrs[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
            }
            stream_unpack_planes_to_source(ptrs, cfg.packet_bytes, cfg.parity_field, unpack_buf);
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

    void mark_slot_known(uint64_t seq) noexcept {
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        slot_seq[slot] = seq;
        slot_state[slot] = 1u;
        set_known_bit(slot);
        if (dtilde_slots > 0u) {
            const uint64_t cb = seq & ~static_cast<uint64_t>(g_max - 1u);
            DtildeCacheSlot& ds = dtilde_cache[(cb >> log_g_max) & dtilde_mask];
            if (ds.valid != 0u && ds.base == cb) {
                const uint32_t t = static_cast<uint32_t>(seq - cb);
                if (((ds.mask[t >> 6u] >> (t & 63u)) & 1u) != 0u) {
                    ds.valid = 0u;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 1 / Stage 2 Chunk Coset Evaluator (Rank #4b Single-Read Weighted Fold):
    //   Computes out_eval[q] = XOR_{t in mask} D[base+t] / ((gamma ^ omega_q) ^ omega_{base+t})
    //   for all q in [0, 16) via GF(2^8) IFFT_{V_g} + Single-Read Weighted Fold
    //   (p_j = sum_t lam_t * d_{16t+j} with lam_t = inv_sg * prod s_{4+bit}(h)^{t_bit})
    //   + L1d-hot 16-point shifted FFT (2.65x less upper-fold traffic, zero dst_p scratch!).
    // ------------------------------------------------------------------------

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
        const uint32_t log_g = floor_log2(g_size);
        assert(g_size >= kStreamMinChunkSize && g_size <= kStreamMaxChunkSize && is_pow2(g_size));
        assert((base & (g_size - 1u)) == 0u);

        uint64_t eff_mask[4]{known_mask[0], known_mask[1], known_mask[2], known_mask[3]};
        if (intact) {
            eff_mask[0] = (g_size >= 64u) ? ~uint64_t{0u} : ((uint64_t{1u} << g_size) - 1u);
            eff_mask[1] = (g_size >= 128u) ? ~uint64_t{0u} : 0u;
            eff_mask[2] = (g_size >= 192u) ? ~uint64_t{0u} : 0u;
            eff_mask[3] = (g_size >= 256u) ? ~uint64_t{0u} : 0u;
        }
        if (out_used_mask != nullptr) {
            for (uint32_t w = 0u; w < 4u; ++w) {
                out_used_mask[w] = eff_mask[w];
            }
        }

        const GF gamma_elem = FieldOps<GF>::coord_elem(gamma_coord);
        const GF base_elem = FieldOps<GF>::source_elem(base);
        const GF h = FieldOps<GF>::add(gamma_elem, base_elem);
        const GF sg = FieldOps<GF>::eval_s(log_g, h);
        if (sg == 0u) {
            return false;
        }
        const GF inv_sg = FieldOps<GF>::inv(sg);

        const uint32_t num_sub = g_size >> kStreamCosetLogSize;  // M in {1, 2, 4, 8, 16}
        GF lam[16]{};
        lam[0] = inv_sg;
        if (num_sub > 1u) {
            GF s_hi[4]{};
            const uint32_t hi_bits = log_g - kStreamCosetLogSize;
            for (uint32_t bit = 0u; bit < hi_bits; ++bit) {
                s_hi[bit] = FieldOps<GF>::eval_s(kStreamCosetLogSize + bit, h);
            }
            for (uint32_t t = 1u; t < num_sub; ++t) {
                const uint32_t lsb = static_cast<uint32_t>(std::countr_zero(t));
                lam[t] = FieldOps<GF>::mul(lam[t ^ (uint32_t{1u} << lsb)], s_hi[lsb]);
            }
        }

        const uint32_t slot0 = static_cast<uint32_t>(base & ring_mask);
        assert(slot0 + g_size <= ring_cap);

        // D2a: Check persistent unshifted GF(2^8) d_tilde cache for BOTH intact (Stage 1)
        // AND damaged (Stage 2) g_max chunks (with < 16-packet subset reuse for Stage 2)!
        DtildeCacheSlot* dtilde_slot = nullptr;
        bool dtilde_hit = false;
        bool store_dtilde = false;
        if (g_size == g_max && dtilde_slots > 0u) {
            DtildeCacheSlot& ds = dtilde_cache[(base >> log_g_max) & dtilde_mask];
            if (ds.valid != 0u && ds.base == base && ds.base >= min_retained_seq) {
                const uint64_t invalid_bits =
                    (ds.mask[0] & ~eff_mask[0]) | (ds.mask[1] & ~eff_mask[1]) |
                    (ds.mask[2] & ~eff_mask[2]) | (ds.mask[3] & ~eff_mask[3]);
                if (invalid_bits == 0u) {
                    const uint32_t delta_cnt =
                        static_cast<uint32_t>(std::popcount(eff_mask[0] ^ ds.mask[0])) +
                        static_cast<uint32_t>(std::popcount(eff_mask[1] ^ ds.mask[1])) +
                        static_cast<uint32_t>(std::popcount(eff_mask[2] ^ ds.mask[2])) +
                        static_cast<uint32_t>(std::popcount(eff_mask[3] ^ ds.mask[3]));
                    if (delta_cnt == 0u || (!intact && out_used_mask != nullptr && delta_cnt < 16u)) {
                        dtilde_slot = &ds;
                        dtilde_hit = true;
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagDtildeHits);
                        if (out_used_mask != nullptr) {
                            for (uint32_t w = 0u; w < 4u; ++w) {
                                out_used_mask[w] = ds.mask[w];
                            }
                        }
                    }
                }
            }
            if (!dtilde_hit) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagDtildeMisses);
                if (dtilde_slots >= (cfg.window_size / g_max) || ds.valid == 0u ||
                    ds.base < min_retained_seq || base >= ds.base) {
                    ds.valid = 0u;
                    dtilde_slot = &ds;
                    store_dtilde = true;
                }
            }
        }

        Workspace::Scope scope(scratch);
        uint8_t* coeff_p[4]{};
        if (dtilde_slot != nullptr) {
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                coeff_p[q] = dtilde_slot->planes[q];
            }
        } else {
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                coeff_p[q] = scratch.alloc<uint8_t>(static_cast<size_t>(g_size) * plane_stride,
                                                    kWorkspaceAlignment);
                if (coeff_p[q] == nullptr) {
                    return false;
                }
            }
        }

        if (!dtilde_hit) {
            if (intact) {
                const size_t chunk_copy_bytes = static_cast<size_t>(g_size) * plane_stride;
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    std::memcpy(coeff_p[q],
                                src_planes[q] + static_cast<size_t>(slot0) * plane_stride,
                                chunk_copy_bytes);
                }
            } else {
                // D2c: Explicitly zero absent rows (poison-safe!) so Stage 2 runs fused kt.ifft_gf8!
                // Copy/zero full `plane_stride` so contiguous super-row fold is 100% initialized
                // even when `l_bytes < plane_stride` (e.g. GF32 MTU or odd S)!
                for (uint32_t t = 0u; t < g_size; ++t) {
                    const size_t dst_off = static_cast<size_t>(t) * plane_stride;
                    if (((known_mask[t >> 6u] >> (t & 63u)) & 1u) != 0u) {
                        const size_t src_off = static_cast<size_t>(slot0 + t) * plane_stride;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            std::memcpy(coeff_p[q] + dst_off, src_planes[q] + src_off, plane_stride);
                        }
                    } else {
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            std::memset(coeff_p[q] + dst_off, 0, plane_stride);
                        }
                    }
                }
            }
        }

        const KernelTable& kt = get_kernels();
        const PlaneSlab out_slab{{out_planes[0], out_planes[1], out_planes[2], out_planes[3]},
                                 plane_stride};
        const size_t super_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        const bool can_super_row =
            ((plane_stride - l_bytes) <= l_bytes) &&
            (super_bytes * static_cast<size_t>(FieldOps<GF>::kPlanes) <= 24576u);

        auto run_slab = [&](size_t b0, size_t b1) noexcept {
            if (!dtilde_hit) {
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    kt.ifft_gf8(coeff_p[q], plane_stride, log_g, uint8_t{0u}, b0, b1);
                }
            }

            if (num_sub == 1u) {
                if (can_super_row && b0 == 0u && b1 == l_bytes) {
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagSuperRowFold);
                    const uint8_t* in_all[4] = {coeff_p[0], coeff_p[1], coeff_p[2], coeff_p[3]};
                    FieldOps<GF>::scale_row(kt, out_planes, in_all, inv_sg, super_bytes);
                    FieldOps<GF>::fft(kt, out_slab, kStreamCosetLogSize, h, 0u, l_bytes);
                    return;
                }
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPerRowFold);
                const size_t slab_len = b1 - b0;
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    uint8_t* out_row[4]{};
                    const uint8_t* in_row[4]{};
                    const size_t row_off = static_cast<size_t>(j) * plane_stride + b0;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        out_row[q] = out_planes[q] + row_off;
                        in_row[q] = coeff_p[q] + row_off;
                    }
                    FieldOps<GF>::scale_row(kt, out_row, in_row, inv_sg, slab_len);
                }
                FieldOps<GF>::fft(kt, out_slab, kStreamCosetLogSize, h, b0, b1);
                return;
            }

            // D2b: Contiguous 16-row super-row fold using direct `scale_row` + `mul_add_row`
            // (empirical `#348`: ~2x faster than `matmul(1 x M)` for M == 1 on AVX-512/AVX2+GFNI!).
            if (can_super_row && b0 == 0u && b1 == l_bytes) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagSuperRowFold);
                const uint8_t* src0[4] = {
                    coeff_p[0],
                    coeff_p[1],
                    (FieldOps<GF>::kPlanes == 4u) ? coeff_p[2] : nullptr,
                    (FieldOps<GF>::kPlanes == 4u) ? coeff_p[3] : nullptr,
                };
                FieldOps<GF>::scale_row(kt, out_planes, src0, lam[0], super_bytes);
                for (uint32_t t = 1u; t < num_sub; ++t) {
                    const size_t t_off = static_cast<size_t>(t) * super_bytes;
                    const uint8_t* src_t[4] = {
                        coeff_p[0] + t_off,
                        coeff_p[1] + t_off,
                        (FieldOps<GF>::kPlanes == 4u) ? (coeff_p[2] + t_off) : nullptr,
                        (FieldOps<GF>::kPlanes == 4u) ? (coeff_p[3] + t_off) : nullptr,
                    };
                    FieldOps<GF>::mul_add_row(kt, out_planes, src_t, lam[t], super_bytes);
                }
                FieldOps<GF>::fft(kt, out_slab, kStreamCosetLogSize, h, 0u, l_bytes);
                return;
            }

            // Outer L2-hot column-slab loop (`4 KiB` GF16 / `2 KiB` GF32 -> 128 KiB L2 working set):
            // linear `t`-outer `scale_row` + `mul_add_row` streams cleanly from cold DRAM + immediate
            // 16-pt shifted FFT!
            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPerRowFold);
            constexpr size_t kFoldSlabBytes = (FieldOps<GF>::kPlanes == 4u) ? 2048u : 4096u;
            for (size_t sb = b0; sb < b1; sb += kFoldSlabBytes) {
                const size_t sb_end = (sb + kFoldSlabBytes < b1) ? (sb + kFoldSlabBytes) : b1;
                const size_t slab_len = sb_end - sb;
                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                    const size_t row_off = static_cast<size_t>(j) * plane_stride + sb;
                    uint8_t* dst_r[4] = {
                        out_planes[0] + row_off,
                        out_planes[1] + row_off,
                        (FieldOps<GF>::kPlanes == 4u) ? (out_planes[2] + row_off) : nullptr,
                        (FieldOps<GF>::kPlanes == 4u) ? (out_planes[3] + row_off) : nullptr,
                    };
                    const uint8_t* src_r[4] = {
                        coeff_p[0] + row_off,
                        coeff_p[1] + row_off,
                        (FieldOps<GF>::kPlanes == 4u) ? (coeff_p[2] + row_off) : nullptr,
                        (FieldOps<GF>::kPlanes == 4u) ? (coeff_p[3] + row_off) : nullptr,
                    };
                    FieldOps<GF>::scale_row(kt, dst_r, src_r, lam[0], slab_len);
                }
                for (uint32_t t = 1u; t < num_sub; ++t) {
                    const GF lt = lam[t];
                    const size_t sub_base =
                        static_cast<size_t>(t << kStreamCosetLogSize) * plane_stride;
                    for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
                        const size_t dst_off = static_cast<size_t>(j) * plane_stride + sb;
                        const size_t src_off = sub_base + dst_off;
                        uint8_t* dst_r[4] = {
                            out_planes[0] + dst_off,
                            out_planes[1] + dst_off,
                            (FieldOps<GF>::kPlanes == 4u) ? (out_planes[2] + dst_off) : nullptr,
                            (FieldOps<GF>::kPlanes == 4u) ? (out_planes[3] + dst_off) : nullptr,
                        };
                        const uint8_t* src_r[4] = {
                            coeff_p[0] + src_off,
                            coeff_p[1] + src_off,
                            (FieldOps<GF>::kPlanes == 4u) ? (coeff_p[2] + src_off) : nullptr,
                            (FieldOps<GF>::kPlanes == 4u) ? (coeff_p[3] + src_off) : nullptr,
                        };
                        FieldOps<GF>::mul_add_row(kt, dst_r, src_r, lt, slab_len);
                    }
                }
                FieldOps<GF>::fft(kt, out_slab, kStreamCosetLogSize, h, sb, sb_end);
            }
        };

        const uint64_t l64 = static_cast<uint64_t>(l_bytes);
        const uint64_t work_factor =
            mul_sat_u64(mul_sat_u64(g_size, static_cast<uint64_t>(dtilde_hit ? 2u : (log_g + 2u))),
                        FieldOps<GF>::kPlanes);
        const uint64_t chunk_work = mul_sat_u64(work_factor, l64);
        const uint64_t resident_rows =
            static_cast<uint64_t>(g_size) + static_cast<uint64_t>(kStreamCosetSize);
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
        if (store_dtilde && dtilde_slot != nullptr) {
            dtilde_slot->base = base;
            for (uint32_t w = 0u; w < 4u; ++w) {
                dtilde_slot->mask[w] = eff_mask[w];
            }
            dtilde_slot->valid = 1u;
        }
        return true;
    }

    template <typename GF>
    ChunkCosetCacheSlot* lookup_or_populate_chunk_cache(uint64_t base,
                                                        uint32_t g_size,
                                                        bool intact,
                                                        const uint64_t now_mask[4],
                                                        uint32_t gamma_coord,
                                                        bool allow_populate,
                                                        Workspace& scratch,
                                                        ParallelForFn parallel_for) noexcept {
        uint32_t lru_idx = 0u;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (uint32_t i = 0u; i < chunk_cache_slots; ++i) {
            ChunkCosetCacheSlot& slot = chunk_cache[i];
            if (slot.gamma_coord == gamma_coord && slot.base == base && slot.chunk_g == g_size) {
                const uint64_t invalid_bits =
                    (slot.mask[0] & ~now_mask[0]) | (slot.mask[1] & ~now_mask[1]) |
                    (slot.mask[2] & ~now_mask[2]) | (slot.mask[3] & ~now_mask[3]);
                if (invalid_bits == 0u) {
                    const uint32_t delta_cnt =
                        static_cast<uint32_t>(std::popcount(now_mask[0] ^ slot.mask[0])) +
                        static_cast<uint32_t>(std::popcount(now_mask[1] ^ slot.mask[1])) +
                        static_cast<uint32_t>(std::popcount(now_mask[2] ^ slot.mask[2])) +
                        static_cast<uint32_t>(std::popcount(now_mask[3] ^ slot.mask[3]));
                    if (!allow_populate || delta_cnt < 16u) {
                        slot.lru_tick = ++cache_tick;
                        return &slot;
                    }
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagChunkCacheRefreshes);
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

        ChunkCosetCacheSlot& dst = chunk_cache[lru_idx];
        uint64_t used_mask[4]{};
        if (!eval_chunk_coset_into<GF>(base,
                                       g_size,
                                       intact,
                                       now_mask,
                                       gamma_coord,
                                       dst.planes,
                                       scratch,
                                       parallel_for,
                                       used_mask)) {
            return nullptr;
        }
        dst.base = base;
        dst.chunk_g = g_size;
        dst.gamma_coord = gamma_coord;
        for (uint32_t w = 0u; w < 4u; ++w) {
            dst.mask[w] = used_mask[w];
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
        const uint32_t gamma_coord = repair_coord & ~(kStreamCosetSize - 1u);
        const uint32_t slot_q = repair_coord & (kStreamCosetSize - 1u);
        const GF gamma_elem = FieldOps<GF>::coord_elem(gamma_coord);
        const uint32_t log_g_max = floor_log2(g_max);
        const KernelTable& kt = get_kernels();

        Workspace::Scope scope(scratch);

        uint64_t* direct_list = scratch.alloc<uint64_t>(ring_cap);
        uint64_t* new_s1_bases = scratch.alloc<uint64_t>(max_s1_chunks);
        uint64_t* add_s1_bases = scratch.alloc<uint64_t>(max_s1_chunks);
        uint64_t* rem_s1_bases = scratch.alloc<uint64_t>(max_s1_chunks);
        uint8_t* tmp_eval_p[4]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            tmp_eval_p[q] =
                scratch.alloc<uint8_t>(static_cast<size_t>(kStreamCosetSize) * plane_stride,
                                       kWorkspaceAlignment);
        }
        if (direct_list == nullptr || new_s1_bases == nullptr || add_s1_bases == nullptr ||
            rem_s1_bases == nullptr || tmp_eval_p[0] == nullptr ||
            (FieldOps<GF>::kPlanes >= 2u && tmp_eval_p[1] == nullptr) ||
            (FieldOps<GF>::kPlanes == 4u && (tmp_eval_p[2] == nullptr || tmp_eval_p[3] == nullptr))) {
            return Status::WorkspaceTooSmall;
        }

        uint32_t direct_count = 0u;
        uint32_t new_s1_count = 0u;

        auto process_aligned_chunk = [&](uint64_t base, uint32_t g_size) noexcept {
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
            // D2c: Populate Stage 2 cache on single-packet arrivals too when more coset lanes
            // remain or when consecutive repairs share this gamma_coord!
            const bool worth_populate =
                (same_coset_hint >= 2u) || (deg_hint >= 2u) || (intact && g_size >= 32u) ||
                (g_size >= 32u &&
                 ((slot_q < (kStreamCosetSize - 1u)) || (gamma_coord == last_repair_gamma)));

            if (eligible) {
                ChunkCosetCacheSlot* slot = lookup_or_populate_chunk_cache<GF>(
                    base, g_size, intact, now_mask, gamma_coord, worth_populate, scratch, parallel_for);
                if (slot != nullptr) {
                    const size_t row_off = static_cast<size_t>(slot_q) * plane_stride;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        kt.xor_buf(target_planes[q], slot->planes[q] + row_off, l_bytes);
                    }
                    if (intact) {
                        ++stats.stage1_chunk_cancellations;
                    } else {
                        ++stats.stage2_chunk_cancellations;
                    }
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        uint64_t delta = now_mask[w] & ~slot->mask[w];
                        while (delta != 0u) {
                            const uint32_t tz = static_cast<uint32_t>(std::countr_zero(delta));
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
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(present));
                    direct_list[direct_count++] = base + static_cast<uint64_t>((w << 6u) + tz);
                    present &= present - 1u;
                }
            }
        };

        auto process_overhang = [&](uint64_t lo, uint64_t hi) noexcept {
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
                process_aligned_chunk(cur, g);
                cur += g;
            }
            if (cur < hi) {
                direct_count += collect_known_in_range(cur, hi, direct_list + direct_count, ring_cap - direct_count);
            }
        };

        const uint64_t rem_start = win_start & (g_max - 1u);
        const uint64_t pad_start = (rem_start == 0u) ? 0u : (g_max - rem_start);
        const uint64_t last_gmax = win_end & ~static_cast<uint64_t>(g_max - 1u);

        if (pad_start >= win_end - win_start || (win_start + pad_start) >= last_gmax) {
            process_overhang(win_start, win_end);
        } else {
            const uint64_t first_gmax = win_start + pad_start;
            process_overhang(win_start, first_gmax);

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
        }

        if (new_s1_count > 0u) {
            bool can_incremental = (s1_gamma_coord == gamma_coord);
            uint32_t add_count = 0u;
            uint32_t rem_count = 0u;
            if (can_incremental) {
                uint32_t a = 0u;
                uint32_t b = 0u;
                while (a < s1_chunk_count && b < new_s1_count) {
                    if (s1_chunk_bases[a] == new_s1_bases[b]) {
                        ++a;
                        ++b;
                    } else if (s1_chunk_bases[a] < new_s1_bases[b]) {
                        if (!is_chunk_intact(s1_chunk_bases[a], g_max)) {
                            can_incremental = false;
                            break;
                        }
                        rem_s1_bases[rem_count++] = s1_chunk_bases[a++];
                    } else {
                        add_s1_bases[add_count++] = new_s1_bases[b++];
                    }
                }
                while (can_incremental && a < s1_chunk_count) {
                    if (!is_chunk_intact(s1_chunk_bases[a], g_max)) {
                        can_incremental = false;
                        break;
                    }
                    rem_s1_bases[rem_count++] = s1_chunk_bases[a++];
                }
                while (can_incremental && b < new_s1_count) {
                    add_s1_bases[add_count++] = new_s1_bases[b++];
                }
                if (can_incremental && (add_count + rem_count) >= new_s1_count) {
                    can_incremental = false;
                }
            }

            const size_t coset_plane_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
            const uint64_t full_mask[4] = {~uint64_t{0u}, ~uint64_t{0u}, ~uint64_t{0u}, ~uint64_t{0u}};

            auto xor_coset_into_s1 = [&]() noexcept {
                if (l_bytes == plane_stride) {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        kt.xor_buf(s1_planes[q], tmp_eval_p[q], coset_plane_bytes);
                    }
                } else {
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        for (uint32_t row = 0u; row < kStreamCosetSize; ++row) {
                            const size_t off = static_cast<size_t>(row) * plane_stride;
                            kt.xor_buf(s1_planes[q] + off, tmp_eval_p[q] + off, l_bytes);
                        }
                    }
                }
            };

            if (!can_incremental) {
                s1_gamma_coord = gamma_coord;
                s1_chunk_count = 0u;
                // D2b: Write chunk 0 directly into s1_planes (zero memset + zero tmp_eval_p XOR!).
                if (!eval_chunk_coset_into<GF>(new_s1_bases[0],
                                               g_max,
                                               true,
                                               full_mask,
                                               gamma_coord,
                                               s1_planes,
                                               scratch,
                                               parallel_for)) {
                    s1_gamma_coord = kInvalidCoord;
                    s1_chunk_count = 0u;
                    return Status::WorkspaceTooSmall;
                }
                for (uint32_t i = 1u; i < new_s1_count; ++i) {
                    if (!eval_chunk_coset_into<GF>(new_s1_bases[i],
                                                   g_max,
                                                   true,
                                                   full_mask,
                                                   gamma_coord,
                                                   tmp_eval_p,
                                                   scratch,
                                                   parallel_for)) {
                        s1_gamma_coord = kInvalidCoord;
                        s1_chunk_count = 0u;
                        return Status::WorkspaceTooSmall;
                    }
                    xor_coset_into_s1();
                }
                std::memcpy(s1_chunk_bases, new_s1_bases, new_s1_count * sizeof(uint64_t));
                s1_chunk_count = new_s1_count;
            } else {
                for (uint32_t i = 0u; i < rem_count; ++i) {
                    if (!eval_chunk_coset_into<GF>(rem_s1_bases[i],
                                                   g_max,
                                                   true,
                                                   full_mask,
                                                   gamma_coord,
                                                   tmp_eval_p,
                                                   scratch,
                                                   parallel_for)) {
                        s1_gamma_coord = kInvalidCoord;
                        s1_chunk_count = 0u;
                        return Status::WorkspaceTooSmall;
                    }
                    xor_coset_into_s1();
                }
                for (uint32_t i = 0u; i < add_count; ++i) {
                    if (!eval_chunk_coset_into<GF>(add_s1_bases[i],
                                                   g_max,
                                                   true,
                                                   full_mask,
                                                   gamma_coord,
                                                   tmp_eval_p,
                                                   scratch,
                                                   parallel_for)) {
                        s1_gamma_coord = kInvalidCoord;
                        s1_chunk_count = 0u;
                        return Status::WorkspaceTooSmall;
                    }
                    xor_coset_into_s1();
                }
                std::memcpy(s1_chunk_bases, new_s1_bases, new_s1_count * sizeof(uint64_t));
                s1_chunk_count = new_s1_count;
            }

            const size_t row_off = static_cast<size_t>(slot_q) * plane_stride;
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                kt.xor_buf(target_planes[q], s1_planes[q] + row_off, l_bytes);
            }
            stats.stage1_chunk_cancellations += new_s1_count;
        }

        last_repair_gamma = gamma_coord;
        return cancel_direct_cauchy_into<GF>(
            target_planes, x_elem, direct_list, direct_count, scratch, parallel_for);
    }

    // ------------------------------------------------------------------------
    // Online Cancellation of Newly Known Source Packet(s) from Active Equations
    //   Verifies zero wire residual when any active equation hits deg == 0.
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
                const GF x_e = static_cast<GF>(e.x_elem);
                const GF coeff = FieldOps<GF>::inv(FieldOps<GF>::add(x_e, y_seq));
                uint8_t* dst_p[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_p[q] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
                }
                FieldOps<GF>::mul_add_row(kt, dst_p, src_p, coeff, l_bytes);
                assert(e.deg > 0u);
                --e.deg;
                if (e.deg == 0u) {
                    if (!is_eq_residual_zero(eq_idx)) {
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
#ifdef CHEETAH_STREAM_DECODER_TEST_DIAG
            if (batch_n == kEqBatch) {
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagMultiBatchCancelFull);
            }
#endif
            uint8_t* dst_ptrs[4][kEqBatch]{};
            for (uint32_t b = 0u; b < batch_n; ++b) {
                const size_t off_eq = static_cast<size_t>(batch_eqs[b]) * plane_stride;
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_ptrs[q][b] = eq_planes[q] + off_eq;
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
            touched_any = true;
            if (hit_count == 1u) {
                const uint64_t seq = *it_lo;
                const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
                const GF coeff = FieldOps<GF>::inv(
                    FieldOps<GF>::add(static_cast<GF>(e.x_elem), FieldOps<GF>::source_elem(seq)));
                uint8_t* dst_p[4]{};
                const uint8_t* src_p[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    dst_p[q] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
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
                if (!is_eq_residual_zero(eq_idx)) {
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

    // Exact self-inverse XOR rollback of a cancelled wave `sorted_seqs[0..count-1]` from one
    // committed equation `eq_idx` (zero scratch allocations; bit-exact in GF(2^m)!).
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
            dst_single[q][0] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
        }

        if (hit_count == 1u) {
            const uint64_t seq = *it_lo;
            const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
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
    //   1. Logical source-padding bytes in [packet_bytes, Q * L) MUST be strictly zero (P1 #7).
    //   2. Every active non-marked equation (`e.tmp_mark == 0`) that would become degree-0 under
    //      `sorted_seqs` MUST cancel to exact zero across all planes (P0 #2).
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
        if (num_active == 0u) {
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
            const size_t eq_off = static_cast<size_t>(eq_idx) * plane_stride;
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                std::memcpy(tmp_p[q], eq_planes[q] + eq_off, l_bytes);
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
                if (!is_eq_residual_zero(eq_idx)) {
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
                src_p[q] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
            }
            FieldOps<GF>::scale_row(kt, dst_p, src_p, scale, l_bytes);

            // Stage & verify padding + every covering deg-1 equation BEFORE committing!
            eqs[eq_idx].tmp_mark = 1u;
            const Status vst =
                verify_candidates_before_commit<GF>(&u_seq, 1u, scratch, parallel_for);
            eqs[eq_idx].tmp_mark = 0u;
            if (!is_ok(vst)) {
                deg1_q.clear(eqs);
                return vst;
            }

            mark_slot_known(u_seq);
            retire_equation(eq_idx);

            ++stats.stage3_deg1_peels;
            ++stats.packets_recovered;
            const uint32_t wave_start = num_newly_recovered;
            if (num_newly_recovered < ring_cap) {
                newly_recovered[num_newly_recovered++] = u_seq;
            }
            const uint32_t wave_cnt = num_newly_recovered - wave_start;
            if (active_tx != nullptr && wave_cnt > 0u) {
                active_tx->push(TxOp{TxOpKind::CancelWave, wave_start, wave_cnt, 0u, 0u, 0u});
            }

            const Status cst = cancel_single_known_from_equations<GF>(u_seq, deg1_q);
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

        // Rank #3 + D5: Two-Sided V_4-Coset Compressed Cauchy Apply (E >= 32).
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

            uint32_t K_y = 0u;
            bool all_y_full = true;
            for (uint32_t i = 0u; i < E;) {
                const uint32_t base =
                    static_cast<uint32_t>(u_seqs[y_order[i]] & kStreamSourceCoordMask) &
                    ~(kStreamCosetSize - 1u);
                uint32_t j = i + 1u;
                while (j < E &&
                       (static_cast<uint32_t>(u_seqs[y_order[j]] & kStreamSourceCoordMask) &
                        ~(kStreamCosetSize - 1u)) == base) {
                    ++j;
                }
                const uint32_t cnt = j - i;
                if (cnt != kStreamCosetSize) {
                    all_y_full = false;
                }
                const GF sh = FieldOps<GF>::coord_elem(base);
                const GF s4 = FieldOps<GF>::eval_s(kStreamCosetLogSize, sh);
                y_groups[K_y++] = CosetGroup{base, i, cnt, static_cast<uint32_t>(sh), static_cast<uint32_t>(s4)};
                i = j;
            }

            uint32_t K_x = 0u;
            bool all_x_full = true;
            for (uint32_t i = 0u; i < E;) {
                const uint32_t base =
                    eqs[chosen_eqs[x_order[i]]].repair_coord & ~(kStreamCosetSize - 1u);
                uint32_t j = i + 1u;
                while (j < E &&
                       (eqs[chosen_eqs[x_order[j]]].repair_coord & ~(kStreamCosetSize - 1u)) ==
                           base) {
                    ++j;
                }
                const uint32_t cnt = j - i;
                if (cnt != kStreamCosetSize) {
                    all_x_full = false;
                }
                const GF sh = FieldOps<GF>::coord_elem(base);
                const GF s4 = FieldOps<GF>::eval_s(kStreamCosetLogSize, sh);
                x_groups[K_x++] = CosetGroup{base, i, cnt, static_cast<uint32_t>(sh), static_cast<uint32_t>(s4)};
                i = j;
            }

            // Mandatory guard (Astra #165): check coset disjointness (a_m != b_c) via sorted merge!
            // If a custom RepairHeader shares a V_4-coset with an erased source, fall back to direct!
            bool cosets_disjoint = true;
            {
                uint32_t ci = 0u;
                uint32_t mi = 0u;
                while (ci < K_y && mi < K_x) {
                    if (y_groups[ci].base_coord == x_groups[mi].base_coord) {
                        cosets_disjoint = false;
                        break;
                    }
                    if (y_groups[ci].base_coord < x_groups[mi].base_coord) {
                        ++ci;
                    } else {
                        ++mi;
                    }
                }
            }

            const bool full_both = all_x_full && all_y_full;
            // Account for multi-tile source passes (when K_x <= 64, c_buf IFFTs are hoisted once
            // outside the c0 loop so x_passes == 1!).
            const uint64_t num_y_tiles =
                (static_cast<uint64_t>(K_y) + kCauchyTileSize - 1u) / kCauchyTileSize;
            const uint64_t x_passes = (K_x <= kCauchyTileSize) ? 1ull : num_y_tiles;
            const uint64_t comp_ops =
                16ull * static_cast<uint64_t>(K_x) * static_cast<uint64_t>(K_y) +
                64ull * (x_passes * static_cast<uint64_t>(K_x) + static_cast<uint64_t>(K_y)) +
                (full_both ? 0ull : (x_passes + 1ull) * static_cast<uint64_t>(E));
            const bool use_fast_a =
                cosets_disjoint && (comp_ops * 4ull < 3ull * static_cast<uint64_t>(E) * E);

            if (use_fast_a) {
                const GF* row_scale = nullptr;
                const GF* col_scale = nullptr;
                const GF* q_row_scale = nullptr;
                const GF* q_col_scale = nullptr;

                if (full_both) {
                    assert(K_x == K_y);
                    const uint32_t K = K_x;
                    GF* b_keys = scratch.alloc<GF>(K);
                    GF* a_keys = scratch.alloc<GF>(K);
                    if (b_keys == nullptr || a_keys == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }
                    for (uint32_t k = 0u; k < K; ++k) {
                        b_keys[k] = static_cast<GF>(y_groups[k].s4_key);
                        a_keys[k] = static_cast<GF>(x_groups[k].s4_key);
                    }
                    const Status wst = compute_weights_pair(b_keys, a_keys, K, q_row_scale, q_col_scale);
                    if (!is_ok(wst)) {
                        return wst;
                    }
                } else {
                    GF* y_arr = scratch.alloc<GF>(E);
                    GF* x_arr = scratch.alloc<GF>(E);
                    if (y_arr == nullptr || x_arr == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }
                    for (uint32_t i = 0u; i < E; ++i) {
                        y_arr[i] = FieldOps<GF>::source_elem(u_seqs[i]);
                        x_arr[i] = static_cast<GF>(eqs[chosen_eqs[i]].x_elem);
                    }
                    const Status wst = compute_weights_pair(y_arr, x_arr, E, row_scale, col_scale);
                    if (!is_ok(wst)) {
                        return wst;
                    }
                }

                // Allocate bounded O(1) L2-hot C_buf + U_buf (<= 64 KiB per plane each!).
                const uint32_t tile_m = (K_x < kCauchyTileSize) ? K_x : kCauchyTileSize;
                const uint32_t tile_c = (K_y < kCauchyTileSize) ? K_y : kCauchyTileSize;
                const uint32_t max_tile = (tile_m > tile_c) ? tile_m : tile_c;
                size_t slab_w = (max_tile <= 16u) ? 256u : ((max_tile <= 32u) ? 128u : 64u);
                if (plane_stride < slab_w) {
                    slab_w = plane_stride;
                }
                const size_t s_stride = slab_w;
                const size_t coset_bytes = static_cast<size_t>(kStreamCosetSize) * s_stride;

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
                uint8_t* c_buf[4]{};
                uint8_t* u_buf[4]{};
                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                    c_buf[q] = scratch.alloc<uint8_t>(
                        static_cast<size_t>(tile_m) * coset_bytes, kWorkspaceAlignment);
                    u_buf[q] = scratch.alloc<uint8_t>(
                        static_cast<size_t>(tile_c) * coset_bytes, kWorkspaceAlignment);
                    if (c_buf[q] == nullptr || u_buf[q] == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }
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
                                        tbl.exp_table[kMod65535 -
                                                      static_cast<uint32_t>(tbl.log_table[diff])];
                                }
                            }
                        }
                    } else {
                        const size_t mn = static_cast<size_t>(nc) * static_cast<size_t>(nm);
                        for (uint32_t c = 0u; c < nc; ++c) {
                            const GF bc = static_cast<GF>(y_groups[c0 + c].s4_key);
                            for (uint32_t m = 0u; m < nm; ++m) {
                                tile_diffs[static_cast<size_t>(c) * nm + m] =
                                    FieldOps<GF>::add(bc, static_cast<GF>(x_groups[m0 + m].s4_key));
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
                        }
                    }
                };

                const bool single_tile = (K_y <= tile_c && K_x <= tile_m);
                const bool single_x_tile = (K_x <= tile_m);
                GF* cached_tiles = nullptr;
                if (single_tile) {
                    fill_coset_tile_mat(tile_mat, 0u, K_y, 0u, K_x);
                } else if (static_cast<uint64_t>(K_y) * static_cast<uint64_t>(K_x) <= 16384ull) {
                    // D5: Precompute all (c0, m0) scalar tiles ONCE outside the b0 slab loop!
                    cached_tiles = scratch.alloc<GF>(static_cast<size_t>(K_y) * static_cast<size_t>(K_x));
                    if (cached_tiles == nullptr) {
                        return Status::WorkspaceTooSmall;
                    }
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
#ifdef CHEETAH_STREAM_DECODER_TEST_DIAG
                CHEETAH_STREAM_DECODER_DIAG_INC(kDiagFastASolves);
                CHEETAH_STREAM_DECODER_DIAG_INC(single_x_tile ? kDiagFastASingleXTile
                                                              : kDiagFastAMultiXTile);
                if (!single_tile) {
                    CHEETAH_STREAM_DECODER_DIAG_INC((cached_tiles != nullptr)
                                                        ? kDiagFastACachedTiles
                                                        : kDiagFastAUncachedTiles);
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
                        if (xg.count < kStreamCosetSize) {
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                for (uint32_t slot_r = 0u; slot_r < kStreamCosetSize; ++slot_r) {
                                    std::memset(c_buf[q] + m_off +
                                                    static_cast<size_t>(slot_r) * s_stride,
                                                0,
                                                slab_len);
                                }
                            }
                        }
                        for (uint32_t t = 0u; t < xg.count; ++t) {
                            const uint32_t a = x_order[xg.start_off + t];
                            const uint32_t eq_idx = chosen_eqs[a];
                            const uint32_t slot_q =
                                eqs[eq_idx].repair_coord & (kStreamCosetSize - 1u);
                            const size_t dst_row_off =
                                m_off + static_cast<size_t>(slot_q) * s_stride;
                            const size_t src_row_off =
                                static_cast<size_t>(eq_idx) * plane_stride + b0;
                            if (full_both) {
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    std::memcpy(c_buf[q] + dst_row_off,
                                                eq_planes[q] + src_row_off,
                                                slab_len);
                                }
                            } else {
                                uint8_t* dst_r[4]{};
                                const uint8_t* src_r[4]{};
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    dst_r[q] = c_buf[q] + dst_row_off;
                                    src_r[q] = eq_planes[q] + src_row_off;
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
                                           kStreamCosetLogSize,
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

                            // Step 1: Pack (and pre-scale if !full_both) + shifted 16-pt IFFT per repair coset.
                            if (!single_x_tile) {
                                pack_and_ifft_c_tile(m0, nm, b0, slab_len);
                            }

                            // Step 2: Single nc x nm Cauchy matmul across all 16 novel-basis channels!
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
                                for (uint32_t j = 0u; j < kStreamCosetSize; ++j) {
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
                        }

                        // Step 3: Shifted 16-pt FFT + unpack (and post-scale if !full_both) per source coset.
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
                                              kStreamCosetLogSize,
                                              static_cast<GF>(yg.shift_elem),
                                              0u,
                                              slab_len);
                            for (uint32_t t = 0u; t < yg.count; ++t) {
                                const uint32_t b = y_order[yg.start_off + t];
                                const uint32_t ring_slot = static_cast<uint32_t>(u_seqs[b] & ring_mask);
                                const uint32_t u_slot =
                                    static_cast<uint32_t>(u_seqs[b] & (kStreamCosetSize - 1u));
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

        // Direct 64x64 tiled SIMD Cauchy inverse (E < 32, scattered cosets, or shared V_4-coset).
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
                        src_ptrs[q][a] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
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
    // Shared Scalar Gauss-Jordan RREF Core on [A (m x E) | T (m x m)]
    // ------------------------------------------------------------------------

    template <typename GF>
    uint32_t gauss_jordan_rref_core(GF* A,
                                    GF* T,
                                    uint32_t m,
                                    uint32_t E,
                                    uint32_t* row_lo,
                                    uint32_t* row_hi,
                                    uint32_t* t_lo,
                                    uint32_t* t_hi,
                                    uint32_t* orig_eq,
                                    uint32_t* piv_col) noexcept {
        const size_t m_sz = static_cast<size_t>(m);
        const size_t e_sz = static_cast<size_t>(E);
        const Gf16LogExpTables& tbl = gf16_log_exp_tables();
        uint32_t rank = 0u;
        for (uint32_t col = 0u; col < E && rank < m; ++col) {
            uint32_t piv = kInvalidCoord;
            // Prefer previously accepted (tentative == 0) rows as pivots so an independent
            // accepted equation is never displaced into [rank, m) by a tentative new row.
            for (uint32_t r = rank; r < m; ++r) {
                if (col >= row_lo[r] && col < row_hi[r] &&
                    A[static_cast<size_t>(r) * e_sz + col] != 0u) {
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
                GF* a1 = A + static_cast<size_t>(rank) * e_sz;
                GF* a2 = A + static_cast<size_t>(piv) * e_sz;
                const uint32_t s_lo = std::min(row_lo[rank], row_lo[piv]);
                const uint32_t s_hi = std::max(row_hi[rank], row_hi[piv]);
                for (uint32_t c = s_lo; c < s_hi; ++c) {
                    std::swap(a1[c], a2[c]);
                }
                GF* t1 = T + static_cast<size_t>(rank) * m_sz;
                GF* t2 = T + static_cast<size_t>(piv) * m_sz;
                const uint32_t ts_lo = std::min(t_lo[rank], t_lo[piv]);
                const uint32_t ts_hi = std::max(t_hi[rank], t_hi[piv]);
                for (uint32_t j = ts_lo; j < ts_hi; ++j) {
                    std::swap(t1[j], t2[j]);
                }
                std::swap(row_lo[rank], row_lo[piv]);
                std::swap(row_hi[rank], row_hi[piv]);
                std::swap(t_lo[rank], t_lo[piv]);
                std::swap(t_hi[rank], t_hi[piv]);
                std::swap(orig_eq[rank], orig_eq[piv]);
            }

            GF* a_piv = A + static_cast<size_t>(rank) * e_sz;
            GF* t_piv = T + static_cast<size_t>(rank) * m_sz;
            const GF pval = a_piv[col];
            if (pval != GF{1u}) {
                a_piv[col] = GF{1u};
                if constexpr (sizeof(GF) == 2u) {
                    const uint32_t log_inv =
                        kMod65535 - static_cast<uint32_t>(tbl.log_table[pval]);
                    for (uint32_t c = col + 1u; c < row_hi[rank]; ++c) {
                        const uint16_t v = a_piv[c];
                        if (v != 0u) {
                            a_piv[c] = tbl.exp_table[log_inv + static_cast<uint32_t>(tbl.log_table[v])];
                        }
                    }
                    for (uint32_t j = t_lo[rank]; j < t_hi[rank]; ++j) {
                        const uint16_t v = t_piv[j];
                        if (v != 0u) {
                            t_piv[j] = tbl.exp_table[log_inv + static_cast<uint32_t>(tbl.log_table[v])];
                        }
                    }
                } else {
                    const uint32_t inv_p = gf32_inv_log(pval);
                    for (uint32_t c = col + 1u; c < row_hi[rank]; ++c) {
                        const uint32_t v = a_piv[c];
                        if (v != 0u) {
                            a_piv[c] = gf32_mul_log_with_tables(v, inv_p, tbl);
                        }
                    }
                    for (uint32_t j = t_lo[rank]; j < t_hi[rank]; ++j) {
                        const uint32_t v = t_piv[j];
                        if (v != 0u) {
                            t_piv[j] = gf32_mul_log_with_tables(v, inv_p, tbl);
                        }
                    }
                }
            }
            row_lo[rank] = col;
            piv_col[rank] = col;
            ++stats.stage3_staircase_pivots;

            const uint32_t p_hi = row_hi[rank];
            const uint32_t pt_lo = t_lo[rank];
            const uint32_t pt_hi = t_hi[rank];

            for (uint32_t r = 0u; r < m; ++r) {
                if (r == rank || col < row_lo[r] || col >= row_hi[r]) {
                    continue;
                }
                GF* a_row = A + static_cast<size_t>(r) * e_sz;
                const GF factor = a_row[col];
                if (factor == 0u) {
                    continue;
                }
                a_row[col] = 0u;
                GF* t_row = T + static_cast<size_t>(r) * m_sz;
                if constexpr (sizeof(GF) == 2u) {
                    const uint32_t log_f = static_cast<uint32_t>(tbl.log_table[factor]);
                    for (uint32_t c = col + 1u; c < p_hi; ++c) {
                        const uint16_t pv = a_piv[c];
                        if (pv != 0u) {
                            a_row[c] ^= tbl.exp_table[log_f + static_cast<uint32_t>(tbl.log_table[pv])];
                        }
                    }
                    for (uint32_t j = pt_lo; j < pt_hi; ++j) {
                        const uint16_t tv = t_piv[j];
                        if (tv != 0u) {
                            t_row[j] ^= tbl.exp_table[log_f + static_cast<uint32_t>(tbl.log_table[tv])];
                        }
                    }
                } else {
                    for (uint32_t c = col + 1u; c < p_hi; ++c) {
                        const uint32_t pv = a_piv[c];
                        if (pv != 0u) {
                            a_row[c] ^= gf32_mul_log_with_tables(factor, pv, tbl);
                        }
                    }
                    for (uint32_t j = pt_lo; j < pt_hi; ++j) {
                        const uint32_t tv = t_piv[j];
                        if (tv != 0u) {
                            t_row[j] ^= gf32_mul_log_with_tables(factor, tv, tbl);
                        }
                    }
                }
                if (p_hi > row_hi[r]) {
                    row_hi[r] = p_hi;
                }
                uint32_t nlo = row_lo[r];
                uint32_t nhi = row_hi[r];
                while (nlo < nhi && a_row[nlo] == 0u) {
                    ++nlo;
                }
                while (nhi > nlo && a_row[nhi - 1u] == 0u) {
                    --nhi;
                }
                row_lo[r] = nlo;
                row_hi[r] = nhi;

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

    // Verify that `sum_{j=t_lo[r]..t_hi[r)-1} T[dep_row, j] * eq_planes[comp_eqs[j].eq_idx] == 0`.
    template <typename GF>
    Status verify_dependent_rows_zero(const GF* T,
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
        const size_t m_sz = static_cast<size_t>(m);
        for (uint32_t r = rank; r < m; ++r) {
            const uint32_t j_lo = t_lo[r];
            const uint32_t j_hi = t_hi[r];
            if (j_lo >= j_hi) {
                continue;
            }
            const GF* t_row = T + static_cast<size_t>(r) * m_sz;
            for (uint32_t j0 = j_lo; j0 < j_hi; j0 += kCauchyTileSize) {
                const uint32_t nj = (j_hi - j0 < kCauchyTileSize) ? (j_hi - j0) : kCauchyTileSize;
                for (uint32_t j = 0u; j < nj; ++j) {
                    const uint32_t eq_idx = comp_eqs[j0 + j].eq_idx;
                    for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                        src_ptrs[q][j] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
                    }
                }
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                run_matmul_slabs<GF>(
                    kt, dst_rows, 1u, src_rows, nj, t_row + j0, l_bytes, (j0 > j_lo), parallel_for);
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
    // Stage 3c-1: 0-Masked Pivoted Gauss-Jordan (RREF) Staircase Solver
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
                              bool& made_progress,
                              bool& retired_any,
                              Workspace& scratch,
                              ParallelForFn parallel_for) noexcept {
        made_progress = false;
        retired_any = false;
        Workspace::Scope scope(scratch);

        const size_t m_sz = static_cast<size_t>(m);
        const size_t e_sz = static_cast<size_t>(E);
        GF* A = scratch.alloc_zeroed<GF>(m_sz * e_sz);
        GF* T = scratch.alloc_zeroed<GF>(m_sz * m_sz);
        GF* y_arr = scratch.alloc<GF>(E);
        GF* row_diffs = scratch.alloc<GF>(E);
        GF* row_invs = scratch.alloc<GF>(E);
        uint32_t* row_lo = scratch.alloc<uint32_t>(m);
        uint32_t* row_hi = scratch.alloc<uint32_t>(m);
        uint32_t* t_lo = scratch.alloc<uint32_t>(m);
        uint32_t* t_hi = scratch.alloc<uint32_t>(m);
        uint32_t* orig_eq = scratch.alloc<uint32_t>(m);
        uint32_t* piv_col = scratch.alloc<uint32_t>(m);
        uint32_t* singleton_rows = scratch.alloc<uint32_t>(E);
        uint64_t* solved_seqs = scratch.alloc<uint64_t>(E);
        if (A == nullptr || T == nullptr || y_arr == nullptr || row_diffs == nullptr ||
            row_invs == nullptr || row_lo == nullptr || row_hi == nullptr || t_lo == nullptr ||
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
            GF* a_row = A + static_cast<size_t>(r) * e_sz;
            for (uint32_t j = 0u; j < span; ++j) {
                a_row[lo + j] = row_invs[j];
            }
            row_lo[r] = lo;
            row_hi[r] = hi;
            T[static_cast<size_t>(r) * m_sz + r] = GF{1u};
            t_lo[r] = r;
            t_hi[r] = r + 1u;
            orig_eq[r] = comp_eqs[r].eq_idx;
            piv_col[r] = kInvalidCoord;
        }

        const uint32_t rank =
            gauss_jordan_rref_core<GF>(A, T, m, E, row_lo, row_hi, t_lo, t_hi, orig_eq, piv_col);

        const uint32_t full_possible = (m < E) ? m : E;
        if (rank < full_possible) {
            ++stats.singular_holds;
        }

        // Verify all dependent rows satisfy T[r] * rhs == 0 BEFORE publishing any recovery!
        if (rank < m) {
            const Status vst = verify_dependent_rows_zero<GF>(
                T, rank, m, t_lo, t_hi, comp_eqs, scratch, parallel_for);
            if (!is_ok(vst)) {
                return vst;
            }
        }

        uint32_t num_singletons = 0u;
        for (uint32_t r = 0u; r < rank; ++r) {
            const uint32_t pc = piv_col[r];
            if (row_lo[r] == pc && row_hi[r] == pc + 1u) {
                singleton_rows[num_singletons] = r;
                solved_seqs[num_singletons] = u_seqs[pc];
                ++num_singletons;
            }
        }

        if (num_singletons > 0u) {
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
#ifdef CHEETAH_STREAM_DECODER_TEST_DIAG
                    if (j_lo > 0u) {
                        CHEETAH_STREAM_DECODER_DIAG_INC(kDiagRrefClampedLo);
                    }
#endif
                    PlaneRows dst_rows =
                        (FieldOps<GF>::kPlanes == 2u)
                            ? make_plane_rows2(dst_ptrs[0], dst_ptrs[1])
                            : make_plane_rows4(dst_ptrs[0], dst_ptrs[1], dst_ptrs[2], dst_ptrs[3]);

                    for (uint32_t j0 = j_lo; j0 < j_hi; j0 += kCauchyTileSize) {
#ifdef CHEETAH_STREAM_DECODER_TEST_DIAG
                        if (j0 > j_lo) {
                            CHEETAH_STREAM_DECODER_DIAG_INC(kDiagRrefMultiTileRhs);
                        }
#endif
                        const uint32_t nj = (j_hi - j0 < kCauchyTileSize) ? (j_hi - j0) : kCauchyTileSize;
                        for (uint32_t j = 0u; j < nj; ++j) {
                            const uint32_t eq_idx = comp_eqs[j0 + j].eq_idx;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                src_ptrs[q][j] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
                            }
                        }
                        ConstPlaneRows src_rows =
                            (FieldOps<GF>::kPlanes == 2u)
                                ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                                : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);

                        for (uint32_t s = 0u; s < ns; ++s) {
                            const GF* t_row = T + static_cast<size_t>(singleton_rows[s0 + s]) * m_sz;
                            std::memcpy(tile_mat + static_cast<size_t>(s) * nj, t_row + j0, nj * sizeof(GF));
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
                bool can_retire = (eqs[dep_eq].tentative != 0u);
                if (!can_retire) {
                    // Defer retiring a committed row if its linear dependence uses any tentative row!
                    can_retire = true;
                    const GF* t_row = T + static_cast<size_t>(r) * m_sz;
                    for (uint32_t j = t_lo[r]; j < t_hi[r]; ++j) {
                        if (t_row[j] != 0u && eqs[comp_eqs[j].eq_idx].tentative != 0u) {
                            can_retire = false;
                            break;
                        }
                    }
                }
                if (can_retire) {
                    retire_equation(dep_eq);
                    retired_any = true;
                }
            }
        }

        if (num_singletons > 0u) {
            const uint32_t wave_start = num_newly_recovered;
            for (uint32_t s = 0u; s < num_singletons; ++s) {
                mark_slot_known(solved_seqs[s]);
                ++stats.packets_recovered;
                if (num_newly_recovered < ring_cap) {
                    newly_recovered[num_newly_recovered++] = solved_seqs[s];
                }
            }
            const uint32_t wave_cnt = num_newly_recovered - wave_start;
            if (active_tx != nullptr && wave_cnt > 0u) {
                active_tx->push(TxOp{TxOpKind::CancelWave, wave_start, wave_cnt, 0u, 0u, 0u});
            }
            const Status cst =
                cancel_batch_known_from_equations<GF>(solved_seqs, num_singletons, deg1_q, parallel_for);
            if (!is_ok(cst)) {
                return cst;
            }
            made_progress = true;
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
                                       bool& made_progress,
                                       bool& retired_any,
                                       Workspace& scratch,
                                       ParallelForFn parallel_for) noexcept {
        made_progress = false;
        retired_any = false;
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
        GF* S = scratch.alloc_zeroed<GF>(m2_sz * k2_sz);
        GF* row_diffs = scratch.alloc<GF>(k2);
        GF* row_invs = scratch.alloc<GF>(k2);
        if (hit_diff == nullptr || col_hits == nullptr || g_cols == nullptr || is_c1 == nullptr ||
            c1_col == nullptr || c2_col == nullptr || touched_c1 == nullptr || y1 == nullptr ||
            x1 == nullptr || y2 == nullptr || u_scale == nullptr || col_scale == nullptr ||
            v_scale == nullptr || S == nullptr || row_diffs == nullptr || row_invs == nullptr) {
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
            GF* s_row = S + static_cast<size_t>(r) * k2_sz;
            for (uint32_t t = 0u; t < span; ++t) {
                s_row[j_lo + t] = row_invs[t];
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
                            GF* s_row = S + static_cast<size_t>(r) * k2_sz + j0;
                            for (uint32_t ti = 0u; ti < ni; ++ti) {
                                const GF wv = wr[ti];
                                if (wv == 0u) {
                                    continue;
                                }
                                const GF* m_row = tile_b + static_cast<size_t>(ti) * nj;
                                for (uint32_t j = 0u; j < nj; ++j) {
                                    const GF mv = m_row[j];
                                    if (mv != 0u) {
                                        s_row[j] =
                                            FieldOps<GF>::add(s_row[j], FieldOps<GF>::mul(wv, mv));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Phase 2: Allocate T_2 + RREF metadata + RHS tiles (never overlaps tree_scope!).
        GF* T2 = scratch.alloc_zeroed<GF>(m2_sz * m2_sz);
        uint32_t* row_lo = scratch.alloc<uint32_t>(m2);
        uint32_t* row_hi = scratch.alloc<uint32_t>(m2);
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
        if (T2 == nullptr || row_lo == nullptr || row_hi == nullptr || t_lo == nullptr ||
            t_hi == nullptr || orig_eq == nullptr || piv_col == nullptr ||
            singleton_rows == nullptr || solved_seqs == nullptr || w_vec == nullptr ||
            tile_a == nullptr || tile_b == nullptr || tile_c == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        for (uint32_t r = 0u; r < m2; ++r) {
            const GF* s_row = S + static_cast<size_t>(r) * k2_sz;
            uint32_t lo = 0u;
            while (lo < k2 && s_row[lo] == 0u) {
                ++lo;
            }
            uint32_t hi = k2;
            while (hi > lo && s_row[hi - 1u] == 0u) {
                --hi;
            }
            row_lo[r] = lo;
            row_hi[r] = hi;
            T2[static_cast<size_t>(r) * m2_sz + r] = GF{1u};
            t_lo[r] = r;
            t_hi[r] = r + 1u;
            orig_eq[r] = r2_descs[r].eq_idx;
            piv_col[r] = kInvalidCoord;
        }

        // Exact RREF on [S | T_2].
        const uint32_t rank =
            gauss_jordan_rref_core<GF>(S, T2, m2, k2, row_lo, row_hi, t_lo, t_hi, orig_eq, piv_col);

        const uint32_t full_possible = (m2 < k2) ? m2 : k2;
        if (rank < full_possible) {
            ++stats.singular_holds;
        }

        const KernelTable& kt = get_kernels();

        // Helper: apply exact multi-block Schur RHS combination for `n_rows` weight vectors
        // `t_row_ptrs[0..n_rows-1]` (each length `m2`) into `dst_ptrs[q][0..n_rows-1]` via
        // 64x64 tiled SIMD matmul over R_2 and all R_1^{(b)}!
        auto apply_schur_rhs_ptrs = [&](const GF* const* t_row_ptrs,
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
                        src_ptrs[q][j] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
                    }
                }
                ConstPlaneRows src_rows =
                    (FieldOps<GF>::kPlanes == 2u)
                        ? make_const_plane_rows2(src_ptrs[0], src_ptrs[1])
                        : make_const_plane_rows4(src_ptrs[0], src_ptrs[1], src_ptrs[2], src_ptrs[3]);
                for (uint32_t s = 0u; s < n_rows; ++s) {
                    std::memcpy(tile_c + static_cast<size_t>(s) * nj,
                                t_row_ptrs[s] + j0,
                                nj * sizeof(GF));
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
                            const GF tv = t_row_ptrs[s][r];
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
                                src_ptrs[q][a] =
                                    eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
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

        // 5. Verify consistency of any dependent rows in batched tiles BEFORE publishing recoveries!
        if (rank < m2) {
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
            const GF* dep_ptrs[kCauchyTileSize];
            for (uint32_t r0 = rank; r0 < m2; r0 += chk_batch) {
                const uint32_t nr = (m2 - r0 < chk_batch) ? (m2 - r0) : chk_batch;
                for (uint32_t s = 0u; s < nr; ++s) {
                    dep_ptrs[s] = T2 + static_cast<size_t>(r0 + s) * m2_sz;
                }
                apply_schur_rhs_ptrs(dep_ptrs, nr, chk_dst, false);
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
            if (row_lo[r] == pc && row_hi[r] == pc + 1u) {
                singleton_rows[num_solved] = r;
                solved_seqs[num_solved] = u_seqs[c2_col[pc]];
                ++num_solved;
            }
        }

        if (num_solved > 0u) {
            uint8_t* dst_ptrs[4][kCauchyTileSize]{};
            const GF* row_ptrs[kCauchyTileSize];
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
                    row_ptrs[s] = T2 + static_cast<size_t>(singleton_rows[s0 + s]) * m2_sz;
                }
                apply_schur_rhs_ptrs(row_ptrs, ns, dst_ptrs, false);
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
                                const GF sv = S[static_cast<size_t>(r) * k2_sz + j];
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
                                src_ptrs[q][a] =
                                    eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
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
                        const GF* t_row = T2 + static_cast<size_t>(r) * m2_sz;
                        for (uint32_t j = t_lo[r]; j < t_hi[r]; ++j) {
                            if (t_row[j] != 0u) {
                                w_vec[j] = FieldOps<GF>::add(w_vec[j], FieldOps<GF>::mul(ap, t_row[j]));
                            }
                        }
                    }
                    const GF* w_ptr[1] = {w_vec};
                    apply_schur_rhs_ptrs(w_ptr, 1u, dst_single, /*accum_initial=*/true);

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

        // P1 #2: Defer retiring any committed R_2 row whose linear dependence relies on a
        // tentative R_1 or R_2 row so a disjoint error in the same batch cannot lose committed rank!
        if (rank < m2) {
            bool r1_has_tentative = false;
            for (uint32_t a = 0u; a < D_total; ++a) {
                if (eqs[r1_eqs[a]].tentative != 0u) {
                    r1_has_tentative = true;
                    break;
                }
            }
            for (uint32_t r = rank; r < m2; ++r) {
                const uint32_t dep_eq = orig_eq[r];
                bool can_retire = (eqs[dep_eq].tentative != 0u);
                if (!can_retire && !r1_has_tentative) {
                    can_retire = true;
                    const GF* t_row = T2 + static_cast<size_t>(r) * m2_sz;
                    for (uint32_t j = t_lo[r]; j < t_hi[r]; ++j) {
                        if (t_row[j] != 0u && eqs[r2_descs[j].eq_idx].tentative != 0u) {
                            can_retire = false;
                            break;
                        }
                    }
                }
                if (can_retire) {
                    retire_equation(dep_eq);
                    retired_any = true;
                }
            }
        }

        if (num_solved > 0u) {
            const uint32_t wave_start = num_newly_recovered;
            for (uint32_t s = 0u; s < num_solved; ++s) {
                mark_slot_known(solved_seqs[s]);
                ++stats.packets_recovered;
                if (num_newly_recovered < ring_cap) {
                    newly_recovered[num_newly_recovered++] = solved_seqs[s];
                }
            }
            const uint32_t wave_cnt = num_newly_recovered - wave_start;
            if (active_tx != nullptr && wave_cnt > 0u) {
                active_tx->push(TxOp{TxOpKind::CancelWave, wave_start, wave_cnt, 0u, 0u, 0u});
            }
            const Status cst =
                cancel_batch_known_from_equations<GF>(solved_seqs, num_solved, deg1_q, parallel_for);
            if (!is_ok(cst)) {
                return cst;
            }
            made_progress = true;
        }
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Stage 3 Master Loop:
    //   3a Degree-1 -> O(m) Dedup + Same-Coord Difference Peeling ->
    //   3b Closed Dense Cauchy -> 3c Staircase RREF + Interior Hall + Schur Cauchy
    // ------------------------------------------------------------------------

    template <typename GF>
    Status run_stage3(Deg1Queue& deg1_q,
                      uint64_t* newly_recovered,
                      uint32_t& num_newly_recovered,
                      Workspace& scratch,
                      ParallelForFn parallel_for) noexcept {
        const KernelTable& kt = get_kernels();

        for (;;) {
            // 1. Always exhaust O(S) degree-1 peeling cascade first!
            {
                const Status pst = run_deg1_peeling<GF>(
                    deg1_q, newly_recovered, num_newly_recovered, scratch, parallel_for);
                if (!is_ok(pst)) {
                    return pst;
                }
            }

            if (num_active < 2u) {
                return Status::Ok;
            }

            Workspace::Scope s3_scope(scratch);
            uint64_t* U_all = scratch.alloc<uint64_t>(ring_cap);
            EqDesc* eq_descs = scratch.alloc<EqDesc>(num_active);
            uint32_t* chosen_eqs = scratch.alloc<uint32_t>(ring_cap);
            if (U_all == nullptr || eq_descs == nullptr || chosen_eqs == nullptr) {
                return Status::WorkspaceTooSmall;
            }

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
            const uint32_t total_unk = collect_unknowns_in_range(u_min, u_max, U_all, ring_cap);
            if (total_unk == 0u) {
                return Status::Ok;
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
                return Status::Ok;
            }

            // 1b. O(m log m) exact duplicate pruning & same-coord endpoint difference peeling!
            //     Preserves immutability of committed (tentative == 0) rows against tentative rows!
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
                    if (cur.x_elem == prev.x_elem && cur.col_lo == prev.col_lo) {
                        if (cur.col_hi == prev.col_hi) {
                            // Exact duplicate Cauchy row: verify consistency & retire!
                            if (!are_eq_residuals_equal(prev.eq_idx, cur.eq_idx)) {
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
                        if (eqs[cur.eq_idx].tentative != 0u || eqs[prev.eq_idx].tentative == 0u) {
                            const bool both_committed = (eqs[cur.eq_idx].tentative == 0u);
                            if (both_committed && active_tx != nullptr &&
                                active_tx->xor_ops >= active_tx->max_xor_ops) {
                                eq_descs[write_idx++] = cur;
                                continue;
                            }
                            Equation& ec = eqs[cur.eq_idx];
                            if (both_committed && active_tx != nullptr) {
                                ++active_tx->xor_ops;
                                active_tx->push(TxOp{TxOpKind::XorCommitted,
                                                     cur.eq_idx,
                                                     prev.eq_idx,
                                                     ec.deg,
                                                     ec.win_start,
                                                     ec.win_end});
                            }
                            const size_t off_dst = static_cast<size_t>(cur.eq_idx) * plane_stride;
                            const size_t off_src = static_cast<size_t>(prev.eq_idx) * plane_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                kt.xor_buf(eq_planes[q] + off_dst, eq_planes[q] + off_src, l_bytes);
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
                        } else if ((cur.col_hi - prev.col_hi) < (prev.col_hi - prev.col_lo)) {
                            // cur is committed, prev is tentative: XOR into tentative prev instead!
                            const size_t off_dst = static_cast<size_t>(prev.eq_idx) * plane_stride;
                            const size_t off_src = static_cast<size_t>(cur.eq_idx) * plane_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                kt.xor_buf(eq_planes[q] + off_dst, eq_planes[q] + off_src, l_bytes);
                            }
                            Equation& ep = eqs[prev.eq_idx];
                            const uint64_t old_we = ep.win_end;
                            ep.win_start = U_all[prev.col_hi];
                            ep.win_end = U_all[cur.col_hi - 1u] + 1u;
                            if (old_we >= max_active_win_end && ep.win_end < old_we) {
                                max_active_win_end_dirty = true;
                            }
                            ep.deg = cur.col_hi - prev.col_hi;
                            if (ep.deg == 1u) {
                                deg1_q.push(prev.eq_idx, eqs);
                            }
                            shrunk_any = true;
                            break;
                        }
                    }
                }
                eq_descs[write_idx++] = cur;
            }
            if (shrunk_any) {
                continue;  // Restart to peel any newly created deg-1 rows & re-dedup!
            }
            desc_count = write_idx;

            if (desc_count >= 2u) {
                // Also check same (x_elem, col_hi) with different col_lo!
                std::sort(eq_descs, eq_descs + desc_count, [](const EqDesc& a, const EqDesc& b) noexcept {
                    if (a.x_elem != b.x_elem) return a.x_elem < b.x_elem;
                    if (a.col_hi != b.col_hi) return a.col_hi < b.col_hi;
                    return a.col_lo > b.col_lo;  // narrowest (largest col_lo) first
                });
                for (uint32_t i = 1u; i < desc_count; ++i) {
                    const EqDesc& prev = eq_descs[i - 1u];
                    EqDesc& cur = eq_descs[i];
                    if (cur.x_elem == prev.x_elem && cur.col_hi == prev.col_hi &&
                        cur.col_lo < prev.col_lo) {
                        if (eqs[cur.eq_idx].tentative != 0u || eqs[prev.eq_idx].tentative == 0u) {
                            const bool both_committed = (eqs[cur.eq_idx].tentative == 0u);
                            if (both_committed && active_tx != nullptr &&
                                active_tx->xor_ops >= active_tx->max_xor_ops) {
                                continue;
                            }
                            Equation& ec = eqs[cur.eq_idx];
                            if (both_committed && active_tx != nullptr) {
                                ++active_tx->xor_ops;
                                active_tx->push(TxOp{TxOpKind::XorCommitted,
                                                     cur.eq_idx,
                                                     prev.eq_idx,
                                                     ec.deg,
                                                     ec.win_start,
                                                     ec.win_end});
                            }
                            const size_t off_dst = static_cast<size_t>(cur.eq_idx) * plane_stride;
                            const size_t off_src = static_cast<size_t>(prev.eq_idx) * plane_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                kt.xor_buf(eq_planes[q] + off_dst, eq_planes[q] + off_src, l_bytes);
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
                        } else if ((prev.col_lo - cur.col_lo) < (prev.col_hi - prev.col_lo)) {
                            const size_t off_dst = static_cast<size_t>(prev.eq_idx) * plane_stride;
                            const size_t off_src = static_cast<size_t>(cur.eq_idx) * plane_stride;
                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                kt.xor_buf(eq_planes[q] + off_dst, eq_planes[q] + off_src, l_bytes);
                            }
                            Equation& ep = eqs[prev.eq_idx];
                            const uint64_t old_we = ep.win_end;
                            ep.win_start = U_all[cur.col_lo];
                            ep.win_end = U_all[prev.col_lo - 1u] + 1u;
                            if (old_we >= max_active_win_end && ep.win_end < old_we) {
                                max_active_win_end_dirty = true;
                            }
                            ep.deg = prev.col_lo - cur.col_lo;
                            if (ep.deg == 1u) {
                                deg1_q.push(prev.eq_idx, eqs);
                            }
                            shrunk_any = true;
                            break;
                        }
                    }
                }
            }

            if (shrunk_any) {
                continue;  // Restart to peel any newly created deg-1 rows & re-dedup!
            }
            if (desc_count < 2u) {
                return Status::Ok;
            }

            // Sort by (col_lo, col_hi, x_elem) for connected components & dense-block detection.
            std::sort(eq_descs, eq_descs + desc_count, [](const EqDesc& a, const EqDesc& b) noexcept {
                if (a.col_lo != b.col_lo) return a.col_lo < b.col_lo;
                if (a.col_hi != b.col_hi) return a.col_hi < b.col_hi;
                return a.x_elem < b.x_elem;
            });

            bool any_progress = false;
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
                //    Because tentative connected components run inside a reversible ComponentTx,
                //    fast sub-block solves execute at full speed and roll back bit-exact on any
                //    downstream contradiction or padding failure!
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
                        // Verify padding & ALL surplus covering equations becoming deg-0
                        // BEFORE retiring chosen_eqs or committing tags/stats/notifications!
                        for (uint32_t a = 0u; a < k; ++a) {
                            eqs[chosen_eqs[a]].tmp_mark = 1u;
                        }
                        const Status vst = verify_candidates_before_commit<GF>(
                            U_all + g_lo, k, scratch, parallel_for);
                        for (uint32_t a = 0u; a < k; ++a) {
                            eqs[chosen_eqs[a]].tmp_mark = 0u;
                        }
                        if (!is_ok(vst)) {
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
                            if (num_newly_recovered < ring_cap) {
                                newly_recovered[num_newly_recovered++] = seq;
                            }
                        }
                        const uint32_t wave_cnt = num_newly_recovered - wave_start;
                        if (active_tx != nullptr && wave_cnt > 0u) {
                            active_tx->push(TxOp{TxOpKind::CancelWave, wave_start, wave_cnt, 0u, 0u, 0u});
                        }
                        const Status cst =
                            cancel_batch_known_from_equations<GF>(U_all + g_lo, k, deg1_q, parallel_for);
                        if (!is_ok(cst)) {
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
                    continue;
                }

                // 4. General Path 3c: Staggered / 0-Masked Staircase Solver!
                if (E <= rref_limit && m <= max_m_rref) {
                    bool prog = false;
                    bool retired = false;
                    const Status st = run_staircase_rref<GF>(U_all + comp_col_lo,
                                                             E,
                                                             eq_descs + comp_eq_begin,
                                                             m,
                                                             comp_col_lo,
                                                             deg1_q,
                                                             newly_recovered,
                                                             num_newly_recovered,
                                                             prog,
                                                             retired,
                                                             scratch,
                                                             parallel_for);
                    if (!is_ok(st)) {
                        return st;
                    }
                    if (prog) {
                        any_progress = true;
                        break;
                    }
                } else if (E <= rref_limit) {
                    bool prog = false;
                    bool retired = false;
                    const Status st = run_staircase_rref<GF>(U_all + comp_col_lo,
                                                             E,
                                                             eq_descs + comp_eq_begin,
                                                             max_m_rref,
                                                             comp_col_lo,
                                                             deg1_q,
                                                             newly_recovered,
                                                             num_newly_recovered,
                                                             prog,
                                                             retired,
                                                             scratch,
                                                             parallel_for);
                    if (!is_ok(st)) {
                        return st;
                    }
                    if (prog || retired) {
                        any_progress = true;
                        break;
                    }
                } else {
                    // Wide staggered component (E > rref_limit):
                    //   - Hall scan: interior Hall-closed sub-intervals [c_lo, c_lo + k), 2 <= k <= rref_limit.
                    //   - Multi-block Schur: whole-component closed-form Schur reduction when E - sum D_b <= rref_limit.
                    //   All tentative components run inside `ComponentTx`, so any late contradiction
                    //   rolls back Hall, peeling, dense, and Schur waves atomically!
                    auto run_wide_hall_scan = [&]() noexcept -> Status {
                        Workspace::Scope hall_scope(scratch);
                        EqDesc* sub_eqs = scratch.alloc<EqDesc>(max_m_rref);
                        uint32_t* cnt_by_len = scratch.alloc<uint32_t>(rref_limit + 1u);
                        if (sub_eqs == nullptr || cnt_by_len == nullptr) {
                            return Status::WorkspaceTooSmall;
                        }

                        uint32_t anchor = comp_eq_begin;
                        while (anchor < comp_eq_end && !any_progress) {
                            const uint32_t c_lo = eq_descs[anchor].col_lo;
                            const uint32_t max_k = (comp_col_hi - c_lo < rref_limit)
                                                       ? (comp_col_hi - c_lo)
                                                       : rref_limit;
                            if (max_k >= 2u) {
                                std::memset(cnt_by_len,
                                            0,
                                            static_cast<size_t>(max_k + 1u) * sizeof(uint32_t));
                                for (uint32_t j = anchor; j < comp_eq_end; ++j) {
                                    if (eq_descs[j].col_lo >= c_lo + max_k) {
                                        break;
                                    }
                                    if (eqs[eq_descs[j].eq_idx].active == 0u) {
                                        continue;
                                    }
                                    if (eq_descs[j].col_hi <= c_lo + max_k) {
                                        ++cnt_by_len[eq_descs[j].col_hi - c_lo];
                                    }
                                }
                                uint32_t pref = 0u;
                                for (uint32_t k = 1u; k <= max_k; ++k) {
                                    pref += cnt_by_len[k];
                                    if (k >= 2u && pref >= k) {
                                        uint32_t sub_m = 0u;
                                        for (uint32_t j = anchor;
                                             j < comp_eq_end && sub_m < max_m_rref; ++j) {
                                            if (eq_descs[j].col_lo >= c_lo + k) {
                                                break;
                                            }
                                            if (eqs[eq_descs[j].eq_idx].active != 0u &&
                                                eq_descs[j].col_hi <= c_lo + k) {
                                                sub_eqs[sub_m++] = eq_descs[j];
                                            }
                                        }
                                        if (sub_m >= k) {
                                            bool prog = false;
                                            bool retired = false;
                                            const Status st =
                                                run_staircase_rref<GF>(U_all + c_lo,
                                                                       k,
                                                                       sub_eqs,
                                                                       sub_m,
                                                                       c_lo,
                                                                       deg1_q,
                                                                       newly_recovered,
                                                                       num_newly_recovered,
                                                                       prog,
                                                                       retired,
                                                                       scratch,
                                                                       parallel_for);
                                            if (!is_ok(st)) {
                                                return st;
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
                            while (anchor < comp_eq_end && eq_descs[anchor].col_lo == c_lo) {
                                ++anchor;
                            }
                        }
                        return Status::Ok;
                    };

                    auto run_wide_multi_schur = [&]() noexcept -> Status {
                        Workspace::Scope wide_schur_scope(scratch);
                        EqDesc* sub_eqs = scratch.alloc<EqDesc>(max_m_rref);
                        SupportGroup* groups = scratch.alloc<SupportGroup>(m);
                        uint32_t* group_order = scratch.alloc<uint32_t>(m);
                        SchurBlock* sel_blocks = scratch.alloc<SchurBlock>(m);
                        uint32_t* cover_cnt = scratch.alloc_zeroed<uint32_t>(E);
                        uint32_t* priv_cnt = scratch.alloc<uint32_t>(m);
                        uint8_t* skip_group = scratch.alloc_zeroed<uint8_t>(m);
                        uint32_t* sel_group_idx = scratch.alloc<uint32_t>(m);
                        if (sub_eqs == nullptr || groups == nullptr || group_order == nullptr ||
                            sel_blocks == nullptr || cover_cnt == nullptr || priv_cnt == nullptr ||
                            skip_group == nullptr || sel_group_idx == nullptr) {
                            return Status::WorkspaceTooSmall;
                        }

                        uint32_t num_groups = 0u;
                        uint32_t gr = comp_eq_begin;
                        while (gr < comp_eq_end) {
                            const uint32_t g_lo = eq_descs[gr].col_lo;
                            const uint32_t g_hi = eq_descs[gr].col_hi;
                            uint32_t gr_end = gr + 1u;
                            while (gr_end < comp_eq_end && eq_descs[gr_end].col_lo == g_lo &&
                                   eq_descs[gr_end].col_hi == g_hi) {
                                ++gr_end;
                            }
                            uint32_t d_cnt = 0u;
                            uint32_t comm_cnt = 0u;
                            uint32_t prev_x = kInvalidCoord;
                            for (uint32_t j = gr; j < gr_end; ++j) {
                                const uint32_t eq_idx = eq_descs[j].eq_idx;
                                if (eqs[eq_idx].active == 0u) {
                                    continue;
                                }
                                if (d_cnt == 0u || eq_descs[j].x_elem != prev_x) {
                                    ++d_cnt;
                                    if (eqs[eq_idx].tentative == 0u) {
                                        ++comm_cnt;
                                    }
                                    prev_x = eq_descs[j].x_elem;
                                }
                            }
                            if (d_cnt > 0u) {
                                groups[num_groups] = SupportGroup{gr,
                                                                  gr_end,
                                                                  g_lo - comp_col_lo,
                                                                  g_hi - comp_col_lo,
                                                                  d_cnt,
                                                                  comm_cnt};
                                group_order[num_groups] = num_groups;
                                ++num_groups;
                            }
                            gr = gr_end;
                        }

                        // Exact 2-Group Nested-Cauchy MDS Wait Theorem:
                        // If I_A subseteq I_B with |A| < |I_A| and |B| < |I_B \ I_A|, every nonzero
                        // row combination has Hamming weight >= 2 -> O(1) wait (zero false skips!).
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

                        if (!nested_mds_wait && num_groups > 0u) {
                            uint32_t num_sel = 0u;
                            uint32_t total_D = 0u;

                            auto try_select = [&](bool sort_by_slack,
                                                  const uint8_t* excluded) noexcept {
                                for (uint32_t k = 0u; k < num_groups; ++k) {
                                    group_order[k] = k;
                                }
                                std::sort(
                                    group_order,
                                    group_order + num_groups,
                                    [&](uint32_t a, uint32_t b) noexcept {
                                        const uint32_t sa = groups[a].col_hi_rel - groups[a].col_lo_rel;
                                        const uint32_t sb = groups[b].col_hi_rel - groups[b].col_lo_rel;
                                        const uint32_t da =
                                            (groups[a].distinct_cnt < sa) ? groups[a].distinct_cnt
                                                                          : (sa > 0u ? sa - 1u : 0u);
                                        const uint32_t db =
                                            (groups[b].distinct_cnt < sb) ? groups[b].distinct_cnt
                                                                          : (sb > 0u ? sb - 1u : 0u);
                                        if (sort_by_slack) {
                                            const uint32_t slack_a = (da > 0u) ? (sa - da) : ~uint32_t{0u};
                                            const uint32_t slack_b = (db > 0u) ? (sb - db) : ~uint32_t{0u};
                                            if (slack_a != slack_b) {
                                                return slack_a < slack_b;
                                            }
                                        }
                                        if (da != db) {
                                            return da > db;
                                        }
                                        if (sa != sb) {
                                            return sa < sb;  // Prefer narrower span on ties
                                        }
                                        if (groups[a].committed_cnt != groups[b].committed_cnt) {
                                            return groups[a].committed_cnt > groups[b].committed_cnt;
                                        }
                                        return groups[a].col_lo_rel < groups[b].col_lo_rel;
                                    });

                                std::memset(cover_cnt, 0, static_cast<size_t>(E) * sizeof(uint32_t));
                                num_sel = 0u;
                                total_D = 0u;

                                for (uint32_t oi = 0u; oi < num_groups; ++oi) {
                                    const uint32_t gi = group_order[oi];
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
                                    // P0 #2: Allow capping candidate D to its available private columns
                                    // AND shrinking overlapping existing blocks' D_b down to their
                                    // remaining private counts (moving surplus rows to R_2) whenever
                                    // adding `g` strictly increases total private rank `total_D`!
                                    const uint32_t new_d =
                                        (cand_d_max < cand_priv) ? cand_d_max : cand_priv;
                                    if (new_d == 0u) {
                                        continue;
                                    }
                                    const bool need_more = (num_sel == 0u) ||
                                                           (E - total_D > rref_limit) ||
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
                            try_select(false, nullptr);
                            // Attempt 2: smallest slack (span - D) first (skips enclosing groups!).
                            if (num_sel == 0u || E <= total_D || (E - total_D) > rref_limit) {
                                try_select(true, nullptr);
                            }
                            // Attempt 3: iteratively exclude widest blocking selected group!
                            const uint32_t max_retries =
                                (num_groups < 16u) ? num_groups : 16u;
                            for (uint32_t retry = 0u;
                                 retry < max_retries &&
                                 (num_sel == 0u || E <= total_D || (E - total_D) > rref_limit);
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
                                try_select(false, skip_group);
                                if (num_sel == 0u || E <= total_D || (E - total_D) > rref_limit) {
                                    try_select(true, skip_group);
                                }
                            }

                            if (num_sel >= 1u && total_D >= 1u && E > total_D &&
                                (E - total_D) <= rref_limit) {
                                uint32_t cursor = 0u;
                                for (uint32_t b = 0u; b < num_sel; ++b) {
                                    const SupportGroup& g = groups[sel_group_idx[b]];
                                    sel_blocks[b].r1_off = cursor;
                                    uint32_t prev_x = kInvalidCoord;
                                    uint32_t added_d = 0u;
                                    for (uint32_t j = g.eq_begin;
                                         j < g.eq_end && added_d < sel_blocks[b].D; ++j) {
                                        const uint32_t eq_idx = eq_descs[j].eq_idx;
                                        if (eqs[eq_idx].active == 0u) {
                                            continue;
                                        }
                                        if (added_d == 0u || eq_descs[j].x_elem != prev_x) {
                                            chosen_eqs[cursor++] = eq_idx;
                                            eqs[eq_idx].tmp_mark = 1u;
                                            ++added_d;
                                            prev_x = eq_descs[j].x_elem;
                                        }
                                    }
                                    sel_blocks[b].D = added_d;
                                }
                                total_D = cursor;

                                // Prefer narrower-span residual rows first so bridge equations are
                                // always included even when enclosing rows exceed max_m_rref!
                                uint32_t sub_m2 = 0u;
                                for (uint32_t pass = 0u; pass < 2u && sub_m2 < max_m_rref; ++pass) {
                                    for (uint32_t j = comp_eq_begin;
                                         j < comp_eq_end && sub_m2 < max_m_rref; ++j) {
                                        const uint32_t eq_idx = eq_descs[j].eq_idx;
                                        if (eqs[eq_idx].active == 0u || eqs[eq_idx].tmp_mark != 0u) {
                                            continue;
                                        }
                                        const bool is_narrow =
                                            (eq_descs[j].col_hi - eq_descs[j].col_lo) <= rref_limit;
                                        if ((pass == 0u && is_narrow) || (pass == 1u && !is_narrow)) {
                                            sub_eqs[sub_m2++] = eq_descs[j];
                                        }
                                    }
                                }
                                for (uint32_t a = 0u; a < total_D; ++a) {
                                    eqs[chosen_eqs[a]].tmp_mark = 0u;
                                }

                                if (total_D >= 1u && E > total_D && (E - total_D) <= rref_limit &&
                                    sub_m2 >= 1u) {
                                    bool prog = false;
                                    bool retired = false;
                                    const Status st =
                                        run_multi_schur_cauchy_rref<GF>(U_all + comp_col_lo,
                                                                        E,
                                                                        comp_col_lo,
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

                    if (any_progress) {
                        break;
                    }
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
                                const size_t off = static_cast<size_t>(eq_idx) * plane_stride;
                                for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                    kt.xor_buf(tmp_p[q], eq_planes[q] + off, l_bytes);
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

                                    // Check EVERY fundamental cycle has exact zero residual XOR!
                                    eid = 0u;
                                    for (uint32_t k = 0u; k < g_cnt; ++k) {
                                        const EqDesc& d = eq_descs[g0 + k];
                                        if (eqs[d.eq_idx].active == 0u) {
                                            continue;
                                        }
                                        if (is_tree[eid] == 0u) {
                                            const size_t off =
                                                static_cast<size_t>(d.eq_idx) * plane_stride;
                                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                                std::memcpy(tmp_p[q], eq_planes[q] + off, l_bytes);
                                            }
                                            xor_tree_path(edge_u[eid], edge_v[eid]);
                                            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                                                if (!is_buffer_zero(tmp_p[q], l_bytes)) {
                                                    return Status::InvalidArgument;
                                                }
                                            }
                                        }
                                        ++eid;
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
                        return vst;
                    }
                    mark_slot_known(cycle_seq);
                    ++stats.stage3_deg1_peels;
                    ++stats.packets_recovered;
                    const uint32_t wave_start = num_newly_recovered;
                    if (num_newly_recovered < ring_cap) {
                        newly_recovered[num_newly_recovered++] = cycle_seq;
                    }
                    const uint32_t wave_cnt = num_newly_recovered - wave_start;
                    if (active_tx != nullptr && wave_cnt > 0u) {
                        active_tx->push(TxOp{TxOpKind::CancelWave, wave_start, wave_cnt, 0u, 0u, 0u});
                    }
                    const Status cst = cancel_single_known_from_equations<GF>(cycle_seq, deg1_q);
                    if (!is_ok(cst)) {
                        return cst;
                    }
                    continue;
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
                                    uint32_t* comp_eq_order,
                                    uint32_t* comp_ends,
                                    uint32_t* other_active,
                                    uint8_t* was_committed,
                                    TxOp* tx_log_buf,
                                    uint32_t tx_log_cap,
                                    bool& committed_any_recovery,
                                    bool& skipped_committed_comp,
                                    uint64_t retiring_min_seq,
                                    Workspace& scratch,
                                    ParallelForFn parallel_for) noexcept {
        skipped_committed_comp = false;
        if (num_active == 0u) {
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
            const Status st =
                run_stage3<GF>(deg1_q, newly_recovered, num_newly_recovered, scratch, parallel_for);
            if (num_newly_recovered > before) {
                committed_any_recovery = true;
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
            Workspace::Scope part_scope(scratch);
            uint64_t* U_part = scratch.alloc<uint64_t>(ring_cap);
            EqDesc* descs = scratch.alloc<EqDesc>(num_active);
            if (U_part == nullptr || descs == nullptr) {
                return Status::WorkspaceTooSmall;
            }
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
            const uint32_t total_unk = collect_unknowns_in_range(u_min, u_max, U_part, ring_cap);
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
                    if (!is_eq_residual_zero(eq_idx)) {
                        return Status::InvalidArgument;
                    }
                    retire_equation(eq_idx);
                    continue;
                }
                descs[d_cnt++] = EqDesc{eq_idx, clo, chi, e.x_elem};
                ++i;
            }
            if (d_cnt == 0u) {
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
                eqs[eq_idx].tmp_mark = 1u;
                was_committed[k] = (eqs[eq_idx].tentative == 0u) ? 1u : 0u;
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
            ComponentTx tx{tx_log_buf, 0u, tx_log_cap, 0u, max_eqs};
            active_tx = &tx;
            const Status st =
                run_stage3<GF>(deg1_q, newly_recovered, num_newly_recovered, scratch, parallel_for);
            deg1_q.clear(eqs);
            active_tx = nullptr;

            if (is_ok(st)) {
                // Commit deferred free_stack pushes for committed equations retired in this component.
                for (uint32_t op_i = 0u; op_i < tx.len; ++op_i) {
                    if (tx.ops[op_i].kind == TxOpKind::Retire) {
                        const uint32_t r_idx = tx.ops[op_i].a;
                        eqs[r_idx].tentative = 0u;
                        eqs[r_idx].ev_clamped = 0u;
                        free_stack[num_free++] = r_idx;
                    }
                }
                const bool recovered_here = (num_newly_recovered > tx_rec_start);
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
            } else {
                // Exact reverse-chronological rollback of this connected component!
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
                            if (was_committed[k] == 0u) {
                                continue;
                            }
                            const uint32_t eq_idx = comp_eq_order[c_begin + k];
                            if (eqs[eq_idx].active != 0u) {
                                uncancel_wave_from_eq<GF>(
                                    eq_idx, newly_recovered + op.a, op.b, parallel_for);
                            }
                        }
                    } else if (op.kind == TxOpKind::XorCommitted) {
                        const size_t off_dst = static_cast<size_t>(op.a) * plane_stride;
                        const size_t off_src = static_cast<size_t>(op.b) * plane_stride;
                        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                            kt.xor_buf(eq_planes[q] + off_dst, eq_planes[q] + off_src, l_bytes);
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
                        eqs[eq_idx].tmp_mark = 0u;
                        free_stack[num_free++] = eq_idx;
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
                    eqs[eq_idx].active_pos = num_active;
                    active_list[num_active++] = eq_idx;
                }
                stats = saved_stats;
                refresh_max_active_win_end();
                invalidate_stage3_fast_state();
                invalidate_chunk_caches();
                return st;
            }
            c_begin = c_end;
        }
        refresh_max_active_win_end();
        return Status::Ok;
    }

    // ------------------------------------------------------------------------
    // Unified Typed Ingestion Pipelines (GF16 / GF32)
    // ------------------------------------------------------------------------

    [[nodiscard]] bool matches_retained_source(uint64_t seq, const uint8_t* data) const noexcept {
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        const size_t slot_off = static_cast<size_t>(slot) * plane_stride;
        for (uint32_t q = 0u; q < q_count; ++q) {
            const size_t offset = static_cast<size_t>(q) * l_bytes;
            if (offset >= cfg.packet_bytes) {
                break;
            }
            const size_t rem = cfg.packet_bytes - offset;
            const size_t cmp_len = (rem < l_bytes) ? rem : l_bytes;
            if (cmp_len > 0u && std::memcmp(data + offset, src_planes[q] + slot_off, cmp_len) != 0) {
                return false;
            }
        }
        return true;
    }

    template <typename GF>
    Status ingest_source_typed(uint64_t seq,
                               const uint8_t* data,
                               Workspace& scratch,
                               ParallelForFn parallel_for) noexcept {
        if (has_horizon && seq < min_retained_seq) {
            return Status::Ok;
        }
        if (is_known(seq)) {
            return matches_retained_source(seq, data) ? Status::Ok : Status::InvalidArgument;
        }

        // Fast zero-scratch path when no active unresolved equations exist OR Stage 3 is quiescent
        // and `seq` sits strictly beyond every active equation window without retiring any equation!
        if (num_active > 0u && stage3_quiescent && max_active_win_end_dirty) {
            refresh_max_active_win_end();
        }
        const bool fast_no_touch =
            (num_active == 0u) ||
            (stage3_quiescent && seq >= max_active_win_end &&
             !horizon_advance_would_retire_active(seq));
        if (fast_no_touch) {
            advance_horizon(seq);
            if (is_known(seq)) {
                return matches_retained_source(seq, data) ? Status::Ok : Status::InvalidArgument;
            }
            const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
            uint8_t* dst_p[4]{};
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                dst_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
            }
            stream_pack_source_to_planes(data, cfg.packet_bytes, cfg.parity_field, dst_p, plane_stride);
            mark_slot_known(seq);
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

        Workspace::Scope call_scope(scratch);
        uint64_t* newly_recovered = scratch.alloc<uint64_t>(ring_cap);
        uint32_t* deg1_buf = scratch.alloc<uint32_t>(max_eqs);
        if (newly_recovered == nullptr || deg1_buf == nullptr) {
            return Status::WorkspaceTooSmall;
        }
        Deg1Queue deg1_q{deg1_buf, max_eqs, 0u, 0u};
        uint32_t num_newly_recovered = 0u;

        // Pre-eviction Stage 3 drain + flush whenever source-driven horizon advancement would
        // retire any live pending equations (P1 #3)!
        if (horizon_advance_would_retire_active(seq)) {
            const Status dst =
                run_stage3<GF>(deg1_q, newly_recovered, num_newly_recovered, scratch, parallel_for);
            deg1_q.clear(eqs);
            flush_newly_recovered(newly_recovered, num_newly_recovered);
            if (!is_ok(dst)) {
                invalidate_stage3_fast_state();
                return dst;
            }
            stage3_quiescent = true;
            try_reestablish_pure_mds_after_full_stage3();
        }

        // Commit source packet atomically with immediate cancellation into active equations.
        advance_horizon(seq);
        if (is_known(seq)) {
            return matches_retained_source(seq, data) ? Status::Ok : Status::InvalidArgument;
        }
        const uint32_t slot = static_cast<uint32_t>(seq & ring_mask);
        uint8_t* dst_p[4]{};
        for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
            dst_p[q] = src_planes[q] + static_cast<size_t>(slot) * plane_stride;
        }
        stream_pack_source_to_planes(data, cfg.packet_bytes, cfg.parity_field, dst_p, plane_stride);
        mark_slot_known(seq);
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
        if (!touched_any && was_quiescent) {
            return Status::Ok;
        }

        const Status st = run_stage3<GF>(deg1_q, newly_recovered, num_newly_recovered, scratch, parallel_for);
        deg1_q.clear(eqs);
        // Always flush committed recoveries in causal order even if a later stage hit an error!
        flush_newly_recovered(newly_recovered, num_newly_recovered);
        if (is_ok(st)) {
            stage3_quiescent = true;
            if (num_active == 0u) {
                max_active_win_end = 0u;
                max_active_win_end_dirty = false;
                pure_mds_valid = false;
            } else {
                try_reestablish_pure_mds_after_full_stage3();
            }
        } else {
            invalidate_stage3_fast_state();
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
        if (hdr.win_end_exclusive < hdr.win_start) {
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
        const uint32_t tx_log_cap = (max_eqs * 2u) + ring_cap;

        Workspace::Scope call_scope(scratch);
        uint64_t* newly_recovered = scratch.alloc<uint64_t>(ring_cap);
        uint32_t* deg1_buf = scratch.alloc<uint32_t>(max_eqs);
        uint32_t* tx_comp_order = scratch.alloc<uint32_t>(max_eqs);
        uint32_t* tx_comp_ends = scratch.alloc<uint32_t>(max_eqs);
        uint32_t* tx_other_active = scratch.alloc<uint32_t>(max_eqs);
        uint8_t* tx_was_committed = scratch.alloc<uint8_t>(max_eqs);
        TxOp* tx_log_buf = scratch.alloc<TxOp>(tx_log_cap);

        EvictionTx ev_tx{};
        ev_tx.max_backups = chk_batch;

        if (newly_recovered == nullptr || deg1_buf == nullptr || tx_comp_order == nullptr ||
            tx_comp_ends == nullptr || tx_other_active == nullptr ||
            tx_was_committed == nullptr || tx_log_buf == nullptr) {
            return Status::WorkspaceTooSmall;
        }

        // D3c: Allocate heavy EvictionTx backup planes LAZILY only when an evicting horizon jump
        // actually occurs (zero pointer-bump / page-touch overhead on non-evicting calls!).
        auto ensure_ev_tx_buffers = [&]() noexcept -> bool {
            if (ev_tx.saved_known_bits != nullptr) {
                return true;
            }
            ev_tx.saved_known_bits = scratch.alloc<uint64_t>(known_words);
            ev_tx.evicted_eqs = scratch.alloc<uint32_t>(max_eqs);
            ev_tx.clamped_eqs = scratch.alloc<ClampedEq>(max_eqs);
            ev_tx.slot_backup_idx = scratch.alloc<uint32_t>(chk_batch);
            ev_tx.reused_eqs = scratch.alloc<ReusedEqBackup>(chk_batch);
            const size_t backup_plane_bytes = static_cast<size_t>(chk_batch) * plane_stride;
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                ev_tx.slot_backup_planes[q] =
                    scratch.alloc<uint8_t>(backup_plane_bytes, kWorkspaceAlignment);
                ev_tx.reused_eq_planes[q] =
                    scratch.alloc<uint8_t>(backup_plane_bytes, kWorkspaceAlignment);
            }
            if (ev_tx.saved_known_bits == nullptr || ev_tx.evicted_eqs == nullptr ||
                ev_tx.clamped_eqs == nullptr || ev_tx.slot_backup_idx == nullptr ||
                ev_tx.reused_eqs == nullptr || ev_tx.slot_backup_planes[0] == nullptr ||
                ev_tx.reused_eq_planes[0] == nullptr ||
                (FieldOps<GF>::kPlanes >= 2u &&
                 (ev_tx.slot_backup_planes[1] == nullptr || ev_tx.reused_eq_planes[1] == nullptr)) ||
                (FieldOps<GF>::kPlanes == 4u &&
                 (ev_tx.slot_backup_planes[2] == nullptr || ev_tx.reused_eq_planes[2] == nullptr ||
                  ev_tx.slot_backup_planes[3] == nullptr || ev_tx.reused_eq_planes[3] == nullptr))) {
                ev_tx.saved_known_bits = nullptr;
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

        Deg1Queue deg1_q{deg1_buf, max_eqs, 0u, 0u};
        uint32_t num_newly_recovered = 0u;
        bool chunk_had_committed_recovery = false;

        auto drain_stage3_and_emit = [&](bool& out_skipped_committed,
                                         uint64_t retiring_min_seq = 0u) noexcept -> Status {
            const Status st = run_stage3_transactional<GF>(deg1_q,
                                                           newly_recovered,
                                                           num_newly_recovered,
                                                           tx_comp_order,
                                                           tx_comp_ends,
                                                           tx_other_active,
                                                           tx_was_committed,
                                                           tx_log_buf,
                                                           tx_log_cap,
                                                           chunk_had_committed_recovery,
                                                           out_skipped_committed,
                                                           retiring_min_seq,
                                                           scratch,
                                                           parallel_for);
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
            const size_t dup_off = static_cast<size_t>(dup_idx) * plane_stride;
            for (uint32_t q = 0u; q < FieldOps<GF>::kPlanes; ++q) {
                if (std::memcmp(tmp_p[q], eq_planes[q] + dup_off, l_bytes) != 0) {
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
                invalidate_stage3_fast_state();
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
                    bool skipped_committed = false;
                    const Status dst = drain_stage3_and_emit(skipped_committed);
                    if (is_ok(dst) && chunk_had_committed_recovery) {
                        commit_chunk_admitted();
                        stage3_quiescent =
                            (num_active == 0u) || pre_quiescent || !skipped_committed;
                        if (stage3_quiescent) {
                            try_reestablish_pure_mds_after_full_stage3();
                        } else {
                            pure_mds_valid = false;
                        }
                    } else {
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
                if ((!ev_tx.active && (retires_active || (needs_ev_tx && num_chunk_admitted > 0u))) ||
                    (ev_tx.active && retires_active) ||
                    (pool_full_now && num_chunk_admitted > 0u && advances_horizon)) {
                    const bool pre_quiescent = stage3_quiescent;
                    const uint64_t retiring_min =
                        (retires_active && !pre_quiescent) ? cand_new_min : 0u;
                    bool skipped_committed = false;
                    const Status dst = drain_stage3_and_emit(skipped_committed, retiring_min);
                    if (!is_ok(dst)) {
                        rollback_chunk_admitted();
                        return dst;
                    }
                    commit_chunk_admitted();
                    stage3_quiescent = (num_active == 0u) || pre_quiescent || !skipped_committed;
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

                // Pre-allocation duplicate check: verify_duplicate_repair unwinds dup_scope BEFORE
                // any Stage 3 cleanup drain so required_scratch_bytes is never exceeded (P1 #1)!
                uint32_t dup_idx = find_duplicate_active_eq(
                    static_cast<uint32_t>(x_elem), first_unk, last_unk, unk_count);
                if (dup_idx != kInvalidCoord) {
                    const Status dst = verify_duplicate_repair(
                        hdr, repair_ptrs[a], x_elem, unk_count, coset_counts[a - i], dup_idx);
                    if (!is_ok(dst)) {
                        return flush_prefix_before_error(dst);
                    }
                    continue;
                }

                // Ensure equation pool capacity only once we know this header genuinely needs a
                // new slot (headers advancing horizon already pre-drained above; same-horizon
                // headers with admitted prefix drain here and re-verify known/duplicate state).
                if (num_free == 0u && ev_tx.avail_reusable_slots() == 0u) {
                    if (num_chunk_admitted == 0u) {
                        return flush_prefix_before_error(Status::CapacityExceeded);
                    }
                    const bool pre_quiescent = stage3_quiescent;
                    bool skipped_committed = false;
                    const Status flush_st = drain_stage3_and_emit(skipped_committed);
                    if (!is_ok(flush_st)) {
                        rollback_chunk_admitted();
                        return flush_st;
                    }
                    commit_chunk_admitted();
                    stage3_quiescent = (num_active == 0u) || pre_quiescent || !skipped_committed;
                    if (stage3_quiescent) {
                        try_reestablish_pure_mds_after_full_stage3();
                    } else {
                        pure_mds_valid = false;
                    }
                    chunk_pure_mds = true;
                    unk_count = count_unknown_in_range(hdr.win_start, hdr.win_end_exclusive);
                    if (unk_count == 0u) {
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
                        const Status dst = verify_duplicate_repair(
                            hdr, repair_ptrs[a], x_elem, unk_count, coset_counts[a - i], dup_idx);
                        if (!is_ok(dst)) {
                            return flush_prefix_before_error(dst);
                        }
                        continue;
                    }
                    if (num_free == 0u && ev_tx.avail_reusable_slots() == 0u) {
                        rollback_chunk_admitted();
                        return Status::CapacityExceeded;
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
                    eq_p[q] = eq_planes[q] + static_cast<size_t>(eq_idx) * plane_stride;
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
                if (e.deg == 1u) {
                    deg1_q.push(eq_idx, eqs);
                }
                // D3b: Maintain exact pure-Cauchy homogeneous MDS invariant (num_active < deg,
                // identical contiguous unknown interval [first_unk, last_unk], distinct x_elem).
                if (ev_tx.active) {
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
                if (pure_mds_valid && chunk_pure_mds && !ev_tx.active) {
                    // O(1) MDS Wait Bypass: pure underdetermined Cauchy block (m < E) has 0
                    // dependent rows, 0 singletons, and 0 duplicates — commit directly!
                    CHEETAH_STREAM_DECODER_DIAG_INC(kDiagPureMdsBypasses);
                    commit_chunk_admitted();
                    stage3_quiescent = true;
                } else {
                    const bool pre_quiescent = stage3_quiescent;
                    bool skipped_committed = false;
                    pure_mds_valid = false;
                    const Status st = drain_stage3_and_emit(skipped_committed);
                    if (!is_ok(st)) {
                        rollback_chunk_admitted();
                        return st;
                    }
                    commit_chunk_admitted();
                    stage3_quiescent = (num_active == 0u) || pre_quiescent || !skipped_committed;
                    if (stage3_quiescent) {
                        try_reestablish_pure_mds_after_full_stage3();
                    } else {
                        pure_mds_valid = false;
                    }
                }
            } else if (ev_tx.active) {
                commit_ev_tx(ev_tx);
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
                                             size_t& out_full_total) noexcept {
    out_stage3_total = 0u;
    out_inner_max = 0u;
    out_full_total = 0u;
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
    const uint32_t g_max = stream_effective_max_chunk_size(cfg);
    const uint32_t ring_cap = compute_ring_capacity(cfg);
    const uint32_t known_words = ring_cap / 64u;
    const uint32_t max_eqs = compute_max_active_eqs(cfg);
    const uint32_t max_s1_chunks = (cfg.window_size / g_max) + 2u;
    const uint32_t rref_lim = compute_rref_limit(cfg);
    const uint32_t max_m_rref = compute_max_m_rref(cfg);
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
    size_t stage12 = 0u;
    for (uint32_t q = 0u; q < q_count; ++q) {
        stage12 = bump_size(stage12, plane_stride);  // dup_scope / z_scope tmp_p
    }
    stage12 = bump_array<uint64_t>(stage12, ring_cap);
    stage12 = bump_array<uint64_t>(stage12, max_s1_chunks);
    stage12 = bump_array<uint64_t>(stage12, max_s1_chunks);
    stage12 = bump_array<uint64_t>(stage12, max_s1_chunks);
    const size_t coset_plane_bytes = mul_size(kStreamCosetSize, plane_stride);
    for (uint32_t q = 0u; q < q_count; ++q) {
        stage12 = bump_size(stage12, coset_plane_bytes);
    }

    size_t chunk_fft = 0u;
    const size_t gmax_plane_bytes = mul_size(g_max, plane_stride);
    for (uint32_t q = 0u; q < q_count; ++q) {
        chunk_fft = bump_size(chunk_fft, gmax_plane_bytes);
    }

    size_t direct_cauchy = 0u;
    direct_cauchy = bump_size(direct_cauchy, mul_size(ring_cap, elem_size));
    direct_cauchy = bump_size(direct_cauchy, mul_size(ring_cap, elem_size));
    for (uint32_t q = 0u; q < q_count; ++q) {
        direct_cauchy = bump_array<const uint8_t*>(direct_cauchy, ring_cap);
    }
    stage12 = add_size(stage12, (chunk_fft > direct_cauchy) ? chunk_fft : direct_cauchy);

    // Branch B: Stage 3 (deg-1 verify OR s3_scope + max(3b dense Cauchy, 3c RREF, 3c multi-block Schur)).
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

    size_t s3_rref = 0u;
    s3_rref = bump_array<EqDesc>(s3_rref, max_m_rref);
    s3_rref = bump_array<uint32_t>(s3_rref, rref_lim + 1u);
    s3_rref = bump_size(s3_rref, mul_size(mul_size(max_m_rref, rref_lim), elem_size));
    s3_rref = bump_size(s3_rref, mul_size(mul_size(max_m_rref, max_m_rref), elem_size));
    s3_rref = bump_size(s3_rref, mul_size(rref_lim, elem_size));
    s3_rref = bump_size(s3_rref, mul_size(rref_lim, elem_size));
    s3_rref = bump_size(s3_rref, mul_size(rref_lim, elem_size));
    for (int k = 0; k < 6; ++k) {
        s3_rref = bump_array<uint32_t>(s3_rref, max_m_rref);
    }
    s3_rref = bump_array<uint32_t>(s3_rref, rref_lim);  // singleton_rows
    s3_rref = bump_array<uint64_t>(s3_rref, rref_lim);  // solved_seqs
    const size_t rref_tail =
        (tile_bytes > verify_1row_bytes) ? tile_bytes : verify_1row_bytes;
    s3_rref = add_size(s3_rref, (rref_tail > chk_row_bytes) ? rref_tail : chk_row_bytes);

    // 3c-2: Multi-block closed-form Schur complement Cauchy reduction (E > rref_limit).
    size_t s3_schur = 0u;
    // wide_schur_scope allocations:
    s3_schur = bump_array<EqDesc>(s3_schur, max_m_rref);
    s3_schur = bump_array<SupportGroup>(s3_schur, max_eqs);
    s3_schur = bump_array<uint32_t>(s3_schur, max_eqs);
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
    s3_schur = bump_size(s3_schur, mul_size(mul_size(max_m_rref, rref_lim), elem_size));  // S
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
    schur_phase2 = bump_size(schur_phase2, mul_size(mul_size(max_m_rref, max_m_rref), elem_size));
    for (int k = 0; k < 6; ++k) {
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

    size_t s3_inner = (s3_dense > s3_rref) ? s3_dense : s3_rref;
    if (s3_schur > s3_inner) {
        s3_inner = s3_schur;
    }
    if (s3_cycle > s3_inner) {
        s3_inner = s3_cycle;
    }
    stage3 = add_size(stage3, s3_inner);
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
    const uint32_t g_max = stream_effective_max_chunk_size(cfg);
    const uint32_t ring_cap = compute_ring_capacity(cfg);
    const uint32_t known_words = ring_cap / 64u;
    const uint32_t max_eqs = compute_max_active_eqs(cfg);
    const uint32_t max_s1_chunks = (cfg.window_size / g_max) + 2u;
    const uint32_t cache_slots = compute_chunk_cache_slots(cfg);
    const uint32_t dtilde_slots =
        compute_dtilde_cache_slots(cfg, g_max, ring_cap, q_count, plane_stride);

    // Reserve initial 64B alignment slack so Workspace::from_external works at any byte offset [0..63].
    size_t total = kWorkspaceAlignment;
    total = bump_array<Impl>(total, 1u);

    const size_t ring_plane_bytes = mul_size(ring_cap, plane_stride);
    for (uint32_t q = 0u; q < q_count; ++q) {
        total = bump_size(total, ring_plane_bytes);
    }
    total = bump_array<uint64_t>(total, ring_cap);
    total = bump_array<uint8_t>(total, ring_cap);
    total = bump_array<uint64_t>(total, known_words);

    const size_t eq_plane_bytes = mul_size(max_eqs, plane_stride);
    total = bump_array<Equation>(total, max_eqs);
    for (uint32_t q = 0u; q < q_count; ++q) {
        total = bump_size(total, eq_plane_bytes);
    }
    total = bump_array<uint32_t>(total, max_eqs);
    total = bump_array<uint32_t>(total, max_eqs);

    const size_t coset_plane_bytes = mul_size(kStreamCosetSize, plane_stride);
    total = bump_array<uint64_t>(total, max_s1_chunks);
    for (uint32_t q = 0u; q < q_count; ++q) {
        total = bump_size(total, coset_plane_bytes);
    }

    if (dtilde_slots > 0u) {
        const size_t dtilde_plane_bytes = mul_size(g_max, plane_stride);
        total = bump_array<DtildeCacheSlot>(total, dtilde_slots);
        for (uint32_t s = 0u; s < dtilde_slots; ++s) {
            for (uint32_t q = 0u; q < q_count; ++q) {
                total = bump_size(total, dtilde_plane_bytes);
            }
        }
    }

    total = bump_array<ChunkCosetCacheSlot>(total, cache_slots);
    for (uint32_t s = 0u; s < cache_slots; ++s) {
        for (uint32_t q = 0u; q < q_count; ++q) {
            total = bump_size(total, coset_plane_bytes);
        }
    }

    total = bump_array<uint64_t>(total, ring_cap);
    total = bump_size(total, cfg.packet_bytes);

    if (total > std::numeric_limits<size_t>::max() - kWorkspaceAlignment) {
        return 0u;
    }
    return align_up(total, kWorkspaceAlignment);
}

size_t StreamDecoder::required_scratch_bytes(const StreamConfig& cfg) noexcept {
    size_t stage3_total = 0u;
    size_t inner_max = 0u;
    size_t full_total = 0u;
    if (!compute_scratch_breakdown(cfg, stage3_total, inner_max, full_total)) {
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
    if (required_workspace_bytes(cfg_copy) == 0u ||
        !compute_scratch_breakdown(cfg_copy, stage3_scratch, inner_max_scratch, full_scratch)) {
        return Status::InvalidSize;
    }

    const uint32_t q_count = stream_plane_count(cfg_copy.parity_field);
    const size_t l_bytes = stream_plane_bytes(cfg_copy.packet_bytes, cfg_copy.parity_field);
    const size_t plane_stride = stream_plane_stride(cfg_copy.packet_bytes, cfg_copy.parity_field);
    const size_t repair_wire = stream_repair_wire_bytes(cfg_copy.packet_bytes, cfg_copy.parity_field);
    const uint32_t g_max = stream_effective_max_chunk_size(cfg_copy);
    const uint32_t ring_cap = compute_ring_capacity(cfg_copy);
    const uint32_t known_words = ring_cap / 64u;
    const uint32_t max_eqs = compute_max_active_eqs(cfg_copy);
    const uint32_t max_s1_chunks = (cfg_copy.window_size / g_max) + 2u;
    const uint32_t chunk_cache_slots = compute_chunk_cache_slots(cfg_copy);
    const uint32_t dtilde_slots =
        compute_dtilde_cache_slots(cfg_copy, g_max, ring_cap, q_count, plane_stride);

    // Exact byte-accurate arena preflight BEFORE placement-constructing `Impl` so a failed
    // same-arena `reset()` never clobbers a previously live decoder (`#428` P1-1)!
    static_assert(alignof(Impl) <= kWorkspaceAlignment);
    static_assert(alignof(Equation) <= kWorkspaceAlignment);
    static_assert(alignof(DtildeCacheSlot) <= kWorkspaceAlignment);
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
        const size_t eq_plane_bytes = static_cast<size_t>(max_eqs) * plane_stride;
        const size_t coset_plane_bytes = static_cast<size_t>(kStreamCosetSize) * plane_stride;
        const size_t dtilde_plane_bytes = static_cast<size_t>(g_max) * plane_stride;

        bool fits = preflight_step(sizeof(Impl));
        for (uint32_t q = 0u; fits && q < q_count; ++q) {
            fits = preflight_step(ring_plane_bytes);
        }
        fits = fits && preflight_step(static_cast<size_t>(ring_cap) * sizeof(uint64_t));
        fits = fits && preflight_step(static_cast<size_t>(ring_cap) * sizeof(uint8_t));
        fits = fits && preflight_step(static_cast<size_t>(known_words) * sizeof(uint64_t));
        fits = fits && preflight_step(static_cast<size_t>(max_eqs) * sizeof(Equation));
        for (uint32_t q = 0u; fits && q < q_count; ++q) {
            fits = preflight_step(eq_plane_bytes);
        }
        fits = fits && preflight_step(static_cast<size_t>(max_eqs) * sizeof(uint32_t));
        fits = fits && preflight_step(static_cast<size_t>(max_eqs) * sizeof(uint32_t));
        fits = fits && preflight_step(static_cast<size_t>(max_s1_chunks) * sizeof(uint64_t));
        for (uint32_t q = 0u; fits && q < q_count; ++q) {
            fits = preflight_step(coset_plane_bytes);
        }
        if (fits && dtilde_slots > 0u) {
            fits = preflight_step(static_cast<size_t>(dtilde_slots) * sizeof(DtildeCacheSlot));
            for (uint32_t s = 0u; fits && s < dtilde_slots; ++s) {
                for (uint32_t q = 0u; fits && q < q_count; ++q) {
                    fits = preflight_step(dtilde_plane_bytes);
                }
            }
        }
        fits = fits &&
               preflight_step(static_cast<size_t>(chunk_cache_slots) * sizeof(ChunkCosetCacheSlot));
        for (uint32_t s = 0u; fits && s < chunk_cache_slots; ++s) {
            for (uint32_t q = 0u; fits && q < q_count; ++q) {
                fits = preflight_step(coset_plane_bytes);
            }
        }
        fits = fits && preflight_step(static_cast<size_t>(ring_cap) * sizeof(uint64_t));
        fits = fits && preflight_step(cfg_copy.packet_bytes);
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
    impl->max_eqs = max_eqs;
    impl->max_s1_chunks = max_s1_chunks;
    impl->chunk_cache_slots = chunk_cache_slots;
    impl->dtilde_slots = dtilde_slots;
    impl->dtilde_mask = (dtilde_slots > 0u) ? (dtilde_slots - 1u) : 0u;
    impl->rref_limit = compute_rref_limit(cfg_copy);
    impl->max_m_rref = compute_max_m_rref(cfg_copy);
    impl->stage3_scratch_bytes = stage3_scratch;
    impl->min_evict_inner_scratch_bytes = inner_max_scratch;

    impl->has_horizon = false;
    impl->stage3_quiescent = true;
    impl->pure_mds_valid = false;
    impl->max_active_win_end_dirty = false;
    impl->active_owner_slot = nullptr;
    impl->highest_seq = 0u;
    impl->min_retained_seq = 0u;
    impl->max_active_win_end = 0u;
    impl->pure_mds_first_unk = 0u;
    impl->pure_mds_last_unk = 0u;
    impl->pure_mds_deg = 0u;
    impl->last_repair_gamma = kInvalidCoord;
    impl->s1_gamma_coord = kInvalidCoord;
    impl->s1_chunk_count = 0u;
    impl->cache_tick = 0u;
    impl->fifo_head = 0u;
    impl->fifo_count = 0u;
    impl->min_fifo_seq = std::numeric_limits<uint64_t>::max();

    auto fail = [&]() noexcept -> Status {
        ws.rewind(start_mark);
        return Status::WorkspaceTooSmall;
    };

    for (uint32_t q = 0u; q < impl->q_count; ++q) {
        impl->src_planes[q] = ws.alloc_zeroed(
            static_cast<size_t>(impl->ring_cap) * impl->plane_stride, kWorkspaceAlignment);
        if (impl->src_planes[q] == nullptr) {
            return fail();
        }
    }
    impl->slot_seq = ws.alloc_zeroed<uint64_t>(impl->ring_cap);
    impl->slot_state = ws.alloc_zeroed<uint8_t>(impl->ring_cap);
    impl->known_bits = ws.alloc_zeroed<uint64_t>(impl->known_words);
    if (impl->slot_seq == nullptr || impl->slot_state == nullptr || impl->known_bits == nullptr) {
        return fail();
    }

    impl->eqs = ws.alloc<Equation>(impl->max_eqs);
    if (impl->eqs == nullptr) {
        return fail();
    }
    for (uint32_t q = 0u; q < impl->q_count; ++q) {
        impl->eq_planes[q] =
            ws.alloc<uint8_t>(static_cast<size_t>(impl->max_eqs) * impl->plane_stride, kWorkspaceAlignment);
        if (impl->eq_planes[q] == nullptr) {
            return fail();
        }
    }
    impl->active_list = ws.alloc<uint32_t>(impl->max_eqs);
    impl->free_stack = ws.alloc<uint32_t>(impl->max_eqs);
    if (impl->active_list == nullptr || impl->free_stack == nullptr) {
        return fail();
    }
    impl->num_active = 0u;
    impl->num_free = impl->max_eqs;
    for (uint32_t i = 0u; i < impl->max_eqs; ++i) {
        impl->free_stack[i] = impl->max_eqs - 1u - i;
    }

    impl->s1_chunk_bases = ws.alloc_zeroed<uint64_t>(impl->max_s1_chunks);
    if (impl->s1_chunk_bases == nullptr) {
        return fail();
    }
    for (uint32_t q = 0u; q < impl->q_count; ++q) {
        impl->s1_planes[q] =
            ws.alloc_zeroed(static_cast<size_t>(kStreamCosetSize) * impl->plane_stride, kWorkspaceAlignment);
        if (impl->s1_planes[q] == nullptr) {
            return fail();
        }
    }

    if (impl->dtilde_slots > 0u) {
        impl->dtilde_cache = ws.alloc_zeroed<DtildeCacheSlot>(impl->dtilde_slots);
        if (impl->dtilde_cache == nullptr) {
            return fail();
        }
        const size_t dtilde_plane_bytes = static_cast<size_t>(impl->g_max) * impl->plane_stride;
        for (uint32_t s = 0u; s < impl->dtilde_slots; ++s) {
            impl->dtilde_cache[s].valid = 0u;
            for (uint32_t q = 0u; q < impl->q_count; ++q) {
                impl->dtilde_cache[s].planes[q] =
                    ws.alloc<uint8_t>(dtilde_plane_bytes, kWorkspaceAlignment);
                if (impl->dtilde_cache[s].planes[q] == nullptr) {
                    return fail();
                }
            }
        }
    }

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

    impl->fifo_seqs = ws.alloc_zeroed<uint64_t>(impl->ring_cap);
    impl->unpack_buf = ws.alloc<uint8_t>(cfg_copy.packet_bytes, kWorkspaceAlignment);
    if (impl->fifo_seqs == nullptr || impl->unpack_buf == nullptr) {
        return fail();
    }

    // Transactional commit: only replace `impl_` after all validations and allocations succeed!
    impl_ = impl;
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

Status StreamDecoder::add_source_packet(uint64_t seq,
                                        const uint8_t* data,
                                        Workspace& scratch,
                                        ParallelForFn parallel_for) noexcept {
    if (impl_ == nullptr || active_cb_slot_ != nullptr || data == nullptr) {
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
    const uint8_t* ptrs[4]{};
    for (uint32_t q = 0u; q < impl_->q_count; ++q) {
        ptrs[q] = impl_->src_planes[q] + static_cast<size_t>(slot) * impl_->plane_stride;
    }
    stream_unpack_planes_to_source(ptrs, impl_->cfg.packet_bytes, impl_->cfg.parity_field, out_data);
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

#ifdef CHEETAH_STREAM_DECODER_TEST_DIAG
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
