// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"
#include "internal/v2_stream/m2_dec.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"

#include <cassert>
#include <atomic>

#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

namespace serval::v2::stream {

namespace {

template <typename T>
[[nodiscard]] inline T* start_trivial_array(uint8_t* ptr, size_t count) noexcept {
    static_assert(std::is_trivial_v<T>);
    if (count == 0u) {
        return nullptr;
    }
    return ::new (static_cast<void*>(ptr)) T[count];
}

inline constexpr uint64_t kM2DecMagic = 0x5356324D32444543ULL;  // "SV2M2DEC"
inline constexpr uint16_t kInvalidIdx = 0xFFFFu;
inline constexpr uint32_t kMaxUWords = 4u;  // Inline stack mask threshold (u_cap <= 256; wider <= 16384 uses workspace)
inline constexpr uint32_t kMaxVWords = 8u;  // Inline stack mask threshold (v_max <= 512; wider <= 32768 uses workspace)
inline constexpr uint32_t kPanelMinPivots = 96u;

[[nodiscard]] constexpr size_t panel_factor_count(uint32_t u_cap) noexcept {
    return u_cap >= kPanelMinPivots ? static_cast<size_t>(u_cap) * 8u : 0u;
}

enum class VarState : uint8_t {
    Empty = 0u,
    Free = 1u,
    Pivot = 2u,
};

enum class DeliverySlotKind : uint8_t {
    Ring = 0u,
    PivotRhs = 1u,
    TransientScratch = 2u,
};

// Strictly baseline-ISA pure CTZ & popcount (zero TZCNT / POPCNT / BMI even at -O0!).
[[nodiscard]] SERVAL_FORCE_INLINE uint32_t ctz64_baseline(uint64_t x) noexcept {
    return serval::baseline_ctz64(x);
}

[[nodiscard]] inline uint32_t popcount64_baseline(uint64_t x) noexcept {
    x = x - ((x >> 1u) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2u) & 0x3333333333333333ULL);
    x = (x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<uint32_t>((x * 0x0101010101010101ULL) >> 56u);
}

[[nodiscard]] SERVAL_FORCE_INLINE bool bit_test(const uint64_t* words, uint32_t idx) noexcept {
    return ((words[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0u;
}

SERVAL_FORCE_INLINE void bit_set(uint64_t* words, uint32_t idx) noexcept {
    words[idx >> 6u] |= (1ULL << (idx & 63u));
}

SERVAL_FORCE_INLINE void bit_clear(uint64_t* words, uint32_t idx) noexcept {
    words[idx >> 6u] &= ~(1ULL << (idx & 63u));
}

[[nodiscard]] inline uint64_t word_range_mask(uint32_t lo_bit, uint32_t hi_bit) noexcept {
    // Returns mask with bits [lo_bit, hi_bit) set, 0 <= lo_bit < hi_bit <= 64.
    const uint32_t len = hi_bit - lo_bit;
    const uint64_t m = (len >= 64u) ? ~0ULL : ((1ULL << len) - 1ULL);
    return m << lo_bit;
}

[[nodiscard]] SERVAL_FORCE_INLINE uint32_t hash_seq_idx(uint64_t seq, uint32_t mask) noexcept {
    const uint64_t h = (seq ^ (seq >> 30u)) * 0x9E3779B97F4A7C15ULL;
    return static_cast<uint32_t>(h >> 32u) & mask;
}

[[nodiscard]] inline uint32_t next_pow2_u32(uint32_t v, uint32_t min_p) noexcept {
    uint32_t p = min_p;
    while (p < v && p < 65536u) {
        p <<= 1u;
    }
    return p;
}

struct alignas(16) RingTag {
    uint64_t seq;
    uint32_t valid;
    uint16_t pinned_delivery;
    uint16_t pinned_pivot_plus1;  // 0 = unpinned, p + 1 = pinned to pivot row p
};
static_assert(sizeof(RingTag) == 16u && std::is_trivial_v<RingTag>);

struct alignas(16) DeferredTag {
    uint64_t repair_ord;
    uint64_t newest_seq;
    uint32_t valid;
    uint32_t wire_bytes;
    uint16_t blocked_pivots;
    uint16_t blocked_vars;
    uint32_t pad;
};
static_assert(sizeof(DeferredTag) == 32u && std::is_trivial_v<DeferredTag>);

struct alignas(16) PivotMeta {
    uint64_t piv_seq;
    uint16_t piv_var;
    uint16_t free_nnz;
    uint8_t  valid;
    uint8_t  pinned_delivery;
    uint16_t rhs_ring_slot;
};
static_assert(sizeof(PivotMeta) == 16u && std::is_trivial_v<PivotMeta>);

struct alignas(16) VarMeta {
    uint64_t seq;
    uint16_t piv_row;
    uint16_t ref_count;
    uint8_t  state;  // VarState
    uint8_t  pad0[3];
};
static_assert(sizeof(VarMeta) == 16u && std::is_trivial_v<VarMeta>);

struct alignas(16) DeliveryEntry {
    uint64_t seq;
    uint32_t pkt_len;
    uint16_t slot_idx;
    uint8_t  slot_kind;
    uint8_t  pad;
};
static_assert(sizeof(DeliveryEntry) == 16u && std::is_trivial_v<DeliveryEntry>);

struct M2Layout {
    size_t hdr_bytes = 0u;
    size_t ring_off = 0u;
    size_t ring_tags_off = 0u;
    size_t def_off = 0u;
    size_t def_tags_off = 0u;
    size_t row_plan_off = 0u;
    size_t rref_off = 0u;
    size_t row_free_mask_off = 0u;
    size_t col_piv_mask_off = 0u;
    size_t var_hash_off = 0u;
    size_t piv_meta_off = 0u;
    size_t var_meta_off = 0u;
    size_t cache_off = 0u;
    size_t known_bits_off = 0u;
    size_t cache_bits_off = 0u;
    size_t scratch_pkt_off = 0u;
    size_t scalar_scratch_off = 0u;
    size_t panel_dirty_off = 0u;
    size_t batch_ptrs_off = 0u;
    size_t delivery_off = 0u;
    size_t wide_masks_off = 0u;
    size_t total_bytes = 0u;

    uint32_t horizon_span = 0u;
    uint32_t ring_cap = 0u;
    uint32_t ring_alloc_slots = 0u;
    uint32_t def_cap = 0u;
    uint32_t u_cap = 0u;
    uint32_t v_max = 0u;
    uint32_t u_words = 0u;
    uint32_t v_words = 0u;
    uint32_t hash_cap = 0u;
    uint32_t bit_cap = 0u;
    uint32_t bit_words = 0u;
    uint32_t cache_slots = 0u;
    uint32_t m_mom = 0u;
    size_t coded_bytes = 0u;
    bool has_r4_profile = true;
    bool wide_masks = false;
    R4ProfileParams r4{};
    V3CrtTier crt{};
};

[[nodiscard]] bool is_all_zero_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i + 0u, 8u);
        std::memcpy(&w1, p + i + 8u, 8u);
        std::memcpy(&w2, p + i + 16u, 8u);
        std::memcpy(&w3, p + i + 24u, 8u);
        a0 |= w0;
        a1 |= w1;
        a2 |= w2;
        a3 |= w3;
    }
    uint64_t acc64 = (a0 | a1) | (a2 | a3);
    for (; i + 8u <= n; i += 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p + i, 8u);
        acc64 |= w;
    }
    if (acc64 != 0u) {
        return false;
    }
    uint8_t acc8 = 0u;
    for (; i < n; ++i) {
        acc8 = static_cast<uint8_t>(acc8 | p[i]);
    }
    return acc8 == 0u;
}

struct Gf32MulPrecomp {
    const uint16_t* exp_tbl;
    const uint16_t* log_tbl;
    uint32_t l0;
    uint32_t l1_beta;
    uint32_t ls;
    bool nz0;
    bool nz1;
    bool nzs;

    inline Gf32MulPrecomp(uint32_t a, const serval::Gf16LogExpTables& tbl) noexcept
        : exp_tbl(tbl.exp_table), log_tbl(tbl.log_table),
          l0(0u), l1_beta(0u), ls(0u), nz0(false), nz1(false), nzs(false) {
        const uint16_t a0 = serval::gf32_lo16(a);
        const uint16_t a1 = serval::gf32_hi16(a);
        const uint16_t sa = static_cast<uint16_t>(a0 ^ a1);
        if (a0 != 0u) {
            nz0 = true;
            l0 = log_tbl[a0];
        }
        if (a1 != 0u) {
            nz1 = true;
            uint32_t s = static_cast<uint32_t>(log_tbl[a1]) +
                         static_cast<uint32_t>(log_tbl[serval::kTower32Beta]);
            if (s >= 65535u) s -= 65535u;
            l1_beta = s;
        }
        if (sa != 0u) {
            nzs = true;
            ls = log_tbl[sa];
        }
    }

    [[nodiscard]] inline uint32_t mul(uint32_t b) const noexcept {
        if (SERVAL_LIKELY(!nz1 && (b >> 16u) == 0u)) {
            return (nz0 && b != 0u) ? static_cast<uint32_t>(exp_tbl[l0 + log_tbl[b]]) : 0u;
        }
        const uint16_t b0 = serval::gf32_lo16(b);
        const uint16_t b1 = serval::gf32_hi16(b);
        const uint16_t sb = static_cast<uint16_t>(b0 ^ b1);
        const uint16_t p = (nz0 && b0 != 0u) ? exp_tbl[l0 + log_tbl[b0]] : uint16_t{0u};
        const uint16_t q = (nz1 && b1 != 0u) ? exp_tbl[l1_beta + log_tbl[b1]] : uint16_t{0u};
        const uint16_t r = (nzs && sb != 0u) ? exp_tbl[ls + log_tbl[sb]] : uint16_t{0u};
        return serval::gf32_pack(static_cast<uint16_t>(p ^ q), static_cast<uint16_t>(p ^ r));
    }
};

SERVAL_NOINLINE void fast_scale_gf32(StreamIsa isa,
                            uint8_t* dst,
                            const uint8_t* src,
                            uint32_t coeff,
                            size_t coded_bytes) noexcept {
    assert(dst != src && "fast_scale_gf32 requires disjoint dst and src buffers");
    if ((coeff >> 8u) == 0u) {
        dispatch_stream_scale_gf8_1src(isa, dst, src, static_cast<uint8_t>(coeff), coded_bytes, false);
        return;
    }
    if (SERVAL_LIKELY((coeff >> 16u) == 0u)) {
        dispatch_stream_scale_gf16_1src(isa, dst, src, static_cast<uint16_t>(coeff), coded_bytes, false);
        return;
    }
    const uint8_t* srcs[1] = {src};
    dispatch_stream_dot_gf32_1dst(isa, dst, srcs, &coeff, 1u, coded_bytes, /*accumulate=*/false);
}

SERVAL_NOINLINE void batch_matmul_gf32_1dst(StreamIsa isa,
                                            uint8_t* dst,
                                            const uint8_t* const* srcs,
                                            uint32_t num_src,
                                            const uint32_t* coeffs,
                                            size_t coded_bytes,
                                            bool accumulate) noexcept {
    if (num_src == 0u) {
        if (!accumulate && coded_bytes > 0u) {
            std::memset(dst, 0, coded_bytes);
        }
        return;
    }
    uint32_t or_c = 0u;
    for (uint32_t i = 0u; i < num_src; ++i) {
        or_c |= coeffs[i];
    }
    if (num_src <= 64u && or_c <= 1u) {
        const uint8_t* u_srcs[64];
        uint32_t n_u = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t i = 0u; i < num_src; ++i) {
            if (coeffs[i] != 0u) u_srcs[n_u++] = srcs[i];
        }
        dispatch_stream_xor_1dst(isa, dst, u_srcs, n_u, coded_bytes, accumulate);
        return;
    }
    if (num_src <= 64u && (or_c >> 8u) == 0u) {
        uint8_t c8[64];
        for (uint32_t i = 0u; i < num_src; ++i) {
            c8[i] = static_cast<uint8_t>(coeffs[i]);
        }
        dispatch_stream_dot_gf8_1dst(isa, dst, srcs, c8, num_src, coded_bytes, accumulate);
        return;
    }
    if (SERVAL_LIKELY(num_src <= 64u && (or_c >> 16u) == 0u)) {
        uint16_t c16[64];
        for (uint32_t i = 0u; i < num_src; ++i) {
            c16[i] = static_cast<uint16_t>(coeffs[i]);
        }
        dispatch_stream_dot_gf16_1dst(isa, dst, srcs, c16, num_src, coded_bytes, accumulate);
        return;
    }
    dispatch_stream_dot_gf32_1dst(isa, dst, srcs, coeffs, num_src, coded_bytes, accumulate);
}

SERVAL_NOINLINE void batch_matmul_gf32_1src(StreamIsa isa,
                                            uint8_t* const* dsts,
                                            uint32_t num_dst,
                                            const uint8_t* src,
                                            const uint32_t* coeffs,
                                            size_t coded_bytes,
                                            bool accumulate) noexcept {
    if (num_dst == 0u || coded_bytes == 0u) {
        return;
    }
    uint32_t or_c = 0u;
    for (uint32_t i = 0u; i < num_dst; ++i) {
        or_c |= coeffs[i];
    }
    if (num_dst <= 64u && (or_c >> 8u) == 0u) {
        uint8_t c8[64];
        for (uint32_t i = 0u; i < num_dst; ++i) {
            c8[i] = static_cast<uint8_t>(coeffs[i]);
        }
        dispatch_stream_mul_add_gf8_1src(isa, dsts, num_dst, src, c8, coded_bytes, accumulate);
        return;
    }
    if (SERVAL_LIKELY(num_dst <= 64u && (or_c >> 16u) == 0u)) {
        uint16_t c16[64];
        for (uint32_t i = 0u; i < num_dst; ++i) {
            c16[i] = static_cast<uint16_t>(coeffs[i]);
        }
        dispatch_stream_mul_add_gf16_1src(isa, dsts, num_dst, src, c16, coded_bytes, accumulate);
        return;
    }
    dispatch_stream_mul_add_gf32_1src(isa, dsts, num_dst, src, coeffs, coded_bytes, accumulate);
}

}  // namespace

// Compact 72 B counter block inside M2Decoder (replaces 16 B of dead stats padding so
// sizeof(M2Decoder) stays exact +0 B on both 64-bit [832 B] and 32-bit [704 B]!).
struct M2DecCounters {
    uint64_t cache_patches = 0u;
    uint64_t cache_rebuilds = 0u;
    uint64_t backward_endpoints = 0u;
    uint64_t inconsistent_rejected = 0u;
    uint64_t dependent_repairs = 0u;
    uint64_t projected_vars = 0u;
    uint64_t total_recovered = 0u;
    uint32_t late_free_sources = 0u;
    uint32_t late_piv_sources = 0u;
};
static_assert(sizeof(M2DecCounters) == 64u);

// Grouped by descending alignment so sizeof(M2Decoder) stays exact +0 B across ALL 6 ABIs:
//   - LP64 / LLP64 / AArch64: 832 B (<= 832 B CP1)
//   - i386 / ARM32 / Win32:   704 B (<= 704 B CP1)
struct alignas(64) M2Decoder {
    // Hot Cache Lines 0 & 1 (0..127 on 64-bit, 0..95 on 32-bit; 0 padding bytes):
    // Every field touched on common surviving m2_decoder_add_source & m2_decoder_pop_packet!
    uint64_t high_end = 0u;
    uint64_t bit_hi = 0u;
    uint64_t known_contig_end = 0u;
    uint64_t ring_anchor_seq = 0u;

    size_t coded_bytes = 0u;
    uint8_t* ring_data = nullptr;
    RingTag* ring_tags = nullptr;
    uint64_t* known_bits = nullptr;     // bit_words: sliding known-ring bitmap over [bit_hi - bit_cap, bit_hi)
    DeliveryEntry* delivery_q = nullptr;// (u_cap + 1) entries
    uint64_t cache_lo = std::numeric_limits<uint64_t>::max();
    uint64_t min_active_var_seq = std::numeric_limits<uint64_t>::max();
    const serval::KernelTable* kt = nullptr;

    uint32_t ring_cap = 0u;
    uint32_t bit_cap = 0u;
    uint32_t bit_mask = 0u;
    uint32_t ring_anchor_slot = 0u;

    uint16_t delivery_head = 0u;
    uint16_t delivery_count = 0u;
    uint16_t active_vars = 0u;
    uint16_t deferred_count = 0u;

    bool has_any_event = false;
    StreamIsa dispatch_isa = StreamIsa::Scalar;
    uint8_t frozen_streak = 0u;
    uint8_t lazy_rhs_count = 0u;
    bool pending_replay_inconsistent = false;
    bool deferred_replay_pending = false;
    bool transient_pinned = false;
    bool min_active_seq_valid = true;

    // Hot Cache Lines 2..5 (128..383): contiguous add_repair, rolling-cache & RREF solver state!
    uint32_t ring_alloc_slots = 0u;
    uint32_t rhs_rover = 0u;
    uint64_t cache_hi = 0u;

    uint8_t* scratch_pkt = nullptr;     // 8 * coded_bytes
    V3RowPlan* row_plan = nullptr;
    uint8_t* cache_data = nullptr;      // [crt_slots | 4 moments]
    uint64_t* cache_bits = nullptr;     // bit_words: cached-source bitmap over [cache_lo, cache_hi)
    uint32_t* rref = nullptr;
    uint64_t* row_free_mask = nullptr;  // u_cap * v_words
    uint64_t* col_piv_mask = nullptr;   // v_max * u_words
    uint16_t* var_hash = nullptr;       // hash_cap
    PivotMeta* piv_meta = nullptr;
    VarMeta* var_meta = nullptr;
    uint32_t* scalar_scratch = nullptr; // (4 * v_max + 8 * u_cap) u32
    uint64_t* active_piv_mask = nullptr;
    uint64_t* free_piv_mask = nullptr;
    uint64_t* active_var_mask = nullptr;
    uint64_t* free_var_slot_mask = nullptr;
    uint64_t* wide_scratch_base = nullptr;
    const serval::Gf16LogExpTables* gf16_tbl = nullptr;
#if UINTPTR_MAX == UINT32_MAX
    // Fill the AAPCS32 alignment gap before inline_masks. This also moves
    // opts back by eight bytes without moving the hot fields on LP64.
    uint32_t hash_cap = 0u;
#endif
    uint64_t inline_masks[2u * kMaxUWords + 2u * kMaxVWords]{};

    R4ProfileParams r4{};
    uint32_t u_cap = 0u;
    uint32_t v_max = 0u;
#if UINTPTR_MAX > UINT32_MAX
    uint32_t hash_cap = 0u;
#endif
    uint32_t hash_mask = 0u;
    uint32_t cache_count = 0u;

    uint16_t def_cap = 0u;
    uint16_t active_pivots = 0u;
    uint16_t bit_words = 0u;
    uint16_t cache_slots = 0u;
    uint16_t u_words = 0u;
    uint16_t v_words = 0u;

    V3CrtTier crt{};
    bool has_r4_profile = true;
    bool cache_valid = false;
    bool crt_cache_valid = false;
    bool crt_cache_dirty = false;
    bool ring_pf_cold = false;
    bool exact_fixed_framing = false;
    uint8_t panel_count = 0u;
    uint16_t u_hi_words = 1u;
    uint16_t v_hi_words = 1u;

#if UINTPTR_MAX == UINT32_MAX
    // With 8-byte uint64_t alignment the full options would push the ILP32
    // header past 704 bytes. Retain only fields used after decoder creation.
    struct DecoderOptions {
        uint64_t session_epoch;
        uint32_t flags, packet_bytes, max_source_bytes, fixed_size, reorder_capacity;
        uint8_t code_seed[32];

        DecoderOptions& operator=(const InternalStreamOptions& src) noexcept {
            session_epoch = src.session_epoch;
            flags = src.flags;
            packet_bytes = src.packet_bytes;
            max_source_bytes = src.max_source_bytes;
            fixed_size = src.fixed_size;
            reorder_capacity = src.reorder_capacity;
            std::memcpy(code_seed, src.code_seed, sizeof(code_seed));
            return *this;
        }
    } opts{};
#else
    InternalStreamOptions opts{};
#endif
    M2DecCounters stats{};

    // Genuinely Cold Tail (0 touches on steady-state add_source / add_repair / pop_packet):
#if UINTPTR_MAX > UINT32_MAX
    // Preserve the LP64 offsets. The decoder already lives at the workspace
    // base and the supplied size is only needed during creation.
    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
#endif
    uint8_t* def_data = nullptr;
    DeferredTag* def_tags = nullptr;
    uint64_t* panel_dirty_mask = nullptr;   // (u_words + u_cap) u64
    const uint8_t** batch_synd_ptrs = nullptr; // u_cap pointers
    uint64_t def_active_mask = 0u;
    uint64_t magic = 0u;
    uint16_t panel_pivs[8]{};
};
static_assert(offsetof(M2Decoder, lazy_rhs_count) < 128u,
              "M2Decoder lazy_rhs_count must reside in hot cache lines 0..1");
static_assert(offsetof(M2Decoder, min_active_seq_valid) < 128u,
              "M2Decoder add_source & pop_packet hot fields must reside in cache lines 0..1");
static_assert(offsetof(M2Decoder, cache_lo) < 128u,
              "M2Decoder ring_store cache_lo check must reside in cache lines 0..1");
static_assert(offsetof(M2Decoder, panel_count) < 576u,
              "M2Decoder active repair/cache/RREF/inline_masks fields must reside in cache lines 0..8");
static_assert((sizeof(void*) == 8u) ? (sizeof(M2Decoder) <= 832u) : (sizeof(M2Decoder) <= 704u),
              "M2Decoder header size must remain exact +0 B across 64-bit and 32-bit ABIs");

namespace {

[[nodiscard]] bool compute_m2_layout(const InternalStreamOptions& opts, M2Layout& out) noexcept {
    if (validate_stream_options(&opts, SERVAL_V2_ROLE_DECODER) != SERVAL_STATUS_OK ||
        opts.profile != SERVAL_WIRE_V2_STREAM_R4) {
        return false;
    }
    R4ProfileParams pp{};
    const bool has_r4 = r4_get_profile_params(opts.w, pp);
    if (!has_r4) {
        pp = R4ProfileParams{};
        pp.w = opts.w;
    }
    const V3CrtTier ct = v3_crt_tier_for_w(opts.w);
    const uint32_t m_mom = !has_r4 ? 0u : 4u;
    const uint32_t horizon_span = opts.w + opts.reorder_capacity + 128u;
    const uint32_t u_cap = opts.u_cap;
    const uint32_t ring_cap = horizon_span;
    const uint32_t ring_alloc_slots =
        std::max<uint32_t>(horizon_span + 32u, opts.w + opts.reorder_capacity + u_cap + 16u);
    const uint32_t def_cap = opts.pending_capacity;
    const uint32_t v_max = opts.v_max;
    const uint32_t u_words = (u_cap + 63u) >> 6u;
    const uint32_t v_words = (v_max + 63u) >> 6u;
    if (u_words == 0u || u_words > 256u || v_words == 0u || v_words > 512u) {
        return false;
    }
    const bool wide_masks = (u_words > kMaxUWords) || (v_words > kMaxVWords);
    const uint32_t hash_cap = next_pow2_u32(v_max * 2u, 16u);
    const uint32_t bit_cap = next_pow2_u32(ring_cap, 256u);
    const uint32_t bit_words = bit_cap >> 6u;
    const uint32_t cache_slots = !has_r4 ? 0u : ((ct.tier == 0u) ? ((ct.m0 == 7u) ? 36u : 68u) : (static_cast<uint32_t>(ct.crt_slots) + 4u));
    const size_t coded_bytes = static_cast<size_t>(opts.packet_bytes);

    out = M2Layout{};
    out.r4 = pp;
    out.crt = ct;
    out.has_r4_profile = has_r4;
    out.wide_masks = wide_masks;
    out.horizon_span = horizon_span;
    out.ring_cap = ring_cap;
    out.ring_alloc_slots = ring_alloc_slots;
    out.def_cap = def_cap;
    out.u_cap = u_cap;
    out.v_max = v_max;
    out.u_words = u_words;
    out.v_words = v_words;
    out.hash_cap = hash_cap;
    out.bit_cap = bit_cap;
    out.bit_words = bit_words;
    out.m_mom = m_mom;
    out.cache_slots = cache_slots;
    out.coded_bytes = coded_bytes;

    size_t cur = 0u;
    auto alloc = [&](size_t bytes, size_t& off) noexcept -> bool {
        size_t aligned = 0u;
        if (!align_up_64(bytes, aligned)) {
            return false;
        }
        off = cur;
        return checked_add_sz(cur, aligned, cur);
    };

    size_t sz = 0u;
    if (!alloc(sizeof(M2Decoder), out.hdr_bytes)) return false;

    if (!checked_mul_sz(ring_alloc_slots, coded_bytes, sz) || !alloc(sz, out.ring_off)) return false;
    if (!checked_mul_sz(ring_alloc_slots, sizeof(RingTag), sz) || !alloc(sz, out.ring_tags_off)) return false;

    if (!checked_mul_sz(def_cap, coded_bytes, sz) || !alloc(sz, out.def_off)) return false;
    if (!checked_mul_sz(def_cap, sizeof(DeferredTag), sz) || !alloc(sz, out.def_tags_off)) return false;

    if (!alloc(sizeof(V3RowPlan), out.row_plan_off)) return false;
    size_t uv = 0u;
    if (!checked_mul_sz(u_cap, v_max, uv) || !checked_mul_sz(uv, sizeof(uint32_t), sz) ||
        !alloc(sz, out.rref_off)) return false;
    if (!checked_mul_sz(static_cast<size_t>(u_cap) * v_words, sizeof(uint64_t), sz) ||
        !alloc(sz, out.row_free_mask_off)) return false;
    if (!checked_mul_sz(static_cast<size_t>(v_max) * u_words, sizeof(uint64_t), sz) ||
        !alloc(sz, out.col_piv_mask_off)) return false;
    if (!checked_mul_sz(hash_cap, sizeof(uint16_t), sz) || !alloc(sz, out.var_hash_off)) return false;

    if (!checked_mul_sz(u_cap, sizeof(PivotMeta), sz) || !alloc(sz, out.piv_meta_off)) return false;
    if (!checked_mul_sz(v_max, sizeof(VarMeta), sz) || !alloc(sz, out.var_meta_off)) return false;

    if (!checked_mul_sz(cache_slots, coded_bytes, sz) || !alloc(sz, out.cache_off)) {
        return false;
    }
    if (!checked_mul_sz(bit_words, sizeof(uint64_t), sz) || !alloc(sz, out.known_bits_off)) return false;
    if (!checked_mul_sz(bit_words, sizeof(uint64_t), sz) || !alloc(sz, out.cache_bits_off)) return false;

    if (!checked_mul_sz(8u, coded_bytes, sz) || !alloc(sz, out.scratch_pkt_off)) return false;
    const size_t scalar_u32_cnt = static_cast<size_t>(v_max) * 4u + panel_factor_count(u_cap);
    if (!checked_mul_sz(scalar_u32_cnt, sizeof(uint32_t), sz) ||
        !alloc(sz, out.scalar_scratch_off)) return false;
    if (u_cap > 64u) {
        const size_t dirty_u64_cnt =
            static_cast<size_t>(u_words) + static_cast<size_t>(u_cap);
        if (!checked_mul_sz(dirty_u64_cnt, sizeof(uint64_t), sz) ||
            !alloc(sz, out.panel_dirty_off)) return false;
        if (!checked_mul_sz(static_cast<size_t>(u_cap), sizeof(const uint8_t*), sz) ||
            !alloc(sz, out.batch_ptrs_off)) return false;
    } else {
        out.panel_dirty_off = cur;
        out.batch_ptrs_off = cur;
    }
    if (!checked_mul_sz(static_cast<size_t>(u_cap) + 1u, sizeof(DeliveryEntry), sz) ||
        !alloc(sz, out.delivery_off)) return false;
    if (wide_masks) {
        const size_t wide_words =
            static_cast<size_t>(5u) * u_words + static_cast<size_t>(7u) * v_words;
        if (!checked_mul_sz(wide_words, sizeof(uint64_t), sz) || !alloc(sz, out.wide_masks_off)) {
            return false;
        }
    } else {
        out.wide_masks_off = cur;
    }
    out.total_bytes = cur;
    return true;
}

[[nodiscard]] inline uint8_t* ring_slot_ptr(M2Decoder* dec, uint32_t slot) noexcept {
    return dec->ring_data + static_cast<size_t>(slot) * dec->coded_bytes;
}

[[nodiscard]] inline uint8_t* def_slot_ptr(M2Decoder* dec, uint32_t slot) noexcept {
    return dec->def_data + static_cast<size_t>(slot) * dec->coded_bytes;
}

[[nodiscard]] inline uint8_t* rhs_slot_ptr(M2Decoder* dec, uint32_t p) noexcept {
    return dec->ring_data + static_cast<size_t>(dec->piv_meta[p].rhs_ring_slot) * dec->coded_bytes;
}

[[nodiscard]] inline uint32_t* rref_row_ptr(M2Decoder* dec, uint32_t p) noexcept {
    return dec->rref + static_cast<size_t>(p) * static_cast<size_t>(dec->v_max);
}

[[nodiscard]] inline uint64_t* row_mask_ptr(M2Decoder* dec, uint32_t p) noexcept {
    return dec->row_free_mask + static_cast<size_t>(p) * static_cast<size_t>(dec->v_words);
}

[[nodiscard]] inline uint64_t* col_mask_ptr(M2Decoder* dec, uint32_t v) noexcept {
    return dec->col_piv_mask + static_cast<size_t>(v) * static_cast<size_t>(dec->u_words);
}

[[nodiscard]] inline uint8_t* scratch_slot_ptr(M2Decoder* dec, uint32_t idx) noexcept {
    return dec->scratch_pkt + static_cast<size_t>(idx) * dec->coded_bytes;
}

[[nodiscard]] inline uint64_t* panel_dirty_mask_ptr(M2Decoder* dec) noexcept {
    return dec->panel_dirty_mask;
}

[[nodiscard]] inline uint32_t* panel_facs_ptr(M2Decoder* dec) noexcept {
    return dec->scalar_scratch + static_cast<size_t>(4u) * dec->v_max;
}

[[nodiscard]] inline uint16_t* panel_pivs_ptr(M2Decoder* dec) noexcept {
    return dec->panel_pivs;
}

[[nodiscard]] inline uint64_t* acquire_u_scratch(M2Decoder* dec,
                                                 uint32_t slot,
                                                 uint64_t (&stk)[kMaxUWords],
                                                 uint32_t zero_words = 0u) noexcept {
    const uint32_t zw = (zero_words == 0u || zero_words > dec->u_words) ? dec->u_words : zero_words;
    if (SERVAL_LIKELY(dec->wide_scratch_base == nullptr)) {
        if (SERVAL_LIKELY(zw == 1u)) {
            stk[0] = 0u;
        } else {
            for (uint32_t i = 0u; i < kMaxUWords; ++i) {
                stk[i] = 0u;
            }
        }
        return stk;
    }
    uint64_t* p = dec->wide_scratch_base + static_cast<size_t>(slot) * dec->u_words;
    std::memset(p, 0, static_cast<size_t>(zw) * sizeof(uint64_t));
    return p;
}

[[nodiscard]] inline uint64_t* acquire_v_scratch(M2Decoder* dec,
                                                 uint32_t slot,
                                                 uint64_t (&stk)[kMaxVWords],
                                                 uint32_t zero_words = 0u) noexcept {
    const uint32_t zw = (zero_words == 0u || zero_words > dec->v_words) ? dec->v_words : zero_words;
    if (SERVAL_LIKELY(dec->wide_scratch_base == nullptr)) {
        if (SERVAL_LIKELY(zw <= 2u)) {
            stk[0] = 0u;
            stk[1] = 0u;
        } else {
            for (uint32_t i = 0u; i < kMaxVWords; ++i) {
                stk[i] = 0u;
            }
        }
        return stk;
    }
    uint64_t* p = dec->wide_scratch_base + static_cast<size_t>(3u) * dec->u_words +
                  static_cast<size_t>(slot) * dec->v_words;
    std::memset(p, 0, static_cast<size_t>(zw) * sizeof(uint64_t));
    return p;
}

// Fast modulo anchor for near-anchor ring slot indexing (falls back to 64-bit modulo when distant).
[[nodiscard]] SERVAL_FORCE_INLINE uint32_t ring_slot_fast(const M2Decoder* dec, uint64_t seq) noexcept {
    const uint32_t rcap = dec->ring_cap;
    const uint64_t aseq = dec->ring_anchor_seq;
    if (seq >= aseq) {
        const uint64_t d = seq - aseq;
        if (d < static_cast<uint64_t>(rcap)) {
            uint32_t slot = dec->ring_anchor_slot + static_cast<uint32_t>(d);
            if (slot >= rcap) slot -= rcap;
            return slot;
        }
    } else {
        const uint64_t d = aseq - seq;
        if (d < static_cast<uint64_t>(rcap)) {
            const uint32_t du = static_cast<uint32_t>(d);
            return (dec->ring_anchor_slot >= du) ? (dec->ring_anchor_slot - du)
                                                 : (dec->ring_anchor_slot + rcap - du);
        }
    }
    return static_cast<uint32_t>(seq % static_cast<uint64_t>(rcap));
}

[[nodiscard]] SERVAL_FORCE_INLINE bool ring_has_seq(const M2Decoder* dec, uint64_t seq, uint32_t& out_slot) noexcept {
    const uint32_t slot = ring_slot_fast(dec, seq);
    out_slot = slot;
    const RingTag& tag = dec->ring_tags[slot];
    if (tag.valid != 0u && tag.seq == seq) {
        return true;
    }
    return false;
}

inline void advance_known_contig_end(M2Decoder* dec) noexcept {
    uint64_t k = dec->known_contig_end;
    const uint64_t hi = dec->bit_hi;
    const uint32_t bmask = dec->bit_mask;
    while (k < hi) {
        const uint32_t pos = static_cast<uint32_t>(k) & bmask;
        const uint32_t wi = pos >> 6u;
        const uint32_t lo_b = pos & 63u;
        const uint64_t rem = hi - k;
        if (lo_b == 0u && rem >= 64ULL) {
            const uint64_t inv = ~dec->known_bits[wi];
            if (inv == 0u) {
                k += 64u;
                continue;
            }
            k += static_cast<uint64_t>(ctz64_baseline(inv));
            break;
        }
        const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                  ? static_cast<uint32_t>(rem)
                                  : (64u - lo_b);
        const uint64_t inv = ((~dec->known_bits[wi]) >> lo_b) &
                             ((take == 64u) ? ~0ULL : ((1ULL << take) - 1ULL));
        if (inv == 0u) {
            k += take;
            continue;
        }
        k += static_cast<uint64_t>(ctz64_baseline(inv));
        break;
    }
    dec->known_contig_end = k;
}

SERVAL_NOINLINE void advance_known_bits_horizon_slow(M2Decoder* dec, uint64_t new_hi) noexcept {
    const uint64_t delta = new_hi - dec->bit_hi;
    if (delta >= static_cast<uint64_t>(dec->bit_cap)) {
        std::memset(dec->known_bits, 0, static_cast<size_t>(dec->bit_words) * sizeof(uint64_t));
    } else {
        const uint32_t bmask = dec->bit_mask;
        for (uint64_t s = dec->bit_hi; s < new_hi; ++s) {
            bit_clear(dec->known_bits, static_cast<uint32_t>(s) & bmask);
        }
    }
    dec->bit_hi = new_hi;
    const uint64_t ring_lo =
        (new_hi > static_cast<uint64_t>(dec->ring_cap)) ? (new_hi - static_cast<uint64_t>(dec->ring_cap)) : 0u;
    if (dec->known_contig_end < ring_lo) {
        dec->known_contig_end = ring_lo;
        if (delta < static_cast<uint64_t>(dec->bit_cap)) {
            advance_known_contig_end(dec);
        }
    }
}

SERVAL_FORCE_INLINE void advance_known_bits_horizon(M2Decoder* dec, uint64_t new_hi) noexcept {
    const uint64_t old_hi = dec->bit_hi;
    if (new_hi <= old_hi) {
        return;
    }
    if (SERVAL_LIKELY(new_hi == old_hi + 1u)) {
        bit_clear(dec->known_bits, static_cast<uint32_t>(old_hi) & dec->bit_mask);
        dec->bit_hi = new_hi;
        const uint64_t ring_lo =
            (new_hi > static_cast<uint64_t>(dec->ring_cap)) ? (new_hi - static_cast<uint64_t>(dec->ring_cap)) : 0u;
        if (SERVAL_UNLIKELY(dec->known_contig_end < ring_lo)) {
            dec->known_contig_end = ring_lo;
            advance_known_contig_end(dec);
        }
        return;
    }
    advance_known_bits_horizon_slow(dec, new_hi);
}

inline void evict_stale_known_from_ring_slot(M2Decoder* dec, uint32_t rslot) noexcept {
    RingTag& tag = dec->ring_tags[rslot];
    if (tag.valid == 0u) {
        return;
    }
    if (SERVAL_UNLIKELY(tag.seq >= dec->cache_lo)) {
        if (dec->cache_valid && tag.seq < dec->cache_hi &&
            bit_test(dec->cache_bits, static_cast<uint32_t>(tag.seq) & dec->bit_mask)) {
            dec->cache_valid = false;
            dec->crt_cache_valid = false;
            dec->cache_lo = std::numeric_limits<uint64_t>::max();
        }
    }
    if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
        tag.seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
        bit_clear(dec->known_bits, static_cast<uint32_t>(tag.seq) & dec->bit_mask);
    }
    tag.valid = 0u;
}

[[nodiscard]] inline bool is_ring_slot_busy_for_rhs(const M2Decoder* dec,
                                                    uint32_t rslot,
                                                    uint64_t retain_floor) noexcept {
    const RingTag& rt = dec->ring_tags[rslot];
    return (rt.pinned_pivot_plus1 != 0u) ||
           (rt.pinned_delivery != 0u) ||
           (rt.valid != 0u && rt.seq >= retain_floor);
}

inline void release_pivot_rhs_ring_slot(M2Decoder* dec, uint32_t p) noexcept {
    PivotMeta& pm = dec->piv_meta[p];
    const uint16_t rslot = pm.rhs_ring_slot;
    if (rslot < dec->ring_alloc_slots &&
        dec->ring_tags[rslot].pinned_pivot_plus1 == static_cast<uint16_t>(p + 1u)) {
        dec->ring_tags[rslot].pinned_pivot_plus1 = 0u;
    }
    pm.rhs_ring_slot = kInvalidIdx;
}

[[nodiscard]] uint32_t alloc_rhs_ring_slot(M2Decoder* dec,
                                           uint16_t p_slot,
                                           uint64_t pref_seq,
                                           uint32_t avoid_slot = std::numeric_limits<uint32_t>::max()) noexcept {
    const uint64_t retain_floor =
        (dec->high_end > static_cast<uint64_t>(dec->ring_cap))
            ? (dec->high_end - static_cast<uint64_t>(dec->ring_cap))
            : 0u;
    const uint32_t nat = ring_slot_fast(dec, pref_seq);
    if (SERVAL_LIKELY(nat != avoid_slot && !is_ring_slot_busy_for_rhs(dec, nat, retain_floor))) {
        evict_stale_known_from_ring_slot(dec, nat);
        dec->ring_tags[nat].pinned_pivot_plus1 = static_cast<uint16_t>(p_slot + 1u);
        dec->piv_meta[p_slot].rhs_ring_slot = static_cast<uint16_t>(nat);
        return nat;
    }
    // Prefer dedicated overflow RHS slab [ring_cap, ring_alloc_slots) first so relocated/secondary
    // pivot RHS rows never squat on incoming add_source natural slots [0, ring_cap)!
    const uint32_t rcap = dec->ring_cap;
    const uint32_t total_slots = dec->ring_alloc_slots;
    if (total_slots > rcap) {
        const uint32_t ov_span = total_slots - rcap;
        uint32_t ov_cur = (dec->rhs_rover >= rcap && dec->rhs_rover < total_slots) ? dec->rhs_rover : rcap;
        for (uint32_t step = 0u; step < ov_span; ++step) {
            if (ov_cur != avoid_slot &&
                dec->ring_tags[ov_cur].pinned_pivot_plus1 == 0u &&
                dec->ring_tags[ov_cur].pinned_delivery == 0u) {
                uint32_t nxt = ov_cur + 1u;
                if (nxt >= total_slots) nxt = rcap;
                dec->rhs_rover = nxt;
                dec->ring_tags[ov_cur].pinned_pivot_plus1 = static_cast<uint16_t>(p_slot + 1u);
                dec->piv_meta[p_slot].rhs_ring_slot = static_cast<uint16_t>(ov_cur);
                return ov_cur;
            }
            if (++ov_cur == total_slots) ov_cur = rcap;
        }
    }
    uint32_t cur = (dec->rhs_rover < rcap) ? dec->rhs_rover : 0u;
    for (uint32_t step = 0u; step < rcap; ++step) {
        if (cur != avoid_slot && !is_ring_slot_busy_for_rhs(dec, cur, retain_floor)) {
            uint32_t nxt = cur + 1u;
            if (nxt >= rcap) nxt = 0u;
            dec->rhs_rover = nxt;
            evict_stale_known_from_ring_slot(dec, cur);
            dec->ring_tags[cur].pinned_pivot_plus1 = static_cast<uint16_t>(p_slot + 1u);
            dec->piv_meta[p_slot].rhs_ring_slot = static_cast<uint16_t>(cur);
            return cur;
        }
        if (++cur == rcap) cur = 0u;
    }
    for (uint32_t step = 0u; step < rcap; ++step) {
        if (cur != avoid_slot &&
            dec->ring_tags[cur].pinned_pivot_plus1 == 0u &&
            dec->ring_tags[cur].pinned_delivery == 0u) {
            evict_stale_known_from_ring_slot(dec, cur);
            dec->ring_tags[cur].pinned_pivot_plus1 = static_cast<uint16_t>(p_slot + 1u);
            dec->piv_meta[p_slot].rhs_ring_slot = static_cast<uint16_t>(cur);
            return cur;
        }
        if (++cur == rcap) cur = 0u;
    }
    return 0u;
}

SERVAL_NOINLINE void relocate_pinned_pivot_on_slot(M2Decoder* dec, uint32_t slot) noexcept {
    const uint16_t pp1 = dec->ring_tags[slot].pinned_pivot_plus1;
    if (pp1 == 0u) {
        return;
    }
    const uint16_t p = static_cast<uint16_t>(pp1 - 1u);
    const uint32_t new_slot = alloc_rhs_ring_slot(dec, p, dec->piv_meta[p].piv_seq, slot);
    std::memcpy(ring_slot_ptr(dec, new_slot), ring_slot_ptr(dec, slot), dec->coded_bytes);
    dec->ring_tags[slot].pinned_pivot_plus1 = 0u;
}

SERVAL_FORCE_INLINE void ring_store_at_slot(M2Decoder* dec, uint64_t seq, uint32_t slot, const uint8_t* payload) noexcept {
    RingTag& tag = dec->ring_tags[slot];
    if (tag.valid != 0u && tag.seq > seq) {
        return;
    }
    if (tag.pinned_delivery != 0u) {
        return;
    }
    if (SERVAL_UNLIKELY(tag.pinned_pivot_plus1 != 0u)) {
        relocate_pinned_pivot_on_slot(dec, slot);
    }
    if (seq >= dec->bit_hi) {
        advance_known_bits_horizon(dec, seq + 1u);
    }
    // If an older occupant is being evicted from ring_tags[slot] while still inside
    // [bit_hi - bit_cap, bit_hi), clear its bit in known_bits to preserve exact 1-to-1 sync!
    if (tag.valid != 0u && tag.seq < seq) {
        if (SERVAL_UNLIKELY(tag.seq >= dec->cache_lo)) {
            if (dec->cache_valid && tag.seq < dec->cache_hi &&
                bit_test(dec->cache_bits, static_cast<uint32_t>(tag.seq) & dec->bit_mask)) {
                dec->cache_valid = false;
                dec->crt_cache_valid = false;
                dec->cache_lo = std::numeric_limits<uint64_t>::max();
                }
        }
        if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
            tag.seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
            bit_clear(dec->known_bits, static_cast<uint32_t>(tag.seq) & dec->bit_mask);
        }
    }
    std::memcpy(ring_slot_ptr(dec, slot), payload, dec->coded_bytes);
    tag.seq = seq;
    tag.valid = 1u;
    dec->ring_anchor_seq = seq;
    dec->ring_anchor_slot = slot;
    if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
        seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
        bit_set(dec->known_bits, static_cast<uint32_t>(seq) & dec->bit_mask);
        if (seq == dec->known_contig_end) {
            if (SERVAL_LIKELY(seq + 1u == dec->bit_hi)) {
                dec->known_contig_end = dec->bit_hi;
            } else {
                advance_known_contig_end(dec);
            }
        }
    }
}

inline void ring_store_framed_at_slot(M2Decoder* dec,
                                      uint64_t seq,
                                      uint32_t slot,
                                      const uint8_t* raw_data,
                                      size_t raw_bytes,
                                      bool write_len_header) noexcept {
    RingTag& tag = dec->ring_tags[slot];
    if ((tag.valid != 0u && tag.seq > seq) || tag.pinned_delivery != 0u) {
        return;
    }
    if (SERVAL_UNLIKELY(tag.pinned_pivot_plus1 != 0u)) {
        relocate_pinned_pivot_on_slot(dec, slot);
    }
    if (seq >= dec->bit_hi) {
        advance_known_bits_horizon(dec, seq + 1u);
    }
    if (tag.valid != 0u && tag.seq < seq) {
        if (SERVAL_UNLIKELY(tag.seq >= dec->cache_lo)) {
            if (dec->cache_valid && tag.seq < dec->cache_hi &&
                bit_test(dec->cache_bits, static_cast<uint32_t>(tag.seq) & dec->bit_mask)) {
                dec->cache_valid = false;
                dec->crt_cache_valid = false;
                dec->cache_lo = std::numeric_limits<uint64_t>::max();
                }
        }
        if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
            tag.seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
            bit_clear(dec->known_bits, static_cast<uint32_t>(tag.seq) & dec->bit_mask);
        }
    }
    uint8_t* dst = ring_slot_ptr(dec, slot);
    const size_t hdr_b = write_len_header ? 4u : 0u;
    if (write_len_header) {
        store_le32(dst, static_cast<uint32_t>(raw_bytes));
    }
    if (raw_bytes > 0u) {
        std::memcpy(dst + hdr_b, raw_data, raw_bytes);
    }
    const size_t used = hdr_b + raw_bytes;
    if (used < dec->coded_bytes) {
        std::memset(dst + used, 0, dec->coded_bytes - used);
    }
    tag.seq = seq;
    tag.valid = 1u;
    dec->ring_anchor_seq = seq;
    dec->ring_anchor_slot = slot;
    if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
        seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
        bit_set(dec->known_bits, static_cast<uint32_t>(seq) & dec->bit_mask);
        if (seq == dec->known_contig_end) {
            if (SERVAL_LIKELY(seq + 1u == dec->bit_hi)) {
                dec->known_contig_end = dec->bit_hi;
            } else {
                advance_known_contig_end(dec);
            }
        }
    }
}

inline void ring_store_if_not_older(M2Decoder* dec, uint64_t seq, const uint8_t* payload) noexcept {
    ring_store_at_slot(dec, seq, ring_slot_fast(dec, seq), payload);
}

[[nodiscard]] SERVAL_NOINLINE uint16_t find_var_nonempty(const M2Decoder* dec, uint64_t seq) noexcept {
    const uint32_t mask = dec->hash_mask;
    uint32_t pos = hash_seq_idx(seq, mask);
    for (;;) {
        const uint16_t v = dec->var_hash[pos];
        if (v == kInvalidIdx) {
            return kInvalidIdx;
        }
        if (dec->var_meta[v].seq == seq) {
            return v;
        }
        pos = (pos + 1u) & mask;
    }
}

[[nodiscard]] SERVAL_FORCE_INLINE uint16_t find_var(const M2Decoder* dec, uint64_t seq) noexcept {
    if (dec->active_vars == 0u) {
        return kInvalidIdx;
    }
    return find_var_nonempty(dec, seq);
}

inline void var_hash_insert(M2Decoder* dec, uint64_t seq, uint16_t v) noexcept {
    const uint32_t mask = dec->hash_mask;
    uint32_t pos = hash_seq_idx(seq, mask);
    while (dec->var_hash[pos] != kInvalidIdx) {
        pos = (pos + 1u) & mask;
    }
    dec->var_hash[pos] = v;
}

inline void var_hash_remove(M2Decoder* dec, uint64_t seq, uint16_t v) noexcept {
    const uint32_t mask = dec->hash_mask;
    uint32_t pos = hash_seq_idx(seq, mask);
    while (dec->var_hash[pos] != kInvalidIdx) {
        if (dec->var_hash[pos] == v) {
            uint32_t hole = pos;
            uint32_t cur = (hole + 1u) & mask;
            while (dec->var_hash[cur] != kInvalidIdx) {
                const uint16_t v_cur = dec->var_hash[cur];
                const uint32_t home = hash_seq_idx(dec->var_meta[v_cur].seq, mask);
                if (((hole - home) & mask) < ((cur - home) & mask)) {
                    dec->var_hash[hole] = v_cur;
                    hole = cur;
                }
                cur = (cur + 1u) & mask;
            }
            dec->var_hash[hole] = kInvalidIdx;
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

[[nodiscard]] inline uint16_t alloc_free_var(M2Decoder* dec, uint64_t seq) noexcept {
    for (uint32_t wi = 0u; wi < dec->v_words; ++wi) {
        const uint64_t w = dec->free_var_slot_mask[wi];
        if (w != 0u) {
            const uint32_t v = (wi << 6u) + ctz64_baseline(w);
            bit_clear(dec->free_var_slot_mask, v);
            bit_set(dec->active_var_mask, v);
            const uint16_t need_vw = static_cast<uint16_t>((v >> 6u) + 1u);
            if (need_vw > dec->v_hi_words) {
                dec->v_hi_words = need_vw;
            }
            VarMeta& vm = dec->var_meta[v];
            vm.seq = seq;
            vm.piv_row = kInvalidIdx;
            vm.ref_count = 0u;
            vm.state = static_cast<uint8_t>(VarState::Free);
            uint64_t* cm = col_mask_ptr(dec, v);
            for (uint32_t ui = 0u; ui < dec->u_words; ++ui) {
                cm[ui] = 0u;
            }
            ++dec->active_vars;
            var_hash_insert(dec, seq, static_cast<uint16_t>(v));
            if (dec->min_active_seq_valid && seq < dec->min_active_var_seq) {
                dec->min_active_var_seq = seq;
            }
            return static_cast<uint16_t>(v);
        }
    }
    return kInvalidIdx;
}

inline void free_var_slot(M2Decoder* dec, uint16_t v) noexcept {
    if (v >= dec->v_max) {
        return;
    }
    VarMeta& vm = dec->var_meta[v];
    if (vm.state != static_cast<uint8_t>(VarState::Empty)) {
        const uint64_t old_seq = vm.seq;
        var_hash_remove(dec, old_seq, v);
        vm.state = static_cast<uint8_t>(VarState::Empty);
        vm.piv_row = kInvalidIdx;
        vm.ref_count = 0u;
        vm.seq = 0u;
        uint64_t* cm = col_mask_ptr(dec, v);
        for (uint32_t ui = 0u; ui < dec->u_hi_words; ++ui) {
            cm[ui] = 0u;
        }
        bit_clear(dec->active_var_mask, v);
        bit_set(dec->free_var_slot_mask, v);
        if (dec->active_vars > 0u) {
            --dec->active_vars;
        }
        if (dec->active_vars == 0u) {
            dec->v_hi_words = 1u;
            dec->min_active_var_seq = std::numeric_limits<uint64_t>::max();
            dec->min_active_seq_valid = true;
        } else {
            while (dec->v_hi_words > 1u && dec->active_var_mask[dec->v_hi_words - 1u] == 0u) {
                --dec->v_hi_words;
            }
            if (dec->min_active_seq_valid && old_seq == dec->min_active_var_seq) {
                dec->min_active_seq_valid = false;
            }
        }
    }
}

[[nodiscard]] inline uint16_t find_free_pivot_slot(const M2Decoder* dec) noexcept {
    for (uint32_t ui = 0u; ui < dec->u_words; ++ui) {
        const uint64_t w = dec->free_piv_mask[ui];
        if (w != 0u) {
            return static_cast<uint16_t>((ui << 6u) + ctz64_baseline(w));
        }
    }
    return kInvalidIdx;
}


#if !defined(__wasm__)
constinit std::atomic<uint32_t> g_live_tier1_decoders{0u};
constinit std::atomic<uint32_t> g_live_tier0_decoders{0u};
inline void m2_tier1_inc_live() noexcept { g_live_tier1_decoders.fetch_add(1u, std::memory_order_relaxed); }
inline void m2_tier1_dec_live() noexcept {
    uint32_t cur = g_live_tier1_decoders.load(std::memory_order_relaxed);
    while (cur > 0u && !g_live_tier1_decoders.compare_exchange_weak(cur, cur - 1u, std::memory_order_relaxed)) {}
}
inline bool m2_tier1_is_multistream() noexcept { return g_live_tier1_decoders.load(std::memory_order_relaxed) > 36u; }
inline bool m2_tier1_is_cold_sfu(uint32_t w) noexcept {
    return (w >= 512u) && (g_live_tier1_decoders.load(std::memory_order_relaxed) > 16u);
}
inline void m2_tier0_inc_live() noexcept { g_live_tier0_decoders.fetch_add(1u, std::memory_order_relaxed); }
inline void m2_tier0_dec_live() noexcept {
    uint32_t cur = g_live_tier0_decoders.load(std::memory_order_relaxed);
    while (cur > 0u && !g_live_tier0_decoders.compare_exchange_weak(cur, cur - 1u, std::memory_order_relaxed)) {}
}
inline bool m2_tier0_is_cold_sfu() noexcept {
    return g_live_tier0_decoders.load(std::memory_order_relaxed) > 16u;
}
#else
inline void m2_tier0_inc_live() noexcept {}
inline void m2_tier0_dec_live() noexcept {}
inline bool m2_tier0_is_cold_sfu() noexcept { return false; }
inline void m2_tier1_inc_live() noexcept {}
inline void m2_tier1_dec_live() noexcept {}
inline bool m2_tier1_is_multistream() noexcept { return false; }
inline bool m2_tier1_is_cold_sfu(uint32_t) noexcept { return false; }
#endif

inline void reset_m2_state(M2Decoder* dec, uint64_t new_session_epoch, bool initial_init = true) noexcept {
    dec->opts.session_epoch = new_session_epoch;
    if (!initial_init &&
        !dec->has_any_event &&
        dec->deferred_count == 0u &&
        dec->delivery_count == 0u &&
        !dec->pending_replay_inconsistent) {
        dec->stats = M2DecCounters{};
        return;
    }
    if (initial_init) {
        std::memset(dec->ring_tags, 0, static_cast<size_t>(dec->ring_alloc_slots) * sizeof(RingTag));
    } else {
        if (dec->high_end >= static_cast<uint64_t>(dec->ring_cap)) {
            std::memset(dec->ring_tags, 0, static_cast<size_t>(dec->ring_cap) * sizeof(RingTag));
        } else if (dec->high_end > 0u) {
            std::memset(dec->ring_tags, 0, static_cast<size_t>(dec->high_end) * sizeof(RingTag));
        }
        if (dec->ring_alloc_slots > dec->ring_cap) {
            std::memset(dec->ring_tags + dec->ring_cap, 0,
                        static_cast<size_t>(dec->ring_alloc_slots - dec->ring_cap) * sizeof(RingTag));
        }
    }
    if (dec->def_cap > 0u && (initial_init || dec->def_active_mask != 0u)) {
        std::memset(dec->def_tags, 0, static_cast<size_t>(dec->def_cap) * sizeof(DeferredTag));
    }
    if (initial_init) {
        std::memset(dec->piv_meta, 0, static_cast<size_t>(dec->u_cap) * sizeof(PivotMeta));
        for (uint32_t p = 0u; p < dec->u_cap; ++p) {
            dec->piv_meta[p].piv_var = kInvalidIdx;
            dec->piv_meta[p].rhs_ring_slot = kInvalidIdx;
        }
        std::memset(dec->var_meta, 0, static_cast<size_t>(dec->v_max) * sizeof(VarMeta));
        for (uint32_t v = 0u; v < dec->v_max; ++v) {
            dec->var_meta[v].piv_row = kInvalidIdx;
        }
        std::memset(dec->rref, 0,
                    static_cast<size_t>(dec->u_cap) * static_cast<size_t>(dec->v_max) * sizeof(uint32_t));
        std::memset(dec->row_free_mask, 0,
                    static_cast<size_t>(dec->u_cap) * static_cast<size_t>(dec->v_words) * sizeof(uint64_t));
        std::memset(dec->col_piv_mask, 0,
                    static_cast<size_t>(dec->v_max) * static_cast<size_t>(dec->u_words) * sizeof(uint64_t));
        for (uint32_t i = 0u; i < dec->hash_cap; ++i) {
            dec->var_hash[i] = kInvalidIdx;
        }
        if (dec->panel_dirty_mask != nullptr) {
            std::memset(panel_dirty_mask_ptr(dec), 0, static_cast<size_t>(dec->u_words) * sizeof(uint64_t));
        }
        // Small decoders reserve no factor panel after scalar_scratch.
        if (const size_t count = panel_factor_count(dec->u_cap); count != 0u) {
            std::memset(panel_facs_ptr(dec), 0, count * sizeof(uint32_t));
        }
    } else {
        if (panel_factor_count(dec->u_cap) != 0u && dec->panel_dirty_mask != nullptr) {
            uint64_t* const pdirty = panel_dirty_mask_ptr(dec);
            uint32_t* const pfacs = panel_facs_ptr(dec);
            for (uint32_t ui = 0u; ui < dec->u_hi_words; ++ui) {
                uint64_t dm = pdirty[ui];
                pdirty[ui] = 0u;
                const uint32_t pb = ui << 6u;
                while (dm != 0u) {
                    const uint32_t p = pb + ctz64_baseline(dm);
                    dm &= (dm - 1ULL);
                    std::memset(pfacs + static_cast<size_t>(p) * 8u, 0, 8u * sizeof(uint32_t));
                }
            }
        }
        for (uint32_t i = 0u; i < dec->delivery_count; ++i) {
            const DeliveryEntry& e = dec->delivery_q[dec->delivery_head + i];
            if (static_cast<DeliverySlotKind>(e.slot_kind) == DeliverySlotKind::PivotRhs &&
                e.slot_idx < dec->u_cap) {
                release_pivot_rhs_ring_slot(dec, e.slot_idx);
                dec->piv_meta[e.slot_idx] = PivotMeta{};
                dec->piv_meta[e.slot_idx].piv_var = kInvalidIdx;
                dec->piv_meta[e.slot_idx].rhs_ring_slot = kInvalidIdx;
            }
        }
        for (uint32_t ui = 0u; ui < dec->u_hi_words; ++ui) {
            uint64_t pm = dec->active_piv_mask[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                uint64_t* rmask = row_mask_ptr(dec, p);
                uint32_t* prow = rref_row_ptr(dec, p);
                const uint16_t pv = dec->piv_meta[p].piv_var;
                if (pv < dec->v_max) {
                    prow[pv] = 0u;
                }
                for (uint32_t wi = 0u; wi < dec->v_hi_words; ++wi) {
                    uint64_t rw = rmask[wi];
                    rmask[wi] = 0u;
                    const uint32_t vb = wi << 6u;
                    while (rw != 0u) {
                        const uint32_t v = vb + ctz64_baseline(rw);
                        rw &= (rw - 1ULL);
                        prow[v] = 0u;
                    }
                }
                release_pivot_rhs_ring_slot(dec, p);
                dec->piv_meta[p] = PivotMeta{};
                dec->piv_meta[p].piv_var = kInvalidIdx;
                dec->piv_meta[p].rhs_ring_slot = kInvalidIdx;
            }
        }
        for (uint32_t vi = 0u; vi < dec->v_hi_words; ++vi) {
            uint64_t vm = dec->active_var_mask[vi];
            const uint32_t v_base = vi << 6u;
            while (vm != 0u) {
                const uint32_t v = v_base + ctz64_baseline(vm);
                vm &= (vm - 1ULL);
                std::memset(col_mask_ptr(dec, v), 0, static_cast<size_t>(dec->u_hi_words) * sizeof(uint64_t));
                dec->var_meta[v] = VarMeta{};
                dec->var_meta[v].piv_row = kInvalidIdx;
            }
        }
        if (dec->active_vars > 0u) {
            for (uint32_t i = 0u; i < dec->hash_cap; ++i) {
                dec->var_hash[i] = kInvalidIdx;
            }
        }
    }
    const size_t dirty_bwords =
        (initial_init || dec->bit_hi >= static_cast<uint64_t>(dec->bit_cap))
            ? static_cast<size_t>(dec->bit_words)
            : static_cast<size_t>((dec->bit_hi + 63ULL) >> 6u);
    if (dirty_bwords > 0u) {
        std::memset(dec->known_bits, 0, dirty_bwords * sizeof(uint64_t));
    }
    if (initial_init) {
        std::memset(dec->cache_bits, 0, static_cast<size_t>(dec->bit_words) * sizeof(uint64_t));
        std::memset(dec->delivery_q, 0, (static_cast<size_t>(dec->u_cap) + 1u) * sizeof(DeliveryEntry));
    } else {
        if (dec->cache_hi > 0u) {
            const size_t cache_bwords =
                (dec->cache_hi >= static_cast<uint64_t>(dec->bit_cap))
                    ? static_cast<size_t>(dec->bit_words)
                    : static_cast<size_t>((dec->cache_hi + 63ULL) >> 6u);
            std::memset(dec->cache_bits, 0, cache_bwords * sizeof(uint64_t));
        }
        if (dec->delivery_count > 0u) {
            std::memset(dec->delivery_q + dec->delivery_head, 0,
                        static_cast<size_t>(dec->delivery_count) * sizeof(DeliveryEntry));
        }
    }

    const uint32_t u_lim = initial_init ? dec->u_words : dec->u_hi_words;
    for (uint32_t ui = 0u; ui < u_lim; ++ui) {
        dec->active_piv_mask[ui] = 0u;
        const uint32_t base_p = ui << 6u;
        const uint32_t rem_p = (dec->u_cap > base_p) ? (dec->u_cap - base_p) : 0u;
        dec->free_piv_mask[ui] =
            (rem_p >= 64u) ? ~uint64_t{0u} : ((rem_p == 0u) ? 0ULL : ((uint64_t{1u} << rem_p) - 1ULL));
    }
    const uint32_t v_lim = initial_init ? dec->v_words : dec->v_hi_words;
    for (uint32_t vi = 0u; vi < v_lim; ++vi) {
        dec->active_var_mask[vi] = 0u;
        const uint32_t base_v = vi << 6u;
        const uint32_t rem_v = (dec->v_max > base_v) ? (dec->v_max - base_v) : 0u;
        dec->free_var_slot_mask[vi] =
            (rem_v >= 64u) ? ~uint64_t{0u} : ((rem_v == 0u) ? 0ULL : ((uint64_t{1u} << rem_v) - 1ULL));
    }

    dec->has_any_event = false;
    dec->high_end = 0u;
    dec->bit_hi = 0u;
    dec->known_contig_end = 0u;
    dec->min_active_var_seq = std::numeric_limits<uint64_t>::max();
    dec->min_active_seq_valid = true;
    dec->active_pivots = 0u;
    dec->active_vars = 0u;
    dec->deferred_count = 0u;
    dec->delivery_head = 0u;
    dec->delivery_count = 0u;
    dec->transient_pinned = false;
    if (dec->has_r4_profile && dec->cache_slots > 0u && dec->cache_data != nullptr) {
        if (initial_init || !dec->cache_valid || dec->cache_count > 0u) {
            std::memset(dec->cache_bits, 0, static_cast<size_t>(dec->bit_words) * sizeof(uint64_t));
            if (dec->row_plan != nullptr) {
                dec->row_plan->lazy_all3_crt = (dec->crt.tier == 1u) && m2_tier1_is_multistream();
            }
            const bool is_lazy3 = (dec->row_plan != nullptr && dec->row_plan->lazy_all3_crt);
            const bool always_crt = (!is_lazy3) && ((dec->crt.tier != 0u) || (dec->crt.m0 == 7u) || (dec->dispatch_isa != StreamIsa::Avx512Gfni));
            if (is_lazy3 || (!always_crt && !initial_init && !dec->crt_cache_dirty)) {
                std::memset(dec->cache_data, 0, 4u * dec->coded_bytes);
                dec->crt_cache_dirty = false;
            } else {
                const size_t active_slots = static_cast<size_t>(dec->crt.crt_slots) + 4u;
                std::memset(dec->cache_data, 0, active_slots * dec->coded_bytes);
                dec->crt_cache_dirty = false;
            }
        }
        if (dec->row_plan != nullptr) {
            std::memset(dec->row_plan->crt_pop_bits, 0, sizeof(dec->row_plan->crt_pop_bits));
        }
        dec->cache_valid = true;
        dec->crt_cache_valid = (dec->crt.tier != 0u) || (dec->crt.m0 == 7u) || (dec->dispatch_isa != StreamIsa::Avx512Gfni);
        dec->cache_lo = 0u;
        dec->cache_hi = 0u;
        dec->cache_count = 0u;
    } else {
        dec->cache_valid = false;
        dec->crt_cache_valid = false;
        dec->cache_lo = std::numeric_limits<uint64_t>::max();
        dec->cache_hi = 0u;
        dec->cache_count = 0u;
    }
    dec->exact_fixed_framing =
        (dec->opts.flags & (SERVAL_V2_FLAG_FRAMED_VARLEN | SERVAL_V2_FLAG_FIXED_PADDED)) == 0u;
    dec->rhs_rover = 0u;

    dec->ring_anchor_seq = 0u;
    dec->ring_anchor_slot = 0u;
    dec->def_active_mask = 0u;
    dec->frozen_streak = 0u;
    dec->pending_replay_inconsistent = false;
    dec->deferred_replay_pending = false;
    dec->panel_count = 0u;
    dec->lazy_rhs_count = 0u;
    dec->ring_pf_cold = (dec->crt.tier == 0u) && m2_tier0_is_cold_sfu();
    dec->u_hi_words = 1u;
    dec->v_hi_words = 1u;
    dec->stats = M2DecCounters{};
}

SERVAL_NOINLINE void unlink_pivot_row(M2Decoder* dec,
                                       uint32_t p,
                                       bool pin_for_delivery,
                                       bool gc_unreferenced_free) noexcept {
    PivotMeta& pm = dec->piv_meta[p];
    const uint16_t pv = pm.piv_var;
    uint32_t* prow = rref_row_ptr(dec, p);
    uint64_t* rmask = row_mask_ptr(dec, p);

    if (pv < dec->v_max) {
        prow[pv] = 0u;
    }
    const uint32_t vw_lim = dec->v_hi_words;
    for (uint32_t wi = 0u; wi < vw_lim; ++wi) {
        uint64_t w = rmask[wi];
        if (w == 0u) {
            continue;
        }
        rmask[wi] = 0u;
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t v = base + ctz64_baseline(w);
            w &= (w - 1ULL);
            prow[v] = 0u;
            bit_clear(col_mask_ptr(dec, v), p);
            if (dec->var_meta[v].ref_count > 0u) {
                --dec->var_meta[v].ref_count;
            }
            if (gc_unreferenced_free &&
                dec->var_meta[v].state == static_cast<uint8_t>(VarState::Free) &&
                dec->var_meta[v].ref_count == 0u) {
                free_var_slot(dec, static_cast<uint16_t>(v));
            }
        }
    }

    pm.valid = 0u;
    pm.pinned_delivery = pin_for_delivery ? 1u : 0u;
    pm.piv_var = kInvalidIdx;
    pm.free_nnz = 0u;
    bit_clear(dec->active_piv_mask, p);
    if (!pin_for_delivery) {
        release_pivot_rhs_ring_slot(dec, p);
        bit_set(dec->free_piv_mask, p);
    }
    if (dec->active_pivots > 0u) {
        --dec->active_pivots;
    }
    if (dec->active_pivots == 0u) {
        dec->u_hi_words = 1u;
    } else {
        while (dec->u_hi_words > 1u && dec->active_piv_mask[dec->u_hi_words - 1u] == 0u) {
            --dec->u_hi_words;
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#define SERVAL_M2_SCALAR_COMPACT __attribute__((noinline, optimize("Os")))
#define SERVAL_M2_HOT_ALIGN64 __attribute__((aligned(64)))
#elif defined(__clang__)
#define SERVAL_M2_SCALAR_COMPACT __attribute__((noinline, minsize))
#define SERVAL_M2_HOT_ALIGN64 __attribute__((aligned(64)))
#else
#define SERVAL_M2_SCALAR_COMPACT SERVAL_NOINLINE_NOVEC
#define SERVAL_M2_HOT_ALIGN64
#endif
SERVAL_M2_SCALAR_COMPACT void flush_lazy_rhs_batch(M2Decoder* dec) noexcept;

SERVAL_M2_SCALAR_COMPACT void flush_m2_panel(M2Decoder* dec, const uint8_t* extra_src = nullptr) noexcept {
    if (dec->panel_count >= 8u && extra_src != nullptr) {
        flush_m2_panel(dec, nullptr);
    }
    const uint32_t b = dec->panel_count;
    const uint32_t b_tot = b + ((extra_src != nullptr) ? 1u : 0u);
    if (b_tot == 0u) {
        return;
    }
    const uint16_t* const ppivs = panel_pivs_ptr(dec);
    uint64_t* const pdirty = panel_dirty_mask_ptr(dec);
    uint32_t* const pfacs = panel_facs_ptr(dec);
    const size_t S = dec->coded_bytes;
    const uint32_t uw = dec->u_hi_words;

    const uint8_t* psrcs[9];
    for (uint32_t m = 0u; m < b; ++m) {
        psrcs[m] = rhs_slot_ptr(dec, ppivs[m]);
    }
    if (extra_src != nullptr) {
        psrcs[b] = extra_src;
    }

    if (b_tot == 1u) {
        uint8_t* dsts[64];
        uint32_t facs[64];
        uint32_t cnt = 0u;
        for (uint32_t ui = 0u; ui < uw; ++ui) {
            uint64_t dm = pdirty[ui];
            pdirty[ui] = 0u;
            const uint32_t p_base = ui << 6u;
            while (dm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(dm);
                dm &= (dm - 1ULL);
                uint32_t* const fp = pfacs + static_cast<size_t>(p) * 8u;
                const uint32_t f0 = fp[0];
                fp[0] = 0u;
                if (f0 != 0u) {
                    dsts[cnt] = rhs_slot_ptr(dec, p);
                    facs[cnt] = f0;
                    if (++cnt == 64u) {
                        batch_matmul_gf32_1src(dec->dispatch_isa, dsts, cnt, psrcs[0], facs, S, /*accumulate=*/true);
                        cnt = 0u;
                    }
                }
            }
        }
        if (cnt > 0u) {
            batch_matmul_gf32_1src(dec->dispatch_isa, dsts, cnt, psrcs[0], facs, S, /*accumulate=*/true);
        }
        dec->panel_count = 0u;
        return;
    }

    for (uint32_t ui = 0u; ui < uw; ++ui) {
        uint64_t dm = pdirty[ui];
        if (dm == 0u) continue;
        for (uint32_t m = 0u; m < b; ++m) {
            if ((ppivs[m] >> 6u) == ui) {
                dm &= ~(1ULL << (ppivs[m] & 63u));
            }
        }
        const uint32_t p_base = ui << 6u;
        while (dm != 0u) {
            const uint32_t p = p_base + ctz64_baseline(dm);
            dm &= (dm - 1ULL);
            bit_clear(pdirty, p);
            uint32_t* const fp = pfacs + static_cast<size_t>(p) * 8u;
            const uint8_t* row_srcs[9];
            uint32_t row_facs[9];
            uint32_t nz = 0u;
            for (uint32_t m = 0u; m < b_tot; ++m) {
                const uint32_t fm = fp[m];
                fp[m] = 0u;
                if (fm != 0u) {
                    row_srcs[nz] = psrcs[m];
                    row_facs[nz] = fm;
                    ++nz;
                }
            }
            if (nz > 0u) {
                batch_matmul_gf32_1dst(dec->dispatch_isa, rhs_slot_ptr(dec, p), row_srcs, nz, row_facs, S, /*accumulate=*/true);
            }
        }
    }

    for (uint32_t m = 0u; m < b; ++m) {
        const uint32_t pm_slot = ppivs[m];
        if (!bit_test(pdirty, pm_slot)) {
            continue;
        }
        bit_clear(pdirty, pm_slot);
        uint32_t* const fp = pfacs + static_cast<size_t>(pm_slot) * 8u;
        const uint8_t* row_srcs[9];
        uint32_t row_facs[9];
        uint32_t nz = 0u;
        fp[m] = 0u;
        for (uint32_t t = m + 1u; t < b_tot; ++t) {
            const uint32_t ft = fp[t];
            fp[t] = 0u;
            if (ft != 0u) {
                row_srcs[nz] = psrcs[t];
                row_facs[nz] = ft;
                ++nz;
            }
        }
        if (nz > 0u) {
            batch_matmul_gf32_1dst(dec->dispatch_isa, rhs_slot_ptr(dec, pm_slot), row_srcs, nz, row_facs, S, /*accumulate=*/true);
        }
    }
    dec->panel_count = 0u;
}

SERVAL_NOINLINE_NOVEC void sort_deliveries_by_seq(M2Decoder* dec) noexcept {
    const uint32_t n = dec->delivery_count;
    DeliveryEntry* const q = dec->delivery_q;
    auto copy_entry = [](DeliveryEntry& dst, const DeliveryEntry& src) noexcept {
        dst.seq = src.seq;
        dst.pkt_len = src.pkt_len;
        dst.slot_idx = src.slot_idx;
        dst.slot_kind = src.slot_kind;
        dst.pad = 0u;
    };
    if (n <= 64u) {
        for (uint32_t i = 1u; i < n; ++i) {
            const uint64_t k_seq = q[i].seq;
            const uint32_t k_len = q[i].pkt_len;
            const uint16_t k_idx = q[i].slot_idx;
            const uint8_t k_kind = q[i].slot_kind;
            uint32_t j = i;
            while (j > 0u && q[j - 1u].seq > k_seq) {
                copy_entry(q[j], q[j - 1u]);
                --j;
            }
            q[j].seq = k_seq;
            q[j].pkt_len = k_len;
            q[j].slot_idx = k_idx;
            q[j].slot_kind = k_kind;
            q[j].pad = 0u;
        }
        return;
    }
    auto sift_down = [&](uint32_t start, uint32_t end) noexcept {
        uint32_t root = start;
        const uint64_t v_seq = q[root].seq;
        const uint32_t v_len = q[root].pkt_len;
        const uint16_t v_idx = q[root].slot_idx;
        const uint8_t v_kind = q[root].slot_kind;
        for (;;) {
            uint32_t child = (root << 1u) + 1u;
            if (child >= end) break;
            if (child + 1u < end && q[child].seq < q[child + 1u].seq) {
                ++child;
            }
            if (v_seq >= q[child].seq) break;
            copy_entry(q[root], q[child]);
            root = child;
        }
        q[root].seq = v_seq;
        q[root].pkt_len = v_len;
        q[root].slot_idx = v_idx;
        q[root].slot_kind = v_kind;
        q[root].pad = 0u;
    };
    for (uint32_t i = (n >> 1u); i > 0u; --i) {
        sift_down(i - 1u, n);
    }
    for (uint32_t end = n - 1u; end > 0u; --end) {
        const uint64_t t_seq = q[0].seq;
        const uint32_t t_len = q[0].pkt_len;
        const uint16_t t_idx = q[0].slot_idx;
        const uint8_t t_kind = q[0].slot_kind;
        copy_entry(q[0], q[end]);
        q[end].seq = t_seq;
        q[end].pkt_len = t_len;
        q[end].slot_idx = t_idx;
        q[end].slot_kind = t_kind;
        q[end].pad = 0u;
        sift_down(0u, end);
    }
}

void enqueue_delivery(M2Decoder* dec,
                      uint64_t seq,
                      DeliverySlotKind kind,
                      uint16_t slot_idx) noexcept {
    if (dec->delivery_count > dec->u_cap) {
        return;
    }
    DeliveryEntry& e = dec->delivery_q[dec->delivery_count++];
    e.seq = seq;
    e.pkt_len = dec->opts.packet_bytes;
    e.slot_idx = slot_idx;
    e.slot_kind = static_cast<uint8_t>(kind);
    e.pad = 0u;
    ++dec->stats.total_recovered;
}

[[nodiscard]] SERVAL_FORCE_INLINE bool validate_m2_recovered_framing(const M2Decoder* dec,
                                                                     const uint8_t* src_ptr) noexcept {
    if (SERVAL_LIKELY((dec->opts.flags & (SERVAL_V2_FLAG_FRAMED_VARLEN | SERVAL_V2_FLAG_FIXED_PADDED)) == 0u)) {
        return true;
    }
    if ((dec->opts.flags & SERVAL_V2_FLAG_FRAMED_VARLEN) != 0u) {
        if (dec->coded_bytes < 4u) {
            return false;
        }
        const uint32_t raw_len = load_le32(src_ptr);
        const size_t tail_off = 4u + static_cast<size_t>(raw_len);
        if (raw_len > dec->opts.max_source_bytes ||
            tail_off > dec->coded_bytes ||
            !is_all_zero_bytes(src_ptr + tail_off, dec->coded_bytes - tail_off)) {
            return false;
        }
    } else if ((dec->opts.flags & SERVAL_V2_FLAG_FIXED_PADDED) != 0u) {
        const size_t fixed_len = static_cast<size_t>(dec->opts.max_source_bytes);
        if (fixed_len > dec->coded_bytes ||
            !is_all_zero_bytes(src_ptr + fixed_len, dec->coded_bytes - fixed_len)) {
            return false;
        }
    }
    return true;
}

inline void harvest_one_determined_pivot(M2Decoder* dec, uint32_t p) noexcept {
    PivotMeta& pm = dec->piv_meta[p];
    if (pm.valid == 0u || pm.free_nnz != 0u) {
        return;
    }
    const uint16_t pv = pm.piv_var;
    const uint64_t seq = pm.piv_seq;
    const uint16_t rslot = pm.rhs_ring_slot;
    const bool frame_ok = validate_m2_recovered_framing(dec, rhs_slot_ptr(dec, p));
    const uint32_t nat_slot = ring_slot_fast(dec, seq);
    const uint64_t retain_floor =
        (dec->high_end > static_cast<uint64_t>(dec->ring_cap))
            ? (dec->high_end - static_cast<uint64_t>(dec->ring_cap))
            : 0u;
    if (SERVAL_LIKELY(frame_ok && rslot == nat_slot && seq >= retain_floor)) {
        // Zero-memcpy natural-slot recovery: payload is ALREADY in ring_data[nat_slot]!
        unlink_pivot_row(dec, p, /*pin_for_delivery=*/false, /*gc_unreferenced_free=*/false);
        free_var_slot(dec, pv);
        if (seq >= dec->bit_hi) {
            advance_known_bits_horizon(dec, seq + 1u);
        }
        RingTag& tag = dec->ring_tags[nat_slot];
        tag.seq = seq;
        tag.valid = 1u;
        tag.pinned_delivery = 1u;
        dec->ring_anchor_seq = seq;
        dec->ring_anchor_slot = nat_slot;
        if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
            seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
            bit_set(dec->known_bits, static_cast<uint32_t>(seq) & dec->bit_mask);
            if (seq == dec->known_contig_end) {
                if (SERVAL_LIKELY(seq + 1u == dec->bit_hi)) {
                    dec->known_contig_end = dec->bit_hi;
                } else {
                    advance_known_contig_end(dec);
                }
            }
        }
        enqueue_delivery(dec, seq, DeliverySlotKind::Ring, static_cast<uint16_t>(nat_slot));
        return;
    }
    // Detached slot or framing-invalid fallback
    if (SERVAL_LIKELY(frame_ok)) {
        ring_store_if_not_older(dec, seq, rhs_slot_ptr(dec, p));
    }
    unlink_pivot_row(dec, p, /*pin_for_delivery=*/true, /*gc_unreferenced_free=*/false);
    free_var_slot(dec, pv);
    enqueue_delivery(dec, seq, DeliverySlotKind::PivotRhs, static_cast<uint16_t>(p));
}

SERVAL_NOINLINE void harvest_determined_mask(M2Decoder* dec,
                                             const uint64_t* det_mask,
                                             uint32_t uw_bound = 0u) noexcept {
    const uint32_t uw = (uw_bound == 0u || uw_bound > dec->u_words) ? dec->u_words : uw_bound;
    for (uint32_t ui = 0u; ui < uw; ++ui) {
        uint64_t dm = det_mask[ui];
        const uint32_t p_base = ui << 6u;
        while (dm != 0u) {
            const uint32_t p = p_base + ctz64_baseline(dm);
            dm &= (dm - 1ULL);
            harvest_one_determined_pivot(dec, p);
        }
    }
}

// ============================================================================
// Serval v3 Known-Source Cache (Tiered Coprime Pure-XOR CRT + 4 Odd GF(2^16) Moments)
//   - Zero bank transitions (cache is invariant across all repair_ord in [0, 2^63)!)
//   - Lazy incremental symmetric-difference patching on add_repair (0 work on add_source!)
// ============================================================================

template <typename Fn>
inline void for_each_set_in_range(const uint64_t* bits_arr,
                                  uint32_t bit_mask,
                                  uint64_t lo,
                                  uint64_t hi,
                                  Fn&& fn) noexcept {
    uint64_t cur = lo;
    while (cur < hi) {
        const uint32_t pos = static_cast<uint32_t>(cur) & bit_mask;
        const uint32_t wi = pos >> 6u;
        const uint32_t lo_b = pos & 63u;
        const uint64_t rem = hi - cur;
        const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                  ? static_cast<uint32_t>(rem)
                                  : (64u - lo_b);
        const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
        uint64_t w = (bits_arr[wi] & seg_mask) >> lo_b;
        while (w != 0u) {
            const uint32_t b = ctz64_baseline(w);
            w &= (w - 1ULL);
            fn(cur + static_cast<uint64_t>(b));
        }
        cur += take;
    }
}

inline void m2_ensure_crt_slots(M2Decoder* dec,
                                const uint8_t* crt_base,
                                const uint16_t* s0,
                                const uint16_t* s1,
                                const uint16_t* s2,
                                uint32_t cnt,
                                size_t S) noexcept {
    (void)S;
    if (dec->crt.tier == 0u || cnt == 0u || crt_base == nullptr) return;
    uint64_t* const pop = dec->row_plan->crt_pop_bits;
    const bool already_full = (dec->crt.tier == 1u)
        ? ((pop[0] & pop[1] & pop[2]) == ~UINT64_C(0))
        : ((pop[0] & pop[1] & pop[2] & pop[3] & pop[4] & pop[5]) == ~UINT64_C(0));
    if (SERVAL_LIKELY(already_full)) return;
    auto touch = [&](uint16_t sl) noexcept {
        if (sl != 0xFFFFu) pop[sl >> 6u] |= (UINT64_C(1) << (sl & 63u));
    };
    for (uint32_t k = 0u; k < cnt; ++k) {
        if (s0) touch(s0[k]);
        if (s1) touch(s1[k]);
        if (s2) touch(s2[k]);
    }
}


static constexpr uint64_t kInv63Mod2_64 = UINT64_C(0xEFBEFBEFBEFBEFBF);
static constexpr uint64_t kInv65Mod2_64 = UINT64_C(0x0FC0FC0FC0FC0FC1);
static_assert(UINT64_C(63) * kInv63Mod2_64 == UINT64_C(1));
static_assert(UINT64_C(65) * kInv65Mod2_64 == UINT64_C(1));

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, noclone))
#else
SERVAL_NOINLINE_NOVEC
#endif
void m2_eval_tier1_all3_lazy_into_rhs(M2Decoder* dec,
                                                            uint8_t* crt_base,
                                                            uint64_t target_lo,
                                                            uint64_t target_hi,
                                                            uint8_t* out_rhs,
                                                            bool prefer_readonly = false,
                                                            const uint8_t** fuse_g16_ptrs = nullptr,
                                                            uint16_t* fuse_g16_c16 = nullptr,
                                                            uint32_t* io_fuse_g16_cnt = nullptr,
                                                            bool run_mom_eval = false,
                                                            const uint8_t* wire_or_null = nullptr,
                                                            uint8_t* mom_base = nullptr,
                                                            const uint8_t* const* p_ptrs = nullptr,
                                                            const uint16_t* p_yp = nullptr,
                                                            uint32_t p_cnt = 0u) noexcept {
    if (target_lo >= target_hi) {
        if (run_mom_eval) {
            dispatch_stream_v3_eval_cache(dec->dispatch_isa, out_rhs, wire_or_null, nullptr, nullptr,
                                          nullptr, 0u, mom_base, dec->row_plan->wm16,
                                          p_ptrs, nullptr, nullptr, nullptr, p_yp, p_cnt, dec->coded_bytes, false);
        } else if (io_fuse_g16_cnt != nullptr) {
            if (*io_fuse_g16_cnt > 0u) {
                dispatch_stream_dot_gf16_1dst(dec->dispatch_isa, out_rhs, fuse_g16_ptrs, fuse_g16_c16, *io_fuse_g16_cnt, dec->coded_bytes, false);
            } else {
                std::memset(out_rhs, 0, dec->coded_bytes);
            }
        }
        return;
    }
    V3RowPlan& plan = *dec->row_plan;
    if (!dec->crt_cache_valid) {
        plan.crt_pop_bits[0] = 0ULL;
        plan.crt_pop_bits[1] = 0ULL;
        plan.crt_pop_bits[2] = 0ULL;
        dec->crt_cache_valid = true;
    }
    const size_t S = dec->coded_bytes;
    const uint32_t bmask = dec->bit_mask;
    const bool bits_ok = !(dec->bit_hi > static_cast<uint64_t>(dec->bit_cap) &&
                           target_lo < dec->bit_hi - static_cast<uint64_t>(dec->bit_cap));
    const uint64_t scan_hi = (bits_ok && target_hi > dec->bit_hi) ? dec->bit_hi : target_hi;
    const uint64_t bit_floor = (dec->bit_hi > static_cast<uint64_t>(dec->bit_cap))
                                   ? (dec->bit_hi - static_cast<uint64_t>(dec->bit_cap))
                                   : 0ULL;

    uint32_t ws_r0 = 0u, ws_r1 = 0u, ws_r2 = 0u;
    v3_crt_residues(dec->crt, target_lo, ws_r0, ws_r1, ws_r2);
    const uint64_t q_ws0 = (target_lo - static_cast<uint64_t>(ws_r0)) * kInv63Mod2_64;
    const uint64_t q_ws1 = target_lo >> 6u;
    const uint64_t q_ws2 = (target_lo - static_cast<uint64_t>(ws_r2)) * kInv65Mod2_64;

    const uint32_t eval_cnt = static_cast<uint32_t>(dec->crt.taps) * 3u;
    using DirtyOp1 = V3LazyDirtyOp1;
    using DirtyOp2 = V3LazyDirtyOp2;
    using DirtyOpVar = V3LazyDirtyOpVar;
    const uint8_t** const all_xor_ptrs = plan.lazy_xor_ptrs;
    uint16_t total_xors = 0u;
    DirtyOp1* const ops1 = plan.lazy_ops1;
    uint32_t n_ops1 = 0u;
    DirtyOp2* const ops2 = plan.lazy_ops2;
    uint32_t n_ops2 = 0u;
    DirtyOpVar* const ops_var = plan.lazy_ops_var;
    uint32_t n_var = 0u;
    uint32_t n_new_init = 0u;

    const uint8_t** const unch_ptrs = plan.lazy_unch_ptrs;
    uint8_t* const unch_cf = plan.lazy_unch_cf;
    uint32_t n_unch = 0u;
    auto ro_has_room = [&](uint32_t need) noexcept -> bool {
        const uint32_t f_avail = (io_fuse_g16_cnt != nullptr && *io_fuse_g16_cnt < 64u)
                                     ? (64u - *io_fuse_g16_cnt)
                                     : 0u;
        const uint32_t u_avail = (n_unch < 96u) ? (96u - n_unch) : 0u;
        return need <= (f_avail + u_avail);
    };
    auto push_ro = [&](const uint8_t* ptr, uint8_t c8) noexcept {
        if (io_fuse_g16_cnt != nullptr && *io_fuse_g16_cnt < 64u) {
            const uint32_t idx = (*io_fuse_g16_cnt)++;
            fuse_g16_ptrs[idx] = ptr;
            fuse_g16_c16[idx] = static_cast<uint16_t>(c8);
        } else {
            unch_ptrs[n_unch] = ptr;
            unch_cf[n_unch] = c8;
            ++n_unch;
        }
    };

    for (uint32_t i = 0u; i < eval_cnt; ++i) {
#if defined(__GNUC__) || defined(__clang__)
        if (i + 3u < eval_cnt) {
            const uint16_t pf_sl = plan.eval_slots[i + 3u];
            __builtin_prefetch(&plan.crt_q_lo[pf_sl], 0, 3);
            __builtin_prefetch(&plan.crt_q_mask[pf_sl], 0, 3);
        }
#endif
        const uint16_t sl = plan.eval_slots[i];
        const uint8_t cf = plan.eval_coeffs[i];
        if (cf == 0u) continue;

        uint32_t m = 63u, r = sl, ws_r = ws_r0;
        uint64_t q_ws = q_ws0;
        if (sl >= 127u) {
            m = 65u; r = static_cast<uint32_t>(sl - 127u); ws_r = ws_r2; q_ws = q_ws2;
        } else if (sl >= 63u) {
            m = 64u; r = static_cast<uint32_t>(sl - 63u); ws_r = ws_r1; q_ws = q_ws1;
        }
        const uint64_t s_first = target_lo + static_cast<uint64_t>((r >= ws_r) ? (r - ws_r) : (r + m - ws_r));
        const uint64_t q_first = q_ws + static_cast<uint64_t>(r < ws_r ? 1u : 0u);

        uint64_t want = 0ULL;
        uint32_t bit_idx = 0u;
        if (bits_ok) {
            if (m == 64u) {
                const uint32_t bo = static_cast<uint32_t>(s_first) & 63u;
                uint32_t wi = (static_cast<uint32_t>(s_first) & bmask) >> 6u;
                const uint32_t wmask = dec->bit_words - 1u;
                for (uint64_t s = s_first; s < scan_hi; s += 64ULL, ++bit_idx) {
                    want |= ((dec->known_bits[wi] >> bo) & UINT64_C(1)) << bit_idx;
                    wi = (wi + 1u) & wmask;
                }
            } else {
                for (uint64_t s = s_first; s < scan_hi; s += m, ++bit_idx) {
                    const uint32_t pos = static_cast<uint32_t>(s) & bmask;
                    want |= ((dec->known_bits[pos >> 6u] >> (pos & 63u)) & UINT64_C(1)) << bit_idx;
                }
            }
        } else {
            for (uint64_t s = s_first; s < target_hi; s += m, ++bit_idx) {
                const uint32_t rs = ring_slot_fast(dec, s);
                if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                    want |= (UINT64_C(1) << bit_idx);
                }
            }
        }

        const uint32_t p_wi = sl >> 6u;
        const uint64_t p_bit = (UINT64_C(1) << (sl & 63u));
        if (want == 0ULL) {
            plan.crt_pop_bits[p_wi] &= ~p_bit;
            plan.crt_q_mask[sl] = 0ULL;
            continue;
        }

        const bool was_init = ((plan.crt_pop_bits[p_wi] & p_bit) != 0ULL) && (plan.crt_q_mask[sl] != 0ULL);
        const uint32_t want_pop = popcount64_baseline(want);
        const uint32_t ro_pop_lim = prefer_readonly ? 4u : ((n_new_init >= 5u) ? 3u : 2u);
        if (!was_init && want_pop <= ro_pop_lim && ro_has_room(want_pop)) {
            uint64_t wm = want;
            while (wm != 0ULL) {
                const uint32_t b = ctz64_baseline(wm);
                wm &= (wm - 1ULL);
                const uint64_t s = (q_first + static_cast<uint64_t>(b)) * static_cast<uint64_t>(m) + static_cast<uint64_t>(r);
                push_ro(ring_slot_ptr(dec, ring_slot_fast(dec, s)), cf);
            }
            continue;
        }

        uint8_t* const dst_slot = crt_base + static_cast<size_t>(sl) * S;
        const uint16_t base_x = total_xors;

        if (was_init) {
            const uint64_t old_q = plan.crt_q_lo[sl];
            const uint64_t old_m = plan.crt_q_mask[sl];
            uint32_t d_cnt = 0u;
            bool ring_ok = true;
            auto push_q_bits = [&](uint64_t q_base, uint64_t bmask64) noexcept {
                while (bmask64 != 0ULL) {
                    const uint32_t b = ctz64_baseline(bmask64);
                    bmask64 &= (bmask64 - 1ULL);
                    const uint64_t s = (q_base + static_cast<uint64_t>(b)) * static_cast<uint64_t>(m) + static_cast<uint64_t>(r);
                    if (SERVAL_UNLIKELY(total_xors + d_cnt >= V3RowPlan::kMaxLazyXorPtrs)) {
                        ring_ok = false;
                        return;
                    }
                    const uint32_t rs = ring_slot_fast(dec, s);
                    const bool kb_known = (s >= bit_floor && s < dec->bit_hi &&
                                           bit_test(dec->known_bits, static_cast<uint32_t>(s) & bmask));
                    if (SERVAL_UNLIKELY(!kb_known && (dec->ring_tags[rs].valid == 0u || dec->ring_tags[rs].seq != s))) {
                        ring_ok = false;
                        return;
                    }
                    all_xor_ptrs[base_x + d_cnt++] = ring_slot_ptr(dec, rs);
                }
            };

            if (q_first >= old_q && (q_first - old_q) < 64ULL) {
                const uint32_t sh = static_cast<uint32_t>(q_first - old_q);
                const uint64_t only_old = (sh == 0u) ? 0ULL : (old_m & ((UINT64_C(1) << sh) - 1ULL));
                const uint64_t ov_diff = ((sh == 0u) ? old_m : (old_m >> sh)) ^ want;
                if (only_old == 0ULL && ov_diff == 0ULL && ro_has_room(1u)) {
                    plan.crt_q_lo[sl] = q_first;
                    plan.crt_q_mask[sl] = want;
                    push_ro(dst_slot, cf);
                    continue;
                }
                push_q_bits(old_q, only_old);
                if (ring_ok) push_q_bits(q_first, ov_diff);
                if (ring_ok && d_cnt < want_pop) {
                    if (prefer_readonly && d_cnt == 1u && ro_has_room(2u)) {
                        push_ro(dst_slot, cf);
                        for (uint32_t k = 0u; k < d_cnt; ++k) push_ro(all_xor_ptrs[base_x + k], cf);
                        continue;
                    }
                    if (d_cnt == 1u) {
                        ops1[n_ops1++] = DirtyOp1{dst_slot, all_xor_ptrs[base_x], cf};
                    } else if (d_cnt == 2u) {
                        ops2[n_ops2++] = DirtyOp2{dst_slot, all_xor_ptrs[base_x], all_xor_ptrs[base_x + 1u], cf};
                    } else {
                        total_xors = static_cast<uint16_t>(base_x + d_cnt);
                        ops_var[n_var++] = DirtyOpVar{dst_slot, base_x, static_cast<uint8_t>(d_cnt), cf, false};
                    }
                    plan.crt_pop_bits[p_wi] |= p_bit;
                    plan.crt_q_lo[sl] = q_first;
                    plan.crt_q_mask[sl] = want;
                    continue;
                }
            } else if (old_q > q_first && (old_q - q_first) < 64ULL) {
                const uint32_t sh = static_cast<uint32_t>(old_q - q_first);
                const uint64_t only_want = want & ((UINT64_C(1) << sh) - 1ULL);
                const uint64_t ov_diff = (want >> sh) ^ old_m;
                const uint64_t hi_old = old_m >> (64u - sh);
                push_q_bits(q_first, only_want);
                if (ring_ok) push_q_bits(old_q, ov_diff);
                if (ring_ok && hi_old != 0ULL) push_q_bits(old_q + (64u - sh), hi_old);
                if (ring_ok && d_cnt < want_pop) {
                    if (d_cnt == 0u && ro_has_room(1u)) {
                        plan.crt_pop_bits[p_wi] |= p_bit;
                        plan.crt_q_lo[sl] = q_first;
                        plan.crt_q_mask[sl] = want;
                        push_ro(dst_slot, cf);
                        continue;
                    }
                    if (prefer_readonly && d_cnt == 1u && ro_has_room(2u)) {
                        push_ro(dst_slot, cf);
                        for (uint32_t k = 0u; k < d_cnt; ++k) push_ro(all_xor_ptrs[base_x + k], cf);
                        continue;
                    }
                    if (d_cnt == 1u) {
                        ops1[n_ops1++] = DirtyOp1{dst_slot, all_xor_ptrs[base_x], cf};
                    } else if (d_cnt == 2u) {
                        ops2[n_ops2++] = DirtyOp2{dst_slot, all_xor_ptrs[base_x], all_xor_ptrs[base_x + 1u], cf};
                    } else {
                        total_xors = static_cast<uint16_t>(base_x + d_cnt);
                        ops_var[n_var++] = DirtyOpVar{dst_slot, base_x, static_cast<uint8_t>(d_cnt), cf, false};
                    }
                    plan.crt_pop_bits[p_wi] |= p_bit;
                    plan.crt_q_lo[sl] = q_first;
                    plan.crt_q_mask[sl] = want;
                    continue;
                }
            }
        }

        uint32_t w_cnt = 0u;
        uint64_t wm = want;
        while (wm != 0ULL) {
            const uint32_t b = ctz64_baseline(wm);
            wm &= (wm - 1ULL);
            const uint64_t s = (q_first + static_cast<uint64_t>(b)) * static_cast<uint64_t>(m) + static_cast<uint64_t>(r);
            all_xor_ptrs[base_x + w_cnt++] = ring_slot_ptr(dec, ring_slot_fast(dec, s));
        }
        total_xors = static_cast<uint16_t>(base_x + w_cnt);
        ops_var[n_var++] = DirtyOpVar{dst_slot, base_x, static_cast<uint8_t>(w_cnt), cf, true};
        if (!was_init) ++n_new_init;
        plan.crt_pop_bits[p_wi] |= p_bit;
        plan.crt_q_lo[sl] = q_first;
        plan.crt_q_mask[sl] = want;
    }

    auto pf_op1 = [&](uint32_t idx) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        const DirtyOp1& op = ops1[idx];
        __builtin_prefetch(op.dst_slot, 0, 3);
        __builtin_prefetch(op.dst_slot + 512u, 0, 3);
        __builtin_prefetch(op.dst_slot + 1024u, 0, 3);
        __builtin_prefetch(op.xor_ptr, 0, 3);
        __builtin_prefetch(op.xor_ptr + 512u, 0, 3);
        __builtin_prefetch(op.xor_ptr + 1024u, 0, 3);
#else
        (void)idx;
#endif
    };
    auto pf_var = [&](uint32_t idx) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        const DirtyOpVar& op = ops_var[idx];
        if (!op.ovw) {
            __builtin_prefetch(op.dst_slot, 1, 3);
            __builtin_prefetch(op.dst_slot + 512u, 1, 3);
            __builtin_prefetch(op.dst_slot + 1024u, 1, 3);
        }
        for (uint32_t k = 0u; k < op.xor_cnt; ++k) {
            const uint8_t* const xp = all_xor_ptrs[op.xor_off + k];
            __builtin_prefetch(xp, 0, 3);
            __builtin_prefetch(xp + 512u, 0, 3);
            __builtin_prefetch(xp + 1024u, 0, 3);
        }
#else
        (void)idx;
#endif
    };

    auto pf_op2 = [&](uint32_t idx) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        const DirtyOp2& op = ops2[idx];
        __builtin_prefetch(op.dst_slot, 1, 3); __builtin_prefetch(op.dst_slot + 512u, 1, 3); __builtin_prefetch(op.dst_slot + 1024u, 1, 3);
        __builtin_prefetch(op.xp0, 0, 3);      __builtin_prefetch(op.xp0 + 512u, 0, 3);      __builtin_prefetch(op.xp0 + 1024u, 0, 3);
        __builtin_prefetch(op.xp1, 0, 3);      __builtin_prefetch(op.xp1 + 512u, 0, 3);      __builtin_prefetch(op.xp1 + 1024u, 0, 3);
#else
        (void)idx;
#endif
    };
    auto pf_unch = [&](uint32_t idx) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(unch_ptrs[idx], 0, 3);
        __builtin_prefetch(unch_ptrs[idx] + 512u, 0, 3);
        __builtin_prefetch(unch_ptrs[idx] + 1024u, 0, 3);
#else
        (void)idx;
#endif
    };
    const uint32_t total_pf_q = n_ops1 + n_ops2 + n_var + n_unch;
    uint32_t pf_cur = 0u;
    auto advance_pf = [&](uint32_t target) noexcept {
        if (target > total_pf_q) target = total_pf_q;
        while (pf_cur < target) {
            uint32_t idx = pf_cur++;
            if (idx < n_ops1) { pf_op1(idx); continue; }
            idx -= n_ops1;
            if (idx < n_ops2) { pf_op2(idx); continue; }
            idx -= n_ops2;
            if (idx < n_var)  { pf_var(idx); continue; }
            idx -= n_var;
            pf_unch(idx);
        }
    };
    advance_pf(4u);

    if (run_mom_eval) {
        dispatch_stream_v3_eval_cache(dec->dispatch_isa, out_rhs, wire_or_null, nullptr, nullptr,
                                      nullptr, 0u, mom_base, plan.wm16,
                                      p_ptrs, nullptr, nullptr, nullptr, p_yp, p_cnt, S, false);
    } else if (io_fuse_g16_cnt != nullptr) {
        if (*io_fuse_g16_cnt > 0u) {
            dispatch_stream_dot_gf16_1dst(dec->dispatch_isa, out_rhs, fuse_g16_ptrs, fuse_g16_c16, *io_fuse_g16_cnt, S, false);
        } else {
            std::memset(out_rhs, 0, S);
        }
    }
    advance_pf(6u);

    uint32_t j1 = 0u;
#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
    if (dec->dispatch_isa == StreamIsa::Avx512Gfni) {
        for (; j1 + 4u <= n_ops1; j1 += 4u) {
            advance_pf(j1 + 8u);
            stream_v3_fused_lazy_crt_4x1_avx512_gfni(
                out_rhs,
                ops1[j1 + 0u].dst_slot, ops1[j1 + 0u].xor_ptr, ops1[j1 + 0u].cf,
                ops1[j1 + 1u].dst_slot, ops1[j1 + 1u].xor_ptr, ops1[j1 + 1u].cf,
                ops1[j1 + 2u].dst_slot, ops1[j1 + 2u].xor_ptr, ops1[j1 + 2u].cf,
                ops1[j1 + 3u].dst_slot, ops1[j1 + 3u].xor_ptr, ops1[j1 + 3u].cf,
                S);
        }
        for (; j1 < n_ops1; ++j1) {
            advance_pf(n_ops1 + 5u);
            stream_v3_fused_lazy_crt_avx512_gfni(out_rhs, ops1[j1].dst_slot, &ops1[j1].xor_ptr, 1u, ops1[j1].cf, S, false);
        }
        uint32_t j2 = 0u;
        for (; j2 + 2u <= n_ops2; j2 += 2u) {
            advance_pf(n_ops1 + j2 + 6u);
            stream_v3_fused_lazy_crt_2x2_avx512_gfni(
                out_rhs,
                ops2[j2 + 0u].dst_slot, ops2[j2 + 0u].xp0, ops2[j2 + 0u].xp1, ops2[j2 + 0u].cf,
                ops2[j2 + 1u].dst_slot, ops2[j2 + 1u].xp0, ops2[j2 + 1u].xp1, ops2[j2 + 1u].cf,
                S);
        }
        if (j2 < n_ops2) {
            advance_pf(n_ops1 + n_ops2 + 5u);
            const uint8_t* x2[2] = {ops2[j2].xp0, ops2[j2].xp1};
            stream_v3_fused_lazy_crt_avx512_gfni(out_rhs, ops2[j2].dst_slot, x2, 2u, ops2[j2].cf, S, false);
        }
        bool used_nt_ovw = false;
        uint32_t jv = 0u;
        while (jv < n_var) {
            advance_pf(n_ops1 + n_ops2 + jv + 6u);
            const DirtyOpVar& op = ops_var[jv];
            if (op.ovw) used_nt_ovw = true;

            stream_v3_fused_lazy_crt_avx512_gfni(out_rhs, op.dst_slot, all_xor_ptrs + op.xor_off, op.xor_cnt, op.cf, S, op.ovw);
            ++jv;
        }
        if (used_nt_ovw) stream_v3_sfence_avx512_gfni();
    } else
#endif
    {
        for (; j1 < n_ops1; ++j1) {
            dispatch_stream_xor_1dst(dec->dispatch_isa, ops1[j1].dst_slot, &ops1[j1].xor_ptr, 1u, S, true);
            dispatch_stream_scale_gf8_1src(dec->dispatch_isa, out_rhs, ops1[j1].dst_slot, ops1[j1].cf, S, true);
        }
        for (uint32_t j2 = 0u; j2 < n_ops2; ++j2) {
            const uint8_t* x2[2] = {ops2[j2].xp0, ops2[j2].xp1};
            dispatch_stream_xor_1dst(dec->dispatch_isa, ops2[j2].dst_slot, x2, 2u, S, true);
            dispatch_stream_scale_gf8_1src(dec->dispatch_isa, out_rhs, ops2[j2].dst_slot, ops2[j2].cf, S, true);
        }
        for (uint32_t jv = 0u; jv < n_var; ++jv) {
            const DirtyOpVar& op = ops_var[jv];
            dispatch_stream_xor_1dst(dec->dispatch_isa, op.dst_slot, all_xor_ptrs + op.xor_off, op.xor_cnt, S, !op.ovw);
            dispatch_stream_scale_gf8_1src(dec->dispatch_isa, out_rhs, op.dst_slot, op.cf, S, true);
        }
    }

    if (n_unch > 0u) {
        dispatch_stream_dot_gf8_1dst(dec->dispatch_isa, out_rhs, unch_ptrs, unch_cf, n_unch, S, true);
    }
}

SERVAL_NOINLINE_NOVEC void eval_v3_cache_with_patch(M2Decoder* dec,
                                     const V3RowPlan& plan,
                                     const uint8_t* wire_data,
                                     uint8_t* out_rhs,
                                     const uint8_t* const* p_ptrs,
                                     const uint16_t* p_s0,
                                     const uint16_t* p_s1,
                                     const uint16_t* p_s2,
                                     const uint16_t* p_yp,
                                     uint32_t p_cnt) noexcept {
    const size_t S = dec->coded_bytes;
    uint8_t* const mom_base = dec->cache_data;
    uint8_t* const crt_base = mom_base + 4u * S;
    if (plan.lazy_all3_crt) {
        m2_eval_tier1_all3_lazy_into_rhs(dec, crt_base, dec->cache_lo, dec->cache_hi, out_rhs,
                                         false, nullptr, nullptr, nullptr,
                                         /*run_mom_eval=*/true, wire_data, mom_base, p_ptrs, p_yp, p_cnt);
        return;
    }
    if (p_cnt > 0u) {
        m2_ensure_crt_slots(dec, crt_base, p_s0, p_s1, p_s2, p_cnt, S);
    }
    const uint32_t eval_cnt = static_cast<uint32_t>(dec->crt.taps) * 3u;
    const uint8_t* c_ptrs[48];
    uint8_t c_coeffs[48];
    uint32_t n_eval = 0u;
    const uint64_t* const pop_chk = plan.crt_pop_bits;
    const bool all_crt_pop =
        (dec->crt.tier == 0u) ||
        ((dec->crt.tier == 1u)
             ? ((pop_chk[0] & pop_chk[1] & pop_chk[2]) == ~UINT64_C(0))
             : ((pop_chk[0] & pop_chk[1] & pop_chk[2] & pop_chk[3] & pop_chk[4] & pop_chk[5]) == ~UINT64_C(0)));
    if (SERVAL_LIKELY(all_crt_pop)) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#elif defined(__GNUC__) && (__GNUC__ >= 14)
        _Pragma("GCC novector")
#endif
        for (uint32_t i = 0u; i < eval_cnt; ++i) {
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(i));
#endif
            const uint8_t* const cp = crt_base + static_cast<size_t>(plan.eval_slots[i]) * S;
            c_ptrs[i] = cp;
            c_coeffs[i] = plan.eval_coeffs[i];
        }
        n_eval = eval_cnt;
    } else {
        for (uint32_t i = 0u; i < eval_cnt; ++i) {
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(i));
#endif
            const uint16_t sl = plan.eval_slots[i];
            if ((pop_chk[sl >> 6u] & (UINT64_C(1) << (sl & 63u))) == 0ULL) continue;
            const uint8_t* const cp = crt_base + static_cast<size_t>(sl) * S;
#if defined(__GNUC__) || defined(__clang__)
            if (dec->crt.tier >= 1u) {
                __builtin_prefetch(cp, 0, 1);
                __builtin_prefetch(cp + (S >> 1u), 0, 1);
            }
#endif
            c_ptrs[n_eval] = cp;
            c_coeffs[n_eval] = plan.eval_coeffs[i];
            ++n_eval;
        }
    }
    dispatch_stream_v3_eval_cache(dec->dispatch_isa, out_rhs, wire_data, crt_base, c_ptrs,
                                  c_coeffs, n_eval, mom_base, plan.wm16,
                                  p_ptrs, p_s0, p_s1, p_s2, p_yp, p_cnt, S, /*reverse_strips=*/false);
}

SERVAL_NOINLINE void eval_v3_direct_window(M2Decoder* dec,
                                           const V3RowPlan& plan,
                                           const uint8_t* wire_data,
                                           uint64_t win_start,
                                           uint64_t win_end,
                                           bool bits_valid,
                                           uint8_t* out_rhs) noexcept {
    const size_t S = dec->coded_bytes;
    const uint32_t bmask = dec->bit_mask;
    const uint32_t rcap = dec->ring_cap;

    V3WindowCoeffCursor cur_eval{};
    cur_eval.init(dec->crt, plan, *dec->gf16_tbl, win_start);

    static constexpr uint32_t kDirectCap = 132u;
    const uint8_t* src_ptrs[kDirectCap];
    uint16_t c16[kDirectCap];
    src_ptrs[0] = wire_data;
    c16[0] = 1u;
    uint32_t cnt = 1u;
    bool accum = false;

    auto push_one = [&](uint64_t s, uint32_t rs) noexcept {
        const uint16_t c = cur_eval.eval_offset(static_cast<uint32_t>(s - win_start));
        if (SERVAL_UNLIKELY(c == 0u)) return;
        src_ptrs[cnt] = ring_slot_ptr(dec, rs);
        c16[cnt] = c;
        if (SERVAL_UNLIKELY(++cnt == kDirectCap)) {
            dispatch_stream_dot_gf16_1dst(dec->dispatch_isa, out_rhs, src_ptrs, c16, cnt, S, accum);
            cnt = 0u;
            accum = true;
        }
    };

    if (bits_valid) {
        const uint64_t scan_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
        for_each_set_in_range(dec->known_bits, bmask, win_start, scan_hi, [&](uint64_t s) noexcept {
            push_one(s, ring_slot_fast(dec, s));
        });
    } else {
        uint32_t rs = ring_slot_fast(dec, win_start);
        for (uint64_t s = win_start; s < win_end; ++s) {
            if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                push_one(s, rs);
            }
            if (++rs == rcap) rs = 0u;
        }
    }
    if (cnt > 0u) {
        dispatch_stream_dot_gf16_1dst(dec->dispatch_isa, out_rhs, src_ptrs, c16, cnt, S, accum);
    }
}

SERVAL_NOINLINE void rebuild_and_eval_v3_cache_full(M2Decoder* dec,
                                                    const V3RowPlan& plan,
                                                    const uint8_t* wire_data,
                                                    uint64_t win_start,
                                                    uint64_t win_end,
                                                    bool bits_valid,
                                                    uint8_t* out_rhs) noexcept {
    const size_t S = dec->coded_bytes;
    const auto& tbl = *dec->gf16_tbl;
    const V3CrtTier ct = dec->crt;
    const uint32_t bmask = dec->bit_mask;
    const uint32_t rcap = dec->ring_cap;

    uint8_t* const mom_base = dec->cache_data;
    uint8_t* const crt_base = mom_base + 4u * S;
    const bool already_zero = dec->cache_valid && (dec->cache_count == 0u) && !dec->crt_cache_dirty;
    const bool is_lazy3 = plan.lazy_all3_crt;
    if (!already_zero || is_lazy3) {
        std::memset(dec->cache_bits, 0, static_cast<size_t>(dec->bit_words) * sizeof(uint64_t));
        std::memset(dec->cache_data, 0, (is_lazy3 ? 4u : (static_cast<size_t>(ct.crt_slots) + 4u)) * S);
        dec->crt_cache_dirty = false;
    }
    std::memset(dec->row_plan->crt_pop_bits, 0, sizeof(dec->row_plan->crt_pop_bits));
    dec->crt_cache_valid = true;

    const uint8_t* p_ptrs[32];
    uint16_t s0[32], s1[32], s2[32];
    uint16_t yp[128];
    uint32_t p_cnt = 0u;
    uint32_t total_cached = 0u;

    auto flush_full_batch = [&]() noexcept {
        if (!is_lazy3) m2_ensure_crt_slots(dec, crt_base, s0, s1, s2, 32u, S);
        dispatch_stream_v3_patch_cache_batch(
            dec->dispatch_isa, is_lazy3 ? nullptr : crt_base, mom_base, p_ptrs,
            is_lazy3 ? nullptr : s0, is_lazy3 ? nullptr : s1, is_lazy3 ? nullptr : s2, yp, 32u, S);
        p_cnt = 0u;
    };

    auto push_pkt = [&](uint64_t s, uint32_t rs) noexcept {
        if (p_cnt == 32u) flush_full_batch();
        p_ptrs[p_cnt] = ring_slot_ptr(dec, rs);
        v3_prep_patch_pkt(ct, tbl, s, s0[p_cnt], s1[p_cnt], s2[p_cnt], yp + 4u * p_cnt);
        bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
        ++total_cached;
        ++p_cnt;
    };

    if (bits_valid) {
        const uint64_t scan_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
        for_each_set_in_range(dec->known_bits, bmask, win_start, scan_hi, [&](uint64_t s) noexcept {
            push_pkt(s, ring_slot_fast(dec, s));
        });
    } else {
        uint32_t rs = ring_slot_fast(dec, win_start);
        for (uint64_t s = win_start; s < win_end; ++s) {
            if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                push_pkt(s, rs);
            }
            if (++rs == rcap) rs = 0u;
        }
    }
    dec->cache_valid = true;
    dec->cache_lo = win_start;
    dec->cache_hi = win_end;
    dec->cache_count = total_cached;
    ++dec->stats.cache_rebuilds;

    eval_v3_cache_with_patch(dec, plan, wire_data, out_rhs, p_ptrs, s0, s1, s2, yp, p_cnt);
}

static constexpr uint32_t kDiffBatchCap = V3DiffBatch::kCap;
using DiffPatchBatch = V3DiffBatch;

SERVAL_NOINLINE void pair_and_prep_diff_batch(M2Decoder* dec,
                                              uint64_t base_seq,
                                              const uint16_t* rem_small,
                                              uint32_t n_rem_small,
                                              const uint16_t* add_small,
                                              uint32_t n_add_small,
                                              uint8_t* crt_base,
                                              uint8_t* mom_base,
                                              DiffPatchBatch& batch) noexcept {
    const size_t S = dec->coded_bytes;
    const auto& tbl = *dec->gf16_tbl;
    const V3CrtTier ct = dec->crt;

    auto maybe_flush = [&](uint32_t need) noexcept {
        if (batch.p_cnt + need > kDiffBatchCap) {
            const bool is_lazy3 = dec->row_plan->lazy_all3_crt;
            if (!is_lazy3) m2_ensure_crt_slots(dec, crt_base, batch.s0, batch.s1, batch.s2, batch.p_cnt, S);
            dispatch_stream_v3_patch_cache_batch(
                dec->dispatch_isa, is_lazy3 ? nullptr : crt_base, mom_base, batch.p_ptrs,
                is_lazy3 ? nullptr : batch.s0, is_lazy3 ? nullptr : batch.s1, is_lazy3 ? nullptr : batch.s2, batch.yp, batch.p_cnt, S);
            batch.p_cnt = 0u;
        }
    };

    auto y8_from_seq_fast = [](uint64_t s) noexcept -> uint32_t {
        uint32_t m8;
        if (SERVAL_LIKELY((s >> 32u) == 0u)) {
            const uint32_t u = static_cast<uint32_t>(s);
            const uint32_t m16 = (u & 0xFFFFu) + (u >> 16u);
            m8 = (m16 & 0xFFu) + (m16 >> 8u);
        } else {
            const uint32_t m16 = mod65535_u64(s);
            m8 = (m16 & 0xFFu) + (m16 >> 8u);
        }
        uint32_t m255 = (m8 & 0xFFu) + (m8 >> 8u);
        m255 = (m255 & 0xFFu) + (m255 >> 8u);
        return ((m255 >= 255u) ? (m255 - 255u) : m255) + 1u;
    };

    uint64_t prev_emit_s = 0u;
    uint32_t cur_r0 = 0u, cur_r1 = 0u, cur_r2 = 0u, cur_y = 0u;
    bool have_prev_emit = false;
    const uint32_t m0_all = ct.m0;
    const uint32_t m1_mask_all = static_cast<uint32_t>(ct.m1) - 1u;
    const uint32_t m2_all = ct.m2;
    const uint32_t y_max_all = (ct.tier == 0u) ? 255u : 65535u;

    auto emit_one = [&](uint64_t s) noexcept -> uint32_t {
        maybe_flush(1u);
        const uint8_t* const rp = ring_slot_ptr(dec, ring_slot_fast(dec, s));
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(rp, 0, 3);
        if (S > 512u) __builtin_prefetch(rp + 512u, 0, 3);
        if (S > 1024u) __builtin_prefetch(rp + 1024u, 0, 3);
#endif
        const uint32_t k = batch.p_cnt++;
        batch.p_ptrs[k] = rp;
        if (have_prev_emit && s == prev_emit_s + 1ULL) {
            if (++cur_r0 == m0_all) cur_r0 = 0u;
            cur_r1 = (cur_r1 + 1u) & m1_mask_all;
            if (++cur_r2 == m2_all) cur_r2 = 0u;
            cur_y = (cur_y == y_max_all) ? 1u : (cur_y + 1u);
        } else {
            v3_crt_residues(ct, s, cur_r0, cur_r1, cur_r2);
            cur_y = (ct.tier == 0u) ? y8_from_seq_fast(s) : (mod65535_u64(s) + 1u);
            have_prev_emit = true;
        }
        prev_emit_s = s;
        batch.s0[k] = static_cast<uint16_t>(cur_r0);
        batch.s1[k] = static_cast<uint16_t>(ct.off1 + cur_r1);
        batch.s2[k] = static_cast<uint16_t>(ct.off2 + cur_r2);
        if (ct.tier == 0u) {
            const uint32_t pk = kV3Gf8OddPows.p[cur_y];
            batch.yp[4u * k + 0u] = static_cast<uint16_t>(pk & 0xFFu);
            batch.yp[4u * k + 1u] = static_cast<uint16_t>((pk >> 8u) & 0xFFu);
            batch.yp[4u * k + 2u] = static_cast<uint16_t>((pk >> 16u) & 0xFFu);
            batch.yp[4u * k + 3u] = static_cast<uint16_t>(pk >> 24u);
        } else {
            (void)tbl;
            v3_gf16_odd_pows_fast(static_cast<uint16_t>(cur_y), batch.yp + 4u * k);
        }
        return k;
    };

    uint64_t used_rem = 0ULL;
    uint64_t used_add = 0ULL;
    if (ct.tier == 0u && n_rem_small > 0u && n_add_small > 0u) {
        const uint32_t step02 = (ct.m0 == 7u) ? 126u : 255u;
        const uint32_t m1_mask = static_cast<uint32_t>(ct.m1) - 1u;
        uint32_t i = 0u, j = 0u;
        while (i < n_rem_small && j < n_add_small) {
            const uint32_t target = static_cast<uint32_t>(rem_small[i]) + step02;
            const uint32_t aj = add_small[j];
            if (aj == target) {
                used_rem |= (UINT64_C(1) << i);
                used_add |= (UINT64_C(1) << j);
                maybe_flush(2u);
                const uint64_t sr = base_seq + rem_small[i];
                const uint64_t sa = sr + step02;
                const uint32_t kr = emit_one(sr);
                const uint8_t* const rpa = ring_slot_ptr(dec, ring_slot_fast(dec, sa));
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(rpa, 0, 3);
                __builtin_prefetch(rpa + (S >> 1u), 0, 3);
#endif
                const uint32_t ka = batch.p_cnt++;
                batch.p_ptrs[ka] = rpa;
                batch.s0[ka] = batch.s0[kr];
                batch.s1[ka] = static_cast<uint16_t>(ct.off1 + (static_cast<uint32_t>(sa) & m1_mask));
                batch.s2[ka] = batch.s2[kr];
                if (step02 == 255u) {
                    batch.yp[4u * ka + 0u] = batch.yp[4u * kr + 0u];
                    batch.yp[4u * ka + 1u] = batch.yp[4u * kr + 1u];
                    batch.yp[4u * ka + 2u] = batch.yp[4u * kr + 2u];
                    batch.yp[4u * ka + 3u] = batch.yp[4u * kr + 3u];
                } else {
                    uint32_t y_sa = static_cast<uint32_t>(batch.yp[4u * kr + 0u]) + 126u;
                    if (y_sa > 255u) y_sa -= 255u;
                    const uint32_t pk = kV3Gf8OddPows.p[y_sa];
                    batch.yp[4u * ka + 0u] = static_cast<uint16_t>(pk & 0xFFu);
                    batch.yp[4u * ka + 1u] = static_cast<uint16_t>((pk >> 8u) & 0xFFu);
                    batch.yp[4u * ka + 2u] = static_cast<uint16_t>((pk >> 16u) & 0xFFu);
                    batch.yp[4u * ka + 3u] = static_cast<uint16_t>(pk >> 24u);
                }
                ++i;
                ++j;
            } else if (aj < target) {
                ++j;
            } else {
                ++i;
            }
        }
    } else if (ct.tier >= 1u && n_rem_small > 0u && n_add_small > 0u && add_small[0] > rem_small[0]) {
        const uint32_t m1_u = static_cast<uint32_t>(ct.m1);
        const uint32_t m1_mask = m1_u - 1u;
        const uint32_t step_m1 = (static_cast<uint32_t>(add_small[0] - rem_small[0]) + (m1_u >> 1u)) & ~m1_mask;
        if (step_m1 > 0u) {
            uint64_t prev_sa = 0u;
            uint32_t sa_r0 = 0u, sa_r2 = 0u, sa_y = 0u;
            bool have_sa = false;
            uint32_t i = 0u, j = 0u;
            while (i < n_rem_small && j < n_add_small) {
                const uint32_t target = static_cast<uint32_t>(rem_small[i]) + step_m1;
                const uint32_t aj = add_small[j];
                if (aj == target) {
                    used_rem |= (UINT64_C(1) << i);
                    used_add |= (UINT64_C(1) << j);
                    maybe_flush(2u);
                    const uint64_t sr = base_seq + rem_small[i];
                    const uint64_t sa = sr + step_m1;
                    const uint32_t kr = emit_one(sr);
                    const uint8_t* const rpa = ring_slot_ptr(dec, ring_slot_fast(dec, sa));
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(rpa, 0, 3);
                    __builtin_prefetch(rpa + (S >> 1u), 0, 3);
#endif
                    const uint32_t ka = batch.p_cnt++;
                    if (have_sa && sa == prev_sa + 1ULL) {
                        if (++sa_r0 == m0_all) sa_r0 = 0u;
                        if (++sa_r2 == m2_all) sa_r2 = 0u;
                        sa_y = (sa_y == 65535u) ? 1u : (sa_y + 1u);
                    } else {
                        uint32_t r1_u = 0u;
                        v3_crt_residues(ct, sa, sa_r0, r1_u, sa_r2);
                        sa_y = mod65535_u64(sa) + 1u;
                        have_sa = true;
                    }
                    prev_sa = sa;
                    batch.p_ptrs[ka] = rpa;
                    batch.s0[ka] = static_cast<uint16_t>(sa_r0);
                    batch.s1[ka] = batch.s1[kr];
                    batch.s2[ka] = static_cast<uint16_t>(ct.off2 + sa_r2);
                    v3_gf16_odd_pows_fast(static_cast<uint16_t>(sa_y), batch.yp + 4u * ka);
                    ++i;
                    ++j;
                } else if (aj < target) {
                    ++j;
                } else {
                    ++i;
                }
            }
        }
    }

    // Zero-overhead step_m1 fallback on Tier 0 small slides (delta=1..2 at W=128/255 where step02 matched 0 pairs,
    // e.g. SFU multi-stream delta=1..2: (L+i, L+128+i) shares bank 1 on 100% of pairs!).
    if (ct.tier == 0u && used_rem == 0ULL && n_rem_small > 0u && n_add_small > 0u && add_small[0] > rem_small[0]) {
        const uint32_t m1_u = static_cast<uint32_t>(ct.m1);
        const uint32_t m1_mask = m1_u - 1u;
        const uint32_t step_m1 = (static_cast<uint32_t>(add_small[0] - rem_small[0]) + (m1_u >> 1u)) & ~m1_mask;
        if (step_m1 > 0u) {
            uint32_t i = 0u, j = 0u;
            while (i < n_rem_small && j < n_add_small) {
                const uint32_t target = static_cast<uint32_t>(rem_small[i]) + step_m1;
                const uint32_t aj = add_small[j];
                if (aj == target) {
                    used_rem |= (UINT64_C(1) << i);
                    used_add |= (UINT64_C(1) << j);
                    maybe_flush(2u);
                    (void)emit_one(base_seq + rem_small[i]);
                    (void)emit_one(base_seq + aj);
                    ++i;
                    ++j;
                } else if (aj < target) {
                    ++j;
                } else {
                    ++i;
                }
            }
        }
    }

    for (uint32_t i = 0u; i < n_rem_small; ++i) {
        if ((used_rem & (UINT64_C(1) << i)) == 0ULL) {
            (void)emit_one(base_seq + rem_small[i]);
        }
    }
    for (uint32_t j = 0u; j < n_add_small; ++j) {
        if ((used_add & (UINT64_C(1) << j)) == 0ULL) {
            (void)emit_one(base_seq + add_small[j]);
        }
    }
}

SERVAL_NOINLINE_NOVEC bool patch_and_eval_v3_cache_diff(M2Decoder* dec,
                                                  const V3RowPlan& plan,
                                                  const uint8_t* wire_data,
                                                  uint64_t win_start,
                                                  uint64_t win_end,
                                                  uint32_t expected_add_needed,
                                                  bool bits_valid,
                                                  const uint16_t* pre_add_off,
                                                  uint8_t* out_rhs) noexcept {
    const size_t S = dec->coded_bytes;
    const auto& tbl = *dec->gf16_tbl;
    const V3CrtTier ct = dec->crt;
    const uint32_t bmask = dec->bit_mask;
    const uint32_t rcap = dec->ring_cap;

    const uint64_t base_seq = (dec->cache_lo < win_start) ? dec->cache_lo : win_start;
    const uint64_t max_seq_hi = (dec->cache_hi > win_end) ? dec->cache_hi : win_end;

    DiffPatchBatch& batch = dec->row_plan->diff_batch;
    uint16_t* const rem_small = batch.rem_small;
    uint32_t n_rem_small = 0u;
    bool rem_overflow = ((max_seq_hi - base_seq) > 0xFFFFULL);
    bool all_in_ring = true;
    auto scan_rem_range = [&](uint64_t rlo, uint64_t rhi) noexcept {
        const uint64_t bf = (dec->bit_hi > static_cast<uint64_t>(dec->bit_cap))
                                ? (dec->bit_hi - static_cast<uint64_t>(dec->bit_cap))
                                : 0ULL;
        for_each_set_in_range(dec->cache_bits, bmask, rlo, rhi, [&](uint64_t s) noexcept {
            if (!all_in_ring) return;
            const bool kb_ok = (s >= bf && s < dec->bit_hi &&
                                bit_test(dec->known_bits, static_cast<uint32_t>(s) & bmask));
            if (SERVAL_UNLIKELY(!kb_ok)) {
                const uint32_t rs = ring_slot_fast(dec, s);
                if (dec->ring_tags[rs].valid == 0u || dec->ring_tags[rs].seq != s) {
                    all_in_ring = false;
                    return;
                }
            }
            if (!rem_overflow && n_rem_small < kDiffBatchCap) {
                rem_small[n_rem_small++] = static_cast<uint16_t>(s - base_seq);
            } else {
                rem_overflow = true;
            }
        });
    };
    if (dec->cache_lo < win_start) {
        scan_rem_range(dec->cache_lo, (dec->cache_hi < win_start) ? dec->cache_hi : win_start);
    }
    if (all_in_ring && dec->cache_hi > win_end) {
        scan_rem_range((dec->cache_lo > win_end) ? dec->cache_lo : win_end, dec->cache_hi);
    }
    if (SERVAL_UNLIKELY(!all_in_ring)) {
        dec->crt_cache_dirty = true;
        return false;
    }

    uint8_t* const mom_base = dec->cache_data;
    uint8_t* const crt_base = mom_base + 4u * S;

    batch.p_cnt = 0u;

    const bool is_lazy3 = plan.lazy_all3_crt;
    auto flush_full_batch = [&]() noexcept {
        if (!is_lazy3) m2_ensure_crt_slots(dec, crt_base, batch.s0, batch.s1, batch.s2, kDiffBatchCap, S);
        dispatch_stream_v3_patch_cache_batch(
            dec->dispatch_isa, is_lazy3 ? nullptr : crt_base, mom_base, batch.p_ptrs,
            is_lazy3 ? nullptr : batch.s0, is_lazy3 ? nullptr : batch.s1, is_lazy3 ? nullptr : batch.s2, batch.yp, kDiffBatchCap, S);
        batch.p_cnt = 0u;
    };

    auto emit_pkt = [&](uint64_t s) noexcept {
        if (batch.p_cnt == kDiffBatchCap) flush_full_batch();
        const uint32_t rs = ring_slot_fast(dec, s);
        const uint8_t* const rp = ring_slot_ptr(dec, rs);
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(rp, 0, 3);
        __builtin_prefetch(rp + (S >> 1u), 0, 3);
#endif
        const uint32_t k = batch.p_cnt++;
        batch.p_ptrs[k] = rp;
        if (is_lazy3) v3_ypows4(ct, tbl, s, batch.yp + 4u * k);
        else v3_prep_patch_pkt(ct, tbl, s, batch.s0[k], batch.s1[k], batch.s2[k], batch.yp + 4u * k);
    };

    uint16_t* const add_small = batch.add_small;
    uint32_t n_add_small = 0u;
    bool overflowed_pair = rem_overflow;

    if (!rem_overflow) {
        for (uint32_t i = 0u; i < n_rem_small; ++i) {
            const uint64_t s = base_seq + rem_small[i];
            bit_clear(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
        }
        dec->cache_count -= n_rem_small;
        dec->stats.cache_patches += n_rem_small;
    } else {
        auto emit_rem_range = [&](uint64_t rlo, uint64_t rhi) noexcept {
            for_each_set_in_range(dec->cache_bits, bmask, rlo, rhi, [&](uint64_t s) noexcept {
                bit_clear(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
                --dec->cache_count;
                ++dec->stats.cache_patches;
                emit_pkt(s);
            });
        };
        if (dec->cache_lo < win_start) {
            emit_rem_range(dec->cache_lo, (dec->cache_hi < win_start) ? dec->cache_hi : win_start);
        }
        if (dec->cache_hi > win_end) {
            emit_rem_range((dec->cache_lo > win_end) ? dec->cache_lo : win_end, dec->cache_hi);
        }
    }

    auto push_add = [&](uint64_t s) noexcept {
        bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
        ++dec->cache_count;
        ++dec->stats.cache_patches;
        if (!overflowed_pair && n_add_small < kDiffBatchCap) {
            add_small[n_add_small++] = static_cast<uint16_t>(s - base_seq);
        } else {
            if (!overflowed_pair) {
                overflowed_pair = true;
                for (uint32_t i = 0u; i < n_rem_small; ++i) emit_pkt(base_seq + rem_small[i]);
                for (uint32_t i = 0u; i < n_add_small; ++i) emit_pkt(base_seq + add_small[i]);
                n_rem_small = 0u;
                n_add_small = 0u;
            }
            emit_pkt(s);
        }
    };

    const bool pre_sorted_add = (bits_valid && pre_add_off != nullptr);
    if (pre_sorted_add) {
        if (!overflowed_pair && expected_add_needed <= kDiffBatchCap) {
            const uint16_t sh = static_cast<uint16_t>(win_start - base_seq);
            for (uint32_t i = 0u; i < expected_add_needed; ++i) {
                const uint64_t s = win_start + static_cast<uint64_t>(pre_add_off[i]);
                bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
                add_small[i] = static_cast<uint16_t>(pre_add_off[i] + sh);
            }
            n_add_small = expected_add_needed;
            dec->cache_count += expected_add_needed;
            dec->stats.cache_patches += expected_add_needed;
        } else {
            for (uint32_t i = 0u; i < expected_add_needed; ++i) {
                push_add(win_start + static_cast<uint64_t>(pre_add_off[i]));
            }
        }
    } else if (bits_valid) {
        if (expected_add_needed > 0u) {
            const uint64_t scan_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
            const uint64_t right_lo = (win_start > dec->cache_hi) ? win_start : dec->cache_hi;
            uint32_t got_add = 0u;
            if (right_lo < scan_hi) {
                for_each_set_in_range(dec->known_bits, bmask, right_lo, scan_hi, [&](uint64_t s) noexcept {
                    push_add(s);
                    ++got_add;
                });
            }
            if (got_add < expected_add_needed) {
                const uint64_t pre_hi = (scan_hi < dec->cache_hi) ? scan_hi : dec->cache_hi;
                uint64_t end_cur = pre_hi;
                while (end_cur > win_start && got_add < expected_add_needed) {
                    const uint64_t word_lo = (end_cur - 1ULL) & ~63ULL;
                    const uint64_t seg_lo = (word_lo > win_start) ? word_lo : win_start;
                    const uint32_t take = static_cast<uint32_t>(end_cur - seg_lo);
                    const uint32_t pos = static_cast<uint32_t>(seg_lo) & bmask;
                    const uint32_t wi = pos >> 6u;
                    const uint32_t lo_b = pos & 63u;
                    const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
                    const uint64_t k_w = dec->known_bits[wi] & seg_mask;
                    if (k_w != 0u) {
                        uint64_t in_c_mask = 0u;
                        if (end_cur > dec->cache_lo && seg_lo < dec->cache_hi) {
                            const uint64_t o_lo = (seg_lo > dec->cache_lo) ? seg_lo : dec->cache_lo;
                            const uint64_t o_hi = (end_cur < dec->cache_hi) ? end_cur : dec->cache_hi;
                            const uint32_t ob0 = lo_b + static_cast<uint32_t>(o_lo - seg_lo);
                            const uint32_t ob1 = lo_b + static_cast<uint32_t>(o_hi - seg_lo);
                            in_c_mask = dec->cache_bits[wi] & word_range_mask(ob0, ob1);
                        }
                        uint64_t add_w = (k_w & ~in_c_mask) >> lo_b;
                        while (add_w != 0u && got_add < expected_add_needed) {
                            const uint32_t b = ctz64_baseline(add_w);
                            add_w &= (add_w - 1ULL);
                            push_add(seg_lo + static_cast<uint64_t>(b));
                            ++got_add;
                        }
                    }
                    end_cur = seg_lo;
                }
            }
        }
    } else {
        uint32_t rs = ring_slot_fast(dec, win_start);
        for (uint64_t s = win_start; s < win_end; ++s) {
            if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                const bool in_c = (s >= dec->cache_lo && s < dec->cache_hi &&
                                   bit_test(dec->cache_bits, static_cast<uint32_t>(s) & bmask));
                if (!in_c) push_add(s);
            }
            if (++rs == rcap) rs = 0u;
        }
    }

    dec->cache_lo = win_start;
    dec->cache_hi = win_end;

    if (!overflowed_pair && is_lazy3) {
        for (uint32_t i = 0u; i < n_rem_small; ++i) emit_pkt(base_seq + rem_small[i]);
        for (uint32_t i = 0u; i < n_add_small; ++i) emit_pkt(base_seq + add_small[i]);
    } else if (!overflowed_pair) {
        if (!pre_sorted_add) {
            for (uint32_t i = 1u; i < n_add_small; ++i) {
                const uint16_t v = add_small[i];
                uint32_t j = i;
                while (j > 0u && add_small[j - 1u] > v) { add_small[j] = add_small[j - 1u]; --j; }
                add_small[j] = v;
            }
        }
        pair_and_prep_diff_batch(dec, base_seq, rem_small, n_rem_small, add_small, n_add_small, crt_base, mom_base, batch);
    }

    eval_v3_cache_with_patch(dec, plan, wire_data, out_rhs, batch.p_ptrs,
                             batch.s0, batch.s1, batch.s2, batch.yp, batch.p_cnt);
    return true;
}

SERVAL_NOINLINE_NOVEC bool eval_v3_cache_frozen_diff(M2Decoder* dec,
                                                     const V3RowPlan& plan,
                                                     const uint8_t* wire_data,
                                                     uint64_t win_start,
                                                     uint64_t win_end,
                                                     uint32_t add_needed,
                                                     uint32_t diff_ops,
                                                     bool has_row_coeffs,
                                                     const uint16_t* pre_add_off,
                                                     uint8_t* out_rhs) noexcept {
    if (dec->bit_hi > static_cast<uint64_t>(dec->bit_cap) &&
        dec->cache_lo < dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
        return false;
    }
    const size_t S = dec->coded_bytes;
#if defined(__GNUC__) || defined(__clang__)
    if (dec->dispatch_isa == StreamIsa::Avx512Gfni) {
        if (wire_data != nullptr) {
            __builtin_prefetch(wire_data, 0, 3);
            __builtin_prefetch(wire_data + (S >> 1u), 0, 3);
        }
        const uint8_t* const mpf = dec->cache_data;
        __builtin_prefetch(mpf, 0, 3);
        __builtin_prefetch(mpf + S, 0, 3);
        __builtin_prefetch(mpf + 2u * S, 0, 3);
        __builtin_prefetch(mpf + 3u * S, 0, 3);
    }
#endif
    const auto& tbl = *dec->gf16_tbl;
    const V3CrtTier ct = dec->crt;
    const uint32_t bmask = dec->bit_mask;

    uint64_t rem_seqs[48];
    uint32_t n_rem = 0u;
    bool ok = true;
    auto collect_rem = [&](uint64_t rlo, uint64_t rhi) noexcept {
        for_each_set_in_range(dec->cache_bits, bmask, rlo, rhi, [&](uint64_t s) noexcept {
            if (!ok) return;
            const uint32_t rs = ring_slot_fast(dec, s);
            if (SERVAL_UNLIKELY(dec->ring_tags[rs].valid == 0u || dec->ring_tags[rs].seq != s || n_rem >= 48u)) {
                ok = false;
                return;
            }
            rem_seqs[n_rem++] = s;
        });
    };
    if (dec->cache_lo < win_start) {
        collect_rem(dec->cache_lo, (dec->cache_hi < win_start) ? dec->cache_hi : win_start);
    }
    if (ok && dec->cache_hi > win_end) {
        collect_rem((dec->cache_lo > win_end) ? dec->cache_lo : win_end, dec->cache_hi);
    }
    if (SERVAL_UNLIKELY(!ok || (n_rem + add_needed) != diff_ops || diff_ops > 48u)) {
        return false;
    }

    uint8_t* const mom_base = dec->cache_data;
    uint8_t* const crt_base = mom_base + 4u * S;
    const uint32_t eval_cnt = static_cast<uint32_t>(ct.taps) * 3u;
    const uint8_t* w0 = plan.slot_w0;
    const uint8_t* w1 = plan.slot_w1;
    const uint8_t* w2 = plan.slot_w2;
    if (!has_row_coeffs) {
        uint8_t* const mw0 = dec->row_plan->slot_w0;
        uint8_t* const mw1 = dec->row_plan->slot_w1;
        uint8_t* const mw2 = dec->row_plan->slot_w2;
        std::memset(mw0, 0, ct.m0);
        std::memset(mw1, 0, ct.m1);
        std::memset(mw2, 0, ct.m2);
        const uint32_t t = ct.taps;
        for (uint32_t i = 0u; i < t; ++i) {
            mw0[plan.eval_slots[i]] = plan.eval_coeffs[i];
            mw1[plan.eval_slots[t + i] - ct.off1] = plan.eval_coeffs[t + i];
            mw2[plan.eval_slots[2u * t + i] - ct.off2] = plan.eval_coeffs[2u * t + i];
        }
        w0 = mw0;
        w1 = mw1;
        w2 = mw2;
    }
    const bool use_l1_pow = (dec->dispatch_isa == StreamIsa::Avx512Gfni);
    const bool nz0 = (plan.wm16[0] != 0u), nz1 = (plan.wm16[1] != 0u);
    const bool nz2 = (plan.wm16[2] != 0u), nz3 = (plan.wm16[3] != 0u);
    const uint32_t l_a20 = kV3Gf16FastPow.log_z[0x20u];
    uint32_t lw_0[4], lw_1[4], lw_1a[4], lw_s[4];
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint8_t w0j = static_cast<uint8_t>(plan.wm16[j] & 0xFFu);
        const uint8_t w1j = static_cast<uint8_t>(plan.wm16[j] >> 8u);
        lw_0[j] = kV3Gf16FastPow.log_z[w0j];
        lw_1[j] = kV3Gf16FastPow.log_z[w1j];
        if (use_l1_pow) {
            const uint8_t w1aj = kV3Gf16FastPow.exp_z[l_a20 + lw_1[j]];
            lw_1a[j] = kV3Gf16FastPow.log_z[w1aj];
            lw_s[j] = kV3Gf16FastPow.log_z[static_cast<uint8_t>(w0j ^ w1j)];
        }
    }
    uint32_t lw0 = 0u, lw1 = 0u, lw2 = 0u, lw3 = 0u;
    bool have_lw16 = false;
    if (!use_l1_pow && has_row_coeffs && ct.tier != 0u) {
        lw0 = plan.log_wm16[0];
        lw1 = plan.log_wm16[1];
        lw2 = plan.log_wm16[2];
        lw3 = plan.log_wm16[3];
        have_lw16 = true;
    }

    // Pack wire + 4 moments + diff packets into row_plan->diff_batch (64-cap heap scratch, 0 stack bloat!)
    DiffPatchBatch& batch = dec->row_plan->diff_batch;
    const uint8_t** const g16_ptrs = batch.p_ptrs;
    uint16_t* const g16_c16 = batch.yp;
    uint32_t g16_cnt = 0u;
    const bool is_lazy3 = plan.lazy_all3_crt;
    const bool wire_in_g16 = is_lazy3 ||
                             (dec->dispatch_isa == StreamIsa::Avx512Gfni) ||
                             (dec->dispatch_isa == StreamIsa::Avx2Gfni) ||
                             (dec->r4.w < 512u && dec->dispatch_isa == StreamIsa::Avx2);
    if (wire_data != nullptr && wire_in_g16) {
        g16_ptrs[g16_cnt] = wire_data;
        g16_c16[g16_cnt] = 1u;
        ++g16_cnt;
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (plan.wm16[j] != 0u) {
            g16_ptrs[g16_cnt] = mom_base + static_cast<size_t>(j) * S;
            g16_c16[g16_cnt] = plan.wm16[j];
            ++g16_cnt;
        }
    }

    uint64_t prev_s = 0u;
    uint32_t cur_r0 = 0u, cur_r1 = 0u, cur_r2 = 0u, cur_y = 0u;
    bool have_prev = false;
    const uint32_t m0_u = ct.m0, m1_mask = static_cast<uint32_t>(ct.m1) - 1u, m2_u = ct.m2;
    const uint32_t y_max = (ct.tier == 0u) ? 255u : 65535u;
    auto push_diff_seq = [&](uint64_t s) noexcept {
        if (have_prev && s == prev_s + 1ULL) {
            if (++cur_r0 == m0_u) cur_r0 = 0u;
            cur_r1 = (cur_r1 + 1u) & m1_mask;
            if (++cur_r2 == m2_u) cur_r2 = 0u;
            cur_y = (cur_y == y_max) ? 1u : (cur_y + 1u);
        } else {
            v3_crt_residues(ct, s, cur_r0, cur_r1, cur_r2);
            if (ct.tier == 0u) {
                const uint32_t m16 = SERVAL_LIKELY((s >> 32u) == 0u)
                                         ? ((static_cast<uint32_t>(s) & 0xFFFFu) + (static_cast<uint32_t>(s) >> 16u))
                                         : mod65535_u64(s);
                uint32_t m255 = (m16 & 0xFFu) + (m16 >> 8u);
                m255 = (m255 & 0xFFu) + (m255 >> 8u);
                m255 = (m255 & 0xFFu) + (m255 >> 8u);
                cur_y = ((m255 >= 255u) ? (m255 - 255u) : m255) + 1u;
            } else {
                cur_y = mod65535_u64(s) + 1u;
            }
            have_prev = true;
        }
        prev_s = s;
        uint16_t c = is_lazy3 ? 0u : static_cast<uint16_t>(w0[cur_r0] ^ w1[cur_r1] ^ w2[cur_r2]);
        if (ct.tier == 0u || (cur_y >> 8u) == 0u) {
            uint8_t c_lo = static_cast<uint8_t>(c);
            uint8_t c_hi = 0u;
            const uint32_t pk = kV3Gf8OddPows.p[cur_y];
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t ly = kV3Gf16FastPow.log_z[(pk >> (8u * j)) & 0xFFu];
                c_lo ^= kV3Gf16FastPow.exp_z[lw_0[j] + ly];
                c_hi ^= kV3Gf16FastPow.exp_z[lw_1[j] + ly];
            }
            c = static_cast<uint16_t>(c_lo) | static_cast<uint16_t>(static_cast<uint16_t>(c_hi) << 8u);
        } else if (use_l1_pow) {
            uint16_t yp[4];
            v3_gf16_odd_pows_fast(static_cast<uint16_t>(cur_y), yp);
            uint8_t c_lo = static_cast<uint8_t>(c);
            uint8_t c_hi = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t a0 = static_cast<uint8_t>(yp[j] & 0xFFu);
                const uint8_t a1 = static_cast<uint8_t>(yp[j] >> 8u);
                const uint8_t p0 = kV3Gf16FastPow.exp_z[lw_0[j] + kV3Gf16FastPow.log_z[a0]];
                const uint8_t p1 = kV3Gf16FastPow.exp_z[lw_1a[j] + kV3Gf16FastPow.log_z[a1]];
                const uint8_t p2 = kV3Gf16FastPow.exp_z[lw_s[j] + kV3Gf16FastPow.log_z[static_cast<uint8_t>(a0 ^ a1)]];
                c_lo ^= static_cast<uint8_t>(p0 ^ p1);
                c_hi ^= static_cast<uint8_t>(p0 ^ p2);
            }
            c = static_cast<uint16_t>(c_lo) | static_cast<uint16_t>(static_cast<uint16_t>(c_hi) << 8u);
        } else {
            if (!have_lw16) {
                lw0 = nz0 ? tbl.log_table[plan.wm16[0]] : 0u;
                lw1 = nz1 ? tbl.log_table[plan.wm16[1]] : 0u;
                lw2 = nz2 ? tbl.log_table[plan.wm16[2]] : 0u;
                lw3 = nz3 ? tbl.log_table[plan.wm16[3]] : 0u;
                have_lw16 = true;
            }
            const uint32_t ly = tbl.log_table[cur_y];
            uint32_t l2 = ly + ly; l2 -= (l2 >= 65535u) ? 65535u : 0u;
            uint32_t l3 = l2 + ly; l3 -= (l3 >= 65535u) ? 65535u : 0u;
            uint32_t l5 = l3 + l2; l5 -= (l5 >= 65535u) ? 65535u : 0u;
            uint32_t l7 = l5 + l2; l7 -= (l7 >= 65535u) ? 65535u : 0u;
            if (nz0) c ^= tbl.exp_table[lw0 + ly];
            if (nz1) c ^= tbl.exp_table[lw1 + l3];
            if (nz2) c ^= tbl.exp_table[lw2 + l5];
            if (nz3) c ^= tbl.exp_table[lw3 + l7];
        }
        if (c != 0u) {
            const uint8_t* const rp = ring_slot_ptr(dec, ring_slot_fast(dec, s));
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(rp, 0, 3);
            __builtin_prefetch(rp + (S >> 1u), 0, 3);
#endif
            g16_ptrs[g16_cnt] = rp;
            g16_c16[g16_cnt] = c;
            ++g16_cnt;
        }
    };
    for (uint32_t i = 0u; i < n_rem; ++i) push_diff_seq(rem_seqs[i]);
    for (uint32_t i = 0u; i < add_needed; ++i) push_diff_seq(win_start + static_cast<uint64_t>(pre_add_off[i]));

    if (is_lazy3) {
        m2_eval_tier1_all3_lazy_into_rhs(dec, crt_base, win_start, win_end, out_rhs,
                                         /*prefer_readonly=*/false, g16_ptrs, g16_c16, &g16_cnt);
        return true;
    }

    const uint8_t* c_ptrs[52];
    uint8_t c_coeffs[52];
    uint32_t n_eval = 0u;
    if (wire_data != nullptr && !wire_in_g16) {
        c_ptrs[n_eval] = wire_data;
        c_coeffs[n_eval] = 1u;
        ++n_eval;
    }
    const uint64_t* const pop_chk = plan.crt_pop_bits;
    const bool all_crt_pop =
        (ct.tier == 0u) ||
        ((ct.tier == 1u)
             ? ((pop_chk[0] & pop_chk[1] & pop_chk[2]) == ~UINT64_C(0))
             : ((pop_chk[0] & pop_chk[1] & pop_chk[2] & pop_chk[3] & pop_chk[4] & pop_chk[5]) == ~UINT64_C(0)));
    const bool fuse_crt_in_g16 = wire_in_g16 && (g16_cnt > 0u) && (g16_cnt + eval_cnt <= kDiffBatchCap);
    for (uint32_t i = 0u; i < eval_cnt; ++i) {
        asm volatile("" : "+r"(i));
        const uint16_t sl = plan.eval_slots[i];
        if (!all_crt_pop && (pop_chk[sl >> 6u] & (UINT64_C(1) << (sl & 63u))) == 0ULL) continue;
        const uint8_t cf = plan.eval_coeffs[i];
        if (cf == 0u) continue;
        const uint8_t* const cp = crt_base + static_cast<size_t>(sl) * S;
        if (fuse_crt_in_g16) {
            g16_ptrs[g16_cnt] = cp;
            g16_c16[g16_cnt] = static_cast<uint16_t>(cf);
            ++g16_cnt;
        } else {
            c_ptrs[n_eval] = cp;
            c_coeffs[n_eval] = cf;
            ++n_eval;
        }
    }

    if (ct.tier == 0u && ((plan.wm16[0] | plan.wm16[1] | plan.wm16[2] | plan.wm16[3]) >> 8u) == 0u &&
        (g16_cnt + n_eval) <= kDiffBatchCap) {
        for (uint32_t i = 0u; i < n_eval; ++i) {
            g16_ptrs[g16_cnt] = c_ptrs[i];
            g16_c16[g16_cnt] = static_cast<uint16_t>(c_coeffs[i]);
            ++g16_cnt;
        }
        uint8_t* const c8_in_place = reinterpret_cast<uint8_t*>(g16_c16);
        for (uint32_t i = 0u; i < g16_cnt; ++i) {
            c8_in_place[i] = static_cast<uint8_t>(g16_c16[i]);
        }
        if (g16_cnt > 0u) {
            dispatch_stream_dot_gf8_1dst(dec->dispatch_isa, out_rhs, g16_ptrs, c8_in_place, g16_cnt, S, /*accumulate=*/false);
        } else {
            std::memset(out_rhs, 0, S);
        }
        return true;
    }
    if (SERVAL_LIKELY(g16_cnt > 0u)) {
        dispatch_stream_dot_gf16_1dst(dec->dispatch_isa, out_rhs, g16_ptrs, g16_c16, g16_cnt, S, /*accumulate=*/false);
        if (n_eval > 0u) {
            dispatch_stream_dot_gf8_1dst(dec->dispatch_isa, out_rhs, c_ptrs, c_coeffs, n_eval, S, /*accumulate=*/true);
        }
    } else if (n_eval > 0u) {
        dispatch_stream_dot_gf8_1dst(dec->dispatch_isa, out_rhs, c_ptrs, c_coeffs, n_eval, S, /*accumulate=*/false);
    } else {
        std::memset(out_rhs, 0, S);
    }
    return true;
}

inline void compute_known_window_sum(M2Decoder* dec,
                                     const V3RowPlan& plan,
                                     const uint8_t* wire_data,
                                     uint64_t win_start,
                                     uint64_t win_end,
                                     uint32_t known_in_win,
                                     uint32_t add_needed,
                                     uint32_t diff_ops,
                                     bool use_direct,
                                     bool can_diff,
                                     bool bits_valid,
                                     bool zero_unknowns,
                                     bool has_row_coeffs,
                                     const uint16_t* pre_add_off,
                                     uint8_t* out_rhs) noexcept {
    if (use_direct) {
        dec->frozen_streak = 0u;
        eval_v3_direct_window(dec, plan, wire_data, win_start, win_end, bits_valid, out_rhs);
        return;
    }
    if (SERVAL_UNLIKELY(dec->crt.tier == 1u && dec->cache_count == 0u && !dec->row_plan->lazy_all3_crt)) {
        if (m2_tier1_is_multistream()) {
            dec->row_plan->lazy_all3_crt = true;
            dec->crt_cache_valid = false;
        }
    }

    const uint32_t rebuild_margin = static_cast<uint32_t>(dec->cache_slots >> 3u) + 4u;
    if (can_diff && (diff_ops <= known_in_win + rebuild_margin)) {
        if (diff_ops > 0u) {
            bool allow_freeze = false;
            const bool use_cadence =
                (dec->dispatch_isa == StreamIsa::Avx128 ||
                 dec->dispatch_isa == StreamIsa::Avx2 ||
                 dec->dispatch_isa == StreamIsa::Avx2Gfni ||
                 dec->dispatch_isa == StreamIsa::Avx512);
            if (use_cadence) {
                const bool steady = !(win_start == 0u && dec->cache_lo == 0u);
                if (dec->crt.tier == 0u && dec->crt.m0 == 7u && !plan.lazy_all3_crt) {
                    if (dec->dispatch_isa == StreamIsa::Avx2Gfni &&
                        steady && dec->frozen_streak == 0u && diff_ops <= 22u &&
                        dec->cache_count > 0u && bits_valid && pre_add_off != nullptr) {
                        if (eval_v3_cache_frozen_diff(dec, plan, wire_data, win_start, win_end,
                                                      add_needed, diff_ops, has_row_coeffs, pre_add_off, out_rhs)) {
                            dec->frozen_streak = 1u;
                            return;
                        }
                    }
                    dec->frozen_streak = 0u;
                } else {
                const bool tier_ok = (dec->r4.w >= 512u) && (dec->crt.tier >= 1u) && !plan.lazy_all3_crt;
                static constexpr uint8_t cap = 19u;
                const uint8_t ph = (dec->frozen_streak < cap) ? dec->frozen_streak : 0u;
                const bool fz_slot = ((UINT32_C(0x00029249) & (UINT32_C(1) << ph)) != 0u);
                if (tier_ok && steady && fz_slot && diff_ops <= 26u) {
                    allow_freeze = true;
                }
                if (allow_freeze && dec->cache_count > 0u && bits_valid && pre_add_off != nullptr) {
                    if (eval_v3_cache_frozen_diff(dec, plan, wire_data, win_start, win_end,
                                                  add_needed, diff_ops, has_row_coeffs, pre_add_off, out_rhs)) {
                        const uint8_t nx = static_cast<uint8_t>(ph + 1u);
                        dec->frozen_streak = (nx >= cap) ? 0u : nx;
                        return;
                    }
                }
                if (tier_ok && steady) {
                    const uint8_t nx = static_cast<uint8_t>(ph + (fz_slot ? 2u : 1u));
                    dec->frozen_streak = (nx >= cap) ? static_cast<uint8_t>(nx - cap) : nx;
                } else {
                    dec->frozen_streak = 0u;
                }
                }
            } else {
                if (dec->dispatch_isa == StreamIsa::Avx512Gfni && dec->crt.tier == 0u) {
                    allow_freeze = false;
                } else if (plan.lazy_all3_crt) {
                    allow_freeze = false;
                } else if (dec->crt.tier >= 1u) {
                    if (dec->frozen_streak == 0u) {
                        if (win_start == 0u && dec->cache_lo == 0u) {
                            const uint64_t step_hi = (win_end > dec->cache_hi) ? (win_end - dec->cache_hi) : 0ULL;
                            allow_freeze = (diff_ops <= 22u) && (add_needed <= 9u || step_hi != 12ULL);
                        } else {
                            allow_freeze = (diff_ops <= 23u) || (diff_ops <= 25u && (zero_unknowns || ((win_end & 1ULL) == 0ULL)));
                        }
                    } else if (dec->frozen_streak == 1u &&
                               dec->dispatch_isa == StreamIsa::Avx512Gfni &&
                               win_start == 0u && dec->cache_lo == 0u) {
                        allow_freeze = (diff_ops <= 17u);
                    } else if (dec->frozen_streak == 2u &&
                               dec->dispatch_isa == StreamIsa::Avx512Gfni &&
                               win_start == 0u && dec->cache_lo == 0u &&
                               m2_tier1_is_multistream()) {
                        allow_freeze = (diff_ops <= 24u);
                    }
                }
                if (allow_freeze && dec->cache_count > 0u &&
                    bits_valid && pre_add_off != nullptr) {
                    if (eval_v3_cache_frozen_diff(dec, plan, wire_data, win_start, win_end,
                                                  add_needed, diff_ops, has_row_coeffs, pre_add_off, out_rhs)) {
                        ++dec->frozen_streak;
                        return;
                    }
                }
                if (!plan.lazy_all3_crt) dec->frozen_streak = 0u;
            }
            if (patch_and_eval_v3_cache_diff(dec, plan, wire_data, win_start, win_end, add_needed, bits_valid, pre_add_off, out_rhs)) {
                return;
            }
        } else {
            if (!plan.lazy_all3_crt) dec->frozen_streak = 0u;
            dec->cache_lo = win_start;
            dec->cache_hi = win_end;
            eval_v3_cache_with_patch(dec, plan, wire_data, out_rhs,
                                     nullptr, nullptr, nullptr, nullptr, nullptr, 0u);
            return;
        }
    }

    dec->frozen_streak = 0u;
    rebuild_and_eval_v3_cache_full(dec, plan, wire_data, win_start, win_end, bits_valid, out_rhs);
}

SERVAL_M2_SCALAR_COMPACT void eval_r4_window_sum_fresh(M2Decoder* dec,
                                                    uint64_t repair_ord,
                                                    const uint8_t* wire_data,
                                                    uint64_t win_start,
                                                    uint64_t win_end,
                                                    bool zero_unknowns,
                                                    bool need_row_coeffs,
                                                    uint8_t* out_rhs) noexcept {
    V3RowPlan& plan = *dec->row_plan;
    const uint32_t bmask = dec->bit_mask;
    const uint32_t ring_cap = dec->ring_cap;
    const bool bits_valid =
        (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap)) ||
        (win_start >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap));
    const bool can_diff = dec->has_r4_profile && dec->cache_valid;

    uint32_t known_in_win = 0u;
    uint32_t overlap_present = 0u;
    uint32_t add_needed = 0u;
    uint16_t* pre_add_buf = nullptr;
    uint32_t n_pre_add = 0u;
    bool pre_add_ok = false;

    if (bits_valid) {
        const uint64_t known_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
        if (can_diff && (win_end - win_start) <= 65535ULL) {
            pre_add_buf = plan.pre_add_off;
            pre_add_ok = true;
        }
        const uint64_t c_lo = dec->cache_lo;
        const uint64_t c_hi = dec->cache_hi;
        uint64_t cur = win_start;
        while (cur < known_hi) {
            const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
            const uint32_t wi = pos >> 6u;
            const uint32_t lo_b = pos & 63u;
            const uint64_t rem = known_hi - cur;
            if (lo_b == 0u && rem >= 64ULL) {
                const uint64_t k_w = dec->known_bits[wi];
                if (can_diff && cur >= c_lo && cur < c_hi && (c_hi - cur) >= 64ULL) {
                    const uint64_t c_w = dec->cache_bits[wi];
                    if (SERVAL_LIKELY((k_w & c_w) == ~0ULL)) {
                        known_in_win += 64u;
                        overlap_present += 64u;
                        cur += 64u;
                        continue;
                    }
                    const uint64_t miss_w = ~k_w;
                    const uint32_t k_cnt = (miss_w == 0u) ? 64u : (64u - popcount64_baseline(miss_w));
                    known_in_win += k_cnt;
                    const uint64_t add_w = k_w & ~c_w;
                    if (add_w != 0ULL) {
                        const uint32_t a_cnt = popcount64_baseline(add_w);
                        add_needed += a_cnt;
                        overlap_present += (k_cnt - a_cnt);
                        if (pre_add_ok && n_pre_add + a_cnt <= 64u) {
                            uint64_t aw = add_w;
                            const uint32_t base_off = static_cast<uint32_t>(cur - win_start);
                            while (aw != 0ULL) {
                                const uint32_t b = ctz64_baseline(aw);
                                aw &= (aw - 1ULL);
                                pre_add_buf[n_pre_add++] = static_cast<uint16_t>(base_off + b);
                            }
                        } else {
                            pre_add_ok = false;
                        }
                    } else {
                        overlap_present += k_cnt;
                    }
                    cur += 64u;
                    continue;
                }
                if (!can_diff && SERVAL_LIKELY(k_w == ~0ULL)) {
                    known_in_win += 64u;
                    cur += 64u;
                    continue;
                }
            }
            const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                      ? static_cast<uint32_t>(rem)
                                      : (64u - lo_b);
            const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
            const uint64_t k_w = dec->known_bits[wi] & seg_mask;
            const uint64_t miss_raw = (~k_w) & seg_mask;
            const uint32_t k_cnt = (miss_raw == 0u) ? take : popcount64_baseline(k_w);
            known_in_win += k_cnt;
            if (can_diff && k_w != 0u) {
                const uint64_t seg_hi = cur + take;
                uint64_t ov_w = 0ULL;
                if (seg_hi > c_lo && cur < c_hi) {
                    const uint64_t o_lo = (cur > c_lo) ? cur : c_lo;
                    const uint64_t o_hi = (seg_hi < c_hi) ? seg_hi : c_hi;
                    const uint32_t ob0 = lo_b + static_cast<uint32_t>(o_lo - cur);
                    const uint32_t ob1 = lo_b + static_cast<uint32_t>(o_hi - cur);
                    ov_w = k_w & dec->cache_bits[wi] & word_range_mask(ob0, ob1);
                }
                const uint32_t ov_cnt = (ov_w == k_w) ? k_cnt : ((ov_w == 0ULL) ? 0u : popcount64_baseline(ov_w));
                const uint32_t a_cnt = k_cnt - ov_cnt;
                overlap_present += ov_cnt;
                add_needed += a_cnt;
                if (a_cnt > 0u) {
                    if (pre_add_ok && n_pre_add + a_cnt <= 64u) {
                        uint64_t aw = (k_w & ~ov_w) >> lo_b;
                        const uint32_t base_off = static_cast<uint32_t>(cur - win_start);
                        while (aw != 0ULL) {
                            const uint32_t b = ctz64_baseline(aw);
                            aw &= (aw - 1ULL);
                            pre_add_buf[n_pre_add++] = static_cast<uint16_t>(base_off + b);
                        }
                    } else {
                        pre_add_ok = false;
                    }
                }
            }
            cur += take;
        }
    } else {
        uint32_t rslot = ring_slot_fast(dec, win_start);
        for (uint64_t s = win_start; s < win_end; ++s) {
            const RingTag& tag = dec->ring_tags[rslot];
            if (tag.valid != 0u && tag.seq == s) {
                ++known_in_win;
                if (can_diff) {
                    const bool in_c = (s >= dec->cache_lo && s < dec->cache_hi &&
                                       bit_test(dec->cache_bits, static_cast<uint32_t>(s) & bmask));
                    if (in_c) ++overlap_present;
                    else ++add_needed;
                }
            }
            if (++rslot == ring_cap) rslot = 0u;
        }
    }

    if (known_in_win == 0u) {
        std::memcpy(out_rhs, wire_data, dec->coded_bytes);
        return;
    }

    const uint32_t diff_rem =
        (can_diff && dec->cache_count >= overlap_present) ? (dec->cache_count - overlap_present) : 0u;
    const uint32_t diff_ops = diff_rem + add_needed;
    const uint32_t direct_cap = (dec->crt.tier == 0u) ? 22u : 44u;
    const bool use_direct =
        ((!can_diff || (dec->cache_count == 0u && plan.lazy_all3_crt)) && known_in_win <= direct_cap) ||
        (can_diff && dec->cache_count > 0u && known_in_win <= 10u && diff_ops >= known_in_win);
    bool has_row_coeffs = false;
    if (!use_direct && !need_row_coeffs) {
        v3_make_emit_coeffs(dec->crt, dec->opts.code_seed, dec->opts.session_epoch, repair_ord,
                            plan.eval_slots, plan.eval_coeffs, plan.wm16);
    } else {
        v3_make_row_coeffs(dec->crt, dec->opts.code_seed, dec->opts.session_epoch, repair_ord,
                           *dec->gf16_tbl, plan);
        has_row_coeffs = true;
    }
    const uint16_t* const pre_add_ptr =
        (pre_add_ok && n_pre_add == add_needed) ? pre_add_buf : nullptr;
    compute_known_window_sum(dec, plan, wire_data, win_start, win_end,
                             known_in_win, add_needed, diff_ops, use_direct, can_diff,
                             bits_valid, zero_unknowns, has_row_coeffs, pre_add_ptr, out_rhs);
}

SERVAL_M2_SCALAR_COMPACT void flush_lazy_rhs_batch(M2Decoder* dec) noexcept {
    const uint32_t count = dec->lazy_rhs_count;
    if (count == 0u) return;
    dec->lazy_rhs_count = 0u;
    V3RowPlan& plan = *dec->row_plan;

    const size_t S = dec->coded_bytes;
    uint8_t* const work_rhs = scratch_slot_ptr(dec, 7u);
    uint8_t* ptrs[16];
    uint32_t c32[16];

    for (uint32_t j = 0u; j < count; ++j) {
        const V3RowPlan::LazyRhsItem item = plan.lazy_rhs_items[j];
        uint8_t* const slot_rhs = rhs_slot_ptr(dec, item.p_slot);
        eval_r4_window_sum_fresh(dec, item.repair_ord, slot_rhs, item.win_start, item.win_end,
                                 /*zero_unknowns=*/false, /*need_row_coeffs=*/false, work_rhs);

        uint32_t d_rem = item.down_cnt;
        uint32_t d_pos = item.down_off;
        while (d_rem > 0u) {
            const uint32_t chunk = (d_rem > 16u) ? 16u : d_rem;
            for (uint32_t k = 0u; k < chunk; ++k) {
                const auto& op = plan.lazy_rhs_ops[d_pos + k];
                ptrs[k] = rhs_slot_ptr(dec, op.piv_slot);
                c32[k] = op.coeff32;
            }
            batch_matmul_gf32_1dst(dec->dispatch_isa, work_rhs, ptrs, chunk, c32, S, /*accumulate=*/true);
            d_pos += chunk;
            d_rem -= chunk;
        }

        fast_scale_gf32(dec->dispatch_isa, slot_rhs, work_rhs, item.inv_piv, S);

        uint32_t u_rem = item.up_cnt;
        uint32_t u_pos = item.up_off;
        while (u_rem > 0u) {
            const uint32_t chunk = (u_rem > 16u) ? 16u : u_rem;
            for (uint32_t k = 0u; k < chunk; ++k) {
                const auto& op = plan.lazy_rhs_ops[u_pos + k];
                ptrs[k] = rhs_slot_ptr(dec, op.piv_slot);
                c32[k] = op.coeff32;
            }
            batch_matmul_gf32_1src(dec->dispatch_isa, ptrs, chunk, slot_rhs, c32, S, /*accumulate=*/true);
            u_pos += chunk;
            u_rem -= chunk;
        }
    }
}


// ============================================================================
// Core Bitset-Driven Transactional Equation Insertion into Rectangular Full-RREF
// ============================================================================

[[nodiscard]] SERVAL_M2_SCALAR_COMPACT bool prevalidate_insert_varlen_framing(
    M2Decoder* dec,
    uint16_t v_new,
    uint32_t nnz_free,
    uint32_t inv_piv,
    uint32_t u_words,
    uint32_t v_words,
    const uint32_t* work_row,
    const uint64_t* work_mask,
    const uint64_t* other_mask,
    uint8_t** det_ptrs,
    uint32_t* det_facs,
    uint8_t*& in_rhs,
    uint16_t& transient_slot_idx,
    bool& rhs_already_scaled,
    bool& pre_applied_det_rhs) noexcept;

SERVAL_NOINLINE void undo_preapplied_det_pivots(M2Decoder* dec,
                                                const uint64_t* vcm,
                                                uint32_t u_words,
                                                uint16_t var_col,
                                                const uint8_t* src_rhs,
                                                uint32_t stop_before_p) noexcept {
    uint8_t* u_ptrs[64];
    uint32_t u_facs[64];
    uint32_t u_cnt = 0u;
    const size_t S = dec->coded_bytes;
    for (uint32_t uui = 0u; uui < u_words; ++uui) {
        uint64_t upm = vcm[uui];
        const uint32_t up_base = uui << 6u;
        while (upm != 0u) {
            const uint32_t up = up_base + ctz64_baseline(upm);
            upm &= (upm - 1ULL);
            if (up >= stop_before_p) {
                if (u_cnt > 0u) {
                    batch_matmul_gf32_1src(dec->dispatch_isa, u_ptrs, u_cnt, src_rhs, u_facs, S, true);
                }
                return;
            }
            if (dec->piv_meta[up].free_nnz != 1u) continue;
            u_ptrs[u_cnt] = rhs_slot_ptr(dec, up);
            u_facs[u_cnt] = rref_row_ptr(dec, up)[var_col];
            if (++u_cnt == 64u) {
                batch_matmul_gf32_1src(dec->dispatch_isa, u_ptrs, u_cnt, src_rhs, u_facs, S, true);
                u_cnt = 0u;
            }
        }
    }
    if (u_cnt > 0u) {
        batch_matmul_gf32_1src(dec->dispatch_isa, u_ptrs, u_cnt, src_rhs, u_facs, S, true);
    }
}

[[nodiscard]] SERVAL_NOINLINE_NOVEC bool prevalidate_insert_varlen_framing(
    M2Decoder* dec,
    uint16_t v_new,
    uint32_t nnz_free,
    uint32_t inv_piv,
    uint32_t u_words,
    uint32_t v_words,
    const uint32_t* work_row,
    const uint64_t* work_mask,
    const uint64_t* other_mask,
    uint8_t** det_ptrs,
    uint32_t* det_facs,
    uint8_t*& in_rhs,
    uint16_t& transient_slot_idx,
    bool& rhs_already_scaled,
    bool& pre_applied_det_rhs) noexcept {
    const size_t S = dec->coded_bytes;
    const auto& tbl = *dec->gf16_tbl;
    const uint64_t* const vcm_chk = col_mask_ptr(dec, v_new);
    if (nnz_free == 1u) {
        const uint16_t dst_idx = (in_rhs == scratch_slot_ptr(dec, 1u)) ? 2u : 1u;
        uint8_t* const norm_rhs = scratch_slot_ptr(dec, dst_idx);
        fast_scale_gf32(dec->dispatch_isa, norm_rhs, in_rhs, inv_piv, S);
        if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, norm_rhs))) {
            return false;
        }
        in_rhs = norm_rhs;
        transient_slot_idx = dst_idx;
        rhs_already_scaled = true;

        if (dec->panel_count > 0u) {
            flush_m2_panel(dec);
        }
        uint32_t det_cnt = 0u;
        uint32_t chunks_applied = 0u;
        uint32_t cur_chunk_first_p = 0u;
        auto apply_and_check_chunk = [&]() noexcept -> bool {
            batch_matmul_gf32_1src(dec->dispatch_isa, det_ptrs, det_cnt, in_rhs, det_facs, S, /*accumulate=*/true);
            for (uint32_t di = 0u; di < det_cnt; ++di) {
                if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, det_ptrs[di]))) {
                    batch_matmul_gf32_1src(dec->dispatch_isa, det_ptrs, det_cnt, in_rhs, det_facs, S, /*accumulate=*/true);
                    if (chunks_applied > 0u) {
                        undo_preapplied_det_pivots(dec, vcm_chk, u_words, v_new, in_rhs, cur_chunk_first_p);
                    }
                    return false;
                }
            }
            ++chunks_applied;
            det_cnt = 0u;
            return true;
        };
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            uint64_t pm = vcm_chk[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                if (dec->piv_meta[p].free_nnz != 1u) {
                    continue;
                }
                if (det_cnt == 0u) {
                    cur_chunk_first_p = p;
                }
                det_ptrs[det_cnt] = rhs_slot_ptr(dec, p);
                det_facs[det_cnt] = rref_row_ptr(dec, p)[v_new];
                if (++det_cnt == 64u) {
                    if (SERVAL_UNLIKELY(!apply_and_check_chunk())) {
                        return false;
                    }
                }
            }
        }
        if (det_cnt > 0u) {
            if (SERVAL_UNLIKELY(!apply_and_check_chunk())) {
                return false;
            }
        }
        pre_applied_det_rhs = (chunks_applied > 0u);
        return true;
    }

    bool flushed_for_chk = false;
    uint8_t* const cand_rhs = scratch_slot_ptr(dec, 4u);
    for (uint32_t ui = 0u; ui < u_words; ++ui) {
        uint64_t pm = vcm_chk[ui];
        const uint32_t p_base = ui << 6u;
        while (pm != 0u) {
            const uint32_t p = p_base + ctz64_baseline(pm);
            pm &= (pm - 1ULL);
            if (dec->piv_meta[p].free_nnz != nnz_free) {
                continue;
            }
            const uint32_t* const prow = rref_row_ptr(dec, p);
            const uint32_t fac = prow[v_new];
            const uint64_t* const prmask = row_mask_ptr(dec, p);
            bool same_mask = true;
            for (uint32_t wi = 0u; wi < v_words; ++wi) {
                if (prmask[wi] != work_mask[wi]) {
                    same_mask = false;
                    break;
                }
            }
            if (!same_mask) {
                continue;
            }
            const Gf32MulPrecomp mul_fac(fac, tbl);
            bool prop = true;
            for (uint32_t wi = 0u; wi < v_words && prop; ++wi) {
                uint64_t ow = other_mask[wi];
                const uint32_t v_base = wi << 6u;
                while (ow != 0u) {
                    const uint32_t wv = v_base + ctz64_baseline(ow);
                    ow &= (ow - 1ULL);
                    if (prow[wv] != mul_fac.mul(work_row[wv])) {
                        prop = false;
                        break;
                    }
                }
            }
            if (!prop) {
                continue;
            }
            if (!rhs_already_scaled) {
                const uint16_t dst_idx = (in_rhs == scratch_slot_ptr(dec, 1u)) ? 2u : 1u;
                uint8_t* const norm_rhs = scratch_slot_ptr(dec, dst_idx);
                fast_scale_gf32(dec->dispatch_isa, norm_rhs, in_rhs, inv_piv, S);
                in_rhs = norm_rhs;
                transient_slot_idx = dst_idx;
                rhs_already_scaled = true;
            }
            if (!flushed_for_chk) {
                if (dec->panel_count > 0u) {
                    flush_m2_panel(dec);
                }
                flushed_for_chk = true;
            }
            std::memcpy(cand_rhs, rhs_slot_ptr(dec, p), S);
            const uint8_t* norm_src = in_rhs;
            batch_matmul_gf32_1dst(dec->dispatch_isa, cand_rhs, &norm_src, 1u, &fac, S,
                                   /*accumulate=*/true);
            if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, cand_rhs))) {
                return false;
            }
        }
    }
    return true;
}

SERVAL_M2_SCALAR_COMPACT void reduce_work_row_with_panel(M2Decoder* dec,
                                                uint32_t* work_row,
                                                uint64_t* work_mask,
                                                uint8_t* in_rhs,
                                                uint32_t u_words,
                                                uint32_t v_words,
                                                uint8_t** down_ptrs,
                                                uint32_t* down_c32) noexcept {
    const size_t S = dec->coded_bytes;
    const auto& tbl = *dec->gf16_tbl;
    const uint32_t b_pan = dec->panel_count;
    const uint16_t* const ppivs = panel_pivs_ptr(dec);
    const uint64_t* const pdirty = panel_dirty_mask_ptr(dec);
    const uint32_t* const pfacs = panel_facs_ptr(dec);
    uint32_t acc_panel[8]{};
    uint32_t piv_cnt = 0u;

    for (uint32_t ui = 0u; ui < u_words; ++ui) {
        uint64_t pm = dec->active_piv_mask[ui];
        const uint32_t p_base = ui << 6u;
        while (pm != 0u) {
            const uint32_t p = p_base + ctz64_baseline(pm);
            pm &= (pm - 1ULL);
            const uint16_t pv = dec->piv_meta[p].piv_var;
            if (!bit_test(work_mask, pv)) {
                continue;
            }
            const uint32_t c = work_row[pv];
            bit_clear(work_mask, pv);
            work_row[pv] = 0u;

            const Gf32MulPrecomp mul_c(c, tbl);
            bool is_panel_piv = false;
            for (uint32_t m = 0u; m < b_pan; ++m) {
                if (p == ppivs[m]) {
                    acc_panel[m] ^= c;
                    is_panel_piv = true;
                    break;
                }
            }
            if (bit_test(pdirty, p)) {
                const uint32_t* const fp = pfacs + static_cast<size_t>(p) * 8u;
                for (uint32_t m = 0u; m < b_pan; ++m) {
                    const uint32_t fm = fp[m];
                    if (fm != 0u) {
                        acc_panel[m] ^= mul_c.mul(fm);
                    }
                }
            }
            if (!is_panel_piv) {
                down_ptrs[piv_cnt] = rhs_slot_ptr(dec, p);
                down_c32[piv_cnt] = c;
                if (++piv_cnt == 64u) {
                    batch_matmul_gf32_1dst(dec->dispatch_isa, in_rhs, down_ptrs, piv_cnt,
                                           down_c32, S, /*accumulate=*/true);
                    piv_cnt = 0u;
                }
            }

            const uint32_t* prow = rref_row_ptr(dec, p);
            const uint64_t* rmask =
                dec->row_free_mask + static_cast<size_t>(p) * static_cast<size_t>(dec->v_words);
            for (uint32_t wi = 0u; wi < v_words; ++wi) {
                uint64_t rw = rmask[wi];
                const uint32_t v_base = wi << 6u;
                while (rw != 0u) {
                    const uint32_t v = v_base + ctz64_baseline(rw);
                    rw &= (rw - 1ULL);
                    const uint32_t prod = mul_c.mul(prow[v]);
                    if (bit_test(work_mask, v)) {
                        const uint32_t nv = work_row[v] ^ prod;
                        work_row[v] = nv;
                        if (nv == 0u) {
                            bit_clear(work_mask, v);
                        }
                    } else {
                        work_row[v] = prod;
                        bit_set(work_mask, v);
                    }
                }
            }
        }
    }

    for (uint32_t m = 0u; m < b_pan; ++m) {
        if (acc_panel[m] != 0u) {
            down_ptrs[piv_cnt] = rhs_slot_ptr(dec, ppivs[m]);
            down_c32[piv_cnt] = acc_panel[m];
            if (++piv_cnt == 64u) {
                batch_matmul_gf32_1dst(dec->dispatch_isa, in_rhs, down_ptrs, piv_cnt,
                                       down_c32, S, /*accumulate=*/true);
                piv_cnt = 0u;
            }
        }
    }
    if (piv_cnt > 0u) {
        batch_matmul_gf32_1dst(dec->dispatch_isa, in_rhs, down_ptrs, piv_cnt, down_c32, S,
                               /*accumulate=*/true);
    }
}

[[nodiscard]] serval_status_t insert_reduced_equation_tx(M2Decoder* dec,
                                                         const uint32_t* in_row,
                                                         const uint64_t* in_mask,
                                                         uint8_t* in_rhs,
                                                         bool already_reduced,
                                                         bool already_validated = false) noexcept {
    if (SERVAL_UNLIKELY(dec->lazy_rhs_count > 0u)) {
        flush_lazy_rhs_batch(dec);
    }
    const uint32_t v_max = dec->v_max;
    const uint32_t u_words = dec->u_hi_words;
    const uint32_t v_words = dec->v_hi_words;
    const size_t S = dec->coded_bytes;

    uint32_t* work_row = dec->scalar_scratch + v_max;
    uint64_t work_mask_stk[kMaxVWords];
    uint64_t* work_mask = acquire_v_scratch(dec, 1u, work_mask_stk, v_words);

    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        uint64_t w = in_mask[wi];
        work_mask[wi] = w;
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t v = base + ctz64_baseline(w);
            w &= (w - 1ULL);
            work_row[v] = in_row[v];
        }
    }

    const auto& tbl = *dec->gf16_tbl;
    struct {
        uint8_t* ptrs[64];
        uint32_t c32[64];
    } down_stg;

    if (!already_reduced && dec->active_pivots > 0u) {
        uint32_t piv_cnt = 0u;
        const uint32_t b_pan = dec->panel_count;
        if (SERVAL_LIKELY(b_pan == 0u)) {
            for (uint32_t ui = 0u; ui < u_words; ++ui) {
                uint64_t pm = dec->active_piv_mask[ui];
                const uint32_t p_base = ui << 6u;
                while (pm != 0u) {
                    const uint32_t p = p_base + ctz64_baseline(pm);
                    pm &= (pm - 1ULL);
                    const uint16_t pv = dec->piv_meta[p].piv_var;
                    if (!bit_test(work_mask, pv)) {
                        continue;
                    }
                    const uint32_t c = work_row[pv];
                    bit_clear(work_mask, pv);
                    work_row[pv] = 0u;

                    down_stg.ptrs[piv_cnt] = rhs_slot_ptr(dec, p);
                    down_stg.c32[piv_cnt] = c;
                    if (++piv_cnt == 64u) {
                        batch_matmul_gf32_1dst(dec->dispatch_isa, in_rhs, down_stg.ptrs, piv_cnt,
                                               down_stg.c32, S, /*accumulate=*/true);
                        piv_cnt = 0u;
                    }

                    const Gf32MulPrecomp mul_c(c, tbl);
                    const uint32_t* prow = rref_row_ptr(dec, p);
                    const uint64_t* rmask =
                        dec->row_free_mask + static_cast<size_t>(p) * static_cast<size_t>(dec->v_words);
                    for (uint32_t wi = 0u; wi < v_words; ++wi) {
                        uint64_t rw = rmask[wi];
                        const uint32_t v_base = wi << 6u;
                        while (rw != 0u) {
                            const uint32_t v = v_base + ctz64_baseline(rw);
                            rw &= (rw - 1ULL);
                            const uint32_t prod = mul_c.mul(prow[v]);
                            if (bit_test(work_mask, v)) {
                                const uint32_t nv = work_row[v] ^ prod;
                                work_row[v] = nv;
                                if (nv == 0u) {
                                    bit_clear(work_mask, v);
                                }
                            } else {
                                work_row[v] = prod;
                                bit_set(work_mask, v);
                            }
                        }
                    }
                }
            }
            if (piv_cnt > 0u) {
                batch_matmul_gf32_1dst(dec->dispatch_isa, in_rhs, down_stg.ptrs, piv_cnt, down_stg.c32, S,
                                       /*accumulate=*/true);
            }
        } else {
            reduce_work_row_with_panel(dec, work_row, work_mask, in_rhs, u_words, v_words,
                                       down_stg.ptrs, down_stg.c32);
        }
    }

    uint32_t nnz_free = 0u;
    uint16_t v_new = kInvalidIdx;
    uint16_t best_ref = 0xFFFFu;
    bool best_aged = false;
    uint64_t best_seq = 0u;
    const uint64_t recent_span =
        (dec->opts.reorder_capacity < 32u) ? static_cast<uint64_t>(dec->opts.reorder_capacity) : 32ULL;
    const uint64_t aged_cut = (dec->high_end > recent_span) ? (dec->high_end - recent_span) : 0ULL;
    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        uint64_t w = work_mask[wi];
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t v = base + ctz64_baseline(w);
            w &= (w - 1ULL);
            ++nnz_free;
            const uint16_t rc = dec->var_meta[v].ref_count;
            const uint64_t s = dec->var_meta[v].seq;
            const bool is_aged = (s < aged_cut);
            bool better = (v_new == kInvalidIdx);
            if (!better) {
                if (rc != best_ref) {
                    better = (rc < best_ref);
                } else if (is_aged != best_aged) {
                    better = is_aged;
                } else if (is_aged) {
                    better = (s < best_seq);
                } else {
                    better = (s > best_seq);
                }
            }
            if (better) {
                v_new = static_cast<uint16_t>(v);
                best_ref = rc;
                best_aged = is_aged;
                best_seq = s;
            }
        }
    }

    if (nnz_free == 0u) {
        if (is_all_zero_bytes(in_rhs, S)) {
            ++dec->stats.dependent_repairs;
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    const uint32_t inv_piv = serval::gf32_inv_log_with_tables(work_row[v_new], tbl);
    uint64_t other_mask_stk[kMaxVWords];
    uint64_t* other_mask = acquire_v_scratch(dec, 2u, other_mask_stk, v_words);
    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        other_mask[wi] = work_mask[wi];
    }
    bit_clear(other_mask, v_new);
    work_row[v_new] = 1u;
    if (nnz_free > 1u) {
        const Gf32MulPrecomp mul_inv(inv_piv, tbl);
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t w = other_mask[wi];
            const uint32_t base = wi << 6u;
            while (w != 0u) {
                const uint32_t v = base + ctz64_baseline(w);
                w &= (w - 1ULL);
                work_row[v] = mul_inv.mul(work_row[v]);
            }
        }
    }

    uint16_t p_slot = kInvalidIdx;
    uint16_t transient_slot_idx = 0u;
    bool rhs_already_scaled = false;
    bool pre_applied_det_rhs = false;

    // Transactional pre-commit framing validation for any newly determined variable or back-reduced pivot
    // when !exact_fixed_framing (outlined SERVAL_NOINLINE to keep insert_reduced_equation_tx L1I-tight!).
    if (SERVAL_UNLIKELY(!dec->exact_fixed_framing && !already_validated &&
                        (nnz_free == 1u || dec->var_meta[v_new].ref_count > 0u))) {
        if (SERVAL_UNLIKELY(!prevalidate_insert_varlen_framing(
                dec, v_new, nnz_free, inv_piv, u_words, v_words,
                work_row, work_mask, other_mask, down_stg.ptrs, down_stg.c32,
                in_rhs, transient_slot_idx, rhs_already_scaled, pre_applied_det_rhs))) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
    }

    if (nnz_free > 1u) {
        p_slot = find_free_pivot_slot(dec);
        if (p_slot == kInvalidIdx) {
            // Rank-preserving proportional-row reuse (P1-1 / Carbon-P1-1a/b):
            // Even when all u_cap pivot slots are occupied, an incoming row whose free-variable
            // vector is proportional to an active pivot row p_match uniquely determines p_match's
            // pivot variable x_{pv} (net +0 pivots!). Stage normalized RHS in scratch slot 1 (or 2)
            // disjoint from TransientScratch (scratch slot 0) so x_{pv}'s delivery is never clobbered.
            if (dec->transient_pinned) {
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            if (dec->panel_count > 0u) {
                flush_m2_panel(dec);
            }
            uint16_t p_match = kInvalidIdx;
            uint32_t match_fac = 0u;
            const uint64_t* const vcm = col_mask_ptr(dec, v_new);
            for (uint32_t ui = 0u; ui < u_words && p_match == kInvalidIdx; ++ui) {
                uint64_t pm = vcm[ui];
                const uint32_t p_base = ui << 6u;
                while (pm != 0u) {
                    const uint32_t p = p_base + ctz64_baseline(pm);
                    pm &= (pm - 1ULL);
                    if (dec->piv_meta[p].free_nnz != nnz_free) {
                        continue;
                    }
                    const uint64_t* const prmask = row_mask_ptr(dec, p);
                    bool same_mask = true;
                    for (uint32_t wi = 0u; wi < v_words; ++wi) {
                        if (prmask[wi] != work_mask[wi]) {
                            same_mask = false;
                            break;
                        }
                    }
                    if (!same_mask) {
                        continue;
                    }
                    const uint32_t* const prow = rref_row_ptr(dec, p);
                    const uint32_t fac = prow[v_new];
                    const Gf32MulPrecomp mul_fac(fac, tbl);
                    bool prop = true;
                    for (uint32_t wi = 0u; wi < v_words && prop; ++wi) {
                        uint64_t ow = other_mask[wi];
                        const uint32_t v_base = wi << 6u;
                        while (ow != 0u) {
                            const uint32_t wv = v_base + ctz64_baseline(ow);
                            ow &= (ow - 1ULL);
                            if (prow[wv] != mul_fac.mul(work_row[wv])) {
                                prop = false;
                                break;
                            }
                        }
                    }
                    if (prop) {
                        p_match = static_cast<uint16_t>(p);
                        match_fac = fac;
                        break;
                    }
                }
            }
            if (p_match == kInvalidIdx) {
                return SERVAL_STATUS_CAPACITY_EXCEEDED;
            }
            uint8_t* norm_rhs = in_rhs;
            if (!rhs_already_scaled) {
                norm_rhs = (in_rhs == scratch_slot_ptr(dec, 1u))
                               ? scratch_slot_ptr(dec, 2u)
                               : scratch_slot_ptr(dec, 1u);
                fast_scale_gf32(dec->dispatch_isa, norm_rhs, in_rhs, inv_piv, S);
            }
            uint8_t* const rec_pv = scratch_slot_ptr(dec, 0u);
            std::memcpy(rec_pv, rhs_slot_ptr(dec, p_match), S);
            const uint8_t* norm_src = norm_rhs;
            batch_matmul_gf32_1dst(dec->dispatch_isa, rec_pv, &norm_src, 1u, &match_fac, S,
                                   /*accumulate=*/true);
            if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, rec_pv))) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            const uint16_t pv = dec->piv_meta[p_match].piv_var;
            const uint64_t seq_pv = dec->piv_meta[p_match].piv_seq;
            ring_store_if_not_older(dec, seq_pv, rec_pv);
            unlink_pivot_row(dec, p_match, /*pin_for_delivery=*/false, /*gc_unreferenced_free=*/false);
            free_var_slot(dec, pv);
            dec->transient_pinned = true;
            enqueue_delivery(dec, seq_pv, DeliverySlotKind::TransientScratch, 0u);
            in_rhs = norm_rhs;
            p_slot = p_match;
            rhs_already_scaled = true;
        }
    }

    // P0-B1 & P0-B2: For nnz_free == 1u, scale into adjacent L1d/L2-warm scratch_slot(1/2)
    // (strictly disjoint from in_rhs). When !exact_fixed_framing, framing was already validated once above.
    if (nnz_free == 1u && !rhs_already_scaled) {
        const uint16_t dst_idx = (in_rhs == scratch_slot_ptr(dec, 1u)) ? 2u : 1u;
        uint8_t* const norm_rhs = scratch_slot_ptr(dec, dst_idx);
        fast_scale_gf32(dec->dispatch_isa, norm_rhs, in_rhs, inv_piv, S);
        in_rhs = norm_rhs;
        transient_slot_idx = dst_idx;
        rhs_already_scaled = true;
    }

    uint64_t col_copy_stk[kMaxUWords];
    uint64_t* col_copy = acquire_u_scratch(dec, 0u, col_copy_stk, u_words);
    uint64_t* vnew_cm = col_mask_ptr(dec, v_new);
    bool any_elim = false;
    for (uint32_t ui = 0u; ui < u_words; ++ui) {
        col_copy[ui] = vnew_cm[ui];
        if (col_copy[ui] != 0u) {
            any_elim = true;
        }
        vnew_cm[ui] = 0u;
    }
    dec->var_meta[v_new].ref_count = 0u;

    if (nnz_free > 1u) {
        (void)alloc_rhs_ring_slot(dec, p_slot, dec->var_meta[v_new].seq);
    }
    const bool direct_scale_to_slot = (!rhs_already_scaled && nnz_free > 1u);
    if (direct_scale_to_slot) {
        uint8_t* const slot_rhs = rhs_slot_ptr(dec, p_slot);
        fast_scale_gf32(dec->dispatch_isa, slot_rhs, in_rhs, inv_piv, S);
        in_rhs = slot_rhs;
    } else if (nnz_free > 1u) {
        std::memcpy(rhs_slot_ptr(dec, p_slot), in_rhs, S);
        in_rhs = rhs_slot_ptr(dec, p_slot);
    }

    uint64_t det_mask_stk[kMaxUWords];
    uint64_t* det_mask = acquire_u_scratch(dec, 1u, det_mask_stk, u_words);
    bool any_det = false;
    uint64_t maybe_gc_mask_stk[kMaxVWords];
    uint64_t* maybe_gc_mask = acquire_v_scratch(dec, 3u, maybe_gc_mask_stk, v_words);
    bool any_maybe_gc = false;

    // Gate panel deferral to large active pivot counts (>= 96): for small/medium loss bursts
    // (W=128..1024, L=5%..25%, V2_STREAM_R4), immediate batched 1src elimination keeps in_rhs hot
    // in L1D and avoids panel flush overhead on downward reduction & handle_late_source_var!
    const bool use_panel_defer = (dec->panel_count > 0u) ||
                                 (dec->active_pivots >= kPanelMinPivots && nnz_free > 1u);
    if (SERVAL_UNLIKELY(use_panel_defer && any_elim && dec->panel_count >= 8u)) {
        flush_m2_panel(dec, nullptr);
    }
    const uint32_t col_b = dec->panel_count;
    uint64_t* const pdirty = SERVAL_UNLIKELY(use_panel_defer) ? panel_dirty_mask_ptr(dec) : nullptr;
    uint32_t* const pfacs = SERVAL_UNLIKELY(use_panel_defer) ? panel_facs_ptr(dec) : nullptr;
    bool any_panel_rhs = false;

    if (any_elim) {
        uint8_t** const up_ptrs = down_stg.ptrs;
        uint32_t* const up_c32 = down_stg.c32;
        uint32_t up_cnt = 0u;
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            uint64_t pm = col_copy[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);

                uint32_t* prow = rref_row_ptr(dec, p);
                uint64_t* prmask = row_mask_ptr(dec, p);
                const uint32_t fac = prow[v_new];
                prow[v_new] = 0u;
                bit_clear(prmask, v_new);
                --dec->piv_meta[p].free_nnz;

                const bool skip_rhs = pre_applied_det_rhs && (dec->piv_meta[p].free_nnz == 0u);
                if (!skip_rhs) {
                    if (SERVAL_UNLIKELY(use_panel_defer)) {
                        pfacs[static_cast<size_t>(p) * 8u + col_b] = fac;
                        bit_set(pdirty, p);
                        any_panel_rhs = true;
                    } else {
                        up_ptrs[up_cnt] = rhs_slot_ptr(dec, p);
                        up_c32[up_cnt] = fac;
                        if (++up_cnt == 64u) {
                            batch_matmul_gf32_1src(dec->dispatch_isa, up_ptrs, up_cnt, in_rhs, up_c32, S, /*accumulate=*/true);
                            up_cnt = 0u;
                        }
                    }
                }

                if (nnz_free > 1u) {
                    const Gf32MulPrecomp mul_fac(fac, tbl);
                    for (uint32_t wi = 0u; wi < v_words; ++wi) {
                        uint64_t ow = other_mask[wi];
                        const uint32_t v_base = wi << 6u;
                        while (ow != 0u) {
                            const uint32_t wv = v_base + ctz64_baseline(ow);
                            ow &= (ow - 1ULL);
                            const uint32_t delta = mul_fac.mul(work_row[wv]);
                            const uint32_t old_v = prow[wv];
                            const uint32_t new_v = old_v ^ delta;
                            prow[wv] = new_v;
                            if (old_v == 0u && new_v != 0u) {
                                bit_set(prmask, wv);
                                ++dec->piv_meta[p].free_nnz;
                                bit_set(col_mask_ptr(dec, wv), p);
                                ++dec->var_meta[wv].ref_count;
                            } else if (old_v != 0u && new_v == 0u) {
                                bit_clear(prmask, wv);
                                --dec->piv_meta[p].free_nnz;
                                bit_clear(col_mask_ptr(dec, wv), p);
                                --dec->var_meta[wv].ref_count;
                                if (dec->var_meta[wv].ref_count == 0u) {
                                    bit_set(maybe_gc_mask, wv);
                                    any_maybe_gc = true;
                                }
                            }
                        }
                    }
                }
                if (dec->piv_meta[p].free_nnz == 0u) {
                    bit_set(det_mask, p);
                    any_det = true;
                }
            }
        }
        if (up_cnt > 0u) {
            batch_matmul_gf32_1src(dec->dispatch_isa, up_ptrs, up_cnt, in_rhs, up_c32, S, /*accumulate=*/true);
        }
    }

    if (nnz_free == 1u) {
        if (SERVAL_UNLIKELY(any_panel_rhs || dec->panel_count > 0u)) {
            flush_m2_panel(dec, any_panel_rhs ? in_rhs : nullptr);
        }
        if (any_det) {
            harvest_determined_mask(dec, det_mask, u_words);
        }
        const uint64_t seq = dec->var_meta[v_new].seq;
        ring_store_if_not_older(dec, seq, in_rhs);
        free_var_slot(dec, v_new);
        dec->transient_pinned = true;
        enqueue_delivery(dec, seq, DeliverySlotKind::TransientScratch, transient_slot_idx);
    } else {
        uint32_t* new_row = rref_row_ptr(dec, p_slot);
        uint64_t* new_rmask = row_mask_ptr(dec, p_slot);
        new_row[v_new] = 1u;
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t ow = other_mask[wi];
            new_rmask[wi] = ow;
            const uint32_t v_base = wi << 6u;
            while (ow != 0u) {
                const uint32_t wv = v_base + ctz64_baseline(ow);
                ow &= (ow - 1ULL);
                new_row[wv] = work_row[wv];
                bit_set(col_mask_ptr(dec, wv), p_slot);
                ++dec->var_meta[wv].ref_count;
            }
        }
        dec->piv_meta[p_slot].valid = 1u;
        dec->piv_meta[p_slot].pinned_delivery = 0u;
        dec->piv_meta[p_slot].piv_var = v_new;
        dec->piv_meta[p_slot].piv_seq = dec->var_meta[v_new].seq;
        dec->piv_meta[p_slot].free_nnz = static_cast<uint16_t>(nnz_free - 1u);
        dec->var_meta[v_new].state = static_cast<uint8_t>(VarState::Pivot);
        dec->var_meta[v_new].piv_row = p_slot;
        bit_set(dec->active_piv_mask, p_slot);
        bit_clear(dec->free_piv_mask, p_slot);
        const uint16_t need_uw = static_cast<uint16_t>((p_slot >> 6u) + 1u);
        if (need_uw > dec->u_hi_words) {
            dec->u_hi_words = need_uw;
        }
        ++dec->active_pivots;

        if (any_det) {
            if (SERVAL_UNLIKELY(any_panel_rhs || dec->panel_count > 0u)) {
                flush_m2_panel(dec, any_panel_rhs ? in_rhs : nullptr);
            }
            harvest_determined_mask(dec, det_mask, u_words);
        } else if (SERVAL_UNLIKELY(any_panel_rhs)) {
            panel_pivs_ptr(dec)[dec->panel_count++] = p_slot;
            if (dec->panel_count == 8u) {
                flush_m2_panel(dec);
            }
        }
    }

    if (any_maybe_gc) {
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t gw = maybe_gc_mask[wi];
            const uint32_t base = wi << 6u;
            while (gw != 0u) {
                const uint32_t wv = base + ctz64_baseline(gw);
                gw &= (gw - 1ULL);
                if (dec->var_meta[wv].state == static_cast<uint8_t>(VarState::Free) &&
                    dec->var_meta[wv].ref_count == 0u) {
                    free_var_slot(dec, static_cast<uint16_t>(wv));
                }
            }
        }
    }

    if (dec->delivery_count > 1u) {
        sort_deliveries_by_seq(dec);
    }
    return SERVAL_STATUS_OK;
}

[[nodiscard]] SERVAL_M2_SCALAR_COMPACT bool try_defer_lazy_rhs_insert(M2Decoder* dec,
                                                                   uint64_t repair_ord,
                                                                   uint64_t win_start,
                                                                   uint64_t win_end,
                                                                   const uint8_t* wire_data,
                                                                   const uint32_t* in_row,
                                                                   const uint64_t* in_mask) noexcept {
    V3RowPlan& plan = *dec->row_plan;
    if (dec->lazy_rhs_count >= V3RowPlan::kMaxLazyRhs ||
        dec->panel_count != 0u ||
        dec->active_pivots + 1u >= dec->u_cap ||
        dec->active_pivots >= 32u) {
        return false;
    }

    const uint32_t v_max = dec->v_max;
    const uint32_t u_words = dec->u_hi_words;
    const uint32_t v_words = dec->v_hi_words;
    const auto& tbl = *dec->gf16_tbl;

    uint32_t* const work_row = dec->scalar_scratch + v_max;
    uint64_t work_mask_stk[kMaxVWords];
    uint64_t* const work_mask = acquire_v_scratch(dec, 1u, work_mask_stk, v_words);

    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        uint64_t w = in_mask[wi];
        work_mask[wi] = w;
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t v = base + ctz64_baseline(w);
            w &= (w - 1ULL);
            work_row[v] = in_row[v];
        }
    }

    const uint16_t base_ops = (dec->lazy_rhs_count == 0u) ? 0u : plan.n_lazy_ops;
    uint8_t down_cnt = 0u;
    if (dec->active_pivots > 0u) {
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            uint64_t pm = dec->active_piv_mask[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                const uint16_t pv = dec->piv_meta[p].piv_var;
                if (!bit_test(work_mask, pv)) continue;

                if (SERVAL_UNLIKELY(static_cast<uint32_t>(base_ops) + down_cnt >= V3RowPlan::kMaxLazyOps)) {
                    return false;
                }
                const uint32_t c = work_row[pv];
                bit_clear(work_mask, pv);
                work_row[pv] = 0u;
                plan.lazy_rhs_ops[base_ops + down_cnt] = V3RowPlan::LazyRhsOp{c, static_cast<uint16_t>(p), 0u};
                ++down_cnt;

                const Gf32MulPrecomp mul_c(c, tbl);
                const uint32_t* const prow = rref_row_ptr(dec, p);
                const uint64_t* const rmask =
                    dec->row_free_mask + static_cast<size_t>(p) * static_cast<size_t>(dec->v_words);
                for (uint32_t wi = 0u; wi < v_words; ++wi) {
                    uint64_t rw = rmask[wi];
                    const uint32_t v_base = wi << 6u;
                    while (rw != 0u) {
                        const uint32_t v = v_base + ctz64_baseline(rw);
                        rw &= (rw - 1ULL);
                        const uint32_t prod = mul_c.mul(prow[v]);
                        if (bit_test(work_mask, v)) {
                            const uint32_t nv = work_row[v] ^ prod;
                            work_row[v] = nv;
                            if (nv == 0u) bit_clear(work_mask, v);
                        } else if (prod != 0u) {
                            work_row[v] = prod;
                            bit_set(work_mask, v);
                        }
                    }
                }
            }
        }
    }

    uint32_t nnz_free = 0u;
    uint16_t v_new = kInvalidIdx;
    uint16_t best_ref = 0xFFFFu;
    bool best_aged = false;
    uint64_t best_seq = 0u;
    const uint64_t recent_span =
        (dec->opts.reorder_capacity < 32u) ? static_cast<uint64_t>(dec->opts.reorder_capacity) : 32ULL;
    const uint64_t aged_cut = (dec->high_end > recent_span) ? (dec->high_end - recent_span) : 0ULL;
    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        uint64_t w = work_mask[wi];
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t v = base + ctz64_baseline(w);
            w &= (w - 1ULL);
            ++nnz_free;
            const uint16_t rc = dec->var_meta[v].ref_count;
            const uint64_t vs = dec->var_meta[v].seq;
            const bool is_aged = (vs < aged_cut);
            bool better = (v_new == kInvalidIdx);
            if (!better) {
                if (rc != best_ref) better = (rc < best_ref);
                else if (is_aged != best_aged) better = is_aged;
                else if (is_aged) better = (vs < best_seq);
                else better = (vs > best_seq);
            }
            if (better) {
                v_new = static_cast<uint16_t>(v);
                best_ref = rc;
                best_aged = is_aged;
                best_seq = vs;
            }
        }
    }

    if (nnz_free <= 1u) {
        return false;
    }

    const uint32_t inv_piv = serval::gf32_inv_log_with_tables(work_row[v_new], tbl);
    uint64_t other_mask_stk[kMaxVWords];
    uint64_t* const other_mask = acquire_v_scratch(dec, 2u, other_mask_stk, v_words);
    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        other_mask[wi] = work_mask[wi];
    }
    bit_clear(other_mask, v_new);
    work_row[v_new] = 1u;
    {
        const Gf32MulPrecomp mul_inv(inv_piv, tbl);
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t w = other_mask[wi];
            const uint32_t base = wi << 6u;
            while (w != 0u) {
                const uint32_t v = base + ctz64_baseline(w);
                w &= (w - 1ULL);
                work_row[v] = mul_inv.mul(work_row[v]);
            }
        }
    }

    const uint64_t* const vcm_chk = col_mask_ptr(dec, v_new);
    uint32_t up_need = 0u;
    for (uint32_t ui = 0u; ui < u_words; ++ui) {
        uint64_t pm = vcm_chk[ui];
        const uint32_t p_base = ui << 6u;
        while (pm != 0u) {
            const uint32_t p = p_base + ctz64_baseline(pm);
            pm &= (pm - 1ULL);
            ++up_need;
            if (dec->piv_meta[p].free_nnz == nnz_free) {
                const uint64_t* const prmask = row_mask_ptr(dec, p);
                bool same_m = true;
                for (uint32_t wi = 0u; wi < v_words; ++wi) {
                    if (prmask[wi] != work_mask[wi]) { same_m = false; break; }
                }
                if (same_m) {
                    const uint32_t* const prow = rref_row_ptr(dec, p);
                    const Gf32MulPrecomp mul_fac(prow[v_new], tbl);
                    bool all_cancel = true;
                    for (uint32_t wi = 0u; wi < v_words && all_cancel; ++wi) {
                        uint64_t ow = other_mask[wi];
                        const uint32_t v_base = wi << 6u;
                        while (ow != 0u) {
                            const uint32_t wv = v_base + ctz64_baseline(ow);
                            ow &= (ow - 1ULL);
                            if (prow[wv] != mul_fac.mul(work_row[wv])) {
                                all_cancel = false;
                                break;
                            }
                        }
                    }
                    if (all_cancel) {
                        return false;
                    }
                }
            }
        }
    }
    if (static_cast<uint32_t>(base_ops) + down_cnt + up_need > V3RowPlan::kMaxLazyOps) {
        return false;
    }

    const uint16_t p_slot = find_free_pivot_slot(dec);
    if (SERVAL_UNLIKELY(p_slot == kInvalidIdx)) {
        return false;
    }

    (void)alloc_rhs_ring_slot(dec, p_slot, dec->var_meta[v_new].seq);
    std::memcpy(rhs_slot_ptr(dec, p_slot), wire_data, dec->coded_bytes);

    uint64_t col_copy_stk[kMaxUWords];
    uint64_t* const col_copy = acquire_u_scratch(dec, 0u, col_copy_stk, u_words);
    uint64_t* const vnew_cm = col_mask_ptr(dec, v_new);
    bool any_elim = false;
    for (uint32_t ui = 0u; ui < u_words; ++ui) {
        col_copy[ui] = vnew_cm[ui];
        if (col_copy[ui] != 0u) any_elim = true;
        vnew_cm[ui] = 0u;
    }
    dec->var_meta[v_new].ref_count = 0u;

    uint64_t maybe_gc_mask_stk[kMaxVWords];
    uint64_t* const maybe_gc_mask = acquire_v_scratch(dec, 3u, maybe_gc_mask_stk, v_words);
    bool any_maybe_gc = false;

    const uint8_t up_off = static_cast<uint8_t>(base_ops + down_cnt);
    uint8_t up_cnt = 0u;
    if (any_elim) {
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            uint64_t pm = col_copy[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                uint32_t* const prow = rref_row_ptr(dec, p);
                uint64_t* const prmask = row_mask_ptr(dec, p);
                const uint32_t fac = prow[v_new];
                prow[v_new] = 0u;
                bit_clear(prmask, v_new);
                --dec->piv_meta[p].free_nnz;

                plan.lazy_rhs_ops[up_off + up_cnt] = V3RowPlan::LazyRhsOp{fac, static_cast<uint16_t>(p), 0u};
                ++up_cnt;

                const Gf32MulPrecomp mul_fac(fac, tbl);
                for (uint32_t wi = 0u; wi < v_words; ++wi) {
                    uint64_t ow = other_mask[wi];
                    const uint32_t v_base = wi << 6u;
                    while (ow != 0u) {
                        const uint32_t wv = v_base + ctz64_baseline(ow);
                        ow &= (ow - 1ULL);
                        const uint32_t delta = mul_fac.mul(work_row[wv]);
                        const uint32_t old_v = prow[wv];
                        const uint32_t new_v = old_v ^ delta;
                        prow[wv] = new_v;
                        if (old_v == 0u && new_v != 0u) {
                            bit_set(prmask, wv);
                            ++dec->piv_meta[p].free_nnz;
                            bit_set(col_mask_ptr(dec, wv), p);
                            ++dec->var_meta[wv].ref_count;
                        } else if (old_v != 0u && new_v == 0u) {
                            bit_clear(prmask, wv);
                            --dec->piv_meta[p].free_nnz;
                            bit_clear(col_mask_ptr(dec, wv), p);
                            --dec->var_meta[wv].ref_count;
                            if (dec->var_meta[wv].ref_count == 0u) {
                                bit_set(maybe_gc_mask, wv);
                                any_maybe_gc = true;
                            }
                        }
                    }
                }
            }
        }
    }

    uint32_t* const new_row = rref_row_ptr(dec, p_slot);
    uint64_t* const new_rmask = row_mask_ptr(dec, p_slot);
    new_row[v_new] = 1u;
    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        uint64_t ow = other_mask[wi];
        new_rmask[wi] = ow;
        const uint32_t v_base = wi << 6u;
        while (ow != 0u) {
            const uint32_t wv = v_base + ctz64_baseline(ow);
            ow &= (ow - 1ULL);
            new_row[wv] = work_row[wv];
            bit_set(col_mask_ptr(dec, wv), p_slot);
            ++dec->var_meta[wv].ref_count;
        }
    }
    dec->piv_meta[p_slot].valid = 1u;
    dec->piv_meta[p_slot].pinned_delivery = 0u;
    dec->piv_meta[p_slot].piv_var = v_new;
    dec->piv_meta[p_slot].piv_seq = dec->var_meta[v_new].seq;
    dec->piv_meta[p_slot].free_nnz = static_cast<uint16_t>(nnz_free - 1u);
    dec->var_meta[v_new].state = static_cast<uint8_t>(VarState::Pivot);
    dec->var_meta[v_new].piv_row = p_slot;
    bit_set(dec->active_piv_mask, p_slot);
    bit_clear(dec->free_piv_mask, p_slot);
    const uint16_t need_uw = static_cast<uint16_t>((p_slot >> 6u) + 1u);
    if (need_uw > dec->u_hi_words) {
        dec->u_hi_words = need_uw;
    }
    ++dec->active_pivots;

    if (any_maybe_gc) {
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t gw = maybe_gc_mask[wi];
            const uint32_t base = wi << 6u;
            while (gw != 0u) {
                const uint32_t wv = base + ctz64_baseline(gw);
                gw &= (gw - 1ULL);
                if (dec->var_meta[wv].state == static_cast<uint8_t>(VarState::Free) &&
                    dec->var_meta[wv].ref_count == 0u) {
                    free_var_slot(dec, static_cast<uint16_t>(wv));
                }
            }
        }
    }

    const uint32_t idx = dec->lazy_rhs_count++;
    plan.lazy_rhs_items[idx] = V3RowPlan::LazyRhsItem{
        repair_ord, win_start, win_end, inv_piv, p_slot,
        static_cast<uint8_t>(base_ops), down_cnt, up_off, up_cnt, 0u};
    plan.n_lazy_ops = static_cast<uint16_t>(up_off + up_cnt);
    if (idx == 0u || win_start < plan.lazy_min_win_start) plan.lazy_min_win_start = win_start;
    if (idx == 0u || win_end > plan.lazy_max_win_end) plan.lazy_max_win_end = win_end;
    return true;
}

SERVAL_M2_SCALAR_COMPACT void cancel_known_cauchy_window(M2Decoder* dec,
                                uint32_t cauchy_k,
                                uint64_t win_start,
                                uint64_t win_end,
                                bool bits_valid,
                                uint8_t* in_rhs) noexcept {
    const uint32_t rcap = dec->ring_cap;
    const uint32_t bmask = dec->bit_mask;
    const size_t S = dec->coded_bytes;
    const uint8_t* ptrs[64];
    uint32_t coeffs[64];
    uint32_t cnt = 0u;

    auto flush_batch = [&]() noexcept {
        if (cnt > 0u) {
            batch_matmul_gf32_1dst(dec->dispatch_isa, in_rhs, ptrs, cnt, coeffs, S, /*accumulate=*/true);
            cnt = 0u;
        }
    };

    if (bits_valid) {
        const uint64_t known_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
        uint64_t cur = win_start;
        while (cur < known_hi) {
            const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
            const uint32_t wi = pos >> 6u;
            const uint32_t lo_b = pos & 63u;
            const uint64_t rem = known_hi - cur;
            const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                      ? static_cast<uint32_t>(rem)
                                      : (64u - lo_b);
            uint64_t kw = (dec->known_bits[wi] & word_range_mask(lo_b, lo_b + take)) >> lo_b;
            if (kw != 0u) {
                uint32_t base_rslot = ring_slot_fast(dec, cur);
                while (kw != 0u) {
                    const uint32_t b = ctz64_baseline(kw);
                    kw &= (kw - 1ULL);
                    uint32_t rslot = base_rslot + b;
                    if (rslot >= rcap) rslot -= rcap;
                    const uint64_t s = cur + static_cast<uint64_t>(b);
                    ptrs[cnt] = ring_slot_ptr(dec, rslot);
                    coeffs[cnt] = cauchy_coeff_gf32(*dec->gf16_tbl, cauchy_k, s);
                    if (++cnt == 64u) {
                        flush_batch();
                    }
                }
            }
            cur += take;
        }
    } else {
        uint32_t rslot = ring_slot_fast(dec, win_start);
        for (uint64_t s = win_start; s < win_end; ++s) {
            const RingTag& tag = dec->ring_tags[rslot];
            if (tag.valid != 0u && tag.seq == s) {
                ptrs[cnt] = ring_slot_ptr(dec, rslot);
                coeffs[cnt] = cauchy_coeff_gf32(*dec->gf16_tbl, cauchy_k, s);
                if (++cnt == 64u) {
                    flush_batch();
                }
            }
            if (++rslot == rcap) rslot = 0u;
        }
    }
    flush_batch();
}

SERVAL_M2_SCALAR_COMPACT uint32_t project_expired_below(M2Decoder* dec, uint64_t expire_floor) noexcept;

[[nodiscard]] SERVAL_M2_SCALAR_COMPACT bool validate_reduced_candidates_framing(
    M2Decoder* dec,
    const uint32_t* red_row,
    const uint64_t* red_mask,
    uint32_t nnz_free,
    uint16_t v_piv,
    const uint8_t* red_rhs,
    uint16_t ignore_piv_row,
    uint64_t live_floor,
    bool* out_has_live_prop_match = nullptr) noexcept {
    if (out_has_live_prop_match != nullptr) {
        *out_has_live_prop_match = false;
    }
    if (dec->exact_fixed_framing && out_has_live_prop_match == nullptr) {
        return true;
    }
    if (dec->lazy_rhs_count > 0u) {
        flush_lazy_rhs_batch(dec);
    }
    if (dec->panel_count > 0u) {
        flush_m2_panel(dec);
    }

    const auto& tbl = *dec->gf16_tbl;
    const uint32_t v_words = dec->v_hi_words;
    const uint32_t u_words = dec->u_hi_words;
    const size_t S = dec->coded_bytes;
    const uint32_t inv_piv = serval::gf32_inv_log_with_tables(red_row[v_piv], tbl);

    uint32_t* const norm_row = dec->scalar_scratch + dec->v_max;
    uint64_t other_mask_stk[kMaxVWords];
    uint64_t* const other_mask = acquire_v_scratch(dec, 2u, other_mask_stk, v_words);
    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        other_mask[wi] = red_mask[wi];
    }
    bit_clear(other_mask, v_piv);
    if (nnz_free > 1u) {
        const Gf32MulPrecomp mul_inv(inv_piv, tbl);
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t w = other_mask[wi];
            const uint32_t base = wi << 6u;
            while (w != 0u) {
                const uint32_t wv = base + ctz64_baseline(w);
                w &= (w - 1ULL);
                norm_row[wv] = mul_inv.mul(red_row[wv]);
            }
        }
    }
    norm_row[v_piv] = 1u;

    uint8_t* const norm_rhs = scratch_slot_ptr(dec, 3u);
    uint8_t* const cand_rhs = scratch_slot_ptr(dec, 4u);
    bool norm_ready = false;

    if (!dec->exact_fixed_framing && nnz_free == 1u &&
        dec->var_meta[v_piv].seq >= live_floor) {
        fast_scale_gf32(dec->dispatch_isa, norm_rhs, red_rhs, inv_piv, S);
        norm_ready = true;
        if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, norm_rhs))) {
            return false;
        }
    }

    const uint64_t* const vcm_chk = col_mask_ptr(dec, v_piv);
    for (uint32_t ui = 0u; ui < u_words; ++ui) {
        uint64_t pm = vcm_chk[ui];
        const uint32_t p_base = ui << 6u;
        while (pm != 0u) {
            const uint32_t p = p_base + ctz64_baseline(pm);
            pm &= (pm - 1ULL);
            if (p == ignore_piv_row ||
                dec->piv_meta[p].free_nnz != nnz_free ||
                dec->piv_meta[p].piv_seq < live_floor) {
                continue;
            }
            const uint32_t* const prow = rref_row_ptr(dec, p);
            const uint32_t fac = prow[v_piv];
            if (nnz_free > 1u) {
                const uint64_t* const prmask = row_mask_ptr(dec, p);
                bool same_mask = true;
                for (uint32_t wi = 0u; wi < v_words; ++wi) {
                    if (prmask[wi] != red_mask[wi]) {
                        same_mask = false;
                        break;
                    }
                }
                if (!same_mask) {
                    continue;
                }
                const Gf32MulPrecomp mul_fac(fac, tbl);
                bool prop = true;
                for (uint32_t wi = 0u; wi < v_words && prop; ++wi) {
                    uint64_t ow = other_mask[wi];
                    const uint32_t v_base = wi << 6u;
                    while (ow != 0u) {
                        const uint32_t wv = v_base + ctz64_baseline(ow);
                        ow &= (ow - 1ULL);
                        if (prow[wv] != mul_fac.mul(norm_row[wv])) {
                            prop = false;
                            break;
                        }
                    }
                }
                if (!prop) {
                    continue;
                }
            }
            if (out_has_live_prop_match != nullptr) {
                *out_has_live_prop_match = true;
            }
            if (!dec->exact_fixed_framing) {
                if (!norm_ready) {
                    fast_scale_gf32(dec->dispatch_isa, norm_rhs, red_rhs, inv_piv, S);
                    norm_ready = true;
                }
                std::memcpy(cand_rhs, rhs_slot_ptr(dec, p), S);
                const uint8_t* norm_src = norm_rhs;
                batch_matmul_gf32_1dst(dec->dispatch_isa, cand_rhs, &norm_src, 1u, &fac, S,
                                       /*accumulate=*/true);
                if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, cand_rhs))) {
                    return false;
                }
            }
        }
    }
    return true;
}

[[nodiscard]] SERVAL_M2_SCALAR_COMPACT serval_status_t prevalidate_repair_before_expiry(
    M2Decoder* dec,
    bool is_cauchy,
    uint32_t cauchy_k,
    uint64_t win_start,
    const uint32_t* miss_packed,
    uint32_t total_unknowns,
    const uint8_t* in_rhs,
    uint64_t cand_expire_floor) noexcept {
    const auto& tbl = *dec->gf16_tbl;
    const uint32_t v_words = dec->v_hi_words;
    const uint32_t u_words = dec->u_hi_words;
    const size_t S = dec->coded_bytes;

    bool expiry_frees_pivot = false;
    if (dec->active_pivots == dec->u_cap) {
        for (uint32_t wi = 0u; wi < v_words && !expiry_frees_pivot; ++wi) {
            uint64_t aw = dec->active_var_mask[wi];
            const uint32_t base = wi << 6u;
            while (aw != 0u) {
                const uint32_t v = base + ctz64_baseline(aw);
                aw &= (aw - 1ULL);
                if (dec->var_meta[v].seq < cand_expire_floor &&
                    (dec->var_meta[v].state == static_cast<uint8_t>(VarState::Pivot) ||
                     dec->var_meta[v].ref_count > 0u)) {
                    expiry_frees_pivot = true;
                    break;
                }
            }
        }
    }

    uint32_t* const work_row = dec->scalar_scratch;
    uint64_t work_mask_stk[kMaxVWords];
    uint64_t* const work_mask = acquire_v_scratch(dec, 1u, work_mask_stk, v_words);
    uint32_t k_new_nz = 0u;
    uint32_t coeff_new = 0u;
    uint32_t existing_nz = 0u;

    if (is_cauchy) {
        for (uint32_t k = 0u; k < total_unknowns; ++k) {
            const uint32_t mp = miss_packed[k];
            const uint64_t s = win_start + static_cast<uint64_t>(mp & 0xFFFFu);
            const uint16_t ev = static_cast<uint16_t>(mp >> 16u);
            const uint32_t coeff = cauchy_coeff_gf32(tbl, cauchy_k, s);
            if (coeff == 0u) continue;
            if (ev == kInvalidIdx) {
                ++k_new_nz;
                coeff_new = coeff;
            } else {
                work_row[ev] = coeff;
                bit_set(work_mask, ev);
                ++existing_nz;
            }
        }
    } else {
        V3WindowCoeffCursor cur_eval{};
        cur_eval.init(dec->crt, *dec->row_plan, tbl, win_start);
        for (uint32_t k = 0u; k < total_unknowns; ++k) {
            const uint32_t mp = miss_packed[k];
            const uint16_t ev = static_cast<uint16_t>(mp >> 16u);
            const uint32_t coeff = static_cast<uint32_t>(cur_eval.eval_offset(mp & 0xFFFFu));
            if (coeff == 0u) continue;
            if (ev == kInvalidIdx) {
                ++k_new_nz;
                coeff_new = coeff;
            } else {
                work_row[ev] = coeff;
                bit_set(work_mask, ev);
                ++existing_nz;
            }
        }
    }

    if (k_new_nz >= 2u) {
        if (dec->active_pivots == dec->u_cap && !expiry_frees_pivot) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        return SERVAL_STATUS_OK;
    }

    if (dec->lazy_rhs_count > 0u) {
        flush_lazy_rhs_batch(dec);
    }
    if (dec->panel_count > 0u) {
        flush_m2_panel(dec);
    }

    uint8_t* const chk_rhs = scratch_slot_ptr(dec, 5u);
    std::memcpy(chk_rhs, in_rhs, S);

    if (existing_nz > 0u && dec->active_pivots > 0u) {
        const uint8_t* ptrs[64];
        uint32_t c32[64];
        uint32_t piv_cnt = 0u;
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            uint64_t pm = dec->active_piv_mask[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                const uint16_t pv = dec->piv_meta[p].piv_var;
                if (!bit_test(work_mask, pv)) {
                    continue;
                }
                const uint32_t c = work_row[pv];
                bit_clear(work_mask, pv);
                work_row[pv] = 0u;
                if (c == 0u) {
                    continue;
                }
                const Gf32MulPrecomp mul_c(c, tbl);
                ptrs[piv_cnt] = rhs_slot_ptr(dec, p);
                c32[piv_cnt] = c;
                if (++piv_cnt == 64u) {
                    batch_matmul_gf32_1dst(dec->dispatch_isa, chk_rhs, ptrs, piv_cnt, c32, S, /*accumulate=*/true);
                    piv_cnt = 0u;
                }
                const uint32_t* const prow = rref_row_ptr(dec, p);
                const uint64_t* const rmask = row_mask_ptr(dec, p);
                for (uint32_t wi = 0u; wi < v_words; ++wi) {
                    uint64_t rw = rmask[wi];
                    const uint32_t v_base = wi << 6u;
                    while (rw != 0u) {
                        const uint32_t v = v_base + ctz64_baseline(rw);
                        rw &= (rw - 1ULL);
                        const uint32_t prod = mul_c.mul(prow[v]);
                        if (bit_test(work_mask, v)) {
                            const uint32_t nv = work_row[v] ^ prod;
                            work_row[v] = nv;
                            if (nv == 0u) {
                                bit_clear(work_mask, v);
                            }
                        } else {
                            work_row[v] = prod;
                            bit_set(work_mask, v);
                        }
                    }
                }
            }
        }
        if (piv_cnt > 0u) {
            batch_matmul_gf32_1dst(dec->dispatch_isa, chk_rhs, ptrs, piv_cnt, c32, S, /*accumulate=*/true);
        }
    }

    uint32_t nnz_existing = 0u;
    uint16_t v_piv = kInvalidIdx;
    for (uint32_t wi = 0u; wi < v_words; ++wi) {
        uint64_t w = work_mask[wi];
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t v = base + ctz64_baseline(w);
            w &= (w - 1ULL);
            ++nnz_existing;
            if (v_piv == kInvalidIdx) {
                v_piv = static_cast<uint16_t>(v);
            }
        }
    }

    if (k_new_nz == 1u) {
        if (nnz_existing == 0u) {
            if (!dec->exact_fixed_framing) {
                uint8_t* const norm_rhs = scratch_slot_ptr(dec, 3u);
                fast_scale_gf32(dec->dispatch_isa, norm_rhs, chk_rhs,
                                serval::gf32_inv_log_with_tables(coeff_new, tbl), S);
                if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, norm_rhs))) {
                    ++dec->stats.inconsistent_rejected;
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
            }
            return SERVAL_STATUS_OK;
        }
        if (dec->active_pivots == dec->u_cap && !expiry_frees_pivot) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        return SERVAL_STATUS_OK;
    }

    if (nnz_existing == 0u) {
        if (is_all_zero_bytes(chk_rhs, S)) {
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    const bool need_prop_check =
        (nnz_existing > 1u && dec->active_pivots == dec->u_cap && !expiry_frees_pivot);
    bool has_live_prop_match = false;
    if (!validate_reduced_candidates_framing(
            dec, work_row, work_mask, nnz_existing, v_piv, chk_rhs,
            /*ignore_piv_row=*/kInvalidIdx, cand_expire_floor,
            need_prop_check ? &has_live_prop_match : nullptr)) {
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    if (need_prop_check && (dec->transient_pinned || !has_live_prop_match)) {
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    return SERVAL_STATUS_OK;
}

[[nodiscard]] serval_status_t process_repair_internal(M2Decoder* dec,
                                                      uint64_t repair_ord,
                                                      uint64_t newest_seq,
                                                      const uint8_t* wire_data,
                                                      bool from_deferred) noexcept {
    if (newest_seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t win_end = newest_seq + 1u;
    const uint64_t win_start =
        (win_end > static_cast<uint64_t>(dec->r4.w)) ? (win_end - static_cast<uint64_t>(dec->r4.w)) : 0u;

    if (dec->has_any_event) {
        if (win_end > dec->high_end &&
            (win_end - dec->high_end) > (static_cast<uint64_t>(dec->ring_cap) + 32ULL)) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        const uint64_t min_allowed_end =
            (dec->high_end > static_cast<uint64_t>(dec->opts.reorder_capacity))
                ? (dec->high_end - static_cast<uint64_t>(dec->opts.reorder_capacity))
                : 0u;
        if (win_end < min_allowed_end) {
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }
    }

    const bool is_backward = dec->has_any_event && (win_end < dec->high_end);

    if (!from_deferred && dec->deferred_count > 0u) {
        uint64_t dm = dec->def_active_mask;
        while (dm != 0u) {
            const uint32_t q = ctz64_baseline(dm);
            dm &= (dm - 1ULL);
            if (dec->def_tags[q].repair_ord == repair_ord &&
                dec->def_tags[q].newest_seq == newest_seq) {
                if (std::memcmp(def_slot_ptr(dec, q), wire_data, dec->coded_bytes) == 0) {
                    return SERVAL_STATUS_DUPLICATE_PACKET;
                }
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        }
    }

    const bool is_cauchy = (repair_ord >> 63u) != 0u;
    const uint32_t cauchy_k = static_cast<uint32_t>(repair_ord & 0x7FFFFFFFu);
    const bool can_diff = (!is_cauchy && dec->has_r4_profile) && dec->cache_valid;
#if defined(__GNUC__) || defined(__clang__)
    if (!is_cauchy && dec->dispatch_isa == StreamIsa::Avx512Gfni && dec->cache_data != nullptr) {
        const size_t Spf = dec->coded_bytes;
        if (wire_data != nullptr) {
            __builtin_prefetch(wire_data, 0, 3);
            if (Spf > 512u) __builtin_prefetch(wire_data + 512u, 0, 3);
            if (Spf > 1024u) __builtin_prefetch(wire_data + 1024u, 0, 3);
        }

    }
#endif
    const uint32_t ring_cap = dec->ring_cap;
    const uint32_t v_max = dec->v_max;
    const uint64_t eff_high_end = (!dec->has_any_event || win_end > dec->high_end) ? win_end : dec->high_end;
    const uint64_t cand_expire_floor =
        (eff_high_end > static_cast<uint64_t>(dec->ring_cap))
            ? (eff_high_end - static_cast<uint64_t>(dec->ring_cap))
            : 0u;
    uint32_t expirable_vars = 0u;
    if (SERVAL_UNLIKELY(dec->active_vars > 0u && cand_expire_floor > 0u &&
                        (!dec->min_active_seq_valid || dec->min_active_var_seq < cand_expire_floor))) {
        for (uint32_t wi = 0u; wi < dec->v_hi_words; ++wi) {
            uint64_t aw = dec->active_var_mask[wi];
            const uint32_t base = wi << 6u;
            while (aw != 0u) {
                const uint32_t v = base + ctz64_baseline(aw);
                aw &= (aw - 1ULL);
                if (dec->var_meta[v].seq < cand_expire_floor) {
                    ++expirable_vars;
                }
            }
        }
    }
    const uint32_t max_new_allowed = (v_max - dec->active_vars) + expirable_vars;
    const uint32_t bmask = dec->bit_mask;
    const bool bits_valid =
        (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap)) ||
        (win_start >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap));

    uint32_t known_in_win = 0u;
    uint32_t add_needed = 0u;
    uint32_t overlap_present = 0u;
    uint32_t new_vars_needed = 0u;
    uint32_t total_unknowns = 0u;

    uint32_t* const miss_packed = dec->scalar_scratch + 2u * v_max;
    bool cap_exceeded = false;

    auto record_missing = [&](uint64_t s) noexcept -> bool {
        const uint16_t ev = find_var(dec, s);
        if (ev == kInvalidIdx) {
            ++new_vars_needed;
            if (new_vars_needed > max_new_allowed) {
                cap_exceeded = true;
                return false;
            }
        }
        if (total_unknowns < v_max) {
            miss_packed[total_unknowns] =
                (static_cast<uint32_t>(ev) << 16u) | static_cast<uint32_t>(s - win_start);
            ++total_unknowns;
            return true;
        }
        cap_exceeded = true;
        return false;
    };

    uint16_t* pre_add_buf = nullptr;
    uint32_t n_pre_add = 0u;
    bool pre_add_ok = false;

    if (bits_valid) {
        // Ultra-fast 64-bit word scan over [win_start, min(win_end, bit_hi)):
        // aligned interior words inside [cache_lo, cache_hi) hit a 7-instruction
        // zero-SWAR fastpath when (k_w & c_w) == ~0ULL (~95% of words at W=4096..16384!).
        const uint64_t known_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
        const bool c_valid = (!is_cauchy && dec->has_r4_profile) && dec->cache_valid;
        if (c_valid && dec->row_plan != nullptr && (win_end - win_start) <= 65535ULL) {
            pre_add_buf = dec->row_plan->pre_add_off;
            pre_add_ok = true;
        }
        const uint64_t c_lo = dec->cache_lo;
        const uint64_t c_hi = dec->cache_hi;
        uint64_t cur = win_start;
        while (cur < known_hi && !cap_exceeded) {
            const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
            const uint32_t wi = pos >> 6u;
            const uint32_t lo_b = pos & 63u;
            const uint64_t rem = known_hi - cur;
            if (lo_b == 0u && rem >= 64ULL) {
                const uint64_t k_w = dec->known_bits[wi];
                if (c_valid && cur >= c_lo && cur < c_hi && (c_hi - cur) >= 64ULL) {
                    const uint64_t c_w = dec->cache_bits[wi];
                    if (SERVAL_LIKELY((k_w & c_w) == ~0ULL)) {
                        known_in_win += 64u;
                        overlap_present += 64u;
                        cur += 64u;
                        continue;
                    }
                    const uint64_t miss_w = ~k_w;
                    const uint32_t k_cnt = (miss_w == 0u) ? 64u : (64u - popcount64_baseline(miss_w));
                    known_in_win += k_cnt;
                    const uint64_t add_w = k_w & ~c_w;
                    if (add_w != 0ULL) {
                        const uint32_t a_cnt = popcount64_baseline(add_w);
                        add_needed += a_cnt;
                        overlap_present += (k_cnt - a_cnt);
                        if (pre_add_ok && n_pre_add + a_cnt <= 64u) {
                            uint64_t aw = add_w;
                            const uint32_t base_off = static_cast<uint32_t>(cur - win_start);
                            while (aw != 0ULL) {
                                const uint32_t b = ctz64_baseline(aw);
                                aw &= (aw - 1ULL);
                                pre_add_buf[n_pre_add++] = static_cast<uint16_t>(base_off + b);
                            }
                        } else {
                            pre_add_ok = false;
                        }
                    } else {
                        overlap_present += k_cnt;
                    }
                    uint64_t mw = miss_w;
                    while (mw != 0u) {
                        const uint32_t b = ctz64_baseline(mw);
                        mw &= (mw - 1ULL);
                        if (!record_missing(cur + static_cast<uint64_t>(b))) {
                            break;
                        }
                    }
                    cur += 64u;
                    continue;
                }
                if (!c_valid && SERVAL_LIKELY(k_w == ~0ULL)) {
                    known_in_win += 64u;
                    cur += 64u;
                    continue;
                }
            }
            const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                      ? static_cast<uint32_t>(rem)
                                      : (64u - lo_b);
            const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
            const uint64_t k_w = dec->known_bits[wi] & seg_mask;
            const uint64_t miss_raw = (~k_w) & seg_mask;
            const uint32_t k_cnt = (miss_raw == 0u) ? take : popcount64_baseline(k_w);
            known_in_win += k_cnt;

            if (c_valid && k_w != 0u) {
                const uint64_t seg_hi = cur + take;
                uint64_t ov_w = 0ULL;
                if (seg_hi > c_lo && cur < c_hi) {
                    const uint64_t o_lo = (cur > c_lo) ? cur : c_lo;
                    const uint64_t o_hi = (seg_hi < c_hi) ? seg_hi : c_hi;
                    const uint32_t ob0 = lo_b + static_cast<uint32_t>(o_lo - cur);
                    const uint32_t ob1 = lo_b + static_cast<uint32_t>(o_hi - cur);
                    ov_w = k_w & dec->cache_bits[wi] & word_range_mask(ob0, ob1);
                }
                const uint32_t ov_cnt = (ov_w == k_w) ? k_cnt : ((ov_w == 0ULL) ? 0u : popcount64_baseline(ov_w));
                const uint32_t a_cnt = k_cnt - ov_cnt;
                overlap_present += ov_cnt;
                add_needed += a_cnt;
                if (a_cnt > 0u) {
                    if (pre_add_ok && n_pre_add + a_cnt <= 64u) {
                        uint64_t aw = (k_w & ~ov_w) >> lo_b;
                        const uint32_t base_off = static_cast<uint32_t>(cur - win_start);
                        while (aw != 0ULL) {
                            const uint32_t b = ctz64_baseline(aw);
                            aw &= (aw - 1ULL);
                            pre_add_buf[n_pre_add++] = static_cast<uint16_t>(base_off + b);
                        }
                    } else {
                        pre_add_ok = false;
                    }
                }
            }

            uint64_t miss_w = miss_raw >> lo_b;
            while (miss_w != 0u) {
                const uint32_t b = ctz64_baseline(miss_w);
                miss_w &= (miss_w - 1ULL);
                if (!record_missing(cur + static_cast<uint64_t>(b))) {
                    break;
                }
            }
            cur += take;
        }
        // Any tail [max(win_start, bit_hi), win_end) is guaranteed unknown (ahead of bit_hi).
        if (!cap_exceeded && win_end > dec->bit_hi) {
            const uint64_t tail_lo = (win_start > dec->bit_hi) ? win_start : dec->bit_hi;
            for (uint64_t s = tail_lo; s < win_end; ++s) {
                if (!record_missing(s)) {
                    break;
                }
            }
        }
    } else {
        uint32_t rslot = ring_slot_fast(dec, win_start);
        for (uint64_t s = win_start; s < win_end; ++s) {
            const RingTag& tag = dec->ring_tags[rslot];
            if (tag.valid != 0u && tag.seq == s) {
                ++known_in_win;
                if (!is_cauchy && dec->has_r4_profile && dec->cache_valid) {
                    const bool in_c = (s >= dec->cache_lo && s < dec->cache_hi &&
                                       bit_test(dec->cache_bits, static_cast<uint32_t>(s) & bmask));
                    if (in_c) {
                        ++overlap_present;
                    } else {
                        ++add_needed;
                    }
                }
            } else {
                if (!record_missing(s)) {
                    break;
                }
            }
            if (++rslot == ring_cap) rslot = 0u;
        }
    }

    if (cap_exceeded) {
        if (!from_deferred && (!dec->has_any_event || win_end > dec->high_end) &&
            dec->deferred_count < dec->def_cap) {
            const uint64_t cap_mask =
                (dec->def_cap >= 64u) ? ~0ULL : ((1ULL << dec->def_cap) - 1ULL);
            const uint64_t free_m = (~dec->def_active_mask) & cap_mask;
            if (free_m != 0u) {
                const uint32_t q = ctz64_baseline(free_m);
                std::memcpy(def_slot_ptr(dec, q), wire_data, dec->coded_bytes);
                dec->def_tags[q].repair_ord = repair_ord;
                dec->def_tags[q].newest_seq = newest_seq;
                dec->def_tags[q].wire_bytes = dec->opts.packet_bytes;
                dec->def_tags[q].valid = 1u;
                dec->def_tags[q].blocked_pivots = dec->active_pivots;
                dec->def_tags[q].blocked_vars = dec->active_vars;
                dec->def_active_mask |= (1ULL << q);
                ++dec->deferred_count;
                return SERVAL_STATUS_DEFERRED;
            }
        }
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    if (!is_cauchy && dec->exact_fixed_framing && expirable_vars == 0u &&
        total_unknowns >= 2u && dec->delivery_count == 0u &&
        dec->r4.w >= 512u && dec->crt.tier == 1u && m2_tier1_is_cold_sfu(dec->r4.w)) {
        if (!dec->row_plan->lazy_all3_crt && m2_tier1_is_multistream() &&
            (!can_diff || dec->cache_count == 0u)) {
            dec->row_plan->lazy_all3_crt = true;
            dec->crt_cache_valid = false;
        }
        V3RowPlan& lplan = *dec->row_plan;
        v3_make_row_coeffs(dec->crt, dec->opts.code_seed, dec->opts.session_epoch,
                           repair_ord, *dec->gf16_tbl, lplan);
        uint32_t* const l_in_row = dec->scalar_scratch;
        uint32_t* const l_added_vars = dec->scalar_scratch + 3u * v_max;
        uint32_t l_added_count = 0u;
        uint64_t l_in_mask_stk[kMaxVWords];
        uint64_t* const l_in_mask = acquire_v_scratch(dec, 0u, l_in_mask_stk);
        V3WindowCoeffCursor l_cur{};
        l_cur.init(dec->crt, lplan, *dec->gf16_tbl, win_start);
        bool var_alloc_fail = false;
        for (uint32_t k = 0u; k < total_unknowns; ++k) {
            const uint32_t mp = miss_packed[k];
            const uint32_t off = mp & 0xFFFFu;
            const uint64_t s_unk = win_start + static_cast<uint64_t>(off);
            uint16_t v = static_cast<uint16_t>(mp >> 16u);
            if (v == kInvalidIdx) {
                v = alloc_free_var(dec, s_unk);
                if (v == kInvalidIdx) {
                    for (uint32_t i = 0u; i < l_added_count; ++i) {
                        free_var_slot(dec, static_cast<uint16_t>(l_added_vars[i]));
                    }
                    var_alloc_fail = true;
                    break;
                }
                l_added_vars[l_added_count++] = v;
            }
            const uint32_t coeff = static_cast<uint32_t>(l_cur.eval_offset(off));
            if (coeff != 0u) {
                l_in_row[v] = coeff;
                bit_set(l_in_mask, v);
            }
        }
        if (SERVAL_UNLIKELY(var_alloc_fail)) {
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        if (try_defer_lazy_rhs_insert(dec, repair_ord, win_start, win_end, wire_data, l_in_row, l_in_mask)) {
            for (uint32_t i = 0u; i < l_added_count; ++i) {
                const uint16_t av = static_cast<uint16_t>(l_added_vars[i]);
                if (dec->var_meta[av].state == static_cast<uint8_t>(VarState::Free) &&
                    dec->var_meta[av].ref_count == 0u) {
                    free_var_slot(dec, av);
                }
            }
            if (is_backward && !from_deferred) {
                ++dec->stats.backward_endpoints;
            }
            if (!dec->has_any_event || win_end > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = win_end;
            }
            if (dec->delivery_count == 0u) {
                (void)m2_decoder_project_expired(dec);
            }
            return SERVAL_STATUS_OK;
        }
        if (dec->lazy_rhs_count > 0u) {
            flush_lazy_rhs_batch(dec);
        }
        uint8_t* const c_rhs = scratch_slot_ptr(dec, 0u);
        eval_r4_window_sum_fresh(dec, repair_ord, wire_data, win_start, win_end,
                                 /*zero_unknowns=*/false, /*need_row_coeffs=*/false, c_rhs);
        const serval_status_t cst =
            insert_reduced_equation_tx(dec, l_in_row, l_in_mask, c_rhs, /*already_reduced=*/false, false);
        if (cst != SERVAL_STATUS_OK) {
            for (uint32_t i = 0u; i < l_added_count; ++i) {
                free_var_slot(dec, static_cast<uint16_t>(l_added_vars[i]));
            }
            if (cst == SERVAL_STATUS_DEPENDENT_REPAIR) {
                if (is_backward && !from_deferred) ++dec->stats.backward_endpoints;
                if (!dec->has_any_event || win_end > dec->high_end) {
                    dec->has_any_event = true;
                    dec->high_end = win_end;
                }
            }
            return cst;
        }
        for (uint32_t i = 0u; i < l_added_count; ++i) {
            const uint16_t av = static_cast<uint16_t>(l_added_vars[i]);
            if (dec->var_meta[av].state == static_cast<uint8_t>(VarState::Free) &&
                dec->var_meta[av].ref_count == 0u) {
                free_var_slot(dec, av);
            }
        }
        if (is_backward && !from_deferred) ++dec->stats.backward_endpoints;
        if (!dec->has_any_event || win_end > dec->high_end) {
            dec->has_any_event = true;
            dec->high_end = win_end;
        }
        if (dec->delivery_count == 0u) {
            (void)m2_decoder_project_expired(dec);
        }
        return SERVAL_STATUS_OK;
    }

    uint8_t* in_rhs = scratch_slot_ptr(dec, 0u);
    uint32_t fast_1unk_coeff = 0u;
    bool have_fast_1unk_coeff = false;
    bool flushed_non_lazy = false;
    if (SERVAL_UNLIKELY(dec->lazy_rhs_count > 0u)) {
        flush_lazy_rhs_batch(dec);
        flushed_non_lazy = true;
    }

    if (SERVAL_UNLIKELY(is_cauchy)) {
        std::memcpy(in_rhs, wire_data, dec->coded_bytes);
        if (known_in_win > 0u) {
            cancel_known_cauchy_window(dec, cauchy_k, win_start, win_end, bits_valid, in_rhs);
        }
    } else if (SERVAL_UNLIKELY(flushed_non_lazy)) {
        eval_r4_window_sum_fresh(dec, repair_ord, wire_data, win_start, win_end,
                                 total_unknowns == 0u, /*need_row_coeffs=*/(total_unknowns >= 1u), in_rhs);
    } else {
#if defined(__GNUC__) || defined(__clang__)
        if (dec->dispatch_isa == StreamIsa::Avx512Gfni && dec->cache_data != nullptr) {
            const size_t Spf = dec->coded_bytes;
            const uint8_t* const mb = dec->cache_data;
            for (uint32_t mj = 0u; mj < 4u; ++mj) {
                const uint8_t* const mp = mb + static_cast<size_t>(mj) * Spf;
                __builtin_prefetch(mp, 0, 3);
                if (Spf > 512u) __builtin_prefetch(mp + 512u, 0, 3);
                if (Spf > 1024u) __builtin_prefetch(mp + 1024u, 0, 3);
            }
        }
#endif
        V3RowPlan& plan = *dec->row_plan;
        const uint32_t diff_rem =
            (can_diff && dec->cache_count >= overlap_present) ? (dec->cache_count - overlap_present) : 0u;
        const uint32_t diff_ops = diff_rem + add_needed;
        if (SERVAL_UNLIKELY(dec->crt.tier == 1u && !can_diff && !plan.lazy_all3_crt && m2_tier1_is_multistream())) {
            dec->row_plan->lazy_all3_crt = true;
            dec->crt_cache_valid = false;
        }
        const uint32_t direct_cap = (dec->crt.tier == 0u) ? 22u : 44u;
        const bool use_direct =
            ((!can_diff || (dec->cache_count == 0u && plan.lazy_all3_crt)) && known_in_win <= direct_cap) ||
            (can_diff && dec->cache_count > 0u && known_in_win <= 10u && diff_ops >= known_in_win);
        bool has_row_coeffs = false;
        if (!use_direct && total_unknowns == 0u) {
            if (known_in_win > 0u) {
                v3_make_emit_coeffs(dec->crt, dec->opts.code_seed,
                                    dec->opts.session_epoch, repair_ord,
                                    plan.eval_slots, plan.eval_coeffs, plan.wm16);
            }
        } else if (!use_direct && total_unknowns == 1u) {
            const uint64_t s1_target = win_start + static_cast<uint64_t>(miss_packed[0] & 0xFFFFu);
            fast_1unk_coeff = static_cast<uint32_t>(v3_make_emit_and_1coeff(
                dec->crt, dec->opts.code_seed,
                dec->opts.session_epoch, repair_ord, s1_target, *dec->gf16_tbl,
                plan.eval_slots, plan.eval_coeffs, plan.wm16));
            have_fast_1unk_coeff = true;
        } else {
            v3_make_row_coeffs(dec->crt, dec->opts.code_seed,
                               dec->opts.session_epoch, repair_ord, *dec->gf16_tbl, plan);
            has_row_coeffs = true;
        }

        if (known_in_win > 0u) {
            const uint16_t* const pre_add_ptr =
                (pre_add_ok && n_pre_add == add_needed) ? pre_add_buf : nullptr;
            compute_known_window_sum(dec, plan, wire_data, win_start, win_end,
                                     known_in_win, add_needed, diff_ops, use_direct, can_diff,
                                     bits_valid, total_unknowns == 0u, has_row_coeffs, pre_add_ptr, in_rhs);
        } else {
            std::memcpy(in_rhs, wire_data, dec->coded_bytes);
        }
    }

    if (total_unknowns == 0u) {
        if (dispatch_stream_is_zero_buf(dec->dispatch_isa, in_rhs, dec->coded_bytes)) {
            if (SERVAL_UNLIKELY(expirable_vars > 0u)) {
                (void)project_expired_below(dec, cand_expire_floor);
            }
            if (is_backward && !from_deferred) {
                ++dec->stats.backward_endpoints;
            }
            if (!dec->has_any_event || win_end > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = win_end;
            }
            ++dec->stats.dependent_repairs;
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    if (SERVAL_LIKELY(total_unknowns == 1u)) {
        const uint32_t mp = miss_packed[0];
        const uint64_t s = win_start + static_cast<uint64_t>(mp & 0xFFFFu);
        const uint16_t existing_v = static_cast<uint16_t>(mp >> 16u);
        const auto& tbl = *dec->gf16_tbl;
        const uint32_t coeff = SERVAL_UNLIKELY(is_cauchy)
            ? cauchy_coeff_gf32(tbl, cauchy_k, s)
            : (have_fast_1unk_coeff ? fast_1unk_coeff
                                    : static_cast<uint32_t>(v3_eval_coeff16(dec->crt, *dec->row_plan, tbl, s)));
        if (SERVAL_UNLIKELY(coeff == 0u)) {
            if (dispatch_stream_is_zero_buf(dec->dispatch_isa, in_rhs, dec->coded_bytes)) {
                if (SERVAL_UNLIKELY(expirable_vars > 0u)) {
                    (void)project_expired_below(dec, cand_expire_floor);
                }
                if (is_backward && !from_deferred) {
                    ++dec->stats.backward_endpoints;
                }
                if (!dec->has_any_event || win_end > dec->high_end) {
                    dec->has_any_event = true;
                    dec->high_end = win_end;
                }
                ++dec->stats.dependent_repairs;
                return SERVAL_STATUS_DEPENDENT_REPAIR;
            }
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }

        uint32_t inv_piv = 0u;
        if (SERVAL_LIKELY((coeff >> 16u) == 0u)) {
            auto gf8_mul_l1 = [](uint8_t x, uint8_t y) noexcept -> uint8_t {
                if (x == 0u || y == 0u) return 0u;
                return serval::kGf8Tables.exp_table[
                    static_cast<uint32_t>(serval::kGf8Tables.log_table[x]) +
                    static_cast<uint32_t>(serval::kGf8Tables.log_table[y])];
            };
            const uint8_t a0 = static_cast<uint8_t>(coeff & 0xFFu);
            const uint8_t a1 = static_cast<uint8_t>(coeff >> 8u);
            const uint8_t as = static_cast<uint8_t>(a0 ^ a1);
            const uint8_t norm = static_cast<uint8_t>(gf8_mul_l1(a0, as) ^ gf8_mul_l1(0x20u, gf8_mul_l1(a1, a1)));
            const uint8_t inv_n = serval::kGf8Tables.exp_table[255u - static_cast<uint32_t>(serval::kGf8Tables.log_table[norm])];
            inv_piv = static_cast<uint32_t>(gf8_mul_l1(as, inv_n)) |
                      (static_cast<uint32_t>(gf8_mul_l1(a1, inv_n)) << 8u);
            assert(inv_piv == serval::gf32_inv_log_with_tables(coeff, tbl));
        } else {
            inv_piv = serval::gf32_inv_log_with_tables(coeff, tbl);
        }
        const size_t S = dec->coded_bytes;
        if (SERVAL_LIKELY(dec->active_pivots == 0u)) {
            const uint32_t rslot = ring_slot_fast(dec, s);
            RingTag& rtag = dec->ring_tags[rslot];
            const bool can_direct_ring =
                dec->exact_fixed_framing &&
                !((rtag.valid != 0u && rtag.seq > s) ||
                  rtag.pinned_delivery != 0u ||
                  rtag.pinned_pivot_plus1 != 0u);
            if (SERVAL_LIKELY(can_direct_ring)) {
                if (s >= dec->bit_hi) {
                    advance_known_bits_horizon(dec, s + 1u);
                }
                if (existing_v != kInvalidIdx) {
                    free_var_slot(dec, existing_v);
                }
                if (SERVAL_UNLIKELY(expirable_vars > 0u)) {
                    (void)project_expired_below(dec, cand_expire_floor);
                }
                if (rtag.valid != 0u && rtag.seq < s) {
                    evict_stale_known_from_ring_slot(dec, rslot);
                }
                fast_scale_gf32(dec->dispatch_isa, ring_slot_ptr(dec, rslot), in_rhs, inv_piv, S);
                rtag.seq = s;
                rtag.valid = 1u;
                rtag.pinned_delivery = 1u;
                dec->ring_anchor_seq = s;
                dec->ring_anchor_slot = rslot;
                if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
                    s >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
                    bit_set(dec->known_bits, static_cast<uint32_t>(s) & dec->bit_mask);
                    if (s == dec->known_contig_end) {
                        if (SERVAL_LIKELY(s + 1u == dec->bit_hi)) {
                            dec->known_contig_end = dec->bit_hi;
                        } else {
                            advance_known_contig_end(dec);
                        }
                    }
                }
                enqueue_delivery(dec, s, DeliverySlotKind::Ring, static_cast<uint16_t>(rslot));
            } else {
                uint8_t* const norm_rhs = scratch_slot_ptr(dec, 1u);
                fast_scale_gf32(dec->dispatch_isa, norm_rhs, in_rhs, inv_piv, S);
                if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, norm_rhs))) {
                    ++dec->stats.inconsistent_rejected;
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
                if (existing_v != kInvalidIdx) {
                    free_var_slot(dec, existing_v);
                }
                if (SERVAL_UNLIKELY(expirable_vars > 0u)) {
                    (void)project_expired_below(dec, cand_expire_floor);
                }
                ring_store_if_not_older(dec, s, norm_rhs);
                dec->transient_pinned = true;
                enqueue_delivery(dec, s, DeliverySlotKind::TransientScratch, 1u);
            }
            if (is_backward && !from_deferred) {
                ++dec->stats.backward_endpoints;
            }
            if (!dec->has_any_event || win_end > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = win_end;
            }
            return SERVAL_STATUS_OK;
        }
    }

    bool already_prevalidated = false;
    if (SERVAL_UNLIKELY(expirable_vars > 0u)) {
        const serval_status_t pst = prevalidate_repair_before_expiry(
            dec, is_cauchy, cauchy_k, win_start, miss_packed, total_unknowns,
            in_rhs, cand_expire_floor);
        if (pst != SERVAL_STATUS_OK) {
            if (pst == SERVAL_STATUS_DEPENDENT_REPAIR) {
                (void)project_expired_below(dec, cand_expire_floor);
                if (is_backward && !from_deferred) {
                    ++dec->stats.backward_endpoints;
                }
                if (!dec->has_any_event || win_end > dec->high_end) {
                    dec->has_any_event = true;
                    dec->high_end = win_end;
                }
                ++dec->stats.dependent_repairs;
            }
            return pst;
        }
        (void)project_expired_below(dec, cand_expire_floor);
        already_prevalidated = true;
    }

    uint32_t* in_row = dec->scalar_scratch;
    uint32_t* added_vars = dec->scalar_scratch + 3u * v_max;
    uint32_t added_count = 0u;
    uint64_t in_mask_stk[kMaxVWords];
    uint64_t* in_mask = acquire_v_scratch(dec, 0u, in_mask_stk);

    if (is_cauchy) {
        for (uint32_t k = 0u; k < total_unknowns; ++k) {
            const uint32_t mp = miss_packed[k];
            const uint64_t s = win_start + static_cast<uint64_t>(mp & 0xFFFFu);
            uint16_t v = already_prevalidated ? find_var(dec, s) : static_cast<uint16_t>(mp >> 16u);
            if (v == kInvalidIdx) {
                v = alloc_free_var(dec, s);
                if (v == kInvalidIdx) {
                    for (uint32_t i = 0u; i < added_count; ++i) {
                        free_var_slot(dec, static_cast<uint16_t>(added_vars[i]));
                    }
                    return SERVAL_STATUS_CAPACITY_EXCEEDED;
                }
                added_vars[added_count++] = v;
            }
            in_row[v] = cauchy_coeff_gf32(*dec->gf16_tbl, cauchy_k, s);
            bit_set(in_mask, v);
        }
    } else {
        V3WindowCoeffCursor cur_eval{};
        if (!have_fast_1unk_coeff) {
            cur_eval.init(dec->crt, *dec->row_plan, *dec->gf16_tbl, win_start);
        }
        for (uint32_t k = 0u; k < total_unknowns; ++k) {
            const uint32_t mp = miss_packed[k];
            const uint32_t off = mp & 0xFFFFu;
            const uint64_t s = win_start + static_cast<uint64_t>(off);
            uint16_t v = already_prevalidated ? find_var(dec, s) : static_cast<uint16_t>(mp >> 16u);
            if (v == kInvalidIdx) {
                v = alloc_free_var(dec, s);
                if (v == kInvalidIdx) {
                    for (uint32_t i = 0u; i < added_count; ++i) {
                        free_var_slot(dec, static_cast<uint16_t>(added_vars[i]));
                    }
                    return SERVAL_STATUS_CAPACITY_EXCEEDED;
                }
                added_vars[added_count++] = v;
            }
            const uint32_t coeff = have_fast_1unk_coeff ? fast_1unk_coeff : static_cast<uint32_t>(cur_eval.eval_offset(off));
            if (coeff != 0u) {
                in_row[v] = coeff;
                bit_set(in_mask, v);
            }
        }
    }

    const serval_status_t st =
        insert_reduced_equation_tx(dec, in_row, in_mask, in_rhs, /*already_reduced=*/false,
                                   already_prevalidated);
    if (st != SERVAL_STATUS_OK) {
        for (uint32_t i = 0u; i < added_count; ++i) {
            free_var_slot(dec, static_cast<uint16_t>(added_vars[i]));
        }
        if (st == SERVAL_STATUS_DEPENDENT_REPAIR) {
            if (is_backward && !from_deferred) {
                ++dec->stats.backward_endpoints;
            }
            if (!dec->has_any_event || win_end > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = win_end;
            }
        }
        return st;
    }

    for (uint32_t i = 0u; i < added_count; ++i) {
        const uint16_t av = static_cast<uint16_t>(added_vars[i]);
        if (dec->var_meta[av].state == static_cast<uint8_t>(VarState::Free) &&
            dec->var_meta[av].ref_count == 0u) {
            free_var_slot(dec, av);
        }
    }

    if (is_backward && !from_deferred) {
        ++dec->stats.backward_endpoints;
    }
    if (!dec->has_any_event || win_end > dec->high_end) {
        dec->has_any_event = true;
        dec->high_end = win_end;
    }
    if (dec->delivery_count == 0u) {
        (void)m2_decoder_project_expired(dec);
    }
    return SERVAL_STATUS_OK;
}

inline void inc_sat_u32(uint32_t& x) noexcept {
    if (x != std::numeric_limits<uint32_t>::max()) {
        ++x;
    }
}

[[nodiscard]] SERVAL_M2_SCALAR_COMPACT serval_status_t replay_deferred_repairs(
    M2Decoder* dec,
    uint64_t arrived_src_seq = std::numeric_limits<uint64_t>::max()) noexcept {
    if (dec->deferred_count == 0u || dec->delivery_count > 0u) {
        if (dec->deferred_count == 0u) {
            dec->deferred_replay_pending = false;
        }
        return SERVAL_STATUS_OK;
    }
    dec->deferred_replay_pending = false;
    bool any_solver_change = false;
    bool progress = true;
    while (progress && dec->deferred_count > 0u && dec->delivery_count == 0u) {
        progress = false;
        uint64_t dm = dec->def_active_mask;
        while (dm != 0u) {
            const uint32_t q = ctz64_baseline(dm);
            dm &= (dm - 1ULL);
            DeferredTag& dtag = dec->def_tags[q];
            if (dtag.valid != 1u) {
                continue;
            }
            const uint64_t r_ord = dtag.repair_ord;
            const uint64_t n_seq = dtag.newest_seq;
            const uint64_t w_end = n_seq + 1u;
            if (dec->has_any_event &&
                dec->high_end > static_cast<uint64_t>(dec->opts.reorder_capacity) &&
                w_end < dec->high_end - static_cast<uint64_t>(dec->opts.reorder_capacity)) {
                dtag.valid = 0u;
                dec->def_active_mask &= ~(1ULL << q);
                --dec->deferred_count;
                progress = true;
                continue;
            }
            if (!any_solver_change && arrived_src_seq != std::numeric_limits<uint64_t>::max()) {
                const uint64_t w_start =
                    (w_end > static_cast<uint64_t>(dec->r4.w)) ? (w_end - static_cast<uint64_t>(dec->r4.w)) : 0u;
                if ((arrived_src_seq < w_start || arrived_src_seq > n_seq) &&
                    dec->active_vars >= dtag.blocked_vars &&
                    dec->active_pivots >= dtag.blocked_pivots) {
                    continue;
                }
            }
            const serval_status_t st =
                process_repair_internal(dec, r_ord, n_seq, def_slot_ptr(dec, q), true);
            if (st == SERVAL_STATUS_CAPACITY_EXCEEDED) {
                dtag.blocked_pivots = dec->active_pivots;
                dtag.blocked_vars = dec->active_vars;
            } else if (st == SERVAL_STATUS_OK ||
                       st == SERVAL_STATUS_DEPENDENT_REPAIR ||
                       st == SERVAL_STATUS_INCONSISTENT_EQUATION ||
                       st == SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                dtag.valid = 0u;
                dec->def_active_mask &= ~(1ULL << q);
                --dec->deferred_count;
                any_solver_change = true;
                progress = true;
                if (st == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                    if (dec->deferred_count > 0u) {
                        dec->deferred_replay_pending = true;
                    }
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
                if (dec->delivery_count > 0u) {
                    return SERVAL_STATUS_OK;
                }
            }
        }
    }
    return SERVAL_STATUS_OK;
}

}  // namespace

// ============================================================================
// Public Internal M2-DEC Entry Points
// ============================================================================

serval_status_t m2_decoder_workspace_bytes(const InternalStreamOptions* opts,
                                           size_t* out_bytes) noexcept {
    if (opts == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    M2Layout layout{};
    if (!compute_m2_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = layout.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t m2_decoder_create(const InternalStreamOptions* opts,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  M2Decoder** out_dec) noexcept {
    if (opts == nullptr || out_dec == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_dec, sizeof(*out_dec), sp_out) ||
        spans_overlap(sp_opts, sp_out)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (workspace != nullptr) {
        if (!make_span(workspace, workspace_bytes, sp_ws) ||
            spans_overlap(sp_ws, sp_opts) ||
            spans_overlap(sp_ws, sp_out)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    *out_dec = nullptr;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) {
        return kst;
    }

    M2Layout layout{};
    if (!compute_m2_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (workspace == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (!is_aligned_64(workspace)) {
        return SERVAL_STATUS_BAD_ALIGNMENT;
    }
    if (workspace_bytes < layout.total_bytes) {
        return SERVAL_STATUS_WORKSPACE_TOO_SMALL;
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* dec = new (base) M2Decoder{};
    dec->magic = kM2DecMagic;
    dec->opts = *opts;
    dec->r4 = layout.r4;
    dec->crt = layout.crt;
    dec->kt = kt;
    dec->dispatch_isa = resolve_stream_isa(kt->isa);
    dec->gf16_tbl = &serval::gf16_log_exp_tables();
#if UINTPTR_MAX > UINT32_MAX
    dec->workspace_base = workspace;
    dec->workspace_bytes = workspace_bytes;
#endif
    dec->coded_bytes = layout.coded_bytes;
    dec->ring_alloc_slots = layout.ring_alloc_slots;
    dec->ring_cap = layout.ring_cap;
    dec->def_cap = layout.def_cap;
    dec->u_cap = layout.u_cap;
    dec->v_max = layout.v_max;
    dec->u_words = static_cast<uint16_t>(layout.u_words);
    dec->v_words = static_cast<uint16_t>(layout.v_words);
    dec->hash_cap = layout.hash_cap;
    dec->hash_mask = layout.hash_cap - 1u;
    dec->bit_cap = layout.bit_cap;
    dec->bit_mask = layout.bit_cap - 1u;
    dec->bit_words = static_cast<uint16_t>(layout.bit_words);
    dec->cache_slots = static_cast<uint16_t>(layout.cache_slots);
    dec->has_r4_profile = layout.has_r4_profile;
    if (layout.wide_masks) {
        const size_t wide_words =
            static_cast<size_t>(5u) * layout.u_words + static_cast<size_t>(7u) * layout.v_words;
        uint64_t* wm = start_trivial_array<uint64_t>(base + layout.wide_masks_off, wide_words);
        dec->active_piv_mask = wm;
        dec->free_piv_mask = wm + layout.u_words;
        dec->active_var_mask = wm + static_cast<size_t>(2u) * layout.u_words;
        dec->free_var_slot_mask =
            wm + static_cast<size_t>(2u) * layout.u_words + layout.v_words;
        dec->wide_scratch_base =
            wm + static_cast<size_t>(2u) * layout.u_words + static_cast<size_t>(2u) * layout.v_words;
    } else {
        dec->active_piv_mask = dec->inline_masks;
        dec->free_piv_mask = dec->inline_masks + kMaxUWords;
        dec->active_var_mask = dec->inline_masks + 2u * kMaxUWords;
        dec->free_var_slot_mask = dec->inline_masks + 2u * kMaxUWords + kMaxVWords;
        dec->wide_scratch_base = nullptr;
    }

    dec->ring_data = start_trivial_array<uint8_t>(
        base + layout.ring_off, static_cast<size_t>(layout.ring_alloc_slots) * layout.coded_bytes);
    dec->ring_tags = start_trivial_array<RingTag>(base + layout.ring_tags_off, layout.ring_alloc_slots);
    dec->def_data = start_trivial_array<uint8_t>(
        base + layout.def_off, static_cast<size_t>(layout.def_cap) * layout.coded_bytes);
    dec->def_tags = start_trivial_array<DeferredTag>(base + layout.def_tags_off, layout.def_cap);
    dec->row_plan = ::new (static_cast<void*>(base + layout.row_plan_off)) V3RowPlan{};
    dec->rref = start_trivial_array<uint32_t>(
        base + layout.rref_off,
        static_cast<size_t>(layout.u_cap) * static_cast<size_t>(layout.v_max));
    dec->row_free_mask = start_trivial_array<uint64_t>(
        base + layout.row_free_mask_off,
        static_cast<size_t>(layout.u_cap) * static_cast<size_t>(layout.v_words));
    dec->col_piv_mask = start_trivial_array<uint64_t>(
        base + layout.col_piv_mask_off,
        static_cast<size_t>(layout.v_max) * static_cast<size_t>(layout.u_words));
    dec->var_hash = start_trivial_array<uint16_t>(base + layout.var_hash_off, layout.hash_cap);
    dec->piv_meta = start_trivial_array<PivotMeta>(base + layout.piv_meta_off, layout.u_cap);
    dec->var_meta = start_trivial_array<VarMeta>(base + layout.var_meta_off, layout.v_max);
    dec->cache_data = start_trivial_array<uint8_t>(
        base + layout.cache_off, static_cast<size_t>(layout.cache_slots) * layout.coded_bytes);
    dec->known_bits = start_trivial_array<uint64_t>(base + layout.known_bits_off, layout.bit_words);
    dec->cache_bits = start_trivial_array<uint64_t>(base + layout.cache_bits_off, layout.bit_words);
    dec->scratch_pkt = start_trivial_array<uint8_t>(
        base + layout.scratch_pkt_off, size_t{8u} * layout.coded_bytes);
    dec->scalar_scratch = start_trivial_array<uint32_t>(
        base + layout.scalar_scratch_off,
        static_cast<size_t>(layout.v_max) * 4u + panel_factor_count(layout.u_cap));
    if (layout.u_cap > 64u) {
        dec->panel_dirty_mask = start_trivial_array<uint64_t>(
            base + layout.panel_dirty_off,
            static_cast<size_t>(layout.u_words) + static_cast<size_t>(layout.u_cap));
        dec->batch_synd_ptrs = start_trivial_array<const uint8_t*>(
            base + layout.batch_ptrs_off, layout.u_cap);
    } else {
        dec->panel_dirty_mask = nullptr;
        dec->batch_synd_ptrs = nullptr;
    }
    dec->delivery_q = start_trivial_array<DeliveryEntry>(
        base + layout.delivery_off, static_cast<size_t>(layout.u_cap) + 1u);

    if (dec->has_r4_profile) {
        if (dec->crt.tier == 1u) m2_tier1_inc_live();
        else if (dec->crt.tier == 0u) m2_tier0_inc_live();
    }
    reset_m2_state(dec, opts->session_epoch);
    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

serval_status_t m2_decoder_reset(M2Decoder* dec, uint64_t session_epoch) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    reset_m2_state(dec, session_epoch, /*initial_init=*/false);
    return SERVAL_STATUS_OK;
}

void m2_decoder_destroy(M2Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return;
    }
    if (dec->has_r4_profile) {
        if (dec->crt.tier == 1u) m2_tier1_dec_live();
        else if (dec->crt.tier == 0u) m2_tier0_dec_live();
    }
    dec->magic = 0u;
#if UINTPTR_MAX > UINT32_MAX
    dec->workspace_base = nullptr;
    dec->workspace_bytes = 0u;
#endif
}

[[nodiscard]] SERVAL_FORCE_INLINE bool m2_fast_empty_state(const M2Decoder* dec) noexcept {
    return (dec->delivery_count == 0u) &&
           !dec->pending_replay_inconsistent &&
           !(dec->deferred_replay_pending && dec->deferred_count > 0u);
}

bool m2_decoder_has_cold_pf(const M2Decoder* dec) noexcept { return (dec != nullptr) && dec->ring_pf_cold; }
void m2_decoder_prefetch_next_slot(M2Decoder* dec) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (SERVAL_LIKELY(dec == nullptr || !dec->ring_pf_cold)) return;
    const uint32_t slot = dec->ring_anchor_slot;
    const uint32_t nxt = (slot + 1u < dec->ring_cap) ? (slot + 1u) : 0u;
    const size_t S = dec->coded_bytes;
    const uint8_t* const np = dec->ring_data + static_cast<size_t>(nxt) * S;
    __builtin_prefetch(&dec->ring_tags[nxt], 1, 2);
    for (size_t off = 0u; off < S; off += 64u) {
        __builtin_prefetch(np + off, 1, 2);
    }
#else
    (void)dec;
#endif
}

bool m2_decoder_is_fast_empty(const M2Decoder* dec) noexcept {
    return (dec != nullptr) && m2_fast_empty_state(dec);
}

uint64_t m2_decoder_high_end(const M2Decoder* dec) noexcept {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kM2DecMagic || !dec->has_any_event)) {
        return 0u;
    }
    return dec->high_end;
}

namespace {

[[nodiscard]] SERVAL_M2_SCALAR_COMPACT bool prevalidate_late_source_varlen(
    M2Decoder* dec,
    const uint64_t* cm,
    uint32_t uw_late,
    uint16_t v,
    const uint8_t* data,
    uint8_t** dst_ptrs,
    uint32_t* coeffs,
    bool& out_pre_applied_det) noexcept {
    uint32_t det_cnt = 0u;
    uint32_t chunks_applied = 0u;
    uint32_t cur_chunk_first_p = 0u;
    auto apply_and_check = [&]() noexcept -> bool {
        batch_matmul_gf32_1src(dec->dispatch_isa, dst_ptrs, det_cnt, data, coeffs, dec->coded_bytes, true);
        for (uint32_t di = 0u; di < det_cnt; ++di) {
            if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, dst_ptrs[di]))) {
                batch_matmul_gf32_1src(dec->dispatch_isa, dst_ptrs, det_cnt, data, coeffs, dec->coded_bytes, true);
                if (chunks_applied > 0u) {
                    undo_preapplied_det_pivots(dec, cm, uw_late, v, data, cur_chunk_first_p);
                }
                return false;
            }
        }
        ++chunks_applied;
        det_cnt = 0u;
        return true;
    };
    for (uint32_t ui = 0u; ui < uw_late; ++ui) {
        uint64_t pm = cm[ui];
        const uint32_t p_base = ui << 6u;
        while (pm != 0u) {
            const uint32_t p = p_base + ctz64_baseline(pm);
            pm &= (pm - 1ULL);
            if (dec->piv_meta[p].free_nnz != 1u) {
                continue;
            }
            if (det_cnt == 0u) {
                cur_chunk_first_p = p;
            }
            dst_ptrs[det_cnt] = rhs_slot_ptr(dec, p);
            coeffs[det_cnt] = rref_row_ptr(dec, p)[v];
            if (++det_cnt == 64u) {
                if (SERVAL_UNLIKELY(!apply_and_check())) {
                    return false;
                }
            }
        }
    }
    if (det_cnt > 0u) {
        if (SERVAL_UNLIKELY(!apply_and_check())) {
            return false;
        }
    }
    out_pre_applied_det = (chunks_applied > 0u);
    return true;
}

[[nodiscard]] SERVAL_M2_SCALAR_COMPACT serval_status_t handle_late_source_var(
    M2Decoder* dec,
    uint64_t seq,
    const uint8_t* data,
    uint16_t v) noexcept {
    if (SERVAL_UNLIKELY(dec->lazy_rhs_count > 0u)) {
        flush_lazy_rhs_batch(dec);
    }
    if (SERVAL_UNLIKELY(dec->panel_count > 0u)) {
        flush_m2_panel(dec);
    }
    const auto st_v = static_cast<VarState>(dec->var_meta[v].state);
    if (st_v == VarState::Free) {
        const uint32_t uw_late = dec->u_hi_words;
        uint64_t* cm = col_mask_ptr(dec, v);
        uint8_t* dst_ptrs[64];
        uint32_t coeffs[64];
        bool late_pre_applied_det = false;
        if (SERVAL_UNLIKELY(!dec->exact_fixed_framing)) {
            if (SERVAL_UNLIKELY(!prevalidate_late_source_varlen(
                    dec, cm, uw_late, v, data, dst_ptrs, coeffs, late_pre_applied_det))) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        }

                inc_sat_u32(dec->stats.late_free_sources);
        uint32_t cnt = 0u;
        uint64_t det_mask_stk[kMaxUWords];
        uint64_t* det_mask = acquire_u_scratch(dec, 1u, det_mask_stk, uw_late);
        bool any_det = false;
        for (uint32_t ui = 0u; ui < uw_late; ++ui) {
            uint64_t pm = cm[ui];
            cm[ui] = 0u;
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                uint32_t* prow = rref_row_ptr(dec, p);
                const uint32_t c = prow[v];
                prow[v] = 0u;
                bit_clear(row_mask_ptr(dec, p), v);
                --dec->piv_meta[p].free_nnz;
                if (!(late_pre_applied_det && dec->piv_meta[p].free_nnz == 0u)) {
                    dst_ptrs[cnt] = rhs_slot_ptr(dec, p);
                    coeffs[cnt] = c;
                    ++cnt;
                    if (cnt == 64u) {
                        batch_matmul_gf32_1src(dec->dispatch_isa, dst_ptrs, cnt, data, coeffs, dec->coded_bytes,
                                               /*accumulate=*/true);
                        cnt = 0u;
                    }
                }
                if (dec->piv_meta[p].free_nnz == 0u) {
                    bit_set(det_mask, p);
                    any_det = true;
                }
            }
        }
        if (cnt > 0u) {
            batch_matmul_gf32_1src(dec->dispatch_isa, dst_ptrs, cnt, data, coeffs, dec->coded_bytes,
                                   /*accumulate=*/true);
        }

        ring_store_if_not_older(dec, seq, data);
        free_var_slot(dec, v);
        if (any_det) {
            harvest_determined_mask(dec, det_mask, uw_late);
        }
        if (dec->delivery_count > 1u) {
            sort_deliveries_by_seq(dec);
        }
        if (!dec->has_any_event || seq + 1u > dec->high_end) {
            dec->has_any_event = true;
            dec->high_end = seq + 1u;
        }
        if (dec->delivery_count == 0u) {
            (void)m2_decoder_project_expired(dec);
        }
        const serval_status_t rst = replay_deferred_repairs(dec);
        return (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) ? rst : SERVAL_STATUS_OK;
    }

    const uint16_t pv_row = dec->var_meta[v].piv_row;
    const uint32_t* prow = rref_row_ptr(dec, pv_row);
    const uint64_t* rmask = row_mask_ptr(dec, pv_row);

    uint8_t* in_rhs = scratch_slot_ptr(dec, 0u);
    dispatch_stream_xor3_buf(dec->dispatch_isa, in_rhs, rhs_slot_ptr(dec, pv_row), data, dec->coded_bytes);

    const uint32_t pv_free_nnz = dec->piv_meta[pv_row].free_nnz;
    if (pv_free_nnz == 0u) {
        if (!dispatch_stream_is_zero_buf(dec->dispatch_isa, in_rhs, dec->coded_bytes)) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
                inc_sat_u32(dec->stats.late_piv_sources);
        unlink_pivot_row(dec, pv_row, /*pin_for_delivery=*/false, /*gc_unreferenced_free=*/true);
        ring_store_if_not_older(dec, seq, data);
        free_var_slot(dec, v);
        if (!dec->has_any_event || seq + 1u > dec->high_end) {
            dec->has_any_event = true;
            dec->high_end = seq + 1u;
        }
        if (dec->delivery_count == 0u) {
            (void)m2_decoder_project_expired(dec);
        }
        const serval_status_t rst = replay_deferred_repairs(dec);
        return (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) ? rst : SERVAL_STATUS_OK;
    }

    uint32_t* in_row = dec->scalar_scratch;
    const uint32_t vw_late = dec->v_hi_words;
    uint64_t in_mask_stk[kMaxVWords];
    uint64_t* in_mask = acquire_v_scratch(dec, 0u, in_mask_stk, vw_late);
    uint16_t v_piv_chk = kInvalidIdx;
    for (uint32_t wi = 0u; wi < vw_late; ++wi) {
        uint64_t w = rmask[wi];
        in_mask[wi] = w;
        const uint32_t base = wi << 6u;
        while (w != 0u) {
            const uint32_t col = base + ctz64_baseline(w);
            w &= (w - 1ULL);
            in_row[col] = prow[col];
            if (v_piv_chk == kInvalidIdx) {
                v_piv_chk = static_cast<uint16_t>(col);
            }
        }
    }

    if (SERVAL_UNLIKELY(!dec->exact_fixed_framing)) {
        if (!validate_reduced_candidates_framing(
                dec, in_row, in_mask, pv_free_nnz, v_piv_chk, in_rhs,
                /*ignore_piv_row=*/pv_row, /*live_floor=*/0u, nullptr)) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
    }

        inc_sat_u32(dec->stats.late_piv_sources);
    unlink_pivot_row(dec, pv_row, /*pin_for_delivery=*/false, /*gc_unreferenced_free=*/false);
    ring_store_if_not_older(dec, seq, data);
    free_var_slot(dec, v);

    const serval_status_t st =
        insert_reduced_equation_tx(dec, in_row, in_mask, in_rhs, /*already_reduced=*/true,
                                   /*already_validated=*/true);
    if (st != SERVAL_STATUS_OK && st != SERVAL_STATUS_DEPENDENT_REPAIR) {
        return st;
    }
    if (!dec->has_any_event || seq + 1u > dec->high_end) {
        dec->has_any_event = true;
        dec->high_end = seq + 1u;
    }
    if (dec->delivery_count == 0u) {
        (void)m2_decoder_project_expired(dec);
    }
    const serval_status_t rst = replay_deferred_repairs(dec);
    return (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) ? rst : SERVAL_STATUS_OK;
}

serval_status_t m2_pop_packet_slow(
    M2Decoder* dec,
    uint8_t* out_data,
    size_t out_cap,
    serval_packet_t* out_pkt) noexcept {
    uint64_t seq = 0u;
    size_t bytes = 0u;
    serval_priority_t pri = SERVAL_HIGH;
    const serval_status_t st =
        m2_decoder_pop_recovered(dec, &seq, &pri, out_data, out_cap, &bytes);
    if (st == SERVAL_OK || st == SERVAL_SIZE) {
        out_pkt->seq = seq;
        out_pkt->bytes = static_cast<uint32_t>(bytes);
        out_pkt->priority = pri;
    } else {
        out_pkt->seq = 0u;
        out_pkt->bytes = 0u;
        out_pkt->priority = SERVAL_HIGH;
    }
    return st;
}

}  // namespace

SERVAL_M2_HOT_ALIGN64 serval_status_t m2_decoder_add_source_fast(M2Decoder* dec,
                                           uint64_t seq,
                                           const uint8_t* data,
                                           bool& out_fast_empty) noexcept {
    if (SERVAL_UNLIKELY(seq == std::numeric_limits<uint64_t>::max())) {
        out_fast_empty = m2_fast_empty_state(dec);
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    if (SERVAL_UNLIKELY((dec->delivery_count |
                         static_cast<uint16_t>(dec->lazy_rhs_count) |
                         static_cast<uint16_t>(dec->pending_replay_inconsistent) |
                         static_cast<uint16_t>(dec->deferred_replay_pending)) != 0u)) {
        if (dec->delivery_count > 0u) {
            out_fast_empty = false;
            return SERVAL_STATUS_NEED_DRAIN;
        }
        if (dec->pending_replay_inconsistent) {
            dec->pending_replay_inconsistent = false;
            if (dec->deferred_replay_pending && dec->deferred_count > 0u) {
                if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                    dec->pending_replay_inconsistent = true;
                }
            }
            out_fast_empty = m2_fast_empty_state(dec);
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        if (dec->deferred_replay_pending && dec->deferred_count > 0u) {
            const serval_status_t rst = replay_deferred_repairs(dec);
            if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                out_fast_empty = m2_fast_empty_state(dec);
                return rst;
            }
            if (dec->delivery_count > 0u) {
                out_fast_empty = false;
                return SERVAL_STATUS_NEED_DRAIN;
            }
        }
        if (dec->lazy_rhs_count > 0u) {
            const V3RowPlan& lp = *dec->row_plan;
            if (seq < lp.lazy_max_win_end ||
                seq >= lp.lazy_min_win_start + static_cast<uint64_t>(dec->ring_cap - 16u)) {
                flush_lazy_rhs_batch(dec);
            }
        }
    }
    uint32_t rslot = 0u;
    if (ring_has_seq(dec, seq, rslot)) {
        if (std::memcmp(ring_slot_ptr(dec, rslot), data, dec->coded_bytes) == 0) {
                        out_fast_empty = m2_fast_empty_state(dec);
            return SERVAL_STATUS_DUPLICATE_PACKET;
        }
        ++dec->stats.inconsistent_rejected;
        out_fast_empty = m2_fast_empty_state(dec);
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    const uint64_t cur_high = dec->high_end;
    if (SERVAL_UNLIKELY(dec->active_vars != 0u && seq < cur_high)) {
        const uint16_t v = find_var_nonempty(dec, seq);
        if (v != kInvalidIdx) {
            const serval_status_t lst = handle_late_source_var(dec, seq, data, v);
            out_fast_empty = m2_fast_empty_state(dec);
            return lst;
        }
    }

    const uint64_t expire_lo = (cur_high > static_cast<uint64_t>(dec->ring_cap))
        ? (cur_high - static_cast<uint64_t>(dec->ring_cap))
        : 0u;
    if (SERVAL_UNLIKELY(seq < expire_lo)) {
        out_fast_empty = m2_fast_empty_state(dec);
        return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
    }

        ring_store_at_slot(dec, seq, rslot, data);
    {
        const uint64_t s_end = seq + 1u;
        const uint64_t cur_end = dec->high_end;
        dec->has_any_event = true;
        dec->high_end = (s_end > cur_end) ? s_end : cur_end;
    }
    if (SERVAL_UNLIKELY(dec->active_vars > 0u &&
                        dec->high_end > static_cast<uint64_t>(dec->ring_cap) &&
                        (!dec->min_active_seq_valid ||
                         dec->min_active_var_seq < dec->high_end - static_cast<uint64_t>(dec->ring_cap)))) {
        (void)m2_decoder_project_expired(dec);
    }
    if (SERVAL_UNLIKELY(dec->deferred_count > 0u)) {
        const serval_status_t rst = replay_deferred_repairs(dec, seq);
        out_fast_empty = m2_fast_empty_state(dec);
        if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
            return rst;
        }
        return SERVAL_STATUS_OK;
    }
    const bool fe_now = (dec->delivery_count == 0u);
    if (SERVAL_UNLIKELY(out_fast_empty != fe_now)) {
        out_fast_empty = fe_now;
    }
    return SERVAL_STATUS_OK;
}

serval_status_t m2_decoder_add_source(M2Decoder* dec,
                                      uint64_t seq,
                                      const uint8_t* data,
                                      size_t data_bytes) noexcept {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kM2DecMagic ||
                        data == nullptr || seq == std::numeric_limits<uint64_t>::max())) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (SERVAL_UNLIKELY(data_bytes != dec->coded_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    bool ignored_empty = false;
    return m2_decoder_add_source_fast(dec, seq, data, ignored_empty);
}

serval_status_t m2_decoder_add_repair(M2Decoder* dec,
                                      uint64_t repair_ord,
                                      uint64_t newest_seq,
                                      const uint8_t* wire_data,
                                      size_t wire_bytes) noexcept {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kM2DecMagic)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (SERVAL_UNLIKELY(wire_data == nullptr ||
                        newest_seq == std::numeric_limits<uint64_t>::max())) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    const bool is_cauchy = (repair_ord >> 63u) != 0u;
    if (SERVAL_UNLIKELY(is_cauchy)) {
        if ((repair_ord & 0x7FFFFFFF80000000ULL) != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    } else if (SERVAL_UNLIKELY(!dec->has_r4_profile)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (SERVAL_UNLIKELY(wire_bytes != dec->coded_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    bool ignored_empty = false;
    return m2_decoder_add_repair_fast_fixed(dec, repair_ord, newest_seq, wire_data, ignored_empty);
}

SERVAL_M2_HOT_ALIGN64 serval_status_t m2_decoder_add_repair_fast_fixed(M2Decoder* dec,
                                                 uint64_t repair_ord,
                                                 uint64_t newest_seq,
                                                 const uint8_t* wire_data,
                                                 bool& out_fast_empty) noexcept {
    if (SERVAL_UNLIKELY(dec->delivery_count > 0u)) {
        out_fast_empty = false;
        return SERVAL_STATUS_NEED_DRAIN;
    }
    if (SERVAL_UNLIKELY(dec->pending_replay_inconsistent)) {
        dec->pending_replay_inconsistent = false;
        if (dec->deferred_replay_pending && dec->deferred_count > 0u) {
            if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                dec->pending_replay_inconsistent = true;
            }
        }
        out_fast_empty = m2_fast_empty_state(dec);
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    if (SERVAL_UNLIKELY(dec->deferred_replay_pending && dec->deferred_count > 0u)) {
        const serval_status_t rst = replay_deferred_repairs(dec);
        if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
            out_fast_empty = m2_fast_empty_state(dec);
            return rst;
        }
        if (dec->delivery_count > 0u) {
            out_fast_empty = false;
            return SERVAL_STATUS_NEED_DRAIN;
        }
    }

    const serval_status_t st =
        process_repair_internal(dec, repair_ord, newest_seq, wire_data, false);
    if (SERVAL_UNLIKELY(st == SERVAL_STATUS_OK && dec->delivery_count == 0u && dec->deferred_count > 0u)) {
        const serval_status_t rst = replay_deferred_repairs(dec);
        if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
            out_fast_empty = m2_fast_empty_state(dec);
            return rst;
        }
    }
    out_fast_empty = m2_fast_empty_state(dec);
    return st;
}


SERVAL_M2_HOT_ALIGN64 serval_status_t m2_decoder_add_source_framed(M2Decoder* dec,
                                             uint64_t seq,
                                             const uint8_t* raw_data,
                                             size_t raw_bytes,
                                             bool write_len_header,
                                             bool& out_fast_empty,
                                             bool prevalidated) noexcept {
    const size_t hdr_b = write_len_header ? 4u : 0u;
    const size_t S = dec->coded_bytes;
    if (!prevalidated) {
        if (SERVAL_UNLIKELY(seq == std::numeric_limits<uint64_t>::max())) {
            out_fast_empty = m2_fast_empty_state(dec);
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (SERVAL_UNLIKELY(hdr_b > S || raw_bytes > (S - hdr_b) ||
                            raw_bytes > static_cast<size_t>(dec->opts.max_source_bytes) ||
                            (!write_len_header && dec->opts.fixed_size != 0u &&
                             raw_bytes != static_cast<size_t>(dec->opts.max_source_bytes)))) {
            out_fast_empty = m2_fast_empty_state(dec);
            return SERVAL_STATUS_INVALID_SIZE;
        }
    }

    if (SERVAL_LIKELY((dec->delivery_count |
                       static_cast<uint16_t>(dec->lazy_rhs_count) |
                       static_cast<uint16_t>(dec->pending_replay_inconsistent) |
                       static_cast<uint16_t>(dec->deferred_replay_pending)) == 0u)) {
        uint32_t rslot = 0u;
        const uint64_t cur_high = dec->high_end;
        if (SERVAL_LIKELY(!ring_has_seq(dec, seq, rslot) &&
                          (dec->active_vars == 0u || seq >= cur_high || find_var_nonempty(dec, seq) == kInvalidIdx))) {
            const uint64_t expire_lo = (cur_high > static_cast<uint64_t>(dec->ring_cap))
                ? (cur_high - static_cast<uint64_t>(dec->ring_cap))
                : 0u;
            if (SERVAL_UNLIKELY(seq < expire_lo)) {
                out_fast_empty = true;
                return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
            }
            const RingTag& dtag = dec->ring_tags[rslot];
            if (SERVAL_LIKELY(dtag.pinned_delivery == 0u && !(dtag.valid != 0u && dtag.seq > seq))) {
                                ring_store_framed_at_slot(dec, seq, rslot, raw_data, raw_bytes, write_len_header);
                {
                    const uint64_t s_end = seq + 1u;
                    const uint64_t cur_end = dec->high_end;
                    dec->has_any_event = true;
                    dec->high_end = (s_end > cur_end) ? s_end : cur_end;
                }
                if (SERVAL_UNLIKELY(dec->active_vars > 0u &&
                                    dec->high_end > static_cast<uint64_t>(dec->ring_cap) &&
                                    (!dec->min_active_seq_valid ||
                                     dec->min_active_var_seq < dec->high_end - static_cast<uint64_t>(dec->ring_cap)))) {
                    (void)m2_decoder_project_expired(dec);
                }
                if (SERVAL_UNLIKELY(dec->deferred_count > 0u)) {
                    const serval_status_t rst = replay_deferred_repairs(dec, seq);
                    out_fast_empty = m2_fast_empty_state(dec);
                    if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) return rst;
                    return SERVAL_STATUS_OK;
                }
                if (SERVAL_UNLIKELY(!out_fast_empty)) {
                    out_fast_empty = true;
                }
                return SERVAL_STATUS_OK;
            }
        }
    }

    uint8_t* const tmp = scratch_slot_ptr(dec, 6u);
    if (write_len_header) {
        store_le32(tmp, static_cast<uint32_t>(raw_bytes));
    }
    if (raw_bytes > 0u) {
        std::memcpy(tmp + hdr_b, raw_data, raw_bytes);
    }
    const size_t used = hdr_b + raw_bytes;
    if (used < S) {
        std::memset(tmp + used, 0, S - used);
    }
    return m2_decoder_add_source_fast(dec, seq, tmp, out_fast_empty);
}

serval_status_t m2_decoder_peek_packet(M2Decoder* dec,
                                       serval_packet_t* out_pkt,
                                       bool& out_fast_empty) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic || out_pkt == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->delivery_count == 0u) {
        if (!dec->pending_replay_inconsistent &&
            SERVAL_UNLIKELY(dec->deferred_replay_pending && dec->deferred_count > 0u)) {
            if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                dec->pending_replay_inconsistent = true;
            }
        }
        if (dec->delivery_count == 0u) {
            out_pkt->seq = 0u;
            out_pkt->bytes = 0u;
            out_pkt->priority = SERVAL_HIGH;
            out_fast_empty = m2_fast_empty_state(dec);
            return SERVAL_EMPTY;
        }
        out_fast_empty = false;
    }
    const DeliveryEntry& e = dec->delivery_q[dec->delivery_head];
    const auto kind = static_cast<DeliverySlotKind>(e.slot_kind);
    const uint8_t* src_ptr = (kind == DeliverySlotKind::Ring)
                                 ? (dec->ring_data + static_cast<size_t>(e.slot_idx) * dec->coded_bytes)
                                 : ((kind == DeliverySlotKind::PivotRhs)
                                        ? (dec->ring_data + static_cast<size_t>(dec->piv_meta[e.slot_idx].rhs_ring_slot) * dec->coded_bytes)
                                        : (dec->scratch_pkt + static_cast<size_t>(e.slot_idx) * dec->coded_bytes));
    uint32_t payload_len = static_cast<uint32_t>(e.pkt_len);
    if ((dec->opts.flags & SERVAL_V2_FLAG_FRAMED_VARLEN) != 0u) {
        const uint32_t raw_len = load_le32(src_ptr);
        if (raw_len > dec->opts.max_source_bytes ||
            static_cast<size_t>(4u) + static_cast<size_t>(raw_len) > dec->coded_bytes ||
            !is_all_zero_bytes(src_ptr + 4u + raw_len, dec->coded_bytes - 4u - raw_len)) {
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        payload_len = raw_len;
    } else if ((dec->opts.flags & SERVAL_V2_FLAG_FIXED_PADDED) != 0u) {
        payload_len = dec->opts.max_source_bytes;
    }
    out_pkt->seq = e.seq;
    out_pkt->bytes = payload_len;
    out_pkt->priority = SERVAL_HIGH;
    return SERVAL_OK;
}

serval_status_t m2_decoder_pop_packet(M2Decoder* dec,
                                      uint8_t* out_data,
                                      size_t out_cap,
                                      serval_packet_t* out_pkt,
                                      bool& out_fast_empty) noexcept {
    if (SERVAL_UNLIKELY(dec->delivery_count == 0u)) {
        if (SERVAL_LIKELY(!dec->pending_replay_inconsistent &&
                          !(dec->deferred_replay_pending && dec->deferred_count > 0u))) {
            out_pkt->seq = 0u;
            out_pkt->bytes = 0u;
            out_pkt->priority = SERVAL_HIGH;
            out_fast_empty = true;
            return SERVAL_EMPTY;
        }
    } else if (SERVAL_LIKELY(dec->exact_fixed_framing)) {
        const DeliveryEntry& e = dec->delivery_q[dec->delivery_head];
        const size_t payload_len = static_cast<size_t>(e.pkt_len);
        out_pkt->seq = e.seq;
        out_pkt->bytes = static_cast<uint32_t>(payload_len);
        out_pkt->priority = SERVAL_HIGH;
        if (SERVAL_UNLIKELY((payload_len > 0u && out_data == nullptr) || out_cap < payload_len)) {
            out_fast_empty = false;
            return SERVAL_STATUS_INVALID_SIZE;
        }
        const auto kind = static_cast<DeliverySlotKind>(e.slot_kind);
        const uint8_t* src_ptr = (kind == DeliverySlotKind::Ring)
                                     ? ring_slot_ptr(dec, e.slot_idx)
                                     : ((kind == DeliverySlotKind::PivotRhs)
                                            ? rhs_slot_ptr(dec, e.slot_idx)
                                            : scratch_slot_ptr(dec, e.slot_idx));
        std::memcpy(out_data, src_ptr, payload_len);
        if (kind == DeliverySlotKind::Ring) {
            dec->ring_tags[e.slot_idx].pinned_delivery = 0u;
        } else if (kind == DeliverySlotKind::PivotRhs) {
            release_pivot_rhs_ring_slot(dec, e.slot_idx);
            dec->piv_meta[e.slot_idx].pinned_delivery = 0u;
            bit_set(dec->free_piv_mask, e.slot_idx);
        } else {
            dec->transient_pinned = false;
        }
        ++dec->delivery_head;
        if (--dec->delivery_count == 0u) {
            dec->delivery_head = 0u;
            dec->transient_pinned = false;
            if (SERVAL_UNLIKELY(dec->active_vars > 0u)) {
                (void)m2_decoder_project_expired(dec);
            }
            if (SERVAL_UNLIKELY(dec->deferred_count > 0u)) {
                if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                    dec->pending_replay_inconsistent = true;
                }
            }
            out_fast_empty = m2_fast_empty_state(dec);
        } else {
            out_fast_empty = false;
        }
        return SERVAL_OK;
    }

    const serval_status_t st = m2_pop_packet_slow(dec, out_data, out_cap, out_pkt);
    out_fast_empty = m2_fast_empty_state(dec);
    return st;
}

serval_status_t m2_decoder_take_pending_error(M2Decoder* dec,
                                              bool& out_fast_empty) noexcept {
    if (dec != nullptr && dec->magic == kM2DecMagic &&
        SERVAL_UNLIKELY(dec->pending_replay_inconsistent)) {
        dec->pending_replay_inconsistent = false;
        if (dec->deferred_replay_pending && dec->deferred_count > 0u) {
            if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                dec->pending_replay_inconsistent = true;
            }
        }
        out_fast_empty = m2_fast_empty_state(dec);
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_M2_HOT_ALIGN64 serval_status_t m2_decoder_pop_recovered(M2Decoder* dec,
                                         uint64_t* out_seq,
                                         serval_uep_tier_t* out_tier,
                                         uint8_t* out_data,
                                         size_t out_cap,
                                         size_t* out_bytes) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic ||
        out_seq == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap > 0u && out_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->delivery_count == 0u) {
        if (!dec->pending_replay_inconsistent &&
            SERVAL_UNLIKELY(dec->deferred_replay_pending && dec->deferred_count > 0u)) {
            if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                dec->pending_replay_inconsistent = true;
            }
        }
        if (dec->delivery_count == 0u) {
            *out_seq = 0u;
            *out_bytes = 0u;
            if (out_tier != nullptr) {
                *out_tier = SERVAL_HIGH;
            }
            return SERVAL_EMPTY;
        }
    }

    const DeliveryEntry& e = dec->delivery_q[dec->delivery_head];
    const auto kind = static_cast<DeliverySlotKind>(e.slot_kind);
    const uint8_t* src_ptr = nullptr;
    if (kind == DeliverySlotKind::Ring) {
        src_ptr = ring_slot_ptr(dec, e.slot_idx);
    } else if (kind == DeliverySlotKind::PivotRhs) {
        src_ptr = rhs_slot_ptr(dec, e.slot_idx);
    } else {
        src_ptr = scratch_slot_ptr(dec, e.slot_idx);
    }

    auto consume_entry = [&]() noexcept {
        if (kind == DeliverySlotKind::Ring) {
            dec->ring_tags[e.slot_idx].pinned_delivery = 0u;
        } else if (kind == DeliverySlotKind::PivotRhs) {
            release_pivot_rhs_ring_slot(dec, e.slot_idx);
            dec->piv_meta[e.slot_idx].pinned_delivery = 0u;
            bit_set(dec->free_piv_mask, e.slot_idx);
        } else {
            dec->transient_pinned = false;
        }
        ++dec->delivery_head;
        --dec->delivery_count;
        if (dec->delivery_count == 0u) {
            dec->delivery_head = 0u;
            dec->transient_pinned = false;
            if (dec->active_vars > 0u) {
                (void)m2_decoder_project_expired(dec);
            }
            if (dec->deferred_count > 0u) {
                if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                    dec->pending_replay_inconsistent = true;
                }
            }
        }
    };

    const uint8_t* payload_ptr = src_ptr;
    size_t payload_len = static_cast<size_t>(e.pkt_len);
    if ((dec->opts.flags & SERVAL_V2_FLAG_FRAMED_VARLEN) != 0u) {
        const uint32_t raw_len = load_le32(src_ptr);
        if (raw_len > dec->opts.max_source_bytes ||
            static_cast<size_t>(4u) + static_cast<size_t>(raw_len) > dec->coded_bytes ||
            !is_all_zero_bytes(src_ptr + 4u + raw_len, dec->coded_bytes - 4u - raw_len)) {
            consume_entry();
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        payload_ptr = src_ptr + 4u;
        payload_len = static_cast<size_t>(raw_len);
    } else if ((dec->opts.flags & SERVAL_V2_FLAG_FIXED_PADDED) != 0u) {
        const size_t fixed_len = static_cast<size_t>(dec->opts.max_source_bytes);
        if (fixed_len > dec->coded_bytes ||
            !is_all_zero_bytes(src_ptr + fixed_len, dec->coded_bytes - fixed_len)) {
            consume_entry();
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        payload_len = fixed_len;
    }

    *out_seq = e.seq;
    *out_bytes = payload_len;
    if ((payload_len > 0u && out_data == nullptr) || out_cap < payload_len) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    if (payload_len > 0u) {
        std::memcpy(out_data, payload_ptr, payload_len);
    }
    if (out_tier != nullptr) {
        *out_tier = SERVAL_UEP_TIER_HIGH;
    }
    consume_entry();
    return SERVAL_STATUS_OK;
}

serval_status_t m2_decoder_flush_horizon(M2Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->delivery_count > 0u) {
        return SERVAL_STATUS_NEED_DRAIN;
    }
    if (SERVAL_UNLIKELY(dec->pending_replay_inconsistent)) {
        dec->pending_replay_inconsistent = false;
        if (dec->deferred_replay_pending && dec->deferred_count > 0u) {
            if (replay_deferred_repairs(dec) == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                dec->pending_replay_inconsistent = true;
            }
        }
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    serval_status_t fst = SERVAL_STATUS_OK;
    if (SERVAL_UNLIKELY(dec->deferred_replay_pending && dec->deferred_count > 0u)) {
        fst = replay_deferred_repairs(dec);
    }
    if (fst != SERVAL_STATUS_OK) {
        return fst;
    }
    if (dec->delivery_count > 0u && dec->deferred_count > 0u) {
        dec->deferred_replay_pending = true;
    }
    if (dec->delivery_count == 0u && dec->has_any_event && dec->active_vars > 0u) {
        const uint64_t w_span = static_cast<uint64_t>(dec->r4.w) + dec->opts.reorder_capacity;
        if (dec->high_end > w_span) {
            const uint32_t projected = project_expired_below(dec, dec->high_end - w_span);
            if (projected > 0u && dec->deferred_count > 0u) {
                if (dec->delivery_count == 0u) {
                    const serval_status_t rst = replay_deferred_repairs(dec);
                    if (rst != SERVAL_STATUS_OK) {
                        return rst;
                    }
                }
                if (dec->delivery_count > 0u && dec->deferred_count > 0u) {
                    dec->deferred_replay_pending = true;
                }
            }
        }
    }
    return SERVAL_STATUS_OK;
}

M2DecStats m2_decoder_stats(const M2Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic) {
        return M2DecStats{};
    }
    M2DecStats s{};
    s.cache_patches = dec->stats.cache_patches;
    s.cache_rebuilds = dec->stats.cache_rebuilds;
    s.backward_endpoints = dec->stats.backward_endpoints;
    s.inconsistent_rejected = dec->stats.inconsistent_rejected;
    s.dependent_repairs = dec->stats.dependent_repairs;
    s.projected_vars = dec->stats.projected_vars;
    s.total_recovered = dec->stats.total_recovered;
    s.late_free_sources = dec->stats.late_free_sources;
    s.late_piv_sources = dec->stats.late_piv_sources;
    s.active_pivots = dec->active_pivots;
    s.active_vars = dec->active_vars;
    s.deferred_count = dec->deferred_count;
    s.pending_deliveries = dec->delivery_count;
    return s;
}

namespace {

SERVAL_M2_SCALAR_COMPACT uint32_t project_expired_below(M2Decoder* dec, uint64_t expire_floor) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic ||
        !dec->has_any_event || dec->active_vars == 0u || expire_floor == 0u) {
        return 0u;
    }
    if (dec->min_active_seq_valid && dec->min_active_var_seq >= expire_floor) {
        return 0u;
    }
    if (dec->lazy_rhs_count > 0u) {
        flush_lazy_rhs_batch(dec);
    }
    if (dec->panel_count > 0u) {
        flush_m2_panel(dec);
    }

    uint32_t projected = 0u;
    const uint32_t u_words = dec->u_hi_words;
    const uint32_t v_words = dec->v_hi_words;
    const size_t S = dec->coded_bytes;

    for (;;) {
        uint16_t v_exp = kInvalidIdx;
        uint64_t min_seq = std::numeric_limits<uint64_t>::max();
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t aw = dec->active_var_mask[wi];
            const uint32_t base = wi << 6u;
            while (aw != 0u) {
                const uint32_t v = base + ctz64_baseline(aw);
                aw &= (aw - 1ULL);
                const uint64_t s = dec->var_meta[v].seq;
                if (s < min_seq) {
                    min_seq = s;
                    if (s < expire_floor) {
                        v_exp = static_cast<uint16_t>(v);
                    }
                }
            }
        }
        if (v_exp == kInvalidIdx) {
            dec->min_active_var_seq = min_seq;
            dec->min_active_seq_valid = true;
            break;
        }
        ++projected;
        ++dec->stats.projected_vars;

        if (dec->var_meta[v_exp].state == static_cast<uint8_t>(VarState::Pivot)) {
            const uint16_t p_exp = dec->var_meta[v_exp].piv_row;
            unlink_pivot_row(dec, p_exp, /*pin_for_delivery=*/false, /*gc_unreferenced_free=*/true);
            free_var_slot(dec, v_exp);
            continue;
        }

        uint64_t* exp_cm = col_mask_ptr(dec, v_exp);
        uint16_t p_sel = kInvalidIdx;
        uint64_t best_p_seq = 0u;
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            uint64_t pm = exp_cm[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                if (p_sel == kInvalidIdx || dec->piv_meta[p].piv_seq < best_p_seq) {
                    p_sel = static_cast<uint16_t>(p);
                    best_p_seq = dec->piv_meta[p].piv_seq;
                }
            }
        }
        if (p_sel == kInvalidIdx) {
            free_var_slot(dec, v_exp);
            continue;
        }

        uint32_t* sel_row = rref_row_ptr(dec, p_sel);
        uint64_t* sel_rmask = row_mask_ptr(dec, p_sel);
        const uint16_t v_psel = dec->piv_meta[p_sel].piv_var;

        uint64_t others_mask_stk[kMaxUWords];
        uint64_t* others_mask = acquire_u_scratch(dec, 2u, others_mask_stk);
        bool any_others = false;
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            others_mask[ui] = exp_cm[ui];
            exp_cm[ui] = 0u;
        }
        bit_clear(others_mask, p_sel);
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            if (others_mask[ui] != 0u) {
                any_others = true;
            }
        }
        dec->var_meta[v_exp].ref_count = 0u;

        const auto& tbl = *dec->gf16_tbl;
        const uint32_t inv_c = serval::gf32_inv_log_with_tables(sel_row[v_exp], tbl);
        uint64_t sel_other_mask_stk[kMaxVWords];
        uint64_t* sel_other_mask = acquire_v_scratch(dec, 4u, sel_other_mask_stk);
        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            sel_other_mask[wi] = sel_rmask[wi];
            sel_rmask[wi] = 0u;
        }
        bit_clear(sel_other_mask, v_exp);

        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t sw = sel_other_mask[wi];
            const uint32_t base = wi << 6u;
            while (sw != 0u) {
                const uint32_t wv = base + ctz64_baseline(sw);
                sw &= (sw - 1ULL);
                bit_clear(col_mask_ptr(dec, wv), p_sel);
                if (dec->var_meta[wv].ref_count > 0u) {
                    --dec->var_meta[wv].ref_count;
                }
                sel_row[wv] = serval::gf32_mul_log_with_tables(sel_row[wv], inv_c, tbl);
            }
        }
        sel_row[v_psel] = serval::gf32_mul_log_with_tables(sel_row[v_psel], inv_c, tbl);
        bit_set(sel_other_mask, v_psel);
        dec->var_meta[v_psel].state = static_cast<uint8_t>(VarState::Free);
        dec->var_meta[v_psel].piv_row = kInvalidIdx;
        dec->var_meta[v_psel].ref_count = 0u;
        for (uint32_t ui = 0u; ui < u_words; ++ui) {
            col_mask_ptr(dec, v_psel)[ui] = 0u;
        }
        sel_row[v_exp] = 0u;

        uint64_t det_mask_stk[kMaxUWords];
        uint64_t* det_mask = acquire_u_scratch(dec, 1u, det_mask_stk);
        bool any_det = false;

        if (any_others) {
            uint8_t* elim_dsts[64];
            uint32_t elim_facs[64];
            uint32_t elim_cnt = 0u;

            for (uint32_t ui = 0u; ui < u_words; ++ui) {
                uint64_t qm = others_mask[ui];
                const uint32_t q_base = ui << 6u;
                while (qm != 0u) {
                    const uint32_t q = q_base + ctz64_baseline(qm);
                    qm &= (qm - 1ULL);
                    uint32_t* qrow = rref_row_ptr(dec, q);
                    uint64_t* qrmask = row_mask_ptr(dec, q);
                    const uint32_t fac = qrow[v_exp];
                    qrow[v_exp] = 0u;
                    bit_clear(qrmask, v_exp);
                    --dec->piv_meta[q].free_nnz;

                    elim_dsts[elim_cnt] = rhs_slot_ptr(dec, q);
                    elim_facs[elim_cnt] = serval::gf32_mul_log_with_tables(fac, inv_c, tbl);
                    ++elim_cnt;
                    if (elim_cnt == 64u) {
                        batch_matmul_gf32_1src(dec->dispatch_isa, elim_dsts, elim_cnt, rhs_slot_ptr(dec, p_sel),
                                               elim_facs, S, /*accumulate=*/true);
                        elim_cnt = 0u;
                    }

                    for (uint32_t wi = 0u; wi < v_words; ++wi) {
                        uint64_t sw = sel_other_mask[wi];
                        const uint32_t v_base = wi << 6u;
                        while (sw != 0u) {
                            const uint32_t wv = v_base + ctz64_baseline(sw);
                            sw &= (sw - 1ULL);
                            const uint32_t delta = serval::gf32_mul_log_with_tables(fac, sel_row[wv], tbl);
                            const uint32_t old_v = qrow[wv];
                            const uint32_t new_v = old_v ^ delta;
                            qrow[wv] = new_v;
                            if (old_v == 0u && new_v != 0u) {
                                bit_set(qrmask, wv);
                                ++dec->piv_meta[q].free_nnz;
                                bit_set(col_mask_ptr(dec, wv), q);
                                ++dec->var_meta[wv].ref_count;
                            } else if (old_v != 0u && new_v == 0u) {
                                bit_clear(qrmask, wv);
                                --dec->piv_meta[q].free_nnz;
                                bit_clear(col_mask_ptr(dec, wv), q);
                                --dec->var_meta[wv].ref_count;
                            }
                        }
                    }
                    if (dec->piv_meta[q].free_nnz == 0u) {
                        bit_set(det_mask, q);
                        any_det = true;
                    }
                }
            }
            if (elim_cnt > 0u) {
                batch_matmul_gf32_1src(dec->dispatch_isa, elim_dsts, elim_cnt, rhs_slot_ptr(dec, p_sel),
                                       elim_facs, S, /*accumulate=*/true);
            }
        }

        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t sw = sel_other_mask[wi];
            const uint32_t base = wi << 6u;
            while (sw != 0u) {
                const uint32_t wv = base + ctz64_baseline(sw);
                sw &= (sw - 1ULL);
                sel_row[wv] = 0u;
            }
        }
        release_pivot_rhs_ring_slot(dec, p_sel);
        dec->piv_meta[p_sel].valid = 0u;
        dec->piv_meta[p_sel].pinned_delivery = 0u;
        dec->piv_meta[p_sel].piv_var = kInvalidIdx;
        dec->piv_meta[p_sel].free_nnz = 0u;
        bit_clear(dec->active_piv_mask, p_sel);
        bit_set(dec->free_piv_mask, p_sel);
        if (dec->active_pivots > 0u) {
            --dec->active_pivots;
        }
        if (dec->active_pivots == 0u) {
            dec->u_hi_words = 1u;
        } else {
            while (dec->u_hi_words > 1u && dec->active_piv_mask[dec->u_hi_words - 1u] == 0u) {
                --dec->u_hi_words;
            }
        }
        free_var_slot(dec, v_exp);

        for (uint32_t wi = 0u; wi < v_words; ++wi) {
            uint64_t sw = sel_other_mask[wi];
            const uint32_t base = wi << 6u;
            while (sw != 0u) {
                const uint32_t wv = base + ctz64_baseline(sw);
                sw &= (sw - 1ULL);
                if (dec->var_meta[wv].state == static_cast<uint8_t>(VarState::Free) &&
                    dec->var_meta[wv].ref_count == 0u) {
                    free_var_slot(dec, static_cast<uint16_t>(wv));
                }
            }
        }

        if (any_det) {
            harvest_determined_mask(dec, det_mask);
        }
    }

    if (dec->delivery_count > 1u) {
        sort_deliveries_by_seq(dec);
    }
    return projected;
}

}  // namespace

uint32_t m2_decoder_project_expired(M2Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic ||
        !dec->has_any_event || dec->active_vars == 0u) {
        return 0u;
    }
    const uint64_t floor_span = static_cast<uint64_t>(dec->ring_cap);
    if (dec->high_end <= floor_span) {
        return 0u;
    }
    return project_expired_below(dec, dec->high_end - floor_span);
}

SERVAL_M2_SCALAR_COMPACT bool m2_decoder_try_cauchy_batch(M2Decoder* dec,
                                                 const serval_span_t* repairs,
                                                 size_t count,
                                                 bool has_any_seen,
                                                 uint64_t high_end_seen,
                                                 uint64_t& out_resolved_end,
                                                 serval_status_t& out_status,
                                                 bool& out_fast_empty) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic || repairs == nullptr ||
        count < 32u || count > dec->u_cap || count > dec->v_max ||
        dec->delivery_count != 0u || dec->active_pivots != 0u || dec->active_vars != 0u ||
        dec->deferred_count != 0u || dec->pending_replay_inconsistent || dec->panel_count != 0u || dec->lazy_rhs_count != 0u) {
        return false;
    }
    const size_t S = dec->coded_bytes;
    const size_t expected_wire = 8u + S;
    const uint32_t e = static_cast<uint32_t>(count);

    uint32_t* const x_vec = dec->scalar_scratch;
    uint32_t* const y_vec = dec->scalar_scratch + dec->v_max;
    uint32_t* const u_vec = dec->scalar_scratch + static_cast<size_t>(2u) * dec->v_max;
    uint32_t* const v_vec = dec->scalar_scratch + static_cast<size_t>(3u) * dec->v_max;
    uint16_t miss_off_stk[64];
    const uint8_t* synd_ptrs_stk[64];
    uint64_t* const miss_seqs_ws =
        (dec->panel_dirty_mask != nullptr) ? (dec->panel_dirty_mask + dec->u_words) : nullptr;
    const uint8_t** const synd_ptrs =
        (dec->batch_synd_ptrs != nullptr) ? dec->batch_synd_ptrs : synd_ptrs_stk;
    auto get_miss_seq = [&](uint32_t j, uint64_t w_start) noexcept -> uint64_t {
        return (miss_seqs_ws != nullptr) ? miss_seqs_ws[j] : (w_start + static_cast<uint64_t>(miss_off_stk[j]));
    };

    uint64_t win_end = 0u;
    for (uint32_t r = 0u; r < e; ++r) {
        if (repairs[r].data == nullptr || repairs[r].bytes != expected_wire) {
            return false;
        }
        uint64_t raw = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            raw = (raw << 8u) | static_cast<uint64_t>(repairs[r].data[b]);
        }
        if ((raw >> 63u) == 0u) {
            return false;
        }
        const uint32_t end32 = static_cast<uint32_t>((raw >> 31u) & 0xFFFFFFFFULL);
        const uint32_t ord31 = static_cast<uint32_t>(raw & 0x7FFFFFFFULL);
        uint64_t cand_end = 0u;
        if (!has_any_seen) {
            cand_end = (end32 == 0u) ? (uint64_t{1u} << 32u) : static_cast<uint64_t>(end32);
        } else {
            const int64_t sdelta = static_cast<int64_t>(static_cast<int32_t>(
                end32 - static_cast<uint32_t>(high_end_seen & 0xFFFFFFFFULL)));
            if (sdelta < 0) {
                const uint64_t back = static_cast<uint64_t>(-sdelta);
                if (high_end_seen <= back) return false;
                cand_end = high_end_seen - back;
            } else {
                const uint64_t fwd = static_cast<uint64_t>(sdelta);
                if (std::numeric_limits<uint64_t>::max() - high_end_seen < fwd) return false;
                cand_end = high_end_seen + fwd;
            }
            if (cand_end == 0u) return false;
        }
        if (r == 0u) {
            win_end = cand_end;
            if (dec->has_any_event && win_end < dec->high_end) {
                return false;
            }
            if (dec->has_any_event && win_end > dec->high_end &&
                (win_end - dec->high_end) > static_cast<uint64_t>(dec->ring_cap)) {
                return false;
            }
        } else if (cand_end != win_end) {
            return false;
        }
        const uint32_t xk = 0x80000000u | ord31;
        for (uint32_t prev = 0u; prev < r; ++prev) {
            if (x_vec[prev] == xk) {
                return false;
            }
        }
        x_vec[r] = xk;
    }

    const uint64_t win_start = (win_end > static_cast<uint64_t>(dec->r4.w))
                                   ? (win_end - static_cast<uint64_t>(dec->r4.w))
                                   : 0u;
    if (dec->has_any_event && dec->high_end > static_cast<uint64_t>(dec->ring_cap) &&
        win_start < (dec->high_end - static_cast<uint64_t>(dec->ring_cap))) {
        return false;
    }

    uint32_t miss_cnt = 0u;
    uint32_t known_cnt = 0u;
    for (uint64_t s = win_start; s < win_end; ++s) {
        uint32_t rslot = 0u;
        if (ring_has_seq(dec, s, rslot)) {
            ++known_cnt;
        } else {
            if (miss_cnt == e) {
                return false;
            }
            const uint32_t mslot = ring_slot_fast(dec, s);
            const RingTag& mtag = dec->ring_tags[mslot];
            if ((mtag.valid != 0u && mtag.seq > s) || mtag.pinned_delivery != 0u) {
                return false;
            }
            if (miss_seqs_ws != nullptr) { miss_seqs_ws[miss_cnt] = s; } else { miss_off_stk[miss_cnt] = static_cast<uint16_t>(s - win_start); }
            y_vec[miss_cnt] = static_cast<uint32_t>(s) & 0x7FFFFFFFu;
            ++miss_cnt;
        }
    }
    if (miss_cnt != e) {
        return false;
    }

    // Zero-mutation read-only scan for e disjoint expired/empty ring slots outside [win_start, win_end)
    // and outside all live retained history [retain_floor, eff_high) (using piv_meta[0..e-1].rhs_ring_slot
    // as temporary scratch since active_pivots == 0 && delivery_count == 0 && e <= u_cap).
    {
        const uint64_t eff_high = (!dec->has_any_event || win_end > dec->high_end) ? win_end : dec->high_end;
        const uint64_t retain_floor =
            (eff_high > static_cast<uint64_t>(dec->ring_cap))
                ? (eff_high - static_cast<uint64_t>(dec->ring_cap))
                : 0u;
        const uint32_t rcap = dec->ring_cap;
        const uint32_t win_len32 = static_cast<uint32_t>(win_end - win_start);
        const uint32_t win_start_slot = ring_slot_fast(dec, win_start);
        uint32_t cur_syn = ring_slot_fast(dec, win_end);
        uint32_t scanned = 0u;
        for (uint32_t r = 0u; r < e; ++r) {
            bool found = false;
            while (scanned < rcap) {
                const uint32_t cand = cur_syn;
                if (++cur_syn == rcap) cur_syn = 0u;
                ++scanned;
                const uint32_t rel = (cand >= win_start_slot)
                                         ? (cand - win_start_slot)
                                         : (cand + rcap - win_start_slot);
                if (rel < win_len32) {
                    continue;
                }
                const RingTag& rt = dec->ring_tags[cand];
                if (rt.pinned_delivery != 0u || rt.pinned_pivot_plus1 != 0u) {
                    continue;
                }
                if (rt.valid != 0u && rt.seq >= retain_floor) {
                    continue;
                }
                dec->piv_meta[r].rhs_ring_slot = static_cast<uint16_t>(cand);
                found = true;
                break;
            }
            if (!found) {
                for (uint32_t k = 0u; k < r; ++k) {
                    dec->piv_meta[k].rhs_ring_slot = kInvalidIdx;
                }
                return false;
            }
        }
        for (uint32_t r = 0u; r < e; ++r) {
            const uint32_t syn_slot = dec->piv_meta[r].rhs_ring_slot;
            dec->piv_meta[r].rhs_ring_slot = kInvalidIdx;
            evict_stale_known_from_ring_slot(dec, syn_slot);
            uint8_t* const sr = ring_slot_ptr(dec, syn_slot);
            std::memcpy(sr, repairs[r].data + 8u, S);
            synd_ptrs[r] = sr;
        }
    }

    const auto& tbl = *dec->gf16_tbl;
    // Step 1: L1D-strip-mined 1-dst known-packet cancellation (32 known sources stay in L1D across all e syndromes)!
    if (known_cnt > 0u) {
        const uint32_t strip_cap = (S <= 1536u) ? 32u : ((S <= 4096u) ? 16u : 8u);
        const uint8_t* k_ptrs[32];
        uint64_t k_seqs[32];
        uint32_t kc = 0u;
        auto flush_known_strip = [&]() noexcept {
            for (uint32_t r = 0u; r < e; ++r) {
                const uint32_t ck = x_vec[r] & 0x7FFFFFFFu;
                uint32_t coeffs[32];
                for (uint32_t i = 0u; i < kc; ++i) {
                    coeffs[i] = cauchy_coeff_gf32(tbl, ck, k_seqs[i]);
                }
                dispatch_stream_dot_gf32_1dst(
                    dec->dispatch_isa, const_cast<uint8_t*>(synd_ptrs[r]), k_ptrs, coeffs, kc, S, /*accumulate=*/true);
            }
            kc = 0u;
        };
        for (uint64_t s = win_start; s < win_end; ++s) {
            uint32_t rslot = 0u;
            if (ring_has_seq(dec, s, rslot)) {
                k_ptrs[kc] = ring_slot_ptr(dec, rslot);
                k_seqs[kc] = s;
                if (++kc == strip_cap) {
                    flush_known_strip();
                }
            }
        }
        if (kc > 0u) {
            flush_known_strip();
        }
    }

    // Step 2: O(e^2) Schechter Cauchy inverse weights v_r = d_r / a_r and u_j = g_j / b_j!
    for (uint32_t r = 0u; r < e; ++r) {
        const uint32_t xr = x_vec[r];
        uint32_t dr = 1u;
        uint32_t ar = 1u;
        for (uint32_t m = 0u; m < e; ++m) {
            dr = serval::gf32_mul_log_with_tables(dr, xr ^ y_vec[m], tbl);
            if (m != r) {
                ar = serval::gf32_mul_log_with_tables(ar, xr ^ x_vec[m], tbl);
            }
        }
        v_vec[r] = serval::gf32_mul_log_with_tables(dr, serval::gf32_inv_log_with_tables(ar, tbl), tbl);
    }
    for (uint32_t j = 0u; j < e; ++j) {
        const uint32_t yj = y_vec[j];
        uint32_t gj = 1u;
        uint32_t bj = 1u;
        for (uint32_t m = 0u; m < e; ++m) {
            gj = serval::gf32_mul_log_with_tables(gj, x_vec[m] ^ yj, tbl);
            if (m != j) {
                bj = serval::gf32_mul_log_with_tables(bj, yj ^ y_vec[m], tbl);
            }
        }
        u_vec[j] = serval::gf32_mul_log_with_tables(gj, serval::gf32_inv_log_with_tables(bj, tbl), tbl);
    }

    // Step 3: Direct 8-lookup tower Cauchy inverse rows + single-pass 1-dst GEMM!
    // R2-P0-1: Reuse y_vec (dead after Step 2 weight synthesis) for inv_row so panel_facs_ptr(dec) is untouched!
    // E-03: Never overwrite a live occupied ring slot before ALL e recovered frames pass
    // variable-length/padded framing validation (preserving zero-mutation fallback on failure!).
    uint32_t* const inv_row = y_vec;
    auto build_inv_row = [&](uint32_t j, uint64_t sj) noexcept {
        const Gf32MulPrecomp mul_uj(u_vec[j], tbl);
        for (uint32_t r = 0u; r < e; ++r) {
            const uint32_t inv_d = cauchy_coeff_gf32(tbl, x_vec[r] & 0x7FFFFFFFu, sj);
            const uint32_t uv = mul_uj.mul(v_vec[r]);
            inv_row[r] = serval::gf32_mul_log_with_tables(uv, inv_d, tbl);
        }
    };

    const uint32_t ov_slots =
        (dec->ring_alloc_slots > dec->ring_cap) ? (dec->ring_alloc_slots - dec->ring_cap) : 0u;
    const uint32_t stage_cap = ov_slots + 7u;  // overflow ring slab [ring_cap..ring_alloc_slots) + scratch slots 1..7
    auto stage_occ_ptr = [&](uint32_t occ_idx) noexcept -> uint8_t* {
        if (occ_idx < ov_slots) {
            return ring_slot_ptr(dec, dec->ring_cap + occ_idx);
        }
        return scratch_slot_ptr(dec, 1u + (occ_idx - ov_slots));
    };
    uint32_t occ_count = 0u;
    uint8_t* const val_scratch = scratch_slot_ptr(dec, 0u);
    for (uint32_t j = 0u; j < e; ++j) {
        const uint64_t sj = get_miss_seq(j, win_start);
        build_inv_row(j, sj);
        const uint32_t rslot = ring_slot_fast(dec, sj);
        const bool occupied = !dec->exact_fixed_framing && (dec->ring_tags[rslot].valid != 0u);
        uint8_t* dst_j = nullptr;
        if (occupied) {
            const uint32_t idx = occ_count++;
            dst_j = (idx < stage_cap) ? stage_occ_ptr(idx) : val_scratch;
        } else {
            dst_j = ring_slot_ptr(dec, rslot);
        }
        dispatch_stream_dot_gf32_1dst(dec->dispatch_isa, dst_j, synd_ptrs, inv_row, e, S, /*accumulate=*/false);
        if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, dst_j))) {
            return false;
        }
    }
    if (SERVAL_UNLIKELY(occ_count > 0u)) {
        uint32_t idx = 0u;
        for (uint32_t j = 0u; j < e; ++j) {
            const uint64_t sj = get_miss_seq(j, win_start);
            const uint32_t rslot = ring_slot_fast(dec, sj);
            if (dec->ring_tags[rslot].valid != 0u) {
                const uint32_t cur_idx = idx++;
                if (cur_idx < stage_cap) {
                    std::memcpy(ring_slot_ptr(dec, rslot), stage_occ_ptr(cur_idx), S);
                } else {
                    build_inv_row(j, sj);
                    dispatch_stream_dot_gf32_1dst(
                        dec->dispatch_isa, ring_slot_ptr(dec, rslot), synd_ptrs, inv_row, e, S, /*accumulate=*/false);
                }
            }
        }
    }

    if (win_end > dec->bit_hi) {
        advance_known_bits_horizon(dec, win_end);
    }
    for (uint32_t j = 0u; j < e; ++j) {
        const uint64_t sj = get_miss_seq(j, win_start);
        const uint32_t rslot = ring_slot_fast(dec, sj);
        RingTag& rtag = dec->ring_tags[rslot];
        if (rtag.valid != 0u && rtag.seq < sj) {
            if (SERVAL_UNLIKELY(rtag.seq >= dec->cache_lo)) {
                if (dec->cache_valid && rtag.seq < dec->cache_hi &&
                    bit_test(dec->cache_bits, static_cast<uint32_t>(rtag.seq) & dec->bit_mask)) {
                    dec->cache_valid = false;
                    dec->crt_cache_valid = false;
                    dec->cache_lo = std::numeric_limits<uint64_t>::max();
                        }
            }
            if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
                rtag.seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
                bit_clear(dec->known_bits, static_cast<uint32_t>(rtag.seq) & dec->bit_mask);
            }
        }
        rtag.seq = sj;
        rtag.valid = 1u;
        rtag.pinned_delivery = 1u;
        dec->ring_anchor_seq = sj;
        dec->ring_anchor_slot = rslot;
        if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
            sj >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
            bit_set(dec->known_bits, static_cast<uint32_t>(sj) & dec->bit_mask);
            if (sj == dec->known_contig_end) {
                if (SERVAL_LIKELY(sj + 1u == dec->bit_hi)) {
                    dec->known_contig_end = dec->bit_hi;
                } else {
                    advance_known_contig_end(dec);
                }
            }
        }
        enqueue_delivery(dec, sj, DeliverySlotKind::Ring, static_cast<uint16_t>(rslot));
    }
    if (!dec->has_any_event || win_end > dec->high_end) {
        dec->has_any_event = true;
        dec->high_end = win_end;
    }
    out_resolved_end = win_end;
    out_status = SERVAL_STATUS_OK;
    out_fast_empty = m2_fast_empty_state(dec);
    return true;
}

}  // namespace serval::v2::stream
