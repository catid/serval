// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"
#include "internal/v2_stream/m2_dec.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"

#include <cassert>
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

// Exact division-free mod 65535 for every u32 and u64 (2^16 == 1 mod 65535).
[[nodiscard]] inline uint32_t mod65535_u32(uint32_t p) noexcept {
    p = (p & 0xFFFFu) + (p >> 16u);
    p = (p & 0xFFFFu) + (p >> 16u);
    return (p >= 65535u) ? (p - 65535u) : p;
}

[[nodiscard]] SERVAL_FORCE_INLINE uint32_t mod65535_u64(uint64_t s) noexcept {
    uint32_t acc = static_cast<uint32_t>(s & 0xFFFFULL) +
                   static_cast<uint32_t>((s >> 16u) & 0xFFFFULL) +
                   static_cast<uint32_t>((s >> 32u) & 0xFFFFULL) +
                   static_cast<uint32_t>(s >> 48u);
    acc = (acc & 0xFFFFu) + (acc >> 16u);
    acc = (acc & 0xFFFFu) + (acc >> 16u);
    return (acc >= 65535u) ? (acc - 65535u) : acc;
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
    uint32_t pinned_delivery;
};
static_assert(sizeof(RingTag) == 16u && std::is_trivial_v<RingTag>);

struct alignas(16) DeferredTag {
    uint64_t repair_ord;
    uint64_t newest_seq;
    uint32_t valid;
    uint32_t wire_bytes;
    uint64_t pad;
};
static_assert(sizeof(DeferredTag) == 32u && std::is_trivial_v<DeferredTag>);

struct alignas(16) PivotMeta {
    uint64_t piv_seq;
    uint16_t piv_var;
    uint16_t free_nnz;
    uint8_t  valid;
    uint8_t  pinned_delivery;
    uint16_t pad0;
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
    size_t rhs_off = 0u;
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

    uint32_t ring_cap = 0u;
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
};

[[nodiscard]] bool is_all_zero_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t acc64 = 0u;
    size_t i = 0u;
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
        const uint16_t b0 = serval::gf32_lo16(b);
        const uint16_t b1 = serval::gf32_hi16(b);
        const uint16_t sb = static_cast<uint16_t>(b0 ^ b1);
        const uint16_t p = (nz0 && b0 != 0u) ? exp_tbl[l0 + log_tbl[b0]] : uint16_t{0u};
        const uint16_t q = (nz1 && b1 != 0u) ? exp_tbl[l1_beta + log_tbl[b1]] : uint16_t{0u};
        const uint16_t r = (nzs && sb != 0u) ? exp_tbl[ls + log_tbl[sb]] : uint16_t{0u};
        return serval::gf32_pack(static_cast<uint16_t>(p ^ q), static_cast<uint16_t>(p ^ r));
    }
};

inline void fast_scale_gf32(const serval::KernelTable& kt,
                            uint8_t* dst,
                            const uint8_t* src,
                            uint32_t coeff,
                            size_t coded_bytes) noexcept {
    assert(dst != src && "fast_scale_gf32 requires disjoint dst and src buffers");
    const uint8_t* srcs[1] = {src};
    dispatch_stream_dot_gf32_1dst(kt.isa, dst, srcs, &coeff, 1u, coded_bytes, /*accumulate=*/false);
}

inline void batch_matmul_gf16(const serval::KernelTable& kt,
                              uint8_t* const* dsts,
                              uint32_t num_dst,
                              const uint8_t* const* srcs,
                              uint32_t num_src,
                              const uint16_t* mat_row_major,
                              size_t coded_bytes,
                              bool accumulate) noexcept {
    if (num_dst == 0u || num_src == 0u) {
        return;
    }
    if (num_dst == 1u) {
        dispatch_stream_dot_gf16_1dst(kt.isa, dsts[0], srcs, mat_row_major, num_src, coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    kt.matmul_gf16(serval::make_plane_rows_strided(dsts, half), num_dst,
                   serval::make_const_plane_rows_strided(srcs, half), num_src,
                   mat_row_major, 0u, half, accumulate);
}

void batch_matmul_gf32_1dst(const serval::KernelTable& kt,
                            uint8_t* dst,
                            const uint8_t* const* srcs,
                            uint32_t num_src,
                            const uint32_t* coeffs,
                            size_t coded_bytes,
                            bool accumulate) noexcept {
    dispatch_stream_dot_gf32_1dst(kt.isa, dst, srcs, coeffs, num_src, coded_bytes, accumulate);
}

void batch_matmul_gf32_1src(const serval::KernelTable& kt,
                            uint8_t* const* dsts,
                            uint32_t num_dst,
                            const uint8_t* src,
                            const uint32_t* coeffs,
                            size_t coded_bytes,
                            bool accumulate) noexcept {
    dispatch_stream_mul_add_gf32_1src(kt.isa, dsts, num_dst, src, coeffs, coded_bytes, accumulate);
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
    uint32_t horizon_staged = 0u;
    uint32_t horizon_replayed = 0u;
};
static_assert(sizeof(M2DecCounters) == 72u);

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
    bool lazy_horizon_enabled = false;
    uint8_t obs_reorder_lag = 0u;
    uint8_t horizon_staged_count = 0u;
    bool pending_replay_inconsistent = false;
    bool deferred_replay_pending = false;
    bool transient_pinned = false;
    bool min_active_seq_valid = true;

    // Hot Cache Lines 2..5 (128..383): contiguous add_repair, rolling-cache & RREF solver state!
    uint64_t cache_q = 0u;
    uint64_t cache_hi = 0u;

    uint8_t* scratch_pkt = nullptr;     // 8 * coded_bytes
    uint8_t* rhs_data = nullptr;
    uint8_t* cache_data = nullptr;      // [L bins | m_mom moments]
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
    uint16_t ema_diff_x8 = 0xFFFFu;
    uint16_t cache_mom_origin = 0u;
    uint16_t u_words = 0u;
    uint16_t v_words = 0u;

    uint8_t m_mom = 0u;
    uint8_t rho_pows[5]{};
    uint8_t rho_inv_pows[5]{};
    bool has_r4_profile = true;
    bool ref_shake128 = false;
    bool cache_class_major = false;
    bool cache_folded = false;
    bool cache_valid = false;
    bool exact_fixed_framing = false;
    uint8_t horizon_max_staged = 0u;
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
static_assert(offsetof(M2Decoder, min_active_seq_valid) < 128u,
              "M2Decoder add_source & pop_packet hot fields must reside in cache lines 0..1");
static_assert(offsetof(M2Decoder, cache_lo) < 128u,
              "M2Decoder ring_store cache_lo check must reside in cache lines 0..1");
static_assert(offsetof(M2Decoder, horizon_max_staged) < 576u,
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
    const uint32_t m_mom = !has_r4 ? 0u : ((opts.coding_law == SERVAL_V2_LAW_R6_ORTHO) ? 6u : 4u);
    const uint32_t ring_cap = opts.w + opts.reorder_capacity + 128u;
    const uint32_t def_cap = opts.pending_capacity;
    const uint32_t u_cap = opts.u_cap;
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
    const uint32_t cache_slots = !has_r4 ? 0u : (pp.L + m_mom);
    const size_t coded_bytes = static_cast<size_t>(opts.packet_bytes);

    out = M2Layout{};
    out.r4 = pp;
    out.has_r4_profile = has_r4;
    out.wide_masks = wide_masks;
    out.ring_cap = ring_cap;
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

    if (!checked_mul_sz(ring_cap, coded_bytes, sz) || !alloc(sz, out.ring_off)) return false;
    if (!checked_mul_sz(ring_cap, sizeof(RingTag), sz) || !alloc(sz, out.ring_tags_off)) return false;

    if (!checked_mul_sz(def_cap, coded_bytes, sz) || !alloc(sz, out.def_off)) return false;
    if (!checked_mul_sz(def_cap, sizeof(DeferredTag), sz) || !alloc(sz, out.def_tags_off)) return false;

    if (!checked_mul_sz(u_cap, coded_bytes, sz) || !alloc(sz, out.rhs_off)) return false;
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

    size_t cache_stride = 0u;
    if (!checked_add_sz(coded_bytes,
                        (coded_bytes >= 4096u && (coded_bytes & 511u) == 0u) ? size_t{192u} : size_t{0u},
                        cache_stride) ||
        !checked_mul_sz(cache_slots, cache_stride, sz) || !alloc(sz, out.cache_off)) {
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
    }
    if (!checked_mul_sz(static_cast<size_t>(u_cap) + 1u, sizeof(DeliveryEntry), sz) ||
        !alloc(sz, out.delivery_off)) return false;

    if (wide_masks) {
        const size_t wide_words = static_cast<size_t>(5u) * u_words + static_cast<size_t>(7u) * v_words;
        if (!checked_mul_sz(wide_words, sizeof(uint64_t), sz) || !alloc(sz, out.wide_masks_off)) return false;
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
    return dec->rhs_data + static_cast<size_t>(p) * dec->coded_bytes;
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

[[nodiscard]] inline constexpr size_t m2_cache_stride(size_t coded_bytes) noexcept {
    return (coded_bytes >= 4096u && (coded_bytes & 511u) == 0u) ? (coded_bytes + 192u) : coded_bytes;
}

[[nodiscard]] inline uint8_t* cache_slot_ptr(uint8_t* base, uint32_t idx, size_t cache_stride) noexcept {
    return base + static_cast<size_t>(idx) * cache_stride;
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

SERVAL_FORCE_INLINE void divmod_r4_L(uint64_t x, uint32_t L, uint64_t& q, uint32_t& r) noexcept {
    if (SERVAL_LIKELY(x <= 0xFFFFFFFFULL)) {
        const uint32_t x32 = static_cast<uint32_t>(x);
        if (L == 15u) {
            const uint32_t q32 = static_cast<uint32_t>((static_cast<uint64_t>(x32) * 0x88888889ULL) >> 35u);
            q = q32;
            r = x32 - q32 * 15u;
            return;
        }
        if (L == 85u) {
            const uint32_t q32 = static_cast<uint32_t>((static_cast<uint64_t>(x32) * 0xC0C0C0C1ULL) >> 38u);
            q = q32;
            r = x32 - q32 * 85u;
            return;
        }
        if (L == 255u) {
            const uint32_t q32 = static_cast<uint32_t>((static_cast<uint64_t>(x32) * 0x80808081ULL) >> 39u);
            q = q32;
            r = x32 - q32 * 255u;
            return;
        }
    }
    q = x / static_cast<uint64_t>(L);
    r = static_cast<uint32_t>(x - q * static_cast<uint64_t>(L));
}

[[nodiscard]] inline uint32_t mod_r4_L(uint64_t x, uint32_t L) noexcept {
    uint64_t q = 0u;
    uint32_t r = 0u;
    divmod_r4_L(x, L, q, r);
    return r;
}

[[nodiscard]] inline uint64_t div_r4_L(uint64_t x, uint32_t L) noexcept {
    uint64_t q = 0u;
    uint32_t r = 0u;
    divmod_r4_L(x, L, q, r);
    return q;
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

SERVAL_FORCE_INLINE void ring_store_at_slot(M2Decoder* dec, uint64_t seq, uint32_t slot, const uint8_t* payload) noexcept {
    RingTag& tag = dec->ring_tags[slot];
    if (tag.valid != 0u && tag.seq > seq) {
        return;
    }
    if (tag.pinned_delivery != 0u) {
        return;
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
    if (seq >= dec->bit_hi) {
        advance_known_bits_horizon(dec, seq + 1u);
    }
    if (tag.valid != 0u && tag.seq < seq) {
        if (SERVAL_UNLIKELY(tag.seq >= dec->cache_lo)) {
            if (dec->cache_valid && tag.seq < dec->cache_hi &&
                bit_test(dec->cache_bits, static_cast<uint32_t>(tag.seq) & dec->bit_mask)) {
                dec->cache_valid = false;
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
    if (initial_init || dec->high_end >= static_cast<uint64_t>(dec->ring_cap)) {
        std::memset(dec->ring_tags, 0, static_cast<size_t>(dec->ring_cap) * sizeof(RingTag));
    } else if (dec->high_end > 0u) {
        std::memset(dec->ring_tags, 0, static_cast<size_t>(dec->high_end) * sizeof(RingTag));
    }
    if (dec->def_cap > 0u && (initial_init || dec->def_active_mask != 0u)) {
        std::memset(dec->def_tags, 0, static_cast<size_t>(dec->def_cap) * sizeof(DeferredTag));
    }
    if (initial_init) {
        std::memset(dec->piv_meta, 0, static_cast<size_t>(dec->u_cap) * sizeof(PivotMeta));
        for (uint32_t p = 0u; p < dec->u_cap; ++p) {
            dec->piv_meta[p].piv_var = kInvalidIdx;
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
                dec->piv_meta[e.slot_idx] = PivotMeta{};
                dec->piv_meta[e.slot_idx].piv_var = kInvalidIdx;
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
                dec->piv_meta[p] = PivotMeta{};
                dec->piv_meta[p].piv_var = kInvalidIdx;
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
    dec->cache_valid = false;
    dec->cache_folded = false;
    dec->exact_fixed_framing =
        (dec->opts.flags & (SERVAL_V2_FLAG_FRAMED_VARLEN | SERVAL_V2_FLAG_FIXED_PADDED)) == 0u;
    dec->ema_diff_x8 = 0xFFFFu;
    dec->cache_q = 0u;
    dec->cache_lo = std::numeric_limits<uint64_t>::max();
    dec->cache_hi = 0u;
    dec->cache_count = 0u;
    dec->cache_mom_origin = 0u;
    dec->ring_anchor_seq = 0u;
    dec->ring_anchor_slot = 0u;
    dec->def_active_mask = 0u;
    dec->obs_reorder_lag = 0u;
    dec->horizon_staged_count = 0u;
    dec->horizon_max_staged = 0u;
    dec->pending_replay_inconsistent = false;
    dec->deferred_replay_pending = false;
    dec->panel_count = 0u;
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

SERVAL_NOINLINE void flush_m2_panel(M2Decoder* dec, const uint8_t* extra_src = nullptr) noexcept {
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
                        batch_matmul_gf32_1src(*dec->kt, dsts, cnt, psrcs[0], facs, S, /*accumulate=*/true);
                        cnt = 0u;
                    }
                }
            }
        }
        if (cnt > 0u) {
            batch_matmul_gf32_1src(*dec->kt, dsts, cnt, psrcs[0], facs, S, /*accumulate=*/true);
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
                batch_matmul_gf32_1dst(*dec->kt, rhs_slot_ptr(dec, p), row_srcs, nz, row_facs, S, /*accumulate=*/true);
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
            batch_matmul_gf32_1dst(*dec->kt, rhs_slot_ptr(dec, pm_slot), row_srcs, nz, row_facs, S, /*accumulate=*/true);
        }
    }
    dec->panel_count = 0u;
}

SERVAL_NOINLINE void sort_deliveries_by_seq(M2Decoder* dec) noexcept {
    for (uint32_t i = 1u; i < dec->delivery_count; ++i) {
        const DeliveryEntry key = dec->delivery_q[i];
        uint32_t j = i;
        while (j > 0u && dec->delivery_q[j - 1u].seq > key.seq) {
            dec->delivery_q[j] = dec->delivery_q[j - 1u];
            --j;
        }
        dec->delivery_q[j] = key;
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
    // P0-B2: Never mark a framing-invalid recovered packet known in ring_tags/known_bits!
    if (SERVAL_LIKELY(validate_m2_recovered_framing(dec, rhs_slot_ptr(dec, p)))) {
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
// R4 / R6 Known-Source Cache, Word-Level Bitset Diff & Bin-Major Rebuild
// ============================================================================

void shift_cache_moment_origin(M2Decoder* dec, uint16_t new_origin) noexcept {
    const uint16_t delta = static_cast<uint16_t>(dec->cache_mom_origin ^ new_origin);
    if (delta == 0u) {
        return;
    }
    const uint32_t L = dec->r4.L;
    const size_t S = dec->coded_bytes;
    const size_t CS = m2_cache_stride(S);
    if (dec->m_mom == 4u) {
        uint8_t* m0 = cache_slot_ptr(dec->cache_data, L + 0u, CS);
        uint8_t* m1 = cache_slot_ptr(dec->cache_data, L + 1u, CS);
        uint8_t* m2 = cache_slot_ptr(dec->cache_data, L + 2u, CS);
        uint8_t* m3 = cache_slot_ptr(dec->cache_data, L + 3u, CS);
        uint8_t* tmp = scratch_slot_ptr(dec, 7u);
        const uint16_t d2 = serval::gf16_mul_log(*dec->gf16_tbl, delta, delta);
        packet_mul_add_gf16(*dec->kt, m1, m0, delta, S);
        std::memcpy(tmp, m2, S);
        packet_mul_add_gf16(*dec->kt, tmp, m1, delta, S);
        packet_mul_add_gf16(*dec->kt, m3, tmp, delta, S);
        packet_mul_add_gf16(*dec->kt, m2, m0, d2, S);
    } else {
        uint16_t dpows[6]{};
        dpows[0] = 1u;
        for (uint32_t k = 1u; k < dec->m_mom && k < 6u; ++k) {
            dpows[k] = serval::gf16_mul_log(*dec->gf16_tbl, dpows[k - 1u], delta);
        }
        for (int j = static_cast<int>(dec->m_mom) - 1; j >= 1; --j) {
            uint8_t* mj = cache_slot_ptr(dec->cache_data, L + static_cast<uint32_t>(j), CS);
            for (int i = 0; i < j; ++i) {
                if ((i & j) == i) {
                    packet_mul_add_gf16(*dec->kt, mj,
                                        cache_slot_ptr(dec->cache_data, L + static_cast<uint32_t>(i), CS),
                                        dpows[static_cast<uint32_t>(j - i)], S);
                }
            }
        }
    }
    dec->cache_mom_origin = new_origin;
}

inline void set_cache_folded_mode(M2Decoder* dec, bool want_folded) noexcept {
    if (!dec->cache_class_major || dec->cache_folded == want_folded) {
        return;
    }
    const uint8_t* const rp = want_folded ? dec->rho_pows : dec->rho_inv_pows;
    const size_t S = dec->coded_bytes;
    const size_t CS = m2_cache_stride(S);
    for (uint32_t a = 0u; a < dec->r4.A; ++a) {
        uint8_t* const cls = dec->cache_data + static_cast<size_t>(a * 5u) * CS;
        dispatch_stream_r4_fold_class_gf8(dec->kt->isa, cls, 5u, rp, S, CS);
    }
    dec->cache_folded = want_folded;
}

void cache_patch_moments_only(M2Decoder* dec,
                              const uint64_t* seqs,
                              const uint8_t* const* ptrs,
                              uint32_t cnt) noexcept {
    if (cnt == 0u) return;
    const size_t S = dec->coded_bytes;
    const uint32_t L = dec->r4.L;
    const uint32_t m_mom = dec->m_mom;
    const uint32_t w_mask = dec->r4.w - 1u;
    uint8_t* mom_dsts[6];
    const size_t CS = m2_cache_stride(S);
    for (uint32_t i = 0u; i < m_mom; ++i) {
        mom_dsts[i] = cache_slot_ptr(dec->cache_data, L + i, CS);
    }
    uint32_t j0 = 0u;
    while (j0 < cnt) {
        const uint16_t st = (dec->r4.w >= 256u)
                                ? static_cast<uint16_t>((seqs[j0] & static_cast<uint64_t>(w_mask)) & 0xFF00u)
                                : 0u;
        uint32_t j1 = j0 + 1u;
        if (dec->r4.w >= 256u) {
            while (j1 < cnt &&
                   static_cast<uint16_t>((seqs[j1] & static_cast<uint64_t>(w_mask)) & 0xFF00u) == st) {
                ++j1;
            }
        } else {
            j1 = cnt;
        }
        if (st != dec->cache_mom_origin) {
            shift_cache_moment_origin(dec, st);
        }
        const uint32_t run_n = j1 - j0;
        uint8_t mom_mat8[6u * 64u];
        for (uint32_t j = 0u; j < run_n; ++j) {
            const uint8_t z_s = static_cast<uint8_t>((seqs[j0 + j] & static_cast<uint64_t>(w_mask)) & 0xFFu);
            uint8_t zp = 1u;
            for (uint32_t i = 0u; i < m_mom; ++i) {
                mom_mat8[i * run_n + j] = zp;
                zp = serval::gf8_mul(zp, z_s);
            }
        }
        dec->kt->matmul_gf8(mom_dsts, m_mom, ptrs + j0, run_n, mom_mat8, 0u, S, /*accumulate=*/true);
        j0 = j1;
    }
}

void evaluate_cache_for_repair(M2Decoder* dec,
                               const uint8_t* cache_base,
                               uint64_t repair_ord,
                               const uint32_t a_coef[6],
                               uint8_t* out_known_sum) noexcept {
    const uint32_t L = dec->r4.L;
    const uint32_t A = dec->r4.A;
    const uint32_t d = dec->r4.d;
    const uint32_t j_r = mod_r4_L(repair_ord, L);
    const uint32_t h_r = (d == 5u) ? (j_r - static_cast<uint32_t>((j_r * 0xCCCDu) >> 18u) * 5u)
                                   : ((d == 3u) ? (j_r - static_cast<uint32_t>((j_r * 0xAAABu) >> 17u) * 3u)
                                                : (j_r % d));
    const auto& tbl = *dec->gf16_tbl;
    const uint32_t step_L = 65535u / L;
    const size_t S = dec->coded_bytes;

    uint8_t c8_vec[8];
    for (uint32_t k = 0u; k < d; ++k) {
        c8_vec[k] = dec->rho_pows[(h_r * k) % d];
    }

    bool used_fused = false;
    if (A <= 255u) {
        uint16_t w16_all[256];
        const uint32_t j_step = mod65535_u32(j_r * step_L);
        uint32_t exp_ja = 0u;
        for (uint32_t a = 0u; a < A; ++a) {
            w16_all[a] = tbl.exp_table[exp_ja];
            exp_ja += j_step;
            if (exp_ja >= 65535u) exp_ja -= 65535u;
        }
        if (dec->cache_folded && A <= 64u) {
            const uint8_t* f_ptrs[64];
            const size_t CS_f = m2_cache_stride(S);
            for (uint32_t a = 0u; a < A; ++a) {
                f_ptrs[a] = cache_base + static_cast<size_t>(a * 5u + h_r) * CS_f;
            }
            if (SERVAL_UNLIKELY(j_r == 0u && A > 0u)) {
                std::memcpy(out_known_sum, f_ptrs[0], S);
                for (uint32_t a = 1u; a < A; ++a) {
                    dec->kt->xor_buf(out_known_sum, f_ptrs[a], S);
                }
            } else {
                dispatch_stream_dot_gf16_1dst(dec->kt->isa, out_known_sum, f_ptrs, w16_all, A, S, /*accumulate=*/false);
            }
        } else if (dec->cache_class_major) {
            dispatch_stream_m2_eval_cache_cm_d5(dec->kt->isa, out_known_sum, cache_base, A, c8_vec, w16_all, S, m2_cache_stride(S));
        } else {
            dispatch_stream_m2_eval_cache(dec->kt->isa, out_known_sum, cache_base, A, d, c8_vec, w16_all, S, m2_cache_stride(S));
        }
        used_fused = true;
    }
    if (!used_fused) {
        const size_t CS_u = m2_cache_stride(S);
        for (uint32_t a0 = 0u; a0 < A; a0 += 4u) {
            const uint32_t chunk = (A - a0 > 4u) ? 4u : (A - a0);
            const uint8_t* fold_ptrs[4];
            if (d == 1u) {
                for (uint32_t i = 0u; i < chunk; ++i) {
                    fold_ptrs[i] = cache_base + static_cast<size_t>(a0 + i) * CS_u;
                }
            } else {
                for (uint32_t i = 0u; i < chunk; ++i) {
                    const uint8_t* slab_srcs[8];
                    for (uint32_t k = 0u; k < d; ++k) {
                        slab_srcs[k] = cache_base + static_cast<size_t>(k * A + a0 + i) * CS_u;
                    }
                    uint8_t* fold_dst[1] = {scratch_slot_ptr(dec, 2u + i)};
                    dec->kt->matmul_gf8(fold_dst, 1u, slab_srcs, d, c8_vec, 0u,
                                        S, /*accumulate=*/false);
                    fold_ptrs[i] = fold_dst[0];
                }
            }

            uint16_t w16[4];
            for (uint32_t i = 0u; i < chunk; ++i) {
                const uint32_t exp_ja = mod65535_u32(j_r * (a0 + i) * step_L);
                w16[i] = tbl.exp_table[exp_ja];
            }
            uint8_t* out_dst[1] = {out_known_sum};
            batch_matmul_gf16(*dec->kt, out_dst, 1u, fold_ptrs, chunk, w16, S, /*accumulate=*/a0 > 0u);
        }
    }

    // Apply transposed scalar shift a'_i = sum_{j supseteq i} h_cur^(j-i) a_j for shifted moments!
    uint32_t a_prime[6]{};
    const uint16_t h_cur = dec->cache_mom_origin;
    if (h_cur == 0u) {
        for (uint32_t i = 0u; i < dec->m_mom; ++i) {
            a_prime[i] = a_coef[i];
        }
    } else {
        uint16_t hpows[6]{};
        hpows[0] = 1u;
        for (uint32_t k = 1u; k < dec->m_mom && k < 6u; ++k) {
            hpows[k] = serval::gf16_mul_log(tbl, hpows[k - 1u], h_cur);
        }
        for (uint32_t i = 0u; i < dec->m_mom; ++i) {
            uint32_t acc = 0u;
            for (uint32_t j = i; j < dec->m_mom; ++j) {
                if ((i & j) == i) {
                    acc ^= gf32_mul_gf16(tbl, a_coef[j], hpows[j - i]);
                }
            }
            a_prime[i] = acc;
        }
    }
    const uint8_t* mom_ptrs[6];
    const size_t CS_m = m2_cache_stride(S);
    for (uint32_t i = 0u; i < dec->m_mom; ++i) {
        mom_ptrs[i] = cache_base + static_cast<size_t>(L + i) * CS_m;
    }
    batch_matmul_gf32_1dst(*dec->kt, out_known_sum, mom_ptrs, dec->m_mom, a_prime, S,
                           /*accumulate=*/true);
}

void cache_apply_patch_chunk(M2Decoder* dec,
                             uint64_t q_bank,
                             const uint64_t* seqs,
                             const uint8_t* const* ptrs,
                             uint32_t cnt) noexcept {
    if (cnt == 0u) {
        return;
    }
    const size_t S = dec->coded_bytes;
    const uint32_t L = dec->r4.L;
    const uint32_t w_mask = dec->r4.w - 1u;  // W is always a power of 2!
    const uint32_t m_mom = dec->m_mom;
    const uint32_t b_q = r4_bank_base_freq(dec->r4, q_bank);
    const auto& tbl = *dec->gf16_tbl;

    // 1. Align moving-origin; on AVX-512/AVX2+GFNI partition cross-stripe patches by 256-stripe
    //    so EVERY patch stays on the 4x faster register-blocked GF(2^8) stream_m2_rebuild_chunk path!
    const uint16_t stripe0 = (dec->r4.w >= 256u)
                                 ? static_cast<uint16_t>((seqs[0] & static_cast<uint64_t>(w_mask)) & 0xFF00u)
                                 : 0u;
    bool all_same_stripe = true;
    if (dec->r4.w >= 256u) {
        for (uint32_t j = 1u; j < cnt; ++j) {
            const uint16_t st = static_cast<uint16_t>((seqs[j] & static_cast<uint64_t>(w_mask)) & 0xFF00u);
            if (st != stripe0) {
                all_same_stripe = false;
                break;
            }
        }
    }

    {
        const size_t CS = m2_cache_stride(S);
        uint8_t* const mom_base = dec->cache_data + static_cast<size_t>(L) * CS;
        const uint32_t A = dec->r4.A;
        auto run_fused_slice = [&](uint32_t j0, uint32_t run_n) noexcept {
            uint8_t dst_bins[64];
            uint8_t dst_as[64];
            uint8_t dst_ks[64];
            uint16_t c16_arr[64];
            uint8_t z8_arr[64];
            uint64_t prev_s = seqs[j0];
            uint32_t bin_r = mod_r4_L(prev_s, L);
            uint32_t bin_a = dec->cache_class_major ? (bin_r % A) : 0u;
            uint32_t bin_k = dec->cache_class_major ? (bin_r / A) : 0u;
            uint32_t exp_idx = mod65535_u32(b_q * mod65535_u64(prev_s));
            for (uint32_t k = 0u; k < run_n; ++k) {
                const uint64_t s = seqs[j0 + k];
                if (k > 0u) {
                    if (s == prev_s + 1u) {
                        if (++bin_r == L) bin_r = 0u;
                        if (dec->cache_class_major) {
                            if (++bin_a == A) {
                                bin_a = 0u;
                                if (++bin_k == 5u) bin_k = 0u;
                            }
                        }
                        exp_idx += b_q;
                        if (exp_idx >= 65535u) exp_idx -= 65535u;
                    } else {
                        bin_r = mod_r4_L(s, L);
                        if (dec->cache_class_major) {
                            bin_a = bin_r % A;
                            bin_k = bin_r / A;
                        }
                        exp_idx = mod65535_u32(b_q * mod65535_u64(s));
                    }
                    prev_s = s;
                }
                dst_bins[k] = static_cast<uint8_t>(dec->cache_class_major ? (bin_a * 5u + bin_k) : bin_r);
                dst_as[k] = static_cast<uint8_t>(bin_a);
                dst_ks[k] = static_cast<uint8_t>(bin_k);
                c16_arr[k] = tbl.exp_table[exp_idx];
                z8_arr[k] = static_cast<uint8_t>((s & static_cast<uint64_t>(w_mask)) & 0xFFu);
            }
            if (dec->cache_folded) {
                dispatch_stream_m2_patch_folded_d5(dec->kt->isa, dec->cache_data, mom_base, dec->rho_pows,
                                                   ptrs + j0, dst_as, dst_ks, c16_arr, z8_arr,
                                                   0u, run_n, S, CS);
            } else {
                dispatch_stream_m2_rebuild_chunk(dec->kt->isa, dec->cache_data, mom_base, m_mom,
                                                 ptrs + j0, dst_bins, c16_arr, z8_arr, run_n, S, CS);
            }
        };

        if (all_same_stripe) {
            if (stripe0 != dec->cache_mom_origin) {
                shift_cache_moment_origin(dec, stripe0);
            }
            run_fused_slice(0u, cnt);
            return;
        }
        // Multi-stripe patch: emit contiguous same-stripe runs on the GF8 fused path!
        uint32_t j0 = 0u;
        while (j0 < cnt) {
            const uint16_t st = static_cast<uint16_t>((seqs[j0] & static_cast<uint64_t>(w_mask)) & 0xFF00u);
            uint32_t j1 = j0 + 1u;
            while (j1 < cnt &&
                   static_cast<uint16_t>((seqs[j1] & static_cast<uint64_t>(w_mask)) & 0xFF00u) == st) {
                ++j1;
            }
            if (st != dec->cache_mom_origin) {
                shift_cache_moment_origin(dec, st);
            }
            run_fused_slice(j0, j1 - j0);
            j0 = j1;
        }
        return;
    }
}

[[nodiscard]] inline uint32_t eval_repair_coeff_fast(const M2Decoder* dec,
                                                     uint32_t fr,
                                                     const uint32_t a_coef[6],
                                                     uint64_t seq) noexcept {
    const auto& tbl = *dec->gf16_tbl;
    const uint32_t exp_idx = mod65535_u32(fr * mod65535_u64(seq));
    uint32_t coeff = static_cast<uint32_t>(tbl.exp_table[exp_idx]) ^ a_coef[0];
    const uint16_t y_s = static_cast<uint16_t>(seq & static_cast<uint64_t>(dec->r4.w - 1u));
    if (y_s != 0u) {
        const uint32_t ly = tbl.log_table[y_s];
        uint32_t lyp = ly;
        for (uint32_t i = 1u; i < dec->m_mom; ++i) {
            const uint16_t a0 = static_cast<uint16_t>(a_coef[i]);
            const uint16_t a1 = static_cast<uint16_t>(a_coef[i] >> 16u);
            const uint16_t lo = (a0 == 0u) ? uint16_t{0u} : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a0]) + lyp];
            const uint16_t hi = (a1 == 0u) ? uint16_t{0u} : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a1]) + lyp];
            coeff ^= serval::gf32_pack(lo, hi);
            lyp += ly;
            if (lyp >= 65535u) lyp -= 65535u;
        }
    }
    return coeff;
}

// Helper: invoke `fn(s)` for every seq `s` in `[lo, hi)` whose bit is set in `bits_arr`.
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

// Isolated NOINLINE paired-patch executor keeping every m2_dec frame <= 2 KiB across -O2/-O3:
// uses compact 256 B index arrays (pair_r/pair_a/single_code) without mutating rem_seqs/add_seqs,
// chunks pairs in <= 32-pair batches, and unions folded/unfolded/single staging arrays.
SERVAL_NOINLINE void apply_paired_cache_patch_exec(M2Decoder* dec,
                                                    uint64_t q_r,
                                                    const uint64_t* rem_seqs,
                                                    uint32_t rem_cnt,
                                                    const uint64_t* add_seqs,
                                                    uint32_t add_cnt) noexcept {
    const size_t S = dec->coded_bytes;
    const uint32_t L_p = dec->r4.L;
    const uint32_t A_p = dec->r4.A;
    const uint32_t w_mask_p = dec->r4.w - 1u;
    const uint64_t w64 = static_cast<uint64_t>(dec->r4.w);
    const uint32_t b_q_p = r4_bank_base_freq(dec->r4, q_r);
    const auto& tbl_p = *dec->gf16_tbl;
    uint8_t* const mom_base = dec->cache_data + static_cast<size_t>(L_p) * m2_cache_stride(S);

    // Compact index-only pair/single lists (256 B total, zero ctz scans, overflow-safe, sorted order).
    uint8_t pair_r[64];
    uint8_t pair_a[64];
    uint8_t single_code[128];  // bit 7 == 0 -> rem_seqs[idx], bit 7 == 1 -> add_seqs[idx]
    uint32_t pair_n = 0u;
    uint32_t single_n = 0u;
    uint32_t ri = 0u;
    uint32_t ai = 0u;
    while (ri < rem_cnt && ai < add_cnt) {
        const uint64_t sr = rem_seqs[ri];
        const uint64_t sa = add_seqs[ai];
        if (sa >= sr) {
            const uint64_t delta = sa - sr;
            if (delta == w64) {
                pair_r[pair_n] = static_cast<uint8_t>(ri);
                pair_a[pair_n] = static_cast<uint8_t>(ai);
                ++pair_n;
                ++ri;
                ++ai;
            } else if (delta > w64) {
                single_code[single_n++] = static_cast<uint8_t>(ri);
                ++ri;
            } else {
                single_code[single_n++] = static_cast<uint8_t>(ai | 0x80u);
                ++ai;
            }
        } else {
            single_code[single_n++] = static_cast<uint8_t>(ai | 0x80u);
            ++ai;
        }
    }
    while (ri < rem_cnt) {
        single_code[single_n++] = static_cast<uint8_t>(ri++);
    }
    while (ai < add_cnt) {
        single_code[single_n++] = static_cast<uint8_t>((ai++) | 0x80u);
    }

    // Shared <= 1024 B staging union for 32-pair folded/unfolded batches and 64-single chunks.
    // Separated from rem_seqs/add_seqs frame so every m2_dec function stays strictly <= 2048 B stack.
    union {
        struct {
            const uint8_t* srcs[64];
            uint16_t c16[64];
            uint8_t as[64];
            uint8_t ks[64];
            uint8_t z8[64];
        } f;
        struct {
            const uint8_t* srcs_a[32];
            const uint8_t* srcs_b[32];
            uint16_t c16_a[32];
            uint16_t c16_b[32];
            uint8_t bins_a[32];
            uint8_t bins_b[32];
            uint8_t z8[32];
        } u;
        struct {
            uint64_t seqs[64];
            const uint8_t* ptrs[64];
        } s;
    } stg;

    if (pair_n > 0u) {
        const uint32_t w_mod_L_p = dec->r4.w % L_p;
        const uint32_t b_q_w_p = mod65535_u32(b_q_p * (dec->r4.w % 65535u));
        uint32_t pi = 0u;
        while (pi < pair_n) {
            const uint64_t s0 = rem_seqs[pair_r[pi]];
            const uint16_t st = (dec->r4.w >= 256u)
                                    ? static_cast<uint16_t>((s0 & static_cast<uint64_t>(w_mask_p)) & 0xFF00u)
                                    : 0u;
            uint32_t pj = pi + 1u;
            if (dec->r4.w >= 256u) {
                while (pj < pair_n && (pj - pi) < 32u &&
                       static_cast<uint16_t>((rem_seqs[pair_r[pj]] & static_cast<uint64_t>(w_mask_p)) & 0xFF00u) == st) {
                    ++pj;
                }
            } else {
                pj = (pair_n - pi > 32u) ? (pi + 32u) : pair_n;
            }
            if (st != dec->cache_mom_origin) {
                shift_cache_moment_origin(dec, st);
            }
            const uint32_t run_p = pj - pi;
            uint64_t prev_sa = s0;
            uint32_t bina = mod_r4_L(prev_sa, L_p);
            uint32_t exp_a = mod65535_u32(b_q_p * mod65535_u64(prev_sa));
            if (dec->cache_folded) {
                for (uint32_t t = 0u; t < run_p; ++t) {
                    const uint64_t sa = rem_seqs[pair_r[pi + t]];
                    const uint64_t sb = add_seqs[pair_a[pi + t]];
                    if (t > 0u) {
                        if (sa == prev_sa + 1u) {
                            if (++bina == L_p) bina = 0u;
                            exp_a += b_q_p;
                            if (exp_a >= 65535u) exp_a -= 65535u;
                        } else {
                            bina = mod_r4_L(sa, L_p);
                            exp_a = mod65535_u32(b_q_p * mod65535_u64(sa));
                        }
                        prev_sa = sa;
                    }
                    uint32_t binb = bina + w_mod_L_p;
                    if (binb >= L_p) binb -= L_p;
                    uint32_t exp_b = exp_a + b_q_w_p;
                    if (exp_b >= 65535u) exp_b -= 65535u;
                    const uint8_t z8 = static_cast<uint8_t>((sa & static_cast<uint64_t>(w_mask_p)) & 0xFFu);
                    stg.f.srcs[2u * t] = ring_slot_ptr(dec, ring_slot_fast(dec, sa));
                    stg.f.srcs[2u * t + 1u] = ring_slot_ptr(dec, ring_slot_fast(dec, sb));
                    stg.f.as[2u * t] = static_cast<uint8_t>(bina % A_p);
                    stg.f.ks[2u * t] = static_cast<uint8_t>(bina / A_p);
                    stg.f.as[2u * t + 1u] = static_cast<uint8_t>(binb % A_p);
                    stg.f.ks[2u * t + 1u] = static_cast<uint8_t>(binb / A_p);
                    stg.f.c16[2u * t] = tbl_p.exp_table[exp_a];
                    stg.f.c16[2u * t + 1u] = tbl_p.exp_table[exp_b];
                    stg.f.z8[2u * t] = z8;
                    stg.f.z8[2u * t + 1u] = z8;
                }
                dispatch_stream_m2_patch_folded_d5(dec->kt->isa, dec->cache_data, mom_base, dec->rho_pows,
                                                   stg.f.srcs, stg.f.as, stg.f.ks, stg.f.c16,
                                                   stg.f.z8, run_p, run_p * 2u, S, m2_cache_stride(S));
            } else {
                for (uint32_t t = 0u; t < run_p; ++t) {
                    const uint64_t sa = rem_seqs[pair_r[pi + t]];
                    const uint64_t sb = add_seqs[pair_a[pi + t]];
                    if (t > 0u) {
                        if (sa == prev_sa + 1u) {
                            if (++bina == L_p) bina = 0u;
                            exp_a += b_q_p;
                            if (exp_a >= 65535u) exp_a -= 65535u;
                        } else {
                            bina = mod_r4_L(sa, L_p);
                            exp_a = mod65535_u32(b_q_p * mod65535_u64(sa));
                        }
                        prev_sa = sa;
                    }
                    uint32_t binb = bina + w_mod_L_p;
                    if (binb >= L_p) binb -= L_p;
                    uint32_t exp_b = exp_a + b_q_w_p;
                    if (exp_b >= 65535u) exp_b -= 65535u;
                    stg.u.srcs_a[t] = ring_slot_ptr(dec, ring_slot_fast(dec, sa));
                    stg.u.srcs_b[t] = ring_slot_ptr(dec, ring_slot_fast(dec, sb));
                    stg.u.bins_a[t] = static_cast<uint8_t>(dec->cache_class_major ? ((bina % A_p) * 5u + (bina / A_p)) : bina);
                    stg.u.bins_b[t] = static_cast<uint8_t>(dec->cache_class_major ? ((binb % A_p) * 5u + (binb / A_p)) : binb);
                    stg.u.c16_a[t] = tbl_p.exp_table[exp_a];
                    stg.u.c16_b[t] = tbl_p.exp_table[exp_b];
                    stg.u.z8[t] = static_cast<uint8_t>((sa & static_cast<uint64_t>(w_mask_p)) & 0xFFu);
                }
                dispatch_stream_m2_patch_pair_unfolded(dec->kt->isa, dec->cache_data, mom_base,
                                                       stg.u.srcs_a, stg.u.srcs_b,
                                                       stg.u.bins_a, stg.u.bins_b,
                                                       stg.u.c16_a, stg.u.c16_b,
                                                       stg.u.z8, run_p, S, m2_cache_stride(S));
            }
            pi = pj;
        }
    }

    for (uint32_t si = 0u; si < single_n; si += 64u) {
        const uint32_t sn = (single_n - si > 64u) ? 64u : (single_n - si);
        for (uint32_t k = 0u; k < sn; ++k) {
            const uint8_t code = single_code[si + k];
            const uint64_t seq = ((code & 0x80u) != 0u) ? add_seqs[code & 0x7Fu] : rem_seqs[code];
            stg.s.seqs[k] = seq;
            stg.s.ptrs[k] = ring_slot_ptr(dec, ring_slot_fast(dec, seq));
        }
        cache_apply_patch_chunk(dec, q_r, stg.s.seqs, stg.s.ptrs, sn);
    }
}

SERVAL_NOINLINE void apply_paired_cache_patch(M2Decoder* dec,
                                               uint64_t q_r,
                                               uint64_t win_start,
                                               uint64_t win_end,
                                               uint32_t expected_add_needed,
                                               bool bits_valid) noexcept {
    const uint32_t bmask = dec->bit_mask;
    const uint32_t ring_cap = dec->ring_cap;

    uint64_t rem_seqs[64];
    uint64_t add_seqs[64];
    uint32_t rem_cnt = 0u;
    uint32_t add_cnt = 0u;

    auto rec_rem = [&](uint64_t s) noexcept {
        rem_seqs[rem_cnt++] = s;
        bit_clear(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
        --dec->cache_count;
        ++dec->stats.cache_patches;
    };
    if (dec->cache_lo < win_start) {
        const uint64_t rhi = (dec->cache_hi < win_start) ? dec->cache_hi : win_start;
        for_each_set_in_range(dec->cache_bits, bmask, dec->cache_lo, rhi, rec_rem);
    }
    if (dec->cache_hi > win_end) {
        const uint64_t rlo = (dec->cache_lo > win_end) ? dec->cache_lo : win_end;
        for_each_set_in_range(dec->cache_bits, bmask, rlo, dec->cache_hi, rec_rem);
    }

    auto rec_add = [&](uint64_t s) noexcept {
        add_seqs[add_cnt++] = s;
        bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
        ++dec->cache_count;
        ++dec->stats.cache_patches;
    };
    if (bits_valid) {
        const uint64_t scan_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
        // Fast path: scan right edge [max(win_start, cache_hi), scan_hi) first (~1 word).
        // When no mid-window recoveries/late sources occurred since the last repair
        // (add_cnt == expected_add_needed), skip scanning all O(W/64) interior cache words!
        const uint64_t right_lo = (win_start > dec->cache_hi) ? win_start : dec->cache_hi;
        if (right_lo < scan_hi) {
            for_each_set_in_range(dec->known_bits, bmask, right_lo, scan_hi, rec_add);
        }
        if (add_cnt < expected_add_needed) {
            const uint32_t tail_cnt = add_cnt;
            uint32_t rem_add = expected_add_needed - tail_cnt;
            if (rem_add > 64u - tail_cnt) {
                rem_add = 64u - tail_cnt;
            }
            if (tail_cnt > 0u) {
                std::memmove(add_seqs + rem_add, add_seqs, static_cast<size_t>(tail_cnt) * sizeof(uint64_t));
            }
            uint32_t pre_cnt = 0u;
            auto rec_pre = [&](uint64_t s) noexcept {
                add_seqs[pre_cnt++] = s;
                bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
                ++dec->cache_count;
                ++dec->stats.cache_patches;
            };
            const uint64_t pre_hi = (scan_hi < dec->cache_hi) ? scan_hi : dec->cache_hi;
            // 1. Left edge outside cache: [win_start, min(pre_hi, cache_lo))
            if (win_start < dec->cache_lo && win_start < pre_hi && pre_cnt < rem_add) {
                const uint64_t left_hi = (pre_hi < dec->cache_lo) ? pre_hi : dec->cache_lo;
                uint64_t cur = win_start;
                while (cur < left_hi && pre_cnt < rem_add) {
                    const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
                    const uint32_t wi = pos >> 6u;
                    const uint32_t lo_b = pos & 63u;
                    const uint64_t rem = left_hi - cur;
                    const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                              ? static_cast<uint32_t>(rem)
                                              : (64u - lo_b);
                    uint64_t add_w = (dec->known_bits[wi] & word_range_mask(lo_b, lo_b + take)) >> lo_b;
                    while (add_w != 0u && pre_cnt < rem_add) {
                        const uint32_t b = ctz64_baseline(add_w);
                        add_w &= (add_w - 1ULL);
                        rec_pre(cur + static_cast<uint64_t>(b));
                    }
                    cur += take;
                }
            }
            // 2. Interior overlap [max(win_start, cache_lo), pre_hi): 5-insn aligned scan!
            const uint64_t ov_lo = (win_start > dec->cache_lo) ? win_start : dec->cache_lo;
            if (ov_lo < pre_hi && pre_cnt < rem_add) {
                uint64_t cur = ov_lo;
                while (cur < pre_hi && pre_cnt < rem_add) {
                    const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
                    const uint32_t wi = pos >> 6u;
                    const uint32_t lo_b = pos & 63u;
                    const uint64_t rem = pre_hi - cur;
                    if (lo_b == 0u && rem >= 64ULL) {
                        uint64_t add_w = dec->known_bits[wi] & ~dec->cache_bits[wi];
                        if (SERVAL_UNLIKELY(add_w != 0u)) {
                            do {
                                const uint32_t b = ctz64_baseline(add_w);
                                add_w &= (add_w - 1ULL);
                                rec_pre(cur + static_cast<uint64_t>(b));
                            } while (add_w != 0u && pre_cnt < rem_add);
                        }
                        cur += 64u;
                    } else {
                        const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                                  ? static_cast<uint32_t>(rem)
                                                  : (64u - lo_b);
                        const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
                        uint64_t add_w = ((dec->known_bits[wi] & ~dec->cache_bits[wi]) & seg_mask) >> lo_b;
                        while (add_w != 0u && pre_cnt < rem_add) {
                            const uint32_t b = ctz64_baseline(add_w);
                            add_w &= (add_w - 1ULL);
                            rec_pre(cur + static_cast<uint64_t>(b));
                        }
                        cur += take;
                    }
                }
            }
            if (pre_cnt < rem_add && tail_cnt > 0u) {
                std::memmove(add_seqs + pre_cnt, add_seqs + rem_add, static_cast<size_t>(tail_cnt) * sizeof(uint64_t));
            }
            add_cnt = pre_cnt + tail_cnt;
        }
    } else {
        uint32_t rs = ring_slot_fast(dec, win_start);
        for (uint64_t s = win_start; s < win_end; ++s) {
            if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                const bool in_c = (s >= dec->cache_lo && s < dec->cache_hi &&
                                   bit_test(dec->cache_bits, static_cast<uint32_t>(s) & bmask));
                if (!in_c) rec_add(s);
            }
            if (++rs == ring_cap) rs = 0u;
        }
    }

    // Delegate pair/single classification and SIMD patching to isolated executor frame (<= 2 KiB stack).
    apply_paired_cache_patch_exec(dec, q_r, rem_seqs, rem_cnt, add_seqs, add_cnt);
    dec->cache_lo = win_start;
    dec->cache_hi = win_end;
}

// Isolated NOINLINE bank-transition rebuild (keeps frame < 4 KiB per m2_dec.hpp contract):
// diff-patches bank-independent moments M[0..m_mom-1] and rebuilds ONLY the L frequency bins.
SERVAL_NOINLINE void rebuild_cache_bank_transition(M2Decoder* dec,
                                                    uint64_t q_r,
                                                    uint64_t win_start,
                                                    uint64_t win_end,
                                                    bool bits_valid) noexcept {
    const size_t S = dec->coded_bytes;
    const uint32_t bmask = dec->bit_mask;
    const uint32_t ring_cap = dec->ring_cap;
    const uint32_t L = dec->r4.L;
    const uint32_t A = dec->r4.A;
    const uint32_t b_q = r4_bank_base_freq(dec->r4, q_r);
    const auto& tbl = *dec->gf16_tbl;
    const uint32_t step_exp = static_cast<uint32_t>((static_cast<uint64_t>(b_q) * L) % 65535ULL);
    const uint32_t step_ring = L % ring_cap;
    const uint64_t scan_hi = bits_valid ? ((win_end < dec->bit_hi) ? win_end : dec->bit_hi) : win_end;

    {
        uint64_t m_seqs[64];
        const uint8_t* m_ptrs[64];
        uint32_t m_cnt = 0u;
        auto flush_mom_diff = [&]() noexcept {
            if (m_cnt > 0u) {
                cache_patch_moments_only(dec, m_seqs, m_ptrs, m_cnt);
                m_cnt = 0u;
            }
        };
        auto push_mom_rem = [&](uint64_t s) noexcept {
            m_seqs[m_cnt] = s;
            m_ptrs[m_cnt] = ring_slot_ptr(dec, ring_slot_fast(dec, s));
            ++m_cnt;
            bit_clear(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
            --dec->cache_count;
            if (m_cnt == 64u) flush_mom_diff();
        };
        auto push_mom_add = [&](uint64_t s) noexcept {
            m_seqs[m_cnt] = s;
            m_ptrs[m_cnt] = ring_slot_ptr(dec, ring_slot_fast(dec, s));
            ++m_cnt;
            bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
            ++dec->cache_count;
            if (m_cnt == 64u) flush_mom_diff();
        };
        if (dec->cache_lo < win_start) {
            const uint64_t rhi = (dec->cache_hi < win_start) ? dec->cache_hi : win_start;
            for_each_set_in_range(dec->cache_bits, bmask, dec->cache_lo, rhi, push_mom_rem);
        }
        if (dec->cache_hi > win_end) {
            const uint64_t rlo = (dec->cache_lo > win_end) ? dec->cache_lo : win_end;
            for_each_set_in_range(dec->cache_bits, bmask, rlo, dec->cache_hi, push_mom_rem);
        }
        if (bits_valid) {
            uint64_t cur = win_start;
            while (cur < scan_hi) {
                const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
                const uint32_t wi = pos >> 6u;
                const uint32_t lo_b = pos & 63u;
                const uint64_t rem = scan_hi - cur;
                const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                          ? static_cast<uint32_t>(rem)
                                          : (64u - lo_b);
                const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
                const uint64_t k_w = dec->known_bits[wi] & seg_mask;
                if (k_w != 0u) {
                    uint64_t in_c_mask = 0u;
                    const uint64_t seg_hi = cur + take;
                    if (seg_hi > dec->cache_lo && cur < dec->cache_hi) {
                        const uint64_t o_lo = (cur > dec->cache_lo) ? cur : dec->cache_lo;
                        const uint64_t o_hi = (seg_hi < dec->cache_hi) ? seg_hi : dec->cache_hi;
                        const uint32_t ob0 = lo_b + static_cast<uint32_t>(o_lo - cur);
                        const uint32_t ob1 = lo_b + static_cast<uint32_t>(o_hi - cur);
                        in_c_mask = dec->cache_bits[wi] & word_range_mask(ob0, ob1);
                    }
                    uint64_t add_w = (k_w & ~in_c_mask) >> lo_b;
                    while (add_w != 0u) {
                        const uint32_t b = ctz64_baseline(add_w);
                        add_w &= (add_w - 1ULL);
                        push_mom_add(cur + static_cast<uint64_t>(b));
                    }
                }
                cur += take;
            }
        } else {
            uint32_t rs = ring_slot_fast(dec, win_start);
            for (uint64_t s = win_start; s < win_end; ++s) {
                if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                    const bool in_c = (s >= dec->cache_lo && s < dec->cache_hi &&
                                       bit_test(dec->cache_bits, static_cast<uint32_t>(s) & bmask));
                    if (!in_c) push_mom_add(s);
                }
                if (++rs == ring_cap) rs = 0u;
            }
        }
        flush_mom_diff();
    }

    // Rebuild ONLY the L frequency bins directly (1-write stream_dot_gf16_1dst, cap 65 covers W=16384/L=255).
    const auto dot_fn = resolve_stream_dot_gf16_1dst(dec->kt->isa);
    const uint32_t start_mod_L = mod_r4_L(win_start, L);
    for (uint32_t bin = 0u; bin < L; ++bin) {
        const uint32_t off = (bin >= start_mod_L) ? (bin - start_mod_L) : (bin + L - start_mod_L);
        const uint32_t dst_slot = dec->cache_class_major ? ((bin % A) * 5u + (bin / A)) : bin;
        uint8_t* const b_dst = cache_slot_ptr(dec->cache_data, dst_slot, m2_cache_stride(S));
        if (scan_hi <= win_start || static_cast<uint64_t>(off) >= scan_hi - win_start) {
            std::memset(b_dst, 0, S);
            continue;
        }
        uint64_t s = win_start + static_cast<uint64_t>(off);
        uint32_t rs = ring_slot_fast(dec, s);
        uint32_t exp_idx = mod65535_u32(b_q * mod65535_u64(s));
        const uint8_t* b_srcs[65];
        uint16_t b_c16[65];
        uint32_t b_cnt = 0u;
        bool b_accum = false;
        while (s < scan_hi) {
            const bool present = bits_valid
                                     ? bit_test(dec->known_bits, static_cast<uint32_t>(s) & bmask)
                                     : (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s);
            if (present) {
                b_srcs[b_cnt] = ring_slot_ptr(dec, rs);
                b_c16[b_cnt] = tbl.exp_table[exp_idx];
                ++b_cnt;
                if (b_cnt == 65u) {
                    dot_fn(b_dst, b_srcs, b_c16, b_cnt, S, b_accum);
                    b_accum = true;
                    b_cnt = 0u;
                }
            }
            if (scan_hi - s <= static_cast<uint64_t>(L)) {
                break;
            }
            s += L;
            rs += step_ring;
            if (rs >= ring_cap) rs -= ring_cap;
            exp_idx += step_exp;
            if (exp_idx >= 65535u) exp_idx -= 65535u;
        }
        if (b_cnt > 0u) {
            dot_fn(b_dst, b_srcs, b_c16, b_cnt, S, b_accum);
        } else if (!b_accum) {
            std::memset(b_dst, 0, S);
        }
    }
    if (dec->cache_folded) {
        dec->cache_folded = false;
        set_cache_folded_mode(dec, true);
    }
    dec->cache_q = q_r;
    dec->cache_lo = win_start;
    dec->cache_hi = win_end;
    ++dec->stats.cache_rebuilds;
}

// Isolated NOINLINE cold-start / jump full cache rebuild (keeps frame < 4 KiB per m2_dec.hpp contract).
SERVAL_NOINLINE void rebuild_cache_full(M2Decoder* dec,
                                         uint64_t q_r,
                                         uint64_t win_start,
                                         uint64_t win_end,
                                         bool bits_valid) noexcept {
    const size_t S = dec->coded_bytes;
    const uint32_t bmask = dec->bit_mask;
    const uint32_t ring_cap = dec->ring_cap;
    const uint32_t L = dec->r4.L;
    const uint32_t m_mom = dec->m_mom;
    const uint32_t w_mask = dec->r4.w - 1u;
    const uint32_t b_q = r4_bank_base_freq(dec->r4, q_r);
    const auto& tbl = *dec->gf16_tbl;
    const uint64_t scan_hi = bits_valid ? ((win_end < dec->bit_hi) ? win_end : dec->bit_hi) : win_end;

    std::memset(dec->cache_bits, 0, static_cast<size_t>(dec->bit_words) * sizeof(uint64_t));

    uint32_t cnt = 0u;
    {
        const auto rebuild_chunk_fn = resolve_stream_m2_rebuild_chunk(dec->kt->isa);
        std::memset(dec->cache_data, 0, static_cast<size_t>(L + m_mom) * m2_cache_stride(S));
        dec->cache_mom_origin = 0u;
        uint8_t* const mom_base = dec->cache_data + static_cast<size_t>(L) * m2_cache_stride(S);

        const uint8_t* r_ptrs[64];
        uint8_t r_bins[64];
        uint16_t r_c16[64];
        uint8_t r_z8[64];
        uint32_t r_cnt = 0u;
        uint16_t cur_stripe = 0u;
        bool have_stripe = false;

        auto flush_linear = [&]() noexcept {
            if (r_cnt == 0u) return;
            if (cur_stripe != dec->cache_mom_origin) {
                shift_cache_moment_origin(dec, cur_stripe);
            }
            rebuild_chunk_fn(dec->cache_data, mom_base, m_mom,
                             r_ptrs, r_bins, r_c16, r_z8, r_cnt, S, m2_cache_stride(S));
            r_cnt = 0u;
        };

        const uint32_t A_lin = dec->r4.A;
        uint32_t bin_r = mod_r4_L(win_start, L);
        uint32_t bin_a = dec->cache_class_major ? (bin_r % A_lin) : 0u;
        uint32_t bin_k = dec->cache_class_major ? (bin_r / A_lin) : 0u;
        uint32_t exp_idx = mod65535_u32(b_q * mod65535_u64(win_start));
        uint32_t rs = ring_slot_fast(dec, win_start);
        uint64_t prev_s = win_start;

        auto push_linear = [&](uint64_t s) noexcept {
            const uint64_t step = s - prev_s;
            prev_s = s;
            if (step == 1u) {
                if (++rs == ring_cap) rs = 0u;
                if (++bin_r == L) bin_r = 0u;
                if (dec->cache_class_major) {
                    if (++bin_a == A_lin) {
                        bin_a = 0u;
                        if (++bin_k == 5u) bin_k = 0u;
                    }
                }
                exp_idx += b_q;
                if (exp_idx >= 65535u) exp_idx -= 65535u;
            } else if (step > 0u) {
                rs = (step < ring_cap)
                         ? ((rs + static_cast<uint32_t>(step)) >= ring_cap
                                ? (rs + static_cast<uint32_t>(step) - ring_cap)
                                : (rs + static_cast<uint32_t>(step)))
                         : ring_slot_fast(dec, s);
                bin_r = mod_r4_L(s, L);
                if (dec->cache_class_major) {
                    bin_a = bin_r % A_lin;
                    bin_k = bin_r / A_lin;
                }
                exp_idx = mod65535_u32(b_q * mod65535_u64(s));
            }
            const uint16_t y_s = static_cast<uint16_t>(s & static_cast<uint64_t>(w_mask));
            const uint16_t st = (dec->r4.w >= 256u) ? static_cast<uint16_t>(y_s & 0xFF00u) : 0u;
            if (have_stripe && st != cur_stripe) {
                flush_linear();
            }
            cur_stripe = st;
            have_stripe = true;

            r_ptrs[r_cnt] = ring_slot_ptr(dec, rs);
            r_bins[r_cnt] = static_cast<uint8_t>(dec->cache_class_major ? (bin_a * 5u + bin_k) : bin_r);
            r_c16[r_cnt] = tbl.exp_table[exp_idx];
            r_z8[r_cnt] = static_cast<uint8_t>(y_s & 0xFFu);
            ++r_cnt;
            bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
            ++cnt;
            if (r_cnt == 64u) flush_linear();
        };

        if (bits_valid) {
            for_each_set_in_range(dec->known_bits, bmask, win_start, scan_hi, push_linear);
        } else {
            uint32_t rs_chk = rs;
            for (uint64_t s = win_start; s < scan_hi; ++s) {
                if (dec->ring_tags[rs_chk].valid != 0u && dec->ring_tags[rs_chk].seq == s) {
                    push_linear(s);
                }
                if (++rs_chk == ring_cap) rs_chk = 0u;
            }
        }
        flush_linear();
        if (dec->cache_folded) {
            dec->cache_folded = false;
            set_cache_folded_mode(dec, true);
        }
    }

    dec->cache_valid = true;
    dec->cache_q = q_r;
    dec->cache_lo = win_start;
    dec->cache_hi = win_end;
    dec->cache_count = cnt;
    ++dec->stats.cache_rebuilds;
}

SERVAL_NOINLINE void compute_known_window_sum(M2Decoder* dec,
                              uint64_t repair_ord,
                              uint64_t win_start,
                              uint64_t win_end,
                              uint32_t fr,
                              const uint32_t a_coef[6],
                              uint32_t known_in_win,
                              uint32_t add_needed,
                              uint32_t overlap_present,
                              bool can_diff,
                              bool bits_valid,
                              uint8_t* out_known_sum) noexcept {
    if (known_in_win == 0u) {
        std::memset(out_known_sum, 0, dec->coded_bytes);
        return;
    }

    const uint64_t q_r = div_r4_L(repair_ord, dec->r4.L);
    // Freeze primary cache ONLY when a repair moves strictly backward relative to the valid cache
    // itself (never freeze on forward repairs merely because reordered sources pushed high_end ahead!).
    const bool freeze_cache = dec->cache_valid && (win_end < dec->cache_hi) && (q_r <= dec->cache_q);
    const uint32_t remove_needed = dec->cache_valid ? (dec->cache_count - overlap_present) : 0u;
    const uint32_t diff_ops = add_needed + remove_needed;
    const size_t S = dec->coded_bytes;
    const uint32_t bmask = dec->bit_mask;
    const uint32_t ring_cap = dec->ring_cap;

    // Helper: check if all cached items outside [win_start, win_end) are still intact in ring!
    auto check_all_removable_in_ring = [&]() noexcept -> bool {
        bool ok = true;
        auto chk_range = [&](uint64_t rlo, uint64_t rhi) noexcept {
            if (rlo >= rhi || !ok) return;
            for_each_set_in_range(dec->cache_bits, bmask, rlo, rhi, [&](uint64_t s) noexcept {
                if (!ok) return;
                uint32_t rslot = 0u;
                if (!ring_has_seq(dec, s, rslot)) {
                    ok = false;
                }
            });
        };
        if (dec->cache_lo < win_start) {
            chk_range(dec->cache_lo, (dec->cache_hi < win_start) ? dec->cache_hi : win_start);
        }
        if (ok && dec->cache_hi > win_end) {
            chk_range((dec->cache_lo > win_end) ? dec->cache_lo : win_end, dec->cache_hi);
        }
        return ok;
    };

    if (freeze_cache) {
        if (can_diff && diff_ops < known_in_win && check_all_removable_in_ring()) {
            evaluate_cache_for_repair(dec, dec->cache_data, repair_ord, a_coef, out_known_sum);
            const uint8_t* diff_ptrs[32];
            uint32_t diff_c32[32];
            uint32_t dcnt = 0u;
            auto push_diff = [&](uint64_t s) noexcept {
                const uint32_t rslot = ring_slot_fast(dec, s);
                diff_ptrs[dcnt] = ring_slot_ptr(dec, rslot);
                diff_c32[dcnt] = eval_repair_coeff_fast(dec, fr, a_coef, s);
                ++dcnt;
                ++dec->stats.cache_patches;
                if (dcnt == 32u) {
                    batch_matmul_gf32_1dst(*dec->kt, out_known_sum, diff_ptrs, dcnt, diff_c32,
                                           S, /*accumulate=*/true);
                    dcnt = 0u;
                }
            };
            // 1. Removals in [cache_lo, cache_hi) \ [win_start, win_end)
            if (dec->cache_lo < win_start) {
                const uint64_t rhi = (dec->cache_hi < win_start) ? dec->cache_hi : win_start;
                for_each_set_in_range(dec->cache_bits, bmask, dec->cache_lo, rhi, push_diff);
            }
            if (dec->cache_hi > win_end) {
                const uint64_t rlo = (dec->cache_lo > win_end) ? dec->cache_lo : win_end;
                for_each_set_in_range(dec->cache_bits, bmask, rlo, dec->cache_hi, push_diff);
            }
            // 2. Additions: known in [win_start, win_end) not in cache
            if (bits_valid) {
                const uint64_t scan_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
                uint64_t cur = win_start;
                while (cur < scan_hi) {
                    const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
                    const uint32_t wi = pos >> 6u;
                    const uint32_t lo_b = pos & 63u;
                    const uint64_t rem = scan_hi - cur;
                    const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                              ? static_cast<uint32_t>(rem)
                                              : (64u - lo_b);
                    const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
                    uint64_t k_w = dec->known_bits[wi] & seg_mask;
                    if (k_w != 0u) {
                        uint64_t in_c_mask = 0u;
                        const uint64_t seg_hi = cur + take;
                        if (seg_hi > dec->cache_lo && cur < dec->cache_hi) {
                            const uint64_t o_lo = (cur > dec->cache_lo) ? cur : dec->cache_lo;
                            const uint64_t o_hi = (seg_hi < dec->cache_hi) ? seg_hi : dec->cache_hi;
                            const uint32_t ob0 = lo_b + static_cast<uint32_t>(o_lo - cur);
                            const uint32_t ob1 = lo_b + static_cast<uint32_t>(o_hi - cur);
                            in_c_mask = dec->cache_bits[wi] & word_range_mask(ob0, ob1);
                        }
                        uint64_t add_w = (k_w & ~in_c_mask) >> lo_b;
                        while (add_w != 0u) {
                            const uint32_t b = ctz64_baseline(add_w);
                            add_w &= (add_w - 1ULL);
                            push_diff(cur + static_cast<uint64_t>(b));
                        }
                    }
                    cur += take;
                }
            } else {
                uint32_t rs = ring_slot_fast(dec, win_start);
                for (uint64_t s = win_start; s < win_end; ++s) {
                    if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                        const bool in_c = (s >= dec->cache_lo && s < dec->cache_hi &&
                                           bit_test(dec->cache_bits, static_cast<uint32_t>(s) & bmask));
                        if (!in_c) push_diff(s);
                    }
                    if (++rs == ring_cap) rs = 0u;
                }
            }
            if (dcnt > 0u) {
                batch_matmul_gf32_1dst(*dec->kt, out_known_sum, diff_ptrs, dcnt, diff_c32,
                                       S, /*accumulate=*/true);
            }
            return;
        }

        // Direct backward fallback without mutating primary cache (0 shadow_data RAM!).
        const uint8_t* src_ptrs[32];
        uint32_t c32[32];
        uint32_t cnt = 0u;
        bool accum = false;
        auto push_direct = [&](uint64_t s, uint32_t rs) noexcept {
            src_ptrs[cnt] = ring_slot_ptr(dec, rs);
            c32[cnt] = eval_repair_coeff_fast(dec, fr, a_coef, s);
            ++cnt;
            if (cnt == 32u) {
                batch_matmul_gf32_1dst(*dec->kt, out_known_sum, src_ptrs, cnt, c32, S, accum);
                accum = true;
                cnt = 0u;
            }
        };
        if (bits_valid) {
            const uint64_t scan_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
            for_each_set_in_range(dec->known_bits, bmask, win_start, scan_hi, [&](uint64_t s) noexcept {
                push_direct(s, ring_slot_fast(dec, s));
            });
        } else {
            uint32_t rs = ring_slot_fast(dec, win_start);
            for (uint64_t s = win_start; s < win_end; ++s) {
                if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                    push_direct(s, rs);
                }
                if (++rs == ring_cap) rs = 0u;
            }
        }
        if (cnt > 0u) {
            batch_matmul_gf32_1dst(*dec->kt, out_known_sum, src_ptrs, cnt, c32, S, accum);
        }
        ++dec->stats.cache_rebuilds;
        return;
    }

    // Forward / same-endpoint update onto primary cache (word-level bitset diff, 0 W-loop divqs!).
    if (can_diff && diff_ops < known_in_win && check_all_removable_in_ring()) {
        // Adaptive hysteresis switch between unfolded class-major [a*5+k] and folded [a*5+h] (0.6 us in-place!).
        if (dec->cache_class_major) {
            const uint32_t clamped_d = (diff_ops < 255u) ? diff_ops : 255u;
            if (dec->ema_diff_x8 == 0xFFFFu) {
                dec->ema_diff_x8 = static_cast<uint16_t>(clamped_d * 8u);
            } else {
                dec->ema_diff_x8 = static_cast<uint16_t>((static_cast<uint32_t>(dec->ema_diff_x8) * 7u + clamped_d * 8u) >> 3u);
            }
            const uint32_t fold_thresh_x8 = (dec->r4.A * 72u) / 17u;
            const uint32_t unfold_thresh_x8 = (dec->r4.A * 104u) / 17u;
            if (!dec->cache_folded && dec->ema_diff_x8 <= fold_thresh_x8) {
                set_cache_folded_mode(dec, true);
            } else if (dec->cache_folded && dec->ema_diff_x8 >= unfold_thresh_x8) {
                set_cache_folded_mode(dec, false);
            }
        }
        if (dec->m_mom == 4u &&
            remove_needed <= 64u && add_needed <= 64u &&
            remove_needed > 0u && add_needed > 0u) {
            apply_paired_cache_patch(dec, q_r, win_start, win_end, add_needed, bits_valid);
            evaluate_cache_for_repair(dec, dec->cache_data, repair_ord, a_coef, out_known_sum);
            return;
        }
        uint64_t p_seqs[64];
        const uint8_t* p_ptrs[64];
        uint32_t p_cnt = 0u;
        auto flush_patch = [&]() noexcept {
            if (p_cnt > 0u) {
                cache_apply_patch_chunk(dec, q_r, p_seqs, p_ptrs, p_cnt);
                p_cnt = 0u;
            }
        };
        auto push_rem = [&](uint64_t s) noexcept {
            const uint32_t rs = ring_slot_fast(dec, s);
            p_seqs[p_cnt] = s;
            p_ptrs[p_cnt] = ring_slot_ptr(dec, rs);
            ++p_cnt;
            bit_clear(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
            --dec->cache_count;
            ++dec->stats.cache_patches;
            if (p_cnt == 64u) flush_patch();
        };
        auto push_add = [&](uint64_t s) noexcept {
            const uint32_t rs = ring_slot_fast(dec, s);
            p_seqs[p_cnt] = s;
            p_ptrs[p_cnt] = ring_slot_ptr(dec, rs);
            ++p_cnt;
            bit_set(dec->cache_bits, static_cast<uint32_t>(s) & bmask);
            ++dec->cache_count;
            ++dec->stats.cache_patches;
            if (p_cnt == 64u) flush_patch();
        };

        // 1. Removals MUST run before setting new cache_bits so wrapped indices don't collide!
        if (dec->cache_lo < win_start) {
            const uint64_t rhi = (dec->cache_hi < win_start) ? dec->cache_hi : win_start;
            for_each_set_in_range(dec->cache_bits, bmask, dec->cache_lo, rhi, push_rem);
        }
        if (dec->cache_hi > win_end) {
            const uint64_t rlo = (dec->cache_lo > win_end) ? dec->cache_lo : win_end;
            for_each_set_in_range(dec->cache_bits, bmask, rlo, dec->cache_hi, push_rem);
        }

        // 2. Additions via bitset diff!
        if (bits_valid) {
            const uint64_t scan_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
            uint64_t cur = win_start;
            while (cur < scan_hi) {
                const uint32_t pos = static_cast<uint32_t>(cur) & bmask;
                const uint32_t wi = pos >> 6u;
                const uint32_t lo_b = pos & 63u;
                const uint64_t rem = scan_hi - cur;
                const uint32_t take = (rem < static_cast<uint64_t>(64u - lo_b))
                                          ? static_cast<uint32_t>(rem)
                                          : (64u - lo_b);
                const uint64_t seg_mask = word_range_mask(lo_b, lo_b + take);
                uint64_t k_w = dec->known_bits[wi] & seg_mask;
                if (k_w != 0u) {
                    uint64_t in_c_mask = 0u;
                    const uint64_t seg_hi = cur + take;
                    if (seg_hi > dec->cache_lo && cur < dec->cache_hi) {
                        const uint64_t o_lo = (cur > dec->cache_lo) ? cur : dec->cache_lo;
                        const uint64_t o_hi = (seg_hi < dec->cache_hi) ? seg_hi : dec->cache_hi;
                        const uint32_t ob0 = lo_b + static_cast<uint32_t>(o_lo - cur);
                        const uint32_t ob1 = lo_b + static_cast<uint32_t>(o_hi - cur);
                        in_c_mask = dec->cache_bits[wi] & word_range_mask(ob0, ob1);
                    }
                    uint64_t add_w = (k_w & ~in_c_mask) >> lo_b;
                    while (add_w != 0u) {
                        const uint32_t b = ctz64_baseline(add_w);
                        add_w &= (add_w - 1ULL);
                        push_add(cur + static_cast<uint64_t>(b));
                    }
                }
                cur += take;
            }
        } else {
            uint32_t rs = ring_slot_fast(dec, win_start);
            for (uint64_t s = win_start; s < win_end; ++s) {
                if (dec->ring_tags[rs].valid != 0u && dec->ring_tags[rs].seq == s) {
                    const bool in_c = (s >= dec->cache_lo && s < dec->cache_hi &&
                                       bit_test(dec->cache_bits, static_cast<uint32_t>(s) & bmask));
                    if (!in_c) push_add(s);
                }
                if (++rs == ring_cap) rs = 0u;
            }
        }
        flush_patch();
        dec->cache_lo = win_start;
        dec->cache_hi = win_end;
        evaluate_cache_for_repair(dec, dec->cache_data, repair_ord, a_coef, out_known_sum);
        return;
    }

    // Fast Bank-Transition Rebuild (q_r != cache_q): moments M[0..m_mom-1] are bank-independent!
    if (!can_diff && dec->cache_valid && diff_ops < known_in_win && check_all_removable_in_ring()) {
        rebuild_cache_bank_transition(dec, q_r, win_start, win_end, bits_valid);
        evaluate_cache_for_repair(dec, dec->cache_data, repair_ord, a_coef, out_known_sum);
        return;
    }

    // Cold-start / jump Full Rebuild of primary cache for [win_start, win_end) on bank q_r!
    rebuild_cache_full(dec, q_r, win_start, win_end, bits_valid);
    evaluate_cache_for_repair(dec, dec->cache_data, repair_ord, a_coef, out_known_sum);
}

// ============================================================================
// Core Bitset-Driven Transactional Equation Insertion into Rectangular Full-RREF
// ============================================================================

[[nodiscard]] SERVAL_NOINLINE bool prevalidate_insert_varlen_framing(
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
                    batch_matmul_gf32_1src(*dec->kt, u_ptrs, u_cnt, src_rhs, u_facs, S, true);
                }
                return;
            }
            if (dec->piv_meta[up].free_nnz != 1u) continue;
            u_ptrs[u_cnt] = rhs_slot_ptr(dec, up);
            u_facs[u_cnt] = rref_row_ptr(dec, up)[var_col];
            if (++u_cnt == 64u) {
                batch_matmul_gf32_1src(*dec->kt, u_ptrs, u_cnt, src_rhs, u_facs, S, true);
                u_cnt = 0u;
            }
        }
    }
    if (u_cnt > 0u) {
        batch_matmul_gf32_1src(*dec->kt, u_ptrs, u_cnt, src_rhs, u_facs, S, true);
    }
}

[[nodiscard]] SERVAL_NOINLINE bool prevalidate_insert_varlen_framing(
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
        fast_scale_gf32(*dec->kt, norm_rhs, in_rhs, inv_piv, S);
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
            batch_matmul_gf32_1src(*dec->kt, det_ptrs, det_cnt, in_rhs, det_facs, S, /*accumulate=*/true);
            for (uint32_t di = 0u; di < det_cnt; ++di) {
                if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, det_ptrs[di]))) {
                    batch_matmul_gf32_1src(*dec->kt, det_ptrs, det_cnt, in_rhs, det_facs, S, /*accumulate=*/true);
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
                fast_scale_gf32(*dec->kt, norm_rhs, in_rhs, inv_piv, S);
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
            batch_matmul_gf32_1dst(*dec->kt, cand_rhs, &norm_src, 1u, &fac, S,
                                   /*accumulate=*/true);
            if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, cand_rhs))) {
                return false;
            }
        }
    }
    return true;
}

SERVAL_NOINLINE void reduce_work_row_with_panel(M2Decoder* dec,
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
                    batch_matmul_gf32_1dst(*dec->kt, in_rhs, down_ptrs, piv_cnt,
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
                batch_matmul_gf32_1dst(*dec->kt, in_rhs, down_ptrs, piv_cnt,
                                       down_c32, S, /*accumulate=*/true);
                piv_cnt = 0u;
            }
        }
    }
    if (piv_cnt > 0u) {
        batch_matmul_gf32_1dst(*dec->kt, in_rhs, down_ptrs, piv_cnt, down_c32, S,
                               /*accumulate=*/true);
    }
}

[[nodiscard]] serval_status_t insert_reduced_equation_tx(M2Decoder* dec,
                                                         const uint32_t* in_row,
                                                         const uint64_t* in_mask,
                                                         uint8_t* in_rhs,
                                                         bool already_reduced,
                                                         bool already_validated = false) noexcept {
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
                        batch_matmul_gf32_1dst(*dec->kt, in_rhs, down_stg.ptrs, piv_cnt,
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
                batch_matmul_gf32_1dst(*dec->kt, in_rhs, down_stg.ptrs, piv_cnt, down_stg.c32, S,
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
                fast_scale_gf32(*dec->kt, norm_rhs, in_rhs, inv_piv, S);
            }
            uint8_t* const rec_pv = scratch_slot_ptr(dec, 0u);
            std::memcpy(rec_pv, rhs_slot_ptr(dec, p_match), S);
            const uint8_t* norm_src = norm_rhs;
            batch_matmul_gf32_1dst(*dec->kt, rec_pv, &norm_src, 1u, &match_fac, S,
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
        fast_scale_gf32(*dec->kt, norm_rhs, in_rhs, inv_piv, S);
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

    const bool direct_scale_to_slot = (!rhs_already_scaled && nnz_free > 1u);
    if (direct_scale_to_slot) {
        uint8_t* const slot_rhs = rhs_slot_ptr(dec, p_slot);
        fast_scale_gf32(*dec->kt, slot_rhs, in_rhs, inv_piv, S);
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
                            batch_matmul_gf32_1src(*dec->kt, up_ptrs, up_cnt, in_rhs, up_c32, S, /*accumulate=*/true);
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
            batch_matmul_gf32_1src(*dec->kt, up_ptrs, up_cnt, in_rhs, up_c32, S, /*accumulate=*/true);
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

SERVAL_NOINLINE void cancel_known_cauchy_window(M2Decoder* dec,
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
            batch_matmul_gf32_1dst(*dec->kt, in_rhs, ptrs, cnt, coeffs, S, /*accumulate=*/true);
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

uint32_t project_expired_below(M2Decoder* dec, uint64_t expire_floor) noexcept;

[[nodiscard]] SERVAL_NOINLINE bool validate_reduced_candidates_framing(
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
        fast_scale_gf32(*dec->kt, norm_rhs, red_rhs, inv_piv, S);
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
                    fast_scale_gf32(*dec->kt, norm_rhs, red_rhs, inv_piv, S);
                    norm_ready = true;
                }
                std::memcpy(cand_rhs, rhs_slot_ptr(dec, p), S);
                const uint8_t* norm_src = norm_rhs;
                batch_matmul_gf32_1dst(*dec->kt, cand_rhs, &norm_src, 1u, &fac, S,
                                       /*accumulate=*/true);
                if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, cand_rhs))) {
                    return false;
                }
            }
        }
    }
    return true;
}

[[nodiscard]] SERVAL_NOINLINE serval_status_t prevalidate_repair_before_expiry(
    M2Decoder* dec,
    bool is_cauchy,
    uint32_t cauchy_k,
    uint32_t fr,
    const uint32_t (&a_coef)[6],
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
            if (coeff == 0u) {
                continue;
            }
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
        const uint32_t m_mom = dec->m_mom;
        const uint32_t w_mask = dec->r4.w - 1u;
        uint32_t a_lo_log[6];
        uint32_t a_hi_log[6];
        bool a_lo_nz[6];
        bool a_hi_nz[6];
        for (uint32_t i = 0u; i < m_mom; ++i) {
            const uint16_t lo = serval::gf32_lo16(a_coef[i]);
            const uint16_t hi = serval::gf32_hi16(a_coef[i]);
            a_lo_nz[i] = (lo != 0u);
            a_hi_nz[i] = (hi != 0u);
            a_lo_log[i] = lo != 0u ? tbl.log_table[lo] : 0u;
            a_hi_log[i] = hi != 0u ? tbl.log_table[hi] : 0u;
        }
        for (uint32_t k = 0u; k < total_unknowns; ++k) {
            const uint32_t mp = miss_packed[k];
            const uint64_t s = win_start + static_cast<uint64_t>(mp & 0xFFFFu);
            const uint16_t ev = static_cast<uint16_t>(mp >> 16u);
            const uint32_t exp_idx = mod65535_u32(fr * mod65535_u64(s));
            uint32_t coeff = static_cast<uint32_t>(tbl.exp_table[exp_idx]) ^ a_coef[0];
            const uint16_t y_s = static_cast<uint16_t>(s & static_cast<uint64_t>(w_mask));
            if (y_s != 0u) {
                const uint32_t ly = tbl.log_table[y_s];
                uint32_t lyp = ly;
                for (uint32_t i = 1u; i < m_mom; ++i) {
                    const uint16_t clo = a_lo_nz[i] ? tbl.exp_table[a_lo_log[i] + lyp] : uint16_t{0u};
                    const uint16_t chi = a_hi_nz[i] ? tbl.exp_table[a_hi_log[i] + lyp] : uint16_t{0u};
                    coeff ^= serval::gf32_pack(clo, chi);
                    lyp += ly;
                    if (lyp >= 65535u) lyp -= 65535u;
                }
            }
            if (coeff == 0u) {
                continue;
            }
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
                    batch_matmul_gf32_1dst(*dec->kt, chk_rhs, ptrs, piv_cnt, c32, S, /*accumulate=*/true);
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
            batch_matmul_gf32_1dst(*dec->kt, chk_rhs, ptrs, piv_cnt, c32, S, /*accumulate=*/true);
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
                fast_scale_gf32(*dec->kt, norm_rhs, chk_rhs,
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
    const uint64_t q_r = (!is_cauchy && dec->has_r4_profile)
                             ? (div_r4_L(repair_ord, dec->r4.L))
                             : 0u;
    const bool can_diff = (!is_cauchy && dec->has_r4_profile) && dec->cache_valid && (dec->cache_q == q_r);
    const uint32_t ring_cap = dec->ring_cap;
    const uint32_t v_max = dec->v_max;
    const uint64_t eff_high_end = (!dec->has_any_event || win_end > dec->high_end) ? win_end : dec->high_end;
    const uint64_t cand_expire_floor =
        (eff_high_end > static_cast<uint64_t>(ring_cap)) ? (eff_high_end - static_cast<uint64_t>(ring_cap)) : 0u;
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

    if (bits_valid) {
        // Ultra-fast 64-bit word scan over [win_start, min(win_end, bit_hi)):
        // aligned interior words inside [cache_lo, cache_hi) hit a 7-instruction
        // zero-SWAR fastpath when (k_w & c_w) == ~0ULL (~95% of words at W=4096..16384!).
        const uint64_t known_hi = (win_end < dec->bit_hi) ? win_end : dec->bit_hi;
        const bool c_valid = (!is_cauchy && dec->has_r4_profile) && dec->cache_valid;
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
                    const uint32_t a_cnt = (add_w == 0u) ? 0u : popcount64_baseline(add_w);
                    add_needed += a_cnt;
                    overlap_present += (k_cnt - a_cnt);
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
                if (seg_hi > c_lo && cur < c_hi) {
                    const uint64_t o_lo = (cur > c_lo) ? cur : c_lo;
                    const uint64_t o_hi = (seg_hi < c_hi) ? seg_hi : c_hi;
                    const uint32_t ob0 = lo_b + static_cast<uint32_t>(o_lo - cur);
                    const uint32_t ob1 = lo_b + static_cast<uint32_t>(o_hi - cur);
                    const uint64_t ov_w = k_w & dec->cache_bits[wi] & word_range_mask(ob0, ob1);
                    const uint32_t ov_cnt = (ov_w == k_w) ? k_cnt : popcount64_baseline(ov_w);
                    overlap_present += ov_cnt;
                    add_needed += (k_cnt - ov_cnt);
                } else {
                    add_needed += k_cnt;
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
                dec->def_active_mask |= (1ULL << q);
                ++dec->deferred_count;
                return SERVAL_STATUS_DEFERRED;
            }
        }
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }

    uint32_t a_coef[6]{};
    uint32_t fr = 0u;
    uint8_t* in_rhs = scratch_slot_ptr(dec, 0u);
    if (SERVAL_UNLIKELY(is_cauchy)) {
        std::memcpy(in_rhs, wire_data, dec->coded_bytes);
        if (known_in_win > 0u) {
            cancel_known_cauchy_window(dec, cauchy_k, win_start, win_end, bits_valid, in_rhs);
        }
    } else {
        r4_row_moments(dec->ref_shake128, dec->m_mom, dec->opts.code_seed,
                       dec->opts.session_epoch, repair_ord, a_coef);
        fr = r4_freq(dec->r4, repair_ord);
        if (known_in_win > 0u) {
            // Pure read-through memoization of committed ring state (safe even if this repair is
            // later rejected as INCONSISTENT_EQUATION — zero solver/ring/delivery mutation).
            compute_known_window_sum(dec, repair_ord, win_start, win_end, fr, a_coef,
                                     known_in_win, add_needed, overlap_present, can_diff,
                                     bits_valid, in_rhs);
            packet_xor(*dec->kt, in_rhs, wire_data, dec->coded_bytes);
        } else {
            std::memcpy(in_rhs, wire_data, dec->coded_bytes);
        }
    }

    if (total_unknowns == 0u) {
        if (is_all_zero_bytes(in_rhs, dec->coded_bytes)) {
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

    // S-20 & E-11: Evaluate and validate any independently determined single-erasure equation
    // BEFORE committing irreversible project_expired_below, even when existing active pivots are present!
    if (SERVAL_LIKELY(total_unknowns == 1u)) {
        const uint32_t mp = miss_packed[0];
        const uint64_t s = win_start + static_cast<uint64_t>(mp & 0xFFFFu);
        const uint16_t existing_v = static_cast<uint16_t>(mp >> 16u);
        const auto& tbl = *dec->gf16_tbl;
        uint32_t coeff = 0u;
        if (SERVAL_UNLIKELY(is_cauchy)) {
            coeff = cauchy_coeff_gf32(tbl, cauchy_k, s);
        } else {
            const uint32_t exp_idx = mod65535_u32(fr * mod65535_u64(s));
            coeff = static_cast<uint32_t>(tbl.exp_table[exp_idx]) ^ a_coef[0];
            const uint16_t y_s = static_cast<uint16_t>(s & static_cast<uint64_t>(dec->r4.w - 1u));
            if (y_s != 0u) {
                const uint32_t ly = tbl.log_table[y_s];
                uint32_t lyp = ly;
                for (uint32_t i = 1u; i < dec->m_mom; ++i) {
                    const uint16_t lo = serval::gf32_lo16(a_coef[i]);
                    const uint16_t hi = serval::gf32_hi16(a_coef[i]);
                    const uint16_t clo = (lo != 0u) ? tbl.exp_table[tbl.log_table[lo] + lyp] : uint16_t{0u};
                    const uint16_t chi = (hi != 0u) ? tbl.exp_table[tbl.log_table[hi] + lyp] : uint16_t{0u};
                    coeff ^= serval::gf32_pack(clo, chi);
                    lyp += ly;
                    if (lyp >= 65535u) lyp -= 65535u;
                }
            }
        }
        if (SERVAL_UNLIKELY(coeff == 0u)) {
            if (is_all_zero_bytes(in_rhs, dec->coded_bytes)) {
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

        const uint32_t inv_piv = serval::gf32_inv_log_with_tables(coeff, tbl);
        const size_t S = dec->coded_bytes;
        if (SERVAL_LIKELY(dec->active_pivots == 0u)) {
            const uint32_t rslot = ring_slot_fast(dec, s);
            RingTag& rtag = dec->ring_tags[rslot];
            const bool can_direct_ring =
                dec->exact_fixed_framing &&
                !((rtag.valid != 0u && rtag.seq > s) || rtag.pinned_delivery != 0u);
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
                    if (SERVAL_UNLIKELY(rtag.seq >= dec->cache_lo)) {
                        if (dec->cache_valid && rtag.seq < dec->cache_hi &&
                            bit_test(dec->cache_bits, static_cast<uint32_t>(rtag.seq) & dec->bit_mask)) {
                            dec->cache_valid = false;
                            dec->cache_lo = std::numeric_limits<uint64_t>::max();
                        }
                    }
                    if (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap) ||
                        rtag.seq >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap)) {
                        bit_clear(dec->known_bits, static_cast<uint32_t>(rtag.seq) & dec->bit_mask);
                    }
                }
                fast_scale_gf32(*dec->kt, ring_slot_ptr(dec, rslot), in_rhs, inv_piv, S);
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
                fast_scale_gf32(*dec->kt, norm_rhs, in_rhs, inv_piv, S);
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
            dec, is_cauchy, cauchy_k, fr, a_coef, win_start, miss_packed, total_unknowns,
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
        // Hoist a_coef GF(2^16) log tables once per repair so all total_unknowns evals avoid redundant log lookups!
        const auto& tbl = *dec->gf16_tbl;
        const uint32_t m_mom = dec->m_mom;
        const uint32_t w_mask = dec->r4.w - 1u;
        uint32_t a_lo_log[6];
        uint32_t a_hi_log[6];
        bool a_lo_nz[6];
        bool a_hi_nz[6];
        for (uint32_t i = 0u; i < m_mom; ++i) {
            const uint16_t lo = serval::gf32_lo16(a_coef[i]);
            const uint16_t hi = serval::gf32_hi16(a_coef[i]);
            a_lo_nz[i] = (lo != 0u);
            a_hi_nz[i] = (hi != 0u);
            a_lo_log[i] = lo != 0u ? tbl.log_table[lo] : 0u;
            a_hi_log[i] = hi != 0u ? tbl.log_table[hi] : 0u;
        }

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
            const uint32_t exp_idx = mod65535_u32(fr * mod65535_u64(s));
            uint32_t coeff = static_cast<uint32_t>(tbl.exp_table[exp_idx]) ^ a_coef[0];
            const uint16_t y_s = static_cast<uint16_t>(s & static_cast<uint64_t>(w_mask));
            if (y_s != 0u) {
                const uint32_t ly = tbl.log_table[y_s];
                uint32_t lyp = ly;
                for (uint32_t i = 1u; i < m_mom; ++i) {
                    const uint16_t clo = a_lo_nz[i] ? tbl.exp_table[a_lo_log[i] + lyp] : uint16_t{0u};
                    const uint16_t chi = a_hi_nz[i] ? tbl.exp_table[a_hi_log[i] + lyp] : uint16_t{0u};
                    coeff ^= serval::gf32_pack(clo, chi);
                    lyp += ly;
                    if (lyp >= 65535u) lyp -= 65535u;
                }
            }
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

SERVAL_FORCE_INLINE void observe_source_reorder_lag(M2Decoder* dec, uint64_t seq) noexcept {
    if (!dec->lazy_horizon_enabled) {
        return;
    }
    const uint64_t s_end = seq + 1u;
    const uint64_t he = dec->high_end;
    const uint32_t cur = dec->obs_reorder_lag;
    if (SERVAL_LIKELY(cur == 0u && s_end > he)) {
        return;
    }
    const uint32_t dec_val = (cur > 0u && ((seq & 63ULL) == 0ULL)) ? (cur - 1u) : cur;
    const uint64_t lag = (s_end < he) ? (he - s_end) : 0u;
    const uint32_t j_cap = dec->opts.reorder_capacity;
    const uint32_t max_h = (j_cap < 32u) ? j_cap : 32u;
    const uint32_t capped =
        (lag <= static_cast<uint64_t>(j_cap))
            ? static_cast<uint32_t>((lag < static_cast<uint64_t>(max_h)) ? lag : static_cast<uint64_t>(max_h))
            : 0u;
    const uint32_t inc_val = (capped > cur) ? capped : cur;
    dec->obs_reorder_lag = static_cast<uint8_t>((s_end > he) ? dec_val : inc_val);
}

[[nodiscard]] inline uint32_t effective_lazy_horizon(const M2Decoder* dec) noexcept {
    if (!dec->lazy_horizon_enabled || dec->def_cap < 2u ||
        dec->opts.reorder_capacity == 0u || dec->obs_reorder_lag == 0u) {
        return 0u;
    }
    const uint32_t max_h = (dec->opts.reorder_capacity < 32u) ? dec->opts.reorder_capacity : 32u;
    const uint32_t h = static_cast<uint32_t>(dec->obs_reorder_lag) + 2u;
    return (h < max_h) ? h : max_h;
}

// Baseline-ISA safe bounded missing-source counter over [lo, hi), optionally excluding
// one sequence number, stopping as soon as `missing >= stop_after`.
[[nodiscard]] inline uint32_t count_missing_in_range(
    const M2Decoder* dec,
    uint64_t lo,
    uint64_t hi,
    uint32_t stop_after,
    uint64_t exclude_seq = std::numeric_limits<uint64_t>::max()) noexcept {
    if (lo >= hi || stop_after == 0u) {
        return 0u;
    }
    uint32_t missing = 0u;
    uint64_t cur_hi = hi;
    if (cur_hi > dec->bit_hi) {
        const uint64_t beyond_lo = (lo > dec->bit_hi) ? lo : dec->bit_hi;
        uint64_t beyond = cur_hi - beyond_lo;
        if (exclude_seq != std::numeric_limits<uint64_t>::max() &&
            exclude_seq >= beyond_lo && exclude_seq < cur_hi) {
            --beyond;
        }
        if (beyond >= static_cast<uint64_t>(stop_after)) {
            return stop_after;
        }
        missing += static_cast<uint32_t>(beyond);
        cur_hi = beyond_lo;
        if (lo >= cur_hi) {
            return missing;
        }
    }
    const bool bits_valid =
        (dec->bit_hi <= static_cast<uint64_t>(dec->bit_cap)) ||
        (lo >= dec->bit_hi - static_cast<uint64_t>(dec->bit_cap));
    if (bits_valid) {
        const uint64_t ring_lo =
            (dec->bit_hi > static_cast<uint64_t>(dec->ring_cap))
                ? (dec->bit_hi - static_cast<uint64_t>(dec->ring_cap))
                : 0u;
        if (lo >= ring_lo && lo < dec->known_contig_end) {
            lo = dec->known_contig_end;
            if (lo >= cur_hi) {
                return missing;
            }
        }
        const uint32_t bmask = dec->bit_mask;
        // Scan right-to-left (cur_hi down to lo): in streaming, unresolved holes cluster
        // near the right edge, hitting stop_after in 1..2 words instead of scanning W/64 words!
        uint64_t end = cur_hi;
        while (end > lo) {
            const uint64_t last = end - 1u;
            const uint32_t pos = static_cast<uint32_t>(last) & bmask;
            const uint32_t wi = pos >> 6u;
            const uint32_t hi_b = (pos & 63u) + 1u;
            const uint64_t rem = end - lo;
            if (hi_b == 64u && rem >= 64ULL) {
                const uint64_t word_lo = end - 64u;
                uint64_t miss_bits = ~dec->known_bits[wi];
                if (SERVAL_LIKELY(miss_bits == 0u)) {
                    end = word_lo;
                    continue;
                }
                if (exclude_seq != std::numeric_limits<uint64_t>::max() &&
                    exclude_seq >= word_lo && (exclude_seq - word_lo) < 64ULL) {
                    miss_bits &= ~(1ULL << static_cast<uint32_t>(exclude_seq - word_lo));
                }
                while (miss_bits != 0u) {
                    ++missing;
                    if (missing >= stop_after) {
                        return stop_after;
                    }
                    miss_bits &= (miss_bits - 1ULL);
                }
                end = word_lo;
                continue;
            }
            const uint32_t take = (rem < static_cast<uint64_t>(hi_b))
                                      ? static_cast<uint32_t>(rem)
                                      : hi_b;
            const uint32_t lo_b = hi_b - take;
            const uint64_t chunk_lo = end - static_cast<uint64_t>(take);
            uint64_t miss_bits = (~dec->known_bits[wi]) & word_range_mask(lo_b, hi_b);
            if (exclude_seq != std::numeric_limits<uint64_t>::max() &&
                exclude_seq >= chunk_lo && exclude_seq < end) {
                const uint32_t ex_b = lo_b + static_cast<uint32_t>(exclude_seq - chunk_lo);
                miss_bits &= ~(1ULL << ex_b);
            }
            while (miss_bits != 0u) {
                ++missing;
                if (missing >= stop_after) {
                    return stop_after;
                }
                miss_bits &= (miss_bits - 1ULL);
            }
            end = chunk_lo;
        }
        return missing;
    }
    for (uint64_t s = lo; s < cur_hi; ++s) {
        if (s == exclude_seq) {
            continue;
        }
        uint32_t dummy = 0u;
        if (!ring_has_seq(dec, s, dummy)) {
            ++missing;
            if (missing >= stop_after) {
                return stop_after;
            }
        }
    }
    return missing;
}

[[nodiscard]] inline bool horizon_slot_is_mature(const M2Decoder* dec,
                                                 uint64_t n_seq,
                                                 uint32_t h,
                                                 uint64_t force_up_to_end,
                                                 bool check_tail_bits = true) noexcept {
    const uint64_t w_end = n_seq + 1u;
    const uint64_t w_start =
        (w_end > static_cast<uint64_t>(dec->r4.w)) ? (w_end - static_cast<uint64_t>(dec->r4.w)) : 0u;
    if (h == 0u || w_end <= force_up_to_end) {
        return true;
    }
    if (dec->has_any_event && dec->high_end >= w_end &&
        (dec->high_end - w_end) >= static_cast<uint64_t>(h)) {
        return true;
    }
    if (check_tail_bits) {
        const uint64_t tail_lo =
            (w_end > static_cast<uint64_t>(h)) ? (w_end - static_cast<uint64_t>(h)) : 0u;
        const uint64_t t_lo = (tail_lo > w_start) ? tail_lo : w_start;
        const uint32_t tail_miss = count_missing_in_range(dec, t_lo, w_end, 2u);
        if (tail_miss == 0u) {
            return true;
        }
        if (tail_miss == 1u && count_missing_in_range(dec, w_start, t_lo, 1u) == 0u) {
            return true;
        }
    }
    if (dec->has_any_event &&
        dec->high_end > static_cast<uint64_t>(dec->opts.reorder_capacity)) {
        const uint64_t min_end = dec->high_end - static_cast<uint64_t>(dec->opts.reorder_capacity);
        if (w_end <= min_end || (w_end - min_end) <= 2u) {
            return true;
        }
    }
    if (dec->has_any_event) {
        const uint64_t guard_span =
            (dec->ring_cap > 4u + h) ? static_cast<uint64_t>(dec->ring_cap - 4u - h) : 0u;
        if (dec->high_end >= w_start && (dec->high_end - w_start) >= guard_span) {
            return true;
        }
    }
    return false;
}

// Identify staged (`valid == 2u`) horizon slots belonging to a determined repair subset
// (either staged-only or active_pivots + staged covering <= equations missing sources) so
// solvable multi-equation sets solve immediately at EOS without flushing underdetermined sets.
[[nodiscard]] SERVAL_NOINLINE uint64_t horizon_determined_mask(M2Decoder* dec) noexcept {
    if (dec->horizon_staged_count == 0u ||
        (dec->horizon_staged_count == 1u && dec->active_pivots == 0u)) {
        return 0ULL;
    }
    const uint64_t w_u64 = static_cast<uint64_t>(dec->r4.w);
    auto span_lo = [w_u64](uint64_t hi) noexcept -> uint64_t {
        return (hi > w_u64) ? (hi - w_u64) : 0u;
    };
    uint64_t span_hi[64];
    uint8_t span_q[64];
    uint32_t n = 0u;
    uint64_t dm = dec->def_active_mask;
    while (dm != 0u) {
        const uint32_t q = ctz64_baseline(dm);
        dm &= (dm - 1ULL);
        if (dec->def_tags[q].valid != 2u) {
            continue;
        }
        span_hi[n] = dec->def_tags[q].newest_seq + 1u;
        span_q[n] = static_cast<uint8_t>(q);
        ++n;
    }
    if (n == 0u) {
        return 0ULL;
    }
    for (uint32_t i = 1u; i < n; ++i) {
        const uint64_t key_hi = span_hi[i];
        const uint8_t key_q = span_q[i];
        uint32_t j = i;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        while (j > 0u && span_hi[j - 1u] > key_hi) {
            span_hi[j] = span_hi[j - 1u];
            span_q[j] = span_q[j - 1u];
            --j;
        }
        span_hi[j] = key_hi;
        span_q[j] = key_q;
    }

    auto check_determined = [&](uint64_t u_lo, uint64_t u_hi, uint32_t eq_staged, uint32_t total_miss) noexcept -> bool {
        if (total_miss <= eq_staged) {
            return true;
        }
        const uint32_t e_max = dec->active_pivots + eq_staged;
        if (dec->active_pivots == 0u || total_miss > e_max) {
            return false;
        }
        const uint32_t vw_det = dec->v_hi_words;
        const uint32_t uw_det = dec->u_hi_words;
        uint64_t out_mask_stk[kMaxVWords];
        uint64_t* out_mask = acquire_v_scratch(dec, 4u, out_mask_stk, vw_det);
        uint32_t outside_vars = 0u;
        for (uint32_t wi = 0u; wi < vw_det; ++wi) {
            uint64_t vm = dec->active_var_mask[wi];
            const uint32_t base = wi << 6u;
            while (vm != 0u) {
                const uint32_t v = base + ctz64_baseline(vm);
                vm &= (vm - 1ULL);
                const uint64_t s = dec->var_meta[v].seq;
                if (s < u_lo || s >= u_hi) {
                    bit_set(out_mask, v);
                    ++outside_vars;
                }
            }
        }
        if (outside_vars == 0u || total_miss + outside_vars <= e_max) {
            return true;
        }
        uint32_t in_pivots = 0u;
        for (uint32_t ui = 0u; ui < uw_det; ++ui) {
            uint64_t pm = dec->active_piv_mask[ui];
            const uint32_t p_base = ui << 6u;
            while (pm != 0u) {
                const uint32_t p = p_base + ctz64_baseline(pm);
                pm &= (pm - 1ULL);
                const uint16_t pv = dec->piv_meta[p].piv_var;
                if (bit_test(out_mask, pv)) {
                    continue;
                }
                const uint64_t* rmask =
                    dec->row_free_mask + static_cast<size_t>(p) * static_cast<size_t>(dec->v_words);
                bool touches_out = false;
                for (uint32_t wi = 0u; wi < vw_det; ++wi) {
                    if ((rmask[wi] & out_mask[wi]) != 0u) {
                        touches_out = true;
                        break;
                    }
                }
                if (!touches_out) {
                    ++in_pivots;
                }
            }
        }
        return total_miss <= in_pivots + eq_staged;
    };

    for (uint32_t j = 0u; j < n; ++j) {
        const uint64_t u_lo = span_lo(span_hi[j]);
        if (j > 0u) {
            const uint64_t prev_lo = span_lo(span_hi[j - 1u]);
            if (u_lo == prev_lo || count_missing_in_range(dec, prev_lo, u_lo, 1u) == 0u) {
                continue;
            }
        }
        const uint32_t e_max_all = dec->active_pivots + (n - j);
        uint64_t prev_hi = u_lo;
        uint32_t running_miss = 0u;
        for (uint32_t m = j + 1u; m <= n; ++m) {
            if (m < n && span_hi[m] == span_hi[m - 1u]) {
                continue;
            }
            const uint64_t u_hi = span_hi[m - 1u];
            if (running_miss <= e_max_all && u_hi > prev_hi) {
                running_miss += count_missing_in_range(dec, prev_hi, u_hi, (e_max_all + 1u) - running_miss);
                prev_hi = u_hi;
            }
            if (running_miss > e_max_all) {
                break;
            }
            if (check_determined(u_lo, u_hi, m - j, running_miss)) {
                uint64_t mask = 0ULL;
                for (uint32_t i = j; i < m; ++i) {
                    mask |= (1ULL << static_cast<uint32_t>(span_q[i]));
                }
                return mask;
            }
        }
    }
    return 0ULL;
}

// Pre-mutation replay of staged (`valid == 2u`) repairs endangered by an upcoming source
// arrival `seq` at ring slot `target_rslot` (before mutating ring/high_end/project_expired).
[[nodiscard]] SERVAL_NOINLINE serval_status_t replay_endangered_before_source(M2Decoder* dec,
                                                              uint64_t seq,
                                                              uint32_t target_rslot) noexcept {
    if (dec->horizon_staged_count == 0u || dec->delivery_count > 0u) {
        return SERVAL_STATUS_OK;
    }
    const bool advances_high = (!dec->has_any_event || seq + 1u > dec->high_end);
    const RingTag& rtag = dec->ring_tags[target_rslot];
    const bool has_evicted = (rtag.valid != 0u && rtag.seq < seq);
    if (!advances_high && !has_evicted) {
        return SERVAL_STATUS_OK;
    }
    const uint64_t new_high_end = advances_high ? (seq + 1u) : dec->high_end;
    const uint64_t new_min_end =
        (new_high_end > static_cast<uint64_t>(dec->opts.reorder_capacity))
            ? (new_high_end - static_cast<uint64_t>(dec->opts.reorder_capacity))
            : 0u;
    const uint64_t evicted_seq = has_evicted ? rtag.seq : 0u;
    const uint32_t h = effective_lazy_horizon(dec);
    const uint64_t guard_span =
        (dec->ring_cap > 4u + h) ? static_cast<uint64_t>(dec->ring_cap - 4u - h) : 0u;

    while (dec->horizon_staged_count > 0u && dec->delivery_count == 0u) {
        uint32_t best_q = kInvalidIdx;
        uint64_t best_nseq = 0u;
        uint64_t best_rord = 0u;
        uint64_t dm = dec->def_active_mask;
        while (dm != 0u) {
            const uint32_t q = ctz64_baseline(dm);
            dm &= (dm - 1ULL);
            if (dec->def_tags[q].valid != 2u) {
                continue;
            }
            const uint64_t n_seq = dec->def_tags[q].newest_seq;
            const uint64_t w_end = n_seq + 1u;
            const uint64_t w_start =
                (w_end > static_cast<uint64_t>(dec->r4.w)) ? (w_end - static_cast<uint64_t>(dec->r4.w)) : 0u;
            const bool endangered =
                (new_min_end > 0u && (w_end <= new_min_end || (w_end - new_min_end) <= 2u)) ||
                (new_high_end >= w_start && (new_high_end - w_start) >= guard_span) ||
                (has_evicted && evicted_seq >= w_start && evicted_seq < w_end);
            if (!endangered) {
                continue;
            }
            const uint64_t r_ord = dec->def_tags[q].repair_ord;
            if (best_q == kInvalidIdx || n_seq < best_nseq ||
                (n_seq == best_nseq && r_ord < best_rord)) {
                best_q = q;
                best_nseq = n_seq;
                best_rord = r_ord;
            }
        }
        if (best_q == kInvalidIdx) {
            break;
        }
        const uint64_t r_ord = dec->def_tags[best_q].repair_ord;
        const uint64_t n_seq = dec->def_tags[best_q].newest_seq;
        const serval_status_t st =
            process_repair_internal(dec, r_ord, n_seq, def_slot_ptr(dec, best_q), true);
        if (st == SERVAL_STATUS_CAPACITY_EXCEEDED) {
            dec->def_tags[best_q].valid = 1u;
            --dec->horizon_staged_count;
        } else {
            dec->def_tags[best_q].valid = 0u;
            dec->def_active_mask &= ~(1ULL << best_q);
            --dec->deferred_count;
            --dec->horizon_staged_count;
            inc_sat_u32(dec->stats.horizon_replayed);
            if (st == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                if (dec->deferred_count > 0u) {
                    dec->deferred_replay_pending = true;
                }
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        }
        if (dec->delivery_count > 0u) {
            return SERVAL_STATUS_NEED_DRAIN;
        }
    }
    return SERVAL_STATUS_OK;
}

[[nodiscard]] SERVAL_NOINLINE serval_status_t replay_deferred_repairs(
    M2Decoder* dec,
    uint64_t force_up_to_end = 0u,
    bool pop_one_oldest_horizon = false,
    uint64_t arrived_src_seq = std::numeric_limits<uint64_t>::max()) noexcept {
    if (dec->deferred_count == 0u || dec->delivery_count > 0u) {
        if (dec->deferred_count == 0u) {
            dec->deferred_replay_pending = false;
        }
        return SERVAL_STATUS_OK;
    }
    dec->deferred_replay_pending = false;
    uint64_t cap_demoted_mask = 0ULL;
    bool progress = true;
    while (progress && dec->deferred_count > 0u && dec->delivery_count == 0u) {
        progress = false;

        // Phase 1: Replay mature lazy-horizon-staged repairs (valid == 2u) in ascending
        // (newest_seq, repair_ord) order using O(popcount(def_active_mask)) bitscan!
        if (dec->horizon_staged_count > 0u) {
            const uint32_t h = effective_lazy_horizon(dec);
            uint32_t best_q = kInvalidIdx;
            uint64_t best_nseq = 0u;
            uint64_t best_rord = 0u;
            bool any_covered = (arrived_src_seq == std::numeric_limits<uint64_t>::max());
            uint64_t dm = dec->def_active_mask;
            while (dm != 0u) {
                const uint32_t q = ctz64_baseline(dm);
                dm &= (dm - 1ULL);
                if (dec->def_tags[q].valid != 2u) {
                    continue;
                }
                const uint64_t n_seq = dec->def_tags[q].newest_seq;
                const uint64_t r_ord = dec->def_tags[q].repair_ord;
                const uint64_t w_end = n_seq + 1u;
                const uint64_t w_start =
                    (w_end > static_cast<uint64_t>(dec->r4.w)) ? (w_end - static_cast<uint64_t>(dec->r4.w)) : 0u;
                const bool in_win =
                    (arrived_src_seq == std::numeric_limits<uint64_t>::max()) ||
                    (arrived_src_seq >= w_start && arrived_src_seq <= n_seq);
                if (in_win) {
                    any_covered = true;
                }
                if (!pop_one_oldest_horizon &&
                    !horizon_slot_is_mature(dec, n_seq, h, force_up_to_end, in_win)) {
                    continue;
                }
                if (best_q == kInvalidIdx || n_seq < best_nseq ||
                    (n_seq == best_nseq && r_ord < best_rord)) {
                    best_q = q;
                    best_nseq = n_seq;
                    best_rord = r_ord;
                }
            }
            if (best_q == kInvalidIdx && !pop_one_oldest_horizon && h > 0u && any_covered &&
                (dec->horizon_staged_count >= 2u || dec->active_pivots > 0u)) {
                uint64_t det_m = horizon_determined_mask(dec);
                while (det_m != 0u) {
                    const uint32_t q = ctz64_baseline(det_m);
                    det_m &= (det_m - 1ULL);
                    const uint64_t n_seq = dec->def_tags[q].newest_seq;
                    const uint64_t r_ord = dec->def_tags[q].repair_ord;
                    if (best_q == kInvalidIdx || n_seq < best_nseq ||
                        (n_seq == best_nseq && r_ord < best_rord)) {
                        best_q = q;
                        best_nseq = n_seq;
                        best_rord = r_ord;
                    }
                }
            }
            if (best_q != kInvalidIdx) {
                const uint64_t r_ord = dec->def_tags[best_q].repair_ord;
                const uint64_t n_seq = dec->def_tags[best_q].newest_seq;
                const serval_status_t st =
                    process_repair_internal(dec, r_ord, n_seq, def_slot_ptr(dec, best_q), true);
                if (st == SERVAL_STATUS_CAPACITY_EXCEEDED) {
                    dec->def_tags[best_q].valid = 1u;
                    --dec->horizon_staged_count;
                    cap_demoted_mask |= (1ULL << best_q);
                } else {
                    dec->def_tags[best_q].valid = 0u;
                    dec->def_active_mask &= ~(1ULL << best_q);
                    --dec->deferred_count;
                    --dec->horizon_staged_count;
                    inc_sat_u32(dec->stats.horizon_replayed);
                    if (st == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                        if (dec->deferred_count > 0u) {
                            dec->deferred_replay_pending = true;
                        }
                        return SERVAL_STATUS_INCONSISTENT_EQUATION;
                    }
                }
                pop_one_oldest_horizon = false;
                arrived_src_seq = std::numeric_limits<uint64_t>::max();
                progress = true;
                if (dec->delivery_count > 0u) {
                    return SERVAL_STATUS_OK;
                }
                continue;
            }
        }

        // Phase 2: Existing eager retry for capacity-deferred repairs (valid == 1u).
        if (dec->deferred_count > dec->horizon_staged_count) {
            uint64_t dm = dec->def_active_mask & ~cap_demoted_mask;
            while (dm != 0u) {
                const uint32_t q = ctz64_baseline(dm);
                dm &= (dm - 1ULL);
                if (dec->def_tags[q].valid != 1u) {
                    continue;
                }
                const uint64_t r_ord = dec->def_tags[q].repair_ord;
                const uint64_t n_seq = dec->def_tags[q].newest_seq;
                const uint64_t w_end = n_seq + 1u;
                if (dec->has_any_event &&
                    dec->high_end > static_cast<uint64_t>(dec->opts.reorder_capacity) &&
                    w_end < dec->high_end - static_cast<uint64_t>(dec->opts.reorder_capacity)) {
                    dec->def_tags[q].valid = 0u;
                    dec->def_active_mask &= ~(1ULL << q);
                    --dec->deferred_count;
                    progress = true;
                    continue;
                }
                const serval_status_t st =
                    process_repair_internal(dec, r_ord, n_seq, def_slot_ptr(dec, q), true);
                if (st == SERVAL_STATUS_OK ||
                    st == SERVAL_STATUS_DEPENDENT_REPAIR ||
                    st == SERVAL_STATUS_INCONSISTENT_EQUATION ||
                    st == SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                    dec->def_tags[q].valid = 0u;
                    dec->def_active_mask &= ~(1ULL << q);
                    --dec->deferred_count;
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
    dec->kt = kt;
    dec->gf16_tbl = &serval::gf16_log_exp_tables();
#if UINTPTR_MAX > UINT32_MAX
    dec->workspace_base = workspace;
    dec->workspace_bytes = workspace_bytes;
#endif
    dec->coded_bytes = layout.coded_bytes;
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
    dec->m_mom = static_cast<uint8_t>(layout.m_mom);
    dec->cache_slots = static_cast<uint16_t>(layout.cache_slots);
    dec->has_r4_profile = layout.has_r4_profile;
    dec->ref_shake128 = (opts->flags & SERVAL_V2_FLAG_REF_SHAKE128) != 0u;
    dec->lazy_horizon_enabled = (opts->flags & SERVAL_V2_FLAG_M2_LAZY_HORIZON) != 0u;
    dec->cache_class_major = layout.has_r4_profile &&
                             (dec->r4.d == 5u && dec->r4.A <= 64u && dec->m_mom == 4u);
    dec->cache_folded = false;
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
        base + layout.ring_off, static_cast<size_t>(layout.ring_cap) * layout.coded_bytes);
    dec->ring_tags = start_trivial_array<RingTag>(base + layout.ring_tags_off, layout.ring_cap);
    dec->def_data = start_trivial_array<uint8_t>(
        base + layout.def_off, static_cast<size_t>(layout.def_cap) * layout.coded_bytes);
    dec->def_tags = start_trivial_array<DeferredTag>(base + layout.def_tags_off, layout.def_cap);
    dec->rhs_data = start_trivial_array<uint8_t>(
        base + layout.rhs_off, static_cast<size_t>(layout.u_cap) * layout.coded_bytes);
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
        base + layout.cache_off, static_cast<size_t>(layout.cache_slots) * m2_cache_stride(layout.coded_bytes));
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

    if (layout.has_r4_profile) {
        dec->rho_pows[0] = 1u;
        for (uint32_t k = 1u; k < dec->r4.d && k < 5u; ++k) {
            dec->rho_pows[k] = serval::gf8_mul(dec->rho_pows[k - 1u], dec->r4.rho);
        }
        dec->rho_inv_pows[0] = 1u;
        for (uint32_t k = 1u; k < dec->r4.d && k < 5u && dec->r4.d <= 5u; ++k) {
            dec->rho_inv_pows[k] = dec->rho_pows[dec->r4.d - k];
        }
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

[[nodiscard]] SERVAL_NOINLINE_NOVEC bool prevalidate_late_source_varlen(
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
        batch_matmul_gf32_1src(*dec->kt, dst_ptrs, det_cnt, data, coeffs, dec->coded_bytes, true);
        for (uint32_t di = 0u; di < det_cnt; ++di) {
            if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, dst_ptrs[di]))) {
                batch_matmul_gf32_1src(*dec->kt, dst_ptrs, det_cnt, data, coeffs, dec->coded_bytes, true);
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

[[nodiscard]] SERVAL_NOINLINE serval_status_t handle_late_source_var(
    M2Decoder* dec,
    uint64_t seq,
    const uint8_t* data,
    uint16_t v) noexcept {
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

        observe_source_reorder_lag(dec, seq);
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
                        batch_matmul_gf32_1src(*dec->kt, dst_ptrs, cnt, data, coeffs, dec->coded_bytes,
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
            batch_matmul_gf32_1src(*dec->kt, dst_ptrs, cnt, data, coeffs, dec->coded_bytes,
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
    std::memcpy(in_rhs, rhs_slot_ptr(dec, pv_row), dec->coded_bytes);
    packet_xor(*dec->kt, in_rhs, data, dec->coded_bytes);

    const uint32_t pv_free_nnz = dec->piv_meta[pv_row].free_nnz;
    if (pv_free_nnz == 0u) {
        if (!is_all_zero_bytes(in_rhs, dec->coded_bytes)) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        observe_source_reorder_lag(dec, seq);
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

    observe_source_reorder_lag(dec, seq);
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

[[nodiscard]] SERVAL_NOINLINE bool handle_lazy_horizon_repair(
    M2Decoder* dec,
    uint64_t repair_ord,
    uint64_t newest_seq,
    const uint8_t* wire_data,
    serval_status_t& out_st) noexcept {
    const bool is_cauchy = (repair_ord >> 63u) != 0u;
    if (is_cauchy) {
        if (dec->horizon_staged_count > 0u) {
            const serval_status_t rst =
                replay_deferred_repairs(dec, newest_seq + 1u, /*pop_one_oldest_horizon=*/false);
            if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                out_st = rst;
                return true;
            }
            if (dec->delivery_count > 0u) {
                out_st = SERVAL_STATUS_NEED_DRAIN;
                return true;
            }
        }
        return false;
    }

    const uint64_t win_end = newest_seq + 1u;
    if (dec->has_any_event) {
        const uint64_t min_allowed_end =
            (dec->high_end > static_cast<uint64_t>(dec->opts.reorder_capacity))
                ? (dec->high_end - static_cast<uint64_t>(dec->opts.reorder_capacity))
                : 0u;
        if (win_end < min_allowed_end) {
            out_st = SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
            return true;
        }
    }
    const uint64_t win_start =
        (win_end > static_cast<uint64_t>(dec->r4.w)) ? (win_end - static_cast<uint64_t>(dec->r4.w)) : 0u;
    uint64_t max_staged_end = 0u;
    if (dec->deferred_count > 0u) {
        uint64_t dm = dec->def_active_mask;
        while (dm != 0u) {
            const uint32_t q = ctz64_baseline(dm);
            dm &= (dm - 1ULL);
            if (dec->def_tags[q].repair_ord == repair_ord &&
                dec->def_tags[q].newest_seq == newest_seq) {
                if (std::memcmp(def_slot_ptr(dec, q), wire_data, dec->coded_bytes) == 0) {
                    out_st = SERVAL_STATUS_DUPLICATE_PACKET;
                    return true;
                }
                ++dec->stats.inconsistent_rejected;
                out_st = SERVAL_STATUS_INCONSISTENT_EQUATION;
                return true;
            }
            if (dec->def_tags[q].valid == 2u) {
                const uint64_t se = dec->def_tags[q].newest_seq + 1u;
                if (se > max_staged_end) {
                    max_staged_end = se;
                }
            }
        }
    }

    const uint32_t h = effective_lazy_horizon(dec);
    const uint32_t max_h_slots = (dec->def_cap >= 2u) ? (dec->def_cap >> 1u) : 0u;
    auto incoming_is_mature = [&]() noexcept -> bool {
        if (horizon_slot_is_mature(dec, newest_seq, h, /*force_up_to_end=*/0u, /*check_tail_bits=*/false)) {
            return true;
        }
        const uint64_t tail_lo =
            (win_end > static_cast<uint64_t>(h)) ? (win_end - static_cast<uint64_t>(h)) : 0u;
        const uint64_t t_lo = (tail_lo > win_start) ? tail_lo : win_start;
        const uint32_t tail_miss = count_missing_in_range(dec, t_lo, win_end, 2u);
        if (tail_miss == 0u) {
            return true;
        }
        return (tail_miss == 1u) && (count_missing_in_range(dec, win_start, t_lo, 1u) == 0u);
    };

    if (dec->horizon_staged_count > 0u && win_end <= max_staged_end) {
        const serval_status_t rst =
            replay_deferred_repairs(dec, win_end, /*pop_one_oldest_horizon=*/false);
        if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
            out_st = rst;
            return true;
        }
        if (dec->delivery_count > 0u) {
            out_st = SERVAL_STATUS_NEED_DRAIN;
            return true;
        }
    } else if (h > 0u && max_h_slots > 0u && !incoming_is_mature()) {
        if (dec->horizon_staged_count >= max_h_slots || dec->deferred_count >= dec->def_cap) {
            const serval_status_t rst =
                replay_deferred_repairs(dec, 0u, /*pop_one_oldest_horizon=*/true);
            if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                out_st = rst;
                return true;
            }
        }
        if (dec->horizon_staged_count < max_h_slots && dec->deferred_count < dec->def_cap) {
            const uint64_t cap_mask =
                (dec->def_cap >= 64u) ? ~0ULL : ((1ULL << dec->def_cap) - 1ULL);
            const uint64_t free_m = (~dec->def_active_mask) & cap_mask;
            if (free_m != 0u) {
                const uint32_t q = ctz64_baseline(free_m);
                std::memcpy(def_slot_ptr(dec, q), wire_data, dec->coded_bytes);
                dec->def_tags[q].repair_ord = repair_ord;
                dec->def_tags[q].newest_seq = newest_seq;
                dec->def_tags[q].wire_bytes = dec->opts.packet_bytes;
                dec->def_tags[q].valid = 2u;
                dec->def_active_mask |= (1ULL << q);
                ++dec->deferred_count;
                ++dec->horizon_staged_count;
                inc_sat_u32(dec->stats.horizon_staged);
                if (dec->horizon_staged_count > dec->horizon_max_staged) {
                    dec->horizon_max_staged = dec->horizon_staged_count;
                }
                const serval_status_t rst =
                    replay_deferred_repairs(dec, 0u, /*pop_one_oldest_horizon=*/false);
                if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
                    out_st = rst;
                    return true;
                }
                out_st = (dec->delivery_count > 0u) ? SERVAL_STATUS_OK : SERVAL_STATUS_DEFERRED;
                return true;
            }
        }
        if (dec->delivery_count > 0u) {
            out_st = SERVAL_STATUS_NEED_DRAIN;
            return true;
        }
    } else if (dec->horizon_staged_count > 0u) {
        const serval_status_t rst =
            replay_deferred_repairs(dec, 0u, /*pop_one_oldest_horizon=*/false);
        if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
            out_st = rst;
            return true;
        }
        if (dec->delivery_count > 0u) {
            out_st = SERVAL_STATUS_NEED_DRAIN;
            return true;
        }
    }
    return false;
}

[[nodiscard]] SERVAL_NOINLINE serval_status_t m2_pop_packet_slow(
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

serval_status_t m2_decoder_add_source_fast(M2Decoder* dec,
                                           uint64_t seq,
                                           const uint8_t* data,
                                           bool& out_fast_empty) noexcept {
    if (SERVAL_UNLIKELY(seq == std::numeric_limits<uint64_t>::max())) {
        out_fast_empty = m2_fast_empty_state(dec);
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    if (SERVAL_UNLIKELY((dec->delivery_count |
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
    }

    uint32_t rslot = 0u;
    if (ring_has_seq(dec, seq, rslot)) {
        if (std::memcmp(ring_slot_ptr(dec, rslot), data, dec->coded_bytes) == 0) {
            observe_source_reorder_lag(dec, seq);
            out_fast_empty = m2_fast_empty_state(dec);
            return SERVAL_STATUS_DUPLICATE_PACKET;
        }
        ++dec->stats.inconsistent_rejected;
        out_fast_empty = m2_fast_empty_state(dec);
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    if (SERVAL_UNLIKELY(dec->horizon_staged_count > 0u)) {
        const uint8_t prev_staged = dec->horizon_staged_count;
        const serval_status_t pre_st = replay_endangered_before_source(dec, seq, rslot);
        if (pre_st != SERVAL_STATUS_OK) {
            out_fast_empty = m2_fast_empty_state(dec);
            return pre_st;
        }
        if (dec->horizon_staged_count != prev_staged && ring_has_seq(dec, seq, rslot)) {
            if (std::memcmp(ring_slot_ptr(dec, rslot), data, dec->coded_bytes) == 0) {
                observe_source_reorder_lag(dec, seq);
                out_fast_empty = m2_fast_empty_state(dec);
                return SERVAL_STATUS_DUPLICATE_PACKET;
            }
            ++dec->stats.inconsistent_rejected;
            out_fast_empty = m2_fast_empty_state(dec);
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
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

    observe_source_reorder_lag(dec, seq);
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
        const serval_status_t rst = replay_deferred_repairs(dec, 0u, false, seq);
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

serval_status_t m2_decoder_add_repair_fast_fixed(M2Decoder* dec,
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

    if (SERVAL_UNLIKELY(dec->lazy_horizon_enabled)) {
        serval_status_t hst = SERVAL_STATUS_OK;
        if (handle_lazy_horizon_repair(dec, repair_ord, newest_seq, wire_data, hst)) {
            out_fast_empty = m2_fast_empty_state(dec);
            return hst;
        }
    }

    const serval_status_t st =
        process_repair_internal(dec, repair_ord, newest_seq, wire_data, false);
    if (SERVAL_UNLIKELY(st == SERVAL_STATUS_OK && dec->delivery_count == 0u && dec->deferred_count > 0u)) {
        const serval_status_t rst =
            replay_deferred_repairs(dec, 0u, /*pop_one_oldest_horizon=*/false);
        if (rst == SERVAL_STATUS_INCONSISTENT_EQUATION) {
            out_fast_empty = m2_fast_empty_state(dec);
            return rst;
        }
    }
    out_fast_empty = m2_fast_empty_state(dec);
    return st;
}


serval_status_t m2_decoder_add_source_framed(M2Decoder* dec,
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
                       static_cast<uint16_t>(dec->pending_replay_inconsistent) |
                       static_cast<uint16_t>(dec->deferred_replay_pending) |
                       static_cast<uint16_t>(dec->horizon_staged_count)) == 0u)) {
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
                observe_source_reorder_lag(dec, seq);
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
                    const serval_status_t rst = replay_deferred_repairs(dec, 0u, false, seq);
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

serval_status_t m2_decoder_peek_packet(const M2Decoder* dec,
                                       serval_packet_t* out_pkt) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic || out_pkt == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->delivery_count == 0u) {
        out_pkt->seq = 0u;
        out_pkt->bytes = 0u;
        out_pkt->priority = SERVAL_HIGH;
        return SERVAL_EMPTY;
    }
    const DeliveryEntry& e = dec->delivery_q[dec->delivery_head];
    const auto kind = static_cast<DeliverySlotKind>(e.slot_kind);
    const uint8_t* src_ptr = (kind == DeliverySlotKind::Ring)
                                 ? (dec->ring_data + static_cast<size_t>(e.slot_idx) * dec->coded_bytes)
                                 : ((kind == DeliverySlotKind::PivotRhs)
                                        ? (dec->rhs_data + static_cast<size_t>(e.slot_idx) * dec->coded_bytes)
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

serval_status_t m2_decoder_pop_recovered(M2Decoder* dec,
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
    if (dec->horizon_staged_count > 0u) {
        fst = replay_deferred_repairs(dec, std::numeric_limits<uint64_t>::max(), false);
    } else if (SERVAL_UNLIKELY(dec->deferred_replay_pending && dec->deferred_count > 0u)) {
        fst = replay_deferred_repairs(dec, 0u, false);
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
                    const serval_status_t rst = replay_deferred_repairs(dec, 0u, false);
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
    s.horizon_staged = dec->stats.horizon_staged;
    s.horizon_replayed = dec->stats.horizon_replayed;
    s.horizon_max_staged = dec->horizon_max_staged;
    s.active_pivots = dec->active_pivots;
    s.active_vars = dec->active_vars;
    s.deferred_count = dec->deferred_count;
    s.pending_deliveries = dec->delivery_count;
    return s;
}

namespace {

uint32_t project_expired_below(M2Decoder* dec, uint64_t expire_floor) noexcept {
    if (dec == nullptr || dec->magic != kM2DecMagic ||
        !dec->has_any_event || dec->active_vars == 0u || expire_floor == 0u) {
        return 0u;
    }
    if (dec->min_active_seq_valid && dec->min_active_var_seq >= expire_floor) {
        return 0u;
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
                        batch_matmul_gf32_1src(*dec->kt, elim_dsts, elim_cnt, rhs_slot_ptr(dec, p_sel),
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
                batch_matmul_gf32_1src(*dec->kt, elim_dsts, elim_cnt, rhs_slot_ptr(dec, p_sel),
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

SERVAL_NOINLINE bool m2_decoder_try_cauchy_batch(M2Decoder* dec,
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
        dec->deferred_count != 0u || dec->pending_replay_inconsistent || dec->panel_count != 0u) {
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

    for (uint32_t r = 0u; r < e; ++r) {
        uint8_t* const sr = rhs_slot_ptr(dec, r);
        std::memcpy(sr, repairs[r].data + 8u, S);
        synd_ptrs[r] = sr;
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
                    dec->kt->isa, rhs_slot_ptr(dec, r), k_ptrs, coeffs, kc, S, /*accumulate=*/true);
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

    bool any_occupied_varlen = false;
    uint8_t* const val_scratch = scratch_slot_ptr(dec, 0u);
    for (uint32_t j = 0u; j < e; ++j) {
        const uint64_t sj = get_miss_seq(j, win_start);
        build_inv_row(j, sj);
        const uint32_t rslot = ring_slot_fast(dec, sj);
        const bool occupied = !dec->exact_fixed_framing && (dec->ring_tags[rslot].valid != 0u);
        if (occupied) {
            any_occupied_varlen = true;
        }
        uint8_t* const dst_j = occupied ? val_scratch : ring_slot_ptr(dec, rslot);
        dispatch_stream_dot_gf32_1dst(dec->kt->isa, dst_j, synd_ptrs, inv_row, e, S, /*accumulate=*/false);
        if (SERVAL_UNLIKELY(!validate_m2_recovered_framing(dec, dst_j))) {
            return false;
        }
    }
    if (SERVAL_UNLIKELY(any_occupied_varlen)) {
        for (uint32_t j = 0u; j < e; ++j) {
            const uint64_t sj = get_miss_seq(j, win_start);
            const uint32_t rslot = ring_slot_fast(dec, sj);
            if (dec->ring_tags[rslot].valid != 0u) {
                build_inv_row(j, sj);
                dispatch_stream_dot_gf32_1dst(
                    dec->kt->isa, ring_slot_ptr(dec, rslot), synd_ptrs, inv_row, e, S, /*accumulate=*/false);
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
