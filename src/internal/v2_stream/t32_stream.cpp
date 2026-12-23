// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"
#include "internal/v2_stream/t32_stream.hpp"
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

inline constexpr uint16_t kInvalidU16 = 0xFFFFu;
inline constexpr uint8_t  kInvalidU8  = 0xFFu;
inline constexpr uint32_t kPendingBodySlots = 16u;

inline constexpr uint8_t kVarActive      = 1u << 0;
inline constexpr uint8_t kVarBodySolved  = 1u << 1;
inline constexpr uint8_t kVarFlagSolved  = 1u << 2;
inline constexpr uint8_t kVarFlagVal     = 1u << 3;

enum class T32DelivKind : uint8_t {
    Ring        = 0u,
    PendingBody = 1u,
};

enum class T32PendingKind : uint8_t {
    Free          = 0u,
    WaitFlag      = 1u,
    DeliveryPin   = 2u,
};

// 128-bit bitset helper (100% baseline-ISA pure: zero TZCNT/POPCNT/BMI/SIMD!).
struct Bit128 {
    uint64_t lo = 0u;
    uint64_t hi = 0u;
};

[[nodiscard]] inline bool bit128_is_zero(const Bit128& b) noexcept {
    return (b.lo | b.hi) == 0u;
}

[[nodiscard]] inline bool bit128_test(const Bit128& b, uint32_t idx) noexcept {
    if (idx < 64u) {
        return ((b.lo >> idx) & 1ULL) != 0u;
    }
    return ((b.hi >> (idx - 64u)) & 1ULL) != 0u;
}

inline void bit128_set(Bit128& b, uint32_t idx) noexcept {
    if (idx < 64u) {
        b.lo |= (1ULL << idx);
    } else {
        b.hi |= (1ULL << (idx - 64u));
    }
}

inline void bit128_clear(Bit128& b, uint32_t idx) noexcept {
    if (idx < 64u) {
        b.lo &= ~(1ULL << idx);
    } else {
        b.hi &= ~(1ULL << (idx - 64u));
    }
}

inline void bit128_set_val(Bit128& b, uint32_t idx, uint8_t val) noexcept {
    if (val != 0u) {
        bit128_set(b, idx);
    } else {
        bit128_clear(b, idx);
    }
}

inline void bit128_xor_eq(Bit128& dst, const Bit128& src) noexcept {
    dst.lo ^= src.lo;
    dst.hi ^= src.hi;
}

[[nodiscard]] inline Bit128 bit128_and(const Bit128& a, const Bit128& b) noexcept {
    return Bit128{a.lo & b.lo, a.hi & b.hi};
}

[[nodiscard]] inline Bit128 bit128_andnot(const Bit128& a, const Bit128& b) noexcept {
    return Bit128{a.lo & ~b.lo, a.hi & ~b.hi};
}

[[nodiscard]] inline uint32_t popcount64_baseline(uint64_t x) noexcept {
    x = x - ((x >> 1u) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2u) & 0x3333333333333333ULL);
    x = (x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<uint32_t>((x * 0x0101010101010101ULL) >> 56u);
}

[[nodiscard]] inline uint32_t bit128_popcount(const Bit128& b) noexcept {
    return popcount64_baseline(b.lo) + popcount64_baseline(b.hi);
}

inline void t32_scale_64b(const serval::KernelTable& kt,
                          uint8_t* dst,
                          const uint8_t* src,
                          uint32_t c32,
                          bool accumulate) noexcept {
    dispatch_tiny_scale_gf32_64b(kt.isa, dst, src, c32, accumulate);
}

inline void batch_matmul_gf32_64b(const serval::KernelTable& kt,
                                  uint8_t* dst,
                                  const uint8_t* const* srcs,
                                  const uint32_t* coeffs,
                                  uint32_t cnt,
                                  bool accumulate) noexcept {
    dispatch_tiny_dot_gf32_64b(kt.isa, dst, srcs, coeffs, cnt, accumulate);
}

inline void batch_matmul_gf32_64b_indexed(const serval::KernelTable& kt,
                                          uint8_t* dst,
                                          const uint8_t* const* srcs,
                                          const uint8_t* z_idx,
                                          uint32_t cnt,
                                          bool accumulate) noexcept {
    dispatch_tiny_dot_gf32_64b_indexed(kt.isa, dst, srcs, z_idx, cnt, accumulate);
}

[[nodiscard]] inline bool bit128_is_single_bit(const Bit128& b) noexcept {
    if (b.hi == 0u) {
        return b.lo != 0u && (b.lo & (b.lo - 1ULL)) == 0u;
    }
    if (b.lo == 0u) {
        return (b.hi & (b.hi - 1ULL)) == 0u;
    }
    return false;
}

[[nodiscard]] SERVAL_FORCE_INLINE uint32_t ctz64_baseline(uint64_t x) noexcept {
    return serval::baseline_ctz64(x);
}

[[nodiscard]] inline uint32_t bit128_first_set(const Bit128& b) noexcept {
    if (b.lo != 0u) {
        return ctz64_baseline(b.lo);
    }
    return 64u + ctz64_baseline(b.hi);
}

// Compile-time exact 64-bit fastmod reciprocal table for ring_cap in [64..192] (Lemire 2019).
// For all seq < 2^56 and d in [64..192], ((__uint128_t)(c * seq) * d) >> 64 == seq % d exactly!
struct RingModRecipTable {
    uint64_t recip[193]{};
};

#if defined(__SIZEOF_INT128__) || UINTPTR_MAX == UINT32_MAX
consteval RingModRecipTable make_ring_mod_recip_table() noexcept {
    RingModRecipTable t{};
    for (uint32_t d = 2u; d <= 192u; ++d) {
        t.recip[d] = (UINT64_C(0xFFFFFFFFFFFFFFFF) / static_cast<uint64_t>(d)) + 1u;
    }
    return t;
}

static constexpr RingModRecipTable kRingModRecip = make_ring_mod_recip_table();
#endif

[[nodiscard]] SERVAL_NOINLINE uint32_t slow_mod_ring_cap(uint64_t seq, uint32_t cap) noexcept {
    return static_cast<uint32_t>(seq % static_cast<uint64_t>(cap));
}

[[nodiscard]] inline uint32_t fast_mod_ring_cap(uint64_t seq, uint32_t cap) noexcept {
    if (cap <= 1u) {
        return 0u;
    }
#if defined(__SIZEOF_INT128__)
    if (SERVAL_LIKELY(seq < (uint64_t{1u} << 56u) && cap >= 2u && cap <= 192u)) {
        const uint64_t lowbits = kRingModRecip.recip[cap] * seq;
        return static_cast<uint32_t>((static_cast<unsigned __int128>(lowbits) * cap) >> 64u);
    }
#elif UINTPTR_MAX == UINT32_MAX
    if (SERVAL_LIKELY(seq < (uint64_t{1u} << 56u) && cap >= 2u && cap <= 192u)) {
        const uint64_t lowbits = kRingModRecip.recip[cap] * seq;
        const uint64_t c64 = static_cast<uint64_t>(cap);
        const uint64_t mid = (lowbits & 0xFFFFFFFFULL) * c64;
        const uint64_t hi  = (lowbits >> 32u) * c64 + (mid >> 32u);
        return static_cast<uint32_t>(hi >> 32u);
    }
#endif
    return slow_mod_ring_cap(seq, cap);
}

[[nodiscard]] inline bool bytes_all_zero_64(const uint8_t p[64]) noexcept {
    uint64_t acc = 0u;
    for (size_t i = 0u; i < 64u; i += 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p + i, 8u);
        acc |= w;
    }
    return acc == 0u;
}

inline void t32_pack_header(uint64_t repair_ord, uint64_t win_end, uint8_t out_hdr[2]) noexcept {
    out_hdr[0] = static_cast<uint8_t>(0x80u | (repair_ord & 0x7Fu));
    out_hdr[1] = static_cast<uint8_t>(win_end & 0xFFu);
}

[[nodiscard]] inline bool t32_check_header(const uint8_t hdr[2],
                                           uint64_t repair_ord,
                                           uint64_t newest_seq) noexcept {
    return hdr[0] == static_cast<uint8_t>(0x80u | (repair_ord & 0x7Fu)) &&
           hdr[1] == static_cast<uint8_t>((newest_seq + 1u) & 0xFFu);
}

// Trivial POD metadata structs (zero -Wclass-memaccess issues).
struct alignas(16) T32EncRingTag {
    uint64_t seq;
    uint8_t  valid;
    uint8_t  flag;
    uint8_t  pad[6];
};
static_assert(sizeof(T32EncRingTag) == 16u && std::is_trivial_v<T32EncRingTag>);

struct alignas(16) T32DecRingMeta {
    uint64_t seq;
    uint8_t  valid;
    uint8_t  flag;
    uint8_t  pkt_len;
    uint8_t  pinned;
    uint8_t  pad[4];
};
static_assert(sizeof(T32DecRingMeta) == 16u && std::is_trivial_v<T32DecRingMeta>);

struct alignas(8) T32BodyPivMeta {
    uint16_t piv_var;
    uint8_t  valid;
    uint8_t  pad[5];
};
static_assert(sizeof(T32BodyPivMeta) == 8u && std::is_trivial_v<T32BodyPivMeta>);

struct alignas(16) T32VarMeta {
    uint64_t seq;
    uint16_t body_piv_row;
    uint8_t  flags;
    uint8_t  body_slot;
    uint8_t  pad[4];
};
static_assert(sizeof(T32VarMeta) == 16u && std::is_trivial_v<T32VarMeta>);

struct alignas(8) T32DefMeta {
    uint64_t newest_seq;
    uint32_t repair_ord;
    uint8_t  marker;
    uint8_t  valid;
    uint8_t  pad[2];
};
static_assert(sizeof(T32DefMeta) == 16u && std::is_trivial_v<T32DefMeta>);

struct alignas(16) T32DelivEntry {
    uint64_t seq;
    uint16_t slot;
    uint8_t  kind;
    uint8_t  pkt_len;
    uint8_t  pad[4];
};
static_assert(sizeof(T32DelivEntry) == 16u && std::is_trivial_v<T32DelivEntry>);

struct T32EncLayout {
    size_t hdr_bytes = 0u;
    size_t ring_bodies_off = 0u;
    size_t ring_tags_off = 0u;
    size_t total_bytes = 0u;
    uint32_t w = 64u;
    uint32_t p_phys = 64u;
};

struct T32DecLayout {
    size_t hdr_bytes = 0u;
    size_t ring_data_off = 0u;
    size_t ring_meta_off = 0u;
    size_t body_mat_off = 0u;
    size_t body_row_mask_off = 0u;
    size_t body_rhs_off = 0u;
    size_t body_piv_off = 0u;
    size_t var_meta_off = 0u;
    size_t flag_mat_off = 0u;
    size_t stage_flag_mat_off = 0u;
    size_t pending_bodies_off = 0u;
    size_t def_data_off = 0u;
    size_t def_meta_off = 0u;
    size_t deliv_off = 0u;
    size_t stage_body_row_off = 0u;
    size_t stage_body_rhs_off = 0u;
    size_t stage_body_tmp_off = 0u;
    size_t ep_win_end_off = 0u;
    size_t ep_used_off = 0u;
    size_t total_bytes = 0u;

    uint32_t w = 64u;
    uint32_t p_phys = 64u;
    uint32_t ring_cap = 80u;
    uint32_t u_cap = 32u;
    uint32_t v_max = 64u;
    uint32_t def_cap = 16u;
    uint32_t deliv_cap = 65u;
    uint32_t flag_row_words = 1u;  // 1 for v_max <= 64, 2 for 65..128
};

}  // namespace

struct alignas(64) T32Encoder {
    uint64_t magic = 0u;
    InternalStreamOptions opts{};
    const serval::KernelTable* kt = nullptr;

    void*  workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    uint32_t w = 64u;
    uint32_t p_phys = 64u;

    uint8_t*       ring_bodies = nullptr;  // p_phys * 64
    T32EncRingTag* ring_tags = nullptr;    // p_phys * 16

    uint64_t base_seq = 0u;
    uint64_t t_count = 0u;
    uint64_t next_seq = 0u;
    uint64_t next_repair_ord = 0u;
    uint32_t endpoint_emits = 0u;
    Bit128   endpoint_labels{};
    Bit128   flag_bits{};
};
static_assert(offsetof(T32Encoder, magic) == 0u);
static_assert(sizeof(T32Encoder) == 256u);

struct alignas(64) T32Decoder {
    uint64_t magic = 0u;
    InternalStreamOptions opts{};
    const serval::KernelTable* kt = nullptr;

    void*  workspace_base = nullptr;
    size_t workspace_bytes = 0u;

    uint32_t w = 64u;
    uint32_t p_phys = 64u;
    uint32_t ring_cap = 80u;
    uint32_t u_cap = 32u;
    uint32_t v_max = 64u;
    uint32_t def_cap = 16u;
    uint32_t deliv_cap = 65u;
    uint32_t flag_row_words = 1u;

    // Sub-arena pointers inside caller workspace.
    uint8_t*        ring_data = nullptr;        // ring_cap * 64
    T32DecRingMeta* ring_meta = nullptr;        // ring_cap * 16
    uint32_t*       body_mat = nullptr;         // u_cap * v_max * 4
    uint64_t*       body_row_mask = nullptr;    // u_cap * flag_row_words * 8
    uint8_t*        body_rhs = nullptr;         // u_cap * 64
    T32BodyPivMeta* body_piv = nullptr;         // u_cap * 8
    T32VarMeta*     var_meta = nullptr;         // v_max * 16
    uint64_t*       flag_mat = nullptr;         // v_max * flag_row_words * 8
    uint64_t*       stage_flag_mat = nullptr;   // v_max * flag_row_words * 8
    uint8_t*        pending_bodies = nullptr;   // 16 * 64
    uint8_t*        def_data = nullptr;         // def_cap * 64
    T32DefMeta*     def_meta = nullptr;         // def_cap * 24
    T32DelivEntry*  deliv_q = nullptr;          // deliv_cap * 16
    uint32_t*       stage_body_row = nullptr;   // v_max * 4
    uint8_t*        stage_body_rhs = nullptr;   // 64
    uint8_t*        stage_body_tmp = nullptr;   // 64
    uint64_t*       ep_win_end = nullptr;       // ring_cap * 8 (active endpoint tag per eslot)
    uint64_t*       ep_used = nullptr;          // ring_cap * 2 * 8 (128-bit label mask per eslot)

    // Compact 4-entry recent repair digest ring + dynamic state.
    uint64_t recent_win_end[4]{};
    uint64_t recent_dig[4]{};
    uint8_t  recent_lbl[4]{};
    uint8_t  recent_valid[4]{};
    uint32_t recent_cursor = 0u;
    Bit128 flag_active{};
    Bit128 flag_rhs{};
    Bit128 active_vars_mask{};
    Bit128 active_body_piv_mask{};

    uint8_t  pending_kind[kPendingBodySlots]{};
    uint64_t high_end = 0u;
    bool     has_any_event = false;

    uint32_t active_body_pivots = 0u;
    uint32_t active_flag_pivots = 0u;
    uint32_t active_vars = 0u;
    uint32_t def_count = 0u;
    uint32_t deliv_head = 0u;
    uint32_t deliv_count = 0u;

    T32DecStats stats{};
};
static_assert(offsetof(T32Decoder, magic) == 0u);

namespace {

[[nodiscard]] bool compute_t32_enc_layout(const InternalStreamOptions& opts,
                                          T32EncLayout& out) noexcept {
    if (opts.profile != SERVAL_WIRE_V2_STREAM_T32 ||
        opts.w == 0u || opts.w > 128u ||
        opts.max_source_bytes == 0u || opts.max_source_bytes > kT32BodyBytes ||
        opts.packet_bytes != kT32BodyBytes) {
        return false;
    }
    out = T32EncLayout{};
    out.w = opts.w;
    out.p_phys = (opts.w <= 64u) ? 64u : 128u;

    size_t cur = 0u;
    auto alloc64 = [&](size_t bytes, size_t& off) noexcept -> bool {
        size_t aligned = 0u;
        if (!align_up_64(bytes, aligned)) {
            return false;
        }
        off = cur;
        return checked_add_sz(cur, aligned, cur);
    };

    size_t hdr_off = 0u;
    if (!alloc64(sizeof(T32Encoder), hdr_off)) {
        return false;
    }
    out.hdr_bytes = cur;

    size_t bodies_bytes = 0u;
    size_t tags_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(out.p_phys), kT32BodyBytes, bodies_bytes) ||
        !checked_mul_sz(static_cast<size_t>(out.p_phys), sizeof(T32EncRingTag), tags_bytes)) {
        return false;
    }
    if (!alloc64(bodies_bytes, out.ring_bodies_off) ||
        !alloc64(tags_bytes, out.ring_tags_off)) {
        return false;
    }
    out.total_bytes = cur;
    return true;
}

[[nodiscard]] bool compute_t32_dec_layout(const InternalStreamOptions& opts,
                                          T32DecLayout& out) noexcept {
    if (opts.profile != SERVAL_WIRE_V2_STREAM_T32 ||
        opts.w == 0u || opts.w > 128u ||
        opts.max_source_bytes == 0u || opts.max_source_bytes > kT32BodyBytes ||
        opts.packet_bytes != kT32BodyBytes ||
        opts.u_cap == 0u || opts.u_cap > 128u ||
        opts.v_max < opts.u_cap || opts.v_max > 128u ||
        opts.reorder_capacity > 64u || opts.pending_capacity > 64u) {
        return false;
    }
    out = T32DecLayout{};
    out.w = opts.w;
    out.p_phys = (opts.w <= 64u) ? 64u : 128u;
    out.ring_cap = opts.w + opts.reorder_capacity;
    out.u_cap = opts.u_cap;
    out.v_max = opts.v_max;
    out.def_cap = opts.pending_capacity;
    out.deliv_cap = opts.v_max + 1u;
    out.flag_row_words = (opts.v_max <= 64u) ? 1u : 2u;

    size_t cur = 0u;
    auto alloc = [&](size_t bytes, size_t align, size_t& off) noexcept -> bool {
        const size_t mask = align - 1u;
        if (cur > std::numeric_limits<size_t>::max() - mask) {
            return false;
        }
        cur = (cur + mask) & ~mask;
        off = cur;
        return checked_add_sz(cur, bytes, cur);
    };

    size_t hdr_off = 0u;
    if (!alloc(sizeof(T32Decoder), 64u, hdr_off)) {
        return false;
    }
    out.hdr_bytes = cur;

    const size_t ring_data_b = static_cast<size_t>(out.ring_cap) * kT32BodyBytes;
    const size_t ring_meta_b = static_cast<size_t>(out.ring_cap) * sizeof(T32DecRingMeta);
    const size_t body_mat_b  = static_cast<size_t>(out.u_cap) * out.v_max * sizeof(uint32_t);
    const size_t body_mask_b = static_cast<size_t>(out.u_cap) * out.flag_row_words * sizeof(uint64_t);
    const size_t body_rhs_b  = static_cast<size_t>(out.u_cap) * kT32BodyBytes;
    const size_t body_piv_b  = static_cast<size_t>(out.u_cap) * sizeof(T32BodyPivMeta);
    const size_t var_meta_b  = static_cast<size_t>(out.v_max) * sizeof(T32VarMeta);
    const size_t flag_mat_b  = static_cast<size_t>(out.v_max) * out.flag_row_words * sizeof(uint64_t);
    const size_t pend_body_b = static_cast<size_t>(kPendingBodySlots) * kT32BodyBytes;
    const size_t def_data_b  = static_cast<size_t>(out.def_cap) * kT32BodyBytes;
    const size_t def_meta_b  = static_cast<size_t>(out.def_cap) * sizeof(T32DefMeta);
    const size_t deliv_b     = static_cast<size_t>(out.deliv_cap) * sizeof(T32DelivEntry);
    const size_t stage_row_b = static_cast<size_t>(out.v_max) * sizeof(uint32_t);
    const size_t ep_end_b    = static_cast<size_t>(out.ring_cap) * sizeof(uint64_t);
    const size_t ep_bits_b   = static_cast<size_t>(out.ring_cap) * 2u * sizeof(uint64_t);

    if (!alloc(ring_data_b, 64u, out.ring_data_off) ||
        !alloc(body_rhs_b, 64u, out.body_rhs_off) ||
        !alloc(pend_body_b, 64u, out.pending_bodies_off) ||
        !alloc(def_data_b, 64u, out.def_data_off) ||
        !alloc(kT32BodyBytes, 64u, out.stage_body_rhs_off) ||
        !alloc(kT32BodyBytes, 64u, out.stage_body_tmp_off) ||
        !alloc(body_mat_b, 16u, out.body_mat_off) ||
        !alloc(ring_meta_b, 16u, out.ring_meta_off) ||
        !alloc(var_meta_b, 16u, out.var_meta_off) ||
        !alloc(deliv_b, 16u, out.deliv_off) ||
        !alloc(flag_mat_b, 8u, out.flag_mat_off) ||
        !alloc(flag_mat_b, 8u, out.stage_flag_mat_off) ||
        !alloc(body_mask_b, 8u, out.body_row_mask_off) ||
        !alloc(body_piv_b, 8u, out.body_piv_off) ||
        !alloc(def_meta_b, 8u, out.def_meta_off) ||
        !alloc(stage_row_b, 8u, out.stage_body_row_off) ||
        !alloc(ep_end_b, 8u, out.ep_win_end_off) ||
        !alloc(ep_bits_b, 16u, out.ep_used_off)) {
        return false;
    }

    size_t final_bytes = 0u;
    if (!align_up_64(cur, final_bytes)) {
        return false;
    }
    out.total_bytes = final_bytes;
    return true;
}

// Flag-matrix row accessors (1 word when v_max <= 64, 2 words when 65..128).
[[nodiscard]] inline Bit128 load_flag_row(const uint64_t* mat,
                                          uint32_t words,
                                          uint32_t row) noexcept {
    Bit128 b{};
    const size_t off = static_cast<size_t>(row) * words;
    b.lo = mat[off];
    b.hi = (words > 1u) ? mat[off + 1u] : 0u;
    return b;
}

inline void store_flag_row(uint64_t* mat,
                           uint32_t words,
                           uint32_t row,
                           const Bit128& b) noexcept {
    const size_t off = static_cast<size_t>(row) * words;
    mat[off] = b.lo;
    if (words > 1u) {
        mat[off + 1u] = b.hi;
    }
}

[[nodiscard]] inline uint8_t* dec_ring_ptr(T32Decoder* dec, uint32_t slot) noexcept {
    return dec->ring_data + static_cast<size_t>(slot) * kT32BodyBytes;
}

[[nodiscard]] inline uint32_t* dec_body_row(T32Decoder* dec, uint32_t r) noexcept {
    return dec->body_mat + static_cast<size_t>(r) * dec->v_max;
}

[[nodiscard]] inline uint8_t* dec_body_rhs(T32Decoder* dec, uint32_t r) noexcept {
    return dec->body_rhs + static_cast<size_t>(r) * kT32BodyBytes;
}

[[nodiscard]] inline uint8_t* dec_pending_body(T32Decoder* dec, uint32_t slot) noexcept {
    return dec->pending_bodies + static_cast<size_t>(slot) * kT32BodyBytes;
}

[[nodiscard]] inline uint8_t* dec_def_body(T32Decoder* dec, uint32_t slot) noexcept {
    return dec->def_data + static_cast<size_t>(slot) * kT32BodyBytes;
}

[[nodiscard]] inline bool dec_ring_has_seq(const T32Decoder* dec,
                                           uint64_t seq,
                                           uint32_t& out_slot) noexcept {
    const uint32_t slot = fast_mod_ring_cap(seq, dec->ring_cap);
    if (dec->ring_meta[slot].valid != 0u && dec->ring_meta[slot].seq == seq) {
        out_slot = slot;
        return true;
    }
    return false;
}

[[nodiscard]] inline uint16_t dec_find_var(const T32Decoder* dec, uint64_t seq) noexcept {
    Bit128 m = dec->active_vars_mask;
    while (!bit128_is_zero(m)) {
        const uint32_t v = bit128_first_set(m);
        bit128_clear(m, v);
        if (dec->var_meta[v].seq == seq) {
            return static_cast<uint16_t>(v);
        }
    }
    return kInvalidU16;
}

[[nodiscard]] inline uint32_t dec_count_free_pending(const T32Decoder* dec) noexcept {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < kPendingBodySlots; ++i) {
        if (dec->pending_kind[i] == static_cast<uint8_t>(T32PendingKind::Free)) {
            ++cnt;
        }
    }
    return cnt;
}

[[nodiscard]] inline bool dec_has_delivery_pin_pending(const T32Decoder* dec) noexcept {
    for (uint32_t i = 0u; i < kPendingBodySlots; ++i) {
        if (dec->pending_kind[i] == static_cast<uint8_t>(T32PendingKind::DeliveryPin)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline uint8_t dec_alloc_pending(T32Decoder* dec, T32PendingKind kind) noexcept {
    for (uint32_t i = 0u; i < kPendingBodySlots; ++i) {
        if (dec->pending_kind[i] == static_cast<uint8_t>(T32PendingKind::Free)) {
            dec->pending_kind[i] = static_cast<uint8_t>(kind);
            return static_cast<uint8_t>(i);
        }
    }
    return kInvalidU8;
}

inline void dec_free_pending(T32Decoder* dec, uint8_t slot) noexcept {
    if (slot < kPendingBodySlots) {
        dec->pending_kind[slot] = static_cast<uint8_t>(T32PendingKind::Free);
    }
}

// Insert one binary GF(2) equation (row_mask, rhs_bit) into staged flag RREF (indexed by pivot var).
// Sparse bitset iteration: O(active pivots) instead of O(v_max)!
[[nodiscard]] int stage_flag_insert_eq(uint64_t* stage_mat,
                                       uint32_t words,
                                       Bit128& stage_active,
                                       Bit128& stage_rhs,
                                       Bit128 row_mask,
                                       uint8_t rhs_bit) noexcept {
    // Reduce against all active flag pivots present in row_mask (RREF pivot cols are mutually disjoint!).
    Bit128 hit = bit128_and(stage_active, row_mask);
    while (!bit128_is_zero(hit)) {
        const uint32_t p = bit128_first_set(hit);
        bit128_clear(hit, p);
        bit128_xor_eq(row_mask, load_flag_row(stage_mat, words, p));
        rhs_bit = static_cast<uint8_t>(rhs_bit ^ (bit128_test(stage_rhs, p) ? 1u : 0u));
    }
    if (bit128_is_zero(row_mask)) {
        return (rhs_bit != 0u) ? -1 : 0;
    }
    const uint32_t p_new = bit128_first_set(row_mask);
    // Back-substitute new pivot p_new out of all already-active rows!
    Bit128 act = stage_active;
    while (!bit128_is_zero(act)) {
        const uint32_t u = bit128_first_set(act);
        bit128_clear(act, u);
        Bit128 urow = load_flag_row(stage_mat, words, u);
        if (bit128_test(urow, p_new)) {
            bit128_xor_eq(urow, row_mask);
            store_flag_row(stage_mat, words, u, urow);
            const uint8_t cur_rhs = bit128_test(stage_rhs, u) ? 1u : 0u;
            bit128_set_val(stage_rhs, u, static_cast<uint8_t>(cur_rhs ^ rhs_bit));
        }
    }
    store_flag_row(stage_mat, words, p_new, row_mask);
    bit128_set(stage_active, p_new);
    bit128_set_val(stage_rhs, p_new, rhs_bit);
    return 1;
}

inline void copy_active_flag_rows(uint64_t* dst,
                                  const uint64_t* src,
                                  uint32_t words,
                                  const Bit128& active) noexcept {
    Bit128 m = active;
    while (!bit128_is_zero(m)) {
        const uint32_t u = bit128_first_set(m);
        bit128_clear(m, u);
        const size_t off = static_cast<size_t>(u) * words;
        dst[off] = src[off];
        if (words > 1u) {
            dst[off + 1u] = src[off + 1u];
        }
    }
}

[[nodiscard]] inline bool stage_flag_is_solved(const T32Decoder* dec,
                                               const uint64_t* stage_mat,
                                               const Bit128& stage_active,
                                               const Bit128& stage_rhs,
                                               uint32_t v,
                                               uint8_t& out_flag) noexcept {
    if (dec->opts.max_source_bytes < kT32BodyBytes || dec->opts.fixed_size != 0u) {
        out_flag = (dec->opts.fixed_size != 0u && dec->opts.max_source_bytes == kT32BodyBytes) ? 1u : 0u;
        return true;
    }
    if ((dec->var_meta[v].flags & kVarActive) != 0u &&
        (dec->var_meta[v].flags & kVarFlagSolved) != 0u) {
        out_flag = ((dec->var_meta[v].flags & kVarFlagVal) != 0u) ? 1u : 0u;
        return true;
    }
    if (bit128_test(stage_active, v)) {
        const Bit128 r = load_flag_row(stage_mat, dec->flag_row_words, v);
        if (bit128_is_single_bit(r)) {
            out_flag = bit128_test(stage_rhs, v) ? 1u : 0u;
            return true;
        }
    }
    return false;
}

inline void reset_t32_enc_state(T32Encoder* enc, uint64_t session_epoch) noexcept {
    enc->opts.session_epoch = session_epoch;
    std::memset(enc->ring_tags, 0, static_cast<size_t>(enc->p_phys) * sizeof(T32EncRingTag));
    enc->base_seq = 0u;
    enc->t_count = 0u;
    enc->next_seq = 0u;
    enc->next_repair_ord = 0u;
    enc->endpoint_emits = 0u;
    enc->endpoint_labels = Bit128{};
    enc->flag_bits = Bit128{};
}

inline void reset_t32_dec_state(T32Decoder* dec, uint64_t session_epoch) noexcept {
    dec->opts.session_epoch = session_epoch;
    std::memset(dec->ring_meta, 0, static_cast<size_t>(dec->ring_cap) * sizeof(T32DecRingMeta));
    std::memset(dec->body_mat, 0,
                static_cast<size_t>(dec->u_cap) * dec->v_max * sizeof(uint32_t));
    std::memset(dec->body_row_mask, 0,
                static_cast<size_t>(dec->u_cap) * dec->flag_row_words * sizeof(uint64_t));
    std::memset(dec->body_piv, 0, static_cast<size_t>(dec->u_cap) * sizeof(T32BodyPivMeta));
    for (uint32_t r = 0u; r < dec->u_cap; ++r) {
        dec->body_piv[r].piv_var = kInvalidU16;
    }
    std::memset(dec->var_meta, 0, static_cast<size_t>(dec->v_max) * sizeof(T32VarMeta));
    for (uint32_t v = 0u; v < dec->v_max; ++v) {
        dec->var_meta[v].body_piv_row = kInvalidU16;
        dec->var_meta[v].body_slot = kInvalidU8;
    }
    std::memset(dec->flag_mat, 0,
                static_cast<size_t>(dec->v_max) * dec->flag_row_words * sizeof(uint64_t));
    if (dec->def_cap > 0u) {
        std::memset(dec->def_meta, 0, static_cast<size_t>(dec->def_cap) * sizeof(T32DefMeta));
    }
    std::memset(dec->ep_win_end, 0, static_cast<size_t>(dec->ring_cap) * sizeof(uint64_t));
    std::memset(dec->ep_used, 0, static_cast<size_t>(dec->ring_cap) * 2u * sizeof(uint64_t));
    std::memset(dec->recent_valid, 0, sizeof(dec->recent_valid));
    std::memset(dec->pending_kind, 0, sizeof(dec->pending_kind));

    dec->recent_cursor = 0u;
    dec->flag_active = Bit128{};
    dec->flag_rhs = Bit128{};
    dec->active_vars_mask = Bit128{};
    dec->active_body_piv_mask = Bit128{};
    dec->high_end = 0u;
    dec->has_any_event = false;
    dec->active_body_pivots = 0u;
    dec->active_flag_pivots = 0u;
    dec->active_vars = 0u;
    dec->def_count = 0u;
    dec->deliv_head = 0u;
    dec->deliv_count = 0u;
    dec->stats = T32DecStats{};
}

[[nodiscard]] inline bool t32_decode_body_for_dec(const T32Decoder* dec,
                                                  const uint8_t body[64],
                                                  uint8_t flag,
                                                  size_t& out_len) noexcept {
    if (!t32_decode_body(body, flag, out_len)) {
        return false;
    }
    if (dec->opts.fixed_size != 0u) {
        return out_len == static_cast<size_t>(dec->opts.max_source_bytes);
    }
    return out_len <= static_cast<size_t>(dec->opts.max_source_bytes);
}


// Relocate a pinned delivery entry currently backed by ring slot `rslot` into a free pending_bodies slot.
[[nodiscard]] bool relocate_pinned_ring_slot(T32Decoder* dec, uint32_t rslot) noexcept {
    if (dec->ring_meta[rslot].pinned == 0u) {
        return true;
    }
    const uint8_t pslot = dec_alloc_pending(dec, T32PendingKind::DeliveryPin);
    if (pslot == kInvalidU8) {
        return false;
    }
    std::memcpy(dec_pending_body(dec, pslot), dec_ring_ptr(dec, rslot), kT32BodyBytes);
    for (uint32_t i = 0u; i < dec->deliv_count; ++i) {
        const uint32_t idx = (dec->deliv_head + i) % dec->deliv_cap;
        T32DelivEntry& e = dec->deliv_q[idx];
        if (e.kind == static_cast<uint8_t>(T32DelivKind::Ring) && e.slot == rslot) {
            e.kind = static_cast<uint8_t>(T32DelivKind::PendingBody);
            e.slot = pslot;
            break;
        }
    }
    dec->ring_meta[rslot].pinned = 0u;
    return true;
}

// Store known/recovered source into ring if its slot is empty or strictly older (relocating pin if needed).
// Returns true if stored into ring (with `out_ring_slot`), false if kept out-of-ring because a newer
// packet already occupies `seq % ring_cap`.
[[nodiscard]] bool dec_ring_store_if_not_older(T32Decoder* dec,
                                               uint64_t seq,
                                               const uint8_t body[64],
                                               uint8_t flag,
                                               uint8_t pkt_len,
                                               bool pin_for_delivery,
                                               uint32_t& out_slot) noexcept {
    const uint32_t slot = fast_mod_ring_cap(seq, dec->ring_cap);
    out_slot = slot;
    if (dec->ring_meta[slot].valid != 0u && dec->ring_meta[slot].seq > seq) {
        return false;
    }
    if (dec->ring_meta[slot].valid != 0u && dec->ring_meta[slot].seq != seq &&
        dec->ring_meta[slot].pinned != 0u) {
        if (!relocate_pinned_ring_slot(dec, slot)) {
            return false;
        }
    }
    std::memcpy(dec_ring_ptr(dec, slot), body, kT32BodyBytes);
    dec->ring_meta[slot].seq = seq;
    dec->ring_meta[slot].valid = 1u;
    dec->ring_meta[slot].flag = flag;
    dec->ring_meta[slot].pkt_len = pkt_len;
    dec->ring_meta[slot].pinned = pin_for_delivery ? 1u : 0u;
    return true;
}

inline void dec_enqueue_delivery(T32Decoder* dec,
                                 uint64_t seq,
                                 uint16_t slot,
                                 T32DelivKind kind,
                                 uint8_t pkt_len) noexcept {
    uint32_t tail = dec->deliv_head + dec->deliv_count;
    if (tail >= dec->deliv_cap) {
        tail -= dec->deliv_cap;
    }
    dec->deliv_q[tail].seq = seq;
    dec->deliv_q[tail].slot = slot;
    dec->deliv_q[tail].kind = static_cast<uint8_t>(kind);
    dec->deliv_q[tail].pkt_len = pkt_len;
    ++dec->deliv_count;
    ++dec->stats.total_recovered;
}

// Check if a body pivot row `r` is currently a singleton in O(1) via body_row_mask!
[[nodiscard]] inline bool is_body_row_singleton(const T32Decoder* dec, uint32_t r) noexcept {
    const Bit128 m = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
    return bit128_is_single_bit(m);
}

// Sort the newly appended delivery range [start_offset .. deliv_count) by ascending seq.
void sort_deliv_tail_by_seq(T32Decoder* dec, uint32_t start_offset) noexcept {
    if (dec->deliv_count <= start_offset + 1u) {
        return;
    }
    const uint32_t cap = dec->deliv_cap;
    const uint32_t head = dec->deliv_head;
    auto qidx = [head, cap](uint32_t off) noexcept -> uint32_t {
        uint32_t idx = head + off;
        if (idx >= cap) idx -= cap;
        return idx;
    };
    for (uint32_t i = start_offset + 1u; i < dec->deliv_count; ++i) {
        const T32DelivEntry key = dec->deliv_q[qidx(i)];
        uint32_t j = i;
        while (j > start_offset) {
            const uint32_t idx_prev = qidx(j - 1u);
            if (dec->deliv_q[idx_prev].seq <= key.seq) {
                break;
            }
            dec->deliv_q[qidx(j)] = dec->deliv_q[idx_prev];
            --j;
        }
        dec->deliv_q[qidx(j)] = key;
    }
}

// Harvest any newly body-solved or flag-solved variables and publish all jointly solved ones!
// Strict 3-phase ordering guarantees all freed WaitFlag slots are released BEFORE any
// ring-pin relocation, DeliveryPin, or new WaitFlag allocation (zero transient OOB!).
void harvest_and_publish_joint(T32Decoder* dec, bool defensive_check = false) noexcept {
    // Step 0: Harvest singleton flags from flag_mat into var_meta (iterate active flag pivots only!).
    {
        Bit128 fm = dec->flag_active;
        while (!bit128_is_zero(fm)) {
            const uint32_t v = bit128_first_set(fm);
            bit128_clear(fm, v);
            if ((dec->var_meta[v].flags & kVarActive) == 0u ||
                (dec->var_meta[v].flags & kVarFlagSolved) != 0u) {
                continue;
            }
            const Bit128 r = load_flag_row(dec->flag_mat, dec->flag_row_words, v);
            if (bit128_is_single_bit(r)) {
                const uint8_t fval = bit128_test(dec->flag_rhs, v) ? 1u : 0u;
                dec->var_meta[v].flags |= kVarFlagSolved;
                if (fval != 0u) {
                    dec->var_meta[v].flags |= kVarFlagVal;
                } else {
                    dec->var_meta[v].flags &= static_cast<uint8_t>(~kVarFlagVal);
                }
                bit128_clear(dec->flag_active, v);
                bit128_clear(dec->flag_rhs, v);
                store_flag_row(dec->flag_mat, dec->flag_row_words, v, Bit128{});
            }
        }
    }
    dec->active_flag_pivots = bit128_popcount(dec->flag_active);

    const uint32_t prev_deliv_count = dec->deliv_count;

    // Phase 1: Publish all ALREADY body-solved & now flag-solved vars FIRST!
    {
        Bit128 am = dec->active_vars_mask;
        while (!bit128_is_zero(am)) {
            const uint32_t v = bit128_first_set(am);
            bit128_clear(am, v);
            T32VarMeta& vm = dec->var_meta[v];
            if ((vm.flags & kVarBodySolved) == 0u || (vm.flags & kVarFlagSolved) == 0u) {
                continue;
            }
            if (dec->deliv_count >= dec->deliv_cap) {
                break;
            }
            const uint8_t held_slot = vm.body_slot;
            if (held_slot >= kPendingBodySlots) {
                continue;
            }
            const uint8_t fval = ((vm.flags & kVarFlagVal) != 0u) ? 1u : 0u;
            size_t pkt_len = 0u;
            if (!t32_decode_body_for_dec(dec, dec_pending_body(dec, held_slot), fval, pkt_len)) {
                if (defensive_check) {
                    continue;
                }
                continue;
            }
            std::memcpy(dec->stage_body_tmp, dec_pending_body(dec, held_slot), kT32BodyBytes);
            // CRITICAL: free WaitFlag slot BEFORE dec_ring_store_if_not_older / DeliveryPin alloc!
            dec_free_pending(dec, held_slot);
            vm.body_slot = kInvalidU8;

            const uint64_t seq = vm.seq;
            uint32_t rslot = 0u;
            if (dec_ring_store_if_not_older(dec, seq, dec->stage_body_tmp, fval,
                                            static_cast<uint8_t>(pkt_len), true, rslot)) {
                dec_enqueue_delivery(dec, seq, static_cast<uint16_t>(rslot),
                                     T32DelivKind::Ring, static_cast<uint8_t>(pkt_len));
            } else {
                const uint8_t dslot = dec_alloc_pending(dec, T32PendingKind::DeliveryPin);
                if (dslot != kInvalidU8) {
                    std::memcpy(dec_pending_body(dec, dslot), dec->stage_body_tmp, kT32BodyBytes);
                    dec_enqueue_delivery(dec, seq, static_cast<uint16_t>(dslot),
                                         T32DelivKind::PendingBody, static_cast<uint8_t>(pkt_len));
                }
            }
            vm.seq = 0u;
            vm.body_piv_row = kInvalidU16;
            vm.flags = 0u;
            vm.body_slot = kInvalidU8;
            bit128_clear(dec->active_vars_mask, v);
            if (dec->active_vars > 0u) {
                --dec->active_vars;
            }
        }
    }

    // Phase 2: Publish all NEWLY jointly-solved vars (body singleton && flag solved)!
    {
        Bit128 am = dec->active_vars_mask;
        while (!bit128_is_zero(am)) {
            const uint32_t v = bit128_first_set(am);
            bit128_clear(am, v);
            T32VarMeta& vm = dec->var_meta[v];
            if ((vm.flags & kVarBodySolved) != 0u || (vm.flags & kVarFlagSolved) == 0u) {
                continue;
            }
            const uint16_t pr = vm.body_piv_row;
            if (pr == kInvalidU16 || dec->body_piv[pr].valid == 0u || !is_body_row_singleton(dec, pr)) {
                continue;
            }
            if (dec->deliv_count >= dec->deliv_cap) {
                break;
            }
            const uint8_t fval = ((vm.flags & kVarFlagVal) != 0u) ? 1u : 0u;
            size_t pkt_len = 0u;
            if (!t32_decode_body_for_dec(dec, dec_body_rhs(dec, pr), fval, pkt_len)) {
                continue;
            }
            const uint64_t seq = vm.seq;
            const uint32_t probe_rslot = fast_mod_ring_cap(seq, dec->ring_cap);
            const bool needs_pending =
                (dec->ring_meta[probe_rslot].valid != 0u && dec->ring_meta[probe_rslot].seq > seq) ||
                (dec->ring_meta[probe_rslot].valid != 0u && dec->ring_meta[probe_rslot].seq != seq &&
                 dec->ring_meta[probe_rslot].pinned != 0u);
            if (defensive_check && needs_pending && dec_count_free_pending(dec) == 0u) {
                continue;
            }

            const uint8_t* const rhs_ptr = dec_body_rhs(dec, pr);
            dec->body_piv[pr].valid = 0u;
            dec->body_piv[pr].piv_var = kInvalidU16;
            bit128_clear(dec->active_body_piv_mask, pr);
            dec_body_row(dec, pr)[v] = 0u;
            store_flag_row(dec->body_row_mask, dec->flag_row_words, pr, Bit128{});
            if (dec->active_body_pivots > 0u) {
                --dec->active_body_pivots;
            }

            uint32_t rslot = 0u;
            if (dec_ring_store_if_not_older(dec, seq, rhs_ptr, fval,
                                            static_cast<uint8_t>(pkt_len), true, rslot)) {
                dec_enqueue_delivery(dec, seq, static_cast<uint16_t>(rslot),
                                     T32DelivKind::Ring, static_cast<uint8_t>(pkt_len));
            } else {
                const uint8_t dslot = dec_alloc_pending(dec, T32PendingKind::DeliveryPin);
                if (dslot != kInvalidU8) {
                    std::memcpy(dec_pending_body(dec, dslot), rhs_ptr, kT32BodyBytes);
                    dec_enqueue_delivery(dec, seq, static_cast<uint16_t>(dslot),
                                         T32DelivKind::PendingBody, static_cast<uint8_t>(pkt_len));
                }
            }
            vm.seq = 0u;
            vm.body_piv_row = kInvalidU16;
            vm.flags = 0u;
            vm.body_slot = kInvalidU8;
            bit128_clear(dec->active_vars_mask, v);
            if (dec->active_vars > 0u) {
                --dec->active_vars;
            }
        }
    }

    // Phase 3: ONLY LAST allocate WaitFlag slots for body-only singletons whose flag is still unknown!
    if (dec->active_vars > 0u && dec->active_body_pivots > 0u) {
        Bit128 am = dec->active_vars_mask;
        while (!bit128_is_zero(am)) {
            const uint32_t v = bit128_first_set(am);
            bit128_clear(am, v);
            T32VarMeta& vm = dec->var_meta[v];
            if ((vm.flags & kVarBodySolved) != 0u || (vm.flags & kVarFlagSolved) != 0u) {
                continue;
            }
            const uint16_t pr = vm.body_piv_row;
            if (pr == kInvalidU16 || dec->body_piv[pr].valid == 0u || !is_body_row_singleton(dec, pr)) {
                continue;
            }
            const uint8_t pslot = dec_alloc_pending(dec, T32PendingKind::WaitFlag);
            if (pslot == kInvalidU8) {
                continue;
            }
            std::memcpy(dec_pending_body(dec, pslot), dec_body_rhs(dec, pr), kT32BodyBytes);
            dec->body_piv[pr].valid = 0u;
            dec->body_piv[pr].piv_var = kInvalidU16;
            bit128_clear(dec->active_body_piv_mask, pr);
            dec_body_row(dec, pr)[v] = 0u;
            store_flag_row(dec->body_row_mask, dec->flag_row_words, pr, Bit128{});
            if (dec->active_body_pivots > 0u) {
                --dec->active_body_pivots;
            }
            vm.body_piv_row = kInvalidU16;
            vm.flags |= kVarBodySolved;
            vm.body_slot = pslot;
        }
    }

    // Phase 4: Keep newly published delivery entries sorted by ascending seq!
    sort_deliv_tail_by_seq(dec, prev_deliv_count);
}

// Forward declaration for deferred replay.
serval_status_t ingest_t32_repair_core(T32Decoder* dec,
                                       uint64_t repair_ord,
                                       uint64_t newest_seq,
                                       const uint8_t body[64],
                                       uint8_t marker,
                                       bool allow_defer,
                                       bool* out_deferred = nullptr,
                                       bool did_prospective_project = false) noexcept;

// Internal helper: existentially project active variables strictly older than `expire_floor`
// out of BOTH body_mat (GF(2^32) RREF) and flag_mat (GF(2) RREF).
uint32_t project_t32_before(T32Decoder* dec, uint64_t expire_floor) noexcept;

[[nodiscard]] inline uint32_t t32_count_active_vars_before(const T32Decoder* dec, uint64_t floor_seq) noexcept {
    if (dec->active_vars == 0u || floor_seq == 0u) {
        return 0u;
    }
    uint32_t cnt = 0u;
    Bit128 am = dec->active_vars_mask;
    while (!bit128_is_zero(am)) {
        const uint32_t v = bit128_first_set(am);
        bit128_clear(am, v);
        if (dec->var_meta[v].seq < floor_seq) {
            ++cnt;
        }
    }
    return cnt;
}

[[nodiscard]] inline bool t32_has_expired_active_var(const T32Decoder* dec) noexcept {
    if (dec->active_vars == 0u || !dec->has_any_event ||
        dec->high_end <= static_cast<uint64_t>(dec->ring_cap)) {
        return false;
    }
    return t32_count_active_vars_before(dec, dec->high_end - static_cast<uint64_t>(dec->ring_cap)) > 0u;
}

// Post-commit / post-drain automatic expiration projection (strictly transactional: NEVER called
// during repair/source preflight or on rejected/deferred inputs! Eagerly projects < high_end - ring_cap
// whenever deliv_count == 0u, matching M2-DEC semantics so partial-capacity stalls cannot occur!).
void t32_auto_project_post_commit(T32Decoder* dec) noexcept {
    if (dec->active_vars == 0u || !dec->has_any_event || dec->deliv_count > 0u) {
        return;
    }
    if (dec->high_end > static_cast<uint64_t>(dec->ring_cap) && t32_has_expired_active_var(dec)) {
        (void)project_t32_before(dec, dec->high_end - static_cast<uint64_t>(dec->ring_cap));
    }
}

// Exact simulated ring-slot state mirroring dec_ring_store_if_not_older() + DeliveryPin fallback
// in exact harvest order (zero undercounts AND zero false overcounts!).
struct SimRingState {
    uint64_t seq[192]{};
    uint8_t  state[192]{};  // 0 = invalid, 1 = valid unpinned, 2 = valid pinned
    uint32_t ring_cap = 0u;

    void init_from(const T32Decoder* dec) noexcept {
        ring_cap = dec->ring_cap;
        for (uint32_t i = 0u; i < ring_cap; ++i) {
            if (dec->ring_meta[i].valid != 0u) {
                seq[i] = dec->ring_meta[i].seq;
                state[i] = (dec->ring_meta[i].pinned != 0u) ? 2u : 1u;
            } else {
                seq[i] = 0u;
                state[i] = 0u;
            }
        }
    }

    [[nodiscard]] uint32_t apply_store(uint64_t seq_in, bool pin_for_delivery) noexcept {
        const uint32_t slot = static_cast<uint32_t>(seq_in % static_cast<uint64_t>(ring_cap));
        if (state[slot] != 0u && seq[slot] > seq_in) {
            return pin_for_delivery ? 1u : 0u;
        }
        uint32_t used_pending = 0u;
        if (state[slot] == 2u && seq[slot] != seq_in) {
            used_pending = 1u;
        }
        seq[slot] = seq_in;
        state[slot] = pin_for_delivery ? 2u : 1u;
        return used_pending;
    }
};

// Outlined rare pending-slot capacity simulation (keeps ~1.8 KB SimRingState off hot stack frames).
SERVAL_NOINLINE serval_status_t sim_check_pending_overflow_repair(
    const T32Decoder* dec,
    uint32_t free_pending_now,
    const Bit128& post_phase1_pub,
    const Bit128& post_phase2_pub,
    uint32_t extra_pending_wait_flag,
    const uint64_t* new_var_seqs,
    const uint16_t* new_var_slots,
    uint32_t new_var_cnt) noexcept {
    auto seq_of_var = [&](uint32_t v) noexcept -> uint64_t {
        if ((dec->var_meta[v].flags & kVarActive) != 0u) {
            return dec->var_meta[v].seq;
        }
        for (uint32_t k = 0u; k < new_var_cnt; ++k) {
            if (new_var_slots[k] == v) {
                return new_var_seqs[k];
            }
        }
        return 0u;
    };
    SimRingState sim_ring{};
    sim_ring.init_from(dec);
    int32_t sim_free = static_cast<int32_t>(free_pending_now);
    bool used_deliv_pending = false;
    bool pending_overflow = false;
    Bit128 p1 = post_phase1_pub;
    while (!bit128_is_zero(p1)) {
        const uint32_t v = bit128_first_set(p1);
        bit128_clear(p1, v);
        ++sim_free;
        const uint32_t u_need = sim_ring.apply_store(seq_of_var(v), true);
        if (u_need > 0u) {
            used_deliv_pending = true;
            sim_free -= static_cast<int32_t>(u_need);
            if (sim_free < 0) {
                pending_overflow = true;
            }
        }
    }
    Bit128 p2 = post_phase2_pub;
    while (!bit128_is_zero(p2)) {
        const uint32_t v = bit128_first_set(p2);
        bit128_clear(p2, v);
        const uint32_t u_need = sim_ring.apply_store(seq_of_var(v), true);
        if (u_need > 0u) {
            used_deliv_pending = true;
            sim_free -= static_cast<int32_t>(u_need);
            if (sim_free < 0) {
                pending_overflow = true;
            }
        }
    }
    sim_free -= static_cast<int32_t>(extra_pending_wait_flag);
    if (sim_free < 0) {
        pending_overflow = true;
    }
    if (pending_overflow) {
        if ((used_deliv_pending || dec_has_delivery_pin_pending(dec)) && dec->deliv_count > 0u) {
            return SERVAL_STATUS_NEED_DRAIN;
        }
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    return SERVAL_STATUS_OK;
}

SERVAL_NOINLINE serval_status_t sim_check_pending_overflow_source(
    const T32Decoder* dec,
    uint32_t free_after_v,
    uint64_t seq,
    const Bit128& post_phase1_pub,
    const Bit128& post_phase2_pub,
    uint32_t extra_pending_wait) noexcept {
    SimRingState sim_ring{};
    sim_ring.init_from(dec);
    int32_t sim_free = static_cast<int32_t>(free_after_v);
    bool used_deliv_pending = false;
    bool pending_overflow = false;
    const uint32_t in_used = sim_ring.apply_store(seq, false);
    if (in_used > 0u) {
        used_deliv_pending = true;
        sim_free -= static_cast<int32_t>(in_used);
        if (sim_free < 0) {
            pending_overflow = true;
        }
    }
    Bit128 p1 = post_phase1_pub;
    while (!bit128_is_zero(p1)) {
        const uint32_t w_i = bit128_first_set(p1);
        bit128_clear(p1, w_i);
        ++sim_free;
        const uint32_t u_need = sim_ring.apply_store(dec->var_meta[w_i].seq, true);
        if (u_need > 0u) {
            used_deliv_pending = true;
            sim_free -= static_cast<int32_t>(u_need);
            if (sim_free < 0) {
                pending_overflow = true;
            }
        }
    }
    Bit128 p2 = post_phase2_pub;
    while (!bit128_is_zero(p2)) {
        const uint32_t w_i = bit128_first_set(p2);
        bit128_clear(p2, w_i);
        const uint32_t u_need = sim_ring.apply_store(dec->var_meta[w_i].seq, true);
        if (u_need > 0u) {
            used_deliv_pending = true;
            sim_free -= static_cast<int32_t>(u_need);
            if (sim_free < 0) {
                pending_overflow = true;
            }
        }
    }
    sim_free -= static_cast<int32_t>(extra_pending_wait);
    if (sim_free < 0) {
        pending_overflow = true;
    }
    if (pending_overflow) {
        if ((used_deliv_pending || dec_has_delivery_pin_pending(dec)) && dec->deliv_count > 0u) {
            return SERVAL_STATUS_NEED_DRAIN;
        }
        return SERVAL_STATUS_CAPACITY_EXCEEDED;
    }
    return SERVAL_STATUS_OK;
}

void replay_t32_deferred(T32Decoder* dec) noexcept {
    if (dec->def_count == 0u || dec->deliv_count > 0u) {
        return;
    }
    bool progressed = true;
    while (progressed && dec->def_count > 0u && dec->deliv_count == 0u) {
        progressed = false;
        // Order deferred entries by ascending (newest_seq, repair_ord) so earlier causal
        // repairs advance high_end / recover packets that unlock later deferred repairs!
        uint32_t order[64]{};
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < dec->def_cap && cnt < 64u; ++i) {
            if (dec->def_meta[i].valid != 0u) {
                order[cnt++] = i;
            }
        }
        for (uint32_t a = 1u; a < cnt; ++a) {
            const uint32_t key_idx = order[a];
            const uint64_t key_seq = dec->def_meta[key_idx].newest_seq;
            const uint64_t key_ord = dec->def_meta[key_idx].repair_ord;
            uint32_t b = a;
            while (b > 0u) {
                const uint32_t prev_idx = order[b - 1u];
                const uint64_t prev_seq = dec->def_meta[prev_idx].newest_seq;
                const uint64_t prev_ord = dec->def_meta[prev_idx].repair_ord;
                if (prev_seq < key_seq || (prev_seq == key_seq && prev_ord <= key_ord)) {
                    break;
                }
                order[b] = prev_idx;
                --b;
            }
            order[b] = key_idx;
        }

        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t i = order[k];
            if (dec->def_meta[i].valid == 0u) {
                continue;
            }
            const uint64_t r_ord = dec->def_meta[i].repair_ord;
            const uint64_t n_seq = dec->def_meta[i].newest_seq;
            const uint8_t  mkr   = dec->def_meta[i].marker;
            uint8_t body_copy[kT32BodyBytes];
            std::memcpy(body_copy, dec_def_body(dec, i), kT32BodyBytes);

            const serval_status_t st =
                ingest_t32_repair_core(dec, r_ord, n_seq, body_copy, mkr, false, nullptr);
            if (st == SERVAL_STATUS_OK ||
                st == SERVAL_STATUS_DEPENDENT_REPAIR ||
                st == SERVAL_STATUS_DUPLICATE_PACKET) {
                dec->def_meta[i].valid = 0u;
                if (dec->def_count > 0u) {
                    --dec->def_count;
                }
                progressed = true;
                break;
            } else if (st == SERVAL_STATUS_NEED_DRAIN) {
                return;
            } else if (st == SERVAL_STATUS_INCONSISTENT_EQUATION ||
                       st == SERVAL_STATUS_EXPIRED_UNRECOVERABLE) {
                // Bad/expired deferred repair: discard without mutating live solver state.
                dec->def_meta[i].valid = 0u;
                if (dec->def_count > 0u) {
                    --dec->def_count;
                }
            }
        }
    }
}

[[nodiscard]] inline uint64_t compute_t32_repair_digest(const T32Decoder* dec,
                                                        uint64_t win_end,
                                                        uint32_t lbl,
                                                        const uint8_t body[64],
                                                        uint8_t marker) noexcept {
    auto mix64 = [](uint64_t z) noexcept -> uint64_t {
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    };
    uint64_t h = mix64(dec->opts.session_epoch ^ load_le64(dec->opts.code_seed) ^ 0x5433324445445550ULL);
    h = mix64(h ^ win_end);
    h = mix64(h ^ ((static_cast<uint64_t>(lbl & 0x7Fu) << 8u) | static_cast<uint64_t>(marker)));
    for (size_t off = 0u; off < 64u; off += 8u) {
        h = mix64(h ^ load_le64(body + off));
    }
    return h;
}

// Returns:
//   0 : fresh (win_end, lbl) not yet ingested
//   1 : exact duplicate hit in 4-entry recent digest ring
//  -1 : conflicting payload hit in 4-entry recent digest ring
//   2 : (win_end, lbl) was already ingested, evicted from 4-entry ring -> verify via live linear algebra!
[[nodiscard]] inline int check_t32_endpoint_label(const T32Decoder* dec,
                                                  uint64_t win_end,
                                                  uint32_t lbl,
                                                  const uint8_t body[64],
                                                  uint8_t marker) noexcept {
    const uint32_t eslot = fast_mod_ring_cap(win_end, dec->ring_cap);
    if (SERVAL_LIKELY(dec->ep_win_end[eslot] != win_end || !bit128_test(load_flag_row(dec->ep_used, 2u, eslot), lbl))) {
        return 0;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (dec->recent_valid[i] != 0u &&
            dec->recent_win_end[i] == win_end &&
            dec->recent_lbl[i] == static_cast<uint8_t>(lbl)) {
            const uint64_t dig = compute_t32_repair_digest(dec, win_end, lbl, body, marker);
            return (dig == dec->recent_dig[i]) ? 1 : -1;
        }
    }
    return 2;
}

inline void record_t32_endpoint_label(T32Decoder* dec,
                                      uint64_t win_end,
                                      uint32_t lbl,
                                      const uint8_t body[64],
                                      uint8_t marker) noexcept {
    const uint32_t ring_cap = dec->ring_cap;
    const uint32_t eslot = fast_mod_ring_cap(win_end, ring_cap);
    if (dec->ep_win_end[eslot] != win_end) {
        dec->ep_win_end[eslot] = win_end;
        store_flag_row(dec->ep_used, 2u, eslot, Bit128{});
    }
    const uint32_t cslot = (dec->recent_cursor++) & 3u;
    dec->recent_win_end[cslot] = win_end;
    dec->recent_dig[cslot] = compute_t32_repair_digest(dec, win_end, lbl, body, marker);
    dec->recent_lbl[cslot] = static_cast<uint8_t>(lbl);
    dec->recent_valid[cslot] = 1u;

    Bit128 cur_u = load_flag_row(dec->ep_used, 2u, eslot);
    bit128_set(cur_u, lbl);
    store_flag_row(dec->ep_used, 2u, eslot, cur_u);
    ++dec->stats.labels_used;
}

serval_status_t ingest_t32_repair_core(T32Decoder* dec,
                                       uint64_t repair_ord,
                                       uint64_t newest_seq,
                                       const uint8_t body[64],
                                       uint8_t marker,
                                       bool allow_defer,
                                       bool* out_deferred,
                                       bool did_prospective_project) noexcept {
    if (out_deferred != nullptr) {
        *out_deferred = false;
    }
    const uint32_t W = dec->w;
    const uint32_t V = dec->v_max;
    const uint32_t U = dec->u_cap;
    const uint64_t win_end = newest_seq + 1u;
    const uint32_t lbl = static_cast<uint32_t>(repair_ord & 127u);

    // 1. Reject repairs whose entire window lies strictly past the active reorder retention horizon,
    //    then check exact per-endpoint (win_end, lbl) duplicate/contradiction history across the reorder window.
    if (dec->has_any_event &&
        dec->high_end > static_cast<uint64_t>(dec->ring_cap) &&
        win_end <= dec->high_end - static_cast<uint64_t>(dec->ring_cap)) {
        return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
    }
    const int dup_chk = check_t32_endpoint_label(dec, win_end, lbl, body, marker);
    const bool seen_ep_lbl = (dup_chk == 2);
    if (SERVAL_UNLIKELY(dup_chk == 1 || dup_chk == -1)) {
        if (dup_chk > 0) {
            return SERVAL_STATUS_DUPLICATE_PACKET;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }
    if (allow_defer && dec->def_count > 0u) {
        for (uint32_t i = 0u; i < dec->def_cap; ++i) {
            if (dec->def_meta[i].valid == 0u) {
                continue;
            }
            if ((dec->def_meta[i].repair_ord & 127u) == lbl &&
                dec->def_meta[i].newest_seq == newest_seq) {
                if (dec->def_meta[i].marker == marker &&
                    std::memcmp(dec_def_body(dec, i), body, kT32BodyBytes) == 0) {
                    return SERVAL_STATUS_DUPLICATE_PACKET;
                }
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        }
    }
    const uint64_t win_start = (win_end > static_cast<uint64_t>(W))
                                   ? (win_end - static_cast<uint64_t>(W))
                                   : 0u;

    // Pre-scan free variable slots via Bit128 complement (O(1) per allocation, zero 0..V scan!).
    uint64_t new_var_seqs[128];
    uint16_t new_var_slots[128];
    uint32_t new_var_cnt = 0u;
    uint16_t flag_unk_vars[128];
    uint8_t  flag_unk_coeff[128];
    uint32_t flag_unk_cnt = 0u;
    uint8_t  stage_marker = marker;
    uint16_t p_body = kInvalidU16;
    bool     body_adds_rank = false;

    Bit128 free_v_mask{};
    if (V <= 64u) {
        const uint64_t full = (V == 64u) ? ~uint64_t{0u} : ((1ULL << V) - 1ULL);
        free_v_mask.lo = full & ~dec->active_vars_mask.lo;
    } else {
        free_v_mask.lo = ~dec->active_vars_mask.lo;
        const uint64_t full_hi = (V == 128u) ? ~uint64_t{0u} : ((1ULL << (V - 64u)) - 1ULL);
        free_v_mask.hi = full_hi & ~dec->active_vars_mask.hi;
    }

    // Batch ALL known-ring + body-solved-pending contributions into ONE indexed matmul_gf32 call!
    const uint8_t* known_srcs[128];
    uint8_t known_z[128];
    uint32_t known_cnt = 0u;
    Bit128 stage_body_mask{};
    Bit128 new_vars_mask{};
    uint16_t min_body_v = kInvalidU16;
    uint8_t  min_body_z = 0u;

    const uint32_t ring_cap = dec->ring_cap;
    uint32_t rslot = fast_mod_ring_cap(win_start, ring_cap);
    uint32_t y_s = static_cast<uint32_t>(win_start & static_cast<uint64_t>(dec->p_phys - 1u));
    const uint32_t w_mask = dec->p_phys - 1u;

    const T32DecRingMeta* const rmeta = dec->ring_meta;
    const uint8_t* const rbody = dec_ring_ptr(dec, 0u);
    for (uint64_t s = win_start; s < win_end; ++s) {
        const uint32_t z = (lbl ^ y_s) & 127u;
        const uint32_t cur_rslot = rslot;
        if (SERVAL_UNLIKELY(++rslot == ring_cap)) rslot = 0u;
        y_s = (y_s + 1u) & w_mask;

        const T32DecRingMeta& rm = rmeta[cur_rslot];
        if (SERVAL_LIKELY(rm.valid != 0u && rm.seq == s)) {
            known_srcs[known_cnt] = rbody + static_cast<size_t>(cur_rslot) * kT32BodyBytes;
            known_z[known_cnt] = static_cast<uint8_t>(z);
            ++known_cnt;
            if (rm.flag != 0u) {
                stage_marker = static_cast<uint8_t>(stage_marker ^ kTinyTables.marker_inv_gf8[z]);
            }
            continue;
        }
        const uint8_t c8 = kTinyTables.marker_inv_gf8[z];

        const uint32_t c32 = kTinyTables.c32[z];
        const uint16_t v = (dec->active_vars != 0u) ? dec_find_var(dec, s) : kInvalidU16;
        if (v != kInvalidU16) {
            const T32VarMeta& vm = dec->var_meta[v];
            if ((vm.flags & kVarBodySolved) != 0u) {
                known_srcs[known_cnt] = dec_pending_body(dec, vm.body_slot);
                known_z[known_cnt] = static_cast<uint8_t>(z);
                ++known_cnt;
            } else {
                const uint32_t cur_c = bit128_test(stage_body_mask, v) ? dec->stage_body_row[v] : 0u;
                const uint32_t nv = cur_c ^ c32;
                dec->stage_body_row[v] = nv;
                bit128_set_val(stage_body_mask, v, nv != 0u ? 1u : 0u);
                if (v < min_body_v) {
                    min_body_v = v;
                    min_body_z = static_cast<uint8_t>(z);
                }
            }
            if ((vm.flags & kVarFlagSolved) != 0u) {
                if ((vm.flags & kVarFlagVal) != 0u) {
                    stage_marker = static_cast<uint8_t>(stage_marker ^ c8);
                }
            } else {
                flag_unk_vars[flag_unk_cnt] = v;
                flag_unk_coeff[flag_unk_cnt] = c8;
                ++flag_unk_cnt;
            }
            continue;
        }

        // Neither in ring nor in var_meta: check if strictly expired past ring horizon!
        if (dec->has_any_event &&
            dec->high_end > static_cast<uint64_t>(ring_cap) &&
            s < dec->high_end - static_cast<uint64_t>(ring_cap)) {
            if (SERVAL_UNLIKELY(seen_ep_lbl)) {
                return SERVAL_STATUS_DUPLICATE_PACKET;
            }
            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
        }

        // Brand-new missing variable!
        if (bit128_is_zero(free_v_mask)) {
            // [A-R2-P1-1] If future out-of-order repair exceeds V right now, defer if Q allows
            // (zero solver mutation and zero label reservation — returns before step 6!).
            if (allow_defer && dec->has_any_event && win_end > dec->high_end &&
                dec->def_count < dec->def_cap) {
                for (uint32_t i = 0u; i < dec->def_cap; ++i) {
                    if (dec->def_meta[i].valid == 0u) {
                        std::memcpy(dec_def_body(dec, i), body, kT32BodyBytes);
                        dec->def_meta[i].repair_ord = static_cast<uint32_t>(repair_ord & 127u);
                        dec->def_meta[i].newest_seq = newest_seq;
                        dec->def_meta[i].marker = marker;
                        dec->def_meta[i].valid = 1u;
                        ++dec->def_count;
                        if (out_deferred != nullptr) {
                            *out_deferred = true;
                        }
                        return SERVAL_STATUS_DEFERRED;
                    }
                }
            }
            const uint64_t cand_floor =
                (win_end > static_cast<uint64_t>(ring_cap)) ? (win_end - static_cast<uint64_t>(ring_cap)) : 0u;
            const uint64_t cur_floor =
                (dec->has_any_event && dec->high_end > static_cast<uint64_t>(ring_cap))
                    ? (dec->high_end - static_cast<uint64_t>(ring_cap))
                    : 0u;
            const uint64_t eff_floor = (cand_floor > cur_floor) ? cand_floor : cur_floor;
            const uint32_t exp_cnt = t32_count_active_vars_before(dec, eff_floor);
            if (exp_cnt > 0u) {
                if (dec->deliv_count > 0u) {
                    return SERVAL_STATUS_NEED_DRAIN;
                }
                if (!did_prospective_project) {
                    uint32_t rem_new_vars = 0u;
                    uint32_t surv_var_refs = 0u;
                    Bit128 sb_check = stage_body_mask;
                    while (!bit128_is_zero(sb_check)) {
                        const uint32_t sv = bit128_first_set(sb_check);
                        bit128_clear(sb_check, sv);
                        if (!bit128_test(new_vars_mask, sv) && dec->var_meta[sv].seq >= eff_floor) {
                            ++surv_var_refs;
                        }
                    }
                    uint32_t p_rslot = cur_rslot;
                    uint32_t p_ys = (y_s - 1u) & w_mask;
                    uint8_t p_marker = stage_marker;
                    const uint8_t* p_known_srcs[128];
                    uint8_t p_known_z[128];
                    uint32_t p_known_cnt = known_cnt;
                    for (uint32_t ki = 0u; ki < known_cnt; ++ki) {
                        p_known_srcs[ki] = known_srcs[ki];
                        p_known_z[ki] = known_z[ki];
                    }
                    uint8_t sole_z = min_body_z;
                    uint8_t sole_flag_c8 = (flag_unk_cnt > 0u) ? flag_unk_coeff[0] : 0u;
                    uint32_t p_flag_unk_cnt = flag_unk_cnt;

                    for (uint64_t s2 = s; s2 < win_end; ++s2) {
                        const uint32_t z2 = (lbl ^ p_ys) & 127u;
                        const uint32_t cr2 = p_rslot;
                        if (SERVAL_UNLIKELY(++p_rslot == ring_cap)) p_rslot = 0u;
                        p_ys = (p_ys + 1u) & w_mask;
                        const T32DecRingMeta& rm2 = rmeta[cr2];
                        if (rm2.valid != 0u && rm2.seq == s2) {
                            p_known_srcs[p_known_cnt] = rbody + static_cast<size_t>(cr2) * kT32BodyBytes;
                            p_known_z[p_known_cnt] = static_cast<uint8_t>(z2);
                            ++p_known_cnt;
                            if (rm2.flag != 0u) {
                                p_marker = static_cast<uint8_t>(p_marker ^ kTinyTables.marker_inv_gf8[z2]);
                            }
                            continue;
                        }
                        const uint16_t v2 = (dec->active_vars != 0u) ? dec_find_var(dec, s2) : kInvalidU16;
                        if (v2 != kInvalidU16) {
                            const T32VarMeta& vm2 = dec->var_meta[v2];
                            if ((vm2.flags & kVarBodySolved) != 0u) {
                                p_known_srcs[p_known_cnt] = dec_pending_body(dec, vm2.body_slot);
                                p_known_z[p_known_cnt] = static_cast<uint8_t>(z2);
                                ++p_known_cnt;
                            } else if (vm2.seq >= eff_floor) {
                                ++surv_var_refs;
                            }
                            continue;
                        }
                        if (cur_floor > 0u && s2 < cur_floor) {
                            if (SERVAL_UNLIKELY(seen_ep_lbl)) {
                                return SERVAL_STATUS_DUPLICATE_PACKET;
                            }
                            return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
                        }
                        ++rem_new_vars;
                        sole_z = static_cast<uint8_t>(z2);
                        const uint8_t c8_2 = kTinyTables.marker_inv_gf8[z2];
                        if (dec->opts.max_source_bytes < kT32BodyBytes || dec->opts.fixed_size != 0u) {
                            if (dec->opts.fixed_size != 0u && dec->opts.max_source_bytes == kT32BodyBytes) {
                                p_marker = static_cast<uint8_t>(p_marker ^ c8_2);
                            }
                        } else {
                            sole_flag_c8 = c8_2;
                            ++p_flag_unk_cnt;
                        }
                    }

                    const uint32_t total_new_needed = new_var_cnt + rem_new_vars;
                    const uint32_t init_free_v = V - dec->active_vars;
                    if (total_new_needed <= init_free_v + exp_cnt) {
                        if (surv_var_refs == 0u && total_new_needed == 1u) {
                            if (SERVAL_UNLIKELY(seen_ep_lbl)) {
                                ++dec->stats.inconsistent_rejected;
                                return SERVAL_STATUS_INCONSISTENT_EQUATION;
                            }
                            uint8_t fval = 0u;
                            if (p_flag_unk_cnt == 0u) {
                                if (p_marker != 0u) {
                                    ++dec->stats.inconsistent_rejected;
                                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                                }
                                fval = (dec->opts.fixed_size != 0u && dec->opts.max_source_bytes == kT32BodyBytes) ? 1u : 0u;
                            } else {
                                if (p_marker != 0u && p_marker != sole_flag_c8) {
                                    ++dec->stats.inconsistent_rejected;
                                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                                }
                                fval = (p_marker != 0u) ? 1u : 0u;
                            }
                            std::memcpy(dec->stage_body_rhs, body, kT32BodyBytes);
                            if (p_known_cnt > 0u) {
                                batch_matmul_gf32_64b_indexed(*dec->kt, dec->stage_body_rhs, p_known_srcs, p_known_z, p_known_cnt, true);
                            }
                            const uint32_t inv_p = kT32ShiftT ^ static_cast<uint32_t>(sole_z);
                            t32_scale_64b(*dec->kt, dec->stage_body_rhs, dec->stage_body_rhs, inv_p, false);
                            size_t pkt_len = 0u;
                            if (!t32_decode_body_for_dec(dec, dec->stage_body_rhs, fval, pkt_len)) {
                                ++dec->stats.inconsistent_rejected;
                                return SERVAL_STATUS_INCONSISTENT_EQUATION;
                            }
                        }
                        (void)project_t32_before(dec, eff_floor);
                        return ingest_t32_repair_core(
                            dec, repair_ord, newest_seq, body, marker, allow_defer, out_deferred, true);
                    }
                }
            }
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }

        const uint16_t slot_v = static_cast<uint16_t>(bit128_first_set(free_v_mask));
        bit128_clear(free_v_mask, slot_v);
        new_var_seqs[new_var_cnt] = s;
        new_var_slots[new_var_cnt] = slot_v;
        ++new_var_cnt;
        bit128_set(new_vars_mask, slot_v);

        dec->stage_body_row[slot_v] = c32;
        bit128_set(stage_body_mask, slot_v);
        if (slot_v < min_body_v) {
            min_body_v = slot_v;
            min_body_z = static_cast<uint8_t>(z);
        }
        if (dec->opts.max_source_bytes < kT32BodyBytes || dec->opts.fixed_size != 0u) {
            if (dec->opts.fixed_size != 0u && dec->opts.max_source_bytes == kT32BodyBytes) {
                stage_marker = static_cast<uint8_t>(stage_marker ^ c8);
            }
        } else {
            flag_unk_vars[flag_unk_cnt] = slot_v;
            flag_unk_coeff[flag_unk_cnt] = c8;
            ++flag_unk_cnt;
        }
    }

    // Fast O(1) direct-solve path when solver is empty and 0 or 1 unknowns exist in window!
    // Exact shifted-Cauchy inverse: inv(c32[z]) == 0x80000000u ^ z (zero gf32_inv_log, zero RREF/harvest!).
    if (dec->active_vars == 0u && new_var_cnt <= 1u) {
        if (new_var_cnt == 0u) {
            if (stage_marker != 0u) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            std::memcpy(dec->stage_body_rhs, body, kT32BodyBytes);
            if (known_cnt > 0u) {
                batch_matmul_gf32_64b_indexed(*dec->kt, dec->stage_body_rhs, known_srcs, known_z, known_cnt, true);
            }
            if (!bytes_all_zero_64(dec->stage_body_rhs)) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            if (SERVAL_UNLIKELY(seen_ep_lbl)) {
                return SERVAL_STATUS_DUPLICATE_PACKET;
            }
            record_t32_endpoint_label(dec, win_end, lbl, body, marker);
            if (!dec->has_any_event || win_end > dec->high_end) {
                dec->has_any_event = true;
                dec->high_end = win_end;
            }
            ++dec->stats.dependent_repairs;
            return SERVAL_STATUS_DEPENDENT_REPAIR;
        }
        if (SERVAL_UNLIKELY(seen_ep_lbl)) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        // new_var_cnt == 1u: exact 1-unknown direct transactional solve!
        uint8_t fval = 0u;
        if (flag_unk_cnt == 0u) {
            if (stage_marker != 0u) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            fval = (dec->opts.fixed_size != 0u && dec->opts.max_source_bytes == kT32BodyBytes) ? 1u : 0u;
        } else {
            const uint8_t c8 = flag_unk_coeff[0];
            if (stage_marker != 0u && stage_marker != c8) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
            fval = (stage_marker != 0u) ? 1u : 0u;
        }
        std::memcpy(dec->stage_body_rhs, body, kT32BodyBytes);
        if (known_cnt > 0u) {
            batch_matmul_gf32_64b_indexed(*dec->kt, dec->stage_body_rhs, known_srcs, known_z, known_cnt, true);
        }
        const uint32_t inv_p = kT32ShiftT ^ static_cast<uint32_t>(min_body_z);
        t32_scale_64b(*dec->kt, dec->stage_body_rhs, dec->stage_body_rhs, inv_p, false);
        size_t pkt_len = 0u;
        if (!t32_decode_body_for_dec(dec, dec->stage_body_rhs, fval, pkt_len)) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        if (dec->deliv_count + 1u > dec->deliv_cap) {
            return SERVAL_STATUS_NEED_DRAIN;
        }
        const uint64_t s0 = new_var_seqs[0];
        const uint32_t probe_rslot = fast_mod_ring_cap(s0, ring_cap);
        const bool needs_pending =
            (dec->ring_meta[probe_rslot].valid != 0u && dec->ring_meta[probe_rslot].seq > s0) ||
            (dec->ring_meta[probe_rslot].valid != 0u && dec->ring_meta[probe_rslot].seq != s0 &&
             dec->ring_meta[probe_rslot].pinned != 0u);
        if (needs_pending && dec_count_free_pending(dec) == 0u) {
            if (dec->deliv_count > 0u) {
                return SERVAL_STATUS_NEED_DRAIN;
            }
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        // Atomic direct commit!
        record_t32_endpoint_label(dec, win_end, lbl, body, marker);
        if (!dec->has_any_event || win_end > dec->high_end) {
            dec->has_any_event = true;
            dec->high_end = win_end;
        }
        uint32_t stored_slot = 0u;
        if (dec_ring_store_if_not_older(dec, s0, dec->stage_body_rhs, fval,
                                        static_cast<uint8_t>(pkt_len), true, stored_slot)) {
            dec_enqueue_delivery(dec, s0, static_cast<uint16_t>(stored_slot),
                                 T32DelivKind::Ring, static_cast<uint8_t>(pkt_len));
        } else {
            const uint8_t dslot = dec_alloc_pending(dec, T32PendingKind::DeliveryPin);
            if (dslot != kInvalidU8) {
                std::memcpy(dec_pending_body(dec, dslot), dec->stage_body_rhs, kT32BodyBytes);
                dec_enqueue_delivery(dec, s0, static_cast<uint16_t>(dslot),
                                     T32DelivKind::PendingBody, static_cast<uint8_t>(pkt_len));
            }
        }
        return SERVAL_STATUS_OK;
    }

    // Apply all known-packet contributions in ONE indexed matmul_gf32 call!
    std::memcpy(dec->stage_body_rhs, body, kT32BodyBytes);
    if (known_cnt > 0u) {
        batch_matmul_gf32_64b_indexed(*dec->kt, dec->stage_body_rhs, known_srcs, known_z, known_cnt, true);
    }

    // Hoist GF(2^16) log/exp table reference once for all scalar GF(2^32) ops in this repair.
    const auto& tbl16 = serval::gf16_log_exp_tables();

    // 3. Body GF(2^32) Reduction Preflight (NON-MUTATING on live body_mat / body_rhs; sparse bitsets!).
    uint32_t total_red = 0u;
    if (!bit128_is_zero(dec->active_body_piv_mask)) {
        uint32_t red_cnt = 0u;
        const uint8_t* red_srcs[32];
        uint32_t red_facs[32];
        Bit128 pm = dec->active_body_piv_mask;
        while (!bit128_is_zero(pm)) {
            const uint32_t r = bit128_first_set(pm);
            bit128_clear(pm, r);
            const uint16_t pv = dec->body_piv[r].piv_var;
            if (!bit128_test(stage_body_mask, pv)) {
                continue;
            }
            const uint32_t fac = dec->stage_body_row[pv];
            const uint32_t* prow = dec_body_row(dec, r);
            dec->stage_body_row[pv] = 0u;
            bit128_clear(stage_body_mask, pv);

            Bit128 rm = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
            bit128_clear(rm, pv);
            while (!bit128_is_zero(rm)) {
                const uint32_t v = bit128_first_set(rm);
                bit128_clear(rm, v);
                const uint32_t prev = bit128_test(stage_body_mask, v) ? dec->stage_body_row[v] : 0u;
                const uint32_t nv = prev ^ serval::gf32_mul_log_with_tables(fac, prow[v], tbl16);
                dec->stage_body_row[v] = nv;
                bit128_set_val(stage_body_mask, v, nv != 0u ? 1u : 0u);
            }
            red_srcs[red_cnt] = dec_body_rhs(dec, r);
            red_facs[red_cnt] = fac;
            ++total_red;
            if (++red_cnt == 32u) {
                batch_matmul_gf32_64b(*dec->kt, dec->stage_body_rhs, red_srcs, red_facs, red_cnt, true);
                red_cnt = 0u;
            }
        }
        if (red_cnt > 0u) {
            batch_matmul_gf32_64b(*dec->kt, dec->stage_body_rhs, red_srcs, red_facs, red_cnt, true);
        }
    }

    if (!bit128_is_zero(stage_body_mask)) {
        p_body = static_cast<uint16_t>(bit128_first_set(stage_body_mask));
    }

    if (p_body == kInvalidU16) {
        if (!bytes_all_zero_64(dec->stage_body_rhs)) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
    } else {
        if (dec->active_body_pivots >= U) {
            const uint64_t cand_floor =
                (win_end > static_cast<uint64_t>(ring_cap)) ? (win_end - static_cast<uint64_t>(ring_cap)) : 0u;
            const uint64_t cur_floor =
                (dec->has_any_event && dec->high_end > static_cast<uint64_t>(ring_cap))
                    ? (dec->high_end - static_cast<uint64_t>(ring_cap))
                    : 0u;
            const uint64_t eff_floor = (cand_floor > cur_floor) ? cand_floor : cur_floor;
            if (t32_count_active_vars_before(dec, eff_floor) > 0u) {
                if (dec->deliv_count > 0u) {
                    return SERVAL_STATUS_NEED_DRAIN;
                }
                if (!did_prospective_project && !(allow_defer && dec->has_any_event && win_end > dec->high_end && dec->def_count < dec->def_cap)) {
                    (void)project_t32_before(dec, eff_floor);
                    if (dec->active_body_pivots < U) {
                        return ingest_t32_repair_core(
                            dec, repair_ord, newest_seq, body, marker, allow_defer, out_deferred, true);
                    }
                }
            }
            return SERVAL_STATUS_CAPACITY_EXCEEDED;
        }
        body_adds_rank = true;
        // When red_cnt == 0, stage_body_row[p_body] is raw c32[min_body_z], so inv_p = kT32ShiftT ^ min_body_z!
        const uint32_t inv_p = (total_red == 0u)
                                   ? (kT32ShiftT ^ static_cast<uint32_t>(min_body_z))
                                   : serval::gf32_inv_log(dec->stage_body_row[p_body]);
        Bit128 sm = stage_body_mask;
        while (!bit128_is_zero(sm)) {
            const uint32_t v = bit128_first_set(sm);
            bit128_clear(sm, v);
            dec->stage_body_row[v] =
                (v == p_body) ? 1u : serval::gf32_mul_log_with_tables(dec->stage_body_row[v], inv_p, tbl16);
        }
        t32_scale_64b(*dec->kt, dec->stage_body_rhs, dec->stage_body_rhs, inv_p, false);
    }

    // 4. 8-Equation GF(2) Flag Reduction Preflight on stage_flag_mat (sparse active copy, NON-MUTATING!).
    Bit128 stage_flag_active = dec->flag_active;
    Bit128 stage_flag_rhs = dec->flag_rhs;
    bool flag_adds_rank = false;

    if (flag_unk_cnt == 0u) {
        if (stage_marker != 0u) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
    } else {
        bool flag_handled_fast = false;
        if (flag_unk_cnt <= 4u) {
            // Exact O(2^m) rank-full GF(2)^8 solve for m in {1..4}: verifies linear independence
            // across all 2^m - 1 nonempty subsets and solves all 8 bit-equations simultaneously!
            uint8_t span_xor[16];
            span_xor[0] = 0u;
            for (uint32_t k = 0u; k < flag_unk_cnt; ++k) {
                const uint32_t half = 1u << k;
                const uint8_t ck = flag_unk_coeff[k];
                for (uint32_t j = 0u; j < half; ++j) {
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(j));
#endif
                    span_xor[half + j] = static_cast<uint8_t>(span_xor[j] ^ ck);
                }
            }
            const uint32_t total = 1u << flag_unk_cnt;
            bool lin_indep = true;
            int match_mask = (stage_marker == 0u) ? 0 : -1;
            for (uint32_t mask = 1u; mask < total; ++mask) {
                const uint8_t val = span_xor[mask];
                if (val == 0u) {
                    lin_indep = false;
                    break;
                }
                if (val == stage_marker) {
                    match_mask = static_cast<int>(mask);
                }
            }
            if (lin_indep) {
                if (match_mask < 0) {
                    ++dec->stats.inconsistent_rejected;
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
                if (bit128_is_zero(dec->flag_active)) {
                    for (uint32_t k = 0u; k < flag_unk_cnt; ++k) {
                        const uint16_t vk = flag_unk_vars[k];
                        Bit128 row_mask{};
                        bit128_set(row_mask, vk);
                        store_flag_row(dec->stage_flag_mat, dec->flag_row_words, vk, row_mask);
                        bit128_set(stage_flag_active, vk);
                        if (((match_mask >> k) & 1) != 0) {
                            bit128_set(stage_flag_rhs, vk);
                        }
                    }
                    flag_adds_rank = true;
                } else {
                    copy_active_flag_rows(dec->stage_flag_mat, dec->flag_mat, dec->flag_row_words, dec->flag_active);
                    for (uint32_t k = 0u; k < flag_unk_cnt; ++k) {
                        Bit128 unit_mask{};
                        bit128_set(unit_mask, flag_unk_vars[k]);
                        const uint8_t rhs_k = static_cast<uint8_t>((match_mask >> k) & 1);
                        const int res = stage_flag_insert_eq(dec->stage_flag_mat, dec->flag_row_words,
                                                             stage_flag_active, stage_flag_rhs, unit_mask, rhs_k);
                        if (res < 0) {
                            ++dec->stats.inconsistent_rejected;
                            return SERVAL_STATUS_INCONSISTENT_EQUATION;
                        }
                        if (res > 0) {
                            flag_adds_rank = true;
                        }
                    }
                }
                flag_handled_fast = true;
            }
        }
        if (!flag_handled_fast) {
            copy_active_flag_rows(dec->stage_flag_mat, dec->flag_mat, dec->flag_row_words, dec->flag_active);
            for (uint32_t b = 0u; b < 8u; ++b) {
                Bit128 row_mask{};
                for (uint32_t k = 0u; k < flag_unk_cnt; ++k) {
                    if (((flag_unk_coeff[k] >> b) & 1u) != 0u) {
                        bit128_set(row_mask, flag_unk_vars[k]);
                    }
                }
                const uint8_t rhs_b = static_cast<uint8_t>((stage_marker >> b) & 1u);
                const int res = stage_flag_insert_eq(dec->stage_flag_mat, dec->flag_row_words,
                                                     stage_flag_active, stage_flag_rhs, row_mask, rhs_b);
                if (res < 0) {
                    ++dec->stats.inconsistent_rejected;
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
                if (res > 0) {
                    flag_adds_rank = true;
                }
            }
        }
    }

    if (SERVAL_UNLIKELY(seen_ep_lbl)) {
        if (new_var_cnt > 0u || body_adds_rank || flag_adds_rank) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
        return SERVAL_STATUS_DUPLICATE_PACKET;
    }

    // 5. Joint 0x01 Framing Validation & Pending/Delivery Capacity Preflight BEFORE Commit!
    Bit128 post_body_solved{};
    Bit128 already_body_singleton{};
    {
        Bit128 am = dec->active_vars_mask;
        while (!bit128_is_zero(am)) {
            const uint32_t v = bit128_first_set(am);
            bit128_clear(am, v);
            if ((dec->var_meta[v].flags & kVarBodySolved) != 0u) {
                bit128_set(post_body_solved, v);
            } else if (dec->var_meta[v].body_piv_row != kInvalidU16 &&
                       is_body_row_singleton(dec, dec->var_meta[v].body_piv_row)) {
                bit128_set(post_body_solved, v);
                bit128_set(already_body_singleton, v);
            }
        }
    }
    if (body_adds_rank) {
        Bit128 stage_free = stage_body_mask;
        bit128_clear(stage_free, p_body);
        const bool stage_is_single = bit128_is_zero(stage_free);
        if (stage_is_single) {
            bit128_set(post_body_solved, p_body);
        }

        Bit128 pm = dec->active_body_piv_mask;
        while (!bit128_is_zero(pm)) {
            const uint32_t r = bit128_first_set(pm);
            bit128_clear(pm, r);
            const Bit128 rmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
            if (!bit128_test(rmask, p_body)) {
                continue;
            }
            const uint16_t pv = dec->body_piv[r].piv_var;
            if (stage_is_single) {
                Bit128 cand = rmask;
                bit128_clear(cand, pv);
                bit128_clear(cand, p_body);
                if (bit128_is_zero(cand)) {
                    bit128_set(post_body_solved, pv);
                }
                continue;
            }
            const uint32_t* prow = dec_body_row(dec, r);
            const uint32_t fac = prow[p_body];
            Bit128 cand = Bit128{rmask.lo | stage_free.lo, rmask.hi | stage_free.hi};
            bit128_clear(cand, pv);
            bit128_clear(cand, p_body);
            bool becomes_single = true;
            while (!bit128_is_zero(cand)) {
                const uint32_t v = bit128_first_set(cand);
                bit128_clear(cand, v);
                const uint32_t p_v = bit128_test(rmask, v) ? prow[v] : 0u;
                const uint32_t s_v = bit128_test(stage_free, v)
                                         ? serval::gf32_mul_log_with_tables(fac, dec->stage_body_row[v], tbl16)
                                         : 0u;
                if ((p_v ^ s_v) != 0u) {
                    becomes_single = false;
                    break;
                }
            }
            if (becomes_single) {
                bit128_set(post_body_solved, pv);
            }
        }
    }

    // Validate 0x01 framing on ALL jointly-solved variables AND run exact harvest-order
    // ring/pending capacity simulation ONLY when free_pending < phase2_pub_cnt + extra_pending_wait_flag!
    uint32_t newly_publishable = 0u;
    uint32_t phase2_pub_cnt = 0u;
    uint32_t extra_pending_wait_flag = 0u;
    Bit128 post_phase1_pub{};
    Bit128 post_phase2_pub{};

    // Cache up to 4 preflight-computed back-substituted RHS rows so Commit skips duplicate t32_scale_64b,
    // and capture up to 5 validated Phase-2 recoveries for zero-roundtrip complete-burst commit!
    alignas(16) uint8_t pre_rhs[4][kT32BodyBytes];
    uint16_t pre_row[4];
    uint32_t pre_cnt = 0u;

    const uint8_t* pub_body[5];
    uint64_t       pub_seq[5];
    uint8_t        pub_flag[5];
    uint8_t        pub_len[5];
    uint32_t       pub_cnt = 0u;
    bool           pub_cache_valid = true;

    auto seq_of_var = [&](uint32_t v) noexcept -> uint64_t {
        if ((dec->var_meta[v].flags & kVarActive) != 0u) {
            return dec->var_meta[v].seq;
        }
        for (uint32_t k = 0u; k < new_var_cnt; ++k) {
            if (new_var_slots[k] == v) {
                return new_var_seqs[k];
            }
        }
        return 0u;
    };

    {
        Bit128 pb = post_body_solved;
        while (!bit128_is_zero(pb)) {
            const uint32_t v = bit128_first_set(pb);
            bit128_clear(pb, v);
            const bool was_body_solved =
                (dec->var_meta[v].flags & kVarActive) != 0u &&
                (dec->var_meta[v].flags & kVarBodySolved) != 0u;
            const bool was_singleton = bit128_test(already_body_singleton, v);
            uint8_t fval = 0u;
            const uint64_t* const active_flag_mat =
                (flag_unk_cnt == 0u) ? dec->flag_mat : dec->stage_flag_mat;
            const bool has_flag = stage_flag_is_solved(dec, active_flag_mat,
                                                       stage_flag_active, stage_flag_rhs, v, fval);
            if (!has_flag) {
                if (!was_body_solved && !was_singleton) {
                    ++extra_pending_wait_flag;
                }
                continue;
            }

            const uint8_t* cand_body = nullptr;
            if (was_body_solved) {
                cand_body = dec_pending_body(dec, dec->var_meta[v].body_slot);
            } else if (was_singleton) {
                cand_body = dec_body_rhs(dec, dec->var_meta[v].body_piv_row);
            } else if (body_adds_rank && v == p_body) {
                cand_body = dec->stage_body_rhs;
            } else {
                const uint16_t pr = dec->var_meta[v].body_piv_row;
                const uint32_t fac = dec_body_row(dec, pr)[p_body];
                uint8_t* dst_pre = (pre_cnt < 4u) ? pre_rhs[pre_cnt] : dec->stage_body_tmp;
                if (pre_cnt >= 4u) {
                    pub_cache_valid = false;
                }
                std::memcpy(dst_pre, dec_body_rhs(dec, pr), kT32BodyBytes);
                t32_scale_64b(*dec->kt, dst_pre, dec->stage_body_rhs, fac, true);
                if (pre_cnt < 4u) {
                    pre_row[pre_cnt++] = pr;
                }
                cand_body = dst_pre;
            }

            size_t decoded_len = 0u;
            if (!t32_decode_body_for_dec(dec, cand_body, fval, decoded_len)) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }

            ++newly_publishable;
            if (was_body_solved) {
                bit128_set(post_phase1_pub, v);
            } else {
                bit128_set(post_phase2_pub, v);
                ++phase2_pub_cnt;
                if (pub_cnt < 5u) {
                    pub_body[pub_cnt] = cand_body;
                    pub_seq[pub_cnt] = seq_of_var(v);
                    pub_flag[pub_cnt] = fval;
                    pub_len[pub_cnt] = static_cast<uint8_t>(decoded_len);
                    ++pub_cnt;
                } else {
                    pub_cache_valid = false;
                }
            }
        }
    }

    if (dec->deliv_count + newly_publishable > dec->deliv_cap) {
        return SERVAL_STATUS_NEED_DRAIN;
    }

    if (phase2_pub_cnt + extra_pending_wait_flag > 0u) {
        const uint32_t free_pending_now = dec_count_free_pending(dec);
        if (SERVAL_UNLIKELY(free_pending_now < phase2_pub_cnt + extra_pending_wait_flag)) {
            const serval_status_t sim_st = sim_check_pending_overflow_repair(
                dec, free_pending_now, post_phase1_pub, post_phase2_pub,
                extra_pending_wait_flag, new_var_seqs, new_var_slots, new_var_cnt);
            if (sim_st != SERVAL_STATUS_OK) {
                return sim_st;
            }
        }
    }

    // 6. ATOMIC COMMIT (all preflights succeeded!).
    record_t32_endpoint_label(dec, win_end, lbl, body, marker);

    if (!dec->has_any_event || win_end > dec->high_end) {
        dec->has_any_event = true;
        dec->high_end = win_end;
    }

    // Fastpath: when this repair completes ALL active variables (100% of burst-closing solves e<=4),
    // publish directly from preflight-validated buffers without writing-then-erasing RREF tables!
    const Bit128 all_post_vars{dec->active_vars_mask.lo | new_vars_mask.lo,
                               dec->active_vars_mask.hi | new_vars_mask.hi};
    if (body_adds_rank && pub_cache_valid &&
        bit128_is_zero(post_phase1_pub) &&
        post_phase2_pub.lo == all_post_vars.lo &&
        post_phase2_pub.hi == all_post_vars.hi &&
        pub_cnt == newly_publishable) {
        const uint32_t prev_deliv_count = dec->deliv_count;
        for (uint32_t i = 0u; i < pub_cnt; ++i) {
            uint32_t stored_slot = 0u;
            if (dec_ring_store_if_not_older(dec, pub_seq[i], pub_body[i], pub_flag[i],
                                            pub_len[i], true, stored_slot)) {
                dec_enqueue_delivery(dec, pub_seq[i], static_cast<uint16_t>(stored_slot),
                                     T32DelivKind::Ring, pub_len[i]);
            } else {
                const uint8_t dslot = dec_alloc_pending(dec, T32PendingKind::DeliveryPin);
                if (dslot != kInvalidU8) {
                    std::memcpy(dec_pending_body(dec, dslot), pub_body[i], kT32BodyBytes);
                    dec_enqueue_delivery(dec, pub_seq[i], static_cast<uint16_t>(dslot),
                                         T32DelivKind::PendingBody, pub_len[i]);
                }
            }
        }
        sort_deliv_tail_by_seq(dec, prev_deliv_count);

        // Cleanly retire all active pivot rows, flag rows, and variable metadata.
        Bit128 pm = dec->active_body_piv_mask;
        while (!bit128_is_zero(pm)) {
            const uint32_t r = bit128_first_set(pm);
            bit128_clear(pm, r);
            dec->body_piv[r].valid = 0u;
            dec->body_piv[r].piv_var = kInvalidU16;
            store_flag_row(dec->body_row_mask, dec->flag_row_words, r, Bit128{});
        }
        dec->active_body_piv_mask = Bit128{};
        dec->active_body_pivots = 0u;

        Bit128 fm = dec->flag_active;
        while (!bit128_is_zero(fm)) {
            const uint32_t u = bit128_first_set(fm);
            bit128_clear(fm, u);
            store_flag_row(dec->flag_mat, dec->flag_row_words, u, Bit128{});
        }
        dec->flag_active = Bit128{};
        dec->flag_rhs = Bit128{};
        dec->active_flag_pivots = 0u;

        Bit128 am = dec->active_vars_mask;
        while (!bit128_is_zero(am)) {
            const uint32_t v = bit128_first_set(am);
            bit128_clear(am, v);
            dec->var_meta[v].seq = 0u;
            dec->var_meta[v].body_piv_row = kInvalidU16;
            dec->var_meta[v].flags = 0u;
            dec->var_meta[v].body_slot = kInvalidU8;
        }
        dec->active_vars_mask = Bit128{};
        dec->active_vars = 0u;
        return SERVAL_STATUS_OK;
    }

    // Register newly introduced variables.
    const bool cfg_det_flag = (dec->opts.max_source_bytes < kT32BodyBytes || dec->opts.fixed_size != 0u);
    const uint8_t cfg_var_flags = cfg_det_flag
        ? static_cast<uint8_t>(kVarActive | kVarFlagSolved |
                               ((dec->opts.fixed_size != 0u && dec->opts.max_source_bytes == kT32BodyBytes)
                                    ? kVarFlagVal
                                    : 0u))
        : kVarActive;
    for (uint32_t k = 0u; k < new_var_cnt; ++k) {
        const uint16_t slot_v = new_var_slots[k];
        dec->var_meta[slot_v].seq = new_var_seqs[k];
        dec->var_meta[slot_v].body_piv_row = kInvalidU16;
        dec->var_meta[slot_v].flags = cfg_var_flags;
        dec->var_meta[slot_v].body_slot = kInvalidU8;
        bit128_set(dec->active_vars_mask, slot_v);
        ++dec->active_vars;
    }

    // Commit staged flag RREF (sparse copy!).
    if (flag_unk_cnt > 0u) {
        copy_active_flag_rows(dec->flag_mat, dec->stage_flag_mat, dec->flag_row_words, stage_flag_active);
        dec->flag_active = stage_flag_active;
        dec->flag_rhs = stage_flag_rhs;
        dec->active_flag_pivots = bit128_popcount(dec->flag_active);
    }

    // Commit new body pivot + back-substitute out of all existing body pivot rows (sparse!).
    if (body_adds_rank) {
        const Bit128 free_pivs{~dec->active_body_piv_mask.lo, ~dec->active_body_piv_mask.hi};
        const uint32_t r_new = bit128_first_set(free_pivs);
        uint32_t* new_row = dec_body_row(dec, r_new);
        Bit128 sm = stage_body_mask;
        while (!bit128_is_zero(sm)) {
            const uint32_t v = bit128_first_set(sm);
            bit128_clear(sm, v);
            new_row[v] = dec->stage_body_row[v];
        }
        store_flag_row(dec->body_row_mask, dec->flag_row_words, r_new, stage_body_mask);
        std::memcpy(dec_body_rhs(dec, r_new), dec->stage_body_rhs, kT32BodyBytes);
        dec->body_piv[r_new].valid = 1u;
        dec->body_piv[r_new].piv_var = p_body;
        bit128_set(dec->active_body_piv_mask, r_new);
        dec->var_meta[p_body].body_piv_row = static_cast<uint16_t>(r_new);
        ++dec->active_body_pivots;

        Bit128 stage_free = stage_body_mask;
        bit128_clear(stage_free, p_body);
        Bit128 pm = dec->active_body_piv_mask;
        bit128_clear(pm, r_new);
        while (!bit128_is_zero(pm)) {
            const uint32_t r = bit128_first_set(pm);
            bit128_clear(pm, r);
            Bit128 rmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
            if (!bit128_test(rmask, p_body)) {
                continue;
            }
            uint32_t* prow = dec_body_row(dec, r);
            const uint32_t fac = prow[p_body];
            prow[p_body] = 0u;
            bit128_clear(rmask, p_body);

            Bit128 sf = stage_free;
            while (!bit128_is_zero(sf)) {
                const uint32_t v = bit128_first_set(sf);
                bit128_clear(sf, v);
                const uint32_t prev = bit128_test(rmask, v) ? prow[v] : 0u;
                const uint32_t nv = prev ^ serval::gf32_mul_log_with_tables(fac, dec->stage_body_row[v], tbl16);
                prow[v] = nv;
                bit128_set_val(rmask, v, nv != 0u ? 1u : 0u);
            }
            store_flag_row(dec->body_row_mask, dec->flag_row_words, r, rmask);
            bool used_pre = false;
            for (uint32_t pc = 0u; pc < pre_cnt; ++pc) {
                if (pre_row[pc] == static_cast<uint16_t>(r)) {
                    std::memcpy(dec_body_rhs(dec, r), pre_rhs[pc], kT32BodyBytes);
                    used_pre = true;
                    break;
                }
            }
            if (!used_pre) {
                t32_scale_64b(*dec->kt, dec_body_rhs(dec, r), dec->stage_body_rhs, fac, true);
            }
        }
    }

    // Harvest & publish jointly solved packets, and run post-commit automatic expiration!
    if (!bit128_is_zero(post_body_solved)) {
        harvest_and_publish_joint(dec, false);
    } else if (!bit128_is_zero(dec->flag_active)) {
        // No body singletons exist; only harvest singleton flags into var_meta!
        Bit128 fm = dec->flag_active;
        while (!bit128_is_zero(fm)) {
            const uint32_t v = bit128_first_set(fm);
            bit128_clear(fm, v);
            if ((dec->var_meta[v].flags & kVarActive) == 0u ||
                (dec->var_meta[v].flags & kVarFlagSolved) != 0u) {
                continue;
            }
            const Bit128 r = load_flag_row(dec->flag_mat, dec->flag_row_words, v);
            if (bit128_is_single_bit(r)) {
                const uint8_t fval = bit128_test(dec->flag_rhs, v) ? 1u : 0u;
                dec->var_meta[v].flags |= kVarFlagSolved;
                if (fval != 0u) {
                    dec->var_meta[v].flags |= kVarFlagVal;
                } else {
                    dec->var_meta[v].flags &= static_cast<uint8_t>(~kVarFlagVal);
                }
                bit128_clear(dec->flag_active, v);
                bit128_clear(dec->flag_rhs, v);
                store_flag_row(dec->flag_mat, dec->flag_row_words, v, Bit128{});
            }
        }
        dec->active_flag_pivots = bit128_popcount(dec->flag_active);
    }
    t32_auto_project_post_commit(dec);

    if (!body_adds_rank && !flag_adds_rank) {
        ++dec->stats.dependent_repairs;
        return SERVAL_STATUS_DEPENDENT_REPAIR;
    }
    return SERVAL_STATUS_OK;
}

}  // namespace

// ============================================================================
// Pure Variable-Length 1-Byte Marker Framing
// ============================================================================

bool t32_encode_body(const uint8_t* raw,
                     size_t raw_len,
                     uint8_t out_body[64],
                     uint8_t& out_flag) noexcept {
    if (out_body == nullptr || raw_len > kT32BodyBytes) {
        return false;
    }
    if (raw_len > 0u && raw == nullptr) {
        return false;
    }
    if (raw_len == kT32BodyBytes) {
        std::memcpy(out_body, raw, kT32BodyBytes);
        out_flag = 1u;
        return true;
    }
    if (raw_len > 0u) {
        std::memcpy(out_body, raw, raw_len);
    }
    out_body[raw_len] = 0x01u;
    if (raw_len + 1u < kT32BodyBytes) {
        std::memset(out_body + raw_len + 1u, 0, kT32BodyBytes - 1u - raw_len);
    }
    out_flag = 0u;
    return true;
}

bool t32_decode_body(const uint8_t body[64],
                     uint8_t flag,
                     size_t& out_len) noexcept {
    if (body == nullptr) {
        return false;
    }
    if (flag == 1u) {
        out_len = kT32BodyBytes;
        return true;
    }
    if (flag != 0u) {
        return false;
    }
    for (int w = 7; w >= 0; --w) {
        uint64_t v = 0u;
        std::memcpy(&v, body + static_cast<size_t>(w) * 8u, 8u);
        if (v != 0u) {
            for (int b = 7; b >= 0; --b) {
                const size_t idx = static_cast<size_t>(w) * 8u + static_cast<size_t>(b);
                const uint8_t byte = body[idx];
                if (byte != 0u) {
                    if (byte == 0x01u) {
                        out_len = idx;
                        return true;
                    }
                    return false;
                }
            }
        }
    }
    return false;
}

// ============================================================================
// T32 Encoder API
// ============================================================================

serval_status_t t32_encoder_workspace_bytes(const InternalStreamOptions* opts,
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
    T32EncLayout layout{};
    if (!compute_t32_enc_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = layout.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t t32_encoder_create(const InternalStreamOptions* opts,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   T32Encoder** out_enc) noexcept {
    if (opts == nullptr || out_enc == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_opts{}, sp_out{};
    if (!make_span(opts, sizeof(*opts), sp_opts) ||
        !make_span(out_enc, sizeof(*out_enc), sp_out) ||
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
    *out_enc = nullptr;

    const serval::KernelTable* kt = nullptr;
    const serval_status_t kst = resolve_v2_kernels(opts->isa, kt);
    if (kst != SERVAL_STATUS_OK) {
        return kst;
    }

    T32EncLayout layout{};
    if (!compute_t32_enc_layout(*opts, layout)) {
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
    auto* enc = new (base) T32Encoder{};
    enc->magic = kT32EncMagicTag;
    enc->opts = *opts;
    enc->kt = kt;
    enc->workspace_base = workspace;
    enc->workspace_bytes = workspace_bytes;
    enc->w = layout.w;
    enc->p_phys = layout.p_phys;
    enc->ring_bodies = start_trivial_array<uint8_t>(
        base + layout.ring_bodies_off, static_cast<size_t>(layout.p_phys) * kT32BodyBytes);
    enc->ring_tags = start_trivial_array<T32EncRingTag>(base + layout.ring_tags_off, layout.p_phys);

    reset_t32_enc_state(enc, opts->session_epoch);
    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

serval_status_t t32_encoder_reset(T32Encoder* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr || enc->magic != kT32EncMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    reset_t32_enc_state(enc, session_epoch);
    return SERVAL_STATUS_OK;
}

void t32_encoder_destroy(T32Encoder* enc) noexcept {
    if (enc == nullptr || enc->magic != kT32EncMagicTag) {
        return;
    }
    enc->magic = 0u;
    enc->workspace_base = nullptr;
    enc->workspace_bytes = 0u;
}

serval_status_t t32_encoder_add_source(T32Encoder* enc,
                                       uint64_t seq,
                                       const uint8_t* data,
                                       size_t data_bytes,
                                       bool prevalidated) noexcept {
    if (!prevalidated) {
        if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kT32EncMagicTag ||
                            seq == std::numeric_limits<uint64_t>::max())) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (enc->opts.fixed_size != 0u) {
            if (SERVAL_UNLIKELY(data_bytes != static_cast<size_t>(enc->opts.max_source_bytes))) {
                return SERVAL_STATUS_INVALID_SIZE;
            }
        } else if (SERVAL_UNLIKELY(data_bytes > static_cast<size_t>(enc->opts.max_source_bytes))) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        if (data_bytes > 0u) {
            if (SERVAL_UNLIKELY(data == nullptr)) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
            ByteSpan sp_ws{}, sp_in{};
            if (SERVAL_UNLIKELY(!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
                                !make_span(data, data_bytes, sp_in) ||
                                spans_overlap(sp_ws, sp_in))) {
                return SERVAL_STATUS_INVALID_ARGUMENT;
            }
        }
    }

    if (enc->t_count == 0u) {
        if (seq != 0u) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        enc->base_seq = 0u;
        enc->next_seq = 0u;
    } else if (seq != enc->next_seq) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    const uint32_t phys = static_cast<uint32_t>(seq & static_cast<uint64_t>(enc->p_phys - 1u));
    uint8_t flag = 0u;
    if (!t32_encode_body(data, data_bytes,
                         enc->ring_bodies + static_cast<size_t>(phys) * kT32BodyBytes, flag)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    enc->ring_tags[phys].seq = seq;
    enc->ring_tags[phys].valid = 1u;
    enc->ring_tags[phys].flag = flag;
    bit128_set_val(enc->flag_bits, phys, flag);

    ++enc->t_count;
    enc->next_seq = enc->base_seq + enc->t_count;
    enc->endpoint_emits = 0u;
    enc->endpoint_labels = Bit128{};
    return SERVAL_STATUS_OK;
}

namespace {

serval_status_t t32_encoder_emit_repair_core(T32Encoder* enc,
                                             uint64_t repair_ord,
                                             uint8_t* out_wire,
                                             size_t out_cap,
                                             size_t* out_written) noexcept {
    if (SERVAL_UNLIKELY(repair_ord == std::numeric_limits<uint64_t>::max())) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (SERVAL_UNLIKELY(enc->t_count == 0u)) {
        *out_written = 0u;
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    const uint32_t lbl = static_cast<uint32_t>(repair_ord & 127u);
    if (SERVAL_UNLIKELY(enc->endpoint_emits >= 128u || bit128_test(enc->endpoint_labels, lbl))) {
        *out_written = 0u;
        return SERVAL_STATUS_EXHAUSTED;
    }
    if (SERVAL_UNLIKELY(out_cap < kT32WireBytes)) {
        *out_written = kT32WireBytes;
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint64_t win_end = enc->next_seq;
    t32_pack_header(repair_ord, win_end, out_wire);
    uint8_t marker = 0u;

    const uint32_t W = enc->w;
    const uint64_t win_lo = (enc->t_count > W) ? (enc->next_seq - W) : enc->base_seq;
    const uint32_t cnt = static_cast<uint32_t>(enc->next_seq - win_lo);
    const uint8_t* srcs[128];
    uint8_t z_idx[128];
    if (SERVAL_LIKELY(cnt == enc->p_phys)) {
        uint64_t m0 = enc->flag_bits.lo;
        while (m0 != 0u) {
            const uint32_t p = ctz64_baseline(m0);
            m0 &= (m0 - 1u);
            marker = static_cast<uint8_t>(marker ^ kTinyTables.marker_inv_gf8[(lbl ^ p) & 127u]);
        }
        if (SERVAL_UNLIKELY(cnt > 64u)) {
            uint64_t m1 = enc->flag_bits.hi;
            while (m1 != 0u) {
                const uint32_t p = 64u + ctz64_baseline(m1);
                m1 &= (m1 - 1u);
                marker = static_cast<uint8_t>(marker ^ kTinyTables.marker_inv_gf8[(lbl ^ p) & 127u]);
            }
        }
        const uint32_t w_mask = enc->p_phys - 1u;
        uint32_t phys = static_cast<uint32_t>(win_lo & static_cast<uint64_t>(w_mask));
        const uint8_t* const bodies = enc->ring_bodies;
        for (uint32_t i = 0u; i < cnt; ++i) {
            srcs[i] = bodies + static_cast<size_t>(phys) * kT32BodyBytes;
            z_idx[i] = static_cast<uint8_t>((lbl ^ phys) & 127u);
            phys = (phys + 1u) & w_mask;
        }
    } else {
        uint32_t phys = static_cast<uint32_t>(win_lo & static_cast<uint64_t>(enc->p_phys - 1u));
        const uint32_t w_mask = enc->p_phys - 1u;
        const T32EncRingTag* const tags = enc->ring_tags;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t z = (lbl ^ phys) & 127u;
            srcs[i] = enc->ring_bodies + static_cast<size_t>(phys) * kT32BodyBytes;
            z_idx[i] = static_cast<uint8_t>(z);
            const uint8_t fmask = static_cast<uint8_t>(-static_cast<int8_t>(tags[phys].flag));
            marker = static_cast<uint8_t>(marker ^ (kTinyTables.marker_inv_gf8[z] & fmask));
            phys = (phys + 1u) & w_mask;
        }
    }
    batch_matmul_gf32_64b_indexed(*enc->kt, out_wire + 2u, srcs, z_idx, cnt, /*accumulate=*/false);
    out_wire[66] = marker;
    bit128_set(enc->endpoint_labels, lbl);
    ++enc->endpoint_emits;
    if (lbl == static_cast<uint32_t>(enc->next_repair_ord & 127u) ||
        repair_ord >= enc->next_repair_ord) {
        enc->next_repair_ord = static_cast<uint64_t>((lbl + 1u) & 127u);
    }
    *out_written = kT32WireBytes;
    return SERVAL_STATUS_OK;
}

}  // namespace

serval_status_t t32_encoder_emit_repair(T32Encoder* enc,
                                        uint64_t repair_ord,
                                        uint8_t* out_wire,
                                        size_t out_cap,
                                        size_t* out_written) noexcept {
    if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kT32EncMagicTag ||
                        out_wire == nullptr || out_written == nullptr ||
                        repair_ord == std::numeric_limits<uint64_t>::max())) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_out{}, sp_wr{};
    if (SERVAL_UNLIKELY(!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
                        !make_span(out_wire, out_cap, sp_out) ||
                        !make_span(out_written, sizeof(*out_written), sp_wr) ||
                        spans_overlap(sp_out, sp_wr) ||
                        spans_overlap(sp_out, sp_ws) ||
                        spans_overlap(sp_wr, sp_ws))) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    return t32_encoder_emit_repair_core(enc, repair_ord, out_wire, out_cap, out_written);
}

serval_status_t t32_encoder_emit_next_repair(T32Encoder* enc,
                                             uint8_t* out_wire,
                                             size_t out_cap,
                                             size_t* out_written,
                                             bool prevalidated) noexcept {
    if (SERVAL_UNLIKELY(!prevalidated)) {
        if (SERVAL_UNLIKELY(enc == nullptr || enc->magic != kT32EncMagicTag ||
                            out_wire == nullptr || out_written == nullptr)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }
    uint64_t ord = 0u;
    if (enc->t_count > 0u) {
        const uint32_t start_lbl = static_cast<uint32_t>(enc->next_repair_ord & 127u);
        ord = start_lbl;
        if (enc->endpoint_emits < 128u && bit128_test(enc->endpoint_labels, start_lbl)) {
            for (uint32_t step = 1u; step < 128u; ++step) {
                const uint32_t cand = (start_lbl + step) & 127u;
                if (!bit128_test(enc->endpoint_labels, cand)) {
                    ord = cand;
                    break;
                }
            }
        }
    }
    if (SERVAL_UNLIKELY(!prevalidated)) {
        return t32_encoder_emit_repair(enc, ord, out_wire, out_cap, out_written);
    }
    return t32_encoder_emit_repair_core(enc, ord, out_wire, out_cap, out_written);
}

uint64_t t32_encoder_source_count(const T32Encoder* enc) noexcept {
    return (enc != nullptr && enc->magic == kT32EncMagicTag) ? enc->t_count : 0u;
}

// ============================================================================
// T32 Decoder API
// ============================================================================

serval_status_t t32_decoder_workspace_bytes(const InternalStreamOptions* opts,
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
    T32DecLayout layout{};
    if (!compute_t32_dec_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = layout.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t t32_decoder_create(const InternalStreamOptions* opts,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   T32Decoder** out_dec) noexcept {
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

    T32DecLayout layout{};
    if (!compute_t32_dec_layout(*opts, layout)) {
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
    auto* dec = new (base) T32Decoder{};
    dec->magic = kT32DecMagicTag;
    dec->opts = *opts;
    dec->kt = kt;
    dec->workspace_base = workspace;
    dec->workspace_bytes = workspace_bytes;
    dec->w = layout.w;
    dec->p_phys = layout.p_phys;
    dec->ring_cap = layout.ring_cap;
    dec->u_cap = layout.u_cap;
    dec->v_max = layout.v_max;
    dec->def_cap = layout.def_cap;
    dec->deliv_cap = layout.deliv_cap;
    dec->flag_row_words = layout.flag_row_words;

    dec->ring_data = start_trivial_array<uint8_t>(
        base + layout.ring_data_off, static_cast<size_t>(layout.ring_cap) * kT32BodyBytes);
    dec->ring_meta = start_trivial_array<T32DecRingMeta>(base + layout.ring_meta_off, layout.ring_cap);
    dec->body_mat = start_trivial_array<uint32_t>(
        base + layout.body_mat_off,
        static_cast<size_t>(layout.u_cap) * static_cast<size_t>(layout.v_max));
    dec->body_row_mask = start_trivial_array<uint64_t>(
        base + layout.body_row_mask_off,
        static_cast<size_t>(layout.u_cap) * static_cast<size_t>(layout.flag_row_words));
    dec->body_rhs = start_trivial_array<uint8_t>(
        base + layout.body_rhs_off, static_cast<size_t>(layout.u_cap) * kT32BodyBytes);
    dec->body_piv = start_trivial_array<T32BodyPivMeta>(base + layout.body_piv_off, layout.u_cap);
    dec->var_meta = start_trivial_array<T32VarMeta>(base + layout.var_meta_off, layout.v_max);
    dec->flag_mat = start_trivial_array<uint64_t>(
        base + layout.flag_mat_off,
        static_cast<size_t>(layout.v_max) * static_cast<size_t>(layout.flag_row_words));
    dec->stage_flag_mat = start_trivial_array<uint64_t>(
        base + layout.stage_flag_mat_off,
        static_cast<size_t>(layout.v_max) * static_cast<size_t>(layout.flag_row_words));
    dec->pending_bodies = start_trivial_array<uint8_t>(
        base + layout.pending_bodies_off, static_cast<size_t>(kPendingBodySlots) * kT32BodyBytes);
    dec->def_data = (layout.def_cap > 0u)
                        ? start_trivial_array<uint8_t>(
                              base + layout.def_data_off,
                              static_cast<size_t>(layout.def_cap) * kT32BodyBytes)
                        : nullptr;
    dec->def_meta = (layout.def_cap > 0u)
                        ? start_trivial_array<T32DefMeta>(base + layout.def_meta_off, layout.def_cap)
                        : nullptr;
    dec->deliv_q = start_trivial_array<T32DelivEntry>(base + layout.deliv_off, layout.deliv_cap);
    dec->stage_body_row = start_trivial_array<uint32_t>(base + layout.stage_body_row_off, layout.v_max);
    dec->stage_body_rhs = start_trivial_array<uint8_t>(base + layout.stage_body_rhs_off, kT32BodyBytes);
    dec->stage_body_tmp = start_trivial_array<uint8_t>(base + layout.stage_body_tmp_off, kT32BodyBytes);
    dec->ep_win_end = start_trivial_array<uint64_t>(base + layout.ep_win_end_off, layout.ring_cap);
    dec->ep_used = start_trivial_array<uint64_t>(base + layout.ep_used_off, static_cast<size_t>(layout.ring_cap) * 2u);

    reset_t32_dec_state(dec, opts->session_epoch);
    *out_dec = dec;
    return SERVAL_STATUS_OK;
}

serval_status_t t32_decoder_reset(T32Decoder* dec, uint64_t session_epoch) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    reset_t32_dec_state(dec, session_epoch);
    return SERVAL_STATUS_OK;
}

void t32_decoder_destroy(T32Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag) {
        return;
    }
    reset_t32_dec_state(dec, 0u);
    dec->magic = 0u;
    dec->workspace_base = nullptr;
    dec->workspace_bytes = 0u;
}

serval_status_t t32_decoder_add_source(T32Decoder* dec,
                                       uint64_t seq,
                                       const uint8_t* data,
                                       size_t data_bytes) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag ||
        seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->opts.fixed_size != 0u) {
        if (data_bytes != static_cast<size_t>(dec->opts.max_source_bytes)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
    } else if (data_bytes > static_cast<size_t>(dec->opts.max_source_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (data_bytes > 0u) {
        if (data == nullptr) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        ByteSpan sp_ws{}, sp_in{};
        if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
            !make_span(data, data_bytes, sp_in) ||
            spans_overlap(sp_ws, sp_in)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    uint8_t body[kT32BodyBytes];
    uint8_t flag = 0u;
    if (!t32_encode_body(data, data_bytes, body, flag)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    // 1. Check duplicate/contradiction against known ring!
    uint32_t rslot = 0u;
    if (dec_ring_has_seq(dec, seq, rslot)) {
        if (std::memcmp(dec_ring_ptr(dec, rslot), body, kT32BodyBytes) == 0 &&
            dec->ring_meta[rslot].flag == flag) {
            return SERVAL_STATUS_DUPLICATE_PACKET;
        }
        ++dec->stats.inconsistent_rejected;
        return SERVAL_STATUS_INCONSISTENT_EQUATION;
    }

    // 2. Check if seq is an active variable in the joint body+flag solver!
    const uint16_t v = dec_find_var(dec, seq);
    if (v != kInvalidU16) {
        const T32VarMeta& vm = dec->var_meta[v];

        // 2a. Preflight flag substitution: flag(v) == flag!
        copy_active_flag_rows(dec->stage_flag_mat, dec->flag_mat, dec->flag_row_words, dec->flag_active);
        Bit128 stage_flag_active = dec->flag_active;
        Bit128 stage_flag_rhs = dec->flag_rhs;
        if ((vm.flags & kVarFlagSolved) != 0u) {
            const uint8_t known_f = ((vm.flags & kVarFlagVal) != 0u) ? 1u : 0u;
            if (known_f != flag) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        } else {
            Bit128 unit_v{};
            bit128_set(unit_v, v);
            const int fres = stage_flag_insert_eq(dec->stage_flag_mat, dec->flag_row_words,
                                                  stage_flag_active, stage_flag_rhs, unit_v, flag);
            if (fres < 0) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        }

        // 2b. Preflight body substitution: X_v == body!
        const bool v_body_solved = (vm.flags & kVarBodySolved) != 0u;
        const uint16_t pv_row = vm.body_piv_row;
        bool piv_becomes_zero = false;
        uint16_t new_piv_u = kInvalidU16;
        Bit128 stage_body_mask{};
        Bit128 post_body_solved{};
        Bit128 already_body_singleton{};

        {
            Bit128 am = dec->active_vars_mask;
            bit128_clear(am, v);
            while (!bit128_is_zero(am)) {
                const uint32_t w_i = bit128_first_set(am);
                bit128_clear(am, w_i);
                if ((dec->var_meta[w_i].flags & kVarBodySolved) != 0u) {
                    bit128_set(post_body_solved, w_i);
                } else if (dec->var_meta[w_i].body_piv_row != kInvalidU16 &&
                           is_body_row_singleton(dec, dec->var_meta[w_i].body_piv_row)) {
                    bit128_set(post_body_solved, w_i);
                    bit128_set(already_body_singleton, w_i);
                }
            }
        }

        if (v_body_solved) {
            if (std::memcmp(dec_pending_body(dec, vm.body_slot), body, kT32BodyBytes) != 0) {
                ++dec->stats.inconsistent_rejected;
                return SERVAL_STATUS_INCONSISTENT_EQUATION;
            }
        } else if (pv_row != kInvalidU16) {
            // Substitute X_v = body into pivot row pv_row (v appears nowhere else in body_mat!).
            const uint32_t* src_row = dec_body_row(dec, pv_row);
            stage_body_mask = load_flag_row(dec->body_row_mask, dec->flag_row_words, pv_row);
            bit128_clear(stage_body_mask, v);
            {
                Bit128 sm = stage_body_mask;
                while (!bit128_is_zero(sm)) {
                    const uint32_t col = bit128_first_set(sm);
                    bit128_clear(sm, col);
                    dec->stage_body_row[col] = src_row[col];
                }
            }
            dec->stage_body_row[v] = 0u;
            std::memcpy(dec->stage_body_rhs, dec_body_rhs(dec, pv_row), kT32BodyBytes);
            packet_xor(*dec->kt, dec->stage_body_rhs, body, kT32BodyBytes);

            if (bit128_is_zero(stage_body_mask)) {
                if (!bytes_all_zero_64(dec->stage_body_rhs)) {
                    ++dec->stats.inconsistent_rejected;
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
                piv_becomes_zero = true;
            } else {
                new_piv_u = static_cast<uint16_t>(bit128_first_set(stage_body_mask));
                const uint32_t inv_u = serval::gf32_inv_log(dec->stage_body_row[new_piv_u]);
                Bit128 sm = stage_body_mask;
                while (!bit128_is_zero(sm)) {
                    const uint32_t col = bit128_first_set(sm);
                    bit128_clear(sm, col);
                    dec->stage_body_row[col] =
                        (col == new_piv_u)
                            ? 1u
                            : serval::gf32_mul_log(dec->stage_body_row[col], inv_u);
                }
                t32_scale_64b(*dec->kt, dec->stage_body_rhs, dec->stage_body_rhs, inv_u, false);

                if (bit128_is_single_bit(stage_body_mask)) {
                    bit128_set(post_body_solved, new_piv_u);
                }

                Bit128 stage_free = stage_body_mask;
                bit128_clear(stage_free, new_piv_u);
                Bit128 pm = dec->active_body_piv_mask;
                bit128_clear(pm, pv_row);
                while (!bit128_is_zero(pm)) {
                    const uint32_t r = bit128_first_set(pm);
                    bit128_clear(pm, r);
                    const Bit128 rmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
                    if (!bit128_test(rmask, new_piv_u)) {
                        continue;
                    }
                    const uint32_t* prow = dec_body_row(dec, r);
                    const uint32_t fac = prow[new_piv_u];
                    const uint16_t pv_r = dec->body_piv[r].piv_var;
                    Bit128 cand = Bit128{rmask.lo | stage_free.lo, rmask.hi | stage_free.hi};
                    bit128_clear(cand, pv_r);
                    bit128_clear(cand, new_piv_u);
                    bool becomes_single = true;
                    while (!bit128_is_zero(cand)) {
                        const uint32_t col = bit128_first_set(cand);
                        bit128_clear(cand, col);
                        const uint32_t p_v = bit128_test(rmask, col) ? prow[col] : 0u;
                        const uint32_t s_v = bit128_test(stage_free, col)
                                                 ? serval::gf32_mul_log(fac, dec->stage_body_row[col])
                                                 : 0u;
                        if ((p_v ^ s_v) != 0u) {
                            becomes_single = false;
                            break;
                        }
                    }
                    if (becomes_single) {
                        bit128_set(post_body_solved, pv_r);
                    }
                }
            }
        } else {
            // v is a free variable in body_mat! Check which rows become singletons when v is substituted.
            Bit128 pm = dec->active_body_piv_mask;
            while (!bit128_is_zero(pm)) {
                const uint32_t r = bit128_first_set(pm);
                bit128_clear(pm, r);
                Bit128 rmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
                if (!bit128_test(rmask, v)) {
                    continue;
                }
                bit128_clear(rmask, v);
                if (bit128_is_single_bit(rmask)) {
                    bit128_set(post_body_solved, dec->body_piv[r].piv_var);
                }
            }
        }

        // 2c. Joint 0x01 framing & exact harvest-order ring/pending simulation on all OTHER vars w != v!
        uint32_t newly_publishable = 0u;
        uint32_t phase2_pub_cnt = 0u;
        uint32_t extra_pending_wait = 0u;
        Bit128 post_phase1_pub{};
        Bit128 post_phase2_pub{};

        {
            Bit128 pb = post_body_solved;
            bit128_clear(pb, v);
            while (!bit128_is_zero(pb)) {
                const uint32_t w_i = bit128_first_set(pb);
                bit128_clear(pb, w_i);
                const bool was_bs = (dec->var_meta[w_i].flags & kVarBodySolved) != 0u;
                const bool was_singleton = bit128_test(already_body_singleton, w_i);
                uint8_t fval = 0u;
                const bool has_f = stage_flag_is_solved(dec, dec->stage_flag_mat,
                                                        stage_flag_active, stage_flag_rhs, w_i, fval);
                if (!has_f) {
                    if (!was_bs && !was_singleton) {
                        ++extra_pending_wait;
                    }
                    continue;
                }
                const uint8_t* cand_body = nullptr;
                if (was_bs) {
                    cand_body = dec_pending_body(dec, dec->var_meta[w_i].body_slot);
                } else if (was_singleton) {
                    cand_body = dec_body_rhs(dec, dec->var_meta[w_i].body_piv_row);
                } else if (pv_row != kInvalidU16 && !piv_becomes_zero) {
                    if (w_i == new_piv_u) {
                        cand_body = dec->stage_body_rhs;
                    } else {
                        const uint16_t pr = dec->var_meta[w_i].body_piv_row;
                        const uint32_t fac = dec_body_row(dec, pr)[new_piv_u];
                        std::memcpy(dec->stage_body_tmp, dec_body_rhs(dec, pr), kT32BodyBytes);
                        t32_scale_64b(*dec->kt, dec->stage_body_tmp, dec->stage_body_rhs, fac, true);
                        cand_body = dec->stage_body_tmp;
                    }
                } else {
                    const uint16_t pr = dec->var_meta[w_i].body_piv_row;
                    const uint32_t fac = dec_body_row(dec, pr)[v];
                    std::memcpy(dec->stage_body_tmp, dec_body_rhs(dec, pr), kT32BodyBytes);
                    t32_scale_64b(*dec->kt, dec->stage_body_tmp, body, fac, true);
                    cand_body = dec->stage_body_tmp;
                }

                size_t dummy_len = 0u;
                if (!t32_decode_body_for_dec(dec, cand_body, fval, dummy_len)) {
                    ++dec->stats.inconsistent_rejected;
                    return SERVAL_STATUS_INCONSISTENT_EQUATION;
                }
                ++newly_publishable;
                if (was_bs) {
                    bit128_set(post_phase1_pub, w_i);
                } else {
                    bit128_set(post_phase2_pub, w_i);
                    ++phase2_pub_cnt;
                }
            }
        }

        if (dec->deliv_count + newly_publishable > dec->deliv_cap) {
            return SERVAL_STATUS_NEED_DRAIN;
        }

        const uint32_t free_pending_now = dec_count_free_pending(dec);
        const uint32_t free_after_v = free_pending_now + (v_body_solved ? 1u : 0u);
        if (SERVAL_UNLIKELY(free_after_v < 1u + phase2_pub_cnt + extra_pending_wait)) {
            const serval_status_t sim_st = sim_check_pending_overflow_source(
                dec, free_after_v, seq, post_phase1_pub, post_phase2_pub, extra_pending_wait);
            if (sim_st != SERVAL_STATUS_OK) {
                return sim_st;
            }
        }

        // 2d. ATOMIC COMMIT!
        copy_active_flag_rows(dec->flag_mat, dec->stage_flag_mat, dec->flag_row_words, stage_flag_active);
        dec->flag_active = stage_flag_active;
        dec->flag_rhs = stage_flag_rhs;
        if (bit128_test(dec->flag_active, v)) {
            bit128_clear(dec->flag_active, v);
            bit128_clear(dec->flag_rhs, v);
            store_flag_row(dec->flag_mat, dec->flag_row_words, v, Bit128{});
        }
        dec->active_flag_pivots = bit128_popcount(dec->flag_active);

        // Commit body substitution!
        if (v_body_solved) {
            dec_free_pending(dec, dec->var_meta[v].body_slot);
        } else if (pv_row != kInvalidU16) {
            if (piv_becomes_zero) {
                dec->body_piv[pv_row].valid = 0u;
                dec->body_piv[pv_row].piv_var = kInvalidU16;
                bit128_clear(dec->active_body_piv_mask, pv_row);
                dec_body_row(dec, pv_row)[v] = 0u;
                store_flag_row(dec->body_row_mask, dec->flag_row_words, pv_row, Bit128{});
                if (dec->active_body_pivots > 0u) {
                    --dec->active_body_pivots;
                }
            } else {
                uint32_t* dst_row = dec_body_row(dec, pv_row);
                dst_row[v] = 0u;
                Bit128 sm = stage_body_mask;
                while (!bit128_is_zero(sm)) {
                    const uint32_t col = bit128_first_set(sm);
                    bit128_clear(sm, col);
                    dst_row[col] = dec->stage_body_row[col];
                }
                store_flag_row(dec->body_row_mask, dec->flag_row_words, pv_row, stage_body_mask);
                std::memcpy(dec_body_rhs(dec, pv_row), dec->stage_body_rhs, kT32BodyBytes);
                dec->body_piv[pv_row].piv_var = new_piv_u;
                dec->var_meta[new_piv_u].body_piv_row = pv_row;

                Bit128 stage_free = stage_body_mask;
                bit128_clear(stage_free, new_piv_u);
                Bit128 pm = dec->active_body_piv_mask;
                bit128_clear(pm, pv_row);
                while (!bit128_is_zero(pm)) {
                    const uint32_t r = bit128_first_set(pm);
                    bit128_clear(pm, r);
                    Bit128 rmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
                    if (!bit128_test(rmask, new_piv_u)) {
                        continue;
                    }
                    uint32_t* prow = dec_body_row(dec, r);
                    const uint32_t fac = prow[new_piv_u];
                    prow[new_piv_u] = 0u;
                    bit128_clear(rmask, new_piv_u);
                    Bit128 sf = stage_free;
                    while (!bit128_is_zero(sf)) {
                        const uint32_t col = bit128_first_set(sf);
                        bit128_clear(sf, col);
                        const uint32_t prev = bit128_test(rmask, col) ? prow[col] : 0u;
                        const uint32_t nv = prev ^ serval::gf32_mul_log(fac, dec->stage_body_row[col]);
                        prow[col] = nv;
                        bit128_set_val(rmask, col, nv != 0u ? 1u : 0u);
                    }
                    store_flag_row(dec->body_row_mask, dec->flag_row_words, r, rmask);
                    t32_scale_64b(*dec->kt, dec_body_rhs(dec, r), dec->stage_body_rhs, fac, true);
                }
            }
        } else {
            Bit128 pm = dec->active_body_piv_mask;
            while (!bit128_is_zero(pm)) {
                const uint32_t r = bit128_first_set(pm);
                bit128_clear(pm, r);
                Bit128 rmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
                if (!bit128_test(rmask, v)) {
                    continue;
                }
                uint32_t* prow = dec_body_row(dec, r);
                const uint32_t fac = prow[v];
                prow[v] = 0u;
                bit128_clear(rmask, v);
                store_flag_row(dec->body_row_mask, dec->flag_row_words, r, rmask);
                t32_scale_64b(*dec->kt, dec_body_rhs(dec, r), body, fac, true);
            }
        }

        // Retire v and store incoming source in ring!
        dec->var_meta[v].seq = 0u;
        dec->var_meta[v].body_piv_row = kInvalidU16;
        dec->var_meta[v].flags = 0u;
        dec->var_meta[v].body_slot = kInvalidU8;
        bit128_clear(dec->active_vars_mask, v);
        if (dec->active_vars > 0u) {
            --dec->active_vars;
        }

        uint32_t stored_slot = 0u;
        (void)dec_ring_store_if_not_older(dec, seq, body, flag,
                                          static_cast<uint8_t>(data_bytes), false, stored_slot);
        if (!dec->has_any_event || seq + 1u > dec->high_end) {
            dec->has_any_event = true;
            dec->high_end = seq + 1u;
        }
        harvest_and_publish_joint(dec, false);
        t32_auto_project_post_commit(dec);
        replay_t32_deferred(dec);
        return SERVAL_STATUS_OK;
    }

    // 3. New systematic source not in ring and not in var_meta.
    if (dec->has_any_event &&
        dec->high_end > static_cast<uint64_t>(dec->ring_cap) &&
        seq < dec->high_end - static_cast<uint64_t>(dec->ring_cap)) {
        return SERVAL_STATUS_EXPIRED_UNRECOVERABLE;
    }

    const uint32_t in_rslot = fast_mod_ring_cap(seq, dec->ring_cap);
    if (dec->ring_meta[in_rslot].valid != 0u && dec->ring_meta[in_rslot].seq < seq &&
        dec->ring_meta[in_rslot].pinned != 0u && dec_count_free_pending(dec) == 0u) {
        return SERVAL_STATUS_NEED_DRAIN;
    }

    uint32_t stored_slot = 0u;
    (void)dec_ring_store_if_not_older(dec, seq, body, flag,
                                      static_cast<uint8_t>(data_bytes), false, stored_slot);
    if (!dec->has_any_event || seq + 1u > dec->high_end) {
        dec->has_any_event = true;
        dec->high_end = seq + 1u;
    }
    t32_auto_project_post_commit(dec);
    replay_t32_deferred(dec);
    return SERVAL_STATUS_OK;
}

serval_status_t t32_decoder_add_repair(T32Decoder* dec,
                                       uint64_t repair_ord,
                                       uint64_t newest_seq,
                                       const uint8_t* wire_data,
                                       size_t wire_bytes) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag ||
        wire_data == nullptr ||
        repair_ord == std::numeric_limits<uint64_t>::max() ||
        newest_seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (wire_bytes != kT32WireBytes) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(wire_data, wire_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    // Cross-check compact 2 B BE header against caller-authenticated absolute (repair_ord, newest_seq)!
    if (!t32_check_header(wire_data, repair_ord, newest_seq)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }

    bool deferred = false;
    const serval_status_t st = ingest_t32_repair_core(
        dec, repair_ord, newest_seq, wire_data + 2u, wire_data[66], true, &deferred);
    if (st == SERVAL_STATUS_OK && !deferred) {
        replay_t32_deferred(dec);
    }
    return st;
}

namespace {

SERVAL_FORCE_INLINE serval_status_t t32_decoder_add_repair_wire_impl(T32Decoder* dec,
                                                                     uint64_t newest_seq,
                                                                     const uint8_t* wire_data,
                                                                     size_t wire_bytes,
                                                                     bool prevalidated) noexcept {
    if (!prevalidated) {
        if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kT32DecMagicTag ||
                            wire_data == nullptr ||
                            newest_seq == std::numeric_limits<uint64_t>::max())) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (SERVAL_UNLIKELY(wire_bytes != kT32WireBytes)) {
            return SERVAL_STATUS_INVALID_SIZE;
        }
        ByteSpan sp_ws{}, sp_in{};
        if (SERVAL_UNLIKELY(!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
                            !make_span(wire_data, wire_bytes, sp_in) ||
                            spans_overlap(sp_ws, sp_in))) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        if (SERVAL_UNLIKELY((wire_data[0] & 0x80u) == 0u ||
                            wire_data[1] != static_cast<uint8_t>((newest_seq + 1u) & 0xFFu))) {
            ++dec->stats.inconsistent_rejected;
            return SERVAL_STATUS_INCONSISTENT_EQUATION;
        }
    }
    const uint64_t lbl = static_cast<uint64_t>(wire_data[0] & 0x7Fu);
    bool deferred = false;
    const serval_status_t st = ingest_t32_repair_core(
        dec, lbl, newest_seq, wire_data + 2u, wire_data[66], true, &deferred);
    if (st == SERVAL_STATUS_OK && !deferred && SERVAL_UNLIKELY(dec->def_count > 0u)) {
        replay_t32_deferred(dec);
    }
    return st;
}

}  // namespace

serval_status_t t32_decoder_add_repair_wire(T32Decoder* dec,
                                            uint64_t newest_seq,
                                            const uint8_t* wire_data,
                                            size_t wire_bytes,
                                            bool prevalidated) noexcept {
    return t32_decoder_add_repair_wire_impl(dec, newest_seq, wire_data, wire_bytes, prevalidated);
}

serval_status_t t32_decoder_flush(T32Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->deliv_count > 0u) {
        return SERVAL_STATUS_NEED_DRAIN;
    }
    t32_auto_project_post_commit(dec);
    replay_t32_deferred(dec);
    return SERVAL_STATUS_OK;
}

serval_status_t t32_decoder_pop_recovered(T32Decoder* dec,
                                          uint64_t* out_seq,
                                          serval_uep_tier_t* out_tier,
                                          uint8_t* out_data,
                                          size_t out_cap,
                                          size_t* out_bytes) noexcept {
    // 1. Metadata & overlap preflight BEFORE touching any output or cursor!
    if (dec == nullptr || dec->magic != kT32DecMagicTag ||
        out_seq == nullptr || out_bytes == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap > 0u && out_data == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_seq{}, sp_bytes{}, sp_data{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(out_seq, sizeof(*out_seq), sp_seq) ||
        !make_span(out_bytes, sizeof(*out_bytes), sp_bytes) ||
        !make_span(out_data, out_cap, sp_data) ||
        spans_overlap(sp_seq, sp_bytes) ||
        spans_overlap(sp_seq, sp_ws) ||
        spans_overlap(sp_bytes, sp_ws) ||
        spans_overlap(sp_data, sp_seq) ||
        spans_overlap(sp_data, sp_bytes) ||
        spans_overlap(sp_data, sp_ws)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_tier != nullptr) {
        ByteSpan sp_tier{};
        if (!make_span(out_tier, sizeof(*out_tier), sp_tier) ||
            spans_overlap(sp_tier, sp_ws) ||
            spans_overlap(sp_tier, sp_seq) ||
            spans_overlap(sp_tier, sp_bytes) ||
            spans_overlap(sp_tier, sp_data)) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
    }

    if (dec->deliv_count == 0u) {
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }

    // 2. Peek next delivery; report exact variable-length metadata BEFORE popping!
    const T32DelivEntry& e = dec->deliv_q[dec->deliv_head];
    *out_seq = e.seq;
    *out_bytes = static_cast<size_t>(e.pkt_len);
    if ((e.pkt_len > 0u && out_data == nullptr) || out_cap < static_cast<size_t>(e.pkt_len)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }

    const uint8_t* src_ptr = nullptr;
    if (e.kind == static_cast<uint8_t>(T32DelivKind::Ring)) {
        src_ptr = dec_ring_ptr(dec, e.slot);
        dec->ring_meta[e.slot].pinned = 0u;
    } else {
        src_ptr = dec_pending_body(dec, e.slot);
        dec_free_pending(dec, static_cast<uint8_t>(e.slot));
    }

    if (e.pkt_len > 0u) {
        std::memcpy(out_data, src_ptr, static_cast<size_t>(e.pkt_len));
    }
    if (out_tier != nullptr) {
        *out_tier = SERVAL_UEP_TIER_HIGH;
    }

    if (++dec->deliv_head == dec->deliv_cap) {
        dec->deliv_head = 0u;
    }
    --dec->deliv_count;
    if (dec->deliv_count == 0u) {
        dec->deliv_head = 0u;
        t32_auto_project_post_commit(dec);
        replay_t32_deferred(dec);
    }
    return SERVAL_STATUS_OK;
}

serval_status_t t32_decoder_peek_recovered(const T32Decoder* dec,
                                           serval_packet_t* out_pkt) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag || out_pkt == nullptr) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_pkt{};
    if (!make_span(dec->workspace_base, dec->workspace_bytes, sp_ws) ||
        !make_span(out_pkt, sizeof(*out_pkt), sp_pkt) ||
        spans_overlap(sp_ws, sp_pkt)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (dec->deliv_count == 0u) {
        out_pkt->seq = 0u;
        out_pkt->bytes = 0u;
        out_pkt->priority = SERVAL_HIGH;
        return SERVAL_STATUS_NEED_MORE_PACKETS;
    }
    const T32DelivEntry& e = dec->deliv_q[dec->deliv_head];
    out_pkt->seq = e.seq;
    out_pkt->bytes = static_cast<uint32_t>(e.pkt_len);
    out_pkt->priority = SERVAL_HIGH;
    return SERVAL_STATUS_OK;
}

uint64_t t32_decoder_high_end(const T32Decoder* dec) noexcept {
    if (SERVAL_UNLIKELY(dec == nullptr || dec->magic != kT32DecMagicTag || !dec->has_any_event)) {
        return 0u;
    }
    return dec->high_end;
}

T32DecStats t32_decoder_stats(const T32Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag) {
        return T32DecStats{};
    }
    T32DecStats s = dec->stats;
    s.active_body_pivots = dec->active_body_pivots;
    s.active_flag_pivots = dec->active_flag_pivots;
    s.active_vars = dec->active_vars;
    s.deferred_count = dec->def_count;
    s.pending_deliveries = dec->deliv_count;
    uint32_t holds = 0u;
    for (uint32_t i = 0u; i < kPendingBodySlots; ++i) {
        if (dec->pending_kind[i] == static_cast<uint8_t>(T32PendingKind::WaitFlag)) {
            ++holds;
        }
    }
    s.pending_body_holds = holds;
    return s;
}

namespace {

uint32_t project_t32_before(T32Decoder* dec, uint64_t expire_floor) noexcept {
    const uint32_t V = dec->v_max;
    uint32_t projected = 0u;

    for (;;) {
        uint16_t v_exp = kInvalidU16;
        uint64_t min_seq = 0u;
        Bit128 am = dec->active_vars_mask;
        while (!bit128_is_zero(am)) {
            const uint32_t v = bit128_first_set(am);
            bit128_clear(am, v);
            if (dec->var_meta[v].seq < expire_floor) {
                if (v_exp == kInvalidU16 || dec->var_meta[v].seq < min_seq) {
                    v_exp = static_cast<uint16_t>(v);
                    min_seq = dec->var_meta[v].seq;
                }
            }
        }
        if (v_exp == kInvalidU16) {
            break;
        }
        ++projected;
        ++dec->stats.projected_vars;

        T32VarMeta& vm = dec->var_meta[v_exp];

        // 1. Existential projection out of GF(2^32) body RREF (preserves exact RREF & masks!).
        if ((vm.flags & kVarBodySolved) != 0u) {
            dec_free_pending(dec, vm.body_slot);
            vm.body_slot = kInvalidU8;
        } else if (vm.body_piv_row != kInvalidU16) {
            const uint16_t p_exp = vm.body_piv_row;
            dec->body_piv[p_exp].valid = 0u;
            dec->body_piv[p_exp].piv_var = kInvalidU16;
            bit128_clear(dec->active_body_piv_mask, p_exp);
            std::memset(dec_body_row(dec, p_exp), 0, static_cast<size_t>(V) * sizeof(uint32_t));
            store_flag_row(dec->body_row_mask, dec->flag_row_words, p_exp, Bit128{});
            if (dec->active_body_pivots > 0u) {
                --dec->active_body_pivots;
            }
        } else {
            uint16_t p_sel = kInvalidU16;
            uint64_t best_p_seq = 0u;
            Bit128 pm = dec->active_body_piv_mask;
            while (!bit128_is_zero(pm)) {
                const uint32_t r = bit128_first_set(pm);
                bit128_clear(pm, r);
                const Bit128 rmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
                if (bit128_test(rmask, v_exp)) {
                    const uint16_t pv = dec->body_piv[r].piv_var;
                    if (p_sel == kInvalidU16 || dec->var_meta[pv].seq < best_p_seq) {
                        p_sel = static_cast<uint16_t>(r);
                        best_p_seq = dec->var_meta[pv].seq;
                    }
                }
            }
            if (p_sel != kInvalidU16) {
                uint32_t* sel_row = dec_body_row(dec, p_sel);
                Bit128 sel_mask = load_flag_row(dec->body_row_mask, dec->flag_row_words, p_sel);
                const uint16_t v_psel = dec->body_piv[p_sel].piv_var;
                const uint32_t inv_c = serval::gf32_inv_log(sel_row[v_exp]);
                {
                    Bit128 sm = sel_mask;
                    while (!bit128_is_zero(sm)) {
                        const uint32_t col = bit128_first_set(sm);
                        bit128_clear(sm, col);
                        sel_row[col] = (col == v_exp)
                                           ? 1u
                                           : serval::gf32_mul_log(sel_row[col], inv_c);
                    }
                }
                t32_scale_64b(*dec->kt, dec_body_rhs(dec, p_sel), dec_body_rhs(dec, p_sel), inv_c, false);

                Bit128 sel_free = sel_mask;
                bit128_clear(sel_free, v_exp);
                Bit128 qm = dec->active_body_piv_mask;
                bit128_clear(qm, p_sel);
                while (!bit128_is_zero(qm)) {
                    const uint32_t q = bit128_first_set(qm);
                    bit128_clear(qm, q);
                    Bit128 qmask = load_flag_row(dec->body_row_mask, dec->flag_row_words, q);
                    if (!bit128_test(qmask, v_exp)) {
                        continue;
                    }
                    uint32_t* qrow = dec_body_row(dec, q);
                    const uint32_t fac = qrow[v_exp];
                    qrow[v_exp] = 0u;
                    bit128_clear(qmask, v_exp);
                    Bit128 sf = sel_free;
                    while (!bit128_is_zero(sf)) {
                        const uint32_t col = bit128_first_set(sf);
                        bit128_clear(sf, col);
                        const uint32_t prev = bit128_test(qmask, col) ? qrow[col] : 0u;
                        const uint32_t nv = prev ^ serval::gf32_mul_log(fac, sel_row[col]);
                        qrow[col] = nv;
                        bit128_set_val(qmask, col, nv != 0u ? 1u : 0u);
                    }
                    store_flag_row(dec->body_row_mask, dec->flag_row_words, q, qmask);
                    t32_scale_64b(*dec->kt, dec_body_rhs(dec, q), dec_body_rhs(dec, p_sel), fac, true);
                }

                // Drop p_sel; v_psel transitions back to Free in body_mat!
                dec->var_meta[v_psel].body_piv_row = kInvalidU16;
                dec->body_piv[p_sel].valid = 0u;
                dec->body_piv[p_sel].piv_var = kInvalidU16;
                bit128_clear(dec->active_body_piv_mask, p_sel);
                std::memset(sel_row, 0, static_cast<size_t>(V) * sizeof(uint32_t));
                store_flag_row(dec->body_row_mask, dec->flag_row_words, p_sel, Bit128{});
                if (dec->active_body_pivots > 0u) {
                    --dec->active_body_pivots;
                }
            }
        }

        // 2. Existential projection out of GF(2) flag RREF (preserves exact RREF!).
        if ((vm.flags & kVarFlagSolved) == 0u) {
            if (bit128_test(dec->flag_active, v_exp)) {
                bit128_clear(dec->flag_active, v_exp);
                bit128_clear(dec->flag_rhs, v_exp);
                store_flag_row(dec->flag_mat, dec->flag_row_words, v_exp, Bit128{});
            } else {
                uint16_t u_sel = kInvalidU16;
                uint64_t best_u_seq = 0u;
                Bit128 fm = dec->flag_active;
                while (!bit128_is_zero(fm)) {
                    const uint32_t u = bit128_first_set(fm);
                    bit128_clear(fm, u);
                    const Bit128 urow = load_flag_row(dec->flag_mat, dec->flag_row_words, u);
                    if (bit128_test(urow, v_exp)) {
                        if (u_sel == kInvalidU16 || dec->var_meta[u].seq < best_u_seq) {
                            u_sel = static_cast<uint16_t>(u);
                            best_u_seq = dec->var_meta[u].seq;
                        }
                    }
                }
                if (u_sel != kInvalidU16) {
                    const Bit128 sel_mask = load_flag_row(dec->flag_mat, dec->flag_row_words, u_sel);
                    const uint8_t sel_rhs = bit128_test(dec->flag_rhs, u_sel) ? 1u : 0u;
                    Bit128 fm2 = dec->flag_active;
                    bit128_clear(fm2, u_sel);
                    while (!bit128_is_zero(fm2)) {
                        const uint32_t u = bit128_first_set(fm2);
                        bit128_clear(fm2, u);
                        Bit128 urow = load_flag_row(dec->flag_mat, dec->flag_row_words, u);
                        if (bit128_test(urow, v_exp)) {
                            bit128_xor_eq(urow, sel_mask);
                            store_flag_row(dec->flag_mat, dec->flag_row_words, u, urow);
                            const uint8_t cur_rhs = bit128_test(dec->flag_rhs, u) ? 1u : 0u;
                            bit128_set_val(dec->flag_rhs, u, static_cast<uint8_t>(cur_rhs ^ sel_rhs));
                        }
                    }
                    bit128_clear(dec->flag_active, u_sel);
                    bit128_clear(dec->flag_rhs, u_sel);
                    store_flag_row(dec->flag_mat, dec->flag_row_words, u_sel, Bit128{});
                }
            }
            dec->active_flag_pivots = bit128_popcount(dec->flag_active);
        }

        // 3. Retire v_exp completely, GC any newly unconstrained variables, and harvest!
        vm.seq = 0u;
        vm.body_piv_row = kInvalidU16;
        vm.flags = 0u;
        vm.body_slot = kInvalidU8;
        bit128_clear(dec->active_vars_mask, v_exp);
        if (dec->active_vars > 0u) {
            --dec->active_vars;
        }
        // GC any remaining unexpired active variable with zero occurrences in BOTH body_mat and
        // flag_mat (and neither body-solved nor flag-solved) so orphaned unconstrained vars don't
        // leak V slots, while preserving unexpired kVarFlagSolved constraints and letting expired
        // orphans be retired & accounted in projected_vars by the outer loop!
        Bit128 all_ref{};
        {
            Bit128 pm = dec->active_body_piv_mask;
            while (!bit128_is_zero(pm)) {
                const uint32_t r = bit128_first_set(pm);
                bit128_clear(pm, r);
                const Bit128 rm = load_flag_row(dec->body_row_mask, dec->flag_row_words, r);
                all_ref.lo |= rm.lo;
                all_ref.hi |= rm.hi;
            }
            Bit128 fm = dec->flag_active;
            while (!bit128_is_zero(fm)) {
                const uint32_t u = bit128_first_set(fm);
                bit128_clear(fm, u);
                const Bit128 rm = load_flag_row(dec->flag_mat, dec->flag_row_words, u);
                all_ref.lo |= rm.lo;
                all_ref.hi |= rm.hi;
            }
        }
        Bit128 gc_cand = bit128_andnot(dec->active_vars_mask, all_ref);
        while (!bit128_is_zero(gc_cand)) {
            const uint32_t w_i = bit128_first_set(gc_cand);
            bit128_clear(gc_cand, w_i);
            T32VarMeta& wm = dec->var_meta[w_i];
            if ((wm.flags & kVarBodySolved) != 0u ||
                (wm.flags & kVarFlagSolved) != 0u ||
                wm.seq < expire_floor ||
                wm.body_piv_row != kInvalidU16 ||
                bit128_test(dec->flag_active, w_i)) {
                continue;
            }
            wm.seq = 0u;
            wm.body_piv_row = kInvalidU16;
            wm.flags = 0u;
            wm.body_slot = kInvalidU8;
            bit128_clear(dec->active_vars_mask, w_i);
            if (dec->active_vars > 0u) {
                --dec->active_vars;
            }
        }
        harvest_and_publish_joint(dec, true);
    }

    return projected;
}

}  // namespace

uint32_t t32_decoder_project_expired(T32Decoder* dec) noexcept {
    if (dec == nullptr || dec->magic != kT32DecMagicTag || !dec->has_any_event ||
        dec->deliv_count > 0u) {
        return 0u;
    }
    const uint64_t floor_span = static_cast<uint64_t>(dec->ring_cap);
    if (dec->high_end <= floor_span) {
        return 0u;
    }
    return project_t32_before(dec, dec->high_end - floor_span);
}

}  // namespace serval::v2::stream
