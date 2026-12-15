// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/v2_stream/r4_stream.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <algorithm>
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

inline constexpr uint64_t kR4EncMagic = 0x5356325234454E43ULL;  // "SV2R4ENC"
inline constexpr uint32_t kMaxFifoCap = 5u;

// Exact division-free mod 65535 for every u32 and u64 (2^16 == 1 mod 65535).
[[nodiscard]] inline uint32_t mod65535_u32(uint32_t p) noexcept {
    p = (p & 0xFFFFu) + (p >> 16u);
    p = (p & 0xFFFFu) + (p >> 16u);
    return (p >= 65535u) ? (p - 65535u) : p;
}

[[nodiscard]] inline uint32_t mod65535_u64(uint64_t s) noexcept {
    uint32_t acc = static_cast<uint32_t>(s & 0xFFFFULL) +
                   static_cast<uint32_t>((s >> 16u) & 0xFFFFULL) +
                   static_cast<uint32_t>((s >> 32u) & 0xFFFFULL) +
                   static_cast<uint32_t>(s >> 48u);
    acc = (acc & 0xFFFFu) + (acc >> 16u);
    acc = (acc & 0xFFFFu) + (acc >> 16u);
    return (acc >= 65535u) ? (acc - 65535u) : acc;
}

inline void scale_gf16_fast(const serval::KernelTable& kt,
                            uint8_t* dst,
                            const uint8_t* src,
                            uint16_t c,
                            size_t coded_bytes) noexcept {
    if (c >= 256u) {
        const size_t half = coded_bytes >> 1u;
        kt.scale_gf16(dst, dst + half, src, src + half, c, half);
        return;
    }
    if (c == 1u) {
        if (dst != src) {
            std::memcpy(dst, src, coded_bytes);
        }
        return;
    }
    if (c == 0u) {
        std::memset(dst, 0, coded_bytes);
        return;
    }
    kt.scale_gf8(dst, src, static_cast<uint8_t>(c), coded_bytes);
}

inline void mul_add_gf16_fast(const serval::KernelTable& kt,
                              uint8_t* dst,
                              const uint8_t* src,
                              uint16_t c,
                              size_t coded_bytes) noexcept {
    if (c >= 256u) {
        const size_t half = coded_bytes >> 1u;
        kt.mul_add_gf16(dst, dst + half, src, src + half, c, half);
        return;
    }
    if (c == 1u) {
        kt.xor_buf(dst, src, coded_bytes);
        return;
    }
    if (c == 0u) {
        return;
    }
    kt.mul_add_gf8(dst, src, static_cast<uint8_t>(c), coded_bytes);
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
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
    if (num_dst == 1u && kt.isa == serval::IsaLevel::Avx512Gfni) {
        stream_dot_gf16_1dst_avx512_gfni(dsts[0], srcs, mat_row_major, num_src, coded_bytes, accumulate);
        return;
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
    if (num_dst == 1u && kt.isa == serval::IsaLevel::Avx2Gfni) {
        stream_dot_gf16_1dst_avx2_gfni(dsts[0], srcs, mat_row_major, num_src, coded_bytes, accumulate);
        return;
    }
#endif
    if (num_dst == 1u && num_src == 1u) {
        if (accumulate) {
            mul_add_gf16_fast(kt, dsts[0], srcs[0], mat_row_major[0], coded_bytes);
        } else {
            scale_gf16_fast(kt, dsts[0], srcs[0], mat_row_major[0], coded_bytes);
        }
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
    if (num_src == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, coded_bytes);
        }
        return;
    }
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
    if (kt.isa == serval::IsaLevel::Avx512Gfni) {
        stream_dot_gf32_1dst_avx512_gfni(dst, srcs, coeffs, num_src, coded_bytes, accumulate);
        return;
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
    if (kt.isa == serval::IsaLevel::Avx2Gfni) {
        stream_dot_gf32_1dst_avx2_gfni(dst, srcs, coeffs, num_src, coded_bytes, accumulate);
        return;
    }
#endif
    if (num_src == 1u) {
        if (accumulate) {
            packet_mul_add_gf32(kt, dst, srcs[0], coeffs[0], coded_bytes);
        } else {
            packet_scale_gf32(kt, dst, srcs[0], coeffs[0], coded_bytes);
        }
        return;
    }
    const size_t q = coded_bytes >> 2u;
    uint8_t* d0[1] = {dst};
    uint8_t* d1[1] = {dst + 2u * q};
    uint8_t* d2[1] = {dst + q};
    uint8_t* d3[1] = {dst + 3u * q};
    const uint8_t* s0[8];
    const uint8_t* s1[8];
    const uint8_t* s2[8];
    const uint8_t* s3[8];
    for (uint32_t j = 0u; j < num_src; ++j) {
        const uint8_t* p = srcs[j];
        s0[j] = p;
        s1[j] = p + 2u * q;
        s2[j] = p + q;
        s3[j] = p + 3u * q;
    }
    kt.matmul_gf32(serval::make_plane_rows4(d0, d1, d2, d3), 1u,
                   serval::make_const_plane_rows4(s0, s1, s2, s3), num_src,
                   coeffs, 0u, q, accumulate);
}

struct R4EncLayout {
    size_t hdr_bytes = 0u;
    size_t raw_off = 0u;
    size_t raw_tags_off = 0u;
    size_t banks_off = 0u;
    size_t btags_off = 0u;
    size_t moments_off = 0u;
    size_t delay_fifo_off = 0u;
    size_t scratch_off = 0u;
    size_t total_bytes = 0u;

    R4ProfileParams r4{};
    uint32_t m_mom = 4u;
    uint32_t r_delay = 4u;
    uint32_t fifo_cap = 3u;
    bool lazy_mode = false;
    size_t coded_bytes = 0u;
};

}  // namespace

struct alignas(64) R4Encoder {
    uint64_t magic = 0u;
    serval_v2_options_t opts{};
    R4ProfileParams r4{};
    const serval::KernelTable* kt = nullptr;

    void* workspace_base = nullptr;
    size_t workspace_bytes = 0u;
    size_t coded_bytes = 0u;

    uint32_t m_mom = 4u;
    uint32_t r_delay = 4u;      // 4 for W in {64, 1024} (W % L == 4); 0 otherwise
    uint32_t fifo_cap = 3u;     // D = 3 (LAW_DEFAULT / R6) or D = 5 (LAW_R4_D5)
    bool lazy_mode = false;     // Mode 2B copy-only add_source
    bool ref_shake128 = false;

    // Sub-arena pointers inside caller workspace.
    uint8_t* raw_data = nullptr;        // W * coded_bytes
    uint64_t* raw_tags = nullptr;       // W * 8 (0 = empty, seq + 1 = live seq)
    uint8_t* banks_data = nullptr;      // 2 * L * coded_bytes (Mode 2A) or L * coded_bytes (Mode 2B)
    uint64_t* btags = nullptr;          // 2 * L * 8 generation tags (Mode 2A)
    uint8_t* moments_data = nullptr;    // m_mom * coded_bytes
    uint8_t* delay_fifo_data = nullptr; // (r_delay + fifo_cap) * coded_bytes
    uint8_t* scratch_data = nullptr;    // 8 * coded_bytes ([0..3]=active scratch, [4..7]=pool tail)

    // Sequence & window state.
    uint64_t base_seq = 0u;
    uint64_t t_count = 0u;
    uint64_t next_seq = 0u;

    // Moving-origin shifted moment state (h_cur aligned to 256 for W >= 256; 0 for W < 256).
    uint16_t moment_origin = 0u;

    // 2-bank rolling state (Mode 2A).
    uint32_t cur_bank = 0u;
    uint64_t cur_q = 0u;
    uint64_t cur_gen = 1u;
    uint64_t nxt_q = 1u;
    uint64_t nxt_gen = 2u;
    uint64_t gen_counter = 2u;

    bool has_emitted = false;
    uint64_t next_repair_ord = 0u;
    uint32_t bank_step_j = 0u;      // Number of repair steps already executed in cur_q [0..L]
    uint32_t scan_start = 0u;       // Circular physical ring start for nxt_bank
    uint32_t next_cursor = 0u;      // Number of physical slots scanned in nxt_bank [0..W]
    uint32_t folded_a = 0u;         // Number of residue classes folded in nxt_bank [0..A]
    uint32_t c_hat = 4u;            // Cadence hint for circular scan offset

    // Zero-copy pool index mapping over delay_fifo_data[0 .. r_delay + fifo_cap - 1].
    uint8_t delay_idx[4]{};
    uint8_t fifo_idx[kMaxFifoCap]{};

    // Delay ring (4 slots) & bounded D-FIFO metadata.
    uint64_t delay_seq[4]{};
    uint16_t delay_res[4]{};           // delay_seq[i] % L (zero idiv on emit_repair!)
    uint8_t  delay_valid_slot[4]{};

    uint32_t fifo_head = 0u;
    uint32_t fifo_count = 0u;
    uint16_t fifo_res[kMaxFifoCap]{};  // residue in [0, L)
    uint16_t next_seq_mod_L = 0u;      // incremental next_seq % L (zero idiv on hot path!)
    uint16_t w_mod_L = 0u;             // precomputed W % L
    uint32_t step_L = 0u;              // precomputed 65535u / L
    uint64_t cached_rep_ord = 0u;
    uint64_t cached_q_r = 0u;
    uint32_t cached_j_r = 0u;
    uint32_t cached_h_r = 0u;

    // Precomputed rho^k in GF(2^8) for k in [0, d) and fast bin_r -> (a, k) LUTs (L <= 255).
    uint8_t rho_pows[8]{};
    uint8_t bin_to_a[256]{};
    uint8_t bin_to_k[256]{};

    // Per-emit incremental work counters (bounded <= 14 scans, <= 2 folds per sequential emit).
    uint32_t last_emit_scans = 0u;
    uint32_t last_emit_folds = 0u;
};

namespace {

[[nodiscard]] bool compute_r4_enc_layout(const serval_v2_options_t& opts, R4EncLayout& out) noexcept {
    R4ProfileParams pp{};
    if (!r4_get_profile_params(opts.w, pp)) {
        return false;
    }
    const bool lazy = (opts.flags & SERVAL_V2_FLAG_LAZY_FULL_SCAN) != 0u;
    const uint32_t m_mom = (opts.coding_law == SERVAL_V2_LAW_R6_ORTHO) ? 6u : 4u;
    const uint32_t r_delay = ((opts.w % pp.L) == 4u) ? 4u : 0u;
    const uint32_t fifo_cap = (opts.coding_law == SERVAL_V2_LAW_R4_D5) ? 5u : 3u;
    const size_t coded_bytes = static_cast<size_t>(opts.packet_bytes);

    out = R4EncLayout{};
    out.r4 = pp;
    out.m_mom = m_mom;
    out.r_delay = r_delay;
    out.fifo_cap = fifo_cap;
    out.lazy_mode = lazy;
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
    if (!alloc(sizeof(R4Encoder), out.hdr_bytes)) return false;
    if (!checked_mul_sz(opts.w, coded_bytes, sz) || !alloc(sz, out.raw_off)) return false;
    if (!checked_mul_sz(opts.w, sizeof(uint64_t), sz) || !alloc(sz, out.raw_tags_off)) return false;

    if (lazy) {
        if (!checked_mul_sz(pp.L, coded_bytes, sz) || !alloc(sz, out.banks_off)) return false;
        out.btags_off = cur;
        if (!checked_mul_sz(m_mom, coded_bytes, sz) || !alloc(sz, out.moments_off)) return false;
        out.delay_fifo_off = cur;
        if (!checked_mul_sz(2u, coded_bytes, sz) || !alloc(sz, out.scratch_off)) return false;
    } else {
        if (!checked_mul_sz(static_cast<size_t>(2u) * pp.L, coded_bytes, sz) ||
            !alloc(sz, out.banks_off)) return false;
        if (!checked_mul_sz(static_cast<size_t>(2u) * pp.L, sizeof(uint64_t), sz) ||
            !alloc(sz, out.btags_off)) return false;
        if (!checked_mul_sz(m_mom, coded_bytes, sz) || !alloc(sz, out.moments_off)) return false;
        if (!checked_mul_sz(static_cast<size_t>(r_delay + fifo_cap), coded_bytes, sz) ||
            !alloc(sz, out.delay_fifo_off)) return false;
        if (!checked_mul_sz(8u, coded_bytes, sz) || !alloc(sz, out.scratch_off)) return false;
    }

    out.total_bytes = cur;
    return true;
}

[[nodiscard]] inline uint8_t* raw_slot(R4Encoder* enc, uint32_t phys) noexcept {
    return enc->raw_data + static_cast<size_t>(phys) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* bank_slot(R4Encoder* enc, uint32_t bank_idx, uint32_t slot) noexcept {
    return enc->banks_data +
           (static_cast<size_t>(bank_idx) * enc->r4.L + slot) * enc->coded_bytes;
}

[[nodiscard]] inline uint64_t& bank_tag(R4Encoder* enc, uint32_t bank_idx, uint32_t slot) noexcept {
    return enc->btags[static_cast<size_t>(bank_idx) * enc->r4.L + slot];
}

[[nodiscard]] inline uint8_t* moment_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return enc->moments_data + static_cast<size_t>(idx) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* scratch_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return enc->scratch_data + static_cast<size_t>(idx) * enc->coded_bytes;
}

// Zero-copy pool accessor over delay_fifo_data[0 .. r_delay + fifo_cap - 1].
[[nodiscard]] inline uint8_t* pool_slot(R4Encoder* enc, uint8_t pool_idx) noexcept {
    return enc->delay_fifo_data + static_cast<size_t>(pool_idx) * enc->coded_bytes;
}

[[nodiscard]] inline uint8_t* delay_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return pool_slot(enc, enc->delay_idx[idx]);
}

[[nodiscard]] inline uint8_t* fifo_slot(R4Encoder* enc, uint32_t idx) noexcept {
    return pool_slot(enc, enc->fifo_idx[idx]);
}

inline void init_pool_indices(R4Encoder* enc) noexcept {
    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->delay_idx[i] = static_cast<uint8_t>(i);
    }
    for (uint32_t i = 0u; i < enc->fifo_cap; ++i) {
        enc->fifo_idx[i] = static_cast<uint8_t>(enc->r_delay + i);
    }
}

[[nodiscard]] inline bool is_phys_scanned(const R4Encoder* enc, uint32_t phys) noexcept {
    const uint32_t mask = enc->r4.w - 1u;
    const uint32_t rel = (phys - enc->scan_start) & mask;
    return rel < enc->next_cursor;
}

[[nodiscard]] inline uint16_t bank_gf16_coeff(const R4Encoder* enc, uint64_t q_bank, uint64_t seq) noexcept {
    const uint32_t b_q = r4_bank_base_freq(enc->r4, q_bank);
    const uint32_t exp_idx = mod65535_u32(b_q * mod65535_u64(seq));
    return serval::gf16_log_exp_tables().exp_table[exp_idx];
}

// Fold a pre-scaled GF(2^16) delta for residue `bin_r` into a FOLDED bank:
// Direct hoisted-broadcast scale_gf8/mul_add_gf8/xor_buf beats matmul_gf8(4x1) by ~1.75x on 1-src updates!
inline void add_scaled_delta_to_folded_bank(R4Encoder* enc,
                                            uint32_t bank_idx,
                                            uint64_t gen,
                                            uint32_t bin_r,
                                            const uint8_t* scaled_delta) noexcept {
    const uint32_t d = enc->r4.d;
    const uint32_t a = enc->bin_to_a[bin_r];
    const uint32_t k = enc->bin_to_k[bin_r];
    const uint32_t base = a * d;
    const size_t S = enc->coded_bytes;
    const serval::KernelTable& kt = *enc->kt;

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS) || defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
    const bool is_avx512_gfni =
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
        (kt.isa == serval::IsaLevel::Avx512Gfni);
#else
        false;
#endif
    const bool is_avx2_gfni =
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
        (kt.isa == serval::IsaLevel::Avx2Gfni);
#else
        false;
#endif
    if (d <= 8u && (is_avx512_gfni || is_avx2_gfni)) {
        uint8_t c8s[8];
        uint32_t init_mask = 0u;
        uint32_t hk = 0u;
        for (uint32_t h = 0u; h < d; ++h) {
            c8s[h] = (k == 0u) ? 1u : enc->rho_pows[hk];
            hk += k;
            if (hk >= d) hk -= d;
            uint64_t& tag = bank_tag(enc, bank_idx, base + h);
            if (tag != gen) {
                tag = gen;
                init_mask |= (uint32_t{1u} << h);
            }
        }
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
        if (is_avx512_gfni) {
            stream_r4_add_d_gf8_avx512_gfni(bank_slot(enc, bank_idx, base), scaled_delta,
                                            c8s, init_mask, d, S);
            return;
        }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
        stream_r4_add_d_gf8_avx2_gfni(bank_slot(enc, bank_idx, base), scaled_delta,
                                      c8s, init_mask, d, S);
        return;
#endif
    }
#endif

    if (k == 0u) {
        for (uint32_t h = 0u; h < d; ++h) {
            uint8_t* dst = bank_slot(enc, bank_idx, base + h);
            uint64_t& tag = bank_tag(enc, bank_idx, base + h);
            if (tag != gen) {
                tag = gen;
                std::memcpy(dst, scaled_delta, S);
            } else {
                kt.xor_buf(dst, scaled_delta, S);
            }
        }
        return;
    }

    // h == 0 always has c8 == 1 (rho^0 == 1).
    {
        uint8_t* dst0 = bank_slot(enc, bank_idx, base);
        uint64_t& tag0 = bank_tag(enc, bank_idx, base);
        if (tag0 != gen) {
            tag0 = gen;
            std::memcpy(dst0, scaled_delta, S);
        } else {
            kt.xor_buf(dst0, scaled_delta, S);
        }
    }
    uint32_t hk = k;
    for (uint32_t h = 1u; h < d; ++h) {
        const uint8_t c8 = enc->rho_pows[hk];
        hk += k;
        if (hk >= d) hk -= d;
        uint8_t* dst = bank_slot(enc, bank_idx, base + h);
        uint64_t& tag = bank_tag(enc, bank_idx, base + h);
        if (tag != gen) {
            tag = gen;
            kt.scale_gf8(dst, scaled_delta, c8, S);
        } else {
            kt.mul_add_gf8(dst, scaled_delta, c8, S);
        }
    }
}

// Directly accumulate (raw_pkt * c16) into nxt_bank for residue `bin_r` (zero scratch roundtrip when raw!).
inline void add_raw_gf16_to_nxt_bank(R4Encoder* enc,
                                     uint32_t bin_r,
                                     const uint8_t* raw_pkt,
                                     uint16_t c16) noexcept {
    const uint32_t nxt_bank = 1u - enc->cur_bank;
    const uint32_t d = enc->r4.d;
    const uint32_t a = enc->bin_to_a[bin_r];
    const uint32_t k = enc->bin_to_k[bin_r];
    if (a < enc->folded_a) {
        uint8_t* tmp = scratch_slot(enc, 3u);
        scale_gf16_fast(*enc->kt, tmp, raw_pkt, c16, enc->coded_bytes);
        add_scaled_delta_to_folded_bank(enc, nxt_bank, enc->nxt_gen, bin_r, tmp);
    } else {
        const uint32_t slot = a * d + k;
        uint8_t* dst = bank_slot(enc, nxt_bank, slot);
        uint64_t& tag = bank_tag(enc, nxt_bank, slot);
        if (tag != enc->nxt_gen) {
            tag = enc->nxt_gen;
            scale_gf16_fast(*enc->kt, dst, raw_pkt, c16, enc->coded_bytes);
        } else {
            mul_add_gf16_fast(*enc->kt, dst, raw_pkt, c16, enc->coded_bytes);
        }
    }
}

inline void drain_one_fifo(R4Encoder* enc) noexcept {
    if (enc->fifo_count == 0u) {
        return;
    }
    const uint32_t slot = enc->fifo_head;
    const uint32_t bin_r = enc->fifo_res[slot];
    add_scaled_delta_to_folded_bank(enc, enc->cur_bank, enc->cur_gen, bin_r, fifo_slot(enc, slot));
    const uint32_t next_head = slot + 1u;
    enc->fifo_head = (next_head == enc->fifo_cap) ? 0u : next_head;
    --enc->fifo_count;
}

// General copy-enqueue used only by r_delay == 0 path (W in {128, 4096, 16384}).
inline void enqueue_cur_fifo(R4Encoder* enc, uint32_t bin_r, const uint8_t* delta_buf) noexcept {
    if (enc->fifo_count == enc->fifo_cap) {
        drain_one_fifo(enc);
    }
    uint32_t tail = enc->fifo_head + enc->fifo_count;
    if (tail >= enc->fifo_cap) tail -= enc->fifo_cap;
    std::memcpy(fifo_slot(enc, tail), delta_buf, enc->coded_bytes);
    enc->fifo_res[tail] = static_cast<uint16_t>(bin_r);
    ++enc->fifo_count;
}

// Fold one residue class `a` in nxt_bank from raw B[a*d + 0..d-1] to folded C[a*d + 0..d-1]:
// - F[1 .. d-1] (4 rows for d=5 -> ONE single tile<4>!) computed in 1 matmul_gf8 into scratch[0..d-2].
// - F[0] = XOR_{k=0}^{d-1} raw[k] computed directly IN-PLACE into bank[base + 0] (0 GF8 muls, 0 memcpy!).
// - Copy contiguous F[1 .. d-1] from scratch[0 .. d-2] into bank[base + 1 .. base + d - 1].
void fold_nxt_class(R4Encoder* enc, uint32_t a) noexcept {
    const uint32_t nxt_bank = 1u - enc->cur_bank;
    const uint64_t gen = enc->nxt_gen;
    const uint32_t d = enc->r4.d;
    const uint32_t base = a * d;
    const size_t S = enc->coded_bytes;

    bool any_live = false;
    for (uint32_t k = 0u; k < d; ++k) {
        if (bank_tag(enc, nxt_bank, base + k) == gen) {
            any_live = true;
            break;
        }
    }
    if (!any_live) {
        return;
    }

    const uint8_t* raw_ptrs[8];
    for (uint32_t k = 0u; k < d; ++k) {
        uint8_t* p = bank_slot(enc, nxt_bank, base + k);
        if (bank_tag(enc, nxt_bank, base + k) != gen) {
            std::memset(p, 0, S);
            bank_tag(enc, nxt_bank, base + k) = gen;
        }
        raw_ptrs[k] = p;
    }

    if (d > 1u) {
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
        if (enc->kt->isa == serval::IsaLevel::Avx512Gfni) {
            stream_r4_fold_class_gf8_avx512_gfni(bank_slot(enc, nxt_bank, base), d, enc->rho_pows, S);
            return;
        }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
        if (enc->kt->isa == serval::IsaLevel::Avx2Gfni) {
            stream_r4_fold_class_gf8_avx2_gfni(bank_slot(enc, nxt_bank, base), d, enc->rho_pows, S);
            return;
        }
#endif
        uint8_t* scr_dsts[8];
        uint8_t mat_hi[7u * 8u];
        for (uint32_t h = 1u; h < d; ++h) {
            scr_dsts[h - 1u] = scratch_slot(enc, h - 1u);
            uint32_t hk = 0u;
            for (uint32_t k = 0u; k < d; ++k) {
                mat_hi[(h - 1u) * d + k] = enc->rho_pows[hk];
                hk += h;
                if (hk >= d) hk -= d;
            }
        }
        enc->kt->matmul_gf8(scr_dsts, d - 1u, raw_ptrs, d, mat_hi, 0u, S, /*accumulate=*/false);

        uint8_t* f0 = bank_slot(enc, nxt_bank, base);
        for (uint32_t k = 1u; k < d; ++k) {
            enc->kt->xor_buf(f0, raw_ptrs[k], S);
        }

        std::memcpy(bank_slot(enc, nxt_bank, base + 1u), scratch_slot(enc, 0u),
                    static_cast<size_t>(d - 1u) * S);
    }
}

// Start fresh nxt_bank for bank epoch `q_new` in O(1) via generation bump.
// Invariant: nxt_bank holds the exact contribution of every live s in [win_lo, newest_lo)
// whose physical slot has been scanned (`is_phys_scanned(phys) == true`).
void start_next_bank(R4Encoder* enc, uint64_t q_new) noexcept {
    enc->nxt_q = q_new;
    enc->nxt_gen = ++enc->gen_counter;
    const uint32_t offset = static_cast<uint32_t>(
        (enc->next_seq + std::min<uint64_t>(static_cast<uint64_t>(enc->r4.scan_steps) * enc->c_hat,
                                            enc->r4.w)) &
        static_cast<uint64_t>(enc->r4.w - 1u));
    enc->scan_start = offset;
    enc->next_cursor = 0u;
    enc->folded_a = 0u;
}

// Advance nxt_bank by one repair-step `j` in `[0, L)`:
//   - j < scan_steps: division-free incremental scan straight into raw nxt_bank (`folded_a == 0`!)
//   - j >= scan_steps: fold <= 2 residue classes per emit via single tile<4> matmul_gf8 + in-place F[0]
void advance_next_bank_step(R4Encoder* enc, uint32_t step_j) noexcept {
    const uint32_t n = enc->r4.scan_steps;
    const uint32_t W = enc->r4.w;
    const uint32_t mask = W - 1u;

    if (step_j < n) {
        const uint32_t target = static_cast<uint32_t>(
            (static_cast<uint64_t>(step_j + 1u) * W) / static_cast<uint64_t>(n));
        const uint64_t delay_cnt =
            (enc->t_count < enc->r_delay) ? enc->t_count : static_cast<uint64_t>(enc->r_delay);
        const uint64_t newest_lo = enc->next_seq - delay_cnt;
        const uint64_t win_lo = (enc->t_count > W) ? (enc->next_seq - W) : enc->base_seq;

        const uint32_t nxt_bank = 1u - enc->cur_bank;
        const uint64_t nxt_gen = enc->nxt_gen;
        const uint32_t L = enc->r4.L;
        const uint32_t d = enc->r4.d;
        const uint32_t b_q = r4_bank_base_freq(enc->r4, enc->nxt_q);
        const uint16_t* const exp_tbl = serval::gf16_log_exp_tables().exp_table;
        const size_t S = enc->coded_bytes;
        const serval::KernelTable& kt = *enc->kt;

        bool has_prev = false;
        uint64_t prev_s = 0u;
        uint32_t exp_idx = 0u;
        uint32_t bin_r = 0u;

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS) || defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
        const bool is_avx512_gfni =
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
            (kt.isa == serval::IsaLevel::Avx512Gfni);
#else
            false;
#endif
        const bool is_avx2_gfni =
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
            (kt.isa == serval::IsaLevel::Avx2Gfni);
#else
            false;
#endif
        const bool use_batch = (enc->folded_a == 0u) && (is_avx512_gfni || is_avx2_gfni);
#else
        const bool use_batch = false;
#endif

        if (use_batch) {
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS) || defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
            uint8_t* sc_dsts[64];
            const uint8_t* sc_srcs[64];
            uint16_t sc_c16[64];
            uint64_t init_mask = 0u;
            uint32_t sc_cnt = 0u;
            auto flush_scan = [&]() noexcept {
                if (sc_cnt == 0u) return;
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
                if (is_avx512_gfni) {
                    stream_batch_mul_add_gf16_avx512_gfni(sc_dsts, sc_srcs, sc_c16, init_mask, sc_cnt, S);
                } else
#endif
                {
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
                    stream_batch_mul_add_gf16_avx2_gfni(sc_dsts, sc_srcs, sc_c16, init_mask, sc_cnt, S);
#endif
                }
                sc_cnt = 0u;
                init_mask = 0u;
            };

            while (enc->next_cursor < target) {
                const uint32_t phys = (enc->scan_start + enc->next_cursor) & mask;
                ++enc->next_cursor;
                ++enc->last_emit_scans;
                const uint64_t tag = enc->raw_tags[phys];
                if (tag == 0u) {
                    has_prev = false;
                    continue;
                }
                const uint64_t s = tag - 1u;
                if (s < win_lo || s >= enc->next_seq) {
                    has_prev = false;
                    continue;
                }
                if (enc->r_delay > 0u && s >= newest_lo) {
                    has_prev = false;
                    continue;
                }
                if (has_prev && s == prev_s + 1u) {
                    exp_idx += b_q;
                    if (exp_idx >= 65535u) exp_idx -= 65535u;
                    if (++bin_r == L) bin_r = 0u;
                } else {
                    exp_idx = mod65535_u32(b_q * mod65535_u64(s));
                    bin_r = static_cast<uint32_t>(s % L);
                    has_prev = true;
                }
                prev_s = s;

                const uint32_t a = enc->bin_to_a[bin_r];
                const uint32_t k = enc->bin_to_k[bin_r];
                const uint32_t slot = a * d + k;
                sc_dsts[sc_cnt] = bank_slot(enc, nxt_bank, slot);
                sc_srcs[sc_cnt] = raw_slot(enc, phys);
                sc_c16[sc_cnt] = exp_tbl[exp_idx];
                uint64_t& btag = bank_tag(enc, nxt_bank, slot);
                if (btag != nxt_gen) {
                    btag = nxt_gen;
                    init_mask |= (uint64_t{1u} << sc_cnt);
                }
                ++sc_cnt;
                if (sc_cnt == 64u) flush_scan();
            }
            flush_scan();
#endif
        } else {
            while (enc->next_cursor < target) {
                const uint32_t phys = (enc->scan_start + enc->next_cursor) & mask;
                ++enc->next_cursor;
                ++enc->last_emit_scans;
                const uint64_t tag = enc->raw_tags[phys];
                if (tag == 0u) {
                    has_prev = false;
                    continue;
                }
                const uint64_t s = tag - 1u;
                if (s < win_lo || s >= enc->next_seq) {
                    has_prev = false;
                    continue;
                }
                if (enc->r_delay > 0u && s >= newest_lo) {
                    has_prev = false;
                    continue;
                }
                if (has_prev && s == prev_s + 1u) {
                    exp_idx += b_q;
                    if (exp_idx >= 65535u) exp_idx -= 65535u;
                    if (++bin_r == L) bin_r = 0u;
                } else {
                    exp_idx = mod65535_u32(b_q * mod65535_u64(s));
                    bin_r = static_cast<uint32_t>(s % L);
                    has_prev = true;
                }
                prev_s = s;

                const uint16_t c16 = exp_tbl[exp_idx];
                const uint32_t a = enc->bin_to_a[bin_r];
                const uint32_t k = enc->bin_to_k[bin_r];
                const uint8_t* src = raw_slot(enc, phys);
                if (a < enc->folded_a) {
                    add_raw_gf16_to_nxt_bank(enc, bin_r, src, c16);
                } else {
                    const uint32_t slot = a * d + k;
                    uint8_t* dst = bank_slot(enc, nxt_bank, slot);
                    uint64_t& btag = bank_tag(enc, nxt_bank, slot);
                    if (btag != nxt_gen) {
                        btag = nxt_gen;
                        scale_gf16_fast(kt, dst, src, c16, S);
                    } else {
                        mul_add_gf16_fast(kt, dst, src, c16, S);
                    }
                }
            }
        }
    } else {
        uint32_t to_fold = 2u;
        while (to_fold > 0u && enc->folded_a < enc->r4.A) {
            fold_nxt_class(enc, enc->folded_a);
            ++enc->folded_a;
            ++enc->last_emit_folds;
            --to_fold;
        }
    }
}

// Complete any remaining steps of nxt_bank before swapping cur_bank <- nxt_bank in O(1),
// populating the <= 4 newest delay_slot entries directly from raw_data for cur_q!
void finish_and_swap_banks(R4Encoder* enc) noexcept {
    while (enc->bank_step_j < enc->r4.L) {
        advance_next_bank_step(enc, enc->bank_step_j);
        ++enc->bank_step_j;
    }
    if (enc->next_cursor < enc->r4.w) {
        advance_next_bank_step(enc, enc->r4.scan_steps - 1u);
    }
    while (enc->folded_a < enc->r4.A) {
        fold_nxt_class(enc, enc->folded_a);
        ++enc->folded_a;
        ++enc->last_emit_folds;
    }

    enc->cur_bank = 1u - enc->cur_bank;
    enc->cur_q = enc->nxt_q;
    enc->cur_gen = enc->nxt_gen;
    enc->fifo_head = 0u;
    enc->fifo_count = 0u;
    enc->bank_step_j = 0u;

    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->delay_valid_slot[i] = 0u;
        enc->delay_seq[i] = 0u;
        enc->delay_res[i] = 0u;
    }
    if (enc->r_delay > 0u && enc->t_count > 0u) {
        const uint32_t W = enc->r4.w;
        const uint32_t mask = W - 1u;
        const uint32_t L = enc->r4.L;
        const uint64_t delay_cnt =
            (enc->t_count < enc->r_delay) ? enc->t_count : static_cast<uint64_t>(enc->r_delay);
        const uint64_t newest_lo = enc->next_seq - delay_cnt;
        const uint32_t b_q = r4_bank_base_freq(enc->r4, enc->cur_q);
        const uint16_t* const exp_tbl = serval::gf16_log_exp_tables().exp_table;
        uint32_t exp_idx = mod65535_u32(b_q * mod65535_u64(newest_lo));
        uint32_t res_s = static_cast<uint32_t>(newest_lo % L);
        uint8_t* d_dsts[4];
        const uint8_t* d_srcs[4];
        uint16_t d_c16s[4];
        uint32_t d_cnt = 0u;
        for (uint64_t s = newest_lo; s < enc->next_seq; ++s) {
            const uint32_t phys = static_cast<uint32_t>(s & mask);
            const uint32_t dslot = static_cast<uint32_t>(s & 3u);
            d_dsts[d_cnt] = delay_slot(enc, dslot);
            d_srcs[d_cnt] = raw_slot(enc, phys);
            d_c16s[d_cnt] = exp_tbl[exp_idx];
            ++d_cnt;
            enc->delay_seq[dslot] = s;
            enc->delay_res[dslot] = static_cast<uint16_t>(res_s);
            enc->delay_valid_slot[dslot] = 1u;
            exp_idx += b_q;
            if (exp_idx >= 65535u) exp_idx -= 65535u;
            if (++res_s == L) res_s = 0u;
        }
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
        if (enc->kt->isa == serval::IsaLevel::Avx512Gfni) {
            stream_batch_mul_add_gf16_avx512_gfni(d_dsts, d_srcs, d_c16s, 0xFULL, d_cnt, enc->coded_bytes);
        } else
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
        if (enc->kt->isa == serval::IsaLevel::Avx2Gfni) {
            stream_batch_mul_add_gf16_avx2_gfni(d_dsts, d_srcs, d_c16s, 0xFULL, d_cnt, enc->coded_bytes);
        } else
#endif
        {
            for (uint32_t i = 0u; i < d_cnt; ++i) {
                scale_gf16_fast(*enc->kt, d_dsts[i], d_srcs[i], d_c16s[i], enc->coded_bytes);
            }
        }
    }

    start_next_bank(enc, enc->cur_q + 1u);
}

void rebuild_cur_bank_direct(R4Encoder* enc, uint64_t q_target) noexcept {
    enc->cur_q = q_target;
    enc->cur_gen = ++enc->gen_counter;
    enc->fifo_head = 0u;
    enc->fifo_count = 0u;
    enc->bank_step_j = 0u;
    init_pool_indices(enc);
    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->delay_valid_slot[i] = 0u;
        enc->delay_seq[i] = 0u;
        enc->delay_res[i] = 0u;
    }

    const uint32_t W = enc->r4.w;
    const uint64_t win_lo = (enc->t_count > W) ? (enc->next_seq - W) : enc->base_seq;
    const uint64_t delay_cnt =
        (enc->t_count < enc->r_delay) ? enc->t_count : static_cast<uint64_t>(enc->r_delay);
    const uint64_t newest_lo = enc->next_seq - delay_cnt;

    uint8_t* tmp = scratch_slot(enc, 0u);
    for (uint64_t s = win_lo; s < enc->next_seq; ++s) {
        const uint32_t phys = static_cast<uint32_t>(s & static_cast<uint64_t>(W - 1u));
        const uint16_t c16 = bank_gf16_coeff(enc, enc->cur_q, s);
        if (enc->r_delay > 0u && s >= newest_lo) {
            const uint32_t dslot = static_cast<uint32_t>(s & 3u);
            scale_gf16_fast(*enc->kt, delay_slot(enc, dslot), raw_slot(enc, phys), c16, enc->coded_bytes);
            enc->delay_seq[dslot] = s;
            enc->delay_res[dslot] = static_cast<uint16_t>(s % enc->r4.L);
            enc->delay_valid_slot[dslot] = 1u;
        } else {
            scale_gf16_fast(*enc->kt, tmp, raw_slot(enc, phys), c16, enc->coded_bytes);
            add_scaled_delta_to_folded_bank(
                enc, enc->cur_bank, enc->cur_gen, static_cast<uint32_t>(s % enc->r4.L), tmp);
        }
        ++enc->last_emit_scans;
    }
    start_next_bank(enc, enc->cur_q + 1u);
}

void shift_moment_origin(R4Encoder* enc, uint16_t new_origin) noexcept {
    const uint16_t delta = static_cast<uint16_t>(enc->moment_origin ^ new_origin);
    if (delta == 0u) {
        return;
    }
    const size_t S = enc->coded_bytes;
    if (enc->m_mom == 4u) {
        uint8_t* m0 = moment_slot(enc, 0u);
        uint8_t* m1 = moment_slot(enc, 1u);
        uint8_t* m2 = moment_slot(enc, 2u);
        uint8_t* m3 = moment_slot(enc, 3u);
        uint8_t* tmp = scratch_slot(enc, 1u);
        const uint16_t d2 = serval::gf16_mul_log(delta, delta);

        packet_mul_add_gf16(*enc->kt, m1, m0, delta, S);
        std::memcpy(tmp, m2, S);
        packet_mul_add_gf16(*enc->kt, tmp, m1, delta, S);
        packet_mul_add_gf16(*enc->kt, m3, tmp, delta, S);
        packet_mul_add_gf16(*enc->kt, m2, m0, d2, S);
    } else {
        uint16_t dpows[6]{};
        dpows[0] = 1u;
        for (uint32_t k = 1u; k < enc->m_mom && k < 6u; ++k) {
            dpows[k] = serval::gf16_mul_log(dpows[k - 1u], delta);
        }
        for (int j = static_cast<int>(enc->m_mom) - 1; j >= 1; --j) {
            uint8_t* mj = moment_slot(enc, static_cast<uint32_t>(j));
            for (int i = 0; i < j; ++i) {
                if ((i & j) == i) {
                    packet_mul_add_gf16(*enc->kt, mj, moment_slot(enc, static_cast<uint32_t>(i)),
                                        dpows[static_cast<uint32_t>(j - i)], S);
                }
            }
        }
    }
    enc->moment_origin = new_origin;
}

void reset_r4_enc_state(R4Encoder* enc, uint64_t new_epoch) noexcept {
    enc->opts.session_epoch = new_epoch;
    std::memset(enc->raw_tags, 0, static_cast<size_t>(enc->r4.w) * sizeof(uint64_t));
    std::memset(enc->moments_data, 0, static_cast<size_t>(enc->m_mom) * enc->coded_bytes);
    if (!enc->lazy_mode) {
        std::memset(enc->btags, 0, static_cast<size_t>(2u * enc->r4.L) * sizeof(uint64_t));
        init_pool_indices(enc);
    }
    enc->base_seq = 0u;
    enc->t_count = 0u;
    enc->next_seq = 0u;
    enc->moment_origin = 0u;
    enc->cur_bank = 0u;
    enc->cur_q = 0u;
    enc->cur_gen = 1u;
    enc->nxt_q = 1u;
    enc->nxt_gen = 2u;
    enc->gen_counter = 2u;
    enc->has_emitted = false;
    enc->next_repair_ord = 0u;
    enc->bank_step_j = 0u;
    enc->scan_start = 0u;
    enc->next_cursor = 0u;
    enc->folded_a = 0u;
    enc->fifo_head = 0u;
    enc->fifo_count = 0u;
    enc->next_seq_mod_L = 0u;
    enc->cached_rep_ord = 0u;
    enc->cached_q_r = 0u;
    enc->cached_j_r = 0u;
    enc->cached_h_r = 0u;
    enc->last_emit_scans = 0u;
    enc->last_emit_folds = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        enc->delay_valid_slot[i] = 0u;
        enc->delay_seq[i] = 0u;
        enc->delay_res[i] = 0u;
    }
    if (!enc->lazy_mode) {
        start_next_bank(enc, 1u);
    }
}

}  // namespace

serval_status_t r4_encoder_workspace_bytes(const serval_v2_options_t* opts,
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
    R4EncLayout layout{};
    if (!compute_r4_enc_layout(*opts, layout)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = layout.total_bytes;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_create(const serval_v2_options_t* opts,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  R4Encoder** out_enc) noexcept {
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

    R4EncLayout layout{};
    if (!compute_r4_enc_layout(*opts, layout)) {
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
    auto* enc = new (base) R4Encoder{};
    enc->magic = kR4EncMagic;
    enc->opts = *opts;
    enc->r4 = layout.r4;
    enc->kt = kt;
    enc->workspace_base = workspace;
    enc->workspace_bytes = workspace_bytes;
    enc->coded_bytes = layout.coded_bytes;
    enc->m_mom = layout.m_mom;
    enc->r_delay = layout.r_delay;
    enc->fifo_cap = layout.fifo_cap;
    enc->lazy_mode = layout.lazy_mode;
    enc->ref_shake128 = (opts->flags & SERVAL_V2_FLAG_REF_SHAKE128) != 0u;

    // Pre-touch 1 byte per 4 KiB page of the caller workspace once at create() so emit_repair(0)
    // never suffers cold minor page faults on freshly mapped aligned_alloc/mmap workspaces!
    for (size_t pg = layout.raw_off; pg < layout.total_bytes; pg += 4096u) {
        base[pg] = 0u;
    }

    enc->raw_data = start_trivial_array<uint8_t>(
        base + layout.raw_off, static_cast<size_t>(layout.r4.w) * layout.coded_bytes);
    enc->raw_tags = start_trivial_array<uint64_t>(base + layout.raw_tags_off, layout.r4.w);
    enc->banks_data = start_trivial_array<uint8_t>(
        base + layout.banks_off,
        static_cast<size_t>(layout.lazy_mode ? 1u : 2u) * static_cast<size_t>(layout.r4.L) *
            layout.coded_bytes);
    enc->btags = layout.lazy_mode
                     ? nullptr
                     : start_trivial_array<uint64_t>(
                           base + layout.btags_off, static_cast<size_t>(2u) * layout.r4.L);
    enc->moments_data = start_trivial_array<uint8_t>(
        base + layout.moments_off, static_cast<size_t>(layout.m_mom) * layout.coded_bytes);
    enc->delay_fifo_data =
        layout.lazy_mode
            ? nullptr
            : start_trivial_array<uint8_t>(
                  base + layout.delay_fifo_off,
                  static_cast<size_t>(layout.r_delay + layout.fifo_cap) * layout.coded_bytes);
    enc->scratch_data = start_trivial_array<uint8_t>(
        base + layout.scratch_off,
        static_cast<size_t>(layout.lazy_mode ? 2u : 8u) * layout.coded_bytes);

    enc->rho_pows[0] = 1u;
    for (uint32_t k = 1u; k < enc->r4.d && k < 8u; ++k) {
        enc->rho_pows[k] = serval::gf8_mul(enc->rho_pows[k - 1u], enc->r4.rho);
    }
    enc->w_mod_L = static_cast<uint16_t>(enc->r4.w % enc->r4.L);
    enc->step_L = 65535u / enc->r4.L;
    for (uint32_t r = 0u; r < enc->r4.L; ++r) {
        enc->bin_to_a[r] = static_cast<uint8_t>(r % enc->r4.A);
        enc->bin_to_k[r] = static_cast<uint8_t>(r / enc->r4.A);
    }

    reset_r4_enc_state(enc, opts->session_epoch);
    *out_enc = enc;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_reset(R4Encoder* enc, uint64_t session_epoch) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    reset_r4_enc_state(enc, session_epoch);
    return SERVAL_STATUS_OK;
}

void r4_encoder_destroy(R4Encoder* enc) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return;
    }
    enc->magic = 0u;
    enc->workspace_base = nullptr;
    enc->workspace_bytes = 0u;
}

serval_status_t r4_encoder_add_source(R4Encoder* enc,
                                      uint64_t seq,
                                      const uint8_t* data,
                                      size_t data_bytes) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic ||
        data == nullptr || seq == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (data_bytes != static_cast<size_t>(enc->opts.packet_bytes)) {
        return SERVAL_STATUS_INVALID_SIZE;
    }
    ByteSpan sp_ws{}, sp_in{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(data, data_bytes, sp_in) ||
        spans_overlap(sp_ws, sp_in)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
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

    const uint32_t W = enc->r4.w;
    const uint32_t phys = static_cast<uint32_t>(seq & static_cast<uint64_t>(W - 1u));
    const size_t S = enc->coded_bytes;

    // Mode 2B: Pure copy-only ring insertion!
    if (enc->lazy_mode) {
        std::memcpy(raw_slot(enc, phys), data, S);
        enc->raw_tags[phys] = seq + 1u;
        ++enc->t_count;
        enc->next_seq = enc->base_seq + enc->t_count;
        return SERVAL_STATUS_OK;
    }

    // Mode 2A: Zero-Copy Delayed-Pair 2-Bank + Fused GF(2^8) Moving-Origin Moments!
    const bool has_eviction = (enc->t_count >= static_cast<uint64_t>(W));
    const uint64_t seq_ev = has_eviction ? (seq - W) : 0u;
    const uint16_t y_s = static_cast<uint16_t>(phys);

    const uint16_t target_origin = (W >= 256u) ? static_cast<uint16_t>(y_s & 0xFF00u) : 0u;
    if (target_origin != enc->moment_origin) {
        shift_moment_origin(enc, target_origin);
    }

    const uint8_t z_s = static_cast<uint8_t>((y_s ^ enc->moment_origin) & 0xFFu);
    uint8_t* raw_p = raw_slot(enc, phys);
    const serval::KernelTable& kt = *enc->kt;
    const uint32_t L = enc->r4.L;
    const uint32_t seq_mod_L = enc->next_seq_mod_L;
    enc->next_seq_mod_L = static_cast<uint16_t>((seq_mod_L + 1u == L) ? 0u : (seq_mod_L + 1u));

    // Steady-state 1-pass fused fastpath (r_delay == 4, m_mom == 4, has_eviction == true -> t_count >= W >= 64 >= 4):
    // Reads `data` and `raw_p` ONCE, updating raw_p, moments[0..3], old_delay (eviction), and new_delay (incoming)!
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS) || defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
    const bool use_fused_add =
        (enc->r_delay == 4u && has_eviction && enc->m_mom == 4u) &&
        (
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
            kt.isa == serval::IsaLevel::Avx512Gfni ||
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
            kt.isa == serval::IsaLevel::Avx2Gfni ||
#endif
            false);
    if (use_fused_add) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(raw_p, 0, 3);
        if (S >= 512u) {
            __builtin_prefetch(raw_p + (S >> 1u), 0, 3);
            __builtin_prefetch(raw_p + 256u, 0, 3);
            __builtin_prefetch(raw_p + (S >> 1u) + 256u, 0, 3);
        }
#endif
        const uint32_t dslot = static_cast<uint32_t>(seq & 3u);
        const uint32_t seq_ev_mod_L =
            (seq_mod_L >= enc->w_mod_L) ? (seq_mod_L - enc->w_mod_L) : (seq_mod_L + L - enc->w_mod_L);
        const uint64_t seq_d = seq - 4u;
        const uint32_t bin_r = (seq_mod_L >= 4u) ? (seq_mod_L - 4u) : (seq_mod_L + L - 4u);

        // Rule 5 BEFORE overwriting raw_p (old_raw)!
        if (is_phys_scanned(enc, phys)) {
            const uint16_t ev_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq_ev);
            add_raw_gf16_to_nxt_bank(enc, seq_ev_mod_L, raw_p, ev_nxt_c16);
        }

        // Prepare D-FIFO slot swap (disjoint pool slots: old_delay -> fifo tail, free_pool_slot -> new_delay!).
        if (enc->fifo_count == enc->fifo_cap) {
            drain_one_fifo(enc);
        }
        uint32_t tail = enc->fifo_head + enc->fifo_count;
        if (tail >= enc->fifo_cap) tail -= enc->fifo_cap;
        const uint8_t old_delay_idx = enc->delay_idx[dslot];
        const uint8_t new_delay_idx = enc->fifo_idx[tail];
        enc->fifo_idx[tail] = old_delay_idx;
        enc->delay_idx[dslot] = new_delay_idx;
        enc->fifo_res[tail] = static_cast<uint16_t>(bin_r);
        ++enc->fifo_count;

        const uint16_t ev_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq_ev);
        const uint16_t in_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq);

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
        if (kt.isa == serval::IsaLevel::Avx512Gfni) {
            stream_r4_add_src_fused_avx512_gfni(raw_p, enc->moments_data,
                                                pool_slot(enc, old_delay_idx),
                                                pool_slot(enc, new_delay_idx),
                                                data, z_s, ev_cur_c16, in_cur_c16, S);
        } else
#endif
        {
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
            stream_r4_add_src_fused_avx2_gfni(raw_p, enc->moments_data,
                                              pool_slot(enc, old_delay_idx),
                                              pool_slot(enc, new_delay_idx),
                                              data, z_s, ev_cur_c16, in_cur_c16, S);
#endif
        }

        enc->raw_tags[phys] = seq + 1u;

        // Rule 4: Fold seq_d directly from raw_data into nxt_bank ONLY when phys(seq_d) is already scanned!
        const uint32_t phys_d = static_cast<uint32_t>(seq_d & static_cast<uint64_t>(W - 1u));
        if (is_phys_scanned(enc, phys_d)) {
            const uint16_t d_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq_d);
            add_raw_gf16_to_nxt_bank(enc, bin_r, raw_slot(enc, phys_d), d_nxt_c16);
        }

        enc->delay_seq[dslot] = seq;
        enc->delay_res[dslot] = static_cast<uint16_t>(seq_mod_L);
        enc->delay_valid_slot[dslot] = 1u;
        ++enc->t_count;
        enc->next_seq = enc->base_seq + enc->t_count;
        return SERVAL_STATUS_OK;
    }
#endif

    // 1. Shifted moment update: xor into L1D scratch[0] then xor_buf(m0) + hoisted-bcast mul_add_gf8(m1..)!
    {
        if (z_s == 0u) {
            kt.xor_buf(moment_slot(enc, 0u), data, S);
            if (has_eviction) {
                kt.xor_buf(moment_slot(enc, 0u), raw_p, S);
            }
        } else {
            const uint8_t* mom_src = data;
            if (has_eviction) {
                uint8_t* delta = scratch_slot(enc, 0u);
                std::memcpy(delta, data, S);
                kt.xor_buf(delta, raw_p, S);
                mom_src = delta;
            }
            kt.xor_buf(moment_slot(enc, 0u), mom_src, S);
            uint8_t zp = z_s;
            for (uint32_t i = 1u; i < enc->m_mom; ++i) {
                if (zp == 1u) {
                    kt.xor_buf(moment_slot(enc, i), mom_src, S);
                } else {
                    kt.mul_add_gf8(moment_slot(enc, i), mom_src, zp, S);
                }
                zp = serval::gf8_mul(zp, z_s);
            }
        }
    }

    if (enc->r_delay == 4u) {
        const uint32_t dslot = static_cast<uint32_t>(seq & 3u);
        const uint32_t seq_ev_mod_L =
            (seq_mod_L >= enc->w_mod_L) ? (seq_mod_L - enc->w_mod_L) : (seq_mod_L + L - enc->w_mod_L);

        // Handle eviction BEFORE overwriting raw_p!
        if (has_eviction) {
            // Delayed-pair identity: fold B_cur-scaled eviction DIRECTLY into outgoing delay_slot(dslot)!
            const uint16_t ev_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq_ev);
            mul_add_gf16_fast(kt, delay_slot(enc, dslot), raw_p, ev_cur_c16, S);

            // Rule 5: Scanned-only eviction subtraction directly into nxt_bank!
            if (is_phys_scanned(enc, phys)) {
                const uint16_t ev_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq_ev);
                add_raw_gf16_to_nxt_bank(enc, seq_ev_mod_L, raw_p, ev_nxt_c16);
            }
        }

        // Store incoming source into raw ring!
        std::memcpy(raw_p, data, S);
        enc->raw_tags[phys] = seq + 1u;

        // Rule 2 & Rule 4: Zero-copy retire outgoing delayed entry seq_d = seq - 4 into D-FIFO!
        if (enc->t_count >= 4u) {
            const uint64_t seq_d = seq - 4u;
            const uint32_t bin_r = (seq_mod_L >= 4u) ? (seq_mod_L - 4u) : (seq_mod_L + L - 4u);
            if (enc->fifo_count == enc->fifo_cap) {
                drain_one_fifo(enc);
            }
            uint32_t tail = enc->fifo_head + enc->fifo_count;
            if (tail >= enc->fifo_cap) tail -= enc->fifo_cap;
            const uint8_t free_pool_slot = enc->fifo_idx[tail];
            enc->fifo_idx[tail] = enc->delay_idx[dslot];
            enc->delay_idx[dslot] = free_pool_slot;
            enc->fifo_res[tail] = static_cast<uint16_t>(bin_r);
            ++enc->fifo_count;

            // Rule 4: Fold seq_d directly from raw_data into nxt_bank ONLY when phys(seq_d) is already scanned!
            const uint32_t phys_d = static_cast<uint32_t>(seq_d & static_cast<uint64_t>(W - 1u));
            if (is_phys_scanned(enc, phys_d)) {
                const uint16_t d_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq_d);
                add_raw_gf16_to_nxt_bank(enc, bin_r, raw_slot(enc, phys_d), d_nxt_c16);
            }
        }

        // Rule 1: SINGLE GF(2^16) scale into delay_slot(dslot) (ZERO next_delay work!).
        const uint16_t in_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq);
        scale_gf16_fast(kt, delay_slot(enc, dslot), data, in_cur_c16, S);
        enc->delay_seq[dslot] = seq;
        enc->delay_res[dslot] = static_cast<uint16_t>(seq_mod_L);
        enc->delay_valid_slot[dslot] = 1u;
    } else {
        // General r_delay == 0 path (W in {128, 4096, 16384}).
        const uint32_t seq_ev_mod_L =
            (seq_mod_L >= enc->w_mod_L) ? (seq_mod_L - enc->w_mod_L) : (seq_mod_L + L - enc->w_mod_L);
        if (has_eviction) {
            const uint16_t ev_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq_ev);
            scale_gf16_fast(kt, scratch_slot(enc, 2u), raw_p, ev_cur_c16, S);
            if (is_phys_scanned(enc, phys)) {
                const uint16_t ev_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq_ev);
                add_raw_gf16_to_nxt_bank(enc, seq_ev_mod_L, raw_p, ev_nxt_c16);
            }
        }
        std::memcpy(raw_p, data, S);
        enc->raw_tags[phys] = seq + 1u;

        if (has_eviction) {
            enqueue_cur_fifo(enc, seq_ev_mod_L, scratch_slot(enc, 2u));
        }
        const uint16_t in_cur_c16 = bank_gf16_coeff(enc, enc->cur_q, seq);
        scale_gf16_fast(kt, scratch_slot(enc, 0u), data, in_cur_c16, S);
        enqueue_cur_fifo(enc, seq_mod_L, scratch_slot(enc, 0u));

        if (is_phys_scanned(enc, phys)) {
            const uint16_t in_nxt_c16 = bank_gf16_coeff(enc, enc->nxt_q, seq);
            add_raw_gf16_to_nxt_bank(enc, seq_mod_L, data, in_nxt_c16);
        }
    }

    ++enc->t_count;
    enc->next_seq = enc->base_seq + enc->t_count;
    return SERVAL_STATUS_OK;
}

serval_status_t r4_encoder_emit_repair(R4Encoder* enc,
                                       uint64_t repair_ord,
                                       uint8_t* out_wire,
                                       size_t out_cap,
                                       size_t* out_written) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic ||
        out_wire == nullptr || out_written == nullptr ||
        repair_ord == std::numeric_limits<uint64_t>::max()) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    ByteSpan sp_ws{}, sp_out{}, sp_wr{};
    if (!make_span(enc->workspace_base, enc->workspace_bytes, sp_ws) ||
        !make_span(out_wire, out_cap, sp_out) ||
        !make_span(out_written, sizeof(*out_written), sp_wr)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (spans_overlap(sp_out, sp_wr) || spans_overlap(sp_out, sp_ws) ||
        spans_overlap(sp_wr, sp_ws)) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    if (out_cap < static_cast<size_t>(enc->opts.packet_bytes)) {
        *out_written = static_cast<size_t>(enc->opts.packet_bytes);
        return SERVAL_STATUS_INVALID_SIZE;
    }
    if (enc->t_count == 0u) {
        if (enc->has_emitted && repair_ord < enc->next_repair_ord) {
            return SERVAL_STATUS_INVALID_ARGUMENT;
        }
        enc->last_emit_scans = 0u;
        enc->last_emit_folds = 0u;
        if (!enc->lazy_mode) {
            const uint32_t L = enc->r4.L;
            const uint32_t W = enc->r4.w;
            const uint32_t A = enc->r4.A;
            const uint32_t n = enc->r4.scan_steps;
            const uint64_t q_r = repair_ord / static_cast<uint64_t>(L);
            const uint32_t j_r = static_cast<uint32_t>(repair_ord % static_cast<uint64_t>(L));
            if (q_r != enc->cur_q) {
                enc->cur_q = q_r;
                enc->cur_gen = ++enc->gen_counter;
                enc->nxt_q = q_r + 1u;
                enc->nxt_gen = ++enc->gen_counter;
                enc->fifo_head = 0u;
                enc->fifo_count = 0u;
                enc->scan_start = static_cast<uint32_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(n) * enc->c_hat, W) &
                    static_cast<uint64_t>(W - 1u));
                enc->bank_step_j = 0u;
                enc->next_cursor = 0u;
                enc->folded_a = 0u;
            }
            const uint32_t next_step = j_r + 1u;
            if (next_step > enc->bank_step_j) {
                enc->bank_step_j = next_step;
            }
            if (enc->bank_step_j <= n) {
                enc->next_cursor = static_cast<uint32_t>(
                    (static_cast<uint64_t>(enc->bank_step_j) * W) / static_cast<uint64_t>(n));
                enc->folded_a = 0u;
            } else {
                enc->next_cursor = W;
                const uint32_t fold_steps = enc->bank_step_j - n;
                const uint32_t f_cnt = fold_steps * 2u;
                enc->folded_a = (f_cnt < A) ? f_cnt : A;
            }
        }
        enc->has_emitted = true;
        enc->next_repair_ord = repair_ord + 1u;
        std::memset(out_wire, 0, enc->coded_bytes);
        *out_written = enc->coded_bytes;
        return SERVAL_STATUS_OK;
    }

    if (enc->has_emitted && repair_ord < enc->next_repair_ord) {
        return SERVAL_STATUS_INVALID_ARGUMENT;
    }
    enc->last_emit_scans = 0u;
    enc->last_emit_folds = 0u;

    const size_t S = enc->coded_bytes;
    const uint32_t L = enc->r4.L;
    const uint32_t A = enc->r4.A;
    const uint32_t d = enc->r4.d;
    uint64_t q_r = 0u;
    uint32_t j_r = 0u;
    uint32_t h_r = 0u;
    if (repair_ord == enc->cached_rep_ord) {
        q_r = enc->cached_q_r;
        j_r = enc->cached_j_r;
        h_r = enc->cached_h_r;
    } else {
        q_r = repair_ord / static_cast<uint64_t>(L);
        j_r = static_cast<uint32_t>(repair_ord % static_cast<uint64_t>(L));
        h_r = j_r % d;
    }
    {
        uint64_t nq = q_r;
        uint32_t nj = j_r + 1u;
        uint32_t nh = h_r + 1u;
        if (nj == L) {
            nj = 0u;
            ++nq;
            nh = 0u;
        } else if (nh == d) {
            nh = 0u;
        }
        enc->cached_rep_ord = repair_ord + 1u;
        enc->cached_q_r = nq;
        enc->cached_j_r = nj;
        enc->cached_h_r = nh;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    const uint32_t step_L = enc->step_L;

    uint32_t a_coef[6];
    r4_row_moments(enc->ref_shake128, enc->m_mom, enc->opts.code_seed,
                   enc->opts.session_epoch, repair_ord, a_coef);

    // Mode 2B: Direct folded full-window scan over live ring [win_lo, next_seq)
    // using division-free incremental bin/exp + moving-origin GF(2^8) moments (2.5x faster on Scalar & SIMD!).
    if (enc->lazy_mode) {
        const uint32_t W = enc->r4.w;
        const uint32_t w_mask = W - 1u;
        const uint64_t win_lo = (enc->t_count > W) ? (enc->next_seq - W) : enc->base_seq;
        const uint32_t b_q = r4_bank_base_freq(enc->r4, q_r);
        std::memset(enc->banks_data, 0, static_cast<size_t>(L) * S);
        std::memset(enc->moments_data, 0, static_cast<size_t>(enc->m_mom) * S);
        enc->moment_origin = 0u;

        uint32_t exp_idx = mod65535_u32(b_q * mod65535_u64(win_lo));
        uint32_t bin_r = static_cast<uint32_t>(win_lo % static_cast<uint64_t>(L));
        const serval::KernelTable& kt = *enc->kt;

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS) || defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
        const bool lazy_avx512 =
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
            (kt.isa == serval::IsaLevel::Avx512Gfni);
#else
            false;
#endif
        const bool lazy_avx2 =
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
            (kt.isa == serval::IsaLevel::Avx2Gfni);
#else
            false;
#endif
        if (lazy_avx512 || lazy_avx2) {
            const uint8_t* r_ptrs[64];
            uint8_t r_bins[64];
            uint16_t r_c16[64];
            uint8_t r_z8[64];
            uint32_t r_cnt = 0u;
            uint16_t cur_stripe = 0u;
            bool have_stripe = false;
            auto flush_lazy = [&]() noexcept {
                if (r_cnt == 0u) return;
                if (cur_stripe != enc->moment_origin) {
                    shift_moment_origin(enc, cur_stripe);
                }
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
                if (lazy_avx512) {
                    stream_m2_rebuild_chunk_avx512_gfni(enc->banks_data, enc->moments_data, enc->m_mom,
                                                        r_ptrs, r_bins, r_c16, r_z8, r_cnt, S);
                } else
#endif
                {
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
                    stream_m2_rebuild_chunk_avx2_gfni(enc->banks_data, enc->moments_data, enc->m_mom,
                                                      r_ptrs, r_bins, r_c16, r_z8, r_cnt, S);
#endif
                }
                r_cnt = 0u;
            };

            for (uint64_t s = win_lo; s < enc->next_seq; ++s) {
                const uint32_t phys = static_cast<uint32_t>(s & static_cast<uint64_t>(w_mask));
                const uint16_t y_s = static_cast<uint16_t>(phys);
                const uint16_t st = (W >= 256u) ? static_cast<uint16_t>(y_s & 0xFF00u) : 0u;
                if (have_stripe && st != cur_stripe) {
                    flush_lazy();
                }
                cur_stripe = st;
                have_stripe = true;
                r_ptrs[r_cnt] = raw_slot(enc, phys);
                r_bins[r_cnt] = static_cast<uint8_t>(bin_r);
                r_c16[r_cnt] = tbl.exp_table[exp_idx];
                r_z8[r_cnt] = static_cast<uint8_t>(y_s & 0xFFu);
                ++r_cnt;
                if (r_cnt == 64u) flush_lazy();

                exp_idx += b_q;
                if (exp_idx >= 65535u) exp_idx -= 65535u;
                if (++bin_r == L) bin_r = 0u;
            }
            flush_lazy();

            uint8_t c8_vec[8];
            for (uint32_t k = 0u; k < d; ++k) {
                c8_vec[k] = enc->rho_pows[(h_r * k) % d];
            }
            uint16_t w16_all[256];
            const uint32_t j_step = mod65535_u32(j_r * step_L);
            uint32_t exp_ja = 0u;
            for (uint32_t a_i = 0u; a_i < A; ++a_i) {
                w16_all[a_i] = tbl.exp_table[exp_ja];
                exp_ja += j_step;
                if (exp_ja >= 65535u) exp_ja -= 65535u;
            }
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
            if (lazy_avx512) {
                stream_m2_eval_cache_avx512_gfni(out_wire, enc->banks_data, A, d, c8_vec, w16_all, S);
            } else
#endif
            {
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
                stream_m2_eval_cache_avx2_gfni(out_wire, enc->banks_data, A, d, c8_vec, w16_all, S);
#endif
            }
        } else
#endif
        {
            for (uint64_t s = win_lo; s < enc->next_seq; ++s) {
                const uint32_t phys = static_cast<uint32_t>(s & static_cast<uint64_t>(w_mask));
                const uint8_t* src = raw_slot(enc, phys);
                const uint16_t c16 = tbl.exp_table[exp_idx];
                mul_add_gf16_fast(kt, enc->banks_data + static_cast<size_t>(bin_r) * S, src, c16, S);

                const uint16_t y_s = static_cast<uint16_t>(phys);
                const uint16_t target_origin = (W >= 256u) ? static_cast<uint16_t>(y_s & 0xFF00u) : 0u;
                if (target_origin != enc->moment_origin) {
                    shift_moment_origin(enc, target_origin);
                }
                const uint8_t z_s = static_cast<uint8_t>((y_s ^ enc->moment_origin) & 0xFFu);
                kt.xor_buf(moment_slot(enc, 0u), src, S);
                if (z_s != 0u) {
                    uint8_t zp = z_s;
                    for (uint32_t i = 1u; i < enc->m_mom; ++i) {
                        if (zp == 1u) {
                            kt.xor_buf(moment_slot(enc, i), src, S);
                        } else {
                            kt.mul_add_gf8(moment_slot(enc, i), src, zp, S);
                        }
                        zp = serval::gf8_mul(zp, z_s);
                    }
                }

                exp_idx += b_q;
                if (exp_idx >= 65535u) exp_idx -= 65535u;
                if (++bin_r == L) bin_r = 0u;
            }

            std::memset(out_wire, 0, S);
            uint8_t* fold_tmp = scratch_slot(enc, 0u);
            const uint32_t j_step = mod65535_u32(j_r * step_L);
            uint32_t exp_ja = 0u;
            for (uint32_t a_i = 0u; a_i < A; ++a_i) {
                std::memcpy(fold_tmp, enc->banks_data + static_cast<size_t>(a_i) * S, S);
                for (uint32_t k = 1u; k < d; ++k) {
                    const uint8_t c8 = enc->rho_pows[(h_r * k) % d];
                    kt.mul_add_gf8(fold_tmp, enc->banks_data + static_cast<size_t>(a_i + k * A) * S, c8, S);
                }
                mul_add_gf16_fast(kt, out_wire, fold_tmp, tbl.exp_table[exp_ja], S);
                exp_ja += j_step;
                if (exp_ja >= 65535u) exp_ja -= 65535u;
            }
        }

        uint32_t a_prime[6]{};
        const uint16_t h_cur = enc->moment_origin;
        if (h_cur == 0u) {
            for (uint32_t i = 0u; i < enc->m_mom; ++i) {
                a_prime[i] = a_coef[i];
            }
        } else {
            uint16_t hpows[6]{};
            hpows[0] = 1u;
            for (uint32_t k = 1u; k < enc->m_mom && k < 6u; ++k) {
                hpows[k] = serval::gf16_mul_log(hpows[k - 1u], h_cur);
            }
            for (uint32_t i = 0u; i < enc->m_mom; ++i) {
                uint32_t acc = 0u;
                for (uint32_t j = i; j < enc->m_mom; ++j) {
                    if ((i & j) == i) {
                        acc ^= gf32_mul_gf16(a_coef[j], hpows[j - i]);
                    }
                }
                a_prime[i] = acc;
            }
        }
        const uint8_t* mom_ptrs[6];
        for (uint32_t i = 0u; i < enc->m_mom; ++i) {
            mom_ptrs[i] = moment_slot(enc, i);
        }
        batch_matmul_gf32_1dst(kt, out_wire, mom_ptrs, enc->m_mom, a_prime, S, /*accumulate=*/true);
        enc->has_emitted = true;
        enc->next_repair_ord = repair_ord + 1u;
        *out_written = S;
        return SERVAL_STATUS_OK;
    }

    // Mode 2A: O(1) Delayed-Pair 2-Bank Rollover + Batched Query!
    if (!enc->has_emitted) {
        if (q_r != enc->cur_q) {
            rebuild_cur_bank_direct(enc, q_r);
        }
        enc->has_emitted = true;
        enc->next_repair_ord = repair_ord;
    }

    if (q_r == enc->nxt_q) {
        finish_and_swap_banks(enc);
    } else if (q_r != enc->cur_q) {
        rebuild_cur_bank_direct(enc, q_r);
    }

    // Consume L1D-hot moments + delay_slot + D-FIFO BEFORE streaming nxt_bank scan/fold through L1D!
    // 1. Apply transposed scalar map + ONE batched matmul_gf32 for all m_mom shifted moments (accum=false).
    uint32_t a_prime[6]{};
    const uint16_t h_cur = enc->moment_origin;
    if (h_cur == 0u) {
        for (uint32_t i = 0u; i < enc->m_mom; ++i) {
            a_prime[i] = a_coef[i];
        }
    } else {
        uint16_t hpows[6]{};
        hpows[0] = 1u;
        for (uint32_t k = 1u; k < enc->m_mom && k < 6u; ++k) {
            hpows[k] = serval::gf16_mul_log(hpows[k - 1u], h_cur);
        }
        for (uint32_t i = 0u; i < enc->m_mom; ++i) {
            uint32_t acc = 0u;
            for (uint32_t j = i; j < enc->m_mom; ++j) {
                if ((i & j) == i) {
                    acc ^= gf32_mul_gf16(a_coef[j], hpows[j - i]);
                }
            }
            a_prime[i] = acc;
        }
    }
    const uint8_t* mom_ptrs[6];
    for (uint32_t i = 0u; i < enc->m_mom; ++i) {
        mom_ptrs[i] = moment_slot(enc, i);
    }
    batch_matmul_gf32_1dst(*enc->kt, out_wire, mom_ptrs, enc->m_mom, a_prime, S, /*accumulate=*/false);

    // 2. Gather live A folded cur_bank bins + live L1D-hot D-FIFO slots + valid delay_ring[0..3]
    //    directly into ONE GF16 dot-product (ZERO D-FIFO bank drains on emit_repair!).
    const uint8_t* gf16_srcs[64];
    uint16_t gf16_w[64];
    uint32_t cnt16 = 0u;
    const uint32_t j_step_L = mod65535_u32(j_r * step_L);
    const bool fuse_ones =
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
        (enc->kt->isa == serval::IsaLevel::Avx512Gfni) ||
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
        (enc->kt->isa == serval::IsaLevel::Avx2Gfni) ||
#endif
        false;

    uint32_t exp_ja = 0u;
    for (uint32_t a_i = 0u; a_i < A; ++a_i) {
        const uint32_t slot = a_i * d + h_r;
        if (bank_tag(enc, enc->cur_bank, slot) == enc->cur_gen) {
            if (exp_ja == 0u && !fuse_ones) {
                enc->kt->xor_buf(out_wire, bank_slot(enc, enc->cur_bank, slot), S);
            } else {
                gf16_srcs[cnt16] = bank_slot(enc, enc->cur_bank, slot);
                gf16_w[cnt16] = tbl.exp_table[exp_ja];
                ++cnt16;
            }
        }
        exp_ja += j_step_L;
        if (exp_ja >= 65535u) exp_ja -= 65535u;
    }
    if (enc->fifo_count > 0u) {
        uint32_t fslot = enc->fifo_head;
        for (uint32_t f = 0u; f < enc->fifo_count; ++f) {
            const uint32_t bin_r = enc->fifo_res[fslot];
            const uint32_t exp_jf = mod65535_u32(bin_r * j_step_L);
            if (exp_jf == 0u && !fuse_ones) {
                enc->kt->xor_buf(out_wire, fifo_slot(enc, fslot), S);
            } else {
                gf16_srcs[cnt16] = fifo_slot(enc, fslot);
                gf16_w[cnt16] = tbl.exp_table[exp_jf];
                ++cnt16;
            }
            if (++fslot == enc->fifo_cap) fslot = 0u;
        }
    }
    if (enc->r_delay > 0u) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (enc->delay_valid_slot[i] == 0u) {
                continue;
            }
            const uint32_t bin_r = enc->delay_res[i];
            const uint32_t exp_jb = mod65535_u32(bin_r * j_step_L);
            if (exp_jb == 0u && !fuse_ones) {
                enc->kt->xor_buf(out_wire, delay_slot(enc, i), S);
            } else {
                gf16_srcs[cnt16] = delay_slot(enc, i);
                gf16_w[cnt16] = tbl.exp_table[exp_jb];
                ++cnt16;
            }
        }
    }

    uint8_t* out_dst[1] = {out_wire};
    if (cnt16 > 0u) {
        batch_matmul_gf16(*enc->kt, out_dst, 1u, gf16_srcs, cnt16, gf16_w, S, /*accumulate=*/true);
    }

    // 3. Advance nxt_bank background scan/fold step(s) strictly after consuming L1D-hot query state!
    while (enc->bank_step_j <= j_r && enc->bank_step_j < L) {
        advance_next_bank_step(enc, enc->bank_step_j);
        ++enc->bank_step_j;
    }

    enc->next_repair_ord = repair_ord + 1u;
    *out_written = S;
    return SERVAL_STATUS_OK;
}

R4EncStats r4_encoder_stats(const R4Encoder* enc) noexcept {
    if (enc == nullptr || enc->magic != kR4EncMagic) {
        return R4EncStats{};
    }
    R4EncStats s{};
    s.last_emit_scans = enc->last_emit_scans;
    s.last_emit_folds = enc->last_emit_folds;
    s.bank_step_j = enc->bank_step_j;
    s.next_cursor = enc->next_cursor;
    s.folded_a = enc->folded_a;
    return s;
}

}  // namespace serval::v2::stream
