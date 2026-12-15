// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure-baseline scalar compute kernels & cross-ISA dispatcher for Serval v2
// Mode-1 Fountain (PC6/PC5, P32). ZERO SIMD, ZERO tzcnt/lzcnt/popcnt, ZERO .init_array.

#include "internal/v2_fountain/v2_fountain_kernels.hpp"

#include <cstring>

#include "cheetah_rateless/dispatch.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define V2_FOUNTAIN_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define V2_FOUNTAIN_NOINLINE __declspec(noinline)
#else
#define V2_FOUNTAIN_NOINLINE
#endif

namespace serval {
namespace v2 {
namespace fountain {

namespace {

inline constexpr uint64_t kMask55 = 0x5555555555555555ULL;
inline constexpr uint64_t kMask33 = 0x3333333333333333ULL;
inline constexpr uint64_t kMask0F = 0x0F0F0F0F0F0F0F0FULL;
inline constexpr uint64_t kMask48 = (uint64_t{1u} << 48u) - 1u;
inline constexpr uint64_t kGf64PolyLocal = 0x1Bu;

inline uint32_t scalar_ctz64(uint64_t x) noexcept {
    if (x == 0u) return 64u;
#if !defined(_M_ARM64EC) && !defined(__arm64ec__) && \
    (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    uint64_t r = 0u;
    __asm__("{bsfq %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x));
    return static_cast<uint32_t>(r);
#else
    static constexpr uint8_t kDeBruijn64[64] = {
         0u,  1u, 48u,  2u, 57u, 49u, 28u,  3u,
        61u, 58u, 50u, 42u, 38u, 29u, 17u,  4u,
        62u, 55u, 59u, 36u, 53u, 51u, 43u, 22u,
        45u, 39u, 33u, 30u, 24u, 18u, 12u,  5u,
        63u, 47u, 56u, 27u, 60u, 41u, 37u, 16u,
        54u, 35u, 52u, 21u, 44u, 32u, 23u, 11u,
        46u, 26u, 40u, 15u, 34u, 20u, 31u, 10u,
        25u, 14u, 19u,  9u, 13u,  8u,  7u,  6u
    };
    const uint64_t lsb = x & (0u - x);
    return static_cast<uint32_t>(kDeBruijn64[(lsb * 0x03F79D71B4CB0A89ULL) >> 58u]);
#endif
}

inline uint64_t rotl64_local(uint64_t x, uint32_t b) noexcept {
    return (x << b) | (x >> (64u - b));
}

inline void sipround_local(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) noexcept {
    v0 += v1;
    v1 = rotl64_local(v1, 13u) ^ v0;
    v0 = rotl64_local(v0, 32u);
    v2 += v3;
    v3 = rotl64_local(v3, 16u) ^ v2;
    v0 += v3;
    v3 = rotl64_local(v3, 21u) ^ v0;
    v2 += v1;
    v1 = rotl64_local(v1, 17u) ^ v2;
    v2 = rotl64_local(v2, 32u);
}

// Explicit little-endian 64-bit load/store (host-endian independent, compiles to 1 mov on LE).
inline uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8u) |
           (static_cast<uint64_t>(p[2]) << 16u) |
           (static_cast<uint64_t>(p[3]) << 24u) |
           (static_cast<uint64_t>(p[4]) << 32u) |
           (static_cast<uint64_t>(p[5]) << 40u) |
           (static_cast<uint64_t>(p[6]) << 48u) |
           (static_cast<uint64_t>(p[7]) << 56u);
}

inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    }
}

void scalar_xor_row(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 8u <= bytes; i += 8u) {
        store_le64(dst + i, load_le64(dst + i) ^ load_le64(src + i));
    }
    for (; i < bytes; ++i) {
        dst[i] ^= src[i];
    }
}

void scalar_xor_row_copy(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 8u <= bytes; i += 8u) {
        store_le64(dst + i, load_le64(a + i) ^ load_le64(b + i));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

void scalar_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        store_le64(dst64 + i, load_le64(dst64 + i) ^ load_le64(src64 + i));
    }
}

uint64_t scalar_or_reduce_64(const uint8_t* src64) noexcept {
    uint64_t acc = 0u;
    for (size_t i = 0u; i < 64u; i += 8u) {
        acc |= load_le64(src64 + i);
    }
    return (acc != 0u) ? 1u : 0u;
}

void scalar_transpose_8x64(uint8_t* rows_8x64) noexcept {
    for (size_t w = 0u; w < 8u; ++w) {
        uint64_t r[8];
        for (size_t j = 0u; j < 8u; ++j) {
            r[j] = load_le64(rows_8x64 + j * 64u + w * 8u);
        }
        // Stage 1: stride 1
        for (size_t p = 0u; p < 8u; p += 2u) {
            const uint64_t t = ((r[p] >> 1u) ^ r[p + 1u]) & kMask55;
            r[p + 1u] ^= t;
            r[p] ^= (t << 1u);
        }
        // Stage 2: stride 2
        for (size_t base = 0u; base < 8u; base += 4u) {
            for (size_t k = 0u; k < 2u; ++k) {
                const uint64_t t = ((r[base + k] >> 2u) ^ r[base + k + 2u]) & kMask33;
                r[base + k + 2u] ^= t;
                r[base + k] ^= (t << 2u);
            }
        }
        // Stage 3: stride 4
        for (size_t k = 0u; k < 4u; ++k) {
            const uint64_t t = ((r[k] >> 4u) ^ r[k + 4u]) & kMask0F;
            r[k + 4u] ^= t;
            r[k] ^= (t << 4u);
        }
        for (size_t j = 0u; j < 8u; ++j) {
            store_le64(rows_8x64 + j * 64u + w * 8u, r[j]);
        }
    }
}

inline uint8_t scalar_gf2p8_affine_byte(uint8_t b, uint64_t gfni_mat) noexcept {
    uint8_t out = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint8_t row_mask = static_cast<uint8_t>((gfni_mat >> ((7u - i) * 8u)) & 0xFFu);
        uint8_t p = static_cast<uint8_t>(b & row_mask);
        p ^= static_cast<uint8_t>(p >> 4u);
        p ^= static_cast<uint8_t>(p >> 2u);
        p ^= static_cast<uint8_t>(p >> 1u);
        out |= static_cast<uint8_t>((p & 1u) << i);
    }
    return out;
}

void scalar_panel_matvec_impl(uint8_t* dst_transposed,
                              const uint8_t* src_transposed,
                              const uint64_t* gfni_blocks,
                              uint32_t out_blocks,
                              uint32_t in_blocks,
                              bool accumulate_dst) noexcept {
    for (uint32_t bi = 0u; bi < out_blocks; ++bi) {
        uint8_t* dst_blk = dst_transposed + static_cast<size_t>(bi) * 512u;
        if (!accumulate_dst) {
            std::memset(dst_blk, 0, 512u);
        }
        const uint64_t* row_mats = gfni_blocks + static_cast<size_t>(bi) * in_blocks;
        for (uint32_t bj = 0u; bj < in_blocks; ++bj) {
            const uint64_t mat = row_mats[bj];
            if (mat == 0u) continue;
            const uint8_t* src_blk = src_transposed + static_cast<size_t>(bj) * 512u;
            uint8_t lo_lut[16];
            uint8_t hi_lut[16];
            for (uint32_t v = 0u; v < 16u; ++v) {
                lo_lut[v] = scalar_gf2p8_affine_byte(static_cast<uint8_t>(v), mat);
                hi_lut[v] = scalar_gf2p8_affine_byte(static_cast<uint8_t>(v << 4u), mat);
            }
            for (size_t i = 0u; i < 512u; ++i) {
                const uint8_t b = src_blk[i];
                dst_blk[i] ^= static_cast<uint8_t>(lo_lut[b & 0x0Fu] ^ hi_lut[b >> 4u]);
            }
        }
    }
}

void scalar_panel_matvec_64(uint8_t* dst_transposed,
                            const uint8_t* src_transposed,
                            const uint64_t* gfni_blocks,
                            uint32_t out_blocks,
                            uint32_t in_blocks) noexcept {
    scalar_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, false);
}

void scalar_panel_matvec_xor_64(uint8_t* dst_transposed,
                                const uint8_t* src_transposed,
                                const uint64_t* gfni_blocks,
                                uint32_t out_blocks,
                                uint32_t in_blocks) noexcept {
    scalar_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, true);
}

inline uint64_t gf64_xt_u64(uint64_t a) noexcept {
    const uint64_t hi_mask = 0u - (a >> 63u);
    return (a << 1u) ^ (hi_mask & kGf64PolyLocal);
}

inline uint64_t gf64_mul_u64(uint64_t a, uint64_t b) noexcept {
    uint64_t acc = 0u;
    for (uint32_t bit = 0u; bit < 64u; ++bit) {
        const uint64_t m = 0u - (b & 1u);
        acc ^= (a & m);
        a = gf64_xt_u64(a);
        b >>= 1u;
    }
    return acc;
}

void scalar_gf64_mul_64(uint8_t* dst64, const uint8_t* src64, uint64_t scalar) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        store_le64(dst64 + i, gf64_mul_u64(load_le64(src64 + i), scalar));
    }
}

void scalar_gf64_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        store_le64(dst64 + i, gf64_xt_u64(load_le64(src64 + i)));
    }
}

void scalar_gf64_xt_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        const uint64_t d = load_le64(dst64 + i);
        const uint64_t s = load_le64(src64 + i);
        store_le64(dst64 + i, gf64_xt_u64(d) ^ s);
    }
}

void scalar_gf64_xor_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    for (size_t i = 0u; i < 64u; i += 8u) {
        const uint64_t d = load_le64(dst64 + i);
        const uint64_t s = load_le64(src64 + i);
        store_le64(dst64 + i, d ^ gf64_xt_u64(s));
    }
}

void scalar_siphash24_batch(uint64_t k0,
                            uint64_t k1,
                            const uint64_t* msgs,
                            uint64_t* outs,
                            size_t count) noexcept {
    const uint64_t iv0 = 0x736f6d6570736575ULL ^ k0;
    const uint64_t iv1 = 0x646f72616e646f6dULL ^ k1;
    const uint64_t iv2 = 0x6c7967656e657261ULL ^ k0;
    const uint64_t iv3 = 0x7465646279746573ULL ^ k1;
    const uint64_t b = uint64_t{8u} << 56u;

    for (size_t i = 0u; i < count; ++i) {
        const uint64_t m = msgs[i];
        uint64_t v0 = iv0, v1 = iv1, v2 = iv2, v3 = iv3 ^ m;
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        v0 ^= m;
        v3 ^= b;
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        v0 ^= b;
        v2 ^= 0xFFULL;
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        outs[i] = v0 ^ v1 ^ v2 ^ v3;
    }
}

void scalar_siphash24_counter_batch(uint64_t k0,
                                    uint64_t k1,
                                    uint64_t ctr_start,
                                    uint64_t* outs,
                                    size_t count) noexcept {
    const uint64_t iv0 = 0x736f6d6570736575ULL ^ k0;
    const uint64_t iv1 = 0x646f72616e646f6dULL ^ k1;
    const uint64_t iv2 = 0x6c7967656e657261ULL ^ k0;
    const uint64_t iv3 = 0x7465646279746573ULL ^ k1;
    const uint64_t b = uint64_t{8u} << 56u;

    for (size_t i = 0u; i < count; ++i) {
        const uint64_t m = ctr_start + i;
        uint64_t v0 = iv0, v1 = iv1, v2 = iv2, v3 = iv3 ^ m;
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        v0 ^= m;
        v3 ^= b;
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        v0 ^= b;
        v2 ^= 0xFFULL;
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3);
        outs[i] = v0 ^ v1 ^ v2 ^ v3;
    }
}

void scalar_sample_pc_support_retry0(uint64_t sup_k0,
                                     uint64_t sup_k1,
                                     uint32_t k,
                                     uint32_t a,
                                     uint32_t p,
                                     uint32_t draw_w,
                                     uint32_t max_supp_deg,
                                     const uint32_t* pkt_ids,
                                     uint32_t id_base,
                                     size_t count,
                                     uint16_t* out_supp,
                                     uint32_t* out_reject_indices,
                                     size_t* out_reject_count) noexcept {
    const uint64_t iv0 = 0x736f6d6570736575ULL ^ sup_k0;
    const uint64_t iv1 = 0x646f72616e646f6dULL ^ sup_k1;
    const uint64_t iv2 = 0x6c7967656e657261ULL ^ sup_k0;
    const uint64_t iv3 = 0x7465646279746573ULL ^ sup_k1;
    const uint64_t b = uint64_t{8u} << 56u;
    const uint64_t w_pow = uint64_t{1u} << draw_w;
    const uint64_t w_mask = w_pow - 1u;
    const uint32_t bases[2] = {0u, a};
    const uint32_t pops[2]  = {a, p};
    uint64_t th_a[6], th_p[5];
    for (uint32_t d = 0u; d < 6u; ++d) th_a[d] = w_pow % static_cast<uint64_t>(a - d);
    for (uint32_t d = 0u; d < 5u; ++d) th_p[d] = (p > d) ? (w_pow % static_cast<uint64_t>(p - d)) : 0u;

    auto sip1 = [&](uint64_t m) noexcept -> uint64_t {
        uint64_t v0 = iv0, v1 = iv1, v2 = iv2, v3 = iv3 ^ m;
        sipround_local(v0, v1, v2, v3); sipround_local(v0, v1, v2, v3); v0 ^= m;
        v3 ^= b; sipround_local(v0, v1, v2, v3); sipround_local(v0, v1, v2, v3); v0 ^= b;
        v2 ^= 0xFFULL;
        sipround_local(v0, v1, v2, v3); sipround_local(v0, v1, v2, v3);
        sipround_local(v0, v1, v2, v3); sipround_local(v0, v1, v2, v3);
        return v0 ^ v1 ^ v2 ^ v3;
    };

    size_t rej_cnt = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uint32_t id = (pkt_ids != nullptr) ? pkt_ids[i] : (id_base + static_cast<uint32_t>(i));
        const uint64_t lo = sip1(static_cast<uint64_t>(id));
        const uint64_t hi = sip1(static_cast<uint64_t>(id) | (uint64_t{1u} << 32u));
        const uint32_t sel = static_cast<uint32_t>(lo & 0x1Fu);
        uint32_t d = 0u, hp = 0u;
        if (k == 1024u) {
            if (sel < 17u)      { d = 2u; hp = 4u; }
            else if (sel < 20u) { d = 3u; hp = 2u; }
            else                { d = 6u; hp = 0u; }
        } else if (k == 4096u) {
            if (sel < 15u)      { d = 2u; hp = 3u; }
            else if (sel < 19u) { d = 3u; hp = 2u; }
            else                { d = 5u; hp = 0u; }
        } else {
            if (sel < 15u)      { d = 2u; hp = 3u; }
            else if (sel < 20u) { d = 3u; hp = 2u; }
            else                { d = 5u; hp = 0u; }
        }
        uint16_t* dst = out_supp + i * max_supp_deg;
        const uint32_t take[2] = {d, hp};
        uint32_t cnt = 0u;
        bool ok = true;
        for (uint32_t seg = 0u; seg < 2u; ++seg) {
            const uint32_t base = bases[seg];
            const uint32_t m_pop = pops[seg];
            const uint32_t t_cnt = take[seg];
            for (uint32_t j = m_pop - t_cnt; j < m_pop; ++j) {
                const uint32_t bit_off = 5u + cnt * draw_w;
                uint64_t x_t = (bit_off < 64u)
                    ? ((lo >> bit_off) | ((bit_off + draw_w > 64u) ? (hi << (64u - bit_off)) : 0u))
                    : (hi >> (bit_off - 64u));
                x_t &= w_mask;
                const uint64_t R_t = static_cast<uint64_t>(j + 1u);
                const uint64_t prod = x_t * R_t;
                const uint64_t r_mod = prod & w_mask;
                const uint64_t th = (seg == 0u) ? th_a[a - 1u - j] : th_p[p - 1u - j];
                if (r_mod < th) { ok = false; break; }
                const uint16_t pos = static_cast<uint16_t>(base + static_cast<uint32_t>(prod >> draw_w));
                bool exists = false;
                for (uint32_t prev = 0u; prev < cnt; ++prev) {
                    if (dst[prev] == pos) { exists = true; break; }
                }
                dst[cnt++] = exists ? static_cast<uint16_t>(base + j) : pos;
            }
            if (!ok) break;
        }
        if (ok) {
            if (max_supp_deg == 6u && cnt == 5u) dst[5] = 0xFFFFu;
        } else {
            out_reject_indices[rej_cnt++] = static_cast<uint32_t>(i);
        }
    }
    *out_reject_count = rej_cnt;
}

inline void get_plan_row(const SparseStripPlan& plan,
                         uint32_t row,
                         const uint16_t** out_ptr,
                         uint32_t* out_len) noexcept {
    if (row < plan.pkt_count) {
        if (plan.rx_offsets == nullptr) {
            const uint16_t* p = plan.rx_supp + static_cast<size_t>(row) * plan.max_supp_deg;
            *out_ptr = p;
            if (plan.max_supp_deg == 5u) {
                *out_len = 5u;
            } else {
                *out_len = (p[5] == 0xFFFFu) ? 5u : 6u;
            }
        } else {
            const uint32_t beg = plan.rx_offsets[row];
            const uint32_t end = plan.rx_offsets[row + 1u];
            *out_ptr = plan.rx_supp + beg;
            *out_len = end - beg;
        }
    } else {
        const uint32_t pr = row - plan.pkt_count;
        const uint32_t beg = plan.pre_offsets[pr];
        const uint32_t end = plan.pre_offsets[pr + 1u];
        *out_ptr = plan.pre_cols + beg;
        *out_len = end - beg;
    }
}

void scalar_symbolic_f_and_h(const SparseStripPlan* plan,
                             uint64_t* F,
                             uint64_t* H_aug,
                             uint32_t u_words,
                             uint32_t row_words) noexcept {
    const uint32_t p0 = plan->p0;
    const uint32_t q  = plan->q;
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = plan->C[step];
        const uint16_t row = plan->O[step];
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        get_plan_row(*plan, row, &rcols, &rlen);
        uint64_t* dst = F + static_cast<size_t>(piv_col) * u_words;
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
            for (uint32_t w = 0u; w < u_words; ++w) {
                dst[w] ^= src[w];
            }
        }
    }
    for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
        const uint16_t row = plan->O[p0 + m_idx];
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        get_plan_row(*plan, row, &rcols, &rlen);
        uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
        for (uint32_t t = 0u; t < rlen; ++t) {
            const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
            for (uint32_t w = 0u; w < u_words; ++w) {
                hrow[w] ^= src[w];
            }
        }
        hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
    }
}

void scalar_m4ri_nibble_sweep(uint64_t* H_aug,
                              const uint64_t* m4ri_tbl,
                              uint32_t q,
                              uint32_t row_words,
                              uint32_t blk_row_start,
                              uint32_t blk_cnt,
                              const uint32_t blk_cols[4]) noexcept {
    if (q == 0u || blk_cnt == 0u) return;
    const uint32_t cw0 = blk_cols[0] >> 6u;
    const uint64_t cb0 = uint64_t{1u} << (blk_cols[0] & 63u);
    const uint32_t cw1 = (blk_cnt > 1u) ? (blk_cols[1] >> 6u) : 0u;
    const uint64_t cb1 = (blk_cnt > 1u) ? (uint64_t{1u} << (blk_cols[1] & 63u)) : 0u;
    const uint32_t cw2 = (blk_cnt > 2u) ? (blk_cols[2] >> 6u) : 0u;
    const uint64_t cb2 = (blk_cnt > 2u) ? (uint64_t{1u} << (blk_cols[2] & 63u)) : 0u;
    const uint32_t cw3 = (blk_cnt > 3u) ? (blk_cols[3] >> 6u) : 0u;
    const uint64_t cb3 = (blk_cnt > 3u) ? (uint64_t{1u} << (blk_cols[3] & 63u)) : 0u;

    for (uint32_t r = 0u; r < q; ++r) {
        if (r >= blk_row_start && r < blk_row_start + blk_cnt) continue;
        uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
        uint32_t nib = ((rr[cw0] & cb0) != 0u) ? 1u : 0u;
        if (blk_cnt > 1u && (rr[cw1] & cb1) != 0u) nib |= 2u;
        if (blk_cnt > 2u && (rr[cw2] & cb2) != 0u) nib |= 4u;
        if (blk_cnt > 3u && (rr[cw3] & cb3) != 0u) nib |= 8u;
        if (nib != 0u) {
            const uint64_t* add_r = m4ri_tbl + static_cast<size_t>(nib) * row_words;
            for (uint32_t w = 0u; w < row_words; ++w) {
                rr[w] ^= add_r[w];
            }
        }
    }
}

uint32_t scalar_m4ri_rref(uint64_t* H_aug,
                          uint64_t* m4ri_tbl,
                          uint32_t tbl_max_entries,
                          uint8_t* is_piv,
                          uint16_t* piv_cols,
                          uint32_t q,
                          uint32_t u,
                          uint32_t row_words) noexcept {
    if (q == 0u || u == 0u || tbl_max_entries < 2u || m4ri_tbl == nullptr) return 0u;
    uint32_t max_k = 1u;
    if (tbl_max_entries >= 64u && q >= 48u) max_k = 6u;
    else if (tbl_max_entries >= 32u && q >= 32u) max_k = 5u;
    else if (tbl_max_entries >= 16u) max_k = 4u;
    else if (tbl_max_entries >= 8u)  max_k = 3u;
    else if (tbl_max_entries >= 4u)  max_k = 2u;
    uint32_t rank_r = 0u;
    uint32_t col = 0u;
    uint32_t first_free_word = (u + 63u) / 64u;

    while (col < u && rank_r < q) {
        uint32_t blk_cols[6] = {};
        uint32_t blk_cnt = 0u;
        const uint32_t blk_row_start = rank_r;
        uint32_t w_start = (first_free_word < (col >> 6u)) ? first_free_word : (col >> 6u);

        while (col < u && rank_r < q && blk_cnt < max_k) {
            const uint32_t cw = col >> 6u;
            const uint32_t cs = col & 63u;
            const uint64_t cb = uint64_t{1u} << cs;
            uint32_t piv_col_bits = 0u;
            for (uint32_t p = 0u; p < blk_cnt; ++p) {
                if ((H_aug[static_cast<size_t>(blk_row_start + p) * row_words + cw] & cb) != 0u) {
                    piv_col_bits |= (uint32_t{1u} << p);
                }
            }
            uint32_t piv = q;
            for (uint32_t r = rank_r; r < q; ++r) {
                const uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                uint64_t bit_val = (rr[cw] >> cs) & 1u;
                uint32_t pm = piv_col_bits;
                while (pm != 0u) {
                    const uint32_t p = scalar_ctz64(pm);
                    pm &= (pm - 1u);
                    const uint32_t pc = blk_cols[p];
                    bit_val ^= ((rr[pc >> 6u] >> (pc & 63u)) & 1u);
                }
                if (bit_val != 0u) { piv = r; break; }
            }
            if (piv == q) {
                if (cw < first_free_word) {
                    first_free_word = cw;
                    if (first_free_word < w_start) w_start = first_free_word;
                }
                ++col;
                continue;
            }
            if (piv != rank_r) {
                uint64_t* ra = H_aug + static_cast<size_t>(rank_r) * row_words;
                uint64_t* rb = H_aug + static_cast<size_t>(piv) * row_words;
                for (uint32_t w = w_start; w < row_words; ++w) {
                    const uint64_t t = ra[w]; ra[w] = rb[w]; rb[w] = t;
                }
            }
            uint64_t* cur = H_aug + static_cast<size_t>(rank_r) * row_words;
            for (uint32_t p = 0u; p < blk_cnt; ++p) {
                const uint32_t pc = blk_cols[p];
                if ((cur[pc >> 6u] & (uint64_t{1u} << (pc & 63u))) != 0u) {
                    const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                    for (uint32_t w = w_start; w < row_words; ++w) cur[w] ^= pr[w];
                }
            }
            for (uint32_t p = 0u; p < blk_cnt; ++p) {
                uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                if ((pr[cw] & cb) != 0u) {
                    for (uint32_t w = w_start; w < row_words; ++w) pr[w] ^= cur[w];
                }
            }
            blk_cols[blk_cnt] = col;
            piv_cols[rank_r] = static_cast<uint16_t>(col);
            is_piv[col] = 1u;
            ++blk_cnt;
            ++rank_r;
            ++col;
        }
        if (blk_cnt == 0u) break;

        const uint32_t rem_w = row_words - w_start;
        const uint32_t tbl_sz = uint32_t{1u} << blk_cnt;
        std::memset(m4ri_tbl, 0, static_cast<size_t>(rem_w) * sizeof(uint64_t));
        uint32_t prev_g = 0u;
        for (uint32_t idx = 1u; idx < tbl_sz; ++idx) {
            const uint32_t cur_g = idx ^ (idx >> 1u);
            const uint32_t bit = scalar_ctz64(idx);
            const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + bit) * row_words + w_start;
            const uint64_t* pt = m4ri_tbl + static_cast<size_t>(prev_g) * rem_w;
            uint64_t* dt = m4ri_tbl + static_cast<size_t>(cur_g) * rem_w;
            for (uint32_t w = 0u; w < rem_w; ++w) dt[w] = pt[w] ^ pr[w];
            prev_g = cur_g;
        }

        const uint32_t blk_row_end = blk_row_start + blk_cnt;
        const bool contig = (blk_cols[blk_cnt - 1u] == blk_cols[0] + blk_cnt - 1u) &&
                            ((blk_cols[0] >> 6u) == (blk_cols[blk_cnt - 1u] >> 6u));
        const uint32_t cw0 = blk_cols[0] >> 6u;
        const uint32_t cs0 = blk_cols[0] & 63u;
        const uint32_t kmask = tbl_sz - 1u;
        auto sweep_range = [&](uint32_t r_beg, uint32_t r_end) noexcept {
            for (uint32_t r = r_beg; r < r_end; ++r) {
                uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                uint32_t nib = 0u;
                if (contig) {
                    nib = static_cast<uint32_t>((rr[cw0] >> cs0) & kmask);
                } else {
                    for (uint32_t b = 0u; b < blk_cnt; ++b) {
                        nib |= static_cast<uint32_t>((rr[blk_cols[b] >> 6u] >> (blk_cols[b] & 63u)) & 1u) << b;
                    }
                }
                if (nib != 0u) {
                    const uint64_t* add_r = m4ri_tbl + static_cast<size_t>(nib) * rem_w;
                    uint64_t* dst = rr + w_start;
                    for (uint32_t w = 0u; w < rem_w; ++w) dst[w] ^= add_r[w];
                }
            }
        };
        sweep_range(0u, blk_row_start);
        sweep_range(blk_row_end, q);
    }
    return rank_r;
}

void scalar_reverse_tag_prop_96(const SparseStripPlan* plan,
                                const Tag96* tag_R,
                                Tag96* TT) noexcept {
    const uint32_t n = plan->n;
    const uint32_t m = plan->m;
    const uint32_t p0 = plan->p0;
    const uint8_t* tc = plan->tag_coords_3;
    const Tag96* r0_tbl = tag_R;
    const Tag96* r1_tbl = tag_R + m;
    const Tag96* r2_tbl = tag_R + static_cast<size_t>(2u * m);
    for (uint32_t c = 0u; c < n; ++c) {
        const Tag96& t0 = r0_tbl[tc[0]];
        const Tag96& t1 = r1_tbl[tc[1]];
        const Tag96& t2 = r2_tbl[tc[2]];
        TT[c].a = t0.a ^ t1.a ^ t2.a;
        TT[c].b = t0.b ^ t1.b ^ t2.b;
        tc += 3u;
    }
    for (uint32_t step = p0; step > 0u; --step) {
        const uint32_t k_idx = step - 1u;
        const uint16_t piv_col = plan->C[k_idx];
        const uint16_t row = plan->O[k_idx];
        const uint64_t ta = TT[piv_col].a;
        const uint64_t tb = TT[piv_col].b;
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        get_plan_row(*plan, row, &rcols, &rlen);
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            const uint16_t col = rcols[t];
            TT[col].a ^= ta;
            TT[col].b ^= tb;
        }
    }
}

bool scalar_execute_pencil_64(const PencilSchedule* sched,
                              const uint64_t* orig_A,
                              const uint64_t* orig_B,
                              const uint8_t* rhs_h_x64,
                              uint8_t* out_x_f_x64,
                              uint8_t* scratch64) noexcept {
    if (sched->valid == 0u) return false;
    const uint32_t h = sched->h_rows;
    const uint32_t f = sched->f_cols;
    const uint32_t num_rec = sched->num_rec;
    const uint32_t m = sched->core_dim;

    uint8_t* r_cur = scratch64;
    uint8_t* y_buf = scratch64 + static_cast<size_t>(h) * 64u;
    uint8_t* tmp0  = scratch64 + static_cast<size_t>(2u * h) * 64u;
    uint8_t* tmp1  = tmp0 + 64u;

    if (f == 0u) {
        for (uint32_t r = 0u; r < h; ++r) {
            if (scalar_or_reduce_64(rhs_h_x64 + static_cast<size_t>(r) * 64u) != 0u) {
                return false;
            }
        }
        return true;
    }

    std::memcpy(r_cur, rhs_h_x64, static_cast<size_t>(h) * 64u);
    std::memset(out_x_f_x64, 0, static_cast<size_t>(f) * 64u);

    for (uint32_t k = 0u; k < num_rec; ++k) {
        const uint8_t* piv_r = r_cur + static_cast<size_t>(sched->rec_piv_row[k]) * 64u;
        uint64_t em = sched->row_map[k];
        while (em != 0u) {
            const uint32_t r = scalar_ctz64(em);
            em &= (em - 1u);
            scalar_xor_64(r_cur + static_cast<size_t>(r) * 64u, piv_r);
        }
    }

    if (m > 0u) {
        for (uint32_t j = 0u; j < m; ++j) {
            uint8_t* dst = y_buf + static_cast<size_t>(j) * 64u;
            std::memset(dst, 0, 64u);
            uint64_t lm = sched->row_map[num_rec + j];
            while (lm != 0u) {
                const uint32_t r = scalar_ctz64(lm);
                lm &= (lm - 1u);
                scalar_xor_64(dst, r_cur + static_cast<size_t>(r) * 64u);
            }
        }

        for (uint32_t ci = sched->num_chains; ci > 0u; --ci) {
            const KrylovChain& ch = sched->chains[ci - 1u];
            const uint64_t dep_mask = ch.desc & kMask48;
            const uint32_t start = static_cast<uint32_t>((ch.desc >> 48u) & 0x3Fu);
            const uint32_t len   = static_cast<uint32_t>((ch.desc >> 54u) & 0x3Fu);

            std::memcpy(tmp0, y_buf + static_cast<size_t>(start + len - 1u) * 64u, 64u);
            for (uint32_t j = len - 1u; j > 0u; --j) {
                scalar_gf64_xt_xor_64(tmp0, y_buf + static_cast<size_t>(start + j - 1u) * 64u);
            }
            scalar_gf64_mul_64(tmp1, tmp0, ch.p_theta_inv);

            uint64_t earlier = dep_mask & ((uint64_t{1u} << start) - 1u);
            while (earlier != 0u) {
                const uint32_t i = scalar_ctz64(earlier);
                earlier &= (earlier - 1u);
                scalar_xor_64(y_buf + static_cast<size_t>(i) * 64u, tmp1);
            }

            std::memcpy(tmp0, tmp1, 64u);
            for (uint32_t j = len - 1u; j > 0u; --j) {
                uint8_t* slot_j = y_buf + static_cast<size_t>(start + j) * 64u;
                scalar_gf64_xor_xt_64(slot_j, tmp0);
                if (((dep_mask >> (start + j)) & 1u) != 0u) {
                    scalar_xor_64(slot_j, tmp1);
                }
                for (size_t b = 0u; b < 64u; b += 8u) {
                    const uint64_t va = load_le64(slot_j + b);
                    const uint64_t vb = load_le64(tmp0 + b);
                    store_le64(slot_j + b, vb);
                    store_le64(tmp0 + b, va);
                }
            }
            std::memcpy(y_buf + static_cast<size_t>(start) * 64u, tmp0, 64u);
        }

        for (uint32_t j = 0u; j < m; ++j) {
            uint8_t* dst = out_x_f_x64 + static_cast<size_t>(sched->core_col_map[j]) * 64u;
            uint64_t wm = sched->col_map[num_rec + j];
            while (wm != 0u) {
                const uint32_t c = scalar_ctz64(wm);
                wm &= (wm - 1u);
                scalar_xor_64(dst, y_buf + static_cast<size_t>(c) * 64u);
            }
        }
    }

    for (uint32_t k = num_rec; k > 0u; --k) {
        const uint32_t step = k - 1u;
        std::memcpy(tmp0, r_cur + static_cast<size_t>(sched->rec_piv_row[step]) * 64u, 64u);
        uint64_t am = sched->upper_A[step];
        while (am != 0u) {
            const uint32_t c = scalar_ctz64(am);
            am &= (am - 1u);
            scalar_xor_64(tmp0, out_x_f_x64 + static_cast<size_t>(c) * 64u);
        }
        uint64_t bm = sched->upper_B[step];
        if (bm != 0u) {
            std::memset(tmp1, 0, 64u);
            while (bm != 0u) {
                const uint32_t c = scalar_ctz64(bm);
                bm &= (bm - 1u);
                scalar_xor_64(tmp1, out_x_f_x64 + static_cast<size_t>(c) * 64u);
            }
            scalar_gf64_xor_xt_64(tmp0, tmp1);
        }
        uint64_t vm = sched->col_map[step];
        while (vm != 0u) {
            const uint32_t c = scalar_ctz64(vm);
            vm &= (vm - 1u);
            scalar_xor_64(out_x_f_x64 + static_cast<size_t>(c) * 64u, tmp0);
        }
    }

    for (uint32_t r = 0u; r < h; ++r) {
        std::memcpy(tmp0, rhs_h_x64 + static_cast<size_t>(r) * 64u, 64u);
        uint64_t am = orig_A[r];
        while (am != 0u) {
            const uint32_t c = scalar_ctz64(am);
            am &= (am - 1u);
            scalar_xor_64(tmp0, out_x_f_x64 + static_cast<size_t>(c) * 64u);
        }
        uint64_t bm = orig_B[r];
        if (bm != 0u) {
            std::memset(tmp1, 0, 64u);
            while (bm != 0u) {
                const uint32_t c = scalar_ctz64(bm);
                bm &= (bm - 1u);
                scalar_xor_64(tmp1, out_x_f_x64 + static_cast<size_t>(c) * 64u);
            }
            scalar_gf64_xor_xt_64(tmp0, tmp1);
        }
        if (scalar_or_reduce_64(tmp0) != 0u) {
            return false;
        }
    }
    return true;
}

bool scalar_execute_pencil_64_panels(const PencilSchedule* sched,
                                     const PencilGfniPanels* /*panels*/,
                                     const uint64_t* orig_A,
                                     const uint64_t* orig_B,
                                     const uint8_t* rhs_h_x64,
                                     uint8_t* out_x_f_x64,
                                     uint8_t* scratch64) noexcept {
    return scalar_execute_pencil_64(sched, orig_A, orig_B, rhs_h_x64, out_x_f_x64, scratch64);
}

inline void scalar_load_rhs_64(const uint8_t* const* input_ptrs,
                               uint32_t pkt_count,
                               uint16_t row,
                               size_t off,
                               size_t strip_len,
                               uint8_t* dst64) noexcept {
    if (row < pkt_count) {
        const uint8_t* src = input_ptrs[row] + off;
        if (strip_len == 64u) {
            std::memcpy(dst64, src, 64u);
        } else {
            std::memcpy(dst64, src, strip_len);
            std::memset(dst64 + strip_len, 0, 64u - strip_len);
        }
    } else {
        std::memset(dst64, 0, 64u);
    }
}

bool scalar_solve_strip_64(const SparseStripPlan* plan,
                           const uint8_t* const* input_ptrs,
                           size_t off,
                           size_t strip_len,
                           uint8_t* d_stripe,
                           uint8_t* w_buf,
                           uint8_t* shared_stage,
                           uint8_t* ab_buf) noexcept {
    const uint32_t p0 = plan->p0;
    const uint32_t u  = plan->u;
    const uint32_t q  = plan->q;
    const uint32_t m  = plan->m;
    const uint32_t h  = plan->h;
    const uint32_t h2_blk = plan->h2_blk;
    const bool reidx = (plan->reindexed_d_stripe != 0u);

    if (reidx) {
        std::memset(d_stripe + static_cast<size_t>(p0) * 64u, 0, static_cast<size_t>(u) * 64u);
    } else {
        for (uint32_t i = 0u; i < u; ++i) {
            std::memset(d_stripe + static_cast<size_t>(plan->C[p0 + i]) * 64u, 0, 64u);
        }
    }
    auto run_pivots_scalar = [&]() noexcept {
        if (plan->piv4_cols != nullptr) {
            const uint16_t* p4 = plan->piv4_cols;
            uint32_t step = 0u;
            for (uint32_t run = 0u; run < plan->num_piv_runs; ++run) {
                const uint32_t end_step = step + plan->piv_run_lens[run];
                for (; step < end_step; ++step) {
                    const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(plan->C[step]);
                    const uint16_t row = plan->O[step];
                    uint8_t* dst = d_stripe + static_cast<size_t>(dst_slot) * 64u;
                    scalar_load_rhs_64(input_ptrs, plan->pkt_count, row, off, strip_len, dst);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[0]) * 64u);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[1]) * 64u);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[2]) * 64u);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[3]) * 64u);
                    p4 += 4u;
                }
                if (step < p0) {
                    const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(plan->C[step]);
                    const uint32_t pr = static_cast<uint32_t>(plan->O[step]) - plan->pkt_count;
                    uint8_t* dst = d_stripe + static_cast<size_t>(dst_slot) * 64u;
                    std::memset(dst, 0, 64u);
                    const uint32_t beg = plan->pre_offsets[pr];
                    const uint32_t end = plan->pre_offsets[pr + 1u];
                    if (end > beg) {
                        const uint32_t last = end - 1u;
                        for (uint32_t idx = beg; idx < last; ++idx) {
                            scalar_xor_64(dst, d_stripe + static_cast<size_t>(plan->pre_cols[idx]) * 64u);
                        }
                    }
                    ++step;
                }
            }
            return;
        }
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(plan->C[step]);
            const uint16_t row = plan->O[step];
            uint8_t* dst = d_stripe + static_cast<size_t>(dst_slot) * 64u;
            scalar_load_rhs_64(input_ptrs, plan->pkt_count, row, off, strip_len, dst);
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            get_plan_row(*plan, row, &rcols, &rlen);
            const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
            for (uint32_t t = 0u; t < non_piv; ++t) {
                scalar_xor_64(dst, d_stripe + static_cast<size_t>(rcols[t]) * 64u);
            }
        }
    };
    run_pivots_scalar();

    if (q > 0u) {
        const size_t e_padded = static_cast<size_t>(plan->q_blk) * 8u;
        const uint16_t* r5 = plan->res5_cols;
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            uint8_t* dst = shared_stage + static_cast<size_t>(m_idx) * 64u;
            if (r5 != nullptr && row < plan->pkt_count) {
                scalar_load_rhs_64(input_ptrs, plan->pkt_count, row, off, strip_len, dst);
                scalar_xor_64(dst, d_stripe + static_cast<size_t>(r5[0]) * 64u);
                scalar_xor_64(dst, d_stripe + static_cast<size_t>(r5[1]) * 64u);
                scalar_xor_64(dst, d_stripe + static_cast<size_t>(r5[2]) * 64u);
                scalar_xor_64(dst, d_stripe + static_cast<size_t>(r5[3]) * 64u);
                scalar_xor_64(dst, d_stripe + static_cast<size_t>(r5[4]) * 64u);
                r5 += 5u;
            } else {
                scalar_load_rhs_64(input_ptrs, plan->pkt_count, row, off, strip_len, dst);
                const uint16_t* rcols = nullptr;
                uint32_t rlen = 0u;
                get_plan_row(*plan, row, &rcols, &rlen);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(rcols[t]) * 64u);
                }
            }
        }
        for (size_t z = q; z < e_padded; ++z) {
            std::memset(shared_stage + z * 64u, 0, 64u);
        }
        for (uint32_t bj = 0u; bj < plan->q_blk; ++bj) {
            scalar_transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        if (plan->q_chk > 0u) {
            scalar_panel_matvec_64(ab_buf, shared_stage, plan->Q_bot_panels, plan->chk_blk, plan->q_blk);
            const size_t chk_rows = static_cast<size_t>(plan->chk_blk) * 8u;
            for (size_t i = 0u; i < chk_rows; ++i) {
                if (scalar_or_reduce_64(ab_buf + i * 64u) != 0u) {
                    return false;
                }
            }
        }
        if (plan->r_blk > 0u) {
            scalar_panel_matvec_64(w_buf, shared_stage, plan->Q_top_panels, plan->r_blk, plan->q_blk);
        }
    }

    const size_t m3_padded = static_cast<size_t>(plan->m3_blk) * 8u;
    std::memset(shared_stage, 0, m3_padded * 64u);
    uint8_t* b0 = shared_stage;
    uint8_t* b1 = shared_stage + static_cast<size_t>(m) * 64u;
    uint8_t* b2 = shared_stage + static_cast<size_t>(2u * m) * 64u;
    const uint8_t* tag_coords_3 = plan->tag_coords_3;
    if (reidx) {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint8_t* src = d_stripe + static_cast<size_t>(step) * 64u;
            const uint8_t* tc = tag_coords_3 + static_cast<size_t>(step) * 3u;
            scalar_xor_64(b0 + static_cast<size_t>(tc[0]) * 64u, src);
            scalar_xor_64(b1 + static_cast<size_t>(tc[1]) * 64u, src);
            scalar_xor_64(b2 + static_cast<size_t>(tc[2]) * 64u, src);
        }
    } else {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = plan->C[step];
            const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
            const uint8_t* tc = tag_coords_3 + static_cast<size_t>(c) * 3u;
            scalar_xor_64(b0 + static_cast<size_t>(tc[0]) * 64u, src);
            scalar_xor_64(b1 + static_cast<size_t>(tc[1]) * 64u, src);
            scalar_xor_64(b2 + static_cast<size_t>(tc[2]) * 64u, src);
        }
    }
    for (uint32_t bj = 0u; bj < plan->m3_blk; ++bj) {
        scalar_transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);
    }

    scalar_panel_matvec_64(ab_buf, shared_stage, plan->R_panels, h2_blk, plan->m3_blk);
    if (plan->r_blk > 0u) {
        scalar_panel_matvec_xor_64(ab_buf, w_buf, plan->U_p_panels, h2_blk, plan->r_blk);
    }
    for (uint32_t bi = 0u; bi < h2_blk; ++bi) {
        scalar_transpose_8x64(ab_buf + static_cast<size_t>(bi) * 512u);
    }

    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + static_cast<size_t>(h) * 64u;
    for (uint32_t r = 0u; r < h; ++r) {
        scalar_gf64_xor_xt_64(rh_buf + static_cast<size_t>(r) * 64u,
                              if_buf + static_cast<size_t>(r) * 64u);
    }

    if (!scalar_execute_pencil_64(plan->pencil, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    if (plan->rank_r > 0u) {
        if (plan->free_f > 0u) {
            const size_t f_padded = static_cast<size_t>(plan->f_blk) * 8u;
            for (size_t z = plan->free_f; z < f_padded; ++z) {
                std::memset(if_buf + z * 64u, 0, 64u);
            }
            for (uint32_t bj = 0u; bj < plan->f_blk; ++bj) {
                scalar_transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
            }
            scalar_panel_matvec_xor_64(w_buf, if_buf, plan->Y_panels, plan->r_blk, plan->f_blk);
            for (uint32_t bj = 0u; bj < plan->f_blk; ++bj) {
                scalar_transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
            }
        }
        for (uint32_t bi = 0u; bi < plan->r_blk; ++bi) {
            scalar_transpose_8x64(w_buf + static_cast<size_t>(bi) * 512u);
        }
    }

    if (reidx) {
        std::memcpy(d_stripe + static_cast<size_t>(p0) * 64u, w_buf, static_cast<size_t>(plan->rank_r) * 64u);
        std::memcpy(d_stripe + static_cast<size_t>(p0 + plan->rank_r) * 64u,
                    if_buf, static_cast<size_t>(plan->free_f) * 64u);
    } else {
        for (uint32_t i = 0u; i < plan->rank_r; ++i) {
            std::memcpy(d_stripe + static_cast<size_t>(plan->C[p0 + plan->piv_cols[i]]) * 64u,
                        w_buf + static_cast<size_t>(i) * 64u, 64u);
        }
        for (uint32_t c = 0u; c < plan->free_f; ++c) {
            std::memcpy(d_stripe + static_cast<size_t>(plan->C[p0 + plan->free_cols[c]]) * 64u,
                        if_buf + static_cast<size_t>(c) * 64u, 64u);
        }
    }
    run_pivots_scalar();
    return true;
}

void scalar_emit_sparse_64(const uint8_t* d_stripe,
                           const uint16_t* emit_cols,
                           const uint16_t* dst_indices,
                           size_t count,
                           uint32_t max_supp_deg,
                           uint8_t* const* dst_ptrs,
                           uint8_t* dst_base,
                           size_t dst_stride,
                           size_t off,
                           size_t strip_len) noexcept {
    alignas(64) uint8_t acc64[64];
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t* cs = emit_cols + i * max_supp_deg;
        std::memcpy(acc64, d_stripe + static_cast<size_t>(cs[0]) * 64u, 64u);
        scalar_xor_64(acc64, d_stripe + static_cast<size_t>(cs[1]) * 64u);
        scalar_xor_64(acc64, d_stripe + static_cast<size_t>(cs[2]) * 64u);
        scalar_xor_64(acc64, d_stripe + static_cast<size_t>(cs[3]) * 64u);
        scalar_xor_64(acc64, d_stripe + static_cast<size_t>(cs[4]) * 64u);
        if (max_supp_deg == 6u && cs[5] != 0xFFFFu) {
            scalar_xor_64(acc64, d_stripe + static_cast<size_t>(cs[5]) * 64u);
        }
        const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
        uint8_t* dst = (dst_ptrs != nullptr) ? dst_ptrs[slot] : (dst_base + slot * dst_stride);
        std::memcpy(dst + off, acc64, strip_len);
    }
}

struct ScalarGf8Tables {
    uint16_t log_tbl[256];
    uint8_t  exp_tbl[1025];
    uint8_t  mul20[256];
    uint8_t  mul6C[256];
};

constexpr uint8_t scalar_gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>((a << 1u) ^ (hi ? 0x1Du : 0u));
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

constexpr ScalarGf8Tables make_scalar_gf8_tables() noexcept {
    ScalarGf8Tables t{};
    t.log_tbl[0] = 512u;
    uint8_t v = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.log_tbl[v] = static_cast<uint16_t>(i);
        t.exp_tbl[i] = v;
        t.exp_tbl[i + 255u] = v;
        v = scalar_gf8_mul_ce(v, 0x02u);
    }
    for (uint32_t i = 510u; i < 1025u; ++i) {
        t.exp_tbl[i] = 0u;
    }
    const uint8_t alpha2 = scalar_gf8_mul_ce(0x20u, 0x20u);  // 0x74 mod 0x11D
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.mul20[x] = scalar_gf8_mul_ce(static_cast<uint8_t>(x), 0x20u);
        t.mul6C[x] = scalar_gf8_mul_ce(static_cast<uint8_t>(x), alpha2);
    }
    return t;
}

constexpr ScalarGf8Tables kScalarGf8 = make_scalar_gf8_tables();
static_assert(kScalarGf8.exp_tbl[0] == 1u && kScalarGf8.exp_tbl[255] == 1u &&
              kScalarGf8.exp_tbl[kScalarGf8.log_tbl[0x53u] + kScalarGf8.log_tbl[0x8Cu]] == 1u &&
              kScalarGf8.exp_tbl[kScalarGf8.log_tbl[0u] + kScalarGf8.log_tbl[0x53u]] == 0u &&
              kScalarGf8.exp_tbl[kScalarGf8.log_tbl[0u] + kScalarGf8.log_tbl[0u]] == 0u &&
              kScalarGf8.mul20[0x20u] == 0x74u,
              "Scalar GF(2^8) log/exp/mul20 table sanity check");

inline uint8_t scalar_gf8_mul_byte(uint8_t a, uint8_t b) noexcept {
    return kScalarGf8.exp_tbl[static_cast<size_t>(kScalarGf8.log_tbl[a]) +
                              static_cast<size_t>(kScalarGf8.log_tbl[b])];
}

inline uint16_t scalar_gf16_mul_word(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = scalar_gf8_mul_byte(a0, b0);
    const uint8_t p1 = scalar_gf8_mul_byte(a1, b1);
    const uint8_t ps = scalar_gf8_mul_byte(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kScalarGf8.mul20[p1]);
    const uint8_t hi = static_cast<uint8_t>(ps ^ p0);
    return static_cast<uint16_t>(lo | (static_cast<uint16_t>(hi) << 8u));
}

inline uint32_t scalar_gf32_mul_word(uint32_t a, uint32_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t a2 = static_cast<uint8_t>((a >> 16u) & 0xFFu);
    const uint8_t a3 = static_cast<uint8_t>((a >> 24u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((b >> 16u) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((b >> 24u) & 0xFFu);
    const uint8_t a01 = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t a23 = static_cast<uint8_t>(a2 ^ a3);
    const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t b23 = static_cast<uint8_t>(b2 ^ b3);
    const uint8_t l0 = scalar_gf8_mul_byte(a0, b0);
    const uint8_t l1 = scalar_gf8_mul_byte(a1, b1);
    const uint8_t l2 = scalar_gf8_mul_byte(a01, b01);
    const uint8_t h0 = scalar_gf8_mul_byte(a2, b2);
    const uint8_t h1 = scalar_gf8_mul_byte(a3, b3);
    const uint8_t h2 = scalar_gf8_mul_byte(a23, b23);
    const uint8_t s0 = scalar_gf8_mul_byte(static_cast<uint8_t>(a0 ^ a2), static_cast<uint8_t>(b0 ^ b2));
    const uint8_t s1 = scalar_gf8_mul_byte(static_cast<uint8_t>(a1 ^ a3), static_cast<uint8_t>(b1 ^ b3));
    const uint8_t s2 = scalar_gf8_mul_byte(static_cast<uint8_t>(a01 ^ a23), static_cast<uint8_t>(b01 ^ b23));
    const uint8_t lo0 = static_cast<uint8_t>(l0 ^ kScalarGf8.mul20[l1]);
    const uint8_t lo1 = static_cast<uint8_t>(l2 ^ l0);
    const uint8_t hi0 = static_cast<uint8_t>(h0 ^ kScalarGf8.mul20[h1]);
    const uint8_t hi1 = static_cast<uint8_t>(h2 ^ h0);
    const uint8_t sm0 = static_cast<uint8_t>(s0 ^ kScalarGf8.mul20[s1]);
    const uint8_t sm1 = static_cast<uint8_t>(s2 ^ s0);
    const uint8_t out0 = static_cast<uint8_t>(lo0 ^ kScalarGf8.mul6C[hi1]);
    const uint8_t out1 = static_cast<uint8_t>(lo1 ^ kScalarGf8.mul20[static_cast<uint8_t>(hi0 ^ hi1)]);
    const uint8_t out2 = static_cast<uint8_t>(sm0 ^ lo0);
    const uint8_t out3 = static_cast<uint8_t>(sm1 ^ lo1);
    return static_cast<uint32_t>(out0) |
           (static_cast<uint32_t>(out1) << 8u) |
           (static_cast<uint32_t>(out2) << 16u) |
           (static_cast<uint32_t>(out3) << 24u);
}

uint32_t scalar_load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

void scalar_store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void scalar_gf16_mul_add(uint8_t* dst, const uint8_t* src, size_t bytes, uint16_t scalar) noexcept {
    const size_t n = bytes & ~size_t{1u};
    if (scalar == 0u || n == 0u) return;
    if (scalar == 1u) {
        scalar_xor_row(dst, src, n);
        return;
    }
    for (size_t i = 0u; i < n; i += 2u) {
        const uint16_t sv = static_cast<uint16_t>(src[i]) | (static_cast<uint16_t>(src[i + 1u]) << 8u);
        const uint16_t dv = static_cast<uint16_t>(dst[i]) | (static_cast<uint16_t>(dst[i + 1u]) << 8u);
        const uint16_t res = static_cast<uint16_t>(dv ^ scalar_gf16_mul_word(sv, scalar));
        dst[i] = static_cast<uint8_t>(res & 0xFFu);
        dst[i + 1u] = static_cast<uint8_t>(res >> 8u);
    }
}

void scalar_gf16_scale(uint8_t* dst, size_t bytes, uint16_t scalar) noexcept {
    const size_t n = bytes & ~size_t{1u};
    if (scalar == 1u || n == 0u) return;
    if (scalar == 0u) {
        std::memset(dst, 0, n);
        return;
    }
    for (size_t i = 0u; i < n; i += 2u) {
        const uint16_t dv = static_cast<uint16_t>(dst[i]) | (static_cast<uint16_t>(dst[i + 1u]) << 8u);
        const uint16_t res = scalar_gf16_mul_word(dv, scalar);
        dst[i] = static_cast<uint8_t>(res & 0xFFu);
        dst[i + 1u] = static_cast<uint8_t>(res >> 8u);
    }
}

void scalar_gf32_mul_add(uint8_t* dst, const uint8_t* src, size_t bytes, uint32_t scalar) noexcept {
    const size_t n = bytes & ~size_t{3u};
    if (scalar == 0u || n == 0u) return;
    if (scalar == 1u) {
        scalar_xor_row(dst, src, n);
        return;
    }
    for (size_t i = 0u; i < n; i += 4u) {
        const uint32_t sv = scalar_load_le32(src + i);
        const uint32_t dv = scalar_load_le32(dst + i);
        scalar_store_le32(dst + i, dv ^ scalar_gf32_mul_word(sv, scalar));
    }
}

void scalar_gf32_scale(uint8_t* dst, size_t bytes, uint32_t scalar) noexcept {
    const size_t n = bytes & ~size_t{3u};
    if (scalar == 1u || n == 0u) return;
    if (scalar == 0u) {
        std::memset(dst, 0, n);
        return;
    }
    for (size_t i = 0u; i < n; i += 4u) {
        const uint32_t dv = scalar_load_le32(dst + i);
        scalar_store_le32(dst + i, scalar_gf32_mul_word(dv, scalar));
    }
}

// ============================================================================
// Cycle-2 Coarse P32 Scalar Leaves (Pure ISA Baseline)
// ============================================================================

inline uint32_t scalar_p32_raw_toe(const uint64_t* xi, uint32_t pos) noexcept {
    const uint32_t w = pos >> 6u;
    const uint32_t b = pos & 63u;
    const uint64_t lo = xi[w];
    const uint64_t hi = xi[w + 1u];
    return static_cast<uint32_t>((b == 0u) ? lo : ((lo >> b) | (hi << (64u - b))));
}

inline uint32_t scalar_p32_raw_qtoe(const uint64_t* xi, uint32_t pos) noexcept {
    const uint32_t t = scalar_p32_raw_toe(xi, pos);
    return (pos >= 8u) ? (t ^ scalar_p32_raw_toe(xi, pos - 8u)) : t;
}

inline uint32_t scalar_bitrev32(uint32_t x) noexcept {
    x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
    x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4u) | ((x >> 4u) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
    return (x << 16u) | (x >> 16u);
}

void scalar_p32_symbolic_f_and_h(const P32DecodeStripPlan* plan,
                                 uint64_t* F,
                                 uint64_t* H_aug,
                                 uint32_t w0,
                                 uint32_t sw,
                                 uint32_t u_words,
                                 uint32_t row_words) noexcept {
    const uint32_t p0 = plan->p0;
    const uint32_t u  = plan->u;
    const uint32_t q  = plan->q;
    const uint32_t k  = plan->k;
    const uint32_t J  = plan->J;
    const uint32_t pkt_count = plan->pkt_count;
    const uint32_t max_supp_deg = plan->max_supp_deg;
    const uint16_t* C = plan->C;
    const uint16_t* O = plan->O;
    const uint32_t* pkt_ids = plan->pkt_ids;
    const uint16_t* rep_supp = plan->rep_supp;
    const uint32_t* pre_off = plan->pre_off;
    const uint16_t* pre_cols = plan->pre_cols;
    const uint16_t* L = plan->L;
    const uint16_t* P0 = plan->P0;
    const uint64_t* xi_words = plan->xi_words;

    uint32_t zj_pos[32];
    for (uint32_t b = 0u; b < 32u; ++b) zj_pos[b] = UINT32_MAX;
    for (uint32_t i = 0u; i < u; ++i) {
        const uint32_t c = C[p0 + i];
        if (c >= J && c < J + 32u) zj_pos[c - J] = i;
    }
    const uint32_t slab_lo = w0 * 64u;
    const uint32_t slab_hi = (w0 + sw) * 64u;
    bool zj_in_slab = false;
    for (uint32_t b = 0u; b < 32u; ++b) {
        if (zj_pos[b] >= slab_lo && zj_pos[b] < slab_hi) { zj_in_slab = true; break; }
    }
    auto inject_zj_mask = [&](uint64_t* dst, uint32_t r_mask) noexcept {
        uint32_t rm = r_mask;
        while (rm != 0u) {
            const uint32_t b = scalar_ctz64(rm);
            rm &= (rm - 1u);
            const uint32_t idx = zj_pos[b];
            if (idx >= slab_lo && idx < slab_hi) {
                dst[(idx >> 6u) - w0] ^= uint64_t{1u} << (idx & 63u);
            }
        }
    };
    auto xor_words = [](uint64_t* dst, const uint64_t* src, uint32_t words) noexcept {
        for (uint32_t w = 0u; w < words; ++w) dst[w] ^= src[w];
    };

    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = C[step];
        const uint16_t row = O[step];
        uint64_t* dst = F + static_cast<size_t>(piv_col) * sw;
        if (row < pkt_count) {
            const uint32_t pid = pkt_ids[row];
            const uint16_t* p = rep_supp + static_cast<size_t>(row) * max_supp_deg;
            if (pid < k) {
                uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
                const uint32_t blk_base = pid & ~7u;
                uint32_t raw_acc = 0u;
                while (gmask != 0u) {
                    const uint32_t bit_j = scalar_ctz64(gmask);
                    gmask &= (gmask - 1u);
                    const uint32_t pos = P0[blk_base + bit_j];
                    const uint16_t c0 = L[pos];
                    if (c0 != piv_col) xor_words(dst, F + static_cast<size_t>(c0) * sw, sw);
                    if (pos >= 8u) {
                        const uint16_t c1 = L[pos - 8u];
                        if (c1 != piv_col) xor_words(dst, F + static_cast<size_t>(c1) * sw, sw);
                    }
                    if (zj_in_slab) raw_acc ^= scalar_p32_raw_qtoe(xi_words, pos);
                }
                if (zj_in_slab && raw_acc != 0u) inject_zj_mask(dst, scalar_bitrev32(raw_acc));
            } else {
                const uint32_t rlen = (max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    if (p[t] != piv_col) xor_words(dst, F + static_cast<size_t>(p[t]) * sw, sw);
                }
            }
        } else {
            const uint32_t pr = row - pkt_count;
            for (uint32_t idx = pre_off[pr]; idx < pre_off[pr + 1u]; ++idx) {
                if (pre_cols[idx] != piv_col) xor_words(dst, F + static_cast<size_t>(pre_cols[idx]) * sw, sw);
            }
        }
    }

    for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
        const uint16_t row = O[p0 + m_idx];
        uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
        uint64_t* hdst = hrow + w0;
        if (row < pkt_count) {
            const uint32_t pid = pkt_ids[row];
            const uint16_t* p = rep_supp + static_cast<size_t>(row) * max_supp_deg;
            if (pid < k) {
                uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
                const uint32_t blk_base = pid & ~7u;
                uint32_t raw_acc = 0u;
                while (gmask != 0u) {
                    const uint32_t bit_j = scalar_ctz64(gmask);
                    gmask &= (gmask - 1u);
                    const uint32_t pos = P0[blk_base + bit_j];
                    xor_words(hdst, F + static_cast<size_t>(L[pos]) * sw, sw);
                    if (pos >= 8u) xor_words(hdst, F + static_cast<size_t>(L[pos - 8u]) * sw, sw);
                    if (zj_in_slab) raw_acc ^= scalar_p32_raw_qtoe(xi_words, pos);
                }
                if (zj_in_slab && raw_acc != 0u) inject_zj_mask(hdst, scalar_bitrev32(raw_acc));
            } else {
                const uint32_t rlen = (max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
                for (uint32_t t = 0u; t < rlen; ++t) xor_words(hdst, F + static_cast<size_t>(p[t]) * sw, sw);
            }
        } else {
            const uint32_t pr = row - pkt_count;
            for (uint32_t idx = pre_off[pr]; idx < pre_off[pr + 1u]; ++idx) {
                xor_words(hdst, F + static_cast<size_t>(pre_cols[idx]) * sw, sw);
            }
        }
        if (w0 == 0u) hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
    }
}

bool scalar_p32_encode_strip_64(const P32EncodeStripPlan* plan,
                                const uint8_t* const* src_ptrs,
                                size_t off,
                                size_t strip_len,
                                uint8_t* d_stripe,
                                uint8_t* B_stripe,
                                uint8_t* scratch16k) noexcept {
    const uint32_t k = plan->k;
    const uint32_t s = plan->s;
    const uint32_t J = plan->n - 32u;
    const uint32_t kb = k / 8u;
    const uint16_t* L = plan->L;
    const uint16_t* P0 = plan->P0;

    uint8_t* r_hot   = scratch16k;
    uint8_t* tmp8    = scratch16k + 4096u;
    uint8_t* ginv_d  = scratch16k + 4608u;
    uint8_t* zj_tr   = scratch16k + 5120u;
    uint8_t* pen_scr = scratch16k + 7168u;
    std::memset(r_hot, 0, 4096u);

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint32_t base = bj * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t* dst = tmp8 + static_cast<size_t>(j) * 64u;
            std::memcpy(dst, src_ptrs[base + j] + off, strip_len);
            if (strip_len < 64u) std::memset(dst + strip_len, 0, 64u - strip_len);
        }
        scalar_transpose_8x64(tmp8);
        scalar_panel_matvec_impl(r_hot, tmp8, plan->U_D_gfni + static_cast<size_t>(bj) * 8u, 8u, 1u, true);
        scalar_panel_matvec_impl(ginv_d, tmp8, plan->G_inv_gfni + bj, 1u, 1u, false);
        scalar_transpose_8x64(ginv_d);
        for (uint32_t j = 0u; j < 8u; ++j) {
            std::memcpy(d_stripe + static_cast<size_t>(L[P0[base + j]]) * 64u,
                        ginv_d + static_cast<size_t>(j) * 64u, 64u);
        }
    }

    for (uint32_t bi = 0u; bi < 8u; ++bi) scalar_transpose_8x64(r_hot + static_cast<size_t>(bi) * 512u);
    uint8_t* rhs32  = r_hot;
    uint8_t* zj_out = r_hot + 2048u;
    for (uint32_t r = 0u; r < 32u; ++r) {
        scalar_gf64_xor_xt_64(rhs32 + static_cast<size_t>(r) * 64u, zj_out + static_cast<size_t>(r) * 64u);
    }
    if (!scalar_execute_pencil_64(plan->enc_pencil, plan->orig_A, plan->orig_B, rhs32, zj_out, pen_scr)) {
        return false;
    }

    std::memcpy(d_stripe + static_cast<size_t>(J) * 64u, zj_out, 2048u);
    std::memcpy(zj_tr, zj_out, 2048u);
    for (uint32_t ub = 0u; ub < 4u; ++ub) scalar_transpose_8x64(zj_tr + static_cast<size_t>(ub) * 512u);

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        scalar_panel_matvec_impl(ginv_d, zj_tr, plan->PQT_gfni + static_cast<size_t>(bj) * 4u, 1u, 4u, false);
        scalar_transpose_8x64(ginv_d);
        const uint32_t base = bj * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            scalar_xor_64(d_stripe + static_cast<size_t>(L[P0[base + j]]) * 64u,
                          ginv_d + static_cast<size_t>(j) * 64u);
        }
    }

    for (uint32_t i = 8u; i < k; ++i) {
        scalar_xor_64(d_stripe + static_cast<size_t>(L[i]) * 64u,
                      d_stripe + static_cast<size_t>(L[i - 8u]) * 64u);
    }

    for (uint32_t r = 0u; r < s; ++r) {
        uint8_t* br = B_stripe + static_cast<size_t>(r) * 64u;
        const uint32_t beg = plan->non_c_off[r];
        const uint32_t end = plan->non_c_off[r + 1u];
        if (beg < end) {
            std::memcpy(br, d_stripe + static_cast<size_t>(plan->non_c_cols[beg]) * 64u, 64u);
            for (uint32_t idx = beg + 1u; idx < end; ++idx) {
                scalar_xor_64(br, d_stripe + static_cast<size_t>(plan->non_c_cols[idx]) * 64u);
            }
        } else {
            std::memset(br, 0, 64u);
        }
    }
    std::memset(B_stripe + static_cast<size_t>(s) * 64u, 0, 64u);

    const uint32_t q_un = plan->q_ungrounded;
    if (q_un > 0u) {
        alignas(64) uint8_t b_vec[64u * 64u];
        std::memset(b_vec, 0, static_cast<size_t>(q_un) * 64u);
        for (uint32_t r = 0u; r < s; ++r) {
            const uint8_t rn = plan->root_num[r];
            if (rn != 0xFFu) scalar_xor_64(b_vec + static_cast<size_t>(rn) * 64u, B_stripe + static_cast<size_t>(r) * 64u);
        }
        for (uint32_t di = 0u; di < q_un; ++di) {
            uint8_t* zj = d_stripe + static_cast<size_t>(plan->D_cols[di]) * 64u;
            std::memset(zj, 0, 64u);
            uint64_t mask = plan->M_inv[di];
            while (mask != 0u) {
                const uint32_t u = scalar_ctz64(mask);
                mask &= (mask - 1u);
                scalar_xor_64(zj, b_vec + static_cast<size_t>(u) * 64u);
            }
            for (uint32_t idx = plan->d_col_adj_off[di]; idx < plan->d_col_adj_off[di + 1u]; ++idx) {
                scalar_xor_64(B_stripe + static_cast<size_t>(plan->d_col_adj_rows[idx]) * 64u, zj);
            }
        }
    }

    for (uint32_t idx = plan->order_len; idx > 0u; --idx) {
        const P32ForestEdge& e = plan->order[idx - 1u];
        const uint8_t* bc = B_stripe + static_cast<size_t>(e.child) * 64u;
        std::memcpy(d_stripe + static_cast<size_t>(e.col) * 64u, bc, 64u);
        scalar_xor_64(B_stripe + static_cast<size_t>(e.parent) * 64u, bc);
    }
    return true;
}

inline void scalar_p32_load_rhs(const P32DecodeStripPlan& plan,
                                uint32_t row,
                                const uint8_t* const* input_ptrs,
                                size_t off,
                                size_t strip_len,
                                uint8_t* dst64) noexcept {
    if (row >= plan.pkt_count) {
        std::memset(dst64, 0, 64u);
        return;
    }
    const uint32_t pid = plan.pkt_ids[row];
    const size_t slen = (strip_len < 64u) ? strip_len : 64u;
    if (pid >= plan.k) {
        std::memcpy(dst64, input_ptrs[row] + off, slen);
        if (slen < 64u) std::memset(dst64 + slen, 0, 64u - slen);
        return;
    }
    uint32_t comb = static_cast<uint32_t>(plan.rep_supp[static_cast<size_t>(row) * plan.max_supp_deg] >> 8u);
    const uint32_t blk_base = pid & ~7u;
    const uint32_t s0 = scalar_ctz64(comb);
    comb &= (comb - 1u);
    std::memcpy(dst64, input_ptrs[plan.out_to_slot[blk_base + s0]] + off, slen);
    if (slen < 64u) std::memset(dst64 + slen, 0, 64u - slen);
    while (comb != 0u) {
        const uint32_t si = scalar_ctz64(comb);
        comb &= (comb - 1u);
        if (slen == 64u) {
            scalar_xor_64(dst64, input_ptrs[plan.out_to_slot[blk_base + si]] + off);
        } else {
            scalar_xor_row(dst64, input_ptrs[plan.out_to_slot[blk_base + si]] + off, slen);
        }
    }
}

void scalar_p32_run_pivots(const P32DecodeStripPlan& plan,
                           const uint8_t* const* input_ptrs,
                           size_t off,
                           size_t strip_len,
                           uint8_t* d_stripe,
                           const uint8_t* zj_lut) noexcept {
    const uint32_t p0 = plan.p0;
    const uint32_t k  = plan.k;
    const uint32_t pkt_count = plan.pkt_count;
    const uint32_t max_supp_deg = plan.max_supp_deg;
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = plan.C[step];
        const uint16_t row = plan.O[step];
        uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
        scalar_p32_load_rhs(plan, row, input_ptrs, off, strip_len, dst);
        if (row < pkt_count) {
            const uint32_t pid = plan.pkt_ids[row];
            const uint16_t* p = plan.rep_supp + static_cast<size_t>(row) * max_supp_deg;
            if (pid >= k) {
                const uint32_t rlen = (max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    if (p[t] != piv_col) scalar_xor_64(dst, d_stripe + static_cast<size_t>(p[t]) * 64u);
                }
            } else {
                // Parity-deduplicate systematic leaves mod 2 BEFORE touching d_stripe
                // so cancelled duplicate future-pivot leaves are never read uninitialized.
                uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
                const uint32_t blk_base = pid & ~7u;
                uint32_t raw_acc = 0u;
                uint16_t leaves[16];
                uint32_t cnt = 0u;
                while (gmask != 0u) {
                    const uint32_t bit_j = scalar_ctz64(gmask);
                    gmask &= (gmask - 1u);
                    const uint32_t pos = plan.P0[blk_base + bit_j];
                    const uint16_t c0 = plan.L[pos];
                    bool f0 = false;
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        if (leaves[t] == c0) { leaves[t] = leaves[--cnt]; f0 = true; break; }
                    }
                    if (!f0) leaves[cnt++] = c0;
                    if (pos >= 8u) {
                        const uint16_t c1 = plan.L[pos - 8u];
                        bool f1 = false;
                        for (uint32_t t = 0u; t < cnt; ++t) {
                            if (leaves[t] == c1) { leaves[t] = leaves[--cnt]; f1 = true; break; }
                        }
                        if (!f1) leaves[cnt++] = c1;
                    }
                    if (zj_lut != nullptr) raw_acc ^= scalar_p32_raw_qtoe(plan.xi_words, pos);
                }
                for (uint32_t t = 0u; t < cnt; ++t) {
                    if (leaves[t] != piv_col) scalar_xor_64(dst, d_stripe + static_cast<size_t>(leaves[t]) * 64u);
                }
                if (zj_lut != nullptr && raw_acc != 0u) {
                    for (uint32_t nib = 0u; nib < 8u; ++nib) {
                        const uint32_t v4 = (raw_acc >> (nib * 4u)) & 0xFu;
                        scalar_xor_64(dst, zj_lut + static_cast<size_t>(nib * 16u + v4) * 64u);
                    }
                }
            }
        } else {
            const uint32_t pr = row - pkt_count;
            for (uint32_t idx = plan.pre_off[pr]; idx < plan.pre_off[pr + 1u]; ++idx) {
                if (plan.pre_cols[idx] != piv_col) scalar_xor_64(dst, d_stripe + static_cast<size_t>(plan.pre_cols[idx]) * 64u);
            }
        }
    }
}

void scalar_p32_eval_res_row(const P32DecodeStripPlan& plan,
                             uint32_t row,
                             const uint8_t* const* input_ptrs,
                             size_t off,
                             size_t strip_len,
                             const uint8_t* d_stripe,
                             bool check_p0,
                             uint8_t* dst64) noexcept {
    scalar_p32_load_rhs(plan, row, input_ptrs, off, strip_len, dst64);
    const uint64_t* is_p0 = plan.opt_is_p0_col;
    auto xor_col = [&](uint32_t v) noexcept {
        if (!check_p0 || (((is_p0[v >> 6u] >> (v & 63u)) & 1u) != 0u)) {
            scalar_xor_64(dst64, d_stripe + static_cast<size_t>(v) * 64u);
        }
    };
    if (row < plan.pkt_count) {
        const uint32_t pid = plan.pkt_ids[row];
        const uint16_t* p = plan.rep_supp + static_cast<size_t>(row) * plan.max_supp_deg;
        if (pid >= plan.k) {
            const uint32_t rlen = (plan.max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
            for (uint32_t t = 0u; t < rlen; ++t) xor_col(p[t]);
        } else {
            uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
            const uint32_t blk_base = pid & ~7u;
            uint16_t leaves[16];
            uint32_t cnt = 0u;
            while (gmask != 0u) {
                const uint32_t bit_j = scalar_ctz64(gmask);
                gmask &= (gmask - 1u);
                const uint32_t pos = plan.P0[blk_base + bit_j];
                const uint16_t c0 = plan.L[pos];
                bool f0 = false;
                for (uint32_t t = 0u; t < cnt; ++t) {
                    if (leaves[t] == c0) { leaves[t] = leaves[--cnt]; f0 = true; break; }
                }
                if (!f0) leaves[cnt++] = c0;
                if (pos >= 8u) {
                    const uint16_t c1 = plan.L[pos - 8u];
                    bool f1 = false;
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        if (leaves[t] == c1) { leaves[t] = leaves[--cnt]; f1 = true; break; }
                    }
                    if (!f1) leaves[cnt++] = c1;
                }
            }
            for (uint32_t t = 0u; t < cnt; ++t) xor_col(leaves[t]);
        }
    } else {
        const uint32_t pr = row - plan.pkt_count;
        for (uint32_t idx = plan.pre_off[pr]; idx < plan.pre_off[pr + 1u]; ++idx) xor_col(plan.pre_cols[idx]);
    }
}

bool scalar_p32_solve_strip_64(const P32DecodeStripPlan* plan,
                               const uint8_t* const* input_ptrs,
                               size_t off,
                               size_t strip_len,
                               uint8_t* d_stripe,
                               uint8_t* w_buf,
                               uint8_t* shared_stage,
                               uint8_t* ab_buf) noexcept {
    const uint32_t p0 = plan->p0;
    const uint32_t u  = plan->u;
    const uint32_t q  = plan->q;
    const uint32_t rank_r = plan->rank_r;
    const uint32_t free_f = plan->free_f;
    const uint32_t r_blk  = plan->r_blk;
    const uint32_t q_blk  = plan->q_blk;
    const uint32_t f_blk  = plan->f_blk;
    const uint32_t chk_blk = plan->chk_blk;
    const uint32_t m3_blk  = plan->m3_blk;
    const uint16_t* C = plan->C;
    const uint16_t* O = plan->O;
    const uint16_t* piv_cols = plan->piv_cols;
    const uint16_t* free_cols = plan->free_cols;
    const bool compact_w = (w_buf == nullptr);
    if (plan->num_surv_sys > 0u && plan->shared_stage_bytes < 8192u) return false;

    for (uint32_t i = 0u; i < u; ++i) std::memset(d_stripe + static_cast<size_t>(C[p0 + i]) * 64u, 0, 64u);
    scalar_p32_run_pivots(*plan, input_ptrs, off, strip_len, d_stripe, nullptr);

    alignas(64) uint8_t w_last[512];
    if (compact_w) std::memset(w_last, 0, sizeof(w_last));

    if (q > 0u) {
        if (plan->q_chk > 0u && chk_blk > 8u) return false;
        if (!compact_w) {
            const size_t e_padded = static_cast<size_t>(q_blk) * 8u;
            for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
                scalar_p32_eval_res_row(*plan, O[p0 + m_idx], input_ptrs, off, strip_len, d_stripe, false,
                                        shared_stage + static_cast<size_t>(m_idx) * 64u);
            }
            for (size_t z = q; z < e_padded; ++z) std::memset(shared_stage + z * 64u, 0, 64u);
            for (uint32_t bj = 0u; bj < q_blk; ++bj) scalar_transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);
            if (plan->q_chk > 0u) {
                scalar_panel_matvec_impl(ab_buf, shared_stage, plan->Q_bot_panels, chk_blk, q_blk, false);
                for (size_t i = 0u; i < static_cast<size_t>(chk_blk) * 8u; ++i) {
                    if (scalar_or_reduce_64(ab_buf + i * 64u) != 0u) return false;
                }
            }
            if (r_blk > 0u) scalar_panel_matvec_impl(w_buf, shared_stage, plan->Q_top_panels, r_blk, q_blk, false);
        } else {
            uint32_t max_chunk_b = static_cast<uint32_t>(plan->shared_stage_bytes / 512u);
            if (max_chunk_b == 0u) max_chunk_b = 1u;
            if (plan->q_chk > 0u) std::memset(ab_buf, 0, static_cast<size_t>(chk_blk) * 512u);
            alignas(64) uint8_t w8[512];
            for (uint32_t bj0 = 0u; bj0 < q_blk; bj0 += max_chunk_b) {
                const uint32_t chunk_b = (q_blk - bj0 < max_chunk_b) ? (q_blk - bj0) : max_chunk_b;
                const uint32_t m_base = bj0 * 8u;
                const uint32_t m_end = (m_base + chunk_b * 8u < q) ? (m_base + chunk_b * 8u) : q;
                const uint32_t m_cnt = m_end - m_base;
                for (uint32_t ri = 0u; ri < m_cnt; ++ri) {
                    scalar_p32_eval_res_row(*plan, O[p0 + m_base + ri], input_ptrs, off, strip_len, d_stripe, true,
                                            shared_stage + static_cast<size_t>(ri) * 64u);
                }
                for (uint32_t ri = m_cnt; ri < chunk_b * 8u; ++ri) std::memset(shared_stage + static_cast<size_t>(ri) * 64u, 0, 64u);
                for (uint32_t bj = 0u; bj < chunk_b; ++bj) scalar_transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);
                if (plan->q_chk > 0u) {
                    for (uint32_t bi = 0u; bi < chk_blk; ++bi) {
                        scalar_panel_matvec_impl(ab_buf + static_cast<size_t>(bi) * 512u, shared_stage,
                                                 plan->Q_bot_panels + static_cast<size_t>(bi) * q_blk + bj0, 1u, chunk_b, true);
                    }
                }
                for (uint32_t bi = 0u; bi < r_blk; ++bi) {
                    const bool full_blk = (bi * 8u + 8u <= rank_r);
                    const uint32_t b8 = bi * 8u;
                    if (bj0 == 0u) {
                        scalar_panel_matvec_impl(w8, shared_stage,
                                                 plan->Q_top_panels + static_cast<size_t>(bi) * q_blk + bj0, 1u, chunk_b, false);
                    } else {
                        if (full_blk) {
                            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                                std::memcpy(w8 + ri * 64u, d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + ri]]) * 64u, 64u);
                            }
                        } else {
                            std::memcpy(w8, w_last, 512u);
                        }
                        scalar_panel_matvec_impl(w8, shared_stage,
                                                 plan->Q_top_panels + static_cast<size_t>(bi) * q_blk + bj0, 1u, chunk_b, true);
                    }
                    if (full_blk) {
                        for (uint32_t ri = 0u; ri < 8u; ++ri) {
                            std::memcpy(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + ri]]) * 64u, w8 + ri * 64u, 64u);
                        }
                    } else {
                        std::memcpy(w_last, w8, 512u);
                    }
                }
            }
            if (plan->q_chk > 0u) {
                for (size_t i = 0u; i < static_cast<size_t>(chk_blk) * 8u; ++i) {
                    if (scalar_or_reduce_64(ab_buf + i * 64u) != 0u) return false;
                }
            }
        }
    }

    std::memset(shared_stage, 0, static_cast<size_t>(m3_blk) * 512u);
    const uint32_t m = plan->tag_m;
    uint8_t* b0 = shared_stage;
    uint8_t* b1 = shared_stage + static_cast<size_t>(m) * 64u;
    uint8_t* b2 = shared_stage + static_cast<size_t>(2u * m) * 64u;
    const uint8_t* tc = plan->tag_coords;
    if (plan->tag_dim == 2u) {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = C[step];
            const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
            const uint32_t r0 = tc[static_cast<size_t>(c) * 2u + 0u];
            const uint32_t r1 = tc[static_cast<size_t>(c) * 2u + 1u];
            uint32_t r2 = r0 + r1;
            if (r2 >= m) r2 -= m;
            scalar_xor_64(b0 + static_cast<size_t>(r0) * 64u, src);
            scalar_xor_64(b1 + static_cast<size_t>(r1) * 64u, src);
            scalar_xor_64(b2 + static_cast<size_t>(r2) * 64u, src);
        }
    } else {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = C[step];
            const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
            const uint8_t* t3 = tc + static_cast<size_t>(c) * 3u;
            scalar_xor_64(b0 + static_cast<size_t>(t3[0]) * 64u, src);
            scalar_xor_64(b1 + static_cast<size_t>(t3[1]) * 64u, src);
            scalar_xor_64(b2 + static_cast<size_t>(t3[2]) * 64u, src);
        }
    }
    for (uint32_t bj = 0u; bj < m3_blk; ++bj) scalar_transpose_8x64(shared_stage + static_cast<size_t>(bj) * 512u);
    scalar_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, 8u, m3_blk, false);

    if (r_blk > 0u) {
        if (!compact_w) {
            scalar_panel_matvec_impl(ab_buf, w_buf, plan->U_p_panels, 8u, r_blk, true);
        } else {
            uint32_t max_chunk_r = static_cast<uint32_t>(plan->shared_stage_bytes / 512u);
            if (max_chunk_r == 0u) max_chunk_r = 1u;
            for (uint32_t bi0 = 0u; bi0 < r_blk; bi0 += max_chunk_r) {
                const uint32_t chunk_r = (r_blk - bi0 < max_chunk_r) ? (r_blk - bi0) : max_chunk_r;
                for (uint32_t bj = 0u; bj < chunk_r; ++bj) {
                    const uint32_t bi = bi0 + bj;
                    uint8_t* dst = shared_stage + static_cast<size_t>(bj) * 512u;
                    if (bi * 8u + 8u <= rank_r) {
                        for (uint32_t ri = 0u; ri < 8u; ++ri) {
                            std::memcpy(dst + ri * 64u, d_stripe + static_cast<size_t>(C[p0 + piv_cols[bi * 8u + ri]]) * 64u, 64u);
                        }
                    } else {
                        std::memcpy(dst, w_last, 512u);
                    }
                }
                for (uint32_t ui = 0u; ui < 8u; ++ui) {
                    scalar_panel_matvec_impl(ab_buf + static_cast<size_t>(ui) * 512u, shared_stage,
                                             plan->U_p_panels + static_cast<size_t>(ui) * r_blk + bi0, 1u, chunk_r, true);
                }
            }
        }
    }

    for (uint32_t bi = 0u; bi < 8u; ++bi) scalar_transpose_8x64(ab_buf + static_cast<size_t>(bi) * 512u);
    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + 2048u;
    for (uint32_t r = 0u; r < 32u; ++r) {
        scalar_gf64_xor_xt_64(rh_buf + static_cast<size_t>(r) * 64u, if_buf + static_cast<size_t>(r) * 64u);
    }
    if (!scalar_execute_pencil_64(plan->pencil, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    if (!compact_w) {
        if (rank_r > 0u) {
            if (free_f > 0u) {
                for (size_t z = free_f; z < static_cast<size_t>(f_blk) * 8u; ++z) std::memset(if_buf + z * 64u, 0, 64u);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) scalar_transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
                scalar_panel_matvec_impl(w_buf, if_buf, plan->Y_panels, r_blk, f_blk, true);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) scalar_transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
            }
            for (uint32_t bi = 0u; bi < r_blk; ++bi) scalar_transpose_8x64(w_buf + static_cast<size_t>(bi) * 512u);
        }
        for (uint32_t i = 0u; i < rank_r; ++i) {
            std::memcpy(d_stripe + static_cast<size_t>(C[p0 + piv_cols[i]]) * 64u, w_buf + static_cast<size_t>(i) * 64u, 64u);
        }
    } else if (rank_r > 0u) {
        if (free_f > 0u) {
            for (size_t z = free_f; z < static_cast<size_t>(f_blk) * 8u; ++z) std::memset(if_buf + z * 64u, 0, 64u);
            for (uint32_t bj = 0u; bj < f_blk; ++bj) scalar_transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
        }
        alignas(64) uint8_t w8[512];
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            const uint32_t r_base = bi * 8u;
            const uint32_t r_lim = (r_base + 8u <= rank_r) ? 8u : (rank_r - r_base);
            if (r_lim == 8u) {
                for (uint32_t ri = 0u; ri < 8u; ++ri) {
                    std::memcpy(w8 + ri * 64u, d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + ri]]) * 64u, 64u);
                }
            } else {
                std::memcpy(w8, w_last, 512u);
            }
            if (free_f > 0u) scalar_panel_matvec_impl(w8, if_buf, plan->Y_panels + static_cast<size_t>(bi) * f_blk, 1u, f_blk, true);
            scalar_transpose_8x64(w8);
            for (uint32_t ri = 0u; ri < r_lim; ++ri) {
                std::memcpy(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + ri]]) * 64u, w8 + ri * 64u, 64u);
            }
        }
        if (free_f > 0u) {
            for (uint32_t bj = 0u; bj < f_blk; ++bj) scalar_transpose_8x64(if_buf + static_cast<size_t>(bj) * 512u);
        }
    }
    for (uint32_t c = 0u; c < free_f; ++c) {
        std::memcpy(d_stripe + static_cast<size_t>(C[p0 + free_cols[c]]) * 64u, if_buf + static_cast<size_t>(c) * 64u, 64u);
    }

    const uint8_t* zj_lut = nullptr;
    if (plan->num_surv_sys > 0u) {
        const uint8_t* zj_base = d_stripe + static_cast<size_t>(plan->J) * 64u;
        for (uint32_t nib = 0u; nib < 8u; ++nib) {
            uint8_t* lut = shared_stage + static_cast<size_t>(nib) * 1024u;
            std::memset(lut, 0, 64u);
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t bit = uint32_t{1u} << b;
                const uint8_t* eb = zj_base + static_cast<size_t>(31u - (nib * 4u + b)) * 64u;
                for (uint32_t m4 = 0u; m4 < bit; ++m4) {
                    scalar_xor_row_copy(lut + static_cast<size_t>(m4 | bit) * 64u,
                                        lut + static_cast<size_t>(m4) * 64u, eb, 64u);
                }
            }
        }
        zj_lut = shared_stage;
    }
    scalar_p32_run_pivots(*plan, input_ptrs, off, strip_len, d_stripe, zj_lut);
    return true;
}

void scalar_p32_emit_sys_64(const P32EmitSysPlan* plan,
                            const uint8_t* d_stripe,
                            bool borrow,
                            uint8_t* const* pkt_slots,
                            uint8_t* staging_base,
                            size_t stage_stride,
                            size_t off,
                            size_t strip_len,
                            uint8_t* ab_buf) noexcept {
    const uint32_t k = plan->k;
    const uint32_t J = plan->J;
    const uint32_t kb = k / 8u;
    const uint16_t* L = plan->L;
    const uint16_t* P0 = plan->P0;
    const uint8_t* G_blocks = plan->G_blocks;
    const uint64_t* xi_words = plan->xi_words;
    const uint64_t* opt_pqt = plan->opt_pqt_gfni;
    const uint8_t* sys_present = plan->sys_present;
    const uint16_t* out_to_slot = plan->out_to_slot;

    uint8_t* zj_tr = ab_buf;
    uint8_t* tmp8  = ab_buf + 2048u;
    uint8_t* out8  = ab_buf + 2560u;

    std::memcpy(zj_tr, d_stripe + static_cast<size_t>(J) * 64u, 2048u);
    for (uint32_t ub = 0u; ub < 4u; ++ub) scalar_transpose_8x64(zj_tr + static_cast<size_t>(ub) * 512u);

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint8_t pres = sys_present[bj];
        if (pres == 0xFFu) continue;
        const uint32_t base = bj * 8u;
        uint32_t pqt_rows[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t pos = P0[base + j];
            if (opt_pqt == nullptr) pqt_rows[j] = scalar_bitrev32(scalar_p32_raw_qtoe(xi_words, pos));
            uint8_t* dst = tmp8 + static_cast<size_t>(j) * 64u;
            std::memcpy(dst, d_stripe + static_cast<size_t>(L[pos]) * 64u, 64u);
            if (pos >= 8u) scalar_xor_64(dst, d_stripe + static_cast<size_t>(L[pos - 8u]) * 64u);
        }
        scalar_transpose_8x64(tmp8);
        uint64_t pqt_local[4];
        const uint64_t* pqt_ptr = opt_pqt ? (opt_pqt + static_cast<size_t>(bj) * 4u) : pqt_local;
        if (opt_pqt == nullptr) {
            for (uint32_t ub = 0u; ub < 4u; ++ub) {
                const uint32_t sh = ub * 8u;
                pqt_local[ub] =
                    (static_cast<uint64_t>((pqt_rows[0] >> sh) & 0xFFu) << 56u) |
                    (static_cast<uint64_t>((pqt_rows[1] >> sh) & 0xFFu) << 48u) |
                    (static_cast<uint64_t>((pqt_rows[2] >> sh) & 0xFFu) << 40u) |
                    (static_cast<uint64_t>((pqt_rows[3] >> sh) & 0xFFu) << 32u) |
                    (static_cast<uint64_t>((pqt_rows[4] >> sh) & 0xFFu) << 24u) |
                    (static_cast<uint64_t>((pqt_rows[5] >> sh) & 0xFFu) << 16u) |
                    (static_cast<uint64_t>((pqt_rows[6] >> sh) & 0xFFu) <<  8u) |
                     static_cast<uint64_t>((pqt_rows[7] >> sh) & 0xFFu);
            }
        }
        scalar_panel_matvec_impl(tmp8, zj_tr, pqt_ptr, 1u, 4u, true);
        const uint8_t* gb = G_blocks + base;
        const uint64_t g_blk =
            (static_cast<uint64_t>(gb[0]) << 56u) | (static_cast<uint64_t>(gb[1]) << 48u) |
            (static_cast<uint64_t>(gb[2]) << 40u) | (static_cast<uint64_t>(gb[3]) << 32u) |
            (static_cast<uint64_t>(gb[4]) << 24u) | (static_cast<uint64_t>(gb[5]) << 16u) |
            (static_cast<uint64_t>(gb[6]) <<  8u) |  static_cast<uint64_t>(gb[7]);
        scalar_panel_matvec_impl(out8, tmp8, &g_blk, 1u, 1u, false);
        scalar_transpose_8x64(out8);

        for (uint32_t j = 0u; j < 8u; ++j) {
            if (((pres >> j) & 1u) != 0u) continue;
            const uint16_t slot = out_to_slot[base + j];
            uint8_t* dst = borrow ? pkt_slots[slot] : (staging_base + static_cast<size_t>(slot) * stage_stride);
            std::memcpy(dst + off, out8 + static_cast<size_t>(j) * 64u, strip_len);
        }
    }
}

void scalar_gf16_cauchy_accum(uint8_t* const* dst_ptrs,
                              size_t dst_count,
                              const uint8_t* const* src_ptrs,
                              size_t src_count,
                              const uint16_t* coeffs,
                              size_t coeff_stride,
                              size_t off,
                              size_t strip_len,
                              bool zero_dst) noexcept {
    const size_t n = strip_len & ~size_t{1u};
    if (dst_count == 0u || n == 0u) return;
    for (size_t d = 0u; d < dst_count; ++d) {
        uint8_t* dst = dst_ptrs[d] + off;
        if (zero_dst) std::memset(dst, 0, n);
        const uint16_t* crow = coeffs + d * coeff_stride;
        for (size_t s = 0u; s < src_count; ++s) {
            scalar_gf16_mul_add(dst, src_ptrs[s] + off, n, crow[s]);
        }
    }
}

void scalar_gf32_cauchy_accum(uint8_t* const* dst_ptrs,
                              size_t dst_count,
                              const uint8_t* const* src_ptrs,
                              size_t src_count,
                              const uint32_t* coeffs,
                              size_t coeff_stride,
                              size_t off,
                              size_t strip_len,
                              bool zero_dst) noexcept {
    const size_t n = strip_len & ~size_t{3u};
    if (dst_count == 0u || n == 0u) return;
    for (size_t d = 0u; d < dst_count; ++d) {
        uint8_t* dst = dst_ptrs[d] + off;
        if (zero_dst) std::memset(dst, 0, n);
        const uint32_t* crow = coeffs + d * coeff_stride;
        for (size_t s = 0u; s < src_count; ++s) {
            scalar_gf32_mul_add(dst, src_ptrs[s] + off, n, crow[s]);
        }
    }
}

void scalar_b32_dense_accum_64(uint8_t* rhs_a,
                               uint8_t* rhs_b,
                               const uint64_t* tags,
                               const uint8_t* const* ptrs,
                               size_t count,
                               size_t off,
                               size_t strip_len,
                               bool zero_first,
                               bool finalize_xt) noexcept {
    if (zero_first) {
        std::memset(rhs_a, 0, 2048u);
        std::memset(rhs_b, 0, 2048u);
    }
    alignas(64) uint8_t tmp[64];
    for (size_t s = 0u; s < count; ++s) {
        const uint64_t tag = tags[s];
        if (tag == 0u) continue;
        const uint8_t* sp = ptrs[s] + off;
        if (strip_len < 64u) {
            std::memcpy(tmp, sp, strip_len);
            std::memset(tmp + strip_len, 0, 64u - strip_len);
            sp = tmp;
        }
        uint32_t ma = static_cast<uint32_t>(tag);
        while (ma != 0u) {
            const uint32_t r = scalar_ctz64(ma);
            ma &= (ma - 1u);
            scalar_xor_64(rhs_a + static_cast<size_t>(r) * 64u, sp);
        }
        uint32_t mb = static_cast<uint32_t>(tag >> 32u);
        while (mb != 0u) {
            const uint32_t r = scalar_ctz64(mb);
            mb &= (mb - 1u);
            scalar_xor_64(rhs_b + static_cast<size_t>(r) * 64u, sp);
        }
    }
    if (finalize_xt) {
        for (uint32_t r = 0u; r < 32u; ++r) {
            scalar_gf64_xor_xt_64(rhs_a + static_cast<size_t>(r) * 64u,
                                  rhs_b + static_cast<size_t>(r) * 64u);
        }
    }
}

static void scalar_xor_many_rows(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 size_t src_count,
                                 size_t bytes,
                                 bool zero_dst) noexcept {
    if (bytes == 0u) return;
    if (src_count == 0u) {
        if (zero_dst) std::memset(dst, 0, bytes);
        return;
    }
    size_t off = 0u;
    for (; off + 32u <= bytes; off += 32u) {
        uint64_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (!zero_dst) {
            std::memcpy(&a0, dst + off,       8u);
            std::memcpy(&a1, dst + off + 8u,  8u);
            std::memcpy(&a2, dst + off + 16u, 8u);
            std::memcpy(&a3, dst + off + 24u, 8u);
        }
        for (size_t i = 0u; i < src_count; ++i) {
            const uint8_t* s = srcs[i] + off;
            uint64_t v0, v1, v2, v3;
            std::memcpy(&v0, s,       8u);
            std::memcpy(&v1, s + 8u,  8u);
            std::memcpy(&v2, s + 16u, 8u);
            std::memcpy(&v3, s + 24u, 8u);
            a0 ^= v0; a1 ^= v1; a2 ^= v2; a3 ^= v3;
        }
        std::memcpy(dst + off,       &a0, 8u);
        std::memcpy(dst + off + 8u,  &a1, 8u);
        std::memcpy(dst + off + 16u, &a2, 8u);
        std::memcpy(dst + off + 24u, &a3, 8u);
    }
    for (; off + 8u <= bytes; off += 8u) {
        uint64_t a0 = 0u;
        if (!zero_dst) std::memcpy(&a0, dst + off, 8u);
        for (size_t i = 0u; i < src_count; ++i) {
            uint64_t v0;
            std::memcpy(&v0, srcs[i] + off, 8u);
            a0 ^= v0;
        }
        std::memcpy(dst + off, &a0, 8u);
    }
    for (; off < bytes; ++off) {
        uint8_t a0 = zero_dst ? 0u : dst[off];
        for (size_t i = 0u; i < src_count; ++i) a0 ^= srcs[i][off];
        dst[off] = a0;
    }
}

constexpr V2FountainKernelTable kScalarTable = {
    "Scalar",
    &scalar_xor_row,
    &scalar_xor_row_copy,
    &scalar_xor_64,
    &scalar_or_reduce_64,
    &scalar_transpose_8x64,
    &scalar_panel_matvec_64,
    &scalar_panel_matvec_xor_64,
    &scalar_gf64_mul_64,
    &scalar_gf64_xt_64,
    &scalar_gf64_xt_xor_64,
    &scalar_gf64_xor_xt_64,
    &scalar_siphash24_batch,
    &scalar_symbolic_f_and_h,
    &scalar_m4ri_nibble_sweep,
    &scalar_execute_pencil_64,
    &scalar_solve_strip_64,
    &scalar_emit_sparse_64,
    &scalar_gf16_mul_add,
    &scalar_gf16_scale,
    &scalar_gf32_mul_add,
    &scalar_gf32_scale,
    &scalar_siphash24_counter_batch,
    &scalar_sample_pc_support_retry0,
    &scalar_m4ri_rref,
    &scalar_reverse_tag_prop_96,
    &scalar_execute_pencil_64_panels,
    &scalar_p32_symbolic_f_and_h,
    &scalar_p32_encode_strip_64,
    &scalar_p32_solve_strip_64,
    &scalar_p32_emit_sys_64,
    &scalar_gf16_cauchy_accum,
    &scalar_gf32_cauchy_accum,
    &scalar_b32_dense_accum_64,
    &scalar_xor_many_rows,
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_scalar() noexcept {
    return kScalarTable;
}

V2_FOUNTAIN_NOINLINE const V2FountainKernelTable* select_v2_fountain_kernels(uint32_t isa_id) noexcept {
    IsaLevel level = IsaLevel::Scalar;
    if (isa_id == 0xFFFFFFFFu) {
        level = active_isa();
    } else if (isa_id <= 7u) {
        level = static_cast<IsaLevel>(isa_id);
        if (!isa_supported(level)) {
            return nullptr;
        }
    } else {
        return nullptr;
    }

#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && CHEETAH_RATELESS_HAS_X86_SIMD
    if (level == IsaLevel::Avx512Gfni) {
        return &get_v2_fountain_kernels_avx512_gfni();
    }
    if (level == IsaLevel::Avx512) {
        return &get_v2_fountain_kernels_avx512();
    }
    if (level == IsaLevel::Avx2Gfni) {
        return &get_v2_fountain_kernels_avx2_gfni();
    }
    if (level == IsaLevel::Avx2) {
        return &get_v2_fountain_kernels_avx2();
    }
#endif
    return &kScalarTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
