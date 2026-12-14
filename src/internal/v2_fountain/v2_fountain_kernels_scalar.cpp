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

    for (uint32_t i = 0u; i < u; ++i) {
        std::memset(d_stripe + static_cast<size_t>(plan->C[p0 + i]) * 64u, 0, 64u);
    }
    auto run_pivots_scalar = [&]() noexcept {
        if (plan->piv4_cols != nullptr) {
            const uint16_t* p4 = plan->piv4_cols;
            uint32_t step = 0u;
            for (uint32_t run = 0u; run < plan->num_piv_runs; ++run) {
                const uint32_t end_step = step + plan->piv_run_lens[run];
                for (; step < end_step; ++step) {
                    const uint16_t piv_col = plan->C[step];
                    const uint16_t row = plan->O[step];
                    uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
                    scalar_load_rhs_64(input_ptrs, plan->pkt_count, row, off, strip_len, dst);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[0]) * 64u);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[1]) * 64u);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[2]) * 64u);
                    scalar_xor_64(dst, d_stripe + static_cast<size_t>(p4[3]) * 64u);
                    p4 += 4u;
                }
                if (step < p0) {
                    const uint16_t piv_col = plan->C[step];
                    const uint32_t pr = static_cast<uint32_t>(plan->O[step]) - plan->pkt_count;
                    uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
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
            const uint16_t piv_col = plan->C[step];
            const uint16_t row = plan->O[step];
            uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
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
    const uint8_t* tc = plan->tag_coords_3;
    for (uint32_t c = 0u; c < plan->n; ++c) {
        const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
        scalar_xor_64(b0 + static_cast<size_t>(tc[0]) * 64u, src);
        scalar_xor_64(b1 + static_cast<size_t>(tc[1]) * 64u, src);
        scalar_xor_64(b2 + static_cast<size_t>(tc[2]) * 64u, src);
        tc += 3u;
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

    for (uint32_t i = 0u; i < plan->rank_r; ++i) {
        std::memcpy(d_stripe + static_cast<size_t>(plan->C[p0 + plan->piv_cols[i]]) * 64u,
                    w_buf + static_cast<size_t>(i) * 64u, 64u);
    }
    for (uint32_t c = 0u; c < plan->free_f; ++c) {
        std::memcpy(d_stripe + static_cast<size_t>(plan->C[p0 + plan->free_cols[c]]) * 64u,
                    if_buf + static_cast<size_t>(c) * 64u, 64u);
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

uint8_t scalar_gf8_mul_byte(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>((a << 1u) ^ (hi ? 0x1Bu : 0u));
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

uint16_t scalar_gf16_mul_word(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = scalar_gf8_mul_byte(a0, b0);
    const uint8_t p1 = scalar_gf8_mul_byte(a1, b1);
    const uint8_t ps = scalar_gf8_mul_byte(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ scalar_gf8_mul_byte(p1, 0x20u));
    const uint8_t hi = static_cast<uint8_t>(ps ^ p0);
    return static_cast<uint16_t>(lo | (static_cast<uint16_t>(hi) << 8u));
}

uint32_t scalar_gf32_mul_word(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = scalar_gf16_mul_word(a0, b0);
    const uint16_t p1 = scalar_gf16_mul_word(a1, b1);
    const uint16_t ps = scalar_gf16_mul_word(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    const uint16_t lo = static_cast<uint16_t>(p0 ^ scalar_gf16_mul_word(p1, 0x2000u));
    const uint16_t hi = static_cast<uint16_t>(ps ^ p0);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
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
    if (level == IsaLevel::Avx2Gfni) {
        return &get_v2_fountain_kernels_avx2_gfni();
    }
#endif
    return &kScalarTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
