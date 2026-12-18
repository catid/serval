#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#include "internal/v2_stream/uep_stream.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace serval_uep_eval {

inline constexpr size_t kMaxDecCols = 64u;
inline constexpr size_t kMaxDecRows = 20u;
inline constexpr size_t kMaxPktStride = 1216u;

struct Gf256Simd {
    uint8_t exp_tbl[512]{};
    uint16_t log_tbl[256]{};
    uint8_t inv_tbl[256]{};
    alignas(16) uint8_t mul_lo[256][16]{};
    alignas(16) uint8_t mul_hi[256][16]{};

    Gf256Simd() noexcept {
        uint32_t x = 1u;
        for (uint32_t i = 0u; i < 255u; ++i) {
            exp_tbl[i] = static_cast<uint8_t>(x);
            exp_tbl[i + 255u] = static_cast<uint8_t>(x);
            log_tbl[x] = static_cast<uint16_t>(i);
            x <<= 1u;
            if ((x & 0x100u) != 0u) x ^= 0x11Du;
        }
        log_tbl[0] = 511u;
        exp_tbl[510] = 1u;
        exp_tbl[511] = 0u;
        inv_tbl[0] = 0u;
        inv_tbl[1] = 1u;
        for (uint32_t a = 2u; a < 256u; ++a) {
            inv_tbl[a] = exp_tbl[255u - log_tbl[a]];
        }
        for (uint32_t c = 0u; c < 256u; ++c) {
            for (uint32_t v = 0u; v < 16u; ++v) {
                mul_lo[c][v] = mul(static_cast<uint8_t>(c), static_cast<uint8_t>(v));
                mul_hi[c][v] = mul(static_cast<uint8_t>(c), static_cast<uint8_t>(v << 4u));
            }
        }
    }

    uint8_t mul(uint8_t a, uint8_t b) const noexcept {
        if (a == 0u || b == 0u) return 0u;
        return exp_tbl[log_tbl[a] + log_tbl[b]];
    }

    uint8_t raw_cauchy(uint8_t x, uint8_t y) const noexcept {
        return inv_tbl[static_cast<uint8_t>(x ^ y)];
    }

    void xor_buf(uint8_t* dst, const uint8_t* src, size_t n) const noexcept {
        size_t i = 0u;
#if defined(__AVX2__)
        for (; i + 32u <= n; i += 32u) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, s));
        }
#endif
        for (; i < n; ++i) dst[i] ^= src[i];
    }

    void mul_add(uint8_t* dst, const uint8_t* src, uint8_t c, size_t n) const noexcept {
        if (c == 0u || n == 0u) return;
        if (c == 1u) {
            xor_buf(dst, src, n);
            return;
        }
        size_t i = 0u;
#if defined(__AVX2__)
        const __m128i lo128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_lo[c]));
        const __m128i hi128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_hi[c]));
        const __m256i t_lo = _mm256_broadcastsi128_si256(lo128);
        const __m256i t_hi = _mm256_broadcastsi128_si256(hi128);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i p_lo = _mm256_shuffle_epi8(t_lo, _mm256_and_si256(v, mask0f));
            const __m256i p_hi = _mm256_shuffle_epi8(t_hi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d, _mm256_xor_si256(p_lo, p_hi)));
        }
#endif
        const uint32_t lg = log_tbl[c];
        for (; i < n; ++i) {
            const uint8_t sv = src[i];
            if (sv != 0u) dst[i] ^= exp_tbl[lg + log_tbl[sv]];
        }
    }

    void scale(uint8_t* dst, uint8_t c, size_t n) const noexcept {
        if (n == 0u || c == 1u) return;
        if (c == 0u) {
            std::memset(dst, 0, n);
            return;
        }
        size_t i = 0u;
#if defined(__AVX2__)
        const __m128i lo128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_lo[c]));
        const __m128i hi128 = _mm_load_si128(reinterpret_cast<const __m128i*>(mul_hi[c]));
        const __m256i t_lo = _mm256_broadcastsi128_si256(lo128);
        const __m256i t_hi = _mm256_broadcastsi128_si256(hi128);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i p_lo = _mm256_shuffle_epi8(t_lo, _mm256_and_si256(v, mask0f));
            const __m256i p_hi = _mm256_shuffle_epi8(t_hi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(p_lo, p_hi));
        }
#endif
        const uint32_t lg = log_tbl[c];
        for (; i < n; ++i) {
            const uint8_t sv = dst[i];
            if (sv != 0u) dst[i] = exp_tbl[lg + log_tbl[sv]];
        }
    }
};

struct CohortProblem {
    uint32_t n_cols = 24u;
    uint32_t n_h = 6u;
    uint32_t n_rep = 6u;
    uint32_t n_early_h_rep = 0u;
    bool unsealed_mid = false;
    bool use_m1_matrix = false;
    std::array<uint16_t, kMaxDecCols> pkt_len{};
    std::array<bool, kMaxDecCols> is_lost{};
    std::array<uint8_t, kMaxDecRows> rep_x{};
    std::array<uint32_t, kMaxDecRows> rep_cov_cols{};
    std::array<uint16_t, kMaxDecRows> rep_active_b{};
    std::vector<uint8_t> src_truth;
    std::vector<uint8_t> rep_wire;
};

inline uint8_t prob_coeff_shared(const Gf256Simd& gf, const CohortProblem& p, uint32_t r, uint32_t c) noexcept {
    if (p.use_m1_matrix) {
        return serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(r % 15u, c);
    }
    return gf.raw_cauchy(p.rep_x[r], static_cast<uint8_t>(c));
}

struct DecArena {
    alignas(64) uint8_t piv_rhs[kMaxDecRows][kMaxPktStride]{};
    alignas(64) uint8_t stage1_rhs[kMaxDecRows][kMaxPktStride]{};
    alignas(64) uint8_t work_rhs[kMaxPktStride]{};
    alignas(64) uint8_t out_slots[kMaxDecCols][kMaxPktStride]{};
    alignas(64) uint8_t kry_rhs[kMaxDecRows][kMaxDecRows][kMaxPktStride]{};
    uint8_t coeffs[kMaxDecRows][kMaxDecCols]{};
    uint8_t kry_mat[kMaxDecRows + 1u][kMaxDecRows * kMaxDecRows]{};
    uint8_t kry_elim[kMaxDecRows + 1u][kMaxDecRows * kMaxDecRows + kMaxDecRows + 1u]{};
    uint8_t r0_xform[kMaxDecRows][kMaxDecRows]{};
    uint16_t row_b[kMaxDecRows]{};
    uint32_t row_ptr[kMaxDecRows]{};
    uint32_t unk_cols[kMaxDecCols]{};
    int32_t col_to_row[kMaxDecCols]{};
    uint64_t early_h_recovered_events = 0u;
    uint64_t schur_borrow_events = 0u;
    uint64_t non_cauchy_fallback_events = 0u;
};

bool solve_d2_virtual_perm_rref_control_b(const CohortProblem& p, DecArena& a) noexcept;

}  // namespace serval_uep_eval
