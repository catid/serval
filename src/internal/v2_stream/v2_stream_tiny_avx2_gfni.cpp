// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2+GFNI 64-byte planar GF(2^32) (2-pkt/YMM) & GF(2^64) (4-pkt/YMM) dot-products.
// Strictly AVX2 + GFNI only (0 AVX-512/VAES/COMDAT/.init_array).

#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)

namespace {

constexpr uint8_t gf8_mul_c(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) p ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Bu;
        b = static_cast<uint8_t>(b >> 1u);
    }
    return p;
}

struct AlphaMulTable {
    uint8_t a20[256]{};
    uint8_t a6c[256]{};
};

constexpr AlphaMulTable make_alpha_table() noexcept {
    AlphaMulTable t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.a20[x] = gf8_mul_c(0x20u, static_cast<uint8_t>(x));
        t.a6c[x] = gf8_mul_c(0x6Cu, static_cast<uint8_t>(x));
    }
    return t;
}

static constexpr AlphaMulTable kAlpha = make_alpha_table();

static inline uint16_t avx2_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

static inline uint32_t avx2_gfni_gf32_mul_gamma(uint32_t x) noexcept {
    const uint16_t x0 = static_cast<uint16_t>(x & 0xFFFFu);
    const uint16_t x1 = static_cast<uint16_t>(x >> 16u);
    const uint16_t lo = avx2_gfni_gf16_mul_beta(avx2_gfni_gf16_mul_beta(x1));
    const uint16_t hi = avx2_gfni_gf16_mul_beta(static_cast<uint16_t>(x0 ^ x1));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

struct Tw32Bytes {
    uint8_t k[9];
};

static inline Tw32Bytes avx2_gfni_make_tw32(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = avx2_gfni_gf16_mul_beta(w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);

    const uint8_t a0 = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(w0 >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(bw1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(bw1 >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(ws & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(ws >> 8u);

    return Tw32Bytes{{
        a0, kAlpha.a20[a1], static_cast<uint8_t>(a0 ^ a1),
        b0, kAlpha.a20[b1], static_cast<uint8_t>(b0 ^ b1),
        c0, kAlpha.a20[c1], static_cast<uint8_t>(c0 ^ c1),
    }};
}

static inline __m256i avx2_gfni_bcast2_lanes128(uint8_t b0, uint8_t b1) noexcept {
    const __m128i lo = _mm_set1_epi8(static_cast<char>(b0));
    const __m128i hi = _mm_set1_epi8(static_cast<char>(b1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __m128i avx2_gfni_hxor_2x128(__m256i y) noexcept {
    return _mm_xor_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
}

static inline __m256i avx2_gfni_bcast4_lanes64(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3,
                                               __m256i shuf_rep8) noexcept {
    const uint32_t w = static_cast<uint32_t>(b0) |
                       (static_cast<uint32_t>(b1) << 8u) |
                       (static_cast<uint32_t>(b2) << 16u) |
                       (static_cast<uint32_t>(b3) << 24u);
    const __m256i y0 = _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(static_cast<int>(w)));
    return _mm256_shuffle_epi8(y0, shuf_rep8);
}

static inline uint64_t avx2_gfni_hxor_4x64(__m256i y) noexcept {
    const __m128i x = avx2_gfni_hxor_2x128(y);
    const uint64_t lo = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    const uint64_t hi = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(x, x)));
    return lo ^ hi;
}

static inline void avx2_gfni_gf32_mac_4lanes_ymm(__m256i& y0, __m256i& y1, __m256i& y2, __m256i& y3,
                                                 __m256i v0, __m256i v1, __m256i v2, __m256i v3,
                                                 const Tw32Bytes tw[4],
                                                 __m256i shuf_rep8) noexcept {
    __m256i p0, p1, q0, q1, r0, r1;
    {
        const __m256i c0 = avx2_gfni_bcast4_lanes64(tw[0].k[0], tw[1].k[0], tw[2].k[0], tw[3].k[0], shuf_rep8);
        const __m256i c1 = avx2_gfni_bcast4_lanes64(tw[0].k[1], tw[1].k[1], tw[2].k[1], tw[3].k[1], shuf_rep8);
        const __m256i c2 = avx2_gfni_bcast4_lanes64(tw[0].k[2], tw[1].k[2], tw[2].k[2], tw[3].k[2], shuf_rep8);
        const __m256i m = _mm256_gf2p8mul_epi8(v0, c0);
        p0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v1, c1));
        p1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), c2));
    }
    {
        const __m256i c3 = avx2_gfni_bcast4_lanes64(tw[0].k[3], tw[1].k[3], tw[2].k[3], tw[3].k[3], shuf_rep8);
        const __m256i c4 = avx2_gfni_bcast4_lanes64(tw[0].k[4], tw[1].k[4], tw[2].k[4], tw[3].k[4], shuf_rep8);
        const __m256i c5 = avx2_gfni_bcast4_lanes64(tw[0].k[5], tw[1].k[5], tw[2].k[5], tw[3].k[5], shuf_rep8);
        const __m256i m = _mm256_gf2p8mul_epi8(v2, c3);
        q0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v3, c4));
        q1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), c5));
    }
    {
        const __m256i c6 = avx2_gfni_bcast4_lanes64(tw[0].k[6], tw[1].k[6], tw[2].k[6], tw[3].k[6], shuf_rep8);
        const __m256i c7 = avx2_gfni_bcast4_lanes64(tw[0].k[7], tw[1].k[7], tw[2].k[7], tw[3].k[7], shuf_rep8);
        const __m256i c8 = avx2_gfni_bcast4_lanes64(tw[0].k[8], tw[1].k[8], tw[2].k[8], tw[3].k[8], shuf_rep8);
        const __m256i u0 = _mm256_xor_si256(v0, v2);
        const __m256i u1 = _mm256_xor_si256(v1, v3);
        const __m256i m = _mm256_gf2p8mul_epi8(u0, c6);
        r0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(u1, c7));
        r1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), c8));
    }
    y0 = _mm256_xor_si256(y0, _mm256_xor_si256(p0, q0));
    y1 = _mm256_xor_si256(y1, _mm256_xor_si256(p1, q1));
    y2 = _mm256_xor_si256(y2, _mm256_xor_si256(p0, r0));
    y3 = _mm256_xor_si256(y3, _mm256_xor_si256(p1, r1));
}

}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint32_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }

    const __m256i z = _mm256_setzero_si256();
    __m256i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 2u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const uint8_t* sA = srcs[i];
        const __m256i a_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sA));
        const __m256i a_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sA + 32u));
        __m256i b_lo = z, b_hi = z;
        if (rem > 1u) {
            const uint8_t* sB = srcs[i + 1u];
            b_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sB));
            b_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sB + 32u));
        }

        // 2x2 128-bit transpose: a_lo=[A0,A2], a_hi=[A1,A3], b_lo=[B0,B2], b_hi=[B1,B3].
        const __m256i v0 = _mm256_permute2x128_si256(a_lo, b_lo, 0x20);  // [A0, B0]
        const __m256i v2 = _mm256_permute2x128_si256(a_lo, b_lo, 0x31);  // [A2, B2]
        const __m256i v1 = _mm256_permute2x128_si256(a_hi, b_hi, 0x20);  // [A1, B1]
        const __m256i v3 = _mm256_permute2x128_si256(a_hi, b_hi, 0x31);  // [A3, B3]

        const Tw32Bytes tw0 = avx2_gfni_make_tw32(coeffs[i]);
        const Tw32Bytes tw1 = (rem > 1u) ? avx2_gfni_make_tw32(coeffs[i + 1u]) : Tw32Bytes{};

        {
            const __m256i m = _mm256_gf2p8mul_epi8(v0, avx2_gfni_bcast2_lanes128(tw0.k[0], tw1.k[0]));
            p0 = _mm256_xor_si256(p0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v1, avx2_gfni_bcast2_lanes128(tw0.k[1], tw1.k[1]))));
            p1 = _mm256_xor_si256(p1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), avx2_gfni_bcast2_lanes128(tw0.k[2], tw1.k[2]))));
        }
        {
            const __m256i m = _mm256_gf2p8mul_epi8(v2, avx2_gfni_bcast2_lanes128(tw0.k[3], tw1.k[3]));
            q0 = _mm256_xor_si256(q0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v3, avx2_gfni_bcast2_lanes128(tw0.k[4], tw1.k[4]))));
            q1 = _mm256_xor_si256(q1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), avx2_gfni_bcast2_lanes128(tw0.k[5], tw1.k[5]))));
        }
        {
            const __m256i u0 = _mm256_xor_si256(v0, v2);
            const __m256i u1 = _mm256_xor_si256(v1, v3);
            const __m256i m = _mm256_gf2p8mul_epi8(u0, avx2_gfni_bcast2_lanes128(tw0.k[6], tw1.k[6]));
            r0 = _mm256_xor_si256(r0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(u1, avx2_gfni_bcast2_lanes128(tw0.k[7], tw1.k[7]))));
            r1 = _mm256_xor_si256(r1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), avx2_gfni_bcast2_lanes128(tw0.k[8], tw1.k[8]))));
        }
    }

    const __m128i y0 = avx2_gfni_hxor_2x128(_mm256_xor_si256(p0, q0));
    const __m128i y1 = avx2_gfni_hxor_2x128(_mm256_xor_si256(p1, q1));
    const __m128i y2 = avx2_gfni_hxor_2x128(_mm256_xor_si256(p0, r0));
    const __m128i y3 = avx2_gfni_hxor_2x128(_mm256_xor_si256(p1, r1));

    if (accumulate) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0u)), y0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 16u)), y2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 32u)), y1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 48u)), y3));
    } else {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u), y0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u), y2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u), y1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u), y3);
    }
}

void tiny_dot_gf64_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint64_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }

    const __m256i shuf_rep8 = _mm256_setr_epi32(0x00000000, 0x00000000, 0x08080808, 0x08080808,
                                                0x00000000, 0x00000000, 0x08080808, 0x08080808);
    const __m256i z = _mm256_setzero_si256();
    __m256i P0_0 = z, P0_1 = z, P0_2 = z, P0_3 = z;
    __m256i P1_0 = z, P1_1 = z, P1_2 = z, P1_3 = z;
    __m256i P2_0 = z, P2_1 = z, P2_2 = z, P2_3 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 4u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m256i lo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i]));
        const __m256i hi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + 32u));
        const __m256i lo1 = (rem > 1u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u])) : z;
        const __m256i hi1 = (rem > 1u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u] + 32u)) : z;
        const __m256i lo2 = (rem > 2u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 2u])) : z;
        const __m256i hi2 = (rem > 2u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 2u] + 32u)) : z;
        const __m256i lo3 = (rem > 3u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 3u])) : z;
        const __m256i hi3 = (rem > 3u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 3u] + 32u)) : z;

        // 4x4 64-bit transpose for A0 (lo0..lo3) and A1 (hi0..hi3):
        // Each lo_k = [off0, off8, off16, off24] -> a0=off0, a1=off16, a2=off8, a3=off24.
        const __m256i ua0 = _mm256_unpacklo_epi64(lo0, lo1);
        const __m256i ua1 = _mm256_unpackhi_epi64(lo0, lo1);
        const __m256i ua2 = _mm256_unpacklo_epi64(lo2, lo3);
        const __m256i ua3 = _mm256_unpackhi_epi64(lo2, lo3);
        const __m256i a0 = _mm256_permute2x128_si256(ua0, ua2, 0x20);  // off 0
        const __m256i a1 = _mm256_permute2x128_si256(ua0, ua2, 0x31);  // off 16
        const __m256i a2 = _mm256_permute2x128_si256(ua1, ua3, 0x20);  // off 8
        const __m256i a3 = _mm256_permute2x128_si256(ua1, ua3, 0x31);  // off 24

        const __m256i ub0 = _mm256_unpacklo_epi64(hi0, hi1);
        const __m256i ub1 = _mm256_unpackhi_epi64(hi0, hi1);
        const __m256i ub2 = _mm256_unpacklo_epi64(hi2, hi3);
        const __m256i ub3 = _mm256_unpackhi_epi64(hi2, hi3);
        const __m256i b0 = _mm256_permute2x128_si256(ub0, ub2, 0x20);  // off 32
        const __m256i b1 = _mm256_permute2x128_si256(ub0, ub2, 0x31);  // off 48
        const __m256i b2 = _mm256_permute2x128_si256(ub1, ub3, 0x20);  // off 40
        const __m256i b3 = _mm256_permute2x128_si256(ub1, ub3, 0x31);  // off 56

        Tw32Bytes twA[4]{};
        Tw32Bytes twB[4]{};
        Tw32Bytes twS[4]{};
        const uint32_t lim = (rem < 4u) ? rem : 4u;
        for (uint32_t k = 0u; k < lim; ++k) {
            const uint64_t c = coeffs[i + k];
            const uint32_t c0 = static_cast<uint32_t>(c);
            const uint32_t c1 = static_cast<uint32_t>(c >> 32u);
            twA[k] = avx2_gfni_make_tw32(c0);
            twB[k] = avx2_gfni_make_tw32(avx2_gfni_gf32_mul_gamma(c1));
            twS[k] = avx2_gfni_make_tw32(c0 ^ c1);
        }

        avx2_gfni_gf32_mac_4lanes_ymm(P0_0, P0_1, P0_2, P0_3, a0, a1, a2, a3, twA, shuf_rep8);
        avx2_gfni_gf32_mac_4lanes_ymm(P1_0, P1_1, P1_2, P1_3, b0, b1, b2, b3, twB, shuf_rep8);
        avx2_gfni_gf32_mac_4lanes_ymm(P2_0, P2_1, P2_2, P2_3,
                                      _mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1),
                                      _mm256_xor_si256(a2, b2), _mm256_xor_si256(a3, b3), twS, shuf_rep8);
    }

    uint64_t out_q[8] = {
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_0, P1_0)),  // off 0
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_2, P1_2)),  // off 8
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_1, P1_1)),  // off 16
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_3, P1_3)),  // off 24
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_0, P2_0)),  // off 32
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_2, P2_2)),  // off 40
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_1, P2_1)),  // off 48
        avx2_gfni_hxor_4x64(_mm256_xor_si256(P0_3, P2_3)),  // off 56
    };
    const __m256i r_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out_q));
    const __m256i r_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out_q + 4));
    if (accumulate) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)), r_lo));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u)), r_hi));
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), r_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), r_hi);
    }
}

}  // namespace serval::v2::stream

#endif
