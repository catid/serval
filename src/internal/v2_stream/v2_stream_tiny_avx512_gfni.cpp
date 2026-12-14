// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX-512+GFNI 64-byte planar GF(2^32) (4-pkt/ZMM) & GF(2^64) (8-pkt/ZMM) dot-products.
// Strictly AVX-512F/BW/DQ/VL + GFNI only (0 VBMI/VAES/COMDAT/.init_array).

#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)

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
    uint8_t a20[256]{};  // 0x20 * x in GF(2^8)
    uint8_t a6c[256]{};  // 0x20 * 0x20 * x = 0x6C * x in GF(2^8)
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

static_assert(gf8_mul_c(0x20u, 0x20u) == 0x6Cu);

// Multiply x in GF(2^16) by beta = 0x2000 (= u * 0x20), u^2 + u + 0x20 = 0.
static inline uint16_t avx512_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

// Multiply x in GF(2^32) by gamma = 0x20000000 (= v * beta), v^2 + v + beta = 0.
static inline uint32_t avx512_gfni_gf32_mul_gamma(uint32_t x) noexcept {
    const uint16_t x0 = static_cast<uint16_t>(x & 0xFFFFu);
    const uint16_t x1 = static_cast<uint16_t>(x >> 16u);
    const uint16_t lo = avx512_gfni_gf16_mul_beta(avx512_gfni_gf16_mul_beta(x1));
    const uint16_t hi = avx512_gfni_gf16_mul_beta(static_cast<uint16_t>(x0 ^ x1));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

struct Tw32Bytes {
    uint8_t k[9];
};

static inline Tw32Bytes avx512_gfni_make_tw32(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = avx512_gfni_gf16_mul_beta(w1);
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

static inline __m512i avx512_gfni_zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

// Broadcast 4 lane bytes (b0..b3) into 4x 128-bit lanes of a ZMM (AVX-512F+BW only, 0 VBMI!).
static inline __m512i avx512_gfni_bcast4_lanes128(uint8_t b0,
                                                  uint8_t b1,
                                                  uint8_t b2,
                                                  uint8_t b3,
                                                  __m128i shuf_rep4,
                                                  __m512i perm_lanes) noexcept {
    const uint32_t packed = static_cast<uint32_t>(b0) |
                            (static_cast<uint32_t>(b1) << 8u) |
                            (static_cast<uint32_t>(b2) << 16u) |
                            (static_cast<uint32_t>(b3) << 24u);
    const __m128i d4 = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(packed)), shuf_rep4);
    return _mm512_permutexvar_epi32(perm_lanes, _mm512_castsi128_si512(d4));
}

// Horizontal XOR of 4x 128-bit lanes of ZMM into 128-bit XMM.
static inline __m128i avx512_gfni_hxor_lanes128(__m512i z) noexcept {
    const __m256i lo = _mm512_castsi512_si256(z);
    const __m256i hi = _mm512_extracti64x4_epi64(z, 1);
    const __m256i x = _mm256_xor_si256(lo, hi);
    return _mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
}

// Broadcast 8 lane bytes (b0..b7) into 8x 64-bit lanes of a ZMM (AVX-512F+BW only, 0 VBMI!).
static inline __m512i avx512_gfni_bcast8_lanes64(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3,
                                                 uint8_t b4, uint8_t b5, uint8_t b6, uint8_t b7,
                                                 __m512i shuf_rep8) noexcept {
    const uint64_t q = static_cast<uint64_t>(b0) |
                       (static_cast<uint64_t>(b1) << 8u) |
                       (static_cast<uint64_t>(b2) << 16u) |
                       (static_cast<uint64_t>(b3) << 24u) |
                       (static_cast<uint64_t>(b4) << 32u) |
                       (static_cast<uint64_t>(b5) << 40u) |
                       (static_cast<uint64_t>(b6) << 48u) |
                       (static_cast<uint64_t>(b7) << 56u);
    const __m512i z0 = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(static_cast<long long>(q)));
    return _mm512_shuffle_epi8(z0, shuf_rep8);
}

// Horizontal XOR of 8x 64-bit lanes of ZMM into one uint64_t.
static inline uint64_t avx512_gfni_hxor_lanes64(__m512i z) noexcept {
    const __m128i x = avx512_gfni_hxor_lanes128(z);
    const uint64_t lo = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    const uint64_t hi = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(x, x)));
    return lo ^ hi;
}

static inline void avx512_gfni_gf32_delayed_mac_8lanes(__m512i& p0, __m512i& p1,
                                                       __m512i& q0, __m512i& q1,
                                                       __m512i& r0, __m512i& r1,
                                                       __m512i v0, __m512i v1, __m512i v2, __m512i v3,
                                                       const Tw32Bytes tw[8],
                                                       __m512i shuf_rep8) noexcept {
    {
        const __m512i c0 = avx512_gfni_bcast8_lanes64(tw[0].k[0], tw[1].k[0], tw[2].k[0], tw[3].k[0],
                                                      tw[4].k[0], tw[5].k[0], tw[6].k[0], tw[7].k[0], shuf_rep8);
        const __m512i c1 = avx512_gfni_bcast8_lanes64(tw[0].k[1], tw[1].k[1], tw[2].k[1], tw[3].k[1],
                                                      tw[4].k[1], tw[5].k[1], tw[6].k[1], tw[7].k[1], shuf_rep8);
        const __m512i c2 = avx512_gfni_bcast8_lanes64(tw[0].k[2], tw[1].k[2], tw[2].k[2], tw[3].k[2],
                                                      tw[4].k[2], tw[5].k[2], tw[6].k[2], tw[7].k[2], shuf_rep8);
        const __m512i m = _mm512_gf2p8mul_epi8(v0, c0);
        p0 = avx512_gfni_zmm_xor3(p0, m, _mm512_gf2p8mul_epi8(v1, c1));
        p1 = avx512_gfni_zmm_xor3(p1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), c2));
    }
    {
        const __m512i c3 = avx512_gfni_bcast8_lanes64(tw[0].k[3], tw[1].k[3], tw[2].k[3], tw[3].k[3],
                                                      tw[4].k[3], tw[5].k[3], tw[6].k[3], tw[7].k[3], shuf_rep8);
        const __m512i c4 = avx512_gfni_bcast8_lanes64(tw[0].k[4], tw[1].k[4], tw[2].k[4], tw[3].k[4],
                                                      tw[4].k[4], tw[5].k[4], tw[6].k[4], tw[7].k[4], shuf_rep8);
        const __m512i c5 = avx512_gfni_bcast8_lanes64(tw[0].k[5], tw[1].k[5], tw[2].k[5], tw[3].k[5],
                                                      tw[4].k[5], tw[5].k[5], tw[6].k[5], tw[7].k[5], shuf_rep8);
        const __m512i m = _mm512_gf2p8mul_epi8(v2, c3);
        q0 = avx512_gfni_zmm_xor3(q0, m, _mm512_gf2p8mul_epi8(v3, c4));
        q1 = avx512_gfni_zmm_xor3(q1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), c5));
    }
    {
        const __m512i c6 = avx512_gfni_bcast8_lanes64(tw[0].k[6], tw[1].k[6], tw[2].k[6], tw[3].k[6],
                                                      tw[4].k[6], tw[5].k[6], tw[6].k[6], tw[7].k[6], shuf_rep8);
        const __m512i c7 = avx512_gfni_bcast8_lanes64(tw[0].k[7], tw[1].k[7], tw[2].k[7], tw[3].k[7],
                                                      tw[4].k[7], tw[5].k[7], tw[6].k[7], tw[7].k[7], shuf_rep8);
        const __m512i c8 = avx512_gfni_bcast8_lanes64(tw[0].k[8], tw[1].k[8], tw[2].k[8], tw[3].k[8],
                                                      tw[4].k[8], tw[5].k[8], tw[6].k[8], tw[7].k[8], shuf_rep8);
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i m = _mm512_gf2p8mul_epi8(u0, c6);
        r0 = avx512_gfni_zmm_xor3(r0, m, _mm512_gf2p8mul_epi8(u1, c7));
        r1 = avx512_gfni_zmm_xor3(r1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), c8));
    }
}

}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_avx512_gfni(uint8_t* dst,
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

    const __m128i shuf_rep4 = _mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i perm_lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);

    const __m512i z = _mm512_setzero_si512();
    __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 4u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m512i x0 = _mm512_loadu_si512(srcs[i]);
        const __m512i x1 = (rem > 1u) ? _mm512_loadu_si512(srcs[i + 1u]) : z;
        const __m512i x2 = (rem > 2u) ? _mm512_loadu_si512(srcs[i + 2u]) : z;
        const __m512i x3 = (rem > 3u) ? _mm512_loadu_si512(srcs[i + 3u]) : z;

        // 4x4 128-bit lane transpose: packet layout is [plane0, plane2, plane1, plane3].
        const __m512i t0 = _mm512_shuffle_i64x2(x0, x1, 0x44);
        const __m512i t1 = _mm512_shuffle_i64x2(x0, x1, 0xEE);
        const __m512i t2 = _mm512_shuffle_i64x2(x2, x3, 0x44);
        const __m512i t3 = _mm512_shuffle_i64x2(x2, x3, 0xEE);

        const __m512i v0 = _mm512_shuffle_i64x2(t0, t2, 0x88);  // plane 0 (off 0)
        const __m512i v2 = _mm512_shuffle_i64x2(t0, t2, 0xDD);  // plane 2 (off 16)
        const __m512i v1 = _mm512_shuffle_i64x2(t1, t3, 0x88);  // plane 1 (off 32)
        const __m512i v3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);  // plane 3 (off 48)

        const Tw32Bytes tw0 = avx512_gfni_make_tw32(coeffs[i]);
        const Tw32Bytes tw1 = (rem > 1u) ? avx512_gfni_make_tw32(coeffs[i + 1u]) : Tw32Bytes{};
        const Tw32Bytes tw2 = (rem > 2u) ? avx512_gfni_make_tw32(coeffs[i + 2u]) : Tw32Bytes{};
        const Tw32Bytes tw3 = (rem > 3u) ? avx512_gfni_make_tw32(coeffs[i + 3u]) : Tw32Bytes{};

        {
            const __m512i c0 = avx512_gfni_bcast4_lanes128(tw0.k[0], tw1.k[0], tw2.k[0], tw3.k[0], shuf_rep4, perm_lanes);
            const __m512i c1 = avx512_gfni_bcast4_lanes128(tw0.k[1], tw1.k[1], tw2.k[1], tw3.k[1], shuf_rep4, perm_lanes);
            const __m512i c2 = avx512_gfni_bcast4_lanes128(tw0.k[2], tw1.k[2], tw2.k[2], tw3.k[2], shuf_rep4, perm_lanes);
            const __m512i m = _mm512_gf2p8mul_epi8(v0, c0);
            p0 = avx512_gfni_zmm_xor3(p0, m, _mm512_gf2p8mul_epi8(v1, c1));
            p1 = avx512_gfni_zmm_xor3(p1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), c2));
        }
        {
            const __m512i c3 = avx512_gfni_bcast4_lanes128(tw0.k[3], tw1.k[3], tw2.k[3], tw3.k[3], shuf_rep4, perm_lanes);
            const __m512i c4 = avx512_gfni_bcast4_lanes128(tw0.k[4], tw1.k[4], tw2.k[4], tw3.k[4], shuf_rep4, perm_lanes);
            const __m512i c5 = avx512_gfni_bcast4_lanes128(tw0.k[5], tw1.k[5], tw2.k[5], tw3.k[5], shuf_rep4, perm_lanes);
            const __m512i m = _mm512_gf2p8mul_epi8(v2, c3);
            q0 = avx512_gfni_zmm_xor3(q0, m, _mm512_gf2p8mul_epi8(v3, c4));
            q1 = avx512_gfni_zmm_xor3(q1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), c5));
        }
        {
            const __m512i c6 = avx512_gfni_bcast4_lanes128(tw0.k[6], tw1.k[6], tw2.k[6], tw3.k[6], shuf_rep4, perm_lanes);
            const __m512i c7 = avx512_gfni_bcast4_lanes128(tw0.k[7], tw1.k[7], tw2.k[7], tw3.k[7], shuf_rep4, perm_lanes);
            const __m512i c8 = avx512_gfni_bcast4_lanes128(tw0.k[8], tw1.k[8], tw2.k[8], tw3.k[8], shuf_rep4, perm_lanes);
            const __m512i u0 = _mm512_xor_si512(v0, v2);
            const __m512i u1 = _mm512_xor_si512(v1, v3);
            const __m512i m = _mm512_gf2p8mul_epi8(u0, c6);
            r0 = avx512_gfni_zmm_xor3(r0, m, _mm512_gf2p8mul_epi8(u1, c7));
            r1 = avx512_gfni_zmm_xor3(r1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), c8));
        }
    }

    const __m128i y0 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p0, q0));  // off 0
    const __m128i y1 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p1, q1));  // off 32
    const __m128i y2 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p0, r0));  // off 16
    const __m128i y3 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p1, r1));  // off 48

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

void tiny_dot_gf64_64b_avx512_gfni(uint8_t* dst,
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

    const __m512i shuf_rep8 = _mm512_set4_epi32(0x08080808, 0x08080808, 0x00000000, 0x00000000);
    const __m512i z = _mm512_setzero_si512();

    // 3 delayed-Karatsuba GF(2^32) accumulators: P0 (c0*A0), P1 (gamma*c1*A1), P2 ((c0^c1)*(A0^A1)).
    __m512i p0_p0 = z, p0_p1 = z, p0_q0 = z, p0_q1 = z, p0_r0 = z, p0_r1 = z;
    __m512i p1_p0 = z, p1_p1 = z, p1_q0 = z, p1_q1 = z, p1_r0 = z, p1_r1 = z;
    __m512i p2_p0 = z, p2_p1 = z, p2_q0 = z, p2_q1 = z, p2_r0 = z, p2_r1 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 8u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m512i x0 = _mm512_loadu_si512(srcs[i]);
        const __m512i x1 = (rem > 1u) ? _mm512_loadu_si512(srcs[i + 1u]) : z;
        const __m512i x2 = (rem > 2u) ? _mm512_loadu_si512(srcs[i + 2u]) : z;
        const __m512i x3 = (rem > 3u) ? _mm512_loadu_si512(srcs[i + 3u]) : z;
        const __m512i x4 = (rem > 4u) ? _mm512_loadu_si512(srcs[i + 4u]) : z;
        const __m512i x5 = (rem > 5u) ? _mm512_loadu_si512(srcs[i + 5u]) : z;
        const __m512i x6 = (rem > 6u) ? _mm512_loadu_si512(srcs[i + 6u]) : z;
        const __m512i x7 = (rem > 7u) ? _mm512_loadu_si512(srcs[i + 7u]) : z;

        // 8x8 64-bit transpose into 8 planes:
        // A0 = [off0, off16, off8, off24], A1 = [off32, off48, off40, off56].
        const __m512i u0 = _mm512_unpacklo_epi64(x0, x1);
        const __m512i u1 = _mm512_unpackhi_epi64(x0, x1);
        const __m512i u2 = _mm512_unpacklo_epi64(x2, x3);
        const __m512i u3 = _mm512_unpackhi_epi64(x2, x3);
        const __m512i u4 = _mm512_unpacklo_epi64(x4, x5);
        const __m512i u5 = _mm512_unpackhi_epi64(x4, x5);
        const __m512i u6 = _mm512_unpacklo_epi64(x6, x7);
        const __m512i u7 = _mm512_unpackhi_epi64(x6, x7);

        const __m512i t0 = _mm512_shuffle_i64x2(u0, u2, 0x44);
        const __m512i t1 = _mm512_shuffle_i64x2(u1, u3, 0x44);
        const __m512i t2 = _mm512_shuffle_i64x2(u0, u2, 0xEE);
        const __m512i t3 = _mm512_shuffle_i64x2(u1, u3, 0xEE);
        const __m512i t4 = _mm512_shuffle_i64x2(u4, u6, 0x44);
        const __m512i t5 = _mm512_shuffle_i64x2(u5, u7, 0x44);
        const __m512i t6 = _mm512_shuffle_i64x2(u4, u6, 0xEE);
        const __m512i t7 = _mm512_shuffle_i64x2(u5, u7, 0xEE);

        const __m512i a0 = _mm512_shuffle_i64x2(t0, t4, 0x88);  // off 0
        const __m512i a1 = _mm512_shuffle_i64x2(t0, t4, 0xDD);  // off 16
        const __m512i a2 = _mm512_shuffle_i64x2(t1, t5, 0x88);  // off 8
        const __m512i a3 = _mm512_shuffle_i64x2(t1, t5, 0xDD);  // off 24
        const __m512i b0 = _mm512_shuffle_i64x2(t2, t6, 0x88);  // off 32
        const __m512i b1 = _mm512_shuffle_i64x2(t2, t6, 0xDD);  // off 48
        const __m512i b2 = _mm512_shuffle_i64x2(t3, t7, 0x88);  // off 40
        const __m512i b3 = _mm512_shuffle_i64x2(t3, t7, 0xDD);  // off 56

        Tw32Bytes twA[8]{};
        Tw32Bytes twB[8]{};
        Tw32Bytes twS[8]{};
        const uint32_t lim = (rem < 8u) ? rem : 8u;
        for (uint32_t k = 0u; k < lim; ++k) {
            const uint64_t c = coeffs[i + k];
            const uint32_t c0 = static_cast<uint32_t>(c);
            const uint32_t c1 = static_cast<uint32_t>(c >> 32u);
            twA[k] = avx512_gfni_make_tw32(c0);
            twB[k] = avx512_gfni_make_tw32(avx512_gfni_gf32_mul_gamma(c1));
            twS[k] = avx512_gfni_make_tw32(c0 ^ c1);
        }

        avx512_gfni_gf32_delayed_mac_8lanes(p0_p0, p0_p1, p0_q0, p0_q1, p0_r0, p0_r1, a0, a1, a2, a3, twA, shuf_rep8);
        avx512_gfni_gf32_delayed_mac_8lanes(p1_p0, p1_p1, p1_q0, p1_q1, p1_r0, p1_r1, b0, b1, b2, b3, twB, shuf_rep8);
        avx512_gfni_gf32_delayed_mac_8lanes(p2_p0, p2_p1, p2_q0, p2_q1, p2_r0, p2_r1,
                                            _mm512_xor_si512(a0, b0), _mm512_xor_si512(a1, b1),
                                            _mm512_xor_si512(a2, b2), _mm512_xor_si512(a3, b3), twS, shuf_rep8);
    }

    const __m512i P0_0 = _mm512_xor_si512(p0_p0, p0_q0);
    const __m512i P0_1 = _mm512_xor_si512(p0_p1, p0_q1);
    const __m512i P0_2 = _mm512_xor_si512(p0_p0, p0_r0);
    const __m512i P0_3 = _mm512_xor_si512(p0_p1, p0_r1);

    const __m512i P1_0 = _mm512_xor_si512(p1_p0, p1_q0);
    const __m512i P1_1 = _mm512_xor_si512(p1_p1, p1_q1);
    const __m512i P1_2 = _mm512_xor_si512(p1_p0, p1_r0);
    const __m512i P1_3 = _mm512_xor_si512(p1_p1, p1_r1);

    const __m512i P2_0 = _mm512_xor_si512(p2_p0, p2_q0);
    const __m512i P2_1 = _mm512_xor_si512(p2_p1, p2_q1);
    const __m512i P2_2 = _mm512_xor_si512(p2_p0, p2_r0);
    const __m512i P2_3 = _mm512_xor_si512(p2_p1, p2_r1);

    uint64_t out_q[8] = {
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_0, P1_0)),  // off 0  (A0 plane 0)
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_2, P1_2)),  // off 8  (A0 plane 2)
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_1, P1_1)),  // off 16 (A0 plane 1)
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_3, P1_3)),  // off 24 (A0 plane 3)
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_0, P2_0)),  // off 32 (A1 plane 0)
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_2, P2_2)),  // off 40 (A1 plane 2)
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_1, P2_1)),  // off 48 (A1 plane 1)
        avx512_gfni_hxor_lanes64(_mm512_xor_si512(P0_3, P2_3)),  // off 56 (A1 plane 3)
    };
    const __m512i res = _mm512_loadu_si512(out_q);
    if (accumulate) {
        _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_loadu_si512(dst), res));
    } else {
        _mm512_storeu_si512(dst, res);
    }
}

}  // namespace serval::v2::stream

#endif
