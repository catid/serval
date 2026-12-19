// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2+GFNI v2_stream UEP compute leaves:
//   - Retimed 2-Vec (64 B) SR4 & 1-Vec (32 B) SR6 self-reciprocal RS parity kernels
//     (Correspondence with Jeff Reid <jeffareid@jeffareid.net>)
//   - Strided planar GF(2^32) 1-Dst UEP dot-product kernel
// Strictly AVX2 + GFNI only (0 AVX-512/EVEX/COMDAT/.init_array/YMM spills).

#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)

namespace {

consteval uint8_t gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) p ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b = static_cast<uint8_t>(b >> 1u);
    }
    return p;
}

consteval uint64_t gf8_mul_mat_ce(uint8_t c) noexcept {
    uint8_t cols[8]{};
    for (int k = 0; k < 8; ++k) {
        cols[k] = gf8_mul_ce(c, static_cast<uint8_t>(1u << k));
    }
    uint64_t mat = 0u;
    for (int r = 0; r < 8; ++r) {
        uint8_t row = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((cols[i] >> r) & 1u) != 0u) row = static_cast<uint8_t>(row | (1u << i));
        }
        mat |= static_cast<uint64_t>(row) << (8 * (7 - r));
    }
    return mat;
}

struct AlphaTables {
    uint64_t mul_mat[256]{};
    uint8_t a20[256]{};
    uint8_t a6c[256]{};
};

consteval AlphaTables make_alpha_tables_ce() noexcept {
    AlphaTables t{};
    const uint8_t alpha2 = gf8_mul_ce(0x20u, 0x20u);
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t b = static_cast<uint8_t>(c);
        t.mul_mat[c] = gf8_mul_mat_ce(b);
        t.a20[c] = gf8_mul_ce(b, 0x20u);
        t.a6c[c] = gf8_mul_ce(b, alpha2);
    }
    return t;
}

static_assert(gf8_mul_ce(0x20u, 0x20u) == 0x74u);

static constexpr AlphaTables kAlpha = make_alpha_tables_ce();

static CHEETAH_FORCE_INLINE __m128i bcast_mat128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kAlpha.mul_mat[c]));
}

static CHEETAH_FORCE_INLINE __m256i bcast_mat256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kAlpha.mul_mat[c]));
}

static CHEETAH_FORCE_INLINE __m128i gfmul128(__m128i a, __m128i m) noexcept {
    return _mm_gf2p8affine_epi64_epi8(a, m, 0);
}

static CHEETAH_FORCE_INLINE __m256i gfmul256(__m256i a, __m256i m) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(a, m, 0);
}

static inline uint8_t avx2_gfni_gf8_mul_rt(uint8_t a, uint8_t b) noexcept {
    const __m128i va = _mm_cvtsi32_si128(static_cast<int>(a));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(gfmul128(va, bcast_mat128(b))));
}

static inline uint16_t avx2_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

struct Tw32Entry {
    uint8_t k[9]{};
};

static inline Tw32Entry avx2_gfni_make_tw32(uint32_t w) noexcept {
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

    Tw32Entry e{};
    e.k[0] = a0;
    e.k[1] = kAlpha.a20[a1];
    e.k[2] = static_cast<uint8_t>(a0 ^ a1);
    e.k[3] = b0;
    e.k[4] = kAlpha.a20[b1];
    e.k[5] = static_cast<uint8_t>(b0 ^ b1);
    e.k[6] = c0;
    e.k[7] = kAlpha.a20[c1];
    e.k[8] = static_cast<uint8_t>(c0 ^ c1);
    return e;
}

}  // namespace

namespace serval::v2::stream {

// Self-reciprocal polynomial constant-sharing & loop-inverted register-resident parity leaves:
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>
void stream_uep_sr4_gf8_avx2_gfni(uint8_t* sr_cache, size_t slot_stride,
                                  const uint8_t* const* srcs, uint32_t cnt,
                                  size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    uint8_t* const p0 = sr_cache + 0u * slot_stride;
    uint8_t* const p1 = sr_cache + 1u * slot_stride;
    uint8_t* const p2 = sr_cache + 2u * slot_stride;
    uint8_t* const p3 = sr_cache + 3u * slot_stride;
    if (cnt == 0u) {
        std::memset(p0, 0, coded_bytes);
        std::memset(p1, 0, coded_bytes);
        std::memset(p2, 0, coded_bytes);
        std::memset(p3, 0, coded_bytes);
        return;
    }

    const __m256i m38_256 = bcast_mat256(0x38u);
    const __m256i mCF_256 = bcast_mat256(0xCFu);
    size_t off = 0u;

    // 64 B paired-YMM schedule (<= 13/16 YMMs live -> 0 spills!)
    for (; off + 64u <= coded_bytes; off += 64u) {
        const __m256i z = _mm256_setzero_si256();
        __m256i r0a = z, r1a = z, r2a = z, r3a = z;
        __m256i r0b = z, r1b = z, r2b = z, r3b = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t* const sp = srcs[t] + off;
            {
                const __m256i fa = _mm256_xor_si256(r3a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                const __m256i aa = gfmul256(fa, m38_256);
                const __m256i ba = gfmul256(fa, mCF_256);
                r3a = _mm256_xor_si256(r2a, aa);
                r2a = _mm256_xor_si256(r1a, ba);
                r1a = _mm256_xor_si256(r0a, aa);
                r0a = fa;
            }
            {
                const __m256i fb = _mm256_xor_si256(r3b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
                const __m256i ab = gfmul256(fb, m38_256);
                const __m256i bb = gfmul256(fb, mCF_256);
                r3b = _mm256_xor_si256(r2b, ab);
                r2b = _mm256_xor_si256(r1b, bb);
                r1b = _mm256_xor_si256(r0b, ab);
                r0b = fb;
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), r0a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off + 32u), r0b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), r1a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off + 32u), r1b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), r2a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off + 32u), r2b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), r3a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off + 32u), r3b);
    }

    if (off + 32u <= coded_bytes) {
        const __m256i z = _mm256_setzero_si256();
        __m256i r0 = z, r1 = z, r2 = z, r3 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m256i f = _mm256_xor_si256(r3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[t] + off)));
            const __m256i a = gfmul256(f, m38_256);
            const __m256i b = gfmul256(f, mCF_256);
            r3 = _mm256_xor_si256(r2, a);
            r2 = _mm256_xor_si256(r1, b);
            r1 = _mm256_xor_si256(r0, a);
            r0 = f;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), r3);
        off += 32u;
    }

    if (off + 16u <= coded_bytes) {
        const __m128i m38_128 = bcast_mat128(0x38u);
        const __m128i mCF_128 = bcast_mat128(0xCFu);
        const __m128i z = _mm_setzero_si128();
        __m128i r0 = z, r1 = z, r2 = z, r3 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m128i f = _mm_xor_si128(r3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[t] + off)));
            const __m128i a = gfmul128(f, m38_128);
            const __m128i b = gfmul128(f, mCF_128);
            r3 = _mm_xor_si128(r2, a);
            r2 = _mm_xor_si128(r1, b);
            r1 = _mm_xor_si128(r0, a);
            r0 = f;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + off), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + off), r1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + off), r2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + off), r3);
        off += 16u;
    }

    for (; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r3 ^ srcs[t][off]);
            const uint8_t a = avx2_gfni_gf8_mul_rt(f, 0x38u);
            const uint8_t b = avx2_gfni_gf8_mul_rt(f, 0xCFu);
            r3 = static_cast<uint8_t>(r2 ^ a);
            r2 = static_cast<uint8_t>(r1 ^ b);
            r1 = static_cast<uint8_t>(r0 ^ a);
            r0 = f;
        }
        p0[off] = r0;
        p1[off] = r1;
        p2[off] = r2;
        p3[off] = r3;
    }
}

void stream_uep_sr6_gf8_avx2_gfni(uint8_t* sr_cache, size_t slot_stride,
                                  const uint8_t* const* srcs, uint32_t cnt,
                                  size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    uint8_t* const p0 = sr_cache + 0u * slot_stride;
    uint8_t* const p1 = sr_cache + 1u * slot_stride;
    uint8_t* const p2 = sr_cache + 2u * slot_stride;
    uint8_t* const p3 = sr_cache + 3u * slot_stride;
    uint8_t* const p4 = sr_cache + 4u * slot_stride;
    uint8_t* const p5 = sr_cache + 5u * slot_stride;
    if (cnt == 0u) {
        std::memset(p0, 0, coded_bytes);
        std::memset(p1, 0, coded_bytes);
        std::memset(p2, 0, coded_bytes);
        std::memset(p3, 0, coded_bytes);
        std::memset(p4, 0, coded_bytes);
        std::memset(p5, 0, coded_bytes);
        return;
    }

    const __m256i m25_256 = bcast_mat256(0x25u);
    const __m256i m6C_256 = bcast_mat256(0x6Cu);
    const __m256i m8E_256 = bcast_mat256(0x8Eu);
    size_t off = 0u;

    // 32 B YMM schedule (<= 13/16 YMMs live -> 0 spills!)
    for (; off + 32u <= coded_bytes; off += 32u) {
        const __m256i z = _mm256_setzero_si256();
        __m256i r0 = z, r1 = z, r2 = z, r3 = z, r4 = z, r5 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m256i f = _mm256_xor_si256(r5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[t] + off)));
            const __m256i a = gfmul256(f, m25_256);
            const __m256i b = gfmul256(f, m6C_256);
            const __m256i c = gfmul256(f, m8E_256);
            r5 = _mm256_xor_si256(r4, a);
            r4 = _mm256_xor_si256(r3, b);
            r3 = _mm256_xor_si256(r2, c);
            r2 = _mm256_xor_si256(r1, b);
            r1 = _mm256_xor_si256(r0, a);
            r0 = f;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), r3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + off), r4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + off), r5);
    }

    if (off + 16u <= coded_bytes) {
        const __m128i m25_128 = bcast_mat128(0x25u);
        const __m128i m6C_128 = bcast_mat128(0x6Cu);
        const __m128i m8E_128 = bcast_mat128(0x8Eu);
        const __m128i z = _mm_setzero_si128();
        __m128i r0 = z, r1 = z, r2 = z, r3 = z, r4 = z, r5 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m128i f = _mm_xor_si128(r5, _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[t] + off)));
            const __m128i a = gfmul128(f, m25_128);
            const __m128i b = gfmul128(f, m6C_128);
            const __m128i c = gfmul128(f, m8E_128);
            r5 = _mm_xor_si128(r4, a);
            r4 = _mm_xor_si128(r3, b);
            r3 = _mm_xor_si128(r2, c);
            r2 = _mm_xor_si128(r1, b);
            r1 = _mm_xor_si128(r0, a);
            r0 = f;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + off), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + off), r1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + off), r2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + off), r3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p4 + off), r4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p5 + off), r5);
        off += 16u;
    }

    for (; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, r4 = 0u, r5 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r5 ^ srcs[t][off]);
            const uint8_t a = avx2_gfni_gf8_mul_rt(f, 0x25u);
            const uint8_t b = avx2_gfni_gf8_mul_rt(f, 0x6Cu);
            const uint8_t c = avx2_gfni_gf8_mul_rt(f, 0x8Eu);
            r5 = static_cast<uint8_t>(r4 ^ a);
            r4 = static_cast<uint8_t>(r3 ^ b);
            r3 = static_cast<uint8_t>(r2 ^ c);
            r2 = static_cast<uint8_t>(r1 ^ b);
            r1 = static_cast<uint8_t>(r0 ^ a);
            r0 = f;
        }
        p0[off] = r0;
        p1[off] = r1;
        p2[off] = r2;
        p3[off] = r3;
        p4[off] = r4;
        p5[off] = r5;
    }
}

void stream_uep_dot_gf32_1dst_avx2_gfni(uint8_t* dst,
                                        const uint8_t* const* srcs,
                                        const uint32_t* coeffs,
                                        uint32_t cnt,
                                        size_t plane_stride,
                                        size_t q_simd,
                                        bool accumulate) noexcept {
    if (q_simd == 0u) return;
    const size_t ps = plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, q_simd);
            std::memset(dst + ps, 0, q_simd);
            std::memset(dst + ps2, 0, q_simd);
            std::memset(dst + ps3, 0, q_simd);
        }
        return;
    }

    if (cnt > 1u) {
        bool has_dst_alias = false;
        uint32_t dst_c = accumulate ? 1u : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (srcs[i] == dst) {
                has_dst_alias = true;
                dst_c ^= coeffs[i];
            }
        }
        if (has_dst_alias) {
            if (dst_c == 0u) {
                accumulate = false;
            } else {
                if (dst_c != 1u) {
                    const uint8_t* self_src = dst;
                    stream_uep_dot_gf32_1dst_avx2_gfni(dst, &self_src, &dst_c, 1u, plane_stride, q_simd, false);
                }
                accumulate = true;
            }
        }
    }

    const bool skip_dst = (cnt > 1u);
    Tw32Entry tw_buf[32];
    uint32_t chunk_c[32];
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = (skip_dst && srcs[base + i] == dst) ? 0u : coeffs[base + i];
            chunk_c[i] = c;
            if (c != 0u) tw_buf[i] = avx2_gfni_make_tw32(c);
        }

        size_t off = 0u;
        for (; off + 32u <= q_simd; off += 32u) {
            const __m256i z = _mm256_setzero_si256();
            __m256i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + ps));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + ps2));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + ps3));
                {
                    const __m256i m = gfmul256(v0, bcast_mat256(static_cast<uint8_t>(tw.k[0])));
                    p0 = _mm256_xor_si256(p0, _mm256_xor_si256(m, gfmul256(v1, bcast_mat256(static_cast<uint8_t>(tw.k[1])))));
                    p1 = _mm256_xor_si256(p1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_mat256(static_cast<uint8_t>(tw.k[2])))));
                }
                {
                    const __m256i m = gfmul256(v2, bcast_mat256(static_cast<uint8_t>(tw.k[3])));
                    q0 = _mm256_xor_si256(q0, _mm256_xor_si256(m, gfmul256(v3, bcast_mat256(static_cast<uint8_t>(tw.k[4])))));
                    q1 = _mm256_xor_si256(q1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v2, v3), bcast_mat256(static_cast<uint8_t>(tw.k[5])))));
                }
                {
                    const __m256i u0 = _mm256_xor_si256(v0, v2);
                    const __m256i u1 = _mm256_xor_si256(v1, v3);
                    const __m256i m = gfmul256(u0, bcast_mat256(static_cast<uint8_t>(tw.k[6])));
                    r0 = _mm256_xor_si256(r0, _mm256_xor_si256(m, gfmul256(u1, bcast_mat256(static_cast<uint8_t>(tw.k[7])))));
                    r1 = _mm256_xor_si256(r1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u0, u1), bcast_mat256(static_cast<uint8_t>(tw.k[8])))));
                }
            }
            const __m256i y0 = _mm256_xor_si256(p0, q0);
            const __m256i y2 = _mm256_xor_si256(p0, r0);
            const __m256i y1 = _mm256_xor_si256(p1, q1);
            const __m256i y3 = _mm256_xor_si256(p1, r1);
            if (acc_chunk) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), y0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps + off)), y2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps2 + off)), y1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps3 + off)), y3));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), y0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps + off), y2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps2 + off), y1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps3 + off), y3);
            }
        }
        if (off + 16u <= q_simd) {
            const __m128i z128 = _mm_setzero_si128();
            __m128i p0 = z128, p1 = z128, q0 = z128, q1 = z128, r0 = z128, r1 = z128;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + ps));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + ps2));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + ps3));
                {
                    const __m128i m = gfmul128(v0, bcast_mat128(static_cast<uint8_t>(tw.k[0])));
                    p0 = _mm_xor_si128(p0, _mm_xor_si128(m, gfmul128(v1, bcast_mat128(static_cast<uint8_t>(tw.k[1])))));
                    p1 = _mm_xor_si128(p1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(v0, v1), bcast_mat128(static_cast<uint8_t>(tw.k[2])))));
                }
                {
                    const __m128i m = gfmul128(v2, bcast_mat128(static_cast<uint8_t>(tw.k[3])));
                    q0 = _mm_xor_si128(q0, _mm_xor_si128(m, gfmul128(v3, bcast_mat128(static_cast<uint8_t>(tw.k[4])))));
                    q1 = _mm_xor_si128(q1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(v2, v3), bcast_mat128(static_cast<uint8_t>(tw.k[5])))));
                }
                {
                    const __m128i u0 = _mm_xor_si128(v0, v2);
                    const __m128i u1 = _mm_xor_si128(v1, v3);
                    const __m128i m = gfmul128(u0, bcast_mat128(static_cast<uint8_t>(tw.k[6])));
                    r0 = _mm_xor_si128(r0, _mm_xor_si128(m, gfmul128(u1, bcast_mat128(static_cast<uint8_t>(tw.k[7])))));
                    r1 = _mm_xor_si128(r1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(u0, u1), bcast_mat128(static_cast<uint8_t>(tw.k[8])))));
                }
            }
            const __m128i y0 = _mm_xor_si128(p0, q0);
            const __m128i y2 = _mm_xor_si128(p0, r0);
            const __m128i y1 = _mm_xor_si128(p1, q1);
            const __m128i y3 = _mm_xor_si128(p1, r1);
            if (acc_chunk) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off)), y0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps + off)), y2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps2 + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps2 + off)), y1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps3 + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps3 + off)), y3));
            } else {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), y0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps + off), y2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps2 + off), y1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps3 + off), y3);
            }
            off += 16u;
        }
        for (; off < q_simd; ++off) {
            uint8_t p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u, r0 = 0u, r1 = 0u;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const uint8_t v0 = sp[0], v2 = sp[ps], v1 = sp[ps2], v3 = sp[ps3];
                const uint8_t mp = avx2_gfni_gf8_mul_rt(v0, tw.k[0]);
                p0 = static_cast<uint8_t>(p0 ^ mp ^ avx2_gfni_gf8_mul_rt(v1, tw.k[1]));
                p1 = static_cast<uint8_t>(p1 ^ mp ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
                const uint8_t mq = avx2_gfni_gf8_mul_rt(v2, tw.k[3]);
                q0 = static_cast<uint8_t>(q0 ^ mq ^ avx2_gfni_gf8_mul_rt(v3, tw.k[4]));
                q1 = static_cast<uint8_t>(q1 ^ mq ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
                const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2), u1 = static_cast<uint8_t>(v1 ^ v3);
                const uint8_t mr = avx2_gfni_gf8_mul_rt(u0, tw.k[6]);
                r0 = static_cast<uint8_t>(r0 ^ mr ^ avx2_gfni_gf8_mul_rt(u1, tw.k[7]));
                r1 = static_cast<uint8_t>(r1 ^ mr ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
            }
            const uint8_t y0 = static_cast<uint8_t>(p0 ^ q0);
            const uint8_t y2 = static_cast<uint8_t>(p0 ^ r0);
            const uint8_t y1 = static_cast<uint8_t>(p1 ^ q1);
            const uint8_t y3 = static_cast<uint8_t>(p1 ^ r1);
            if (acc_chunk) {
                dst[off] ^= y0; dst[ps + off] ^= y2; dst[ps2 + off] ^= y1; dst[ps3 + off] ^= y3;
            } else {
                dst[off] = y0; dst[ps + off] = y2; dst[ps2 + off] = y1; dst[ps3 + off] = y3;
            }
        }
    }
}

}  // namespace serval::v2::stream

#endif
