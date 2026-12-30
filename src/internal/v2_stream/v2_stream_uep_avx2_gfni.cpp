// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2+GFNI v2_stream UEP compute leaves:
//   - Retimed 2-Vec (64 B) SR4 & 1-Vec (32 B) SR6 self-reciprocal RS parity kernels
//     (Correspondence with Jeff Reid)
//   - Strided planar GF(2^32) 1-Dst UEP dot-product kernel
// Strictly AVX2 + GFNI only (0 AVX-512/EVEX/COMDAT/.init_array/YMM spills).

#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
#if defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AVX512F__)
# error "AVX2+GFNI stream TU forbids PCLMUL/VPCLMULQDQ and AVX-512"
#endif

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

static SERVAL_FORCE_INLINE __m128i bcast_mat128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kAlpha.mul_mat[c]));
}

static SERVAL_FORCE_INLINE __m256i bcast_mat256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kAlpha.mul_mat[c]));
}

static SERVAL_FORCE_INLINE __m128i gfmul128(__m128i a, __m128i m) noexcept {
    return _mm_gf2p8affine_epi64_epi8(a, m, 0);
}

static SERVAL_FORCE_INLINE __m256i gfmul256(__m256i a, __m256i m) noexcept {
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
    uint8_t k[9];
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

namespace {

SERVAL_NOINLINE void avx2_gfni_gf8_to_gf16sub32(
    uint8_t* dst,
    const uint8_t* const* srcs,
    const uint16_t* src_qsimd8,
    const uint32_t* coeffs,
    uint32_t cnt,
    size_t dst_plane_stride,
    size_t dst_qwire,
    bool accumulate) noexcept {
    const size_t ps = dst_plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;

    struct Sub16Mats { long long m0, m1, m2; };
    const __m256i shuf_ab = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i perm_ab = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    const uint8_t* s_act[32];
    uint16_t qs_act[32];
    Sub16Mats tw_act[32];
    bool any_written = accumulate;

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        uint32_t n_live = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = coeffs[base + i];
            const uint16_t qv = src_qsimd8[base + i];
            if (c == 0u || qv == 0u) continue;
            const uint8_t a0 = static_cast<uint8_t>(c & 0xFFu);
            const uint8_t a1 = static_cast<uint8_t>((c >> 8u) & 0xFFu);
            s_act[n_live] = srcs[base + i];
            qs_act[n_live] = qv;
            tw_act[n_live] = Sub16Mats{
                static_cast<long long>(kAlpha.mul_mat[a0]),
                static_cast<long long>(kAlpha.mul_mat[kAlpha.a20[a1]]),
                static_cast<long long>(kAlpha.mul_mat[static_cast<uint8_t>(a0 ^ a1)])
            };
            ++n_live;
        }
        if (n_live == 0u) continue;

        const bool acc_chunk = any_written;
        any_written = true;
        size_t p_off = 0u;

        // Precondition (qs_or_all & 63u) == 0u guaranteed by caller: rem_s is >= 128 or == 64.
        for (; p_off + 32u <= dst_qwire; p_off += 32u) {
            const size_t s_off = p_off << 2u;
            __m256i acc02_a = _mm256_setzero_si256();
            __m256i acc13_a = _mm256_setzero_si256();
            __m256i acc02_b = _mm256_setzero_si256();
            __m256i acc13_b = _mm256_setzero_si256();

            for (uint32_t k = 0u; k < n_live; ++k) {
                const size_t qs_k = qs_act[k];
                if (qs_k <= s_off) continue;
                const uint8_t* const sp = s_act[k] + s_off;
                const size_t rem_s = qs_k - s_off;
                const Sub16Mats* tk = &tw_act[k];
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(tk));
#endif
                const __m256i m0 = _mm256_set1_epi64x(tk->m0);
                const __m256i m1 = _mm256_set1_epi64x(tk->m1);
                const __m256i m2 = _mm256_set1_epi64x(tk->m2);
                {
                    const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)), shuf_ab);
                    const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)), shuf_ab);
                    const __m256i u02 = _mm256_unpacklo_epi64(s0, s1);
                    const __m256i w13 = _mm256_unpackhi_epi64(s0, s1);
                    const __m256i m = gfmul256(u02, m0);
                    acc02_a = _mm256_xor_si256(acc02_a, _mm256_xor_si256(m, gfmul256(w13, m1)));
                    acc13_a = _mm256_xor_si256(acc13_a, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u02, w13), m2)));
                }
                if (SERVAL_LIKELY(rem_s >= 128u)) {
                    const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)), shuf_ab);
                    const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)), shuf_ab);
                    const __m256i u02 = _mm256_unpacklo_epi64(s0, s1);
                    const __m256i w13 = _mm256_unpackhi_epi64(s0, s1);
                    const __m256i m = gfmul256(u02, m0);
                    acc02_b = _mm256_xor_si256(acc02_b, _mm256_xor_si256(m, gfmul256(w13, m1)));
                    acc13_b = _mm256_xor_si256(acc13_b, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u02, w13), m2)));
                }
            }

            __m256i y0, y2, y1, y3;
            {
                const __m256i a = _mm256_shuffle_epi32(acc02_a, _MM_SHUFFLE(3, 1, 2, 0));
                const __m256i b = _mm256_shuffle_epi32(acc02_b, _MM_SHUFFLE(3, 1, 2, 0));
                y0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(a, b), perm_ab);
                y2 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(a, b), perm_ab);
            }
            {
                const __m256i a = _mm256_shuffle_epi32(acc13_a, _MM_SHUFFLE(3, 1, 2, 0));
                const __m256i b = _mm256_shuffle_epi32(acc13_b, _MM_SHUFFLE(3, 1, 2, 0));
                y1 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(a, b), perm_ab);
                y3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(a, b), perm_ab);
            }
            if (acc_chunk) {
                y0 = _mm256_xor_si256(y0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + p_off)));
                y2 = _mm256_xor_si256(y2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps + p_off)));
                y1 = _mm256_xor_si256(y1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps2 + p_off)));
                y3 = _mm256_xor_si256(y3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps3 + p_off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + p_off), y0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps + p_off), y2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps2 + p_off), y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps3 + p_off), y3);
        }

        if (p_off < dst_qwire) {
            const size_t rem_q = dst_qwire - p_off;
            const size_t s_off = p_off << 2u;
            __m256i acc02_a = _mm256_setzero_si256();
            __m256i acc13_a = _mm256_setzero_si256();
            __m256i acc02_b = _mm256_setzero_si256();
            __m256i acc13_b = _mm256_setzero_si256();
            for (uint32_t k = 0u; k < n_live; ++k) {
                if (qs_act[k] <= s_off) continue;
                const uint8_t* const sp = s_act[k] + s_off;
                const size_t rem_s = qs_act[k] - s_off;
                const Sub16Mats* tk = &tw_act[k];
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(tk));
#endif
                const __m256i m0 = _mm256_set1_epi64x(tk->m0);
                const __m256i m1 = _mm256_set1_epi64x(tk->m1);
                const __m256i m2 = _mm256_set1_epi64x(tk->m2);
                {
                    const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)), shuf_ab);
                    const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)), shuf_ab);
                    const __m256i u02 = _mm256_unpacklo_epi64(s0, s1);
                    const __m256i w13 = _mm256_unpackhi_epi64(s0, s1);
                    const __m256i m = gfmul256(u02, m0);
                    acc02_a = _mm256_xor_si256(acc02_a, _mm256_xor_si256(m, gfmul256(w13, m1)));
                    acc13_a = _mm256_xor_si256(acc13_a, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u02, w13), m2)));
                }
                if (rem_s >= 128u) {
                    const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)), shuf_ab);
                    const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)), shuf_ab);
                    const __m256i u02 = _mm256_unpacklo_epi64(s0, s1);
                    const __m256i w13 = _mm256_unpackhi_epi64(s0, s1);
                    const __m256i m = gfmul256(u02, m0);
                    acc02_b = _mm256_xor_si256(acc02_b, _mm256_xor_si256(m, gfmul256(w13, m1)));
                    acc13_b = _mm256_xor_si256(acc13_b, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u02, w13), m2)));
                }
            }
            __m256i y0, y2, y1, y3;
            {
                const __m256i a = _mm256_shuffle_epi32(acc02_a, _MM_SHUFFLE(3, 1, 2, 0));
                const __m256i b = _mm256_shuffle_epi32(acc02_b, _MM_SHUFFLE(3, 1, 2, 0));
                y0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(a, b), perm_ab);
                y2 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(a, b), perm_ab);
            }
            {
                const __m256i a = _mm256_shuffle_epi32(acc13_a, _MM_SHUFFLE(3, 1, 2, 0));
                const __m256i b = _mm256_shuffle_epi32(acc13_b, _MM_SHUFFLE(3, 1, 2, 0));
                y1 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(a, b), perm_ab);
                y3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(a, b), perm_ab);
            }
            alignas(32) uint8_t td[128];
            _mm256_store_si256(reinterpret_cast<__m256i*>(td + 0u), y0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(td + 32u), y2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(td + 64u), y1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(td + 96u), y3);
            if (acc_chunk) {
                for (size_t j = 0u; j < rem_q; ++j) {
                    dst[p_off + j] ^= td[0u + j];
                    dst[ps + p_off + j] ^= td[32u + j];
                    dst[ps2 + p_off + j] ^= td[64u + j];
                    dst[ps3 + p_off + j] ^= td[96u + j];
                }
            } else {
                std::memcpy(dst + p_off, td + 0u, rem_q);
                std::memcpy(dst + ps + p_off, td + 32u, rem_q);
                std::memcpy(dst + ps2 + p_off, td + 64u, rem_q);
                std::memcpy(dst + ps3 + p_off, td + 96u, rem_q);
            }
        }
    }
    if (!any_written) {
        std::memset(dst, 0, dst_qwire);
        std::memset(dst + ps, 0, dst_qwire);
        std::memset(dst + ps2, 0, dst_qwire);
        std::memset(dst + ps3, 0, dst_qwire);
    }
}

}  // namespace

void stream_uep_gf8_to_gf32_dot_1dst_avx2_gfni(
    uint8_t* dst,
    const uint8_t* const* srcs,
    const uint16_t* src_qsimd8,
    const uint32_t* coeffs,
    uint32_t cnt,
    size_t dst_plane_stride,
    size_t dst_qwire,
    bool accumulate) noexcept {
    if (dst_qwire == 0u) return;
    const size_t ps = dst_plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, dst_qwire);
            std::memset(dst + ps, 0, dst_qwire);
            std::memset(dst + ps2, 0, dst_qwire);
            std::memset(dst + ps3, 0, dst_qwire);
        }
        return;
    }

    {
        uint32_t hi_or_all = 0u;
        uint16_t qs_or_all = 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            hi_or_all |= (coeffs[i] >> 16u);
            qs_or_all |= src_qsimd8[i];
        }
        if (SERVAL_UNLIKELY((qs_or_all & 63u) != 0u)) {
            stream_uep_gf8_to_gf32_dot_1dst_scalar(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
        }
        if (SERVAL_LIKELY(hi_or_all == 0u)) {
            avx2_gfni_gf8_to_gf16sub32(
                dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
            return;
        }
    }

    const __m256i shuf256 = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i perm256 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m128i shuf128 = _mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    struct Tw32MatEntry {
        long long m[9];
    };

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        size_t p_off = 0u;
        Tw32MatEntry tw_buf[32];
        uint32_t chunk_c[32];
        uint16_t chunk_qs[32];
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = coeffs[base + i];
            chunk_c[i] = c;
            chunk_qs[i] = src_qsimd8[base + i];
            if (c != 0u) {
                const Tw32Entry e = avx2_gfni_make_tw32(c);
                for (uint32_t k = 0u; k < 9u; ++k) {
                    tw_buf[i].m[k] = static_cast<long long>(kAlpha.mul_mat[e.k[k]]);
                }
            }
        }
        // (qs_or_all & 63u) == 0u guarantees rem_s >= 128 or rem_s == 64:
        for (; p_off + 32u <= dst_qwire; p_off += 32u) {
            const size_t s_off = p_off << 2u;
            const __m256i z = _mm256_setzero_si256();
            __m256i y0 = acc_chunk ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + p_off)) : z;
            __m256i y2 = acc_chunk ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps + p_off)) : z;
            __m256i y1 = acc_chunk ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps2 + p_off)) : z;
            __m256i y3 = acc_chunk ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps3 + p_off)) : z;

            for (uint32_t i = 0u; i < n; ++i) {
                const size_t qs_i = chunk_qs[i];
                if (chunk_c[i] == 0u || qs_i <= s_off) continue;
                const uint8_t* const sp = srcs[base + i] + s_off;
                const size_t rem_s = qs_i - s_off;
                const __m256i z0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i z1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                __m256i z2 = z;
                __m256i z3 = z;
                if (SERVAL_LIKELY(rem_s >= 128u)) {
                    z2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u));
                    z3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u));
                }
                const __m256i s0 = _mm256_shuffle_epi8(z0, shuf256);
                const __m256i s1 = _mm256_shuffle_epi8(z1, shuf256);
                const __m256i s2 = _mm256_shuffle_epi8(z2, shuf256);
                const __m256i s3 = _mm256_shuffle_epi8(z3, shuf256);
                __m256i v0, v2, v1, v3;
                {
                    const __m256i t01_lo = _mm256_unpacklo_epi32(s0, s1);
                    const __m256i t23_lo = _mm256_unpacklo_epi32(s2, s3);
                    v0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_lo, t23_lo), perm256);
                    v2 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_lo, t23_lo), perm256);
                }
                {
                    const __m256i t01_hi = _mm256_unpackhi_epi32(s0, s1);
                    const __m256i t23_hi = _mm256_unpackhi_epi32(s2, s3);
                    v1 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_hi, t23_hi), perm256);
                    v3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_hi, t23_hi), perm256);
                }

                const Tw32MatEntry* twp = &tw_buf[i];
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+x"(y0), "+x"(y2), "+x"(y1), "+x"(y3),
                                  "+x"(v0), "+x"(v2), "+x"(v1), "+x"(v3), "+r"(twp));
#endif
                if ((chunk_c[i] >> 16u) == 0u) {
                    const __m256i m0 = _mm256_set1_epi64x(twp->m[0]);
                    const __m256i m1 = _mm256_set1_epi64x(twp->m[1]);
                    const __m256i m2 = _mm256_set1_epi64x(twp->m[2]);
                    const __m256i m0v = gfmul256(v0, m0);
                    y0 = _mm256_xor_si256(y0, _mm256_xor_si256(m0v, gfmul256(v1, m1)));
                    y1 = _mm256_xor_si256(y1, _mm256_xor_si256(m0v, gfmul256(_mm256_xor_si256(v0, v1), m2)));
                    const __m256i m2v = gfmul256(v2, m0);
                    y2 = _mm256_xor_si256(y2, _mm256_xor_si256(m2v, gfmul256(v3, m1)));
                    y3 = _mm256_xor_si256(y3, _mm256_xor_si256(m2v, gfmul256(_mm256_xor_si256(v2, v3), m2)));
                } else {
                    {
                        const __m256i m = gfmul256(v0, _mm256_set1_epi64x(twp->m[0]));
                        const __m256i p0 = _mm256_xor_si256(m, gfmul256(v1, _mm256_set1_epi64x(twp->m[1])));
                        y0 = _mm256_xor_si256(y0, p0);
                        y2 = _mm256_xor_si256(y2, p0);
                        const __m256i p1 = _mm256_xor_si256(
                            m, gfmul256(_mm256_xor_si256(v0, v1), _mm256_set1_epi64x(twp->m[2])));
                        y1 = _mm256_xor_si256(y1, p1);
                        y3 = _mm256_xor_si256(y3, p1);
                    }
                    {
                        const __m256i m = gfmul256(v2, _mm256_set1_epi64x(twp->m[3]));
                        y0 = _mm256_xor_si256(y0, _mm256_xor_si256(m, gfmul256(v3, _mm256_set1_epi64x(twp->m[4]))));
                        y1 = _mm256_xor_si256(
                            y1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v2, v3), _mm256_set1_epi64x(twp->m[5]))));
                    }
                    {
                        const __m256i u0 = _mm256_xor_si256(v0, v2);
                        const __m256i u1 = _mm256_xor_si256(v1, v3);
                        const __m256i m = gfmul256(u0, _mm256_set1_epi64x(twp->m[6]));
                        y2 = _mm256_xor_si256(y2, _mm256_xor_si256(m, gfmul256(u1, _mm256_set1_epi64x(twp->m[7]))));
                        y3 = _mm256_xor_si256(
                            y3, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u0, u1), _mm256_set1_epi64x(twp->m[8]))));
                    }
                }
            }

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + p_off), y0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps + p_off), y2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps2 + p_off), y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps3 + p_off), y3);
        }

        // (qs_or_all & 63u) == 0u and s_off % 64 == 0 => rem_s >= 64 is guaranteed:
        for (; p_off < dst_qwire; p_off += 16u) {
            const size_t rem_q = (dst_qwire - p_off >= 16u) ? 16u : (dst_qwire - p_off);
            const size_t s_off = p_off << 2u;
            const __m128i z = _mm_setzero_si128();
            __m128i y0 = (acc_chunk && rem_q == 16u)
                             ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + p_off))
                             : z;
            __m128i y2 = (acc_chunk && rem_q == 16u)
                             ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps + p_off))
                             : z;
            __m128i y1 = (acc_chunk && rem_q == 16u)
                             ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps2 + p_off))
                             : z;
            __m128i y3 = (acc_chunk && rem_q == 16u)
                             ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps3 + p_off))
                             : z;

            for (uint32_t i = 0u; i < n; ++i) {
                const size_t qs_i = chunk_qs[i];
                if (chunk_c[i] == 0u || qs_i <= s_off) continue;
                const uint8_t* const sp = srcs[base + i] + s_off;
                const __m128i z0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
                const __m128i z1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16u));
                const __m128i z2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32u));
                const __m128i z3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48u));
                const __m128i s0 = _mm_shuffle_epi8(z0, shuf128);
                const __m128i s1 = _mm_shuffle_epi8(z1, shuf128);
                const __m128i s2 = _mm_shuffle_epi8(z2, shuf128);
                const __m128i s3 = _mm_shuffle_epi8(z3, shuf128);
                const __m128i t01_lo = _mm_unpacklo_epi32(s0, s1);
                const __m128i t23_lo = _mm_unpacklo_epi32(s2, s3);
                __m128i v0 = _mm_unpacklo_epi64(t01_lo, t23_lo);
                __m128i v2 = _mm_unpackhi_epi64(t01_lo, t23_lo);
                const __m128i t01_hi = _mm_unpackhi_epi32(s0, s1);
                const __m128i t23_hi = _mm_unpackhi_epi32(s2, s3);
                __m128i v1 = _mm_unpacklo_epi64(t01_hi, t23_hi);
                __m128i v3 = _mm_unpackhi_epi64(t01_hi, t23_hi);

                const Tw32MatEntry* twp = &tw_buf[i];
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+x"(y0), "+x"(y2), "+x"(y1), "+x"(y3),
                                  "+x"(v0), "+x"(v2), "+x"(v1), "+x"(v3), "+r"(twp));
#endif
                if ((chunk_c[i] >> 16u) == 0u) {
                    const __m128i m0 = _mm_set1_epi64x(twp->m[0]);
                    const __m128i m1 = _mm_set1_epi64x(twp->m[1]);
                    const __m128i m2 = _mm_set1_epi64x(twp->m[2]);
                    const __m128i m0v = gfmul128(v0, m0);
                    y0 = _mm_xor_si128(y0, _mm_xor_si128(m0v, gfmul128(v1, m1)));
                    y1 = _mm_xor_si128(y1, _mm_xor_si128(m0v, gfmul128(_mm_xor_si128(v0, v1), m2)));
                    const __m128i m2v = gfmul128(v2, m0);
                    y2 = _mm_xor_si128(y2, _mm_xor_si128(m2v, gfmul128(v3, m1)));
                    y3 = _mm_xor_si128(y3, _mm_xor_si128(m2v, gfmul128(_mm_xor_si128(v2, v3), m2)));
                    continue;
                }
                {
                    const __m128i m = gfmul128(v0, _mm_set1_epi64x(twp->m[0]));
                    const __m128i p0 = _mm_xor_si128(m, gfmul128(v1, _mm_set1_epi64x(twp->m[1])));
                    y0 = _mm_xor_si128(y0, p0);
                    y2 = _mm_xor_si128(y2, p0);
                    const __m128i p1 = _mm_xor_si128(
                        m, gfmul128(_mm_xor_si128(v0, v1), _mm_set1_epi64x(twp->m[2])));
                    y1 = _mm_xor_si128(y1, p1);
                    y3 = _mm_xor_si128(y3, p1);
                }
                {
                    const __m128i m = gfmul128(v2, _mm_set1_epi64x(twp->m[3]));
                    y0 = _mm_xor_si128(y0, _mm_xor_si128(m, gfmul128(v3, _mm_set1_epi64x(twp->m[4]))));
                    y1 = _mm_xor_si128(
                        y1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(v2, v3), _mm_set1_epi64x(twp->m[5]))));
                }
                {
                    const __m128i u0 = _mm_xor_si128(v0, v2);
                    const __m128i u1 = _mm_xor_si128(v1, v3);
                    const __m128i m = gfmul128(u0, _mm_set1_epi64x(twp->m[6]));
                    y2 = _mm_xor_si128(y2, _mm_xor_si128(m, gfmul128(u1, _mm_set1_epi64x(twp->m[7]))));
                    y3 = _mm_xor_si128(
                        y3, _mm_xor_si128(m, gfmul128(_mm_xor_si128(u0, u1), _mm_set1_epi64x(twp->m[8]))));
                }
            }

            if (rem_q == 16u) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + p_off), y0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps + p_off), y2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps2 + p_off), y1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps3 + p_off), y3);
            } else {
                alignas(16) uint8_t td[64];
                _mm_store_si128(reinterpret_cast<__m128i*>(td + 0u), y0);
                _mm_store_si128(reinterpret_cast<__m128i*>(td + 16u), y2);
                _mm_store_si128(reinterpret_cast<__m128i*>(td + 32u), y1);
                _mm_store_si128(reinterpret_cast<__m128i*>(td + 48u), y3);
                if (acc_chunk) {
                    for (size_t j = 0u; j < rem_q; ++j) {
                        dst[p_off + j] ^= td[0u + j];
                        dst[ps + p_off + j] ^= td[16u + j];
                        dst[ps2 + p_off + j] ^= td[32u + j];
                        dst[ps3 + p_off + j] ^= td[48u + j];
                    }
                } else {
                    std::memcpy(dst + p_off, td + 0u, rem_q);
                    std::memcpy(dst + ps + p_off, td + 16u, rem_q);
                    std::memcpy(dst + ps2 + p_off, td + 32u, rem_q);
                    std::memcpy(dst + ps3 + p_off, td + 48u, rem_q);
                }
            }
        }
    }
}


void stream_uep_gf8_varlen_dot_1dst_avx2_gfni(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    if (nbytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, nbytes);
        return;
    }

    uint16_t qs_or_all = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) qs_or_all |= src_qsimd8[i];
    if (SERVAL_UNLIKELY((qs_or_all & 63u) != 0u)) {
        stream_uep_gf8_varlen_dot_1dst_scalar(dst, srcs, src_qsimd8, coeffs, cnt, nbytes, accumulate);
        return;
    }

    const __m256i z = _mm256_setzero_si256();
    if (coeffs == nullptr) {
        // Precondition (qs_or_all & 63u) == 0u: zero stack pad buffers needed!
        size_t off = 0u;
        for (; off + 128u <= nbytes; off += 128u) {
            __m256i a0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : z;
            __m256i a1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : z;
            __m256i a2 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64u)) : z;
            __m256i a3 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96u)) : z;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const size_t qs_i = src_qsimd8[i];
                if (qs_i <= off) continue;
                const uint8_t* const sp = srcs[i] + off;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
                if (SERVAL_LIKELY(qs_i >= off + 128u)) {
                    a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)));
                    a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), a3);
        }
        for (; off + 32u <= nbytes; off += 32u) {
            __m256i a0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : z;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (src_qsimd8[i] <= off) continue;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        }
        for (; off + 16u <= nbytes; off += 16u) {
            __m128i a0 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off)) : _mm_setzero_si128();
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (src_qsimd8[i] <= off) continue;
                a0 = _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[i] + off)));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), a0);
        }
        for (; off < nbytes; ++off) {
            uint8_t acc = accumulate ? dst[off] : 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (src_qsimd8[i] > off) acc ^= srcs[i][off];
            }
            dst[off] = acc;
        }
        return;
    }

    long long mats[32];
    const uint8_t* sp_act[32];
    uint16_t qs_act[32];
    bool any_written = accumulate;
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n_raw = (cnt - base > 32u) ? 32u : (cnt - base);
        uint32_t n_live = 0u;
        for (uint32_t i = 0u; i < n_raw; ++i) {
            const uint8_t c = coeffs[base + i];
            const uint16_t qs = src_qsimd8[base + i];
            if (c == 0u || qs == 0u) continue;
            mats[n_live] = static_cast<long long>(kAlpha.mul_mat[c]);
            sp_act[n_live] = srcs[base + i];
            qs_act[n_live] = qs;
            ++n_live;
        }
        if (n_live == 0u) continue;

        const bool acc_sub = any_written;
        any_written = true;
        size_t off = 0u;
        for (; off + 128u <= nbytes; off += 128u) {
            __m256i a0 = acc_sub ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : z;
            __m256i a1 = acc_sub ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : z;
            __m256i a2 = acc_sub ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64u)) : z;
            __m256i a3 = acc_sub ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96u)) : z;
            for (uint32_t i = 0u; i < n_live; ++i) {
                const size_t qs_i = qs_act[i];
                if (qs_i <= off) continue;
                const uint8_t* const sp = sp_act[i] + off;
                const __m256i m = _mm256_set1_epi64x(mats[i]);
                a0 = _mm256_xor_si256(a0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)), m));
                a1 = _mm256_xor_si256(a1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)), m));
                if (SERVAL_LIKELY(qs_i >= off + 128u)) {
                    a2 = _mm256_xor_si256(a2, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)), m));
                    a3 = _mm256_xor_si256(a3, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)), m));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), a3);
        }
        for (; off + 32u <= nbytes; off += 32u) {
            __m256i a0 = acc_sub ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : z;
            for (uint32_t i = 0u; i < n_live; ++i) {
                if (qs_act[i] <= off) continue;
                a0 = _mm256_xor_si256(a0, gfmul256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp_act[i] + off)),
                    _mm256_set1_epi64x(mats[i])));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        }
        for (; off + 16u <= nbytes; off += 16u) {
            __m128i a0 = acc_sub ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off)) : _mm_setzero_si128();
            for (uint32_t i = 0u; i < n_live; ++i) {
                if (qs_act[i] <= off) continue;
                a0 = _mm_xor_si128(a0, gfmul128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp_act[i] + off)),
                    _mm_set1_epi64x(mats[i])));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), a0);
        }
        if (off < nbytes) {
            // off % 16 == 0 and qs_act[i] % 64 == 0 and qs_act[i] > off => >= 16 readable bytes in sp_act[i] + off!
            const size_t rem = nbytes - off;
            __m128i a0 = _mm_setzero_si128();
            for (uint32_t i = 0u; i < n_live; ++i) {
                if (qs_act[i] <= off) continue;
                a0 = _mm_xor_si128(a0, gfmul128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp_act[i] + off)),
                    _mm_set1_epi64x(mats[i])));
            }
            alignas(16) uint8_t td[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(td), a0);
            if (acc_sub) {
                for (size_t j = 0u; j < rem; ++j) dst[off + j] ^= td[j];
            } else {
                std::memcpy(dst + off, td, rem);
            }
        }
    }
    if (!any_written) std::memset(dst, 0, nbytes);
}

}  // namespace serval::v2::stream
#endif
