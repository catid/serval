// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX-512+GFNI v2_stream UEP compute leaves:
//   - Retimed 4-Vec (256 B) SR4 & 2-Vec (128 B) SR6 self-reciprocal RS parity kernels
//     (Correspondence with Jeff Reid)
//   - Strided planar GF(2^32) 1-Dst UEP dot-product kernel
// Strictly AVX-512F/BW/DQ/VL + GFNI only (0 VBMI/VAES/COMDAT/.init_array/ZMM spills).

#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
#if defined(__PCLMUL__) || defined(__VPCLMULQDQ__)
# error "AVX-512+GFNI stream TU forbids PCLMUL/VPCLMULQDQ"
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

static SERVAL_FORCE_INLINE __m512i bcast_mat512(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<long long>(kAlpha.mul_mat[c]));
}

static SERVAL_FORCE_INLINE __m512i gfmul512(__m512i a, __m512i m) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(a, m, 0);
}

static inline uint16_t avx512_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

struct Tw32Entry {
    uint8_t k[9]{};
};

static inline Tw32Entry avx512_gfni_make_tw32(uint32_t w) noexcept {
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

static inline __m512i avx512_gfni_zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

static inline __mmask64 avx512_gfni_tail_mask(size_t rem) noexcept {
    return (rem >= 64u) ? static_cast<__mmask64>(~uint64_t{0u})
                        : static_cast<__mmask64>((uint64_t{1u} << rem) - 1u);
}

}  // namespace

namespace serval::v2::stream {

void stream_uep_dot_gf32_1dst_avx512_gfni(uint8_t* dst,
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
                    stream_uep_dot_gf32_1dst_avx512_gfni(dst, &self_src, &dst_c, 1u, plane_stride, q_simd, false);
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
            if (c != 0u) tw_buf[i] = avx512_gfni_make_tw32(c);
        }

        size_t off = 0u;
        for (; off + 128u <= q_simd; off += 128u) {
            const __m512i z = _mm512_setzero_si512();
            __m512i p0a = z, p1a = z, q0a = z, q1a = z, r0a = z, r1a = z;
            __m512i p0b = z, p1b = z, q0b = z, q1b = z, r0b = z, r1b = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                {
                    const __m512i v0 = _mm512_loadu_si512(sp);
                    const __m512i v2 = _mm512_loadu_si512(sp + ps);
                    const __m512i v1 = _mm512_loadu_si512(sp + ps2);
                    const __m512i v3 = _mm512_loadu_si512(sp + ps3);
                    {
                        const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                        p0a = avx512_gfni_zmm_xor3(p0a, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                        p1a = avx512_gfni_zmm_xor3(p1a, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                    }
                    {
                        const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                        q0a = avx512_gfni_zmm_xor3(q0a, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                        q1a = avx512_gfni_zmm_xor3(q1a, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                    }
                    {
                        const __m512i u0 = _mm512_xor_si512(v0, v2);
                        const __m512i u1 = _mm512_xor_si512(v1, v3);
                        const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                        r0a = avx512_gfni_zmm_xor3(r0a, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                        r1a = avx512_gfni_zmm_xor3(r1a, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
                    }
                }
                    {
                    const __m512i v0 = _mm512_loadu_si512(sp + 64u);
                    const __m512i v2 = _mm512_loadu_si512(sp + ps + 64u);
                    const __m512i v1 = _mm512_loadu_si512(sp + ps2 + 64u);
                    const __m512i v3 = _mm512_loadu_si512(sp + ps3 + 64u);
                    {
                        const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                        p0b = avx512_gfni_zmm_xor3(p0b, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                        p1b = avx512_gfni_zmm_xor3(p1b, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                    }
                    {
                        const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                        q0b = avx512_gfni_zmm_xor3(q0b, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                        q1b = avx512_gfni_zmm_xor3(q1b, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                    }
                    {
                        const __m512i u0 = _mm512_xor_si512(v0, v2);
                        const __m512i u1 = _mm512_xor_si512(v1, v3);
                        const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                        r0b = avx512_gfni_zmm_xor3(r0b, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                        r1b = avx512_gfni_zmm_xor3(r1b, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
                    }
                }
            }
            uint8_t* d_cur = dst + off;
#if defined(__GNUC__) && !defined(__clang__)
            asm volatile("" : "+r"(d_cur), "+v"(p0a), "+v"(p0b));
#endif
            if (acc_chunk) {
                _mm512_storeu_si512(d_cur, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur), p0a, q0a));
                _mm512_storeu_si512(d_cur + ps, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps), p0a, r0a));
                _mm512_storeu_si512(d_cur + ps2, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps2), p1a, q1a));
                _mm512_storeu_si512(d_cur + ps3, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps3), p1a, r1a));

                _mm512_storeu_si512(d_cur + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + 64u), p0b, q0b));
                _mm512_storeu_si512(d_cur + ps + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps + 64u), p0b, r0b));
                _mm512_storeu_si512(d_cur + ps2 + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps2 + 64u), p1b, q1b));
                _mm512_storeu_si512(d_cur + ps3 + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps3 + 64u), p1b, r1b));
            } else {
                _mm512_storeu_si512(dst + off, _mm512_xor_si512(p0a, q0a));
                _mm512_storeu_si512(dst + ps + off, _mm512_xor_si512(p0a, r0a));
                _mm512_storeu_si512(dst + ps2 + off, _mm512_xor_si512(p1a, q1a));
                _mm512_storeu_si512(dst + ps3 + off, _mm512_xor_si512(p1a, r1a));

                _mm512_storeu_si512(dst + off + 64u, _mm512_xor_si512(p0b, q0b));
                _mm512_storeu_si512(dst + ps + off + 64u, _mm512_xor_si512(p0b, r0b));
                _mm512_storeu_si512(dst + ps2 + off + 64u, _mm512_xor_si512(p1b, q1b));
                _mm512_storeu_si512(dst + ps3 + off + 64u, _mm512_xor_si512(p1b, r1b));
            }
        }

#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(off));
#endif
        if (off + 64u <= q_simd) {
            const __m512i z = _mm512_setzero_si512();
            __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_loadu_si512(sp);
                const __m512i v2 = _mm512_loadu_si512(sp + ps);
                const __m512i v1 = _mm512_loadu_si512(sp + ps2);
                const __m512i v3 = _mm512_loadu_si512(sp + ps3);
                {
                    const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                    p0 = avx512_gfni_zmm_xor3(p0, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                    p1 = avx512_gfni_zmm_xor3(p1, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                }
                {
                    const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                    q0 = avx512_gfni_zmm_xor3(q0, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                    q1 = avx512_gfni_zmm_xor3(q1, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                }
                {
                    const __m512i u0 = _mm512_xor_si512(v0, v2);
                    const __m512i u1 = _mm512_xor_si512(v1, v3);
                    const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                    r0 = avx512_gfni_zmm_xor3(r0, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                    r1 = avx512_gfni_zmm_xor3(r1, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
                }
            }
            if (acc_chunk) {
                _mm512_storeu_si512(dst + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + off), p0, q0));
                _mm512_storeu_si512(dst + ps + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + ps + off), p0, r0));
                _mm512_storeu_si512(dst + ps2 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + ps2 + off), p1, q1));
                _mm512_storeu_si512(dst + ps3 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + ps3 + off), p1, r1));
            } else {
                _mm512_storeu_si512(dst + off, _mm512_xor_si512(p0, q0));
                _mm512_storeu_si512(dst + ps + off, _mm512_xor_si512(p0, r0));
                _mm512_storeu_si512(dst + ps2 + off, _mm512_xor_si512(p1, q1));
                _mm512_storeu_si512(dst + ps3 + off, _mm512_xor_si512(p1, r1));
            }
            off += 64u;
        }

#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(off));
#endif
        if (off < q_simd) {
            const __mmask64 mk = avx512_gfni_tail_mask(q_simd - off);
            const __m512i z = _mm512_setzero_si512();
            __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_maskz_loadu_epi8(mk, sp);
                const __m512i v2 = _mm512_maskz_loadu_epi8(mk, sp + ps);
                const __m512i v1 = _mm512_maskz_loadu_epi8(mk, sp + ps2);
                const __m512i v3 = _mm512_maskz_loadu_epi8(mk, sp + ps3);
                {
                    const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                    p0 = avx512_gfni_zmm_xor3(p0, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                    p1 = avx512_gfni_zmm_xor3(p1, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                }
                {
                    const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                    q0 = avx512_gfni_zmm_xor3(q0, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                    q1 = avx512_gfni_zmm_xor3(q1, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                }
                {
                    const __m512i u0 = _mm512_xor_si512(v0, v2);
                    const __m512i u1 = _mm512_xor_si512(v1, v3);
                    const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                    r0 = avx512_gfni_zmm_xor3(r0, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                    r1 = avx512_gfni_zmm_xor3(r1, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
                }
            }
            if (acc_chunk) {
                _mm512_mask_storeu_epi8(dst + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + off), p0, q0));
                _mm512_mask_storeu_epi8(dst + ps + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + ps + off), p0, r0));
                _mm512_mask_storeu_epi8(dst + ps2 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + ps2 + off), p1, q1));
                _mm512_mask_storeu_epi8(dst + ps3 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + ps3 + off), p1, r1));
            } else {
                _mm512_mask_storeu_epi8(dst + off, mk, _mm512_xor_si512(p0, q0));
                _mm512_mask_storeu_epi8(dst + ps + off, mk, _mm512_xor_si512(p0, r0));
                _mm512_mask_storeu_epi8(dst + ps2 + off, mk, _mm512_xor_si512(p1, q1));
                _mm512_mask_storeu_epi8(dst + ps3 + off, mk, _mm512_xor_si512(p1, r1));
            }
        }
    }
}

void stream_uep_gf8_to_gf32_dot_1dst_avx512_gfni(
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

    const __m128i shuf128 = _mm_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i kShuf = _mm512_broadcast_i32x4(shuf128);
    const __m512i kPerm02 = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
    const __m512i kPerm13 = _mm512_setr_epi32(
        2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31);

    struct Tw32MatEntry {
        long long m[9]{};
    };
    Tw32MatEntry tw_buf[32];
    uint32_t chunk_c[32];
    uint16_t chunk_qs[32];
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = coeffs[base + i];
            chunk_c[i] = c;
            chunk_qs[i] = src_qsimd8[base + i];
            if (c != 0u) {
                const Tw32Entry e = avx512_gfni_make_tw32(c);
                for (uint32_t k = 0u; k < 9u; ++k) {
                    tw_buf[i].m[k] = static_cast<long long>(kAlpha.mul_mat[e.k[k]]);
                }
            }
        }

        for (size_t p_off = 0u; p_off < dst_qwire; p_off += 64u) {
            const size_t s_off = p_off << 2u;
            const __m512i z = _mm512_setzero_si512();
            __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

            for (uint32_t i = 0u; i < n; ++i) {
                const size_t qs_i = chunk_qs[i];
                if (chunk_c[i] == 0u || qs_i <= s_off) continue;
                const uint8_t* const sp = srcs[base + i] + s_off;
                const size_t rem_s = qs_i - s_off;
                __m512i z0, z1, z2, z3;
                if (SERVAL_LIKELY(rem_s >= 256u)) {
                    z0 = _mm512_loadu_si512(sp);
                    z1 = _mm512_loadu_si512(sp + 64u);
                    z2 = _mm512_loadu_si512(sp + 128u);
                    z3 = _mm512_loadu_si512(sp + 192u);
                } else {
                    z0 = _mm512_loadu_si512(sp);
                    z1 = (rem_s > 64u) ? _mm512_loadu_si512(sp + 64u) : z;
                    z2 = (rem_s > 128u) ? _mm512_loadu_si512(sp + 128u) : z;
                    z3 = z;
                }
                const __m512i s0 = _mm512_shuffle_epi8(z0, kShuf);
                const __m512i s1 = _mm512_shuffle_epi8(z1, kShuf);
                const __m512i s2 = _mm512_shuffle_epi8(z2, kShuf);
                const __m512i s3 = _mm512_shuffle_epi8(z3, kShuf);
                const __m512i t02 = _mm512_permutex2var_epi32(s0, kPerm02, s1);
                const __m512i u02 = _mm512_permutex2var_epi32(s2, kPerm02, s3);
                const __m512i v0 = _mm512_shuffle_i64x2(t02, u02, 0x44);
                const __m512i v2 = _mm512_shuffle_i64x2(t02, u02, 0xEE);
                const __m512i t13 = _mm512_permutex2var_epi32(s0, kPerm13, s1);
                const __m512i u13 = _mm512_permutex2var_epi32(s2, kPerm13, s3);
                const __m512i v1 = _mm512_shuffle_i64x2(t13, u13, 0x44);
                const __m512i v3 = _mm512_shuffle_i64x2(t13, u13, 0xEE);

                const Tw32MatEntry& tw = tw_buf[i];
                {
                    const __m512i m = gfmul512(v0, _mm512_set1_epi64(tw.m[0]));
                    p0 = avx512_gfni_zmm_xor3(p0, m, gfmul512(v1, _mm512_set1_epi64(tw.m[1])));
                    p1 = avx512_gfni_zmm_xor3(p1, m, gfmul512(_mm512_xor_si512(v0, v1), _mm512_set1_epi64(tw.m[2])));
                }
                {
                    const __m512i m = gfmul512(v2, _mm512_set1_epi64(tw.m[3]));
                    q0 = avx512_gfni_zmm_xor3(q0, m, gfmul512(v3, _mm512_set1_epi64(tw.m[4])));
                    q1 = avx512_gfni_zmm_xor3(q1, m, gfmul512(_mm512_xor_si512(v2, v3), _mm512_set1_epi64(tw.m[5])));
                }
                {
                    const __m512i u0 = _mm512_xor_si512(v0, v2);
                    const __m512i u1 = _mm512_xor_si512(v1, v3);
                    const __m512i m = gfmul512(u0, _mm512_set1_epi64(tw.m[6]));
                    r0 = avx512_gfni_zmm_xor3(r0, m, gfmul512(u1, _mm512_set1_epi64(tw.m[7])));
                    r1 = avx512_gfni_zmm_xor3(r1, m, gfmul512(_mm512_xor_si512(u0, u1), _mm512_set1_epi64(tw.m[8])));
                }
            }

            uint8_t* d_cur = dst + p_off;
#if defined(__GNUC__) && !defined(__clang__)
            asm volatile("" : "+r"(d_cur), "+v"(p0));
#endif
            if (SERVAL_LIKELY(p_off + 64u <= dst_qwire)) {
                if (acc_chunk) {
                    _mm512_storeu_si512(d_cur, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur), p0, q0));
                    _mm512_storeu_si512(d_cur + ps, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps), p0, r0));
                    _mm512_storeu_si512(d_cur + ps2, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps2), p1, q1));
                    _mm512_storeu_si512(d_cur + ps3, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps3), p1, r1));
                } else {
                    _mm512_storeu_si512(d_cur, _mm512_xor_si512(p0, q0));
                    _mm512_storeu_si512(d_cur + ps, _mm512_xor_si512(p0, r0));
                    _mm512_storeu_si512(d_cur + ps2, _mm512_xor_si512(p1, q1));
                    _mm512_storeu_si512(d_cur + ps3, _mm512_xor_si512(p1, r1));
                }
            } else {
                const __mmask64 mk = avx512_gfni_tail_mask(dst_qwire - p_off);
                if (acc_chunk) {
                    _mm512_mask_storeu_epi8(d_cur, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, d_cur), p0, q0));
                    _mm512_mask_storeu_epi8(d_cur + ps, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, d_cur + ps), p0, r0));
                    _mm512_mask_storeu_epi8(d_cur + ps2, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, d_cur + ps2), p1, q1));
                    _mm512_mask_storeu_epi8(d_cur + ps3, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, d_cur + ps3), p1, r1));
                } else {
                    _mm512_mask_storeu_epi8(d_cur, mk, _mm512_xor_si512(p0, q0));
                    _mm512_mask_storeu_epi8(d_cur + ps, mk, _mm512_xor_si512(p0, r0));
                    _mm512_mask_storeu_epi8(d_cur + ps2, mk, _mm512_xor_si512(p1, q1));
                    _mm512_mask_storeu_epi8(d_cur + ps3, mk, _mm512_xor_si512(p1, r1));
                }
            }
        }
    }
}

}  // namespace serval::v2::stream

#endif
