// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2 + GFNI + VPCLMULQDQ (VEX.256 only, ZERO EVEX, ZERO AES/VAES, ZERO FMA)
// leaf kernels for Serval v2 Mode-1 Fountain (PC6/PC5, P32).
// ZERO .text COMDATs, ZERO weak FUNC symbols, ZERO .init_array.

#include "internal/v2_fountain/v2_fountain_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace serval {
namespace v2 {
namespace fountain {

namespace {

inline constexpr uint64_t kMask48 = (uint64_t{1u} << 48u) - 1u;

static inline uint32_t ctz64_fast(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0u;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

static inline void load_strip_2x256(const uint8_t* src, size_t strip_len, __m256i& lo, __m256i& hi) noexcept {
    if (strip_len == 64u) {
        lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
    } else {
        alignas(32) uint8_t tmp[64];
        std::memcpy(tmp, src, strip_len);
        std::memset(tmp + strip_len, 0, 64u - strip_len);
        lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
        hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp + 32));
    }
}

static inline void store_strip_2x256(uint8_t* dst, __m256i lo, __m256i hi, size_t strip_len) noexcept {
    if (strip_len == 64u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), hi);
    } else {
        alignas(32) uint8_t tmp[64];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), lo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp + 32), hi);
        std::memcpy(dst, tmp, strip_len);
    }
}

static void avx2_gfni_xor_row(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(a, b));
    }
    for (; i < bytes; ++i) {
        dst[i] ^= src[i];
    }
}

static void avx2_gfni_xor_row_copy(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(va, vb));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

static void avx2_gfni_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst64));
    const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst64 + 32));
    const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64));
    const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64 + 32));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64), _mm256_xor_si256(d0, s0));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32), _mm256_xor_si256(d1, s1));
}

static uint64_t avx2_gfni_or_reduce_64(const uint8_t* src64) noexcept {
    const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64));
    const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64 + 32));
    const __m256i o = _mm256_or_si256(s0, s1);
    return _mm256_testz_si256(o, o) ? 0u : 1u;
}

static inline void avx2_transpose_8x64_inline(uint8_t* rows_8x64) noexcept {
    const __m256i m55 = _mm256_set1_epi8(0x55);
    const __m256i m33 = _mm256_set1_epi8(0x33);
    const __m256i m0F = _mm256_set1_epi8(0x0F);

    for (size_t half = 0u; half < 64u; half += 32u) {
        __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 0u * 64u + half));
        __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 1u * 64u + half));
        __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 2u * 64u + half));
        __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 3u * 64u + half));
        __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 4u * 64u + half));
        __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 5u * 64u + half));
        __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 6u * 64u + half));
        __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows_8x64 + 7u * 64u + half));

        {
            __m256i t;
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r0, 1), r1), m55);
            r1 = _mm256_xor_si256(r1, t); r0 = _mm256_xor_si256(r0, _mm256_slli_epi16(t, 1));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r2, 1), r3), m55);
            r3 = _mm256_xor_si256(r3, t); r2 = _mm256_xor_si256(r2, _mm256_slli_epi16(t, 1));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r4, 1), r5), m55);
            r5 = _mm256_xor_si256(r5, t); r4 = _mm256_xor_si256(r4, _mm256_slli_epi16(t, 1));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r6, 1), r7), m55);
            r7 = _mm256_xor_si256(r7, t); r6 = _mm256_xor_si256(r6, _mm256_slli_epi16(t, 1));
        }
        {
            __m256i t;
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r0, 2), r2), m33);
            r2 = _mm256_xor_si256(r2, t); r0 = _mm256_xor_si256(r0, _mm256_slli_epi16(t, 2));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r1, 2), r3), m33);
            r3 = _mm256_xor_si256(r3, t); r1 = _mm256_xor_si256(r1, _mm256_slli_epi16(t, 2));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r4, 2), r6), m33);
            r6 = _mm256_xor_si256(r6, t); r4 = _mm256_xor_si256(r4, _mm256_slli_epi16(t, 2));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r5, 2), r7), m33);
            r7 = _mm256_xor_si256(r7, t); r5 = _mm256_xor_si256(r5, _mm256_slli_epi16(t, 2));
        }
        {
            __m256i t;
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r0, 4), r4), m0F);
            r4 = _mm256_xor_si256(r4, t); r0 = _mm256_xor_si256(r0, _mm256_slli_epi16(t, 4));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r1, 4), r5), m0F);
            r5 = _mm256_xor_si256(r5, t); r1 = _mm256_xor_si256(r1, _mm256_slli_epi16(t, 4));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r2, 4), r6), m0F);
            r6 = _mm256_xor_si256(r6, t); r2 = _mm256_xor_si256(r2, _mm256_slli_epi16(t, 4));
            t = _mm256_and_si256(_mm256_xor_si256(_mm256_srli_epi16(r3, 4), r7), m0F);
            r7 = _mm256_xor_si256(r7, t); r3 = _mm256_xor_si256(r3, _mm256_slli_epi16(t, 4));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 0u * 64u + half), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 1u * 64u + half), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 2u * 64u + half), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 3u * 64u + half), r3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 4u * 64u + half), r4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 5u * 64u + half), r5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 6u * 64u + half), r6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows_8x64 + 7u * 64u + half), r7);
    }
}

static void avx2_gfni_transpose_8x64(uint8_t* rows_8x64) noexcept {
    avx2_transpose_8x64_inline(rows_8x64);
}

static void avx2_gfni_panel_matvec_impl(uint8_t* dst_transposed,
                                        const uint8_t* src_transposed,
                                        const uint64_t* gfni_blocks,
                                        uint32_t out_blocks,
                                        uint32_t in_blocks,
                                        bool accumulate_dst) noexcept {
    for (uint32_t bi = 0u; bi < out_blocks; ++bi) {
        uint8_t* dst_blk = dst_transposed + static_cast<size_t>(bi) * 512u;
        const uint64_t* row_mats = gfni_blocks + static_cast<size_t>(bi) * in_blocks;

        for (size_t half = 0u; half < 64u; half += 32u) {
            __m256i a0, a1, a2, a3, a4, a5, a6, a7;
            if (accumulate_dst) {
                a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 0u * 64u + half));
                a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 1u * 64u + half));
                a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 2u * 64u + half));
                a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 3u * 64u + half));
                a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 4u * 64u + half));
                a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 5u * 64u + half));
                a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 6u * 64u + half));
                a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_blk + 7u * 64u + half));
            } else {
                a0 = _mm256_setzero_si256(); a1 = _mm256_setzero_si256();
                a2 = _mm256_setzero_si256(); a3 = _mm256_setzero_si256();
                a4 = _mm256_setzero_si256(); a5 = _mm256_setzero_si256();
                a6 = _mm256_setzero_si256(); a7 = _mm256_setzero_si256();
            }

            for (uint32_t bj = 0u; bj < in_blocks; ++bj) {
                const uint64_t mat = row_mats[bj];
                if (mat == 0u) continue;
                const __m256i vm = _mm256_set1_epi64x(static_cast<long long>(mat));
                const uint8_t* sb = src_transposed + static_cast<size_t>(bj) * 512u + half;
                a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 0u * 64u)), vm, 0));
                a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 1u * 64u)), vm, 0));
                a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 2u * 64u)), vm, 0));
                a3 = _mm256_xor_si256(a3, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 3u * 64u)), vm, 0));
                a4 = _mm256_xor_si256(a4, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 4u * 64u)), vm, 0));
                a5 = _mm256_xor_si256(a5, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 5u * 64u)), vm, 0));
                a6 = _mm256_xor_si256(a6, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 6u * 64u)), vm, 0));
                a7 = _mm256_xor_si256(a7, _mm256_gf2p8affine_epi64_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 7u * 64u)), vm, 0));
            }

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 0u * 64u + half), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 1u * 64u + half), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 2u * 64u + half), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 3u * 64u + half), a3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 4u * 64u + half), a4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 5u * 64u + half), a5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 6u * 64u + half), a6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + 7u * 64u + half), a7);
        }
    }
}

static void avx2_gfni_panel_matvec_64(uint8_t* dst_transposed,
                                      const uint8_t* src_transposed,
                                      const uint64_t* gfni_blocks,
                                      uint32_t out_blocks,
                                      uint32_t in_blocks) noexcept {
    avx2_gfni_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, false);
}

static void avx2_gfni_panel_matvec_xor_64(uint8_t* dst_transposed,
                                          const uint8_t* src_transposed,
                                          const uint64_t* gfni_blocks,
                                          uint32_t out_blocks,
                                          uint32_t in_blocks) noexcept {
    avx2_gfni_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, true);
}

static inline __m256i avx2_gf64_mul_vec(__m256i va, __m256i vb, __m256i vpoly) noexcept {
    const __m256i p0 = _mm256_clmulepi64_epi128(va, vb, 0x00);
    const __m256i p1 = _mm256_clmulepi64_epi128(va, vb, 0x11);

    const __m256i f0a = _mm256_clmulepi64_epi128(p0, vpoly, 0x01);
    const __m256i f0b = _mm256_clmulepi64_epi128(f0a, vpoly, 0x01);
    const __m256i r0  = _mm256_xor_si256(p0, _mm256_xor_si256(f0a, f0b));

    const __m256i f1a = _mm256_clmulepi64_epi128(p1, vpoly, 0x01);
    const __m256i f1b = _mm256_clmulepi64_epi128(f1a, vpoly, 0x01);
    const __m256i r1  = _mm256_xor_si256(p1, _mm256_xor_si256(f1a, f1b));

    return _mm256_unpacklo_epi64(r0, r1);
}

static inline __m256i avx2_gf64_xt_vec(__m256i va, __m256i vzero, __m256i vpoly) noexcept {
    const __m256i sign = _mm256_cmpgt_epi64(vzero, va);
    const __m256i shl  = _mm256_add_epi64(va, va);
    return _mm256_xor_si256(shl, _mm256_and_si256(sign, vpoly));
}

static void avx2_gfni_gf64_mul_64(uint8_t* dst64, const uint8_t* src64, uint64_t scalar) noexcept {
    const __m256i vb = _mm256_set1_epi64x(static_cast<long long>(scalar));
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);
    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64));
    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64 + 32));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64), avx2_gf64_mul_vec(a0, vb, vpoly));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32), avx2_gf64_mul_vec(a1, vb, vpoly));
}

static void avx2_gfni_gf64_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);
    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64));
    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64 + 32));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64), avx2_gf64_xt_vec(a0, vzero, vpoly));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32), avx2_gf64_xt_vec(a1, vzero, vpoly));
}

static void avx2_gfni_gf64_xt_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);
    const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst64));
    const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst64 + 32));
    const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64));
    const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64 + 32));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64),
                        _mm256_xor_si256(avx2_gf64_xt_vec(d0, vzero, vpoly), s0));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32),
                        _mm256_xor_si256(avx2_gf64_xt_vec(d1, vzero, vpoly), s1));
}

static void avx2_gfni_gf64_xor_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);
    const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst64));
    const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst64 + 32));
    const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64));
    const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src64 + 32));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64),
                        _mm256_xor_si256(d0, avx2_gf64_xt_vec(s0, vzero, vpoly)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32),
                        _mm256_xor_si256(d1, avx2_gf64_xt_vec(s1, vzero, vpoly)));
}

// ============================================================================
// Cycle-1 Coarse-Grained AVX2 + GFNI + VPCLMULQDQ Leaves (VEX.256 only)
// ============================================================================

static inline __m256i avx2_rotl64(__m256i v, int k) noexcept {
    return _mm256_or_si256(_mm256_slli_epi64(v, k), _mm256_srli_epi64(v, 64 - k));
}

static inline void avx2_sipround(__m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
    v0 = _mm256_add_epi64(v0, v1);
    v1 = _mm256_xor_si256(avx2_rotl64(v1, 13), v0);
    v0 = _mm256_shuffle_epi32(v0, 0xB1);
    v2 = _mm256_add_epi64(v2, v3);
    v3 = _mm256_xor_si256(avx2_rotl64(v3, 16), v2);
    v0 = _mm256_add_epi64(v0, v3);
    v3 = _mm256_xor_si256(avx2_rotl64(v3, 21), v0);
    v2 = _mm256_add_epi64(v2, v1);
    v1 = _mm256_xor_si256(avx2_rotl64(v1, 17), v2);
    v2 = _mm256_shuffle_epi32(v2, 0xB1);
}

static inline uint64_t scalar_rotl64_avx2(uint64_t x, uint32_t b) noexcept {
    return (x << b) | (x >> (64u - b));
}

static void avx2_gfni_siphash24_batch(uint64_t k0,
                                      uint64_t k1,
                                      const uint64_t* msgs,
                                      uint64_t* outs,
                                      size_t count) noexcept {
    const uint64_t iv0_s = 0x736f6d6570736575ULL ^ k0;
    const uint64_t iv1_s = 0x646f72616e646f6dULL ^ k1;
    const uint64_t iv2_s = 0x6c7967656e657261ULL ^ k0;
    const uint64_t iv3_s = 0x7465646279746573ULL ^ k1;
    const __m256i iv0 = _mm256_set1_epi64x(static_cast<long long>(iv0_s));
    const __m256i iv1 = _mm256_set1_epi64x(static_cast<long long>(iv1_s));
    const __m256i iv2 = _mm256_set1_epi64x(static_cast<long long>(iv2_s));
    const __m256i iv3 = _mm256_set1_epi64x(static_cast<long long>(iv3_s));
    const __m256i vb  = _mm256_set1_epi64x(static_cast<long long>(uint64_t{8u} << 56u));
    const __m256i vff = _mm256_set1_epi64x(0xFFLL);

    size_t i = 0u;
    for (; i + 4u <= count; i += 4u) {
        const __m256i m = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(msgs + i));
        __m256i v0 = iv0, v1 = iv1, v2 = iv2, v3 = _mm256_xor_si256(iv3, m);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        v0 = _mm256_xor_si256(v0, m);
        v3 = _mm256_xor_si256(v3, vb);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        v0 = _mm256_xor_si256(v0, vb);
        v2 = _mm256_xor_si256(v2, vff);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        const __m256i outv = _mm256_xor_si256(_mm256_xor_si256(v0, v1), _mm256_xor_si256(v2, v3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(outs + i), outv);
    }
    const uint64_t b = uint64_t{8u} << 56u;
    for (; i < count; ++i) {
        const uint64_t m = msgs[i];
        uint64_t v0 = iv0_s, v1 = iv1_s, v2 = iv2_s, v3 = iv3_s ^ m;
        auto sr = [&]() noexcept {
            v0 += v1; v1 = scalar_rotl64_avx2(v1, 13u) ^ v0; v0 = scalar_rotl64_avx2(v0, 32u);
            v2 += v3; v3 = scalar_rotl64_avx2(v3, 16u) ^ v2;
            v0 += v3; v3 = scalar_rotl64_avx2(v3, 21u) ^ v0;
            v2 += v1; v1 = scalar_rotl64_avx2(v1, 17u) ^ v2; v2 = scalar_rotl64_avx2(v2, 32u);
        };
        sr(); sr(); v0 ^= m;
        v3 ^= b; sr(); sr(); v0 ^= b;
        v2 ^= 0xFFULL; sr(); sr(); sr(); sr();
        outs[i] = v0 ^ v1 ^ v2 ^ v3;
    }
}

static void avx2_gfni_siphash24_counter_batch(uint64_t k0,
                                              uint64_t k1,
                                              uint64_t ctr_start,
                                              uint64_t* outs,
                                              size_t count) noexcept {
    const uint64_t iv0_s = 0x736f6d6570736575ULL ^ k0;
    const uint64_t iv1_s = 0x646f72616e646f6dULL ^ k1;
    const uint64_t iv2_s = 0x6c7967656e657261ULL ^ k0;
    const uint64_t iv3_s = 0x7465646279746573ULL ^ k1;
    const __m256i iv0 = _mm256_set1_epi64x(static_cast<long long>(iv0_s));
    const __m256i iv1 = _mm256_set1_epi64x(static_cast<long long>(iv1_s));
    const __m256i iv2 = _mm256_set1_epi64x(static_cast<long long>(iv2_s));
    const __m256i iv3 = _mm256_set1_epi64x(static_cast<long long>(iv3_s));
    const __m256i vb  = _mm256_set1_epi64x(static_cast<long long>(uint64_t{8u} << 56u));
    const __m256i vff = _mm256_set1_epi64x(0xFFLL);
    const __m256i v4  = _mm256_set1_epi64x(4);
    __m256i m = _mm256_setr_epi64x(
        static_cast<long long>(ctr_start + 0u), static_cast<long long>(ctr_start + 1u),
        static_cast<long long>(ctr_start + 2u), static_cast<long long>(ctr_start + 3u));

    size_t i = 0u;
    for (; i + 4u <= count; i += 4u) {
        __m256i v0 = iv0, v1 = iv1, v2 = iv2, v3 = _mm256_xor_si256(iv3, m);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        v0 = _mm256_xor_si256(v0, m);
        v3 = _mm256_xor_si256(v3, vb);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        v0 = _mm256_xor_si256(v0, vb);
        v2 = _mm256_xor_si256(v2, vff);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        avx2_sipround(v0, v1, v2, v3);
        const __m256i outv = _mm256_xor_si256(_mm256_xor_si256(v0, v1), _mm256_xor_si256(v2, v3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(outs + i), outv);
        m = _mm256_add_epi64(m, v4);
    }
    const uint64_t b = uint64_t{8u} << 56u;
    for (; i < count; ++i) {
        const uint64_t mv = ctr_start + i;
        uint64_t v0 = iv0_s, v1 = iv1_s, v2 = iv2_s, v3 = iv3_s ^ mv;
        auto sr = [&]() noexcept {
            v0 += v1; v1 = scalar_rotl64_avx2(v1, 13u) ^ v0; v0 = scalar_rotl64_avx2(v0, 32u);
            v2 += v3; v3 = scalar_rotl64_avx2(v3, 16u) ^ v2;
            v0 += v3; v3 = scalar_rotl64_avx2(v3, 21u) ^ v0;
            v2 += v1; v1 = scalar_rotl64_avx2(v1, 17u) ^ v2; v2 = scalar_rotl64_avx2(v2, 32u);
        };
        sr(); sr(); v0 ^= mv;
        v3 ^= b; sr(); sr(); v0 ^= b;
        v2 ^= 0xFFULL; sr(); sr(); sr(); sr();
        outs[i] = v0 ^ v1 ^ v2 ^ v3;
    }
}

static void avx2_gfni_sample_pc_support_retry0(uint64_t sup_k0,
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
    size_t rej_cnt = 0u;
    const __m256i iv0 = _mm256_set1_epi64x(static_cast<long long>(0x736f6d6570736575ULL ^ sup_k0));
    const __m256i iv1 = _mm256_set1_epi64x(static_cast<long long>(0x646f72616e646f6dULL ^ sup_k1));
    const __m256i iv2 = _mm256_set1_epi64x(static_cast<long long>(0x6c7967656e657261ULL ^ sup_k0));
    const __m256i iv3 = _mm256_set1_epi64x(static_cast<long long>(0x7465646279746573ULL ^ sup_k1));
    const __m256i vb  = _mm256_set1_epi64x(static_cast<long long>(uint64_t{8u} << 56u));
    const __m256i vff = _mm256_set1_epi64x(0xFFLL);
    const __m256i vhi_bit = _mm256_set1_epi64x(static_cast<long long>(uint64_t{1u} << 32u));
    const __m256i vseq = _mm256_setr_epi64x(0, 1, 2, 3);

    const uint64_t w_pow = uint64_t{1u} << draw_w;
    const uint64_t w_mask = w_pow - 1u;
    const uint32_t bases[2] = {0u, a};
    const uint32_t pops[2]  = {a, p};

    // Precompute exact rejection thresholds for all possible R_t values (zero DIVs in loop!)
    uint64_t th_a[6], th_p[5];
    for (uint32_t d = 0u; d < 6u; ++d) th_a[d] = w_pow % static_cast<uint64_t>(a - d);
    for (uint32_t d = 0u; d < 5u; ++d) th_p[d] = (p > d) ? (w_pow % static_cast<uint64_t>(p - d)) : 0u;

    auto decode_one = [&](size_t idx, uint64_t lo, uint64_t hi) noexcept {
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
        uint16_t* dst = out_supp + idx * max_supp_deg;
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
            out_reject_indices[rej_cnt++] = static_cast<uint32_t>(idx);
        }
    };

    size_t i = 0u;
    for (; i + 4u <= count; i += 4u) {
        const __m256i ids = (pkt_ids != nullptr)
            ? _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pkt_ids + i)))
            : _mm256_add_epi64(_mm256_set1_epi64x(static_cast<long long>(id_base + i)), vseq);
        const __m256i m0 = ids;
        const __m256i m1 = _mm256_or_si256(ids, vhi_bit);
        __m256i a0 = iv0, a1 = iv1, a2 = iv2, a3 = _mm256_xor_si256(iv3, m0);
        __m256i b0 = iv0, b1 = iv1, b2 = iv2, b3 = _mm256_xor_si256(iv3, m1);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        a0 = _mm256_xor_si256(a0, m0); b0 = _mm256_xor_si256(b0, m1);
        a3 = _mm256_xor_si256(a3, vb); b3 = _mm256_xor_si256(b3, vb);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        a0 = _mm256_xor_si256(a0, vb); b0 = _mm256_xor_si256(b0, vb);
        a2 = _mm256_xor_si256(a2, vff); b2 = _mm256_xor_si256(b2, vff);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        avx2_sipround(a0, a1, a2, a3); avx2_sipround(b0, b1, b2, b3);
        alignas(32) uint64_t lo[4], hi[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lo),
                           _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(hi),
                           _mm256_xor_si256(_mm256_xor_si256(b0, b1), _mm256_xor_si256(b2, b3)));
        for (uint32_t l = 0u; l < 4u; ++l) decode_one(i + l, lo[l], hi[l]);
    }
    if (i < count) {
        const size_t rem = count - i;
        uint64_t msgs[8], outs[8];
        for (size_t b = 0u; b < rem; ++b) {
            const uint32_t id = (pkt_ids != nullptr)
                ? pkt_ids[i + b]
                : (id_base + static_cast<uint32_t>(i + b));
            msgs[2u * b + 0u] = static_cast<uint64_t>(id);
            msgs[2u * b + 1u] = static_cast<uint64_t>(id) | (uint64_t{1u} << 32u);
        }
        avx2_gfni_siphash24_batch(sup_k0, sup_k1, msgs, outs, 2u * rem);
        for (size_t b = 0u; b < rem; ++b) decode_one(i + b, outs[2u * b], outs[2u * b + 1u]);
    }
    *out_reject_count = rej_cnt;
}

static inline void avx2_get_plan_row(const SparseStripPlan& plan,
                                     uint32_t row,
                                     const uint16_t** out_ptr,
                                     uint32_t* out_len) noexcept {
    if (row < plan.pkt_count) {
        if (plan.rx_offsets == nullptr) {
            const uint16_t* p = plan.rx_supp + static_cast<size_t>(row) * plan.max_supp_deg;
            *out_ptr = p;
            *out_len = (plan.max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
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

static inline void avx2_xor_u64_words(uint64_t* dst, const uint64_t* src, uint32_t words) noexcept {
    uint32_t w = 0u;
    for (; w + 4u <= words; w += 4u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + w));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + w));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w), _mm256_xor_si256(a, b));
    }
    for (; w < words; ++w) {
        dst[w] ^= src[w];
    }
}

static void avx2_gfni_symbolic_f_and_h(const SparseStripPlan* plan,
                                       uint64_t* F,
                                       uint64_t* H_aug,
                                       uint32_t u_words,
                                       uint32_t row_words) noexcept {
    const uint32_t p0 = plan->p0;
    const uint32_t q  = plan->q;
    if (u_words == 5u || u_words == 6u) {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = plan->C[step];
            const uint16_t row = plan->O[step];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx2_get_plan_row(*plan, row, &rcols, &rlen);
            const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
            __m256i a0 = _mm256_setzero_si256();
            __m128i a1 = _mm_setzero_si128();
            uint64_t a4 = 0u;
            for (uint32_t t = 0u; t < non_piv; ++t) {
                const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                if (u_words == 6u) a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4u)));
                else a4 ^= src[4];
            }
            uint64_t* dst = F + static_cast<size_t>(piv_col) * u_words;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), a0);
            if (u_words == 6u) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u), a1);
            else dst[4] = a4;
        }
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx2_get_plan_row(*plan, row, &rcols, &rlen);
            __m256i a0 = _mm256_setzero_si256();
            __m128i a1 = _mm_setzero_si128();
            uint64_t a4 = 0u;
            for (uint32_t t = 0u; t < rlen; ++t) {
                const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                if (u_words == 6u) a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4u)));
                else a4 ^= src[4];
            }
            uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hrow), a0);
            if (u_words == 6u) _mm_storeu_si128(reinterpret_cast<__m128i*>(hrow + 4u), a1);
            else hrow[4] = a4;
            hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
        }
        return;
    }
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = plan->C[step];
        const uint16_t row = plan->O[step];
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        avx2_get_plan_row(*plan, row, &rcols, &rlen);
        uint64_t* dst = F + static_cast<size_t>(piv_col) * u_words;
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            avx2_xor_u64_words(dst, F + static_cast<size_t>(rcols[t]) * u_words, u_words);
        }
    }
    for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
        const uint16_t row = plan->O[p0 + m_idx];
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        avx2_get_plan_row(*plan, row, &rcols, &rlen);
        uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
        for (uint32_t t = 0u; t < rlen; ++t) {
            avx2_xor_u64_words(hrow, F + static_cast<size_t>(rcols[t]) * u_words, u_words);
        }
        hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
    }
}

static inline void avx2_xor_copy_u64_words(uint64_t* dst, const uint64_t* a, const uint64_t* b, uint32_t words) noexcept {
    uint32_t w = 0u;
    for (; w + 4u <= words; w += 4u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + w)),
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + w))));
    }
    for (; w < words; ++w) dst[w] = a[w] ^ b[w];
}

static uint32_t avx2_gfni_m4ri_rref(uint64_t* H_aug,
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
            if (piv_col_bits == 0u) {
                for (uint32_t r = rank_r; r < q; ++r) {
                    if ((H_aug[static_cast<size_t>(r) * row_words + cw] & cb) != 0u) { piv = r; break; }
                }
            } else {
                for (uint32_t r = rank_r; r < q; ++r) {
                    const uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                    uint64_t bit_val = (rr[cw] >> cs) & 1u;
                    uint32_t pm = piv_col_bits;
                    while (pm != 0u) {
                        const uint32_t p = ctz64_fast(pm);
                        pm &= (pm - 1u);
                        const uint32_t pc = blk_cols[p];
                        bit_val ^= ((rr[pc >> 6u] >> (pc & 63u)) & 1u);
                    }
                    if (bit_val != 0u) { piv = r; break; }
                }
            }
            if (piv == q) {
                if (cw < first_free_word) {
                    first_free_word = cw;
                    if (first_free_word < w_start) w_start = first_free_word;
                }
                ++col;
                continue;
            }
            const uint32_t rem_w = row_words - w_start;
            if (piv != rank_r) {
                uint64_t* ra = H_aug + static_cast<size_t>(rank_r) * row_words + w_start;
                uint64_t* rb = H_aug + static_cast<size_t>(piv) * row_words + w_start;
                for (uint32_t w = 0u; w < rem_w; ++w) {
                    const uint64_t t = ra[w]; ra[w] = rb[w]; rb[w] = t;
                }
            }
            uint64_t* cur = H_aug + static_cast<size_t>(rank_r) * row_words;
            for (uint32_t p = 0u; p < blk_cnt; ++p) {
                const uint32_t pc = blk_cols[p];
                if ((cur[pc >> 6u] & (uint64_t{1u} << (pc & 63u))) != 0u) {
                    const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                    avx2_xor_u64_words(cur + w_start, pr + w_start, rem_w);
                }
            }
            for (uint32_t p = 0u; p < blk_cnt; ++p) {
                uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                if ((pr[cw] & cb) != 0u) {
                    avx2_xor_u64_words(pr + w_start, cur + w_start, rem_w);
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
            const uint32_t bit = ctz64_fast(idx);
            const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + bit) * row_words + w_start;
            avx2_xor_copy_u64_words(
                m4ri_tbl + static_cast<size_t>(cur_g) * rem_w,
                m4ri_tbl + static_cast<size_t>(prev_g) * rem_w, pr, rem_w);
            prev_g = cur_g;
        }

        const uint32_t blk_row_end = blk_row_start + blk_cnt;
        const bool contig = (blk_cols[blk_cnt - 1u] == blk_cols[0] + blk_cnt - 1u) &&
                            ((blk_cols[0] >> 6u) == (blk_cols[blk_cnt - 1u] >> 6u));
        const uint32_t cw0 = blk_cols[0] >> 6u;
        const uint32_t cs0 = blk_cols[0] & 63u;
        const uint32_t kmask = tbl_sz - 1u;
        auto sweep_range = [&](uint32_t r_beg, uint32_t r_end) noexcept {
            if (contig) {
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                    const uint32_t nib = static_cast<uint32_t>((rr[cw0] >> cs0) & kmask);
                    if (nib != 0u) avx2_xor_u64_words(rr + w_start, m4ri_tbl + static_cast<size_t>(nib) * rem_w, rem_w);
                }
            } else {
                uint32_t cws[6], css[6];
                for (uint32_t b = 0u; b < blk_cnt; ++b) { cws[b] = blk_cols[b] >> 6u; css[b] = blk_cols[b] & 63u; }
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                    uint32_t nib = 0u;
                    for (uint32_t b = 0u; b < blk_cnt; ++b) nib |= static_cast<uint32_t>((rr[cws[b]] >> css[b]) & 1u) << b;
                    if (nib != 0u) avx2_xor_u64_words(rr + w_start, m4ri_tbl + static_cast<size_t>(nib) * rem_w, rem_w);
                }
            }
        };
        sweep_range(0u, blk_row_start);
        sweep_range(blk_row_end, q);
    }
    return rank_r;
}

static void avx2_gfni_reverse_tag_prop_96(const SparseStripPlan* plan,
                                          const Tag96* tag_R,
                                          Tag96* TT) noexcept {
    const uint32_t n = plan->n;
    const uint32_t m = plan->m;
    const uint32_t p0 = plan->p0;
    const uint32_t pkt_count = plan->pkt_count;

    const Tag96* r0_tbl = tag_R;
    const Tag96* r1_tbl = tag_R + m;
    const Tag96* r2_tbl = tag_R + static_cast<size_t>(2u * m);
    Tag96* tt = TT;
    auto ld128 = [](const Tag96* p) noexcept -> __m128i {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    };
    auto st128 = [](Tag96* p, __m128i v) noexcept {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    };
    auto xor128 = [&](uint32_t idx, __m128i v) noexcept {
        Tag96* p = tt + idx;
        st128(p, _mm_xor_si128(ld128(p), v));
    };
    const uint8_t* tc = plan->tag_coords_3;
    for (uint32_t c = 0u; c < n; ++c) {
        const __m128i a = ld128(r0_tbl + tc[0]);
        const __m128i b = ld128(r1_tbl + tc[1]);
        const __m128i d = ld128(r2_tbl + tc[2]);
        st128(tt + c, _mm_xor_si128(_mm_xor_si128(a, b), d));
        tc += 3u;
    }

    if (plan->rx_offsets == nullptr && plan->max_supp_deg == 5u) {
        const uint16_t* C = plan->C;
        const uint16_t* O = plan->O;
        const uint16_t* rx = plan->rx_supp;
        const uint32_t* pre_off = plan->pre_offsets;
        const uint16_t* pre_cols = plan->pre_cols;
        for (uint32_t step = p0; step > 0u; --step) {
            const uint32_t k_idx = step - 1u;
            const __m128i tj = ld128(tt + C[k_idx]);
            const uint16_t row = O[k_idx];
            if (row < pkt_count) {
                const uint16_t* cs = rx + static_cast<size_t>(row) * 5u;
                xor128(cs[0], tj);
                xor128(cs[1], tj);
                xor128(cs[2], tj);
                xor128(cs[3], tj);
            } else {
                const uint32_t pr = row - pkt_count;
                const uint32_t beg = pre_off[pr];
                const uint32_t end = pre_off[pr + 1u];
                const uint32_t last = (end > beg) ? (end - 1u) : beg;
                for (uint32_t idx = beg; idx < last; ++idx) {
                    xor128(pre_cols[idx], tj);
                }
            }
        }
        return;
    }

    for (uint32_t step = p0; step > 0u; --step) {
        const uint32_t k_idx = step - 1u;
        const __m128i tj = ld128(tt + plan->C[k_idx]);
        const uint16_t row = plan->O[k_idx];
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        avx2_get_plan_row(*plan, row, &rcols, &rlen);
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            xor128(rcols[t], tj);
        }
    }
}

static void avx2_gfni_m4ri_nibble_sweep(uint64_t* H_aug,
                                        const uint64_t* m4ri_tbl,
                                        uint32_t q,
                                        uint32_t row_words,
                                        uint32_t blk_row_start,
                                        uint32_t blk_cnt,
                                        const uint32_t blk_cols[4]) noexcept {
    if (q == 0u || blk_cnt == 0u) return;
    const uint32_t blk_row_end = blk_row_start + blk_cnt;
    if (blk_cnt == 4u) {
        const uint32_t cw0 = blk_cols[0] >> 6u, cs0 = blk_cols[0] & 63u;
        const uint32_t cw1 = blk_cols[1] >> 6u, cs1 = blk_cols[1] & 63u;
        const uint32_t cw2 = blk_cols[2] >> 6u, cs2 = blk_cols[2] & 63u;
        const uint32_t cw3 = blk_cols[3] >> 6u, cs3 = blk_cols[3] & 63u;
        auto sweep_range = [&](uint32_t r_beg, uint32_t r_end) noexcept {
            for (uint32_t r = r_beg; r < r_end; ++r) {
                uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                const uint32_t nib =
                    static_cast<uint32_t>((rr[cw0] >> cs0) & 1u) |
                    (static_cast<uint32_t>((rr[cw1] >> cs1) & 1u) << 1u) |
                    (static_cast<uint32_t>((rr[cw2] >> cs2) & 1u) << 2u) |
                    (static_cast<uint32_t>((rr[cw3] >> cs3) & 1u) << 3u);
                if (nib != 0u) {
                    avx2_xor_u64_words(rr, m4ri_tbl + static_cast<size_t>(nib) * row_words, row_words);
                }
            }
        };
        sweep_range(0u, blk_row_start);
        sweep_range(blk_row_end, q);
        return;
    }

    const uint32_t cw0 = blk_cols[0] >> 6u, cs0 = blk_cols[0] & 63u;
    const uint32_t cw1 = (blk_cnt > 1u) ? (blk_cols[1] >> 6u) : 0u;
    const uint32_t cs1 = (blk_cnt > 1u) ? (blk_cols[1] & 63u) : 0u;
    const uint32_t cw2 = (blk_cnt > 2u) ? (blk_cols[2] >> 6u) : 0u;
    const uint32_t cs2 = (blk_cnt > 2u) ? (blk_cols[2] & 63u) : 0u;
    auto sweep_tail = [&](uint32_t r_beg, uint32_t r_end) noexcept {
        for (uint32_t r = r_beg; r < r_end; ++r) {
            uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
            uint32_t nib = static_cast<uint32_t>((rr[cw0] >> cs0) & 1u);
            if (blk_cnt > 1u) nib |= static_cast<uint32_t>((rr[cw1] >> cs1) & 1u) << 1u;
            if (blk_cnt > 2u) nib |= static_cast<uint32_t>((rr[cw2] >> cs2) & 1u) << 2u;
            if (nib != 0u) {
                avx2_xor_u64_words(rr, m4ri_tbl + static_cast<size_t>(nib) * row_words, row_words);
            }
        }
    };
    sweep_tail(0u, blk_row_start);
    sweep_tail(blk_row_end, q);
}

static bool avx2_execute_pencil_64_inline(const PencilSchedule* sched,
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
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);

    if (f == 0u) {
        __m256i acc = vzero;
        for (uint32_t r = 0u; r < h; ++r) {
            const uint8_t* p = rhs_h_x64 + static_cast<size_t>(r) * 64u;
            acc = _mm256_or_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
            acc = _mm256_or_si256(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
        }
        return _mm256_testz_si256(acc, acc) != 0;
    }

    uint8_t* r_cur = scratch64;
    uint8_t* y_buf = scratch64 + static_cast<size_t>(h) * 64u;
    std::memcpy(r_cur, rhs_h_x64, static_cast<size_t>(h) * 64u);
    std::memset(out_x_f_x64, 0, static_cast<size_t>(f) * 64u);

    for (uint32_t k = 0u; k < num_rec; ++k) {
        const uint8_t* pv = r_cur + static_cast<size_t>(sched->rec_piv_row[k]) * 64u;
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pv));
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pv + 32));
        uint64_t em = sched->row_map[k];
        while (em != 0u) {
            const uint32_t r = ctz64_fast(em);
            em &= (em - 1u);
            uint8_t* dst = r_cur + static_cast<size_t>(r) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)), p0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32)), p1));
        }
    }

    if (m > 0u) {
        for (uint32_t j = 0u; j < m; ++j) {
            __m256i a0 = vzero, a1 = vzero;
            uint64_t lm = sched->row_map[num_rec + j];
            while (lm != 0u) {
                const uint32_t r = ctz64_fast(lm);
                lm &= (lm - 1u);
                const uint8_t* s = r_cur + static_cast<size_t>(r) * 64u;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
            }
            uint8_t* dst = y_buf + static_cast<size_t>(j) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
        }

        for (uint32_t ci = sched->num_chains; ci > 0u; --ci) {
            const KrylovChain& ch = sched->chains[ci - 1u];
            const uint64_t dep_mask = ch.desc & kMask48;
            const uint32_t start = static_cast<uint32_t>((ch.desc >> 48u) & 0x3Fu);
            const uint32_t len   = static_cast<uint32_t>((ch.desc >> 54u) & 0x3Fu);

            const uint8_t* p_last = y_buf + static_cast<size_t>(start + len - 1u) * 64u;
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_last));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_last + 32));
            for (uint32_t j = len - 1u; j > 0u; --j) {
                const uint8_t* pj = y_buf + static_cast<size_t>(start + j - 1u) * 64u;
                a0 = _mm256_xor_si256(avx2_gf64_xt_vec(a0, vzero, vpoly),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pj)));
                a1 = _mm256_xor_si256(avx2_gf64_xt_vec(a1, vzero, vpoly),
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pj + 32)));
            }
            const __m256i vinv = _mm256_set1_epi64x(static_cast<long long>(ch.p_theta_inv));
            const __m256i ul0 = avx2_gf64_mul_vec(a0, vinv, vpoly);
            const __m256i ul1 = avx2_gf64_mul_vec(a1, vinv, vpoly);

            uint64_t earlier = dep_mask & ((uint64_t{1u} << start) - 1u);
            while (earlier != 0u) {
                const uint32_t i = ctz64_fast(earlier);
                earlier &= (earlier - 1u);
                uint8_t* dst = y_buf + static_cast<size_t>(i) * 64u;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)), ul0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32),
                                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32)), ul1));
            }

            __m256i u0 = ul0, u1 = ul1;
            for (uint32_t j = len - 1u; j > 0u; --j) {
                uint8_t* sj = y_buf + static_cast<size_t>(start + j) * 64u;
                __m256i n0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj)),
                                              avx2_gf64_xt_vec(u0, vzero, vpoly));
                __m256i n1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sj + 32)),
                                              avx2_gf64_xt_vec(u1, vzero, vpoly));
                if (((dep_mask >> (start + j)) & 1u) != 0u) {
                    n0 = _mm256_xor_si256(n0, ul0);
                    n1 = _mm256_xor_si256(n1, ul1);
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sj), u0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sj + 32), u1);
                u0 = n0; u1 = n1;
            }
            uint8_t* s0 = y_buf + static_cast<size_t>(start) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(s0), u0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(s0 + 32), u1);
        }

        for (uint32_t j = 0u; j < m; ++j) {
            __m256i a0 = vzero, a1 = vzero;
            uint64_t wm = sched->col_map[num_rec + j];
            while (wm != 0u) {
                const uint32_t c = ctz64_fast(wm);
                wm &= (wm - 1u);
                const uint8_t* s = y_buf + static_cast<size_t>(c) * 64u;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
            }
            uint8_t* dst = out_x_f_x64 + static_cast<size_t>(sched->core_col_map[j]) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
        }
    }

    for (uint32_t k = num_rec; k > 0u; --k) {
        const uint32_t step = k - 1u;
        const uint8_t* rp = r_cur + static_cast<size_t>(sched->rec_piv_row[step]) * 64u;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + 32));
        uint64_t am = sched->upper_A[step];
        while (am != 0u) {
            const uint32_t c = ctz64_fast(am);
            am &= (am - 1u);
            const uint8_t* s = out_x_f_x64 + static_cast<size_t>(c) * 64u;
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
        }
        uint64_t bm = sched->upper_B[step];
        if (bm != 0u) {
            __m256i b0 = vzero, b1 = vzero;
            while (bm != 0u) {
                const uint32_t c = ctz64_fast(bm);
                bm &= (bm - 1u);
                const uint8_t* s = out_x_f_x64 + static_cast<size_t>(c) * 64u;
                b0 = _mm256_xor_si256(b0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
                b1 = _mm256_xor_si256(b1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
            }
            a0 = _mm256_xor_si256(a0, avx2_gf64_xt_vec(b0, vzero, vpoly));
            a1 = _mm256_xor_si256(a1, avx2_gf64_xt_vec(b1, vzero, vpoly));
        }
        uint64_t vm = sched->col_map[step];
        while (vm != 0u) {
            const uint32_t c = ctz64_fast(vm);
            vm &= (vm - 1u);
            uint8_t* dst = out_x_f_x64 + static_cast<size_t>(c) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)), a0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32)), a1));
        }
    }

    __m256i err = vzero;
    for (uint32_t r = 0u; r < h; ++r) {
        const uint8_t* rp = rhs_h_x64 + static_cast<size_t>(r) * 64u;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + 32));
        uint64_t am = orig_A[r];
        while (am != 0u) {
            const uint32_t c = ctz64_fast(am);
            am &= (am - 1u);
            const uint8_t* s = out_x_f_x64 + static_cast<size_t>(c) * 64u;
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
        }
        uint64_t bm = orig_B[r];
        if (bm != 0u) {
            __m256i b0 = vzero, b1 = vzero;
            while (bm != 0u) {
                const uint32_t c = ctz64_fast(bm);
                bm &= (bm - 1u);
                const uint8_t* s = out_x_f_x64 + static_cast<size_t>(c) * 64u;
                b0 = _mm256_xor_si256(b0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
                b1 = _mm256_xor_si256(b1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
            }
            a0 = _mm256_xor_si256(a0, avx2_gf64_xt_vec(b0, vzero, vpoly));
            a1 = _mm256_xor_si256(a1, avx2_gf64_xt_vec(b1, vzero, vpoly));
        }
        err = _mm256_or_si256(err, _mm256_or_si256(a0, a1));
    }
    return _mm256_testz_si256(err, err) != 0;
}

static bool avx2_gfni_execute_pencil_64(const PencilSchedule* sched,
                                        const uint64_t* orig_A,
                                        const uint64_t* orig_B,
                                        const uint8_t* rhs_h_x64,
                                        uint8_t* out_x_f_x64,
                                        uint8_t* scratch64) noexcept {
    return avx2_execute_pencil_64_inline(sched, orig_A, orig_B, rhs_h_x64, out_x_f_x64, scratch64);
}

static bool avx2_execute_pencil_64_panels_inline(const PencilSchedule* sched,
                                                 const PencilGfniPanels* panels,
                                                 const uint64_t* orig_A,
                                                 const uint64_t* orig_B,
                                                 const uint8_t* rhs_h_x64,
                                                 uint8_t* out_x_f_x64,
                                                 uint8_t* scratch64) noexcept {
    if (panels == nullptr || panels->valid == 0u || sched->valid == 0u ||
        sched->f_cols == 0u || (sched->h_rows & 7u) != 0u || sched->h_rows > 48u) {
        return avx2_execute_pencil_64_inline(sched, orig_A, orig_B, rhs_h_x64, out_x_f_x64, scratch64);
    }
    const uint32_t h = sched->h_rows;
    const uint32_t f = sched->f_cols;
    const uint32_t num_rec = sched->num_rec;
    const uint32_t m = sched->core_dim;
    const uint32_t h_blk = panels->h_blk;
    const uint32_t m_blk = panels->m_blk;
    const uint32_t f_blk = panels->f_blk;
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);

    uint8_t* r_cur = scratch64;
    uint8_t* y_buf = scratch64 + static_cast<size_t>(h_blk) * 512u;
    alignas(32) uint8_t x_tmp[6u * 512u];
    std::memcpy(r_cur, rhs_h_x64, static_cast<size_t>(h) * 64u);

    for (uint32_t k = 0u; k < num_rec; ++k) {
        const uint8_t* pv = r_cur + static_cast<size_t>(sched->rec_piv_row[k]) * 64u;
        const __m256i p0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pv));
        const __m256i p1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pv + 32));
        uint64_t em = sched->row_map[k];
        while (em != 0u) {
            const uint32_t r = ctz64_fast(em);
            em &= (em - 1u);
            uint8_t* dst = r_cur + static_cast<size_t>(r) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst)), p0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst + 32)), p1));
        }
    }

    if (m > 0u) {
        uint8_t* l_src = (num_rec == 0u) ? r_cur : x_tmp;
        if (num_rec > 0u) std::memcpy(x_tmp, r_cur, static_cast<size_t>(h) * 64u);
        for (uint32_t bj = 0u; bj < h_blk; ++bj) avx2_transpose_8x64_inline(l_src + static_cast<size_t>(bj) * 512u);
        avx2_gfni_panel_matvec_impl(y_buf, l_src, panels->L_panels, m_blk, h_blk, false);
        for (uint32_t bi = 0u; bi < m_blk; ++bi) avx2_transpose_8x64_inline(y_buf + static_cast<size_t>(bi) * 512u);

        for (uint32_t ci = sched->num_chains; ci > 0u; --ci) {
            const KrylovChain& ch = sched->chains[ci - 1u];
            const uint64_t dep_mask = ch.desc & kMask48;
            const uint32_t start = static_cast<uint32_t>((ch.desc >> 48u) & 0x3Fu);
            const uint32_t len   = static_cast<uint32_t>((ch.desc >> 54u) & 0x3Fu);
            const uint8_t* p_last = y_buf + static_cast<size_t>(start + len - 1u) * 64u;
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p_last));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p_last + 32));
            for (uint32_t j = len - 1u; j > 0u; --j) {
                const uint8_t* pj = y_buf + static_cast<size_t>(start + j - 1u) * 64u;
                a0 = _mm256_xor_si256(avx2_gf64_xt_vec(a0, vzero, vpoly),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(pj)));
                a1 = _mm256_xor_si256(avx2_gf64_xt_vec(a1, vzero, vpoly),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(pj + 32)));
            }
            const __m256i vinv = _mm256_set1_epi64x(static_cast<long long>(ch.p_theta_inv));
            const __m256i ul0 = avx2_gf64_mul_vec(a0, vinv, vpoly);
            const __m256i ul1 = avx2_gf64_mul_vec(a1, vinv, vpoly);

            uint64_t earlier = dep_mask & ((uint64_t{1u} << start) - 1u);
            while (earlier != 0u) {
                const uint32_t i = ctz64_fast(earlier);
                earlier &= (earlier - 1u);
                uint8_t* dst = y_buf + static_cast<size_t>(i) * 64u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst)), ul0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst + 32)), ul1));
            }
            __m256i u0 = ul0, u1 = ul1;
            for (uint32_t j = len - 1u; j > 0u; --j) {
                uint8_t* sj = y_buf + static_cast<size_t>(start + j) * 64u;
                __m256i n0 = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(sj)),
                                              avx2_gf64_xt_vec(u0, vzero, vpoly));
                __m256i n1 = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(sj + 32)),
                                              avx2_gf64_xt_vec(u1, vzero, vpoly));
                if (((dep_mask >> (start + j)) & 1u) != 0u) {
                    n0 = _mm256_xor_si256(n0, ul0);
                    n1 = _mm256_xor_si256(n1, ul1);
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(sj), u0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(sj + 32), u1);
                u0 = n0; u1 = n1;
            }
            uint8_t* s0 = y_buf + static_cast<size_t>(start) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(s0), u0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(s0 + 32), u1);
        }

        const uint32_t m_pad = m_blk * 8u;
        for (uint32_t z = m; z < m_pad; ++z) {
            uint8_t* zp = y_buf + static_cast<size_t>(z) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(zp), vzero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(zp + 32), vzero);
        }
        for (uint32_t bj = 0u; bj < m_blk; ++bj) avx2_transpose_8x64_inline(y_buf + static_cast<size_t>(bj) * 512u);
        avx2_gfni_panel_matvec_impl(x_tmp, y_buf, panels->W_panels, f_blk, m_blk, false);
        if (num_rec == 0u) {
            avx2_gfni_panel_matvec_impl(r_cur, x_tmp, panels->A_panels, h_blk, f_blk, false);
            avx2_gfni_panel_matvec_impl(y_buf, x_tmp, panels->B_panels, h_blk, f_blk, false);
            for (uint32_t bj = 0u; bj < f_blk; ++bj) avx2_transpose_8x64_inline(x_tmp + static_cast<size_t>(bj) * 512u);
            std::memcpy(out_x_f_x64, x_tmp, static_cast<size_t>(f) * 64u);
            for (uint32_t bi = 0u; bi < h_blk; ++bi) {
                avx2_transpose_8x64_inline(r_cur + static_cast<size_t>(bi) * 512u);
                avx2_transpose_8x64_inline(y_buf + static_cast<size_t>(bi) * 512u);
            }
            __m256i err = vzero;
            for (uint32_t r = 0u; r < h; ++r) {
                const uint8_t* pr = rhs_h_x64 + static_cast<size_t>(r) * 64u;
                const uint8_t* pa = r_cur + static_cast<size_t>(r) * 64u;
                const uint8_t* pb = y_buf + static_cast<size_t>(r) * 64u;
                const __m256i d0 = _mm256_xor_si256(
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(pa))),
                    avx2_gf64_xt_vec(_mm256_load_si256(reinterpret_cast<const __m256i*>(pb)), vzero, vpoly));
                const __m256i d1 = _mm256_xor_si256(
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + 32)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(pa + 32))),
                    avx2_gf64_xt_vec(_mm256_load_si256(reinterpret_cast<const __m256i*>(pb + 32)), vzero, vpoly));
                err = _mm256_or_si256(err, _mm256_or_si256(d0, d1));
            }
            return _mm256_testz_si256(err, err) != 0;
        }
        for (uint32_t bj = 0u; bj < f_blk; ++bj) avx2_transpose_8x64_inline(x_tmp + static_cast<size_t>(bj) * 512u);
        std::memcpy(out_x_f_x64, x_tmp, static_cast<size_t>(f) * 64u);
    } else {
        std::memset(out_x_f_x64, 0, static_cast<size_t>(f) * 64u);
    }

    for (uint32_t k = num_rec; k > 0u; --k) {
        const uint32_t step = k - 1u;
        const uint8_t* rp = r_cur + static_cast<size_t>(sched->rec_piv_row[step]) * 64u;
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(rp));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(rp + 32));
        uint64_t am = sched->upper_A[step];
        while (am != 0u) {
            const uint32_t c = ctz64_fast(am);
            am &= (am - 1u);
            const uint8_t* s = out_x_f_x64 + static_cast<size_t>(c) * 64u;
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
        }
        uint64_t bm = sched->upper_B[step];
        if (bm != 0u) {
            __m256i b0 = vzero, b1 = vzero;
            while (bm != 0u) {
                const uint32_t c = ctz64_fast(bm);
                bm &= (bm - 1u);
                const uint8_t* s = out_x_f_x64 + static_cast<size_t>(c) * 64u;
                b0 = _mm256_xor_si256(b0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
                b1 = _mm256_xor_si256(b1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32)));
            }
            a0 = _mm256_xor_si256(a0, avx2_gf64_xt_vec(b0, vzero, vpoly));
            a1 = _mm256_xor_si256(a1, avx2_gf64_xt_vec(b1, vzero, vpoly));
        }
        uint64_t vm = sched->col_map[step];
        while (vm != 0u) {
            const uint32_t c = ctz64_fast(vm);
            vm &= (vm - 1u);
            uint8_t* dst = out_x_f_x64 + static_cast<size_t>(c) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)), a0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32),
                                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32)), a1));
        }
    }

    std::memcpy(x_tmp, out_x_f_x64, static_cast<size_t>(f) * 64u);
    const uint32_t f_pad = f_blk * 8u;
    for (uint32_t z = f; z < f_pad; ++z) {
        uint8_t* zp = x_tmp + static_cast<size_t>(z) * 64u;
        _mm256_store_si256(reinterpret_cast<__m256i*>(zp), vzero);
        _mm256_store_si256(reinterpret_cast<__m256i*>(zp + 32), vzero);
    }
    for (uint32_t bj = 0u; bj < f_blk; ++bj) avx2_transpose_8x64_inline(x_tmp + static_cast<size_t>(bj) * 512u);
    avx2_gfni_panel_matvec_impl(r_cur, x_tmp, panels->A_panels, h_blk, f_blk, false);
    avx2_gfni_panel_matvec_impl(y_buf, x_tmp, panels->B_panels, h_blk, f_blk, false);
    for (uint32_t bi = 0u; bi < h_blk; ++bi) {
        avx2_transpose_8x64_inline(r_cur + static_cast<size_t>(bi) * 512u);
        avx2_transpose_8x64_inline(y_buf + static_cast<size_t>(bi) * 512u);
    }
    __m256i err = vzero;
    for (uint32_t r = 0u; r < h; ++r) {
        const uint8_t* pr = rhs_h_x64 + static_cast<size_t>(r) * 64u;
        const uint8_t* pa = r_cur + static_cast<size_t>(r) * 64u;
        const uint8_t* pb = y_buf + static_cast<size_t>(r) * 64u;
        const __m256i d0 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr)),
                             _mm256_load_si256(reinterpret_cast<const __m256i*>(pa))),
            avx2_gf64_xt_vec(_mm256_load_si256(reinterpret_cast<const __m256i*>(pb)), vzero, vpoly));
        const __m256i d1 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + 32)),
                             _mm256_load_si256(reinterpret_cast<const __m256i*>(pa + 32))),
            avx2_gf64_xt_vec(_mm256_load_si256(reinterpret_cast<const __m256i*>(pb + 32)), vzero, vpoly));
        err = _mm256_or_si256(err, _mm256_or_si256(d0, d1));
    }
    return _mm256_testz_si256(err, err) != 0;
}

static bool avx2_gfni_execute_pencil_64_panels(const PencilSchedule* sched,
                                               const PencilGfniPanels* panels,
                                               const uint64_t* orig_A,
                                               const uint64_t* orig_B,
                                               const uint8_t* rhs_h_x64,
                                               uint8_t* out_x_f_x64,
                                               uint8_t* scratch64) noexcept {
    return avx2_execute_pencil_64_panels_inline(sched, panels, orig_A, orig_B, rhs_h_x64, out_x_f_x64, scratch64);
}

static inline void avx2_run_sparse_pivots(const SparseStripPlan& plan,
                                          const uint8_t* const* input_ptrs,
                                          size_t off,
                                          size_t strip_len,
                                          uint8_t* d_stripe,
                                          uint8_t* fused_buckets) noexcept {
    const uint32_t p0 = plan.p0;
    const uint32_t pkt_count = plan.pkt_count;
    const uint16_t* C = plan.C;
    const uint16_t* O = plan.O;
    const uint16_t* rx_supp = plan.rx_supp;
    const uint32_t* pre_offsets = plan.pre_offsets;
    const uint16_t* pre_cols = plan.pre_cols;
    const bool reidx = (plan.reindexed_d_stripe != 0u);
    const __m256i vzero = _mm256_setzero_si256();

    if (plan.piv4_cols != nullptr) {
        const uint16_t* p4 = plan.piv4_cols;
        const uint16_t* runs = plan.piv_run_lens;
        const uint32_t num_runs = plan.num_piv_runs;
        uint8_t* b0 = fused_buckets;
        uint8_t* b1 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(plan.m) * 64u) : nullptr;
        uint8_t* b2 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(2u * plan.m) * 64u) : nullptr;
        const uint8_t* tag_coords_3 = plan.tag_coords_3;
        uint32_t step = 0u;
        for (uint32_t run = 0u; run < num_runs; ++run) {
            const uint32_t end_step = step + runs[run];
            for (; step < end_step; ++step) {
                if (step + 8u < end_step) {
                    _mm_prefetch(reinterpret_cast<const char*>(input_ptrs[O[step + 8u]] + off), _MM_HINT_T0);
                }
                const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
                const uint16_t row = O[step];
                __m256i a0, a1;
                if (strip_len == 64u) {
                    const uint8_t* inp = input_ptrs[row] + off;
                    a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp));
                    a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + 32));
                } else {
                    load_strip_2x256(input_ptrs[row] + off, strip_len, a0, a1);
                }
                const uint8_t* s0 = d_stripe + static_cast<size_t>(p4[0]) * 64u;
                const uint8_t* s1 = d_stripe + static_cast<size_t>(p4[1]) * 64u;
                const uint8_t* s2 = d_stripe + static_cast<size_t>(p4[2]) * 64u;
                const uint8_t* s3 = d_stripe + static_cast<size_t>(p4[3]) * 64u;
                p4 += 4u;
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + 32)));
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + 32)));
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2 + 32)));
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3 + 32)));
                uint8_t* dst = d_stripe + static_cast<size_t>(dst_slot) * 64u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
                if (b0 != nullptr) {
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(dst_slot) * 3u;
                    uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                    uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                    uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b)), a0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b + 32),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b + 32)), a1));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b)), a0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b + 32),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b + 32)), a1));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b)), a0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b + 32),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b + 32)), a1));
                }
            }
            if (step < p0) {
                const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
                const uint32_t pr = static_cast<uint32_t>(O[step]) - pkt_count;
                const uint32_t beg = pre_offsets[pr];
                const uint32_t end = pre_offsets[pr + 1u];
                __m256i a0 = vzero, a1 = vzero;
                if (end > beg) {
                    const uint32_t last = end - 1u;
                    for (uint32_t idx = beg; idx < last; ++idx) {
                        const uint8_t* s = d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u;
                        a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
                        a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32)));
                    }
                }
                uint8_t* dst = d_stripe + static_cast<size_t>(dst_slot) * 64u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
                if (b0 != nullptr) {
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(dst_slot) * 3u;
                    uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                    uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                    uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b)), a0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b + 32),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b + 32)), a1));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b)), a0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b + 32),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b + 32)), a1));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b)), a0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b + 32),
                                       _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b + 32)), a1));
                }
                ++step;
            }
        }
        return;
    }

    if (plan.rx_offsets == nullptr && strip_len == 64u) {
        uint8_t* b0 = fused_buckets;
        uint8_t* b1 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(plan.m) * 64u) : nullptr;
        uint8_t* b2 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(2u * plan.m) * 64u) : nullptr;
        const uint8_t* tag_coords_3 = plan.tag_coords_3;
        const uint32_t stride = plan.max_supp_deg;
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
            const uint16_t row = O[step];
            __m256i a0, a1;
            if (row < pkt_count) {
                const uint8_t* inp = input_ptrs[row] + off;
                const uint16_t* cs = rx_supp + static_cast<size_t>(row) * stride;
                a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp));
                a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + 32));
                const uint8_t* s0 = d_stripe + static_cast<size_t>(cs[0]) * 64u;
                const uint8_t* s1 = d_stripe + static_cast<size_t>(cs[1]) * 64u;
                const uint8_t* s2 = d_stripe + static_cast<size_t>(cs[2]) * 64u;
                const uint8_t* s3 = d_stripe + static_cast<size_t>(cs[3]) * 64u;
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + 32)));
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + 32)));
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2 + 32)));
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3)));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3 + 32)));
                if (stride == 6u && cs[5] != 0xFFFFu) {
                    const uint8_t* s4 = d_stripe + static_cast<size_t>(cs[4]) * 64u;
                    a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s4)));
                    a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s4 + 32)));
                }
            } else {
                const uint32_t pr = row - pkt_count;
                const uint32_t beg = pre_offsets[pr];
                const uint32_t end = pre_offsets[pr + 1u];
                a0 = vzero; a1 = vzero;
                if (end > beg) {
                    const uint32_t last = end - 1u;
                    for (uint32_t idx = beg; idx < last; ++idx) {
                        const uint8_t* s = d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u;
                        a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
                        a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32)));
                    }
                }
            }
            uint8_t* dst = d_stripe + static_cast<size_t>(dst_slot) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
            if (b0 != nullptr) {
                const uint8_t* tc = tag_coords_3 + static_cast<size_t>(dst_slot) * 3u;
                uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b)), a0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b + 32),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b + 32)), a1));
                _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b)), a0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b + 32),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b + 32)), a1));
                _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b)), a0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b + 32),
                                   _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b + 32)), a1));
            }
        }
        return;
    }

    for (uint32_t step = 0u; step < p0; ++step) {
        const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
        const uint16_t row = O[step];
        __m256i a0 = vzero, a1 = vzero;
        if (row < pkt_count) {
            load_strip_2x256(input_ptrs[row] + off, strip_len, a0, a1);
        }
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        avx2_get_plan_row(plan, row, &rcols, &rlen);
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            const uint8_t* s = d_stripe + static_cast<size_t>(rcols[t]) * 64u;
            a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
            a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32)));
        }
        uint8_t* dst = d_stripe + static_cast<size_t>(dst_slot) * 64u;
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
    }
}

static bool avx2_gfni_solve_strip_64(const SparseStripPlan* plan,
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
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);

    if (reidx) {
        for (uint32_t i = p0; i < plan->n; ++i) {
            uint8_t* p = d_stripe + static_cast<size_t>(i) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
        }
    } else {
        for (uint32_t i = 0u; i < u; ++i) {
            uint8_t* p = d_stripe + static_cast<size_t>(plan->C[p0 + i]) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
        }
    }
    const bool fuse_buckets =
        (plan->chk_blk <= 1u && plan->rx_offsets == nullptr && strip_len == 64u);
    const size_t m3_padded = static_cast<size_t>(plan->m3_blk) * 8u;
    if (fuse_buckets) {
        for (size_t i = 0u; i < m3_padded; ++i) {
            uint8_t* p = shared_stage + i * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
        }
        avx2_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, shared_stage);
        for (uint32_t bj = 0u; bj < plan->m3_blk; ++bj) {
            avx2_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        avx2_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, h2_blk, plan->m3_blk, false);
    } else {
        avx2_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, nullptr);
    }

    if (q > 0u) {
        const size_t e_padded = static_cast<size_t>(plan->q_blk) * 8u;
        const uint16_t* r5 = plan->res5_cols;
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            __m256i a0 = vzero, a1 = vzero;
            if (r5 != nullptr && row < plan->pkt_count) {
                load_strip_2x256(input_ptrs[row] + off, strip_len, a0, a1);
                for (uint32_t t = 0u; t < 5u; ++t) {
                    const uint8_t* s = d_stripe + static_cast<size_t>(r5[t]) * 64u;
                    a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
                    a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32)));
                }
                r5 += 5u;
            } else {
                if (row < plan->pkt_count) {
                    load_strip_2x256(input_ptrs[row] + off, strip_len, a0, a1);
                }
                const uint16_t* rcols = nullptr;
                uint32_t rlen = 0u;
                avx2_get_plan_row(*plan, row, &rcols, &rlen);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    const uint8_t* s = d_stripe + static_cast<size_t>(rcols[t]) * 64u;
                    a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
                    a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32)));
                }
            }
            uint8_t* dst = shared_stage + static_cast<size_t>(m_idx) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
        }
        for (size_t z = q; z < e_padded; ++z) {
            uint8_t* p = shared_stage + z * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
        }
        for (uint32_t bj = 0u; bj < plan->q_blk; ++bj) {
            avx2_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        if (plan->q_chk > 0u) {
            alignas(32) uint8_t chk_stack[512];
            uint8_t* chk_dst = (fuse_buckets && plan->chk_blk <= 1u) ? chk_stack : ab_buf;
            avx2_gfni_panel_matvec_impl(chk_dst, shared_stage, plan->Q_bot_panels, plan->chk_blk, plan->q_blk, false);
            const size_t chk_rows = static_cast<size_t>(plan->chk_blk) * 8u;
            __m256i err = vzero;
            for (size_t i = 0u; i < chk_rows; ++i) {
                const uint8_t* p = chk_dst + i * 64u;
                err = _mm256_or_si256(err, _mm256_load_si256(reinterpret_cast<const __m256i*>(p)));
                err = _mm256_or_si256(err, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + 32)));
            }
            if (_mm256_testz_si256(err, err) == 0) {
                return false;
            }
        }
        if (plan->r_blk > 0u) {
            avx2_gfni_panel_matvec_impl(w_buf, shared_stage, plan->Q_top_panels, plan->r_blk, plan->q_blk, false);
        }
    }

    if (!fuse_buckets) {
        for (size_t i = 0u; i < m3_padded; ++i) {
            uint8_t* p = shared_stage + i * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
        }
        uint8_t* b0 = shared_stage;
        uint8_t* b1 = shared_stage + static_cast<size_t>(m) * 64u;
        uint8_t* b2 = shared_stage + static_cast<size_t>(2u * m) * 64u;
        const uint8_t* tag_coords_3 = plan->tag_coords_3;
        const uint16_t* C = plan->C;
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = reidx ? step : static_cast<uint32_t>(C[step]);
            const uint8_t* s = d_stripe + static_cast<size_t>(c) * 64u;
            const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s));
            const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32));
            const uint8_t* tc = tag_coords_3 + static_cast<size_t>(c) * 3u;
            uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
            uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
            uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b)), v0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(p0_b + 32),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0_b + 32)), v1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b)), v0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(p1_b + 32),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1_b + 32)), v1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b)), v0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(p2_b + 32),
                               _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2_b + 32)), v1));
        }
        for (uint32_t bj = 0u; bj < plan->m3_blk; ++bj) {
            avx2_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        avx2_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, h2_blk, plan->m3_blk, false);
    }

    if (plan->r_blk > 0u) {
        avx2_gfni_panel_matvec_impl(ab_buf, w_buf, plan->U_p_panels, h2_blk, plan->r_blk, true);
    }
    for (uint32_t bi = 0u; bi < h2_blk; ++bi) {
        avx2_transpose_8x64_inline(ab_buf + static_cast<size_t>(bi) * 512u);
    }

    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + static_cast<size_t>(h) * 64u;
    for (uint32_t r = 0u; r < h; ++r) {
        uint8_t* pa = rh_buf + static_cast<size_t>(r) * 64u;
        const uint8_t* pb = if_buf + static_cast<size_t>(r) * 64u;
        const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa));
        const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(pa + 32));
        const __m256i b0v = _mm256_load_si256(reinterpret_cast<const __m256i*>(pb));
        const __m256i b1v = _mm256_load_si256(reinterpret_cast<const __m256i*>(pb + 32));
        _mm256_store_si256(reinterpret_cast<__m256i*>(pa),
                           _mm256_xor_si256(a0, avx2_gf64_xt_vec(b0v, vzero, vpoly)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(pa + 32),
                           _mm256_xor_si256(a1, avx2_gf64_xt_vec(b1v, vzero, vpoly)));
    }

    if (!avx2_execute_pencil_64_panels_inline(
            plan->pencil, plan->pencil_panels, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    if (plan->rank_r > 0u) {
        if (plan->free_f > 0u) {
            const size_t f_padded = static_cast<size_t>(plan->f_blk) * 8u;
            for (size_t z = plan->free_f; z < f_padded; ++z) {
                uint8_t* p = if_buf + z * 64u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
                _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
            }
            for (uint32_t bj = 0u; bj < plan->f_blk; ++bj) {
                avx2_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
            }
            avx2_gfni_panel_matvec_impl(w_buf, if_buf, plan->Y_panels, plan->r_blk, plan->f_blk, true);
            for (uint32_t bj = 0u; bj < plan->f_blk; ++bj) {
                avx2_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
            }
        }
        for (uint32_t bi = 0u; bi < plan->r_blk; ++bi) {
            avx2_transpose_8x64_inline(w_buf + static_cast<size_t>(bi) * 512u);
        }
    }

    if (reidx) {
        std::memcpy(d_stripe + static_cast<size_t>(p0) * 64u, w_buf, static_cast<size_t>(plan->rank_r) * 64u);
        std::memcpy(d_stripe + static_cast<size_t>(p0 + plan->rank_r) * 64u,
                    if_buf, static_cast<size_t>(plan->free_f) * 64u);
    } else {
        for (uint32_t i = 0u; i < plan->rank_r; ++i) {
            uint8_t* d = d_stripe + static_cast<size_t>(plan->C[p0 + plan->piv_cols[i]]) * 64u;
            const uint8_t* s = w_buf + static_cast<size_t>(i) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(d), _mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(d + 32), _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32)));
        }
        for (uint32_t c = 0u; c < plan->free_f; ++c) {
            uint8_t* d = d_stripe + static_cast<size_t>(plan->C[p0 + plan->free_cols[c]]) * 64u;
            const uint8_t* s = if_buf + static_cast<size_t>(c) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(d), _mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(d + 32), _mm256_load_si256(reinterpret_cast<const __m256i*>(s + 32)));
        }
    }
    avx2_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, nullptr);
    return true;
}

static void avx2_gfni_emit_sparse_64(const uint8_t* d_stripe,
                                     const uint16_t* emit_cols,
                                     const uint16_t* dst_indices,
                                     size_t count,
                                     uint32_t max_supp_deg,
                                     uint8_t* const* dst_ptrs,
                                     uint8_t* dst_base,
                                     size_t dst_stride,
                                     size_t off,
                                     size_t strip_len) noexcept {
    if (strip_len == 64u && max_supp_deg == 5u) {
        for (size_t i = 0u; i < count; ++i) {
            const uint16_t* cs = emit_cols + i * 5u;
            const uint8_t* s0 = d_stripe + static_cast<size_t>(cs[0]) * 64u;
            const uint8_t* s1 = d_stripe + static_cast<size_t>(cs[1]) * 64u;
            const uint8_t* s2 = d_stripe + static_cast<size_t>(cs[2]) * 64u;
            const uint8_t* s3 = d_stripe + static_cast<size_t>(cs[3]) * 64u;
            const uint8_t* s4 = d_stripe + static_cast<size_t>(cs[4]) * 64u;
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + 32));
            a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1)));
            a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + 32)));
            a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2)));
            a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2 + 32)));
            a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3)));
            a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3 + 32)));
            a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s4)));
            a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s4 + 32)));
            const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
            uint8_t* dst = (dst_ptrs != nullptr) ? dst_ptrs[slot] : (dst_base + slot * dst_stride);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), a1);
        }
        return;
    }
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t* cs = emit_cols + i * max_supp_deg;
        const uint8_t* s0 = d_stripe + static_cast<size_t>(cs[0]) * 64u;
        const uint8_t* s1 = d_stripe + static_cast<size_t>(cs[1]) * 64u;
        const uint8_t* s2 = d_stripe + static_cast<size_t>(cs[2]) * 64u;
        const uint8_t* s3 = d_stripe + static_cast<size_t>(cs[3]) * 64u;
        const uint8_t* s4 = d_stripe + static_cast<size_t>(cs[4]) * 64u;
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0 + 32));
        a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1)));
        a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s1 + 32)));
        a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2)));
        a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s2 + 32)));
        a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3)));
        a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s3 + 32)));
        a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s4)));
        a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s4 + 32)));
        if (max_supp_deg == 6u && cs[5] != 0xFFFFu) {
            const uint8_t* s5 = d_stripe + static_cast<size_t>(cs[5]) * 64u;
            a0 = _mm256_xor_si256(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(s5)));
            a1 = _mm256_xor_si256(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(s5 + 32)));
        }
        const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
        uint8_t* dst = (dst_ptrs != nullptr) ? dst_ptrs[slot] : (dst_base + slot * dst_stride);
        store_strip_2x256(dst + off, a0, a1, strip_len);
    }
}

static constexpr uint64_t kAvx2S5PascalIso = UINT64_C(0xFFAACC88F0A0C080);

static constexpr uint8_t avx2_gf8_mul_byte(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>((a << 1u) ^ (hi ? 0x1Du : 0u));
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

struct Avx2S5Gf8Tables {
    uint8_t mul20[256]{};
    uint8_t iso[256]{};
    uint64_t mul_mat[256]{};
};

static consteval Avx2S5Gf8Tables make_avx2_s5_gf8_tables() noexcept {
    Avx2S5Gf8Tables t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        const uint8_t bx = static_cast<uint8_t>(x);
        t.mul20[x] = avx2_gf8_mul_byte(bx, 0x20u);
        uint8_t mapped = 0u;
        for (int out_bit = 0; out_bit < 8; ++out_bit) {
            const uint8_t row = static_cast<uint8_t>((kAvx2S5PascalIso >> (8 * (7 - out_bit))) & 0xFFu);
            uint8_t v = static_cast<uint8_t>(row & bx);
            v = static_cast<uint8_t>(v ^ (v >> 4u));
            v = static_cast<uint8_t>(v ^ (v >> 2u));
            mapped = static_cast<uint8_t>(mapped | static_cast<uint8_t>(((v ^ (v >> 1u)) & 1u) << out_bit));
        }
        t.iso[x] = mapped;
        uint8_t cols[8]{};
        for (int k = 0; k < 8; ++k) {
            cols[k] = avx2_gf8_mul_byte(bx, static_cast<uint8_t>(1u << k));
        }
        uint64_t mat = 0u;
        for (int r = 0; r < 8; ++r) {
            uint8_t row = 0u;
            for (int i = 0; i < 8; ++i) {
                if (((cols[i] >> r) & 1u) != 0u) row = static_cast<uint8_t>(row | (1u << i));
            }
            mat |= static_cast<uint64_t>(row) << (8 * (7 - r));
        }
        t.mul_mat[x] = mat;
    }
    return t;
}

static constexpr Avx2S5Gf8Tables kAvx2S5Gf8 = make_avx2_s5_gf8_tables();
static_assert(kAvx2S5Gf8.mul20[0x20u] == 0x74u, "0x11D alpha^2 must be 0x74");

static inline __m256i avx2_s5_bcast_mat(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kAvx2S5Gf8.mul_mat[c]));
}

static inline __m128i avx2_s5_bcast_mat128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kAvx2S5Gf8.mul_mat[c]));
}

static inline uint16_t avx2_s5_pack2_iso(uint8_t x0, uint8_t x1) noexcept {
    return static_cast<uint16_t>(kAvx2S5Gf8.iso[x0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(kAvx2S5Gf8.iso[x1]) << 8u);
}

static uint16_t avx2_gf16_mul_word(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = avx2_gf8_mul_byte(a0, b0);
    const uint8_t p1 = avx2_gf8_mul_byte(a1, b1);
    const uint8_t ps = avx2_gf8_mul_byte(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ avx2_gf8_mul_byte(p1, 0x20u)) |
                                 (static_cast<uint16_t>(static_cast<uint8_t>(ps ^ p0)) << 8u));
}

static uint32_t avx2_gf32_mul_word(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = avx2_gf16_mul_word(a0, b0);
    const uint16_t p1 = avx2_gf16_mul_word(a1, b1);
    const uint16_t ps = avx2_gf16_mul_word(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    const uint16_t lo = static_cast<uint16_t>(p0 ^ avx2_gf16_mul_word(p1, 0x2000u));
    const uint16_t hi = static_cast<uint16_t>(ps ^ p0);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

static void avx2_gfni_gf16_mul_add(uint8_t* dst, const uint8_t* src, size_t bytes, uint16_t scalar) noexcept {
    const size_t n = bytes & ~size_t{1u};
    if (scalar == 0u || n == 0u) return;
    if (scalar == 1u) {
        avx2_gfni_xor_row(dst, src, n);
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(scalar & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(scalar >> 8u);
    const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t b1_20 = kAvx2S5Gf8.mul20[b1];
    const __m256i v_iso = _mm256_set1_epi64x(static_cast<long long>(kAvx2S5PascalIso));
    const __m256i k_dir = _mm256_set1_epi16(static_cast<short>(avx2_s5_pack2_iso(b0, b01)));
    const __m256i k_crs = _mm256_set1_epi16(static_cast<short>(avx2_s5_pack2_iso(b1_20, b1)));
    const __m256i shuf16 = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_gf2p8affine_epi64_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), v_iso, 0);
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i p = _mm256_gf2p8affine_epi64_epi8(
            _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k_dir),
                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, shuf16), k_crs)),
            v_iso, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, p));
    }
    for (; i < n; i += 2u) {
        const uint16_t sv = static_cast<uint16_t>(src[i]) | (static_cast<uint16_t>(src[i + 1u]) << 8u);
        const uint16_t dv = static_cast<uint16_t>(dst[i]) | (static_cast<uint16_t>(dst[i + 1u]) << 8u);
        const uint16_t r = static_cast<uint16_t>(dv ^ avx2_gf16_mul_word(sv, scalar));
        dst[i] = static_cast<uint8_t>(r & 0xFFu);
        dst[i + 1u] = static_cast<uint8_t>(r >> 8u);
    }
}

static void avx2_gfni_gf16_scale(uint8_t* dst, size_t bytes, uint16_t scalar) noexcept {
    const size_t n = bytes & ~size_t{1u};
    if (scalar == 1u || n == 0u) return;
    if (scalar == 0u) {
        std::memset(dst, 0, n);
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(scalar & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(scalar >> 8u);
    const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t b1_20 = kAvx2S5Gf8.mul20[b1];
    const __m256i v_iso = _mm256_set1_epi64x(static_cast<long long>(kAvx2S5PascalIso));
    const __m256i k_dir = _mm256_set1_epi16(static_cast<short>(avx2_s5_pack2_iso(b0, b01)));
    const __m256i k_crs = _mm256_set1_epi16(static_cast<short>(avx2_s5_pack2_iso(b1_20, b1)));
    const __m256i shuf16 = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_gf2p8affine_epi64_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), v_iso, 0);
        const __m256i p = _mm256_gf2p8affine_epi64_epi8(
            _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k_dir),
                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, shuf16), k_crs)),
            v_iso, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), p);
    }
    for (; i < n; i += 2u) {
        const uint16_t dv = static_cast<uint16_t>(dst[i]) | (static_cast<uint16_t>(dst[i + 1u]) << 8u);
        const uint16_t r = avx2_gf16_mul_word(dv, scalar);
        dst[i] = static_cast<uint8_t>(r & 0xFFu);
        dst[i + 1u] = static_cast<uint8_t>(r >> 8u);
    }
}

static int avx2_pack4_u8(uint8_t x0, uint8_t x1, uint8_t x2, uint8_t x3) noexcept {
    const uint32_t u = static_cast<uint32_t>(kAvx2S5Gf8.iso[x0]) |
                       (static_cast<uint32_t>(kAvx2S5Gf8.iso[x1]) << 8u) |
                       (static_cast<uint32_t>(kAvx2S5Gf8.iso[x2]) << 16u) |
                       (static_cast<uint32_t>(kAvx2S5Gf8.iso[x3]) << 24u);
    return static_cast<int>(u);
}

static void avx2_gfni_gf32_mul_add(uint8_t* dst, const uint8_t* src, size_t bytes, uint32_t scalar) noexcept {
    const size_t n = bytes & ~size_t{3u};
    if (scalar == 0u || n == 0u) return;
    if (scalar == 1u) {
        avx2_gfni_xor_row(dst, src, n);
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(scalar & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((scalar >> 8u) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((scalar >> 16u) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((scalar >> 24u) & 0xFFu);
    const uint16_t c16 = avx2_gf16_mul_word(static_cast<uint16_t>(scalar >> 16u), 0x2000u);
    const uint8_t c0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(c16 >> 8u);
    const __m256i k0 = _mm256_set1_epi32(avx2_pack4_u8(b0, static_cast<uint8_t>(b0 ^ b1),
                                                       static_cast<uint8_t>(b0 ^ b2),
                                                       static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3)));
    const __m256i k1 = _mm256_set1_epi32(avx2_pack4_u8(avx2_gf8_mul_byte(b1, 0x20u), b1,
                                                       avx2_gf8_mul_byte(static_cast<uint8_t>(b1 ^ b3), 0x20u),
                                                       static_cast<uint8_t>(b1 ^ b3)));
    const __m256i k2 = _mm256_set1_epi32(avx2_pack4_u8(c0, static_cast<uint8_t>(c0 ^ c1),
                                                       b2, static_cast<uint8_t>(b2 ^ b3)));
    const __m256i k3 = _mm256_set1_epi32(avx2_pack4_u8(avx2_gf8_mul_byte(c1, 0x20u), c1,
                                                       avx2_gf8_mul_byte(b3, 0x20u), b3));
    const __m256i sh1 = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    const __m256i sh2 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i sh3 = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const __m256i v_iso = _mm256_set1_epi64x(static_cast<long long>(kAvx2S5PascalIso));
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_gf2p8affine_epi64_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), v_iso, 0);
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i p01 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k0),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh1), k1));
        const __m256i p23 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh2), k2),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh3), k3));
        const __m256i prod = _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(p01, p23), v_iso, 0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, prod));
    }
    for (; i < n; i += 4u) {
        uint32_t sv = 0u, dv = 0u;
        std::memcpy(&sv, src + i, 4u);
        std::memcpy(&dv, dst + i, 4u);
        const uint32_t r = dv ^ avx2_gf32_mul_word(sv, scalar);
        std::memcpy(dst + i, &r, 4u);
    }
}

static void avx2_gfni_gf32_scale(uint8_t* dst, size_t bytes, uint32_t scalar) noexcept {
    const size_t n = bytes & ~size_t{3u};
    if (scalar == 1u || n == 0u) return;
    if (scalar == 0u) {
        std::memset(dst, 0, n);
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(scalar & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((scalar >> 8u) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((scalar >> 16u) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((scalar >> 24u) & 0xFFu);
    const uint16_t c16 = avx2_gf16_mul_word(static_cast<uint16_t>(scalar >> 16u), 0x2000u);
    const uint8_t c0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(c16 >> 8u);
    const __m256i k0 = _mm256_set1_epi32(avx2_pack4_u8(b0, static_cast<uint8_t>(b0 ^ b1),
                                                       static_cast<uint8_t>(b0 ^ b2),
                                                       static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3)));
    const __m256i k1 = _mm256_set1_epi32(avx2_pack4_u8(avx2_gf8_mul_byte(b1, 0x20u), b1,
                                                       avx2_gf8_mul_byte(static_cast<uint8_t>(b1 ^ b3), 0x20u),
                                                       static_cast<uint8_t>(b1 ^ b3)));
    const __m256i k2 = _mm256_set1_epi32(avx2_pack4_u8(c0, static_cast<uint8_t>(c0 ^ c1),
                                                       b2, static_cast<uint8_t>(b2 ^ b3)));
    const __m256i k3 = _mm256_set1_epi32(avx2_pack4_u8(avx2_gf8_mul_byte(c1, 0x20u), c1,
                                                       avx2_gf8_mul_byte(b3, 0x20u), b3));
    const __m256i sh1 = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    const __m256i sh2 = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i sh3 = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const __m256i v_iso = _mm256_set1_epi64x(static_cast<long long>(kAvx2S5PascalIso));
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_gf2p8affine_epi64_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), v_iso, 0);
        const __m256i p01 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k0),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh1), k1));
        const __m256i p23 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh2), k2),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh3), k3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(p01, p23), v_iso, 0));
    }
    for (; i < n; i += 4u) {
        uint32_t dv = 0u;
        std::memcpy(&dv, dst + i, 4u);
        const uint32_t r = avx2_gf32_mul_word(dv, scalar);
        std::memcpy(dst + i, &r, 4u);
    }
}

// ============================================================================
// Cycle-2 Coarse P32 SIMD Leaves (AVX2 + GFNI + VPCLMULQDQ, strictly VEX.256)
// ============================================================================

static inline uint32_t avx2_p32_raw_toe(const uint64_t* xi, uint32_t pos) noexcept {
    const uint32_t w = pos >> 6u;
    const uint32_t b = pos & 63u;
    const uint64_t lo = xi[w];
    const uint64_t hi = xi[w + 1u];
    return static_cast<uint32_t>((b == 0u) ? lo : ((lo >> b) | (hi << (64u - b))));
}

static inline uint32_t avx2_p32_raw_qtoe(const uint64_t* xi, uint32_t pos) noexcept {
    const uint32_t t = avx2_p32_raw_toe(xi, pos);
    return (pos >= 8u) ? (t ^ avx2_p32_raw_toe(xi, pos - 8u)) : t;
}

static inline uint32_t avx2_bitrev32(uint32_t x) noexcept {
    x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
    x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4u) | ((x >> 4u) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
    return (x << 16u) | (x >> 16u);
}

static inline void avx2_xor_64_inline(uint8_t* dst, const uint8_t* src) noexcept {
    const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
    const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32));
    const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_xor_si256(d0, s0));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), _mm256_xor_si256(d1, s1));
}

static void avx2_gfni_p32_symbolic_f_and_h(const P32DecodeStripPlan* plan,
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
    bool zj_contig = false;
    uint32_t zj_off = UINT32_MAX;
    for (uint32_t i = 0u; i < u; ++i) {
        const uint32_t c = C[p0 + i];
        if (c >= J && c < J + 32u) zj_pos[c - J] = i;
    }
    if (zj_pos[0] != UINT32_MAX && zj_pos[0] + 32u <= u) {
        zj_contig = true;
        zj_off = zj_pos[0];
        for (uint32_t b = 1u; b < 32u; ++b) {
            if (zj_pos[b] != zj_off + b) { zj_contig = false; break; }
        }
    }
    const uint32_t slab_lo = w0 * 64u;
    const uint32_t slab_hi = (w0 + sw) * 64u;
    bool zj_in_slab = false;
    for (uint32_t b = 0u; b < 32u; ++b) {
        if (zj_pos[b] >= slab_lo && zj_pos[b] < slab_hi) { zj_in_slab = true; break; }
    }

    auto inject_zj_mask = [&](uint64_t* dst, uint32_t r_mask) noexcept {
        if (r_mask == 0u) return;
        if (zj_contig) {
            const uint32_t w_lo = zj_off >> 6u;
            const uint32_t sh = zj_off & 63u;
            if (w_lo >= w0 && w_lo < w0 + sw) {
                dst[w_lo - w0] ^= static_cast<uint64_t>(r_mask) << sh;
            }
            if (sh > 32u && (w_lo + 1u) >= w0 && (w_lo + 1u) < w0 + sw) {
                dst[w_lo + 1u - w0] ^= static_cast<uint64_t>(r_mask) >> (64u - sh);
            }
        } else {
            uint32_t rm = r_mask;
            while (rm != 0u) {
                const uint32_t b = ctz64_fast(rm);
                rm &= (rm - 1u);
                const uint32_t idx = zj_pos[b];
                if (idx >= slab_lo && idx < slab_hi) {
                    dst[(idx >> 6u) - w0] ^= uint64_t{1u} << (idx & 63u);
                }
            }
        }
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
                    const uint32_t bit_j = ctz64_fast(gmask);
                    gmask &= (gmask - 1u);
                    const uint32_t pos = P0[blk_base + bit_j];
                    const uint16_t c0 = L[pos];
                    if (c0 != piv_col) avx2_xor_u64_words(dst, F + static_cast<size_t>(c0) * sw, sw);
                    if (pos >= 8u) {
                        const uint16_t c1 = L[pos - 8u];
                        if (c1 != piv_col) avx2_xor_u64_words(dst, F + static_cast<size_t>(c1) * sw, sw);
                    }
                    if (zj_in_slab) raw_acc ^= avx2_p32_raw_qtoe(xi_words, pos);
                }
                if (zj_in_slab && raw_acc != 0u) inject_zj_mask(dst, avx2_bitrev32(raw_acc));
            } else {
                const uint32_t rlen = (max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    if (p[t] != piv_col) avx2_xor_u64_words(dst, F + static_cast<size_t>(p[t]) * sw, sw);
                }
            }
        } else {
            const uint32_t pr = row - pkt_count;
            for (uint32_t idx = pre_off[pr]; idx < pre_off[pr + 1u]; ++idx) {
                if (pre_cols[idx] != piv_col) avx2_xor_u64_words(dst, F + static_cast<size_t>(pre_cols[idx]) * sw, sw);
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
                    const uint32_t bit_j = ctz64_fast(gmask);
                    gmask &= (gmask - 1u);
                    const uint32_t pos = P0[blk_base + bit_j];
                    avx2_xor_u64_words(hdst, F + static_cast<size_t>(L[pos]) * sw, sw);
                    if (pos >= 8u) avx2_xor_u64_words(hdst, F + static_cast<size_t>(L[pos - 8u]) * sw, sw);
                    if (zj_in_slab) raw_acc ^= avx2_p32_raw_qtoe(xi_words, pos);
                }
                if (zj_in_slab && raw_acc != 0u) inject_zj_mask(hdst, avx2_bitrev32(raw_acc));
            } else {
                const uint32_t rlen = (max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
                for (uint32_t t = 0u; t < rlen; ++t) avx2_xor_u64_words(hdst, F + static_cast<size_t>(p[t]) * sw, sw);
            }
        } else {
            const uint32_t pr = row - pkt_count;
            for (uint32_t idx = pre_off[pr]; idx < pre_off[pr + 1u]; ++idx) {
                avx2_xor_u64_words(hdst, F + static_cast<size_t>(pre_cols[idx]) * sw, sw);
            }
        }
        if (w0 == 0u) hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
    }
}

static bool avx2_gfni_p32_encode_strip_64(const P32EncodeStripPlan* plan,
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
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);

    uint8_t* r_hot   = scratch16k;
    uint8_t* tmp8    = scratch16k + 4096u;
    uint8_t* ginv_d  = scratch16k + 4608u;
    uint8_t* zj_tr   = scratch16k + 5120u;
    uint8_t* pen_scr = scratch16k + 7168u;

    std::memset(r_hot, 0, 4096u);

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint32_t base = bj * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            __m256i lo, hi;
            load_strip_2x256(src_ptrs[base + j] + off, strip_len, lo, hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp8 + static_cast<size_t>(j) * 64u), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp8 + static_cast<size_t>(j) * 64u + 32u), hi);
        }
        avx2_transpose_8x64_inline(tmp8);
        avx2_gfni_panel_matvec_impl(r_hot, tmp8, plan->U_D_gfni + static_cast<size_t>(bj) * 8u, 8u, 1u, true);
        avx2_gfni_panel_matvec_impl(ginv_d, tmp8, plan->G_inv_gfni + bj, 1u, 1u, false);
        avx2_transpose_8x64_inline(ginv_d);
        for (uint32_t j = 0u; j < 8u; ++j) {
            std::memcpy(d_stripe + static_cast<size_t>(L[P0[base + j]]) * 64u,
                        ginv_d + static_cast<size_t>(j) * 64u, 64u);
        }
    }

    for (uint32_t bi = 0u; bi < 8u; ++bi) avx2_transpose_8x64_inline(r_hot + static_cast<size_t>(bi) * 512u);
    uint8_t* rhs32  = r_hot;
    uint8_t* zj_out = r_hot + 2048u;
    for (uint32_t r = 0u; r < 32u; ++r) {
        uint8_t* ra = rhs32 + static_cast<size_t>(r) * 64u;
        const uint8_t* rb = zj_out + static_cast<size_t>(r) * 64u;
        const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ra));
        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ra + 32));
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ra), _mm256_xor_si256(va0, avx2_gf64_xt_vec(vb0, vzero, vpoly)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ra + 32), _mm256_xor_si256(va1, avx2_gf64_xt_vec(vb1, vzero, vpoly)));
    }
    if (!avx2_execute_pencil_64_panels_inline(
            plan->enc_pencil, plan->pencil_panels, plan->orig_A, plan->orig_B, rhs32, zj_out, pen_scr)) {
        return false;
    }

    std::memcpy(d_stripe + static_cast<size_t>(J) * 64u, zj_out, 2048u);
    std::memcpy(zj_tr, zj_out, 2048u);
    for (uint32_t ub = 0u; ub < 4u; ++ub) avx2_transpose_8x64_inline(zj_tr + static_cast<size_t>(ub) * 512u);

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        avx2_gfni_panel_matvec_impl(ginv_d, zj_tr, plan->PQT_gfni + static_cast<size_t>(bj) * 4u, 1u, 4u, false);
        avx2_transpose_8x64_inline(ginv_d);
        const uint32_t base = bj * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            avx2_xor_64_inline(d_stripe + static_cast<size_t>(L[P0[base + j]]) * 64u,
                               ginv_d + static_cast<size_t>(j) * 64u);
        }
    }

    for (uint32_t i = 8u; i < k; ++i) {
        avx2_xor_64_inline(d_stripe + static_cast<size_t>(L[i]) * 64u,
                           d_stripe + static_cast<size_t>(L[i - 8u]) * 64u);
    }

    for (uint32_t r = 0u; r < s; ++r) {
        const uint32_t beg = plan->non_c_off[r];
        const uint32_t end = plan->non_c_off[r + 1u];
        __m256i lo = vzero, hi = vzero;
        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint8_t* sp = d_stripe + static_cast<size_t>(plan->non_c_cols[idx]) * 64u;
            lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
            hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
        }
        uint8_t* bp = B_stripe + static_cast<size_t>(r) * 64u;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(bp + 32), hi);
    }
    std::memset(B_stripe + static_cast<size_t>(s) * 64u, 0, 64u);

    const uint32_t q_un = plan->q_ungrounded;
    if (q_un > 0u) {
        alignas(32) uint8_t b_vec[64u * 64u];
        std::memset(b_vec, 0, static_cast<size_t>(q_un) * 64u);
        for (uint32_t r = 0u; r < s; ++r) {
            const uint8_t rn = plan->root_num[r];
            if (rn != 0xFFu) {
                avx2_xor_64_inline(b_vec + static_cast<size_t>(rn) * 64u,
                                   B_stripe + static_cast<size_t>(r) * 64u);
            }
        }
        for (uint32_t di = 0u; di < q_un; ++di) {
            __m256i lo = vzero, hi = vzero;
            uint64_t mask = plan->M_inv[di];
            while (mask != 0u) {
                const uint32_t u = ctz64_fast(mask);
                mask &= (mask - 1u);
                const uint8_t* sp = b_vec + static_cast<size_t>(u) * 64u;
                lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
            }
            uint8_t* zj = d_stripe + static_cast<size_t>(plan->D_cols[di]) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(zj), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(zj + 32), hi);
            for (uint32_t idx = plan->d_col_adj_off[di]; idx < plan->d_col_adj_off[di + 1u]; ++idx) {
                avx2_xor_64_inline(B_stripe + static_cast<size_t>(plan->d_col_adj_rows[idx]) * 64u, zj);
            }
        }
    }

    for (uint32_t idx = plan->order_len; idx > 0u; --idx) {
        const P32ForestEdge& e = plan->order[idx - 1u];
        const uint8_t* bc = B_stripe + static_cast<size_t>(e.child) * 64u;
        std::memcpy(d_stripe + static_cast<size_t>(e.col) * 64u, bc, 64u);
        avx2_xor_64_inline(B_stripe + static_cast<size_t>(e.parent) * 64u, bc);
    }
    return true;
}

static inline void avx2_p32_load_sys_rhs(uint32_t comb,
                                         uint32_t blk_base,
                                         const uint16_t* out_to_slot,
                                         const uint8_t* const* input_ptrs,
                                         size_t off,
                                         size_t strip_len,
                                         __m256i& lo,
                                         __m256i& hi) noexcept {
    const uint32_t s0 = ctz64_fast(comb);
    comb &= (comb - 1u);
    load_strip_2x256(input_ptrs[out_to_slot[blk_base + s0]] + off, strip_len, lo, hi);
    while (comb != 0u) {
        const uint32_t si = ctz64_fast(comb);
        comb &= (comb - 1u);
        __m256i t0, t1;
        load_strip_2x256(input_ptrs[out_to_slot[blk_base + si]] + off, strip_len, t0, t1);
        lo = _mm256_xor_si256(lo, t0);
        hi = _mm256_xor_si256(hi, t1);
    }
}

template <bool kFusedBkt, bool kTagDim2, bool kLargeN, bool kHasZjLut>
static void avx2_p32_run_pivots_impl(const P32DecodeStripPlan& plan,
                                     const uint8_t* const* input_ptrs,
                                     size_t off,
                                     size_t strip_len,
                                     uint8_t* d_stripe,
                                     const uint8_t* zj_lut,
                                     uint8_t* fused_buckets) noexcept {
    const uint32_t p0 = plan.p0;
    const uint32_t k  = plan.k;
    const uint32_t pkt_count = plan.pkt_count;
    const uint32_t max_supp_deg = plan.max_supp_deg;
    const uint16_t* C = plan.C;
    const uint16_t* O = plan.O;
    const uint32_t* pkt_ids = plan.pkt_ids;
    const uint16_t* rep_supp = plan.rep_supp;
    const uint16_t* out_to_slot = plan.out_to_slot;
    const uint32_t* pre_off = plan.pre_off;
    const uint16_t* pre_cols = plan.pre_cols;
    const uint16_t* L = plan.L;
    const uint16_t* P0 = plan.P0;
    const uint16_t* leaf_pool = plan.sys_leaf_pool;
    const uint8_t* tc = plan.tag_coords;
    const uint32_t tag_m = plan.tag_m;
    uint8_t* const fb0 = kFusedBkt ? fused_buckets : nullptr;
    uint8_t* const fb1 = kFusedBkt ? (fused_buckets + static_cast<size_t>(tag_m) * 64u) : nullptr;
    uint8_t* const fb2 = kFusedBkt ? (fused_buckets + static_cast<size_t>(2u * tag_m) * 64u) : nullptr;
    const __m256i vzero = _mm256_setzero_si256();

    for (uint32_t step = 0u; step < p0; ++step) {
        if constexpr (kLargeN) {
            if (step + 16u < p0) {
                const uint16_t r_pf = O[step + 16u];
                if (r_pf < pkt_count && pkt_ids[r_pf] >= k) {
                    _mm_prefetch(reinterpret_cast<const char*>(input_ptrs[r_pf] + off), _MM_HINT_T0);
                    const uint16_t* ppf = rep_supp + static_cast<size_t>(r_pf) * max_supp_deg;
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(ppf[0]) * 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(ppf[1]) * 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(ppf[2]) * 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(ppf[3]) * 64u), _MM_HINT_T0);
                }
            }
        }
        const uint16_t piv_col = C[step];
        const uint16_t row = O[step];
        __m256i lo, hi;
        if (row < pkt_count) {
            const uint32_t pid = pkt_ids[row];
            const uint16_t* p = rep_supp + static_cast<size_t>(row) * max_supp_deg;
            if (pid >= k) {
                load_strip_2x256(input_ptrs[row] + off, strip_len, lo, hi);
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint8_t* sp = d_stripe + static_cast<size_t>(p[t]) * 64u;
                    lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                    hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
                }
                if (max_supp_deg == 6u && p[5] != 0xFFFFu) {
                    const uint8_t* sp = d_stripe + static_cast<size_t>(p[4]) * 64u;
                    lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                    hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
                }
            } else {
                const uint32_t packed = p[0];
                const uint32_t blk_base = pid & ~7u;
                avx2_p32_load_sys_rhs(packed >> 8u, blk_base, out_to_slot, input_ptrs, off, strip_len, lo, hi);
                const uint16_t tag3 = p[3];
                if (tag3 < 0x8000u) {
                    const uint8_t* sp0 = d_stripe + static_cast<size_t>(tag3) * 64u;
                    lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp0)));
                    hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp0 + 32)));
                    if (p[4] != 0xFFFFu) {
                        const uint8_t* sp1 = d_stripe + static_cast<size_t>(p[4]) * 64u;
                        lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp1)));
                        hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp1 + 32)));
                    }
                } else if (tag3 != 0xFFFEu) {
                    if (tag3 != 0xFFFFu) {
                        const uint32_t cnt = tag3 & 0x1Fu;
                        const uint16_t* lp = leaf_pool + p[4];
                        for (uint32_t t = 0u; t < cnt; ++t) {
                            const uint8_t* sp = d_stripe + static_cast<size_t>(lp[t]) * 64u;
                            lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                            hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
                        }
                    } else {
                        uint32_t gmask = packed & 0xFFu;
                        uint16_t leaves[16];
                        uint32_t cnt = 0u;
                        while (gmask != 0u) {
                            const uint32_t bit_j = ctz64_fast(gmask);
                            gmask &= (gmask - 1u);
                            const uint32_t pos = P0[blk_base + bit_j];
                            const uint16_t c0 = L[pos];
                            bool f0 = false;
                            for (uint32_t t = 0u; t < cnt; ++t) {
                                if (leaves[t] == c0) { leaves[t] = leaves[--cnt]; f0 = true; break; }
                            }
                            if (!f0) leaves[cnt++] = c0;
                            if (pos >= 8u) {
                                const uint16_t c1 = L[pos - 8u];
                                bool f1 = false;
                                for (uint32_t t = 0u; t < cnt; ++t) {
                                    if (leaves[t] == c1) { leaves[t] = leaves[--cnt]; f1 = true; break; }
                                }
                                if (!f1) leaves[cnt++] = c1;
                            }
                        }
                        for (uint32_t t = 0u; t < cnt; ++t) {
                            if (leaves[t] != piv_col) {
                                const uint8_t* sp = d_stripe + static_cast<size_t>(leaves[t]) * 64u;
                                lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                                hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
                            }
                        }
                    }
                }
                if constexpr (kHasZjLut) {
                    const uint32_t raw_acc = static_cast<uint32_t>(p[1]) | (static_cast<uint32_t>(p[2]) << 16u);
                    if (raw_acc != 0u) {
                        for (uint32_t nib = 0u; nib < 8u; ++nib) {
                            const uint32_t v4 = (raw_acc >> (nib * 4u)) & 0xFu;
                            const uint8_t* sp = zj_lut + static_cast<size_t>(nib * 16u + v4) * 64u;
                            lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                            hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
                        }
                    }
                }
            }
        } else {
            const uint32_t pr = row - pkt_count;
            lo = vzero; hi = vzero;
            const uint32_t beg = pre_off[pr];
            const uint32_t end = pre_off[pr + 1u];
            if (end > beg) {
                const uint32_t last = end - 1u;
                for (uint32_t idx = beg; idx < last; ++idx) {
                    const uint8_t* sp = d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u;
                    lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                    hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
                }
            }
        }
        uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), hi);
        if constexpr (kFusedBkt) {
            uint8_t* p0_b; uint8_t* p1_b; uint8_t* p2_b;
            if constexpr (kTagDim2) {
                const uint32_t r0 = tc[static_cast<size_t>(piv_col) * 2u + 0u];
                const uint32_t r1 = tc[static_cast<size_t>(piv_col) * 2u + 1u];
                uint32_t r2 = r0 + r1;
                if (r2 >= tag_m) r2 -= tag_m;
                p0_b = fb0 + static_cast<size_t>(r0) * 64u;
                p1_b = fb1 + static_cast<size_t>(r1) * 64u;
                p2_b = fb2 + static_cast<size_t>(r2) * 64u;
            } else {
                const uint8_t* t3 = tc + static_cast<size_t>(piv_col) * 3u;
                p0_b = fb0 + static_cast<size_t>(t3[0]) * 64u;
                p1_b = fb1 + static_cast<size_t>(t3[1]) * 64u;
                p2_b = fb2 + static_cast<size_t>(t3[2]) * 64u;
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0_b), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0_b)), lo));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0_b + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0_b + 32)), hi));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1_b), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1_b)), lo));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1_b + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1_b + 32)), hi));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2_b), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2_b)), lo));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2_b + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2_b + 32)), hi));
        }
    }
}

static void avx2_p32_run_pivots(const P32DecodeStripPlan& plan,
                                const uint8_t* const* input_ptrs,
                                size_t off,
                                size_t strip_len,
                                uint8_t* d_stripe,
                                const uint8_t* zj_lut,
                                uint8_t* fused_buckets) noexcept {
    const bool large_n = (plan.n > 6000u && strip_len == 64u);
    if (zj_lut != nullptr) {
        if (large_n) avx2_p32_run_pivots_impl<false, true, true, true>(plan, input_ptrs, off, strip_len, d_stripe, zj_lut, nullptr);
        else         avx2_p32_run_pivots_impl<false, true, false, true>(plan, input_ptrs, off, strip_len, d_stripe, zj_lut, nullptr);
    } else if (fused_buckets != nullptr) {
        if (plan.tag_dim == 2u) {
            if (large_n) avx2_p32_run_pivots_impl<true, true, true, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
            else         avx2_p32_run_pivots_impl<true, true, false, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
        } else {
            if (large_n) avx2_p32_run_pivots_impl<true, false, true, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
            else         avx2_p32_run_pivots_impl<true, false, false, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
        }
    } else {
        if (large_n) avx2_p32_run_pivots_impl<false, true, true, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, nullptr);
        else         avx2_p32_run_pivots_impl<false, true, false, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, nullptr);
    }
}

static inline void avx2_p32_eval_res_row(const P32DecodeStripPlan& plan,
                                         uint32_t row,
                                         const uint8_t* const* input_ptrs,
                                         size_t off,
                                         size_t strip_len,
                                         const uint8_t* d_stripe,
                                         bool check_p0,
                                         uint8_t* dst64) noexcept {
    const uint32_t pkt_count = plan.pkt_count;
    const uint32_t k = plan.k;
    const uint64_t* is_p0 = plan.opt_is_p0_col;
    __m256i lo = _mm256_setzero_si256();
    __m256i hi = _mm256_setzero_si256();
    auto xor_col = [&](uint32_t v) noexcept {
        if (!check_p0 || (((is_p0[v >> 6u] >> (v & 63u)) & 1u) != 0u)) {
            const uint8_t* sp = d_stripe + static_cast<size_t>(v) * 64u;
            lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
            hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
        }
    };
    if (row < pkt_count) {
        const uint32_t pid = plan.pkt_ids[row];
        const uint16_t* p = plan.rep_supp + static_cast<size_t>(row) * plan.max_supp_deg;
        if (pid >= k) {
            load_strip_2x256(input_ptrs[row] + off, strip_len, lo, hi);
            const uint32_t rlen = (plan.max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
            for (uint32_t t = 0u; t < rlen; ++t) xor_col(p[t]);
        } else {
            const uint32_t packed = p[0];
            const uint32_t blk_base = pid & ~7u;
            avx2_p32_load_sys_rhs(packed >> 8u, blk_base, plan.out_to_slot, input_ptrs, off, strip_len, lo, hi);
            const uint16_t tag3 = p[3];
            if (tag3 < 0x8000u) {
                const uint8_t* sp0 = d_stripe + static_cast<size_t>(tag3) * 64u;
                lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp0)));
                hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp0 + 32)));
                if (p[4] != 0xFFFFu) {
                    const uint8_t* sp1 = d_stripe + static_cast<size_t>(p[4]) * 64u;
                    lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp1)));
                    hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp1 + 32)));
                }
            } else if (tag3 != 0xFFFEu) {
                if (tag3 != 0xFFFFu) {
                    const uint32_t cnt = tag3 & 0x1Fu;
                    const uint16_t* lp = plan.sys_leaf_pool + p[4];
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        const uint8_t* sp = d_stripe + static_cast<size_t>(lp[t]) * 64u;
                        lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                        hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
                    }
                } else {
                    uint32_t gmask = packed & 0xFFu;
                    uint16_t leaves[16];
                    uint32_t cnt = 0u;
                    while (gmask != 0u) {
                        const uint32_t bit_j = ctz64_fast(gmask);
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
            }
        }
    } else {
        const uint32_t pr = row - pkt_count;
        for (uint32_t idx = plan.pre_off[pr]; idx < plan.pre_off[pr + 1u]; ++idx) xor_col(plan.pre_cols[idx]);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64), lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst64 + 32), hi);
}

static bool avx2_gfni_p32_solve_strip_64(const P32DecodeStripPlan* plan,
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
    const bool fuse_bkt = (plan->q_chk == 0u);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);

    if (fuse_bkt) std::memset(shared_stage, 0, static_cast<size_t>(m3_blk) * 512u);
    for (uint32_t i = 0u; i < u; ++i) {
        std::memset(d_stripe + static_cast<size_t>(C[p0 + i]) * 64u, 0, 64u);
    }
    avx2_p32_run_pivots(*plan, input_ptrs, off, strip_len, d_stripe, nullptr, fuse_bkt ? shared_stage : nullptr);
    if (fuse_bkt) {
        for (uint32_t bj = 0u; bj < m3_blk; ++bj) avx2_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        avx2_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, 8u, m3_blk, false);
    }

    alignas(32) uint8_t w_last[512];
    if (compact_w) std::memset(w_last, 0, sizeof(w_last));

    if (q > 0u) {
        if (plan->q_chk > 0u && chk_blk > 8u) return false;
        if (!compact_w) {
            const size_t e_padded = static_cast<size_t>(q_blk) * 8u;
            for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
                avx2_p32_eval_res_row(*plan, O[p0 + m_idx], input_ptrs, off, strip_len, d_stripe, false,
                                      shared_stage + static_cast<size_t>(m_idx) * 64u);
            }
            for (size_t z = q; z < e_padded; ++z) std::memset(shared_stage + z * 64u, 0, 64u);
            for (uint32_t bj = 0u; bj < q_blk; ++bj) avx2_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
            if (plan->q_chk > 0u) {
                avx2_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->Q_bot_panels, chk_blk, q_blk, false);
                const size_t chk_rows = static_cast<size_t>(chk_blk) * 8u;
                for (size_t i = 0u; i < chk_rows; ++i) {
                    if (avx2_gfni_or_reduce_64(ab_buf + i * 64u) != 0u) return false;
                }
            }
            if (r_blk > 0u) avx2_gfni_panel_matvec_impl(w_buf, shared_stage, plan->Q_top_panels, r_blk, q_blk, false);
        } else {
            uint32_t max_chunk_b = static_cast<uint32_t>(plan->shared_stage_bytes / 512u);
            if (max_chunk_b == 0u) max_chunk_b = 1u;
            if (plan->q_chk > 0u) std::memset(ab_buf, 0, static_cast<size_t>(chk_blk) * 512u);
            alignas(32) uint8_t w8[512];
            for (uint32_t bj0 = 0u; bj0 < q_blk; bj0 += max_chunk_b) {
                const uint32_t chunk_b = (q_blk - bj0 < max_chunk_b) ? (q_blk - bj0) : max_chunk_b;
                const uint32_t m_base = bj0 * 8u;
                const uint32_t m_end = (m_base + chunk_b * 8u < q) ? (m_base + chunk_b * 8u) : q;
                const uint32_t m_cnt = m_end - m_base;
                for (uint32_t ri = 0u; ri < m_cnt; ++ri) {
                    avx2_p32_eval_res_row(*plan, O[p0 + m_base + ri], input_ptrs, off, strip_len, d_stripe, true,
                                          shared_stage + static_cast<size_t>(ri) * 64u);
                }
                for (uint32_t ri = m_cnt; ri < chunk_b * 8u; ++ri) std::memset(shared_stage + static_cast<size_t>(ri) * 64u, 0, 64u);
                for (uint32_t bj = 0u; bj < chunk_b; ++bj) avx2_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
                if (plan->q_chk > 0u) {
                    for (uint32_t bi = 0u; bi < chk_blk; ++bi) {
                        avx2_gfni_panel_matvec_impl(ab_buf + static_cast<size_t>(bi) * 512u, shared_stage,
                                                    plan->Q_bot_panels + static_cast<size_t>(bi) * q_blk + bj0, 1u, chunk_b, true);
                    }
                }
                for (uint32_t bi = 0u; bi < r_blk; ++bi) {
                    const bool full_blk = (bi * 8u + 8u <= rank_r);
                    const uint32_t b8 = bi * 8u;
                    if (bj0 == 0u) {
                        avx2_gfni_panel_matvec_impl(w8, shared_stage,
                                                    plan->Q_top_panels + static_cast<size_t>(bi) * q_blk + bj0, 1u, chunk_b, false);
                    } else {
                        if (full_blk) {
                            for (uint32_t ri = 0u; ri < 8u; ++ri) {
                                std::memcpy(w8 + ri * 64u, d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + ri]]) * 64u, 64u);
                            }
                        } else {
                            std::memcpy(w8, w_last, 512u);
                        }
                        avx2_gfni_panel_matvec_impl(w8, shared_stage,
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
                const size_t chk_rows = static_cast<size_t>(chk_blk) * 8u;
                for (size_t i = 0u; i < chk_rows; ++i) {
                    if (avx2_gfni_or_reduce_64(ab_buf + i * 64u) != 0u) return false;
                }
            }
        }
    }

    if (!fuse_bkt) {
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
                avx2_xor_64_inline(b0 + static_cast<size_t>(r0) * 64u, src);
                avx2_xor_64_inline(b1 + static_cast<size_t>(r1) * 64u, src);
                avx2_xor_64_inline(b2 + static_cast<size_t>(r2) * 64u, src);
            }
        } else {
            for (uint32_t step = 0u; step < p0; ++step) {
                const uint32_t c = C[step];
                const uint8_t* src = d_stripe + static_cast<size_t>(c) * 64u;
                const uint8_t* t3 = tc + static_cast<size_t>(c) * 3u;
                avx2_xor_64_inline(b0 + static_cast<size_t>(t3[0]) * 64u, src);
                avx2_xor_64_inline(b1 + static_cast<size_t>(t3[1]) * 64u, src);
                avx2_xor_64_inline(b2 + static_cast<size_t>(t3[2]) * 64u, src);
            }
        }
        for (uint32_t bj = 0u; bj < m3_blk; ++bj) avx2_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        avx2_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, 8u, m3_blk, false);
    }

    if (r_blk > 0u) {
        if (!compact_w) {
            avx2_gfni_panel_matvec_impl(ab_buf, w_buf, plan->U_p_panels, 8u, r_blk, true);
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
                    avx2_gfni_panel_matvec_impl(ab_buf + static_cast<size_t>(ui) * 512u, shared_stage,
                                                plan->U_p_panels + static_cast<size_t>(ui) * r_blk + bi0, 1u, chunk_r, true);
                }
            }
        }
    }

    for (uint32_t bi = 0u; bi < 8u; ++bi) avx2_transpose_8x64_inline(ab_buf + static_cast<size_t>(bi) * 512u);
    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + 2048u;
    for (uint32_t r = 0u; r < 32u; ++r) {
        uint8_t* ra = rh_buf + static_cast<size_t>(r) * 64u;
        const uint8_t* rb = if_buf + static_cast<size_t>(r) * 64u;
        const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ra));
        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ra + 32));
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ra), _mm256_xor_si256(va0, avx2_gf64_xt_vec(vb0, vzero, vpoly)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ra + 32), _mm256_xor_si256(va1, avx2_gf64_xt_vec(vb1, vzero, vpoly)));
    }
    if (!avx2_execute_pencil_64_panels_inline(
            plan->pencil, plan->pencil_panels, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    if (!compact_w) {
        if (rank_r > 0u) {
            if (free_f > 0u) {
                for (size_t z = free_f; z < static_cast<size_t>(f_blk) * 8u; ++z) std::memset(if_buf + z * 64u, 0, 64u);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) avx2_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
                avx2_gfni_panel_matvec_impl(w_buf, if_buf, plan->Y_panels, r_blk, f_blk, true);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) avx2_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
            }
            for (uint32_t bi = 0u; bi < r_blk; ++bi) avx2_transpose_8x64_inline(w_buf + static_cast<size_t>(bi) * 512u);
        }
        for (uint32_t i = 0u; i < rank_r; ++i) {
            std::memcpy(d_stripe + static_cast<size_t>(C[p0 + piv_cols[i]]) * 64u, w_buf + static_cast<size_t>(i) * 64u, 64u);
        }
    } else if (rank_r > 0u) {
        if (free_f > 0u) {
            for (size_t z = free_f; z < static_cast<size_t>(f_blk) * 8u; ++z) std::memset(if_buf + z * 64u, 0, 64u);
            for (uint32_t bj = 0u; bj < f_blk; ++bj) avx2_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
        }
        alignas(32) uint8_t w8[512];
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
            if (free_f > 0u) avx2_gfni_panel_matvec_impl(w8, if_buf, plan->Y_panels + static_cast<size_t>(bi) * f_blk, 1u, f_blk, true);
            avx2_transpose_8x64_inline(w8);
            for (uint32_t ri = 0u; ri < r_lim; ++ri) {
                std::memcpy(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + ri]]) * 64u, w8 + ri * 64u, 64u);
            }
        }
        if (free_f > 0u) {
            for (uint32_t bj = 0u; bj < f_blk; ++bj) avx2_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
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
                    const uint8_t* a = lut + static_cast<size_t>(m4) * 64u;
                    uint8_t* d = lut + static_cast<size_t>(m4 | bit) * 64u;
                    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
                    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32));
                    const __m256i e0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(eb));
                    const __m256i e1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(eb + 32));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), _mm256_xor_si256(a0, e0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 32), _mm256_xor_si256(a1, e1));
                }
            }
        }
        zj_lut = shared_stage;
    }
    avx2_p32_run_pivots(*plan, input_ptrs, off, strip_len, d_stripe, zj_lut, nullptr);
    return true;
}

static void avx2_gfni_p32_emit_sys_64(const P32EmitSysPlan* plan,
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
    for (uint32_t ub = 0u; ub < 4u; ++ub) avx2_transpose_8x64_inline(zj_tr + static_cast<size_t>(ub) * 512u);

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint8_t pres = sys_present[bj];
        if (pres == 0xFFu) continue;
        const uint32_t base = bj * 8u;
        uint32_t pqt_rows[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t pos = P0[base + j];
            if (opt_pqt == nullptr) pqt_rows[j] = avx2_bitrev32(avx2_p32_raw_qtoe(xi_words, pos));
            const uint8_t* s0 = d_stripe + static_cast<size_t>(L[pos]) * 64u;
            __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
            __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32));
            if (pos >= 8u) {
                const uint8_t* s1 = d_stripe + static_cast<size_t>(L[pos - 8u]) * 64u;
                lo = _mm256_xor_si256(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1)));
                hi = _mm256_xor_si256(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp8 + static_cast<size_t>(j) * 64u), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp8 + static_cast<size_t>(j) * 64u + 32u), hi);
        }
        avx2_transpose_8x64_inline(tmp8);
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
        avx2_gfni_panel_matvec_impl(tmp8, zj_tr, pqt_ptr, 1u, 4u, true);
        const uint8_t* gb = G_blocks + base;
        const uint64_t g_blk =
            (static_cast<uint64_t>(gb[0]) << 56u) | (static_cast<uint64_t>(gb[1]) << 48u) |
            (static_cast<uint64_t>(gb[2]) << 40u) | (static_cast<uint64_t>(gb[3]) << 32u) |
            (static_cast<uint64_t>(gb[4]) << 24u) | (static_cast<uint64_t>(gb[5]) << 16u) |
            (static_cast<uint64_t>(gb[6]) <<  8u) |  static_cast<uint64_t>(gb[7]);
        avx2_gfni_panel_matvec_impl(out8, tmp8, &g_blk, 1u, 1u, false);
        avx2_transpose_8x64_inline(out8);

        for (uint32_t j = 0u; j < 8u; ++j) {
            if (((pres >> j) & 1u) != 0u) continue;
            const uint16_t slot = out_to_slot[base + j];
            uint8_t* dst = borrow ? pkt_slots[slot] : (staging_base + static_cast<size_t>(slot) * stage_stride);
            std::memcpy(dst + off, out8 + static_cast<size_t>(j) * 64u, strip_len);
        }
    }
}

static inline __m256i avx2_gf16_mac_one(__m256i acc, __m256i v, __m256i vs, uint16_t c) noexcept {
    if (c == 0u) return acc;
    if (c == 1u) return _mm256_xor_si256(acc, v);
    const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
    const __m256i k_dir = _mm256_set1_epi16(static_cast<short>(avx2_s5_pack2_iso(b0, static_cast<uint8_t>(b0 ^ b1))));
    const __m256i k_crs = _mm256_set1_epi16(static_cast<short>(avx2_s5_pack2_iso(kAvx2S5Gf8.mul20[b1], b1)));
    return _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k_dir), _mm256_gf2p8mul_epi8(vs, k_crs)));
}

static void avx2_gfni_gf16_cauchy_accum(uint8_t* const* dst_ptrs,
                                        size_t dst_count,
                                        const uint8_t* const* src_ptrs,
                                        size_t src_count,
                                        const uint16_t* coeffs,
                                        size_t coeff_stride,
                                        size_t off,
                                        size_t strip_len,
                                        bool zero_dst) noexcept {
    const size_t total_n = strip_len & ~size_t{1u};
    if (dst_count == 0u || total_n == 0u) return;
    if (src_count == 0u) {
        if (zero_dst) {
            for (size_t d = 0u; d < dst_count; ++d) std::memset(dst_ptrs[d] + off, 0, total_n);
        }
        return;
    }

    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v20   = avx2_s5_bcast_mat(0x20u);
    const __m256i sh_de = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

    // Deferred-Karatsuba byte-plane kernel over 64 B chunks (VEX.256 only!)
    alignas(32) uint8_t sp_buf[64u * 96u];
    size_t pos = 0u;
    for (; pos + 64u <= total_n; pos += 64u) {
        const size_t cur_off = off + pos;
        for (size_t s0 = 0u; s0 < src_count; s0 += 64u) {
            const size_t sub_s = (src_count - s0 < 64u) ? (src_count - s0) : 64u;
            const bool first_zero = zero_dst && (s0 == 0u);
            for (size_t s = 0u; s < sub_s; ++s) {
                const uint8_t* p = src_ptrs[s0 + s] + cur_off;
                const __m256i t0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), sh_de);
                const __m256i t1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32u)), sh_de);
                const __m256i p0 = _mm256_unpacklo_epi64(t0, t1);
                const __m256i p1 = _mm256_unpackhi_epi64(t0, t1);
                uint8_t* out_s = sp_buf + s * 96u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s),       p0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 32u), p1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 64u), _mm256_xor_si256(p0, p1));
            }
            auto finalize_64 = [&](uint8_t* dst, __m256i a0, __m256i a1, __m256i a2) noexcept {
                const __m256i out0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(a1, v20, 0));
                const __m256i out1 = _mm256_xor_si256(a2, a0);
                __m256i z0 = _mm256_unpacklo_epi8(out0, out1);
                __m256i z1 = _mm256_unpackhi_epi8(out0, out1);
                if (!first_zero) {
                    z0 = _mm256_xor_si256(z0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)));
                    z1 = _mm256_xor_si256(z1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),       z0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), z1);
            };
            size_t d = 0u;
            for (; d + 2u <= dst_count; d += 2u) {
                __m256i a00 = vzero, a01 = vzero, a02 = vzero;
                __m256i a10 = vzero, a11 = vzero, a12 = vzero;
                const uint16_t* c0 = coeffs + (d + 0u) * coeff_stride + s0;
                const uint16_t* c1 = coeffs + (d + 1u) * coeff_stride + s0;
                const uint8_t* sp = sp_buf;
                for (size_t s = 0u; s < sub_s; ++s, sp += 96u) {
                    const __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sp));
                    const __m256i q1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                    const __m256i q2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 64u));
                    const uint16_t w0 = c0[s];
                    const uint8_t u00 = static_cast<uint8_t>(w0), u01 = static_cast<uint8_t>(w0 >> 8u);
                    a00 = _mm256_xor_si256(a00, _mm256_gf2p8affine_epi64_epi8(q0, avx2_s5_bcast_mat(u00), 0));
                    a01 = _mm256_xor_si256(a01, _mm256_gf2p8affine_epi64_epi8(q1, avx2_s5_bcast_mat(u01), 0));
                    a02 = _mm256_xor_si256(a02, _mm256_gf2p8affine_epi64_epi8(q2, avx2_s5_bcast_mat(static_cast<uint8_t>(u00 ^ u01)), 0));

                    const uint16_t w1 = c1[s];
                    const uint8_t u10 = static_cast<uint8_t>(w1), u11 = static_cast<uint8_t>(w1 >> 8u);
                    a10 = _mm256_xor_si256(a10, _mm256_gf2p8affine_epi64_epi8(q0, avx2_s5_bcast_mat(u10), 0));
                    a11 = _mm256_xor_si256(a11, _mm256_gf2p8affine_epi64_epi8(q1, avx2_s5_bcast_mat(u11), 0));
                    a12 = _mm256_xor_si256(a12, _mm256_gf2p8affine_epi64_epi8(q2, avx2_s5_bcast_mat(static_cast<uint8_t>(u10 ^ u11)), 0));
                }
                finalize_64(dst_ptrs[d + 0u] + cur_off, a00, a01, a02);
                finalize_64(dst_ptrs[d + 1u] + cur_off, a10, a11, a12);
            }
            for (; d < dst_count; ++d) {
                __m256i a0 = vzero, a1 = vzero, a2 = vzero;
                const uint16_t* c0 = coeffs + d * coeff_stride + s0;
                const uint8_t* sp = sp_buf;
                for (size_t s = 0u; s < sub_s; ++s, sp += 96u) {
                    const uint16_t w = c0[s];
                    const uint8_t u0 = static_cast<uint8_t>(w), u1 = static_cast<uint8_t>(w >> 8u);
                    a0 = _mm256_xor_si256(a0, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp)),       avx2_s5_bcast_mat(u0), 0));
                    a1 = _mm256_xor_si256(a1, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 32u)), avx2_s5_bcast_mat(u1), 0));
                    a2 = _mm256_xor_si256(a2, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 64u)), avx2_s5_bcast_mat(static_cast<uint8_t>(u0 ^ u1)), 0));
                }
                finalize_64(dst_ptrs[d] + cur_off, a0, a1, a2);
            }
        }
    }

    if (pos < total_n) {
        const size_t n = total_n - pos;
        const size_t cur_off = off + pos;
        const __m256i v_iso = _mm256_set1_epi64x(static_cast<long long>(kAvx2S5PascalIso));
        const __m256i shuf16 = _mm256_setr_epi8(
            1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
            1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
        alignas(32) uint8_t dtmp[64];
        alignas(32) uint8_t stmp[64];
        for (size_t d = 0u; d < dst_count; ++d) {
            if (zero_dst) std::memset(dtmp, 0, 64u);
            else { std::memcpy(dtmp, dst_ptrs[d] + cur_off, n); std::memset(dtmp + n, 0, 64u - n); }
            __m256i a0 = _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(dtmp)), v_iso, 0);
            __m256i a1 = _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(dtmp + 32)), v_iso, 0);
            const uint16_t* c0 = coeffs + d * coeff_stride;
            for (size_t s = 0u; s < src_count; ++s) {
                std::memcpy(stmp, src_ptrs[s] + cur_off, n);
                std::memset(stmp + n, 0, 64u - n);
                const __m256i v0 = _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(stmp)), v_iso, 0);
                const __m256i v1 = _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(stmp + 32)), v_iso, 0);
                a0 = avx2_gf16_mac_one(a0, v0, _mm256_shuffle_epi8(v0, shuf16), c0[s]);
                if (n > 32u) a1 = avx2_gf16_mac_one(a1, v1, _mm256_shuffle_epi8(v1, shuf16), c0[s]);
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(dtmp), _mm256_gf2p8affine_epi64_epi8(a0, v_iso, 0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dtmp + 32), _mm256_gf2p8affine_epi64_epi8(a1, v_iso, 0));
            std::memcpy(dst_ptrs[d] + cur_off, dtmp, n);
        }
    }
}

static void avx2_gfni_gf32_deinterleave_64(const uint8_t* p, uint8_t* out_144) noexcept {
    const __m128i sh4 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m128i t0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)),        sh4);
    const __m128i t1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16u)),  sh4);
    const __m128i t2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32u)),  sh4);
    const __m128i t3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48u)),  sh4);
    const __m128i u0 = _mm_unpacklo_epi32(t0, t1);
    const __m128i u1 = _mm_unpackhi_epi32(t0, t1);
    const __m128i u2 = _mm_unpacklo_epi32(t2, t3);
    const __m128i u3 = _mm_unpackhi_epi32(t2, t3);
    const __m128i p0 = _mm_unpacklo_epi64(u0, u2);
    const __m128i p1 = _mm_unpackhi_epi64(u0, u2);
    const __m128i p2 = _mm_unpacklo_epi64(u1, u3);
    const __m128i p3 = _mm_unpackhi_epi64(u1, u3);
    const __m128i p01 = _mm_xor_si128(p0, p1);
    const __m128i p23 = _mm_xor_si128(p2, p3);
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 0u * 16u), p0);
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 1u * 16u), p1);
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 2u * 16u), p01);
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 3u * 16u), p2);
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 4u * 16u), p3);
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 5u * 16u), p23);
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 6u * 16u), _mm_xor_si128(p0, p2));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 7u * 16u), _mm_xor_si128(p1, p3));
    _mm_store_si128(reinterpret_cast<__m128i*>(out_144 + 8u * 16u), _mm_xor_si128(p01, p23));
}

static void avx2_gfni_gf32_cauchy_accum(uint8_t* const* dst_ptrs,
                                        size_t dst_count,
                                        const uint8_t* const* src_ptrs,
                                        size_t src_count,
                                        const uint32_t* coeffs,
                                        size_t coeff_stride,
                                        size_t off,
                                        size_t strip_len,
                                        bool zero_dst) noexcept {
    const size_t total_n = strip_len & ~size_t{3u};
    if (dst_count == 0u || total_n == 0u) return;
    if (src_count == 0u) {
        if (zero_dst) {
            for (size_t d = 0u; d < dst_count; ++d) std::memset(dst_ptrs[d] + off, 0, total_n);
        }
        return;
    }

    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v20   = avx2_s5_bcast_mat(0x20u);
    const __m256i v74   = avx2_s5_bcast_mat(0x74u);
    const __m256i sh4   = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    // 2-level Deferred-Karatsuba byte-plane kernel over 128 B chunks (VEX.256 only!)
    alignas(32) uint8_t sp_buf[32u * 288u];
    size_t pos = 0u;
    for (; pos + 128u <= total_n; pos += 128u) {
        const size_t cur_off = off + pos;
        for (size_t s0 = 0u; s0 < src_count; s0 += 32u) {
            const size_t sub_s = (src_count - s0 < 32u) ? (src_count - s0) : 32u;
            const bool first_zero = zero_dst && (s0 == 0u);
            for (size_t s = 0u; s < sub_s; ++s) {
                const uint8_t* p = src_ptrs[s0 + s] + cur_off;
                const __m256i t0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),        sh4);
                const __m256i t1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32u)),  sh4);
                const __m256i t2 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64u)),  sh4);
                const __m256i t3 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96u)),  sh4);
                const __m256i u0 = _mm256_unpacklo_epi32(t0, t1);
                const __m256i u1 = _mm256_unpackhi_epi32(t0, t1);
                const __m256i u2 = _mm256_unpacklo_epi32(t2, t3);
                const __m256i u3 = _mm256_unpackhi_epi32(t2, t3);
                const __m256i p0 = _mm256_unpacklo_epi64(u0, u2);
                const __m256i p1 = _mm256_unpackhi_epi64(u0, u2);
                const __m256i p2 = _mm256_unpacklo_epi64(u1, u3);
                const __m256i p3 = _mm256_unpackhi_epi64(u1, u3);
                const __m256i p01 = _mm256_xor_si256(p0, p1);
                const __m256i p23 = _mm256_xor_si256(p2, p3);
                uint8_t* out_s = sp_buf + s * 288u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 0u * 32u), p0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 1u * 32u), p1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 2u * 32u), p01);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 3u * 32u), p2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 4u * 32u), p3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 5u * 32u), p23);
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 6u * 32u), _mm256_xor_si256(p0, p2));
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 7u * 32u), _mm256_xor_si256(p1, p3));
                _mm256_store_si256(reinterpret_cast<__m256i*>(out_s + 8u * 32u), _mm256_xor_si256(p01, p23));
            }
            for (size_t d = 0u; d < dst_count; ++d) {
                __m256i al0 = vzero, al1 = vzero, al2 = vzero;
                __m256i ah0 = vzero, ah1 = vzero, ah2 = vzero;
                __m256i as0 = vzero, as1 = vzero, as2 = vzero;
                const uint32_t* c0 = coeffs + d * coeff_stride + s0;
                const uint8_t* sp = sp_buf;
                for (size_t s = 0u; s < sub_s; ++s, sp += 288u) {
                    const uint32_t w0 = c0[s];
                    const uint8_t u0 = static_cast<uint8_t>(w0);
                    const uint8_t u1 = static_cast<uint8_t>(w0 >> 8u);
                    const uint8_t u2 = static_cast<uint8_t>(w0 >> 16u);
                    const uint8_t u3 = static_cast<uint8_t>(w0 >> 24u);
                    const uint8_t u01 = static_cast<uint8_t>(u0 ^ u1);
                    const uint8_t u23 = static_cast<uint8_t>(u2 ^ u3);
                    al0 = _mm256_xor_si256(al0, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 0u * 32u)), avx2_s5_bcast_mat(u0), 0));
                    al1 = _mm256_xor_si256(al1, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 1u * 32u)), avx2_s5_bcast_mat(u1), 0));
                    al2 = _mm256_xor_si256(al2, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 2u * 32u)), avx2_s5_bcast_mat(u01), 0));
                    ah0 = _mm256_xor_si256(ah0, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 3u * 32u)), avx2_s5_bcast_mat(u2), 0));
                    ah1 = _mm256_xor_si256(ah1, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 4u * 32u)), avx2_s5_bcast_mat(u3), 0));
                    ah2 = _mm256_xor_si256(ah2, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 5u * 32u)), avx2_s5_bcast_mat(u23), 0));
                    as0 = _mm256_xor_si256(as0, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 6u * 32u)), avx2_s5_bcast_mat(static_cast<uint8_t>(u0 ^ u2)), 0));
                    as1 = _mm256_xor_si256(as1, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 7u * 32u)), avx2_s5_bcast_mat(static_cast<uint8_t>(u1 ^ u3)), 0));
                    as2 = _mm256_xor_si256(as2, _mm256_gf2p8affine_epi64_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(sp + 8u * 32u)), avx2_s5_bcast_mat(static_cast<uint8_t>(u01 ^ u23)), 0));
                }
                const __m256i lo0 = _mm256_xor_si256(al0, _mm256_gf2p8affine_epi64_epi8(al1, v20, 0));
                const __m256i lo1 = _mm256_xor_si256(al2, al0);
                const __m256i hi0 = _mm256_xor_si256(ah0, _mm256_gf2p8affine_epi64_epi8(ah1, v20, 0));
                const __m256i hi1 = _mm256_xor_si256(ah2, ah0);
                const __m256i sm0 = _mm256_xor_si256(as0, _mm256_gf2p8affine_epi64_epi8(as1, v20, 0));
                const __m256i sm1 = _mm256_xor_si256(as2, as0);
                const __m256i o0  = _mm256_xor_si256(lo0, _mm256_gf2p8affine_epi64_epi8(hi1, v74, 0));
                const __m256i o1  = _mm256_xor_si256(lo1, _mm256_gf2p8affine_epi64_epi8(_mm256_xor_si256(hi0, hi1), v20, 0));
                const __m256i o2  = _mm256_xor_si256(sm0, lo0);
                const __m256i o3  = _mm256_xor_si256(sm1, lo1);
                const __m256i w0  = _mm256_unpacklo_epi8(o0, o1);
                const __m256i w1  = _mm256_unpackhi_epi8(o0, o1);
                const __m256i w2  = _mm256_unpacklo_epi8(o2, o3);
                const __m256i w3  = _mm256_unpackhi_epi8(o2, o3);
                __m256i z0 = _mm256_unpacklo_epi16(w0, w2);
                __m256i z1 = _mm256_unpackhi_epi16(w0, w2);
                __m256i z2 = _mm256_unpacklo_epi16(w1, w3);
                __m256i z3 = _mm256_unpackhi_epi16(w1, w3);
                uint8_t* dst = dst_ptrs[d] + cur_off;
                if (!first_zero) {
                    z0 = _mm256_xor_si256(z0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)));
                    z1 = _mm256_xor_si256(z1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u)));
                    z2 = _mm256_xor_si256(z2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 64u)));
                    z3 = _mm256_xor_si256(z3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 96u)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),       z0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), z1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 64u), z2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 96u), z3);
            }
        }
    }

    if (pos < total_n) {
        const __m128i vzero128 = _mm_setzero_si128();
        const __m128i v20_128  = avx2_s5_bcast_mat128(0x20u);
        const __m128i v74_128  = avx2_s5_bcast_mat128(0x74u);
        alignas(16) uint8_t tmp_in[64];
        alignas(16) uint8_t tmp_out[64];
        for (; pos < total_n; pos += 64u) {
            const size_t n = (total_n - pos < 64u) ? (total_n - pos) : 64u;
            const size_t cur_off = off + pos;
            for (size_t s0 = 0u; s0 < src_count; s0 += 32u) {
                const size_t sub_s = (src_count - s0 < 32u) ? (src_count - s0) : 32u;
                const bool first_zero = zero_dst && (s0 == 0u);
                for (size_t s = 0u; s < sub_s; ++s) {
                    const uint8_t* p = src_ptrs[s0 + s] + cur_off;
                    if (n < 64u) {
                        std::memcpy(tmp_in, p, n);
                        std::memset(tmp_in + n, 0, 64u - n);
                        p = tmp_in;
                    }
                    avx2_gfni_gf32_deinterleave_64(p, sp_buf + s * 144u);
                }
                for (size_t d = 0u; d < dst_count; ++d) {
                    __m128i al0 = vzero128, al1 = vzero128, al2 = vzero128;
                    __m128i ah0 = vzero128, ah1 = vzero128, ah2 = vzero128;
                    __m128i as0 = vzero128, as1 = vzero128, as2 = vzero128;
                    const uint32_t* c0 = coeffs + d * coeff_stride + s0;
                    const uint8_t* sp = sp_buf;
                    for (size_t s = 0u; s < sub_s; ++s, sp += 144u) {
                        const uint32_t w0 = c0[s];
                        const uint8_t u0 = static_cast<uint8_t>(w0);
                        const uint8_t u1 = static_cast<uint8_t>(w0 >> 8u);
                        const uint8_t u2 = static_cast<uint8_t>(w0 >> 16u);
                        const uint8_t u3 = static_cast<uint8_t>(w0 >> 24u);
                        const uint8_t u01 = static_cast<uint8_t>(u0 ^ u1);
                        const uint8_t u23 = static_cast<uint8_t>(u2 ^ u3);
                        al0 = _mm_xor_si128(al0, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 0u * 16u)), avx2_s5_bcast_mat128(u0), 0));
                        al1 = _mm_xor_si128(al1, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 1u * 16u)), avx2_s5_bcast_mat128(u1), 0));
                        al2 = _mm_xor_si128(al2, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 2u * 16u)), avx2_s5_bcast_mat128(u01), 0));
                        ah0 = _mm_xor_si128(ah0, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 3u * 16u)), avx2_s5_bcast_mat128(u2), 0));
                        ah1 = _mm_xor_si128(ah1, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 4u * 16u)), avx2_s5_bcast_mat128(u3), 0));
                        ah2 = _mm_xor_si128(ah2, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 5u * 16u)), avx2_s5_bcast_mat128(u23), 0));
                        as0 = _mm_xor_si128(as0, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 6u * 16u)), avx2_s5_bcast_mat128(static_cast<uint8_t>(u0 ^ u2)), 0));
                        as1 = _mm_xor_si128(as1, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 7u * 16u)), avx2_s5_bcast_mat128(static_cast<uint8_t>(u1 ^ u3)), 0));
                        as2 = _mm_xor_si128(as2, _mm_gf2p8affine_epi64_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(sp + 8u * 16u)), avx2_s5_bcast_mat128(static_cast<uint8_t>(u01 ^ u23)), 0));
                    }
                    const __m128i lo0 = _mm_xor_si128(al0, _mm_gf2p8affine_epi64_epi8(al1, v20_128, 0));
                    const __m128i lo1 = _mm_xor_si128(al2, al0);
                    const __m128i hi0 = _mm_xor_si128(ah0, _mm_gf2p8affine_epi64_epi8(ah1, v20_128, 0));
                    const __m128i hi1 = _mm_xor_si128(ah2, ah0);
                    const __m128i sm0 = _mm_xor_si128(as0, _mm_gf2p8affine_epi64_epi8(as1, v20_128, 0));
                    const __m128i sm1 = _mm_xor_si128(as2, as0);
                    const __m128i o0  = _mm_xor_si128(lo0, _mm_gf2p8affine_epi64_epi8(hi1, v74_128, 0));
                    const __m128i o1  = _mm_xor_si128(lo1, _mm_gf2p8affine_epi64_epi8(_mm_xor_si128(hi0, hi1), v20_128, 0));
                    const __m128i o2  = _mm_xor_si128(sm0, lo0);
                    const __m128i o3  = _mm_xor_si128(sm1, lo1);
                    const __m128i w0  = _mm_unpacklo_epi8(o0, o1);
                    const __m128i w1  = _mm_unpackhi_epi8(o0, o1);
                    const __m128i w2  = _mm_unpacklo_epi8(o2, o3);
                    const __m128i w3  = _mm_unpackhi_epi8(o2, o3);
                    __m128i z0 = _mm_unpacklo_epi16(w0, w2);
                    __m128i z1 = _mm_unpackhi_epi16(w0, w2);
                    __m128i z2 = _mm_unpacklo_epi16(w1, w3);
                    __m128i z3 = _mm_unpackhi_epi16(w1, w3);
                    uint8_t* dst = dst_ptrs[d] + cur_off;
                    if (n == 64u) {
                        if (!first_zero) {
                            z0 = _mm_xor_si128(z0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst)));
                            z1 = _mm_xor_si128(z1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 16u)));
                            z2 = _mm_xor_si128(z2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 32u)));
                            z3 = _mm_xor_si128(z3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 48u)));
                        }
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),       z0);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u), z1);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u), z2);
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u), z3);
                    } else {
                        _mm_store_si128(reinterpret_cast<__m128i*>(tmp_out),       z0);
                        _mm_store_si128(reinterpret_cast<__m128i*>(tmp_out + 16u), z1);
                        _mm_store_si128(reinterpret_cast<__m128i*>(tmp_out + 32u), z2);
                        _mm_store_si128(reinterpret_cast<__m128i*>(tmp_out + 48u), z3);
                        if (first_zero) {
                            std::memcpy(dst, tmp_out, n);
                        } else {
                            for (size_t i = 0u; i < n; ++i) dst[i] ^= tmp_out[i];
                        }
                    }
                }
            }
        }
    }
}

static inline uint64_t avx2_pack_8x8_gfni_col_bytes(uint64_t x) noexcept {
    uint64_t t = (x ^ (x >> 7u)) & UINT64_C(0x00AA00AA00AA00AA);
    x = x ^ t ^ (t << 7u);
    t = (x ^ (x >> 14u)) & UINT64_C(0x0000CCCC0000CCCC);
    x = x ^ t ^ (t << 14u);
    t = (x ^ (x >> 28u)) & UINT64_C(0x00000000F0F0F0F0);
    x = x ^ t ^ (t << 28u);
    return ((x & UINT64_C(0x00000000000000FF)) << 56u) |
           ((x & UINT64_C(0x000000000000FF00)) << 40u) |
           ((x & UINT64_C(0x0000000000FF0000)) << 24u) |
           ((x & UINT64_C(0x00000000FF000000)) <<  8u) |
           ((x & UINT64_C(0x000000FF00000000)) >>  8u) |
           ((x & UINT64_C(0x0000FF0000000000)) >> 24u) |
           ((x & UINT64_C(0x00FF000000000000)) >> 40u) |
           ((x & UINT64_C(0xFF00000000000000)) >> 56u);
}

static void avx2_gfni_b32_dense_accum_64(uint8_t* rhs_a,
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
    alignas(32) uint8_t blk[512];
    for (size_t s = 0u; s < count; s += 8u) {
        const size_t rem = (count - s < 8u) ? (count - s) : 8u;
        for (size_t j = 0u; j < rem; ++j) {
            std::memcpy(blk + j * 64u, ptrs[s + j] + off, strip_len);
            if (strip_len < 64u) std::memset(blk + j * 64u + strip_len, 0, 64u - strip_len);
        }
        if (rem < 8u) std::memset(blk + rem * 64u, 0, (8u - rem) * 64u);
        avx2_transpose_8x64_inline(blk);

        uint64_t col_b[8] = {};
        for (size_t cj = 0u; cj < rem; ++cj) {
            const uint64_t w = tags[s + cj];
            const uint32_t sh = static_cast<uint32_t>(cj * 8u);
            col_b[0] |= ((w >>  0u) & 0xFFu) << sh;
            col_b[1] |= ((w >>  8u) & 0xFFu) << sh;
            col_b[2] |= ((w >> 16u) & 0xFFu) << sh;
            col_b[3] |= ((w >> 24u) & 0xFFu) << sh;
            col_b[4] |= ((w >> 32u) & 0xFFu) << sh;
            col_b[5] |= ((w >> 40u) & 0xFFu) << sh;
            col_b[6] |= ((w >> 48u) & 0xFFu) << sh;
            col_b[7] |= ((w >> 56u) & 0xFFu) << sh;
        }
        uint64_t mats[8];
        for (uint32_t bi = 0u; bi < 8u; ++bi) mats[bi] = avx2_pack_8x8_gfni_col_bytes(col_b[bi]);
        avx2_gfni_panel_matvec_impl(rhs_a, blk, mats, 4u, 1u, true);
        avx2_gfni_panel_matvec_impl(rhs_b, blk, mats + 4u, 4u, 1u, true);
    }
    if (finalize_xt) {
        const __m256i vzero = _mm256_setzero_si256();
        const __m256i vpoly = _mm256_set1_epi64x(0x1B);
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            avx2_transpose_8x64_inline(rhs_a + static_cast<size_t>(bi) * 512u);
            avx2_transpose_8x64_inline(rhs_b + static_cast<size_t>(bi) * 512u);
        }
        for (uint32_t r = 0u; r < 32u; ++r) {
            uint8_t* ra = rhs_a + static_cast<size_t>(r) * 64u;
            const uint8_t* rb = rhs_b + static_cast<size_t>(r) * 64u;
            const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ra));
            const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ra + 32));
            const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb));
            const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ra), _mm256_xor_si256(va0, avx2_gf64_xt_vec(vb0, vzero, vpoly)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ra + 32), _mm256_xor_si256(va1, avx2_gf64_xt_vec(vb1, vzero, vpoly)));
        }
    }
}

static void avx2_gfni_xor_many_rows(uint8_t* dst,
                                    const uint8_t* const* srcs,
                                    size_t src_count,
                                    size_t bytes,
                                    bool zero_dst) noexcept {
    if (bytes == 0u) return;
    if (src_count == 0u) {
        if (zero_dst) std::memset(dst, 0, bytes);
        return;
    }
    const __m256i vzero = _mm256_setzero_si256();
    size_t off = 0u;
    for (; off + 128u <= bytes; off += 128u) {
        __m256i a0 = zero_dst ? vzero : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
        __m256i a1 = zero_dst ? vzero : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u));
        __m256i a2 = zero_dst ? vzero : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64u));
        __m256i a3 = zero_dst ? vzero : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96u));
        for (size_t i = 0u; i < src_count; ++i) {
            const uint8_t* s = srcs[i] + off;
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u)));
            a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u)));
            a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),       a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), a3);
    }
    for (; off + 32u <= bytes; off += 32u) {
        __m256i a0 = zero_dst ? vzero : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
        for (size_t i = 0u; i < src_count; ++i) {
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
    }
    for (; off + 8u <= bytes; off += 8u) {
        uint64_t a0 = 0u;
        if (!zero_dst) std::memcpy(&a0, dst + off, 8u);
        for (size_t i = 0u; i < src_count; ++i) {
            uint64_t v = 0u;
            std::memcpy(&v, srcs[i] + off, 8u);
            a0 ^= v;
        }
        std::memcpy(dst + off, &a0, 8u);
    }
    for (; off < bytes; ++off) {
        uint8_t a0 = zero_dst ? 0u : dst[off];
        for (size_t i = 0u; i < src_count; ++i) a0 ^= srcs[i][off];
        dst[off] = a0;
    }
}

static constexpr V2FountainKernelTable kAvx2GfniTable = {
    "AVX2+GFNI",
    &avx2_gfni_xor_row,
    &avx2_gfni_xor_row_copy,
    &avx2_gfni_xor_64,
    &avx2_gfni_or_reduce_64,
    &avx2_gfni_transpose_8x64,
    &avx2_gfni_panel_matvec_64,
    &avx2_gfni_panel_matvec_xor_64,
    &avx2_gfni_gf64_mul_64,
    &avx2_gfni_gf64_xt_64,
    &avx2_gfni_gf64_xt_xor_64,
    &avx2_gfni_gf64_xor_xt_64,
    &avx2_gfni_siphash24_batch,
    &avx2_gfni_symbolic_f_and_h,
    &avx2_gfni_m4ri_nibble_sweep,
    &avx2_gfni_execute_pencil_64,
    &avx2_gfni_solve_strip_64,
    &avx2_gfni_emit_sparse_64,
    &avx2_gfni_gf16_mul_add,
    &avx2_gfni_gf16_scale,
    &avx2_gfni_gf32_mul_add,
    &avx2_gfni_gf32_scale,
    &avx2_gfni_siphash24_counter_batch,
    &avx2_gfni_sample_pc_support_retry0,
    &avx2_gfni_m4ri_rref,
    &avx2_gfni_reverse_tag_prop_96,
    &avx2_gfni_execute_pencil_64_panels,
    &avx2_gfni_p32_symbolic_f_and_h,
    &avx2_gfni_p32_encode_strip_64,
    &avx2_gfni_p32_solve_strip_64,
    &avx2_gfni_p32_emit_sys_64,
    &avx2_gfni_gf16_cauchy_accum,
    &avx2_gfni_gf32_cauchy_accum,
    &avx2_gfni_b32_dense_accum_64,
    &avx2_gfni_xor_many_rows,
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_avx2_gfni() noexcept {
    return kAvx2GfniTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
