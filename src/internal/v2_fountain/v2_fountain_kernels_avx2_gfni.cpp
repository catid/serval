// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2 + GFNI + VPCLMULQDQ (VEX.256 only, ZERO EVEX, ZERO AES/VAES, ZERO FMA)
// leaf kernels for Serval v2 Mode-1 Fountain (PC6/PC5, P32).
// ZERO .text COMDATs, ZERO weak FUNC symbols, ZERO .init_array.

#include "internal/v2_fountain/v2_fountain_kernels.hpp"

#include <cstring>
#include <immintrin.h>

namespace serval {
namespace v2 {
namespace fountain {

namespace {

inline constexpr uint64_t kMask48 = (uint64_t{1u} << 48u) - 1u;

static inline uint32_t ctz64_fast(uint64_t x) noexcept {
    return static_cast<uint32_t>(__builtin_ctzll(x));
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
                const uint16_t piv_col = C[step];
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
                uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
                if (b0 != nullptr) {
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(piv_col) * 3u;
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
                const uint16_t piv_col = C[step];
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
                uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
                if (b0 != nullptr) {
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(piv_col) * 3u;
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

    if (plan.rx_offsets == nullptr && strip_len == 64u && plan.max_supp_deg == 5u) {
        uint8_t* b0 = fused_buckets;
        uint8_t* b1 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(plan.m) * 64u) : nullptr;
        uint8_t* b2 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(2u * plan.m) * 64u) : nullptr;
        const uint8_t* tag_coords_3 = plan.tag_coords_3;
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = C[step];
            const uint16_t row = O[step];
            __m256i a0, a1;
            if (row < pkt_count) {
                const uint8_t* inp = input_ptrs[row] + off;
                const uint16_t* cs = rx_supp + static_cast<size_t>(row) * 5u;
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
            uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32), a1);
            if (b0 != nullptr) {
                const uint8_t* tc = tag_coords_3 + static_cast<size_t>(piv_col) * 3u;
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
        const uint16_t piv_col = C[step];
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
        uint8_t* dst = d_stripe + static_cast<size_t>(piv_col) * 64u;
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
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vpoly = _mm256_set1_epi64x(0x1B);

    for (uint32_t i = 0u; i < u; ++i) {
        uint8_t* p = d_stripe + static_cast<size_t>(plan->C[p0 + i]) * 64u;
        _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
        _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
    }
    const bool fuse_buckets =
        (plan->q_chk == 0u && plan->r_blk >= plan->m3_blk &&
         plan->rx_offsets == nullptr && strip_len == 64u && plan->max_supp_deg == 5u);
    const size_t m3_padded = static_cast<size_t>(plan->m3_blk) * 8u;
    if (fuse_buckets) {
        for (size_t i = 0u; i < m3_padded; ++i) {
            uint8_t* p = w_buf + i * 64u;
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), vzero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(p + 32), vzero);
        }
        avx2_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, w_buf);
        for (uint32_t bj = 0u; bj < plan->m3_blk; ++bj) {
            avx2_transpose_8x64_inline(w_buf + static_cast<size_t>(bj) * 512u);
        }
        avx2_gfni_panel_matvec_impl(ab_buf, w_buf, plan->R_panels, h2_blk, plan->m3_blk, false);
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
            avx2_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->Q_bot_panels, plan->chk_blk, plan->q_blk, false);
            const size_t chk_rows = static_cast<size_t>(plan->chk_blk) * 8u;
            __m256i err = vzero;
            for (size_t i = 0u; i < chk_rows; ++i) {
                const uint8_t* p = ab_buf + i * 64u;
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
            const uint32_t c = C[step];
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

    if (!avx2_execute_pencil_64_inline(plan->pencil, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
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

static uint8_t avx2_gf8_mul_byte(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>((a << 1u) ^ (hi ? 0x1Bu : 0u));
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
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
    const uint8_t b1_20 = avx2_gf8_mul_byte(b1, 0x20u);
    const __m256i k_dir = _mm256_set1_epi16(static_cast<short>(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b01) << 8u)));
    const __m256i k_crs = _mm256_set1_epi16(static_cast<short>(static_cast<uint16_t>(b1_20) | (static_cast<uint16_t>(b1) << 8u)));
    const __m256i shuf16 = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i p = _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k_dir),
                                           _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, shuf16), k_crs));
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
    const uint8_t b1_20 = avx2_gf8_mul_byte(b1, 0x20u);
    const __m256i k_dir = _mm256_set1_epi16(static_cast<short>(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b01) << 8u)));
    const __m256i k_crs = _mm256_set1_epi16(static_cast<short>(static_cast<uint16_t>(b1_20) | (static_cast<uint16_t>(b1) << 8u)));
    const __m256i shuf16 = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i p = _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k_dir),
                                           _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, shuf16), k_crs));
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
    const uint32_t u = static_cast<uint32_t>(x0) | (static_cast<uint32_t>(x1) << 8u) |
                       (static_cast<uint32_t>(x2) << 16u) | (static_cast<uint32_t>(x3) << 24u);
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
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i p01 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k0),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh1), k1));
        const __m256i p23 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh2), k2),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh3), k3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, _mm256_xor_si256(p01, p23)));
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
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i p01 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(v, k0),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh1), k1));
        const __m256i p23 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh2), k2),
                                             _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(v, sh3), k3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(p01, p23));
    }
    for (; i < n; i += 4u) {
        uint32_t dv = 0u;
        std::memcpy(&dv, dst + i, 4u);
        const uint32_t r = avx2_gf32_mul_word(dv, scalar);
        std::memcpy(dst + i, &r, 4u);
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
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_avx2_gfni() noexcept {
    return kAvx2GfniTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
