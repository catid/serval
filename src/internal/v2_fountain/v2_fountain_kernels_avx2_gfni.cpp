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

static void avx2_gfni_transpose_8x64(uint8_t* rows_8x64) noexcept {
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

        // Stage 1: stride 1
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
        // Stage 2: stride 2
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
        // Stage 3: stride 4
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

static void avx2_gfni_panel_matvec_impl(uint8_t* dst_transposed,
                                        const uint8_t* src_transposed,
                                        const uint64_t* gfni_blocks,
                                        uint32_t out_blocks,
                                        uint32_t in_blocks,
                                        bool accumulate_dst) noexcept {
    for (uint32_t bi = 0u; bi < out_blocks; ++bi) {
        uint8_t* dst_blk = dst_transposed + static_cast<size_t>(bi) * 512u;
        const uint64_t* row_mats = gfni_blocks + static_cast<size_t>(bi) * in_blocks;

        // Process 256-bit halves separately so all 8 bit-planes stay pinned in 8 YMM registers.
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
                a0 = _mm256_setzero_si256();
                a1 = _mm256_setzero_si256();
                a2 = _mm256_setzero_si256();
                a3 = _mm256_setzero_si256();
                a4 = _mm256_setzero_si256();
                a5 = _mm256_setzero_si256();
                a6 = _mm256_setzero_si256();
                a7 = _mm256_setzero_si256();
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

// Wide VEX.256 VPCLMULQDQ 2-round 0x1B fold for 4 x GF(2^64) lanes.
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
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_avx2_gfni() noexcept {
    return kAvx2GfniTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
