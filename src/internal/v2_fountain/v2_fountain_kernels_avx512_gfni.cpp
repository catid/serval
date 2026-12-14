// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX-512 (F+BW+VL+DQ) + GFNI + VPCLMULQDQ leaf kernels for Serval v2
// Mode-1 Fountain (PC6/PC5, P32). ZERO AES/VAES, ZERO VBMI, ZERO .text COMDATs,
// ZERO weak FUNC symbols, ZERO .init_array.

#include "internal/v2_fountain/v2_fountain_kernels.hpp"

#include <cstring>
#include <immintrin.h>

namespace serval {
namespace v2 {
namespace fountain {

namespace {

static void avx512_gfni_xor_row(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i a = _mm512_loadu_si512(dst + i);
        const __m512i b = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(a, b));
    }
    for (; i < bytes; ++i) {
        dst[i] ^= src[i];
    }
}

static void avx512_gfni_xor_row_copy(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t bytes) noexcept {
    size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(va, vb));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

static void avx512_gfni_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m512i d = _mm512_loadu_si512(dst64);
    const __m512i s = _mm512_loadu_si512(src64);
    _mm512_storeu_si512(dst64, _mm512_xor_si512(d, s));
}

static uint64_t avx512_gfni_or_reduce_64(const uint8_t* src64) noexcept {
    const __m512i s = _mm512_loadu_si512(src64);
    return (_mm512_test_epi64_mask(s, s) == 0u) ? 0u : 1u;
}

static void avx512_gfni_transpose_8x64(uint8_t* rows_8x64) noexcept {
    const __m512i m55 = _mm512_set1_epi8(0x55);
    const __m512i m33 = _mm512_set1_epi8(0x33);
    const __m512i m0F = _mm512_set1_epi8(0x0F);

    __m512i r0 = _mm512_loadu_si512(rows_8x64 + 0u * 64u);
    __m512i r1 = _mm512_loadu_si512(rows_8x64 + 1u * 64u);
    __m512i r2 = _mm512_loadu_si512(rows_8x64 + 2u * 64u);
    __m512i r3 = _mm512_loadu_si512(rows_8x64 + 3u * 64u);
    __m512i r4 = _mm512_loadu_si512(rows_8x64 + 4u * 64u);
    __m512i r5 = _mm512_loadu_si512(rows_8x64 + 5u * 64u);
    __m512i r6 = _mm512_loadu_si512(rows_8x64 + 6u * 64u);
    __m512i r7 = _mm512_loadu_si512(rows_8x64 + 7u * 64u);

    // Stage 1: stride 1 (vpternlogq 0x28 = (A ^ B) & C: A=0xF0, B=0xCC -> A^B=0x3C; & C(0xAA) = 0x28)
    {
        __m512i t;
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r0, 1), r1, m55, 0x28);
        r1 = _mm512_xor_si512(r1, t); r0 = _mm512_xor_si512(r0, _mm512_slli_epi16(t, 1));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r2, 1), r3, m55, 0x28);
        r3 = _mm512_xor_si512(r3, t); r2 = _mm512_xor_si512(r2, _mm512_slli_epi16(t, 1));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r4, 1), r5, m55, 0x28);
        r5 = _mm512_xor_si512(r5, t); r4 = _mm512_xor_si512(r4, _mm512_slli_epi16(t, 1));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r6, 1), r7, m55, 0x28);
        r7 = _mm512_xor_si512(r7, t); r6 = _mm512_xor_si512(r6, _mm512_slli_epi16(t, 1));
    }
    // Stage 2: stride 2
    {
        __m512i t;
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r0, 2), r2, m33, 0x28);
        r2 = _mm512_xor_si512(r2, t); r0 = _mm512_xor_si512(r0, _mm512_slli_epi16(t, 2));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r1, 2), r3, m33, 0x28);
        r3 = _mm512_xor_si512(r3, t); r1 = _mm512_xor_si512(r1, _mm512_slli_epi16(t, 2));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r4, 2), r6, m33, 0x28);
        r6 = _mm512_xor_si512(r6, t); r4 = _mm512_xor_si512(r4, _mm512_slli_epi16(t, 2));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r5, 2), r7, m33, 0x28);
        r7 = _mm512_xor_si512(r7, t); r5 = _mm512_xor_si512(r5, _mm512_slli_epi16(t, 2));
    }
    // Stage 3: stride 4
    {
        __m512i t;
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r0, 4), r4, m0F, 0x28);
        r4 = _mm512_xor_si512(r4, t); r0 = _mm512_xor_si512(r0, _mm512_slli_epi16(t, 4));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r1, 4), r5, m0F, 0x28);
        r5 = _mm512_xor_si512(r5, t); r1 = _mm512_xor_si512(r1, _mm512_slli_epi16(t, 4));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r2, 4), r6, m0F, 0x28);
        r6 = _mm512_xor_si512(r6, t); r2 = _mm512_xor_si512(r2, _mm512_slli_epi16(t, 4));
        t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r3, 4), r7, m0F, 0x28);
        r7 = _mm512_xor_si512(r7, t); r3 = _mm512_xor_si512(r3, _mm512_slli_epi16(t, 4));
    }

    _mm512_storeu_si512(rows_8x64 + 0u * 64u, r0);
    _mm512_storeu_si512(rows_8x64 + 1u * 64u, r1);
    _mm512_storeu_si512(rows_8x64 + 2u * 64u, r2);
    _mm512_storeu_si512(rows_8x64 + 3u * 64u, r3);
    _mm512_storeu_si512(rows_8x64 + 4u * 64u, r4);
    _mm512_storeu_si512(rows_8x64 + 5u * 64u, r5);
    _mm512_storeu_si512(rows_8x64 + 6u * 64u, r6);
    _mm512_storeu_si512(rows_8x64 + 7u * 64u, r7);
}

static void avx512_gfni_panel_matvec_impl(uint8_t* dst_transposed,
                                          const uint8_t* src_transposed,
                                          const uint64_t* gfni_blocks,
                                          uint32_t out_blocks,
                                          uint32_t in_blocks,
                                          bool accumulate_dst) noexcept {
    for (uint32_t bi = 0u; bi < out_blocks; ++bi) {
        uint8_t* dst_blk = dst_transposed + static_cast<size_t>(bi) * 512u;
        const uint64_t* row_mats = gfni_blocks + static_cast<size_t>(bi) * in_blocks;

        __m512i a0, a1, a2, a3, a4, a5, a6, a7;
        if (accumulate_dst) {
            a0 = _mm512_loadu_si512(dst_blk + 0u * 64u);
            a1 = _mm512_loadu_si512(dst_blk + 1u * 64u);
            a2 = _mm512_loadu_si512(dst_blk + 2u * 64u);
            a3 = _mm512_loadu_si512(dst_blk + 3u * 64u);
            a4 = _mm512_loadu_si512(dst_blk + 4u * 64u);
            a5 = _mm512_loadu_si512(dst_blk + 5u * 64u);
            a6 = _mm512_loadu_si512(dst_blk + 6u * 64u);
            a7 = _mm512_loadu_si512(dst_blk + 7u * 64u);
        } else {
            a0 = _mm512_setzero_si512();
            a1 = _mm512_setzero_si512();
            a2 = _mm512_setzero_si512();
            a3 = _mm512_setzero_si512();
            a4 = _mm512_setzero_si512();
            a5 = _mm512_setzero_si512();
            a6 = _mm512_setzero_si512();
            a7 = _mm512_setzero_si512();
        }

        for (uint32_t bj = 0u; bj < in_blocks; ++bj) {
            const uint64_t mat = row_mats[bj];
            if (mat == 0u) continue;
            const __m512i vm = _mm512_set1_epi64(static_cast<long long>(mat));
            const uint8_t* sb = src_transposed + static_cast<size_t>(bj) * 512u;
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 0u * 64u), vm, 0));
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 1u * 64u), vm, 0));
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 2u * 64u), vm, 0));
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 3u * 64u), vm, 0));
            a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 4u * 64u), vm, 0));
            a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 5u * 64u), vm, 0));
            a6 = _mm512_xor_si512(a6, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 6u * 64u), vm, 0));
            a7 = _mm512_xor_si512(a7, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 7u * 64u), vm, 0));
        }

        _mm512_storeu_si512(dst_blk + 0u * 64u, a0);
        _mm512_storeu_si512(dst_blk + 1u * 64u, a1);
        _mm512_storeu_si512(dst_blk + 2u * 64u, a2);
        _mm512_storeu_si512(dst_blk + 3u * 64u, a3);
        _mm512_storeu_si512(dst_blk + 4u * 64u, a4);
        _mm512_storeu_si512(dst_blk + 5u * 64u, a5);
        _mm512_storeu_si512(dst_blk + 6u * 64u, a6);
        _mm512_storeu_si512(dst_blk + 7u * 64u, a7);
    }
}

static void avx512_gfni_panel_matvec_64(uint8_t* dst_transposed,
                                        const uint8_t* src_transposed,
                                        const uint64_t* gfni_blocks,
                                        uint32_t out_blocks,
                                        uint32_t in_blocks) noexcept {
    avx512_gfni_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, false);
}

static void avx512_gfni_panel_matvec_xor_64(uint8_t* dst_transposed,
                                            const uint8_t* src_transposed,
                                            const uint64_t* gfni_blocks,
                                            uint32_t out_blocks,
                                            uint32_t in_blocks) noexcept {
    avx512_gfni_panel_matvec_impl(dst_transposed, src_transposed, gfni_blocks, out_blocks, in_blocks, true);
}

// EVEX.512 VPCLMULQDQ 2-round 0x1B fold (6 clmul ops for 8 x GF(2^64) lanes).
static void avx512_gfni_gf64_mul_64(uint8_t* dst64, const uint8_t* src64, uint64_t scalar) noexcept {
    const __m512i va = _mm512_loadu_si512(src64);
    const __m512i vb = _mm512_set1_epi64(static_cast<long long>(scalar));
    const __m512i vpoly = _mm512_set1_epi64(0x1B);

    const __m512i p0 = _mm512_clmulepi64_epi128(va, vb, 0x00);
    const __m512i p1 = _mm512_clmulepi64_epi128(va, vb, 0x11);

    const __m512i f0a = _mm512_clmulepi64_epi128(p0, vpoly, 0x01);
    const __m512i f0b = _mm512_clmulepi64_epi128(f0a, vpoly, 0x01);
    const __m512i r0  = _mm512_ternarylogic_epi64(p0, f0a, f0b, 0x96);

    const __m512i f1a = _mm512_clmulepi64_epi128(p1, vpoly, 0x01);
    const __m512i f1b = _mm512_clmulepi64_epi128(f1a, vpoly, 0x01);
    const __m512i r1  = _mm512_ternarylogic_epi64(p1, f1a, f1b, 0x96);

    _mm512_storeu_si512(dst64, _mm512_unpacklo_epi64(r0, r1));
}

// 3-instruction theta-shift: vpsraq(63) + vpaddq + vpternlogq(0x78 = A ^ (B & C)).
static inline __m512i avx512_gf64_xt_vec(__m512i va, __m512i vpoly) noexcept {
    const __m512i mask = _mm512_srai_epi64(va, 63);
    const __m512i shl  = _mm512_add_epi64(va, va);
    return _mm512_ternarylogic_epi64(shl, mask, vpoly, 0x78);
}

static void avx512_gfni_gf64_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m512i vpoly = _mm512_set1_epi64(0x1B);
    const __m512i a = _mm512_loadu_si512(src64);
    _mm512_storeu_si512(dst64, avx512_gf64_xt_vec(a, vpoly));
}

static void avx512_gfni_gf64_xt_xor_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m512i vpoly = _mm512_set1_epi64(0x1B);
    const __m512i d = _mm512_loadu_si512(dst64);
    const __m512i s = _mm512_loadu_si512(src64);
    _mm512_storeu_si512(dst64, _mm512_xor_si512(avx512_gf64_xt_vec(d, vpoly), s));
}

static void avx512_gfni_gf64_xor_xt_64(uint8_t* dst64, const uint8_t* src64) noexcept {
    const __m512i vpoly = _mm512_set1_epi64(0x1B);
    const __m512i d = _mm512_loadu_si512(dst64);
    const __m512i s = _mm512_loadu_si512(src64);
    _mm512_storeu_si512(dst64, _mm512_xor_si512(d, avx512_gf64_xt_vec(s, vpoly)));
}

static constexpr V2FountainKernelTable kAvx512GfniTable = {
    "AVX512+GFNI",
    &avx512_gfni_xor_row,
    &avx512_gfni_xor_row_copy,
    &avx512_gfni_xor_64,
    &avx512_gfni_or_reduce_64,
    &avx512_gfni_transpose_8x64,
    &avx512_gfni_panel_matvec_64,
    &avx512_gfni_panel_matvec_xor_64,
    &avx512_gfni_gf64_mul_64,
    &avx512_gfni_gf64_xt_64,
    &avx512_gfni_gf64_xt_xor_64,
    &avx512_gfni_gf64_xor_xt_64,
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_avx512_gfni() noexcept {
    return kAvx512GfniTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
