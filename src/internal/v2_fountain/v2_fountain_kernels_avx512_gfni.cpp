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

inline constexpr uint64_t kMask48 = (uint64_t{1u} << 48u) - 1u;

static inline uint32_t ctz64_fast(uint64_t x) noexcept {
    return static_cast<uint32_t>(__builtin_ctzll(x));
}

static inline __m512i load_strip_u512(const uint8_t* src, size_t strip_len) noexcept {
    if (strip_len >= 64u) {
        return _mm512_loadu_si512(src);
    }
    const __mmask64 mask = static_cast<__mmask64>((uint64_t{1u} << strip_len) - 1u);
    return _mm512_maskz_loadu_epi8(mask, src);
}

static inline void store_strip_u512(uint8_t* dst, __m512i v, size_t strip_len) noexcept {
    if (strip_len >= 64u) {
        _mm512_storeu_si512(dst, v);
    } else {
        const __mmask64 mask = static_cast<__mmask64>((uint64_t{1u} << strip_len) - 1u);
        _mm512_mask_storeu_epi8(dst, mask, v);
    }
}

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

static inline void avx512_transpose_8x64_inline(uint8_t* rows_8x64) noexcept {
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

    // Stage 1: stride 1 (vpternlogq 0x28 = (A ^ B) & C)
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

static void avx512_gfni_transpose_8x64(uint8_t* rows_8x64) noexcept {
    avx512_transpose_8x64_inline(rows_8x64);
}

// 2x output-block register-tiled GFNI matvec (16 ZMM accumulators, 0 ZMM spills -> 2x fewer L1D loads!).
static void avx512_gfni_panel_matvec_impl(uint8_t* dst_transposed,
                                          const uint8_t* src_transposed,
                                          const uint64_t* gfni_blocks,
                                          uint32_t out_blocks,
                                          uint32_t in_blocks,
                                          bool accumulate_dst) noexcept {
    uint32_t bi = 0u;
    for (; bi + 1u < out_blocks; bi += 2u) {
        uint8_t* dst0 = dst_transposed + static_cast<size_t>(bi) * 512u;
        uint8_t* dst1 = dst0 + 512u;
        const uint64_t* row0 = gfni_blocks + static_cast<size_t>(bi) * in_blocks;
        const uint64_t* row1 = row0 + in_blocks;

        __m512i a0, a1, a2, a3, a4, a5, a6, a7;
        __m512i b0, b1, b2, b3, b4, b5, b6, b7;
        if (accumulate_dst) {
            a0 = _mm512_loadu_si512(dst0 + 0u * 64u);
            a1 = _mm512_loadu_si512(dst0 + 1u * 64u);
            a2 = _mm512_loadu_si512(dst0 + 2u * 64u);
            a3 = _mm512_loadu_si512(dst0 + 3u * 64u);
            a4 = _mm512_loadu_si512(dst0 + 4u * 64u);
            a5 = _mm512_loadu_si512(dst0 + 5u * 64u);
            a6 = _mm512_loadu_si512(dst0 + 6u * 64u);
            a7 = _mm512_loadu_si512(dst0 + 7u * 64u);
            b0 = _mm512_loadu_si512(dst1 + 0u * 64u);
            b1 = _mm512_loadu_si512(dst1 + 1u * 64u);
            b2 = _mm512_loadu_si512(dst1 + 2u * 64u);
            b3 = _mm512_loadu_si512(dst1 + 3u * 64u);
            b4 = _mm512_loadu_si512(dst1 + 4u * 64u);
            b5 = _mm512_loadu_si512(dst1 + 5u * 64u);
            b6 = _mm512_loadu_si512(dst1 + 6u * 64u);
            b7 = _mm512_loadu_si512(dst1 + 7u * 64u);
        } else {
            a0 = _mm512_setzero_si512(); a1 = _mm512_setzero_si512();
            a2 = _mm512_setzero_si512(); a3 = _mm512_setzero_si512();
            a4 = _mm512_setzero_si512(); a5 = _mm512_setzero_si512();
            a6 = _mm512_setzero_si512(); a7 = _mm512_setzero_si512();
            b0 = _mm512_setzero_si512(); b1 = _mm512_setzero_si512();
            b2 = _mm512_setzero_si512(); b3 = _mm512_setzero_si512();
            b4 = _mm512_setzero_si512(); b5 = _mm512_setzero_si512();
            b6 = _mm512_setzero_si512(); b7 = _mm512_setzero_si512();
        }

        for (uint32_t bj = 0u; bj < in_blocks; ++bj) {
            const uint64_t m0 = row0[bj];
            const uint64_t m1 = row1[bj];
            if ((m0 | m1) == 0u) continue;
            const uint8_t* sb = src_transposed + static_cast<size_t>(bj) * 512u;
            if (m0 != 0u && m1 != 0u) {
                const __m512i vm0 = _mm512_set1_epi64(static_cast<long long>(m0));
                const __m512i vm1 = _mm512_set1_epi64(static_cast<long long>(m1));
                __m512i sv;
                sv = _mm512_loadu_si512(sb + 0u * 64u);
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b0 = _mm512_xor_si512(b0, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                sv = _mm512_loadu_si512(sb + 1u * 64u);
                a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b1 = _mm512_xor_si512(b1, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                sv = _mm512_loadu_si512(sb + 2u * 64u);
                a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b2 = _mm512_xor_si512(b2, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                sv = _mm512_loadu_si512(sb + 3u * 64u);
                a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b3 = _mm512_xor_si512(b3, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                sv = _mm512_loadu_si512(sb + 4u * 64u);
                a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b4 = _mm512_xor_si512(b4, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                sv = _mm512_loadu_si512(sb + 5u * 64u);
                a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b5 = _mm512_xor_si512(b5, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                sv = _mm512_loadu_si512(sb + 6u * 64u);
                a6 = _mm512_xor_si512(a6, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b6 = _mm512_xor_si512(b6, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                sv = _mm512_loadu_si512(sb + 7u * 64u);
                a7 = _mm512_xor_si512(a7, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0));
                b7 = _mm512_xor_si512(b7, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            } else if (m0 != 0u) {
                const __m512i vm0 = _mm512_set1_epi64(static_cast<long long>(m0));
                a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 0u * 64u), vm0, 0));
                a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 1u * 64u), vm0, 0));
                a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 2u * 64u), vm0, 0));
                a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 3u * 64u), vm0, 0));
                a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 4u * 64u), vm0, 0));
                a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 5u * 64u), vm0, 0));
                a6 = _mm512_xor_si512(a6, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 6u * 64u), vm0, 0));
                a7 = _mm512_xor_si512(a7, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 7u * 64u), vm0, 0));
            } else {
                const __m512i vm1 = _mm512_set1_epi64(static_cast<long long>(m1));
                b0 = _mm512_xor_si512(b0, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 0u * 64u), vm1, 0));
                b1 = _mm512_xor_si512(b1, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 1u * 64u), vm1, 0));
                b2 = _mm512_xor_si512(b2, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 2u * 64u), vm1, 0));
                b3 = _mm512_xor_si512(b3, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 3u * 64u), vm1, 0));
                b4 = _mm512_xor_si512(b4, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 4u * 64u), vm1, 0));
                b5 = _mm512_xor_si512(b5, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 5u * 64u), vm1, 0));
                b6 = _mm512_xor_si512(b6, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 6u * 64u), vm1, 0));
                b7 = _mm512_xor_si512(b7, _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(sb + 7u * 64u), vm1, 0));
            }
        }

        _mm512_storeu_si512(dst0 + 0u * 64u, a0);
        _mm512_storeu_si512(dst0 + 1u * 64u, a1);
        _mm512_storeu_si512(dst0 + 2u * 64u, a2);
        _mm512_storeu_si512(dst0 + 3u * 64u, a3);
        _mm512_storeu_si512(dst0 + 4u * 64u, a4);
        _mm512_storeu_si512(dst0 + 5u * 64u, a5);
        _mm512_storeu_si512(dst0 + 6u * 64u, a6);
        _mm512_storeu_si512(dst0 + 7u * 64u, a7);
        _mm512_storeu_si512(dst1 + 0u * 64u, b0);
        _mm512_storeu_si512(dst1 + 1u * 64u, b1);
        _mm512_storeu_si512(dst1 + 2u * 64u, b2);
        _mm512_storeu_si512(dst1 + 3u * 64u, b3);
        _mm512_storeu_si512(dst1 + 4u * 64u, b4);
        _mm512_storeu_si512(dst1 + 5u * 64u, b5);
        _mm512_storeu_si512(dst1 + 6u * 64u, b6);
        _mm512_storeu_si512(dst1 + 7u * 64u, b7);
    }

    for (; bi < out_blocks; ++bi) {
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
            a0 = _mm512_setzero_si512(); a1 = _mm512_setzero_si512();
            a2 = _mm512_setzero_si512(); a3 = _mm512_setzero_si512();
            a4 = _mm512_setzero_si512(); a5 = _mm512_setzero_si512();
            a6 = _mm512_setzero_si512(); a7 = _mm512_setzero_si512();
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

static inline __m512i avx512_gf64_mul_vec(__m512i va, uint64_t scalar, __m512i vpoly) noexcept {
    const __m512i vb = _mm512_set1_epi64(static_cast<long long>(scalar));
    const __m512i p0 = _mm512_clmulepi64_epi128(va, vb, 0x00);
    const __m512i p1 = _mm512_clmulepi64_epi128(va, vb, 0x11);

    const __m512i f0a = _mm512_clmulepi64_epi128(p0, vpoly, 0x01);
    const __m512i f0b = _mm512_clmulepi64_epi128(f0a, vpoly, 0x01);
    const __m512i r0  = _mm512_ternarylogic_epi64(p0, f0a, f0b, 0x96);

    const __m512i f1a = _mm512_clmulepi64_epi128(p1, vpoly, 0x01);
    const __m512i f1b = _mm512_clmulepi64_epi128(f1a, vpoly, 0x01);
    const __m512i r1  = _mm512_ternarylogic_epi64(p1, f1a, f1b, 0x96);

    return _mm512_unpacklo_epi64(r0, r1);
}

static void avx512_gfni_gf64_mul_64(uint8_t* dst64, const uint8_t* src64, uint64_t scalar) noexcept {
    const __m512i va = _mm512_loadu_si512(src64);
    const __m512i vpoly = _mm512_set1_epi64(0x1B);
    _mm512_storeu_si512(dst64, avx512_gf64_mul_vec(va, scalar, vpoly));
}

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

// ============================================================================
// Cycle-1 Coarse-Grained AVX-512 + GFNI + VPCLMULQDQ Leaves
// ============================================================================

static inline void avx512_sipround(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3) noexcept {
    v0 = _mm512_add_epi64(v0, v1);
    v1 = _mm512_xor_si512(_mm512_rol_epi64(v1, 13), v0);
    v0 = _mm512_rol_epi64(v0, 32);
    v2 = _mm512_add_epi64(v2, v3);
    v3 = _mm512_xor_si512(_mm512_rol_epi64(v3, 16), v2);
    v0 = _mm512_add_epi64(v0, v3);
    v3 = _mm512_xor_si512(_mm512_rol_epi64(v3, 21), v0);
    v2 = _mm512_add_epi64(v2, v1);
    v1 = _mm512_xor_si512(_mm512_rol_epi64(v1, 17), v2);
    v2 = _mm512_rol_epi64(v2, 32);
}

static void avx512_gfni_siphash24_batch(uint64_t k0,
                                        uint64_t k1,
                                        const uint64_t* msgs,
                                        uint64_t* outs,
                                        size_t count) noexcept {
    const __m512i iv0 = _mm512_set1_epi64(static_cast<long long>(0x736f6d6570736575ULL ^ k0));
    const __m512i iv1 = _mm512_set1_epi64(static_cast<long long>(0x646f72616e646f6dULL ^ k1));
    const __m512i iv2 = _mm512_set1_epi64(static_cast<long long>(0x6c7967656e657261ULL ^ k0));
    const __m512i iv3 = _mm512_set1_epi64(static_cast<long long>(0x7465646279746573ULL ^ k1));
    const __m512i vb  = _mm512_set1_epi64(static_cast<long long>(uint64_t{8u} << 56u));
    const __m512i vff = _mm512_set1_epi64(0xFFLL);

    size_t i = 0u;
    // 16-way interleaved (2 x 8 lanes) to completely hide vprolq/vpaddq latency (12 ZMMs << 32)
    for (; i + 16u <= count; i += 16u) {
        const __m512i ma = _mm512_loadu_si512(msgs + i);
        const __m512i mb = _mm512_loadu_si512(msgs + i + 8u);
        __m512i a0 = iv0, a1 = iv1, a2 = iv2, a3 = _mm512_xor_si512(iv3, ma);
        __m512i b0 = iv0, b1 = iv1, b2 = iv2, b3 = _mm512_xor_si512(iv3, mb);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        a0 = _mm512_xor_si512(a0, ma); b0 = _mm512_xor_si512(b0, mb);
        a3 = _mm512_xor_si512(a3, vb); b3 = _mm512_xor_si512(b3, vb);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        a0 = _mm512_xor_si512(a0, vb); b0 = _mm512_xor_si512(b0, vb);
        a2 = _mm512_xor_si512(a2, vff); b2 = _mm512_xor_si512(b2, vff);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
        const __m512i oa = _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3));
        const __m512i ob = _mm512_xor_si512(_mm512_xor_si512(b0, b1), _mm512_xor_si512(b2, b3));
        _mm512_storeu_si512(outs + i, oa);
        _mm512_storeu_si512(outs + i + 8u, ob);
    }
    for (; i < count; i += 8u) {
        const size_t rem = count - i;
        const __mmask8 mask = (rem >= 8u) ? __mmask8{0xFFu} : static_cast<__mmask8>((1u << rem) - 1u);
        const __m512i m = _mm512_maskz_loadu_epi64(mask, msgs + i);
        __m512i v0 = iv0, v1 = iv1, v2 = iv2, v3 = _mm512_xor_si512(iv3, m);
        avx512_sipround(v0, v1, v2, v3);
        avx512_sipround(v0, v1, v2, v3);
        v0 = _mm512_xor_si512(v0, m);
        v3 = _mm512_xor_si512(v3, vb);
        avx512_sipround(v0, v1, v2, v3);
        avx512_sipround(v0, v1, v2, v3);
        v0 = _mm512_xor_si512(v0, vb);
        v2 = _mm512_xor_si512(v2, vff);
        avx512_sipround(v0, v1, v2, v3);
        avx512_sipround(v0, v1, v2, v3);
        avx512_sipround(v0, v1, v2, v3);
        avx512_sipround(v0, v1, v2, v3);
        const __m512i outv = _mm512_xor_si512(_mm512_xor_si512(v0, v1), _mm512_xor_si512(v2, v3));
        _mm512_mask_storeu_epi64(outs + i, mask, outv);
    }
}

static inline void avx512_get_plan_row(const SparseStripPlan& plan,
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

static inline void avx512_xor_u64_words(uint64_t* dst, const uint64_t* src, uint32_t words) noexcept {
    // Strictly unmasked stores (avoids Zen 5 masked ZMM store-to-load forwarding penalty!)
    uint32_t w = 0u;
    for (; w + 8u <= words; w += 8u) {
        const __m512i a = _mm512_loadu_si512(dst + w);
        const __m512i b = _mm512_loadu_si512(src + w);
        _mm512_storeu_si512(dst + w, _mm512_xor_si512(a, b));
    }
    if (w + 4u <= words) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + w));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + w));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w), _mm256_xor_si256(a, b));
        w += 4u;
    }
    if (w + 2u <= words) {
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + w));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + w));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + w), _mm_xor_si128(a, b));
        w += 2u;
    }
    if (w < words) {
        dst[w] ^= src[w];
    }
}

static void avx512_gfni_symbolic_f_and_h(const SparseStripPlan* plan,
                                         uint64_t* F,
                                         uint64_t* H_aug,
                                         uint32_t u_words,
                                         uint32_t row_words) noexcept {
    const uint32_t p0 = plan->p0;
    const uint32_t q  = plan->q;

    if (u_words == 6u) {
        // K=4096 fast path: 48 bytes = 1 YMM + 1 XMM, zero masked stores!
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = plan->C[step];
            const uint16_t row = plan->O[step];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx512_get_plan_row(*plan, row, &rcols, &rlen);
            const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
            __m256i a0 = _mm256_setzero_si256();
            __m128i a1 = _mm_setzero_si128();
            for (uint32_t t = 0u; t < non_piv; ++t) {
                const uint64_t* src = F + static_cast<size_t>(rcols[t]) * 6u;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4u)));
            }
            uint64_t* dst = F + static_cast<size_t>(piv_col) * 6u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u), a1);
        }
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx512_get_plan_row(*plan, row, &rcols, &rlen);
            __m256i a0 = _mm256_setzero_si256();
            __m128i a1 = _mm_setzero_si128();
            for (uint32_t t = 0u; t < rlen; ++t) {
                const uint64_t* src = F + static_cast<size_t>(rcols[t]) * 6u;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4u)));
            }
            uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hrow), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(hrow + 4u), a1);
            hrow[6u + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
        }
        return;
    }

    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = plan->C[step];
        const uint16_t row = plan->O[step];
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        avx512_get_plan_row(*plan, row, &rcols, &rlen);
        uint64_t* dst = F + static_cast<size_t>(piv_col) * u_words;
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            avx512_xor_u64_words(dst, F + static_cast<size_t>(rcols[t]) * u_words, u_words);
        }
    }
    for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
        const uint16_t row = plan->O[p0 + m_idx];
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        avx512_get_plan_row(*plan, row, &rcols, &rlen);
        uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
        for (uint32_t t = 0u; t < rlen; ++t) {
            avx512_xor_u64_words(hrow, F + static_cast<size_t>(rcols[t]) * u_words, u_words);
        }
        hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
    }
}

static void avx512_gfni_m4ri_nibble_sweep(uint64_t* H_aug,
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
                    avx512_xor_u64_words(rr, m4ri_tbl + static_cast<size_t>(nib) * row_words, row_words);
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
                avx512_xor_u64_words(rr, m4ri_tbl + static_cast<size_t>(nib) * row_words, row_words);
            }
        }
    };
    sweep_tail(0u, blk_row_start);
    sweep_tail(blk_row_end, q);
}

static bool avx512_execute_pencil_64_inline(const PencilSchedule* sched,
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
    const __m512i vpoly = _mm512_set1_epi64(0x1B);

    if (f == 0u) {
        __m512i acc = _mm512_setzero_si512();
        for (uint32_t r = 0u; r < h; ++r) {
            acc = _mm512_or_si512(acc, _mm512_loadu_si512(rhs_h_x64 + static_cast<size_t>(r) * 64u));
        }
        return _mm512_test_epi64_mask(acc, acc) == 0u;
    }

    uint8_t* r_cur = scratch64;
    uint8_t* y_buf = scratch64 + static_cast<size_t>(h) * 64u;
    std::memcpy(r_cur, rhs_h_x64, static_cast<size_t>(h) * 64u);
    std::memset(out_x_f_x64, 0, static_cast<size_t>(f) * 64u);

    // 1. Forward recursive RHS eliminations
    for (uint32_t k = 0u; k < num_rec; ++k) {
        const __m512i pv = _mm512_loadu_si512(r_cur + static_cast<size_t>(sched->rec_piv_row[k]) * 64u);
        uint64_t em = sched->row_map[k];
        while (em != 0u) {
            const uint32_t r = ctz64_fast(em);
            em &= (em - 1u);
            uint8_t* dst = r_cur + static_cast<size_t>(r) * 64u;
            _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_loadu_si512(dst), pv));
        }
    }

    // 2. Solve Krylov core of dimension m = core_dim
    if (m > 0u) {
        for (uint32_t j = 0u; j < m; ++j) {
            __m512i acc = _mm512_setzero_si512();
            uint64_t lm = sched->row_map[num_rec + j];
            while (lm != 0u) {
                const uint32_t r = ctz64_fast(lm);
                lm &= (lm - 1u);
                acc = _mm512_xor_si512(acc, _mm512_loadu_si512(r_cur + static_cast<size_t>(r) * 64u));
            }
            _mm512_storeu_si512(y_buf + static_cast<size_t>(j) * 64u, acc);
        }

        for (uint32_t ci = sched->num_chains; ci > 0u; --ci) {
            const KrylovChain& ch = sched->chains[ci - 1u];
            const uint64_t dep_mask = ch.desc & kMask48;
            const uint32_t start = static_cast<uint32_t>((ch.desc >> 48u) & 0x3Fu);
            const uint32_t len   = static_cast<uint32_t>((ch.desc >> 54u) & 0x3Fu);

            __m512i acc = _mm512_loadu_si512(y_buf + static_cast<size_t>(start + len - 1u) * 64u);
            for (uint32_t j = len - 1u; j > 0u; --j) {
                const __m512i rj = _mm512_loadu_si512(y_buf + static_cast<size_t>(start + j - 1u) * 64u);
                acc = _mm512_xor_si512(avx512_gf64_xt_vec(acc, vpoly), rj);
            }
            const __m512i u_last = avx512_gf64_mul_vec(acc, ch.p_theta_inv, vpoly);

            uint64_t earlier = dep_mask & ((uint64_t{1u} << start) - 1u);
            while (earlier != 0u) {
                const uint32_t i = ctz64_fast(earlier);
                earlier &= (earlier - 1u);
                uint8_t* dst = y_buf + static_cast<size_t>(i) * 64u;
                _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_loadu_si512(dst), u_last));
            }

            // Register-pinned in-place back-substitution (zero memcpy swap!)
            __m512i u_cur = u_last;
            for (uint32_t j = len - 1u; j > 0u; --j) {
                uint8_t* slot_j = y_buf + static_cast<size_t>(start + j) * 64u;
                __m512i next_u = _mm512_xor_si512(_mm512_loadu_si512(slot_j), avx512_gf64_xt_vec(u_cur, vpoly));
                if (((dep_mask >> (start + j)) & 1u) != 0u) {
                    next_u = _mm512_xor_si512(next_u, u_last);
                }
                _mm512_storeu_si512(slot_j, u_cur);
                u_cur = next_u;
            }
            _mm512_storeu_si512(y_buf + static_cast<size_t>(start) * 64u, u_cur);
        }

        for (uint32_t j = 0u; j < m; ++j) {
            __m512i acc = _mm512_setzero_si512();
            uint64_t wm = sched->col_map[num_rec + j];
            while (wm != 0u) {
                const uint32_t c = ctz64_fast(wm);
                wm &= (wm - 1u);
                acc = _mm512_xor_si512(acc, _mm512_loadu_si512(y_buf + static_cast<size_t>(c) * 64u));
            }
            _mm512_storeu_si512(out_x_f_x64 + static_cast<size_t>(sched->core_col_map[j]) * 64u, acc);
        }
    }

    // 3. Reverse recursive back-substitution
    for (uint32_t k = num_rec; k > 0u; --k) {
        const uint32_t step = k - 1u;
        __m512i alpha = _mm512_loadu_si512(r_cur + static_cast<size_t>(sched->rec_piv_row[step]) * 64u);
        uint64_t am = sched->upper_A[step];
        while (am != 0u) {
            const uint32_t c = ctz64_fast(am);
            am &= (am - 1u);
            alpha = _mm512_xor_si512(alpha, _mm512_loadu_si512(out_x_f_x64 + static_cast<size_t>(c) * 64u));
        }
        uint64_t bm = sched->upper_B[step];
        if (bm != 0u) {
            __m512i bacc = _mm512_setzero_si512();
            while (bm != 0u) {
                const uint32_t c = ctz64_fast(bm);
                bm &= (bm - 1u);
                bacc = _mm512_xor_si512(bacc, _mm512_loadu_si512(out_x_f_x64 + static_cast<size_t>(c) * 64u));
            }
            alpha = _mm512_xor_si512(alpha, avx512_gf64_xt_vec(bacc, vpoly));
        }
        uint64_t vm = sched->col_map[step];
        while (vm != 0u) {
            const uint32_t c = ctz64_fast(vm);
            vm &= (vm - 1u);
            uint8_t* dst = out_x_f_x64 + static_cast<size_t>(c) * 64u;
            _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_loadu_si512(dst), alpha));
        }
    }

    // 4. Verify ALL h original equations in ZMM registers
    __m512i err_or = _mm512_setzero_si512();
    for (uint32_t r = 0u; r < h; ++r) {
        __m512i acc = _mm512_loadu_si512(rhs_h_x64 + static_cast<size_t>(r) * 64u);
        uint64_t am = orig_A[r];
        while (am != 0u) {
            const uint32_t c = ctz64_fast(am);
            am &= (am - 1u);
            acc = _mm512_xor_si512(acc, _mm512_loadu_si512(out_x_f_x64 + static_cast<size_t>(c) * 64u));
        }
        uint64_t bm = orig_B[r];
        if (bm != 0u) {
            __m512i bacc = _mm512_setzero_si512();
            while (bm != 0u) {
                const uint32_t c = ctz64_fast(bm);
                bm &= (bm - 1u);
                bacc = _mm512_xor_si512(bacc, _mm512_loadu_si512(out_x_f_x64 + static_cast<size_t>(c) * 64u));
            }
            acc = _mm512_xor_si512(acc, avx512_gf64_xt_vec(bacc, vpoly));
        }
        err_or = _mm512_or_si512(err_or, acc);
    }
    return _mm512_test_epi64_mask(err_or, err_or) == 0u;
}

static bool avx512_gfni_execute_pencil_64(const PencilSchedule* sched,
                                          const uint64_t* orig_A,
                                          const uint64_t* orig_B,
                                          const uint8_t* rhs_h_x64,
                                          uint8_t* out_x_f_x64,
                                          uint8_t* scratch64) noexcept {
    return avx512_execute_pencil_64_inline(sched, orig_A, orig_B, rhs_h_x64, out_x_f_x64, scratch64);
}

static inline void avx512_run_sparse_pivots(const SparseStripPlan& plan,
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

    if (plan.piv4_cols != nullptr) {
        // Branchless run-encoded sequential deg-5 pivot tape (ZERO row<pkt_count mispredicts!)
        const uint16_t* p4 = plan.piv4_cols;
        const uint16_t* runs = plan.piv_run_lens;
        const uint32_t num_runs = plan.num_piv_runs;
        if (strip_len == 64u) {
            if (fused_buckets != nullptr) {
                uint8_t* b0 = fused_buckets;
                uint8_t* b1 = fused_buckets + static_cast<size_t>(plan.m) * 64u;
                uint8_t* b2 = fused_buckets + static_cast<size_t>(2u * plan.m) * 64u;
                const uint8_t* tag_coords_3 = plan.tag_coords_3;
                uint32_t step = 0u;
                for (uint32_t run = 0u; run < num_runs; ++run) {
                    const uint32_t end_step = step + runs[run];
                    for (; step < end_step; ++step) {
                        const uint16_t piv_col = C[step];
                        const uint16_t row = O[step];
                        __m512i acc = _mm512_loadu_si512(input_ptrs[row] + off);
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u));
                        p4 += 4u;
                        _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                        const uint8_t* tc = tag_coords_3 + static_cast<size_t>(piv_col) * 3u;
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                    }
                    if (step < p0) {
                        const uint16_t piv_col = C[step];
                        const uint32_t pr = static_cast<uint32_t>(O[step]) - pkt_count;
                        const uint32_t beg = pre_offsets[pr];
                        const uint32_t end = pre_offsets[pr + 1u];
                        __m512i acc = _mm512_setzero_si512();
                        if (end > beg) {
                            const uint32_t last = end - 1u;
                            for (uint32_t idx = beg; idx < last; ++idx) {
                                acc = _mm512_xor_si512(
                                    acc, _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u));
                            }
                        }
                        _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                        const uint8_t* tc = tag_coords_3 + static_cast<size_t>(piv_col) * 3u;
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                        ++step;
                    }
                }
                return;
            }
            uint32_t step = 0u;
            for (uint32_t run = 0u; run < num_runs; ++run) {
                const uint32_t end_step = step + runs[run];
                for (; step < end_step; ++step) {
                    const uint16_t piv_col = C[step];
                    const uint16_t row = O[step];
                    __m512i acc = _mm512_loadu_si512(input_ptrs[row] + off);
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u));
                    p4 += 4u;
                    _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                }
                if (step < p0) {
                    const uint16_t piv_col = C[step];
                    const uint32_t pr = static_cast<uint32_t>(O[step]) - pkt_count;
                    const uint32_t beg = pre_offsets[pr];
                    const uint32_t end = pre_offsets[pr + 1u];
                    __m512i acc = _mm512_setzero_si512();
                    if (end > beg) {
                        const uint32_t last = end - 1u;
                        for (uint32_t idx = beg; idx < last; ++idx) {
                            acc = _mm512_xor_si512(
                                acc, _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u));
                        }
                    }
                    _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                    ++step;
                }
            }
            return;
        }
        // strip_len < 64 tail with ordered pivot tape
        uint32_t step = 0u;
        for (uint32_t run = 0u; run < num_runs; ++run) {
            const uint32_t end_step = step + runs[run];
            for (; step < end_step; ++step) {
                const uint16_t piv_col = C[step];
                const uint16_t row = O[step];
                __m512i acc = load_strip_u512(input_ptrs[row] + off, strip_len);
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u));
                p4 += 4u;
                _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
            }
            if (step < p0) {
                const uint16_t piv_col = C[step];
                const uint32_t pr = static_cast<uint32_t>(O[step]) - pkt_count;
                const uint32_t beg = pre_offsets[pr];
                const uint32_t end = pre_offsets[pr + 1u];
                __m512i acc = _mm512_setzero_si512();
                if (end > beg) {
                    const uint32_t last = end - 1u;
                    for (uint32_t idx = beg; idx < last; ++idx) {
                        acc = _mm512_xor_si512(
                            acc, _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u));
                    }
                }
                _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                ++step;
            }
        }
        return;
    }

    if (plan.rx_offsets == nullptr && strip_len == 64u) {
        if (plan.max_supp_deg == 5u) {
            // Hot path for K=4096 & K=16384: straight-line 4-XOR + optional fused 3-bucket scatter!
            if (fused_buckets != nullptr) {
                uint8_t* b0 = fused_buckets;
                uint8_t* b1 = fused_buckets + static_cast<size_t>(plan.m) * 64u;
                uint8_t* b2 = fused_buckets + static_cast<size_t>(2u * plan.m) * 64u;
                const uint8_t* tag_coords_3 = plan.tag_coords_3;
                for (uint32_t step = 0u; step < p0; ++step) {
                    const uint16_t piv_col = C[step];
                    const uint16_t row = O[step];
                    __m512i acc;
                    if (row < pkt_count) {
                        const uint16_t* cs = rx_supp + static_cast<size_t>(row) * 5u;
                        acc = _mm512_loadu_si512(input_ptrs[row] + off);
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u));
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u));
                    } else {
                        const uint32_t pr = row - pkt_count;
                        const uint32_t beg = pre_offsets[pr];
                        const uint32_t end = pre_offsets[pr + 1u];
                        acc = _mm512_setzero_si512();
                        if (end > beg) {
                            const uint32_t last = end - 1u;
                            for (uint32_t idx = beg; idx < last; ++idx) {
                                acc = _mm512_xor_si512(
                                    acc, _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u));
                            }
                        }
                    }
                    _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(piv_col) * 3u;
                    uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                    uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                    uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                    _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                    _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                    _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                }
                return;
            }
            for (uint32_t step = 0u; step < p0; ++step) {
                const uint16_t piv_col = C[step];
                const uint16_t row = O[step];
                if (row < pkt_count) {
                    const uint16_t* cs = rx_supp + static_cast<size_t>(row) * 5u;
                    __m512i acc = _mm512_loadu_si512(input_ptrs[row] + off);
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u));
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u));
                    _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                } else {
                    const uint32_t pr = row - pkt_count;
                    const uint32_t beg = pre_offsets[pr];
                    const uint32_t end = pre_offsets[pr + 1u];
                    __m512i acc = _mm512_setzero_si512();
                    if (end > beg) {
                        const uint32_t last = end - 1u;
                        for (uint32_t idx = beg; idx < last; ++idx) {
                            acc = _mm512_xor_si512(
                                acc, _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u));
                        }
                    }
                    _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
                }
            }
            return;
        }
        // Hot path for K=1024 (max_supp_deg == 6, sentinel 0xFFFF in slot 5 marks deg 5)
        uint8_t* b0 = fused_buckets;
        uint8_t* b1 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(plan.m) * 64u) : nullptr;
        uint8_t* b2 = (fused_buckets != nullptr) ? (fused_buckets + static_cast<size_t>(2u * plan.m) * 64u) : nullptr;
        const uint8_t* tag_coords_3 = plan.tag_coords_3;
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = C[step];
            const uint16_t row = O[step];
            __m512i acc;
            if (row < pkt_count) {
                const uint16_t* cs = rx_supp + static_cast<size_t>(row) * 6u;
                acc = _mm512_loadu_si512(input_ptrs[row] + off);
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u));
                if (cs[5] != 0xFFFFu) {
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u));
                }
            } else {
                const uint32_t pr = row - pkt_count;
                const uint32_t beg = pre_offsets[pr];
                const uint32_t end = pre_offsets[pr + 1u];
                acc = _mm512_setzero_si512();
                if (end > beg) {
                    const uint32_t last = end - 1u;
                    for (uint32_t idx = beg; idx < last; ++idx) {
                        acc = _mm512_xor_si512(
                            acc, _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u));
                    }
                }
            }
            _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
            if (b0 != nullptr) {
                const uint8_t* tc = tag_coords_3 + static_cast<size_t>(piv_col) * 3u;
                uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
            }
        }
        return;
    }

    // General path (strip_len < 64 OR variable-CSR rx_offsets for P32)
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint16_t piv_col = C[step];
        const uint16_t row = O[step];
        __m512i acc = (row < pkt_count)
            ? load_strip_u512(input_ptrs[row] + off, strip_len)
            : _mm512_setzero_si512();
        const uint16_t* rcols = nullptr;
        uint32_t rlen = 0u;
        avx512_get_plan_row(plan, row, &rcols, &rlen);
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(rcols[t]) * 64u));
        }
        _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
    }
}

static bool avx512_gfni_solve_strip_64(const SparseStripPlan* plan,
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
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vpoly = _mm512_set1_epi64(0x1B);

    // 1. Zero inactive columns in d_stripe and compute d_P forward along sparse pivots.
    //    When q_chk == 0 and w_buf can hold 3*m buckets (r_blk >= m3_blk), fuse the 3-bucket
    //    heavy scatter directly into Step 1 -> eliminates 287 KiB d_stripe re-read & tc[0] stalls!
    for (uint32_t i = 0u; i < u; ++i) {
        _mm512_store_si512(d_stripe + static_cast<size_t>(plan->C[p0 + i]) * 64u, vzero);
    }
    const bool fuse_buckets =
        (plan->q_chk == 0u && plan->r_blk >= plan->m3_blk &&
         plan->rx_offsets == nullptr && strip_len == 64u);
    const size_t m3_padded = static_cast<size_t>(plan->m3_blk) * 8u;
    if (fuse_buckets) {
        for (size_t i = 0u; i < m3_padded; ++i) {
            _mm512_store_si512(w_buf + i * 64u, vzero);
        }
        avx512_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, w_buf);
        for (uint32_t bj = 0u; bj < plan->m3_blk; ++bj) {
            avx512_transpose_8x64_inline(w_buf + static_cast<size_t>(bj) * 512u);
        }
        avx512_gfni_panel_matvec_impl(ab_buf, w_buf, plan->R_panels, h2_blk, plan->m3_blk, false);
    } else {
        avx512_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, nullptr);
    }

    // 2. Gather residual RHS e[0..q-1] -> bit-transpose -> check Q_bot*e -> compute w = Q_top*e
    if (q > 0u) {
        const size_t e_padded = static_cast<size_t>(plan->q_blk) * 8u;
        const uint16_t* r5 = plan->res5_cols;
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            __m512i acc;
            if (r5 != nullptr && row < plan->pkt_count) {
                acc = (strip_len == 64u)
                    ? _mm512_loadu_si512(input_ptrs[row] + off)
                    : load_strip_u512(input_ptrs[row] + off, strip_len);
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(r5[0]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(r5[1]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(r5[2]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(r5[3]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(r5[4]) * 64u));
                r5 += 5u;
            } else {
                acc = (row < plan->pkt_count)
                    ? load_strip_u512(input_ptrs[row] + off, strip_len)
                    : vzero;
                const uint16_t* rcols = nullptr;
                uint32_t rlen = 0u;
                avx512_get_plan_row(*plan, row, &rcols, &rlen);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(rcols[t]) * 64u));
                }
            }
            _mm512_store_si512(shared_stage + static_cast<size_t>(m_idx) * 64u, acc);
        }
        for (size_t z = q; z < e_padded; ++z) {
            _mm512_store_si512(shared_stage + z * 64u, vzero);
        }
        for (uint32_t bj = 0u; bj < plan->q_blk; ++bj) {
            avx512_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        if (plan->q_chk > 0u) {
            avx512_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->Q_bot_panels, plan->chk_blk, plan->q_blk, false);
            const size_t chk_rows = static_cast<size_t>(plan->chk_blk) * 8u;
            __m512i err = vzero;
            for (size_t i = 0u; i < chk_rows; ++i) {
                err = _mm512_or_si512(err, _mm512_load_si512(ab_buf + i * 64u));
            }
            if (_mm512_test_epi64_mask(err, err) != 0u) {
                return false;
            }
        }
        if (plan->r_blk > 0u) {
            avx512_gfni_panel_matvec_impl(w_buf, shared_stage, plan->Q_top_panels, plan->r_blk, plan->q_blk, false);
        }
    }

    // 3. Unpacked 3-bucket heavy projection (already fused into Step 1 on hot path!)
    if (!fuse_buckets) {
        for (size_t i = 0u; i < m3_padded; ++i) {
            _mm512_store_si512(shared_stage + i * 64u, vzero);
        }
        uint8_t* b0 = shared_stage;
        uint8_t* b1 = shared_stage + static_cast<size_t>(m) * 64u;
        uint8_t* b2 = shared_stage + static_cast<size_t>(2u * m) * 64u;
        const uint8_t* tag_coords_3 = plan->tag_coords_3;
        const uint16_t* C = plan->C;
        // Walk active pivot columns C[0..p0-1] (skips u zero inactive cols & avoids consecutive tc[0] stalls!)
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t c = C[step];
            const __m512i v = _mm512_load_si512(d_stripe + static_cast<size_t>(c) * 64u);
            const uint8_t* tc = tag_coords_3 + static_cast<size_t>(c) * 3u;
            uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
            uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
            uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
            _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), v));
            _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), v));
            _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), v));
        }
        for (uint32_t bj = 0u; bj < plan->m3_blk; ++bj) {
            avx512_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        avx512_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, h2_blk, plan->m3_blk, false);
    }

    if (plan->r_blk > 0u) {
        avx512_gfni_panel_matvec_impl(ab_buf, w_buf, plan->U_p_panels, h2_blk, plan->r_blk, true);
    }
    for (uint32_t bi = 0u; bi < h2_blk; ++bi) {
        avx512_transpose_8x64_inline(ab_buf + static_cast<size_t>(bi) * 512u);
    }

    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + static_cast<size_t>(h) * 64u;
    for (uint32_t r = 0u; r < h; ++r) {
        const __m512i a = _mm512_load_si512(rh_buf + static_cast<size_t>(r) * 64u);
        const __m512i b = _mm512_load_si512(if_buf + static_cast<size_t>(r) * 64u);
        _mm512_store_si512(rh_buf + static_cast<size_t>(r) * 64u,
                           _mm512_xor_si512(a, avx512_gf64_xt_vec(b, vpoly)));
    }

    // 4. Solve h x free_f Krylov pencil & verify all h equations
    if (!avx512_execute_pencil_64_inline(plan->pencil, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    // 5. Recover I_p = w ^ Y * I_f in-place inside w_buf, then untranspose
    if (plan->rank_r > 0u) {
        if (plan->free_f > 0u) {
            const size_t f_padded = static_cast<size_t>(plan->f_blk) * 8u;
            for (size_t z = plan->free_f; z < f_padded; ++z) {
                _mm512_store_si512(if_buf + z * 64u, vzero);
            }
            for (uint32_t bj = 0u; bj < plan->f_blk; ++bj) {
                avx512_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
            }
            avx512_gfni_panel_matvec_impl(w_buf, if_buf, plan->Y_panels, plan->r_blk, plan->f_blk, true);
            for (uint32_t bj = 0u; bj < plan->f_blk; ++bj) {
                avx512_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
            }
        }
        for (uint32_t bi = 0u; bi < plan->r_blk; ++bi) {
            avx512_transpose_8x64_inline(w_buf + static_cast<size_t>(bi) * 512u);
        }
    }

    // 6. Write I_p and I_f into inactive positions of d_stripe, then replay sparse pivots -> exact Z!
    for (uint32_t i = 0u; i < plan->rank_r; ++i) {
        _mm512_store_si512(d_stripe + static_cast<size_t>(plan->C[p0 + plan->piv_cols[i]]) * 64u,
                           _mm512_load_si512(w_buf + static_cast<size_t>(i) * 64u));
    }
    for (uint32_t c = 0u; c < plan->free_f; ++c) {
        _mm512_store_si512(d_stripe + static_cast<size_t>(plan->C[p0 + plan->free_cols[c]]) * 64u,
                           _mm512_load_si512(if_buf + static_cast<size_t>(c) * 64u));
    }
    avx512_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, nullptr);
    return true;
}

static void avx512_gfni_emit_sparse_64(const uint8_t* d_stripe,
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
        if (dst_ptrs != nullptr) {
            size_t i = 0u;
            for (; i + 1u < count; i += 2u) {
                const uint16_t* c0 = emit_cols + i * 5u;
                const uint16_t* c1 = c0 + 5u;
                __m512i a0 = _mm512_load_si512(d_stripe + static_cast<size_t>(c0[0]) * 64u);
                __m512i a1 = _mm512_load_si512(d_stripe + static_cast<size_t>(c1[0]) * 64u);
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[1]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[1]) * 64u));
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[2]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[2]) * 64u));
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[3]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[3]) * 64u));
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[4]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[4]) * 64u));
                const size_t s0 = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
                const size_t s1 = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i + 1u]) : (i + 1u);
                _mm512_storeu_si512(dst_ptrs[s0] + off, a0);
                _mm512_storeu_si512(dst_ptrs[s1] + off, a1);
            }
            if (i < count) {
                const uint16_t* cs = emit_cols + i * 5u;
                __m512i acc = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u);
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u));
                const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
                _mm512_storeu_si512(dst_ptrs[slot] + off, acc);
            }
        } else {
            size_t i = 0u;
            for (; i + 1u < count; i += 2u) {
                const uint16_t* c0 = emit_cols + i * 5u;
                const uint16_t* c1 = c0 + 5u;
                __m512i a0 = _mm512_load_si512(d_stripe + static_cast<size_t>(c0[0]) * 64u);
                __m512i a1 = _mm512_load_si512(d_stripe + static_cast<size_t>(c1[0]) * 64u);
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[1]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[1]) * 64u));
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[2]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[2]) * 64u));
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[3]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[3]) * 64u));
                a0 = _mm512_xor_si512(a0, _mm512_load_si512(d_stripe + static_cast<size_t>(c0[4]) * 64u));
                a1 = _mm512_xor_si512(a1, _mm512_load_si512(d_stripe + static_cast<size_t>(c1[4]) * 64u));
                const size_t s0 = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
                const size_t s1 = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i + 1u]) : (i + 1u);
                _mm512_storeu_si512(dst_base + s0 * dst_stride + off, a0);
                _mm512_storeu_si512(dst_base + s1 * dst_stride + off, a1);
            }
            if (i < count) {
                const uint16_t* cs = emit_cols + i * 5u;
                __m512i acc = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u);
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u));
                const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
                _mm512_storeu_si512(dst_base + slot * dst_stride + off, acc);
            }
        }
        return;
    }

    for (size_t i = 0u; i < count; ++i) {
        const uint16_t* cs = emit_cols + i * max_supp_deg;
        __m512i acc = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u);
        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u));
        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u));
        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u));
        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u));
        if (max_supp_deg == 6u && cs[5] != 0xFFFFu) {
            acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[5]) * 64u));
        }
        const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
        uint8_t* dst = (dst_ptrs != nullptr) ? dst_ptrs[slot] : (dst_base + slot * dst_stride);
        store_strip_u512(dst + off, acc, strip_len);
    }
}

static uint8_t avx512_gf8_mul_byte(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>((a << 1u) ^ (hi ? 0x1Bu : 0u));
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

static uint16_t avx512_gf16_mul_word(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = avx512_gf8_mul_byte(a0, b0);
    const uint8_t p1 = avx512_gf8_mul_byte(a1, b1);
    const uint8_t ps = avx512_gf8_mul_byte(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ avx512_gf8_mul_byte(p1, 0x20u)) |
                                 (static_cast<uint16_t>(static_cast<uint8_t>(ps ^ p0)) << 8u));
}

static __m512i avx512_bcast128_shuf(const __m128i lane) noexcept {
    return _mm512_broadcast_i32x4(lane);
}

static void avx512_gfni_gf16_mul_add(uint8_t* dst, const uint8_t* src, size_t bytes, uint16_t scalar) noexcept {
    const size_t n = bytes & ~size_t{1u};
    if (scalar == 0u || n == 0u) return;
    if (scalar == 1u) {
        avx512_gfni_xor_row(dst, src, n);
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(scalar & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(scalar >> 8u);
    const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t b1_20 = avx512_gf8_mul_byte(b1, 0x20u);
    const __m512i k_dir = _mm512_set1_epi16(static_cast<short>(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b01) << 8u)));
    const __m512i k_crs = _mm512_set1_epi16(static_cast<short>(static_cast<uint16_t>(b1_20) | (static_cast<uint16_t>(b1) << 8u)));
    const __m512i shuf16 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_loadu_si512(src + i);
        const __m512i d = _mm512_loadu_si512(dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k_dir);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs);
        _mm512_storeu_si512(dst + i, _mm512_ternarylogic_epi64(d, p0, p1, 0x96));
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_maskz_loadu_epi8(km, src + i);
        const __m512i d = _mm512_maskz_loadu_epi8(km, dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k_dir);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs);
        _mm512_mask_storeu_epi8(dst + i, km, _mm512_ternarylogic_epi64(d, p0, p1, 0x96));
    }
}

static void avx512_gfni_gf16_scale(uint8_t* dst, size_t bytes, uint16_t scalar) noexcept {
    const size_t n = bytes & ~size_t{1u};
    if (scalar == 1u || n == 0u) return;
    if (scalar == 0u) {
        std::memset(dst, 0, n);
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(scalar & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(scalar >> 8u);
    const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t b1_20 = avx512_gf8_mul_byte(b1, 0x20u);
    const __m512i k_dir = _mm512_set1_epi16(static_cast<short>(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b01) << 8u)));
    const __m512i k_crs = _mm512_set1_epi16(static_cast<short>(static_cast<uint16_t>(b1_20) | (static_cast<uint16_t>(b1) << 8u)));
    const __m512i shuf16 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_loadu_si512(dst + i);
        const __m512i p = _mm512_xor_si512(_mm512_gf2p8mul_epi8(v, k_dir),
                                           _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs));
        _mm512_storeu_si512(dst + i, p);
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_maskz_loadu_epi8(km, dst + i);
        const __m512i p = _mm512_xor_si512(_mm512_gf2p8mul_epi8(v, k_dir),
                                           _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs));
        _mm512_mask_storeu_epi8(dst + i, km, p);
    }
}

static int avx512_pack4_u8(uint8_t x0, uint8_t x1, uint8_t x2, uint8_t x3) noexcept {
    const uint32_t u = static_cast<uint32_t>(x0) | (static_cast<uint32_t>(x1) << 8u) |
                       (static_cast<uint32_t>(x2) << 16u) | (static_cast<uint32_t>(x3) << 24u);
    return static_cast<int>(u);
}

static void avx512_gfni_gf32_mul_add(uint8_t* dst, const uint8_t* src, size_t bytes, uint32_t scalar) noexcept {
    const size_t n = bytes & ~size_t{3u};
    if (scalar == 0u || n == 0u) return;
    if (scalar == 1u) {
        avx512_gfni_xor_row(dst, src, n);
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(scalar & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((scalar >> 8u) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((scalar >> 16u) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((scalar >> 24u) & 0xFFu);
    const uint16_t c16 = avx512_gf16_mul_word(static_cast<uint16_t>(scalar >> 16u), 0x2000u);
    const uint8_t c0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(c16 >> 8u);
    const __m512i k0 = _mm512_set1_epi32(avx512_pack4_u8(b0, static_cast<uint8_t>(b0 ^ b1),
                                                         static_cast<uint8_t>(b0 ^ b2),
                                                         static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3)));
    const __m512i k1 = _mm512_set1_epi32(avx512_pack4_u8(avx512_gf8_mul_byte(b1, 0x20u), b1,
                                                         avx512_gf8_mul_byte(static_cast<uint8_t>(b1 ^ b3), 0x20u),
                                                         static_cast<uint8_t>(b1 ^ b3)));
    const __m512i k2 = _mm512_set1_epi32(avx512_pack4_u8(c0, static_cast<uint8_t>(c0 ^ c1),
                                                         b2, static_cast<uint8_t>(b2 ^ b3)));
    const __m512i k3 = _mm512_set1_epi32(avx512_pack4_u8(avx512_gf8_mul_byte(c1, 0x20u), c1,
                                                         avx512_gf8_mul_byte(b3, 0x20u), b3));
    const __m512i sh1 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    const __m512i sh2 = avx512_bcast128_shuf(_mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
    const __m512i sh3 = avx512_bcast128_shuf(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_loadu_si512(src + i);
        const __m512i d = _mm512_loadu_si512(dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i t0 = _mm512_ternarylogic_epi64(d, p0, p1, 0x96);
        _mm512_storeu_si512(dst + i, _mm512_ternarylogic_epi64(t0, p2, p3, 0x96));
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_maskz_loadu_epi8(km, src + i);
        const __m512i d = _mm512_maskz_loadu_epi8(km, dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i t0 = _mm512_ternarylogic_epi64(d, p0, p1, 0x96);
        _mm512_mask_storeu_epi8(dst + i, km, _mm512_ternarylogic_epi64(t0, p2, p3, 0x96));
    }
}

static void avx512_gfni_gf32_scale(uint8_t* dst, size_t bytes, uint32_t scalar) noexcept {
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
    const uint16_t c16 = avx512_gf16_mul_word(static_cast<uint16_t>(scalar >> 16u), 0x2000u);
    const uint8_t c0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(c16 >> 8u);
    const __m512i k0 = _mm512_set1_epi32(avx512_pack4_u8(b0, static_cast<uint8_t>(b0 ^ b1),
                                                         static_cast<uint8_t>(b0 ^ b2),
                                                         static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3)));
    const __m512i k1 = _mm512_set1_epi32(avx512_pack4_u8(avx512_gf8_mul_byte(b1, 0x20u), b1,
                                                         avx512_gf8_mul_byte(static_cast<uint8_t>(b1 ^ b3), 0x20u),
                                                         static_cast<uint8_t>(b1 ^ b3)));
    const __m512i k2 = _mm512_set1_epi32(avx512_pack4_u8(c0, static_cast<uint8_t>(c0 ^ c1),
                                                         b2, static_cast<uint8_t>(b2 ^ b3)));
    const __m512i k3 = _mm512_set1_epi32(avx512_pack4_u8(avx512_gf8_mul_byte(c1, 0x20u), c1,
                                                         avx512_gf8_mul_byte(b3, 0x20u), b3));
    const __m512i sh1 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    const __m512i sh2 = avx512_bcast128_shuf(_mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
    const __m512i sh3 = avx512_bcast128_shuf(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_loadu_si512(dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i t0 = _mm512_xor_si512(p0, p1);
        _mm512_storeu_si512(dst + i, _mm512_ternarylogic_epi64(t0, p2, p3, 0x96));
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_maskz_loadu_epi8(km, dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i t0 = _mm512_xor_si512(p0, p1);
        _mm512_mask_storeu_epi8(dst + i, km, _mm512_ternarylogic_epi64(t0, p2, p3, 0x96));
    }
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
    &avx512_gfni_siphash24_batch,
    &avx512_gfni_symbolic_f_and_h,
    &avx512_gfni_m4ri_nibble_sweep,
    &avx512_gfni_execute_pencil_64,
    &avx512_gfni_solve_strip_64,
    &avx512_gfni_emit_sparse_64,
    &avx512_gfni_gf16_mul_add,
    &avx512_gfni_gf16_scale,
    &avx512_gfni_gf32_mul_add,
    &avx512_gfni_gf32_scale,
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_avx512_gfni() noexcept {
    return kAvx512GfniTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
