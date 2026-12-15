// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX-512 (F+BW+VL+DQ) + GFNI + VPCLMULQDQ leaf kernels for Serval v2
// Mode-1 Fountain (PC6/PC5, P32). ZERO AES/VAES, ZERO VBMI, ZERO .text COMDATs,
// ZERO weak FUNC symbols, ZERO .init_array.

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

static void avx512_gfni_siphash24_counter_batch(uint64_t k0,
                                                uint64_t k1,
                                                uint64_t ctr_start,
                                                uint64_t* outs,
                                                size_t count) noexcept {
    const __m512i iv0 = _mm512_set1_epi64(static_cast<long long>(0x736f6d6570736575ULL ^ k0));
    const __m512i iv1 = _mm512_set1_epi64(static_cast<long long>(0x646f72616e646f6dULL ^ k1));
    const __m512i iv2 = _mm512_set1_epi64(static_cast<long long>(0x6c7967656e657261ULL ^ k0));
    const __m512i iv3 = _mm512_set1_epi64(static_cast<long long>(0x7465646279746573ULL ^ k1));
    const __m512i vb  = _mm512_set1_epi64(static_cast<long long>(uint64_t{8u} << 56u));
    const __m512i vff = _mm512_set1_epi64(0xFFLL);
    const __m512i vseq = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i v8   = _mm512_set1_epi64(8);
    const __m512i v16  = _mm512_set1_epi64(16);

    __m512i ma = _mm512_add_epi64(_mm512_set1_epi64(static_cast<long long>(ctr_start)), vseq);
    __m512i mb = _mm512_add_epi64(ma, v8);

    size_t i = 0u;
    for (; i + 16u <= count; i += 16u) {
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
        ma = _mm512_add_epi64(ma, v16);
        mb = _mm512_add_epi64(mb, v16);
    }
    for (; i < count; i += 8u) {
        const size_t rem = count - i;
        const __mmask8 mask = (rem >= 8u) ? __mmask8{0xFFu} : static_cast<__mmask8>((1u << rem) - 1u);
        __m512i v0 = iv0, v1 = iv1, v2 = iv2, v3 = _mm512_xor_si512(iv3, ma);
        avx512_sipround(v0, v1, v2, v3);
        avx512_sipround(v0, v1, v2, v3);
        v0 = _mm512_xor_si512(v0, ma);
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
        ma = _mm512_add_epi64(ma, v8);
    }
}

static inline void avx512_siphash_pair_8(__m512i iv0, __m512i iv1, __m512i iv2, __m512i iv3,
                                         __m512i vb, __m512i vff,
                                         __m512i m0, __m512i m1,
                                         __m512i& out_lo, __m512i& out_hi) noexcept {
    __m512i a0 = iv0, a1 = iv1, a2 = iv2, a3 = _mm512_xor_si512(iv3, m0);
    __m512i b0 = iv0, b1 = iv1, b2 = iv2, b3 = _mm512_xor_si512(iv3, m1);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    a0 = _mm512_xor_si512(a0, m0); b0 = _mm512_xor_si512(b0, m1);
    a3 = _mm512_xor_si512(a3, vb); b3 = _mm512_xor_si512(b3, vb);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    a0 = _mm512_xor_si512(a0, vb); b0 = _mm512_xor_si512(b0, vb);
    a2 = _mm512_xor_si512(a2, vff); b2 = _mm512_xor_si512(b2, vff);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    avx512_sipround(a0, a1, a2, a3); avx512_sipround(b0, b1, b2, b3);
    out_lo = _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3));
    out_hi = _mm512_xor_si512(_mm512_xor_si512(b0, b1), _mm512_xor_si512(b2, b3));
}

static void avx512_gfni_sample_pc_support_retry0(uint64_t sup_k0,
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
    const __m512i iv0 = _mm512_set1_epi64(static_cast<long long>(0x736f6d6570736575ULL ^ sup_k0));
    const __m512i iv1 = _mm512_set1_epi64(static_cast<long long>(0x646f72616e646f6dULL ^ sup_k1));
    const __m512i iv2 = _mm512_set1_epi64(static_cast<long long>(0x6c7967656e657261ULL ^ sup_k0));
    const __m512i iv3 = _mm512_set1_epi64(static_cast<long long>(0x7465646279746573ULL ^ sup_k1));
    const __m512i vb  = _mm512_set1_epi64(static_cast<long long>(uint64_t{8u} << 56u));
    const __m512i vff = _mm512_set1_epi64(0xFFLL);
    const __m512i vhi_bit = _mm512_set1_epi64(static_cast<long long>(uint64_t{1u} << 32u));
    const __m512i vseq = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vone  = _mm512_set1_epi64(1);
    const __m512i v31   = _mm512_set1_epi64(31);

    size_t i = 0u;
    if (draw_w == 24u && max_supp_deg == 5u) {
        const uint64_t w_pow = uint64_t{1u} << 24u;
        const __m512i vmask = _mm512_set1_epi64(0xFFFFFFLL);
        const __m512i va = _mm512_set1_epi64(static_cast<long long>(a));
        const __m512i vsel1 = _mm512_set1_epi64(15);
        const __m512i vsel2 = _mm512_set1_epi64((k == 4096u) ? 19 : 20);

        const uint64_t R_tab[5][3] = {
            {a - 1u, a - 2u, a - 4u},
            {a,      a - 1u, a - 3u},
            {p - 2u, a,      a - 2u},
            {p - 1u, p - 1u, a - 1u},
            {p,      p,      a     },
        };
        const uint64_t T_tab[5][3] = {
            {w_pow % R_tab[0][0], w_pow % R_tab[0][1], w_pow % R_tab[0][2]},
            {w_pow % R_tab[1][0], w_pow % R_tab[1][1], w_pow % R_tab[1][2]},
            {w_pow % R_tab[2][0], w_pow % R_tab[2][1], w_pow % R_tab[2][2]},
            {w_pow % R_tab[3][0], w_pow % R_tab[3][1], w_pow % R_tab[3][2]},
            {w_pow % R_tab[4][0], w_pow % R_tab[4][1], w_pow % R_tab[4][2]},
        };

        for (; i + 8u <= count; i += 8u) {
            const __m512i ids = (pkt_ids != nullptr)
                ? _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pkt_ids + i)))
                : _mm512_add_epi64(_mm512_set1_epi64(static_cast<long long>(id_base + i)), vseq);
            __m512i lo, hi;
            avx512_siphash_pair_8(iv0, iv1, iv2, iv3, vb, vff, ids, _mm512_or_si512(ids, vhi_bit), lo, hi);

            const __m512i sel = _mm512_and_si512(lo, v31);
            const __mmask8 kc1 = _mm512_cmpge_epu64_mask(sel, vsel1);
            const __mmask8 kc2 = _mm512_cmpge_epu64_mask(sel, vsel2);

            auto sel3 = [&](uint64_t u0, uint64_t u1, uint64_t u2) noexcept -> __m512i {
                __m512i v = _mm512_mask_blend_epi64(kc1, _mm512_set1_epi64(static_cast<long long>(u0)),
                                                         _mm512_set1_epi64(static_cast<long long>(u1)));
                return _mm512_mask_blend_epi64(kc2, v, _mm512_set1_epi64(static_cast<long long>(u2)));
            };

            __mmask8 rej = 0u;
            __m512i c0, c1, c2, c3, c4;

            // Draw 0: base=0
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(lo, 5), vmask);
                const __m512i vR = sel3(R_tab[0][0], R_tab[0][1], R_tab[0][2]);
                const __m512i vT = sel3(T_tab[0][0], T_tab[0][1], T_tab[0][2]);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT);
                c0 = _mm512_srli_epi64(prod, 24);
            }
            // Draw 1: base=0
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(lo, 29), vmask);
                const __m512i vR = sel3(R_tab[1][0], R_tab[1][1], R_tab[1][2]);
                const __m512i vT = sel3(T_tab[1][0], T_tab[1][1], T_tab[1][2]);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_srli_epi64(prod, 24);
                const __mmask8 dup = _mm512_cmpeq_epi64_mask(pos, c0);
                c1 = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(vR, vone));
            }
            // Draw 2: base = (case0 ? a : 0)
            {
                const __m512i x = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(lo, 53),
                                                                   _mm512_slli_epi64(hi, 11)), vmask);
                const __m512i vR = sel3(R_tab[2][0], R_tab[2][1], R_tab[2][2]);
                const __m512i vT = sel3(T_tab[2][0], T_tab[2][1], T_tab[2][2]);
                const __m512i vB = _mm512_mask_blend_epi64(kc1, va, vzero);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_add_epi64(vB, _mm512_srli_epi64(prod, 24));
                const __mmask8 dup = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(pos, c0) |
                                                           _mm512_cmpeq_epi64_mask(pos, c1));
                c2 = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(_mm512_add_epi64(vB, vR), vone));
            }
            // Draw 3: base = (case2 ? 0 : a)
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(hi, 13), vmask);
                const __m512i vR = sel3(R_tab[3][0], R_tab[3][1], R_tab[3][2]);
                const __m512i vT = sel3(T_tab[3][0], T_tab[3][1], T_tab[3][2]);
                const __m512i vB = _mm512_mask_blend_epi64(kc2, va, vzero);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_add_epi64(vB, _mm512_srli_epi64(prod, 24));
                const __mmask8 dup = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(pos, c0) |
                                                           _mm512_cmpeq_epi64_mask(pos, c1) |
                                                           _mm512_cmpeq_epi64_mask(pos, c2));
                c3 = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(_mm512_add_epi64(vB, vR), vone));
            }
            // Draw 4: base = (case2 ? 0 : a)
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(hi, 37), vmask);
                const __m512i vR = sel3(R_tab[4][0], R_tab[4][1], R_tab[4][2]);
                const __m512i vT = sel3(T_tab[4][0], T_tab[4][1], T_tab[4][2]);
                const __m512i vB = _mm512_mask_blend_epi64(kc2, va, vzero);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_add_epi64(vB, _mm512_srli_epi64(prod, 24));
                const __mmask8 dup = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(pos, c0) |
                                                           _mm512_cmpeq_epi64_mask(pos, c1) |
                                                           _mm512_cmpeq_epi64_mask(pos, c2) |
                                                           _mm512_cmpeq_epi64_mask(pos, c3));
                c4 = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(_mm512_add_epi64(vB, vR), vone));
            }

            alignas(16) uint16_t s0[8], s1[8], s2[8], s3[8], s4[8];
            _mm_store_si128(reinterpret_cast<__m128i*>(s0), _mm512_cvtepi64_epi16(c0));
            _mm_store_si128(reinterpret_cast<__m128i*>(s1), _mm512_cvtepi64_epi16(c1));
            _mm_store_si128(reinterpret_cast<__m128i*>(s2), _mm512_cvtepi64_epi16(c2));
            _mm_store_si128(reinterpret_cast<__m128i*>(s3), _mm512_cvtepi64_epi16(c3));
            _mm_store_si128(reinterpret_cast<__m128i*>(s4), _mm512_cvtepi64_epi16(c4));
            uint16_t* dst = out_supp + i * 5u;
            for (uint32_t l = 0u; l < 8u; ++l) {
                dst[0] = s0[l]; dst[1] = s1[l]; dst[2] = s2[l]; dst[3] = s3[l]; dst[4] = s4[l];
                dst += 5u;
            }
            if (rej != 0u) {
                uint32_t rm = static_cast<uint32_t>(rej);
                while (rm != 0u) {
                    const uint32_t l = ctz64_fast(rm);
                    rm &= (rm - 1u);
                    out_reject_indices[rej_cnt++] = static_cast<uint32_t>(i + l);
                }
            }
        }
    } else if (draw_w == 20u && max_supp_deg == 6u) {
        const uint64_t w_pow = uint64_t{1u} << 20u;
        const __m512i vmask = _mm512_set1_epi64(0xFFFFFLL);
        const __m512i va = _mm512_set1_epi64(static_cast<long long>(a));
        const __m512i vsel1 = _mm512_set1_epi64(17);
        const __m512i vsel2 = _mm512_set1_epi64(20);
        const __m512i vffff = _mm512_set1_epi64(0xFFFFLL);

        const uint64_t R_tab[6][3] = {
            {a - 1u, a - 2u, a - 5u},
            {a,      a - 1u, a - 4u},
            {p - 3u, a,      a - 3u},
            {p - 2u, p - 1u, a - 2u},
            {p - 1u, p,      a - 1u},
            {p,      1u,     a     },
        };
        const uint64_t T_tab[6][3] = {
            {w_pow % R_tab[0][0], w_pow % R_tab[0][1], w_pow % R_tab[0][2]},
            {w_pow % R_tab[1][0], w_pow % R_tab[1][1], w_pow % R_tab[1][2]},
            {w_pow % R_tab[2][0], w_pow % R_tab[2][1], w_pow % R_tab[2][2]},
            {w_pow % R_tab[3][0], w_pow % R_tab[3][1], w_pow % R_tab[3][2]},
            {w_pow % R_tab[4][0], w_pow % R_tab[4][1], w_pow % R_tab[4][2]},
            {w_pow % R_tab[5][0], 0u,                  w_pow % R_tab[5][2]},
        };

        for (; i + 8u <= count; i += 8u) {
            const __m512i ids = (pkt_ids != nullptr)
                ? _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pkt_ids + i)))
                : _mm512_add_epi64(_mm512_set1_epi64(static_cast<long long>(id_base + i)), vseq);
            __m512i lo, hi;
            avx512_siphash_pair_8(iv0, iv1, iv2, iv3, vb, vff, ids, _mm512_or_si512(ids, vhi_bit), lo, hi);

            const __m512i sel = _mm512_and_si512(lo, v31);
            const __mmask8 kc1 = _mm512_cmpge_epu64_mask(sel, vsel1);
            const __mmask8 kc2 = _mm512_cmpge_epu64_mask(sel, vsel2);
            const __mmask8 k_only5 = static_cast<__mmask8>(kc1 & (~kc2));

            auto sel3 = [&](uint64_t u0, uint64_t u1, uint64_t u2) noexcept -> __m512i {
                __m512i v = _mm512_mask_blend_epi64(kc1, _mm512_set1_epi64(static_cast<long long>(u0)),
                                                         _mm512_set1_epi64(static_cast<long long>(u1)));
                return _mm512_mask_blend_epi64(kc2, v, _mm512_set1_epi64(static_cast<long long>(u2)));
            };

            __mmask8 rej = 0u;
            __m512i c0, c1, c2, c3, c4, c5;
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(lo, 5), vmask);
                const __m512i vR = sel3(R_tab[0][0], R_tab[0][1], R_tab[0][2]);
                const __m512i vT = sel3(T_tab[0][0], T_tab[0][1], T_tab[0][2]);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT);
                c0 = _mm512_srli_epi64(prod, 20);
            }
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(lo, 25), vmask);
                const __m512i vR = sel3(R_tab[1][0], R_tab[1][1], R_tab[1][2]);
                const __m512i vT = sel3(T_tab[1][0], T_tab[1][1], T_tab[1][2]);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_srli_epi64(prod, 20);
                c1 = _mm512_mask_blend_epi64(_mm512_cmpeq_epi64_mask(pos, c0), pos, _mm512_sub_epi64(vR, vone));
            }
            {
                const __m512i x = _mm512_and_si512(_mm512_or_si512(_mm512_srli_epi64(lo, 45),
                                                                   _mm512_slli_epi64(hi, 19)), vmask);
                const __m512i vR = sel3(R_tab[2][0], R_tab[2][1], R_tab[2][2]);
                const __m512i vT = sel3(T_tab[2][0], T_tab[2][1], T_tab[2][2]);
                const __m512i vB = _mm512_mask_blend_epi64(kc1, va, vzero);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_add_epi64(vB, _mm512_srli_epi64(prod, 20));
                const __mmask8 dup = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(pos, c0) |
                                                           _mm512_cmpeq_epi64_mask(pos, c1));
                c2 = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(_mm512_add_epi64(vB, vR), vone));
            }
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(hi, 1), vmask);
                const __m512i vR = sel3(R_tab[3][0], R_tab[3][1], R_tab[3][2]);
                const __m512i vT = sel3(T_tab[3][0], T_tab[3][1], T_tab[3][2]);
                const __m512i vB = _mm512_mask_blend_epi64(kc2, va, vzero);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_add_epi64(vB, _mm512_srli_epi64(prod, 20));
                const __mmask8 dup = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(pos, c0) |
                                                           _mm512_cmpeq_epi64_mask(pos, c1) |
                                                           _mm512_cmpeq_epi64_mask(pos, c2));
                c3 = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(_mm512_add_epi64(vB, vR), vone));
            }
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(hi, 21), vmask);
                const __m512i vR = sel3(R_tab[4][0], R_tab[4][1], R_tab[4][2]);
                const __m512i vT = sel3(T_tab[4][0], T_tab[4][1], T_tab[4][2]);
                const __m512i vB = _mm512_mask_blend_epi64(kc2, va, vzero);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_add_epi64(vB, _mm512_srli_epi64(prod, 20));
                const __mmask8 dup = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(pos, c0) |
                                                           _mm512_cmpeq_epi64_mask(pos, c1) |
                                                           _mm512_cmpeq_epi64_mask(pos, c2) |
                                                           _mm512_cmpeq_epi64_mask(pos, c3));
                c4 = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(_mm512_add_epi64(vB, vR), vone));
            }
            {
                const __m512i x = _mm512_and_si512(_mm512_srli_epi64(hi, 41), vmask);
                const __m512i vR = sel3(R_tab[5][0], R_tab[5][1], R_tab[5][2]);
                const __m512i vT = sel3(T_tab[5][0], T_tab[5][1], T_tab[5][2]);
                const __m512i vB = _mm512_mask_blend_epi64(kc1, va, vzero);
                const __m512i prod = _mm512_mul_epu32(x, vR);
                rej = static_cast<__mmask8>(rej | _mm512_cmplt_epu64_mask(_mm512_and_si512(prod, vmask), vT));
                const __m512i pos = _mm512_add_epi64(vB, _mm512_srli_epi64(prod, 20));
                const __mmask8 dup = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(pos, c0) |
                                                           _mm512_cmpeq_epi64_mask(pos, c1) |
                                                           _mm512_cmpeq_epi64_mask(pos, c2) |
                                                           _mm512_cmpeq_epi64_mask(pos, c3) |
                                                           _mm512_cmpeq_epi64_mask(pos, c4));
                const __m512i c5_raw = _mm512_mask_blend_epi64(dup, pos, _mm512_sub_epi64(_mm512_add_epi64(vB, vR), vone));
                c5 = _mm512_mask_blend_epi64(k_only5, c5_raw, vffff);
            }

            alignas(16) uint16_t s0[8], s1[8], s2[8], s3[8], s4[8], s5[8];
            _mm_store_si128(reinterpret_cast<__m128i*>(s0), _mm512_cvtepi64_epi16(c0));
            _mm_store_si128(reinterpret_cast<__m128i*>(s1), _mm512_cvtepi64_epi16(c1));
            _mm_store_si128(reinterpret_cast<__m128i*>(s2), _mm512_cvtepi64_epi16(c2));
            _mm_store_si128(reinterpret_cast<__m128i*>(s3), _mm512_cvtepi64_epi16(c3));
            _mm_store_si128(reinterpret_cast<__m128i*>(s4), _mm512_cvtepi64_epi16(c4));
            _mm_store_si128(reinterpret_cast<__m128i*>(s5), _mm512_cvtepi64_epi16(c5));
            uint16_t* dst = out_supp + i * 6u;
            for (uint32_t l = 0u; l < 8u; ++l) {
                dst[0] = s0[l]; dst[1] = s1[l]; dst[2] = s2[l];
                dst[3] = s3[l]; dst[4] = s4[l]; dst[5] = s5[l];
                dst += 6u;
            }
            if (rej != 0u) {
                uint32_t rm = static_cast<uint32_t>(rej);
                while (rm != 0u) {
                    const uint32_t l = ctz64_fast(rm);
                    rm &= (rm - 1u);
                    out_reject_indices[rej_cnt++] = static_cast<uint32_t>(i + l);
                }
            }
        }
    }

    // Scalar tail / fallback for remaining packets (chunked <= 8 so 2*rem <= 16 fits msgs[16]!)
    while (i < count) {
        const size_t rem = (count - i < 8u) ? (count - i) : 8u;
        uint64_t msgs[16];
        uint64_t outs[16];
        for (size_t b = 0u; b < rem; ++b) {
            const uint32_t id = (pkt_ids != nullptr)
                ? pkt_ids[i + b]
                : (id_base + static_cast<uint32_t>(i + b));
            msgs[2u * b + 0u] = static_cast<uint64_t>(id);
            msgs[2u * b + 1u] = static_cast<uint64_t>(id) | (uint64_t{1u} << 32u);
        }
        avx512_gfni_siphash24_batch(sup_k0, sup_k1, msgs, outs, 2u * rem);
        const uint64_t w_pow = uint64_t{1u} << draw_w;
        const uint64_t w_mask = w_pow - 1u;
        const uint32_t bases[2] = {0u, a};
        const uint32_t pops[2]  = {a, p};
        for (size_t b = 0u; b < rem; ++b) {
            const uint64_t lo = outs[2u * b + 0u];
            const uint64_t hi = outs[2u * b + 1u];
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
            uint16_t* dst = out_supp + (i + b) * max_supp_deg;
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
                    if (r_mod < (w_pow % R_t)) {
                        ok = false;
                        break;
                    }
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
                out_reject_indices[rej_cnt++] = static_cast<uint32_t>(i + b);
            }
        }
        i += rem;
    }
    *out_reject_count = rej_cnt;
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
    const uint32_t pkt_count = plan->pkt_count;
    const bool deg5 = (plan->rx_offsets == nullptr && plan->max_supp_deg == 5u);

    // Register-accumulating unmasked fast paths for all canonical u_words (K=1024/4096/16384)!
    if (u_words == 5u) {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = plan->C[step];
            const uint16_t row = plan->O[step];
            __m256i a0 = _mm256_setzero_si256();
            uint64_t a4 = 0u;
            if (deg5 && row < pkt_count) {
                const uint16_t* cs = plan->rx_supp + static_cast<size_t>(row) * 5u;
                const uint64_t* s0 = F + static_cast<size_t>(cs[0]) * 5u;
                const uint64_t* s1 = F + static_cast<size_t>(cs[1]) * 5u;
                const uint64_t* s2 = F + static_cast<size_t>(cs[2]) * 5u;
                const uint64_t* s3 = F + static_cast<size_t>(cs[3]) * 5u;
                const __m256i t0 = _mm256_ternarylogic_epi64(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2)), 0x96);
                a0 = _mm256_xor_si256(t0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3)));
                a4 = s0[4] ^ s1[4] ^ s2[4] ^ s3[4];
            } else {
                const uint16_t* rcols = nullptr;
                uint32_t rlen = 0u;
                avx512_get_plan_row(*plan, row, &rcols, &rlen);
                const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
                for (uint32_t t = 0u; t < non_piv; ++t) {
                    const uint64_t* src = F + static_cast<size_t>(rcols[t]) * 5u;
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                    a4 ^= src[4];
                }
            }
            uint64_t* dst = F + static_cast<size_t>(piv_col) * 5u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), a0);
            dst[4] = a4;
        }
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx512_get_plan_row(*plan, row, &rcols, &rlen);
            __m256i a0 = _mm256_setzero_si256();
            uint64_t a4 = 0u;
            for (uint32_t t = 0u; t < rlen; ++t) {
                const uint64_t* src = F + static_cast<size_t>(rcols[t]) * 5u;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                a4 ^= src[4];
            }
            uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(hrow), a0);
            hrow[4] = a4;
            hrow[5u + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
        }
        return;
    }

    if (u_words == 6u) {
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = plan->C[step];
            const uint16_t row = plan->O[step];
            __m256i a0 = _mm256_setzero_si256();
            __m128i a1 = _mm_setzero_si128();
            if (deg5 && row < pkt_count) {
                const uint16_t* cs = plan->rx_supp + static_cast<size_t>(row) * 5u;
                const uint64_t* s0 = F + static_cast<size_t>(cs[0]) * 6u;
                const uint64_t* s1 = F + static_cast<size_t>(cs[1]) * 6u;
                const uint64_t* s2 = F + static_cast<size_t>(cs[2]) * 6u;
                const uint64_t* s3 = F + static_cast<size_t>(cs[3]) * 6u;
                const __m256i t0 = _mm256_ternarylogic_epi64(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2)), 0x96);
                a0 = _mm256_xor_si256(t0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3)));
                const __m128i u0 = _mm_ternarylogic_epi64(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + 4u)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + 4u)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + 4u)), 0x96);
                a1 = _mm_xor_si128(u0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3 + 4u)));
            } else {
                const uint16_t* rcols = nullptr;
                uint32_t rlen = 0u;
                avx512_get_plan_row(*plan, row, &rcols, &rlen);
                const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
                for (uint32_t t = 0u; t < non_piv; ++t) {
                    const uint64_t* src = F + static_cast<size_t>(rcols[t]) * 6u;
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src)));
                    a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4u)));
                }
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

    if (u_words >= 9u && u_words <= 13u) {
        // K=16384 hot path (u_words=10..13): 1 ZMM + tail registers (zero RMW storms!)
        const uint32_t tail = u_words - 8u;
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = plan->C[step];
            const uint16_t row = plan->O[step];
            __m512i a0 = _mm512_setzero_si512();
            __m256i a1 = _mm256_setzero_si256();
            __m128i a1x = _mm_setzero_si128();
            uint64_t alast = 0u;
            if (deg5 && row < pkt_count) {
                const uint16_t* cs = plan->rx_supp + static_cast<size_t>(row) * 5u;
                const uint64_t* s0 = F + static_cast<size_t>(cs[0]) * u_words;
                const uint64_t* s1 = F + static_cast<size_t>(cs[1]) * u_words;
                const uint64_t* s2 = F + static_cast<size_t>(cs[2]) * u_words;
                const uint64_t* s3 = F + static_cast<size_t>(cs[3]) * u_words;
                const __m512i t0 = _mm512_ternarylogic_epi64(
                    _mm512_loadu_si512(s0), _mm512_loadu_si512(s1), _mm512_loadu_si512(s2), 0x96);
                a0 = _mm512_xor_si512(t0, _mm512_loadu_si512(s3));
                if (tail >= 4u) {
                    const __m256i u0 = _mm256_ternarylogic_epi64(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 8u)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 8u)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + 8u)), 0x96);
                    a1 = _mm256_xor_si256(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + 8u)));
                    if (tail == 5u) alast = s0[12] ^ s1[12] ^ s2[12] ^ s3[12];
                } else {
                    if (tail >= 2u) {
                        const __m128i u0 = _mm_ternarylogic_epi64(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + 8u)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + 8u)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + 8u)), 0x96);
                        a1x = _mm_xor_si128(u0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3 + 8u)));
                    }
                    if ((tail & 1u) != 0u) {
                        const uint32_t lw = u_words - 1u;
                        alast = s0[lw] ^ s1[lw] ^ s2[lw] ^ s3[lw];
                    }
                }
            } else {
                const uint16_t* rcols = nullptr;
                uint32_t rlen = 0u;
                avx512_get_plan_row(*plan, row, &rcols, &rlen);
                const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
                for (uint32_t t = 0u; t < non_piv; ++t) {
                    const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
                    a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(src));
                    if (tail >= 4u) {
                        a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 8u)));
                        if (tail == 5u) alast ^= src[12];
                    } else {
                        if (tail >= 2u) {
                            a1x = _mm_xor_si128(a1x, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8u)));
                        }
                        if ((tail & 1u) != 0u) alast ^= src[u_words - 1u];
                    }
                }
            }
            uint64_t* dst = F + static_cast<size_t>(piv_col) * u_words;
            _mm512_storeu_si512(dst, a0);
            if (tail >= 4u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8u), a1);
                if (tail == 5u) dst[12] = alast;
            } else {
                if (tail >= 2u) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8u), a1x);
                if ((tail & 1u) != 0u) dst[u_words - 1u] = alast;
            }
        }
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx512_get_plan_row(*plan, row, &rcols, &rlen);
            __m512i a0 = _mm512_setzero_si512();
            __m256i a1 = _mm256_setzero_si256();
            __m128i a1x = _mm_setzero_si128();
            uint64_t alast = 0u;
            for (uint32_t t = 0u; t < rlen; ++t) {
                const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
                a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(src));
                if (tail >= 4u) {
                    a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 8u)));
                    if (tail == 5u) alast ^= src[12];
                } else {
                    if (tail >= 2u) {
                        a1x = _mm_xor_si128(a1x, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8u)));
                    }
                    if ((tail & 1u) != 0u) alast ^= src[u_words - 1u];
                }
            }
            uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
            _mm512_storeu_si512(hrow, a0);
            if (tail >= 4u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(hrow + 8u), a1);
                if (tail == 5u) hrow[12] = alast;
            } else {
                if (tail >= 2u) _mm_storeu_si128(reinterpret_cast<__m128i*>(hrow + 8u), a1x);
                if ((tail & 1u) != 0u) hrow[u_words - 1u] = alast;
            }
            hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
        }
        return;
    }

    if (u_words <= 4u) {
        // K=1024 hot path (u_words = 2..4): register-accumulated!
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint16_t piv_col = plan->C[step];
            const uint16_t row = plan->O[step];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx512_get_plan_row(*plan, row, &rcols, &rlen);
            const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
            if (u_words == 3u) {
                __m128i a0 = _mm_setzero_si128();
                uint64_t a2 = 0u;
                for (uint32_t t = 0u; t < non_piv; ++t) {
                    const uint64_t* src = F + static_cast<size_t>(rcols[t]) * 3u;
                    a0 = _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
                    a2 ^= src[2];
                }
                uint64_t* dst = F + static_cast<size_t>(piv_col) * 3u;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), a0);
                dst[2] = a2;
            } else if (u_words == 4u) {
                __m256i a0 = _mm256_setzero_si256();
                for (uint32_t t = 0u; t < non_piv; ++t) {
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(F + static_cast<size_t>(rcols[t]) * 4u)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(F + static_cast<size_t>(piv_col) * 4u), a0);
            } else {
                uint64_t* dst = F + static_cast<size_t>(piv_col) * u_words;
                for (uint32_t t = 0u; t < non_piv; ++t) {
                    const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
                    for (uint32_t w = 0u; w < u_words; ++w) dst[w] ^= src[w];
                }
            }
        }
        for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
            const uint16_t row = plan->O[p0 + m_idx];
            const uint16_t* rcols = nullptr;
            uint32_t rlen = 0u;
            avx512_get_plan_row(*plan, row, &rcols, &rlen);
            uint64_t* hrow = H_aug + static_cast<size_t>(m_idx) * row_words;
            if (u_words == 3u) {
                __m128i a0 = _mm_setzero_si128();
                uint64_t a2 = 0u;
                for (uint32_t t = 0u; t < rlen; ++t) {
                    const uint64_t* src = F + static_cast<size_t>(rcols[t]) * 3u;
                    a0 = _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
                    a2 ^= src[2];
                }
                _mm_storeu_si128(reinterpret_cast<__m128i*>(hrow), a0);
                hrow[2] = a2;
            } else if (u_words == 4u) {
                __m256i a0 = _mm256_setzero_si256();
                for (uint32_t t = 0u; t < rlen; ++t) {
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(F + static_cast<size_t>(rcols[t]) * 4u)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(hrow), a0);
            } else {
                for (uint32_t t = 0u; t < rlen; ++t) {
                    const uint64_t* src = F + static_cast<size_t>(rcols[t]) * u_words;
                    for (uint32_t w = 0u; w < u_words; ++w) hrow[w] ^= src[w];
                }
            }
            hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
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

static inline void avx512_xor_copy_u64_words(uint64_t* dst, const uint64_t* a, const uint64_t* b, uint32_t words) noexcept {
    uint32_t w = 0u;
    for (; w + 8u <= words; w += 8u) {
        _mm512_storeu_si512(dst + w, _mm512_xor_si512(_mm512_loadu_si512(a + w), _mm512_loadu_si512(b + w)));
    }
    if (w + 4u <= words) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + w)),
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + w))));
        w += 4u;
    }
    if (w + 2u <= words) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + w),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + w)),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + w))));
        w += 2u;
    }
    if (w < words) dst[w] = a[w] ^ b[w];
}

static uint32_t avx512_gfni_m4ri_rref(uint64_t* H_aug,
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
                    if ((H_aug[static_cast<size_t>(r) * row_words + cw] & cb) != 0u) {
                        piv = r;
                        break;
                    }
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
                    if (bit_val != 0u) {
                        piv = r;
                        break;
                    }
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
                    avx512_xor_u64_words(cur + w_start, pr + w_start, rem_w);
                }
            }
            for (uint32_t p = 0u; p < blk_cnt; ++p) {
                uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + p) * row_words;
                if ((pr[cw] & cb) != 0u) {
                    avx512_xor_u64_words(pr + w_start, cur + w_start, rem_w);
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

        // Build 2^{blk_cnt} M4RI table via Gray code (1 XOR per entry, only [w_start..row_words)!)
        const uint32_t rem_w = row_words - w_start;
        const uint32_t tbl_sz = uint32_t{1u} << blk_cnt;
        std::memset(m4ri_tbl, 0, static_cast<size_t>(rem_w) * sizeof(uint64_t));
        uint32_t prev_g = 0u;
        for (uint32_t idx = 1u; idx < tbl_sz; ++idx) {
            const uint32_t cur_g = idx ^ (idx >> 1u);
            const uint32_t bit = ctz64_fast(idx);
            const uint64_t* pr = H_aug + static_cast<size_t>(blk_row_start + bit) * row_words + w_start;
            avx512_xor_copy_u64_words(
                m4ri_tbl + static_cast<size_t>(cur_g) * rem_w,
                m4ri_tbl + static_cast<size_t>(prev_g) * rem_w,
                pr, rem_w);
            prev_g = cur_g;
        }

        // Sweep all rows outside [blk_row_start .. blk_row_start + blk_cnt)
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
                    if (nib != 0u) {
                        avx512_xor_u64_words(rr + w_start, m4ri_tbl + static_cast<size_t>(nib) * rem_w, rem_w);
                    }
                }
            } else {
                uint32_t cws[6], css[6];
                for (uint32_t b = 0u; b < blk_cnt; ++b) {
                    cws[b] = blk_cols[b] >> 6u;
                    css[b] = blk_cols[b] & 63u;
                }
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    uint64_t* rr = H_aug + static_cast<size_t>(r) * row_words;
                    uint32_t nib = 0u;
                    for (uint32_t b = 0u; b < blk_cnt; ++b) {
                        nib |= static_cast<uint32_t>((rr[cws[b]] >> css[b]) & 1u) << b;
                    }
                    if (nib != 0u) {
                        avx512_xor_u64_words(rr + w_start, m4ri_tbl + static_cast<size_t>(nib) * rem_w, rem_w);
                    }
                }
            }
        };
        sweep_range(0u, blk_row_start);
        sweep_range(blk_row_end, q);
    }
    return rank_r;
}

static void avx512_gfni_reverse_tag_prop_96(const SparseStripPlan* plan,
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
        st128(tt + c, _mm_ternarylogic_epi64(a, b, d, 0x96));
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
        avx512_get_plan_row(*plan, row, &rcols, &rlen);
        const uint32_t non_piv = (rlen > 0u) ? (rlen - 1u) : 0u;
        for (uint32_t t = 0u; t < non_piv; ++t) {
            xor128(rcols[t], tj);
        }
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

static bool avx512_execute_pencil_64_panels_inline(const PencilSchedule* sched,
                                                   const PencilGfniPanels* panels,
                                                   const uint64_t* orig_A,
                                                   const uint64_t* orig_B,
                                                   const uint8_t* rhs_h_x64,
                                                   uint8_t* out_x_f_x64,
                                                   uint8_t* scratch64) noexcept {
    if (panels == nullptr || panels->valid == 0u || sched->valid == 0u ||
        sched->f_cols == 0u || (sched->h_rows & 7u) != 0u || sched->h_rows > 48u) {
        return avx512_execute_pencil_64_inline(sched, orig_A, orig_B, rhs_h_x64, out_x_f_x64, scratch64);
    }
    const uint32_t h = sched->h_rows;
    const uint32_t f = sched->f_cols;
    const uint32_t num_rec = sched->num_rec;
    const uint32_t m = sched->core_dim;
    const uint32_t h_blk = panels->h_blk;
    const uint32_t m_blk = panels->m_blk;
    const uint32_t f_blk = panels->f_blk;
    const __m512i vpoly = _mm512_set1_epi64(0x1B);
    const __m512i vzero = _mm512_setzero_si512();

    uint8_t* r_cur = scratch64;
    uint8_t* y_buf = scratch64 + static_cast<size_t>(h_blk) * 512u;
    alignas(64) uint8_t x_tmp[6u * 512u];

    std::memcpy(r_cur, rhs_h_x64, static_cast<size_t>(h) * 64u);

    // 1. Forward recursive RHS eliminations (only if singular B')
    for (uint32_t k = 0u; k < num_rec; ++k) {
        const __m512i pv = _mm512_load_si512(r_cur + static_cast<size_t>(sched->rec_piv_row[k]) * 64u);
        uint64_t em = sched->row_map[k];
        while (em != 0u) {
            const uint32_t r = ctz64_fast(em);
            em &= (em - 1u);
            uint8_t* dst = r_cur + static_cast<size_t>(r) * 64u;
            _mm512_store_si512(dst, _mm512_xor_si512(_mm512_load_si512(dst), pv));
        }
    }

    // 2. Solve Krylov core of dimension m using 8x8 GFNI panels (3x fewer ZMM loads!)
    if (m > 0u) {
        uint8_t* l_src = (num_rec == 0u) ? r_cur : x_tmp;
        if (num_rec > 0u) {
            std::memcpy(x_tmp, r_cur, static_cast<size_t>(h) * 64u);
        }
        for (uint32_t bj = 0u; bj < h_blk; ++bj) {
            avx512_transpose_8x64_inline(l_src + static_cast<size_t>(bj) * 512u);
        }
        avx512_gfni_panel_matvec_impl(y_buf, l_src, panels->L_panels, m_blk, h_blk, false);
        for (uint32_t bi = 0u; bi < m_blk; ++bi) {
            avx512_transpose_8x64_inline(y_buf + static_cast<size_t>(bi) * 512u);
        }

        for (uint32_t ci = sched->num_chains; ci > 0u; --ci) {
            const KrylovChain& ch = sched->chains[ci - 1u];
            const uint64_t dep_mask = ch.desc & kMask48;
            const uint32_t start = static_cast<uint32_t>((ch.desc >> 48u) & 0x3Fu);
            const uint32_t len   = static_cast<uint32_t>((ch.desc >> 54u) & 0x3Fu);

            __m512i acc = _mm512_load_si512(y_buf + static_cast<size_t>(start + len - 1u) * 64u);
            for (uint32_t j = len - 1u; j > 0u; --j) {
                const __m512i rj = _mm512_load_si512(y_buf + static_cast<size_t>(start + j - 1u) * 64u);
                acc = _mm512_xor_si512(avx512_gf64_xt_vec(acc, vpoly), rj);
            }
            const __m512i u_last = avx512_gf64_mul_vec(acc, ch.p_theta_inv, vpoly);

            uint64_t earlier = dep_mask & ((uint64_t{1u} << start) - 1u);
            while (earlier != 0u) {
                const uint32_t i = ctz64_fast(earlier);
                earlier &= (earlier - 1u);
                uint8_t* dst = y_buf + static_cast<size_t>(i) * 64u;
                _mm512_store_si512(dst, _mm512_xor_si512(_mm512_load_si512(dst), u_last));
            }

            __m512i u_cur = u_last;
            for (uint32_t j = len - 1u; j > 0u; --j) {
                uint8_t* slot_j = y_buf + static_cast<size_t>(start + j) * 64u;
                __m512i next_u = _mm512_xor_si512(_mm512_load_si512(slot_j), avx512_gf64_xt_vec(u_cur, vpoly));
                if (((dep_mask >> (start + j)) & 1u) != 0u) {
                    next_u = _mm512_xor_si512(next_u, u_last);
                }
                _mm512_store_si512(slot_j, u_cur);
                u_cur = next_u;
            }
            _mm512_store_si512(y_buf + static_cast<size_t>(start) * 64u, u_cur);
        }

        const uint32_t m_pad = m_blk * 8u;
        for (uint32_t z = m; z < m_pad; ++z) {
            _mm512_store_si512(y_buf + static_cast<size_t>(z) * 64u, vzero);
        }
        for (uint32_t bj = 0u; bj < m_blk; ++bj) {
            avx512_transpose_8x64_inline(y_buf + static_cast<size_t>(bj) * 512u);
        }
        // Compute x_tmp_tr = W_panels * y_tr (exact transposed x[0..f-1], zero-padded to f_blk*8!)
        avx512_gfni_panel_matvec_impl(x_tmp, y_buf, panels->W_panels, f_blk, m_blk, false);
        if (num_rec == 0u) {
            // Fastpath (99% of cases): x_tmp is ALREADY transposed for Step 4 A/B verify!
            avx512_gfni_panel_matvec_impl(r_cur, x_tmp, panels->A_panels, h_blk, f_blk, false);
            avx512_gfni_panel_matvec_impl(y_buf, x_tmp, panels->B_panels, h_blk, f_blk, false);
            for (uint32_t bj = 0u; bj < f_blk; ++bj) {
                avx512_transpose_8x64_inline(x_tmp + static_cast<size_t>(bj) * 512u);
            }
            std::memcpy(out_x_f_x64, x_tmp, static_cast<size_t>(f) * 64u);
            for (uint32_t bi = 0u; bi < h_blk; ++bi) {
                avx512_transpose_8x64_inline(r_cur + static_cast<size_t>(bi) * 512u);
                avx512_transpose_8x64_inline(y_buf + static_cast<size_t>(bi) * 512u);
            }
            __m512i err_or = vzero;
            for (uint32_t r = 0u; r < h; ++r) {
                const __m512i vr = _mm512_loadu_si512(rhs_h_x64 + static_cast<size_t>(r) * 64u);
                const __m512i va = _mm512_load_si512(r_cur + static_cast<size_t>(r) * 64u);
                const __m512i vb = avx512_gf64_xt_vec(_mm512_load_si512(y_buf + static_cast<size_t>(r) * 64u), vpoly);
                err_or = _mm512_or_si512(err_or, _mm512_ternarylogic_epi64(vr, va, vb, 0x96));
            }
            return _mm512_test_epi64_mask(err_or, err_or) == 0u;
        }
        for (uint32_t bj = 0u; bj < f_blk; ++bj) {
            avx512_transpose_8x64_inline(x_tmp + static_cast<size_t>(bj) * 512u);
        }
        std::memcpy(out_x_f_x64, x_tmp, static_cast<size_t>(f) * 64u);
    } else {
        std::memset(out_x_f_x64, 0, static_cast<size_t>(f) * 64u);
    }

    // 3. Reverse recursive back-substitution (when num_rec > 0)
    for (uint32_t k = num_rec; k > 0u; --k) {
        const uint32_t step = k - 1u;
        __m512i alpha = _mm512_load_si512(r_cur + static_cast<size_t>(sched->rec_piv_row[step]) * 64u);
        uint64_t am = sched->upper_A[step];
        while (am != 0u) {
            const uint32_t c = ctz64_fast(am);
            am &= (am - 1u);
            alpha = _mm512_xor_si512(alpha, _mm512_loadu_si512(out_x_f_x64 + static_cast<size_t>(c) * 64u));
        }
        uint64_t bm = sched->upper_B[step];
        if (bm != 0u) {
            __m512i bacc = vzero;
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

    // 4. Verify ALL h original equations via GFNI A_panels & B_panels
    std::memcpy(x_tmp, out_x_f_x64, static_cast<size_t>(f) * 64u);
    const uint32_t f_pad = f_blk * 8u;
    for (uint32_t z = f; z < f_pad; ++z) {
        _mm512_store_si512(x_tmp + static_cast<size_t>(z) * 64u, vzero);
    }
    for (uint32_t bj = 0u; bj < f_blk; ++bj) {
        avx512_transpose_8x64_inline(x_tmp + static_cast<size_t>(bj) * 512u);
    }
    avx512_gfni_panel_matvec_impl(r_cur, x_tmp, panels->A_panels, h_blk, f_blk, false);
    avx512_gfni_panel_matvec_impl(y_buf, x_tmp, panels->B_panels, h_blk, f_blk, false);
    for (uint32_t bi = 0u; bi < h_blk; ++bi) {
        avx512_transpose_8x64_inline(r_cur + static_cast<size_t>(bi) * 512u);
        avx512_transpose_8x64_inline(y_buf + static_cast<size_t>(bi) * 512u);
    }
    __m512i err_or = vzero;
    for (uint32_t r = 0u; r < h; ++r) {
        const __m512i vr = _mm512_loadu_si512(rhs_h_x64 + static_cast<size_t>(r) * 64u);
        const __m512i va = _mm512_load_si512(r_cur + static_cast<size_t>(r) * 64u);
        const __m512i vb = avx512_gf64_xt_vec(_mm512_load_si512(y_buf + static_cast<size_t>(r) * 64u), vpoly);
        err_or = _mm512_or_si512(err_or, _mm512_ternarylogic_epi64(vr, va, vb, 0x96));
    }
    return _mm512_test_epi64_mask(err_or, err_or) == 0u;
}

static bool avx512_gfni_execute_pencil_64_panels(const PencilSchedule* sched,
                                                 const PencilGfniPanels* panels,
                                                 const uint64_t* orig_A,
                                                 const uint64_t* orig_B,
                                                 const uint8_t* rhs_h_x64,
                                                 uint8_t* out_x_f_x64,
                                                 uint8_t* scratch64) noexcept {
    return avx512_execute_pencil_64_panels_inline(sched, panels, orig_A, orig_B, rhs_h_x64, out_x_f_x64, scratch64);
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
    const bool reidx = (plan.reindexed_d_stripe != 0u);

    if (plan.piv4_cols != nullptr && reidx && strip_len == 64u) {
        // Ultra-hot reindexed deg-5 path: SEQUENTIAL d_stripe[step*64] writes, SEQUENTIAL tag_coords_3,
        // 2-op vpternlogq(0x96) XOR tree, and tuned software prefetch on random input_ptrs[O[step+16]]!
        const uint16_t* p4 = plan.piv4_cols;
        const uint16_t* runs = plan.piv_run_lens;
        const uint32_t num_runs = plan.num_piv_runs;
        const bool large_n = (plan.n > 6000u);

        if (fused_buckets != nullptr) {
            uint8_t* b0 = fused_buckets;
            uint8_t* b1 = fused_buckets + static_cast<size_t>(plan.m) * 64u;
            uint8_t* b2 = fused_buckets + static_cast<size_t>(2u * plan.m) * 64u;
            const uint8_t* tc_ptr = plan.tag_coords_3;
            uint32_t step = 0u;
            if (!large_n) {
                for (uint32_t run = 0u; run < num_runs; ++run) {
                    const uint32_t end_step = step + runs[run];
                    const uint32_t pf_end = (end_step > 16u) ? (end_step - 16u) : 0u;
                    for (; step < pf_end; ++step) {
                        _mm_prefetch(reinterpret_cast<const char*>(input_ptrs[O[step + 16u]] + off), _MM_HINT_T0);
                        const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u);
                        const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u);
                        const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u);
                        const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u);
                        p4 += 4u;
                        const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                        const __m512i vin = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                        const __m512i acc = _mm512_ternarylogic_epi64(t0, v3, vin, 0x96);
                        _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc_ptr[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc_ptr[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc_ptr[2]) * 64u;
                        tc_ptr += 3u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                    }
                    for (; step < end_step; ++step) {
                        const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u);
                        const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u);
                        const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u);
                        const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u);
                        p4 += 4u;
                        const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                        const __m512i vin = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                        const __m512i acc = _mm512_ternarylogic_epi64(t0, v3, vin, 0x96);
                        _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc_ptr[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc_ptr[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc_ptr[2]) * 64u;
                        tc_ptr += 3u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                    }
                    if (step < p0) {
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
                        _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc_ptr[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc_ptr[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc_ptr[2]) * 64u;
                        tc_ptr += 3u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                        ++step;
                    }
                }
            } else {
                for (uint32_t run = 0u; run < num_runs; ++run) {
                    const uint32_t end_step = step + runs[run];
                    const uint32_t pf_end = (end_step > 24u) ? (end_step - 24u) : 0u;
                    for (; step < pf_end; ++step) {
                        _mm_prefetch(reinterpret_cast<const char*>(input_ptrs + O[step + 24u]), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(input_ptrs[O[step + 16u]] + off), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[24]) * 64u), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[25]) * 64u), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[26]) * 64u), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[27]) * 64u), _MM_HINT_T0);
                        const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u);
                        const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u);
                        const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u);
                        const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u);
                        p4 += 4u;
                        const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                        const __m512i vin = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                        const __m512i acc = _mm512_ternarylogic_epi64(t0, v3, vin, 0x96);
                        _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc_ptr[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc_ptr[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc_ptr[2]) * 64u;
                        tc_ptr += 3u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                    }
                    for (; step < end_step; ++step) {
                        const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u);
                        const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u);
                        const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u);
                        const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u);
                        p4 += 4u;
                        const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                        const __m512i vin = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                        const __m512i acc = _mm512_ternarylogic_epi64(t0, v3, vin, 0x96);
                        _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc_ptr[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc_ptr[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc_ptr[2]) * 64u;
                        tc_ptr += 3u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                    }
                    if (step < p0) {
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
                        _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                        uint8_t* p0_b = b0 + static_cast<size_t>(tc_ptr[0]) * 64u;
                        uint8_t* p1_b = b1 + static_cast<size_t>(tc_ptr[1]) * 64u;
                        uint8_t* p2_b = b2 + static_cast<size_t>(tc_ptr[2]) * 64u;
                        tc_ptr += 3u;
                        _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                        _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                        _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                        ++step;
                    }
                }
            }
            return;
        }
        uint32_t step = 0u;
        if (!large_n) {
            for (uint32_t run = 0u; run < num_runs; ++run) {
                const uint32_t end_step = step + runs[run];
                const uint32_t pf_end = (end_step > 17u) ? (end_step - 17u) : 0u;
                for (; step + 1u < pf_end; step += 2u) {
                    _mm_prefetch(reinterpret_cast<const char*>(input_ptrs[O[step + 16u]] + off), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(input_ptrs[O[step + 17u]] + off), _MM_HINT_T0);
                    const __m512i vin0 = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                    const __m512i vin1 = _mm512_loadu_si512(input_ptrs[O[step + 1u]] + off);
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u), 0x96);
                    _mm512_store_si512(
                        d_stripe + static_cast<size_t>(step) * 64u,
                        _mm512_ternarylogic_epi64(
                            t0, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u), vin0, 0x96));
                    const __m512i t1 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[4]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[5]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[6]) * 64u), 0x96);
                    _mm512_store_si512(
                        d_stripe + static_cast<size_t>(step + 1u) * 64u,
                        _mm512_ternarylogic_epi64(
                            t1, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[7]) * 64u), vin1, 0x96));
                    p4 += 8u;
                }
                for (; step < end_step; ++step) {
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u), 0x96);
                    const __m512i vin = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                    _mm512_store_si512(
                        d_stripe + static_cast<size_t>(step) * 64u,
                        _mm512_ternarylogic_epi64(
                            t0, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u), vin, 0x96));
                    p4 += 4u;
                }
                if (step < p0) {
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
                    _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                    ++step;
                }
            }
        } else {
            for (uint32_t run = 0u; run < num_runs; ++run) {
                const uint32_t end_step = step + runs[run];
                const uint32_t pf_end = (end_step > 24u) ? (end_step - 24u) : 0u;
                for (; step < pf_end; ++step) {
                    _mm_prefetch(reinterpret_cast<const char*>(input_ptrs + O[step + 24u]), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(input_ptrs[O[step + 16u]] + off), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[24]) * 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[25]) * 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[26]) * 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(p4[27]) * 64u), _MM_HINT_T0);
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u), 0x96);
                    const __m512i vin = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                    _mm512_store_si512(
                        d_stripe + static_cast<size_t>(step) * 64u,
                        _mm512_ternarylogic_epi64(
                            t0, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u), vin, 0x96));
                    p4 += 4u;
                }
                for (; step < end_step; ++step) {
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u), 0x96);
                    const __m512i vin = _mm512_loadu_si512(input_ptrs[O[step]] + off);
                    _mm512_store_si512(
                        d_stripe + static_cast<size_t>(step) * 64u,
                        _mm512_ternarylogic_epi64(
                            t0, _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u), vin, 0x96));
                    p4 += 4u;
                }
                if (step < p0) {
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
                    _mm512_store_si512(d_stripe + static_cast<size_t>(step) * 64u, acc);
                    ++step;
                }
            }
        }
        return;
    }

    if (plan.piv4_cols != nullptr) {
        // Ordered deg-5 pivot tape (strip_len < 64 OR non-reindexed)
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
                const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
                const uint16_t row = O[step];
                const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[0]) * 64u);
                const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[1]) * 64u);
                const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[2]) * 64u);
                const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(p4[3]) * 64u);
                p4 += 4u;
                const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                const __m512i vin = load_strip_u512(input_ptrs[row] + off, strip_len);
                const __m512i acc = _mm512_ternarylogic_epi64(t0, v3, vin, 0x96);
                _mm512_store_si512(d_stripe + static_cast<size_t>(dst_slot) * 64u, acc);
                if (b0 != nullptr) {
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(dst_slot) * 3u;
                    uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                    uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                    uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                    _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                    _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                    _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
                }
            }
            if (step < p0) {
                const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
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
                _mm512_store_si512(d_stripe + static_cast<size_t>(dst_slot) * 64u, acc);
                if (b0 != nullptr) {
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(dst_slot) * 3u;
                    uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                    uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                    uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                    _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                    _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                    _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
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
        if (plan.max_supp_deg == 5u) {
            for (uint32_t step = 0u; step < p0; ++step) {
                const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
                const uint16_t row = O[step];
                __m512i acc;
                if (row < pkt_count) {
                    const uint16_t* cs = rx_supp + static_cast<size_t>(row) * 5u;
                    const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u);
                    const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u);
                    const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u);
                    const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u);
                    const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                    acc = _mm512_ternarylogic_epi64(t0, v3, _mm512_loadu_si512(input_ptrs[row] + off), 0x96);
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
                _mm512_store_si512(d_stripe + static_cast<size_t>(dst_slot) * 64u, acc);
                if (b0 != nullptr) {
                    const uint8_t* tc = tag_coords_3 + static_cast<size_t>(dst_slot) * 3u;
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
        // Hot path for K=1024 (max_supp_deg == 6, sentinel 0xFFFF in slot 5 marks deg 5)
        for (uint32_t step = 0u; step < p0; ++step) {
            const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
            const uint16_t row = O[step];
            __m512i acc;
            if (row < pkt_count) {
                const uint16_t* cs = rx_supp + static_cast<size_t>(row) * 6u;
                const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u);
                const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u);
                const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u);
                const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u);
                const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                acc = _mm512_ternarylogic_epi64(t0, v3, _mm512_loadu_si512(input_ptrs[row] + off), 0x96);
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
            _mm512_store_si512(d_stripe + static_cast<size_t>(dst_slot) * 64u, acc);
            if (b0 != nullptr) {
                const uint8_t* tc = tag_coords_3 + static_cast<size_t>(dst_slot) * 3u;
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

    // General path (strip_len < 64 OR variable-CSR rx_offsets)
    for (uint32_t step = 0u; step < p0; ++step) {
        const uint32_t dst_slot = reidx ? step : static_cast<uint32_t>(C[step]);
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
        _mm512_store_si512(d_stripe + static_cast<size_t>(dst_slot) * 64u, acc);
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
    const bool reidx = (plan->reindexed_d_stripe != 0u);
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vpoly = _mm512_set1_epi64(0x1B);

    // 1. Zero inactive slots in d_stripe and compute d_P forward along sparse pivots.
    //    ALWAYS fuse 3-bucket heavy scatter into shared_stage (which is >= m3_blk*512 and 100% free
    //    during Step 1!) for ALL K=1024/4096/16384 and ALL t in {0, 1, 2} (chk_blk <= 1)!
    if (reidx) {
        for (uint32_t i = p0; i < plan->n; ++i) {
            _mm512_store_si512(d_stripe + static_cast<size_t>(i) * 64u, vzero);
        }
    } else {
        for (uint32_t i = 0u; i < u; ++i) {
            _mm512_store_si512(d_stripe + static_cast<size_t>(plan->C[p0 + i]) * 64u, vzero);
        }
    }
    const bool fuse_buckets =
        (plan->chk_blk <= 1u && plan->rx_offsets == nullptr && strip_len == 64u);
    const size_t m3_padded = static_cast<size_t>(plan->m3_blk) * 8u;
    if (fuse_buckets) {
        for (size_t i = 0u; i < m3_padded; ++i) {
            _mm512_store_si512(shared_stage + i * 64u, vzero);
        }
        avx512_run_sparse_pivots(*plan, input_ptrs, off, strip_len, d_stripe, shared_stage);
        for (uint32_t bj = 0u; bj < plan->m3_blk; ++bj) {
            avx512_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        avx512_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, h2_blk, plan->m3_blk, false);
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
                const __m512i vin = (strip_len == 64u)
                    ? _mm512_loadu_si512(input_ptrs[row] + off)
                    : load_strip_u512(input_ptrs[row] + off, strip_len);
                const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(r5[0]) * 64u);
                const __m512i v1 = _mm512_load_si512(d_stripe + static_cast<size_t>(r5[1]) * 64u);
                const __m512i v2 = _mm512_load_si512(d_stripe + static_cast<size_t>(r5[2]) * 64u);
                const __m512i v3 = _mm512_load_si512(d_stripe + static_cast<size_t>(r5[3]) * 64u);
                const __m512i v4 = _mm512_load_si512(d_stripe + static_cast<size_t>(r5[4]) * 64u);
                r5 += 5u;
                const __m512i t0 = _mm512_ternarylogic_epi64(v0, v1, v2, 0x96);
                const __m512i t1 = _mm512_ternarylogic_epi64(v3, v4, vin, 0x96);
                acc = _mm512_xor_si512(t0, t1);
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
            alignas(64) uint8_t chk_stack[512];
            uint8_t* chk_dst = (fuse_buckets && plan->chk_blk <= 1u) ? chk_stack : ab_buf;
            avx512_gfni_panel_matvec_impl(chk_dst, shared_stage, plan->Q_bot_panels, plan->chk_blk, plan->q_blk, false);
            const size_t chk_rows = static_cast<size_t>(plan->chk_blk) * 8u;
            __m512i err = vzero;
            for (size_t i = 0u; i < chk_rows; ++i) {
                err = _mm512_or_si512(err, _mm512_load_si512(chk_dst + i * 64u));
            }
            if (_mm512_test_epi64_mask(err, err) != 0u) {
                return false;
            }
        }
        if (plan->r_blk > 0u) {
            avx512_gfni_panel_matvec_impl(w_buf, shared_stage, plan->Q_top_panels, plan->r_blk, plan->q_blk, false);
        }
    }

    // 3. Unpacked 3-bucket heavy projection (only when !fuse_buckets, e.g. strip_len < 64)
    if (!fuse_buckets) {
        for (size_t i = 0u; i < m3_padded; ++i) {
            _mm512_store_si512(shared_stage + i * 64u, vzero);
        }
        uint8_t* b0 = shared_stage;
        uint8_t* b1 = shared_stage + static_cast<size_t>(m) * 64u;
        uint8_t* b2 = shared_stage + static_cast<size_t>(2u * m) * 64u;
        const uint8_t* tag_coords_3 = plan->tag_coords_3;
        if (reidx) {
            for (uint32_t step = 0u; step < p0; ++step) {
                const __m512i v = _mm512_load_si512(d_stripe + static_cast<size_t>(step) * 64u);
                const uint8_t* tc = tag_coords_3 + static_cast<size_t>(step) * 3u;
                uint8_t* p0_b = b0 + static_cast<size_t>(tc[0]) * 64u;
                uint8_t* p1_b = b1 + static_cast<size_t>(tc[1]) * 64u;
                uint8_t* p2_b = b2 + static_cast<size_t>(tc[2]) * 64u;
                _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), v));
                _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), v));
                _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), v));
            }
        } else {
            const uint16_t* C = plan->C;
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

    // 4. Solve h x free_f Krylov pencil & verify all h equations (GFNI panel-accelerated!)
    if (!avx512_execute_pencil_64_panels_inline(
            plan->pencil, plan->pencil_panels, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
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
    if (reidx) {
        uint8_t* dst_p = d_stripe + static_cast<size_t>(p0) * 64u;
        for (uint32_t i = 0u; i < plan->rank_r; ++i) {
            _mm512_store_si512(dst_p + static_cast<size_t>(i) * 64u,
                               _mm512_load_si512(w_buf + static_cast<size_t>(i) * 64u));
        }
        uint8_t* dst_f = dst_p + static_cast<size_t>(plan->rank_r) * 64u;
        for (uint32_t c = 0u; c < plan->free_f; ++c) {
            _mm512_store_si512(dst_f + static_cast<size_t>(c) * 64u,
                               _mm512_load_si512(if_buf + static_cast<size_t>(c) * 64u));
        }
    } else {
        for (uint32_t i = 0u; i < plan->rank_r; ++i) {
            _mm512_store_si512(d_stripe + static_cast<size_t>(plan->C[p0 + plan->piv_cols[i]]) * 64u,
                               _mm512_load_si512(w_buf + static_cast<size_t>(i) * 64u));
        }
        for (uint32_t c = 0u; c < plan->free_f; ++c) {
            _mm512_store_si512(d_stripe + static_cast<size_t>(plan->C[p0 + plan->free_cols[c]]) * 64u,
                               _mm512_load_si512(if_buf + static_cast<size_t>(c) * 64u));
        }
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
            if (dst_indices == nullptr) {
                size_t i = 0u;
                const size_t pf_lim = (count > 14u) ? (count - 14u) : 0u;
                for (; i + 1u < pf_lim; i += 2u) {
                    _mm_prefetch(reinterpret_cast<const char*>(dst_ptrs[i + 12u] + off), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(dst_ptrs[i + 13u] + off), _MM_HINT_T0);
                    const uint16_t* c0 = emit_cols + i * 5u;
                    const uint16_t* c1 = c0 + 5u;
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[2]) * 64u), 0x96);
                    const __m512i t1 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[2]) * 64u), 0x96);
                    const __m512i a0 = _mm512_ternarylogic_epi64(
                        t0,
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[3]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[4]) * 64u), 0x96);
                    const __m512i a1 = _mm512_ternarylogic_epi64(
                        t1,
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[3]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[4]) * 64u), 0x96);
                    _mm512_storeu_si512(dst_ptrs[i] + off, a0);
                    _mm512_storeu_si512(dst_ptrs[i + 1u] + off, a1);
                }
                for (; i < count; ++i) {
                    const uint16_t* cs = emit_cols + i * 5u;
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u), 0x96);
                    const __m512i acc = _mm512_ternarylogic_epi64(
                        t0,
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u), 0x96);
                    _mm512_storeu_si512(dst_ptrs[i] + off, acc);
                }
            } else {
                size_t i = 0u;
                const size_t pf_lim = (count > 14u) ? (count - 14u) : 0u;
                for (; i + 1u < pf_lim; i += 2u) {
                    _mm_prefetch(reinterpret_cast<const char*>(dst_ptrs[dst_indices[i + 12u]] + off), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(dst_ptrs[dst_indices[i + 13u]] + off), _MM_HINT_T0);
                    const uint16_t* c0 = emit_cols + i * 5u;
                    const uint16_t* c1 = c0 + 5u;
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[2]) * 64u), 0x96);
                    const __m512i t1 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[2]) * 64u), 0x96);
                    const __m512i a0 = _mm512_ternarylogic_epi64(
                        t0,
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[3]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c0[4]) * 64u), 0x96);
                    const __m512i a1 = _mm512_ternarylogic_epi64(
                        t1,
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[3]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(c1[4]) * 64u), 0x96);
                    _mm512_storeu_si512(dst_ptrs[dst_indices[i]] + off, a0);
                    _mm512_storeu_si512(dst_ptrs[dst_indices[i + 1u]] + off, a1);
                }
                for (; i < count; ++i) {
                    const uint16_t* cs = emit_cols + i * 5u;
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u), 0x96);
                    const __m512i acc = _mm512_ternarylogic_epi64(
                        t0,
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u), 0x96);
                    _mm512_storeu_si512(dst_ptrs[dst_indices[i]] + off, acc);
                }
            }
        } else {
            size_t i = 0u;
            for (; i + 1u < count; i += 2u) {
                const uint16_t* c0 = emit_cols + i * 5u;
                const uint16_t* c1 = c0 + 5u;
                const __m512i t0 = _mm512_ternarylogic_epi64(
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c0[0]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c0[1]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c0[2]) * 64u), 0x96);
                const __m512i t1 = _mm512_ternarylogic_epi64(
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c1[0]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c1[1]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c1[2]) * 64u), 0x96);
                const __m512i a0 = _mm512_ternarylogic_epi64(
                    t0,
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c0[3]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c0[4]) * 64u), 0x96);
                const __m512i a1 = _mm512_ternarylogic_epi64(
                    t1,
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c1[3]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(c1[4]) * 64u), 0x96);
                const size_t s0 = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
                const size_t s1 = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i + 1u]) : (i + 1u);
                _mm512_storeu_si512(dst_base + s0 * dst_stride + off, a0);
                _mm512_storeu_si512(dst_base + s1 * dst_stride + off, a1);
            }
            if (i < count) {
                const uint16_t* cs = emit_cols + i * 5u;
                const __m512i t0 = _mm512_ternarylogic_epi64(
                    _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u), 0x96);
                const __m512i acc = _mm512_ternarylogic_epi64(
                    t0,
                    _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u), 0x96);
                const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
                _mm512_storeu_si512(dst_base + slot * dst_stride + off, acc);
            }
        }
        return;
    }

    if (strip_len == 64u && max_supp_deg == 6u && dst_ptrs != nullptr) {
        for (size_t i = 0u; i < count; ++i) {
            const uint16_t* cs = emit_cols + i * 6u;
            const __m512i t0 = _mm512_ternarylogic_epi64(
                _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u),
                _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u),
                _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u), 0x96);
            __m512i acc = _mm512_ternarylogic_epi64(
                t0,
                _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u),
                _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u), 0x96);
            if (cs[5] != 0xFFFFu) {
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[5]) * 64u));
            }
            const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
            _mm512_storeu_si512(dst_ptrs[slot] + off, acc);
        }
        return;
    }

    for (size_t i = 0u; i < count; ++i) {
        const uint16_t* cs = emit_cols + i * max_supp_deg;
        const __m512i t0 = _mm512_ternarylogic_epi64(
            _mm512_load_si512(d_stripe + static_cast<size_t>(cs[0]) * 64u),
            _mm512_load_si512(d_stripe + static_cast<size_t>(cs[1]) * 64u),
            _mm512_load_si512(d_stripe + static_cast<size_t>(cs[2]) * 64u), 0x96);
        __m512i acc = _mm512_ternarylogic_epi64(
            t0,
            _mm512_load_si512(d_stripe + static_cast<size_t>(cs[3]) * 64u),
            _mm512_load_si512(d_stripe + static_cast<size_t>(cs[4]) * 64u), 0x96);
        if (max_supp_deg == 6u && cs[5] != 0xFFFFu) {
            acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(cs[5]) * 64u));
        }
        const size_t slot = (dst_indices != nullptr) ? static_cast<size_t>(dst_indices[i]) : i;
        uint8_t* dst = (dst_ptrs != nullptr) ? dst_ptrs[slot] : (dst_base + slot * dst_stride);
        store_strip_u512(dst + off, acc, strip_len);
    }
}

static constexpr uint64_t kAvx512S5PascalIso = UINT64_C(0xFFAACC88F0A0C080);

static constexpr uint8_t avx512_s5_gf8_mul(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) r = static_cast<uint8_t>(r ^ a);
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>((a << 1u) ^ (hi ? 0x1Du : 0u));
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

struct Avx512S5Gf8Tables {
    uint8_t mul20[256]{};
    uint8_t mul6c[256]{};  // alpha^2 * x (= 0x74 * x in 0x11D)
    uint8_t iso[256]{};
    uint64_t mul_mat[256]{};
};

static consteval Avx512S5Gf8Tables make_avx512_s5_gf8_tables() noexcept {
    Avx512S5Gf8Tables t{};
    const uint8_t alpha2 = avx512_s5_gf8_mul(0x20u, 0x20u);
    for (uint32_t x = 0u; x < 256u; ++x) {
        const uint8_t bx = static_cast<uint8_t>(x);
        t.mul20[x] = avx512_s5_gf8_mul(bx, 0x20u);
        t.mul6c[x] = avx512_s5_gf8_mul(bx, alpha2);
        uint8_t mapped = 0u;
        for (int out_bit = 0; out_bit < 8; ++out_bit) {
            const uint8_t row = static_cast<uint8_t>((kAvx512S5PascalIso >> (8 * (7 - out_bit))) & 0xFFu);
            uint8_t v = static_cast<uint8_t>(row & bx);
            v = static_cast<uint8_t>(v ^ (v >> 4u));
            v = static_cast<uint8_t>(v ^ (v >> 2u));
            mapped = static_cast<uint8_t>(mapped | static_cast<uint8_t>(((v ^ (v >> 1u)) & 1u) << out_bit));
        }
        t.iso[x] = mapped;
        uint8_t cols[8]{};
        for (int k = 0; k < 8; ++k) {
            cols[k] = avx512_s5_gf8_mul(bx, static_cast<uint8_t>(1u << k));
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

static constexpr Avx512S5Gf8Tables kAvx512S5Gf8 = make_avx512_s5_gf8_tables();
static_assert(kAvx512S5Gf8.mul20[0x20u] == 0x74u && kAvx512S5Gf8.mul6c[1u] == 0x74u,
              "0x11D alpha^2 must be 0x74");

static inline __m512i avx512_s5_bcast_mat(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<long long>(kAvx512S5Gf8.mul_mat[c]));
}

static inline uint16_t avx512_s5_pack2_iso(uint8_t x0, uint8_t x1) noexcept {
    return static_cast<uint16_t>(kAvx512S5Gf8.iso[x0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(kAvx512S5Gf8.iso[x1]) << 8u);
}

static inline __m512i avx512_bcast128_shuf(const __m128i lane) noexcept {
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
    const uint8_t b1_20 = kAvx512S5Gf8.mul20[b1];
    const __m512i v_iso = _mm512_set1_epi64(static_cast<long long>(kAvx512S5PascalIso));
    const __m512i k_dir = _mm512_set1_epi16(static_cast<short>(avx512_s5_pack2_iso(b0, b01)));
    const __m512i k_crs = _mm512_set1_epi16(static_cast<short>(avx512_s5_pack2_iso(b1_20, b1)));
    const __m512i shuf16 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i), v_iso, 0);
        const __m512i d = _mm512_loadu_si512(dst + i);
        const __m512i p = _mm512_gf2p8affine_epi64_epi8(
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(v, k_dir),
                             _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs)),
            v_iso, 0);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d, p));
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(km, src + i), v_iso, 0);
        const __m512i d = _mm512_maskz_loadu_epi8(km, dst + i);
        const __m512i p = _mm512_gf2p8affine_epi64_epi8(
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(v, k_dir),
                             _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs)),
            v_iso, 0);
        _mm512_mask_storeu_epi8(dst + i, km, _mm512_xor_si512(d, p));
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
    const uint8_t b1_20 = kAvx512S5Gf8.mul20[b1];
    const __m512i v_iso = _mm512_set1_epi64(static_cast<long long>(kAvx512S5PascalIso));
    const __m512i k_dir = _mm512_set1_epi16(static_cast<short>(avx512_s5_pack2_iso(b0, b01)));
    const __m512i k_crs = _mm512_set1_epi16(static_cast<short>(avx512_s5_pack2_iso(b1_20, b1)));
    const __m512i shuf16 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(dst + i), v_iso, 0);
        const __m512i p = _mm512_gf2p8affine_epi64_epi8(
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(v, k_dir),
                             _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs)),
            v_iso, 0);
        _mm512_storeu_si512(dst + i, p);
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(km, dst + i), v_iso, 0);
        const __m512i p = _mm512_gf2p8affine_epi64_epi8(
            _mm512_xor_si512(_mm512_gf2p8mul_epi8(v, k_dir),
                             _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, shuf16), k_crs)),
            v_iso, 0);
        _mm512_mask_storeu_epi8(dst + i, km, p);
    }
}

static inline int avx512_pack4_u8(uint8_t x0, uint8_t x1, uint8_t x2, uint8_t x3) noexcept {
    const uint32_t u = static_cast<uint32_t>(kAvx512S5Gf8.iso[x0]) |
                       (static_cast<uint32_t>(kAvx512S5Gf8.iso[x1]) << 8u) |
                       (static_cast<uint32_t>(kAvx512S5Gf8.iso[x2]) << 16u) |
                       (static_cast<uint32_t>(kAvx512S5Gf8.iso[x3]) << 24u);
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
    const uint8_t c0 = kAvx512S5Gf8.mul6c[b3];
    const uint8_t c1 = kAvx512S5Gf8.mul20[static_cast<uint8_t>(b2 ^ b3)];
    const __m512i v_iso = _mm512_set1_epi64(static_cast<long long>(kAvx512S5PascalIso));
    const __m512i k0 = _mm512_set1_epi32(avx512_pack4_u8(b0, static_cast<uint8_t>(b0 ^ b1),
                                                         static_cast<uint8_t>(b0 ^ b2),
                                                         static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3)));
    const __m512i k1 = _mm512_set1_epi32(avx512_pack4_u8(kAvx512S5Gf8.mul20[b1], b1,
                                                         kAvx512S5Gf8.mul20[static_cast<uint8_t>(b1 ^ b3)],
                                                         static_cast<uint8_t>(b1 ^ b3)));
    const __m512i k2 = _mm512_set1_epi32(avx512_pack4_u8(c0, static_cast<uint8_t>(c0 ^ c1),
                                                         b2, static_cast<uint8_t>(b2 ^ b3)));
    const __m512i k3 = _mm512_set1_epi32(avx512_pack4_u8(kAvx512S5Gf8.mul20[c1], c1,
                                                         kAvx512S5Gf8.mul20[b3], b3));
    const __m512i sh1 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    const __m512i sh2 = avx512_bcast128_shuf(_mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
    const __m512i sh3 = avx512_bcast128_shuf(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(src + i), v_iso, 0);
        const __m512i d = _mm512_loadu_si512(dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i prod = _mm512_gf2p8affine_epi64_epi8(
            _mm512_ternarylogic_epi64(_mm512_xor_si512(p0, p1), p2, p3, 0x96), v_iso, 0);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d, prod));
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(km, src + i), v_iso, 0);
        const __m512i d = _mm512_maskz_loadu_epi8(km, dst + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i prod = _mm512_gf2p8affine_epi64_epi8(
            _mm512_ternarylogic_epi64(_mm512_xor_si512(p0, p1), p2, p3, 0x96), v_iso, 0);
        _mm512_mask_storeu_epi8(dst + i, km, _mm512_xor_si512(d, prod));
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
    const uint8_t c0 = kAvx512S5Gf8.mul6c[b3];
    const uint8_t c1 = kAvx512S5Gf8.mul20[static_cast<uint8_t>(b2 ^ b3)];
    const __m512i v_iso = _mm512_set1_epi64(static_cast<long long>(kAvx512S5PascalIso));
    const __m512i k0 = _mm512_set1_epi32(avx512_pack4_u8(b0, static_cast<uint8_t>(b0 ^ b1),
                                                         static_cast<uint8_t>(b0 ^ b2),
                                                         static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3)));
    const __m512i k1 = _mm512_set1_epi32(avx512_pack4_u8(kAvx512S5Gf8.mul20[b1], b1,
                                                         kAvx512S5Gf8.mul20[static_cast<uint8_t>(b1 ^ b3)],
                                                         static_cast<uint8_t>(b1 ^ b3)));
    const __m512i k2 = _mm512_set1_epi32(avx512_pack4_u8(c0, static_cast<uint8_t>(c0 ^ c1),
                                                         b2, static_cast<uint8_t>(b2 ^ b3)));
    const __m512i k3 = _mm512_set1_epi32(avx512_pack4_u8(kAvx512S5Gf8.mul20[c1], c1,
                                                         kAvx512S5Gf8.mul20[b3], b3));
    const __m512i sh1 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    const __m512i sh2 = avx512_bcast128_shuf(_mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
    const __m512i sh3 = avx512_bcast128_shuf(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_loadu_si512(dst + i), v_iso, 0);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i t0 = _mm512_xor_si512(p0, p1);
        _mm512_storeu_si512(dst + i,
                            _mm512_gf2p8affine_epi64_epi8(_mm512_ternarylogic_epi64(t0, p2, p3, 0x96), v_iso, 0));
    }
    if (i < n) {
        const __mmask64 km = (uint64_t{1u} << (n - i)) - 1u;
        const __m512i v = _mm512_gf2p8affine_epi64_epi8(_mm512_maskz_loadu_epi8(km, dst + i), v_iso, 0);
        const __m512i p0 = _mm512_gf2p8mul_epi8(v, k0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh1), k1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh2), k2);
        const __m512i p3 = _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v, sh3), k3);
        const __m512i t0 = _mm512_xor_si512(p0, p1);
        _mm512_mask_storeu_epi8(dst + i, km,
                                _mm512_gf2p8affine_epi64_epi8(_mm512_ternarylogic_epi64(t0, p2, p3, 0x96), v_iso, 0));
    }
}

// ============================================================================
// Cycle-2 Coarse P32 SIMD Leaves (AVX-512 + GFNI + VPCLMULQDQ, 0 ZMM Spills)
// ============================================================================

static inline uint32_t avx512_p32_raw_toe(const uint64_t* xi, uint32_t pos) noexcept {
    const uint32_t w = pos >> 6u;
    const uint32_t b = pos & 63u;
    const uint64_t lo = xi[w];
    const uint64_t hi = xi[w + 1u];
    return static_cast<uint32_t>((b == 0u) ? lo : ((lo >> b) | (hi << (64u - b))));
}

static inline uint32_t avx512_p32_raw_qtoe(const uint64_t* xi, uint32_t pos) noexcept {
    const uint32_t t = avx512_p32_raw_toe(xi, pos);
    return (pos >= 8u) ? (t ^ avx512_p32_raw_toe(xi, pos - 8u)) : t;
}

static inline uint32_t avx512_bitrev32(uint32_t x) noexcept {
    x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
    x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4u) | ((x >> 4u) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
    return (x << 16u) | (x >> 16u);
}

static inline void avx512_transpose_8x64_regs(__m512i& r0, __m512i& r1, __m512i& r2, __m512i& r3,
                                              __m512i& r4, __m512i& r5, __m512i& r6, __m512i& r7) noexcept {
    const __m512i m55 = _mm512_set1_epi8(0x55);
    const __m512i m33 = _mm512_set1_epi8(0x33);
    const __m512i m0F = _mm512_set1_epi8(0x0F);
    __m512i t;
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r0, 1), r1, m55, 0x28);
    r1 = _mm512_xor_si512(r1, t); r0 = _mm512_xor_si512(r0, _mm512_slli_epi16(t, 1));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r2, 1), r3, m55, 0x28);
    r3 = _mm512_xor_si512(r3, t); r2 = _mm512_xor_si512(r2, _mm512_slli_epi16(t, 1));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r4, 1), r5, m55, 0x28);
    r5 = _mm512_xor_si512(r5, t); r4 = _mm512_xor_si512(r4, _mm512_slli_epi16(t, 1));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r6, 1), r7, m55, 0x28);
    r7 = _mm512_xor_si512(r7, t); r6 = _mm512_xor_si512(r6, _mm512_slli_epi16(t, 1));

    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r0, 2), r2, m33, 0x28);
    r2 = _mm512_xor_si512(r2, t); r0 = _mm512_xor_si512(r0, _mm512_slli_epi16(t, 2));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r1, 2), r3, m33, 0x28);
    r3 = _mm512_xor_si512(r3, t); r1 = _mm512_xor_si512(r1, _mm512_slli_epi16(t, 2));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r4, 2), r6, m33, 0x28);
    r6 = _mm512_xor_si512(r6, t); r4 = _mm512_xor_si512(r4, _mm512_slli_epi16(t, 2));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r5, 2), r7, m33, 0x28);
    r7 = _mm512_xor_si512(r7, t); r5 = _mm512_xor_si512(r5, _mm512_slli_epi16(t, 2));

    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r0, 4), r4, m0F, 0x28);
    r4 = _mm512_xor_si512(r4, t); r0 = _mm512_xor_si512(r0, _mm512_slli_epi16(t, 4));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r1, 4), r5, m0F, 0x28);
    r5 = _mm512_xor_si512(r5, t); r1 = _mm512_xor_si512(r1, _mm512_slli_epi16(t, 4));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r2, 4), r6, m0F, 0x28);
    r6 = _mm512_xor_si512(r6, t); r2 = _mm512_xor_si512(r2, _mm512_slli_epi16(t, 4));
    t = _mm512_ternarylogic_epi64(_mm512_srli_epi16(r3, 4), r7, m0F, 0x28);
    r7 = _mm512_xor_si512(r7, t); r3 = _mm512_xor_si512(r3, _mm512_slli_epi16(t, 4));
}

static void avx512_gfni_p32_symbolic_f_and_h(const P32DecodeStripPlan* plan,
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

    // Locate where Z_J = [J .. J+31] sit inside C[p0 .. p0 + u - 1]
    uint32_t zj_pos[32];
    uint32_t zj_present = 0u;
    for (uint32_t i = 0u; i < u; ++i) {
        const uint32_t c = C[p0 + i];
        if (c >= J && c < J + 32u) {
            const uint32_t b = c - J;
            zj_pos[b] = i;
            zj_present |= (uint32_t{1u} << b);
        }
    }
    bool zj_contig = false;
    uint32_t zj_off = 0u;
    if (zj_present == 0xFFFFFFFFu && zj_pos[0] + 32u <= u) {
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
        if (((zj_present >> b) & 1u) != 0u && zj_pos[b] >= slab_lo && zj_pos[b] < slab_hi) {
            zj_in_slab = true;
            break;
        }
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
            uint32_t rm = r_mask & zj_present;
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
                const uint16_t tag3 = p[3];
                if (tag3 != 0xFFFFu) {
                    if (tag3 != 0xFFFEu) {
                        avx512_xor_u64_words(dst, F + static_cast<size_t>(tag3) * sw, sw);
                        if (p[4] != 0xFFFFu) {
                            avx512_xor_u64_words(dst, F + static_cast<size_t>(p[4]) * sw, sw);
                        }
                    }
                } else {
                    uint32_t gmask = static_cast<uint32_t>(p[0] & 0xFFu);
                    const uint32_t blk_base = pid & ~7u;
                    while (gmask != 0u) {
                        const uint32_t bit_j = ctz64_fast(gmask);
                        gmask &= (gmask - 1u);
                        const uint32_t pos = P0[blk_base + bit_j];
                        const uint16_t c0 = L[pos];
                        if (c0 != piv_col) {
                            avx512_xor_u64_words(dst, F + static_cast<size_t>(c0) * sw, sw);
                        }
                        if (pos >= 8u) {
                            const uint16_t c1 = L[pos - 8u];
                            if (c1 != piv_col) {
                                avx512_xor_u64_words(dst, F + static_cast<size_t>(c1) * sw, sw);
                            }
                        }
                    }
                }
                if (zj_in_slab) {
                    const uint32_t raw_acc = static_cast<uint32_t>(p[1]) | (static_cast<uint32_t>(p[2]) << 16u);
                    if (raw_acc != 0u) {
                        inject_zj_mask(dst, avx512_bitrev32(raw_acc));
                    }
                }
            } else {
                const uint64_t* s0 = F + static_cast<size_t>(p[0]) * sw;
                const uint64_t* s1 = F + static_cast<size_t>(p[1]) * sw;
                const uint64_t* s2 = F + static_cast<size_t>(p[2]) * sw;
                const uint64_t* s3 = F + static_cast<size_t>(p[3]) * sw;
                uint32_t w = 0u;
                for (; w + 8u <= sw; w += 8u) {
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(s0 + w), _mm512_loadu_si512(s1 + w), _mm512_loadu_si512(s2 + w), 0x96);
                    _mm512_storeu_si512(
                        dst + w, _mm512_ternarylogic_epi64(_mm512_loadu_si512(dst + w), t0, _mm512_loadu_si512(s3 + w), 0x96));
                }
                for (; w < sw; ++w) dst[w] ^= s0[w] ^ s1[w] ^ s2[w] ^ s3[w];
                if (max_supp_deg == 6u && p[5] != 0xFFFFu) {
                    avx512_xor_u64_words(dst, F + static_cast<size_t>(p[4]) * sw, sw);
                }
            }
        } else {
            const uint32_t pr = row - pkt_count;
            const uint32_t beg = pre_off[pr];
            const uint32_t end = pre_off[pr + 1u];
            if (end > beg) {
                const uint32_t last = end - 1u;
                for (uint32_t idx = beg; idx < last; ++idx) {
                    avx512_xor_u64_words(dst, F + static_cast<size_t>(pre_cols[idx]) * sw, sw);
                }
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
                while (gmask != 0u) {
                    const uint32_t bit_j = ctz64_fast(gmask);
                    gmask &= (gmask - 1u);
                    const uint32_t pos = P0[blk_base + bit_j];
                    avx512_xor_u64_words(hdst, F + static_cast<size_t>(L[pos]) * sw, sw);
                    if (pos >= 8u) {
                        avx512_xor_u64_words(hdst, F + static_cast<size_t>(L[pos - 8u]) * sw, sw);
                    }
                }
                if (zj_in_slab) {
                    const uint32_t raw_acc = static_cast<uint32_t>(p[1]) | (static_cast<uint32_t>(p[2]) << 16u);
                    if (raw_acc != 0u) {
                        inject_zj_mask(hdst, avx512_bitrev32(raw_acc));
                    }
                }
            } else {
                const uint64_t* s0 = F + static_cast<size_t>(p[0]) * sw;
                const uint64_t* s1 = F + static_cast<size_t>(p[1]) * sw;
                const uint64_t* s2 = F + static_cast<size_t>(p[2]) * sw;
                const uint64_t* s3 = F + static_cast<size_t>(p[3]) * sw;
                const uint64_t* s4 = F + static_cast<size_t>(p[4]) * sw;
                uint32_t w = 0u;
                for (; w + 8u <= sw; w += 8u) {
                    const __m512i t0 = _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(s0 + w), _mm512_loadu_si512(s1 + w), _mm512_loadu_si512(s2 + w), 0x96);
                    const __m512i t1 = _mm512_ternarylogic_epi64(
                        _mm512_loadu_si512(s3 + w), _mm512_loadu_si512(s4 + w), _mm512_loadu_si512(hdst + w), 0x96);
                    _mm512_storeu_si512(hdst + w, _mm512_xor_si512(t0, t1));
                }
                for (; w < sw; ++w) hdst[w] ^= s0[w] ^ s1[w] ^ s2[w] ^ s3[w] ^ s4[w];
                if (max_supp_deg == 6u && p[5] != 0xFFFFu) {
                    avx512_xor_u64_words(hdst, F + static_cast<size_t>(p[5]) * sw, sw);
                }
            }
        } else {
            const uint32_t pr = row - pkt_count;
            const uint32_t beg = pre_off[pr];
            const uint32_t end = pre_off[pr + 1u];
            for (uint32_t idx = beg; idx < end; ++idx) {
                avx512_xor_u64_words(hdst, F + static_cast<size_t>(pre_cols[idx]) * sw, sw);
            }
        }
        if (w0 == 0u) {
            hrow[u_words + (m_idx >> 6u)] = uint64_t{1u} << (m_idx & 63u);
        }
    }
}

static bool avx512_gfni_p32_encode_strip_64(const P32EncodeStripPlan* plan,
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
    const uint64_t* G_inv_gfni = plan->G_inv_gfni;
    const uint64_t* PQT_gfni = plan->PQT_gfni;
    const uint64_t* U_D_gfni = plan->U_D_gfni;
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vpoly = _mm512_set1_epi64(0x1B);

    uint8_t* r_hot   = scratch16k;           // 64 * 64 = 4,096 B
    uint8_t* zj_tr   = scratch16k + 4096u;   // 32 * 64 = 2,048 B
    uint8_t* pen_scr = scratch16k + 6144u;   // >= 4,224 B

    for (uint32_t i = 0u; i < 64u; ++i) {
        _mm512_store_si512(r_hot + static_cast<size_t>(i) * 64u, vzero);
    }

    // 1. Single pass over source packets: in-register transpose -> accumulate U_D^T * D
    //    AND compute G_inv * D scattered directly to d_stripe[L[P0[8*bj + j]]]!
    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint32_t base = bj * 8u;
        __m512i r0, r1, r2, r3, r4, r5, r6, r7;
        if (strip_len == 64u) {
            r0 = _mm512_loadu_si512(src_ptrs[base + 0u] + off);
            r1 = _mm512_loadu_si512(src_ptrs[base + 1u] + off);
            r2 = _mm512_loadu_si512(src_ptrs[base + 2u] + off);
            r3 = _mm512_loadu_si512(src_ptrs[base + 3u] + off);
            r4 = _mm512_loadu_si512(src_ptrs[base + 4u] + off);
            r5 = _mm512_loadu_si512(src_ptrs[base + 5u] + off);
            r6 = _mm512_loadu_si512(src_ptrs[base + 6u] + off);
            r7 = _mm512_loadu_si512(src_ptrs[base + 7u] + off);
        } else {
            r0 = load_strip_u512(src_ptrs[base + 0u] + off, strip_len);
            r1 = load_strip_u512(src_ptrs[base + 1u] + off, strip_len);
            r2 = load_strip_u512(src_ptrs[base + 2u] + off, strip_len);
            r3 = load_strip_u512(src_ptrs[base + 3u] + off, strip_len);
            r4 = load_strip_u512(src_ptrs[base + 4u] + off, strip_len);
            r5 = load_strip_u512(src_ptrs[base + 5u] + off, strip_len);
            r6 = load_strip_u512(src_ptrs[base + 6u] + off, strip_len);
            r7 = load_strip_u512(src_ptrs[base + 7u] + off, strip_len);
        }
        avx512_transpose_8x64_regs(r0, r1, r2, r3, r4, r5, r6, r7);

        const uint64_t* ud = U_D_gfni + static_cast<size_t>(bj) * 8u;
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint64_t mat = ud[bi];
            if (mat == 0u) continue;
            const __m512i vm = _mm512_set1_epi64(static_cast<long long>(mat));
            uint8_t* dst = r_hot + static_cast<size_t>(bi) * 512u;
            _mm512_store_si512(dst + 0u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 0u * 64u), _mm512_gf2p8affine_epi64_epi8(r0, vm, 0)));
            _mm512_store_si512(dst + 1u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 1u * 64u), _mm512_gf2p8affine_epi64_epi8(r1, vm, 0)));
            _mm512_store_si512(dst + 2u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 2u * 64u), _mm512_gf2p8affine_epi64_epi8(r2, vm, 0)));
            _mm512_store_si512(dst + 3u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 3u * 64u), _mm512_gf2p8affine_epi64_epi8(r3, vm, 0)));
            _mm512_store_si512(dst + 4u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 4u * 64u), _mm512_gf2p8affine_epi64_epi8(r4, vm, 0)));
            _mm512_store_si512(dst + 5u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 5u * 64u), _mm512_gf2p8affine_epi64_epi8(r5, vm, 0)));
            _mm512_store_si512(dst + 6u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 6u * 64u), _mm512_gf2p8affine_epi64_epi8(r6, vm, 0)));
            _mm512_store_si512(dst + 7u * 64u, _mm512_xor_si512(_mm512_load_si512(dst + 7u * 64u), _mm512_gf2p8affine_epi64_epi8(r7, vm, 0)));
        }

        const __m512i vg = _mm512_set1_epi64(static_cast<long long>(G_inv_gfni[bj]));
        r0 = _mm512_gf2p8affine_epi64_epi8(r0, vg, 0);
        r1 = _mm512_gf2p8affine_epi64_epi8(r1, vg, 0);
        r2 = _mm512_gf2p8affine_epi64_epi8(r2, vg, 0);
        r3 = _mm512_gf2p8affine_epi64_epi8(r3, vg, 0);
        r4 = _mm512_gf2p8affine_epi64_epi8(r4, vg, 0);
        r5 = _mm512_gf2p8affine_epi64_epi8(r5, vg, 0);
        r6 = _mm512_gf2p8affine_epi64_epi8(r6, vg, 0);
        r7 = _mm512_gf2p8affine_epi64_epi8(r7, vg, 0);
        avx512_transpose_8x64_regs(r0, r1, r2, r3, r4, r5, r6, r7);

        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 0u]]) * 64u, r0);
        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 1u]]) * 64u, r1);
        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 2u]]) * 64u, r2);
        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 3u]]) * 64u, r3);
        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 4u]]) * 64u, r4);
        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 5u]]) * 64u, r5);
        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 6u]]) * 64u, r6);
        _mm512_store_si512(d_stripe + static_cast<size_t>(L[P0[base + 7u]]) * 64u, r7);
    }

    // 2. Solve 32-dim GF(2^64) pencil for Z_J
    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        avx512_transpose_8x64_inline(r_hot + static_cast<size_t>(bi) * 512u);
    }
    uint8_t* rhs32  = r_hot;
    uint8_t* zj_out = r_hot + 2048u;
    for (uint32_t r = 0u; r < 32u; ++r) {
        const __m512i a = _mm512_load_si512(rhs32 + static_cast<size_t>(r) * 64u);
        const __m512i b = _mm512_load_si512(zj_out + static_cast<size_t>(r) * 64u);
        _mm512_store_si512(rhs32 + static_cast<size_t>(r) * 64u,
                           _mm512_xor_si512(a, avx512_gf64_xt_vec(b, vpoly)));
    }
    if (!avx512_execute_pencil_64_panels_inline(
            plan->enc_pencil, plan->pencil_panels, plan->orig_A, plan->orig_B, rhs32, zj_out, pen_scr)) {
        return false;
    }

    std::memcpy(d_stripe + static_cast<size_t>(J) * 64u, zj_out, 2048u);
    std::memcpy(zj_tr, zj_out, 2048u);
    for (uint32_t ub = 0u; ub < 4u; ++ub) {
        avx512_transpose_8x64_inline(zj_tr + static_cast<size_t>(ub) * 512u);
    }

    // 3. XOR (P Q T) * Z_J into d_stripe[L[P0[8*bj + j]]]
    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint64_t* pq = PQT_gfni + static_cast<size_t>(bj) * 4u;
        const __m512i vm0 = _mm512_set1_epi64(static_cast<long long>(pq[0]));
        const __m512i vm1 = _mm512_set1_epi64(static_cast<long long>(pq[1]));
        const __m512i vm2 = _mm512_set1_epi64(static_cast<long long>(pq[2]));
        const __m512i vm3 = _mm512_set1_epi64(static_cast<long long>(pq[3]));
        __m512i r0, r1, r2, r3, r4, r5, r6, r7;
        auto mac4 = [&](uint32_t p) noexcept -> __m512i {
            const __m512i a0 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 0u * 512u + p * 64u), vm0, 0);
            const __m512i a1 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 1u * 512u + p * 64u), vm1, 0);
            const __m512i a2 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 2u * 512u + p * 64u), vm2, 0);
            const __m512i a3 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 3u * 512u + p * 64u), vm3, 0);
            return _mm512_xor_si512(_mm512_ternarylogic_epi64(a0, a1, a2, 0x96), a3);
        };
        r0 = mac4(0u); r1 = mac4(1u); r2 = mac4(2u); r3 = mac4(3u);
        r4 = mac4(4u); r5 = mac4(5u); r6 = mac4(6u); r7 = mac4(7u);
        avx512_transpose_8x64_regs(r0, r1, r2, r3, r4, r5, r6, r7);
        const uint32_t base = bj * 8u;
        uint8_t* p0 = d_stripe + static_cast<size_t>(L[P0[base + 0u]]) * 64u;
        uint8_t* p1 = d_stripe + static_cast<size_t>(L[P0[base + 1u]]) * 64u;
        uint8_t* p2 = d_stripe + static_cast<size_t>(L[P0[base + 2u]]) * 64u;
        uint8_t* p3 = d_stripe + static_cast<size_t>(L[P0[base + 3u]]) * 64u;
        uint8_t* p4 = d_stripe + static_cast<size_t>(L[P0[base + 4u]]) * 64u;
        uint8_t* p5 = d_stripe + static_cast<size_t>(L[P0[base + 5u]]) * 64u;
        uint8_t* p6 = d_stripe + static_cast<size_t>(L[P0[base + 6u]]) * 64u;
        uint8_t* p7 = d_stripe + static_cast<size_t>(L[P0[base + 7u]]) * 64u;
        _mm512_store_si512(p0, _mm512_xor_si512(_mm512_load_si512(p0), r0));
        _mm512_store_si512(p1, _mm512_xor_si512(_mm512_load_si512(p1), r1));
        _mm512_store_si512(p2, _mm512_xor_si512(_mm512_load_si512(p2), r2));
        _mm512_store_si512(p3, _mm512_xor_si512(_mm512_load_si512(p3), r3));
        _mm512_store_si512(p4, _mm512_xor_si512(_mm512_load_si512(p4), r4));
        _mm512_store_si512(p5, _mm512_xor_si512(_mm512_load_si512(p5), r5));
        _mm512_store_si512(p6, _mm512_xor_si512(_mm512_load_si512(p6), r6));
        _mm512_store_si512(p7, _mm512_xor_si512(_mm512_load_si512(p7), r7));
    }

    // 4. Prefix inverse Q^{-1} in-place on d_stripe[L[0..k-1]]
    for (uint32_t i = 8u; i < k; ++i) {
        uint8_t* dst = d_stripe + static_cast<size_t>(L[i]) * 64u;
        const uint8_t* src = d_stripe + static_cast<size_t>(L[i - 8u]) * 64u;
        _mm512_store_si512(dst, _mm512_xor_si512(_mm512_load_si512(dst), _mm512_load_si512(src)));
    }

    // 5. Sparse postorder H_C forest fill -> exact Z[0..n-1]!
    const uint32_t* nc_off = plan->non_c_off;
    const uint16_t* nc_cols = plan->non_c_cols;
    for (uint32_t r = 0u; r < s; ++r) {
        const uint32_t beg = nc_off[r];
        const uint32_t end = nc_off[r + 1u];
        __m512i acc = vzero;
        uint32_t idx = beg;
        for (; idx + 1u < end; idx += 2u) {
            acc = _mm512_ternarylogic_epi64(
                acc,
                _mm512_load_si512(d_stripe + static_cast<size_t>(nc_cols[idx]) * 64u),
                _mm512_load_si512(d_stripe + static_cast<size_t>(nc_cols[idx + 1u]) * 64u), 0x96);
        }
        if (idx < end) {
            acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(nc_cols[idx]) * 64u));
        }
        _mm512_store_si512(B_stripe + static_cast<size_t>(r) * 64u, acc);
    }
    _mm512_store_si512(B_stripe + static_cast<size_t>(s) * 64u, vzero);

    const uint32_t q_un = plan->q_ungrounded;
    if (q_un > 0u) {
        alignas(64) uint8_t b_vec[64u * 64u];
        for (uint32_t u = 0u; u < q_un; ++u) {
            _mm512_store_si512(b_vec + static_cast<size_t>(u) * 64u, vzero);
        }
        const uint8_t* rnum = plan->root_num;
        for (uint32_t r = 0u; r < s; ++r) {
            const uint8_t rn = rnum[r];
            if (rn != 0xFFu) {
                uint8_t* dst = b_vec + static_cast<size_t>(rn) * 64u;
                _mm512_store_si512(dst, _mm512_xor_si512(_mm512_load_si512(dst),
                                                         _mm512_load_si512(B_stripe + static_cast<size_t>(r) * 64u)));
            }
        }
        for (uint32_t di = 0u; di < q_un; ++di) {
            __m512i zj = vzero;
            uint64_t mask = plan->M_inv[di];
            while (mask != 0u) {
                const uint32_t u = ctz64_fast(mask);
                mask &= (mask - 1u);
                zj = _mm512_xor_si512(zj, _mm512_load_si512(b_vec + static_cast<size_t>(u) * 64u));
            }
            _mm512_store_si512(d_stripe + static_cast<size_t>(plan->D_cols[di]) * 64u, zj);
            for (uint32_t idx = plan->d_col_adj_off[di]; idx < plan->d_col_adj_off[di + 1u]; ++idx) {
                uint8_t* dst = B_stripe + static_cast<size_t>(plan->d_col_adj_rows[idx]) * 64u;
                _mm512_store_si512(dst, _mm512_xor_si512(_mm512_load_si512(dst), zj));
            }
        }
    }

    const P32ForestEdge* ord = plan->order;
    for (uint32_t idx = plan->order_len; idx > 0u; --idx) {
        const P32ForestEdge& e = ord[idx - 1u];
        const __m512i bc = _mm512_load_si512(B_stripe + static_cast<size_t>(e.child) * 64u);
        _mm512_store_si512(d_stripe + static_cast<size_t>(e.col) * 64u, bc);
        uint8_t* bp = B_stripe + static_cast<size_t>(e.parent) * 64u;
        _mm512_store_si512(bp, _mm512_xor_si512(_mm512_load_si512(bp), bc));
    }
    return true;
}

static inline __m512i avx512_p32_load_sys_rhs(uint32_t comb,
                                              uint32_t blk_base,
                                              const uint16_t* out_to_slot,
                                              const uint8_t* const* input_ptrs,
                                              size_t off,
                                              size_t strip_len) noexcept {
    const uint32_t s0 = ctz64_fast(comb);
    comb &= (comb - 1u);
    if (strip_len == 64u) {
        __m512i acc = _mm512_loadu_si512(input_ptrs[out_to_slot[blk_base + s0]] + off);
        while (comb != 0u) {
            const uint32_t s1 = ctz64_fast(comb);
            comb &= (comb - 1u);
            if (comb != 0u) {
                const uint32_t s2 = ctz64_fast(comb);
                comb &= (comb - 1u);
                acc = _mm512_ternarylogic_epi64(
                    acc,
                    _mm512_loadu_si512(input_ptrs[out_to_slot[blk_base + s1]] + off),
                    _mm512_loadu_si512(input_ptrs[out_to_slot[blk_base + s2]] + off), 0x96);
            } else {
                acc = _mm512_xor_si512(acc, _mm512_loadu_si512(input_ptrs[out_to_slot[blk_base + s1]] + off));
            }
        }
        return acc;
    }
    __m512i acc = load_strip_u512(input_ptrs[out_to_slot[blk_base + s0]] + off, strip_len);
    while (comb != 0u) {
        const uint32_t si = ctz64_fast(comb);
        comb &= (comb - 1u);
        acc = _mm512_xor_si512(acc, load_strip_u512(input_ptrs[out_to_slot[blk_base + si]] + off, strip_len));
    }
    return acc;
}

static inline __m512i avx512_p32_xor_zj_lut(__m512i acc, uint32_t raw_acc, const uint8_t* zj_lut) noexcept {
    const __m512i z0 = _mm512_ternarylogic_epi64(
        _mm512_load_si512(zj_lut + (0u * 16u + (raw_acc & 0xFu)) * 64u),
        _mm512_load_si512(zj_lut + (1u * 16u + ((raw_acc >> 4u) & 0xFu)) * 64u),
        _mm512_load_si512(zj_lut + (2u * 16u + ((raw_acc >> 8u) & 0xFu)) * 64u), 0x96);
    const __m512i z1 = _mm512_ternarylogic_epi64(
        _mm512_load_si512(zj_lut + (3u * 16u + ((raw_acc >> 12u) & 0xFu)) * 64u),
        _mm512_load_si512(zj_lut + (4u * 16u + ((raw_acc >> 16u) & 0xFu)) * 64u),
        _mm512_load_si512(zj_lut + (5u * 16u + ((raw_acc >> 20u) & 0xFu)) * 64u), 0x96);
    const __m512i z2 = _mm512_ternarylogic_epi64(
        _mm512_load_si512(zj_lut + (6u * 16u + ((raw_acc >> 24u) & 0xFu)) * 64u),
        _mm512_load_si512(zj_lut + (7u * 16u + (raw_acc >> 28u)) * 64u),
        z0, 0x96);
    return _mm512_ternarylogic_epi64(acc, z1, z2, 0x96);
}

template <bool kFusedBkt, bool kTagDim2, bool kLargeN, bool kHasZjLut>
static void avx512_p32_run_pivots_impl(const P32DecodeStripPlan& plan,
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
    uint8_t* const b0 = kFusedBkt ? fused_buckets : nullptr;
    uint8_t* const b1 = kFusedBkt ? (fused_buckets + static_cast<size_t>(tag_m) * 64u) : nullptr;
    uint8_t* const b2 = kFusedBkt ? (fused_buckets + static_cast<size_t>(2u * tag_m) * 64u) : nullptr;
    const __m512i vzero = _mm512_setzero_si512();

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
        __m512i acc;
        if (row < pkt_count) {
            const uint32_t pid = pkt_ids[row];
            const uint16_t* p = rep_supp + static_cast<size_t>(row) * max_supp_deg;
            if (pid >= k) {
                const __m512i vin = (strip_len == 64u)
                    ? _mm512_loadu_si512(input_ptrs[row] + off)
                    : load_strip_u512(input_ptrs[row] + off, strip_len);
                const __m512i t0 = _mm512_ternarylogic_epi64(
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[0]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[1]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[2]) * 64u), 0x96);
                acc = _mm512_ternarylogic_epi64(
                    t0, _mm512_load_si512(d_stripe + static_cast<size_t>(p[3]) * 64u), vin, 0x96);
                if (max_supp_deg == 6u && p[5] != 0xFFFFu) {
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p[4]) * 64u));
                }
            } else {
                const uint32_t packed = p[0];
                const uint32_t blk_base = pid & ~7u;
                acc = avx512_p32_load_sys_rhs(packed >> 8u, blk_base, out_to_slot, input_ptrs, off, strip_len);
                const uint16_t tag3 = p[3];
                if (tag3 < 0x8000u) {
                    const uint16_t tag4 = p[4];
                    if (tag4 != 0xFFFFu) {
                        acc = _mm512_ternarylogic_epi64(
                            acc,
                            _mm512_load_si512(d_stripe + static_cast<size_t>(tag3) * 64u),
                            _mm512_load_si512(d_stripe + static_cast<size_t>(tag4) * 64u), 0x96);
                    } else {
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(tag3) * 64u));
                    }
                } else if (tag3 != 0xFFFEu) {
                    if (tag3 != 0xFFFFu) {
                        const uint32_t cnt = tag3 & 0x1Fu;
                        const uint16_t* lp = leaf_pool + p[4];
                        uint32_t t = 0u;
                        for (; t + 1u < cnt; t += 2u) {
                            acc = _mm512_ternarylogic_epi64(
                                acc,
                                _mm512_load_si512(d_stripe + static_cast<size_t>(lp[t]) * 64u),
                                _mm512_load_si512(d_stripe + static_cast<size_t>(lp[t + 1u]) * 64u), 0x96);
                        }
                        if (t < cnt) {
                            acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(lp[t]) * 64u));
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
                                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(leaves[t]) * 64u));
                            }
                        }
                    }
                }
                if constexpr (kHasZjLut) {
                    const uint32_t raw_acc = static_cast<uint32_t>(p[1]) | (static_cast<uint32_t>(p[2]) << 16u);
                    if (raw_acc != 0u) {
                        acc = avx512_p32_xor_zj_lut(acc, raw_acc, zj_lut);
                    }
                }
            }
        } else {
            const uint32_t pr = row - pkt_count;
            const uint32_t beg = pre_off[pr];
            const uint32_t end = pre_off[pr + 1u];
            acc = vzero;
            if (end > beg) {
                const uint32_t last = end - 1u;
                uint32_t idx = beg;
                for (; idx + 1u < last; idx += 2u) {
                    acc = _mm512_ternarylogic_epi64(
                        acc,
                        _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u),
                        _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx + 1u]) * 64u), 0x96);
                }
                if (idx < last) {
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(pre_cols[idx]) * 64u));
                }
            }
        }
        _mm512_store_si512(d_stripe + static_cast<size_t>(piv_col) * 64u, acc);
        if constexpr (kFusedBkt) {
            if constexpr (kTagDim2) {
                const uint32_t r0 = tc[static_cast<size_t>(piv_col) * 2u + 0u];
                const uint32_t r1 = tc[static_cast<size_t>(piv_col) * 2u + 1u];
                uint32_t r2 = r0 + r1;
                if (r2 >= tag_m) r2 -= tag_m;
                uint8_t* p0_b = b0 + static_cast<size_t>(r0) * 64u;
                uint8_t* p1_b = b1 + static_cast<size_t>(r1) * 64u;
                uint8_t* p2_b = b2 + static_cast<size_t>(r2) * 64u;
                _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
            } else {
                const uint8_t* t3 = tc + static_cast<size_t>(piv_col) * 3u;
                uint8_t* p0_b = b0 + static_cast<size_t>(t3[0]) * 64u;
                uint8_t* p1_b = b1 + static_cast<size_t>(t3[1]) * 64u;
                uint8_t* p2_b = b2 + static_cast<size_t>(t3[2]) * 64u;
                _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), acc));
                _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), acc));
                _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), acc));
            }
        }
    }
}

static void avx512_p32_run_pivots(const P32DecodeStripPlan& plan,
                                  const uint8_t* const* input_ptrs,
                                  size_t off,
                                  size_t strip_len,
                                  uint8_t* d_stripe,
                                  const uint8_t* zj_lut,
                                  uint8_t* fused_buckets) noexcept {
    const bool large_n = (plan.n > 6000u && strip_len == 64u);
    if (zj_lut != nullptr) {
        if (large_n) avx512_p32_run_pivots_impl<false, true, true, true>(plan, input_ptrs, off, strip_len, d_stripe, zj_lut, nullptr);
        else         avx512_p32_run_pivots_impl<false, true, false, true>(plan, input_ptrs, off, strip_len, d_stripe, zj_lut, nullptr);
    } else if (fused_buckets != nullptr) {
        if (plan.tag_dim == 2u) {
            if (large_n) avx512_p32_run_pivots_impl<true, true, true, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
            else         avx512_p32_run_pivots_impl<true, true, false, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
        } else {
            if (large_n) avx512_p32_run_pivots_impl<true, false, true, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
            else         avx512_p32_run_pivots_impl<true, false, false, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, fused_buckets);
        }
    } else {
        if (large_n) avx512_p32_run_pivots_impl<false, true, true, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, nullptr);
        else         avx512_p32_run_pivots_impl<false, true, false, false>(plan, input_ptrs, off, strip_len, d_stripe, nullptr, nullptr);
    }
}

static inline __m512i avx512_p32_eval_res_row(const P32DecodeStripPlan& plan,
                                              uint32_t row,
                                              const uint8_t* const* input_ptrs,
                                              size_t off,
                                              size_t strip_len,
                                              const uint8_t* d_stripe,
                                              bool check_p0) noexcept {
    const uint32_t pkt_count = plan.pkt_count;
    const uint32_t k = plan.k;
    const uint64_t* is_p0 = plan.opt_is_p0_col;
    if (row < pkt_count) {
        const uint32_t pid = plan.pkt_ids[row];
        const uint16_t* p = plan.rep_supp + static_cast<size_t>(row) * plan.max_supp_deg;
        if (pid >= k) {
            __m512i acc = (strip_len == 64u)
                ? _mm512_loadu_si512(input_ptrs[row] + off)
                : load_strip_u512(input_ptrs[row] + off, strip_len);
            if (!check_p0) {
                const __m512i t0 = _mm512_ternarylogic_epi64(
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[0]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[1]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[2]) * 64u), 0x96);
                const __m512i t1 = _mm512_ternarylogic_epi64(
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[3]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(p[4]) * 64u),
                    acc, 0x96);
                acc = _mm512_xor_si512(t0, t1);
                if (plan.max_supp_deg == 6u && p[5] != 0xFFFFu) {
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(p[5]) * 64u));
                }
            } else {
                const uint32_t rlen = (plan.max_supp_deg == 5u) ? 5u : ((p[5] == 0xFFFFu) ? 5u : 6u);
                for (uint32_t t = 0u; t < rlen; ++t) {
                    const uint32_t v = p[t];
                    if (((is_p0[v >> 6u] >> (v & 63u)) & 1u) != 0u) {
                        acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(v) * 64u));
                    }
                }
            }
            return acc;
        }
        const uint32_t packed = p[0];
        const uint32_t blk_base = pid & ~7u;
        __m512i acc = avx512_p32_load_sys_rhs(packed >> 8u, blk_base, plan.out_to_slot, input_ptrs, off, strip_len);
        const uint16_t tag3 = p[3];
        if (tag3 < 0x8000u) {
            const uint16_t tag4 = p[4];
            if (tag4 != 0xFFFFu) {
                return _mm512_ternarylogic_epi64(
                    acc,
                    _mm512_load_si512(d_stripe + static_cast<size_t>(tag3) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(tag4) * 64u), 0x96);
            }
            return _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(tag3) * 64u));
        }
        if (tag3 == 0xFFFEu) return acc;
        if (tag3 != 0xFFFFu) {
            const uint32_t cnt = tag3 & 0x1Fu;
            const uint16_t* lp = plan.sys_leaf_pool + p[4];
            uint32_t t = 0u;
            for (; t + 1u < cnt; t += 2u) {
                acc = _mm512_ternarylogic_epi64(
                    acc,
                    _mm512_load_si512(d_stripe + static_cast<size_t>(lp[t]) * 64u),
                    _mm512_load_si512(d_stripe + static_cast<size_t>(lp[t + 1u]) * 64u), 0x96);
            }
            if (t < cnt) {
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(lp[t]) * 64u));
            }
            return acc;
        }
        uint32_t gmask = packed & 0xFFu;
        const uint16_t* L = plan.L;
        const uint16_t* P0 = plan.P0;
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
        if (!check_p0) {
            for (uint32_t t = 0u; t < cnt; ++t) {
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(leaves[t]) * 64u));
            }
        } else {
            for (uint32_t t = 0u; t < cnt; ++t) {
                const uint32_t v = leaves[t];
                if (((is_p0[v >> 6u] >> (v & 63u)) & 1u) != 0u) {
                    acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(v) * 64u));
                }
            }
        }
        return acc;
    }
    const uint32_t pr = row - pkt_count;
    const uint32_t beg = plan.pre_off[pr];
    const uint32_t end = plan.pre_off[pr + 1u];
    __m512i acc = _mm512_setzero_si512();
    if (!check_p0) {
        uint32_t idx = beg;
        for (; idx + 1u < end; idx += 2u) {
            acc = _mm512_ternarylogic_epi64(
                acc,
                _mm512_load_si512(d_stripe + static_cast<size_t>(plan.pre_cols[idx]) * 64u),
                _mm512_load_si512(d_stripe + static_cast<size_t>(plan.pre_cols[idx + 1u]) * 64u), 0x96);
        }
        if (idx < end) {
            acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(plan.pre_cols[idx]) * 64u));
        }
    } else {
        for (uint32_t idx = beg; idx < end; ++idx) {
            const uint32_t v = plan.pre_cols[idx];
            if (((is_p0[v >> 6u] >> (v & 63u)) & 1u) != 0u) {
                acc = _mm512_xor_si512(acc, _mm512_load_si512(d_stripe + static_cast<size_t>(v) * 64u));
            }
        }
    }
    return acc;
}

static void avx512_gfni_p32_compact_qtop_chunk(const P32DecodeStripPlan& plan,
                                               const uint8_t* e_chunk,
                                               uint32_t bj0,
                                               uint32_t chunk_b,
                                               uint8_t* d_stripe,
                                               uint8_t* w_last) noexcept {
    const uint32_t p0 = plan.p0;
    const uint32_t rank_r = plan.rank_r;
    const uint32_t r_blk = plan.r_blk;
    const uint32_t q_blk = plan.q_blk;
    const uint16_t* C = plan.C;
    const uint16_t* piv_cols = plan.piv_cols;
    const uint64_t* Q_top = plan.Q_top_panels;
    const bool first_chunk = (bj0 == 0u);
    const __m512i vzero = _mm512_setzero_si512();
    const uint32_t full_r_blk = rank_r / 8u;

    uint32_t bi = 0u;
    for (; bi + 1u < full_r_blk; bi += 2u) {
        const uint32_t b8_0 = bi * 8u;
        const uint32_t b8_1 = b8_0 + 8u;
        __m512i a0, a1, a2, a3, a4, a5, a6, a7;
        __m512i b0, b1, b2, b3, b4, b5, b6, b7;
        if (first_chunk) {
            a0 = vzero; a1 = vzero; a2 = vzero; a3 = vzero;
            a4 = vzero; a5 = vzero; a6 = vzero; a7 = vzero;
            b0 = vzero; b1 = vzero; b2 = vzero; b3 = vzero;
            b4 = vzero; b5 = vzero; b6 = vzero; b7 = vzero;
        } else {
            a0 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 0u]]) * 64u);
            a1 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 1u]]) * 64u);
            a2 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 2u]]) * 64u);
            a3 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 3u]]) * 64u);
            a4 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 4u]]) * 64u);
            a5 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 5u]]) * 64u);
            a6 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 6u]]) * 64u);
            a7 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 7u]]) * 64u);
            b0 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 0u]]) * 64u);
            b1 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 1u]]) * 64u);
            b2 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 2u]]) * 64u);
            b3 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 3u]]) * 64u);
            b4 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 4u]]) * 64u);
            b5 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 5u]]) * 64u);
            b6 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 6u]]) * 64u);
            b7 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 7u]]) * 64u);
        }
        const uint64_t* q0 = Q_top + static_cast<size_t>(bi) * q_blk + bj0;
        const uint64_t* q1 = q0 + q_blk;
        for (uint32_t bj = 0u; bj < chunk_b; ++bj) {
            const uint64_t m0 = q0[bj];
            const uint64_t m1 = q1[bj];
            if ((m0 | m1) == 0u) continue;
            const uint8_t* sb = e_chunk + static_cast<size_t>(bj) * 512u;
            const __m512i vm0 = _mm512_set1_epi64(static_cast<long long>(m0));
            const __m512i vm1 = _mm512_set1_epi64(static_cast<long long>(m1));
            __m512i sv;
            sv = _mm512_load_si512(sb + 0u * 64u); a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b0 = _mm512_xor_si512(b0, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            sv = _mm512_load_si512(sb + 1u * 64u); a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b1 = _mm512_xor_si512(b1, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            sv = _mm512_load_si512(sb + 2u * 64u); a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b2 = _mm512_xor_si512(b2, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            sv = _mm512_load_si512(sb + 3u * 64u); a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b3 = _mm512_xor_si512(b3, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            sv = _mm512_load_si512(sb + 4u * 64u); a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b4 = _mm512_xor_si512(b4, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            sv = _mm512_load_si512(sb + 5u * 64u); a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b5 = _mm512_xor_si512(b5, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            sv = _mm512_load_si512(sb + 6u * 64u); a6 = _mm512_xor_si512(a6, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b6 = _mm512_xor_si512(b6, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
            sv = _mm512_load_si512(sb + 7u * 64u); a7 = _mm512_xor_si512(a7, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b7 = _mm512_xor_si512(b7, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
        }
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 0u]]) * 64u, a0);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 1u]]) * 64u, a1);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 2u]]) * 64u, a2);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 3u]]) * 64u, a3);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 4u]]) * 64u, a4);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 5u]]) * 64u, a5);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 6u]]) * 64u, a6);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_0 + 7u]]) * 64u, a7);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 0u]]) * 64u, b0);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 1u]]) * 64u, b1);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 2u]]) * 64u, b2);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 3u]]) * 64u, b3);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 4u]]) * 64u, b4);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 5u]]) * 64u, b5);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 6u]]) * 64u, b6);
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8_1 + 7u]]) * 64u, b7);
    }

    for (; bi < r_blk; ++bi) {
        const bool full_blk = (bi * 8u + 8u <= rank_r);
        __m512i a0, a1, a2, a3, a4, a5, a6, a7;
        if (first_chunk) {
            a0 = vzero; a1 = vzero; a2 = vzero; a3 = vzero;
            a4 = vzero; a5 = vzero; a6 = vzero; a7 = vzero;
        } else if (full_blk) {
            const uint32_t b8 = bi * 8u;
            a0 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 0u]]) * 64u);
            a1 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 1u]]) * 64u);
            a2 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 2u]]) * 64u);
            a3 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 3u]]) * 64u);
            a4 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 4u]]) * 64u);
            a5 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 5u]]) * 64u);
            a6 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 6u]]) * 64u);
            a7 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 7u]]) * 64u);
        } else {
            a0 = _mm512_load_si512(w_last + 0u * 64u);
            a1 = _mm512_load_si512(w_last + 1u * 64u);
            a2 = _mm512_load_si512(w_last + 2u * 64u);
            a3 = _mm512_load_si512(w_last + 3u * 64u);
            a4 = _mm512_load_si512(w_last + 4u * 64u);
            a5 = _mm512_load_si512(w_last + 5u * 64u);
            a6 = _mm512_load_si512(w_last + 6u * 64u);
            a7 = _mm512_load_si512(w_last + 7u * 64u);
        }
        const uint64_t* qrow = Q_top + static_cast<size_t>(bi) * q_blk + bj0;
        for (uint32_t bj = 0u; bj < chunk_b; ++bj) {
            const uint64_t mat = qrow[bj];
            if (mat == 0u) continue;
            const __m512i vm = _mm512_set1_epi64(static_cast<long long>(mat));
            const uint8_t* sb = e_chunk + static_cast<size_t>(bj) * 512u;
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 0u * 64u), vm, 0));
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 1u * 64u), vm, 0));
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 2u * 64u), vm, 0));
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 3u * 64u), vm, 0));
            a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 4u * 64u), vm, 0));
            a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 5u * 64u), vm, 0));
            a6 = _mm512_xor_si512(a6, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 6u * 64u), vm, 0));
            a7 = _mm512_xor_si512(a7, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 7u * 64u), vm, 0));
        }
        if (full_blk) {
            const uint32_t b8 = bi * 8u;
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 0u]]) * 64u, a0);
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 1u]]) * 64u, a1);
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 2u]]) * 64u, a2);
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 3u]]) * 64u, a3);
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 4u]]) * 64u, a4);
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 5u]]) * 64u, a5);
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 6u]]) * 64u, a6);
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + 7u]]) * 64u, a7);
        } else {
            _mm512_store_si512(w_last + 0u * 64u, a0);
            _mm512_store_si512(w_last + 1u * 64u, a1);
            _mm512_store_si512(w_last + 2u * 64u, a2);
            _mm512_store_si512(w_last + 3u * 64u, a3);
            _mm512_store_si512(w_last + 4u * 64u, a4);
            _mm512_store_si512(w_last + 5u * 64u, a5);
            _mm512_store_si512(w_last + 6u * 64u, a6);
            _mm512_store_si512(w_last + 7u * 64u, a7);
        }
    }
}

static bool avx512_gfni_p32_solve_strip_64(const P32DecodeStripPlan* plan,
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
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vpoly = _mm512_set1_epi64(0x1B);

    // 1. Zero inactive columns & run forward sparse pivots (fusing 3-bucket heavy projection when q_chk==0!)
    if (fuse_bkt) {
        const size_t m3_padded = static_cast<size_t>(m3_blk) * 8u;
        for (size_t i = 0u; i < m3_padded; ++i) {
            _mm512_store_si512(shared_stage + i * 64u, vzero);
        }
    }
    for (uint32_t i = 0u; i < u; ++i) {
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + i]) * 64u, vzero);
    }
    avx512_p32_run_pivots(*plan, input_ptrs, off, strip_len, d_stripe, nullptr, fuse_bkt ? shared_stage : nullptr);
    if (fuse_bkt) {
        for (uint32_t bj = 0u; bj < m3_blk; ++bj) {
            avx512_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        avx512_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, 8u, m3_blk, false);
    }

    alignas(64) uint8_t w_last[512];
    if (compact_w) {
        for (uint32_t i = 0u; i < 8u; ++i) _mm512_store_si512(w_last + i * 64u, vzero);
    }

    // 2. Residual RHS e -> Q_bot check -> w = Q_top * e
    if (q > 0u) {
        if (plan->q_chk > 0u && chk_blk > 8u) return false;
        if (!compact_w) {
            const size_t e_padded = static_cast<size_t>(q_blk) * 8u;
            for (uint32_t m_idx = 0u; m_idx < q; ++m_idx) {
                const __m512i e_val = avx512_p32_eval_res_row(*plan, O[p0 + m_idx], input_ptrs, off, strip_len, d_stripe, false);
                _mm512_store_si512(shared_stage + static_cast<size_t>(m_idx) * 64u, e_val);
            }
            for (size_t z = q; z < e_padded; ++z) {
                _mm512_store_si512(shared_stage + z * 64u, vzero);
            }
            for (uint32_t bj = 0u; bj < q_blk; ++bj) {
                avx512_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
            }
            if (plan->q_chk > 0u) {
                avx512_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->Q_bot_panels, chk_blk, q_blk, false);
                __m512i err = vzero;
                const size_t chk_rows = static_cast<size_t>(chk_blk) * 8u;
                for (size_t i = 0u; i < chk_rows; ++i) {
                    err = _mm512_or_si512(err, _mm512_load_si512(ab_buf + i * 64u));
                }
                if (_mm512_test_epi64_mask(err, err) != 0u) return false;
            }
            if (r_blk > 0u) {
                avx512_gfni_panel_matvec_impl(w_buf, shared_stage, plan->Q_top_panels, r_blk, q_blk, false);
            }
        } else {
            uint32_t max_chunk_b = static_cast<uint32_t>(plan->shared_stage_bytes / 512u);
            if (max_chunk_b == 0u) max_chunk_b = 1u;
            if (plan->q_chk > 0u) {
                const size_t chk_rows = static_cast<size_t>(chk_blk) * 8u;
                for (size_t i = 0u; i < chk_rows; ++i) _mm512_store_si512(ab_buf + i * 64u, vzero);
            }
            for (uint32_t bj0 = 0u; bj0 < q_blk; bj0 += max_chunk_b) {
                const uint32_t chunk_b = (q_blk - bj0 < max_chunk_b) ? (q_blk - bj0) : max_chunk_b;
                const uint32_t m_base = bj0 * 8u;
                const uint32_t m_end = (m_base + chunk_b * 8u < q) ? (m_base + chunk_b * 8u) : q;
                const uint32_t m_cnt = m_end - m_base;
                for (uint32_t ri = 0u; ri < m_cnt; ++ri) {
                    const __m512i e_val = avx512_p32_eval_res_row(*plan, O[p0 + m_base + ri], input_ptrs, off, strip_len, d_stripe, true);
                    _mm512_store_si512(shared_stage + static_cast<size_t>(ri) * 64u, e_val);
                }
                const uint32_t pad_cnt = chunk_b * 8u;
                for (uint32_t ri = m_cnt; ri < pad_cnt; ++ri) {
                    _mm512_store_si512(shared_stage + static_cast<size_t>(ri) * 64u, vzero);
                }
                for (uint32_t bj = 0u; bj < chunk_b; ++bj) {
                    avx512_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
                }
                if (plan->q_chk > 0u) {
                    for (uint32_t bi = 0u; bi < chk_blk; ++bi) {
                        uint8_t* dst = ab_buf + static_cast<size_t>(bi) * 512u;
                        __m512i a0 = _mm512_load_si512(dst + 0u * 64u);
                        __m512i a1 = _mm512_load_si512(dst + 1u * 64u);
                        __m512i a2 = _mm512_load_si512(dst + 2u * 64u);
                        __m512i a3 = _mm512_load_si512(dst + 3u * 64u);
                        __m512i a4 = _mm512_load_si512(dst + 4u * 64u);
                        __m512i a5 = _mm512_load_si512(dst + 5u * 64u);
                        __m512i a6 = _mm512_load_si512(dst + 6u * 64u);
                        __m512i a7 = _mm512_load_si512(dst + 7u * 64u);
                        const uint64_t* qrow = plan->Q_bot_panels + static_cast<size_t>(bi) * q_blk + bj0;
                        for (uint32_t bj = 0u; bj < chunk_b; ++bj) {
                            const uint64_t mat = qrow[bj];
                            if (mat == 0u) continue;
                            const __m512i vm = _mm512_set1_epi64(static_cast<long long>(mat));
                            const uint8_t* sb = shared_stage + static_cast<size_t>(bj) * 512u;
                            a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 0u * 64u), vm, 0));
                            a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 1u * 64u), vm, 0));
                            a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 2u * 64u), vm, 0));
                            a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 3u * 64u), vm, 0));
                            a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 4u * 64u), vm, 0));
                            a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 5u * 64u), vm, 0));
                            a6 = _mm512_xor_si512(a6, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 6u * 64u), vm, 0));
                            a7 = _mm512_xor_si512(a7, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 7u * 64u), vm, 0));
                        }
                        _mm512_store_si512(dst + 0u * 64u, a0);
                        _mm512_store_si512(dst + 1u * 64u, a1);
                        _mm512_store_si512(dst + 2u * 64u, a2);
                        _mm512_store_si512(dst + 3u * 64u, a3);
                        _mm512_store_si512(dst + 4u * 64u, a4);
                        _mm512_store_si512(dst + 5u * 64u, a5);
                        _mm512_store_si512(dst + 6u * 64u, a6);
                        _mm512_store_si512(dst + 7u * 64u, a7);
                    }
                }
                if (r_blk > 0u) {
                    avx512_gfni_p32_compact_qtop_chunk(*plan, shared_stage, bj0, chunk_b, d_stripe, w_last);
                }
            }
            if (plan->q_chk > 0u) {
                __m512i err = vzero;
                const size_t chk_rows = static_cast<size_t>(chk_blk) * 8u;
                for (size_t i = 0u; i < chk_rows; ++i) {
                    err = _mm512_or_si512(err, _mm512_load_si512(ab_buf + i * 64u));
                }
                if (_mm512_test_epi64_mask(err, err) != 0u) return false;
            }
        }
    }

    // 3. 3-bucket heavy projection (only if q_chk > 0; already fused into Step 1 when q_chk == 0!) + U_p * w
    if (!fuse_bkt) {
        const size_t m3_padded = static_cast<size_t>(m3_blk) * 8u;
        for (size_t i = 0u; i < m3_padded; ++i) {
            _mm512_store_si512(shared_stage + i * 64u, vzero);
        }
        const uint32_t m = plan->tag_m;
        uint8_t* b0 = shared_stage;
        uint8_t* b1 = shared_stage + static_cast<size_t>(m) * 64u;
        uint8_t* b2 = shared_stage + static_cast<size_t>(2u * m) * 64u;
        const uint8_t* tc = plan->tag_coords;
        if (plan->tag_dim == 2u) {
            for (uint32_t step = 0u; step < p0; ++step) {
                const uint32_t c = C[step];
                const __m512i v = _mm512_load_si512(d_stripe + static_cast<size_t>(c) * 64u);
                const uint32_t r0 = tc[static_cast<size_t>(c) * 2u + 0u];
                const uint32_t r1 = tc[static_cast<size_t>(c) * 2u + 1u];
                uint32_t r2 = r0 + r1;
                if (r2 >= m) r2 -= m;
                uint8_t* p0_b = b0 + static_cast<size_t>(r0) * 64u;
                uint8_t* p1_b = b1 + static_cast<size_t>(r1) * 64u;
                uint8_t* p2_b = b2 + static_cast<size_t>(r2) * 64u;
                _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), v));
                _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), v));
                _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), v));
            }
        } else {
            for (uint32_t step = 0u; step < p0; ++step) {
                const uint32_t c = C[step];
                const __m512i v = _mm512_load_si512(d_stripe + static_cast<size_t>(c) * 64u);
                const uint8_t* t3 = tc + static_cast<size_t>(c) * 3u;
                uint8_t* p0_b = b0 + static_cast<size_t>(t3[0]) * 64u;
                uint8_t* p1_b = b1 + static_cast<size_t>(t3[1]) * 64u;
                uint8_t* p2_b = b2 + static_cast<size_t>(t3[2]) * 64u;
                _mm512_store_si512(p0_b, _mm512_xor_si512(_mm512_load_si512(p0_b), v));
                _mm512_store_si512(p1_b, _mm512_xor_si512(_mm512_load_si512(p1_b), v));
                _mm512_store_si512(p2_b, _mm512_xor_si512(_mm512_load_si512(p2_b), v));
            }
        }
        for (uint32_t bj = 0u; bj < m3_blk; ++bj) {
            avx512_transpose_8x64_inline(shared_stage + static_cast<size_t>(bj) * 512u);
        }
        avx512_gfni_panel_matvec_impl(ab_buf, shared_stage, plan->R_panels, 8u, m3_blk, false);
    }

    if (r_blk > 0u) {
        if (!compact_w) {
            avx512_gfni_panel_matvec_impl(ab_buf, w_buf, plan->U_p_panels, 8u, r_blk, true);
        } else {
            uint32_t max_chunk_r = static_cast<uint32_t>(plan->shared_stage_bytes / 512u);
            if (max_chunk_r == 0u) max_chunk_r = 1u;
            for (uint32_t bi0 = 0u; bi0 < r_blk; bi0 += max_chunk_r) {
                const uint32_t chunk_r = (r_blk - bi0 < max_chunk_r) ? (r_blk - bi0) : max_chunk_r;
                for (uint32_t bj = 0u; bj < chunk_r; ++bj) {
                    const uint32_t bi = bi0 + bj;
                    uint8_t* dst = shared_stage + static_cast<size_t>(bj) * 512u;
                    if (bi * 8u + 8u <= rank_r) {
                        const uint32_t b8 = bi * 8u;
                        for (uint32_t ri = 0u; ri < 8u; ++ri) {
                            _mm512_store_si512(dst + ri * 64u,
                                               _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[b8 + ri]]) * 64u));
                        }
                    } else {
                        for (uint32_t ri = 0u; ri < 8u; ++ri) {
                            _mm512_store_si512(dst + ri * 64u, _mm512_load_si512(w_last + ri * 64u));
                        }
                    }
                }
                for (uint32_t ui = 0u; ui < 8u; ui += 2u) {
                    uint8_t* d0 = ab_buf + static_cast<size_t>(ui) * 512u;
                    uint8_t* d1 = d0 + 512u;
                    __m512i a0 = _mm512_load_si512(d0 + 0u * 64u);
                    __m512i a1 = _mm512_load_si512(d0 + 1u * 64u);
                    __m512i a2 = _mm512_load_si512(d0 + 2u * 64u);
                    __m512i a3 = _mm512_load_si512(d0 + 3u * 64u);
                    __m512i a4 = _mm512_load_si512(d0 + 4u * 64u);
                    __m512i a5 = _mm512_load_si512(d0 + 5u * 64u);
                    __m512i a6 = _mm512_load_si512(d0 + 6u * 64u);
                    __m512i a7 = _mm512_load_si512(d0 + 7u * 64u);
                    __m512i b0v = _mm512_load_si512(d1 + 0u * 64u);
                    __m512i b1v = _mm512_load_si512(d1 + 1u * 64u);
                    __m512i b2v = _mm512_load_si512(d1 + 2u * 64u);
                    __m512i b3v = _mm512_load_si512(d1 + 3u * 64u);
                    __m512i b4v = _mm512_load_si512(d1 + 4u * 64u);
                    __m512i b5v = _mm512_load_si512(d1 + 5u * 64u);
                    __m512i b6v = _mm512_load_si512(d1 + 6u * 64u);
                    __m512i b7v = _mm512_load_si512(d1 + 7u * 64u);
                    const uint64_t* u0 = plan->U_p_panels + static_cast<size_t>(ui) * r_blk + bi0;
                    const uint64_t* u1 = u0 + r_blk;
                    for (uint32_t bj = 0u; bj < chunk_r; ++bj) {
                        const uint64_t m0 = u0[bj];
                        const uint64_t m1 = u1[bj];
                        if ((m0 | m1) == 0u) continue;
                        const uint8_t* sb = shared_stage + static_cast<size_t>(bj) * 512u;
                        const __m512i vm0 = _mm512_set1_epi64(static_cast<long long>(m0));
                        const __m512i vm1 = _mm512_set1_epi64(static_cast<long long>(m1));
                        __m512i sv;
                        sv = _mm512_load_si512(sb + 0u * 64u); a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b0v = _mm512_xor_si512(b0v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                        sv = _mm512_load_si512(sb + 1u * 64u); a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b1v = _mm512_xor_si512(b1v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                        sv = _mm512_load_si512(sb + 2u * 64u); a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b2v = _mm512_xor_si512(b2v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                        sv = _mm512_load_si512(sb + 3u * 64u); a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b3v = _mm512_xor_si512(b3v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                        sv = _mm512_load_si512(sb + 4u * 64u); a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b4v = _mm512_xor_si512(b4v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                        sv = _mm512_load_si512(sb + 5u * 64u); a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b5v = _mm512_xor_si512(b5v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                        sv = _mm512_load_si512(sb + 6u * 64u); a6 = _mm512_xor_si512(a6, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b6v = _mm512_xor_si512(b6v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                        sv = _mm512_load_si512(sb + 7u * 64u); a7 = _mm512_xor_si512(a7, _mm512_gf2p8affine_epi64_epi8(sv, vm0, 0)); b7v = _mm512_xor_si512(b7v, _mm512_gf2p8affine_epi64_epi8(sv, vm1, 0));
                    }
                    _mm512_store_si512(d0 + 0u * 64u, a0); _mm512_store_si512(d0 + 1u * 64u, a1);
                    _mm512_store_si512(d0 + 2u * 64u, a2); _mm512_store_si512(d0 + 3u * 64u, a3);
                    _mm512_store_si512(d0 + 4u * 64u, a4); _mm512_store_si512(d0 + 5u * 64u, a5);
                    _mm512_store_si512(d0 + 6u * 64u, a6); _mm512_store_si512(d0 + 7u * 64u, a7);
                    _mm512_store_si512(d1 + 0u * 64u, b0v); _mm512_store_si512(d1 + 1u * 64u, b1v);
                    _mm512_store_si512(d1 + 2u * 64u, b2v); _mm512_store_si512(d1 + 3u * 64u, b3v);
                    _mm512_store_si512(d1 + 4u * 64u, b4v); _mm512_store_si512(d1 + 5u * 64u, b5v);
                    _mm512_store_si512(d1 + 6u * 64u, b6v); _mm512_store_si512(d1 + 7u * 64u, b7v);
                }
            }
        }
    }

    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        avx512_transpose_8x64_inline(ab_buf + static_cast<size_t>(bi) * 512u);
    }

    uint8_t* rh_buf = ab_buf;
    uint8_t* if_buf = ab_buf + 2048u;
    for (uint32_t r = 0u; r < 32u; ++r) {
        const __m512i a = _mm512_load_si512(rh_buf + static_cast<size_t>(r) * 64u);
        const __m512i b = _mm512_load_si512(if_buf + static_cast<size_t>(r) * 64u);
        _mm512_store_si512(rh_buf + static_cast<size_t>(r) * 64u,
                           _mm512_xor_si512(a, avx512_gf64_xt_vec(b, vpoly)));
    }

    // 4. Solve 32 x free_f Krylov pencil
    if (!avx512_execute_pencil_64_panels_inline(
            plan->pencil, plan->pencil_panels, plan->orig_A, plan->orig_B, rh_buf, if_buf, shared_stage)) {
        return false;
    }

    // 5. Recover I_p = w ^ Y * I_f and scatter inactive symbols into d_stripe
    if (!compact_w) {
        if (rank_r > 0u) {
            if (free_f > 0u) {
                const size_t f_padded = static_cast<size_t>(f_blk) * 8u;
                for (size_t z = free_f; z < f_padded; ++z) _mm512_store_si512(if_buf + z * 64u, vzero);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) avx512_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
                avx512_gfni_panel_matvec_impl(w_buf, if_buf, plan->Y_panels, r_blk, f_blk, true);
                for (uint32_t bj = 0u; bj < f_blk; ++bj) avx512_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
            }
            for (uint32_t bi = 0u; bi < r_blk; ++bi) avx512_transpose_8x64_inline(w_buf + static_cast<size_t>(bi) * 512u);
        }
        for (uint32_t i = 0u; i < rank_r; ++i) {
            _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[i]]) * 64u,
                               _mm512_load_si512(w_buf + static_cast<size_t>(i) * 64u));
        }
    } else if (rank_r > 0u) {
        if (free_f > 0u) {
            const size_t f_padded = static_cast<size_t>(f_blk) * 8u;
            for (size_t z = free_f; z < f_padded; ++z) _mm512_store_si512(if_buf + z * 64u, vzero);
            for (uint32_t bj = 0u; bj < f_blk; ++bj) avx512_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
        }
        for (uint32_t bi = 0u; bi < r_blk; ++bi) {
            const uint32_t r_base = bi * 8u;
            const uint32_t r_lim = (r_base + 8u <= rank_r) ? 8u : (rank_r - r_base);
            __m512i r0, r1, r2, r3, r4, r5, r6, r7;
            if (r_lim == 8u) {
                r0 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 0u]]) * 64u);
                r1 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 1u]]) * 64u);
                r2 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 2u]]) * 64u);
                r3 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 3u]]) * 64u);
                r4 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 4u]]) * 64u);
                r5 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 5u]]) * 64u);
                r6 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 6u]]) * 64u);
                r7 = _mm512_load_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 7u]]) * 64u);
            } else {
                r0 = _mm512_load_si512(w_last + 0u * 64u);
                r1 = _mm512_load_si512(w_last + 1u * 64u);
                r2 = _mm512_load_si512(w_last + 2u * 64u);
                r3 = _mm512_load_si512(w_last + 3u * 64u);
                r4 = _mm512_load_si512(w_last + 4u * 64u);
                r5 = _mm512_load_si512(w_last + 5u * 64u);
                r6 = _mm512_load_si512(w_last + 6u * 64u);
                r7 = _mm512_load_si512(w_last + 7u * 64u);
            }
            if (free_f > 0u) {
                const uint64_t* yrow = plan->Y_panels + static_cast<size_t>(bi) * f_blk;
                for (uint32_t bj = 0u; bj < f_blk; ++bj) {
                    const uint64_t mat = yrow[bj];
                    if (mat == 0u) continue;
                    const __m512i vm = _mm512_set1_epi64(static_cast<long long>(mat));
                    const uint8_t* sb = if_buf + static_cast<size_t>(bj) * 512u;
                    r0 = _mm512_xor_si512(r0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 0u * 64u), vm, 0));
                    r1 = _mm512_xor_si512(r1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 1u * 64u), vm, 0));
                    r2 = _mm512_xor_si512(r2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 2u * 64u), vm, 0));
                    r3 = _mm512_xor_si512(r3, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 3u * 64u), vm, 0));
                    r4 = _mm512_xor_si512(r4, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 4u * 64u), vm, 0));
                    r5 = _mm512_xor_si512(r5, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 5u * 64u), vm, 0));
                    r6 = _mm512_xor_si512(r6, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 6u * 64u), vm, 0));
                    r7 = _mm512_xor_si512(r7, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sb + 7u * 64u), vm, 0));
                }
            }
            avx512_transpose_8x64_regs(r0, r1, r2, r3, r4, r5, r6, r7);
            if (r_lim == 8u) {
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 0u]]) * 64u, r0);
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 1u]]) * 64u, r1);
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 2u]]) * 64u, r2);
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 3u]]) * 64u, r3);
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 4u]]) * 64u, r4);
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 5u]]) * 64u, r5);
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 6u]]) * 64u, r6);
                _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + 7u]]) * 64u, r7);
            } else {
                _mm512_store_si512(w_last + 0u * 64u, r0); _mm512_store_si512(w_last + 1u * 64u, r1);
                _mm512_store_si512(w_last + 2u * 64u, r2); _mm512_store_si512(w_last + 3u * 64u, r3);
                _mm512_store_si512(w_last + 4u * 64u, r4); _mm512_store_si512(w_last + 5u * 64u, r5);
                _mm512_store_si512(w_last + 6u * 64u, r6); _mm512_store_si512(w_last + 7u * 64u, r7);
                for (uint32_t ri = 0u; ri < r_lim; ++ri) {
                    _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + piv_cols[r_base + ri]]) * 64u,
                                       _mm512_load_si512(w_last + ri * 64u));
                }
            }
        }
        if (free_f > 0u) {
            for (uint32_t bj = 0u; bj < f_blk; ++bj) avx512_transpose_8x64_inline(if_buf + static_cast<size_t>(bj) * 512u);
        }
    }
    for (uint32_t c = 0u; c < free_f; ++c) {
        _mm512_store_si512(d_stripe + static_cast<size_t>(C[p0 + free_cols[c]]) * 64u,
                           _mm512_load_si512(if_buf + static_cast<size_t>(c) * 64u));
    }

    // 6. Build 8x16 nibble lookup table for Z_J inside free shared_stage (8 KiB, L1D-resident!) & replay pivots
    const uint8_t* zj_lut = nullptr;
    if (plan->num_surv_sys > 0u) {
        const uint8_t* zj_base = d_stripe + static_cast<size_t>(plan->J) * 64u;
        for (uint32_t nib = 0u; nib < 8u; ++nib) {
            uint8_t* lut = shared_stage + static_cast<size_t>(nib) * 1024u;
            const __m512i e0 = _mm512_load_si512(zj_base + static_cast<size_t>(31u - (nib * 4u + 0u)) * 64u);
            const __m512i e1 = _mm512_load_si512(zj_base + static_cast<size_t>(31u - (nib * 4u + 1u)) * 64u);
            const __m512i e2 = _mm512_load_si512(zj_base + static_cast<size_t>(31u - (nib * 4u + 2u)) * 64u);
            const __m512i e3 = _mm512_load_si512(zj_base + static_cast<size_t>(31u - (nib * 4u + 3u)) * 64u);
            const __m512i e01 = _mm512_xor_si512(e0, e1);
            _mm512_store_si512(lut +  0u * 64u, vzero);
            _mm512_store_si512(lut +  1u * 64u, e0);
            _mm512_store_si512(lut +  2u * 64u, e1);
            _mm512_store_si512(lut +  3u * 64u, e01);
            _mm512_store_si512(lut +  4u * 64u, e2);
            _mm512_store_si512(lut +  5u * 64u, _mm512_xor_si512(e2, e0));
            _mm512_store_si512(lut +  6u * 64u, _mm512_xor_si512(e2, e1));
            _mm512_store_si512(lut +  7u * 64u, _mm512_xor_si512(e2, e01));
            _mm512_store_si512(lut +  8u * 64u, e3);
            _mm512_store_si512(lut +  9u * 64u, _mm512_xor_si512(e3, e0));
            _mm512_store_si512(lut + 10u * 64u, _mm512_xor_si512(e3, e1));
            _mm512_store_si512(lut + 11u * 64u, _mm512_xor_si512(e3, e01));
            const __m512i e23 = _mm512_xor_si512(e2, e3);
            _mm512_store_si512(lut + 12u * 64u, e23);
            _mm512_store_si512(lut + 13u * 64u, _mm512_xor_si512(e23, e0));
            _mm512_store_si512(lut + 14u * 64u, _mm512_xor_si512(e23, e1));
            _mm512_store_si512(lut + 15u * 64u, _mm512_xor_si512(e23, e01));
        }
        zj_lut = shared_stage;
    }
    avx512_p32_run_pivots(*plan, input_ptrs, off, strip_len, d_stripe, zj_lut, nullptr);
    return true;
}

static void avx512_gfni_p32_emit_sys_64(const P32EmitSysPlan* plan,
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
    std::memcpy(zj_tr, d_stripe + static_cast<size_t>(J) * 64u, 2048u);
    for (uint32_t ub = 0u; ub < 4u; ++ub) {
        avx512_transpose_8x64_inline(zj_tr + static_cast<size_t>(ub) * 512u);
    }

    for (uint32_t bj = 0u; bj < kb; ++bj) {
        const uint8_t pres = sys_present[bj];
        if (pres == 0xFFu) continue;
        const uint32_t base = bj * 8u;
        if (k > 6000u && bj + 2u < kb && sys_present[bj + 2u] != 0xFFu) {
            const uint32_t nb = (bj + 2u) * 8u;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t npos = P0[nb + j];
                _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(L[npos]) * 64u), _MM_HINT_T0);
                if (npos >= 8u) {
                    _mm_prefetch(reinterpret_cast<const char*>(d_stripe + static_cast<size_t>(L[npos - 8u]) * 64u), _MM_HINT_T0);
                }
            }
        }

        auto load_q_row = [&](uint32_t pos) noexcept -> __m512i {
            const __m512i v0 = _mm512_load_si512(d_stripe + static_cast<size_t>(L[pos]) * 64u);
            return (pos >= 8u)
                ? _mm512_xor_si512(v0, _mm512_load_si512(d_stripe + static_cast<size_t>(L[pos - 8u]) * 64u))
                : v0;
        };
        const uint32_t pos0 = P0[base + 0u];
        const uint32_t pos1 = P0[base + 1u];
        const uint32_t pos2 = P0[base + 2u];
        const uint32_t pos3 = P0[base + 3u];
        const uint32_t pos4 = P0[base + 4u];
        const uint32_t pos5 = P0[base + 5u];
        const uint32_t pos6 = P0[base + 6u];
        const uint32_t pos7 = P0[base + 7u];

        __m512i r0 = load_q_row(pos0);
        __m512i r1 = load_q_row(pos1);
        __m512i r2 = load_q_row(pos2);
        __m512i r3 = load_q_row(pos3);
        __m512i r4 = load_q_row(pos4);
        __m512i r5 = load_q_row(pos5);
        __m512i r6 = load_q_row(pos6);
        __m512i r7 = load_q_row(pos7);
        avx512_transpose_8x64_regs(r0, r1, r2, r3, r4, r5, r6, r7);

        uint64_t pq0, pq1, pq2, pq3;
        if (opt_pqt != nullptr) {
            const uint64_t* pq = opt_pqt + static_cast<size_t>(bj) * 4u;
            pq0 = pq[0]; pq1 = pq[1]; pq2 = pq[2]; pq3 = pq[3];
        } else {
            const uint32_t t0 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos0));
            const uint32_t t1 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos1));
            const uint32_t t2 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos2));
            const uint32_t t3 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos3));
            const uint32_t t4 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos4));
            const uint32_t t5 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos5));
            const uint32_t t6 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos6));
            const uint32_t t7 = avx512_bitrev32(avx512_p32_raw_qtoe(xi_words, pos7));
            auto pack_byte = [&](uint32_t sh) noexcept -> uint64_t {
                return (static_cast<uint64_t>((t0 >> sh) & 0xFFu) << 56u) |
                       (static_cast<uint64_t>((t1 >> sh) & 0xFFu) << 48u) |
                       (static_cast<uint64_t>((t2 >> sh) & 0xFFu) << 40u) |
                       (static_cast<uint64_t>((t3 >> sh) & 0xFFu) << 32u) |
                       (static_cast<uint64_t>((t4 >> sh) & 0xFFu) << 24u) |
                       (static_cast<uint64_t>((t5 >> sh) & 0xFFu) << 16u) |
                       (static_cast<uint64_t>((t6 >> sh) & 0xFFu) <<  8u) |
                        static_cast<uint64_t>((t7 >> sh) & 0xFFu);
            };
            pq0 = pack_byte(0u); pq1 = pack_byte(8u); pq2 = pack_byte(16u); pq3 = pack_byte(24u);
        }

        const __m512i vm0 = _mm512_set1_epi64(static_cast<long long>(pq0));
        const __m512i vm1 = _mm512_set1_epi64(static_cast<long long>(pq1));
        const __m512i vm2 = _mm512_set1_epi64(static_cast<long long>(pq2));
        const __m512i vm3 = _mm512_set1_epi64(static_cast<long long>(pq3));
        const uint8_t* gb = G_blocks + base;
        const uint64_t g_blk =
            (static_cast<uint64_t>(gb[0]) << 56u) | (static_cast<uint64_t>(gb[1]) << 48u) |
            (static_cast<uint64_t>(gb[2]) << 40u) | (static_cast<uint64_t>(gb[3]) << 32u) |
            (static_cast<uint64_t>(gb[4]) << 24u) | (static_cast<uint64_t>(gb[5]) << 16u) |
            (static_cast<uint64_t>(gb[6]) <<  8u) |  static_cast<uint64_t>(gb[7]);
        const __m512i vg = _mm512_set1_epi64(static_cast<long long>(g_blk));

        auto apply_pqt_g = [&](__m512i cur, uint32_t p) noexcept -> __m512i {
            const __m512i a0 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 0u * 512u + p * 64u), vm0, 0);
            const __m512i a1 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 1u * 512u + p * 64u), vm1, 0);
            const __m512i a2 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 2u * 512u + p * 64u), vm2, 0);
            const __m512i a3 = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(zj_tr + 3u * 512u + p * 64u), vm3, 0);
            const __m512i sum = _mm512_ternarylogic_epi64(cur, _mm512_ternarylogic_epi64(a0, a1, a2, 0x96), a3, 0x96);
            return _mm512_gf2p8affine_epi64_epi8(sum, vg, 0);
        };
        r0 = apply_pqt_g(r0, 0u); r1 = apply_pqt_g(r1, 1u);
        r2 = apply_pqt_g(r2, 2u); r3 = apply_pqt_g(r3, 3u);
        r4 = apply_pqt_g(r4, 4u); r5 = apply_pqt_g(r5, 5u);
        r6 = apply_pqt_g(r6, 6u); r7 = apply_pqt_g(r7, 7u);
        avx512_transpose_8x64_regs(r0, r1, r2, r3, r4, r5, r6, r7);

        auto store_missing = [&](uint32_t j, __m512i val) noexcept {
            if (((pres >> j) & 1u) != 0u) return;
            const uint16_t slot = out_to_slot[base + j];
            uint8_t* dst = borrow ? pkt_slots[slot] : (staging_base + static_cast<size_t>(slot) * stage_stride);
            if (strip_len == 64u) _mm512_storeu_si512(dst + off, val);
            else                  store_strip_u512(dst + off, val, strip_len);
        };
        store_missing(0u, r0); store_missing(1u, r1);
        store_missing(2u, r2); store_missing(3u, r3);
        store_missing(4u, r4); store_missing(5u, r5);
        store_missing(6u, r6); store_missing(7u, r7);
    }
}

// ============================================================================
// Cycle-2 Coarse S-5 SIMD Leaves (Cauchy GF16/GF32 8-Dst Tiled + B32 GFNI Dense)
// ============================================================================

static inline __m512i avx512_gf16_mac_one(__m512i acc, __m512i v, __m512i vs, uint16_t c) noexcept {
    if (c == 0u) return acc;
    if (c == 1u) return _mm512_xor_si512(acc, v);
    const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
    const __m512i k_dir = _mm512_set1_epi16(static_cast<short>(avx512_s5_pack2_iso(b0, static_cast<uint8_t>(b0 ^ b1))));
    const __m512i k_crs = _mm512_set1_epi16(static_cast<short>(avx512_s5_pack2_iso(kAvx512S5Gf8.mul20[b1], b1)));
    return _mm512_ternarylogic_epi64(acc, _mm512_gf2p8mul_epi8(v, k_dir), _mm512_gf2p8mul_epi8(vs, k_crs), 0x96);
}

static void avx512_gfni_gf16_cauchy_accum(uint8_t* const* dst_ptrs,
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

    const __m512i vzero = _mm512_setzero_si512();

    auto finalize_128 = [&](uint8_t* dst, __m512i a0, __m512i a1, __m512i a2, bool first_zero) noexcept {
        const __m512i v20  = avx512_s5_bcast_mat(0x20u);
        const __m512i out0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(a1, v20, 0));
        const __m512i out1 = _mm512_xor_si512(a2, a0);
        __m512i z0 = _mm512_unpacklo_epi8(out0, out1);
        __m512i z1 = _mm512_unpackhi_epi8(out0, out1);
        if (!first_zero) {
            z0 = _mm512_xor_si512(z0, _mm512_loadu_si512(dst));
            z1 = _mm512_xor_si512(z1, _mm512_loadu_si512(dst + 64u));
        }
        _mm512_storeu_si512(dst,       z0);
        _mm512_storeu_si512(dst + 64u, z1);
    };

    // 256 B Deferred-Karatsuba kernel (2 dsts x 256 B = 12 ZMM accs; halves vpbroadcastb & loads!)
    alignas(64) uint8_t sp_buf[64u * 192u];
    size_t pos = 0u;
    for (; pos + 256u <= total_n; pos += 256u) {
        const size_t cur_off = off + pos;
        for (size_t s0 = 0u; s0 < src_count; s0 += 32u) {
            const size_t sub_s = (src_count - s0 < 32u) ? (src_count - s0) : 32u;
            const bool first_zero = zero_dst && (s0 == 0u);
            {
                const __m512i sh_de = avx512_bcast128_shuf(_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15));
                for (size_t s = 0u; s < sub_s; ++s) {
                    const uint8_t* p = src_ptrs[s0 + s] + cur_off;
                    uint8_t* out_s = sp_buf + s * 384u;
                    const __m512i t0 = _mm512_shuffle_epi8(_mm512_loadu_si512(p),         sh_de);
                    const __m512i t1 = _mm512_shuffle_epi8(_mm512_loadu_si512(p + 64u),   sh_de);
                    const __m512i p0 = _mm512_unpacklo_epi64(t0, t1);
                    const __m512i p1 = _mm512_unpackhi_epi64(t0, t1);
                    _mm512_store_si512(out_s + 0u * 64u, p0);
                    _mm512_store_si512(out_s + 1u * 64u, p1);
                    _mm512_store_si512(out_s + 2u * 64u, _mm512_xor_si512(p0, p1));

                    const __m512i t2 = _mm512_shuffle_epi8(_mm512_loadu_si512(p + 128u),  sh_de);
                    const __m512i t3 = _mm512_shuffle_epi8(_mm512_loadu_si512(p + 192u),  sh_de);
                    const __m512i q0 = _mm512_unpacklo_epi64(t2, t3);
                    const __m512i q1 = _mm512_unpackhi_epi64(t2, t3);
                    _mm512_store_si512(out_s + 3u * 64u, q0);
                    _mm512_store_si512(out_s + 4u * 64u, q1);
                    _mm512_store_si512(out_s + 5u * 64u, _mm512_xor_si512(q0, q1));
                }
            }
            size_t d = 0u;
            for (; d + 2u <= dst_count; d += 2u) {
                __m512i a00 = vzero, a01 = vzero, a02 = vzero, a03 = vzero, a04 = vzero, a05 = vzero;
                __m512i a10 = vzero, a11 = vzero, a12 = vzero, a13 = vzero, a14 = vzero, a15 = vzero;
                const uint16_t* c0 = coeffs + (d + 0u) * coeff_stride + s0;
                const uint16_t* c1 = coeffs + (d + 1u) * coeff_stride + s0;
                const uint8_t* sp = sp_buf;
                for (size_t s = 0u; s < sub_s; ++s, sp += 384u) {
                    const uint16_t w0 = c0[s];
                    const uint8_t u00 = static_cast<uint8_t>(w0), u01 = static_cast<uint8_t>(w0 >> 8u);
                    const uint16_t w1 = c1[s];
                    const uint8_t u10 = static_cast<uint8_t>(w1), u11 = static_cast<uint8_t>(w1 >> 8u);

                    {
                        const __m512i k00 = avx512_s5_bcast_mat(u00);
                        const __m512i k10 = avx512_s5_bcast_mat(u10);
                        const __m512i r0 = _mm512_load_si512(sp + 0u * 64u);
                        const __m512i r3 = _mm512_load_si512(sp + 3u * 64u);
                        a00 = _mm512_xor_si512(a00, _mm512_gf2p8affine_epi64_epi8(r0, k00, 0));
                        a03 = _mm512_xor_si512(a03, _mm512_gf2p8affine_epi64_epi8(r3, k00, 0));
                        a10 = _mm512_xor_si512(a10, _mm512_gf2p8affine_epi64_epi8(r0, k10, 0));
                        a13 = _mm512_xor_si512(a13, _mm512_gf2p8affine_epi64_epi8(r3, k10, 0));
                    }
#if defined(__GNUC__) && !defined(__clang__)
                    asm volatile("" : "+v"(a00), "+v"(a03), "+v"(a10), "+v"(a13));
#endif
                    {
                        const __m512i k01 = avx512_s5_bcast_mat(u01);
                        const __m512i k11 = avx512_s5_bcast_mat(u11);
                        const __m512i r0 = _mm512_load_si512(sp + 1u * 64u);
                        const __m512i r3 = _mm512_load_si512(sp + 4u * 64u);
                        a01 = _mm512_xor_si512(a01, _mm512_gf2p8affine_epi64_epi8(r0, k01, 0));
                        a04 = _mm512_xor_si512(a04, _mm512_gf2p8affine_epi64_epi8(r3, k01, 0));
                        a11 = _mm512_xor_si512(a11, _mm512_gf2p8affine_epi64_epi8(r0, k11, 0));
                        a14 = _mm512_xor_si512(a14, _mm512_gf2p8affine_epi64_epi8(r3, k11, 0));
                    }
#if defined(__GNUC__) && !defined(__clang__)
                    asm volatile("" : "+v"(a01), "+v"(a04), "+v"(a11), "+v"(a14));
#endif
                    {
                        const __m512i k02 = avx512_s5_bcast_mat(static_cast<uint8_t>(u00 ^ u01));
                        const __m512i k12 = avx512_s5_bcast_mat(static_cast<uint8_t>(u10 ^ u11));
                        const __m512i r0 = _mm512_load_si512(sp + 2u * 64u);
                        const __m512i r3 = _mm512_load_si512(sp + 5u * 64u);
                        a02 = _mm512_xor_si512(a02, _mm512_gf2p8affine_epi64_epi8(r0, k02, 0));
                        a05 = _mm512_xor_si512(a05, _mm512_gf2p8affine_epi64_epi8(r3, k02, 0));
                        a12 = _mm512_xor_si512(a12, _mm512_gf2p8affine_epi64_epi8(r0, k12, 0));
                        a15 = _mm512_xor_si512(a15, _mm512_gf2p8affine_epi64_epi8(r3, k12, 0));
                    }
                }
                finalize_128(dst_ptrs[d + 0u] + cur_off,         a00, a01, a02, first_zero);
                finalize_128(dst_ptrs[d + 0u] + cur_off + 128u,  a03, a04, a05, first_zero);
                finalize_128(dst_ptrs[d + 1u] + cur_off,         a10, a11, a12, first_zero);
                finalize_128(dst_ptrs[d + 1u] + cur_off + 128u,  a13, a14, a15, first_zero);
            }
            for (; d < dst_count; ++d) {
                __m512i a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero, a4 = vzero, a5 = vzero;
                const uint16_t* c0 = coeffs + d * coeff_stride + s0;
                const uint8_t* sp = sp_buf;
                for (size_t s = 0u; s < sub_s; ++s, sp += 384u) {
                    const uint16_t w = c0[s];
                    const uint8_t u0 = static_cast<uint8_t>(w), u1 = static_cast<uint8_t>(w >> 8u);
                    const __m512i k0 = avx512_s5_bcast_mat(u0);
                    const __m512i k1 = avx512_s5_bcast_mat(u1);
                    const __m512i k2 = avx512_s5_bcast_mat(static_cast<uint8_t>(u0 ^ u1));
                    a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 0u * 64u), k0, 0));
                    a3 = _mm512_xor_si512(a3, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 3u * 64u), k0, 0));
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 1u * 64u), k1, 0));
                    a4 = _mm512_xor_si512(a4, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 4u * 64u), k1, 0));
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 2u * 64u), k2, 0));
                    a5 = _mm512_xor_si512(a5, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 5u * 64u), k2, 0));
                }
                finalize_128(dst_ptrs[d] + cur_off,        a0, a1, a2, first_zero);
                finalize_128(dst_ptrs[d] + cur_off + 128u, a3, a4, a5, first_zero);
            }
        }
    }

    // Optional single 128 B Deferred-Karatsuba chunk
    if (pos + 128u <= total_n) {
        const size_t cur_off = off + pos;
        for (size_t s0 = 0u; s0 < src_count; s0 += 64u) {
            const size_t sub_s = (src_count - s0 < 64u) ? (src_count - s0) : 64u;
            const bool first_zero = zero_dst && (s0 == 0u);
            {
                const __m512i sh_de = avx512_bcast128_shuf(_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15));
                for (size_t s = 0u; s < sub_s; ++s) {
                    const uint8_t* p = src_ptrs[s0 + s] + cur_off;
                    const __m512i t0 = _mm512_shuffle_epi8(_mm512_loadu_si512(p), sh_de);
                    const __m512i t1 = _mm512_shuffle_epi8(_mm512_loadu_si512(p + 64u), sh_de);
                    const __m512i p0 = _mm512_unpacklo_epi64(t0, t1);
                    const __m512i p1 = _mm512_unpackhi_epi64(t0, t1);
                    uint8_t* out_s = sp_buf + s * 192u;
                    _mm512_store_si512(out_s,         p0);
                    _mm512_store_si512(out_s + 64u,   p1);
                    _mm512_store_si512(out_s + 128u,  _mm512_xor_si512(p0, p1));
                }
            }
            for (size_t d = 0u; d < dst_count; ++d) {
                __m512i a0 = vzero, a1 = vzero, a2 = vzero;
                const uint16_t* c0 = coeffs + d * coeff_stride + s0;
                const uint8_t* sp = sp_buf;
                for (size_t s = 0u; s < sub_s; ++s, sp += 192u) {
                    const uint16_t w = c0[s];
                    const uint8_t u0 = static_cast<uint8_t>(w), u1 = static_cast<uint8_t>(w >> 8u);
                    a0 = _mm512_xor_si512(a0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp),        avx512_s5_bcast_mat(u0), 0));
                    a1 = _mm512_xor_si512(a1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 64u),  avx512_s5_bcast_mat(u1), 0));
                    a2 = _mm512_xor_si512(a2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 128u), avx512_s5_bcast_mat(static_cast<uint8_t>(u0 ^ u1)), 0));
                }
                finalize_128(dst_ptrs[d] + cur_off, a0, a1, a2, first_zero);
            }
        }
        pos += 128u;
    }

    // Remaining < 128 B tail in <= 64 B strips
    if (pos < total_n) {
        const __m512i v_iso = _mm512_set1_epi64(static_cast<long long>(kAvx512S5PascalIso));
        const __m512i shuf16 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
        for (; pos < total_n; pos += 64u) {
            const size_t n = (total_n - pos < 64u) ? (total_n - pos) : 64u;
            const size_t cur_off = off + pos;
            const bool full64 = (n == 64u);
            const __mmask64 km = full64 ? ~uint64_t{0u} : ((uint64_t{1u} << n) - 1u);
            auto load_d = [&](const uint8_t* p) noexcept -> __m512i {
                if (zero_dst) return vzero;
                return _mm512_gf2p8affine_epi64_epi8(
                    full64 ? _mm512_loadu_si512(p) : _mm512_maskz_loadu_epi8(km, p), v_iso, 0);
            };
            auto store_d = [&](uint8_t* p, __m512i v) noexcept {
                const __m512i vo = _mm512_gf2p8affine_epi64_epi8(v, v_iso, 0);
                if (full64) _mm512_storeu_si512(p, vo);
                else        _mm512_mask_storeu_epi8(p, km, vo);
            };
            for (size_t d = 0u; d < dst_count; ++d) {
                __m512i a0 = load_d(dst_ptrs[d] + cur_off);
                const uint16_t* c0 = coeffs + d * coeff_stride;
                for (size_t s = 0u; s < src_count; ++s) {
                    const __m512i v = _mm512_gf2p8affine_epi64_epi8(
                        full64 ? _mm512_loadu_si512(src_ptrs[s] + cur_off)
                               : _mm512_maskz_loadu_epi8(km, src_ptrs[s] + cur_off),
                        v_iso, 0);
                    a0 = avx512_gf16_mac_one(a0, v, _mm512_shuffle_epi8(v, shuf16), c0[s]);
                }
                store_d(dst_ptrs[d] + cur_off, a0);
            }
        }
    }
}

static inline __m512i avx512_gf32_mac_one(__m512i acc, __m512i v0, __m512i v1, __m512i v2, __m512i v3, uint32_t c) noexcept {
    if (c == 0u) return acc;
    if (c == 1u) return _mm512_xor_si512(acc, v0);
    const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((c >> 8u) & 0xFFu);
    const uint8_t b2 = static_cast<uint8_t>((c >> 16u) & 0xFFu);
    const uint8_t b3 = static_cast<uint8_t>((c >> 24u) & 0xFFu);
    const uint8_t c0 = kAvx512S5Gf8.mul6c[b3];
    const uint8_t c1 = kAvx512S5Gf8.mul20[static_cast<uint8_t>(b2 ^ b3)];
    const __m512i k0 = _mm512_set1_epi32(avx512_pack4_u8(b0, static_cast<uint8_t>(b0 ^ b1),
                                                         static_cast<uint8_t>(b0 ^ b2),
                                                         static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3)));
    const __m512i k1 = _mm512_set1_epi32(avx512_pack4_u8(kAvx512S5Gf8.mul20[b1], b1,
                                                         kAvx512S5Gf8.mul20[static_cast<uint8_t>(b1 ^ b3)],
                                                         static_cast<uint8_t>(b1 ^ b3)));
    const __m512i t0 = _mm512_ternarylogic_epi64(acc, _mm512_gf2p8mul_epi8(v0, k0), _mm512_gf2p8mul_epi8(v1, k1), 0x96);
    const __m512i k2 = _mm512_set1_epi32(avx512_pack4_u8(c0, static_cast<uint8_t>(c0 ^ c1),
                                                         b2, static_cast<uint8_t>(b2 ^ b3)));
    const __m512i k3 = _mm512_set1_epi32(avx512_pack4_u8(kAvx512S5Gf8.mul20[c1], c1,
                                                         kAvx512S5Gf8.mul20[b3], b3));
    return _mm512_ternarylogic_epi64(t0, _mm512_gf2p8mul_epi8(v2, k2), _mm512_gf2p8mul_epi8(v3, k3), 0x96);
}

#if defined(_MSC_VER)
#define V2_AVX512_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define V2_AVX512_NOINLINE __attribute__((noinline))
#else
#define V2_AVX512_NOINLINE
#endif

static V2_AVX512_NOINLINE void avx512_gf32_deinterleave_256(const uint8_t* p, uint8_t* out_576) noexcept {
    const __m512i sh4 = avx512_bcast128_shuf(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    const __m512i t0 = _mm512_shuffle_epi8(_mm512_loadu_si512(p),         sh4);
    const __m512i t1 = _mm512_shuffle_epi8(_mm512_loadu_si512(p + 64u),   sh4);
    const __m512i t2 = _mm512_shuffle_epi8(_mm512_loadu_si512(p + 128u),  sh4);
    const __m512i t3 = _mm512_shuffle_epi8(_mm512_loadu_si512(p + 192u),  sh4);
    const __m512i u0 = _mm512_unpacklo_epi32(t0, t1);
    const __m512i u1 = _mm512_unpackhi_epi32(t0, t1);
    const __m512i u2 = _mm512_unpacklo_epi32(t2, t3);
    const __m512i u3 = _mm512_unpackhi_epi32(t2, t3);
    const __m512i p0 = _mm512_unpacklo_epi64(u0, u2);
    const __m512i p1 = _mm512_unpackhi_epi64(u0, u2);
    const __m512i p2 = _mm512_unpacklo_epi64(u1, u3);
    const __m512i p3 = _mm512_unpackhi_epi64(u1, u3);
    const __m512i p01 = _mm512_xor_si512(p0, p1);
    const __m512i p23 = _mm512_xor_si512(p2, p3);
    _mm512_store_si512(out_576 + 0u * 64u, p0);
    _mm512_store_si512(out_576 + 1u * 64u, p1);
    _mm512_store_si512(out_576 + 2u * 64u, p01);
    _mm512_store_si512(out_576 + 3u * 64u, p2);
    _mm512_store_si512(out_576 + 4u * 64u, p3);
    _mm512_store_si512(out_576 + 5u * 64u, p23);
    _mm512_store_si512(out_576 + 6u * 64u, _mm512_xor_si512(p0, p2));
    _mm512_store_si512(out_576 + 7u * 64u, _mm512_xor_si512(p1, p3));
    _mm512_store_si512(out_576 + 8u * 64u, _mm512_xor_si512(p01, p23));
}

static inline void avx512_gf32_finalize_256(uint8_t* dst,
                                            __m512i l0, __m512i l1, __m512i l2,
                                            __m512i h0, __m512i h1, __m512i h2,
                                            __m512i s0v, __m512i s1v, __m512i s2v,
                                            bool first_zero) noexcept {
    const __m512i v20 = avx512_s5_bcast_mat(0x20u);
    const __m512i lo0 = _mm512_xor_si512(l0, _mm512_gf2p8affine_epi64_epi8(l1, v20, 0));
    const __m512i lo1 = _mm512_xor_si512(l2, l0);
    const __m512i hi0 = _mm512_xor_si512(h0, _mm512_gf2p8affine_epi64_epi8(h1, v20, 0));
    const __m512i hi1 = _mm512_xor_si512(h2, h0);
    const __m512i o2  = _mm512_xor_si512(_mm512_xor_si512(s0v, _mm512_gf2p8affine_epi64_epi8(s1v, v20, 0)), lo0);
    const __m512i o3  = _mm512_xor_si512(_mm512_xor_si512(s2v, s0v), lo1);
    const __m512i o0  = _mm512_xor_si512(lo0, _mm512_gf2p8affine_epi64_epi8(hi1, avx512_s5_bcast_mat(0x74u), 0));
    const __m512i o1  = _mm512_xor_si512(lo1, _mm512_gf2p8affine_epi64_epi8(_mm512_xor_si512(hi0, hi1), v20, 0));
    {
        const __m512i w0 = _mm512_unpacklo_epi8(o0, o1);
        const __m512i w2 = _mm512_unpacklo_epi8(o2, o3);
        __m512i z0 = _mm512_unpacklo_epi16(w0, w2);
        __m512i z1 = _mm512_unpackhi_epi16(w0, w2);
        if (!first_zero) {
            z0 = _mm512_xor_si512(z0, _mm512_loadu_si512(dst));
            z1 = _mm512_xor_si512(z1, _mm512_loadu_si512(dst + 64u));
        }
        _mm512_storeu_si512(dst,       z0);
        _mm512_storeu_si512(dst + 64u, z1);
    }
    {
        const __m512i w1 = _mm512_unpackhi_epi8(o0, o1);
        const __m512i w3 = _mm512_unpackhi_epi8(o2, o3);
        __m512i z2 = _mm512_unpacklo_epi16(w1, w3);
        __m512i z3 = _mm512_unpackhi_epi16(w1, w3);
        if (!first_zero) {
            z2 = _mm512_xor_si512(z2, _mm512_loadu_si512(dst + 128u));
            z3 = _mm512_xor_si512(z3, _mm512_loadu_si512(dst + 192u));
        }
        _mm512_storeu_si512(dst + 128u, z2);
        _mm512_storeu_si512(dst + 192u, z3);
    }
}

static V2_AVX512_NOINLINE void avx512_gf32_accum_256_one(uint8_t* dst,
                                                         const uint8_t* sp_buf,
                                                         const uint32_t* c0,
                                                         size_t sub_s,
                                                         bool first_zero) noexcept {
    if (sub_s == 0u) return;
    __m512i al0 = _mm512_setzero_si512(), al1 = al0, al2 = al0;
    __m512i ah0 = al0, ah1 = al0, ah2 = al0;
    __m512i as0 = al0, as1 = al0, as2 = al0;
    const uint8_t* sp = sp_buf;
    size_t s = 0u;
    do {
        const uint32_t w0 = c0[s];
        const uint8_t u0 = static_cast<uint8_t>(w0);
        const uint8_t u1 = static_cast<uint8_t>(w0 >> 8u);
        const uint8_t u2 = static_cast<uint8_t>(w0 >> 16u);
        const uint8_t u3 = static_cast<uint8_t>(w0 >> 24u);
        const uint8_t u01 = static_cast<uint8_t>(u0 ^ u1);
        const uint8_t u23 = static_cast<uint8_t>(u2 ^ u3);
        al0 = _mm512_xor_si512(al0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 0u * 64u), avx512_s5_bcast_mat(u0), 0));
        al1 = _mm512_xor_si512(al1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 1u * 64u), avx512_s5_bcast_mat(u1), 0));
        al2 = _mm512_xor_si512(al2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 2u * 64u), avx512_s5_bcast_mat(u01), 0));
        ah0 = _mm512_xor_si512(ah0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 3u * 64u), avx512_s5_bcast_mat(u2), 0));
        ah1 = _mm512_xor_si512(ah1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 4u * 64u), avx512_s5_bcast_mat(u3), 0));
        ah2 = _mm512_xor_si512(ah2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 5u * 64u), avx512_s5_bcast_mat(u23), 0));
        as0 = _mm512_xor_si512(as0, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 6u * 64u), avx512_s5_bcast_mat(static_cast<uint8_t>(u0 ^ u2)), 0));
        as1 = _mm512_xor_si512(as1, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 7u * 64u), avx512_s5_bcast_mat(static_cast<uint8_t>(u1 ^ u3)), 0));
        as2 = _mm512_xor_si512(as2, _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(sp + 8u * 64u), avx512_s5_bcast_mat(static_cast<uint8_t>(u01 ^ u23)), 0));
        sp += 576u;
    } while (++s < sub_s);
    avx512_gf32_finalize_256(dst, al0, al1, al2, ah0, ah1, ah2, as0, as1, as2, first_zero);
}

static void avx512_gfni_gf32_cauchy_accum(uint8_t* const* dst_ptrs,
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

    // 256 B 2-level Deferred-Karatsuba kernel (9 ZMM accs -> GUARANTEED 0 ZMM spills!)
    alignas(64) uint8_t sp_buf[32u * 576u];
    size_t pos = 0u;
    for (; pos + 256u <= total_n; pos += 256u) {
        const size_t cur_off = off + pos;
        for (size_t s0 = 0u; s0 < src_count; s0 += 32u) {
            const size_t sub_s = (src_count - s0 < 32u) ? (src_count - s0) : 32u;
            const bool first_zero = zero_dst && (s0 == 0u);
            for (size_t s = 0u; s < sub_s; ++s) {
                avx512_gf32_deinterleave_256(src_ptrs[s0 + s] + cur_off, sp_buf + s * 576u);
            }
            for (size_t d = 0u; d < dst_count; ++d) {
                avx512_gf32_accum_256_one(dst_ptrs[d] + cur_off, sp_buf, coeffs + d * coeff_stride + s0, sub_s, first_zero);
            }
        }
    }

    // Remaining < 256 B tail in <= 64 B strips
    if (pos < total_n) {
        const __m512i vzero = _mm512_setzero_si512();
        const __m512i v_iso = _mm512_set1_epi64(static_cast<long long>(kAvx512S5PascalIso));
        const __m512i sh1 = avx512_bcast128_shuf(_mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
        const __m512i sh2 = avx512_bcast128_shuf(_mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
        const __m512i sh3 = avx512_bcast128_shuf(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
        for (; pos < total_n; pos += 64u) {
            const size_t n = (total_n - pos < 64u) ? (total_n - pos) : 64u;
            const size_t cur_off = off + pos;
            const bool full64 = (n == 64u);
            const __mmask64 km = full64 ? ~uint64_t{0u} : ((uint64_t{1u} << n) - 1u);
            auto load_d = [&](const uint8_t* p) noexcept -> __m512i {
                if (zero_dst) return vzero;
                return _mm512_gf2p8affine_epi64_epi8(
                    full64 ? _mm512_loadu_si512(p) : _mm512_maskz_loadu_epi8(km, p), v_iso, 0);
            };
            auto store_d = [&](uint8_t* p, __m512i v) noexcept {
                const __m512i vo = _mm512_gf2p8affine_epi64_epi8(v, v_iso, 0);
                if (full64) _mm512_storeu_si512(p, vo);
                else        _mm512_mask_storeu_epi8(p, km, vo);
            };
            for (size_t d = 0u; d < dst_count; ++d) {
                __m512i a0 = load_d(dst_ptrs[d] + cur_off);
                const uint32_t* c0 = coeffs + d * coeff_stride;
                for (size_t s = 0u; s < src_count; ++s) {
                    const __m512i v0 = _mm512_gf2p8affine_epi64_epi8(
                        full64 ? _mm512_loadu_si512(src_ptrs[s] + cur_off)
                               : _mm512_maskz_loadu_epi8(km, src_ptrs[s] + cur_off),
                        v_iso, 0);
                    a0 = avx512_gf32_mac_one(a0, v0, _mm512_shuffle_epi8(v0, sh1),
                                             _mm512_shuffle_epi8(v0, sh2), _mm512_shuffle_epi8(v0, sh3), c0[s]);
                }
                store_d(dst_ptrs[d] + cur_off, a0);
            }
        }
    }
}

static inline uint64_t avx512_pack_8x8_gfni_col_bytes(uint64_t x) noexcept {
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

static void avx512_gfni_b32_dense_accum_64(uint8_t* rhs_a,
                                           uint8_t* rhs_b,
                                           const uint64_t* tags,
                                           const uint8_t* const* ptrs,
                                           size_t count,
                                           size_t off,
                                           size_t strip_len,
                                           bool zero_first,
                                           bool finalize_xt) noexcept {
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vpoly = _mm512_set1_epi64(0x1B);
    if (zero_first) {
        for (uint32_t i = 0u; i < 32u; ++i) {
            _mm512_storeu_si512(rhs_a + static_cast<size_t>(i) * 64u, vzero);
            _mm512_storeu_si512(rhs_b + static_cast<size_t>(i) * 64u, vzero);
        }
    }
    const bool full64 = (strip_len == 64u);
    auto load_s = [&](const uint8_t* p) noexcept -> __m512i {
        return full64 ? _mm512_loadu_si512(p) : load_strip_u512(p, strip_len);
    };

    for (size_t s = 0u; s < count; s += 8u) {
        const size_t rem = (count - s < 8u) ? (count - s) : 8u;
        __m512i r0 = (rem > 0u) ? load_s(ptrs[s + 0u] + off) : vzero;
        __m512i r1 = (rem > 1u) ? load_s(ptrs[s + 1u] + off) : vzero;
        __m512i r2 = (rem > 2u) ? load_s(ptrs[s + 2u] + off) : vzero;
        __m512i r3 = (rem > 3u) ? load_s(ptrs[s + 3u] + off) : vzero;
        __m512i r4 = (rem > 4u) ? load_s(ptrs[s + 4u] + off) : vzero;
        __m512i r5 = (rem > 5u) ? load_s(ptrs[s + 5u] + off) : vzero;
        __m512i r6 = (rem > 6u) ? load_s(ptrs[s + 6u] + off) : vzero;
        __m512i r7 = (rem > 7u) ? load_s(ptrs[s + 7u] + off) : vzero;
        avx512_transpose_8x64_regs(r0, r1, r2, r3, r4, r5, r6, r7);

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
        auto accum_blk = [&](uint8_t* dst, uint64_t cb) noexcept {
            if (cb == 0u) return;
            const __m512i vm = _mm512_set1_epi64(static_cast<long long>(avx512_pack_8x8_gfni_col_bytes(cb)));
            _mm512_storeu_si512(dst + 0u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 0u * 64u), _mm512_gf2p8affine_epi64_epi8(r0, vm, 0)));
            _mm512_storeu_si512(dst + 1u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 1u * 64u), _mm512_gf2p8affine_epi64_epi8(r1, vm, 0)));
            _mm512_storeu_si512(dst + 2u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 2u * 64u), _mm512_gf2p8affine_epi64_epi8(r2, vm, 0)));
            _mm512_storeu_si512(dst + 3u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 3u * 64u), _mm512_gf2p8affine_epi64_epi8(r3, vm, 0)));
            _mm512_storeu_si512(dst + 4u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 4u * 64u), _mm512_gf2p8affine_epi64_epi8(r4, vm, 0)));
            _mm512_storeu_si512(dst + 5u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 5u * 64u), _mm512_gf2p8affine_epi64_epi8(r5, vm, 0)));
            _mm512_storeu_si512(dst + 6u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 6u * 64u), _mm512_gf2p8affine_epi64_epi8(r6, vm, 0)));
            _mm512_storeu_si512(dst + 7u * 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + 7u * 64u), _mm512_gf2p8affine_epi64_epi8(r7, vm, 0)));
        };
        accum_blk(rhs_a + 0u * 512u, col_b[0]);
        accum_blk(rhs_a + 1u * 512u, col_b[1]);
        accum_blk(rhs_a + 2u * 512u, col_b[2]);
        accum_blk(rhs_a + 3u * 512u, col_b[3]);
        accum_blk(rhs_b + 0u * 512u, col_b[4]);
        accum_blk(rhs_b + 1u * 512u, col_b[5]);
        accum_blk(rhs_b + 2u * 512u, col_b[6]);
        accum_blk(rhs_b + 3u * 512u, col_b[7]);
    }

    if (finalize_xt) {
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            avx512_transpose_8x64_inline(rhs_a + static_cast<size_t>(bi) * 512u);
            avx512_transpose_8x64_inline(rhs_b + static_cast<size_t>(bi) * 512u);
        }
        for (uint32_t r = 0u; r < 32u; ++r) {
            uint8_t* pa = rhs_a + static_cast<size_t>(r) * 64u;
            const __m512i va = _mm512_loadu_si512(pa);
            const __m512i vb = _mm512_loadu_si512(rhs_b + static_cast<size_t>(r) * 64u);
            _mm512_storeu_si512(pa, _mm512_xor_si512(va, avx512_gf64_xt_vec(vb, vpoly)));
        }
    }
}

static void avx512_gfni_xor_many_rows(uint8_t* dst,
                                      const uint8_t* const* srcs,
                                      size_t src_count,
                                      size_t bytes,
                                      bool zero_dst) noexcept {
    if (bytes == 0u) return;
    if (src_count == 0u) {
        if (zero_dst) std::memset(dst, 0, bytes);
        return;
    }
    const __m512i vzero = _mm512_setzero_si512();
    size_t off = 0u;
    for (; off + 256u <= bytes; off += 256u) {
        __m512i a0 = zero_dst ? vzero : _mm512_loadu_si512(dst + off);
        __m512i a1 = zero_dst ? vzero : _mm512_loadu_si512(dst + off + 64u);
        __m512i a2 = zero_dst ? vzero : _mm512_loadu_si512(dst + off + 128u);
        __m512i a3 = zero_dst ? vzero : _mm512_loadu_si512(dst + off + 192u);
        size_t i = 0u;
        for (; i + 2u <= src_count; i += 2u) {
            const uint8_t* s0 = srcs[i] + off;
            const uint8_t* s1 = srcs[i + 1u] + off;
            a0 = _mm512_ternarylogic_epi64(a0, _mm512_loadu_si512(s0),        _mm512_loadu_si512(s1),        0x96);
            a1 = _mm512_ternarylogic_epi64(a1, _mm512_loadu_si512(s0 + 64u),  _mm512_loadu_si512(s1 + 64u),  0x96);
            a2 = _mm512_ternarylogic_epi64(a2, _mm512_loadu_si512(s0 + 128u), _mm512_loadu_si512(s1 + 128u), 0x96);
            a3 = _mm512_ternarylogic_epi64(a3, _mm512_loadu_si512(s0 + 192u), _mm512_loadu_si512(s1 + 192u), 0x96);
        }
        if (i < src_count) {
            const uint8_t* s0 = srcs[i] + off;
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(s0));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(s0 + 64u));
            a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(s0 + 128u));
            a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(s0 + 192u));
        }
        _mm512_storeu_si512(dst + off,        a0);
        _mm512_storeu_si512(dst + off + 64u,  a1);
        _mm512_storeu_si512(dst + off + 128u, a2);
        _mm512_storeu_si512(dst + off + 192u, a3);
    }
    for (; off + 64u <= bytes; off += 64u) {
        __m512i a0 = zero_dst ? vzero : _mm512_loadu_si512(dst + off);
        size_t i = 0u;
        for (; i + 2u <= src_count; i += 2u) {
            a0 = _mm512_ternarylogic_epi64(a0, _mm512_loadu_si512(srcs[i] + off),
                                           _mm512_loadu_si512(srcs[i + 1u] + off), 0x96);
        }
        if (i < src_count) {
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(srcs[i] + off));
        }
        _mm512_storeu_si512(dst + off, a0);
    }
    if (off < bytes) {
        const size_t rem = bytes - off;
        const __mmask64 km = (uint64_t{1u} << rem) - 1u;
        __m512i a0 = zero_dst ? vzero : _mm512_maskz_loadu_epi8(km, dst + off);
        size_t i = 0u;
        for (; i + 2u <= src_count; i += 2u) {
            a0 = _mm512_ternarylogic_epi64(a0, _mm512_maskz_loadu_epi8(km, srcs[i] + off),
                                           _mm512_maskz_loadu_epi8(km, srcs[i + 1u] + off), 0x96);
        }
        if (i < src_count) {
            a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(km, srcs[i] + off));
        }
        _mm512_mask_storeu_epi8(dst + off, km, a0);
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
    &avx512_gfni_siphash24_counter_batch,
    &avx512_gfni_sample_pc_support_retry0,
    &avx512_gfni_m4ri_rref,
    &avx512_gfni_reverse_tag_prop_96,
    &avx512_gfni_execute_pencil_64_panels,
    &avx512_gfni_p32_symbolic_f_and_h,
    &avx512_gfni_p32_encode_strip_64,
    &avx512_gfni_p32_solve_strip_64,
    &avx512_gfni_p32_emit_sys_64,
    &avx512_gfni_gf16_cauchy_accum,
    &avx512_gfni_gf32_cauchy_accum,
    &avx512_gfni_b32_dense_accum_64,
    &avx512_gfni_xor_many_rows,
};

}  // namespace

const V2FountainKernelTable& get_v2_fountain_kernels_avx512_gfni() noexcept {
    return kAvx512GfniTable;
}

}  // namespace fountain
}  // namespace v2
}  // namespace serval
