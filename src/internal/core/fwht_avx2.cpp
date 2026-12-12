// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly isolated AVX2 (compiled with -mavx2 -mssse3 -mpclmul, NO GFNI, NO AVX-512)
// end-around-carry uint32_t SIMD FWHT mod 255 & mod 65535.
// ZERO STL containers, ZERO exceptions, ZERO RTTI, ZERO COMDAT pollution.

#if defined(__x86_64__) || defined(_M_X64)

#if !defined(__AVX2__)
# error "src/internal/core/fwht_avx2.cpp must be compiled with -mavx2"
#endif
#if defined(__GFNI__) || defined(__AVX512F__)
# error "src/internal/core/fwht_avx2.cpp forbids GFNI and AVX-512 instructions"
#endif

#include "cheetah_rateless/tower.hpp"
#include "cheetah_compiler.hpp"

#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace serval {

namespace {

// Private scalar helpers inside anonymous namespace so ZERO external-linkage
// COMDAT symbols are ever emitted by this AVX2 TU (even in -O0 / Debug builds).
inline bool is_pow2_leaf(size_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

inline bool is_right_shifted_overlap_u32(const uint32_t* dst,
                                         const uint32_t* rhs,
                                         size_t n) noexcept {
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t r_addr = reinterpret_cast<uintptr_t>(rhs);
    return (r_addr < d_addr) && (((d_addr - r_addr) >> 2u) < n);
}

inline uint32_t canon_mod255_leaf(uint32_t v) noexcept {
    v = (v & 0xFFFFu) + (v >> 16u);
    v = (v & 0xFFu) + (v >> 8u);
    v = (v & 0xFFu) + (v >> 8u);
    return (v + ((v + 1u) >> 8u)) & 0xFFu;
}

inline uint32_t mul_mod255_leaf(uint32_t a, uint32_t b) noexcept {
    const uint32_t p = a * b;
    const uint32_t t = (p & 0xFFu) + (p >> 8u);
    return (t + ((t + 1u) >> 8u)) & 0xFFu;
}

inline uint32_t canon_mod65535_leaf(uint32_t v) noexcept {
    v = (v & 0xFFFFu) + (v >> 16u);
    v = (v & 0xFFFFu) + (v >> 16u);
    return (v + ((v + 1u) >> 16u)) & 0xFFFFu;
}

inline uint32_t mul_mod65535_leaf(uint32_t a, uint32_t b) noexcept {
    const uint32_t p = a * b;
    const uint32_t t = (p & 0xFFFFu) + (p >> 16u);
    return (t + ((t + 1u) >> 16u)) & 0xFFFFu;
}

// ============================================================================
// Exact End-Around-Carry uint32_t AVX2 Arithmetic (mod 255 & mod 65535)
//   Inputs are canonicalized to [0, M-1] before butterfly stages.
//   Every butterfly preserves strict canonical range [0, M-1].
// ============================================================================

CHEETAH_FORCE_INLINE __m256i canon_mod255_vec(__m256i v,
                                              __m256i mask_ff,
                                              __m256i mask_ffff,
                                              __m256i one) noexcept {
    v = _mm256_add_epi32(_mm256_and_si256(v, mask_ffff), _mm256_srli_epi32(v, 16));
    v = _mm256_add_epi32(_mm256_and_si256(v, mask_ff), _mm256_srli_epi32(v, 8));
    v = _mm256_add_epi32(_mm256_and_si256(v, mask_ff), _mm256_srli_epi32(v, 8));
    const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(v, one), 8);
    return _mm256_and_si256(_mm256_add_epi32(v, c), mask_ff);
}

CHEETAH_FORCE_INLINE __m256i canon_mod65535_vec(__m256i v,
                                                __m256i mask_ffff,
                                                __m256i one) noexcept {
    v = _mm256_add_epi32(_mm256_and_si256(v, mask_ffff), _mm256_srli_epi32(v, 16));
    v = _mm256_add_epi32(_mm256_and_si256(v, mask_ffff), _mm256_srli_epi32(v, 16));
    const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(v, one), 16);
    return _mm256_and_si256(_mm256_add_epi32(v, c), mask_ffff);
}

// Mod-255 end-around-carry butterfly on 8 x uint32_t lanes (a, b in [0, 254]).
CHEETAH_FORCE_INLINE void bfly_mod255_vec(__m256i& a,
                                          __m256i& b,
                                          __m256i mask_ff,
                                          __m256i one) noexcept {
    const __m256i s = _mm256_add_epi32(a, b);
    const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(s, one), 8);
    const __m256i add_out = _mm256_and_si256(_mm256_add_epi32(s, c), mask_ff);

    const __m256i d = _mm256_sub_epi32(a, b);
    const __m256i bor = _mm256_srli_epi32(d, 31);
    const __m256i sub_out = _mm256_and_si256(_mm256_sub_epi32(d, bor), mask_ff);

    a = add_out;
    b = sub_out;
}

// Mod-65535 end-around-carry butterfly on 8 x uint32_t lanes (a, b in [0, 65534]).
CHEETAH_FORCE_INLINE void bfly_mod65535_vec(__m256i& a,
                                            __m256i& b,
                                            __m256i mask_ffff,
                                            __m256i one) noexcept {
    const __m256i s = _mm256_add_epi32(a, b);
    const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(s, one), 16);
    const __m256i add_out = _mm256_and_si256(_mm256_add_epi32(s, c), mask_ffff);

    const __m256i d = _mm256_sub_epi32(a, b);
    const __m256i bor = _mm256_srli_epi32(d, 31);
    const __m256i sub_out = _mm256_and_si256(_mm256_sub_epi32(d, bor), mask_ffff);

    a = add_out;
    b = sub_out;
}

// Fused 4-stage (dist = 1, 2, 8, 4 — FWHT stages commute) on 16 x uint32_t lanes (2 YMMs).
// Peak live YMMs <= 10 -> zero stack spills.
template <bool IsMod65535>
CHEETAH_FORCE_INLINE void fwht_r16_fused(__m256i& v0,
                                         __m256i& v1,
                                         __m256i mask,
                                         __m256i one) noexcept {
    auto bfly = [&](__m256i& x, __m256i& y) noexcept {
        if constexpr (IsMod65535) {
            bfly_mod65535_vec(x, y, mask, one);
        } else {
            bfly_mod255_vec(x, y, mask, one);
        }
    };

    // Stage dist = 1
    __m256i p0 = _mm256_shuffle_epi32(v0, 0xD8);
    __m256i p1 = _mm256_shuffle_epi32(v1, 0xD8);
    __m256i a = _mm256_unpacklo_epi64(p0, p1);
    __m256i b = _mm256_unpackhi_epi64(p0, p1);
    bfly(a, b);

    // Stage dist = 2
    p0 = _mm256_shuffle_epi32(a, 0xD8);
    p1 = _mm256_shuffle_epi32(b, 0xD8);
    a = _mm256_unpacklo_epi64(p0, p1);
    b = _mm256_unpackhi_epi64(p0, p1);
    bfly(a, b);

    // Unshuffle back to canonical order [0..7], [8..15]
    p0 = _mm256_shuffle_epi32(a, 0xD8);
    p1 = _mm256_shuffle_epi32(b, 0xD8);
    v0 = _mm256_unpacklo_epi64(p0, p1);
    v1 = _mm256_unpackhi_epi64(p0, p1);

    // Stage dist = 8 (lanes [0..7] vs [8..15])
    bfly(v0, v1);

    // Stage dist = 4 (cross-128-bit lane within each 8-element half)
    __m256i t0 = _mm256_permute2x128_si256(v0, v1, 0x20);
    __m256i t1 = _mm256_permute2x128_si256(v0, v1, 0x31);
    bfly(t0, t1);
    v0 = _mm256_permute2x128_si256(t0, t1, 0x20);
    v1 = _mm256_permute2x128_si256(t0, t1, 0x31);
}

template <bool IsMod65535>
inline void fwht_stages_from_16(uint32_t* data,
                                size_t n,
                                size_t start_dist,
                                __m256i mask,
                                __m256i one) noexcept {
    for (size_t dist = start_dist; dist < n; dist <<= 1u) {
        const size_t step = dist << 1u;
        for (size_t base = 0u; base < n; base += step) {
            uint32_t* pa = data + base;
            uint32_t* pb = pa + dist;
            for (size_t j = 0u; j < dist; j += 8u) {
                __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + j));
                __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + j));
                if constexpr (IsMod65535) {
                    bfly_mod65535_vec(a, b, mask, one);
                } else {
                    bfly_mod255_vec(a, b, mask, one);
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(pa + j), a);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(pb + j), b);
            }
        }
    }
}

}  // namespace

CHEETAH_NOINLINE void fwht_mod255_avx2(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_leaf(n)) {
        return;
    }
    if (n < 16u) {
        fwht_mod255_scalar(data, n);
        return;
    }
    const __m256i mask_ff = _mm256_set1_epi32(0xFF);
    const __m256i mask_ffff = _mm256_set1_epi32(0xFFFF);
    const __m256i one = _mm256_set1_epi32(1);

    // 4096 x uint32_t = 16 KiB fits comfortably inside L1d cache.
    const size_t tile_n = (n < 4096u) ? n : 4096u;
    for (size_t t_base = 0u; t_base < n; t_base += tile_n) {
        uint32_t* tile = data + t_base;
        for (size_t base = 0u; base < tile_n; base += 16u) {
            __m256i v0 = canon_mod255_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base)),
                mask_ff, mask_ffff, one);
            __m256i v1 = canon_mod255_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base + 8u)),
                mask_ff, mask_ffff, one);
            fwht_r16_fused<false>(v0, v1, mask_ff, one);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base + 8u), v1);
        }
        if (tile_n > 16u) {
            fwht_stages_from_16<false>(tile, tile_n, 16u, mask_ff, one);
        }
    }
    if (n > tile_n) {
        fwht_stages_from_16<false>(data, n, tile_n, mask_ff, one);
    }
}

CHEETAH_NOINLINE void fwht_mod65535_avx2(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_leaf(n)) {
        return;
    }
    if (n < 16u) {
        fwht_mod65535_scalar(data, n);
        return;
    }
    const __m256i mask_ffff = _mm256_set1_epi32(0xFFFF);
    const __m256i one = _mm256_set1_epi32(1);

    // 4096 x uint32_t = 16 KiB fits comfortably inside L1d cache.
    const size_t tile_n = (n < 4096u) ? n : 4096u;
    for (size_t t_base = 0u; t_base < n; t_base += tile_n) {
        uint32_t* tile = data + t_base;
        for (size_t base = 0u; base < tile_n; base += 16u) {
            __m256i v0 = canon_mod65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base)),
                mask_ffff, one);
            __m256i v1 = canon_mod65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + base + 8u)),
                mask_ffff, one);
            fwht_r16_fused<true>(v0, v1, mask_ffff, one);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tile + base + 8u), v1);
        }
        if (tile_n > 16u) {
            fwht_stages_from_16<true>(tile, tile_n, 16u, mask_ffff, one);
        }
    }
    if (n > tile_n) {
        fwht_stages_from_16<true>(data, n, tile_n, mask_ffff, one);
    }
}

// Alias-safe (dst == rhs and arbitrary left/right shifted overlap supported): no restrict qualifiers.
CHEETAH_NOINLINE void mul_mod255_array_avx2(uint32_t* dst,
                                            const uint32_t* rhs,
                                            size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
    const __m256i mask_ff = _mm256_set1_epi32(0xFF);
    const __m256i mask_ffff = _mm256_set1_epi32(0xFFFF);
    const __m256i one = _mm256_set1_epi32(1);
    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        size_t rem = n;
        while (rem >= 8u) {
            rem -= 8u;
            const __m256i a = canon_mod255_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + rem)),
                mask_ff, mask_ffff, one);
            const __m256i b = canon_mod255_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + rem)),
                mask_ff, mask_ffff, one);
            const __m256i p = _mm256_mullo_epi32(a, b);
            const __m256i t = _mm256_add_epi32(_mm256_and_si256(p, mask_ff), _mm256_srli_epi32(p, 8));
            const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(t, one), 8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + rem),
                                _mm256_and_si256(_mm256_add_epi32(t, c), mask_ff));
        }
        while (rem > 0u) {
            --rem;
            dst[rem] = mul_mod255_leaf(canon_mod255_leaf(dst[rem]), canon_mod255_leaf(rhs[rem]));
        }
        return;
    }
    size_t i = 0u;
    for (; n - i >= 8u; i += 8u) {
        const __m256i a = canon_mod255_vec(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
            mask_ff, mask_ffff, one);
        const __m256i b = canon_mod255_vec(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + i)),
            mask_ff, mask_ffff, one);
        const __m256i p = _mm256_mullo_epi32(a, b);
        const __m256i t = _mm256_add_epi32(_mm256_and_si256(p, mask_ff), _mm256_srli_epi32(p, 8));
        const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(t, one), 8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_and_si256(_mm256_add_epi32(t, c), mask_ff));
    }
    for (; i < n; ++i) {
        dst[i] = mul_mod255_leaf(canon_mod255_leaf(dst[i]), canon_mod255_leaf(rhs[i]));
    }
}

// Alias-safe (dst == rhs and arbitrary left/right shifted overlap supported): no restrict qualifiers.
CHEETAH_NOINLINE void mul_mod65535_array_avx2(uint32_t* dst,
                                              const uint32_t* rhs,
                                              size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
    const __m256i mask_ffff = _mm256_set1_epi32(0xFFFF);
    const __m256i one = _mm256_set1_epi32(1);
    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        size_t rem = n;
        while (rem >= 8u) {
            rem -= 8u;
            const __m256i a = canon_mod65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + rem)),
                mask_ffff, one);
            const __m256i b = canon_mod65535_vec(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + rem)),
                mask_ffff, one);
            const __m256i p = _mm256_mullo_epi32(a, b);
            const __m256i t = _mm256_add_epi32(_mm256_and_si256(p, mask_ffff), _mm256_srli_epi32(p, 16));
            const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(t, one), 16);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + rem),
                                _mm256_and_si256(_mm256_add_epi32(t, c), mask_ffff));
        }
        while (rem > 0u) {
            --rem;
            dst[rem] = mul_mod65535_leaf(canon_mod65535_leaf(dst[rem]), canon_mod65535_leaf(rhs[rem]));
        }
        return;
    }
    size_t i = 0u;
    for (; n - i >= 8u; i += 8u) {
        const __m256i a = canon_mod65535_vec(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
            mask_ffff, one);
        const __m256i b = canon_mod65535_vec(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + i)),
            mask_ffff, one);
        // 65534 * 65534 = 4,294,705,156 < 2^32: exact unsigned 32-bit product in low 32 bits.
        const __m256i p = _mm256_mullo_epi32(a, b);
        const __m256i t = _mm256_add_epi32(_mm256_and_si256(p, mask_ffff), _mm256_srli_epi32(p, 16));
        const __m256i c = _mm256_srli_epi32(_mm256_add_epi32(t, one), 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_and_si256(_mm256_add_epi32(t, c), mask_ffff));
    }
    for (; i < n; ++i) {
        dst[i] = mul_mod65535_leaf(canon_mod65535_leaf(dst[i]), canon_mod65535_leaf(rhs[i]));
    }
}

}  // namespace serval

#endif  // defined(__x86_64__) || defined(_M_X64)
