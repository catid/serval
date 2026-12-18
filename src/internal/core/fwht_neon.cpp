// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly isolated ARMv8.0-A ASIMD NEON end-around-carry uint32_t SIMD FWHT
// mod 255 & mod 65535 and alias-safe modular array products.
// ZERO STL containers, ZERO exceptions, ZERO RTTI, ZERO COMDAT pollution.

#if defined(__aarch64__) || defined(_M_ARM64)

#if (!defined(CHEETAH_RATELESS_NEON_TARGET_SPECIFIC) ||                                      \
     (CHEETAH_RATELESS_NEON_TARGET_SPECIFIC != 1)) &&                                        \
    ((!defined(__APPLE__) &&                                                                 \
      (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) ||                        \
       defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_ATOMICS))) ||                    \
     (!(defined(__APPLE__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)) &&     \
      (defined(__ARM_FEATURE_SHA3) || defined(__ARM_FEATURE_SHA512) ||                       \
       defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) ||    \
       defined(__ARM_FEATURE_FP16_FML))) ||                                                  \
     defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) ||                             \
     defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) ||  \
     defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "src/internal/core/fwht_neon.cpp: portable ARM64 builds must target baseline ARMv8.0-A ASIMD"
#endif

#include "cheetah_rateless/tower.hpp"
#include "cheetah_compiler.hpp"

#include <cstddef>
#include <cstdint>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

namespace serval {

namespace {

// Private scalar helpers inside anonymous namespace so ZERO external-linkage
// COMDAT symbols are ever emitted by this NEON TU (even in -O0 / Debug builds).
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
// Exact End-Around-Carry uint32_t ARM64 NEON Arithmetic (mod 255 & mod 65535)
//   Inputs are canonicalized to [0, M-1] before butterfly stages.
//   Every butterfly preserves strict canonical range [0, M-1].
// ============================================================================

CHEETAH_FORCE_INLINE uint32x4_t canon_mod255_vec(uint32x4_t v,
                                                 uint32x4_t mask_ff,
                                                 uint32x4_t mask_ffff,
                                                 uint32x4_t one) noexcept {
    v = vaddq_u32(vandq_u32(v, mask_ffff), vshrq_n_u32(v, 16));
    v = vaddq_u32(vandq_u32(v, mask_ff), vshrq_n_u32(v, 8));
    v = vaddq_u32(vandq_u32(v, mask_ff), vshrq_n_u32(v, 8));
    const uint32x4_t c = vshrq_n_u32(vaddq_u32(v, one), 8);
    return vandq_u32(vaddq_u32(v, c), mask_ff);
}

CHEETAH_FORCE_INLINE uint32x4_t canon_mod65535_vec(uint32x4_t v,
                                                   uint32x4_t mask_ffff,
                                                   uint32x4_t one) noexcept {
    v = vaddq_u32(vandq_u32(v, mask_ffff), vshrq_n_u32(v, 16));
    v = vaddq_u32(vandq_u32(v, mask_ffff), vshrq_n_u32(v, 16));
    const uint32x4_t c = vshrq_n_u32(vaddq_u32(v, one), 16);
    return vandq_u32(vaddq_u32(v, c), mask_ffff);
}

CHEETAH_FORCE_INLINE void bfly_mod255_vec(uint32x4_t& a,
                                          uint32x4_t& b,
                                          uint32x4_t mask_ff,
                                          uint32x4_t one) noexcept {
    const uint32x4_t s = vaddq_u32(a, b);
    const uint32x4_t c = vshrq_n_u32(vaddq_u32(s, one), 8);
    const uint32x4_t add_out = vandq_u32(vaddq_u32(s, c), mask_ff);

    const uint32x4_t d = vsubq_u32(a, b);
    const uint32x4_t bor = vshrq_n_u32(d, 31);
    const uint32x4_t sub_out = vandq_u32(vsubq_u32(d, bor), mask_ff);

    a = add_out;
    b = sub_out;
}

CHEETAH_FORCE_INLINE void bfly_mod65535_vec(uint32x4_t& a,
                                            uint32x4_t& b,
                                            uint32x4_t mask_ffff,
                                            uint32x4_t one) noexcept {
    const uint32x4_t s = vaddq_u32(a, b);
    const uint32x4_t c = vshrq_n_u32(vaddq_u32(s, one), 16);
    const uint32x4_t add_out = vandq_u32(vaddq_u32(s, c), mask_ffff);

    const uint32x4_t d = vsubq_u32(a, b);
    const uint32x4_t bor = vshrq_n_u32(d, 31);
    const uint32x4_t sub_out = vandq_u32(vsubq_u32(d, bor), mask_ffff);

    a = add_out;
    b = sub_out;
}

// Fused 2-stage (dist = 1, 2) butterfly across 8 elements (2 x uint32x4_t) using
// three order-3 cyclic uzp1/uzp2 lane rotations (6 permute instrs, 0 tables).
template <bool IsMod65535>
CHEETAH_FORCE_INLINE void fwht_r4_pair(uint32x4_t& x,
                                       uint32x4_t& y,
                                       uint32x4_t mask,
                                       uint32x4_t one) noexcept {
    uint32x4_t e = vuzp1q_u32(x, y);
    uint32x4_t o = vuzp2q_u32(x, y);
    if constexpr (IsMod65535) {
        bfly_mod65535_vec(e, o, mask, one);
    } else {
        bfly_mod255_vec(e, o, mask, one);
    }

    uint32x4_t lo2 = vuzp1q_u32(e, o);
    uint32x4_t hi2 = vuzp2q_u32(e, o);
    if constexpr (IsMod65535) {
        bfly_mod65535_vec(lo2, hi2, mask, one);
    } else {
        bfly_mod255_vec(lo2, hi2, mask, one);
    }

    x = vuzp1q_u32(lo2, hi2);
    y = vuzp2q_u32(lo2, hi2);
}

// Fused 4-stage (dist = 8, 4, 1, 2 — FWHT stages commute) on 16 x uint32_t (4 Q-regs).
template <bool IsMod65535>
CHEETAH_FORCE_INLINE void fwht_r16_fused(uint32x4_t& v0,
                                         uint32x4_t& v1,
                                         uint32x4_t& v2,
                                         uint32x4_t& v3,
                                         uint32x4_t mask,
                                         uint32x4_t one) noexcept {
    if constexpr (IsMod65535) {
        bfly_mod65535_vec(v0, v2, mask, one);
        bfly_mod65535_vec(v1, v3, mask, one);
        bfly_mod65535_vec(v0, v1, mask, one);
        bfly_mod65535_vec(v2, v3, mask, one);
    } else {
        bfly_mod255_vec(v0, v2, mask, one);
        bfly_mod255_vec(v1, v3, mask, one);
        bfly_mod255_vec(v0, v1, mask, one);
        bfly_mod255_vec(v2, v3, mask, one);
    }
    fwht_r4_pair<IsMod65535>(v0, v1, mask, one);
    fwht_r4_pair<IsMod65535>(v2, v3, mask, one);
}

template <bool IsMod65535>
inline void fwht_stages_from_16(uint32_t* data,
                                size_t n,
                                size_t start_dist,
                                uint32x4_t mask,
                                uint32x4_t one) noexcept {
    for (size_t dist = start_dist; dist < n; dist <<= 1u) {
        const size_t step = dist << 1u;
        for (size_t base = 0u; base < n; base += step) {
            uint32_t* pa = data + base;
            uint32_t* pb = pa + dist;
            for (size_t j = 0u; j < dist; j += 8u) {
                uint32x4_t a0 = vld1q_u32(pa + j);
                uint32x4_t a1 = vld1q_u32(pa + j + 4u);
                uint32x4_t b0 = vld1q_u32(pb + j);
                uint32x4_t b1 = vld1q_u32(pb + j + 4u);
                if constexpr (IsMod65535) {
                    bfly_mod65535_vec(a0, b0, mask, one);
                    bfly_mod65535_vec(a1, b1, mask, one);
                } else {
                    bfly_mod255_vec(a0, b0, mask, one);
                    bfly_mod255_vec(a1, b1, mask, one);
                }
                vst1q_u32(pa + j, a0);
                vst1q_u32(pa + j + 4u, a1);
                vst1q_u32(pb + j, b0);
                vst1q_u32(pb + j + 4u, b1);
            }
        }
    }
}

}  // namespace

CHEETAH_NOINLINE void fwht_mod255_neon(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_leaf(n)) {
        return;
    }
    if (n < 16u) {
        fwht_mod255_scalar(data, n);
        return;
    }
    const uint32x4_t mask_ff = vdupq_n_u32(0xFFu);
    const uint32x4_t mask_ffff = vdupq_n_u32(0xFFFFu);
    const uint32x4_t one = vdupq_n_u32(1u);

    // 4096 x uint32_t = 16 KiB fits comfortably inside L1d cache.
    const size_t tile_n = (n < 4096u) ? n : 4096u;
    for (size_t t_base = 0u; t_base < n; t_base += tile_n) {
        uint32_t* tile = data + t_base;
        for (size_t base = 0u; base < tile_n; base += 16u) {
            uint32x4_t v0 = canon_mod255_vec(vld1q_u32(tile + base), mask_ff, mask_ffff, one);
            uint32x4_t v1 = canon_mod255_vec(vld1q_u32(tile + base + 4u), mask_ff, mask_ffff, one);
            uint32x4_t v2 = canon_mod255_vec(vld1q_u32(tile + base + 8u), mask_ff, mask_ffff, one);
            uint32x4_t v3 = canon_mod255_vec(vld1q_u32(tile + base + 12u), mask_ff, mask_ffff, one);
            fwht_r16_fused<false>(v0, v1, v2, v3, mask_ff, one);
            vst1q_u32(tile + base, v0);
            vst1q_u32(tile + base + 4u, v1);
            vst1q_u32(tile + base + 8u, v2);
            vst1q_u32(tile + base + 12u, v3);
        }
        if (tile_n > 16u) {
            fwht_stages_from_16<false>(tile, tile_n, 16u, mask_ff, one);
        }
    }
    if (n > tile_n) {
        fwht_stages_from_16<false>(data, n, tile_n, mask_ff, one);
    }
}

CHEETAH_NOINLINE void fwht_mod65535_neon(uint32_t* data, size_t n) noexcept {
    if (!data || n == 0u || !is_pow2_leaf(n)) {
        return;
    }
    if (n < 16u) {
        fwht_mod65535_scalar(data, n);
        return;
    }
    const uint32x4_t mask_ffff = vdupq_n_u32(0xFFFFu);
    const uint32x4_t one = vdupq_n_u32(1u);

    // 4096 x uint32_t = 16 KiB fits comfortably inside L1d cache.
    const size_t tile_n = (n < 4096u) ? n : 4096u;
    for (size_t t_base = 0u; t_base < n; t_base += tile_n) {
        uint32_t* tile = data + t_base;
        for (size_t base = 0u; base < tile_n; base += 16u) {
            uint32x4_t v0 = canon_mod65535_vec(vld1q_u32(tile + base), mask_ffff, one);
            uint32x4_t v1 = canon_mod65535_vec(vld1q_u32(tile + base + 4u), mask_ffff, one);
            uint32x4_t v2 = canon_mod65535_vec(vld1q_u32(tile + base + 8u), mask_ffff, one);
            uint32x4_t v3 = canon_mod65535_vec(vld1q_u32(tile + base + 12u), mask_ffff, one);
            fwht_r16_fused<true>(v0, v1, v2, v3, mask_ffff, one);
            vst1q_u32(tile + base, v0);
            vst1q_u32(tile + base + 4u, v1);
            vst1q_u32(tile + base + 8u, v2);
            vst1q_u32(tile + base + 12u, v3);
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
CHEETAH_NOINLINE void mul_mod255_array_neon(uint32_t* dst,
                                            const uint32_t* rhs,
                                            size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
    const uint32x4_t mask_ff = vdupq_n_u32(0xFFu);
    const uint32x4_t mask_ffff = vdupq_n_u32(0xFFFFu);
    const uint32x4_t one = vdupq_n_u32(1u);
    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        size_t rem = n;
        while (rem >= 4u) {
            rem -= 4u;
            const uint32x4_t a = canon_mod255_vec(vld1q_u32(dst + rem), mask_ff, mask_ffff, one);
            const uint32x4_t b = canon_mod255_vec(vld1q_u32(rhs + rem), mask_ff, mask_ffff, one);
            const uint32x4_t p = vmulq_u32(a, b);
            const uint32x4_t t = vaddq_u32(vandq_u32(p, mask_ff), vshrq_n_u32(p, 8));
            const uint32x4_t c = vshrq_n_u32(vaddq_u32(t, one), 8);
            vst1q_u32(dst + rem, vandq_u32(vaddq_u32(t, c), mask_ff));
        }
        while (rem > 0u) {
            --rem;
            dst[rem] = mul_mod255_leaf(canon_mod255_leaf(dst[rem]), canon_mod255_leaf(rhs[rem]));
        }
        return;
    }
    size_t i = 0u;
    for (; n - i >= 4u; i += 4u) {
        const uint32x4_t a = canon_mod255_vec(vld1q_u32(dst + i), mask_ff, mask_ffff, one);
        const uint32x4_t b = canon_mod255_vec(vld1q_u32(rhs + i), mask_ff, mask_ffff, one);
        const uint32x4_t p = vmulq_u32(a, b);
        const uint32x4_t t = vaddq_u32(vandq_u32(p, mask_ff), vshrq_n_u32(p, 8));
        const uint32x4_t c = vshrq_n_u32(vaddq_u32(t, one), 8);
        vst1q_u32(dst + i, vandq_u32(vaddq_u32(t, c), mask_ff));
    }
    for (; i < n; ++i) {
        dst[i] = mul_mod255_leaf(canon_mod255_leaf(dst[i]), canon_mod255_leaf(rhs[i]));
    }
}

// Alias-safe (dst == rhs and arbitrary left/right shifted overlap supported): no restrict qualifiers.
CHEETAH_NOINLINE void mul_mod65535_array_neon(uint32_t* dst,
                                              const uint32_t* rhs,
                                              size_t n) noexcept {
    if (!dst || !rhs || n == 0u) {
        return;
    }
    const uint32x4_t mask_ffff = vdupq_n_u32(0xFFFFu);
    const uint32x4_t one = vdupq_n_u32(1u);
    if (is_right_shifted_overlap_u32(dst, rhs, n)) {
        size_t rem = n;
        while (rem >= 4u) {
            rem -= 4u;
            const uint32x4_t a = canon_mod65535_vec(vld1q_u32(dst + rem), mask_ffff, one);
            const uint32x4_t b = canon_mod65535_vec(vld1q_u32(rhs + rem), mask_ffff, one);
            const uint32x4_t p = vmulq_u32(a, b);
            const uint32x4_t t = vaddq_u32(vandq_u32(p, mask_ffff), vshrq_n_u32(p, 16));
            const uint32x4_t c = vshrq_n_u32(vaddq_u32(t, one), 16);
            vst1q_u32(dst + rem, vandq_u32(vaddq_u32(t, c), mask_ffff));
        }
        while (rem > 0u) {
            --rem;
            dst[rem] = mul_mod65535_leaf(canon_mod65535_leaf(dst[rem]), canon_mod65535_leaf(rhs[rem]));
        }
        return;
    }
    size_t i = 0u;
    for (; n - i >= 4u; i += 4u) {
        const uint32x4_t a = canon_mod65535_vec(vld1q_u32(dst + i), mask_ffff, one);
        const uint32x4_t b = canon_mod65535_vec(vld1q_u32(rhs + i), mask_ffff, one);
        // 65534 * 65534 = 4,294,705,156 < 2^32: exact unsigned 32-bit product in low 32 bits.
        const uint32x4_t p = vmulq_u32(a, b);
        const uint32x4_t t = vaddq_u32(vandq_u32(p, mask_ffff), vshrq_n_u32(p, 16));
        const uint32x4_t c = vshrq_n_u32(vaddq_u32(t, one), 16);
        vst1q_u32(dst + i, vandq_u32(vaddq_u32(t, c), mask_ffff));
    }
    for (; i < n; ++i) {
        dst[i] = mul_mod65535_leaf(canon_mod65535_leaf(dst[i]), canon_mod65535_leaf(rhs[i]));
    }
}

}  // namespace serval

#endif  // defined(__aarch64__) || defined(_M_ARM64)
