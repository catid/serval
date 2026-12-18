// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline ARMv8.0-A ASIMD NEON (`vqtbl1q_u8` + `veorq_u8`) v2_stream compute leaves
// covering M2-DEC, R4, T32, and T64.
// Strictly portable ARMv8.0-A: ZERO EOR3/SHA3, ZERO CRYPTO/AES/PMULL64, ZERO SVE/SME,
// ZERO COMDAT, ZERO weak FUNC, ZERO .init_array.

#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64))

#if (!defined(CHEETAH_RATELESS_NEON_TARGET_SPECIFIC) || (CHEETAH_RATELESS_NEON_TARGET_SPECIFIC != 1)) && \
    ((!defined(__APPLE__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) || \
                              defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_ATOMICS))) || \
     (!(defined(__APPLE__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)) && \
      (defined(__ARM_FEATURE_SHA3) || defined(__ARM_FEATURE_SHA512) || defined(__ARM_FEATURE_DOTPROD) || \
       defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_FML))) || \
     defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) || defined(__ARM_FEATURE_MATMUL_INT8) || \
     defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_SVE) || \
     defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "v2_stream_neon.cpp: portable ARM64 builds must target baseline ARMv8.0-A ASIMD (no +sha3/+crypto/+lse/SVE/SME)"
#endif

#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

namespace {

struct NeonNibbleOps {
    using Vec = uint8x16_t;
    using Vec16 = uint8x16_t;
    static constexpr size_t kW = 16u;
    static constexpr uint32_t kLanes16 = 1u;
    static constexpr bool kLargeRegFile = true;  // AArch64 has 32 architectural v0..v31 registers!
    static constexpr bool kHasMaskedTail = false;

    struct Lut {
        uint8x16_t lo;
        uint8x16_t hi;
    };
    struct Split {
        uint8x16_t lo;
        uint8x16_t hi;
    };

    static CHEETAH_FORCE_INLINE Lut load_lut(const uint8_t* lo, const uint8_t* hi) noexcept {
        return Lut{vld1q_u8(lo), vld1q_u8(hi)};
    }
    static CHEETAH_FORCE_INLINE Lut load_lut_streamed(const uint8_t* lo, const uint8_t* hi) noexcept {
        return load_lut(lo, hi);
    }
    static CHEETAH_FORCE_INLINE Lut load_lut_lanes(const uint8_t* const lo_p[1],
                                                   const uint8_t* const hi_p[1]) noexcept {
        return load_lut(lo_p[0], hi_p[0]);
    }
    static CHEETAH_FORCE_INLINE Vec loadu(const uint8_t* p) noexcept { return vld1q_u8(p); }
    static CHEETAH_FORCE_INLINE void storeu(uint8_t* p, Vec v) noexcept { vst1q_u8(p, v); }
    static CHEETAH_FORCE_INLINE Vec zero() noexcept { return vdupq_n_u8(0u); }
    static CHEETAH_FORCE_INLINE Vec vxor(Vec a, Vec b) noexcept { return veorq_u8(a, b); }
    // Strictly baseline ARMv8.0-A 2-instruction EOR (NO SHA3 EOR3!).
    static CHEETAH_FORCE_INLINE Vec vxor3(Vec a, Vec b, Vec c) noexcept {
        return veorq_u8(veorq_u8(a, b), c);
    }
    static CHEETAH_FORCE_INLINE Split split(Vec x) noexcept {
        const Vec m0f = vdupq_n_u8(0x0Fu);
        return Split{vandq_u8(x, m0f), vshrq_n_u8(x, 4)};
    }
    static CHEETAH_FORCE_INLINE Split split_xor(const Split& a, const Split& b) noexcept {
        return Split{veorq_u8(a.lo, b.lo), veorq_u8(a.hi, b.hi)};
    }
    static CHEETAH_FORCE_INLINE Vec mul_split(const Split& s, const Lut& l) noexcept {
        return veorq_u8(vqtbl1q_u8(l.lo, s.lo), vqtbl1q_u8(l.hi, s.hi));
    }
    static CHEETAH_FORCE_INLINE Vec madd_split(Vec acc, const Split& s, const Lut& l) noexcept {
        return veorq_u8(acc, mul_split(s, l));
    }
    static CHEETAH_FORCE_INLINE void madd_split_both(Vec& a0, Vec& a1, const Split& s, const Lut& l) noexcept {
        const Vec m = mul_split(s, l);
        a0 = veorq_u8(a0, m);
        a1 = veorq_u8(a1, m);
    }
    static CHEETAH_FORCE_INLINE void prefetch_r(const uint8_t* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(p, 0, 3);
#else
        (void)p;
#endif
    }

    static CHEETAH_FORCE_INLINE Vec load_pkt_lanes16(const uint8_t* const* srcs, uint32_t, size_t off) noexcept {
        return vld1q_u8(srcs[0] + off);
    }
    static CHEETAH_FORCE_INLINE Vec load_pkt_lanes8(const uint8_t* const* srcs, uint32_t, size_t off) noexcept {
        return vcombine_u8(vld1_u8(srcs[0] + off), vdup_n_u8(0u));
    }
    static CHEETAH_FORCE_INLINE Vec16 hsum_lanes16(Vec v) noexcept { return v; }
    static CHEETAH_FORCE_INLINE Vec16 loadu16(const uint8_t* p) noexcept { return vld1q_u8(p); }
    static CHEETAH_FORCE_INLINE void storeu16(uint8_t* p, Vec16 v) noexcept { vst1q_u8(p, v); }
    static CHEETAH_FORCE_INLINE Vec16 pack_lo64(Vec16 a, Vec16 b) noexcept {
        return vcombine_u8(vget_low_u8(a), vget_low_u8(b));
    }
    static CHEETAH_FORCE_INLINE Vec16 vxor16(Vec16 a, Vec16 b) noexcept { return veorq_u8(a, b); }
};

#include "internal/v2_stream/v2_stream_nibble_impl.hpp"

// ============================================================================
// Baseline ARMv8.0-A PMULL.P8 + Deferred Mod-0x11D Reduction Helpers
//   - Zero 32B per-coefficient LUT loads inside packet/source loops
//   - Strictly portable ARMv8.0-A ASIMD (no explicit SHA3/Crypto intrinsics)
//   - Strictly internal linkage inside anonymous namespace (0 COMDAT/weak FUNC)
// ============================================================================

#if defined(_MSC_VER)
# define V2_NEON_PIN_VEC(v) ((void)0)
# define V2_NEON_BARRIER() ((void)0)
#else
# define V2_NEON_PIN_VEC(v) asm volatile("" : "+w"(v))
# define V2_NEON_BARRIER() asm volatile("" ::: "memory")
#endif

static CHEETAH_FORCE_INLINE poly8x16_t v2_dup_p8(uint8_t c) noexcept {
    return vreinterpretq_p8_u8(vdupq_n_u8(c));
}

static CHEETAH_FORCE_INLINE void v2_pmull_acc(uint8x16_t& acc_lo,
                                              uint8x16_t& acc_hi,
                                              poly8x16_t pa,
                                              poly8x16_t pb) noexcept {
    acc_lo = veorq_u8(acc_lo, vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa), vget_low_p8(pb))));
    acc_hi = veorq_u8(acc_hi, vreinterpretq_u8_p16(vmull_high_p8(pa, pb)));
}

static CHEETAH_FORCE_INLINE uint8x16_t v2_reduce_pmull_p8(uint8x16_t acc_lo,
                                                          uint8x16_t acc_hi,
                                                          uint8x16_t red_lo_tbl,
                                                          uint8x16_t red_hi_tbl,
                                                          uint8x16_t mask_0f) noexcept {
#if defined(__AARCH64EB__)
    const uint16x8_t u_lo = vreinterpretq_u16_u8(acc_lo);
    const uint16x8_t u_hi = vreinterpretq_u16_u8(acc_hi);
    const uint8x16_t lo_bytes = vcombine_u8(vmovn_u16(u_lo), vmovn_u16(u_hi));
    const uint8x16_t hi_bytes = vcombine_u8(vshrn_n_u16(u_lo, 8), vshrn_n_u16(u_hi, 8));
#else
    const uint8x16_t lo_bytes = vuzp1q_u8(acc_lo, acc_hi);
    const uint8x16_t hi_bytes = vuzp2q_u8(acc_lo, acc_hi);
#endif
    const uint8x16_t r_lo = vqtbl1q_u8(red_lo_tbl, vandq_u8(hi_bytes, mask_0f));
    const uint8x16_t r_hi = vqtbl1q_u8(red_hi_tbl, vshrq_n_u8(hi_bytes, 4));
    return veorq_u8(veorq_u8(lo_bytes, r_lo), r_hi);
}

static CHEETAH_FORCE_INLINE void v2_pmull_k16_acc_lowreg(uint8x16_t& c0_lo,
                                                         uint8x16_t& c0_hi,
                                                         uint8x16_t& c1_lo,
                                                         uint8x16_t& c1_hi,
                                                         poly8x16_t pv0,
                                                         poly8x16_t pv1,
                                                         poly8x16_t pv01,
                                                         uint8_t k0,
                                                         uint8_t k1,
                                                         uint8_t k2) noexcept {
#if !defined(_MSC_VER)
    asm volatile("" : "+r"(k0), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk0 = v2_dup_p8(k0);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pv0), vget_low_p8(vk0)));
        c0_lo = veorq_u8(c0_lo, q_lo);
        c1_lo = veorq_u8(c1_lo, q_lo);
        V2_NEON_PIN_VEC(c0_lo);
        V2_NEON_PIN_VEC(c1_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pv0, vk0));
        c0_hi = veorq_u8(c0_hi, q_hi);
        c1_hi = veorq_u8(c1_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c0_lo), "+w"(c0_hi), "+w"(c1_lo), "+w"(c1_hi), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk1 = v2_dup_p8(k1);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pv1), vget_low_p8(vk1)));
        c0_lo = veorq_u8(c0_lo, q_lo);
        V2_NEON_PIN_VEC(c0_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pv1, vk1));
        c0_hi = veorq_u8(c0_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c0_lo), "+w"(c0_hi), "+r"(k2));
#endif
    {
        const poly8x16_t vk2 = v2_dup_p8(k2);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pv01), vget_low_p8(vk2)));
        c1_lo = veorq_u8(c1_lo, q_lo);
        V2_NEON_PIN_VEC(c1_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pv01, vk2));
        c1_hi = veorq_u8(c1_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c0_lo), "+w"(c0_hi), "+w"(c1_lo), "+w"(c1_hi));
#endif
}

static CHEETAH_FORCE_INLINE void v2_pmull_k16_acc_dual(uint8x16_t& y0_lo,
                                                       uint8x16_t& y0_hi,
                                                       uint8x16_t& y1_lo,
                                                       uint8x16_t& y1_hi,
                                                       uint8x16_t& y2_lo,
                                                       uint8x16_t& y2_hi,
                                                       uint8x16_t& y3_lo,
                                                       uint8x16_t& y3_hi,
                                                       poly8x16_t pv0,
                                                       poly8x16_t pv1,
                                                       poly8x16_t pv01,
                                                       uint8_t k0,
                                                       uint8_t k1,
                                                       uint8_t k2) noexcept {
#if !defined(_MSC_VER)
    asm volatile("" : "+r"(k0), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk0 = v2_dup_p8(k0);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pv0), vget_low_p8(vk0)));
        y0_lo = veorq_u8(y0_lo, q_lo);
        y1_lo = veorq_u8(y1_lo, q_lo);
        y2_lo = veorq_u8(y2_lo, q_lo);
        y3_lo = veorq_u8(y3_lo, q_lo);
        V2_NEON_PIN_VEC(y0_lo);
        V2_NEON_PIN_VEC(y2_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pv0, vk0));
        y0_hi = veorq_u8(y0_hi, q_hi);
        y1_hi = veorq_u8(y1_hi, q_hi);
        y2_hi = veorq_u8(y2_hi, q_hi);
        y3_hi = veorq_u8(y3_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile(""
                 : "+w"(y0_lo), "+w"(y0_hi), "+w"(y1_lo), "+w"(y1_hi), "+w"(y2_lo), "+w"(y2_hi),
                   "+w"(y3_lo), "+w"(y3_hi), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk1 = v2_dup_p8(k1);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pv1), vget_low_p8(vk1)));
        y0_lo = veorq_u8(y0_lo, q_lo);
        y2_lo = veorq_u8(y2_lo, q_lo);
        V2_NEON_PIN_VEC(y0_lo);
        V2_NEON_PIN_VEC(y2_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pv1, vk1));
        y0_hi = veorq_u8(y0_hi, q_hi);
        y2_hi = veorq_u8(y2_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(y0_lo), "+w"(y0_hi), "+w"(y2_lo), "+w"(y2_hi), "+r"(k2));
#endif
    {
        const poly8x16_t vk2 = v2_dup_p8(k2);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pv01), vget_low_p8(vk2)));
        y1_lo = veorq_u8(y1_lo, q_lo);
        y3_lo = veorq_u8(y3_lo, q_lo);
        V2_NEON_PIN_VEC(y1_lo);
        V2_NEON_PIN_VEC(y3_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pv01, vk2));
        y1_hi = veorq_u8(y1_hi, q_hi);
        y3_hi = veorq_u8(y3_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(y1_lo), "+w"(y1_hi), "+w"(y3_lo), "+w"(y3_hi));
#endif
}

// General GF(2^32) term accumulation into 8 widened accumulators.
// Note v2 planar order: v0 = [0..q), v2 = [q..2q), v1 = [2q..3q), v3 = [3q..4q);
// output quarter-planes are [y0, y2, y1, y3].
static CHEETAH_FORCE_INLINE void v2_pmull_gf32_acc_full(uint8x16_t& y0_lo,
                                                        uint8x16_t& y0_hi,
                                                        uint8x16_t& y1_lo,
                                                        uint8x16_t& y1_hi,
                                                        uint8x16_t& y2_lo,
                                                        uint8x16_t& y2_hi,
                                                        uint8x16_t& y3_lo,
                                                        uint8x16_t& y3_hi,
                                                        uint8x16_t v0,
                                                        uint8x16_t v1,
                                                        uint8x16_t v2,
                                                        uint8x16_t v3,
                                                        const Tw32Entry& tw) noexcept {
    {
        const poly8x16_t pv0 = vreinterpretq_p8_u8(v0);
        const poly8x16_t pv1 = vreinterpretq_p8_u8(v1);
        const poly8x16_t pv01 = vreinterpretq_p8_u8(veorq_u8(v0, v1));
        v2_pmull_k16_acc_dual(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi, pv0, pv1,
                              pv01, tw.k[0], tw.k[1], tw.k[2]);
    }
    V2_NEON_BARRIER();
    {
        const poly8x16_t pv2 = vreinterpretq_p8_u8(v2);
        const poly8x16_t pv3 = vreinterpretq_p8_u8(v3);
        const poly8x16_t pv23 = vreinterpretq_p8_u8(veorq_u8(v2, v3));
        v2_pmull_k16_acc_lowreg(y0_lo, y0_hi, y1_lo, y1_hi, pv2, pv3, pv23, tw.k[3], tw.k[4],
                                tw.k[5]);
    }
    V2_NEON_BARRIER();
    {
        v0 = veorq_u8(v0, v2);
        v1 = veorq_u8(v1, v3);
        const poly8x16_t pu0 = vreinterpretq_p8_u8(v0);
        const poly8x16_t pu1 = vreinterpretq_p8_u8(v1);
        const poly8x16_t pu01 = vreinterpretq_p8_u8(veorq_u8(v0, v1));
        v2_pmull_k16_acc_lowreg(y2_lo, y2_hi, y3_lo, y3_hi, pu0, pu1, pu01, tw.k[6], tw.k[7],
                                tw.k[8]);
    }
}

static CHEETAH_FORCE_INLINE void v2_pmull_gf32_acc_term(uint8x16_t& y0_lo,
                                                        uint8x16_t& y0_hi,
                                                        uint8x16_t& y1_lo,
                                                        uint8x16_t& y1_hi,
                                                        uint8x16_t& y2_lo,
                                                        uint8x16_t& y2_hi,
                                                        uint8x16_t& y3_lo,
                                                        uint8x16_t& y3_hi,
                                                        uint8x16_t v0,
                                                        uint8x16_t v1,
                                                        uint8x16_t v2,
                                                        uint8x16_t v3,
                                                        uint32_t c,
                                                        const Tw32Entry& tw) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        y0_lo = veorq_u8(y0_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(v0))));
        y0_hi = veorq_u8(y0_hi, vreinterpretq_u8_u16(vmovl_high_u8(v0)));
        y1_lo = veorq_u8(y1_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(v1))));
        y1_hi = veorq_u8(y1_hi, vreinterpretq_u8_u16(vmovl_high_u8(v1)));
        y2_lo = veorq_u8(y2_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(v2))));
        y2_hi = veorq_u8(y2_hi, vreinterpretq_u8_u16(vmovl_high_u8(v2)));
        y3_lo = veorq_u8(y3_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(v3))));
        y3_hi = veorq_u8(y3_hi, vreinterpretq_u8_u16(vmovl_high_u8(v3)));
        return;
    }
    if ((c >> 8u) == 0u) {
        const poly8x16_t vk = v2_dup_p8(static_cast<uint8_t>(c));
        v2_pmull_acc(y0_lo, y0_hi, vreinterpretq_p8_u8(v0), vk);
        v2_pmull_acc(y1_lo, y1_hi, vreinterpretq_p8_u8(v1), vk);
        v2_pmull_acc(y2_lo, y2_hi, vreinterpretq_p8_u8(v2), vk);
        v2_pmull_acc(y3_lo, y3_hi, vreinterpretq_p8_u8(v3), vk);
        return;
    }
    if ((c >> 16u) == 0u) {
        {
            const poly8x16_t pv0 = vreinterpretq_p8_u8(v0);
            const poly8x16_t pv1 = vreinterpretq_p8_u8(v1);
            const poly8x16_t pv01 = vreinterpretq_p8_u8(veorq_u8(v0, v1));
            v2_pmull_k16_acc_lowreg(y0_lo, y0_hi, y1_lo, y1_hi, pv0, pv1, pv01, tw.k[0], tw.k[1],
                                    tw.k[2]);
        }
        V2_NEON_BARRIER();
        {
            const poly8x16_t pv2 = vreinterpretq_p8_u8(v2);
            const poly8x16_t pv3 = vreinterpretq_p8_u8(v3);
            const poly8x16_t pv23 = vreinterpretq_p8_u8(veorq_u8(v2, v3));
            v2_pmull_k16_acc_lowreg(y2_lo, y2_hi, y3_lo, y3_hi, pv2, pv3, pv23, tw.k[0], tw.k[1],
                                    tw.k[2]);
        }
        return;
    }
    v2_pmull_gf32_acc_full(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi, v0, v1, v2, v3,
                           tw);
}

static CHEETAH_FORCE_INLINE void v2_finish_pmull_gf32_planes(uint8_t* dp0,
                                                             uint8_t* dp_q,
                                                             uint8_t* dp_2q,
                                                             uint8_t* dp_3q,
                                                             uint8x16_t y0_lo,
                                                             uint8x16_t y0_hi,
                                                             uint8x16_t y1_lo,
                                                             uint8x16_t y1_hi,
                                                             uint8x16_t y2_lo,
                                                             uint8x16_t y2_hi,
                                                             uint8x16_t y3_lo,
                                                             uint8x16_t y3_hi,
                                                             bool accumulate) noexcept {
    const uint8x16_t red_lo = vld1q_u8(kNibble.entry[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(kNibble.entry[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    uint8x16_t r0 = v2_reduce_pmull_p8(y0_lo, y0_hi, red_lo, red_hi, mask_0f);
    uint8x16_t r2 = v2_reduce_pmull_p8(y2_lo, y2_hi, red_lo, red_hi, mask_0f);
    uint8x16_t r1 = v2_reduce_pmull_p8(y1_lo, y1_hi, red_lo, red_hi, mask_0f);
    uint8x16_t r3 = v2_reduce_pmull_p8(y3_lo, y3_hi, red_lo, red_hi, mask_0f);
    if (accumulate) {
        r0 = veorq_u8(r0, vld1q_u8(dp0));
        r2 = veorq_u8(r2, vld1q_u8(dp_q));
        r1 = veorq_u8(r1, vld1q_u8(dp_2q));
        r3 = veorq_u8(r3, vld1q_u8(dp_3q));
    }
    vst1q_u8(dp0, r0);
    vst1q_u8(dp_q, r2);
    vst1q_u8(dp_2q, r1);
    vst1q_u8(dp_3q, r3);
}

static CHEETAH_NOINLINE void v2_tiny_scale_gf32_64b_pmull(uint8_t* dst,
                                                          const uint8_t* src,
                                                          uint32_t c32,
                                                          bool accumulate) noexcept {
    if (c32 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c32 == 1u) {
        if (accumulate) {
            vec_xor_range<NeonNibbleOps>(dst, src, 64u);
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    const Tw32Entry tw = ((c32 >> 8u) != 0u) ? make_tw32_rt(c32) : Tw32Entry{};
    uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
    uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
    uint8x16_t y2_lo = vdupq_n_u8(0u), y2_hi = vdupq_n_u8(0u);
    uint8x16_t y3_lo = vdupq_n_u8(0u), y3_hi = vdupq_n_u8(0u);
    v2_pmull_gf32_acc_term(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                           vld1q_u8(src + 0u), vld1q_u8(src + 32u), vld1q_u8(src + 16u),
                           vld1q_u8(src + 48u), c32, tw);
    V2_NEON_BARRIER();
    v2_finish_pmull_gf32_planes(dst + 0u, dst + 16u, dst + 32u, dst + 48u, y0_lo, y0_hi, y1_lo,
                                y1_hi, y2_lo, y2_hi, y3_lo, y3_hi, accumulate);
}

static CHEETAH_NOINLINE void v2_tiny_dot_gf32_64b_pmull(uint8_t* dst,
                                                        const uint8_t* const* srcs,
                                                        const uint32_t* coeffs,
                                                        uint32_t cnt,
                                                        bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        v2_tiny_scale_gf32_64b_pmull(dst, srcs[0], coeffs[0], accumulate);
        return;
    }
    uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
    uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
    uint8x16_t y2_lo = vdupq_n_u8(0u), y2_hi = vdupq_n_u8(0u);
    uint8x16_t y3_lo = vdupq_n_u8(0u), y3_hi = vdupq_n_u8(0u);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t c = coeffs[i];
        if (c == 0u) continue;
        const uint8_t* const sp = srcs[i];
        const Tw32Entry tw = ((c >> 8u) != 0u) ? make_tw32_rt(c) : Tw32Entry{};
        v2_pmull_gf32_acc_term(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                               vld1q_u8(sp + 0u), vld1q_u8(sp + 32u), vld1q_u8(sp + 16u),
                               vld1q_u8(sp + 48u), c, tw);
    }
    V2_NEON_BARRIER();
    v2_finish_pmull_gf32_planes(dst + 0u, dst + 16u, dst + 32u, dst + 48u, y0_lo, y0_hi, y1_lo,
                                y1_hi, y2_lo, y2_hi, y3_lo, y3_hi, accumulate);
}

static CHEETAH_NOINLINE void v2_tiny_dot_gf32_64b_indexed_pmull(uint8_t* dst,
                                                                const uint8_t* const* srcs,
                                                                const uint8_t* z_idx,
                                                                uint32_t cnt,
                                                                bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
    uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
    uint8x16_t y2_lo = vdupq_n_u8(0u), y2_hi = vdupq_n_u8(0u);
    uint8x16_t y3_lo = vdupq_n_u8(0u), y3_hi = vdupq_n_u8(0u);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t* const sp = srcs[i];
        const Tw32Entry& tw = kTinyTw.tw32[z_idx[i] & 127u];
        v2_pmull_gf32_acc_full(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                               vld1q_u8(sp + 0u), vld1q_u8(sp + 32u), vld1q_u8(sp + 16u),
                               vld1q_u8(sp + 48u), tw);
    }
    V2_NEON_BARRIER();
    v2_finish_pmull_gf32_planes(dst + 0u, dst + 16u, dst + 32u, dst + 48u, y0_lo, y0_hi, y1_lo,
                                y1_hi, y2_lo, y2_hi, y3_lo, y3_hi, accumulate);
}

struct V2Dot32Src {
    const uint8_t* sp;
    uint32_t raw;
    Tw32Entry tw;
};

static CHEETAH_NOINLINE void v2_stream_dot_gf32_1dst_pmull_batch(uint8_t* dst,
                                                                 const V2Dot32Src* batch,
                                                                 uint32_t n_sub,
                                                                 size_t q,
                                                                 bool accumulate) noexcept {
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    const uint8x16_t red_lo = vld1q_u8(kNibble.entry[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(kNibble.entry[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t off = 0u;
    for (; off + 16u <= q; off += 16u) {
        uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
        uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
        uint8x16_t y2_lo = vdupq_n_u8(0u), y2_hi = vdupq_n_u8(0u);
        uint8x16_t y3_lo = vdupq_n_u8(0u), y3_hi = vdupq_n_u8(0u);
        for (uint32_t k = 0u; k < n_sub; ++k) {
            const uint8_t* const sp = batch[k].sp + off;
            v2_pmull_gf32_acc_term(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                                   vld1q_u8(sp), vld1q_u8(sp + q2), vld1q_u8(sp + q),
                                   vld1q_u8(sp + q3), batch[k].raw, batch[k].tw);
        }
        V2_NEON_BARRIER();
        uint8x16_t r0 = v2_reduce_pmull_p8(y0_lo, y0_hi, red_lo, red_hi, mask_0f);
        uint8x16_t r2 = v2_reduce_pmull_p8(y2_lo, y2_hi, red_lo, red_hi, mask_0f);
        uint8x16_t r1 = v2_reduce_pmull_p8(y1_lo, y1_hi, red_lo, red_hi, mask_0f);
        uint8x16_t r3 = v2_reduce_pmull_p8(y3_lo, y3_hi, red_lo, red_hi, mask_0f);
        if (accumulate) {
            r0 = veorq_u8(r0, vld1q_u8(dst + off));
            r2 = veorq_u8(r2, vld1q_u8(dst + q + off));
            r1 = veorq_u8(r1, vld1q_u8(dst + q2 + off));
            r3 = veorq_u8(r3, vld1q_u8(dst + q3 + off));
        }
        vst1q_u8(dst + off, r0);
        vst1q_u8(dst + q + off, r2);
        vst1q_u8(dst + q2 + off, r1);
        vst1q_u8(dst + q3 + off, r3);
    }

    for (; off < q; ++off) {
        uint8_t p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u, r0 = 0u, r1 = 0u;
        for (uint32_t k = 0u; k < n_sub; ++k) {
            const uint8_t* const sp = batch[k].sp + off;
            const Tw32Entry& tw = batch[k].tw;
            const uint8_t v0 = sp[0], v2 = sp[q], v1 = sp[q2], v3 = sp[q3];
            const uint8_t m0 = gf8_mul_rt(v0, tw.k[0]);
            p0 ^= static_cast<uint8_t>(m0 ^ gf8_mul_rt(v1, tw.k[1]));
            p1 ^= static_cast<uint8_t>(m0 ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
            const uint8_t m1 = gf8_mul_rt(v2, tw.k[3]);
            q0 ^= static_cast<uint8_t>(m1 ^ gf8_mul_rt(v3, tw.k[4]));
            q1 ^= static_cast<uint8_t>(m1 ^ gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
            const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2);
            const uint8_t u1 = static_cast<uint8_t>(v1 ^ v3);
            const uint8_t m2 = gf8_mul_rt(u0, tw.k[6]);
            r0 ^= static_cast<uint8_t>(m2 ^ gf8_mul_rt(u1, tw.k[7]));
            r1 ^= static_cast<uint8_t>(m2 ^ gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
        }
        if (accumulate) {
            dst[off] ^= static_cast<uint8_t>(p0 ^ q0);
            dst[q + off] ^= static_cast<uint8_t>(p0 ^ r0);
            dst[q2 + off] ^= static_cast<uint8_t>(p1 ^ q1);
            dst[q3 + off] ^= static_cast<uint8_t>(p1 ^ r1);
        } else {
            dst[off] = static_cast<uint8_t>(p0 ^ q0);
            dst[q + off] = static_cast<uint8_t>(p0 ^ r0);
            dst[q2 + off] = static_cast<uint8_t>(p1 ^ q1);
            dst[q3 + off] = static_cast<uint8_t>(p1 ^ r1);
        }
    }
}

static inline void v2_stream_dot_gf32_1dst_pmull(uint8_t* dst,
                                                 const uint8_t* const* srcs,
                                                 const uint32_t* coeffs,
                                                 uint32_t cnt,
                                                 size_t coded_bytes,
                                                 bool accumulate) noexcept {
    const size_t q = coded_bytes >> 2u;
    if (cnt < 2u || q < 16u) {
        impl_stream_dot_gf32_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
        return;
    }
    if (cnt > 32u) {
        for (uint32_t i = 32u; i < cnt; ++i) {
            if (srcs[i] == dst && coeffs[i] != 0u) {
                impl_stream_dot_gf32_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, coded_bytes,
                                                         accumulate);
                return;
            }
        }
    }
    V2Dot32Src batch[32];
    uint32_t n_sub = 0u;
    bool any_written = false;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t c = coeffs[i];
        if (c == 0u) continue;
        batch[n_sub].sp = srcs[i];
        batch[n_sub].raw = c;
        batch[n_sub].tw = make_tw32_rt(c);
        if (++n_sub == 32u) {
            v2_stream_dot_gf32_1dst_pmull_batch(dst, batch, 32u, q, accumulate || any_written);
            any_written = true;
            n_sub = 0u;
        }
    }
    if (n_sub > 0u) {
        if (!any_written && n_sub == 1u) {
            impl_stream_dot_gf32_1dst<NeonNibbleOps>(dst, &batch[0].sp, &batch[0].raw, 1u,
                                                     coded_bytes, accumulate);
            return;
        }
        v2_stream_dot_gf32_1dst_pmull_batch(dst, batch, n_sub, q, accumulate || any_written);
        any_written = true;
    }
    if (!any_written && !accumulate) {
        std::memset(dst, 0, coded_bytes);
    }
}

struct V2Dot16Src {
    const uint8_t* sp;
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
};

static CHEETAH_NOINLINE void v2_stream_dot_gf16_1dst_pmull_batch(uint8_t* d0,
                                                                 uint8_t* d1,
                                                                 const V2Dot16Src* batch,
                                                                 uint32_t n_sub,
                                                                 size_t sl,
                                                                 size_t half,
                                                                 size_t sl_len,
                                                                 bool accumulate) noexcept {
    const uint8x16_t red_lo = vld1q_u8(kNibble.entry[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(kNibble.entry[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t off = 0u;
    for (; off + 32u <= sl_len; off += 32u) {
        uint8x16_t c0a_lo = vdupq_n_u8(0u), c0a_hi = vdupq_n_u8(0u);
        uint8x16_t c1a_lo = vdupq_n_u8(0u), c1a_hi = vdupq_n_u8(0u);
        uint8x16_t c0b_lo = vdupq_n_u8(0u), c0b_hi = vdupq_n_u8(0u);
        uint8x16_t c1b_lo = vdupq_n_u8(0u), c1b_hi = vdupq_n_u8(0u);
        for (uint32_t i = 0u; i < n_sub; ++i) {
            const uint8_t* const s0 = batch[i].sp + sl + off;
            const uint8_t* const s1 = s0 + half;
            const uint8x16_t a0a = vld1q_u8(s0);
            const uint8x16_t a0b = vld1q_u8(s0 + 16u);
            const uint8x16_t a1a = vld1q_u8(s1);
            const uint8x16_t a1b = vld1q_u8(s1 + 16u);
            const poly8x16_t pa0a = vreinterpretq_p8_u8(a0a);
            const poly8x16_t pa0b = vreinterpretq_p8_u8(a0b);
            const poly8x16_t pa1a = vreinterpretq_p8_u8(a1a);
            const poly8x16_t pa1b = vreinterpretq_p8_u8(a1b);
            const poly8x16_t ps01a = vreinterpretq_p8_u8(veorq_u8(a0a, a1a));
            const poly8x16_t ps01b = vreinterpretq_p8_u8(veorq_u8(a0b, a1b));
            {
                const poly8x16_t vk0 = v2_dup_p8(batch[i].k0);
                const uint8x16_t qa_lo =
                    vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0a), vget_low_p8(vk0)));
                const uint8x16_t qa_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0a, vk0));
                const uint8x16_t qb_lo =
                    vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0b), vget_low_p8(vk0)));
                const uint8x16_t qb_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0b, vk0));
                c0a_lo = veorq_u8(c0a_lo, qa_lo);
                c1a_lo = veorq_u8(c1a_lo, qa_lo);
                c0a_hi = veorq_u8(c0a_hi, qa_hi);
                c1a_hi = veorq_u8(c1a_hi, qa_hi);
                c0b_lo = veorq_u8(c0b_lo, qb_lo);
                c1b_lo = veorq_u8(c1b_lo, qb_lo);
                c0b_hi = veorq_u8(c0b_hi, qb_hi);
                c1b_hi = veorq_u8(c1b_hi, qb_hi);
            }
            {
                const poly8x16_t vk1 = v2_dup_p8(batch[i].k1);
                v2_pmull_acc(c0a_lo, c0a_hi, pa1a, vk1);
                v2_pmull_acc(c0b_lo, c0b_hi, pa1b, vk1);
            }
            {
                const poly8x16_t vk2 = v2_dup_p8(batch[i].k2);
                v2_pmull_acc(c1a_lo, c1a_hi, ps01a, vk2);
                v2_pmull_acc(c1b_lo, c1b_hi, ps01b, vk2);
            }
        }
        uint8x16_t r0a = v2_reduce_pmull_p8(c0a_lo, c0a_hi, red_lo, red_hi, mask_0f);
        uint8x16_t r0b = v2_reduce_pmull_p8(c0b_lo, c0b_hi, red_lo, red_hi, mask_0f);
        uint8x16_t r1a = v2_reduce_pmull_p8(c1a_lo, c1a_hi, red_lo, red_hi, mask_0f);
        uint8x16_t r1b = v2_reduce_pmull_p8(c1b_lo, c1b_hi, red_lo, red_hi, mask_0f);
        if (accumulate) {
            r0a = veorq_u8(r0a, vld1q_u8(d0 + off));
            r0b = veorq_u8(r0b, vld1q_u8(d0 + off + 16u));
            r1a = veorq_u8(r1a, vld1q_u8(d1 + off));
            r1b = veorq_u8(r1b, vld1q_u8(d1 + off + 16u));
        }
        vst1q_u8(d0 + off, r0a);
        vst1q_u8(d0 + off + 16u, r0b);
        vst1q_u8(d1 + off, r1a);
        vst1q_u8(d1 + off + 16u, r1b);
    }
    if (off + 16u <= sl_len) {
        uint8x16_t c0_lo = vdupq_n_u8(0u), c0_hi = vdupq_n_u8(0u);
        uint8x16_t c1_lo = vdupq_n_u8(0u), c1_hi = vdupq_n_u8(0u);
        for (uint32_t i = 0u; i < n_sub; ++i) {
            const uint8_t* const s0 = batch[i].sp + sl + off;
            const uint8x16_t a0 = vld1q_u8(s0);
            const uint8x16_t a1 = vld1q_u8(s0 + half);
            v2_pmull_k16_acc_lowreg(c0_lo, c0_hi, c1_lo, c1_hi, vreinterpretq_p8_u8(a0),
                                    vreinterpretq_p8_u8(a1),
                                    vreinterpretq_p8_u8(veorq_u8(a0, a1)), batch[i].k0,
                                    batch[i].k1, batch[i].k2);
        }
        uint8x16_t r0 = v2_reduce_pmull_p8(c0_lo, c0_hi, red_lo, red_hi, mask_0f);
        uint8x16_t r1 = v2_reduce_pmull_p8(c1_lo, c1_hi, red_lo, red_hi, mask_0f);
        if (accumulate) {
            r0 = veorq_u8(r0, vld1q_u8(d0 + off));
            r1 = veorq_u8(r1, vld1q_u8(d1 + off));
        }
        vst1q_u8(d0 + off, r0);
        vst1q_u8(d1 + off, r1);
        off += 16u;
    }
    for (; off < sl_len; ++off) {
        uint8_t a0 = accumulate ? d0[off] : 0u;
        uint8_t a1 = accumulate ? d1[off] : 0u;
        for (uint32_t i = 0u; i < n_sub; ++i) {
            const uint8_t* const s0 = batch[i].sp + sl + off;
            const uint8_t v0 = s0[0], v1 = s0[half];
            const uint8_t m = gf8_mul_rt(v0, batch[i].k0);
            a0 = static_cast<uint8_t>(a0 ^ m ^ gf8_mul_rt(v1, batch[i].k1));
            a1 = static_cast<uint8_t>(
                a1 ^ m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), batch[i].k2));
        }
        d0[off] = a0;
        d1[off] = a1;
    }
}

static inline void v2_stream_dot_gf16_1dst_pmull(uint8_t* dst,
                                                 const uint8_t* const* srcs,
                                                 const uint16_t* coeffs,
                                                 uint32_t cnt,
                                                 size_t coded_bytes,
                                                 bool accumulate) noexcept {
    const size_t half = coded_bytes >> 1u;
    if (cnt < 4u || half < 16u) {
        impl_stream_dot_gf16_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
        return;
    }
    uint32_t nz_total = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (coeffs[i] != 0u) {
            if (i >= 32u && srcs[i] == dst) {
                impl_stream_dot_gf16_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, coded_bytes,
                                                         accumulate);
                return;
            }
            ++nz_total;
        }
    }
    if (nz_total < 4u) {
        impl_stream_dot_gf16_1dst<NeonNibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
        return;
    }
    uint8_t* const dst_hi = dst + half;
    static constexpr size_t kSlab = 8192u;
    for (size_t sl = 0u; sl < half; sl += kSlab) {
        const size_t sl_len = (half - sl > kSlab) ? kSlab : (half - sl);
        uint8_t* const d0 = dst + sl;
        uint8_t* const d1 = dst_hi + sl;
        bool acc_cur = accumulate;
        V2Dot16Src batch[32];
        uint32_t n_sub = 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
            batch[n_sub] = V2Dot16Src{srcs[i], b0, kNibble.a20[b1], static_cast<uint8_t>(b0 ^ b1)};
            if (++n_sub == 32u) {
                v2_stream_dot_gf16_1dst_pmull_batch(d0, d1, batch, 32u, sl, half, sl_len, acc_cur);
                acc_cur = true;
                n_sub = 0u;
            }
        }
        if (n_sub > 0u) {
            v2_stream_dot_gf16_1dst_pmull_batch(d0, d1, batch, n_sub, sl, half, sl_len, acc_cur);
        }
    }
}

}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    v2_tiny_dot_gf32_64b_pmull(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf32_64b_indexed_neon(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    v2_tiny_dot_gf32_64b_indexed_pmull(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf32_64b_neon(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
    v2_tiny_scale_gf32_64b_pmull(dst, src, c32, accumulate);
}
void tiny_dot_gf64_64b_neon(uint8_t* dst, const uint8_t* const* srcs, const uint64_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf64_64b<NeonNibbleOps>(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf64_64b_indexed_neon(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf64_64b_indexed<NeonNibbleOps>(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf64_64b_neon(uint8_t* dst, const uint8_t* src, uint64_t c64, bool accumulate) noexcept {
    impl_tiny_scale_gf64_64b<NeonNibbleOps>(dst, src, c64, accumulate);
}
void stream_dot_gf16_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    v2_stream_dot_gf16_1dst_pmull(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_m2_eval_cache_neon(uint8_t* dst, const uint8_t* cache_base, uint32_t A, uint32_t d, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes) noexcept {
    impl_stream_m2_eval_cache<NeonNibbleOps>(dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes);
}
void stream_m2_eval_cache_cm_d5_neon(uint8_t* dst, const uint8_t* cache_base, uint32_t A, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes) noexcept {
    impl_stream_m2_eval_cache_cm_d5<NeonNibbleOps>(dst, cache_base, A, c8_vec, w16_vec, coded_bytes);
}
void stream_batch_mul_add_gf16_neon(uint8_t* const* dsts, const uint8_t* const* srcs, const uint16_t* c16s, uint64_t init_mask, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_batch_mul_add_gf16<NeonNibbleOps>(dsts, srcs, c16s, init_mask, cnt, coded_bytes);
}
void stream_r4_add_d_gf8_neon(uint8_t* bank_base, const uint8_t* src, const uint8_t* c8s, uint32_t init_mask, uint32_t d, size_t coded_bytes) noexcept {
    impl_stream_r4_add_d_gf8<NeonNibbleOps>(bank_base, src, c8s, init_mask, d, coded_bytes);
}
void stream_r4_fold_class_gf8_neon(uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes) noexcept {
    impl_stream_r4_fold_class_gf8<NeonNibbleOps>(class_base, d, rho_pows, coded_bytes);
}
void stream_r4_add_src_fused_neon(uint8_t* raw_p, uint8_t* mom_base, uint8_t* old_delay, uint8_t* new_delay, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_fused<NeonNibbleOps>(raw_p, mom_base, old_delay, new_delay, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_r4_add_src_r0_fused_neon(uint8_t* raw_p, uint8_t* mom_base, uint8_t* ev_dst, uint8_t* in_dst, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_r0_fused<NeonNibbleOps>(raw_p, mom_base, ev_dst, in_dst, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_m2_rebuild_chunk_neon(uint8_t* cache_base, uint8_t* mom_base, uint32_t m_mom, const uint8_t* const* srcs, const uint8_t* dst_bins, const uint16_t* c16s, const uint8_t* z8s, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_m2_rebuild_chunk<NeonNibbleOps>(cache_base, mom_base, m_mom, srcs, dst_bins, c16s, z8s, cnt, coded_bytes);
}
void stream_m2_patch_pair_unfolded_neon(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* const* srcs_a, const uint8_t* const* srcs_b, const uint8_t* dst_bins_a, const uint8_t* dst_bins_b, const uint16_t* c16s_a, const uint16_t* c16s_b, const uint8_t* z8s, uint32_t pair_cnt, size_t coded_bytes) noexcept {
    impl_stream_m2_patch_pair_unfolded<NeonNibbleOps>(cache_base, mom_base, srcs_a, srcs_b, dst_bins_a, dst_bins_b, c16s_a, c16s_b, z8s, pair_cnt, coded_bytes);
}
void stream_m2_patch_folded_d5_neon(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* rho_pows, const uint8_t* const* srcs, const uint8_t* dst_as, const uint8_t* dst_ks, const uint16_t* c16s, const uint8_t* z8s, uint32_t pair_cnt, uint32_t total_cnt, size_t coded_bytes) noexcept {
    impl_stream_m2_patch_folded_d5<NeonNibbleOps>(cache_base, mom_base, rho_pows, srcs, dst_as, dst_ks, c16s, z8s, pair_cnt, total_cnt, coded_bytes);
}
void stream_dot_gf32_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    v2_stream_dot_gf32_1dst_pmull(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_mul_add_gf32_1src_neon(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint32_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<NeonNibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

}  // namespace serval::v2::stream

#endif
