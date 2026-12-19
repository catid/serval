// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Shared internal-linkage ARM64 ASIMD (ARMv8.0-A baseline & ARMv8.0-A +sha3)
// implementation for all 19 Serval v2_stream compute leaves.
//
// Key ARM64 / Neoverse-V2 optimizations:
//   - FEAT_SHA3 (`veor3q_u8` 3-way XOR) fusion across all nibble-LUT & PMULL leaves
//     when compiled in the runtime-dispatched `+sha3` leaf TU.
//   - Native 8-byte `vmull_p8` (`poly8x8_t -> poly16x8_t`) deferred mod-0x11D reduction
//     for T64 (`tiny_dot_gf64_64b*`, `tiny_scale_gf64_64b`) with 16B-aligned `Tw32Pad`
//     vector loads + `vdup_laneq_u8` lane broadcasts: 7 vector loads/pkt (down from 58!),
//     0 LUT loads in the packet loop, 0 Q-register stack spills!
//   - Native 16-byte `vmull_p8` + `vmull_high_p8` deferred mod-0x11D reduction for T32
//     (`tiny_dot_gf32_64b*`, `tiny_scale_gf32_64b`) and multi-source GF(2^32) dot products
//     (`stream_dot_gf32_1dst` with >= 2 active sources): 5 vector loads/pkt, 1 reduction
//     per destination plane instead of per source, 0 Q-register stack spills!
//
// MUST ONLY be included inside `namespace { ... }` of `v2_stream_neon.cpp` or
// `v2_stream_neon_sha3.cpp`. Zero COMDAT, zero weak FUNC, zero `.init_array`.

struct Arm64NibbleOps {
    using Vec = uint8x16_t;
    using Vec16 = uint8x16_t;
    static constexpr size_t kW = 16u;
    static constexpr uint32_t kLanes16 = 1u;
    static constexpr bool kLargeRegFile = true;  // AArch64 has 32 architectural v0..v31 registers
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
    static CHEETAH_FORCE_INLINE Vec vxor3(Vec a, Vec b, Vec c) noexcept {
#if defined(__ARM_FEATURE_SHA3)
        return veor3q_u8(a, b, c);
#else
        return veorq_u8(veorq_u8(a, b), c);
#endif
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
#if defined(__ARM_FEATURE_SHA3)
        return veor3q_u8(acc, vqtbl1q_u8(l.lo, s.lo), vqtbl1q_u8(l.hi, s.hi));
#else
        return veorq_u8(acc, mul_split(s, l));
#endif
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
// ARM64 PMULL.P8 (Mandatory ARMv8.0-A ASIMD) Deferred-Reduction Fastpaths
// ============================================================================

struct alignas(16) Arm64Tw32Pad {
    uint8_t k[16]{};
};

struct alignas(16) Arm64Tw64Pad {
    Arm64Tw32Pad a{};
    Arm64Tw32Pad b{};
    Arm64Tw32Pad s{};
};

struct Arm64TinyTwTables {
    Arm64Tw32Pad tw32[128]{};
    Arm64Tw64Pad tw64[128]{};
};

consteval Arm64Tw32Pad pad_tw32_ce(const Tw32Entry& e) noexcept {
    Arm64Tw32Pad p{};
    for (uint32_t i = 0u; i < 9u; ++i) p.k[i] = e.k[i];
    return p;
}

consteval Arm64TinyTwTables make_arm64_tiny_tw_ce() noexcept {
    Arm64TinyTwTables t{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        t.tw32[z] = pad_tw32_ce(kTinyTw.tw32[z]);
        t.tw64[z].a = pad_tw32_ce(kTinyTw.tw64[z].a);
        t.tw64[z].b = pad_tw32_ce(kTinyTw.tw64[z].b);
        t.tw64[z].s = pad_tw32_ce(kTinyTw.tw64[z].s);
    }
    return t;
}

static constexpr Arm64TinyTwTables kArm64TinyTw = make_arm64_tiny_tw_ce();

static CHEETAH_FORCE_INLINE uint8x16_t arm64_make_tw32_vec_rt(uint32_t w) noexcept {
    const Tw32Entry e = make_tw32_rt(w);
    alignas(16) uint8_t buf[16] = {
        e.k[0], e.k[1], e.k[2], e.k[3], e.k[4], e.k[5], e.k[6], e.k[7],
        e.k[8], 0u, 0u, 0u, 0u, 0u, 0u, 0u
    };
    return vld1q_u8(buf);
}

static CHEETAH_FORCE_INLINE uint8x16_t arm64_xor3(uint8x16_t a,
                                                  uint8x16_t b,
                                                  uint8x16_t c) noexcept {
#if defined(__ARM_FEATURE_SHA3)
    return veor3q_u8(a, b, c);
#else
    return veorq_u8(veorq_u8(a, b), c);
#endif
}

static CHEETAH_FORCE_INLINE uint8x16_t arm64_reduce_pmull_p8(uint8x16_t acc_lo,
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
    return arm64_xor3(lo_bytes, r_lo, r_hi);
}

template <int Lane>
static CHEETAH_FORCE_INLINE uint8x16_t arm64_pmull8_lane(uint8x8_t x, uint8x16_t tw_v) noexcept {
    const poly8x8_t pc = vreinterpret_p8_u8(vdup_laneq_u8(tw_v, Lane));
    return vreinterpretq_u8_p16(vmull_p8(vreinterpret_p8_u8(x), pc));
}

template <int Lane>
static CHEETAH_FORCE_INLINE void arm64_pmull16_lane(uint8x16_t x,
                                                    uint8x16_t tw_v,
                                                    uint8x16_t& out_lo,
                                                    uint8x16_t& out_hi) noexcept {
    const poly8x16_t px = vreinterpretq_p8_u8(x);
    const poly8x16_t pc = vreinterpretq_p8_u8(vdupq_laneq_u8(tw_v, Lane));
    out_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(px), vget_low_p8(pc)));
    out_hi = vreinterpretq_u8_p16(vmull_high_p8(px, pc));
}

static CHEETAH_FORCE_INLINE void arm64_pmull16_acc_c8(uint8x16_t& acc_lo,
                                                      uint8x16_t& acc_hi,
                                                      uint8x16_t x,
                                                      poly8x16_t pc) noexcept {
    const poly8x16_t px = vreinterpretq_p8_u8(x);
    acc_lo = veorq_u8(acc_lo, vreinterpretq_u8_p16(vmull_p8(vget_low_p8(px), vget_low_p8(pc))));
    acc_hi = veorq_u8(acc_hi, vreinterpretq_u8_p16(vmull_high_p8(px, pc)));
}

// Unreduced 16-lane GF(2^32) Karatsuba MAC into 8 widened accumulators (y0..y3)_{lo,hi},
#if defined(_MSC_VER)
# define ARM64_PIN_PTR(p) ((void)0)
# define ARM64_PIN_VEC4(a, b, c, d) ((void)0)
#else
# define ARM64_PIN_PTR(p) asm volatile("" : "+r"(p))
# define ARM64_PIN_VEC4(a, b, c, d) asm volatile("" : "+w"(a), "+w"(b), "+w"(c), "+w"(d))
#endif

// Unreduced 16-lane GF(2^32) Karatsuba MAC on 16-byte planes (`poly8x16_t -> poly16x8_t x 2`),
// taking all 9 Karatsuba bytes packed in ONE Q-register `tw_v` (1 vector load, 0 spills!).
static CHEETAH_FORCE_INLINE void arm64_gf32_mac16_pmull_vec(
    uint8x16_t& y0_lo, uint8x16_t& y0_hi,
    uint8x16_t& y1_lo, uint8x16_t& y1_hi,
    uint8x16_t& y2_lo, uint8x16_t& y2_hi,
    uint8x16_t& y3_lo, uint8x16_t& y3_hi,
    uint8x16_t v0, uint8x16_t v1,
    uint8x16_t v2, uint8x16_t v3,
    uint8x16_t tw_v) noexcept {
    {
        uint8x16_t m_lo, m_hi, t_lo, t_hi;
        arm64_pmull16_lane<0>(v0, tw_v, m_lo, m_hi);
        arm64_pmull16_lane<1>(v1, tw_v, t_lo, t_hi);
        const uint8x16_t p0_lo = veorq_u8(m_lo, t_lo);
        const uint8x16_t p0_hi = veorq_u8(m_hi, t_hi);
        y0_lo = veorq_u8(y0_lo, p0_lo);
        y0_hi = veorq_u8(y0_hi, p0_hi);
        y2_lo = veorq_u8(y2_lo, p0_lo);
        y2_hi = veorq_u8(y2_hi, p0_hi);

        arm64_pmull16_lane<2>(veorq_u8(v0, v1), tw_v, t_lo, t_hi);
        const uint8x16_t p1_lo = veorq_u8(m_lo, t_lo);
        const uint8x16_t p1_hi = veorq_u8(m_hi, t_hi);
        y1_lo = veorq_u8(y1_lo, p1_lo);
        y1_hi = veorq_u8(y1_hi, p1_hi);
        y3_lo = veorq_u8(y3_lo, p1_lo);
        y3_hi = veorq_u8(y3_hi, p1_hi);
    }
    ARM64_PIN_VEC4(y0_lo, y0_hi, y2_lo, y2_hi);
    ARM64_PIN_VEC4(y1_lo, y1_hi, y3_lo, y3_hi);
    {
        uint8x16_t m_lo, m_hi, t_lo, t_hi;
        arm64_pmull16_lane<3>(v2, tw_v, m_lo, m_hi);
        arm64_pmull16_lane<4>(v3, tw_v, t_lo, t_hi);
        y0_lo = arm64_xor3(y0_lo, m_lo, t_lo);
        y0_hi = arm64_xor3(y0_hi, m_hi, t_hi);

        arm64_pmull16_lane<5>(veorq_u8(v2, v3), tw_v, t_lo, t_hi);
        y1_lo = arm64_xor3(y1_lo, m_lo, t_lo);
        y1_hi = arm64_xor3(y1_hi, m_hi, t_hi);
    }
    ARM64_PIN_VEC4(y0_lo, y0_hi, y1_lo, y1_hi);
    {
        const uint8x16_t u0 = veorq_u8(v0, v2);
        const uint8x16_t u1 = veorq_u8(v1, v3);
        uint8x16_t m_lo, m_hi, t_lo, t_hi;
        arm64_pmull16_lane<6>(u0, tw_v, m_lo, m_hi);
        arm64_pmull16_lane<7>(u1, tw_v, t_lo, t_hi);
        y2_lo = arm64_xor3(y2_lo, m_lo, t_lo);
        y2_hi = arm64_xor3(y2_hi, m_hi, t_hi);

        arm64_pmull16_lane<8>(veorq_u8(u0, u1), tw_v, t_lo, t_hi);
        y3_lo = arm64_xor3(y3_lo, m_lo, t_lo);
        y3_hi = arm64_xor3(y3_hi, m_hi, t_hi);
    }
    ARM64_PIN_VEC4(y2_lo, y2_hi, y3_lo, y3_hi);
}

static CHEETAH_FORCE_INLINE void arm64_finish_gf32_64b_pmull(
    uint8_t* dst,
    uint8x16_t y0_lo, uint8x16_t y0_hi,
    uint8x16_t y1_lo, uint8x16_t y1_hi,
    uint8x16_t y2_lo, uint8x16_t y2_hi,
    uint8x16_t y3_lo, uint8x16_t y3_hi,
    bool accumulate) noexcept {
    const uint8x16_t red_lo = vld1q_u8(kNibble.entry[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(kNibble.entry[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    uint8x16_t r0 = arm64_reduce_pmull_p8(y0_lo, y0_hi, red_lo, red_hi, mask_0f);
    uint8x16_t r2 = arm64_reduce_pmull_p8(y2_lo, y2_hi, red_lo, red_hi, mask_0f);
    uint8x16_t r1 = arm64_reduce_pmull_p8(y1_lo, y1_hi, red_lo, red_hi, mask_0f);
    uint8x16_t r3 = arm64_reduce_pmull_p8(y3_lo, y3_hi, red_lo, red_hi, mask_0f);
    if (accumulate) {
        r0 = veorq_u8(r0, vld1q_u8(dst + 0u));
        r2 = veorq_u8(r2, vld1q_u8(dst + 16u));
        r1 = veorq_u8(r1, vld1q_u8(dst + 32u));
        r3 = veorq_u8(r3, vld1q_u8(dst + 48u));
    }
    vst1q_u8(dst + 0u, r0);
    vst1q_u8(dst + 16u, r2);
    vst1q_u8(dst + 32u, r1);
    vst1q_u8(dst + 48u, r3);
}

static CHEETAH_NOINLINE void arm64_tiny_scale_gf32_64b(uint8_t* dst,
                                                       const uint8_t* src,
                                                       uint32_t c32,
                                                       bool accumulate) noexcept {
    if (c32 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c32 == 1u) {
        if (accumulate) {
            vec_xor_range<Arm64NibbleOps>(dst, src, 64u);
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    const uint8x16_t tw_v = arm64_make_tw32_vec_rt(c32);
    const uint8x16_t v0 = vld1q_u8(src + 0u);
    const uint8x16_t v2 = vld1q_u8(src + 16u);
    const uint8x16_t v1 = vld1q_u8(src + 32u);
    const uint8x16_t v3 = vld1q_u8(src + 48u);
    uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
    uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
    uint8x16_t y2_lo = vdupq_n_u8(0u), y2_hi = vdupq_n_u8(0u);
    uint8x16_t y3_lo = vdupq_n_u8(0u), y3_hi = vdupq_n_u8(0u);
    arm64_gf32_mac16_pmull_vec(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                               v0, v1, v2, v3, tw_v);
#if defined(__GNUC__) && !defined(__clang__)
    asm volatile("" : "+w"(y0_lo), "+w"(y0_hi), "+w"(y1_lo), "+w"(y1_hi),
                      "+w"(y2_lo), "+w"(y2_hi), "+w"(y3_lo), "+w"(y3_hi));
#endif
    arm64_finish_gf32_64b_pmull(dst, y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                                accumulate);
}

static CHEETAH_NOINLINE void arm64_tiny_dot_gf32_64b(uint8_t* dst,
                                                     const uint8_t* const* srcs,
                                                     const uint32_t* coeffs,
                                                     uint32_t cnt,
                                                     bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        arm64_tiny_scale_gf32_64b(dst, srcs[0], coeffs[0], accumulate);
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
        const uint8x16_t tw_v = arm64_make_tw32_vec_rt(c);
        arm64_gf32_mac16_pmull_vec(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                                   vld1q_u8(sp + 0u), vld1q_u8(sp + 32u),
                                   vld1q_u8(sp + 16u), vld1q_u8(sp + 48u), tw_v);
    }
    arm64_finish_gf32_64b_pmull(dst, y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                                accumulate);
}

static CHEETAH_NOINLINE void arm64_tiny_dot_gf32_64b_indexed(uint8_t* dst,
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
        const uint8x16_t tw_v = vld1q_u8(kArm64TinyTw.tw32[z_idx[i] & 127u].k);
        arm64_gf32_mac16_pmull_vec(y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                                   vld1q_u8(sp + 0u), vld1q_u8(sp + 32u),
                                   vld1q_u8(sp + 16u), vld1q_u8(sp + 48u), tw_v);
    }
    arm64_finish_gf32_64b_pmull(dst, y0_lo, y0_hi, y1_lo, y1_hi, y2_lo, y2_hi, y3_lo, y3_hi,
                                accumulate);
}

// Unreduced 8-lane GF(2^32) Karatsuba MAC on 8-byte planes (`poly8x8_t -> poly16x8_t`),
// taking all 9 Karatsuba bytes packed in ONE Q-register `tw_v` (1 vector load, 0 spills!).
static CHEETAH_FORCE_INLINE void arm64_gf32_mac8_pmull_vec(
    uint8x16_t& y0, uint8x16_t& y1,
    uint8x16_t& y2, uint8x16_t& y3,
    uint8x8_t v0, uint8x8_t v1,
    uint8x8_t v2, uint8x8_t v3,
    uint8x16_t tw_v) noexcept {
    {
        const uint8x16_t m = arm64_pmull8_lane<0>(v0, tw_v);
        const uint8x16_t p0 = veorq_u8(m, arm64_pmull8_lane<1>(v1, tw_v));
        y0 = veorq_u8(y0, p0);
        y2 = veorq_u8(y2, p0);
        const uint8x16_t p1 = veorq_u8(m, arm64_pmull8_lane<2>(veor_u8(v0, v1), tw_v));
        y1 = veorq_u8(y1, p1);
        y3 = veorq_u8(y3, p1);
    }
    {
        const uint8x16_t m = arm64_pmull8_lane<3>(v2, tw_v);
        y0 = arm64_xor3(y0, m, arm64_pmull8_lane<4>(v3, tw_v));
        y1 = arm64_xor3(y1, m, arm64_pmull8_lane<5>(veor_u8(v2, v3), tw_v));
    }
    {
        const uint8x8_t u0 = veor_u8(v0, v2);
        const uint8x8_t u1 = veor_u8(v1, v3);
        const uint8x16_t m = arm64_pmull8_lane<6>(u0, tw_v);
        y2 = arm64_xor3(y2, m, arm64_pmull8_lane<7>(u1, tw_v));
        y3 = arm64_xor3(y3, m, arm64_pmull8_lane<8>(veor_u8(u0, u1), tw_v));
    }
}

static CHEETAH_FORCE_INLINE void arm64_gf64_mac_pkt_pmull_vec(
    uint8x16_t& L0, uint8x16_t& L1, uint8x16_t& L2, uint8x16_t& L3,
    uint8x16_t& H0, uint8x16_t& H1, uint8x16_t& H2, uint8x16_t& H3,
    const uint8_t* sp,
    const uint8_t* tw_a_p,
    const uint8_t* tw_b_p,
    const uint8_t* tw_s_p) noexcept {
    // 64B T64 layout: [a0(8B), a2(8B) | a1(8B), a3(8B) | b0(8B), b2(8B) | b1(8B), b3(8B)].
    uint8x16_t a02 = vld1q_u8(sp + 0u);
    uint8x16_t a13 = vld1q_u8(sp + 16u);
    {
        const uint8x16_t tw_a = vld1q_u8(tw_a_p);
        uint8x16_t y0 = vdupq_n_u8(0u), y1 = vdupq_n_u8(0u);
        uint8x16_t y2 = vdupq_n_u8(0u), y3 = vdupq_n_u8(0u);
        arm64_gf32_mac8_pmull_vec(y0, y1, y2, y3,
                                  vget_low_u8(a02), vget_low_u8(a13),
                                  vget_high_u8(a02), vget_high_u8(a13), tw_a);
        L0 = veorq_u8(L0, y0); H0 = veorq_u8(H0, y0);
        L1 = veorq_u8(L1, y1); H1 = veorq_u8(H1, y1);
        L2 = veorq_u8(L2, y2); H2 = veorq_u8(H2, y2);
        L3 = veorq_u8(L3, y3); H3 = veorq_u8(H3, y3);
    }
    ARM64_PIN_VEC4(L0, L1, L2, L3);
    ARM64_PIN_VEC4(H0, H1, H2, H3);

    const uint8x16_t b02 = vld1q_u8(sp + 32u);
    const uint8x16_t b13 = vld1q_u8(sp + 48u);
    {
        const uint8x16_t tw_b = vld1q_u8(tw_b_p);
        arm64_gf32_mac8_pmull_vec(L0, L1, L2, L3,
                                  vget_low_u8(b02), vget_low_u8(b13),
                                  vget_high_u8(b02), vget_high_u8(b13), tw_b);
    }
    ARM64_PIN_VEC4(L0, L1, L2, L3);

    a02 = veorq_u8(a02, b02);
    a13 = veorq_u8(a13, b13);
    {
        const uint8x16_t tw_s = vld1q_u8(tw_s_p);
        arm64_gf32_mac8_pmull_vec(H0, H1, H2, H3,
                                  vget_low_u8(a02), vget_low_u8(a13),
                                  vget_high_u8(a02), vget_high_u8(a13), tw_s);
    }
    ARM64_PIN_VEC4(H0, H1, H2, H3);
}

static CHEETAH_FORCE_INLINE void arm64_finish_gf64_64b_pmull(
    uint8_t* dst,
    uint8x16_t L0, uint8x16_t L1, uint8x16_t L2, uint8x16_t L3,
    uint8x16_t H0, uint8x16_t H1, uint8x16_t H2, uint8x16_t H3,
    bool accumulate) noexcept {
    const uint8x16_t red_lo = vld1q_u8(kNibble.entry[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(kNibble.entry[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    // arm64_reduce_pmull_p8 simultaneously reduces mod 0x11D and packs [lo8B | hi8B]!
    uint8x16_t lo0 = arm64_reduce_pmull_p8(L0, L2, red_lo, red_hi, mask_0f);
    uint8x16_t lo1 = arm64_reduce_pmull_p8(L1, L3, red_lo, red_hi, mask_0f);
    uint8x16_t hi0 = arm64_reduce_pmull_p8(H0, H2, red_lo, red_hi, mask_0f);
    uint8x16_t hi1 = arm64_reduce_pmull_p8(H1, H3, red_lo, red_hi, mask_0f);
    if (accumulate) {
        lo0 = veorq_u8(lo0, vld1q_u8(dst + 0u));
        lo1 = veorq_u8(lo1, vld1q_u8(dst + 16u));
        hi0 = veorq_u8(hi0, vld1q_u8(dst + 32u));
        hi1 = veorq_u8(hi1, vld1q_u8(dst + 48u));
    }
    vst1q_u8(dst + 0u, lo0);
    vst1q_u8(dst + 16u, lo1);
    vst1q_u8(dst + 32u, hi0);
    vst1q_u8(dst + 48u, hi1);
}

static CHEETAH_FORCE_INLINE void arm64_pack_tw64_rt(uint64_t c64, Arm64Tw64Pad& out) noexcept {
    const uint32_t c0 = static_cast<uint32_t>(c64);
    const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
    const Tw32Entry ea = make_tw32_rt(c0);
    const Tw32Entry eb = make_tw32_rt(gf32_mul_gamma_rt(c1));
    const Tw32Entry es = make_tw32_rt(c0 ^ c1);
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (uint32_t m = 0u; m < 9u; ++m) {
        out.a.k[m] = ea.k[m];
        out.b.k[m] = eb.k[m];
        out.s.k[m] = es.k[m];
    }
}

static CHEETAH_NOINLINE void arm64_tiny_scale_gf64_64b(uint8_t* dst,
                                                       const uint8_t* src,
                                                       uint64_t c64,
                                                       bool accumulate) noexcept {
    if (c64 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c64 == 1u) {
        if (accumulate) {
            vec_xor_range<Arm64NibbleOps>(dst, src, 64u);
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    Arm64Tw64Pad p{};
    arm64_pack_tw64_rt(c64, p);
    uint8x16_t L0 = vdupq_n_u8(0u), L1 = vdupq_n_u8(0u), L2 = vdupq_n_u8(0u), L3 = vdupq_n_u8(0u);
    uint8x16_t H0 = vdupq_n_u8(0u), H1 = vdupq_n_u8(0u), H2 = vdupq_n_u8(0u), H3 = vdupq_n_u8(0u);
    arm64_gf64_mac_pkt_pmull_vec(L0, L1, L2, L3, H0, H1, H2, H3, src, p.a.k, p.b.k, p.s.k);
    arm64_finish_gf64_64b_pmull(dst, L0, L1, L2, L3, H0, H1, H2, H3, accumulate);
}

static CHEETAH_NOINLINE void arm64_tiny_dot_gf64_64b(uint8_t* dst,
                                                     const uint8_t* const* srcs,
                                                     const uint64_t* coeffs,
                                                     uint32_t cnt,
                                                     bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        arm64_tiny_scale_gf64_64b(dst, srcs[0], coeffs[0], accumulate);
        return;
    }
    // 3-stage 4-accumulator Karatsuba schedule: keeps live Q-registers <= 23/32
    // across baseline ARMv8.0-A NEON and NEON+SHA3 under GCC & Clang -O2/-O3 (0 Q-spills).
    uint8x16_t H0 = vdupq_n_u8(0u), H1 = vdupq_n_u8(0u), H2 = vdupq_n_u8(0u), H3 = vdupq_n_u8(0u);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t c0 = static_cast<uint32_t>(coeffs[i]);
        if (c0 == 0u) continue;
        const uint8x16_t tw_a = arm64_make_tw32_vec_rt(c0);
        const uint8_t* const sp = srcs[i];
        const uint8x16_t a02 = vld1q_u8(sp + 0u);
        const uint8x16_t a13 = vld1q_u8(sp + 16u);
        arm64_gf32_mac8_pmull_vec(H0, H1, H2, H3,
                                  vget_low_u8(a02), vget_low_u8(a13),
                                  vget_high_u8(a02), vget_high_u8(a13), tw_a);
        ARM64_PIN_VEC4(H0, H1, H2, H3);
    }

    uint8x16_t L0 = H0, L1 = H1, L2 = H2, L3 = H3;
    ARM64_PIN_VEC4(L0, L1, L2, L3);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t c1 = static_cast<uint32_t>(coeffs[i] >> 32u);
        if (c1 == 0u) continue;
        const uint8x16_t tw_b = arm64_make_tw32_vec_rt(gf32_mul_gamma_rt(c1));
        const uint8_t* const sp = srcs[i];
        const uint8x16_t b02 = vld1q_u8(sp + 32u);
        const uint8x16_t b13 = vld1q_u8(sp + 48u);
        arm64_gf32_mac8_pmull_vec(L0, L1, L2, L3,
                                  vget_low_u8(b02), vget_low_u8(b13),
                                  vget_high_u8(b02), vget_high_u8(b13), tw_b);
        ARM64_PIN_VEC4(L0, L1, L2, L3);
    }

    uint8x16_t lo0, lo1;
    {
        const uint8x16_t red_lo = vld1q_u8(kNibble.entry[0x1Du].lo);
        const uint8x16_t red_hi = vld1q_u8(kNibble.entry[0x1Du].hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        lo0 = arm64_reduce_pmull_p8(L0, L2, red_lo, red_hi, mask_0f);
        lo1 = arm64_reduce_pmull_p8(L1, L3, red_lo, red_hi, mask_0f);
    }

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint64_t c = coeffs[i];
        const uint32_t cs = static_cast<uint32_t>(c) ^ static_cast<uint32_t>(c >> 32u);
        if (cs == 0u) continue;
        const uint8x16_t tw_s = arm64_make_tw32_vec_rt(cs);
        const uint8_t* const sp = srcs[i];
        const uint8x16_t u02 = veorq_u8(vld1q_u8(sp + 0u), vld1q_u8(sp + 32u));
        const uint8x16_t u13 = veorq_u8(vld1q_u8(sp + 16u), vld1q_u8(sp + 48u));
        arm64_gf32_mac8_pmull_vec(H0, H1, H2, H3,
                                  vget_low_u8(u02), vget_low_u8(u13),
                                  vget_high_u8(u02), vget_high_u8(u13), tw_s);
        ARM64_PIN_VEC4(H0, H1, H2, H3);
    }

    const uint8x16_t red_lo = vld1q_u8(kNibble.entry[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(kNibble.entry[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    uint8x16_t hi0 = arm64_reduce_pmull_p8(H0, H2, red_lo, red_hi, mask_0f);
    uint8x16_t hi1 = arm64_reduce_pmull_p8(H1, H3, red_lo, red_hi, mask_0f);
    if (accumulate) {
        lo0 = veorq_u8(lo0, vld1q_u8(dst + 0u));
        lo1 = veorq_u8(lo1, vld1q_u8(dst + 16u));
        hi0 = veorq_u8(hi0, vld1q_u8(dst + 32u));
        hi1 = veorq_u8(hi1, vld1q_u8(dst + 48u));
    }
    vst1q_u8(dst + 0u, lo0);
    vst1q_u8(dst + 16u, lo1);
    vst1q_u8(dst + 32u, hi0);
    vst1q_u8(dst + 48u, hi1);
}

static CHEETAH_NOINLINE void arm64_tiny_dot_gf64_64b_indexed(uint8_t* dst,
                                                             const uint8_t* const* srcs,
                                                             const uint8_t* z_idx,
                                                             uint32_t cnt,
                                                             bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    uint8x16_t L0 = vdupq_n_u8(0u), L1 = vdupq_n_u8(0u), L2 = vdupq_n_u8(0u), L3 = vdupq_n_u8(0u);
    uint8x16_t H0 = vdupq_n_u8(0u), H1 = vdupq_n_u8(0u), H2 = vdupq_n_u8(0u), H3 = vdupq_n_u8(0u);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const Arm64Tw64Pad& e = kArm64TinyTw.tw64[z_idx[i] & 127u];
        arm64_gf64_mac_pkt_pmull_vec(L0, L1, L2, L3, H0, H1, H2, H3, srcs[i], e.a.k, e.b.k, e.s.k);
    }
    arm64_finish_gf64_64b_pmull(dst, L0, L1, L2, L3, H0, H1, H2, H3, accumulate);
}

// Multi-source GF(2^32) planar dot-product (`dst =[^] sum_{i=0}^{cnt-1} coeffs[i] * srcs[i]`).
// Uses PMULL.P8 deferred reduction across batches of active sources so `dst` is read/written
// ONCE per batch instead of `cnt` times, with subfield specializations (c==1, GF8, GF16, GF32).
struct alignas(16) Arm64Dot32Term {
    uint8_t k[16];
    const uint8_t* sp;
};

static CHEETAH_NOINLINE void arm64_stream_dot_gf32_pmull_batch(
    uint8_t* dst,
    const uint8_t* const* unit_srcs,
    uint32_t n_unit,
    const Arm64Dot32Term* terms8,
    uint32_t n_terms8,
    const Arm64Dot32Term* terms16,
    uint32_t n_terms16,
    const Arm64Dot32Term* terms32,
    uint32_t n_terms32,
    size_t q,
    bool accumulate) noexcept {
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    const uint32_t n_terms_all = n_terms8 + n_terms16 + n_terms32;

    size_t off = 0u;
    for (; off + 16u <= q; off += 16u) {
        uint8x16_t x0, x2, x1, x3;
        if (n_terms_all > 0u) {
            uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
            uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
            uint8x16_t y2_lo = vdupq_n_u8(0u), y2_hi = vdupq_n_u8(0u);
            uint8x16_t y3_lo = vdupq_n_u8(0u), y3_hi = vdupq_n_u8(0u);
            for (uint32_t k = 0u; k < n_terms8; ++k) {
                const uint8_t* const sp = terms8[k].sp + off;
                const uint8x16_t tw_v = vld1q_u8(terms8[k].k);
                const poly8x16_t pc = vreinterpretq_p8_u8(vdupq_laneq_u8(tw_v, 0));
                arm64_pmull16_acc_c8(y0_lo, y0_hi, vld1q_u8(sp), pc);
                arm64_pmull16_acc_c8(y2_lo, y2_hi, vld1q_u8(sp + q), pc);
                arm64_pmull16_acc_c8(y1_lo, y1_hi, vld1q_u8(sp + q2), pc);
                arm64_pmull16_acc_c8(y3_lo, y3_hi, vld1q_u8(sp + q3), pc);
            }
            for (uint32_t k = 0u; k < n_terms16; ++k) {
                const uint8_t* const sp = terms16[k].sp + off;
                const uint8x16_t tw_v = vld1q_u8(terms16[k].k);
                {
                    const uint8x16_t v0 = vld1q_u8(sp);
                    const uint8x16_t v1 = vld1q_u8(sp + q2);
                    uint8x16_t m_lo, m_hi, t_lo, t_hi;
                    arm64_pmull16_lane<0>(v0, tw_v, m_lo, m_hi);
                    arm64_pmull16_lane<1>(v1, tw_v, t_lo, t_hi);
                    y0_lo = arm64_xor3(y0_lo, m_lo, t_lo);
                    y0_hi = arm64_xor3(y0_hi, m_hi, t_hi);
                    arm64_pmull16_lane<2>(veorq_u8(v0, v1), tw_v, t_lo, t_hi);
                    y1_lo = arm64_xor3(y1_lo, m_lo, t_lo);
                    y1_hi = arm64_xor3(y1_hi, m_hi, t_hi);
                }
                ARM64_PIN_VEC4(y0_lo, y0_hi, y1_lo, y1_hi);
                {
                    const uint8x16_t v2 = vld1q_u8(sp + q);
                    const uint8x16_t v3 = vld1q_u8(sp + q3);
                    uint8x16_t m_lo, m_hi, t_lo, t_hi;
                    arm64_pmull16_lane<0>(v2, tw_v, m_lo, m_hi);
                    arm64_pmull16_lane<1>(v3, tw_v, t_lo, t_hi);
                    y2_lo = arm64_xor3(y2_lo, m_lo, t_lo);
                    y2_hi = arm64_xor3(y2_hi, m_hi, t_hi);
                    arm64_pmull16_lane<2>(veorq_u8(v2, v3), tw_v, t_lo, t_hi);
                    y3_lo = arm64_xor3(y3_lo, m_lo, t_lo);
                    y3_hi = arm64_xor3(y3_hi, m_hi, t_hi);
                }
                ARM64_PIN_VEC4(y2_lo, y2_hi, y3_lo, y3_hi);
            }
            for (uint32_t k = 0u; k < n_terms32; ++k) {
                const uint8_t* const sp = terms32[k].sp + off;
                const uint8x16_t tw_v = vld1q_u8(terms32[k].k);
                const uint8x16_t v0 = vld1q_u8(sp);
                const uint8x16_t v2 = vld1q_u8(sp + q);
                const uint8x16_t v1 = vld1q_u8(sp + q2);
                const uint8x16_t v3 = vld1q_u8(sp + q3);
                arm64_gf32_mac16_pmull_vec(y0_lo, y0_hi, y1_lo, y1_hi,
                                           y2_lo, y2_hi, y3_lo, y3_hi,
                                           v0, v1, v2, v3, tw_v);
            }
            const NibblePair* red_p = &kNibble.entry[0x1Du];
            ARM64_PIN_PTR(red_p);
            const uint8x16_t red_lo = vld1q_u8(red_p->lo);
            const uint8x16_t red_hi = vld1q_u8(red_p->hi);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            x0 = arm64_reduce_pmull_p8(y0_lo, y0_hi, red_lo, red_hi, mask_0f);
            x2 = arm64_reduce_pmull_p8(y2_lo, y2_hi, red_lo, red_hi, mask_0f);
            x1 = arm64_reduce_pmull_p8(y1_lo, y1_hi, red_lo, red_hi, mask_0f);
            x3 = arm64_reduce_pmull_p8(y3_lo, y3_hi, red_lo, red_hi, mask_0f);
        } else {
            x0 = vdupq_n_u8(0u);
            x2 = vdupq_n_u8(0u);
            x1 = vdupq_n_u8(0u);
            x3 = vdupq_n_u8(0u);
        }

        if (accumulate) {
            x0 = veorq_u8(x0, vld1q_u8(dst + off));
            x2 = veorq_u8(x2, vld1q_u8(dst + q + off));
            x1 = veorq_u8(x1, vld1q_u8(dst + q2 + off));
            x3 = veorq_u8(x3, vld1q_u8(dst + q3 + off));
        }

        uint32_t u = 0u;
        for (; u + 2u <= n_unit; u += 2u) {
            const uint8_t* const sa = unit_srcs[u] + off;
            const uint8_t* const sb = unit_srcs[u + 1u] + off;
            x0 = arm64_xor3(x0, vld1q_u8(sa), vld1q_u8(sb));
            x2 = arm64_xor3(x2, vld1q_u8(sa + q), vld1q_u8(sb + q));
            x1 = arm64_xor3(x1, vld1q_u8(sa + q2), vld1q_u8(sb + q2));
            x3 = arm64_xor3(x3, vld1q_u8(sa + q3), vld1q_u8(sb + q3));
        }
        if (u < n_unit) {
            const uint8_t* const sa = unit_srcs[u] + off;
            x0 = veorq_u8(x0, vld1q_u8(sa));
            x2 = veorq_u8(x2, vld1q_u8(sa + q));
            x1 = veorq_u8(x1, vld1q_u8(sa + q2));
            x3 = veorq_u8(x3, vld1q_u8(sa + q3));
        }

        vst1q_u8(dst + off, x0);
        vst1q_u8(dst + q + off, x2);
        vst1q_u8(dst + q2 + off, x1);
        vst1q_u8(dst + q3 + off, x3);
    }

    auto accum_scalar_terms = [&](const Arm64Dot32Term* ts, uint32_t nt, size_t pos,
                                  uint8_t& o0, uint8_t& o2, uint8_t& o1, uint8_t& o3) noexcept {
        for (uint32_t k = 0u; k < nt; ++k) {
            const uint8_t* const sp = ts[k].sp + pos;
            const uint8_t* const tk = ts[k].k;
            const uint8_t v0 = sp[0], v2 = sp[q], v1 = sp[q2], v3 = sp[q3];
            const uint8_t m0 = gf8_mul_rt(v0, tk[0]);
            const uint8_t p0 = static_cast<uint8_t>(m0 ^ gf8_mul_rt(v1, tk[1]));
            const uint8_t p1 = static_cast<uint8_t>(m0 ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tk[2]));
            const uint8_t m1 = gf8_mul_rt(v2, tk[3]);
            const uint8_t q0 = static_cast<uint8_t>(m1 ^ gf8_mul_rt(v3, tk[4]));
            const uint8_t q1 = static_cast<uint8_t>(m1 ^ gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tk[5]));
            const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2);
            const uint8_t u1 = static_cast<uint8_t>(v1 ^ v3);
            const uint8_t m2 = gf8_mul_rt(u0, tk[6]);
            const uint8_t r0 = static_cast<uint8_t>(m2 ^ gf8_mul_rt(u1, tk[7]));
            const uint8_t r1 = static_cast<uint8_t>(m2 ^ gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tk[8]));
            o0 ^= static_cast<uint8_t>(p0 ^ q0);
            o2 ^= static_cast<uint8_t>(p0 ^ r0);
            o1 ^= static_cast<uint8_t>(p1 ^ q1);
            o3 ^= static_cast<uint8_t>(p1 ^ r1);
        }
    };

    for (; off < q; ++off) {
        uint8_t o0 = accumulate ? dst[off] : 0u;
        uint8_t o2 = accumulate ? dst[q + off] : 0u;
        uint8_t o1 = accumulate ? dst[q2 + off] : 0u;
        uint8_t o3 = accumulate ? dst[q3 + off] : 0u;
        for (uint32_t u = 0u; u < n_unit; ++u) {
            const uint8_t* const sa = unit_srcs[u] + off;
            o0 ^= sa[0];
            o2 ^= sa[q];
            o1 ^= sa[q2];
            o3 ^= sa[q3];
        }
        accum_scalar_terms(terms8, n_terms8, off, o0, o2, o1, o3);
        accum_scalar_terms(terms16, n_terms16, off, o0, o2, o1, o3);
        accum_scalar_terms(terms32, n_terms32, off, o0, o2, o1, o3);
        dst[off] = o0;
        dst[q + off] = o2;
        dst[q2 + off] = o1;
        dst[q3 + off] = o3;
    }
}

#undef ARM64_PIN_VEC4
#undef ARM64_PIN_PTR

static inline void arm64_stream_dot_gf32_1dst(uint8_t* dst,
                                              const uint8_t* const* srcs,
                                              const uint32_t* coeffs,
                                              uint32_t cnt,
                                              size_t coded_bytes,
                                              bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }
    const size_t q = coded_bytes >> 2u;
    if (cnt == 1u) {
        vec_mul_gf32_c32_slab<Arm64NibbleOps>(dst, srcs[0], q, q, coeffs[0], accumulate);
        return;
    }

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
                vec_mul_gf32_c32_slab<Arm64NibbleOps>(dst, dst, q, q, dst_c, false);
            }
            accumulate = true;
        }
    }

    static constexpr uint32_t kBatch = 32u;
    bool acc_cur = accumulate;
    bool any_written = false;
    for (uint32_t i0 = 0u, end = 0u; i0 < cnt; i0 = end) {
        end = (cnt - i0 > kBatch) ? (i0 + kBatch) : cnt;
        const uint8_t* unit_srcs[kBatch];
        Arm64Dot32Term terms8[kBatch];
        Arm64Dot32Term terms16[kBatch];
        Arm64Dot32Term terms32[kBatch];
        uint32_t n_unit = 0u;
        uint32_t n_terms8 = 0u;
        uint32_t n_terms16 = 0u;
        uint32_t n_terms32 = 0u;
        uint32_t single_c = 0u;
        const uint8_t* single_sp = nullptr;
        for (uint32_t i = i0; i < end; ++i) {
            const uint32_t c = coeffs[i];
            if (c == 0u || srcs[i] == dst) continue;
            single_c = c;
            single_sp = srcs[i];
            if (c == 1u) {
                unit_srcs[n_unit++] = srcs[i];
            } else {
                const Tw32Entry e = make_tw32_rt(c);
                Arm64Dot32Term* tp = nullptr;
                if ((c >> 8u) == 0u) {
                    tp = &terms8[n_terms8++];
                } else if ((c >> 16u) == 0u) {
                    tp = &terms16[n_terms16++];
                } else {
                    tp = &terms32[n_terms32++];
                }
                std::memset(tp->k, 0, 16u);
                for (uint32_t m = 0u; m < 9u; ++m) tp->k[m] = e.k[m];
                tp->sp = srcs[i];
            }
        }
        const uint32_t n_active = n_unit + n_terms8 + n_terms16 + n_terms32;
        if (n_active == 0u) continue;
        if (n_active == 1u && i0 == 0u && end == cnt) {
            vec_mul_gf32_c32_slab<Arm64NibbleOps>(dst, single_sp, q, q, single_c, acc_cur);
            return;
        }
        arm64_stream_dot_gf32_pmull_batch(dst, unit_srcs, n_unit,
                                          terms8, n_terms8,
                                          terms16, n_terms16,
                                          terms32, n_terms32,
                                          q, acc_cur);
        acc_cur = true;
        any_written = true;
    }
    if (!any_written && !accumulate) {
        std::memset(dst, 0, coded_bytes);
    }
}
