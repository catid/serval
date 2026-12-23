// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Shared internal-linkage ARM64 ASIMD (ARMv8.0-A baseline & ARMv8.0-A +sha3)
// implementation for all 19 Serval v2_stream compute leaves.
//
// Key ARM64 / Neoverse-V2 optimizations:
//   - FEAT_SHA3 (`veor3q_u8` 3-way XOR) fusion across all nibble-LUT & PMULL leaves
//     when compiled in the runtime-dispatched `+sha3` leaf TU.
//   - Native 16-byte `vmull_p8` + `vmull_high_p8` delayed mod-0x11D reduction across
//     GF(2^16) (`stream_dot_gf16_1dst`, `stream_m2_eval_cache*`, `stream_m2_rebuild_chunk`)
//     with 1 reduction per destination plane instead of per source, 0 Q-register stack spills!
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

    static SERVAL_FORCE_INLINE Lut load_lut(const uint8_t* lo, const uint8_t* hi) noexcept {
        return Lut{vld1q_u8(lo), vld1q_u8(hi)};
    }
    static SERVAL_FORCE_INLINE Lut load_lut_streamed(const uint8_t* lo, const uint8_t* hi) noexcept {
        return load_lut(lo, hi);
    }
    static SERVAL_FORCE_INLINE Lut load_lut_lanes(const uint8_t* const lo_p[1],
                                                   const uint8_t* const hi_p[1]) noexcept {
        return load_lut(lo_p[0], hi_p[0]);
    }
    static SERVAL_FORCE_INLINE Vec loadu(const uint8_t* p) noexcept { return vld1q_u8(p); }
    static SERVAL_FORCE_INLINE void storeu(uint8_t* p, Vec v) noexcept { vst1q_u8(p, v); }
    static SERVAL_FORCE_INLINE Vec zero() noexcept { return vdupq_n_u8(0u); }
    static SERVAL_FORCE_INLINE Vec vxor(Vec a, Vec b) noexcept { return veorq_u8(a, b); }
    static SERVAL_FORCE_INLINE Vec vxor3(Vec a, Vec b, Vec c) noexcept {
#if defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3)
        return veor3q_u8(a, b, c);
#else
        return veorq_u8(veorq_u8(a, b), c);
#endif
    }
    static SERVAL_FORCE_INLINE Split split(Vec x) noexcept {
        const Vec m0f = vdupq_n_u8(0x0Fu);
        return Split{vandq_u8(x, m0f), vshrq_n_u8(x, 4)};
    }
    static SERVAL_FORCE_INLINE Split split_xor(const Split& a, const Split& b) noexcept {
        return Split{veorq_u8(a.lo, b.lo), veorq_u8(a.hi, b.hi)};
    }
    static SERVAL_FORCE_INLINE Vec mul_split(const Split& s, const Lut& l) noexcept {
        return veorq_u8(vqtbl1q_u8(l.lo, s.lo), vqtbl1q_u8(l.hi, s.hi));
    }
    static SERVAL_FORCE_INLINE Vec madd_split(Vec acc, const Split& s, const Lut& l) noexcept {
#if defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3)
        return veor3q_u8(acc, vqtbl1q_u8(l.lo, s.lo), vqtbl1q_u8(l.hi, s.hi));
#else
        return veorq_u8(acc, mul_split(s, l));
#endif
    }
    static SERVAL_FORCE_INLINE void madd_split_both(Vec& a0, Vec& a1, const Split& s, const Lut& l) noexcept {
        const Vec m = mul_split(s, l);
        a0 = veorq_u8(a0, m);
        a1 = veorq_u8(a1, m);
    }
    static SERVAL_FORCE_INLINE void prefetch_r(const uint8_t* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(p, 0, 3);
#else
        (void)p;
#endif
    }

    static SERVAL_FORCE_INLINE Vec load_pkt_lanes16(const uint8_t* const* srcs, uint32_t, size_t off) noexcept {
        return vld1q_u8(srcs[0] + off);
    }
    static SERVAL_FORCE_INLINE Vec load_pkt_lanes8(const uint8_t* const* srcs, uint32_t, size_t off) noexcept {
        return vcombine_u8(vld1_u8(srcs[0] + off), vdup_n_u8(0u));
    }
    static SERVAL_FORCE_INLINE Vec16 hsum_lanes16(Vec v) noexcept { return v; }
    static SERVAL_FORCE_INLINE Vec16 loadu16(const uint8_t* p) noexcept { return vld1q_u8(p); }
    static SERVAL_FORCE_INLINE void storeu16(uint8_t* p, Vec16 v) noexcept { vst1q_u8(p, v); }
    static SERVAL_FORCE_INLINE Vec16 pack_lo64(Vec16 a, Vec16 b) noexcept {
        return vcombine_u8(vget_low_u8(a), vget_low_u8(b));
    }
    static SERVAL_FORCE_INLINE Vec16 vxor16(Vec16 a, Vec16 b) noexcept { return veorq_u8(a, b); }
};

#include "internal/v2_stream/v2_stream_nibble_impl.hpp"

// ============================================================================
// ARM64 PMULL.P8 (Mandatory ARMv8.0-A ASIMD) Deferred-Reduction Fastpaths
// ============================================================================

struct alignas(16) Arm64Tw32Pad {
    uint8_t k[16]{};
};


struct Arm64TinyTwTables {
    Arm64Tw32Pad tw32[128]{};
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
    }
    return t;
}

static constexpr Arm64TinyTwTables kArm64TinyTw = make_arm64_tiny_tw_ce();

static SERVAL_FORCE_INLINE uint8x16_t arm64_make_tw32_vec_rt(uint32_t w) noexcept {
    const Tw32Entry e = make_tw32_rt(w);
    // Only lanes 0..8 are consumed. Avoid materializing a padded 16-byte
    // stack buffer for the runtime (non-indexed) T32 coefficients.
    uint8x16_t v = vdupq_n_u8(e.k[0]);
    v = vsetq_lane_u8(e.k[1], v, 1);
    v = vsetq_lane_u8(e.k[2], v, 2);
    v = vsetq_lane_u8(e.k[3], v, 3);
    v = vsetq_lane_u8(e.k[4], v, 4);
    v = vsetq_lane_u8(e.k[5], v, 5);
    v = vsetq_lane_u8(e.k[6], v, 6);
    v = vsetq_lane_u8(e.k[7], v, 7);
    return vsetq_lane_u8(e.k[8], v, 8);
}

static SERVAL_FORCE_INLINE uint8x16_t arm64_xor3(uint8x16_t a,
                                                  uint8x16_t b,
                                                  uint8x16_t c) noexcept {
#if defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3)
    return veor3q_u8(a, b, c);
#else
    return veorq_u8(veorq_u8(a, b), c);
#endif
}

static SERVAL_FORCE_INLINE uint8x16_t arm64_reduce_pmull_p8(uint8x16_t acc_lo,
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
static SERVAL_FORCE_INLINE uint8x16_t arm64_pmull8_lane(uint8x8_t x, uint8x16_t tw_v) noexcept {
    const poly8x8_t pc = vreinterpret_p8_u8(vdup_laneq_u8(tw_v, Lane));
    return vreinterpretq_u8_p16(vmull_p8(vreinterpret_p8_u8(x), pc));
}

template <int Lane>
static SERVAL_FORCE_INLINE void arm64_pmull16_lane(uint8x16_t x,
                                                    uint8x16_t tw_v,
                                                    uint8x16_t& out_lo,
                                                    uint8x16_t& out_hi) noexcept {
    const poly8x16_t px = vreinterpretq_p8_u8(x);
    const poly8x16_t pc = vreinterpretq_p8_u8(vdupq_laneq_u8(tw_v, Lane));
    out_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(px), vget_low_p8(pc)));
    out_hi = vreinterpretq_u8_p16(vmull_high_p8(px, pc));
}

static SERVAL_FORCE_INLINE void arm64_pmull16_acc_c8(uint8x16_t& acc_lo,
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
static SERVAL_FORCE_INLINE void arm64_gf32_mac16_pmull_vec(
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

static SERVAL_FORCE_INLINE void arm64_finish_gf32_64b_pmull(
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

static SERVAL_NOINLINE void arm64_tiny_scale_gf32_64b(uint8_t* dst,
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

static SERVAL_NOINLINE void arm64_tiny_dot_gf32_64b(uint8_t* dst,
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

static SERVAL_NOINLINE void arm64_tiny_dot_gf32_64b_indexed(uint8_t* dst,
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
static SERVAL_FORCE_INLINE void arm64_gf32_mac8_pmull_vec(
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







// Multi-source GF(2^32) planar dot-product (`dst =[^] sum_{i=0}^{cnt-1} coeffs[i] * srcs[i]`).
// Uses PMULL.P8 deferred reduction across batches of active sources so `dst` is read/written
// ONCE per batch instead of `cnt` times, with subfield specializations (c==1, GF8, GF16, GF32).
struct alignas(16) Arm64Dot32Term {
    uint8_t k[16];
    const uint8_t* sp;
};

static SERVAL_NOINLINE void arm64_stream_dot_gf32_pmull_batch(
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
    size_t q_len,
    bool accumulate) noexcept {
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    const uint32_t n_terms_all = n_terms8 + n_terms16 + n_terms32;

    size_t off = 0u;
    for (; off + 16u <= q_len; off += 16u) {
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

    for (; off < q_len; ++off) {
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

static SERVAL_NOINLINE void arm64_stream_uep_gf8_to_gf32_dot_1dst(
    uint8_t* dst,
    const uint8_t* const* srcs,
    const uint16_t* src_qsimd8,
    const uint32_t* coeffs,
    uint32_t cnt,
    size_t dst_plane_stride,
    size_t dst_qwire,
    bool accumulate) noexcept {
    if (dst_qwire == 0u) return;
    const size_t ps = dst_plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, dst_qwire);
            std::memset(dst + ps, 0, dst_qwire);
            std::memset(dst + ps2, 0, dst_qwire);
            std::memset(dst + ps3, 0, dst_qwire);
        }
        return;
    }

    uint16_t qs_or_all = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) qs_or_all |= src_qsimd8[i];
    if (SERVAL_UNLIKELY((qs_or_all & 63u) != 0u)) {
        ::serval::v2::stream::stream_uep_gf8_to_gf32_dot_1dst_scalar(
            dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
        return;
    }

    struct alignas(16) Arm64PromTerm {
        uint8_t k[16];
        const uint8_t* sp;
        uint16_t qs;
    };

    static constexpr uint32_t kBatch = 32u;
    for (uint32_t base = 0u; base < cnt; base += kBatch) {
        const uint32_t n = (cnt - base > kBatch) ? kBatch : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        Arm64PromTerm terms[kBatch];
        uint32_t n_terms = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = coeffs[base + i];
            if (c == 0u) continue;
            const Tw32Entry e = make_tw32_rt(c);
            Arm64PromTerm& t = terms[n_terms++];
            std::memset(t.k, 0, 16u);
            for (uint32_t m = 0u; m < 9u; ++m) t.k[m] = e.k[m];
            t.sp = srcs[base + i];
            t.qs = src_qsimd8[base + i];
        }
        if (n_terms == 0u) {
            if (!acc_chunk) {
                std::memset(dst, 0, dst_qwire);
                std::memset(dst + ps, 0, dst_qwire);
                std::memset(dst + ps2, 0, dst_qwire);
                std::memset(dst + ps3, 0, dst_qwire);
            }
            continue;
        }

        for (size_t p_off = 0u; p_off < dst_qwire; p_off += 16u) {
            const bool full_out = (p_off + 16u <= dst_qwire);
            const size_t rem_q = full_out ? 16u : (dst_qwire - p_off);
            const size_t s_off = p_off << 2u;

            uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
            uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
            uint8x16_t y2_lo = vdupq_n_u8(0u), y2_hi = vdupq_n_u8(0u);
            uint8x16_t y3_lo = vdupq_n_u8(0u), y3_hi = vdupq_n_u8(0u);
            bool any_hit = false;

            for (uint32_t k = 0u; k < n_terms; ++k) {
                const size_t qs_k = terms[k].qs;
                if (qs_k <= s_off) continue;
                any_hit = true;
                const uint8_t* const sp = terms[k].sp + s_off;
                const uint8x16_t a = vld1q_u8(sp + 0u);
                const uint8x16_t b = vld1q_u8(sp + 16u);
                const uint8x16_t c_v = vld1q_u8(sp + 32u);
                const uint8x16_t d = vld1q_u8(sp + 48u);
                const uint8x16_t ev01 = vuzp1q_u8(a, b);
                const uint8x16_t od01 = vuzp2q_u8(a, b);
                const uint8x16_t ev23 = vuzp1q_u8(c_v, d);
                const uint8x16_t od23 = vuzp2q_u8(c_v, d);
                const uint8x16_t v0 = vuzp1q_u8(ev01, ev23);
                const uint8x16_t v2 = vuzp1q_u8(od01, od23);
                const uint8x16_t v1 = vuzp2q_u8(ev01, ev23);
                const uint8x16_t v3 = vuzp2q_u8(od01, od23);
                const uint8x16_t tw_v = vld1q_u8(terms[k].k);
                if ((terms[k].k[3] | terms[k].k[4] | terms[k].k[5]) == 0u) {
                    {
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
                } else {
                    arm64_gf32_mac16_pmull_vec(y0_lo, y0_hi, y1_lo, y1_hi,
                                               y2_lo, y2_hi, y3_lo, y3_hi,
                                               v0, v1, v2, v3, tw_v);
                }
            }

            uint8x16_t x0, x2, x1, x3;
            if (any_hit) {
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

            if (full_out) {
                if (acc_chunk) {
                    x0 = veorq_u8(x0, vld1q_u8(dst + p_off));
                    x2 = veorq_u8(x2, vld1q_u8(dst + ps + p_off));
                    x1 = veorq_u8(x1, vld1q_u8(dst + ps2 + p_off));
                    x3 = veorq_u8(x3, vld1q_u8(dst + ps3 + p_off));
                }
                vst1q_u8(dst + p_off, x0);
                vst1q_u8(dst + ps + p_off, x2);
                vst1q_u8(dst + ps2 + p_off, x1);
                vst1q_u8(dst + ps3 + p_off, x3);
            } else {
                alignas(16) uint8_t td[64];
                vst1q_u8(td + 0u, x0);
                vst1q_u8(td + 16u, x2);
                vst1q_u8(td + 32u, x1);
                vst1q_u8(td + 48u, x3);
                if (acc_chunk) {
                    for (size_t j = 0u; j < rem_q; ++j) {
                        dst[p_off + j] ^= td[0u + j];
                        dst[ps + p_off + j] ^= td[16u + j];
                        dst[ps2 + p_off + j] ^= td[32u + j];
                        dst[ps3 + p_off + j] ^= td[48u + j];
                    }
                } else {
                    std::memcpy(dst + p_off, td + 0u, rem_q);
                    std::memcpy(dst + ps + p_off, td + 16u, rem_q);
                    std::memcpy(dst + ps2 + p_off, td + 32u, rem_q);
                    std::memcpy(dst + ps3 + p_off, td + 48u, rem_q);
                }
            }
        }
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
                                          q, q, acc_cur);
        acc_cur = true;
        any_written = true;
    }
    if (!any_written && !accumulate) {
        std::memset(dst, 0, coded_bytes);
    }
}

static inline void arm64_stream_uep_dot_gf32_1dst(uint8_t* dst,
                                                  const uint8_t* const* srcs,
                                                  const uint32_t* coeffs,
                                                  uint32_t cnt,
                                                  size_t plane_stride,
                                                  size_t q_simd,
                                                  bool accumulate) noexcept {
    if (q_simd == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) {
            for (uint32_t p = 0u; p < 4u; ++p) std::memset(dst + p * plane_stride, 0, q_simd);
        }
        return;
    }
    if (cnt == 1u) {
        vec_mul_gf32_c32_slab<Arm64NibbleOps>(dst, srcs[0], plane_stride, q_simd, coeffs[0], accumulate);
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
                vec_mul_gf32_c32_slab<Arm64NibbleOps>(dst, dst, plane_stride, q_simd, dst_c, false);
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
        uint32_t n_unit = 0u, n_terms8 = 0u, n_terms16 = 0u, n_terms32 = 0u;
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
                Arm64Dot32Term* tp = ((c >> 8u) == 0u)
                                         ? &terms8[n_terms8++]
                                         : (((c >> 16u) == 0u) ? &terms16[n_terms16++] : &terms32[n_terms32++]);
                std::memset(tp->k, 0, 16u);
                for (uint32_t m = 0u; m < 9u; ++m) tp->k[m] = e.k[m];
                tp->sp = srcs[i];
            }
        }
        const uint32_t n_active = n_unit + n_terms8 + n_terms16 + n_terms32;
        if (n_active == 0u) continue;
        if (n_active == 1u && i0 == 0u && end == cnt) {
            vec_mul_gf32_c32_slab<Arm64NibbleOps>(dst, single_sp, plane_stride, q_simd, single_c, acc_cur);
            return;
        }
        arm64_stream_dot_gf32_pmull_batch(dst, unit_srcs, n_unit,
                                          terms8, n_terms8,
                                          terms16, n_terms16,
                                          terms32, n_terms32,
                                          plane_stride, q_simd, acc_cur);
        acc_cur = true;
        any_written = true;
    }
    if (!any_written && !accumulate) {
        for (uint32_t p = 0u; p < 4u; ++p) std::memset(dst + p * plane_stride, 0, q_simd);
    }
}

// Three coefficient lanes suffice for GF16. Keep each term, including
// its source pointer, in 16 bytes on AArch64.
struct Arm64Dot16Term {
    uint8_t k[8];
    const uint8_t* sp;
};

static SERVAL_NOINLINE void arm64_stream_dot_gf16_pmull_batch(
    uint8_t* dst,
    const uint8_t* const* unit_srcs,
    uint32_t n_unit,
    const Arm64Dot16Term* terms8,
    uint32_t n_terms8,
    const Arm64Dot16Term* terms16,
    uint32_t n_terms16,
    size_t half,
    bool accumulate) noexcept {
    const uint32_t n_terms_all = n_terms8 + n_terms16;
    size_t off = 0u;
    for (; off + 16u <= half; off += 16u) {
        uint8x16_t x0, x1;
        if (n_terms_all > 0u) {
            uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
            uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
            for (uint32_t k = 0u; k < n_terms8; ++k) {
                const uint8_t* const sp = terms8[k].sp + off;
                const poly8x16_t pc = vreinterpretq_p8_u8(vdupq_n_u8(terms8[k].k[0]));
                arm64_pmull16_acc_c8(y0_lo, y0_hi, vld1q_u8(sp), pc);
                arm64_pmull16_acc_c8(y1_lo, y1_hi, vld1q_u8(sp + half), pc);
            }
            for (uint32_t k = 0u; k < n_terms16; ++k) {
                const uint8_t* const sp = terms16[k].sp + off;
                const uint8x16_t tw_v = vcombine_u8(vld1_u8(terms16[k].k), vdup_n_u8(0u));
                const uint8x16_t v0 = vld1q_u8(sp);
                const uint8x16_t v1 = vld1q_u8(sp + half);
                uint8x16_t m_lo, m_hi, t_lo, t_hi;
                arm64_pmull16_lane<0>(v0, tw_v, m_lo, m_hi);
                arm64_pmull16_lane<1>(v1, tw_v, t_lo, t_hi);
                y0_lo = arm64_xor3(y0_lo, m_lo, t_lo);
                y0_hi = arm64_xor3(y0_hi, m_hi, t_hi);
                arm64_pmull16_lane<2>(veorq_u8(v0, v1), tw_v, t_lo, t_hi);
                y1_lo = arm64_xor3(y1_lo, m_lo, t_lo);
                y1_hi = arm64_xor3(y1_hi, m_hi, t_hi);
            }
            const NibblePair* red_p = &kNibble.entry[0x1Du];
#if defined(__GNUC__) || defined(__clang__)
            asm("" : "+r"(red_p));
#endif
            const uint8x16_t red_lo = vld1q_u8(red_p->lo);
            const uint8x16_t red_hi = vld1q_u8(red_p->hi);
            const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
            x0 = arm64_reduce_pmull_p8(y0_lo, y0_hi, red_lo, red_hi, mask_0f);
            x1 = arm64_reduce_pmull_p8(y1_lo, y1_hi, red_lo, red_hi, mask_0f);
        } else {
            x0 = vdupq_n_u8(0u);
            x1 = vdupq_n_u8(0u);
        }
        if (accumulate) {
            x0 = veorq_u8(x0, vld1q_u8(dst + off));
            x1 = veorq_u8(x1, vld1q_u8(dst + half + off));
        }
        for (uint32_t u = 0u; u < n_unit; ++u) {
            const uint8_t* const sa = unit_srcs[u] + off;
            x0 = veorq_u8(x0, vld1q_u8(sa));
            x1 = veorq_u8(x1, vld1q_u8(sa + half));
        }
        vst1q_u8(dst + off, x0);
        vst1q_u8(dst + half + off, x1);
    }
    for (; off < half; ++off) {
        uint8_t o0 = accumulate ? dst[off] : 0u;
        uint8_t o1 = accumulate ? dst[half + off] : 0u;
        for (uint32_t u = 0u; u < n_unit; ++u) {
            const uint8_t* const sa = unit_srcs[u] + off;
            o0 ^= sa[0];
            o1 ^= sa[half];
        }
        for (uint32_t k = 0u; k < n_terms8; ++k) {
            const uint8_t c8 = terms8[k].k[0];
            const uint8_t* const sa = terms8[k].sp + off;
            o0 ^= gf8_mul_rt(sa[0], c8);
            o1 ^= gf8_mul_rt(sa[half], c8);
        }
        for (uint32_t k = 0u; k < n_terms16; ++k) {
            const uint8_t* const kk = terms16[k].k;
            const uint8_t* const sa = terms16[k].sp + off;
            const uint8_t v0 = sa[0], v1 = sa[half];
            const uint8_t m = gf8_mul_rt(v0, kk[0]);
            o0 ^= static_cast<uint8_t>(m ^ gf8_mul_rt(v1, kk[1]));
            o1 ^= static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), kk[2]));
        }
        dst[off] = o0;
        dst[half + off] = o1;
    }
}

static inline void arm64_stream_dot_gf16_1dst(uint8_t* dst,
                                              const uint8_t* const* srcs,
                                              const uint16_t* coeffs,
                                              uint32_t cnt,
                                              size_t coded_bytes,
                                              bool accumulate) noexcept {
    if (coded_bytes < 32u || (coded_bytes & 1u) != 0u || cnt <= 1u) {
        impl_stream_dot_gf16_1dst<Arm64NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
        return;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            impl_stream_dot_gf16_1dst<Arm64NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
            return;
        }
    }
    const size_t half = coded_bytes >> 1u;
    static constexpr uint32_t kBatch = 32u;
    bool acc_cur = accumulate;
    bool any_written = false;
    for (uint32_t i0 = 0u, end = 0u; i0 < cnt; i0 = end) {
        end = (cnt - i0 > kBatch) ? (i0 + kBatch) : cnt;
        const uint8_t* unit_srcs[kBatch];
        Arm64Dot16Term terms8[kBatch];
        Arm64Dot16Term terms16[kBatch];
        uint32_t n_unit = 0u, n_terms8 = 0u, n_terms16 = 0u;
        for (uint32_t i = i0; i < end; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            if (c == 1u) {
                unit_srcs[n_unit++] = srcs[i];
            } else if ((c >> 8u) == 0u) {
                Arm64Dot16Term& tp = terms8[n_terms8++];
                tp.k[0] = static_cast<uint8_t>(c);
                tp.sp = srcs[i];
            } else {
                Arm64Dot16Term& tp = terms16[n_terms16++];
                const uint8_t lo = static_cast<uint8_t>(c);
                const uint8_t hi = static_cast<uint8_t>(c >> 8u);
                tp.k[0] = lo;
                tp.k[1] = kNibble.a20[hi];
                tp.k[2] = static_cast<uint8_t>(lo ^ hi);
                std::memset(tp.k + 3, 0, sizeof(tp.k) - 3u);
                tp.sp = srcs[i];
            }
        }
        if (n_unit + n_terms8 + n_terms16 == 0u) continue;
        arm64_stream_dot_gf16_pmull_batch(dst, unit_srcs, n_unit, terms8, n_terms8, terms16, n_terms16, half, acc_cur);
        acc_cur = true;
        any_written = true;
    }
    if (!any_written && !accumulate) {
        std::memset(dst, 0, coded_bytes);
    }
}
