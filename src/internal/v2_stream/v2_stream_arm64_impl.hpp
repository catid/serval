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
static SERVAL_FORCE_INLINE Vec16 hsum_lanes16(Vec v) noexcept { return v; }
    static SERVAL_FORCE_INLINE Vec16 loadu16(const uint8_t* p) noexcept { return vld1q_u8(p); }
    static SERVAL_FORCE_INLINE void storeu16(uint8_t* p, Vec16 v) noexcept { vst1q_u8(p, v); }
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


static SERVAL_NOINLINE void arm64_stream_dot_gf8_pmull_batch(
    uint8_t* dst,
    const uint8_t* const* unit_srcs,
    uint32_t n_unit,
    const uint8_t* const* mul_srcs,
    const uint8_t* mul_cs,
    uint32_t n_mul,
    size_t coded_bytes,
    bool accumulate) noexcept {
    size_t off = 0u;
    for (; off + 32u <= coded_bytes; off += 32u) {
        uint8x16_t x0, x1;
        if (n_mul > 0u) {
            uint8x16_t y0_lo = vdupq_n_u8(0u), y0_hi = vdupq_n_u8(0u);
            uint8x16_t y1_lo = vdupq_n_u8(0u), y1_hi = vdupq_n_u8(0u);
            for (uint32_t m = 0u; m < n_mul; ++m) {
                const uint8_t* const sp = mul_srcs[m] + off;
                const poly8x16_t pc = vreinterpretq_p8_u8(vdupq_n_u8(mul_cs[m]));
                arm64_pmull16_acc_c8(y0_lo, y0_hi, vld1q_u8(sp), pc);
                arm64_pmull16_acc_c8(y1_lo, y1_hi, vld1q_u8(sp + 16u), pc);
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
            x1 = veorq_u8(x1, vld1q_u8(dst + off + 16u));
        }
        for (uint32_t u = 0u; u < n_unit; ++u) {
            const uint8_t* const sa = unit_srcs[u] + off;
            x0 = veorq_u8(x0, vld1q_u8(sa));
            x1 = veorq_u8(x1, vld1q_u8(sa + 16u));
        }
        vst1q_u8(dst + off, x0);
        vst1q_u8(dst + off + 16u, x1);
    }
    for (; off < coded_bytes; ++off) {
        uint8_t acc = accumulate ? dst[off] : 0u;
        for (uint32_t u = 0u; u < n_unit; ++u) acc ^= unit_srcs[u][off];
        for (uint32_t m = 0u; m < n_mul; ++m) acc ^= gf8_mul_rt(mul_srcs[m][off], mul_cs[m]);
        dst[off] = acc;
    }
}

static inline void arm64_stream_dot_gf8_1dst(uint8_t* dst,
                                             const uint8_t* const* srcs,
                                             const uint8_t* coeffs,
                                             uint32_t cnt,
                                             size_t coded_bytes,
                                             bool accumulate) noexcept {
    if (coded_bytes < 32u || cnt <= 1u) {
        impl_stream_dot_gf8_1dst<Arm64NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
        return;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            impl_stream_dot_gf8_1dst<Arm64NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
            return;
        }
    }
    static constexpr uint32_t kBatch = 64u;
    bool acc_cur = accumulate;
    bool any_written = false;
    for (uint32_t i0 = 0u; i0 < cnt; i0 += kBatch) {
        const uint32_t end = (cnt - i0 > kBatch) ? (i0 + kBatch) : cnt;
        const uint8_t* unit_srcs[kBatch];
        const uint8_t* mul_srcs[kBatch];
        uint8_t mul_cs[kBatch];
        uint32_t n_unit = 0u, n_mul = 0u;
        for (uint32_t i = i0; i < end; ++i) {
            const uint8_t c = coeffs[i];
            if (c == 0u) continue;
            if (c == 1u) unit_srcs[n_unit++] = srcs[i];
            else { mul_srcs[n_mul] = srcs[i]; mul_cs[n_mul] = c; ++n_mul; }
        }
        if (n_unit + n_mul == 0u) continue;
        arm64_stream_dot_gf8_pmull_batch(dst, unit_srcs, n_unit, mul_srcs, mul_cs, n_mul, coded_bytes, acc_cur);
        acc_cur = true;
        any_written = true;
    }
    if (!any_written && !accumulate) {
        std::memset(dst, 0, coded_bytes);
    }
}

static inline void arm64_stream_v3_patch_cache_batch(uint8_t* crt_base,
                                                     uint8_t* mom_base,
                                                     const uint8_t* const* srcs,
                                                     const uint16_t* slot0s,
                                                     const uint16_t* slot1s,
                                                     const uint16_t* slot2s,
                                                     const uint16_t* ypows4_flat,
                                                     uint32_t cnt,
                                                     size_t coded_bytes) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    const bool any_crt = (crt_base != nullptr) && (slot0s != nullptr || slot1s != nullptr || slot2s != nullptr);
    auto ptr_of = [&](const uint16_t* sl, uint32_t idx) noexcept -> uint8_t* {
        return (sl != nullptr && sl[idx] != 0xFFFFu) ? (crt_base + static_cast<size_t>(sl[idx]) * coded_bytes) : nullptr;
    };
    for (uint32_t i = 0u; any_crt && i < cnt; ) {
        if (i + 2u < cnt) Arm64NibbleOps::prefetch_r(srcs[i + 2u]);
        uint8_t* const b0a = ptr_of(slot0s, i);
        uint8_t* const b1a = ptr_of(slot1s, i);
        uint8_t* const b2a = ptr_of(slot2s, i);
        if (i + 1u < cnt) {
            uint8_t* const b0b = ptr_of(slot0s, i + 1u);
            uint8_t* const b1b = ptr_of(slot1s, i + 1u);
            uint8_t* const b2b = ptr_of(slot2s, i + 1u);
            if ((b0a != nullptr && b0a == b0b) || (b1a != nullptr && b1a == b1b) || (b2a != nullptr && b2a == b2b)) {
                const uint8_t* const sa = srcs[i];
                const uint8_t* const sb = srcs[i + 1u];
                size_t off = 0u;
                for (; off + 16u <= coded_bytes; off += 16u) {
                    const uint8x16_t va = vld1q_u8(sa + off);
                    const uint8x16_t vb = vld1q_u8(sb + off);
                    const uint8x16_t vx = veorq_u8(va, vb);
                    if (b0a != nullptr && b0a == b0b) vst1q_u8(b0a + off, veorq_u8(vld1q_u8(b0a + off), vx));
                    else {
                        if (b0a) vst1q_u8(b0a + off, veorq_u8(vld1q_u8(b0a + off), va));
                        if (b0b) vst1q_u8(b0b + off, veorq_u8(vld1q_u8(b0b + off), vb));
                    }
                    if (b1a != nullptr && b1a == b1b) vst1q_u8(b1a + off, veorq_u8(vld1q_u8(b1a + off), vx));
                    else {
                        if (b1a) vst1q_u8(b1a + off, veorq_u8(vld1q_u8(b1a + off), va));
                        if (b1b) vst1q_u8(b1b + off, veorq_u8(vld1q_u8(b1b + off), vb));
                    }
                    if (b2a != nullptr && b2a == b2b) vst1q_u8(b2a + off, veorq_u8(vld1q_u8(b2a + off), vx));
                    else {
                        if (b2a) vst1q_u8(b2a + off, veorq_u8(vld1q_u8(b2a + off), va));
                        if (b2b) vst1q_u8(b2b + off, veorq_u8(vld1q_u8(b2b + off), vb));
                    }
                }
                for (; off < coded_bytes; ++off) {
                    const uint8_t va = sa[off], vb = sb[off], vx = static_cast<uint8_t>(va ^ vb);
                    if (b0a != nullptr && b0a == b0b) b0a[off] ^= vx; else { if (b0a) b0a[off] ^= va; if (b0b) b0b[off] ^= vb; }
                    if (b1a != nullptr && b1a == b1b) b1a[off] ^= vx; else { if (b1a) b1a[off] ^= va; if (b1b) b1b[off] ^= vb; }
                    if (b2a != nullptr && b2a == b2b) b2a[off] ^= vx; else { if (b2a) b2a[off] ^= va; if (b2b) b2b[off] ^= vb; }
                }
                i += 2u;
                continue;
            }
        }
        const uint8_t* const sp = srcs[i];
        if (b0a != nullptr) vec_xor_range<Arm64NibbleOps>(b0a, sp, coded_bytes);
        if (b1a != nullptr) vec_xor_range<Arm64NibbleOps>(b1a, sp, coded_bytes);
        if (b2a != nullptr) vec_xor_range<Arm64NibbleOps>(b2a, sp, coded_bytes);
        ++i;
    }
    if (mom_base == nullptr) return;
    static constexpr uint32_t kChunk = 32u;
    for (uint32_t i0 = 0u; i0 < cnt; i0 += kChunk) {
        const uint32_t sub = (cnt - i0 > kChunk) ? kChunk : (cnt - i0);
        uint16_t c_mom[kChunk];
        uint8_t c_mom8[kChunk];
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint16_t hi_or = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (uint32_t k = 0u; k < sub; ++k) {
                const uint16_t yv = ypows4_flat[4u * (i0 + k) + j];
                c_mom[k] = yv;
                c_mom8[k] = static_cast<uint8_t>(yv & 0xFFu);
                hi_or = static_cast<uint16_t>(hi_or | yv);
            }
            if ((hi_or >> 8u) == 0u) {
                arm64_stream_dot_gf8_1dst(mom_base + static_cast<size_t>(j) * coded_bytes,
                                          srcs + i0, c_mom8, sub, coded_bytes, true);
            } else {
                arm64_stream_dot_gf16_1dst(mom_base + static_cast<size_t>(j) * coded_bytes,
                                           srcs + i0, c_mom, sub, coded_bytes, true);
            }
        }
    }
}

static inline void arm64_stream_v3_eval_cache(uint8_t* dst,
                                              const uint8_t* wire_or_null,
                                              uint8_t* crt_base,
                                              const uint8_t* const* crt_ptrs_or_null,
                                              const uint8_t* crt_coeffs,
                                              uint32_t crt_cnt,
                                              uint8_t* mom_base,
                                              const uint16_t* wm16,
                                              const uint8_t* const* patch_srcs,
                                              const uint16_t* patch_s0,
                                              const uint16_t* patch_s1,
                                              const uint16_t* patch_s2,
                                              const uint16_t* patch_yp4,
                                              uint32_t patch_cnt,
                                              size_t coded_bytes,
                                              bool reverse_strips) noexcept {
    if (coded_bytes == 0u) return;
    if (patch_cnt > 0u) {
        arm64_stream_v3_patch_cache_batch(
            crt_base, mom_base, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes);
    }
    const uint8_t* const crt_contig_or_null = crt_base;
    const size_t half = coded_bytes >> 1u;
    if (half < 16u) {
        impl_stream_v3_eval_cache<Arm64NibbleOps>(
            dst, wire_or_null, crt_base, crt_ptrs_or_null,
            crt_coeffs, crt_cnt, mom_base, wm16,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0u, coded_bytes, reverse_strips);
        return;
    }

    const uint8_t* ptr_buf[96];
    const uint8_t* const* c_ptrs = crt_ptrs_or_null;
    if (c_ptrs == nullptr && crt_cnt > 0u) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t i = 0u; i < crt_cnt; ++i) {
            ptr_buf[i] = crt_contig_or_null + static_cast<size_t>(i) * coded_bytes;
        }
        c_ptrs = ptr_buf;
    }

    uint8_t km[12];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint8_t b0 = static_cast<uint8_t>(wm16[j] & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(wm16[j] >> 8u);
        km[3u * j + 0u] = b0;
        km[3u * j + 1u] = kNibble.a20[b1];
        km[3u * j + 2u] = static_cast<uint8_t>(b0 ^ b1);
    }

    auto run_full = [&](size_t off) noexcept {
        uint8x16_t lo_p0 = vdupq_n_u8(0u), lo_p1 = vdupq_n_u8(0u);
        uint8x16_t hi_p0 = vdupq_n_u8(0u), hi_p1 = vdupq_n_u8(0u);

        for (uint32_t j = 0u; j < 4u; ++j) {
            if (wm16[j] == 0u) continue;
            const uint8_t* const mp = mom_base + static_cast<size_t>(j) * coded_bytes;
            const uint8x16_t v0 = vld1q_u8(mp + off);
            const uint8x16_t v1 = vld1q_u8(mp + half + off);
            const uint8x16_t vs = veorq_u8(v0, v1);

            uint8x16_t m_lo = vdupq_n_u8(0u), m_hi = vdupq_n_u8(0u);
            arm64_pmull16_acc_c8(m_lo, m_hi, v0, vreinterpretq_p8_u8(vdupq_n_u8(km[3u * j + 0u])));
            lo_p0 = veorq_u8(lo_p0, m_lo); lo_p1 = veorq_u8(lo_p1, m_hi);
            hi_p0 = veorq_u8(hi_p0, m_lo); hi_p1 = veorq_u8(hi_p1, m_hi);

            arm64_pmull16_acc_c8(lo_p0, lo_p1, v1, vreinterpretq_p8_u8(vdupq_n_u8(km[3u * j + 1u])));
            arm64_pmull16_acc_c8(hi_p0, hi_p1, vs, vreinterpretq_p8_u8(vdupq_n_u8(km[3u * j + 2u])));
        }

        for (uint32_t i = 0u; i < crt_cnt; ++i) {
            const uint8_t c = crt_coeffs[i];
            if (c == 0u) continue;
            const uint8_t* const p0 = c_ptrs[i];
            const poly8x16_t pc = vreinterpretq_p8_u8(vdupq_n_u8(c));
            arm64_pmull16_acc_c8(lo_p0, lo_p1, vld1q_u8(p0 + off), pc);
            arm64_pmull16_acc_c8(hi_p0, hi_p1, vld1q_u8(p0 + half + off), pc);
        }

        const NibblePair* red_p = &kNibble.entry[0x1Du];
#if defined(__GNUC__) || defined(__clang__)
        asm("" : "+r"(red_p));
#endif
        const uint8x16_t red_lo = vld1q_u8(red_p->lo);
        const uint8x16_t red_hi = vld1q_u8(red_p->hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        uint8x16_t r_lo = arm64_reduce_pmull_p8(lo_p0, lo_p1, red_lo, red_hi, mask_0f);
        uint8x16_t r_hi = arm64_reduce_pmull_p8(hi_p0, hi_p1, red_lo, red_hi, mask_0f);
        if (wire_or_null != nullptr) {
            r_lo = veorq_u8(r_lo, vld1q_u8(wire_or_null + off));
            r_hi = veorq_u8(r_hi, vld1q_u8(wire_or_null + half + off));
        }
        vst1q_u8(dst + off, r_lo);
        vst1q_u8(dst + half + off, r_hi);
    };

    const size_t n_full = half >> 4u;
    const size_t tail_off = n_full << 4u;
    auto run_tail = [&]() noexcept {
        if (tail_off >= half) return;
        for (size_t off = tail_off; off < half; ++off) {
            uint8_t alo = (wire_or_null != nullptr) ? wire_or_null[off] : 0u;
            uint8_t ahi = (wire_or_null != nullptr) ? wire_or_null[half + off] : 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (wm16[j] == 0u) continue;
                const uint8_t* const mp = mom_base + static_cast<size_t>(j) * coded_bytes;
                const uint8_t v0 = mp[off], v1 = mp[half + off];
                const uint8_t m = gf8_mul_rt(v0, km[3u * j + 0u]);
                alo ^= static_cast<uint8_t>(m ^ gf8_mul_rt(v1, km[3u * j + 1u]));
                ahi ^= static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), km[3u * j + 2u]));
            }
            for (uint32_t i = 0u; i < crt_cnt; ++i) {
                const uint8_t c = crt_coeffs[i];
                if (c == 0u) continue;
                const uint8_t* const p0 = c_ptrs[i];
                alo ^= gf8_mul_rt(p0[off], c);
                ahi ^= gf8_mul_rt(p0[half + off], c);
            }
            dst[off] = alo;
            dst[half + off] = ahi;
        }
    };

    if (!reverse_strips) {
        for (size_t s = 0u; s < n_full; ++s) run_full(s << 4u);
        run_tail();
    } else {
        run_tail();
        for (size_t s = n_full; s > 0u; --s) run_full((s - 1u) << 4u);
    }
}



static SERVAL_NOINLINE void arm64_stream_uep_xor_1dst(uint8_t* dst,
                                                      const uint8_t* const* srcs,
                                                      uint32_t cnt,
                                                      size_t nbytes,
                                                      bool accumulate) noexcept {
    if (nbytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, nbytes);
        return;
    }
    size_t off = 0u;
    for (; off + 64u <= nbytes; off += 64u) {
        uint8x16_t a0, a1, a2, a3;
        uint32_t i = 0u;
        if (accumulate) {
            a0 = vld1q_u8(dst + off);
            a1 = vld1q_u8(dst + off + 16u);
            a2 = vld1q_u8(dst + off + 32u);
            a3 = vld1q_u8(dst + off + 48u);
        } else {
            const uint8_t* const s0 = srcs[0] + off;
            a0 = vld1q_u8(s0);
            a1 = vld1q_u8(s0 + 16u);
            a2 = vld1q_u8(s0 + 32u);
            a3 = vld1q_u8(s0 + 48u);
            i = 1u;
        }
#if defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3)
        for (; i + 2u <= cnt; i += 2u) {
            const uint8_t* const s0 = srcs[i] + off;
            const uint8_t* const s1 = srcs[i + 1u] + off;
            a0 = veor3q_u8(a0, vld1q_u8(s0), vld1q_u8(s1));
            a1 = veor3q_u8(a1, vld1q_u8(s0 + 16u), vld1q_u8(s1 + 16u));
            a2 = veor3q_u8(a2, vld1q_u8(s0 + 32u), vld1q_u8(s1 + 32u));
            a3 = veor3q_u8(a3, vld1q_u8(s0 + 48u), vld1q_u8(s1 + 48u));
        }
#endif
        for (; i < cnt; ++i) {
            const uint8_t* const si = srcs[i] + off;
            a0 = veorq_u8(a0, vld1q_u8(si));
            a1 = veorq_u8(a1, vld1q_u8(si + 16u));
            a2 = veorq_u8(a2, vld1q_u8(si + 32u));
            a3 = veorq_u8(a3, vld1q_u8(si + 48u));
        }
        vst1q_u8(dst + off, a0);
        vst1q_u8(dst + off + 16u, a1);
        vst1q_u8(dst + off + 32u, a2);
        vst1q_u8(dst + off + 48u, a3);
    }
    for (; off + 16u <= nbytes; off += 16u) {
        uint8x16_t a0 = accumulate ? vld1q_u8(dst + off) : vld1q_u8(srcs[0] + off);
        uint32_t i = accumulate ? 0u : 1u;
#if defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3)
        for (; i + 2u <= cnt; i += 2u) {
            a0 = veor3q_u8(a0, vld1q_u8(srcs[i] + off), vld1q_u8(srcs[i + 1u] + off));
        }
#endif
        for (; i < cnt; ++i) {
            a0 = veorq_u8(a0, vld1q_u8(srcs[i] + off));
        }
        vst1q_u8(dst + off, a0);
    }
    for (; off < nbytes; ++off) {
        uint8_t acc = accumulate ? dst[off] : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) acc ^= srcs[i][off];
        dst[off] = acc;
    }
}

static SERVAL_FORCE_INLINE void arm64_uep_gf8_mac64(uint8x16_t& a0,
                                                    uint8x16_t& a1,
                                                    uint8x16_t& a2,
                                                    uint8x16_t& a3,
                                                    const uint8_t* sp,
                                                    uint8x16_t llo,
                                                    uint8x16_t lhi,
                                                    uint8x16_t m0f) noexcept {
    const uint8x16_t v0 = vld1q_u8(sp);
    const uint8x16_t v1 = vld1q_u8(sp + 16u);
    const uint8x16_t v2 = vld1q_u8(sp + 32u);
    const uint8x16_t v3 = vld1q_u8(sp + 48u);
    a0 = arm64_xor3(a0, vqtbl1q_u8(llo, vandq_u8(v0, m0f)), vqtbl1q_u8(lhi, vshrq_n_u8(v0, 4)));
    a1 = arm64_xor3(a1, vqtbl1q_u8(llo, vandq_u8(v1, m0f)), vqtbl1q_u8(lhi, vshrq_n_u8(v1, 4)));
    a2 = arm64_xor3(a2, vqtbl1q_u8(llo, vandq_u8(v2, m0f)), vqtbl1q_u8(lhi, vshrq_n_u8(v2, 4)));
    a3 = arm64_xor3(a3, vqtbl1q_u8(llo, vandq_u8(v3, m0f)), vqtbl1q_u8(lhi, vshrq_n_u8(v3, 4)));
}

static SERVAL_NOINLINE void arm64_stream_uep_gf8_varlen_dot_1dst(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    if (nbytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, nbytes);
        return;
    }

    uint16_t qs_or_all = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) qs_or_all |= src_qsimd8[i];
    if (SERVAL_UNLIKELY((qs_or_all & 63u) != 0u)) {
        ::serval::v2::stream::stream_uep_gf8_varlen_dot_1dst_scalar(
            dst, srcs, src_qsimd8, coeffs, cnt, nbytes, accumulate);
        return;
    }

    if (coeffs == nullptr) {
        const uint8x16_t z = vdupq_n_u8(0u);
        size_t off = 0u;
        for (; off + 64u <= nbytes; off += 64u) {
            uint8x16_t a0 = accumulate ? vld1q_u8(dst + off) : z;
            uint8x16_t a1 = accumulate ? vld1q_u8(dst + off + 16u) : z;
            uint8x16_t a2 = accumulate ? vld1q_u8(dst + off + 32u) : z;
            uint8x16_t a3 = accumulate ? vld1q_u8(dst + off + 48u) : z;
            const uint8_t* act[16];
            uint32_t na = 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (src_qsimd8[i] <= off) continue;
                act[na++] = srcs[i] + off;
                if (na == 16u) {
                    uint32_t k = 0u;
#if defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3)
                    for (; k + 2u <= 16u; k += 2u) {
                        a0 = veor3q_u8(a0, vld1q_u8(act[k]), vld1q_u8(act[k + 1u]));
                        a1 = veor3q_u8(a1, vld1q_u8(act[k] + 16u), vld1q_u8(act[k + 1u] + 16u));
                        a2 = veor3q_u8(a2, vld1q_u8(act[k] + 32u), vld1q_u8(act[k + 1u] + 32u));
                        a3 = veor3q_u8(a3, vld1q_u8(act[k] + 48u), vld1q_u8(act[k + 1u] + 48u));
                    }
#endif
                    for (; k < 16u; ++k) {
                        a0 = veorq_u8(a0, vld1q_u8(act[k]));
                        a1 = veorq_u8(a1, vld1q_u8(act[k] + 16u));
                        a2 = veorq_u8(a2, vld1q_u8(act[k] + 32u));
                        a3 = veorq_u8(a3, vld1q_u8(act[k] + 48u));
                    }
                    na = 0u;
                }
            }
            uint32_t k = 0u;
#if defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3)
            for (; k + 2u <= na; k += 2u) {
                a0 = veor3q_u8(a0, vld1q_u8(act[k]), vld1q_u8(act[k + 1u]));
                a1 = veor3q_u8(a1, vld1q_u8(act[k] + 16u), vld1q_u8(act[k + 1u] + 16u));
                a2 = veor3q_u8(a2, vld1q_u8(act[k] + 32u), vld1q_u8(act[k + 1u] + 32u));
                a3 = veor3q_u8(a3, vld1q_u8(act[k] + 48u), vld1q_u8(act[k + 1u] + 48u));
            }
#endif
            for (; k < na; ++k) {
                a0 = veorq_u8(a0, vld1q_u8(act[k]));
                a1 = veorq_u8(a1, vld1q_u8(act[k] + 16u));
                a2 = veorq_u8(a2, vld1q_u8(act[k] + 32u));
                a3 = veorq_u8(a3, vld1q_u8(act[k] + 48u));
            }
            vst1q_u8(dst + off, a0);
            vst1q_u8(dst + off + 16u, a1);
            vst1q_u8(dst + off + 32u, a2);
            vst1q_u8(dst + off + 48u, a3);
        }
        for (; off + 16u <= nbytes; off += 16u) {
            uint8x16_t a0 = accumulate ? vld1q_u8(dst + off) : z;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (src_qsimd8[i] <= off) continue;
                a0 = veorq_u8(a0, vld1q_u8(srcs[i] + off));
            }
            vst1q_u8(dst + off, a0);
        }
        for (; off < nbytes; ++off) {
            uint8_t acc = accumulate ? dst[off] : 0u;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (src_qsimd8[i] > off) acc ^= srcs[i][off];
            }
            dst[off] = acc;
        }
        return;
    }

    const uint8_t* sp_act[4];
    uint16_t qs_act[4];
    uint8_t c_act[4];
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    bool any_written = accumulate;
    uint32_t cur = 0u;
    while (cur < cnt) {
        uint32_t n = 0u;
        uint16_t qs_min = 0xFFFFu;
        for (; cur < cnt && n < 4u; ++cur) {
            const uint8_t c = coeffs[cur];
            const uint16_t qs = src_qsimd8[cur];
            if (c == 0u || qs == 0u) continue;
            sp_act[n] = srcs[cur];
            qs_act[n] = qs;
            c_act[n] = c;
            if (qs < qs_min) qs_min = qs;
            ++n;
        }
        if (n == 0u) break;
        for (uint32_t k = n; k < 4u; ++k) {
            sp_act[k] = sp_act[0];
            qs_act[k] = 0u;
            c_act[k] = 0u;
        }

        // Hoist 4 (llo, lhi) nibble LUT pairs into 8 Q-registers outside the 64 B loop (<= 21 Q-regs total, 0 spills!).
        const uint8x16_t llo0 = vld1q_u8(kNibble.entry[c_act[0]].lo), lhi0 = vld1q_u8(kNibble.entry[c_act[0]].hi);
        const uint8x16_t llo1 = vld1q_u8(kNibble.entry[c_act[1]].lo), lhi1 = vld1q_u8(kNibble.entry[c_act[1]].hi);
        const uint8x16_t llo2 = vld1q_u8(kNibble.entry[c_act[2]].lo), lhi2 = vld1q_u8(kNibble.entry[c_act[2]].hi);
        const uint8x16_t llo3 = vld1q_u8(kNibble.entry[c_act[3]].lo), lhi3 = vld1q_u8(kNibble.entry[c_act[3]].hi);

        const bool acc_sub = any_written;
        any_written = true;
        size_t off = 0u;
        const size_t full_lim = (static_cast<size_t>(qs_min) < nbytes) ? static_cast<size_t>(qs_min) : nbytes;
        auto mac16 = [&](uint8x16_t& a, const uint8_t* sp, uint8x16_t llo, uint8x16_t lhi) noexcept {
            const uint8x16_t v = vld1q_u8(sp);
            a = arm64_xor3(a, vqtbl1q_u8(llo, vandq_u8(v, m0f)), vqtbl1q_u8(lhi, vshrq_n_u8(v, 4)));
        };
        auto mac32 = [&](uint8x16_t& a0, uint8x16_t& a1, const uint8_t* sp, uint8x16_t llo, uint8x16_t lhi) noexcept {
            mac16(a0, sp, llo, lhi);
            mac16(a1, sp + 16u, llo, lhi);
        };
        if (n == 4u) {
            for (; off + 32u <= full_lim; off += 32u) {
                const uint8x16_t z = vdupq_n_u8(0u);
                uint8x16_t a0 = acc_sub ? vld1q_u8(dst + off) : z;
                uint8x16_t a1 = acc_sub ? vld1q_u8(dst + off + 16u) : z;
                mac32(a0, a1, sp_act[0] + off, llo0, lhi0);
                mac32(a0, a1, sp_act[1] + off, llo1, lhi1);
                mac32(a0, a1, sp_act[2] + off, llo2, lhi2);
                mac32(a0, a1, sp_act[3] + off, llo3, lhi3);
                vst1q_u8(dst + off, a0);
                vst1q_u8(dst + off + 16u, a1);
            }
        }
        for (; off + 32u <= nbytes; off += 32u) {
            const uint8x16_t z = vdupq_n_u8(0u);
            uint8x16_t a0 = acc_sub ? vld1q_u8(dst + off) : z;
            uint8x16_t a1 = acc_sub ? vld1q_u8(dst + off + 16u) : z;
            if (qs_act[0] > off) mac32(a0, a1, sp_act[0] + off, llo0, lhi0);
            if (qs_act[1] > off) mac32(a0, a1, sp_act[1] + off, llo1, lhi1);
            if (qs_act[2] > off) mac32(a0, a1, sp_act[2] + off, llo2, lhi2);
            if (qs_act[3] > off) mac32(a0, a1, sp_act[3] + off, llo3, lhi3);
            vst1q_u8(dst + off, a0);
            vst1q_u8(dst + off + 16u, a1);
        }
        for (; off + 16u <= nbytes; off += 16u) {
            const uint8x16_t z = vdupq_n_u8(0u);
            uint8x16_t a0 = acc_sub ? vld1q_u8(dst + off) : z;
            if (qs_act[0] > off) mac16(a0, sp_act[0] + off, llo0, lhi0);
            if (qs_act[1] > off) mac16(a0, sp_act[1] + off, llo1, lhi1);
            if (qs_act[2] > off) mac16(a0, sp_act[2] + off, llo2, lhi2);
            if (qs_act[3] > off) mac16(a0, sp_act[3] + off, llo3, lhi3);
            vst1q_u8(dst + off, a0);
        }
        for (; off < nbytes; ++off) {
            uint8_t acc = acc_sub ? dst[off] : 0u;
            for (uint32_t k = 0u; k < n; ++k) {
                if (qs_act[k] > off) {
                    const uint8_t sb = sp_act[k][off]; acc ^= static_cast<uint8_t>(kNibble.entry[c_act[k]].lo[sb & 0x0Fu] ^ kNibble.entry[c_act[k]].hi[sb >> 4u]);
                }
            }
            dst[off] = acc;
        }
    }
    if (!any_written) std::memset(dst, 0, nbytes);
}
