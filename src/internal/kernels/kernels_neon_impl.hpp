// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Shared ARM64 NEON implementation body instantiated by:
//   - kernels_neon.cpp      (baseline ARMv8.0-A ASIMD, 0 EOR3)
//   - kernels_neon_sha3.cpp (ARMv8.0-A + FEAT_SHA3 veor3q_u8 3-way XOR fusion)
//
// Everything inside the anonymous namespace has internal linkage per TU (zero COMDAT,
// zero weak symbols, strictly 1 exported symbol per object file).

#if !defined(SERVAL_NEON_KERNEL_NAME) || !defined(SERVAL_NEON_GET_KERNELS_FN) || \
    !defined(SERVAL_NEON_INTERNAL_NS)
# error "kernels_neon_impl.hpp must be included via kernels_neon.cpp or kernels_neon_sha3.cpp"
#endif

#include "internal/kernels/kernels.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

namespace serval {

#ifndef SERVAL_NEON_SHARED_TABLES_DEFINED
#define SERVAL_NEON_SHARED_TABLES_DEFINED
namespace {
namespace neon_shared_tables {
inline constexpr uint8_t kLocalAlpha = 0x20u;
inline constexpr uint16_t kLocalBeta = 0x2000u;
static_assert(kLocalAlpha == kTowerAlpha);
static_assert(kLocalBeta == kTower32Beta);

struct alignas(32) NibblePair {
    uint8_t lo[16];
    uint8_t hi[16];
};
static_assert(sizeof(NibblePair) == 32u);

struct NibbleTable256 {
    NibblePair entry[256];
    uint8_t alpha_mul[256];  // gf8_mul(0x20, x)
};

constexpr uint8_t local_gf8_mul_slow(uint8_t a, uint8_t b) noexcept {
    uint8_t acc = 0u;
    uint8_t cur = a;
    for (int i = 0; i < 8; ++i) {
        if (((b >> i) & 1u) != 0u) {
            acc = static_cast<uint8_t>(acc ^ cur);
        }
        const bool hi = (cur & 0x80u) != 0u;
        cur = static_cast<uint8_t>(cur << 1u);
        if (hi) {
            cur = static_cast<uint8_t>(cur ^ 0x1Du);
        }
    }
    return acc;
}

constexpr NibbleTable256 make_nibble_table() noexcept {
    NibbleTable256 t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t cb = static_cast<uint8_t>(c);
        t.alpha_mul[c] = local_gf8_mul_slow(kLocalAlpha, cb);
        for (uint32_t n = 0u; n < 16u; ++n) {
            t.entry[c].lo[n] = local_gf8_mul_slow(cb, static_cast<uint8_t>(n));
            t.entry[c].hi[n] = local_gf8_mul_slow(cb, static_cast<uint8_t>(n << 4u));
        }
    }
    return t;
}

alignas(64) static constexpr NibbleTable256 kNibbleTbl = make_nibble_table();
}  // namespace neon_shared_tables
}  // namespace
#endif  // SERVAL_NEON_SHARED_TABLES_DEFINED

namespace {
inline namespace SERVAL_NEON_INTERNAL_NS {
using neon_shared_tables::kLocalAlpha;
using neon_shared_tables::kLocalBeta;
using neon_shared_tables::NibblePair;
using neon_shared_tables::NibbleTable256;
using neon_shared_tables::local_gf8_mul_slow;
using neon_shared_tables::kNibbleTbl;

#if defined(SERVAL_NEON_PMULL64_TIER)
// Exact table-free GF(2^8) 0x11D polynomial Barrett reduction via ARMv8 Crypto FEAT_PMULL (vmull_p64):
// x^14 = (x^8 + x^4 + x^3 + x^2 + 1)(x^6 + x^2 + x + 1) + (x^4 + x + 1), deg(rem)=4 < 8.
SERVAL_FORCE_INLINE uint8_t neon_scalar_tail_gf8_mul(uint8_t a, uint8_t b, const NibblePair&) noexcept {
    const uint64_t p = static_cast<uint64_t>(vmull_p64(static_cast<poly64_t>(a), static_cast<poly64_t>(b)));
    const uint64_t q = static_cast<uint64_t>(vmull_p64(static_cast<poly64_t>(p >> 8u), static_cast<poly64_t>(0x47u))) >> 6u;
    const uint64_t r = static_cast<uint64_t>(vmull_p64(static_cast<poly64_t>(q), static_cast<poly64_t>(0x1Du)));
    return static_cast<uint8_t>((p ^ r) & 0xFFu);
}
#else
SERVAL_FORCE_INLINE uint8_t neon_scalar_tail_gf8_mul(uint8_t x, uint8_t, const NibblePair& e) noexcept {
    return static_cast<uint8_t>(e.lo[x & 0x0Fu] ^ e.hi[x >> 4u]);
}
#endif

constexpr uint16_t local_gf16_pack(uint8_t a0, uint8_t a1) noexcept {
    return static_cast<uint16_t>(a0 | (static_cast<uint16_t>(a1) << 8u));
}

constexpr uint8_t local_gf16_lo(uint16_t a) noexcept {
    return static_cast<uint8_t>(a & 0xFFu);
}

constexpr uint8_t local_gf16_hi(uint16_t a) noexcept {
    return static_cast<uint8_t>(a >> 8u);
}

constexpr uint32_t local_gf32_pack(uint16_t a0, uint16_t a1) noexcept {
    return static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u);
}

constexpr uint32_t local_gf32_pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept {
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8u) |
           (static_cast<uint32_t>(b2) << 16u) | (static_cast<uint32_t>(b3) << 24u);
}

constexpr uint16_t local_gf32_lo16(uint32_t a) noexcept {
    return static_cast<uint16_t>(a & 0xFFFFu);
}

constexpr uint16_t local_gf32_hi16(uint32_t a) noexcept {
    return static_cast<uint16_t>(a >> 16u);
}

SERVAL_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

SERVAL_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

SERVAL_FORCE_INLINE void safe_copy(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    if (dst != src && nbytes > 0u) {
        std::memcpy(dst, src, nbytes);
    }
}

// PlaneRows / ConstPlaneRows dual-mode accessor (#107/#110: rows[1] != nullptr!).
SERVAL_FORCE_INLINE uint8_t* pr_mut(const PlaneRows& pr, uint32_t plane, uint32_t row) noexcept {
    if (plane == 0u) return pr.rows[0][row];
    if (pr.rows[1] != nullptr) return pr.rows[plane][row];
    return pr.rows[0][row] + static_cast<size_t>(plane) * pr.plane_stride;
}

SERVAL_FORCE_INLINE const uint8_t* pr_const(const ConstPlaneRows& pr,
                                             uint32_t plane,
                                             uint32_t row) noexcept {
    if (plane == 0u) return pr.rows[0][row];
    if (pr.rows[1] != nullptr) return pr.rows[plane][row];
    return pr.rows[0][row] + static_cast<size_t>(plane) * pr.plane_stride;
}

// Fast scalar GF multiplies using TU-private kNibbleTbl (&tbl_base[a], zero [expr.add]/4 UB).
SERVAL_FORCE_INLINE uint8_t gf8_mul_lut(uint8_t a, uint8_t b) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NibblePair& e = tbl_base[a];
    return static_cast<uint8_t>(e.lo[b & 0x0Fu] ^ e.hi[b >> 4u]);
}

SERVAL_FORCE_INLINE uint16_t gf16_mul_lut(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = local_gf16_lo(a);
    const uint8_t a1 = local_gf16_hi(a);
    const uint8_t b0 = local_gf16_lo(b);
    const uint8_t b1 = local_gf16_hi(b);
    const uint8_t p0 = gf8_mul_lut(a0, b0);
    const uint8_t p1 = kNibbleTbl.alpha_mul[gf8_mul_lut(a1, b1)];
    const uint8_t p2 =
        gf8_mul_lut(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return local_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

SERVAL_FORCE_INLINE uint32_t gf32_mul_lut(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = local_gf32_lo16(a);
    const uint16_t a1 = local_gf32_hi16(a);
    const uint16_t b0 = local_gf32_lo16(b);
    const uint16_t b1 = local_gf32_hi16(b);
    const uint16_t p0 = gf16_mul_lut(a0, b0);
    const uint16_t p1 = gf16_mul_lut(kLocalBeta, gf16_mul_lut(a1, b1));
    const uint16_t p2 =
        gf16_mul_lut(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return local_gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

// Precomputed Karatsuba twiddles (always fully populated so branchless eval is exact for all w).
struct LocalTw16 {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
};

SERVAL_FORCE_INLINE LocalTw16 make_local_tw16(uint16_t w) noexcept {
    const uint8_t w0 = local_gf16_lo(w);
    const uint8_t w1 = local_gf16_hi(w);
    return LocalTw16{w0, kNibbleTbl.alpha_mul[w1], static_cast<uint8_t>(w0 ^ w1)};
}

struct LocalTw32 {
    LocalTw16 m0;  // w0
    LocalTw16 m1;  // beta * w1
    LocalTw16 m2;  // w0 ^ w1
};

SERVAL_FORCE_INLINE LocalTw32 make_local_tw32(uint32_t w) noexcept {
    const uint16_t w0 = local_gf32_lo16(w);
    const uint16_t w1 = local_gf32_hi16(w);
    return LocalTw32{make_local_tw16(w0), make_local_tw16(gf16_mul_lut(kLocalBeta, w1)),
                     make_local_tw16(static_cast<uint16_t>(w0 ^ w1))};
}

// ============================================================================
// 0b. ARM64 NEON Vector Primitives (32 Q-Registers, vqtbl1q_u8, PMULL.P8, EOR3)
// ============================================================================

// Portable ARMv8.0-A binaries omit +sha3 (0 eor3 emitted, matching HWCAP_ASIMD);
// target-specific +sha3 builds automatically fuse 3-way XORs into veor3q_u8.
SERVAL_FORCE_INLINE uint8x16_t neon_xor3(uint8x16_t a, uint8x16_t b, uint8x16_t c) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3) && (!defined(_MSC_VER) || defined(__clang__))
    return veor3q_u8(a, b, c);
#else
    return veorq_u8(a, veorq_u8(b, c));
#endif
}

struct NeonTbl {
    uint8x16_t lo;
    uint8x16_t hi;
};

SERVAL_FORCE_INLINE NeonTbl neon_load_tbl(const NibblePair* tbl_base, uint8_t c) noexcept {
    const NibblePair& e = tbl_base[c];
    return {vld1q_u8(e.lo), vld1q_u8(e.hi)};
}

SERVAL_FORCE_INLINE uint8x16_t neon_gf_mul_nib(uint8x16_t lo_nib,
                                                uint8x16_t hi_nib,
                                                NeonTbl tbl) noexcept {
    return veorq_u8(vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
}

SERVAL_FORCE_INLINE uint8x16_t neon_gf_mul_xor_nib(uint8x16_t acc,
                                                    uint8x16_t lo_nib,
                                                    uint8x16_t hi_nib,
                                                    NeonTbl tbl) noexcept {
    return neon_xor3(acc, vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
}

SERVAL_FORCE_INLINE uint8x16_t neon_gf_mul_vec(uint8x16_t x,
                                                NeonTbl tbl,
                                                uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_nib(lo_nib, hi_nib, tbl);
}

SERVAL_FORCE_INLINE uint8x16_t neon_gf_mul_xor_vec(uint8x16_t acc,
                                                    uint8x16_t x,
                                                    NeonTbl tbl,
                                                    uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_xor_nib(acc, lo_nib, hi_nib, tbl);
}

struct NeonTw16Tbl {
    NeonTbl t0;
    NeonTbl t1;
    NeonTbl t2;
};

SERVAL_FORCE_INLINE NeonTw16Tbl neon_load_tw16(const NibblePair* tbl_base,
                                                const LocalTw16& tw) noexcept {
    return {neon_load_tbl(tbl_base, tw.k0), neon_load_tbl(tbl_base, tw.k1),
            neon_load_tbl(tbl_base, tw.k2)};
}

// Hoisted-table sequential Karatsuba GF(2^16) multiply: peak 3 scratch Q regs.
SERVAL_FORCE_INLINE void neon_gf16_mul_hoisted(uint8x16_t x0,
                                                uint8x16_t x1,
                                                const NeonTw16Tbl& tt,
                                                uint8x16_t mask_0f,
                                                uint8x16_t& out0,
                                                uint8x16_t& out1) noexcept {
    const uint8x16_t p0 = neon_gf_mul_vec(x0, tt.t0, mask_0f);
    out0 = neon_gf_mul_xor_vec(p0, x1, tt.t1, mask_0f);
    out1 = neon_gf_mul_xor_vec(p0, veorq_u8(x0, x1), tt.t2, mask_0f);
}

#if defined(_MSC_VER)
# define NEON_PIN_PTR(p) ((void)0)
# define NEON_PIN_VEC(v) ((void)0)
# define NEON_SCHED_BARRIER() ((void)0)
#elif defined(__clang__)
# define NEON_PIN_PTR(p) asm volatile("" : "+r"(p))
# define NEON_PIN_VEC(v) asm volatile("" : "+w"(v))
# define NEON_SCHED_BARRIER() asm volatile("" ::: "memory")
#else
# define NEON_PIN_PTR(p) asm volatile("" : "+r"(p))
# define NEON_PIN_VEC(v) asm volatile("" : "+w"(v))
# define NEON_SCHED_BARRIER() ((void)0)
#endif

#if defined(__clang__)
# define NEON_UNROLL_ROWS _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
# define NEON_UNROLL_ROWS _Pragma("GCC unroll 8")
#else
# define NEON_UNROLL_ROWS
#endif

// Low-register-pressure nibble-LUT multiply-XOR: peak 1 scratch Q reg (exact same 6 instrs on armv8-a).
// Low-register-pressure nibble-LUT multiply-XOR: peak 1 scratch Q reg (0 Q-reg spills in 27-reg R4!).
SERVAL_FORCE_INLINE uint8x16_t neon_gf_mul_xor_lowreg(uint8x16_t acc,
                                                       uint8x16_t x,
                                                       NeonTbl tbl,
                                                       uint8x16_t mask_0f) noexcept {
    acc = veorq_u8(acc, vqtbl1q_u8(tbl.lo, vandq_u8(x, mask_0f)));
    NEON_PIN_VEC(acc);
    NEON_PIN_VEC(x);
    acc = veorq_u8(acc, vqtbl1q_u8(tbl.hi, vshrq_n_u8(x, 4)));
    return acc;
}

// Hoisted-table sequential Karatsuba GF(2^16) MAC: (u0, u1) ^= (x0, x1) * tt, peak 2 scratch Q regs.
SERVAL_FORCE_INLINE void neon_gf16_mac_hoisted(uint8x16_t& u0,
                                                uint8x16_t& u1,
                                                uint8x16_t x0,
                                                uint8x16_t x1,
                                                const NeonTw16Tbl& tt,
                                                uint8x16_t mask_0f) noexcept {
    {
        uint8x16_t p0 = vqtbl1q_u8(tt.t0.lo, vandq_u8(x0, mask_0f));
        NEON_PIN_VEC(p0);
        NEON_PIN_VEC(x0);
        p0 = veorq_u8(p0, vqtbl1q_u8(tt.t0.hi, vshrq_n_u8(x0, 4)));
        u0 = veorq_u8(u0, p0);
        u1 = veorq_u8(u1, p0);
    }
    NEON_PIN_VEC(u0);
    NEON_PIN_VEC(u1);
    NEON_PIN_VEC(x0);
    NEON_PIN_VEC(x1);
    u0 = neon_gf_mul_xor_lowreg(u0, x1, tt.t1, mask_0f);
    NEON_PIN_VEC(u0);
    NEON_PIN_VEC(x0);
    NEON_PIN_VEC(x1);
    {
        uint8x16_t s = veorq_u8(x0, x1);
        NEON_PIN_VEC(s);
        u1 = neon_gf_mul_xor_lowreg(u1, s, tt.t2, mask_0f);
    }
    NEON_PIN_VEC(u1);
}

// Baseline ARMv8.0-A PMULL.P8 (mandatory ASIMD, NO +crypto!) + Deferred 0x11D Reduction.
SERVAL_FORCE_INLINE poly8x16_t neon_dup_p8(uint8_t c) noexcept {
    return vreinterpretq_p8_u8(vdupq_n_u8(c));
}

SERVAL_FORCE_INLINE void neon_pmull_p8_acc(uint8x16_t& acc_lo,
                                            uint8x16_t& acc_hi,
                                            poly8x16_t pa,
                                            poly8x16_t pb) noexcept {
    const poly16x8_t p_lo = vmull_p8(vget_low_p8(pa), vget_low_p8(pb));
    const poly16x8_t p_hi = vmull_high_p8(pa, pb);
    acc_lo = veorq_u8(acc_lo, vreinterpretq_u8_p16(p_lo));
    acc_hi = veorq_u8(acc_hi, vreinterpretq_u8_p16(p_hi));
#if defined(__GNUC__) && !defined(__clang__)
    NEON_PIN_VEC(acc_lo);
    NEON_PIN_VEC(acc_hi);
#endif
}

SERVAL_FORCE_INLINE void neon_pmull_p8_acc2(uint8x16_t& acc_lo,
                                             uint8x16_t& acc_hi,
                                             poly8x16_t pa0,
                                             poly8x16_t pb0,
                                             poly8x16_t pa1,
                                             poly8x16_t pb1) noexcept {
    const uint8x16_t p0_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(pb0)));
    const uint8x16_t p0_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, pb0));
    const uint8x16_t p1_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(pb1)));
    const uint8x16_t p1_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, pb1));
    acc_lo = neon_xor3(acc_lo, p0_lo, p1_lo);
    acc_hi = neon_xor3(acc_hi, p0_hi, p1_hi);
}

SERVAL_FORCE_INLINE uint8x16_t neon_reduce_pmull_p8(uint8x16_t acc_lo,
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
    return neon_xor3(lo_bytes, r_lo, r_hi);
}

// ============================================================================
// 1. Vector Primitives: xor_buf, apply_affine_gf8, scale, mul_add
// ============================================================================

void neon_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const uint8x16_t d0 = vld1q_u8(dst + i);
        const uint8x16_t d1 = vld1q_u8(dst + i + 16u);
        const uint8x16_t d2 = vld1q_u8(dst + i + 32u);
        const uint8x16_t d3 = vld1q_u8(dst + i + 48u);
        const uint8x16_t s0 = vld1q_u8(src + i);
        const uint8x16_t s1 = vld1q_u8(src + i + 16u);
        const uint8x16_t s2 = vld1q_u8(src + i + 32u);
        const uint8x16_t s3 = vld1q_u8(src + i + 48u);
        vst1q_u8(dst + i, veorq_u8(d0, s0));
        vst1q_u8(dst + i + 16u, veorq_u8(d1, s1));
        vst1q_u8(dst + i + 32u, veorq_u8(d2, s2));
        vst1q_u8(dst + i + 48u, veorq_u8(d3, s3));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i)));
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

void neon_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
#if defined(SERVAL_SVE2)
    if (c > 1u && nbytes >= 256u && serval_sve2::available())
        return serval_sve2::multiply(dst, src, nbytes, kNibbleTbl.entry[c].lo, kNibbleTbl.entry[c].hi, false);
#endif
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(dst, src, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, c);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const uint8x16_t x0 = vld1q_u8(src + i);
        const uint8x16_t x1 = vld1q_u8(src + i + 16u);
        const uint8x16_t x2 = vld1q_u8(src + i + 32u);
        const uint8x16_t x3 = vld1q_u8(src + i + 48u);
        vst1q_u8(dst + i, neon_gf_mul_vec(x0, tbl, mask_0f));
        vst1q_u8(dst + i + 16u, neon_gf_mul_vec(x1, tbl, mask_0f));
        vst1q_u8(dst + i + 32u, neon_gf_mul_vec(x2, tbl, mask_0f));
        vst1q_u8(dst + i + 48u, neon_gf_mul_vec(x3, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[c];
    for (; i < nbytes; ++i) {
        dst[i] = neon_scalar_tail_gf8_mul(src[i], c, e);
    }
}

void neon_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
#if defined(SERVAL_SVE2)
    if (c > 1u && nbytes >= 256u && serval_sve2::available())
        return serval_sve2::multiply(dst, src, nbytes, kNibbleTbl.entry[c].lo, kNibbleTbl.entry[c].hi, true);
#endif
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        neon_xor_buf(dst, src, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, c);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t d0 = vld1q_u8(dst + i);
        const uint8x16_t d1 = vld1q_u8(dst + i + 16u);
        const uint8x16_t s0 = vld1q_u8(src + i);
        const uint8x16_t s1 = vld1q_u8(src + i + 16u);
        vst1q_u8(dst + i, neon_gf_mul_xor_vec(d0, s0, tbl, mask_0f));
        vst1q_u8(dst + i + 16u, neon_gf_mul_xor_vec(d1, s1, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, neon_gf_mul_xor_vec(vld1q_u8(dst + i), vld1q_u8(src + i), tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[c];
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(dst[i] ^ e.lo[x & 0x0Fu] ^ e.hi[x >> 4u]);
    }
}

void neon_scale_gf16(uint8_t* d0,
                     uint8_t* d1,
                     const uint8_t* s0,
                     const uint8_t* s1,
                     uint16_t c,
                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(d0, s0, nbytes);
        safe_copy(d1, s1, nbytes);
        return;
    }
    if (local_gf16_hi(c) == 0u) {
        const uint8_t c8 = local_gf16_lo(c);
        neon_scale_gf8(d0, s0, c8, nbytes);
        neon_scale_gf8(d1, s1, c8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(c);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t r0a, r1a, r0b, r1b;
        neon_gf16_mul_hoisted(vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f, r0a, r1a);
        neon_gf16_mul_hoisted(vld1q_u8(s0 + i + 16u), vld1q_u8(s1 + i + 16u), tt, mask_0f, r0b,
                              r1b);
        vst1q_u8(d0 + i, r0a);
        vst1q_u8(d1 + i, r1a);
        vst1q_u8(d0 + i + 16u, r0b);
        vst1q_u8(d1 + i + 16u, r1b);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t r0, r1;
        neon_gf16_mul_hoisted(vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f, r0, r1);
        vst1q_u8(d0 + i, r0);
        vst1q_u8(d1 + i, r1);
    }
    for (; i < nbytes; ++i) {
        const uint16_t p = gf16_mul_lut(local_gf16_pack(s0[i], s1[i]), c);
        d0[i] = local_gf16_lo(p);
        d1[i] = local_gf16_hi(p);
    }
}

void neon_mul_add_gf16(uint8_t* d0,
                       uint8_t* d1,
                       const uint8_t* s0,
                       const uint8_t* s1,
                       uint16_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        neon_xor_buf(d0, s0, nbytes);
        neon_xor_buf(d1, s1, nbytes);
        return;
    }
    if (local_gf16_hi(c) == 0u) {
        const uint8_t c8 = local_gf16_lo(c);
        neon_mul_add_gf8(d0, s0, c8, nbytes);
        neon_mul_add_gf8(d1, s1, c8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(c);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t u0a = vld1q_u8(d0 + i);
        uint8x16_t u1a = vld1q_u8(d1 + i);
        uint8x16_t u0b = vld1q_u8(d0 + i + 16u);
        uint8x16_t u1b = vld1q_u8(d1 + i + 16u);
        neon_gf16_mac_hoisted(u0a, u1a, vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f);
        neon_gf16_mac_hoisted(u0b, u1b, vld1q_u8(s0 + i + 16u), vld1q_u8(s1 + i + 16u), tt,
                              mask_0f);
        vst1q_u8(d0 + i, u0a);
        vst1q_u8(d1 + i, u1a);
        vst1q_u8(d0 + i + 16u, u0b);
        vst1q_u8(d1 + i + 16u, u1b);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t u0 = vld1q_u8(d0 + i);
        uint8x16_t u1 = vld1q_u8(d1 + i);
        neon_gf16_mac_hoisted(u0, u1, vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f);
        vst1q_u8(d0 + i, u0);
        vst1q_u8(d1 + i, u1);
    }
    for (; i < nbytes; ++i) {
        const uint16_t p = gf16_mul_lut(local_gf16_pack(s0[i], s1[i]), c);
        d0[i] = static_cast<uint8_t>(d0[i] ^ local_gf16_lo(p));
        d1[i] = static_cast<uint8_t>(d1[i] ^ local_gf16_hi(p));
    }
}

SERVAL_NOINLINE void neon_scale_gf32_general(uint8_t* d0,
                                              uint8_t* d1,
                                              uint8_t* d2,
                                              uint8_t* d3,
                                              const uint8_t* s0,
                                              const uint8_t* s1,
                                              const uint8_t* s2,
                                              const uint8_t* s3,
                                              const LocalTw32& tw,
                                              uint32_t raw_c,
                                              size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(s0 + i);
            const uint8x16_t a1 = vld1q_u8(s1 + i);
            const uint8x16_t a2 = vld1q_u8(s2 + i);
            const uint8x16_t a3 = vld1q_u8(s3 + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(a0, a1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, a2, a3, tm1, mask_0f);
            vst1q_u8(d0 + i, c0);
            vst1q_u8(d1 + i, c1);
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(a0, a2), veorq_u8(a1, a3), tm2, mask_0f);
            vst1q_u8(d2 + i, c2);
            vst1q_u8(d3 + i, c3);
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t p = gf32_mul_lut(local_gf32_pack4(s0[i], s1[i], s2[i], s3[i]), raw_c);
        d0[i] = static_cast<uint8_t>(p & 0xFFu);
        d1[i] = static_cast<uint8_t>((p >> 8u) & 0xFFu);
        d2[i] = static_cast<uint8_t>((p >> 16u) & 0xFFu);
        d3[i] = static_cast<uint8_t>(p >> 24u);
    }
}

void neon_scale_gf32(uint8_t* const d[4],
                     const uint8_t* const s[4],
                     uint32_t c,
                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) safe_copy(d[q], s[q], nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) neon_scale_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        neon_scale_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        neon_scale_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    neon_scale_gf32_general(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], tw, c, nbytes);
}

SERVAL_NOINLINE void neon_mul_add_gf32_general(uint8_t* d0,
                                                uint8_t* d1,
                                                uint8_t* d2,
                                                uint8_t* d3,
                                                const uint8_t* s0,
                                                const uint8_t* s1,
                                                const uint8_t* s2,
                                                const uint8_t* s3,
                                                const LocalTw32& tw,
                                                uint32_t raw_c,
                                                size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(s0 + i);
            const uint8x16_t a1 = vld1q_u8(s1 + i);
            const uint8x16_t a2 = vld1q_u8(s2 + i);
            const uint8x16_t a3 = vld1q_u8(s3 + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(a0, a1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, a2, a3, tm1, mask_0f);
            vst1q_u8(d0 + i, veorq_u8(vld1q_u8(d0 + i), c0));
            vst1q_u8(d1 + i, veorq_u8(vld1q_u8(d1 + i), c1));
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(a0, a2), veorq_u8(a1, a3), tm2, mask_0f);
            vst1q_u8(d2 + i, veorq_u8(vld1q_u8(d2 + i), c2));
            vst1q_u8(d3 + i, veorq_u8(vld1q_u8(d3 + i), c3));
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t p = gf32_mul_lut(local_gf32_pack4(s0[i], s1[i], s2[i], s3[i]), raw_c);
        d0[i] = static_cast<uint8_t>(d0[i] ^ (p & 0xFFu));
        d1[i] = static_cast<uint8_t>(d1[i] ^ ((p >> 8u) & 0xFFu));
        d2[i] = static_cast<uint8_t>(d2[i] ^ ((p >> 16u) & 0xFFu));
        d3[i] = static_cast<uint8_t>(d3[i] ^ (p >> 24u));
    }
}

void neon_mul_add_gf32(uint8_t* const d[4],
                       const uint8_t* const s[4],
                       uint32_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) neon_xor_buf(d[q], s[q], nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) neon_mul_add_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        neon_mul_add_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        neon_mul_add_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    neon_mul_add_gf32_general(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], tw, c, nbytes);
}

// ============================================================================
// 4. L2-Tiled Pre-Packed PMULL.P8 + Deferred 0x11D Cauchy Matmul (GF8/16/32)
// ============================================================================

inline constexpr uint32_t kMatmulSrcBatch = 32u;

template <int Rows>
struct Mat8Col {
    uint8_t col;
    uint8_t c[Rows];
};

template <int Rows>
SERVAL_NOINLINE void neon_matmul_gf8_panel(uint8_t* const* d,
                                            const uint8_t* const* sp_b,
                                            const Mat8Col<Rows>* cols,
                                            uint32_t num_active,
                                            size_t offset,
                                            size_t len,
                                            bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const uint8x16_t zero = vdupq_n_u8(0u);
    const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t pos = 0u;
    if constexpr (Rows <= 2) {
        for (; len - pos >= 32u; pos += 32u) {
            const size_t cur = offset + pos;
            uint8x16_t a0_lo[Rows], a0_hi[Rows];
            uint8x16_t a1_lo[Rows], a1_hi[Rows];
            NEON_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
                a0_lo[r] = zero;
                a0_hi[r] = zero;
                a1_lo[r] = zero;
                a1_hi[r] = zero;
            }
            for (uint32_t ci = 0u; ci < num_active; ++ci) {
                const Mat8Col<Rows>& mc = cols[ci];
                const uint8_t* sp = sp_b[mc.col] + cur;
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp));
                const poly8x16_t px1 = vreinterpretq_p8_u8(vld1q_u8(sp + 16u));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    const poly8x16_t vc = neon_dup_p8(mc.c[r]);
                    neon_pmull_p8_acc(a0_lo[r], a0_hi[r], px0, vc);
                    neon_pmull_p8_acc(a1_lo[r], a1_hi[r], px1, vc);
                }
            }
            NEON_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
                uint8x16_t res0 = neon_reduce_pmull_p8(a0_lo[r], a0_hi[r], red_lo, red_hi, mask_0f);
                uint8x16_t res1 = neon_reduce_pmull_p8(a1_lo[r], a1_hi[r], red_lo, red_hi, mask_0f);
                if (accumulate) {
                    res0 = veorq_u8(res0, vld1q_u8(d[r] + cur));
                    res1 = veorq_u8(res1, vld1q_u8(d[r] + cur + 16u));
                }
                vst1q_u8(d[r] + cur, res0);
                vst1q_u8(d[r] + cur + 16u, res1);
            }
        }
    }
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        uint8x16_t acc_lo[Rows], acc_hi[Rows];
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            acc_lo[r] = zero;
            acc_hi[r] = zero;
        }
        if constexpr (Rows <= 4) {
            uint32_t ci = 0u;
            for (; ci + 2u <= num_active; ci += 2u) {
                const Mat8Col<Rows>& m0 = cols[ci];
                const Mat8Col<Rows>& m1 = cols[ci + 1u];
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m0.col] + cur));
                const poly8x16_t px1 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m1.col] + cur));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    neon_pmull_p8_acc2(acc_lo[r], acc_hi[r], px0, neon_dup_p8(m0.c[r]), px1,
                                       neon_dup_p8(m1.c[r]));
                }
            }
            if (ci < num_active) {
                const Mat8Col<Rows>& m0 = cols[ci];
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m0.col] + cur));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    neon_pmull_p8_acc(acc_lo[r], acc_hi[r], px0, neon_dup_p8(m0.c[r]));
                }
            }
        } else {
            for (uint32_t ci = 0u; ci < num_active; ++ci) {
                const Mat8Col<Rows>& m0 = cols[ci];
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m0.col] + cur));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    neon_pmull_p8_acc(acc_lo[r], acc_hi[r], px0, neon_dup_p8(m0.c[r]));
                }
            }
        }
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            uint8x16_t res = neon_reduce_pmull_p8(acc_lo[r], acc_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) {
                res = veorq_u8(res, vld1q_u8(d[r] + cur));
            }
            vst1q_u8(d[r] + cur, res);
        }
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint8_t acc[Rows];
        for (int r = 0; r < Rows; ++r) acc[r] = accumulate ? d[r][cur] : uint8_t{0u};
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const Mat8Col<Rows>& mc = cols[ci];
            const uint8_t x = sp_b[mc.col][cur];
            const uint8_t lo_n = static_cast<uint8_t>(x & 0x0Fu);
            const uint8_t hi_n = static_cast<uint8_t>(x >> 4u);
            for (int r = 0; r < Rows; ++r) {
                const NibblePair& e = tbl_base[mc.c[r]];
                acc[r] = static_cast<uint8_t>(acc[r] ^ e.lo[lo_n] ^ e.hi[hi_n]);
            }
        }
        for (int r = 0; r < Rows; ++r) d[r][cur] = acc[r];
    }
}

template <int Rows>
inline void neon_matmul_gf8_run_panel(uint8_t* const* d,
                                      const uint8_t* const* sp_b,
                                      const uint8_t* mat,
                                      size_t mat_stride,
                                      uint32_t ccnt,
                                      size_t sb,
                                      size_t len,
                                      bool accumulate) noexcept {
    Mat8Col<Rows> cols[kMatmulSrcBatch];
    uint32_t num_active = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t j = 0u; j < ccnt; ++j) {
        uint8_t any = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (int r = 0; r < Rows; ++r) {
            any = static_cast<uint8_t>(any | mat[static_cast<size_t>(r) * mat_stride + j]);
        }
        if (any != 0u) {
            Mat8Col<Rows>& mc = cols[num_active++];
            mc.col = static_cast<uint8_t>(j);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (int r = 0; r < Rows; ++r) {
                mc.c[r] = mat[static_cast<size_t>(r) * mat_stride + j];
            }
        }
    }
    if (num_active == 0u) {
        if (!accumulate) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (int r = 0; r < Rows; ++r) {
                uint8_t* dr = d[r] + sb;
                NEON_PIN_PTR(dr);
                std::memset(dr, 0, len);
            }
        }
        return;
    }
    neon_matmul_gf8_panel<Rows>(d, sp_b, cols, num_active, sb, len, accumulate);
}

void neon_matmul_gf8(uint8_t* const* dsts,
                     uint32_t num_dst,
                     const uint8_t* const* srcs,
                     uint32_t num_src,
                     const uint8_t* mat_row_major,
                     size_t byte_begin,
                     size_t byte_end,
                     bool accumulate) noexcept {
    if (byte_begin >= byte_end || num_dst == 0u) return;
    if (num_src == 0u) {
        if (!accumulate) {
            const size_t nbytes = byte_end - byte_begin;
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memset(dsts[r] + byte_begin, 0, nbytes);
            }
        }
        return;
    }
    constexpr size_t kSlab = SERVAL_NEON_GF8_SLAB;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t ccnt = min_u32(kMatmulSrcBatch, num_src - cb);
            const bool acc = accumulate || (cb > 0u);
            const uint8_t* const* sp_b = srcs + cb;
            uint32_t r0 = 0u;
            for (; num_dst - r0 >= 8u; r0 += 8u) {
                neon_matmul_gf8_run_panel<8>(dsts + r0, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 4u; r0 += 4u) {
                neon_matmul_gf8_run_panel<4>(dsts + r0, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                neon_matmul_gf8_run_panel<2>(dsts + r0, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                neon_matmul_gf8_run_panel<1>(dsts + r0, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            cb += ccnt;
        }
        sb += len;
    }
}

template <int Rows>
struct Mat16Col {
    uint8_t col;
    uint8_t k0[Rows];
    uint8_t k1[Rows];
    uint8_t k2[Rows];
    uint16_t raw[Rows];
};

template <int Rows>
SERVAL_NOINLINE void neon_matmul_gf16_panel(uint8_t* const* d0,
                                             uint8_t* const* d1,
                                             const uint8_t* const* sp0_b,
                                             const uint8_t* const* sp1_b,
                                             const Mat16Col<Rows>* cols,
                                             uint32_t num_active,
                                             size_t offset,
                                             size_t len,
                                             bool accumulate) noexcept {
    if (num_active == 0u) return;
    const NibblePair* tbl_base = kNibbleTbl.entry;

    size_t pos = 0u;
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        uint8x16_t c0_lo[Rows], c0_hi[Rows];
        uint8x16_t c1_lo[Rows], c1_hi[Rows];
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            c0_lo[r] = vdupq_n_u8(0u);
            c0_hi[r] = vdupq_n_u8(0u);
            c1_lo[r] = vdupq_n_u8(0u);
            c1_hi[r] = vdupq_n_u8(0u);
        }
        // NR=5 holds 20 unreduced PMULL.P8 accs + 3 src (pa0, pa1, pa01) + 3 temps = 26/32 Q-regs
        // in the column loop: 0 Q-reg spills with Clang 20.1.8 -O3 on both armv8-a and
        // armv8.2-a+sha3 (LE). NR=6 (24 accs + 6 column-loop regs = 30) leaves almost no
        // scheduling slack; it was observed to spill with the same compiler and flags, so it
        // is not used (the reduction tables are only loaded after the column loop).
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const Mat16Col<Rows>& mc = cols[ci];
            const uint8x16_t a0 = vld1q_u8(sp0_b[mc.col] + cur);
            const uint8x16_t a1 = vld1q_u8(sp1_b[mc.col] + cur);
            const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
            const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
            const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
            NEON_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_NEON_NO_SHA3) && (!defined(_MSC_VER) || defined(__clang__))
                {
                    const poly8x16_t vk0 = neon_dup_p8(mc.k0[r]);
                    const uint8x16_t q0_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
                    const uint8x16_t q0_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
                    const poly8x16_t vk1 = neon_dup_p8(mc.k1[r]);
                    const uint8x16_t q1_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
                    const uint8x16_t q1_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
                    c0_lo[r] = veor3q_u8(c0_lo[r], q0_lo, q1_lo);
                    c0_hi[r] = veor3q_u8(c0_hi[r], q0_hi, q1_hi);
                    const poly8x16_t vk2 = neon_dup_p8(mc.k2[r]);
                    const uint8x16_t q2_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa01), vget_low_p8(vk2)));
                    const uint8x16_t q2_hi = vreinterpretq_u8_p16(vmull_high_p8(pa01, vk2));
                    c1_lo[r] = veor3q_u8(c1_lo[r], q0_lo, q2_lo);
                    c1_hi[r] = veor3q_u8(c1_hi[r], q0_hi, q2_hi);
                }
#else
                {
                    const poly8x16_t vk0 = neon_dup_p8(mc.k0[r]);
                    const uint8x16_t q_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
                    const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
                    c0_lo[r] = veorq_u8(c0_lo[r], q_lo);
                    c0_hi[r] = veorq_u8(c0_hi[r], q_hi);
                    c1_lo[r] = veorq_u8(c1_lo[r], q_lo);
                    c1_hi[r] = veorq_u8(c1_hi[r], q_hi);
                }
                {
                    const poly8x16_t vk1 = neon_dup_p8(mc.k1[r]);
                    const uint8x16_t q_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
                    const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
                    c0_lo[r] = veorq_u8(c0_lo[r], q_lo);
                    c0_hi[r] = veorq_u8(c0_hi[r], q_hi);
                }
                {
                    const poly8x16_t vk2 = neon_dup_p8(mc.k2[r]);
                    const uint8x16_t q_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa01), vget_low_p8(vk2)));
                    const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa01, vk2));
                    c1_lo[r] = veorq_u8(c1_lo[r], q_lo);
                    c1_hi[r] = veorq_u8(c1_hi[r], q_hi);
                }
#endif
                NEON_PIN_VEC(c0_lo[r]);
                NEON_PIN_VEC(c0_hi[r]);
                NEON_PIN_VEC(c1_lo[r]);
                NEON_PIN_VEC(c1_hi[r]);
                NEON_SCHED_BARRIER();
            }
        }
        NEON_SCHED_BARRIER();
        const NibblePair* red_p = &tbl_base[0x1Du];
        NEON_PIN_PTR(red_p);
        const uint8x16_t red_lo = vld1q_u8(red_p->lo);
        const uint8x16_t red_hi = vld1q_u8(red_p->hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
#if defined(__GNUC__) && !defined(__clang__)
            NEON_PIN_VEC(c0_lo[r]);
            NEON_PIN_VEC(c0_hi[r]);
#endif
            uint8x16_t res0 = neon_reduce_pmull_p8(c0_lo[r], c0_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) {
                res0 = veorq_u8(res0, vld1q_u8(d0[r] + cur));
            }
            vst1q_u8(d0[r] + cur, res0);
#if defined(__GNUC__) && !defined(__clang__)
            NEON_PIN_VEC(c1_lo[r]);
            NEON_PIN_VEC(c1_hi[r]);
#endif
            uint8x16_t res1 = neon_reduce_pmull_p8(c1_lo[r], c1_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) {
                res1 = veorq_u8(res1, vld1q_u8(d1[r] + cur));
            }
            vst1q_u8(d1[r] + cur, res1);
            NEON_SCHED_BARRIER();
        }
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint16_t acc[Rows];
        for (int r = 0; r < Rows; ++r) {
            acc[r] = accumulate ? local_gf16_pack(d0[r][cur], d1[r][cur]) : uint16_t{0u};
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const Mat16Col<Rows>& mc = cols[ci];
            const uint16_t xv = local_gf16_pack(sp0_b[mc.col][cur], sp1_b[mc.col][cur]);
            for (int r = 0; r < Rows; ++r) {
                if (mc.raw[r] != 0u) {
                    acc[r] = static_cast<uint16_t>(acc[r] ^ gf16_mul_lut(xv, mc.raw[r]));
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            d0[r][cur] = local_gf16_lo(acc[r]);
            d1[r][cur] = local_gf16_hi(acc[r]);
        }
    }
}

template <int Rows>
inline void neon_matmul_gf16_run_panel(uint8_t* d0[Rows],
                                       uint8_t* d1[Rows],
                                       const uint8_t* const* sp0_b,
                                       const uint8_t* const* sp1_b,
                                       const uint16_t* mat,
                                       size_t mat_stride,
                                       uint32_t ccnt,
                                       size_t sb,
                                       size_t len,
                                       bool accumulate) noexcept {
    Mat16Col<Rows> cols[kMatmulSrcBatch];
    uint32_t num_active = 0u;
    for (uint32_t j = 0u; j < ccnt; ++j) {
        Mat16Col<Rows>& mc = cols[num_active];
        uint16_t any = 0u;
        for (int r = 0; r < Rows; ++r) {
            const uint16_t c = mat[static_cast<size_t>(r) * mat_stride + j];
            mc.raw[r] = c;
            const uint8_t w0 = local_gf16_lo(c);
            const uint8_t w1 = local_gf16_hi(c);
            mc.k0[r] = w0;
            mc.k1[r] = kNibbleTbl.alpha_mul[w1];
            mc.k2[r] = static_cast<uint8_t>(w0 ^ w1);
            any = static_cast<uint16_t>(any | c);
        }
        if (any != 0u) {
            mc.col = static_cast<uint8_t>(j);
            ++num_active;
        }
    }
    if (num_active == 0u) {
        if (!accumulate) {
            for (int r = 0; r < Rows; ++r) {
                std::memset(d0[r] + sb, 0, len);
                std::memset(d1[r] + sb, 0, len);
            }
        }
        return;
    }
    neon_matmul_gf16_panel<Rows>(d0, d1, sp0_b, sp1_b, cols, num_active, sb, len, accumulate);
}

void neon_matmul_gf16(PlaneRows dsts,
                      uint32_t num_dst,
                      ConstPlaneRows srcs,
                      uint32_t num_src,
                      const uint16_t* mat_row_major,
                      size_t byte_begin,
                      size_t byte_end,
                      bool accumulate) noexcept {
    if (byte_begin >= byte_end || num_dst == 0u) return;
    if (num_src == 0u) {
        if (!accumulate) {
            const size_t nbytes = byte_end - byte_begin;
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memset(pr_mut(dsts, 0u, r) + byte_begin, 0, nbytes);
                std::memset(pr_mut(dsts, 1u, r) + byte_begin, 0, nbytes);
            }
        }
        return;
    }
    constexpr size_t kSlab = SERVAL_NEON_GF16_SLAB;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t ccnt = min_u32(kMatmulSrcBatch, num_src - cb);
            const bool acc = accumulate || (cb > 0u);
            const uint8_t* sp0_b[kMatmulSrcBatch];
            const uint8_t* sp1_b[kMatmulSrcBatch];
            for (uint32_t j = 0u; j < ccnt; ++j) {
                sp0_b[j] = pr_const(srcs, 0u, cb + j);
                sp1_b[j] = pr_const(srcs, 1u, cb + j);
            }
            uint32_t r0 = 0u;
            // NR=5 (26/32 Q-regs, 28/32 in epilogue -> 0 Q-reg spills on both armv8-a & +sha3;
            // skip NR=5 when exactly 8 rows remain so 8 rows runs 4+4 in 2 passes instead of 5+2+1).
            for (; num_dst - r0 >= 5u && (num_dst - r0) != 8u; r0 += 5u) {
                uint8_t* d0[5] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u),
                                  pr_mut(dsts, 0u, r0 + 2u), pr_mut(dsts, 0u, r0 + 3u),
                                  pr_mut(dsts, 0u, r0 + 4u)};
                uint8_t* d1[5] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u),
                                  pr_mut(dsts, 1u, r0 + 2u), pr_mut(dsts, 1u, r0 + 3u),
                                  pr_mut(dsts, 1u, r0 + 4u)};
                neon_matmul_gf16_run_panel<5>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 4u; r0 += 4u) {
                uint8_t* d0[4] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u),
                                  pr_mut(dsts, 0u, r0 + 2u), pr_mut(dsts, 0u, r0 + 3u)};
                uint8_t* d1[4] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u),
                                  pr_mut(dsts, 1u, r0 + 2u), pr_mut(dsts, 1u, r0 + 3u)};
                neon_matmul_gf16_run_panel<4>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                uint8_t* d0[2] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u)};
                uint8_t* d1[2] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u)};
                neon_matmul_gf16_run_panel<2>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
                uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
                neon_matmul_gf16_run_panel<1>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            cb += ccnt;
        }
        sb += len;
    }
}

}  // namespace SERVAL_NEON_INTERNAL_NS
}  // namespace
}  // namespace serval
