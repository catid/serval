// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure 128-bit WebAssembly SIMD128 (`<wasm_simd128.h>` `i8x16.swizzle` split-nibble LUT +
// single-instruction `u8x16.shr_u` high-nibble extraction) 9-slot compute kernels for Serval.
//
// Microarchitecture & ISA-isolation guarantees:
//   - Compiled strictly with `-msimd128` in per-TU isolation (`WASM_SIMD128` manifest tier).
//   - All helpers, tables, and templates live inside an anonymous namespace
//     (zero weak/COMDAT symbols, zero `.init_array` static constructors, zero float ops).
//   - Zero heap allocations, zero exceptions, zero RTTI, zero STL containers.

#if defined(__wasm__) && (defined(SERVAL_HAS_WASM_SIMD128_KERNELS) || defined(__wasm_simd128__))

#if !defined(__wasm_simd128__)
# error "src/internal/kernels/wasm_simd128_kernels.cpp must be compiled with -msimd128"
#endif

#include "internal/kernels/kernels.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <wasm_simd128.h>

namespace serval {

namespace {
#if defined(__GNUC__) || defined(__clang__)
# define SERVAL_LOC_LAMBDA_INLINE __attribute__((always_inline))
#elif defined(_MSC_VER)
# define SERVAL_LOC_LAMBDA_INLINE [[msvc::forceinline]]
#else
# define SERVAL_LOC_LAMBDA_INLINE
#endif



// ============================================================================
// 0. Strictly Private Tables, Barriers & Scalar Helpers (Zero COMDAT!)
// ============================================================================

#if defined(_MSC_VER)
# define WASM_PIN_PTR(p) ((void)0)
# define WASM_PIN_VEC(v) ((void)0)
#else
# define WASM_PIN_PTR(p) ((void)0)
# define WASM_PIN_VEC(v) ((void)0)
#endif
inline constexpr uint8_t kLocalAlpha = 0x20u;

static_assert(kLocalAlpha == kTowerAlpha);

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

constexpr NibbleTable256 make_local_nibble_table() noexcept {
    NibbleTable256 t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        for (uint32_t n = 0u; n < 16u; ++n) {
            t.entry[c].lo[n] = local_gf8_mul_slow(static_cast<uint8_t>(c), static_cast<uint8_t>(n));
            t.entry[c].hi[n] =
                local_gf8_mul_slow(static_cast<uint8_t>(c), static_cast<uint8_t>(n << 4u));
        }
        t.alpha_mul[c] = local_gf8_mul_slow(kLocalAlpha, static_cast<uint8_t>(c));
    }
    return t;
}

static constexpr NibbleTable256 kNibbleTbl = make_local_nibble_table();

SERVAL_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

SERVAL_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

SERVAL_FORCE_INLINE void safe_copy(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    if (dst != src && len > 0u) {
        std::memcpy(dst, src, len);
    }
}

SERVAL_FORCE_INLINE uint8_t gf8_mul_lut(uint8_t c, uint8_t x) noexcept {
    const NibblePair& np = kNibbleTbl.entry[c];
    return static_cast<uint8_t>(np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
}

SERVAL_FORCE_INLINE uint16_t gf16_mul_lut(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = local_gf16_lo(a);
    const uint8_t a1 = local_gf16_hi(a);
    const uint8_t b0 = local_gf16_lo(b);
    const uint8_t b1 = local_gf16_hi(b);
    const uint8_t p0 = gf8_mul_lut(a0, b0);
    const uint8_t p1 = kNibbleTbl.alpha_mul[gf8_mul_lut(a1, b1)];
    const uint8_t p2 = gf8_mul_lut(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return local_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

SERVAL_FORCE_INLINE uint16_t gf16_mul_beta_lut(uint16_t x) noexcept {
    const uint8_t x0 = local_gf16_lo(x);
    const uint8_t x1 = local_gf16_hi(x);
    const uint8_t r0 = kNibbleTbl.alpha_mul[kNibbleTbl.alpha_mul[x1]];
    const uint8_t r1 = kNibbleTbl.alpha_mul[static_cast<uint8_t>(x0 ^ x1)];
    return local_gf16_pack(r0, r1);
}

SERVAL_FORCE_INLINE uint32_t gf32_mul_lut(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = local_gf32_lo16(a);
    const uint16_t a1 = local_gf32_hi16(a);
    const uint16_t b0 = local_gf32_lo16(b);
    const uint16_t b1 = local_gf32_hi16(b);
    const uint16_t p0 = gf16_mul_lut(a0, b0);
    const uint16_t p1 = gf16_mul_beta_lut(gf16_mul_lut(a1, b1));
    const uint16_t p2 =
        gf16_mul_lut(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return local_gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

struct LocalTw16 {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    uint8_t is_sub;
};

SERVAL_FORCE_INLINE LocalTw16 make_local_tw16(uint16_t w) noexcept {
    const uint8_t w0 = local_gf16_lo(w);
    const uint8_t w1 = local_gf16_hi(w);
    return LocalTw16{w0, kNibbleTbl.alpha_mul[w1], static_cast<uint8_t>(w0 ^ w1),
                     static_cast<uint8_t>(w1 == 0u ? 1u : 0u)};
}

struct alignas(16) LocalTw32 {
    uint8_t k[16];  // m0.{k0,k1,k2}, m1.{k0,k1,k2}, m2.{k0,k1,k2}
};

SERVAL_FORCE_INLINE LocalTw32 make_local_tw32(uint32_t w) noexcept {
    const uint16_t w0 = local_gf32_lo16(w);
    const uint16_t w1 = local_gf32_hi16(w);
    const LocalTw16 m0 = make_local_tw16(w0);
    const LocalTw16 m1 = make_local_tw16(gf16_mul_beta_lut(w1));
    const LocalTw16 m2 = make_local_tw16(static_cast<uint16_t>(w0 ^ w1));
    return LocalTw32{{
        m0.k0, m0.k1, m0.k2,
        m1.k0, m1.k1, m1.k2,
        m2.k0, m2.k1, m2.k2,
        0u, 0u, 0u, 0u, 0u, 0u, 0u,
    }};
}

SERVAL_FORCE_INLINE uint8_t* pr_mut(const PlaneRows& pr,
                                     uint32_t plane,
                                     uint32_t row) noexcept {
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

SERVAL_FORCE_INLINE v128_t nibble_swizzle(v128_t tbl, v128_t idx) noexcept {
#if defined(SERVAL_WASM_RELAXED_SIMD) && defined(__wasm_relaxed_simd__)
    return wasm_i8x16_relaxed_swizzle(tbl, idx);
#else
    return wasm_i8x16_swizzle(tbl, idx);
#endif
}

SERVAL_FORCE_INLINE v128_t load_16b_aligned(const uint8_t* ptr) noexcept {
    return wasm_v128_load(static_cast<const void*>(ptr));
}

SERVAL_FORCE_INLINE v128_t gf8_mul_vec(v128_t x,
                                         v128_t lo_tbl,
                                         v128_t hi_tbl,
                                         v128_t mask_0f) noexcept {
    const v128_t lo_n = wasm_v128_and(x, mask_0f);
    const v128_t hi_n = wasm_u8x16_shr(x, 4);
    return wasm_v128_xor(nibble_swizzle(lo_tbl, lo_n), nibble_swizzle(hi_tbl, hi_n));
}

// Ultra-low-pressure 1-table-at-a-time nibble MAC helpers:
// Loads single-use lo/hi directly so destructive pshufb consumes the table reg
// in-place (zero movdqa copies and <= 11 XMMs live even with 8 data XMMs!).
SERVAL_FORCE_INLINE void gf8_mac1_1tbl(v128_t& a0,
                                        v128_t x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        v128_t mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    WASM_PIN_PTR(e);
    {
        const v128_t lo = load_16b_aligned(e->lo);
        const v128_t t = nibble_swizzle(lo, wasm_v128_and(x, mask_0f));
        a0 = wasm_v128_xor(a0, t);
        WASM_PIN_VEC(a0);
    }
    WASM_PIN_PTR(e);
    {
        const v128_t hi = load_16b_aligned(e->hi);
        const v128_t t = nibble_swizzle(hi, wasm_u8x16_shr(x, 4));
        a0 = wasm_v128_xor(a0, t);
        WASM_PIN_VEC(a0);
    }
}

SERVAL_FORCE_INLINE void gf8_mac2_1tbl(v128_t& a0,
                                        v128_t& a1,
                                        v128_t x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        v128_t mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    WASM_PIN_PTR(e);
    {
        const v128_t lo = load_16b_aligned(e->lo);
        const v128_t t = nibble_swizzle(lo, wasm_v128_and(x, mask_0f));
        a0 = wasm_v128_xor(a0, t);
        a1 = wasm_v128_xor(a1, t);
        WASM_PIN_VEC(a0);
        WASM_PIN_VEC(a1);
    }
    WASM_PIN_PTR(e);
    {
        const v128_t hi = load_16b_aligned(e->hi);
        const v128_t t = nibble_swizzle(hi, wasm_u8x16_shr(x, 4));
        a0 = wasm_v128_xor(a0, t);
        a1 = wasm_v128_xor(a1, t);
        WASM_PIN_VEC(a0);
        WASM_PIN_VEC(a1);
    }
}

SERVAL_FORCE_INLINE void gf8_mac4_1tbl(v128_t& a0,
                                        v128_t& a1,
                                        v128_t& a2,
                                        v128_t& a3,
                                        v128_t x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        v128_t mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    WASM_PIN_PTR(e);
    {
        const v128_t lo = load_16b_aligned(e->lo);
        const v128_t t = nibble_swizzle(lo, wasm_v128_and(x, mask_0f));
        a0 = wasm_v128_xor(a0, t);
        a1 = wasm_v128_xor(a1, t);
        a2 = wasm_v128_xor(a2, t);
        a3 = wasm_v128_xor(a3, t);
        WASM_PIN_VEC(a0);
        WASM_PIN_VEC(a1);
        WASM_PIN_VEC(a2);
        WASM_PIN_VEC(a3);
    }
    WASM_PIN_PTR(e);
    {
        const v128_t hi = load_16b_aligned(e->hi);
        const v128_t t = nibble_swizzle(hi, wasm_u8x16_shr(x, 4));
        a0 = wasm_v128_xor(a0, t);
        a1 = wasm_v128_xor(a1, t);
        a2 = wasm_v128_xor(a2, t);
        a3 = wasm_v128_xor(a3, t);
        WASM_PIN_VEC(a0);
        WASM_PIN_VEC(a1);
        WASM_PIN_VEC(a2);
        WASM_PIN_VEC(a3);
    }
}

// ============================================================================
// 1. Contiguous Vector Primitives
// ============================================================================

SERVAL_NOINLINE void wasm_simd128_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const v128_t s0 = wasm_v128_load(static_cast<const void*>(src + i));
        const v128_t s1 = wasm_v128_load(static_cast<const void*>(src + i + 16u));
        const v128_t s2 = wasm_v128_load(static_cast<const void*>(src + i + 32u));
        const v128_t s3 = wasm_v128_load(static_cast<const void*>(src + i + 48u));
        const v128_t d0 = wasm_v128_load(static_cast<const void*>(dst + i));
        const v128_t d1 = wasm_v128_load(static_cast<const void*>(dst + i + 16u));
        const v128_t d2 = wasm_v128_load(static_cast<const void*>(dst + i + 32u));
        const v128_t d3 = wasm_v128_load(static_cast<const void*>(dst + i + 48u));
        wasm_v128_store(static_cast<void*>(dst + i), wasm_v128_xor(d0, s0));
        wasm_v128_store(static_cast<void*>(dst + i + 16u), wasm_v128_xor(d1, s1));
        wasm_v128_store(static_cast<void*>(dst + i + 32u), wasm_v128_xor(d2, s2));
        wasm_v128_store(static_cast<void*>(dst + i + 48u), wasm_v128_xor(d3, s3));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const v128_t s = wasm_v128_load(static_cast<const void*>(src + i));
        const v128_t d = wasm_v128_load(static_cast<const void*>(dst + i));
        wasm_v128_store(static_cast<void*>(dst + i), wasm_v128_xor(d, s));
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

SERVAL_NOINLINE void wasm_simd128_scale_gf8(uint8_t* dst,
                                      const uint8_t* src,
                                      uint8_t c,
                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(dst, src, nbytes);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[c];
    const v128_t lo_tbl = load_16b_aligned(np.lo);
    const v128_t hi_tbl = load_16b_aligned(np.hi);
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const v128_t v0 = wasm_v128_load(static_cast<const void*>(src + i));
        const v128_t v1 = wasm_v128_load(static_cast<const void*>(src + i + 16u));
        wasm_v128_store(static_cast<void*>(dst + i),
                         gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        wasm_v128_store(static_cast<void*>(dst + i + 16u),
                         gf8_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const v128_t v0 = wasm_v128_load(static_cast<const void*>(src + i));
        wasm_v128_store(static_cast<void*>(dst + i),
                         gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
    }
}

SERVAL_NOINLINE void wasm_simd128_mul_add_gf8(uint8_t* dst,
                                        const uint8_t* src,
                                        uint8_t c,
                                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        wasm_simd128_xor_buf(dst, src, nbytes);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[c];
    const v128_t lo_tbl = load_16b_aligned(np.lo);
    const v128_t hi_tbl = load_16b_aligned(np.hi);
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const v128_t s0 = wasm_v128_load(static_cast<const void*>(src + i));
        const v128_t s1 = wasm_v128_load(static_cast<const void*>(src + i + 16u));
        const v128_t d0 = wasm_v128_load(static_cast<const void*>(dst + i));
        const v128_t d1 = wasm_v128_load(static_cast<const void*>(dst + i + 16u));
        wasm_v128_store(static_cast<void*>(dst + i),
                         wasm_v128_xor(d0, gf8_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
        wasm_v128_store(static_cast<void*>(dst + i + 16u),
                         wasm_v128_xor(d1, gf8_mul_vec(s1, lo_tbl, hi_tbl, mask_0f)));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const v128_t s0 = wasm_v128_load(static_cast<const void*>(src + i));
        const v128_t d0 = wasm_v128_load(static_cast<const void*>(dst + i));
        wasm_v128_store(static_cast<void*>(dst + i),
                         wasm_v128_xor(d0, gf8_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
    }
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(dst[i] ^ np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
    }
}

SERVAL_NOINLINE_NOVEC void scale_gf16_tail(uint8_t* d0,
                                            uint8_t* d1,
                                            const uint8_t* s0,
                                            const uint8_t* s1,
                                            LocalTw16 tw,
                                            size_t i,
                                            size_t nbytes) noexcept {
    for (; i < nbytes; ++i) {
        const uint8_t a0 = s0[i];
        const uint8_t a1 = s1[i];
        const uint8_t p0 = gf8_mul_lut(tw.k0, a0);
        const uint8_t p1 = gf8_mul_lut(tw.k1, a1);
        const uint8_t p2 = gf8_mul_lut(tw.k2, static_cast<uint8_t>(a0 ^ a1));
        d0[i] = static_cast<uint8_t>(p0 ^ p1);
        d1[i] = static_cast<uint8_t>(p0 ^ p2);
    }
}

SERVAL_NOINLINE void wasm_simd128_scale_gf16_general(uint8_t* d0,
                                               uint8_t* d1,
                                               const uint8_t* s0,
                                               const uint8_t* s1,
                                               LocalTw16 tw,
                                               size_t nbytes) noexcept {
    const v128_t lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const v128_t hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const v128_t lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const v128_t hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const v128_t lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const v128_t hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const v128_t a0 = wasm_v128_load(static_cast<const void*>(s0 + i));
        const v128_t a1 = wasm_v128_load(static_cast<const void*>(s1 + i));
        const v128_t vs = wasm_v128_xor(a0, a1);
        const v128_t p0 = gf8_mul_vec(a0, lo0, hi0, mask_0f);
        const v128_t p1 = gf8_mul_vec(a1, lo1, hi1, mask_0f);
        wasm_v128_store(static_cast<void*>(d0 + i), wasm_v128_xor(p0, p1));
        const v128_t p2 = gf8_mul_vec(vs, lo2, hi2, mask_0f);
        wasm_v128_store(static_cast<void*>(d1 + i), wasm_v128_xor(p0, p2));
    }
    if (i < nbytes) {
        scale_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void wasm_simd128_scale_gf16(uint8_t* d0,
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
    const LocalTw16 tw = make_local_tw16(c);
    if (tw.is_sub != 0u) {
        wasm_simd128_scale_gf8(d0, s0, tw.k0, nbytes);
        wasm_simd128_scale_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    wasm_simd128_scale_gf16_general(d0, d1, s0, s1, tw, nbytes);
}

SERVAL_NOINLINE_NOVEC void mul_add_gf16_tail(uint8_t* d0,
                                              uint8_t* d1,
                                              const uint8_t* s0,
                                              const uint8_t* s1,
                                              LocalTw16 tw,
                                              size_t i,
                                              size_t nbytes) noexcept {
    for (; i < nbytes; ++i) {
        const uint8_t a0 = s0[i];
        const uint8_t a1 = s1[i];
        const uint8_t p0 = gf8_mul_lut(tw.k0, a0);
        const uint8_t p1 = gf8_mul_lut(tw.k1, a1);
        const uint8_t p2 = gf8_mul_lut(tw.k2, static_cast<uint8_t>(a0 ^ a1));
        d0[i] = static_cast<uint8_t>(d0[i] ^ p0 ^ p1);
        d1[i] = static_cast<uint8_t>(d1[i] ^ p0 ^ p2);
    }
}

SERVAL_NOINLINE void wasm_simd128_mul_add_gf16_general(uint8_t* d0,
                                                 uint8_t* d1,
                                                 const uint8_t* s0,
                                                 const uint8_t* s1,
                                                 LocalTw16 tw,
                                                 size_t nbytes) noexcept {
    const v128_t lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const v128_t hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const v128_t lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const v128_t hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const v128_t lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const v128_t hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const v128_t a0 = wasm_v128_load(static_cast<const void*>(s0 + i));
        const v128_t a1 = wasm_v128_load(static_cast<const void*>(s1 + i));
        const v128_t vs = wasm_v128_xor(a0, a1);
        const v128_t p0 = gf8_mul_vec(a0, lo0, hi0, mask_0f);
        const v128_t p1 = gf8_mul_vec(a1, lo1, hi1, mask_0f);
        const v128_t cur0 = wasm_v128_load(static_cast<const void*>(d0 + i));
        wasm_v128_store(static_cast<void*>(d0 + i),
                         wasm_v128_xor(cur0, wasm_v128_xor(p0, p1)));
        const v128_t p2 = gf8_mul_vec(vs, lo2, hi2, mask_0f);
        const v128_t cur1 = wasm_v128_load(static_cast<const void*>(d1 + i));
        wasm_v128_store(static_cast<void*>(d1 + i),
                         wasm_v128_xor(cur1, wasm_v128_xor(p0, p2)));
    }
    if (i < nbytes) {
        mul_add_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void wasm_simd128_mul_add_gf16(uint8_t* d0,
                        uint8_t* d1,
                        const uint8_t* s0,
                        const uint8_t* s1,
                        uint16_t c,
                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        wasm_simd128_xor_buf(d0, s0, nbytes);
        wasm_simd128_xor_buf(d1, s1, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(c);
    if (tw.is_sub != 0u) {
        wasm_simd128_mul_add_gf8(d0, s0, tw.k0, nbytes);
        wasm_simd128_mul_add_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    wasm_simd128_mul_add_gf16_general(d0, d1, s0, s1, tw, nbytes);
}

// 9-step P0-free GF(2^32) direct-accumulation MAC (1 table at a time -> <= 11 XMMs peak!).
SERVAL_FORCE_INLINE void gf32_mac_lo_m0_m1(v128_t& a0,
                                            v128_t& a1,
                                            v128_t& a2,
                                            v128_t& a3,
                                            v128_t s0,
                                            v128_t s1,
                                            v128_t s2,
                                            v128_t s3,
                                            const uint8_t* twk,
                                            const NibblePair* tbl_base,
                                            v128_t mask_0f) noexcept {
    WASM_PIN_PTR(twk);
    gf8_mac4_1tbl(a0, a1, a2, a3, s0, tbl_base, twk[0], mask_0f);
    WASM_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a2, s1, tbl_base, twk[1], mask_0f);
    WASM_PIN_PTR(twk);
    gf8_mac2_1tbl(a1, a3, wasm_v128_xor(s0, s1), tbl_base, twk[2], mask_0f);
    WASM_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a1, s2, tbl_base, twk[3], mask_0f);
    WASM_PIN_PTR(twk);
    gf8_mac1_1tbl(a0, s3, tbl_base, twk[4], mask_0f);
    WASM_PIN_PTR(twk);
    gf8_mac1_1tbl(a1, wasm_v128_xor(s2, s3), tbl_base, twk[5], mask_0f);
}

SERVAL_FORCE_INLINE void gf32_mac_hi_m2(v128_t& a2,
                                         v128_t& a3,
                                         v128_t sum0,
                                         v128_t sum1,
                                         const uint8_t* twk,
                                         const NibblePair* tbl_base,
                                         v128_t mask_0f) noexcept {
    WASM_PIN_PTR(twk);
    gf8_mac2_1tbl(a2, a3, sum0, tbl_base, twk[6], mask_0f);
    WASM_PIN_PTR(twk);
    gf8_mac1_1tbl(a2, sum1, tbl_base, twk[7], mask_0f);
    WASM_PIN_PTR(twk);
    gf8_mac1_1tbl(a3, wasm_v128_xor(sum0, sum1), tbl_base, twk[8], mask_0f);
}

SERVAL_NOINLINE_NOVEC void scale_gf32_tail_slab(const PlaneSlab& d,
                                                 size_t od,
                                                 const ConstPlaneSlab& s,
                                                 size_t os,
                                                 uint32_t c,
                                                 size_t i,
                                                 size_t nbytes) noexcept {
    for (; i < nbytes; ++i) {
        const uint32_t v =
            local_gf32_pack4(s.p[0][os + i], s.p[1][os + i], s.p[2][os + i], s.p[3][os + i]);
        const uint32_t r = gf32_mul_lut(v, c);
        d.p[0][od + i] = static_cast<uint8_t>(r & 0xFFu);
        d.p[1][od + i] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
        d.p[2][od + i] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
        d.p[3][od + i] = static_cast<uint8_t>(r >> 24u);
    }
}

SERVAL_NOINLINE_NOVEC void mul_add_gf32_tail_slab(const PlaneSlab& d,
                                                   size_t od,
                                                   const ConstPlaneSlab& s,
                                                   size_t os,
                                                   uint32_t c,
                                                   size_t i,
                                                   size_t nbytes) noexcept {
    for (; i < nbytes; ++i) {
        const uint32_t v =
            local_gf32_pack4(s.p[0][os + i], s.p[1][os + i], s.p[2][os + i], s.p[3][os + i]);
        const uint32_t r = gf32_mul_lut(v, c);
        d.p[0][od + i] = static_cast<uint8_t>(d.p[0][od + i] ^ static_cast<uint8_t>(r & 0xFFu));
        d.p[1][od + i] =
            static_cast<uint8_t>(d.p[1][od + i] ^ static_cast<uint8_t>((r >> 8u) & 0xFFu));
        d.p[2][od + i] =
            static_cast<uint8_t>(d.p[2][od + i] ^ static_cast<uint8_t>((r >> 16u) & 0xFFu));
        d.p[3][od + i] = static_cast<uint8_t>(d.p[3][od + i] ^ static_cast<uint8_t>(r >> 24u));
    }
}

SERVAL_NOINLINE void wasm_simd128_scale_gf32_general_slab(const PlaneSlab& d,
                                                    size_t od,
                                                    const ConstPlaneSlab& s,
                                                    size_t os,
                                                    const LocalTw32* tw,
                                                    uint32_t c,
                                                    size_t nbytes) noexcept {
    uint8_t* d0 = d.p[0] + od;
    uint8_t* d1 = d.p[1] + od;
    uint8_t* d2 = d.p[2] + od;
    uint8_t* d3 = d.p[3] + od;
    const uint8_t* s0p = s.p[0] + os;
    const uint8_t* s1p = s.p[1] + os;
    const uint8_t* s2p = s.p[2] + os;
    const uint8_t* s3p = s.p[3] + os;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        WASM_PIN_PTR(twk);
        v128_t s0 = wasm_v128_load(static_cast<const void*>(s0p + i));
        v128_t s1 = wasm_v128_load(static_cast<const void*>(s1p + i));
        v128_t s2 = wasm_v128_load(static_cast<const void*>(s2p + i));
        v128_t s3 = wasm_v128_load(static_cast<const void*>(s3p + i));
        v128_t a0 = wasm_i8x16_splat(0);
        v128_t a1 = wasm_i8x16_splat(0);
        v128_t a2 = wasm_i8x16_splat(0);
        v128_t a3 = wasm_i8x16_splat(0);
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        wasm_v128_store(static_cast<void*>(d0 + i), a0);
        wasm_v128_store(static_cast<void*>(d1 + i), a1);
        s0 = wasm_v128_xor(s0, s2);
        s1 = wasm_v128_xor(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        wasm_v128_store(static_cast<void*>(d2 + i), a2);
        wasm_v128_store(static_cast<void*>(d3 + i), a3);
    }
    if (i < nbytes) {
        scale_gf32_tail_slab(d, od, s, os, c, i, nbytes);
    }
}

void wasm_simd128_scale_gf32_slab(const PlaneSlab& d,
                           size_t od,
                           const ConstPlaneSlab& s,
                           size_t os,
                           uint32_t c,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(d.p[q] + od, 0, nbytes);
        return;
    }
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            safe_copy(d.p[q] + od, s.p[q] + os, nbytes);
        }
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) wasm_simd128_scale_gf8(d.p[q] + od, s.p[q] + os, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        wasm_simd128_scale_gf16(d.p[0] + od, d.p[1] + od, s.p[0] + os, s.p[1] + os, c16, nbytes);
        wasm_simd128_scale_gf16(d.p[2] + od, d.p[3] + od, s.p[2] + os, s.p[3] + os, c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    wasm_simd128_scale_gf32_general_slab(d, od, s, os, &tw, c, nbytes);
}

void wasm_simd128_scale_gf32(uint8_t* const d[4],
                      const uint8_t* const s[4],
                      uint32_t c,
                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const PlaneSlab ds{{d[0], d[1], d[2], d[3]}, 0u};
    const ConstPlaneSlab ss{{s[0], s[1], s[2], s[3]}, 0u};
    wasm_simd128_scale_gf32_slab(ds, 0u, ss, 0u, c, nbytes);
}

SERVAL_NOINLINE void wasm_simd128_mul_add_gf32_general_slab(const PlaneSlab& d,
                                                      size_t od,
                                                      const ConstPlaneSlab& s,
                                                      size_t os,
                                                      const LocalTw32* tw,
                                                      uint32_t c,
                                                      size_t nbytes) noexcept {
    uint8_t* d0 = d.p[0] + od;
    uint8_t* d1 = d.p[1] + od;
    uint8_t* d2 = d.p[2] + od;
    uint8_t* d3 = d.p[3] + od;
    const uint8_t* s0p = s.p[0] + os;
    const uint8_t* s1p = s.p[1] + os;
    const uint8_t* s2p = s.p[2] + os;
    const uint8_t* s3p = s.p[3] + os;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        WASM_PIN_PTR(twk);
        v128_t s0 = wasm_v128_load(static_cast<const void*>(s0p + i));
        v128_t s1 = wasm_v128_load(static_cast<const void*>(s1p + i));
        v128_t s2 = wasm_v128_load(static_cast<const void*>(s2p + i));
        v128_t s3 = wasm_v128_load(static_cast<const void*>(s3p + i));
        v128_t a0 = wasm_v128_load(static_cast<const void*>(d0 + i));
        v128_t a1 = wasm_v128_load(static_cast<const void*>(d1 + i));
        v128_t a2 = wasm_v128_load(static_cast<const void*>(d2 + i));
        v128_t a3 = wasm_v128_load(static_cast<const void*>(d3 + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        wasm_v128_store(static_cast<void*>(d0 + i), a0);
        wasm_v128_store(static_cast<void*>(d1 + i), a1);
        s0 = wasm_v128_xor(s0, s2);
        s1 = wasm_v128_xor(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        wasm_v128_store(static_cast<void*>(d2 + i), a2);
        wasm_v128_store(static_cast<void*>(d3 + i), a3);
    }
    if (i < nbytes) {
        mul_add_gf32_tail_slab(d, od, s, os, c, i, nbytes);
    }
}

void wasm_simd128_mul_add_gf32_slab(const PlaneSlab& d,
                             size_t od,
                             const ConstPlaneSlab& s,
                             size_t os,
                             uint32_t c,
                             size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) wasm_simd128_xor_buf(d.p[q] + od, s.p[q] + os, nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) wasm_simd128_mul_add_gf8(d.p[q] + od, s.p[q] + os, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        wasm_simd128_mul_add_gf16(d.p[0] + od, d.p[1] + od, s.p[0] + os, s.p[1] + os, c16, nbytes);
        wasm_simd128_mul_add_gf16(d.p[2] + od, d.p[3] + od, s.p[2] + os, s.p[3] + os, c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    wasm_simd128_mul_add_gf32_general_slab(d, od, s, os, &tw, c, nbytes);
}

void wasm_simd128_mul_add_gf32(uint8_t* const d[4],
                        const uint8_t* const s[4],
                        uint32_t c,
                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    const PlaneSlab ds{{d[0], d[1], d[2], d[3]}, 0u};
    const ConstPlaneSlab ss{{s[0], s[1], s[2], s[3]}, 0u};
    wasm_simd128_mul_add_gf32_slab(ds, 0u, ss, 0u, c, nbytes);
}

// ============================================================================
// 4. L2-Tiled Dense / Cauchy Matrix-Matrix Multiply (0 XMM Spills!)
// ============================================================================

inline constexpr uint32_t kMatmulSrcBatch = 32u;

template <int Rows>
struct MatmulGf8BatchCol {
    const uint8_t* src;
    const NibblePair* tbl[Rows];
    uint8_t c[Rows];
    uint8_t all_ge2;
};

template <int Rows>
SERVAL_NOINLINE void wasm_simd128_matmul_gf8_panel(uint8_t* const* dsts,
                                             const MatmulGf8BatchCol<Rows>* cols,
                                             uint32_t num_active,
                                             size_t offset,
                                             size_t len,
                                             bool accumulate) noexcept {
    static_assert(Rows >= 1 && Rows <= 4);
    auto unroll_r = []<typename Fn>(Fn&& fn) SERVAL_LOC_LAMBDA_INLINE {
        fn.template operator()<0>();
        if constexpr (Rows >= 2) fn.template operator()<1>();
        if constexpr (Rows >= 3) fn.template operator()<2>();
        if constexpr (Rows >= 4) fn.template operator()<3>();
    };
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t pos = 0u;
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        v128_t acc[Rows];
        if (accumulate) {
            unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                acc[r] = wasm_v128_load(static_cast<const void*>(dsts[r] + cur));
            });
        } else {
            unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                acc[r] = wasm_i8x16_splat(0);
            });
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf8BatchCol<Rows>& mc = cols[ci];
            const v128_t x = wasm_v128_load(static_cast<const void*>(mc.src + cur));
            const v128_t hi_n = wasm_u8x16_shr(x, 4);
            const v128_t lo_n = wasm_v128_and(x, mask_0f);
            if (mc.all_ge2 != 0u) {
                unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    const NibblePair* entry = mc.tbl[r];
                    WASM_PIN_PTR(entry);
                    const v128_t lo_tbl = load_16b_aligned(entry->lo);
                    acc[r] = wasm_v128_xor(acc[r], nibble_swizzle(lo_tbl, lo_n));
                    WASM_PIN_PTR(entry);
                    const v128_t hi_tbl = load_16b_aligned(entry->hi);
                    acc[r] = wasm_v128_xor(acc[r], nibble_swizzle(hi_tbl, hi_n));
                });
            } else {
                unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    const uint8_t c = mc.c[r];
                    if (c == 0u) return;
                    if (c == 1u) {
                        acc[r] = wasm_v128_xor(acc[r], x);
                    } else {
                        const NibblePair* entry = mc.tbl[r];
                        WASM_PIN_PTR(entry);
                        const v128_t lo_tbl = load_16b_aligned(entry->lo);
                        acc[r] = wasm_v128_xor(acc[r], nibble_swizzle(lo_tbl, lo_n));
                        WASM_PIN_PTR(entry);
                        const v128_t hi_tbl = load_16b_aligned(entry->hi);
                        acc[r] = wasm_v128_xor(acc[r], nibble_swizzle(hi_tbl, hi_n));
                    }
                });
            }
        }
        unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
            wasm_v128_store(static_cast<void*>(dsts[r] + cur), acc[r]);
        });
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint8_t acc[Rows];
        for (int r = 0; r < Rows; ++r) acc[r] = accumulate ? dsts[r][cur] : 0u;
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf8BatchCol<Rows>& mc = cols[ci];
            const uint8_t x = mc.src[cur];
            const uint8_t lo_n = static_cast<uint8_t>(x & 0x0Fu);
            const uint8_t hi_n = static_cast<uint8_t>(x >> 4u);
            for (int r = 0; r < Rows; ++r) {
                if (mc.c[r] != 0u) {
                    const NibblePair& np = *mc.tbl[r];
                    acc[r] = static_cast<uint8_t>(acc[r] ^ np.lo[lo_n] ^ np.hi[hi_n]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) dsts[r][cur] = acc[r];
    }
}

template <int Rows>
inline void wasm_simd128_matmul_gf8_run_panel(uint8_t* const* dsts,
                                       const uint8_t* const* srcs,
                                       uint32_t ccnt,
                                       const uint8_t* mat,
                                       size_t mat_stride,
                                       size_t sb_l2,
                                       size_t l2_len,
                                       bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    MatmulGf8BatchCol<Rows> cols[kMatmulSrcBatch];
    uint32_t num_active = 0u;
    for (uint32_t j = 0u; j < ccnt; ++j) {
        uint8_t any = 0u;
        uint8_t all_ge2 = 1u;
        uint8_t cv[Rows];
        for (int r = 0; r < Rows; ++r) {
            const uint8_t c = mat[static_cast<size_t>(r) * mat_stride + j];
            cv[r] = c;
            any = static_cast<uint8_t>(any | c);
            if (c < 2u) all_ge2 = 0u;
        }
        if (any == 0u) continue;
        MatmulGf8BatchCol<Rows>& mc = cols[num_active++];
        mc.src = srcs[j];
        mc.all_ge2 = all_ge2;
        for (int r = 0; r < Rows; ++r) {
            mc.c[r] = cv[r];
            mc.tbl[r] = &tbl_base[cv[r]];
        }
    }
    if (num_active == 0u) {
        if (!accumulate) {
            for (int r = 0; r < Rows; ++r) {
                std::memset(dsts[r] + sb_l2, 0, l2_len);
            }
        }
        return;
    }
    constexpr size_t kL1Slab = 512u;
    const size_t sb_end = sb_l2 + l2_len;
    for (size_t sb = sb_l2; sb < sb_end;) {
        const size_t len = min_sz(kL1Slab, sb_end - sb);
        wasm_simd128_matmul_gf8_panel<Rows>(dsts, cols, num_active, sb, len, accumulate);
        sb += len;
    }
}

SERVAL_NOINLINE void wasm_simd128_matmul_gf8_m1(uint8_t* SERVAL_RESTRICT dst_base,
                                         const uint8_t* const* srcs,
                                         uint32_t num_src,
                                         const uint8_t* coeffs,
                                         size_t byte_begin,
                                         size_t byte_end,
                                         bool accumulate) noexcept {
    constexpr size_t kTile = 2048u;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTile, byte_end - sb);
        uint8_t* const dp = dst_base + sb;
        bool wrote = accumulate;
        for (uint32_t j = 0u; j < num_src; ++j) {
            const uint8_t c = coeffs[j];
            if (c == 0u) continue;
            const uint8_t* const sp = srcs[j] + sb;
            size_t pos = 0u;
            if (c == 1u) {
                if (!wrote) {
                    std::memcpy(dp, sp, len);
                } else {
                    for (; pos + 32u <= len; pos += 32u) {
                        const v128_t x0 = wasm_v128_load(static_cast<const void*>(sp + pos));
                        const v128_t x1 = wasm_v128_load(static_cast<const void*>(sp + pos + 16u));
                        const v128_t d0 = wasm_v128_load(static_cast<const void*>(dp + pos));
                        const v128_t d1 = wasm_v128_load(static_cast<const void*>(dp + pos + 16u));
                        wasm_v128_store(static_cast<void*>(dp + pos), wasm_v128_xor(d0, x0));
                        wasm_v128_store(static_cast<void*>(dp + pos + 16u), wasm_v128_xor(d1, x1));
                    }
                    for (; pos + 16u <= len; pos += 16u) {
                        const v128_t x0 = wasm_v128_load(static_cast<const void*>(sp + pos));
                        const v128_t d0 = wasm_v128_load(static_cast<const void*>(dp + pos));
                        wasm_v128_store(static_cast<void*>(dp + pos), wasm_v128_xor(d0, x0));
                    }
                    for (; pos < len; ++pos) dp[pos] ^= sp[pos];
                }
                wrote = true;
                continue;
            }
            const NibblePair* entry = &tbl_base[c];
            WASM_PIN_PTR(entry);
            const v128_t lo_tbl = load_16b_aligned(entry->lo);
            const v128_t hi_tbl = load_16b_aligned(entry->hi);
            if (!wrote) {
                for (; pos + 32u <= len; pos += 32u) {
                    const v128_t x0 = wasm_v128_load(static_cast<const void*>(sp + pos));
                    const v128_t x1 = wasm_v128_load(static_cast<const void*>(sp + pos + 16u));
                    const v128_t lo0 = wasm_v128_and(x0, mask_0f);
                    const v128_t hi0 = wasm_u8x16_shr(x0, 4);
                    const v128_t lo1 = wasm_v128_and(x1, mask_0f);
                    const v128_t hi1 = wasm_u8x16_shr(x1, 4);
                    const v128_t p0 = wasm_v128_xor(nibble_swizzle(lo_tbl, lo0),
                                                     nibble_swizzle(hi_tbl, hi0));
                    const v128_t p1 = wasm_v128_xor(nibble_swizzle(lo_tbl, lo1),
                                                     nibble_swizzle(hi_tbl, hi1));
                    wasm_v128_store(static_cast<void*>(dp + pos), p0);
                    wasm_v128_store(static_cast<void*>(dp + pos + 16u), p1);
                }
                for (; pos + 16u <= len; pos += 16u) {
                    const v128_t x0 = wasm_v128_load(static_cast<const void*>(sp + pos));
                    const v128_t lo0 = wasm_v128_and(x0, mask_0f);
                    const v128_t hi0 = wasm_u8x16_shr(x0, 4);
                    const v128_t p0 = wasm_v128_xor(nibble_swizzle(lo_tbl, lo0),
                                                     nibble_swizzle(hi_tbl, hi0));
                    wasm_v128_store(static_cast<void*>(dp + pos), p0);
                }
                for (; pos < len; ++pos) {
                    const uint8_t x = sp[pos];
                    dp[pos] = static_cast<uint8_t>(entry->lo[x & 0x0Fu] ^ entry->hi[x >> 4u]);
                }
                wrote = true;
            } else {
                for (; pos + 32u <= len; pos += 32u) {
                    const v128_t x0 = wasm_v128_load(static_cast<const void*>(sp + pos));
                    const v128_t x1 = wasm_v128_load(static_cast<const void*>(sp + pos + 16u));
                    const v128_t lo0 = wasm_v128_and(x0, mask_0f);
                    const v128_t hi0 = wasm_u8x16_shr(x0, 4);
                    const v128_t lo1 = wasm_v128_and(x1, mask_0f);
                    const v128_t hi1 = wasm_u8x16_shr(x1, 4);
                    const v128_t p0 = wasm_v128_xor(nibble_swizzle(lo_tbl, lo0),
                                                     nibble_swizzle(hi_tbl, hi0));
                    const v128_t p1 = wasm_v128_xor(nibble_swizzle(lo_tbl, lo1),
                                                     nibble_swizzle(hi_tbl, hi1));
                    const v128_t d0 = wasm_v128_load(static_cast<const void*>(dp + pos));
                    const v128_t d1 = wasm_v128_load(static_cast<const void*>(dp + pos + 16u));
                    wasm_v128_store(static_cast<void*>(dp + pos), wasm_v128_xor(d0, p0));
                    wasm_v128_store(static_cast<void*>(dp + pos + 16u), wasm_v128_xor(d1, p1));
                }
                for (; pos + 16u <= len; pos += 16u) {
                    const v128_t x0 = wasm_v128_load(static_cast<const void*>(sp + pos));
                    const v128_t lo0 = wasm_v128_and(x0, mask_0f);
                    const v128_t hi0 = wasm_u8x16_shr(x0, 4);
                    const v128_t p0 = wasm_v128_xor(nibble_swizzle(lo_tbl, lo0),
                                                     nibble_swizzle(hi_tbl, hi0));
                    const v128_t d0 = wasm_v128_load(static_cast<const void*>(dp + pos));
                    wasm_v128_store(static_cast<void*>(dp + pos), wasm_v128_xor(d0, p0));
                }
                for (; pos < len; ++pos) {
                    const uint8_t x = sp[pos];
                    dp[pos] = static_cast<uint8_t>(dp[pos] ^ entry->lo[x & 0x0Fu] ^ entry->hi[x >> 4u]);
                }
            }
        }
        if (!wrote) {
            std::memset(dp, 0, len);
        }
        sb += len;
    }
}

void wasm_simd128_matmul_gf8(uint8_t* const* dsts,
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
    if (num_dst == 1u) {
        wasm_simd128_matmul_gf8_m1(dsts[0], srcs, num_src, mat_row_major, byte_begin, byte_end, accumulate);
        return;
    }
    constexpr size_t kL2Slab = 4096u;
    for (size_t sb_l2 = byte_begin; sb_l2 < byte_end;) {
        const size_t l2_len = min_sz(kL2Slab, byte_end - sb_l2);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t ccnt = min_u32(kMatmulSrcBatch, num_src - cb);
            const bool acc = accumulate || (cb > 0u);
            for (uint32_t r0 = 0u; r0 < num_dst;) {
                const uint32_t rcnt = min_u32(4u, num_dst - r0);
                uint8_t* const* d = dsts + r0;
                const uint8_t* m = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
                switch (rcnt) {
                    case 4u:
                        wasm_simd128_matmul_gf8_run_panel<4>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
                                                      acc);
                        break;
                    case 3u:
                        wasm_simd128_matmul_gf8_run_panel<3>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
                                                      acc);
                        break;
                    case 2u:
                        wasm_simd128_matmul_gf8_run_panel<2>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
                                                      acc);
                        break;
                    default:
                        wasm_simd128_matmul_gf8_run_panel<1>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
                                                      acc);
                        break;
                }
                r0 += rcnt;
            }
            cb += ccnt;
        }
        sb_l2 += l2_len;
    }
}

template <int Rows>
struct MatmulGf16BatchCol {
    uint8_t k0[Rows];
    uint8_t k1[Rows];
    uint8_t k2[Rows];
    uint8_t is_sub[Rows];  // 1 if w1 == 0, else 0
    uint16_t raw[Rows];
    uint8_t col;
    uint8_t any_k2;
};

template <int Rows>
SERVAL_NOINLINE void wasm_simd128_matmul_gf16_panel(uint8_t* d0[Rows],
                                              uint8_t* d1[Rows],
                                              const uint8_t* const* sp0_b,
                                              const uint8_t* const* sp1_b,
                                              const MatmulGf16BatchCol<Rows>* cols,
                                              uint32_t num_active,
                                              size_t offset,
                                              size_t len,
                                              bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const v128_t mask_0f = wasm_i8x16_splat(0x0F);
    size_t pos = 0u;
    static_assert(Rows >= 1 && Rows <= 4);
    auto unroll_r16 = []<typename Fn>(Fn&& fn) SERVAL_LOC_LAMBDA_INLINE {
        fn.template operator()<0>();
        if constexpr (Rows >= 2) fn.template operator()<1>();
        if constexpr (Rows >= 3) fn.template operator()<2>();
        if constexpr (Rows >= 4) fn.template operator()<3>();
    };
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        v128_t a0[Rows];
        v128_t a1[Rows];
        if (accumulate) {
            unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                a0[r] = wasm_v128_load(static_cast<const void*>(d0[r] + cur));
                a1[r] = wasm_v128_load(static_cast<const void*>(d1[r] + cur));
            });
        } else {
            unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                a0[r] = wasm_i8x16_splat(0);
                a1[r] = wasm_i8x16_splat(0);
            });
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf16BatchCol<Rows>& mc = cols[ci];
            const uint8_t* sp0 = sp0_b[mc.col] + cur;
            const uint8_t* sp1 = sp1_b[mc.col] + cur;
            // 3-phase sequential Karatsuba: live = 2*Rows acc + mask_0f + lo/hi + 1 tbl <= 12 XMMs!
            {
                const v128_t x0 = wasm_v128_load(static_cast<const void*>(sp0));
                v128_t hi = wasm_u8x16_shr(x0, 4);
                v128_t lo = wasm_v128_and(x0, mask_0f);
                WASM_PIN_VEC(lo);
                WASM_PIN_VEC(hi);
                unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    const uint8_t k0 = mc.k0[r];
                    if (k0 == 0u) return;
                    const NibblePair* e0 = &tbl_base[k0];
                    WASM_PIN_PTR(e0);
                    if (mc.is_sub[r] != 0u) {
                        a0[r] =
                            wasm_v128_xor(a0[r], nibble_swizzle(load_16b_aligned(e0->lo), lo));
                        WASM_PIN_PTR(e0);
                        a0[r] =
                            wasm_v128_xor(a0[r], nibble_swizzle(load_16b_aligned(e0->hi), hi));
                    } else {
                        {
                            const v128_t p = nibble_swizzle(load_16b_aligned(e0->lo), lo);
                            a0[r] = wasm_v128_xor(a0[r], p);
                            a1[r] = wasm_v128_xor(a1[r], p);
                        }
                        WASM_PIN_PTR(e0);
                        {
                            const v128_t p = nibble_swizzle(load_16b_aligned(e0->hi), hi);
                            a0[r] = wasm_v128_xor(a0[r], p);
                            a1[r] = wasm_v128_xor(a1[r], p);
                        }
                    }
                    WASM_PIN_VEC(a0[r]);
                    WASM_PIN_VEC(a1[r]);
                });
            }
            {
                const v128_t x1 = wasm_v128_load(static_cast<const void*>(sp1));
                v128_t hi = wasm_u8x16_shr(x1, 4);
                v128_t lo = wasm_v128_and(x1, mask_0f);
                WASM_PIN_VEC(lo);
                WASM_PIN_VEC(hi);
                unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    if (mc.is_sub[r] != 0u) {
                        const uint8_t k0 = mc.k0[r];
                        if (k0 == 0u) return;
                        const NibblePair* e0 = &tbl_base[k0];
                        WASM_PIN_PTR(e0);
                        a1[r] =
                            wasm_v128_xor(a1[r], nibble_swizzle(load_16b_aligned(e0->lo), lo));
                        WASM_PIN_PTR(e0);
                        a1[r] =
                            wasm_v128_xor(a1[r], nibble_swizzle(load_16b_aligned(e0->hi), hi));
                        WASM_PIN_VEC(a1[r]);
                    } else {
                        const NibblePair* e1 = &tbl_base[mc.k1[r]];
                        WASM_PIN_PTR(e1);
                        a0[r] =
                            wasm_v128_xor(a0[r], nibble_swizzle(load_16b_aligned(e1->lo), lo));
                        WASM_PIN_PTR(e1);
                        a0[r] =
                            wasm_v128_xor(a0[r], nibble_swizzle(load_16b_aligned(e1->hi), hi));
                        WASM_PIN_VEC(a0[r]);
                    }
                });
            }
            if (mc.any_k2 != 0u) {
                const v128_t x01 =
                    wasm_v128_xor(wasm_v128_load(static_cast<const void*>(sp0)),
                                  wasm_v128_load(static_cast<const void*>(sp1)));
                v128_t hi = wasm_u8x16_shr(x01, 4);
                v128_t lo = wasm_v128_and(x01, mask_0f);
                WASM_PIN_VEC(lo);
                WASM_PIN_VEC(hi);
                unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    if (mc.is_sub[r] != 0u) return;
                    const uint8_t k2 = mc.k2[r];
                    if (k2 == 0u) return;
                    const NibblePair* e2 = &tbl_base[k2];
                    WASM_PIN_PTR(e2);
                    a1[r] = wasm_v128_xor(a1[r], nibble_swizzle(load_16b_aligned(e2->lo), lo));
                    WASM_PIN_PTR(e2);
                    a1[r] = wasm_v128_xor(a1[r], nibble_swizzle(load_16b_aligned(e2->hi), hi));
                    WASM_PIN_VEC(a1[r]);
                });
            }
        }
        unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
            wasm_v128_store(static_cast<void*>(d0[r] + cur), a0[r]);
            wasm_v128_store(static_cast<void*>(d1[r] + cur), a1[r]);
        });
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint16_t acc[Rows];
        for (int r = 0; r < Rows; ++r)
            acc[r] = accumulate ? local_gf16_pack(d0[r][cur], d1[r][cur]) : 0u;
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf16BatchCol<Rows>& mc = cols[ci];
            const uint16_t xv = local_gf16_pack(sp0_b[mc.col][cur], sp1_b[mc.col][cur]);
            for (int r = 0; r < Rows; ++r) {
                const uint16_t c = mc.raw[r];
                if (c != 0u) acc[r] = static_cast<uint16_t>(acc[r] ^ gf16_mul_lut(xv, c));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            d0[r][cur] = local_gf16_lo(acc[r]);
            d1[r][cur] = local_gf16_hi(acc[r]);
        }
    }
}

template <int Rows>
SERVAL_NOINLINE void wasm_simd128_matmul_gf16_run_panel(uint8_t* d0[Rows],
                                        uint8_t* d1[Rows],
                                        const uint8_t* const* sp0_b,
                                        const uint8_t* const* sp1_b,
                                        const uint16_t* mat,
                                        size_t mat_stride,
                                        uint32_t ccnt,
                                        size_t sb,
                                        size_t len,
                                        bool accumulate) noexcept {
    MatmulGf16BatchCol<Rows> cols[kMatmulSrcBatch];
    uint32_t num_active = 0u;
    for (uint32_t j = 0u; j < ccnt; ++j) {
#if defined(__GNUC__) || defined(__clang__)
        ((void)0);
#endif
        MatmulGf16BatchCol<Rows>& mc = cols[num_active];
        mc.col = static_cast<uint8_t>(j);
        bool any_nz = false;
        uint8_t any_k2 = 0u;
        for (int r = 0; r < Rows; ++r) {
#if defined(__GNUC__) || defined(__clang__)
            ((void)0);
#endif
            const uint16_t c = mat[static_cast<size_t>(r) * mat_stride + j];
            mc.raw[r] = c;
            const uint8_t w0 = local_gf16_lo(c);
            const uint8_t w1 = local_gf16_hi(c);
            mc.k0[r] = w0;
            mc.k1[r] = kNibbleTbl.alpha_mul[w1];
            mc.k2[r] = static_cast<uint8_t>(w0 ^ w1);
            mc.is_sub[r] = (w1 == 0u) ? 1u : 0u;
            if (c != 0u) any_nz = true;
            if (w1 != 0u && mc.k2[r] != 0u) any_k2 = 1u;
        }
        mc.any_k2 = any_k2;
        if (any_nz) {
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
    wasm_simd128_matmul_gf16_panel<Rows>(d0, d1, sp0_b, sp1_b, cols, num_active, sb, len, accumulate);
}

void wasm_simd128_matmul_gf16(PlaneRows dsts,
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
    constexpr size_t kSlab = 512u;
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
            for (; num_dst - r0 >= 4u; r0 += 4u) {
                uint8_t* d0[4] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u),
                                  pr_mut(dsts, 0u, r0 + 2u), pr_mut(dsts, 0u, r0 + 3u)};
                uint8_t* d1[4] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u),
                                  pr_mut(dsts, 1u, r0 + 2u), pr_mut(dsts, 1u, r0 + 3u)};
                wasm_simd128_matmul_gf16_run_panel<4>(d0, d1, sp0_b, sp1_b,
                                               mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                               num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                uint8_t* d0[2] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u)};
                uint8_t* d1[2] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u)};
                wasm_simd128_matmul_gf16_run_panel<2>(d0, d1, sp0_b, sp1_b,
                                               mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                               num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
                uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
                wasm_simd128_matmul_gf16_run_panel<1>(d0, d1, sp0_b, sp1_b,
                                               mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                               num_src, ccnt, sb, len, acc);
            }
            cb += ccnt;
        }
        sb += len;
    }
}


constexpr KernelTable kWasmSimd128KernelTable{
    IsaLevel::WasmSimd128,
    "WASM_SIMD128",
    &wasm_simd128_xor_buf,
    &wasm_simd128_scale_gf8,
    &wasm_simd128_mul_add_gf8,
    &wasm_simd128_scale_gf16,
    &wasm_simd128_mul_add_gf16,
    &wasm_simd128_scale_gf32,
    &wasm_simd128_mul_add_gf32,
    &wasm_simd128_matmul_gf8,
    &wasm_simd128_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kWasmSimd128KernelTable),
              "kWasmSimd128KernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kWasmSimd128KernelTable) == 0u,
              "kWasmSimd128KernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace

namespace detail {

const KernelTable& get_kernels_wasm_simd128() noexcept {
    return kWasmSimd128KernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // defined(__wasm__)
