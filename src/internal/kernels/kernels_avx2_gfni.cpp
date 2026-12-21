// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2 + GFNI (VEX-only, zero EVEX/AVX-512) compute kernels for Serval.
// Compiled with: -mavx2 -mgfni -mno-pclmul -mno-vpclmulqdq
// Zero heap allocations, zero exceptions, zero RTTI, zero weak COMDAT exports,
// and ZERO YMM stack spills in inner Fused Radix-8 / Radix-4 / Radix-2 / Matmul loops.

#if !defined(__AVX2__) || !(defined(__GFNI__) || defined(SERVAL_ENABLE_GFNI))
# error "src/internal/kernels/kernels_avx2_gfni.cpp must be compiled with -mavx2 -mgfni"
#endif

#if defined(__AVX512F__) || defined(__AVX512VL__)
# error "src/internal/kernels/kernels_avx2_gfni.cpp must NOT be compiled with EVEX/AVX-512"
#endif

#include "internal/kernels/kernels.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"

#if defined(_MSC_VER)
# include <intrin.h>
#endif
#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__clang__)
# define GFNI_NOVEC_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
# define GFNI_NOVEC_LOOP
#endif

// Force-inline hot helpers in optimized builds (0 ABI spills) while keeping -O0 stack frames tiny.
#if defined(__OPTIMIZE__)
# define GFNI_HOT_INLINE SERVAL_FORCE_INLINE
#else
# define GFNI_HOT_INLINE inline
#endif

namespace serval {

namespace {

constexpr Gf8Tables kLocGf8Tables = kGf8Tables;

struct AlphaMulTbl {
    uint8_t v[256]{};
};

constexpr AlphaMulTbl make_alpha_mul_tbl() noexcept {
    AlphaMulTbl t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.v[x] = gf8_mul(kTowerAlpha, static_cast<uint8_t>(x));
    }
    return t;
}

constexpr AlphaMulTbl kLocAlphaMul = make_alpha_mul_tbl();

struct Gf8MulMatTbl {
    uint64_t m[256]{};
};

constexpr Gf8MulMatTbl make_gf8_mul_mat_tbl() noexcept {
    Gf8MulMatTbl t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        t.m[c] = gf8_affine_matrix(static_cast<uint8_t>(c));
    }
    return t;
}

constexpr Gf8MulMatTbl kLocGf8MulMat = make_gf8_mul_mat_tbl();

SERVAL_FORCE_INLINE uint8_t loc_gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    const uint32_t s =
        static_cast<uint32_t>(kLocGf8Tables.log_table[a]) + static_cast<uint32_t>(kLocGf8Tables.log_table[b]);
    return kLocGf8Tables.exp_table[s];
}

SERVAL_FORCE_INLINE uint16_t loc_gf16_pack(uint8_t a0, uint8_t a1) noexcept {
    return static_cast<uint16_t>(a0) | static_cast<uint16_t>(static_cast<uint16_t>(a1) << 8u);
}
SERVAL_FORCE_INLINE uint8_t loc_gf16_lo(uint16_t a) noexcept { return static_cast<uint8_t>(a & 0xFFu); }
SERVAL_FORCE_INLINE uint8_t loc_gf16_hi(uint16_t a) noexcept { return static_cast<uint8_t>(a >> 8u); }

SERVAL_FORCE_INLINE uint16_t loc_gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = loc_gf16_lo(a);
    const uint8_t a1 = loc_gf16_hi(a);
    const uint8_t b0 = loc_gf16_lo(b);
    const uint8_t b1 = loc_gf16_hi(b);
    const uint8_t p0 = loc_gf8_mul(a0, b0);
    const uint8_t p1 = loc_gf8_mul(kTowerAlpha, loc_gf8_mul(a1, b1));
    const uint8_t p2 = loc_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return loc_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

// TU-private trivial POD twiddle structs (zero default member initializers -> zero weak COMDAT ctors at -O0).
struct LocTw16 {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    Twiddle16Kind kind;
};

struct alignas(16) LocLinTw32 {
    uint8_t k[16];
};

SERVAL_FORCE_INLINE LocTw16 loc_make_tw16(uint16_t w) noexcept {
    const uint8_t w0 = loc_gf16_lo(w);
    const uint8_t w1 = loc_gf16_hi(w);
    const uint8_t k0 = w0;
    const uint8_t k1 = loc_gf8_mul(kTowerAlpha, w1);
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    Twiddle16Kind kind = Twiddle16Kind::General;
    if (w1 == 0u) {
        kind = (w0 == 0u) ? Twiddle16Kind::Zero
                          : ((w0 == 1u) ? Twiddle16Kind::One : Twiddle16Kind::Subfield);
    }
    return LocTw16{k0, k1, k2, kind};
}

SERVAL_FORCE_INLINE uint16_t loc_gf16_mul_tw(uint16_t a, const LocTw16& tw) noexcept {
    const uint8_t a0 = loc_gf16_lo(a);
    const uint8_t a1 = loc_gf16_hi(a);
    const uint8_t p0 = loc_gf8_mul(a0, tw.k0);
    const uint8_t p1 = loc_gf8_mul(a1, tw.k1);
    const uint8_t p2 = loc_gf8_mul(static_cast<uint8_t>(a0 ^ a1), tw.k2);
    return loc_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

SERVAL_FORCE_INLINE uint32_t loc_gf32_pack(uint16_t a0, uint16_t a1) noexcept {
    return static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u);
}

SERVAL_FORCE_INLINE uint32_t loc_gf32_pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept {
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8u) |
           (static_cast<uint32_t>(b2) << 16u) | (static_cast<uint32_t>(b3) << 24u);
}

SERVAL_FORCE_INLINE uint16_t loc_gf32_lo16(uint32_t a) noexcept { return static_cast<uint16_t>(a & 0xFFFFu); }
SERVAL_FORCE_INLINE uint16_t loc_gf32_hi16(uint32_t a) noexcept { return static_cast<uint16_t>(a >> 16u); }
SERVAL_FORCE_INLINE uint8_t loc_gf32_byte(uint32_t a, uint32_t q) noexcept {
    return static_cast<uint8_t>((a >> (q * 8u)) & 0xFFu);
}

SERVAL_FORCE_INLINE uint32_t loc_gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = loc_gf32_lo16(a);
    const uint16_t a1 = loc_gf32_hi16(a);
    const uint16_t b0 = loc_gf32_lo16(b);
    const uint16_t b1 = loc_gf32_hi16(b);
    const uint16_t p0 = loc_gf16_mul(a0, b0);
    const uint16_t p1 = loc_gf16_mul(kTower32Beta, loc_gf16_mul(a1, b1));
    const uint16_t p2 = loc_gf16_mul(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return loc_gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

SERVAL_FORCE_INLINE LocLinTw32 loc_make_lin_tw32(uint32_t w) noexcept {
    const uint16_t w0 = loc_gf32_lo16(w);
    const uint16_t w1 = loc_gf32_hi16(w);
    const LocTw16 m0 = loc_make_tw16(w0);
    const LocTw16 m1 = loc_make_tw16(loc_gf16_mul(kTower32Beta, w1));
    const LocTw16 m2 = loc_make_tw16(static_cast<uint16_t>(w0 ^ w1));
    return LocLinTw32{{
        m0.k0, m0.k1, m0.k2,
        m1.k0, m1.k1, m1.k2,
        m2.k0, m2.k1, m2.k2,
        0u, 0u, 0u, 0u, 0u, 0u, 0u
    }};
}

SERVAL_FORCE_INLINE uint8_t* loc_plane_row_ptr(const PlaneRows& pr, uint32_t q, uint32_t r) noexcept {
    if (q == 0u) return pr.rows[0][r];
    if (pr.rows[1] != nullptr) return pr.rows[q][r];
    return pr.rows[0][r] + static_cast<size_t>(q) * pr.plane_stride;
}

SERVAL_FORCE_INLINE const uint8_t* loc_plane_row_ptr(const ConstPlaneRows& pr, uint32_t q, uint32_t r) noexcept {
    if (q == 0u) return pr.rows[0][r];
    if (pr.rows[1] != nullptr) return pr.rows[q][r];
    return pr.rows[0][r] + static_cast<size_t>(q) * pr.plane_stride;
}

// ============================================================================
// Internal Helpers & Intrinsics Shorthands (100% Internal Linkage)
// ============================================================================

SERVAL_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

SERVAL_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

SERVAL_FORCE_INLINE __m256i vload(const uint8_t* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

SERVAL_FORCE_INLINE void vstore(uint8_t* p, __m256i v) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

SERVAL_FORCE_INLINE __m256i vxor(__m256i a, __m256i b) noexcept {
    return _mm256_xor_si256(a, b);
}

SERVAL_FORCE_INLINE __m256i vbcast8(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kLocGf8MulMat.m[c]));
}

SERVAL_FORCE_INLINE __m256i vgfmul(__m256i a, __m256i b) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(a, b, 0);
}

SERVAL_FORCE_INLINE __m128i vload128(const uint8_t* p) noexcept {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

SERVAL_FORCE_INLINE void vstore128(uint8_t* p, __m128i v) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
}

SERVAL_FORCE_INLINE __m128i vxor128(__m128i a, __m128i b) noexcept {
    return _mm_xor_si128(a, b);
}

SERVAL_FORCE_INLINE __m128i vbcast8_128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kLocGf8MulMat.m[c]));
}

SERVAL_FORCE_INLINE __m128i vgfmul128(__m128i a, __m128i b) noexcept {
    return _mm_gf2p8affine_epi64_epi8(a, b, 0);
}

// Compute out = k3 * (a0 + u*a1) in GF(2^16) using pinned 3-byte memory pointer k3 = {k0, k1, k2}.
// Peak extra temps beyond outputs: 2 YMMs.
SERVAL_FORCE_INLINE void gf16_mul_mem(__m256i a0,
                                       __m256i a1,
                                       const uint8_t* k3,
                                       __m256i& out0,
                                       __m256i& out1) noexcept {
    const __m256i s = vxor(a0, a1);
    const __m256i p0 = vgfmul(a0, vbcast8(k3[0]));
    out0 = vxor(p0, vgfmul(a1, vbcast8(k3[1])));
    out1 = vxor(p0, vgfmul(s, vbcast8(k3[2])));
}

SERVAL_FORCE_INLINE void gf16_mul_mem128(__m128i a0,
                                          __m128i a1,
                                          const uint8_t* k3,
                                          __m128i& out0,
                                          __m128i& out1) noexcept {
    const __m128i s = vxor128(a0, a1);
    const __m128i p0 = vgfmul128(a0, vbcast8_128(k3[0]));
    out0 = vxor128(p0, vgfmul128(a1, vbcast8_128(k3[1])));
    out1 = vxor128(p0, vgfmul128(s, vbcast8_128(k3[2])));
}

// ============================================================================
// 1. Contiguous Vector Primitives
// ============================================================================

SERVAL_NOINLINE void gfni_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        vstore(dst + i + 0u, vxor(vload(dst + i + 0u), vload(src + i + 0u)));
        vstore(dst + i + 32u, vxor(vload(dst + i + 32u), vload(src + i + 32u)));
        vstore(dst + i + 64u, vxor(vload(dst + i + 64u), vload(src + i + 64u)));
        vstore(dst + i + 96u, vxor(vload(dst + i + 96u), vload(src + i + 96u)));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(dst + i, vxor(vload(dst + i), vload(src + i)));
    }
    if (nbytes - i >= 16u) {
        vstore128(dst + i, vxor128(vload128(dst + i), vload128(src + i)));
        i += 16u;
    }
    for (; nbytes - i >= 8u; i += 8u) {
        uint64_t a = 0u;
        uint64_t b = 0u;
        std::memcpy(&a, dst + i, 8u);
        std::memcpy(&b, src + i, 8u);
        a ^= b;
        std::memcpy(dst + i, &a, 8u);
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

SERVAL_NOINLINE void gfni_scale_gf8(uint8_t* dst,
                                     const uint8_t* src,
                                     uint8_t c,
                                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        if (dst != src) std::memcpy(dst, src, nbytes);
        return;
    }
    const __m256i vc = vbcast8(c);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m256i v0 = vgfmul(vload(src + i + 0u), vc);
        const __m256i v1 = vgfmul(vload(src + i + 32u), vc);
        const __m256i v2 = vgfmul(vload(src + i + 64u), vc);
        const __m256i v3 = vgfmul(vload(src + i + 96u), vc);
        vstore(dst + i + 0u, v0);
        vstore(dst + i + 32u, v1);
        vstore(dst + i + 64u, v2);
        vstore(dst + i + 96u, v3);
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(dst + i, vgfmul(vload(src + i), vc));
    }
    if (nbytes - i >= 16u) {
        vstore128(dst + i, vgfmul128(vload128(src + i), _mm256_castsi256_si128(vc)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = loc_gf8_mul(src[i], c);
    }
}

SERVAL_NOINLINE void gfni_mul_add_gf8(uint8_t* dst,
                                       const uint8_t* src,
                                       uint8_t c,
                                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        gfni_xor_buf(dst, src, nbytes);
        return;
    }
    const __m256i vc = vbcast8(c);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        vstore(dst + i + 0u, vxor(vload(dst + i + 0u), vgfmul(vload(src + i + 0u), vc)));
        vstore(dst + i + 32u, vxor(vload(dst + i + 32u), vgfmul(vload(src + i + 32u), vc)));
        vstore(dst + i + 64u, vxor(vload(dst + i + 64u), vgfmul(vload(src + i + 64u), vc)));
        vstore(dst + i + 96u, vxor(vload(dst + i + 96u), vgfmul(vload(src + i + 96u), vc)));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(dst + i, vxor(vload(dst + i), vgfmul(vload(src + i), vc)));
    }
    if (nbytes - i >= 16u) {
        vstore128(dst + i, vxor128(vload128(dst + i),
                                   vgfmul128(vload128(src + i), _mm256_castsi256_si128(vc))));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ loc_gf8_mul(src[i], c));
    }
}

SERVAL_NOINLINE void gfni_scale_gf16(uint8_t* d0,
                                      uint8_t* d1,
                                      const uint8_t* s0,
                                      const uint8_t* s1,
                                      uint16_t c,
                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const LocTw16 tw = loc_make_tw16(c);
    if (tw.kind == Twiddle16Kind::Zero) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::One) {
        if (d0 != s0) std::memcpy(d0, s0, nbytes);
        if (d1 != s1) std::memcpy(d1, s1, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::Subfield) {
        gfni_scale_gf8(d0, s0, tw.k0, nbytes);
        gfni_scale_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m256i a0_0 = vload(s0 + i);
        const __m256i a1_0 = vload(s1 + i);
        const __m256i a0_1 = vload(s0 + i + 32u);
        const __m256i a1_1 = vload(s1 + i + 32u);
        const __m256i p0_0 = vgfmul(a0_0, vk0);
        const __m256i p0_1 = vgfmul(a0_1, vk0);
        const __m256i r0_0 = vxor(p0_0, vgfmul(a1_0, vk1));
        const __m256i r1_0 = vxor(p0_0, vgfmul(vxor(a0_0, a1_0), vk2));
        const __m256i r0_1 = vxor(p0_1, vgfmul(a1_1, vk1));
        const __m256i r1_1 = vxor(p0_1, vgfmul(vxor(a0_1, a1_1), vk2));
        vstore(d0 + i, r0_0);
        vstore(d1 + i, r1_0);
        vstore(d0 + i + 32u, r0_1);
        vstore(d1 + i + 32u, r1_1);
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i p0 = vgfmul(a0, vk0);
        const __m256i r0 = vxor(p0, vgfmul(a1, vk1));
        const __m256i r1 = vxor(p0, vgfmul(vxor(a0, a1), vk2));
        vstore(d0 + i, r0);
        vstore(d1 + i, r1);
    }
    if (nbytes - i >= 16u) {
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i p0 = vgfmul128(a0, _mm256_castsi256_si128(vk0));
        const __m128i r0 = vxor128(p0, vgfmul128(a1, _mm256_castsi256_si128(vk1)));
        const __m128i r1 = vxor128(p0, vgfmul128(vxor128(a0, a1), _mm256_castsi256_si128(vk2)));
        vstore128(d0 + i, r0);
        vstore128(d1 + i, r1);
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint16_t r = loc_gf16_mul_tw(loc_gf16_pack(s0[i], s1[i]), tw);
        d0[i] = loc_gf16_lo(r);
        d1[i] = loc_gf16_hi(r);
    }
}

SERVAL_NOINLINE void gfni_mul_add_gf16(uint8_t* d0,
                                        uint8_t* d1,
                                        const uint8_t* s0,
                                        const uint8_t* s1,
                                        uint16_t c,
                                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    const LocTw16 tw = loc_make_tw16(c);
    if (tw.kind == Twiddle16Kind::One) {
        gfni_xor_buf(d0, s0, nbytes);
        gfni_xor_buf(d1, s1, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::Subfield) {
        gfni_mul_add_gf8(d0, s0, tw.k0, nbytes);
        gfni_mul_add_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i p0 = vgfmul(a0, vk0);
        const __m256i r0 = vxor(p0, vgfmul(a1, vk1));
        const __m256i r1 = vxor(p0, vgfmul(vxor(a0, a1), vk2));
        vstore(d0 + i, vxor(vload(d0 + i), r0));
        vstore(d1 + i, vxor(vload(d1 + i), r1));
    }
    if (nbytes - i >= 16u) {
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i p0 = vgfmul128(a0, _mm256_castsi256_si128(vk0));
        const __m128i r0 = vxor128(p0, vgfmul128(a1, _mm256_castsi256_si128(vk1)));
        const __m128i r1 = vxor128(p0, vgfmul128(vxor128(a0, a1), _mm256_castsi256_si128(vk2)));
        vstore128(d0 + i, vxor128(vload128(d0 + i), r0));
        vstore128(d1 + i, vxor128(vload128(d1 + i), r1));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint16_t r = loc_gf16_mul_tw(loc_gf16_pack(s0[i], s1[i]), tw);
        d0[i] = static_cast<uint8_t>(d0[i] ^ loc_gf16_lo(r));
        d1[i] = static_cast<uint8_t>(d1[i] ^ loc_gf16_hi(r));
    }
}

SERVAL_NOINLINE void gfni_scale_gf32(uint8_t* const d[4],
                                      const uint8_t* const s[4],
                                      uint32_t c,
                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        for (int q = 0; q < 4; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (c == 1u) {
        for (int q = 0; q < 4; ++q) {
            if (d[q] != s[q]) std::memcpy(d[q], s[q], nbytes);
        }
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (int q = 0; q < 4; ++q) gfni_scale_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = loc_gf32_lo16(c);
        gfni_scale_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        gfni_scale_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(c);
    uint8_t* d0 = d[0];
    uint8_t* d1 = d[1];
    uint8_t* d2 = d[2];
    uint8_t* d3 = d[3];
    const uint8_t* s0 = s[0];
    const uint8_t* s1 = s[1];
    const uint8_t* s2 = s[2];
    const uint8_t* s3 = s[3];
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        SERVAL_ASM_KEEP("+r"(kp));
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i a2 = vload(s2 + i);
        const __m256i a3 = vload(s3 + i);
        const __m256i x0 = vxor(a0, a2);
        const __m256i x1 = vxor(a1, a3);
        __m256i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(a2, a3, kp + 3, p1_0, p1_1);
        vstore(d0 + i, vxor(p0_0, p1_0));
        vstore(d1 + i, vxor(p0_1, p1_1));
        SERVAL_ASM_KEEP("+r"(kp));
        gf16_mul_mem(x0, x1, kp + 6, p2_0, p2_1);
        vstore(d2 + i, vxor(p0_0, p2_0));
        vstore(d3 + i, vxor(p0_1, p2_1));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* kp = ltw.k;
        SERVAL_ASM_KEEP("+r"(kp));
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i a2 = vload128(s2 + i);
        const __m128i a3 = vload128(s3 + i);
        const __m128i x0 = vxor128(a0, a2);
        const __m128i x1 = vxor128(a1, a3);
        __m128i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem128(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem128(a2, a3, kp + 3, p1_0, p1_1);
        vstore128(d0 + i, vxor128(p0_0, p1_0));
        vstore128(d1 + i, vxor128(p0_1, p1_1));
        SERVAL_ASM_KEEP("+r"(kp));
        gf16_mul_mem128(x0, x1, kp + 6, p2_0, p2_1);
        vstore128(d2 + i, vxor128(p0_0, p2_0));
        vstore128(d3 + i, vxor128(p0_1, p2_1));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint32_t a = loc_gf32_pack4(s0[i], s1[i], s2[i], s3[i]);
        const uint32_t r = loc_gf32_mul(a, c);
        d0[i] = loc_gf32_byte(r, 0u);
        d1[i] = loc_gf32_byte(r, 1u);
        d2[i] = loc_gf32_byte(r, 2u);
        d3[i] = loc_gf32_byte(r, 3u);
    }
}

SERVAL_NOINLINE void gfni_mul_add_gf32(uint8_t* const d[4],
                                        const uint8_t* const s[4],
                                        uint32_t c,
                                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (int q = 0; q < 4; ++q) gfni_xor_buf(d[q], s[q], nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (int q = 0; q < 4; ++q) gfni_mul_add_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = loc_gf32_lo16(c);
        gfni_mul_add_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        gfni_mul_add_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(c);
    uint8_t* d0 = d[0];
    uint8_t* d1 = d[1];
    uint8_t* d2 = d[2];
    uint8_t* d3 = d[3];
    const uint8_t* s0 = s[0];
    const uint8_t* s1 = s[1];
    const uint8_t* s2 = s[2];
    const uint8_t* s3 = s[3];
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        SERVAL_ASM_KEEP("+r"(kp));
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i a2 = vload(s2 + i);
        const __m256i a3 = vload(s3 + i);
        const __m256i x0 = vxor(a0, a2);
        const __m256i x1 = vxor(a1, a3);
        __m256i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(a2, a3, kp + 3, p1_0, p1_1);
        vstore(d0 + i, vxor(vload(d0 + i), vxor(p0_0, p1_0)));
        vstore(d1 + i, vxor(vload(d1 + i), vxor(p0_1, p1_1)));
        SERVAL_ASM_KEEP("+r"(kp));
        gf16_mul_mem(x0, x1, kp + 6, p2_0, p2_1);
        vstore(d2 + i, vxor(vload(d2 + i), vxor(p0_0, p2_0)));
        vstore(d3 + i, vxor(vload(d3 + i), vxor(p0_1, p2_1)));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* kp = ltw.k;
        SERVAL_ASM_KEEP("+r"(kp));
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i a2 = vload128(s2 + i);
        const __m128i a3 = vload128(s3 + i);
        const __m128i x0 = vxor128(a0, a2);
        const __m128i x1 = vxor128(a1, a3);
        __m128i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem128(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem128(a2, a3, kp + 3, p1_0, p1_1);
        vstore128(d0 + i, vxor128(vload128(d0 + i), vxor128(p0_0, p1_0)));
        vstore128(d1 + i, vxor128(vload128(d1 + i), vxor128(p0_1, p1_1)));
        SERVAL_ASM_KEEP("+r"(kp));
        gf16_mul_mem128(x0, x1, kp + 6, p2_0, p2_1);
        vstore128(d2 + i, vxor128(vload128(d2 + i), vxor128(p0_0, p2_0)));
        vstore128(d3 + i, vxor128(vload128(d3 + i), vxor128(p0_1, p2_1)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint32_t a = loc_gf32_pack4(s0[i], s1[i], s2[i], s3[i]);
        const uint32_t r = loc_gf32_mul(a, c);
        d0[i] = static_cast<uint8_t>(d0[i] ^ loc_gf32_byte(r, 0u));
        d1[i] = static_cast<uint8_t>(d1[i] ^ loc_gf32_byte(r, 1u));
        d2[i] = static_cast<uint8_t>(d2[i] ^ loc_gf32_byte(r, 2u));
        d3[i] = static_cast<uint8_t>(d3[i] ^ loc_gf32_byte(r, 3u));
    }
}

// ============================================================================
// 3. L2-Tiled & Conflict-Free Dense / Cauchy Matrix-Matrix Multiply (ZERO YMM Spills)
// ============================================================================

// Exact bounded 1..15 byte XMM tail staging (zero OOB reads/writes, zero memcpy@PLT).
GFNI_HOT_INLINE __m128i matmul_load_tail16(const uint8_t* p, size_t rem) noexcept {
    alignas(16) uint8_t tmp[16]{};
    size_t k = 0u;
    if (rem >= 8u) {
        std::memcpy(tmp, p, 8u);
        k = 8u;
    }
    if (rem - k >= 4u) {
        std::memcpy(tmp + k, p + k, 4u);
        k += 4u;
    }
    if (rem - k >= 2u) {
        std::memcpy(tmp + k, p + k, 2u);
        k += 2u;
    }
    if (k < rem) {
        tmp[k] = p[k];
    }
    return _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
}

GFNI_HOT_INLINE void matmul_store_tail16(uint8_t* p, __m128i v, size_t rem) noexcept {
    alignas(16) uint8_t tmp[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp), v);
    size_t k = 0u;
    if (rem >= 8u) {
        std::memcpy(p, tmp, 8u);
        k = 8u;
    }
    if (rem - k >= 4u) {
        std::memcpy(p + k, tmp + k, 4u);
        k += 4u;
    }
    if (rem - k >= 2u) {
        std::memcpy(p + k, tmp + k, 2u);
        k += 2u;
    }
    if (k < rem) {
        p[k] = tmp[k];
    }
}

// Inline AVX2 micro-panel packer (zero memcpy@PLT / ERMS startup overhead on 256B-512B panels).
template <size_t kBytes>
GFNI_HOT_INLINE void matmul_pack_copy_fixed(uint8_t* SERVAL_RESTRICT dst,
                                            const uint8_t* SERVAL_RESTRICT src) noexcept {
    static_assert((kBytes % 128u) == 0u);
    for (size_t j = 0u; j < kBytes; j += 128u) {
        const __m256i v0 = vload(src + j + 0u);
        const __m256i v1 = vload(src + j + 32u);
        const __m256i v2 = vload(src + j + 64u);
        const __m256i v3 = vload(src + j + 96u);
        vstore(dst + j + 0u, v0);
        vstore(dst + j + 32u, v1);
        vstore(dst + j + 64u, v2);
        vstore(dst + j + 96u, v3);
    }
}

template <size_t kPackLen>
GFNI_HOT_INLINE void matmul_pack_copy(uint8_t* SERVAL_RESTRICT dst,
                                      const uint8_t* SERVAL_RESTRICT src,
                                      size_t len) noexcept {
    if (SERVAL_LIKELY(len == kPackLen)) {
        matmul_pack_copy_fixed<kPackLen>(dst, src);
        return;
    }
    size_t j = 0u;
    for (; len - j >= 32u; j += 32u) {
        vstore(dst + j, vload(src + j));
    }
    if (j < len) {
        std::memcpy(dst + j, src + j, len - j);
    }
}

// Fast check for 4 KiB-aliased source row pitch (e.g., S = 64 KiB borrowed wire pointers).
GFNI_HOT_INLINE bool matmul_ptrs_4k_aliased(const uint8_t* p0, const uint8_t* p1) noexcept {
    return ((reinterpret_cast<uintptr_t>(p0) ^ reinterpret_cast<uintptr_t>(p1)) & uintptr_t{4095u}) == 0u;
}

GFNI_HOT_INLINE bool matmul_rows_4k_aliased(const uint8_t* const* srcs, uint32_t num_src) noexcept {
    if (num_src < 2u || !matmul_ptrs_4k_aliased(srcs[0], srcs[1])) return false;
    return (num_src < 4u) || matmul_ptrs_4k_aliased(srcs[1], srcs[2]);
}

GFNI_HOT_INLINE bool matmul_plane_rows_4k_aliased(ConstPlaneRows srcs, uint32_t num_src) noexcept {
    if (num_src < 2u) return false;
    const uint8_t* const p0 = loc_plane_row_ptr(srcs, 0u, 0u);
    const uint8_t* const p1 = loc_plane_row_ptr(srcs, 0u, 1u);
    if (!matmul_ptrs_4k_aliased(p0, p1)) return false;
    return (num_src < 4u) || matmul_ptrs_4k_aliased(p1, loc_plane_row_ptr(srcs, 0u, 2u));
}

template <uint32_t NR>
SERVAL_NOINLINE void gfni_matmul_gf8_tile(uint8_t* const* dsts,
                                           const uint8_t* const* srcs,
                                           uint32_t nsrc,
                                           const uint8_t* mt,
                                           size_t sb,
                                           size_t len,
                                           bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u || NR == 4u || NR == 8u);
    size_t off = 0u;
    if constexpr (NR == 4u) {
        // 64B (full cache line) unroll: 8 acc YMMs + 2 src + 2 temps = 12 YMMs, halves broadcasts!
        for (; len - off >= 64u; off += 64u) {
            __m256i a0[4], a1[4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                a0[r] = acc ? vload(dsts[r] + sb + off) : _mm256_setzero_si256();
                a1[r] = acc ? vload(dsts[r] + sb + off + 32u) : _mm256_setzero_si256();
            }
            const uint8_t* mp = mt;
            for (uint32_t c = 0u; c < nsrc; ++c) {
                SERVAL_ASM_KEEP("+r"(mp));
                const uint8_t* sp = srcs[c] + sb + off;
                const __m256i sv0 = vload(sp);
                const __m256i sv1 = vload(sp + 32u);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const __m256i vk = vbcast8(mp[r]);
                    a0[r] = vxor(a0[r], vgfmul(sv0, vk));
                    a1[r] = vxor(a1[r], vgfmul(sv1, vk));
                }
                mp += 4u;
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                vstore(dsts[r] + sb + off, a0[r]);
                vstore(dsts[r] + sb + off + 32u, a1[r]);
            }
        }
    }
    for (; len - off >= 32u; off += 32u) {
        __m256i a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? vload(dsts[r] + sb + off) : _mm256_setzero_si256();
        }
        const uint8_t* mp = mt;
        if constexpr (NR <= 4u) {
            uint32_t c = 0u;
            for (; nsrc - c >= 2u; c += 2u) {
                SERVAL_ASM_KEEP("+r"(mp));
                const __m256i sv0 = vload(srcs[c + 0u] + sb + off);
                const __m256i sv1 = vload(srcs[c + 1u] + sb + off);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m256i p0 = vgfmul(sv0, vbcast8(mp[r]));
                    const __m256i p1 = vgfmul(sv1, vbcast8(mp[NR + r]));
                    a[r] = vxor(a[r], vxor(p0, p1));
                }
                mp += 2u * NR;
            }
            if (c < nsrc) {
                SERVAL_ASM_KEEP("+r"(mp));
                const __m256i sv = vload(srcs[c] + sb + off);
                for (uint32_t r = 0u; r < NR; ++r) {
                    a[r] = vxor(a[r], vgfmul(sv, vbcast8(mp[r])));
                }
            }
        } else {
            for (uint32_t c = 0u; c < nsrc; ++c) {
                SERVAL_ASM_KEEP("+r"(mp));
                const __m256i sv = vload(srcs[c] + sb + off);
                for (uint32_t r = 0u; r < NR; ++r) {
                    a[r] = vxor(a[r], vgfmul(sv, vbcast8(mp[r])));
                }
                mp += NR;
            }
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore(dsts[r] + sb + off, a[r]);
        }
    }
    if (len - off >= 16u) {
        __m128i a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? vload128(dsts[r] + sb + off) : _mm_setzero_si128();
        }
        const uint8_t* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            SERVAL_ASM_KEEP("+r"(mp));
            const __m128i sv = vload128(srcs[c] + sb + off);
            for (uint32_t r = 0u; r < NR; ++r) {
                a[r] = vxor128(a[r], vgfmul128(sv, vbcast8_128(mp[r])));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore128(dsts[r] + sb + off, a[r]);
        }
        off += 16u;
    }
    const size_t rem = len - off;
    if (rem > 0u) {
        __m128i a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? matmul_load_tail16(dsts[r] + sb + off, rem) : _mm_setzero_si128();
        }
        const uint8_t* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            SERVAL_ASM_KEEP("+r"(mp));
            const __m128i sv = matmul_load_tail16(srcs[c] + sb + off, rem);
            for (uint32_t r = 0u; r < NR; ++r) {
                a[r] = vxor128(a[r], vgfmul128(sv, vbcast8_128(mp[r])));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            matmul_store_tail16(dsts[r] + sb + off, a[r], rem);
        }
    }
}

// Conflict-free low-NR GF(2^8) sequential streaming (256B = 4 cache lines per source; 10 YMMs!).
SERVAL_NOINLINE void gfni_matmul_gf8_m1_wide(uint8_t* SERVAL_RESTRICT dst,
                                              const uint8_t* const* srcs,
                                              uint32_t num_src,
                                              const uint8_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    size_t off = byte_begin;
    for (; byte_end - off >= 256u; off += 256u) {
        __m256i a0 = accumulate ? vload(dst + off + 0u) : _mm256_setzero_si256();
        __m256i a1 = accumulate ? vload(dst + off + 32u) : _mm256_setzero_si256();
        __m256i a2 = accumulate ? vload(dst + off + 64u) : _mm256_setzero_si256();
        __m256i a3 = accumulate ? vload(dst + off + 96u) : _mm256_setzero_si256();
        __m256i a4 = accumulate ? vload(dst + off + 128u) : _mm256_setzero_si256();
        __m256i a5 = accumulate ? vload(dst + off + 160u) : _mm256_setzero_si256();
        __m256i a6 = accumulate ? vload(dst + off + 192u) : _mm256_setzero_si256();
        __m256i a7 = accumulate ? vload(dst + off + 224u) : _mm256_setzero_si256();
        for (uint32_t c = 0u; c < num_src; ++c) {
            const uint8_t w = mat_rm[c];
            if (w == 0u) continue;
            const uint8_t* sp = srcs[c] + off;
            if (w == 1u) {
                a0 = vxor(a0, vload(sp + 0u));
                a1 = vxor(a1, vload(sp + 32u));
                a2 = vxor(a2, vload(sp + 64u));
                a3 = vxor(a3, vload(sp + 96u));
                a4 = vxor(a4, vload(sp + 128u));
                a5 = vxor(a5, vload(sp + 160u));
                a6 = vxor(a6, vload(sp + 192u));
                a7 = vxor(a7, vload(sp + 224u));
            } else {
                const __m256i vk = vbcast8(w);
                a0 = vxor(a0, vgfmul(vload(sp + 0u), vk));
                a1 = vxor(a1, vgfmul(vload(sp + 32u), vk));
                a2 = vxor(a2, vgfmul(vload(sp + 64u), vk));
                a3 = vxor(a3, vgfmul(vload(sp + 96u), vk));
                a4 = vxor(a4, vgfmul(vload(sp + 128u), vk));
                a5 = vxor(a5, vgfmul(vload(sp + 160u), vk));
                a6 = vxor(a6, vgfmul(vload(sp + 192u), vk));
                a7 = vxor(a7, vgfmul(vload(sp + 224u), vk));
            }
        }
        vstore(dst + off + 0u, a0);
        vstore(dst + off + 32u, a1);
        vstore(dst + off + 64u, a2);
        vstore(dst + off + 96u, a3);
        vstore(dst + off + 128u, a4);
        vstore(dst + off + 160u, a5);
        vstore(dst + off + 192u, a6);
        vstore(dst + off + 224u, a7);
    }
    if (off < byte_end) {
        uint8_t* dp[1] = {dst};
        constexpr uint32_t kSrcBatch = 32u;
        uint8_t mt[kSrcBatch];
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
            for (uint32_t c = 0u; c < cn; ++c) mt[c] = mat_rm[cb + c];
            gfni_matmul_gf8_tile<1u>(dp, srcs + cb, cn, mt, off, byte_end - off,
                                     accumulate || (cb > 0u));
            cb += cn;
        }
    }
}

// Conflict-free NR == 2 GF(2^8) sequential streaming (128B = 2 cache lines per source; 11 YMMs!).
SERVAL_NOINLINE void gfni_matmul_gf8_m2_wide(uint8_t* SERVAL_RESTRICT d0,
                                              uint8_t* SERVAL_RESTRICT d1,
                                              const uint8_t* const* srcs,
                                              uint32_t num_src,
                                              const uint8_t* mat_r0,
                                              const uint8_t* mat_r1,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    size_t off = byte_begin;
    for (; byte_end - off >= 128u; off += 128u) {
        __m256i a0 = accumulate ? vload(d0 + off + 0u) : _mm256_setzero_si256();
        __m256i a1 = accumulate ? vload(d0 + off + 32u) : _mm256_setzero_si256();
        __m256i a2 = accumulate ? vload(d0 + off + 64u) : _mm256_setzero_si256();
        __m256i a3 = accumulate ? vload(d0 + off + 96u) : _mm256_setzero_si256();
        __m256i b0 = accumulate ? vload(d1 + off + 0u) : _mm256_setzero_si256();
        __m256i b1 = accumulate ? vload(d1 + off + 32u) : _mm256_setzero_si256();
        __m256i b2 = accumulate ? vload(d1 + off + 64u) : _mm256_setzero_si256();
        __m256i b3 = accumulate ? vload(d1 + off + 96u) : _mm256_setzero_si256();
        for (uint32_t c = 0u; c < num_src; ++c) {
            const uint8_t w0 = mat_r0[c];
            const uint8_t w1 = mat_r1[c];
            if ((w0 | w1) == 0u) continue;
            const uint8_t* sp = srcs[c] + off;
            const __m256i vk0 = vbcast8(w0);
            const __m256i vk1 = vbcast8(w1);
            const __m256i s0 = vload(sp + 0u);
            a0 = vxor(a0, vgfmul(s0, vk0));
            b0 = vxor(b0, vgfmul(s0, vk1));
            const __m256i s1 = vload(sp + 32u);
            a1 = vxor(a1, vgfmul(s1, vk0));
            b1 = vxor(b1, vgfmul(s1, vk1));
            const __m256i s2 = vload(sp + 64u);
            a2 = vxor(a2, vgfmul(s2, vk0));
            b2 = vxor(b2, vgfmul(s2, vk1));
            const __m256i s3 = vload(sp + 96u);
            a3 = vxor(a3, vgfmul(s3, vk0));
            b3 = vxor(b3, vgfmul(s3, vk1));
        }
        vstore(d0 + off + 0u, a0);
        vstore(d0 + off + 32u, a1);
        vstore(d0 + off + 64u, a2);
        vstore(d0 + off + 96u, a3);
        vstore(d1 + off + 0u, b0);
        vstore(d1 + off + 32u, b1);
        vstore(d1 + off + 64u, b2);
        vstore(d1 + off + 96u, b3);
    }
    if (off < byte_end) {
        uint8_t* dp[2] = {d0, d1};
        constexpr uint32_t kSrcBatch = 32u;
        uint8_t mt[kSrcBatch * 2u];
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c * 2u + 0u] = mat_r0[cb + c];
                mt[c * 2u + 1u] = mat_r1[cb + c];
            }
            gfni_matmul_gf8_tile<2u>(dp, srcs + cb, cn, mt, off, byte_end - off,
                                     accumulate || (cb > 0u));
            cb += cn;
        }
    }
}

// Conflict-free L1d micro-panel packed GF(2^8) matmul for 4 KiB-aliased large-width streams.
// Macro-slabbed (4 KiB) for L2-resident dst across arbitrary K, with mt hoisted outside micro-panels
// (<= 11 KiB stack, zero L1d set conflicts via 576B = 9*64B odd packing stride).
SERVAL_NOINLINE void gfni_matmul_gf8_packed(uint8_t* const* dsts,
                                             uint32_t num_dst,
                                             const uint8_t* const* srcs,
                                             uint32_t num_src,
                                             const uint8_t* mat_rm,
                                             size_t byte_begin,
                                             size_t byte_end,
                                             bool accumulate) noexcept {
    constexpr uint32_t kBatch = 16u;
    constexpr uint32_t kDstBlk = 32u;
    constexpr size_t kPackLen = 512u;
    constexpr size_t kPackStride = 576u;  // 9 * 64B: coprime to 64-set L1d -> zero set conflicts
    constexpr size_t kMacroSlab = 4096u;
    alignas(64) uint8_t spack[kBatch][kPackStride];
    const uint8_t* sp_ptrs[kBatch];
    uint8_t mt[kDstBlk * kBatch];
    uint8_t* dp_off[8];
    for (uint32_t c = 0u; c < kBatch; ++c) sp_ptrs[c] = spack[c];

    for (uint32_t r_blk = 0u; r_blk < num_dst;) {
        const uint32_t r_end = r_blk + min_u32(kDstBlk, num_dst - r_blk);
        for (size_t sb_m = byte_begin; sb_m < byte_end;) {
            const size_t sb_m_end = sb_m + min_sz(kMacroSlab, byte_end - sb_m);
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t cn = min_u32(kBatch, num_src - cb);
                const bool acc = accumulate || (cb > 0u);
                // Precompute transposed mt ONCE for [r_blk, r_end) x [cb, cb + cn).
                uint32_t m_off = 0u;
                uint32_t r = r_blk;
                while (r_end - r >= 8u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            mt[m_off + c * 8u + k] =
                                mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                        }
                    }
                    m_off += cn * 8u;
                    r += 8u;
                }
                while (r_end - r >= 4u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            mt[m_off + c * 4u + k] =
                                mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                        }
                    }
                    m_off += cn * 4u;
                    r += 4u;
                }
                while (r_end - r >= 2u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c * 2u + 0u] =
                            mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c];
                        mt[m_off + c * 2u + 1u] =
                            mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c];
                    }
                    m_off += cn * 2u;
                    r += 2u;
                }
                if (r < r_end) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c] = mat_rm[static_cast<size_t>(r) * num_src + cb + c];
                    }
                }
                for (size_t sb = sb_m; sb < sb_m_end;) {
                    const size_t len = min_sz(kPackLen, sb_m_end - sb);
                    for (uint32_t c = 0u; c < cn; ++c) {
                        matmul_pack_copy<kPackLen>(spack[c], srcs[cb + c] + sb, len);
                    }
                    m_off = 0u;
                    r = r_blk;
                    while (r_end - r >= 8u) {
                        for (uint32_t k = 0u; k < 8u; ++k) dp_off[k] = dsts[r + k] + sb;
                        gfni_matmul_gf8_tile<8u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                        m_off += cn * 8u;
                        r += 8u;
                    }
                    while (r_end - r >= 4u) {
                        for (uint32_t k = 0u; k < 4u; ++k) dp_off[k] = dsts[r + k] + sb;
                        gfni_matmul_gf8_tile<4u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                        m_off += cn * 4u;
                        r += 4u;
                    }
                    while (r_end - r >= 2u) {
                        dp_off[0] = dsts[r + 0u] + sb;
                        dp_off[1] = dsts[r + 1u] + sb;
                        gfni_matmul_gf8_tile<2u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                        m_off += cn * 2u;
                        r += 2u;
                    }
                    if (r < r_end) {
                        dp_off[0] = dsts[r] + sb;
                        gfni_matmul_gf8_tile<1u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                    }
                    sb += len;
                }
                cb += cn;
            }
            sb_m = sb_m_end;
        }
        r_blk = r_end;
    }
}

void gfni_matmul_gf8(uint8_t* const* dsts,
                     uint32_t num_dst,
                     const uint8_t* const* srcs,
                     uint32_t num_src,
                     const uint8_t* mat_rm,
                     size_t byte_begin,
                     size_t byte_end,
                     bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
    const size_t total = byte_end - byte_begin;
    if (num_src == 0u) {
        if (!accumulate) {
            for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + byte_begin, 0, total);
        }
        return;
    }
    if (num_dst == 1u && total >= 256u) {
        gfni_matmul_gf8_m1_wide(dsts[0], srcs, num_src, mat_rm, byte_begin, byte_end, accumulate);
        return;
    }
    if (num_dst == 2u && total >= 128u) {
        gfni_matmul_gf8_m2_wide(dsts[0], dsts[1], srcs, num_src, mat_rm, mat_rm + num_src,
                                byte_begin, byte_end, accumulate);
        return;
    }
    if (num_dst >= 4u && num_src >= 8u && total >= 4096u &&
        matmul_rows_4k_aliased(srcs, num_src)) {
        gfni_matmul_gf8_packed(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end,
                               accumulate);
        return;
    }
    constexpr uint32_t kSrcBatch = 32u;
    constexpr size_t kSlab = 4096u;
    uint8_t mt[kSrcBatch * 8u];
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
        const bool acc = accumulate || (cb > 0u);
        uint32_t r = 0u;
        while (num_dst - r >= 8u) {
            for (uint32_t c = 0u; c < cn; ++c) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    mt[c * 8u + k] = mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                }
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<8u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
            r += 8u;
        }
        while (num_dst - r >= 4u) {
            for (uint32_t c = 0u; c < cn; ++c) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    mt[c * 4u + k] = mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                }
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<4u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
            r += 4u;
        }
        while (num_dst - r >= 2u) {
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c * 2u + 0u] = mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c];
                mt[c * 2u + 1u] = mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c];
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<2u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
            r += 2u;
        }
        if (r < num_dst) {
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c] = mat_rm[static_cast<size_t>(r) * num_src + cb + c];
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<1u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
        }
        cb += cn;
    }
}

template <uint32_t NR>
SERVAL_NOINLINE void gfni_matmul_gf16_tile(uint8_t* const* d0,
                                            uint8_t* const* d1,
                                            const uint8_t* const* s0,
                                            const uint8_t* const* s1,
                                            uint32_t nsrc,
                                            const LocTw16* mt,
                                            size_t len,
                                            bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u || NR == 4u);
    size_t off = 0u;
    if constexpr (NR == 2u) {
        // 64B (full cache line per plane) single-load NR=2 unroll:
        // 8 acc + 3 src/vx + 3 temp = 14 YMMs -> 0 spills on GCC & Clang, 0 half-line 4K eviction!
        for (; len - off >= 64u; off += 64u) {
            __m256i al0a = acc ? vload(d0[0] + off + 0u) : _mm256_setzero_si256();
            __m256i ah0a = acc ? vload(d1[0] + off + 0u) : _mm256_setzero_si256();
            __m256i al0b = acc ? vload(d0[0] + off + 32u) : _mm256_setzero_si256();
            __m256i ah0b = acc ? vload(d1[0] + off + 32u) : _mm256_setzero_si256();
            __m256i al1a = acc ? vload(d0[1] + off + 0u) : _mm256_setzero_si256();
            __m256i ah1a = acc ? vload(d1[1] + off + 0u) : _mm256_setzero_si256();
            __m256i al1b = acc ? vload(d0[1] + off + 32u) : _mm256_setzero_si256();
            __m256i ah1b = acc ? vload(d1[1] + off + 32u) : _mm256_setzero_si256();
            const LocTw16* mp = mt;
            for (uint32_t c = 0u; c < nsrc; ++c) {
                SERVAL_ASM_KEEP("+r"(mp));
                const uint8_t* const p0 = s0[c] + off;
                const uint8_t* const p1 = s1[c] + off;
                {
                    const __m256i v0 = vload(p0 + 0u);
                    const __m256i v1 = vload(p1 + 0u);
                    const __m256i vx = vxor(v0, v1);
                    const __m256i p0_0 = vgfmul(v0, vbcast8(mp[0].k0));
                    al0a = vxor(al0a, vxor(p0_0, vgfmul(v1, vbcast8(mp[0].k1))));
                    ah0a = vxor(ah0a, vxor(p0_0, vgfmul(vx, vbcast8(mp[0].k2))));
                    const __m256i p0_1 = vgfmul(v0, vbcast8(mp[1].k0));
                    al1a = vxor(al1a, vxor(p0_1, vgfmul(v1, vbcast8(mp[1].k1))));
                    ah1a = vxor(ah1a, vxor(p0_1, vgfmul(vx, vbcast8(mp[1].k2))));
                }
                {
                    const __m256i v0 = vload(p0 + 32u);
                    const __m256i v1 = vload(p1 + 32u);
                    const __m256i vx = vxor(v0, v1);
                    const __m256i p0_0 = vgfmul(v0, vbcast8(mp[0].k0));
                    al0b = vxor(al0b, vxor(p0_0, vgfmul(v1, vbcast8(mp[0].k1))));
                    ah0b = vxor(ah0b, vxor(p0_0, vgfmul(vx, vbcast8(mp[0].k2))));
                    const __m256i p0_1 = vgfmul(v0, vbcast8(mp[1].k0));
                    al1b = vxor(al1b, vxor(p0_1, vgfmul(v1, vbcast8(mp[1].k1))));
                    ah1b = vxor(ah1b, vxor(p0_1, vgfmul(vx, vbcast8(mp[1].k2))));
                }
                mp += 2u;
            }
            vstore(d0[0] + off + 0u, al0a);
            vstore(d1[0] + off + 0u, ah0a);
            vstore(d0[0] + off + 32u, al0b);
            vstore(d1[0] + off + 32u, ah0b);
            vstore(d0[1] + off + 0u, al1a);
            vstore(d1[1] + off + 0u, ah1a);
            vstore(d0[1] + off + 32u, al1b);
            vstore(d1[1] + off + 32u, ah1b);
        }
    }
    for (; len - off >= 32u; off += 32u) {
        __m256i al[NR];
        __m256i ah[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            if (acc) {
                al[r] = vload(d0[r] + off);
                ah[r] = vload(d1[r] + off);
            } else {
                al[r] = _mm256_setzero_si256();
                ah[r] = _mm256_setzero_si256();
            }
        }
        const LocTw16* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            SERVAL_ASM_KEEP("+r"(mp));
            const __m256i v0 = vload(s0[c] + off);
            const __m256i v1 = vload(s1[c] + off);
            const __m256i vx = vxor(v0, v1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m256i p0 = vgfmul(v0, vbcast8(mp[r].k0));
                al[r] = vxor(al[r], vxor(p0, vgfmul(v1, vbcast8(mp[r].k1))));
                ah[r] = vxor(ah[r], vxor(p0, vgfmul(vx, vbcast8(mp[r].k2))));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore(d0[r] + off, al[r]);
            vstore(d1[r] + off, ah[r]);
        }
    }
    if (len - off >= 16u) {
        __m128i al[NR];
        __m128i ah[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            if (acc) {
                al[r] = vload128(d0[r] + off);
                ah[r] = vload128(d1[r] + off);
            } else {
                al[r] = _mm_setzero_si128();
                ah[r] = _mm_setzero_si128();
            }
        }
        const LocTw16* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            SERVAL_ASM_KEEP("+r"(mp));
            const __m128i v0 = vload128(s0[c] + off);
            const __m128i v1 = vload128(s1[c] + off);
            const __m128i vx = vxor128(v0, v1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m128i p0 = vgfmul128(v0, vbcast8_128(mp[r].k0));
                al[r] = vxor128(al[r], vxor128(p0, vgfmul128(v1, vbcast8_128(mp[r].k1))));
                ah[r] = vxor128(ah[r], vxor128(p0, vgfmul128(vx, vbcast8_128(mp[r].k2))));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore128(d0[r] + off, al[r]);
            vstore128(d1[r] + off, ah[r]);
        }
        off += 16u;
    }
    const size_t rem = len - off;
    if (rem > 0u) {
        __m128i al[NR];
        __m128i ah[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            if (acc) {
                al[r] = matmul_load_tail16(d0[r] + off, rem);
                ah[r] = matmul_load_tail16(d1[r] + off, rem);
            } else {
                al[r] = _mm_setzero_si128();
                ah[r] = _mm_setzero_si128();
            }
        }
        const LocTw16* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            SERVAL_ASM_KEEP("+r"(mp));
            const __m128i v0 = matmul_load_tail16(s0[c] + off, rem);
            const __m128i v1 = matmul_load_tail16(s1[c] + off, rem);
            const __m128i vx = vxor128(v0, v1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m128i p0 = vgfmul128(v0, vbcast8_128(mp[r].k0));
                al[r] = vxor128(al[r], vxor128(p0, vgfmul128(v1, vbcast8_128(mp[r].k1))));
                ah[r] = vxor128(ah[r], vxor128(p0, vgfmul128(vx, vbcast8_128(mp[r].k2))));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            matmul_store_tail16(d0[r] + off, al[r], rem);
            matmul_store_tail16(d1[r] + off, ah[r], rem);
        }
    }
}

// Track W-5 +K: single-row register-resident 2-way ILP GF(2^16) matmul for len in {32, 64}.
// Preserves non-aliasing dst != src, arbitrary num_src (no kSrcBatch reload/cap), split & strided PlaneRows.
SERVAL_NOINLINE void gfni_matmul_gf16_m1_32(uint8_t* SERVAL_RESTRICT d0,
                                             uint8_t* SERVAL_RESTRICT d1,
                                             ConstPlaneRows srcs,
                                             uint32_t num_src,
                                             const uint16_t* mat_rm,
                                             size_t byte_begin,
                                             bool accumulate) noexcept {
    __m256i al0 = accumulate ? vload(d0) : _mm256_setzero_si256();
    __m256i ah0 = accumulate ? vload(d1) : _mm256_setzero_si256();
    __m256i al1 = _mm256_setzero_si256();
    __m256i ah1 = _mm256_setzero_si256();
    const uint8_t* const alpha_tbl = kLocAlphaMul.v;
    uint32_t c = 0u;
    for (; num_src - c >= 2u; c += 2u) {
        const uint16_t w_a = mat_rm[c];
        const uint16_t w_b = mat_rm[c + 1u];
        const uint8_t ka0 = loc_gf16_lo(w_a);
        const uint8_t wa1 = loc_gf16_hi(w_a);
        const uint8_t ka1 = alpha_tbl[wa1];
        const uint8_t ka2 = static_cast<uint8_t>(ka0 ^ wa1);
        const uint8_t kb0 = loc_gf16_lo(w_b);
        const uint8_t wb1 = loc_gf16_hi(w_b);
        const uint8_t kb1 = alpha_tbl[wb1];
        const uint8_t kb2 = static_cast<uint8_t>(kb0 ^ wb1);
        const __m256i va0 = vload(loc_plane_row_ptr(srcs, 0u, c) + byte_begin);
        const __m256i va1 = vload(loc_plane_row_ptr(srcs, 1u, c) + byte_begin);
        const __m256i vb0 = vload(loc_plane_row_ptr(srcs, 0u, c + 1u) + byte_begin);
        const __m256i vb1 = vload(loc_plane_row_ptr(srcs, 1u, c + 1u) + byte_begin);
        const __m256i pa0 = vgfmul(va0, vbcast8(ka0));
        const __m256i pb0 = vgfmul(vb0, vbcast8(kb0));
        al0 = vxor(al0, vxor(pa0, vgfmul(va1, vbcast8(ka1))));
        ah0 = vxor(ah0, vxor(pa0, vgfmul(vxor(va0, va1), vbcast8(ka2))));
        al1 = vxor(al1, vxor(pb0, vgfmul(vb1, vbcast8(kb1))));
        ah1 = vxor(ah1, vxor(pb0, vgfmul(vxor(vb0, vb1), vbcast8(kb2))));
    }
    al0 = vxor(al0, al1);
    ah0 = vxor(ah0, ah1);
    if (c < num_src) {
        const uint16_t w_a = mat_rm[c];
        const uint8_t ka0 = loc_gf16_lo(w_a);
        const uint8_t wa1 = loc_gf16_hi(w_a);
        const uint8_t ka1 = alpha_tbl[wa1];
        const uint8_t ka2 = static_cast<uint8_t>(ka0 ^ wa1);
        const __m256i va0 = vload(loc_plane_row_ptr(srcs, 0u, c) + byte_begin);
        const __m256i va1 = vload(loc_plane_row_ptr(srcs, 1u, c) + byte_begin);
        const __m256i pa0 = vgfmul(va0, vbcast8(ka0));
        al0 = vxor(al0, vxor(pa0, vgfmul(va1, vbcast8(ka1))));
        ah0 = vxor(ah0, vxor(pa0, vgfmul(vxor(va0, va1), vbcast8(ka2))));
    }
    vstore(d0, al0);
    vstore(d1, ah0);
}

SERVAL_NOINLINE void gfni_matmul_gf16_m1_64(uint8_t* SERVAL_RESTRICT d0,
                                             uint8_t* SERVAL_RESTRICT d1,
                                             ConstPlaneRows srcs,
                                             uint32_t num_src,
                                             const uint16_t* mat_rm,
                                             size_t byte_begin,
                                             bool accumulate) noexcept {
    __m256i al0 = accumulate ? vload(d0) : _mm256_setzero_si256();
    __m256i ah0 = accumulate ? vload(d1) : _mm256_setzero_si256();
    __m256i al1 = accumulate ? vload(d0 + 32u) : _mm256_setzero_si256();
    __m256i ah1 = accumulate ? vload(d1 + 32u) : _mm256_setzero_si256();
    const uint8_t* const alpha_tbl = kLocAlphaMul.v;
    for (uint32_t c = 0u; c < num_src; ++c) {
        const uint16_t w = mat_rm[c];
        if (w == 0u) continue;
        const uint8_t k0 = loc_gf16_lo(w);
        const uint8_t w1 = loc_gf16_hi(w);
        const uint8_t* const p0 = loc_plane_row_ptr(srcs, 0u, c) + byte_begin;
        const uint8_t* const p1 = loc_plane_row_ptr(srcs, 1u, c) + byte_begin;
        const __m256i v0_a = vload(p0);
        const __m256i v1_a = vload(p1);
        const __m256i v0_b = vload(p0 + 32u);
        const __m256i v1_b = vload(p1 + 32u);
        const __m256i vk0 = vbcast8(k0);
        const __m256i vk1 = vbcast8(alpha_tbl[w1]);
        const __m256i vk2 = vbcast8(static_cast<uint8_t>(k0 ^ w1));
        const __m256i p0_a = vgfmul(v0_a, vk0);
        const __m256i p0_b = vgfmul(v0_b, vk0);
        al0 = vxor(al0, vxor(p0_a, vgfmul(v1_a, vk1)));
        ah0 = vxor(ah0, vxor(p0_a, vgfmul(vxor(v0_a, v1_a), vk2)));
        al1 = vxor(al1, vxor(p0_b, vgfmul(v1_b, vk1)));
        ah1 = vxor(ah1, vxor(p0_b, vgfmul(vxor(v0_b, v1_b), vk2)));
    }
    vstore(d0, al0);
    vstore(d1, ah0);
    vstore(d0 + 32u, al1);
    vstore(d1 + 32u, ah1);
}

// Conflict-free NR == 1 GF(2^16) sequential streaming: 4 consecutive 32B vectors = 128B (2 cache
// lines/plane) per source; 8 acc + 3 vk + 3 temp = 14 YMMs -> 0 spills, 4x fewer broadcasts!
SERVAL_NOINLINE void gfni_matmul_gf16_m1_wide(uint8_t* SERVAL_RESTRICT d0,
                                               uint8_t* SERVAL_RESTRICT d1,
                                               ConstPlaneRows srcs,
                                               uint32_t num_src,
                                               const uint16_t* mat_rm,
                                               size_t byte_begin,
                                               size_t byte_end,
                                               bool accumulate) noexcept {
    const uint8_t* const alpha_tbl = kLocAlphaMul.v;
    size_t off = byte_begin;
    for (; byte_end - off >= 128u; off += 128u) {
        __m256i al0 = accumulate ? vload(d0 + off + 0u) : _mm256_setzero_si256();
        __m256i ah0 = accumulate ? vload(d1 + off + 0u) : _mm256_setzero_si256();
        __m256i al1 = accumulate ? vload(d0 + off + 32u) : _mm256_setzero_si256();
        __m256i ah1 = accumulate ? vload(d1 + off + 32u) : _mm256_setzero_si256();
        __m256i al2 = accumulate ? vload(d0 + off + 64u) : _mm256_setzero_si256();
        __m256i ah2 = accumulate ? vload(d1 + off + 64u) : _mm256_setzero_si256();
        __m256i al3 = accumulate ? vload(d0 + off + 96u) : _mm256_setzero_si256();
        __m256i ah3 = accumulate ? vload(d1 + off + 96u) : _mm256_setzero_si256();
        for (uint32_t c = 0u; c < num_src; ++c) {
            const uint16_t w = mat_rm[c];
            if (w == 0u) continue;
            const uint8_t k0 = loc_gf16_lo(w);
            const uint8_t w1 = loc_gf16_hi(w);
            const uint8_t* const p0 = loc_plane_row_ptr(srcs, 0u, c) + off;
            const uint8_t* const p1 = loc_plane_row_ptr(srcs, 1u, c) + off;
            const __m256i vk0 = vbcast8(k0);
            const __m256i vk1 = vbcast8(alpha_tbl[w1]);
            const __m256i vk2 = vbcast8(static_cast<uint8_t>(k0 ^ w1));
            {
                const __m256i v0 = vload(p0 + 0u);
                const __m256i v1 = vload(p1 + 0u);
                const __m256i m0 = vgfmul(v0, vk0);
                al0 = vxor(al0, vxor(m0, vgfmul(v1, vk1)));
                ah0 = vxor(ah0, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
            {
                const __m256i v0 = vload(p0 + 32u);
                const __m256i v1 = vload(p1 + 32u);
                const __m256i m0 = vgfmul(v0, vk0);
                al1 = vxor(al1, vxor(m0, vgfmul(v1, vk1)));
                ah1 = vxor(ah1, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
            {
                const __m256i v0 = vload(p0 + 64u);
                const __m256i v1 = vload(p1 + 64u);
                const __m256i m0 = vgfmul(v0, vk0);
                al2 = vxor(al2, vxor(m0, vgfmul(v1, vk1)));
                ah2 = vxor(ah2, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
            {
                const __m256i v0 = vload(p0 + 96u);
                const __m256i v1 = vload(p1 + 96u);
                const __m256i m0 = vgfmul(v0, vk0);
                al3 = vxor(al3, vxor(m0, vgfmul(v1, vk1)));
                ah3 = vxor(ah3, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
        }
        vstore(d0 + off + 0u, al0);
        vstore(d1 + off + 0u, ah0);
        vstore(d0 + off + 32u, al1);
        vstore(d1 + off + 32u, ah1);
        vstore(d0 + off + 64u, al2);
        vstore(d1 + off + 64u, ah2);
        vstore(d0 + off + 96u, al3);
        vstore(d1 + off + 96u, ah3);
    }
    if (off < byte_end) {
        constexpr uint32_t kSrcBatch = 32u;
        LocTw16 mt[kSrcBatch];
        const uint8_t* sp0[kSrcBatch];
        const uint8_t* sp1[kSrcBatch];
        uint8_t* dp0[1] = {d0 + off};
        uint8_t* dp1[1] = {d1 + off};
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
            for (uint32_t c = 0u; c < cn; ++c) {
                sp0[c] = loc_plane_row_ptr(srcs, 0u, cb + c) + off;
                sp1[c] = loc_plane_row_ptr(srcs, 1u, cb + c) + off;
                mt[c] = loc_make_tw16(mat_rm[cb + c]);
            }
            gfni_matmul_gf16_tile<1u>(dp0, dp1, sp0, sp1, cn, mt, byte_end - off,
                                      accumulate || (cb > 0u));
            cb += cn;
        }
    }
}

// Conflict-free L1d micro-panel packed GF(2^16) matmul for 4 KiB-aliased large-width streams.
// Macro-slabbed (4 KiB) for L2-resident dst across arbitrary K, with LocTw16 mt hoisted outside
// micro-panels (<= 13 KiB stack, zero L1d set conflicts via 320B = 5*64B odd packing stride).
SERVAL_NOINLINE void gfni_matmul_gf16_packed(PlaneRows dsts,
                                              uint32_t num_dst,
                                              ConstPlaneRows srcs,
                                              uint32_t num_src,
                                              const uint16_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    constexpr uint32_t kBatch = 10u;
    constexpr uint32_t kDstBlk = 32u;
    constexpr size_t kPackLen = 256u;
    constexpr size_t kPackStride = 320u;  // 5 * 64B: coprime to 64-set L1d -> zero set conflicts
    constexpr size_t kMacroSlab = 4096u;
    alignas(64) uint8_t spack[2][kBatch][kPackStride];
    const uint8_t* sp0[kBatch];
    const uint8_t* sp1[kBatch];
    const uint8_t* sp0_base[kBatch];
    const uint8_t* sp1_base[kBatch];
    uint8_t* dp0[4];
    uint8_t* dp1[4];
    LocTw16 mt[kDstBlk * kBatch];
    for (uint32_t c = 0u; c < kBatch; ++c) {
        sp0[c] = spack[0][c];
        sp1[c] = spack[1][c];
    }

    for (uint32_t r_blk = 0u; r_blk < num_dst;) {
        const uint32_t r_end = r_blk + min_u32(kDstBlk, num_dst - r_blk);
        for (size_t sb_m = byte_begin; sb_m < byte_end;) {
            const size_t sb_m_end = sb_m + min_sz(kMacroSlab, byte_end - sb_m);
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t cn = min_u32(kBatch, num_src - cb);
                const bool acc = accumulate || (cb > 0u);
                for (uint32_t c = 0u; c < cn; ++c) {
                    sp0_base[c] = loc_plane_row_ptr(srcs, 0u, cb + c);
                    sp1_base[c] = loc_plane_row_ptr(srcs, 1u, cb + c);
                }
                // Precompute LocTw16 mt ONCE per (r_blk, sb_m, cb) instead of every 256B!
                uint32_t m_off = 0u;
                uint32_t r = r_blk;
                while (r_end - r >= 4u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            mt[m_off + c * 4u + k] = loc_make_tw16(
                                mat_rm[static_cast<size_t>(r + k) * num_src + cb + c]);
                        }
                    }
                    m_off += cn * 4u;
                    r += 4u;
                }
                while (r_end - r >= 2u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c * 2u + 0u] = loc_make_tw16(
                            mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c]);
                        mt[m_off + c * 2u + 1u] = loc_make_tw16(
                            mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c]);
                    }
                    m_off += cn * 2u;
                    r += 2u;
                }
                if (r < r_end) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c] =
                            loc_make_tw16(mat_rm[static_cast<size_t>(r) * num_src + cb + c]);
                    }
                }
                for (size_t sb = sb_m; sb < sb_m_end;) {
                    const size_t len = min_sz(kPackLen, sb_m_end - sb);
                    for (uint32_t c = 0u; c < cn; ++c) {
                        matmul_pack_copy<kPackLen>(spack[0][c], sp0_base[c] + sb, len);
                        matmul_pack_copy<kPackLen>(spack[1][c], sp1_base[c] + sb, len);
                    }
                    m_off = 0u;
                    r = r_blk;
                    while (r_end - r >= 4u) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            dp0[k] = loc_plane_row_ptr(dsts, 0u, r + k) + sb;
                            dp1[k] = loc_plane_row_ptr(dsts, 1u, r + k) + sb;
                        }
                        gfni_matmul_gf16_tile<4u>(dp0, dp1, sp0, sp1, cn, mt + m_off, len, acc);
                        m_off += cn * 4u;
                        r += 4u;
                    }
                    while (r_end - r >= 2u) {
                        for (uint32_t k = 0u; k < 2u; ++k) {
                            dp0[k] = loc_plane_row_ptr(dsts, 0u, r + k) + sb;
                            dp1[k] = loc_plane_row_ptr(dsts, 1u, r + k) + sb;
                        }
                        gfni_matmul_gf16_tile<2u>(dp0, dp1, sp0, sp1, cn, mt + m_off, len, acc);
                        m_off += cn * 2u;
                        r += 2u;
                    }
                    if (r < r_end) {
                        dp0[0] = loc_plane_row_ptr(dsts, 0u, r) + sb;
                        dp1[0] = loc_plane_row_ptr(dsts, 1u, r) + sb;
                        gfni_matmul_gf16_tile<1u>(dp0, dp1, sp0, sp1, cn, mt + m_off, len, acc);
                    }
                    sb += len;
                }
                cb += cn;
            }
            sb_m = sb_m_end;
        }
        r_blk = r_end;
    }
}

SERVAL_NOINLINE void gfni_matmul_gf16_direct(PlaneRows dsts,
                                              uint32_t num_dst,
                                              ConstPlaneRows srcs,
                                              uint32_t num_src,
                                              const uint16_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    constexpr uint32_t kSrcBatch = 32u;
    constexpr size_t kSlab = 4096u;
    LocTw16 mt[kSrcBatch * 4u];
    const uint8_t* sp0_base[kSrcBatch];
    const uint8_t* sp1_base[kSrcBatch];
    const uint8_t* sp0[kSrcBatch];
    const uint8_t* sp1[kSrcBatch];
    uint8_t* dp0_base[4];
    uint8_t* dp1_base[4];
    uint8_t* dp0[4];
    uint8_t* dp1[4];

    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
        const bool acc = accumulate || (cb > 0u);
        for (uint32_t c = 0u; c < cn; ++c) {
            sp0_base[c] = loc_plane_row_ptr(srcs, 0u, cb + c);
            sp1_base[c] = loc_plane_row_ptr(srcs, 1u, cb + c);
        }
        uint32_t r = 0u;
        while (num_dst - r >= 4u) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                dp0_base[k] = loc_plane_row_ptr(dsts, 0u, r + k);
                dp1_base[k] = loc_plane_row_ptr(dsts, 1u, r + k);
            }
            for (uint32_t c = 0u; c < cn; ++c) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    mt[c * 4u + k] =
                        loc_make_tw16(mat_rm[static_cast<size_t>(r + k) * num_src + cb + c]);
                }
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) { sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb; }
                for (uint32_t k = 0u; k < 4u; ++k) { dp0[k] = dp0_base[k] + sb; dp1[k] = dp1_base[k] + sb; }
                gfni_matmul_gf16_tile<4u>(dp0, dp1, sp0, sp1, cn, mt, len, acc);
                sb += len;
            }
            r += 4u;
        }
        while (num_dst - r >= 2u) {
            for (uint32_t k = 0u; k < 2u; ++k) {
                dp0_base[k] = loc_plane_row_ptr(dsts, 0u, r + k);
                dp1_base[k] = loc_plane_row_ptr(dsts, 1u, r + k);
            }
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c * 2u + 0u] =
                    loc_make_tw16(mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c]);
                mt[c * 2u + 1u] =
                    loc_make_tw16(mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c]);
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) { sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb; }
                for (uint32_t k = 0u; k < 2u; ++k) { dp0[k] = dp0_base[k] + sb; dp1[k] = dp1_base[k] + sb; }
                gfni_matmul_gf16_tile<2u>(dp0, dp1, sp0, sp1, cn, mt, len, acc);
                sb += len;
            }
            r += 2u;
        }
        if (r < num_dst) {
            dp0_base[0] = loc_plane_row_ptr(dsts, 0u, r);
            dp1_base[0] = loc_plane_row_ptr(dsts, 1u, r);
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c] = loc_make_tw16(mat_rm[static_cast<size_t>(r) * num_src + cb + c]);
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) { sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb; }
                dp0[0] = dp0_base[0] + sb;
                dp1[0] = dp1_base[0] + sb;
                gfni_matmul_gf16_tile<1u>(dp0, dp1, sp0, sp1, cn, mt, len, acc);
                sb += len;
            }
        }
        cb += cn;
    }
}

void gfni_matmul_gf16(PlaneRows dsts,
                      uint32_t num_dst,
                      ConstPlaneRows srcs,
                      uint32_t num_src,
                      const uint16_t* mat_rm,
                      size_t byte_begin,
                      size_t byte_end,
                      bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
    const size_t total = byte_end - byte_begin;
    if (num_src == 0u) {
        if (!accumulate) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memset(loc_plane_row_ptr(dsts, 0u, r) + byte_begin, 0, total);
                std::memset(loc_plane_row_ptr(dsts, 1u, r) + byte_begin, 0, total);
            }
        }
        return;
    }
    if (num_dst == 1u) {
        if (total == 32u) {
            gfni_matmul_gf16_m1_32(loc_plane_row_ptr(dsts, 0u, 0u) + byte_begin,
                                   loc_plane_row_ptr(dsts, 1u, 0u) + byte_begin,
                                   srcs, num_src, mat_rm, byte_begin, accumulate);
            return;
        }
        if (total == 64u) {
            gfni_matmul_gf16_m1_64(loc_plane_row_ptr(dsts, 0u, 0u) + byte_begin,
                                   loc_plane_row_ptr(dsts, 1u, 0u) + byte_begin,
                                   srcs, num_src, mat_rm, byte_begin, accumulate);
            return;
        }
        if (total >= 128u) {
            gfni_matmul_gf16_m1_wide(loc_plane_row_ptr(dsts, 0u, 0u),
                                     loc_plane_row_ptr(dsts, 1u, 0u),
                                     srcs, num_src, mat_rm, byte_begin, byte_end, accumulate);
            return;
        }
    }
    if (num_dst >= 2u && num_src >= 8u && total >= 4096u &&
        matmul_plane_rows_4k_aliased(srcs, num_src)) {
        gfni_matmul_gf16_packed(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end,
                                accumulate);
        return;
    }
    gfni_matmul_gf16_direct(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end, accumulate);
}


constexpr KernelTable kAvx2GfniKernelTable{
    IsaLevel::Avx2Gfni,
    "AVX2+GFNI",
    &gfni_xor_buf,
    &gfni_scale_gf8,
    &gfni_mul_add_gf8,
    &gfni_scale_gf16,
    &gfni_mul_add_gf16,
    &gfni_scale_gf32,
    &gfni_mul_add_gf32,
    &gfni_matmul_gf8,
    &gfni_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kAvx2GfniKernelTable),
              "kAvx2GfniKernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kAvx2GfniKernelTable) == 0u,
              "kAvx2GfniKernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx2_gfni() noexcept {
    return kAvx2GfniKernelTable;
}

}  // namespace detail
}  // namespace serval
