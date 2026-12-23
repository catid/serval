// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure AVX2 (vpshufb split-nibble LUT, NO GFNI, NO AVX-512/EVEX) compute
// kernels for Serval.
//
// Compiled strictly with: -mavx2 -mssse3 -mno-pclmul -mno-vpclmulqdq -mno-gfni -mno-avx512*
//
// Microarchitecture & ISA-isolation guarantees:
//   - All helpers, tables, and templates live inside an anonymous namespace
//     (zero weak/COMDAT symbols even in -O0 Debug builds).
//   - Zero heap allocations, zero exceptions, zero RTTI, zero STL containers.
//   - 16-YMM zero-spill discipline across GF(2^8) Fused R8/R4/R2, PhiLCH16
//     2-pass 6-LUT-hoisted R2x2 (<=24 KiB L1d tiles), PhiLCH32 R2, and L1d
//     pre-split 6/9-nibble panel Cauchy matmul (0 YMM stack spills).

#if defined(__x86_64__) || defined(_M_X64)

#if !defined(__AVX2__)
# error "src/internal/kernels/kernels_avx2.cpp must be compiled with -mavx2"
#endif
#if defined(__GFNI__) || defined(__AVX512F__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__)
# error "src/internal/kernels/kernels_avx2.cpp forbids GFNI, PCLMUL/VPCLMULQDQ, and AVX-512 instructions"
#endif

#include "internal/kernels/kernels.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER)
# include <intrin.h>
#endif
#include <immintrin.h>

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
# define AVX2_PIN_PTR(p) ((void)0)
# define AVX2_PIN_YMM(v) ((void)0)
# define AVX2_HOT_INLINE SERVAL_FORCE_INLINE
#else
# define AVX2_PIN_PTR(p) asm volatile("" : "+r"(p))
# define AVX2_PIN_YMM(v) asm volatile("" : "+x"(v))
# if defined(__OPTIMIZE__)
#  define AVX2_HOT_INLINE SERVAL_FORCE_INLINE
# else
#  define AVX2_HOT_INLINE inline
# endif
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

SERVAL_FORCE_INLINE __m256i bcast_16b_aligned(const uint8_t* ptr) noexcept {
    return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(ptr)));
}

SERVAL_FORCE_INLINE __m128i load_16b_aligned(const uint8_t* ptr) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(ptr));
}

SERVAL_FORCE_INLINE __m128i gf8_mul_vec128(__m128i x,
                                            __m128i lo_tbl,
                                            __m128i hi_tbl,
                                            __m128i mask_0f) noexcept {
    const __m128i lo_n = _mm_and_si128(x, mask_0f);
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_n), _mm_shuffle_epi8(hi_tbl, hi_n));
}

SERVAL_FORCE_INLINE __m128i gf8_mul_xor_vec128(__m128i acc,
                                                __m128i x,
                                                __m128i lo_tbl,
                                                __m128i hi_tbl,
                                                __m128i mask_0f) noexcept {
    const __m128i lo_n = _mm_and_si128(x, mask_0f);
    acc = _mm_xor_si128(acc, _mm_shuffle_epi8(lo_tbl, lo_n));
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(acc, _mm_shuffle_epi8(hi_tbl, hi_n));
}

SERVAL_FORCE_INLINE void gf8_mac1_1tbl128(__m128i& a0,
                                           __m128i x,
                                           const NibblePair* tbl_base,
                                           uint8_t c,
                                           __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX2_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        a0 = _mm_xor_si128(a0, _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f)));
        AVX2_PIN_YMM(a0);
    }
    AVX2_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        a0 = _mm_xor_si128(a0, _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f)));
        AVX2_PIN_YMM(a0);
    }
}

SERVAL_FORCE_INLINE void gf8_mac2_1tbl128(__m128i& a0,
                                           __m128i& a1,
                                           __m128i x,
                                           const NibblePair* tbl_base,
                                           uint8_t c,
                                           __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX2_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
    }
    AVX2_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
    }
}

SERVAL_FORCE_INLINE void gf8_mac4_1tbl128(__m128i& a0,
                                           __m128i& a1,
                                           __m128i& a2,
                                           __m128i& a3,
                                           __m128i x,
                                           const NibblePair* tbl_base,
                                           uint8_t c,
                                           __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX2_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
        AVX2_PIN_YMM(a2);
        AVX2_PIN_YMM(a3);
    }
    AVX2_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
        AVX2_PIN_YMM(a2);
        AVX2_PIN_YMM(a3);
    }
}

SERVAL_FORCE_INLINE __m256i gf8_mul_vec(__m256i x,
                                         __m256i lo_tbl,
                                         __m256i hi_tbl,
                                         __m256i mask_0f) noexcept {
    const __m256i lo_n = _mm256_and_si256(x, mask_0f);
    const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo_n),
                            _mm256_shuffle_epi8(hi_tbl, hi_n));
}

// Ultra-low-pressure 1-table-at-a-time nibble MAC helpers (only 2 scratch YMMs total:
// 1 table register + 1 nibble/shuffle temp -> <= 11 YMMs live even with 8 data YMMs!).
SERVAL_FORCE_INLINE void gf8_mac1_1tbl(__m256i& a0,
                                        __m256i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m256i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX2_PIN_PTR(e);
    {
        const __m256i lo = bcast_16b_aligned(e->lo);
        const __m256i t = _mm256_shuffle_epi8(lo, _mm256_and_si256(x, mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        AVX2_PIN_YMM(a0);
    }
    AVX2_PIN_PTR(e);
    {
        const __m256i hi = bcast_16b_aligned(e->hi);
        const __m256i t =
            _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        AVX2_PIN_YMM(a0);
    }
}

SERVAL_FORCE_INLINE void gf8_mac2_1tbl(__m256i& a0,
                                        __m256i& a1,
                                        __m256i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m256i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX2_PIN_PTR(e);
    {
        const __m256i lo = bcast_16b_aligned(e->lo);
        const __m256i t = _mm256_shuffle_epi8(lo, _mm256_and_si256(x, mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        a1 = _mm256_xor_si256(a1, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
    }
    AVX2_PIN_PTR(e);
    {
        const __m256i hi = bcast_16b_aligned(e->hi);
        const __m256i t =
            _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        a1 = _mm256_xor_si256(a1, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
    }
}

SERVAL_FORCE_INLINE void gf8_mac4_1tbl(__m256i& a0,
                                        __m256i& a1,
                                        __m256i& a2,
                                        __m256i& a3,
                                        __m256i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m256i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX2_PIN_PTR(e);
    {
        const __m256i lo = bcast_16b_aligned(e->lo);
        const __m256i t = _mm256_shuffle_epi8(lo, _mm256_and_si256(x, mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        a1 = _mm256_xor_si256(a1, t);
        a2 = _mm256_xor_si256(a2, t);
        a3 = _mm256_xor_si256(a3, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
        AVX2_PIN_YMM(a2);
        AVX2_PIN_YMM(a3);
    }
    AVX2_PIN_PTR(e);
    {
        const __m256i hi = bcast_16b_aligned(e->hi);
        const __m256i t =
            _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        a1 = _mm256_xor_si256(a1, t);
        a2 = _mm256_xor_si256(a2, t);
        a3 = _mm256_xor_si256(a3, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
        AVX2_PIN_YMM(a2);
        AVX2_PIN_YMM(a3);
    }
}

// ============================================================================
// 1. Contiguous Vector Primitives
// ============================================================================

SERVAL_NOINLINE void avx2_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
        const __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u));
        const __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d0, s0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(d1, s1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_xor_si256(d2, s2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_xor_si256(d3, s3));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(d, s));
    }
    if (nbytes - i >= 16u) {
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d, s));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

SERVAL_NOINLINE void avx2_scale_gf8(uint8_t* dst,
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
    const NibblePair& np = kNibbleTbl.entry[c];
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i lo_tbl = bcast_16b_aligned(np.lo);
        const __m256i hi_tbl = bcast_16b_aligned(np.hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                gf8_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo_tbl = load_16b_aligned(np.lo);
        const __m128i hi_tbl = load_16b_aligned(np.hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         gf8_mul_vec128(v0, lo_tbl, hi_tbl, mask_0f));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
    }
}

SERVAL_NOINLINE void avx2_mul_add_gf8(uint8_t* dst,
                                       const uint8_t* src,
                                       uint8_t c,
                                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        avx2_xor_buf(dst, src, nbytes);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[c];
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i lo_tbl = bcast_16b_aligned(np.lo);
        const __m256i hi_tbl = bcast_16b_aligned(np.hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, gf8_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                                _mm256_xor_si256(d1, gf8_mul_vec(s1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d0, gf8_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo_tbl = load_16b_aligned(np.lo);
        const __m128i hi_tbl = load_16b_aligned(np.hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_xor_si128(d0, gf8_mul_vec128(s0, lo_tbl, hi_tbl, mask_0f)));
        i += 16u;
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

SERVAL_NOINLINE void avx2_scale_gf16_general(uint8_t* d0,
                                              uint8_t* d1,
                                              const uint8_t* s0,
                                              const uint8_t* s1,
                                              LocalTw16 tw,
                                              size_t nbytes) noexcept {
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
            const __m256i lo_a = _mm256_and_si256(a0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i lo_b = _mm256_and_si256(a1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_xor_si256(p0, p1));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_xor_si256(p0, p2));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
        const __m128i lo_a = _mm_and_si128(a0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(a0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a), _mm_shuffle_epi8(hi0, hi_a));
        const __m128i lo_b = _mm_and_si128(a1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(a1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), _mm_xor_si128(p0, p1));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s), _mm_shuffle_epi8(hi2, hi_s));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), _mm_xor_si128(p0, p2));
        i += 16u;
    }
    if (i < nbytes) {
        scale_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void avx2_scale_gf16(uint8_t* d0,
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
        if (d0 != s0) std::memcpy(d0, s0, nbytes);
        if (d1 != s1) std::memcpy(d1, s1, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(c);
    if (tw.is_sub != 0u) {
        avx2_scale_gf8(d0, s0, tw.k0, nbytes);
        avx2_scale_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    avx2_scale_gf16_general(d0, d1, s0, s1, tw, nbytes);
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

SERVAL_NOINLINE void avx2_mul_add_gf16_general(uint8_t* d0,
                                                uint8_t* d1,
                                                const uint8_t* s0,
                                                const uint8_t* s1,
                                                LocalTw16 tw,
                                                size_t nbytes) noexcept {
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
            const __m256i lo_a = _mm256_and_si256(a0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(a0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i lo_b = _mm256_and_si256(a1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(a1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i cur0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),
                                _mm256_xor_si256(cur0, _mm256_xor_si256(p0, p1)));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            const __m256i cur1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),
                                _mm256_xor_si256(cur1, _mm256_xor_si256(p0, p2)));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
        const __m128i lo_a = _mm_and_si128(a0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(a0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a), _mm_shuffle_epi8(hi0, hi_a));
        const __m128i lo_b = _mm_and_si128(a1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(a1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i cur0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i),
                         _mm_xor_si128(cur0, _mm_xor_si128(p0, p1)));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s), _mm_shuffle_epi8(hi2, hi_s));
        const __m128i cur1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i),
                         _mm_xor_si128(cur1, _mm_xor_si128(p0, p2)));
        i += 16u;
    }
    if (i < nbytes) {
        mul_add_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void avx2_mul_add_gf16(uint8_t* d0,
                       uint8_t* d1,
                       const uint8_t* s0,
                       const uint8_t* s1,
                       uint16_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        avx2_xor_buf(d0, s0, nbytes);
        avx2_xor_buf(d1, s1, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(c);
    if (tw.is_sub != 0u) {
        avx2_mul_add_gf8(d0, s0, tw.k0, nbytes);
        avx2_mul_add_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    avx2_mul_add_gf16_general(d0, d1, s0, s1, tw, nbytes);
}

// 9-step P0-free GF(2^32) direct-accumulation MAC (1 table at a time -> <= 11 YMMs peak!).
SERVAL_FORCE_INLINE void gf32_mac_lo_m0_m1(__m256i& a0,
                                            __m256i& a1,
                                            __m256i& a2,
                                            __m256i& a3,
                                            __m256i s0,
                                            __m256i s1,
                                            __m256i s2,
                                            __m256i s3,
                                            const uint8_t* twk,
                                            const NibblePair* tbl_base,
                                            __m256i mask_0f) noexcept {
    AVX2_PIN_PTR(twk);
    gf8_mac4_1tbl(a0, a1, a2, a3, s0, tbl_base, twk[0], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a2, s1, tbl_base, twk[1], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl(a1, a3, _mm256_xor_si256(s0, s1), tbl_base, twk[2], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a1, s2, tbl_base, twk[3], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl(a0, s3, tbl_base, twk[4], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl(a1, _mm256_xor_si256(s2, s3), tbl_base, twk[5], mask_0f);
}

SERVAL_FORCE_INLINE void gf32_mac_hi_m2(__m256i& a2,
                                         __m256i& a3,
                                         __m256i sum0,
                                         __m256i sum1,
                                         const uint8_t* twk,
                                         const NibblePair* tbl_base,
                                         __m256i mask_0f) noexcept {
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl(a2, a3, sum0, tbl_base, twk[6], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl(a2, sum1, tbl_base, twk[7], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl(a3, _mm256_xor_si256(sum0, sum1), tbl_base, twk[8], mask_0f);
}

SERVAL_FORCE_INLINE void gf32_mac_lo_m0_m1_128(__m128i& a0,
                                                __m128i& a1,
                                                __m128i& a2,
                                                __m128i& a3,
                                                __m128i s0,
                                                __m128i s1,
                                                __m128i s2,
                                                __m128i s3,
                                                const uint8_t* twk,
                                                const NibblePair* tbl_base,
                                                __m128i mask_0f) noexcept {
    AVX2_PIN_PTR(twk);
    gf8_mac4_1tbl128(a0, a1, a2, a3, s0, tbl_base, twk[0], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl128(a0, a2, s1, tbl_base, twk[1], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl128(a1, a3, _mm_xor_si128(s0, s1), tbl_base, twk[2], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl128(a0, a1, s2, tbl_base, twk[3], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl128(a0, s3, tbl_base, twk[4], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl128(a1, _mm_xor_si128(s2, s3), tbl_base, twk[5], mask_0f);
}

SERVAL_FORCE_INLINE void gf32_mac_hi_m2_128(__m128i& a2,
                                             __m128i& a3,
                                             __m128i sum0,
                                             __m128i sum1,
                                             const uint8_t* twk,
                                             const NibblePair* tbl_base,
                                             __m128i mask_0f) noexcept {
    AVX2_PIN_PTR(twk);
    gf8_mac2_1tbl128(a2, a3, sum0, tbl_base, twk[6], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl128(a2, sum1, tbl_base, twk[7], mask_0f);
    AVX2_PIN_PTR(twk);
    gf8_mac1_1tbl128(a3, _mm_xor_si128(sum0, sum1), tbl_base, twk[8], mask_0f);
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

SERVAL_NOINLINE void avx2_scale_gf32_general_slab(const PlaneSlab& d,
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
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0p + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1p + i));
        __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2p + i));
        __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3p + i));
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
        s0 = _mm256_xor_si256(s0, s2);
        s1 = _mm256_xor_si256(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), a3);
    }
    if (nbytes - i >= 16u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        const __m128i mask_0f128 = _mm256_castsi256_si128(mask_0f);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0p + i));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1p + i));
        __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2p + i));
        __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3p + i));
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128();
        __m128i a3 = _mm_setzero_si128();
        gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), a1);
        s0 = _mm_xor_si128(s0, s2);
        s1 = _mm_xor_si128(s1, s3);
        gf32_mac_hi_m2_128(a2, a3, s0, s1, twk, tbl_base, mask_0f128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + i), a3);
        i += 16u;
    }
    if (i < nbytes) {
        scale_gf32_tail_slab(d, od, s, os, c, i, nbytes);
    }
}

void avx2_scale_gf32_slab(const PlaneSlab& d,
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
            if (d.p[q] + od != s.p[q] + os) std::memcpy(d.p[q] + od, s.p[q] + os, nbytes);
        }
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) avx2_scale_gf8(d.p[q] + od, s.p[q] + os, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        avx2_scale_gf16(d.p[0] + od, d.p[1] + od, s.p[0] + os, s.p[1] + os, c16, nbytes);
        avx2_scale_gf16(d.p[2] + od, d.p[3] + od, s.p[2] + os, s.p[3] + os, c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    avx2_scale_gf32_general_slab(d, od, s, os, &tw, c, nbytes);
}

void avx2_scale_gf32(uint8_t* const d[4],
                     const uint8_t* const s[4],
                     uint32_t c,
                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const PlaneSlab ds{{d[0], d[1], d[2], d[3]}, 0u};
    const ConstPlaneSlab ss{{s[0], s[1], s[2], s[3]}, 0u};
    avx2_scale_gf32_slab(ds, 0u, ss, 0u, c, nbytes);
}

SERVAL_NOINLINE void avx2_mul_add_gf32_general_slab(const PlaneSlab& d,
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
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0p + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1p + i));
        __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2p + i));
        __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3p + i));
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
        s0 = _mm256_xor_si256(s0, s2);
        s1 = _mm256_xor_si256(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), a3);
    }
    if (nbytes - i >= 16u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        const __m128i mask_0f128 = _mm256_castsi256_si128(mask_0f);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0p + i));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1p + i));
        __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2p + i));
        __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3p + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d3 + i));
        gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), a1);
        s0 = _mm_xor_si128(s0, s2);
        s1 = _mm_xor_si128(s1, s3);
        gf32_mac_hi_m2_128(a2, a3, s0, s1, twk, tbl_base, mask_0f128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + i), a3);
        i += 16u;
    }
    if (i < nbytes) {
        mul_add_gf32_tail_slab(d, od, s, os, c, i, nbytes);
    }
}

void avx2_mul_add_gf32_slab(const PlaneSlab& d,
                            size_t od,
                            const ConstPlaneSlab& s,
                            size_t os,
                            uint32_t c,
                            size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) avx2_xor_buf(d.p[q] + od, s.p[q] + os, nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) avx2_mul_add_gf8(d.p[q] + od, s.p[q] + os, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        avx2_mul_add_gf16(d.p[0] + od, d.p[1] + od, s.p[0] + os, s.p[1] + os, c16, nbytes);
        avx2_mul_add_gf16(d.p[2] + od, d.p[3] + od, s.p[2] + os, s.p[3] + os, c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    avx2_mul_add_gf32_general_slab(d, od, s, os, &tw, c, nbytes);
}

void avx2_mul_add_gf32(uint8_t* const d[4],
                       const uint8_t* const s[4],
                       uint32_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    const PlaneSlab ds{{d[0], d[1], d[2], d[3]}, 0u};
    const ConstPlaneSlab ss{{s[0], s[1], s[2], s[3]}, 0u};
    avx2_mul_add_gf32_slab(ds, 0u, ss, 0u, c, nbytes);
}

// ============================================================================
// 4. L1/L2-Tiled Cauchy MatMul (Pre-Split Panel + Hoisted-LUT, 0 Spills)
// ============================================================================

inline constexpr uint32_t kMatSrcBatch = 32u;

template <int Rows>
SERVAL_NOINLINE void avx2_matmul_gf8_tile(uint8_t* const dsts[Rows],
                                           const uint8_t* const* srcs,
                                           const uint8_t* mat_col,
                                           uint32_t num_cols,
                                           size_t len,
                                           bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t pos = 0u;
    static_assert(Rows >= 1 && Rows <= 4);
    auto unroll_r = []<typename Fn>(Fn&& fn) SERVAL_LOC_LAMBDA_INLINE {
        fn.template operator()<0>();
        if constexpr (Rows >= 2) fn.template operator()<1>();
        if constexpr (Rows >= 3) fn.template operator()<2>();
        if constexpr (Rows >= 4) fn.template operator()<3>();
    };
    if constexpr (Rows == 1) {
        for (; len - pos >= 128u; pos += 128u) {
            __m256i a0, a1, a2, a3;
            if (accumulate) {
                a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + pos));
                a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + pos + 32u));
                a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + pos + 64u));
                a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[0] + pos + 96u));
            } else {
                a0 = _mm256_setzero_si256();
                a1 = _mm256_setzero_si256();
                a2 = _mm256_setzero_si256();
                a3 = _mm256_setzero_si256();
            }
            for (uint32_t j = 0u; j < num_cols; ++j) {
                const uint8_t c = mat_col[j];
                if (c == 0u) continue;
                const uint8_t* const sp = srcs[j] + pos;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u));
                const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u));
                const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u));
                if (c == 1u) {
                    a0 = _mm256_xor_si256(a0, x0);
                    a1 = _mm256_xor_si256(a1, x1);
                    a2 = _mm256_xor_si256(a2, x2);
                    a3 = _mm256_xor_si256(a3, x3);
                } else {
                    const NibblePair* entry = &tbl_base[c];
                    AVX2_PIN_PTR(entry);
                    const __m256i lo_tbl = bcast_16b_aligned(entry->lo);
                    const __m256i hi_tbl = bcast_16b_aligned(entry->hi);
                    a0 = _mm256_xor_si256(a0, _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x0, mask_0f)));
                    a1 = _mm256_xor_si256(a1, _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x1, mask_0f)));
                    a2 = _mm256_xor_si256(a2, _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x2, mask_0f)));
                    a3 = _mm256_xor_si256(a3, _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(x3, mask_0f)));
                    a0 = _mm256_xor_si256(a0, _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f)));
                    a1 = _mm256_xor_si256(a1, _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f)));
                    a2 = _mm256_xor_si256(a2, _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(x2, 4), mask_0f)));
                    a3 = _mm256_xor_si256(a3, _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(x3, 4), mask_0f)));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + pos), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + pos + 32u), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + pos + 64u), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[0] + pos + 96u), a3);
        }
    }
    for (; len - pos >= 32u; pos += 32u) {
        __m256i acc[Rows];
        if (accumulate) {
            unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                acc[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos));
            });
        } else {
            unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                acc[r] = _mm256_setzero_si256();
            });
        }
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + pos));
            const __m256i lo_n = _mm256_and_si256(x, mask_0f);
            const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
            const uint8_t* mc = mat_col + static_cast<size_t>(j) * static_cast<size_t>(Rows);
            unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                const uint8_t c = mc[r];
                if (c == 0u) return;
                if (c == 1u) {
                    acc[r] = _mm256_xor_si256(acc[r], x);
                } else {
                    const NibblePair* entry = &tbl_base[c];
                    AVX2_PIN_PTR(entry);
                    const __m256i lo_tbl = bcast_16b_aligned(entry->lo);
                    const __m256i hi_tbl = bcast_16b_aligned(entry->hi);
                    acc[r] = _mm256_xor_si256(acc[r], _mm256_shuffle_epi8(lo_tbl, lo_n));
                    acc[r] = _mm256_xor_si256(acc[r], _mm256_shuffle_epi8(hi_tbl, hi_n));
                }
            });
        }
        unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos), acc[r]);
        });
    }
    if (len - pos >= 16u) {
        const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
        __m128i a0 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dsts[0] + pos))
                                : _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128();
        __m128i a3 = _mm_setzero_si128();
        if (accumulate) {
            if constexpr (Rows >= 2) {
                a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dsts[1] + pos));
            }
            if constexpr (Rows >= 3) {
                a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dsts[2] + pos));
            }
            if constexpr (Rows >= 4) {
                a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dsts[3] + pos));
            }
        }
        auto mac_r = [&](__m128i& acc, uint8_t c, __m128i x, __m128i lo_n, __m128i hi_n) noexcept {
            if (c == 0u) return;
            if (c == 1u) {
                acc = _mm_xor_si128(acc, x);
                return;
            }
            const NibblePair* entry = &tbl_base[c];
            AVX2_PIN_PTR(entry);
            acc = _mm_xor_si128(acc, _mm_shuffle_epi8(load_16b_aligned(entry->lo), lo_n));
            acc = _mm_xor_si128(acc, _mm_shuffle_epi8(load_16b_aligned(entry->hi), hi_n));
        };
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[j] + pos));
            const __m128i lo_n = _mm_and_si128(x, mask_0f_128);
            const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f_128);
            const uint8_t* mc = mat_col + static_cast<size_t>(j) * static_cast<size_t>(Rows);
            mac_r(a0, mc[0], x, lo_n, hi_n);
            if constexpr (Rows >= 2) mac_r(a1, mc[1], x, lo_n, hi_n);
            if constexpr (Rows >= 3) mac_r(a2, mc[2], x, lo_n, hi_n);
            if constexpr (Rows >= 4) mac_r(a3, mc[3], x, lo_n, hi_n);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[0] + pos), a0);
        if constexpr (Rows >= 2) _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[1] + pos), a1);
        if constexpr (Rows >= 3) _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[2] + pos), a2);
        if constexpr (Rows >= 4) _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[3] + pos), a3);
        pos += 16u;
    }
    for (; pos < len; ++pos) {
        uint8_t acc[Rows];
        for (int r = 0; r < Rows; ++r) acc[r] = accumulate ? dsts[r][pos] : 0u;
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const uint8_t x = srcs[j][pos];
            const uint8_t lo_n = static_cast<uint8_t>(x & 0x0Fu);
            const uint8_t hi_n = static_cast<uint8_t>(x >> 4u);
            const uint8_t* mc = mat_col + static_cast<size_t>(j) * static_cast<size_t>(Rows);
            for (int r = 0; r < Rows; ++r) {
                const uint8_t c = mc[r];
                if (c != 0u) {
                    const NibblePair& np = kNibbleTbl.entry[c];
                    acc[r] = static_cast<uint8_t>(acc[r] ^ np.lo[lo_n] ^ np.hi[hi_n]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) dsts[r][pos] = acc[r];
    }
}

template <int Rows>
inline void avx2_matmul_gf8_run_panel(uint8_t* const* dsts,
                                      uint32_t r0,
                                      const uint8_t* const sp[kMatSrcBatch],
                                      uint32_t cb,
                                      uint32_t cn,
                                      uint32_t num_src,
                                      const uint8_t* mat_row_major,
                                      size_t sb,
                                      size_t len,
                                      bool acc_this) noexcept {
    uint8_t* dp[Rows];
    for (int r = 0; r < Rows; ++r) dp[r] = dsts[r0 + static_cast<uint32_t>(r)] + sb;
    const uint8_t* asp[kMatSrcBatch];
    uint8_t mc[kMatSrcBatch * Rows];
    uint32_t ac = 0u;
    for (uint32_t j = 0u; j < cn; ++j) {
        bool any = false;
        uint8_t col_c[Rows];
        for (int r = 0; r < Rows; ++r) {
            const uint8_t c = mat_row_major[static_cast<size_t>(r0 + static_cast<uint32_t>(r)) *
                                                num_src +
                                            (cb + j)];
            col_c[r] = c;
            if (c != 0u) any = true;
        }
        if (!any) continue;
        asp[ac] = sp[j];
        for (int r = 0; r < Rows; ++r) {
            mc[static_cast<size_t>(ac) * static_cast<size_t>(Rows) + static_cast<size_t>(r)] =
                col_c[r];
        }
        ++ac;
    }
    if (ac == 0u) {
        if (!acc_this) {
            for (int r = 0; r < Rows; ++r) std::memset(dp[r], 0, len);
        }
        return;
    }
    avx2_matmul_gf8_tile<Rows>(dp, asp, mc, ac, len, acc_this);
}

SERVAL_NOINLINE void avx2_matmul_gf8_m1(uint8_t* SERVAL_RESTRICT dst_base,
                                        const uint8_t* const* srcs,
                                        uint32_t num_src,
                                        const uint8_t* coeffs,
                                        size_t byte_begin,
                                        size_t byte_end,
                                        bool accumulate) noexcept {
    constexpr size_t kTile = 2048u;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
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
                    for (; pos + 64u <= len; pos += 64u) {
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 32u));
                        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + pos));
                        const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + pos + 32u));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), _mm256_xor_si256(d0, x0));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 32u), _mm256_xor_si256(d1, x1));
                    }
                    for (; pos + 32u <= len; pos += 32u) {
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
                        const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + pos));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), _mm256_xor_si256(d0, x0));
                    }
                    for (; pos < len; ++pos) dp[pos] ^= sp[pos];
                }
                wrote = true;
                continue;
            }
            const NibblePair* entry = &tbl_base[c];
            AVX2_PIN_PTR(entry);
            const __m256i lo_tbl = _mm256_broadcastsi128_si256(load_16b_aligned(entry->lo));
            const __m256i hi_tbl = _mm256_broadcastsi128_si256(load_16b_aligned(entry->hi));
            if (!wrote) {
                for (; pos + 64u <= len; pos += 64u) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 32u));
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                    const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo0),
                                                        _mm256_shuffle_epi8(hi_tbl, hi0));
                    const __m256i p1 = _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo1),
                                                        _mm256_shuffle_epi8(hi_tbl, hi1));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), p0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 32u), p1);
                }
                for (; pos + 32u <= len; pos += 32u) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo0),
                                                        _mm256_shuffle_epi8(hi_tbl, hi0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), p0);
                }
                if (len - pos >= 16u) {
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                    const __m128i lo0 = _mm_and_si128(x0, mask_0f_128);
                    const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f_128);
                    const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_tbl), lo0),
                                                     _mm_shuffle_epi8(_mm256_castsi256_si128(hi_tbl), hi0));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), p0);
                    pos += 16u;
                }
                for (; pos < len; ++pos) {
                    const uint8_t x = sp[pos];
                    dp[pos] = static_cast<uint8_t>(entry->lo[x & 0x0Fu] ^ entry->hi[x >> 4u]);
                }
                wrote = true;
            } else {
                for (; pos + 64u <= len; pos += 64u) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos + 32u));
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    const __m256i lo1 = _mm256_and_si256(x1, mask_0f);
                    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                    const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo0),
                                                        _mm256_shuffle_epi8(hi_tbl, hi0));
                    const __m256i p1 = _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo1),
                                                        _mm256_shuffle_epi8(hi_tbl, hi1));
                    const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + pos));
                    const __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + pos + 32u));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), _mm256_xor_si256(d0, p0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos + 32u), _mm256_xor_si256(d1, p1));
                }
                for (; pos + 32u <= len; pos += 32u) {
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + pos));
                    const __m256i lo0 = _mm256_and_si256(x0, mask_0f);
                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                    const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo0),
                                                        _mm256_shuffle_epi8(hi_tbl, hi0));
                    const __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + pos));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + pos), _mm256_xor_si256(d0, p0));
                }
                if (len - pos >= 16u) {
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                    const __m128i lo0 = _mm_and_si128(x0, mask_0f_128);
                    const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f_128);
                    const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(_mm256_castsi256_si128(lo_tbl), lo0),
                                                     _mm_shuffle_epi8(_mm256_castsi256_si128(hi_tbl), hi0));
                    const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + pos));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), _mm_xor_si128(d0, p0));
                    pos += 16u;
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

void avx2_matmul_gf8(uint8_t* const* dsts,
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
        avx2_matmul_gf8_m1(dsts[0], srcs, num_src, mat_row_major, byte_begin, byte_end, accumulate);
        return;
    }
    constexpr size_t kSlab = 512u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kMatSrcBatch, num_src - cb);
            const bool acc_this = accumulate || (cb > 0u);
            const uint8_t* sp[kMatSrcBatch];
            for (uint32_t j = 0u; j < cn; ++j) sp[j] = srcs[cb + j] + sb;
            for (uint32_t r0 = 0u; r0 < num_dst;) {
                const uint32_t rcnt = min_u32(4u, num_dst - r0);
                switch (rcnt) {
                    case 4u:
                        avx2_matmul_gf8_run_panel<4>(dsts, r0, sp, cb, cn, num_src, mat_row_major,
                                                     sb, len, acc_this);
                        break;
                    case 3u:
                        avx2_matmul_gf8_run_panel<3>(dsts, r0, sp, cb, cn, num_src, mat_row_major,
                                                     sb, len, acc_this);
                        break;
                    case 2u:
                        avx2_matmul_gf8_run_panel<2>(dsts, r0, sp, cb, cn, num_src, mat_row_major,
                                                     sb, len, acc_this);
                        break;
                    default:
                        avx2_matmul_gf8_run_panel<1>(dsts, r0, sp, cb, cn, num_src, mat_row_major,
                                                     sb, len, acc_this);
                        break;
                }
                r0 += rcnt;
            }
            cb += cn;
        }
        sb += len;
    }
}

// --- GF(2^16) Pre-Split 6-Nibble L1d Panel + Hoisted-LUT Strict-16-YMM MatMul ---

inline constexpr uint32_t kMat16Batch = 12u;
inline constexpr size_t kMat16Strip = 128u;
inline constexpr size_t kMat16OuterSlab = 1024u;

template <int NV>
SERVAL_NOINLINE void avx2_presplit_gf16_panel(uint8_t* SERVAL_RESTRICT panel,
                                               const uint8_t* const* sp0,
                                               const uint8_t* const* sp1,
                                               const uint8_t* col_need,
                                               uint32_t cn,
                                               size_t strip_off) noexcept {
    constexpr size_t kVecBytes = static_cast<size_t>(NV) * 32u;
    constexpr size_t kColBytes = 6u * kVecBytes;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    for (uint32_t j = 0u; j < cn; ++j) {
        const uint8_t need = col_need[j];
        if (need == 0u) continue;
        const uint8_t* p0 = sp0[j] + strip_off;
        const uint8_t* p1 = sp1[j] + strip_off;
        uint8_t* dst = panel + static_cast<size_t>(j) * kColBytes;
        for (int v = 0; v < NV; ++v) {
            const size_t vo = static_cast<size_t>(v) * 32u;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + vo));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + vo));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 0u * kVecBytes + vo),
                               _mm256_and_si256(x0, mask_0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 1u * kVecBytes + vo),
                               _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 2u * kVecBytes + vo),
                               _mm256_and_si256(x1, mask_0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 3u * kVecBytes + vo),
                               _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f));
            if ((need & 2u) != 0u) {
                const __m256i x2 = _mm256_xor_si256(x0, x1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 4u * kVecBytes + vo),
                                   _mm256_and_si256(x2, mask_0f));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 5u * kVecBytes + vo),
                                   _mm256_and_si256(_mm256_srli_epi16(x2, 4), mask_0f));
            }
        }
    }
}

template <int NV>
SERVAL_NOINLINE void avx2_matmul_gf16_row_strip(uint8_t* SERVAL_RESTRICT d0,
                                                 uint8_t* SERVAL_RESTRICT d1,
                                                 const uint8_t* SERVAL_RESTRICT panel,
                                                 const uint8_t* const* sp0,
                                                 const uint8_t* const* sp1,
                                                 const uint16_t* mat_row,
                                                 uint32_t cn,
                                                 size_t strip_off,
                                                 bool accumulate) noexcept {
    constexpr size_t kVecBytes = static_cast<size_t>(NV) * 32u;
    constexpr size_t kColBytes = 6u * kVecBytes;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const uint8_t* alpha_mul = kNibbleTbl.alpha_mul;

    // Explicit scalar YMM accumulators prevent GCC SRA from parking >64B __m256i[3..4] on stack.
    __m256i a0_0 = _mm256_setzero_si256();
    __m256i a1_0 = _mm256_setzero_si256();
    __m256i a0_1 = _mm256_setzero_si256();
    __m256i a1_1 = _mm256_setzero_si256();
    __m256i a0_2 = _mm256_setzero_si256();
    __m256i a1_2 = _mm256_setzero_si256();
    __m256i a0_3 = _mm256_setzero_si256();
    __m256i a1_3 = _mm256_setzero_si256();
    if (accumulate) {
        a0_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0));
        a1_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1));
        if constexpr (NV >= 2) {
            a0_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + 32u));
            a1_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + 32u));
        }
        if constexpr (NV >= 3) {
            a0_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + 64u));
            a1_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + 64u));
        }
        if constexpr (NV >= 4) {
            a0_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + 96u));
            a1_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + 96u));
        }
    }

    auto mac1 = [](__m256i& acc, __m256i lo, __m256i hi, const uint8_t* plo,
                   const uint8_t* phi) noexcept {
        const __m256i p = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(plo))),
            _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(phi))));
        acc = _mm256_xor_si256(acc, p);
    };
    auto mac2 = [](__m256i& x0, __m256i& x1, __m256i lo, __m256i hi, const uint8_t* plo,
                   const uint8_t* phi) noexcept {
        const __m256i p = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(plo))),
            _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(phi))));
        x0 = _mm256_xor_si256(x0, p);
        x1 = _mm256_xor_si256(x1, p);
    };

    // 2*NV <= 8 live acc YMMs + 2 hoisted LUT YMMs + 2 temps <= 12/16 YMMs (0 spills!).
    for (uint32_t j = 0u; j < cn; ++j) {
        const uint16_t c = mat_row[j];
        if (c == 0u) continue;
        if (c == 1u) {
            const uint8_t* p0 = sp0[j] + strip_off;
            const uint8_t* p1 = sp1[j] + strip_off;
            a0_0 = _mm256_xor_si256(a0_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)));
            a1_0 = _mm256_xor_si256(a1_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
            if constexpr (NV >= 2) {
                a0_1 = _mm256_xor_si256(
                    a0_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 32u)));
                a1_1 = _mm256_xor_si256(
                    a1_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 32u)));
            }
            if constexpr (NV >= 3) {
                a0_2 = _mm256_xor_si256(
                    a0_2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 64u)));
                a1_2 = _mm256_xor_si256(
                    a1_2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 64u)));
            }
            if constexpr (NV >= 4) {
                a0_3 = _mm256_xor_si256(
                    a0_3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 96u)));
                a1_3 = _mm256_xor_si256(
                    a1_3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 96u)));
            }
            continue;
        }
        const uint8_t* col_p = panel + static_cast<size_t>(j) * kColBytes;
        const uint8_t k0 = local_gf16_lo(c);
        const uint8_t w1 = local_gf16_hi(c);
        if (w1 == 0u) {
            AVX2_PIN_PTR(col_p);
            const NibblePair* e0 = &tbl_base[k0];
            AVX2_PIN_PTR(e0);
            const __m256i lo = bcast_16b_aligned(e0->lo);
            const __m256i hi = bcast_16b_aligned(e0->hi);
            mac1(a0_0, lo, hi, col_p + 0u * kVecBytes, col_p + 1u * kVecBytes);
            mac1(a1_0, lo, hi, col_p + 2u * kVecBytes, col_p + 3u * kVecBytes);
            if constexpr (NV >= 2) {
                mac1(a0_1, lo, hi, col_p + 0u * kVecBytes + 32u, col_p + 1u * kVecBytes + 32u);
                mac1(a1_1, lo, hi, col_p + 2u * kVecBytes + 32u, col_p + 3u * kVecBytes + 32u);
            }
            if constexpr (NV >= 3) {
                mac1(a0_2, lo, hi, col_p + 0u * kVecBytes + 64u, col_p + 1u * kVecBytes + 64u);
                mac1(a1_2, lo, hi, col_p + 2u * kVecBytes + 64u, col_p + 3u * kVecBytes + 64u);
            }
            if constexpr (NV >= 4) {
                mac1(a0_3, lo, hi, col_p + 0u * kVecBytes + 96u, col_p + 1u * kVecBytes + 96u);
                mac1(a1_3, lo, hi, col_p + 2u * kVecBytes + 96u, col_p + 3u * kVecBytes + 96u);
            }
            continue;
        }
        AVX2_PIN_PTR(col_p);
        if (k0 != 0u) {
            const NibblePair* e0 = &tbl_base[k0];
            AVX2_PIN_PTR(e0);
            const __m256i lo = bcast_16b_aligned(e0->lo);
            const __m256i hi = bcast_16b_aligned(e0->hi);
            mac2(a0_0, a1_0, lo, hi, col_p + 0u * kVecBytes, col_p + 1u * kVecBytes);
            if constexpr (NV >= 2) {
                mac2(a0_1, a1_1, lo, hi, col_p + 0u * kVecBytes + 32u,
                     col_p + 1u * kVecBytes + 32u);
            }
            if constexpr (NV >= 3) {
                mac2(a0_2, a1_2, lo, hi, col_p + 0u * kVecBytes + 64u,
                     col_p + 1u * kVecBytes + 64u);
            }
            if constexpr (NV >= 4) {
                mac2(a0_3, a1_3, lo, hi, col_p + 0u * kVecBytes + 96u,
                     col_p + 1u * kVecBytes + 96u);
            }
        }
        {
            const NibblePair* e1 = &tbl_base[alpha_mul[w1]];
            AVX2_PIN_PTR(e1);
            const __m256i lo = bcast_16b_aligned(e1->lo);
            const __m256i hi = bcast_16b_aligned(e1->hi);
            mac1(a0_0, lo, hi, col_p + 2u * kVecBytes, col_p + 3u * kVecBytes);
            if constexpr (NV >= 2) {
                mac1(a0_1, lo, hi, col_p + 2u * kVecBytes + 32u, col_p + 3u * kVecBytes + 32u);
            }
            if constexpr (NV >= 3) {
                mac1(a0_2, lo, hi, col_p + 2u * kVecBytes + 64u, col_p + 3u * kVecBytes + 64u);
            }
            if constexpr (NV >= 4) {
                mac1(a0_3, lo, hi, col_p + 2u * kVecBytes + 96u, col_p + 3u * kVecBytes + 96u);
            }
        }
        const uint8_t k2 = static_cast<uint8_t>(k0 ^ w1);
        if (k2 != 0u) {
            const NibblePair* e2 = &tbl_base[k2];
            AVX2_PIN_PTR(e2);
            const __m256i lo = bcast_16b_aligned(e2->lo);
            const __m256i hi = bcast_16b_aligned(e2->hi);
            mac1(a1_0, lo, hi, col_p + 4u * kVecBytes, col_p + 5u * kVecBytes);
            if constexpr (NV >= 2) {
                mac1(a1_1, lo, hi, col_p + 4u * kVecBytes + 32u, col_p + 5u * kVecBytes + 32u);
            }
            if constexpr (NV >= 3) {
                mac1(a1_2, lo, hi, col_p + 4u * kVecBytes + 64u, col_p + 5u * kVecBytes + 64u);
            }
            if constexpr (NV >= 4) {
                mac1(a1_3, lo, hi, col_p + 4u * kVecBytes + 96u, col_p + 5u * kVecBytes + 96u);
            }
        }
    }

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0), a0_0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1), a1_0);
    if constexpr (NV >= 2) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 32u), a0_1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + 32u), a1_1);
    }
    if constexpr (NV >= 3) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 64u), a0_2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + 64u), a1_2);
    }
    if constexpr (NV >= 4) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + 96u), a0_3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + 96u), a1_3);
    }
}

SERVAL_NOINLINE void avx2_matmul_gf16_panel_vec(const PlaneRows& dsts,
                                                 uint32_t num_dst,
                                                 const ConstPlaneRows& srcs,
                                                 uint32_t num_src,
                                                 const uint16_t* mat_row_major,
                                                 size_t byte_begin,
                                                 size_t vec_end,
                                                 bool accumulate) noexcept {
    // 32 cols x 6 nibble streams x 128 B = 24,576 B (24.0 KiB, L1d-resident!).
    alignas(32) uint8_t panel[kMat16Batch * 6u * kMat16Strip];
    for (size_t sl = byte_begin; sl < vec_end;) {
        const size_t sl_len = min_sz(kMat16OuterSlab, vec_end - sl);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kMat16Batch, num_src - cb);
            const bool acc_this = accumulate || (cb != 0u);
            const uint8_t* sp0[kMat16Batch];
            const uint8_t* sp1[kMat16Batch];
            uint8_t col_need[kMat16Batch];
            for (uint32_t j = 0u; j < cn; ++j) {
                sp0[j] = pr_const(srcs, 0u, cb + j) + sl;
                sp1[j] = pr_const(srcs, 1u, cb + j) + sl;
                col_need[j] = 0u;
            }
            for (uint32_t r = 0u; r < num_dst; ++r) {
                const uint16_t* mr = mat_row_major + static_cast<size_t>(r) * num_src + cb;
                for (uint32_t j = 0u; j < cn; ++j) {
                    const uint16_t c = mr[j];
                    if (c <= 1u) continue;
                    const uint8_t k0 = local_gf16_lo(c);
                    const uint8_t w1 = local_gf16_hi(c);
                    if (w1 == 0u) {
                        col_need[j] |= 1u;
                    } else {
                        col_need[j] |= ((k0 ^ w1) != 0u) ? uint8_t{3u} : uint8_t{1u};
                    }
                }
            }
            for (size_t st = 0u; st < sl_len;) {
                const size_t strip_len = min_sz(kMat16Strip, sl_len - st);
                const size_t nv = strip_len >> 5u;
                const size_t dst_off = sl + st;
                switch (nv) {
                    case 4u:
                        avx2_presplit_gf16_panel<4>(panel, sp0, sp1, col_need, cn, st);
                        for (uint32_t r = 0u; r < num_dst; ++r) {
                            avx2_matmul_gf16_row_strip<4>(
                                pr_mut(dsts, 0u, r) + dst_off, pr_mut(dsts, 1u, r) + dst_off, panel,
                                sp0, sp1, mat_row_major + static_cast<size_t>(r) * num_src + cb, cn,
                                st, acc_this);
                        }
                        break;
                    case 3u:
                        avx2_presplit_gf16_panel<3>(panel, sp0, sp1, col_need, cn, st);
                        for (uint32_t r = 0u; r < num_dst; ++r) {
                            avx2_matmul_gf16_row_strip<3>(
                                pr_mut(dsts, 0u, r) + dst_off, pr_mut(dsts, 1u, r) + dst_off, panel,
                                sp0, sp1, mat_row_major + static_cast<size_t>(r) * num_src + cb, cn,
                                st, acc_this);
                        }
                        break;
                    case 2u:
                        avx2_presplit_gf16_panel<2>(panel, sp0, sp1, col_need, cn, st);
                        for (uint32_t r = 0u; r < num_dst; ++r) {
                            avx2_matmul_gf16_row_strip<2>(
                                pr_mut(dsts, 0u, r) + dst_off, pr_mut(dsts, 1u, r) + dst_off, panel,
                                sp0, sp1, mat_row_major + static_cast<size_t>(r) * num_src + cb, cn,
                                st, acc_this);
                        }
                        break;
                    default:
                        avx2_presplit_gf16_panel<1>(panel, sp0, sp1, col_need, cn, st);
                        for (uint32_t r = 0u; r < num_dst; ++r) {
                            avx2_matmul_gf16_row_strip<1>(
                                pr_mut(dsts, 0u, r) + dst_off, pr_mut(dsts, 1u, r) + dst_off, panel,
                                sp0, sp1, mat_row_major + static_cast<size_t>(r) * num_src + cb, cn,
                                st, acc_this);
                        }
                        break;
                }
                st += strip_len;
            }
            cb += cn;
        }
        sl += sl_len;
    }
}

SERVAL_NOINLINE_NOVEC void avx2_matmul_gf16_scalar_tail(const PlaneRows& dsts,
                                                         uint32_t num_dst,
                                                         const ConstPlaneRows& srcs,
                                                         uint32_t num_src,
                                                         const uint16_t* mat_row_major,
                                                         size_t tail_begin,
                                                         size_t byte_end,
                                                         bool accumulate) noexcept {
    for (uint32_t r = 0u; r < num_dst; ++r) {
        uint8_t* d0 = pr_mut(dsts, 0u, r);
        uint8_t* d1 = pr_mut(dsts, 1u, r);
        const uint16_t* mr = mat_row_major + static_cast<size_t>(r) * num_src;
        for (size_t pos = tail_begin; pos < byte_end; ++pos) {
            uint16_t acc = accumulate ? local_gf16_pack(d0[pos], d1[pos]) : 0u;
            for (uint32_t j = 0u; j < num_src; ++j) {
                const uint16_t c = mr[j];
                if (c != 0u) {
                    const uint16_t xv =
                        local_gf16_pack(pr_const(srcs, 0u, j)[pos], pr_const(srcs, 1u, j)[pos]);
                    acc = static_cast<uint16_t>(acc ^ gf16_mul_lut(xv, c));
                }
            }
            d0[pos] = local_gf16_lo(acc);
            d1[pos] = local_gf16_hi(acc);
        }
    }
}

SERVAL_NOINLINE void avx2_matmul_gf16_m1_vec(uint8_t* d0,
                                              uint8_t* d1,
                                              const ConstPlaneRows& srcs,
                                              uint32_t num_src,
                                              const uint16_t* mat_row,
                                              size_t byte_begin,
                                              size_t vec_end,
                                              bool accumulate) noexcept {
    for (size_t sl = byte_begin; sl < vec_end;) {
        const size_t sl_len = min_sz(kMat16OuterSlab, vec_end - sl);
        uint8_t* dst0 = d0 + sl;
        uint8_t* dst1 = d1 + sl;
        bool acc_this = accumulate;
        for (uint32_t j = 0u; j < num_src; ++j) {
            const uint16_t c = mat_row[j];
            if (c == 0u) continue;
            const uint8_t* s0 = pr_const(srcs, 0u, j) + sl;
            const uint8_t* s1 = pr_const(srcs, 1u, j) + sl;
            if (!acc_this) {
                avx2_scale_gf16(dst0, dst1, s0, s1, c, sl_len);
                acc_this = true;
            } else {
                avx2_mul_add_gf16(dst0, dst1, s0, s1, c, sl_len);
            }
        }
        if (!acc_this) {
            std::memset(dst0, 0, sl_len);
            std::memset(dst1, 0, sl_len);
        }
        sl += sl_len;
    }
}

SERVAL_NOINLINE void avx2_matmul_gf16_xmm16(const PlaneRows& dsts,
                                             uint32_t num_dst,
                                             const ConstPlaneRows& srcs,
                                             uint32_t num_src,
                                             const uint16_t* mat_row_major,
                                             size_t col_off,
                                             bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    for (uint32_t r = 0u; r < num_dst; ++r) {
        uint8_t* d0 = pr_mut(dsts, 0u, r) + col_off;
        uint8_t* d1 = pr_mut(dsts, 1u, r) + col_off;
        __m128i a0 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0))
                                : _mm_setzero_si128();
        __m128i a1 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1))
                                : _mm_setzero_si128();
        const uint16_t* mr = mat_row_major + static_cast<size_t>(r) * num_src;
        for (uint32_t j = 0u; j < num_src; ++j) {
            const uint16_t c = mr[j];
            if (c == 0u) continue;
            const __m128i x0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr_const(srcs, 0u, j) + col_off));
            const __m128i x1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr_const(srcs, 1u, j) + col_off));
            if (c == 1u) {
                a0 = _mm_xor_si128(a0, x0);
                a1 = _mm_xor_si128(a1, x1);
                continue;
            }
            const LocalTw16 tw = make_local_tw16(c);
            if (tw.is_sub != 0u) {
                const NibblePair* e = &tbl_base[tw.k0];
                AVX2_PIN_PTR(e);
                const __m128i lo = load_16b_aligned(e->lo);
                const __m128i hi = load_16b_aligned(e->hi);
                a0 = gf8_mul_xor_vec128(a0, x0, lo, hi, mask_0f);
                a1 = gf8_mul_xor_vec128(a1, x1, lo, hi, mask_0f);
                continue;
            }
            if (tw.k0 != 0u) {
                gf8_mac2_1tbl128(a0, a1, x0, tbl_base, tw.k0, mask_0f);
            }
            if (tw.k1 != 0u) {
                gf8_mac1_1tbl128(a0, x1, tbl_base, tw.k1, mask_0f);
            }
            if (tw.k2 != 0u) {
                gf8_mac1_1tbl128(a1, _mm_xor_si128(x0, x1), tbl_base, tw.k2, mask_0f);
            }
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1), a1);
    }
}

void avx2_matmul_gf16(PlaneRows dsts,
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
    const size_t total_bytes = byte_end - byte_begin;
    const size_t vec_bytes = total_bytes & ~size_t{31u};
    if (vec_bytes != 0u) {
        if (num_dst <= 2u) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                avx2_matmul_gf16_m1_vec(pr_mut(dsts, 0u, r), pr_mut(dsts, 1u, r), srcs, num_src,
                                        mat_row_major + static_cast<size_t>(r) * num_src,
                                        byte_begin, byte_begin + vec_bytes, accumulate);
            }
        } else {
            avx2_matmul_gf16_panel_vec(dsts, num_dst, srcs, num_src, mat_row_major, byte_begin,
                                       byte_begin + vec_bytes, accumulate);
        }
    }
    size_t rem_begin = byte_begin + vec_bytes;
    if (byte_end - rem_begin >= 16u) {
        avx2_matmul_gf16_xmm16(dsts, num_dst, srcs, num_src, mat_row_major, rem_begin, accumulate);
        rem_begin += 16u;
    }
    if (rem_begin < byte_end) {
        avx2_matmul_gf16_scalar_tail(dsts, num_dst, srcs, num_src, mat_row_major, rem_begin,
                                     byte_end, accumulate);
    }
}


constexpr KernelTable kAvx2KernelTable{
    IsaLevel::Avx2,
    "AVX2",
    &avx2_xor_buf,
    &avx2_scale_gf8,
    &avx2_mul_add_gf8,
    &avx2_scale_gf16,
    &avx2_mul_add_gf16,
    &avx2_scale_gf32,
    &avx2_mul_add_gf32,
    &avx2_matmul_gf8,
    &avx2_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kAvx2KernelTable),
              "kAvx2KernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kAvx2KernelTable) == 0u,
              "kAvx2KernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx2() noexcept {
    return kAvx2KernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // defined(__x86_64__) || defined(_M_X64)
