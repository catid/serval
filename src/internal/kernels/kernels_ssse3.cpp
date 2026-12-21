// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure 128-bit legacy x86-64 SSSE3 (pshufb split-nibble LUT, NO AVX/VEX, NO AVX2,
// NO GFNI, NO AVX-512/EVEX) compute kernels for Serval.
//
// Compiled strictly with: -mssse3 -mno-pclmul -mno-vpclmulqdq (NO -mavx, NO -mavx2, NO -mgfni, NO EVEX)
// GCC standalone builds must also pass -mno-sse2avx (CMake does): -msse2avx re-encodes legacy
// SSE as VEX without defining __AVX__, so the preprocessor guards below cannot detect it.
//
// Microarchitecture & ISA-isolation guarantees:
//   - All helpers, tables, and templates live inside an anonymous namespace
//     (zero weak/COMDAT symbols even in -O0 Debug builds).
//   - Zero heap allocations, zero exceptions, zero RTTI, zero STL containers.
//   - 16-XMM register discipline across GF(2^8) Fused R8/R4/R2, PhiLCH16 Fused R4/R2,
//     PhiLCH32 R2, deriv_novel and L2-tiled Cauchy matmul: 0 XMM %rsp spills/reloads inside
//     the innermost vector loops (measured on Clang 20.1.8 and GCC 13.3, -O3, -mssse3). Remaining XMM stack traffic is outside those loops (twiddle-table setup,
//     per-batch prep, scalar tails).
//   - Strictly bounded NibblePair indexing (&tbl_base[c], zero [expr.add]/4 UB).

// Forbidden-feature diagnostic applies to every x86 target (incl. standalone 32-bit builds);
// the implementation below is x86-64 only.
#if !defined(_M_ARM64EC) &&                                                    \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
// IsaLevel::Ssse3 is dispatched on SSSE3 alone (serval_cpuid.cpp, zero PCLMUL), so this TU
// must not assume any later extension either. Checked on every compiler (incl. clang-cl, which
// defines _MSC_VER but honors /clang:-m*); native MSVC defines none of these macros.
#if defined(__SSE4_1__) || defined(__SSE4_2__) || defined(__SSE4A__) || defined(__3dNOW__) ||    \
    defined(__3dNOW_A__) || defined(__POPCNT__) || defined(__ABM__) || defined(__CRC32__) ||     \
    ((defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)) ||                      \
    defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AES__) || defined(__VAES__) || defined(__KL__) || \
    defined(__WIDEKL__) || defined(__SHA__) || defined(__SHA512__) || defined(__SM3__) ||        \
    defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || defined(__LZCNT__) ||           \
    defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || defined(__RDRND__) ||          \
    defined(__RDSEED__) || defined(__RTM__) || defined(__HLE__) || defined(__CLFLUSHOPT__) ||    \
    defined(__CLWB__) || defined(__CLZERO__) || defined(__CLDEMOTE__) ||                         \
    defined(__WBNOINVD__) || defined(__WAITPKG__) || defined(__SERIALIZE__) ||                   \
    defined(__TSXLDTRK__) || defined(__UINTR__) || defined(__HRESET__) ||                        \
    defined(__PTWRITE__) || defined(__RDPID__) || defined(__RDPRU__) || defined(__INVPCID__) ||  \
    defined(__USERMSR__) || defined(__MOVRS__) || defined(__FSGSBASE__) || defined(__XSAVE__) || \
    defined(__XSAVEOPT__) || defined(__XSAVEC__) || defined(__XSAVES__) ||                       \
    defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PREFETCHI__) ||                 \
    defined(__SHSTK__) || defined(__ENQCMD__) || defined(__LWP__) || defined(__SGX__) ||         \
    defined(__PCONFIG__) || defined(__CMPCCXADD__) || defined(__RAOINT__) || defined(__FMA__) || \
    defined(__FMA4__) || defined(__XOP__) || defined(__F16C__) || defined(__AVX__) ||            \
    defined(__AVX2__) || defined(__AVXVNNI__) || defined(__AVXIFMA__) ||                         \
    defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) ||        \
    defined(__GFNI__) || defined(__EVEX256__) || defined(__EVEX512__) || defined(__AVX512F__) || \
    defined(__AVX512VL__) || defined(__AVX512BW__) || defined(__AVX512DQ__) ||                   \
    defined(__AVX512CD__) || defined(__AVX512ER__) || defined(__AVX512PF__) ||                   \
    defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || defined(__AVX512IFMA__) ||         \
    defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || defined(__AVX512VNNI__) ||            \
    defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || defined(__AVX512BF16__) ||      \
    defined(__AVX512FP16__) || defined(__AVX512VP2INTERSECT__) || defined(__AVX10_1__) ||        \
    defined(__AVX10_1_512__) || defined(__AVX10_2__) || defined(__AVX10_2_512__) ||              \
    defined(__AMX_TILE__) || defined(__AMX_INT8__) || defined(__AMX_BF16__) ||                   \
    defined(__AMX_FP16__) || defined(__AMX_FP8__) || defined(__AMX_COMPLEX__) ||                 \
    defined(__AMX_AVX512__) || defined(__AMX_MOVRS__) || defined(__AMX_TF32__) ||                \
    defined(__AMX_TRANSPOSE__) || defined(__APX_F__) || defined(__EGPR__) ||                     \
    defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) ||       \
    defined(__NF__) || defined(__ZU__) ||                                                        \
    defined(__CF__) || (defined(__AVX10_VER__) && __AVX10_VER__ > 0)
# error "src/internal/kernels/kernels_ssse3.cpp forbids every ISA extension beyond SSSE3 (no PCLMUL, VEX/AVX, SSE4.x, POPCNT, BMI, LZCNT, FMA, F16C, AES, SHA, GFNI, AVX-512, ...)"
#endif
#endif

#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(_M_X64))

#if !defined(_MSC_VER) || defined(__clang__)
# if !defined(__SSSE3__)
#  error "src/internal/kernels/kernels_ssse3.cpp must be compiled with -mssse3"
# endif
#endif

#include "internal/kernels/kernels.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tmmintrin.h>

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
# define SSSE3_PIN_PTR(p) ((void)0)
# define SSSE3_PIN_XMM(v) ((void)0)
#else
# define SSSE3_PIN_PTR(p) asm volatile("" : "+r"(p))
# define SSSE3_PIN_XMM(v) asm volatile("" : "+x"(v))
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

SERVAL_FORCE_INLINE __m128i load_16b_aligned(const uint8_t* ptr) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(ptr));
}

SERVAL_FORCE_INLINE __m128i gf8_mul_vec(__m128i x,
                                         __m128i lo_tbl,
                                         __m128i hi_tbl,
                                         __m128i mask_0f) noexcept {
    const __m128i lo_n = _mm_and_si128(x, mask_0f);
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_n), _mm_shuffle_epi8(hi_tbl, hi_n));
}

// Ultra-low-pressure 1-table-at-a-time nibble MAC helpers:
// Loads single-use lo/hi directly so destructive pshufb consumes the table reg
// in-place (zero movdqa copies and <= 11 XMMs live even with 8 data XMMs!).
SERVAL_FORCE_INLINE void gf8_mac1_1tbl(__m128i& a0,
                                        __m128i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    SSSE3_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        SSSE3_PIN_XMM(a0);
    }
    SSSE3_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        SSSE3_PIN_XMM(a0);
    }
}

SERVAL_FORCE_INLINE void gf8_mac2_1tbl(__m128i& a0,
                                        __m128i& a1,
                                        __m128i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    SSSE3_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        SSSE3_PIN_XMM(a0);
        SSSE3_PIN_XMM(a1);
    }
    SSSE3_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        SSSE3_PIN_XMM(a0);
        SSSE3_PIN_XMM(a1);
    }
}

SERVAL_FORCE_INLINE void gf8_mac4_1tbl(__m128i& a0,
                                        __m128i& a1,
                                        __m128i& a2,
                                        __m128i& a3,
                                        __m128i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    SSSE3_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        SSSE3_PIN_XMM(a0);
        SSSE3_PIN_XMM(a1);
        SSSE3_PIN_XMM(a2);
        SSSE3_PIN_XMM(a3);
    }
    SSSE3_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        SSSE3_PIN_XMM(a0);
        SSSE3_PIN_XMM(a1);
        SSSE3_PIN_XMM(a2);
        SSSE3_PIN_XMM(a3);
    }
}

// ============================================================================
// 1. Contiguous Vector Primitives
// ============================================================================

SERVAL_NOINLINE void ssse3_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        const __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32u));
        const __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48u));
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u));
        const __m128i d2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 32u));
        const __m128i d3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 48u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d0, s0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), _mm_xor_si128(d1, s1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u), _mm_xor_si128(d2, s2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u), _mm_xor_si128(d3, s3));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(d, s));
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

SERVAL_NOINLINE void ssse3_scale_gf8(uint8_t* dst,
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
    const __m128i lo_tbl = load_16b_aligned(np.lo);
    const __m128i hi_tbl = load_16b_aligned(np.hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u),
                         gf8_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
    }
}

SERVAL_NOINLINE void ssse3_mul_add_gf8(uint8_t* dst,
                                        const uint8_t* src,
                                        uint8_t c,
                                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        ssse3_xor_buf(dst, src, nbytes);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[c];
    const __m128i lo_tbl = load_16b_aligned(np.lo);
    const __m128i hi_tbl = load_16b_aligned(np.hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i + 16u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_xor_si128(d0, gf8_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u),
                         _mm_xor_si128(d1, gf8_mul_vec(s1, lo_tbl, hi_tbl, mask_0f)));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_xor_si128(d0, gf8_mul_vec(s0, lo_tbl, hi_tbl, mask_0f)));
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

SERVAL_NOINLINE void ssse3_scale_gf16_general(uint8_t* d0,
                                               uint8_t* d1,
                                               const uint8_t* s0,
                                               const uint8_t* s1,
                                               LocalTw16 tw,
                                               size_t nbytes) noexcept {
    const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
        const __m128i vs = _mm_xor_si128(a0, a1);
        const __m128i p0 = gf8_mul_vec(a0, lo0, hi0, mask_0f);
        const __m128i p1 = gf8_mul_vec(a1, lo1, hi1, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), _mm_xor_si128(p0, p1));
        const __m128i p2 = gf8_mul_vec(vs, lo2, hi2, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), _mm_xor_si128(p0, p2));
    }
    if (i < nbytes) {
        scale_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void ssse3_scale_gf16(uint8_t* d0,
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
        ssse3_scale_gf8(d0, s0, tw.k0, nbytes);
        ssse3_scale_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    ssse3_scale_gf16_general(d0, d1, s0, s1, tw, nbytes);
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

SERVAL_NOINLINE void ssse3_mul_add_gf16_general(uint8_t* d0,
                                                 uint8_t* d1,
                                                 const uint8_t* s0,
                                                 const uint8_t* s1,
                                                 LocalTw16 tw,
                                                 size_t nbytes) noexcept {
    const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
        const __m128i vs = _mm_xor_si128(a0, a1);
        const __m128i p0 = gf8_mul_vec(a0, lo0, hi0, mask_0f);
        const __m128i p1 = gf8_mul_vec(a1, lo1, hi1, mask_0f);
        const __m128i cur0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i),
                         _mm_xor_si128(cur0, _mm_xor_si128(p0, p1)));
        const __m128i p2 = gf8_mul_vec(vs, lo2, hi2, mask_0f);
        const __m128i cur1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i),
                         _mm_xor_si128(cur1, _mm_xor_si128(p0, p2)));
    }
    if (i < nbytes) {
        mul_add_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void ssse3_mul_add_gf16(uint8_t* d0,
                        uint8_t* d1,
                        const uint8_t* s0,
                        const uint8_t* s1,
                        uint16_t c,
                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        ssse3_xor_buf(d0, s0, nbytes);
        ssse3_xor_buf(d1, s1, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(c);
    if (tw.is_sub != 0u) {
        ssse3_mul_add_gf8(d0, s0, tw.k0, nbytes);
        ssse3_mul_add_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    ssse3_mul_add_gf16_general(d0, d1, s0, s1, tw, nbytes);
}

// 9-step P0-free GF(2^32) direct-accumulation MAC (1 table at a time -> <= 11 XMMs peak!).
SERVAL_FORCE_INLINE void gf32_mac_lo_m0_m1(__m128i& a0,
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
    SSSE3_PIN_PTR(twk);
    gf8_mac4_1tbl(a0, a1, a2, a3, s0, tbl_base, twk[0], mask_0f);
    SSSE3_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a2, s1, tbl_base, twk[1], mask_0f);
    SSSE3_PIN_PTR(twk);
    gf8_mac2_1tbl(a1, a3, _mm_xor_si128(s0, s1), tbl_base, twk[2], mask_0f);
    SSSE3_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a1, s2, tbl_base, twk[3], mask_0f);
    SSSE3_PIN_PTR(twk);
    gf8_mac1_1tbl(a0, s3, tbl_base, twk[4], mask_0f);
    SSSE3_PIN_PTR(twk);
    gf8_mac1_1tbl(a1, _mm_xor_si128(s2, s3), tbl_base, twk[5], mask_0f);
}

SERVAL_FORCE_INLINE void gf32_mac_hi_m2(__m128i& a2,
                                         __m128i& a3,
                                         __m128i sum0,
                                         __m128i sum1,
                                         const uint8_t* twk,
                                         const NibblePair* tbl_base,
                                         __m128i mask_0f) noexcept {
    SSSE3_PIN_PTR(twk);
    gf8_mac2_1tbl(a2, a3, sum0, tbl_base, twk[6], mask_0f);
    SSSE3_PIN_PTR(twk);
    gf8_mac1_1tbl(a2, sum1, tbl_base, twk[7], mask_0f);
    SSSE3_PIN_PTR(twk);
    gf8_mac1_1tbl(a3, _mm_xor_si128(sum0, sum1), tbl_base, twk[8], mask_0f);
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

SERVAL_NOINLINE void ssse3_scale_gf32_general_slab(const PlaneSlab& d,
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
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        SSSE3_PIN_PTR(twk);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0p + i));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1p + i));
        __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2p + i));
        __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3p + i));
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128();
        __m128i a3 = _mm_setzero_si128();
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), a1);
        s0 = _mm_xor_si128(s0, s2);
        s1 = _mm_xor_si128(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + i), a3);
    }
    if (i < nbytes) {
        scale_gf32_tail_slab(d, od, s, os, c, i, nbytes);
    }
}

void ssse3_scale_gf32_slab(const PlaneSlab& d,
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
        for (uint32_t q = 0u; q < 4u; ++q) ssse3_scale_gf8(d.p[q] + od, s.p[q] + os, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        ssse3_scale_gf16(d.p[0] + od, d.p[1] + od, s.p[0] + os, s.p[1] + os, c16, nbytes);
        ssse3_scale_gf16(d.p[2] + od, d.p[3] + od, s.p[2] + os, s.p[3] + os, c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    ssse3_scale_gf32_general_slab(d, od, s, os, &tw, c, nbytes);
}

void ssse3_scale_gf32(uint8_t* const d[4],
                      const uint8_t* const s[4],
                      uint32_t c,
                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const PlaneSlab ds{{d[0], d[1], d[2], d[3]}, 0u};
    const ConstPlaneSlab ss{{s[0], s[1], s[2], s[3]}, 0u};
    ssse3_scale_gf32_slab(ds, 0u, ss, 0u, c, nbytes);
}

SERVAL_NOINLINE void ssse3_mul_add_gf32_general_slab(const PlaneSlab& d,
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
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        SSSE3_PIN_PTR(twk);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0p + i));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1p + i));
        __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2p + i));
        __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3p + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d3 + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), a1);
        s0 = _mm_xor_si128(s0, s2);
        s1 = _mm_xor_si128(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + i), a3);
    }
    if (i < nbytes) {
        mul_add_gf32_tail_slab(d, od, s, os, c, i, nbytes);
    }
}

void ssse3_mul_add_gf32_slab(const PlaneSlab& d,
                             size_t od,
                             const ConstPlaneSlab& s,
                             size_t os,
                             uint32_t c,
                             size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) ssse3_xor_buf(d.p[q] + od, s.p[q] + os, nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) ssse3_mul_add_gf8(d.p[q] + od, s.p[q] + os, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        ssse3_mul_add_gf16(d.p[0] + od, d.p[1] + od, s.p[0] + os, s.p[1] + os, c16, nbytes);
        ssse3_mul_add_gf16(d.p[2] + od, d.p[3] + od, s.p[2] + os, s.p[3] + os, c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    ssse3_mul_add_gf32_general_slab(d, od, s, os, &tw, c, nbytes);
}

void ssse3_mul_add_gf32(uint8_t* const d[4],
                        const uint8_t* const s[4],
                        uint32_t c,
                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    const PlaneSlab ds{{d[0], d[1], d[2], d[3]}, 0u};
    const ConstPlaneSlab ss{{s[0], s[1], s[2], s[3]}, 0u};
    ssse3_mul_add_gf32_slab(ds, 0u, ss, 0u, c, nbytes);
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
SERVAL_NOINLINE void ssse3_matmul_gf8_panel(uint8_t* const* dsts,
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
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t pos = 0u;
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        __m128i acc[Rows];
        if (accumulate) {
            unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                acc[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dsts[r] + cur));
            });
        } else {
            unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                acc[r] = _mm_setzero_si128();
            });
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf8BatchCol<Rows>& mc = cols[ci];
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mc.src + cur));
            const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
            const __m128i lo_n = _mm_and_si128(x, mask_0f);
            if (mc.all_ge2 != 0u) {
                unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    const NibblePair* entry = mc.tbl[r];
                    SSSE3_PIN_PTR(entry);
                    const __m128i lo_tbl = load_16b_aligned(entry->lo);
                    acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(lo_tbl, lo_n));
                    SSSE3_PIN_PTR(entry);
                    const __m128i hi_tbl = load_16b_aligned(entry->hi);
                    acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(hi_tbl, hi_n));
                });
            } else {
                unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    const uint8_t c = mc.c[r];
                    if (c == 0u) return;
                    if (c == 1u) {
                        acc[r] = _mm_xor_si128(acc[r], x);
                    } else {
                        const NibblePair* entry = mc.tbl[r];
                        SSSE3_PIN_PTR(entry);
                        const __m128i lo_tbl = load_16b_aligned(entry->lo);
                        acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(lo_tbl, lo_n));
                        SSSE3_PIN_PTR(entry);
                        const __m128i hi_tbl = load_16b_aligned(entry->hi);
                        acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(hi_tbl, hi_n));
                    }
                });
            }
        }
        unroll_r([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[r] + cur), acc[r]);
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
inline void ssse3_matmul_gf8_run_panel(uint8_t* const* dsts,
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
        ssse3_matmul_gf8_panel<Rows>(dsts, cols, num_active, sb, len, accumulate);
        sb += len;
    }
}

SERVAL_NOINLINE void ssse3_matmul_gf8_m1(uint8_t* SERVAL_RESTRICT dst_base,
                                         const uint8_t* const* srcs,
                                         uint32_t num_src,
                                         const uint8_t* coeffs,
                                         size_t byte_begin,
                                         size_t byte_end,
                                         bool accumulate) noexcept {
    constexpr size_t kTile = 2048u;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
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
                        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos + 16u));
                        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + pos));
                        const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + pos + 16u));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), _mm_xor_si128(d0, x0));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos + 16u), _mm_xor_si128(d1, x1));
                    }
                    for (; pos + 16u <= len; pos += 16u) {
                        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                        const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + pos));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), _mm_xor_si128(d0, x0));
                    }
                    for (; pos < len; ++pos) dp[pos] ^= sp[pos];
                }
                wrote = true;
                continue;
            }
            const NibblePair* entry = &tbl_base[c];
            SSSE3_PIN_PTR(entry);
            const __m128i lo_tbl = load_16b_aligned(entry->lo);
            const __m128i hi_tbl = load_16b_aligned(entry->hi);
            if (!wrote) {
                for (; pos + 32u <= len; pos += 32u) {
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                    const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos + 16u));
                    const __m128i lo0 = _mm_and_si128(x0, mask_0f);
                    const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f);
                    const __m128i lo1 = _mm_and_si128(x1, mask_0f);
                    const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(x1, 4), mask_0f);
                    const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo0),
                                                     _mm_shuffle_epi8(hi_tbl, hi0));
                    const __m128i p1 = _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo1),
                                                     _mm_shuffle_epi8(hi_tbl, hi1));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), p0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos + 16u), p1);
                }
                for (; pos + 16u <= len; pos += 16u) {
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                    const __m128i lo0 = _mm_and_si128(x0, mask_0f);
                    const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f);
                    const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo0),
                                                     _mm_shuffle_epi8(hi_tbl, hi0));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), p0);
                }
                for (; pos < len; ++pos) {
                    const uint8_t x = sp[pos];
                    dp[pos] = static_cast<uint8_t>(entry->lo[x & 0x0Fu] ^ entry->hi[x >> 4u]);
                }
                wrote = true;
            } else {
                for (; pos + 32u <= len; pos += 32u) {
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                    const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos + 16u));
                    const __m128i lo0 = _mm_and_si128(x0, mask_0f);
                    const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f);
                    const __m128i lo1 = _mm_and_si128(x1, mask_0f);
                    const __m128i hi1 = _mm_and_si128(_mm_srli_epi16(x1, 4), mask_0f);
                    const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo0),
                                                     _mm_shuffle_epi8(hi_tbl, hi0));
                    const __m128i p1 = _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo1),
                                                     _mm_shuffle_epi8(hi_tbl, hi1));
                    const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + pos));
                    const __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + pos + 16u));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), _mm_xor_si128(d0, p0));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos + 16u), _mm_xor_si128(d1, p1));
                }
                for (; pos + 16u <= len; pos += 16u) {
                    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + pos));
                    const __m128i lo0 = _mm_and_si128(x0, mask_0f);
                    const __m128i hi0 = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f);
                    const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo0),
                                                     _mm_shuffle_epi8(hi_tbl, hi0));
                    const __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dp + pos));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + pos), _mm_xor_si128(d0, p0));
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

void ssse3_matmul_gf8(uint8_t* const* dsts,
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
        ssse3_matmul_gf8_m1(dsts[0], srcs, num_src, mat_row_major, byte_begin, byte_end, accumulate);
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
                        ssse3_matmul_gf8_run_panel<4>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
                                                      acc);
                        break;
                    case 3u:
                        ssse3_matmul_gf8_run_panel<3>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
                                                      acc);
                        break;
                    case 2u:
                        ssse3_matmul_gf8_run_panel<2>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
                                                      acc);
                        break;
                    default:
                        ssse3_matmul_gf8_run_panel<1>(d, srcs + cb, ccnt, m, num_src, sb_l2, l2_len,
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
SERVAL_NOINLINE void ssse3_matmul_gf16_panel(uint8_t* d0[Rows],
                                              uint8_t* d1[Rows],
                                              const uint8_t* const* sp0_b,
                                              const uint8_t* const* sp1_b,
                                              const MatmulGf16BatchCol<Rows>* cols,
                                              uint32_t num_active,
                                              size_t offset,
                                              size_t len,
                                              bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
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
        __m128i a0[Rows];
        __m128i a1[Rows];
        if (accumulate) {
            unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                a0[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0[r] + cur));
                a1[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1[r] + cur));
            });
        } else {
            unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                a0[r] = _mm_setzero_si128();
                a1[r] = _mm_setzero_si128();
            });
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf16BatchCol<Rows>& mc = cols[ci];
            const uint8_t* sp0 = sp0_b[mc.col] + cur;
            const uint8_t* sp1 = sp1_b[mc.col] + cur;
            // 3-phase sequential Karatsuba: live = 2*Rows acc + mask_0f + lo/hi + 1 tbl <= 12 XMMs!
            {
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0));
                __m128i hi = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f);
                __m128i lo = _mm_and_si128(x0, mask_0f);
                SSSE3_PIN_XMM(lo);
                SSSE3_PIN_XMM(hi);
                unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    const uint8_t k0 = mc.k0[r];
                    if (k0 == 0u) return;
                    const NibblePair* e0 = &tbl_base[k0];
                    SSSE3_PIN_PTR(e0);
                    if (mc.is_sub[r] != 0u) {
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e0->lo), lo));
                        SSSE3_PIN_PTR(e0);
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e0->hi), hi));
                    } else {
                        {
                            const __m128i p = _mm_shuffle_epi8(load_16b_aligned(e0->lo), lo);
                            a0[r] = _mm_xor_si128(a0[r], p);
                            a1[r] = _mm_xor_si128(a1[r], p);
                        }
                        SSSE3_PIN_PTR(e0);
                        {
                            const __m128i p = _mm_shuffle_epi8(load_16b_aligned(e0->hi), hi);
                            a0[r] = _mm_xor_si128(a0[r], p);
                            a1[r] = _mm_xor_si128(a1[r], p);
                        }
                    }
                    SSSE3_PIN_XMM(a0[r]);
                    SSSE3_PIN_XMM(a1[r]);
                });
            }
            {
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1));
                __m128i hi = _mm_and_si128(_mm_srli_epi16(x1, 4), mask_0f);
                __m128i lo = _mm_and_si128(x1, mask_0f);
                SSSE3_PIN_XMM(lo);
                SSSE3_PIN_XMM(hi);
                unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    if (mc.is_sub[r] != 0u) {
                        const uint8_t k0 = mc.k0[r];
                        if (k0 == 0u) return;
                        const NibblePair* e0 = &tbl_base[k0];
                        SSSE3_PIN_PTR(e0);
                        a1[r] =
                            _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e0->lo), lo));
                        SSSE3_PIN_PTR(e0);
                        a1[r] =
                            _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e0->hi), hi));
                        SSSE3_PIN_XMM(a1[r]);
                    } else {
                        const NibblePair* e1 = &tbl_base[mc.k1[r]];
                        SSSE3_PIN_PTR(e1);
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e1->lo), lo));
                        SSSE3_PIN_PTR(e1);
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e1->hi), hi));
                        SSSE3_PIN_XMM(a0[r]);
                    }
                });
            }
            if (mc.any_k2 != 0u) {
                const __m128i x01 =
                    _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)),
                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1)));
                __m128i hi = _mm_and_si128(_mm_srli_epi16(x01, 4), mask_0f);
                __m128i lo = _mm_and_si128(x01, mask_0f);
                SSSE3_PIN_XMM(lo);
                SSSE3_PIN_XMM(hi);
                unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
                    if (mc.is_sub[r] != 0u) return;
                    const uint8_t k2 = mc.k2[r];
                    if (k2 == 0u) return;
                    const NibblePair* e2 = &tbl_base[k2];
                    SSSE3_PIN_PTR(e2);
                    a1[r] = _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e2->lo), lo));
                    SSSE3_PIN_PTR(e2);
                    a1[r] = _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e2->hi), hi));
                    SSSE3_PIN_XMM(a1[r]);
                });
            }
        }
        unroll_r16([&]<int r>() SERVAL_LOC_LAMBDA_INLINE {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d0[r] + cur), a0[r]);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d1[r] + cur), a1[r]);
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
SERVAL_NOINLINE void ssse3_matmul_gf16_run_panel(uint8_t* d0[Rows],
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
        asm volatile("" : "+r"(j));
#endif
        MatmulGf16BatchCol<Rows>& mc = cols[num_active];
        mc.col = static_cast<uint8_t>(j);
        bool any_nz = false;
        uint8_t any_k2 = 0u;
        for (int r = 0; r < Rows; ++r) {
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(r));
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
    ssse3_matmul_gf16_panel<Rows>(d0, d1, sp0_b, sp1_b, cols, num_active, sb, len, accumulate);
}

void ssse3_matmul_gf16(PlaneRows dsts,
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
                ssse3_matmul_gf16_run_panel<4>(d0, d1, sp0_b, sp1_b,
                                               mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                               num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                uint8_t* d0[2] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u)};
                uint8_t* d1[2] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u)};
                ssse3_matmul_gf16_run_panel<2>(d0, d1, sp0_b, sp1_b,
                                               mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                               num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
                uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
                ssse3_matmul_gf16_run_panel<1>(d0, d1, sp0_b, sp1_b,
                                               mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                               num_src, ccnt, sb, len, acc);
            }
            cb += ccnt;
        }
        sb += len;
    }
}


constexpr KernelTable kSsse3KernelTable{
    IsaLevel::Ssse3,
    "SSSE3",
    &ssse3_xor_buf,
    &ssse3_scale_gf8,
    &ssse3_mul_add_gf8,
    &ssse3_scale_gf16,
    &ssse3_mul_add_gf16,
    &ssse3_scale_gf32,
    &ssse3_mul_add_gf32,
    &ssse3_matmul_gf8,
    &ssse3_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kSsse3KernelTable),
              "kSsse3KernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kSsse3KernelTable) == 0u,
              "kSsse3KernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace

namespace detail {

const KernelTable& get_kernels_ssse3() noexcept {
    return kSsse3KernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // defined(__x86_64__) || defined(_M_X64)
