// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 512-bit Pure AVX-512F+BW+VL+DQ (`vpshufb` + `vpternlogq`) Compute Kernels
// for Serval. Strictly ZERO GFNI / VPCLMULQDQ instructions!
//
// Targets 32-ZMM AVX-512BW+VL architectures (`zmm0..zmm31`) with:
//   - _mm512_shuffle_epi8 (`vpshufb zmm`) + _mm512_broadcast_i32x4 (`vbroadcasti32x4`)
//   - _mm512_ternarylogic_epi64 (0x96 `vpternlogq`, GCC V8DI) fusing `acc ^= shuf_lo ^ shuf_hi`
//   - Guard-page-safe `__mmask64` masked loads/stores for zero-overhead odd byte tails
//   - GF(2^8) Fused Radix-8 (all 7 LUT pairs hoisted, 0 spills!)
//   - PhiLCH16 Fused Radix-4 (all 3 Karatsuba twiddle LUT groups hoisted, 0 spills!)
//   - Double-collapsed PhiLCH32 (GF8 R8 + PhiLCH16 R4 + hoisted/streamed GF32 R2, 0 spills!)
//   - 3-level L3/L2/L1d cache-hierarchy FFT tiling + Cauchy matmul (GF8 12 / GF16 8 / GF32 3 row tiles)
//   - Strict zero-COMDAT discipline (exports strictly 1 global symbol: get_kernels_avx512).
//
// Spill claims ("0 spills") in this file are verified by objdump on GCC 13.3 -O3 (the CMake
// toolchain): 0 hot-loop ZMM stack spills in every *_group / *_tile / *_vec leaf. Clang 20.1.8 -O3
// keeps the matmul / R8 / R4-GF16 leaves spill-free, but allocates 1-2 ZMM spill slots per 64B
// iteration in the gf32_r4_{fwd,inv}_group<Kind> loops (main + tail) and 1-3 in the out-of-place
// gf32_r4_fwd_oop_group<Kind> (8 src/dst plane pointers) due to GPR+ZMM pressure.

// MSVC ARM64EC defines _M_X64 too, but has no AVX-512: exclude it explicitly.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__)
# error "src/internal/kernels/kernels_avx512.cpp must be compiled with AVX-512F+BW+VL+DQ"
#endif

// Reject every x86 extension that probe_host_caps() never checks for the Avx512 tier (it requires
// only SSE..SSE4.2/POPCNT/AVX/AVX2/FMA/BMI1/BMI2/F16C/AVX-512F+CD+BW+VL+DQ), so the
// compiler can never auto-emit an instruction that a dispatched-to host might lack. Applies to
// native MSVC too (/arch:AVX10.x defines __AVX10_VER__, /feature:APX defines __APX_F__).
#if defined(__AVX512VBMI__) || defined(__AVX512VBMI2__) || defined(__AVX512VNNI__) || \
    defined(__AVX512BITALG__) || defined(__AVX512VPOPCNTDQ__) || defined(__AVX512IFMA__) || \
    defined(__AVX512FP16__) || defined(__AVX512BF16__) || defined(__AVX512ER__) || \
    defined(__AVX512PF__) || defined(__AVX5124FMAPS__) || defined(__AVX5124VNNIW__) || \
    defined(__AVX512VP2INTERSECT__) || defined(__AVX10_1__) || defined(__AVX10_1_512__) || \
    defined(__AVX10_2__) || defined(__AVXVNNI__) || defined(__AVXIFMA__) || \
    defined(__AVXVNNIINT8__) || defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) || \
    defined(__AMX_TILE__) || defined(__AMX_INT8__) || defined(__AMX_BF16__) || \
    defined(__AMX_FP16__) || defined(__AMX_COMPLEX__) || defined(__AES__) || defined(__VAES__) || \
    defined(__SHA__) || defined(__SHA512__) || defined(__SM3__) || defined(__SM4__) || \
    defined(__LZCNT__) || defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || \
    defined(__RDRND__) || defined(__RDSEED__) || defined(__CLFLUSHOPT__) || defined(__CLWB__) || \
    defined(__CLZERO__) || defined(__SSE4A__) || defined(__FMA4__) || defined(__XOP__) || \
    defined(__PREFETCHWT1__) || defined(__PREFETCHI__) || defined(__WAITPKG__) || \
    defined(__SERIALIZE__) || defined(__TSXLDTRK__) || defined(__UINTR__) || defined(__HRESET__) || \
    defined(__PTWRITE__) || defined(__RDPID__) || defined(__FSGSBASE__) || defined(__PKU__) || \
    defined(__SHSTK__) || defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__ENQCMD__) || \
    defined(__CLDEMOTE__) || defined(__KL__) || defined(__WIDEKL__) || defined(__CMPCCXADD__) || \
    defined(__RAOINT__) || defined(__USERMSR__) || defined(__APX_F__) || defined(__ABM__) || \
    defined(__AMX_AVX512__) || defined(__AMX_FP8__) || defined(__AMX_MOVRS__) || \
    defined(__AMX_TF32__) || defined(__AMX_TRANSPOSE__) || defined(__AVX10_2_512__) || \
    defined(__INVPCID__) || defined(__LAHF_SAHF__) || defined(__LWP__) || defined(__MOVRS__) || \
    defined(__MWAITX__) || defined(__PCONFIG__) || defined(__PRFCHW__) || defined(__RDPRU__) || \
    defined(__RTM__) || defined(__SGX__) || defined(__WBNOINVD__) || defined(__XSAVEC__) || \
    defined(__XSAVEOPT__) || defined(__XSAVES__) || defined(__AVX10_VER__) || defined(__EGPR__) || \
    defined(__PUSH2POP2__) || defined(__PPX__) || defined(__NDD__) || defined(__CCMP__) || \
    defined(__NF__) || defined(__ZU__) || defined(__CF__) || defined(__3dNOW__) || \
    defined(__3dNOW_A__)
# error "src/internal/kernels/kernels_avx512.cpp: unprobed ISA extension enabled (only the Avx512 tier set is allowed)"
#endif

#if defined(__GFNI__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(SERVAL_TU_AVX512_GFNI)
# error "src/internal/kernels/kernels_avx512.cpp must NOT be compiled with -mgfni, -mpclmul, or -mvpclmulqdq"
#endif

#if defined(_MSC_VER) && !defined(__clang__)
# include <intrin.h>
#endif
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
# define AVX512_ASM_BARRIER(...) asm volatile("" : __VA_ARGS__)
#else
# define AVX512_ASM_BARRIER(...) ((void)0)
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"
#include "internal/kernels/kernels.hpp"

// Lambda-position force-inline (C++ forbids `inline` on lambdas).
#if defined(__GNUC__) || defined(__clang__)
#  define SERVAL_AVX512_LAMBDA_INLINE __attribute__((always_inline))
#else
#  define SERVAL_AVX512_LAMBDA_INLINE
#endif

namespace serval {

namespace {

constexpr uint8_t kLocalAlpha = 0x20u;
constexpr uint16_t kLocalBeta = 0x2000u;

constexpr uint8_t kLocalCantor8[8] = {
    0x01u, 0xD7u, 0x4Eu, 0x0Au, 0xC5u, 0x48u, 0x09u, 0xFAu,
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

struct LocalGf8Tables {
    uint8_t exp[512]{};
    uint8_t log[256]{};
    uint8_t sq[256]{};
    uint8_t alpha_mul[256]{};
    uint8_t omega8[256]{};
};

constexpr LocalGf8Tables make_local_gf8_tables() noexcept {
    LocalGf8Tables t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp[i] = cur;
        t.exp[i + 255u] = cur;
        t.log[cur] = static_cast<uint8_t>(i);
        cur = local_gf8_mul_slow(cur, 0x02u);
    }
    t.exp[510] = t.exp[0];
    t.exp[511] = t.exp[1];
    t.log[0] = 0u;
    for (uint32_t a = 0u; a < 256u; ++a) {
        const uint8_t x = static_cast<uint8_t>(a);
        t.sq[a] = local_gf8_mul_slow(x, x);
        t.alpha_mul[a] = local_gf8_mul_slow(kLocalAlpha, x);
        uint8_t om = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (((a >> b) & 1u) != 0u) {
                om = static_cast<uint8_t>(om ^ kLocalCantor8[b]);
            }
        }
        t.omega8[a] = om;
    }
    return t;
}

inline constexpr LocalGf8Tables kLocalGf8 = make_local_gf8_tables();

constexpr uint8_t l_gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kLocalGf8.exp[static_cast<uint32_t>(kLocalGf8.log[a]) +
                         static_cast<uint32_t>(kLocalGf8.log[b])];
}

// Strict #107 P0 UB-free NibblePair array: always index &kNibbleTbl.entry[c] and
// access named members e->lo (16B) and e->hi (16B), never stepping past lo[16].
struct alignas(32) NibblePair {
    uint8_t lo[16]{};
    uint8_t hi[16]{};
};

struct alignas(64) NibbleTable512 {
    NibblePair entry[256]{};
};

constexpr NibbleTable512 make_nibble_table() noexcept {
    NibbleTable512 t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t cc = static_cast<uint8_t>(c);
        for (uint32_t n = 0u; n < 16u; ++n) {
            t.entry[c].lo[n] = l_gf8_mul(cc, static_cast<uint8_t>(n));
            t.entry[c].hi[n] = l_gf8_mul(cc, static_cast<uint8_t>(n << 4u));
        }
    }
    return t;
}

inline constexpr NibbleTable512 kNibbleTbl = make_nibble_table();

constexpr uint16_t l_gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = l_gf8_mul(a0, b0);
    const uint8_t p1 = kLocalGf8.alpha_mul[l_gf8_mul(a1, b1)];
    const uint8_t p2 = l_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p1) |
                                 (static_cast<uint16_t>(p0 ^ p2) << 8u));
}

// ============================================================================
// Local Scalar & Descriptor Utilities (Zero External Inline Calls)
// ============================================================================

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

// PlaneRows discriminator: strictly `pr.rows[1] != nullptr` (per #107/#110).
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

// ============================================================================
// 512-bit Pure `vpshufb` + `vpternlogq` Primitives (NO GFNI!)
// ============================================================================

// Use epi64 (`vpternlogq`, GCC V8DI) matching __m512i so GCC coalesces accumulators with 0 spills!
SERVAL_FORCE_INLINE __m512i zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

SERVAL_FORCE_INLINE __mmask64 tail_mask64(size_t rem) noexcept {
    return static_cast<__mmask64>((uint64_t{1ull} << rem) - 1ull);
}

struct LutZmm {
    __m512i lo;
    __m512i hi;
};

// Hoisted LUT load: broadcasts 16B `lo` and `hi` tables to all four 128-bit lanes.
SERVAL_FORCE_INLINE LutZmm load_lut_zmm(uint8_t c) noexcept {
    const NibblePair* e = &kNibbleTbl.entry[c];
    return LutZmm{
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->lo))),
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->hi))),
    };
}

// Streamed LUT load with GPR pointer barrier (prevents LICM from hoisting & spilling ZMMs,
// without restricting ZMM register allocation to zmm0..15!).
SERVAL_FORCE_INLINE LutZmm load_lut_streamed_zmm(const NibblePair* tbl, uint8_t c) noexcept {
    const NibblePair* e = &tbl[c];
    AVX512_ASM_BARRIER("+r"(e));
    return LutZmm{
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->lo))),
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->hi))),
    };
}

SERVAL_FORCE_INLINE __m512i gf8_mul_lut_zmm(__m512i x, LutZmm lut, __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return _mm512_xor_si512(_mm512_shuffle_epi8(lut.lo, lo), _mm512_shuffle_epi8(lut.hi, hi));
}

SERVAL_FORCE_INLINE __m512i gf8_mac_lut_zmm(__m512i acc,
                                             __m512i x,
                                             LutZmm lut,
                                             __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return zmm_xor3(acc, _mm512_shuffle_epi8(lut.lo, lo), _mm512_shuffle_epi8(lut.hi, hi));
}

SERVAL_FORCE_INLINE __m512i gf8_mac_nib_zmm(__m512i acc,
                                             __m512i lo_n,
                                             __m512i hi_n,
                                             LutZmm lut) noexcept {
    return zmm_xor3(acc, _mm512_shuffle_epi8(lut.lo, lo_n), _mm512_shuffle_epi8(lut.hi, hi_n));
}

struct Tw16Bytes {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
};

SERVAL_FORCE_INLINE Tw16Bytes make_tw16_bytes(uint16_t w) noexcept {
    const uint8_t w0 = static_cast<uint8_t>(w & 0xFFu);
    const uint8_t w1 = static_cast<uint8_t>(w >> 8u);
    return Tw16Bytes{
        w0,
        kLocalGf8.alpha_mul[w1],
        static_cast<uint8_t>(w0 ^ w1),
    };
}

struct Tw32Bytes {
    uint8_t k[9];
};

SERVAL_FORCE_INLINE Tw32Bytes make_tw32_bytes(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = l_gf16_mul(kLocalBeta, w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);
    const Tw16Bytes m0 = make_tw16_bytes(w0);
    const Tw16Bytes m1 = make_tw16_bytes(bw1);
    const Tw16Bytes m2 = make_tw16_bytes(ws);
    return Tw32Bytes{
        {m0.k0, m0.k1, m0.k2, m1.k0, m1.k1, m1.k2, m2.k0, m2.k1, m2.k2},
    };
}

// ============================================================================
// 1. Contiguous Vector Primitives (512-bit + Guard-Page-Safe __mmask64 Tail)
//    All `scale_*`, `mul_add_*`, and `apply_affine_gf8` are alias-safe (dst == src).
// ============================================================================

void avx512_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    size_t i = 0u;
    for (; nbytes - i >= 256u; i += 256u) {
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i d1 = _mm512_loadu_si512(dst + i + 64u);
        const __m512i d2 = _mm512_loadu_si512(dst + i + 128u);
        const __m512i d3 = _mm512_loadu_si512(dst + i + 192u);
        const __m512i s0 = _mm512_loadu_si512(src + i);
        const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
        const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
        const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, s0));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(d1, s1));
        _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(d2, s2));
        _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(d3, s3));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        _mm512_storeu_si512(
            dst + i, _mm512_xor_si512(_mm512_loadu_si512(dst + i), _mm512_loadu_si512(src + i)));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        _mm512_mask_storeu_epi8(
            dst + i, m,
            _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, dst + i),
                             _mm512_maskz_loadu_epi8(m, src + i)));
    }
}

void avx512_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(dst, src, nbytes);
        return;
    }
    const LutZmm lut = load_lut_zmm(c);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 256u; i += 256u) {
        const __m512i s0 = _mm512_loadu_si512(src + i);
        const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
        const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
        const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
        _mm512_storeu_si512(dst + i, gf8_mul_lut_zmm(s0, lut, mask_0f));
        _mm512_storeu_si512(dst + i + 64u, gf8_mul_lut_zmm(s1, lut, mask_0f));
        _mm512_storeu_si512(dst + i + 128u, gf8_mul_lut_zmm(s2, lut, mask_0f));
        _mm512_storeu_si512(dst + i + 192u, gf8_mul_lut_zmm(s3, lut, mask_0f));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, gf8_mul_lut_zmm(s0, lut, mask_0f));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, gf8_mul_lut_zmm(s0, lut, mask_0f));
    }
}

void avx512_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        avx512_xor_buf(dst, src, nbytes);
        return;
    }
    const LutZmm lut = load_lut_zmm(c);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 256u; i += 256u) {
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i d1 = _mm512_loadu_si512(dst + i + 64u);
        const __m512i d2 = _mm512_loadu_si512(dst + i + 128u);
        const __m512i d3 = _mm512_loadu_si512(dst + i + 192u);
        const __m512i s0 = _mm512_loadu_si512(src + i);
        const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
        const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
        const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
        _mm512_storeu_si512(dst + i, gf8_mac_lut_zmm(d0, s0, lut, mask_0f));
        _mm512_storeu_si512(dst + i + 64u, gf8_mac_lut_zmm(d1, s1, lut, mask_0f));
        _mm512_storeu_si512(dst + i + 128u, gf8_mac_lut_zmm(d2, s2, lut, mask_0f));
        _mm512_storeu_si512(dst + i + 192u, gf8_mac_lut_zmm(d3, s3, lut, mask_0f));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, gf8_mac_lut_zmm(d0, s0, lut, mask_0f));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i d0 = _mm512_maskz_loadu_epi8(m, dst + i);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, gf8_mac_lut_zmm(d0, s0, lut, mask_0f));
    }
}

SERVAL_FORCE_INLINE void gf16_mul_lut_zmm(__m512i a0,
                                           __m512i a1,
                                           LutZmm lk0,
                                           LutZmm lk1,
                                           LutZmm lk2,
                                           __m512i mask_0f,
                                           __m512i& r0,
                                           __m512i& r1) noexcept {
    const __m512i p0 = gf8_mul_lut_zmm(a0, lk0, mask_0f);
    r0 = gf8_mac_lut_zmm(p0, a1, lk1, mask_0f);
    r1 = gf8_mac_lut_zmm(p0, _mm512_xor_si512(a0, a1), lk2, mask_0f);
}

// Reassociated 4-vpternlogq GF16 MAC: T(T(d0, p0_lo, p0_hi), ...) saves 1 logical & 1 live ZMM!
SERVAL_FORCE_INLINE void gf16_mac_lut_zmm(__m512i& d0,
                                           __m512i& d1,
                                           __m512i a0,
                                           __m512i a1,
                                           LutZmm lk0,
                                           LutZmm lk1,
                                           LutZmm lk2,
                                           __m512i mask_0f) noexcept {
    const __m512i p0_lo = _mm512_shuffle_epi8(lk0.lo, _mm512_and_si512(a0, mask_0f));
    const __m512i p0_hi =
        _mm512_shuffle_epi8(lk0.hi, _mm512_and_si512(_mm512_srli_epi16(a0, 4), mask_0f));
    d0 = zmm_xor3(d0, p0_lo, p0_hi);
    d1 = zmm_xor3(d1, p0_lo, p0_hi);
    d0 = gf8_mac_lut_zmm(d0, a1, lk1, mask_0f);
    d1 = gf8_mac_lut_zmm(d1, _mm512_xor_si512(a0, a1), lk2, mask_0f);
}

// Sequential-load streamed GF16 mac: loads only 1 LUT pair (2 ZMMs) at a time
// so peak ZMM pressure drops by 4 registers (eliminating spills in GF32/matmul)!
SERVAL_FORCE_INLINE void gf16_mac_streamed_zmm(__m512i& d0,
                                                __m512i& d1,
                                                __m512i a0,
                                                __m512i a1,
                                                const NibblePair* tbl,
                                                uint8_t k0,
                                                uint8_t k1,
                                                uint8_t k2,
                                                __m512i mask_0f) noexcept {
    const LutZmm lk0 = load_lut_streamed_zmm(tbl, k0);
    const __m512i p0_lo = _mm512_shuffle_epi8(lk0.lo, _mm512_and_si512(a0, mask_0f));
    const __m512i p0_hi =
        _mm512_shuffle_epi8(lk0.hi, _mm512_and_si512(_mm512_srli_epi16(a0, 4), mask_0f));
    d0 = zmm_xor3(d0, p0_lo, p0_hi);
    d1 = zmm_xor3(d1, p0_lo, p0_hi);
    AVX512_ASM_BARRIER("+v"(d0), "+v"(d1), "+r"(tbl));
    d0 = gf8_mac_lut_zmm(d0, a1, load_lut_streamed_zmm(tbl, k1), mask_0f);
    AVX512_ASM_BARRIER("+v"(d0), "+v"(d1), "+r"(tbl));
    d1 = gf8_mac_lut_zmm(d1, _mm512_xor_si512(a0, a1), load_lut_streamed_zmm(tbl, k2), mask_0f);
}

void avx512_scale_gf16(uint8_t* d0,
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
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        avx512_scale_gf8(d0, s0, c8, nbytes);
        avx512_scale_gf8(d1, s1, c8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(c);
    const LutZmm lk0 = load_lut_zmm(tw.k0);
    const LutZmm lk1 = load_lut_zmm(tw.k1);
    const LutZmm lk2 = load_lut_zmm(tw.k2);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i b0 = _mm512_loadu_si512(s0 + i + 64u);
        const __m512i b1 = _mm512_loadu_si512(s1 + i + 64u);
        __m512i ra0, ra1, rb0, rb1;
        gf16_mul_lut_zmm(a0, a1, lk0, lk1, lk2, mask_0f, ra0, ra1);
        gf16_mul_lut_zmm(b0, b1, lk0, lk1, lk2, mask_0f, rb0, rb1);
        _mm512_storeu_si512(d0 + i, ra0);
        _mm512_storeu_si512(d1 + i, ra1);
        _mm512_storeu_si512(d0 + i + 64u, rb0);
        _mm512_storeu_si512(d1 + i + 64u, rb1);
    }
    if (nbytes - i >= 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        __m512i ra0, ra1;
        gf16_mul_lut_zmm(a0, a1, lk0, lk1, lk2, mask_0f, ra0, ra1);
        _mm512_storeu_si512(d0 + i, ra0);
        _mm512_storeu_si512(d1 + i, ra1);
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        __m512i ra0, ra1;
        gf16_mul_lut_zmm(a0, a1, lk0, lk1, lk2, mask_0f, ra0, ra1);
        _mm512_mask_storeu_epi8(d0 + i, m, ra0);
        _mm512_mask_storeu_epi8(d1 + i, m, ra1);
    }
}

void avx512_mul_add_gf16(uint8_t* d0,
                         uint8_t* d1,
                         const uint8_t* s0,
                         const uint8_t* s1,
                         uint16_t c,
                         size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        avx512_xor_buf(d0, s0, nbytes);
        avx512_xor_buf(d1, s1, nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        avx512_mul_add_gf8(d0, s0, c8, nbytes);
        avx512_mul_add_gf8(d1, s1, c8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(c);
    const LutZmm lk0 = load_lut_zmm(tw.k0);
    const LutZmm lk1 = load_lut_zmm(tw.k1);
    const LutZmm lk2 = load_lut_zmm(tw.k2);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        __m512i x0 = _mm512_loadu_si512(d0 + i);
        __m512i x1 = _mm512_loadu_si512(d1 + i);
        const __m512i b0 = _mm512_loadu_si512(s0 + i + 64u);
        const __m512i b1 = _mm512_loadu_si512(s1 + i + 64u);
        __m512i y0 = _mm512_loadu_si512(d0 + i + 64u);
        __m512i y1 = _mm512_loadu_si512(d1 + i + 64u);
        gf16_mac_lut_zmm(x0, x1, a0, a1, lk0, lk1, lk2, mask_0f);
        gf16_mac_lut_zmm(y0, y1, b0, b1, lk0, lk1, lk2, mask_0f);
        _mm512_storeu_si512(d0 + i, x0);
        _mm512_storeu_si512(d1 + i, x1);
        _mm512_storeu_si512(d0 + i + 64u, y0);
        _mm512_storeu_si512(d1 + i + 64u, y1);
    }
    if (nbytes - i >= 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        __m512i x0 = _mm512_loadu_si512(d0 + i);
        __m512i x1 = _mm512_loadu_si512(d1 + i);
        gf16_mac_lut_zmm(x0, x1, a0, a1, lk0, lk1, lk2, mask_0f);
        _mm512_storeu_si512(d0 + i, x0);
        _mm512_storeu_si512(d1 + i, x1);
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, d0 + i);
        __m512i x1 = _mm512_maskz_loadu_epi8(m, d1 + i);
        gf16_mac_lut_zmm(x0, x1, a0, a1, lk0, lk1, lk2, mask_0f);
        _mm512_mask_storeu_epi8(d0 + i, m, x0);
        _mm512_mask_storeu_epi8(d1 + i, m, x1);
    }
}

// Hoists m0 (3 LUT pairs = 6 ZMMs) and streams m1 + m2 per 64B iteration (0 spills on GCC & Clang).
SERVAL_NOINLINE void avx512_scale_gf32_impl(uint8_t* d0,
                                             uint8_t* d1,
                                             uint8_t* d2,
                                             uint8_t* d3,
                                             const uint8_t* s0,
                                             const uint8_t* s1,
                                             const uint8_t* s2,
                                             const uint8_t* s3,
                                             uint32_t c,
                                             size_t nbytes) noexcept {
    if (c == 0u) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        std::memset(d2, 0, nbytes);
        std::memset(d3, 0, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(d0, s0, nbytes);
        safe_copy(d1, s1, nbytes);
        safe_copy(d2, s2, nbytes);
        safe_copy(d3, s3, nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        avx512_scale_gf8(d0, s0, c8, nbytes);
        avx512_scale_gf8(d1, s1, c8, nbytes);
        avx512_scale_gf8(d2, s2, c8, nbytes);
        avx512_scale_gf8(d3, s3, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        avx512_scale_gf16(d0, d1, s0, s1, c16, nbytes);
        avx512_scale_gf16(d2, d3, s2, s3, c16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(c);
    const NibblePair* tbl = kNibbleTbl.entry;
    const LutZmm l00 = load_lut_zmm(tw.k[0]);
    const LutZmm l01 = load_lut_zmm(tw.k[1]);
    const LutZmm l02 = load_lut_zmm(tw.k[2]);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i a2 = _mm512_loadu_si512(s2 + i);
        const __m512i a3 = _mm512_loadu_si512(s3 + i);
        const __m512i u0 = _mm512_xor_si512(a0, a2);
        const __m512i u1 = _mm512_xor_si512(a1, a3);
        __m512i p00, p01, r0, r1;
        gf16_mul_lut_zmm(a0, a1, l00, l01, l02, mask_0f, p00, p01);
        r0 = p00;
        r1 = p01;
        gf16_mac_streamed_zmm(r0, r1, a2, a3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_storeu_si512(d0 + i, r0);
        _mm512_storeu_si512(d1 + i, r1);
        gf16_mac_streamed_zmm(p00, p01, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_storeu_si512(d2 + i, p00);
        _mm512_storeu_si512(d3 + i, p01);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        const __m512i a2 = _mm512_maskz_loadu_epi8(m, s2 + i);
        const __m512i a3 = _mm512_maskz_loadu_epi8(m, s3 + i);
        const __m512i u0 = _mm512_xor_si512(a0, a2);
        const __m512i u1 = _mm512_xor_si512(a1, a3);
        __m512i p00, p01, r0, r1;
        gf16_mul_lut_zmm(a0, a1, l00, l01, l02, mask_0f, p00, p01);
        r0 = p00;
        r1 = p01;
        gf16_mac_streamed_zmm(r0, r1, a2, a3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_mask_storeu_epi8(d0 + i, m, r0);
        _mm512_mask_storeu_epi8(d1 + i, m, r1);
        gf16_mac_streamed_zmm(p00, p01, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_mask_storeu_epi8(d2 + i, m, p00);
        _mm512_mask_storeu_epi8(d3 + i, m, p01);
    }
}

SERVAL_NOINLINE void avx512_mul_add_gf32_impl(uint8_t* d0,
                                               uint8_t* d1,
                                               uint8_t* d2,
                                               uint8_t* d3,
                                               const uint8_t* s0,
                                               const uint8_t* s1,
                                               const uint8_t* s2,
                                               const uint8_t* s3,
                                               uint32_t c,
                                               size_t nbytes) noexcept {
    if (c == 0u) return;
    if (c == 1u) {
        avx512_xor_buf(d0, s0, nbytes);
        avx512_xor_buf(d1, s1, nbytes);
        avx512_xor_buf(d2, s2, nbytes);
        avx512_xor_buf(d3, s3, nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        avx512_mul_add_gf8(d0, s0, c8, nbytes);
        avx512_mul_add_gf8(d1, s1, c8, nbytes);
        avx512_mul_add_gf8(d2, s2, c8, nbytes);
        avx512_mul_add_gf8(d3, s3, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        avx512_mul_add_gf16(d0, d1, s0, s1, c16, nbytes);
        avx512_mul_add_gf16(d2, d3, s2, s3, c16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(c);
    const NibblePair* tbl = kNibbleTbl.entry;
    const LutZmm l00 = load_lut_zmm(tw.k[0]);
    const LutZmm l01 = load_lut_zmm(tw.k[1]);
    const LutZmm l02 = load_lut_zmm(tw.k[2]);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i a2 = _mm512_loadu_si512(s2 + i);
        const __m512i a3 = _mm512_loadu_si512(s3 + i);
        const __m512i u0 = _mm512_xor_si512(a0, a2);
        const __m512i u1 = _mm512_xor_si512(a1, a3);
        __m512i p00, p01;
        gf16_mul_lut_zmm(a0, a1, l00, l01, l02, mask_0f, p00, p01);
        __m512i x0 = _mm512_xor_si512(_mm512_loadu_si512(d0 + i), p00);
        __m512i x1 = _mm512_xor_si512(_mm512_loadu_si512(d1 + i), p01);
        gf16_mac_streamed_zmm(x0, x1, a2, a3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_storeu_si512(d0 + i, x0);
        _mm512_storeu_si512(d1 + i, x1);
        __m512i x2 = _mm512_xor_si512(_mm512_loadu_si512(d2 + i), p00);
        __m512i x3 = _mm512_xor_si512(_mm512_loadu_si512(d3 + i), p01);
        gf16_mac_streamed_zmm(x2, x3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_storeu_si512(d2 + i, x2);
        _mm512_storeu_si512(d3 + i, x3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        const __m512i a2 = _mm512_maskz_loadu_epi8(m, s2 + i);
        const __m512i a3 = _mm512_maskz_loadu_epi8(m, s3 + i);
        const __m512i u0 = _mm512_xor_si512(a0, a2);
        const __m512i u1 = _mm512_xor_si512(a1, a3);
        __m512i p00, p01;
        gf16_mul_lut_zmm(a0, a1, l00, l01, l02, mask_0f, p00, p01);
        __m512i x0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, d0 + i), p00);
        __m512i x1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, d1 + i), p01);
        gf16_mac_streamed_zmm(x0, x1, a2, a3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_mask_storeu_epi8(d0 + i, m, x0);
        _mm512_mask_storeu_epi8(d1 + i, m, x1);
        __m512i x2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, d2 + i), p00);
        __m512i x3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, d3 + i), p01);
        gf16_mac_streamed_zmm(x2, x3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_mask_storeu_epi8(d2 + i, m, x2);
        _mm512_mask_storeu_epi8(d3 + i, m, x3);
    }
}

void avx512_scale_gf32(uint8_t* const d[4],
                       const uint8_t* const s[4],
                       uint32_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(d[0], 0, nbytes);
        std::memset(d[1], 0, nbytes);
        std::memset(d[2], 0, nbytes);
        std::memset(d[3], 0, nbytes);
        return;
    }
    avx512_scale_gf32_impl(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], c, nbytes);
}

void avx512_mul_add_gf32(uint8_t* const d[4],
                         const uint8_t* const s[4],
                         uint32_t c,
                         size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    avx512_mul_add_gf32_impl(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], c, nbytes);
}

// ============================================================================
// 3. Wide L1/L2-Tiled Dense / Cauchy MatMul (Pure `vpshufb` + `vpternlogd`)
//    - Reuses extracted source nibbles across ALL `NR` destination rows!
//    - Pre-packed `kSrcBatch = 32` transposed `mt[col][row]` stack tiles
//    - Strictly <= 28 / 32 ZMMs live -> ZERO ZMM spills!
// ============================================================================

template <uint32_t V>
struct ConstIdx {
    static constexpr uint32_t value = V;
};

template <uint32_t I, uint32_t N, typename Fn>
SERVAL_FORCE_INLINE void unroll_idx(Fn&& fn) noexcept {
    if constexpr (I < N) {
        fn(ConstIdx<I>{});
        unroll_idx<I + 1u, N>(fn);
    }
}

constexpr uint32_t kMatmulSrcBatch = 32u;

// Detect >= 16 KiB L2 power-of-two set-aliasing across borrowed source pointers
// (e.g. RegimeA_Direct at S=16..64 KiB on 2 MiB THP slabs where consecutive rows collide in L1D/L2).
// Avoids false positives on Mode 2 super-rows (20 KiB / 24 KiB pitch) and 8 KiB slabs.
SERVAL_FORCE_INLINE bool matmul_ptrs_l2_aliased(const uint8_t* p0,
                                                 const uint8_t* p1,
                                                 const uint8_t* p2,
                                                 const uint8_t* p3) noexcept {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p0);
    const uintptr_t a1 = reinterpret_cast<uintptr_t>(p1);
    const uintptr_t a2 = reinterpret_cast<uintptr_t>(p2);
    const uintptr_t a3 = reinterpret_cast<uintptr_t>(p3);
    const uint32_t c01 = (((a0 ^ a1) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
    const uint32_t c12 = (((a1 ^ a2) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
    const uint32_t c23 = (((a2 ^ a3) & uintptr_t{0x3FFFu}) == 0u) ? 1u : 0u;
    return (c01 + c12 + c23) >= 2u;
}

// GF8: NR <= 16 -> 16 acc + 1 mask_0f + 2 nibbles + 4 LUT/shuf = 23 / 32 ZMMs!
template <uint32_t NR>
SERVAL_NOINLINE void avx512_matmul_gf8_tile(uint8_t* const* dsts_tile,
                                             const uint8_t* const* srcs_batch,
                                             uint32_t jb,
                                             const uint8_t (*mt)[NR],
                                             size_t byte_begin,
                                             size_t byte_end,
                                             bool accum) noexcept {
    constexpr size_t kTileBytes = 2048u;
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTileBytes, byte_end - sb);
        size_t off = 0u;
        for (; len - off >= 64u; off += 64u) {
            const size_t pos = sb + off;
            __m512i acc[NR];
            if (accum) {
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_loadu_si512(dsts_tile[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE { acc[idx.value] = z; });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i sv = _mm512_loadu_si512(srcs_batch[j] + pos);
                const __m512i lo_n = _mm512_and_si512(sv, mask_0f);
                const __m512i hi_n = _mm512_and_si512(_mm512_srli_epi16(sv, 4), mask_0f);
                const uint8_t* cj = mt[j];
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const LutZmm lut = load_lut_streamed_zmm(tbl, cj[r]);
                    acc[r] = gf8_mac_nib_zmm(acc[r], lo_n, hi_n, lut);
                });
            }
            unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_storeu_si512(dsts_tile[r] + pos, acc[r]);
            });
        }
        const size_t rem = len - off;
        if (rem > 0u) {
            const size_t pos = sb + off;
            const __mmask64 m = tail_mask64(rem);
            __m512i acc[NR];
            if (accum) {
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_maskz_loadu_epi8(m, dsts_tile[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE { acc[idx.value] = z; });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i sv = _mm512_maskz_loadu_epi8(m, srcs_batch[j] + pos);
                const __m512i lo_n = _mm512_and_si512(sv, mask_0f);
                const __m512i hi_n = _mm512_and_si512(_mm512_srli_epi16(sv, 4), mask_0f);
                const uint8_t* cj = mt[j];
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const LutZmm lut = load_lut_streamed_zmm(tbl, cj[r]);
                    acc[r] = gf8_mac_nib_zmm(acc[r], lo_n, hi_n, lut);
                });
            }
            unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_mask_storeu_epi8(dsts_tile[r] + pos, m, acc[r]);
            });
        }
        sb += len;
    }
}

// Conflict-free L1D packed micro-panel for set-aliased wide GF8 matmul (e.g. S=64 KiB THP).
SERVAL_NOINLINE void avx512_matmul_gf8_aliased_packed(uint8_t* const* dsts,
                                                       uint32_t num_dst,
                                                       const uint8_t* const* srcs,
                                                       uint32_t num_src,
                                                       const uint8_t* mat_row_major,
                                                       size_t byte_begin,
                                                       size_t byte_end,
                                                       bool accumulate) noexcept {
    constexpr uint32_t kPackJb = 8u;
    constexpr size_t kPackTw = 1024u;
    alignas(64) uint8_t sp[kPackJb][kPackTw];
    const uint8_t* sp_ptrs[kPackJb] = {};
    for (uint32_t j = 0u; j < kPackJb; ++j) sp_ptrs[j] = sp[j];

    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(kPackJb, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kPackTw, byte_end - sb);
            for (uint32_t j = 0u; j < jb; ++j) {
                std::memcpy(sp[j], srcs[cb + j] + sb, len);
            }
            uint32_t r0 = 0u;
            for (; num_dst - r0 >= 12u; r0 += 12u) {
                uint8_t* dp[12];
                uint8_t mt[kPackJb][12];
                for (uint32_t r = 0u; r < 12u; ++r) {
                    dp[r] = dsts[r0 + r] + sb;
                    const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
                }
                avx512_matmul_gf8_tile<12u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
            }
            if (num_dst - r0 >= 8u) {
                uint8_t* dp[8];
                uint8_t mt[kPackJb][8];
                for (uint32_t r = 0u; r < 8u; ++r) {
                    dp[r] = dsts[r0 + r] + sb;
                    const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
                }
                avx512_matmul_gf8_tile<8u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
                r0 += 8u;
            }
            if (num_dst - r0 >= 4u) {
                uint8_t* dp[4];
                uint8_t mt[kPackJb][4];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    dp[r] = dsts[r0 + r] + sb;
                    const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
                }
                avx512_matmul_gf8_tile<4u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
                r0 += 4u;
            }
            if (num_dst - r0 >= 2u) {
                uint8_t* dp[2];
                uint8_t mt[kPackJb][2];
                for (uint32_t r = 0u; r < 2u; ++r) {
                    dp[r] = dsts[r0 + r] + sb;
                    const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
                }
                avx512_matmul_gf8_tile<2u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
                r0 += 2u;
            }
            if (r0 < num_dst) {
                uint8_t* dp[1] = {dsts[r0] + sb};
                uint8_t mt[kPackJb][1];
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = mrow[j];
                avx512_matmul_gf8_tile<1u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
            }
            sb += len;
        }
        cb += jb;
    }
}

void avx512_matmul_gf8(uint8_t* const* dsts,
                       uint32_t num_dst,
                       const uint8_t* const* srcs,
                       uint32_t num_src,
                       const uint8_t* mat_row_major,
                       size_t byte_begin,
                       size_t byte_end,
                       bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
    if (num_src == 0u) {
        if (!accumulate) {
            const size_t nbytes = byte_end - byte_begin;
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memset(dsts[r] + byte_begin, 0, nbytes);
            }
        }
        return;
    }
    const bool aliased = (num_src >= 12u) && ((byte_end - byte_begin) >= 1024u) &&
                         matmul_ptrs_l2_aliased(srcs[0], srcs[1], srcs[2], srcs[3]);
    if (aliased && num_dst >= 3u) {
        avx512_matmul_gf8_aliased_packed(dsts, num_dst, srcs, num_src, mat_row_major, byte_begin,
                                         byte_end, accumulate);
        return;
    }
    const uint32_t src_batch = aliased ? 8u : kMatmulSrcBatch;
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(src_batch, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        uint32_t r0 = 0u;
        for (; num_dst - r0 >= 12u; r0 += 12u) {
            uint8_t mt[kMatmulSrcBatch][12];
            for (uint32_t r = 0u; r < 12u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            avx512_matmul_gf8_tile<12u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
        }
        if (num_dst - r0 >= 8u) {
            uint8_t mt[kMatmulSrcBatch][8];
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            avx512_matmul_gf8_tile<8u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
            r0 += 8u;
        }
        if (num_dst - r0 >= 4u) {
            uint8_t mt[kMatmulSrcBatch][4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            avx512_matmul_gf8_tile<4u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
            r0 += 4u;
        }
        if (num_dst - r0 >= 2u) {
            uint8_t mt[kMatmulSrcBatch][2];
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            avx512_matmul_gf8_tile<2u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
            r0 += 2u;
        }
        if (r0 < num_dst) {
            uint8_t mt[kMatmulSrcBatch][1];
            const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
            for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = mrow[j];
            avx512_matmul_gf8_tile<1u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
        }
        cb += jb;
    }
}

// GF16 per-column MAC in 3 nibble passes over r so only 2 nibble ZMMs are live at once:
//   pass 1: k0*(lo0,hi0) -> a0,a1; pass 2: k1*(lo1,hi1) -> a0; pass 3: k2*(lo(v0^v1),hi(v0^v1)) -> a1.
//   NR=8: 16 acc + 1 mask_0f + 2 raw + 2 nibbles + 2 LUT + 2 products = 25 / 32 ZMMs -> 0 spills (GCC & Clang).
template <uint32_t NR>
SERVAL_FORCE_INLINE void avx512_matmul_gf16_accum_col(__m512i v0,
                                                       __m512i v1,
                                                       const NibblePair* tbl,
                                                       const Tw16Bytes* cj,
                                                       __m512i mask_0f,
                                                       __m512i (&a0)[NR],
                                                       __m512i (&a1)[NR]) noexcept {
    {
        const __m512i lo0 = _mm512_and_si512(v0, mask_0f);
        const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
        unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            const LutZmm l0 = load_lut_streamed_zmm(tbl, cj[r].k0);
            const __m512i p0_lo = _mm512_shuffle_epi8(l0.lo, lo0);
            const __m512i p0_hi = _mm512_shuffle_epi8(l0.hi, hi0);
            a0[r] = zmm_xor3(a0[r], p0_lo, p0_hi);
            a1[r] = zmm_xor3(a1[r], p0_lo, p0_hi);
        });
    }
    {
        const __m512i lo1 = _mm512_and_si512(v1, mask_0f);
        const __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask_0f);
        unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a0[r] = gf8_mac_nib_zmm(a0[r], lo1, hi1, load_lut_streamed_zmm(tbl, cj[r].k1));
        });
    }
    {
        const __m512i vs = _mm512_xor_si512(v0, v1);
        const __m512i los = _mm512_and_si512(vs, mask_0f);
        const __m512i his = _mm512_and_si512(_mm512_srli_epi16(vs, 4), mask_0f);
        unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a1[r] = gf8_mac_nib_zmm(a1[r], los, his, load_lut_streamed_zmm(tbl, cj[r].k2));
        });
    }
}

// GF16: NR <= 8 using 3 two-nibble passes (16 acc + 1 mask_0f + 2 raw + 2 nibbles + 4 LUT/shuf = 25/32 ZMMs).
// Compile-time unroll_idx<0, NR> guarantees 100% ZMM register scalarization (0 spills on GCC 13 & Clang 20).
template <uint32_t NR>
SERVAL_NOINLINE void avx512_matmul_gf16_tile(uint8_t* const (&d0)[NR],
                                              uint8_t* const (&d1)[NR],
                                              const uint8_t* const* s0,
                                              const uint8_t* const* s1,
                                              uint32_t jb,
                                              const Tw16Bytes (*mt)[NR],
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accum) noexcept {
    constexpr size_t kTileBytes = 2048u;
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTileBytes, byte_end - sb);
        size_t off = 0u;
        for (; len - off >= 64u; off += 64u) {
            const size_t pos = sb + off;
            __m512i a0[NR];
            __m512i a1[NR];
            if (accum) {
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_loadu_si512(d0[r] + pos);
                    a1[r] = _mm512_loadu_si512(d1[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = z;
                    a1[r] = z;
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_loadu_si512(s0[j] + pos);
                const __m512i v1 = _mm512_loadu_si512(s1[j] + pos);
                avx512_matmul_gf16_accum_col<NR>(v0, v1, tbl, mt[j], mask_0f, a0, a1);
            }
            unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_storeu_si512(d0[r] + pos, a0[r]);
                _mm512_storeu_si512(d1[r] + pos, a1[r]);
            });
        }
        const size_t rem = len - off;
        if (rem > 0u) {
            const size_t pos = sb + off;
            const __mmask64 m = tail_mask64(rem);
            __m512i a0[NR];
            __m512i a1[NR];
            if (accum) {
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_maskz_loadu_epi8(m, d0[r] + pos);
                    a1[r] = _mm512_maskz_loadu_epi8(m, d1[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = z;
                    a1[r] = z;
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_maskz_loadu_epi8(m, s0[j] + pos);
                const __m512i v1 = _mm512_maskz_loadu_epi8(m, s1[j] + pos);
                avx512_matmul_gf16_accum_col<NR>(v0, v1, tbl, mt[j], mask_0f, a0, a1);
            }
            unroll_idx<0u, NR>([&](auto idx) SERVAL_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_mask_storeu_epi8(d0[r] + pos, m, a0[r]);
                _mm512_mask_storeu_epi8(d1[r] + pos, m, a1[r]);
            });
        }
        sb += len;
    }
}

// Conflict-free L1D packed micro-panel for set-aliased wide GF16 matmul (e.g. S=64 KiB THP).
SERVAL_NOINLINE void avx512_matmul_gf16_aliased_packed(PlaneRows dsts,
                                                        uint32_t num_dst,
                                                        ConstPlaneRows srcs,
                                                        uint32_t num_src,
                                                        const uint16_t* mat_row_major,
                                                        size_t byte_begin,
                                                        size_t byte_end,
                                                        bool accumulate) noexcept {
    constexpr uint32_t kPackJb = 8u;
    constexpr size_t kPackTw = 512u;
    constexpr uint32_t kHoistGroups8 = 4u;
    alignas(64) uint8_t sp0[kPackJb][kPackTw];
    alignas(64) uint8_t sp1[kPackJb][kPackTw];
    const uint8_t* s0_ptrs[kPackJb] = {};
    const uint8_t* s1_ptrs[kPackJb] = {};
    for (uint32_t j = 0u; j < kPackJb; ++j) {
        s0_ptrs[j] = sp0[j];
        s1_ptrs[j] = sp1[j];
    }

    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(kPackJb, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        Tw16Bytes mt8_hoist[kHoistGroups8][kPackJb][8];
        Tw16Bytes mt4_hoist[kPackJb][4];
        Tw16Bytes mt2_hoist[kPackJb][2];
        Tw16Bytes mt1_hoist[kPackJb][1];
        {
            uint32_t r0 = 0u;
            for (uint32_t g = 0u; num_dst - r0 >= 8u && g < kHoistGroups8; r0 += 8u, ++g) {
                for (uint32_t r = 0u; r < 8u; ++r) {
                    const uint16_t* mrow =
                        mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt8_hoist[g][j][r] = make_tw16_bytes(mrow[j]);
                }
            }
            uint32_t rt = num_dst & ~uint32_t{7u};
            if (num_dst - rt >= 4u) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint16_t* mrow =
                        mat_row_major + static_cast<size_t>(rt + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt4_hoist[j][r] = make_tw16_bytes(mrow[j]);
                }
                rt += 4u;
            }
            if (num_dst - rt >= 2u) {
                for (uint32_t r = 0u; r < 2u; ++r) {
                    const uint16_t* mrow =
                        mat_row_major + static_cast<size_t>(rt + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt2_hoist[j][r] = make_tw16_bytes(mrow[j]);
                }
                rt += 2u;
            }
            if (rt < num_dst) {
                const uint16_t* mrow = mat_row_major + static_cast<size_t>(rt) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt1_hoist[j][0] = make_tw16_bytes(mrow[j]);
            }
        }
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kPackTw, byte_end - sb);
            for (uint32_t j = 0u; j < jb; ++j) {
                std::memcpy(sp0[j], pr_const(srcs, 0u, cb + j) + sb, len);
                std::memcpy(sp1[j], pr_const(srcs, 1u, cb + j) + sb, len);
            }
            uint32_t r0 = 0u;
            uint32_t g = 0u;
            for (; num_dst - r0 >= 8u; r0 += 8u, ++g) {
                uint8_t* d0[8];
                uint8_t* d1[8];
                for (uint32_t r = 0u; r < 8u; ++r) {
                    d0[r] = pr_mut(dsts, 0u, r0 + r) + sb;
                    d1[r] = pr_mut(dsts, 1u, r0 + r) + sb;
                }
                if (g < kHoistGroups8) {
                    avx512_matmul_gf16_tile<8u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt8_hoist[g], 0u, len,
                                                accum);
                } else {
                    Tw16Bytes mt[kPackJb][8];
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint16_t* mrow =
                            mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw16_bytes(mrow[j]);
                    }
                    avx512_matmul_gf16_tile<8u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt, 0u, len, accum);
                }
            }
            if (num_dst - r0 >= 4u) {
                uint8_t* d0[4];
                uint8_t* d1[4];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    d0[r] = pr_mut(dsts, 0u, r0 + r) + sb;
                    d1[r] = pr_mut(dsts, 1u, r0 + r) + sb;
                }
                avx512_matmul_gf16_tile<4u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt4_hoist, 0u, len,
                                            accum);
                r0 += 4u;
            }
            if (num_dst - r0 >= 2u) {
                uint8_t* d0[2];
                uint8_t* d1[2];
                for (uint32_t r = 0u; r < 2u; ++r) {
                    d0[r] = pr_mut(dsts, 0u, r0 + r) + sb;
                    d1[r] = pr_mut(dsts, 1u, r0 + r) + sb;
                }
                avx512_matmul_gf16_tile<2u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt2_hoist, 0u, len,
                                            accum);
                r0 += 2u;
            }
            if (r0 < num_dst) {
                uint8_t* d0[1] = {pr_mut(dsts, 0u, r0) + sb};
                uint8_t* d1[1] = {pr_mut(dsts, 1u, r0) + sb};
                avx512_matmul_gf16_tile<1u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt1_hoist, 0u, len,
                                            accum);
            }
            sb += len;
        }
        cb += jb;
    }
}

void avx512_matmul_gf16(PlaneRows dsts,
                        uint32_t num_dst,
                        ConstPlaneRows srcs,
                        uint32_t num_src,
                        const uint16_t* mat_row_major,
                        size_t byte_begin,
                        size_t byte_end,
                        bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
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
    if (num_src >= 12u && (byte_end - byte_begin) >= 1024u &&
        matmul_ptrs_l2_aliased(pr_const(srcs, 0u, 0u), pr_const(srcs, 0u, 1u),
                               pr_const(srcs, 0u, 2u), pr_const(srcs, 0u, 3u))) {
        avx512_matmul_gf16_aliased_packed(dsts, num_dst, srcs, num_src, mat_row_major, byte_begin,
                                          byte_end, accumulate);
        return;
    }
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(kMatmulSrcBatch, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        const uint8_t* s0[kMatmulSrcBatch];
        const uint8_t* s1[kMatmulSrcBatch];
        for (uint32_t j = 0u; j < jb; ++j) {
            s0[j] = pr_const(srcs, 0u, cb + j);
            s1[j] = pr_const(srcs, 1u, cb + j);
        }
        uint32_t r0 = 0u;
        for (; num_dst - r0 >= 8u; r0 += 8u) {
            uint8_t* d0[8];
            uint8_t* d1[8];
            Tw16Bytes mt[kMatmulSrcBatch][8];
            for (uint32_t r = 0u; r < 8u; ++r) {
                d0[r] = pr_mut(dsts, 0u, r0 + r);
                d1[r] = pr_mut(dsts, 1u, r0 + r);
                const uint16_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw16_bytes(mrow[j]);
            }
            avx512_matmul_gf16_tile<8u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
        }
        if (num_dst - r0 >= 4u) {
            uint8_t* d0[4];
            uint8_t* d1[4];
            Tw16Bytes mt[kMatmulSrcBatch][4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                d0[r] = pr_mut(dsts, 0u, r0 + r);
                d1[r] = pr_mut(dsts, 1u, r0 + r);
                const uint16_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw16_bytes(mrow[j]);
            }
            avx512_matmul_gf16_tile<4u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            r0 += 4u;
        }
        if (num_dst - r0 >= 2u) {
            uint8_t* d0[2];
            uint8_t* d1[2];
            Tw16Bytes mt[kMatmulSrcBatch][2];
            for (uint32_t r = 0u; r < 2u; ++r) {
                d0[r] = pr_mut(dsts, 0u, r0 + r);
                d1[r] = pr_mut(dsts, 1u, r0 + r);
                const uint16_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw16_bytes(mrow[j]);
            }
            avx512_matmul_gf16_tile<2u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            r0 += 2u;
        }
        if (r0 < num_dst) {
            uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
            uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
            Tw16Bytes mt[kMatmulSrcBatch][1];
            const uint16_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
            for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = make_tw16_bytes(mrow[j]);
            avx512_matmul_gf16_tile<1u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
        }
        cb += jb;
    }
}

// Register-only scheduling fence over all 16 radix-4 data ZMMs: serializes consecutive butterflies so
// Clang's machine scheduler cannot interleave them past 32 live ZMMs (no memory traffic emitted).
#if defined(__GNUC__) || defined(__clang__)
#  define AVX512_ZMM_FENCE16()                                                                   \
      do {                                                                                      \
          asm volatile(""                                                                       \
                       : "+v"(r0_0), "+v"(r0_1), "+v"(r0_2), "+v"(r0_3), "+v"(r1_0), "+v"(r1_1), \
                         "+v"(r1_2), "+v"(r1_3));                                               \
          asm volatile(""                                                                       \
                       : "+v"(r2_0), "+v"(r2_1), "+v"(r2_2), "+v"(r2_3), "+v"(r3_0), "+v"(r3_1), \
                         "+v"(r3_2), "+v"(r3_3));                                               \
      } while (0)
#else
#  define AVX512_ZMM_FENCE16() ((void)0)
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define AVX512_UNROLL_4 _Pragma("GCC unroll 4")
#else
#define AVX512_UNROLL_4
#endif


constexpr KernelTable kAvx512KernelTable{
    IsaLevel::Avx512,
    "AVX512",
    &avx512_xor_buf,
    &avx512_scale_gf8,
    &avx512_mul_add_gf8,
    &avx512_scale_gf16,
    &avx512_mul_add_gf16,
    &avx512_scale_gf32,
    &avx512_mul_add_gf32,
    &avx512_matmul_gf8,
    &avx512_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kAvx512KernelTable),
              "kAvx512KernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kAvx512KernelTable) == 0u,
              "kAvx512KernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx512() noexcept {
    return kAvx512KernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
