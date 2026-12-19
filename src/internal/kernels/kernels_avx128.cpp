// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure 128-bit VEX AVX (3-operand vpshufb/vpxor/vpand/vpsrlw split-nibble LUT,
// NO YMM 256-bit, NO AVX2, NO GFNI, NO AVX-512/EVEX) compute kernels for cheetah-rateless.
//
// Compiled strictly with: -mavx -mssse3 -mpclmul (NO -mavx2, NO -mgfni, NO EVEX)
//
// Microarchitecture & ISA-isolation guarantees:
//   - All helpers, tables, and templates live inside an anonymous namespace
//     (zero weak/COMDAT symbols even in -O0 Debug builds).
//   - Zero heap allocations, zero exceptions, zero RTTI, zero STL containers.
//   - Uses 128-bit VEX 3-operand __m128i intrinsics exclusively (zero destructive
//     movdqa register copies vs legacy SSSE3, zero YMM/ZMM/EVEX instructions,
//     works on pre-AVX2 Sandy Bridge / Ivy Bridge / Bulldozer / Jaguar).
//   - 16-XMM register discipline across GF(2^8) Fused R8/R4/R2, PhiLCH16 Fused R4/R2,
//     PhiLCH32 R2, deriv_novel and L2-tiled Cauchy matmul: 0 XMM %rsp spills/reloads inside
//     the innermost vector loops (measured on Clang 20.1.8 and GCC 13.3, -O3, with the
//     CMake AVX128 flags). Remaining XMM stack traffic is outside those loops (twiddle-table
//     setup, per-batch prep).
//   - Strictly bounded NibblePair indexing (&tbl_base[c], zero [expr.add]/4 UB).

// Forbidden-feature diagnostic applies to every x86 target (incl. standalone 32-bit builds);
// the implementation below is x86-64 only.
#if !defined(_M_ARM64EC) &&                                                    \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
// IsaLevel::Avx128 targets pre-AVX2 parts (Sandy/Ivy Bridge, Jaguar) dispatched without
// FMA/F16C/BMI1/BMI2/LZCNT/AES, so this TU must not assume them either. Checked on every
// compiler (incl. clang-cl, which defines _MSC_VER but honors /clang:-m*); native MSVC /arch:AVX
// defines only __AVX__ among these.
#if defined(__SSE4A__) || defined(__3dNOW__) || defined(__3dNOW_A__) || defined(__ABM__) ||      \
    ((defined(__x86_64__) || defined(_M_X64)) && defined(__LAHF_SAHF__)) ||                      \
    defined(__VPCLMULQDQ__) || defined(__AES__) || defined(__VAES__) || defined(__KL__) ||       \
    defined(__WIDEKL__) || defined(__SHA__) || defined(__SHA512__) || defined(__SM3__) ||        \
    defined(__SM4__) || defined(__BMI__) || defined(__BMI2__) || defined(__LZCNT__) ||           \
    defined(__TBM__) || defined(__MOVBE__) || defined(__ADX__) || defined(__RDRND__) ||          \
    defined(__RDSEED__) || defined(__RTM__) || defined(__HLE__) || defined(__CLFLUSHOPT__) ||    \
    defined(__CLWB__) || defined(__CLZERO__) || defined(__CLDEMOTE__) ||                         \
    defined(__WBNOINVD__) || defined(__WAITPKG__) || defined(__SERIALIZE__) ||                   \
    defined(__TSXLDTRK__) || defined(__UINTR__) || defined(__HRESET__) ||                        \
    defined(__PTWRITE__) || defined(__RDPID__) || defined(__RDPRU__) || defined(__INVPCID__) ||  \
    defined(__USERMSR__) || defined(__MOVRS__) || defined(__FSGSBASE__) ||                       \
    defined(__XSAVEOPT__) || defined(__XSAVEC__) || defined(__XSAVES__) ||                       \
    defined(__MOVDIRI__) || defined(__MOVDIR64B__) || defined(__MWAITX__) || defined(__PKU__) || \
    defined(__PRFCHW__) || defined(__PREFETCHWT1__) || defined(__PREFETCHI__) ||                 \
    defined(__SHSTK__) || defined(__ENQCMD__) || defined(__LWP__) || defined(__SGX__) ||         \
    defined(__PCONFIG__) || defined(__CMPCCXADD__) || defined(__RAOINT__) || defined(__FMA__) || \
    defined(__FMA4__) || defined(__XOP__) || defined(__F16C__) || defined(__AVX2__) ||           \
    defined(__AVXVNNI__) || defined(__AVXIFMA__) || defined(__AVXVNNIINT8__) ||                  \
    defined(__AVXVNNIINT16__) || defined(__AVXNECONVERT__) || defined(__GFNI__) ||               \
    defined(__EVEX256__) || defined(__EVEX512__) || defined(__AVX512F__) ||                      \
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
# error "src/internal/kernels/kernels_avx128.cpp forbids every ISA extension beyond AVX (128-bit VEX) + SSE4.2/POPCNT/PCLMUL/XSAVE (no AVX2, FMA, F16C, BMI, LZCNT, AES, SHA, GFNI, AVX-512, ...)"
#endif
#endif

#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(_M_X64))

#if !defined(__AVX__)
# error "src/internal/kernels/kernels_avx128.cpp must be compiled with -mavx (or /arch:AVX)"
#endif
#if (!defined(_MSC_VER) || defined(__clang__)) && !defined(__SSSE3__)
# error "src/internal/kernels/kernels_avx128.cpp must be compiled with -mssse3"
#endif

#include "kernels/kernels.hpp"
#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace serval {

namespace {

// ============================================================================
// 0. Strictly Private Tables, Barriers & Scalar Helpers (Zero COMDAT!)
// ============================================================================

#if defined(_MSC_VER)
# define AVX128_PIN_PTR(p) ((void)0)
# define AVX128_PIN_XMM(v) ((void)0)
#else
# define AVX128_PIN_PTR(p) asm volatile("" : "+r"(p))
# define AVX128_PIN_XMM(v) asm volatile("" : "+x"(v))
#endif

// Suppress scalar-tail auto-vectorization so -mavx never emits 256-bit YMM ops.
#if defined(__clang__)
# define AVX128_NO_VEC_LOOP _Pragma("clang loop vectorize(disable) unroll(disable)")
#elif defined(__GNUC__) && (__GNUC__ >= 14)
# define AVX128_NO_VEC_LOOP _Pragma("GCC novector")
#elif defined(__GNUC__)
# pragma GCC optimize("no-tree-vectorize")
# define AVX128_NO_VEC_LOOP
#else
# define AVX128_NO_VEC_LOOP
#endif

inline constexpr uint32_t kLocalFftDim = 24u;
inline constexpr uint32_t kLocalMaxFftSize = uint32_t{1u} << kLocalFftDim;
inline constexpr uint8_t kLocalAlpha = 0x20u;
inline constexpr uint16_t kLocalBeta = 0x2000u;
inline constexpr uint64_t kLocalAffineId = 0x0102040810204080ull;
inline constexpr uint8_t kLocalCantor8[8] = {
    0x01u, 0xD7u, 0x4Eu, 0x0Au, 0xC5u, 0x48u, 0x09u, 0xFAu,
};

static_assert(kLocalAlpha == kTowerAlpha);
static_assert(kLocalBeta == kTower32Beta);
static_assert(kLocalAffineId == kGf8AffineIdentity);
static_assert(kLocalCantor8[0] == kCantor8[0] && kLocalCantor8[7] == kCantor8[7]);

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

constexpr uint8_t local_gf8_sq_slow(uint8_t a) noexcept {
    return local_gf8_mul_slow(a, a);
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

constexpr uint16_t local_gf16_mul_slow(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = local_gf16_lo(a);
    const uint8_t a1 = local_gf16_hi(a);
    const uint8_t b0 = local_gf16_lo(b);
    const uint8_t b1 = local_gf16_hi(b);
    const uint8_t p0 = local_gf8_mul_slow(a0, b0);
    const uint8_t p1 = local_gf8_mul_slow(kLocalAlpha, local_gf8_mul_slow(a1, b1));
    const uint8_t p2 =
        local_gf8_mul_slow(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return local_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

constexpr uint16_t local_gf16_sq_slow(uint16_t a) noexcept {
    const uint8_t a0_sq = local_gf8_sq_slow(local_gf16_lo(a));
    const uint8_t a1_sq = local_gf8_sq_slow(local_gf16_hi(a));
    return local_gf16_pack(static_cast<uint8_t>(a0_sq ^ local_gf8_mul_slow(kLocalAlpha, a1_sq)),
                           a1_sq);
}

constexpr uint32_t local_gf32_sq_slow(uint32_t a) noexcept {
    const uint16_t a0_sq = local_gf16_sq_slow(local_gf32_lo16(a));
    const uint16_t a1_sq = local_gf16_sq_slow(local_gf32_hi16(a));
    return local_gf32_pack(static_cast<uint16_t>(a0_sq ^ local_gf16_mul_slow(kLocalBeta, a1_sq)),
                           a1_sq);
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

struct LocalTowerTables {
    uint8_t omega8[256];
    uint32_t basis[kLocalFftDim];
    uint32_t s_basis[kLocalFftDim][kLocalFftDim];
    uint8_t sq8[256];
};

constexpr LocalTowerTables make_local_tower_tables() noexcept {
    LocalTowerTables t{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint8_t acc = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (((i >> b) & 1u) != 0u) {
                acc = static_cast<uint8_t>(acc ^ kLocalCantor8[b]);
            }
        }
        t.omega8[i] = acc;
        t.sq8[i] = local_gf8_sq_slow(static_cast<uint8_t>(i));
    }
    for (uint32_t j = 0u; j < 8u; ++j) {
        t.basis[j] = static_cast<uint32_t>(kLocalCantor8[j]);
        t.basis[8u + j] = static_cast<uint32_t>(kLocalCantor8[j]) << 8u;
        t.basis[16u + j] = static_cast<uint32_t>(kLocalCantor8[j]) << 16u;
    }
    for (uint32_t k = 0u; k < kLocalFftDim; ++k) {
        t.s_basis[0][k] = t.basis[k];
    }
    for (uint32_t j = 0u; j + 1u < kLocalFftDim; ++j) {
        for (uint32_t k = 0u; k < kLocalFftDim; ++k) {
            const uint32_t sv = t.s_basis[j][k];
            t.s_basis[j + 1u][k] = local_gf32_sq_slow(sv) ^ sv;
        }
    }
    return t;
}

static constexpr NibbleTable256 kNibbleTbl = make_local_nibble_table();
static constexpr LocalTowerTables kLocalTower = make_local_tower_tables();

constexpr bool verify_local_tables_match_tower() noexcept {
    for (uint32_t i = 0u; i < 256u; ++i) {
        if (kLocalTower.omega8[i] != kOmega8Tables.fwd[i]) return false;
    }
    for (uint32_t j = 0u; j < kLocalFftDim; ++j) {
        if (kLocalTower.basis[j] != kTowerBasis[j]) return false;
        for (uint32_t k = 0u; k < kLocalFftDim; ++k) {
            if (kLocalTower.s_basis[j][k] != kTowerLchTables.s_basis[j][k]) return false;
        }
    }
    return true;
}
static_assert(verify_local_tables_match_tower(),
              "Private AVX128 tower tables diverged from tower.hpp");

CHEETAH_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

// Pure 128-bit XMM copy so -mavx compilers (incl. MSVC /arch:AVX) never expand memcpy into
// 256-bit YMM moves + vzeroupper inside this AVX128 TU.
CHEETAH_NOINLINE_NOVEC void avx128_copy_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32u));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), v1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u), v2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u), v3);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        dst[i] = src[i];
    }
}

CHEETAH_FORCE_INLINE void safe_copy(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    if (dst != src && len > 0u) {
        avx128_copy_buf(dst, src, len);
    }
}

CHEETAH_FORCE_INLINE uint32_t ctz32_local(uint32_t x) noexcept {
    if (x == 0u) return 32u;
#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    uint32_t r = 0u;
    __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x) : "cc");
    return r;
#elif defined(_MSC_VER)
    unsigned long idx = 0u;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

CHEETAH_FORCE_INLINE uint32_t floor_log2_local(uint32_t v) noexcept {
    if (v <= 1u) return 0u;
#if defined(_MSC_VER)
    unsigned long idx = 0u;
    _BitScanReverse(&idx, v);
    return static_cast<uint32_t>(idx);
#else
    return 31u - static_cast<uint32_t>(__builtin_clz(v));
#endif
}

CHEETAH_FORCE_INLINE uint8_t gf8_mul_lut(uint8_t c, uint8_t x) noexcept {
    const NibblePair& np = kNibbleTbl.entry[c];
    return static_cast<uint8_t>(np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
}

CHEETAH_FORCE_INLINE uint16_t gf16_mul_lut(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = local_gf16_lo(a);
    const uint8_t a1 = local_gf16_hi(a);
    const uint8_t b0 = local_gf16_lo(b);
    const uint8_t b1 = local_gf16_hi(b);
    const uint8_t p0 = gf8_mul_lut(a0, b0);
    const uint8_t p1 = kNibbleTbl.alpha_mul[gf8_mul_lut(a1, b1)];
    const uint8_t p2 = gf8_mul_lut(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return local_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

CHEETAH_FORCE_INLINE uint16_t gf16_mul_beta_lut(uint16_t x) noexcept {
    const uint8_t x0 = local_gf16_lo(x);
    const uint8_t x1 = local_gf16_hi(x);
    const uint8_t r0 = kNibbleTbl.alpha_mul[kNibbleTbl.alpha_mul[x1]];
    const uint8_t r1 = kNibbleTbl.alpha_mul[static_cast<uint8_t>(x0 ^ x1)];
    return local_gf16_pack(r0, r1);
}

CHEETAH_FORCE_INLINE uint32_t gf32_mul_lut(uint32_t a, uint32_t b) noexcept {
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

CHEETAH_FORCE_INLINE uint16_t gf16_sq_lut(uint16_t a) noexcept {
    const uint8_t a0_sq = kLocalTower.sq8[local_gf16_lo(a)];
    const uint8_t a1_sq = kLocalTower.sq8[local_gf16_hi(a)];
    return local_gf16_pack(static_cast<uint8_t>(a0_sq ^ kNibbleTbl.alpha_mul[a1_sq]), a1_sq);
}

CHEETAH_FORCE_INLINE uint32_t gf32_sq_lut(uint32_t a) noexcept {
    const uint16_t a0_sq = gf16_sq_lut(local_gf32_lo16(a));
    const uint16_t a1_sq = gf16_sq_lut(local_gf32_hi16(a));
    return local_gf32_pack(static_cast<uint16_t>(a0_sq ^ gf16_mul_beta_lut(a1_sq)), a1_sq);
}

CHEETAH_FORCE_INLINE uint16_t local_omega16(uint16_t idx) noexcept {
    return local_gf16_pack(kLocalTower.omega8[idx & 0xFFu], kLocalTower.omega8[idx >> 8u]);
}

CHEETAH_FORCE_INLINE uint32_t local_omega32(uint32_t idx) noexcept {
    return local_gf32_pack4(kLocalTower.omega8[idx & 0xFFu],
                            kLocalTower.omega8[(idx >> 8u) & 0xFFu],
                            kLocalTower.omega8[(idx >> 16u) & 0xFFu],
                            kLocalTower.omega8[(idx >> 24u) & 0xFFu]);
}

CHEETAH_FORCE_INLINE uint32_t eval_s_32(uint32_t j, uint32_t x) noexcept {
    if (j >= 32u) return 0u;
    if (j >= 16u) {
        uint16_t y16 = local_gf32_hi16(x);
        const uint32_t rem = j - 16u;
        if (rem >= 8u) {
            uint8_t y8 = local_gf16_hi(y16);
            for (uint32_t r = 0u; r < rem - 8u; ++r) {
                y8 = static_cast<uint8_t>(kLocalTower.sq8[y8] ^ y8);
            }
            return static_cast<uint32_t>(y8);
        }
        for (uint32_t r = 0u; r < rem; ++r) {
            y16 = static_cast<uint16_t>(gf16_sq_lut(y16) ^ y16);
        }
        return static_cast<uint32_t>(y16);
    }
    uint32_t y = x;
    for (uint32_t r = 0u; r < j; ++r) {
        y = gf32_sq_lut(y) ^ y;
    }
    return y;
}

CHEETAH_FORCE_INLINE void init_ctz_deltas(uint32_t st,
                                          uint32_t shift_bit,
                                          uint32_t out_deltas[kLocalFftDim]) noexcept {
    uint32_t acc = 0u;
    for (uint32_t k = 0u; k < kLocalFftDim; ++k) {
        const uint32_t col = shift_bit + k;
        if (col < kLocalFftDim) {
            acc ^= kLocalTower.s_basis[st][col];
        }
        out_deltas[k] = acc;
    }
}

CHEETAH_FORCE_INLINE uint32_t lch_tw_32(uint32_t st,
                                        uint32_t shift_elem,
                                        uint32_t local_blk) noexcept {
    if (st >= kLocalFftDim) return 0u;
    uint32_t acc = eval_s_32(st, shift_elem);
    uint32_t bits = (local_blk & (kLocalMaxFftSize - 1u)) >> (st + 1u);
    while (bits != 0u) {
        const uint32_t k = ctz32_local(bits);
        const uint32_t col = st + 1u + k;
        if (col < kLocalFftDim) {
            acc ^= kLocalTower.s_basis[st][col];
        }
        bits &= bits - 1u;
    }
    return acc;
}

CHEETAH_FORCE_INLINE Tier stage_tier_32(uint32_t st, uint32_t shift_elem, uint32_t dim) noexcept {
    if (st >= kLocalFftDim) return Tier::Tier32;
    uint32_t mask_or = eval_s_32(st, shift_elem);
    const uint32_t lim = (dim < kLocalFftDim) ? dim : kLocalFftDim;
    for (uint32_t k = st + 1u; k < lim; ++k) {
        mask_or |= kLocalTower.s_basis[st][k];
    }
    if ((mask_or >> 8u) == 0u) return Tier::Tier8;
    if ((mask_or >> 16u) == 0u) return Tier::Tier16;
    return Tier::Tier32;
}

CHEETAH_FORCE_INLINE uint8_t affine_eval_byte(uint8_t x, uint64_t mat) noexcept {
    uint8_t out = 0u;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const uint8_t row = static_cast<uint8_t>((mat >> (8 * (7 - out_bit))) & 0xFFu);
        uint8_t v = static_cast<uint8_t>(row & x);
        v = static_cast<uint8_t>(v ^ (v >> 4u));
        v = static_cast<uint8_t>(v ^ (v >> 2u));
        v = static_cast<uint8_t>(v ^ (v >> 1u));
        if ((v & 1u) != 0u) {
            out = static_cast<uint8_t>(out | (1u << out_bit));
        }
    }
    return out;
}

struct LocalTw16 {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    uint8_t is_sub;
};

CHEETAH_FORCE_INLINE LocalTw16 make_local_tw16(uint16_t w) noexcept {
    const uint8_t w0 = local_gf16_lo(w);
    const uint8_t w1 = local_gf16_hi(w);
    return LocalTw16{w0, kNibbleTbl.alpha_mul[w1], static_cast<uint8_t>(w0 ^ w1),
                     static_cast<uint8_t>(w1 == 0u ? 1u : 0u)};
}

struct alignas(16) LocalTw32 {
    uint8_t k[16];  // m0.{k0,k1,k2}, m1.{k0,k1,k2}, m2.{k0,k1,k2}
};

CHEETAH_FORCE_INLINE LocalTw32 make_local_tw32(uint32_t w) noexcept {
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

CHEETAH_FORCE_INLINE uint8_t* pr_mut(const PlaneRows& pr,
                                     uint32_t plane,
                                     uint32_t row) noexcept {
    if (plane == 0u) return pr.rows[0][row];
    if (pr.rows[1] != nullptr) return pr.rows[plane][row];
    return pr.rows[0][row] + static_cast<size_t>(plane) * pr.plane_stride;
}

CHEETAH_FORCE_INLINE const uint8_t* pr_const(const ConstPlaneRows& pr,
                                             uint32_t plane,
                                             uint32_t row) noexcept {
    if (plane == 0u) return pr.rows[0][row];
    if (pr.rows[1] != nullptr) return pr.rows[plane][row];
    return pr.rows[0][row] + static_cast<size_t>(plane) * pr.plane_stride;
}

CHEETAH_FORCE_INLINE uint8_t* ptr_off_128(uint8_t* ptr, size_t d) noexcept {
    uint8_t* res = (ptr != nullptr) ? (ptr + d) : nullptr;
#if !defined(_MSC_VER)
    asm volatile("" : "+r"(res));
#endif
    return res;
}

CHEETAH_FORCE_INLINE PlaneSlab slab_off(const PlaneSlab& s, size_t row_idx) noexcept {
    const size_t d = row_idx * s.row_stride;
    return PlaneSlab{{
                         ptr_off_128(s.p[0], d),
                         ptr_off_128(s.p[1], d),
                         ptr_off_128(s.p[2], d),
                         ptr_off_128(s.p[3], d),
                     },
                     s.row_stride};
}

CHEETAH_FORCE_INLINE ConstPlaneSlab as_cslab(const PlaneSlab& s) noexcept {
    return ConstPlaneSlab{{s.p[0], s.p[1], s.p[2], s.p[3]}, s.row_stride};
}

// Pure 128-bit XMM zero-fill so GCC -mavx never expands bounded memset into 256-bit YMM stores.
CHEETAH_NOINLINE_NOVEC void avx128_zero_buf(uint8_t* dst, size_t nbytes) noexcept {
    const __m128i z = _mm_setzero_si128();
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), z);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), z);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u), z);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u), z);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), z);
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        dst[i] = 0u;
    }
}

CHEETAH_FORCE_INLINE size_t choose_slab_bytes(uint32_t num_rows, uint32_t num_planes) noexcept {
    constexpr size_t kL2Target = size_t{768u} * 1024u;
    const size_t denom = static_cast<size_t>(num_rows) * static_cast<size_t>(num_planes);
    if (denom == 0u) return 4096u;
    size_t slab = kL2Target / denom;
    slab &= ~size_t{63u};
    if (slab < 256u) slab = 256u;  // L2 floor: >= 16 XMM vectors per row call
    if (slab > 4096u) slab = 4096u;
    return slab;
}

CHEETAH_FORCE_INLINE size_t choose_l3_slab_bytes(uint32_t num_rows, uint32_t num_planes) noexcept {
    constexpr size_t kL3Target = size_t{16u} * 1024u * 1024u;
    const size_t denom = static_cast<size_t>(num_rows) * static_cast<size_t>(num_planes);
    if (denom == 0u) return 4096u;
    size_t slab = kL3Target / denom;
    slab &= ~size_t{63u};
    // Floor per plane count (measured SSSE3/AVX128, log_n = 16, S = 1408 / 1 KiB rows):
    // PhiLCH16 (2 planes) runs 1.3-1.5x faster with 256 B chunks than with 128 B, while
    // PhiLCH32 (4 planes) keeps 64 B chunks (16 MiB footprint), which beat 256 B by 1.6x.
    const size_t floor_bytes = (num_planes <= 2u) ? size_t{256u} : size_t{64u};
    if (slab < floor_bytes) slab = floor_bytes;
    if (slab > 4096u) slab = 4096u;
    return slab;
}

CHEETAH_FORCE_INLINE __m128i load_16b_aligned(const uint8_t* ptr) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(ptr));
}

// 3-operand VEX 128-bit GF(2^8) multiply (vpshufb, vpxor, vpand, vpsrlw — zero movdqa!).
CHEETAH_FORCE_INLINE __m128i gf8_mul_vec(__m128i x,
                                         __m128i lo_tbl,
                                         __m128i hi_tbl,
                                         __m128i mask_0f) noexcept {
    const __m128i lo_n = _mm_and_si128(x, mask_0f);
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_n), _mm_shuffle_epi8(hi_tbl, hi_n));
}

CHEETAH_FORCE_INLINE __m128i gf8_mul_xor_vec(__m128i acc,
                                             __m128i x,
                                             __m128i lo_tbl,
                                             __m128i hi_tbl,
                                             __m128i mask_0f) noexcept {
    const __m128i lo_n = _mm_and_si128(x, mask_0f);
    acc = _mm_xor_si128(acc, _mm_shuffle_epi8(lo_tbl, lo_n));
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(acc, _mm_shuffle_epi8(hi_tbl, hi_n));
}

// Ultra-low-pressure 1-table-at-a-time nibble MAC helpers (<= 11 XMMs live even with 8 data XMMs!).
CHEETAH_FORCE_INLINE void gf8_mac1_1tbl(__m128i& a0,
                                        __m128i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX128_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        AVX128_PIN_XMM(a0);
    }
    AVX128_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        AVX128_PIN_XMM(a0);
    }
}

CHEETAH_FORCE_INLINE void gf8_mac2_1tbl(__m128i& a0,
                                        __m128i& a1,
                                        __m128i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX128_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        AVX128_PIN_XMM(a0);
        AVX128_PIN_XMM(a1);
    }
    AVX128_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        AVX128_PIN_XMM(a0);
        AVX128_PIN_XMM(a1);
    }
}

CHEETAH_FORCE_INLINE void gf8_mac4_1tbl(__m128i& a0,
                                        __m128i& a1,
                                        __m128i& a2,
                                        __m128i& a3,
                                        __m128i x,
                                        const NibblePair* tbl_base,
                                        uint8_t c,
                                        __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX128_PIN_PTR(e);
    {
        const __m128i lo = load_16b_aligned(e->lo);
        const __m128i t = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        AVX128_PIN_XMM(a0);
        AVX128_PIN_XMM(a1);
        AVX128_PIN_XMM(a2);
        AVX128_PIN_XMM(a3);
    }
    AVX128_PIN_PTR(e);
    {
        const __m128i hi = load_16b_aligned(e->hi);
        const __m128i t = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        AVX128_PIN_XMM(a0);
        AVX128_PIN_XMM(a1);
        AVX128_PIN_XMM(a2);
        AVX128_PIN_XMM(a3);
    }
}

// ============================================================================
// 1. Contiguous Vector Primitives
// ============================================================================

CHEETAH_NOINLINE_NOVEC void xor_buf_tail(uint8_t* dst,
                                         const uint8_t* src,
                                         size_t i,
                                         size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

CHEETAH_NOINLINE void avx128_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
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
    if (i < nbytes) xor_buf_tail(dst, src, i, nbytes);
}

CHEETAH_NOINLINE_NOVEC void xor3_buf_tail(uint8_t* dst,
                                          const uint8_t* a,
                                          const uint8_t* b,
                                          size_t i,
                                          size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

CHEETAH_NOINLINE void avx128_xor3_buf(uint8_t* dst,
                                      const uint8_t* a,
                                      const uint8_t* b,
                                      size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16u));
        const __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 32u));
        const __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 48u));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16u));
        const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 32u));
        const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 48u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(a0, b0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), _mm_xor_si128(a1, b1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u), _mm_xor_si128(a2, b2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u), _mm_xor_si128(a3, b3));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(a0, b0));
    }
    if (i < nbytes) xor3_buf_tail(dst, a, b, i, nbytes);
}

CHEETAH_NOINLINE void avx128_apply_affine_gf8(uint8_t* dst,
                                              const uint8_t* src,
                                              uint64_t mat,
                                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (mat == 0ull) {
        avx128_zero_buf(dst, nbytes);
        return;
    }
    if (mat == kLocalAffineId) {
        safe_copy(dst, src, nbytes);
        return;
    }
    alignas(16) uint8_t lo[16];
    alignas(16) uint8_t hi[16];
    AVX128_NO_VEC_LOOP
    for (uint32_t n = 0u; n < 16u; ++n) {
        lo[n] = affine_eval_byte(static_cast<uint8_t>(n), mat);
        hi[n] = affine_eval_byte(static_cast<uint8_t>(n << 4u), mat);
    }
    const __m128i lo_tbl = load_16b_aligned(lo);
    const __m128i hi_tbl = load_16b_aligned(hi);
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
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(lo[x & 0x0Fu] ^ hi[x >> 4u]);
    }
}

CHEETAH_NOINLINE void avx128_scale_gf8(uint8_t* dst,
                                       const uint8_t* src,
                                       uint8_t c,
                                       size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        avx128_zero_buf(dst, nbytes);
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
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
    }
}

CHEETAH_NOINLINE void avx128_mul_add_gf8(uint8_t* dst,
                                         const uint8_t* src,
                                         uint8_t c,
                                         size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        avx128_xor_buf(dst, src, nbytes);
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
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(dst[i] ^ np.lo[x & 0x0Fu] ^ np.hi[x >> 4u]);
    }
}

CHEETAH_NOINLINE_NOVEC void scale_gf16_tail(uint8_t* d0,
                                            uint8_t* d1,
                                            const uint8_t* s0,
                                            const uint8_t* s1,
                                            LocalTw16 tw,
                                            size_t i,
                                            size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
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

CHEETAH_NOINLINE void avx128_scale_gf16_general(uint8_t* d0,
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
    }
    if (i < nbytes) {
        scale_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void avx128_scale_gf16(uint8_t* d0,
                       uint8_t* d1,
                       const uint8_t* s0,
                       const uint8_t* s1,
                       uint16_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        avx128_zero_buf(d0, nbytes);
        avx128_zero_buf(d1, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(d0, s0, nbytes);
        safe_copy(d1, s1, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(c);
    if (tw.is_sub != 0u) {
        avx128_scale_gf8(d0, s0, tw.k0, nbytes);
        avx128_scale_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    avx128_scale_gf16_general(d0, d1, s0, s1, tw, nbytes);
}

CHEETAH_NOINLINE_NOVEC void mul_add_gf16_tail(uint8_t* d0,
                                              uint8_t* d1,
                                              const uint8_t* s0,
                                              const uint8_t* s1,
                                              LocalTw16 tw,
                                              size_t i,
                                              size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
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

CHEETAH_NOINLINE void avx128_mul_add_gf16_general(uint8_t* d0,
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
    }
    if (i < nbytes) {
        mul_add_gf16_tail(d0, d1, s0, s1, tw, i, nbytes);
    }
}

void avx128_mul_add_gf16(uint8_t* d0,
                         uint8_t* d1,
                         const uint8_t* s0,
                         const uint8_t* s1,
                         uint16_t c,
                         size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        avx128_xor_buf(d0, s0, nbytes);
        avx128_xor_buf(d1, s1, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(c);
    if (tw.is_sub != 0u) {
        avx128_mul_add_gf8(d0, s0, tw.k0, nbytes);
        avx128_mul_add_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    avx128_mul_add_gf16_general(d0, d1, s0, s1, tw, nbytes);
}

// 9-step P0-free GF(2^32) direct-accumulation MAC (1 table at a time -> <= 11 XMMs peak!).
CHEETAH_FORCE_INLINE void gf32_mac_lo_m0_m1(__m128i& a0,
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
    AVX128_PIN_PTR(twk);
    gf8_mac4_1tbl(a0, a1, a2, a3, s0, tbl_base, twk[0], mask_0f);
    AVX128_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a2, s1, tbl_base, twk[1], mask_0f);
    AVX128_PIN_PTR(twk);
    gf8_mac2_1tbl(a1, a3, _mm_xor_si128(s0, s1), tbl_base, twk[2], mask_0f);
    AVX128_PIN_PTR(twk);
    gf8_mac2_1tbl(a0, a1, s2, tbl_base, twk[3], mask_0f);
    AVX128_PIN_PTR(twk);
    gf8_mac1_1tbl(a0, s3, tbl_base, twk[4], mask_0f);
    AVX128_PIN_PTR(twk);
    gf8_mac1_1tbl(a1, _mm_xor_si128(s2, s3), tbl_base, twk[5], mask_0f);
}

CHEETAH_FORCE_INLINE void gf32_mac_hi_m2(__m128i& a2,
                                         __m128i& a3,
                                         __m128i sum0,
                                         __m128i sum1,
                                         const uint8_t* twk,
                                         const NibblePair* tbl_base,
                                         __m128i mask_0f) noexcept {
    AVX128_PIN_PTR(twk);
    gf8_mac2_1tbl(a2, a3, sum0, tbl_base, twk[6], mask_0f);
    AVX128_PIN_PTR(twk);
    gf8_mac1_1tbl(a2, sum1, tbl_base, twk[7], mask_0f);
    AVX128_PIN_PTR(twk);
    gf8_mac1_1tbl(a3, _mm_xor_si128(sum0, sum1), tbl_base, twk[8], mask_0f);
}

CHEETAH_NOINLINE_NOVEC void scale_gf32_tail(uint8_t* const d[4],
                                            const uint8_t* const s[4],
                                            uint32_t c,
                                            size_t i,
                                            size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t v = local_gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]);
        const uint32_t r = gf32_mul_lut(v, c);
        d[0][i] = static_cast<uint8_t>(r & 0xFFu);
        d[1][i] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
        d[2][i] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
        d[3][i] = static_cast<uint8_t>(r >> 24u);
    }
}

CHEETAH_NOINLINE_NOVEC void mul_add_gf32_tail(uint8_t* const d[4],
                                              const uint8_t* const s[4],
                                              uint32_t c,
                                              size_t i,
                                              size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t v = local_gf32_pack4(s[0][i], s[1][i], s[2][i], s[3][i]);
        const uint32_t r = gf32_mul_lut(v, c);
        d[0][i] = static_cast<uint8_t>(d[0][i] ^ static_cast<uint8_t>(r & 0xFFu));
        d[1][i] = static_cast<uint8_t>(d[1][i] ^ static_cast<uint8_t>((r >> 8u) & 0xFFu));
        d[2][i] = static_cast<uint8_t>(d[2][i] ^ static_cast<uint8_t>((r >> 16u) & 0xFFu));
        d[3][i] = static_cast<uint8_t>(d[3][i] ^ static_cast<uint8_t>(r >> 24u));
    }
}

CHEETAH_NOINLINE void avx128_scale_gf32_general(uint8_t* const d[4],
                                                const uint8_t* const s[4],
                                                const LocalTw32* tw,
                                                uint32_t c,
                                                size_t nbytes) noexcept {
    uint8_t* d0 = d[0];
    uint8_t* d1 = d[1];
    uint8_t* d2 = d[2];
    uint8_t* d3 = d[3];
    const uint8_t* s0p = s[0];
    const uint8_t* s1p = s[1];
    const uint8_t* s2p = s[2];
    const uint8_t* s3p = s[3];
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        AVX128_PIN_PTR(twk);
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
        scale_gf32_tail(d, s, c, i, nbytes);
    }
}

void avx128_scale_gf32(uint8_t* const d[4],
                       const uint8_t* const s[4],
                       uint32_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) avx128_zero_buf(d[q], nbytes);
        return;
    }
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            safe_copy(d[q], s[q], nbytes);
        }
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) avx128_scale_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        avx128_scale_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        avx128_scale_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    avx128_scale_gf32_general(d, s, &tw, c, nbytes);
}

void avx128_scale_gf32_slab(const PlaneSlab& d,
                            size_t od,
                            const ConstPlaneSlab& s,
                            size_t os,
                            uint32_t c,
                            size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) avx128_zero_buf(d.p[q] + od, nbytes);
        return;
    }
    uint8_t* dp[4];
    dp[0] = d.p[0] + od;
    dp[1] = d.p[1] + od;
    dp[2] = d.p[2] + od;
    dp[3] = d.p[3] + od;
    const uint8_t* sp[4];
    sp[0] = s.p[0] + os;
    sp[1] = s.p[1] + os;
    sp[2] = s.p[2] + os;
    sp[3] = s.p[3] + os;
    avx128_scale_gf32(dp, sp, c, nbytes);
}

CHEETAH_NOINLINE void avx128_mul_add_gf32_general(uint8_t* const d[4],
                                                  const uint8_t* const s[4],
                                                  const LocalTw32* tw,
                                                  uint32_t c,
                                                  size_t nbytes) noexcept {
    uint8_t* d0 = d[0];
    uint8_t* d1 = d[1];
    uint8_t* d2 = d[2];
    uint8_t* d3 = d[3];
    const uint8_t* s0p = s[0];
    const uint8_t* s1p = s[1];
    const uint8_t* s2p = s[2];
    const uint8_t* s3p = s[3];
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        AVX128_PIN_PTR(twk);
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
        mul_add_gf32_tail(d, s, c, i, nbytes);
    }
}

void avx128_mul_add_gf32(uint8_t* const d[4],
                         const uint8_t* const s[4],
                         uint32_t c,
                         size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) avx128_xor_buf(d[q], s[q], nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) avx128_mul_add_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        avx128_mul_add_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        avx128_mul_add_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    avx128_mul_add_gf32_general(d, s, &tw, c, nbytes);
}

void avx128_mul_add_gf32_slab(const PlaneSlab& d,
                              size_t od,
                              const ConstPlaneSlab& s,
                              size_t os,
                              uint32_t c,
                              size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    uint8_t* dp[4];
    dp[0] = d.p[0] + od;
    dp[1] = d.p[1] + od;
    dp[2] = d.p[2] + od;
    dp[3] = d.p[3] + od;
    const uint8_t* sp[4];
    sp[0] = s.p[0] + os;
    sp[1] = s.p[1] + os;
    sp[2] = s.p[2] + os;
    sp[3] = s.p[3] + os;
    avx128_mul_add_gf32(dp, sp, c, nbytes);
}

// ============================================================================
// 2. Standalone Radix-2 LCH Butterflies & Out-of-Place / Pruned Helpers
// ============================================================================

CHEETAH_NOINLINE void avx128_bfly_r2_fwd_gf8(uint8_t* CHEETAH_RESTRICT x,
                                             uint8_t* CHEETAH_RESTRICT y,
                                             uint8_t w,
                                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        avx128_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16u));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16u), _mm_xor_si128(a1, b1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16u), a1);
        }
        for (; nbytes - i >= 16u; i += 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), a0);
        }
        AVX128_NO_VEC_LOOP
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            x[i] = static_cast<uint8_t>(a ^ y[i]);
            y[i] = a;
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m128i lo_tbl = load_16b_aligned(np.lo);
    const __m128i hi_tbl = load_16b_aligned(np.hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16u));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16u));
        const __m128i nx0 = _mm_xor_si128(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
        const __m128i nx1 = _mm_xor_si128(a1, gf8_mul_vec(b1, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(nx0, b0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16u), nx1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16u), _mm_xor_si128(nx1, b1));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
        const __m128i nx0 = _mm_xor_si128(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(nx0, b0));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t a = x[i];
        const uint8_t b = y[i];
        const uint8_t nx = static_cast<uint8_t>(a ^ np.lo[b & 0x0Fu] ^ np.hi[b >> 4u]);
        x[i] = nx;
        y[i] = static_cast<uint8_t>(nx ^ b);
    }
}

CHEETAH_NOINLINE void avx128_bfly_r2_inv_gf8(uint8_t* CHEETAH_RESTRICT x,
                                             uint8_t* CHEETAH_RESTRICT y,
                                             uint8_t w,
                                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        avx128_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16u));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), b0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16u), b1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16u), _mm_xor_si128(a1, b1));
        }
        for (; nbytes - i >= 16u; i += 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), b0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(a0, b0));
        }
        AVX128_NO_VEC_LOOP
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            x[i] = b;
            y[i] = static_cast<uint8_t>(a ^ b);
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m128i lo_tbl = load_16b_aligned(np.lo);
    const __m128i hi_tbl = load_16b_aligned(np.hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16u));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i + 16u));
        const __m128i ny0 = _mm_xor_si128(a0, b0);
        const __m128i ny1 = _mm_xor_si128(a1, b1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), ny0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i),
                         _mm_xor_si128(a0, gf8_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16u), ny1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16u),
                         _mm_xor_si128(a1, gf8_mul_vec(ny1, lo_tbl, hi_tbl, mask_0f)));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
        const __m128i ny0 = _mm_xor_si128(a0, b0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), ny0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i),
                         _mm_xor_si128(a0, gf8_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t a = x[i];
        const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
        y[i] = ny;
        x[i] = static_cast<uint8_t>(a ^ np.lo[ny & 0x0Fu] ^ np.hi[ny >> 4u]);
    }
}

CHEETAH_NOINLINE void avx128_r2_lo_only_oop_gf8(uint8_t* dst,
                                                const uint8_t* lo,
                                                const uint8_t* hi,
                                                uint8_t w,
                                                size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        safe_copy(dst, lo, nbytes);
        return;
    }
    if (w == 1u) {
        if (dst == lo) avx128_xor_buf(dst, hi, nbytes);
        else avx128_xor3_buf(dst, lo, hi, nbytes);
        return;
    }
    if (dst == lo) {
        avx128_mul_add_gf8(dst, hi, w, nbytes);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m128i lo_tbl = load_16b_aligned(np.lo);
    const __m128i hi_tbl = load_16b_aligned(np.hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i + 16u));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i + 16u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_xor_si128(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u),
                         _mm_xor_si128(a1, gf8_mul_vec(b1, lo_tbl, hi_tbl, mask_0f)));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_xor_si128(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f)));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t b = hi[i];
        dst[i] = static_cast<uint8_t>(lo[i] ^ np.lo[b & 0x0Fu] ^ np.hi[b >> 4u]);
    }
}

CHEETAH_NOINLINE void avx128_bfly_r2_fwd_oop_gf8(uint8_t* dx,
                                                 uint8_t* dy,
                                                 const uint8_t* sx,
                                                 const uint8_t* sy,
                                                 uint8_t w,
                                                 size_t nbytes) noexcept {
    if (dx == sx && dy == sy) {
        avx128_bfly_r2_fwd_gf8(dx, dy, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
    if (w == 0u) {
        safe_copy(dx, sx, nbytes);
        avx128_xor3_buf(dy, sx, sy, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i + 16u));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i + 16u));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i + 16u), _mm_xor_si128(a1, b1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i + 16u), a1);
        }
        for (; nbytes - i >= 16u; i += 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i), a0);
        }
        AVX128_NO_VEC_LOOP
        for (; i < nbytes; ++i) {
            const uint8_t a = sx[i];
            dx[i] = static_cast<uint8_t>(a ^ sy[i]);
            dy[i] = a;
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m128i lo_tbl = load_16b_aligned(np.lo);
    const __m128i hi_tbl = load_16b_aligned(np.hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i + 16u));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i + 16u));
        const __m128i nx0 = _mm_xor_si128(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
        const __m128i nx1 = _mm_xor_si128(a1, gf8_mul_vec(b1, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i), _mm_xor_si128(nx0, b0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i + 16u), nx1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i + 16u), _mm_xor_si128(nx1, b1));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i));
        const __m128i nx0 = _mm_xor_si128(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i), _mm_xor_si128(nx0, b0));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t a = sx[i];
        const uint8_t b = sy[i];
        const uint8_t nx = static_cast<uint8_t>(a ^ np.lo[b & 0x0Fu] ^ np.hi[b >> 4u]);
        dx[i] = nx;
        dy[i] = static_cast<uint8_t>(nx ^ b);
    }
}

// 1-pass inverse butterfly when input y == 0: y' = x, x' = (w ^ 1) * x.
CHEETAH_NOINLINE void avx128_r2_inv_zero_hi_gf8(uint8_t* x,
                                                uint8_t* y,
                                                uint8_t w,
                                                size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        safe_copy(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        safe_copy(y, x, nbytes);
        avx128_zero_buf(x, nbytes);
        return;
    }
    const uint8_t c = static_cast<uint8_t>(w ^ 1u);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i lo_tbl = load_16b_aligned(tbl_base[c].lo);
    const __m128i hi_tbl = load_16b_aligned(tbl_base[c].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 16u));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), vx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i + 16u), vx1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), gf8_mul_vec(vx0, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i + 16u),
                         gf8_mul_vec(vx1, lo_tbl, hi_tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), vx);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), gf8_mul_vec(vx, lo_tbl, hi_tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[c];
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t vx = x[i];
        y[i] = vx;
        x[i] = static_cast<uint8_t>(e.lo[vx & 0x0Fu] ^ e.hi[vx >> 4u]);
    }
}

// --- GF(2^16) Radix-2 Butterflies ---

CHEETAH_NOINLINE_NOVEC void bfly_r2_fwd_gf16_tail(uint8_t* x0,
                                                  uint8_t* x1,
                                                  uint8_t* y0,
                                                  uint8_t* y1,
                                                  LocalTw16 tw,
                                                  size_t i,
                                                  size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t a0 = x0[i];
        const uint8_t a1 = x1[i];
        const uint8_t b0 = y0[i];
        const uint8_t b1 = y1[i];
        const uint8_t p0 = gf8_mul_lut(tw.k0, b0);
        const uint8_t p1 = gf8_mul_lut(tw.k1, b1);
        const uint8_t p2 = gf8_mul_lut(tw.k2, static_cast<uint8_t>(b0 ^ b1));
        const uint8_t nx0 = static_cast<uint8_t>(a0 ^ p0 ^ p1);
        const uint8_t nx1 = static_cast<uint8_t>(a1 ^ p0 ^ p2);
        x0[i] = nx0;
        x1[i] = nx1;
        y0[i] = static_cast<uint8_t>(nx0 ^ b0);
        y1[i] = static_cast<uint8_t>(nx1 ^ b1);
    }
}

CHEETAH_NOINLINE_NOVEC void bfly_r2_inv_gf16_tail(uint8_t* x0,
                                                  uint8_t* x1,
                                                  uint8_t* y0,
                                                  uint8_t* y1,
                                                  LocalTw16 tw,
                                                  size_t i,
                                                  size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t a0 = x0[i];
        const uint8_t a1 = x1[i];
        const uint8_t ny0 = static_cast<uint8_t>(a0 ^ y0[i]);
        const uint8_t ny1 = static_cast<uint8_t>(a1 ^ y1[i]);
        y0[i] = ny0;
        y1[i] = ny1;
        const uint8_t p0 = gf8_mul_lut(tw.k0, ny0);
        const uint8_t p1 = gf8_mul_lut(tw.k1, ny1);
        const uint8_t p2 = gf8_mul_lut(tw.k2, static_cast<uint8_t>(ny0 ^ ny1));
        x0[i] = static_cast<uint8_t>(a0 ^ p0 ^ p1);
        x1[i] = static_cast<uint8_t>(a1 ^ p0 ^ p2);
    }
}

CHEETAH_NOINLINE void avx128_bfly_r2_fwd_gf16_general(uint8_t* CHEETAH_RESTRICT x0,
                                                      uint8_t* CHEETAH_RESTRICT x1,
                                                      uint8_t* CHEETAH_RESTRICT y0,
                                                      uint8_t* CHEETAH_RESTRICT y1,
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
        const __m128i vy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + i));
        const __m128i lo_a = _mm_and_si128(vy0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(vy0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a), _mm_shuffle_epi8(hi0, hi_a));
        const __m128i vy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + i));
        const __m128i lo_b = _mm_and_si128(vy1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(vy1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i));
        const __m128i nx0 = _mm_xor_si128(vx0, _mm_xor_si128(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0 + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0 + i), _mm_xor_si128(nx0, vy0));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s), _mm_shuffle_epi8(hi2, hi_s));
        const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i));
        const __m128i nx1 = _mm_xor_si128(vx1, _mm_xor_si128(p0, p2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1 + i), nx1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1 + i), _mm_xor_si128(nx1, vy1));
    }
    if (i < nbytes) {
        bfly_r2_fwd_gf16_tail(x0, x1, y0, y1, tw, i, nbytes);
    }
}

CHEETAH_NOINLINE void avx128_bfly_r2_inv_gf16_general(uint8_t* CHEETAH_RESTRICT x0,
                                                      uint8_t* CHEETAH_RESTRICT x1,
                                                      uint8_t* CHEETAH_RESTRICT y0,
                                                      uint8_t* CHEETAH_RESTRICT y1,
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
        const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i));
        const __m128i ny0 =
            _mm_xor_si128(vx0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0 + i), ny0);
        const __m128i lo_a = _mm_and_si128(ny0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(ny0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a), _mm_shuffle_epi8(hi0, hi_a));
        const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i));
        const __m128i ny1 =
            _mm_xor_si128(vx1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1 + i), ny1);
        const __m128i lo_b = _mm_and_si128(ny1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(ny1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0 + i),
                         _mm_xor_si128(vx0, _mm_xor_si128(p0, p1)));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s), _mm_shuffle_epi8(hi2, hi_s));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1 + i),
                         _mm_xor_si128(vx1, _mm_xor_si128(p0, p2)));
    }
    if (i < nbytes) {
        bfly_r2_inv_gf16_tail(x0, x1, y0, y1, tw, i, nbytes);
    }
}

void avx128_bfly_r2_fwd_gf16(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx128_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        avx128_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        return;
    }
    avx128_bfly_r2_fwd_gf16_general(x0, x1, y0, y1, make_local_tw16(w), nbytes);
}

void avx128_bfly_r2_inv_gf16(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx128_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        avx128_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        return;
    }
    avx128_bfly_r2_inv_gf16_general(x0, x1, y0, y1, make_local_tw16(w), nbytes);
}

CHEETAH_NOINLINE void avx128_r2_lo_only_oop_gf16(uint8_t* d0,
                                                 uint8_t* d1,
                                                 const uint8_t* lo0,
                                                 const uint8_t* lo1,
                                                 const uint8_t* hi0,
                                                 const uint8_t* hi1,
                                                 uint16_t w,
                                                 size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx128_r2_lo_only_oop_gf8(d0, lo0, hi0, w8, nbytes);
        avx128_r2_lo_only_oop_gf8(d1, lo1, hi1, w8, nbytes);
        return;
    }
    if (d0 == lo0 && d1 == lo1) {
        avx128_mul_add_gf16(d0, d1, hi0, hi1, w, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(w);
    const __m128i tbl_lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m128i tbl_hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m128i tbl_lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m128i tbl_hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m128i tbl_lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m128i tbl_hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi0 + i));
        const __m128i lo_a = _mm_and_si128(b0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(b0, 4), mask_0f);
        const __m128i p0 =
            _mm_xor_si128(_mm_shuffle_epi8(tbl_lo0, lo_a), _mm_shuffle_epi8(tbl_hi0, hi_a));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi1 + i));
        const __m128i lo_b = _mm_and_si128(b1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(tbl_lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(b1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(tbl_hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo0 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i),
                         _mm_xor_si128(a0, _mm_xor_si128(p0, p1)));
        const __m128i p2 =
            _mm_xor_si128(_mm_shuffle_epi8(tbl_lo2, lo_s), _mm_shuffle_epi8(tbl_hi2, hi_s));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo1 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i),
                         _mm_xor_si128(a1, _mm_xor_si128(p0, p2)));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t b0 = hi0[i];
        const uint8_t b1 = hi1[i];
        const uint8_t p0 = gf8_mul_lut(tw.k0, b0);
        const uint8_t p1 = gf8_mul_lut(tw.k1, b1);
        const uint8_t p2 = gf8_mul_lut(tw.k2, static_cast<uint8_t>(b0 ^ b1));
        d0[i] = static_cast<uint8_t>(lo0[i] ^ p0 ^ p1);
        d1[i] = static_cast<uint8_t>(lo1[i] ^ p0 ^ p2);
    }
}

CHEETAH_NOINLINE void avx128_bfly_r2_fwd_oop_gf16(uint8_t* dx0,
                                                  uint8_t* dx1,
                                                  uint8_t* dy0,
                                                  uint8_t* dy1,
                                                  const uint8_t* sx0,
                                                  const uint8_t* sx1,
                                                  const uint8_t* sy0,
                                                  const uint8_t* sy1,
                                                  uint16_t w,
                                                  size_t nbytes) noexcept {
    if (dx0 == sx0 && dx1 == sx1 && dy0 == sy0 && dy1 == sy1) {
        avx128_bfly_r2_fwd_gf16(dx0, dx1, dy0, dy1, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx128_bfly_r2_fwd_oop_gf8(dx0, dy0, sx0, sy0, w8, nbytes);
        avx128_bfly_r2_fwd_oop_gf8(dx1, dy1, sx1, sy1, w8, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(w);
    const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i vy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy0 + i));
        const __m128i lo_a = _mm_and_si128(vy0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(vy0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a), _mm_shuffle_epi8(hi0, hi_a));
        const __m128i vy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy1 + i));
        const __m128i lo_b = _mm_and_si128(vy1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(vy1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx0 + i));
        const __m128i nx0 = _mm_xor_si128(vx0, _mm_xor_si128(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx0 + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy0 + i), _mm_xor_si128(nx0, vy0));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s), _mm_shuffle_epi8(hi2, hi_s));
        const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx1 + i));
        const __m128i nx1 = _mm_xor_si128(vx1, _mm_xor_si128(p0, p2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx1 + i), nx1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy1 + i), _mm_xor_si128(nx1, vy1));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t b0 = sy0[i];
        const uint8_t b1 = sy1[i];
        const uint8_t p0 = gf8_mul_lut(tw.k0, b0);
        const uint8_t p1 = gf8_mul_lut(tw.k1, b1);
        const uint8_t p2 = gf8_mul_lut(tw.k2, static_cast<uint8_t>(b0 ^ b1));
        const uint8_t nx0 = static_cast<uint8_t>(sx0[i] ^ p0 ^ p1);
        const uint8_t nx1 = static_cast<uint8_t>(sx1[i] ^ p0 ^ p2);
        dx0[i] = nx0;
        dx1[i] = nx1;
        dy0[i] = static_cast<uint8_t>(nx0 ^ b0);
        dy1[i] = static_cast<uint8_t>(nx1 ^ b1);
    }
}

// 1-pass inverse butterfly when input y == 0: y' = x, x' = (w ^ 1) * x.
CHEETAH_NOINLINE void avx128_r2_inv_zero_hi_gf16(uint8_t* x0,
                                                 uint8_t* x1,
                                                 uint8_t* y0,
                                                 uint8_t* y1,
                                                 uint16_t w,
                                                 size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (local_gf16_hi(w) == 0u) {
        const uint8_t w8 = local_gf16_lo(w);
        avx128_r2_inv_zero_hi_gf8(x0, y0, w8, nbytes);
        avx128_r2_inv_zero_hi_gf8(x1, y1, w8, nbytes);
        return;
    }
    const uint16_t c = static_cast<uint16_t>(w ^ 1u);
    const LocalTw16 tw = make_local_tw16(c);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m128i lo0 = load_16b_aligned(tbl_base[tw.k0].lo);
    const __m128i hi0 = load_16b_aligned(tbl_base[tw.k0].hi);
    const __m128i lo1 = load_16b_aligned(tbl_base[tw.k1].lo);
    const __m128i hi1 = load_16b_aligned(tbl_base[tw.k1].hi);
    const __m128i lo2 = load_16b_aligned(tbl_base[tw.k2].lo);
    const __m128i hi2 = load_16b_aligned(tbl_base[tw.k2].hi);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1 + i), a1);
        const __m128i p0 = gf8_mul_vec(a0, lo0, hi0, mask_0f);
        const __m128i r0 = gf8_mul_xor_vec(p0, a1, lo1, hi1, mask_0f);
        const __m128i r1 = gf8_mul_xor_vec(p0, _mm_xor_si128(a0, a1), lo2, hi2, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0 + i), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1 + i), r1);
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t a0 = x0[i];
        const uint8_t a1 = x1[i];
        y0[i] = a0;
        y1[i] = a1;
        const uint16_t p = gf16_mul_lut(local_gf16_pack(a0, a1), c);
        x0[i] = local_gf16_lo(p);
        x1[i] = local_gf16_hi(p);
    }
}

// --- GF(2^32) Radix-2 Butterflies (Interleaved Stores + 1-Table MAC -> 0 XMM Spills!) ---

CHEETAH_NOINLINE void avx128_bfly_r2_fwd_gf32_general(uint8_t* const x[4],
                                                      uint8_t* const y[4],
                                                      const LocalTw32* tw,
                                                      uint32_t w,
                                                      size_t nbytes) noexcept {
    uint8_t* x0p = x[0];
    uint8_t* x1p = x[1];
    uint8_t* x2p = x[2];
    uint8_t* x3p = x[3];
    uint8_t* y0p = y[0];
    uint8_t* y1p = y[1];
    uint8_t* y2p = y[2];
    uint8_t* y3p = y[3];
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        AVX128_PIN_PTR(twk);
        __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0p + i));
        __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1p + i));
        __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y2p + i));
        __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y3p + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0p + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1p + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x2p + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x3p + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, y0, y1, y2, y3, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0p + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0p + i), _mm_xor_si128(a0, y0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1p + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1p + i), _mm_xor_si128(a1, y1));
        y0 = _mm_xor_si128(y0, y2);
        y1 = _mm_xor_si128(y1, y3);
        gf32_mac_hi_m2(a2, a3, y0, y1, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x2p + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y2p + i), _mm_xor_si128(a2, y2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x3p + i), a3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y3p + i), _mm_xor_si128(a3, y3));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t xv = local_gf32_pack4(x0p[i], x1p[i], x2p[i], x3p[i]);
        const uint32_t yv = local_gf32_pack4(y0p[i], y1p[i], y2p[i], y3p[i]);
        const uint32_t nx = xv ^ gf32_mul_lut(yv, w);
        const uint32_t ny = nx ^ yv;
        x0p[i] = static_cast<uint8_t>(nx & 0xFFu);
        x1p[i] = static_cast<uint8_t>((nx >> 8u) & 0xFFu);
        x2p[i] = static_cast<uint8_t>((nx >> 16u) & 0xFFu);
        x3p[i] = static_cast<uint8_t>(nx >> 24u);
        y0p[i] = static_cast<uint8_t>(ny & 0xFFu);
        y1p[i] = static_cast<uint8_t>((ny >> 8u) & 0xFFu);
        y2p[i] = static_cast<uint8_t>((ny >> 16u) & 0xFFu);
        y3p[i] = static_cast<uint8_t>(ny >> 24u);
    }
}

CHEETAH_NOINLINE void avx128_bfly_r2_inv_gf32_general(uint8_t* const x[4],
                                                      uint8_t* const y[4],
                                                      const LocalTw32* tw,
                                                      uint32_t w,
                                                      size_t nbytes) noexcept {
    uint8_t* x0p = x[0];
    uint8_t* x1p = x[1];
    uint8_t* x2p = x[2];
    uint8_t* x3p = x[3];
    uint8_t* y0p = y[0];
    uint8_t* y1p = y[1];
    uint8_t* y2p = y[2];
    uint8_t* y3p = y[3];
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        AVX128_PIN_PTR(twk);
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0p + i));
        __m128i ny0 =
            _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0p + i), ny0);

        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1p + i));
        __m128i ny1 =
            _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1p + i), ny1);

        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x2p + i));
        __m128i ny2 =
            _mm_xor_si128(a2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y2p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y2p + i), ny2);

        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x3p + i));
        __m128i ny3 =
            _mm_xor_si128(a3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y3p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y3p + i), ny3);

        AVX128_PIN_XMM(ny0);
        AVX128_PIN_XMM(ny1);
        AVX128_PIN_XMM(ny2);
        AVX128_PIN_XMM(ny3);
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, ny0, ny1, ny2, ny3, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0p + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1p + i), a1);
        ny0 = _mm_xor_si128(ny0, ny2);
        ny1 = _mm_xor_si128(ny1, ny3);
        gf32_mac_hi_m2(a2, a3, ny0, ny1, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x2p + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x3p + i), a3);
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t xv = local_gf32_pack4(x0p[i], x1p[i], x2p[i], x3p[i]);
        const uint32_t ny = xv ^ local_gf32_pack4(y0p[i], y1p[i], y2p[i], y3p[i]);
        const uint32_t nx = xv ^ gf32_mul_lut(ny, w);
        x0p[i] = static_cast<uint8_t>(nx & 0xFFu);
        x1p[i] = static_cast<uint8_t>((nx >> 8u) & 0xFFu);
        x2p[i] = static_cast<uint8_t>((nx >> 16u) & 0xFFu);
        x3p[i] = static_cast<uint8_t>(nx >> 24u);
        y0p[i] = static_cast<uint8_t>(ny & 0xFFu);
        y1p[i] = static_cast<uint8_t>((ny >> 8u) & 0xFFu);
        y2p[i] = static_cast<uint8_t>((ny >> 16u) & 0xFFu);
        y3p[i] = static_cast<uint8_t>(ny >> 24u);
    }
}

void avx128_bfly_r2_fwd_gf32(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx128_bfly_r2_fwd_gf8(x[q], y[q], w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx128_bfly_r2_fwd_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        avx128_bfly_r2_fwd_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx128_bfly_r2_fwd_gf32_general(x, y, &tw, w, nbytes);
}

void avx128_bfly_r2_inv_gf32(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx128_bfly_r2_inv_gf8(x[q], y[q], w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx128_bfly_r2_inv_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        avx128_bfly_r2_inv_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx128_bfly_r2_inv_gf32_general(x, y, &tw, w, nbytes);
}

void avx128_bfly_r2_fwd_gf32_slab(const PlaneSlab& x,
                                  size_t ox,
                                  const PlaneSlab& y,
                                  size_t oy,
                                  uint32_t w,
                                  size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    uint8_t* xp[4];
    xp[0] = x.p[0] + ox;
    xp[1] = x.p[1] + ox;
    xp[2] = x.p[2] + ox;
    xp[3] = x.p[3] + ox;
    uint8_t* yp[4];
    yp[0] = y.p[0] + oy;
    yp[1] = y.p[1] + oy;
    yp[2] = y.p[2] + oy;
    yp[3] = y.p[3] + oy;
    avx128_bfly_r2_fwd_gf32(xp, yp, w, nbytes);
}

void avx128_bfly_r2_inv_gf32_slab(const PlaneSlab& x,
                                  size_t ox,
                                  const PlaneSlab& y,
                                  size_t oy,
                                  uint32_t w,
                                  size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    uint8_t* xp[4];
    xp[0] = x.p[0] + ox;
    xp[1] = x.p[1] + ox;
    xp[2] = x.p[2] + ox;
    xp[3] = x.p[3] + ox;
    uint8_t* yp[4];
    yp[0] = y.p[0] + oy;
    yp[1] = y.p[1] + oy;
    yp[2] = y.p[2] + oy;
    yp[3] = y.p[3] + oy;
    avx128_bfly_r2_inv_gf32(xp, yp, w, nbytes);
}

CHEETAH_NOINLINE void avx128_r2_lo_only_oop_gf32_general_slab(const PlaneSlab& d,
                                                              size_t od,
                                                              const ConstPlaneSlab& src,
                                                              size_t olo,
                                                              size_t ohi,
                                                              const LocalTw32* tw,
                                                              uint32_t w,
                                                              size_t nbytes) noexcept {
    uint8_t* d0p = d.p[0] + od;
    uint8_t* d1p = d.p[1] + od;
    uint8_t* d2p = d.p[2] + od;
    uint8_t* d3p = d.p[3] + od;
    const uint8_t* l0p = src.p[0] + olo;
    const uint8_t* l1p = src.p[1] + olo;
    const uint8_t* l2p = src.p[2] + olo;
    const uint8_t* l3p = src.p[3] + olo;
    const uint8_t* h0p = src.p[0] + ohi;
    const uint8_t* h1p = src.p[1] + ohi;
    const uint8_t* h2p = src.p[2] + ohi;
    const uint8_t* h3p = src.p[3] + ohi;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        AVX128_PIN_PTR(twk);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h0p + i));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h1p + i));
        __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h2p + i));
        __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h3p + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l0p + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l1p + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l2p + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l3p + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0p + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1p + i), a1);
        s0 = _mm_xor_si128(s0, s2);
        s1 = _mm_xor_si128(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2p + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3p + i), a3);
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t lv = local_gf32_pack4(l0p[i], l1p[i], l2p[i], l3p[i]);
        const uint32_t hv = local_gf32_pack4(h0p[i], h1p[i], h2p[i], h3p[i]);
        const uint32_t r = lv ^ gf32_mul_lut(hv, w);
        d0p[i] = static_cast<uint8_t>(r & 0xFFu);
        d1p[i] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
        d2p[i] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
        d3p[i] = static_cast<uint8_t>(r >> 24u);
    }
}

void avx128_r2_lo_only_oop_gf32_slab(const PlaneSlab& d,
                                     size_t od,
                                     const ConstPlaneSlab& src,
                                     size_t olo,
                                     size_t ohi,
                                     uint32_t w,
                                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx128_r2_lo_only_oop_gf8(d.p[q] + od, src.p[q] + olo, src.p[q] + ohi, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx128_r2_lo_only_oop_gf16(d.p[0] + od, d.p[1] + od, src.p[0] + olo, src.p[1] + olo,
                                   src.p[0] + ohi, src.p[1] + ohi, w16, nbytes);
        avx128_r2_lo_only_oop_gf16(d.p[2] + od, d.p[3] + od, src.p[2] + olo, src.p[3] + olo,
                                   src.p[2] + ohi, src.p[3] + ohi, w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx128_r2_lo_only_oop_gf32_general_slab(d, od, src, olo, ohi, &tw, w, nbytes);
}

CHEETAH_NOINLINE void avx128_bfly_r2_fwd_oop_gf32_general_slab(const PlaneSlab& dst,
                                                               size_t odx,
                                                               size_t ody,
                                                               const ConstPlaneSlab& src,
                                                               size_t osx,
                                                               size_t osy,
                                                               const LocalTw32* tw,
                                                               uint32_t w,
                                                               size_t nbytes) noexcept {
    uint8_t* dx0 = dst.p[0] + odx;
    uint8_t* dx1 = dst.p[1] + odx;
    uint8_t* dx2 = dst.p[2] + odx;
    uint8_t* dx3 = dst.p[3] + odx;
    uint8_t* dy0 = dst.p[0] + ody;
    uint8_t* dy1 = dst.p[1] + ody;
    uint8_t* dy2 = dst.p[2] + ody;
    uint8_t* dy3 = dst.p[3] + ody;
    const uint8_t* sx0 = src.p[0] + osx;
    const uint8_t* sx1 = src.p[1] + osx;
    const uint8_t* sx2 = src.p[2] + osx;
    const uint8_t* sx3 = src.p[3] + osx;
    const uint8_t* sy0 = src.p[0] + osy;
    const uint8_t* sy1 = src.p[1] + osy;
    const uint8_t* sy2 = src.p[2] + osy;
    const uint8_t* sy3 = src.p[3] + osy;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw->k;
        AVX128_PIN_PTR(twk);
        __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy0 + i));
        __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy1 + i));
        __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy2 + i));
        __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy3 + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx3 + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, y0, y1, y2, y3, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy0 + i), _mm_xor_si128(a0, y0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx1 + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy1 + i), _mm_xor_si128(a1, y1));
        y0 = _mm_xor_si128(y0, y2);
        y1 = _mm_xor_si128(y1, y3);
        gf32_mac_hi_m2(a2, a3, y0, y1, twk, tbl_base, mask_0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy2 + i), _mm_xor_si128(a2, y2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx3 + i), a3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy3 + i), _mm_xor_si128(a3, y3));
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t xv = local_gf32_pack4(sx0[i], sx1[i], sx2[i], sx3[i]);
        const uint32_t yv = local_gf32_pack4(sy0[i], sy1[i], sy2[i], sy3[i]);
        const uint32_t nx = xv ^ gf32_mul_lut(yv, w);
        const uint32_t ny = nx ^ yv;
        dx0[i] = static_cast<uint8_t>(nx & 0xFFu);
        dx1[i] = static_cast<uint8_t>((nx >> 8u) & 0xFFu);
        dx2[i] = static_cast<uint8_t>((nx >> 16u) & 0xFFu);
        dx3[i] = static_cast<uint8_t>(nx >> 24u);
        dy0[i] = static_cast<uint8_t>(ny & 0xFFu);
        dy1[i] = static_cast<uint8_t>((ny >> 8u) & 0xFFu);
        dy2[i] = static_cast<uint8_t>((ny >> 16u) & 0xFFu);
        dy3[i] = static_cast<uint8_t>(ny >> 24u);
    }
}

void avx128_bfly_r2_fwd_oop_gf32_slab(const PlaneSlab& dst,
                                      size_t odx,
                                      size_t ody,
                                      const ConstPlaneSlab& src,
                                      size_t osx,
                                      size_t osy,
                                      uint32_t w,
                                      size_t nbytes) noexcept {
    if (dst.p[0] + odx == src.p[0] + osx && dst.p[1] + odx == src.p[1] + osx &&
        dst.p[2] + odx == src.p[2] + osx && dst.p[3] + odx == src.p[3] + osx &&
        dst.p[0] + ody == src.p[0] + osy && dst.p[1] + ody == src.p[1] + osy &&
        dst.p[2] + ody == src.p[2] + osy && dst.p[3] + ody == src.p[3] + osy) {
        avx128_bfly_r2_fwd_gf32_slab(dst, odx, dst, ody, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx128_bfly_r2_fwd_oop_gf8(dst.p[q] + odx, dst.p[q] + ody, src.p[q] + osx,
                                       src.p[q] + osy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx128_bfly_r2_fwd_oop_gf16(dst.p[0] + odx, dst.p[1] + odx, dst.p[0] + ody, dst.p[1] + ody,
                                    src.p[0] + osx, src.p[1] + osx, src.p[0] + osy, src.p[1] + osy,
                                    w16, nbytes);
        avx128_bfly_r2_fwd_oop_gf16(dst.p[2] + odx, dst.p[3] + odx, dst.p[2] + ody, dst.p[3] + ody,
                                    src.p[2] + osx, src.p[3] + osx, src.p[2] + osy, src.p[3] + osy,
                                    w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx128_bfly_r2_fwd_oop_gf32_general_slab(dst, odx, ody, src, osx, osy, &tw, w, nbytes);
}

// 1-pass inverse butterfly when input y == 0: y' = x, x' = (w ^ 1) * x.
CHEETAH_NOINLINE void avx128_r2_inv_zero_hi_gf32_slab(const PlaneSlab& slab,
                                                      size_t ox,
                                                      size_t oy,
                                                      uint32_t w,
                                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx128_r2_inv_zero_hi_gf8(slab.p[q] + ox, slab.p[q] + oy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx128_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                   w16, nbytes);
        avx128_r2_inv_zero_hi_gf16(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy, slab.p[3] + oy,
                                   w16, nbytes);
        return;
    }
    const uint32_t c = w ^ 1u;
    const LocalTw32 tw = make_local_tw32(c);
    uint8_t* xp[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
    uint8_t* yp[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* twk = tw.k;
        AVX128_PIN_PTR(twk);
        __m128i c0 = _mm_setzero_si128();
        __m128i c1 = _mm_setzero_si128();
        __m128i c2 = _mm_setzero_si128();
        __m128i c3 = _mm_setzero_si128();
        {
            __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp[0] + i));
            __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp[1] + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(yp[0] + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(yp[1] + i), a1);
            AVX128_PIN_XMM(a0);
            AVX128_PIN_XMM(a1);
            AVX128_PIN_PTR(twk);
            gf8_mac4_1tbl(c0, c1, c2, c3, a0, tbl_base, twk[0], mask_0f);
            AVX128_PIN_PTR(twk);
            gf8_mac2_1tbl(c0, c2, a1, tbl_base, twk[1], mask_0f);
            AVX128_PIN_PTR(twk);
            gf8_mac2_1tbl(c1, c3, _mm_xor_si128(a0, a1), tbl_base, twk[2], mask_0f);
        }
        {
            __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp[2] + i));
            __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xp[3] + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(yp[2] + i), a2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(yp[3] + i), a3);
            AVX128_PIN_XMM(a2);
            AVX128_PIN_XMM(a3);
            AVX128_PIN_PTR(twk);
            gf8_mac2_1tbl(c0, c1, a2, tbl_base, twk[3], mask_0f);
            AVX128_PIN_PTR(twk);
            gf8_mac1_1tbl(c0, a3, tbl_base, twk[4], mask_0f);
            AVX128_PIN_PTR(twk);
            gf8_mac1_1tbl(c1, _mm_xor_si128(a2, a3), tbl_base, twk[5], mask_0f);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xp[0] + i), c0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xp[1] + i), c1);
        {
            __m128i s0 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(yp[0] + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(yp[2] + i)));
            __m128i s1 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(yp[1] + i)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(yp[3] + i)));
            AVX128_PIN_XMM(s0);
            AVX128_PIN_XMM(s1);
            gf32_mac_hi_m2(c2, c3, s0, s1, twk, tbl_base, mask_0f);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xp[2] + i), c2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(xp[3] + i), c3);
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t a0 = xp[0][i];
        const uint8_t a1 = xp[1][i];
        const uint8_t a2 = xp[2][i];
        const uint8_t a3 = xp[3][i];
        yp[0][i] = a0;
        yp[1][i] = a1;
        yp[2][i] = a2;
        yp[3][i] = a3;
        const uint32_t out = gf32_mul_lut(local_gf32_pack4(a0, a1, a2, a3), c);
        xp[0][i] = static_cast<uint8_t>(out & 0xFFu);
        xp[1][i] = static_cast<uint8_t>((out >> 8u) & 0xFFu);
        xp[2][i] = static_cast<uint8_t>((out >> 16u) & 0xFFu);
        xp[3][i] = static_cast<uint8_t>(out >> 24u);
    }
}

// ============================================================================
// 3. Zero-Spill Fused GF(2^8) Radix-8 / Radix-4 & PhiLCH16 Fused Radix-4
// ============================================================================

// --- GF(2^8) Fused Radix-4 (4 data + 1 mask + 3 LUT pairs + 1 temp <= 12 XMMs) ---

CHEETAH_NOINLINE_NOVEC void gf8_r4_fwd_tail(uint8_t* p0,
                                            uint8_t* p1,
                                            uint8_t* p2,
                                            uint8_t* p3,
                                            size_t i,
                                            size_t nbytes,
                                            uint8_t tw02,
                                            uint8_t tw01,
                                            uint8_t tw23) noexcept {
    const NibblePair& np02 = kNibbleTbl.entry[tw02];
    const NibblePair& np01 = kNibbleTbl.entry[tw01];
    const NibblePair& np23 = kNibbleTbl.entry[tw23];
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint8_t a0 = p0[i];
        uint8_t a1 = p1[i];
        uint8_t a2 = p2[i];
        uint8_t a3 = p3[i];
        if (tw02 != 0u) {
            a0 = static_cast<uint8_t>(a0 ^ np02.lo[a2 & 0x0Fu] ^ np02.hi[a2 >> 4u]);
            a1 = static_cast<uint8_t>(a1 ^ np02.lo[a3 & 0x0Fu] ^ np02.hi[a3 >> 4u]);
        }
        a2 = static_cast<uint8_t>(a2 ^ a0);
        a3 = static_cast<uint8_t>(a3 ^ a1);
        if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ np01.lo[a1 & 0x0Fu] ^ np01.hi[a1 >> 4u]);
        a1 = static_cast<uint8_t>(a1 ^ a0);
        if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ np23.lo[a3 & 0x0Fu] ^ np23.hi[a3 >> 4u]);
        a3 = static_cast<uint8_t>(a3 ^ a2);
        p0[i] = a0;
        p1[i] = a1;
        p2[i] = a2;
        p3[i] = a3;
    }
}

CHEETAH_NOINLINE_NOVEC void gf8_r4_inv_tail(uint8_t* p0,
                                            uint8_t* p1,
                                            uint8_t* p2,
                                            uint8_t* p3,
                                            size_t i,
                                            size_t nbytes,
                                            uint8_t tw02,
                                            uint8_t tw01,
                                            uint8_t tw23) noexcept {
    const NibblePair& np02 = kNibbleTbl.entry[tw02];
    const NibblePair& np01 = kNibbleTbl.entry[tw01];
    const NibblePair& np23 = kNibbleTbl.entry[tw23];
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint8_t a0 = p0[i];
        uint8_t a1 = p1[i];
        uint8_t a2 = p2[i];
        uint8_t a3 = p3[i];
        a1 = static_cast<uint8_t>(a1 ^ a0);
        if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ np01.lo[a1 & 0x0Fu] ^ np01.hi[a1 >> 4u]);
        a3 = static_cast<uint8_t>(a3 ^ a2);
        if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ np23.lo[a3 & 0x0Fu] ^ np23.hi[a3 >> 4u]);
        a2 = static_cast<uint8_t>(a2 ^ a0);
        a3 = static_cast<uint8_t>(a3 ^ a1);
        if (tw02 != 0u) {
            a0 = static_cast<uint8_t>(a0 ^ np02.lo[a2 & 0x0Fu] ^ np02.hi[a2 >> 4u]);
            a1 = static_cast<uint8_t>(a1 ^ np02.lo[a3 & 0x0Fu] ^ np02.hi[a3 >> 4u]);
        }
        p0[i] = a0;
        p1[i] = a1;
        p2[i] = a2;
        p3[i] = a3;
    }
}

template <bool Z02, bool Z01>
CHEETAH_NOINLINE void avx128_gf8_r4_fwd_t(uint8_t* CHEETAH_RESTRICT p0,
                                          uint8_t* CHEETAH_RESTRICT p1,
                                          uint8_t* CHEETAH_RESTRICT p2,
                                          uint8_t* CHEETAH_RESTRICT p3,
                                          size_t nbytes,
                                          uint8_t tw02,
                                          uint8_t tw01,
                                          uint8_t tw23) noexcept {
    [[maybe_unused]] const __m128i lo02 =
        Z02 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw02].lo);
    [[maybe_unused]] const __m128i hi02 =
        Z02 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw02].hi);
    [[maybe_unused]] const __m128i lo01 =
        Z01 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw01].lo);
    [[maybe_unused]] const __m128i hi01 =
        Z01 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw01].hi);
    const __m128i lo23 = load_16b_aligned(kNibbleTbl.entry[tw23].lo);
    const __m128i hi23 = load_16b_aligned(kNibbleTbl.entry[tw23].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
        if constexpr (!Z02) {
            a0 = gf8_mul_xor_vec(a0, a2, lo02, hi02, mask_0f);
            a1 = gf8_mul_xor_vec(a1, a3, lo02, hi02, mask_0f);
        }
        a2 = _mm_xor_si128(a2, a0);
        a3 = _mm_xor_si128(a3, a1);
        if constexpr (!Z01) {
            a0 = gf8_mul_xor_vec(a0, a1, lo01, hi01, mask_0f);
        }
        a1 = _mm_xor_si128(a1, a0);
        a2 = gf8_mul_xor_vec(a2, a3, lo23, hi23, mask_0f);
        a3 = _mm_xor_si128(a3, a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
    }
    if (i < nbytes) {
        gf8_r4_fwd_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }
}

template <bool Z02, bool Z01>
CHEETAH_NOINLINE void avx128_gf8_r4_inv_t(uint8_t* CHEETAH_RESTRICT p0,
                                          uint8_t* CHEETAH_RESTRICT p1,
                                          uint8_t* CHEETAH_RESTRICT p2,
                                          uint8_t* CHEETAH_RESTRICT p3,
                                          size_t nbytes,
                                          uint8_t tw02,
                                          uint8_t tw01,
                                          uint8_t tw23) noexcept {
    [[maybe_unused]] const __m128i lo02 =
        Z02 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw02].lo);
    [[maybe_unused]] const __m128i hi02 =
        Z02 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw02].hi);
    [[maybe_unused]] const __m128i lo01 =
        Z01 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw01].lo);
    [[maybe_unused]] const __m128i hi01 =
        Z01 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw01].hi);
    const __m128i lo23 = load_16b_aligned(kNibbleTbl.entry[tw23].lo);
    const __m128i hi23 = load_16b_aligned(kNibbleTbl.entry[tw23].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
        a1 = _mm_xor_si128(a1, a0);
        if constexpr (!Z01) {
            a0 = gf8_mul_xor_vec(a0, a1, lo01, hi01, mask_0f);
        }
        a3 = _mm_xor_si128(a3, a2);
        a2 = gf8_mul_xor_vec(a2, a3, lo23, hi23, mask_0f);
        a2 = _mm_xor_si128(a2, a0);
        a3 = _mm_xor_si128(a3, a1);
        if constexpr (!Z02) {
            a0 = gf8_mul_xor_vec(a0, a2, lo02, hi02, mask_0f);
            a1 = gf8_mul_xor_vec(a1, a3, lo02, hi02, mask_0f);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
    }
    if (i < nbytes) {
        gf8_r4_inv_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }
}

inline void avx128_gf8_r4_fwd(uint8_t* p0,
                              uint8_t* p1,
                              uint8_t* p2,
                              uint8_t* p3,
                              size_t nbytes,
                              uint8_t tw02,
                              uint8_t tw01,
                              uint8_t tw23) noexcept {
    if (tw02 == 0u) {
        if (tw01 == 0u) avx128_gf8_r4_fwd_t<true, true>(p0, p1, p2, p3, nbytes, 0u, 0u, tw23);
        else avx128_gf8_r4_fwd_t<true, false>(p0, p1, p2, p3, nbytes, 0u, tw01, tw23);
    } else {
        if (tw01 == 0u) avx128_gf8_r4_fwd_t<false, true>(p0, p1, p2, p3, nbytes, tw02, 0u, tw23);
        else avx128_gf8_r4_fwd_t<false, false>(p0, p1, p2, p3, nbytes, tw02, tw01, tw23);
    }
}

inline void avx128_gf8_r4_inv(uint8_t* p0,
                              uint8_t* p1,
                              uint8_t* p2,
                              uint8_t* p3,
                              size_t nbytes,
                              uint8_t tw02,
                              uint8_t tw01,
                              uint8_t tw23) noexcept {
    if (tw02 == 0u) {
        if (tw01 == 0u) avx128_gf8_r4_inv_t<true, true>(p0, p1, p2, p3, nbytes, 0u, 0u, tw23);
        else avx128_gf8_r4_inv_t<true, false>(p0, p1, p2, p3, nbytes, 0u, tw01, tw23);
    } else {
        if (tw01 == 0u) avx128_gf8_r4_inv_t<false, true>(p0, p1, p2, p3, nbytes, tw02, 0u, tw23);
        else avx128_gf8_r4_inv_t<false, false>(p0, p1, p2, p3, nbytes, tw02, tw01, tw23);
    }
}

// --- GF(2^8) Fused Radix-8 (8 data + 1 mask + 1 LUT pair + 1 temp <= 12 XMMs, 0 spills!) ---

CHEETAH_NOINLINE_NOVEC void gf8_r8_fwd_tail(uint8_t* base,
                                            size_t row_step,
                                            const uint8_t* tw7,
                                            size_t i,
                                            size_t nbytes) noexcept {
    uint8_t* p[8];
    for (uint32_t k = 0u; k < 8u; ++k) p[k] = base + static_cast<size_t>(k) * row_step;
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint8_t d[8];
        for (uint32_t k = 0u; k < 8u; ++k) d[k] = p[k][i];
        if (tw7[0] != 0u) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                d[k] = static_cast<uint8_t>(d[k] ^ gf8_mul_lut(tw7[0], d[k + 4u]));
            }
        }
        for (uint32_t k = 0u; k < 4u; ++k) d[k + 4u] = static_cast<uint8_t>(d[k + 4u] ^ d[k]);
        if (tw7[1] != 0u) {
            d[0] = static_cast<uint8_t>(d[0] ^ gf8_mul_lut(tw7[1], d[2]));
            d[1] = static_cast<uint8_t>(d[1] ^ gf8_mul_lut(tw7[1], d[3]));
        }
        d[2] = static_cast<uint8_t>(d[2] ^ d[0]);
        d[3] = static_cast<uint8_t>(d[3] ^ d[1]);
        if (tw7[2] != 0u) {
            d[4] = static_cast<uint8_t>(d[4] ^ gf8_mul_lut(tw7[2], d[6]));
            d[5] = static_cast<uint8_t>(d[5] ^ gf8_mul_lut(tw7[2], d[7]));
        }
        d[6] = static_cast<uint8_t>(d[6] ^ d[4]);
        d[7] = static_cast<uint8_t>(d[7] ^ d[5]);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint8_t w = tw7[3u + k];
            if (w != 0u) {
                d[2u * k] = static_cast<uint8_t>(d[2u * k] ^ gf8_mul_lut(w, d[2u * k + 1u]));
            }
            d[2u * k + 1u] = static_cast<uint8_t>(d[2u * k + 1u] ^ d[2u * k]);
        }
        for (uint32_t k = 0u; k < 8u; ++k) p[k][i] = d[k];
    }
}

CHEETAH_NOINLINE_NOVEC void gf8_r8_inv_tail(uint8_t* base,
                                            size_t row_step,
                                            const uint8_t* tw7,
                                            size_t i,
                                            size_t nbytes) noexcept {
    uint8_t* p[8];
    for (uint32_t k = 0u; k < 8u; ++k) p[k] = base + static_cast<size_t>(k) * row_step;
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint8_t d[8];
        for (uint32_t k = 0u; k < 8u; ++k) d[k] = p[k][i];
        for (uint32_t k = 0u; k < 4u; ++k) {
            d[2u * k + 1u] = static_cast<uint8_t>(d[2u * k + 1u] ^ d[2u * k]);
            const uint8_t w = tw7[3u + k];
            if (w != 0u) {
                d[2u * k] = static_cast<uint8_t>(d[2u * k] ^ gf8_mul_lut(w, d[2u * k + 1u]));
            }
        }
        d[2] = static_cast<uint8_t>(d[2] ^ d[0]);
        d[3] = static_cast<uint8_t>(d[3] ^ d[1]);
        if (tw7[1] != 0u) {
            d[0] = static_cast<uint8_t>(d[0] ^ gf8_mul_lut(tw7[1], d[2]));
            d[1] = static_cast<uint8_t>(d[1] ^ gf8_mul_lut(tw7[1], d[3]));
        }
        d[6] = static_cast<uint8_t>(d[6] ^ d[4]);
        d[7] = static_cast<uint8_t>(d[7] ^ d[5]);
        if (tw7[2] != 0u) {
            d[4] = static_cast<uint8_t>(d[4] ^ gf8_mul_lut(tw7[2], d[6]));
            d[5] = static_cast<uint8_t>(d[5] ^ gf8_mul_lut(tw7[2], d[7]));
        }
        for (uint32_t k = 0u; k < 4u; ++k) d[k + 4u] = static_cast<uint8_t>(d[k + 4u] ^ d[k]);
        if (tw7[0] != 0u) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                d[k] = static_cast<uint8_t>(d[k] ^ gf8_mul_lut(tw7[0], d[k + 4u]));
            }
        }
        for (uint32_t k = 0u; k < 8u; ++k) p[k][i] = d[k];
    }
}

template <bool ZHi, bool ZMidLo0>
CHEETAH_NOINLINE void avx128_gf8_r8_fwd_t(uint8_t* CHEETAH_RESTRICT base,
                                          size_t row_step,
                                          const uint8_t* CHEETAH_RESTRICT tw7,
                                          size_t nbytes) noexcept {
    uint8_t* b0 = base;
    uint8_t* b4 = base + 4u * row_step;
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 16u; pos += 16u) {
        const uint8_t* tw = tw7;
        AVX128_PIN_PTR(tw);
        uint8_t* q0 = b0 + pos;
        uint8_t* q4 = b4 + pos;

        __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0));
        __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step1));
        __m128i d2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step2));
        __m128i d3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step3));
        __m128i d4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
        __m128i d5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step1));
        __m128i d6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step2));
        __m128i d7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step3));

        if constexpr (!ZHi) {
            const NibblePair* e0 = &tbl_base[tw[0]];
            AVX128_PIN_PTR(e0);
            const __m128i lo = load_16b_aligned(e0->lo);
            const __m128i hi = load_16b_aligned(e0->hi);
            d0 = gf8_mul_xor_vec(d0, d4, lo, hi, mask_0f);
            AVX128_PIN_XMM(d0);
            d1 = gf8_mul_xor_vec(d1, d5, lo, hi, mask_0f);
            AVX128_PIN_XMM(d1);
            d2 = gf8_mul_xor_vec(d2, d6, lo, hi, mask_0f);
            AVX128_PIN_XMM(d2);
            d3 = gf8_mul_xor_vec(d3, d7, lo, hi, mask_0f);
            AVX128_PIN_XMM(d3);
        }
        d4 = _mm_xor_si128(d4, d0);
        d5 = _mm_xor_si128(d5, d1);
        d6 = _mm_xor_si128(d6, d2);
        d7 = _mm_xor_si128(d7, d3);

        if constexpr (!ZMidLo0) {
            AVX128_PIN_PTR(tw);
            const NibblePair* e1 = &tbl_base[tw[1]];
            AVX128_PIN_PTR(e1);
            const __m128i lo = load_16b_aligned(e1->lo);
            const __m128i hi = load_16b_aligned(e1->hi);
            d0 = gf8_mul_xor_vec(d0, d2, lo, hi, mask_0f);
            AVX128_PIN_XMM(d0);
            d1 = gf8_mul_xor_vec(d1, d3, lo, hi, mask_0f);
            AVX128_PIN_XMM(d1);
        }
        d2 = _mm_xor_si128(d2, d0);
        d3 = _mm_xor_si128(d3, d1);

        if constexpr (!ZMidLo0) {
            AVX128_PIN_PTR(tw);
            const NibblePair* e3 = &tbl_base[tw[3]];
            AVX128_PIN_PTR(e3);
            const __m128i lo = load_16b_aligned(e3->lo);
            const __m128i hi = load_16b_aligned(e3->hi);
            d0 = gf8_mul_xor_vec(d0, d1, lo, hi, mask_0f);
        }
        d1 = _mm_xor_si128(d1, d0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), d0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), d1);

        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e4 = &tbl_base[tw[4]];
            AVX128_PIN_PTR(e4);
            const __m128i lo = load_16b_aligned(e4->lo);
            const __m128i hi = load_16b_aligned(e4->hi);
            d2 = gf8_mul_xor_vec(d2, d3, lo, hi, mask_0f);
        }
        d3 = _mm_xor_si128(d3, d2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), d2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), d3);

        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e2 = &tbl_base[tw[2]];
            AVX128_PIN_PTR(e2);
            const __m128i lo = load_16b_aligned(e2->lo);
            const __m128i hi = load_16b_aligned(e2->hi);
            d4 = gf8_mul_xor_vec(d4, d6, lo, hi, mask_0f);
            d5 = gf8_mul_xor_vec(d5, d7, lo, hi, mask_0f);
        }
        d6 = _mm_xor_si128(d6, d4);
        d7 = _mm_xor_si128(d7, d5);

        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e5 = &tbl_base[tw[5]];
            AVX128_PIN_PTR(e5);
            const __m128i lo = load_16b_aligned(e5->lo);
            const __m128i hi = load_16b_aligned(e5->hi);
            d4 = gf8_mul_xor_vec(d4, d5, lo, hi, mask_0f);
        }
        d5 = _mm_xor_si128(d5, d4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4), d4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step1), d5);

        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e6 = &tbl_base[tw[6]];
            AVX128_PIN_PTR(e6);
            const __m128i lo = load_16b_aligned(e6->lo);
            const __m128i hi = load_16b_aligned(e6->hi);
            d6 = gf8_mul_xor_vec(d6, d7, lo, hi, mask_0f);
        }
        d7 = _mm_xor_si128(d7, d6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step2), d6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step3), d7);
    }
    if (pos < nbytes) {
        gf8_r8_fwd_tail(base, row_step, tw7, pos, nbytes);
    }
}

template <bool ZHi, bool ZMidLo0>
CHEETAH_NOINLINE void avx128_gf8_r8_inv_t(uint8_t* CHEETAH_RESTRICT base,
                                          size_t row_step,
                                          const uint8_t* CHEETAH_RESTRICT tw7,
                                          size_t nbytes) noexcept {
    uint8_t* b0 = base;
    uint8_t* b4 = base + 4u * row_step;
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 16u; pos += 16u) {
        const uint8_t* tw = tw7;
        AVX128_PIN_PTR(tw);
        uint8_t* q0 = b0 + pos;
        uint8_t* q4 = b4 + pos;

        __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0));
        __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step1));
        d1 = _mm_xor_si128(d1, d0);
        if constexpr (!ZMidLo0) {
            const NibblePair* e3 = &tbl_base[tw[3]];
            AVX128_PIN_PTR(e3);
            const __m128i lo = load_16b_aligned(e3->lo);
            const __m128i hi = load_16b_aligned(e3->hi);
            d0 = gf8_mul_xor_vec(d0, d1, lo, hi, mask_0f);
        }

        __m128i d2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step2));
        __m128i d3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step3));
        d3 = _mm_xor_si128(d3, d2);
        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e4 = &tbl_base[tw[4]];
            AVX128_PIN_PTR(e4);
            const __m128i lo = load_16b_aligned(e4->lo);
            const __m128i hi = load_16b_aligned(e4->hi);
            d2 = gf8_mul_xor_vec(d2, d3, lo, hi, mask_0f);
        }

        d2 = _mm_xor_si128(d2, d0);
        d3 = _mm_xor_si128(d3, d1);
        if constexpr (!ZMidLo0) {
            AVX128_PIN_PTR(tw);
            const NibblePair* e1 = &tbl_base[tw[1]];
            AVX128_PIN_PTR(e1);
            const __m128i lo = load_16b_aligned(e1->lo);
            const __m128i hi = load_16b_aligned(e1->hi);
            d0 = gf8_mul_xor_vec(d0, d2, lo, hi, mask_0f);
            d1 = gf8_mul_xor_vec(d1, d3, lo, hi, mask_0f);
        }
        AVX128_PIN_XMM(d0);
        AVX128_PIN_XMM(d1);
        AVX128_PIN_XMM(d2);
        AVX128_PIN_XMM(d3);

        __m128i d4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
        __m128i d5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step1));
        d5 = _mm_xor_si128(d5, d4);
        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e5 = &tbl_base[tw[5]];
            AVX128_PIN_PTR(e5);
            const __m128i lo = load_16b_aligned(e5->lo);
            const __m128i hi = load_16b_aligned(e5->hi);
            d4 = gf8_mul_xor_vec(d4, d5, lo, hi, mask_0f);
        }

        __m128i d6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step2));
        __m128i d7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step3));
        d7 = _mm_xor_si128(d7, d6);
        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e6 = &tbl_base[tw[6]];
            AVX128_PIN_PTR(e6);
            const __m128i lo = load_16b_aligned(e6->lo);
            const __m128i hi = load_16b_aligned(e6->hi);
            d6 = gf8_mul_xor_vec(d6, d7, lo, hi, mask_0f);
        }

        d6 = _mm_xor_si128(d6, d4);
        d7 = _mm_xor_si128(d7, d5);
        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e2 = &tbl_base[tw[2]];
            AVX128_PIN_PTR(e2);
            const __m128i lo = load_16b_aligned(e2->lo);
            const __m128i hi = load_16b_aligned(e2->hi);
            d4 = gf8_mul_xor_vec(d4, d6, lo, hi, mask_0f);
            AVX128_PIN_XMM(d4);
            d5 = gf8_mul_xor_vec(d5, d7, lo, hi, mask_0f);
            AVX128_PIN_XMM(d5);
        }

        d4 = _mm_xor_si128(d4, d0);
        d5 = _mm_xor_si128(d5, d1);
        d6 = _mm_xor_si128(d6, d2);
        d7 = _mm_xor_si128(d7, d3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4), d4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step1), d5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step2), d6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step3), d7);

        if constexpr (!ZHi) {
            AVX128_PIN_PTR(tw);
            const NibblePair* e0 = &tbl_base[tw[0]];
            AVX128_PIN_PTR(e0);
            const __m128i lo = load_16b_aligned(e0->lo);
            const __m128i hi = load_16b_aligned(e0->hi);
            d0 = gf8_mul_xor_vec(d0, d4, lo, hi, mask_0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), d0);
            d1 = gf8_mul_xor_vec(d1, d5, lo, hi, mask_0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), d1);
            d2 = gf8_mul_xor_vec(d2, d6, lo, hi, mask_0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), d2);
            d3 = gf8_mul_xor_vec(d3, d7, lo, hi, mask_0f);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), d3);
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), d0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), d1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), d2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), d3);
        }
    }
    if (pos < nbytes) {
        gf8_r8_inv_tail(base, row_step, tw7, pos, nbytes);
    }
}

inline void avx128_gf8_r8_fwd(uint8_t* base,
                              size_t row_step,
                              const uint8_t* tw7,
                              size_t nbytes) noexcept {
    if (tw7[0] == 0u) {
        if (tw7[1] == 0u && tw7[3] == 0u) {
            avx128_gf8_r8_fwd_t<true, true>(base, row_step, tw7, nbytes);
        } else {
            avx128_gf8_r8_fwd_t<true, false>(base, row_step, tw7, nbytes);
        }
    } else {
        avx128_gf8_r8_fwd_t<false, false>(base, row_step, tw7, nbytes);
    }
}

inline void avx128_gf8_r8_inv(uint8_t* base,
                              size_t row_step,
                              const uint8_t* tw7,
                              size_t nbytes) noexcept {
    if (tw7[0] == 0u) {
        if (tw7[1] == 0u && tw7[3] == 0u) {
            avx128_gf8_r8_inv_t<true, true>(base, row_step, tw7, nbytes);
        } else {
            avx128_gf8_r8_inv_t<true, false>(base, row_step, tw7, nbytes);
        }
    } else {
        avx128_gf8_r8_inv_t<false, false>(base, row_step, tw7, nbytes);
    }
}

// --- PhiLCH16 Fused Radix-4 (8 data + 1 mask + 1-table MAC -> peak <= 12 XMMs, 0 spills!) ---

CHEETAH_FORCE_INLINE void gf16_mac_1tbl(__m128i& acc_lo,
                                        __m128i& acc_hi,
                                        __m128i x_lo,
                                        __m128i x_hi,
                                        const LocalTw16* tw,
                                        const NibblePair* tbl_base,
                                        __m128i mask_0f) noexcept {
    AVX128_PIN_PTR(tw);
    gf8_mac2_1tbl(acc_lo, acc_hi, x_lo, tbl_base, tw->k0, mask_0f);
    AVX128_PIN_PTR(tw);
    gf8_mac1_1tbl(acc_lo, x_hi, tbl_base, tw->k1, mask_0f);
    AVX128_PIN_PTR(tw);
    gf8_mac1_1tbl(acc_hi, _mm_xor_si128(x_lo, x_hi), tbl_base, tw->k2, mask_0f);
}

CHEETAH_FORCE_INLINE void gf16_mac2_1pair(__m128i& a0_lo,
                                          __m128i& a0_hi,
                                          __m128i x0_lo,
                                          __m128i x0_hi,
                                          __m128i& a1_lo,
                                          __m128i& a1_hi,
                                          __m128i x1_lo,
                                          __m128i x1_hi,
                                          const LocalTw16* tw,
                                          const NibblePair* tbl_base,
                                          __m128i mask_0f) noexcept {
    AVX128_PIN_PTR(tw);
    {
        const NibblePair* e0 = &tbl_base[tw->k0];
        AVX128_PIN_PTR(e0);
        const __m128i lo = load_16b_aligned(e0->lo);
        {
            const __m128i p0 = _mm_shuffle_epi8(lo, _mm_and_si128(x0_lo, mask_0f));
            a0_lo = _mm_xor_si128(a0_lo, p0);
            a0_hi = _mm_xor_si128(a0_hi, p0);
            const __m128i q0 = _mm_shuffle_epi8(lo, _mm_and_si128(x1_lo, mask_0f));
            a1_lo = _mm_xor_si128(a1_lo, q0);
            a1_hi = _mm_xor_si128(a1_hi, q0);
        }
        AVX128_PIN_PTR(e0);
        const __m128i hi = load_16b_aligned(e0->hi);
        {
            const __m128i p0 =
                _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x0_lo, 4), mask_0f));
            a0_lo = _mm_xor_si128(a0_lo, p0);
            a0_hi = _mm_xor_si128(a0_hi, p0);
            const __m128i q0 =
                _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x1_lo, 4), mask_0f));
            a1_lo = _mm_xor_si128(a1_lo, q0);
            a1_hi = _mm_xor_si128(a1_hi, q0);
        }
    }
    AVX128_PIN_PTR(tw);
    {
        const NibblePair* e1 = &tbl_base[tw->k1];
        AVX128_PIN_PTR(e1);
        const __m128i lo = load_16b_aligned(e1->lo);
        a0_lo = _mm_xor_si128(a0_lo, _mm_shuffle_epi8(lo, _mm_and_si128(x0_hi, mask_0f)));
        a1_lo = _mm_xor_si128(a1_lo, _mm_shuffle_epi8(lo, _mm_and_si128(x1_hi, mask_0f)));
        AVX128_PIN_PTR(e1);
        const __m128i hi = load_16b_aligned(e1->hi);
        a0_lo = _mm_xor_si128(
            a0_lo, _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x0_hi, 4), mask_0f)));
        a1_lo = _mm_xor_si128(
            a1_lo, _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x1_hi, 4), mask_0f)));
    }
    AVX128_PIN_PTR(tw);
    {
        const NibblePair* e2 = &tbl_base[tw->k2];
        AVX128_PIN_PTR(e2);
        const __m128i lo = load_16b_aligned(e2->lo);
        const __m128i hi = load_16b_aligned(e2->hi);
        a0_hi = gf8_mul_xor_vec(a0_hi, _mm_xor_si128(x0_lo, x0_hi), lo, hi, mask_0f);
        AVX128_PIN_XMM(a0_hi);
        a1_hi = gf8_mul_xor_vec(a1_hi, _mm_xor_si128(x1_lo, x1_hi), lo, hi, mask_0f);
        AVX128_PIN_XMM(a1_hi);
    }
}

CHEETAH_NOINLINE_NOVEC void gf16_r4_fwd_tail(uint8_t* base0,
                                             uint8_t* base1,
                                             size_t row_step,
                                             const uint16_t tw3[3],
                                             size_t i,
                                             size_t nbytes) noexcept {
    uint8_t* p0[4] = {base0, base0 + row_step, base0 + 2u * row_step, base0 + 3u * row_step};
    uint8_t* p1[4] = {base1, base1 + row_step, base1 + 2u * row_step, base1 + 3u * row_step};
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint16_t a0 = local_gf16_pack(p0[0][i], p1[0][i]);
        uint16_t a1 = local_gf16_pack(p0[1][i], p1[1][i]);
        uint16_t a2 = local_gf16_pack(p0[2][i], p1[2][i]);
        uint16_t a3 = local_gf16_pack(p0[3][i], p1[3][i]);
        if (tw3[0] != 0u) {
            a0 = static_cast<uint16_t>(a0 ^ gf16_mul_lut(a2, tw3[0]));
            a1 = static_cast<uint16_t>(a1 ^ gf16_mul_lut(a3, tw3[0]));
        }
        a2 = static_cast<uint16_t>(a2 ^ a0);
        a3 = static_cast<uint16_t>(a3 ^ a1);
        if (tw3[1] != 0u) a0 = static_cast<uint16_t>(a0 ^ gf16_mul_lut(a1, tw3[1]));
        a1 = static_cast<uint16_t>(a1 ^ a0);
        if (tw3[2] != 0u) a2 = static_cast<uint16_t>(a2 ^ gf16_mul_lut(a3, tw3[2]));
        a3 = static_cast<uint16_t>(a3 ^ a2);
        p0[0][i] = local_gf16_lo(a0); p1[0][i] = local_gf16_hi(a0);
        p0[1][i] = local_gf16_lo(a1); p1[1][i] = local_gf16_hi(a1);
        p0[2][i] = local_gf16_lo(a2); p1[2][i] = local_gf16_hi(a2);
        p0[3][i] = local_gf16_lo(a3); p1[3][i] = local_gf16_hi(a3);
    }
}

CHEETAH_NOINLINE_NOVEC void gf16_r4_inv_tail(uint8_t* base0,
                                             uint8_t* base1,
                                             size_t row_step,
                                             const uint16_t tw3[3],
                                             size_t i,
                                             size_t nbytes) noexcept {
    uint8_t* p0[4] = {base0, base0 + row_step, base0 + 2u * row_step, base0 + 3u * row_step};
    uint8_t* p1[4] = {base1, base1 + row_step, base1 + 2u * row_step, base1 + 3u * row_step};
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint16_t a0 = local_gf16_pack(p0[0][i], p1[0][i]);
        uint16_t a1 = local_gf16_pack(p0[1][i], p1[1][i]);
        uint16_t a2 = local_gf16_pack(p0[2][i], p1[2][i]);
        uint16_t a3 = local_gf16_pack(p0[3][i], p1[3][i]);
        a1 = static_cast<uint16_t>(a1 ^ a0);
        if (tw3[1] != 0u) a0 = static_cast<uint16_t>(a0 ^ gf16_mul_lut(a1, tw3[1]));
        a3 = static_cast<uint16_t>(a3 ^ a2);
        if (tw3[2] != 0u) a2 = static_cast<uint16_t>(a2 ^ gf16_mul_lut(a3, tw3[2]));
        a2 = static_cast<uint16_t>(a2 ^ a0);
        a3 = static_cast<uint16_t>(a3 ^ a1);
        if (tw3[0] != 0u) {
            a0 = static_cast<uint16_t>(a0 ^ gf16_mul_lut(a2, tw3[0]));
            a1 = static_cast<uint16_t>(a1 ^ gf16_mul_lut(a3, tw3[0]));
        }
        p0[0][i] = local_gf16_lo(a0); p1[0][i] = local_gf16_hi(a0);
        p0[1][i] = local_gf16_lo(a1); p1[1][i] = local_gf16_hi(a1);
        p0[2][i] = local_gf16_lo(a2); p1[2][i] = local_gf16_hi(a2);
        p0[3][i] = local_gf16_lo(a3); p1[3][i] = local_gf16_hi(a3);
    }
}

template <bool Z02, bool Sub02>
CHEETAH_NOINLINE void avx128_gf16_r4_fwd_t(uint8_t* CHEETAH_RESTRICT base0,
                                           uint8_t* CHEETAH_RESTRICT base1,
                                           size_t row_step,
                                           const LocalTw16* CHEETAH_RESTRICT tw3,
                                           const uint16_t* CHEETAH_RESTRICT raw_tw3,
                                           size_t nbytes) noexcept {
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 16u; pos += 16u) {
        const LocalTw16* tw = tw3;
        AVX128_PIN_PTR(tw);
        uint8_t* q0 = base0 + pos;
        uint8_t* q1 = base1 + pos;

        __m128i a0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0));
        __m128i a0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1));
        __m128i a1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step1));
        __m128i a1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + step1));
        __m128i a2_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step2));
        __m128i a2_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + step2));
        __m128i a3_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step3));
        __m128i a3_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + step3));

        if constexpr (!Z02) {
            if constexpr (Sub02) {
                const NibblePair* e0 = &tbl_base[tw[0].k0];
                AVX128_PIN_PTR(e0);
                const __m128i lo = load_16b_aligned(e0->lo);
                const __m128i hi = load_16b_aligned(e0->hi);
                a0_lo = gf8_mul_xor_vec(a0_lo, a2_lo, lo, hi, mask_0f);
                a0_hi = gf8_mul_xor_vec(a0_hi, a2_hi, lo, hi, mask_0f);
                a1_lo = gf8_mul_xor_vec(a1_lo, a3_lo, lo, hi, mask_0f);
                a1_hi = gf8_mul_xor_vec(a1_hi, a3_hi, lo, hi, mask_0f);
            } else {
                gf16_mac2_1pair(a0_lo, a0_hi, a2_lo, a2_hi, a1_lo, a1_hi, a3_lo, a3_hi, &tw[0],
                                tbl_base, mask_0f);
            }
        }
        a2_lo = _mm_xor_si128(a2_lo, a0_lo);
        a2_hi = _mm_xor_si128(a2_hi, a0_hi);
        a3_lo = _mm_xor_si128(a3_lo, a1_lo);
        a3_hi = _mm_xor_si128(a3_hi, a1_hi);

        gf16_mac_1tbl(a0_lo, a0_hi, a1_lo, a1_hi, &tw[1], tbl_base, mask_0f);
        a1_lo = _mm_xor_si128(a1_lo, a0_lo);
        a1_hi = _mm_xor_si128(a1_hi, a0_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), a0_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q1), a0_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), a1_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step1), a1_hi);

        gf16_mac_1tbl(a2_lo, a2_hi, a3_lo, a3_hi, &tw[2], tbl_base, mask_0f);
        a3_lo = _mm_xor_si128(a3_lo, a2_lo);
        a3_hi = _mm_xor_si128(a3_hi, a2_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), a2_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step2), a2_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), a3_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step3), a3_hi);
    }
    if (pos < nbytes) {
        gf16_r4_fwd_tail(base0, base1, row_step, raw_tw3, pos, nbytes);
    }
}

template <bool Z02, bool Sub02>
CHEETAH_NOINLINE void avx128_gf16_r4_inv_t(uint8_t* CHEETAH_RESTRICT base0,
                                           uint8_t* CHEETAH_RESTRICT base1,
                                           size_t row_step,
                                           const LocalTw16* CHEETAH_RESTRICT tw3,
                                           const uint16_t* CHEETAH_RESTRICT raw_tw3,
                                           size_t nbytes) noexcept {
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 16u; pos += 16u) {
        const LocalTw16* tw = tw3;
        AVX128_PIN_PTR(tw);
        uint8_t* q0 = base0 + pos;
        uint8_t* q1 = base1 + pos;

        __m128i a0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0));
        __m128i a0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1));
        __m128i a1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step1));
        __m128i a1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + step1));
        a1_lo = _mm_xor_si128(a1_lo, a0_lo);
        a1_hi = _mm_xor_si128(a1_hi, a0_hi);
        gf16_mac_1tbl(a0_lo, a0_hi, a1_lo, a1_hi, &tw[1], tbl_base, mask_0f);
        AVX128_PIN_XMM(a0_lo);
        AVX128_PIN_XMM(a0_hi);
        AVX128_PIN_XMM(a1_lo);
        AVX128_PIN_XMM(a1_hi);

        __m128i a2_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step2));
        __m128i a2_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + step2));
        __m128i a3_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step3));
        __m128i a3_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q1 + step3));
        a3_lo = _mm_xor_si128(a3_lo, a2_lo);
        a3_hi = _mm_xor_si128(a3_hi, a2_hi);
        gf16_mac_1tbl(a2_lo, a2_hi, a3_lo, a3_hi, &tw[2], tbl_base, mask_0f);

        a2_lo = _mm_xor_si128(a2_lo, a0_lo);
        a2_hi = _mm_xor_si128(a2_hi, a0_hi);
        a3_lo = _mm_xor_si128(a3_lo, a1_lo);
        a3_hi = _mm_xor_si128(a3_hi, a1_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), a2_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step2), a2_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), a3_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step3), a3_hi);

        if constexpr (!Z02) {
            if constexpr (Sub02) {
                const NibblePair* e0 = &tbl_base[tw[0].k0];
                AVX128_PIN_PTR(e0);
                const __m128i lo = load_16b_aligned(e0->lo);
                const __m128i hi = load_16b_aligned(e0->hi);
                a0_lo = gf8_mul_xor_vec(a0_lo, a2_lo, lo, hi, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), a0_lo);
                a0_hi = gf8_mul_xor_vec(a0_hi, a2_hi, lo, hi, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q1), a0_hi);
                a1_lo = gf8_mul_xor_vec(a1_lo, a3_lo, lo, hi, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), a1_lo);
                a1_hi = gf8_mul_xor_vec(a1_hi, a3_hi, lo, hi, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step1), a1_hi);
            } else {
                gf16_mac_1tbl(a0_lo, a0_hi, a2_lo, a2_hi, &tw[0], tbl_base, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), a0_lo);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q1), a0_hi);
                gf16_mac_1tbl(a1_lo, a1_hi, a3_lo, a3_hi, &tw[0], tbl_base, mask_0f);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), a1_lo);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step1), a1_hi);
            }
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), a0_lo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q1), a0_hi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), a1_lo);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q1 + step1), a1_hi);
        }
    }
    if (pos < nbytes) {
        gf16_r4_inv_tail(base0, base1, row_step, raw_tw3, pos, nbytes);
    }
}

inline void avx128_gf16_r4_fwd(uint8_t* base0,
                               uint8_t* base1,
                               size_t row_step,
                               uint16_t tw02,
                               uint16_t tw01,
                               uint16_t tw23,
                               size_t nbytes) noexcept {
    if ((tw02 >> 8u) == 0u && (tw01 >> 8u) == 0u && (tw23 >> 8u) == 0u) {
        const uint8_t w02 = static_cast<uint8_t>(tw02);
        const uint8_t w01 = static_cast<uint8_t>(tw01);
        const uint8_t w23 = static_cast<uint8_t>(tw23);
        avx128_gf8_r4_fwd(base0, base0 + row_step, base0 + 2u * row_step, base0 + 3u * row_step,
                          nbytes, w02, w01, w23);
        avx128_gf8_r4_fwd(base1, base1 + row_step, base1 + 2u * row_step, base1 + 3u * row_step,
                          nbytes, w02, w01, w23);
        return;
    }
    const LocalTw16 tw3[3] = {make_local_tw16(tw02), make_local_tw16(tw01), make_local_tw16(tw23)};
    const uint16_t raw3[3] = {tw02, tw01, tw23};
    if (tw02 == 0u) {
        avx128_gf16_r4_fwd_t<true, false>(base0, base1, row_step, tw3, raw3, nbytes);
    } else if (tw3[0].is_sub != 0u) {
        avx128_gf16_r4_fwd_t<false, true>(base0, base1, row_step, tw3, raw3, nbytes);
    } else {
        avx128_gf16_r4_fwd_t<false, false>(base0, base1, row_step, tw3, raw3, nbytes);
    }
}

inline void avx128_gf16_r4_inv(uint8_t* base0,
                               uint8_t* base1,
                               size_t row_step,
                               uint16_t tw02,
                               uint16_t tw01,
                               uint16_t tw23,
                               size_t nbytes) noexcept {
    if ((tw02 >> 8u) == 0u && (tw01 >> 8u) == 0u && (tw23 >> 8u) == 0u) {
        const uint8_t w02 = static_cast<uint8_t>(tw02);
        const uint8_t w01 = static_cast<uint8_t>(tw01);
        const uint8_t w23 = static_cast<uint8_t>(tw23);
        avx128_gf8_r4_inv(base0, base0 + row_step, base0 + 2u * row_step, base0 + 3u * row_step,
                          nbytes, w02, w01, w23);
        avx128_gf8_r4_inv(base1, base1 + row_step, base1 + 2u * row_step, base1 + 3u * row_step,
                          nbytes, w02, w01, w23);
        return;
    }
    const LocalTw16 tw3[3] = {make_local_tw16(tw02), make_local_tw16(tw01), make_local_tw16(tw23)};
    const uint16_t raw3[3] = {tw02, tw01, tw23};
    if (tw02 == 0u) {
        avx128_gf16_r4_inv_t<true, false>(base0, base1, row_step, tw3, raw3, nbytes);
    } else if (tw3[0].is_sub != 0u) {
        avx128_gf16_r4_inv_t<false, true>(base0, base1, row_step, tw3, raw3, nbytes);
    } else {
        avx128_gf16_r4_inv_t<false, false>(base0, base1, row_step, tw3, raw3, nbytes);
    }
}

// --- Zero-Copy Out-of-Place Forward Top-Stage Butterflies & Paired Quarter Reductions ---

CHEETAH_NOINLINE_NOVEC void gf8_r4_fwd_oop_tail(uint8_t* d0,
                                                uint8_t* d1,
                                                uint8_t* d2,
                                                uint8_t* d3,
                                                const uint8_t* s0,
                                                const uint8_t* s1,
                                                const uint8_t* s2,
                                                const uint8_t* s3,
                                                size_t i,
                                                size_t nbytes,
                                                uint8_t tw02,
                                                uint8_t tw01,
                                                uint8_t tw23) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint8_t a0 = s0[i];
        uint8_t a1 = s1[i];
        uint8_t a2 = s2[i];
        uint8_t a3 = s3[i];
        if (tw02 != 0u) {
            a0 = static_cast<uint8_t>(a0 ^ gf8_mul_lut(tw02, a2));
            a1 = static_cast<uint8_t>(a1 ^ gf8_mul_lut(tw02, a3));
        }
        a2 = static_cast<uint8_t>(a2 ^ a0);
        a3 = static_cast<uint8_t>(a3 ^ a1);
        if (tw01 != 0u) a0 = static_cast<uint8_t>(a0 ^ gf8_mul_lut(tw01, a1));
        a1 = static_cast<uint8_t>(a1 ^ a0);
        if (tw23 != 0u) a2 = static_cast<uint8_t>(a2 ^ gf8_mul_lut(tw23, a3));
        a3 = static_cast<uint8_t>(a3 ^ a2);
        d0[i] = a0;
        d1[i] = a1;
        d2[i] = a2;
        d3[i] = a3;
    }
}

template <bool Z02, bool Z01>
CHEETAH_NOINLINE void avx128_gf8_r4_fwd_oop_t(uint8_t* d0,
                                              uint8_t* d1,
                                              uint8_t* d2,
                                              uint8_t* d3,
                                              const uint8_t* s0,
                                              const uint8_t* s1,
                                              const uint8_t* s2,
                                              const uint8_t* s3,
                                              size_t nbytes,
                                              uint8_t tw02,
                                              uint8_t tw01,
                                              uint8_t tw23) noexcept {
    [[maybe_unused]] const __m128i lo02 =
        Z02 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw02].lo);
    [[maybe_unused]] const __m128i hi02 =
        Z02 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw02].hi);
    [[maybe_unused]] const __m128i lo01 =
        Z01 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw01].lo);
    [[maybe_unused]] const __m128i hi01 =
        Z01 ? _mm_setzero_si128() : load_16b_aligned(kNibbleTbl.entry[tw01].hi);
    const __m128i lo23 = load_16b_aligned(kNibbleTbl.entry[tw23].lo);
    const __m128i hi23 = load_16b_aligned(kNibbleTbl.entry[tw23].hi);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3 + i));
        if constexpr (!Z02) {
            a0 = gf8_mul_xor_vec(a0, a2, lo02, hi02, mask_0f);
            a1 = gf8_mul_xor_vec(a1, a3, lo02, hi02, mask_0f);
        }
        a2 = _mm_xor_si128(a2, a0);
        a3 = _mm_xor_si128(a3, a1);
        if constexpr (!Z01) {
            a0 = gf8_mul_xor_vec(a0, a1, lo01, hi01, mask_0f);
        }
        a1 = _mm_xor_si128(a1, a0);
        a2 = gf8_mul_xor_vec(a2, a3, lo23, hi23, mask_0f);
        a3 = _mm_xor_si128(a3, a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + i), a3);
    }
    if (i < nbytes) {
        gf8_r4_fwd_oop_tail(d0, d1, d2, d3, s0, s1, s2, s3, i, nbytes, tw02, tw01, tw23);
    }
}

inline void avx128_gf8_r4_fwd_oop(uint8_t* dst,
                                  size_t dst_step,
                                  const uint8_t* src,
                                  size_t src_step,
                                  size_t nbytes,
                                  uint8_t tw02,
                                  uint8_t tw01,
                                  uint8_t tw23) noexcept {
    uint8_t* d0 = dst;
    uint8_t* d1 = dst + dst_step;
    uint8_t* d2 = dst + 2u * dst_step;
    uint8_t* d3 = dst + 3u * dst_step;
    const uint8_t* s0 = src;
    const uint8_t* s1 = src + src_step;
    const uint8_t* s2 = src + 2u * src_step;
    const uint8_t* s3 = src + 3u * src_step;
    if (tw02 == 0u) {
        if (tw01 == 0u) {
            avx128_gf8_r4_fwd_oop_t<true, true>(d0, d1, d2, d3, s0, s1, s2, s3, nbytes, 0u, 0u,
                                                tw23);
        } else {
            avx128_gf8_r4_fwd_oop_t<true, false>(d0, d1, d2, d3, s0, s1, s2, s3, nbytes, 0u, tw01,
                                                 tw23);
        }
    } else {
        if (tw01 == 0u) {
            avx128_gf8_r4_fwd_oop_t<false, true>(d0, d1, d2, d3, s0, s1, s2, s3, nbytes, tw02, 0u,
                                                 tw23);
        } else {
            avx128_gf8_r4_fwd_oop_t<false, false>(d0, d1, d2, d3, s0, s1, s2, s3, nbytes, tw02,
                                                  tw01, tw23);
        }
    }
}

CHEETAH_NOINLINE_NOVEC void gf8_r8_fwd_oop_tail(uint8_t* dst_base,
                                                size_t dst_step,
                                                const uint8_t* src_base,
                                                size_t src_step,
                                                const uint8_t* tw7,
                                                size_t i,
                                                size_t nbytes) noexcept {
    uint8_t* dp[8];
    const uint8_t* sp[8];
    for (uint32_t k = 0u; k < 8u; ++k) {
        dp[k] = dst_base + static_cast<size_t>(k) * dst_step;
        sp[k] = src_base + static_cast<size_t>(k) * src_step;
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint8_t d[8];
        for (uint32_t k = 0u; k < 8u; ++k) d[k] = sp[k][i];
        if (tw7[0] != 0u) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                d[k] = static_cast<uint8_t>(d[k] ^ gf8_mul_lut(tw7[0], d[k + 4u]));
            }
        }
        for (uint32_t k = 0u; k < 4u; ++k) d[k + 4u] = static_cast<uint8_t>(d[k + 4u] ^ d[k]);
        if (tw7[1] != 0u) {
            d[0] = static_cast<uint8_t>(d[0] ^ gf8_mul_lut(tw7[1], d[2]));
            d[1] = static_cast<uint8_t>(d[1] ^ gf8_mul_lut(tw7[1], d[3]));
        }
        d[2] = static_cast<uint8_t>(d[2] ^ d[0]);
        d[3] = static_cast<uint8_t>(d[3] ^ d[1]);
        if (tw7[2] != 0u) {
            d[4] = static_cast<uint8_t>(d[4] ^ gf8_mul_lut(tw7[2], d[6]));
            d[5] = static_cast<uint8_t>(d[5] ^ gf8_mul_lut(tw7[2], d[7]));
        }
        d[6] = static_cast<uint8_t>(d[6] ^ d[4]);
        d[7] = static_cast<uint8_t>(d[7] ^ d[5]);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint8_t w = tw7[3u + k];
            if (w != 0u) {
                d[2u * k] = static_cast<uint8_t>(d[2u * k] ^ gf8_mul_lut(w, d[2u * k + 1u]));
            }
            d[2u * k + 1u] = static_cast<uint8_t>(d[2u * k + 1u] ^ d[2u * k]);
        }
        for (uint32_t k = 0u; k < 8u; ++k) dp[k][i] = d[k];
    }
}

template <bool ZHi, bool ZMidLo0>
CHEETAH_NOINLINE void avx128_gf8_r8_fwd_oop_t(uint8_t* dst_base,
                                              size_t dst_step,
                                              const uint8_t* src_base,
                                              size_t src_step,
                                              const uint8_t* tw7,
                                              size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 16u; pos += 16u) {
        const uint8_t* tw = tw7;
        AVX128_PIN_PTR(tw);
        const uint8_t* s = src_base + pos;
        __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        s += src_step;
        __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        s += src_step;
        __m128i d2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        s += src_step;
        __m128i d3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        s += src_step;
        __m128i d4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        s += src_step;
        __m128i d5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        s += src_step;
        __m128i d6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        s += src_step;
        __m128i d7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));

        if constexpr (!ZHi) {
            const NibblePair* e0 = &tbl_base[tw[0]];
            AVX128_PIN_PTR(e0);
            const __m128i lo = load_16b_aligned(e0->lo);
            const __m128i hi = load_16b_aligned(e0->hi);
            d0 = gf8_mul_xor_vec(d0, d4, lo, hi, mask_0f);
            AVX128_PIN_XMM(d0);
            d1 = gf8_mul_xor_vec(d1, d5, lo, hi, mask_0f);
            AVX128_PIN_XMM(d1);
            d2 = gf8_mul_xor_vec(d2, d6, lo, hi, mask_0f);
            AVX128_PIN_XMM(d2);
            d3 = gf8_mul_xor_vec(d3, d7, lo, hi, mask_0f);
            AVX128_PIN_XMM(d3);
        }
        d4 = _mm_xor_si128(d4, d0);
        d5 = _mm_xor_si128(d5, d1);
        d6 = _mm_xor_si128(d6, d2);
        d7 = _mm_xor_si128(d7, d3);

        if constexpr (!ZMidLo0) {
            AVX128_PIN_PTR(tw);
            const NibblePair* e1 = &tbl_base[tw[1]];
            AVX128_PIN_PTR(e1);
            const __m128i lo = load_16b_aligned(e1->lo);
            const __m128i hi = load_16b_aligned(e1->hi);
            d0 = gf8_mul_xor_vec(d0, d2, lo, hi, mask_0f);
            AVX128_PIN_XMM(d0);
            d1 = gf8_mul_xor_vec(d1, d3, lo, hi, mask_0f);
            AVX128_PIN_XMM(d1);
        }
        d2 = _mm_xor_si128(d2, d0);
        d3 = _mm_xor_si128(d3, d1);

        uint8_t* d = dst_base + pos;
        if constexpr (!ZMidLo0) {
            AVX128_PIN_PTR(tw);
            gf8_mac1_1tbl(d0, d1, tbl_base, tw[3], mask_0f);
        }
        d1 = _mm_xor_si128(d1, d0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d0);
        d += dst_step;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d1);
        d += dst_step;

        AVX128_PIN_PTR(tw);
        gf8_mac1_1tbl(d2, d3, tbl_base, tw[4], mask_0f);
        d3 = _mm_xor_si128(d3, d2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d2);
        d += dst_step;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d3);
        d += dst_step;

        {
            AVX128_PIN_PTR(tw);
            const NibblePair* e2 = &tbl_base[tw[2]];
            AVX128_PIN_PTR(e2);
            const __m128i lo = load_16b_aligned(e2->lo);
            const __m128i hi = load_16b_aligned(e2->hi);
            d4 = gf8_mul_xor_vec(d4, d6, lo, hi, mask_0f);
            d5 = gf8_mul_xor_vec(d5, d7, lo, hi, mask_0f);
        }
        d6 = _mm_xor_si128(d6, d4);
        d7 = _mm_xor_si128(d7, d5);

        AVX128_PIN_PTR(tw);
        gf8_mac1_1tbl(d4, d5, tbl_base, tw[5], mask_0f);
        d5 = _mm_xor_si128(d5, d4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d4);
        d += dst_step;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d5);
        d += dst_step;

        AVX128_PIN_PTR(tw);
        gf8_mac1_1tbl(d6, d7, tbl_base, tw[6], mask_0f);
        d7 = _mm_xor_si128(d7, d6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d6);
        d += dst_step;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d), d7);
    }
    if (pos < nbytes) {
        gf8_r8_fwd_oop_tail(dst_base, dst_step, src_base, src_step, tw7, pos, nbytes);
    }
}

inline void avx128_gf8_r8_fwd_oop(uint8_t* dst_base,
                                  size_t dst_step,
                                  const uint8_t* src_base,
                                  size_t src_step,
                                  const uint8_t* tw7,
                                  size_t nbytes) noexcept {
    if (tw7[0] == 0u) {
        if (tw7[1] == 0u && tw7[3] == 0u) {
            avx128_gf8_r8_fwd_oop_t<true, true>(dst_base, dst_step, src_base, src_step, tw7,
                                                nbytes);
        } else {
            avx128_gf8_r8_fwd_oop_t<true, false>(dst_base, dst_step, src_base, src_step, tw7,
                                                 nbytes);
        }
    } else {
        avx128_gf8_r8_fwd_oop_t<false, false>(dst_base, dst_step, src_base, src_step, tw7, nbytes);
    }
}

CHEETAH_NOINLINE_NOVEC void gf16_r4_fwd_oop_tail(uint8_t* d0,
                                                 uint8_t* d1,
                                                 size_t dst_step,
                                                 const uint8_t* s0,
                                                 const uint8_t* s1,
                                                 size_t src_step,
                                                 const uint16_t tw3[3],
                                                 size_t i,
                                                 size_t nbytes) noexcept {
    uint8_t* dp0[4];
    uint8_t* dp1[4];
    const uint8_t* sp0[4];
    const uint8_t* sp1[4];
    for (uint32_t k = 0u; k < 4u; ++k) {
        dp0[k] = d0 + static_cast<size_t>(k) * dst_step;
        dp1[k] = d1 + static_cast<size_t>(k) * dst_step;
        sp0[k] = s0 + static_cast<size_t>(k) * src_step;
        sp1[k] = s1 + static_cast<size_t>(k) * src_step;
    }
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        uint16_t a0 = local_gf16_pack(sp0[0][i], sp1[0][i]);
        uint16_t a1 = local_gf16_pack(sp0[1][i], sp1[1][i]);
        uint16_t a2 = local_gf16_pack(sp0[2][i], sp1[2][i]);
        uint16_t a3 = local_gf16_pack(sp0[3][i], sp1[3][i]);
        if (tw3[0] != 0u) {
            a0 = static_cast<uint16_t>(a0 ^ gf16_mul_lut(a2, tw3[0]));
            a1 = static_cast<uint16_t>(a1 ^ gf16_mul_lut(a3, tw3[0]));
        }
        a2 = static_cast<uint16_t>(a2 ^ a0);
        a3 = static_cast<uint16_t>(a3 ^ a1);
        if (tw3[1] != 0u) a0 = static_cast<uint16_t>(a0 ^ gf16_mul_lut(a1, tw3[1]));
        a1 = static_cast<uint16_t>(a1 ^ a0);
        if (tw3[2] != 0u) a2 = static_cast<uint16_t>(a2 ^ gf16_mul_lut(a3, tw3[2]));
        a3 = static_cast<uint16_t>(a3 ^ a2);
        dp0[0][i] = local_gf16_lo(a0); dp1[0][i] = local_gf16_hi(a0);
        dp0[1][i] = local_gf16_lo(a1); dp1[1][i] = local_gf16_hi(a1);
        dp0[2][i] = local_gf16_lo(a2); dp1[2][i] = local_gf16_hi(a2);
        dp0[3][i] = local_gf16_lo(a3); dp1[3][i] = local_gf16_hi(a3);
    }
}

template <bool Z02, bool Sub02>
CHEETAH_NOINLINE void avx128_gf16_r4_fwd_oop_t(uint8_t* d0,
                                               uint8_t* d1,
                                               size_t dst_step,
                                               const uint8_t* s0,
                                               const uint8_t* s1,
                                               size_t src_step,
                                               const LocalTw16* tw3,
                                               const uint16_t* raw_tw3,
                                               size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 16u; pos += 16u) {
        const LocalTw16* tw = tw3;
        AVX128_PIN_PTR(tw);
        const uint8_t* sq0 = s0 + pos;
        const uint8_t* sq1 = s1 + pos;

        __m128i a0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq0));
        __m128i a0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq1));
        __m128i a2_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq0 + 2u * src_step));
        __m128i a2_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq1 + 2u * src_step));
        if constexpr (!Z02) {
            if constexpr (Sub02) {
                const NibblePair* e0 = &tbl_base[tw[0].k0];
                AVX128_PIN_PTR(e0);
                const __m128i lo = load_16b_aligned(e0->lo);
                const __m128i hi = load_16b_aligned(e0->hi);
                a0_lo = gf8_mul_xor_vec(a0_lo, a2_lo, lo, hi, mask_0f);
                a0_hi = gf8_mul_xor_vec(a0_hi, a2_hi, lo, hi, mask_0f);
            } else {
                gf16_mac_1tbl(a0_lo, a0_hi, a2_lo, a2_hi, &tw[0], tbl_base, mask_0f);
            }
        }
        a2_lo = _mm_xor_si128(a2_lo, a0_lo);
        a2_hi = _mm_xor_si128(a2_hi, a0_hi);
        AVX128_PIN_XMM(a0_lo);
        AVX128_PIN_XMM(a0_hi);
        AVX128_PIN_XMM(a2_lo);
        AVX128_PIN_XMM(a2_hi);

        __m128i a1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq0 + src_step));
        __m128i a1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq1 + src_step));
        __m128i a3_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq0 + 3u * src_step));
        __m128i a3_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq1 + 3u * src_step));
        if constexpr (!Z02) {
            if constexpr (Sub02) {
                const NibblePair* e0 = &tbl_base[tw[0].k0];
                AVX128_PIN_PTR(e0);
                const __m128i lo = load_16b_aligned(e0->lo);
                const __m128i hi = load_16b_aligned(e0->hi);
                a1_lo = gf8_mul_xor_vec(a1_lo, a3_lo, lo, hi, mask_0f);
                a1_hi = gf8_mul_xor_vec(a1_hi, a3_hi, lo, hi, mask_0f);
            } else {
                gf16_mac_1tbl(a1_lo, a1_hi, a3_lo, a3_hi, &tw[0], tbl_base, mask_0f);
            }
        }
        a3_lo = _mm_xor_si128(a3_lo, a1_lo);
        a3_hi = _mm_xor_si128(a3_hi, a1_hi);

        gf16_mac_1tbl(a0_lo, a0_hi, a1_lo, a1_hi, &tw[1], tbl_base, mask_0f);
        a1_lo = _mm_xor_si128(a1_lo, a0_lo);
        a1_hi = _mm_xor_si128(a1_hi, a0_hi);
        uint8_t* dq0 = d0 + pos;
        uint8_t* dq1 = d1 + pos;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq0), a0_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq1), a0_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq0 + dst_step), a1_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq1 + dst_step), a1_hi);

        gf16_mac_1tbl(a2_lo, a2_hi, a3_lo, a3_hi, &tw[2], tbl_base, mask_0f);
        a3_lo = _mm_xor_si128(a3_lo, a2_lo);
        a3_hi = _mm_xor_si128(a3_hi, a2_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq0 + 2u * dst_step), a2_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq1 + 2u * dst_step), a2_hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq0 + 3u * dst_step), a3_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dq1 + 3u * dst_step), a3_hi);
    }
    if (pos < nbytes) {
        gf16_r4_fwd_oop_tail(d0, d1, dst_step, s0, s1, src_step, raw_tw3, pos, nbytes);
    }
}

inline void avx128_gf16_r4_fwd_oop(uint8_t* d0,
                                   uint8_t* d1,
                                   size_t dst_step,
                                   const uint8_t* s0,
                                   const uint8_t* s1,
                                   size_t src_step,
                                   uint16_t tw02,
                                   uint16_t tw01,
                                   uint16_t tw23,
                                   size_t nbytes) noexcept {
    if ((tw02 >> 8u) == 0u && (tw01 >> 8u) == 0u && (tw23 >> 8u) == 0u) {
        const uint8_t w02 = static_cast<uint8_t>(tw02);
        const uint8_t w01 = static_cast<uint8_t>(tw01);
        const uint8_t w23 = static_cast<uint8_t>(tw23);
        avx128_gf8_r4_fwd_oop(d0, dst_step, s0, src_step, nbytes, w02, w01, w23);
        avx128_gf8_r4_fwd_oop(d1, dst_step, s1, src_step, nbytes, w02, w01, w23);
        return;
    }
    const LocalTw16 tw3[3] = {make_local_tw16(tw02), make_local_tw16(tw01), make_local_tw16(tw23)};
    const uint16_t raw3[3] = {tw02, tw01, tw23};
    if (tw02 == 0u) {
        avx128_gf16_r4_fwd_oop_t<true, false>(d0, d1, dst_step, s0, s1, src_step, tw3, raw3,
                                              nbytes);
    } else if (tw3[0].is_sub != 0u) {
        avx128_gf16_r4_fwd_oop_t<false, true>(d0, d1, dst_step, s0, s1, src_step, tw3, raw3,
                                              nbytes);
    } else {
        avx128_gf16_r4_fwd_oop_t<false, false>(d0, d1, dst_step, s0, s1, src_step, tw3, raw3,
                                               nbytes);
    }
}

CHEETAH_NOINLINE void avx128_gf8_r4_quarter_oop_group(uint8_t* dst_base,
                                                      size_t dst_stride,
                                                      const uint8_t* src_base,
                                                      size_t src_stride,
                                                      uint32_t quarter,
                                                      uint8_t w1,
                                                      uint8_t w0,
                                                      size_t nbytes) noexcept {
    if (nbytes == 0u || quarter == 0u) return;
    const uint8_t w01 = gf8_mul_lut(w0, w1);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const size_t q_step = static_cast<size_t>(quarter) * src_stride;
    for (uint32_t j = 0u; j < quarter; ++j) {
        uint8_t* dp = dst_base + static_cast<size_t>(j) * dst_stride;
        const uint8_t* a = src_base + static_cast<size_t>(j) * src_stride;
        const uint8_t* b = a + q_step;
        const uint8_t* c = b + q_step;
        const uint8_t* d = c + q_step;
        size_t i = 0u;
        for (; nbytes - i >= 16u; i += 16u) {
            __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            if (w0 == 1u) {
                acc = _mm_xor_si128(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
            } else if (w0 != 0u) {
                gf8_mac1_1tbl(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)),
                              tbl_base, w0, mask_0f);
            }
            if (w1 == 1u) {
                acc = _mm_xor_si128(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i)));
            } else if (w1 != 0u) {
                gf8_mac1_1tbl(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i)),
                              tbl_base, w1, mask_0f);
            }
            if (w01 == 1u) {
                acc = _mm_xor_si128(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d + i)));
            } else if (w01 != 0u) {
                gf8_mac1_1tbl(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(d + i)),
                              tbl_base, w01, mask_0f);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + i), acc);
        }
        AVX128_NO_VEC_LOOP
        for (; i < nbytes; ++i) {
            uint8_t v = a[i];
            if (w0 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w0, b[i]));
            if (w1 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w1, c[i]));
            if (w01 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w01, d[i]));
            dp[i] = v;
        }
    }
}

CHEETAH_NOINLINE void avx128_gf16_r4_quarter_oop_group(uint8_t* dst_p0,
                                                       uint8_t* dst_p1,
                                                       size_t dst_stride,
                                                       const uint8_t* src_p0,
                                                       const uint8_t* src_p1,
                                                       size_t src_stride,
                                                       uint32_t quarter,
                                                       uint16_t w1,
                                                       uint16_t w0,
                                                       size_t nbytes) noexcept {
    if (nbytes == 0u || quarter == 0u) return;
    if (((w1 | w0) >> 8u) == 0u) {
        const uint8_t w1_8 = static_cast<uint8_t>(w1);
        const uint8_t w0_8 = static_cast<uint8_t>(w0);
        avx128_gf8_r4_quarter_oop_group(dst_p0, dst_stride, src_p0, src_stride, quarter, w1_8, w0_8,
                                        nbytes);
        avx128_gf8_r4_quarter_oop_group(dst_p1, dst_stride, src_p1, src_stride, quarter, w1_8, w0_8,
                                        nbytes);
        return;
    }
    const uint16_t w01 = gf16_mul_lut(w0, w1);
    const LocalTw16 tw0 = make_local_tw16(w0);
    const LocalTw16 tw1 = make_local_tw16(w1);
    const LocalTw16 tw01 = make_local_tw16(w01);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const size_t q_step = static_cast<size_t>(quarter) * src_stride;
    for (uint32_t j = 0u; j < quarter; ++j) {
        const size_t od = static_cast<size_t>(j) * dst_stride;
        const size_t os = static_cast<size_t>(j) * src_stride;
        uint8_t* d0p = dst_p0 + od;
        uint8_t* d1p = dst_p1 + od;
        const uint8_t* a0p = src_p0 + os;
        const uint8_t* a1p = src_p1 + os;
        const uint8_t* b0p = a0p + q_step;
        const uint8_t* b1p = a1p + q_step;
        const uint8_t* c0p = b0p + q_step;
        const uint8_t* c1p = b1p + q_step;
        const uint8_t* d0s = c0p + q_step;
        const uint8_t* d1s = c1p + q_step;
        size_t i = 0u;
        for (; nbytes - i >= 16u; i += 16u) {
            __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0p + i));
            __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1p + i));
            if (w0 != 0u) {
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0p + i));
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1p + i));
                if (w0 == 1u) {
                    a0 = _mm_xor_si128(a0, x0);
                    a1 = _mm_xor_si128(a1, x1);
                } else if (tw0.is_sub != 0u) {
                    gf8_mac1_1tbl(a0, x0, tbl_base, tw0.k0, mask_0f);
                    gf8_mac1_1tbl(a1, x1, tbl_base, tw0.k0, mask_0f);
                } else {
                    gf16_mac_1tbl(a0, a1, x0, x1, &tw0, tbl_base, mask_0f);
                }
            }
            if (w1 != 0u) {
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c0p + i));
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c1p + i));
                if (w1 == 1u) {
                    a0 = _mm_xor_si128(a0, x0);
                    a1 = _mm_xor_si128(a1, x1);
                } else if (tw1.is_sub != 0u) {
                    gf8_mac1_1tbl(a0, x0, tbl_base, tw1.k0, mask_0f);
                    gf8_mac1_1tbl(a1, x1, tbl_base, tw1.k0, mask_0f);
                } else {
                    gf16_mac_1tbl(a0, a1, x0, x1, &tw1, tbl_base, mask_0f);
                }
            }
            if (w01 != 0u) {
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0s + i));
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1s + i));
                if (w01 == 1u) {
                    a0 = _mm_xor_si128(a0, x0);
                    a1 = _mm_xor_si128(a1, x1);
                } else if (tw01.is_sub != 0u) {
                    gf8_mac1_1tbl(a0, x0, tbl_base, tw01.k0, mask_0f);
                    gf8_mac1_1tbl(a1, x1, tbl_base, tw01.k0, mask_0f);
                } else {
                    gf16_mac_1tbl(a0, a1, x0, x1, &tw01, tbl_base, mask_0f);
                }
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d0p + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d1p + i), a1);
        }
        AVX128_NO_VEC_LOOP
        for (; i < nbytes; ++i) {
            uint16_t v = local_gf16_pack(a0p[i], a1p[i]);
            if (w0 != 0u) v = static_cast<uint16_t>(v ^ gf16_mul_lut(local_gf16_pack(b0p[i], b1p[i]), w0));
            if (w1 != 0u) v = static_cast<uint16_t>(v ^ gf16_mul_lut(local_gf16_pack(c0p[i], c1p[i]), w1));
            if (w01 != 0u) v = static_cast<uint16_t>(v ^ gf16_mul_lut(local_gf16_pack(d0s[i], d1s[i]), w01));
            d0p[i] = local_gf16_lo(v);
            d1p[i] = local_gf16_hi(v);
        }
    }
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
CHEETAH_NOINLINE void avx128_matmul_gf8_panel(uint8_t* const* dsts,
                                              const MatmulGf8BatchCol<Rows>* cols,
                                              uint32_t num_active,
                                              size_t offset,
                                              size_t len,
                                              bool accumulate) noexcept {
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t pos = 0u;
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        __m128i acc[Rows];
        if (accumulate) {
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dsts[r] + cur));
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm_setzero_si128();
            }
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf8BatchCol<Rows>& mc = cols[ci];
            const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mc.src + cur));
            const __m128i lo_n = _mm_and_si128(x, mask_0f);
            const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
            if (mc.all_ge2 != 0u) {
                for (int r = 0; r < Rows; ++r) {
                    const NibblePair* entry = mc.tbl[r];
                    AVX128_PIN_PTR(entry);
                    const __m128i lo_tbl = load_16b_aligned(entry->lo);
                    const __m128i hi_tbl = load_16b_aligned(entry->hi);
                    acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(lo_tbl, lo_n));
                    acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(hi_tbl, hi_n));
                }
            } else {
                for (int r = 0; r < Rows; ++r) {
                    const uint8_t c = mc.c[r];
                    if (c == 0u) continue;
                    if (c == 1u) {
                        acc[r] = _mm_xor_si128(acc[r], x);
                    } else {
                        const NibblePair* entry = mc.tbl[r];
                        AVX128_PIN_PTR(entry);
                        const __m128i lo_tbl = load_16b_aligned(entry->lo);
                        const __m128i hi_tbl = load_16b_aligned(entry->hi);
                        acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(lo_tbl, lo_n));
                        acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(hi_tbl, hi_n));
                    }
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dsts[r] + cur), acc[r]);
        }
    }
    AVX128_NO_VEC_LOOP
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
inline void avx128_matmul_gf8_run_panel(uint8_t* const* dsts,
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
                avx128_zero_buf(dsts[r] + sb_l2, l2_len);
            }
        }
        return;
    }
    constexpr size_t kL1Slab = 512u;
    const size_t sb_end = sb_l2 + l2_len;
    for (size_t sb = sb_l2; sb < sb_end;) {
        const size_t len = min_sz(kL1Slab, sb_end - sb);
        avx128_matmul_gf8_panel<Rows>(dsts, cols, num_active, sb, len, accumulate);
        sb += len;
    }
}

void avx128_matmul_gf8(uint8_t* const* dsts,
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
                avx128_zero_buf(dsts[r] + byte_begin, nbytes);
            }
        }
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
                        avx128_matmul_gf8_run_panel<4>(d, srcs + cb, ccnt, m, num_src, sb_l2,
                                                       l2_len, acc);
                        break;
                    case 3u:
                        avx128_matmul_gf8_run_panel<3>(d, srcs + cb, ccnt, m, num_src, sb_l2,
                                                       l2_len, acc);
                        break;
                    case 2u:
                        avx128_matmul_gf8_run_panel<2>(d, srcs + cb, ccnt, m, num_src, sb_l2,
                                                       l2_len, acc);
                        break;
                    default:
                        avx128_matmul_gf8_run_panel<1>(d, srcs + cb, ccnt, m, num_src, sb_l2,
                                                       l2_len, acc);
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
    uint8_t is_sub[Rows];
    uint16_t raw[Rows];
    uint8_t col;
    uint8_t any_k2;
};

template <int Rows>
CHEETAH_NOINLINE void avx128_matmul_gf16_panel(uint8_t* d0[Rows],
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
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        __m128i a0[Rows];
        __m128i a1[Rows];
        if (accumulate) {
            for (int r = 0; r < Rows; ++r) {
                a0[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0[r] + cur));
                a1[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1[r] + cur));
            }
        } else {
            __m128i z = _mm_setzero_si128();
            AVX128_PIN_XMM(z);
            for (int r = 0; r < Rows; ++r) {
                a0[r] = z;
                a1[r] = z;
            }
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const MatmulGf16BatchCol<Rows>& mc = cols[ci];
            const uint8_t* sp0 = sp0_b[mc.col] + cur;
            const uint8_t* sp1 = sp1_b[mc.col] + cur;
            // 3-phase sequential Karatsuba: live = 2*Rows acc + mask_0f + lo/hi + 1 tbl <= 12 XMMs!
            {
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0));
                __m128i lo = _mm_and_si128(x0, mask_0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(x0, 4), mask_0f);
                AVX128_PIN_XMM(lo);
                AVX128_PIN_XMM(hi);
                for (int r = 0; r < Rows; ++r) {
                    const uint8_t k0 = mc.k0[r];
                    if (k0 == 0u) continue;
                    const NibblePair* e0 = &tbl_base[k0];
                    AVX128_PIN_PTR(e0);
                    if (mc.is_sub[r] != 0u) {
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e0->lo), lo));
                        AVX128_PIN_PTR(e0);
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e0->hi), hi));
                    } else {
                        {
                            const __m128i p = _mm_shuffle_epi8(load_16b_aligned(e0->lo), lo);
                            a0[r] = _mm_xor_si128(a0[r], p);
                            a1[r] = _mm_xor_si128(a1[r], p);
                        }
                        AVX128_PIN_PTR(e0);
                        {
                            const __m128i p = _mm_shuffle_epi8(load_16b_aligned(e0->hi), hi);
                            a0[r] = _mm_xor_si128(a0[r], p);
                            a1[r] = _mm_xor_si128(a1[r], p);
                        }
                    }
                    AVX128_PIN_XMM(a0[r]);
                    AVX128_PIN_XMM(a1[r]);
                }
            }
            {
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1));
                __m128i lo = _mm_and_si128(x1, mask_0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(x1, 4), mask_0f);
                AVX128_PIN_XMM(lo);
                AVX128_PIN_XMM(hi);
                for (int r = 0; r < Rows; ++r) {
                    if (mc.is_sub[r] != 0u) {
                        const uint8_t k0 = mc.k0[r];
                        if (k0 == 0u) continue;
                        const NibblePair* e0 = &tbl_base[k0];
                        AVX128_PIN_PTR(e0);
                        a1[r] =
                            _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e0->lo), lo));
                        AVX128_PIN_PTR(e0);
                        a1[r] =
                            _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e0->hi), hi));
                        AVX128_PIN_XMM(a1[r]);
                    } else {
                        const NibblePair* e1 = &tbl_base[mc.k1[r]];
                        AVX128_PIN_PTR(e1);
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e1->lo), lo));
                        AVX128_PIN_PTR(e1);
                        a0[r] =
                            _mm_xor_si128(a0[r], _mm_shuffle_epi8(load_16b_aligned(e1->hi), hi));
                        AVX128_PIN_XMM(a0[r]);
                    }
                }
            }
            if (mc.any_k2 != 0u) {
                const __m128i x01 =
                    _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)),
                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1)));
                __m128i lo = _mm_and_si128(x01, mask_0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(x01, 4), mask_0f);
                AVX128_PIN_XMM(lo);
                AVX128_PIN_XMM(hi);
                for (int r = 0; r < Rows; ++r) {
                    if (mc.is_sub[r] != 0u) continue;
                    const uint8_t k2 = mc.k2[r];
                    if (k2 == 0u) continue;
                    const NibblePair* e2 = &tbl_base[k2];
                    AVX128_PIN_PTR(e2);
                    a1[r] = _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e2->lo), lo));
                    AVX128_PIN_PTR(e2);
                    a1[r] = _mm_xor_si128(a1[r], _mm_shuffle_epi8(load_16b_aligned(e2->hi), hi));
                    AVX128_PIN_XMM(a1[r]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d0[r] + cur), a0[r]);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(d1[r] + cur), a1[r]);
        }
    }
    AVX128_NO_VEC_LOOP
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
inline void avx128_matmul_gf16_run_panel(uint8_t* d0[Rows],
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
        MatmulGf16BatchCol<Rows> mc{};
        mc.col = static_cast<uint8_t>(j);
        bool any_nz = false;
        uint8_t any_k2 = 0u;
        for (int r = 0; r < Rows; ++r) {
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
        if (any_nz) {
            mc.any_k2 = any_k2;
            cols[num_active++] = mc;
        }
    }
    if (num_active == 0u) {
        if (!accumulate) {
            for (int r = 0; r < Rows; ++r) {
                avx128_zero_buf(d0[r] + sb, len);
                avx128_zero_buf(d1[r] + sb, len);
            }
        }
        return;
    }
    avx128_matmul_gf16_panel<Rows>(d0, d1, sp0_b, sp1_b, cols, num_active, sb, len, accumulate);
}

void avx128_matmul_gf16(PlaneRows dsts,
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
                avx128_zero_buf(pr_mut(dsts, 0u, r) + byte_begin, nbytes);
                avx128_zero_buf(pr_mut(dsts, 1u, r) + byte_begin, nbytes);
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
                avx128_matmul_gf16_run_panel<4>(d0, d1, sp0_b, sp1_b,
                                                mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                                num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                uint8_t* d0[2] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u)};
                uint8_t* d1[2] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u)};
                avx128_matmul_gf16_run_panel<2>(d0, d1, sp0_b, sp1_b,
                                                mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                                num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
                uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
                avx128_matmul_gf16_run_panel<1>(d0, d1, sp0_b, sp1_b,
                                                mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                                num_src, ccnt, sb, len, acc);
            }
            cb += ccnt;
        }
        sb += len;
    }
}

struct MatmulGf32SrcBatch {
    const uint8_t* p[4][kMatmulSrcBatch];
};

struct PreparedGf32Entry {
    uint32_t col;
    uint32_t raw_c;
    LocalTw32 tw;
    LocalTw16 tw16;
    uint8_t kind;  // 1=One, 2=GF8, 3=GF16, 4=GF32
    uint8_t c8;
};

CHEETAH_NOINLINE void avx128_matmul_gf32_row(uint8_t* d0,
                                             uint8_t* d1,
                                             uint8_t* d2,
                                             uint8_t* d3,
                                             const MatmulGf32SrcBatch* sp_b,
                                             const PreparedGf32Entry* entries,
                                             uint32_t num_active,
                                             size_t offset,
                                             size_t len,
                                             bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    size_t pos = 0u;
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        __m128i a0, a1, a2, a3;
        if (accumulate) {
            a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0 + cur));
            a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1 + cur));
            a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d2 + cur));
            a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d3 + cur));
        } else {
            a0 = _mm_setzero_si128();
            a1 = _mm_setzero_si128();
            a2 = _mm_setzero_si128();
            a3 = _mm_setzero_si128();
        }
        for (uint32_t ei = 0u; ei < num_active; ++ei) {
            const PreparedGf32Entry& ent = entries[ei];
            const uint32_t j = ent.col;
            const uint8_t* sp0 = sp_b->p[0][j] + cur;
            const uint8_t* sp1 = sp_b->p[1][j] + cur;
            const uint8_t* sp2 = sp_b->p[2][j] + cur;
            const uint8_t* sp3 = sp_b->p[3][j] + cur;
            if (ent.kind == 1u) {
                a0 = _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)));
                a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1)));
                a2 = _mm_xor_si128(a2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp2)));
                a3 = _mm_xor_si128(a3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp3)));
            } else if (ent.kind == 2u) {
                const uint8_t c8 = ent.c8;
                gf8_mac1_1tbl(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)), tbl_base,
                              c8, mask_0f);
                gf8_mac1_1tbl(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1)), tbl_base,
                              c8, mask_0f);
                gf8_mac1_1tbl(a2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp2)), tbl_base,
                              c8, mask_0f);
                gf8_mac1_1tbl(a3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp3)), tbl_base,
                              c8, mask_0f);
            } else if (ent.kind == 3u) {
                {
                    __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0));
                    __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1));
                    AVX128_PIN_XMM(s0);
                    AVX128_PIN_XMM(s1);
                    gf16_mac_1tbl(a0, a1, s0, s1, &ent.tw16, tbl_base, mask_0f);
                }
                {
                    __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp2));
                    __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp3));
                    AVX128_PIN_XMM(s2);
                    AVX128_PIN_XMM(s3);
                    gf16_mac_1tbl(a2, a3, s2, s3, &ent.tw16, tbl_base, mask_0f);
                }
            } else {
                const uint8_t* twk = ent.tw.k;
                {
                    __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0));
                    __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1));
                    AVX128_PIN_XMM(s0);
                    AVX128_PIN_XMM(s1);
                    AVX128_PIN_PTR(twk);
                    gf8_mac4_1tbl(a0, a1, a2, a3, s0, tbl_base, twk[0], mask_0f);
                    AVX128_PIN_PTR(twk);
                    gf8_mac2_1tbl(a0, a2, s1, tbl_base, twk[1], mask_0f);
                    AVX128_PIN_PTR(twk);
                    gf8_mac2_1tbl(a1, a3, _mm_xor_si128(s0, s1), tbl_base, twk[2], mask_0f);
                }
                {
                    __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp2));
                    __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp3));
                    AVX128_PIN_XMM(s2);
                    AVX128_PIN_XMM(s3);
                    AVX128_PIN_PTR(twk);
                    gf8_mac2_1tbl(a0, a1, s2, tbl_base, twk[3], mask_0f);
                    AVX128_PIN_PTR(twk);
                    gf8_mac1_1tbl(a0, s3, tbl_base, twk[4], mask_0f);
                    AVX128_PIN_PTR(twk);
                    gf8_mac1_1tbl(a1, _mm_xor_si128(s2, s3), tbl_base, twk[5], mask_0f);
                }
                {
                    __m128i sum0 = _mm_xor_si128(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp0)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp2)));
                    __m128i sum1 = _mm_xor_si128(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp1)),
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp3)));
                    AVX128_PIN_XMM(sum0);
                    AVX128_PIN_XMM(sum1);
                    gf32_mac_hi_m2(a2, a3, sum0, sum1, twk, tbl_base, mask_0f);
                }
            }
            AVX128_PIN_XMM(a0);
            AVX128_PIN_XMM(a1);
            AVX128_PIN_XMM(a2);
            AVX128_PIN_XMM(a3);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + cur), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + cur), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + cur), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + cur), a3);
    }
    AVX128_NO_VEC_LOOP
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint32_t acc = accumulate ? local_gf32_pack4(d0[cur], d1[cur], d2[cur], d3[cur]) : 0u;
        for (uint32_t ei = 0u; ei < num_active; ++ei) {
            const uint32_t j = entries[ei].col;
            const uint32_t xv = local_gf32_pack4(sp_b->p[0][j][cur], sp_b->p[1][j][cur],
                                                 sp_b->p[2][j][cur], sp_b->p[3][j][cur]);
            acc ^= gf32_mul_lut(xv, entries[ei].raw_c);
        }
        d0[cur] = static_cast<uint8_t>(acc & 0xFFu);
        d1[cur] = static_cast<uint8_t>((acc >> 8u) & 0xFFu);
        d2[cur] = static_cast<uint8_t>((acc >> 16u) & 0xFFu);
        d3[cur] = static_cast<uint8_t>(acc >> 24u);
    }
}

void avx128_matmul_gf32(PlaneRows dsts,
                        uint32_t num_dst,
                        ConstPlaneRows srcs,
                        uint32_t num_src,
                        const uint32_t* mat_row_major,
                        size_t byte_begin,
                        size_t byte_end,
                        bool accumulate) noexcept {
    if (byte_begin >= byte_end || num_dst == 0u) return;
    if (num_src == 0u) {
        if (!accumulate) {
            const size_t nbytes = byte_end - byte_begin;
            for (uint32_t r = 0u; r < num_dst; ++r) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    avx128_zero_buf(pr_mut(dsts, q, r) + byte_begin, nbytes);
                }
            }
        }
        return;
    }
    constexpr size_t kSlab = 256u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t ccnt = min_u32(kMatmulSrcBatch, num_src - cb);
            const bool acc = accumulate || (cb > 0u);
            MatmulGf32SrcBatch sp_b;
            for (uint32_t j = 0u; j < ccnt; ++j) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    sp_b.p[q][j] = pr_const(srcs, q, cb + j);
                }
            }
            for (uint32_t r = 0u; r < num_dst; ++r) {
                const uint32_t* mrow = mat_row_major + static_cast<size_t>(r) * num_src + cb;
                PreparedGf32Entry entries[kMatmulSrcBatch];
                uint32_t num_active = 0u;
                for (uint32_t j = 0u; j < ccnt; ++j) {
                    const uint32_t c = mrow[j];
                    if (c == 0u) continue;
                    PreparedGf32Entry& ent = entries[num_active++];
                    ent.col = j;
                    ent.raw_c = c;
                    ent.c8 = 0u;
                    if (c == 1u) {
                        ent.kind = 1u;
                    } else if ((c >> 8u) == 0u) {
                        ent.kind = 2u;
                        ent.c8 = static_cast<uint8_t>(c);
                    } else if ((c >> 16u) == 0u) {
                        ent.kind = 3u;
                        ent.tw16 = make_local_tw16(static_cast<uint16_t>(c));
                    } else {
                        ent.kind = 4u;
                        ent.tw = make_local_tw32(c);
                    }
                }
                uint8_t* d0 = pr_mut(dsts, 0u, r);
                uint8_t* d1 = pr_mut(dsts, 1u, r);
                uint8_t* d2 = pr_mut(dsts, 2u, r);
                uint8_t* d3 = pr_mut(dsts, 3u, r);
                if (num_active == 0u) {
                    if (!acc) {
                        avx128_zero_buf(d0 + sb, len);
                        avx128_zero_buf(d1 + sb, len);
                        avx128_zero_buf(d2 + sb, len);
                        avx128_zero_buf(d3 + sb, len);
                    }
                    continue;
                }
                avx128_matmul_gf32_row(d0, d1, d2, d3, &sp_b, entries, num_active, sb, len, acc);
            }
            cb += ccnt;
        }
        sb += len;
    }
}

// ============================================================================
// 5. Full LCH / PhiLCH FFT & IFFT (Subfield-Collapsed + Fused R8/R4 + L2 Slab)
// ============================================================================

void gf8_stages_fwd_slab(uint8_t* p0,
                         size_t row_stride,
                         uint32_t num_rows,
                         uint32_t st_lo,
                         uint32_t st_hi,
                         uint32_t shift32,
                         size_t sb,
                         size_t len) noexcept {
    int32_t st = static_cast<int32_t>(st_hi);
    const int32_t lo_i = static_cast<int32_t>(st_lo);
    while (st - lo_i + 1 >= 3 && st - lo_i + 1 != 4) {
        const uint32_t s0 = static_cast<uint32_t>(st - 2);
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 3u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint8_t d_m = static_cast<uint8_t>(kLocalTower.s_basis[s0 + 1u][s0 + 2u]);
        const uint8_t d_l1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        const uint8_t d_l2 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 2u]);
        uint32_t cur2 = eval_s_32(s0 + 2u, shift32);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del2[kLocalFftDim];
        uint32_t del1[kLocalFftDim];
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0 + 2u, s0 + 3u, del2);
        init_ctz_deltas(s0 + 1u, s0 + 3u, del1);
        init_ctz_deltas(s0, s0 + 3u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            alignas(8) uint8_t tw7[8];
            tw7[0] = static_cast<uint8_t>(cur2);
            tw7[1] = static_cast<uint8_t>(cur1);
            tw7[2] = static_cast<uint8_t>(tw7[1] ^ d_m);
            tw7[3] = static_cast<uint8_t>(cur0);
            tw7[4] = static_cast<uint8_t>(tw7[3] ^ d_l1);
            tw7[5] = static_cast<uint8_t>(tw7[3] ^ d_l2);
            tw7[6] = static_cast<uint8_t>(tw7[4] ^ d_l2);
            tw7[7] = 0u;
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                avx128_gf8_r8_fwd(p0 + static_cast<size_t>(base + j) * row_stride + sb, row_step,
                                  tw7, len);
            }
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur2 ^= del2[k];
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st -= 3;
    }
    while (st - lo_i + 1 >= 2) {
        const uint32_t s0 = static_cast<uint32_t>(st - 1);
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 2u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint8_t d_l1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del1[kLocalFftDim];
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint8_t tw02 = static_cast<uint8_t>(cur1);
            const uint8_t tw01 = static_cast<uint8_t>(cur0);
            const uint8_t tw23 = static_cast<uint8_t>(tw01 ^ d_l1);
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* ptr = p0 + static_cast<size_t>(base + j) * row_stride + sb;
                avx128_gf8_r4_fwd(ptr, ptr + row_step, ptr + 2u * row_step, ptr + 3u * row_step,
                                  len, tw02, tw01, tw23);
            }
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st -= 2;
    }
    if (st == lo_i) {
        const uint32_t s0 = static_cast<uint32_t>(lo_i);
        const uint32_t half = uint32_t{1u} << s0;
        const uint32_t step = half << 1u;
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint8_t w = static_cast<uint8_t>(cur0);
            for (uint32_t j = 0u; j < half; ++j) {
                avx128_bfly_r2_fwd_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                       p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                       w, len);
            }
            if (num_rows - base > step) {
                cur0 ^= del0[ctz32_local(g + 1u)];
            }
        }
    }
}

void gf8_stages_inv_slab(uint8_t* p0,
                         size_t row_stride,
                         uint32_t num_rows,
                         uint32_t st_lo,
                         uint32_t st_hi,
                         uint32_t shift32,
                         size_t sb,
                         size_t len) noexcept {
    uint32_t st = st_lo;
    while (st + 2u <= st_hi && (st_hi - st + 1u) != 4u) {
        const uint32_t s0 = st;
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 3u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint8_t d_m = static_cast<uint8_t>(kLocalTower.s_basis[s0 + 1u][s0 + 2u]);
        const uint8_t d_l1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        const uint8_t d_l2 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 2u]);
        uint32_t cur2 = eval_s_32(s0 + 2u, shift32);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del2[kLocalFftDim];
        uint32_t del1[kLocalFftDim];
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0 + 2u, s0 + 3u, del2);
        init_ctz_deltas(s0 + 1u, s0 + 3u, del1);
        init_ctz_deltas(s0, s0 + 3u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            alignas(8) uint8_t tw7[8];
            tw7[0] = static_cast<uint8_t>(cur2);
            tw7[1] = static_cast<uint8_t>(cur1);
            tw7[2] = static_cast<uint8_t>(tw7[1] ^ d_m);
            tw7[3] = static_cast<uint8_t>(cur0);
            tw7[4] = static_cast<uint8_t>(tw7[3] ^ d_l1);
            tw7[5] = static_cast<uint8_t>(tw7[3] ^ d_l2);
            tw7[6] = static_cast<uint8_t>(tw7[4] ^ d_l2);
            tw7[7] = 0u;
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                avx128_gf8_r8_inv(p0 + static_cast<size_t>(base + j) * row_stride + sb, row_step,
                                  tw7, len);
            }
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur2 ^= del2[k];
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st += 3u;
    }
    while (st + 1u <= st_hi) {
        const uint32_t s0 = st;
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 2u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint8_t d_l1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del1[kLocalFftDim];
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint8_t tw02 = static_cast<uint8_t>(cur1);
            const uint8_t tw01 = static_cast<uint8_t>(cur0);
            const uint8_t tw23 = static_cast<uint8_t>(tw01 ^ d_l1);
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* ptr = p0 + static_cast<size_t>(base + j) * row_stride + sb;
                avx128_gf8_r4_inv(ptr, ptr + row_step, ptr + 2u * row_step, ptr + 3u * row_step,
                                  len, tw02, tw01, tw23);
            }
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st += 2u;
    }
    if (st == st_hi) {
        const uint32_t s0 = st;
        const uint32_t half = uint32_t{1u} << s0;
        const uint32_t step = half << 1u;
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint8_t w = static_cast<uint8_t>(cur0);
            for (uint32_t j = 0u; j < half; ++j) {
                avx128_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                       p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                       w, len);
            }
            if (num_rows - base > step) {
                cur0 ^= del0[ctz32_local(g + 1u)];
            }
        }
    }
}

void gf16_stages_fwd_slab(uint8_t* p0,
                          uint8_t* p1,
                          size_t row_stride,
                          uint32_t num_rows,
                          uint32_t st_lo,
                          uint32_t st_hi,
                          uint32_t shift32,
                          size_t sb,
                          size_t len) noexcept {
    int32_t st = static_cast<int32_t>(st_hi);
    const int32_t lo_i = static_cast<int32_t>(st_lo);
    while (st - lo_i + 1 >= 2) {
        const uint32_t s0 = static_cast<uint32_t>(st - 1);
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 2u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint16_t d_l1 = static_cast<uint16_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del1[kLocalFftDim];
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint16_t tw02 = static_cast<uint16_t>(cur1);
            const uint16_t tw01 = static_cast<uint16_t>(cur0);
            const uint16_t tw23 = static_cast<uint16_t>(tw01 ^ d_l1);
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                avx128_gf16_r4_fwd(p0 + off, p1 + off, row_step, tw02, tw01, tw23, len);
            }
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st -= 2;
    }
    if (st == lo_i) {
        const uint32_t s0 = static_cast<uint32_t>(lo_i);
        const uint32_t half = uint32_t{1u} << s0;
        const uint32_t step = half << 1u;
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint16_t w = static_cast<uint16_t>(cur0);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * row_stride + sb;
                avx128_bfly_r2_fwd_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
            }
            if (num_rows - base > step) {
                cur0 ^= del0[ctz32_local(g + 1u)];
            }
        }
    }
}

void gf16_stages_inv_slab(uint8_t* p0,
                          uint8_t* p1,
                          size_t row_stride,
                          uint32_t num_rows,
                          uint32_t st_lo,
                          uint32_t st_hi,
                          uint32_t shift32,
                          size_t sb,
                          size_t len) noexcept {
    uint32_t st = st_lo;
    while (st + 1u <= st_hi) {
        const uint32_t s0 = st;
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 2u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint16_t d_l1 = static_cast<uint16_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del1[kLocalFftDim];
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint16_t tw02 = static_cast<uint16_t>(cur1);
            const uint16_t tw01 = static_cast<uint16_t>(cur0);
            const uint16_t tw23 = static_cast<uint16_t>(tw01 ^ d_l1);
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                avx128_gf16_r4_inv(p0 + off, p1 + off, row_step, tw02, tw01, tw23, len);
            }
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st += 2u;
    }
    if (st == st_hi) {
        const uint32_t s0 = st;
        const uint32_t half = uint32_t{1u} << s0;
        const uint32_t step = half << 1u;
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del0[kLocalFftDim];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint16_t w = static_cast<uint16_t>(cur0);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * row_stride + sb;
                avx128_bfly_r2_inv_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
            }
            if (num_rows - base > step) {
                cur0 ^= del0[ctz32_local(g + 1u)];
            }
        }
    }
}

void gf32_stage_r2_fwd_slab(const PlaneSlab& slab,
                            uint32_t num_rows,
                            uint32_t st,
                            uint32_t shift32,
                            size_t sb,
                            size_t len) noexcept {
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t step = half << 1u;
    uint32_t cur0 = eval_s_32(st, shift32);
    uint32_t del0[kLocalFftDim];
    init_ctz_deltas(st, st + 1u, del0);
    for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
        const uint32_t w = cur0;
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_bfly_r2_fwd_gf32_slab(slab, ox, slab, oy, w, len);
        }
        if (num_rows - base > step) {
            cur0 ^= del0[ctz32_local(g + 1u)];
        }
    }
}

void gf32_stage_r2_inv_slab(const PlaneSlab& slab,
                            uint32_t num_rows,
                            uint32_t st,
                            uint32_t shift32,
                            size_t sb,
                            size_t len) noexcept {
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t step = half << 1u;
    uint32_t cur0 = eval_s_32(st, shift32);
    uint32_t del0[kLocalFftDim];
    init_ctz_deltas(st, st + 1u, del0);
    for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
        const uint32_t w = cur0;
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
        }
        if (num_rows - base > step) {
            cur0 ^= del0[ctz32_local(g + 1u)];
        }
    }
}

void phi16_stage_range_fwd_slab(const PlaneSlab& slab,
                                uint32_t dim,
                                uint32_t st_lo,
                                uint32_t st_hi,
                                uint32_t shift32,
                                size_t sb,
                                size_t len) noexcept {
    const uint32_t num_rows = uint32_t{1u} << dim;
    int32_t cur = static_cast<int32_t>(st_hi);
    const int32_t lo_i = static_cast<int32_t>(st_lo);
    while (cur >= lo_i) {
        const Tier t = stage_tier_32(static_cast<uint32_t>(cur), shift32, dim);
        int32_t run_lo = cur;
        while (run_lo > lo_i &&
               stage_tier_32(static_cast<uint32_t>(run_lo - 1), shift32, dim) == t) {
            --run_lo;
        }
        if (t == Tier::Tier8) {
            gf8_stages_fwd_slab(slab.p[0], slab.row_stride, num_rows,
                                static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur), shift32,
                                sb, len);
            gf8_stages_fwd_slab(slab.p[1], slab.row_stride, num_rows,
                                static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur), shift32,
                                sb, len);
        } else {
            gf16_stages_fwd_slab(slab.p[0], slab.p[1], slab.row_stride, num_rows,
                                 static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur),
                                 shift32, sb, len);
        }
        cur = run_lo - 1;
    }
}

void phi16_stage_range_inv_slab(const PlaneSlab& slab,
                                uint32_t dim,
                                uint32_t st_lo,
                                uint32_t st_hi,
                                uint32_t shift32,
                                size_t sb,
                                size_t len) noexcept {
    const uint32_t num_rows = uint32_t{1u} << dim;
    uint32_t cur = st_lo;
    while (cur <= st_hi) {
        const Tier t = stage_tier_32(cur, shift32, dim);
        uint32_t run_hi = cur;
        while (run_hi < st_hi && stage_tier_32(run_hi + 1u, shift32, dim) == t) {
            ++run_hi;
        }
        if (t == Tier::Tier8) {
            gf8_stages_inv_slab(slab.p[0], slab.row_stride, num_rows, cur, run_hi, shift32, sb,
                                len);
            gf8_stages_inv_slab(slab.p[1], slab.row_stride, num_rows, cur, run_hi, shift32, sb,
                                len);
        } else {
            gf16_stages_inv_slab(slab.p[0], slab.p[1], slab.row_stride, num_rows, cur, run_hi,
                                 shift32, sb, len);
        }
        cur = run_hi + 1u;
    }
}

void phi32_stage_range_fwd_slab(const PlaneSlab& slab,
                                uint32_t dim,
                                uint32_t st_lo,
                                uint32_t st_hi,
                                uint32_t shift32,
                                size_t sb,
                                size_t len) noexcept {
    const uint32_t num_rows = uint32_t{1u} << dim;
    int32_t cur = static_cast<int32_t>(st_hi);
    const int32_t lo_i = static_cast<int32_t>(st_lo);
    while (cur >= lo_i) {
        const Tier t = stage_tier_32(static_cast<uint32_t>(cur), shift32, dim);
        int32_t run_lo = cur;
        while (run_lo > lo_i &&
               stage_tier_32(static_cast<uint32_t>(run_lo - 1), shift32, dim) == t) {
            --run_lo;
        }
        if (t == Tier::Tier8) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                gf8_stages_fwd_slab(slab.p[q], slab.row_stride, num_rows,
                                    static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur),
                                    shift32, sb, len);
            }
        } else if (t == Tier::Tier16) {
            gf16_stages_fwd_slab(slab.p[0], slab.p[1], slab.row_stride, num_rows,
                                 static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur),
                                 shift32, sb, len);
            gf16_stages_fwd_slab(slab.p[2], slab.p[3], slab.row_stride, num_rows,
                                 static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur),
                                 shift32, sb, len);
        } else {
            for (int32_t s = cur; s >= run_lo; --s) {
                gf32_stage_r2_fwd_slab(slab, num_rows, static_cast<uint32_t>(s), shift32, sb, len);
            }
        }
        cur = run_lo - 1;
    }
}

void phi32_stage_range_inv_slab(const PlaneSlab& slab,
                                uint32_t dim,
                                uint32_t st_lo,
                                uint32_t st_hi,
                                uint32_t shift32,
                                size_t sb,
                                size_t len) noexcept {
    const uint32_t num_rows = uint32_t{1u} << dim;
    uint32_t cur = st_lo;
    while (cur <= st_hi) {
        const Tier t = stage_tier_32(cur, shift32, dim);
        uint32_t run_hi = cur;
        while (run_hi < st_hi && stage_tier_32(run_hi + 1u, shift32, dim) == t) {
            ++run_hi;
        }
        if (t == Tier::Tier8) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                gf8_stages_inv_slab(slab.p[q], slab.row_stride, num_rows, cur, run_hi, shift32, sb,
                                    len);
            }
        } else if (t == Tier::Tier16) {
            gf16_stages_inv_slab(slab.p[0], slab.p[1], slab.row_stride, num_rows, cur, run_hi,
                                 shift32, sb, len);
            gf16_stages_inv_slab(slab.p[2], slab.p[3], slab.row_stride, num_rows, cur, run_hi,
                                 shift32, sb, len);
        } else {
            for (uint32_t s = cur; s <= run_hi; ++s) {
                gf32_stage_r2_inv_slab(slab, num_rows, s, shift32, sb, len);
            }
        }
        cur = run_hi + 1u;
    }
}

void fft_gf8_slab(uint8_t* p0,
                  size_t row_stride,
                  uint32_t log_n,
                  uint8_t shift,
                  size_t sb,
                  size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    if (log_n > 6u) {
        gf8_stages_fwd_slab(p0, row_stride, n, 5u, log_n - 1u, shift32, sb, len);
        for (uint32_t blk5 = 0u; blk5 < n; blk5 += 32u) {
            const uint8_t sh5 = static_cast<uint8_t>(shift ^ kLocalTower.omega8[blk5]);
            uint8_t* bp = p0 + static_cast<size_t>(blk5) * row_stride;
            for (size_t off = 0u; off < len;) {
                const size_t sub_len = min_sz(size_t{1024u}, len - off);
                gf8_stages_fwd_slab(bp, row_stride, 32u, 0u, 4u, static_cast<uint32_t>(sh5),
                                    sb + off, sub_len);
                off += sub_len;
            }
        }
        return;
    }
    gf8_stages_fwd_slab(p0, row_stride, n, 0u, log_n - 1u, shift32, sb, len);
}

void ifft_gf8_slab(uint8_t* p0,
                   size_t row_stride,
                   uint32_t log_n,
                   uint8_t shift,
                   size_t sb,
                   size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    if (log_n > 6u) {
        for (uint32_t blk5 = 0u; blk5 < n; blk5 += 32u) {
            const uint8_t sh5 = static_cast<uint8_t>(shift ^ kLocalTower.omega8[blk5]);
            uint8_t* bp = p0 + static_cast<size_t>(blk5) * row_stride;
            for (size_t off = 0u; off < len;) {
                const size_t sub_len = min_sz(size_t{1024u}, len - off);
                gf8_stages_inv_slab(bp, row_stride, 32u, 0u, 4u, static_cast<uint32_t>(sh5),
                                    sb + off, sub_len);
                off += sub_len;
            }
        }
        gf8_stages_inv_slab(p0, row_stride, n, 5u, log_n - 1u, shift32, sb, len);
        return;
    }
    gf8_stages_inv_slab(p0, row_stride, n, 0u, log_n - 1u, shift32, sb, len);
}

void fft_gf16_slab(const PlaneSlab& slab,
                   uint32_t log_n,
                   uint16_t shift,
                   size_t sb,
                   size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    if (log_n <= 8u) {
        phi16_stage_range_fwd_slab(slab, log_n, 0u, log_n - 1u, shift32, sb, len);
        return;
    }
    phi16_stage_range_fwd_slab(slab, log_n, 8u, log_n - 1u, shift32, sb, len);
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t blk = 0u; blk < n; blk += 256u) {
        const uint32_t sub_shift =
            shift32 ^ static_cast<uint32_t>(local_omega16(static_cast<uint16_t>(blk)));
        phi16_stage_range_fwd_slab(slab_off(slab, blk), 8u, 0u, 7u, sub_shift, sb, len);
    }
}

void ifft_gf16_slab(const PlaneSlab& slab,
                    uint32_t log_n,
                    uint16_t shift,
                    size_t sb,
                    size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    if (log_n <= 8u) {
        phi16_stage_range_inv_slab(slab, log_n, 0u, log_n - 1u, shift32, sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t blk = 0u; blk < n; blk += 256u) {
        const uint32_t sub_shift =
            shift32 ^ static_cast<uint32_t>(local_omega16(static_cast<uint16_t>(blk)));
        phi16_stage_range_inv_slab(slab_off(slab, blk), 8u, 0u, 7u, sub_shift, sb, len);
    }
    phi16_stage_range_inv_slab(slab, log_n, 8u, log_n - 1u, shift32, sb, len);
}

void fft_gf32_slab(const PlaneSlab& slab,
                   uint32_t log_n,
                   uint32_t shift,
                   size_t sb,
                   size_t len) noexcept {
    if (log_n == 0u) return;
    if (log_n <= 8u) {
        phi32_stage_range_fwd_slab(slab, log_n, 0u, log_n - 1u, shift, sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n > 16u) {
        phi32_stage_range_fwd_slab(slab, log_n, 16u, log_n - 1u, shift, sb, len);
    }
    const uint32_t mid_dim = (log_n < 16u) ? log_n : 16u;
    const uint32_t blk16_step = uint32_t{1u} << mid_dim;
    for (uint32_t blk16 = 0u; blk16 < n; blk16 += blk16_step) {
        const uint32_t sub_shift16 = shift ^ local_omega32(blk16);
        phi32_stage_range_fwd_slab(slab_off(slab, blk16), mid_dim, 8u, mid_dim - 1u, sub_shift16,
                                   sb, len);
        for (uint32_t blk8 = 0u; blk8 < blk16_step; blk8 += 256u) {
            const uint32_t sub_shift8 = sub_shift16 ^ local_omega32(blk8);
            phi32_stage_range_fwd_slab(slab_off(slab, blk16 + blk8), 8u, 0u, 7u, sub_shift8, sb,
                                       len);
        }
    }
}

void ifft_gf32_slab(const PlaneSlab& slab,
                    uint32_t log_n,
                    uint32_t shift,
                    size_t sb,
                    size_t len) noexcept {
    if (log_n == 0u) return;
    if (log_n <= 8u) {
        phi32_stage_range_inv_slab(slab, log_n, 0u, log_n - 1u, shift, sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t mid_dim = (log_n < 16u) ? log_n : 16u;
    const uint32_t blk16_step = uint32_t{1u} << mid_dim;
    for (uint32_t blk16 = 0u; blk16 < n; blk16 += blk16_step) {
        const uint32_t sub_shift16 = shift ^ local_omega32(blk16);
        for (uint32_t blk8 = 0u; blk8 < blk16_step; blk8 += 256u) {
            const uint32_t sub_shift8 = sub_shift16 ^ local_omega32(blk8);
            phi32_stage_range_inv_slab(slab_off(slab, blk16 + blk8), 8u, 0u, 7u, sub_shift8, sb,
                                       len);
        }
        phi32_stage_range_inv_slab(slab_off(slab, blk16), mid_dim, 8u, mid_dim - 1u, sub_shift16,
                                   sb, len);
    }
    if (log_n > 16u) {
        phi32_stage_range_inv_slab(slab, log_n, 16u, log_n - 1u, shift, sb, len);
    }
}

void gf8_top_oop_pass(uint8_t* dst,
                      size_t dst_stride,
                      const uint8_t* src,
                      size_t src_stride,
                      uint32_t log_n,
                      uint32_t pass,
                      uint32_t shift32,
                      size_t sb,
                      size_t len) noexcept {
    if (pass == 3u) {
        const uint32_t s0 = log_n - 3u;
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const size_t dst_step = static_cast<size_t>(stride_rows) * dst_stride;
        const size_t src_step = static_cast<size_t>(stride_rows) * src_stride;
        const uint8_t d_m = static_cast<uint8_t>(kLocalTower.s_basis[s0 + 1u][s0 + 2u]);
        const uint8_t d_l1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        const uint8_t d_l2 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 2u]);
        alignas(8) uint8_t tw7[8];
        tw7[0] = static_cast<uint8_t>(eval_s_32(s0 + 2u, shift32));
        tw7[1] = static_cast<uint8_t>(eval_s_32(s0 + 1u, shift32));
        tw7[2] = static_cast<uint8_t>(tw7[1] ^ d_m);
        tw7[3] = static_cast<uint8_t>(eval_s_32(s0, shift32));
        tw7[4] = static_cast<uint8_t>(tw7[3] ^ d_l1);
        tw7[5] = static_cast<uint8_t>(tw7[3] ^ d_l2);
        tw7[6] = static_cast<uint8_t>(tw7[4] ^ d_l2);
        tw7[7] = 0u;
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            avx128_gf8_r8_fwd_oop(dst + static_cast<size_t>(j) * dst_stride + sb, dst_step,
                                  src + static_cast<size_t>(j) * src_stride + sb, src_step, tw7,
                                  len);
        }
    } else if (pass == 2u) {
        const uint32_t s0 = log_n - 2u;
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const size_t dst_step = static_cast<size_t>(stride_rows) * dst_stride;
        const size_t src_step = static_cast<size_t>(stride_rows) * src_stride;
        const uint8_t tw02 = static_cast<uint8_t>(eval_s_32(s0 + 1u, shift32));
        const uint8_t tw01 = static_cast<uint8_t>(eval_s_32(s0, shift32));
        const uint8_t tw23 =
            static_cast<uint8_t>(tw01 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]));
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            avx128_gf8_r4_fwd_oop(dst + static_cast<size_t>(j) * dst_stride + sb, dst_step,
                                  src + static_cast<size_t>(j) * src_stride + sb, src_step, len,
                                  tw02, tw01, tw23);
        }
    } else {
        const uint32_t s0 = log_n - 1u;
        const uint32_t half = uint32_t{1u} << s0;
        const uint8_t w = static_cast<uint8_t>(eval_s_32(s0, shift32));
        for (uint32_t j = 0u; j < half; ++j) {
            avx128_bfly_r2_fwd_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                       dst + static_cast<size_t>(j + half) * dst_stride + sb,
                                       src + static_cast<size_t>(j) * src_stride + sb,
                                       src + static_cast<size_t>(j + half) * src_stride + sb, w,
                                       len);
        }
    }
}

void gf16_top_oop_pass(uint8_t* dst0,
                       uint8_t* dst1,
                       size_t dst_stride,
                       const uint8_t* src0,
                       const uint8_t* src1,
                       size_t src_stride,
                       uint32_t log_n,
                       uint32_t pass,
                       uint32_t shift32,
                       size_t sb,
                       size_t len) noexcept {
    if (pass == 2u) {
        const uint32_t s0 = log_n - 2u;
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const size_t dst_step = static_cast<size_t>(stride_rows) * dst_stride;
        const size_t src_step = static_cast<size_t>(stride_rows) * src_stride;
        const uint16_t tw02 = static_cast<uint16_t>(eval_s_32(s0 + 1u, shift32));
        const uint16_t tw01 = static_cast<uint16_t>(eval_s_32(s0, shift32));
        const uint16_t tw23 =
            static_cast<uint16_t>(tw01 ^ static_cast<uint16_t>(kLocalTower.s_basis[s0][s0 + 1u]));
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            const size_t od = static_cast<size_t>(j) * dst_stride + sb;
            const size_t os = static_cast<size_t>(j) * src_stride + sb;
            avx128_gf16_r4_fwd_oop(dst0 + od, dst1 + od, dst_step, src0 + os, src1 + os, src_step,
                                   tw02, tw01, tw23, len);
        }
    } else {
        const uint32_t s0 = log_n - 1u;
        const uint32_t half = uint32_t{1u} << s0;
        const uint16_t w = static_cast<uint16_t>(eval_s_32(s0, shift32));
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * dst_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * dst_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src_stride + sb;
            avx128_bfly_r2_fwd_oop_gf16(dst0 + odx, dst1 + odx, dst0 + ody, dst1 + ody, src0 + osx,
                                        src1 + osx, src0 + osy, src1 + osy, w, len);
        }
    }
}

void fft_gf8_oop_slab(uint8_t* dst,
                      size_t dst_stride,
                      const uint8_t* src,
                      size_t src_stride,
                      uint32_t log_n,
                      uint8_t shift,
                      size_t sb,
                      size_t len) noexcept {
    if (dst == src && dst_stride == src_stride) {
        fft_gf8_slab(dst, dst_stride, log_n, shift, sb, len);
        return;
    }
    if (log_n == 0u) {
        safe_copy(dst + sb, src + sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    if (log_n > 6u) {
        const uint32_t top_cnt = log_n - 5u;
        const uint32_t pass = (top_cnt >= 3u && top_cnt != 4u) ? 3u : (top_cnt >= 2u ? 2u : 1u);
        gf8_top_oop_pass(dst, dst_stride, src, src_stride, log_n, pass, shift32, sb, len);
        if (log_n - pass > 5u) {
            gf8_stages_fwd_slab(dst, dst_stride, n, 5u, log_n - pass - 1u, shift32, sb, len);
        }
        // Same 1024 B (32 rows x 1 KiB = 32 KiB) L1d sub-block as the in-place fft_gf8_slab.
        for (uint32_t blk5 = 0u; blk5 < n; blk5 += 32u) {
            const uint8_t sh5 = static_cast<uint8_t>(shift ^ kLocalTower.omega8[blk5]);
            uint8_t* bp = dst + static_cast<size_t>(blk5) * dst_stride;
            for (size_t off = 0u; off < len;) {
                const size_t sub_len = min_sz(size_t{1024u}, len - off);
                gf8_stages_fwd_slab(bp, dst_stride, 32u, 0u, 4u, static_cast<uint32_t>(sh5),
                                    sb + off, sub_len);
                off += sub_len;
            }
        }
        return;
    }
    const uint32_t pass = (log_n >= 3u && log_n != 4u) ? 3u : (log_n >= 2u ? 2u : 1u);
    gf8_top_oop_pass(dst, dst_stride, src, src_stride, log_n, pass, shift32, sb, len);
    if (log_n > pass) {
        gf8_stages_fwd_slab(dst, dst_stride, n, 0u, log_n - pass - 1u, shift32, sb, len);
    }
}

void fft_gf16_l3(const PlaneSlab& slab,
                 uint32_t log_n,
                 uint16_t shift,
                 size_t byte_begin,
                 size_t byte_end) noexcept;
void fft_gf32_l3(const PlaneSlab& slab,
                 uint32_t log_n,
                 uint32_t shift,
                 size_t byte_begin,
                 size_t byte_end) noexcept;

// Out-of-place forward transforms reuse the in-place 3-level L3 / L2 policy (16 MiB target;
// 64 B GF32 / 256 B GF16 chunk floor): the top OOP pass + remaining top stages run per L3
// chunk, then the dim-12 (GF16) / dim-16 -> 12 (GF32) blocks continue through
// fft_gf{16,32}_l3 over that same chunk.
void fft_gf16_oop_slab(const PlaneSlab& dst,
                       const ConstPlaneSlab& src,
                       uint32_t log_n,
                       uint16_t shift,
                       size_t sb,
                       size_t len) noexcept {
    if (dst.p[0] == src.p[0] && dst.p[1] == src.p[1] && dst.row_stride == src.row_stride) {
        fft_gf16_l3(dst, log_n, shift, sb, sb + len);
        return;
    }
    if (log_n == 0u) {
        safe_copy(dst.p[0] + sb, src.p[0] + sb, len);
        safe_copy(dst.p[1] + sb, src.p[1] + sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    if (log_n > 8u) {
        const uint32_t split = (log_n > 12u) ? 12u : 8u;
        const uint32_t top_cnt = log_n - split;
        const uint32_t pass = (top_cnt >= 3u && top_cnt != 4u) ? 3u : (top_cnt >= 2u ? 2u : 1u);
        const uint32_t blk_step = uint32_t{1u} << split;
        const size_t l3_step = choose_l3_slab_bytes(n, 2u);
        const size_t top_step = choose_slab_bytes(n, 1u);
        const size_t end = sb + len;
        for (size_t l3_sb = sb; l3_sb < end;) {
            const size_t l3_end = l3_sb + min_sz(l3_step, end - l3_sb);
            for (uint32_t q = 0u; q < 2u; ++q) {
                for (size_t s = l3_sb; s < l3_end;) {
                    const size_t l = min_sz(top_step, l3_end - s);
                    gf8_top_oop_pass(dst.p[q], dst.row_stride, src.p[q], src.row_stride, log_n,
                                     pass, shift32, s, l);
                    if (log_n - pass > split) {
                        gf8_stages_fwd_slab(dst.p[q], dst.row_stride, n, split, log_n - pass - 1u,
                                            shift32, s, l);
                    }
                    s += l;
                }
            }
            for (uint32_t blk = 0u; blk < n; blk += blk_step) {
                const uint16_t sub_shift =
                    static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
                fft_gf16_l3(slab_off(dst, blk), split, sub_shift, l3_sb, l3_end);
            }
            l3_sb = l3_end;
        }
        return;
    }
    const uint32_t st_hi = log_n - 1u;
    const Tier t = stage_tier_32(st_hi, shift32, log_n);
    uint32_t run_lo = st_hi;
    while (run_lo > 0u && stage_tier_32(run_lo - 1u, shift32, log_n) == t) {
        --run_lo;
    }
    const uint32_t run_len = log_n - run_lo;
    uint32_t pass = 1u;
    if (t == Tier::Tier8) {
        pass = (run_len >= 3u && run_len != 4u) ? 3u : (run_len >= 2u ? 2u : 1u);
        gf8_top_oop_pass(dst.p[0], dst.row_stride, src.p[0], src.row_stride, log_n, pass, shift32,
                         sb, len);
        gf8_top_oop_pass(dst.p[1], dst.row_stride, src.p[1], src.row_stride, log_n, pass, shift32,
                         sb, len);
    } else {
        pass = (run_len >= 2u) ? 2u : 1u;
        gf16_top_oop_pass(dst.p[0], dst.p[1], dst.row_stride, src.p[0], src.p[1], src.row_stride,
                          log_n, pass, shift32, sb, len);
    }
    if (log_n > pass) {
        phi16_stage_range_fwd_slab(dst, log_n, 0u, log_n - pass - 1u, shift32, sb, len);
    }
}

void fft_gf32_oop_slab(const PlaneSlab& dst,
                       const ConstPlaneSlab& src,
                       uint32_t log_n,
                       uint32_t shift,
                       size_t sb,
                       size_t len) noexcept {
    if (dst.p[0] == src.p[0] && dst.p[1] == src.p[1] && dst.p[2] == src.p[2] &&
        dst.p[3] == src.p[3] && dst.row_stride == src.row_stride) {
        fft_gf32_l3(dst, log_n, shift, sb, sb + len);
        return;
    }
    if (log_n == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) safe_copy(dst.p[q] + sb, src.p[q] + sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    // Same split policy as fft_gf32_l3 (16 -> 12 -> 8), so log_n = 16 continues at dim 12.
    const uint32_t split = (log_n > 16u) ? 16u : (log_n > 12u ? 12u : (log_n > 8u ? 8u : 0u));
    const uint32_t st_hi = log_n - 1u;
    const Tier t = stage_tier_32(st_hi, shift, log_n);
    uint32_t run_lo = st_hi;
    while (run_lo > split && stage_tier_32(run_lo - 1u, shift, log_n) == t) {
        --run_lo;
    }
    const uint32_t run_len = log_n - run_lo;
    uint32_t pass = 1u;
    if (t == Tier::Tier8) {
        pass = (run_len >= 3u && run_len != 4u) ? 3u : (run_len >= 2u ? 2u : 1u);
    } else if (t == Tier::Tier16) {
        pass = (run_len >= 2u) ? 2u : 1u;
    }
    const size_t end = sb + len;
    size_t l3_step = len;
    size_t top_step = len;
    if (split > 0u) {
        const Tier top_tier = stage_tier_32(split, shift, log_n);
        const uint32_t top_planes =
            (top_tier == Tier::Tier8) ? 1u : (top_tier == Tier::Tier16 ? 2u : 4u);
        l3_step = choose_l3_slab_bytes(n, 4u);
        top_step = choose_slab_bytes(n, top_planes);
    }
    const uint32_t half = n >> 1u;
    const uint32_t w_top = eval_s_32(st_hi, shift);
    for (size_t l3_sb = sb; l3_sb < end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, end - l3_sb);
        for (size_t s = l3_sb; s < l3_end;) {
            const size_t l = min_sz(top_step, l3_end - s);
            if (t == Tier::Tier8) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    gf8_top_oop_pass(dst.p[q], dst.row_stride, src.p[q], src.row_stride, log_n,
                                     pass, shift, s, l);
                }
            } else if (t == Tier::Tier16) {
                gf16_top_oop_pass(dst.p[0], dst.p[1], dst.row_stride, src.p[0], src.p[1],
                                  src.row_stride, log_n, pass, shift, s, l);
                gf16_top_oop_pass(dst.p[2], dst.p[3], dst.row_stride, src.p[2], src.p[3],
                                  src.row_stride, log_n, pass, shift, s, l);
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t odx = static_cast<size_t>(j) * dst.row_stride + s;
                    const size_t ody = static_cast<size_t>(j + half) * dst.row_stride + s;
                    const size_t osx = static_cast<size_t>(j) * src.row_stride + s;
                    const size_t osy = static_cast<size_t>(j + half) * src.row_stride + s;
                    avx128_bfly_r2_fwd_oop_gf32_slab(dst, odx, ody, src, osx, osy, w_top, l);
                }
            }
            if (log_n - pass > split) {
                phi32_stage_range_fwd_slab(dst, log_n, split, log_n - pass - 1u, shift, s, l);
            }
            s += l;
        }
        if (split > 0u) {
            const uint32_t blk_step = uint32_t{1u} << split;
            for (uint32_t blk = 0u; blk < n; blk += blk_step) {
                fft_gf32_l3(slab_off(dst, blk), split, shift ^ local_omega32(blk), l3_sb, l3_end);
            }
        }
        l3_sb = l3_end;
    }
}

void avx128_fft_gf8(uint8_t* p0,
                    size_t row_stride,
                    uint32_t log_n,
                    uint8_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        fft_gf8_slab(p0, row_stride, log_n, shift, sb, len);
        sb += len;
    }
}

void avx128_ifft_gf8(uint8_t* p0,
                     size_t row_stride,
                     uint32_t log_n,
                     uint8_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        ifft_gf8_slab(p0, row_stride, log_n, shift, sb, len);
        sb += len;
    }
}

void fft_gf16_l3(const PlaneSlab& slab,
                 uint32_t log_n,
                 uint16_t shift,
                 size_t byte_begin,
                 size_t byte_end) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n <= 8u) {
        const size_t sb_step = choose_slab_bytes(n, 2u);
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            fft_gf16_slab(slab, log_n, shift, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t split = (log_n > 12u) ? 12u : 8u;
    const uint32_t blk_step = uint32_t{1u} << split;
    const size_t l3_step = choose_l3_slab_bytes(n, 2u);
    const size_t top_step = choose_slab_bytes(n, 1u);
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (uint32_t q = 0u; q < 2u; ++q) {
            for (size_t sb = l3_sb; sb < l3_end;) {
                const size_t len = min_sz(top_step, l3_end - sb);
                gf8_stages_fwd_slab(slab.p[q], slab.row_stride, n, split, log_n - 1u, shift32, sb,
                                    len);
                sb += len;
            }
        }
        for (uint32_t blk = 0u; blk < n; blk += blk_step) {
            const uint16_t sub_shift =
                static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
            fft_gf16_l3(slab_off(slab, blk), split, sub_shift, l3_sb, l3_end);
        }
        l3_sb = l3_end;
    }
}

void ifft_gf16_l3(const PlaneSlab& slab,
                  uint32_t log_n,
                  uint16_t shift,
                  size_t byte_begin,
                  size_t byte_end) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n <= 8u) {
        const size_t sb_step = choose_slab_bytes(n, 2u);
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            ifft_gf16_slab(slab, log_n, shift, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t split = (log_n > 12u) ? 12u : 8u;
    const uint32_t blk_step = uint32_t{1u} << split;
    const size_t l3_step = choose_l3_slab_bytes(n, 2u);
    const size_t top_step = choose_slab_bytes(n, 1u);
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (uint32_t blk = 0u; blk < n; blk += blk_step) {
            const uint16_t sub_shift =
                static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
            ifft_gf16_l3(slab_off(slab, blk), split, sub_shift, l3_sb, l3_end);
        }
        for (uint32_t q = 0u; q < 2u; ++q) {
            for (size_t sb = l3_sb; sb < l3_end;) {
                const size_t len = min_sz(top_step, l3_end - sb);
                gf8_stages_inv_slab(slab.p[q], slab.row_stride, n, split, log_n - 1u, shift32, sb,
                                    len);
                sb += len;
            }
        }
        l3_sb = l3_end;
    }
}

void fft_gf32_l3(const PlaneSlab& slab,
                 uint32_t log_n,
                 uint32_t shift,
                 size_t byte_begin,
                 size_t byte_end) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n <= 8u) {
        const size_t sb_step = choose_slab_bytes(n, 4u);
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            fft_gf32_slab(slab, log_n, shift, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t split = (log_n > 16u) ? 16u : (log_n > 12u ? 12u : 8u);
    const uint32_t blk_step = uint32_t{1u} << split;
    const Tier top_tier = stage_tier_32(split, shift, log_n);
    const uint32_t top_planes =
        (top_tier == Tier::Tier8) ? 1u : (top_tier == Tier::Tier16 ? 2u : 4u);
    const size_t l3_step = choose_l3_slab_bytes(n, 4u);
    const size_t top_step = choose_slab_bytes(n, top_planes);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (size_t sb = l3_sb; sb < l3_end;) {
            const size_t len = min_sz(top_step, l3_end - sb);
            phi32_stage_range_fwd_slab(slab, log_n, split, log_n - 1u, shift, sb, len);
            sb += len;
        }
        for (uint32_t blk = 0u; blk < n; blk += blk_step) {
            fft_gf32_l3(slab_off(slab, blk), split, shift ^ local_omega32(blk), l3_sb, l3_end);
        }
        l3_sb = l3_end;
    }
}

void ifft_gf32_l3(const PlaneSlab& slab,
                  uint32_t log_n,
                  uint32_t shift,
                  size_t byte_begin,
                  size_t byte_end) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n <= 8u) {
        const size_t sb_step = choose_slab_bytes(n, 4u);
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            ifft_gf32_slab(slab, log_n, shift, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t split = (log_n > 16u) ? 16u : (log_n > 12u ? 12u : 8u);
    const uint32_t blk_step = uint32_t{1u} << split;
    const Tier top_tier = stage_tier_32(split, shift, log_n);
    const uint32_t top_planes =
        (top_tier == Tier::Tier8) ? 1u : (top_tier == Tier::Tier16 ? 2u : 4u);
    const size_t l3_step = choose_l3_slab_bytes(n, 4u);
    const size_t top_step = choose_slab_bytes(n, top_planes);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (uint32_t blk = 0u; blk < n; blk += blk_step) {
            ifft_gf32_l3(slab_off(slab, blk), split, shift ^ local_omega32(blk), l3_sb, l3_end);
        }
        for (size_t sb = l3_sb; sb < l3_end;) {
            const size_t len = min_sz(top_step, l3_end - sb);
            phi32_stage_range_inv_slab(slab, log_n, split, log_n - 1u, shift, sb, len);
            sb += len;
        }
        l3_sb = l3_end;
    }
}

void avx128_fft_gf16(PlaneSlab slab,
                     uint32_t log_n,
                     uint16_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    fft_gf16_l3(slab, log_n, shift, byte_begin, byte_end);
}

void avx128_ifft_gf16(PlaneSlab slab,
                      uint32_t log_n,
                      uint16_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    ifft_gf16_l3(slab, log_n, shift, byte_begin, byte_end);
}

void avx128_fft_gf32(PlaneSlab slab,
                     uint32_t log_n,
                     uint32_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kLocalFftDim || byte_begin >= byte_end) return;
    fft_gf32_l3(slab, log_n, shift, byte_begin, byte_end);
}

void avx128_ifft_gf32(PlaneSlab slab,
                      uint32_t log_n,
                      uint32_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kLocalFftDim || byte_begin >= byte_end) return;
    ifft_gf32_l3(slab, log_n, shift, byte_begin, byte_end);
}

// ============================================================================
// 6. Input-Pruned Inverse LCH / PhiLCH Transforms (Zero-Subtree Skipping)
// ============================================================================

CHEETAH_FORCE_INLINE uint32_t count_active_range(uint32_t base,
                                                 uint32_t count,
                                                 uint32_t valid_count,
                                                 const uint8_t* active_mask) noexcept {
    if (base >= valid_count) return 0u;
    const uint32_t lim = min_u32(count, valid_count - base);
    if (active_mask == nullptr) return lim;
    const uint8_t* p = active_mask + base;
    const __m128i zero = _mm_setzero_si128();
    const __m128i ones = _mm_set1_epi8(1);
    __m128i total = zero;
    uint32_t i = 0u;
    for (; lim - i >= 16u; i += 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
        const __m128i nz = _mm_min_epu8(v, ones);
        total = _mm_add_epi64(total, _mm_sad_epu8(nz, zero));
    }
    const uint64_t lo = static_cast<uint64_t>(_mm_cvtsi128_si64(total));
    const uint64_t hi = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_srli_si128(total, 8)));
    uint32_t cnt = static_cast<uint32_t>(lo + hi);
    AVX128_NO_VEC_LOOP
    for (; i < lim; ++i) {
        cnt += (p[i] != 0u) ? 1u : 0u;
    }
    return cnt;
}

CHEETAH_FORCE_INLINE void zero_inactive_rows_gf8(uint8_t* p0,
                                                 size_t row_stride,
                                                 uint32_t base,
                                                 uint32_t count,
                                                 uint32_t valid_count,
                                                 const uint8_t* active_mask,
                                                 size_t sb,
                                                 size_t len) noexcept {
    const uint32_t lim = (base < valid_count) ? min_u32(count, valid_count - base) : 0u;
    if (active_mask != nullptr) {
        for (uint32_t i = 0u; i < lim; ++i) {
            if (active_mask[base + i] == 0u) {
                avx128_zero_buf(p0 + static_cast<size_t>(base + i) * row_stride + sb, len);
            }
        }
    }
    for (uint32_t i = lim; i < count; ++i) {
        avx128_zero_buf(p0 + static_cast<size_t>(base + i) * row_stride + sb, len);
    }
}

CHEETAH_FORCE_INLINE void zero_inactive_rows_gf16(const PlaneSlab& slab,
                                                  uint32_t base,
                                                  uint32_t count,
                                                  uint32_t valid_count,
                                                  const uint8_t* active_mask,
                                                  size_t sb,
                                                  size_t len) noexcept {
    const uint32_t lim = (base < valid_count) ? min_u32(count, valid_count - base) : 0u;
    if (active_mask != nullptr) {
        for (uint32_t i = 0u; i < lim; ++i) {
            if (active_mask[base + i] == 0u) {
                const size_t off = static_cast<size_t>(base + i) * slab.row_stride + sb;
                avx128_zero_buf(slab.p[0] + off, len);
                avx128_zero_buf(slab.p[1] + off, len);
            }
        }
    }
    for (uint32_t i = lim; i < count; ++i) {
        const size_t off = static_cast<size_t>(base + i) * slab.row_stride + sb;
        avx128_zero_buf(slab.p[0] + off, len);
        avx128_zero_buf(slab.p[1] + off, len);
    }
}

CHEETAH_FORCE_INLINE void zero_inactive_rows_gf32(const PlaneSlab& slab,
                                                  uint32_t base,
                                                  uint32_t count,
                                                  uint32_t valid_count,
                                                  const uint8_t* active_mask,
                                                  size_t sb,
                                                  size_t len) noexcept {
    const uint32_t lim = (base < valid_count) ? min_u32(count, valid_count - base) : 0u;
    if (active_mask != nullptr) {
        for (uint32_t i = 0u; i < lim; ++i) {
            if (active_mask[base + i] == 0u) {
                const size_t off = static_cast<size_t>(base + i) * slab.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) avx128_zero_buf(slab.p[q] + off, len);
            }
        }
    }
    for (uint32_t i = lim; i < count; ++i) {
        const size_t off = static_cast<size_t>(base + i) * slab.row_stride + sb;
        for (uint32_t q = 0u; q < 4u; ++q) avx128_zero_buf(slab.p[q] + off, len);
    }
}

// Pruned-IFFT traversal plan:
//   - Nodes with > 256 rows are visited exactly ONCE over the full [byte_begin, byte_end) range,
//     so every mask split is counted once (hoisted out of any byte-slab loop) and dense /
//     fully-active nodes are routed through the 3-level L3 (16 MiB target; 64 B GF32 /
//     256 B GF16 chunk floor) / L2 (768 KiB, 256 B) tiler (ifft_gf{16,32}_l3: GF32
//     16 -> 12 -> 8, GF16 12 -> 8).
//   - Sparse subtrees of <= 256 rows build a 257-entry stack prefix-count table once, then tile
//     bytes underneath it with O(1) split counts (0 mask recounts across byte slabs).
CHEETAH_FORCE_INLINE void build_pruned_prefix(uint16_t* pref,
                                              uint32_t base,
                                              uint32_t n,
                                              uint32_t valid_count,
                                              const uint8_t* active_mask) noexcept {
    const uint32_t lim = (base < valid_count) ? min_u32(n, valid_count - base) : 0u;
    uint32_t acc = 0u;
    pref[0] = 0u;
    AVX128_NO_VEC_LOOP
    for (uint32_t i = 0u; i < lim; ++i) {
        acc += (active_mask == nullptr || active_mask[base + i] != 0u) ? 1u : 0u;
        pref[i + 1u] = static_cast<uint16_t>(acc);
    }
    AVX128_NO_VEC_LOOP
    for (uint32_t i = lim; i < n; ++i) {
        pref[i + 1u] = static_cast<uint16_t>(acc);
    }
}

CHEETAH_FORCE_INLINE uint32_t pruned_lo_count(uint32_t base,
                                              uint32_t half,
                                              uint32_t known_act,
                                              uint32_t valid_count,
                                              const uint8_t* active_mask,
                                              const uint16_t* pref,
                                              uint32_t pbase) noexcept {
    if (active_mask == nullptr || valid_count <= base + half) return min_u32(half, known_act);
    if (pref != nullptr) {
        const uint32_t rel = base - pbase;
        return static_cast<uint32_t>(pref[rel + half]) - static_cast<uint32_t>(pref[rel]);
    }
    return count_active_range(base, half, valid_count, active_mask);
}

CHEETAH_FORCE_INLINE uint32_t pruned_min_half(uint32_t lo_act, uint32_t hi_act, uint32_t n) noexcept {
    const uint32_t half = n >> 1u;
    return ((lo_act == half || hi_act == half) && n > 256u) ? ((half * 3u) >> 2u) : (half >> 3u);
}

bool ifft_pruned_gf8_rec(uint8_t* p0,
                         size_t row_stride,
                         uint32_t base,
                         uint32_t log_n,
                         uint8_t shift,
                         uint32_t valid_count,
                         const uint8_t* active_mask,
                         uint32_t known_act,
                         const uint16_t* pref,
                         uint32_t pbase,
                         size_t sb,
                         size_t len) noexcept;

// Builds the <= 256-row subtree's prefix-count table once and tiles bytes underneath it.
CHEETAH_NOINLINE bool ifft_pruned_gf8_small(uint8_t* p0,
                                            size_t row_stride,
                                            uint32_t base,
                                            uint32_t log_n,
                                            uint8_t shift,
                                            uint32_t valid_count,
                                            const uint8_t* active_mask,
                                            uint32_t known_act,
                                            size_t sb,
                                            size_t len) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    uint16_t pref[257];  // non-null pointer also marks "byte tiling has begun"
    if (active_mask != nullptr) build_pruned_prefix(pref, base, n, valid_count, active_mask);
    const size_t step = choose_slab_bytes(n, 1u);
    const size_t end = sb + len;
    bool nz = false;
    for (size_t s = sb; s < end;) {
        const size_t l = min_sz(step, end - s);
        nz = ifft_pruned_gf8_rec(p0, row_stride, base, log_n, shift, valid_count, active_mask,
                                 known_act, pref, base, s, l);
        s += l;
    }
    return nz;
}

bool ifft_pruned_gf8_rec(uint8_t* p0,
                         size_t row_stride,
                         uint32_t base,
                         uint32_t log_n,
                         uint8_t shift,
                         uint32_t valid_count,
                         const uint8_t* active_mask,
                         uint32_t known_act,
                         const uint16_t* pref,
                         uint32_t pbase,
                         size_t sb,
                         size_t len) noexcept {
    if (known_act == 0u) return false;
    if (log_n == 0u) return true;
    const uint32_t n = uint32_t{1u} << log_n;
    if (known_act == n) {
        avx128_ifft_gf8(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
                       sb + len);
        return true;
    }
    const uint32_t valid_in_node = (base < valid_count) ? min_u32(n, valid_count - base) : 0u;
    if (known_act == valid_in_node) active_mask = nullptr;
    const uint32_t half = n >> 1u;
    const uint32_t lo_act =
        pruned_lo_count(base, half, known_act, valid_count, active_mask, pref, pbase);
    const uint32_t hi_act = known_act - lo_act;
    const uint32_t min_half = pruned_min_half(lo_act, hi_act, n);
    if (n >= 16u && known_act * 4u >= n && lo_act >= min_half && hi_act >= min_half &&
        (n - valid_in_node) < 256u) {
        zero_inactive_rows_gf8(p0, row_stride, base, n, valid_count, active_mask, sb, len);
        avx128_ifft_gf8(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
                       sb + len);
        return true;
    }
    if (pref == nullptr) {
        return ifft_pruned_gf8_small(p0, row_stride, base, log_n, shift, valid_count, active_mask,
                                     known_act, sb, len);
    }
    const uint32_t st = log_n - 1u;
    const bool lo_nz = (lo_act > 0u)
                           ? ifft_pruned_gf8_rec(p0, row_stride, base, st, shift, valid_count,
                                                 active_mask, lo_act, pref, pbase, sb, len)
                           : false;
    const bool hi_nz =
        (hi_act > 0u)
            ? ifft_pruned_gf8_rec(
                  p0, row_stride, base + half, st,
                  static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st])),
                  valid_count, active_mask, hi_act, pref, pbase, sb, len)
            : false;
    if (!lo_nz && !hi_nz) return false;
    const uint8_t w = static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (lo_nz && !hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            avx128_r2_inv_zero_hi_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                  p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                  w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            avx128_scale_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                         p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            avx128_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                               p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w,
                               len);
        }
    }
    return true;
}

void avx128_ifft_pruned_gf8(uint8_t* p0,
                        size_t row_stride,
                        uint32_t log_n,
                        uint8_t shift,
                        uint32_t valid_count,
                        const uint8_t* active_mask,
                        size_t byte_begin,
                        size_t byte_end) noexcept {
    if (log_n > 8u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    const uint32_t active = count_active_range(0u, n, vc, active_mask);
    if (active == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            avx128_zero_buf(p0 + static_cast<size_t>(r) * row_stride + byte_begin, nbytes);
        }
        return;
    }
    if (active == n) {
        avx128_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
        return;
    }
    (void)ifft_pruned_gf8_rec(p0, row_stride, 0u, log_n, shift, vc, active_mask, active, nullptr,
                              0u, byte_begin, byte_end - byte_begin);
}

bool ifft_pruned_gf16_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint16_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t known_act,
                          const uint16_t* pref,
                          uint32_t pbase,
                          size_t sb,
                          size_t len) noexcept;

CHEETAH_NOINLINE bool ifft_pruned_gf16_small(const PlaneSlab& slab,
                                             uint32_t base,
                                             uint32_t log_n,
                                             uint16_t shift,
                                             uint32_t valid_count,
                                             const uint8_t* active_mask,
                                             uint32_t known_act,
                                             size_t sb,
                                             size_t len) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    uint16_t pref[257];  // non-null pointer also marks "byte tiling has begun"
    if (active_mask != nullptr) build_pruned_prefix(pref, base, n, valid_count, active_mask);
    const size_t step = choose_slab_bytes(n, 2u);
    const size_t end = sb + len;
    bool nz = false;
    for (size_t s = sb; s < end;) {
        const size_t l = min_sz(step, end - s);
        nz = ifft_pruned_gf16_rec(slab, base, log_n, shift, valid_count, active_mask, known_act,
                                  pref, base, s, l);
        s += l;
    }
    return nz;
}

bool ifft_pruned_gf16_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint16_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t known_act,
                          const uint16_t* pref,
                          uint32_t pbase,
                          size_t sb,
                          size_t len) noexcept {
    if (known_act == 0u) return false;
    if (log_n == 0u) return true;
    const uint32_t n = uint32_t{1u} << log_n;
    if (known_act == n) {
        ifft_gf16_l3(slab_off(slab, base), log_n, shift, sb, sb + len);
        return true;
    }
    const uint32_t valid_in_node = (base < valid_count) ? min_u32(n, valid_count - base) : 0u;
    if (known_act == valid_in_node) active_mask = nullptr;
    const uint32_t half = n >> 1u;
    const uint32_t lo_act =
        pruned_lo_count(base, half, known_act, valid_count, active_mask, pref, pbase);
    const uint32_t hi_act = known_act - lo_act;
    const uint32_t min_half = pruned_min_half(lo_act, hi_act, n);
    if (n >= 16u && known_act * 4u >= n && lo_act >= min_half && hi_act >= min_half &&
        (n - valid_in_node) < 256u) {
        zero_inactive_rows_gf16(slab, base, n, valid_count, active_mask, sb, len);
        ifft_gf16_l3(slab_off(slab, base), log_n, shift, sb, sb + len);
        return true;
    }
    if (pref == nullptr && log_n <= 8u) {
        return ifft_pruned_gf16_small(slab, base, log_n, shift, valid_count, active_mask,
                                      known_act, sb, len);
    }
    const uint32_t st = log_n - 1u;
    const bool lo_nz = (lo_act > 0u)
                           ? ifft_pruned_gf16_rec(slab, base, st, shift, valid_count, active_mask,
                                                  lo_act, pref, pbase, sb, len)
                           : false;
    const bool hi_nz =
        (hi_act > 0u)
            ? ifft_pruned_gf16_rec(
                  slab, base + half, st,
                  static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st])),
                  valid_count, active_mask, hi_act, pref, pbase, sb, len)
            : false;
    if (!lo_nz && !hi_nz) return false;
    const uint16_t w = static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (lo_nz && !hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                   slab.p[1] + oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                          len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                slab.p[1] + oy, w, len);
        }
    }
    return true;
}

void avx128_ifft_pruned_gf16(PlaneSlab slab,
                         uint32_t log_n,
                         uint16_t shift,
                         uint32_t valid_count,
                         const uint8_t* active_mask,
                         size_t byte_begin,
                         size_t byte_end) noexcept {
    if (log_n > 16u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    const uint32_t active = count_active_range(0u, n, vc, active_mask);
    if (active == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            avx128_zero_buf(slab.p[0] + off, nbytes);
            avx128_zero_buf(slab.p[1] + off, nbytes);
        }
        return;
    }
    if (active == n) {
        ifft_gf16_l3(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    (void)ifft_pruned_gf16_rec(slab, 0u, log_n, shift, vc, active_mask, active, nullptr, 0u,
                               byte_begin, byte_end - byte_begin);
}

bool ifft_pruned_gf32_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint32_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t known_act,
                          const uint16_t* pref,
                          uint32_t pbase,
                          size_t sb,
                          size_t len) noexcept;

CHEETAH_NOINLINE bool ifft_pruned_gf32_small(const PlaneSlab& slab,
                                             uint32_t base,
                                             uint32_t log_n,
                                             uint32_t shift,
                                             uint32_t valid_count,
                                             const uint8_t* active_mask,
                                             uint32_t known_act,
                                             size_t sb,
                                             size_t len) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    uint16_t pref[257];  // non-null pointer also marks "byte tiling has begun"
    if (active_mask != nullptr) build_pruned_prefix(pref, base, n, valid_count, active_mask);
    const size_t step = choose_slab_bytes(n, 4u);
    const size_t end = sb + len;
    bool nz = false;
    for (size_t s = sb; s < end;) {
        const size_t l = min_sz(step, end - s);
        nz = ifft_pruned_gf32_rec(slab, base, log_n, shift, valid_count, active_mask, known_act,
                                  pref, base, s, l);
        s += l;
    }
    return nz;
}

bool ifft_pruned_gf32_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint32_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t known_act,
                          const uint16_t* pref,
                          uint32_t pbase,
                          size_t sb,
                          size_t len) noexcept {
    if (known_act == 0u) return false;
    if (log_n == 0u) return true;
    const uint32_t n = uint32_t{1u} << log_n;
    if (known_act == n) {
        ifft_gf32_l3(slab_off(slab, base), log_n, shift, sb, sb + len);
        return true;
    }
    const uint32_t valid_in_node = (base < valid_count) ? min_u32(n, valid_count - base) : 0u;
    if (known_act == valid_in_node) active_mask = nullptr;
    const uint32_t half = n >> 1u;
    const uint32_t lo_act =
        pruned_lo_count(base, half, known_act, valid_count, active_mask, pref, pbase);
    const uint32_t hi_act = known_act - lo_act;
    const uint32_t min_half = pruned_min_half(lo_act, hi_act, n);
    if (n >= 16u && known_act * 4u >= n && lo_act >= min_half && hi_act >= min_half &&
        (n - valid_in_node) < 256u) {
        zero_inactive_rows_gf32(slab, base, n, valid_count, active_mask, sb, len);
        ifft_gf32_l3(slab_off(slab, base), log_n, shift, sb, sb + len);
        return true;
    }
    if (pref == nullptr && log_n <= 8u) {
        return ifft_pruned_gf32_small(slab, base, log_n, shift, valid_count, active_mask,
                                      known_act, sb, len);
    }
    const uint32_t st = log_n - 1u;
    const bool lo_nz = (lo_act > 0u)
                           ? ifft_pruned_gf32_rec(slab, base, st, shift, valid_count, active_mask,
                                                  lo_act, pref, pbase, sb, len)
                           : false;
    const bool hi_nz = (hi_act > 0u)
                           ? ifft_pruned_gf32_rec(slab, base + half, st,
                                                  shift ^ kLocalTower.basis[st], valid_count,
                                                  active_mask, hi_act, pref, pbase, sb, len)
                           : false;
    if (!lo_nz && !hi_nz) return false;
    const uint32_t w = eval_s_32(st, shift);
    if (lo_nz && !hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_r2_inv_zero_hi_gf32_slab(slab, ox, oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        const ConstPlaneSlab cslab = as_cslab(slab);
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_scale_gf32_slab(slab, ox, cslab, oy, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx128_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
        }
    }
    return true;
}

void avx128_ifft_pruned_gf32(PlaneSlab slab,
                         uint32_t log_n,
                         uint32_t shift,
                         uint32_t valid_count,
                         const uint8_t* active_mask,
                         size_t byte_begin,
                         size_t byte_end) noexcept {
    if (log_n > kLocalFftDim || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    const uint32_t active = count_active_range(0u, n, vc, active_mask);
    if (active == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            for (uint32_t q = 0u; q < 4u; ++q) avx128_zero_buf(slab.p[q] + off, nbytes);
        }
        return;
    }
    if (active == n) {
        ifft_gf32_l3(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    (void)ifft_pruned_gf32_rec(slab, 0u, log_n, shift, vc, active_mask, active, nullptr, 0u,
                               byte_begin, byte_end - byte_begin);
}

// ============================================================================
// 7a. w^1 Subtree-Skipping Aligned Sub-Coset Output-Pruned FFT
// ============================================================================

void avx128_fft_subcoset_gf8(uint8_t* dst,
                             size_t dst_stride,
                             const uint8_t* src,
                             size_t src_stride,
                             uint32_t log_n,
                             uint32_t sub_log_n,
                             uint32_t sub_offset,
                             uint8_t shift,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (log_n > 8u || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    const size_t sb_step = choose_slab_bytes(n, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            fft_gf8_oop_slab(dst, dst_stride, src, src_stride, log_n, shift, sb, len);
            sb += len;
            continue;
        }
        uint8_t cur_shift = shift;
        int32_t st = static_cast<int32_t>(log_n) - 1;
        bool from_src = true;
        while (st >= static_cast<int32_t>(sub_log_n)) {
            if (st - 1 >= static_cast<int32_t>(sub_log_n)) {
                const uint32_t s1 = static_cast<uint32_t>(st);
                const uint32_t s0 = s1 - 1u;
                const uint32_t b1 = (sub_offset >> s1) & 1u;
                const uint32_t b0 = (sub_offset >> s0) & 1u;
                const uint8_t w1 = static_cast<uint8_t>(eval_s_32(s1, cur_shift) ^ b1);
                const uint8_t sh1 =
                    b1 ? static_cast<uint8_t>(cur_shift ^ static_cast<uint8_t>(kLocalTower.basis[s1]))
                       : cur_shift;
                const uint8_t w0 = static_cast<uint8_t>(eval_s_32(s0, sh1) ^ b0);
                cur_shift =
                    b0 ? static_cast<uint8_t>(sh1 ^ static_cast<uint8_t>(kLocalTower.basis[s0]))
                       : sh1;
                const uint32_t quarter = uint32_t{1u} << s0;
                avx128_gf8_r4_quarter_oop_group(dst + sb, dst_stride, (from_src ? src : dst) + sb,
                                                from_src ? src_stride : dst_stride, quarter, w1, w0,
                                                len);
                from_src = false;
                st -= 2;
            } else {
                const uint32_t ust = static_cast<uint32_t>(st);
                const uint32_t half = uint32_t{1u} << ust;
                const uint32_t bit = (sub_offset >> ust) & 1u;
                const uint8_t w = static_cast<uint8_t>(eval_s_32(ust, cur_shift) ^ bit);
                if (from_src) {
                    for (uint32_t j = 0u; j < half; ++j) {
                        avx128_r2_lo_only_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                                  src + static_cast<size_t>(j) * src_stride + sb,
                                                  src + static_cast<size_t>(j + half) * src_stride +
                                                      sb,
                                                  w, len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        avx128_mul_add_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                           dst + static_cast<size_t>(j + half) * dst_stride + sb, w,
                                           len);
                    }
                }
                if (bit != 0u) {
                    cur_shift = static_cast<uint8_t>(
                        cur_shift ^ static_cast<uint8_t>(kLocalTower.basis[ust]));
                }
                st -= 1;
            }
        }
        fft_gf8_slab(dst, dst_stride, sub_log_n, cur_shift, sb, len);
        sb += len;
    }
}

void avx128_fft_subcoset_gf16(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t log_n,
                              uint32_t sub_log_n,
                              uint32_t sub_offset,
                              uint16_t shift,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (log_n > 16u || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    if (sub_log_n == log_n && log_n > 8u) {
        // Full transform: the L3 policy picks the outer chunk width (L2 tiling inside).
        fft_gf16_oop_slab(dst, src, log_n, shift, byte_begin, byte_end - byte_begin);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 2u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            fft_gf16_oop_slab(dst, src, log_n, shift, sb, len);
            sb += len;
            continue;
        }
        uint16_t cur_shift = shift;
        int32_t st = static_cast<int32_t>(log_n) - 1;
        bool from_src = true;
        while (st >= static_cast<int32_t>(sub_log_n)) {
            if (st - 1 >= static_cast<int32_t>(sub_log_n)) {
                const uint32_t s1 = static_cast<uint32_t>(st);
                const uint32_t s0 = s1 - 1u;
                const uint32_t b1 = (sub_offset >> s1) & 1u;
                const uint32_t b0 = (sub_offset >> s0) & 1u;
                const uint16_t w1 = static_cast<uint16_t>(eval_s_32(s1, cur_shift) ^ b1);
                const uint16_t sh1 =
                    b1 ? static_cast<uint16_t>(cur_shift ^ static_cast<uint16_t>(kLocalTower.basis[s1]))
                       : cur_shift;
                const uint16_t w0 = static_cast<uint16_t>(eval_s_32(s0, sh1) ^ b0);
                cur_shift =
                    b0 ? static_cast<uint16_t>(sh1 ^ static_cast<uint16_t>(kLocalTower.basis[s0]))
                       : sh1;
                const uint32_t quarter = uint32_t{1u} << s0;
                const uint8_t* sp0 = from_src ? src.p[0] : dst.p[0];
                const uint8_t* sp1 = from_src ? src.p[1] : dst.p[1];
                const size_t cur_stride = from_src ? src.row_stride : dst.row_stride;
                avx128_gf16_r4_quarter_oop_group(dst.p[0] + sb, dst.p[1] + sb, dst.row_stride,
                                                 sp0 + sb, sp1 + sb, cur_stride, quarter, w1, w0,
                                                 len);
                from_src = false;
                st -= 2;
            } else {
                const uint32_t ust = static_cast<uint32_t>(st);
                const uint32_t half = uint32_t{1u} << ust;
                const uint32_t bit = (sub_offset >> ust) & 1u;
                const uint16_t w = static_cast<uint16_t>(eval_s_32(ust, cur_shift) ^ bit);
                if (from_src) {
                    for (uint32_t j = 0u; j < half; ++j) {
                        const size_t od = static_cast<size_t>(j) * dst.row_stride + sb;
                        const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
                        const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
                        avx128_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo,
                                                   src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi,
                                                   w, len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                        const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                        avx128_mul_add_gf16(dst.p[0] + olo, dst.p[1] + olo, dst.p[0] + ohi,
                                            dst.p[1] + ohi, w, len);
                    }
                }
                if (bit != 0u) {
                    cur_shift = static_cast<uint16_t>(
                        cur_shift ^ static_cast<uint16_t>(kLocalTower.basis[ust]));
                }
                st -= 1;
            }
        }
        fft_gf16_l3(dst, sub_log_n, cur_shift, sb, sb + len);
        sb += len;
    }
}

void avx128_fft_subcoset_gf32(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t log_n,
                              uint32_t sub_log_n,
                              uint32_t sub_offset,
                              uint32_t shift,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (log_n > kLocalFftDim || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    if (sub_log_n == log_n && log_n > 8u) {
        // Full transform: the L3 policy picks the outer chunk width (L2 tiling inside).
        fft_gf32_oop_slab(dst, src, log_n, shift, byte_begin, byte_end - byte_begin);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 4u);
    const ConstPlaneSlab dst_as_c = as_cslab(dst);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            fft_gf32_oop_slab(dst, src, log_n, shift, sb, len);
            sb += len;
            continue;
        }
        uint32_t cur_shift = shift;
        uint32_t rem = log_n;
        bool from_src = true;
        while (rem > sub_log_n) {
            if (rem > kLocalFftDim) break;
            if (rem - sub_log_n >= 2u) {
                const uint32_t s1 = rem - 1u;
                const uint32_t s0 = rem - 2u;
                const uint32_t b1 = (sub_offset >> s1) & 1u;
                const uint32_t b0 = (sub_offset >> s0) & 1u;
                const uint32_t w1 = eval_s_32(s1, cur_shift) ^ b1;
                const uint32_t sh1 = b1 ? (cur_shift ^ kLocalTower.basis[s1]) : cur_shift;
                const uint32_t w0 = eval_s_32(s0, sh1) ^ b0;
                if (((w1 | w0) >> 16u) == 0u) {
                    cur_shift = b0 ? (sh1 ^ kLocalTower.basis[s0]) : sh1;
                    const uint32_t quarter = uint32_t{1u} << s0;
                    const uint8_t* sp0 = from_src ? src.p[0] : dst.p[0];
                    const uint8_t* sp1 = from_src ? src.p[1] : dst.p[1];
                    const uint8_t* sp2 = from_src ? src.p[2] : dst.p[2];
                    const uint8_t* sp3 = from_src ? src.p[3] : dst.p[3];
                    const size_t cur_stride = from_src ? src.row_stride : dst.row_stride;
                    const uint16_t w1_16 = static_cast<uint16_t>(w1);
                    const uint16_t w0_16 = static_cast<uint16_t>(w0);
                    avx128_gf16_r4_quarter_oop_group(dst.p[0] + sb, dst.p[1] + sb, dst.row_stride,
                                                     sp0 + sb, sp1 + sb, cur_stride, quarter, w1_16,
                                                     w0_16, len);
                    avx128_gf16_r4_quarter_oop_group(dst.p[2] + sb, dst.p[3] + sb, dst.row_stride,
                                                     sp2 + sb, sp3 + sb, cur_stride, quarter, w1_16,
                                                     w0_16, len);
                    from_src = false;
                    rem -= 2u;
                    continue;
                }
            }
            const uint32_t ust = rem - 1u;
            const uint32_t half = uint32_t{1u} << ust;
            const uint32_t bit = (sub_offset >> ust) & 1u;
            const uint32_t w = eval_s_32(ust, cur_shift) ^ bit;
            if (from_src) {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t od = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
                    const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
                    avx128_r2_lo_only_oop_gf32_slab(dst, od, src, olo, ohi, w, len);
                }
                from_src = false;
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                    avx128_mul_add_gf32_slab(dst, olo, dst_as_c, ohi, w, len);
                }
            }
            if (bit != 0u) {
                cur_shift ^= kLocalTower.basis[ust];
            }
            rem -= 1u;
        }
        fft_gf32_l3(dst, sub_log_n, cur_shift, sb, sb + len);
        sb += len;
    }
}

// ============================================================================
// 7b. w^1 Subtree-Skipping Arbitrary-Target Output-Pruned FFT
// ============================================================================

CHEETAH_FORCE_INLINE bool validate_sorted_targets(const uint32_t* sorted_targets,
                                                  uint32_t num_targets,
                                                  uint32_t n) noexcept {
    if (sorted_targets == nullptr || num_targets > n) return false;
    for (uint32_t i = 0u; i < num_targets; ++i) {
        if (sorted_targets[i] >= n) return false;
        if (i > 0u && sorted_targets[i] <= sorted_targets[i - 1u]) return false;
    }
    return true;
}

CHEETAH_FORCE_INLINE uint32_t lower_bound_u32(const uint32_t* arr,
                                              uint32_t lo,
                                              uint32_t hi,
                                              uint32_t val) noexcept {
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (arr[mid] < val) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

void fft_targets_gf8_rec(uint8_t* work,
                         size_t work_stride,
                         const uint8_t* src,
                         size_t src_stride,
                         uint32_t log_n,
                         uint8_t shift,
                         uint32_t base_idx,
                         const uint32_t* targets,
                         uint32_t t_beg,
                         uint32_t t_end,
                         uint8_t* const* out_targets,
                         size_t sb,
                         size_t len) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t cnt = t_end - t_beg;
    if (log_n == 0u) {
        for (uint32_t k = t_beg; k < t_end; ++k) {
            safe_copy(out_targets[k] + sb, src + sb, len);
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    const uint32_t min_t_half = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || ((t_mid - t_beg) >= min_t_half && (t_end - t_mid) >= min_t_half &&
                     cnt >= ((n + 3u) >> 2u))) {
        fft_gf8_oop_slab(work, work_stride, src, src_stride, log_n, shift, sb, len);
        for (uint32_t k = t_beg; k < t_end; ++k) {
            const uint32_t local_row = targets[k] - base_idx;
            safe_copy(out_targets[k] + sb,
                      work + static_cast<size_t>(local_row) * work_stride + sb, len);
        }
        return;
    }
    const uint8_t w = static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (t_mid == t_end || t_mid == t_beg) {
        const uint32_t b_hi = (t_mid == t_beg) ? 1u : 0u;
        const uint8_t w1 = static_cast<uint8_t>(w ^ b_hi);
        const uint8_t shift1 =
            b_hi ? static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st]))
                 : shift;
        const uint32_t half_base = b_hi ? mid_idx : base_idx;
        if (st >= 1u) {
            const uint32_t quarter = half >> 1u;
            // Sorted endpoints decide quarter containment in O(1).
            const uint32_t q_mid = half_base + quarter;
            const bool all_lo_q = targets[t_end - 1u] < q_mid;
            const bool all_hi_q = targets[t_beg] >= q_mid;
            if (all_lo_q || all_hi_q) {
                const uint32_t b_lo = all_hi_q ? 1u : 0u;
                const uint32_t s0 = st - 1u;
                const uint8_t w0 = static_cast<uint8_t>(
                    eval_s_32(s0, static_cast<uint32_t>(shift1)) ^ b_lo);
                const uint8_t shift2 =
                    b_lo ? static_cast<uint8_t>(shift1 ^ static_cast<uint8_t>(kLocalTower.basis[s0]))
                         : shift1;
                avx128_gf8_r4_quarter_oop_group(work + sb, work_stride, src + sb, src_stride,
                                                quarter, w1, w0, len);
                fft_targets_gf8_rec(work, work_stride, work, work_stride, s0, shift2,
                                    half_base + (b_lo ? quarter : 0u), targets, t_beg, t_end,
                                    out_targets, sb, len);
                return;
            }
        }
        for (uint32_t j = 0u; j < half; ++j) {
            avx128_r2_lo_only_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                      src + static_cast<size_t>(j) * src_stride + sb,
                                      src + static_cast<size_t>(j + half) * src_stride + sb, w1,
                                      len);
        }
        fft_targets_gf8_rec(work, work_stride, work, work_stride, st, shift1, half_base, targets,
                            t_beg, t_end, out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            avx128_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                       work + static_cast<size_t>(j + half) * work_stride + sb,
                                       src + static_cast<size_t>(j) * src_stride + sb,
                                       src + static_cast<size_t>(j + half) * src_stride + sb, w,
                                       len);
        }
        fft_targets_gf8_rec(work, work_stride, work, work_stride, st, shift, base_idx, targets,
                            t_beg, t_mid, out_targets, sb, len);
        uint8_t* work_hi = work + static_cast<size_t>(half) * work_stride;
        fft_targets_gf8_rec(
            work_hi, work_stride, work_hi, work_stride, st,
            static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st])), mid_idx,
            targets, t_mid, t_end, out_targets, sb, len);
    }
}

void avx128_fft_targets_gf8(uint8_t* work,
                            size_t work_stride,
                            const uint8_t* src,
                            size_t src_stride,
                            uint32_t log_n,
                            uint8_t shift,
                            const uint32_t* sorted_targets,
                            uint32_t num_targets,
                            uint8_t* const* out_targets,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_targets == 0u || byte_begin >= byte_end || log_n > 8u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!validate_sorted_targets(sorted_targets, num_targets, n)) return;
    const size_t sb_step = choose_slab_bytes(n, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        fft_targets_gf8_rec(work, work_stride, src, src_stride, log_n, shift, 0u, sorted_targets,
                            0u, num_targets, out_targets, sb, len);
        sb += len;
    }
}

void fft_targets_gf16_rec(const PlaneSlab& work,
                          const ConstPlaneSlab& src,
                          uint32_t log_n,
                          uint16_t shift,
                          uint32_t base_idx,
                          const uint32_t* targets,
                          uint32_t t_beg,
                          uint32_t t_end,
                          const PlaneRows& out_targets,
                          bool tiled,
                          size_t sb,
                          size_t len) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t cnt = t_end - t_beg;
    if (log_n == 0u) {
        for (uint32_t k = t_beg; k < t_end; ++k) {
            safe_copy(pr_mut(out_targets, 0u, k) + sb, src.p[0] + sb, len);
            safe_copy(pr_mut(out_targets, 1u, k) + sb, src.p[1] + sb, len);
        }
        return;
    }
    if (!tiled && log_n <= 8u) {
        // <= 256-row subtree: tile bytes at L2 width underneath it. Nodes above 256 rows run
        // once over the full range, so dense promotion reaches the L3-tiled OOP transform; their
        // sparse one-/two-sided reductions also stay full-range on purpose: re-running the
        // sparse subtree per L3 chunk measured 33-55% slower (SSSE3/AVX128, single-target and
        // 40-target sets), as per-call setup outweighs the small per-node work.
        const size_t step = choose_slab_bytes(n, 2u);
        const size_t end = sb + len;
        for (size_t s = sb; s < end;) {
            const size_t l = min_sz(step, end - s);
            fft_targets_gf16_rec(work, src, log_n, shift, base_idx, targets, t_beg, t_end,
                                 out_targets, true, s, l);
            s += l;
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    const uint32_t min_t_half = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || ((t_mid - t_beg) >= min_t_half && (t_end - t_mid) >= min_t_half &&
                     cnt >= ((n + 3u) >> 2u))) {
        fft_gf16_oop_slab(work, src, log_n, shift, sb, len);
        for (uint32_t k = t_beg; k < t_end; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - base_idx) * work.row_stride + sb;
            safe_copy(pr_mut(out_targets, 0u, k) + sb, work.p[0] + off, len);
            safe_copy(pr_mut(out_targets, 1u, k) + sb, work.p[1] + off, len);
        }
        return;
    }
    const uint16_t w = static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    const ConstPlaneSlab work_as_c = as_cslab(work);
    if (t_mid == t_end || t_mid == t_beg) {
        const uint32_t b_hi = (t_mid == t_beg) ? 1u : 0u;
        const uint16_t w1 = static_cast<uint16_t>(w ^ b_hi);
        const uint16_t shift1 =
            b_hi ? static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st]))
                 : shift;
        const uint32_t half_base = b_hi ? mid_idx : base_idx;
        if (st >= 1u) {
            const uint32_t quarter = half >> 1u;
            // Sorted endpoints decide quarter containment in O(1).
            const uint32_t q_mid = half_base + quarter;
            const bool all_lo_q = targets[t_end - 1u] < q_mid;
            const bool all_hi_q = targets[t_beg] >= q_mid;
            if (all_lo_q || all_hi_q) {
                const uint32_t b_lo = all_hi_q ? 1u : 0u;
                const uint32_t s0 = st - 1u;
                const uint16_t w0 = static_cast<uint16_t>(
                    eval_s_32(s0, static_cast<uint32_t>(shift1)) ^ b_lo);
                const uint16_t shift2 =
                    b_lo ? static_cast<uint16_t>(shift1 ^ static_cast<uint16_t>(kLocalTower.basis[s0]))
                         : shift1;
                avx128_gf16_r4_quarter_oop_group(work.p[0] + sb, work.p[1] + sb, work.row_stride,
                                                 src.p[0] + sb, src.p[1] + sb, src.row_stride,
                                                 quarter, w1, w0, len);
                fft_targets_gf16_rec(work, work_as_c, s0, shift2,
                                     half_base + (b_lo ? quarter : 0u), targets, t_beg, t_end,
                                     out_targets, tiled, sb, len);
                return;
            }
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx128_r2_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + olo,
                                       src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi, w1, len);
        }
        fft_targets_gf16_rec(work, work_as_c, st, shift1, half_base, targets, t_beg, t_end,
                             out_targets, tiled, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx128_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
                                        work.p[1] + ody, src.p[0] + osx, src.p[1] + osx,
                                        src.p[0] + osy, src.p[1] + osy, w, len);
        }
        fft_targets_gf16_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_mid,
                             out_targets, tiled, sb, len);
        const PlaneSlab work_hi = slab_off(work, half);
        fft_targets_gf16_rec(
            work_hi, as_cslab(work_hi), st,
            static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st])), mid_idx,
            targets, t_mid, t_end, out_targets, tiled, sb, len);
    }
}

void avx128_fft_targets_gf16(PlaneSlab work,
                             ConstPlaneSlab src,
                             uint32_t log_n,
                             uint16_t shift,
                             const uint32_t* sorted_targets,
                             uint32_t num_targets,
                             PlaneRows out_targets,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (num_targets == 0u || byte_begin >= byte_end || log_n > 16u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!validate_sorted_targets(sorted_targets, num_targets, n)) return;
    fft_targets_gf16_rec(work, src, log_n, shift, 0u, sorted_targets, 0u, num_targets,
                         out_targets, false, byte_begin, byte_end - byte_begin);
}

void fft_targets_gf32_rec(const PlaneSlab& work,
                          const ConstPlaneSlab& src,
                          uint32_t log_n,
                          uint32_t shift,
                          uint32_t base_idx,
                          const uint32_t* targets,
                          uint32_t t_beg,
                          uint32_t t_end,
                          const PlaneRows& out_targets,
                          bool tiled,
                          size_t sb,
                          size_t len) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t cnt = t_end - t_beg;
    if (log_n == 0u) {
        for (uint32_t k = t_beg; k < t_end; ++k) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                safe_copy(pr_mut(out_targets, q, k) + sb, src.p[q] + sb, len);
            }
        }
        return;
    }
    if (!tiled && log_n <= 8u) {
        // <= 256-row subtree: tile bytes at L2 width underneath it. Nodes above 256 rows run
        // once over the full range, so dense promotion reaches the L3-tiled OOP transform; their
        // sparse one-/two-sided reductions also stay full-range on purpose: re-running the
        // sparse subtree per L3 chunk measured 33-55% slower (SSSE3/AVX128, single-target and
        // 40-target sets), as per-call setup outweighs the small per-node work.
        const size_t step = choose_slab_bytes(n, 4u);
        const size_t end = sb + len;
        for (size_t s = sb; s < end;) {
            const size_t l = min_sz(step, end - s);
            fft_targets_gf32_rec(work, src, log_n, shift, base_idx, targets, t_beg, t_end,
                                 out_targets, true, s, l);
            s += l;
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    const uint32_t min_t_half = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || ((t_mid - t_beg) >= min_t_half && (t_end - t_mid) >= min_t_half &&
                     cnt >= ((n + 3u) >> 2u))) {
        fft_gf32_oop_slab(work, src, log_n, shift, sb, len);
        for (uint32_t k = t_beg; k < t_end; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - base_idx) * work.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                safe_copy(pr_mut(out_targets, q, k) + sb, work.p[q] + off, len);
            }
        }
        return;
    }
    const uint32_t w = eval_s_32(st, shift);
    const ConstPlaneSlab work_as_c = as_cslab(work);
    if (t_mid == t_end || t_mid == t_beg) {
        const uint32_t b_hi = (t_mid == t_beg) ? 1u : 0u;
        const uint32_t w1 = w ^ b_hi;
        const uint32_t shift1 = b_hi ? (shift ^ kLocalTower.basis[st]) : shift;
        const uint32_t half_base = b_hi ? mid_idx : base_idx;
        if (st >= 1u && (w1 >> 16u) == 0u) {
            const uint32_t quarter = half >> 1u;
            // Sorted endpoints decide quarter containment in O(1).
            const uint32_t q_mid = half_base + quarter;
            const bool all_lo_q = targets[t_end - 1u] < q_mid;
            const bool all_hi_q = targets[t_beg] >= q_mid;
            if (all_lo_q || all_hi_q) {
                const uint32_t b_lo = all_hi_q ? 1u : 0u;
                const uint32_t s0 = st - 1u;
                const uint32_t w0 = eval_s_32(s0, shift1) ^ b_lo;
                if ((w0 >> 16u) == 0u) {
                    const uint32_t shift2 = b_lo ? (shift1 ^ kLocalTower.basis[s0]) : shift1;
                    const uint16_t w1_16 = static_cast<uint16_t>(w1);
                    const uint16_t w0_16 = static_cast<uint16_t>(w0);
                    avx128_gf16_r4_quarter_oop_group(work.p[0] + sb, work.p[1] + sb,
                                                     work.row_stride, src.p[0] + sb, src.p[1] + sb,
                                                     src.row_stride, quarter, w1_16, w0_16, len);
                    avx128_gf16_r4_quarter_oop_group(work.p[2] + sb, work.p[3] + sb,
                                                     work.row_stride, src.p[2] + sb, src.p[3] + sb,
                                                     src.row_stride, quarter, w1_16, w0_16, len);
                    fft_targets_gf32_rec(work, work_as_c, s0, shift2,
                                         half_base + (b_lo ? quarter : 0u), targets, t_beg, t_end,
                                         out_targets, tiled, sb, len);
                    return;
                }
            }
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx128_r2_lo_only_oop_gf32_slab(work, od, src, olo, ohi, w1, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift1, half_base, targets, t_beg, t_end,
                             out_targets, tiled, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx128_bfly_r2_fwd_oop_gf32_slab(work, odx, ody, src, osx, osy, w, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_mid,
                             out_targets, tiled, sb, len);
        const PlaneSlab work_hi = slab_off(work, half);
        fft_targets_gf32_rec(work_hi, as_cslab(work_hi), st, shift ^ kLocalTower.basis[st],
                             mid_idx, targets, t_mid, t_end, out_targets, tiled, sb, len);
    }
}

void avx128_fft_targets_gf32(PlaneSlab work,
                             ConstPlaneSlab src,
                             uint32_t log_n,
                             uint32_t shift,
                             const uint32_t* sorted_targets,
                             uint32_t num_targets,
                             PlaneRows out_targets,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    if (num_targets == 0u || byte_begin >= byte_end || log_n > kLocalFftDim) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!validate_sorted_targets(sorted_targets, num_targets, n)) return;
    fft_targets_gf32_rec(work, src, log_n, shift, 0u, sorted_targets, 0u, num_targets,
                         out_targets, false, byte_begin, byte_end - byte_begin);
}

// ============================================================================
// 8. Online Incremental IFFT Step (ctz(idx + 1) Tournament Tree)
// ============================================================================

void avx128_ifft_online_step_gf8(uint8_t* p0,
                                 size_t row_stride,
                                 uint32_t idx,
                                 uint32_t max_levels,
                                 uint8_t shift,
                                 size_t byte_begin,
                                 size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 256u) return;
    const uint32_t cap = min_u32(max_levels, 8u);
    uint32_t levels = ctz32_local(idx + 1u);
    if (levels > cap) levels = cap;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint8_t w =
                static_cast<uint8_t>(lch_tw_32(st, static_cast<uint32_t>(shift), base));
            for (uint32_t j = 0u; j < half; ++j) {
                avx128_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                       p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                       w, len);
            }
        }
        sb += len;
    }
}

void avx128_ifft_online_step_gf16(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint16_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 65536u) return;
    const uint32_t cap = min_u32(max_levels, 16u);
    uint32_t levels = ctz32_local(idx + 1u);
    if (levels > cap) levels = cap;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 2u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint16_t w =
                static_cast<uint16_t>(lch_tw_32(st, static_cast<uint32_t>(shift), base));
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                avx128_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                        slab.p[1] + oy, w, len);
            }
        }
        sb += len;
    }
}

void avx128_ifft_online_step_gf32(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint32_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= kLocalMaxFftSize) return;
    const uint32_t cap = min_u32(max_levels, kLocalFftDim);
    uint32_t levels = ctz32_local(idx + 1u);
    if (levels > cap) levels = cap;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 4u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint32_t w = lch_tw_32(st, shift, base);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                avx128_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
            }
        }
        sb += len;
    }
}

// ============================================================================
// 9. Zero-Multiply Cache-Oblivious Novel-Basis Formal Derivative (Any `len`)
// ============================================================================

CHEETAH_NOINLINE void avx128_deriv_4rows(uint8_t* base,
                                         size_t row_stride,
                                         size_t bytes) noexcept {
    uint8_t* r0 = base;
    uint8_t* r1 = base + row_stride;
    uint8_t* r2 = base + 2u * row_stride;
    uint8_t* r3 = base + 3u * row_stride;
    const __m128i zero = _mm_setzero_si128();
    size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + i));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r0 + i), _mm_xor_si128(v1, v2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r1 + i), v3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r2 + i), v3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r3 + i), zero);
    }
    AVX128_NO_VEC_LOOP
    for (; i < bytes; ++i) {
        const uint8_t v1 = r1[i];
        const uint8_t v2 = r2[i];
        const uint8_t v3 = r3[i];
        r0[i] = static_cast<uint8_t>(v1 ^ v2);
        r1[i] = v3;
        r2[i] = v3;
        r3[i] = 0u;
    }
}

CHEETAH_NOINLINE void avx128_xor2_oop(uint8_t* dst,
                                      const uint8_t* s0,
                                      const uint8_t* s1,
                                      size_t bytes) noexcept {
    size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const __m128i v = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i)),
                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
    }
    AVX128_NO_VEC_LOOP
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(s0[i] ^ s1[i]);
}

CHEETAH_NOINLINE void avx128_xor3_oop(uint8_t* dst,
                                      const uint8_t* s0,
                                      const uint8_t* s1,
                                      const uint8_t* s2,
                                      size_t bytes) noexcept {
    size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        __m128i v = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i)),
                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)));
        v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
    }
    AVX128_NO_VEC_LOOP
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(s0[i] ^ s1[i] ^ s2[i]);
}

// Single-pass 8-row ascending block derivative (8 output XMMs + 1 temp = 9 / 16 XMMs, 0 spills!).
// Folds all full high blocks + optional partial high tail block before a single write pass.
CHEETAH_NOINLINE void avx128_deriv_8block(uint8_t* base,
                                          size_t row_stride,
                                          const uint8_t* const* full_hi,
                                          uint32_t n_full,
                                          const uint8_t* part_hi,
                                          uint32_t part_cnt,
                                          size_t bytes) noexcept {
    uint8_t* b0 = base;
    uint8_t* b4 = base + 4u * row_stride;
    const size_t s1 = row_stride;
    const size_t s2 = 2u * row_stride;
    const size_t s3 = 3u * row_stride;
    const size_t s4 = 4u * row_stride;
    const size_t s5 = 5u * row_stride;
    const size_t s6 = 6u * row_stride;
    const size_t s7 = 7u * row_stride;
    size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        uint8_t* q0 = b0 + i;
        uint8_t* q4 = b4 + i;
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + s1));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + s2));
        const __m128i v4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
        __m128i o0 = _mm_xor_si128(_mm_xor_si128(v1, v2), v4);
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + s3));
        const __m128i v5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + s1));
        const __m128i v6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + s2));
        __m128i o1 = _mm_xor_si128(v3, v5);
        __m128i o2 = _mm_xor_si128(v3, v6);
        __m128i o4 = _mm_xor_si128(v5, v6);
        const __m128i v7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + s3));
        __m128i o3 = v7;
        __m128i o5 = v7;
        __m128i o6 = v7;
        __m128i o7 = _mm_setzero_si128();
        for (uint32_t h = 0u; h < n_full; ++h) {
            const uint8_t* hp = full_hi[h] + i;
            o0 = _mm_xor_si128(o0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp)));
            o1 = _mm_xor_si128(o1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s1)));
            o2 = _mm_xor_si128(o2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s2)));
            o3 = _mm_xor_si128(o3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s3)));
            o4 = _mm_xor_si128(o4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s4)));
            o5 = _mm_xor_si128(o5, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s5)));
            o6 = _mm_xor_si128(o6, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s6)));
            o7 = _mm_xor_si128(o7, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s7)));
        }
        if (part_cnt != 0u) {
            const uint8_t* hp = part_hi + i;
            o0 = _mm_xor_si128(o0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp)));
            if (part_cnt > 1u) {
                o1 = _mm_xor_si128(o1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s1)));
            }
            if (part_cnt > 2u) {
                o2 = _mm_xor_si128(o2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s2)));
            }
            if (part_cnt > 3u) {
                o3 = _mm_xor_si128(o3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s3)));
            }
            if (part_cnt > 4u) {
                o4 = _mm_xor_si128(o4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s4)));
            }
            if (part_cnt > 5u) {
                o5 = _mm_xor_si128(o5, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s5)));
            }
            if (part_cnt > 6u) {
                o6 = _mm_xor_si128(o6, _mm_loadu_si128(reinterpret_cast<const __m128i*>(hp + s6)));
            }
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), o0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + s1), o1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + s2), o2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + s3), o3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4), o4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + s1), o5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + s2), o6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + s3), o7);
    }
    AVX128_NO_VEC_LOOP
    for (; i < bytes; ++i) {
        uint8_t* q0 = b0 + i;
        uint8_t* q4 = b4 + i;
        const uint8_t v1 = q0[s1];
        const uint8_t v2 = q0[s2];
        const uint8_t v3 = q0[s3];
        const uint8_t v4 = q4[0];
        const uint8_t v5 = q4[s1];
        const uint8_t v6 = q4[s2];
        const uint8_t v7 = q4[s3];
        uint8_t o0 = static_cast<uint8_t>(v1 ^ v2 ^ v4);
        uint8_t o1 = static_cast<uint8_t>(v3 ^ v5);
        uint8_t o2 = static_cast<uint8_t>(v3 ^ v6);
        uint8_t o3 = v7;
        uint8_t o4 = static_cast<uint8_t>(v5 ^ v6);
        uint8_t o5 = v7;
        uint8_t o6 = v7;
        uint8_t o7 = 0u;
        for (uint32_t h = 0u; h < n_full; ++h) {
            const uint8_t* hp = full_hi[h] + i;
            o0 = static_cast<uint8_t>(o0 ^ hp[0]);
            o1 = static_cast<uint8_t>(o1 ^ hp[s1]);
            o2 = static_cast<uint8_t>(o2 ^ hp[s2]);
            o3 = static_cast<uint8_t>(o3 ^ hp[s3]);
            o4 = static_cast<uint8_t>(o4 ^ hp[s4]);
            o5 = static_cast<uint8_t>(o5 ^ hp[s5]);
            o6 = static_cast<uint8_t>(o6 ^ hp[s6]);
            o7 = static_cast<uint8_t>(o7 ^ hp[s7]);
        }
        if (part_cnt != 0u) {
            const uint8_t* hp = part_hi + i;
            o0 = static_cast<uint8_t>(o0 ^ hp[0]);
            if (part_cnt > 1u) o1 = static_cast<uint8_t>(o1 ^ hp[s1]);
            if (part_cnt > 2u) o2 = static_cast<uint8_t>(o2 ^ hp[s2]);
            if (part_cnt > 3u) o3 = static_cast<uint8_t>(o3 ^ hp[s3]);
            if (part_cnt > 4u) o4 = static_cast<uint8_t>(o4 ^ hp[s4]);
            if (part_cnt > 5u) o5 = static_cast<uint8_t>(o5 ^ hp[s5]);
            if (part_cnt > 6u) o6 = static_cast<uint8_t>(o6 ^ hp[s6]);
        }
        q0[0] = o0;
        q0[s1] = o1;
        q0[s2] = o2;
        q0[s3] = o3;
        q4[0] = o4;
        q4[s1] = o5;
        q4[s2] = o6;
        q4[s3] = o7;
    }
}

void avx128_deriv_plane_slab(uint8_t* p0,
                             size_t row_stride,
                             uint32_t len,
                             size_t sb,
                             size_t bytes) noexcept {
    const uint32_t num_full = len >> 3u;
    const uint32_t tail_rows = len & 7u;
    const uint32_t total_blocks = num_full + (tail_rows != 0u ? 1u : 0u);
    const uint32_t max_k = (total_blocks > 1u) ? (floor_log2_local(total_blocks - 1u) + 1u) : 0u;
    const uint8_t* full_hi[29];
    for (uint32_t b = 0u; b < num_full; ++b) {
        uint32_t n_full = 0u;
        const uint8_t* part_hi = nullptr;
        uint32_t part_cnt = 0u;
        for (uint32_t k = 0u; k < max_k; ++k) {
            const uint32_t bit = uint32_t{1u} << k;
            if ((b & bit) == 0u) {
                const uint32_t hb = b | bit;
                if (hb < num_full) {
                    full_hi[n_full++] = p0 + static_cast<size_t>(hb << 3u) * row_stride + sb;
                } else if (hb == num_full && tail_rows != 0u) {
                    part_hi = p0 + static_cast<size_t>(hb << 3u) * row_stride + sb;
                    part_cnt = tail_rows;
                }
            }
        }
        avx128_deriv_8block(p0 + static_cast<size_t>(b << 3u) * row_stride + sb, row_stride,
                            full_hi, n_full, part_hi, part_cnt, bytes);
    }
    if (tail_rows == 0u) return;
    uint8_t* tail_ptr = p0 + static_cast<size_t>(num_full << 3u) * row_stride + sb;
    if (tail_rows == 4u) {
        avx128_deriv_4rows(tail_ptr, row_stride, bytes);
        return;
    }
    for (uint32_t r = 0u; r < tail_rows; ++r) {
        const uint8_t* src_rows[3];
        uint32_t n_src = 0u;
        if ((r & 1u) == 0u && (r | 1u) < tail_rows) {
            src_rows[n_src++] = tail_ptr + static_cast<size_t>(r | 1u) * row_stride;
        }
        if ((r & 2u) == 0u && (r | 2u) < tail_rows) {
            src_rows[n_src++] = tail_ptr + static_cast<size_t>(r | 2u) * row_stride;
        }
        if ((r & 4u) == 0u && (r | 4u) < tail_rows) {
            src_rows[n_src++] = tail_ptr + static_cast<size_t>(r | 4u) * row_stride;
        }
        uint8_t* dst_row = tail_ptr + static_cast<size_t>(r) * row_stride;
        if (n_src == 0u) {
            avx128_zero_buf(dst_row, bytes);
        } else if (n_src == 1u) {
            safe_copy(dst_row, src_rows[0], bytes);
        } else if (n_src == 2u) {
            avx128_xor2_oop(dst_row, src_rows[0], src_rows[1], bytes);
        } else {
            avx128_xor3_oop(dst_row, src_rows[0], src_rows[1], src_rows[2], bytes);
        }
    }
}

void avx128_deriv_novel_plane(uint8_t* p0,
                              size_t row_stride,
                              uint32_t len,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (p0 == nullptr || len == 0u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(len, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t bytes = min_sz(sb_step, byte_end - sb);
        avx128_deriv_plane_slab(p0, row_stride, len, sb, bytes);
        sb += bytes;
    }
}

// ============================================================================
// 11. Sparse-Regime Row-Wise GF(2^32) Primitives (Track W-2, Pure 128-bit VEX)
// ============================================================================

CHEETAH_FORCE_INLINE bool avx128_slab4_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

CHEETAH_FORCE_INLINE bool avx128_slab4_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

void avx128_scale_rows_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !avx128_slab4_valid(dst) ||
        !avx128_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        avx128_scale_gf32_slab(dst, doff, src, soff, coeffs[r], nbytes);
    }
}

void avx128_mul_add_rows_gf32(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t num_rows,
                              const uint32_t* coeffs,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !avx128_slab4_valid(dst) ||
        !avx128_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint32_t c = coeffs[r];
        if (c == 0u) continue;
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        avx128_mul_add_gf32_slab(dst, doff, src, soff, c, nbytes);
    }
}

// Combined lo^hi 1-table GF(2^8) product (cuts multi-target XOR count vs separate lo/hi accs,
// <= 12/16 XMMs live -> 0 XMM spills on GCC 13 & Clang 20).
CHEETAH_FORCE_INLINE __m128i avx128_gf8_mul_1tbl(__m128i x,
                                                 const NibblePair* tbl_base,
                                                 uint8_t c,
                                                 __m128i mask_0f) noexcept {
    const NibblePair* e = &tbl_base[c];
    AVX128_PIN_PTR(e);
    const __m128i lo = load_16b_aligned(e->lo);
    const __m128i t_lo = _mm_shuffle_epi8(lo, _mm_and_si128(x, mask_0f));
    AVX128_PIN_PTR(e);
    const __m128i hi = load_16b_aligned(e->hi);
    const __m128i t_hi = _mm_shuffle_epi8(hi, _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f));
    return _mm_xor_si128(t_lo, t_hi);
}

CHEETAH_FORCE_INLINE void avx128_gf32_mac_xmm(__m128i& a0,
                                              __m128i& a1,
                                              __m128i& a2,
                                              __m128i& a3,
                                              __m128i x0,
                                              __m128i x1,
                                              __m128i x2,
                                              __m128i x3,
                                              uint32_t w,
                                              const LocalTw32* tw,
                                              const NibblePair* tbl_base,
                                              __m128i mask_0f) noexcept {
    if (w == 0u) return;
    if (w == 1u) {
        a0 = _mm_xor_si128(a0, x0);
        a1 = _mm_xor_si128(a1, x1);
        a2 = _mm_xor_si128(a2, x2);
        a3 = _mm_xor_si128(a3, x3);
        return;
    }
    if ((w >> 8u) == 0u) {
        const NibblePair* e = &tbl_base[static_cast<uint8_t>(w)];
        AVX128_PIN_PTR(e);
        const __m128i lo_tbl = load_16b_aligned(e->lo);
        const __m128i hi_tbl = load_16b_aligned(e->hi);
        a0 = _mm_xor_si128(a0, gf8_mul_vec(x0, lo_tbl, hi_tbl, mask_0f));
        a1 = _mm_xor_si128(a1, gf8_mul_vec(x1, lo_tbl, hi_tbl, mask_0f));
        a2 = _mm_xor_si128(a2, gf8_mul_vec(x2, lo_tbl, hi_tbl, mask_0f));
        a3 = _mm_xor_si128(a3, gf8_mul_vec(x3, lo_tbl, hi_tbl, mask_0f));
        return;
    }
    if ((w >> 16u) == 0u) {
        const LocalTw16 tw16 = make_local_tw16(static_cast<uint16_t>(w));
        if (tw16.k0 != 0u) {
            const NibblePair* e = &tbl_base[tw16.k0];
            AVX128_PIN_PTR(e);
            const __m128i lo_tbl = load_16b_aligned(e->lo);
            const __m128i hi_tbl = load_16b_aligned(e->hi);
            const __m128i p0a = gf8_mul_vec(x0, lo_tbl, hi_tbl, mask_0f);
            a0 = _mm_xor_si128(a0, p0a);
            a1 = _mm_xor_si128(a1, p0a);
            const __m128i p0b = gf8_mul_vec(x2, lo_tbl, hi_tbl, mask_0f);
            a2 = _mm_xor_si128(a2, p0b);
            a3 = _mm_xor_si128(a3, p0b);
        }
        if (tw16.k1 != 0u) {
            const NibblePair* e = &tbl_base[tw16.k1];
            AVX128_PIN_PTR(e);
            const __m128i lo_tbl = load_16b_aligned(e->lo);
            const __m128i hi_tbl = load_16b_aligned(e->hi);
            a0 = _mm_xor_si128(a0, gf8_mul_vec(x1, lo_tbl, hi_tbl, mask_0f));
            a2 = _mm_xor_si128(a2, gf8_mul_vec(x3, lo_tbl, hi_tbl, mask_0f));
        }
        if (tw16.k2 != 0u) {
            const NibblePair* e = &tbl_base[tw16.k2];
            AVX128_PIN_PTR(e);
            const __m128i lo_tbl = load_16b_aligned(e->lo);
            const __m128i hi_tbl = load_16b_aligned(e->hi);
            a1 = _mm_xor_si128(a1, gf8_mul_vec(_mm_xor_si128(x0, x1), lo_tbl, hi_tbl, mask_0f));
            a3 = _mm_xor_si128(a3, gf8_mul_vec(_mm_xor_si128(x2, x3), lo_tbl, hi_tbl, mask_0f));
        }
        return;
    }
    const uint8_t* twk = tw->k;
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(x0, tbl_base, twk[0], mask_0f);
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        AVX128_PIN_XMM(a0);
        AVX128_PIN_XMM(a1);
        AVX128_PIN_XMM(a2);
        AVX128_PIN_XMM(a3);
    }
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(x1, tbl_base, twk[1], mask_0f);
        a0 = _mm_xor_si128(a0, t);
        a2 = _mm_xor_si128(a2, t);
        AVX128_PIN_XMM(a0);
        AVX128_PIN_XMM(a2);
    }
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(_mm_xor_si128(x0, x1), tbl_base, twk[2], mask_0f);
        a1 = _mm_xor_si128(a1, t);
        a3 = _mm_xor_si128(a3, t);
        AVX128_PIN_XMM(a1);
        AVX128_PIN_XMM(a3);
    }
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(x2, tbl_base, twk[3], mask_0f);
        a0 = _mm_xor_si128(a0, t);
        a1 = _mm_xor_si128(a1, t);
        AVX128_PIN_XMM(a0);
        AVX128_PIN_XMM(a1);
    }
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(x3, tbl_base, twk[4], mask_0f);
        a0 = _mm_xor_si128(a0, t);
        AVX128_PIN_XMM(a0);
    }
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(_mm_xor_si128(x2, x3), tbl_base, twk[5], mask_0f);
        a1 = _mm_xor_si128(a1, t);
        AVX128_PIN_XMM(a1);
    }
    x0 = _mm_xor_si128(x0, x2);
    x1 = _mm_xor_si128(x1, x3);
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(x0, tbl_base, twk[6], mask_0f);
        a2 = _mm_xor_si128(a2, t);
        a3 = _mm_xor_si128(a3, t);
        AVX128_PIN_XMM(a2);
        AVX128_PIN_XMM(a3);
    }
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(x1, tbl_base, twk[7], mask_0f);
        a2 = _mm_xor_si128(a2, t);
        AVX128_PIN_XMM(a2);
    }
    AVX128_PIN_PTR(twk);
    {
        const __m128i t = avx128_gf8_mul_1tbl(_mm_xor_si128(x0, x1), tbl_base, twk[8], mask_0f);
        a3 = _mm_xor_si128(a3, t);
        AVX128_PIN_XMM(a3);
    }
}

CHEETAH_NOINLINE_NOVEC void avx128_mac4_row_slice_tail(uint8_t* const dp[4],
                                                       const uint8_t* const p0[4],
                                                       const uint8_t* const p1[4],
                                                       const uint8_t* const p2[4],
                                                       const uint8_t* const p3[4],
                                                       uint32_t k0,
                                                       uint32_t k1,
                                                       uint32_t k2,
                                                       uint32_t k3,
                                                       size_t i,
                                                       size_t nbytes) noexcept {
    AVX128_NO_VEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t v0 =
            (k0 != 0u) ? local_gf32_pack4(p0[0][i], p0[1][i], p0[2][i], p0[3][i]) : 0u;
        const uint32_t v1 =
            (k1 != 0u) ? local_gf32_pack4(p1[0][i], p1[1][i], p1[2][i], p1[3][i]) : 0u;
        const uint32_t v2 =
            (k2 != 0u) ? local_gf32_pack4(p2[0][i], p2[1][i], p2[2][i], p2[3][i]) : 0u;
        const uint32_t v3 =
            (k3 != 0u) ? local_gf32_pack4(p3[0][i], p3[1][i], p3[2][i], p3[3][i]) : 0u;
        uint32_t acc = 0u;
        if (k0 != 0u) acc ^= gf32_mul_lut(v0, k0);
        if (k1 != 0u) acc ^= gf32_mul_lut(v1, k1);
        if (k2 != 0u) acc ^= gf32_mul_lut(v2, k2);
        if (k3 != 0u) acc ^= gf32_mul_lut(v3, k3);
        dp[0][i] = static_cast<uint8_t>(acc & 0xFFu);
        dp[1][i] = static_cast<uint8_t>((acc >> 8u) & 0xFFu);
        dp[2][i] = static_cast<uint8_t>((acc >> 16u) & 0xFFu);
        dp[3][i] = static_cast<uint8_t>(acc >> 24u);
    }
}

// Fused single-pass 4-way GF(2^32) row MAC (register-resident XMM accs, 0 XMM spills,
// reads all 4 inputs before storing each 16 B strip / scalar byte -> exact s0 == dst safe).
CHEETAH_NOINLINE void avx128_mac4_row_slice_gf32(uint8_t* const dp[4],
                                                 const uint8_t* const p0[4],
                                                 const uint8_t* const p1[4],
                                                 const uint8_t* const p2[4],
                                                 const uint8_t* const p3[4],
                                                 uint32_t k0,
                                                 uint32_t k1,
                                                 uint32_t k2,
                                                 uint32_t k3,
                                                 size_t nbytes) noexcept {
    if ((k0 | k1 | k2 | k3) == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) avx128_zero_buf(dp[q], nbytes);
        return;
    }
    size_t i = 0u;
    if (nbytes >= 16u) {
        const LocalTw32 tw0 = ((k0 >> 16u) != 0u) ? make_local_tw32(k0) : LocalTw32{};
        const LocalTw32 tw1 = ((k1 >> 16u) != 0u) ? make_local_tw32(k1) : LocalTw32{};
        const LocalTw32 tw2 = ((k2 >> 16u) != 0u) ? make_local_tw32(k2) : LocalTw32{};
        const LocalTw32 tw3 = ((k3 >> 16u) != 0u) ? make_local_tw32(k3) : LocalTw32{};
        const NibblePair* tbl_base = kNibbleTbl.entry;
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (; nbytes - i >= 16u; i += 16u) {
            __m128i a0 = _mm_setzero_si128();
            __m128i a1 = _mm_setzero_si128();
            __m128i a2 = _mm_setzero_si128();
            __m128i a3 = _mm_setzero_si128();
            if (k0 != 0u) {
                avx128_gf32_mac_xmm(a0, a1, a2, a3,
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[0] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[1] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[2] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[3] + i)),
                                    k0, &tw0, tbl_base, mask_0f);
            }
            if (k1 != 0u) {
                avx128_gf32_mac_xmm(a0, a1, a2, a3,
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[0] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[1] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[2] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[3] + i)),
                                    k1, &tw1, tbl_base, mask_0f);
            }
            if (k2 != 0u) {
                avx128_gf32_mac_xmm(a0, a1, a2, a3,
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[0] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[1] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[2] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[3] + i)),
                                    k2, &tw2, tbl_base, mask_0f);
            }
            if (k3 != 0u) {
                avx128_gf32_mac_xmm(a0, a1, a2, a3,
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[0] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[1] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[2] + i)),
                                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[3] + i)),
                                    k3, &tw3, tbl_base, mask_0f);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[0] + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[1] + i), a1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[2] + i), a2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[3] + i), a3);
        }
    }
    if (i < nbytes) {
        avx128_mac4_row_slice_tail(dp, p0, p1, p2, p3, k0, k1, k2, k3, i, nbytes);
    }
}

void avx128_mac4_rows_gf32(PlaneSlab dst,
                           ConstPlaneSlab s0,
                           ConstPlaneSlab s1,
                           ConstPlaneSlab s2,
                           ConstPlaneSlab s3,
                           uint32_t num_rows,
                           const uint32_t* c0,
                           const uint32_t* c1,
                           const uint32_t* c2,
                           const uint32_t* c3,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || !avx128_slab4_valid(dst) ||
        !avx128_slab4_valid(s0) || !avx128_slab4_valid(s1) || !avx128_slab4_valid(s2) ||
        !avx128_slab4_valid(s3) || c0 == nullptr || c1 == nullptr || c2 == nullptr ||
        c3 == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t od = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t o0 = static_cast<size_t>(r) * s0.row_stride + byte_begin;
        const size_t o1 = static_cast<size_t>(r) * s1.row_stride + byte_begin;
        const size_t o2 = static_cast<size_t>(r) * s2.row_stride + byte_begin;
        const size_t o3 = static_cast<size_t>(r) * s3.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
        const uint8_t* const p0[4] = {s0.p[0] + o0, s0.p[1] + o0, s0.p[2] + o0, s0.p[3] + o0};
        const uint8_t* const p1[4] = {s1.p[0] + o1, s1.p[1] + o1, s1.p[2] + o1, s1.p[3] + o1};
        const uint8_t* const p2[4] = {s2.p[0] + o2, s2.p[1] + o2, s2.p[2] + o2, s2.p[3] + o2};
        const uint8_t* const p3[4] = {s3.p[0] + o3, s3.p[1] + o3, s3.p[2] + o3, s3.p[3] + o3};
        avx128_mac4_row_slice_gf32(dp, p0, p1, p2, p3, c0[r], c1[r], c2[r], c3[r], nbytes);
    }
}

void avx128_mac4_dual_rows_gf32(PlaneSlab dst,
                                ConstPlaneSlab s0,
                                ConstPlaneSlab s1,
                                ConstPlaneSlab s2,
                                ConstPlaneSlab s3,
                                uint32_t num_rows,
                                const uint32_t* cL0,
                                const uint32_t* cL1,
                                const uint32_t* cL2,
                                const uint32_t* cL3,
                                const uint32_t* cR0,
                                const uint32_t* cR1,
                                const uint32_t* cR2,
                                const uint32_t* cR3,
                                size_t w,
                                size_t r_off) noexcept {
    if (num_rows == 0u || w == 0u || w > r_off || r_off > (~size_t{0u} - w) ||
        !avx128_slab4_valid(dst) || !avx128_slab4_valid(s0) || !avx128_slab4_valid(s1) ||
        !avx128_slab4_valid(s2) || !avx128_slab4_valid(s3) || cL0 == nullptr || cL1 == nullptr ||
        cL2 == nullptr || cL3 == nullptr || cR0 == nullptr || cR1 == nullptr || cR2 == nullptr ||
        cR3 == nullptr) {
        return;
    }
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t od = static_cast<size_t>(r) * dst.row_stride;
        const size_t o0 = static_cast<size_t>(r) * s0.row_stride;
        const size_t o1 = static_cast<size_t>(r) * s1.row_stride;
        const size_t o2 = static_cast<size_t>(r) * s2.row_stride;
        const size_t o3 = static_cast<size_t>(r) * s3.row_stride;
        {
            uint8_t* const dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
            const uint8_t* const p0[4] = {s0.p[0] + o0, s0.p[1] + o0, s0.p[2] + o0, s0.p[3] + o0};
            const uint8_t* const p1[4] = {s1.p[0] + o1, s1.p[1] + o1, s1.p[2] + o1, s1.p[3] + o1};
            const uint8_t* const p2[4] = {s2.p[0] + o2, s2.p[1] + o2, s2.p[2] + o2, s2.p[3] + o2};
            const uint8_t* const p3[4] = {s3.p[0] + o3, s3.p[1] + o3, s3.p[2] + o3, s3.p[3] + o3};
            avx128_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cL0[r], cL1[r], cL2[r], cL3[r], w);
        }
        {
            uint8_t* const dp[4] = {dst.p[0] + od + r_off, dst.p[1] + od + r_off,
                                    dst.p[2] + od + r_off, dst.p[3] + od + r_off};
            const uint8_t* const p0[4] = {s0.p[0] + o0 + r_off, s0.p[1] + o0 + r_off,
                                          s0.p[2] + o0 + r_off, s0.p[3] + o0 + r_off};
            const uint8_t* const p1[4] = {s1.p[0] + o1 + r_off, s1.p[1] + o1 + r_off,
                                          s1.p[2] + o1 + r_off, s1.p[3] + o1 + r_off};
            const uint8_t* const p2[4] = {s2.p[0] + o2 + r_off, s2.p[1] + o2 + r_off,
                                          s2.p[2] + o2 + r_off, s2.p[3] + o2 + r_off};
            const uint8_t* const p3[4] = {s3.p[0] + o3 + r_off, s3.p[1] + o3 + r_off,
                                          s3.p[2] + o3 + r_off, s3.p[3] + o3 + r_off};
            avx128_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cR0[r], cR1[r], cR2[r], cR3[r], w);
        }
    }
}

// ============================================================================
// Pure-POD KernelTable Export (All 51 Slots Explicitly Initialized)
// ============================================================================

constexpr KernelTable kAvx128KernelTable{
    IsaLevel::Avx128,
    "AVX128",
    &avx128_xor_buf,
    &avx128_apply_affine_gf8,
    &avx128_scale_gf8,
    &avx128_mul_add_gf8,
    &avx128_scale_gf16,
    &avx128_mul_add_gf16,
    &avx128_scale_gf32,
    &avx128_mul_add_gf32,
    &avx128_bfly_r2_fwd_gf8,
    &avx128_bfly_r2_inv_gf8,
    &avx128_bfly_r2_fwd_gf16,
    &avx128_bfly_r2_inv_gf16,
    &avx128_bfly_r2_fwd_gf32,
    &avx128_bfly_r2_inv_gf32,
    &avx128_matmul_gf8,
    &avx128_matmul_gf16,
    &avx128_matmul_gf32,
    &avx128_fft_gf8,
    &avx128_ifft_gf8,
    &avx128_fft_gf16,
    &avx128_ifft_gf16,
    &avx128_fft_gf32,
    &avx128_ifft_gf32,
    &avx128_ifft_pruned_gf8,
    &avx128_ifft_pruned_gf16,
    &avx128_ifft_pruned_gf32,
    &avx128_fft_subcoset_gf8,
    &avx128_fft_subcoset_gf16,
    &avx128_fft_subcoset_gf32,
    &avx128_fft_targets_gf8,
    &avx128_fft_targets_gf16,
    &avx128_fft_targets_gf32,
    &avx128_ifft_online_step_gf8,
    &avx128_ifft_online_step_gf16,
    &avx128_ifft_online_step_gf32,
    &avx128_deriv_novel_plane,
    &detail::scalar_batch_inv_gf16,
    &detail::scalar_batch_inv_gf32,
    &detail::scalar_lch_fft_1d_gf16,
    &detail::scalar_lch_ifft_1d_gf16,
    &detail::scalar_eval_point_gf8,
    &detail::scalar_eval_point_gf16,
    &detail::scalar_eval_point_gf32,
    &detail::scalar_eval_subcoset_small_gf8,
    &detail::scalar_eval_subcoset_small_gf16,
    &detail::scalar_eval_subcoset_small_gf32,
    &detail::scalar_mul_vec_gf32,
    &avx128_scale_rows_gf32,
    &avx128_mul_add_rows_gf32,
    &avx128_mac4_rows_gf32,
    &avx128_mac4_dual_rows_gf32,
};

static_assert(detail::kernel_table_slots_complete(kAvx128KernelTable),
              "kAvx128KernelTable must explicitly initialize all 51 KernelTable slots");
static_assert(detail::kernel_table_ext_scalar_slot_count(kAvx128KernelTable) <= 11u,
              "kAvx128KernelTable scalar-slot ratchet exceeded (max 11 direct scalar slots)");
static_assert(kAvx128KernelTable.scale_rows_gf32 != &detail::scalar_scale_rows_gf32 &&
                  kAvx128KernelTable.mul_add_rows_gf32 != &detail::scalar_mul_add_rows_gf32 &&
                  kAvx128KernelTable.mac4_rows_gf32 != &detail::scalar_mac4_rows_gf32 &&
                  kAvx128KernelTable.mac4_dual_rows_gf32 != &detail::scalar_mac4_dual_rows_gf32,
              "kAvx128KernelTable must bind native 128-bit SIMD Section 11 row kernels");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx128() noexcept {
    return kAvx128KernelTable;
}

}  // namespace detail

}  // namespace serval

#endif  // defined(__x86_64__) || defined(_M_X64)
