// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 512-bit AVX-512F+BW+VL+DQ + GFNI Compute Kernels for Serval (zero PCLMUL/VPCLMULQDQ).
// Targets Zen 5 / 32-ZMM architectures (`zmm0..zmm31`) with:
//   - _mm512_gf2p8mul_epi8 (`vgf2p8mulb`) & _mm512_gf2p8affine_epi64_epi8 (`vgf2p8affineqb`)
//   - _mm512_ternarylogic_epi64 (0x96 `vpternlogq`, GCC V8DI) for single-cycle 3-input XOR
//   - Guard-page-safe `__mmask64` masked loads/stores for zero-overhead odd byte tails
//   - Clean 64B/iter Fused Radix-8 GF(2^8) (all 7 twiddles hoisted, 5 GPRs, 0 spills)
//   - Fused Radix-4 PhiLCH16 (all 9 Karatsuba twiddles hoisted, 5 GPRs, 0 spills)
//   - Double-collapsed PhiLCH32 (GF8 R8 + PhiLCH16 R4 + hoisted-twiddle GF32 R2, 0 spills)
//   - 3-level L3/L2/L1d cache-hierarchy FFT tiling + wide Cauchy matmul (16/8/4 rows, 0 spills)
//   - Strict zero-COMDAT discipline (exports strictly 1 global symbol: get_kernels_avx512_gfni).
//
// Spill claims ("0 spills") in this file are verified by objdump on GCC 13.3 -O3 (the CMake
// toolchain): 0 hot-loop ZMM stack spills in every *_group / *_tile leaf. Clang 20.1.8 -O3 matches
// except gf16_r4_quarter_oop_group (2 twiddle reloads per 64B) and the out-of-place
// gf32_r4_fwd_oop_group<ImaginaryV/DiagonalV> (hoisted 6-ZMM twiddle + 8 plane pointers: ~5 slots).

// MSVC ARM64EC defines _M_X64 too, but has no AVX-512: exclude it explicitly.
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__)
# error "src/internal/kernels/kernels_avx512_gfni.cpp must be compiled with AVX-512F+BW+VL+DQ"
#endif

// Reject every x86 extension that probe_host_caps() never checks for the Avx512Gfni tier (it requires
// only SSE..SSE4.2/POPCNT/AVX/AVX2/FMA/BMI1/BMI2/F16C/AVX-512F+CD+BW+VL+DQ + GFNI), so the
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
    defined(__3dNOW_A__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__)
# error "src/internal/kernels/kernels_avx512_gfni.cpp: unprobed ISA extension enabled (only the Avx512Gfni tier set is allowed)"
#endif

#if (!defined(_MSC_VER) || defined(__clang__)) && !defined(__GFNI__)
# error "src/internal/kernels/kernels_avx512_gfni.cpp must be compiled with -mgfni"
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


namespace serval {

namespace {

constexpr uint32_t kLocalTowerDim = 32u;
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
    uint8_t alpha_mul[256]{};  // 0x20 * x in GF(2^8)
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

struct LocalGf8MulMat {
    uint64_t m[256]{};
};

constexpr LocalGf8MulMat make_local_gf8_mul_mat() noexcept {
    LocalGf8MulMat t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        t.m[c] = gf8_affine_matrix(static_cast<uint8_t>(c));
    }
    return t;
}

inline constexpr LocalGf8MulMat kLocalGf8MulMat = make_local_gf8_mul_mat();

constexpr uint8_t l_gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kLocalGf8.exp[static_cast<uint32_t>(kLocalGf8.log[a]) +
                         static_cast<uint32_t>(kLocalGf8.log[b])];
}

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

constexpr uint16_t l_gf16_sq(uint16_t a) noexcept {
    const uint8_t a0_sq = kLocalGf8.sq[a & 0xFFu];
    const uint8_t a1_sq = kLocalGf8.sq[a >> 8u];
    return static_cast<uint16_t>(
        static_cast<uint16_t>(a0_sq ^ kLocalGf8.alpha_mul[a1_sq]) |
        (static_cast<uint16_t>(a1_sq) << 8u));
}

constexpr uint32_t l_gf32_sq(uint32_t a) noexcept {
    const uint16_t a0_sq = l_gf16_sq(static_cast<uint16_t>(a & 0xFFFFu));
    const uint16_t a1_sq = l_gf16_sq(static_cast<uint16_t>(a >> 16u));
    const uint16_t lo = static_cast<uint16_t>(a0_sq ^ l_gf16_mul(kLocalBeta, a1_sq));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(a1_sq) << 16u);
}

struct LocalTowerTables {
    uint32_t basis[kLocalTowerDim]{};
    uint32_t s_basis[kLocalTowerDim][kLocalTowerDim]{};
    uint32_t tw_diff[kLocalTowerDim][kLocalTowerDim]{};
};

constexpr LocalTowerTables make_local_tower_tables() noexcept {
    LocalTowerTables t{};
    for (uint32_t j = 0u; j < 8u; ++j) {
        t.basis[j] = static_cast<uint32_t>(kLocalCantor8[j]);
        t.basis[8u + j] = static_cast<uint32_t>(kLocalCantor8[j]) << 8u;
        t.basis[16u + j] = static_cast<uint32_t>(kLocalCantor8[j]) << 16u;
        t.basis[24u + j] = static_cast<uint32_t>(kLocalCantor8[j]) << 24u;
    }
    for (uint32_t k = 0u; k < kLocalTowerDim; ++k) {
        t.s_basis[0][k] = t.basis[k];
    }
    for (uint32_t j = 0u; j + 1u < kLocalTowerDim; ++j) {
        for (uint32_t k = 0u; k < kLocalTowerDim; ++k) {
            const uint32_t sv = t.s_basis[j][k];
            t.s_basis[j + 1u][k] = l_gf32_sq(sv) ^ sv;
        }
    }
    for (uint32_t st = 0u; st < kLocalTowerDim; ++st) {
        uint32_t pref = 0u;
        for (uint32_t m = 0u; st + 1u + m < kLocalTowerDim; ++m) {
            pref ^= t.s_basis[st][st + 1u + m];
            t.tw_diff[st][m] = pref;
        }
    }
    return t;
}

inline constexpr LocalTowerTables kLocalTower = make_local_tower_tables();

// ============================================================================
// Local Scalar & Descriptor Utilities (Zero External Inline Calls)
[[maybe_unused]] SERVAL_FORCE_INLINE uint32_t ctz32_local(uint32_t x) noexcept {
    if (x == 0u) {
        return 32u;
    }
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0ul;
    _BitScanForward(&idx, static_cast<unsigned long>(x));
    return static_cast<uint32_t>(idx);
#else
    uint32_t r = 0u;
    __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x) : "cc");
    return r;
#endif
}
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
// 512-bit Primitive Helpers (`vpternlogq` 0x96 + Guard-Page-Safe __mmask64)
// ============================================================================

// Use epi64 (`vpternlogq`, GCC V8DI) matching __m512i so GCC coalesces accumulators with 0 spills!
SERVAL_FORCE_INLINE __m512i zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

// Precondition: rem in [0, 63] (caller MUST guard `rem < 64u`; rem == 0 yields mask 0).
SERVAL_FORCE_INLINE __mmask64 tail_mask64(size_t rem) noexcept {
    return static_cast<__mmask64>((uint64_t{1ull} << rem) - 1ull);
}

SERVAL_FORCE_INLINE __m512i zmm_bcast8(uint8_t c) noexcept {
    long long v = static_cast<long long>(kLocalGf8MulMat.m[c]);
#if defined(__clang__) && (__clang_major__ < 19)
    __asm__("" : "+r"(v));
#endif
    return _mm512_set1_epi64(v);
}

SERVAL_FORCE_INLINE __m512i zmm_gfmul(__m512i a, __m512i mat) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(a, mat, 0);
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

enum class Tw32Kind : uint8_t {
    Zero = 0u,
    Subfield8 = 1u,
    Subfield16 = 2u,
    ImaginaryV = 3u,
    DiagonalV = 4u,
    General = 5u,
};

struct Tw32Vec {
    __m512i k00, k01, k02;
    __m512i k10, k11, k12;
    __m512i k20, k21, k22;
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

template <Tw32Kind Kind>
SERVAL_FORCE_INLINE Tw32Vec bcast_tw32_kind(const Tw32Bytes& tw) noexcept {
    const __m512i z = _mm512_setzero_si512();
    Tw32Vec v{z, z, z, z, z, z, z, z, z};
    if constexpr (Kind == Tw32Kind::Subfield8) {
        v.k00 = zmm_bcast8(tw.k[0]);
    } else if constexpr (Kind == Tw32Kind::Subfield16) {
        v.k00 = zmm_bcast8(tw.k[0]);
        v.k01 = zmm_bcast8(tw.k[1]);
        v.k02 = zmm_bcast8(tw.k[2]);
    } else if constexpr (Kind == Tw32Kind::ImaginaryV) {
        v.k10 = zmm_bcast8(tw.k[3]);
        v.k11 = zmm_bcast8(tw.k[4]);
        v.k12 = zmm_bcast8(tw.k[5]);
        v.k20 = zmm_bcast8(tw.k[6]);
        v.k21 = zmm_bcast8(tw.k[7]);
        v.k22 = zmm_bcast8(tw.k[8]);
    } else if constexpr (Kind == Tw32Kind::DiagonalV) {
        v.k00 = zmm_bcast8(tw.k[0]);
        v.k01 = zmm_bcast8(tw.k[1]);
        v.k02 = zmm_bcast8(tw.k[2]);
        v.k10 = zmm_bcast8(tw.k[3]);
        v.k11 = zmm_bcast8(tw.k[4]);
        v.k12 = zmm_bcast8(tw.k[5]);
    } else if constexpr (Kind == Tw32Kind::General) {
        v.k00 = zmm_bcast8(tw.k[0]);
        v.k01 = zmm_bcast8(tw.k[1]);
        v.k02 = zmm_bcast8(tw.k[2]);
        v.k10 = zmm_bcast8(tw.k[3]);
        v.k11 = zmm_bcast8(tw.k[4]);
        v.k12 = zmm_bcast8(tw.k[5]);
        v.k20 = zmm_bcast8(tw.k[6]);
        v.k21 = zmm_bcast8(tw.k[7]);
        v.k22 = zmm_bcast8(tw.k[8]);
    }
    return v;
}

// Reassociated GF(2^32) standalone multiply (6 logicals vs 10): c = a * w.
SERVAL_FORCE_INLINE void gf32_mul_reassoc_zmm(__m512i a0,
                                               __m512i a1,
                                               __m512i a2,
                                               __m512i a3,
                                               const Tw32Vec& v,
                                               __m512i& c0,
                                               __m512i& c1,
                                               __m512i& c2,
                                               __m512i& c3) noexcept {
    const __m512i p0_0 = zmm_gfmul(a0, v.k00);
    const __m512i p0_1 = zmm_gfmul(a1, v.k01);
    const __m512i p0_2 = zmm_gfmul(_mm512_xor_si512(a0, a1), v.k02);
    const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
    const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);
    const __m512i p1_0 = zmm_gfmul(a2, v.k10);
    const __m512i p1_1 = zmm_gfmul(a3, v.k11);
    const __m512i p1_2 = zmm_gfmul(_mm512_xor_si512(a2, a3), v.k12);
    c0 = zmm_xor3(p0_lo, p1_0, p1_1);
    c1 = zmm_xor3(p0_hi, p1_0, p1_2);
    const __m512i u0 = _mm512_xor_si512(a0, a2);
    const __m512i u1 = _mm512_xor_si512(a1, a3);
    const __m512i p2_0 = zmm_gfmul(u0, v.k20);
    const __m512i p2_1 = zmm_gfmul(u1, v.k21);
    const __m512i p2_2 = zmm_gfmul(_mm512_xor_si512(u0, u1), v.k22);
    c2 = zmm_xor3(p0_lo, p2_0, p2_1);
    c3 = zmm_xor3(p0_hi, p2_0, p2_2);
}

// Reassociated GF(2^32) MAC: x ^= w * y (8 vpternlogq for General, 6 muls for ImaginaryV/DiagonalV).
template <Tw32Kind Kind>
SERVAL_FORCE_INLINE void gf32_mac_kind_zmm(__m512i& x0,
                                            __m512i& x1,
                                            __m512i& x2,
                                            __m512i& x3,
                                            __m512i y0,
                                            __m512i y1,
                                            __m512i y2,
                                            __m512i y3,
                                            const Tw32Vec& v) noexcept {
    if constexpr (Kind == Tw32Kind::Zero) {
        (void)x0;
        (void)x1;
        (void)x2;
        (void)x3;
        (void)y0;
        (void)y1;
        (void)y2;
        (void)y3;
        (void)v;
    } else if constexpr (Kind == Tw32Kind::Subfield8) {
        x0 = _mm512_xor_si512(x0, zmm_gfmul(y0, v.k00));
        x1 = _mm512_xor_si512(x1, zmm_gfmul(y1, v.k00));
        x2 = _mm512_xor_si512(x2, zmm_gfmul(y2, v.k00));
        x3 = _mm512_xor_si512(x3, zmm_gfmul(y3, v.k00));
    } else if constexpr (Kind == Tw32Kind::Subfield16) {
        {
            const __m512i p0 = zmm_gfmul(y0, v.k00);
            const __m512i p1 = zmm_gfmul(y1, v.k01);
            x0 = zmm_xor3(x0, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(y0, y1), v.k02);
            x1 = zmm_xor3(x1, p0, p2);
        }
        {
            const __m512i p0 = zmm_gfmul(y2, v.k00);
            const __m512i p1 = zmm_gfmul(y3, v.k01);
            x2 = zmm_xor3(x2, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(y2, y3), v.k02);
            x3 = zmm_xor3(x3, p0, p2);
        }
    } else if constexpr (Kind == Tw32Kind::ImaginaryV) {
        {
            const __m512i p1_0 = zmm_gfmul(y2, v.k10);
            const __m512i p1_1 = zmm_gfmul(y3, v.k11);
            x0 = zmm_xor3(x0, p1_0, p1_1);
            const __m512i p1_2 = zmm_gfmul(_mm512_xor_si512(y2, y3), v.k12);
            x1 = zmm_xor3(x1, p1_0, p1_2);
        }
        {
            const __m512i u0 = _mm512_xor_si512(y0, y2);
            const __m512i u1 = _mm512_xor_si512(y1, y3);
            const __m512i p2_0 = zmm_gfmul(u0, v.k20);
            const __m512i p2_1 = zmm_gfmul(u1, v.k21);
            x2 = zmm_xor3(x2, p2_0, p2_1);
            const __m512i p2_2 = zmm_gfmul(_mm512_xor_si512(u0, u1), v.k22);
            x3 = zmm_xor3(x3, p2_0, p2_2);
        }
    } else if constexpr (Kind == Tw32Kind::DiagonalV) {
        {
            const __m512i p0_0 = zmm_gfmul(y0, v.k00);
            const __m512i p0_1 = zmm_gfmul(y1, v.k01);
            x0 = zmm_xor3(x0, p0_0, p0_1);
            x2 = zmm_xor3(x2, p0_0, p0_1);
            const __m512i p0_2 = zmm_gfmul(_mm512_xor_si512(y0, y1), v.k02);
            x1 = zmm_xor3(x1, p0_0, p0_2);
            x3 = zmm_xor3(x3, p0_0, p0_2);
        }
        {
            const __m512i p1_0 = zmm_gfmul(y2, v.k10);
            const __m512i p1_1 = zmm_gfmul(y3, v.k11);
            x0 = zmm_xor3(x0, p1_0, p1_1);
            const __m512i p1_2 = zmm_gfmul(_mm512_xor_si512(y2, y3), v.k12);
            x1 = zmm_xor3(x1, p1_0, p1_2);
        }
    } else {
        {
            const __m512i p0_0 = zmm_gfmul(y0, v.k00);
            const __m512i p0_1 = zmm_gfmul(y1, v.k01);
            x0 = zmm_xor3(x0, p0_0, p0_1);
            x2 = zmm_xor3(x2, p0_0, p0_1);
            const __m512i p0_2 = zmm_gfmul(_mm512_xor_si512(y0, y1), v.k02);
            x1 = zmm_xor3(x1, p0_0, p0_2);
            x3 = zmm_xor3(x3, p0_0, p0_2);
        }
        {
            const __m512i p1_0 = zmm_gfmul(y2, v.k10);
            const __m512i p1_1 = zmm_gfmul(y3, v.k11);
            x0 = zmm_xor3(x0, p1_0, p1_1);
            const __m512i p1_2 = zmm_gfmul(_mm512_xor_si512(y2, y3), v.k12);
            x1 = zmm_xor3(x1, p1_0, p1_2);
        }
        {
            const __m512i u0 = _mm512_xor_si512(y0, y2);
            const __m512i u1 = _mm512_xor_si512(y1, y3);
            const __m512i p2_0 = zmm_gfmul(u0, v.k20);
            const __m512i p2_1 = zmm_gfmul(u1, v.k21);
            x2 = zmm_xor3(x2, p2_0, p2_1);
            const __m512i p2_2 = zmm_gfmul(_mm512_xor_si512(u0, u1), v.k22);
            x3 = zmm_xor3(x3, p2_0, p2_2);
        }
    }
}

// Dual streamed GF(2^32) MAC sharing one tw: (xa += w*ya, xb += w*yb). Each of the 9 twiddle bytes is
// broadcast once (vgf2p8mulb has no embedded-broadcast form) and reused for both row pairs:
// 16 data + 3 broadcasts + <= 4 temps live, vs 2x the vpbroadcastb traffic of two separate MACs.
template <Tw32Kind Kind = Tw32Kind::General>
SERVAL_FORCE_INLINE void gf32_mac_streamed_dual_zmm(__m512i& xa0, __m512i& xa1, __m512i& xa2,
                                                     __m512i& xa3, __m512i ya0, __m512i ya1,
                                                     __m512i ya2, __m512i ya3, __m512i& xb0,
                                                     __m512i& xb1, __m512i& xb2, __m512i& xb3,
                                                     __m512i yb0, __m512i yb1, __m512i yb2,
                                                     __m512i yb3, const Tw32Bytes* tw) noexcept {
    const uint8_t* tk = tw->k;
    if constexpr (Kind != Tw32Kind::ImaginaryV) {
        AVX512_ASM_BARRIER("+r"(tk));
        const __m512i c0 = zmm_bcast8(tk[0]);
        const __m512i c1 = zmm_bcast8(tk[1]);
        const __m512i c2 = zmm_bcast8(tk[2]);
        {
            const __m512i p0 = zmm_gfmul(ya0, c0);
            const __m512i p1 = zmm_gfmul(ya1, c1);
            xa0 = zmm_xor3(xa0, p0, p1);
            xa2 = zmm_xor3(xa2, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(ya0, ya1), c2);
            xa1 = zmm_xor3(xa1, p0, p2);
            xa3 = zmm_xor3(xa3, p0, p2);
        }
        {
            const __m512i p0 = zmm_gfmul(yb0, c0);
            const __m512i p1 = zmm_gfmul(yb1, c1);
            xb0 = zmm_xor3(xb0, p0, p1);
            xb2 = zmm_xor3(xb2, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(yb0, yb1), c2);
            xb1 = zmm_xor3(xb1, p0, p2);
            xb3 = zmm_xor3(xb3, p0, p2);
        }
    }
    AVX512_ASM_BARRIER("+r"(tk));
    {
        const __m512i c3 = zmm_bcast8(tk[3]);
        const __m512i c4 = zmm_bcast8(tk[4]);
        const __m512i c5 = zmm_bcast8(tk[5]);
        {
            const __m512i p0 = zmm_gfmul(ya2, c3);
            const __m512i p1 = zmm_gfmul(ya3, c4);
            xa0 = zmm_xor3(xa0, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(ya2, ya3), c5);
            xa1 = zmm_xor3(xa1, p0, p2);
        }
        {
            const __m512i p0 = zmm_gfmul(yb2, c3);
            const __m512i p1 = zmm_gfmul(yb3, c4);
            xb0 = zmm_xor3(xb0, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(yb2, yb3), c5);
            xb1 = zmm_xor3(xb1, p0, p2);
        }
    }
    if constexpr (Kind != Tw32Kind::DiagonalV) {
        AVX512_ASM_BARRIER("+r"(tk));
        const __m512i c6 = zmm_bcast8(tk[6]);
        const __m512i c7 = zmm_bcast8(tk[7]);
        const __m512i c8 = zmm_bcast8(tk[8]);
        {
            const __m512i u0 = _mm512_xor_si512(ya0, ya2);
            const __m512i u1 = _mm512_xor_si512(ya1, ya3);
            const __m512i p0 = zmm_gfmul(u0, c6);
            const __m512i p1 = zmm_gfmul(u1, c7);
            xa2 = zmm_xor3(xa2, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(u0, u1), c8);
            xa3 = zmm_xor3(xa3, p0, p2);
        }
        {
            const __m512i u0 = _mm512_xor_si512(yb0, yb2);
            const __m512i u1 = _mm512_xor_si512(yb1, yb3);
            const __m512i p0 = zmm_gfmul(u0, c6);
            const __m512i p1 = zmm_gfmul(u1, c7);
            xb2 = zmm_xor3(xb2, p0, p1);
            const __m512i p2 = zmm_gfmul(_mm512_xor_si512(u0, u1), c8);
            xb3 = zmm_xor3(xb3, p0, p2);
        }
    }
}

// ============================================================================
// 1. Contiguous Vector Primitives (512-bit + Guard-Page-Safe __mmask64 Tail)
//    All `scale_*`, `mul_add_*`, and `apply_affine_gf8` are alias-safe (dst == src).
// ============================================================================

void gfni512_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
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
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, s0));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i d0 = _mm512_maskz_loadu_epi8(m, dst + i);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(d0, s0));
    }
}

void gfni512_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(dst, src, nbytes);
        return;
    }
    const __m512i vc = zmm_bcast8(c);
    size_t i = 0u;
    for (; nbytes - i >= 256u; i += 256u) {
        const __m512i s0 = _mm512_loadu_si512(src + i);
        const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
        const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
        const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
        _mm512_storeu_si512(dst + i, zmm_gfmul(s0, vc));
        _mm512_storeu_si512(dst + i + 64u, zmm_gfmul(s1, vc));
        _mm512_storeu_si512(dst + i + 128u, zmm_gfmul(s2, vc));
        _mm512_storeu_si512(dst + i + 192u, zmm_gfmul(s3, vc));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, zmm_gfmul(s0, vc));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, zmm_gfmul(s0, vc));
    }
}

void gfni512_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        gfni512_xor_buf(dst, src, nbytes);
        return;
    }
    const __m512i vc = zmm_bcast8(c);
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
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, zmm_gfmul(s0, vc)));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(d1, zmm_gfmul(s1, vc)));
        _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(d2, zmm_gfmul(s2, vc)));
        _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(d3, zmm_gfmul(s3, vc)));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, zmm_gfmul(s0, vc)));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i d0 = _mm512_maskz_loadu_epi8(m, dst + i);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(d0, zmm_gfmul(s0, vc)));
    }
}

void gfni512_scale_gf16(uint8_t* d0,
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
    const uint8_t c0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(c >> 8u);
    if (c1 == 0u) {
        gfni512_scale_gf8(d0, s0, c0, nbytes);
        gfni512_scale_gf8(d1, s1, c0, nbytes);
        return;
    }
    const __m512i vk0 = zmm_bcast8(c0);
    const __m512i vk1 = zmm_bcast8(kLocalGf8.alpha_mul[c1]);
    const __m512i vk2 = zmm_bcast8(static_cast<uint8_t>(c0 ^ c1));
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i b0 = _mm512_loadu_si512(s0 + i + 64u);
        const __m512i b1 = _mm512_loadu_si512(s1 + i + 64u);
        const __m512i pa0 = zmm_gfmul(a0, vk0);
        const __m512i pa1 = zmm_gfmul(a1, vk1);
        const __m512i pa2 = zmm_gfmul(_mm512_xor_si512(a0, a1), vk2);
        const __m512i pb0 = zmm_gfmul(b0, vk0);
        const __m512i pb1 = zmm_gfmul(b1, vk1);
        const __m512i pb2 = zmm_gfmul(_mm512_xor_si512(b0, b1), vk2);
        _mm512_storeu_si512(d0 + i, _mm512_xor_si512(pa0, pa1));
        _mm512_storeu_si512(d1 + i, _mm512_xor_si512(pa0, pa2));
        _mm512_storeu_si512(d0 + i + 64u, _mm512_xor_si512(pb0, pb1));
        _mm512_storeu_si512(d1 + i + 64u, _mm512_xor_si512(pb0, pb2));
    }
    if (nbytes - i >= 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i p0 = zmm_gfmul(a0, vk0);
        const __m512i p1 = zmm_gfmul(a1, vk1);
        const __m512i p2 = zmm_gfmul(_mm512_xor_si512(a0, a1), vk2);
        _mm512_storeu_si512(d0 + i, _mm512_xor_si512(p0, p1));
        _mm512_storeu_si512(d1 + i, _mm512_xor_si512(p0, p2));
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        const __m512i p0 = zmm_gfmul(a0, vk0);
        const __m512i p1 = zmm_gfmul(a1, vk1);
        const __m512i p2 = zmm_gfmul(_mm512_xor_si512(a0, a1), vk2);
        _mm512_mask_storeu_epi8(d0 + i, m, _mm512_xor_si512(p0, p1));
        _mm512_mask_storeu_epi8(d1 + i, m, _mm512_xor_si512(p0, p2));
    }
}

void gfni512_mul_add_gf16(uint8_t* d0,
                          uint8_t* d1,
                          const uint8_t* s0,
                          const uint8_t* s1,
                          uint16_t c,
                          size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        gfni512_xor_buf(d0, s0, nbytes);
        gfni512_xor_buf(d1, s1, nbytes);
        return;
    }
    const uint8_t c0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(c >> 8u);
    if (c1 == 0u) {
        gfni512_mul_add_gf8(d0, s0, c0, nbytes);
        gfni512_mul_add_gf8(d1, s1, c0, nbytes);
        return;
    }
    const __m512i vk0 = zmm_bcast8(c0);
    const __m512i vk1 = zmm_bcast8(kLocalGf8.alpha_mul[c1]);
    const __m512i vk2 = zmm_bcast8(static_cast<uint8_t>(c0 ^ c1));
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i x0 = _mm512_loadu_si512(d0 + i);
        const __m512i x1 = _mm512_loadu_si512(d1 + i);
        const __m512i b0 = _mm512_loadu_si512(s0 + i + 64u);
        const __m512i b1 = _mm512_loadu_si512(s1 + i + 64u);
        const __m512i y0 = _mm512_loadu_si512(d0 + i + 64u);
        const __m512i y1 = _mm512_loadu_si512(d1 + i + 64u);
        const __m512i pa0 = zmm_gfmul(a0, vk0);
        const __m512i pa1 = zmm_gfmul(a1, vk1);
        const __m512i pa2 = zmm_gfmul(_mm512_xor_si512(a0, a1), vk2);
        const __m512i pb0 = zmm_gfmul(b0, vk0);
        const __m512i pb1 = zmm_gfmul(b1, vk1);
        const __m512i pb2 = zmm_gfmul(_mm512_xor_si512(b0, b1), vk2);
        _mm512_storeu_si512(d0 + i, zmm_xor3(x0, pa0, pa1));
        _mm512_storeu_si512(d1 + i, zmm_xor3(x1, pa0, pa2));
        _mm512_storeu_si512(d0 + i + 64u, zmm_xor3(y0, pb0, pb1));
        _mm512_storeu_si512(d1 + i + 64u, zmm_xor3(y1, pb0, pb2));
    }
    if (nbytes - i >= 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i x0 = _mm512_loadu_si512(d0 + i);
        const __m512i x1 = _mm512_loadu_si512(d1 + i);
        const __m512i p0 = zmm_gfmul(a0, vk0);
        const __m512i p1 = zmm_gfmul(a1, vk1);
        const __m512i p2 = zmm_gfmul(_mm512_xor_si512(a0, a1), vk2);
        _mm512_storeu_si512(d0 + i, zmm_xor3(x0, p0, p1));
        _mm512_storeu_si512(d1 + i, zmm_xor3(x1, p0, p2));
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, d0 + i);
        const __m512i x1 = _mm512_maskz_loadu_epi8(m, d1 + i);
        const __m512i p0 = zmm_gfmul(a0, vk0);
        const __m512i p1 = zmm_gfmul(a1, vk1);
        const __m512i p2 = zmm_gfmul(_mm512_xor_si512(a0, a1), vk2);
        _mm512_mask_storeu_epi8(d0 + i, m, zmm_xor3(x0, p0, p1));
        _mm512_mask_storeu_epi8(d1 + i, m, zmm_xor3(x1, p0, p2));
    }
}

SERVAL_NOINLINE void gfni512_scale_gf32_impl(uint8_t* d0,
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
        gfni512_scale_gf8(d0, s0, c8, nbytes);
        gfni512_scale_gf8(d1, s1, c8, nbytes);
        gfni512_scale_gf8(d2, s2, c8, nbytes);
        gfni512_scale_gf8(d3, s3, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        gfni512_scale_gf16(d0, d1, s0, s1, c16, nbytes);
        gfni512_scale_gf16(d2, d3, s2, s3, c16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(c);
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(tw);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i a2 = _mm512_loadu_si512(s2 + i);
        const __m512i a3 = _mm512_loadu_si512(s3 + i);
        __m512i c0, c1, c2, c3;
        gf32_mul_reassoc_zmm(a0, a1, a2, a3, v, c0, c1, c2, c3);
        _mm512_storeu_si512(d0 + i, c0);
        _mm512_storeu_si512(d1 + i, c1);
        _mm512_storeu_si512(d2 + i, c2);
        _mm512_storeu_si512(d3 + i, c3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        const __m512i a2 = _mm512_maskz_loadu_epi8(m, s2 + i);
        const __m512i a3 = _mm512_maskz_loadu_epi8(m, s3 + i);
        __m512i c0, c1, c2, c3;
        gf32_mul_reassoc_zmm(a0, a1, a2, a3, v, c0, c1, c2, c3);
        _mm512_mask_storeu_epi8(d0 + i, m, c0);
        _mm512_mask_storeu_epi8(d1 + i, m, c1);
        _mm512_mask_storeu_epi8(d2 + i, m, c2);
        _mm512_mask_storeu_epi8(d3 + i, m, c3);
    }
}

SERVAL_NOINLINE void gfni512_mul_add_gf32_impl(uint8_t* d0,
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
        gfni512_xor_buf(d0, s0, nbytes);
        gfni512_xor_buf(d1, s1, nbytes);
        gfni512_xor_buf(d2, s2, nbytes);
        gfni512_xor_buf(d3, s3, nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        gfni512_mul_add_gf8(d0, s0, c8, nbytes);
        gfni512_mul_add_gf8(d1, s1, c8, nbytes);
        gfni512_mul_add_gf8(d2, s2, c8, nbytes);
        gfni512_mul_add_gf8(d3, s3, c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        gfni512_mul_add_gf16(d0, d1, s0, s1, c16, nbytes);
        gfni512_mul_add_gf16(d2, d3, s2, s3, c16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(c);
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(tw);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i a2 = _mm512_loadu_si512(s2 + i);
        const __m512i a3 = _mm512_loadu_si512(s3 + i);
        __m512i x0 = _mm512_loadu_si512(d0 + i);
        __m512i x1 = _mm512_loadu_si512(d1 + i);
        __m512i x2 = _mm512_loadu_si512(d2 + i);
        __m512i x3 = _mm512_loadu_si512(d3 + i);
        gf32_mac_kind_zmm<Tw32Kind::General>(x0, x1, x2, x3, a0, a1, a2, a3, v);
        _mm512_storeu_si512(d0 + i, x0);
        _mm512_storeu_si512(d1 + i, x1);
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
        __m512i x0 = _mm512_maskz_loadu_epi8(m, d0 + i);
        __m512i x1 = _mm512_maskz_loadu_epi8(m, d1 + i);
        __m512i x2 = _mm512_maskz_loadu_epi8(m, d2 + i);
        __m512i x3 = _mm512_maskz_loadu_epi8(m, d3 + i);
        gf32_mac_kind_zmm<Tw32Kind::General>(x0, x1, x2, x3, a0, a1, a2, a3, v);
        _mm512_mask_storeu_epi8(d0 + i, m, x0);
        _mm512_mask_storeu_epi8(d1 + i, m, x1);
        _mm512_mask_storeu_epi8(d2 + i, m, x2);
        _mm512_mask_storeu_epi8(d3 + i, m, x3);
    }
}

void gfni512_scale_gf32(uint8_t* const d[4],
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
    gfni512_scale_gf32_impl(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], c, nbytes);
}

void gfni512_mul_add_gf32(uint8_t* const d[4],
                          const uint8_t* const s[4],
                          uint32_t c,
                          size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    gfni512_mul_add_gf32_impl(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], c, nbytes);
}

// ============================================================================
// 3. Wide L1/L2-Tiled Dense / Cauchy MatMul (16-row GF8, 8-row GF16, 4-row GF32)
//    - Column-batched (`kSrcBatch = 32`) with transposed `mt[col][row]` stack tiles
//    - 2-column `vpternlogd` unrolling in GF8 (halves accumulator XOR latency!)
//    - Strictly <= 25 / 32 ZMMs live -> ZERO ZMM spills!
// ============================================================================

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

#if defined(__clang__)
#define SERVAL_GFNI512_LAMBDA_INLINE __attribute__((always_inline))
#define GFNI512_UNROLL_4 _Pragma("unroll 4")
#elif defined(__GNUC__)
#define SERVAL_GFNI512_LAMBDA_INLINE __attribute__((always_inline))
#define GFNI512_UNROLL_4 _Pragma("GCC unroll 4")
#else
#define SERVAL_GFNI512_LAMBDA_INLINE
#define GFNI512_UNROLL_4
#endif

template <uint32_t V>
struct GfniIdxTag {
    static constexpr uint32_t value = V;
};

template <uint32_t I, uint32_t N, class Fn>
SERVAL_FORCE_INLINE void gfni_unroll_idx(Fn&& fn) noexcept {
    if constexpr (I < N) {
        fn(GfniIdxTag<I>{});
        gfni_unroll_idx<I + 1u, N>(static_cast<Fn&&>(fn));
    }
}

template <uint32_t NR>
SERVAL_NOINLINE void gfni512_matmul_gf8_tile(uint8_t* const* dsts_tile,
                                              const uint8_t* const* srcs_batch,
                                              uint32_t jb,
                                              const uint8_t (*mt)[NR],
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accum) noexcept {
    static_assert(NR == 1u || NR == 2u || NR == 4u || NR == 8u || NR == 16u,
                  "GF8 matmul tile is specialized for {2, 4, 8, 16} rows");
    constexpr size_t kTileBytes = 2048u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTileBytes, byte_end - sb);
        size_t off = 0u;
        for (; len - off >= 64u; off += 64u) {
            const size_t pos = sb + off;
            __m512i acc[NR];
            if (accum) {
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_loadu_si512(dsts_tile[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    acc[idx.value] = z;
                });
            }
            uint32_t j = 0u;
            for (; j + 1u < jb; j += 2u) {
                const __m512i sv0 = _mm512_loadu_si512(srcs_batch[j] + pos);
                const __m512i sv1 = _mm512_loadu_si512(srcs_batch[j + 1u] + pos);
                const uint8_t* c0 = mt[j];
                const uint8_t* c1 = mt[j + 1u];
                AVX512_ASM_BARRIER("+r"(c0), "+r"(c1));
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const __m512i p0 = zmm_gfmul(sv0, zmm_bcast8(c0[r]));
                    const __m512i p1 = zmm_gfmul(sv1, zmm_bcast8(c1[r]));
                    acc[r] = zmm_xor3(acc[r], p0, p1);
                    if constexpr (NR == 16u && r == 7u) {
                        AVX512_ASM_BARRIER("+v"(acc[r]));
                    }
                });
            }
            if (j < jb) {
                const __m512i sv0 = _mm512_loadu_si512(srcs_batch[j] + pos);
                const uint8_t* c0 = mt[j];
                AVX512_ASM_BARRIER("+r"(c0));
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_xor_si512(acc[r], zmm_gfmul(sv0, zmm_bcast8(c0[r])));
                    if constexpr (NR == 16u && r == 7u) {
                        AVX512_ASM_BARRIER("+v"(acc[r]));
                    }
                });
            }
            gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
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
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_maskz_loadu_epi8(m, dsts_tile[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    acc[idx.value] = z;
                });
            }
            uint32_t j = 0u;
            for (; j + 1u < jb; j += 2u) {
                const __m512i sv0 = _mm512_maskz_loadu_epi8(m, srcs_batch[j] + pos);
                const __m512i sv1 = _mm512_maskz_loadu_epi8(m, srcs_batch[j + 1u] + pos);
                const uint8_t* c0 = mt[j];
                const uint8_t* c1 = mt[j + 1u];
                AVX512_ASM_BARRIER("+r"(c0), "+r"(c1));
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const __m512i p0 = zmm_gfmul(sv0, zmm_bcast8(c0[r]));
                    const __m512i p1 = zmm_gfmul(sv1, zmm_bcast8(c1[r]));
                    acc[r] = zmm_xor3(acc[r], p0, p1);
                    if constexpr (NR == 16u && r == 7u) {
                        AVX512_ASM_BARRIER("+v"(acc[r]));
                    }
                });
            }
            if (j < jb) {
                const __m512i sv0 = _mm512_maskz_loadu_epi8(m, srcs_batch[j] + pos);
                const uint8_t* c0 = mt[j];
                AVX512_ASM_BARRIER("+r"(c0));
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_xor_epi64(acc[r], zmm_gfmul(sv0, zmm_bcast8(c0[r])));
                    if constexpr (NR == 16u && r == 7u) {
                        AVX512_ASM_BARRIER("+v"(acc[r]));
                    }
                });
            }
            gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_mask_storeu_epi8(dsts_tile[r] + pos, m, acc[r]);
            });
        }
        sb += len;
    }
}

// Conflict-free L1D packed micro-panel for set-aliased wide GF8 matmul (e.g. S=64 KiB THP).
// Packs JB=12 sources x TW=1024 B (12 KiB contiguous L1D panel) once per (cb, sb), then runs all
// dst row tiles against the conflict-free panel so aliased DRAM rows are never thrashed in L2.
SERVAL_NOINLINE void gfni512_matmul_gf8_aliased_packed(uint8_t* const* dsts,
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
            for (; num_dst - r0 >= 16u; r0 += 16u) {
                uint8_t* dp[16];
                uint8_t mt[kPackJb][16];
                for (uint32_t r = 0u; r < 16u; ++r) {
#if defined(__GNUC__) && !defined(__clang__)
                    asm volatile("" : "+r"(r));
#endif
                    dp[r] = dsts[r0 + r] + sb;
                    const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
                }
                gfni512_matmul_gf8_tile<16u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
            }
            if (num_dst - r0 >= 8u) {
                uint8_t* dp[8];
                uint8_t mt[kPackJb][8];
                for (uint32_t r = 0u; r < 8u; ++r) {
#if defined(__GNUC__) && !defined(__clang__)
                    asm volatile("" : "+r"(r));
#endif
                    dp[r] = dsts[r0 + r] + sb;
                    const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
                }
                gfni512_matmul_gf8_tile<8u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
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
                gfni512_matmul_gf8_tile<4u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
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
                gfni512_matmul_gf8_tile<2u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
                r0 += 2u;
            }
            if (r0 < num_dst) {
                uint8_t* dp[1] = {dsts[r0] + sb};
                uint8_t mt[kPackJb][1];
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = mrow[j];
                gfni512_matmul_gf8_tile<1u>(dp, sp_ptrs, jb, mt, 0u, len, accum);
            }
            sb += len;
        }
        cb += jb;
    }
}

void gfni512_matmul_gf8(uint8_t* const* dsts,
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
        gfni512_matmul_gf8_aliased_packed(dsts, num_dst, srcs, num_src, mat_row_major, byte_begin,
                                          byte_end, accumulate);
        return;
    }
    const uint32_t src_batch = aliased ? 8u : kMatmulSrcBatch;
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(src_batch, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        uint32_t r0 = 0u;
        for (; num_dst - r0 >= 16u; r0 += 16u) {
            uint8_t mt[kMatmulSrcBatch][16];
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            gfni512_matmul_gf8_tile<16u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
        }
        if (num_dst - r0 >= 8u) {
            uint8_t mt[kMatmulSrcBatch][8];
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            gfni512_matmul_gf8_tile<8u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
            r0 += 8u;
        }
        if (num_dst - r0 >= 4u) {
            uint8_t mt[kMatmulSrcBatch][4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            gfni512_matmul_gf8_tile<4u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
            r0 += 4u;
        }
        if (num_dst - r0 >= 2u) {
            uint8_t mt[kMatmulSrcBatch][2];
            for (uint32_t r = 0u; r < 2u; ++r) {
                const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = mrow[j];
            }
            gfni512_matmul_gf8_tile<2u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
            r0 += 2u;
        }
        if (r0 < num_dst) {
            uint8_t mt[kMatmulSrcBatch][1];
            const uint8_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
            for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = mrow[j];
            gfni512_matmul_gf8_tile<1u>(dsts + r0, srcs + cb, jb, mt, byte_begin, byte_end, accum);
        }
        cb += jb;
    }
}

template <uint32_t NR>
SERVAL_NOINLINE void gfni512_matmul_gf16_tile(uint8_t* const (&d0)[NR],
                                               uint8_t* const (&d1)[NR],
                                               const uint8_t* const* s0,
                                               const uint8_t* const* s1,
                                               uint32_t jb,
                                               const Tw16Bytes (*mt)[NR],
                                               size_t byte_begin,
                                               size_t byte_end,
                                               bool accum) noexcept {
    constexpr size_t kTileBytes = 2048u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTileBytes, byte_end - sb);
        size_t off = 0u;
        for (; len - off >= 64u; off += 64u) {
            const size_t pos = sb + off;
            __m512i a0[NR];
            __m512i a1[NR];
            if (accum) {
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_loadu_si512(d0[r] + pos);
                    a1[r] = _mm512_loadu_si512(d1[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = z;
                    a1[r] = z;
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_loadu_si512(s0[j] + pos);
                const __m512i v1 = _mm512_loadu_si512(s1[j] + pos);
                const __m512i vs = _mm512_xor_si512(v0, v1);
                const Tw16Bytes* cj = mt[j];
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const Tw16Bytes* cr = &cj[r];
                    AVX512_ASM_BARRIER("+r"(cr));
                    const __m512i p0 = zmm_gfmul(v0, zmm_bcast8(cr->k0));
                    a0[r] = zmm_xor3(a0[r], p0, zmm_gfmul(v1, zmm_bcast8(cr->k1)));
                    a1[r] = zmm_xor3(a1[r], p0, zmm_gfmul(vs, zmm_bcast8(cr->k2)));
                });
            }
            gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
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
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_maskz_loadu_epi8(m, d0[r] + pos);
                    a1[r] = _mm512_maskz_loadu_epi8(m, d1[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = z;
                    a1[r] = z;
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_maskz_loadu_epi8(m, s0[j] + pos);
                const __m512i v1 = _mm512_maskz_loadu_epi8(m, s1[j] + pos);
                const __m512i vs = _mm512_xor_si512(v0, v1);
                const Tw16Bytes* cj = mt[j];
                gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const Tw16Bytes* cr = &cj[r];
                    AVX512_ASM_BARRIER("+r"(cr));
                    const __m512i p0 = zmm_gfmul(v0, zmm_bcast8(cr->k0));
                    a0[r] = zmm_xor3(a0[r], p0, zmm_gfmul(v1, zmm_bcast8(cr->k1)));
                    a1[r] = zmm_xor3(a1[r], p0, zmm_gfmul(vs, zmm_bcast8(cr->k2)));
                });
            }
            gfni_unroll_idx<0u, NR>([&](auto idx) SERVAL_GFNI512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_mask_storeu_epi8(d0[r] + pos, m, a0[r]);
                _mm512_mask_storeu_epi8(d1[r] + pos, m, a1[r]);
            });
        }
        sb += len;
    }
}

// W3-F: {1,2,4}-row tile with 2x64B (128B/iter) ZMM unroll, then one 64B strip and/or masked tail.
// NR=4: 16 acc + 6 src + 3 bcast + 2 temps <= 27 ZMMs (0 spills on GCC & Clang).
template <uint32_t UNROLL, uint32_t NR>
SERVAL_NOINLINE void gfni512_matmul_gf16_tile_u(uint8_t* const (&d0)[NR],
                                                 uint8_t* const (&d1)[NR],
                                                 const uint8_t* const* s0,
                                                 const uint8_t* const* s1,
                                                 uint32_t jb,
                                                 const Tw16Bytes (*mt)[NR],
                                                 size_t byte_begin,
                                                 size_t byte_end,
                                                 bool accum) noexcept {
    static_assert(UNROLL == 2u && (NR == 1u || NR == 2u || NR == 4u),
                  "W3-F tile is specialized for 2x64B x {1, 2, 4} rows");
    constexpr size_t kTileBytes = 2048u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTileBytes, byte_end - sb);
        size_t off = 0u;
        for (; len - off >= 128u; off += 128u) {
            const size_t pos = sb + off;
            __m512i a0[NR], a1[NR], b0[NR], b1[NR];
            if (accum) {
                GFNI512_UNROLL_4
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = _mm512_loadu_si512(d0[r] + pos);
                    a1[r] = _mm512_loadu_si512(d1[r] + pos);
                    b0[r] = _mm512_loadu_si512(d0[r] + pos + 64u);
                    b1[r] = _mm512_loadu_si512(d1[r] + pos + 64u);
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                GFNI512_UNROLL_4
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = z;
                    a1[r] = z;
                    b0[r] = z;
                    b1[r] = z;
                }
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_loadu_si512(s0[j] + pos);
                const __m512i v1 = _mm512_loadu_si512(s1[j] + pos);
                const __m512i w0 = _mm512_loadu_si512(s0[j] + pos + 64u);
                const __m512i w1 = _mm512_loadu_si512(s1[j] + pos + 64u);
                const __m512i vs = _mm512_xor_si512(v0, v1);
                const __m512i ws = _mm512_xor_si512(w0, w1);
                const Tw16Bytes* cj = mt[j];
                GFNI512_UNROLL_4
                for (uint32_t r = 0u; r < NR; ++r) {
                    const Tw16Bytes* cr = &cj[r];
                    AVX512_ASM_BARRIER("+r"(cr));
                    const __m512i k0 = zmm_bcast8(cr->k0);
                    const __m512i k1 = zmm_bcast8(cr->k1);
                    const __m512i k2 = zmm_bcast8(cr->k2);
                    const __m512i p0 = zmm_gfmul(v0, k0);
                    const __m512i q0 = zmm_gfmul(w0, k0);
                    a0[r] = zmm_xor3(a0[r], p0, zmm_gfmul(v1, k1));
                    a1[r] = zmm_xor3(a1[r], p0, zmm_gfmul(vs, k2));
                    b0[r] = zmm_xor3(b0[r], q0, zmm_gfmul(w1, k1));
                    b1[r] = zmm_xor3(b1[r], q0, zmm_gfmul(ws, k2));
                }
            }
            GFNI512_UNROLL_4
            for (uint32_t r = 0u; r < NR; ++r) {
                _mm512_storeu_si512(d0[r] + pos, a0[r]);
                _mm512_storeu_si512(d1[r] + pos, a1[r]);
                _mm512_storeu_si512(d0[r] + pos + 64u, b0[r]);
                _mm512_storeu_si512(d1[r] + pos + 64u, b1[r]);
            }
        }
        // 64-127B remainder: one full strip and/or a masked strip, reusing the 1x tile body.
        if (off < len) {
            gfni512_matmul_gf16_tile<NR>(d0, d1, s0, s1, jb, mt, sb + off, sb + len, accum);
        }
        sb += len;
    }
}

// W-5 +K: single destination row, 32B or 64B payload, register-resident across ALL sources
// (2-way ILP accumulators, no source batching, odd-source tail). Stores happen after all loads.
SERVAL_NOINLINE void gfni512_matmul_gf16_row1_64(uint8_t* dp0,
                                                  uint8_t* dp1,
                                                  ConstPlaneRows srcs,
                                                  uint32_t num_src,
                                                  const uint16_t* mrow,
                                                  bool accumulate,
                                                  size_t byte_begin) noexcept {
    __m512i acc0 = accumulate ? _mm512_loadu_si512(dp0) : _mm512_setzero_si512();
    __m512i acc1 = accumulate ? _mm512_loadu_si512(dp1) : _mm512_setzero_si512();
    __m512i bcc0 = _mm512_setzero_si512();
    __m512i bcc1 = _mm512_setzero_si512();
    uint32_t j = 0u;
    for (; num_src - j >= 2u; j += 2u) {  // wrap-free for num_src near UINT32_MAX
        const __m512i v0 = _mm512_loadu_si512(pr_const(srcs, 0u, j) + byte_begin);
        const __m512i v1 = _mm512_loadu_si512(pr_const(srcs, 1u, j) + byte_begin);
        const __m512i w0 = _mm512_loadu_si512(pr_const(srcs, 0u, j + 1u) + byte_begin);
        const __m512i w1 = _mm512_loadu_si512(pr_const(srcs, 1u, j + 1u) + byte_begin);
        const Tw16Bytes t = make_tw16_bytes(mrow[j]);
        const Tw16Bytes u = make_tw16_bytes(mrow[j + 1u]);
        const __m512i p0 = zmm_gfmul(v0, zmm_bcast8(t.k0));
        const __m512i q0 = zmm_gfmul(w0, zmm_bcast8(u.k0));
        acc0 = zmm_xor3(acc0, p0, zmm_gfmul(v1, zmm_bcast8(t.k1)));
        acc1 = zmm_xor3(acc1, p0, zmm_gfmul(_mm512_xor_si512(v0, v1), zmm_bcast8(t.k2)));
        bcc0 = zmm_xor3(bcc0, q0, zmm_gfmul(w1, zmm_bcast8(u.k1)));
        bcc1 = zmm_xor3(bcc1, q0, zmm_gfmul(_mm512_xor_si512(w0, w1), zmm_bcast8(u.k2)));
    }
    if (j < num_src) {
        const __m512i v0 = _mm512_loadu_si512(pr_const(srcs, 0u, j) + byte_begin);
        const __m512i v1 = _mm512_loadu_si512(pr_const(srcs, 1u, j) + byte_begin);
        const Tw16Bytes t = make_tw16_bytes(mrow[j]);
        const __m512i p0 = zmm_gfmul(v0, zmm_bcast8(t.k0));
        acc0 = zmm_xor3(acc0, p0, zmm_gfmul(v1, zmm_bcast8(t.k1)));
        acc1 = zmm_xor3(acc1, p0, zmm_gfmul(_mm512_xor_si512(v0, v1), zmm_bcast8(t.k2)));
    }
    _mm512_storeu_si512(dp0, _mm512_xor_si512(acc0, bcc0));
    _mm512_storeu_si512(dp1, _mm512_xor_si512(acc1, bcc1));
}

SERVAL_NOINLINE void gfni512_matmul_gf16_row1_32(uint8_t* dp0,
                                                  uint8_t* dp1,
                                                  ConstPlaneRows srcs,
                                                  uint32_t num_src,
                                                  const uint16_t* mrow,
                                                  bool accumulate,
                                                  size_t byte_begin) noexcept {
    const auto ld = [](const uint8_t* p) noexcept {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    const auto bc = [](uint8_t c) noexcept {
        long long v = static_cast<long long>(kLocalGf8MulMat.m[c]);
#if defined(__clang__) && (__clang_major__ < 19)
        __asm__("" : "+r"(v));
#endif
        return _mm256_set1_epi64x(v);
    };
    const auto gm = [](__m256i a, __m256i m) noexcept {
        return _mm256_gf2p8affine_epi64_epi8(a, m, 0);
    };
    const auto x3 = [](__m256i a, __m256i b, __m256i c) noexcept {
        return _mm256_ternarylogic_epi64(a, b, c, 0x96);
    };
    __m256i acc0 = accumulate ? ld(dp0) : _mm256_setzero_si256();
    __m256i acc1 = accumulate ? ld(dp1) : _mm256_setzero_si256();
    __m256i bcc0 = _mm256_setzero_si256();
    __m256i bcc1 = _mm256_setzero_si256();
    uint32_t j = 0u;
    for (; num_src - j >= 2u; j += 2u) {  // wrap-free for num_src near UINT32_MAX
        const __m256i v0 = ld(pr_const(srcs, 0u, j) + byte_begin);
        const __m256i v1 = ld(pr_const(srcs, 1u, j) + byte_begin);
        const __m256i w0 = ld(pr_const(srcs, 0u, j + 1u) + byte_begin);
        const __m256i w1 = ld(pr_const(srcs, 1u, j + 1u) + byte_begin);
        const Tw16Bytes t = make_tw16_bytes(mrow[j]);
        const Tw16Bytes u = make_tw16_bytes(mrow[j + 1u]);
        const __m256i p0 = gm(v0, bc(t.k0));
        const __m256i q0 = gm(w0, bc(u.k0));
        acc0 = x3(acc0, p0, gm(v1, bc(t.k1)));
        acc1 = x3(acc1, p0, gm(_mm256_xor_si256(v0, v1), bc(t.k2)));
        bcc0 = x3(bcc0, q0, gm(w1, bc(u.k1)));
        bcc1 = x3(bcc1, q0, gm(_mm256_xor_si256(w0, w1), bc(u.k2)));
    }
    if (j < num_src) {
        const __m256i v0 = ld(pr_const(srcs, 0u, j) + byte_begin);
        const __m256i v1 = ld(pr_const(srcs, 1u, j) + byte_begin);
        const Tw16Bytes t = make_tw16_bytes(mrow[j]);
        const __m256i p0 = gm(v0, bc(t.k0));
        acc0 = x3(acc0, p0, gm(v1, bc(t.k1)));
        acc1 = x3(acc1, p0, gm(_mm256_xor_si256(v0, v1), bc(t.k2)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp0), _mm256_xor_si256(acc0, bcc0));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp1), _mm256_xor_si256(acc1, bcc1));
}

// Conflict-free L1D packed micro-panel for set-aliased wide GF16 matmul (e.g. S=64 KiB THP).
// Packs JB=12 sources x 2 planes x TW=512 B (12 KiB contiguous L1D panel) once per (cb, sb),
// hoists coefficient conversion once per cb (<= 1.4 KiB), and runs 8x1 / 4x2 / 2x2 / 1x2 tiles.
SERVAL_NOINLINE void gfni512_matmul_gf16_aliased_packed(PlaneRows dsts,
                                                         uint32_t num_dst,
                                                         ConstPlaneRows srcs,
                                                         uint32_t num_src,
                                                         const uint16_t* mat_row_major,
                                                         size_t byte_begin,
                                                         size_t byte_end,
                                                         bool accumulate) noexcept {
    constexpr uint32_t kPackJb = 8u;
    constexpr size_t kPackTw = 512u;
    constexpr uint32_t kHoistGroups8 = 4u;  // up to 32 dst rows (all RegimeA_Direct e0 <= 32)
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
                    gfni512_matmul_gf16_tile<8u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt8_hoist[g], 0u,
                                                 len, accum);
                } else {
                    Tw16Bytes mt[kPackJb][8];
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        const uint16_t* mrow =
                            mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw16_bytes(mrow[j]);
                    }
                    gfni512_matmul_gf16_tile<8u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt, 0u, len, accum);
                }
            }
            if (num_dst - r0 >= 4u) {
                uint8_t* d0[4];
                uint8_t* d1[4];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    d0[r] = pr_mut(dsts, 0u, r0 + r) + sb;
                    d1[r] = pr_mut(dsts, 1u, r0 + r) + sb;
                }
                if (len >= 128u) {
                    gfni512_matmul_gf16_tile_u<2u, 4u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt4_hoist, 0u,
                                                       len, accum);
                } else {
                    gfni512_matmul_gf16_tile<4u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt4_hoist, 0u, len,
                                                 accum);
                }
                r0 += 4u;
            }
            if (num_dst - r0 >= 2u) {
                uint8_t* d0[2];
                uint8_t* d1[2];
                for (uint32_t r = 0u; r < 2u; ++r) {
                    d0[r] = pr_mut(dsts, 0u, r0 + r) + sb;
                    d1[r] = pr_mut(dsts, 1u, r0 + r) + sb;
                }
                if (len >= 128u) {
                    gfni512_matmul_gf16_tile_u<2u, 2u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt2_hoist, 0u,
                                                       len, accum);
                } else {
                    gfni512_matmul_gf16_tile<2u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt2_hoist, 0u, len,
                                                 accum);
                }
                r0 += 2u;
            }
            if (r0 < num_dst) {
                uint8_t* d0[1] = {pr_mut(dsts, 0u, r0) + sb};
                uint8_t* d1[1] = {pr_mut(dsts, 1u, r0) + sb};
                if (len >= 128u) {
                    gfni512_matmul_gf16_tile_u<2u, 1u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt1_hoist, 0u,
                                                       len, accum);
                } else {
                    gfni512_matmul_gf16_tile<1u>(d0, d1, s0_ptrs, s1_ptrs, jb, mt1_hoist, 0u, len,
                                                 accum);
                }
            }
            sb += len;
        }
        cb += jb;
    }
}

void gfni512_matmul_gf16(PlaneRows dsts,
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
    if (num_dst == 1u && (byte_end - byte_begin == 32u || byte_end - byte_begin == 64u)) {
        // W-5 +K register-resident single-row fastpath.
        uint8_t* const dp0 = pr_mut(dsts, 0u, 0u) + byte_begin;
        uint8_t* const dp1 = pr_mut(dsts, 1u, 0u) + byte_begin;
        if (byte_end - byte_begin == 64u) {
            gfni512_matmul_gf16_row1_64(dp0, dp1, srcs, num_src, mat_row_major, accumulate, byte_begin);
        } else {
            gfni512_matmul_gf16_row1_32(dp0, dp1, srcs, num_src, mat_row_major, accumulate, byte_begin);
        }
        return;
    }
    if (num_src >= 12u && (byte_end - byte_begin) >= 1024u &&
        matmul_ptrs_l2_aliased(pr_const(srcs, 0u, 0u), pr_const(srcs, 0u, 1u),
                               pr_const(srcs, 0u, 2u), pr_const(srcs, 0u, 3u))) {
        gfni512_matmul_gf16_aliased_packed(dsts, num_dst, srcs, num_src, mat_row_major, byte_begin,
                                           byte_end, accumulate);
        return;
    }
    if (num_dst == 1u) {
        constexpr uint32_t kRow1SrcBatch = 64u;
        uint8_t* d0[1] = {pr_mut(dsts, 0u, 0u)};
        uint8_t* d1[1] = {pr_mut(dsts, 1u, 0u)};
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t jb = min_u32(kRow1SrcBatch, num_src - cb);
            const bool accum = accumulate || (cb > 0u);
            const uint8_t* s0[kRow1SrcBatch];
            const uint8_t* s1[kRow1SrcBatch];
            Tw16Bytes mt[kRow1SrcBatch][1];
            const uint16_t* mrow = mat_row_major + cb;
            for (uint32_t j = 0u; j < jb; ++j) {
                s0[j] = pr_const(srcs, 0u, cb + j);
                s1[j] = pr_const(srcs, 1u, cb + j);
                mt[j][0] = make_tw16_bytes(mrow[j]);
            }
            if (byte_end - byte_begin >= 128u) {
                gfni512_matmul_gf16_tile_u<2u, 1u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            } else {
                gfni512_matmul_gf16_tile<1u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            }
            cb += jb;
        }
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
            gfni512_matmul_gf16_tile<8u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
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
            if (byte_end - byte_begin >= 128u) {
                gfni512_matmul_gf16_tile_u<2u, 4u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            } else {
                gfni512_matmul_gf16_tile<4u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            }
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
            if (byte_end - byte_begin >= 128u) {
                gfni512_matmul_gf16_tile_u<2u, 2u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            } else {
                gfni512_matmul_gf16_tile<2u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            }
            r0 += 2u;
        }
        if (r0 < num_dst) {
            uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
            uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
            Tw16Bytes mt[kMatmulSrcBatch][1];
            const uint16_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
            for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = make_tw16_bytes(mrow[j]);
            if (byte_end - byte_begin >= 128u) {
                gfni512_matmul_gf16_tile_u<2u, 1u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            } else {
                gfni512_matmul_gf16_tile<1u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            }
        }
        cb += jb;
    }
}

template <class F>
struct EvShort {
    uint32_t p;  // top level
    uint32_t q;  // tail level
    typename F::K alpha;
    typename F::K gamma;
};

template <class F>
SERVAL_FORCE_INLINE void ev_make_short(EvShort<F>& sh,
                                        const typename F::E (&tw)[F::kMaxDim],
                                        uint32_t p,
                                        uint32_t q) noexcept {
    using E = typename F::E;
    const E alpha = static_cast<E>(1u ^ tw[p]);
    E gamma = tw[p];
    for (uint32_t s = q; s < p; ++s) {
        const E sb_sp = static_cast<E>(kLocalTower.s_basis[s][p]);
        gamma = F::mul(gamma, static_cast<E>(1u ^ sb_sp ^ tw[s]));
    }
    sh.alpha = F::make(alpha);
    sh.gamma = F::make(gamma);
}

// --- 10b. eval_subcoset_small: low-stack (<= 3 KiB total frame) packed high-stage-first contraction ---

// Streaming nonzero group-weight generator for arbitrary bands (full or shortened 1d+P5).
// Zero-weight groups are skipped completely so their source rows are never touched.
template <class F>
struct EvSubWeightGen {
    using E = typename F::E;
    uint32_t band_base[3]{};
    uint32_t band_cnt[3]{};
    uint32_t band_dim[3]{};
    E band_scale[3]{};
    uint32_t num_bands = 0u;
    uint32_t c = 0u;
    const E* tw = nullptr;
    uint32_t bi = 0u;
    uint32_t j = 0u;
    E prod[F::kMaxDim + 1u]{};

    SERVAL_FORCE_INLINE void add(uint32_t base, uint32_t cnt, uint32_t dim_w, E scale) noexcept {
        if (scale == 0u || cnt == 0u) return;
        band_base[num_bands] = base;
        band_cnt[num_bands] = cnt;
        band_dim[num_bands] = dim_w;
        band_scale[num_bands] = scale;
        ++num_bands;
    }

    SERVAL_FORCE_INLINE void init_band() noexcept {
        const uint32_t d = band_dim[bi];
        const E sc = band_scale[bi];
        for (uint32_t k = 0u; k <= d; ++k) prod[k] = sc;
        j = 0u;
    }

    SERVAL_FORCE_INLINE void reset() noexcept {
        bi = 0u;
        j = 0u;
        if (num_bands != 0u) init_band();
    }

    SERVAL_FORCE_INLINE bool done() const noexcept { return bi >= num_bands; }

    uint32_t fill(uint32_t* out_row, E* out_w, uint32_t cap) noexcept {
        uint32_t n = 0u;
        while (bi < num_bands && n < cap) {
            const E wj = prod[0];
            if (wj != 0u) {
                out_row[n] = (band_base[bi] + j) << c;
                out_w[n] = wj;
                ++n;
            }
            if (j + 1u < band_cnt[bi]) {
                const uint32_t tz = ctz32_local(j + 1u);
                const E nv = F::mul(prod[tz + 1u], tw[c + tz]);
                for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                ++j;
            } else {
                ++bi;
                if (bi < num_bands) init_band();
            }
        }
        return n;
    }
};

template <class F>
SERVAL_FORCE_INLINE void ev_sub_init_bands(EvSubWeightGen<F>& gen,
                                            const typename F::E (&tw)[F::kMaxDim],
                                            uint32_t log_n,
                                            uint32_t c,
                                            uint32_t shortened_log_q) noexcept {
    using E = typename F::E;
    gen.c = c;
    gen.tw = tw;
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (c <= shortened_log_q);
    if (!use_shortened) {
        const uint32_t d_hi = log_n - c;
        gen.add(0u, uint32_t{1u} << d_hi, d_hi, E{1u});
        return;
    }
    const uint32_t p = log_n - 1u;
    const uint32_t d_hi_p = p - c;
    const uint32_t q_hi = shortened_log_q - c;
    const uint32_t h_grp = uint32_t{1u} << d_hi_p;
    const uint32_t q_grp = uint32_t{1u} << q_hi;
    const E alpha = static_cast<E>(1u ^ tw[p]);
    E gamma = tw[p];
    E w_hi_tail = E{1u};
    for (uint32_t s = shortened_log_q; s < p; ++s) {
        const E sb_sp = static_cast<E>(kLocalTower.s_basis[s][p]);
        gamma = F::mul(gamma, static_cast<E>(1u ^ sb_sp ^ tw[s]));
        w_hi_tail = F::mul(w_hi_tail, tw[s]);
    }
    const E beta_a = static_cast<E>(F::mul(alpha, w_hi_tail) ^ gamma);
    gen.add(0u, h_grp - q_grp, d_hi_p, alpha);
    gen.add(h_grp - q_grp, q_grp, q_hi, beta_a);
    gen.add(2u * h_grp - q_grp, q_grp, q_hi, gamma);
}


constexpr KernelTable kAvx512GfniKernelTable{
    IsaLevel::Avx512Gfni,
    "AVX512_GFNI",
    &gfni512_xor_buf,
    &gfni512_scale_gf8,
    &gfni512_mul_add_gf8,
    &gfni512_scale_gf16,
    &gfni512_mul_add_gf16,
    &gfni512_scale_gf32,
    &gfni512_mul_add_gf32,
    &gfni512_matmul_gf8,
    &gfni512_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kAvx512GfniKernelTable),
              "kAvx512GfniKernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kAvx512GfniKernelTable) == 0u,
              "kAvx512GfniKernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx512_gfni() noexcept {
    return kAvx512GfniKernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
