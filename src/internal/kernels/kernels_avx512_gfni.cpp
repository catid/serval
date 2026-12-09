// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 512-bit AVX-512F+BW+VL+DQ + GFNI + VPCLMULQDQ Compute Kernels for cheetah-rateless.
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
// only SSE..SSE4.2/POPCNT/PCLMUL/AVX/AVX2/FMA/BMI1/BMI2/F16C/AVX-512F+CD+BW+VL+DQ + GFNI + VPCLMULQDQ), so the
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

#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"
#include "kernels/kernels.hpp"


namespace serval {

namespace {

// ============================================================================
// Local Constexpr Finite-Field & 32-Dim Artin-Schreier Tower Tables
//   Strictly inside anonymous namespace -> ZERO weak COMDAT symbols even at -O0.
//   Decouples kMaxFftDim32 = 24 from kLocalTowerDim = 32 for #148 2^32 horizon.
// ============================================================================

constexpr uint32_t kMaxFftDim32 = 24u;
constexpr uint32_t kLocalTowerDim = 32u;
constexpr uint8_t kLocalAlpha = 0x20u;
constexpr uint16_t kLocalBeta = 0x2000u;

constexpr uint8_t kLocalCantor8[8] = {
    0x01u, 0xBCu, 0x5Cu, 0x0Cu, 0xAEu, 0x5Au, 0x0Eu, 0x84u,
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
            cur = static_cast<uint8_t>(cur ^ 0x1Bu);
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
        cur = local_gf8_mul_slow(cur, 0x03u);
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

constexpr bool verify_local_tables_match_tower() noexcept {
    constexpr uint32_t kCheckDim =
        (kMaxTowerDim < kLocalTowerDim) ? kMaxTowerDim : kLocalTowerDim;
    for (uint32_t j = 0u; j < kCheckDim; ++j) {
        if (kLocalTower.basis[j] != kTowerBasis[j]) return false;
        for (uint32_t k = 0u; k < kCheckDim; ++k) {
            if (kLocalTower.s_basis[j][k] != kTowerLchTables.s_basis[j][k]) return false;
            if (kLocalTower.tw_diff[j][k] != kTowerLchTables.tw_diff[j][k]) return false;
        }
    }
    return true;
}

static_assert(verify_local_tables_match_tower(),
              "Local AVX-512+GFNI tower tables diverged from tower.hpp");

// ============================================================================
// Local Scalar & Descriptor Utilities (Zero External Inline Calls)
// ============================================================================

CHEETAH_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE uint32_t ctz32_local(uint32_t x) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0ul;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

CHEETAH_FORCE_INLINE uint32_t floor_log2_local(uint32_t x) noexcept {
    if (x <= 1u) return 0u;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0ul;
    _BitScanReverse(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return 31u - static_cast<uint32_t>(__builtin_clz(x));
#endif
}

CHEETAH_FORCE_INLINE void safe_copy(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    if (dst != src && nbytes > 0u) {
        std::memcpy(dst, src, nbytes);
    }
}

CHEETAH_FORCE_INLINE uint16_t local_omega16(uint16_t idx) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(kLocalGf8.omega8[idx & 0xFFu]) |
        (static_cast<uint16_t>(kLocalGf8.omega8[idx >> 8u]) << 8u));
}

CHEETAH_FORCE_INLINE uint32_t local_omega32(uint32_t idx) noexcept {
    return static_cast<uint32_t>(kLocalGf8.omega8[idx & 0xFFu]) |
           (static_cast<uint32_t>(kLocalGf8.omega8[(idx >> 8u) & 0xFFu]) << 8u) |
           (static_cast<uint32_t>(kLocalGf8.omega8[(idx >> 16u) & 0xFFu]) << 16u) |
           (static_cast<uint32_t>(kLocalGf8.omega8[(idx >> 24u) & 0xFFu]) << 24u);
}

CHEETAH_FORCE_INLINE uint8_t eval_s_8(uint32_t j, uint8_t x) noexcept {
    if (j >= 8u) return 0u;
    uint8_t y = x;
    for (uint32_t r = 0u; r < j; ++r) {
        y = static_cast<uint8_t>(kLocalGf8.sq[y] ^ y);
    }
    return y;
}

CHEETAH_FORCE_INLINE uint16_t eval_s_16(uint32_t j, uint16_t x) noexcept {
    if (j >= 16u) return 0u;
    if (j >= 8u) return static_cast<uint16_t>(eval_s_8(j - 8u, static_cast<uint8_t>(x >> 8u)));
    uint16_t y = x;
    for (uint32_t r = 0u; r < j; ++r) {
        y = static_cast<uint16_t>(l_gf16_sq(y) ^ y);
    }
    return y;
}

// Exact for all j in [0, 31] and all uint32_t x in [0, 0xFFFFFFFF] (incl. x >> 24 != 0).
CHEETAH_FORCE_INLINE uint32_t eval_s_32(uint32_t j, uint32_t x) noexcept {
    if (j >= 32u) return 0u;
    if (j >= 16u) return static_cast<uint32_t>(eval_s_16(j - 16u, static_cast<uint16_t>(x >> 16u)));
    uint32_t y = x;
    for (uint32_t r = 0u; r < j; ++r) {
        y = l_gf32_sq(y) ^ y;
    }
    return y;
}

CHEETAH_FORCE_INLINE uint32_t lch_tw_32(uint32_t st, uint32_t shift32, uint32_t local_blk) noexcept {
    if (st >= kMaxFftDim32) return 0u;
    uint32_t acc = eval_s_32(st, shift32);
    uint32_t bits = (local_blk & ((uint32_t{1u} << kMaxFftDim32) - 1u)) >> (st + 1u);
    while (bits != 0u) {
        const uint32_t k = ctz32_local(bits);
        const uint32_t col = st + 1u + k;
        if (col < kMaxFftDim32) {
            acc ^= kLocalTower.s_basis[st][col];
        }
        bits &= bits - 1u;
    }
    return acc;
}

CHEETAH_FORCE_INLINE Tier stage_tier_32(uint32_t st, uint32_t shift32, uint32_t dim) noexcept {
    if (st >= kMaxFftDim32) return Tier::Tier32;
    uint32_t mask_or = eval_s_32(st, shift32);
    const uint32_t lim = min_u32(dim, kMaxFftDim32);
    for (uint32_t k = st + 1u; k < lim; ++k) {
        mask_or |= kLocalTower.s_basis[st][k];
    }
    if ((mask_or >> 8u) == 0u) return Tier::Tier8;
    if ((mask_or >> 16u) == 0u) return Tier::Tier16;
    return Tier::Tier32;
}

// PlaneRows discriminator: strictly `pr.rows[1] != nullptr` (per #107/#110).
CHEETAH_FORCE_INLINE uint8_t* pr_mut(const PlaneRows& pr, uint32_t plane, uint32_t row) noexcept {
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

CHEETAH_FORCE_INLINE PlaneSlab slab_off(const PlaneSlab& s, size_t row_idx) noexcept {
    const size_t delta = row_idx * s.row_stride;
    return PlaneSlab{
        {
            s.p[0] ? s.p[0] + delta : nullptr,
            s.p[1] ? s.p[1] + delta : nullptr,
            s.p[2] ? s.p[2] + delta : nullptr,
            s.p[3] ? s.p[3] + delta : nullptr,
        },
        s.row_stride,
    };
}

CHEETAH_FORCE_INLINE ConstPlaneSlab as_cslab(const PlaneSlab& s) noexcept {
    return ConstPlaneSlab{{s.p[0], s.p[1], s.p[2], s.p[3]}, s.row_stride};
}

// L2 column-slab size targeting 768 KiB of Zen 5's 1 MiB L2 (snaps K=1024x2 to 384B = 1 slab),
// 64B-aligned with a nominal 256B floor (final clipped slab may be shorter; empirically 10-28%
// faster than 64B at K=4K and K=64K L=352B by avoiding 1-ZMM NOINLINE call & broadcast overhead).
CHEETAH_FORCE_INLINE size_t choose_slab_bytes(uint32_t num_rows, uint32_t planes) noexcept {
    constexpr size_t kL2Target = 768u * 1024u;
    const size_t denom = static_cast<size_t>(num_rows) * static_cast<size_t>(planes);
    if (denom == 0u) return 4096u;
    size_t sb = kL2Target / denom;
    sb &= ~size_t{63u};
    if (sb < 256u) sb = 256u;
    if (sb > 16384u) sb = 16384u;
    return sb;
}

// L3 outer column-slab targeting 16 MiB, with a nominal 64B floor so 65,536-row GF32 fits in
// Zen 5's 32 MiB CCD L3 (65536x4x64 = 16 MiB vs 64 MiB at 256B -> +18-30% on large payloads;
// 262,144-row GF32 drops 4x from 256 MiB to 64 MiB).
CHEETAH_FORCE_INLINE size_t choose_l3_slab_bytes(uint32_t num_rows, uint32_t planes) noexcept {
    constexpr size_t kL3Target = size_t{16u} * 1024u * 1024u;
    const size_t denom = static_cast<size_t>(num_rows) * static_cast<size_t>(planes);
    if (denom == 0u) return 4096u;
    size_t sb = kL3Target / denom;
    sb &= ~size_t{63u};
    if (sb < 64u) sb = 64u;
    if (sb > 16384u) sb = 16384u;
    return sb;
}

// ============================================================================
// 512-bit Primitive Helpers (`vpternlogq` 0x96 + Guard-Page-Safe __mmask64)
// ============================================================================

// Use epi64 (`vpternlogq`, GCC V8DI) matching __m512i so GCC coalesces accumulators with 0 spills!
CHEETAH_FORCE_INLINE __m512i zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

// Precondition: rem in [1, 63] (caller MUST guard `rem > 0u` and `rem < 64u`).
CHEETAH_FORCE_INLINE __mmask64 tail_mask64(size_t rem) noexcept {
    return static_cast<__mmask64>((uint64_t{1ull} << rem) - 1ull);
}

CHEETAH_FORCE_INLINE __m512i zmm_bcast8(uint8_t c) noexcept {
    return _mm512_set1_epi8(static_cast<char>(c));
}

struct Tw16Bytes {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
};

CHEETAH_FORCE_INLINE Tw16Bytes make_tw16_bytes(uint16_t w) noexcept {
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

CHEETAH_FORCE_INLINE Tw32Kind classify_tw32(uint32_t w) noexcept {
    if (w == 0u) return Tw32Kind::Zero;
    if ((w >> 8u) == 0u) return Tw32Kind::Subfield8;
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    if (w1 == 0u) return Tw32Kind::Subfield16;
    if (w0 == 0u) return Tw32Kind::ImaginaryV;
    if (w0 == w1) return Tw32Kind::DiagonalV;
    return Tw32Kind::General;
}

struct Tw32Vec {
    __m512i k00, k01, k02;
    __m512i k10, k11, k12;
    __m512i k20, k21, k22;
};

CHEETAH_FORCE_INLINE Tw32Bytes make_tw32_bytes(uint32_t w) noexcept {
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
CHEETAH_FORCE_INLINE Tw32Vec bcast_tw32_kind(const Tw32Bytes& tw) noexcept {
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
CHEETAH_FORCE_INLINE void gf32_mul_reassoc_zmm(__m512i a0,
                                               __m512i a1,
                                               __m512i a2,
                                               __m512i a3,
                                               const Tw32Vec& v,
                                               __m512i& c0,
                                               __m512i& c1,
                                               __m512i& c2,
                                               __m512i& c3) noexcept {
    const __m512i p0_0 = _mm512_gf2p8mul_epi8(a0, v.k00);
    const __m512i p0_1 = _mm512_gf2p8mul_epi8(a1, v.k01);
    const __m512i p0_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), v.k02);
    const __m512i p0_lo = _mm512_xor_si512(p0_0, p0_1);
    const __m512i p0_hi = _mm512_xor_si512(p0_0, p0_2);
    const __m512i p1_0 = _mm512_gf2p8mul_epi8(a2, v.k10);
    const __m512i p1_1 = _mm512_gf2p8mul_epi8(a3, v.k11);
    const __m512i p1_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a2, a3), v.k12);
    c0 = zmm_xor3(p0_lo, p1_0, p1_1);
    c1 = zmm_xor3(p0_hi, p1_0, p1_2);
    const __m512i u0 = _mm512_xor_si512(a0, a2);
    const __m512i u1 = _mm512_xor_si512(a1, a3);
    const __m512i p2_0 = _mm512_gf2p8mul_epi8(u0, v.k20);
    const __m512i p2_1 = _mm512_gf2p8mul_epi8(u1, v.k21);
    const __m512i p2_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), v.k22);
    c2 = zmm_xor3(p0_lo, p2_0, p2_1);
    c3 = zmm_xor3(p0_hi, p2_0, p2_2);
}

// Reassociated GF(2^32) MAC: x ^= w * y (8 vpternlogq for General, 6 muls for ImaginaryV/DiagonalV).
template <Tw32Kind Kind>
CHEETAH_FORCE_INLINE void gf32_mac_kind_zmm(__m512i& x0,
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
        x0 = _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(y0, v.k00));
        x1 = _mm512_xor_si512(x1, _mm512_gf2p8mul_epi8(y1, v.k00));
        x2 = _mm512_xor_si512(x2, _mm512_gf2p8mul_epi8(y2, v.k00));
        x3 = _mm512_xor_si512(x3, _mm512_gf2p8mul_epi8(y3, v.k00));
    } else if constexpr (Kind == Tw32Kind::Subfield16) {
        {
            const __m512i p0 = _mm512_gf2p8mul_epi8(y0, v.k00);
            const __m512i p1 = _mm512_gf2p8mul_epi8(y1, v.k01);
            x0 = zmm_xor3(x0, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), v.k02);
            x1 = zmm_xor3(x1, p0, p2);
        }
        {
            const __m512i p0 = _mm512_gf2p8mul_epi8(y2, v.k00);
            const __m512i p1 = _mm512_gf2p8mul_epi8(y3, v.k01);
            x2 = zmm_xor3(x2, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y2, y3), v.k02);
            x3 = zmm_xor3(x3, p0, p2);
        }
    } else if constexpr (Kind == Tw32Kind::ImaginaryV) {
        {
            const __m512i p1_0 = _mm512_gf2p8mul_epi8(y2, v.k10);
            const __m512i p1_1 = _mm512_gf2p8mul_epi8(y3, v.k11);
            x0 = zmm_xor3(x0, p1_0, p1_1);
            const __m512i p1_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y2, y3), v.k12);
            x1 = zmm_xor3(x1, p1_0, p1_2);
        }
        {
            const __m512i u0 = _mm512_xor_si512(y0, y2);
            const __m512i u1 = _mm512_xor_si512(y1, y3);
            const __m512i p2_0 = _mm512_gf2p8mul_epi8(u0, v.k20);
            const __m512i p2_1 = _mm512_gf2p8mul_epi8(u1, v.k21);
            x2 = zmm_xor3(x2, p2_0, p2_1);
            const __m512i p2_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), v.k22);
            x3 = zmm_xor3(x3, p2_0, p2_2);
        }
    } else if constexpr (Kind == Tw32Kind::DiagonalV) {
        {
            const __m512i p0_0 = _mm512_gf2p8mul_epi8(y0, v.k00);
            const __m512i p0_1 = _mm512_gf2p8mul_epi8(y1, v.k01);
            x0 = zmm_xor3(x0, p0_0, p0_1);
            x2 = zmm_xor3(x2, p0_0, p0_1);
            const __m512i p0_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), v.k02);
            x1 = zmm_xor3(x1, p0_0, p0_2);
            x3 = zmm_xor3(x3, p0_0, p0_2);
        }
        {
            const __m512i p1_0 = _mm512_gf2p8mul_epi8(y2, v.k10);
            const __m512i p1_1 = _mm512_gf2p8mul_epi8(y3, v.k11);
            x0 = zmm_xor3(x0, p1_0, p1_1);
            const __m512i p1_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y2, y3), v.k12);
            x1 = zmm_xor3(x1, p1_0, p1_2);
        }
    } else {
        {
            const __m512i p0_0 = _mm512_gf2p8mul_epi8(y0, v.k00);
            const __m512i p0_1 = _mm512_gf2p8mul_epi8(y1, v.k01);
            x0 = zmm_xor3(x0, p0_0, p0_1);
            x2 = zmm_xor3(x2, p0_0, p0_1);
            const __m512i p0_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), v.k02);
            x1 = zmm_xor3(x1, p0_0, p0_2);
            x3 = zmm_xor3(x3, p0_0, p0_2);
        }
        {
            const __m512i p1_0 = _mm512_gf2p8mul_epi8(y2, v.k10);
            const __m512i p1_1 = _mm512_gf2p8mul_epi8(y3, v.k11);
            x0 = zmm_xor3(x0, p1_0, p1_1);
            const __m512i p1_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y2, y3), v.k12);
            x1 = zmm_xor3(x1, p1_0, p1_2);
        }
        {
            const __m512i u0 = _mm512_xor_si512(y0, y2);
            const __m512i u1 = _mm512_xor_si512(y1, y3);
            const __m512i p2_0 = _mm512_gf2p8mul_epi8(u0, v.k20);
            const __m512i p2_1 = _mm512_gf2p8mul_epi8(u1, v.k21);
            x2 = zmm_xor3(x2, p2_0, p2_1);
            const __m512i p2_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), v.k22);
            x3 = zmm_xor3(x3, p2_0, p2_2);
        }
    }
}

// Streamed reassociated GF(2^32) MAC: 0 hoisted twiddle ZMMs (peak 4-5 temps), 100% exact for all w.
CHEETAH_FORCE_INLINE void gf32_mac_streamed_zmm(__m512i& x0,
                                                __m512i& x1,
                                                __m512i& x2,
                                                __m512i& x3,
                                                __m512i y0,
                                                __m512i y1,
                                                __m512i y2,
                                                __m512i y3,
                                                const Tw32Bytes* tw) noexcept {
    const uint8_t* tk = tw->k;
    AVX512_ASM_BARRIER("+r"(tk));
    {
        const __m512i p0_0 = _mm512_gf2p8mul_epi8(y0, zmm_bcast8(tk[0]));
        const __m512i p0_1 = _mm512_gf2p8mul_epi8(y1, zmm_bcast8(tk[1]));
        x0 = zmm_xor3(x0, p0_0, p0_1);
        x2 = zmm_xor3(x2, p0_0, p0_1);
        const __m512i p0_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), zmm_bcast8(tk[2]));
        x1 = zmm_xor3(x1, p0_0, p0_2);
        x3 = zmm_xor3(x3, p0_0, p0_2);
    }
    AVX512_ASM_BARRIER("+r"(tk));
    {
        const __m512i p1_0 = _mm512_gf2p8mul_epi8(y2, zmm_bcast8(tk[3]));
        const __m512i p1_1 = _mm512_gf2p8mul_epi8(y3, zmm_bcast8(tk[4]));
        x0 = zmm_xor3(x0, p1_0, p1_1);
        const __m512i p1_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(y2, y3), zmm_bcast8(tk[5]));
        x1 = zmm_xor3(x1, p1_0, p1_2);
    }
    AVX512_ASM_BARRIER("+r"(tk));
    {
        const __m512i u0 = _mm512_xor_si512(y0, y2);
        const __m512i u1 = _mm512_xor_si512(y1, y3);
        const __m512i p2_0 = _mm512_gf2p8mul_epi8(u0, zmm_bcast8(tk[6]));
        const __m512i p2_1 = _mm512_gf2p8mul_epi8(u1, zmm_bcast8(tk[7]));
        x2 = zmm_xor3(x2, p2_0, p2_1);
        const __m512i p2_2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), zmm_bcast8(tk[8]));
        x3 = zmm_xor3(x3, p2_0, p2_2);
    }
}

// Dual streamed GF(2^32) MAC sharing one tw: (xa += w*ya, xb += w*yb). Each of the 9 twiddle bytes is
// broadcast once (vgf2p8mulb has no embedded-broadcast form) and reused for both row pairs:
// 16 data + 3 broadcasts + <= 4 temps live, vs 2x the vpbroadcastb traffic of two separate MACs.
CHEETAH_FORCE_INLINE void gf32_mac_streamed_dual_zmm(__m512i& xa0, __m512i& xa1, __m512i& xa2,
                                                     __m512i& xa3, __m512i ya0, __m512i ya1,
                                                     __m512i ya2, __m512i ya3, __m512i& xb0,
                                                     __m512i& xb1, __m512i& xb2, __m512i& xb3,
                                                     __m512i yb0, __m512i yb1, __m512i yb2,
                                                     __m512i yb3, const Tw32Bytes* tw) noexcept {
    const uint8_t* tk = tw->k;
    AVX512_ASM_BARRIER("+r"(tk));
    {
        const __m512i c0 = zmm_bcast8(tk[0]);
        const __m512i c1 = zmm_bcast8(tk[1]);
        const __m512i c2 = zmm_bcast8(tk[2]);
        {
            const __m512i p0 = _mm512_gf2p8mul_epi8(ya0, c0);
            const __m512i p1 = _mm512_gf2p8mul_epi8(ya1, c1);
            xa0 = zmm_xor3(xa0, p0, p1);
            xa2 = zmm_xor3(xa2, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(ya0, ya1), c2);
            xa1 = zmm_xor3(xa1, p0, p2);
            xa3 = zmm_xor3(xa3, p0, p2);
        }
        {
            const __m512i p0 = _mm512_gf2p8mul_epi8(yb0, c0);
            const __m512i p1 = _mm512_gf2p8mul_epi8(yb1, c1);
            xb0 = zmm_xor3(xb0, p0, p1);
            xb2 = zmm_xor3(xb2, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(yb0, yb1), c2);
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
            const __m512i p0 = _mm512_gf2p8mul_epi8(ya2, c3);
            const __m512i p1 = _mm512_gf2p8mul_epi8(ya3, c4);
            xa0 = zmm_xor3(xa0, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(ya2, ya3), c5);
            xa1 = zmm_xor3(xa1, p0, p2);
        }
        {
            const __m512i p0 = _mm512_gf2p8mul_epi8(yb2, c3);
            const __m512i p1 = _mm512_gf2p8mul_epi8(yb3, c4);
            xb0 = zmm_xor3(xb0, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(yb2, yb3), c5);
            xb1 = zmm_xor3(xb1, p0, p2);
        }
    }
    AVX512_ASM_BARRIER("+r"(tk));
    {
        const __m512i c6 = zmm_bcast8(tk[6]);
        const __m512i c7 = zmm_bcast8(tk[7]);
        const __m512i c8 = zmm_bcast8(tk[8]);
        {
            const __m512i u0 = _mm512_xor_si512(ya0, ya2);
            const __m512i u1 = _mm512_xor_si512(ya1, ya3);
            const __m512i p0 = _mm512_gf2p8mul_epi8(u0, c6);
            const __m512i p1 = _mm512_gf2p8mul_epi8(u1, c7);
            xa2 = zmm_xor3(xa2, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), c8);
            xa3 = zmm_xor3(xa3, p0, p2);
        }
        {
            const __m512i u0 = _mm512_xor_si512(yb0, yb2);
            const __m512i u1 = _mm512_xor_si512(yb1, yb3);
            const __m512i p0 = _mm512_gf2p8mul_epi8(u0, c6);
            const __m512i p1 = _mm512_gf2p8mul_epi8(u1, c7);
            xb2 = zmm_xor3(xb2, p0, p1);
            const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), c8);
            xb3 = zmm_xor3(xb3, p0, p2);
        }
    }
}

template <Tw32Kind Kind>
CHEETAH_FORCE_INLINE void gf32_bfly_fwd_kind_zmm(__m512i& x0,
                                                 __m512i& x1,
                                                 __m512i& x2,
                                                 __m512i& x3,
                                                 __m512i& y0,
                                                 __m512i& y1,
                                                 __m512i& y2,
                                                 __m512i& y3,
                                                 const Tw32Vec& v) noexcept {
    gf32_mac_kind_zmm<Kind>(x0, x1, x2, x3, y0, y1, y2, y3, v);
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    y2 = _mm512_xor_si512(x2, y2);
    y3 = _mm512_xor_si512(x3, y3);
}

template <Tw32Kind Kind>
CHEETAH_FORCE_INLINE void gf32_bfly_inv_kind_zmm(__m512i& x0,
                                                 __m512i& x1,
                                                 __m512i& x2,
                                                 __m512i& x3,
                                                 __m512i& y0,
                                                 __m512i& y1,
                                                 __m512i& y2,
                                                 __m512i& y3,
                                                 const Tw32Vec& v) noexcept {
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    y2 = _mm512_xor_si512(x2, y2);
    y3 = _mm512_xor_si512(x3, y3);
    gf32_mac_kind_zmm<Kind>(x0, x1, x2, x3, y0, y1, y2, y3, v);
}

CHEETAH_FORCE_INLINE void gf32_bfly_fwd_streamed_zmm(__m512i& x0,
                                                     __m512i& x1,
                                                     __m512i& x2,
                                                     __m512i& x3,
                                                     __m512i& y0,
                                                     __m512i& y1,
                                                     __m512i& y2,
                                                     __m512i& y3,
                                                     const Tw32Bytes* tw) noexcept {
    gf32_mac_streamed_zmm(x0, x1, x2, x3, y0, y1, y2, y3, tw);
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    y2 = _mm512_xor_si512(x2, y2);
    y3 = _mm512_xor_si512(x3, y3);
}

CHEETAH_FORCE_INLINE void gf32_bfly_inv_streamed_zmm(__m512i& x0,
                                                     __m512i& x1,
                                                     __m512i& x2,
                                                     __m512i& x3,
                                                     __m512i& y0,
                                                     __m512i& y1,
                                                     __m512i& y2,
                                                     __m512i& y3,
                                                     const Tw32Bytes* tw) noexcept {
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    y2 = _mm512_xor_si512(x2, y2);
    y3 = _mm512_xor_si512(x3, y3);
    gf32_mac_streamed_zmm(x0, x1, x2, x3, y0, y1, y2, y3, tw);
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

void gfni512_apply_affine_gf8(uint8_t* dst,
                              const uint8_t* src,
                              uint64_t mat,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (mat == 0ull) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (mat == 0x0102040810204080ull) {
        safe_copy(dst, src, nbytes);
        return;
    }
    const __m512i vm = _mm512_set1_epi64(static_cast<long long>(mat));
    size_t i = 0u;
    for (; nbytes - i >= 256u; i += 256u) {
        const __m512i s0 = _mm512_loadu_si512(src + i);
        const __m512i s1 = _mm512_loadu_si512(src + i + 64u);
        const __m512i s2 = _mm512_loadu_si512(src + i + 128u);
        const __m512i s3 = _mm512_loadu_si512(src + i + 192u);
        _mm512_storeu_si512(dst + i, _mm512_gf2p8affine_epi64_epi8(s0, vm, 0));
        _mm512_storeu_si512(dst + i + 64u, _mm512_gf2p8affine_epi64_epi8(s1, vm, 0));
        _mm512_storeu_si512(dst + i + 128u, _mm512_gf2p8affine_epi64_epi8(s2, vm, 0));
        _mm512_storeu_si512(dst + i + 192u, _mm512_gf2p8affine_epi64_epi8(s3, vm, 0));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_gf2p8affine_epi64_epi8(s0, vm, 0));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_gf2p8affine_epi64_epi8(s0, vm, 0));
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
        _mm512_storeu_si512(dst + i, _mm512_gf2p8mul_epi8(s0, vc));
        _mm512_storeu_si512(dst + i + 64u, _mm512_gf2p8mul_epi8(s1, vc));
        _mm512_storeu_si512(dst + i + 128u, _mm512_gf2p8mul_epi8(s2, vc));
        _mm512_storeu_si512(dst + i + 192u, _mm512_gf2p8mul_epi8(s3, vc));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_gf2p8mul_epi8(s0, vc));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_gf2p8mul_epi8(s0, vc));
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
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(s0, vc)));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(d1, _mm512_gf2p8mul_epi8(s1, vc)));
        _mm512_storeu_si512(dst + i + 128u, _mm512_xor_si512(d2, _mm512_gf2p8mul_epi8(s2, vc)));
        _mm512_storeu_si512(dst + i + 192u, _mm512_xor_si512(d3, _mm512_gf2p8mul_epi8(s3, vc)));
    }
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i d0 = _mm512_loadu_si512(dst + i);
        const __m512i s0 = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(s0, vc)));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i d0 = _mm512_maskz_loadu_epi8(m, dst + i);
        const __m512i s0 = _mm512_maskz_loadu_epi8(m, src + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(s0, vc)));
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
        const __m512i pa0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i pa1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i pa2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
        const __m512i pb0 = _mm512_gf2p8mul_epi8(b0, vk0);
        const __m512i pb1 = _mm512_gf2p8mul_epi8(b1, vk1);
        const __m512i pb2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b0, b1), vk2);
        _mm512_storeu_si512(d0 + i, _mm512_xor_si512(pa0, pa1));
        _mm512_storeu_si512(d1 + i, _mm512_xor_si512(pa0, pa2));
        _mm512_storeu_si512(d0 + i + 64u, _mm512_xor_si512(pb0, pb1));
        _mm512_storeu_si512(d1 + i + 64u, _mm512_xor_si512(pb0, pb2));
    }
    if (nbytes - i >= 64u) {
        const __m512i a0 = _mm512_loadu_si512(s0 + i);
        const __m512i a1 = _mm512_loadu_si512(s1 + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
        _mm512_storeu_si512(d0 + i, _mm512_xor_si512(p0, p1));
        _mm512_storeu_si512(d1 + i, _mm512_xor_si512(p0, p2));
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, s0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, s1 + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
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
        const __m512i pa0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i pa1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i pa2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
        const __m512i pb0 = _mm512_gf2p8mul_epi8(b0, vk0);
        const __m512i pb1 = _mm512_gf2p8mul_epi8(b1, vk1);
        const __m512i pb2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(b0, b1), vk2);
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
        const __m512i p0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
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
        const __m512i p0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
        _mm512_mask_storeu_epi8(d0 + i, m, zmm_xor3(x0, p0, p1));
        _mm512_mask_storeu_epi8(d1 + i, m, zmm_xor3(x1, p0, p2));
    }
}

CHEETAH_FORCE_INLINE void gf16_mul_zmm(__m512i a0,
                                       __m512i a1,
                                       __m512i vk0,
                                       __m512i vk1,
                                       __m512i vk2,
                                       __m512i& r0,
                                       __m512i& r1) noexcept {
    const __m512i p0 = _mm512_gf2p8mul_epi8(a0, vk0);
    const __m512i p1 = _mm512_gf2p8mul_epi8(a1, vk1);
    const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
    r0 = _mm512_xor_si512(p0, p1);
    r1 = _mm512_xor_si512(p0, p2);
}

CHEETAH_NOINLINE void gfni512_scale_gf32_impl(uint8_t* d0,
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

CHEETAH_NOINLINE void gfni512_mul_add_gf32_impl(uint8_t* d0,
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
// 2. Standalone Radix-2 LCH Butterflies & Pruned / OOP Butterfly Helpers
// ============================================================================

CHEETAH_FORCE_INLINE void gf8_bfly_fwd_zmm(__m512i& x, __m512i& y, __m512i vw) noexcept {
    const __m512i p = _mm512_gf2p8mul_epi8(y, vw);
    const __m512i nx = _mm512_xor_si512(x, p);
    y = zmm_xor3(y, x, p);
    x = nx;
}

CHEETAH_FORCE_INLINE void gf8_bfly_inv_zmm(__m512i& x, __m512i& y, __m512i vw) noexcept {
    y = _mm512_xor_si512(x, y);
    x = _mm512_xor_si512(x, _mm512_gf2p8mul_epi8(y, vw));
}

CHEETAH_FORCE_INLINE void gf16_bfly_fwd_zmm(__m512i& x0,
                                            __m512i& x1,
                                            __m512i& y0,
                                            __m512i& y1,
                                            __m512i vk0,
                                            __m512i vk1,
                                            __m512i vk2) noexcept {
    const __m512i ys = _mm512_xor_si512(y0, y1);
    const __m512i p0 = _mm512_gf2p8mul_epi8(y0, vk0);
    const __m512i p1 = _mm512_gf2p8mul_epi8(y1, vk1);
    const __m512i p2 = _mm512_gf2p8mul_epi8(ys, vk2);
    x0 = zmm_xor3(x0, p0, p1);
    x1 = zmm_xor3(x1, p0, p2);
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
}

CHEETAH_FORCE_INLINE void gf16_bfly_inv_zmm(__m512i& x0,
                                            __m512i& x1,
                                            __m512i& y0,
                                            __m512i& y1,
                                            __m512i vk0,
                                            __m512i vk1,
                                            __m512i vk2) noexcept {
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    const __m512i ys = _mm512_xor_si512(y0, y1);
    const __m512i p0 = _mm512_gf2p8mul_epi8(y0, vk0);
    const __m512i p1 = _mm512_gf2p8mul_epi8(y1, vk1);
    const __m512i p2 = _mm512_gf2p8mul_epi8(ys, vk2);
    x0 = zmm_xor3(x0, p0, p1);
    x1 = zmm_xor3(x1, p0, p2);
}

void gfni512_bfly_r2_fwd_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        gfni512_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 128u; i += 128u) {
            const __m512i x0 = _mm512_loadu_si512(x + i);
            const __m512i y0 = _mm512_loadu_si512(y + i);
            const __m512i x1 = _mm512_loadu_si512(x + i + 64u);
            const __m512i y1 = _mm512_loadu_si512(y + i + 64u);
            _mm512_storeu_si512(x + i, _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(y + i, x0);
            _mm512_storeu_si512(x + i + 64u, _mm512_xor_si512(x1, y1));
            _mm512_storeu_si512(y + i + 64u, x1);
        }
        if (nbytes - i >= 64u) {
            const __m512i x0 = _mm512_loadu_si512(x + i);
            const __m512i y0 = _mm512_loadu_si512(y + i);
            _mm512_storeu_si512(x + i, _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(y + i, x0);
            i += 64u;
        }
        const size_t rem = nbytes - i;
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            const __m512i x0 = _mm512_maskz_loadu_epi8(m, x + i);
            const __m512i y0 = _mm512_maskz_loadu_epi8(m, y + i);
            _mm512_mask_storeu_epi8(x + i, m, _mm512_xor_si512(x0, y0));
            _mm512_mask_storeu_epi8(y + i, m, x0);
        }
        return;
    }
    const __m512i vw = zmm_bcast8(w);
    size_t i = 0u;
    for (; nbytes - i >= 256u; i += 256u) {
        __m512i x0 = _mm512_loadu_si512(x + i);
        __m512i y0 = _mm512_loadu_si512(y + i);
        __m512i x1 = _mm512_loadu_si512(x + i + 64u);
        __m512i y1 = _mm512_loadu_si512(y + i + 64u);
        __m512i x2 = _mm512_loadu_si512(x + i + 128u);
        __m512i y2 = _mm512_loadu_si512(y + i + 128u);
        __m512i x3 = _mm512_loadu_si512(x + i + 192u);
        __m512i y3 = _mm512_loadu_si512(y + i + 192u);
        gf8_bfly_fwd_zmm(x0, y0, vw);
        gf8_bfly_fwd_zmm(x1, y1, vw);
        gf8_bfly_fwd_zmm(x2, y2, vw);
        gf8_bfly_fwd_zmm(x3, y3, vw);
        _mm512_storeu_si512(x + i, x0);
        _mm512_storeu_si512(y + i, y0);
        _mm512_storeu_si512(x + i + 64u, x1);
        _mm512_storeu_si512(y + i + 64u, y1);
        _mm512_storeu_si512(x + i + 128u, x2);
        _mm512_storeu_si512(y + i + 128u, y2);
        _mm512_storeu_si512(x + i + 192u, x3);
        _mm512_storeu_si512(y + i + 192u, y3);
    }
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(x + i);
        __m512i y0 = _mm512_loadu_si512(y + i);
        gf8_bfly_fwd_zmm(x0, y0, vw);
        _mm512_storeu_si512(x + i, x0);
        _mm512_storeu_si512(y + i, y0);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, x + i);
        __m512i y0 = _mm512_maskz_loadu_epi8(m, y + i);
        gf8_bfly_fwd_zmm(x0, y0, vw);
        _mm512_mask_storeu_epi8(x + i, m, x0);
        _mm512_mask_storeu_epi8(y + i, m, y0);
    }
}

void gfni512_bfly_r2_inv_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        gfni512_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 128u; i += 128u) {
            const __m512i x0 = _mm512_loadu_si512(x + i);
            const __m512i y0 = _mm512_loadu_si512(y + i);
            const __m512i x1 = _mm512_loadu_si512(x + i + 64u);
            const __m512i y1 = _mm512_loadu_si512(y + i + 64u);
            _mm512_storeu_si512(y + i, _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(x + i, y0);
            _mm512_storeu_si512(y + i + 64u, _mm512_xor_si512(x1, y1));
            _mm512_storeu_si512(x + i + 64u, y1);
        }
        if (nbytes - i >= 64u) {
            const __m512i x0 = _mm512_loadu_si512(x + i);
            const __m512i y0 = _mm512_loadu_si512(y + i);
            _mm512_storeu_si512(y + i, _mm512_xor_si512(x0, y0));
            _mm512_storeu_si512(x + i, y0);
            i += 64u;
        }
        const size_t rem = nbytes - i;
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            const __m512i x0 = _mm512_maskz_loadu_epi8(m, x + i);
            const __m512i y0 = _mm512_maskz_loadu_epi8(m, y + i);
            _mm512_mask_storeu_epi8(y + i, m, _mm512_xor_si512(x0, y0));
            _mm512_mask_storeu_epi8(x + i, m, y0);
        }
        return;
    }
    const __m512i vw = zmm_bcast8(w);
    size_t i = 0u;
    for (; nbytes - i >= 256u; i += 256u) {
        __m512i x0 = _mm512_loadu_si512(x + i);
        __m512i y0 = _mm512_loadu_si512(y + i);
        __m512i x1 = _mm512_loadu_si512(x + i + 64u);
        __m512i y1 = _mm512_loadu_si512(y + i + 64u);
        __m512i x2 = _mm512_loadu_si512(x + i + 128u);
        __m512i y2 = _mm512_loadu_si512(y + i + 128u);
        __m512i x3 = _mm512_loadu_si512(x + i + 192u);
        __m512i y3 = _mm512_loadu_si512(y + i + 192u);
        gf8_bfly_inv_zmm(x0, y0, vw);
        gf8_bfly_inv_zmm(x1, y1, vw);
        gf8_bfly_inv_zmm(x2, y2, vw);
        gf8_bfly_inv_zmm(x3, y3, vw);
        _mm512_storeu_si512(x + i, x0);
        _mm512_storeu_si512(y + i, y0);
        _mm512_storeu_si512(x + i + 64u, x1);
        _mm512_storeu_si512(y + i + 64u, y1);
        _mm512_storeu_si512(x + i + 128u, x2);
        _mm512_storeu_si512(y + i + 128u, y2);
        _mm512_storeu_si512(x + i + 192u, x3);
        _mm512_storeu_si512(y + i + 192u, y3);
    }
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(x + i);
        __m512i y0 = _mm512_loadu_si512(y + i);
        gf8_bfly_inv_zmm(x0, y0, vw);
        _mm512_storeu_si512(x + i, x0);
        _mm512_storeu_si512(y + i, y0);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, x + i);
        __m512i y0 = _mm512_maskz_loadu_epi8(m, y + i);
        gf8_bfly_inv_zmm(x0, y0, vw);
        _mm512_mask_storeu_epi8(x + i, m, x0);
        _mm512_mask_storeu_epi8(y + i, m, y0);
    }
}

void gfni512_bfly_r2_fwd_gf16(uint8_t* x0,
                              uint8_t* x1,
                              uint8_t* y0,
                              uint8_t* y1,
                              uint16_t w,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni512_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        gfni512_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const __m512i vk0 = zmm_bcast8(tw.k0);
    const __m512i vk1 = zmm_bcast8(tw.k1);
    const __m512i vk2 = zmm_bcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        __m512i ax0 = _mm512_loadu_si512(x0 + i);
        __m512i ax1 = _mm512_loadu_si512(x1 + i);
        __m512i ay0 = _mm512_loadu_si512(y0 + i);
        __m512i ay1 = _mm512_loadu_si512(y1 + i);
        __m512i bx0 = _mm512_loadu_si512(x0 + i + 64u);
        __m512i bx1 = _mm512_loadu_si512(x1 + i + 64u);
        __m512i by0 = _mm512_loadu_si512(y0 + i + 64u);
        __m512i by1 = _mm512_loadu_si512(y1 + i + 64u);
        gf16_bfly_fwd_zmm(ax0, ax1, ay0, ay1, vk0, vk1, vk2);
        gf16_bfly_fwd_zmm(bx0, bx1, by0, by1, vk0, vk1, vk2);
        _mm512_storeu_si512(x0 + i, ax0);
        _mm512_storeu_si512(x1 + i, ax1);
        _mm512_storeu_si512(y0 + i, ay0);
        _mm512_storeu_si512(y1 + i, ay1);
        _mm512_storeu_si512(x0 + i + 64u, bx0);
        _mm512_storeu_si512(x1 + i + 64u, bx1);
        _mm512_storeu_si512(y0 + i + 64u, by0);
        _mm512_storeu_si512(y1 + i + 64u, by1);
    }
    if (nbytes - i >= 64u) {
        __m512i ax0 = _mm512_loadu_si512(x0 + i);
        __m512i ax1 = _mm512_loadu_si512(x1 + i);
        __m512i ay0 = _mm512_loadu_si512(y0 + i);
        __m512i ay1 = _mm512_loadu_si512(y1 + i);
        gf16_bfly_fwd_zmm(ax0, ax1, ay0, ay1, vk0, vk1, vk2);
        _mm512_storeu_si512(x0 + i, ax0);
        _mm512_storeu_si512(x1 + i, ax1);
        _mm512_storeu_si512(y0 + i, ay0);
        _mm512_storeu_si512(y1 + i, ay1);
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i ax0 = _mm512_maskz_loadu_epi8(m, x0 + i);
        __m512i ax1 = _mm512_maskz_loadu_epi8(m, x1 + i);
        __m512i ay0 = _mm512_maskz_loadu_epi8(m, y0 + i);
        __m512i ay1 = _mm512_maskz_loadu_epi8(m, y1 + i);
        gf16_bfly_fwd_zmm(ax0, ax1, ay0, ay1, vk0, vk1, vk2);
        _mm512_mask_storeu_epi8(x0 + i, m, ax0);
        _mm512_mask_storeu_epi8(x1 + i, m, ax1);
        _mm512_mask_storeu_epi8(y0 + i, m, ay0);
        _mm512_mask_storeu_epi8(y1 + i, m, ay1);
    }
}

void gfni512_bfly_r2_inv_gf16(uint8_t* x0,
                              uint8_t* x1,
                              uint8_t* y0,
                              uint8_t* y1,
                              uint16_t w,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni512_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        gfni512_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const __m512i vk0 = zmm_bcast8(tw.k0);
    const __m512i vk1 = zmm_bcast8(tw.k1);
    const __m512i vk2 = zmm_bcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        __m512i ax0 = _mm512_loadu_si512(x0 + i);
        __m512i ax1 = _mm512_loadu_si512(x1 + i);
        __m512i ay0 = _mm512_loadu_si512(y0 + i);
        __m512i ay1 = _mm512_loadu_si512(y1 + i);
        __m512i bx0 = _mm512_loadu_si512(x0 + i + 64u);
        __m512i bx1 = _mm512_loadu_si512(x1 + i + 64u);
        __m512i by0 = _mm512_loadu_si512(y0 + i + 64u);
        __m512i by1 = _mm512_loadu_si512(y1 + i + 64u);
        gf16_bfly_inv_zmm(ax0, ax1, ay0, ay1, vk0, vk1, vk2);
        gf16_bfly_inv_zmm(bx0, bx1, by0, by1, vk0, vk1, vk2);
        _mm512_storeu_si512(x0 + i, ax0);
        _mm512_storeu_si512(x1 + i, ax1);
        _mm512_storeu_si512(y0 + i, ay0);
        _mm512_storeu_si512(y1 + i, ay1);
        _mm512_storeu_si512(x0 + i + 64u, bx0);
        _mm512_storeu_si512(x1 + i + 64u, bx1);
        _mm512_storeu_si512(y0 + i + 64u, by0);
        _mm512_storeu_si512(y1 + i + 64u, by1);
    }
    if (nbytes - i >= 64u) {
        __m512i ax0 = _mm512_loadu_si512(x0 + i);
        __m512i ax1 = _mm512_loadu_si512(x1 + i);
        __m512i ay0 = _mm512_loadu_si512(y0 + i);
        __m512i ay1 = _mm512_loadu_si512(y1 + i);
        gf16_bfly_inv_zmm(ax0, ax1, ay0, ay1, vk0, vk1, vk2);
        _mm512_storeu_si512(x0 + i, ax0);
        _mm512_storeu_si512(x1 + i, ax1);
        _mm512_storeu_si512(y0 + i, ay0);
        _mm512_storeu_si512(y1 + i, ay1);
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i ax0 = _mm512_maskz_loadu_epi8(m, x0 + i);
        __m512i ax1 = _mm512_maskz_loadu_epi8(m, x1 + i);
        __m512i ay0 = _mm512_maskz_loadu_epi8(m, y0 + i);
        __m512i ay1 = _mm512_maskz_loadu_epi8(m, y1 + i);
        gf16_bfly_inv_zmm(ax0, ax1, ay0, ay1, vk0, vk1, vk2);
        _mm512_mask_storeu_epi8(x0 + i, m, ax0);
        _mm512_mask_storeu_epi8(x1 + i, m, ax1);
        _mm512_mask_storeu_epi8(y0 + i, m, ay0);
        _mm512_mask_storeu_epi8(y1 + i, m, ay1);
    }
}

// 9 hoisted Karatsuba twiddles + 8 data ZMMs + ~6 temps = 23 / 32 ZMMs, 0 spills.
CHEETAH_NOINLINE void gfni512_bfly_r2_fwd_gf32_impl(uint8_t* x0,
                                                    uint8_t* x1,
                                                    uint8_t* x2,
                                                    uint8_t* x3,
                                                    uint8_t* y0,
                                                    uint8_t* y1,
                                                    uint8_t* y2,
                                                    uint8_t* y3,
                                                    uint32_t w,
                                                    size_t nbytes) noexcept {
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni512_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        gfni512_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        gfni512_bfly_r2_fwd_gf8(x2, y2, w8, nbytes);
        gfni512_bfly_r2_fwd_gf8(x3, y3, w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni512_bfly_r2_fwd_gf16(x0, x1, y0, y1, w16, nbytes);
        gfni512_bfly_r2_fwd_gf16(x2, x3, y2, y3, w16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(w);
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(tw);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i vx0 = _mm512_loadu_si512(x0 + i);
        __m512i vx1 = _mm512_loadu_si512(x1 + i);
        __m512i vx2 = _mm512_loadu_si512(x2 + i);
        __m512i vx3 = _mm512_loadu_si512(x3 + i);
        __m512i vy0 = _mm512_loadu_si512(y0 + i);
        __m512i vy1 = _mm512_loadu_si512(y1 + i);
        __m512i vy2 = _mm512_loadu_si512(y2 + i);
        __m512i vy3 = _mm512_loadu_si512(y3 + i);
        gf32_bfly_fwd_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_storeu_si512(x0 + i, vx0);
        _mm512_storeu_si512(x1 + i, vx1);
        _mm512_storeu_si512(x2 + i, vx2);
        _mm512_storeu_si512(x3 + i, vx3);
        _mm512_storeu_si512(y0 + i, vy0);
        _mm512_storeu_si512(y1 + i, vy1);
        _mm512_storeu_si512(y2 + i, vy2);
        _mm512_storeu_si512(y3 + i, vy3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i vx0 = _mm512_maskz_loadu_epi8(m, x0 + i);
        __m512i vx1 = _mm512_maskz_loadu_epi8(m, x1 + i);
        __m512i vx2 = _mm512_maskz_loadu_epi8(m, x2 + i);
        __m512i vx3 = _mm512_maskz_loadu_epi8(m, x3 + i);
        __m512i vy0 = _mm512_maskz_loadu_epi8(m, y0 + i);
        __m512i vy1 = _mm512_maskz_loadu_epi8(m, y1 + i);
        __m512i vy2 = _mm512_maskz_loadu_epi8(m, y2 + i);
        __m512i vy3 = _mm512_maskz_loadu_epi8(m, y3 + i);
        gf32_bfly_fwd_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_mask_storeu_epi8(x0 + i, m, vx0);
        _mm512_mask_storeu_epi8(x1 + i, m, vx1);
        _mm512_mask_storeu_epi8(x2 + i, m, vx2);
        _mm512_mask_storeu_epi8(x3 + i, m, vx3);
        _mm512_mask_storeu_epi8(y0 + i, m, vy0);
        _mm512_mask_storeu_epi8(y1 + i, m, vy1);
        _mm512_mask_storeu_epi8(y2 + i, m, vy2);
        _mm512_mask_storeu_epi8(y3 + i, m, vy3);
    }
}

CHEETAH_NOINLINE void gfni512_bfly_r2_inv_gf32_impl(uint8_t* x0,
                                                    uint8_t* x1,
                                                    uint8_t* x2,
                                                    uint8_t* x3,
                                                    uint8_t* y0,
                                                    uint8_t* y1,
                                                    uint8_t* y2,
                                                    uint8_t* y3,
                                                    uint32_t w,
                                                    size_t nbytes) noexcept {
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni512_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        gfni512_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        gfni512_bfly_r2_inv_gf8(x2, y2, w8, nbytes);
        gfni512_bfly_r2_inv_gf8(x3, y3, w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni512_bfly_r2_inv_gf16(x0, x1, y0, y1, w16, nbytes);
        gfni512_bfly_r2_inv_gf16(x2, x3, y2, y3, w16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(w);
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(tw);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i vx0 = _mm512_loadu_si512(x0 + i);
        __m512i vx1 = _mm512_loadu_si512(x1 + i);
        __m512i vx2 = _mm512_loadu_si512(x2 + i);
        __m512i vx3 = _mm512_loadu_si512(x3 + i);
        __m512i vy0 = _mm512_loadu_si512(y0 + i);
        __m512i vy1 = _mm512_loadu_si512(y1 + i);
        __m512i vy2 = _mm512_loadu_si512(y2 + i);
        __m512i vy3 = _mm512_loadu_si512(y3 + i);
        gf32_bfly_inv_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_storeu_si512(y0 + i, vy0);
        _mm512_storeu_si512(y1 + i, vy1);
        _mm512_storeu_si512(y2 + i, vy2);
        _mm512_storeu_si512(y3 + i, vy3);
        _mm512_storeu_si512(x0 + i, vx0);
        _mm512_storeu_si512(x1 + i, vx1);
        _mm512_storeu_si512(x2 + i, vx2);
        _mm512_storeu_si512(x3 + i, vx3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i vx0 = _mm512_maskz_loadu_epi8(m, x0 + i);
        __m512i vx1 = _mm512_maskz_loadu_epi8(m, x1 + i);
        __m512i vx2 = _mm512_maskz_loadu_epi8(m, x2 + i);
        __m512i vx3 = _mm512_maskz_loadu_epi8(m, x3 + i);
        __m512i vy0 = _mm512_maskz_loadu_epi8(m, y0 + i);
        __m512i vy1 = _mm512_maskz_loadu_epi8(m, y1 + i);
        __m512i vy2 = _mm512_maskz_loadu_epi8(m, y2 + i);
        __m512i vy3 = _mm512_maskz_loadu_epi8(m, y3 + i);
        gf32_bfly_inv_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_mask_storeu_epi8(y0 + i, m, vy0);
        _mm512_mask_storeu_epi8(y1 + i, m, vy1);
        _mm512_mask_storeu_epi8(y2 + i, m, vy2);
        _mm512_mask_storeu_epi8(y3 + i, m, vy3);
        _mm512_mask_storeu_epi8(x0 + i, m, vx0);
        _mm512_mask_storeu_epi8(x1 + i, m, vx1);
        _mm512_mask_storeu_epi8(x2 + i, m, vx2);
        _mm512_mask_storeu_epi8(x3 + i, m, vx3);
    }
}

void gfni512_bfly_r2_fwd_gf32(uint8_t* const x[4],
                              uint8_t* const y[4],
                              uint32_t w,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    gfni512_bfly_r2_fwd_gf32_impl(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], w, nbytes);
}

void gfni512_bfly_r2_inv_gf32(uint8_t* const x[4],
                              uint8_t* const y[4],
                              uint32_t w,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    gfni512_bfly_r2_inv_gf32_impl(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], w, nbytes);
}

// Pruned-IFFT 1-pass zero-hi inverse butterfly: y' = x, x' = (1 ^ w) * x (when input y == 0).
CHEETAH_NOINLINE void gfni512_r2_inv_zero_hi_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
    if (w1 == 0u) {
        const __m512i z = _mm512_setzero_si512();
        size_t i = 0u;
        for (; nbytes - i >= 128u; i += 128u) {
            const __m512i a0 = _mm512_loadu_si512(x + i);
            const __m512i a1 = _mm512_loadu_si512(x + i + 64u);
            _mm512_storeu_si512(y + i, a0);
            _mm512_storeu_si512(y + i + 64u, a1);
            _mm512_storeu_si512(x + i, z);
            _mm512_storeu_si512(x + i + 64u, z);
        }
        if (nbytes - i >= 64u) {
            const __m512i a0 = _mm512_loadu_si512(x + i);
            _mm512_storeu_si512(y + i, a0);
            _mm512_storeu_si512(x + i, z);
            i += 64u;
        }
        const size_t rem = nbytes - i;
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            const __m512i a0 = _mm512_maskz_loadu_epi8(m, x + i);
            _mm512_mask_storeu_epi8(y + i, m, a0);
            _mm512_mask_storeu_epi8(x + i, m, z);
        }
        return;
    }
    if (w1 == 1u) {
        safe_copy(y, x, nbytes);
        return;
    }
    const __m512i vw = zmm_bcast8(w1);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i a0 = _mm512_loadu_si512(x + i);
        const __m512i a1 = _mm512_loadu_si512(x + i + 64u);
        _mm512_storeu_si512(y + i, a0);
        _mm512_storeu_si512(y + i + 64u, a1);
        _mm512_storeu_si512(x + i, _mm512_gf2p8mul_epi8(a0, vw));
        _mm512_storeu_si512(x + i + 64u, _mm512_gf2p8mul_epi8(a1, vw));
    }
    if (nbytes - i >= 64u) {
        const __m512i a0 = _mm512_loadu_si512(x + i);
        _mm512_storeu_si512(y + i, a0);
        _mm512_storeu_si512(x + i, _mm512_gf2p8mul_epi8(a0, vw));
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, x + i);
        _mm512_mask_storeu_epi8(y + i, m, a0);
        _mm512_mask_storeu_epi8(x + i, m, _mm512_gf2p8mul_epi8(a0, vw));
    }
}

CHEETAH_NOINLINE void gfni512_r2_inv_zero_hi_gf16(uint8_t* x0,
                                 uint8_t* x1,
                                 uint8_t* y0,
                                 uint8_t* y1,
                                 uint16_t w,
                                 size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
    if ((w1 >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w1);
        gfni512_r2_inv_zero_hi_gf8(x0, y0, static_cast<uint8_t>(w8 ^ 1u), nbytes);
        gfni512_r2_inv_zero_hi_gf8(x1, y1, static_cast<uint8_t>(w8 ^ 1u), nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w1);
    const __m512i vk0 = zmm_bcast8(tw.k0);
    const __m512i vk1 = zmm_bcast8(tw.k1);
    const __m512i vk2 = zmm_bcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(x0 + i);
        const __m512i a1 = _mm512_loadu_si512(x1 + i);
        _mm512_storeu_si512(y0 + i, a0);
        _mm512_storeu_si512(y1 + i, a1);
        __m512i r0, r1;
        gf16_mul_zmm(a0, a1, vk0, vk1, vk2, r0, r1);
        _mm512_storeu_si512(x0 + i, r0);
        _mm512_storeu_si512(x1 + i, r1);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, x0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, x1 + i);
        _mm512_mask_storeu_epi8(y0 + i, m, a0);
        _mm512_mask_storeu_epi8(y1 + i, m, a1);
        __m512i r0, r1;
        gf16_mul_zmm(a0, a1, vk0, vk1, vk2, r0, r1);
        _mm512_mask_storeu_epi8(x0 + i, m, r0);
        _mm512_mask_storeu_epi8(x1 + i, m, r1);
    }
}

CHEETAH_NOINLINE void gfni512_r2_inv_zero_hi_gf32_slab(const PlaneSlab& s,
                                      size_t ox,
                                      size_t oy,
                                      uint32_t w,
                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const uint32_t w1 = w ^ 1u;
    if ((w1 >> 8u) == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            gfni512_r2_inv_zero_hi_gf8(s.p[q] + ox, s.p[q] + oy, static_cast<uint8_t>(w), nbytes);
        }
        return;
    }
    if ((w1 >> 16u) == 0u) {
        gfni512_r2_inv_zero_hi_gf16(s.p[0] + ox, s.p[1] + ox, s.p[0] + oy, s.p[1] + oy,
                                    static_cast<uint16_t>(w), nbytes);
        gfni512_r2_inv_zero_hi_gf16(s.p[2] + ox, s.p[3] + ox, s.p[2] + oy, s.p[3] + oy,
                                    static_cast<uint16_t>(w), nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(w1);
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(tw);
    uint8_t* x0 = s.p[0] + ox;
    uint8_t* x1 = s.p[1] + ox;
    uint8_t* x2 = s.p[2] + ox;
    uint8_t* x3 = s.p[3] + ox;
    uint8_t* y0 = s.p[0] + oy;
    uint8_t* y1 = s.p[1] + oy;
    uint8_t* y2 = s.p[2] + oy;
    uint8_t* y3 = s.p[3] + oy;
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(x0 + i);
        const __m512i a1 = _mm512_loadu_si512(x1 + i);
        const __m512i a2 = _mm512_loadu_si512(x2 + i);
        const __m512i a3 = _mm512_loadu_si512(x3 + i);
        _mm512_storeu_si512(y0 + i, a0);
        _mm512_storeu_si512(y1 + i, a1);
        _mm512_storeu_si512(y2 + i, a2);
        _mm512_storeu_si512(y3 + i, a3);
        __m512i c0, c1, c2, c3;
        gf32_mul_reassoc_zmm(a0, a1, a2, a3, v, c0, c1, c2, c3);
        _mm512_storeu_si512(x0 + i, c0);
        _mm512_storeu_si512(x1 + i, c1);
        _mm512_storeu_si512(x2 + i, c2);
        _mm512_storeu_si512(x3 + i, c3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, x0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, x1 + i);
        const __m512i a2 = _mm512_maskz_loadu_epi8(m, x2 + i);
        const __m512i a3 = _mm512_maskz_loadu_epi8(m, x3 + i);
        _mm512_mask_storeu_epi8(y0 + i, m, a0);
        _mm512_mask_storeu_epi8(y1 + i, m, a1);
        _mm512_mask_storeu_epi8(y2 + i, m, a2);
        _mm512_mask_storeu_epi8(y3 + i, m, a3);
        __m512i c0, c1, c2, c3;
        gf32_mul_reassoc_zmm(a0, a1, a2, a3, v, c0, c1, c2, c3);
        _mm512_mask_storeu_epi8(x0 + i, m, c0);
        _mm512_mask_storeu_epi8(x1 + i, m, c1);
        _mm512_mask_storeu_epi8(x2 + i, m, c2);
        _mm512_mask_storeu_epi8(x3 + i, m, c3);
    }
}

// Out-of-place half-butterfly for subcoset/targets: dst = slo ^ w * shi (supports dst == slo).
void gfni512_r2_lo_only_oop_gf8(uint8_t* dst,
                                const uint8_t* slo,
                                const uint8_t* shi,
                                uint8_t w,
                                size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        safe_copy(dst, slo, nbytes);
        return;
    }
    if (dst == slo) {
        gfni512_mul_add_gf8(dst, shi, w, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 64u; i += 64u) {
            _mm512_storeu_si512(
                dst + i, _mm512_xor_si512(_mm512_loadu_si512(slo + i), _mm512_loadu_si512(shi + i)));
        }
        const size_t rem = nbytes - i;
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            _mm512_mask_storeu_epi8(
                dst + i, m,
                _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, slo + i),
                                 _mm512_maskz_loadu_epi8(m, shi + i)));
        }
        return;
    }
    const __m512i vw = zmm_bcast8(w);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i l0 = _mm512_loadu_si512(slo + i);
        const __m512i h0 = _mm512_loadu_si512(shi + i);
        const __m512i l1 = _mm512_loadu_si512(slo + i + 64u);
        const __m512i h1 = _mm512_loadu_si512(shi + i + 64u);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(l0, _mm512_gf2p8mul_epi8(h0, vw)));
        _mm512_storeu_si512(dst + i + 64u, _mm512_xor_si512(l1, _mm512_gf2p8mul_epi8(h1, vw)));
    }
    if (nbytes - i >= 64u) {
        const __m512i l0 = _mm512_loadu_si512(slo + i);
        const __m512i h0 = _mm512_loadu_si512(shi + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(l0, _mm512_gf2p8mul_epi8(h0, vw)));
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i l0 = _mm512_maskz_loadu_epi8(m, slo + i);
        const __m512i h0 = _mm512_maskz_loadu_epi8(m, shi + i);
        _mm512_mask_storeu_epi8(dst + i, m, _mm512_xor_si512(l0, _mm512_gf2p8mul_epi8(h0, vw)));
    }
}

void gfni512_r2_lo_only_oop_gf16(uint8_t* d0,
                                 uint8_t* d1,
                                 const uint8_t* l0,
                                 const uint8_t* l1,
                                 const uint8_t* h0,
                                 const uint8_t* h1,
                                 uint16_t w,
                                 size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni512_r2_lo_only_oop_gf8(d0, l0, h0, w8, nbytes);
        gfni512_r2_lo_only_oop_gf8(d1, l1, h1, w8, nbytes);
        return;
    }
    if (d0 == l0 && d1 == l1) {
        gfni512_mul_add_gf16(d0, d1, h0, h1, w, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const __m512i vk0 = zmm_bcast8(tw.k0);
    const __m512i vk1 = zmm_bcast8(tw.k1);
    const __m512i vk2 = zmm_bcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(h0 + i);
        const __m512i a1 = _mm512_loadu_si512(h1 + i);
        const __m512i x0 = _mm512_loadu_si512(l0 + i);
        const __m512i x1 = _mm512_loadu_si512(l1 + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
        _mm512_storeu_si512(d0 + i, zmm_xor3(x0, p0, p1));
        _mm512_storeu_si512(d1 + i, zmm_xor3(x1, p0, p2));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, h0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, h1 + i);
        const __m512i x0 = _mm512_maskz_loadu_epi8(m, l0 + i);
        const __m512i x1 = _mm512_maskz_loadu_epi8(m, l1 + i);
        const __m512i p0 = _mm512_gf2p8mul_epi8(a0, vk0);
        const __m512i p1 = _mm512_gf2p8mul_epi8(a1, vk1);
        const __m512i p2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(a0, a1), vk2);
        _mm512_mask_storeu_epi8(d0 + i, m, zmm_xor3(x0, p0, p1));
        _mm512_mask_storeu_epi8(d1 + i, m, zmm_xor3(x1, p0, p2));
    }
}

// Direct single-pass full-width GF32 low-only OOP: dst = src_lo ^ w * src_hi (0 copies, alias-safe).
CHEETAH_NOINLINE void gfni512_r2_lo_only_oop_gf32_full(const PlaneSlab& dst,
                                                       size_t od,
                                                       const ConstPlaneSlab& src,
                                                       size_t olo,
                                                       size_t ohi,
                                                       uint32_t w,
                                                       size_t nbytes) noexcept {
    const Tw32Bytes tw = make_tw32_bytes(w);
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(tw);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const size_t po = olo + i;
        const size_t ph = ohi + i;
        const size_t pd = od + i;
        __m512i vx0 = _mm512_loadu_si512(src.p[0] + po);
        __m512i vx1 = _mm512_loadu_si512(src.p[1] + po);
        __m512i vx2 = _mm512_loadu_si512(src.p[2] + po);
        __m512i vx3 = _mm512_loadu_si512(src.p[3] + po);
        const __m512i vy0 = _mm512_loadu_si512(src.p[0] + ph);
        const __m512i vy1 = _mm512_loadu_si512(src.p[1] + ph);
        const __m512i vy2 = _mm512_loadu_si512(src.p[2] + ph);
        const __m512i vy3 = _mm512_loadu_si512(src.p[3] + ph);
        gf32_mac_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_storeu_si512(dst.p[0] + pd, vx0);
        _mm512_storeu_si512(dst.p[1] + pd, vx1);
        _mm512_storeu_si512(dst.p[2] + pd, vx2);
        _mm512_storeu_si512(dst.p[3] + pd, vx3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const size_t po = olo + i;
        const size_t ph = ohi + i;
        const size_t pd = od + i;
        __m512i vx0 = _mm512_maskz_loadu_epi8(m, src.p[0] + po);
        __m512i vx1 = _mm512_maskz_loadu_epi8(m, src.p[1] + po);
        __m512i vx2 = _mm512_maskz_loadu_epi8(m, src.p[2] + po);
        __m512i vx3 = _mm512_maskz_loadu_epi8(m, src.p[3] + po);
        const __m512i vy0 = _mm512_maskz_loadu_epi8(m, src.p[0] + ph);
        const __m512i vy1 = _mm512_maskz_loadu_epi8(m, src.p[1] + ph);
        const __m512i vy2 = _mm512_maskz_loadu_epi8(m, src.p[2] + ph);
        const __m512i vy3 = _mm512_maskz_loadu_epi8(m, src.p[3] + ph);
        gf32_mac_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_mask_storeu_epi8(dst.p[0] + pd, m, vx0);
        _mm512_mask_storeu_epi8(dst.p[1] + pd, m, vx1);
        _mm512_mask_storeu_epi8(dst.p[2] + pd, m, vx2);
        _mm512_mask_storeu_epi8(dst.p[3] + pd, m, vx3);
    }
}

void gfni512_r2_lo_only_oop_gf32_slab(const PlaneSlab& dst,
                                      size_t od,
                                      const ConstPlaneSlab& src,
                                      size_t olo,
                                      size_t ohi,
                                      uint32_t w,
                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            safe_copy(dst.p[q] + od, src.p[q] + olo, nbytes);
        }
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            gfni512_r2_lo_only_oop_gf8(dst.p[q] + od, src.p[q] + olo, src.p[q] + ohi, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni512_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo, src.p[1] + olo,
                                    src.p[0] + ohi, src.p[1] + ohi, w16, nbytes);
        gfni512_r2_lo_only_oop_gf16(dst.p[2] + od, dst.p[3] + od, src.p[2] + olo, src.p[3] + olo,
                                    src.p[2] + ohi, src.p[3] + ohi, w16, nbytes);
        return;
    }
    gfni512_r2_lo_only_oop_gf32_full(dst, od, src, olo, ohi, w, nbytes);
}

// Out-of-place forward R2 butterfly (supports dx == sx && dy == sy).
void gfni512_bfly_r2_fwd_oop_gf8(uint8_t* dx,
                                 uint8_t* dy,
                                 const uint8_t* sx,
                                 const uint8_t* sy,
                                 uint8_t w,
                                 size_t nbytes) noexcept {
    if (dx == sx && dy == sy) {
        gfni512_bfly_r2_fwd_gf8(dx, dy, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
    const __m512i vw = zmm_bcast8(w);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(sx + i);
        __m512i y0 = _mm512_loadu_si512(sy + i);
        gf8_bfly_fwd_zmm(x0, y0, vw);
        _mm512_storeu_si512(dx + i, x0);
        _mm512_storeu_si512(dy + i, y0);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, sx + i);
        __m512i y0 = _mm512_maskz_loadu_epi8(m, sy + i);
        gf8_bfly_fwd_zmm(x0, y0, vw);
        _mm512_mask_storeu_epi8(dx + i, m, x0);
        _mm512_mask_storeu_epi8(dy + i, m, y0);
    }
}

void gfni512_bfly_r2_fwd_oop_gf16(uint8_t* dx0,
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
        gfni512_bfly_r2_fwd_gf16(dx0, dx1, dy0, dy1, w, nbytes);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni512_bfly_r2_fwd_oop_gf8(dx0, dy0, sx0, sy0, w8, nbytes);
        gfni512_bfly_r2_fwd_oop_gf8(dx1, dy1, sx1, sy1, w8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const __m512i vk0 = zmm_bcast8(tw.k0);
    const __m512i vk1 = zmm_bcast8(tw.k1);
    const __m512i vk2 = zmm_bcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(sx0 + i);
        __m512i x1 = _mm512_loadu_si512(sx1 + i);
        __m512i y0 = _mm512_loadu_si512(sy0 + i);
        __m512i y1 = _mm512_loadu_si512(sy1 + i);
        gf16_bfly_fwd_zmm(x0, x1, y0, y1, vk0, vk1, vk2);
        _mm512_storeu_si512(dx0 + i, x0);
        _mm512_storeu_si512(dx1 + i, x1);
        _mm512_storeu_si512(dy0 + i, y0);
        _mm512_storeu_si512(dy1 + i, y1);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, sx0 + i);
        __m512i x1 = _mm512_maskz_loadu_epi8(m, sx1 + i);
        __m512i y0 = _mm512_maskz_loadu_epi8(m, sy0 + i);
        __m512i y1 = _mm512_maskz_loadu_epi8(m, sy1 + i);
        gf16_bfly_fwd_zmm(x0, x1, y0, y1, vk0, vk1, vk2);
        _mm512_mask_storeu_epi8(dx0 + i, m, x0);
        _mm512_mask_storeu_epi8(dx1 + i, m, x1);
        _mm512_mask_storeu_epi8(dy0 + i, m, y0);
        _mm512_mask_storeu_epi8(dy1 + i, m, y1);
    }
}

// Direct single-pass full-width GF32 forward R2 OOP: nx = sx ^ w*sy, ny = nx ^ sy (0 copies, alias-safe).
// Body takes the pre-broadcast twiddle so row loops broadcast it once.
CHEETAH_FORCE_INLINE void gfni_bfly_r2_fwd_oop_gf32_body(const PlaneSlab& dst,
                                                         size_t odx,
                                                         size_t ody,
                                                         const ConstPlaneSlab& src,
                                                         size_t osx,
                                                         size_t osy,
                                                         const Tw32Vec& v,
                                                         size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const size_t px = osx + i;
        const size_t py = osy + i;
        const size_t qx = odx + i;
        const size_t qy = ody + i;
        __m512i vx0 = _mm512_loadu_si512(src.p[0] + px);
        __m512i vx1 = _mm512_loadu_si512(src.p[1] + px);
        __m512i vx2 = _mm512_loadu_si512(src.p[2] + px);
        __m512i vx3 = _mm512_loadu_si512(src.p[3] + px);
        __m512i vy0 = _mm512_loadu_si512(src.p[0] + py);
        __m512i vy1 = _mm512_loadu_si512(src.p[1] + py);
        __m512i vy2 = _mm512_loadu_si512(src.p[2] + py);
        __m512i vy3 = _mm512_loadu_si512(src.p[3] + py);
        gf32_bfly_fwd_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_storeu_si512(dst.p[0] + qx, vx0);
        _mm512_storeu_si512(dst.p[1] + qx, vx1);
        _mm512_storeu_si512(dst.p[2] + qx, vx2);
        _mm512_storeu_si512(dst.p[3] + qx, vx3);
        _mm512_storeu_si512(dst.p[0] + qy, vy0);
        _mm512_storeu_si512(dst.p[1] + qy, vy1);
        _mm512_storeu_si512(dst.p[2] + qy, vy2);
        _mm512_storeu_si512(dst.p[3] + qy, vy3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const size_t px = osx + i;
        const size_t py = osy + i;
        const size_t qx = odx + i;
        const size_t qy = ody + i;
        __m512i vx0 = _mm512_maskz_loadu_epi8(m, src.p[0] + px);
        __m512i vx1 = _mm512_maskz_loadu_epi8(m, src.p[1] + px);
        __m512i vx2 = _mm512_maskz_loadu_epi8(m, src.p[2] + px);
        __m512i vx3 = _mm512_maskz_loadu_epi8(m, src.p[3] + px);
        __m512i vy0 = _mm512_maskz_loadu_epi8(m, src.p[0] + py);
        __m512i vy1 = _mm512_maskz_loadu_epi8(m, src.p[1] + py);
        __m512i vy2 = _mm512_maskz_loadu_epi8(m, src.p[2] + py);
        __m512i vy3 = _mm512_maskz_loadu_epi8(m, src.p[3] + py);
        gf32_bfly_fwd_kind_zmm<Tw32Kind::General>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
        _mm512_mask_storeu_epi8(dst.p[0] + qx, m, vx0);
        _mm512_mask_storeu_epi8(dst.p[1] + qx, m, vx1);
        _mm512_mask_storeu_epi8(dst.p[2] + qx, m, vx2);
        _mm512_mask_storeu_epi8(dst.p[3] + qx, m, vx3);
        _mm512_mask_storeu_epi8(dst.p[0] + qy, m, vy0);
        _mm512_mask_storeu_epi8(dst.p[1] + qy, m, vy1);
        _mm512_mask_storeu_epi8(dst.p[2] + qy, m, vy2);
        _mm512_mask_storeu_epi8(dst.p[3] + qy, m, vy3);
    }
}

CHEETAH_NOINLINE void gfni512_bfly_r2_fwd_oop_gf32_full(const PlaneSlab& dst,
                                                        size_t odx,
                                                        size_t ody,
                                                        const ConstPlaneSlab& src,
                                                        size_t osx,
                                                        size_t osy,
                                                        uint32_t w,
                                                        size_t nbytes) noexcept {
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(make_tw32_bytes(w));
    gfni_bfly_r2_fwd_oop_gf32_body(dst, odx, ody, src, osx, osy, v, nbytes);
}

// Single-block Tier32 top-stage R2 OOP over rows [0, half): packs and broadcasts w once.
CHEETAH_NOINLINE void gf32_top_r2_fwd_oop_rows(const PlaneSlab& dst,
                                               const ConstPlaneSlab& src,
                                               uint32_t half,
                                               uint32_t w,
                                               size_t sb,
                                               size_t len) noexcept {
    const Tw32Vec v = bcast_tw32_kind<Tw32Kind::General>(make_tw32_bytes(w));
    for (uint32_t j = 0u; j < half; ++j) {
        const size_t odx = static_cast<size_t>(j) * dst.row_stride + sb;
        const size_t ody = static_cast<size_t>(j + half) * dst.row_stride + sb;
        const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
        const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
        gfni_bfly_r2_fwd_oop_gf32_body(dst, odx, ody, src, osx, osy, v, len);
    }
}

void gfni512_bfly_r2_fwd_oop_gf32_slab(const PlaneSlab& dst,
                                       size_t odx,
                                       size_t ody,
                                       const ConstPlaneSlab& src,
                                       size_t osx,
                                       size_t osy,
                                       uint32_t w,
                                       size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            gfni512_bfly_r2_fwd_oop_gf8(dst.p[q] + odx, dst.p[q] + ody, src.p[q] + osx,
                                        src.p[q] + osy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni512_bfly_r2_fwd_oop_gf16(dst.p[0] + odx, dst.p[1] + odx, dst.p[0] + ody, dst.p[1] + ody,
                                     src.p[0] + osx, src.p[1] + osx, src.p[0] + osy, src.p[1] + osy,
                                     w16, nbytes);
        gfni512_bfly_r2_fwd_oop_gf16(dst.p[2] + odx, dst.p[3] + odx, dst.p[2] + ody, dst.p[3] + ody,
                                     src.p[2] + osx, src.p[3] + osx, src.p[2] + osy, src.p[3] + osy,
                                     w16, nbytes);
        return;
    }
    if (dst.p[0] + odx == src.p[0] + osx && dst.p[1] + odx == src.p[1] + osx &&
        dst.p[2] + odx == src.p[2] + osx && dst.p[3] + odx == src.p[3] + osx &&
        dst.p[0] + ody == src.p[0] + osy && dst.p[1] + ody == src.p[1] + osy &&
        dst.p[2] + ody == src.p[2] + osy && dst.p[3] + ody == src.p[3] + osy) {
        gfni512_bfly_r2_fwd_gf32_impl(dst.p[0] + odx, dst.p[1] + odx, dst.p[2] + odx,
                                      dst.p[3] + odx, dst.p[0] + ody, dst.p[1] + ody,
                                      dst.p[2] + ody, dst.p[3] + ody, w, nbytes);
        return;
    }
    gfni512_bfly_r2_fwd_oop_gf32_full(dst, odx, ody, src, osx, osy, w, nbytes);
}

// ============================================================================
// 3. Wide L1/L2-Tiled Dense / Cauchy MatMul (16-row GF8, 8-row GF16, 4-row GF32)
//    - Column-batched (`kSrcBatch = 32`) with transposed `mt[col][row]` stack tiles
//    - 2-column `vpternlogd` unrolling in GF8 (halves accumulator XOR latency!)
//    - Strictly <= 25 / 32 ZMMs live -> ZERO ZMM spills!
// ============================================================================

constexpr uint32_t kMatmulSrcBatch = 32u;

template <uint32_t NR>
CHEETAH_NOINLINE void gfni512_matmul_gf8_tile(uint8_t* const* dsts_tile,
                                              const uint8_t* const* srcs_batch,
                                              uint32_t jb,
                                              const uint8_t (&mt)[kMatmulSrcBatch][NR],
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accum) noexcept {
    constexpr size_t kTileBytes = 2048u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTileBytes, byte_end - sb);
        size_t off = 0u;
        for (; len - off >= 64u; off += 64u) {
            const size_t pos = sb + off;
            __m512i acc[NR];
            if (accum) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc[r] = _mm512_loadu_si512(dsts_tile[r] + pos);
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc[r] = z;
                }
            }
            uint32_t j = 0u;
            for (; j + 1u < jb; j += 2u) {
                const __m512i sv0 = _mm512_loadu_si512(srcs_batch[j] + pos);
                const __m512i sv1 = _mm512_loadu_si512(srcs_batch[j + 1u] + pos);
                const uint8_t* c0 = mt[j];
                const uint8_t* c1 = mt[j + 1u];
                AVX512_ASM_BARRIER("+r"(c0), "+r"(c1));
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m512i p0 = _mm512_gf2p8mul_epi8(sv0, zmm_bcast8(c0[r]));
                    const __m512i p1 = _mm512_gf2p8mul_epi8(sv1, zmm_bcast8(c1[r]));
                    acc[r] = zmm_xor3(acc[r], p0, p1);
                }
            }
            if (j < jb) {
                const __m512i sv0 = _mm512_loadu_si512(srcs_batch[j] + pos);
                const uint8_t* c0 = mt[j];
                AVX512_ASM_BARRIER("+r"(c0));
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc[r] = _mm512_xor_si512(acc[r], _mm512_gf2p8mul_epi8(sv0, zmm_bcast8(c0[r])));
                }
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                _mm512_storeu_si512(dsts_tile[r] + pos, acc[r]);
            }
        }
        const size_t rem = len - off;
        if (rem > 0u) {
            const size_t pos = sb + off;
            const __mmask64 m = tail_mask64(rem);
            __m512i acc[NR];
            if (accum) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc[r] = _mm512_maskz_loadu_epi8(m, dsts_tile[r] + pos);
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc[r] = z;
                }
            }
            uint32_t j = 0u;
            for (; j + 1u < jb; j += 2u) {
                const __m512i sv0 = _mm512_maskz_loadu_epi8(m, srcs_batch[j] + pos);
                const __m512i sv1 = _mm512_maskz_loadu_epi8(m, srcs_batch[j + 1u] + pos);
                const uint8_t* c0 = mt[j];
                const uint8_t* c1 = mt[j + 1u];
                AVX512_ASM_BARRIER("+r"(c0), "+r"(c1));
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m512i p0 = _mm512_gf2p8mul_epi8(sv0, zmm_bcast8(c0[r]));
                    const __m512i p1 = _mm512_gf2p8mul_epi8(sv1, zmm_bcast8(c1[r]));
                    acc[r] = zmm_xor3(acc[r], p0, p1);
                }
            }
            if (j < jb) {
                const __m512i sv0 = _mm512_maskz_loadu_epi8(m, srcs_batch[j] + pos);
                const uint8_t* c0 = mt[j];
                AVX512_ASM_BARRIER("+r"(c0));
                for (uint32_t r = 0u; r < NR; ++r) {
                    acc[r] = _mm512_xor_epi64(acc[r], _mm512_gf2p8mul_epi8(sv0, zmm_bcast8(c0[r])));
                }
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                _mm512_mask_storeu_epi8(dsts_tile[r] + pos, m, acc[r]);
            }
        }
        sb += len;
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
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(kMatmulSrcBatch, num_src - cb);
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
CHEETAH_NOINLINE void gfni512_matmul_gf16_tile(uint8_t* const (&d0)[NR],
                                               uint8_t* const (&d1)[NR],
                                               const uint8_t* const (&s0)[kMatmulSrcBatch],
                                               const uint8_t* const (&s1)[kMatmulSrcBatch],
                                               uint32_t jb,
                                               const Tw16Bytes (&mt)[kMatmulSrcBatch][NR],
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
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = _mm512_loadu_si512(d0[r] + pos);
                    a1[r] = _mm512_loadu_si512(d1[r] + pos);
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = z;
                    a1[r] = z;
                }
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_loadu_si512(s0[j] + pos);
                const __m512i v1 = _mm512_loadu_si512(s1[j] + pos);
                const __m512i vs = _mm512_xor_si512(v0, v1);
                const Tw16Bytes* cj = mt[j];
                for (uint32_t r = 0u; r < NR; ++r) {
                    const Tw16Bytes* cr = &cj[r];
                    AVX512_ASM_BARRIER("+r"(cr));
                    const __m512i p0 = _mm512_gf2p8mul_epi8(v0, zmm_bcast8(cr->k0));
                    a0[r] = zmm_xor3(a0[r], p0, _mm512_gf2p8mul_epi8(v1, zmm_bcast8(cr->k1)));
                    a1[r] = zmm_xor3(a1[r], p0, _mm512_gf2p8mul_epi8(vs, zmm_bcast8(cr->k2)));
                }
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                _mm512_storeu_si512(d0[r] + pos, a0[r]);
                _mm512_storeu_si512(d1[r] + pos, a1[r]);
            }
        }
        const size_t rem = len - off;
        if (rem > 0u) {
            const size_t pos = sb + off;
            const __mmask64 m = tail_mask64(rem);
            __m512i a0[NR];
            __m512i a1[NR];
            if (accum) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = _mm512_maskz_loadu_epi8(m, d0[r] + pos);
                    a1[r] = _mm512_maskz_loadu_epi8(m, d1[r] + pos);
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = z;
                    a1[r] = z;
                }
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_maskz_loadu_epi8(m, s0[j] + pos);
                const __m512i v1 = _mm512_maskz_loadu_epi8(m, s1[j] + pos);
                const __m512i vs = _mm512_xor_si512(v0, v1);
                const Tw16Bytes* cj = mt[j];
                for (uint32_t r = 0u; r < NR; ++r) {
                    const Tw16Bytes* cr = &cj[r];
                    AVX512_ASM_BARRIER("+r"(cr));
                    const __m512i p0 = _mm512_gf2p8mul_epi8(v0, zmm_bcast8(cr->k0));
                    a0[r] = zmm_xor3(a0[r], p0, _mm512_gf2p8mul_epi8(v1, zmm_bcast8(cr->k1)));
                    a1[r] = zmm_xor3(a1[r], p0, _mm512_gf2p8mul_epi8(vs, zmm_bcast8(cr->k2)));
                }
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                _mm512_mask_storeu_epi8(d0[r] + pos, m, a0[r]);
                _mm512_mask_storeu_epi8(d1[r] + pos, m, a1[r]);
            }
        }
        sb += len;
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
            gfni512_matmul_gf16_tile<4u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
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
            gfni512_matmul_gf16_tile<2u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
            r0 += 2u;
        }
        if (r0 < num_dst) {
            uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
            uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
            Tw16Bytes mt[kMatmulSrcBatch][1];
            const uint16_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
            for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = make_tw16_bytes(mrow[j]);
            gfni512_matmul_gf16_tile<1u>(d0, d1, s0, s1, jb, mt, byte_begin, byte_end, accum);
        }
        cb += jb;
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void gfni512_matmul_gf32_tile(uint8_t* const (&dp)[NR][4],
                                               const uint8_t* const (&sp)[kMatmulSrcBatch][4],
                                               uint32_t jb,
                                               const Tw32Bytes (&mt)[kMatmulSrcBatch][NR],
                                               size_t byte_begin,
                                               size_t byte_end,
                                               bool accum) noexcept {
    constexpr size_t kTileBytes = 1024u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kTileBytes, byte_end - sb);
        size_t off = 0u;
        for (; len - off >= 64u; off += 64u) {
            const size_t pos = sb + off;
            __m512i a0[NR];
            __m512i a1[NR];
            __m512i a2[NR];
            __m512i a3[NR];
            if (accum) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = _mm512_loadu_si512(dp[r][0] + pos);
                    a1[r] = _mm512_loadu_si512(dp[r][1] + pos);
                    a2[r] = _mm512_loadu_si512(dp[r][2] + pos);
                    a3[r] = _mm512_loadu_si512(dp[r][3] + pos);
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = z;
                    a1[r] = z;
                    a2[r] = z;
                    a3[r] = z;
                }
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_loadu_si512(sp[j][0] + pos);
                const __m512i v1 = _mm512_loadu_si512(sp[j][1] + pos);
                const __m512i v2 = _mm512_loadu_si512(sp[j][2] + pos);
                const __m512i v3 = _mm512_loadu_si512(sp[j][3] + pos);
                const __m512i v01 = _mm512_xor_si512(v0, v1);
                const __m512i v23 = _mm512_xor_si512(v2, v3);
                const __m512i u0 = _mm512_xor_si512(v0, v2);
                const __m512i u1 = _mm512_xor_si512(v1, v3);
                const __m512i u01 = _mm512_xor_si512(u0, u1);
                const Tw32Bytes* cj = mt[j];
                for (uint32_t r = 0u; r < NR; ++r) {
                    const uint8_t* tk = cj[r].k;
                    AVX512_ASM_BARRIER("+r"(tk));
                    {
                        const __m512i p0_0 = _mm512_gf2p8mul_epi8(v0, zmm_bcast8(tk[0]));
                        const __m512i p0_1 = _mm512_gf2p8mul_epi8(v1, zmm_bcast8(tk[1]));
                        a0[r] = zmm_xor3(a0[r], p0_0, p0_1);
                        a2[r] = zmm_xor3(a2[r], p0_0, p0_1);
                        const __m512i p0_2 = _mm512_gf2p8mul_epi8(v01, zmm_bcast8(tk[2]));
                        a1[r] = zmm_xor3(a1[r], p0_0, p0_2);
                        a3[r] = zmm_xor3(a3[r], p0_0, p0_2);
                    }
                    AVX512_ASM_BARRIER("+r"(tk));
                    {
                        const __m512i p1_0 = _mm512_gf2p8mul_epi8(v2, zmm_bcast8(tk[3]));
                        const __m512i p1_1 = _mm512_gf2p8mul_epi8(v3, zmm_bcast8(tk[4]));
                        a0[r] = zmm_xor3(a0[r], p1_0, p1_1);
                        const __m512i p1_2 = _mm512_gf2p8mul_epi8(v23, zmm_bcast8(tk[5]));
                        a1[r] = zmm_xor3(a1[r], p1_0, p1_2);
                    }
                    AVX512_ASM_BARRIER("+r"(tk));
                    {
                        const __m512i p2_0 = _mm512_gf2p8mul_epi8(u0, zmm_bcast8(tk[6]));
                        const __m512i p2_1 = _mm512_gf2p8mul_epi8(u1, zmm_bcast8(tk[7]));
                        a2[r] = zmm_xor3(a2[r], p2_0, p2_1);
                        const __m512i p2_2 = _mm512_gf2p8mul_epi8(u01, zmm_bcast8(tk[8]));
                        a3[r] = zmm_xor3(a3[r], p2_0, p2_2);
                    }
                }
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                _mm512_storeu_si512(dp[r][0] + pos, a0[r]);
                _mm512_storeu_si512(dp[r][1] + pos, a1[r]);
                _mm512_storeu_si512(dp[r][2] + pos, a2[r]);
                _mm512_storeu_si512(dp[r][3] + pos, a3[r]);
            }
        }
        const size_t rem = len - off;
        if (rem > 0u) {
            const size_t pos = sb + off;
            const __mmask64 m = tail_mask64(rem);
            __m512i a0[NR];
            __m512i a1[NR];
            __m512i a2[NR];
            __m512i a3[NR];
            if (accum) {
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = _mm512_maskz_loadu_epi8(m, dp[r][0] + pos);
                    a1[r] = _mm512_maskz_loadu_epi8(m, dp[r][1] + pos);
                    a2[r] = _mm512_maskz_loadu_epi8(m, dp[r][2] + pos);
                    a3[r] = _mm512_maskz_loadu_epi8(m, dp[r][3] + pos);
                }
            } else {
                const __m512i z = _mm512_setzero_si512();
                for (uint32_t r = 0u; r < NR; ++r) {
                    a0[r] = z;
                    a1[r] = z;
                    a2[r] = z;
                    a3[r] = z;
                }
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_maskz_loadu_epi8(m, sp[j][0] + pos);
                const __m512i v1 = _mm512_maskz_loadu_epi8(m, sp[j][1] + pos);
                const __m512i v2 = _mm512_maskz_loadu_epi8(m, sp[j][2] + pos);
                const __m512i v3 = _mm512_maskz_loadu_epi8(m, sp[j][3] + pos);
                const __m512i v01 = _mm512_xor_si512(v0, v1);
                const __m512i v23 = _mm512_xor_si512(v2, v3);
                const __m512i u0 = _mm512_xor_si512(v0, v2);
                const __m512i u1 = _mm512_xor_si512(v1, v3);
                const __m512i u01 = _mm512_xor_si512(u0, u1);
                const Tw32Bytes* cj = mt[j];
                for (uint32_t r = 0u; r < NR; ++r) {
                    const uint8_t* tk = cj[r].k;
                    AVX512_ASM_BARRIER("+r"(tk));
                    {
                        const __m512i p0_0 = _mm512_gf2p8mul_epi8(v0, zmm_bcast8(tk[0]));
                        const __m512i p0_1 = _mm512_gf2p8mul_epi8(v1, zmm_bcast8(tk[1]));
                        a0[r] = zmm_xor3(a0[r], p0_0, p0_1);
                        a2[r] = zmm_xor3(a2[r], p0_0, p0_1);
                        const __m512i p0_2 = _mm512_gf2p8mul_epi8(v01, zmm_bcast8(tk[2]));
                        a1[r] = zmm_xor3(a1[r], p0_0, p0_2);
                        a3[r] = zmm_xor3(a3[r], p0_0, p0_2);
                    }
                    AVX512_ASM_BARRIER("+r"(tk));
                    {
                        const __m512i p1_0 = _mm512_gf2p8mul_epi8(v2, zmm_bcast8(tk[3]));
                        const __m512i p1_1 = _mm512_gf2p8mul_epi8(v3, zmm_bcast8(tk[4]));
                        a0[r] = zmm_xor3(a0[r], p1_0, p1_1);
                        const __m512i p1_2 = _mm512_gf2p8mul_epi8(v23, zmm_bcast8(tk[5]));
                        a1[r] = zmm_xor3(a1[r], p1_0, p1_2);
                    }
                    AVX512_ASM_BARRIER("+r"(tk));
                    {
                        const __m512i p2_0 = _mm512_gf2p8mul_epi8(u0, zmm_bcast8(tk[6]));
                        const __m512i p2_1 = _mm512_gf2p8mul_epi8(u1, zmm_bcast8(tk[7]));
                        a2[r] = zmm_xor3(a2[r], p2_0, p2_1);
                        const __m512i p2_2 = _mm512_gf2p8mul_epi8(u01, zmm_bcast8(tk[8]));
                        a3[r] = zmm_xor3(a3[r], p2_0, p2_2);
                    }
                }
            }
            for (uint32_t r = 0u; r < NR; ++r) {
                _mm512_mask_storeu_epi8(dp[r][0] + pos, m, a0[r]);
                _mm512_mask_storeu_epi8(dp[r][1] + pos, m, a1[r]);
                _mm512_mask_storeu_epi8(dp[r][2] + pos, m, a2[r]);
                _mm512_mask_storeu_epi8(dp[r][3] + pos, m, a3[r]);
            }
        }
        sb += len;
    }
}

void gfni512_matmul_gf32(PlaneRows dsts,
                         uint32_t num_dst,
                         ConstPlaneRows srcs,
                         uint32_t num_src,
                         const uint32_t* mat_row_major,
                         size_t byte_begin,
                         size_t byte_end,
                         bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
    if (num_src == 0u) {
        if (!accumulate) {
            const size_t nbytes = byte_end - byte_begin;
            for (uint32_t r = 0u; r < num_dst; ++r) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memset(pr_mut(dsts, q, r) + byte_begin, 0, nbytes);
                }
            }
        }
        return;
    }
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(kMatmulSrcBatch, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        const uint8_t* sp[kMatmulSrcBatch][4];
        for (uint32_t j = 0u; j < jb; ++j) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                sp[j][q] = pr_const(srcs, q, cb + j);
            }
        }
        uint32_t r0 = 0u;
        for (; num_dst - r0 >= 4u; r0 += 4u) {
            uint8_t* dp[4][4];
            Tw32Bytes mt[kMatmulSrcBatch][4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                for (uint32_t q = 0u; q < 4u; ++q) dp[r][q] = pr_mut(dsts, q, r0 + r);
                const uint32_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw32_bytes(mrow[j]);
            }
            gfni512_matmul_gf32_tile<4u>(dp, sp, jb, mt, byte_begin, byte_end, accum);
        }
        if (num_dst - r0 >= 2u) {
            uint8_t* dp[2][4];
            Tw32Bytes mt[kMatmulSrcBatch][2];
            for (uint32_t r = 0u; r < 2u; ++r) {
                for (uint32_t q = 0u; q < 4u; ++q) dp[r][q] = pr_mut(dsts, q, r0 + r);
                const uint32_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw32_bytes(mrow[j]);
            }
            gfni512_matmul_gf32_tile<2u>(dp, sp, jb, mt, byte_begin, byte_end, accum);
            r0 += 2u;
        }
        if (r0 < num_dst) {
            uint8_t* dp[1][4];
            Tw32Bytes mt[kMatmulSrcBatch][1];
            for (uint32_t q = 0u; q < 4u; ++q) dp[0][q] = pr_mut(dsts, q, r0);
            const uint32_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
            for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = make_tw32_bytes(mrow[j]);
            gfni512_matmul_gf32_tile<1u>(dp, sp, jb, mt, byte_begin, byte_end, accum);
        }
        cb += jb;
    }
}

// ============================================================================
// 4. Fused Radix-8 GF(2^8), Fused Radix-4 PhiLCH16, Double-Collapsed PhiLCH32
// ============================================================================

// --- 4a. GF(2^8) Fused Radix-8 (clean 1x 64B/iter, all 7 twiddles hoisted, 5 GPRs, 15/32 ZMMs) ---
template <bool ZTop>
CHEETAH_NOINLINE void gf8_r8_fwd_group(uint8_t* CHEETAH_RESTRICT base,
                                       size_t stride,
                                       uint32_t count,
                                       size_t row_stride,
                                       uint8_t w2,
                                       uint8_t w10,
                                       uint8_t w11,
                                       uint8_t w00,
                                       uint8_t w01,
                                       uint8_t w02,
                                       uint8_t w03,
                                       size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const size_t s4 = 4u * stride;
    const __m512i vw2 = zmm_bcast8(w2);
    const __m512i vw10 = zmm_bcast8(w10);
    const __m512i vw11 = zmm_bcast8(w11);
    const __m512i vw00 = zmm_bcast8(w00);
    const __m512i vw01 = zmm_bcast8(w01);
    const __m512i vw02 = zmm_bcast8(w02);
    const __m512i vw03 = zmm_bcast8(w03);

    auto do_1x = [&](__m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
                     __m512i& a4, __m512i& a5, __m512i& a6, __m512i& a7) noexcept {
        if constexpr (ZTop) {
            a4 = _mm512_xor_si512(a4, a0);
            a5 = _mm512_xor_si512(a5, a1);
            a6 = _mm512_xor_si512(a6, a2);
            a7 = _mm512_xor_si512(a7, a3);
        } else {
            gf8_bfly_fwd_zmm(a0, a4, vw2);
            gf8_bfly_fwd_zmm(a1, a5, vw2);
            gf8_bfly_fwd_zmm(a2, a6, vw2);
            gf8_bfly_fwd_zmm(a3, a7, vw2);
        }
        gf8_bfly_fwd_zmm(a0, a2, vw10);
        gf8_bfly_fwd_zmm(a1, a3, vw10);
        gf8_bfly_fwd_zmm(a4, a6, vw11);
        gf8_bfly_fwd_zmm(a5, a7, vw11);
        gf8_bfly_fwd_zmm(a0, a1, vw00);
        gf8_bfly_fwd_zmm(a2, a3, vw01);
        gf8_bfly_fwd_zmm(a4, a5, vw02);
        gf8_bfly_fwd_zmm(a6, a7, vw03);
    };

    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* p0 = base + static_cast<size_t>(j) * row_stride;
        uint8_t* p4 = p0 + s4;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i a0 = _mm512_loadu_si512(p0);
            __m512i a1 = _mm512_loadu_si512(p0 + s1);
            __m512i a2 = _mm512_loadu_si512(p0 + s2);
            __m512i a3 = _mm512_loadu_si512(p0 + s3);
            __m512i a4 = _mm512_loadu_si512(p4);
            __m512i a5 = _mm512_loadu_si512(p4 + s1);
            __m512i a6 = _mm512_loadu_si512(p4 + s2);
            __m512i a7 = _mm512_loadu_si512(p4 + s3);
            AVX512_ASM_BARRIER("+r"(p0), "+r"(p4));
            do_1x(a0, a1, a2, a3, a4, a5, a6, a7);
            _mm512_storeu_si512(p0, a0);
            _mm512_storeu_si512(p0 + s1, a1);
            _mm512_storeu_si512(p0 + s2, a2);
            _mm512_storeu_si512(p0 + s3, a3);
            _mm512_storeu_si512(p4, a4);
            _mm512_storeu_si512(p4 + s1, a5);
            _mm512_storeu_si512(p4 + s2, a6);
            _mm512_storeu_si512(p4 + s3, a7);
            p0 += 64u;
            p4 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i a0 = _mm512_maskz_loadu_epi8(m, p0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, p0 + s1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, p0 + s2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, p0 + s3);
            __m512i a4 = _mm512_maskz_loadu_epi8(m, p4);
            __m512i a5 = _mm512_maskz_loadu_epi8(m, p4 + s1);
            __m512i a6 = _mm512_maskz_loadu_epi8(m, p4 + s2);
            __m512i a7 = _mm512_maskz_loadu_epi8(m, p4 + s3);
            do_1x(a0, a1, a2, a3, a4, a5, a6, a7);
            _mm512_mask_storeu_epi8(p0, m, a0);
            _mm512_mask_storeu_epi8(p0 + s1, m, a1);
            _mm512_mask_storeu_epi8(p0 + s2, m, a2);
            _mm512_mask_storeu_epi8(p0 + s3, m, a3);
            _mm512_mask_storeu_epi8(p4, m, a4);
            _mm512_mask_storeu_epi8(p4 + s1, m, a5);
            _mm512_mask_storeu_epi8(p4 + s2, m, a6);
            _mm512_mask_storeu_epi8(p4 + s3, m, a7);
        }
    }
}

template <bool ZTop>
CHEETAH_NOINLINE void gf8_r8_inv_group(uint8_t* CHEETAH_RESTRICT base,
                                       size_t stride,
                                       uint32_t count,
                                       size_t row_stride,
                                       uint8_t w2,
                                       uint8_t w10,
                                       uint8_t w11,
                                       uint8_t w00,
                                       uint8_t w01,
                                       uint8_t w02,
                                       uint8_t w03,
                                       size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const size_t s4 = 4u * stride;
    const __m512i vw2 = zmm_bcast8(w2);
    const __m512i vw10 = zmm_bcast8(w10);
    const __m512i vw11 = zmm_bcast8(w11);
    const __m512i vw00 = zmm_bcast8(w00);
    const __m512i vw01 = zmm_bcast8(w01);
    const __m512i vw02 = zmm_bcast8(w02);
    const __m512i vw03 = zmm_bcast8(w03);

    auto do_1x = [&](__m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
                     __m512i& a4, __m512i& a5, __m512i& a6, __m512i& a7) noexcept {
        gf8_bfly_inv_zmm(a0, a1, vw00);
        gf8_bfly_inv_zmm(a2, a3, vw01);
        gf8_bfly_inv_zmm(a4, a5, vw02);
        gf8_bfly_inv_zmm(a6, a7, vw03);
        gf8_bfly_inv_zmm(a0, a2, vw10);
        gf8_bfly_inv_zmm(a1, a3, vw10);
        gf8_bfly_inv_zmm(a4, a6, vw11);
        gf8_bfly_inv_zmm(a5, a7, vw11);
        if constexpr (ZTop) {
            a4 = _mm512_xor_si512(a4, a0);
            a5 = _mm512_xor_si512(a5, a1);
            a6 = _mm512_xor_si512(a6, a2);
            a7 = _mm512_xor_si512(a7, a3);
        } else {
            gf8_bfly_inv_zmm(a0, a4, vw2);
            gf8_bfly_inv_zmm(a1, a5, vw2);
            gf8_bfly_inv_zmm(a2, a6, vw2);
            gf8_bfly_inv_zmm(a3, a7, vw2);
        }
    };

    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* p0 = base + static_cast<size_t>(j) * row_stride;
        uint8_t* p4 = p0 + s4;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i a0 = _mm512_loadu_si512(p0);
            __m512i a1 = _mm512_loadu_si512(p0 + s1);
            __m512i a2 = _mm512_loadu_si512(p0 + s2);
            __m512i a3 = _mm512_loadu_si512(p0 + s3);
            __m512i a4 = _mm512_loadu_si512(p4);
            __m512i a5 = _mm512_loadu_si512(p4 + s1);
            __m512i a6 = _mm512_loadu_si512(p4 + s2);
            __m512i a7 = _mm512_loadu_si512(p4 + s3);
            AVX512_ASM_BARRIER("+r"(p0), "+r"(p4));
            do_1x(a0, a1, a2, a3, a4, a5, a6, a7);
            _mm512_storeu_si512(p0, a0);
            _mm512_storeu_si512(p0 + s1, a1);
            _mm512_storeu_si512(p0 + s2, a2);
            _mm512_storeu_si512(p0 + s3, a3);
            _mm512_storeu_si512(p4, a4);
            _mm512_storeu_si512(p4 + s1, a5);
            _mm512_storeu_si512(p4 + s2, a6);
            _mm512_storeu_si512(p4 + s3, a7);
            p0 += 64u;
            p4 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i a0 = _mm512_maskz_loadu_epi8(m, p0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, p0 + s1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, p0 + s2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, p0 + s3);
            __m512i a4 = _mm512_maskz_loadu_epi8(m, p4);
            __m512i a5 = _mm512_maskz_loadu_epi8(m, p4 + s1);
            __m512i a6 = _mm512_maskz_loadu_epi8(m, p4 + s2);
            __m512i a7 = _mm512_maskz_loadu_epi8(m, p4 + s3);
            do_1x(a0, a1, a2, a3, a4, a5, a6, a7);
            _mm512_mask_storeu_epi8(p0, m, a0);
            _mm512_mask_storeu_epi8(p0 + s1, m, a1);
            _mm512_mask_storeu_epi8(p0 + s2, m, a2);
            _mm512_mask_storeu_epi8(p0 + s3, m, a3);
            _mm512_mask_storeu_epi8(p4, m, a4);
            _mm512_mask_storeu_epi8(p4 + s1, m, a5);
            _mm512_mask_storeu_epi8(p4 + s2, m, a6);
            _mm512_mask_storeu_epi8(p4 + s3, m, a7);
        }
    }
}

template <bool ZTop>
CHEETAH_NOINLINE void gf8_r4_fwd_group(uint8_t* CHEETAH_RESTRICT base,
                                       size_t stride,
                                       uint32_t count,
                                       size_t row_stride,
                                       uint8_t w1,
                                       uint8_t w00,
                                       uint8_t w01,
                                       size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const __m512i vw1 = zmm_bcast8(w1);
    const __m512i vw00 = zmm_bcast8(w00);
    const __m512i vw01 = zmm_bcast8(w01);
    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* p0 = base + static_cast<size_t>(j) * row_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i a0 = _mm512_loadu_si512(p0);
            __m512i a1 = _mm512_loadu_si512(p0 + s1);
            __m512i a2 = _mm512_loadu_si512(p0 + s2);
            __m512i a3 = _mm512_loadu_si512(p0 + s3);
            AVX512_ASM_BARRIER("+r"(p0));
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_fwd_zmm(a0, a2, vw1);
                gf8_bfly_fwd_zmm(a1, a3, vw1);
            }
            gf8_bfly_fwd_zmm(a0, a1, vw00);
            gf8_bfly_fwd_zmm(a2, a3, vw01);
            _mm512_storeu_si512(p0, a0);
            _mm512_storeu_si512(p0 + s1, a1);
            _mm512_storeu_si512(p0 + s2, a2);
            _mm512_storeu_si512(p0 + s3, a3);
            p0 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i a0 = _mm512_maskz_loadu_epi8(m, p0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, p0 + s1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, p0 + s2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, p0 + s3);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_fwd_zmm(a0, a2, vw1);
                gf8_bfly_fwd_zmm(a1, a3, vw1);
            }
            gf8_bfly_fwd_zmm(a0, a1, vw00);
            gf8_bfly_fwd_zmm(a2, a3, vw01);
            _mm512_mask_storeu_epi8(p0, m, a0);
            _mm512_mask_storeu_epi8(p0 + s1, m, a1);
            _mm512_mask_storeu_epi8(p0 + s2, m, a2);
            _mm512_mask_storeu_epi8(p0 + s3, m, a3);
        }
    }
}

template <bool ZTop>
CHEETAH_NOINLINE void gf8_r4_inv_group(uint8_t* CHEETAH_RESTRICT base,
                                       size_t stride,
                                       uint32_t count,
                                       size_t row_stride,
                                       uint8_t w1,
                                       uint8_t w00,
                                       uint8_t w01,
                                       size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const __m512i vw1 = zmm_bcast8(w1);
    const __m512i vw00 = zmm_bcast8(w00);
    const __m512i vw01 = zmm_bcast8(w01);
    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* p0 = base + static_cast<size_t>(j) * row_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i a0 = _mm512_loadu_si512(p0);
            __m512i a1 = _mm512_loadu_si512(p0 + s1);
            __m512i a2 = _mm512_loadu_si512(p0 + s2);
            __m512i a3 = _mm512_loadu_si512(p0 + s3);
            AVX512_ASM_BARRIER("+r"(p0));
            gf8_bfly_inv_zmm(a0, a1, vw00);
            gf8_bfly_inv_zmm(a2, a3, vw01);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_inv_zmm(a0, a2, vw1);
                gf8_bfly_inv_zmm(a1, a3, vw1);
            }
            _mm512_storeu_si512(p0, a0);
            _mm512_storeu_si512(p0 + s1, a1);
            _mm512_storeu_si512(p0 + s2, a2);
            _mm512_storeu_si512(p0 + s3, a3);
            p0 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i a0 = _mm512_maskz_loadu_epi8(m, p0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, p0 + s1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, p0 + s2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, p0 + s3);
            gf8_bfly_inv_zmm(a0, a1, vw00);
            gf8_bfly_inv_zmm(a2, a3, vw01);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_inv_zmm(a0, a2, vw1);
                gf8_bfly_inv_zmm(a1, a3, vw1);
            }
            _mm512_mask_storeu_epi8(p0, m, a0);
            _mm512_mask_storeu_epi8(p0 + s1, m, a1);
            _mm512_mask_storeu_epi8(p0 + s2, m, a2);
            _mm512_mask_storeu_epi8(p0 + s3, m, a3);
        }
    }
}

void gf8_stages_fwd_slab(uint8_t* p0,
                         size_t row_stride,
                         uint32_t num_rows,
                         uint32_t st_lo,
                         uint32_t st_hi,
                         uint32_t shift32,
                         size_t sb,
                         size_t len) noexcept {
    int32_t cur = static_cast<int32_t>(st_hi);
    const int32_t lo = static_cast<int32_t>(st_lo);
    while (cur >= lo) {
        if (cur - lo >= 2 && cur - lo != 3) {
            const uint32_t s2 = static_cast<uint32_t>(cur);
            const uint32_t s1 = s2 - 1u;
            const uint32_t s0 = s2 - 2u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 3u;
            const size_t stride = static_cast<size_t>(step) * row_stride;
            const uint8_t d1_s2 = static_cast<uint8_t>(kLocalTower.s_basis[s1][s2]);
            const uint8_t d0_s1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]);
            const uint8_t d0_s2 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s2]);
            const uint8_t td1_0 = static_cast<uint8_t>(kLocalTower.tw_diff[s1][0]);
            const uint8_t td0_1 = static_cast<uint8_t>(kLocalTower.tw_diff[s0][1]);
            uint8_t w2 = static_cast<uint8_t>(eval_s_32(s2, shift32));
            uint8_t w10 = static_cast<uint8_t>(eval_s_32(s1, shift32));
            uint8_t w00 = static_cast<uint8_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint8_t w11 = static_cast<uint8_t>(w10 ^ d1_s2);
                const uint8_t w01 = static_cast<uint8_t>(w00 ^ d0_s1);
                const uint8_t w02 = static_cast<uint8_t>(w00 ^ d0_s2);
                const uint8_t w03 = static_cast<uint8_t>(w01 ^ d0_s2);
                if (w2 == 0u) {
                    gf8_r8_fwd_group<true>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                           step, row_stride, w2, w10, w11, w00, w01, w02, w03, len);
                } else {
                    gf8_r8_fwd_group<false>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                            step, row_stride, w2, w10, w11, w00, w01, w02, w03, len);
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w2 = static_cast<uint8_t>(w2 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s2][c]));
                    w10 = static_cast<uint8_t>(
                        w10 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s1][c + 1u]) ^ td1_0);
                    w00 = static_cast<uint8_t>(
                        w00 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s0][c + 2u]) ^ td0_1);
                }
            }
            cur -= 3;
        } else if (cur - lo >= 1) {
            const uint32_t s1 = static_cast<uint32_t>(cur);
            const uint32_t s0 = s1 - 1u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 2u;
            const size_t stride = static_cast<size_t>(step) * row_stride;
            const uint8_t d0_s1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]);
            const uint8_t td0_0 = static_cast<uint8_t>(kLocalTower.tw_diff[s0][0]);
            uint8_t w1 = static_cast<uint8_t>(eval_s_32(s1, shift32));
            uint8_t w00 = static_cast<uint8_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint8_t w01 = static_cast<uint8_t>(w00 ^ d0_s1);
                if (w1 == 0u) {
                    gf8_r4_fwd_group<true>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                           step, row_stride, w1, w00, w01, len);
                } else {
                    gf8_r4_fwd_group<false>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                            step, row_stride, w1, w00, w01, len);
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w1 = static_cast<uint8_t>(w1 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s1][c]));
                    w00 = static_cast<uint8_t>(
                        w00 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s0][c + 1u]) ^ td0_0);
                }
            }
            cur -= 2;
        } else {
            const uint32_t s0 = static_cast<uint32_t>(cur);
            const uint32_t half = uint32_t{1u} << s0;
            const uint32_t blk_step = half << 1u;
            uint8_t w = static_cast<uint8_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                for (uint32_t j = 0u; j < half; ++j) {
                    gfni512_bfly_r2_fwd_gf8(
                        p0 + static_cast<size_t>(blk + j) * row_stride + sb,
                        p0 + static_cast<size_t>(blk + j + half) * row_stride + sb, w, len);
                }
                if (blk + blk_step < num_rows) {
                    w = static_cast<uint8_t>(
                        w ^ static_cast<uint8_t>(kLocalTower.tw_diff[s0][ctz32_local(g + 1u)]));
                }
            }
            cur -= 1;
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
    uint32_t cur = st_lo;
    while (cur <= st_hi) {
        if (st_hi - cur >= 2u && st_hi - cur != 3u) {
            const uint32_t s0 = cur;
            const uint32_t s1 = cur + 1u;
            const uint32_t s2 = cur + 2u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 3u;
            const size_t stride = static_cast<size_t>(step) * row_stride;
            const uint8_t d1_s2 = static_cast<uint8_t>(kLocalTower.s_basis[s1][s2]);
            const uint8_t d0_s1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]);
            const uint8_t d0_s2 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s2]);
            const uint8_t td1_0 = static_cast<uint8_t>(kLocalTower.tw_diff[s1][0]);
            const uint8_t td0_1 = static_cast<uint8_t>(kLocalTower.tw_diff[s0][1]);
            uint8_t w2 = static_cast<uint8_t>(eval_s_32(s2, shift32));
            uint8_t w10 = static_cast<uint8_t>(eval_s_32(s1, shift32));
            uint8_t w00 = static_cast<uint8_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint8_t w11 = static_cast<uint8_t>(w10 ^ d1_s2);
                const uint8_t w01 = static_cast<uint8_t>(w00 ^ d0_s1);
                const uint8_t w02 = static_cast<uint8_t>(w00 ^ d0_s2);
                const uint8_t w03 = static_cast<uint8_t>(w01 ^ d0_s2);
                if (w2 == 0u) {
                    gf8_r8_inv_group<true>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                           step, row_stride, w2, w10, w11, w00, w01, w02, w03, len);
                } else {
                    gf8_r8_inv_group<false>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                            step, row_stride, w2, w10, w11, w00, w01, w02, w03, len);
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w2 = static_cast<uint8_t>(w2 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s2][c]));
                    w10 = static_cast<uint8_t>(
                        w10 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s1][c + 1u]) ^ td1_0);
                    w00 = static_cast<uint8_t>(
                        w00 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s0][c + 2u]) ^ td0_1);
                }
            }
            cur += 3u;
        } else if (st_hi - cur >= 1u) {
            const uint32_t s0 = cur;
            const uint32_t s1 = cur + 1u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 2u;
            const size_t stride = static_cast<size_t>(step) * row_stride;
            const uint8_t d0_s1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]);
            const uint8_t td0_0 = static_cast<uint8_t>(kLocalTower.tw_diff[s0][0]);
            uint8_t w1 = static_cast<uint8_t>(eval_s_32(s1, shift32));
            uint8_t w00 = static_cast<uint8_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint8_t w01 = static_cast<uint8_t>(w00 ^ d0_s1);
                if (w1 == 0u) {
                    gf8_r4_inv_group<true>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                           step, row_stride, w1, w00, w01, len);
                } else {
                    gf8_r4_inv_group<false>(p0 + static_cast<size_t>(blk) * row_stride + sb, stride,
                                            step, row_stride, w1, w00, w01, len);
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w1 = static_cast<uint8_t>(w1 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s1][c]));
                    w00 = static_cast<uint8_t>(
                        w00 ^ static_cast<uint8_t>(kLocalTower.tw_diff[s0][c + 1u]) ^ td0_0);
                }
            }
            cur += 2u;
        } else {
            const uint32_t s0 = cur;
            const uint32_t half = uint32_t{1u} << s0;
            const uint32_t blk_step = half << 1u;
            uint8_t w = static_cast<uint8_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                for (uint32_t j = 0u; j < half; ++j) {
                    gfni512_bfly_r2_inv_gf8(
                        p0 + static_cast<size_t>(blk + j) * row_stride + sb,
                        p0 + static_cast<size_t>(blk + j + half) * row_stride + sb, w, len);
                }
                if (blk + blk_step < num_rows) {
                    w = static_cast<uint8_t>(
                        w ^ static_cast<uint8_t>(kLocalTower.tw_diff[s0][ctz32_local(g + 1u)]));
                }
            }
            cur += 1u;
        }
    }
}

// --- 4b. PhiLCH16 Fused Radix-4 (ALL 9 Karatsuba twiddles hoisted, 5 GPRs, 20/32 ZMMs, 0 spills!) ---
template <bool ZHi, bool SubHi>
CHEETAH_NOINLINE void gf16_r4_fwd_group(uint8_t* CHEETAH_RESTRICT p0_base,
                                        uint8_t* CHEETAH_RESTRICT p1_base,
                                        size_t stride,
                                        uint32_t count,
                                        size_t row_stride,
                                        const Tw16Bytes tw[3],
                                        size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const __m512i v1_k0 = zmm_bcast8(tw[0].k0);
    const __m512i v1_k1 = zmm_bcast8(tw[0].k1);
    const __m512i v1_k2 = zmm_bcast8(tw[0].k2);
    const __m512i v00_k0 = zmm_bcast8(tw[1].k0);
    const __m512i v00_k1 = zmm_bcast8(tw[1].k1);
    const __m512i v00_k2 = zmm_bcast8(tw[1].k2);
    const __m512i v01_k0 = zmm_bcast8(tw[2].k0);
    const __m512i v01_k1 = zmm_bcast8(tw[2].k1);
    const __m512i v01_k2 = zmm_bcast8(tw[2].k2);

    auto do_vec = [&](__m512i& r0_0, __m512i& r0_1, __m512i& r1_0, __m512i& r1_1,
                      __m512i& r2_0, __m512i& r2_1, __m512i& r3_0, __m512i& r3_1) noexcept {
        if constexpr (ZHi) {
            r2_0 = _mm512_xor_si512(r0_0, r2_0);
            r2_1 = _mm512_xor_si512(r0_1, r2_1);
            r3_0 = _mm512_xor_si512(r1_0, r3_0);
            r3_1 = _mm512_xor_si512(r1_1, r3_1);
        } else if constexpr (SubHi) {
            gf8_bfly_fwd_zmm(r0_0, r2_0, v1_k0);
            gf8_bfly_fwd_zmm(r0_1, r2_1, v1_k0);
            gf8_bfly_fwd_zmm(r1_0, r3_0, v1_k0);
            gf8_bfly_fwd_zmm(r1_1, r3_1, v1_k0);
        } else {
            gf16_bfly_fwd_zmm(r0_0, r0_1, r2_0, r2_1, v1_k0, v1_k1, v1_k2);
            gf16_bfly_fwd_zmm(r1_0, r1_1, r3_0, r3_1, v1_k0, v1_k1, v1_k2);
        }
        gf16_bfly_fwd_zmm(r0_0, r0_1, r1_0, r1_1, v00_k0, v00_k1, v00_k2);
        gf16_bfly_fwd_zmm(r2_0, r2_1, r3_0, r3_1, v01_k0, v01_k1, v01_k2);
    };

    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* a0 = p0_base + static_cast<size_t>(j) * row_stride;
        uint8_t* b0 = p1_base + static_cast<size_t>(j) * row_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i r0_0 = _mm512_loadu_si512(a0);
            __m512i r0_1 = _mm512_loadu_si512(b0);
            __m512i r1_0 = _mm512_loadu_si512(a0 + s1);
            __m512i r1_1 = _mm512_loadu_si512(b0 + s1);
            __m512i r2_0 = _mm512_loadu_si512(a0 + s2);
            __m512i r2_1 = _mm512_loadu_si512(b0 + s2);
            __m512i r3_0 = _mm512_loadu_si512(a0 + s3);
            __m512i r3_1 = _mm512_loadu_si512(b0 + s3);
            AVX512_ASM_BARRIER("+r"(a0), "+r"(b0));
            do_vec(r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1);
            _mm512_storeu_si512(a0, r0_0);
            _mm512_storeu_si512(b0, r0_1);
            _mm512_storeu_si512(a0 + s1, r1_0);
            _mm512_storeu_si512(b0 + s1, r1_1);
            _mm512_storeu_si512(a0 + s2, r2_0);
            _mm512_storeu_si512(b0 + s2, r2_1);
            _mm512_storeu_si512(a0 + s3, r3_0);
            _mm512_storeu_si512(b0 + s3, r3_1);
            a0 += 64u;
            b0 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, a0);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, b0);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, a0 + s1);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, b0 + s1);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, a0 + s2);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, b0 + s2);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(m, a0 + s3);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(m, b0 + s3);
            do_vec(r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1);
            _mm512_mask_storeu_epi8(a0, m, r0_0);
            _mm512_mask_storeu_epi8(b0, m, r0_1);
            _mm512_mask_storeu_epi8(a0 + s1, m, r1_0);
            _mm512_mask_storeu_epi8(b0 + s1, m, r1_1);
            _mm512_mask_storeu_epi8(a0 + s2, m, r2_0);
            _mm512_mask_storeu_epi8(b0 + s2, m, r2_1);
            _mm512_mask_storeu_epi8(a0 + s3, m, r3_0);
            _mm512_mask_storeu_epi8(b0 + s3, m, r3_1);
        }
    }
}

template <bool ZHi, bool SubHi>
CHEETAH_NOINLINE void gf16_r4_inv_group(uint8_t* CHEETAH_RESTRICT p0_base,
                                        uint8_t* CHEETAH_RESTRICT p1_base,
                                        size_t stride,
                                        uint32_t count,
                                        size_t row_stride,
                                        const Tw16Bytes tw[3],
                                        size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const __m512i v1_k0 = zmm_bcast8(tw[0].k0);
    const __m512i v1_k1 = zmm_bcast8(tw[0].k1);
    const __m512i v1_k2 = zmm_bcast8(tw[0].k2);
    const __m512i v00_k0 = zmm_bcast8(tw[1].k0);
    const __m512i v00_k1 = zmm_bcast8(tw[1].k1);
    const __m512i v00_k2 = zmm_bcast8(tw[1].k2);
    const __m512i v01_k0 = zmm_bcast8(tw[2].k0);
    const __m512i v01_k1 = zmm_bcast8(tw[2].k1);
    const __m512i v01_k2 = zmm_bcast8(tw[2].k2);

    auto do_vec = [&](__m512i& r0_0, __m512i& r0_1, __m512i& r1_0, __m512i& r1_1,
                      __m512i& r2_0, __m512i& r2_1, __m512i& r3_0, __m512i& r3_1) noexcept {
        gf16_bfly_inv_zmm(r0_0, r0_1, r1_0, r1_1, v00_k0, v00_k1, v00_k2);
        gf16_bfly_inv_zmm(r2_0, r2_1, r3_0, r3_1, v01_k0, v01_k1, v01_k2);
        if constexpr (ZHi) {
            r2_0 = _mm512_xor_si512(r0_0, r2_0);
            r2_1 = _mm512_xor_si512(r0_1, r2_1);
            r3_0 = _mm512_xor_si512(r1_0, r3_0);
            r3_1 = _mm512_xor_si512(r1_1, r3_1);
        } else if constexpr (SubHi) {
            gf8_bfly_inv_zmm(r0_0, r2_0, v1_k0);
            gf8_bfly_inv_zmm(r0_1, r2_1, v1_k0);
            gf8_bfly_inv_zmm(r1_0, r3_0, v1_k0);
            gf8_bfly_inv_zmm(r1_1, r3_1, v1_k0);
        } else {
            gf16_bfly_inv_zmm(r0_0, r0_1, r2_0, r2_1, v1_k0, v1_k1, v1_k2);
            gf16_bfly_inv_zmm(r1_0, r1_1, r3_0, r3_1, v1_k0, v1_k1, v1_k2);
        }
    };

    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* a0 = p0_base + static_cast<size_t>(j) * row_stride;
        uint8_t* b0 = p1_base + static_cast<size_t>(j) * row_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i r0_0 = _mm512_loadu_si512(a0);
            __m512i r0_1 = _mm512_loadu_si512(b0);
            __m512i r1_0 = _mm512_loadu_si512(a0 + s1);
            __m512i r1_1 = _mm512_loadu_si512(b0 + s1);
            __m512i r2_0 = _mm512_loadu_si512(a0 + s2);
            __m512i r2_1 = _mm512_loadu_si512(b0 + s2);
            __m512i r3_0 = _mm512_loadu_si512(a0 + s3);
            __m512i r3_1 = _mm512_loadu_si512(b0 + s3);
            AVX512_ASM_BARRIER("+r"(a0), "+r"(b0));
            do_vec(r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1);
            _mm512_storeu_si512(a0, r0_0);
            _mm512_storeu_si512(b0, r0_1);
            _mm512_storeu_si512(a0 + s1, r1_0);
            _mm512_storeu_si512(b0 + s1, r1_1);
            _mm512_storeu_si512(a0 + s2, r2_0);
            _mm512_storeu_si512(b0 + s2, r2_1);
            _mm512_storeu_si512(a0 + s3, r3_0);
            _mm512_storeu_si512(b0 + s3, r3_1);
            a0 += 64u;
            b0 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, a0);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, b0);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, a0 + s1);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, b0 + s1);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, a0 + s2);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, b0 + s2);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(m, a0 + s3);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(m, b0 + s3);
            do_vec(r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1);
            _mm512_mask_storeu_epi8(a0, m, r0_0);
            _mm512_mask_storeu_epi8(b0, m, r0_1);
            _mm512_mask_storeu_epi8(a0 + s1, m, r1_0);
            _mm512_mask_storeu_epi8(b0 + s1, m, r1_1);
            _mm512_mask_storeu_epi8(a0 + s2, m, r2_0);
            _mm512_mask_storeu_epi8(b0 + s2, m, r2_1);
            _mm512_mask_storeu_epi8(a0 + s3, m, r3_0);
            _mm512_mask_storeu_epi8(b0 + s3, m, r3_1);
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
    int32_t cur = static_cast<int32_t>(st_hi);
    const int32_t lo = static_cast<int32_t>(st_lo);
    while (cur >= lo) {
        if (cur - lo >= 1) {
            const uint32_t s1 = static_cast<uint32_t>(cur);
            const uint32_t s0 = s1 - 1u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 2u;
            const size_t stride = static_cast<size_t>(step) * row_stride;
            const uint16_t d0_s1 = static_cast<uint16_t>(kLocalTower.s_basis[s0][s1]);
            const uint16_t td0_0 = static_cast<uint16_t>(kLocalTower.tw_diff[s0][0]);
            uint16_t w1 = static_cast<uint16_t>(eval_s_32(s1, shift32));
            uint16_t w00 = static_cast<uint16_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint16_t w01 = static_cast<uint16_t>(w00 ^ d0_s1);
                const size_t boff = static_cast<size_t>(blk) * row_stride + sb;
                const Tw16Bytes tw[3] = {make_tw16_bytes(w1), make_tw16_bytes(w00),
                                         make_tw16_bytes(w01)};
                if (w1 == 0u) {
                    gf16_r4_fwd_group<true, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   tw, len);
                } else if ((w1 >> 8u) == 0u) {
                    gf16_r4_fwd_group<false, true>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   tw, len);
                } else {
                    gf16_r4_fwd_group<false, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                    tw, len);
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w1 = static_cast<uint16_t>(w1 ^ static_cast<uint16_t>(kLocalTower.tw_diff[s1][c]));
                    w00 = static_cast<uint16_t>(
                        w00 ^ static_cast<uint16_t>(kLocalTower.tw_diff[s0][c + 1u]) ^ td0_0);
                }
            }
            cur -= 2;
        } else {
            const uint32_t s0 = static_cast<uint32_t>(cur);
            const uint32_t half = uint32_t{1u} << s0;
            const uint32_t blk_step = half << 1u;
            uint16_t w = static_cast<uint16_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t ox = static_cast<size_t>(blk + j) * row_stride + sb;
                    const size_t oy = static_cast<size_t>(blk + j + half) * row_stride + sb;
                    gfni512_bfly_r2_fwd_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
                }
                if (blk + blk_step < num_rows) {
                    w = static_cast<uint16_t>(
                        w ^ static_cast<uint16_t>(kLocalTower.tw_diff[s0][ctz32_local(g + 1u)]));
                }
            }
            cur -= 1;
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
    uint32_t cur = st_lo;
    while (cur <= st_hi) {
        if (st_hi - cur >= 1u) {
            const uint32_t s0 = cur;
            const uint32_t s1 = cur + 1u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 2u;
            const size_t stride = static_cast<size_t>(step) * row_stride;
            const uint16_t d0_s1 = static_cast<uint16_t>(kLocalTower.s_basis[s0][s1]);
            const uint16_t td0_0 = static_cast<uint16_t>(kLocalTower.tw_diff[s0][0]);
            uint16_t w1 = static_cast<uint16_t>(eval_s_32(s1, shift32));
            uint16_t w00 = static_cast<uint16_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint16_t w01 = static_cast<uint16_t>(w00 ^ d0_s1);
                const size_t boff = static_cast<size_t>(blk) * row_stride + sb;
                const Tw16Bytes tw[3] = {make_tw16_bytes(w1), make_tw16_bytes(w00),
                                         make_tw16_bytes(w01)};
                if (w1 == 0u) {
                    gf16_r4_inv_group<true, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   tw, len);
                } else if ((w1 >> 8u) == 0u) {
                    gf16_r4_inv_group<false, true>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   tw, len);
                } else {
                    gf16_r4_inv_group<false, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                    tw, len);
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w1 = static_cast<uint16_t>(w1 ^ static_cast<uint16_t>(kLocalTower.tw_diff[s1][c]));
                    w00 = static_cast<uint16_t>(
                        w00 ^ static_cast<uint16_t>(kLocalTower.tw_diff[s0][c + 1u]) ^ td0_0);
                }
            }
            cur += 2u;
        } else {
            const uint32_t s0 = cur;
            const uint32_t half = uint32_t{1u} << s0;
            const uint32_t blk_step = half << 1u;
            uint16_t w = static_cast<uint16_t>(eval_s_32(s0, shift32));
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t ox = static_cast<size_t>(blk + j) * row_stride + sb;
                    const size_t oy = static_cast<size_t>(blk + j + half) * row_stride + sb;
                    gfni512_bfly_r2_inv_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
                }
                if (blk + blk_step < num_rows) {
                    w = static_cast<uint16_t>(
                        w ^ static_cast<uint16_t>(kLocalTower.tw_diff[s0][ctz32_local(g + 1u)]));
                }
            }
            cur += 1u;
        }
    }
}

// --- 4c. GF(2^32) Hoisted-Twiddle Radix-2 & Fused Radix-4 Group Kernels (GCC 13.3 -O3: 0 hot-loop
//     ZMM spills; Clang 20 -O3: 0 spills in the in-place groups) ---
//   - Radix-2: <= 6 GPR args, Tw32Kind specialized (ImaginaryV / DiagonalV 6 muls, General 9 muls),
//     reassociated 8-vpternlogq recombination (22/32 ZMMs).
//   - Radix-4 (K1): <= 6 GPR args, 16 data ZMMs + hoisted top twiddle w1 (0..6 ZMMs by Tw32Kind;
//     General streams w1 via 3-at-a-time vpbroadcastb shared by both row pairs) + streamed
//     w00/w01 + temps <= 32 ZMMs,
//     2.0x fewer Tier32 memory passes.

template <Tw32Kind Kind>
CHEETAH_NOINLINE void gf32_r2_fwd_group(const PlaneSlab* slab,
                                        size_t boff,
                                        size_t stride,
                                        uint32_t count,
                                        const Tw32Bytes* tw,
                                        size_t len) noexcept {
    const Tw32Vec v = bcast_tw32_kind<Kind>(*tw);
    const size_t row_stride = slab->row_stride;
    uint8_t* const p0_base = slab->p[0] + boff;
    uint8_t* const p1_base = slab->p[1] + boff;
    uint8_t* const p2_base = slab->p[2] + boff;
    uint8_t* const p3_base = slab->p[3] + boff;
    for (uint32_t j = 0u; j < count; ++j) {
        const size_t jo = static_cast<size_t>(j) * row_stride;
        uint8_t* x0 = p0_base + jo;
        uint8_t* x1 = p1_base + jo;
        uint8_t* x2 = p2_base + jo;
        uint8_t* x3 = p3_base + jo;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i vx0 = _mm512_loadu_si512(x0);
            __m512i vx1 = _mm512_loadu_si512(x1);
            __m512i vx2 = _mm512_loadu_si512(x2);
            __m512i vx3 = _mm512_loadu_si512(x3);
            __m512i vy0 = _mm512_loadu_si512(x0 + stride);
            __m512i vy1 = _mm512_loadu_si512(x1 + stride);
            __m512i vy2 = _mm512_loadu_si512(x2 + stride);
            __m512i vy3 = _mm512_loadu_si512(x3 + stride);
            AVX512_ASM_BARRIER("+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3));
            gf32_bfly_fwd_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
            _mm512_storeu_si512(x0, vx0);
            _mm512_storeu_si512(x1, vx1);
            _mm512_storeu_si512(x2, vx2);
            _mm512_storeu_si512(x3, vx3);
            _mm512_storeu_si512(x0 + stride, vy0);
            _mm512_storeu_si512(x1 + stride, vy1);
            _mm512_storeu_si512(x2 + stride, vy2);
            _mm512_storeu_si512(x3 + stride, vy3);
            x0 += 64u;
            x1 += 64u;
            x2 += 64u;
            x3 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i vx0 = _mm512_maskz_loadu_epi8(m, x0);
            __m512i vx1 = _mm512_maskz_loadu_epi8(m, x1);
            __m512i vx2 = _mm512_maskz_loadu_epi8(m, x2);
            __m512i vx3 = _mm512_maskz_loadu_epi8(m, x3);
            __m512i vy0 = _mm512_maskz_loadu_epi8(m, x0 + stride);
            __m512i vy1 = _mm512_maskz_loadu_epi8(m, x1 + stride);
            __m512i vy2 = _mm512_maskz_loadu_epi8(m, x2 + stride);
            __m512i vy3 = _mm512_maskz_loadu_epi8(m, x3 + stride);
            gf32_bfly_fwd_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
            _mm512_mask_storeu_epi8(x0, m, vx0);
            _mm512_mask_storeu_epi8(x1, m, vx1);
            _mm512_mask_storeu_epi8(x2, m, vx2);
            _mm512_mask_storeu_epi8(x3, m, vx3);
            _mm512_mask_storeu_epi8(x0 + stride, m, vy0);
            _mm512_mask_storeu_epi8(x1 + stride, m, vy1);
            _mm512_mask_storeu_epi8(x2 + stride, m, vy2);
            _mm512_mask_storeu_epi8(x3 + stride, m, vy3);
        }
    }
}

template <Tw32Kind Kind>
CHEETAH_NOINLINE void gf32_r2_inv_group(const PlaneSlab* slab,
                                        size_t boff,
                                        size_t stride,
                                        uint32_t count,
                                        const Tw32Bytes* tw,
                                        size_t len) noexcept {
    const Tw32Vec v = bcast_tw32_kind<Kind>(*tw);
    const size_t row_stride = slab->row_stride;
    uint8_t* const p0_base = slab->p[0] + boff;
    uint8_t* const p1_base = slab->p[1] + boff;
    uint8_t* const p2_base = slab->p[2] + boff;
    uint8_t* const p3_base = slab->p[3] + boff;
    for (uint32_t j = 0u; j < count; ++j) {
        const size_t jo = static_cast<size_t>(j) * row_stride;
        uint8_t* x0 = p0_base + jo;
        uint8_t* x1 = p1_base + jo;
        uint8_t* x2 = p2_base + jo;
        uint8_t* x3 = p3_base + jo;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i vx0 = _mm512_loadu_si512(x0);
            __m512i vx1 = _mm512_loadu_si512(x1);
            __m512i vx2 = _mm512_loadu_si512(x2);
            __m512i vx3 = _mm512_loadu_si512(x3);
            __m512i vy0 = _mm512_loadu_si512(x0 + stride);
            __m512i vy1 = _mm512_loadu_si512(x1 + stride);
            __m512i vy2 = _mm512_loadu_si512(x2 + stride);
            __m512i vy3 = _mm512_loadu_si512(x3 + stride);
            AVX512_ASM_BARRIER("+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3));
            gf32_bfly_inv_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
            _mm512_storeu_si512(x0 + stride, vy0);
            _mm512_storeu_si512(x1 + stride, vy1);
            _mm512_storeu_si512(x2 + stride, vy2);
            _mm512_storeu_si512(x3 + stride, vy3);
            _mm512_storeu_si512(x0, vx0);
            _mm512_storeu_si512(x1, vx1);
            _mm512_storeu_si512(x2, vx2);
            _mm512_storeu_si512(x3, vx3);
            x0 += 64u;
            x1 += 64u;
            x2 += 64u;
            x3 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i vx0 = _mm512_maskz_loadu_epi8(m, x0);
            __m512i vx1 = _mm512_maskz_loadu_epi8(m, x1);
            __m512i vx2 = _mm512_maskz_loadu_epi8(m, x2);
            __m512i vx3 = _mm512_maskz_loadu_epi8(m, x3);
            __m512i vy0 = _mm512_maskz_loadu_epi8(m, x0 + stride);
            __m512i vy1 = _mm512_maskz_loadu_epi8(m, x1 + stride);
            __m512i vy2 = _mm512_maskz_loadu_epi8(m, x2 + stride);
            __m512i vy3 = _mm512_maskz_loadu_epi8(m, x3 + stride);
            gf32_bfly_inv_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, v);
            _mm512_mask_storeu_epi8(x0 + stride, m, vy0);
            _mm512_mask_storeu_epi8(x1 + stride, m, vy1);
            _mm512_mask_storeu_epi8(x2 + stride, m, vy2);
            _mm512_mask_storeu_epi8(x3 + stride, m, vy3);
            _mm512_mask_storeu_epi8(x0, m, vx0);
            _mm512_mask_storeu_epi8(x1, m, vx1);
            _mm512_mask_storeu_epi8(x2, m, vx2);
            _mm512_mask_storeu_epi8(x3, m, vx3);
        }
    }
}

// GFNI fused R4 PhiLCH32 forward vector kernel (shared by in-place and out-of-place groups).
template <Tw32Kind K1>
CHEETAH_FORCE_INLINE void gfni_gf32_r4_fwd_vec(__m512i& r0_0, __m512i& r0_1, __m512i& r0_2,
                                               __m512i& r0_3, __m512i& r1_0, __m512i& r1_1,
                                               __m512i& r1_2, __m512i& r1_3, __m512i& r2_0,
                                               __m512i& r2_1, __m512i& r2_2, __m512i& r2_3,
                                               __m512i& r3_0, __m512i& r3_1, __m512i& r3_2,
                                               __m512i& r3_3, const Tw32Vec& v1,
                                               const Tw32Bytes* twl) noexcept {
    if constexpr (K1 == Tw32Kind::General) {
        // General: stream tw[0] (3 vpbroadcastb at a time, shared by both row pairs) instead of
        // pinning 9 ZMMs (16 data + 9 hoisted + temps would exceed 32 ZMMs and spill).
        gf32_mac_streamed_dual_zmm(r0_0, r0_1, r0_2, r0_3, r2_0, r2_1, r2_2, r2_3, r1_0, r1_1,
                                   r1_2, r1_3, r3_0, r3_1, r3_2, r3_3, &twl[0]);
        r2_0 = _mm512_xor_si512(r0_0, r2_0);
        r2_1 = _mm512_xor_si512(r0_1, r2_1);
        r2_2 = _mm512_xor_si512(r0_2, r2_2);
        r2_3 = _mm512_xor_si512(r0_3, r2_3);
        r3_0 = _mm512_xor_si512(r1_0, r3_0);
        r3_1 = _mm512_xor_si512(r1_1, r3_1);
        r3_2 = _mm512_xor_si512(r1_2, r3_2);
        r3_3 = _mm512_xor_si512(r1_3, r3_3);
    } else {
        gf32_bfly_fwd_kind_zmm<K1>(r0_0, r0_1, r0_2, r0_3, r2_0, r2_1, r2_2, r2_3, v1);
        gf32_bfly_fwd_kind_zmm<K1>(r1_0, r1_1, r1_2, r1_3, r3_0, r3_1, r3_2, r3_3, v1);
    }
    gf32_bfly_fwd_streamed_zmm(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, &twl[1]);
    gf32_bfly_fwd_streamed_zmm(r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2, r3_3, &twl[2]);
}

template <Tw32Kind K1>
CHEETAH_NOINLINE void gf32_r4_fwd_group(const PlaneSlab* slab,
                                        size_t boff,
                                        size_t stride,
                                        uint32_t count,
                                        const Tw32Bytes* tw,
                                        size_t len) noexcept {
    const Tw32Vec v1 = bcast_tw32_kind<K1>(tw[0]);
    const size_t row_stride = slab->row_stride;
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    uint8_t* const p0_base = slab->p[0] + boff;
    uint8_t* const p1_base = slab->p[1] + boff;
    uint8_t* const p2_base = slab->p[2] + boff;
    uint8_t* const p3_base = slab->p[3] + boff;

    // One loop-carried opaque twiddle base (tw_loop[0..2] at constant offsets) instead of three
    // separately barriered pointers: keeps GPR pressure low so no pointer reloads from the stack.
    const Tw32Bytes* tw_loop = tw;
    auto do_vec = [&](__m512i& r0_0, __m512i& r0_1, __m512i& r0_2, __m512i& r0_3,
                      __m512i& r1_0, __m512i& r1_1, __m512i& r1_2, __m512i& r1_3,
                      __m512i& r2_0, __m512i& r2_1, __m512i& r2_2, __m512i& r2_3,
                      __m512i& r3_0, __m512i& r3_1, __m512i& r3_2, __m512i& r3_3) noexcept {
        gfni_gf32_r4_fwd_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1, r2_2,
                                 r2_3, r3_0, r3_1, r3_2, r3_3, v1, tw_loop);
    };

    for (uint32_t j = 0u; j < count; ++j) {
        const size_t jo = static_cast<size_t>(j) * row_stride;
        uint8_t* a0 = p0_base + jo;
        uint8_t* a1 = p1_base + jo;
        uint8_t* a2 = p2_base + jo;
        uint8_t* a3 = p3_base + jo;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i r0_0 = _mm512_loadu_si512(a0);
            __m512i r0_1 = _mm512_loadu_si512(a1);
            __m512i r0_2 = _mm512_loadu_si512(a2);
            __m512i r0_3 = _mm512_loadu_si512(a3);
            __m512i r1_0 = _mm512_loadu_si512(a0 + s1);
            __m512i r1_1 = _mm512_loadu_si512(a1 + s1);
            __m512i r1_2 = _mm512_loadu_si512(a2 + s1);
            __m512i r1_3 = _mm512_loadu_si512(a3 + s1);
            __m512i r2_0 = _mm512_loadu_si512(a0 + s2);
            __m512i r2_1 = _mm512_loadu_si512(a1 + s2);
            __m512i r2_2 = _mm512_loadu_si512(a2 + s2);
            __m512i r2_3 = _mm512_loadu_si512(a3 + s2);
            __m512i r3_0 = _mm512_loadu_si512(a0 + s3);
            __m512i r3_1 = _mm512_loadu_si512(a1 + s3);
            __m512i r3_2 = _mm512_loadu_si512(a2 + s3);
            __m512i r3_3 = _mm512_loadu_si512(a3 + s3);
            AVX512_ASM_BARRIER("+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(tw_loop));
            do_vec(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3,
                   r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2, r3_3);
            _mm512_storeu_si512(a0, r0_0);
            _mm512_storeu_si512(a1, r0_1);
            _mm512_storeu_si512(a2, r0_2);
            _mm512_storeu_si512(a3, r0_3);
            _mm512_storeu_si512(a0 + s1, r1_0);
            _mm512_storeu_si512(a1 + s1, r1_1);
            _mm512_storeu_si512(a2 + s1, r1_2);
            _mm512_storeu_si512(a3 + s1, r1_3);
            _mm512_storeu_si512(a0 + s2, r2_0);
            _mm512_storeu_si512(a1 + s2, r2_1);
            _mm512_storeu_si512(a2 + s2, r2_2);
            _mm512_storeu_si512(a3 + s2, r2_3);
            _mm512_storeu_si512(a0 + s3, r3_0);
            _mm512_storeu_si512(a1 + s3, r3_1);
            _mm512_storeu_si512(a2 + s3, r3_2);
            _mm512_storeu_si512(a3 + s3, r3_3);
            a0 += 64u;
            a1 += 64u;
            a2 += 64u;
            a3 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, a0);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, a1);
            __m512i r0_2 = _mm512_maskz_loadu_epi8(m, a2);
            __m512i r0_3 = _mm512_maskz_loadu_epi8(m, a3);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, a0 + s1);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, a1 + s1);
            __m512i r1_2 = _mm512_maskz_loadu_epi8(m, a2 + s1);
            __m512i r1_3 = _mm512_maskz_loadu_epi8(m, a3 + s1);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, a0 + s2);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, a1 + s2);
            __m512i r2_2 = _mm512_maskz_loadu_epi8(m, a2 + s2);
            __m512i r2_3 = _mm512_maskz_loadu_epi8(m, a3 + s2);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(m, a0 + s3);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(m, a1 + s3);
            __m512i r3_2 = _mm512_maskz_loadu_epi8(m, a2 + s3);
            __m512i r3_3 = _mm512_maskz_loadu_epi8(m, a3 + s3);
            do_vec(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3,
                   r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2, r3_3);
            _mm512_mask_storeu_epi8(a0, m, r0_0);
            _mm512_mask_storeu_epi8(a1, m, r0_1);
            _mm512_mask_storeu_epi8(a2, m, r0_2);
            _mm512_mask_storeu_epi8(a3, m, r0_3);
            _mm512_mask_storeu_epi8(a0 + s1, m, r1_0);
            _mm512_mask_storeu_epi8(a1 + s1, m, r1_1);
            _mm512_mask_storeu_epi8(a2 + s1, m, r1_2);
            _mm512_mask_storeu_epi8(a3 + s1, m, r1_3);
            _mm512_mask_storeu_epi8(a0 + s2, m, r2_0);
            _mm512_mask_storeu_epi8(a1 + s2, m, r2_1);
            _mm512_mask_storeu_epi8(a2 + s2, m, r2_2);
            _mm512_mask_storeu_epi8(a3 + s2, m, r2_3);
            _mm512_mask_storeu_epi8(a0 + s3, m, r3_0);
            _mm512_mask_storeu_epi8(a1 + s3, m, r3_1);
            _mm512_mask_storeu_epi8(a2 + s3, m, r3_2);
            _mm512_mask_storeu_epi8(a3 + s3, m, r3_3);
        }
    }
}

// Single-block Tier32 top two stages, out-of-place: rows {j, j+q, j+2q, j+3q} of src -> dst
// (q = count) in one pass, reusing the in-place fused R4 vector kernel.
template <Tw32Kind K1>
CHEETAH_NOINLINE void gf32_r4_fwd_oop_group(const PlaneSlab* dst,
                                            const ConstPlaneSlab* src,
                                            uint32_t count,
                                            const Tw32Bytes* tw,
                                            size_t sb,
                                            size_t len) noexcept {
    const Tw32Vec v1 = bcast_tw32_kind<K1>(tw[0]);
    const size_t drs = dst->row_stride;
    const size_t srs = src->row_stride;
    const size_t dq1 = static_cast<size_t>(count) * drs;
    const size_t sq1 = static_cast<size_t>(count) * srs;
    const size_t full_len = len & ~size_t{63u};
    const size_t tail = len & size_t{63u};
    const __mmask64 m = tail_mask64(tail);
    const Tw32Bytes* tw_loop = tw;
    for (uint32_t j = 0u; j < count; ++j) {
        const uint8_t* s0 = src->p[0] + static_cast<size_t>(j) * srs + sb;
        const uint8_t* s1 = src->p[1] + static_cast<size_t>(j) * srs + sb;
        const uint8_t* s2 = src->p[2] + static_cast<size_t>(j) * srs + sb;
        const uint8_t* s3 = src->p[3] + static_cast<size_t>(j) * srs + sb;
        uint8_t* d0 = dst->p[0] + static_cast<size_t>(j) * drs + sb;
        uint8_t* d1 = dst->p[1] + static_cast<size_t>(j) * drs + sb;
        uint8_t* d2 = dst->p[2] + static_cast<size_t>(j) * drs + sb;
        uint8_t* d3 = dst->p[3] + static_cast<size_t>(j) * drs + sb;
        for (size_t off = 0u; off <= len; off += 64u) {
            const bool full = off < full_len;
            if (!full && tail == 0u) break;
            const __mmask64 mm = full ? ~__mmask64{0u} : m;
            __m512i r0_0 = _mm512_maskz_loadu_epi8(mm, s0 + off);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(mm, s1 + off);
            __m512i r0_2 = _mm512_maskz_loadu_epi8(mm, s2 + off);
            __m512i r0_3 = _mm512_maskz_loadu_epi8(mm, s3 + off);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(mm, s0 + sq1 + off);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(mm, s1 + sq1 + off);
            __m512i r1_2 = _mm512_maskz_loadu_epi8(mm, s2 + sq1 + off);
            __m512i r1_3 = _mm512_maskz_loadu_epi8(mm, s3 + sq1 + off);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(mm, s0 + 2u * sq1 + off);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(mm, s1 + 2u * sq1 + off);
            __m512i r2_2 = _mm512_maskz_loadu_epi8(mm, s2 + 2u * sq1 + off);
            __m512i r2_3 = _mm512_maskz_loadu_epi8(mm, s3 + 2u * sq1 + off);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(mm, s0 + 3u * sq1 + off);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(mm, s1 + 3u * sq1 + off);
            __m512i r3_2 = _mm512_maskz_loadu_epi8(mm, s2 + 3u * sq1 + off);
            __m512i r3_3 = _mm512_maskz_loadu_epi8(mm, s3 + 3u * sq1 + off);
            AVX512_ASM_BARRIER("+r"(tw_loop));
            gfni_gf32_r4_fwd_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1,
                                     r2_2, r2_3, r3_0, r3_1, r3_2, r3_3, v1, tw_loop);
            _mm512_mask_storeu_epi8(d0 + off, mm, r0_0);
            _mm512_mask_storeu_epi8(d1 + off, mm, r0_1);
            _mm512_mask_storeu_epi8(d2 + off, mm, r0_2);
            _mm512_mask_storeu_epi8(d3 + off, mm, r0_3);
            _mm512_mask_storeu_epi8(d0 + dq1 + off, mm, r1_0);
            _mm512_mask_storeu_epi8(d1 + dq1 + off, mm, r1_1);
            _mm512_mask_storeu_epi8(d2 + dq1 + off, mm, r1_2);
            _mm512_mask_storeu_epi8(d3 + dq1 + off, mm, r1_3);
            _mm512_mask_storeu_epi8(d0 + 2u * dq1 + off, mm, r2_0);
            _mm512_mask_storeu_epi8(d1 + 2u * dq1 + off, mm, r2_1);
            _mm512_mask_storeu_epi8(d2 + 2u * dq1 + off, mm, r2_2);
            _mm512_mask_storeu_epi8(d3 + 2u * dq1 + off, mm, r2_3);
            _mm512_mask_storeu_epi8(d0 + 3u * dq1 + off, mm, r3_0);
            _mm512_mask_storeu_epi8(d1 + 3u * dq1 + off, mm, r3_1);
            _mm512_mask_storeu_epi8(d2 + 3u * dq1 + off, mm, r3_2);
            _mm512_mask_storeu_epi8(d3 + 3u * dq1 + off, mm, r3_3);
        }
    }
}


template <Tw32Kind K1>
CHEETAH_NOINLINE void gf32_r4_inv_group(const PlaneSlab* slab,
                                        size_t boff,
                                        size_t stride,
                                        uint32_t count,
                                        const Tw32Bytes* tw,
                                        size_t len) noexcept {
    const Tw32Vec v1 = bcast_tw32_kind<K1>(tw[0]);
    const size_t row_stride = slab->row_stride;
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    uint8_t* const p0_base = slab->p[0] + boff;
    uint8_t* const p1_base = slab->p[1] + boff;
    uint8_t* const p2_base = slab->p[2] + boff;
    uint8_t* const p3_base = slab->p[3] + boff;

    // One loop-carried opaque twiddle base (tw_loop[0..2] at constant offsets) instead of three
    // separately barriered pointers: keeps GPR pressure low so no pointer reloads from the stack.
    const Tw32Bytes* tw_loop = tw;
    auto do_vec = [&](__m512i& r0_0, __m512i& r0_1, __m512i& r0_2, __m512i& r0_3,
                      __m512i& r1_0, __m512i& r1_1, __m512i& r1_2, __m512i& r1_3,
                      __m512i& r2_0, __m512i& r2_1, __m512i& r2_2, __m512i& r2_3,
                      __m512i& r3_0, __m512i& r3_1, __m512i& r3_2, __m512i& r3_3) noexcept {
        gf32_bfly_inv_streamed_zmm(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, &tw_loop[1]);
        gf32_bfly_inv_streamed_zmm(r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2, r3_3, &tw_loop[2]);
        if constexpr (K1 == Tw32Kind::General) {
            r2_0 = _mm512_xor_si512(r0_0, r2_0);
            r2_1 = _mm512_xor_si512(r0_1, r2_1);
            r2_2 = _mm512_xor_si512(r0_2, r2_2);
            r2_3 = _mm512_xor_si512(r0_3, r2_3);
            r3_0 = _mm512_xor_si512(r1_0, r3_0);
            r3_1 = _mm512_xor_si512(r1_1, r3_1);
            r3_2 = _mm512_xor_si512(r1_2, r3_2);
            r3_3 = _mm512_xor_si512(r1_3, r3_3);
            gf32_mac_streamed_dual_zmm(r0_0, r0_1, r0_2, r0_3, r2_0, r2_1, r2_2, r2_3, r1_0, r1_1,
                                       r1_2, r1_3, r3_0, r3_1, r3_2, r3_3, &tw_loop[0]);
        } else {
            gf32_bfly_inv_kind_zmm<K1>(r0_0, r0_1, r0_2, r0_3, r2_0, r2_1, r2_2, r2_3, v1);
            gf32_bfly_inv_kind_zmm<K1>(r1_0, r1_1, r1_2, r1_3, r3_0, r3_1, r3_2, r3_3, v1);
        }
    };

    for (uint32_t j = 0u; j < count; ++j) {
        const size_t jo = static_cast<size_t>(j) * row_stride;
        uint8_t* a0 = p0_base + jo;
        uint8_t* a1 = p1_base + jo;
        uint8_t* a2 = p2_base + jo;
        uint8_t* a3 = p3_base + jo;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i r0_0 = _mm512_loadu_si512(a0);
            __m512i r0_1 = _mm512_loadu_si512(a1);
            __m512i r0_2 = _mm512_loadu_si512(a2);
            __m512i r0_3 = _mm512_loadu_si512(a3);
            __m512i r1_0 = _mm512_loadu_si512(a0 + s1);
            __m512i r1_1 = _mm512_loadu_si512(a1 + s1);
            __m512i r1_2 = _mm512_loadu_si512(a2 + s1);
            __m512i r1_3 = _mm512_loadu_si512(a3 + s1);
            __m512i r2_0 = _mm512_loadu_si512(a0 + s2);
            __m512i r2_1 = _mm512_loadu_si512(a1 + s2);
            __m512i r2_2 = _mm512_loadu_si512(a2 + s2);
            __m512i r2_3 = _mm512_loadu_si512(a3 + s2);
            __m512i r3_0 = _mm512_loadu_si512(a0 + s3);
            __m512i r3_1 = _mm512_loadu_si512(a1 + s3);
            __m512i r3_2 = _mm512_loadu_si512(a2 + s3);
            __m512i r3_3 = _mm512_loadu_si512(a3 + s3);
            AVX512_ASM_BARRIER("+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(tw_loop));
            do_vec(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3,
                   r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2, r3_3);
            _mm512_storeu_si512(a0, r0_0);
            _mm512_storeu_si512(a1, r0_1);
            _mm512_storeu_si512(a2, r0_2);
            _mm512_storeu_si512(a3, r0_3);
            _mm512_storeu_si512(a0 + s1, r1_0);
            _mm512_storeu_si512(a1 + s1, r1_1);
            _mm512_storeu_si512(a2 + s1, r1_2);
            _mm512_storeu_si512(a3 + s1, r1_3);
            _mm512_storeu_si512(a0 + s2, r2_0);
            _mm512_storeu_si512(a1 + s2, r2_1);
            _mm512_storeu_si512(a2 + s2, r2_2);
            _mm512_storeu_si512(a3 + s2, r2_3);
            _mm512_storeu_si512(a0 + s3, r3_0);
            _mm512_storeu_si512(a1 + s3, r3_1);
            _mm512_storeu_si512(a2 + s3, r3_2);
            _mm512_storeu_si512(a3 + s3, r3_3);
            a0 += 64u;
            a1 += 64u;
            a2 += 64u;
            a3 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, a0);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, a1);
            __m512i r0_2 = _mm512_maskz_loadu_epi8(m, a2);
            __m512i r0_3 = _mm512_maskz_loadu_epi8(m, a3);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, a0 + s1);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, a1 + s1);
            __m512i r1_2 = _mm512_maskz_loadu_epi8(m, a2 + s1);
            __m512i r1_3 = _mm512_maskz_loadu_epi8(m, a3 + s1);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, a0 + s2);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, a1 + s2);
            __m512i r2_2 = _mm512_maskz_loadu_epi8(m, a2 + s2);
            __m512i r2_3 = _mm512_maskz_loadu_epi8(m, a3 + s2);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(m, a0 + s3);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(m, a1 + s3);
            __m512i r3_2 = _mm512_maskz_loadu_epi8(m, a2 + s3);
            __m512i r3_3 = _mm512_maskz_loadu_epi8(m, a3 + s3);
            do_vec(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3,
                   r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2, r3_3);
            _mm512_mask_storeu_epi8(a0, m, r0_0);
            _mm512_mask_storeu_epi8(a1, m, r0_1);
            _mm512_mask_storeu_epi8(a2, m, r0_2);
            _mm512_mask_storeu_epi8(a3, m, r0_3);
            _mm512_mask_storeu_epi8(a0 + s1, m, r1_0);
            _mm512_mask_storeu_epi8(a1 + s1, m, r1_1);
            _mm512_mask_storeu_epi8(a2 + s1, m, r1_2);
            _mm512_mask_storeu_epi8(a3 + s1, m, r1_3);
            _mm512_mask_storeu_epi8(a0 + s2, m, r2_0);
            _mm512_mask_storeu_epi8(a1 + s2, m, r2_1);
            _mm512_mask_storeu_epi8(a2 + s2, m, r2_2);
            _mm512_mask_storeu_epi8(a3 + s2, m, r2_3);
            _mm512_mask_storeu_epi8(a0 + s3, m, r3_0);
            _mm512_mask_storeu_epi8(a1 + s3, m, r3_1);
            _mm512_mask_storeu_epi8(a2 + s3, m, r3_2);
            _mm512_mask_storeu_epi8(a3 + s3, m, r3_3);
        }
    }
}

void gf32_stages_fwd_slab(const PlaneSlab& slab,
                          uint32_t num_rows,
                          uint32_t st_lo,
                          uint32_t st_hi,
                          uint32_t shift32,
                          size_t sb,
                          size_t len) noexcept {
    int32_t cur = static_cast<int32_t>(st_hi);
    const int32_t lo = static_cast<int32_t>(st_lo);
    while (cur >= lo) {
        if (cur - lo >= 1) {
            const uint32_t s1 = static_cast<uint32_t>(cur);
            const uint32_t s0 = s1 - 1u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 2u;
            const size_t stride = static_cast<size_t>(step) * slab.row_stride;
            const uint32_t d0_s1 = kLocalTower.s_basis[s0][s1];
            const uint32_t td0_0 = kLocalTower.tw_diff[s0][0];
            uint32_t w1 = eval_s_32(s1, shift32);
            uint32_t w00 = eval_s_32(s0, shift32);
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint32_t w01 = w00 ^ d0_s1;
                const size_t boff = static_cast<size_t>(blk) * slab.row_stride + sb;
                const Tw32Bytes tw[3] = {make_tw32_bytes(w1), make_tw32_bytes(w00),
                                         make_tw32_bytes(w01)};
                switch (classify_tw32(w1)) {
                    case Tw32Kind::ImaginaryV:
                        gf32_r4_fwd_group<Tw32Kind::ImaginaryV>(&slab, boff, stride, step, tw, len);
                        break;
                    case Tw32Kind::DiagonalV:
                        gf32_r4_fwd_group<Tw32Kind::DiagonalV>(&slab, boff, stride, step, tw, len);
                        break;
                    case Tw32Kind::Zero:        // Tier32 stages see Zero/Subfield twiddles only for
                    case Tw32Kind::Subfield8:   // log_n >= 17 with a zero/unaligned coset shift; the
                    case Tw32Kind::Subfield16:  // General kernel is exact for any w, so no dead clones.
                    case Tw32Kind::General:
                        gf32_r4_fwd_group<Tw32Kind::General>(&slab, boff, stride, step, tw, len);
                        break;
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w1 ^= kLocalTower.tw_diff[s1][c];
                    w00 ^= kLocalTower.tw_diff[s0][c + 1u] ^ td0_0;
                }
            }
            cur -= 2;
        } else {
            const uint32_t st = static_cast<uint32_t>(cur);
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t blk_step = half << 1u;
            const size_t stride = static_cast<size_t>(half) * slab.row_stride;
            uint32_t w = eval_s_32(st, shift32);
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const size_t boff = static_cast<size_t>(blk) * slab.row_stride + sb;
                const Tw32Bytes tw = make_tw32_bytes(w);
                switch (classify_tw32(w)) {
                    case Tw32Kind::ImaginaryV:
                        gf32_r2_fwd_group<Tw32Kind::ImaginaryV>(&slab, boff, stride, half, &tw, len);
                        break;
                    case Tw32Kind::DiagonalV:
                        gf32_r2_fwd_group<Tw32Kind::DiagonalV>(&slab, boff, stride, half, &tw, len);
                        break;
                    case Tw32Kind::Zero:        // Tier32 stages see Zero/Subfield twiddles only for
                    case Tw32Kind::Subfield8:   // log_n >= 17 with a zero/unaligned coset shift; the
                    case Tw32Kind::Subfield16:  // General kernel is exact for any w, so no dead clones.
                    case Tw32Kind::General:
                        gf32_r2_fwd_group<Tw32Kind::General>(&slab, boff, stride, half, &tw, len);
                        break;
                }
                if (blk + blk_step < num_rows) {
                    w ^= kLocalTower.tw_diff[st][ctz32_local(g + 1u)];
                }
            }
            cur -= 1;
        }
    }
}

void gf32_stages_inv_slab(const PlaneSlab& slab,
                          uint32_t num_rows,
                          uint32_t st_lo,
                          uint32_t st_hi,
                          uint32_t shift32,
                          size_t sb,
                          size_t len) noexcept {
    uint32_t cur = st_lo;
    while (cur <= st_hi) {
        if (st_hi - cur >= 1u) {
            const uint32_t s0 = cur;
            const uint32_t s1 = cur + 1u;
            const uint32_t step = uint32_t{1u} << s0;
            const uint32_t blk_step = step << 2u;
            const size_t stride = static_cast<size_t>(step) * slab.row_stride;
            const uint32_t d0_s1 = kLocalTower.s_basis[s0][s1];
            const uint32_t td0_0 = kLocalTower.tw_diff[s0][0];
            uint32_t w1 = eval_s_32(s1, shift32);
            uint32_t w00 = eval_s_32(s0, shift32);
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const uint32_t w01 = w00 ^ d0_s1;
                const size_t boff = static_cast<size_t>(blk) * slab.row_stride + sb;
                const Tw32Bytes tw[3] = {make_tw32_bytes(w1), make_tw32_bytes(w00),
                                         make_tw32_bytes(w01)};
                switch (classify_tw32(w1)) {
                    case Tw32Kind::ImaginaryV:
                        gf32_r4_inv_group<Tw32Kind::ImaginaryV>(&slab, boff, stride, step, tw, len);
                        break;
                    case Tw32Kind::DiagonalV:
                        gf32_r4_inv_group<Tw32Kind::DiagonalV>(&slab, boff, stride, step, tw, len);
                        break;
                    case Tw32Kind::Zero:        // Tier32 stages see Zero/Subfield twiddles only for
                    case Tw32Kind::Subfield8:   // log_n >= 17 with a zero/unaligned coset shift; the
                    case Tw32Kind::Subfield16:  // General kernel is exact for any w, so no dead clones.
                    case Tw32Kind::General:
                        gf32_r4_inv_group<Tw32Kind::General>(&slab, boff, stride, step, tw, len);
                        break;
                }
                if (blk + blk_step < num_rows) {
                    const uint32_t c = ctz32_local(g + 1u);
                    w1 ^= kLocalTower.tw_diff[s1][c];
                    w00 ^= kLocalTower.tw_diff[s0][c + 1u] ^ td0_0;
                }
            }
            cur += 2u;
        } else {
            const uint32_t st = cur;
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t blk_step = half << 1u;
            const size_t stride = static_cast<size_t>(half) * slab.row_stride;
            uint32_t w = eval_s_32(st, shift32);
            uint32_t g = 0u;
            for (uint32_t blk = 0u; blk < num_rows; blk += blk_step, ++g) {
                const size_t boff = static_cast<size_t>(blk) * slab.row_stride + sb;
                const Tw32Bytes tw = make_tw32_bytes(w);
                switch (classify_tw32(w)) {
                    case Tw32Kind::ImaginaryV:
                        gf32_r2_inv_group<Tw32Kind::ImaginaryV>(&slab, boff, stride, half, &tw, len);
                        break;
                    case Tw32Kind::DiagonalV:
                        gf32_r2_inv_group<Tw32Kind::DiagonalV>(&slab, boff, stride, half, &tw, len);
                        break;
                    case Tw32Kind::Zero:        // Tier32 stages see Zero/Subfield twiddles only for
                    case Tw32Kind::Subfield8:   // log_n >= 17 with a zero/unaligned coset shift; the
                    case Tw32Kind::Subfield16:  // General kernel is exact for any w, so no dead clones.
                    case Tw32Kind::General:
                        gf32_r2_inv_group<Tw32Kind::General>(&slab, boff, stride, half, &tw, len);
                        break;
                }
                if (blk + blk_step < num_rows) {
                    w ^= kLocalTower.tw_diff[st][ctz32_local(g + 1u)];
                }
            }
            cur += 1u;
        }
    }
}

// ============================================================================
// 4d. Zero-Copy Out-of-Place Forward Top-Stage & Paired-Quarter Kernels
//     All OOP kernels complete all loads before any stores (100% alias-safe!).
// ============================================================================

template <bool ZTop>
CHEETAH_NOINLINE void gf8_r8_fwd_oop_group(uint8_t* dst_base,
                                           size_t dst_stride,
                                           size_t dst_row_stride,
                                           const uint8_t* src_base,
                                           size_t src_stride,
                                           size_t src_row_stride,
                                           uint32_t count,
                                           uint8_t w2,
                                           uint8_t w10,
                                           uint8_t w11,
                                           uint8_t w00,
                                           uint8_t w01,
                                           uint8_t w02,
                                           uint8_t w03,
                                           size_t len) noexcept {
    const size_t ds1 = dst_stride;
    const size_t ds2 = 2u * dst_stride;
    const size_t ds3 = 3u * dst_stride;
    const size_t ds4 = 4u * dst_stride;
    const size_t ss1 = src_stride;
    const size_t ss2 = 2u * src_stride;
    const size_t ss3 = 3u * src_stride;
    const size_t ss4 = 4u * src_stride;
    const __m512i vw2 = zmm_bcast8(w2);
    const __m512i vw10 = zmm_bcast8(w10);
    const __m512i vw11 = zmm_bcast8(w11);
    const __m512i vw00 = zmm_bcast8(w00);
    const __m512i vw01 = zmm_bcast8(w01);
    const __m512i vw02 = zmm_bcast8(w02);
    const __m512i vw03 = zmm_bcast8(w03);

    auto do_1x = [&](__m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
                     __m512i& a4, __m512i& a5, __m512i& a6, __m512i& a7) noexcept {
        if constexpr (ZTop) {
            a4 = _mm512_xor_si512(a4, a0);
            a5 = _mm512_xor_si512(a5, a1);
            a6 = _mm512_xor_si512(a6, a2);
            a7 = _mm512_xor_si512(a7, a3);
        } else {
            gf8_bfly_fwd_zmm(a0, a4, vw2);
            gf8_bfly_fwd_zmm(a1, a5, vw2);
            gf8_bfly_fwd_zmm(a2, a6, vw2);
            gf8_bfly_fwd_zmm(a3, a7, vw2);
        }
        gf8_bfly_fwd_zmm(a0, a2, vw10);
        gf8_bfly_fwd_zmm(a1, a3, vw10);
        gf8_bfly_fwd_zmm(a4, a6, vw11);
        gf8_bfly_fwd_zmm(a5, a7, vw11);
        gf8_bfly_fwd_zmm(a0, a1, vw00);
        gf8_bfly_fwd_zmm(a2, a3, vw01);
        gf8_bfly_fwd_zmm(a4, a5, vw02);
        gf8_bfly_fwd_zmm(a6, a7, vw03);
    };

    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* dp0 = dst_base + static_cast<size_t>(j) * dst_row_stride;
        const uint8_t* sp0 = src_base + static_cast<size_t>(j) * src_row_stride;
        size_t rem = len;
        while (rem >= 64u) {
            const uint8_t* sp4 = sp0 + ss4;
            __m512i a0 = _mm512_loadu_si512(sp0);
            __m512i a1 = _mm512_loadu_si512(sp0 + ss1);
            __m512i a2 = _mm512_loadu_si512(sp0 + ss2);
            __m512i a3 = _mm512_loadu_si512(sp0 + ss3);
            __m512i a4 = _mm512_loadu_si512(sp4);
            __m512i a5 = _mm512_loadu_si512(sp4 + ss1);
            __m512i a6 = _mm512_loadu_si512(sp4 + ss2);
            __m512i a7 = _mm512_loadu_si512(sp4 + ss3);
            AVX512_ASM_BARRIER("+r"(sp0), "+r"(sp4));
            do_1x(a0, a1, a2, a3, a4, a5, a6, a7);
            uint8_t* dp4 = dp0 + ds4;
            _mm512_storeu_si512(dp0, a0);
            _mm512_storeu_si512(dp0 + ds1, a1);
            _mm512_storeu_si512(dp0 + ds2, a2);
            _mm512_storeu_si512(dp0 + ds3, a3);
            _mm512_storeu_si512(dp4, a4);
            _mm512_storeu_si512(dp4 + ds1, a5);
            _mm512_storeu_si512(dp4 + ds2, a6);
            _mm512_storeu_si512(dp4 + ds3, a7);
            dp0 += 64u;
            sp0 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            const uint8_t* sp4 = sp0 + ss4;
            __m512i a0 = _mm512_maskz_loadu_epi8(m, sp0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, sp0 + ss1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, sp0 + ss2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, sp0 + ss3);
            __m512i a4 = _mm512_maskz_loadu_epi8(m, sp4);
            __m512i a5 = _mm512_maskz_loadu_epi8(m, sp4 + ss1);
            __m512i a6 = _mm512_maskz_loadu_epi8(m, sp4 + ss2);
            __m512i a7 = _mm512_maskz_loadu_epi8(m, sp4 + ss3);
            do_1x(a0, a1, a2, a3, a4, a5, a6, a7);
            uint8_t* dp4 = dp0 + ds4;
            _mm512_mask_storeu_epi8(dp0, m, a0);
            _mm512_mask_storeu_epi8(dp0 + ds1, m, a1);
            _mm512_mask_storeu_epi8(dp0 + ds2, m, a2);
            _mm512_mask_storeu_epi8(dp0 + ds3, m, a3);
            _mm512_mask_storeu_epi8(dp4, m, a4);
            _mm512_mask_storeu_epi8(dp4 + ds1, m, a5);
            _mm512_mask_storeu_epi8(dp4 + ds2, m, a6);
            _mm512_mask_storeu_epi8(dp4 + ds3, m, a7);
        }
    }
}

template <bool ZTop>
CHEETAH_NOINLINE void gf8_r4_fwd_oop_group(uint8_t* dst_base,
                                           size_t dst_stride,
                                           size_t dst_row_stride,
                                           const uint8_t* src_base,
                                           size_t src_stride,
                                           size_t src_row_stride,
                                           uint32_t count,
                                           uint8_t w1,
                                           uint8_t w00,
                                           uint8_t w01,
                                           size_t len) noexcept {
    const size_t ds1 = dst_stride;
    const size_t ds2 = 2u * dst_stride;
    const size_t ds3 = 3u * dst_stride;
    const size_t ss1 = src_stride;
    const size_t ss2 = 2u * src_stride;
    const size_t ss3 = 3u * src_stride;
    const __m512i vw1 = zmm_bcast8(w1);
    const __m512i vw00 = zmm_bcast8(w00);
    const __m512i vw01 = zmm_bcast8(w01);
    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* dp0 = dst_base + static_cast<size_t>(j) * dst_row_stride;
        const uint8_t* sp0 = src_base + static_cast<size_t>(j) * src_row_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i a0 = _mm512_loadu_si512(sp0);
            __m512i a1 = _mm512_loadu_si512(sp0 + ss1);
            __m512i a2 = _mm512_loadu_si512(sp0 + ss2);
            __m512i a3 = _mm512_loadu_si512(sp0 + ss3);
            AVX512_ASM_BARRIER("+r"(sp0));
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_fwd_zmm(a0, a2, vw1);
                gf8_bfly_fwd_zmm(a1, a3, vw1);
            }
            gf8_bfly_fwd_zmm(a0, a1, vw00);
            gf8_bfly_fwd_zmm(a2, a3, vw01);
            _mm512_storeu_si512(dp0, a0);
            _mm512_storeu_si512(dp0 + ds1, a1);
            _mm512_storeu_si512(dp0 + ds2, a2);
            _mm512_storeu_si512(dp0 + ds3, a3);
            dp0 += 64u;
            sp0 += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i a0 = _mm512_maskz_loadu_epi8(m, sp0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, sp0 + ss1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, sp0 + ss2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, sp0 + ss3);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_fwd_zmm(a0, a2, vw1);
                gf8_bfly_fwd_zmm(a1, a3, vw1);
            }
            gf8_bfly_fwd_zmm(a0, a1, vw00);
            gf8_bfly_fwd_zmm(a2, a3, vw01);
            _mm512_mask_storeu_epi8(dp0, m, a0);
            _mm512_mask_storeu_epi8(dp0 + ds1, m, a1);
            _mm512_mask_storeu_epi8(dp0 + ds2, m, a2);
            _mm512_mask_storeu_epi8(dp0 + ds3, m, a3);
        }
    }
}

template <bool ZHi, bool SubHi>
CHEETAH_NOINLINE void gf16_r4_fwd_oop_group(uint8_t* dst_p0,
                                            uint8_t* dst_p1,
                                            size_t dst_stride,
                                            size_t dst_row_stride,
                                            const uint8_t* src_p0,
                                            const uint8_t* src_p1,
                                            size_t src_stride,
                                            size_t src_row_stride,
                                            uint32_t count,
                                            const Tw16Bytes tw[3],
                                            size_t len) noexcept {
    const size_t ds1 = dst_stride;
    const size_t ds2 = 2u * dst_stride;
    const size_t ds3 = 3u * dst_stride;
    const size_t ss1 = src_stride;
    const size_t ss2 = 2u * src_stride;
    const size_t ss3 = 3u * src_stride;
    const __m512i v1_k0 = zmm_bcast8(tw[0].k0);
    const __m512i v1_k1 = zmm_bcast8(tw[0].k1);
    const __m512i v1_k2 = zmm_bcast8(tw[0].k2);
    const __m512i v00_k0 = zmm_bcast8(tw[1].k0);
    const __m512i v00_k1 = zmm_bcast8(tw[1].k1);
    const __m512i v00_k2 = zmm_bcast8(tw[1].k2);
    const __m512i v01_k0 = zmm_bcast8(tw[2].k0);
    const __m512i v01_k1 = zmm_bcast8(tw[2].k1);
    const __m512i v01_k2 = zmm_bcast8(tw[2].k2);

    auto do_vec = [&](__m512i& r0_0, __m512i& r0_1, __m512i& r1_0, __m512i& r1_1,
                      __m512i& r2_0, __m512i& r2_1, __m512i& r3_0, __m512i& r3_1) noexcept {
        if constexpr (ZHi) {
            r2_0 = _mm512_xor_si512(r0_0, r2_0);
            r2_1 = _mm512_xor_si512(r0_1, r2_1);
            r3_0 = _mm512_xor_si512(r1_0, r3_0);
            r3_1 = _mm512_xor_si512(r1_1, r3_1);
        } else if constexpr (SubHi) {
            gf8_bfly_fwd_zmm(r0_0, r2_0, v1_k0);
            gf8_bfly_fwd_zmm(r0_1, r2_1, v1_k0);
            gf8_bfly_fwd_zmm(r1_0, r3_0, v1_k0);
            gf8_bfly_fwd_zmm(r1_1, r3_1, v1_k0);
        } else {
            gf16_bfly_fwd_zmm(r0_0, r0_1, r2_0, r2_1, v1_k0, v1_k1, v1_k2);
            gf16_bfly_fwd_zmm(r1_0, r1_1, r3_0, r3_1, v1_k0, v1_k1, v1_k2);
        }
        gf16_bfly_fwd_zmm(r0_0, r0_1, r1_0, r1_1, v00_k0, v00_k1, v00_k2);
        gf16_bfly_fwd_zmm(r2_0, r2_1, r3_0, r3_1, v01_k0, v01_k1, v01_k2);
    };

    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* da = dst_p0 + static_cast<size_t>(j) * dst_row_stride;
        uint8_t* db = dst_p1 + static_cast<size_t>(j) * dst_row_stride;
        const uint8_t* sa = src_p0 + static_cast<size_t>(j) * src_row_stride;
        const uint8_t* sb_p = src_p1 + static_cast<size_t>(j) * src_row_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i r0_0 = _mm512_loadu_si512(sa);
            __m512i r0_1 = _mm512_loadu_si512(sb_p);
            __m512i r1_0 = _mm512_loadu_si512(sa + ss1);
            __m512i r1_1 = _mm512_loadu_si512(sb_p + ss1);
            __m512i r2_0 = _mm512_loadu_si512(sa + ss2);
            __m512i r2_1 = _mm512_loadu_si512(sb_p + ss2);
            __m512i r3_0 = _mm512_loadu_si512(sa + ss3);
            __m512i r3_1 = _mm512_loadu_si512(sb_p + ss3);
            AVX512_ASM_BARRIER("+r"(sa), "+r"(sb_p));
            do_vec(r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1);
            _mm512_storeu_si512(da, r0_0);
            _mm512_storeu_si512(db, r0_1);
            _mm512_storeu_si512(da + ds1, r1_0);
            _mm512_storeu_si512(db + ds1, r1_1);
            _mm512_storeu_si512(da + ds2, r2_0);
            _mm512_storeu_si512(db + ds2, r2_1);
            _mm512_storeu_si512(da + ds3, r3_0);
            _mm512_storeu_si512(db + ds3, r3_1);
            da += 64u;
            db += 64u;
            sa += 64u;
            sb_p += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, sa);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, sb_p);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, sa + ss1);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, sb_p + ss1);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, sa + ss2);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, sb_p + ss2);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(m, sa + ss3);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(m, sb_p + ss3);
            do_vec(r0_0, r0_1, r1_0, r1_1, r2_0, r2_1, r3_0, r3_1);
            _mm512_mask_storeu_epi8(da, m, r0_0);
            _mm512_mask_storeu_epi8(db, m, r0_1);
            _mm512_mask_storeu_epi8(da + ds1, m, r1_0);
            _mm512_mask_storeu_epi8(db + ds1, m, r1_1);
            _mm512_mask_storeu_epi8(da + ds2, m, r2_0);
            _mm512_mask_storeu_epi8(db + ds2, m, r2_1);
            _mm512_mask_storeu_epi8(da + ds3, m, r3_0);
            _mm512_mask_storeu_epi8(db + ds3, m, r3_1);
        }
    }
}

// Paired 2-stage quarter reduction: dst[j] = A[j] ^ w0*B[j] ^ w1*C[j] ^ (w0*w1)*D[j].
// Strictly alias-safe when dst_base == src_base && dst_stride == src_stride (writes j < j+q).
CHEETAH_NOINLINE void gf8_r4_quarter_oop_group(uint8_t* dst_base,
                                               size_t dst_stride,
                                               const uint8_t* src_base,
                                               size_t src_stride,
                                               uint32_t quarter,
                                               uint8_t w1,
                                               uint8_t w0,
                                               size_t len) noexcept {
    const size_t sq1 = static_cast<size_t>(quarter) * src_stride;
    if (w1 == 0u) {
        for (uint32_t j = 0u; j < quarter; ++j) {
            const size_t os = static_cast<size_t>(j) * src_stride;
            gfni512_r2_lo_only_oop_gf8(dst_base + static_cast<size_t>(j) * dst_stride,
                                       src_base + os, src_base + os + sq1, w0, len);
        }
        return;
    }
    const size_t sq2 = 2u * sq1;
    if (w0 == 0u) {
        for (uint32_t j = 0u; j < quarter; ++j) {
            const size_t os = static_cast<size_t>(j) * src_stride;
            gfni512_r2_lo_only_oop_gf8(dst_base + static_cast<size_t>(j) * dst_stride,
                                       src_base + os, src_base + os + sq2, w1, len);
        }
        return;
    }
    const size_t sq3 = 3u * sq1;
    const uint8_t w01 = l_gf8_mul(w0, w1);
    const __m512i vw0 = zmm_bcast8(w0);
    const __m512i vw1 = zmm_bcast8(w1);
    const __m512i vw01 = zmm_bcast8(w01);
    for (uint32_t j = 0u; j < quarter; ++j) {
        uint8_t* dp = dst_base + static_cast<size_t>(j) * dst_stride;
        const uint8_t* sp = src_base + static_cast<size_t>(j) * src_stride;
        size_t rem = len;
        while (rem >= 64u) {
            const __m512i a = _mm512_loadu_si512(sp);
            const __m512i pb = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(sp + sq1), vw0);
            const __m512i pc = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(sp + sq2), vw1);
            const __m512i pd = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(sp + sq3), vw01);
            _mm512_storeu_si512(dp, zmm_xor3(_mm512_xor_epi64(a, pb), pc, pd));
            dp += 64u;
            sp += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            const __m512i a = _mm512_maskz_loadu_epi8(m, sp);
            const __m512i pb = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, sp + sq1), vw0);
            const __m512i pc = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, sp + sq2), vw1);
            const __m512i pd = _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(m, sp + sq3), vw01);
            _mm512_mask_storeu_epi8(dp, m, zmm_xor3(_mm512_xor_epi64(a, pb), pc, pd));
        }
    }
}

CHEETAH_NOINLINE void gf16_r4_quarter_oop_group(uint8_t* dst_p0,
                                                uint8_t* dst_p1,
                                                size_t dst_stride,
                                                const uint8_t* src_p0,
                                                const uint8_t* src_p1,
                                                size_t src_stride,
                                                uint32_t quarter,
                                                uint16_t w1,
                                                uint16_t w0,
                                                size_t len) noexcept {
    if (((w1 | w0) >> 8u) == 0u) {
        const uint8_t w1_8 = static_cast<uint8_t>(w1);
        const uint8_t w0_8 = static_cast<uint8_t>(w0);
        gf8_r4_quarter_oop_group(dst_p0, dst_stride, src_p0, src_stride, quarter, w1_8, w0_8, len);
        gf8_r4_quarter_oop_group(dst_p1, dst_stride, src_p1, src_stride, quarter, w1_8, w0_8, len);
        return;
    }
    const size_t sq1 = static_cast<size_t>(quarter) * src_stride;
    if (w1 == 0u) {
        for (uint32_t j = 0u; j < quarter; ++j) {
            const size_t od = static_cast<size_t>(j) * dst_stride;
            const size_t os = static_cast<size_t>(j) * src_stride;
            gfni512_r2_lo_only_oop_gf16(dst_p0 + od, dst_p1 + od, src_p0 + os, src_p1 + os,
                                        src_p0 + os + sq1, src_p1 + os + sq1, w0, len);
        }
        return;
    }
    const size_t sq2 = 2u * sq1;
    if (w0 == 0u) {
        for (uint32_t j = 0u; j < quarter; ++j) {
            const size_t od = static_cast<size_t>(j) * dst_stride;
            const size_t os = static_cast<size_t>(j) * src_stride;
            gfni512_r2_lo_only_oop_gf16(dst_p0 + od, dst_p1 + od, src_p0 + os, src_p1 + os,
                                        src_p0 + os + sq2, src_p1 + os + sq2, w1, len);
        }
        return;
    }
    const size_t sq3 = 3u * sq1;
    const uint16_t w01 = l_gf16_mul(w0, w1);
    const Tw16Bytes t0 = make_tw16_bytes(w0);
    const Tw16Bytes t1 = make_tw16_bytes(w1);
    const Tw16Bytes t01 = make_tw16_bytes(w01);
    const __m512i v0_0 = zmm_bcast8(t0.k0), v0_1 = zmm_bcast8(t0.k1), v0_2 = zmm_bcast8(t0.k2);
    const __m512i v1_0 = zmm_bcast8(t1.k0), v1_1 = zmm_bcast8(t1.k1), v1_2 = zmm_bcast8(t1.k2);
    const __m512i v2_0 = zmm_bcast8(t01.k0), v2_1 = zmm_bcast8(t01.k1), v2_2 = zmm_bcast8(t01.k2);
    for (uint32_t j = 0u; j < quarter; ++j) {
        uint8_t* da = dst_p0 + static_cast<size_t>(j) * dst_stride;
        uint8_t* db = dst_p1 + static_cast<size_t>(j) * dst_stride;
        const uint8_t* sa = src_p0 + static_cast<size_t>(j) * src_stride;
        const uint8_t* sb_p = src_p1 + static_cast<size_t>(j) * src_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i acc0 = _mm512_loadu_si512(sa);
            __m512i acc1 = _mm512_loadu_si512(sb_p);
            __m512i p0, p1;
            gf16_mul_zmm(_mm512_loadu_si512(sa + sq1), _mm512_loadu_si512(sb_p + sq1), v0_0, v0_1,
                         v0_2, p0, p1);
            acc0 = _mm512_xor_epi64(acc0, p0);
            acc1 = _mm512_xor_epi64(acc1, p1);
            __m512i q0, q1;
            gf16_mul_zmm(_mm512_loadu_si512(sa + sq2), _mm512_loadu_si512(sb_p + sq2), v1_0, v1_1,
                         v1_2, q0, q1);
            gf16_mul_zmm(_mm512_loadu_si512(sa + sq3), _mm512_loadu_si512(sb_p + sq3), v2_0, v2_1,
                         v2_2, p0, p1);
            _mm512_storeu_si512(da, zmm_xor3(acc0, q0, p0));
            _mm512_storeu_si512(db, zmm_xor3(acc1, q1, p1));
            da += 64u;
            db += 64u;
            sa += 64u;
            sb_p += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i acc0 = _mm512_maskz_loadu_epi8(m, sa);
            __m512i acc1 = _mm512_maskz_loadu_epi8(m, sb_p);
            __m512i p0, p1;
            gf16_mul_zmm(_mm512_maskz_loadu_epi8(m, sa + sq1),
                         _mm512_maskz_loadu_epi8(m, sb_p + sq1), v0_0, v0_1, v0_2, p0, p1);
            acc0 = _mm512_xor_epi64(acc0, p0);
            acc1 = _mm512_xor_epi64(acc1, p1);
            __m512i q0, q1;
            gf16_mul_zmm(_mm512_maskz_loadu_epi8(m, sa + sq2),
                         _mm512_maskz_loadu_epi8(m, sb_p + sq2), v1_0, v1_1, v1_2, q0, q1);
            gf16_mul_zmm(_mm512_maskz_loadu_epi8(m, sa + sq3),
                         _mm512_maskz_loadu_epi8(m, sb_p + sq3), v2_0, v2_1, v2_2, p0, p1);
            _mm512_mask_storeu_epi8(da, m, zmm_xor3(acc0, q0, p0));
            _mm512_mask_storeu_epi8(db, m, zmm_xor3(acc1, q1, p1));
        }
    }
}

// Single-block (blk=0) top OOP forward pass for GF8 (1, 2, or 3 stages).
void gf8_top_oop_pass(uint8_t* dst,
                      size_t dst_stride,
                      const uint8_t* src,
                      size_t src_stride,
                      uint32_t log_n,
                      uint32_t pass_stages,
                      uint32_t shift32,
                      size_t sb,
                      size_t len) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32) return;
    if (pass_stages == 3u && log_n >= 3u) {
        const uint32_t s2 = log_n - 1u;
        const uint32_t s1 = log_n - 2u;
        const uint32_t s0 = log_n - 3u;
        const uint32_t step = uint32_t{1u} << s0;
        const uint8_t w2 = static_cast<uint8_t>(eval_s_32(s2, shift32));
        const uint8_t w10 = static_cast<uint8_t>(eval_s_32(s1, shift32));
        const uint8_t w11 = static_cast<uint8_t>(w10 ^ static_cast<uint8_t>(kLocalTower.s_basis[s1][s2]));
        const uint8_t w00 = static_cast<uint8_t>(eval_s_32(s0, shift32));
        const uint8_t w01 = static_cast<uint8_t>(w00 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]));
        const uint8_t w02 = static_cast<uint8_t>(w00 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s2]));
        const uint8_t w03 = static_cast<uint8_t>(w01 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s2]));
        if (w2 == 0u) {
            gf8_r8_fwd_oop_group<true>(dst + sb, static_cast<size_t>(step) * dst_stride, dst_stride,
                                       src + sb, static_cast<size_t>(step) * src_stride, src_stride,
                                       step, w2, w10, w11, w00, w01, w02, w03, len);
        } else {
            gf8_r8_fwd_oop_group<false>(dst + sb, static_cast<size_t>(step) * dst_stride,
                                        dst_stride, src + sb,
                                        static_cast<size_t>(step) * src_stride, src_stride, step,
                                        w2, w10, w11, w00, w01, w02, w03, len);
        }
    } else if (pass_stages == 2u && log_n >= 2u) {
        const uint32_t s1 = log_n - 1u;
        const uint32_t s0 = log_n - 2u;
        const uint32_t step = uint32_t{1u} << s0;
        const uint8_t w1 = static_cast<uint8_t>(eval_s_32(s1, shift32));
        const uint8_t w00 = static_cast<uint8_t>(eval_s_32(s0, shift32));
        const uint8_t w01 = static_cast<uint8_t>(w00 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]));
        if (w1 == 0u) {
            gf8_r4_fwd_oop_group<true>(dst + sb, static_cast<size_t>(step) * dst_stride, dst_stride,
                                       src + sb, static_cast<size_t>(step) * src_stride, src_stride,
                                       step, w1, w00, w01, len);
        } else {
            gf8_r4_fwd_oop_group<false>(dst + sb, static_cast<size_t>(step) * dst_stride,
                                        dst_stride, src + sb,
                                        static_cast<size_t>(step) * src_stride, src_stride, step,
                                        w1, w00, w01, len);
        }
    } else {
        const uint32_t s0 = log_n - 1u;
        const uint32_t half = uint32_t{1u} << s0;
        const uint8_t w = static_cast<uint8_t>(eval_s_32(s0, shift32));
        for (uint32_t j = 0u; j < half; ++j) {
            gfni512_bfly_r2_fwd_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                        dst + static_cast<size_t>(j + half) * dst_stride + sb,
                                        src + static_cast<size_t>(j) * src_stride + sb,
                                        src + static_cast<size_t>(j + half) * src_stride + sb, w,
                                        len);
        }
    }
}

void gf16_top_oop_pass(uint8_t* dp0,
                       uint8_t* dp1,
                       size_t dst_stride,
                       const uint8_t* sp0,
                       const uint8_t* sp1,
                       size_t src_stride,
                       uint32_t log_n,
                       uint32_t pass_stages,
                       uint32_t shift32,
                       size_t sb,
                       size_t len) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32) return;
    if (pass_stages == 2u && log_n >= 2u) {
        const uint32_t s1 = log_n - 1u;
        const uint32_t s0 = log_n - 2u;
        const uint32_t step = uint32_t{1u} << s0;
        const uint16_t w1 = static_cast<uint16_t>(eval_s_32(s1, shift32));
        const uint16_t w00 = static_cast<uint16_t>(eval_s_32(s0, shift32));
        const uint16_t w01 =
            static_cast<uint16_t>(w00 ^ static_cast<uint16_t>(kLocalTower.s_basis[s0][s1]));
        const Tw16Bytes tw[3] = {make_tw16_bytes(w1), make_tw16_bytes(w00), make_tw16_bytes(w01)};
        if (w1 == 0u) {
            gf16_r4_fwd_oop_group<true, false>(dp0 + sb, dp1 + sb,
                                               static_cast<size_t>(step) * dst_stride, dst_stride,
                                               sp0 + sb, sp1 + sb,
                                               static_cast<size_t>(step) * src_stride, src_stride,
                                               step, tw, len);
        } else if ((w1 >> 8u) == 0u) {
            gf16_r4_fwd_oop_group<false, true>(dp0 + sb, dp1 + sb,
                                               static_cast<size_t>(step) * dst_stride, dst_stride,
                                               sp0 + sb, sp1 + sb,
                                               static_cast<size_t>(step) * src_stride, src_stride,
                                               step, tw, len);
        } else {
            gf16_r4_fwd_oop_group<false, false>(dp0 + sb, dp1 + sb,
                                                static_cast<size_t>(step) * dst_stride, dst_stride,
                                                sp0 + sb, sp1 + sb,
                                                static_cast<size_t>(step) * src_stride, src_stride,
                                                step, tw, len);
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
            gfni512_bfly_r2_fwd_oop_gf16(dp0 + odx, dp1 + odx, dp0 + ody, dp1 + ody, sp0 + osx,
                                         sp1 + osx, sp0 + osy, sp1 + osy, w, len);
        }
    }
}

// ============================================================================
// 5. Subfield-Collapsed Stage Drivers & Full LCH / PhiLCH Transforms
// ============================================================================

void phi16_stage_range_fwd_slab(const PlaneSlab& slab,
                                uint32_t dim,
                                uint32_t st_lo,
                                uint32_t st_hi,
                                uint32_t shift32,
                                size_t sb,
                                size_t len) noexcept {
    const uint32_t num_rows = uint32_t{1u} << dim;
    int32_t cur = static_cast<int32_t>(st_hi);
    const int32_t lo = static_cast<int32_t>(st_lo);
    while (cur >= lo) {
        const Tier t = stage_tier_32(static_cast<uint32_t>(cur), shift32, dim);
        int32_t run_lo = cur;
        while (run_lo > lo &&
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
                                 static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur), shift32,
                                 sb, len);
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
    const int32_t lo = static_cast<int32_t>(st_lo);
    while (cur >= lo) {
        const Tier t = stage_tier_32(static_cast<uint32_t>(cur), shift32, dim);
        int32_t run_lo = cur;
        while (run_lo > lo &&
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
                                 static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur), shift32,
                                 sb, len);
            gf16_stages_fwd_slab(slab.p[2], slab.p[3], slab.row_stride, num_rows,
                                 static_cast<uint32_t>(run_lo), static_cast<uint32_t>(cur), shift32,
                                 sb, len);
        } else {
            gf32_stages_fwd_slab(slab, num_rows, static_cast<uint32_t>(run_lo),
                                 static_cast<uint32_t>(cur), shift32, sb, len);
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
            gf32_stages_inv_slab(slab, num_rows, cur, run_hi, shift32, sb, len);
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
    if (log_n <= 6u) {
        gf8_stages_fwd_slab(p0, row_stride, n, 0u, log_n - 1u, static_cast<uint32_t>(shift), sb,
                            len);
        return;
    }
    // Depth-first L2/L1d tiling: stages (log_n-1..5) -> 32-row sub-blocks running R8(4,3,2) + R4(1,0)
    gf8_stages_fwd_slab(p0, row_stride, n, 5u, log_n - 1u, static_cast<uint32_t>(shift), sb, len);
    for (uint32_t blk5 = 0u; blk5 < n; blk5 += 32u) {
        const uint8_t sh5 = static_cast<uint8_t>(shift ^ kLocalGf8.omega8[blk5]);
        uint8_t* b5 = p0 + static_cast<size_t>(blk5) * row_stride;
        gf8_stages_fwd_slab(b5, row_stride, 32u, 0u, 4u, static_cast<uint32_t>(sh5), sb, len);
    }
}

void ifft_gf8_slab(uint8_t* p0,
                   size_t row_stride,
                   uint32_t log_n,
                   uint8_t shift,
                   size_t sb,
                   size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n <= 6u) {
        gf8_stages_inv_slab(p0, row_stride, n, 0u, log_n - 1u, static_cast<uint32_t>(shift), sb,
                            len);
        return;
    }
    for (uint32_t blk5 = 0u; blk5 < n; blk5 += 32u) {
        const uint8_t sh5 = static_cast<uint8_t>(shift ^ kLocalGf8.omega8[blk5]);
        uint8_t* b5 = p0 + static_cast<size_t>(blk5) * row_stride;
        gf8_stages_inv_slab(b5, row_stride, 32u, 0u, 4u, static_cast<uint32_t>(sh5), sb, len);
    }
    gf8_stages_inv_slab(p0, row_stride, n, 5u, log_n - 1u, static_cast<uint32_t>(shift), sb, len);
}

void fft_gf16_slab(const PlaneSlab& slab,
                   uint32_t log_n,
                   uint16_t shift,
                   size_t sb,
                   size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    if (log_n <= 8u) {
        // Full 8-stage fusion across stage-4 boundary (256 rows fit easily in 1 MiB L2).
        phi16_stage_range_fwd_slab(slab, log_n, 0u, log_n - 1u, shift32, sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    phi16_stage_range_fwd_slab(slab, log_n, 8u, log_n - 1u, shift32, sb, len);
    for (uint32_t blk = 0u; blk < n; blk += 256u) {
        const uint16_t sub_shift =
            static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
        phi16_stage_range_fwd_slab(slab_off(slab, blk), 8u, 0u, 7u,
                                   static_cast<uint32_t>(sub_shift), sb, len);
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
        const uint16_t sub_shift =
            static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
        phi16_stage_range_inv_slab(slab_off(slab, blk), 8u, 0u, 7u,
                                   static_cast<uint32_t>(sub_shift), sb, len);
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
    const uint32_t split = (log_n > 16u) ? 16u : ((log_n > 12u) ? 12u : 8u);
    phi32_stage_range_fwd_slab(slab, log_n, split, log_n - 1u, shift, sb, len);
    const uint32_t blk_step = uint32_t{1u} << split;
    for (uint32_t blk = 0u; blk < n; blk += blk_step) {
        fft_gf32_slab(slab_off(slab, blk), split, shift ^ local_omega32(blk), sb, len);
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
    const uint32_t split = (log_n > 16u) ? 16u : ((log_n > 12u) ? 12u : 8u);
    const uint32_t blk_step = uint32_t{1u} << split;
    for (uint32_t blk = 0u; blk < n; blk += blk_step) {
        ifft_gf32_slab(slab_off(slab, blk), split, shift ^ local_omega32(blk), sb, len);
    }
    phi32_stage_range_inv_slab(slab, log_n, split, log_n - 1u, shift, sb, len);
}

// Zero-copy out-of-place forward FFT slabs (fuses src -> dst into the top R8/R4/R2 pass!).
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
        for (uint32_t blk5 = 0u; blk5 < n; blk5 += 32u) {
            const uint8_t sh5 = static_cast<uint8_t>(shift ^ kLocalGf8.omega8[blk5]);
            gf8_stages_fwd_slab(dst + static_cast<size_t>(blk5) * dst_stride, dst_stride, 32u, 0u,
                                4u, static_cast<uint32_t>(sh5), sb, len);
        }
        return;
    }
    const uint32_t pass = (log_n >= 3u && log_n != 4u) ? 3u : (log_n >= 2u ? 2u : 1u);
    gf8_top_oop_pass(dst, dst_stride, src, src_stride, log_n, pass, shift32, sb, len);
    if (log_n > pass) {
        gf8_stages_fwd_slab(dst, dst_stride, n, 0u, log_n - pass - 1u, shift32, sb, len);
    }
}

void fft_gf16_oop_slab(const PlaneSlab& dst,
                       const ConstPlaneSlab& src,
                       uint32_t log_n,
                       uint16_t shift,
                       size_t sb,
                       size_t len) noexcept {
    if (dst.p[0] == src.p[0] && dst.p[1] == src.p[1] && dst.row_stride == src.row_stride) {
        fft_gf16_slab(dst, log_n, shift, sb, len);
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
        const uint32_t top_cnt = log_n - 8u;
        const uint32_t pass = (top_cnt >= 3u && top_cnt != 4u) ? 3u : (top_cnt >= 2u ? 2u : 1u);
        for (uint32_t q = 0u; q < 2u; ++q) {
            gf8_top_oop_pass(dst.p[q], dst.row_stride, src.p[q], src.row_stride, log_n, pass,
                             shift32, sb, len);
            if (log_n - pass > 8u) {
                gf8_stages_fwd_slab(dst.p[q], dst.row_stride, n, 8u, log_n - pass - 1u, shift32, sb,
                                    len);
            }
        }
        for (uint32_t blk = 0u; blk < n; blk += 256u) {
            const uint16_t sub_shift =
                static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
            phi16_stage_range_fwd_slab(slab_off(dst, blk), 8u, 0u, 7u,
                                       static_cast<uint32_t>(sub_shift), sb, len);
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
        fft_gf32_slab(dst, log_n, shift, sb, len);
        return;
    }
    if (log_n == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) safe_copy(dst.p[q] + sb, src.p[q] + sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t split = (log_n > 16u) ? 16u : ((log_n > 12u) ? 12u : (log_n > 8u ? 8u : 0u));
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
        for (uint32_t q = 0u; q < 4u; ++q) {
            gf8_top_oop_pass(dst.p[q], dst.row_stride, src.p[q], src.row_stride, log_n, pass, shift,
                             sb, len);
        }
    } else if (t == Tier::Tier16) {
        pass = (run_len >= 2u) ? 2u : 1u;
        gf16_top_oop_pass(dst.p[0], dst.p[1], dst.row_stride, src.p[0], src.p[1], src.row_stride,
                          log_n, pass, shift, sb, len);
        gf16_top_oop_pass(dst.p[2], dst.p[3], dst.row_stride, src.p[2], src.p[3], src.row_stride,
                          log_n, pass, shift, sb, len);
    } else if (run_len >= 2u) {
        // Tier32 top two stages fused out-of-place (single block: g = 0 twiddles).
        pass = 2u;
        const uint32_t s1 = st_hi;
        const uint32_t s0 = st_hi - 1u;
        const uint32_t w1 = eval_s_32(s1, shift);
        const uint32_t w00 = eval_s_32(s0, shift);
        const uint32_t w01 = w00 ^ kLocalTower.s_basis[s0][s1];
        const Tw32Bytes tw[3] = {make_tw32_bytes(w1), make_tw32_bytes(w00), make_tw32_bytes(w01)};
        const uint32_t quarter = n >> 2u;
        switch (classify_tw32(w1)) {
            case Tw32Kind::ImaginaryV:
                gf32_r4_fwd_oop_group<Tw32Kind::ImaginaryV>(&dst, &src, quarter, tw, sb, len);
                break;
            case Tw32Kind::DiagonalV:
                gf32_r4_fwd_oop_group<Tw32Kind::DiagonalV>(&dst, &src, quarter, tw, sb, len);
                break;
            default:  // Tier32 top-stage w1 always has v-bits; General is exact for any w1.
                gf32_r4_fwd_oop_group<Tw32Kind::General>(&dst, &src, quarter, tw, sb, len);
                break;
        }
    } else {
        // Tier32 single top stage: w has v-bits (else this stage would be Tier8/16), pack it once.
        gf32_top_r2_fwd_oop_rows(dst, src, n >> 1u, eval_s_32(st_hi, shift), sb, len);
    }
    if (log_n - pass > split) {
        phi32_stage_range_fwd_slab(dst, log_n, split, log_n - pass - 1u, shift, sb, len);
    }
    if (split > 0u) {
        const uint32_t blk_step = uint32_t{1u} << split;
        for (uint32_t blk = 0u; blk < n; blk += blk_step) {
            fft_gf32_slab(slab_off(dst, blk), split, shift ^ local_omega32(blk), sb, len);
        }
    }
}

void gfni512_fft_gf8(uint8_t* p0,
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

void gfni512_ifft_gf8(uint8_t* p0,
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

void gfni512_fft_gf16(PlaneSlab slab,
                      uint32_t log_n,
                      uint16_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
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
    // 3-level cache hierarchy: L3 super-slab -> top pure-GF8 L2 slabs per plane -> 256-row L2/L1d blocks!
    const size_t l3_step = choose_l3_slab_bytes(n, 2u);
    const size_t top_step = choose_slab_bytes(n, 1u);
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (uint32_t q = 0u; q < 2u; ++q) {
            for (size_t sb = l3_sb; sb < l3_end;) {
                const size_t len = min_sz(top_step, l3_end - sb);
                gf8_stages_fwd_slab(slab.p[q], slab.row_stride, n, 8u, log_n - 1u, shift32, sb,
                                    len);
                sb += len;
            }
        }
        for (uint32_t blk = 0u; blk < n; blk += 256u) {
            const uint16_t sub_shift =
                static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
            gfni512_fft_gf16(slab_off(slab, blk), 8u, sub_shift, l3_sb, l3_end);
        }
        l3_sb = l3_end;
    }
}

void gfni512_ifft_gf16(PlaneSlab slab,
                       uint32_t log_n,
                       uint16_t shift,
                       size_t byte_begin,
                       size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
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
    const size_t l3_step = choose_l3_slab_bytes(n, 2u);
    const size_t top_step = choose_slab_bytes(n, 1u);
    const uint32_t shift32 = static_cast<uint32_t>(shift);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (uint32_t blk = 0u; blk < n; blk += 256u) {
            const uint16_t sub_shift =
                static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(blk)));
            gfni512_ifft_gf16(slab_off(slab, blk), 8u, sub_shift, l3_sb, l3_end);
        }
        for (uint32_t q = 0u; q < 2u; ++q) {
            for (size_t sb = l3_sb; sb < l3_end;) {
                const size_t len = min_sz(top_step, l3_end - sb);
                gf8_stages_inv_slab(slab.p[q], slab.row_stride, n, 8u, log_n - 1u, shift32, sb,
                                    len);
                sb += len;
            }
        }
        l3_sb = l3_end;
    }
}

void gfni512_fft_gf32(PlaneSlab slab,
                      uint32_t log_n,
                      uint32_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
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
    const uint32_t split = (log_n > 16u) ? 16u : ((log_n > 12u) ? 12u : 8u);
    const uint32_t blk_step = uint32_t{1u} << split;
    const size_t l3_step = choose_l3_slab_bytes(n, 4u);
    const size_t top_step = choose_slab_bytes(n, 4u);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (size_t sb = l3_sb; sb < l3_end;) {
            const size_t len = min_sz(top_step, l3_end - sb);
            phi32_stage_range_fwd_slab(slab, log_n, split, log_n - 1u, shift, sb, len);
            sb += len;
        }
        for (uint32_t blk = 0u; blk < n; blk += blk_step) {
            const uint32_t sub_shift = shift ^ local_omega32(blk);
            gfni512_fft_gf32(slab_off(slab, blk), split, sub_shift, l3_sb, l3_end);
        }
        l3_sb = l3_end;
    }
}

void gfni512_ifft_gf32(PlaneSlab slab,
                       uint32_t log_n,
                       uint32_t shift,
                       size_t byte_begin,
                       size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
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
    const uint32_t split = (log_n > 16u) ? 16u : ((log_n > 12u) ? 12u : 8u);
    const uint32_t blk_step = uint32_t{1u} << split;
    const size_t l3_step = choose_l3_slab_bytes(n, 4u);
    const size_t top_step = choose_slab_bytes(n, 4u);
    for (size_t l3_sb = byte_begin; l3_sb < byte_end;) {
        const size_t l3_end = l3_sb + min_sz(l3_step, byte_end - l3_sb);
        for (uint32_t blk = 0u; blk < n; blk += blk_step) {
            const uint32_t sub_shift = shift ^ local_omega32(blk);
            gfni512_ifft_gf32(slab_off(slab, blk), split, sub_shift, l3_sb, l3_end);
        }
        for (size_t sb = l3_sb; sb < l3_end;) {
            const size_t len = min_sz(top_step, l3_end - sb);
            phi32_stage_range_inv_slab(slab, log_n, split, log_n - 1u, shift, sb, len);
            sb += len;
        }
        l3_sb = l3_end;
    }
}

// ============================================================================
// 6. Input-Pruned Inverse LCH / PhiLCH Transforms (Zero-Subtree + Dense Handoff)
// ============================================================================

CHEETAH_FORCE_INLINE uint32_t popcnt64_local(uint64_t x) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

CHEETAH_FORCE_INLINE uint32_t count_active_range(uint32_t base,
                                                 uint32_t count,
                                                 uint32_t valid_count,
                                                 const uint8_t* active_mask) noexcept {
    if (base >= valid_count) return 0u;
    const uint32_t lim = min_u32(count, valid_count - base);
    if (active_mask == nullptr) return lim;
    const uint8_t* p = active_mask + base;
    const __m512i z = _mm512_setzero_si512();
    uint32_t active = 0u;
    uint32_t i = 0u;
    for (; lim - i >= 64u; i += 64u) {
        const __mmask64 nz = _mm512_cmpneq_epu8_mask(_mm512_loadu_si512(p + i), z);
        active += popcnt64_local(static_cast<uint64_t>(nz));
    }
    const uint32_t rem = lim - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __mmask64 nz = _mm512_mask_cmpneq_epu8_mask(m, _mm512_maskz_loadu_epi8(m, p + i), z);
        active += popcnt64_local(static_cast<uint64_t>(nz));
    }
    return active;
}

bool ifft_pruned_gf8_rec(uint8_t* p0,
                         size_t row_stride,
                         uint32_t base,
                         uint32_t log_n,
                         uint8_t shift,
                         uint32_t valid_count,
                         const uint8_t* active_mask,
                         uint32_t known_act,
                         uint32_t pre_lo,
                         size_t sb,
                         size_t len) noexcept {
    if (known_act == 0u) return false;
    const uint32_t n = uint32_t{1u} << log_n;
    if (known_act == n) {
        ifft_gf8_slab(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
                      len);
        return true;
    }
    const uint32_t valid_in_node = (base < valid_count) ? min_u32(n, valid_count - base) : 0u;
    if (known_act == valid_in_node) active_mask = nullptr;
    const uint32_t half = n >> 1u;
    const uint32_t lo_act =
        (pre_lo != UINT32_MAX)
            ? pre_lo
            : ((active_mask == nullptr || valid_count <= base + half)
                   ? min_u32(half, known_act)
                   : count_active_range(base, half, valid_count, active_mask));
    const uint32_t hi_act = known_act - lo_act;
    const uint32_t min_half =
        ((lo_act == half || hi_act == half) && n > 256u) ? ((half * 3u) >> 2u) : (half >> 3u);
    if (n >= 16u && (n - valid_in_node) < 256u && known_act * 4u >= n && lo_act >= min_half &&
        hi_act >= min_half) {
        if (active_mask == nullptr) {
            for (uint32_t r = valid_in_node; r < n; ++r) {
                std::memset(p0 + static_cast<size_t>(base + r) * row_stride + sb, 0, len);
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t row = base + r;
                if (row >= valid_count || active_mask[row] == 0u) {
                    std::memset(p0 + static_cast<size_t>(row) * row_stride + sb, 0, len);
                }
            }
        }
        ifft_gf8_slab(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
                      len);
        return true;
    }
    const uint32_t st = log_n - 1u;
    const bool lo_nz = (lo_act > 0u)
                           ? ifft_pruned_gf8_rec(p0, row_stride, base, st, shift, valid_count,
                                                 active_mask, lo_act, UINT32_MAX, sb, len)
                           : false;
    const bool hi_nz =
        (hi_act > 0u)
            ? ifft_pruned_gf8_rec(
                  p0, row_stride, base + half, st,
                  static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st])),
                  valid_count, active_mask, hi_act, UINT32_MAX, sb, len)
            : false;
    if (!lo_nz && !hi_nz) return false;
    const uint8_t w = static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (lo_nz && !hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            gfni512_r2_inv_zero_hi_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                       p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                       w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            gfni512_scale_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                              p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            gfni512_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                    p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w,
                                    len);
        }
    }
    return true;
}

void gfni512_ifft_pruned_gf8(uint8_t* p0,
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
    const uint32_t half0 = n >> 1u;
    const uint32_t root_lo = (log_n > 0u) ? count_active_range(0u, half0, vc, active_mask) : 0u;
    const uint32_t root_hi = (log_n > 0u) ? count_active_range(half0, half0, vc, active_mask)
                                          : count_active_range(0u, 1u, vc, active_mask);
    const uint32_t active = root_lo + root_hi;
    if (active == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            std::memset(p0 + static_cast<size_t>(r) * row_stride + byte_begin, 0, nbytes);
        }
        return;
    }
    if (active == n) {
        gfni512_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        (void)ifft_pruned_gf8_rec(p0, row_stride, 0u, log_n, shift, vc, active_mask, active,
                                  root_lo, sb, len);
        sb += len;
    }
}

bool ifft_pruned_gf16_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint16_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t known_act,
                          uint32_t pre_lo,
                          size_t sb,
                          size_t len) noexcept {
    if (known_act == 0u) return false;
    const uint32_t n = uint32_t{1u} << log_n;
    if (known_act == n) {
        ifft_gf16_slab(slab_off(slab, base), log_n, shift, sb, len);
        return true;
    }
    const uint32_t valid_in_node = (base < valid_count) ? min_u32(n, valid_count - base) : 0u;
    if (known_act == valid_in_node) active_mask = nullptr;
    const uint32_t half = n >> 1u;
    const uint32_t lo_act =
        (pre_lo != UINT32_MAX)
            ? pre_lo
            : ((active_mask == nullptr || valid_count <= base + half)
                   ? min_u32(half, known_act)
                   : count_active_range(base, half, valid_count, active_mask));
    const uint32_t hi_act = known_act - lo_act;
    const uint32_t min_half =
        ((lo_act == half || hi_act == half) && n > 256u) ? ((half * 3u) >> 2u) : (half >> 3u);
    if (n >= 16u && (n - valid_in_node) < 256u && known_act * 4u >= n && lo_act >= min_half &&
        hi_act >= min_half) {
        if (active_mask == nullptr) {
            for (uint32_t r = valid_in_node; r < n; ++r) {
                const size_t off = static_cast<size_t>(base + r) * slab.row_stride + sb;
                std::memset(slab.p[0] + off, 0, len);
                std::memset(slab.p[1] + off, 0, len);
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t row = base + r;
                if (row >= valid_count || active_mask[row] == 0u) {
                    const size_t off = static_cast<size_t>(row) * slab.row_stride + sb;
                    std::memset(slab.p[0] + off, 0, len);
                    std::memset(slab.p[1] + off, 0, len);
                }
            }
        }
        ifft_gf16_slab(slab_off(slab, base), log_n, shift, sb, len);
        return true;
    }
    const uint32_t st = log_n - 1u;
    const bool lo_nz = (lo_act > 0u)
                           ? ifft_pruned_gf16_rec(slab, base, st, shift, valid_count, active_mask,
                                                  lo_act, UINT32_MAX, sb, len)
                           : false;
    const bool hi_nz =
        (hi_act > 0u)
            ? ifft_pruned_gf16_rec(
                  slab, base + half, st,
                  static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st])),
                  valid_count, active_mask, hi_act, UINT32_MAX, sb, len)
            : false;
    if (!lo_nz && !hi_nz) return false;
    const uint16_t w = static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (lo_nz && !hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            gfni512_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                        slab.p[1] + oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            gfni512_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                               len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            gfni512_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                     slab.p[1] + oy, w, len);
        }
    }
    return true;
}

void gfni512_ifft_pruned_gf16(PlaneSlab slab,
                              uint32_t log_n,
                              uint16_t shift,
                              uint32_t valid_count,
                              const uint8_t* active_mask,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (log_n > 16u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    const uint32_t half0 = n >> 1u;
    const uint32_t root_lo = (log_n > 0u) ? count_active_range(0u, half0, vc, active_mask) : 0u;
    const uint32_t root_hi = (log_n > 0u) ? count_active_range(half0, half0, vc, active_mask)
                                          : count_active_range(0u, 1u, vc, active_mask);
    const uint32_t active = root_lo + root_hi;
    if (active == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            std::memset(slab.p[0] + off, 0, nbytes);
            std::memset(slab.p[1] + off, 0, nbytes);
        }
        return;
    }
    if (active == n) {
        gfni512_ifft_gf16(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 2u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        (void)ifft_pruned_gf16_rec(slab, 0u, log_n, shift, vc, active_mask, active, root_lo, sb,
                                   len);
        sb += len;
    }
}

bool ifft_pruned_gf32_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint32_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t known_act,
                          uint32_t pre_lo,
                          size_t sb,
                          size_t len) noexcept {
    if (known_act == 0u) return false;
    const uint32_t n = uint32_t{1u} << log_n;
    if (known_act == n) {
        ifft_gf32_slab(slab_off(slab, base), log_n, shift, sb, len);
        return true;
    }
    const uint32_t valid_in_node = (base < valid_count) ? min_u32(n, valid_count - base) : 0u;
    if (known_act == valid_in_node) active_mask = nullptr;
    const uint32_t half = n >> 1u;
    const uint32_t lo_act =
        (pre_lo != UINT32_MAX)
            ? pre_lo
            : ((active_mask == nullptr || valid_count <= base + half)
                   ? min_u32(half, known_act)
                   : count_active_range(base, half, valid_count, active_mask));
    const uint32_t hi_act = known_act - lo_act;
    const uint32_t min_half =
        ((lo_act == half || hi_act == half) && n > 256u) ? ((half * 3u) >> 2u) : (half >> 3u);
    if (n >= 16u && (n - valid_in_node) < 256u && known_act * 4u >= n && lo_act >= min_half &&
        hi_act >= min_half) {
        if (active_mask == nullptr) {
            for (uint32_t r = valid_in_node; r < n; ++r) {
                const size_t off = static_cast<size_t>(base + r) * slab.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + off, 0, len);
            }
        } else {
            for (uint32_t r = 0u; r < n; ++r) {
                const uint32_t row = base + r;
                if (row >= valid_count || active_mask[row] == 0u) {
                    const size_t off = static_cast<size_t>(row) * slab.row_stride + sb;
                    for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + off, 0, len);
                }
            }
        }
        ifft_gf32_slab(slab_off(slab, base), log_n, shift, sb, len);
        return true;
    }
    const uint32_t st = log_n - 1u;
    const bool lo_nz = (lo_act > 0u)
                           ? ifft_pruned_gf32_rec(slab, base, st, shift, valid_count, active_mask,
                                                  lo_act, UINT32_MAX, sb, len)
                           : false;
    const bool hi_nz = (hi_act > 0u)
                           ? ifft_pruned_gf32_rec(slab, base + half, st,
                                                  shift ^ kLocalTower.basis[st], valid_count,
                                                  active_mask, hi_act, UINT32_MAX, sb, len)
                           : false;
    if (!lo_nz && !hi_nz) return false;
    const uint32_t w = eval_s_32(st, shift);
    if (lo_nz && !hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            gfni512_r2_inv_zero_hi_gf32_slab(slab, ox, oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            gfni512_scale_gf32_impl(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox,
                                    slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy,
                                    w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            gfni512_bfly_r2_inv_gf32_impl(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                          slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                          slab.p[2] + oy, slab.p[3] + oy, w, len);
        }
    }
    return true;
}

void gfni512_ifft_pruned_gf32(PlaneSlab slab,
                              uint32_t log_n,
                              uint32_t shift,
                              uint32_t valid_count,
                              const uint8_t* active_mask,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    const uint32_t half0 = n >> 1u;
    const uint32_t root_lo = (log_n > 0u) ? count_active_range(0u, half0, vc, active_mask) : 0u;
    const uint32_t root_hi = (log_n > 0u) ? count_active_range(half0, half0, vc, active_mask)
                                          : count_active_range(0u, 1u, vc, active_mask);
    const uint32_t active = root_lo + root_hi;
    if (active == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + off, 0, nbytes);
        }
        return;
    }
    if (active == n) {
        gfni512_ifft_gf32(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 4u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        (void)ifft_pruned_gf32_rec(slab, 0u, log_n, shift, vc, active_mask, active, root_lo, sb,
                                   len);
        sb += len;
    }
}

// ============================================================================
// 7a. w^1 Subtree-Skipping Aligned Sub-Coset Output-Pruned FFT
// ============================================================================

void gfni512_fft_subcoset_gf8(uint8_t* dst,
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
                gf8_r4_quarter_oop_group(dst + sb, dst_stride, (from_src ? src : dst) + sb,
                                         from_src ? src_stride : dst_stride, quarter, w1, w0, len);
                from_src = false;
                st -= 2;
            } else {
                const uint32_t ust = static_cast<uint32_t>(st);
                const uint32_t half = uint32_t{1u} << ust;
                const uint32_t bit = (sub_offset >> ust) & 1u;
                const uint8_t w = static_cast<uint8_t>(eval_s_32(ust, cur_shift) ^ bit);
                if (from_src) {
                    for (uint32_t j = 0u; j < half; ++j) {
                        gfni512_r2_lo_only_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                                   src + static_cast<size_t>(j) * src_stride + sb,
                                                   src + static_cast<size_t>(j + half) * src_stride +
                                                       sb,
                                                   w, len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        gfni512_mul_add_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                            dst + static_cast<size_t>(j + half) * dst_stride + sb,
                                            w, len);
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

void gfni512_fft_subcoset_gf16(PlaneSlab dst,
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
                const ConstPlaneSlab cur_src = from_src ? src : as_cslab(dst);
                gf16_r4_quarter_oop_group(dst.p[0] + sb, dst.p[1] + sb, dst.row_stride,
                                          cur_src.p[0] + sb, cur_src.p[1] + sb, cur_src.row_stride,
                                          quarter, w1, w0, len);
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
                        gfni512_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo,
                                                    src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi,
                                                    w, len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                        const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                        gfni512_mul_add_gf16(dst.p[0] + olo, dst.p[1] + olo, dst.p[0] + ohi,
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
        fft_gf16_slab(dst, sub_log_n, cur_shift, sb, len);
        sb += len;
    }
}

void gfni512_fft_subcoset_gf32(PlaneSlab dst,
                               ConstPlaneSlab src,
                               uint32_t log_n,
                               uint32_t sub_log_n,
                               uint32_t sub_offset,
                               uint32_t shift,
                               size_t byte_begin,
                               size_t byte_end) noexcept {
    if (log_n > kMaxFftDim32 || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    // Note: capping this at choose_l3_slab_bytes (64B at log_n = 16) was measured 10-35% SLOWER on
    // Zen 5 (per-slab recursion + twiddle packing overhead outweighs the L3 footprint), so keep 256B.
    const size_t sb_step = choose_slab_bytes(n, 4u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            fft_gf32_oop_slab(dst, src, log_n, shift, sb, len);
            sb += len;
            continue;
        }
        uint32_t cur_shift = shift;
        int32_t st = static_cast<int32_t>(log_n) - 1;
        bool from_src = true;
        while (st >= static_cast<int32_t>(sub_log_n)) {
            if (st - 1 >= static_cast<int32_t>(sub_log_n)) {
                const uint32_t s1 = static_cast<uint32_t>(st);
                const uint32_t s0 = s1 - 1u;
                const uint32_t b1 = (sub_offset >> s1) & 1u;
                const uint32_t b0 = (sub_offset >> s0) & 1u;
                const uint32_t w1 = eval_s_32(s1, cur_shift) ^ b1;
                const uint32_t sh1 = b1 ? (cur_shift ^ kLocalTower.basis[s1]) : cur_shift;
                const uint32_t w0 = eval_s_32(s0, sh1) ^ b0;
                if (((w1 | w0) >> 16u) == 0u) {
                    cur_shift = b0 ? (sh1 ^ kLocalTower.basis[s0]) : sh1;
                    const uint32_t quarter = uint32_t{1u} << s0;
                    const ConstPlaneSlab cur_src = from_src ? src : as_cslab(dst);
                    const uint16_t w1_16 = static_cast<uint16_t>(w1);
                    const uint16_t w0_16 = static_cast<uint16_t>(w0);
                    gf16_r4_quarter_oop_group(dst.p[0] + sb, dst.p[1] + sb, dst.row_stride,
                                              cur_src.p[0] + sb, cur_src.p[1] + sb,
                                              cur_src.row_stride, quarter, w1_16, w0_16, len);
                    gf16_r4_quarter_oop_group(dst.p[2] + sb, dst.p[3] + sb, dst.row_stride,
                                              cur_src.p[2] + sb, cur_src.p[3] + sb,
                                              cur_src.row_stride, quarter, w1_16, w0_16, len);
                    from_src = false;
                    st -= 2;
                    continue;
                }
            }
            const uint32_t ust = static_cast<uint32_t>(st);
            const uint32_t half = uint32_t{1u} << ust;
            const uint32_t bit = (sub_offset >> ust) & 1u;
            const uint32_t w = eval_s_32(ust, cur_shift) ^ bit;
            if (from_src) {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t od = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
                    const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
                    gfni512_r2_lo_only_oop_gf32_slab(dst, od, src, olo, ohi, w, len);
                }
                from_src = false;
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                    gfni512_mul_add_gf32_impl(dst.p[0] + olo, dst.p[1] + olo, dst.p[2] + olo,
                                              dst.p[3] + olo, dst.p[0] + ohi, dst.p[1] + ohi,
                                              dst.p[2] + ohi, dst.p[3] + ohi, w, len);
                }
            }
            if (bit != 0u) {
                cur_shift ^= kLocalTower.basis[ust];
            }
            st -= 1;
        }
        fft_gf32_slab(dst, sub_log_n, cur_shift, sb, len);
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
    const uint32_t lo_cnt = t_mid - t_beg;
    const uint32_t hi_cnt = t_end - t_mid;
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || (lo_cnt >= min_half && hi_cnt >= min_half && cnt >= ((n + 3u) >> 2u))) {
        fft_gf8_oop_slab(work, work_stride, src, src_stride, log_n, shift, sb, len);
        for (uint32_t k = t_beg; k < t_end; ++k) {
            const uint32_t local_row = targets[k] - base_idx;
            safe_copy(out_targets[k] + sb, work + static_cast<size_t>(local_row) * work_stride + sb,
                      len);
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
            const uint32_t t_q = lower_bound_u32(targets, t_beg, t_end, half_base + quarter);
            if (t_q == t_end || t_q == t_beg) {
                const uint32_t b_lo = (t_q == t_beg) ? 1u : 0u;
                const uint32_t s0 = st - 1u;
                const uint8_t w0 = static_cast<uint8_t>(
                    eval_s_32(s0, static_cast<uint32_t>(shift1)) ^ b_lo);
                const uint8_t shift2 =
                    b_lo ? static_cast<uint8_t>(shift1 ^ static_cast<uint8_t>(kLocalTower.basis[s0]))
                         : shift1;
                gf8_r4_quarter_oop_group(work + sb, work_stride, src + sb, src_stride, quarter, w1,
                                         w0, len);
                fft_targets_gf8_rec(work, work_stride, work, work_stride, s0, shift2,
                                    half_base + (b_lo ? quarter : 0u), targets, t_beg, t_end,
                                    out_targets, sb, len);
                return;
            }
        }
        for (uint32_t j = 0u; j < half; ++j) {
            gfni512_r2_lo_only_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                       src + static_cast<size_t>(j) * src_stride + sb,
                                       src + static_cast<size_t>(j + half) * src_stride + sb, w1,
                                       len);
        }
        fft_targets_gf8_rec(work, work_stride, work, work_stride, st, shift1, half_base, targets,
                            t_beg, t_end, out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            gfni512_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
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

void gfni512_fft_targets_gf8(uint8_t* work,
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
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    const uint32_t lo_cnt = t_mid - t_beg;
    const uint32_t hi_cnt = t_end - t_mid;
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || (lo_cnt >= min_half && hi_cnt >= min_half && cnt >= ((n + 3u) >> 2u))) {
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
            const uint32_t t_q = lower_bound_u32(targets, t_beg, t_end, half_base + quarter);
            if (t_q == t_end || t_q == t_beg) {
                const uint32_t b_lo = (t_q == t_beg) ? 1u : 0u;
                const uint32_t s0 = st - 1u;
                const uint16_t w0 = static_cast<uint16_t>(
                    eval_s_32(s0, static_cast<uint32_t>(shift1)) ^ b_lo);
                const uint16_t shift2 =
                    b_lo ? static_cast<uint16_t>(shift1 ^ static_cast<uint16_t>(kLocalTower.basis[s0]))
                         : shift1;
                gf16_r4_quarter_oop_group(work.p[0] + sb, work.p[1] + sb, work.row_stride,
                                          src.p[0] + sb, src.p[1] + sb, src.row_stride, quarter, w1,
                                          w0, len);
                fft_targets_gf16_rec(work, work_as_c, s0, shift2, half_base + (b_lo ? quarter : 0u),
                                     targets, t_beg, t_end, out_targets, sb, len);
                return;
            }
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            gfni512_r2_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + olo,
                                        src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi, w1, len);
        }
        fft_targets_gf16_rec(work, work_as_c, st, shift1, half_base, targets, t_beg, t_end,
                             out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            gfni512_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
                                         work.p[1] + ody, src.p[0] + osx, src.p[1] + osx,
                                         src.p[0] + osy, src.p[1] + osy, w, len);
        }
        fft_targets_gf16_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_mid,
                             out_targets, sb, len);
        const PlaneSlab work_hi = slab_off(work, half);
        fft_targets_gf16_rec(
            work_hi, as_cslab(work_hi), st,
            static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st])), mid_idx,
            targets, t_mid, t_end, out_targets, sb, len);
    }
}

void gfni512_fft_targets_gf16(PlaneSlab work,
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
    const size_t sb_step = choose_slab_bytes(n, 2u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        fft_targets_gf16_rec(work, src, log_n, shift, 0u, sorted_targets, 0u, num_targets,
                             out_targets, sb, len);
        sb += len;
    }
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
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    const uint32_t lo_cnt = t_mid - t_beg;
    const uint32_t hi_cnt = t_end - t_mid;
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || (lo_cnt >= min_half && hi_cnt >= min_half && cnt >= ((n + 3u) >> 2u))) {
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
        if (st >= 1u) {
            const uint32_t quarter = half >> 1u;
            const uint32_t t_q = lower_bound_u32(targets, t_beg, t_end, half_base + quarter);
            if (t_q == t_end || t_q == t_beg) {
                const uint32_t b_lo = (t_q == t_beg) ? 1u : 0u;
                const uint32_t s0 = st - 1u;
                const uint32_t w0 = eval_s_32(s0, shift1) ^ b_lo;
                if (((w1 | w0) >> 16u) == 0u) {
                    const uint32_t shift2 = b_lo ? (shift1 ^ kLocalTower.basis[s0]) : shift1;
                    const uint16_t w1_16 = static_cast<uint16_t>(w1);
                    const uint16_t w0_16 = static_cast<uint16_t>(w0);
                    gf16_r4_quarter_oop_group(work.p[0] + sb, work.p[1] + sb, work.row_stride,
                                              src.p[0] + sb, src.p[1] + sb, src.row_stride, quarter,
                                              w1_16, w0_16, len);
                    gf16_r4_quarter_oop_group(work.p[2] + sb, work.p[3] + sb, work.row_stride,
                                              src.p[2] + sb, src.p[3] + sb, src.row_stride, quarter,
                                              w1_16, w0_16, len);
                    fft_targets_gf32_rec(work, work_as_c, s0, shift2,
                                         half_base + (b_lo ? quarter : 0u), targets, t_beg, t_end,
                                         out_targets, sb, len);
                    return;
                }
            }
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            gfni512_r2_lo_only_oop_gf32_slab(work, od, src, olo, ohi, w1, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift1, half_base, targets, t_beg, t_end,
                             out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            gfni512_bfly_r2_fwd_oop_gf32_slab(work, odx, ody, src, osx, osy, w, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_mid,
                             out_targets, sb, len);
        const PlaneSlab work_hi = slab_off(work, half);
        fft_targets_gf32_rec(work_hi, as_cslab(work_hi), st, shift ^ kLocalTower.basis[st],
                             mid_idx, targets, t_mid, t_end, out_targets, sb, len);
    }
}

void gfni512_fft_targets_gf32(PlaneSlab work,
                              ConstPlaneSlab src,
                              uint32_t log_n,
                              uint32_t shift,
                              const uint32_t* sorted_targets,
                              uint32_t num_targets,
                              PlaneRows out_targets,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (num_targets == 0u || byte_begin >= byte_end || log_n > kMaxFftDim32) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!validate_sorted_targets(sorted_targets, num_targets, n)) return;
    // Note: capping this at choose_l3_slab_bytes (64B at log_n = 16) was measured 10-35% SLOWER on
    // Zen 5 (per-slab recursion + twiddle packing overhead outweighs the L3 footprint), so keep 256B.
    const size_t sb_step = choose_slab_bytes(n, 4u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        fft_targets_gf32_rec(work, src, log_n, shift, 0u, sorted_targets, 0u, num_targets,
                             out_targets, sb, len);
        sb += len;
    }
}

// ============================================================================
// 8. Online Incremental IFFT Step (ctz(idx + 1) Tournament Tree)
// ============================================================================

void gfni512_ifft_online_step_gf8(uint8_t* p0,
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
                gfni512_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                        p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                        w, len);
            }
        }
        sb += len;
    }
}

void gfni512_ifft_online_step_gf16(PlaneSlab slab,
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
                gfni512_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                         slab.p[1] + oy, w, len);
            }
        }
        sb += len;
    }
}

void gfni512_ifft_online_step_gf32(PlaneSlab slab,
                                   uint32_t idx,
                                   uint32_t max_levels,
                                   uint32_t shift,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= (uint32_t{1u} << kMaxFftDim32)) return;
    const uint32_t cap = min_u32(max_levels, kMaxFftDim32);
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
                gfni512_bfly_r2_inv_gf32_impl(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                              slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                              slab.p[2] + oy, slab.p[3] + oy, w, len);
            }
        }
        sb += len;
    }
}

// ============================================================================
// 9. Zero-Multiply Cache-Oblivious Novel-Basis Formal Derivative (Any `len`)
//    Fused 4/8/16-row single-pass ZMM kernels using `vpternlogd` + __mmask64.
// ============================================================================

CHEETAH_NOINLINE void avx512_deriv_4rows(uint8_t* base,
                                         size_t row_stride,
                                         size_t bytes) noexcept {
    uint8_t* r0 = base;
    uint8_t* r1 = base + row_stride;
    uint8_t* r2 = base + 2u * row_stride;
    uint8_t* r3 = base + 3u * row_stride;
    const __m512i zero = _mm512_setzero_si512();
    size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const __m512i v1 = _mm512_loadu_si512(r1 + i);
        const __m512i v2 = _mm512_loadu_si512(r2 + i);
        const __m512i v3 = _mm512_loadu_si512(r3 + i);
        _mm512_storeu_si512(r0 + i, _mm512_xor_si512(v1, v2));
        _mm512_storeu_si512(r1 + i, v3);
        _mm512_storeu_si512(r2 + i, v3);
        _mm512_storeu_si512(r3 + i, zero);
    }
    const size_t rem = bytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i v1 = _mm512_maskz_loadu_epi8(m, r1 + i);
        const __m512i v2 = _mm512_maskz_loadu_epi8(m, r2 + i);
        const __m512i v3 = _mm512_maskz_loadu_epi8(m, r3 + i);
        _mm512_mask_storeu_epi8(r0 + i, m, _mm512_xor_si512(v1, v2));
        _mm512_mask_storeu_epi8(r1 + i, m, v3);
        _mm512_mask_storeu_epi8(r2 + i, m, v3);
        _mm512_mask_storeu_epi8(r3 + i, m, zero);
    }
}

CHEETAH_NOINLINE void avx512_deriv_8rows(uint8_t* base,
                                         size_t row_stride,
                                         size_t bytes) noexcept {
    uint8_t* b0 = base;
    uint8_t* b4 = base + 4u * row_stride;
    const size_t s1 = row_stride;
    const size_t s2 = 2u * row_stride;
    const size_t s3 = 3u * row_stride;
    const __m512i zero = _mm512_setzero_si512();
    size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        uint8_t* q0 = b0 + i;
        uint8_t* q4 = b4 + i;
        const __m512i v1 = _mm512_loadu_si512(q0 + s1);
        const __m512i v2 = _mm512_loadu_si512(q0 + s2);
        const __m512i v3 = _mm512_loadu_si512(q0 + s3);
        const __m512i v4 = _mm512_loadu_si512(q4);
        const __m512i v5 = _mm512_loadu_si512(q4 + s1);
        const __m512i v6 = _mm512_loadu_si512(q4 + s2);
        const __m512i v7 = _mm512_loadu_si512(q4 + s3);
        _mm512_storeu_si512(q0, zmm_xor3(v1, v2, v4));
        _mm512_storeu_si512(q0 + s1, _mm512_xor_si512(v3, v5));
        _mm512_storeu_si512(q0 + s2, _mm512_xor_si512(v3, v6));
        _mm512_storeu_si512(q0 + s3, v7);
        _mm512_storeu_si512(q4, _mm512_xor_si512(v5, v6));
        _mm512_storeu_si512(q4 + s1, v7);
        _mm512_storeu_si512(q4 + s2, v7);
        _mm512_storeu_si512(q4 + s3, zero);
    }
    const size_t rem = bytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        uint8_t* q0 = b0 + i;
        uint8_t* q4 = b4 + i;
        const __m512i v1 = _mm512_maskz_loadu_epi8(m, q0 + s1);
        const __m512i v2 = _mm512_maskz_loadu_epi8(m, q0 + s2);
        const __m512i v3 = _mm512_maskz_loadu_epi8(m, q0 + s3);
        const __m512i v4 = _mm512_maskz_loadu_epi8(m, q4);
        const __m512i v5 = _mm512_maskz_loadu_epi8(m, q4 + s1);
        const __m512i v6 = _mm512_maskz_loadu_epi8(m, q4 + s2);
        const __m512i v7 = _mm512_maskz_loadu_epi8(m, q4 + s3);
        _mm512_mask_storeu_epi8(q0, m, zmm_xor3(v1, v2, v4));
        _mm512_mask_storeu_epi8(q0 + s1, m, _mm512_xor_si512(v3, v5));
        _mm512_mask_storeu_epi8(q0 + s2, m, _mm512_xor_si512(v3, v6));
        _mm512_mask_storeu_epi8(q0 + s3, m, v7);
        _mm512_mask_storeu_epi8(q4, m, _mm512_xor_si512(v5, v6));
        _mm512_mask_storeu_epi8(q4 + s1, m, v7);
        _mm512_mask_storeu_epi8(q4 + s2, m, v7);
        _mm512_mask_storeu_epi8(q4 + s3, m, zero);
    }
}

struct DerivPartHi {
    const uint8_t* ptr;
    uint32_t tail_rows;
};

// Single-pass 16-row register-blocked ascending deriv + high-block (and optional partial
// high-block) XOR accumulation. Peak ~20 live ZMMs (16 accumulators + 4 high-block loads)
// -> 0 ZMM spills, strictly 1 store per row (even for irregular non-multiple-of-16 lengths)!
// PartMode: 0 = no partial high block, 1 = tail_rows == 1 (e.g. len == T+1), 2 = tail_rows in [2,15].
template <int PartMode>
CHEETAH_NOINLINE void avx512_deriv_16rows_accum_impl(uint8_t* base,
                                                     size_t row_stride,
                                                     const uint8_t* const* hi_ptrs,
                                                     uint32_t n_hi,
                                                     const DerivPartHi* part,
                                                     size_t bytes) noexcept {
    const size_t s1 = row_stride;
    const size_t s2 = 2u * row_stride;
    const size_t s3 = 3u * row_stride;
    const size_t s4 = 4u * row_stride;
    const uint8_t* pr[15];
    uint64_t pm[15];
    if constexpr (PartMode == 2) {
        const uint8_t* pbase = part->ptr;
        const uint32_t tr = part->tail_rows;
        for (uint32_t r = 0u; r < 15u; ++r) {
            const bool ok = (r < tr);
            pr[r] = ok ? (pbase + static_cast<size_t>(r) * row_stride) : pbase;
            pm[r] = ok ? ~uint64_t{0ull} : uint64_t{0ull};
        }
    }
    size_t i = 0u;
    for (; bytes - i >= 64u; i += 64u) {
        const uint8_t* q0 = base + i;
        const uint8_t* q4 = q0 + s4;
        const uint8_t* q8 = q4 + s4;
        const uint8_t* q12 = q8 + s4;
        const __m512i v1 = _mm512_loadu_si512(q0 + s1);
        const __m512i v2 = _mm512_loadu_si512(q0 + s2);
        const __m512i v4 = _mm512_loadu_si512(q4);
        const __m512i v8 = _mm512_loadu_si512(q8);
        __m512i d0 = zmm_xor3(_mm512_xor_epi64(v1, v2), v4, v8);

        const __m512i v3 = _mm512_loadu_si512(q0 + s3);
        const __m512i v5 = _mm512_loadu_si512(q4 + s1);
        const __m512i v6 = _mm512_loadu_si512(q4 + s2);
        const __m512i v9 = _mm512_loadu_si512(q8 + s1);
        const __m512i v10 = _mm512_loadu_si512(q8 + s2);
        __m512i d1 = zmm_xor3(v3, v5, v9);
        __m512i d2 = zmm_xor3(v3, v6, v10);
        const __m512i v12 = _mm512_loadu_si512(q12);
        __m512i d4 = zmm_xor3(v5, v6, v12);
        __m512i d8 = zmm_xor3(v9, v10, v12);

        const __m512i v7 = _mm512_loadu_si512(q4 + s3);
        const __m512i v11 = _mm512_loadu_si512(q8 + s3);
        const __m512i v13 = _mm512_loadu_si512(q12 + s1);
        const __m512i v14 = _mm512_loadu_si512(q12 + s2);
        const __m512i v15 = _mm512_loadu_si512(q12 + s3);
        __m512i d3 = _mm512_xor_epi64(v7, v11);
        __m512i d5 = _mm512_xor_epi64(v7, v13);
        __m512i d6 = _mm512_xor_epi64(v7, v14);
        __m512i d9 = _mm512_xor_epi64(v11, v13);
        __m512i d10 = _mm512_xor_epi64(v11, v14);
        __m512i d12 = _mm512_xor_epi64(v13, v14);
        __m512i d7 = v15;
        __m512i d11 = v15;
        __m512i d13 = v15;
        __m512i d14 = v15;
        __m512i d15 = _mm512_setzero_si512();

        uint32_t h = 0u;
        for (; h + 2u <= n_hi; h += 2u) {
            const uint8_t* a = hi_ptrs[h] + i;
            const uint8_t* b = hi_ptrs[h + 1u] + i;
            d0 = zmm_xor3(d0, _mm512_loadu_si512(a), _mm512_loadu_si512(b));
            d1 = zmm_xor3(d1, _mm512_loadu_si512(a + s1), _mm512_loadu_si512(b + s1));
            d2 = zmm_xor3(d2, _mm512_loadu_si512(a + s2), _mm512_loadu_si512(b + s2));
            d3 = zmm_xor3(d3, _mm512_loadu_si512(a + s3), _mm512_loadu_si512(b + s3));
            a += s4;
            b += s4;
            d4 = zmm_xor3(d4, _mm512_loadu_si512(a), _mm512_loadu_si512(b));
            d5 = zmm_xor3(d5, _mm512_loadu_si512(a + s1), _mm512_loadu_si512(b + s1));
            d6 = zmm_xor3(d6, _mm512_loadu_si512(a + s2), _mm512_loadu_si512(b + s2));
            d7 = zmm_xor3(d7, _mm512_loadu_si512(a + s3), _mm512_loadu_si512(b + s3));
            a += s4;
            b += s4;
            d8 = zmm_xor3(d8, _mm512_loadu_si512(a), _mm512_loadu_si512(b));
            d9 = zmm_xor3(d9, _mm512_loadu_si512(a + s1), _mm512_loadu_si512(b + s1));
            d10 = zmm_xor3(d10, _mm512_loadu_si512(a + s2), _mm512_loadu_si512(b + s2));
            d11 = zmm_xor3(d11, _mm512_loadu_si512(a + s3), _mm512_loadu_si512(b + s3));
            a += s4;
            b += s4;
            d12 = zmm_xor3(d12, _mm512_loadu_si512(a), _mm512_loadu_si512(b));
            d13 = zmm_xor3(d13, _mm512_loadu_si512(a + s1), _mm512_loadu_si512(b + s1));
            d14 = zmm_xor3(d14, _mm512_loadu_si512(a + s2), _mm512_loadu_si512(b + s2));
            d15 = zmm_xor3(d15, _mm512_loadu_si512(a + s3), _mm512_loadu_si512(b + s3));
        }
        if (h < n_hi) {
            const uint8_t* a = hi_ptrs[h] + i;
            d0 = _mm512_xor_epi64(d0, _mm512_loadu_si512(a));
            d1 = _mm512_xor_epi64(d1, _mm512_loadu_si512(a + s1));
            d2 = _mm512_xor_epi64(d2, _mm512_loadu_si512(a + s2));
            d3 = _mm512_xor_epi64(d3, _mm512_loadu_si512(a + s3));
            a += s4;
            d4 = _mm512_xor_epi64(d4, _mm512_loadu_si512(a));
            d5 = _mm512_xor_epi64(d5, _mm512_loadu_si512(a + s1));
            d6 = _mm512_xor_epi64(d6, _mm512_loadu_si512(a + s2));
            d7 = _mm512_xor_epi64(d7, _mm512_loadu_si512(a + s3));
            a += s4;
            d8 = _mm512_xor_epi64(d8, _mm512_loadu_si512(a));
            d9 = _mm512_xor_epi64(d9, _mm512_loadu_si512(a + s1));
            d10 = _mm512_xor_epi64(d10, _mm512_loadu_si512(a + s2));
            d11 = _mm512_xor_epi64(d11, _mm512_loadu_si512(a + s3));
            a += s4;
            d12 = _mm512_xor_epi64(d12, _mm512_loadu_si512(a));
            d13 = _mm512_xor_epi64(d13, _mm512_loadu_si512(a + s1));
            d14 = _mm512_xor_epi64(d14, _mm512_loadu_si512(a + s2));
            d15 = _mm512_xor_epi64(d15, _mm512_loadu_si512(a + s3));
        }
        if constexpr (PartMode == 1) {
            d0 = _mm512_xor_epi64(d0, _mm512_loadu_si512(part->ptr + i));
        } else if constexpr (PartMode == 2) {
            d0 = _mm512_xor_epi64(d0, _mm512_loadu_si512(pr[0] + i));
            d1 = _mm512_xor_epi64(d1, _mm512_loadu_si512(pr[1] + i));
            d2 = _mm512_xor_epi64(d2, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[2]), pr[2] + i));
            d3 = _mm512_xor_epi64(d3, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[3]), pr[3] + i));
            d4 = _mm512_xor_epi64(d4, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[4]), pr[4] + i));
            d5 = _mm512_xor_epi64(d5, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[5]), pr[5] + i));
            d6 = _mm512_xor_epi64(d6, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[6]), pr[6] + i));
            d7 = _mm512_xor_epi64(d7, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[7]), pr[7] + i));
            d8 = _mm512_xor_epi64(d8, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[8]), pr[8] + i));
            d9 = _mm512_xor_epi64(d9, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[9]), pr[9] + i));
            d10 = _mm512_xor_epi64(d10, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[10]), pr[10] + i));
            d11 = _mm512_xor_epi64(d11, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[11]), pr[11] + i));
            d12 = _mm512_xor_epi64(d12, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[12]), pr[12] + i));
            d13 = _mm512_xor_epi64(d13, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[13]), pr[13] + i));
            d14 = _mm512_xor_epi64(d14, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[14]), pr[14] + i));
        }

        uint8_t* w = base + i;
        _mm512_storeu_si512(w, d0);
        _mm512_storeu_si512(w + s1, d1);
        _mm512_storeu_si512(w + s2, d2);
        _mm512_storeu_si512(w + s3, d3);
        w += s4;
        _mm512_storeu_si512(w, d4);
        _mm512_storeu_si512(w + s1, d5);
        _mm512_storeu_si512(w + s2, d6);
        _mm512_storeu_si512(w + s3, d7);
        w += s4;
        _mm512_storeu_si512(w, d8);
        _mm512_storeu_si512(w + s1, d9);
        _mm512_storeu_si512(w + s2, d10);
        _mm512_storeu_si512(w + s3, d11);
        w += s4;
        _mm512_storeu_si512(w, d12);
        _mm512_storeu_si512(w + s1, d13);
        _mm512_storeu_si512(w + s2, d14);
        _mm512_storeu_si512(w + s3, d15);
    }
    const size_t rem = bytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        uint8_t* q0 = base + i;
        uint8_t* q4 = q0 + s4;
        uint8_t* q8 = q4 + s4;
        uint8_t* q12 = q8 + s4;
        const __m512i v1 = _mm512_maskz_loadu_epi8(m, q0 + s1);
        const __m512i v2 = _mm512_maskz_loadu_epi8(m, q0 + s2);
        const __m512i v4 = _mm512_maskz_loadu_epi8(m, q4);
        const __m512i v8 = _mm512_maskz_loadu_epi8(m, q8);
        __m512i d0 = zmm_xor3(_mm512_xor_epi64(v1, v2), v4, v8);

        const __m512i v3 = _mm512_maskz_loadu_epi8(m, q0 + s3);
        const __m512i v5 = _mm512_maskz_loadu_epi8(m, q4 + s1);
        const __m512i v6 = _mm512_maskz_loadu_epi8(m, q4 + s2);
        const __m512i v9 = _mm512_maskz_loadu_epi8(m, q8 + s1);
        const __m512i v10 = _mm512_maskz_loadu_epi8(m, q8 + s2);
        __m512i d1 = zmm_xor3(v3, v5, v9);
        __m512i d2 = zmm_xor3(v3, v6, v10);
        const __m512i v12 = _mm512_maskz_loadu_epi8(m, q12);
        __m512i d4 = zmm_xor3(v5, v6, v12);
        __m512i d8 = zmm_xor3(v9, v10, v12);

        const __m512i v7 = _mm512_maskz_loadu_epi8(m, q4 + s3);
        const __m512i v11 = _mm512_maskz_loadu_epi8(m, q8 + s3);
        const __m512i v13 = _mm512_maskz_loadu_epi8(m, q12 + s1);
        const __m512i v14 = _mm512_maskz_loadu_epi8(m, q12 + s2);
        const __m512i v15 = _mm512_maskz_loadu_epi8(m, q12 + s3);
        __m512i d3 = _mm512_xor_epi64(v7, v11);
        __m512i d5 = _mm512_xor_epi64(v7, v13);
        __m512i d6 = _mm512_xor_epi64(v7, v14);
        __m512i d9 = _mm512_xor_epi64(v11, v13);
        __m512i d10 = _mm512_xor_epi64(v11, v14);
        __m512i d12 = _mm512_xor_epi64(v13, v14);
        __m512i d7 = v15;
        __m512i d11 = v15;
        __m512i d13 = v15;
        __m512i d14 = v15;
        __m512i d15 = _mm512_setzero_si512();

        for (uint32_t h = 0u; h < n_hi; ++h) {
            const uint8_t* a = hi_ptrs[h] + i;
            d0 = _mm512_xor_epi64(d0, _mm512_maskz_loadu_epi8(m, a));
            d1 = _mm512_xor_epi64(d1, _mm512_maskz_loadu_epi8(m, a + s1));
            d2 = _mm512_xor_epi64(d2, _mm512_maskz_loadu_epi8(m, a + s2));
            d3 = _mm512_xor_epi64(d3, _mm512_maskz_loadu_epi8(m, a + s3));
            a += s4;
            d4 = _mm512_xor_epi64(d4, _mm512_maskz_loadu_epi8(m, a));
            d5 = _mm512_xor_epi64(d5, _mm512_maskz_loadu_epi8(m, a + s1));
            d6 = _mm512_xor_epi64(d6, _mm512_maskz_loadu_epi8(m, a + s2));
            d7 = _mm512_xor_epi64(d7, _mm512_maskz_loadu_epi8(m, a + s3));
            a += s4;
            d8 = _mm512_xor_epi64(d8, _mm512_maskz_loadu_epi8(m, a));
            d9 = _mm512_xor_epi64(d9, _mm512_maskz_loadu_epi8(m, a + s1));
            d10 = _mm512_xor_epi64(d10, _mm512_maskz_loadu_epi8(m, a + s2));
            d11 = _mm512_xor_epi64(d11, _mm512_maskz_loadu_epi8(m, a + s3));
            a += s4;
            d12 = _mm512_xor_epi64(d12, _mm512_maskz_loadu_epi8(m, a));
            d13 = _mm512_xor_epi64(d13, _mm512_maskz_loadu_epi8(m, a + s1));
            d14 = _mm512_xor_epi64(d14, _mm512_maskz_loadu_epi8(m, a + s2));
            d15 = _mm512_xor_epi64(d15, _mm512_maskz_loadu_epi8(m, a + s3));
        }
        if constexpr (PartMode == 1) {
            d0 = _mm512_xor_epi64(d0, _mm512_maskz_loadu_epi8(m, part->ptr + i));
        } else if constexpr (PartMode == 2) {
            const uint64_t mu = static_cast<uint64_t>(m);
            d0 = _mm512_xor_epi64(d0, _mm512_maskz_loadu_epi8(m, pr[0] + i));
            d1 = _mm512_xor_epi64(d1, _mm512_maskz_loadu_epi8(m, pr[1] + i));
            d2 = _mm512_xor_epi64(d2, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[2] & mu), pr[2] + i));
            d3 = _mm512_xor_epi64(d3, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[3] & mu), pr[3] + i));
            d4 = _mm512_xor_epi64(d4, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[4] & mu), pr[4] + i));
            d5 = _mm512_xor_epi64(d5, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[5] & mu), pr[5] + i));
            d6 = _mm512_xor_epi64(d6, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[6] & mu), pr[6] + i));
            d7 = _mm512_xor_epi64(d7, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[7] & mu), pr[7] + i));
            d8 = _mm512_xor_epi64(d8, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[8] & mu), pr[8] + i));
            d9 = _mm512_xor_epi64(d9, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[9] & mu), pr[9] + i));
            d10 = _mm512_xor_epi64(d10, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[10] & mu), pr[10] + i));
            d11 = _mm512_xor_epi64(d11, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[11] & mu), pr[11] + i));
            d12 = _mm512_xor_epi64(d12, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[12] & mu), pr[12] + i));
            d13 = _mm512_xor_epi64(d13, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[13] & mu), pr[13] + i));
            d14 = _mm512_xor_epi64(d14, _mm512_maskz_loadu_epi8(static_cast<__mmask64>(pm[14] & mu), pr[14] + i));
        }

        uint8_t* w = base + i;
        _mm512_mask_storeu_epi8(w, m, d0);
        _mm512_mask_storeu_epi8(w + s1, m, d1);
        _mm512_mask_storeu_epi8(w + s2, m, d2);
        _mm512_mask_storeu_epi8(w + s3, m, d3);
        w += s4;
        _mm512_mask_storeu_epi8(w, m, d4);
        _mm512_mask_storeu_epi8(w + s1, m, d5);
        _mm512_mask_storeu_epi8(w + s2, m, d6);
        _mm512_mask_storeu_epi8(w + s3, m, d7);
        w += s4;
        _mm512_mask_storeu_epi8(w, m, d8);
        _mm512_mask_storeu_epi8(w + s1, m, d9);
        _mm512_mask_storeu_epi8(w + s2, m, d10);
        _mm512_mask_storeu_epi8(w + s3, m, d11);
        w += s4;
        _mm512_mask_storeu_epi8(w, m, d12);
        _mm512_mask_storeu_epi8(w + s1, m, d13);
        _mm512_mask_storeu_epi8(w + s2, m, d14);
        _mm512_mask_storeu_epi8(w + s3, m, d15);
    }
}

// Trailing partial block (< 16 rows): ascending in-place, bits 0..3 only.
CHEETAH_NOINLINE void avx512_deriv_partial_tail(uint8_t* base,
                                                size_t row_stride,
                                                uint32_t tail_rows,
                                                size_t bytes) noexcept {
    if (tail_rows == 0u) return;
    if (tail_rows == 1u) {
        std::memset(base, 0, bytes);
        return;
    }
    if (tail_rows == 2u) {
        std::memcpy(base, base + row_stride, bytes);
        std::memset(base + row_stride, 0, bytes);
        return;
    }
    if (tail_rows == 4u) {
        avx512_deriv_4rows(base, row_stride, bytes);
        return;
    }
    if (tail_rows == 8u) {
        avx512_deriv_8rows(base, row_stride, bytes);
        return;
    }
    for (uint32_t r = 0u; r < tail_rows; ++r) {
        const uint8_t* srcs[4];
        uint32_t cnt = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if ((r & (uint32_t{1u} << j)) == 0u) {
                const uint32_t nr = r | (uint32_t{1u} << j);
                if (nr < tail_rows) {
                    srcs[cnt++] = base + static_cast<size_t>(nr) * row_stride;
                }
            }
        }
        uint8_t* dst = base + static_cast<size_t>(r) * row_stride;
        if (cnt == 0u) {
            std::memset(dst, 0, bytes);
        } else if (cnt == 1u) {
            std::memcpy(dst, srcs[0], bytes);
        } else {
            size_t i = 0u;
            for (; bytes - i >= 64u; i += 64u) {
                __m512i acc = _mm512_xor_epi64(_mm512_loadu_si512(srcs[0] + i),
                                               _mm512_loadu_si512(srcs[1] + i));
                if (cnt == 3u) {
                    acc = _mm512_xor_epi64(acc, _mm512_loadu_si512(srcs[2] + i));
                } else if (cnt == 4u) {
                    acc = zmm_xor3(acc, _mm512_loadu_si512(srcs[2] + i),
                                   _mm512_loadu_si512(srcs[3] + i));
                }
                _mm512_storeu_si512(dst + i, acc);
            }
            const size_t rem = bytes - i;
            if (rem > 0u) {
                const __mmask64 m = tail_mask64(rem);
                __m512i acc = _mm512_xor_epi64(_mm512_maskz_loadu_epi8(m, srcs[0] + i),
                                               _mm512_maskz_loadu_epi8(m, srcs[1] + i));
                if (cnt == 3u) {
                    acc = _mm512_xor_epi64(acc, _mm512_maskz_loadu_epi8(m, srcs[2] + i));
                } else if (cnt == 4u) {
                    acc = zmm_xor3(acc, _mm512_maskz_loadu_epi8(m, srcs[2] + i),
                                   _mm512_maskz_loadu_epi8(m, srcs[3] + i));
                }
                _mm512_mask_storeu_epi8(dst + i, m, acc);
            }
        }
    }
}

void gfni512_deriv_plane_slab(uint8_t* p0,
                              size_t row_stride,
                              uint32_t len,
                              size_t sb,
                              size_t bytes) noexcept {
    if (len < 16u) {
        avx512_deriv_partial_tail(p0 + sb, row_stride, len, bytes);
        return;
    }
    const uint32_t num_full = len >> 4u;
    const uint32_t tail_rows = len & 15u;
    const uint32_t total_blocks = num_full + (tail_rows != 0u ? 1u : 0u);
    const uint32_t max_k = (total_blocks > 1u) ? (floor_log2_local(total_blocks - 1u) + 1u) : 0u;
    const uint8_t* hi_ptrs[28];
    for (uint32_t b = 0u; b < num_full; ++b) {
        uint32_t n_hi = 0u;
        const uint8_t* part_hi = nullptr;
        for (uint32_t k = 0u; k < max_k; ++k) {
            const uint32_t bit = uint32_t{1u} << k;
            if ((b & bit) == 0u) {
                const uint32_t hb = b | bit;
                if (hb < num_full) {
                    hi_ptrs[n_hi++] = p0 + static_cast<size_t>(hb << 4u) * row_stride + sb;
                } else if (hb == num_full && tail_rows != 0u) {
                    part_hi = p0 + static_cast<size_t>(hb << 4u) * row_stride + sb;
                }
            }
        }
        uint8_t* blk_ptr = p0 + static_cast<size_t>(b << 4u) * row_stride + sb;
        if (part_hi != nullptr) {
            const DerivPartHi part{part_hi, tail_rows};
            if (tail_rows == 1u) {
                avx512_deriv_16rows_accum_impl<1>(blk_ptr, row_stride, hi_ptrs, n_hi, &part, bytes);
            } else {
                avx512_deriv_16rows_accum_impl<2>(blk_ptr, row_stride, hi_ptrs, n_hi, &part, bytes);
            }
        } else {
            avx512_deriv_16rows_accum_impl<0>(blk_ptr, row_stride, hi_ptrs, n_hi, nullptr, bytes);
        }
    }
    if (tail_rows != 0u) {
        avx512_deriv_partial_tail(p0 + static_cast<size_t>(num_full << 4u) * row_stride + sb,
                                  row_stride, tail_rows, bytes);
    }
}

void gfni512_deriv_novel_plane(uint8_t* p0,
                               size_t row_stride,
                               uint32_t len,
                               size_t byte_begin,
                               size_t byte_end) noexcept {
    if (p0 == nullptr || len == 0u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(len, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t bytes = min_sz(sb_step, byte_end - sb);
        gfni512_deriv_plane_slab(p0, row_stride, len, sb, bytes);
        sb += bytes;
    }
}

// ============================================================================
// Pure-POD KernelTable Export (Strictly 1 Global Symbol in TU)
// ============================================================================

const KernelTable kAvx512GfniKernelTable{
    IsaLevel::Avx512Gfni,
    "AVX512_GFNI",
    &gfni512_xor_buf,
    &gfni512_apply_affine_gf8,
    &gfni512_scale_gf8,
    &gfni512_mul_add_gf8,
    &gfni512_scale_gf16,
    &gfni512_mul_add_gf16,
    &gfni512_scale_gf32,
    &gfni512_mul_add_gf32,
    &gfni512_bfly_r2_fwd_gf8,
    &gfni512_bfly_r2_inv_gf8,
    &gfni512_bfly_r2_fwd_gf16,
    &gfni512_bfly_r2_inv_gf16,
    &gfni512_bfly_r2_fwd_gf32,
    &gfni512_bfly_r2_inv_gf32,
    &gfni512_matmul_gf8,
    &gfni512_matmul_gf16,
    &gfni512_matmul_gf32,
    &gfni512_fft_gf8,
    &gfni512_ifft_gf8,
    &gfni512_fft_gf16,
    &gfni512_ifft_gf16,
    &gfni512_fft_gf32,
    &gfni512_ifft_gf32,
    &gfni512_ifft_pruned_gf8,
    &gfni512_ifft_pruned_gf16,
    &gfni512_ifft_pruned_gf32,
    &gfni512_fft_subcoset_gf8,
    &gfni512_fft_subcoset_gf16,
    &gfni512_fft_subcoset_gf32,
    &gfni512_fft_targets_gf8,
    &gfni512_fft_targets_gf16,
    &gfni512_fft_targets_gf32,
    &gfni512_ifft_online_step_gf8,
    &gfni512_ifft_online_step_gf16,
    &gfni512_ifft_online_step_gf32,
    &gfni512_deriv_novel_plane,
};

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx512_gfni() noexcept {
    return kAvx512GfniKernelTable;
}

}  // namespace detail

}  // namespace serval

#endif  // (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
