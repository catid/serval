// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 512-bit Pure AVX-512F+BW+VL+DQ (`vpshufb` + `vpternlogq`) Compute Kernels
// for cheetah-rateless. Strictly ZERO GFNI / VPCLMULQDQ instructions!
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
// only SSE..SSE4.2/POPCNT/PCLMUL/AVX/AVX2/FMA/BMI1/BMI2/F16C/AVX-512F+CD+BW+VL+DQ), so the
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

#if defined(__GFNI__) || defined(__VPCLMULQDQ__) || defined(CHEETAH_RATELESS_TU_AVX512_GFNI)
# error "src/internal/kernels/kernels_avx512.cpp must NOT be compiled with -mgfni or -mvpclmulqdq"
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

// Lambda-position force-inline (C++ forbids `inline` on lambdas).
#if defined(__GNUC__) || defined(__clang__)
#  define CHEETAH_AVX512_LAMBDA_INLINE __attribute__((always_inline))
#else
#  define CHEETAH_AVX512_LAMBDA_INLINE
#endif

namespace serval {

namespace {

// ============================================================================
// Local Constexpr Finite-Field, Split-Nibble LUT & 32-Dim Tower Tables
//   Strictly inside anonymous namespace -> ZERO weak COMDAT symbols even at -O0.
//   Decouples kMaxFftDim32 = 24 from kLocalTowerDim = 32 for #148 2^32 horizon.
// ============================================================================

constexpr uint32_t kMaxFftDim32 = 24u;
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
              "Local AVX-512 vpshufb tower tables diverged from tower.hpp");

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
// 64B-aligned with a nominal 256B floor (final clipped slab may be shorter; empirically 10-52%
// faster than 64B at K=4K and K=64K L=352B by avoiding 1-ZMM NOINLINE call & LUT overhead).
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
// Zen 5's 32 MiB CCD L3 (65536x4x64 = 16 MiB vs 64 MiB at 256B -> +18% on large payloads;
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
// 512-bit Pure `vpshufb` + `vpternlogq` Primitives (NO GFNI!)
// ============================================================================

// Use epi64 (`vpternlogq`, GCC V8DI) matching __m512i so GCC coalesces accumulators with 0 spills!
CHEETAH_FORCE_INLINE __m512i zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

CHEETAH_FORCE_INLINE __mmask64 tail_mask64(size_t rem) noexcept {
    return static_cast<__mmask64>((uint64_t{1ull} << rem) - 1ull);
}

struct LutZmm {
    __m512i lo;
    __m512i hi;
};

// Hoisted LUT load: broadcasts 16B `lo` and `hi` tables to all four 128-bit lanes.
CHEETAH_FORCE_INLINE LutZmm load_lut_zmm(uint8_t c) noexcept {
    const NibblePair* e = &kNibbleTbl.entry[c];
    return LutZmm{
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->lo))),
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->hi))),
    };
}

// Streamed LUT load with GPR pointer barrier (prevents LICM from hoisting & spilling ZMMs,
// without restricting ZMM register allocation to zmm0..15!).
CHEETAH_FORCE_INLINE LutZmm load_lut_streamed_zmm(const NibblePair* tbl, uint8_t c) noexcept {
    const NibblePair* e = &tbl[c];
    AVX512_ASM_BARRIER("+r"(e));
    return LutZmm{
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->lo))),
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(e->hi))),
    };
}

CHEETAH_FORCE_INLINE __m512i gf8_mul_lut_zmm(__m512i x, LutZmm lut, __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return _mm512_xor_si512(_mm512_shuffle_epi8(lut.lo, lo), _mm512_shuffle_epi8(lut.hi, hi));
}

CHEETAH_FORCE_INLINE __m512i gf8_mac_lut_zmm(__m512i acc,
                                             __m512i x,
                                             LutZmm lut,
                                             __m512i mask_0f) noexcept {
    const __m512i lo = _mm512_and_si512(x, mask_0f);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask_0f);
    return zmm_xor3(acc, _mm512_shuffle_epi8(lut.lo, lo), _mm512_shuffle_epi8(lut.hi, hi));
}

CHEETAH_FORCE_INLINE __m512i gf8_mul_nib_zmm(__m512i lo_n, __m512i hi_n, LutZmm lut) noexcept {
    return _mm512_xor_si512(_mm512_shuffle_epi8(lut.lo, lo_n), _mm512_shuffle_epi8(lut.hi, hi_n));
}

CHEETAH_FORCE_INLINE __m512i gf8_mac_nib_zmm(__m512i acc,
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

// Local scalar affine eval for building the 16B lo/hi LUTs of apply_affine_gf8 (no tower.hpp calls).
CHEETAH_FORCE_INLINE uint8_t local_affine_eval(uint8_t x, uint64_t mat) noexcept {
    uint8_t out = 0u;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const uint8_t row = static_cast<uint8_t>((mat >> (8 * (7 - out_bit))) & 0xFFu);
        uint8_t v = static_cast<uint8_t>(row & x);
        v = static_cast<uint8_t>(v ^ (v >> 4u));
        v = static_cast<uint8_t>(v ^ (v >> 2u));
        const unsigned p = static_cast<unsigned>(v ^ (v >> 1u)) & 1u;
        out = static_cast<uint8_t>(out | (p << out_bit));
    }
    return out;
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

void avx512_apply_affine_gf8(uint8_t* dst,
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
    alignas(16) uint8_t lo_arr[16];
    alignas(16) uint8_t hi_arr[16];
    for (uint32_t n = 0u; n < 16u; ++n) {
        lo_arr[n] = local_affine_eval(static_cast<uint8_t>(n), mat);
        hi_arr[n] = local_affine_eval(static_cast<uint8_t>(n << 4u), mat);
    }
    const LutZmm lut{
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lo_arr))),
        _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(hi_arr))),
    };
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

CHEETAH_FORCE_INLINE void gf16_mul_lut_zmm(__m512i a0,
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
CHEETAH_FORCE_INLINE void gf16_mac_lut_zmm(__m512i& d0,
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
CHEETAH_FORCE_INLINE void gf16_mac_streamed_zmm(__m512i& d0,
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

// Pure AVX-512 streamed GF(2^32) MAC specialized by Tw32Kind (peak <= 6 temp ZMMs, 0 spills!).
template <Tw32Kind Kind>
CHEETAH_FORCE_INLINE void gf32_mac_streamed_kind_zmm(__m512i& x0,
                                                     __m512i& x1,
                                                     __m512i& x2,
                                                     __m512i& x3,
                                                     __m512i y0,
                                                     __m512i y1,
                                                     __m512i y2,
                                                     __m512i y3,
                                                     const NibblePair* tbl,
                                                     const Tw32Bytes* tw,
                                                     __m512i mask_0f) noexcept {
    if constexpr (Kind == Tw32Kind::Zero) {
        (void)x0;
        (void)x1;
        (void)x2;
        (void)x3;
        (void)y0;
        (void)y1;
        (void)y2;
        (void)y3;
        (void)tbl;
        (void)tw;
        (void)mask_0f;
    } else if constexpr (Kind == Tw32Kind::Subfield8) {
        const LutZmm l0 = load_lut_streamed_zmm(tbl, tw->k[0]);
        x0 = gf8_mac_lut_zmm(x0, y0, l0, mask_0f);
        x1 = gf8_mac_lut_zmm(x1, y1, l0, mask_0f);
        x2 = gf8_mac_lut_zmm(x2, y2, l0, mask_0f);
        x3 = gf8_mac_lut_zmm(x3, y3, l0, mask_0f);
    } else if constexpr (Kind == Tw32Kind::Subfield16) {
        const uint8_t* tk = tw->k;
        AVX512_ASM_BARRIER("+r"(tk));
        gf16_mac_streamed_zmm(x0, x1, y0, y1, tbl, tk[0], tk[1], tk[2], mask_0f);
        gf16_mac_streamed_zmm(x2, x3, y2, y3, tbl, tk[0], tk[1], tk[2], mask_0f);
    } else if constexpr (Kind == Tw32Kind::ImaginaryV) {
        const uint8_t* tk = tw->k;
        AVX512_ASM_BARRIER("+r"(tk));
        gf16_mac_streamed_zmm(x0, x1, y2, y3, tbl, tk[3], tk[4], tk[5], mask_0f);
        AVX512_ASM_BARRIER("+r"(tk));
        gf16_mac_streamed_zmm(x2, x3, _mm512_xor_si512(y0, y2), _mm512_xor_si512(y1, y3), tbl,
                              tk[6], tk[7], tk[8], mask_0f);
    } else if constexpr (Kind == Tw32Kind::DiagonalV) {
        const uint8_t* tk = tw->k;
        AVX512_ASM_BARRIER("+r"(tk));
        {
            __m512i p0 = gf8_mul_lut_zmm(y0, load_lut_streamed_zmm(tbl, tk[0]), mask_0f);
            AVX512_ASM_BARRIER("+v"(p0), "+r"(tbl), "+r"(tk));
            const __m512i t0 = gf8_mac_lut_zmm(p0, y1, load_lut_streamed_zmm(tbl, tk[1]), mask_0f);
            x0 = _mm512_xor_si512(x0, t0);
            x2 = _mm512_xor_si512(x2, t0);
            AVX512_ASM_BARRIER("+v"(x0), "+v"(x2), "+v"(p0), "+r"(tbl), "+r"(tk));
            const __m512i t1 = gf8_mac_lut_zmm(p0, _mm512_xor_si512(y0, y1),
                                               load_lut_streamed_zmm(tbl, tk[2]), mask_0f);
            x1 = _mm512_xor_si512(x1, t1);
            x3 = _mm512_xor_si512(x3, t1);
            AVX512_ASM_BARRIER("+v"(x1), "+v"(x3), "+r"(tbl), "+r"(tk));
        }
        AVX512_ASM_BARRIER("+r"(tk));
        gf16_mac_streamed_zmm(x0, x1, y2, y3, tbl, tk[3], tk[4], tk[5], mask_0f);
    } else {
        const uint8_t* tk = tw->k;
        AVX512_ASM_BARRIER("+r"(tk));
        {
            __m512i p0 = gf8_mul_lut_zmm(y0, load_lut_streamed_zmm(tbl, tk[0]), mask_0f);
            AVX512_ASM_BARRIER("+v"(p0), "+r"(tbl), "+r"(tk));
            const __m512i t0 = gf8_mac_lut_zmm(p0, y1, load_lut_streamed_zmm(tbl, tk[1]), mask_0f);
            x0 = _mm512_xor_si512(x0, t0);
            x2 = _mm512_xor_si512(x2, t0);
            AVX512_ASM_BARRIER("+v"(x0), "+v"(x2), "+v"(p0), "+r"(tbl), "+r"(tk));
            const __m512i t1 = gf8_mac_lut_zmm(p0, _mm512_xor_si512(y0, y1),
                                               load_lut_streamed_zmm(tbl, tk[2]), mask_0f);
            x1 = _mm512_xor_si512(x1, t1);
            x3 = _mm512_xor_si512(x3, t1);
            AVX512_ASM_BARRIER("+v"(x1), "+v"(x3), "+r"(tbl), "+r"(tk));
        }
        AVX512_ASM_BARRIER("+r"(tk));
        gf16_mac_streamed_zmm(x0, x1, y2, y3, tbl, tk[3], tk[4], tk[5], mask_0f);
        AVX512_ASM_BARRIER("+r"(tk));
        gf16_mac_streamed_zmm(x2, x3, _mm512_xor_si512(y0, y2), _mm512_xor_si512(y1, y3), tbl,
                              tk[6], tk[7], tk[8], mask_0f);
    }
}

template <Tw32Kind Kind>
CHEETAH_FORCE_INLINE void gf32_bfly_fwd_streamed_kind_zmm(__m512i& x0,
                                                          __m512i& x1,
                                                          __m512i& x2,
                                                          __m512i& x3,
                                                          __m512i& y0,
                                                          __m512i& y1,
                                                          __m512i& y2,
                                                          __m512i& y3,
                                                          const NibblePair* tbl,
                                                          const Tw32Bytes* tw,
                                                          __m512i mask_0f) noexcept {
    gf32_mac_streamed_kind_zmm<Kind>(x0, x1, x2, x3, y0, y1, y2, y3, tbl, tw, mask_0f);
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    y2 = _mm512_xor_si512(x2, y2);
    y3 = _mm512_xor_si512(x3, y3);
}

template <Tw32Kind Kind>
CHEETAH_FORCE_INLINE void gf32_bfly_inv_streamed_kind_zmm(__m512i& x0,
                                                          __m512i& x1,
                                                          __m512i& x2,
                                                          __m512i& x3,
                                                          __m512i& y0,
                                                          __m512i& y1,
                                                          __m512i& y2,
                                                          __m512i& y3,
                                                          const NibblePair* tbl,
                                                          const Tw32Bytes* tw,
                                                          __m512i mask_0f) noexcept {
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    y2 = _mm512_xor_si512(x2, y2);
    y3 = _mm512_xor_si512(x3, y3);
    gf32_mac_streamed_kind_zmm<Kind>(x0, x1, x2, x3, y0, y1, y2, y3, tbl, tw, mask_0f);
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
CHEETAH_NOINLINE void avx512_scale_gf32_impl(uint8_t* d0,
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

CHEETAH_NOINLINE void avx512_mul_add_gf32_impl(uint8_t* d0,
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
// 2. Standalone Radix-2 LCH Butterflies & Pruned / OOP Butterfly Helpers
// ============================================================================

CHEETAH_FORCE_INLINE void gf8_bfly_fwd_lut_zmm(__m512i& x,
                                               __m512i& y,
                                               LutZmm lut,
                                               __m512i mask_0f) noexcept {
    x = gf8_mac_lut_zmm(x, y, lut, mask_0f);
    y = _mm512_xor_si512(x, y);
}

CHEETAH_FORCE_INLINE void gf8_bfly_inv_lut_zmm(__m512i& x,
                                               __m512i& y,
                                               LutZmm lut,
                                               __m512i mask_0f) noexcept {
    y = _mm512_xor_si512(x, y);
    x = gf8_mac_lut_zmm(x, y, lut, mask_0f);
}

CHEETAH_FORCE_INLINE void gf16_bfly_fwd_lut_zmm(__m512i& x0,
                                                __m512i& x1,
                                                __m512i& y0,
                                                __m512i& y1,
                                                LutZmm lk0,
                                                LutZmm lk1,
                                                LutZmm lk2,
                                                __m512i mask_0f) noexcept {
    gf16_mac_lut_zmm(x0, x1, y0, y1, lk0, lk1, lk2, mask_0f);
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
}

CHEETAH_FORCE_INLINE void gf16_bfly_inv_lut_zmm(__m512i& x0,
                                                __m512i& x1,
                                                __m512i& y0,
                                                __m512i& y1,
                                                LutZmm lk0,
                                                LutZmm lk1,
                                                LutZmm lk2,
                                                __m512i mask_0f) noexcept {
    y0 = _mm512_xor_si512(x0, y0);
    y1 = _mm512_xor_si512(x1, y1);
    gf16_mac_lut_zmm(x0, x1, y0, y1, lk0, lk1, lk2, mask_0f);
}

void avx512_bfly_r2_fwd_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        avx512_xor_buf(y, x, nbytes);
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
    const LutZmm lut = load_lut_zmm(w);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
        gf8_bfly_fwd_lut_zmm(x0, y0, lut, mask_0f);
        gf8_bfly_fwd_lut_zmm(x1, y1, lut, mask_0f);
        gf8_bfly_fwd_lut_zmm(x2, y2, lut, mask_0f);
        gf8_bfly_fwd_lut_zmm(x3, y3, lut, mask_0f);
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
        gf8_bfly_fwd_lut_zmm(x0, y0, lut, mask_0f);
        _mm512_storeu_si512(x + i, x0);
        _mm512_storeu_si512(y + i, y0);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, x + i);
        __m512i y0 = _mm512_maskz_loadu_epi8(m, y + i);
        gf8_bfly_fwd_lut_zmm(x0, y0, lut, mask_0f);
        _mm512_mask_storeu_epi8(x + i, m, x0);
        _mm512_mask_storeu_epi8(y + i, m, y0);
    }
}

void avx512_bfly_r2_inv_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        avx512_xor_buf(y, x, nbytes);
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
    const LutZmm lut = load_lut_zmm(w);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
        gf8_bfly_inv_lut_zmm(x0, y0, lut, mask_0f);
        gf8_bfly_inv_lut_zmm(x1, y1, lut, mask_0f);
        gf8_bfly_inv_lut_zmm(x2, y2, lut, mask_0f);
        gf8_bfly_inv_lut_zmm(x3, y3, lut, mask_0f);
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
        gf8_bfly_inv_lut_zmm(x0, y0, lut, mask_0f);
        _mm512_storeu_si512(x + i, x0);
        _mm512_storeu_si512(y + i, y0);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, x + i);
        __m512i y0 = _mm512_maskz_loadu_epi8(m, y + i);
        gf8_bfly_inv_lut_zmm(x0, y0, lut, mask_0f);
        _mm512_mask_storeu_epi8(x + i, m, x0);
        _mm512_mask_storeu_epi8(y + i, m, y0);
    }
}

void avx512_bfly_r2_fwd_gf16(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx512_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        avx512_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const LutZmm lk0 = load_lut_zmm(tw.k0);
    const LutZmm lk1 = load_lut_zmm(tw.k1);
    const LutZmm lk2 = load_lut_zmm(tw.k2);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
        gf16_bfly_fwd_lut_zmm(ax0, ax1, ay0, ay1, lk0, lk1, lk2, mask_0f);
        gf16_bfly_fwd_lut_zmm(bx0, bx1, by0, by1, lk0, lk1, lk2, mask_0f);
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
        gf16_bfly_fwd_lut_zmm(ax0, ax1, ay0, ay1, lk0, lk1, lk2, mask_0f);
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
        gf16_bfly_fwd_lut_zmm(ax0, ax1, ay0, ay1, lk0, lk1, lk2, mask_0f);
        _mm512_mask_storeu_epi8(x0 + i, m, ax0);
        _mm512_mask_storeu_epi8(x1 + i, m, ax1);
        _mm512_mask_storeu_epi8(y0 + i, m, ay0);
        _mm512_mask_storeu_epi8(y1 + i, m, ay1);
    }
}

void avx512_bfly_r2_inv_gf16(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx512_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        avx512_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const LutZmm lk0 = load_lut_zmm(tw.k0);
    const LutZmm lk1 = load_lut_zmm(tw.k1);
    const LutZmm lk2 = load_lut_zmm(tw.k2);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
        gf16_bfly_inv_lut_zmm(ax0, ax1, ay0, ay1, lk0, lk1, lk2, mask_0f);
        gf16_bfly_inv_lut_zmm(bx0, bx1, by0, by1, lk0, lk1, lk2, mask_0f);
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
        gf16_bfly_inv_lut_zmm(ax0, ax1, ay0, ay1, lk0, lk1, lk2, mask_0f);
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
        gf16_bfly_inv_lut_zmm(ax0, ax1, ay0, ay1, lk0, lk1, lk2, mask_0f);
        _mm512_mask_storeu_epi8(x0 + i, m, ax0);
        _mm512_mask_storeu_epi8(x1 + i, m, ax1);
        _mm512_mask_storeu_epi8(y0 + i, m, ay0);
        _mm512_mask_storeu_epi8(y1 + i, m, ay1);
    }
}

// Hoists m0 (3 LUT pairs = 6 ZMMs) and streams m1 + m2 per 64B iteration (0 spills on GCC & Clang).
CHEETAH_NOINLINE void avx512_bfly_r2_fwd_gf32_impl(uint8_t* x0,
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
        avx512_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        avx512_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        avx512_bfly_r2_fwd_gf8(x2, y2, w8, nbytes);
        avx512_bfly_r2_fwd_gf8(x3, y3, w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx512_bfly_r2_fwd_gf16(x0, x1, y0, y1, w16, nbytes);
        avx512_bfly_r2_fwd_gf16(x2, x3, y2, y3, w16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(w);
    const NibblePair* tbl = kNibbleTbl.entry;
    const LutZmm l00 = load_lut_zmm(tw.k[0]);
    const LutZmm l01 = load_lut_zmm(tw.k[1]);
    const LutZmm l02 = load_lut_zmm(tw.k[2]);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i vy0 = _mm512_loadu_si512(y0 + i);
        const __m512i vy1 = _mm512_loadu_si512(y1 + i);
        const __m512i vy2 = _mm512_loadu_si512(y2 + i);
        const __m512i vy3 = _mm512_loadu_si512(y3 + i);
        __m512i p00, p01;
        gf16_mul_lut_zmm(vy0, vy1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(x0 + i), p00);
        __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(x1 + i), p01);
        gf16_mac_streamed_zmm(nx0, nx1, vy2, vy3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_storeu_si512(x0 + i, nx0);
        _mm512_storeu_si512(x1 + i, nx1);
        _mm512_storeu_si512(y0 + i, _mm512_xor_si512(nx0, vy0));
        _mm512_storeu_si512(y1 + i, _mm512_xor_si512(nx1, vy1));
        const __m512i u0 = _mm512_xor_si512(vy0, vy2);
        const __m512i u1 = _mm512_xor_si512(vy1, vy3);
        __m512i nx2 = _mm512_xor_si512(_mm512_loadu_si512(x2 + i), p00);
        __m512i nx3 = _mm512_xor_si512(_mm512_loadu_si512(x3 + i), p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_storeu_si512(x2 + i, nx2);
        _mm512_storeu_si512(x3 + i, nx3);
        _mm512_storeu_si512(y2 + i, _mm512_xor_si512(nx2, vy2));
        _mm512_storeu_si512(y3 + i, _mm512_xor_si512(nx3, vy3));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i vy0 = _mm512_maskz_loadu_epi8(m, y0 + i);
        const __m512i vy1 = _mm512_maskz_loadu_epi8(m, y1 + i);
        const __m512i vy2 = _mm512_maskz_loadu_epi8(m, y2 + i);
        const __m512i vy3 = _mm512_maskz_loadu_epi8(m, y3 + i);
        __m512i p00, p01;
        gf16_mul_lut_zmm(vy0, vy1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x0 + i), p00);
        __m512i nx1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x1 + i), p01);
        gf16_mac_streamed_zmm(nx0, nx1, vy2, vy3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_mask_storeu_epi8(x0 + i, m, nx0);
        _mm512_mask_storeu_epi8(x1 + i, m, nx1);
        _mm512_mask_storeu_epi8(y0 + i, m, _mm512_xor_si512(nx0, vy0));
        _mm512_mask_storeu_epi8(y1 + i, m, _mm512_xor_si512(nx1, vy1));
        const __m512i u0 = _mm512_xor_si512(vy0, vy2);
        const __m512i u1 = _mm512_xor_si512(vy1, vy3);
        __m512i nx2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x2 + i), p00);
        __m512i nx3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x3 + i), p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_mask_storeu_epi8(x2 + i, m, nx2);
        _mm512_mask_storeu_epi8(x3 + i, m, nx3);
        _mm512_mask_storeu_epi8(y2 + i, m, _mm512_xor_si512(nx2, vy2));
        _mm512_mask_storeu_epi8(y3 + i, m, _mm512_xor_si512(nx3, vy3));
    }
}

CHEETAH_NOINLINE void avx512_bfly_r2_inv_gf32_impl(uint8_t* x0,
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
        avx512_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        avx512_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        avx512_bfly_r2_inv_gf8(x2, y2, w8, nbytes);
        avx512_bfly_r2_inv_gf8(x3, y3, w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx512_bfly_r2_inv_gf16(x0, x1, y0, y1, w16, nbytes);
        avx512_bfly_r2_inv_gf16(x2, x3, y2, y3, w16, nbytes);
        return;
    }
    const Tw32Bytes tw = make_tw32_bytes(w);
    const NibblePair* tbl = kNibbleTbl.entry;
    const LutZmm l00 = load_lut_zmm(tw.k[0]);
    const LutZmm l01 = load_lut_zmm(tw.k[1]);
    const LutZmm l02 = load_lut_zmm(tw.k[2]);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i ny0 = _mm512_xor_si512(_mm512_loadu_si512(x0 + i), _mm512_loadu_si512(y0 + i));
        const __m512i ny1 = _mm512_xor_si512(_mm512_loadu_si512(x1 + i), _mm512_loadu_si512(y1 + i));
        const __m512i ny2 = _mm512_xor_si512(_mm512_loadu_si512(x2 + i), _mm512_loadu_si512(y2 + i));
        const __m512i ny3 = _mm512_xor_si512(_mm512_loadu_si512(x3 + i), _mm512_loadu_si512(y3 + i));
        _mm512_storeu_si512(y0 + i, ny0);
        _mm512_storeu_si512(y1 + i, ny1);
        _mm512_storeu_si512(y2 + i, ny2);
        _mm512_storeu_si512(y3 + i, ny3);
        __m512i p00, p01;
        gf16_mul_lut_zmm(ny0, ny1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(_mm512_loadu_si512(x0 + i), p00);
        __m512i nx1 = _mm512_xor_si512(_mm512_loadu_si512(x1 + i), p01);
        gf16_mac_streamed_zmm(nx0, nx1, ny2, ny3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_storeu_si512(x0 + i, nx0);
        _mm512_storeu_si512(x1 + i, nx1);
        const __m512i u0 = _mm512_xor_si512(ny0, ny2);
        const __m512i u1 = _mm512_xor_si512(ny1, ny3);
        __m512i nx2 = _mm512_xor_si512(_mm512_loadu_si512(x2 + i), p00);
        __m512i nx3 = _mm512_xor_si512(_mm512_loadu_si512(x3 + i), p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_storeu_si512(x2 + i, nx2);
        _mm512_storeu_si512(x3 + i, nx3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i ny0 =
            _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x0 + i), _mm512_maskz_loadu_epi8(m, y0 + i));
        const __m512i ny1 =
            _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x1 + i), _mm512_maskz_loadu_epi8(m, y1 + i));
        const __m512i ny2 =
            _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x2 + i), _mm512_maskz_loadu_epi8(m, y2 + i));
        const __m512i ny3 =
            _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x3 + i), _mm512_maskz_loadu_epi8(m, y3 + i));
        _mm512_mask_storeu_epi8(y0 + i, m, ny0);
        _mm512_mask_storeu_epi8(y1 + i, m, ny1);
        _mm512_mask_storeu_epi8(y2 + i, m, ny2);
        _mm512_mask_storeu_epi8(y3 + i, m, ny3);
        __m512i p00, p01;
        gf16_mul_lut_zmm(ny0, ny1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x0 + i), p00);
        __m512i nx1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x1 + i), p01);
        gf16_mac_streamed_zmm(nx0, nx1, ny2, ny3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_mask_storeu_epi8(x0 + i, m, nx0);
        _mm512_mask_storeu_epi8(x1 + i, m, nx1);
        const __m512i u0 = _mm512_xor_si512(ny0, ny2);
        const __m512i u1 = _mm512_xor_si512(ny1, ny3);
        __m512i nx2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x2 + i), p00);
        __m512i nx3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(m, x3 + i), p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_mask_storeu_epi8(x2 + i, m, nx2);
        _mm512_mask_storeu_epi8(x3 + i, m, nx3);
    }
}

void avx512_bfly_r2_fwd_gf32(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    avx512_bfly_r2_fwd_gf32_impl(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], w, nbytes);
}

void avx512_bfly_r2_inv_gf32(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    avx512_bfly_r2_inv_gf32_impl(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], w, nbytes);
}

// 1-pass zero-hi inverse butterfly for pruned IFFT: y' = x, x' = (1 ^ w) * x.
CHEETAH_NOINLINE void avx512_r2_inv_zero_hi_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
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
    const LutZmm lut = load_lut_zmm(w1);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i a0 = _mm512_loadu_si512(x + i);
        const __m512i a1 = _mm512_loadu_si512(x + i + 64u);
        _mm512_storeu_si512(y + i, a0);
        _mm512_storeu_si512(y + i + 64u, a1);
        _mm512_storeu_si512(x + i, gf8_mul_lut_zmm(a0, lut, mask_0f));
        _mm512_storeu_si512(x + i + 64u, gf8_mul_lut_zmm(a1, lut, mask_0f));
    }
    if (nbytes - i >= 64u) {
        const __m512i a0 = _mm512_loadu_si512(x + i);
        _mm512_storeu_si512(y + i, a0);
        _mm512_storeu_si512(x + i, gf8_mul_lut_zmm(a0, lut, mask_0f));
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, x + i);
        _mm512_mask_storeu_epi8(y + i, m, a0);
        _mm512_mask_storeu_epi8(x + i, m, gf8_mul_lut_zmm(a0, lut, mask_0f));
    }
}

CHEETAH_NOINLINE void avx512_r2_inv_zero_hi_gf16(uint8_t* x0,
                                uint8_t* x1,
                                uint8_t* y0,
                                uint8_t* y1,
                                uint16_t w,
                                size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
    if ((w1 >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx512_r2_inv_zero_hi_gf8(x0, y0, w8, nbytes);
        avx512_r2_inv_zero_hi_gf8(x1, y1, w8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w1);
    const LutZmm lk0 = load_lut_zmm(tw.k0);
    const LutZmm lk1 = load_lut_zmm(tw.k1);
    const LutZmm lk2 = load_lut_zmm(tw.k2);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m512i a0 = _mm512_loadu_si512(x0 + i);
        const __m512i a1 = _mm512_loadu_si512(x1 + i);
        _mm512_storeu_si512(y0 + i, a0);
        _mm512_storeu_si512(y1 + i, a1);
        __m512i r0, r1;
        gf16_mul_lut_zmm(a0, a1, lk0, lk1, lk2, mask_0f, r0, r1);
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
        gf16_mul_lut_zmm(a0, a1, lk0, lk1, lk2, mask_0f, r0, r1);
        _mm512_mask_storeu_epi8(x0 + i, m, r0);
        _mm512_mask_storeu_epi8(x1 + i, m, r1);
    }
}

CHEETAH_NOINLINE void avx512_r2_inv_zero_hi_gf32_slab(const PlaneSlab& s,
                                     size_t ox,
                                     size_t oy,
                                     uint32_t w,
                                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const uint32_t w1 = w ^ 1u;
    if ((w1 >> 8u) == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx512_r2_inv_zero_hi_gf8(s.p[q] + ox, s.p[q] + oy, static_cast<uint8_t>(w), nbytes);
        }
        return;
    }
    if ((w1 >> 16u) == 0u) {
        avx512_r2_inv_zero_hi_gf16(s.p[0] + ox, s.p[1] + ox, s.p[0] + oy, s.p[1] + oy,
                                   static_cast<uint16_t>(w), nbytes);
        avx512_r2_inv_zero_hi_gf16(s.p[2] + ox, s.p[3] + ox, s.p[2] + oy, s.p[3] + oy,
                                   static_cast<uint16_t>(w), nbytes);
        return;
    }
    uint8_t* x0 = s.p[0] + ox;
    uint8_t* x1 = s.p[1] + ox;
    uint8_t* x2 = s.p[2] + ox;
    uint8_t* x3 = s.p[3] + ox;
    uint8_t* y0 = s.p[0] + oy;
    uint8_t* y1 = s.p[1] + oy;
    uint8_t* y2 = s.p[2] + oy;
    uint8_t* y3 = s.p[3] + oy;
    const Tw32Bytes tw = make_tw32_bytes(w1);
    const NibblePair* tbl = kNibbleTbl.entry;
    const LutZmm l00 = load_lut_zmm(tw.k[0]);
    const LutZmm l01 = load_lut_zmm(tw.k[1]);
    const LutZmm l02 = load_lut_zmm(tw.k[2]);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
        const __m512i u0 = _mm512_xor_si512(a0, a2);
        const __m512i u1 = _mm512_xor_si512(a1, a3);
        __m512i p00, p01, r0, r1;
        gf16_mul_lut_zmm(a0, a1, l00, l01, l02, mask_0f, p00, p01);
        r0 = p00;
        r1 = p01;
        gf16_mac_streamed_zmm(r0, r1, a2, a3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_storeu_si512(x0 + i, r0);
        _mm512_storeu_si512(x1 + i, r1);
        gf16_mac_streamed_zmm(p00, p01, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_storeu_si512(x2 + i, p00);
        _mm512_storeu_si512(x3 + i, p01);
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
        const __m512i u0 = _mm512_xor_si512(a0, a2);
        const __m512i u1 = _mm512_xor_si512(a1, a3);
        __m512i p00, p01, r0, r1;
        gf16_mul_lut_zmm(a0, a1, l00, l01, l02, mask_0f, p00, p01);
        r0 = p00;
        r1 = p01;
        gf16_mac_streamed_zmm(r0, r1, a2, a3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_mask_storeu_epi8(x0 + i, m, r0);
        _mm512_mask_storeu_epi8(x1 + i, m, r1);
        gf16_mac_streamed_zmm(p00, p01, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_mask_storeu_epi8(x2 + i, m, p00);
        _mm512_mask_storeu_epi8(x3 + i, m, p01);
    }
}

void avx512_r2_lo_only_oop_gf8(uint8_t* dst,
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
        avx512_mul_add_gf8(dst, shi, w, nbytes);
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
    const LutZmm lut = load_lut_zmm(w);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i l0 = _mm512_loadu_si512(slo + i);
        const __m512i h0 = _mm512_loadu_si512(shi + i);
        const __m512i l1 = _mm512_loadu_si512(slo + i + 64u);
        const __m512i h1 = _mm512_loadu_si512(shi + i + 64u);
        _mm512_storeu_si512(dst + i, gf8_mac_lut_zmm(l0, h0, lut, mask_0f));
        _mm512_storeu_si512(dst + i + 64u, gf8_mac_lut_zmm(l1, h1, lut, mask_0f));
    }
    if (nbytes - i >= 64u) {
        const __m512i l0 = _mm512_loadu_si512(slo + i);
        const __m512i h0 = _mm512_loadu_si512(shi + i);
        _mm512_storeu_si512(dst + i, gf8_mac_lut_zmm(l0, h0, lut, mask_0f));
        i += 64u;
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const __m512i l0 = _mm512_maskz_loadu_epi8(m, slo + i);
        const __m512i h0 = _mm512_maskz_loadu_epi8(m, shi + i);
        _mm512_mask_storeu_epi8(dst + i, m, gf8_mac_lut_zmm(l0, h0, lut, mask_0f));
    }
}

void avx512_r2_lo_only_oop_gf16(uint8_t* d0,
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
        avx512_r2_lo_only_oop_gf8(d0, l0, h0, w8, nbytes);
        avx512_r2_lo_only_oop_gf8(d1, l1, h1, w8, nbytes);
        return;
    }
    if (d0 == l0 && d1 == l1) {
        avx512_mul_add_gf16(d0, d1, h0, h1, w, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const LutZmm lk0 = load_lut_zmm(tw.k0);
    const LutZmm lk1 = load_lut_zmm(tw.k1);
    const LutZmm lk2 = load_lut_zmm(tw.k2);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(l0 + i);
        __m512i x1 = _mm512_loadu_si512(l1 + i);
        const __m512i a0 = _mm512_loadu_si512(h0 + i);
        const __m512i a1 = _mm512_loadu_si512(h1 + i);
        gf16_mac_lut_zmm(x0, x1, a0, a1, lk0, lk1, lk2, mask_0f);
        _mm512_storeu_si512(d0 + i, x0);
        _mm512_storeu_si512(d1 + i, x1);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, l0 + i);
        __m512i x1 = _mm512_maskz_loadu_epi8(m, l1 + i);
        const __m512i a0 = _mm512_maskz_loadu_epi8(m, h0 + i);
        const __m512i a1 = _mm512_maskz_loadu_epi8(m, h1 + i);
        gf16_mac_lut_zmm(x0, x1, a0, a1, lk0, lk1, lk2, mask_0f);
        _mm512_mask_storeu_epi8(d0 + i, m, x0);
        _mm512_mask_storeu_epi8(d1 + i, m, x1);
    }
}

// Direct single-pass full-width GF32 low-only OOP: dst = src_lo ^ w * src_hi (0 copies, alias-safe).
CHEETAH_NOINLINE void avx512_r2_lo_only_oop_gf32_full(const PlaneSlab& dst,
                                                      size_t od,
                                                      const ConstPlaneSlab& src,
                                                      size_t olo,
                                                      size_t ohi,
                                                      uint32_t w,
                                                      size_t nbytes) noexcept {
    const Tw32Bytes tw = make_tw32_bytes(w);
    const NibblePair* tbl = kNibbleTbl.entry;
    const LutZmm l00 = load_lut_zmm(tw.k[0]);
    const LutZmm l01 = load_lut_zmm(tw.k[1]);
    const LutZmm l02 = load_lut_zmm(tw.k[2]);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const size_t po = olo + i;
        const size_t ph = ohi + i;
        const size_t pd = od + i;
        const __m512i vx0 = _mm512_loadu_si512(src.p[0] + po);
        const __m512i vx1 = _mm512_loadu_si512(src.p[1] + po);
        const __m512i vx2 = _mm512_loadu_si512(src.p[2] + po);
        const __m512i vx3 = _mm512_loadu_si512(src.p[3] + po);
        const __m512i vy0 = _mm512_loadu_si512(src.p[0] + ph);
        const __m512i vy1 = _mm512_loadu_si512(src.p[1] + ph);
        const __m512i vy2 = _mm512_loadu_si512(src.p[2] + ph);
        const __m512i vy3 = _mm512_loadu_si512(src.p[3] + ph);
        __m512i p00, p01;
        gf16_mul_lut_zmm(vy0, vy1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(vx0, p00);
        __m512i nx1 = _mm512_xor_si512(vx1, p01);
        gf16_mac_streamed_zmm(nx0, nx1, vy2, vy3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_storeu_si512(dst.p[0] + pd, nx0);
        _mm512_storeu_si512(dst.p[1] + pd, nx1);
        const __m512i u0 = _mm512_xor_si512(vy0, vy2);
        const __m512i u1 = _mm512_xor_si512(vy1, vy3);
        __m512i nx2 = _mm512_xor_si512(vx2, p00);
        __m512i nx3 = _mm512_xor_si512(vx3, p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_storeu_si512(dst.p[2] + pd, nx2);
        _mm512_storeu_si512(dst.p[3] + pd, nx3);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const size_t po = olo + i;
        const size_t ph = ohi + i;
        const size_t pd = od + i;
        const __m512i vx0 = _mm512_maskz_loadu_epi8(m, src.p[0] + po);
        const __m512i vx1 = _mm512_maskz_loadu_epi8(m, src.p[1] + po);
        const __m512i vx2 = _mm512_maskz_loadu_epi8(m, src.p[2] + po);
        const __m512i vx3 = _mm512_maskz_loadu_epi8(m, src.p[3] + po);
        const __m512i vy0 = _mm512_maskz_loadu_epi8(m, src.p[0] + ph);
        const __m512i vy1 = _mm512_maskz_loadu_epi8(m, src.p[1] + ph);
        const __m512i vy2 = _mm512_maskz_loadu_epi8(m, src.p[2] + ph);
        const __m512i vy3 = _mm512_maskz_loadu_epi8(m, src.p[3] + ph);
        __m512i p00, p01;
        gf16_mul_lut_zmm(vy0, vy1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(vx0, p00);
        __m512i nx1 = _mm512_xor_si512(vx1, p01);
        gf16_mac_streamed_zmm(nx0, nx1, vy2, vy3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_mask_storeu_epi8(dst.p[0] + pd, m, nx0);
        _mm512_mask_storeu_epi8(dst.p[1] + pd, m, nx1);
        const __m512i u0 = _mm512_xor_si512(vy0, vy2);
        const __m512i u1 = _mm512_xor_si512(vy1, vy3);
        __m512i nx2 = _mm512_xor_si512(vx2, p00);
        __m512i nx3 = _mm512_xor_si512(vx3, p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_mask_storeu_epi8(dst.p[2] + pd, m, nx2);
        _mm512_mask_storeu_epi8(dst.p[3] + pd, m, nx3);
    }
}

void avx512_r2_lo_only_oop_gf32_slab(const PlaneSlab& dst,
                                     size_t od,
                                     const ConstPlaneSlab& src,
                                     size_t olo,
                                     size_t ohi,
                                     uint32_t w,
                                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) safe_copy(dst.p[q] + od, src.p[q] + olo, nbytes);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx512_r2_lo_only_oop_gf8(dst.p[q] + od, src.p[q] + olo, src.p[q] + ohi, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx512_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo, src.p[1] + olo,
                                   src.p[0] + ohi, src.p[1] + ohi, w16, nbytes);
        avx512_r2_lo_only_oop_gf16(dst.p[2] + od, dst.p[3] + od, src.p[2] + olo, src.p[3] + olo,
                                   src.p[2] + ohi, src.p[3] + ohi, w16, nbytes);
        return;
    }
    avx512_r2_lo_only_oop_gf32_full(dst, od, src, olo, ohi, w, nbytes);
}

void avx512_bfly_r2_fwd_oop_gf8(uint8_t* dx,
                                uint8_t* dy,
                                const uint8_t* sx,
                                const uint8_t* sy,
                                uint8_t w,
                                size_t nbytes) noexcept {
    if (dx == sx && dy == sy) {
        avx512_bfly_r2_fwd_gf8(dx, dy, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
    const LutZmm lut = load_lut_zmm(w);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(sx + i);
        __m512i y0 = _mm512_loadu_si512(sy + i);
        gf8_bfly_fwd_lut_zmm(x0, y0, lut, mask_0f);
        _mm512_storeu_si512(dx + i, x0);
        _mm512_storeu_si512(dy + i, y0);
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        __m512i x0 = _mm512_maskz_loadu_epi8(m, sx + i);
        __m512i y0 = _mm512_maskz_loadu_epi8(m, sy + i);
        gf8_bfly_fwd_lut_zmm(x0, y0, lut, mask_0f);
        _mm512_mask_storeu_epi8(dx + i, m, x0);
        _mm512_mask_storeu_epi8(dy + i, m, y0);
    }
}

void avx512_bfly_r2_fwd_oop_gf16(uint8_t* dx0,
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
        avx512_bfly_r2_fwd_gf16(dx0, dx1, dy0, dy1, w, nbytes);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx512_bfly_r2_fwd_oop_gf8(dx0, dy0, sx0, sy0, w8, nbytes);
        avx512_bfly_r2_fwd_oop_gf8(dx1, dy1, sx1, sy1, w8, nbytes);
        return;
    }
    const Tw16Bytes tw = make_tw16_bytes(w);
    const LutZmm lk0 = load_lut_zmm(tw.k0);
    const LutZmm lk1 = load_lut_zmm(tw.k1);
    const LutZmm lk2 = load_lut_zmm(tw.k2);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m512i x0 = _mm512_loadu_si512(sx0 + i);
        __m512i x1 = _mm512_loadu_si512(sx1 + i);
        __m512i y0 = _mm512_loadu_si512(sy0 + i);
        __m512i y1 = _mm512_loadu_si512(sy1 + i);
        gf16_bfly_fwd_lut_zmm(x0, x1, y0, y1, lk0, lk1, lk2, mask_0f);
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
        gf16_bfly_fwd_lut_zmm(x0, x1, y0, y1, lk0, lk1, lk2, mask_0f);
        _mm512_mask_storeu_epi8(dx0 + i, m, x0);
        _mm512_mask_storeu_epi8(dx1 + i, m, x1);
        _mm512_mask_storeu_epi8(dy0 + i, m, y0);
        _mm512_mask_storeu_epi8(dy1 + i, m, y1);
    }
}

// Direct single-pass full-width GF32 forward R2 OOP: nx = sx ^ w*sy, ny = nx ^ sy (0 copies, alias-safe).
// Body takes pre-packed twiddle LUTs so row loops pack/load them once.
CHEETAH_FORCE_INLINE void bfly_r2_fwd_oop_gf32_body(const PlaneSlab& dst,
                                                    size_t odx,
                                                    size_t ody,
                                                    const ConstPlaneSlab& src,
                                                    size_t osx,
                                                    size_t osy,
                                                    const Tw32Bytes& tw,
                                                    const NibblePair* tbl,
                                                    LutZmm l00,
                                                    LutZmm l01,
                                                    LutZmm l02,
                                                    __m512i mask_0f,
                                                    size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const size_t px = osx + i;
        const size_t py = osy + i;
        const size_t qx = odx + i;
        const size_t qy = ody + i;
        const __m512i vx0 = _mm512_loadu_si512(src.p[0] + px);
        const __m512i vx1 = _mm512_loadu_si512(src.p[1] + px);
        const __m512i vx2 = _mm512_loadu_si512(src.p[2] + px);
        const __m512i vx3 = _mm512_loadu_si512(src.p[3] + px);
        const __m512i vy0 = _mm512_loadu_si512(src.p[0] + py);
        const __m512i vy1 = _mm512_loadu_si512(src.p[1] + py);
        const __m512i vy2 = _mm512_loadu_si512(src.p[2] + py);
        const __m512i vy3 = _mm512_loadu_si512(src.p[3] + py);
        __m512i p00, p01;
        gf16_mul_lut_zmm(vy0, vy1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(vx0, p00);
        __m512i nx1 = _mm512_xor_si512(vx1, p01);
        gf16_mac_streamed_zmm(nx0, nx1, vy2, vy3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_storeu_si512(dst.p[0] + qx, nx0);
        _mm512_storeu_si512(dst.p[1] + qx, nx1);
        _mm512_storeu_si512(dst.p[0] + qy, _mm512_xor_si512(nx0, vy0));
        _mm512_storeu_si512(dst.p[1] + qy, _mm512_xor_si512(nx1, vy1));
        const __m512i u0 = _mm512_xor_si512(vy0, vy2);
        const __m512i u1 = _mm512_xor_si512(vy1, vy3);
        __m512i nx2 = _mm512_xor_si512(vx2, p00);
        __m512i nx3 = _mm512_xor_si512(vx3, p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_storeu_si512(dst.p[2] + qx, nx2);
        _mm512_storeu_si512(dst.p[3] + qx, nx3);
        _mm512_storeu_si512(dst.p[2] + qy, _mm512_xor_si512(nx2, vy2));
        _mm512_storeu_si512(dst.p[3] + qy, _mm512_xor_si512(nx3, vy3));
    }
    const size_t rem = nbytes - i;
    if (rem > 0u) {
        const __mmask64 m = tail_mask64(rem);
        const size_t px = osx + i;
        const size_t py = osy + i;
        const size_t qx = odx + i;
        const size_t qy = ody + i;
        const __m512i vx0 = _mm512_maskz_loadu_epi8(m, src.p[0] + px);
        const __m512i vx1 = _mm512_maskz_loadu_epi8(m, src.p[1] + px);
        const __m512i vx2 = _mm512_maskz_loadu_epi8(m, src.p[2] + px);
        const __m512i vx3 = _mm512_maskz_loadu_epi8(m, src.p[3] + px);
        const __m512i vy0 = _mm512_maskz_loadu_epi8(m, src.p[0] + py);
        const __m512i vy1 = _mm512_maskz_loadu_epi8(m, src.p[1] + py);
        const __m512i vy2 = _mm512_maskz_loadu_epi8(m, src.p[2] + py);
        const __m512i vy3 = _mm512_maskz_loadu_epi8(m, src.p[3] + py);
        __m512i p00, p01;
        gf16_mul_lut_zmm(vy0, vy1, l00, l01, l02, mask_0f, p00, p01);
        __m512i nx0 = _mm512_xor_si512(vx0, p00);
        __m512i nx1 = _mm512_xor_si512(vx1, p01);
        gf16_mac_streamed_zmm(nx0, nx1, vy2, vy3, tbl, tw.k[3], tw.k[4], tw.k[5], mask_0f);
        _mm512_mask_storeu_epi8(dst.p[0] + qx, m, nx0);
        _mm512_mask_storeu_epi8(dst.p[1] + qx, m, nx1);
        _mm512_mask_storeu_epi8(dst.p[0] + qy, m, _mm512_xor_si512(nx0, vy0));
        _mm512_mask_storeu_epi8(dst.p[1] + qy, m, _mm512_xor_si512(nx1, vy1));
        const __m512i u0 = _mm512_xor_si512(vy0, vy2);
        const __m512i u1 = _mm512_xor_si512(vy1, vy3);
        __m512i nx2 = _mm512_xor_si512(vx2, p00);
        __m512i nx3 = _mm512_xor_si512(vx3, p01);
        gf16_mac_streamed_zmm(nx2, nx3, u0, u1, tbl, tw.k[6], tw.k[7], tw.k[8], mask_0f);
        _mm512_mask_storeu_epi8(dst.p[2] + qx, m, nx2);
        _mm512_mask_storeu_epi8(dst.p[3] + qx, m, nx3);
        _mm512_mask_storeu_epi8(dst.p[2] + qy, m, _mm512_xor_si512(nx2, vy2));
        _mm512_mask_storeu_epi8(dst.p[3] + qy, m, _mm512_xor_si512(nx3, vy3));
    }
}

CHEETAH_NOINLINE void avx512_bfly_r2_fwd_oop_gf32_full(const PlaneSlab& dst,
                                                       size_t odx,
                                                       size_t ody,
                                                       const ConstPlaneSlab& src,
                                                       size_t osx,
                                                       size_t osy,
                                                       uint32_t w,
                                                       size_t nbytes) noexcept {
    const Tw32Bytes tw = make_tw32_bytes(w);
    bfly_r2_fwd_oop_gf32_body(dst, odx, ody, src, osx, osy, tw, kNibbleTbl.entry,
                              load_lut_zmm(tw.k[0]), load_lut_zmm(tw.k[1]), load_lut_zmm(tw.k[2]),
                              _mm512_set1_epi8(0x0F), nbytes);
}

// Single-block Tier32 top-stage R2 OOP over rows [0, half): packs w and loads its LUTs once.
CHEETAH_NOINLINE void gf32_top_r2_fwd_oop_rows(const PlaneSlab& dst,
                                               const ConstPlaneSlab& src,
                                               uint32_t half,
                                               uint32_t w,
                                               size_t sb,
                                               size_t len) noexcept {
    const Tw32Bytes tw = make_tw32_bytes(w);
    const NibblePair* tbl = kNibbleTbl.entry;
    const LutZmm l00 = load_lut_zmm(tw.k[0]);
    const LutZmm l01 = load_lut_zmm(tw.k[1]);
    const LutZmm l02 = load_lut_zmm(tw.k[2]);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    for (uint32_t j = 0u; j < half; ++j) {
        const size_t odx = static_cast<size_t>(j) * dst.row_stride + sb;
        const size_t ody = static_cast<size_t>(j + half) * dst.row_stride + sb;
        const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
        const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
        bfly_r2_fwd_oop_gf32_body(dst, odx, ody, src, osx, osy, tw, tbl, l00, l01, l02, mask_0f,
                                  len);
    }
}

void avx512_bfly_r2_fwd_oop_gf32_slab(const PlaneSlab& dst,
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
            avx512_bfly_r2_fwd_oop_gf8(dst.p[q] + odx, dst.p[q] + ody, src.p[q] + osx,
                                       src.p[q] + osy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx512_bfly_r2_fwd_oop_gf16(dst.p[0] + odx, dst.p[1] + odx, dst.p[0] + ody, dst.p[1] + ody,
                                    src.p[0] + osx, src.p[1] + osx, src.p[0] + osy, src.p[1] + osy,
                                    w16, nbytes);
        avx512_bfly_r2_fwd_oop_gf16(dst.p[2] + odx, dst.p[3] + odx, dst.p[2] + ody, dst.p[3] + ody,
                                    src.p[2] + osx, src.p[3] + osx, src.p[2] + osy, src.p[3] + osy,
                                    w16, nbytes);
        return;
    }
    if (dst.p[0] + odx == src.p[0] + osx && dst.p[1] + odx == src.p[1] + osx &&
        dst.p[2] + odx == src.p[2] + osx && dst.p[3] + odx == src.p[3] + osx &&
        dst.p[0] + ody == src.p[0] + osy && dst.p[1] + ody == src.p[1] + osy &&
        dst.p[2] + ody == src.p[2] + osy && dst.p[3] + ody == src.p[3] + osy) {
        avx512_bfly_r2_fwd_gf32_impl(dst.p[0] + odx, dst.p[1] + odx, dst.p[2] + odx, dst.p[3] + odx,
                                     dst.p[0] + ody, dst.p[1] + ody, dst.p[2] + ody, dst.p[3] + ody,
                                     w, nbytes);
        return;
    }
    avx512_bfly_r2_fwd_oop_gf32_full(dst, odx, ody, src, osx, osy, w, nbytes);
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
CHEETAH_FORCE_INLINE void unroll_idx(Fn&& fn) noexcept {
    if constexpr (I < N) {
        fn(ConstIdx<I>{});
        unroll_idx<I + 1u, N>(fn);
    }
}

constexpr uint32_t kMatmulSrcBatch = 32u;

// Detect >= 16 KiB L2 power-of-two set-aliasing across borrowed source pointers
// (e.g. RegimeA_Direct at S=16..64 KiB on 2 MiB THP slabs where consecutive rows collide in L1D/L2).
// Avoids false positives on Mode 2 super-rows (20 KiB / 24 KiB pitch) and 8 KiB slabs.
CHEETAH_FORCE_INLINE bool matmul_ptrs_l2_aliased(const uint8_t* p0,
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
CHEETAH_NOINLINE void avx512_matmul_gf8_tile(uint8_t* const* dsts_tile,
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
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_loadu_si512(dsts_tile[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE { acc[idx.value] = z; });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i sv = _mm512_loadu_si512(srcs_batch[j] + pos);
                const __m512i lo_n = _mm512_and_si512(sv, mask_0f);
                const __m512i hi_n = _mm512_and_si512(_mm512_srli_epi16(sv, 4), mask_0f);
                const uint8_t* cj = mt[j];
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const LutZmm lut = load_lut_streamed_zmm(tbl, cj[r]);
                    acc[r] = gf8_mac_nib_zmm(acc[r], lo_n, hi_n, lut);
                });
            }
            unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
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
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    acc[r] = _mm512_maskz_loadu_epi8(m, dsts_tile[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE { acc[idx.value] = z; });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i sv = _mm512_maskz_loadu_epi8(m, srcs_batch[j] + pos);
                const __m512i lo_n = _mm512_and_si512(sv, mask_0f);
                const __m512i hi_n = _mm512_and_si512(_mm512_srli_epi16(sv, 4), mask_0f);
                const uint8_t* cj = mt[j];
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    const LutZmm lut = load_lut_streamed_zmm(tbl, cj[r]);
                    acc[r] = gf8_mac_nib_zmm(acc[r], lo_n, hi_n, lut);
                });
            }
            unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_mask_storeu_epi8(dsts_tile[r] + pos, m, acc[r]);
            });
        }
        sb += len;
    }
}

// Conflict-free L1D packed micro-panel for set-aliased wide GF8 matmul (e.g. S=64 KiB THP).
CHEETAH_NOINLINE void avx512_matmul_gf8_aliased_packed(uint8_t* const* dsts,
                                                       uint32_t num_dst,
                                                       const uint8_t* const* srcs,
                                                       uint32_t num_src,
                                                       const uint8_t* mat_row_major,
                                                       size_t byte_begin,
                                                       size_t byte_end,
                                                       bool accumulate) noexcept {
    constexpr uint32_t kPackJb = 12u;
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
CHEETAH_FORCE_INLINE void avx512_matmul_gf16_accum_col(__m512i v0,
                                                       __m512i v1,
                                                       const NibblePair* tbl,
                                                       const Tw16Bytes* cj,
                                                       __m512i mask_0f,
                                                       __m512i (&a0)[NR],
                                                       __m512i (&a1)[NR]) noexcept {
    {
        const __m512i lo0 = _mm512_and_si512(v0, mask_0f);
        const __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
        unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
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
        unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a0[r] = gf8_mac_nib_zmm(a0[r], lo1, hi1, load_lut_streamed_zmm(tbl, cj[r].k1));
        });
    }
    {
        const __m512i vs = _mm512_xor_si512(v0, v1);
        const __m512i los = _mm512_and_si512(vs, mask_0f);
        const __m512i his = _mm512_and_si512(_mm512_srli_epi16(vs, 4), mask_0f);
        unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = decltype(idx)::value;
            a1[r] = gf8_mac_nib_zmm(a1[r], los, his, load_lut_streamed_zmm(tbl, cj[r].k2));
        });
    }
}

// GF16: NR <= 8 using 3 two-nibble passes (16 acc + 1 mask_0f + 2 raw + 2 nibbles + 4 LUT/shuf = 25/32 ZMMs).
// Compile-time unroll_idx<0, NR> guarantees 100% ZMM register scalarization (0 spills on GCC 13 & Clang 20).
template <uint32_t NR>
CHEETAH_NOINLINE void avx512_matmul_gf16_tile(uint8_t* const (&d0)[NR],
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
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_loadu_si512(d0[r] + pos);
                    a1[r] = _mm512_loadu_si512(d1[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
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
            unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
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
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_maskz_loadu_epi8(m, d0[r] + pos);
                    a1[r] = _mm512_maskz_loadu_epi8(m, d1[r] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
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
            unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_mask_storeu_epi8(d0[r] + pos, m, a0[r]);
                _mm512_mask_storeu_epi8(d1[r] + pos, m, a1[r]);
            });
        }
        sb += len;
    }
}

// Conflict-free L1D packed micro-panel for set-aliased wide GF16 matmul (e.g. S=64 KiB THP).
CHEETAH_NOINLINE void avx512_matmul_gf16_aliased_packed(PlaneRows dsts,
                                                        uint32_t num_dst,
                                                        ConstPlaneRows srcs,
                                                        uint32_t num_src,
                                                        const uint16_t* mat_row_major,
                                                        size_t byte_begin,
                                                        size_t byte_end,
                                                        bool accumulate) noexcept {
    constexpr uint32_t kPackJb = 12u;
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

// GF32: NR <= 3 with per-phase nibble extraction and 3-phase Karatsuba MAC:
//   12 acc + 1 mask_0f + 4 raw planes + 6 phase nibbles + 4 LUT/shuf = 27 / 32 ZMMs -> 0 ZMM spills!
//   Explicit CHEETAH_FORCE_INLINE + compile-time unroll_idx prevents outlining & stack arrays!
template <uint32_t NR>
CHEETAH_FORCE_INLINE void avx512_matmul_gf32_accum_col(__m512i v0,
                                                       __m512i v1,
                                                       __m512i v2,
                                                       __m512i v3,
                                                       const NibblePair* tbl,
                                                       const Tw32Bytes* cj,
                                                       __m512i mask_0f,
                                                       __m512i (&a0)[NR],
                                                       __m512i (&a1)[NR],
                                                       __m512i (&a2)[NR],
                                                       __m512i (&a3)[NR]) noexcept {
    __m512i lo0 = _mm512_and_si512(v0, mask_0f);
    __m512i hi0 = _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask_0f);
    __m512i lo1 = _mm512_and_si512(v1, mask_0f);
    __m512i hi1 = _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask_0f);
    // Phase 1: (v0, v1) * w0 -> all 4 planes
    {
        const __m512i lo01 = _mm512_xor_si512(lo0, lo1);
        const __m512i hi01 = _mm512_xor_si512(hi0, hi1);
        unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = idx.value;
            const uint8_t* tk = cj[r].k;
            const __m512i q0 = gf8_mul_nib_zmm(lo0, hi0, load_lut_streamed_zmm(tbl, tk[0]));
            const __m512i t0 = gf8_mac_nib_zmm(q0, lo1, hi1, load_lut_streamed_zmm(tbl, tk[1]));
            a0[r] = _mm512_xor_si512(a0[r], t0);
            a2[r] = _mm512_xor_si512(a2[r], t0);
            const __m512i t1 = gf8_mac_nib_zmm(q0, lo01, hi01, load_lut_streamed_zmm(tbl, tk[2]));
            a1[r] = _mm512_xor_si512(a1[r], t1);
            a3[r] = _mm512_xor_si512(a3[r], t1);
        });
    }
    // Phase 2: (v2, v3) * (beta * w1) -> (a0, a1)
    {
        const __m512i lo2 = _mm512_and_si512(v2, mask_0f);
        const __m512i hi2 = _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask_0f);
        const __m512i lo3 = _mm512_and_si512(v3, mask_0f);
        const __m512i hi3 = _mm512_and_si512(_mm512_srli_epi16(v3, 4), mask_0f);
        const __m512i lo23 = _mm512_xor_si512(lo2, lo3);
        const __m512i hi23 = _mm512_xor_si512(hi2, hi3);
        unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = idx.value;
            const uint8_t* tk = cj[r].k;
            const LutZmm l3 = load_lut_streamed_zmm(tbl, tk[3]);
            const __m512i p_lo = _mm512_shuffle_epi8(l3.lo, lo2);
            const __m512i p_hi = _mm512_shuffle_epi8(l3.hi, hi2);
            a0[r] = zmm_xor3(a0[r], p_lo, p_hi);
            a1[r] = zmm_xor3(a1[r], p_lo, p_hi);
            a0[r] = gf8_mac_nib_zmm(a0[r], lo3, hi3, load_lut_streamed_zmm(tbl, tk[4]));
            a1[r] = gf8_mac_nib_zmm(a1[r], lo23, hi23, load_lut_streamed_zmm(tbl, tk[5]));
        });
    }
    // Phase 3: (v0^v2, v1^v3) * (w0^w1) -> (a2, a3)
    {
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        lo0 = _mm512_and_si512(u0, mask_0f);
        hi0 = _mm512_and_si512(_mm512_srli_epi16(u0, 4), mask_0f);
        lo1 = _mm512_and_si512(u1, mask_0f);
        hi1 = _mm512_and_si512(_mm512_srli_epi16(u1, 4), mask_0f);
        const __m512i lou01 = _mm512_xor_si512(lo0, lo1);
        const __m512i hiu01 = _mm512_xor_si512(hi0, hi1);
        unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
            constexpr uint32_t r = idx.value;
            const uint8_t* tk = cj[r].k;
            const LutZmm l6 = load_lut_streamed_zmm(tbl, tk[6]);
            const __m512i p_lo = _mm512_shuffle_epi8(l6.lo, lo0);
            const __m512i p_hi = _mm512_shuffle_epi8(l6.hi, hi0);
            a2[r] = zmm_xor3(a2[r], p_lo, p_hi);
            a3[r] = zmm_xor3(a3[r], p_lo, p_hi);
            a2[r] = gf8_mac_nib_zmm(a2[r], lo1, hi1, load_lut_streamed_zmm(tbl, tk[7]));
            a3[r] = gf8_mac_nib_zmm(a3[r], lou01, hiu01, load_lut_streamed_zmm(tbl, tk[8]));
        });
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void avx512_matmul_gf32_tile(uint8_t* const (&dp)[NR][4],
                                              const uint8_t* const (*sp)[4],
                                              uint32_t jb,
                                              const Tw32Bytes (*mt)[NR],
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accum) noexcept {
    constexpr size_t kTileBytes = 1024u;
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);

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
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_loadu_si512(dp[r][0] + pos);
                    a1[r] = _mm512_loadu_si512(dp[r][1] + pos);
                    a2[r] = _mm512_loadu_si512(dp[r][2] + pos);
                    a3[r] = _mm512_loadu_si512(dp[r][3] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = z;
                    a1[r] = z;
                    a2[r] = z;
                    a3[r] = z;
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_loadu_si512(sp[j][0] + pos);
                const __m512i v1 = _mm512_loadu_si512(sp[j][1] + pos);
                const __m512i v2 = _mm512_loadu_si512(sp[j][2] + pos);
                const __m512i v3 = _mm512_loadu_si512(sp[j][3] + pos);
                avx512_matmul_gf32_accum_col<NR>(v0, v1, v2, v3, tbl, mt[j], mask_0f, a0, a1, a2,
                                                 a3);
            }
            unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_storeu_si512(dp[r][0] + pos, a0[r]);
                _mm512_storeu_si512(dp[r][1] + pos, a1[r]);
                _mm512_storeu_si512(dp[r][2] + pos, a2[r]);
                _mm512_storeu_si512(dp[r][3] + pos, a3[r]);
            });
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
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = _mm512_maskz_loadu_epi8(m, dp[r][0] + pos);
                    a1[r] = _mm512_maskz_loadu_epi8(m, dp[r][1] + pos);
                    a2[r] = _mm512_maskz_loadu_epi8(m, dp[r][2] + pos);
                    a3[r] = _mm512_maskz_loadu_epi8(m, dp[r][3] + pos);
                });
            } else {
                const __m512i z = _mm512_setzero_si512();
                unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                    constexpr uint32_t r = idx.value;
                    a0[r] = z;
                    a1[r] = z;
                    a2[r] = z;
                    a3[r] = z;
                });
            }
            for (uint32_t j = 0u; j < jb; ++j) {
                const __m512i v0 = _mm512_maskz_loadu_epi8(m, sp[j][0] + pos);
                const __m512i v1 = _mm512_maskz_loadu_epi8(m, sp[j][1] + pos);
                const __m512i v2 = _mm512_maskz_loadu_epi8(m, sp[j][2] + pos);
                const __m512i v3 = _mm512_maskz_loadu_epi8(m, sp[j][3] + pos);
                avx512_matmul_gf32_accum_col<NR>(v0, v1, v2, v3, tbl, mt[j], mask_0f, a0, a1, a2,
                                                 a3);
            }
            unroll_idx<0u, NR>([&](auto idx) CHEETAH_AVX512_LAMBDA_INLINE {
                constexpr uint32_t r = idx.value;
                _mm512_mask_storeu_epi8(dp[r][0] + pos, m, a0[r]);
                _mm512_mask_storeu_epi8(dp[r][1] + pos, m, a1[r]);
                _mm512_mask_storeu_epi8(dp[r][2] + pos, m, a2[r]);
                _mm512_mask_storeu_epi8(dp[r][3] + pos, m, a3[r]);
            });
        }
        sb += len;
    }
}

// Conflict-free L1D packed micro-panel for set-aliased wide GF32 matmul (e.g. S=64 KiB THP).
CHEETAH_NOINLINE void avx512_matmul_gf32_aliased_packed(PlaneRows dsts,
                                                        uint32_t num_dst,
                                                        ConstPlaneRows srcs,
                                                        uint32_t num_src,
                                                        const uint32_t* mat_row_major,
                                                        size_t byte_begin,
                                                        size_t byte_end,
                                                        bool accumulate) noexcept {
    constexpr uint32_t kPackJb = 12u;
    constexpr size_t kPackTw = 256u;
    constexpr uint32_t kHoistGroups3 = 6u;  // up to 18 dst rows hoisted once per cb (1.9 KiB, frame < 16 KiB)
    alignas(64) uint8_t sp_buf[kPackJb][4][kPackTw];
    const uint8_t* sp[kPackJb][4] = {};
    for (uint32_t j = 0u; j < kPackJb; ++j) {
        for (uint32_t q = 0u; q < 4u; ++q) sp[j][q] = sp_buf[j][q];
    }

    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(kPackJb, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        Tw32Bytes mt3_hoist[kHoistGroups3][kPackJb][3];
        Tw32Bytes mt2_hoist[kPackJb][2];
        Tw32Bytes mt1_hoist[kPackJb][1];
        {
            uint32_t r0 = 0u;
            for (uint32_t g = 0u; num_dst - r0 >= 3u && g < kHoistGroups3; r0 += 3u, ++g) {
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const uint32_t* mrow =
                        mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt3_hoist[g][j][r] = make_tw32_bytes(mrow[j]);
                }
            }
            const uint32_t rt = (num_dst / 3u) * 3u;
            const uint32_t rem = num_dst - rt;
            if (rem == 2u) {
                for (uint32_t r = 0u; r < 2u; ++r) {
                    const uint32_t* mrow =
                        mat_row_major + static_cast<size_t>(rt + r) * num_src + cb;
                    for (uint32_t j = 0u; j < jb; ++j) mt2_hoist[j][r] = make_tw32_bytes(mrow[j]);
                }
            } else if (rem == 1u) {
                const uint32_t* mrow = mat_row_major + static_cast<size_t>(rt) * num_src + cb;
                for (uint32_t j = 0u; j < jb; ++j) mt1_hoist[j][0] = make_tw32_bytes(mrow[j]);
            }
        }
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kPackTw, byte_end - sb);
            for (uint32_t j = 0u; j < jb; ++j) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memcpy(sp_buf[j][q], pr_const(srcs, q, cb + j) + sb, len);
                }
            }
            uint32_t r0 = 0u;
            uint32_t g = 0u;
            for (; num_dst - r0 >= 3u; r0 += 3u, ++g) {
                uint8_t* dp[3][4];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t r = 0u; r < 3u; ++r) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__GNUC__) && !defined(__clang__)
                        asm volatile("" : "+r"(q));
#endif
                        dp[r][q] = pr_mut(dsts, q, r0 + r) + sb;
                    }
                }
                if (g < kHoistGroups3) {
                    avx512_matmul_gf32_tile<3u>(dp, sp, jb, mt3_hoist[g], 0u, len, accum);
                } else {
                    Tw32Bytes mt[kPackJb][3];
                    for (uint32_t r = 0u; r < 3u; ++r) {
                        const uint32_t* mrow =
                            mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
                        for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw32_bytes(mrow[j]);
                    }
                    avx512_matmul_gf32_tile<3u>(dp, sp, jb, mt, 0u, len, accum);
                }
            }
            if (num_dst - r0 >= 2u) {
                uint8_t* dp[2][4];
                for (uint32_t r = 0u; r < 2u; ++r) {
                    for (uint32_t q = 0u; q < 4u; ++q) dp[r][q] = pr_mut(dsts, q, r0 + r) + sb;
                }
                avx512_matmul_gf32_tile<2u>(dp, sp, jb, mt2_hoist, 0u, len, accum);
                r0 += 2u;
            }
            if (r0 < num_dst) {
                uint8_t* dp[1][4];
                for (uint32_t q = 0u; q < 4u; ++q) dp[0][q] = pr_mut(dsts, q, r0) + sb;
                avx512_matmul_gf32_tile<1u>(dp, sp, jb, mt1_hoist, 0u, len, accum);
            }
            sb += len;
        }
        cb += jb;
    }
}

void avx512_matmul_gf32(PlaneRows dsts,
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
    if (num_src >= 12u && (byte_end - byte_begin) >= 1024u &&
        matmul_ptrs_l2_aliased(pr_const(srcs, 0u, 0u), pr_const(srcs, 0u, 1u),
                               pr_const(srcs, 0u, 2u), pr_const(srcs, 0u, 3u))) {
        avx512_matmul_gf32_aliased_packed(dsts, num_dst, srcs, num_src, mat_row_major, byte_begin,
                                          byte_end, accumulate);
        return;
    }
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t jb = min_u32(kMatmulSrcBatch, num_src - cb);
        const bool accum = accumulate || (cb > 0u);
        const uint8_t* sp[kMatmulSrcBatch][4];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t j = 0u; j < jb; ++j) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (uint32_t q = 0u; q < 4u; ++q) sp[j][q] = pr_const(srcs, q, cb + j);
        }
        uint32_t r0 = 0u;
        for (; num_dst - r0 >= 3u; r0 += 3u) {
            uint8_t* dp[3][4];
            Tw32Bytes mt[kMatmulSrcBatch][3];
            for (uint32_t r = 0u; r < 3u; ++r) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) dp[r][q] = pr_mut(dsts, q, r0 + r);
                const uint32_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw32_bytes(mrow[j]);
            }
            avx512_matmul_gf32_tile<3u>(dp, sp, jb, mt, byte_begin, byte_end, accum);
        }
        if (num_dst - r0 >= 2u) {
            uint8_t* dp[2][4];
            Tw32Bytes mt[kMatmulSrcBatch][2];
            for (uint32_t r = 0u; r < 2u; ++r) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) dp[r][q] = pr_mut(dsts, q, r0 + r);
                const uint32_t* mrow = mat_row_major + static_cast<size_t>(r0 + r) * num_src + cb;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t j = 0u; j < jb; ++j) mt[j][r] = make_tw32_bytes(mrow[j]);
            }
            avx512_matmul_gf32_tile<2u>(dp, sp, jb, mt, byte_begin, byte_end, accum);
            r0 += 2u;
        }
        if (r0 < num_dst) {
            uint8_t* dp[1][4];
            Tw32Bytes mt[kMatmulSrcBatch][1];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (uint32_t q = 0u; q < 4u; ++q) dp[0][q] = pr_mut(dsts, q, r0);
            const uint32_t* mrow = mat_row_major + static_cast<size_t>(r0) * num_src + cb;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (uint32_t j = 0u; j < jb; ++j) mt[j][0] = make_tw32_bytes(mrow[j]);
            avx512_matmul_gf32_tile<1u>(dp, sp, jb, mt, byte_begin, byte_end, accum);
        }
        cb += jb;
    }
}

// ============================================================================
// 4. Fused Radix-8 GF(2^8), Fused Radix-4 PhiLCH16, Fused Radix-4 PhiLCH32
// ============================================================================

// --- 4a. GF(2^8) Fused Radix-8: ALL 7 LUT pairs hoisted (14 ZMMs, 12 for ZTop) + 8 data + 1 mask + 3 temps = 26/32 ZMMs, 0 spills! ---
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
    const size_t full_len = len & ~size_t{63u};
    const size_t tail = len & size_t{63u};
    if (full_len > 0u) {
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l2 = load_lut_zmm(w2);
        const LutZmm l10 = load_lut_zmm(w10);
        const LutZmm l11 = load_lut_zmm(w11);
        const LutZmm l00 = load_lut_zmm(w00);
        const LutZmm l01 = load_lut_zmm(w01);
        const LutZmm l02 = load_lut_zmm(w02);
        const LutZmm l03 = load_lut_zmm(w03);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* p0 = base + static_cast<size_t>(j) * row_stride;
            uint8_t* p4 = p0 + s4;
            for (size_t off = 0u; off < full_len; off += 64u) {
                __m512i a0 = _mm512_loadu_si512(p0 + off);
                __m512i a1 = _mm512_loadu_si512(p0 + s1 + off);
                __m512i a2 = _mm512_loadu_si512(p0 + s2 + off);
                __m512i a3 = _mm512_loadu_si512(p0 + s3 + off);
                __m512i a4 = _mm512_loadu_si512(p4 + off);
                __m512i a5 = _mm512_loadu_si512(p4 + s1 + off);
                __m512i a6 = _mm512_loadu_si512(p4 + s2 + off);
                __m512i a7 = _mm512_loadu_si512(p4 + s3 + off);
                if constexpr (ZTop) {
                    a4 = _mm512_xor_si512(a4, a0);
                    a5 = _mm512_xor_si512(a5, a1);
                    a6 = _mm512_xor_si512(a6, a2);
                    a7 = _mm512_xor_si512(a7, a3);
                } else {
                    gf8_bfly_fwd_lut_zmm(a0, a4, l2, mask_0f);
                    gf8_bfly_fwd_lut_zmm(a1, a5, l2, mask_0f);
                    gf8_bfly_fwd_lut_zmm(a2, a6, l2, mask_0f);
                    gf8_bfly_fwd_lut_zmm(a3, a7, l2, mask_0f);
                }
                gf8_bfly_fwd_lut_zmm(a0, a2, l10, mask_0f);
                gf8_bfly_fwd_lut_zmm(a1, a3, l10, mask_0f);
                gf8_bfly_fwd_lut_zmm(a4, a6, l11, mask_0f);
                gf8_bfly_fwd_lut_zmm(a5, a7, l11, mask_0f);
                gf8_bfly_fwd_lut_zmm(a0, a1, l00, mask_0f);
                gf8_bfly_fwd_lut_zmm(a2, a3, l01, mask_0f);
                gf8_bfly_fwd_lut_zmm(a4, a5, l02, mask_0f);
                gf8_bfly_fwd_lut_zmm(a6, a7, l03, mask_0f);
                _mm512_storeu_si512(p0 + off, a0);
                _mm512_storeu_si512(p0 + s1 + off, a1);
                _mm512_storeu_si512(p0 + s2 + off, a2);
                _mm512_storeu_si512(p0 + s3 + off, a3);
                _mm512_storeu_si512(p4 + off, a4);
                _mm512_storeu_si512(p4 + s1 + off, a5);
                _mm512_storeu_si512(p4 + s2 + off, a6);
                _mm512_storeu_si512(p4 + s3 + off, a7);
            }
        }
    }
    if (tail > 0u) {
        const __mmask64 m = tail_mask64(tail);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l2 = load_lut_zmm(w2);
        const LutZmm l10 = load_lut_zmm(w10);
        const LutZmm l11 = load_lut_zmm(w11);
        const LutZmm l00 = load_lut_zmm(w00);
        const LutZmm l01 = load_lut_zmm(w01);
        const LutZmm l02 = load_lut_zmm(w02);
        const LutZmm l03 = load_lut_zmm(w03);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* p0 = base + static_cast<size_t>(j) * row_stride + full_len;
            uint8_t* p4 = p0 + s4;
            __m512i a0 = _mm512_maskz_loadu_epi8(m, p0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, p0 + s1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, p0 + s2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, p0 + s3);
            __m512i a4 = _mm512_maskz_loadu_epi8(m, p4);
            __m512i a5 = _mm512_maskz_loadu_epi8(m, p4 + s1);
            __m512i a6 = _mm512_maskz_loadu_epi8(m, p4 + s2);
            __m512i a7 = _mm512_maskz_loadu_epi8(m, p4 + s3);
            if constexpr (ZTop) {
                a4 = _mm512_xor_si512(a4, a0);
                a5 = _mm512_xor_si512(a5, a1);
                a6 = _mm512_xor_si512(a6, a2);
                a7 = _mm512_xor_si512(a7, a3);
            } else {
                gf8_bfly_fwd_lut_zmm(a0, a4, l2, mask_0f);
                gf8_bfly_fwd_lut_zmm(a1, a5, l2, mask_0f);
                gf8_bfly_fwd_lut_zmm(a2, a6, l2, mask_0f);
                gf8_bfly_fwd_lut_zmm(a3, a7, l2, mask_0f);
            }
            gf8_bfly_fwd_lut_zmm(a0, a2, l10, mask_0f);
            gf8_bfly_fwd_lut_zmm(a1, a3, l10, mask_0f);
            gf8_bfly_fwd_lut_zmm(a4, a6, l11, mask_0f);
            gf8_bfly_fwd_lut_zmm(a5, a7, l11, mask_0f);
            gf8_bfly_fwd_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_fwd_lut_zmm(a2, a3, l01, mask_0f);
            gf8_bfly_fwd_lut_zmm(a4, a5, l02, mask_0f);
            gf8_bfly_fwd_lut_zmm(a6, a7, l03, mask_0f);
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
    const size_t full_len = len & ~size_t{63u};
    const size_t tail = len & size_t{63u};
    if (full_len > 0u) {
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l2 = load_lut_zmm(w2);
        const LutZmm l10 = load_lut_zmm(w10);
        const LutZmm l11 = load_lut_zmm(w11);
        const LutZmm l00 = load_lut_zmm(w00);
        const LutZmm l01 = load_lut_zmm(w01);
        const LutZmm l02 = load_lut_zmm(w02);
        const LutZmm l03 = load_lut_zmm(w03);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* p0 = base + static_cast<size_t>(j) * row_stride;
            uint8_t* p4 = p0 + s4;
            for (size_t off = 0u; off < full_len; off += 64u) {
                __m512i a0 = _mm512_loadu_si512(p0 + off);
                __m512i a1 = _mm512_loadu_si512(p0 + s1 + off);
                __m512i a2 = _mm512_loadu_si512(p0 + s2 + off);
                __m512i a3 = _mm512_loadu_si512(p0 + s3 + off);
                __m512i a4 = _mm512_loadu_si512(p4 + off);
                __m512i a5 = _mm512_loadu_si512(p4 + s1 + off);
                __m512i a6 = _mm512_loadu_si512(p4 + s2 + off);
                __m512i a7 = _mm512_loadu_si512(p4 + s3 + off);
                gf8_bfly_inv_lut_zmm(a0, a1, l00, mask_0f);
                gf8_bfly_inv_lut_zmm(a2, a3, l01, mask_0f);
                gf8_bfly_inv_lut_zmm(a4, a5, l02, mask_0f);
                gf8_bfly_inv_lut_zmm(a6, a7, l03, mask_0f);
                gf8_bfly_inv_lut_zmm(a0, a2, l10, mask_0f);
                gf8_bfly_inv_lut_zmm(a1, a3, l10, mask_0f);
                gf8_bfly_inv_lut_zmm(a4, a6, l11, mask_0f);
                gf8_bfly_inv_lut_zmm(a5, a7, l11, mask_0f);
                if constexpr (ZTop) {
                    a4 = _mm512_xor_si512(a4, a0);
                    a5 = _mm512_xor_si512(a5, a1);
                    a6 = _mm512_xor_si512(a6, a2);
                    a7 = _mm512_xor_si512(a7, a3);
                } else {
                    gf8_bfly_inv_lut_zmm(a0, a4, l2, mask_0f);
                    gf8_bfly_inv_lut_zmm(a1, a5, l2, mask_0f);
                    gf8_bfly_inv_lut_zmm(a2, a6, l2, mask_0f);
                    gf8_bfly_inv_lut_zmm(a3, a7, l2, mask_0f);
                }
                _mm512_storeu_si512(p0 + off, a0);
                _mm512_storeu_si512(p0 + s1 + off, a1);
                _mm512_storeu_si512(p0 + s2 + off, a2);
                _mm512_storeu_si512(p0 + s3 + off, a3);
                _mm512_storeu_si512(p4 + off, a4);
                _mm512_storeu_si512(p4 + s1 + off, a5);
                _mm512_storeu_si512(p4 + s2 + off, a6);
                _mm512_storeu_si512(p4 + s3 + off, a7);
            }
        }
    }
    if (tail > 0u) {
        const __mmask64 m = tail_mask64(tail);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l2 = load_lut_zmm(w2);
        const LutZmm l10 = load_lut_zmm(w10);
        const LutZmm l11 = load_lut_zmm(w11);
        const LutZmm l00 = load_lut_zmm(w00);
        const LutZmm l01 = load_lut_zmm(w01);
        const LutZmm l02 = load_lut_zmm(w02);
        const LutZmm l03 = load_lut_zmm(w03);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* p0 = base + static_cast<size_t>(j) * row_stride + full_len;
            uint8_t* p4 = p0 + s4;
            __m512i a0 = _mm512_maskz_loadu_epi8(m, p0);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, p0 + s1);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, p0 + s2);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, p0 + s3);
            __m512i a4 = _mm512_maskz_loadu_epi8(m, p4);
            __m512i a5 = _mm512_maskz_loadu_epi8(m, p4 + s1);
            __m512i a6 = _mm512_maskz_loadu_epi8(m, p4 + s2);
            __m512i a7 = _mm512_maskz_loadu_epi8(m, p4 + s3);
            gf8_bfly_inv_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_inv_lut_zmm(a2, a3, l01, mask_0f);
            gf8_bfly_inv_lut_zmm(a4, a5, l02, mask_0f);
            gf8_bfly_inv_lut_zmm(a6, a7, l03, mask_0f);
            gf8_bfly_inv_lut_zmm(a0, a2, l10, mask_0f);
            gf8_bfly_inv_lut_zmm(a1, a3, l10, mask_0f);
            gf8_bfly_inv_lut_zmm(a4, a6, l11, mask_0f);
            gf8_bfly_inv_lut_zmm(a5, a7, l11, mask_0f);
            if constexpr (ZTop) {
                a4 = _mm512_xor_si512(a4, a0);
                a5 = _mm512_xor_si512(a5, a1);
                a6 = _mm512_xor_si512(a6, a2);
                a7 = _mm512_xor_si512(a7, a3);
            } else {
                gf8_bfly_inv_lut_zmm(a0, a4, l2, mask_0f);
                gf8_bfly_inv_lut_zmm(a1, a5, l2, mask_0f);
                gf8_bfly_inv_lut_zmm(a2, a6, l2, mask_0f);
                gf8_bfly_inv_lut_zmm(a3, a7, l2, mask_0f);
            }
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

// GF8 Fused Radix-4: 3 hoisted LUT pairs (6 ZMMs) + 2x unrolled 8 data + 1 mask + 4 temps = 19/32 ZMMs!
template <bool ZTop>
CHEETAH_NOINLINE void gf8_r4_fwd_group(uint8_t* base,
                                       size_t stride,
                                       uint32_t count,
                                       size_t row_stride,
                                       uint8_t w1,
                                       uint8_t w00,
                                       uint8_t w01,
                                       size_t len) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const LutZmm l1 = load_lut_zmm(w1);
    const LutZmm l00 = load_lut_zmm(w00);
    const LutZmm l01 = load_lut_zmm(w01);
    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* r0 = base + static_cast<size_t>(j) * row_stride;
        uint8_t* r1 = r0 + stride;
        uint8_t* r2 = r1 + stride;
        uint8_t* r3 = r2 + stride;
        size_t i = 0u;
        for (; len - i >= 128u; i += 128u) {
            __m512i a0 = _mm512_loadu_si512(r0 + i);
            __m512i a1 = _mm512_loadu_si512(r1 + i);
            __m512i a2 = _mm512_loadu_si512(r2 + i);
            __m512i a3 = _mm512_loadu_si512(r3 + i);
            __m512i b0 = _mm512_loadu_si512(r0 + i + 64u);
            __m512i b1 = _mm512_loadu_si512(r1 + i + 64u);
            __m512i b2 = _mm512_loadu_si512(r2 + i + 64u);
            __m512i b3 = _mm512_loadu_si512(r3 + i + 64u);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                b2 = _mm512_xor_si512(b2, b0);
                a3 = _mm512_xor_si512(a3, a1);
                b3 = _mm512_xor_si512(b3, b1);
            } else {
                gf8_bfly_fwd_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_fwd_lut_zmm(b0, b2, l1, mask_0f);
                gf8_bfly_fwd_lut_zmm(a1, a3, l1, mask_0f);
                gf8_bfly_fwd_lut_zmm(b1, b3, l1, mask_0f);
            }
            gf8_bfly_fwd_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_fwd_lut_zmm(b0, b1, l00, mask_0f);
            gf8_bfly_fwd_lut_zmm(a2, a3, l01, mask_0f);
            gf8_bfly_fwd_lut_zmm(b2, b3, l01, mask_0f);
            _mm512_storeu_si512(r0 + i, a0);
            _mm512_storeu_si512(r1 + i, a1);
            _mm512_storeu_si512(r2 + i, a2);
            _mm512_storeu_si512(r3 + i, a3);
            _mm512_storeu_si512(r0 + i + 64u, b0);
            _mm512_storeu_si512(r1 + i + 64u, b1);
            _mm512_storeu_si512(r2 + i + 64u, b2);
            _mm512_storeu_si512(r3 + i + 64u, b3);
        }
        if (len - i >= 64u) {
            __m512i a0 = _mm512_loadu_si512(r0 + i);
            __m512i a1 = _mm512_loadu_si512(r1 + i);
            __m512i a2 = _mm512_loadu_si512(r2 + i);
            __m512i a3 = _mm512_loadu_si512(r3 + i);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_fwd_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_fwd_lut_zmm(a1, a3, l1, mask_0f);
            }
            gf8_bfly_fwd_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_fwd_lut_zmm(a2, a3, l01, mask_0f);
            _mm512_storeu_si512(r0 + i, a0);
            _mm512_storeu_si512(r1 + i, a1);
            _mm512_storeu_si512(r2 + i, a2);
            _mm512_storeu_si512(r3 + i, a3);
            i += 64u;
        }
        const size_t rem = len - i;
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i a0 = _mm512_maskz_loadu_epi8(m, r0 + i);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, r1 + i);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, r2 + i);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, r3 + i);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_fwd_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_fwd_lut_zmm(a1, a3, l1, mask_0f);
            }
            gf8_bfly_fwd_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_fwd_lut_zmm(a2, a3, l01, mask_0f);
            _mm512_mask_storeu_epi8(r0 + i, m, a0);
            _mm512_mask_storeu_epi8(r1 + i, m, a1);
            _mm512_mask_storeu_epi8(r2 + i, m, a2);
            _mm512_mask_storeu_epi8(r3 + i, m, a3);
        }
    }
}

template <bool ZTop>
CHEETAH_NOINLINE void gf8_r4_inv_group(uint8_t* base,
                                       size_t stride,
                                       uint32_t count,
                                       size_t row_stride,
                                       uint8_t w1,
                                       uint8_t w00,
                                       uint8_t w01,
                                       size_t len) noexcept {
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const LutZmm l1 = load_lut_zmm(w1);
    const LutZmm l00 = load_lut_zmm(w00);
    const LutZmm l01 = load_lut_zmm(w01);
    for (uint32_t j = 0u; j < count; ++j) {
        uint8_t* r0 = base + static_cast<size_t>(j) * row_stride;
        uint8_t* r1 = r0 + stride;
        uint8_t* r2 = r1 + stride;
        uint8_t* r3 = r2 + stride;
        size_t i = 0u;
        for (; len - i >= 128u; i += 128u) {
            __m512i a0 = _mm512_loadu_si512(r0 + i);
            __m512i a1 = _mm512_loadu_si512(r1 + i);
            __m512i a2 = _mm512_loadu_si512(r2 + i);
            __m512i a3 = _mm512_loadu_si512(r3 + i);
            __m512i b0 = _mm512_loadu_si512(r0 + i + 64u);
            __m512i b1 = _mm512_loadu_si512(r1 + i + 64u);
            __m512i b2 = _mm512_loadu_si512(r2 + i + 64u);
            __m512i b3 = _mm512_loadu_si512(r3 + i + 64u);
            gf8_bfly_inv_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_inv_lut_zmm(b0, b1, l00, mask_0f);
            gf8_bfly_inv_lut_zmm(a2, a3, l01, mask_0f);
            gf8_bfly_inv_lut_zmm(b2, b3, l01, mask_0f);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                b2 = _mm512_xor_si512(b2, b0);
                a3 = _mm512_xor_si512(a3, a1);
                b3 = _mm512_xor_si512(b3, b1);
            } else {
                gf8_bfly_inv_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_inv_lut_zmm(b0, b2, l1, mask_0f);
                gf8_bfly_inv_lut_zmm(a1, a3, l1, mask_0f);
                gf8_bfly_inv_lut_zmm(b1, b3, l1, mask_0f);
            }
            _mm512_storeu_si512(r0 + i, a0);
            _mm512_storeu_si512(r1 + i, a1);
            _mm512_storeu_si512(r2 + i, a2);
            _mm512_storeu_si512(r3 + i, a3);
            _mm512_storeu_si512(r0 + i + 64u, b0);
            _mm512_storeu_si512(r1 + i + 64u, b1);
            _mm512_storeu_si512(r2 + i + 64u, b2);
            _mm512_storeu_si512(r3 + i + 64u, b3);
        }
        if (len - i >= 64u) {
            __m512i a0 = _mm512_loadu_si512(r0 + i);
            __m512i a1 = _mm512_loadu_si512(r1 + i);
            __m512i a2 = _mm512_loadu_si512(r2 + i);
            __m512i a3 = _mm512_loadu_si512(r3 + i);
            gf8_bfly_inv_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_inv_lut_zmm(a2, a3, l01, mask_0f);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_inv_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_inv_lut_zmm(a1, a3, l1, mask_0f);
            }
            _mm512_storeu_si512(r0 + i, a0);
            _mm512_storeu_si512(r1 + i, a1);
            _mm512_storeu_si512(r2 + i, a2);
            _mm512_storeu_si512(r3 + i, a3);
            i += 64u;
        }
        const size_t rem = len - i;
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i a0 = _mm512_maskz_loadu_epi8(m, r0 + i);
            __m512i a1 = _mm512_maskz_loadu_epi8(m, r1 + i);
            __m512i a2 = _mm512_maskz_loadu_epi8(m, r2 + i);
            __m512i a3 = _mm512_maskz_loadu_epi8(m, r3 + i);
            gf8_bfly_inv_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_inv_lut_zmm(a2, a3, l01, mask_0f);
            if constexpr (ZTop) {
                a2 = _mm512_xor_si512(a2, a0);
                a3 = _mm512_xor_si512(a3, a1);
            } else {
                gf8_bfly_inv_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_inv_lut_zmm(a1, a3, l1, mask_0f);
            }
            _mm512_mask_storeu_epi8(r0 + i, m, a0);
            _mm512_mask_storeu_epi8(r1 + i, m, a1);
            _mm512_mask_storeu_epi8(r2 + i, m, a2);
            _mm512_mask_storeu_epi8(r3 + i, m, a3);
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
                    avx512_bfly_r2_fwd_gf8(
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
                    avx512_bfly_r2_inv_gf8(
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

// --- 4b. PhiLCH16 Fused Radix-4 (ALL 9 Karatsuba LUT pairs hoisted -> 30/32 ZMMs, 0 inner LUT loads, 0 spills!) ---
template <bool ZHi, bool SubHi>
CHEETAH_NOINLINE void gf16_r4_fwd_group(uint8_t* CHEETAH_RESTRICT p0_base,
                                        uint8_t* CHEETAH_RESTRICT p1_base,
                                        size_t stride,
                                        uint32_t count,
                                        size_t row_stride,
                                        Tw16Bytes t1,
                                        Tw16Bytes t00,
                                        Tw16Bytes t01,
                                        size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const size_t full_len = len & ~size_t{63u};
    const size_t tail = len & size_t{63u};
    const NibblePair* const tbl = kNibbleTbl.entry;
    if (full_len > 0u) {
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l1_0 = load_lut_zmm(t1.k0);
        const LutZmm l1_1 = load_lut_zmm(t1.k1);
        const LutZmm l1_2 = load_lut_zmm(t1.k2);
        const LutZmm l00_0 = load_lut_zmm(t00.k0);
        const LutZmm l00_1 = load_lut_zmm(t00.k1);
        const LutZmm l00_2 = load_lut_zmm(t00.k2);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* a0 = p0_base + static_cast<size_t>(j) * row_stride;
            uint8_t* b0 = p1_base + static_cast<size_t>(j) * row_stride;
            for (size_t off = 0u; off < full_len; off += 64u) {
                __m512i r0_0 = _mm512_loadu_si512(a0 + off);
                __m512i r0_1 = _mm512_loadu_si512(b0 + off);
                __m512i r1_0 = _mm512_loadu_si512(a0 + s1 + off);
                __m512i r1_1 = _mm512_loadu_si512(b0 + s1 + off);
                __m512i r2_0 = _mm512_loadu_si512(a0 + s2 + off);
                __m512i r2_1 = _mm512_loadu_si512(b0 + s2 + off);
                __m512i r3_0 = _mm512_loadu_si512(a0 + s3 + off);
                __m512i r3_1 = _mm512_loadu_si512(b0 + s3 + off);
                if constexpr (ZHi) {
                    r2_0 = _mm512_xor_si512(r0_0, r2_0);
                    r2_1 = _mm512_xor_si512(r0_1, r2_1);
                    r3_0 = _mm512_xor_si512(r1_0, r3_0);
                    r3_1 = _mm512_xor_si512(r1_1, r3_1);
                } else if constexpr (SubHi) {
                    gf8_bfly_fwd_lut_zmm(r0_0, r2_0, l1_0, mask_0f);
                    gf8_bfly_fwd_lut_zmm(r0_1, r2_1, l1_0, mask_0f);
                    gf8_bfly_fwd_lut_zmm(r1_0, r3_0, l1_0, mask_0f);
                    gf8_bfly_fwd_lut_zmm(r1_1, r3_1, l1_0, mask_0f);
                } else {
                    gf16_bfly_fwd_lut_zmm(r0_0, r0_1, r2_0, r2_1, l1_0, l1_1, l1_2, mask_0f);
                    gf16_bfly_fwd_lut_zmm(r1_0, r1_1, r3_0, r3_1, l1_0, l1_1, l1_2, mask_0f);
                }
                gf16_bfly_fwd_lut_zmm(r0_0, r0_1, r1_0, r1_1, l00_0, l00_1, l00_2, mask_0f);
                _mm512_storeu_si512(a0 + off, r0_0);
                _mm512_storeu_si512(b0 + off, r0_1);
                _mm512_storeu_si512(a0 + s1 + off, r1_0);
                _mm512_storeu_si512(b0 + s1 + off, r1_1);
                gf16_mac_streamed_zmm(r2_0, r2_1, r3_0, r3_1, tbl, t01.k0, t01.k1, t01.k2, mask_0f);
                r3_0 = _mm512_xor_si512(r2_0, r3_0);
                r3_1 = _mm512_xor_si512(r2_1, r3_1);
                _mm512_storeu_si512(a0 + s2 + off, r2_0);
                _mm512_storeu_si512(b0 + s2 + off, r2_1);
                _mm512_storeu_si512(a0 + s3 + off, r3_0);
                _mm512_storeu_si512(b0 + s3 + off, r3_1);
            }
        }
    }
    if (tail > 0u) {
        const __mmask64 m = tail_mask64(tail);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l1_0 = load_lut_zmm(t1.k0);
        const LutZmm l1_1 = load_lut_zmm(t1.k1);
        const LutZmm l1_2 = load_lut_zmm(t1.k2);
        const LutZmm l00_0 = load_lut_zmm(t00.k0);
        const LutZmm l00_1 = load_lut_zmm(t00.k1);
        const LutZmm l00_2 = load_lut_zmm(t00.k2);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* a0 = p0_base + static_cast<size_t>(j) * row_stride + full_len;
            uint8_t* b0 = p1_base + static_cast<size_t>(j) * row_stride + full_len;
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, a0);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, b0);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, a0 + s1);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, b0 + s1);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, a0 + s2);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, b0 + s2);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(m, a0 + s3);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(m, b0 + s3);
            if constexpr (ZHi) {
                r2_0 = _mm512_xor_si512(r0_0, r2_0);
                r2_1 = _mm512_xor_si512(r0_1, r2_1);
                r3_0 = _mm512_xor_si512(r1_0, r3_0);
                r3_1 = _mm512_xor_si512(r1_1, r3_1);
            } else if constexpr (SubHi) {
                gf8_bfly_fwd_lut_zmm(r0_0, r2_0, l1_0, mask_0f);
                gf8_bfly_fwd_lut_zmm(r0_1, r2_1, l1_0, mask_0f);
                gf8_bfly_fwd_lut_zmm(r1_0, r3_0, l1_0, mask_0f);
                gf8_bfly_fwd_lut_zmm(r1_1, r3_1, l1_0, mask_0f);
            } else {
                gf16_bfly_fwd_lut_zmm(r0_0, r0_1, r2_0, r2_1, l1_0, l1_1, l1_2, mask_0f);
                gf16_bfly_fwd_lut_zmm(r1_0, r1_1, r3_0, r3_1, l1_0, l1_1, l1_2, mask_0f);
            }
            gf16_bfly_fwd_lut_zmm(r0_0, r0_1, r1_0, r1_1, l00_0, l00_1, l00_2, mask_0f);
            _mm512_mask_storeu_epi8(a0, m, r0_0);
            _mm512_mask_storeu_epi8(b0, m, r0_1);
            _mm512_mask_storeu_epi8(a0 + s1, m, r1_0);
            _mm512_mask_storeu_epi8(b0 + s1, m, r1_1);
            gf16_mac_streamed_zmm(r2_0, r2_1, r3_0, r3_1, tbl, t01.k0, t01.k1, t01.k2, mask_0f);
            r3_0 = _mm512_xor_si512(r2_0, r3_0);
            r3_1 = _mm512_xor_si512(r2_1, r3_1);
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
                                        Tw16Bytes t1,
                                        Tw16Bytes t00,
                                        Tw16Bytes t01,
                                        size_t len) noexcept {
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    const size_t full_len = len & ~size_t{63u};
    const size_t tail = len & size_t{63u};
    const NibblePair* const tbl = kNibbleTbl.entry;
    if (full_len > 0u) {
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l1_0 = load_lut_zmm(t1.k0);
        const LutZmm l1_1 = load_lut_zmm(t1.k1);
        const LutZmm l1_2 = load_lut_zmm(t1.k2);
        const LutZmm l00_0 = load_lut_zmm(t00.k0);
        const LutZmm l00_1 = load_lut_zmm(t00.k1);
        const LutZmm l00_2 = load_lut_zmm(t00.k2);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* a0 = p0_base + static_cast<size_t>(j) * row_stride;
            uint8_t* b0 = p1_base + static_cast<size_t>(j) * row_stride;
            for (size_t off = 0u; off < full_len; off += 64u) {
                __m512i r0_0 = _mm512_loadu_si512(a0 + off);
                __m512i r0_1 = _mm512_loadu_si512(b0 + off);
                __m512i r1_0 = _mm512_loadu_si512(a0 + s1 + off);
                __m512i r1_1 = _mm512_loadu_si512(b0 + s1 + off);
                gf16_bfly_inv_lut_zmm(r0_0, r0_1, r1_0, r1_1, l00_0, l00_1, l00_2, mask_0f);
                __m512i r2_0 = _mm512_loadu_si512(a0 + s2 + off);
                __m512i r2_1 = _mm512_loadu_si512(b0 + s2 + off);
                __m512i r3_0 = _mm512_xor_si512(r2_0, _mm512_loadu_si512(a0 + s3 + off));
                __m512i r3_1 = _mm512_xor_si512(r2_1, _mm512_loadu_si512(b0 + s3 + off));
                gf16_mac_streamed_zmm(r2_0, r2_1, r3_0, r3_1, tbl, t01.k0, t01.k1, t01.k2, mask_0f);
                if constexpr (ZHi) {
                    r2_0 = _mm512_xor_si512(r0_0, r2_0);
                    r2_1 = _mm512_xor_si512(r0_1, r2_1);
                    r3_0 = _mm512_xor_si512(r1_0, r3_0);
                    r3_1 = _mm512_xor_si512(r1_1, r3_1);
                } else if constexpr (SubHi) {
                    gf8_bfly_inv_lut_zmm(r0_0, r2_0, l1_0, mask_0f);
                    gf8_bfly_inv_lut_zmm(r0_1, r2_1, l1_0, mask_0f);
                    gf8_bfly_inv_lut_zmm(r1_0, r3_0, l1_0, mask_0f);
                    gf8_bfly_inv_lut_zmm(r1_1, r3_1, l1_0, mask_0f);
                } else {
                    gf16_bfly_inv_lut_zmm(r0_0, r0_1, r2_0, r2_1, l1_0, l1_1, l1_2, mask_0f);
                    gf16_bfly_inv_lut_zmm(r1_0, r1_1, r3_0, r3_1, l1_0, l1_1, l1_2, mask_0f);
                }
                _mm512_storeu_si512(a0 + off, r0_0);
                _mm512_storeu_si512(b0 + off, r0_1);
                _mm512_storeu_si512(a0 + s1 + off, r1_0);
                _mm512_storeu_si512(b0 + s1 + off, r1_1);
                _mm512_storeu_si512(a0 + s2 + off, r2_0);
                _mm512_storeu_si512(b0 + s2 + off, r2_1);
                _mm512_storeu_si512(a0 + s3 + off, r3_0);
                _mm512_storeu_si512(b0 + s3 + off, r3_1);
            }
        }
    }
    if (tail > 0u) {
        const __mmask64 m = tail_mask64(tail);
        const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        const LutZmm l1_0 = load_lut_zmm(t1.k0);
        const LutZmm l1_1 = load_lut_zmm(t1.k1);
        const LutZmm l1_2 = load_lut_zmm(t1.k2);
        const LutZmm l00_0 = load_lut_zmm(t00.k0);
        const LutZmm l00_1 = load_lut_zmm(t00.k1);
        const LutZmm l00_2 = load_lut_zmm(t00.k2);
        for (uint32_t j = 0u; j < count; ++j) {
            uint8_t* a0 = p0_base + static_cast<size_t>(j) * row_stride + full_len;
            uint8_t* b0 = p1_base + static_cast<size_t>(j) * row_stride + full_len;
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, a0);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, b0);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, a0 + s1);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, b0 + s1);
            gf16_bfly_inv_lut_zmm(r0_0, r0_1, r1_0, r1_1, l00_0, l00_1, l00_2, mask_0f);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, a0 + s2);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, b0 + s2);
            __m512i r3_0 = _mm512_xor_si512(r2_0, _mm512_maskz_loadu_epi8(m, a0 + s3));
            __m512i r3_1 = _mm512_xor_si512(r2_1, _mm512_maskz_loadu_epi8(m, b0 + s3));
            gf16_mac_streamed_zmm(r2_0, r2_1, r3_0, r3_1, tbl, t01.k0, t01.k1, t01.k2, mask_0f);
            if constexpr (ZHi) {
                r2_0 = _mm512_xor_si512(r0_0, r2_0);
                r2_1 = _mm512_xor_si512(r0_1, r2_1);
                r3_0 = _mm512_xor_si512(r1_0, r3_0);
                r3_1 = _mm512_xor_si512(r1_1, r3_1);
            } else if constexpr (SubHi) {
                gf8_bfly_inv_lut_zmm(r0_0, r2_0, l1_0, mask_0f);
                gf8_bfly_inv_lut_zmm(r0_1, r2_1, l1_0, mask_0f);
                gf8_bfly_inv_lut_zmm(r1_0, r3_0, l1_0, mask_0f);
                gf8_bfly_inv_lut_zmm(r1_1, r3_1, l1_0, mask_0f);
            } else {
                gf16_bfly_inv_lut_zmm(r0_0, r0_1, r2_0, r2_1, l1_0, l1_1, l1_2, mask_0f);
                gf16_bfly_inv_lut_zmm(r1_0, r1_1, r3_0, r3_1, l1_0, l1_1, l1_2, mask_0f);
            }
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
                const Tw16Bytes t1 = make_tw16_bytes(w1);
                const Tw16Bytes t00 = make_tw16_bytes(w00);
                const Tw16Bytes t01 = make_tw16_bytes(w01);
                if (w1 == 0u) {
                    gf16_r4_fwd_group<true, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   t1, t00, t01, len);
                } else if ((w1 >> 8u) == 0u) {
                    gf16_r4_fwd_group<false, true>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   t1, t00, t01, len);
                } else {
                    gf16_r4_fwd_group<false, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                    t1, t00, t01, len);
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
                    avx512_bfly_r2_fwd_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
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
                const Tw16Bytes t1 = make_tw16_bytes(w1);
                const Tw16Bytes t00 = make_tw16_bytes(w00);
                const Tw16Bytes t01 = make_tw16_bytes(w01);
                if (w1 == 0u) {
                    gf16_r4_inv_group<true, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   t1, t00, t01, len);
                } else if ((w1 >> 8u) == 0u) {
                    gf16_r4_inv_group<false, true>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                   t1, t00, t01, len);
                } else {
                    gf16_r4_inv_group<false, false>(p0 + boff, p1 + boff, stride, step, row_stride,
                                                    t1, t00, t01, len);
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
                    avx512_bfly_r2_inv_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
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

// --- 4c. Pure AVX-512 GF(2^32) Radix-2 & Fused Radix-4 Group Kernels (0 GFNI; GCC 13.3 -O3: 0 hot-loop
//     ZMM spills; Clang 20: 1-2 spill slots per 64B iteration in gf32_r4 groups) ---
template <Tw32Kind Kind>
CHEETAH_NOINLINE void gf32_r2_fwd_group(const PlaneSlab* slab,
                                        size_t boff,
                                        size_t stride,
                                        uint32_t count,
                                        const Tw32Bytes* tw,
                                        size_t len) noexcept {
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
            gf32_bfly_fwd_streamed_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, tbl, tw,
                                                  mask_0f);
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
            gf32_bfly_fwd_streamed_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, tbl, tw,
                                                  mask_0f);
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
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
            gf32_bfly_inv_streamed_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, tbl, tw,
                                                  mask_0f);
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
            gf32_bfly_inv_streamed_kind_zmm<Kind>(vx0, vx1, vx2, vx3, vy0, vy1, vy2, vy3, tbl, tw,
                                                  mask_0f);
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

// Pure AVX-512 Fused Radix-4 PhiLCH32: 16 data + 1 mask_0f + <= 6 temps = 23 / 32 ZMMs
// (GCC 13.3 -O3: 0 hot-loop ZMM spills; Clang 20: 1-2 spill slots per 64B iteration).
template <Tw32Kind K1>
CHEETAH_FORCE_INLINE void gf32_r4_fwd_vec(__m512i& r0_0,
                                          __m512i& r0_1,
                                          __m512i& r0_2,
                                          __m512i& r0_3,
                                          __m512i& r1_0,
                                          __m512i& r1_1,
                                          __m512i& r1_2,
                                          __m512i& r1_3,
                                          __m512i& r2_0,
                                          __m512i& r2_1,
                                          __m512i& r2_2,
                                          __m512i& r2_3,
                                          __m512i& r3_0,
                                          __m512i& r3_1,
                                          __m512i& r3_2,
                                          __m512i& r3_3,
                                          const NibblePair* tbl,
                                          const Tw32Bytes* tw,
                                          __m512i mask_0f) noexcept {
    gf32_bfly_fwd_streamed_kind_zmm<K1>(r0_0, r0_1, r0_2, r0_3, r2_0, r2_1, r2_2, r2_3, tbl, &tw[0],
                                        mask_0f);
    AVX512_ZMM_FENCE16();
    gf32_bfly_fwd_streamed_kind_zmm<K1>(r1_0, r1_1, r1_2, r1_3, r3_0, r3_1, r3_2, r3_3, tbl, &tw[0],
                                        mask_0f);
    AVX512_ZMM_FENCE16();
    gf32_bfly_fwd_streamed_kind_zmm<Tw32Kind::General>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2,
                                                       r1_3, tbl, &tw[1], mask_0f);
    AVX512_ZMM_FENCE16();
    gf32_bfly_fwd_streamed_kind_zmm<Tw32Kind::General>(r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2,
                                                       r3_3, tbl, &tw[2], mask_0f);
}

template <Tw32Kind K1>
CHEETAH_FORCE_INLINE void gf32_r4_inv_vec(__m512i& r0_0,
                                          __m512i& r0_1,
                                          __m512i& r0_2,
                                          __m512i& r0_3,
                                          __m512i& r1_0,
                                          __m512i& r1_1,
                                          __m512i& r1_2,
                                          __m512i& r1_3,
                                          __m512i& r2_0,
                                          __m512i& r2_1,
                                          __m512i& r2_2,
                                          __m512i& r2_3,
                                          __m512i& r3_0,
                                          __m512i& r3_1,
                                          __m512i& r3_2,
                                          __m512i& r3_3,
                                          const NibblePair* tbl,
                                          const Tw32Bytes* tw,
                                          __m512i mask_0f) noexcept {
    gf32_bfly_inv_streamed_kind_zmm<Tw32Kind::General>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2,
                                                       r1_3, tbl, &tw[1], mask_0f);
    AVX512_ZMM_FENCE16();
    gf32_bfly_inv_streamed_kind_zmm<Tw32Kind::General>(r2_0, r2_1, r2_2, r2_3, r3_0, r3_1, r3_2,
                                                       r3_3, tbl, &tw[2], mask_0f);
    AVX512_ZMM_FENCE16();
    gf32_bfly_inv_streamed_kind_zmm<K1>(r0_0, r0_1, r0_2, r0_3, r2_0, r2_1, r2_2, r2_3, tbl, &tw[0],
                                        mask_0f);
    AVX512_ZMM_FENCE16();
    gf32_bfly_inv_streamed_kind_zmm<K1>(r1_0, r1_1, r1_2, r1_3, r3_0, r3_1, r3_2, r3_3, tbl, &tw[0],
                                        mask_0f);
}

template <Tw32Kind K1>
CHEETAH_NOINLINE void gf32_r4_fwd_group(const PlaneSlab* slab,
                                        size_t boff,
                                        size_t stride,
                                        uint32_t count,
                                        const Tw32Bytes* tw,
                                        size_t len) noexcept {
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const size_t row_stride = slab->row_stride;
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    uint8_t* const p0_base = slab->p[0] + boff;
    uint8_t* const p1_base = slab->p[1] + boff;
    uint8_t* const p2_base = slab->p[2] + boff;
    uint8_t* const p3_base = slab->p[3] + boff;
    const size_t full_len = len & ~size_t{63u};
    const size_t tail = len & size_t{63u};

    if (full_len > 0u) {
        // Opaque per-iteration twiddle pointer: stops LICM from hoisting all streamed LUT pairs
        // out of the 64B loop (which overflows 32 ZMMs and forces spills on Clang 20).
        const Tw32Bytes* tw_loop = tw;
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t jo = static_cast<size_t>(j) * row_stride;
            uint8_t* a0 = p0_base + jo;
            uint8_t* a1 = p1_base + jo;
            uint8_t* a2 = p2_base + jo;
            uint8_t* a3 = p3_base + jo;
            for (size_t off = 0u; off < full_len; off += 64u) {
                __m512i r0_0 = _mm512_loadu_si512(a0 + off);
                __m512i r0_1 = _mm512_loadu_si512(a1 + off);
                __m512i r0_2 = _mm512_loadu_si512(a2 + off);
                __m512i r0_3 = _mm512_loadu_si512(a3 + off);
                __m512i r1_0 = _mm512_loadu_si512(a0 + s1 + off);
                __m512i r1_1 = _mm512_loadu_si512(a1 + s1 + off);
                __m512i r1_2 = _mm512_loadu_si512(a2 + s1 + off);
                __m512i r1_3 = _mm512_loadu_si512(a3 + s1 + off);
                __m512i r2_0 = _mm512_loadu_si512(a0 + s2 + off);
                __m512i r2_1 = _mm512_loadu_si512(a1 + s2 + off);
                __m512i r2_2 = _mm512_loadu_si512(a2 + s2 + off);
                __m512i r2_3 = _mm512_loadu_si512(a3 + s2 + off);
                __m512i r3_0 = _mm512_loadu_si512(a0 + s3 + off);
                __m512i r3_1 = _mm512_loadu_si512(a1 + s3 + off);
                __m512i r3_2 = _mm512_loadu_si512(a2 + s3 + off);
                __m512i r3_3 = _mm512_loadu_si512(a3 + s3 + off);
                AVX512_ASM_BARRIER("+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(tw_loop));
                gf32_r4_fwd_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1,
                                    r2_2, r2_3, r3_0, r3_1, r3_2, r3_3, tbl, tw_loop, mask_0f);
                _mm512_storeu_si512(a0 + off, r0_0);
                _mm512_storeu_si512(a1 + off, r0_1);
                _mm512_storeu_si512(a2 + off, r0_2);
                _mm512_storeu_si512(a3 + off, r0_3);
                _mm512_storeu_si512(a0 + s1 + off, r1_0);
                _mm512_storeu_si512(a1 + s1 + off, r1_1);
                _mm512_storeu_si512(a2 + s1 + off, r1_2);
                _mm512_storeu_si512(a3 + s1 + off, r1_3);
                _mm512_storeu_si512(a0 + s2 + off, r2_0);
                _mm512_storeu_si512(a1 + s2 + off, r2_1);
                _mm512_storeu_si512(a2 + s2 + off, r2_2);
                _mm512_storeu_si512(a3 + s2 + off, r2_3);
                _mm512_storeu_si512(a0 + s3 + off, r3_0);
                _mm512_storeu_si512(a1 + s3 + off, r3_1);
                _mm512_storeu_si512(a2 + s3 + off, r3_2);
                _mm512_storeu_si512(a3 + s3 + off, r3_3);
            }
        }
    }
    if (tail > 0u) {
        const __mmask64 m = tail_mask64(tail);
        // Loop-carried row pointers + one opaque twiddle base keep GPR pressure (and stack reloads) low.
        uint8_t* a0 = p0_base + full_len;
        uint8_t* a1 = p1_base + full_len;
        uint8_t* a2 = p2_base + full_len;
        uint8_t* a3 = p3_base + full_len;
        const Tw32Bytes* tw_tail = tw;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = 0u; j < count; ++j, a0 += row_stride, a1 += row_stride, a2 += row_stride,
                      a3 += row_stride) {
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
            AVX512_ASM_BARRIER("+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(tw_tail));
            gf32_r4_fwd_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1, r2_2,
                                r2_3, r3_0, r3_1, r3_2, r3_3, tbl, tw_tail, mask_0f);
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

template <Tw32Kind K1>
CHEETAH_NOINLINE void gf32_r4_inv_group(const PlaneSlab* slab,
                                        size_t boff,
                                        size_t stride,
                                        uint32_t count,
                                        const Tw32Bytes* tw,
                                        size_t len) noexcept {
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const size_t row_stride = slab->row_stride;
    const size_t s1 = stride;
    const size_t s2 = 2u * stride;
    const size_t s3 = 3u * stride;
    uint8_t* const p0_base = slab->p[0] + boff;
    uint8_t* const p1_base = slab->p[1] + boff;
    uint8_t* const p2_base = slab->p[2] + boff;
    uint8_t* const p3_base = slab->p[3] + boff;
    const size_t full_len = len & ~size_t{63u};
    const size_t tail = len & size_t{63u};

    if (full_len > 0u) {
        // Opaque per-iteration twiddle pointer: stops LICM from hoisting all streamed LUT pairs
        // out of the 64B loop (which overflows 32 ZMMs and forces spills on Clang 20).
        const Tw32Bytes* tw_loop = tw;
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t jo = static_cast<size_t>(j) * row_stride;
            uint8_t* a0 = p0_base + jo;
            uint8_t* a1 = p1_base + jo;
            uint8_t* a2 = p2_base + jo;
            uint8_t* a3 = p3_base + jo;
            for (size_t off = 0u; off < full_len; off += 64u) {
                __m512i r0_0 = _mm512_loadu_si512(a0 + off);
                __m512i r0_1 = _mm512_loadu_si512(a1 + off);
                __m512i r0_2 = _mm512_loadu_si512(a2 + off);
                __m512i r0_3 = _mm512_loadu_si512(a3 + off);
                __m512i r1_0 = _mm512_loadu_si512(a0 + s1 + off);
                __m512i r1_1 = _mm512_loadu_si512(a1 + s1 + off);
                __m512i r1_2 = _mm512_loadu_si512(a2 + s1 + off);
                __m512i r1_3 = _mm512_loadu_si512(a3 + s1 + off);
                __m512i r2_0 = _mm512_loadu_si512(a0 + s2 + off);
                __m512i r2_1 = _mm512_loadu_si512(a1 + s2 + off);
                __m512i r2_2 = _mm512_loadu_si512(a2 + s2 + off);
                __m512i r2_3 = _mm512_loadu_si512(a3 + s2 + off);
                __m512i r3_0 = _mm512_loadu_si512(a0 + s3 + off);
                __m512i r3_1 = _mm512_loadu_si512(a1 + s3 + off);
                __m512i r3_2 = _mm512_loadu_si512(a2 + s3 + off);
                __m512i r3_3 = _mm512_loadu_si512(a3 + s3 + off);
                AVX512_ASM_BARRIER("+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(tw_loop));
                gf32_r4_inv_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1,
                                    r2_2, r2_3, r3_0, r3_1, r3_2, r3_3, tbl, tw_loop, mask_0f);
                _mm512_storeu_si512(a0 + off, r0_0);
                _mm512_storeu_si512(a1 + off, r0_1);
                _mm512_storeu_si512(a2 + off, r0_2);
                _mm512_storeu_si512(a3 + off, r0_3);
                _mm512_storeu_si512(a0 + s1 + off, r1_0);
                _mm512_storeu_si512(a1 + s1 + off, r1_1);
                _mm512_storeu_si512(a2 + s1 + off, r1_2);
                _mm512_storeu_si512(a3 + s1 + off, r1_3);
                _mm512_storeu_si512(a0 + s2 + off, r2_0);
                _mm512_storeu_si512(a1 + s2 + off, r2_1);
                _mm512_storeu_si512(a2 + s2 + off, r2_2);
                _mm512_storeu_si512(a3 + s2 + off, r2_3);
                _mm512_storeu_si512(a0 + s3 + off, r3_0);
                _mm512_storeu_si512(a1 + s3 + off, r3_1);
                _mm512_storeu_si512(a2 + s3 + off, r3_2);
                _mm512_storeu_si512(a3 + s3 + off, r3_3);
            }
        }
    }
    if (tail > 0u) {
        const __mmask64 m = tail_mask64(tail);
        // Loop-carried row pointers + one opaque twiddle base keep GPR pressure (and stack reloads) low.
        uint8_t* a0 = p0_base + full_len;
        uint8_t* a1 = p1_base + full_len;
        uint8_t* a2 = p2_base + full_len;
        uint8_t* a3 = p3_base + full_len;
        const Tw32Bytes* tw_tail = tw;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t j = 0u; j < count; ++j, a0 += row_stride, a1 += row_stride, a2 += row_stride,
                      a3 += row_stride) {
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
            AVX512_ASM_BARRIER("+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(tw_tail));
            gf32_r4_inv_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1, r2_2,
                                r2_3, r3_0, r3_1, r3_2, r3_3, tbl, tw_tail, mask_0f);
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
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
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
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (size_t off = 0u; off < full_len; off += 64u) {
            __m512i r0_0 = _mm512_loadu_si512(s0 + off);
            __m512i r0_1 = _mm512_loadu_si512(s1 + off);
            __m512i r0_2 = _mm512_loadu_si512(s2 + off);
            __m512i r0_3 = _mm512_loadu_si512(s3 + off);
            __m512i r1_0 = _mm512_loadu_si512(s0 + sq1 + off);
            __m512i r1_1 = _mm512_loadu_si512(s1 + sq1 + off);
            __m512i r1_2 = _mm512_loadu_si512(s2 + sq1 + off);
            __m512i r1_3 = _mm512_loadu_si512(s3 + sq1 + off);
            __m512i r2_0 = _mm512_loadu_si512(s0 + 2u * sq1 + off);
            __m512i r2_1 = _mm512_loadu_si512(s1 + 2u * sq1 + off);
            __m512i r2_2 = _mm512_loadu_si512(s2 + 2u * sq1 + off);
            __m512i r2_3 = _mm512_loadu_si512(s3 + 2u * sq1 + off);
            __m512i r3_0 = _mm512_loadu_si512(s0 + 3u * sq1 + off);
            __m512i r3_1 = _mm512_loadu_si512(s1 + 3u * sq1 + off);
            __m512i r3_2 = _mm512_loadu_si512(s2 + 3u * sq1 + off);
            __m512i r3_3 = _mm512_loadu_si512(s3 + 3u * sq1 + off);
            AVX512_ASM_BARRIER("+r"(s0), "+r"(s1), "+r"(s2), "+r"(s3), "+r"(tw_loop));
            gf32_r4_fwd_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1, r2_2,
                                r2_3, r3_0, r3_1, r3_2, r3_3, tbl, tw_loop, mask_0f);
            _mm512_storeu_si512(d0 + off, r0_0);
            _mm512_storeu_si512(d1 + off, r0_1);
            _mm512_storeu_si512(d2 + off, r0_2);
            _mm512_storeu_si512(d3 + off, r0_3);
            _mm512_storeu_si512(d0 + dq1 + off, r1_0);
            _mm512_storeu_si512(d1 + dq1 + off, r1_1);
            _mm512_storeu_si512(d2 + dq1 + off, r1_2);
            _mm512_storeu_si512(d3 + dq1 + off, r1_3);
            _mm512_storeu_si512(d0 + 2u * dq1 + off, r2_0);
            _mm512_storeu_si512(d1 + 2u * dq1 + off, r2_1);
            _mm512_storeu_si512(d2 + 2u * dq1 + off, r2_2);
            _mm512_storeu_si512(d3 + 2u * dq1 + off, r2_3);
            _mm512_storeu_si512(d0 + 3u * dq1 + off, r3_0);
            _mm512_storeu_si512(d1 + 3u * dq1 + off, r3_1);
            _mm512_storeu_si512(d2 + 3u * dq1 + off, r3_2);
            _mm512_storeu_si512(d3 + 3u * dq1 + off, r3_3);
        }
        if (tail > 0u) {
            const size_t off = full_len;
            __m512i r0_0 = _mm512_maskz_loadu_epi8(m, s0 + off);
            __m512i r0_1 = _mm512_maskz_loadu_epi8(m, s1 + off);
            __m512i r0_2 = _mm512_maskz_loadu_epi8(m, s2 + off);
            __m512i r0_3 = _mm512_maskz_loadu_epi8(m, s3 + off);
            __m512i r1_0 = _mm512_maskz_loadu_epi8(m, s0 + sq1 + off);
            __m512i r1_1 = _mm512_maskz_loadu_epi8(m, s1 + sq1 + off);
            __m512i r1_2 = _mm512_maskz_loadu_epi8(m, s2 + sq1 + off);
            __m512i r1_3 = _mm512_maskz_loadu_epi8(m, s3 + sq1 + off);
            __m512i r2_0 = _mm512_maskz_loadu_epi8(m, s0 + 2u * sq1 + off);
            __m512i r2_1 = _mm512_maskz_loadu_epi8(m, s1 + 2u * sq1 + off);
            __m512i r2_2 = _mm512_maskz_loadu_epi8(m, s2 + 2u * sq1 + off);
            __m512i r2_3 = _mm512_maskz_loadu_epi8(m, s3 + 2u * sq1 + off);
            __m512i r3_0 = _mm512_maskz_loadu_epi8(m, s0 + 3u * sq1 + off);
            __m512i r3_1 = _mm512_maskz_loadu_epi8(m, s1 + 3u * sq1 + off);
            __m512i r3_2 = _mm512_maskz_loadu_epi8(m, s2 + 3u * sq1 + off);
            __m512i r3_3 = _mm512_maskz_loadu_epi8(m, s3 + 3u * sq1 + off);
            AVX512_ASM_BARRIER("+r"(s0), "+r"(s1), "+r"(s2), "+r"(s3), "+r"(tw_loop));
            gf32_r4_fwd_vec<K1>(r0_0, r0_1, r0_2, r0_3, r1_0, r1_1, r1_2, r1_3, r2_0, r2_1, r2_2,
                                r2_3, r3_0, r3_1, r3_2, r3_3, tbl, tw_loop, mask_0f);
            _mm512_mask_storeu_epi8(d0 + off, m, r0_0);
            _mm512_mask_storeu_epi8(d1 + off, m, r0_1);
            _mm512_mask_storeu_epi8(d2 + off, m, r0_2);
            _mm512_mask_storeu_epi8(d3 + off, m, r0_3);
            _mm512_mask_storeu_epi8(d0 + dq1 + off, m, r1_0);
            _mm512_mask_storeu_epi8(d1 + dq1 + off, m, r1_1);
            _mm512_mask_storeu_epi8(d2 + dq1 + off, m, r1_2);
            _mm512_mask_storeu_epi8(d3 + dq1 + off, m, r1_3);
            _mm512_mask_storeu_epi8(d0 + 2u * dq1 + off, m, r2_0);
            _mm512_mask_storeu_epi8(d1 + 2u * dq1 + off, m, r2_1);
            _mm512_mask_storeu_epi8(d2 + 2u * dq1 + off, m, r2_2);
            _mm512_mask_storeu_epi8(d3 + 2u * dq1 + off, m, r2_3);
            _mm512_mask_storeu_epi8(d0 + 3u * dq1 + off, m, r3_0);
            _mm512_mask_storeu_epi8(d1 + 3u * dq1 + off, m, r3_1);
            _mm512_mask_storeu_epi8(d2 + 3u * dq1 + off, m, r3_2);
            _mm512_mask_storeu_epi8(d3 + 3u * dq1 + off, m, r3_3);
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
// 4d. Zero-Copy Out-of-Place Forward Top-Stage & Paired-Quarter Kernels (NO GFNI!)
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
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const LutZmm l2 = load_lut_zmm(w2);
    const LutZmm l10 = load_lut_zmm(w10);
    const LutZmm l11 = load_lut_zmm(w11);

    auto do_1x = [&](__m512i& a0, __m512i& a1, __m512i& a2, __m512i& a3,
                     __m512i& a4, __m512i& a5, __m512i& a6, __m512i& a7) CHEETAH_AVX512_LAMBDA_INLINE {
        if constexpr (ZTop) {
            a4 = _mm512_xor_si512(a4, a0);
            a5 = _mm512_xor_si512(a5, a1);
            a6 = _mm512_xor_si512(a6, a2);
            a7 = _mm512_xor_si512(a7, a3);
        } else {
            gf8_bfly_fwd_lut_zmm(a0, a4, l2, mask_0f);
            gf8_bfly_fwd_lut_zmm(a1, a5, l2, mask_0f);
            gf8_bfly_fwd_lut_zmm(a2, a6, l2, mask_0f);
            gf8_bfly_fwd_lut_zmm(a3, a7, l2, mask_0f);
        }
        AVX512_ASM_BARRIER("+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
        gf8_bfly_fwd_lut_zmm(a0, a2, l10, mask_0f);
        gf8_bfly_fwd_lut_zmm(a1, a3, l10, mask_0f);
        AVX512_ASM_BARRIER("+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
        gf8_bfly_fwd_lut_zmm(a4, a6, l11, mask_0f);
        gf8_bfly_fwd_lut_zmm(a5, a7, l11, mask_0f);
        AVX512_ASM_BARRIER("+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7));
        gf8_bfly_fwd_lut_zmm(a0, a1, load_lut_streamed_zmm(tbl, w00), mask_0f);
        gf8_bfly_fwd_lut_zmm(a2, a3, load_lut_streamed_zmm(tbl, w01), mask_0f);
        AVX512_ASM_BARRIER("+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
        gf8_bfly_fwd_lut_zmm(a4, a5, load_lut_streamed_zmm(tbl, w02), mask_0f);
        gf8_bfly_fwd_lut_zmm(a6, a7, load_lut_streamed_zmm(tbl, w03), mask_0f);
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
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const LutZmm l1 = load_lut_zmm(w1);
    const LutZmm l00 = load_lut_zmm(w00);
    const LutZmm l01 = load_lut_zmm(w01);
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
                gf8_bfly_fwd_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_fwd_lut_zmm(a1, a3, l1, mask_0f);
            }
            gf8_bfly_fwd_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_fwd_lut_zmm(a2, a3, l01, mask_0f);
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
                gf8_bfly_fwd_lut_zmm(a0, a2, l1, mask_0f);
                gf8_bfly_fwd_lut_zmm(a1, a3, l1, mask_0f);
            }
            gf8_bfly_fwd_lut_zmm(a0, a1, l00, mask_0f);
            gf8_bfly_fwd_lut_zmm(a2, a3, l01, mask_0f);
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
                                            Tw16Bytes t1,
                                            Tw16Bytes t00,
                                            Tw16Bytes t01,
                                            size_t len) noexcept {
    const size_t ds1 = dst_stride;
    const size_t ds2 = 2u * dst_stride;
    const size_t ds3 = 3u * dst_stride;
    const size_t ss1 = src_stride;
    const size_t ss2 = 2u * src_stride;
    const size_t ss3 = 3u * src_stride;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const LutZmm l1_0 = load_lut_zmm(t1.k0);
    const LutZmm l1_1 = load_lut_zmm(t1.k1);
    const LutZmm l1_2 = load_lut_zmm(t1.k2);
    const NibblePair* tbl = kNibbleTbl.entry;

    auto do_vec = [&](__m512i& r0_0, __m512i& r0_1, __m512i& r1_0, __m512i& r1_1,
                      __m512i& r2_0, __m512i& r2_1, __m512i& r3_0, __m512i& r3_1) CHEETAH_AVX512_LAMBDA_INLINE {
        if constexpr (ZHi) {
            r2_0 = _mm512_xor_si512(r0_0, r2_0);
            r2_1 = _mm512_xor_si512(r0_1, r2_1);
            r3_0 = _mm512_xor_si512(r1_0, r3_0);
            r3_1 = _mm512_xor_si512(r1_1, r3_1);
        } else if constexpr (SubHi) {
            gf8_bfly_fwd_lut_zmm(r0_0, r2_0, l1_0, mask_0f);
            gf8_bfly_fwd_lut_zmm(r0_1, r2_1, l1_0, mask_0f);
            gf8_bfly_fwd_lut_zmm(r1_0, r3_0, l1_0, mask_0f);
            gf8_bfly_fwd_lut_zmm(r1_1, r3_1, l1_0, mask_0f);
        } else {
            gf16_bfly_fwd_lut_zmm(r0_0, r0_1, r2_0, r2_1, l1_0, l1_1, l1_2, mask_0f);
            AVX512_ASM_BARRIER("+v"(r0_0), "+v"(r0_1), "+v"(r2_0), "+v"(r2_1));
            gf16_bfly_fwd_lut_zmm(r1_0, r1_1, r3_0, r3_1, l1_0, l1_1, l1_2, mask_0f);
        }
        AVX512_ASM_BARRIER("+v"(r0_0), "+v"(r0_1), "+v"(r1_0), "+v"(r1_1),
                           "+v"(r2_0), "+v"(r2_1), "+v"(r3_0), "+v"(r3_1));
        gf16_bfly_fwd_lut_zmm(r0_0, r0_1, r1_0, r1_1,
                              load_lut_streamed_zmm(tbl, t00.k0),
                              load_lut_streamed_zmm(tbl, t00.k1),
                              load_lut_streamed_zmm(tbl, t00.k2), mask_0f);
        AVX512_ASM_BARRIER("+v"(r0_0), "+v"(r0_1), "+v"(r1_0), "+v"(r1_1));
        gf16_bfly_fwd_lut_zmm(r2_0, r2_1, r3_0, r3_1,
                              load_lut_streamed_zmm(tbl, t01.k0),
                              load_lut_streamed_zmm(tbl, t01.k1),
                              load_lut_streamed_zmm(tbl, t01.k2), mask_0f);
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
            avx512_r2_lo_only_oop_gf8(dst_base + static_cast<size_t>(j) * dst_stride,
                                      src_base + os, src_base + os + sq1, w0, len);
        }
        return;
    }
    const size_t sq2 = 2u * sq1;
    if (w0 == 0u) {
        for (uint32_t j = 0u; j < quarter; ++j) {
            const size_t os = static_cast<size_t>(j) * src_stride;
            avx512_r2_lo_only_oop_gf8(dst_base + static_cast<size_t>(j) * dst_stride,
                                      src_base + os, src_base + os + sq2, w1, len);
        }
        return;
    }
    const size_t sq3 = 3u * sq1;
    const uint8_t w01 = l_gf8_mul(w0, w1);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const LutZmm l0 = load_lut_zmm(w0);
    const LutZmm l1 = load_lut_zmm(w1);
    const LutZmm l01 = load_lut_zmm(w01);
    for (uint32_t j = 0u; j < quarter; ++j) {
        uint8_t* dp = dst_base + static_cast<size_t>(j) * dst_stride;
        const uint8_t* sp = src_base + static_cast<size_t>(j) * src_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i acc = _mm512_loadu_si512(sp);
            acc = gf8_mac_lut_zmm(acc, _mm512_loadu_si512(sp + sq1), l0, mask_0f);
            acc = gf8_mac_lut_zmm(acc, _mm512_loadu_si512(sp + sq2), l1, mask_0f);
            acc = gf8_mac_lut_zmm(acc, _mm512_loadu_si512(sp + sq3), l01, mask_0f);
            _mm512_storeu_si512(dp, acc);
            dp += 64u;
            sp += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i acc = _mm512_maskz_loadu_epi8(m, sp);
            acc = gf8_mac_lut_zmm(acc, _mm512_maskz_loadu_epi8(m, sp + sq1), l0, mask_0f);
            acc = gf8_mac_lut_zmm(acc, _mm512_maskz_loadu_epi8(m, sp + sq2), l1, mask_0f);
            acc = gf8_mac_lut_zmm(acc, _mm512_maskz_loadu_epi8(m, sp + sq3), l01, mask_0f);
            _mm512_mask_storeu_epi8(dp, m, acc);
        }
    }
}

// Factored GF16 paired quarter: L = A ^ w1*C, H = B ^ w1*D, dst = L ^ w0*H (<= 15 ZMMs, 0 spills!).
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
            avx512_r2_lo_only_oop_gf16(dst_p0 + od, dst_p1 + od, src_p0 + os, src_p1 + os,
                                       src_p0 + os + sq1, src_p1 + os + sq1, w0, len);
        }
        return;
    }
    const size_t sq2 = 2u * sq1;
    if (w0 == 0u) {
        for (uint32_t j = 0u; j < quarter; ++j) {
            const size_t od = static_cast<size_t>(j) * dst_stride;
            const size_t os = static_cast<size_t>(j) * src_stride;
            avx512_r2_lo_only_oop_gf16(dst_p0 + od, dst_p1 + od, src_p0 + os, src_p1 + os,
                                       src_p0 + os + sq2, src_p1 + os + sq2, w1, len);
        }
        return;
    }
    const NibblePair* tbl = kNibbleTbl.entry;
    const size_t sq3 = 3u * sq1;
    const Tw16Bytes t1 = make_tw16_bytes(w1);
    const Tw16Bytes t0 = make_tw16_bytes(w0);
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const LutZmm l1_0 = load_lut_zmm(t1.k0);
    const LutZmm l1_1 = load_lut_zmm(t1.k1);
    const LutZmm l1_2 = load_lut_zmm(t1.k2);
    for (uint32_t j = 0u; j < quarter; ++j) {
        uint8_t* da = dst_p0 + static_cast<size_t>(j) * dst_stride;
        uint8_t* db = dst_p1 + static_cast<size_t>(j) * dst_stride;
        const uint8_t* sa = src_p0 + static_cast<size_t>(j) * src_stride;
        const uint8_t* sb_p = src_p1 + static_cast<size_t>(j) * src_stride;
        size_t rem = len;
        while (rem >= 64u) {
            __m512i l0 = _mm512_loadu_si512(sa);
            __m512i l1 = _mm512_loadu_si512(sb_p);
            gf16_mac_lut_zmm(l0, l1, _mm512_loadu_si512(sa + sq2), _mm512_loadu_si512(sb_p + sq2),
                             l1_0, l1_1, l1_2, mask_0f);
            __m512i h0 = _mm512_loadu_si512(sa + sq1);
            __m512i h1 = _mm512_loadu_si512(sb_p + sq1);
            gf16_mac_lut_zmm(h0, h1, _mm512_loadu_si512(sa + sq3), _mm512_loadu_si512(sb_p + sq3),
                             l1_0, l1_1, l1_2, mask_0f);
            gf16_mac_streamed_zmm(l0, l1, h0, h1, tbl, t0.k0, t0.k1, t0.k2, mask_0f);
            _mm512_storeu_si512(da, l0);
            _mm512_storeu_si512(db, l1);
            da += 64u;
            db += 64u;
            sa += 64u;
            sb_p += 64u;
            rem -= 64u;
        }
        if (rem > 0u) {
            const __mmask64 m = tail_mask64(rem);
            __m512i l0 = _mm512_maskz_loadu_epi8(m, sa);
            __m512i l1 = _mm512_maskz_loadu_epi8(m, sb_p);
            gf16_mac_lut_zmm(l0, l1, _mm512_maskz_loadu_epi8(m, sa + sq2),
                             _mm512_maskz_loadu_epi8(m, sb_p + sq2), l1_0, l1_1, l1_2, mask_0f);
            __m512i h0 = _mm512_maskz_loadu_epi8(m, sa + sq1);
            __m512i h1 = _mm512_maskz_loadu_epi8(m, sb_p + sq1);
            gf16_mac_lut_zmm(h0, h1, _mm512_maskz_loadu_epi8(m, sa + sq3),
                             _mm512_maskz_loadu_epi8(m, sb_p + sq3), l1_0, l1_1, l1_2, mask_0f);
            gf16_mac_streamed_zmm(l0, l1, h0, h1, tbl, t0.k0, t0.k1, t0.k2, mask_0f);
            _mm512_mask_storeu_epi8(da, m, l0);
            _mm512_mask_storeu_epi8(db, m, l1);
        }
    }
}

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
        const uint8_t w11 =
            static_cast<uint8_t>(w10 ^ static_cast<uint8_t>(kLocalTower.s_basis[s1][s2]));
        const uint8_t w00 = static_cast<uint8_t>(eval_s_32(s0, shift32));
        const uint8_t w01 =
            static_cast<uint8_t>(w00 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]));
        const uint8_t w02 =
            static_cast<uint8_t>(w00 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s2]));
        const uint8_t w03 =
            static_cast<uint8_t>(w01 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s2]));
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
        const uint8_t w01 =
            static_cast<uint8_t>(w00 ^ static_cast<uint8_t>(kLocalTower.s_basis[s0][s1]));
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
            avx512_bfly_r2_fwd_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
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
        const Tw16Bytes t1 = make_tw16_bytes(w1);
        const Tw16Bytes t00 = make_tw16_bytes(w00);
        const Tw16Bytes t01 = make_tw16_bytes(w01);
        if (w1 == 0u) {
            gf16_r4_fwd_oop_group<true, false>(dp0 + sb, dp1 + sb,
                                               static_cast<size_t>(step) * dst_stride, dst_stride,
                                               sp0 + sb, sp1 + sb,
                                               static_cast<size_t>(step) * src_stride, src_stride,
                                               step, t1, t00, t01, len);
        } else if ((w1 >> 8u) == 0u) {
            gf16_r4_fwd_oop_group<false, true>(dp0 + sb, dp1 + sb,
                                               static_cast<size_t>(step) * dst_stride, dst_stride,
                                               sp0 + sb, sp1 + sb,
                                               static_cast<size_t>(step) * src_stride, src_stride,
                                               step, t1, t00, t01, len);
        } else {
            gf16_r4_fwd_oop_group<false, false>(dp0 + sb, dp1 + sb,
                                                static_cast<size_t>(step) * dst_stride, dst_stride,
                                                sp0 + sb, sp1 + sb,
                                                static_cast<size_t>(step) * src_stride, src_stride,
                                                step, t1, t00, t01, len);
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
            avx512_bfly_r2_fwd_oop_gf16(dp0 + odx, dp1 + odx, dp0 + ody, dp1 + ody, sp0 + osx,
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

void avx512_fft_gf8(uint8_t* p0,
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

void avx512_ifft_gf8(uint8_t* p0,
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

void avx512_fft_gf16(PlaneSlab slab,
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
            avx512_fft_gf16(slab_off(slab, blk), 8u, sub_shift, l3_sb, l3_end);
        }
        l3_sb = l3_end;
    }
}

void avx512_ifft_gf16(PlaneSlab slab,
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
            avx512_ifft_gf16(slab_off(slab, blk), 8u, sub_shift, l3_sb, l3_end);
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

void avx512_fft_gf32(PlaneSlab slab,
                     uint32_t log_n,
                     uint32_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
    // Guarded GF(2^16) plane-pair decoupling: for log_n <= 16 and a GF(2^16) shift every
    // twiddle lies in GF(2^16), so the GF(2^32) transform splits exactly into two independent
    // GF(2^16) transforms on (p0, p1) and (p2, p3). Recursive log_n > 16 children re-check here.
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t shift16 = static_cast<uint16_t>(shift);
        avx512_fft_gf16(PlaneSlab{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride},
                        log_n, shift16, byte_begin, byte_end);
        avx512_fft_gf16(PlaneSlab{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride},
                        log_n, shift16, byte_begin, byte_end);
        return;
    }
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
            avx512_fft_gf32(slab_off(slab, blk), split, sub_shift, l3_sb, l3_end);
        }
        l3_sb = l3_end;
    }
}

void avx512_ifft_gf32(PlaneSlab slab,
                      uint32_t log_n,
                      uint32_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
    // Guarded GF(2^16) plane-pair decoupling: for log_n <= 16 and a GF(2^16) shift every
    // twiddle lies in GF(2^16), so the GF(2^32) transform splits exactly into two independent
    // GF(2^16) transforms on (p0, p1) and (p2, p3). Recursive log_n > 16 children re-check here.
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t shift16 = static_cast<uint16_t>(shift);
        avx512_ifft_gf16(PlaneSlab{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride},
                         log_n, shift16, byte_begin, byte_end);
        avx512_ifft_gf16(PlaneSlab{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride},
                         log_n, shift16, byte_begin, byte_end);
        return;
    }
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
            avx512_ifft_gf32(slab_off(slab, blk), split, sub_shift, l3_sb, l3_end);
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
            avx512_r2_inv_zero_hi_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                      p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                      w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            avx512_scale_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                             p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            avx512_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                   p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w,
                                   len);
        }
    }
    return true;
}

void avx512_ifft_pruned_gf8(uint8_t* p0,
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
        avx512_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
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
            avx512_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                       slab.p[1] + oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx512_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                              len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx512_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                    w, len);
        }
    }
    return true;
}

void avx512_ifft_pruned_gf16(PlaneSlab slab,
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
        avx512_ifft_gf16(slab, log_n, shift, byte_begin, byte_end);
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
            avx512_r2_inv_zero_hi_gf32_slab(slab, ox, oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx512_scale_gf32_impl(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox,
                                   slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy,
                                   w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx512_bfly_r2_inv_gf32_impl(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                         slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                         slab.p[2] + oy, slab.p[3] + oy, w, len);
        }
    }
    return true;
}

void avx512_ifft_pruned_gf32(PlaneSlab slab,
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
        avx512_ifft_gf32(slab, log_n, shift, byte_begin, byte_end);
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

void avx512_fft_subcoset_gf8(uint8_t* dst,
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
                        avx512_r2_lo_only_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                                  src + static_cast<size_t>(j) * src_stride + sb,
                                                  src + static_cast<size_t>(j + half) * src_stride +
                                                      sb,
                                                  w, len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        avx512_mul_add_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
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

void avx512_fft_subcoset_gf16(PlaneSlab dst,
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
                        avx512_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo,
                                                   src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi,
                                                   w, len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                        const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                        avx512_mul_add_gf16(dst.p[0] + olo, dst.p[1] + olo, dst.p[0] + ohi,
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

void avx512_fft_subcoset_gf32(PlaneSlab dst,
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
                    avx512_r2_lo_only_oop_gf32_slab(dst, od, src, olo, ohi, w, len);
                }
                from_src = false;
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                    avx512_mul_add_gf32_impl(dst.p[0] + olo, dst.p[1] + olo, dst.p[2] + olo,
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
            avx512_r2_lo_only_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                      src + static_cast<size_t>(j) * src_stride + sb,
                                      src + static_cast<size_t>(j + half) * src_stride + sb, w1,
                                      len);
        }
        fft_targets_gf8_rec(work, work_stride, work, work_stride, st, shift1, half_base, targets,
                            t_beg, t_end, out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            avx512_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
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

void avx512_fft_targets_gf8(uint8_t* work,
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
            avx512_r2_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + olo,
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
            avx512_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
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

void avx512_fft_targets_gf16(PlaneSlab work,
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
            avx512_r2_lo_only_oop_gf32_slab(work, od, src, olo, ohi, w1, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift1, half_base, targets, t_beg, t_end,
                             out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx512_bfly_r2_fwd_oop_gf32_slab(work, odx, ody, src, osx, osy, w, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_mid,
                             out_targets, sb, len);
        const PlaneSlab work_hi = slab_off(work, half);
        fft_targets_gf32_rec(work_hi, as_cslab(work_hi), st, shift ^ kLocalTower.basis[st],
                             mid_idx, targets, t_mid, t_end, out_targets, sb, len);
    }
}

void avx512_fft_targets_gf32(PlaneSlab work,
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

void avx512_ifft_online_step_gf8(uint8_t* p0,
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
                avx512_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                       p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                       w, len);
            }
        }
        sb += len;
    }
}

void avx512_ifft_online_step_gf16(PlaneSlab slab,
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
                avx512_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                        slab.p[1] + oy, w, len);
            }
        }
        sb += len;
    }
}

void avx512_ifft_online_step_gf32(PlaneSlab slab,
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
                avx512_bfly_r2_inv_gf32_impl(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                             slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                             slab.p[2] + oy, slab.p[3] + oy, w, len);
            }
        }
        sb += len;
    }
}

// ============================================================================
// 9. Zero-Multiply Cache-Oblivious Novel-Basis Formal Derivative (Any `len`)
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

void avx512_deriv_plane_slab(uint8_t* p0,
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

void avx512_deriv_novel_plane(uint8_t* p0,
                              size_t row_stride,
                              uint32_t len,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (p0 == nullptr || len == 0u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(len, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t bytes = min_sz(sb_step, byte_end - sb);
        avx512_deriv_plane_slab(p0, row_stride, len, sb, bytes);
        sb += bytes;
    }
}

// ============================================================================
// 10. Track W-1: Zero-Scratch Strided Point & <= 16-Row Subcoset Evaluators
//     (Cand 1b radix-4 + carry stack, Cand 1d shortened, Cand P5 / gated 1d+P5)
//   - 64B column strips with guard-page-safe __mmask64 tails (one ZMM per plane per row).
//   - Per-level twiddles tw[s] = s_s(x) precomputed once as compact byte forms (EvTw) with
//     value-based subfield collapse (0 / 1 / GF8 / GF16 / V / diag-V / general GF32).
//   - Carry stack, strip temporaries and the <= 16-row subcoset accumulator are explicit
//     64B-aligned stack arrays addressed through a laundered GPR pointer (never %rsp spills).
//   - All results are exact field identities of the scalar references (bit-identical) and
//     respect the same permitted source ranges (Cand 1d never touches rows [h, 2h - Q)).
// ============================================================================

constexpr uint32_t kEvStkSlots = 22u;  // radix-4 carry stack (levels 2..23)
constexpr uint32_t kEvTmpSlots = 3u;   // a_total / a_tail / b_tail strips (Cand 1d)
constexpr uint32_t kEvChunk = 256u;    // subcoset weight-entry chunk (256 x 16B = 4 KiB)
constexpr size_t kEvStrip = 64u;

constexpr uint8_t kEvZero = 0u;
constexpr uint8_t kEvOne = 1u;
constexpr uint8_t kEvSub8 = 2u;
constexpr uint8_t kEvSub16 = 3u;
constexpr uint8_t kEvImagV = 4u;
constexpr uint8_t kEvDiagV = 5u;
constexpr uint8_t kEvGeneral = 6u;

// Compact twiddle / weight descriptor: kind + 9 Karatsuba LUT bytes (+ group row for P5 entries).
struct alignas(16) EvTw {
    uint8_t kind;
    Tw32Bytes b;
    uint8_t pad[2];
    uint32_t row;
};

static_assert(sizeof(EvTw) == 16u, "EvTw must stay 16 bytes");

constexpr uint32_t l_gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = l_gf16_mul(a0, b0);
    const uint16_t p1 = l_gf16_mul(a1, b1);
    const uint16_t p2 = l_gf16_mul(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    const uint16_t lo = static_cast<uint16_t>(p0 ^ l_gf16_mul(kLocalBeta, p1));
    const uint16_t hi = static_cast<uint16_t>(p0 ^ p2);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

static_assert(l_gf32_mul(0x9A3C51E7u, 0x9A3C51E7u) == l_gf32_sq(0x9A3C51E7u),
              "local GF(2^32) multiply diverged from local squaring");
static_assert(l_gf32_mul(0x0001F00Du, 1u) == 0x0001F00Du, "local GF(2^32) unit");

template <uint32_t P>
struct EvField;

template <>
struct EvField<1u> {
    static CHEETAH_FORCE_INLINE uint32_t mul(uint32_t a, uint32_t b) noexcept {
        return l_gf8_mul(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
    }
    static CHEETAH_FORCE_INLINE uint32_t sq(uint32_t a) noexcept {
        return kLocalGf8.sq[a & 0xFFu];
    }
    static CHEETAH_FORCE_INLINE uint32_t sbasis(uint32_t s, uint32_t p) noexcept {
        return kLocalTower.s_basis[s][p] & 0xFFu;
    }
    static CHEETAH_FORCE_INLINE EvTw make(uint32_t w) noexcept {
        EvTw t{};
        t.kind = (w == 0u) ? kEvZero : ((w == 1u) ? kEvOne : kEvSub8);
        t.b.k[0] = static_cast<uint8_t>(w);
        return t;
    }
};

template <>
struct EvField<2u> {
    static CHEETAH_FORCE_INLINE uint32_t mul(uint32_t a, uint32_t b) noexcept {
        return l_gf16_mul(static_cast<uint16_t>(a), static_cast<uint16_t>(b));
    }
    static CHEETAH_FORCE_INLINE uint32_t sq(uint32_t a) noexcept {
        return l_gf16_sq(static_cast<uint16_t>(a));
    }
    static CHEETAH_FORCE_INLINE uint32_t sbasis(uint32_t s, uint32_t p) noexcept {
        return kLocalTower.s_basis[s][p] & 0xFFFFu;
    }
    static CHEETAH_FORCE_INLINE EvTw make(uint32_t w) noexcept {
        EvTw t{};
        if (w == 0u) {
            t.kind = kEvZero;
        } else if (w == 1u) {
            t.kind = kEvOne;
        } else if ((w >> 8u) == 0u) {
            t.kind = kEvSub8;
            t.b.k[0] = static_cast<uint8_t>(w);
        } else {
            const Tw16Bytes m16 = make_tw16_bytes(static_cast<uint16_t>(w));
            t.kind = kEvSub16;
            t.b.k[0] = m16.k0;
            t.b.k[1] = m16.k1;
            t.b.k[2] = m16.k2;
        }
        return t;
    }
};

template <>
struct EvField<4u> {
    static CHEETAH_FORCE_INLINE uint32_t mul(uint32_t a, uint32_t b) noexcept {
        return (a == 0u || b == 0u) ? 0u : l_gf32_mul(a, b);
    }
    static CHEETAH_FORCE_INLINE uint32_t sq(uint32_t a) noexcept {
        return l_gf32_sq(a);
    }
    static CHEETAH_FORCE_INLINE uint32_t sbasis(uint32_t s, uint32_t p) noexcept {
        return kLocalTower.s_basis[s][p];
    }
    static CHEETAH_FORCE_INLINE EvTw make(uint32_t w) noexcept {
        EvTw t{};
        if (w == 0u) {
            t.kind = kEvZero;
            return t;
        }
        if (w == 1u) {
            t.kind = kEvOne;
            return t;
        }
        t.b = make_tw32_bytes(w);
        switch (classify_tw32(w)) {
            case Tw32Kind::Subfield8: t.kind = kEvSub8; break;
            case Tw32Kind::Subfield16: t.kind = kEvSub16; break;
            case Tw32Kind::ImaginaryV: t.kind = kEvImagV; break;
            case Tw32Kind::DiagonalV: t.kind = kEvDiagV; break;
            default: t.kind = kEvGeneral; break;
        }
        return t;
    }
};

template <uint32_t P>
struct EvSrc {
    const uint8_t* p[P];
    size_t stride;
};

// x ^= w * y over P planes (exact; value-based subfield collapse via t->kind).
template <uint32_t P>
CHEETAH_FORCE_INLINE void ev_mac(__m512i (&x)[P],
                                 const __m512i (&y)[P],
                                 const EvTw* t,
                                 const NibblePair* tbl,
                                 __m512i mask_0f) noexcept {
    const uint8_t kind = t->kind;
    if (kind == kEvZero) return;
    if (kind == kEvOne) {
        for (uint32_t i = 0u; i < P; ++i) x[i] = _mm512_xor_si512(x[i], y[i]);
        return;
    }
    if constexpr (P == 1u) {
        x[0] = gf8_mac_lut_zmm(x[0], y[0], load_lut_streamed_zmm(tbl, t->b.k[0]), mask_0f);
    } else if constexpr (P == 2u) {
        if (kind == kEvSub8) {
            const LutZmm l0 = load_lut_streamed_zmm(tbl, t->b.k[0]);
            x[0] = gf8_mac_lut_zmm(x[0], y[0], l0, mask_0f);
            x[1] = gf8_mac_lut_zmm(x[1], y[1], l0, mask_0f);
        } else {
            gf16_mac_streamed_zmm(x[0], x[1], y[0], y[1], tbl, t->b.k[0], t->b.k[1], t->b.k[2],
                                  mask_0f);
        }
    } else {
        switch (kind) {
            case kEvSub8:
                gf32_mac_streamed_kind_zmm<Tw32Kind::Subfield8>(x[0], x[1], x[2], x[3], y[0], y[1],
                                                                y[2], y[3], tbl, &t->b, mask_0f);
                break;
            case kEvSub16:
                gf32_mac_streamed_kind_zmm<Tw32Kind::Subfield16>(x[0], x[1], x[2], x[3], y[0], y[1],
                                                                 y[2], y[3], tbl, &t->b, mask_0f);
                break;
            case kEvImagV:
                gf32_mac_streamed_kind_zmm<Tw32Kind::ImaginaryV>(x[0], x[1], x[2], x[3], y[0], y[1],
                                                                 y[2], y[3], tbl, &t->b, mask_0f);
                break;
            case kEvDiagV:
                gf32_mac_streamed_kind_zmm<Tw32Kind::DiagonalV>(x[0], x[1], x[2], x[3], y[0], y[1],
                                                                y[2], y[3], tbl, &t->b, mask_0f);
                break;
            default:
                gf32_mac_streamed_kind_zmm<Tw32Kind::General>(x[0], x[1], x[2], x[3], y[0], y[1],
                                                              y[2], y[3], tbl, &t->b, mask_0f);
                break;
        }
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#define AVX512_UNROLL_4 _Pragma("GCC unroll 4")
#else
#define AVX512_UNROLL_4
#endif

template <uint32_t P>
CHEETAH_FORCE_INLINE void ev_load_row(__m512i (&v)[P],
                                      const EvSrc<P>& s,
                                      uint32_t row,
                                      size_t sb,
                                      __mmask64 lanes) noexcept {
    const size_t off = static_cast<size_t>(row) * s.stride + sb;
    AVX512_UNROLL_4
    for (uint32_t i = 0u; i < P; ++i) v[i] = _mm512_maskz_loadu_epi8(lanes, s.p[i] + off);
}

template <uint32_t P>
CHEETAH_FORCE_INLINE void ev_ld(__m512i (&v)[P], const __m512i* mem) noexcept {
    AVX512_UNROLL_4
    for (uint32_t i = 0u; i < P; ++i) v[i] = _mm512_load_si512(mem + i);
}

template <uint32_t P>
CHEETAH_FORCE_INLINE void ev_st(__m512i* mem, const __m512i (&v)[P]) noexcept {
    AVX512_UNROLL_4
    for (uint32_t i = 0u; i < P; ++i) _mm512_store_si512(mem + i, v[i]);
}

CHEETAH_FORCE_INLINE __mmask64 ev_strip_mask(size_t len) noexcept {
    return (len >= kEvStrip) ? ~__mmask64{0u} : tail_mask64(len);
}

// Radix-4 leaves (C0 ^ w0*C1) ^ w1*(C2 ^ w0*C3) folded into the binary-counter carry stack
// `stk[slot * P + plane]` (mirrors fold_r4_groups_*). When `out != nullptr`, the group that
// completes level `complete_dim` is written to `out` instead of the stack.
template <uint32_t P>
CHEETAH_NOINLINE void ev_push_groups(__m512i* stk,
                                     __m512i* out,
                                     const EvSrc<P>& src,
                                     uint32_t row_start,
                                     uint32_t num_groups,
                                     uint32_t complete_dim,
                                     const EvTw* tw,
                                     size_t sb,
                                     __mmask64 lanes) noexcept {
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const EvSrc<P> s = src;
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t r = row_start + (g << 2u);
        __m512i t0[P];
        __m512i t1[P];
        __m512i c[P];
        ev_load_row<P>(t0, s, r, sb, lanes);
        ev_load_row<P>(c, s, r + 1u, sb, lanes);
        ev_mac<P>(t0, c, tw, tbl, mask_0f);
        ev_load_row<P>(t1, s, r + 2u, sb, lanes);
        ev_load_row<P>(c, s, r + 3u, sb, lanes);
        ev_mac<P>(t1, c, tw, tbl, mask_0f);
        ev_mac<P>(t0, t1, tw + 1, tbl, mask_0f);
        const uint32_t tz = ctz32_local(g + 1u);
        for (uint32_t lv = 0u; lv < tz; ++lv) {
            __m512i x[P];
            ev_ld<P>(x, stk + static_cast<size_t>(lv) * P);
            ev_mac<P>(x, t0, tw + 2u + lv, tbl, mask_0f);
            for (uint32_t i = 0u; i < P; ++i) t0[i] = x[i];
        }
        if (out != nullptr && 2u + tz == complete_dim) {
            ev_st<P>(out, t0);
        } else {
            ev_st<P>(stk + static_cast<size_t>(tz) * P, t0);
        }
    }
}

// out = E_dim(C[row_start .. row_start + 2^dim)) (mirrors fold_pow2_strip_*).
template <uint32_t P>
CHEETAH_FORCE_INLINE void ev_fold_pow2(__m512i* stk,
                                       __m512i* out,
                                       const EvSrc<P>& src,
                                       uint32_t row_start,
                                       uint32_t dim,
                                       const EvTw* tw,
                                       size_t sb,
                                       __mmask64 lanes,
                                       const NibblePair* tbl,
                                       __m512i mask_0f) noexcept {
    if (dim >= 2u) {
        ev_push_groups<P>(stk, out, src, row_start, uint32_t{1u} << (dim - 2u), dim, tw, sb,
                          lanes);
        return;
    }
    __m512i a[P];
    ev_load_row<P>(a, src, row_start, sb, lanes);
    if (dim == 1u) {
        __m512i b[P];
        ev_load_row<P>(b, src, row_start + 1u, sb, lanes);
        ev_mac<P>(a, b, tw, tbl, mask_0f);
    }
    ev_st<P>(out, a);
}

// a = stk[lv - 2] ^ tw[lv] * a for lv in [from, p).
template <uint32_t P>
CHEETAH_FORCE_INLINE void ev_climb(const __m512i* stk,
                                   __m512i* a_mem,
                                   uint32_t from,
                                   uint32_t p,
                                   const EvTw* tw,
                                   const NibblePair* tbl,
                                   __m512i mask_0f) noexcept {
    __m512i a[P];
    ev_ld<P>(a, a_mem);
    for (uint32_t lv = from; lv < p; ++lv) {
        __m512i x[P];
        ev_ld<P>(x, stk + static_cast<size_t>(lv - 2u) * P);
        ev_mac<P>(x, a, tw + lv, tbl, mask_0f);
        for (uint32_t i = 0u; i < P; ++i) a[i] = x[i];
    }
    ev_st<P>(a_mem, a);
}

// Strip driver for eval_point_gf*: full Cand 1b (incl. log_n 0/1 endpoints) or Cand 1d.
template <uint32_t P>
CHEETAH_NOINLINE void ev_point_run(uint8_t* const* dst,
                                   const EvSrc<P>& src,
                                   uint32_t log_n,
                                   uint32_t q,
                                   const EvTw* tw,
                                   const EvTw* alpha_gamma,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    alignas(64) __m512i work[(kEvStkSlots + kEvTmpSlots) * P];
    __m512i* wk = work;
    AVX512_ASM_BARRIER("+r"(wk));
    __m512i* const stk = wk;
    __m512i* const t_tot = wk + static_cast<size_t>(kEvStkSlots) * P;
    __m512i* const t_tail = t_tot + P;
    __m512i* const t_b = t_tail + P;
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const bool full = (log_n < 2u) || (q > log_n - 2u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvStrip, byte_end - sb);
        const __mmask64 lanes = ev_strip_mask(len);
        __m512i o[P];
        if (full) {
            ev_fold_pow2<P>(stk, t_tot, src, 0u, log_n, tw, sb, lanes, tbl, mask_0f);
            ev_ld<P>(o, t_tot);
        } else {
            const uint32_t p = log_n - 1u;
            const uint32_t h = uint32_t{1u} << p;
            const uint32_t qr = uint32_t{1u} << q;
            if (p == 1u) {
                // log_n == 2, q == 0: A = C0 ^ w0*C1, A_tail = C1 (row 2 never read).
                ev_fold_pow2<P>(stk, t_tot, src, 0u, 1u, tw, sb, lanes, tbl, mask_0f);
                ev_fold_pow2<P>(stk, t_tail, src, 1u, 0u, tw, sb, lanes, tbl, mask_0f);
            } else if (q >= 2u) {
                ev_push_groups<P>(stk, nullptr, src, 0u, (h - qr) >> 2u, 0u, tw, sb, lanes);
                ev_fold_pow2<P>(stk, t_tail, src, h - qr, q, tw, sb, lanes, tbl, mask_0f);
                __m512i a[P];
                ev_ld<P>(a, t_tail);
                ev_st<P>(t_tot, a);
                ev_climb<P>(stk, t_tot, q, p, tw, tbl, mask_0f);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    ev_push_groups<P>(stk, nullptr, src, 0u, g_pref, 0u, tw, sb, lanes);
                }
                // Last 4-row group [h-4, h): left = E_1(C[h-4..h-2)).
                ev_fold_pow2<P>(stk, t_tot, src, h - 4u, 1u, tw, sb, lanes, tbl, mask_0f);
                __m512i right[P];
                if (q == 1u) {
                    ev_fold_pow2<P>(stk, t_tail, src, h - 2u, 1u, tw, sb, lanes, tbl, mask_0f);
                    ev_ld<P>(right, t_tail);
                } else {
                    ev_fold_pow2<P>(stk, t_tail, src, h - 1u, 0u, tw, sb, lanes, tbl, mask_0f);
                    __m512i tl[P];
                    ev_ld<P>(tl, t_tail);
                    ev_load_row<P>(right, src, h - 2u, sb, lanes);
                    ev_mac<P>(right, tl, tw, tbl, mask_0f);
                }
                __m512i left[P];
                ev_ld<P>(left, t_tot);
                ev_mac<P>(left, right, tw + 1, tbl, mask_0f);
                ev_st<P>(t_tot, left);
                ev_climb<P>(stk, t_tot, 2u, p, tw, tbl, mask_0f);
            }
            ev_fold_pow2<P>(stk, t_b, src, 2u * h - qr, q, tw, sb, lanes, tbl, mask_0f);
            __m512i a[P];
            __m512i bt[P];
            __m512i tl[P];
            ev_ld<P>(a, t_tot);
            AVX512_UNROLL_4
            for (uint32_t i = 0u; i < P; ++i) o[i] = _mm512_setzero_si512();
            ev_mac<P>(o, a, alpha_gamma, tbl, mask_0f);
            ev_ld<P>(bt, t_b);
            ev_ld<P>(tl, t_tail);
            AVX512_UNROLL_4
            for (uint32_t i = 0u; i < P; ++i) bt[i] = _mm512_xor_si512(bt[i], tl[i]);
            ev_mac<P>(o, bt, alpha_gamma + 1, tbl, mask_0f);
        }
        AVX512_UNROLL_4
        for (uint32_t i = 0u; i < P; ++i) _mm512_mask_storeu_epi8(dst[i] + sb, lanes, o[i]);
        sb += len;
    }
}

template <uint32_t P>
CHEETAH_NOINLINE void ev_point_field(uint8_t* const* dst,
                                     const EvSrc<P>& src,
                                     uint32_t log_n,
                                     uint32_t x,
                                     uint32_t q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept {
    using F = EvField<P>;
    uint32_t raw[kMaxFftDim32]{};
    alignas(16) EvTw tw[kMaxFftDim32]{};
    raw[0] = x;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) raw[s + 1u] = F::sq(raw[s]) ^ raw[s];
    const uint32_t ntw = (log_n == 0u) ? 1u : log_n;
    for (uint32_t s = 0u; s < ntw; ++s) tw[s] = F::make(raw[s]);
    alignas(16) EvTw ag[2];
    ag[0] = F::make(0u);
    ag[1] = F::make(0u);
    if (log_n >= 2u && q <= log_n - 2u) {
        const uint32_t p = log_n - 1u;
        uint32_t gamma = raw[p];
        for (uint32_t s = q; s < p; ++s) gamma = F::mul(gamma, 1u ^ F::sbasis(s, p) ^ raw[s]);
        ag[0] = F::make(1u ^ raw[p]);
        ag[1] = F::make(gamma);
    }
    ev_point_run<P>(dst, src, log_n, q, tw, ag, byte_begin, byte_end);
}

// Band generator for P5 / gated 1d+P5 contraction weights (mirrors the scalar binary-counter
// products exactly; zero weights are skipped so their rows are never read).
template <uint32_t P>
struct EvWeightGen {
    uint32_t band_base[3]{};
    uint32_t band_cnt[3]{};
    uint32_t band_dim[3]{};
    uint32_t band_scale[3]{};
    uint32_t num_bands = 0u;
    uint32_t c = 0u;
    const uint32_t* w = nullptr;
    uint32_t bi = 0u;
    uint32_t j = 0u;
    uint32_t prod[kMaxFftDim32 + 1u]{};

    void add(uint32_t base, uint32_t cnt, uint32_t dim_w, uint32_t scale) noexcept {
        if (scale == 0u) return;
        band_base[num_bands] = base;
        band_cnt[num_bands] = cnt;
        band_dim[num_bands] = dim_w;
        band_scale[num_bands] = scale;
        ++num_bands;
    }

    void init_band() noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 0u; k <= band_dim[bi]; ++k) prod[k] = band_scale[bi];
        j = 0u;
    }

    void reset() noexcept {
        bi = 0u;
        j = 0u;
        if (num_bands != 0u) init_band();
    }

    bool done() const noexcept { return bi >= num_bands; }

    uint32_t fill(EvTw* out, uint32_t cap) noexcept {
        uint32_t n = 0u;
        while (bi < num_bands && n < cap) {
            const uint32_t wj = prod[0];
            if (wj != 0u) {
                out[n] = EvField<P>::make(wj);
                out[n].row = (band_base[bi] + j) << c;
                ++n;
            }
            if (j + 1u < band_cnt[bi]) {
                const uint32_t tz = ctz32_local(j + 1u);
                const uint32_t nv = EvField<P>::mul(prod[tz + 1u], w[c + tz]);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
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

// acc[l] (^)= sum_e W_e * src[row_e + l] for l in [0, m_rows), acc held in registers per row.
template <uint32_t P>
CHEETAH_NOINLINE void ev_apply_chunk(uint8_t* acc_b,
                                     const EvSrc<P>& src,
                                     const EvTw* ents,
                                     uint32_t n_ent,
                                     uint32_t m_rows,
                                     bool first,
                                     size_t sb,
                                     __mmask64 lanes) noexcept {
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const EvSrc<P> s = src;
    for (uint32_t l = 0u; l < m_rows; ++l) {
        __m512i x[P];
        if (first) {
            for (uint32_t i = 0u; i < P; ++i) x[i] = _mm512_setzero_si512();
        } else {
            for (uint32_t i = 0u; i < P; ++i) {
                x[i] = _mm512_load_si512(acc_b + (static_cast<size_t>(l) * P + i) * kEvStrip);
            }
        }
        for (uint32_t e = 0u; e < n_ent; ++e) {
            const EvTw* t = ents + e;
            __m512i v[P];
            ev_load_row<P>(v, s, t->row + l, sb, lanes);
            ev_mac<P>(x, v, t, tbl, mask_0f);
        }
        for (uint32_t i = 0u; i < P; ++i) {
            _mm512_store_si512(acc_b + (static_cast<size_t>(l) * P + i) * kEvStrip, x[i]);
        }
    }
}

// In-place size-2^log_m FFT at field shift `z` on P planes (this TU's own kernels).
template <uint32_t P>
CHEETAH_FORCE_INLINE void ev_fft_planes(uint8_t* const* p,
                                        size_t row_stride,
                                        uint32_t log_m,
                                        uint32_t z,
                                        size_t byte_begin,
                                        size_t byte_end) noexcept {
    if constexpr (P == 1u) {
        avx512_fft_gf8(p[0], row_stride, log_m, static_cast<uint8_t>(z), byte_begin, byte_end);
    } else if constexpr (P == 2u) {
        avx512_fft_gf16(PlaneSlab{{p[0], p[1], nullptr, nullptr}, row_stride}, log_m,
                        static_cast<uint16_t>(z), byte_begin, byte_end);
    } else {
        avx512_fft_gf32(PlaneSlab{{p[0], p[1], p[2], p[3]}, row_stride}, log_m, z, byte_begin,
                        byte_end);
    }
}

template <uint32_t P>
CHEETAH_NOINLINE void ev_subcoset_run(uint8_t* const* dstp,
                                      size_t dst_stride,
                                      const EvSrc<P>& src,
                                      uint32_t log_n,
                                      uint32_t c,
                                      uint32_t z,
                                      uint32_t q,
                                      size_t byte_begin,
                                      size_t byte_end) noexcept {
    using F = EvField<P>;
    const uint32_t m_rows = uint32_t{1u} << c;
    if (log_n == c) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m_rows; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.stride + byte_begin;
            for (uint32_t i = 0u; i < P; ++i) std::memcpy(dstp[i] + doff, src.p[i] + soff, nbytes);
        }
        ev_fft_planes<P>(dstp, dst_stride, c, z, byte_begin, byte_end);
        return;
    }
    uint32_t w_all[kMaxFftDim32]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) w_all[s + 1u] = F::sq(w_all[s]) ^ w_all[s];
    EvWeightGen<P> gen;
    gen.c = c;
    gen.w = w_all;
    const bool use_shortened = (log_n >= 2u) && (q <= log_n - 2u) && (c <= q);
    if (!use_shortened) {
        const uint32_t d_hi = log_n - c;
        gen.add(0u, uint32_t{1u} << d_hi, d_hi, 1u);
    } else {
        const uint32_t p = log_n - 1u;
        const uint32_t d_hi_p = p - c;
        const uint32_t q_hi = q - c;
        const uint32_t h_grp = uint32_t{1u} << d_hi_p;
        const uint32_t q_grp = uint32_t{1u} << q_hi;
        const uint32_t alpha = 1u ^ w_all[p];
        uint32_t gamma = w_all[p];
        uint32_t w_hi_tail = 1u;
        for (uint32_t s = q; s < p; ++s) {
            gamma = F::mul(gamma, 1u ^ F::sbasis(s, p) ^ w_all[s]);
            w_hi_tail = F::mul(w_hi_tail, w_all[s]);
        }
        const uint32_t beta_a = F::mul(alpha, w_hi_tail) ^ gamma;
        gen.add(0u, h_grp - q_grp, d_hi_p, alpha);
        gen.add(h_grp - q_grp, q_grp, q_hi, beta_a);
        gen.add(2u * h_grp - q_grp, q_grp, q_hi, gamma);
    }
    alignas(64) EvTw ents[kEvChunk];
    // Flat byte accumulator (row l, plane i at (l * P + i) * 64): one object, byte-addressed.
    alignas(64) uint8_t accbuf[16u * P * kEvStrip];
    uint8_t* acc_b = accbuf;
    AVX512_ASM_BARRIER("+r"(acc_b));
    uint8_t* accp[P];
    for (uint32_t i = 0u; i < P; ++i) accp[i] = acc_b + static_cast<size_t>(i) * kEvStrip;
    constexpr size_t kAccStride = kEvStrip * P;
    gen.reset();
    const uint32_t n0 = gen.fill(ents, kEvChunk);
    const bool cached = gen.done();
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kEvStrip, byte_end - sb);
        const __mmask64 lanes = ev_strip_mask(len);
        if (cached) {
            ev_apply_chunk<P>(acc_b, src, ents, n0, m_rows, true, sb, lanes);
        } else {
            gen.reset();
            bool first = true;
            do {
                const uint32_t n = gen.fill(ents, kEvChunk);
                ev_apply_chunk<P>(acc_b, src, ents, n, m_rows, first, sb, lanes);
                first = false;
            } while (!gen.done());
        }
        ev_fft_planes<P>(accp, kAccStride, c, z, 0u, len);
        for (uint32_t l = 0u; l < m_rows; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst_stride + sb;
            for (uint32_t i = 0u; i < P; ++i) {
                _mm512_mask_storeu_epi8(dstp[i] + doff, lanes,
                                        _mm512_load_si512(acc_b + (static_cast<size_t>(l) * P + i) * kEvStrip));
            }
        }
        sb += len;
    }
}

CHEETAH_FORCE_INLINE bool ev_slab2_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

CHEETAH_FORCE_INLINE bool ev_slab2_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

CHEETAH_FORCE_INLINE bool ev_slab4_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

CHEETAH_FORCE_INLINE bool ev_slab4_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

void avx512_eval_point_gf8(uint8_t* dst,
                           const uint8_t* src,
                           size_t src_stride,
                           uint32_t log_n,
                           uint8_t eval_point,
                           uint32_t shortened_log_q,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 8u || dst == nullptr || src == nullptr) return;
    const EvSrc<1u> s{{src}, src_stride};
    uint8_t* const d[1] = {dst};
    ev_point_field<1u>(d, s, log_n, eval_point, shortened_log_q, byte_begin, byte_end);
}

void avx512_eval_point_gf16(uint8_t* d0,
                            uint8_t* d1,
                            ConstPlaneSlab src,
                            uint32_t log_n,
                            uint16_t eval_point,
                            uint32_t shortened_log_q,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || d0 == nullptr || d1 == nullptr ||
        !ev_slab2_valid(src)) {
        return;
    }
    const EvSrc<2u> s{{src.p[0], src.p[1]}, src.row_stride};
    uint8_t* const d[2] = {d0, d1};
    ev_point_field<2u>(d, s, log_n, eval_point, shortened_log_q, byte_begin, byte_end);
}

void avx512_eval_point_gf32(uint8_t* const dst[4],
                            ConstPlaneSlab src,
                            uint32_t log_n,
                            uint32_t eval_point,
                            uint32_t shortened_log_q,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim32 || dst == nullptr || dst[0] == nullptr ||
        dst[1] == nullptr || dst[2] == nullptr || dst[3] == nullptr || !ev_slab4_valid(src)) {
        return;
    }
    const EvSrc<4u> s{{src.p[0], src.p[1], src.p[2], src.p[3]}, src.row_stride};
    uint8_t* const d[4] = {dst[0], dst[1], dst[2], dst[3]};
    ev_point_field<4u>(d, s, log_n, eval_point, shortened_log_q, byte_begin, byte_end);
}

void avx512_eval_subcoset_small_gf8(uint8_t* dst,
                                    size_t dst_stride,
                                    const uint8_t* src,
                                    size_t src_stride,
                                    uint32_t log_n,
                                    uint32_t sub_log_n,
                                    uint32_t sub_offset,
                                    uint8_t shift,
                                    uint32_t shortened_log_q,
                                    size_t byte_begin,
                                    size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 8u || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || dst == nullptr || src == nullptr) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m_rows = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m_rows - 1u)) != 0u) return;
    const uint8_t z = static_cast<uint8_t>(shift ^ kLocalGf8.omega8[sub_offset & 0xFFu]);
    if (sub_log_n == 0u) {
        avx512_eval_point_gf8(dst, src, src_stride, log_n, z, shortened_log_q, byte_begin,
                              byte_end);
        return;
    }
    const EvSrc<1u> s{{src}, src_stride};
    uint8_t* const d[1] = {dst};
    ev_subcoset_run<1u>(d, dst_stride, s, log_n, sub_log_n, z, shortened_log_q, byte_begin,
                        byte_end);
}

void avx512_eval_subcoset_small_gf16(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint16_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !ev_slab2_valid(dst) || !ev_slab2_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m_rows = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m_rows - 1u)) != 0u) return;
    const uint16_t z =
        static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(sub_offset)));
    if (sub_log_n == 0u) {
        avx512_eval_point_gf16(dst.p[0], dst.p[1], src, log_n, z, shortened_log_q, byte_begin,
                               byte_end);
        return;
    }
    const EvSrc<2u> s{{src.p[0], src.p[1]}, src.row_stride};
    uint8_t* const d[2] = {dst.p[0], dst.p[1]};
    ev_subcoset_run<2u>(d, dst.row_stride, s, log_n, sub_log_n, z, shortened_log_q, byte_begin,
                        byte_end);
}

void avx512_eval_subcoset_small_gf32(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint32_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim32 || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !ev_slab4_valid(dst) || !ev_slab4_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m_rows = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m_rows - 1u)) != 0u) return;
    const uint32_t z = shift ^ local_omega32(sub_offset);
    if (sub_log_n == 0u) {
        uint8_t* const drow[4] = {dst.p[0], dst.p[1], dst.p[2], dst.p[3]};
        avx512_eval_point_gf32(drow, src, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    const EvSrc<4u> s{{src.p[0], src.p[1], src.p[2], src.p[3]}, src.row_stride};
    uint8_t* const d[4] = {dst.p[0], dst.p[1], dst.p[2], dst.p[3]};
    ev_subcoset_run<4u>(d, dst.row_stride, s, log_n, sub_log_n, z, shortened_log_q, byte_begin,
                        byte_end);
}

// ============================================================================
// 11. Track W-2: Row-Wise GF(2^32) Scale / Mul-Add / Fused 4-Way MAC (+ Dual-Slice)
//   - scale/mul_add: per-row calls into the alias-safe avx512_{scale,mul_add}_gf32 (every
//     required source plane is read before any overlapping destination write, so dst == src is exact).
//   - mac4/mac4_dual: fused per-64B load-then-store (exact s0 == dst), masked tails (0 writes
//     outside the range); general mac4 skips zero-coeff inputs, while the contiguous dual-16
//     specialization skips a source row when both of its left/right coefficients are zero.
// ============================================================================

void avx512_scale_rows_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !ev_slab4_valid(dst) ||
        !ev_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + doff, dst.p[1] + doff, dst.p[2] + doff,
                                dst.p[3] + doff};
        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff, src.p[2] + soff,
                                      src.p[3] + soff};
        avx512_scale_gf32(dp, sp, coeffs[r], nbytes);
    }
}

void avx512_mul_add_rows_gf32(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t num_rows,
                              const uint32_t* coeffs,
                              size_t byte_begin,
                              size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !ev_slab4_valid(dst) ||
        !ev_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + doff, dst.p[1] + doff, dst.p[2] + doff,
                                dst.p[3] + doff};
        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff, src.p[2] + soff,
                                      src.p[3] + soff};
        avx512_mul_add_gf32(dp, sp, coeffs[r], nbytes);
    }
}

// Dual-strip GF(2^16) MAC sharing each streamed LUT across two 64 B strips (xa, xb): -50% LUT loads.
CHEETAH_FORCE_INLINE void gf16_mac_streamed_dual_zmm(__m512i& xa0,
                                                     __m512i& xa1,
                                                     __m512i ya0,
                                                     __m512i ya1,
                                                     __m512i& xb0,
                                                     __m512i& xb1,
                                                     __m512i yb0,
                                                     __m512i yb1,
                                                     const NibblePair* tbl,
                                                     uint8_t k0,
                                                     uint8_t k1,
                                                     uint8_t k2,
                                                     __m512i mask_0f) noexcept {
    const LutZmm l0 = load_lut_streamed_zmm(tbl, k0);
    const __m512i pa = gf8_mul_lut_zmm(ya0, l0, mask_0f);
    const __m512i pb = gf8_mul_lut_zmm(yb0, l0, mask_0f);
    const LutZmm l1 = load_lut_streamed_zmm(tbl, k1);
    xa0 = zmm_xor3(xa0, pa, gf8_mul_lut_zmm(ya1, l1, mask_0f));
    xb0 = zmm_xor3(xb0, pb, gf8_mul_lut_zmm(yb1, l1, mask_0f));
    const LutZmm l2 = load_lut_streamed_zmm(tbl, k2);
    xa1 = zmm_xor3(xa1, pa, gf8_mul_lut_zmm(_mm512_xor_si512(ya0, ya1), l2, mask_0f));
    xb1 = zmm_xor3(xb1, pb, gf8_mul_lut_zmm(_mm512_xor_si512(yb0, yb1), l2, mask_0f));
}

// Dual-strip GF(2^32) MAC sharing one EvTw across two 64 B strips (xa, xb): -50% LUT broadcasts.
CHEETAH_FORCE_INLINE void ev_mac_dual_gf32(__m512i (&xa)[4],
                                           const __m512i (&ya)[4],
                                           __m512i (&xb)[4],
                                           const __m512i (&yb)[4],
                                           const EvTw* t,
                                           const NibblePair* tbl,
                                           __m512i mask_0f) noexcept {
    switch (t->kind) {
        case kEvZero:
            return;
        case kEvOne:
            for (uint32_t q = 0u; q < 4u; ++q) {
                xa[q] = _mm512_xor_si512(xa[q], ya[q]);
                xb[q] = _mm512_xor_si512(xb[q], yb[q]);
            }
            return;
        case kEvSub8: {
            const LutZmm l0 = load_lut_streamed_zmm(tbl, t->b.k[0]);
            for (uint32_t q = 0u; q < 4u; ++q) {
                xa[q] = gf8_mac_lut_zmm(xa[q], ya[q], l0, mask_0f);
                xb[q] = gf8_mac_lut_zmm(xb[q], yb[q], l0, mask_0f);
            }
            return;
        }
        case kEvSub16: {
            const uint8_t* tk = t->b.k;
            AVX512_ASM_BARRIER("+r"(tk));
            gf16_mac_streamed_dual_zmm(xa[0], xa[1], ya[0], ya[1], xb[0], xb[1], yb[0], yb[1], tbl,
                                       tk[0], tk[1], tk[2], mask_0f);
            AVX512_ASM_BARRIER("+r"(tk));
            gf16_mac_streamed_dual_zmm(xa[2], xa[3], ya[2], ya[3], xb[2], xb[3], yb[2], yb[3], tbl,
                                       tk[0], tk[1], tk[2], mask_0f);
            return;
        }
        case kEvImagV: {
            const uint8_t* tk = t->b.k;
            AVX512_ASM_BARRIER("+r"(tk));
            gf16_mac_streamed_dual_zmm(xa[0], xa[1], ya[2], ya[3], xb[0], xb[1], yb[2], yb[3], tbl,
                                       tk[3], tk[4], tk[5], mask_0f);
            AVX512_ASM_BARRIER("+r"(tk));
            gf16_mac_streamed_dual_zmm(xa[2], xa[3], _mm512_xor_si512(ya[0], ya[2]),
                                       _mm512_xor_si512(ya[1], ya[3]), xb[2], xb[3],
                                       _mm512_xor_si512(yb[0], yb[2]),
                                       _mm512_xor_si512(yb[1], yb[3]), tbl, tk[6], tk[7], tk[8],
                                       mask_0f);
            return;
        }
        case kEvDiagV: {
            const uint8_t* tk = t->b.k;
            AVX512_ASM_BARRIER("+r"(tk));
            {
                const LutZmm l0 = load_lut_streamed_zmm(tbl, tk[0]);
                const __m512i pa = gf8_mul_lut_zmm(ya[0], l0, mask_0f);
                const __m512i pb = gf8_mul_lut_zmm(yb[0], l0, mask_0f);
                const LutZmm l1 = load_lut_streamed_zmm(tbl, tk[1]);
                const __m512i ta0 = gf8_mac_lut_zmm(pa, ya[1], l1, mask_0f);
                const __m512i tb0 = gf8_mac_lut_zmm(pb, yb[1], l1, mask_0f);
                xa[0] = _mm512_xor_si512(xa[0], ta0);
                xa[2] = _mm512_xor_si512(xa[2], ta0);
                xb[0] = _mm512_xor_si512(xb[0], tb0);
                xb[2] = _mm512_xor_si512(xb[2], tb0);
                const LutZmm l2 = load_lut_streamed_zmm(tbl, tk[2]);
                const __m512i ta1 = gf8_mac_lut_zmm(pa, _mm512_xor_si512(ya[0], ya[1]), l2, mask_0f);
                const __m512i tb1 = gf8_mac_lut_zmm(pb, _mm512_xor_si512(yb[0], yb[1]), l2, mask_0f);
                xa[1] = _mm512_xor_si512(xa[1], ta1);
                xa[3] = _mm512_xor_si512(xa[3], ta1);
                xb[1] = _mm512_xor_si512(xb[1], tb1);
                xb[3] = _mm512_xor_si512(xb[3], tb1);
            }
            AVX512_ASM_BARRIER("+r"(tk));
            gf16_mac_streamed_dual_zmm(xa[0], xa[1], ya[2], ya[3], xb[0], xb[1], yb[2], yb[3], tbl,
                                       tk[3], tk[4], tk[5], mask_0f);
            return;
        }
        default: {
            const uint8_t* tk = t->b.k;
            AVX512_ASM_BARRIER("+r"(tk));
            {
                const LutZmm l0 = load_lut_streamed_zmm(tbl, tk[0]);
                const __m512i pa = gf8_mul_lut_zmm(ya[0], l0, mask_0f);
                const __m512i pb = gf8_mul_lut_zmm(yb[0], l0, mask_0f);
                const LutZmm l1 = load_lut_streamed_zmm(tbl, tk[1]);
                const __m512i ta0 = gf8_mac_lut_zmm(pa, ya[1], l1, mask_0f);
                const __m512i tb0 = gf8_mac_lut_zmm(pb, yb[1], l1, mask_0f);
                xa[0] = _mm512_xor_si512(xa[0], ta0);
                xa[2] = _mm512_xor_si512(xa[2], ta0);
                xb[0] = _mm512_xor_si512(xb[0], tb0);
                xb[2] = _mm512_xor_si512(xb[2], tb0);
                const LutZmm l2 = load_lut_streamed_zmm(tbl, tk[2]);
                const __m512i ta1 = gf8_mac_lut_zmm(pa, _mm512_xor_si512(ya[0], ya[1]), l2, mask_0f);
                const __m512i tb1 = gf8_mac_lut_zmm(pb, _mm512_xor_si512(yb[0], yb[1]), l2, mask_0f);
                xa[1] = _mm512_xor_si512(xa[1], ta1);
                xa[3] = _mm512_xor_si512(xa[3], ta1);
                xb[1] = _mm512_xor_si512(xb[1], tb1);
                xb[3] = _mm512_xor_si512(xb[3], tb1);
            }
            AVX512_ASM_BARRIER("+r"(tk));
            gf16_mac_streamed_dual_zmm(xa[0], xa[1], ya[2], ya[3], xb[0], xb[1], yb[2], yb[3], tbl,
                                       tk[3], tk[4], tk[5], mask_0f);
            AVX512_ASM_BARRIER("+r"(tk));
            gf16_mac_streamed_dual_zmm(xa[2], xa[3], _mm512_xor_si512(ya[0], ya[2]),
                                       _mm512_xor_si512(ya[1], ya[3]), xb[2], xb[3],
                                       _mm512_xor_si512(yb[0], yb[2]),
                                       _mm512_xor_si512(yb[1], yb[3]), tbl, tk[6], tk[7], tk[8],
                                       mask_0f);
            return;
        }
    }
}

// d[0..3][0..nbytes) = XOR_k w_k * in[k][0..3][0..nbytes).
// Pairs adjacent 64 B strips (128 B/iter, plus paired 64 B + masked tail for 65..127 B) to halve
// LUT broadcasts (-50%); loads all live inputs for each chunk before storing (exact in_k == d safe).
CHEETAH_NOINLINE void ev_mac4_slice_gf32(uint8_t* const* d,
                                         const uint8_t* const* in,
                                         const EvTw* tw,
                                         size_t nbytes) noexcept {
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    uint8_t* const d0 = d[0];
    uint8_t* const d1 = d[1];
    uint8_t* const d2 = d[2];
    uint8_t* const d3 = d[3];
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i xa[4] = {z, z, z, z};
        __m512i xb[4] = {z, z, z, z};
        for (uint32_t k = 0u; k < 4u; ++k) {
            const EvTw* t = tw + k;
            if (t->kind == kEvZero) continue;
            const uint8_t* const* pk = in + 4u * k;
            __m512i ya[4], yb[4];
            for (uint32_t j = 0u; j < 4u; ++j) {
                ya[j] = _mm512_loadu_si512(pk[j] + i);
                yb[j] = _mm512_loadu_si512(pk[j] + i + 64u);
            }
            ev_mac_dual_gf32(xa, ya, xb, yb, t, tbl, mask_0f);
        }
        _mm512_storeu_si512(d0 + i, xa[0]);
        _mm512_storeu_si512(d1 + i, xa[1]);
        _mm512_storeu_si512(d2 + i, xa[2]);
        _mm512_storeu_si512(d3 + i, xa[3]);
        _mm512_storeu_si512(d0 + i + 64u, xb[0]);
        _mm512_storeu_si512(d1 + i + 64u, xb[1]);
        _mm512_storeu_si512(d2 + i + 64u, xb[2]);
        _mm512_storeu_si512(d3 + i + 64u, xb[3]);
    }
    const size_t rem = nbytes - i;
    if (rem > 64u) {
        const __mmask64 lanes = tail_mask64(rem - 64u);
        const __m512i z = _mm512_setzero_si512();
        __m512i xa[4] = {z, z, z, z};
        __m512i xb[4] = {z, z, z, z};
        for (uint32_t k = 0u; k < 4u; ++k) {
            const EvTw* t = tw + k;
            if (t->kind == kEvZero) continue;
            const uint8_t* const* pk = in + 4u * k;
            __m512i ya[4], yb[4];
            for (uint32_t j = 0u; j < 4u; ++j) {
                ya[j] = _mm512_loadu_si512(pk[j] + i);
                yb[j] = _mm512_maskz_loadu_epi8(lanes, pk[j] + i + 64u);
            }
            ev_mac_dual_gf32(xa, ya, xb, yb, t, tbl, mask_0f);
        }
        _mm512_storeu_si512(d0 + i, xa[0]);
        _mm512_storeu_si512(d1 + i, xa[1]);
        _mm512_storeu_si512(d2 + i, xa[2]);
        _mm512_storeu_si512(d3 + i, xa[3]);
        _mm512_mask_storeu_epi8(d0 + i + 64u, lanes, xb[0]);
        _mm512_mask_storeu_epi8(d1 + i + 64u, lanes, xb[1]);
        _mm512_mask_storeu_epi8(d2 + i + 64u, lanes, xb[2]);
        _mm512_mask_storeu_epi8(d3 + i + 64u, lanes, xb[3]);
    } else if (rem > 0u) {
        const __mmask64 lanes = (rem == 64u) ? ~__mmask64{0u} : tail_mask64(rem);
        const __m512i z = _mm512_setzero_si512();
        __m512i acc[4] = {z, z, z, z};
        for (uint32_t k = 0u; k < 4u; ++k) {
            const EvTw* t = tw + k;
            if (t->kind == kEvZero) continue;
            const uint8_t* const* pk = in + 4u * k;
            __m512i v[4];
            for (uint32_t j = 0u; j < 4u; ++j) v[j] = _mm512_maskz_loadu_epi8(lanes, pk[j] + i);
            ev_mac<4u>(acc, v, t, tbl, mask_0f);
        }
        _mm512_mask_storeu_epi8(d0 + i, lanes, acc[0]);
        _mm512_mask_storeu_epi8(d1 + i, lanes, acc[1]);
        _mm512_mask_storeu_epi8(d2 + i, lanes, acc[2]);
        _mm512_mask_storeu_epi8(d3 + i, lanes, acc[3]);
    }
}

// Pure AVX-512 (zero GFNI) contiguous dual-16B (w == 16, r_off == 16) packed MAC4 specialization:
// 2 rows x {L, R} packed into 4 independent 128-bit vpshufb lanes of a 512-bit ZMM (4x throughput
// over masked single-strip, 0 ZMM spills), with 1-row 2-lane packed YMM tail.
CHEETAH_FORCE_INLINE LutZmm load_lut_lane4_zmm(const NibblePair* tbl,
                                               uint8_t c0,
                                               uint8_t c1,
                                               uint8_t c2,
                                               uint8_t c3) noexcept {
    const NibblePair* e0 = &tbl[c0];
    const NibblePair* e1 = &tbl[c1];
    const NibblePair* e2 = &tbl[c2];
    const NibblePair* e3 = &tbl[c3];
    AVX512_ASM_BARRIER("+r"(e0), "+r"(e1), "+r"(e2), "+r"(e3));
    const __m256i lo01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e0->lo))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(e1->lo)), 1);
    const __m256i lo23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e2->lo))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(e3->lo)), 1);
    const __m256i hi01 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e0->hi))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(e1->hi)), 1);
    const __m256i hi23 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e2->hi))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(e3->hi)), 1);
    return LutZmm{
        _mm512_inserti64x4(_mm512_castsi256_si512(lo01), lo23, 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(hi01), hi23, 1),
    };
}

CHEETAH_FORCE_INLINE __m256i gf8_mul_lane2_ymm(__m256i x,
                                               const NibblePair* tbl,
                                               uint8_t c0,
                                               uint8_t c1,
                                               __m256i mask_0f) noexcept {
    const NibblePair* e0 = &tbl[c0];
    const NibblePair* e1 = &tbl[c1];
    AVX512_ASM_BARRIER("+r"(e0), "+r"(e1));
    const __m256i tlo = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e0->lo))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(e1->lo)), 1);
    const __m256i thi = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(e0->hi))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(e1->hi)), 1);
    const __m256i lo = _mm256_and_si256(x, mask_0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(tlo, lo), _mm256_shuffle_epi8(thi, hi));
}

CHEETAH_FORCE_INLINE __m256i ymm_xor3(__m256i a, __m256i b, __m256i c) noexcept {
    return _mm256_ternarylogic_epi64(a, b, c, 0x96);
}

CHEETAH_NOINLINE void avx512_mac4_dual16_rows_gf32(PlaneSlab dst,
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
                                                   const uint32_t* cR3) noexcept {
    const NibblePair* tbl = kNibbleTbl.entry;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const ConstPlaneSlab* const srcs[4] = {&s0, &s1, &s2, &s3};
    const uint32_t* const cl[4] = {cL0, cL1, cL2, cL3};
    const uint32_t* const cr[4] = {cR0, cR1, cR2, cR3};
    uint32_t r = 0u;
    if (dst.row_stride >= 32u) {
        for (; num_rows - r >= 2u; r += 2u) {
            const __m512i z = _mm512_setzero_si512();
            __m512i x0 = z, x1 = z, x2 = z, x3 = z;
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t a0 = cl[s][r];
                const uint32_t a1 = cr[s][r];
                const uint32_t a2 = cl[s][r + 1u];
                const uint32_t a3 = cr[s][r + 1u];
                const uint32_t any = a0 | a1 | a2 | a3;
                if (any == 0u) continue;
                const size_t os0 = static_cast<size_t>(r) * srcs[s]->row_stride;
                const size_t os1 = os0 + srcs[s]->row_stride;
                const bool live0 = ((a0 | a1) != 0u);
                const bool live1 = ((a2 | a3) != 0u);
                auto load2r = [&](uint32_t q) CHEETAH_AVX512_LAMBDA_INLINE {
                    const uint8_t* pq = srcs[s]->p[q];
                    const __m256i lo =
                        live0 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pq + os0))
                              : _mm256_setzero_si256();
                    const __m256i hi =
                        live1 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pq + os1))
                              : _mm256_setzero_si256();
                    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                };
                const __m512i y0 = load2r(0u);
                const __m512i y1 = load2r(1u);
                const __m512i y2 = load2r(2u);
                const __m512i y3 = load2r(3u);
                if ((any >> 8u) == 0u) {
                    const LutZmm l0 = load_lut_lane4_zmm(tbl, static_cast<uint8_t>(a0),
                                                         static_cast<uint8_t>(a1),
                                                         static_cast<uint8_t>(a2),
                                                         static_cast<uint8_t>(a3));
                    x0 = gf8_mac_lut_zmm(x0, y0, l0, mask_0f);
                    x1 = gf8_mac_lut_zmm(x1, y1, l0, mask_0f);
                    x2 = gf8_mac_lut_zmm(x2, y2, l0, mask_0f);
                    x3 = gf8_mac_lut_zmm(x3, y3, l0, mask_0f);
                } else {
                    const Tw32Bytes t0 = make_tw32_bytes(a0);
                    const Tw32Bytes t1 = make_tw32_bytes(a1);
                    const Tw32Bytes t2 = make_tw32_bytes(a2);
                    const Tw32Bytes t3 = make_tw32_bytes(a3);
                    const uint8_t* k0 = t0.k;
                    const uint8_t* k1 = t1.k;
                    const uint8_t* k2 = t2.k;
                    const uint8_t* k3 = t3.k;
                    AVX512_ASM_BARRIER("+r"(k0), "+r"(k1), "+r"(k2), "+r"(k3));
                    {
                        const __m512i p0 = gf8_mul_lut_zmm(
                            y0, load_lut_lane4_zmm(tbl, k0[0], k1[0], k2[0], k3[0]), mask_0f);
                        const __m512i t_0 = gf8_mac_lut_zmm(
                            p0, y1, load_lut_lane4_zmm(tbl, k0[1], k1[1], k2[1], k3[1]), mask_0f);
                        x0 = _mm512_xor_si512(x0, t_0);
                        x2 = _mm512_xor_si512(x2, t_0);
                        const __m512i t_1 = gf8_mac_lut_zmm(
                            p0, _mm512_xor_si512(y0, y1),
                            load_lut_lane4_zmm(tbl, k0[2], k1[2], k2[2], k3[2]), mask_0f);
                        x1 = _mm512_xor_si512(x1, t_1);
                        x3 = _mm512_xor_si512(x3, t_1);
                    }
                    AVX512_ASM_BARRIER("+r"(k0), "+r"(k1), "+r"(k2), "+r"(k3));
                    {
                        const __m512i p0 = gf8_mul_lut_zmm(
                            y2, load_lut_lane4_zmm(tbl, k0[3], k1[3], k2[3], k3[3]), mask_0f);
                        x0 = zmm_xor3(
                            x0, p0,
                            gf8_mul_lut_zmm(
                                y3, load_lut_lane4_zmm(tbl, k0[4], k1[4], k2[4], k3[4]), mask_0f));
                        x1 = zmm_xor3(
                            x1, p0,
                            gf8_mul_lut_zmm(_mm512_xor_si512(y2, y3),
                                            load_lut_lane4_zmm(tbl, k0[5], k1[5], k2[5], k3[5]),
                                            mask_0f));
                    }
                    AVX512_ASM_BARRIER("+r"(k0), "+r"(k1), "+r"(k2), "+r"(k3));
                    {
                        const __m512i u0 = _mm512_xor_si512(y0, y2);
                        const __m512i u1 = _mm512_xor_si512(y1, y3);
                        const __m512i p0 = gf8_mul_lut_zmm(
                            u0, load_lut_lane4_zmm(tbl, k0[6], k1[6], k2[6], k3[6]), mask_0f);
                        x2 = zmm_xor3(
                            x2, p0,
                            gf8_mul_lut_zmm(
                                u1, load_lut_lane4_zmm(tbl, k0[7], k1[7], k2[7], k3[7]), mask_0f));
                        x3 = zmm_xor3(
                            x3, p0,
                            gf8_mul_lut_zmm(_mm512_xor_si512(u0, u1),
                                            load_lut_lane4_zmm(tbl, k0[8], k1[8], k2[8], k3[8]),
                                            mask_0f));
                    }
                }
            }
            const size_t od0 = static_cast<size_t>(r) * dst.row_stride;
            const size_t od1 = od0 + dst.row_stride;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[0] + od0),
                                _mm512_castsi512_si256(x0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[1] + od0),
                                _mm512_castsi512_si256(x1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[2] + od0),
                                _mm512_castsi512_si256(x2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[3] + od0),
                                _mm512_castsi512_si256(x3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[0] + od1),
                                _mm512_extracti64x4_epi64(x0, 1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[1] + od1),
                                _mm512_extracti64x4_epi64(x1, 1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[2] + od1),
                                _mm512_extracti64x4_epi64(x2, 1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[3] + od1),
                                _mm512_extracti64x4_epi64(x3, 1));
        }
    }
    const __m256i mask_0f_256 = _mm256_set1_epi8(0x0F);
    for (; r < num_rows; ++r) {
        const __m256i z = _mm256_setzero_si256();
        __m256i x0 = z, x1 = z, x2 = z, x3 = z;
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t a0 = cl[s][r];
            const uint32_t a1 = cr[s][r];
            const uint32_t any = a0 | a1;
            if (any == 0u) continue;
            const size_t os = static_cast<size_t>(r) * srcs[s]->row_stride;
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[s]->p[0] + os));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[s]->p[1] + os));
            const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[s]->p[2] + os));
            const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[s]->p[3] + os));
            if ((any >> 8u) == 0u) {
                const uint8_t b0 = static_cast<uint8_t>(a0);
                const uint8_t b1 = static_cast<uint8_t>(a1);
                x0 = _mm256_xor_si256(x0, gf8_mul_lane2_ymm(y0, tbl, b0, b1, mask_0f_256));
                x1 = _mm256_xor_si256(x1, gf8_mul_lane2_ymm(y1, tbl, b0, b1, mask_0f_256));
                x2 = _mm256_xor_si256(x2, gf8_mul_lane2_ymm(y2, tbl, b0, b1, mask_0f_256));
                x3 = _mm256_xor_si256(x3, gf8_mul_lane2_ymm(y3, tbl, b0, b1, mask_0f_256));
            } else {
                const Tw32Bytes t0 = make_tw32_bytes(a0);
                const Tw32Bytes t1 = make_tw32_bytes(a1);
                const uint8_t* k0 = t0.k;
                const uint8_t* k1 = t1.k;
                AVX512_ASM_BARRIER("+r"(k0), "+r"(k1));
                {
                    const __m256i p0 = gf8_mul_lane2_ymm(y0, tbl, k0[0], k1[0], mask_0f_256);
                    const __m256i p1 = gf8_mul_lane2_ymm(y1, tbl, k0[1], k1[1], mask_0f_256);
                    x0 = ymm_xor3(x0, p0, p1);
                    x2 = ymm_xor3(x2, p0, p1);
                    const __m256i p2 = gf8_mul_lane2_ymm(_mm256_xor_si256(y0, y1), tbl, k0[2],
                                                         k1[2], mask_0f_256);
                    x1 = ymm_xor3(x1, p0, p2);
                    x3 = ymm_xor3(x3, p0, p2);
                }
                AVX512_ASM_BARRIER("+r"(k0), "+r"(k1));
                {
                    const __m256i p0 = gf8_mul_lane2_ymm(y2, tbl, k0[3], k1[3], mask_0f_256);
                    const __m256i p1 = gf8_mul_lane2_ymm(y3, tbl, k0[4], k1[4], mask_0f_256);
                    x0 = ymm_xor3(x0, p0, p1);
                    const __m256i p2 = gf8_mul_lane2_ymm(_mm256_xor_si256(y2, y3), tbl, k0[5],
                                                         k1[5], mask_0f_256);
                    x1 = ymm_xor3(x1, p0, p2);
                }
                AVX512_ASM_BARRIER("+r"(k0), "+r"(k1));
                {
                    const __m256i u0 = _mm256_xor_si256(y0, y2);
                    const __m256i u1 = _mm256_xor_si256(y1, y3);
                    const __m256i p0 = gf8_mul_lane2_ymm(u0, tbl, k0[6], k1[6], mask_0f_256);
                    const __m256i p1 = gf8_mul_lane2_ymm(u1, tbl, k0[7], k1[7], mask_0f_256);
                    x2 = ymm_xor3(x2, p0, p1);
                    const __m256i p2 = gf8_mul_lane2_ymm(_mm256_xor_si256(u0, u1), tbl, k0[8],
                                                         k1[8], mask_0f_256);
                    x3 = ymm_xor3(x3, p0, p2);
                }
            }
        }
        const size_t od = static_cast<size_t>(r) * dst.row_stride;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[0] + od), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[1] + od), x1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[2] + od), x2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[3] + od), x3);
    }
}

CHEETAH_NOINLINE void ev_mac4_row_gf32(const PlaneSlab& dst,
                                           const ConstPlaneSlab* const srcs,
                                           uint32_t r,
                                           size_t off,
                                           uint32_t k0,
                                           uint32_t k1,
                                           uint32_t k2,
                                           uint32_t k3,
                                           size_t nbytes) noexcept {
    alignas(16) EvTw tw[4];
    tw[0] = EvField<4u>::make(k0);
    tw[1] = EvField<4u>::make(k1);
    tw[2] = EvField<4u>::make(k2);
    tw[3] = EvField<4u>::make(k3);
    const size_t od = static_cast<size_t>(r) * dst.row_stride + off;
    uint8_t* const dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
    const uint8_t* in[16];
    for (uint32_t k = 0u; k < 4u; ++k) {
        const size_t ok = static_cast<size_t>(r) * srcs[k].row_stride + off;
        for (uint32_t j = 0u; j < 4u; ++j) in[4u * k + j] = srcs[k].p[j] + ok;
    }
    ev_mac4_slice_gf32(dp, in, tw, nbytes);
}

void avx512_mac4_rows_gf32(PlaneSlab dst,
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
    if (num_rows == 0u || byte_begin >= byte_end || !ev_slab4_valid(dst) || !ev_slab4_valid(s0) ||
        !ev_slab4_valid(s1) || !ev_slab4_valid(s2) || !ev_slab4_valid(s3) || c0 == nullptr ||
        c1 == nullptr || c2 == nullptr || c3 == nullptr) {
        return;
    }
    const ConstPlaneSlab srcs[4] = {s0, s1, s2, s3};
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        ev_mac4_row_gf32(dst, srcs, r, byte_begin, c0[r], c1[r], c2[r], c3[r], nbytes);
    }
}

void avx512_mac4_dual_rows_gf32(PlaneSlab dst,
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
        !ev_slab4_valid(dst) || !ev_slab4_valid(s0) || !ev_slab4_valid(s1) ||
        !ev_slab4_valid(s2) || !ev_slab4_valid(s3) || cL0 == nullptr || cL1 == nullptr ||
        cL2 == nullptr || cL3 == nullptr || cR0 == nullptr || cR1 == nullptr || cR2 == nullptr ||
        cR3 == nullptr) {
        return;
    }
    if (w == 16u && r_off == 16u) {
        avx512_mac4_dual16_rows_gf32(dst, s0, s1, s2, s3, num_rows, cL0, cL1, cL2, cL3, cR0, cR1,
                                     cR2, cR3);
        return;
    }
    const ConstPlaneSlab srcs[4] = {s0, s1, s2, s3};
    for (uint32_t r = 0u; r < num_rows; ++r) {
        ev_mac4_row_gf32(dst, srcs, r, 0u, cL0[r], cL1[r], cL2[r], cL3[r], w);
        ev_mac4_row_gf32(dst, srcs, r, r_off, cR0[r], cR1[r], cR2[r], cR3[r], w);
    }
}

// ============================================================================
// Pure-POD KernelTable Export (Strictly 1 Global Symbol in TU)
// ============================================================================

constexpr KernelTable kAvx512KernelTable{
    IsaLevel::Avx512,
    "AVX512",
    &avx512_xor_buf,
    &avx512_apply_affine_gf8,
    &avx512_scale_gf8,
    &avx512_mul_add_gf8,
    &avx512_scale_gf16,
    &avx512_mul_add_gf16,
    &avx512_scale_gf32,
    &avx512_mul_add_gf32,
    &avx512_bfly_r2_fwd_gf8,
    &avx512_bfly_r2_inv_gf8,
    &avx512_bfly_r2_fwd_gf16,
    &avx512_bfly_r2_inv_gf16,
    &avx512_bfly_r2_fwd_gf32,
    &avx512_bfly_r2_inv_gf32,
    &avx512_matmul_gf8,
    &avx512_matmul_gf16,
    &avx512_matmul_gf32,
    &avx512_fft_gf8,
    &avx512_ifft_gf8,
    &avx512_fft_gf16,
    &avx512_ifft_gf16,
    &avx512_fft_gf32,
    &avx512_ifft_gf32,
    &avx512_ifft_pruned_gf8,
    &avx512_ifft_pruned_gf16,
    &avx512_ifft_pruned_gf32,
    &avx512_fft_subcoset_gf8,
    &avx512_fft_subcoset_gf16,
    &avx512_fft_subcoset_gf32,
    &avx512_fft_targets_gf8,
    &avx512_fft_targets_gf16,
    &avx512_fft_targets_gf32,
    &avx512_ifft_online_step_gf8,
    &avx512_ifft_online_step_gf16,
    &avx512_ifft_online_step_gf32,
    &avx512_deriv_novel_plane,
    &detail::scalar_batch_inv_gf16,
    &detail::scalar_batch_inv_gf32,
    &detail::scalar_lch_fft_1d_gf16,
    &detail::scalar_lch_ifft_1d_gf16,
    &avx512_eval_point_gf8,
    &avx512_eval_point_gf16,
    &avx512_eval_point_gf32,
    &avx512_eval_subcoset_small_gf8,
    &avx512_eval_subcoset_small_gf16,
    &avx512_eval_subcoset_small_gf32,
    &detail::scalar_mul_vec_gf32,
    &avx512_scale_rows_gf32,
    &avx512_mul_add_rows_gf32,
    &avx512_mac4_rows_gf32,
    &avx512_mac4_dual_rows_gf32,
};

static_assert(detail::kernel_table_slots_complete(kAvx512KernelTable),
              "AVX512 KernelTable must bind all 51 slots");
static_assert(detail::kernel_table_ext_scalar_slot_count(kAvx512KernelTable) <= 5u,
              "kAvx512KernelTable scalar-slot ratchet exceeded (max 5 direct scalar slots)");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx512() noexcept {
    return kAvx512KernelTable;
}

}  // namespace detail

}  // namespace serval

#endif  // (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
