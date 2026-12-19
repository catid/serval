// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure AVX2 (vpshufb split-nibble LUT, NO GFNI, NO AVX-512/EVEX) compute
// kernels for cheetah-rateless.
//
// Compiled strictly with: -mavx2 -mssse3 -mpclmul -mno-gfni -mno-avx512*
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
#if defined(__GFNI__) || defined(__AVX512F__)
# error "src/internal/kernels/kernels_avx2.cpp forbids GFNI and AVX-512 instructions"
#endif

#include "kernels/kernels.hpp"
#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER)
# include <intrin.h>
#endif
#include <immintrin.h>

namespace serval {

namespace {

// ============================================================================
// 0. Strictly Private Tables, Barriers & Scalar Helpers (Zero COMDAT!)
// ============================================================================

#if defined(_MSC_VER)
# define AVX2_PIN_PTR(p) ((void)0)
# define AVX2_PIN_YMM(v) ((void)0)
# define AVX2_HOT_INLINE CHEETAH_FORCE_INLINE
#else
# define AVX2_PIN_PTR(p) asm volatile("" : "+r"(p))
# define AVX2_PIN_YMM(v) asm volatile("" : "+x"(v))
# if defined(__OPTIMIZE__)
#  define AVX2_HOT_INLINE CHEETAH_FORCE_INLINE
# else
#  define AVX2_HOT_INLINE inline
# endif
#endif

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

inline constexpr uint32_t kMaxFftDim32 = 24u;
static_assert(kMaxDomainSize == (uint32_t{1u} << kMaxFftDim32));

struct LocalTowerTables {
    uint8_t omega8[256];
    uint32_t basis[kMaxTowerDim];
    uint32_t s_basis[kMaxTowerDim][kMaxTowerDim];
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
        if constexpr (kMaxTowerDim >= 32u) {
            t.basis[24u + j] = static_cast<uint32_t>(kLocalCantor8[j]) << 24u;
        }
    }
    for (uint32_t k = 0u; k < kMaxTowerDim; ++k) {
        t.s_basis[0][k] = t.basis[k];
    }
    for (uint32_t j = 0u; j + 1u < kMaxTowerDim; ++j) {
        for (uint32_t k = 0u; k < kMaxTowerDim; ++k) {
            const uint32_t sv = t.s_basis[j][k];
            t.s_basis[j + 1u][k] = local_gf32_sq_slow(sv) ^ sv;
        }
    }
    return t;
}

static constexpr NibbleTable256 kNibbleTbl = make_local_nibble_table();
static constexpr LocalTowerTables kLocalTower = make_local_tower_tables();

// Compile-time proof of exact bit-for-bit equality with cheetah/tower.hpp
constexpr bool verify_local_tables_match_tower() noexcept {
    for (uint32_t i = 0u; i < 256u; ++i) {
        if (kLocalTower.omega8[i] != kOmega8Tables.fwd[i]) return false;
    }
    constexpr uint32_t kSBasisDim =
        static_cast<uint32_t>(sizeof(kTowerLchTables.s_basis) / sizeof(kTowerLchTables.s_basis[0]));
    for (uint32_t j = 0u; j < kMaxTowerDim; ++j) {
        if (kLocalTower.basis[j] != kTowerBasis[j]) return false;
        if (j < kSBasisDim) {
            for (uint32_t k = 0u; k < kSBasisDim; ++k) {
                if (kLocalTower.s_basis[j][k] != kTowerLchTables.s_basis[j][k]) return false;
            }
        }
    }
    return true;
}
static_assert(verify_local_tables_match_tower(),
              "Private AVX2 tower tables diverged from tower.hpp");

CHEETAH_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE uint32_t ctz32_local(uint32_t x) noexcept {
    if (x == 0u) return 32u;
#if defined(_MSC_VER)
    unsigned long idx = 0u;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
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
                                          uint32_t out_deltas[kMaxFftDim32]) noexcept {
    uint32_t acc = 0u;
    for (uint32_t k = 0u; k < kMaxFftDim32; ++k) {
        const uint32_t col = shift_bit + k;
        if (col < kMaxFftDim32) {
            acc ^= kLocalTower.s_basis[st][col];
        }
        out_deltas[k] = acc;
    }
}

CHEETAH_FORCE_INLINE uint32_t lch_tw_32(uint32_t st,
                                        uint32_t shift_elem,
                                        uint32_t local_blk) noexcept {
    if (st >= kMaxFftDim32) return 0u;
    uint32_t acc = eval_s_32(st, shift_elem);
    uint32_t bits = (local_blk & (kMaxDomainSize - 1u)) >> (st + 1u);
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

CHEETAH_FORCE_INLINE Tier stage_tier_32(uint32_t st, uint32_t shift_elem, uint32_t dim) noexcept {
    if (st >= kMaxFftDim32) return Tier::Tier32;
    uint32_t mask_or = eval_s_32(st, shift_elem);
    const uint32_t lim = (dim < kMaxFftDim32) ? dim : kMaxFftDim32;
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

CHEETAH_FORCE_INLINE PlaneSlab slab_off(const PlaneSlab& s, size_t row_idx) noexcept {
    const size_t d = row_idx * s.row_stride;
    return PlaneSlab{{
                         s.p[0] ? s.p[0] + d : nullptr,
                         s.p[1] ? s.p[1] + d : nullptr,
                         s.p[2] ? s.p[2] + d : nullptr,
                         s.p[3] ? s.p[3] + d : nullptr,
                     },
                     s.row_stride};
}

CHEETAH_FORCE_INLINE ConstPlaneSlab as_cslab(const PlaneSlab& s) noexcept {
    return ConstPlaneSlab{{s.p[0], s.p[1], s.p[2], s.p[3]}, s.row_stride};
}

CHEETAH_FORCE_INLINE size_t choose_slab_bytes(uint32_t num_rows, uint32_t num_planes) noexcept {
    constexpr size_t kL2Target = 768u * 1024u;
    const size_t denom = static_cast<size_t>(num_rows) * static_cast<size_t>(num_planes);
    if (denom == 0u) return 512u;
    size_t sb = (kL2Target / denom) & ~size_t{63u};
    // Pure-AVX2 vpshufb butterflies broadcast LUTs per CHEETAH_NOINLINE call (32B/iter);
    // 256B (8 YMM iters/call) empirically beats 64B by +24..32% across 4K/64K GF16 & GF32.
    if (sb < 256u) sb = 256u;
    if (sb > 4096u) sb = 4096u;
    return sb;
}

CHEETAH_FORCE_INLINE __m256i bcast_16b_aligned(const uint8_t* ptr) noexcept {
    return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(ptr)));
}

CHEETAH_FORCE_INLINE __m128i load_16b_aligned(const uint8_t* ptr) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(ptr));
}

CHEETAH_FORCE_INLINE __m128i gf8_mul_vec128(__m128i x,
                                            __m128i lo_tbl,
                                            __m128i hi_tbl,
                                            __m128i mask_0f) noexcept {
    const __m128i lo_n = _mm_and_si128(x, mask_0f);
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo_n), _mm_shuffle_epi8(hi_tbl, hi_n));
}

CHEETAH_FORCE_INLINE __m128i gf8_mul_xor_vec128(__m128i acc,
                                                __m128i x,
                                                __m128i lo_tbl,
                                                __m128i hi_tbl,
                                                __m128i mask_0f) noexcept {
    const __m128i lo_n = _mm_and_si128(x, mask_0f);
    acc = _mm_xor_si128(acc, _mm_shuffle_epi8(lo_tbl, lo_n));
    const __m128i hi_n = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(acc, _mm_shuffle_epi8(hi_tbl, hi_n));
}

CHEETAH_FORCE_INLINE void gf8_mac1_1tbl128(__m128i& a0,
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

CHEETAH_FORCE_INLINE void gf8_mac2_1tbl128(__m128i& a0,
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

CHEETAH_FORCE_INLINE void gf8_mac4_1tbl128(__m128i& a0,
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

CHEETAH_FORCE_INLINE __m256i gf8_mul_vec(__m256i x,
                                         __m256i lo_tbl,
                                         __m256i hi_tbl,
                                         __m256i mask_0f) noexcept {
    const __m256i lo_n = _mm256_and_si256(x, mask_0f);
    const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo_n),
                            _mm256_shuffle_epi8(hi_tbl, hi_n));
}

// 1-temp multiply-XOR: only 1 temporary YMM live at a time!
CHEETAH_FORCE_INLINE __m256i gf8_mul_xor_vec(__m256i acc,
                                             __m256i x,
                                             __m256i lo_tbl,
                                             __m256i hi_tbl,
                                             __m256i mask_0f) noexcept {
    const __m256i lo_n = _mm256_and_si256(x, mask_0f);
    acc = _mm256_xor_si256(acc, _mm256_shuffle_epi8(lo_tbl, lo_n));
    const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(acc, _mm256_shuffle_epi8(hi_tbl, hi_n));
}

// Ultra-low-pressure 1-table-at-a-time nibble MAC helpers (only 2 scratch YMMs total:
// 1 table register + 1 nibble/shuffle temp -> <= 11 YMMs live even with 8 data YMMs!).
CHEETAH_FORCE_INLINE void gf8_mac1_1tbl(__m256i& a0,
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

CHEETAH_FORCE_INLINE void gf8_mac2_1tbl(__m256i& a0,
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

CHEETAH_FORCE_INLINE void gf8_mac4_1tbl(__m256i& a0,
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

CHEETAH_NOINLINE void avx2_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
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

CHEETAH_NOINLINE void avx2_xor3_buf(uint8_t* dst,
                                    const uint8_t* a,
                                    const uint8_t* b,
                                    size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64u));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96u));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64u));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(a0, b0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(a1, b1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_xor_si256(a2, b2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_xor_si256(a3, b3));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(a0, b0));
    }
    if (nbytes - i >= 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(a0, b0));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

CHEETAH_NOINLINE void avx2_apply_affine_gf8(uint8_t* dst,
                                            const uint8_t* src,
                                            uint64_t mat,
                                            size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (mat == 0ull) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (mat == kLocalAffineId) {
        if (dst != src) std::memcpy(dst, src, nbytes);
        return;
    }
    alignas(16) uint8_t lo[16];
    alignas(16) uint8_t hi[16];
    for (uint32_t n = 0u; n < 16u; ++n) {
        lo[n] = affine_eval_byte(static_cast<uint8_t>(n), mat);
        hi[n] = affine_eval_byte(static_cast<uint8_t>(n << 4u), mat);
    }
    const __m256i lo_tbl = bcast_16b_aligned(lo);
    const __m256i hi_tbl = bcast_16b_aligned(hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    if (nbytes - i >= 16u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         gf8_mul_vec128(v0, _mm256_castsi256_si128(lo_tbl),
                                        _mm256_castsi256_si128(hi_tbl),
                                        _mm256_castsi256_si128(mask_0f)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(lo[x & 0x0Fu] ^ hi[x >> 4u]);
    }
}

CHEETAH_NOINLINE void avx2_scale_gf8(uint8_t* dst,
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

CHEETAH_NOINLINE void avx2_mul_add_gf8(uint8_t* dst,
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

CHEETAH_NOINLINE_NOVEC void scale_gf16_tail(uint8_t* d0,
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

CHEETAH_NOINLINE void avx2_scale_gf16_general(uint8_t* d0,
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

CHEETAH_NOINLINE_NOVEC void mul_add_gf16_tail(uint8_t* d0,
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

CHEETAH_NOINLINE void avx2_mul_add_gf16_general(uint8_t* d0,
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
CHEETAH_FORCE_INLINE void gf32_mac_lo_m0_m1(__m256i& a0,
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

CHEETAH_FORCE_INLINE void gf32_mac_hi_m2(__m256i& a2,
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

CHEETAH_FORCE_INLINE void gf32_mac_lo_m0_m1_128(__m128i& a0,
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

CHEETAH_FORCE_INLINE void gf32_mac_hi_m2_128(__m128i& a2,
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

CHEETAH_NOINLINE_NOVEC void scale_gf32_tail_slab(const PlaneSlab& d,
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

CHEETAH_NOINLINE_NOVEC void mul_add_gf32_tail_slab(const PlaneSlab& d,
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

CHEETAH_NOINLINE void avx2_scale_gf32_general_slab(const PlaneSlab& d,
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

CHEETAH_NOINLINE void avx2_mul_add_gf32_general_slab(const PlaneSlab& d,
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
// 2. Standalone Radix-2 LCH Butterflies & Out-of-Place / Pruned Helpers
// ============================================================================

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_gf8(uint8_t* CHEETAH_RESTRICT x,
                                           uint8_t* CHEETAH_RESTRICT y,
                                           uint8_t w,
                                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        avx2_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32u),
                                _mm256_xor_si256(a1, b1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32u), a1);
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), a0);
        }
        if (nbytes - i >= 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), a0);
            i += 16u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            x[i] = static_cast<uint8_t>(a ^ y[i]);
            y[i] = a;
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i lo_tbl = bcast_16b_aligned(np.lo);
        const __m256i hi_tbl = bcast_16b_aligned(np.hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32u));
            const __m256i nx0 = _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            const __m256i nx1 = _mm256_xor_si256(a1, gf8_mul_vec(b1, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(nx0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32u), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32u),
                                _mm256_xor_si256(nx1, b1));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i nx0 = _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(nx0, b0));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo_tbl = load_16b_aligned(np.lo);
        const __m128i hi_tbl = load_16b_aligned(np.hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
        const __m128i nx0 = _mm_xor_si128(a0, gf8_mul_vec128(b0, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(nx0, b0));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t a = x[i];
        const uint8_t b = y[i];
        const uint8_t nx = static_cast<uint8_t>(a ^ np.lo[b & 0x0Fu] ^ np.hi[b >> 4u]);
        x[i] = nx;
        y[i] = static_cast<uint8_t>(nx ^ b);
    }
}

CHEETAH_NOINLINE void avx2_bfly_r2_inv_gf8(uint8_t* CHEETAH_RESTRICT x,
                                           uint8_t* CHEETAH_RESTRICT y,
                                           uint8_t w,
                                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        avx2_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), b0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32u), b1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32u),
                                _mm256_xor_si256(a1, b1));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), b0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(a0, b0));
        }
        if (nbytes - i >= 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i), b0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), _mm_xor_si128(a0, b0));
            i += 16u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            x[i] = b;
            y[i] = static_cast<uint8_t>(a ^ b);
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i lo_tbl = bcast_16b_aligned(np.lo);
        const __m256i hi_tbl = bcast_16b_aligned(np.hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i + 32u));
            const __m256i ny0 = _mm256_xor_si256(a0, b0);
            const __m256i ny1 = _mm256_xor_si256(a1, b1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i),
                                _mm256_xor_si256(a0, gf8_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32u), ny1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32u),
                                _mm256_xor_si256(a1, gf8_mul_vec(ny1, lo_tbl, hi_tbl, mask_0f)));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
            const __m256i ny0 = _mm256_xor_si256(a0, b0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), ny0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i),
                                _mm256_xor_si256(a0, gf8_mul_vec(ny0, lo_tbl, hi_tbl, mask_0f)));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo_tbl = load_16b_aligned(np.lo);
        const __m128i hi_tbl = load_16b_aligned(np.hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i));
        const __m128i ny0 = _mm_xor_si128(a0, b0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), ny0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i),
                         _mm_xor_si128(a0, gf8_mul_vec128(ny0, lo_tbl, hi_tbl, mask_0f)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t a = x[i];
        const uint8_t ny = static_cast<uint8_t>(a ^ y[i]);
        y[i] = ny;
        x[i] = static_cast<uint8_t>(a ^ np.lo[ny & 0x0Fu] ^ np.hi[ny >> 4u]);
    }
}

CHEETAH_NOINLINE void avx2_r2_lo_only_oop_gf8(uint8_t* dst,
                                              const uint8_t* lo,
                                              const uint8_t* hi,
                                              uint8_t w,
                                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        if (dst != lo) std::memcpy(dst, lo, nbytes);
        return;
    }
    if (w == 1u) {
        if (dst == lo) avx2_xor_buf(dst, hi, nbytes);
        else avx2_xor3_buf(dst, lo, hi, nbytes);
        return;
    }
    if (dst == lo) {
        avx2_mul_add_gf8(dst, hi, w, nbytes);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m256i lo_tbl = bcast_16b_aligned(np.lo);
    const __m256i hi_tbl = bcast_16b_aligned(np.hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i + 32u));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i + 32u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
                            _mm256_xor_si256(a1, gf8_mul_vec(b1, lo_tbl, hi_tbl, mask_0f)));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + i));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f)));
    }
    if (nbytes - i >= 16u) {
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_xor_si128(a0, gf8_mul_vec128(b0, _mm256_castsi256_si128(lo_tbl),
                                                          _mm256_castsi256_si128(hi_tbl),
                                                          _mm256_castsi256_si128(mask_0f))));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t b = hi[i];
        dst[i] = static_cast<uint8_t>(lo[i] ^ np.lo[b & 0x0Fu] ^ np.hi[b >> 4u]);
    }
}

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_oop_gf8(uint8_t* dx,
                                               uint8_t* dy,
                                               const uint8_t* sx,
                                               const uint8_t* sy,
                                               uint8_t w,
                                               size_t nbytes) noexcept {
    if (dx == sx && dy == sy) {
        avx2_bfly_r2_fwd_gf8(dx, dy, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
    if (w == 0u) {
        size_t i = 0u;
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i + 32u), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u),
                                _mm256_xor_si256(a1, b1));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(a0, b0));
        }
        if (nbytes - i >= 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i), a0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i), _mm_xor_si128(a0, b0));
            i += 16u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = sx[i];
            const uint8_t b = sy[i];
            dx[i] = a;
            dy[i] = static_cast<uint8_t>(a ^ b);
        }
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i + 32u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i + 32u),
                                _mm256_xor_si256(a1, b1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u), a1);
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), a0);
        }
        if (nbytes - i >= 16u) {
            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i));
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i), _mm_xor_si128(a0, b0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i), a0);
            i += 16u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = sx[i];
            dx[i] = static_cast<uint8_t>(a ^ sy[i]);
            dy[i] = a;
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i lo_tbl = bcast_16b_aligned(np.lo);
        const __m256i hi_tbl = bcast_16b_aligned(np.hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i + 32u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i + 32u));
            const __m256i nx0 = _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            const __m256i nx1 = _mm256_xor_si256(a1, gf8_mul_vec(b1, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(nx0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i + 32u), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u),
                                _mm256_xor_si256(nx1, b1));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
            const __m256i nx0 = _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(nx0, b0));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo_tbl = load_16b_aligned(np.lo);
        const __m128i hi_tbl = load_16b_aligned(np.hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx + i));
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy + i));
        const __m128i nx0 = _mm_xor_si128(a0, gf8_mul_vec128(b0, lo_tbl, hi_tbl, mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy + i), _mm_xor_si128(nx0, b0));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t a = sx[i];
        const uint8_t b = sy[i];
        const uint8_t nx = static_cast<uint8_t>(a ^ np.lo[b & 0x0Fu] ^ np.hi[b >> 4u]);
        dx[i] = nx;
        dy[i] = static_cast<uint8_t>(nx ^ b);
    }
}

CHEETAH_NOINLINE void avx2_r2_inv_zero_hi_gf8(uint8_t* CHEETAH_RESTRICT x,
                                              uint8_t* CHEETAH_RESTRICT y,
                                              uint8_t w,
                                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const uint8_t c = static_cast<uint8_t>(w ^ 1u);
    if (c == 1u) {
        if (y != x) std::memcpy(y, x, nbytes);
        return;
    }
    if (c == 0u) {
        if (y != x) std::memcpy(y, x, nbytes);
        std::memset(x, 0, nbytes);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[c];
    const __m256i lo_tbl = bcast_16b_aligned(np.lo);
    const __m256i hi_tbl = bcast_16b_aligned(np.hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32u), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i),
                            gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i + 32u),
                            gf8_mul_vec(v1, lo_tbl, hi_tbl, mask_0f));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i),
                            gf8_mul_vec(v0, lo_tbl, hi_tbl, mask_0f));
    }
    if (nbytes - i >= 16u) {
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + i), v0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + i),
                         gf8_mul_vec128(v0, _mm256_castsi256_si128(lo_tbl),
                                        _mm256_castsi256_si128(hi_tbl),
                                        _mm256_castsi256_si128(mask_0f)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t v = x[i];
        y[i] = v;
        x[i] = static_cast<uint8_t>(np.lo[v & 0x0Fu] ^ np.hi[v >> 4u]);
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

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_gf16_general(uint8_t* CHEETAH_RESTRICT x0,
                                                    uint8_t* CHEETAH_RESTRICT x1,
                                                    uint8_t* CHEETAH_RESTRICT y0,
                                                    uint8_t* CHEETAH_RESTRICT y1,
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
            const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + i));
            const __m256i lo_a = _mm256_and_si256(vy0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(vy0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + i));
            const __m256i lo_b = _mm256_and_si256(vy1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(vy1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
            const __m256i nx0 = _mm256_xor_si256(vx0, _mm256_xor_si256(p0, p1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x0 + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y0 + i), _mm256_xor_si256(nx0, vy0));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
            const __m256i nx1 = _mm256_xor_si256(vx1, _mm256_xor_si256(p0, p2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x1 + i), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y1 + i), _mm256_xor_si256(nx1, vy1));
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
        i += 16u;
    }
    if (i < nbytes) {
        bfly_r2_fwd_gf16_tail(x0, x1, y0, y1, tw, i, nbytes);
    }
}

CHEETAH_NOINLINE void avx2_bfly_r2_inv_gf16_general(uint8_t* CHEETAH_RESTRICT x0,
                                                    uint8_t* CHEETAH_RESTRICT x1,
                                                    uint8_t* CHEETAH_RESTRICT y0,
                                                    uint8_t* CHEETAH_RESTRICT y1,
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
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
            const __m256i ny0 =
                _mm256_xor_si256(vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0 + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y0 + i), ny0);
            const __m256i lo_a = _mm256_and_si256(ny0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(ny0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
            const __m256i ny1 =
                _mm256_xor_si256(vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1 + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y1 + i), ny1);
            const __m256i lo_b = _mm256_and_si256(ny1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(ny1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x0 + i),
                                _mm256_xor_si256(vx0, _mm256_xor_si256(p0, p1)));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x1 + i),
                                _mm256_xor_si256(vx1, _mm256_xor_si256(p0, p2)));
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
        i += 16u;
    }
    if (i < nbytes) {
        bfly_r2_inv_gf16_tail(x0, x1, y0, y1, tw, i, nbytes);
    }
}

void avx2_bfly_r2_fwd_gf16(uint8_t* x0,
                           uint8_t* x1,
                           uint8_t* y0,
                           uint8_t* y1,
                           uint16_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx2_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        avx2_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        return;
    }
    avx2_bfly_r2_fwd_gf16_general(x0, x1, y0, y1, make_local_tw16(w), nbytes);
}

void avx2_bfly_r2_inv_gf16(uint8_t* x0,
                           uint8_t* x1,
                           uint8_t* y0,
                           uint8_t* y1,
                           uint16_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx2_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        avx2_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        return;
    }
    avx2_bfly_r2_inv_gf16_general(x0, x1, y0, y1, make_local_tw16(w), nbytes);
}

CHEETAH_NOINLINE void avx2_r2_lo_only_oop_gf16(uint8_t* d0,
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
        avx2_r2_lo_only_oop_gf8(d0, lo0, hi0, w8, nbytes);
        avx2_r2_lo_only_oop_gf8(d1, lo1, hi1, w8, nbytes);
        return;
    }
    if (d0 == lo0 && d1 == lo1) {
        avx2_mul_add_gf16(d0, d1, hi0, hi1, w, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(w);
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i tbl_lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i tbl_hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i tbl_lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i tbl_hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i tbl_lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i tbl_hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi0 + i));
            const __m256i lo_a = _mm256_and_si256(b0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(b0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(tbl_lo0, lo_a),
                                                _mm256_shuffle_epi8(tbl_hi0, hi_a));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi1 + i));
            const __m256i lo_b = _mm256_and_si256(b1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(tbl_lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(b1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(tbl_hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo0 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i),
                                _mm256_xor_si256(a0, _mm256_xor_si256(p0, p1)));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(tbl_lo2, lo_s),
                                                _mm256_shuffle_epi8(tbl_hi2, hi_s));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo1 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i),
                                _mm256_xor_si256(a1, _mm256_xor_si256(p0, p2)));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i tbl_lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i tbl_hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i tbl_lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i tbl_hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i tbl_lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i tbl_hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi0 + i));
        const __m128i lo_a = _mm_and_si128(b0, m0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(b0, 4), m0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo0, lo_a),
                                         _mm_shuffle_epi8(tbl_hi0, hi_a));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi1 + i));
        const __m128i lo_b = _mm_and_si128(b1, m0f);
        const __m128i p1_lo = _mm_shuffle_epi8(tbl_lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(b1, 4), m0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(tbl_hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo0 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + i), _mm_xor_si128(a0, _mm_xor_si128(p0, p1)));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(tbl_lo2, lo_s),
                                         _mm_shuffle_epi8(tbl_hi2, hi_s));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lo1 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + i), _mm_xor_si128(a1, _mm_xor_si128(p0, p2)));
        i += 16u;
    }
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

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_oop_gf16(uint8_t* dx0,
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
        avx2_bfly_r2_fwd_gf16(dx0, dx1, dy0, dy1, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx2_bfly_r2_fwd_oop_gf8(dx0, dy0, sx0, sy0, w8, nbytes);
        avx2_bfly_r2_fwd_oop_gf8(dx1, dy1, sx1, sy1, w8, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(w);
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
            const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy0 + i));
            const __m256i lo_a = _mm256_and_si256(vy0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(vy0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy1 + i));
            const __m256i lo_b = _mm256_and_si256(vy1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(vy1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx0 + i));
            const __m256i nx0 = _mm256_xor_si256(vx0, _mm256_xor_si256(p0, p1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx0 + i), nx0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy0 + i), _mm256_xor_si256(nx0, vy0));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx1 + i));
            const __m256i nx1 = _mm256_xor_si256(vx1, _mm256_xor_si256(p0, p2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx1 + i), nx1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy1 + i), _mm256_xor_si256(nx1, vy1));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i vy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy0 + i));
        const __m128i lo_a = _mm_and_si128(vy0, m0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(vy0, 4), m0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                         _mm_shuffle_epi8(hi0, hi_a));
        const __m128i vy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy1 + i));
        const __m128i lo_b = _mm_and_si128(vy1, m0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(vy1, 4), m0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx0 + i));
        const __m128i nx0 = _mm_xor_si128(vx0, _mm_xor_si128(p0, p1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx0 + i), nx0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy0 + i), _mm_xor_si128(nx0, vy0));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                         _mm_shuffle_epi8(hi2, hi_s));
        const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx1 + i));
        const __m128i nx1 = _mm_xor_si128(vx1, _mm_xor_si128(p0, p2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx1 + i), nx1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy1 + i), _mm_xor_si128(nx1, vy1));
        i += 16u;
    }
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

CHEETAH_NOINLINE void avx2_r2_inv_zero_hi_gf16(uint8_t* CHEETAH_RESTRICT x0,
                                               uint8_t* CHEETAH_RESTRICT x1,
                                               uint8_t* CHEETAH_RESTRICT y0,
                                               uint8_t* CHEETAH_RESTRICT y1,
                                               uint16_t w,
                                               size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const uint16_t c = static_cast<uint16_t>(w ^ 1u);
    if ((c >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        avx2_r2_inv_zero_hi_gf8(x0, y0, w8, nbytes);
        avx2_r2_inv_zero_hi_gf8(x1, y1, w8, nbytes);
        return;
    }
    const LocalTw16 tw = make_local_tw16(c);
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
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(y1 + i), a1);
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
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x0 + i), _mm256_xor_si256(p0, p1));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x1 + i), _mm256_xor_si256(p0, p2));
        }
    }
    if (nbytes - i >= 16u) {
        const NibblePair* tbl_x = kNibbleTbl.entry;
        AVX2_PIN_PTR(tbl_x);
        const __m128i lo0 = load_16b_aligned(tbl_x[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(tbl_x[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(tbl_x[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(tbl_x[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(tbl_x[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(tbl_x[tw.k2].hi);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0 + i));
        const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1 + i), a1);
        const __m128i lo_a = _mm_and_si128(a0, m0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(a0, 4), m0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                         _mm_shuffle_epi8(hi0, hi_a));
        const __m128i lo_b = _mm_and_si128(a1, m0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(a1, 4), m0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0 + i), _mm_xor_si128(p0, p1));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                         _mm_shuffle_epi8(hi2, hi_s));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1 + i), _mm_xor_si128(p0, p2));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t a0 = x0[i];
        const uint8_t a1 = x1[i];
        y0[i] = a0;
        y1[i] = a1;
        const uint8_t p0 = gf8_mul_lut(tw.k0, a0);
        const uint8_t p1 = gf8_mul_lut(tw.k1, a1);
        const uint8_t p2 = gf8_mul_lut(tw.k2, static_cast<uint8_t>(a0 ^ a1));
        x0[i] = static_cast<uint8_t>(p0 ^ p1);
        x1[i] = static_cast<uint8_t>(p0 ^ p2);
    }
}

// --- GF(2^32) Radix-2 Butterflies (Interleaved Stores + 1-Table MAC -> 0 YMM Spills!) ---

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_gf32_general_slab(const PlaneSlab& x,
                                                         size_t ox,
                                                         const PlaneSlab& y,
                                                         size_t oy,
                                                         const LocalTw32* tw,
                                                         uint32_t w,
                                                         size_t nbytes) noexcept {
    uint8_t* x0p = x.p[0] + ox;
    uint8_t* x1p = x.p[1] + ox;
    uint8_t* x2p = x.p[2] + ox;
    uint8_t* x3p = x.p[3] + ox;
    uint8_t* y0p = y.p[0] + oy;
    uint8_t* y1p = y.p[1] + oy;
    uint8_t* y2p = y.p[2] + oy;
    uint8_t* y3p = y.p[3] + oy;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0p + i));
        __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1p + i));
        __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y2p + i));
        __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y3p + i));
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0p + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1p + i));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2p + i));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3p + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, y0, y1, y2, y3, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x0p + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y0p + i), _mm256_xor_si256(a0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x1p + i), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y1p + i), _mm256_xor_si256(a1, y1));
        y0 = _mm256_xor_si256(y0, y2);
        y1 = _mm256_xor_si256(y1, y3);
        gf32_mac_hi_m2(a2, a3, y0, y1, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x2p + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y2p + i), _mm256_xor_si256(a2, y2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x3p + i), a3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y3p + i), _mm256_xor_si256(a3, y3));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        const __m128i m0f = _mm256_castsi256_si128(mask_0f);
        __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0p + i));
        __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1p + i));
        __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y2p + i));
        __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y3p + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0p + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1p + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x2p + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x3p + i));
        gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, y0, y1, y2, y3, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0p + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0p + i), _mm_xor_si128(a0, y0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1p + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1p + i), _mm_xor_si128(a1, y1));
        y0 = _mm_xor_si128(y0, y2);
        y1 = _mm_xor_si128(y1, y3);
        gf32_mac_hi_m2_128(a2, a3, y0, y1, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x2p + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y2p + i), _mm_xor_si128(a2, y2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x3p + i), a3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y3p + i), _mm_xor_si128(a3, y3));
        i += 16u;
    }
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

CHEETAH_NOINLINE void avx2_bfly_r2_inv_gf32_general_slab(const PlaneSlab& x,
                                                         size_t ox,
                                                         const PlaneSlab& y,
                                                         size_t oy,
                                                         const LocalTw32* tw,
                                                         uint32_t w,
                                                         size_t nbytes) noexcept {
    uint8_t* x0p = x.p[0] + ox;
    uint8_t* x1p = x.p[1] + ox;
    uint8_t* x2p = x.p[2] + ox;
    uint8_t* x3p = x.p[3] + ox;
    uint8_t* y0p = y.p[0] + oy;
    uint8_t* y1p = y.p[1] + oy;
    uint8_t* y2p = y.p[2] + oy;
    uint8_t* y3p = y.p[3] + oy;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0p + i));
        __m256i ny0 =
            _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0p + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y0p + i), ny0);

        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1p + i));
        __m256i ny1 =
            _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1p + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y1p + i), ny1);

        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2p + i));
        __m256i ny2 =
            _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y2p + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y2p + i), ny2);

        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3p + i));
        __m256i ny3 =
            _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y3p + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y3p + i), ny3);

        AVX2_PIN_YMM(ny0);
        AVX2_PIN_YMM(ny1);
        AVX2_PIN_YMM(ny2);
        AVX2_PIN_YMM(ny3);
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, ny0, ny1, ny2, ny3, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x0p + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x1p + i), a1);
        ny0 = _mm256_xor_si256(ny0, ny2);
        ny1 = _mm256_xor_si256(ny1, ny3);
        gf32_mac_hi_m2(a2, a3, ny0, ny1, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x2p + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x3p + i), a3);
    }
    if (nbytes - i >= 16u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        const __m128i m0f = _mm256_castsi256_si128(mask_0f);
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x0p + i));
        __m128i ny0 = _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y0p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y0p + i), ny0);
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x1p + i));
        __m128i ny1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y1p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y1p + i), ny1);
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x2p + i));
        __m128i ny2 = _mm_xor_si128(a2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y2p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y2p + i), ny2);
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x3p + i));
        __m128i ny3 = _mm_xor_si128(a3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(y3p + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y3p + i), ny3);
        AVX2_PIN_YMM(ny0);
        AVX2_PIN_YMM(ny1);
        AVX2_PIN_YMM(ny2);
        AVX2_PIN_YMM(ny3);
        gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, ny0, ny1, ny2, ny3, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x0p + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x1p + i), a1);
        ny0 = _mm_xor_si128(ny0, ny2);
        ny1 = _mm_xor_si128(ny1, ny3);
        gf32_mac_hi_m2_128(a2, a3, ny0, ny1, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x2p + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(x3p + i), a3);
        i += 16u;
    }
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

void avx2_bfly_r2_fwd_gf32_slab(const PlaneSlab& x,
                                size_t ox,
                                const PlaneSlab& y,
                                size_t oy,
                                uint32_t w,
                                size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx2_bfly_r2_fwd_gf8(x.p[q] + ox, y.p[q] + oy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx2_bfly_r2_fwd_gf16(x.p[0] + ox, x.p[1] + ox, y.p[0] + oy, y.p[1] + oy, w16, nbytes);
        avx2_bfly_r2_fwd_gf16(x.p[2] + ox, x.p[3] + ox, y.p[2] + oy, y.p[3] + oy, w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx2_bfly_r2_fwd_gf32_general_slab(x, ox, y, oy, &tw, w, nbytes);
}

void avx2_bfly_r2_inv_gf32_slab(const PlaneSlab& x,
                                size_t ox,
                                const PlaneSlab& y,
                                size_t oy,
                                uint32_t w,
                                size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx2_bfly_r2_inv_gf8(x.p[q] + ox, y.p[q] + oy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx2_bfly_r2_inv_gf16(x.p[0] + ox, x.p[1] + ox, y.p[0] + oy, y.p[1] + oy, w16, nbytes);
        avx2_bfly_r2_inv_gf16(x.p[2] + ox, x.p[3] + ox, y.p[2] + oy, y.p[3] + oy, w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx2_bfly_r2_inv_gf32_general_slab(x, ox, y, oy, &tw, w, nbytes);
}

void avx2_bfly_r2_fwd_gf32(uint8_t* const x[4],
                           uint8_t* const y[4],
                           uint32_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const PlaneSlab xs{{x[0], x[1], x[2], x[3]}, 0u};
    const PlaneSlab ys{{y[0], y[1], y[2], y[3]}, 0u};
    avx2_bfly_r2_fwd_gf32_slab(xs, 0u, ys, 0u, w, nbytes);
}

void avx2_bfly_r2_inv_gf32(uint8_t* const x[4],
                           uint8_t* const y[4],
                           uint32_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const PlaneSlab xs{{x[0], x[1], x[2], x[3]}, 0u};
    const PlaneSlab ys{{y[0], y[1], y[2], y[3]}, 0u};
    avx2_bfly_r2_inv_gf32_slab(xs, 0u, ys, 0u, w, nbytes);
}

CHEETAH_NOINLINE void avx2_r2_lo_only_oop_gf32_general_slab(const PlaneSlab& d,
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
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h0p + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h1p + i));
        __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h2p + i));
        __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h3p + i));
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l0p + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l1p + i));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l2p + i));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l3p + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0p + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1p + i), a1);
        s0 = _mm256_xor_si256(s0, s2);
        s1 = _mm256_xor_si256(s1, s3);
        gf32_mac_hi_m2(a2, a3, s0, s1, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2p + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3p + i), a3);
    }
    if (nbytes - i >= 16u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        const __m128i m0f = _mm256_castsi256_si128(mask_0f);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h0p + i));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h1p + i));
        __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h2p + i));
        __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h3p + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l0p + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l1p + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l2p + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(l3p + i));
        gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, s0, s1, s2, s3, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0p + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1p + i), a1);
        s0 = _mm_xor_si128(s0, s2);
        s1 = _mm_xor_si128(s1, s3);
        gf32_mac_hi_m2_128(a2, a3, s0, s1, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2p + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3p + i), a3);
        i += 16u;
    }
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

void avx2_r2_lo_only_oop_gf32_slab(const PlaneSlab& d,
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
            avx2_r2_lo_only_oop_gf8(d.p[q] + od, src.p[q] + olo, src.p[q] + ohi, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx2_r2_lo_only_oop_gf16(d.p[0] + od, d.p[1] + od, src.p[0] + olo, src.p[1] + olo,
                                 src.p[0] + ohi, src.p[1] + ohi, w16, nbytes);
        avx2_r2_lo_only_oop_gf16(d.p[2] + od, d.p[3] + od, src.p[2] + olo, src.p[3] + olo,
                                 src.p[2] + ohi, src.p[3] + ohi, w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx2_r2_lo_only_oop_gf32_general_slab(d, od, src, olo, ohi, &tw, w, nbytes);
}

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_oop_gf32_general_slab(const PlaneSlab& dst_x,
                                                             size_t odx,
                                                             const PlaneSlab& dst_y,
                                                             size_t ody,
                                                             const ConstPlaneSlab& src,
                                                             size_t osx,
                                                             size_t osy,
                                                             const LocalTw32* tw,
                                                             uint32_t w,
                                                             size_t nbytes) noexcept {
    uint8_t* dx0 = dst_x.p[0] + odx;
    uint8_t* dx1 = dst_x.p[1] + odx;
    uint8_t* dx2 = dst_x.p[2] + odx;
    uint8_t* dx3 = dst_x.p[3] + odx;
    uint8_t* dy0 = dst_y.p[0] + ody;
    uint8_t* dy1 = dst_y.p[1] + ody;
    uint8_t* dy2 = dst_y.p[2] + ody;
    uint8_t* dy3 = dst_y.p[3] + ody;
    const uint8_t* sx0 = src.p[0] + osx;
    const uint8_t* sx1 = src.p[1] + osx;
    const uint8_t* sx2 = src.p[2] + osx;
    const uint8_t* sx3 = src.p[3] + osx;
    const uint8_t* sy0 = src.p[0] + osy;
    const uint8_t* sy1 = src.p[1] + osy;
    const uint8_t* sy2 = src.p[2] + osy;
    const uint8_t* sy3 = src.p[3] + osy;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy0 + i));
        __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy1 + i));
        __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy2 + i));
        __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy3 + i));
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx0 + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx1 + i));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx2 + i));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx3 + i));
        gf32_mac_lo_m0_m1(a0, a1, a2, a3, y0, y1, y2, y3, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx0 + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy0 + i), _mm256_xor_si256(a0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx1 + i), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy1 + i), _mm256_xor_si256(a1, y1));
        y0 = _mm256_xor_si256(y0, y2);
        y1 = _mm256_xor_si256(y1, y3);
        gf32_mac_hi_m2(a2, a3, y0, y1, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx2 + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy2 + i), _mm256_xor_si256(a2, y2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx3 + i), a3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy3 + i), _mm256_xor_si256(a3, y3));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* twk = tw->k;
        AVX2_PIN_PTR(twk);
        const __m128i m0f = _mm256_castsi256_si128(mask_0f);
        __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy0 + i));
        __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy1 + i));
        __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy2 + i));
        __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sy3 + i));
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sx3 + i));
        gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, y0, y1, y2, y3, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy0 + i), _mm_xor_si128(a0, y0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx1 + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy1 + i), _mm_xor_si128(a1, y1));
        y0 = _mm_xor_si128(y0, y2);
        y1 = _mm_xor_si128(y1, y3);
        gf32_mac_hi_m2_128(a2, a3, y0, y1, twk, tbl_base, m0f);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy2 + i), _mm_xor_si128(a2, y2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dx3 + i), a3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dy3 + i), _mm_xor_si128(a3, y3));
        i += 16u;
    }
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

void avx2_bfly_r2_fwd_oop_gf32_slab(const PlaneSlab& dst_x,
                                    size_t odx,
                                    const PlaneSlab& dst_y,
                                    size_t ody,
                                    const ConstPlaneSlab& src,
                                    size_t osx,
                                    size_t osy,
                                    uint32_t w,
                                    size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (dst_x.p[0] + odx == src.p[0] + osx && dst_x.p[1] + odx == src.p[1] + osx &&
        dst_x.p[2] + odx == src.p[2] + osx && dst_x.p[3] + odx == src.p[3] + osx &&
        dst_y.p[0] + ody == src.p[0] + osy && dst_y.p[1] + ody == src.p[1] + osy &&
        dst_y.p[2] + ody == src.p[2] + osy && dst_y.p[3] + ody == src.p[3] + osy) {
        avx2_bfly_r2_fwd_gf32_slab(dst_x, odx, dst_y, ody, w, nbytes);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            avx2_bfly_r2_fwd_oop_gf8(dst_x.p[q] + odx, dst_y.p[q] + ody, src.p[q] + osx,
                                     src.p[q] + osy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx2_bfly_r2_fwd_oop_gf16(dst_x.p[0] + odx, dst_x.p[1] + odx, dst_y.p[0] + ody,
                                  dst_y.p[1] + ody, src.p[0] + osx, src.p[1] + osx, src.p[0] + osy,
                                  src.p[1] + osy, w16, nbytes);
        avx2_bfly_r2_fwd_oop_gf16(dst_x.p[2] + odx, dst_x.p[3] + odx, dst_y.p[2] + ody,
                                  dst_y.p[3] + ody, src.p[2] + osx, src.p[3] + osx, src.p[2] + osy,
                                  src.p[3] + osy, w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    avx2_bfly_r2_fwd_oop_gf32_general_slab(dst_x, odx, dst_y, ody, src, osx, osy, &tw, w, nbytes);
}

CHEETAH_FORCE_INLINE void avx2_r2_inv_zero_hi_gf32_slab(const PlaneSlab& slab,
                                                        size_t ox,
                                                        size_t oy,
                                                        uint32_t w,
                                                        size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    for (uint32_t q = 0u; q < 4u; ++q) {
        std::memcpy(slab.p[q] + oy, slab.p[q] + ox, nbytes);
    }
    avx2_scale_gf32_slab(slab, ox, as_cslab(slab), ox, w ^ 1u, nbytes);
}

// ============================================================================
// 3. Zero-Spill Fused GF(2^8) Radix-8 / Radix-4 & PhiLCH16 Fused Radix-4
// ============================================================================

// --- GF(2^8) Fused Radix-4 (4 data + 1 mask + 3 LUT pairs + 1 temp <= 12 YMMs) ---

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
CHEETAH_NOINLINE void avx2_gf8_r4_fwd_t(uint8_t* CHEETAH_RESTRICT p0,
                                        uint8_t* CHEETAH_RESTRICT p1,
                                        uint8_t* CHEETAH_RESTRICT p2,
                                        uint8_t* CHEETAH_RESTRICT p3,
                                        size_t nbytes,
                                        uint8_t tw02,
                                        uint8_t tw01,
                                        uint8_t tw23) noexcept {
    size_t i = 0u;
    if (nbytes >= 32u) {
        [[maybe_unused]] const __m256i lo02 =
            Z02 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 =
            Z02 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 =
            Z01 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 =
            Z01 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw01].hi);
        const __m256i lo23 = bcast_16b_aligned(kNibbleTbl.entry[tw23].lo);
        const __m256i hi23 = bcast_16b_aligned(kNibbleTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 32u; i += 32u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
            if constexpr (!Z02) {
                a0 = gf8_mul_xor_vec(a0, a2, lo02, hi02, mask_0f);
                a1 = gf8_mul_xor_vec(a1, a3, lo02, hi02, mask_0f);
            }
            a2 = _mm256_xor_si256(a2, a0);
            a3 = _mm256_xor_si256(a3, a1);
            if constexpr (!Z01) {
                a0 = gf8_mul_xor_vec(a0, a1, lo01, hi01, mask_0f);
            }
            a1 = _mm256_xor_si256(a1, a0);
            a2 = gf8_mul_xor_vec(a2, a3, lo23, hi23, mask_0f);
            a3 = _mm256_xor_si256(a3, a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
        if constexpr (!Z02) {
            const __m128i l02 = load_16b_aligned(kNibbleTbl.entry[tw02].lo);
            const __m128i h02 = load_16b_aligned(kNibbleTbl.entry[tw02].hi);
            a0 = gf8_mul_xor_vec128(a0, a2, l02, h02, mask_0f_128);
            a1 = gf8_mul_xor_vec128(a1, a3, l02, h02, mask_0f_128);
        }
        a2 = _mm_xor_si128(a2, a0);
        a3 = _mm_xor_si128(a3, a1);
        if constexpr (!Z01) {
            a0 = gf8_mul_xor_vec128(a0, a1, load_16b_aligned(kNibbleTbl.entry[tw01].lo),
                                    load_16b_aligned(kNibbleTbl.entry[tw01].hi), mask_0f_128);
        }
        a1 = _mm_xor_si128(a1, a0);
        a2 = gf8_mul_xor_vec128(a2, a3, load_16b_aligned(kNibbleTbl.entry[tw23].lo),
                                load_16b_aligned(kNibbleTbl.entry[tw23].hi), mask_0f_128);
        a3 = _mm_xor_si128(a3, a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
        i += 16u;
    }
    if (i < nbytes) {
        gf8_r4_fwd_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }
}

template <bool Z02, bool Z01>
CHEETAH_NOINLINE void avx2_gf8_r4_inv_t(uint8_t* CHEETAH_RESTRICT p0,
                                        uint8_t* CHEETAH_RESTRICT p1,
                                        uint8_t* CHEETAH_RESTRICT p2,
                                        uint8_t* CHEETAH_RESTRICT p3,
                                        size_t nbytes,
                                        uint8_t tw02,
                                        uint8_t tw01,
                                        uint8_t tw23) noexcept {
    size_t i = 0u;
    if (nbytes >= 32u) {
        [[maybe_unused]] const __m256i lo02 =
            Z02 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw02].lo);
        [[maybe_unused]] const __m256i hi02 =
            Z02 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw02].hi);
        [[maybe_unused]] const __m256i lo01 =
            Z01 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw01].lo);
        [[maybe_unused]] const __m256i hi01 =
            Z01 ? _mm256_setzero_si256() : bcast_16b_aligned(kNibbleTbl.entry[tw01].hi);
        const __m256i lo23 = bcast_16b_aligned(kNibbleTbl.entry[tw23].lo);
        const __m256i hi23 = bcast_16b_aligned(kNibbleTbl.entry[tw23].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; nbytes - i >= 32u; i += 32u) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i));
            a1 = _mm256_xor_si256(a1, a0);
            if constexpr (!Z01) {
                a0 = gf8_mul_xor_vec(a0, a1, lo01, hi01, mask_0f);
            }
            a3 = _mm256_xor_si256(a3, a2);
            a2 = gf8_mul_xor_vec(a2, a3, lo23, hi23, mask_0f);
            a2 = _mm256_xor_si256(a2, a0);
            a3 = _mm256_xor_si256(a3, a1);
            if constexpr (!Z02) {
                a0 = gf8_mul_xor_vec(a0, a2, lo02, hi02, mask_0f);
                a1 = gf8_mul_xor_vec(a1, a3, lo02, hi02, mask_0f);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + i), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + i), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + i), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + i), a3);
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
        __m128i a2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
        __m128i a3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
        a1 = _mm_xor_si128(a1, a0);
        if constexpr (!Z01) {
            a0 = gf8_mul_xor_vec128(a0, a1, load_16b_aligned(kNibbleTbl.entry[tw01].lo),
                                    load_16b_aligned(kNibbleTbl.entry[tw01].hi), mask_0f_128);
        }
        a3 = _mm_xor_si128(a3, a2);
        a2 = gf8_mul_xor_vec128(a2, a3, load_16b_aligned(kNibbleTbl.entry[tw23].lo),
                                load_16b_aligned(kNibbleTbl.entry[tw23].hi), mask_0f_128);
        a2 = _mm_xor_si128(a2, a0);
        a3 = _mm_xor_si128(a3, a1);
        if constexpr (!Z02) {
            const __m128i l02 = load_16b_aligned(kNibbleTbl.entry[tw02].lo);
            const __m128i h02 = load_16b_aligned(kNibbleTbl.entry[tw02].hi);
            a0 = gf8_mul_xor_vec128(a0, a2, l02, h02, mask_0f_128);
            a1 = gf8_mul_xor_vec128(a1, a3, l02, h02, mask_0f_128);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + i), a3);
        i += 16u;
    }
    if (i < nbytes) {
        gf8_r4_inv_tail(p0, p1, p2, p3, i, nbytes, tw02, tw01, tw23);
    }
}

inline void avx2_gf8_r4_fwd_group(uint8_t* base,
                                  size_t row_stride,
                                  uint32_t stride_rows,
                                  size_t row_step,
                                  size_t nbytes,
                                  uint8_t tw02,
                                  uint8_t tw01,
                                  uint8_t tw23) noexcept {
    if (tw02 == 0u) {
        if (tw01 == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_fwd_t<true, true>(p, p + row_step, p + 2u * row_step, p + 3u * row_step,
                                              nbytes, 0u, 0u, tw23);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_fwd_t<true, false>(p, p + row_step, p + 2u * row_step,
                                               p + 3u * row_step, nbytes, 0u, tw01, tw23);
            }
        }
    } else {
        if (tw01 == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_fwd_t<false, true>(p, p + row_step, p + 2u * row_step,
                                               p + 3u * row_step, nbytes, tw02, 0u, tw23);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_fwd_t<false, false>(p, p + row_step, p + 2u * row_step,
                                                p + 3u * row_step, nbytes, tw02, tw01, tw23);
            }
        }
    }
}

inline void avx2_gf8_r4_inv_group(uint8_t* base,
                                  size_t row_stride,
                                  uint32_t stride_rows,
                                  size_t row_step,
                                  size_t nbytes,
                                  uint8_t tw02,
                                  uint8_t tw01,
                                  uint8_t tw23) noexcept {
    if (tw02 == 0u) {
        if (tw01 == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_inv_t<true, true>(p, p + row_step, p + 2u * row_step, p + 3u * row_step,
                                              nbytes, 0u, 0u, tw23);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_inv_t<true, false>(p, p + row_step, p + 2u * row_step,
                                               p + 3u * row_step, nbytes, 0u, tw01, tw23);
            }
        }
    } else {
        if (tw01 == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_inv_t<false, true>(p, p + row_step, p + 2u * row_step,
                                               p + 3u * row_step, nbytes, tw02, 0u, tw23);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                uint8_t* p = base + static_cast<size_t>(j) * row_stride;
                avx2_gf8_r4_inv_t<false, false>(p, p + row_step, p + 2u * row_step,
                                                p + 3u * row_step, nbytes, tw02, tw01, tw23);
            }
        }
    }
}

// --- GF(2^8) Fused Radix-8 (8 data + 1 mask + 1 LUT pair + 1 temp <= 12 YMMs, 0 spills!) ---

CHEETAH_NOINLINE_NOVEC void gf8_r8_fwd_tail(uint8_t* base,
                                            size_t row_step,
                                            const uint8_t* tw7,
                                            size_t i,
                                            size_t nbytes) noexcept {
    uint8_t* p[8];
    for (uint32_t k = 0u; k < 8u; ++k) p[k] = base + static_cast<size_t>(k) * row_step;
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
CHEETAH_NOINLINE void avx2_gf8_r8_fwd_t(uint8_t* CHEETAH_RESTRICT base,
                                        size_t row_step,
                                        const uint8_t* CHEETAH_RESTRICT tw7,
                                        size_t nbytes) noexcept {
    uint8_t* b0 = base;
    uint8_t* b4 = base + 4u * row_step;
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 32u; pos += 32u) {
        const uint8_t* tw = tw7;
        AVX2_PIN_PTR(tw);
        uint8_t* q0 = b0 + pos;
        uint8_t* q4 = b4 + pos;

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step1));
        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step2));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step3));
        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + step1));
        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + step2));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + step3));

        if constexpr (!ZHi) {
            const NibblePair* e0 = &tbl_base[tw[0]];
            AVX2_PIN_PTR(e0);
            const __m256i lo = bcast_16b_aligned(e0->lo);
            const __m256i hi = bcast_16b_aligned(e0->hi);
            d0 = gf8_mul_xor_vec(d0, d4, lo, hi, mask_0f);
            AVX2_PIN_YMM(d0);
            d1 = gf8_mul_xor_vec(d1, d5, lo, hi, mask_0f);
            AVX2_PIN_YMM(d1);
            d2 = gf8_mul_xor_vec(d2, d6, lo, hi, mask_0f);
            AVX2_PIN_YMM(d2);
            d3 = gf8_mul_xor_vec(d3, d7, lo, hi, mask_0f);
            AVX2_PIN_YMM(d3);
        }
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);

        if constexpr (!ZMidLo0) {
            AVX2_PIN_PTR(tw);
            const NibblePair* e1 = &tbl_base[tw[1]];
            AVX2_PIN_PTR(e1);
            const __m256i lo = bcast_16b_aligned(e1->lo);
            const __m256i hi = bcast_16b_aligned(e1->hi);
            d0 = gf8_mul_xor_vec(d0, d2, lo, hi, mask_0f);
            AVX2_PIN_YMM(d0);
            d1 = gf8_mul_xor_vec(d1, d3, lo, hi, mask_0f);
            AVX2_PIN_YMM(d1);
        }
        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);

        if constexpr (!ZMidLo0) {
            AVX2_PIN_PTR(tw);
            const NibblePair* e3 = &tbl_base[tw[3]];
            AVX2_PIN_PTR(e3);
            const __m256i lo = bcast_16b_aligned(e3->lo);
            const __m256i hi = bcast_16b_aligned(e3->hi);
            d0 = gf8_mul_xor_vec(d0, d1, lo, hi, mask_0f);
        }
        d1 = _mm256_xor_si256(d1, d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step1), d1);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e4 = &tbl_base[tw[4]];
            AVX2_PIN_PTR(e4);
            const __m256i lo = bcast_16b_aligned(e4->lo);
            const __m256i hi = bcast_16b_aligned(e4->hi);
            d2 = gf8_mul_xor_vec(d2, d3, lo, hi, mask_0f);
        }
        d3 = _mm256_xor_si256(d3, d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step2), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step3), d3);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e2 = &tbl_base[tw[2]];
            AVX2_PIN_PTR(e2);
            const __m256i lo = bcast_16b_aligned(e2->lo);
            const __m256i hi = bcast_16b_aligned(e2->hi);
            d4 = gf8_mul_xor_vec(d4, d6, lo, hi, mask_0f);
            d5 = gf8_mul_xor_vec(d5, d7, lo, hi, mask_0f);
        }
        d6 = _mm256_xor_si256(d6, d4);
        d7 = _mm256_xor_si256(d7, d5);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e5 = &tbl_base[tw[5]];
            AVX2_PIN_PTR(e5);
            const __m256i lo = bcast_16b_aligned(e5->lo);
            const __m256i hi = bcast_16b_aligned(e5->hi);
            d4 = gf8_mul_xor_vec(d4, d5, lo, hi, mask_0f);
        }
        d5 = _mm256_xor_si256(d5, d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + step1), d5);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e6 = &tbl_base[tw[6]];
            AVX2_PIN_PTR(e6);
            const __m256i lo = bcast_16b_aligned(e6->lo);
            const __m256i hi = bcast_16b_aligned(e6->hi);
            d6 = gf8_mul_xor_vec(d6, d7, lo, hi, mask_0f);
        }
        d7 = _mm256_xor_si256(d7, d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + step2), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + step3), d7);
    }
    if (nbytes - pos >= 16u) {
        const uint8_t* tw = tw7;
        AVX2_PIN_PTR(tw);
        uint8_t* q0 = b0 + pos;
        uint8_t* q4 = b4 + pos;
        const __m128i mask_0f_128 = _mm256_castsi256_si128(mask_0f);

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
            AVX2_PIN_PTR(e0);
            const __m128i lo = load_16b_aligned(e0->lo);
            const __m128i hi = load_16b_aligned(e0->hi);
            d0 = gf8_mul_xor_vec128(d0, d4, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d0);
            d1 = gf8_mul_xor_vec128(d1, d5, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d1);
            d2 = gf8_mul_xor_vec128(d2, d6, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d2);
            d3 = gf8_mul_xor_vec128(d3, d7, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d3);
        }
        d4 = _mm_xor_si128(d4, d0);
        d5 = _mm_xor_si128(d5, d1);
        d6 = _mm_xor_si128(d6, d2);
        d7 = _mm_xor_si128(d7, d3);

        if constexpr (!ZMidLo0) {
            AVX2_PIN_PTR(tw);
            const NibblePair* e1 = &tbl_base[tw[1]];
            AVX2_PIN_PTR(e1);
            const __m128i lo = load_16b_aligned(e1->lo);
            const __m128i hi = load_16b_aligned(e1->hi);
            d0 = gf8_mul_xor_vec128(d0, d2, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d0);
            d1 = gf8_mul_xor_vec128(d1, d3, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d1);
        }
        d2 = _mm_xor_si128(d2, d0);
        d3 = _mm_xor_si128(d3, d1);

        if constexpr (!ZMidLo0) {
            AVX2_PIN_PTR(tw);
            const NibblePair* e3 = &tbl_base[tw[3]];
            AVX2_PIN_PTR(e3);
            const __m128i lo = load_16b_aligned(e3->lo);
            const __m128i hi = load_16b_aligned(e3->hi);
            d0 = gf8_mul_xor_vec128(d0, d1, lo, hi, mask_0f_128);
        }
        d1 = _mm_xor_si128(d1, d0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), d0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), d1);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e4 = &tbl_base[tw[4]];
            AVX2_PIN_PTR(e4);
            const __m128i lo = load_16b_aligned(e4->lo);
            const __m128i hi = load_16b_aligned(e4->hi);
            d2 = gf8_mul_xor_vec128(d2, d3, lo, hi, mask_0f_128);
        }
        d3 = _mm_xor_si128(d3, d2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), d2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), d3);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e2 = &tbl_base[tw[2]];
            AVX2_PIN_PTR(e2);
            const __m128i lo = load_16b_aligned(e2->lo);
            const __m128i hi = load_16b_aligned(e2->hi);
            d4 = gf8_mul_xor_vec128(d4, d6, lo, hi, mask_0f_128);
            d5 = gf8_mul_xor_vec128(d5, d7, lo, hi, mask_0f_128);
        }
        d6 = _mm_xor_si128(d6, d4);
        d7 = _mm_xor_si128(d7, d5);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e5 = &tbl_base[tw[5]];
            AVX2_PIN_PTR(e5);
            const __m128i lo = load_16b_aligned(e5->lo);
            const __m128i hi = load_16b_aligned(e5->hi);
            d4 = gf8_mul_xor_vec128(d4, d5, lo, hi, mask_0f_128);
        }
        d5 = _mm_xor_si128(d5, d4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4), d4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step1), d5);

        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e6 = &tbl_base[tw[6]];
            AVX2_PIN_PTR(e6);
            const __m128i lo = load_16b_aligned(e6->lo);
            const __m128i hi = load_16b_aligned(e6->hi);
            d6 = gf8_mul_xor_vec128(d6, d7, lo, hi, mask_0f_128);
        }
        d7 = _mm_xor_si128(d7, d6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step2), d6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q4 + step3), d7);
        pos += 16u;
    }
    if (pos < nbytes) {
        gf8_r8_fwd_tail(base, row_step, tw7, pos, nbytes);
    }
}

template <bool ZHi, bool ZMidLo0>
CHEETAH_NOINLINE void avx2_gf8_r8_inv_t(uint8_t* CHEETAH_RESTRICT base,
                                        size_t row_step,
                                        const uint8_t* CHEETAH_RESTRICT tw7,
                                        size_t nbytes) noexcept {
    uint8_t* b0 = base;
    uint8_t* b4 = base + 4u * row_step;
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 32u; pos += 32u) {
        const uint8_t* tw = tw7;
        AVX2_PIN_PTR(tw);
        uint8_t* q0 = b0 + pos;
        uint8_t* q4 = b4 + pos;

        __m256i d0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0));
        __m256i d1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step1));
        d1 = _mm256_xor_si256(d1, d0);
        if constexpr (!ZMidLo0) {
            const NibblePair* e3 = &tbl_base[tw[3]];
            AVX2_PIN_PTR(e3);
            const __m256i lo = bcast_16b_aligned(e3->lo);
            const __m256i hi = bcast_16b_aligned(e3->hi);
            d0 = gf8_mul_xor_vec(d0, d1, lo, hi, mask_0f);
        }

        __m256i d2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step2));
        __m256i d3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step3));
        d3 = _mm256_xor_si256(d3, d2);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e4 = &tbl_base[tw[4]];
            AVX2_PIN_PTR(e4);
            const __m256i lo = bcast_16b_aligned(e4->lo);
            const __m256i hi = bcast_16b_aligned(e4->hi);
            d2 = gf8_mul_xor_vec(d2, d3, lo, hi, mask_0f);
        }

        d2 = _mm256_xor_si256(d2, d0);
        d3 = _mm256_xor_si256(d3, d1);
        if constexpr (!ZMidLo0) {
            AVX2_PIN_PTR(tw);
            const NibblePair* e1 = &tbl_base[tw[1]];
            AVX2_PIN_PTR(e1);
            const __m256i lo = bcast_16b_aligned(e1->lo);
            const __m256i hi = bcast_16b_aligned(e1->hi);
            d0 = gf8_mul_xor_vec(d0, d2, lo, hi, mask_0f);
            d1 = gf8_mul_xor_vec(d1, d3, lo, hi, mask_0f);
        }
        AVX2_PIN_YMM(d0);
        AVX2_PIN_YMM(d1);
        AVX2_PIN_YMM(d2);
        AVX2_PIN_YMM(d3);

        __m256i d4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
        __m256i d5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + step1));
        d5 = _mm256_xor_si256(d5, d4);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e5 = &tbl_base[tw[5]];
            AVX2_PIN_PTR(e5);
            const __m256i lo = bcast_16b_aligned(e5->lo);
            const __m256i hi = bcast_16b_aligned(e5->hi);
            d4 = gf8_mul_xor_vec(d4, d5, lo, hi, mask_0f);
        }

        __m256i d6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + step2));
        __m256i d7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + step3));
        d7 = _mm256_xor_si256(d7, d6);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e6 = &tbl_base[tw[6]];
            AVX2_PIN_PTR(e6);
            const __m256i lo = bcast_16b_aligned(e6->lo);
            const __m256i hi = bcast_16b_aligned(e6->hi);
            d6 = gf8_mul_xor_vec(d6, d7, lo, hi, mask_0f);
        }

        d6 = _mm256_xor_si256(d6, d4);
        d7 = _mm256_xor_si256(d7, d5);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e2 = &tbl_base[tw[2]];
            AVX2_PIN_PTR(e2);
            const __m256i lo = bcast_16b_aligned(e2->lo);
            const __m256i hi = bcast_16b_aligned(e2->hi);
            d4 = gf8_mul_xor_vec(d4, d6, lo, hi, mask_0f);
            AVX2_PIN_YMM(d4);
            d5 = gf8_mul_xor_vec(d5, d7, lo, hi, mask_0f);
            AVX2_PIN_YMM(d5);
        }

        // Stage hi inv: d4..d7 are FINAL right after XOR -> store immediately!
        d4 = _mm256_xor_si256(d4, d0);
        d5 = _mm256_xor_si256(d5, d1);
        d6 = _mm256_xor_si256(d6, d2);
        d7 = _mm256_xor_si256(d7, d3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4), d4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + step1), d5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + step2), d6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + step3), d7);

        if constexpr (!ZHi) {
            AVX2_PIN_PTR(tw);
            const NibblePair* e0 = &tbl_base[tw[0]];
            AVX2_PIN_PTR(e0);
            const __m256i lo = bcast_16b_aligned(e0->lo);
            const __m256i hi = bcast_16b_aligned(e0->hi);
            d0 = gf8_mul_xor_vec(d0, d4, lo, hi, mask_0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), d0);
            d1 = gf8_mul_xor_vec(d1, d5, lo, hi, mask_0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step1), d1);
            d2 = gf8_mul_xor_vec(d2, d6, lo, hi, mask_0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step2), d2);
            d3 = gf8_mul_xor_vec(d3, d7, lo, hi, mask_0f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step3), d3);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), d0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step1), d1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step2), d2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step3), d3);
        }
    }
    if (nbytes - pos >= 16u) {
        const uint8_t* tw = tw7;
        AVX2_PIN_PTR(tw);
        uint8_t* q0 = b0 + pos;
        uint8_t* q4 = b4 + pos;
        const __m128i mask_0f_128 = _mm256_castsi256_si128(mask_0f);

        __m128i d0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0));
        __m128i d1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step1));
        d1 = _mm_xor_si128(d1, d0);
        if constexpr (!ZMidLo0) {
            const NibblePair* e3 = &tbl_base[tw[3]];
            AVX2_PIN_PTR(e3);
            const __m128i lo = load_16b_aligned(e3->lo);
            const __m128i hi = load_16b_aligned(e3->hi);
            d0 = gf8_mul_xor_vec128(d0, d1, lo, hi, mask_0f_128);
        }

        __m128i d2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step2));
        __m128i d3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q0 + step3));
        d3 = _mm_xor_si128(d3, d2);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e4 = &tbl_base[tw[4]];
            AVX2_PIN_PTR(e4);
            const __m128i lo = load_16b_aligned(e4->lo);
            const __m128i hi = load_16b_aligned(e4->hi);
            d2 = gf8_mul_xor_vec128(d2, d3, lo, hi, mask_0f_128);
        }

        d2 = _mm_xor_si128(d2, d0);
        d3 = _mm_xor_si128(d3, d1);
        if constexpr (!ZMidLo0) {
            AVX2_PIN_PTR(tw);
            const NibblePair* e1 = &tbl_base[tw[1]];
            AVX2_PIN_PTR(e1);
            const __m128i lo = load_16b_aligned(e1->lo);
            const __m128i hi = load_16b_aligned(e1->hi);
            d0 = gf8_mul_xor_vec128(d0, d2, lo, hi, mask_0f_128);
            d1 = gf8_mul_xor_vec128(d1, d3, lo, hi, mask_0f_128);
        }
        AVX2_PIN_YMM(d0);
        AVX2_PIN_YMM(d1);
        AVX2_PIN_YMM(d2);
        AVX2_PIN_YMM(d3);

        __m128i d4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
        __m128i d5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step1));
        d5 = _mm_xor_si128(d5, d4);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e5 = &tbl_base[tw[5]];
            AVX2_PIN_PTR(e5);
            const __m128i lo = load_16b_aligned(e5->lo);
            const __m128i hi = load_16b_aligned(e5->hi);
            d4 = gf8_mul_xor_vec128(d4, d5, lo, hi, mask_0f_128);
        }

        __m128i d6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step2));
        __m128i d7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + step3));
        d7 = _mm_xor_si128(d7, d6);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e6 = &tbl_base[tw[6]];
            AVX2_PIN_PTR(e6);
            const __m128i lo = load_16b_aligned(e6->lo);
            const __m128i hi = load_16b_aligned(e6->hi);
            d6 = gf8_mul_xor_vec128(d6, d7, lo, hi, mask_0f_128);
        }

        d6 = _mm_xor_si128(d6, d4);
        d7 = _mm_xor_si128(d7, d5);
        {
            AVX2_PIN_PTR(tw);
            const NibblePair* e2 = &tbl_base[tw[2]];
            AVX2_PIN_PTR(e2);
            const __m128i lo = load_16b_aligned(e2->lo);
            const __m128i hi = load_16b_aligned(e2->hi);
            d4 = gf8_mul_xor_vec128(d4, d6, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d4);
            d5 = gf8_mul_xor_vec128(d5, d7, lo, hi, mask_0f_128);
            AVX2_PIN_YMM(d5);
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
            AVX2_PIN_PTR(tw);
            const NibblePair* e0 = &tbl_base[tw[0]];
            AVX2_PIN_PTR(e0);
            const __m128i lo = load_16b_aligned(e0->lo);
            const __m128i hi = load_16b_aligned(e0->hi);
            d0 = gf8_mul_xor_vec128(d0, d4, lo, hi, mask_0f_128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), d0);
            d1 = gf8_mul_xor_vec128(d1, d5, lo, hi, mask_0f_128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), d1);
            d2 = gf8_mul_xor_vec128(d2, d6, lo, hi, mask_0f_128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), d2);
            d3 = gf8_mul_xor_vec128(d3, d7, lo, hi, mask_0f_128);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), d3);
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0), d0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step1), d1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step2), d2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q0 + step3), d3);
        }
        pos += 16u;
    }
    if (pos < nbytes) {
        gf8_r8_inv_tail(base, row_step, tw7, pos, nbytes);
    }
}

inline void avx2_gf8_r8_fwd_group(uint8_t* base,
                                  size_t row_stride,
                                  uint32_t stride_rows,
                                  size_t row_step,
                                  const uint8_t* tw7,
                                  size_t nbytes) noexcept {
    if (tw7[0] == 0u) {
        if (tw7[1] == 0u && tw7[3] == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                avx2_gf8_r8_fwd_t<true, true>(base + static_cast<size_t>(j) * row_stride, row_step,
                                              tw7, nbytes);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                avx2_gf8_r8_fwd_t<true, false>(base + static_cast<size_t>(j) * row_stride, row_step,
                                               tw7, nbytes);
            }
        }
    } else {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            avx2_gf8_r8_fwd_t<false, false>(base + static_cast<size_t>(j) * row_stride, row_step,
                                            tw7, nbytes);
        }
    }
}

inline void avx2_gf8_r8_inv_group(uint8_t* base,
                                  size_t row_stride,
                                  uint32_t stride_rows,
                                  size_t row_step,
                                  const uint8_t* tw7,
                                  size_t nbytes) noexcept {
    if (tw7[0] == 0u) {
        if (tw7[1] == 0u && tw7[3] == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                avx2_gf8_r8_inv_t<true, true>(base + static_cast<size_t>(j) * row_stride, row_step,
                                              tw7, nbytes);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                avx2_gf8_r8_inv_t<true, false>(base + static_cast<size_t>(j) * row_stride, row_step,
                                               tw7, nbytes);
            }
        }
    } else {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            avx2_gf8_r8_inv_t<false, false>(base + static_cast<size_t>(j) * row_stride, row_step,
                                            tw7, nbytes);
        }
    }
}

// --- PhiLCH16 2-Pass 6-LUT-Hoisted R2x2 (<= 13/16 YMMs, <= 24 KiB L1d Tiles, 0 Spills!) ---

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_gf16_rows(uint8_t* x0,
                                                 uint8_t* x1,
                                                 uint8_t* y0,
                                                 uint8_t* y1,
                                                 size_t row_stride,
                                                 uint32_t count,
                                                 LocalTw16 tw,
                                                 size_t nbytes) noexcept {
    const size_t vec_bytes = nbytes & ~size_t{31u};
    if (vec_bytes != 0u && count != 0u) {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            uint8_t* rx0 = x0 + ro;
            uint8_t* rx1 = x1 + ro;
            uint8_t* ry0 = y0 + ro;
            uint8_t* ry1 = y1 + ro;
            for (size_t i = 0u; i < vec_bytes; i += 32u) {
                const __m256i vy0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry0 + i));
                const __m256i lo_a = _mm256_and_si256(vy0, mask_0f);
                const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(vy0, 4), mask_0f);
                const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                    _mm256_shuffle_epi8(hi0, hi_a));
                const __m256i vy1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry1 + i));
                const __m256i lo_b = _mm256_and_si256(vy1, mask_0f);
                const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
                const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
                const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(vy1, 4), mask_0f);
                const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
                const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx0 + i));
                const __m256i nx0 = _mm256_xor_si256(vx0, _mm256_xor_si256(p0, p1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx0 + i), nx0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry0 + i),
                                    _mm256_xor_si256(nx0, vy0));
                const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                    _mm256_shuffle_epi8(hi2, hi_s));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx1 + i));
                const __m256i nx1 = _mm256_xor_si256(vx1, _mm256_xor_si256(p0, p2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx1 + i), nx1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry1 + i),
                                    _mm256_xor_si256(nx1, vy1));
            }
        }
    }
    size_t rem_off = vec_bytes;
    if (nbytes - rem_off >= 16u && count != 0u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride + rem_off;
            uint8_t* rx0 = x0 + ro;
            uint8_t* rx1 = x1 + ro;
            uint8_t* ry0 = y0 + ro;
            uint8_t* ry1 = y1 + ro;
            const __m128i vy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry0));
            const __m128i lo_a = _mm_and_si128(vy0, mask_0f);
            const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(vy0, 4), mask_0f);
            const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                             _mm_shuffle_epi8(hi0, hi_a));
            const __m128i vy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry1));
            const __m128i lo_b = _mm_and_si128(vy1, mask_0f);
            const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
            const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
            const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(vy1, 4), mask_0f);
            const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
            const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
            const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx0));
            const __m128i nx0 = _mm_xor_si128(vx0, _mm_xor_si128(p0, p1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(rx0), nx0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ry0), _mm_xor_si128(nx0, vy0));
            const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                             _mm_shuffle_epi8(hi2, hi_s));
            const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx1));
            const __m128i nx1 = _mm_xor_si128(vx1, _mm_xor_si128(p0, p2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(rx1), nx1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ry1), _mm_xor_si128(nx1, vy1));
        }
        rem_off += 16u;
    }
    if (rem_off < nbytes) {
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            bfly_r2_fwd_gf16_tail(x0 + ro, x1 + ro, y0 + ro, y1 + ro, tw, rem_off, nbytes);
        }
    }
}

CHEETAH_NOINLINE void avx2_bfly_r2_fwd_gf16_tw02_rows(uint8_t* x0,
                                                      uint8_t* x1,
                                                      uint8_t* y0,
                                                      uint8_t* y1,
                                                      size_t row_stride,
                                                      size_t span2_off,
                                                      uint32_t count,
                                                      LocalTw16 tw,
                                                      size_t nbytes) noexcept {
    const size_t vec_bytes = nbytes & ~size_t{31u};
    if (vec_bytes != 0u && count != 0u) {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t sp = 0u; sp < 2u; ++sp) {
            const size_t so = (sp == 0u) ? size_t{0u} : span2_off;
            for (uint32_t j = 0u; j < count; ++j) {
                const size_t ro = so + static_cast<size_t>(j) * row_stride;
                uint8_t* rx0 = x0 + ro;
                uint8_t* rx1 = x1 + ro;
                uint8_t* ry0 = y0 + ro;
                uint8_t* ry1 = y1 + ro;
                for (size_t i = 0u; i < vec_bytes; i += 32u) {
                    const __m256i vy0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry0 + i));
                    const __m256i lo_a = _mm256_and_si256(vy0, mask_0f);
                    const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(vy0, 4), mask_0f);
                    const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                        _mm256_shuffle_epi8(hi0, hi_a));
                    const __m256i vy1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry1 + i));
                    const __m256i lo_b = _mm256_and_si256(vy1, mask_0f);
                    const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
                    const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
                    const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(vy1, 4), mask_0f);
                    const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
                    const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
                    const __m256i vx0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx0 + i));
                    const __m256i nx0 = _mm256_xor_si256(vx0, _mm256_xor_si256(p0, p1));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx0 + i), nx0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry0 + i),
                                        _mm256_xor_si256(nx0, vy0));
                    const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                        _mm256_shuffle_epi8(hi2, hi_s));
                    const __m256i vx1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx1 + i));
                    const __m256i nx1 = _mm256_xor_si256(vx1, _mm256_xor_si256(p0, p2));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx1 + i), nx1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry1 + i),
                                        _mm256_xor_si256(nx1, vy1));
                }
            }
        }
    }
    size_t rem_off = vec_bytes;
    if (nbytes - rem_off >= 16u && count != 0u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t sp = 0u; sp < 2u; ++sp) {
            const size_t so = (sp == 0u) ? size_t{0u} : span2_off;
            for (uint32_t j = 0u; j < count; ++j) {
                const size_t ro = so + static_cast<size_t>(j) * row_stride + rem_off;
                uint8_t* rx0 = x0 + ro;
                uint8_t* rx1 = x1 + ro;
                uint8_t* ry0 = y0 + ro;
                uint8_t* ry1 = y1 + ro;
                const __m128i vy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry0));
                const __m128i lo_a = _mm_and_si128(vy0, mask_0f);
                const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(vy0, 4), mask_0f);
                const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                                 _mm_shuffle_epi8(hi0, hi_a));
                const __m128i vy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry1));
                const __m128i lo_b = _mm_and_si128(vy1, mask_0f);
                const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
                const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
                const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(vy1, 4), mask_0f);
                const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
                const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
                const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx0));
                const __m128i nx0 = _mm_xor_si128(vx0, _mm_xor_si128(p0, p1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(rx0), nx0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(ry0), _mm_xor_si128(nx0, vy0));
                const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                                 _mm_shuffle_epi8(hi2, hi_s));
                const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx1));
                const __m128i nx1 = _mm_xor_si128(vx1, _mm_xor_si128(p0, p2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(rx1), nx1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(ry1), _mm_xor_si128(nx1, vy1));
            }
        }
        rem_off += 16u;
    }
    if (rem_off < nbytes) {
        for (uint32_t sp = 0u; sp < 2u; ++sp) {
            const size_t so = (sp == 0u) ? size_t{0u} : span2_off;
            for (uint32_t j = 0u; j < count; ++j) {
                const size_t ro = so + static_cast<size_t>(j) * row_stride;
                bfly_r2_fwd_gf16_tail(x0 + ro, x1 + ro, y0 + ro, y1 + ro, tw, rem_off, nbytes);
            }
        }
    }
}

CHEETAH_NOINLINE void avx2_bfly_r2_inv_gf16_rows(uint8_t* x0,
                                                 uint8_t* x1,
                                                 uint8_t* y0,
                                                 uint8_t* y1,
                                                 size_t row_stride,
                                                 uint32_t count,
                                                 LocalTw16 tw,
                                                 size_t nbytes) noexcept {
    const size_t vec_bytes = nbytes & ~size_t{31u};
    if (vec_bytes != 0u && count != 0u) {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            uint8_t* rx0 = x0 + ro;
            uint8_t* rx1 = x1 + ro;
            uint8_t* ry0 = y0 + ro;
            uint8_t* ry1 = y1 + ro;
            for (size_t i = 0u; i < vec_bytes; i += 32u) {
                const __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx0 + i));
                const __m256i ny0 = _mm256_xor_si256(
                    vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry0 + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry0 + i), ny0);
                const __m256i lo_a = _mm256_and_si256(ny0, mask_0f);
                const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(ny0, 4), mask_0f);
                const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                    _mm256_shuffle_epi8(hi0, hi_a));
                const __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx1 + i));
                const __m256i ny1 = _mm256_xor_si256(
                    vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry1 + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry1 + i), ny1);
                const __m256i lo_b = _mm256_and_si256(ny1, mask_0f);
                const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
                const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
                const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(ny1, 4), mask_0f);
                const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
                const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx0 + i),
                                    _mm256_xor_si256(vx0, _mm256_xor_si256(p0, p1)));
                const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                    _mm256_shuffle_epi8(hi2, hi_s));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx1 + i),
                                    _mm256_xor_si256(vx1, _mm256_xor_si256(p0, p2)));
            }
        }
    }
    size_t rem_off = vec_bytes;
    if (nbytes - rem_off >= 16u && count != 0u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride + rem_off;
            uint8_t* rx0 = x0 + ro;
            uint8_t* rx1 = x1 + ro;
            uint8_t* ry0 = y0 + ro;
            uint8_t* ry1 = y1 + ro;
            const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx0));
            const __m128i ny0 = _mm_xor_si128(vx0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry0)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ry0), ny0);
            const __m128i lo_a = _mm_and_si128(ny0, mask_0f);
            const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(ny0, 4), mask_0f);
            const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                             _mm_shuffle_epi8(hi0, hi_a));
            const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx1));
            const __m128i ny1 = _mm_xor_si128(vx1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry1)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(ry1), ny1);
            const __m128i lo_b = _mm_and_si128(ny1, mask_0f);
            const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
            const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
            const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(ny1, 4), mask_0f);
            const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
            const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(rx0),
                             _mm_xor_si128(vx0, _mm_xor_si128(p0, p1)));
            const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                             _mm_shuffle_epi8(hi2, hi_s));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(rx1),
                             _mm_xor_si128(vx1, _mm_xor_si128(p0, p2)));
        }
        rem_off += 16u;
    }
    if (rem_off < nbytes) {
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            bfly_r2_inv_gf16_tail(x0 + ro, x1 + ro, y0 + ro, y1 + ro, tw, rem_off, nbytes);
        }
    }
}

CHEETAH_NOINLINE void avx2_bfly_r2_inv_gf16_tw02_rows(uint8_t* x0,
                                                      uint8_t* x1,
                                                      uint8_t* y0,
                                                      uint8_t* y1,
                                                      size_t row_stride,
                                                      size_t span2_off,
                                                      uint32_t count,
                                                      LocalTw16 tw,
                                                      size_t nbytes) noexcept {
    const size_t vec_bytes = nbytes & ~size_t{31u};
    if (vec_bytes != 0u && count != 0u) {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (uint32_t sp = 0u; sp < 2u; ++sp) {
            const size_t so = (sp == 0u) ? size_t{0u} : span2_off;
            for (uint32_t j = 0u; j < count; ++j) {
                const size_t ro = so + static_cast<size_t>(j) * row_stride;
                uint8_t* rx0 = x0 + ro;
                uint8_t* rx1 = x1 + ro;
                uint8_t* ry0 = y0 + ro;
                uint8_t* ry1 = y1 + ro;
                for (size_t i = 0u; i < vec_bytes; i += 32u) {
                    const __m256i vx0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx0 + i));
                    const __m256i ny0 = _mm256_xor_si256(
                        vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry0 + i)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry0 + i), ny0);
                    const __m256i lo_a = _mm256_and_si256(ny0, mask_0f);
                    const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(ny0, 4), mask_0f);
                    const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                        _mm256_shuffle_epi8(hi0, hi_a));
                    const __m256i vx1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx1 + i));
                    const __m256i ny1 = _mm256_xor_si256(
                        vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ry1 + i)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ry1 + i), ny1);
                    const __m256i lo_b = _mm256_and_si256(ny1, mask_0f);
                    const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
                    const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
                    const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(ny1, 4), mask_0f);
                    const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
                    const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx0 + i),
                                        _mm256_xor_si256(vx0, _mm256_xor_si256(p0, p1)));
                    const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                        _mm256_shuffle_epi8(hi2, hi_s));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(rx1 + i),
                                        _mm256_xor_si256(vx1, _mm256_xor_si256(p0, p2)));
                }
            }
        }
    }
    size_t rem_off = vec_bytes;
    if (nbytes - rem_off >= 16u && count != 0u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        for (uint32_t sp = 0u; sp < 2u; ++sp) {
            const size_t so = (sp == 0u) ? size_t{0u} : span2_off;
            for (uint32_t j = 0u; j < count; ++j) {
                const size_t ro = so + static_cast<size_t>(j) * row_stride + rem_off;
                uint8_t* rx0 = x0 + ro;
                uint8_t* rx1 = x1 + ro;
                uint8_t* ry0 = y0 + ro;
                uint8_t* ry1 = y1 + ro;
                const __m128i vx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx0));
                const __m128i ny0 =
                    _mm_xor_si128(vx0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry0)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(ry0), ny0);
                const __m128i lo_a = _mm_and_si128(ny0, mask_0f);
                const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(ny0, 4), mask_0f);
                const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a),
                                                 _mm_shuffle_epi8(hi0, hi_a));
                const __m128i vx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rx1));
                const __m128i ny1 =
                    _mm_xor_si128(vx1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ry1)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(ry1), ny1);
                const __m128i lo_b = _mm_and_si128(ny1, mask_0f);
                const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
                const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
                const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(ny1, 4), mask_0f);
                const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
                const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(rx0),
                                 _mm_xor_si128(vx0, _mm_xor_si128(p0, p1)));
                const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s),
                                                 _mm_shuffle_epi8(hi2, hi_s));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(rx1),
                                 _mm_xor_si128(vx1, _mm_xor_si128(p0, p2)));
            }
        }
        rem_off += 16u;
    }
    if (rem_off < nbytes) {
        for (uint32_t sp = 0u; sp < 2u; ++sp) {
            const size_t so = (sp == 0u) ? size_t{0u} : span2_off;
            for (uint32_t j = 0u; j < count; ++j) {
                const size_t ro = so + static_cast<size_t>(j) * row_stride;
                bfly_r2_inv_gf16_tail(x0 + ro, x1 + ro, y0 + ro, y1 + ro, tw, rem_off, nbytes);
            }
        }
    }
}

inline void avx2_r2_fwd_gf16_span(uint8_t* x0,
                                  uint8_t* x1,
                                  uint8_t* y0,
                                  uint8_t* y1,
                                  size_t row_stride,
                                  uint32_t count,
                                  uint16_t w,
                                  LocalTw16 tw,
                                  size_t nbytes) noexcept {
    if (w == 0u) {
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            avx2_xor_buf(y0 + ro, x0 + ro, nbytes);
            avx2_xor_buf(y1 + ro, x1 + ro, nbytes);
        }
    } else if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            avx2_bfly_r2_fwd_gf8(x0 + ro, y0 + ro, w8, nbytes);
            avx2_bfly_r2_fwd_gf8(x1 + ro, y1 + ro, w8, nbytes);
        }
    } else {
        avx2_bfly_r2_fwd_gf16_rows(x0, x1, y0, y1, row_stride, count, tw, nbytes);
    }
}

inline void avx2_r2_inv_gf16_span(uint8_t* x0,
                                  uint8_t* x1,
                                  uint8_t* y0,
                                  uint8_t* y1,
                                  size_t row_stride,
                                  uint32_t count,
                                  uint16_t w,
                                  LocalTw16 tw,
                                  size_t nbytes) noexcept {
    if (w == 0u) {
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            avx2_xor_buf(y0 + ro, x0 + ro, nbytes);
            avx2_xor_buf(y1 + ro, x1 + ro, nbytes);
        }
    } else if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t ro = static_cast<size_t>(j) * row_stride;
            avx2_bfly_r2_inv_gf8(x0 + ro, y0 + ro, w8, nbytes);
            avx2_bfly_r2_inv_gf8(x1 + ro, y1 + ro, w8, nbytes);
        }
    } else {
        avx2_bfly_r2_inv_gf16_rows(x0, x1, y0, y1, row_stride, count, tw, nbytes);
    }
}

inline void avx2_gf16_r4_fwd_group(uint8_t* base0,
                                   uint8_t* base1,
                                   size_t row_stride,
                                   uint32_t stride_rows,
                                   size_t row_step,
                                   uint16_t tw02,
                                   uint16_t tw01,
                                   uint16_t tw23,
                                   size_t nbytes) noexcept {
    if (nbytes == 0u || stride_rows == 0u) return;
    if (((tw02 | tw01 | tw23) >> 8u) == 0u) {
        const uint8_t w02 = static_cast<uint8_t>(tw02);
        const uint8_t w01 = static_cast<uint8_t>(tw01);
        const uint8_t w23 = static_cast<uint8_t>(tw23);
        avx2_gf8_r4_fwd_group(base0, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        avx2_gf8_r4_fwd_group(base1, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        return;
    }
    const LocalTw16 l_tw02 = make_local_tw16(tw02);
    const LocalTw16 l_tw01 = make_local_tw16(tw01);
    const LocalTw16 l_tw23 = make_local_tw16(tw23);
    const size_t step2 = 2u * row_step;
    const size_t b_step = min_sz(nbytes, size_t{1024u});
    const uint32_t tlb_cap = (row_stride > 4096u) ? 4u : 8u;
    for (size_t bo = 0u; bo < nbytes;) {
        const size_t b_len = min_sz(b_step, nbytes - bo);
        const size_t max_j_sz = (size_t{24u} * 1024u) / (size_t{8u} * b_len);
        const uint32_t j_block =
            (max_j_sz == 0u)
                ? 1u
                : min_u32(tlb_cap, min_u32(stride_rows, static_cast<uint32_t>(max_j_sz)));
        for (uint32_t j0 = 0u; j0 < stride_rows;) {
            const uint32_t cnt = min_u32(j_block, stride_rows - j0);
            const size_t off = static_cast<size_t>(j0) * row_stride + bo;
            uint8_t* p0 = base0 + off;
            uint8_t* p1 = base1 + off;
            // Pass 1 (top stage tw02 across both spans separated by row_step):
            if (tw02 == 0u) {
                for (uint32_t sp = 0u; sp < 2u; ++sp) {
                    const size_t so = (sp == 0u) ? size_t{0u} : row_step;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const size_t ro = so + static_cast<size_t>(j) * row_stride;
                        avx2_xor_buf(p0 + step2 + ro, p0 + ro, b_len);
                        avx2_xor_buf(p1 + step2 + ro, p1 + ro, b_len);
                    }
                }
            } else if ((tw02 >> 8u) == 0u) {
                const uint8_t w8 = static_cast<uint8_t>(tw02);
                for (uint32_t sp = 0u; sp < 2u; ++sp) {
                    const size_t so = (sp == 0u) ? size_t{0u} : row_step;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const size_t ro = so + static_cast<size_t>(j) * row_stride;
                        avx2_bfly_r2_fwd_gf8(p0 + ro, p0 + step2 + ro, w8, b_len);
                        avx2_bfly_r2_fwd_gf8(p1 + ro, p1 + step2 + ro, w8, b_len);
                    }
                }
            } else {
                avx2_bfly_r2_fwd_gf16_tw02_rows(p0, p1, p0 + step2, p1 + step2, row_stride,
                                                row_step, cnt, l_tw02, b_len);
            }
            // Pass 2 (bottom stage tw01 & tw23 while tile <= 24 KiB is L1d-hot):
            avx2_r2_fwd_gf16_span(p0, p1, p0 + row_step, p1 + row_step, row_stride, cnt, tw01,
                                  l_tw01, b_len);
            avx2_r2_fwd_gf16_span(p0 + step2, p1 + step2, p0 + step2 + row_step,
                                  p1 + step2 + row_step, row_stride, cnt, tw23, l_tw23, b_len);
            j0 += cnt;
        }
        bo += b_len;
    }
}

inline void avx2_gf16_r4_inv_group(uint8_t* base0,
                                   uint8_t* base1,
                                   size_t row_stride,
                                   uint32_t stride_rows,
                                   size_t row_step,
                                   uint16_t tw02,
                                   uint16_t tw01,
                                   uint16_t tw23,
                                   size_t nbytes) noexcept {
    if (nbytes == 0u || stride_rows == 0u) return;
    if (((tw02 | tw01 | tw23) >> 8u) == 0u) {
        const uint8_t w02 = static_cast<uint8_t>(tw02);
        const uint8_t w01 = static_cast<uint8_t>(tw01);
        const uint8_t w23 = static_cast<uint8_t>(tw23);
        avx2_gf8_r4_inv_group(base0, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        avx2_gf8_r4_inv_group(base1, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        return;
    }
    const LocalTw16 l_tw02 = make_local_tw16(tw02);
    const LocalTw16 l_tw01 = make_local_tw16(tw01);
    const LocalTw16 l_tw23 = make_local_tw16(tw23);
    const size_t step2 = 2u * row_step;
    const size_t b_step = min_sz(nbytes, size_t{1024u});
    const uint32_t tlb_cap = (row_stride > 4096u) ? 4u : 8u;
    for (size_t bo = 0u; bo < nbytes;) {
        const size_t b_len = min_sz(b_step, nbytes - bo);
        const size_t max_j_sz = (size_t{24u} * 1024u) / (size_t{8u} * b_len);
        const uint32_t j_block =
            (max_j_sz == 0u)
                ? 1u
                : min_u32(tlb_cap, min_u32(stride_rows, static_cast<uint32_t>(max_j_sz)));
        for (uint32_t j0 = 0u; j0 < stride_rows;) {
            const uint32_t cnt = min_u32(j_block, stride_rows - j0);
            const size_t off = static_cast<size_t>(j0) * row_stride + bo;
            uint8_t* p0 = base0 + off;
            uint8_t* p1 = base1 + off;
            // Pass 1 (bottom stage inv tw01 & tw23):
            avx2_r2_inv_gf16_span(p0, p1, p0 + row_step, p1 + row_step, row_stride, cnt, tw01,
                                  l_tw01, b_len);
            avx2_r2_inv_gf16_span(p0 + step2, p1 + step2, p0 + step2 + row_step,
                                  p1 + step2 + row_step, row_stride, cnt, tw23, l_tw23, b_len);
            // Pass 2 (top stage inv tw02 across both spans separated by row_step):
            if (tw02 == 0u) {
                for (uint32_t sp = 0u; sp < 2u; ++sp) {
                    const size_t so = (sp == 0u) ? size_t{0u} : row_step;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const size_t ro = so + static_cast<size_t>(j) * row_stride;
                        avx2_xor_buf(p0 + step2 + ro, p0 + ro, b_len);
                        avx2_xor_buf(p1 + step2 + ro, p1 + ro, b_len);
                    }
                }
            } else if ((tw02 >> 8u) == 0u) {
                const uint8_t w8 = static_cast<uint8_t>(tw02);
                for (uint32_t sp = 0u; sp < 2u; ++sp) {
                    const size_t so = (sp == 0u) ? size_t{0u} : row_step;
                    for (uint32_t j = 0u; j < cnt; ++j) {
                        const size_t ro = so + static_cast<size_t>(j) * row_stride;
                        avx2_bfly_r2_inv_gf8(p0 + ro, p0 + step2 + ro, w8, b_len);
                        avx2_bfly_r2_inv_gf8(p1 + ro, p1 + step2 + ro, w8, b_len);
                    }
                }
            } else {
                avx2_bfly_r2_inv_gf16_tw02_rows(p0, p1, p0 + step2, p1 + step2, row_stride,
                                                row_step, cnt, l_tw02, b_len);
            }
            j0 += cnt;
        }
        bo += b_len;
    }
}

// ============================================================================
// 4. L1/L2-Tiled Cauchy MatMul (Pre-Split Panel + Hoisted-LUT, 0 Spills)
// ============================================================================

inline constexpr uint32_t kMatSrcBatch = 32u;

template <int Rows>
CHEETAH_NOINLINE void avx2_matmul_gf8_tile(uint8_t* const dsts[Rows],
                                           const uint8_t* const* srcs,
                                           const uint8_t* mat_col,
                                           uint32_t num_cols,
                                           size_t len,
                                           bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t pos = 0u;
    for (; len - pos >= 32u; pos += 32u) {
        __m256i acc[Rows];
        if (accumulate) {
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dsts[r] + pos));
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
                acc[r] = _mm256_setzero_si256();
            }
        }
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[j] + pos));
            const __m256i lo_n = _mm256_and_si256(x, mask_0f);
            const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
            const uint8_t* mc = mat_col + static_cast<size_t>(j) * static_cast<size_t>(Rows);
            for (int r = 0; r < Rows; ++r) {
                const uint8_t c = mc[r];
                if (c == 0u) continue;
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
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dsts[r] + pos), acc[r]);
        }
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

inline constexpr uint32_t kMat16Batch = 32u;
inline constexpr size_t kMat16Strip = 128u;
inline constexpr size_t kMat16OuterSlab = 1024u;

template <int NV>
CHEETAH_NOINLINE void avx2_presplit_gf16_panel(uint8_t* CHEETAH_RESTRICT panel,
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
CHEETAH_NOINLINE void avx2_matmul_gf16_row_strip(uint8_t* CHEETAH_RESTRICT d0,
                                                 uint8_t* CHEETAH_RESTRICT d1,
                                                 const uint8_t* CHEETAH_RESTRICT panel,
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

CHEETAH_NOINLINE void avx2_matmul_gf16_panel_vec(const PlaneRows& dsts,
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

CHEETAH_NOINLINE_NOVEC void avx2_matmul_gf16_scalar_tail(const PlaneRows& dsts,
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

CHEETAH_NOINLINE void avx2_matmul_gf16_m1_vec(uint8_t* d0,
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

CHEETAH_NOINLINE void avx2_matmul_gf16_xmm16(const PlaneRows& dsts,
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

// --- GF(2^32) Pre-Split 9-Nibble L1d Panel + Hoisted-LUT Strict-16-YMM MatMul ---

inline constexpr uint32_t kMat32Batch = 16u;
inline constexpr size_t kMat32Strip = 64u;
inline constexpr size_t kMat32OuterSlab = 512u;

template <int NV>
CHEETAH_NOINLINE void avx2_presplit_gf32_panel(uint8_t* CHEETAH_RESTRICT panel,
                                               const uint8_t* const* sp0,
                                               const uint8_t* const* sp1,
                                               const uint8_t* const* sp2,
                                               const uint8_t* const* sp3,
                                               const uint8_t* col_need,
                                               uint32_t cn,
                                               size_t strip_off) noexcept {
    constexpr size_t kVecBytes = static_cast<size_t>(NV) * 32u;
    constexpr size_t kColBytes = 18u * kVecBytes;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    auto store_nib = [&](uint8_t* base, size_t term_idx, size_t vo, __m256i x) noexcept {
        _mm256_store_si256(reinterpret_cast<__m256i*>(base + (2u * term_idx) * kVecBytes + vo),
                           _mm256_and_si256(x, mask_0f));
        _mm256_store_si256(
            reinterpret_cast<__m256i*>(base + (2u * term_idx + 1u) * kVecBytes + vo),
            _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f));
    };
    for (uint32_t j = 0u; j < cn; ++j) {
        const uint8_t need = col_need[j];
        if (need == 0u) continue;
        const uint8_t* p0 = sp0[j] + strip_off;
        const uint8_t* p1 = sp1[j] + strip_off;
        const uint8_t* p2 = sp2[j] + strip_off;
        const uint8_t* p3 = sp3[j] + strip_off;
        uint8_t* dst = panel + static_cast<size_t>(j) * kColBytes;
        for (int v = 0; v < NV; ++v) {
            const size_t vo = static_cast<size_t>(v) * 32u;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + vo));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + vo));
            const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + vo));
            const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + vo));
            store_nib(dst, 0u, vo, s0);
            store_nib(dst, 1u, vo, s1);
            store_nib(dst, 3u, vo, s2);
            store_nib(dst, 4u, vo, s3);
            if (need >= 2u) {
                store_nib(dst, 2u, vo, _mm256_xor_si256(s0, s1));
                store_nib(dst, 5u, vo, _mm256_xor_si256(s2, s3));
            }
            if (need >= 3u) {
                const __m256i u6 = _mm256_xor_si256(s0, s2);
                const __m256i u7 = _mm256_xor_si256(s1, s3);
                store_nib(dst, 6u, vo, u6);
                store_nib(dst, 7u, vo, u7);
                store_nib(dst, 8u, vo, _mm256_xor_si256(u6, u7));
            }
        }
    }
}

template <int NV>
CHEETAH_FORCE_INLINE void gf32_panel_mac1(__m256i a[NV],
                                          const uint8_t* col_p,
                                          size_t term_idx,
                                          const NibblePair* tbl_base,
                                          uint8_t c) noexcept {
    if (c == 0u) return;
    constexpr size_t kVecBytes = static_cast<size_t>(NV) * 32u;
    const NibblePair* ep = &tbl_base[c];
    AVX2_PIN_PTR(ep);
    const __m256i lo = bcast_16b_aligned(ep->lo);
    const __m256i hi = bcast_16b_aligned(ep->hi);
    const uint8_t* plo = col_p + (2u * term_idx) * kVecBytes;
    const uint8_t* phi = col_p + (2u * term_idx + 1u) * kVecBytes;
    for (int v = 0; v < NV; ++v) {
        const size_t vo = static_cast<size_t>(v) * 32u;
        const __m256i p = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(plo + vo))),
            _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(phi + vo))));
        a[v] = _mm256_xor_si256(a[v], p);
    }
}

template <int NV>
CHEETAH_FORCE_INLINE void gf32_panel_mac2(__m256i a[NV],
                                          __m256i b[NV],
                                          const uint8_t* col_p,
                                          size_t term_idx,
                                          const NibblePair* tbl_base,
                                          uint8_t c) noexcept {
    if (c == 0u) return;
    constexpr size_t kVecBytes = static_cast<size_t>(NV) * 32u;
    const NibblePair* ep = &tbl_base[c];
    AVX2_PIN_PTR(ep);
    const __m256i lo = bcast_16b_aligned(ep->lo);
    const __m256i hi = bcast_16b_aligned(ep->hi);
    const uint8_t* plo = col_p + (2u * term_idx) * kVecBytes;
    const uint8_t* phi = col_p + (2u * term_idx + 1u) * kVecBytes;
    for (int v = 0; v < NV; ++v) {
        const size_t vo = static_cast<size_t>(v) * 32u;
        const __m256i p = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(plo + vo))),
            _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(phi + vo))));
        a[v] = _mm256_xor_si256(a[v], p);
        b[v] = _mm256_xor_si256(b[v], p);
    }
}

template <int NV>
CHEETAH_FORCE_INLINE void gf32_panel_mac4(__m256i a0[NV],
                                          __m256i a1[NV],
                                          __m256i a2[NV],
                                          __m256i a3[NV],
                                          const uint8_t* col_p,
                                          size_t term_idx,
                                          const NibblePair* tbl_base,
                                          uint8_t c) noexcept {
    if (c == 0u) return;
    constexpr size_t kVecBytes = static_cast<size_t>(NV) * 32u;
    const NibblePair* ep = &tbl_base[c];
    AVX2_PIN_PTR(ep);
    const __m256i lo = bcast_16b_aligned(ep->lo);
    const __m256i hi = bcast_16b_aligned(ep->hi);
    const uint8_t* plo = col_p + (2u * term_idx) * kVecBytes;
    const uint8_t* phi = col_p + (2u * term_idx + 1u) * kVecBytes;
    for (int v = 0; v < NV; ++v) {
        const size_t vo = static_cast<size_t>(v) * 32u;
        const __m256i p = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(plo + vo))),
            _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(phi + vo))));
        a0[v] = _mm256_xor_si256(a0[v], p);
        a1[v] = _mm256_xor_si256(a1[v], p);
        a2[v] = _mm256_xor_si256(a2[v], p);
        a3[v] = _mm256_xor_si256(a3[v], p);
    }
}

template <int NV>
CHEETAH_NOINLINE void avx2_matmul_gf32_row_strip(uint8_t* CHEETAH_RESTRICT d0,
                                                 uint8_t* CHEETAH_RESTRICT d1,
                                                 uint8_t* CHEETAH_RESTRICT d2,
                                                 uint8_t* CHEETAH_RESTRICT d3,
                                                 const uint8_t* CHEETAH_RESTRICT panel,
                                                 const uint8_t* const* sp0,
                                                 const uint8_t* const* sp1,
                                                 const uint8_t* const* sp2,
                                                 const uint8_t* const* sp3,
                                                 const uint32_t* mat_row,
                                                 uint32_t cn,
                                                 size_t strip_off,
                                                 bool accumulate) noexcept {
    constexpr size_t kVecBytes = static_cast<size_t>(NV) * 32u;
    constexpr size_t kColBytes = 18u * kVecBytes;
    const NibblePair* tbl_base = kNibbleTbl.entry;

    __m256i a0[NV];
    __m256i a1[NV];
    __m256i a2[NV];
    __m256i a3[NV];
    if (accumulate) {
        for (int v = 0; v < NV; ++v) {
            const size_t vo = static_cast<size_t>(v) * 32u;
            a0[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + vo));
            a1[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + vo));
            a2[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + vo));
            a3[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + vo));
        }
    } else {
        for (int v = 0; v < NV; ++v) {
            a0[v] = _mm256_setzero_si256();
            a1[v] = _mm256_setzero_si256();
            a2[v] = _mm256_setzero_si256();
            a3[v] = _mm256_setzero_si256();
        }
    }

    // 4*NV <= 8 live acc YMMs + 2 hoisted LUT YMMs + 2 temps <= 12/16 YMMs (0 spills!).
    for (uint32_t j = 0u; j < cn; ++j) {
        const uint32_t c = mat_row[j];
        if (c == 0u) continue;
        if (c == 1u) {
            const uint8_t* p0 = sp0[j] + strip_off;
            const uint8_t* p1 = sp1[j] + strip_off;
            const uint8_t* p2 = sp2[j] + strip_off;
            const uint8_t* p3 = sp3[j] + strip_off;
            for (int v = 0; v < NV; ++v) {
                const size_t vo = static_cast<size_t>(v) * 32u;
                a0[v] = _mm256_xor_si256(
                    a0[v], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + vo)));
                a1[v] = _mm256_xor_si256(
                    a1[v], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + vo)));
                a2[v] = _mm256_xor_si256(
                    a2[v], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + vo)));
                a3[v] = _mm256_xor_si256(
                    a3[v], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + vo)));
            }
            continue;
        }
        const uint8_t* col_p = panel + static_cast<size_t>(j) * kColBytes;
        if ((c >> 8u) == 0u) {
            const NibblePair* ep = &tbl_base[static_cast<uint8_t>(c)];
            AVX2_PIN_PTR(ep);
            const __m256i lo = bcast_16b_aligned(ep->lo);
            const __m256i hi = bcast_16b_aligned(ep->hi);
            for (int v = 0; v < NV; ++v) {
                const size_t vo = static_cast<size_t>(v) * 32u;
                a0[v] = _mm256_xor_si256(
                    a0[v],
                    _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 0u * kVecBytes + vo))),
                        _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 1u * kVecBytes + vo)))));
                a1[v] = _mm256_xor_si256(
                    a1[v],
                    _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 2u * kVecBytes + vo))),
                        _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 3u * kVecBytes + vo)))));
                a2[v] = _mm256_xor_si256(
                    a2[v],
                    _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 6u * kVecBytes + vo))),
                        _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 7u * kVecBytes + vo)))));
                a3[v] = _mm256_xor_si256(
                    a3[v],
                    _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 8u * kVecBytes + vo))),
                        _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 9u * kVecBytes + vo)))));
            }
            continue;
        }
        if ((c >> 16u) == 0u) {
            const LocalTw16 tw16 = make_local_tw16(static_cast<uint16_t>(c));
            if (tw16.k0 != 0u) {
                const NibblePair* ep = &tbl_base[tw16.k0];
                AVX2_PIN_PTR(ep);
                const __m256i lo = bcast_16b_aligned(ep->lo);
                const __m256i hi = bcast_16b_aligned(ep->hi);
                for (int v = 0; v < NV; ++v) {
                    const size_t vo = static_cast<size_t>(v) * 32u;
                    const __m256i p0 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 0u * kVecBytes + vo))),
                        _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 1u * kVecBytes + vo))));
                    a0[v] = _mm256_xor_si256(a0[v], p0);
                    a1[v] = _mm256_xor_si256(a1[v], p0);
                    const __m256i p1 = _mm256_xor_si256(
                        _mm256_shuffle_epi8(lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 6u * kVecBytes + vo))),
                        _mm256_shuffle_epi8(hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                                    col_p + 7u * kVecBytes + vo))));
                    a2[v] = _mm256_xor_si256(a2[v], p1);
                    a3[v] = _mm256_xor_si256(a3[v], p1);
                }
            }
            {
                const NibblePair* ep = &tbl_base[tw16.k1];
                AVX2_PIN_PTR(ep);
                const __m256i lo = bcast_16b_aligned(ep->lo);
                const __m256i hi = bcast_16b_aligned(ep->hi);
                for (int v = 0; v < NV; ++v) {
                    const size_t vo = static_cast<size_t>(v) * 32u;
                    a0[v] = _mm256_xor_si256(
                        a0[v], _mm256_xor_si256(
                                   _mm256_shuffle_epi8(
                                       lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 2u * kVecBytes + vo))),
                                   _mm256_shuffle_epi8(
                                       hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 3u * kVecBytes + vo)))));
                    a2[v] = _mm256_xor_si256(
                        a2[v], _mm256_xor_si256(
                                   _mm256_shuffle_epi8(
                                       lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 8u * kVecBytes + vo))),
                                   _mm256_shuffle_epi8(
                                       hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 9u * kVecBytes + vo)))));
                }
            }
            if (tw16.k2 != 0u) {
                const NibblePair* ep = &tbl_base[tw16.k2];
                AVX2_PIN_PTR(ep);
                const __m256i lo = bcast_16b_aligned(ep->lo);
                const __m256i hi = bcast_16b_aligned(ep->hi);
                for (int v = 0; v < NV; ++v) {
                    const size_t vo = static_cast<size_t>(v) * 32u;
                    a1[v] = _mm256_xor_si256(
                        a1[v], _mm256_xor_si256(
                                   _mm256_shuffle_epi8(
                                       lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 4u * kVecBytes + vo))),
                                   _mm256_shuffle_epi8(
                                       hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 5u * kVecBytes + vo)))));
                    a3[v] = _mm256_xor_si256(
                        a3[v], _mm256_xor_si256(
                                   _mm256_shuffle_epi8(
                                       lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 10u * kVecBytes + vo))),
                                   _mm256_shuffle_epi8(
                                       hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(
                                               col_p + 11u * kVecBytes + vo)))));
                }
            }
            continue;
        }
        const LocalTw32 tw32 = make_local_tw32(c);
        gf32_panel_mac4<NV>(a0, a1, a2, a3, col_p, 0u, tbl_base, tw32.k[0]);
        gf32_panel_mac2<NV>(a0, a2, col_p, 1u, tbl_base, tw32.k[1]);
        gf32_panel_mac2<NV>(a1, a3, col_p, 2u, tbl_base, tw32.k[2]);
        gf32_panel_mac2<NV>(a0, a1, col_p, 3u, tbl_base, tw32.k[3]);
        gf32_panel_mac1<NV>(a0, col_p, 4u, tbl_base, tw32.k[4]);
        gf32_panel_mac1<NV>(a1, col_p, 5u, tbl_base, tw32.k[5]);
        gf32_panel_mac2<NV>(a2, a3, col_p, 6u, tbl_base, tw32.k[6]);
        gf32_panel_mac1<NV>(a2, col_p, 7u, tbl_base, tw32.k[7]);
        gf32_panel_mac1<NV>(a3, col_p, 8u, tbl_base, tw32.k[8]);
    }

    for (int v = 0; v < NV; ++v) {
        const size_t vo = static_cast<size_t>(v) * 32u;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + vo), a0[v]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + vo), a1[v]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + vo), a2[v]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + vo), a3[v]);
    }
}

CHEETAH_NOINLINE void avx2_matmul_gf32_panel_vec(const PlaneRows& dsts,
                                                 uint32_t num_dst,
                                                 const ConstPlaneRows& srcs,
                                                 uint32_t num_src,
                                                 const uint32_t* mat_row_major,
                                                 size_t byte_begin,
                                                 size_t vec_end,
                                                 bool accumulate) noexcept {
    // 16 cols x 18 nibble streams x 64 B = 18,432 B (18.0 KiB, L1d-resident!).
    alignas(32) uint8_t panel[kMat32Batch * 18u * kMat32Strip];
    for (size_t sl = byte_begin; sl < vec_end;) {
        const size_t sl_len = min_sz(kMat32OuterSlab, vec_end - sl);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kMat32Batch, num_src - cb);
            const bool acc_this = accumulate || (cb != 0u);
            const uint8_t* sp0[kMat32Batch];
            const uint8_t* sp1[kMat32Batch];
            const uint8_t* sp2[kMat32Batch];
            const uint8_t* sp3[kMat32Batch];
            uint8_t col_need[kMat32Batch];
            for (uint32_t j = 0u; j < cn; ++j) {
                sp0[j] = pr_const(srcs, 0u, cb + j) + sl;
                sp1[j] = pr_const(srcs, 1u, cb + j) + sl;
                sp2[j] = pr_const(srcs, 2u, cb + j) + sl;
                sp3[j] = pr_const(srcs, 3u, cb + j) + sl;
                col_need[j] = 0u;
            }
            for (uint32_t r = 0u; r < num_dst; ++r) {
                const uint32_t* mr = mat_row_major + static_cast<size_t>(r) * num_src + cb;
                for (uint32_t j = 0u; j < cn; ++j) {
                    const uint32_t c = mr[j];
                    if (c <= 1u) continue;
                    const uint8_t req = ((c >> 16u) != 0u) ? uint8_t{3u}
                                        : ((c >> 8u) != 0u) ? uint8_t{2u}
                                                            : uint8_t{1u};
                    if (req > col_need[j]) col_need[j] = req;
                }
            }
            for (size_t st = 0u; st < sl_len;) {
                const size_t strip_len = min_sz(kMat32Strip, sl_len - st);
                const size_t dst_off = sl + st;
                if (strip_len == 64u) {
                    avx2_presplit_gf32_panel<2>(panel, sp0, sp1, sp2, sp3, col_need, cn, st);
                    for (uint32_t r = 0u; r < num_dst; ++r) {
                        avx2_matmul_gf32_row_strip<2>(
                            pr_mut(dsts, 0u, r) + dst_off, pr_mut(dsts, 1u, r) + dst_off,
                            pr_mut(dsts, 2u, r) + dst_off, pr_mut(dsts, 3u, r) + dst_off, panel,
                            sp0, sp1, sp2, sp3, mat_row_major + static_cast<size_t>(r) * num_src +
                                                    cb,
                            cn, st, acc_this);
                    }
                } else {
                    avx2_presplit_gf32_panel<1>(panel, sp0, sp1, sp2, sp3, col_need, cn, st);
                    for (uint32_t r = 0u; r < num_dst; ++r) {
                        avx2_matmul_gf32_row_strip<1>(
                            pr_mut(dsts, 0u, r) + dst_off, pr_mut(dsts, 1u, r) + dst_off,
                            pr_mut(dsts, 2u, r) + dst_off, pr_mut(dsts, 3u, r) + dst_off, panel,
                            sp0, sp1, sp2, sp3, mat_row_major + static_cast<size_t>(r) * num_src +
                                                    cb,
                            cn, st, acc_this);
                    }
                }
                st += strip_len;
            }
            cb += cn;
        }
        sl += sl_len;
    }
}

CHEETAH_NOINLINE_NOVEC void avx2_matmul_gf32_scalar_tail(const PlaneRows& dsts,
                                                         uint32_t num_dst,
                                                         const ConstPlaneRows& srcs,
                                                         uint32_t num_src,
                                                         const uint32_t* mat_row_major,
                                                         size_t tail_begin,
                                                         size_t byte_end,
                                                         bool accumulate) noexcept {
    for (uint32_t r = 0u; r < num_dst; ++r) {
        uint8_t* d0 = pr_mut(dsts, 0u, r);
        uint8_t* d1 = pr_mut(dsts, 1u, r);
        uint8_t* d2 = pr_mut(dsts, 2u, r);
        uint8_t* d3 = pr_mut(dsts, 3u, r);
        const uint32_t* mr = mat_row_major + static_cast<size_t>(r) * num_src;
        for (size_t pos = tail_begin; pos < byte_end; ++pos) {
            uint32_t acc = accumulate ? local_gf32_pack4(d0[pos], d1[pos], d2[pos], d3[pos]) : 0u;
            for (uint32_t j = 0u; j < num_src; ++j) {
                const uint32_t c = mr[j];
                if (c != 0u) {
                    const uint32_t xv = local_gf32_pack4(
                        pr_const(srcs, 0u, j)[pos], pr_const(srcs, 1u, j)[pos],
                        pr_const(srcs, 2u, j)[pos], pr_const(srcs, 3u, j)[pos]);
                    acc ^= gf32_mul_lut(xv, c);
                }
            }
            d0[pos] = static_cast<uint8_t>(acc & 0xFFu);
            d1[pos] = static_cast<uint8_t>((acc >> 8u) & 0xFFu);
            d2[pos] = static_cast<uint8_t>((acc >> 16u) & 0xFFu);
            d3[pos] = static_cast<uint8_t>(acc >> 24u);
        }
    }
}

CHEETAH_NOINLINE void avx2_mul_add_gf32_hoisted_vec(uint8_t* CHEETAH_RESTRICT d0,
                                                    uint8_t* CHEETAH_RESTRICT d1,
                                                    uint8_t* CHEETAH_RESTRICT d2,
                                                    uint8_t* CHEETAH_RESTRICT d3,
                                                    const uint8_t* CHEETAH_RESTRICT s0,
                                                    const uint8_t* CHEETAH_RESTRICT s1,
                                                    const uint8_t* CHEETAH_RESTRICT s2,
                                                    const uint8_t* CHEETAH_RESTRICT s3,
                                                    LocalTw32 tw,
                                                    size_t vec_bytes) noexcept {
    if (vec_bytes == 0u) return;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    // Pass M0 (tw.k[0..2] hoisted in 6 YMMs -> <= 13/16 YMMs, 0 spills):
    {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[0]].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[0]].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[1]].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[1]].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[2]].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[2]].hi);
        for (size_t i = 0u; i < vec_bytes; i += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
            const __m256i lo_a = _mm256_and_si256(x0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
            const __m256i lo_b = _mm256_and_si256(x1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i m_lo = _mm256_xor_si256(p0, p1);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d0 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)),
                                 m_lo));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d2 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)),
                                 m_lo));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            const __m256i m_hi = _mm256_xor_si256(p0, p2);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d1 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)),
                                 m_hi));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d3 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)),
                                 m_hi));
        }
    }
    // Pass M1 (tw.k[3..5] hoisted in 6 YMMs -> <= 13/16 YMMs, 0 spills):
    {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[3]].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[3]].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[4]].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[4]].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[5]].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[5]].hi);
        for (size_t i = 0u; i < vec_bytes; i += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i));
            const __m256i lo_a = _mm256_and_si256(x0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i));
            const __m256i lo_b = _mm256_and_si256(x1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d0 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)),
                                 _mm256_xor_si256(p0, p1)));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d1 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)),
                                 _mm256_xor_si256(p0, p2)));
        }
    }
    // Pass M2 (tw.k[6..8] hoisted in 6 YMMs -> <= 13/16 YMMs, 0 spills):
    {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[6]].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[6]].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[7]].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[7]].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[8]].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k[8]].hi);
        for (size_t i = 0u; i < vec_bytes; i += 32u) {
            const __m256i x0 =
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i)));
            const __m256i lo_a = _mm256_and_si256(x0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i x1 =
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i)));
            const __m256i lo_b = _mm256_and_si256(x1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d2 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)),
                                 _mm256_xor_si256(p0, p1)));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d3 + i),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)),
                                 _mm256_xor_si256(p0, p2)));
        }
    }
}

CHEETAH_NOINLINE void avx2_matmul_gf32_m1_vec(uint8_t* d0,
                                              uint8_t* d1,
                                              uint8_t* d2,
                                              uint8_t* d3,
                                              const ConstPlaneRows& srcs,
                                              uint32_t num_src,
                                              const uint32_t* mat_row,
                                              size_t byte_begin,
                                              size_t vec_end,
                                              bool accumulate) noexcept {
    for (size_t sl = byte_begin; sl < vec_end;) {
        const size_t sl_len = min_sz(kMat32OuterSlab, vec_end - sl);
        uint8_t* dst0 = d0 + sl;
        uint8_t* dst1 = d1 + sl;
        uint8_t* dst2 = d2 + sl;
        uint8_t* dst3 = d3 + sl;
        if (!accumulate) {
            std::memset(dst0, 0, sl_len);
            std::memset(dst1, 0, sl_len);
            std::memset(dst2, 0, sl_len);
            std::memset(dst3, 0, sl_len);
        }
        for (uint32_t j = 0u; j < num_src; ++j) {
            const uint32_t c = mat_row[j];
            if (c == 0u) continue;
            const uint8_t* s0 = pr_const(srcs, 0u, j) + sl;
            const uint8_t* s1 = pr_const(srcs, 1u, j) + sl;
            const uint8_t* s2 = pr_const(srcs, 2u, j) + sl;
            const uint8_t* s3 = pr_const(srcs, 3u, j) + sl;
            if (c == 1u) {
                avx2_xor_buf(dst0, s0, sl_len);
                avx2_xor_buf(dst1, s1, sl_len);
                avx2_xor_buf(dst2, s2, sl_len);
                avx2_xor_buf(dst3, s3, sl_len);
            } else if ((c >> 8u) == 0u) {
                const uint8_t c8 = static_cast<uint8_t>(c);
                avx2_mul_add_gf8(dst0, s0, c8, sl_len);
                avx2_mul_add_gf8(dst1, s1, c8, sl_len);
                avx2_mul_add_gf8(dst2, s2, c8, sl_len);
                avx2_mul_add_gf8(dst3, s3, c8, sl_len);
            } else if ((c >> 16u) == 0u) {
                const uint16_t c16 = static_cast<uint16_t>(c);
                avx2_mul_add_gf16(dst0, dst1, s0, s1, c16, sl_len);
                avx2_mul_add_gf16(dst2, dst3, s2, s3, c16, sl_len);
            } else {
                avx2_mul_add_gf32_hoisted_vec(dst0, dst1, dst2, dst3, s0, s1, s2, s3,
                                              make_local_tw32(c), sl_len);
            }
        }
        sl += sl_len;
    }
}

CHEETAH_NOINLINE void avx2_matmul_gf32_xmm16(const PlaneRows& dsts,
                                             uint32_t num_dst,
                                             const ConstPlaneRows& srcs,
                                             uint32_t num_src,
                                             const uint32_t* mat_row_major,
                                             size_t col_off,
                                             bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    for (uint32_t r = 0u; r < num_dst; ++r) {
        uint8_t* d0 = pr_mut(dsts, 0u, r) + col_off;
        uint8_t* d1 = pr_mut(dsts, 1u, r) + col_off;
        uint8_t* d2 = pr_mut(dsts, 2u, r) + col_off;
        uint8_t* d3 = pr_mut(dsts, 3u, r) + col_off;
        __m128i a0 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d0))
                                : _mm_setzero_si128();
        __m128i a1 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d1))
                                : _mm_setzero_si128();
        __m128i a2 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d2))
                                : _mm_setzero_si128();
        __m128i a3 = accumulate ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(d3))
                                : _mm_setzero_si128();
        const uint32_t* mr = mat_row_major + static_cast<size_t>(r) * num_src;
        for (uint32_t j = 0u; j < num_src; ++j) {
            const uint32_t c = mr[j];
            if (c == 0u) continue;
            __m128i x0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr_const(srcs, 0u, j) + col_off));
            __m128i x1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr_const(srcs, 1u, j) + col_off));
            __m128i x2 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr_const(srcs, 2u, j) + col_off));
            __m128i x3 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr_const(srcs, 3u, j) + col_off));
            if (c == 1u) {
                a0 = _mm_xor_si128(a0, x0);
                a1 = _mm_xor_si128(a1, x1);
                a2 = _mm_xor_si128(a2, x2);
                a3 = _mm_xor_si128(a3, x3);
                continue;
            }
            if ((c >> 8u) == 0u) {
                const NibblePair* e = &tbl_base[static_cast<uint8_t>(c)];
                AVX2_PIN_PTR(e);
                const __m128i lo = load_16b_aligned(e->lo);
                const __m128i hi = load_16b_aligned(e->hi);
                a0 = gf8_mul_xor_vec128(a0, x0, lo, hi, mask_0f);
                a1 = gf8_mul_xor_vec128(a1, x1, lo, hi, mask_0f);
                a2 = gf8_mul_xor_vec128(a2, x2, lo, hi, mask_0f);
                a3 = gf8_mul_xor_vec128(a3, x3, lo, hi, mask_0f);
                continue;
            }
            if ((c >> 16u) == 0u) {
                const LocalTw16 tw16 = make_local_tw16(static_cast<uint16_t>(c));
                if (tw16.k0 != 0u) {
                    gf8_mac2_1tbl128(a0, a1, x0, tbl_base, tw16.k0, mask_0f);
                    gf8_mac2_1tbl128(a2, a3, x2, tbl_base, tw16.k0, mask_0f);
                }
                if (tw16.k1 != 0u) {
                    gf8_mac1_1tbl128(a0, x1, tbl_base, tw16.k1, mask_0f);
                    gf8_mac1_1tbl128(a2, x3, tbl_base, tw16.k1, mask_0f);
                }
                if (tw16.k2 != 0u) {
                    gf8_mac1_1tbl128(a1, _mm_xor_si128(x0, x1), tbl_base, tw16.k2, mask_0f);
                    gf8_mac1_1tbl128(a3, _mm_xor_si128(x2, x3), tbl_base, tw16.k2, mask_0f);
                }
                continue;
            }
            const LocalTw32 tw = make_local_tw32(c);
            gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, x0, x1, x2, x3, tw.k, tbl_base, mask_0f);
            x0 = _mm_xor_si128(x0, x2);
            x1 = _mm_xor_si128(x1, x3);
            gf32_mac_hi_m2_128(a2, a3, x0, x1, tw.k, tbl_base, mask_0f);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3), a3);
    }
}

void avx2_matmul_gf32(PlaneRows dsts,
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
                    std::memset(pr_mut(dsts, q, r) + byte_begin, 0, nbytes);
                }
            }
        }
        return;
    }
    const size_t total_bytes = byte_end - byte_begin;
    const size_t vec_bytes = total_bytes & ~size_t{31u};
    if (vec_bytes != 0u) {
        if (num_dst <= 2u) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                avx2_matmul_gf32_m1_vec(pr_mut(dsts, 0u, r), pr_mut(dsts, 1u, r),
                                        pr_mut(dsts, 2u, r), pr_mut(dsts, 3u, r), srcs, num_src,
                                        mat_row_major + static_cast<size_t>(r) * num_src,
                                        byte_begin, byte_begin + vec_bytes, accumulate);
            }
        } else {
            avx2_matmul_gf32_panel_vec(dsts, num_dst, srcs, num_src, mat_row_major, byte_begin,
                                       byte_begin + vec_bytes, accumulate);
        }
    }
    size_t rem_begin = byte_begin + vec_bytes;
    if (byte_end - rem_begin >= 16u) {
        avx2_matmul_gf32_xmm16(dsts, num_dst, srcs, num_src, mat_row_major, rem_begin, accumulate);
        rem_begin += 16u;
    }
    if (rem_begin < byte_end) {
        avx2_matmul_gf32_scalar_tail(dsts, num_dst, srcs, num_src, mat_row_major, rem_begin,
                                     byte_end, accumulate);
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
    while (st - lo_i + 1 >= 3) {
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
        uint32_t del2[kMaxFftDim32];
        uint32_t del1[kMaxFftDim32];
        uint32_t del0[kMaxFftDim32];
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
            avx2_gf8_r8_fwd_group(p0 + static_cast<size_t>(base) * row_stride + sb, row_stride,
                                  stride_rows, row_step, tw7, len);
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur2 ^= del2[k];
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st -= 3;
    }
    if (st - lo_i + 1 == 2) {
        const uint32_t s0 = static_cast<uint32_t>(lo_i);
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 2u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint8_t d_l1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del1[kMaxFftDim32];
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint8_t tw02 = static_cast<uint8_t>(cur1);
            const uint8_t tw01 = static_cast<uint8_t>(cur0);
            const uint8_t tw23 = static_cast<uint8_t>(tw01 ^ d_l1);
            avx2_gf8_r4_fwd_group(p0 + static_cast<size_t>(base) * row_stride + sb, row_stride,
                                  stride_rows, row_step, len, tw02, tw01, tw23);
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
    } else if (st == lo_i) {
        const uint32_t s0 = static_cast<uint32_t>(lo_i);
        const uint32_t half = uint32_t{1u} << s0;
        const uint32_t step = half << 1u;
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint8_t w = static_cast<uint8_t>(cur0);
            for (uint32_t j = 0u; j < half; ++j) {
                avx2_bfly_r2_fwd_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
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
    while (st + 2u <= st_hi) {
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
        uint32_t del2[kMaxFftDim32];
        uint32_t del1[kMaxFftDim32];
        uint32_t del0[kMaxFftDim32];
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
            avx2_gf8_r8_inv_group(p0 + static_cast<size_t>(base) * row_stride + sb, row_stride,
                                  stride_rows, row_step, tw7, len);
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur2 ^= del2[k];
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
        st += 3u;
    }
    if (st + 1u == st_hi) {
        const uint32_t s0 = st;
        const uint32_t stride_rows = uint32_t{1u} << s0;
        const uint32_t group_rows = stride_rows << 2u;
        const size_t row_step = static_cast<size_t>(stride_rows) * row_stride;
        const uint8_t d_l1 = static_cast<uint8_t>(kLocalTower.s_basis[s0][s0 + 1u]);
        uint32_t cur1 = eval_s_32(s0 + 1u, shift32);
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del1[kMaxFftDim32];
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint8_t tw02 = static_cast<uint8_t>(cur1);
            const uint8_t tw01 = static_cast<uint8_t>(cur0);
            const uint8_t tw23 = static_cast<uint8_t>(tw01 ^ d_l1);
            avx2_gf8_r4_inv_group(p0 + static_cast<size_t>(base) * row_stride + sb, row_stride,
                                  stride_rows, row_step, len, tw02, tw01, tw23);
            if (num_rows - base > group_rows) {
                const uint32_t k = ctz32_local(g + 1u);
                cur1 ^= del1[k];
                cur0 ^= del0[k];
            }
        }
    } else if (st == st_hi) {
        const uint32_t s0 = st;
        const uint32_t half = uint32_t{1u} << s0;
        const uint32_t step = half << 1u;
        uint32_t cur0 = eval_s_32(s0, shift32);
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint8_t w = static_cast<uint8_t>(cur0);
            for (uint32_t j = 0u; j < half; ++j) {
                avx2_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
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
        uint32_t del1[kMaxFftDim32];
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint16_t tw02 = static_cast<uint16_t>(cur1);
            const uint16_t tw01 = static_cast<uint16_t>(cur0);
            const uint16_t tw23 = static_cast<uint16_t>(tw01 ^ d_l1);
            const size_t boff = static_cast<size_t>(base) * row_stride + sb;
            avx2_gf16_r4_fwd_group(p0 + boff, p1 + boff, row_stride, stride_rows, row_step, tw02,
                                   tw01, tw23, len);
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
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint16_t w = static_cast<uint16_t>(cur0);
            if ((w >> 8u) == 0u) {
                const uint8_t w8 = static_cast<uint8_t>(w);
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t ox = static_cast<size_t>(base + j) * row_stride + sb;
                    const size_t oy = static_cast<size_t>(base + j + half) * row_stride + sb;
                    avx2_bfly_r2_fwd_gf8(p0 + ox, p0 + oy, w8, len);
                    avx2_bfly_r2_fwd_gf8(p1 + ox, p1 + oy, w8, len);
                }
            } else {
                const LocalTw16 tw = make_local_tw16(w);
                const size_t boff = static_cast<size_t>(base) * row_stride + sb;
                const size_t hstep = static_cast<size_t>(half) * row_stride;
                avx2_bfly_r2_fwd_gf16_rows(p0 + boff, p1 + boff, p0 + boff + hstep,
                                           p1 + boff + hstep, row_stride, half, tw, len);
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
        uint32_t del1[kMaxFftDim32];
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0 + 1u, s0 + 2u, del1);
        init_ctz_deltas(s0, s0 + 2u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += group_rows, ++g) {
            const uint16_t tw02 = static_cast<uint16_t>(cur1);
            const uint16_t tw01 = static_cast<uint16_t>(cur0);
            const uint16_t tw23 = static_cast<uint16_t>(tw01 ^ d_l1);
            const size_t boff = static_cast<size_t>(base) * row_stride + sb;
            avx2_gf16_r4_inv_group(p0 + boff, p1 + boff, row_stride, stride_rows, row_step, tw02,
                                   tw01, tw23, len);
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
        uint32_t del0[kMaxFftDim32];
        init_ctz_deltas(s0, s0 + 1u, del0);
        for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
            const uint16_t w = static_cast<uint16_t>(cur0);
            if ((w >> 8u) == 0u) {
                const uint8_t w8 = static_cast<uint8_t>(w);
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t ox = static_cast<size_t>(base + j) * row_stride + sb;
                    const size_t oy = static_cast<size_t>(base + j + half) * row_stride + sb;
                    avx2_bfly_r2_inv_gf8(p0 + ox, p0 + oy, w8, len);
                    avx2_bfly_r2_inv_gf8(p1 + ox, p1 + oy, w8, len);
                }
            } else {
                const LocalTw16 tw = make_local_tw16(w);
                const size_t boff = static_cast<size_t>(base) * row_stride + sb;
                const size_t hstep = static_cast<size_t>(half) * row_stride;
                avx2_bfly_r2_inv_gf16_rows(p0 + boff, p1 + boff, p0 + boff + hstep,
                                           p1 + boff + hstep, row_stride, half, tw, len);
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
    uint32_t del0[kMaxFftDim32];
    init_ctz_deltas(st, st + 1u, del0);
    for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
        const uint32_t w = cur0;
        if ((w >> 8u) == 0u) {
            const uint8_t w8 = static_cast<uint8_t>(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    avx2_bfly_r2_fwd_gf8(slab.p[q] + ox, slab.p[q] + oy, w8, len);
                }
            }
        } else if ((w >> 16u) == 0u) {
            const LocalTw16 tw16 = make_local_tw16(static_cast<uint16_t>(w));
            const size_t boff = static_cast<size_t>(base) * slab.row_stride + sb;
            const size_t hstep = static_cast<size_t>(half) * slab.row_stride;
            avx2_bfly_r2_fwd_gf16_rows(slab.p[0] + boff, slab.p[1] + boff,
                                       slab.p[0] + boff + hstep, slab.p[1] + boff + hstep,
                                       slab.row_stride, half, tw16, len);
            avx2_bfly_r2_fwd_gf16_rows(slab.p[2] + boff, slab.p[3] + boff,
                                       slab.p[2] + boff + hstep, slab.p[3] + boff + hstep,
                                       slab.row_stride, half, tw16, len);
        } else {
            const LocalTw32 tw = make_local_tw32(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                avx2_bfly_r2_fwd_gf32_general_slab(slab, ox, slab, oy, &tw, w, len);
            }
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
    uint32_t del0[kMaxFftDim32];
    init_ctz_deltas(st, st + 1u, del0);
    for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
        const uint32_t w = cur0;
        if ((w >> 8u) == 0u) {
            const uint8_t w8 = static_cast<uint8_t>(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    avx2_bfly_r2_inv_gf8(slab.p[q] + ox, slab.p[q] + oy, w8, len);
                }
            }
        } else if ((w >> 16u) == 0u) {
            const LocalTw16 tw16 = make_local_tw16(static_cast<uint16_t>(w));
            const size_t boff = static_cast<size_t>(base) * slab.row_stride + sb;
            const size_t hstep = static_cast<size_t>(half) * slab.row_stride;
            avx2_bfly_r2_inv_gf16_rows(slab.p[0] + boff, slab.p[1] + boff,
                                       slab.p[0] + boff + hstep, slab.p[1] + boff + hstep,
                                       slab.row_stride, half, tw16, len);
            avx2_bfly_r2_inv_gf16_rows(slab.p[2] + boff, slab.p[3] + boff,
                                       slab.p[2] + boff + hstep, slab.p[3] + boff + hstep,
                                       slab.row_stride, half, tw16, len);
        } else {
            const LocalTw32 tw = make_local_tw32(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                avx2_bfly_r2_inv_gf32_general_slab(slab, ox, slab, oy, &tw, w, len);
            }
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
    gf8_stages_fwd_slab(p0, row_stride, uint32_t{1u} << log_n, 0u, log_n - 1u,
                        static_cast<uint32_t>(shift), sb, len);
}

void ifft_gf8_slab(uint8_t* p0,
                   size_t row_stride,
                   uint32_t log_n,
                   uint8_t shift,
                   size_t sb,
                   size_t len) noexcept {
    if (log_n == 0u) return;
    gf8_stages_inv_slab(p0, row_stride, uint32_t{1u} << log_n, 0u, log_n - 1u,
                        static_cast<uint32_t>(shift), sb, len);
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
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_pair{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_pair{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        fft_gf16_slab(lo_pair, log_n, sh16, sb, len);
        fft_gf16_slab(hi_pair, log_n, sh16, sb, len);
        return;
    }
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
        if ((sub_shift16 >> 16u) == 0u) {
            const PlaneSlab sub = slab_off(slab, blk16);
            const uint16_t sh16 = static_cast<uint16_t>(sub_shift16);
            const PlaneSlab lo_pair{{sub.p[0], sub.p[1], nullptr, nullptr}, sub.row_stride};
            const PlaneSlab hi_pair{{sub.p[2], sub.p[3], nullptr, nullptr}, sub.row_stride};
            fft_gf16_slab(lo_pair, mid_dim, sh16, sb, len);
            fft_gf16_slab(hi_pair, mid_dim, sh16, sb, len);
            continue;
        }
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
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_pair{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_pair{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        ifft_gf16_slab(lo_pair, log_n, sh16, sb, len);
        ifft_gf16_slab(hi_pair, log_n, sh16, sb, len);
        return;
    }
    if (log_n <= 8u) {
        phi32_stage_range_inv_slab(slab, log_n, 0u, log_n - 1u, shift, sb, len);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t mid_dim = (log_n < 16u) ? log_n : 16u;
    const uint32_t blk16_step = uint32_t{1u} << mid_dim;
    for (uint32_t blk16 = 0u; blk16 < n; blk16 += blk16_step) {
        const uint32_t sub_shift16 = shift ^ local_omega32(blk16);
        if ((sub_shift16 >> 16u) == 0u) {
            const PlaneSlab sub = slab_off(slab, blk16);
            const uint16_t sh16 = static_cast<uint16_t>(sub_shift16);
            const PlaneSlab lo_pair{{sub.p[0], sub.p[1], nullptr, nullptr}, sub.row_stride};
            const PlaneSlab hi_pair{{sub.p[2], sub.p[3], nullptr, nullptr}, sub.row_stride};
            ifft_gf16_slab(lo_pair, mid_dim, sh16, sb, len);
            ifft_gf16_slab(hi_pair, mid_dim, sh16, sb, len);
            continue;
        }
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

void avx2_fft_gf8(uint8_t* p0,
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

void avx2_ifft_gf8(uint8_t* p0,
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

void avx2_fft_gf16(PlaneSlab slab,
                   uint32_t log_n,
                   uint16_t shift,
                   size_t byte_begin,
                   size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 2u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        fft_gf16_slab(slab, log_n, shift, sb, len);
        sb += len;
    }
}

void avx2_ifft_gf16(PlaneSlab slab,
                    uint32_t log_n,
                    uint16_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 2u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        ifft_gf16_slab(slab, log_n, shift, sb, len);
        sb += len;
    }
}

void avx2_fft_gf32(PlaneSlab slab,
                   uint32_t log_n,
                   uint32_t shift,
                   size_t byte_begin,
                   size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_pair{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_pair{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        avx2_fft_gf16(lo_pair, log_n, sh16, byte_begin, byte_end);
        avx2_fft_gf16(hi_pair, log_n, sh16, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 4u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        fft_gf32_slab(slab, log_n, shift, sb, len);
        sb += len;
    }
}

void avx2_ifft_gf32(PlaneSlab slab,
                    uint32_t log_n,
                    uint32_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_pair{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_pair{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        avx2_ifft_gf16(lo_pair, log_n, sh16, byte_begin, byte_end);
        avx2_ifft_gf16(hi_pair, log_n, sh16, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 4u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        ifft_gf32_slab(slab, log_n, shift, sb, len);
        sb += len;
    }
}

// ============================================================================
// 6. Input-Pruned Inverse LCH / PhiLCH Transforms (Zero-Subtree + Dense Handoff)
// ============================================================================

CHEETAH_FORCE_INLINE uint32_t count_active_range(uint32_t base,
                                                 uint32_t count,
                                                 uint32_t valid_count,
                                                 const uint8_t* active_mask) noexcept {
    if (base >= valid_count) return 0u;
    const uint32_t lim = min_u32(count, valid_count - base);
    if (active_mask == nullptr) return lim;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < lim; ++i) {
        cnt += (active_mask[base + i] != 0u) ? 1u : 0u;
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
                std::memset(p0 + static_cast<size_t>(base + i) * row_stride + sb, 0, len);
            }
        }
    }
    for (uint32_t i = lim; i < count; ++i) {
        std::memset(p0 + static_cast<size_t>(base + i) * row_stride + sb, 0, len);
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
                std::memset(slab.p[0] + off, 0, len);
                std::memset(slab.p[1] + off, 0, len);
            }
        }
    }
    for (uint32_t i = lim; i < count; ++i) {
        const size_t off = static_cast<size_t>(base + i) * slab.row_stride + sb;
        std::memset(slab.p[0] + off, 0, len);
        std::memset(slab.p[1] + off, 0, len);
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
                for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + off, 0, len);
            }
        }
    }
    for (uint32_t i = lim; i < count; ++i) {
        const size_t off = static_cast<size_t>(base + i) * slab.row_stride + sb;
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + off, 0, len);
    }
}

CHEETAH_FORCE_INLINE bool can_promote_pruned(uint32_t base,
                                             uint32_t log_n,
                                             uint32_t valid_count,
                                             uint32_t cnt,
                                             uint32_t lo_cnt,
                                             uint32_t hi_cnt) noexcept {
    if (log_n < 4u) return false;
    const uint32_t n = uint32_t{1u} << log_n;
    if ((cnt << 2u) < n) return false;
    const uint32_t half = n >> 1u;
    if (n > 256u && base < valid_count && (valid_count - base) < n &&
        (valid_count - base) < (n - (n >> 3u))) {
        return false;
    }
    const bool one_full = (lo_cnt == half || hi_cnt == half);
    const uint32_t min_half = (one_full && n > 256u) ? ((half * 3u) >> 2u) : (half >> 3u);
    return lo_cnt >= min_half && hi_cnt >= min_half;
}

void ifft_pruned_gf8_rec(uint8_t* p0,
                         size_t row_stride,
                         uint32_t base,
                         uint32_t log_n,
                         uint8_t shift,
                         uint32_t valid_count,
                         const uint8_t* active_mask,
                         uint32_t cnt,
                         size_t sb,
                         size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (cnt == n) {
        ifft_gf8_slab(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
                      len);
        return;
    }
    const uint32_t half = n >> 1u;
    const uint32_t st = log_n - 1u;
    const uint32_t lo_cnt = (valid_count <= base + half)
                                ? cnt
                                : count_active_range(base, half, valid_count, active_mask);
    const uint32_t hi_cnt = cnt - lo_cnt;
    if (can_promote_pruned(base, log_n, valid_count, cnt, lo_cnt, hi_cnt)) {
        zero_inactive_rows_gf8(p0, row_stride, base, n, valid_count, active_mask, sb, len);
        ifft_gf8_slab(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
                      len);
        return;
    }
    if (lo_cnt != 0u) {
        ifft_pruned_gf8_rec(p0, row_stride, base, st, shift, valid_count, active_mask, lo_cnt, sb,
                            len);
    }
    if (hi_cnt != 0u) {
        ifft_pruned_gf8_rec(
            p0, row_stride, base + half, st,
            static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st])), valid_count,
            active_mask, hi_cnt, sb, len);
    }
    const uint8_t w = static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (lo_cnt != 0u && hi_cnt == 0u) {
        for (uint32_t j = 0u; j < half; ++j) {
            avx2_r2_inv_zero_hi_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                    p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w,
                                    len);
        }
    } else if (lo_cnt == 0u && hi_cnt != 0u) {
        for (uint32_t j = 0u; j < half; ++j) {
            avx2_scale_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                           p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            avx2_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                 p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w,
                                 len);
        }
    }
}

void avx2_ifft_pruned_gf8(uint8_t* p0,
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
    if (log_n == 0u) {
        if (vc == 0u || (active_mask != nullptr && active_mask[0] == 0u)) {
            std::memset(p0 + byte_begin, 0, byte_end - byte_begin);
        }
        return;
    }
    const uint32_t half = n >> 1u;
    const uint32_t st = log_n - 1u;
    const uint32_t top_lo = count_active_range(0u, half, vc, active_mask);
    const uint32_t top_hi = (vc <= half) ? 0u : count_active_range(half, half, vc, active_mask);
    const uint32_t top_cnt = top_lo + top_hi;
    if (top_cnt == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            std::memset(p0 + static_cast<size_t>(r) * row_stride + byte_begin, 0, nbytes);
        }
        return;
    }
    if (top_cnt == n) {
        avx2_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 1u);
    if (can_promote_pruned(0u, log_n, vc, top_cnt, top_lo, top_hi)) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            zero_inactive_rows_gf8(p0, row_stride, 0u, n, vc, active_mask, sb, len);
            ifft_gf8_slab(p0, row_stride, log_n, shift, sb, len);
            sb += len;
        }
        return;
    }
    const uint8_t hi_shift =
        static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st]));
    const uint8_t w = static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (top_lo != 0u) {
            ifft_pruned_gf8_rec(p0, row_stride, 0u, st, shift, vc, active_mask, top_lo, sb, len);
        }
        if (top_hi != 0u) {
            ifft_pruned_gf8_rec(p0, row_stride, half, st, hi_shift, vc, active_mask, top_hi, sb,
                                len);
        }
        if (top_lo != 0u && top_hi == 0u) {
            for (uint32_t j = 0u; j < half; ++j) {
                avx2_r2_inv_zero_hi_gf8(p0 + static_cast<size_t>(j) * row_stride + sb,
                                        p0 + static_cast<size_t>(j + half) * row_stride + sb, w,
                                        len);
            }
        } else if (top_lo == 0u && top_hi != 0u) {
            for (uint32_t j = 0u; j < half; ++j) {
                avx2_scale_gf8(p0 + static_cast<size_t>(j) * row_stride + sb,
                               p0 + static_cast<size_t>(j + half) * row_stride + sb, w, len);
            }
        } else {
            for (uint32_t j = 0u; j < half; ++j) {
                avx2_bfly_r2_inv_gf8(p0 + static_cast<size_t>(j) * row_stride + sb,
                                     p0 + static_cast<size_t>(j + half) * row_stride + sb, w, len);
            }
        }
        sb += len;
    }
}

void ifft_pruned_gf16_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint16_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t cnt,
                          size_t sb,
                          size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (cnt == n) {
        ifft_gf16_slab(slab_off(slab, base), log_n, shift, sb, len);
        return;
    }
    const uint32_t half = n >> 1u;
    const uint32_t st = log_n - 1u;
    const uint32_t lo_cnt = (valid_count <= base + half)
                                ? cnt
                                : count_active_range(base, half, valid_count, active_mask);
    const uint32_t hi_cnt = cnt - lo_cnt;
    if (can_promote_pruned(base, log_n, valid_count, cnt, lo_cnt, hi_cnt)) {
        zero_inactive_rows_gf16(slab, base, n, valid_count, active_mask, sb, len);
        ifft_gf16_slab(slab_off(slab, base), log_n, shift, sb, len);
        return;
    }
    if (lo_cnt != 0u) {
        ifft_pruned_gf16_rec(slab, base, st, shift, valid_count, active_mask, lo_cnt, sb, len);
    }
    if (hi_cnt != 0u) {
        ifft_pruned_gf16_rec(
            slab, base + half, st,
            static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st])),
            valid_count, active_mask, hi_cnt, sb, len);
    }
    const uint16_t w = static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (lo_cnt != 0u && hi_cnt == 0u) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx2_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                     slab.p[1] + oy, w, len);
        }
    } else if (lo_cnt == 0u && hi_cnt != 0u) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx2_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                            len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx2_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                  w, len);
        }
    }
}

void avx2_ifft_pruned_gf16(PlaneSlab slab,
                           uint32_t log_n,
                           uint16_t shift,
                           uint32_t valid_count,
                           const uint8_t* active_mask,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (log_n > 16u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    if (log_n == 0u) {
        if (vc == 0u || (active_mask != nullptr && active_mask[0] == 0u)) {
            const size_t nbytes = byte_end - byte_begin;
            std::memset(slab.p[0] + byte_begin, 0, nbytes);
            std::memset(slab.p[1] + byte_begin, 0, nbytes);
        }
        return;
    }
    const uint32_t half = n >> 1u;
    const uint32_t st = log_n - 1u;
    const uint32_t top_lo = count_active_range(0u, half, vc, active_mask);
    const uint32_t top_hi = (vc <= half) ? 0u : count_active_range(half, half, vc, active_mask);
    const uint32_t top_cnt = top_lo + top_hi;
    if (top_cnt == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            std::memset(slab.p[0] + off, 0, nbytes);
            std::memset(slab.p[1] + off, 0, nbytes);
        }
        return;
    }
    if (top_cnt == n) {
        avx2_ifft_gf16(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 2u);
    if (can_promote_pruned(0u, log_n, vc, top_cnt, top_lo, top_hi)) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            zero_inactive_rows_gf16(slab, 0u, n, vc, active_mask, sb, len);
            ifft_gf16_slab(slab, log_n, shift, sb, len);
            sb += len;
        }
        return;
    }
    const uint16_t hi_shift =
        static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st]));
    const uint16_t w = static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (top_lo != 0u) {
            ifft_pruned_gf16_rec(slab, 0u, st, shift, vc, active_mask, top_lo, sb, len);
        }
        if (top_hi != 0u) {
            ifft_pruned_gf16_rec(slab, half, st, hi_shift, vc, active_mask, top_hi, sb, len);
        }
        if (top_lo != 0u && top_hi == 0u) {
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(j + half) * slab.row_stride + sb;
                avx2_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                         slab.p[1] + oy, w, len);
            }
        } else if (top_lo == 0u && top_hi != 0u) {
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(j + half) * slab.row_stride + sb;
                avx2_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                                len);
            }
        } else {
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(j + half) * slab.row_stride + sb;
                avx2_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                      slab.p[1] + oy, w, len);
            }
        }
        sb += len;
    }
}

void ifft_pruned_gf32_rec(const PlaneSlab& slab,
                          uint32_t base,
                          uint32_t log_n,
                          uint32_t shift,
                          uint32_t valid_count,
                          const uint8_t* active_mask,
                          uint32_t cnt,
                          size_t sb,
                          size_t len) noexcept {
    if (log_n == 0u) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (cnt == n) {
        ifft_gf32_slab(slab_off(slab, base), log_n, shift, sb, len);
        return;
    }
    const uint32_t half = n >> 1u;
    const uint32_t st = log_n - 1u;
    const uint32_t lo_cnt = (valid_count <= base + half)
                                ? cnt
                                : count_active_range(base, half, valid_count, active_mask);
    const uint32_t hi_cnt = cnt - lo_cnt;
    if (can_promote_pruned(base, log_n, valid_count, cnt, lo_cnt, hi_cnt)) {
        zero_inactive_rows_gf32(slab, base, n, valid_count, active_mask, sb, len);
        ifft_gf32_slab(slab_off(slab, base), log_n, shift, sb, len);
        return;
    }
    if (lo_cnt != 0u) {
        ifft_pruned_gf32_rec(slab, base, st, shift, valid_count, active_mask, lo_cnt, sb, len);
    }
    if (hi_cnt != 0u) {
        ifft_pruned_gf32_rec(slab, base + half, st, shift ^ kLocalTower.basis[st], valid_count,
                             active_mask, hi_cnt, sb, len);
    }
    const uint32_t w = eval_s_32(st, shift);
    if (lo_cnt != 0u && hi_cnt == 0u) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx2_r2_inv_zero_hi_gf32_slab(slab, ox, oy, w, len);
        }
    } else if (lo_cnt == 0u && hi_cnt != 0u) {
        const ConstPlaneSlab cslab = as_cslab(slab);
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx2_scale_gf32_slab(slab, ox, cslab, oy, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            avx2_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
        }
    }
}

void avx2_ifft_pruned_gf32(PlaneSlab slab,
                           uint32_t log_n,
                           uint32_t shift,
                           uint32_t valid_count,
                           const uint8_t* active_mask,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (log_n > kMaxFftDim32 || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    if (log_n == 0u) {
        if (vc == 0u || (active_mask != nullptr && active_mask[0] == 0u)) {
            const size_t nbytes = byte_end - byte_begin;
            for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + byte_begin, 0, nbytes);
        }
        return;
    }
    const uint32_t half = n >> 1u;
    const uint32_t st = log_n - 1u;
    const uint32_t top_lo = count_active_range(0u, half, vc, active_mask);
    const uint32_t top_hi = (vc <= half) ? 0u : count_active_range(half, half, vc, active_mask);
    const uint32_t top_cnt = top_lo + top_hi;
    if (top_cnt == 0u) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + off, 0, nbytes);
        }
        return;
    }
    if (top_cnt == n) {
        avx2_ifft_gf32(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 4u);
    if (can_promote_pruned(0u, log_n, vc, top_cnt, top_lo, top_hi)) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            zero_inactive_rows_gf32(slab, 0u, n, vc, active_mask, sb, len);
            ifft_gf32_slab(slab, log_n, shift, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t hi_shift = shift ^ kLocalTower.basis[st];
    const uint32_t w = eval_s_32(st, shift);
    const ConstPlaneSlab cslab = as_cslab(slab);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (top_lo != 0u) {
            ifft_pruned_gf32_rec(slab, 0u, st, shift, vc, active_mask, top_lo, sb, len);
        }
        if (top_hi != 0u) {
            ifft_pruned_gf32_rec(slab, half, st, hi_shift, vc, active_mask, top_hi, sb, len);
        }
        if (top_lo != 0u && top_hi == 0u) {
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(j + half) * slab.row_stride + sb;
                avx2_r2_inv_zero_hi_gf32_slab(slab, ox, oy, w, len);
            }
        } else if (top_lo == 0u && top_hi != 0u) {
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(j + half) * slab.row_stride + sb;
                avx2_scale_gf32_slab(slab, ox, cslab, oy, w, len);
            }
        } else {
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(j + half) * slab.row_stride + sb;
                avx2_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
            }
        }
        sb += len;
    }
}

// ============================================================================
// 7a. w^1 Subtree-Skipping Aligned Sub-Coset Output-Pruned FFT
// ============================================================================

void avx2_fft_subcoset_gf8(uint8_t* dst,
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
            if (log_n == 0u) {
                if (dst + sb != src + sb) std::memcpy(dst + sb, src + sb, len);
            } else if (dst != src || dst_stride != src_stride) {
                const uint32_t st = log_n - 1u;
                const uint32_t half = n >> 1u;
                const uint8_t w =
                    static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
                for (uint32_t j = 0u; j < half; ++j) {
                    avx2_bfly_r2_fwd_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                             dst + static_cast<size_t>(j + half) * dst_stride + sb,
                                             src + static_cast<size_t>(j) * src_stride + sb,
                                             src + static_cast<size_t>(j + half) * src_stride + sb,
                                             w, len);
                }
                if (st > 0u) {
                    fft_gf8_slab(dst, dst_stride, st, shift, sb, len);
                    fft_gf8_slab(
                        dst + static_cast<size_t>(half) * dst_stride, dst_stride, st,
                        static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st])),
                        sb, len);
                }
            } else {
                fft_gf8_slab(dst, dst_stride, log_n, shift, sb, len);
            }
            sb += len;
            continue;
        }
        uint8_t cur_shift = shift;
        const uint32_t top_st = log_n - 1u;
        {
            const uint32_t half = uint32_t{1u} << top_st;
            const uint32_t bit = (sub_offset >> top_st) & 1u;
            const uint8_t w = static_cast<uint8_t>(eval_s_32(top_st, cur_shift) ^ bit);
            for (uint32_t j = 0u; j < half; ++j) {
                avx2_r2_lo_only_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                        src + static_cast<size_t>(j) * src_stride + sb,
                                        src + static_cast<size_t>(j + half) * src_stride + sb, w,
                                        len);
            }
            if (bit != 0u) {
                cur_shift =
                    static_cast<uint8_t>(cur_shift ^ static_cast<uint8_t>(kLocalTower.basis[top_st]));
            }
        }
        for (int32_t st = static_cast<int32_t>(top_st) - 1; st >= static_cast<int32_t>(sub_log_n);
             --st) {
            const uint32_t ust = static_cast<uint32_t>(st);
            const uint32_t half = uint32_t{1u} << ust;
            const uint32_t bit = (sub_offset >> ust) & 1u;
            const uint8_t w = static_cast<uint8_t>(eval_s_32(ust, cur_shift) ^ bit);
            for (uint32_t j = 0u; j < half; ++j) {
                uint8_t* lo = dst + static_cast<size_t>(j) * dst_stride + sb;
                const uint8_t* hi = dst + static_cast<size_t>(j + half) * dst_stride + sb;
                avx2_mul_add_gf8(lo, hi, w, len);
            }
            if (bit != 0u) {
                cur_shift =
                    static_cast<uint8_t>(cur_shift ^ static_cast<uint8_t>(kLocalTower.basis[ust]));
            }
        }
        fft_gf8_slab(dst, dst_stride, sub_log_n, cur_shift, sb, len);
        sb += len;
    }
}

void avx2_fft_subcoset_gf16(PlaneSlab dst,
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
            if (log_n == 0u) {
                if (dst.p[0] + sb != src.p[0] + sb) std::memcpy(dst.p[0] + sb, src.p[0] + sb, len);
                if (dst.p[1] + sb != src.p[1] + sb) std::memcpy(dst.p[1] + sb, src.p[1] + sb, len);
            } else if (dst.p[0] != src.p[0] || dst.p[1] != src.p[1] ||
                       dst.row_stride != src.row_stride) {
                const uint32_t st = log_n - 1u;
                const uint32_t half = n >> 1u;
                const uint16_t w =
                    static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t odx = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t ody = static_cast<size_t>(j + half) * dst.row_stride + sb;
                    const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
                    const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
                    avx2_bfly_r2_fwd_oop_gf16(dst.p[0] + odx, dst.p[1] + odx, dst.p[0] + ody,
                                              dst.p[1] + ody, src.p[0] + osx, src.p[1] + osx,
                                              src.p[0] + osy, src.p[1] + osy, w, len);
                }
                if (st > 0u) {
                    fft_gf16_slab(dst, st, shift, sb, len);
                    fft_gf16_slab(
                        slab_off(dst, half), st,
                        static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st])),
                        sb, len);
                }
            } else {
                fft_gf16_slab(dst, log_n, shift, sb, len);
            }
            sb += len;
            continue;
        }
        uint16_t cur_shift = shift;
        const uint32_t top_st = log_n - 1u;
        {
            const uint32_t half = uint32_t{1u} << top_st;
            const uint32_t bit = (sub_offset >> top_st) & 1u;
            const uint16_t w = static_cast<uint16_t>(eval_s_32(top_st, cur_shift) ^ bit);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t od = static_cast<size_t>(j) * dst.row_stride + sb;
                const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
                const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
                avx2_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo,
                                         src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi, w, len);
            }
            if (bit != 0u) {
                cur_shift = static_cast<uint16_t>(
                    cur_shift ^ static_cast<uint16_t>(kLocalTower.basis[top_st]));
            }
        }
        for (int32_t st = static_cast<int32_t>(top_st) - 1; st >= static_cast<int32_t>(sub_log_n);
             --st) {
            const uint32_t ust = static_cast<uint32_t>(st);
            const uint32_t half = uint32_t{1u} << ust;
            const uint32_t bit = (sub_offset >> ust) & 1u;
            const uint16_t w = static_cast<uint16_t>(eval_s_32(ust, cur_shift) ^ bit);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                avx2_mul_add_gf16(dst.p[0] + olo, dst.p[1] + olo, dst.p[0] + ohi, dst.p[1] + ohi,
                                  w, len);
            }
            if (bit != 0u) {
                cur_shift = static_cast<uint16_t>(
                    cur_shift ^ static_cast<uint16_t>(kLocalTower.basis[ust]));
            }
        }
        fft_gf16_slab(dst, sub_log_n, cur_shift, sb, len);
        sb += len;
    }
}

void avx2_fft_subcoset_gf32(PlaneSlab dst,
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
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab dst_lo{{dst.p[0], dst.p[1], nullptr, nullptr}, dst.row_stride};
        const PlaneSlab dst_hi{{dst.p[2], dst.p[3], nullptr, nullptr}, dst.row_stride};
        const ConstPlaneSlab src_lo{{src.p[0], src.p[1], nullptr, nullptr}, src.row_stride};
        const ConstPlaneSlab src_hi{{src.p[2], src.p[3], nullptr, nullptr}, src.row_stride};
        avx2_fft_subcoset_gf16(dst_lo, src_lo, log_n, sub_log_n, sub_offset, sh16, byte_begin,
                               byte_end);
        avx2_fft_subcoset_gf16(dst_hi, src_hi, log_n, sub_log_n, sub_offset, sh16, byte_begin,
                               byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 4u);
    const ConstPlaneSlab dst_as_c = as_cslab(dst);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            if (log_n == 0u) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (dst.p[q] + sb != src.p[q] + sb) {
                        std::memcpy(dst.p[q] + sb, src.p[q] + sb, len);
                    }
                }
            } else if (dst.p[0] != src.p[0] || dst.p[1] != src.p[1] || dst.p[2] != src.p[2] ||
                       dst.p[3] != src.p[3] || dst.row_stride != src.row_stride) {
                const uint32_t st = log_n - 1u;
                const uint32_t half = n >> 1u;
                const uint32_t w = eval_s_32(st, shift);
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t odx = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t ody = static_cast<size_t>(j + half) * dst.row_stride + sb;
                    const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
                    const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
                    avx2_bfly_r2_fwd_oop_gf32_slab(dst, odx, dst, ody, src, osx, osy, w, len);
                }
                if (st > 0u) {
                    fft_gf32_slab(dst, st, shift, sb, len);
                    fft_gf32_slab(slab_off(dst, half), st, shift ^ kLocalTower.basis[st], sb, len);
                }
            } else {
                fft_gf32_slab(dst, log_n, shift, sb, len);
            }
            sb += len;
            continue;
        }
        uint32_t cur_shift = shift;
        const uint32_t top_st = log_n - 1u;
        {
            const uint32_t half = uint32_t{1u} << top_st;
            const uint32_t bit = (sub_offset >> top_st) & 1u;
            const uint32_t w = eval_s_32(top_st, cur_shift) ^ bit;
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t od = static_cast<size_t>(j) * dst.row_stride + sb;
                const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
                const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
                avx2_r2_lo_only_oop_gf32_slab(dst, od, src, olo, ohi, w, len);
            }
            if (bit != 0u) {
                cur_shift ^= kLocalTower.basis[top_st];
            }
        }
        for (int32_t st = static_cast<int32_t>(top_st) - 1; st >= static_cast<int32_t>(sub_log_n);
             --st) {
            const uint32_t ust = static_cast<uint32_t>(st);
            const uint32_t half = uint32_t{1u} << ust;
            const uint32_t bit = (sub_offset >> ust) & 1u;
            const uint32_t w = eval_s_32(ust, cur_shift) ^ bit;
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                avx2_mul_add_gf32_slab(dst, olo, dst_as_c, ohi, w, len);
            }
            if (bit != 0u) {
                cur_shift ^= kLocalTower.basis[ust];
            }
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
            uint8_t* dp = out_targets[k] + sb;
            const uint8_t* sp = src + sb;
            if (dp != sp) std::memcpy(dp, sp, len);
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    if (log_n == 1u) {
        const uint8_t w = static_cast<uint8_t>(eval_s_32(0u, static_cast<uint32_t>(shift)));
        const uint8_t* sx = src + sb;
        const uint8_t* sy = src + src_stride + sb;
        if (t_mid == t_end) {
            avx2_r2_lo_only_oop_gf8(out_targets[t_beg] + sb, sx, sy, w, len);
        } else if (t_mid == t_beg) {
            avx2_r2_lo_only_oop_gf8(out_targets[t_beg] + sb, sx, sy, static_cast<uint8_t>(w ^ 1u),
                                    len);
        } else {
            avx2_bfly_r2_fwd_oop_gf8(out_targets[t_beg] + sb, out_targets[t_mid] + sb, sx, sy, w,
                                     len);
        }
        return;
    }
    const uint32_t lo_t = t_mid - t_beg;
    const uint32_t hi_t = t_end - t_mid;
    const uint32_t min_side = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || (lo_t >= min_side && hi_t >= min_side && cnt >= ((n + 3u) >> 2u))) {
        if (work != src || work_stride != src_stride) {
            const uint8_t w = static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
            for (uint32_t j = 0u; j < half; ++j) {
                avx2_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                         work + static_cast<size_t>(j + half) * work_stride + sb,
                                         src + static_cast<size_t>(j) * src_stride + sb,
                                         src + static_cast<size_t>(j + half) * src_stride + sb, w,
                                         len);
            }
            fft_gf8_slab(work, work_stride, st, shift, sb, len);
            fft_gf8_slab(
                work + static_cast<size_t>(half) * work_stride, work_stride, st,
                static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st])), sb, len);
        } else {
            fft_gf8_slab(work, work_stride, log_n, shift, sb, len);
        }
        for (uint32_t k = t_beg; k < t_end; ++k) {
            const uint32_t local_row = targets[k] - base_idx;
            uint8_t* dp = out_targets[k] + sb;
            const uint8_t* sp = work + static_cast<size_t>(local_row) * work_stride + sb;
            if (dp != sp) std::memcpy(dp, sp, len);
        }
        return;
    }
    const uint8_t w = static_cast<uint8_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    if (t_mid == t_end) {
        if (w == 0u) {
            fft_targets_gf8_rec(work, work_stride, src, src_stride, st, shift, base_idx, targets,
                                t_beg, t_end, out_targets, sb, len);
            return;
        }
        for (uint32_t j = 0u; j < half; ++j) {
            avx2_r2_lo_only_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                    src + static_cast<size_t>(j) * src_stride + sb,
                                    src + static_cast<size_t>(j + half) * src_stride + sb, w, len);
        }
        fft_targets_gf8_rec(work, work_stride, work, work_stride, st, shift, base_idx, targets,
                            t_beg, t_end, out_targets, sb, len);
    } else if (t_mid == t_beg) {
        const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
        const uint8_t hi_shift =
            static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocalTower.basis[st]));
        if (w1 == 0u) {
            fft_targets_gf8_rec(work, work_stride, src, src_stride, st, hi_shift, mid_idx, targets,
                                t_beg, t_end, out_targets, sb, len);
            return;
        }
        for (uint32_t j = 0u; j < half; ++j) {
            avx2_r2_lo_only_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                    src + static_cast<size_t>(j) * src_stride + sb,
                                    src + static_cast<size_t>(j + half) * src_stride + sb, w1,
                                    len);
        }
        fft_targets_gf8_rec(work, work_stride, work, work_stride, st, hi_shift, mid_idx, targets,
                            t_beg, t_end, out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            avx2_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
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

void avx2_fft_targets_gf8(uint8_t* work,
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
            uint8_t* d0 = pr_mut(out_targets, 0u, k) + sb;
            uint8_t* d1 = pr_mut(out_targets, 1u, k) + sb;
            if (d0 != src.p[0] + sb) std::memcpy(d0, src.p[0] + sb, len);
            if (d1 != src.p[1] + sb) std::memcpy(d1, src.p[1] + sb, len);
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    if (log_n == 1u) {
        const uint16_t w = static_cast<uint16_t>(eval_s_32(0u, static_cast<uint32_t>(shift)));
        const size_t osx = sb;
        const size_t osy = src.row_stride + sb;
        if (t_mid == t_end) {
            avx2_r2_lo_only_oop_gf16(pr_mut(out_targets, 0u, t_beg) + sb,
                                     pr_mut(out_targets, 1u, t_beg) + sb, src.p[0] + osx,
                                     src.p[1] + osx, src.p[0] + osy, src.p[1] + osy, w, len);
        } else if (t_mid == t_beg) {
            avx2_r2_lo_only_oop_gf16(pr_mut(out_targets, 0u, t_beg) + sb,
                                     pr_mut(out_targets, 1u, t_beg) + sb, src.p[0] + osx,
                                     src.p[1] + osx, src.p[0] + osy, src.p[1] + osy,
                                     static_cast<uint16_t>(w ^ 1u), len);
        } else {
            avx2_bfly_r2_fwd_oop_gf16(pr_mut(out_targets, 0u, t_beg) + sb,
                                      pr_mut(out_targets, 1u, t_beg) + sb,
                                      pr_mut(out_targets, 0u, t_mid) + sb,
                                      pr_mut(out_targets, 1u, t_mid) + sb, src.p[0] + osx,
                                      src.p[1] + osx, src.p[0] + osy, src.p[1] + osy, w, len);
        }
        return;
    }
    const uint32_t lo_t = t_mid - t_beg;
    const uint32_t hi_t = t_end - t_mid;
    const uint32_t min_side = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || (lo_t >= min_side && hi_t >= min_side && cnt >= ((n + 3u) >> 2u))) {
        if (work.p[0] != src.p[0] || work.p[1] != src.p[1] || work.row_stride != src.row_stride) {
            const uint16_t w = static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
                const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
                const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
                const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
                avx2_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
                                          work.p[1] + ody, src.p[0] + osx, src.p[1] + osx,
                                          src.p[0] + osy, src.p[1] + osy, w, len);
            }
            fft_gf16_slab(work, st, shift, sb, len);
            fft_gf16_slab(
                slab_off(work, half), st,
                static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st])), sb,
                len);
        } else {
            fft_gf16_slab(work, log_n, shift, sb, len);
        }
        for (uint32_t k = t_beg; k < t_end; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - base_idx) * work.row_stride + sb;
            uint8_t* d0 = pr_mut(out_targets, 0u, k) + sb;
            uint8_t* d1 = pr_mut(out_targets, 1u, k) + sb;
            if (d0 != work.p[0] + off) std::memcpy(d0, work.p[0] + off, len);
            if (d1 != work.p[1] + off) std::memcpy(d1, work.p[1] + off, len);
        }
        return;
    }
    const uint16_t w = static_cast<uint16_t>(eval_s_32(st, static_cast<uint32_t>(shift)));
    const ConstPlaneSlab work_as_c = as_cslab(work);
    if (t_mid == t_end) {
        if (w == 0u) {
            fft_targets_gf16_rec(work, src, st, shift, base_idx, targets, t_beg, t_end,
                                 out_targets, sb, len);
            return;
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx2_r2_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + olo,
                                     src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi, w, len);
        }
        fft_targets_gf16_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_end,
                             out_targets, sb, len);
    } else if (t_mid == t_beg) {
        const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
        const uint16_t hi_shift =
            static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocalTower.basis[st]));
        if (w1 == 0u) {
            fft_targets_gf16_rec(work, src, st, hi_shift, mid_idx, targets, t_beg, t_end,
                                 out_targets, sb, len);
            return;
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx2_r2_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + olo,
                                     src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi, w1, len);
        }
        fft_targets_gf16_rec(work, work_as_c, st, hi_shift, mid_idx, targets, t_beg, t_end,
                             out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx2_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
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

void avx2_fft_targets_gf16(PlaneSlab work,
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
                uint8_t* dp = pr_mut(out_targets, q, k) + sb;
                const uint8_t* sp = src.p[q] + sb;
                if (dp != sp) std::memcpy(dp, sp, len);
            }
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = n >> 1u;
    const uint32_t mid_idx = base_idx + half;
    const uint32_t t_mid = lower_bound_u32(targets, t_beg, t_end, mid_idx);
    if (log_n == 1u) {
        const uint32_t w = eval_s_32(0u, shift);
        const size_t osx = sb;
        const size_t osy = src.row_stride + sb;
        const PlaneSlab dx_row{{pr_mut(out_targets, 0u, t_beg) + sb,
                                pr_mut(out_targets, 1u, t_beg) + sb,
                                pr_mut(out_targets, 2u, t_beg) + sb,
                                pr_mut(out_targets, 3u, t_beg) + sb},
                               0u};
        if (t_mid == t_end) {
            avx2_r2_lo_only_oop_gf32_slab(dx_row, 0u, src, osx, osy, w, len);
        } else if (t_mid == t_beg) {
            avx2_r2_lo_only_oop_gf32_slab(dx_row, 0u, src, osx, osy, w ^ 1u, len);
        } else {
            const PlaneSlab dy_row{{pr_mut(out_targets, 0u, t_mid) + sb,
                                    pr_mut(out_targets, 1u, t_mid) + sb,
                                    pr_mut(out_targets, 2u, t_mid) + sb,
                                    pr_mut(out_targets, 3u, t_mid) + sb},
                                   0u};
            avx2_bfly_r2_fwd_oop_gf32_slab(dx_row, 0u, dy_row, 0u, src, osx, osy, w, len);
        }
        return;
    }
    const uint32_t lo_t = t_mid - t_beg;
    const uint32_t hi_t = t_end - t_mid;
    const uint32_t min_side = (half >= 8u) ? (half >> 3u) : 1u;
    if (cnt >= n || (lo_t >= min_side && hi_t >= min_side && cnt >= ((n + 3u) >> 2u))) {
        if (work.p[0] != src.p[0] || work.p[1] != src.p[1] || work.p[2] != src.p[2] ||
            work.p[3] != src.p[3] || work.row_stride != src.row_stride) {
            const uint32_t w = eval_s_32(st, shift);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
                const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
                const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
                const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
                avx2_bfly_r2_fwd_oop_gf32_slab(work, odx, work, ody, src, osx, osy, w, len);
            }
            fft_gf32_slab(work, st, shift, sb, len);
            fft_gf32_slab(slab_off(work, half), st, shift ^ kLocalTower.basis[st], sb, len);
        } else {
            fft_gf32_slab(work, log_n, shift, sb, len);
        }
        for (uint32_t k = t_beg; k < t_end; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - base_idx) * work.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint8_t* dp = pr_mut(out_targets, q, k) + sb;
                const uint8_t* sp = work.p[q] + off;
                if (dp != sp) std::memcpy(dp, sp, len);
            }
        }
        return;
    }
    const uint32_t w = eval_s_32(st, shift);
    const ConstPlaneSlab work_as_c = as_cslab(work);
    if (t_mid == t_end) {
        if (w == 0u) {
            fft_targets_gf32_rec(work, src, st, shift, base_idx, targets, t_beg, t_end,
                                 out_targets, sb, len);
            return;
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx2_r2_lo_only_oop_gf32_slab(work, od, src, olo, ohi, w, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_end,
                             out_targets, sb, len);
    } else if (t_mid == t_beg) {
        const uint32_t w1 = w ^ 1u;
        const uint32_t hi_shift = shift ^ kLocalTower.basis[st];
        if (w1 == 0u) {
            fft_targets_gf32_rec(work, src, st, hi_shift, mid_idx, targets, t_beg, t_end,
                                 out_targets, sb, len);
            return;
        }
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t od = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t olo = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t ohi = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx2_r2_lo_only_oop_gf32_slab(work, od, src, olo, ohi, w1, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, hi_shift, mid_idx, targets, t_beg, t_end,
                             out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            avx2_bfly_r2_fwd_oop_gf32_slab(work, odx, work, ody, src, osx, osy, w, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_mid,
                             out_targets, sb, len);
        const PlaneSlab work_hi = slab_off(work, half);
        fft_targets_gf32_rec(work_hi, as_cslab(work_hi), st, shift ^ kLocalTower.basis[st],
                             mid_idx, targets, t_mid, t_end, out_targets, sb, len);
    }
}

void avx2_fft_targets_gf32(PlaneSlab work,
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

void avx2_ifft_online_step_gf8(uint8_t* p0,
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
                avx2_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                     p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                     w, len);
            }
        }
        sb += len;
    }
}

void avx2_ifft_online_step_gf16(PlaneSlab slab,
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
                avx2_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                      slab.p[1] + oy, w, len);
            }
        }
        sb += len;
    }
}

void avx2_ifft_online_step_gf32(PlaneSlab slab,
                                uint32_t idx,
                                uint32_t max_levels,
                                uint32_t shift,
                                size_t byte_begin,
                                size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= kMaxDomainSize) return;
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
                avx2_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
            }
        }
        sb += len;
    }
}

// ============================================================================
// 9. Zero-Multiply Single-Pass Ascending Novel-Basis Formal Derivative (Any `len`)
// ============================================================================

CHEETAH_NOINLINE void avx2_xor4_buf(uint8_t* dst,
                                    const uint8_t* a,
                                    const uint8_t* b,
                                    const uint8_t* c,
                                    size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_xor_si256(_mm256_xor_si256(va, vb), vc));
    }
    if (nbytes - i >= 16u) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i vc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_xor_si128(_mm_xor_si128(va, vb), vc));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i] ^ c[i]);
    }
}

// Single-pass 8-row ascending block derivative (8 output YMMs + 1 load temp = 9 YMMs, 0 spills!).
// Computes (Df)[8*b + r] = XOR_{j: ((8*b+r) & 2^j) == 0, (8*b+r)|2^j < len} f[(8*b+r)|2^j]
// for r = 0..7 in a single write pass, fusing bits 0..2 in registers and folding high blocks.
CHEETAH_NOINLINE void avx2_deriv_8block(uint8_t* base,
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
    for (; bytes - i >= 32u; i += 32u) {
        uint8_t* q0 = b0 + i;
        uint8_t* q4 = b4 + i;
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + s1));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + s2));
        const __m256i v4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
        __m256i o0 = _mm256_xor_si256(_mm256_xor_si256(v1, v2), v4);
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + s3));
        const __m256i v5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + s1));
        const __m256i v6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + s2));
        __m256i o1 = _mm256_xor_si256(v3, v5);
        __m256i o2 = _mm256_xor_si256(v3, v6);
        __m256i o4 = _mm256_xor_si256(v5, v6);
        const __m256i v7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4 + s3));
        __m256i o3 = v7;
        __m256i o5 = v7;
        __m256i o6 = v7;
        __m256i o7 = _mm256_setzero_si256();
        for (uint32_t h = 0u; h < n_full; ++h) {
            const uint8_t* hp = full_hi[h] + i;
            o0 = _mm256_xor_si256(o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp)));
            o1 = _mm256_xor_si256(o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s1)));
            o2 = _mm256_xor_si256(o2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s2)));
            o3 = _mm256_xor_si256(o3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s3)));
            o4 = _mm256_xor_si256(o4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s4)));
            o5 = _mm256_xor_si256(o5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s5)));
            o6 = _mm256_xor_si256(o6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s6)));
            o7 = _mm256_xor_si256(o7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s7)));
        }
        if (part_cnt != 0u) {
            const uint8_t* hp = part_hi + i;
            o0 = _mm256_xor_si256(o0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp)));
            if (part_cnt > 1u) {
                o1 = _mm256_xor_si256(
                    o1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s1)));
            }
            if (part_cnt > 2u) {
                o2 = _mm256_xor_si256(
                    o2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s2)));
            }
            if (part_cnt > 3u) {
                o3 = _mm256_xor_si256(
                    o3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s3)));
            }
            if (part_cnt > 4u) {
                o4 = _mm256_xor_si256(
                    o4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s4)));
            }
            if (part_cnt > 5u) {
                o5 = _mm256_xor_si256(
                    o5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s5)));
            }
            if (part_cnt > 6u) {
                o6 = _mm256_xor_si256(
                    o6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + s6)));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), o0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + s1), o1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + s2), o2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + s3), o3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4), o4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + s1), o5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + s2), o6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4 + s3), o7);
    }
    if (bytes - i >= 16u) {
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
        i += 16u;
    }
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

void avx2_deriv_plane_slab(uint8_t* p0,
                           size_t row_stride,
                           uint32_t len,
                           size_t sb,
                           size_t bytes) noexcept {
    const uint32_t num_full8 = len >> 3u;
    for (uint32_t b = 0u; b < num_full8; ++b) {
        const uint32_t base_row = b << 3u;
        const uint8_t* full_hi[29];
        uint32_t n_full = 0u;
        const uint8_t* part_hi = nullptr;
        uint32_t part_cnt = 0u;
        for (uint32_t bit = 8u; bit < len; bit <<= 1u) {
            if ((base_row & bit) == 0u) {
                const uint32_t hi_row = base_row | bit;
                if (hi_row >= len) break;
                const uint8_t* hi_ptr = p0 + static_cast<size_t>(hi_row) * row_stride + sb;
                if (len - hi_row >= 8u) {
                    full_hi[n_full++] = hi_ptr;
                } else {
                    part_hi = hi_ptr;
                    part_cnt = len - hi_row;
                }
            }
            if (bit >= 0x80000000u) break;
        }
        avx2_deriv_8block(p0 + static_cast<size_t>(base_row) * row_stride + sb, row_stride,
                          full_hi, n_full, part_hi, part_cnt, bytes);
    }
    const uint32_t tail_base = num_full8 << 3u;
    const uint32_t rem = len - tail_base;
    for (uint32_t r = 0u; r < rem; ++r) {
        const uint8_t* src_rows[3];
        uint32_t n_src = 0u;
        if ((r & 1u) == 0u && (r | 1u) < rem) {
            src_rows[n_src++] = p0 + static_cast<size_t>(tail_base + (r | 1u)) * row_stride + sb;
        }
        if ((r & 2u) == 0u && (r | 2u) < rem) {
            src_rows[n_src++] = p0 + static_cast<size_t>(tail_base + (r | 2u)) * row_stride + sb;
        }
        if ((r & 4u) == 0u && (r | 4u) < rem) {
            src_rows[n_src++] = p0 + static_cast<size_t>(tail_base + (r | 4u)) * row_stride + sb;
        }
        uint8_t* dst_row = p0 + static_cast<size_t>(tail_base + r) * row_stride + sb;
        if (n_src == 0u) {
            std::memset(dst_row, 0, bytes);
        } else if (n_src == 1u) {
            std::memcpy(dst_row, src_rows[0], bytes);
        } else if (n_src == 2u) {
            avx2_xor3_buf(dst_row, src_rows[0], src_rows[1], bytes);
        } else {
            avx2_xor4_buf(dst_row, src_rows[0], src_rows[1], src_rows[2], bytes);
        }
    }
}

void avx2_deriv_novel_plane(uint8_t* p0,
                            size_t row_stride,
                            uint32_t len,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (p0 == nullptr || len == 0u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(len, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t bytes = min_sz(sb_step, byte_end - sb);
        avx2_deriv_plane_slab(p0, row_stride, len, sb, bytes);
        sb += bytes;
    }
}

// ============================================================================
// 10. Zero-Scratch Direct Novel-Basis Point & Small-Subcoset Evaluators
//     (Track W-1: Cand 1b + Cand 1d + Cand P5, Pure AVX2 VPSHUFB, 0 Spills)
// ============================================================================

inline constexpr size_t kAvx2EvalStripBytes = 64u;

CHEETAH_FORCE_INLINE bool avx2_slab2_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

CHEETAH_FORCE_INLINE bool avx2_slab2_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

CHEETAH_FORCE_INLINE bool avx2_slab4_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

CHEETAH_FORCE_INLINE bool avx2_slab4_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

AVX2_HOT_INLINE void avx2_gf16_mac_ymm(__m256i& a0,
                                            __m256i& a1,
                                            __m256i x0,
                                            __m256i x1,
                                            uint16_t w,
                                            const LocalTw16& tw,
                                            const NibblePair* tbl_base,
                                            __m256i mask_0f) noexcept {
    if (w == 0u) return;
    if (w == 1u) {
        a0 = _mm256_xor_si256(a0, x0);
        a1 = _mm256_xor_si256(a1, x1);
        return;
    }
    if (tw.is_sub != 0u) {
        gf8_mac1_1tbl(a0, x0, tbl_base, tw.k0, mask_0f);
        gf8_mac1_1tbl(a1, x1, tbl_base, tw.k0, mask_0f);
        return;
    }
    if (tw.k0 != 0u) gf8_mac2_1tbl(a0, a1, x0, tbl_base, tw.k0, mask_0f);
    if (tw.k1 != 0u) gf8_mac1_1tbl(a0, x1, tbl_base, tw.k1, mask_0f);
    if (tw.k2 != 0u) gf8_mac1_1tbl(a1, _mm256_xor_si256(x0, x1), tbl_base, tw.k2, mask_0f);
}

AVX2_HOT_INLINE void avx2_gf16_mac_xmm(__m128i& a0,
                                            __m128i& a1,
                                            __m128i x0,
                                            __m128i x1,
                                            uint16_t w,
                                            const LocalTw16& tw,
                                            const NibblePair* tbl_base,
                                            __m128i mask_0f) noexcept {
    if (w == 0u) return;
    if (w == 1u) {
        a0 = _mm_xor_si128(a0, x0);
        a1 = _mm_xor_si128(a1, x1);
        return;
    }
    if (tw.is_sub != 0u) {
        gf8_mac1_1tbl128(a0, x0, tbl_base, tw.k0, mask_0f);
        gf8_mac1_1tbl128(a1, x1, tbl_base, tw.k0, mask_0f);
        return;
    }
    if (tw.k0 != 0u) gf8_mac2_1tbl128(a0, a1, x0, tbl_base, tw.k0, mask_0f);
    if (tw.k1 != 0u) gf8_mac1_1tbl128(a0, x1, tbl_base, tw.k1, mask_0f);
    if (tw.k2 != 0u) gf8_mac1_1tbl128(a1, _mm_xor_si128(x0, x1), tbl_base, tw.k2, mask_0f);
}

AVX2_HOT_INLINE void avx2_gf32_mac_ymm(__m256i& a0,
                                            __m256i& a1,
                                            __m256i& a2,
                                            __m256i& a3,
                                            __m256i x0,
                                            __m256i x1,
                                            __m256i x2,
                                            __m256i x3,
                                            uint32_t w,
                                            const LocalTw32* tw,
                                            const NibblePair* tbl_base,
                                            __m256i mask_0f) noexcept {
    if (w == 0u) return;
    if (w == 1u) {
        a0 = _mm256_xor_si256(a0, x0);
        a1 = _mm256_xor_si256(a1, x1);
        a2 = _mm256_xor_si256(a2, x2);
        a3 = _mm256_xor_si256(a3, x3);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(w);
        gf8_mac1_1tbl(a0, x0, tbl_base, c8, mask_0f);
        gf8_mac1_1tbl(a1, x1, tbl_base, c8, mask_0f);
        gf8_mac1_1tbl(a2, x2, tbl_base, c8, mask_0f);
        gf8_mac1_1tbl(a3, x3, tbl_base, c8, mask_0f);
        return;
    }
    if ((w >> 16u) == 0u) {
        const LocalTw16 tw16 = make_local_tw16(static_cast<uint16_t>(w));
        if (tw16.k0 != 0u) {
            gf8_mac2_1tbl(a0, a1, x0, tbl_base, tw16.k0, mask_0f);
            gf8_mac2_1tbl(a2, a3, x2, tbl_base, tw16.k0, mask_0f);
        }
        if (tw16.k1 != 0u) {
            gf8_mac1_1tbl(a0, x1, tbl_base, tw16.k1, mask_0f);
            gf8_mac1_1tbl(a2, x3, tbl_base, tw16.k1, mask_0f);
        }
        if (tw16.k2 != 0u) {
            gf8_mac1_1tbl(a1, _mm256_xor_si256(x0, x1), tbl_base, tw16.k2, mask_0f);
            gf8_mac1_1tbl(a3, _mm256_xor_si256(x2, x3), tbl_base, tw16.k2, mask_0f);
        }
        return;
    }
    const uint8_t* twk = tw->k;
    AVX2_PIN_PTR(twk);
    gf32_mac_lo_m0_m1(a0, a1, a2, a3, x0, x1, x2, x3, twk, tbl_base, mask_0f);
    x0 = _mm256_xor_si256(x0, x2);
    x1 = _mm256_xor_si256(x1, x3);
    gf32_mac_hi_m2(a2, a3, x0, x1, twk, tbl_base, mask_0f);
}

AVX2_HOT_INLINE void avx2_gf32_mac_xmm(__m128i& a0,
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
        const uint8_t c8 = static_cast<uint8_t>(w);
        gf8_mac1_1tbl128(a0, x0, tbl_base, c8, mask_0f);
        gf8_mac1_1tbl128(a1, x1, tbl_base, c8, mask_0f);
        gf8_mac1_1tbl128(a2, x2, tbl_base, c8, mask_0f);
        gf8_mac1_1tbl128(a3, x3, tbl_base, c8, mask_0f);
        return;
    }
    if ((w >> 16u) == 0u) {
        const LocalTw16 tw16 = make_local_tw16(static_cast<uint16_t>(w));
        if (tw16.k0 != 0u) {
            gf8_mac2_1tbl128(a0, a1, x0, tbl_base, tw16.k0, mask_0f);
            gf8_mac2_1tbl128(a2, a3, x2, tbl_base, tw16.k0, mask_0f);
        }
        if (tw16.k1 != 0u) {
            gf8_mac1_1tbl128(a0, x1, tbl_base, tw16.k1, mask_0f);
            gf8_mac1_1tbl128(a2, x3, tbl_base, tw16.k1, mask_0f);
        }
        if (tw16.k2 != 0u) {
            gf8_mac1_1tbl128(a1, _mm_xor_si128(x0, x1), tbl_base, tw16.k2, mask_0f);
            gf8_mac1_1tbl128(a3, _mm_xor_si128(x2, x3), tbl_base, tw16.k2, mask_0f);
        }
        return;
    }
    const uint8_t* twk = tw->k;
    AVX2_PIN_PTR(twk);
    gf32_mac_lo_m0_m1_128(a0, a1, a2, a3, x0, x1, x2, x3, twk, tbl_base, mask_0f);
    x0 = _mm_xor_si128(x0, x2);
    x1 = _mm_xor_si128(x1, x3);
    gf32_mac_hi_m2_128(a2, a3, x0, x1, twk, tbl_base, mask_0f);
}

CHEETAH_NOINLINE void avx2_combine_lr_gf8(uint8_t* out,
                                          const uint8_t* a,
                                          const uint8_t* b,
                                          uint8_t w,
                                          size_t len) noexcept {
    if (w == 0u) {
        if (out != a) std::memcpy(out, a, len);
        return;
    }
    if (w == 1u) {
        avx2_xor3_buf(out, a, b, len);
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    size_t i = 0u;
    if (len >= 32u) {
        const __m256i lo_tbl = bcast_16b_aligned(np.lo);
        const __m256i hi_tbl = bcast_16b_aligned(np.hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; len - i >= 32u; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i),
                                gf8_mul_xor_vec(va, vb, lo_tbl, hi_tbl, mask_0f));
        }
    }
    if (len - i >= 16u) {
        const __m128i lo_tbl = load_16b_aligned(np.lo);
        const __m128i hi_tbl = load_16b_aligned(np.hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i),
                         gf8_mul_xor_vec128(va, vb, lo_tbl, hi_tbl, mask_0f));
        i += 16u;
    }
    for (; i < len; ++i) {
        out[i] = static_cast<uint8_t>(a[i] ^ gf8_mul_lut(w, b[i]));
    }
}

CHEETAH_NOINLINE void avx2_combine_lr_gf16(uint8_t* o0,
                                           uint8_t* o1,
                                           const uint8_t* a0,
                                           const uint8_t* a1,
                                           const uint8_t* b0,
                                           const uint8_t* b1,
                                           uint16_t w,
                                           size_t len) noexcept {
    if (w == 0u) {
        if (o0 != a0) std::memcpy(o0, a0, len);
        if (o1 != a1) std::memcpy(o1, a1, len);
        return;
    }
    if (w == 1u) {
        avx2_xor3_buf(o0, a0, b0, len);
        avx2_xor3_buf(o1, a1, b1, len);
        return;
    }
    const LocalTw16 tw = make_local_tw16(w);
    if (tw.is_sub != 0u) {
        avx2_combine_lr_gf8(o0, a0, b0, tw.k0, len);
        avx2_combine_lr_gf8(o1, a1, b1, tw.k0, len);
        return;
    }
    size_t i = 0u;
    if (len >= 32u) {
        const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; len - i >= 32u; i += 32u) {
            const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + i));
            const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + i));
            const __m256i lo_a = _mm256_and_si256(vb0, mask_0f);
            const __m256i hi_a = _mm256_and_si256(_mm256_srli_epi16(vb0, 4), mask_0f);
            const __m256i p0 = _mm256_xor_si256(_mm256_shuffle_epi8(lo0, lo_a),
                                                _mm256_shuffle_epi8(hi0, hi_a));
            const __m256i lo_b = _mm256_and_si256(vb1, mask_0f);
            const __m256i p1_lo = _mm256_shuffle_epi8(lo1, lo_b);
            const __m256i lo_s = _mm256_xor_si256(lo_a, lo_b);
            const __m256i hi_b = _mm256_and_si256(_mm256_srli_epi16(vb1, 4), mask_0f);
            const __m256i p1 = _mm256_xor_si256(p1_lo, _mm256_shuffle_epi8(hi1, hi_b));
            const __m256i hi_s = _mm256_xor_si256(hi_a, hi_b);
            const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o0 + i),
                                _mm256_xor_si256(va0, _mm256_xor_si256(p0, p1)));
            const __m256i p2 = _mm256_xor_si256(_mm256_shuffle_epi8(lo2, lo_s),
                                                _mm256_shuffle_epi8(hi2, hi_s));
            const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1 + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o1 + i),
                                _mm256_xor_si256(va1, _mm256_xor_si256(p0, p2)));
        }
    }
    if (len - i >= 16u) {
        const __m128i lo0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
        const __m128i hi0 = load_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
        const __m128i lo1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
        const __m128i hi1 = load_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
        const __m128i lo2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
        const __m128i hi2 = load_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i vb0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + i));
        const __m128i vb1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + i));
        const __m128i lo_a = _mm_and_si128(vb0, mask_0f);
        const __m128i hi_a = _mm_and_si128(_mm_srli_epi16(vb0, 4), mask_0f);
        const __m128i p0 = _mm_xor_si128(_mm_shuffle_epi8(lo0, lo_a), _mm_shuffle_epi8(hi0, hi_a));
        const __m128i lo_b = _mm_and_si128(vb1, mask_0f);
        const __m128i p1_lo = _mm_shuffle_epi8(lo1, lo_b);
        const __m128i lo_s = _mm_xor_si128(lo_a, lo_b);
        const __m128i hi_b = _mm_and_si128(_mm_srli_epi16(vb1, 4), mask_0f);
        const __m128i p1 = _mm_xor_si128(p1_lo, _mm_shuffle_epi8(hi1, hi_b));
        const __m128i hi_s = _mm_xor_si128(hi_a, hi_b);
        const __m128i va0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a0 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o0 + i),
                         _mm_xor_si128(va0, _mm_xor_si128(p0, p1)));
        const __m128i p2 = _mm_xor_si128(_mm_shuffle_epi8(lo2, lo_s), _mm_shuffle_epi8(hi2, hi_s));
        const __m128i va1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a1 + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o1 + i),
                         _mm_xor_si128(va1, _mm_xor_si128(p0, p2)));
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint16_t va = local_gf16_pack(a0[i], a1[i]);
        const uint16_t vb = local_gf16_pack(b0[i], b1[i]);
        const uint16_t r = static_cast<uint16_t>(va ^ gf16_mul_lut(vb, w));
        o0[i] = local_gf16_lo(r);
        o1[i] = local_gf16_hi(r);
    }
}

CHEETAH_NOINLINE void avx2_combine_lr_gf32(uint8_t* const out[4],
                                           const uint8_t* const a[4],
                                           const uint8_t* const b[4],
                                           uint32_t w,
                                           size_t len) noexcept {
    if (w == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (out[q] != a[q]) std::memcpy(out[q], a[q], len);
        }
        return;
    }
    if (w == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) avx2_xor3_buf(out[q], a[q], b[q], len);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) avx2_combine_lr_gf8(out[q], a[q], b[q], w8, len);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        avx2_combine_lr_gf16(out[0], out[1], a[0], a[1], b[0], b[1], w16, len);
        avx2_combine_lr_gf16(out[2], out[3], a[2], a[3], b[2], b[3], w16, len);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; len - i >= 32u; i += 32u) {
        const uint8_t* twk = tw.k;
        AVX2_PIN_PTR(twk);
        __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[0] + i));
        __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[1] + i));
        __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[2] + i));
        __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[3] + i));
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[0] + i));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[1] + i));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[2] + i));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[3] + i));
        gf32_mac_lo_m0_m1(v0, v1, v2, v3, s0, s1, s2, s3, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[0] + i), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[1] + i), v1);
        s0 = _mm256_xor_si256(s0, s2);
        s1 = _mm256_xor_si256(s1, s3);
        gf32_mac_hi_m2(v2, v3, s0, s1, twk, tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[2] + i), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[3] + i), v3);
    }
    if (len - i >= 16u) {
        const uint8_t* twk = tw.k;
        AVX2_PIN_PTR(twk);
        const __m128i mask_0f128 = _mm256_castsi256_si128(mask_0f);
        __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[0] + i));
        __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[1] + i));
        __m128i s2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[2] + i));
        __m128i s3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[3] + i));
        __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[0] + i));
        __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[1] + i));
        __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[2] + i));
        __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a[3] + i));
        gf32_mac_lo_m0_m1_128(v0, v1, v2, v3, s0, s1, s2, s3, twk, tbl_base, mask_0f128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[0] + i), v0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[1] + i), v1);
        s0 = _mm_xor_si128(s0, s2);
        s1 = _mm_xor_si128(s1, s3);
        gf32_mac_hi_m2_128(v2, v3, s0, s1, twk, tbl_base, mask_0f128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[2] + i), v2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[3] + i), v3);
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint32_t va = local_gf32_pack4(a[0][i], a[1][i], a[2][i], a[3][i]);
        const uint32_t vb = local_gf32_pack4(b[0][i], b[1][i], b[2][i], b[3][i]);
        const uint32_t r = va ^ gf32_mul_lut(vb, w);
        out[0][i] = static_cast<uint8_t>(r & 0xFFu);
        out[1][i] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
        out[2][i] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
        out[3][i] = static_cast<uint8_t>(r >> 24u);
    }
}

// Fused radix-4 leaf: out = (r0 ^ w0*r1) ^ w1*(r2 ^ w0*r3) (0 spills, 1 store).
CHEETAH_NOINLINE void avx2_r4_leaf_gf8(uint8_t* out,
                                       const uint8_t* r0,
                                       const uint8_t* r1,
                                       const uint8_t* r2,
                                       const uint8_t* r3,
                                       uint8_t w0,
                                       uint8_t w1,
                                       size_t len) noexcept {
    const NibblePair& np0 = kNibbleTbl.entry[w0];
    const NibblePair& np1 = kNibbleTbl.entry[w1];
    size_t i = 0u;
    if (len >= 32u) {
        const __m256i lo0 = bcast_16b_aligned(np0.lo);
        const __m256i hi0 = bcast_16b_aligned(np0.hi);
        const __m256i lo1 = bcast_16b_aligned(np1.lo);
        const __m256i hi1 = bcast_16b_aligned(np1.hi);
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        for (; len - i >= 32u; i += 32u) {
            __m256i t0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i));
            if (w0 != 0u) {
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i));
                t0 = gf8_mul_xor_vec(t0, v1, lo0, hi0, mask_0f);
            }
            if (w1 != 0u) {
                __m256i t1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + i));
                if (w0 != 0u) {
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + i));
                    t1 = gf8_mul_xor_vec(t1, v3, lo0, hi0, mask_0f);
                }
                t0 = gf8_mul_xor_vec(t0, t1, lo1, hi1, mask_0f);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), t0);
        }
    }
    if (len - i >= 16u) {
        const __m128i lo0 = load_16b_aligned(np0.lo);
        const __m128i hi0 = load_16b_aligned(np0.hi);
        const __m128i lo1 = load_16b_aligned(np1.lo);
        const __m128i hi1 = load_16b_aligned(np1.hi);
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        __m128i t0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i));
        if (w0 != 0u) {
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i));
            t0 = gf8_mul_xor_vec128(t0, v1, lo0, hi0, mask_0f);
        }
        if (w1 != 0u) {
            __m128i t1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + i));
            if (w0 != 0u) {
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + i));
                t1 = gf8_mul_xor_vec128(t1, v3, lo0, hi0, mask_0f);
            }
            t0 = gf8_mul_xor_vec128(t0, t1, lo1, hi1, mask_0f);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), t0);
        i += 16u;
    }
    for (; i < len; ++i) {
        uint8_t t0 = r0[i];
        if (w0 != 0u) t0 = static_cast<uint8_t>(t0 ^ gf8_mul_lut(w0, r1[i]));
        if (w1 != 0u) {
            uint8_t t1 = r2[i];
            if (w0 != 0u) t1 = static_cast<uint8_t>(t1 ^ gf8_mul_lut(w0, r3[i]));
            t0 = static_cast<uint8_t>(t0 ^ gf8_mul_lut(w1, t1));
        }
        out[i] = t0;
    }
}

CHEETAH_NOINLINE void avx2_r4_leaf_gf16(uint8_t* o0,
                                        uint8_t* o1,
                                        const ConstPlaneSlab& src,
                                        uint32_t row_base,
                                        uint16_t w0,
                                        uint16_t w1,
                                        size_t sb,
                                        size_t len) noexcept {
    const size_t o_r0 = static_cast<size_t>(row_base + 0u) * src.row_stride + sb;
    const size_t o_r1 = static_cast<size_t>(row_base + 1u) * src.row_stride + sb;
    const size_t o_r2 = static_cast<size_t>(row_base + 2u) * src.row_stride + sb;
    const size_t o_r3 = static_cast<size_t>(row_base + 3u) * src.row_stride + sb;
    const LocalTw16 tw0 = make_local_tw16(w0);
    const LocalTw16 tw1 = make_local_tw16(w1);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; len - i >= 32u; i += 32u) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r0 + i));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r0 + i));
        if (w0 != 0u) {
            const __m256i x0 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r1 + i));
            const __m256i x1 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r1 + i));
            avx2_gf16_mac_ymm(a0, a1, x0, x1, w0, tw0, tbl_base, mask_0f);
        }
        if (w1 != 0u) {
            __m256i t0 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r2 + i));
            __m256i t1 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r2 + i));
            if (w0 != 0u) {
                const __m256i x0 =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r3 + i));
                const __m256i x1 =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r3 + i));
                avx2_gf16_mac_ymm(t0, t1, x0, x1, w0, tw0, tbl_base, mask_0f);
            }
            avx2_gf16_mac_ymm(a0, a1, t0, t1, w1, tw1, tbl_base, mask_0f);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o0 + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o1 + i), a1);
    }
    if (len - i >= 16u) {
        const __m128i mask_0f128 = _mm256_castsi256_si128(mask_0f);
        __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r0 + i));
        __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r0 + i));
        if (w0 != 0u) {
            const __m128i x0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r1 + i));
            const __m128i x1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r1 + i));
            avx2_gf16_mac_xmm(a0, a1, x0, x1, w0, tw0, tbl_base, mask_0f128);
        }
        if (w1 != 0u) {
            __m128i t0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r2 + i));
            __m128i t1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r2 + i));
            if (w0 != 0u) {
                const __m128i x0 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r3 + i));
                const __m128i x1 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r3 + i));
                avx2_gf16_mac_xmm(t0, t1, x0, x1, w0, tw0, tbl_base, mask_0f128);
            }
            avx2_gf16_mac_xmm(a0, a1, t0, t1, w1, tw1, tbl_base, mask_0f128);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o0 + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o1 + i), a1);
        i += 16u;
    }
    for (; i < len; ++i) {
        uint16_t t0 = local_gf16_pack(src.p[0][o_r0 + i], src.p[1][o_r0 + i]);
        if (w0 != 0u) {
            const uint16_t v1 = local_gf16_pack(src.p[0][o_r1 + i], src.p[1][o_r1 + i]);
            t0 = static_cast<uint16_t>(t0 ^ gf16_mul_lut(v1, w0));
        }
        if (w1 != 0u) {
            uint16_t t1 = local_gf16_pack(src.p[0][o_r2 + i], src.p[1][o_r2 + i]);
            if (w0 != 0u) {
                const uint16_t v3 = local_gf16_pack(src.p[0][o_r3 + i], src.p[1][o_r3 + i]);
                t1 = static_cast<uint16_t>(t1 ^ gf16_mul_lut(v3, w0));
            }
            t0 = static_cast<uint16_t>(t0 ^ gf16_mul_lut(t1, w1));
        }
        o0[i] = local_gf16_lo(t0);
        o1[i] = local_gf16_hi(t0);
    }
}

// 4-acc-YMM GF(2^32) radix-4 leaf: a = w1*(r2 ^ w0*r3) ^ r0 ^ w0*r1 (<= 11/16 YMMs, 0 spills!).
CHEETAH_NOINLINE void avx2_r4_leaf_gf32(uint8_t* const out[4],
                                        const ConstPlaneSlab& src,
                                        uint32_t row_base,
                                        uint32_t w0,
                                        uint32_t w1,
                                        size_t sb,
                                        size_t len) noexcept {
    const size_t o_r0 = static_cast<size_t>(row_base + 0u) * src.row_stride + sb;
    const size_t o_r1 = static_cast<size_t>(row_base + 1u) * src.row_stride + sb;
    const size_t o_r2 = static_cast<size_t>(row_base + 2u) * src.row_stride + sb;
    const size_t o_r3 = static_cast<size_t>(row_base + 3u) * src.row_stride + sb;
    const LocalTw32 tw0 = ((w0 >> 16u) != 0u) ? make_local_tw32(w0) : LocalTw32{};
    const LocalTw32 tw1 = ((w1 >> 16u) != 0u) ? make_local_tw32(w1) : LocalTw32{};
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; len - i >= 32u; i += 32u) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        if (w1 != 0u) {
            __m256i t0 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r2 + i));
            __m256i t1 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r2 + i));
            __m256i t2 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[2] + o_r2 + i));
            __m256i t3 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[3] + o_r2 + i));
            if (w0 != 0u) {
                const __m256i x0 =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r3 + i));
                const __m256i x1 =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r3 + i));
                const __m256i x2 =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[2] + o_r3 + i));
                const __m256i x3 =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[3] + o_r3 + i));
                avx2_gf32_mac_ymm(t0, t1, t2, t3, x0, x1, x2, x3, w0, &tw0, tbl_base, mask_0f);
            }
            avx2_gf32_mac_ymm(a0, a1, a2, a3, t0, t1, t2, t3, w1, &tw1, tbl_base, mask_0f);
        }
        a0 = _mm256_xor_si256(
            a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r0 + i)));
        a1 = _mm256_xor_si256(
            a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r0 + i)));
        a2 = _mm256_xor_si256(
            a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[2] + o_r0 + i)));
        a3 = _mm256_xor_si256(
            a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[3] + o_r0 + i)));
        if (w0 != 0u) {
            const __m256i x0 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[0] + o_r1 + i));
            const __m256i x1 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[1] + o_r1 + i));
            const __m256i x2 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[2] + o_r1 + i));
            const __m256i x3 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src.p[3] + o_r1 + i));
            avx2_gf32_mac_ymm(a0, a1, a2, a3, x0, x1, x2, x3, w0, &tw0, tbl_base, mask_0f);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[0] + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[1] + i), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[2] + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[3] + i), a3);
    }
    if (len - i >= 16u) {
        const __m128i mask_0f128 = _mm256_castsi256_si128(mask_0f);
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128();
        __m128i a3 = _mm_setzero_si128();
        if (w1 != 0u) {
            __m128i t0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r2 + i));
            __m128i t1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r2 + i));
            __m128i t2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[2] + o_r2 + i));
            __m128i t3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[3] + o_r2 + i));
            if (w0 != 0u) {
                const __m128i x0 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r3 + i));
                const __m128i x1 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r3 + i));
                const __m128i x2 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[2] + o_r3 + i));
                const __m128i x3 =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[3] + o_r3 + i));
                avx2_gf32_mac_xmm(t0, t1, t2, t3, x0, x1, x2, x3, w0, &tw0, tbl_base, mask_0f128);
            }
            avx2_gf32_mac_xmm(a0, a1, a2, a3, t0, t1, t2, t3, w1, &tw1, tbl_base, mask_0f128);
        }
        a0 = _mm_xor_si128(a0,
                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r0 + i)));
        a1 = _mm_xor_si128(a1,
                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r0 + i)));
        a2 = _mm_xor_si128(a2,
                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[2] + o_r0 + i)));
        a3 = _mm_xor_si128(a3,
                           _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[3] + o_r0 + i)));
        if (w0 != 0u) {
            const __m128i x0 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[0] + o_r1 + i));
            const __m128i x1 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[1] + o_r1 + i));
            const __m128i x2 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[2] + o_r1 + i));
            const __m128i x3 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.p[3] + o_r1 + i));
            avx2_gf32_mac_xmm(a0, a1, a2, a3, x0, x1, x2, x3, w0, &tw0, tbl_base, mask_0f128);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[0] + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[1] + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[2] + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[3] + i), a3);
        i += 16u;
    }
    for (; i < len; ++i) {
        uint32_t t0 = local_gf32_pack4(src.p[0][o_r0 + i], src.p[1][o_r0 + i],
                                       src.p[2][o_r0 + i], src.p[3][o_r0 + i]);
        if (w0 != 0u) {
            const uint32_t v1 = local_gf32_pack4(src.p[0][o_r1 + i], src.p[1][o_r1 + i],
                                                 src.p[2][o_r1 + i], src.p[3][o_r1 + i]);
            t0 ^= gf32_mul_lut(v1, w0);
        }
        if (w1 != 0u) {
            uint32_t t1 = local_gf32_pack4(src.p[0][o_r2 + i], src.p[1][o_r2 + i],
                                           src.p[2][o_r2 + i], src.p[3][o_r2 + i]);
            if (w0 != 0u) {
                const uint32_t v3 = local_gf32_pack4(src.p[0][o_r3 + i], src.p[1][o_r3 + i],
                                                     src.p[2][o_r3 + i], src.p[3][o_r3 + i]);
                t1 ^= gf32_mul_lut(v3, w0);
            }
            t0 ^= gf32_mul_lut(t1, w1);
        }
        out[0][i] = static_cast<uint8_t>(t0 & 0xFFu);
        out[1][i] = static_cast<uint8_t>((t0 >> 8u) & 0xFFu);
        out[2][i] = static_cast<uint8_t>((t0 >> 16u) & 0xFFu);
        out[3][i] = static_cast<uint8_t>(t0 >> 24u);
    }
}

void avx2_fold_r4_groups_gf8(uint8_t stk[22][kAvx2EvalStripBytes],
                             uint8_t* out,
                             const uint8_t* src,
                             size_t src_stride,
                             uint32_t row_start,
                             uint32_t num_groups,
                             uint32_t dim,
                             bool write_out,
                             const uint8_t* tw,
                             size_t sb,
                             size_t len) noexcept {
    alignas(32) uint8_t cur[kAvx2EvalStripBytes];
    alignas(32) uint8_t tmp[kAvx2EvalStripBytes];
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t rb = row_start + (g << 2u);
        const uint8_t* r0 = src + static_cast<size_t>(rb + 0u) * src_stride + sb;
        const uint8_t* r1 = src + static_cast<size_t>(rb + 1u) * src_stride + sb;
        const uint8_t* r2 = src + static_cast<size_t>(rb + 2u) * src_stride + sb;
        const uint8_t* r3 = src + static_cast<size_t>(rb + 3u) * src_stride + sb;
        uint8_t* leaf_dst = (write_out && dim == 2u) ? out : cur;
        avx2_r4_leaf_gf8(leaf_dst, r0, r1, r2, r3, tw[0], tw[1], len);
        if (dim == 2u) {
            if (!write_out) std::memcpy(stk[0], cur, len);
            continue;
        }
        uint32_t lv = 2u;
        uint32_t gg = g;
        while ((gg & 1u) != 0u) {
            const uint32_t next_lv = lv + 1u;
            const bool is_final = write_out && (next_lv == dim);
            uint8_t* dst_p = is_final ? out : tmp;
            avx2_combine_lr_gf8(dst_p, stk[lv - 2u], cur, tw[lv], len);
            if (!is_final) std::memcpy(cur, tmp, len);
            gg >>= 1u;
            lv = next_lv;
        }
        if (lv < dim) {
            std::memcpy(stk[lv - 2u], cur, len);
        }
    }
}

void avx2_fold_pow2_strip_gf8(uint8_t stk[22][kAvx2EvalStripBytes],
                              uint8_t* out,
                              const uint8_t* src,
                              size_t src_stride,
                              uint32_t row_start,
                              uint32_t dim,
                              const uint8_t* tw,
                              size_t sb,
                              size_t len) noexcept {
    if (dim == 0u) {
        std::memcpy(out, src + static_cast<size_t>(row_start) * src_stride + sb, len);
        return;
    }
    if (dim == 1u) {
        avx2_combine_lr_gf8(out, src + static_cast<size_t>(row_start) * src_stride + sb,
                            src + static_cast<size_t>(row_start + 1u) * src_stride + sb, tw[0],
                            len);
        return;
    }
    avx2_fold_r4_groups_gf8(stk, out, src, src_stride, row_start, uint32_t{1u} << (dim - 2u), dim,
                            true, tw, sb, len);
}

void avx2_fold_r4_groups_gf16(uint8_t stk[22][2][kAvx2EvalStripBytes],
                              uint8_t* out0,
                              uint8_t* out1,
                              const ConstPlaneSlab& src,
                              uint32_t row_start,
                              uint32_t num_groups,
                              uint32_t dim,
                              bool write_out,
                              const uint16_t* tw,
                              size_t sb,
                              size_t len) noexcept {
    alignas(32) uint8_t cur[2][kAvx2EvalStripBytes];
    alignas(32) uint8_t tmp[2][kAvx2EvalStripBytes];
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t rb = row_start + (g << 2u);
        const bool direct = write_out && (dim == 2u);
        avx2_r4_leaf_gf16(direct ? out0 : cur[0], direct ? out1 : cur[1], src, rb, tw[0], tw[1], sb,
                          len);
        if (dim == 2u) {
            if (!write_out) {
                std::memcpy(stk[0][0], cur[0], len);
                std::memcpy(stk[0][1], cur[1], len);
            }
            continue;
        }
        uint32_t lv = 2u;
        uint32_t gg = g;
        while ((gg & 1u) != 0u) {
            const uint32_t next_lv = lv + 1u;
            const bool is_final = write_out && (next_lv == dim);
            avx2_combine_lr_gf16(is_final ? out0 : tmp[0], is_final ? out1 : tmp[1],
                                 stk[lv - 2u][0], stk[lv - 2u][1], cur[0], cur[1], tw[lv], len);
            if (!is_final) {
                std::memcpy(cur[0], tmp[0], len);
                std::memcpy(cur[1], tmp[1], len);
            }
            gg >>= 1u;
            lv = next_lv;
        }
        if (lv < dim) {
            std::memcpy(stk[lv - 2u][0], cur[0], len);
            std::memcpy(stk[lv - 2u][1], cur[1], len);
        }
    }
}

void avx2_fold_pow2_strip_gf16(uint8_t stk[22][2][kAvx2EvalStripBytes],
                               uint8_t* out0,
                               uint8_t* out1,
                               const ConstPlaneSlab& src,
                               uint32_t row_start,
                               uint32_t dim,
                               const uint16_t* tw,
                               size_t sb,
                               size_t len) noexcept {
    if (dim == 0u) {
        const size_t o = static_cast<size_t>(row_start) * src.row_stride + sb;
        std::memcpy(out0, src.p[0] + o, len);
        std::memcpy(out1, src.p[1] + o, len);
        return;
    }
    if (dim == 1u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(row_start + 1u) * src.row_stride + sb;
        avx2_combine_lr_gf16(out0, out1, src.p[0] + o0, src.p[1] + o0, src.p[0] + o1, src.p[1] + o1,
                             tw[0], len);
        return;
    }
    avx2_fold_r4_groups_gf16(stk, out0, out1, src, row_start, uint32_t{1u} << (dim - 2u), dim, true,
                             tw, sb, len);
}

void avx2_fold_r4_groups_gf32(uint8_t stk[22][4][kAvx2EvalStripBytes],
                              uint8_t* const out[4],
                              const ConstPlaneSlab& src,
                              uint32_t row_start,
                              uint32_t num_groups,
                              uint32_t dim,
                              bool write_out,
                              const uint32_t* tw,
                              size_t sb,
                              size_t len) noexcept {
    alignas(32) uint8_t cur[4][kAvx2EvalStripBytes];
    alignas(32) uint8_t tmp[4][kAvx2EvalStripBytes];
    uint8_t* const pcur[4] = {cur[0], cur[1], cur[2], cur[3]};
    uint8_t* const ptmp[4] = {tmp[0], tmp[1], tmp[2], tmp[3]};
    const uint8_t* const ccur[4] = {cur[0], cur[1], cur[2], cur[3]};
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t rb = row_start + (g << 2u);
        const bool direct = write_out && (dim == 2u);
        avx2_r4_leaf_gf32(direct ? out : pcur, src, rb, tw[0], tw[1], sb, len);
        if (dim == 2u) {
            if (!write_out) {
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(stk[0][q], cur[q], len);
            }
            continue;
        }
        uint32_t lv = 2u;
        uint32_t gg = g;
        while ((gg & 1u) != 0u) {
            const uint32_t next_lv = lv + 1u;
            const bool is_final = write_out && (next_lv == dim);
            const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1], stk[lv - 2u][2],
                                            stk[lv - 2u][3]};
            avx2_combine_lr_gf32(is_final ? out : ptmp, pstk, ccur, tw[lv], len);
            if (!is_final) {
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(cur[q], tmp[q], len);
            }
            gg >>= 1u;
            lv = next_lv;
        }
        if (lv < dim) {
            for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(stk[lv - 2u][q], cur[q], len);
        }
    }
}

void avx2_fold_pow2_strip_gf32(uint8_t stk[22][4][kAvx2EvalStripBytes],
                               uint8_t* const out[4],
                               const ConstPlaneSlab& src,
                               uint32_t row_start,
                               uint32_t dim,
                               const uint32_t* tw,
                               size_t sb,
                               size_t len) noexcept {
    if (dim == 0u) {
        const size_t o = static_cast<size_t>(row_start) * src.row_stride + sb;
        for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(out[q], src.p[q] + o, len);
        return;
    }
    if (dim == 1u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(row_start + 1u) * src.row_stride + sb;
        const uint8_t* const p0[4] = {src.p[0] + o0, src.p[1] + o0, src.p[2] + o0, src.p[3] + o0};
        const uint8_t* const p1[4] = {src.p[0] + o1, src.p[1] + o1, src.p[2] + o1, src.p[3] + o1};
        avx2_combine_lr_gf32(out, p0, p1, tw[0], len);
        return;
    }
    avx2_fold_r4_groups_gf32(stk, out, src, row_start, uint32_t{1u} << (dim - 2u), dim, true, tw,
                             sb, len);
}

CHEETAH_NOINLINE void avx2_eval_point_gf8(uint8_t* dst,
                                          const uint8_t* src,
                                          size_t src_stride,
                                          uint32_t log_n,
                                          uint8_t eval_point,
                                          uint32_t shortened_log_q,
                                          size_t byte_begin,
                                          size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 8u || dst == nullptr || src == nullptr) return;
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        if (dst != src) std::memcpy(dst + byte_begin, src + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        avx2_combine_lr_gf8(dst + byte_begin, src + byte_begin, src + src_stride + byte_begin,
                            eval_point, nbytes);
        return;
    }
    uint8_t tw[8]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = static_cast<uint8_t>(kLocalTower.sq8[tw[s]] ^ tw[s]);
    }
    alignas(32) uint8_t stk[22][kAvx2EvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
            avx2_fold_pow2_strip_gf8(stk, dst + sb, src, src_stride, 0u, log_n, tw, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t p = log_n - 1u;
    const uint32_t q = shortened_log_q;
    const uint32_t h = uint32_t{1u} << p;
    const uint32_t q_rows = uint32_t{1u} << q;
    const uint8_t alpha = static_cast<uint8_t>(1u ^ tw[p]);
    uint8_t gamma = tw[p];
    for (uint32_t s = q; s < p; ++s) {
        const uint8_t sb_sp = static_cast<uint8_t>(kLocalTower.s_basis[s][p]);
        gamma = gf8_mul_lut(gamma, static_cast<uint8_t>(1u ^ sb_sp ^ tw[s]));
    }
    alignas(32) uint8_t a_total[kAvx2EvalStripBytes];
    alignas(32) uint8_t a_tail[kAvx2EvalStripBytes];
    alignas(32) uint8_t b_tail[kAvx2EvalStripBytes];
    alignas(32) uint8_t left1[kAvx2EvalStripBytes];
    alignas(32) uint8_t right1[kAvx2EvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            avx2_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb,
                                    len);
            avx2_fold_pow2_strip_gf8(stk, a_tail, src, src_stride, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total, a_tail, len);
            for (uint32_t lv = q; lv < p; ++lv) {
                avx2_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                avx2_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb,
                                        len);
            }
            avx2_combine_lr_gf8(left1, src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                src + static_cast<size_t>(h - 3u) * src_stride + sb, tw[0], len);
            avx2_combine_lr_gf8(a_tail, src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                src + static_cast<size_t>(h - 1u) * src_stride + sb, tw[0], len);
            avx2_combine_lr_gf8(a_total, left1, a_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                avx2_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else {
            if (p == 1u) {
                std::memcpy(a_tail, src + src_stride + sb, len);
                avx2_combine_lr_gf8(a_total, src + sb, a_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    avx2_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw,
                                            sb, len);
                }
                avx2_combine_lr_gf8(left1, src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                    src + static_cast<size_t>(h - 3u) * src_stride + sb, tw[0],
                                    len);
                std::memcpy(a_tail, src + static_cast<size_t>(h - 1u) * src_stride + sb, len);
                avx2_combine_lr_gf8(right1, src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                    a_tail, tw[0], len);
                avx2_combine_lr_gf8(a_total, left1, right1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    avx2_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                    std::memcpy(a_total, right1, len);
                }
            }
        }
        avx2_fold_pow2_strip_gf8(stk, b_tail, src, src_stride, 2u * h - q_rows, q, tw, sb, len);
        avx2_xor_buf(b_tail, a_tail, len);
        avx2_scale_gf8(dst + sb, a_total, alpha, len);
        avx2_mul_add_gf8(dst + sb, b_tail, gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void avx2_eval_point_gf16(uint8_t* d0,
                                           uint8_t* d1,
                                           ConstPlaneSlab src,
                                           uint32_t log_n,
                                           uint16_t eval_point,
                                           uint32_t shortened_log_q,
                                           size_t byte_begin,
                                           size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || d0 == nullptr || d1 == nullptr ||
        !avx2_slab2_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        if (d0 != src.p[0]) std::memcpy(d0 + byte_begin, src.p[0] + byte_begin, nbytes);
        if (d1 != src.p[1]) std::memcpy(d1 + byte_begin, src.p[1] + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        avx2_combine_lr_gf16(d0 + byte_begin, d1 + byte_begin, src.p[0] + byte_begin,
                             src.p[1] + byte_begin, src.p[0] + src.row_stride + byte_begin,
                             src.p[1] + src.row_stride + byte_begin, eval_point, nbytes);
        return;
    }
    uint16_t tw[16]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = static_cast<uint16_t>(gf16_sq_lut(tw[s]) ^ tw[s]);
    }
    alignas(32) uint8_t stk[22][2][kAvx2EvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
            avx2_fold_pow2_strip_gf16(stk, d0 + sb, d1 + sb, src, 0u, log_n, tw, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t p = log_n - 1u;
    const uint32_t q = shortened_log_q;
    const uint32_t h = uint32_t{1u} << p;
    const uint32_t q_rows = uint32_t{1u} << q;
    const uint16_t alpha = static_cast<uint16_t>(1u ^ tw[p]);
    uint16_t gamma = tw[p];
    for (uint32_t s = q; s < p; ++s) {
        const uint16_t sb_sp = static_cast<uint16_t>(kLocalTower.s_basis[s][p]);
        gamma = gf16_mul_lut(gamma, static_cast<uint16_t>(1u ^ sb_sp ^ tw[s]));
    }
    alignas(32) uint8_t a_total[2][kAvx2EvalStripBytes];
    alignas(32) uint8_t a_tail[2][kAvx2EvalStripBytes];
    alignas(32) uint8_t b_tail[2][kAvx2EvalStripBytes];
    alignas(32) uint8_t left1[2][kAvx2EvalStripBytes];
    alignas(32) uint8_t right1[2][kAvx2EvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            avx2_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            avx2_fold_pow2_strip_gf16(stk, a_tail[0], a_tail[1], src, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total[0], a_tail[0], len);
            std::memcpy(a_total[1], a_tail[1], len);
            for (uint32_t lv = q; lv < p; ++lv) {
                avx2_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                     a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                avx2_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb,
                                         len);
            }
            const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
            const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
            const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
            const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
            avx2_combine_lr_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4, src.p[0] + om3,
                                 src.p[1] + om3, tw[0], len);
            avx2_combine_lr_gf16(a_tail[0], a_tail[1], src.p[0] + om2, src.p[1] + om2,
                                 src.p[0] + om1, src.p[1] + om1, tw[0], len);
            avx2_combine_lr_gf16(a_total[0], a_total[1], left1[0], left1[1], a_tail[0], a_tail[1],
                                 tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                avx2_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                     a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                std::memcpy(a_tail[0], src.p[0] + o1, len);
                std::memcpy(a_tail[1], src.p[1] + o1, len);
                avx2_combine_lr_gf16(a_total[0], a_total[1], src.p[0] + sb, src.p[1] + sb,
                                     a_tail[0], a_tail[1], tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    avx2_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw,
                                             sb, len);
                }
                const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
                const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
                const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
                const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
                avx2_combine_lr_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4,
                                     src.p[0] + om3, src.p[1] + om3, tw[0], len);
                std::memcpy(a_tail[0], src.p[0] + om1, len);
                std::memcpy(a_tail[1], src.p[1] + om1, len);
                avx2_combine_lr_gf16(right1[0], right1[1], src.p[0] + om2, src.p[1] + om2,
                                     a_tail[0], a_tail[1], tw[0], len);
                avx2_combine_lr_gf16(a_total[0], a_total[1], left1[0], left1[1], right1[0],
                                     right1[1], tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    avx2_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                         a_total[0], a_total[1], tw[lv], len);
                    std::memcpy(a_total[0], right1[0], len);
                    std::memcpy(a_total[1], right1[1], len);
                }
            }
        }
        avx2_fold_pow2_strip_gf16(stk, b_tail[0], b_tail[1], src, 2u * h - q_rows, q, tw, sb, len);
        avx2_xor_buf(b_tail[0], a_tail[0], len);
        avx2_xor_buf(b_tail[1], a_tail[1], len);
        avx2_scale_gf16(d0 + sb, d1 + sb, a_total[0], a_total[1], alpha, len);
        avx2_mul_add_gf16(d0 + sb, d1 + sb, b_tail[0], b_tail[1], gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void avx2_eval_point_gf32(uint8_t* const dst[4],
                                           ConstPlaneSlab src,
                                           uint32_t log_n,
                                           uint32_t eval_point,
                                           uint32_t shortened_log_q,
                                           size_t byte_begin,
                                           size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim32 || dst == nullptr ||
        !avx2_slab4_valid(src)) {
        return;
    }
    uint8_t* const d[4] = {dst[0], dst[1], dst[2], dst[3]};
    if (d[0] == nullptr || d[1] == nullptr || d[2] == nullptr || d[3] == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (d[q] != src.p[q]) std::memcpy(d[q] + byte_begin, src.p[q] + byte_begin, nbytes);
        }
        return;
    }
    if (log_n == 1u) {
        uint8_t* const dp[4] = {d[0] + byte_begin, d[1] + byte_begin, d[2] + byte_begin,
                                d[3] + byte_begin};
        const uint8_t* const pr0[4] = {src.p[0] + byte_begin, src.p[1] + byte_begin,
                                       src.p[2] + byte_begin, src.p[3] + byte_begin};
        const size_t o1 = src.row_stride + byte_begin;
        const uint8_t* const pr1[4] = {src.p[0] + o1, src.p[1] + o1, src.p[2] + o1, src.p[3] + o1};
        avx2_combine_lr_gf32(dp, pr0, pr1, eval_point, nbytes);
        return;
    }
    uint32_t tw[24]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = gf32_sq_lut(tw[s]) ^ tw[s];
    }
    alignas(32) uint8_t stk[22][4][kAvx2EvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
            uint8_t* const dp[4] = {d[0] + sb, d[1] + sb, d[2] + sb, d[3] + sb};
            avx2_fold_pow2_strip_gf32(stk, dp, src, 0u, log_n, tw, sb, len);
            sb += len;
        }
        return;
    }
    const uint32_t p = log_n - 1u;
    const uint32_t q_dim = shortened_log_q;
    const uint32_t h = uint32_t{1u} << p;
    const uint32_t q_rows = uint32_t{1u} << q_dim;
    const uint32_t alpha = 1u ^ tw[p];
    uint32_t gamma = tw[p];
    for (uint32_t s = q_dim; s < p; ++s) {
        gamma = gf32_mul_lut(gamma, 1u ^ kLocalTower.s_basis[s][p] ^ tw[s]);
    }
    alignas(32) uint8_t a_total[4][kAvx2EvalStripBytes];
    alignas(32) uint8_t a_tail[4][kAvx2EvalStripBytes];
    alignas(32) uint8_t b_tail[4][kAvx2EvalStripBytes];
    alignas(32) uint8_t left1[4][kAvx2EvalStripBytes];
    alignas(32) uint8_t right1[4][kAvx2EvalStripBytes];
    uint8_t* const pa_tot[4] = {a_total[0], a_total[1], a_total[2], a_total[3]};
    uint8_t* const pa_tail[4] = {a_tail[0], a_tail[1], a_tail[2], a_tail[3]};
    uint8_t* const pb_tail[4] = {b_tail[0], b_tail[1], b_tail[2], b_tail[3]};
    uint8_t* const pleft1[4] = {left1[0], left1[1], left1[2], left1[3]};
    uint8_t* const pright1[4] = {right1[0], right1[1], right1[2], right1[3]};
    const uint8_t* const ca_tot[4] = {a_total[0], a_total[1], a_total[2], a_total[3]};
    const uint8_t* const ca_tail[4] = {a_tail[0], a_tail[1], a_tail[2], a_tail[3]};
    const uint8_t* const cb_tail[4] = {b_tail[0], b_tail[1], b_tail[2], b_tail[3]};
    const uint8_t* const cleft1[4] = {left1[0], left1[1], left1[2], left1[3]};
    const uint8_t* const cright1[4] = {right1[0], right1[1], right1[2], right1[3]};
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
        if (q_dim >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            avx2_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            avx2_fold_pow2_strip_gf32(stk, pa_tail, src, h - q_rows, q_dim, tw, sb, len);
            for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], a_tail[q], len);
            for (uint32_t lv = q_dim; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1], stk[lv - 2u][2],
                                                stk[lv - 2u][3]};
                avx2_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else if (q_dim == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                avx2_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            }
            const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
            const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
            const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
            const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
            const uint8_t* const pm4[4] = {src.p[0] + om4, src.p[1] + om4, src.p[2] + om4,
                                           src.p[3] + om4};
            const uint8_t* const pm3[4] = {src.p[0] + om3, src.p[1] + om3, src.p[2] + om3,
                                           src.p[3] + om3};
            const uint8_t* const pm2[4] = {src.p[0] + om2, src.p[1] + om2, src.p[2] + om2,
                                           src.p[3] + om2};
            const uint8_t* const pm1[4] = {src.p[0] + om1, src.p[1] + om1, src.p[2] + om1,
                                           src.p[3] + om1};
            avx2_combine_lr_gf32(pleft1, pm4, pm3, tw[0], len);
            avx2_combine_lr_gf32(pa_tail, pm2, pm1, tw[0], len);
            avx2_combine_lr_gf32(pa_tot, cleft1, ca_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1], stk[lv - 2u][2],
                                                stk[lv - 2u][3]};
                avx2_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                const uint8_t* const pr0[4] = {src.p[0] + sb, src.p[1] + sb, src.p[2] + sb,
                                               src.p[3] + sb};
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_tail[q], src.p[q] + o1, len);
                avx2_combine_lr_gf32(pa_tot, pr0, ca_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    avx2_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
                }
                const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
                const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
                const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
                const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
                const uint8_t* const pm4[4] = {src.p[0] + om4, src.p[1] + om4, src.p[2] + om4,
                                               src.p[3] + om4};
                const uint8_t* const pm3[4] = {src.p[0] + om3, src.p[1] + om3, src.p[2] + om3,
                                               src.p[3] + om3};
                const uint8_t* const pm2[4] = {src.p[0] + om2, src.p[1] + om2, src.p[2] + om2,
                                               src.p[3] + om2};
                avx2_combine_lr_gf32(pleft1, pm4, pm3, tw[0], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_tail[q], src.p[q] + om1, len);
                avx2_combine_lr_gf32(pright1, pm2, ca_tail, tw[0], len);
                avx2_combine_lr_gf32(pa_tot, cleft1, cright1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                    stk[lv - 2u][2], stk[lv - 2u][3]};
                    avx2_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                    for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
                }
            }
        }
        avx2_fold_pow2_strip_gf32(stk, pb_tail, src, 2u * h - q_rows, q_dim, tw, sb, len);
        for (uint32_t q = 0u; q < 4u; ++q) avx2_xor_buf(b_tail[q], a_tail[q], len);
        uint8_t* const dp[4] = {d[0] + sb, d[1] + sb, d[2] + sb, d[3] + sb};
        avx2_scale_gf32(dp, ca_tot, alpha, len);
        avx2_mul_add_gf32(dp, cb_tail, gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void avx2_eval_subcoset_small_gf8_impl(uint8_t* dst,
                                                        size_t dst_stride,
                                                        const uint8_t* src,
                                                        size_t src_stride,
                                                        uint32_t log_n,
                                                        uint32_t sub_log_n,
                                                        uint8_t z,
                                                        uint32_t shortened_log_q,
                                                        size_t byte_begin,
                                                        size_t byte_end) noexcept {
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            uint8_t* dp = dst + static_cast<size_t>(l) * dst_stride + byte_begin;
            const uint8_t* sp = src + static_cast<size_t>(l) * src_stride + byte_begin;
            if (dp != sp) std::memcpy(dp, sp, nbytes);
        }
        avx2_fft_gf8(dst, dst_stride, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint8_t w_all[8]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        w_all[s + 1u] = static_cast<uint8_t>(kLocalTower.sq8[w_all[s]] ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(32) uint8_t acc[16u * kAvx2EvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc + static_cast<size_t>(l) * kAvx2EvalStripBytes, 0, len);
        }
        if (!use_shortened) {
            const uint32_t d_hi = log_n - sub_log_n;
            const uint32_t num_grp = uint32_t{1u} << d_hi;
            uint8_t prod[9]{};
            for (uint32_t k = 0u; k <= d_hi; ++k) prod[k] = 1u;
            for (uint32_t a = 0u; a < num_grp; ++a) {
                const uint8_t wa = prod[0];
                if (wa != 0u) {
                    const uint32_t base = a << sub_log_n;
                    for (uint32_t l = 0u; l < m; ++l) {
                        avx2_mul_add_gf8(acc + static_cast<size_t>(l) * kAvx2EvalStripBytes,
                                         src + static_cast<size_t>(base + l) * src_stride + sb, wa,
                                         len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = ctz32_local(a + 1u);
                    const uint8_t nv = gf8_mul_lut(prod[tz + 1u], w_all[sub_log_n + tz]);
                    for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                }
            }
        } else {
            const uint32_t p = log_n - 1u;
            const uint32_t q = shortened_log_q;
            const uint32_t d_hi_p = p - sub_log_n;
            const uint32_t q_hi = q - sub_log_n;
            const uint32_t h_grp = uint32_t{1u} << d_hi_p;
            const uint32_t q_grp = uint32_t{1u} << q_hi;
            const uint8_t alpha = static_cast<uint8_t>(1u ^ w_all[p]);
            uint8_t gamma = w_all[p];
            uint8_t w_hi_tail = 1u;
            for (uint32_t s = q; s < p; ++s) {
                const uint8_t sb_sp = static_cast<uint8_t>(kLocalTower.s_basis[s][p]);
                gamma = gf8_mul_lut(gamma, static_cast<uint8_t>(1u ^ sb_sp ^ w_all[s]));
                w_hi_tail = gf8_mul_lut(w_hi_tail, w_all[s]);
            }
            const uint8_t beta_a = static_cast<uint8_t>(gf8_mul_lut(alpha, w_hi_tail) ^ gamma);
            auto accum_band = [&](uint32_t grp_base, uint32_t cnt, uint32_t dim_w,
                                  uint8_t scale) noexcept {
                if (scale == 0u) return;
                uint8_t prod[9]{};
                for (uint32_t k = 0u; k <= dim_w; ++k) prod[k] = scale;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint8_t wj = prod[0];
                    if (wj != 0u) {
                        const uint32_t base = (grp_base + j) << sub_log_n;
                        for (uint32_t l = 0u; l < m; ++l) {
                            avx2_mul_add_gf8(acc + static_cast<size_t>(l) * kAvx2EvalStripBytes,
                                             src + static_cast<size_t>(base + l) * src_stride + sb,
                                             wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = ctz32_local(j + 1u);
                        const uint8_t nv = gf8_mul_lut(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        fft_gf8_slab(acc, kAvx2EvalStripBytes, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memcpy(dst + static_cast<size_t>(l) * dst_stride + sb,
                        acc + static_cast<size_t>(l) * kAvx2EvalStripBytes, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void avx2_eval_subcoset_small_gf16_impl(PlaneSlab dst,
                                                         ConstPlaneSlab src,
                                                         uint32_t log_n,
                                                         uint32_t sub_log_n,
                                                         uint16_t z,
                                                         uint32_t shortened_log_q,
                                                         size_t byte_begin,
                                                         size_t byte_end) noexcept {
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.row_stride + byte_begin;
            if (dst.p[0] + doff != src.p[0] + soff) {
                std::memcpy(dst.p[0] + doff, src.p[0] + soff, nbytes);
            }
            if (dst.p[1] + doff != src.p[1] + soff) {
                std::memcpy(dst.p[1] + doff, src.p[1] + soff, nbytes);
            }
        }
        avx2_fft_gf16(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint16_t w_all[16]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        w_all[s + 1u] = static_cast<uint16_t>(gf16_sq_lut(w_all[s]) ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(32) uint8_t acc0[16u * kAvx2EvalStripBytes];
    alignas(32) uint8_t acc1[16u * kAvx2EvalStripBytes];
    const PlaneSlab acc_slab{{acc0, acc1, nullptr, nullptr}, kAvx2EvalStripBytes};
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc0 + static_cast<size_t>(l) * kAvx2EvalStripBytes, 0, len);
            std::memset(acc1 + static_cast<size_t>(l) * kAvx2EvalStripBytes, 0, len);
        }
        if (!use_shortened) {
            const uint32_t d_hi = log_n - sub_log_n;
            const uint32_t num_grp = uint32_t{1u} << d_hi;
            uint16_t prod[17]{};
            for (uint32_t k = 0u; k <= d_hi; ++k) prod[k] = 1u;
            for (uint32_t a = 0u; a < num_grp; ++a) {
                const uint16_t wa = prod[0];
                if (wa != 0u) {
                    const uint32_t base = a << sub_log_n;
                    for (uint32_t l = 0u; l < m; ++l) {
                        const size_t aoff = static_cast<size_t>(l) * kAvx2EvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        avx2_mul_add_gf16(acc0 + aoff, acc1 + aoff, src.p[0] + soff,
                                          src.p[1] + soff, wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = ctz32_local(a + 1u);
                    const uint16_t nv = gf16_mul_lut(prod[tz + 1u], w_all[sub_log_n + tz]);
                    for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                }
            }
        } else {
            const uint32_t p = log_n - 1u;
            const uint32_t q = shortened_log_q;
            const uint32_t d_hi_p = p - sub_log_n;
            const uint32_t q_hi = q - sub_log_n;
            const uint32_t h_grp = uint32_t{1u} << d_hi_p;
            const uint32_t q_grp = uint32_t{1u} << q_hi;
            const uint16_t alpha = static_cast<uint16_t>(1u ^ w_all[p]);
            uint16_t gamma = w_all[p];
            uint16_t w_hi_tail = 1u;
            for (uint32_t s = q; s < p; ++s) {
                const uint16_t sb_sp = static_cast<uint16_t>(kLocalTower.s_basis[s][p]);
                gamma = gf16_mul_lut(gamma, static_cast<uint16_t>(1u ^ sb_sp ^ w_all[s]));
                w_hi_tail = gf16_mul_lut(w_hi_tail, w_all[s]);
            }
            const uint16_t beta_a = static_cast<uint16_t>(gf16_mul_lut(alpha, w_hi_tail) ^ gamma);
            auto accum_band = [&](uint32_t grp_base, uint32_t cnt, uint32_t dim_w,
                                  uint16_t scale) noexcept {
                if (scale == 0u) return;
                uint16_t prod[17]{};
                for (uint32_t k = 0u; k <= dim_w; ++k) prod[k] = scale;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint16_t wj = prod[0];
                    if (wj != 0u) {
                        const uint32_t base = (grp_base + j) << sub_log_n;
                        for (uint32_t l = 0u; l < m; ++l) {
                            const size_t aoff = static_cast<size_t>(l) * kAvx2EvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            avx2_mul_add_gf16(acc0 + aoff, acc1 + aoff, src.p[0] + soff,
                                              src.p[1] + soff, wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = ctz32_local(j + 1u);
                        const uint16_t nv = gf16_mul_lut(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        fft_gf16_slab(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kAvx2EvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            std::memcpy(dst.p[0] + doff, acc0 + aoff, len);
            std::memcpy(dst.p[1] + doff, acc1 + aoff, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void avx2_eval_subcoset_small_gf32_impl(PlaneSlab dst,
                                                         ConstPlaneSlab src,
                                                         uint32_t log_n,
                                                         uint32_t sub_log_n,
                                                         uint32_t z,
                                                         uint32_t shortened_log_q,
                                                         size_t byte_begin,
                                                         size_t byte_end) noexcept {
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.row_stride + byte_begin;
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (dst.p[q] + doff != src.p[q] + soff) {
                    std::memcpy(dst.p[q] + doff, src.p[q] + soff, nbytes);
                }
            }
        }
        avx2_fft_gf32(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint32_t w_all[24]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        w_all[s + 1u] = gf32_sq_lut(w_all[s]) ^ w_all[s];
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(32) uint8_t acc[4][16u * kAvx2EvalStripBytes];
    const PlaneSlab acc_slab{{acc[0], acc[1], acc[2], acc[3]}, kAvx2EvalStripBytes};
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kAvx2EvalStripBytes, byte_end - sb);
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t l = 0u; l < m; ++l) {
                std::memset(acc[q] + static_cast<size_t>(l) * kAvx2EvalStripBytes, 0, len);
            }
        }
        if (!use_shortened) {
            const uint32_t d_hi = log_n - sub_log_n;
            const uint32_t num_grp = uint32_t{1u} << d_hi;
            uint32_t prod[25]{};
            for (uint32_t k = 0u; k <= d_hi; ++k) prod[k] = 1u;
            for (uint32_t a = 0u; a < num_grp; ++a) {
                const uint32_t wa = prod[0];
                if (wa != 0u) {
                    const uint32_t base = a << sub_log_n;
                    for (uint32_t l = 0u; l < m; ++l) {
                        const size_t aoff = static_cast<size_t>(l) * kAvx2EvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        avx2_mul_add_gf32_slab(acc_slab, aoff, src, soff, wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = ctz32_local(a + 1u);
                    const uint32_t nv = gf32_mul_lut(prod[tz + 1u], w_all[sub_log_n + tz]);
                    for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                }
            }
        } else {
            const uint32_t p = log_n - 1u;
            const uint32_t q_dim = shortened_log_q;
            const uint32_t d_hi_p = p - sub_log_n;
            const uint32_t q_hi = q_dim - sub_log_n;
            const uint32_t h_grp = uint32_t{1u} << d_hi_p;
            const uint32_t q_grp = uint32_t{1u} << q_hi;
            const uint32_t alpha = 1u ^ w_all[p];
            uint32_t gamma = w_all[p];
            uint32_t w_hi_tail = 1u;
            for (uint32_t s = q_dim; s < p; ++s) {
                gamma = gf32_mul_lut(gamma, 1u ^ kLocalTower.s_basis[s][p] ^ w_all[s]);
                w_hi_tail = gf32_mul_lut(w_hi_tail, w_all[s]);
            }
            const uint32_t beta_a = gf32_mul_lut(alpha, w_hi_tail) ^ gamma;
            auto accum_band = [&](uint32_t grp_base, uint32_t cnt, uint32_t dim_w,
                                  uint32_t scale) noexcept {
                if (scale == 0u) return;
                uint32_t prod[25]{};
                for (uint32_t k = 0u; k <= dim_w; ++k) prod[k] = scale;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint32_t wj = prod[0];
                    if (wj != 0u) {
                        const uint32_t base = (grp_base + j) << sub_log_n;
                        for (uint32_t l = 0u; l < m; ++l) {
                            const size_t aoff = static_cast<size_t>(l) * kAvx2EvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            avx2_mul_add_gf32_slab(acc_slab, aoff, src, soff, wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = ctz32_local(j + 1u);
                        const uint32_t nv = gf32_mul_lut(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        fft_gf32_slab(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kAvx2EvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(dst.p[q] + doff, acc[q] + aoff, len);
            }
        }
        sb += len;
    }
}

void avx2_eval_subcoset_small_gf8(uint8_t* dst,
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
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) return;
    const uint8_t z = static_cast<uint8_t>(shift ^ kLocalTower.omega8[sub_offset]);
    if (sub_log_n == 0u) {
        avx2_eval_point_gf8(dst, src, src_stride, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    avx2_eval_subcoset_small_gf8_impl(dst, dst_stride, src, src_stride, log_n, sub_log_n, z,
                                      shortened_log_q, byte_begin, byte_end);
}

void avx2_eval_subcoset_small_gf16(PlaneSlab dst,
                                   ConstPlaneSlab src,
                                   uint32_t log_n,
                                   uint32_t sub_log_n,
                                   uint32_t sub_offset,
                                   uint16_t shift,
                                   uint32_t shortened_log_q,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !avx2_slab2_valid(dst) || !avx2_slab2_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) return;
    const uint16_t z = static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(sub_offset)));
    if (sub_log_n == 0u) {
        avx2_eval_point_gf16(dst.p[0], dst.p[1], src, log_n, z, shortened_log_q, byte_begin,
                             byte_end);
        return;
    }
    avx2_eval_subcoset_small_gf16_impl(dst, src, log_n, sub_log_n, z, shortened_log_q, byte_begin,
                                       byte_end);
}

void avx2_eval_subcoset_small_gf32(PlaneSlab dst,
                                   ConstPlaneSlab src,
                                   uint32_t log_n,
                                   uint32_t sub_log_n,
                                   uint32_t sub_offset,
                                   uint32_t shift,
                                   uint32_t shortened_log_q,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim32 || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !avx2_slab4_valid(dst) || !avx2_slab4_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) return;
    const uint32_t z = shift ^ local_omega32(sub_offset);
    if (sub_log_n == 0u) {
        uint8_t* const drow[4] = {dst.p[0], dst.p[1], dst.p[2], dst.p[3]};
        avx2_eval_point_gf32(drow, src, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    avx2_eval_subcoset_small_gf32_impl(dst, src, log_n, sub_log_n, z, shortened_log_q, byte_begin,
                                       byte_end);
}

// ============================================================================
// 11. Sparse-Regime Row-Wise GF(2^32) Primitives (Track W-2, Pure AVX2)
// ============================================================================

void avx2_scale_rows_gf32(PlaneSlab dst,
                          ConstPlaneSlab src,
                          uint32_t num_rows,
                          const uint32_t* coeffs,
                          size_t byte_begin,
                          size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !avx2_slab4_valid(dst) ||
        !avx2_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        avx2_scale_gf32_slab(dst, doff, src, soff, coeffs[r], nbytes);
    }
}

void avx2_mul_add_rows_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !avx2_slab4_valid(dst) ||
        !avx2_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint32_t c = coeffs[r];
        if (c == 0u) continue;
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        avx2_mul_add_gf32_slab(dst, doff, src, soff, c, nbytes);
    }
}

// Fused single-pass 4-way GF(2^32) row MAC (<= 11/16 YMMs, 0 spills, exact s0 == dst safe).
CHEETAH_NOINLINE void avx2_mac4_row_slice_gf32(uint8_t* const dp[4],
                                               const uint8_t* const p0[4],
                                               const uint8_t* const p1[4],
                                               const uint8_t* const p2[4],
                                               const uint8_t* const p3[4],
                                               uint32_t k0,
                                               uint32_t k1,
                                               uint32_t k2,
                                               uint32_t k3,
                                               size_t nbytes) noexcept {
    if (k0 == 0u && k1 == 0u && k2 == 0u && k3 == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(dp[q], 0, nbytes);
        return;
    }
    const LocalTw32 tw0 = ((k0 >> 16u) != 0u) ? make_local_tw32(k0) : LocalTw32{};
    const LocalTw32 tw1 = ((k1 >> 16u) != 0u) ? make_local_tw32(k1) : LocalTw32{};
    const LocalTw32 tw2 = ((k2 >> 16u) != 0u) ? make_local_tw32(k2) : LocalTw32{};
    const LocalTw32 tw3 = ((k3 >> 16u) != 0u) ? make_local_tw32(k3) : LocalTw32{};
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        if (k0 != 0u) {
            avx2_gf32_mac_ymm(a0, a1, a2, a3,
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0[0] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0[1] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0[2] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0[3] + i)), k0,
                              &tw0, tbl_base, mask_0f);
        }
        if (k1 != 0u) {
            avx2_gf32_mac_ymm(a0, a1, a2, a3,
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1[0] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1[1] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1[2] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1[3] + i)), k1,
                              &tw1, tbl_base, mask_0f);
        }
        if (k2 != 0u) {
            avx2_gf32_mac_ymm(a0, a1, a2, a3,
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2[0] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2[1] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2[2] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2[3] + i)), k2,
                              &tw2, tbl_base, mask_0f);
        }
        if (k3 != 0u) {
            avx2_gf32_mac_ymm(a0, a1, a2, a3,
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3[0] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3[1] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3[2] + i)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3[3] + i)), k3,
                              &tw3, tbl_base, mask_0f);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[0] + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[1] + i), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[2] + i), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp[3] + i), a3);
    }
    if (nbytes - i >= 16u) {
        const __m128i mask_0f128 = _mm256_castsi256_si128(mask_0f);
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128();
        __m128i a3 = _mm_setzero_si128();
        if (k0 != 0u) {
            avx2_gf32_mac_xmm(a0, a1, a2, a3,
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[0] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[1] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[2] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0[3] + i)), k0,
                              &tw0, tbl_base, mask_0f128);
        }
        if (k1 != 0u) {
            avx2_gf32_mac_xmm(a0, a1, a2, a3,
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[0] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[1] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[2] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1[3] + i)), k1,
                              &tw1, tbl_base, mask_0f128);
        }
        if (k2 != 0u) {
            avx2_gf32_mac_xmm(a0, a1, a2, a3,
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[0] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[1] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[2] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2[3] + i)), k2,
                              &tw2, tbl_base, mask_0f128);
        }
        if (k3 != 0u) {
            avx2_gf32_mac_xmm(a0, a1, a2, a3,
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[0] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[1] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[2] + i)),
                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3[3] + i)), k3,
                              &tw3, tbl_base, mask_0f128);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[0] + i), a0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[1] + i), a1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[2] + i), a2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dp[3] + i), a3);
        i += 16u;
    }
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

void avx2_mac4_rows_gf32(PlaneSlab dst,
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
    if (num_rows == 0u || byte_begin >= byte_end || !avx2_slab4_valid(dst) ||
        !avx2_slab4_valid(s0) || !avx2_slab4_valid(s1) || !avx2_slab4_valid(s2) ||
        !avx2_slab4_valid(s3) || c0 == nullptr || c1 == nullptr || c2 == nullptr ||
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
        avx2_mac4_row_slice_gf32(dp, p0, p1, p2, p3, c0[r], c1[r], c2[r], c3[r], nbytes);
    }
}

// Single dual-128b-lane YMM VPSHUFB stream for w == 16 && r_off == 16:
// low 128b lane = [0..16) with cL, high 128b lane = [16..32) with cR (<= 11/16 YMMs, 0 spills!).
CHEETAH_FORCE_INLINE __m256i pack_dual16_tbl(const uint8_t* ptr_l, const uint8_t* ptr_r) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(load_16b_aligned(ptr_l)),
                                   load_16b_aligned(ptr_r), 1);
}

AVX2_HOT_INLINE void gf8_mac1_1tbl_dual16(__m256i& a0,
                                               __m256i x,
                                               const NibblePair* tbl_base,
                                               uint8_t cL,
                                               uint8_t cR,
                                               __m256i mask_0f) noexcept {
    if ((cL | cR) == 0u) return;
    const NibblePair* eL = &tbl_base[cL];
    const NibblePair* eR = &tbl_base[cR];
    AVX2_PIN_PTR(eL);
    AVX2_PIN_PTR(eR);
    {
        const __m256i lo = pack_dual16_tbl(eL->lo, eR->lo);
        a0 = _mm256_xor_si256(a0, _mm256_shuffle_epi8(lo, _mm256_and_si256(x, mask_0f)));
        AVX2_PIN_YMM(a0);
    }
    AVX2_PIN_PTR(eL);
    AVX2_PIN_PTR(eR);
    {
        const __m256i hi = pack_dual16_tbl(eL->hi, eR->hi);
        a0 = _mm256_xor_si256(
            a0, _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f)));
        AVX2_PIN_YMM(a0);
    }
}

AVX2_HOT_INLINE void gf8_mac2_1tbl_dual16(__m256i& a0,
                                               __m256i& a1,
                                               __m256i x,
                                               const NibblePair* tbl_base,
                                               uint8_t cL,
                                               uint8_t cR,
                                               __m256i mask_0f) noexcept {
    if ((cL | cR) == 0u) return;
    const NibblePair* eL = &tbl_base[cL];
    const NibblePair* eR = &tbl_base[cR];
    AVX2_PIN_PTR(eL);
    AVX2_PIN_PTR(eR);
    {
        const __m256i lo = pack_dual16_tbl(eL->lo, eR->lo);
        const __m256i t = _mm256_shuffle_epi8(lo, _mm256_and_si256(x, mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        a1 = _mm256_xor_si256(a1, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
    }
    AVX2_PIN_PTR(eL);
    AVX2_PIN_PTR(eR);
    {
        const __m256i hi = pack_dual16_tbl(eL->hi, eR->hi);
        const __m256i t =
            _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f));
        a0 = _mm256_xor_si256(a0, t);
        a1 = _mm256_xor_si256(a1, t);
        AVX2_PIN_YMM(a0);
        AVX2_PIN_YMM(a1);
    }
}

AVX2_HOT_INLINE void gf8_mac4_1tbl_dual16(__m256i& a0,
                                               __m256i& a1,
                                               __m256i& a2,
                                               __m256i& a3,
                                               __m256i x,
                                               const NibblePair* tbl_base,
                                               uint8_t cL,
                                               uint8_t cR,
                                               __m256i mask_0f) noexcept {
    if ((cL | cR) == 0u) return;
    const NibblePair* eL = &tbl_base[cL];
    const NibblePair* eR = &tbl_base[cR];
    AVX2_PIN_PTR(eL);
    AVX2_PIN_PTR(eR);
    {
        const __m256i lo = pack_dual16_tbl(eL->lo, eR->lo);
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
    AVX2_PIN_PTR(eL);
    AVX2_PIN_PTR(eR);
    {
        const __m256i hi = pack_dual16_tbl(eL->hi, eR->hi);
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

AVX2_HOT_INLINE void avx2_gf32_dual16_mac_ymm(__m256i& a0,
                                                   __m256i& a1,
                                                   __m256i& a2,
                                                   __m256i& a3,
                                                   const uint8_t* sp0,
                                                   const uint8_t* sp1,
                                                   const uint8_t* sp2,
                                                   const uint8_t* sp3,
                                                   uint32_t cL,
                                                   uint32_t cR,
                                                   const NibblePair* tbl_base,
                                                   __m256i mask_0f) noexcept {
    if (cL == 0u && cR == 0u) return;
    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp0));
    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp1));
    __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp2));
    __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp3));
    const LocalTw32 twL = make_local_tw32(cL);
    const LocalTw32 twR = make_local_tw32(cR);
    const uint8_t* kL = twL.k;
    const uint8_t* kR = twR.k;
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac4_1tbl_dual16(a0, a1, a2, a3, x0, tbl_base, kL[0], kR[0], mask_0f);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac2_1tbl_dual16(a0, a2, x1, tbl_base, kL[1], kR[1], mask_0f);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac2_1tbl_dual16(a1, a3, _mm256_xor_si256(x0, x1), tbl_base, kL[2], kR[2], mask_0f);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac2_1tbl_dual16(a0, a1, x2, tbl_base, kL[3], kR[3], mask_0f);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac1_1tbl_dual16(a0, x3, tbl_base, kL[4], kR[4], mask_0f);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac1_1tbl_dual16(a1, _mm256_xor_si256(x2, x3), tbl_base, kL[5], kR[5], mask_0f);
    x0 = _mm256_xor_si256(x0, x2);
    x1 = _mm256_xor_si256(x1, x3);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac2_1tbl_dual16(a2, a3, x0, tbl_base, kL[6], kR[6], mask_0f);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac1_1tbl_dual16(a2, x1, tbl_base, kL[7], kR[7], mask_0f);
    AVX2_PIN_PTR(kL);
    AVX2_PIN_PTR(kR);
    gf8_mac1_1tbl_dual16(a3, _mm256_xor_si256(x0, x1), tbl_base, kL[8], kR[8], mask_0f);
}

CHEETAH_NOINLINE void avx2_mac4_dual16_rows_gf32(PlaneSlab dst,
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
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t od = static_cast<size_t>(r) * dst.row_stride;
        const size_t o0 = static_cast<size_t>(r) * s0.row_stride;
        const size_t o1 = static_cast<size_t>(r) * s1.row_stride;
        const size_t o2 = static_cast<size_t>(r) * s2.row_stride;
        const size_t o3 = static_cast<size_t>(r) * s3.row_stride;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        avx2_gf32_dual16_mac_ymm(a0, a1, a2, a3, s0.p[0] + o0, s0.p[1] + o0, s0.p[2] + o0,
                                 s0.p[3] + o0, cL0[r], cR0[r], tbl_base, mask_0f);
        avx2_gf32_dual16_mac_ymm(a0, a1, a2, a3, s1.p[0] + o1, s1.p[1] + o1, s1.p[2] + o1,
                                 s1.p[3] + o1, cL1[r], cR1[r], tbl_base, mask_0f);
        avx2_gf32_dual16_mac_ymm(a0, a1, a2, a3, s2.p[0] + o2, s2.p[1] + o2, s2.p[2] + o2,
                                 s2.p[3] + o2, cL2[r], cR2[r], tbl_base, mask_0f);
        avx2_gf32_dual16_mac_ymm(a0, a1, a2, a3, s3.p[0] + o3, s3.p[1] + o3, s3.p[2] + o3,
                                 s3.p[3] + o3, cL3[r], cR3[r], tbl_base, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[0] + od), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[1] + od), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[2] + od), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.p[3] + od), a3);
    }
}

void avx2_mac4_dual_rows_gf32(PlaneSlab dst,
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
    if (num_rows == 0u || w == 0u || w > r_off ||
        r_off > (~size_t{0u} - w) || !avx2_slab4_valid(dst) ||
        !avx2_slab4_valid(s0) || !avx2_slab4_valid(s1) || !avx2_slab4_valid(s2) ||
        !avx2_slab4_valid(s3) || cL0 == nullptr || cL1 == nullptr || cL2 == nullptr ||
        cL3 == nullptr || cR0 == nullptr || cR1 == nullptr || cR2 == nullptr || cR3 == nullptr) {
        return;
    }
    if (w == 16u && r_off == 16u) {
        avx2_mac4_dual16_rows_gf32(dst, s0, s1, s2, s3, num_rows, cL0, cL1, cL2, cL3, cR0, cR1, cR2,
                                   cR3);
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
            avx2_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cL0[r], cL1[r], cL2[r], cL3[r], w);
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
            avx2_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cR0[r], cR1[r], cR2[r], cR3[r], w);
        }
    }
}

// ============================================================================
// Pure-POD KernelTable Export
// ============================================================================

constexpr KernelTable kAvx2KernelTable{
    IsaLevel::Avx2,
    "AVX2",
    &avx2_xor_buf,
    &avx2_apply_affine_gf8,
    &avx2_scale_gf8,
    &avx2_mul_add_gf8,
    &avx2_scale_gf16,
    &avx2_mul_add_gf16,
    &avx2_scale_gf32,
    &avx2_mul_add_gf32,
    &avx2_bfly_r2_fwd_gf8,
    &avx2_bfly_r2_inv_gf8,
    &avx2_bfly_r2_fwd_gf16,
    &avx2_bfly_r2_inv_gf16,
    &avx2_bfly_r2_fwd_gf32,
    &avx2_bfly_r2_inv_gf32,
    &avx2_matmul_gf8,
    &avx2_matmul_gf16,
    &avx2_matmul_gf32,
    &avx2_fft_gf8,
    &avx2_ifft_gf8,
    &avx2_fft_gf16,
    &avx2_ifft_gf16,
    &avx2_fft_gf32,
    &avx2_ifft_gf32,
    &avx2_ifft_pruned_gf8,
    &avx2_ifft_pruned_gf16,
    &avx2_ifft_pruned_gf32,
    &avx2_fft_subcoset_gf8,
    &avx2_fft_subcoset_gf16,
    &avx2_fft_subcoset_gf32,
    &avx2_fft_targets_gf8,
    &avx2_fft_targets_gf16,
    &avx2_fft_targets_gf32,
    &avx2_ifft_online_step_gf8,
    &avx2_ifft_online_step_gf16,
    &avx2_ifft_online_step_gf32,
    &avx2_deriv_novel_plane,
    &detail::scalar_batch_inv_gf16,
    &detail::scalar_batch_inv_gf32,
    &detail::scalar_lch_fft_1d_gf16,
    &detail::scalar_lch_ifft_1d_gf16,
    &avx2_eval_point_gf8,
    &avx2_eval_point_gf16,
    &avx2_eval_point_gf32,
    &avx2_eval_subcoset_small_gf8,
    &avx2_eval_subcoset_small_gf16,
    &avx2_eval_subcoset_small_gf32,
    &detail::scalar_mul_vec_gf32,
    &avx2_scale_rows_gf32,
    &avx2_mul_add_rows_gf32,
    &avx2_mac4_rows_gf32,
    &avx2_mac4_dual_rows_gf32,
};

static_assert(detail::kernel_table_slots_complete(kAvx2KernelTable),
              "kAvx2KernelTable must explicitly bind all 51 KernelTable slots");
static_assert(detail::kernel_table_ext_scalar_slot_count(kAvx2KernelTable) <= 5u,
              "kAvx2KernelTable scalar-slot ratchet exceeded (max 5 direct scalar slots)");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx2() noexcept {
    return kAvx2KernelTable;
}

}  // namespace detail

}  // namespace serval

#endif  // defined(__x86_64__) || defined(_M_X64)
