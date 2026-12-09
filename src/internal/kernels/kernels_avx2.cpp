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
//     Fused R4/R2, PhiLCH32 R2, and L2-tiled Cauchy matmul (0 YMM stack spills).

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
#include <immintrin.h>

namespace serval {

namespace {

// ============================================================================
// 0. Strictly Private Tables, Barriers & Scalar Helpers (Zero COMDAT!)
// ============================================================================

#if defined(_MSC_VER)
# define AVX2_PIN_PTR(p) ((void)0)
# define AVX2_PIN_YMM(v) ((void)0)
#else
# define AVX2_PIN_PTR(p) asm volatile("" : "+r"(p))
# define AVX2_PIN_YMM(v) asm volatile("" : "+x"(v))
#endif

inline constexpr uint8_t kLocalAlpha = 0x20u;
inline constexpr uint16_t kLocalBeta = 0x2000u;
inline constexpr uint64_t kLocalAffineId = 0x0102040810204080ull;
inline constexpr uint8_t kLocalCantor8[8] = {
    0x01u, 0xBCu, 0x5Cu, 0x0Cu, 0xAEu, 0x5Au, 0x0Eu, 0x84u,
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
            cur = static_cast<uint8_t>(cur ^ 0x1Bu);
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
    const __m256i lo_tbl = bcast_16b_aligned(np.lo);
    const __m256i hi_tbl = bcast_16b_aligned(np.hi);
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
    const __m256i lo_tbl = bcast_16b_aligned(np.lo);
    const __m256i hi_tbl = bcast_16b_aligned(np.hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            x[i] = static_cast<uint8_t>(a ^ y[i]);
            y[i] = a;
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m256i lo_tbl = bcast_16b_aligned(np.lo);
    const __m256i hi_tbl = bcast_16b_aligned(np.hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i + 32u), _mm256_xor_si256(nx1, b1));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
        const __m256i nx0 = _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x + i), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_xor_si256(nx0, b0));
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
        for (; i < nbytes; ++i) {
            const uint8_t a = x[i];
            const uint8_t b = y[i];
            x[i] = b;
            y[i] = static_cast<uint8_t>(a ^ b);
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m256i lo_tbl = bcast_16b_aligned(np.lo);
    const __m256i hi_tbl = bcast_16b_aligned(np.hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
        for (; i < nbytes; ++i) {
            const uint8_t a = sx[i];
            dx[i] = static_cast<uint8_t>(a ^ sy[i]);
            dy[i] = a;
        }
        return;
    }
    const NibblePair& np = kNibbleTbl.entry[w];
    const __m256i lo_tbl = bcast_16b_aligned(np.lo);
    const __m256i hi_tbl = bcast_16b_aligned(np.hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i + 32u), _mm256_xor_si256(nx1, b1));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sx + i));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sy + i));
        const __m256i nx0 = _mm256_xor_si256(a0, gf8_mul_vec(b0, lo_tbl, hi_tbl, mask_0f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dx + i), nx0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dy + i), _mm256_xor_si256(nx0, b0));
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
    const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    const __m256i tbl_lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m256i tbl_hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m256i tbl_lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m256i tbl_hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m256i tbl_lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m256i tbl_hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    const __m256i lo0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].lo);
    const __m256i hi0 = bcast_16b_aligned(kNibbleTbl.entry[tw.k0].hi);
    const __m256i lo1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].lo);
    const __m256i hi1 = bcast_16b_aligned(kNibbleTbl.entry[tw.k1].hi);
    const __m256i lo2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].lo);
    const __m256i hi2 = bcast_16b_aligned(kNibbleTbl.entry[tw.k2].hi);
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t i = 0u;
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
    if (dst_x.p[0] + odx == src.p[0] + osx && dst_x.p[1] + odx == src.p[1] + osx &&
        dst_x.p[2] + odx == src.p[2] + osx && dst_x.p[3] + odx == src.p[3] + osx &&
        dst_y.p[0] + ody == src.p[0] + osy && dst_y.p[1] + ody == src.p[1] + osy &&
        dst_y.p[2] + ody == src.p[2] + osy && dst_y.p[3] + ody == src.p[3] + osy) {
        avx2_bfly_r2_fwd_gf32_slab(dst_x, odx, dst_y, ody, w, nbytes);
        return;
    }
    if (nbytes == 0u) return;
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
    size_t i = 0u;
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
    size_t i = 0u;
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

// --- PhiLCH16 Fused Radix-4 (8 data + 1 mask + 1-table MAC -> peak <= 12 YMMs, 0 spills!) ---

CHEETAH_FORCE_INLINE void gf16_mac_1tbl(__m256i& acc_lo,
                                        __m256i& acc_hi,
                                        __m256i x_lo,
                                        __m256i x_hi,
                                        const LocalTw16* tw,
                                        const NibblePair* tbl_base,
                                        __m256i mask_0f) noexcept {
    AVX2_PIN_PTR(tw);
    gf8_mac2_1tbl(acc_lo, acc_hi, x_lo, tbl_base, tw->k0, mask_0f);
    AVX2_PIN_PTR(tw);
    gf8_mac1_1tbl(acc_lo, x_hi, tbl_base, tw->k1, mask_0f);
    AVX2_PIN_PTR(tw);
    gf8_mac1_1tbl(acc_hi, _mm256_xor_si256(x_lo, x_hi), tbl_base, tw->k2, mask_0f);
}

// Dual Karatsuba MAC sharing ONE twiddle, 1 LUT pair at a time (<= 12 YMMs peak!).
CHEETAH_FORCE_INLINE void gf16_mac2_1pair(__m256i& a0_lo,
                                          __m256i& a0_hi,
                                          __m256i x0_lo,
                                          __m256i x0_hi,
                                          __m256i& a1_lo,
                                          __m256i& a1_hi,
                                          __m256i x1_lo,
                                          __m256i x1_hi,
                                          const LocalTw16* tw,
                                          const NibblePair* tbl_base,
                                          __m256i mask_0f) noexcept {
    AVX2_PIN_PTR(tw);
    {
        const NibblePair* e0 = &tbl_base[tw->k0];
        AVX2_PIN_PTR(e0);
        const __m256i lo = bcast_16b_aligned(e0->lo);
        {
            const __m256i p0 = _mm256_shuffle_epi8(lo, _mm256_and_si256(x0_lo, mask_0f));
            a0_lo = _mm256_xor_si256(a0_lo, p0);
            a0_hi = _mm256_xor_si256(a0_hi, p0);
            const __m256i q0 = _mm256_shuffle_epi8(lo, _mm256_and_si256(x1_lo, mask_0f));
            a1_lo = _mm256_xor_si256(a1_lo, q0);
            a1_hi = _mm256_xor_si256(a1_hi, q0);
        }
        AVX2_PIN_PTR(e0);
        const __m256i hi = bcast_16b_aligned(e0->hi);
        {
            const __m256i p0 = _mm256_shuffle_epi8(
                hi, _mm256_and_si256(_mm256_srli_epi16(x0_lo, 4), mask_0f));
            a0_lo = _mm256_xor_si256(a0_lo, p0);
            a0_hi = _mm256_xor_si256(a0_hi, p0);
            const __m256i q0 = _mm256_shuffle_epi8(
                hi, _mm256_and_si256(_mm256_srli_epi16(x1_lo, 4), mask_0f));
            a1_lo = _mm256_xor_si256(a1_lo, q0);
            a1_hi = _mm256_xor_si256(a1_hi, q0);
        }
    }
    AVX2_PIN_PTR(tw);
    {
        const NibblePair* e1 = &tbl_base[tw->k1];
        AVX2_PIN_PTR(e1);
        const __m256i lo = bcast_16b_aligned(e1->lo);
        a0_lo = _mm256_xor_si256(a0_lo, _mm256_shuffle_epi8(lo, _mm256_and_si256(x0_hi, mask_0f)));
        a1_lo = _mm256_xor_si256(a1_lo, _mm256_shuffle_epi8(lo, _mm256_and_si256(x1_hi, mask_0f)));
        AVX2_PIN_PTR(e1);
        const __m256i hi = bcast_16b_aligned(e1->hi);
        a0_lo = _mm256_xor_si256(
            a0_lo, _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(x0_hi, 4), mask_0f)));
        a1_lo = _mm256_xor_si256(
            a1_lo, _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(x1_hi, 4), mask_0f)));
    }
    AVX2_PIN_PTR(tw);
    {
        const NibblePair* e2 = &tbl_base[tw->k2];
        AVX2_PIN_PTR(e2);
        const __m256i lo = bcast_16b_aligned(e2->lo);
        const __m256i hi = bcast_16b_aligned(e2->hi);
        a0_hi = gf8_mul_xor_vec(a0_hi, _mm256_xor_si256(x0_lo, x0_hi), lo, hi, mask_0f);
        AVX2_PIN_YMM(a0_hi);
        a1_hi = gf8_mul_xor_vec(a1_hi, _mm256_xor_si256(x1_lo, x1_hi), lo, hi, mask_0f);
        AVX2_PIN_YMM(a1_hi);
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
CHEETAH_NOINLINE void avx2_gf16_r4_fwd_t(uint8_t* CHEETAH_RESTRICT base0,
                                         uint8_t* CHEETAH_RESTRICT base1,
                                         size_t row_step,
                                         const LocalTw16* CHEETAH_RESTRICT tw3,
                                         const uint16_t* CHEETAH_RESTRICT raw_tw3,
                                         size_t nbytes) noexcept {
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 32u; pos += 32u) {
        const LocalTw16* tw = tw3;
        AVX2_PIN_PTR(tw);
        uint8_t* q0 = base0 + pos;
        uint8_t* q1 = base1 + pos;

        __m256i a0_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0));
        __m256i a0_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1));
        __m256i a1_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step1));
        __m256i a1_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + step1));
        __m256i a2_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step2));
        __m256i a2_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + step2));
        __m256i a3_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step3));
        __m256i a3_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + step3));

        if constexpr (!Z02) {
            if constexpr (Sub02) {
                const NibblePair* e0 = &tbl_base[tw[0].k0];
                AVX2_PIN_PTR(e0);
                const __m256i lo = bcast_16b_aligned(e0->lo);
                const __m256i hi = bcast_16b_aligned(e0->hi);
                a0_lo = gf8_mul_xor_vec(a0_lo, a2_lo, lo, hi, mask_0f);
                a0_hi = gf8_mul_xor_vec(a0_hi, a2_hi, lo, hi, mask_0f);
                a1_lo = gf8_mul_xor_vec(a1_lo, a3_lo, lo, hi, mask_0f);
                a1_hi = gf8_mul_xor_vec(a1_hi, a3_hi, lo, hi, mask_0f);
            } else {
                gf16_mac2_1pair(a0_lo, a0_hi, a2_lo, a2_hi, a1_lo, a1_hi, a3_lo, a3_hi, &tw[0],
                                tbl_base, mask_0f);
            }
        }
        a2_lo = _mm256_xor_si256(a2_lo, a0_lo);
        a2_hi = _mm256_xor_si256(a2_hi, a0_hi);
        a3_lo = _mm256_xor_si256(a3_lo, a1_lo);
        a3_hi = _mm256_xor_si256(a3_hi, a1_hi);

        // Stage lo half 0 (tw[1]): store (a0, a1) immediately to free 4 YMMs!
        gf16_mac_1tbl(a0_lo, a0_hi, a1_lo, a1_hi, &tw[1], tbl_base, mask_0f);
        a1_lo = _mm256_xor_si256(a1_lo, a0_lo);
        a1_hi = _mm256_xor_si256(a1_hi, a0_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), a0_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1), a0_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step1), a1_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step1), a1_hi);

        // Stage lo half 1 (tw[2]): only 4 data YMMs live!
        gf16_mac_1tbl(a2_lo, a2_hi, a3_lo, a3_hi, &tw[2], tbl_base, mask_0f);
        a3_lo = _mm256_xor_si256(a3_lo, a2_lo);
        a3_hi = _mm256_xor_si256(a3_hi, a2_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step2), a2_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step2), a2_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step3), a3_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step3), a3_hi);
    }
    if (pos < nbytes) {
        gf16_r4_fwd_tail(base0, base1, row_step, raw_tw3, pos, nbytes);
    }
}

template <bool Z02, bool Sub02>
CHEETAH_NOINLINE void avx2_gf16_r4_inv_t(uint8_t* CHEETAH_RESTRICT base0,
                                         uint8_t* CHEETAH_RESTRICT base1,
                                         size_t row_step,
                                         const LocalTw16* CHEETAH_RESTRICT tw3,
                                         const uint16_t* CHEETAH_RESTRICT raw_tw3,
                                         size_t nbytes) noexcept {
    const size_t step1 = row_step;
    const size_t step2 = 2u * row_step;
    const size_t step3 = 3u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);

    size_t pos = 0u;
    for (; nbytes - pos >= 32u; pos += 32u) {
        const LocalTw16* tw = tw3;
        AVX2_PIN_PTR(tw);
        uint8_t* q0 = base0 + pos;
        uint8_t* q1 = base1 + pos;

        // Stage lo inv half 0 (tw[1]): only 4 data YMMs live!
        __m256i a0_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0));
        __m256i a0_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1));
        __m256i a1_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step1));
        __m256i a1_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + step1));
        a1_lo = _mm256_xor_si256(a1_lo, a0_lo);
        a1_hi = _mm256_xor_si256(a1_hi, a0_hi);
        gf16_mac_1tbl(a0_lo, a0_hi, a1_lo, a1_hi, &tw[1], tbl_base, mask_0f);
        AVX2_PIN_YMM(a0_lo);
        AVX2_PIN_YMM(a0_hi);
        AVX2_PIN_YMM(a1_lo);
        AVX2_PIN_YMM(a1_hi);

        // Stage lo inv half 1 (tw[2]): 8 data + 1 mask + 2 scratch = 11 YMMs!
        __m256i a2_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step2));
        __m256i a2_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + step2));
        __m256i a3_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + step3));
        __m256i a3_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + step3));
        a3_lo = _mm256_xor_si256(a3_lo, a2_lo);
        a3_hi = _mm256_xor_si256(a3_hi, a2_hi);
        gf16_mac_1tbl(a2_lo, a2_hi, a3_lo, a3_hi, &tw[2], tbl_base, mask_0f);

        // Stage hi inv: a2, a3 are FINAL right after XOR -> store immediately!
        a2_lo = _mm256_xor_si256(a2_lo, a0_lo);
        a2_hi = _mm256_xor_si256(a2_hi, a0_hi);
        a3_lo = _mm256_xor_si256(a3_lo, a1_lo);
        a3_hi = _mm256_xor_si256(a3_hi, a1_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step2), a2_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step2), a2_hi);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step3), a3_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step3), a3_hi);

        if constexpr (!Z02) {
            if constexpr (Sub02) {
                const NibblePair* e0 = &tbl_base[tw[0].k0];
                AVX2_PIN_PTR(e0);
                const __m256i lo = bcast_16b_aligned(e0->lo);
                const __m256i hi = bcast_16b_aligned(e0->hi);
                a0_lo = gf8_mul_xor_vec(a0_lo, a2_lo, lo, hi, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), a0_lo);
                a0_hi = gf8_mul_xor_vec(a0_hi, a2_hi, lo, hi, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1), a0_hi);
                a1_lo = gf8_mul_xor_vec(a1_lo, a3_lo, lo, hi, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step1), a1_lo);
                a1_hi = gf8_mul_xor_vec(a1_hi, a3_hi, lo, hi, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step1), a1_hi);
            } else {
                gf16_mac_1tbl(a0_lo, a0_hi, a2_lo, a2_hi, &tw[0], tbl_base, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), a0_lo);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1), a0_hi);
                gf16_mac_1tbl(a1_lo, a1_hi, a3_lo, a3_hi, &tw[0], tbl_base, mask_0f);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step1), a1_lo);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step1), a1_hi);
            }
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0), a0_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1), a0_hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q0 + step1), a1_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q1 + step1), a1_hi);
        }
    }
    if (pos < nbytes) {
        gf16_r4_inv_tail(base0, base1, row_step, raw_tw3, pos, nbytes);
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
    if ((tw02 >> 8u) == 0u && (tw01 >> 8u) == 0u && (tw23 >> 8u) == 0u) {
        const uint8_t w02 = static_cast<uint8_t>(tw02);
        const uint8_t w01 = static_cast<uint8_t>(tw01);
        const uint8_t w23 = static_cast<uint8_t>(tw23);
        avx2_gf8_r4_fwd_group(base0, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        avx2_gf8_r4_fwd_group(base1, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        return;
    }
    const LocalTw16 tw3[3] = {make_local_tw16(tw02), make_local_tw16(tw01), make_local_tw16(tw23)};
    const uint16_t raw3[3] = {tw02, tw01, tw23};
    if (tw02 == 0u) {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            const size_t off = static_cast<size_t>(j) * row_stride;
            avx2_gf16_r4_fwd_t<true, false>(base0 + off, base1 + off, row_step, tw3, raw3, nbytes);
        }
    } else if (tw3[0].is_sub != 0u) {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            const size_t off = static_cast<size_t>(j) * row_stride;
            avx2_gf16_r4_fwd_t<false, true>(base0 + off, base1 + off, row_step, tw3, raw3, nbytes);
        }
    } else {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            const size_t off = static_cast<size_t>(j) * row_stride;
            avx2_gf16_r4_fwd_t<false, false>(base0 + off, base1 + off, row_step, tw3, raw3, nbytes);
        }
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
    if ((tw02 >> 8u) == 0u && (tw01 >> 8u) == 0u && (tw23 >> 8u) == 0u) {
        const uint8_t w02 = static_cast<uint8_t>(tw02);
        const uint8_t w01 = static_cast<uint8_t>(tw01);
        const uint8_t w23 = static_cast<uint8_t>(tw23);
        avx2_gf8_r4_inv_group(base0, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        avx2_gf8_r4_inv_group(base1, row_stride, stride_rows, row_step, nbytes, w02, w01, w23);
        return;
    }
    const LocalTw16 tw3[3] = {make_local_tw16(tw02), make_local_tw16(tw01), make_local_tw16(tw23)};
    const uint16_t raw3[3] = {tw02, tw01, tw23};
    if (tw02 == 0u) {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            const size_t off = static_cast<size_t>(j) * row_stride;
            avx2_gf16_r4_inv_t<true, false>(base0 + off, base1 + off, row_step, tw3, raw3, nbytes);
        }
    } else if (tw3[0].is_sub != 0u) {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            const size_t off = static_cast<size_t>(j) * row_stride;
            avx2_gf16_r4_inv_t<false, true>(base0 + off, base1 + off, row_step, tw3, raw3, nbytes);
        }
    } else {
        for (uint32_t j = 0u; j < stride_rows; ++j) {
            const size_t off = static_cast<size_t>(j) * row_stride;
            avx2_gf16_r4_inv_t<false, false>(base0 + off, base1 + off, row_step, tw3, raw3, nbytes);
        }
    }
}

// ============================================================================
// 4. L2-Tiled Dense / Cauchy Matrix-Matrix Multiply (0 YMM Spills!)
// ============================================================================

// ============================================================================
// 4. L1/L2-Tiled Cauchy MatMul (kSrcBatch = 32 Pre-Packed Column Tiles, 0 Spills)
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

struct Mat16Entry {
    uint8_t k0;
    uint8_t k1;  // alpha_mul[w1]
    uint8_t k2;  // k0 ^ w1
    uint8_t w1;
};

template <int Rows>
CHEETAH_NOINLINE void avx2_matmul_gf16_tile(uint8_t* const d0[Rows],
                                            uint8_t* const d1[Rows],
                                            const uint8_t* const* sp0,
                                            const uint8_t* const* sp1,
                                            const Mat16Entry* mt,
                                            const uint8_t* col_flags,
                                            const uint16_t* raw_m,
                                            uint32_t num_cols,
                                            size_t len,
                                            bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t pos = 0u;
    for (; len - pos >= 32u; pos += 32u) {
        __m256i a0[Rows];
        __m256i a1[Rows];
        if (accumulate) {
            for (int r = 0; r < Rows; ++r) {
                a0[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0[r] + pos));
                a1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1[r] + pos));
            }
        } else {
            for (int r = 0; r < Rows; ++r) {
                a0[r] = _mm256_setzero_si256();
                a1[r] = _mm256_setzero_si256();
            }
        }
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const Mat16Entry* me = mt + static_cast<size_t>(j) * static_cast<size_t>(Rows);
            const uint8_t flags = col_flags[j];
            const uint8_t* p0 = sp0[j] + pos;
            const uint8_t* p1 = sp1[j] + pos;
            // 3-phase sequential Karatsuba: live = 2*Rows acc + mask_0f + lo/hi + 1 tbl + 1 tmp <= 13 YMMs!
            // Phase 0: plane 0 (x0)
            if ((flags & 1u) != 0u) {
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0));
                __m256i lo = _mm256_and_si256(x0, mask_0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x0, 4), mask_0f);
                AVX2_PIN_YMM(lo);
                AVX2_PIN_YMM(hi);
                for (int r = 0; r < Rows; ++r) {
                    const uint8_t k0 = me[r].k0;
                    if (k0 == 0u) continue;
                    const NibblePair* e0 = &tbl_base[k0];
                    AVX2_PIN_PTR(e0);
                    if (me[r].w1 == 0u) {
                        a0[r] = _mm256_xor_si256(
                            a0[r], _mm256_shuffle_epi8(bcast_16b_aligned(e0->lo), lo));
                        AVX2_PIN_PTR(e0);
                        a0[r] = _mm256_xor_si256(
                            a0[r], _mm256_shuffle_epi8(bcast_16b_aligned(e0->hi), hi));
                    } else {
                        {
                            const __m256i p = _mm256_shuffle_epi8(bcast_16b_aligned(e0->lo), lo);
                            a0[r] = _mm256_xor_si256(a0[r], p);
                            a1[r] = _mm256_xor_si256(a1[r], p);
                        }
                        AVX2_PIN_PTR(e0);
                        {
                            const __m256i p = _mm256_shuffle_epi8(bcast_16b_aligned(e0->hi), hi);
                            a0[r] = _mm256_xor_si256(a0[r], p);
                            a1[r] = _mm256_xor_si256(a1[r], p);
                        }
                    }
                    AVX2_PIN_YMM(a0[r]);
                    AVX2_PIN_YMM(a1[r]);
                }
            }
            // Phase 1: plane 1 (x1)
            {
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));
                __m256i lo = _mm256_and_si256(x1, mask_0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x1, 4), mask_0f);
                AVX2_PIN_YMM(lo);
                AVX2_PIN_YMM(hi);
                for (int r = 0; r < Rows; ++r) {
                    if (me[r].w1 == 0u) {
                        const uint8_t k0 = me[r].k0;
                        if (k0 == 0u) continue;
                        const NibblePair* e0 = &tbl_base[k0];
                        AVX2_PIN_PTR(e0);
                        a1[r] = _mm256_xor_si256(
                            a1[r], _mm256_shuffle_epi8(bcast_16b_aligned(e0->lo), lo));
                        AVX2_PIN_PTR(e0);
                        a1[r] = _mm256_xor_si256(
                            a1[r], _mm256_shuffle_epi8(bcast_16b_aligned(e0->hi), hi));
                        AVX2_PIN_YMM(a1[r]);
                    } else {
                        const NibblePair* e1 = &tbl_base[me[r].k1];
                        AVX2_PIN_PTR(e1);
                        a0[r] = _mm256_xor_si256(
                            a0[r], _mm256_shuffle_epi8(bcast_16b_aligned(e1->lo), lo));
                        AVX2_PIN_PTR(e1);
                        a0[r] = _mm256_xor_si256(
                            a0[r], _mm256_shuffle_epi8(bcast_16b_aligned(e1->hi), hi));
                        AVX2_PIN_YMM(a0[r]);
                    }
                }
            }
            // Phase 2: Karatsuba cross-term (x0 ^ x1)
            if ((flags & 2u) != 0u) {
                const __m256i x01 =
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
                __m256i lo = _mm256_and_si256(x01, mask_0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x01, 4), mask_0f);
                AVX2_PIN_YMM(lo);
                AVX2_PIN_YMM(hi);
                for (int r = 0; r < Rows; ++r) {
                    if (me[r].w1 == 0u) continue;
                    const uint8_t k2 = me[r].k2;
                    if (k2 == 0u) continue;
                    const NibblePair* e2 = &tbl_base[k2];
                    AVX2_PIN_PTR(e2);
                    a1[r] =
                        _mm256_xor_si256(a1[r], _mm256_shuffle_epi8(bcast_16b_aligned(e2->lo), lo));
                    AVX2_PIN_PTR(e2);
                    a1[r] =
                        _mm256_xor_si256(a1[r], _mm256_shuffle_epi8(bcast_16b_aligned(e2->hi), hi));
                    AVX2_PIN_YMM(a1[r]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0[r] + pos), a0[r]);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1[r] + pos), a1[r]);
        }
    }
    for (; pos < len; ++pos) {
        uint16_t acc[Rows];
        for (int r = 0; r < Rows; ++r) {
            acc[r] = accumulate ? local_gf16_pack(d0[r][pos], d1[r][pos]) : 0u;
        }
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const uint16_t xv = local_gf16_pack(sp0[j][pos], sp1[j][pos]);
            const uint16_t* rm = raw_m + static_cast<size_t>(j) * static_cast<size_t>(Rows);
            for (int r = 0; r < Rows; ++r) {
                const uint16_t c = rm[r];
                if (c != 0u) acc[r] = static_cast<uint16_t>(acc[r] ^ gf16_mul_lut(xv, c));
            }
        }
        for (int r = 0; r < Rows; ++r) {
            d0[r][pos] = local_gf16_lo(acc[r]);
            d1[r][pos] = local_gf16_hi(acc[r]);
        }
    }
}

template <int Rows>
inline void avx2_matmul_gf16_run_panel(const PlaneRows& dsts,
                                       uint32_t r0,
                                       const uint8_t* const sp0[kMatSrcBatch],
                                       const uint8_t* const sp1[kMatSrcBatch],
                                       uint32_t cb,
                                       uint32_t cn,
                                       uint32_t num_src,
                                       const uint16_t* mat_row_major,
                                       size_t sb,
                                       size_t len,
                                       bool acc_this) noexcept {
    uint8_t* d0[Rows];
    uint8_t* d1[Rows];
    for (int r = 0; r < Rows; ++r) {
        d0[r] = pr_mut(dsts, 0u, r0 + static_cast<uint32_t>(r)) + sb;
        d1[r] = pr_mut(dsts, 1u, r0 + static_cast<uint32_t>(r)) + sb;
    }
    const uint8_t* ap0[kMatSrcBatch];
    const uint8_t* ap1[kMatSrcBatch];
    Mat16Entry mt[kMatSrcBatch * Rows];
    uint8_t col_flags[kMatSrcBatch];
    uint16_t raw_m[kMatSrcBatch * Rows];
    const bool has_tail = ((len & 31u) != 0u);
    uint32_t ac = 0u;
    for (uint32_t j = 0u; j < cn; ++j) {
        bool any = false;
        uint8_t flags = 0u;
        Mat16Entry col_e[Rows];
        uint16_t col_raw[Rows];
        for (int r = 0; r < Rows; ++r) {
            const uint16_t c = mat_row_major[static_cast<size_t>(r0 + static_cast<uint32_t>(r)) *
                                                 num_src +
                                             (cb + j)];
            col_raw[r] = c;
            const uint8_t k0 = local_gf16_lo(c);
            const uint8_t w1 = local_gf16_hi(c);
            const uint8_t k2 = static_cast<uint8_t>(k0 ^ w1);
            col_e[r] = Mat16Entry{k0, kNibbleTbl.alpha_mul[w1], k2, w1};
            if (c != 0u) any = true;
            if (k0 != 0u) flags |= 1u;
            if (w1 != 0u && k2 != 0u) flags |= 2u;
        }
        if (!any) continue;
        ap0[ac] = sp0[j];
        ap1[ac] = sp1[j];
        col_flags[ac] = flags;
        const size_t base = static_cast<size_t>(ac) * static_cast<size_t>(Rows);
        for (int r = 0; r < Rows; ++r) {
            mt[base + static_cast<size_t>(r)] = col_e[r];
            if (has_tail) raw_m[base + static_cast<size_t>(r)] = col_raw[r];
        }
        ++ac;
    }
    if (ac == 0u) {
        if (!acc_this) {
            for (int r = 0; r < Rows; ++r) {
                std::memset(d0[r], 0, len);
                std::memset(d1[r], 0, len);
            }
        }
        return;
    }
    avx2_matmul_gf16_tile<Rows>(d0, d1, ap0, ap1, mt, col_flags, raw_m, ac, len, acc_this);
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
    constexpr size_t kSlab = 512u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kMatSrcBatch, num_src - cb);
            const bool acc_this = accumulate || (cb > 0u);
            const uint8_t* sp0[kMatSrcBatch];
            const uint8_t* sp1[kMatSrcBatch];
            for (uint32_t j = 0u; j < cn; ++j) {
                sp0[j] = pr_const(srcs, 0u, cb + j) + sb;
                sp1[j] = pr_const(srcs, 1u, cb + j) + sb;
            }
            uint32_t r0 = 0u;
            for (; num_dst - r0 >= 4u; r0 += 4u) {
                avx2_matmul_gf16_run_panel<4>(dsts, r0, sp0, sp1, cb, cn, num_src, mat_row_major,
                                              sb, len, acc_this);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                avx2_matmul_gf16_run_panel<2>(dsts, r0, sp0, sp1, cb, cn, num_src, mat_row_major,
                                              sb, len, acc_this);
            }
            if (r0 < num_dst) {
                avx2_matmul_gf16_run_panel<1>(dsts, r0, sp0, sp1, cb, cn, num_src, mat_row_major,
                                              sb, len, acc_this);
            }
            cb += cn;
        }
        sb += len;
    }
}

struct Mat32Col {
    LocalTw32 tw32;
    LocalTw16 tw16;
    uint32_t raw_c;
    uint8_t kind;  // 1=one, 2=gf8, 3=gf16, 4=gf32
};

CHEETAH_NOINLINE void avx2_matmul_gf32_row_tile(uint8_t* d0,
                                                uint8_t* d1,
                                                uint8_t* d2,
                                                uint8_t* d3,
                                                const uint8_t* const* sp0,
                                                const uint8_t* const* sp1,
                                                const uint8_t* const* sp2,
                                                const uint8_t* const* sp3,
                                                const Mat32Col* cols,
                                                uint32_t num_cols,
                                                size_t len,
                                                bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    size_t pos = 0u;
    for (; len - pos >= 32u; pos += 32u) {
        __m256i a0, a1, a2, a3;
        if (accumulate) {
            a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + pos));
            a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + pos));
            a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + pos));
            a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + pos));
        } else {
            a0 = _mm256_setzero_si256();
            a1 = _mm256_setzero_si256();
            a2 = _mm256_setzero_si256();
            a3 = _mm256_setzero_si256();
        }
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const Mat32Col& col = cols[j];
            const uint8_t* p0 = sp0[j] + pos;
            const uint8_t* p1 = sp1[j] + pos;
            const uint8_t* p2 = sp2[j] + pos;
            const uint8_t* p3 = sp3[j] + pos;
            // On-demand L1 loads per branch/phase keep <= 10 YMMs live (zero CSE spills!).
            if (col.kind == 1u) {
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)));
                a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2)));
                a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3)));
            } else if (col.kind == 2u) {
                const uint8_t c8 = col.tw16.k0;
                gf8_mac1_1tbl(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)),
                              tbl_base, c8, mask_0f);
                gf8_mac1_1tbl(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)),
                              tbl_base, c8, mask_0f);
                gf8_mac1_1tbl(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2)),
                              tbl_base, c8, mask_0f);
                gf8_mac1_1tbl(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3)),
                              tbl_base, c8, mask_0f);
            } else if (col.kind == 3u) {
                const LocalTw16* tw16 = &col.tw16;
                {
                    __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0));
                    __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));
                    AVX2_PIN_YMM(s0);
                    AVX2_PIN_YMM(s1);
                    gf16_mac_1tbl(a0, a1, s0, s1, tw16, tbl_base, mask_0f);
                }
                {
                    __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2));
                    __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3));
                    AVX2_PIN_YMM(s2);
                    AVX2_PIN_YMM(s3);
                    gf16_mac_1tbl(a2, a3, s2, s3, tw16, tbl_base, mask_0f);
                }
            } else {
                const uint8_t* twk = col.tw32.k;
                // M0: (s0, s1) * twk[0..2] -> (a0, a1, a2, a3)
                {
                    __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0));
                    __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1));
                    AVX2_PIN_YMM(s0);
                    AVX2_PIN_YMM(s1);
                    AVX2_PIN_PTR(twk);
                    gf8_mac4_1tbl(a0, a1, a2, a3, s0, tbl_base, twk[0], mask_0f);
                    AVX2_PIN_PTR(twk);
                    gf8_mac2_1tbl(a0, a2, s1, tbl_base, twk[1], mask_0f);
                    AVX2_PIN_PTR(twk);
                    gf8_mac2_1tbl(a1, a3, _mm256_xor_si256(s0, s1), tbl_base, twk[2], mask_0f);
                }
                // M1: (s2, s3) * twk[3..5] -> (a0, a1)
                {
                    __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2));
                    __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3));
                    AVX2_PIN_YMM(s2);
                    AVX2_PIN_YMM(s3);
                    AVX2_PIN_PTR(twk);
                    gf8_mac2_1tbl(a0, a1, s2, tbl_base, twk[3], mask_0f);
                    AVX2_PIN_PTR(twk);
                    gf8_mac1_1tbl(a0, s3, tbl_base, twk[4], mask_0f);
                    AVX2_PIN_PTR(twk);
                    gf8_mac1_1tbl(a1, _mm256_xor_si256(s2, s3), tbl_base, twk[5], mask_0f);
                }
                // M2: (s0^s2, s1^s3) * twk[6..8] -> (a2, a3)
                {
                    __m256i sum0 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2)));
                    __m256i sum1 = _mm256_xor_si256(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3)));
                    AVX2_PIN_YMM(sum0);
                    AVX2_PIN_YMM(sum1);
                    gf32_mac_hi_m2(a2, a3, sum0, sum1, twk, tbl_base, mask_0f);
                }
            }
            AVX2_PIN_YMM(a0);
            AVX2_PIN_YMM(a1);
            AVX2_PIN_YMM(a2);
            AVX2_PIN_YMM(a3);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + pos), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + pos), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + pos), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + pos), a3);
    }
    for (; pos < len; ++pos) {
        uint32_t acc = accumulate ? local_gf32_pack4(d0[pos], d1[pos], d2[pos], d3[pos]) : 0u;
        for (uint32_t j = 0u; j < num_cols; ++j) {
            const uint32_t xv = local_gf32_pack4(sp0[j][pos], sp1[j][pos], sp2[j][pos], sp3[j][pos]);
            acc ^= gf32_mul_lut(xv, cols[j].raw_c);
        }
        d0[pos] = static_cast<uint8_t>(acc & 0xFFu);
        d1[pos] = static_cast<uint8_t>((acc >> 8u) & 0xFFu);
        d2[pos] = static_cast<uint8_t>((acc >> 16u) & 0xFFu);
        d3[pos] = static_cast<uint8_t>(acc >> 24u);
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
    constexpr size_t kSlab = 256u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kMatSrcBatch, num_src - cb);
            const bool acc_this = accumulate || (cb > 0u);
            const uint8_t* sp0[kMatSrcBatch];
            const uint8_t* sp1[kMatSrcBatch];
            const uint8_t* sp2[kMatSrcBatch];
            const uint8_t* sp3[kMatSrcBatch];
            for (uint32_t j = 0u; j < cn; ++j) {
                sp0[j] = pr_const(srcs, 0u, cb + j) + sb;
                sp1[j] = pr_const(srcs, 1u, cb + j) + sb;
                sp2[j] = pr_const(srcs, 2u, cb + j) + sb;
                sp3[j] = pr_const(srcs, 3u, cb + j) + sb;
            }
            for (uint32_t r = 0u; r < num_dst; ++r) {
                uint8_t* d0 = pr_mut(dsts, 0u, r) + sb;
                uint8_t* d1 = pr_mut(dsts, 1u, r) + sb;
                uint8_t* d2 = pr_mut(dsts, 2u, r) + sb;
                uint8_t* d3 = pr_mut(dsts, 3u, r) + sb;
                const uint32_t* mat_row = mat_row_major + static_cast<size_t>(r) * num_src + cb;
                const uint8_t* ap0[kMatSrcBatch];
                const uint8_t* ap1[kMatSrcBatch];
                const uint8_t* ap2[kMatSrcBatch];
                const uint8_t* ap3[kMatSrcBatch];
                Mat32Col cols[kMatSrcBatch];
                uint32_t ac = 0u;
                for (uint32_t j = 0u; j < cn; ++j) {
                    const uint32_t c = mat_row[j];
                    if (c == 0u) continue;
                    ap0[ac] = sp0[j];
                    ap1[ac] = sp1[j];
                    ap2[ac] = sp2[j];
                    ap3[ac] = sp3[j];
                    Mat32Col& mc = cols[ac];
                    mc.raw_c = c;
                    if (c == 1u) {
                        mc.kind = 1u;
                    } else if ((c >> 8u) == 0u) {
                        mc.kind = 2u;
                        mc.tw16.k0 = static_cast<uint8_t>(c);
                    } else if ((c >> 16u) == 0u) {
                        mc.kind = 3u;
                        mc.tw16 = make_local_tw16(static_cast<uint16_t>(c));
                    } else {
                        mc.kind = 4u;
                        mc.tw32 = make_local_tw32(c);
                    }
                    ++ac;
                }
                if (ac == 0u) {
                    if (!acc_this) {
                        std::memset(d0, 0, len);
                        std::memset(d1, 0, len);
                        std::memset(d2, 0, len);
                        std::memset(d3, 0, len);
                    }
                    continue;
                }
                avx2_matmul_gf32_row_tile(d0, d1, d2, d3, ap0, ap1, ap2, ap3, cols, ac, len,
                                          acc_this);
            }
            cb += cn;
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
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t ox = static_cast<size_t>(base + j) * row_stride + sb;
                    const size_t oy = static_cast<size_t>(base + j + half) * row_stride + sb;
                    avx2_bfly_r2_fwd_gf16_general(p0 + ox, p1 + ox, p0 + oy, p1 + oy, tw, len);
                }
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
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t ox = static_cast<size_t>(base + j) * row_stride + sb;
                    const size_t oy = static_cast<size_t>(base + j + half) * row_stride + sb;
                    avx2_bfly_r2_inv_gf16_general(p0 + ox, p1 + ox, p0 + oy, p1 + oy, tw, len);
                }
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
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                avx2_bfly_r2_fwd_gf16_general(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                              slab.p[1] + oy, tw16, len);
                avx2_bfly_r2_fwd_gf16_general(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy,
                                              slab.p[3] + oy, tw16, len);
            }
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
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                avx2_bfly_r2_inv_gf16_general(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                              slab.p[1] + oy, tw16, len);
                avx2_bfly_r2_inv_gf16_general(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy,
                                              slab.p[3] + oy, tw16, len);
            }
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
// Pure-POD KernelTable Export
// ============================================================================

const KernelTable kAvx2KernelTable{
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
};

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx2() noexcept {
    return kAvx2KernelTable;
}

}  // namespace detail

}  // namespace serval

#endif  // defined(__x86_64__) || defined(_M_X64)
