// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Shared ARM64 NEON implementation body instantiated by:
//   - kernels_neon.cpp      (baseline ARMv8.0-A ASIMD, 0 EOR3)
//   - kernels_neon_sha3.cpp (ARMv8.0-A + FEAT_SHA3 veor3q_u8 3-way XOR fusion)
//
// Everything inside the anonymous namespace has internal linkage per TU (zero COMDAT,
// zero weak symbols, strictly 1 exported symbol per object file).

#if !defined(SERVAL_NEON_KERNEL_NAME) || !defined(SERVAL_NEON_GET_KERNELS_FN) || \
    !defined(SERVAL_NEON_INTERNAL_NS)
# error "kernels_neon_impl.hpp must be included via kernels_neon.cpp or kernels_neon_sha3.cpp"
#endif

#include "kernels/kernels.hpp"
#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

namespace serval {

namespace {
inline namespace SERVAL_NEON_INTERNAL_NS {

// ============================================================================
// 0. Strictly Private Tables, NEON Primitives & Scalar Helpers (Zero COMDAT!)
// ============================================================================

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
    return local_gf16_pack(
        static_cast<uint8_t>(a0_sq ^ local_gf8_mul_slow(kLocalAlpha, a1_sq)), a1_sq);
}

constexpr uint32_t local_gf32_sq_slow(uint32_t a) noexcept {
    const uint16_t a0_sq = local_gf16_sq_slow(local_gf32_lo16(a));
    const uint16_t a1_sq = local_gf16_sq_slow(local_gf32_hi16(a));
    return local_gf32_pack(
        static_cast<uint16_t>(a0_sq ^ local_gf16_mul_slow(kLocalBeta, a1_sq)), a1_sq);
}

constexpr NibbleTable256 make_nibble_table() noexcept {
    NibbleTable256 t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t cb = static_cast<uint8_t>(c);
        t.alpha_mul[c] = local_gf8_mul_slow(kLocalAlpha, cb);
        for (uint32_t n = 0u; n < 16u; ++n) {
            t.entry[c].lo[n] = local_gf8_mul_slow(cb, static_cast<uint8_t>(n));
            t.entry[c].hi[n] = local_gf8_mul_slow(cb, static_cast<uint8_t>(n << 4u));
        }
    }
    return t;
}

alignas(64) static constexpr NibbleTable256 kNibbleTbl = make_nibble_table();

// Private LCH/PhiLCH tower basis & s_r(x) tables (zero external runtime references!).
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
              "Private NEON tower tables diverged from tower.hpp");

CHEETAH_FORCE_INLINE uint32_t ctz32_local(uint32_t x) noexcept {
    if (x == 0u) return 32u;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long r = 0;
    _BitScanForward(&r, x);
    return static_cast<uint32_t>(r);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

CHEETAH_FORCE_INLINE uint32_t floor_log2_local(uint32_t x) noexcept {
    if (x <= 1u) return 0u;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long r = 0;
    _BitScanReverse(&r, x);
    return static_cast<uint32_t>(r);
#else
    return 31u - static_cast<uint32_t>(__builtin_clz(x));
#endif
}

CHEETAH_FORCE_INLINE uint16_t gf16_mul_beta_lut(uint16_t x) noexcept {
    const uint8_t x0 = local_gf16_lo(x);
    const uint8_t x1 = local_gf16_hi(x);
    const uint8_t r0 = kNibbleTbl.alpha_mul[kNibbleTbl.alpha_mul[x1]];
    const uint8_t r1 = kNibbleTbl.alpha_mul[static_cast<uint8_t>(x0 ^ x1)];
    return local_gf16_pack(r0, r1);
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

CHEETAH_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE void safe_copy(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    if (dst != src && nbytes > 0u) {
        std::memcpy(dst, src, nbytes);
    }
}

CHEETAH_FORCE_INLINE size_t choose_slab_bytes(uint32_t n_rows, uint32_t num_planes) noexcept {
    constexpr size_t kL2Target = size_t{768u} * 1024u;
    const size_t denom = static_cast<size_t>(n_rows) * static_cast<size_t>(num_planes);
    if (denom == 0u) return 4096u;
    size_t slab = kL2Target / denom;
    slab &= ~size_t{63u};
    if (slab < 256u) slab = 256u;  // L2 floor: >= 16 Q vectors per row call
    if (slab > 4096u) slab = 4096u;
    return slab;
}

CHEETAH_FORCE_INLINE size_t choose_l3_slab_bytes(uint32_t n_rows, uint32_t num_planes) noexcept {
    constexpr size_t kL3Target = size_t{16u} * 1024u * 1024u;
    const size_t denom = static_cast<size_t>(n_rows) * static_cast<size_t>(num_planes);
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

// PlaneRows / ConstPlaneRows dual-mode accessor (#107/#110: rows[1] != nullptr!).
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

CHEETAH_FORCE_INLINE PlaneSlab slab_off(const PlaneSlab& s, uint32_t row_off) noexcept {
    const size_t boff = static_cast<size_t>(row_off) * s.row_stride;
    PlaneSlab out{};
    out.row_stride = s.row_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(q));
#endif
        out.p[q] = (s.p[q] != nullptr) ? (s.p[q] + boff) : nullptr;
    }
    return out;
}

CHEETAH_FORCE_INLINE ConstPlaneSlab as_cslab(const PlaneSlab& s) noexcept {
    ConstPlaneSlab out{};
    out.row_stride = s.row_stride;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(q));
#endif
        out.p[q] = s.p[q];
    }
    return out;
}

CHEETAH_FORCE_INLINE void init_ctz_deltas(uint32_t r,
                                          uint32_t shift_base,
                                          uint32_t out[kLocalFftDim]) noexcept {
    uint32_t acc = 0u;
    for (uint32_t k = 0u; k < kLocalFftDim; ++k) {
        const uint32_t bit = shift_base + k;
        const uint32_t sb = (bit < kLocalFftDim) ? kLocalTower.s_basis[r][bit] : 0u;
        out[k] = acc ^ sb;
        acc ^= sb;
    }
}

// Fast scalar GF multiplies using TU-private kNibbleTbl (&tbl_base[a], zero [expr.add]/4 UB).
CHEETAH_FORCE_INLINE uint8_t gf8_mul_lut(uint8_t a, uint8_t b) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NibblePair& e = tbl_base[a];
    return static_cast<uint8_t>(e.lo[b & 0x0Fu] ^ e.hi[b >> 4u]);
}

CHEETAH_FORCE_INLINE uint16_t gf16_mul_lut(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = local_gf16_lo(a);
    const uint8_t a1 = local_gf16_hi(a);
    const uint8_t b0 = local_gf16_lo(b);
    const uint8_t b1 = local_gf16_hi(b);
    const uint8_t p0 = gf8_mul_lut(a0, b0);
    const uint8_t p1 = kNibbleTbl.alpha_mul[gf8_mul_lut(a1, b1)];
    const uint8_t p2 =
        gf8_mul_lut(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return local_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

CHEETAH_FORCE_INLINE uint32_t gf32_mul_lut(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = local_gf32_lo16(a);
    const uint16_t a1 = local_gf32_hi16(a);
    const uint16_t b0 = local_gf32_lo16(b);
    const uint16_t b1 = local_gf32_hi16(b);
    const uint16_t p0 = gf16_mul_lut(a0, b0);
    const uint16_t p1 = gf16_mul_lut(kLocalBeta, gf16_mul_lut(a1, b1));
    const uint16_t p2 =
        gf16_mul_lut(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return local_gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

// Precomputed Karatsuba twiddles (always fully populated so branchless eval is exact for all w).
struct LocalTw16 {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
};

CHEETAH_FORCE_INLINE LocalTw16 make_local_tw16(uint16_t w) noexcept {
    const uint8_t w0 = local_gf16_lo(w);
    const uint8_t w1 = local_gf16_hi(w);
    return LocalTw16{w0, kNibbleTbl.alpha_mul[w1], static_cast<uint8_t>(w0 ^ w1)};
}

struct LocalTw32 {
    LocalTw16 m0;  // w0
    LocalTw16 m1;  // beta * w1
    LocalTw16 m2;  // w0 ^ w1
};

CHEETAH_FORCE_INLINE LocalTw32 make_local_tw32(uint32_t w) noexcept {
    const uint16_t w0 = local_gf32_lo16(w);
    const uint16_t w1 = local_gf32_hi16(w);
    return LocalTw32{make_local_tw16(w0), make_local_tw16(gf16_mul_lut(kLocalBeta, w1)),
                     make_local_tw16(static_cast<uint16_t>(w0 ^ w1))};
}

// ============================================================================
// 0b. ARM64 NEON Vector Primitives (32 Q-Registers, vqtbl1q_u8, PMULL.P8, EOR3)
// ============================================================================

// Portable ARMv8.0-A binaries omit +sha3 (0 eor3 emitted, matching HWCAP_ASIMD);
// target-specific +sha3 builds automatically fuse 3-way XORs into veor3q_u8.
CHEETAH_FORCE_INLINE uint8x16_t neon_xor3(uint8x16_t a, uint8x16_t b, uint8x16_t c) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3) && (!defined(_MSC_VER) || defined(__clang__))
    return veor3q_u8(a, b, c);
#else
    return veorq_u8(a, veorq_u8(b, c));
#endif
}

struct NeonTbl {
    uint8x16_t lo;
    uint8x16_t hi;
};

CHEETAH_FORCE_INLINE NeonTbl neon_load_tbl(const NibblePair* tbl_base, uint8_t c) noexcept {
    const NibblePair& e = tbl_base[c];
    return {vld1q_u8(e.lo), vld1q_u8(e.hi)};
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_nib(uint8x16_t lo_nib,
                                                uint8x16_t hi_nib,
                                                NeonTbl tbl) noexcept {
    return veorq_u8(vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_xor_nib(uint8x16_t acc,
                                                    uint8x16_t lo_nib,
                                                    uint8x16_t hi_nib,
                                                    NeonTbl tbl) noexcept {
    return neon_xor3(acc, vqtbl1q_u8(tbl.lo, lo_nib), vqtbl1q_u8(tbl.hi, hi_nib));
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_vec(uint8x16_t x,
                                                NeonTbl tbl,
                                                uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_nib(lo_nib, hi_nib, tbl);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_xor_vec(uint8x16_t acc,
                                                    uint8x16_t x,
                                                    NeonTbl tbl,
                                                    uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo_nib = vandq_u8(x, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(x, 4);
    return neon_gf_mul_xor_nib(acc, lo_nib, hi_nib, tbl);
}

struct NeonTw16Tbl {
    NeonTbl t0;
    NeonTbl t1;
    NeonTbl t2;
};

CHEETAH_FORCE_INLINE NeonTw16Tbl neon_load_tw16(const NibblePair* tbl_base,
                                                const LocalTw16& tw) noexcept {
    return {neon_load_tbl(tbl_base, tw.k0), neon_load_tbl(tbl_base, tw.k1),
            neon_load_tbl(tbl_base, tw.k2)};
}

// Hoisted-table sequential Karatsuba GF(2^16) multiply: peak 3 scratch Q regs.
CHEETAH_FORCE_INLINE void neon_gf16_mul_hoisted(uint8x16_t x0,
                                                uint8x16_t x1,
                                                const NeonTw16Tbl& tt,
                                                uint8x16_t mask_0f,
                                                uint8x16_t& out0,
                                                uint8x16_t& out1) noexcept {
    const uint8x16_t p0 = neon_gf_mul_vec(x0, tt.t0, mask_0f);
    out0 = neon_gf_mul_xor_vec(p0, x1, tt.t1, mask_0f);
    out1 = neon_gf_mul_xor_vec(p0, veorq_u8(x0, x1), tt.t2, mask_0f);
}

#if defined(_MSC_VER)
# define NEON_PIN_PTR(p) ((void)0)
# define NEON_PIN_VEC(v) ((void)0)
# define NEON_SCHED_BARRIER() ((void)0)
#elif defined(__clang__)
# define NEON_PIN_PTR(p) asm volatile("" : "+r"(p))
# define NEON_PIN_VEC(v) asm volatile("" : "+w"(v))
# define NEON_SCHED_BARRIER() asm volatile("" ::: "memory")
#else
# define NEON_PIN_PTR(p) asm volatile("" : "+r"(p))
# define NEON_PIN_VEC(v) asm volatile("" : "+w"(v))
# define NEON_SCHED_BARRIER() ((void)0)
#endif


CHEETAH_FORCE_INLINE void neon_set_ptr4(uint8_t* (&out)[4],
                                        uint8_t* const* base,
                                        size_t off) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(q));
#endif
        uint8_t* p = base[q] + off;
        NEON_PIN_PTR(p);
        out[q] = p;
    }
}

CHEETAH_FORCE_INLINE void neon_set_cptr4(const uint8_t* (&out)[4],
                                         const uint8_t* const* base,
                                         size_t off) noexcept {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(q));
#endif
        const uint8_t* p = base[q] + off;
        NEON_PIN_PTR(p);
        out[q] = p;
    }
}

#if defined(__clang__)
# define NEON_UNROLL_ROWS _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
# define NEON_UNROLL_ROWS _Pragma("GCC unroll 8")
#else
# define NEON_UNROLL_ROWS
#endif

// Low-register-pressure nibble-LUT multiply-XOR: peak 1 scratch Q reg (exact same 6 instrs on armv8-a).
// Low-register-pressure nibble-LUT multiply-XOR: peak 1 scratch Q reg (0 Q-reg spills in 27-reg R4!).
CHEETAH_FORCE_INLINE uint8x16_t neon_gf_mul_xor_lowreg(uint8x16_t acc,
                                                       uint8x16_t x,
                                                       NeonTbl tbl,
                                                       uint8x16_t mask_0f) noexcept {
    acc = veorq_u8(acc, vqtbl1q_u8(tbl.lo, vandq_u8(x, mask_0f)));
    NEON_PIN_VEC(acc);
    NEON_PIN_VEC(x);
    acc = veorq_u8(acc, vqtbl1q_u8(tbl.hi, vshrq_n_u8(x, 4)));
    return acc;
}

// Hoisted-table sequential Karatsuba GF(2^16) MAC: (u0, u1) ^= (x0, x1) * tt, peak 2 scratch Q regs.
CHEETAH_FORCE_INLINE void neon_gf16_mac_hoisted(uint8x16_t& u0,
                                                uint8x16_t& u1,
                                                uint8x16_t x0,
                                                uint8x16_t x1,
                                                const NeonTw16Tbl& tt,
                                                uint8x16_t mask_0f) noexcept {
    {
        uint8x16_t p0 = vqtbl1q_u8(tt.t0.lo, vandq_u8(x0, mask_0f));
        NEON_PIN_VEC(p0);
        NEON_PIN_VEC(x0);
        p0 = veorq_u8(p0, vqtbl1q_u8(tt.t0.hi, vshrq_n_u8(x0, 4)));
        u0 = veorq_u8(u0, p0);
        u1 = veorq_u8(u1, p0);
    }
    NEON_PIN_VEC(u0);
    NEON_PIN_VEC(u1);
    NEON_PIN_VEC(x0);
    NEON_PIN_VEC(x1);
    u0 = neon_gf_mul_xor_lowreg(u0, x1, tt.t1, mask_0f);
    NEON_PIN_VEC(u0);
    NEON_PIN_VEC(x0);
    NEON_PIN_VEC(x1);
    {
        uint8x16_t s = veorq_u8(x0, x1);
        NEON_PIN_VEC(s);
        u1 = neon_gf_mul_xor_lowreg(u1, s, tt.t2, mask_0f);
    }
    NEON_PIN_VEC(u1);
}

// Baseline ARMv8.0-A PMULL.P8 (mandatory ASIMD, NO +crypto!) + Deferred 0x11D Reduction.
CHEETAH_FORCE_INLINE poly8x16_t neon_dup_p8(uint8_t c) noexcept {
    return vreinterpretq_p8_u8(vdupq_n_u8(c));
}

CHEETAH_FORCE_INLINE void neon_pmull_p8_acc(uint8x16_t& acc_lo,
                                            uint8x16_t& acc_hi,
                                            poly8x16_t pa,
                                            poly8x16_t pb) noexcept {
    const poly16x8_t p_lo = vmull_p8(vget_low_p8(pa), vget_low_p8(pb));
    const poly16x8_t p_hi = vmull_high_p8(pa, pb);
    acc_lo = veorq_u8(acc_lo, vreinterpretq_u8_p16(p_lo));
    acc_hi = veorq_u8(acc_hi, vreinterpretq_u8_p16(p_hi));
#if defined(__GNUC__) && !defined(__clang__)
    NEON_PIN_VEC(acc_lo);
    NEON_PIN_VEC(acc_hi);
#endif
}

CHEETAH_FORCE_INLINE void neon_pmull_p8_acc2(uint8x16_t& acc_lo,
                                             uint8x16_t& acc_hi,
                                             poly8x16_t pa0,
                                             poly8x16_t pb0,
                                             poly8x16_t pa1,
                                             poly8x16_t pb1) noexcept {
    const uint8x16_t p0_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(pb0)));
    const uint8x16_t p0_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, pb0));
    const uint8x16_t p1_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(pb1)));
    const uint8x16_t p1_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, pb1));
    acc_lo = neon_xor3(acc_lo, p0_lo, p1_lo);
    acc_hi = neon_xor3(acc_hi, p0_hi, p1_hi);
}

CHEETAH_FORCE_INLINE uint8x16_t neon_reduce_pmull_p8(uint8x16_t acc_lo,
                                                     uint8x16_t acc_hi,
                                                     uint8x16_t red_lo_tbl,
                                                     uint8x16_t red_hi_tbl,
                                                     uint8x16_t mask_0f) noexcept {
#if defined(__AARCH64EB__)
    const uint16x8_t u_lo = vreinterpretq_u16_u8(acc_lo);
    const uint16x8_t u_hi = vreinterpretq_u16_u8(acc_hi);
    const uint8x16_t lo_bytes = vcombine_u8(vmovn_u16(u_lo), vmovn_u16(u_hi));
    const uint8x16_t hi_bytes = vcombine_u8(vshrn_n_u16(u_lo, 8), vshrn_n_u16(u_hi, 8));
#else
    const uint8x16_t lo_bytes = vuzp1q_u8(acc_lo, acc_hi);
    const uint8x16_t hi_bytes = vuzp2q_u8(acc_lo, acc_hi);
#endif
    const uint8x16_t r_lo = vqtbl1q_u8(red_lo_tbl, vandq_u8(hi_bytes, mask_0f));
    const uint8x16_t r_hi = vqtbl1q_u8(red_hi_tbl, vshrq_n_u8(hi_bytes, 4));
    return neon_xor3(lo_bytes, r_lo, r_hi);
}

// ============================================================================
// 1. Vector Primitives: xor_buf, apply_affine_gf8, scale, mul_add
// ============================================================================

void neon_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const uint8x16_t d0 = vld1q_u8(dst + i);
        const uint8x16_t d1 = vld1q_u8(dst + i + 16u);
        const uint8x16_t d2 = vld1q_u8(dst + i + 32u);
        const uint8x16_t d3 = vld1q_u8(dst + i + 48u);
        const uint8x16_t s0 = vld1q_u8(src + i);
        const uint8x16_t s1 = vld1q_u8(src + i + 16u);
        const uint8x16_t s2 = vld1q_u8(src + i + 32u);
        const uint8x16_t s3 = vld1q_u8(src + i + 48u);
        vst1q_u8(dst + i, veorq_u8(d0, s0));
        vst1q_u8(dst + i + 16u, veorq_u8(d1, s1));
        vst1q_u8(dst + i + 32u, veorq_u8(d2, s2));
        vst1q_u8(dst + i + 48u, veorq_u8(d3, s3));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i)));
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

void neon_apply_affine_gf8(uint8_t* dst,
                           const uint8_t* src,
                           uint64_t mat_bits,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (mat_bits == 0ull) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (mat_bits == kLocalAffineId) {
        safe_copy(dst, src, nbytes);
        return;
    }
    alignas(16) uint8_t lo_arr[16];
    alignas(16) uint8_t hi_arr[16];
    for (uint32_t n = 0u; n < 16u; ++n) {
        lo_arr[n] = affine_eval_byte(static_cast<uint8_t>(n), mat_bits);
        hi_arr[n] = affine_eval_byte(static_cast<uint8_t>(n << 4u), mat_bits);
    }
    const NeonTbl tbl{vld1q_u8(lo_arr), vld1q_u8(hi_arr)};
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t x0 = vld1q_u8(src + i);
        const uint8x16_t x1 = vld1q_u8(src + i + 16u);
        vst1q_u8(dst + i, neon_gf_mul_vec(x0, tbl, mask_0f));
        vst1q_u8(dst + i + 16u, neon_gf_mul_vec(x1, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f));
    }
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(lo_arr[x & 0x0Fu] ^ hi_arr[x >> 4u]);
    }
}

void neon_scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1u) {
        safe_copy(dst, src, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, c);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t x0 = vld1q_u8(src + i);
        const uint8x16_t x1 = vld1q_u8(src + i + 16u);
        vst1q_u8(dst + i, neon_gf_mul_vec(x0, tbl, mask_0f));
        vst1q_u8(dst + i + 16u, neon_gf_mul_vec(x1, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, neon_gf_mul_vec(vld1q_u8(src + i), tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[c];
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(e.lo[x & 0x0Fu] ^ e.hi[x >> 4u]);
    }
}

void neon_mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        neon_xor_buf(dst, src, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, c);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t d0 = vld1q_u8(dst + i);
        const uint8x16_t d1 = vld1q_u8(dst + i + 16u);
        const uint8x16_t s0 = vld1q_u8(src + i);
        const uint8x16_t s1 = vld1q_u8(src + i + 16u);
        vst1q_u8(dst + i, neon_gf_mul_xor_vec(d0, s0, tbl, mask_0f));
        vst1q_u8(dst + i + 16u, neon_gf_mul_xor_vec(d1, s1, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, neon_gf_mul_xor_vec(vld1q_u8(dst + i), vld1q_u8(src + i), tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[c];
    for (; i < nbytes; ++i) {
        const uint8_t x = src[i];
        dst[i] = static_cast<uint8_t>(dst[i] ^ e.lo[x & 0x0Fu] ^ e.hi[x >> 4u]);
    }
}

void neon_scale_gf16(uint8_t* d0,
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
    if (local_gf16_hi(c) == 0u) {
        const uint8_t c8 = local_gf16_lo(c);
        neon_scale_gf8(d0, s0, c8, nbytes);
        neon_scale_gf8(d1, s1, c8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(c);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t r0a, r1a, r0b, r1b;
        neon_gf16_mul_hoisted(vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f, r0a, r1a);
        neon_gf16_mul_hoisted(vld1q_u8(s0 + i + 16u), vld1q_u8(s1 + i + 16u), tt, mask_0f, r0b,
                              r1b);
        vst1q_u8(d0 + i, r0a);
        vst1q_u8(d1 + i, r1a);
        vst1q_u8(d0 + i + 16u, r0b);
        vst1q_u8(d1 + i + 16u, r1b);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t r0, r1;
        neon_gf16_mul_hoisted(vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f, r0, r1);
        vst1q_u8(d0 + i, r0);
        vst1q_u8(d1 + i, r1);
    }
    for (; i < nbytes; ++i) {
        const uint16_t p = gf16_mul_lut(local_gf16_pack(s0[i], s1[i]), c);
        d0[i] = local_gf16_lo(p);
        d1[i] = local_gf16_hi(p);
    }
}

void neon_mul_add_gf16(uint8_t* d0,
                       uint8_t* d1,
                       const uint8_t* s0,
                       const uint8_t* s1,
                       uint16_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        neon_xor_buf(d0, s0, nbytes);
        neon_xor_buf(d1, s1, nbytes);
        return;
    }
    if (local_gf16_hi(c) == 0u) {
        const uint8_t c8 = local_gf16_lo(c);
        neon_mul_add_gf8(d0, s0, c8, nbytes);
        neon_mul_add_gf8(d1, s1, c8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(c);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t u0a = vld1q_u8(d0 + i);
        uint8x16_t u1a = vld1q_u8(d1 + i);
        uint8x16_t u0b = vld1q_u8(d0 + i + 16u);
        uint8x16_t u1b = vld1q_u8(d1 + i + 16u);
        neon_gf16_mac_hoisted(u0a, u1a, vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f);
        neon_gf16_mac_hoisted(u0b, u1b, vld1q_u8(s0 + i + 16u), vld1q_u8(s1 + i + 16u), tt,
                              mask_0f);
        vst1q_u8(d0 + i, u0a);
        vst1q_u8(d1 + i, u1a);
        vst1q_u8(d0 + i + 16u, u0b);
        vst1q_u8(d1 + i + 16u, u1b);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t u0 = vld1q_u8(d0 + i);
        uint8x16_t u1 = vld1q_u8(d1 + i);
        neon_gf16_mac_hoisted(u0, u1, vld1q_u8(s0 + i), vld1q_u8(s1 + i), tt, mask_0f);
        vst1q_u8(d0 + i, u0);
        vst1q_u8(d1 + i, u1);
    }
    for (; i < nbytes; ++i) {
        const uint16_t p = gf16_mul_lut(local_gf16_pack(s0[i], s1[i]), c);
        d0[i] = static_cast<uint8_t>(d0[i] ^ local_gf16_lo(p));
        d1[i] = static_cast<uint8_t>(d1[i] ^ local_gf16_hi(p));
    }
}

CHEETAH_NOINLINE void neon_scale_gf32_general(uint8_t* d0,
                                              uint8_t* d1,
                                              uint8_t* d2,
                                              uint8_t* d3,
                                              const uint8_t* s0,
                                              const uint8_t* s1,
                                              const uint8_t* s2,
                                              const uint8_t* s3,
                                              const LocalTw32& tw,
                                              uint32_t raw_c,
                                              size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(s0 + i);
            const uint8x16_t a1 = vld1q_u8(s1 + i);
            const uint8x16_t a2 = vld1q_u8(s2 + i);
            const uint8x16_t a3 = vld1q_u8(s3 + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(a0, a1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, a2, a3, tm1, mask_0f);
            vst1q_u8(d0 + i, c0);
            vst1q_u8(d1 + i, c1);
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(a0, a2), veorq_u8(a1, a3), tm2, mask_0f);
            vst1q_u8(d2 + i, c2);
            vst1q_u8(d3 + i, c3);
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t p = gf32_mul_lut(local_gf32_pack4(s0[i], s1[i], s2[i], s3[i]), raw_c);
        d0[i] = static_cast<uint8_t>(p & 0xFFu);
        d1[i] = static_cast<uint8_t>((p >> 8u) & 0xFFu);
        d2[i] = static_cast<uint8_t>((p >> 16u) & 0xFFu);
        d3[i] = static_cast<uint8_t>(p >> 24u);
    }
}

void neon_scale_gf32(uint8_t* const d[4],
                     const uint8_t* const s[4],
                     uint32_t c,
                     size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) safe_copy(d[q], s[q], nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) neon_scale_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        neon_scale_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        neon_scale_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    neon_scale_gf32_general(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], tw, c, nbytes);
}

CHEETAH_NOINLINE void neon_mul_add_gf32_general(uint8_t* d0,
                                                uint8_t* d1,
                                                uint8_t* d2,
                                                uint8_t* d3,
                                                const uint8_t* s0,
                                                const uint8_t* s1,
                                                const uint8_t* s2,
                                                const uint8_t* s3,
                                                const LocalTw32& tw,
                                                uint32_t raw_c,
                                                size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(s0 + i);
            const uint8x16_t a1 = vld1q_u8(s1 + i);
            const uint8x16_t a2 = vld1q_u8(s2 + i);
            const uint8x16_t a3 = vld1q_u8(s3 + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(a0, a1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, a2, a3, tm1, mask_0f);
            vst1q_u8(d0 + i, veorq_u8(vld1q_u8(d0 + i), c0));
            vst1q_u8(d1 + i, veorq_u8(vld1q_u8(d1 + i), c1));
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(a0, a2), veorq_u8(a1, a3), tm2, mask_0f);
            vst1q_u8(d2 + i, veorq_u8(vld1q_u8(d2 + i), c2));
            vst1q_u8(d3 + i, veorq_u8(vld1q_u8(d3 + i), c3));
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t p = gf32_mul_lut(local_gf32_pack4(s0[i], s1[i], s2[i], s3[i]), raw_c);
        d0[i] = static_cast<uint8_t>(d0[i] ^ (p & 0xFFu));
        d1[i] = static_cast<uint8_t>(d1[i] ^ ((p >> 8u) & 0xFFu));
        d2[i] = static_cast<uint8_t>(d2[i] ^ ((p >> 16u) & 0xFFu));
        d3[i] = static_cast<uint8_t>(d3[i] ^ (p >> 24u));
    }
}

void neon_mul_add_gf32(uint8_t* const d[4],
                       const uint8_t* const s[4],
                       uint32_t c,
                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (uint32_t q = 0u; q < 4u; ++q) neon_xor_buf(d[q], s[q], nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (uint32_t q = 0u; q < 4u; ++q) neon_mul_add_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        neon_mul_add_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        neon_mul_add_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(c);
    neon_mul_add_gf32_general(d[0], d[1], d[2], d[3], s[0], s[1], s[2], s[3], tw, c, nbytes);
}

CHEETAH_FORCE_INLINE void neon_scale_gf32_slab(const PlaneSlab& dst,
                                               size_t od,
                                               const ConstPlaneSlab& src,
                                               size_t os,
                                               uint32_t c,
                                               size_t nbytes) noexcept {
    uint8_t* dp[4];
    const uint8_t* sp[4];
    neon_set_ptr4(dp, dst.p, od);
    neon_set_cptr4(sp, src.p, os);
    neon_scale_gf32(dp, sp, c, nbytes);
}

CHEETAH_FORCE_INLINE void neon_mul_add_gf32_slab(const PlaneSlab& dst,
                                                 size_t od,
                                                 const ConstPlaneSlab& src,
                                                 size_t os,
                                                 uint32_t c,
                                                 size_t nbytes) noexcept {
    uint8_t* dp[4];
    const uint8_t* sp[4];
    neon_set_ptr4(dp, dst.p, od);
    neon_set_cptr4(sp, src.p, os);
    neon_mul_add_gf32(dp, sp, c, nbytes);
}

// ============================================================================
// 2. Radix-2 Butterflies (GF8, GF16, GF32 + OOP / Lo-Only / Zero-Hi Helpers)
// ============================================================================

void neon_bfly_r2_fwd_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        neon_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            const uint8x16_t vx0 = vld1q_u8(x + i);
            const uint8x16_t vx1 = vld1q_u8(x + i + 16u);
            const uint8x16_t vy0 = vld1q_u8(y + i);
            const uint8x16_t vy1 = vld1q_u8(y + i + 16u);
            const uint8x16_t nx0 = veorq_u8(vx0, vy0);
            const uint8x16_t nx1 = veorq_u8(vx1, vy1);
            vst1q_u8(x + i, nx0);
            vst1q_u8(x + i + 16u, nx1);
            vst1q_u8(y + i, vx0);
            vst1q_u8(y + i + 16u, vx1);
        }
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t vx = vld1q_u8(x + i);
            const uint8x16_t vy = vld1q_u8(y + i);
            vst1q_u8(x + i, veorq_u8(vx, vy));
            vst1q_u8(y + i, vx);
        }
        for (; i < nbytes; ++i) {
            const uint8_t vx = x[i];
            x[i] = static_cast<uint8_t>(vx ^ y[i]);
            y[i] = vx;
        }
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, w);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t vx0 = vld1q_u8(x + i);
        const uint8x16_t vx1 = vld1q_u8(x + i + 16u);
        const uint8x16_t vy0 = vld1q_u8(y + i);
        const uint8x16_t vy1 = vld1q_u8(y + i + 16u);
        const uint8x16_t nx0 = neon_gf_mul_xor_vec(vx0, vy0, tbl, mask_0f);
        const uint8x16_t nx1 = neon_gf_mul_xor_vec(vx1, vy1, tbl, mask_0f);
        vst1q_u8(x + i, nx0);
        vst1q_u8(x + i + 16u, nx1);
        vst1q_u8(y + i, veorq_u8(vy0, nx0));
        vst1q_u8(y + i + 16u, veorq_u8(vy1, nx1));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8x16_t vx = vld1q_u8(x + i);
        const uint8x16_t vy = vld1q_u8(y + i);
        const uint8x16_t nx = neon_gf_mul_xor_vec(vx, vy, tbl, mask_0f);
        vst1q_u8(x + i, nx);
        vst1q_u8(y + i, veorq_u8(vy, nx));
    }
    const NibblePair& e = tbl_base[w];
    for (; i < nbytes; ++i) {
        const uint8_t vy = y[i];
        const uint8_t nx = static_cast<uint8_t>(x[i] ^ e.lo[vy & 0x0Fu] ^ e.hi[vy >> 4u]);
        x[i] = nx;
        y[i] = static_cast<uint8_t>(vy ^ nx);
    }
}

void neon_bfly_r2_inv_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        neon_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            const uint8x16_t vx0 = vld1q_u8(x + i);
            const uint8x16_t vx1 = vld1q_u8(x + i + 16u);
            const uint8x16_t vy0 = vld1q_u8(y + i);
            const uint8x16_t vy1 = vld1q_u8(y + i + 16u);
            vst1q_u8(y + i, veorq_u8(vx0, vy0));
            vst1q_u8(y + i + 16u, veorq_u8(vx1, vy1));
            vst1q_u8(x + i, vy0);
            vst1q_u8(x + i + 16u, vy1);
        }
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t vx = vld1q_u8(x + i);
            const uint8x16_t vy = vld1q_u8(y + i);
            vst1q_u8(y + i, veorq_u8(vx, vy));
            vst1q_u8(x + i, vy);
        }
        for (; i < nbytes; ++i) {
            const uint8_t vy = y[i];
            y[i] = static_cast<uint8_t>(x[i] ^ vy);
            x[i] = vy;
        }
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, w);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t vx0 = vld1q_u8(x + i);
        const uint8x16_t vx1 = vld1q_u8(x + i + 16u);
        const uint8x16_t ny0 = veorq_u8(vld1q_u8(y + i), vx0);
        const uint8x16_t ny1 = veorq_u8(vld1q_u8(y + i + 16u), vx1);
        vst1q_u8(y + i, ny0);
        vst1q_u8(y + i + 16u, ny1);
        vst1q_u8(x + i, neon_gf_mul_xor_vec(vx0, ny0, tbl, mask_0f));
        vst1q_u8(x + i + 16u, neon_gf_mul_xor_vec(vx1, ny1, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8x16_t vx = vld1q_u8(x + i);
        const uint8x16_t ny = veorq_u8(vld1q_u8(y + i), vx);
        vst1q_u8(y + i, ny);
        vst1q_u8(x + i, neon_gf_mul_xor_vec(vx, ny, tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[w];
    for (; i < nbytes; ++i) {
        const uint8_t vx = x[i];
        const uint8_t ny = static_cast<uint8_t>(y[i] ^ vx);
        y[i] = ny;
        x[i] = static_cast<uint8_t>(vx ^ e.lo[ny & 0x0Fu] ^ e.hi[ny >> 4u]);
    }
}

void neon_bfly_r2_fwd_oop_gf8(uint8_t* dx,
                              uint8_t* dy,
                              const uint8_t* sx,
                              const uint8_t* sy,
                              uint8_t w,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            const uint8x16_t x0 = vld1q_u8(sx + i);
            const uint8x16_t x1 = vld1q_u8(sx + i + 16u);
            const uint8x16_t y0 = vld1q_u8(sy + i);
            const uint8x16_t y1 = vld1q_u8(sy + i + 16u);
            vst1q_u8(dx + i, x0);
            vst1q_u8(dx + i + 16u, x1);
            vst1q_u8(dy + i, veorq_u8(x0, y0));
            vst1q_u8(dy + i + 16u, veorq_u8(x1, y1));
        }
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t x0 = vld1q_u8(sx + i);
            const uint8x16_t y0 = vld1q_u8(sy + i);
            vst1q_u8(dx + i, x0);
            vst1q_u8(dy + i, veorq_u8(x0, y0));
        }
        for (; i < nbytes; ++i) {
            const uint8_t vx = sx[i];
            const uint8_t vy = sy[i];
            dx[i] = vx;
            dy[i] = static_cast<uint8_t>(vx ^ vy);
        }
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, w);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t vx0 = vld1q_u8(sx + i);
        const uint8x16_t vx1 = vld1q_u8(sx + i + 16u);
        const uint8x16_t vy0 = vld1q_u8(sy + i);
        const uint8x16_t vy1 = vld1q_u8(sy + i + 16u);
        const uint8x16_t nx0 = neon_gf_mul_xor_vec(vx0, vy0, tbl, mask_0f);
        const uint8x16_t nx1 = neon_gf_mul_xor_vec(vx1, vy1, tbl, mask_0f);
        vst1q_u8(dx + i, nx0);
        vst1q_u8(dx + i + 16u, nx1);
        vst1q_u8(dy + i, veorq_u8(vy0, nx0));
        vst1q_u8(dy + i + 16u, veorq_u8(vy1, nx1));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8x16_t vx = vld1q_u8(sx + i);
        const uint8x16_t vy = vld1q_u8(sy + i);
        const uint8x16_t nx = neon_gf_mul_xor_vec(vx, vy, tbl, mask_0f);
        vst1q_u8(dx + i, nx);
        vst1q_u8(dy + i, veorq_u8(vy, nx));
    }
    const NibblePair& e = tbl_base[w];
    for (; i < nbytes; ++i) {
        const uint8_t vx = sx[i];
        const uint8_t vy = sy[i];
        const uint8_t nx = static_cast<uint8_t>(vx ^ e.lo[vy & 0x0Fu] ^ e.hi[vy >> 4u]);
        dx[i] = nx;
        dy[i] = static_cast<uint8_t>(vy ^ nx);
    }
}

void neon_r2_lo_only_oop_gf8(uint8_t* dst,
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
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(lo + i), vld1q_u8(hi + i)));
            vst1q_u8(dst + i + 16u, veorq_u8(vld1q_u8(lo + i + 16u), vld1q_u8(hi + i + 16u)));
        }
        for (; nbytes - i >= 16u; i += 16u) {
            vst1q_u8(dst + i, veorq_u8(vld1q_u8(lo + i), vld1q_u8(hi + i)));
        }
        for (; i < nbytes; ++i) {
            dst[i] = static_cast<uint8_t>(lo[i] ^ hi[i]);
        }
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, w);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t l0 = vld1q_u8(lo + i);
        const uint8x16_t l1 = vld1q_u8(lo + i + 16u);
        const uint8x16_t h0 = vld1q_u8(hi + i);
        const uint8x16_t h1 = vld1q_u8(hi + i + 16u);
        vst1q_u8(dst + i, neon_gf_mul_xor_vec(l0, h0, tbl, mask_0f));
        vst1q_u8(dst + i + 16u, neon_gf_mul_xor_vec(l1, h1, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        vst1q_u8(dst + i, neon_gf_mul_xor_vec(vld1q_u8(lo + i), vld1q_u8(hi + i), tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[w];
    for (; i < nbytes; ++i) {
        const uint8_t hv = hi[i];
        dst[i] = static_cast<uint8_t>(lo[i] ^ e.lo[hv & 0x0Fu] ^ e.hi[hv >> 4u]);
    }
}

// 1-pass inverse butterfly when input y == 0: y' = x, x' = (w ^ 1) * x.
void neon_r2_inv_zero_hi_gf8(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        safe_copy(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        safe_copy(y, x, nbytes);
        std::memset(x, 0, nbytes);
        return;
    }
    const uint8_t c = static_cast<uint8_t>(w ^ 1u);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl = neon_load_tbl(tbl_base, c);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8x16_t vx0 = vld1q_u8(x + i);
        const uint8x16_t vx1 = vld1q_u8(x + i + 16u);
        vst1q_u8(y + i, vx0);
        vst1q_u8(y + i + 16u, vx1);
        vst1q_u8(x + i, neon_gf_mul_vec(vx0, tbl, mask_0f));
        vst1q_u8(x + i + 16u, neon_gf_mul_vec(vx1, tbl, mask_0f));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8x16_t vx = vld1q_u8(x + i);
        vst1q_u8(y + i, vx);
        vst1q_u8(x + i, neon_gf_mul_vec(vx, tbl, mask_0f));
    }
    const NibblePair& e = tbl_base[c];
    for (; i < nbytes; ++i) {
        const uint8_t vx = x[i];
        y[i] = vx;
        x[i] = static_cast<uint8_t>(e.lo[vx & 0x0Fu] ^ e.hi[vx >> 4u]);
    }
}

void neon_bfly_r2_fwd_gf16(uint8_t* x0,
                           uint8_t* x1,
                           uint8_t* y0,
                           uint8_t* y1,
                           uint16_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (local_gf16_hi(w) == 0u) {
        const uint8_t w8 = local_gf16_lo(w);
        neon_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        neon_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(w);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t vx0a = vld1q_u8(x0 + i);
        uint8x16_t vx1a = vld1q_u8(x1 + i);
        const uint8x16_t vy0a = vld1q_u8(y0 + i);
        const uint8x16_t vy1a = vld1q_u8(y1 + i);
        neon_gf16_mac_hoisted(vx0a, vx1a, vy0a, vy1a, tt, mask_0f);
        vst1q_u8(x0 + i, vx0a);
        vst1q_u8(x1 + i, vx1a);
        vst1q_u8(y0 + i, veorq_u8(vy0a, vx0a));
        vst1q_u8(y1 + i, veorq_u8(vy1a, vx1a));

        uint8x16_t vx0b = vld1q_u8(x0 + i + 16u);
        uint8x16_t vx1b = vld1q_u8(x1 + i + 16u);
        const uint8x16_t vy0b = vld1q_u8(y0 + i + 16u);
        const uint8x16_t vy1b = vld1q_u8(y1 + i + 16u);
        neon_gf16_mac_hoisted(vx0b, vx1b, vy0b, vy1b, tt, mask_0f);
        vst1q_u8(x0 + i + 16u, vx0b);
        vst1q_u8(x1 + i + 16u, vx1b);
        vst1q_u8(y0 + i + 16u, veorq_u8(vy0b, vx0b));
        vst1q_u8(y1 + i + 16u, veorq_u8(vy1b, vx1b));
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t vx0 = vld1q_u8(x0 + i);
        uint8x16_t vx1 = vld1q_u8(x1 + i);
        const uint8x16_t vy0 = vld1q_u8(y0 + i);
        const uint8x16_t vy1 = vld1q_u8(y1 + i);
        neon_gf16_mac_hoisted(vx0, vx1, vy0, vy1, tt, mask_0f);
        vst1q_u8(x0 + i, vx0);
        vst1q_u8(x1 + i, vx1);
        vst1q_u8(y0 + i, veorq_u8(vy0, vx0));
        vst1q_u8(y1 + i, veorq_u8(vy1, vx1));
    }
    for (; i < nbytes; ++i) {
        const uint16_t vx = local_gf16_pack(x0[i], x1[i]);
        const uint16_t vy = local_gf16_pack(y0[i], y1[i]);
        const uint16_t nx = static_cast<uint16_t>(vx ^ gf16_mul_lut(vy, w));
        const uint16_t ny = static_cast<uint16_t>(vy ^ nx);
        x0[i] = local_gf16_lo(nx);
        x1[i] = local_gf16_hi(nx);
        y0[i] = local_gf16_lo(ny);
        y1[i] = local_gf16_hi(ny);
    }
}

void neon_bfly_r2_inv_gf16(uint8_t* x0,
                           uint8_t* x1,
                           uint8_t* y0,
                           uint8_t* y1,
                           uint16_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (local_gf16_hi(w) == 0u) {
        const uint8_t w8 = local_gf16_lo(w);
        neon_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        neon_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(w);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t vx0a = vld1q_u8(x0 + i);
        uint8x16_t vx1a = vld1q_u8(x1 + i);
        const uint8x16_t ny0a = veorq_u8(vld1q_u8(y0 + i), vx0a);
        const uint8x16_t ny1a = veorq_u8(vld1q_u8(y1 + i), vx1a);
        vst1q_u8(y0 + i, ny0a);
        vst1q_u8(y1 + i, ny1a);
        neon_gf16_mac_hoisted(vx0a, vx1a, ny0a, ny1a, tt, mask_0f);
        vst1q_u8(x0 + i, vx0a);
        vst1q_u8(x1 + i, vx1a);

        uint8x16_t vx0b = vld1q_u8(x0 + i + 16u);
        uint8x16_t vx1b = vld1q_u8(x1 + i + 16u);
        const uint8x16_t ny0b = veorq_u8(vld1q_u8(y0 + i + 16u), vx0b);
        const uint8x16_t ny1b = veorq_u8(vld1q_u8(y1 + i + 16u), vx1b);
        vst1q_u8(y0 + i + 16u, ny0b);
        vst1q_u8(y1 + i + 16u, ny1b);
        neon_gf16_mac_hoisted(vx0b, vx1b, ny0b, ny1b, tt, mask_0f);
        vst1q_u8(x0 + i + 16u, vx0b);
        vst1q_u8(x1 + i + 16u, vx1b);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t vx0 = vld1q_u8(x0 + i);
        uint8x16_t vx1 = vld1q_u8(x1 + i);
        const uint8x16_t ny0 = veorq_u8(vld1q_u8(y0 + i), vx0);
        const uint8x16_t ny1 = veorq_u8(vld1q_u8(y1 + i), vx1);
        vst1q_u8(y0 + i, ny0);
        vst1q_u8(y1 + i, ny1);
        neon_gf16_mac_hoisted(vx0, vx1, ny0, ny1, tt, mask_0f);
        vst1q_u8(x0 + i, vx0);
        vst1q_u8(x1 + i, vx1);
    }
    for (; i < nbytes; ++i) {
        const uint16_t vx = local_gf16_pack(x0[i], x1[i]);
        const uint16_t ny = static_cast<uint16_t>(local_gf16_pack(y0[i], y1[i]) ^ vx);
        const uint16_t nx = static_cast<uint16_t>(vx ^ gf16_mul_lut(ny, w));
        y0[i] = local_gf16_lo(ny);
        y1[i] = local_gf16_hi(ny);
        x0[i] = local_gf16_lo(nx);
        x1[i] = local_gf16_hi(nx);
    }
}

void neon_bfly_r2_fwd_oop_gf16(uint8_t* dx0,
                               uint8_t* dx1,
                               uint8_t* dy0,
                               uint8_t* dy1,
                               const uint8_t* sx0,
                               const uint8_t* sx1,
                               const uint8_t* sy0,
                               const uint8_t* sy1,
                               uint16_t w,
                               size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (local_gf16_hi(w) == 0u) {
        const uint8_t w8 = local_gf16_lo(w);
        neon_bfly_r2_fwd_oop_gf8(dx0, dy0, sx0, sy0, w8, nbytes);
        neon_bfly_r2_fwd_oop_gf8(dx1, dy1, sx1, sy1, w8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(w);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t vx0 = vld1q_u8(sx0 + i);
        uint8x16_t vx1 = vld1q_u8(sx1 + i);
        const uint8x16_t vy0 = vld1q_u8(sy0 + i);
        const uint8x16_t vy1 = vld1q_u8(sy1 + i);
        neon_gf16_mac_hoisted(vx0, vx1, vy0, vy1, tt, mask_0f);
        vst1q_u8(dx0 + i, vx0);
        vst1q_u8(dx1 + i, vx1);
        vst1q_u8(dy0 + i, veorq_u8(vy0, vx0));
        vst1q_u8(dy1 + i, veorq_u8(vy1, vx1));
    }
    for (; i < nbytes; ++i) {
        const uint16_t vx = local_gf16_pack(sx0[i], sx1[i]);
        const uint16_t vy = local_gf16_pack(sy0[i], sy1[i]);
        const uint16_t nx = static_cast<uint16_t>(vx ^ gf16_mul_lut(vy, w));
        const uint16_t ny = static_cast<uint16_t>(vy ^ nx);
        dx0[i] = local_gf16_lo(nx);
        dx1[i] = local_gf16_hi(nx);
        dy0[i] = local_gf16_lo(ny);
        dy1[i] = local_gf16_hi(ny);
    }
}

void neon_r2_lo_only_oop_gf16(uint8_t* d0,
                              uint8_t* d1,
                              const uint8_t* lo0,
                              const uint8_t* lo1,
                              const uint8_t* hi0,
                              const uint8_t* hi1,
                              uint16_t w,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (local_gf16_hi(w) == 0u) {
        const uint8_t w8 = local_gf16_lo(w);
        neon_r2_lo_only_oop_gf8(d0, lo0, hi0, w8, nbytes);
        neon_r2_lo_only_oop_gf8(d1, lo1, hi1, w8, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(w);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t u0 = vld1q_u8(lo0 + i);
        uint8x16_t u1 = vld1q_u8(lo1 + i);
        neon_gf16_mac_hoisted(u0, u1, vld1q_u8(hi0 + i), vld1q_u8(hi1 + i), tt, mask_0f);
        vst1q_u8(d0 + i, u0);
        vst1q_u8(d1 + i, u1);
    }
    for (; i < nbytes; ++i) {
        const uint16_t v = static_cast<uint16_t>(
            local_gf16_pack(lo0[i], lo1[i]) ^ gf16_mul_lut(local_gf16_pack(hi0[i], hi1[i]), w));
        d0[i] = local_gf16_lo(v);
        d1[i] = local_gf16_hi(v);
    }
}

void neon_r2_inv_zero_hi_gf16(uint8_t* x0,
                              uint8_t* x1,
                              uint8_t* y0,
                              uint8_t* y1,
                              uint16_t w,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (local_gf16_hi(w) == 0u) {
        const uint8_t w8 = local_gf16_lo(w);
        neon_r2_inv_zero_hi_gf8(x0, y0, w8, nbytes);
        neon_r2_inv_zero_hi_gf8(x1, y1, w8, nbytes);
        return;
    }
    const uint16_t c = static_cast<uint16_t>(w ^ 1u);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw16 tw = make_local_tw16(c);
    const NeonTw16Tbl tt = neon_load_tw16(tbl_base, tw);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8x16_t vx0 = vld1q_u8(x0 + i);
        const uint8x16_t vx1 = vld1q_u8(x1 + i);
        vst1q_u8(y0 + i, vx0);
        vst1q_u8(y1 + i, vx1);
        uint8x16_t r0, r1;
        neon_gf16_mul_hoisted(vx0, vx1, tt, mask_0f, r0, r1);
        vst1q_u8(x0 + i, r0);
        vst1q_u8(x1 + i, r1);
    }
    for (; i < nbytes; ++i) {
        const uint8_t vx0 = x0[i];
        const uint8_t vx1 = x1[i];
        y0[i] = vx0;
        y1[i] = vx1;
        const uint16_t p = gf16_mul_lut(local_gf16_pack(vx0, vx1), c);
        x0[i] = local_gf16_lo(p);
        x1[i] = local_gf16_hi(p);
    }
}

// GF(2^32) Radix-2 butterflies: hoist all 9 Karatsuba LUT pairs (tm0+tm1+tm2 = 18 Q regs) next
// to mask_0f, up to 8 data and 2-3 scratch Q regs (<= 31/32) -> 0 inner-loop LUT loads.
CHEETAH_NOINLINE void neon_bfly_r2_fwd_gf32_general(uint8_t* x0,
                                                    uint8_t* x1,
                                                    uint8_t* x2,
                                                    uint8_t* x3,
                                                    uint8_t* y0,
                                                    uint8_t* y1,
                                                    uint8_t* y2,
                                                    uint8_t* y3,
                                                    const LocalTw32& tw,
                                                    uint32_t raw_w,
                                                    size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t vy0 = vld1q_u8(y0 + i);
            const uint8x16_t vy1 = vld1q_u8(y1 + i);
            const uint8x16_t vy2 = vld1q_u8(y2 + i);
            const uint8x16_t vy3 = vld1q_u8(y3 + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(vy0, vy1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, vy2, vy3, tm1, mask_0f);
            const uint8x16_t nx0 = veorq_u8(vld1q_u8(x0 + i), c0);
            vst1q_u8(x0 + i, nx0);
            vst1q_u8(y0 + i, veorq_u8(vy0, nx0));
            const uint8x16_t nx1 = veorq_u8(vld1q_u8(x1 + i), c1);
            vst1q_u8(x1 + i, nx1);
            vst1q_u8(y1 + i, veorq_u8(vy1, nx1));
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(vy0, vy2), veorq_u8(vy1, vy3), tm2, mask_0f);
            const uint8x16_t nx2 = veorq_u8(vld1q_u8(x2 + i), c2);
            vst1q_u8(x2 + i, nx2);
            vst1q_u8(y2 + i, veorq_u8(vy2, nx2));
            const uint8x16_t nx3 = veorq_u8(vld1q_u8(x3 + i), c3);
            vst1q_u8(x3 + i, nx3);
            vst1q_u8(y3 + i, veorq_u8(vy3, nx3));
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t vx = local_gf32_pack4(x0[i], x1[i], x2[i], x3[i]);
        const uint32_t vy = local_gf32_pack4(y0[i], y1[i], y2[i], y3[i]);
        const uint32_t nx = vx ^ gf32_mul_lut(vy, raw_w);
        const uint32_t ny = vy ^ nx;
        x0[i] = static_cast<uint8_t>(nx & 0xFFu);
        x1[i] = static_cast<uint8_t>((nx >> 8u) & 0xFFu);
        x2[i] = static_cast<uint8_t>((nx >> 16u) & 0xFFu);
        x3[i] = static_cast<uint8_t>(nx >> 24u);
        y0[i] = static_cast<uint8_t>(ny & 0xFFu);
        y1[i] = static_cast<uint8_t>((ny >> 8u) & 0xFFu);
        y2[i] = static_cast<uint8_t>((ny >> 16u) & 0xFFu);
        y3[i] = static_cast<uint8_t>(ny >> 24u);
    }
}

void neon_bfly_r2_fwd_gf32(uint8_t* const x[4],
                           uint8_t* const y[4],
                           uint32_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) neon_bfly_r2_fwd_gf8(x[q], y[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        neon_bfly_r2_fwd_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        neon_bfly_r2_fwd_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    neon_bfly_r2_fwd_gf32_general(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], tw, w, nbytes);
}

CHEETAH_NOINLINE void neon_bfly_r2_inv_gf32_general(uint8_t* x0,
                                                    uint8_t* x1,
                                                    uint8_t* x2,
                                                    uint8_t* x3,
                                                    uint8_t* y0,
                                                    uint8_t* y1,
                                                    uint8_t* y2,
                                                    uint8_t* y3,
                                                    const LocalTw32& tw,
                                                    uint32_t raw_w,
                                                    size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            uint8x16_t ny0 = veorq_u8(vld1q_u8(x0 + i), vld1q_u8(y0 + i));
            uint8x16_t ny1 = veorq_u8(vld1q_u8(x1 + i), vld1q_u8(y1 + i));
            uint8x16_t ny2 = veorq_u8(vld1q_u8(x2 + i), vld1q_u8(y2 + i));
            uint8x16_t ny3 = veorq_u8(vld1q_u8(x3 + i), vld1q_u8(y3 + i));
            NEON_PIN_VEC(ny0);
            NEON_PIN_VEC(ny1);
            NEON_PIN_VEC(ny2);
            NEON_PIN_VEC(ny3);
            vst1q_u8(y0 + i, ny0);
            vst1q_u8(y1 + i, ny1);
            vst1q_u8(y2 + i, ny2);
            vst1q_u8(y3 + i, ny3);
            // Form the Karatsuba middle operands first so ny0/ny1 and ny2/ny3 die right after
            // their products: peak 6 live data Q regs next to the 18 hoisted LUT + mask_0f.
            // The pins stop +sha3 builds from re-deriving ny via EOR3 on the raw x/y loads
            // (which would keep all 8 loads live and spill hoisted LUT registers).
            const uint8x16_t s0 = veorq_u8(ny0, ny2);
            const uint8x16_t s1 = veorq_u8(ny1, ny3);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(ny0, ny1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, ny2, ny3, tm1, mask_0f);
            vst1q_u8(x0 + i, veorq_u8(vld1q_u8(x0 + i), c0));
            vst1q_u8(x1 + i, veorq_u8(vld1q_u8(x1 + i), c1));
            neon_gf16_mac_hoisted(c2, c3, s0, s1, tm2, mask_0f);
            vst1q_u8(x2 + i, veorq_u8(vld1q_u8(x2 + i), c2));
            vst1q_u8(x3 + i, veorq_u8(vld1q_u8(x3 + i), c3));
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t vx = local_gf32_pack4(x0[i], x1[i], x2[i], x3[i]);
        const uint32_t ny = local_gf32_pack4(y0[i], y1[i], y2[i], y3[i]) ^ vx;
        const uint32_t nx = vx ^ gf32_mul_lut(ny, raw_w);
        y0[i] = static_cast<uint8_t>(ny & 0xFFu);
        y1[i] = static_cast<uint8_t>((ny >> 8u) & 0xFFu);
        y2[i] = static_cast<uint8_t>((ny >> 16u) & 0xFFu);
        y3[i] = static_cast<uint8_t>(ny >> 24u);
        x0[i] = static_cast<uint8_t>(nx & 0xFFu);
        x1[i] = static_cast<uint8_t>((nx >> 8u) & 0xFFu);
        x2[i] = static_cast<uint8_t>((nx >> 16u) & 0xFFu);
        x3[i] = static_cast<uint8_t>(nx >> 24u);
    }
}

void neon_bfly_r2_inv_gf32(uint8_t* const x[4],
                           uint8_t* const y[4],
                           uint32_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) neon_bfly_r2_inv_gf8(x[q], y[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        neon_bfly_r2_inv_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        neon_bfly_r2_inv_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const LocalTw32 tw = make_local_tw32(w);
    neon_bfly_r2_inv_gf32_general(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], tw, w, nbytes);
}

CHEETAH_FORCE_INLINE void neon_bfly_r2_inv_gf32_slab(const PlaneSlab& xs,
                                                     size_t ox,
                                                     const PlaneSlab& ys,
                                                     size_t oy,
                                                     uint32_t w,
                                                     size_t nbytes) noexcept {
    uint8_t* xp[4];
    uint8_t* yp[4];
    neon_set_ptr4(xp, xs.p, ox);
    neon_set_ptr4(yp, ys.p, oy);
    neon_bfly_r2_inv_gf32(xp, yp, w, nbytes);
}

CHEETAH_NOINLINE void neon_bfly_r2_fwd_oop_gf32_slab(const PlaneSlab& dst,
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
            neon_bfly_r2_fwd_oop_gf8(dst.p[q] + odx, dst.p[q] + ody, src.p[q] + osx,
                                     src.p[q] + osy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        neon_bfly_r2_fwd_oop_gf16(dst.p[0] + odx, dst.p[1] + odx, dst.p[0] + ody, dst.p[1] + ody,
                                  src.p[0] + osx, src.p[1] + osx, src.p[0] + osy, src.p[1] + osy,
                                  w16, nbytes);
        neon_bfly_r2_fwd_oop_gf16(dst.p[2] + odx, dst.p[3] + odx, dst.p[2] + ody, dst.p[3] + ody,
                                  src.p[2] + osx, src.p[3] + osx, src.p[2] + osy, src.p[3] + osy,
                                  w16, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw32 tw = make_local_tw32(w);
    uint8_t* dx[4] = {dst.p[0] + odx, dst.p[1] + odx, dst.p[2] + odx, dst.p[3] + odx};
    uint8_t* dy[4] = {dst.p[0] + ody, dst.p[1] + ody, dst.p[2] + ody, dst.p[3] + ody};
    const uint8_t* sx[4] = {src.p[0] + osx, src.p[1] + osx, src.p[2] + osx, src.p[3] + osx};
    const uint8_t* sy[4] = {src.p[0] + osy, src.p[1] + osy, src.p[2] + osy, src.p[3] + osy};
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t vy0 = vld1q_u8(sy[0] + i);
            const uint8x16_t vy1 = vld1q_u8(sy[1] + i);
            const uint8x16_t vy2 = vld1q_u8(sy[2] + i);
            const uint8x16_t vy3 = vld1q_u8(sy[3] + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(vy0, vy1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, vy2, vy3, tm1, mask_0f);
            const uint8x16_t nx0 = veorq_u8(vld1q_u8(sx[0] + i), c0);
            vst1q_u8(dx[0] + i, nx0);
            vst1q_u8(dy[0] + i, veorq_u8(vy0, nx0));
            const uint8x16_t nx1 = veorq_u8(vld1q_u8(sx[1] + i), c1);
            vst1q_u8(dx[1] + i, nx1);
            vst1q_u8(dy[1] + i, veorq_u8(vy1, nx1));
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(vy0, vy2), veorq_u8(vy1, vy3), tm2, mask_0f);
            const uint8x16_t nx2 = veorq_u8(vld1q_u8(sx[2] + i), c2);
            vst1q_u8(dx[2] + i, nx2);
            vst1q_u8(dy[2] + i, veorq_u8(vy2, nx2));
            const uint8x16_t nx3 = veorq_u8(vld1q_u8(sx[3] + i), c3);
            vst1q_u8(dx[3] + i, nx3);
            vst1q_u8(dy[3] + i, veorq_u8(vy3, nx3));
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t vx = local_gf32_pack4(sx[0][i], sx[1][i], sx[2][i], sx[3][i]);
        const uint32_t vy = local_gf32_pack4(sy[0][i], sy[1][i], sy[2][i], sy[3][i]);
        const uint32_t nx = vx ^ gf32_mul_lut(vy, w);
        const uint32_t ny = vy ^ nx;
        dx[0][i] = static_cast<uint8_t>(nx & 0xFFu);
        dx[1][i] = static_cast<uint8_t>((nx >> 8u) & 0xFFu);
        dx[2][i] = static_cast<uint8_t>((nx >> 16u) & 0xFFu);
        dx[3][i] = static_cast<uint8_t>(nx >> 24u);
        dy[0][i] = static_cast<uint8_t>(ny & 0xFFu);
        dy[1][i] = static_cast<uint8_t>((ny >> 8u) & 0xFFu);
        dy[2][i] = static_cast<uint8_t>((ny >> 16u) & 0xFFu);
        dy[3][i] = static_cast<uint8_t>(ny >> 24u);
    }
}

CHEETAH_NOINLINE void neon_r2_lo_only_oop_gf32_slab(const PlaneSlab& dst,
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
            neon_r2_lo_only_oop_gf8(dst.p[q] + od, src.p[q] + olo, src.p[q] + ohi, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        neon_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo, src.p[1] + olo,
                                 src.p[0] + ohi, src.p[1] + ohi, w16, nbytes);
        neon_r2_lo_only_oop_gf16(dst.p[2] + od, dst.p[3] + od, src.p[2] + olo, src.p[3] + olo,
                                 src.p[2] + ohi, src.p[3] + ohi, w16, nbytes);
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw32 tw = make_local_tw32(w);
    uint8_t* dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
    const uint8_t* lp[4] = {src.p[0] + olo, src.p[1] + olo, src.p[2] + olo, src.p[3] + olo};
    const uint8_t* hp[4] = {src.p[0] + ohi, src.p[1] + ohi, src.p[2] + ohi, src.p[3] + ohi};
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t h0 = vld1q_u8(hp[0] + i);
            const uint8x16_t h1 = vld1q_u8(hp[1] + i);
            const uint8x16_t h2 = vld1q_u8(hp[2] + i);
            const uint8x16_t h3 = vld1q_u8(hp[3] + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(h0, h1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, h2, h3, tm1, mask_0f);
            vst1q_u8(dp[0] + i, veorq_u8(vld1q_u8(lp[0] + i), c0));
            vst1q_u8(dp[1] + i, veorq_u8(vld1q_u8(lp[1] + i), c1));
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(h0, h2), veorq_u8(h1, h3), tm2, mask_0f);
            vst1q_u8(dp[2] + i, veorq_u8(vld1q_u8(lp[2] + i), c2));
            vst1q_u8(dp[3] + i, veorq_u8(vld1q_u8(lp[3] + i), c3));
        }
    }
    for (; i < nbytes; ++i) {
        const uint32_t lv = local_gf32_pack4(lp[0][i], lp[1][i], lp[2][i], lp[3][i]);
        const uint32_t hv = local_gf32_pack4(hp[0][i], hp[1][i], hp[2][i], hp[3][i]);
        const uint32_t out = lv ^ gf32_mul_lut(hv, w);
        dp[0][i] = static_cast<uint8_t>(out & 0xFFu);
        dp[1][i] = static_cast<uint8_t>((out >> 8u) & 0xFFu);
        dp[2][i] = static_cast<uint8_t>((out >> 16u) & 0xFFu);
        dp[3][i] = static_cast<uint8_t>(out >> 24u);
    }
}

void neon_r2_inv_zero_hi_gf32_slab(const PlaneSlab& slab,
                                   size_t ox,
                                   size_t oy,
                                   uint32_t w,
                                   size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) {
            neon_r2_inv_zero_hi_gf8(slab.p[q] + ox, slab.p[q] + oy, w8, nbytes);
        }
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        neon_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                 w16, nbytes);
        neon_r2_inv_zero_hi_gf16(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy, slab.p[3] + oy,
                                 w16, nbytes);
        return;
    }
    const uint32_t c = w ^ 1u;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw32 tw = make_local_tw32(c);
    uint8_t* xp[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
    uint8_t* yp[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
    size_t i = 0u;
    if (nbytes >= 16u) {  // 1..15 B rows skip all 18 LUT loads and run the scalar tail
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            const uint8x16_t a0 = vld1q_u8(xp[0] + i);
            const uint8x16_t a1 = vld1q_u8(xp[1] + i);
            const uint8x16_t a2 = vld1q_u8(xp[2] + i);
            const uint8x16_t a3 = vld1q_u8(xp[3] + i);
            vst1q_u8(yp[0] + i, a0);
            vst1q_u8(yp[1] + i, a1);
            vst1q_u8(yp[2] + i, a2);
            vst1q_u8(yp[3] + i, a3);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(a0, a1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0;
            uint8x16_t c1 = p0_1;
            uint8x16_t c2 = p0_0;
            uint8x16_t c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, a2, a3, tm1, mask_0f);
            vst1q_u8(xp[0] + i, c0);
            vst1q_u8(xp[1] + i, c1);
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(a0, a2), veorq_u8(a1, a3), tm2, mask_0f);
            vst1q_u8(xp[2] + i, c2);
            vst1q_u8(xp[3] + i, c3);
        }
    }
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
// 3. Fused Hoisted-LUT Radix-4 / Radix-8 (GF8) & Fused Radix-4 (PhiLCH16)
// ============================================================================

CHEETAH_NOINLINE void neon_gf8_r4_fwd(uint8_t* p0,
                                      uint8_t* p1,
                                      uint8_t* p2,
                                      uint8_t* p3,
                                      size_t nbytes,
                                      uint8_t tw02,
                                      uint8_t tw01,
                                      uint8_t tw23) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl t02 = neon_load_tbl(tbl_base, tw02);
    const NeonTbl t01 = neon_load_tbl(tbl_base, tw01);
    const NeonTbl t23 = neon_load_tbl(tbl_base, tw23);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t a0 = vld1q_u8(p0 + i);
        uint8x16_t b0 = vld1q_u8(p1 + i);
        uint8x16_t c0 = vld1q_u8(p2 + i);
        uint8x16_t d0 = vld1q_u8(p3 + i);
        uint8x16_t a1 = vld1q_u8(p0 + i + 16u);
        uint8x16_t b1 = vld1q_u8(p1 + i + 16u);
        uint8x16_t c1 = vld1q_u8(p2 + i + 16u);
        uint8x16_t d1 = vld1q_u8(p3 + i + 16u);

        a0 = neon_gf_mul_xor_vec(a0, c0, t02, mask_0f);
        a1 = neon_gf_mul_xor_vec(a1, c1, t02, mask_0f);
        c0 = veorq_u8(c0, a0);
        c1 = veorq_u8(c1, a1);
        b0 = neon_gf_mul_xor_vec(b0, d0, t02, mask_0f);
        b1 = neon_gf_mul_xor_vec(b1, d1, t02, mask_0f);
        d0 = veorq_u8(d0, b0);
        d1 = veorq_u8(d1, b1);

        a0 = neon_gf_mul_xor_vec(a0, b0, t01, mask_0f);
        a1 = neon_gf_mul_xor_vec(a1, b1, t01, mask_0f);
        b0 = veorq_u8(b0, a0);
        b1 = veorq_u8(b1, a1);
        c0 = neon_gf_mul_xor_vec(c0, d0, t23, mask_0f);
        c1 = neon_gf_mul_xor_vec(c1, d1, t23, mask_0f);
        d0 = veorq_u8(d0, c0);
        d1 = veorq_u8(d1, c1);

        vst1q_u8(p0 + i, a0);
        vst1q_u8(p0 + i + 16u, a1);
        vst1q_u8(p1 + i, b0);
        vst1q_u8(p1 + i + 16u, b1);
        vst1q_u8(p2 + i, c0);
        vst1q_u8(p2 + i + 16u, c1);
        vst1q_u8(p3 + i, d0);
        vst1q_u8(p3 + i + 16u, d1);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t a = vld1q_u8(p0 + i);
        uint8x16_t b = vld1q_u8(p1 + i);
        uint8x16_t c = vld1q_u8(p2 + i);
        uint8x16_t d = vld1q_u8(p3 + i);
        a = neon_gf_mul_xor_vec(a, c, t02, mask_0f);
        c = veorq_u8(c, a);
        b = neon_gf_mul_xor_vec(b, d, t02, mask_0f);
        d = veorq_u8(d, b);
        a = neon_gf_mul_xor_vec(a, b, t01, mask_0f);
        b = veorq_u8(b, a);
        c = neon_gf_mul_xor_vec(c, d, t23, mask_0f);
        d = veorq_u8(d, c);
        vst1q_u8(p0 + i, a);
        vst1q_u8(p1 + i, b);
        vst1q_u8(p2 + i, c);
        vst1q_u8(p3 + i, d);
    }
    for (; i < nbytes; ++i) {
        uint8_t a = p0[i], b = p1[i], c = p2[i], d = p3[i];
        a = static_cast<uint8_t>(a ^ gf8_mul_lut(tw02, c));
        c = static_cast<uint8_t>(c ^ a);
        b = static_cast<uint8_t>(b ^ gf8_mul_lut(tw02, d));
        d = static_cast<uint8_t>(d ^ b);
        a = static_cast<uint8_t>(a ^ gf8_mul_lut(tw01, b));
        b = static_cast<uint8_t>(b ^ a);
        c = static_cast<uint8_t>(c ^ gf8_mul_lut(tw23, d));
        d = static_cast<uint8_t>(d ^ c);
        p0[i] = a;
        p1[i] = b;
        p2[i] = c;
        p3[i] = d;
    }
}

CHEETAH_NOINLINE void neon_gf8_r4_inv(uint8_t* p0,
                                      uint8_t* p1,
                                      uint8_t* p2,
                                      uint8_t* p3,
                                      size_t nbytes,
                                      uint8_t tw02,
                                      uint8_t tw01,
                                      uint8_t tw23) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl t02 = neon_load_tbl(tbl_base, tw02);
    const NeonTbl t01 = neon_load_tbl(tbl_base, tw01);
    const NeonTbl t23 = neon_load_tbl(tbl_base, tw23);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t a0 = vld1q_u8(p0 + i);
        uint8x16_t b0 = vld1q_u8(p1 + i);
        uint8x16_t c0 = vld1q_u8(p2 + i);
        uint8x16_t d0 = vld1q_u8(p3 + i);
        uint8x16_t a1 = vld1q_u8(p0 + i + 16u);
        uint8x16_t b1 = vld1q_u8(p1 + i + 16u);
        uint8x16_t c1 = vld1q_u8(p2 + i + 16u);
        uint8x16_t d1 = vld1q_u8(p3 + i + 16u);

        b0 = veorq_u8(b0, a0);
        b1 = veorq_u8(b1, a1);
        a0 = neon_gf_mul_xor_vec(a0, b0, t01, mask_0f);
        a1 = neon_gf_mul_xor_vec(a1, b1, t01, mask_0f);
        d0 = veorq_u8(d0, c0);
        d1 = veorq_u8(d1, c1);
        c0 = neon_gf_mul_xor_vec(c0, d0, t23, mask_0f);
        c1 = neon_gf_mul_xor_vec(c1, d1, t23, mask_0f);

        c0 = veorq_u8(c0, a0);
        c1 = veorq_u8(c1, a1);
        a0 = neon_gf_mul_xor_vec(a0, c0, t02, mask_0f);
        a1 = neon_gf_mul_xor_vec(a1, c1, t02, mask_0f);
        d0 = veorq_u8(d0, b0);
        d1 = veorq_u8(d1, b1);
        b0 = neon_gf_mul_xor_vec(b0, d0, t02, mask_0f);
        b1 = neon_gf_mul_xor_vec(b1, d1, t02, mask_0f);

        vst1q_u8(p0 + i, a0);
        vst1q_u8(p0 + i + 16u, a1);
        vst1q_u8(p1 + i, b0);
        vst1q_u8(p1 + i + 16u, b1);
        vst1q_u8(p2 + i, c0);
        vst1q_u8(p2 + i + 16u, c1);
        vst1q_u8(p3 + i, d0);
        vst1q_u8(p3 + i + 16u, d1);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t a = vld1q_u8(p0 + i);
        uint8x16_t b = vld1q_u8(p1 + i);
        uint8x16_t c = vld1q_u8(p2 + i);
        uint8x16_t d = vld1q_u8(p3 + i);
        b = veorq_u8(b, a);
        a = neon_gf_mul_xor_vec(a, b, t01, mask_0f);
        d = veorq_u8(d, c);
        c = neon_gf_mul_xor_vec(c, d, t23, mask_0f);
        c = veorq_u8(c, a);
        a = neon_gf_mul_xor_vec(a, c, t02, mask_0f);
        d = veorq_u8(d, b);
        b = neon_gf_mul_xor_vec(b, d, t02, mask_0f);
        vst1q_u8(p0 + i, a);
        vst1q_u8(p1 + i, b);
        vst1q_u8(p2 + i, c);
        vst1q_u8(p3 + i, d);
    }
    for (; i < nbytes; ++i) {
        uint8_t a = p0[i], b = p1[i], c = p2[i], d = p3[i];
        b = static_cast<uint8_t>(b ^ a);
        a = static_cast<uint8_t>(a ^ gf8_mul_lut(tw01, b));
        d = static_cast<uint8_t>(d ^ c);
        c = static_cast<uint8_t>(c ^ gf8_mul_lut(tw23, d));
        c = static_cast<uint8_t>(c ^ a);
        a = static_cast<uint8_t>(a ^ gf8_mul_lut(tw02, c));
        d = static_cast<uint8_t>(d ^ b);
        b = static_cast<uint8_t>(b ^ gf8_mul_lut(tw02, d));
        p0[i] = a;
        p1[i] = b;
        p2[i] = c;
        p3[i] = d;
    }
}

// GF(2^8) Fused Radix-8: hoists all live twiddle LUT pairs before the loop (general: 7 pairs =
// 14 Q regs + 8 data + mask_0f = 23/32 Q; ZeroLeading: 4 pairs). 0 inner-loop LUT reloads.
template <bool ZeroLeading>
CHEETAH_NOINLINE void neon_gf8_r8_fwd_t(uint8_t* base,
                                        size_t row_step,
                                        const uint8_t tw7[8],
                                        size_t nbytes) noexcept {
    uint8_t* r0 = base;
    uint8_t* r1 = base + row_step;
    uint8_t* r2 = base + 2u * row_step;
    uint8_t* r3 = base + 3u * row_step;
    uint8_t* r4 = base + 4u * row_step;
    uint8_t* r5 = base + 5u * row_step;
    uint8_t* r6 = base + 6u * row_step;
    uint8_t* r7 = base + 7u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    [[maybe_unused]] const NeonTbl t0 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[0]);
    [[maybe_unused]] const NeonTbl t1 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[1]);
    const NeonTbl t2 = neon_load_tbl(tbl_base, tw7[2]);
    [[maybe_unused]] const NeonTbl t3 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[3]);
    const NeonTbl t4 = neon_load_tbl(tbl_base, tw7[4]);
    const NeonTbl t5 = neon_load_tbl(tbl_base, tw7[5]);
    const NeonTbl t6 = neon_load_tbl(tbl_base, tw7[6]);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t v0 = vld1q_u8(r0 + i);
        uint8x16_t v1 = vld1q_u8(r1 + i);
        uint8x16_t v2 = vld1q_u8(r2 + i);
        uint8x16_t v3 = vld1q_u8(r3 + i);
        uint8x16_t v4 = vld1q_u8(r4 + i);
        uint8x16_t v5 = vld1q_u8(r5 + i);
        uint8x16_t v6 = vld1q_u8(r6 + i);
        uint8x16_t v7 = vld1q_u8(r7 + i);

        // Stage s0 + 2 (tw7[0])
        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v4, t0, mask_0f);
            NEON_PIN_VEC(v0);
            v1 = neon_gf_mul_xor_vec(v1, v5, t0, mask_0f);
            NEON_PIN_VEC(v1);
            v2 = neon_gf_mul_xor_vec(v2, v6, t0, mask_0f);
            NEON_PIN_VEC(v2);
            v3 = neon_gf_mul_xor_vec(v3, v7, t0, mask_0f);
            NEON_PIN_VEC(v3);
        }
        v4 = veorq_u8(v4, v0);
        v5 = veorq_u8(v5, v1);
        v6 = veorq_u8(v6, v2);
        v7 = veorq_u8(v7, v3);
        NEON_SCHED_BARRIER();

        // Stage s0 + 1 (tw7[1], tw7[2])
        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v2, t1, mask_0f);
            v1 = neon_gf_mul_xor_vec(v1, v3, t1, mask_0f);
        }
        v2 = veorq_u8(v2, v0);
        v3 = veorq_u8(v3, v1);
        NEON_PIN_VEC(v2);
        NEON_PIN_VEC(v3);
        NEON_SCHED_BARRIER();
        v4 = neon_gf_mul_xor_vec(v4, v6, t2, mask_0f);
        NEON_PIN_VEC(v4);
        v5 = neon_gf_mul_xor_vec(v5, v7, t2, mask_0f);
        NEON_PIN_VEC(v5);
        v6 = veorq_u8(v6, v4);
        v7 = veorq_u8(v7, v5);
        NEON_SCHED_BARRIER();

        // Stage s0 (tw7[3..6]): store each pair immediately to free Q regs (0 spills on +sha3!).
        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v1, t3, mask_0f);
        }
        v1 = veorq_u8(v1, v0);
        vst1q_u8(r0 + i, v0);
        vst1q_u8(r1 + i, v1);
        NEON_SCHED_BARRIER();

        v2 = neon_gf_mul_xor_vec(v2, v3, t4, mask_0f);
        v3 = veorq_u8(v3, v2);
        vst1q_u8(r2 + i, v2);
        vst1q_u8(r3 + i, v3);
        NEON_SCHED_BARRIER();

        v4 = neon_gf_mul_xor_vec(v4, v5, t5, mask_0f);
        v5 = veorq_u8(v5, v4);
        vst1q_u8(r4 + i, v4);
        vst1q_u8(r5 + i, v5);
        NEON_SCHED_BARRIER();

        v6 = neon_gf_mul_xor_vec(v6, v7, t6, mask_0f);
        v7 = veorq_u8(v7, v6);
        vst1q_u8(r6 + i, v6);
        vst1q_u8(r7 + i, v7);
    }
    for (; i < nbytes; ++i) {
        uint8_t v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        uint8_t v4 = r4[i], v5 = r5[i], v6 = r6[i], v7 = r7[i];
        if constexpr (!ZeroLeading) {
            v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[0], v4));
            v1 = static_cast<uint8_t>(v1 ^ gf8_mul_lut(tw7[0], v5));
            v2 = static_cast<uint8_t>(v2 ^ gf8_mul_lut(tw7[0], v6));
            v3 = static_cast<uint8_t>(v3 ^ gf8_mul_lut(tw7[0], v7));
        }
        v4 = static_cast<uint8_t>(v4 ^ v0);
        v5 = static_cast<uint8_t>(v5 ^ v1);
        v6 = static_cast<uint8_t>(v6 ^ v2);
        v7 = static_cast<uint8_t>(v7 ^ v3);
        if constexpr (!ZeroLeading) {
            v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[1], v2));
            v1 = static_cast<uint8_t>(v1 ^ gf8_mul_lut(tw7[1], v3));
        }
        v2 = static_cast<uint8_t>(v2 ^ v0);
        v3 = static_cast<uint8_t>(v3 ^ v1);
        v4 = static_cast<uint8_t>(v4 ^ gf8_mul_lut(tw7[2], v6));
        v5 = static_cast<uint8_t>(v5 ^ gf8_mul_lut(tw7[2], v7));
        v6 = static_cast<uint8_t>(v6 ^ v4);
        v7 = static_cast<uint8_t>(v7 ^ v5);
        if constexpr (!ZeroLeading) {
            v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[3], v1));
        }
        v1 = static_cast<uint8_t>(v1 ^ v0);
        v2 = static_cast<uint8_t>(v2 ^ gf8_mul_lut(tw7[4], v3));
        v3 = static_cast<uint8_t>(v3 ^ v2);
        v4 = static_cast<uint8_t>(v4 ^ gf8_mul_lut(tw7[5], v5));
        v5 = static_cast<uint8_t>(v5 ^ v4);
        v6 = static_cast<uint8_t>(v6 ^ gf8_mul_lut(tw7[6], v7));
        v7 = static_cast<uint8_t>(v7 ^ v6);
        r0[i] = v0;
        r1[i] = v1;
        r2[i] = v2;
        r3[i] = v3;
        r4[i] = v4;
        r5[i] = v5;
        r6[i] = v6;
        r7[i] = v7;
    }
}

template <bool ZeroLeading>
CHEETAH_NOINLINE void neon_gf8_r8_inv_t(uint8_t* base,
                                        size_t row_step,
                                        const uint8_t tw7[8],
                                        size_t nbytes) noexcept {
    uint8_t* r0 = base;
    uint8_t* r1 = base + row_step;
    uint8_t* r2 = base + 2u * row_step;
    uint8_t* r3 = base + 3u * row_step;
    uint8_t* r4 = base + 4u * row_step;
    uint8_t* r5 = base + 5u * row_step;
    uint8_t* r6 = base + 6u * row_step;
    uint8_t* r7 = base + 7u * row_step;
    const NibblePair* tbl_base = kNibbleTbl.entry;
    [[maybe_unused]] const NeonTbl t0 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[0]);
    [[maybe_unused]] const NeonTbl t1 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[1]);
    const NeonTbl t2 = neon_load_tbl(tbl_base, tw7[2]);
    [[maybe_unused]] const NeonTbl t3 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[3]);
    const NeonTbl t4 = neon_load_tbl(tbl_base, tw7[4]);
    const NeonTbl t5 = neon_load_tbl(tbl_base, tw7[5]);
    const NeonTbl t6 = neon_load_tbl(tbl_base, tw7[6]);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t v0 = vld1q_u8(r0 + i);
        uint8x16_t v1 = vld1q_u8(r1 + i);
        uint8x16_t v2 = vld1q_u8(r2 + i);
        uint8x16_t v3 = vld1q_u8(r3 + i);
        uint8x16_t v4 = vld1q_u8(r4 + i);
        uint8x16_t v5 = vld1q_u8(r5 + i);
        uint8x16_t v6 = vld1q_u8(r6 + i);
        uint8x16_t v7 = vld1q_u8(r7 + i);

        // Stage s0 (tw7[3..6])
        v1 = veorq_u8(v1, v0);
        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v1, t3, mask_0f);
        }
        v3 = veorq_u8(v3, v2);
        v2 = neon_gf_mul_xor_vec(v2, v3, t4, mask_0f);
        v5 = veorq_u8(v5, v4);
        v4 = neon_gf_mul_xor_vec(v4, v5, t5, mask_0f);
        v7 = veorq_u8(v7, v6);
        v6 = neon_gf_mul_xor_vec(v6, v7, t6, mask_0f);

        // Stage s0 + 1 (tw7[1], tw7[2])
        v2 = veorq_u8(v2, v0);
        v3 = veorq_u8(v3, v1);
        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v2, t1, mask_0f);
            v1 = neon_gf_mul_xor_vec(v1, v3, t1, mask_0f);
        }
        v6 = veorq_u8(v6, v4);
        v7 = veorq_u8(v7, v5);
        v4 = neon_gf_mul_xor_vec(v4, v6, t2, mask_0f);
        v5 = neon_gf_mul_xor_vec(v5, v7, t2, mask_0f);

        // Stage s0 + 2 (tw7[0])
        v4 = veorq_u8(v4, v0);
        v5 = veorq_u8(v5, v1);
        v6 = veorq_u8(v6, v2);
        v7 = veorq_u8(v7, v3);
        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v4, t0, mask_0f);
            v1 = neon_gf_mul_xor_vec(v1, v5, t0, mask_0f);
            v2 = neon_gf_mul_xor_vec(v2, v6, t0, mask_0f);
            v3 = neon_gf_mul_xor_vec(v3, v7, t0, mask_0f);
        }

        vst1q_u8(r0 + i, v0);
        vst1q_u8(r1 + i, v1);
        vst1q_u8(r2 + i, v2);
        vst1q_u8(r3 + i, v3);
        vst1q_u8(r4 + i, v4);
        vst1q_u8(r5 + i, v5);
        vst1q_u8(r6 + i, v6);
        vst1q_u8(r7 + i, v7);
    }
    for (; i < nbytes; ++i) {
        uint8_t v0 = r0[i], v1 = r1[i], v2 = r2[i], v3 = r3[i];
        uint8_t v4 = r4[i], v5 = r5[i], v6 = r6[i], v7 = r7[i];
        v1 = static_cast<uint8_t>(v1 ^ v0);
        if constexpr (!ZeroLeading) v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[3], v1));
        v3 = static_cast<uint8_t>(v3 ^ v2);
        v2 = static_cast<uint8_t>(v2 ^ gf8_mul_lut(tw7[4], v3));
        v5 = static_cast<uint8_t>(v5 ^ v4);
        v4 = static_cast<uint8_t>(v4 ^ gf8_mul_lut(tw7[5], v5));
        v7 = static_cast<uint8_t>(v7 ^ v6);
        v6 = static_cast<uint8_t>(v6 ^ gf8_mul_lut(tw7[6], v7));
        v2 = static_cast<uint8_t>(v2 ^ v0);
        v3 = static_cast<uint8_t>(v3 ^ v1);
        if constexpr (!ZeroLeading) {
            v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[1], v2));
            v1 = static_cast<uint8_t>(v1 ^ gf8_mul_lut(tw7[1], v3));
        }
        v6 = static_cast<uint8_t>(v6 ^ v4);
        v7 = static_cast<uint8_t>(v7 ^ v5);
        v4 = static_cast<uint8_t>(v4 ^ gf8_mul_lut(tw7[2], v6));
        v5 = static_cast<uint8_t>(v5 ^ gf8_mul_lut(tw7[2], v7));
        v4 = static_cast<uint8_t>(v4 ^ v0);
        v5 = static_cast<uint8_t>(v5 ^ v1);
        v6 = static_cast<uint8_t>(v6 ^ v2);
        v7 = static_cast<uint8_t>(v7 ^ v3);
        if constexpr (!ZeroLeading) {
            v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[0], v4));
            v1 = static_cast<uint8_t>(v1 ^ gf8_mul_lut(tw7[0], v5));
            v2 = static_cast<uint8_t>(v2 ^ gf8_mul_lut(tw7[0], v6));
            v3 = static_cast<uint8_t>(v3 ^ gf8_mul_lut(tw7[0], v7));
        }
        r0[i] = v0;
        r1[i] = v1;
        r2[i] = v2;
        r3[i] = v3;
        r4[i] = v4;
        r5[i] = v5;
        r6[i] = v6;
        r7[i] = v7;
    }
}

// PhiLCH16 Fused Radix-4: hoists all live Karatsuba LUT pairs with staged load/store. General
// case: 9 pairs (18 LUT + 1 mask_0f + 8 data + 3 scratch = 30 / 32 Q regs); Sub02: 7 pairs;
// Zero02: 6 pairs -> 0 inner-loop LUT loads in every specialization.
template <bool Zero02, bool Sub02>
CHEETAH_NOINLINE void neon_gf16_r4_fwd_t(uint8_t* p0,
                                         uint8_t* p1,
                                         size_t row_step,
                                         const LocalTw16& tw02,
                                         const LocalTw16& tw01,
                                         const LocalTw16& tw23,
                                         uint16_t raw_tw02,
                                         uint16_t raw_tw01,
                                         uint16_t raw_tw23,
                                         size_t nbytes) noexcept {
    uint8_t* a0p = p0;
    uint8_t* b0p = p0 + row_step;
    uint8_t* c0p = p0 + 2u * row_step;
    uint8_t* d0p = p0 + 3u * row_step;
    uint8_t* a1p = p1;
    uint8_t* b1p = p1 + row_step;
    uint8_t* c1p = p1 + 2u * row_step;
    uint8_t* d1p = p1 + 3u * row_step;

    const NibblePair* tbl_base = kNibbleTbl.entry;
    [[maybe_unused]] const NeonTbl t02_sub =
        (!Zero02 && Sub02) ? neon_load_tbl(tbl_base, tw02.k0) : NeonTbl{};
    [[maybe_unused]] const NeonTw16Tbl t02 =
        (!Zero02 && !Sub02) ? neon_load_tw16(tbl_base, tw02) : NeonTw16Tbl{};
    const NeonTw16Tbl t01 = neon_load_tw16(tbl_base, tw01);
    const NeonTw16Tbl t23 = neon_load_tw16(tbl_base, tw23);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        // Staged load: (a, c) first so peak data regs during pair 1 is 4.
        uint8x16_t a0 = vld1q_u8(a0p + i);
        uint8x16_t a1 = vld1q_u8(a1p + i);
        uint8x16_t c0 = vld1q_u8(c0p + i);
        uint8x16_t c1 = vld1q_u8(c1p + i);
        if constexpr (!Zero02) {
            if constexpr (Sub02) {
                a0 = neon_gf_mul_xor_vec(a0, c0, t02_sub, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, c1, t02_sub, mask_0f);
            } else {
                neon_gf16_mac_hoisted(a0, a1, c0, c1, t02, mask_0f);
            }
        }
        c0 = veorq_u8(c0, a0);
        c1 = veorq_u8(c1, a1);
        NEON_SCHED_BARRIER();

        // Load (b, d) and run hi-stage pair 2.
        uint8x16_t b0 = vld1q_u8(b0p + i);
        uint8x16_t b1 = vld1q_u8(b1p + i);
        uint8x16_t d0 = vld1q_u8(d0p + i);
        uint8x16_t d1 = vld1q_u8(d1p + i);
        if constexpr (!Zero02) {
            if constexpr (Sub02) {
                b0 = neon_gf_mul_xor_vec(b0, d0, t02_sub, mask_0f);
                b1 = neon_gf_mul_xor_vec(b1, d1, t02_sub, mask_0f);
            } else {
                neon_gf16_mac_hoisted(b0, b1, d0, d1, t02, mask_0f);
            }
        }
        d0 = veorq_u8(d0, b0);
        d1 = veorq_u8(d1, b1);
        NEON_SCHED_BARRIER();

        // Lo-stage pair 1 (a, b) -> store immediately to free 4 data Q regs!
        neon_gf16_mac_hoisted(a0, a1, b0, b1, t01, mask_0f);
        b0 = veorq_u8(b0, a0);
        b1 = veorq_u8(b1, a1);
        vst1q_u8(a0p + i, a0);
        vst1q_u8(a1p + i, a1);
        vst1q_u8(b0p + i, b0);
        vst1q_u8(b1p + i, b1);
        NEON_SCHED_BARRIER();

        // Lo-stage pair 2 (c, d) -> store (only 4 data Q regs live!).
        neon_gf16_mac_hoisted(c0, c1, d0, d1, t23, mask_0f);
        d0 = veorq_u8(d0, c0);
        d1 = veorq_u8(d1, c1);
        vst1q_u8(c0p + i, c0);
        vst1q_u8(c1p + i, c1);
        vst1q_u8(d0p + i, d0);
        vst1q_u8(d1p + i, d1);
    }
    for (; i < nbytes; ++i) {
        uint16_t a = local_gf16_pack(a0p[i], a1p[i]);
        uint16_t b = local_gf16_pack(b0p[i], b1p[i]);
        uint16_t c = local_gf16_pack(c0p[i], c1p[i]);
        uint16_t d = local_gf16_pack(d0p[i], d1p[i]);
        if constexpr (!Zero02) {
            a = static_cast<uint16_t>(a ^ gf16_mul_lut(c, raw_tw02));
            b = static_cast<uint16_t>(b ^ gf16_mul_lut(d, raw_tw02));
        }
        c = static_cast<uint16_t>(c ^ a);
        d = static_cast<uint16_t>(d ^ b);
        a = static_cast<uint16_t>(a ^ gf16_mul_lut(b, raw_tw01));
        b = static_cast<uint16_t>(b ^ a);
        c = static_cast<uint16_t>(c ^ gf16_mul_lut(d, raw_tw23));
        d = static_cast<uint16_t>(d ^ c);
        a0p[i] = local_gf16_lo(a); a1p[i] = local_gf16_hi(a);
        b0p[i] = local_gf16_lo(b); b1p[i] = local_gf16_hi(b);
        c0p[i] = local_gf16_lo(c); c1p[i] = local_gf16_hi(c);
        d0p[i] = local_gf16_lo(d); d1p[i] = local_gf16_hi(d);
    }
}

template <bool Zero02, bool Sub02>
CHEETAH_NOINLINE void neon_gf16_r4_inv_t(uint8_t* p0,
                                         uint8_t* p1,
                                         size_t row_step,
                                         const LocalTw16& tw02,
                                         const LocalTw16& tw01,
                                         const LocalTw16& tw23,
                                         uint16_t raw_tw02,
                                         uint16_t raw_tw01,
                                         uint16_t raw_tw23,
                                         size_t nbytes) noexcept {
    uint8_t* a0p = p0;
    uint8_t* b0p = p0 + row_step;
    uint8_t* c0p = p0 + 2u * row_step;
    uint8_t* d0p = p0 + 3u * row_step;
    uint8_t* a1p = p1;
    uint8_t* b1p = p1 + row_step;
    uint8_t* c1p = p1 + 2u * row_step;
    uint8_t* d1p = p1 + 3u * row_step;

    const NibblePair* tbl_base = kNibbleTbl.entry;
    [[maybe_unused]] const NeonTbl t02_sub =
        (!Zero02 && Sub02) ? neon_load_tbl(tbl_base, tw02.k0) : NeonTbl{};
    [[maybe_unused]] const NeonTw16Tbl t02 =
        (!Zero02 && !Sub02) ? neon_load_tw16(tbl_base, tw02) : NeonTw16Tbl{};
    const NeonTw16Tbl t01 = neon_load_tw16(tbl_base, tw01);
    const NeonTw16Tbl t23 = neon_load_tw16(tbl_base, tw23);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        // Staged load: (a, b) first.
        uint8x16_t a0 = vld1q_u8(a0p + i);
        uint8x16_t a1 = vld1q_u8(a1p + i);
        uint8x16_t b0 = veorq_u8(vld1q_u8(b0p + i), a0);
        uint8x16_t b1 = veorq_u8(vld1q_u8(b1p + i), a1);
        neon_gf16_mac_hoisted(a0, a1, b0, b1, t01, mask_0f);
        NEON_SCHED_BARRIER();

        // Load (c, d) and run lo-stage inv pair 2.
        uint8x16_t c0 = vld1q_u8(c0p + i);
        uint8x16_t c1 = vld1q_u8(c1p + i);
        uint8x16_t d0 = veorq_u8(vld1q_u8(d0p + i), c0);
        uint8x16_t d1 = veorq_u8(vld1q_u8(d1p + i), c1);
        neon_gf16_mac_hoisted(c0, c1, d0, d1, t23, mask_0f);
        NEON_SCHED_BARRIER();

        // Hi-stage inv pair 1 (a, c) -> store immediately to free 4 data Q regs!
        c0 = veorq_u8(c0, a0);
        c1 = veorq_u8(c1, a1);
        if constexpr (!Zero02) {
            if constexpr (Sub02) {
                a0 = neon_gf_mul_xor_vec(a0, c0, t02_sub, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, c1, t02_sub, mask_0f);
            } else {
                neon_gf16_mac_hoisted(a0, a1, c0, c1, t02, mask_0f);
            }
        }
        vst1q_u8(a0p + i, a0);
        vst1q_u8(a1p + i, a1);
        vst1q_u8(c0p + i, c0);
        vst1q_u8(c1p + i, c1);
        NEON_SCHED_BARRIER();

        // Hi-stage inv pair 2 (b, d) -> store.
        d0 = veorq_u8(d0, b0);
        d1 = veorq_u8(d1, b1);
        if constexpr (!Zero02) {
            if constexpr (Sub02) {
                b0 = neon_gf_mul_xor_vec(b0, d0, t02_sub, mask_0f);
                b1 = neon_gf_mul_xor_vec(b1, d1, t02_sub, mask_0f);
            } else {
                neon_gf16_mac_hoisted(b0, b1, d0, d1, t02, mask_0f);
            }
        }
        vst1q_u8(b0p + i, b0);
        vst1q_u8(b1p + i, b1);
        vst1q_u8(d0p + i, d0);
        vst1q_u8(d1p + i, d1);
    }
    for (; i < nbytes; ++i) {
        uint16_t a = local_gf16_pack(a0p[i], a1p[i]);
        uint16_t b = local_gf16_pack(b0p[i], b1p[i]);
        uint16_t c = local_gf16_pack(c0p[i], c1p[i]);
        uint16_t d = local_gf16_pack(d0p[i], d1p[i]);
        b = static_cast<uint16_t>(b ^ a);
        a = static_cast<uint16_t>(a ^ gf16_mul_lut(b, raw_tw01));
        d = static_cast<uint16_t>(d ^ c);
        c = static_cast<uint16_t>(c ^ gf16_mul_lut(d, raw_tw23));
        c = static_cast<uint16_t>(c ^ a);
        d = static_cast<uint16_t>(d ^ b);
        if constexpr (!Zero02) {
            a = static_cast<uint16_t>(a ^ gf16_mul_lut(c, raw_tw02));
            b = static_cast<uint16_t>(b ^ gf16_mul_lut(d, raw_tw02));
        }
        a0p[i] = local_gf16_lo(a); a1p[i] = local_gf16_hi(a);
        b0p[i] = local_gf16_lo(b); b1p[i] = local_gf16_hi(b);
        c0p[i] = local_gf16_lo(c); c1p[i] = local_gf16_hi(c);
        d0p[i] = local_gf16_lo(d); d1p[i] = local_gf16_hi(d);
    }
}

// --- Zero-Copy Out-of-Place Forward Top-Stage Butterflies & Paired Quarter Reductions ---

CHEETAH_NOINLINE void neon_gf8_r4_fwd_oop(uint8_t* dst,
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
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl t02 = neon_load_tbl(tbl_base, tw02);
    const NeonTbl t01 = neon_load_tbl(tbl_base, tw01);
    const NeonTbl t23 = neon_load_tbl(tbl_base, tw23);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        uint8x16_t a0 = vld1q_u8(s0 + i);
        uint8x16_t a1 = vld1q_u8(s0 + i + 16u);
        uint8x16_t b0 = vld1q_u8(s1 + i);
        uint8x16_t b1 = vld1q_u8(s1 + i + 16u);
        uint8x16_t c0 = vld1q_u8(s2 + i);
        uint8x16_t c1 = vld1q_u8(s2 + i + 16u);
        uint8x16_t d0v = vld1q_u8(s3 + i);
        uint8x16_t d1v = vld1q_u8(s3 + i + 16u);
        a0 = neon_gf_mul_xor_vec(a0, c0, t02, mask_0f);
        a1 = neon_gf_mul_xor_vec(a1, c1, t02, mask_0f);
        b0 = neon_gf_mul_xor_vec(b0, d0v, t02, mask_0f);
        b1 = neon_gf_mul_xor_vec(b1, d1v, t02, mask_0f);
        c0 = veorq_u8(c0, a0);
        c1 = veorq_u8(c1, a1);
        d0v = veorq_u8(d0v, b0);
        d1v = veorq_u8(d1v, b1);
        a0 = neon_gf_mul_xor_vec(a0, b0, t01, mask_0f);
        a1 = neon_gf_mul_xor_vec(a1, b1, t01, mask_0f);
        b0 = veorq_u8(b0, a0);
        b1 = veorq_u8(b1, a1);
        c0 = neon_gf_mul_xor_vec(c0, d0v, t23, mask_0f);
        c1 = neon_gf_mul_xor_vec(c1, d1v, t23, mask_0f);
        d0v = veorq_u8(d0v, c0);
        d1v = veorq_u8(d1v, c1);
        vst1q_u8(d0 + i, a0);
        vst1q_u8(d0 + i + 16u, a1);
        vst1q_u8(d1 + i, b0);
        vst1q_u8(d1 + i + 16u, b1);
        vst1q_u8(d2 + i, c0);
        vst1q_u8(d2 + i + 16u, c1);
        vst1q_u8(d3 + i, d0v);
        vst1q_u8(d3 + i + 16u, d1v);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        uint8x16_t a = vld1q_u8(s0 + i);
        uint8x16_t b = vld1q_u8(s1 + i);
        uint8x16_t c = vld1q_u8(s2 + i);
        uint8x16_t dv = vld1q_u8(s3 + i);
        a = neon_gf_mul_xor_vec(a, c, t02, mask_0f);
        b = neon_gf_mul_xor_vec(b, dv, t02, mask_0f);
        c = veorq_u8(c, a);
        dv = veorq_u8(dv, b);
        a = neon_gf_mul_xor_vec(a, b, t01, mask_0f);
        b = veorq_u8(b, a);
        c = neon_gf_mul_xor_vec(c, dv, t23, mask_0f);
        dv = veorq_u8(dv, c);
        vst1q_u8(d0 + i, a);
        vst1q_u8(d1 + i, b);
        vst1q_u8(d2 + i, c);
        vst1q_u8(d3 + i, dv);
    }
    for (; i < nbytes; ++i) {
        uint8_t a = s0[i], b = s1[i], c = s2[i], dv = s3[i];
        if (tw02 != 0u) {
            a = static_cast<uint8_t>(a ^ gf8_mul_lut(tw02, c));
            b = static_cast<uint8_t>(b ^ gf8_mul_lut(tw02, dv));
        }
        c = static_cast<uint8_t>(c ^ a);
        dv = static_cast<uint8_t>(dv ^ b);
        if (tw01 != 0u) a = static_cast<uint8_t>(a ^ gf8_mul_lut(tw01, b));
        b = static_cast<uint8_t>(b ^ a);
        if (tw23 != 0u) c = static_cast<uint8_t>(c ^ gf8_mul_lut(tw23, dv));
        dv = static_cast<uint8_t>(dv ^ c);
        d0[i] = a;
        d1[i] = b;
        d2[i] = c;
        d3[i] = dv;
    }
}

template <bool ZeroLeading>
CHEETAH_NOINLINE void neon_gf8_r8_fwd_oop_t(uint8_t* dst_base,
                                            size_t dst_step,
                                            const uint8_t* src_base,
                                            size_t src_step,
                                            const uint8_t tw7[8],
                                            size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    [[maybe_unused]] const NeonTbl t0 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[0]);
    [[maybe_unused]] const NeonTbl t1 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[1]);
    const NeonTbl t2 = neon_load_tbl(tbl_base, tw7[2]);
    [[maybe_unused]] const NeonTbl t3 =
        ZeroLeading ? NeonTbl{} : neon_load_tbl(tbl_base, tw7[3]);
    const NeonTbl t4 = neon_load_tbl(tbl_base, tw7[4]);
    const NeonTbl t5 = neon_load_tbl(tbl_base, tw7[5]);
    const NeonTbl t6 = neon_load_tbl(tbl_base, tw7[6]);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* s = src_base + i;
        uint8x16_t v0 = vld1q_u8(s); s += src_step;
        uint8x16_t v1 = vld1q_u8(s); s += src_step;
        uint8x16_t v2 = vld1q_u8(s); s += src_step;
        uint8x16_t v3 = vld1q_u8(s); s += src_step;
        uint8x16_t v4 = vld1q_u8(s); s += src_step;
        uint8x16_t v5 = vld1q_u8(s); s += src_step;
        uint8x16_t v6 = vld1q_u8(s); s += src_step;
        uint8x16_t v7 = vld1q_u8(s);

        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v4, t0, mask_0f);
            NEON_PIN_VEC(v0);
            v1 = neon_gf_mul_xor_vec(v1, v5, t0, mask_0f);
            NEON_PIN_VEC(v1);
            v2 = neon_gf_mul_xor_vec(v2, v6, t0, mask_0f);
            NEON_PIN_VEC(v2);
            v3 = neon_gf_mul_xor_vec(v3, v7, t0, mask_0f);
            NEON_PIN_VEC(v3);
        }
        v4 = veorq_u8(v4, v0);
        v5 = veorq_u8(v5, v1);
        v6 = veorq_u8(v6, v2);
        v7 = veorq_u8(v7, v3);
        NEON_SCHED_BARRIER();

        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v2, t1, mask_0f);
            v1 = neon_gf_mul_xor_vec(v1, v3, t1, mask_0f);
        }
        v2 = veorq_u8(v2, v0);
        v3 = veorq_u8(v3, v1);
        NEON_PIN_VEC(v2);
        NEON_PIN_VEC(v3);
        NEON_SCHED_BARRIER();
        v4 = neon_gf_mul_xor_vec(v4, v6, t2, mask_0f);
        NEON_PIN_VEC(v4);
        v5 = neon_gf_mul_xor_vec(v5, v7, t2, mask_0f);
        NEON_PIN_VEC(v5);
        v6 = veorq_u8(v6, v4);
        v7 = veorq_u8(v7, v5);
        NEON_SCHED_BARRIER();

        uint8_t* d = dst_base + i;
        if constexpr (!ZeroLeading) {
            v0 = neon_gf_mul_xor_vec(v0, v1, t3, mask_0f);
        }
        v1 = veorq_u8(v1, v0);
        vst1q_u8(d, v0); d += dst_step;
        vst1q_u8(d, v1); d += dst_step;
        NEON_SCHED_BARRIER();

        v2 = neon_gf_mul_xor_vec(v2, v3, t4, mask_0f);
        v3 = veorq_u8(v3, v2);
        vst1q_u8(d, v2); d += dst_step;
        vst1q_u8(d, v3); d += dst_step;
        NEON_SCHED_BARRIER();

        v4 = neon_gf_mul_xor_vec(v4, v5, t5, mask_0f);
        v5 = veorq_u8(v5, v4);
        vst1q_u8(d, v4); d += dst_step;
        vst1q_u8(d, v5); d += dst_step;
        NEON_SCHED_BARRIER();

        v6 = neon_gf_mul_xor_vec(v6, v7, t6, mask_0f);
        v7 = veorq_u8(v7, v6);
        vst1q_u8(d, v6); d += dst_step;
        vst1q_u8(d, v7);
    }
    if (i < nbytes) {
        uint8_t* dp[8];
        const uint8_t* sp[8];
        for (uint32_t k = 0u; k < 8u; ++k) {
            dp[k] = dst_base + static_cast<size_t>(k) * dst_step;
            sp[k] = src_base + static_cast<size_t>(k) * src_step;
        }
        for (; i < nbytes; ++i) {
            uint8_t v0 = sp[0][i], v1 = sp[1][i], v2 = sp[2][i], v3 = sp[3][i];
            uint8_t v4 = sp[4][i], v5 = sp[5][i], v6 = sp[6][i], v7 = sp[7][i];
            if constexpr (!ZeroLeading) {
                v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[0], v4));
                v1 = static_cast<uint8_t>(v1 ^ gf8_mul_lut(tw7[0], v5));
                v2 = static_cast<uint8_t>(v2 ^ gf8_mul_lut(tw7[0], v6));
                v3 = static_cast<uint8_t>(v3 ^ gf8_mul_lut(tw7[0], v7));
            }
            v4 = static_cast<uint8_t>(v4 ^ v0);
            v5 = static_cast<uint8_t>(v5 ^ v1);
            v6 = static_cast<uint8_t>(v6 ^ v2);
            v7 = static_cast<uint8_t>(v7 ^ v3);
            if constexpr (!ZeroLeading) {
                v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[1], v2));
                v1 = static_cast<uint8_t>(v1 ^ gf8_mul_lut(tw7[1], v3));
            }
            v2 = static_cast<uint8_t>(v2 ^ v0);
            v3 = static_cast<uint8_t>(v3 ^ v1);
            v4 = static_cast<uint8_t>(v4 ^ gf8_mul_lut(tw7[2], v6));
            v5 = static_cast<uint8_t>(v5 ^ gf8_mul_lut(tw7[2], v7));
            v6 = static_cast<uint8_t>(v6 ^ v4);
            v7 = static_cast<uint8_t>(v7 ^ v5);
            if constexpr (!ZeroLeading) {
                v0 = static_cast<uint8_t>(v0 ^ gf8_mul_lut(tw7[3], v1));
            }
            v1 = static_cast<uint8_t>(v1 ^ v0);
            v2 = static_cast<uint8_t>(v2 ^ gf8_mul_lut(tw7[4], v3));
            v3 = static_cast<uint8_t>(v3 ^ v2);
            v4 = static_cast<uint8_t>(v4 ^ gf8_mul_lut(tw7[5], v5));
            v5 = static_cast<uint8_t>(v5 ^ v4);
            v6 = static_cast<uint8_t>(v6 ^ gf8_mul_lut(tw7[6], v7));
            v7 = static_cast<uint8_t>(v7 ^ v6);
            dp[0][i] = v0; dp[1][i] = v1; dp[2][i] = v2; dp[3][i] = v3;
            dp[4][i] = v4; dp[5][i] = v5; dp[6][i] = v6; dp[7][i] = v7;
        }
    }
}

template <bool Zero02, bool Sub02>
CHEETAH_NOINLINE void neon_gf16_r4_fwd_oop_t(uint8_t* d0,
                                             uint8_t* d1,
                                             size_t dst_step,
                                             const uint8_t* s0,
                                             const uint8_t* s1,
                                             size_t src_step,
                                             const LocalTw16& tw02,
                                             const LocalTw16& tw01,
                                             const LocalTw16& tw23,
                                             uint16_t raw_tw02,
                                             uint16_t raw_tw01,
                                             uint16_t raw_tw23,
                                             size_t nbytes) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    [[maybe_unused]] const NeonTbl t02_sub =
        (!Zero02 && Sub02) ? neon_load_tbl(tbl_base, tw02.k0) : NeonTbl{};
    [[maybe_unused]] const NeonTw16Tbl t02 =
        (!Zero02 && !Sub02) ? neon_load_tw16(tbl_base, tw02) : NeonTw16Tbl{};
    const NeonTw16Tbl t01 = neon_load_tw16(tbl_base, tw01);
    const NeonTw16Tbl t23 = neon_load_tw16(tbl_base, tw23);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; nbytes - i >= 16u; i += 16u) {
        const uint8_t* sq0 = s0 + i;
        const uint8_t* sq1 = s1 + i;
        uint8x16_t a0 = vld1q_u8(sq0);
        uint8x16_t a1 = vld1q_u8(sq1);
        uint8x16_t c0 = vld1q_u8(sq0 + 2u * src_step);
        uint8x16_t c1 = vld1q_u8(sq1 + 2u * src_step);
        if constexpr (!Zero02) {
            if constexpr (Sub02) {
                a0 = neon_gf_mul_xor_vec(a0, c0, t02_sub, mask_0f);
                a1 = neon_gf_mul_xor_vec(a1, c1, t02_sub, mask_0f);
            } else {
                neon_gf16_mac_hoisted(a0, a1, c0, c1, t02, mask_0f);
            }
        }
        c0 = veorq_u8(c0, a0);
        c1 = veorq_u8(c1, a1);
        NEON_SCHED_BARRIER();

        uint8x16_t b0 = vld1q_u8(sq0 + src_step);
        uint8x16_t b1 = vld1q_u8(sq1 + src_step);
        uint8x16_t d0v = vld1q_u8(sq0 + 3u * src_step);
        uint8x16_t d1v = vld1q_u8(sq1 + 3u * src_step);
        if constexpr (!Zero02) {
            if constexpr (Sub02) {
                b0 = neon_gf_mul_xor_vec(b0, d0v, t02_sub, mask_0f);
                b1 = neon_gf_mul_xor_vec(b1, d1v, t02_sub, mask_0f);
            } else {
                neon_gf16_mac_hoisted(b0, b1, d0v, d1v, t02, mask_0f);
            }
        }
        d0v = veorq_u8(d0v, b0);
        d1v = veorq_u8(d1v, b1);
        NEON_SCHED_BARRIER();

        uint8_t* dq0 = d0 + i;
        uint8_t* dq1 = d1 + i;
        neon_gf16_mac_hoisted(a0, a1, b0, b1, t01, mask_0f);
        b0 = veorq_u8(b0, a0);
        b1 = veorq_u8(b1, a1);
        vst1q_u8(dq0, a0);
        vst1q_u8(dq1, a1);
        vst1q_u8(dq0 + dst_step, b0);
        vst1q_u8(dq1 + dst_step, b1);
        NEON_SCHED_BARRIER();

        neon_gf16_mac_hoisted(c0, c1, d0v, d1v, t23, mask_0f);
        d0v = veorq_u8(d0v, c0);
        d1v = veorq_u8(d1v, c1);
        vst1q_u8(dq0 + 2u * dst_step, c0);
        vst1q_u8(dq1 + 2u * dst_step, c1);
        vst1q_u8(dq0 + 3u * dst_step, d0v);
        vst1q_u8(dq1 + 3u * dst_step, d1v);
    }
    if (i < nbytes) {
        uint8_t* dp0[4] = {d0, d0 + dst_step, d0 + 2u * dst_step, d0 + 3u * dst_step};
        uint8_t* dp1[4] = {d1, d1 + dst_step, d1 + 2u * dst_step, d1 + 3u * dst_step};
        const uint8_t* sp0[4] = {s0, s0 + src_step, s0 + 2u * src_step, s0 + 3u * src_step};
        const uint8_t* sp1[4] = {s1, s1 + src_step, s1 + 2u * src_step, s1 + 3u * src_step};
        for (; i < nbytes; ++i) {
            uint16_t a = local_gf16_pack(sp0[0][i], sp1[0][i]);
            uint16_t b = local_gf16_pack(sp0[1][i], sp1[1][i]);
            uint16_t c = local_gf16_pack(sp0[2][i], sp1[2][i]);
            uint16_t d = local_gf16_pack(sp0[3][i], sp1[3][i]);
            if constexpr (!Zero02) {
                a = static_cast<uint16_t>(a ^ gf16_mul_lut(c, raw_tw02));
                b = static_cast<uint16_t>(b ^ gf16_mul_lut(d, raw_tw02));
            }
            c = static_cast<uint16_t>(c ^ a);
            d = static_cast<uint16_t>(d ^ b);
            a = static_cast<uint16_t>(a ^ gf16_mul_lut(b, raw_tw01));
            b = static_cast<uint16_t>(b ^ a);
            c = static_cast<uint16_t>(c ^ gf16_mul_lut(d, raw_tw23));
            d = static_cast<uint16_t>(d ^ c);
            dp0[0][i] = local_gf16_lo(a); dp1[0][i] = local_gf16_hi(a);
            dp0[1][i] = local_gf16_lo(b); dp1[1][i] = local_gf16_hi(b);
            dp0[2][i] = local_gf16_lo(c); dp1[2][i] = local_gf16_hi(c);
            dp0[3][i] = local_gf16_lo(d); dp1[3][i] = local_gf16_hi(d);
        }
    }
}

CHEETAH_NOINLINE void neon_gf8_r4_quarter_oop_group(uint8_t* dst_base,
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
    const NeonTbl t0 = neon_load_tbl(tbl_base, w0);
    const NeonTbl t1 = neon_load_tbl(tbl_base, w1);
    const NeonTbl t01 = neon_load_tbl(tbl_base, w01);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const size_t q_step = static_cast<size_t>(quarter) * src_stride;
    for (uint32_t j = 0u; j < quarter; ++j) {
        uint8_t* dp = dst_base + static_cast<size_t>(j) * dst_stride;
        const uint8_t* a = src_base + static_cast<size_t>(j) * src_stride;
        const uint8_t* b = a + q_step;
        const uint8_t* c = b + q_step;
        const uint8_t* d = c + q_step;
        size_t i = 0u;
        for (; nbytes - i >= 16u; i += 16u) {
            uint8x16_t acc = vld1q_u8(a + i);
            if (w0 == 1u) acc = veorq_u8(acc, vld1q_u8(b + i));
            else if (w0 != 0u) acc = neon_gf_mul_xor_vec(acc, vld1q_u8(b + i), t0, mask_0f);
            if (w1 == 1u) acc = veorq_u8(acc, vld1q_u8(c + i));
            else if (w1 != 0u) acc = neon_gf_mul_xor_vec(acc, vld1q_u8(c + i), t1, mask_0f);
            if (w01 == 1u) acc = veorq_u8(acc, vld1q_u8(d + i));
            else if (w01 != 0u) acc = neon_gf_mul_xor_vec(acc, vld1q_u8(d + i), t01, mask_0f);
            vst1q_u8(dp + i, acc);
        }
        for (; i < nbytes; ++i) {
            uint8_t v = a[i];
            if (w0 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w0, b[i]));
            if (w1 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w1, c[i]));
            if (w01 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w01, d[i]));
            dp[i] = v;
        }
    }
}

CHEETAH_NOINLINE void neon_gf16_r4_quarter_oop_group(uint8_t* dst_p0,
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
        neon_gf8_r4_quarter_oop_group(dst_p0, dst_stride, src_p0, src_stride, quarter, w1_8, w0_8,
                                      nbytes);
        neon_gf8_r4_quarter_oop_group(dst_p1, dst_stride, src_p1, src_stride, quarter, w1_8, w0_8,
                                      nbytes);
        return;
    }
    const uint16_t w01 = gf16_mul_lut(w0, w1);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTw16Tbl t0 = neon_load_tw16(tbl_base, make_local_tw16(w0));
    const NeonTw16Tbl t1 = neon_load_tw16(tbl_base, make_local_tw16(w1));
    const NeonTw16Tbl t01 = neon_load_tw16(tbl_base, make_local_tw16(w01));
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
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
            uint8x16_t a0 = vld1q_u8(a0p + i);
            uint8x16_t a1 = vld1q_u8(a1p + i);
            if (w0 != 0u) neon_gf16_mac_hoisted(a0, a1, vld1q_u8(b0p + i), vld1q_u8(b1p + i), t0, mask_0f);
            if (w1 != 0u) neon_gf16_mac_hoisted(a0, a1, vld1q_u8(c0p + i), vld1q_u8(c1p + i), t1, mask_0f);
            if (w01 != 0u) neon_gf16_mac_hoisted(a0, a1, vld1q_u8(d0s + i), vld1q_u8(d1s + i), t01, mask_0f);
            vst1q_u8(d0p + i, a0);
            vst1q_u8(d1p + i, a1);
        }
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
// 4. L2-Tiled Pre-Packed PMULL.P8 + Deferred 0x11D Cauchy Matmul (GF8/16/32)
// ============================================================================

inline constexpr uint32_t kMatmulSrcBatch = 32u;

// Low-register-pressure sequential unreduced PMULL.P8 GF(2^16) Karatsuba MAC (2 scratch Q regs).
CHEETAH_FORCE_INLINE void neon_pmull_k16_acc_lowreg(uint8x16_t& c0_lo,
                                                    uint8x16_t& c0_hi,
                                                    uint8x16_t& c1_lo,
                                                    uint8x16_t& c1_hi,
                                                    poly8x16_t pa0,
                                                    poly8x16_t pa1,
                                                    poly8x16_t pa01,
                                                    uint8_t k0,
                                                    uint8_t k1,
                                                    uint8_t k2) noexcept {
#if !defined(_MSC_VER)
    asm volatile("" : "+r"(k0), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk0 = neon_dup_p8(k0);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
        c0_lo = veorq_u8(c0_lo, q_lo);
        c1_lo = veorq_u8(c1_lo, q_lo);
        NEON_PIN_VEC(c0_lo);
        NEON_PIN_VEC(c1_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
        c0_hi = veorq_u8(c0_hi, q_hi);
        c1_hi = veorq_u8(c1_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c0_lo), "+w"(c0_hi), "+w"(c1_lo), "+w"(c1_hi), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk1 = neon_dup_p8(k1);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
        c0_lo = veorq_u8(c0_lo, q_lo);
        NEON_PIN_VEC(c0_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
        c0_hi = veorq_u8(c0_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c0_lo), "+w"(c0_hi), "+r"(k2));
#endif
    {
        const poly8x16_t vk2 = neon_dup_p8(k2);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa01), vget_low_p8(vk2)));
        c1_lo = veorq_u8(c1_lo, q_lo);
        NEON_PIN_VEC(c1_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa01, vk2));
        c1_hi = veorq_u8(c1_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c0_lo), "+w"(c0_hi), "+w"(c1_lo), "+w"(c1_hi));
#endif
}

// Dual-target unreduced PMULL.P8 GF(2^16) Karatsuba MAC: adds (pa0, pa1) * m0 into BOTH
// (c0, c1) AND (c2, c3) with only 2 scratch Q regs (eliminates 4 P0 temp Q regs in GF32 matmul!).
CHEETAH_FORCE_INLINE void neon_pmull_k16_acc_dual(uint8x16_t& c0_lo,
                                                  uint8x16_t& c0_hi,
                                                  uint8x16_t& c1_lo,
                                                  uint8x16_t& c1_hi,
                                                  uint8x16_t& c2_lo,
                                                  uint8x16_t& c2_hi,
                                                  uint8x16_t& c3_lo,
                                                  uint8x16_t& c3_hi,
                                                  poly8x16_t pa0,
                                                  poly8x16_t pa1,
                                                  poly8x16_t pa01,
                                                  uint8_t k0,
                                                  uint8_t k1,
                                                  uint8_t k2) noexcept {
#if !defined(_MSC_VER)
    asm volatile("" : "+r"(k0), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk0 = neon_dup_p8(k0);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
        c0_lo = veorq_u8(c0_lo, q_lo);
        c1_lo = veorq_u8(c1_lo, q_lo);
        c2_lo = veorq_u8(c2_lo, q_lo);
        c3_lo = veorq_u8(c3_lo, q_lo);
        NEON_PIN_VEC(c0_lo);
        NEON_PIN_VEC(c2_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
        c0_hi = veorq_u8(c0_hi, q_hi);
        c1_hi = veorq_u8(c1_hi, q_hi);
        c2_hi = veorq_u8(c2_hi, q_hi);
        c3_hi = veorq_u8(c3_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile(""
                 : "+w"(c0_lo), "+w"(c0_hi), "+w"(c1_lo), "+w"(c1_hi), "+w"(c2_lo), "+w"(c2_hi),
                   "+w"(c3_lo), "+w"(c3_hi), "+r"(k1), "+r"(k2));
#endif
    {
        const poly8x16_t vk1 = neon_dup_p8(k1);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
        c0_lo = veorq_u8(c0_lo, q_lo);
        c2_lo = veorq_u8(c2_lo, q_lo);
        NEON_PIN_VEC(c0_lo);
        NEON_PIN_VEC(c2_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
        c0_hi = veorq_u8(c0_hi, q_hi);
        c2_hi = veorq_u8(c2_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c0_lo), "+w"(c0_hi), "+w"(c2_lo), "+w"(c2_hi), "+r"(k2));
#endif
    {
        const poly8x16_t vk2 = neon_dup_p8(k2);
        const uint8x16_t q_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa01), vget_low_p8(vk2)));
        c1_lo = veorq_u8(c1_lo, q_lo);
        c3_lo = veorq_u8(c3_lo, q_lo);
        NEON_PIN_VEC(c1_lo);
        NEON_PIN_VEC(c3_lo);
        const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa01, vk2));
        c1_hi = veorq_u8(c1_hi, q_hi);
        c3_hi = veorq_u8(c3_hi, q_hi);
    }
#if !defined(_MSC_VER)
    asm volatile("" : "+w"(c1_lo), "+w"(c1_hi), "+w"(c3_lo), "+w"(c3_hi));
#endif
}

template <int Rows>
struct Mat8Col {
    uint8_t col;
    uint8_t c[Rows];
};

template <int Rows>
CHEETAH_NOINLINE void neon_matmul_gf8_panel(uint8_t* const* d,
                                            const uint8_t* const* sp_b,
                                            const Mat8Col<Rows>* cols,
                                            uint32_t num_active,
                                            size_t offset,
                                            size_t len,
                                            bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const uint8x16_t zero = vdupq_n_u8(0u);
    const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t pos = 0u;
    if constexpr (Rows <= 2) {
        for (; len - pos >= 32u; pos += 32u) {
            const size_t cur = offset + pos;
            uint8x16_t a0_lo[Rows], a0_hi[Rows];
            uint8x16_t a1_lo[Rows], a1_hi[Rows];
            NEON_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
                a0_lo[r] = zero;
                a0_hi[r] = zero;
                a1_lo[r] = zero;
                a1_hi[r] = zero;
            }
            for (uint32_t ci = 0u; ci < num_active; ++ci) {
                const Mat8Col<Rows>& mc = cols[ci];
                const uint8_t* sp = sp_b[mc.col] + cur;
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp));
                const poly8x16_t px1 = vreinterpretq_p8_u8(vld1q_u8(sp + 16u));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    const poly8x16_t vc = neon_dup_p8(mc.c[r]);
                    neon_pmull_p8_acc(a0_lo[r], a0_hi[r], px0, vc);
                    neon_pmull_p8_acc(a1_lo[r], a1_hi[r], px1, vc);
                }
            }
            NEON_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
                uint8x16_t res0 = neon_reduce_pmull_p8(a0_lo[r], a0_hi[r], red_lo, red_hi, mask_0f);
                uint8x16_t res1 = neon_reduce_pmull_p8(a1_lo[r], a1_hi[r], red_lo, red_hi, mask_0f);
                if (accumulate) {
                    res0 = veorq_u8(res0, vld1q_u8(d[r] + cur));
                    res1 = veorq_u8(res1, vld1q_u8(d[r] + cur + 16u));
                }
                vst1q_u8(d[r] + cur, res0);
                vst1q_u8(d[r] + cur + 16u, res1);
            }
        }
    }
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        uint8x16_t acc_lo[Rows], acc_hi[Rows];
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            acc_lo[r] = zero;
            acc_hi[r] = zero;
        }
        if constexpr (Rows <= 4) {
            uint32_t ci = 0u;
            for (; ci + 2u <= num_active; ci += 2u) {
                const Mat8Col<Rows>& m0 = cols[ci];
                const Mat8Col<Rows>& m1 = cols[ci + 1u];
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m0.col] + cur));
                const poly8x16_t px1 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m1.col] + cur));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    neon_pmull_p8_acc2(acc_lo[r], acc_hi[r], px0, neon_dup_p8(m0.c[r]), px1,
                                       neon_dup_p8(m1.c[r]));
                }
            }
            if (ci < num_active) {
                const Mat8Col<Rows>& m0 = cols[ci];
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m0.col] + cur));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    neon_pmull_p8_acc(acc_lo[r], acc_hi[r], px0, neon_dup_p8(m0.c[r]));
                }
            }
        } else {
            for (uint32_t ci = 0u; ci < num_active; ++ci) {
                const Mat8Col<Rows>& m0 = cols[ci];
                const poly8x16_t px0 = vreinterpretq_p8_u8(vld1q_u8(sp_b[m0.col] + cur));
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    neon_pmull_p8_acc(acc_lo[r], acc_hi[r], px0, neon_dup_p8(m0.c[r]));
                }
            }
        }
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            uint8x16_t res = neon_reduce_pmull_p8(acc_lo[r], acc_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) {
                res = veorq_u8(res, vld1q_u8(d[r] + cur));
            }
            vst1q_u8(d[r] + cur, res);
        }
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint8_t acc[Rows];
        for (int r = 0; r < Rows; ++r) acc[r] = accumulate ? d[r][cur] : uint8_t{0u};
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const Mat8Col<Rows>& mc = cols[ci];
            const uint8_t x = sp_b[mc.col][cur];
            const uint8_t lo_n = static_cast<uint8_t>(x & 0x0Fu);
            const uint8_t hi_n = static_cast<uint8_t>(x >> 4u);
            for (int r = 0; r < Rows; ++r) {
                const NibblePair& e = tbl_base[mc.c[r]];
                acc[r] = static_cast<uint8_t>(acc[r] ^ e.lo[lo_n] ^ e.hi[hi_n]);
            }
        }
        for (int r = 0; r < Rows; ++r) d[r][cur] = acc[r];
    }
}

template <int Rows>
inline void neon_matmul_gf8_run_panel(uint8_t* d[Rows],
                                      const uint8_t* const* sp_b,
                                      const uint8_t* mat,
                                      size_t mat_stride,
                                      uint32_t ccnt,
                                      size_t sb,
                                      size_t len,
                                      bool accumulate) noexcept {
    Mat8Col<Rows> cols[kMatmulSrcBatch];
    uint32_t num_active = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t j = 0u; j < ccnt; ++j) {
        uint8_t any = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (int r = 0; r < Rows; ++r) {
            any = static_cast<uint8_t>(any | mat[static_cast<size_t>(r) * mat_stride + j]);
        }
        if (any != 0u) {
            Mat8Col<Rows>& mc = cols[num_active++];
            mc.col = static_cast<uint8_t>(j);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (int r = 0; r < Rows; ++r) {
                mc.c[r] = mat[static_cast<size_t>(r) * mat_stride + j];
            }
        }
    }
    if (num_active == 0u) {
        if (!accumulate) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
            for (int r = 0; r < Rows; ++r) {
                uint8_t* dr = d[r] + sb;
                NEON_PIN_PTR(dr);
                std::memset(dr, 0, len);
            }
        }
        return;
    }
    neon_matmul_gf8_panel<Rows>(d, sp_b, cols, num_active, sb, len, accumulate);
}

void neon_matmul_gf8(uint8_t* const* dsts,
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
    constexpr size_t kSlab = 2048u;
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kSlab, byte_end - sb);
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t ccnt = min_u32(kMatmulSrcBatch, num_src - cb);
            const bool acc = accumulate || (cb > 0u);
            const uint8_t* sp_b[kMatmulSrcBatch];
            #if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (uint32_t j = 0u; j < ccnt; ++j) { const uint8_t* p = srcs[cb + j]; NEON_PIN_PTR(p); sp_b[j] = p; }
            uint32_t r0 = 0u;
            for (; num_dst - r0 >= 8u; r0 += 8u) {
                uint8_t* d[8] = {dsts[r0],      dsts[r0 + 1u], dsts[r0 + 2u], dsts[r0 + 3u],
                                 dsts[r0 + 4u], dsts[r0 + 5u], dsts[r0 + 6u], dsts[r0 + 7u]};
                neon_matmul_gf8_run_panel<8>(d, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 4u; r0 += 4u) {
                uint8_t* d[4];
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t k = 0u; k < 4u; ++k) { uint8_t* p = dsts[r0 + k]; NEON_PIN_PTR(p); d[k] = p; }
                neon_matmul_gf8_run_panel<4>(d, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                uint8_t* d[2];
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t k = 0u; k < 2u; ++k) { uint8_t* p = dsts[r0 + k]; NEON_PIN_PTR(p); d[k] = p; }
                neon_matmul_gf8_run_panel<2>(d, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                uint8_t* d[1] = {dsts[r0]};
                neon_matmul_gf8_run_panel<1>(d, sp_b,
                                             mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                                             num_src, ccnt, sb, len, acc);
            }
            cb += ccnt;
        }
        sb += len;
    }
}

template <int Rows>
struct Mat16Col {
    uint8_t col;
    uint8_t k0[Rows];
    uint8_t k1[Rows];
    uint8_t k2[Rows];
    uint16_t raw[Rows];
};

template <int Rows>
CHEETAH_NOINLINE void neon_matmul_gf16_panel(uint8_t* const* d0,
                                             uint8_t* const* d1,
                                             const uint8_t* const* sp0_b,
                                             const uint8_t* const* sp1_b,
                                             const Mat16Col<Rows>* cols,
                                             uint32_t num_active,
                                             size_t offset,
                                             size_t len,
                                             bool accumulate) noexcept {
    if (num_active == 0u) return;
    const NibblePair* tbl_base = kNibbleTbl.entry;

    size_t pos = 0u;
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        uint8x16_t c0_lo[Rows], c0_hi[Rows];
        uint8x16_t c1_lo[Rows], c1_hi[Rows];
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            c0_lo[r] = vdupq_n_u8(0u);
            c0_hi[r] = vdupq_n_u8(0u);
            c1_lo[r] = vdupq_n_u8(0u);
            c1_hi[r] = vdupq_n_u8(0u);
        }
        // NR=5 holds 20 unreduced PMULL.P8 accs + 3 src (pa0, pa1, pa01) + 3 temps = 26/32 Q-regs
        // in the column loop: 0 Q-reg spills with Clang 20.1.8 -O3 on both armv8-a and
        // armv8.2-a+sha3 (LE). NR=6 (24 accs + 6 column-loop regs = 30) leaves almost no
        // scheduling slack; it was observed to spill with the same compiler and flags, so it
        // is not used (the reduction tables are only loaded after the column loop).
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const Mat16Col<Rows>& mc = cols[ci];
            const uint8x16_t a0 = vld1q_u8(sp0_b[mc.col] + cur);
            const uint8x16_t a1 = vld1q_u8(sp1_b[mc.col] + cur);
            const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
            const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
            const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
            NEON_UNROLL_ROWS
            for (int r = 0; r < Rows; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3) && (!defined(_MSC_VER) || defined(__clang__))
                {
                    const poly8x16_t vk0 = neon_dup_p8(mc.k0[r]);
                    const uint8x16_t q0_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
                    const uint8x16_t q0_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
                    const poly8x16_t vk1 = neon_dup_p8(mc.k1[r]);
                    const uint8x16_t q1_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
                    const uint8x16_t q1_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
                    c0_lo[r] = veor3q_u8(c0_lo[r], q0_lo, q1_lo);
                    c0_hi[r] = veor3q_u8(c0_hi[r], q0_hi, q1_hi);
                    const poly8x16_t vk2 = neon_dup_p8(mc.k2[r]);
                    const uint8x16_t q2_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa01), vget_low_p8(vk2)));
                    const uint8x16_t q2_hi = vreinterpretq_u8_p16(vmull_high_p8(pa01, vk2));
                    c1_lo[r] = veor3q_u8(c1_lo[r], q0_lo, q2_lo);
                    c1_hi[r] = veor3q_u8(c1_hi[r], q0_hi, q2_hi);
                }
#else
                {
                    const poly8x16_t vk0 = neon_dup_p8(mc.k0[r]);
                    const uint8x16_t q_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa0), vget_low_p8(vk0)));
                    const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa0, vk0));
                    c0_lo[r] = veorq_u8(c0_lo[r], q_lo);
                    c0_hi[r] = veorq_u8(c0_hi[r], q_hi);
                    c1_lo[r] = veorq_u8(c1_lo[r], q_lo);
                    c1_hi[r] = veorq_u8(c1_hi[r], q_hi);
                }
                {
                    const poly8x16_t vk1 = neon_dup_p8(mc.k1[r]);
                    const uint8x16_t q_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa1), vget_low_p8(vk1)));
                    const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa1, vk1));
                    c0_lo[r] = veorq_u8(c0_lo[r], q_lo);
                    c0_hi[r] = veorq_u8(c0_hi[r], q_hi);
                }
                {
                    const poly8x16_t vk2 = neon_dup_p8(mc.k2[r]);
                    const uint8x16_t q_lo =
                        vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa01), vget_low_p8(vk2)));
                    const uint8x16_t q_hi = vreinterpretq_u8_p16(vmull_high_p8(pa01, vk2));
                    c1_lo[r] = veorq_u8(c1_lo[r], q_lo);
                    c1_hi[r] = veorq_u8(c1_hi[r], q_hi);
                }
#endif
                NEON_PIN_VEC(c0_lo[r]);
                NEON_PIN_VEC(c0_hi[r]);
                NEON_PIN_VEC(c1_lo[r]);
                NEON_PIN_VEC(c1_hi[r]);
                NEON_SCHED_BARRIER();
            }
        }
        NEON_SCHED_BARRIER();
        const NibblePair* red_p = &tbl_base[0x1Du];
        NEON_PIN_PTR(red_p);
        const uint8x16_t red_lo = vld1q_u8(red_p->lo);
        const uint8x16_t red_hi = vld1q_u8(red_p->hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
#if defined(__GNUC__) && !defined(__clang__)
            NEON_PIN_VEC(c0_lo[r]);
            NEON_PIN_VEC(c0_hi[r]);
#endif
            uint8x16_t res0 = neon_reduce_pmull_p8(c0_lo[r], c0_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) {
                res0 = veorq_u8(res0, vld1q_u8(d0[r] + cur));
            }
            vst1q_u8(d0[r] + cur, res0);
#if defined(__GNUC__) && !defined(__clang__)
            NEON_PIN_VEC(c1_lo[r]);
            NEON_PIN_VEC(c1_hi[r]);
#endif
            uint8x16_t res1 = neon_reduce_pmull_p8(c1_lo[r], c1_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) {
                res1 = veorq_u8(res1, vld1q_u8(d1[r] + cur));
            }
            vst1q_u8(d1[r] + cur, res1);
            NEON_SCHED_BARRIER();
        }
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint16_t acc[Rows];
        for (int r = 0; r < Rows; ++r) {
            acc[r] = accumulate ? local_gf16_pack(d0[r][cur], d1[r][cur]) : uint16_t{0u};
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const Mat16Col<Rows>& mc = cols[ci];
            const uint16_t xv = local_gf16_pack(sp0_b[mc.col][cur], sp1_b[mc.col][cur]);
            for (int r = 0; r < Rows; ++r) {
                if (mc.raw[r] != 0u) {
                    acc[r] = static_cast<uint16_t>(acc[r] ^ gf16_mul_lut(xv, mc.raw[r]));
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            d0[r][cur] = local_gf16_lo(acc[r]);
            d1[r][cur] = local_gf16_hi(acc[r]);
        }
    }
}

template <int Rows>
inline void neon_matmul_gf16_run_panel(uint8_t* d0[Rows],
                                       uint8_t* d1[Rows],
                                       const uint8_t* const* sp0_b,
                                       const uint8_t* const* sp1_b,
                                       const uint16_t* mat,
                                       size_t mat_stride,
                                       uint32_t ccnt,
                                       size_t sb,
                                       size_t len,
                                       bool accumulate) noexcept {
    Mat16Col<Rows> cols[kMatmulSrcBatch];
    uint32_t num_active = 0u;
    for (uint32_t j = 0u; j < ccnt; ++j) {
        Mat16Col<Rows> mc{};
        mc.col = static_cast<uint8_t>(j);
        uint16_t any = 0u;
        for (int r = 0; r < Rows; ++r) {
            const uint16_t c = mat[static_cast<size_t>(r) * mat_stride + j];
            mc.raw[r] = c;
            const uint8_t w0 = local_gf16_lo(c);
            const uint8_t w1 = local_gf16_hi(c);
            mc.k0[r] = w0;
            mc.k1[r] = kNibbleTbl.alpha_mul[w1];
            mc.k2[r] = static_cast<uint8_t>(w0 ^ w1);
            any = static_cast<uint16_t>(any | c);
        }
        if (any != 0u) {
            cols[num_active++] = mc;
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
    neon_matmul_gf16_panel<Rows>(d0, d1, sp0_b, sp1_b, cols, num_active, sb, len, accumulate);
}

void neon_matmul_gf16(PlaneRows dsts,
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
    constexpr size_t kSlab = 1024u;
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
            // NR=5 (26/32 Q-regs, 28/32 in epilogue -> 0 Q-reg spills on both armv8-a & +sha3;
            // skip NR=5 when exactly 8 rows remain so 8 rows runs 4+4 in 2 passes instead of 5+2+1).
            for (; num_dst - r0 >= 5u && (num_dst - r0) != 8u; r0 += 5u) {
                uint8_t* d0[5] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u),
                                  pr_mut(dsts, 0u, r0 + 2u), pr_mut(dsts, 0u, r0 + 3u),
                                  pr_mut(dsts, 0u, r0 + 4u)};
                uint8_t* d1[5] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u),
                                  pr_mut(dsts, 1u, r0 + 2u), pr_mut(dsts, 1u, r0 + 3u),
                                  pr_mut(dsts, 1u, r0 + 4u)};
                neon_matmul_gf16_run_panel<5>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 4u; r0 += 4u) {
                uint8_t* d0[4] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u),
                                  pr_mut(dsts, 0u, r0 + 2u), pr_mut(dsts, 0u, r0 + 3u)};
                uint8_t* d1[4] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u),
                                  pr_mut(dsts, 1u, r0 + 2u), pr_mut(dsts, 1u, r0 + 3u)};
                neon_matmul_gf16_run_panel<4>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                uint8_t* d0[2] = {pr_mut(dsts, 0u, r0), pr_mut(dsts, 0u, r0 + 1u)};
                uint8_t* d1[2] = {pr_mut(dsts, 1u, r0), pr_mut(dsts, 1u, r0 + 1u)};
                neon_matmul_gf16_run_panel<2>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                uint8_t* d0[1] = {pr_mut(dsts, 0u, r0)};
                uint8_t* d1[1] = {pr_mut(dsts, 1u, r0)};
                neon_matmul_gf16_run_panel<1>(
                    d0, d1, sp0_b, sp1_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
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

template <int Rows>
struct Mat32Col {
    uint8_t col;
    uint8_t kind;  // 1=all GF8, 2=all <=GF16, 3=general GF32
    LocalTw32 tw[Rows];
    uint32_t raw[Rows];
};

// Widened NR=2 (26 / 32 Q-regs) + NR=1 PMULL.P8 GF(2^32) MatMul panel (0 Q-reg spills!).
template <int Rows>
CHEETAH_NOINLINE void neon_matmul_gf32_panel(uint8_t* const* d0,
                                             uint8_t* const* d1,
                                             uint8_t* const* d2,
                                             uint8_t* const* d3,
                                             const MatmulGf32SrcBatch* sp_b,
                                             const Mat32Col<Rows>* cols,
                                             uint32_t num_active,
                                             size_t offset,
                                             size_t len,
                                             bool accumulate) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;

    size_t pos = 0u;
    for (; len - pos >= 16u; pos += 16u) {
        const size_t cur = offset + pos;
        uint8x16_t c0_lo[Rows], c0_hi[Rows];
        uint8x16_t c1_lo[Rows], c1_hi[Rows];
        uint8x16_t c2_lo[Rows], c2_hi[Rows];
        uint8x16_t c3_lo[Rows], c3_hi[Rows];
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            c0_lo[r] = vdupq_n_u8(0u); c0_hi[r] = vdupq_n_u8(0u);
            c1_lo[r] = vdupq_n_u8(0u); c1_hi[r] = vdupq_n_u8(0u);
            c2_lo[r] = vdupq_n_u8(0u); c2_hi[r] = vdupq_n_u8(0u);
            c3_lo[r] = vdupq_n_u8(0u); c3_hi[r] = vdupq_n_u8(0u);
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const Mat32Col<Rows>& mc = cols[ci];
            const uint32_t j = mc.col;
            uint8x16_t a0 = vld1q_u8(sp_b->p[0][j] + cur);
            uint8x16_t a1 = vld1q_u8(sp_b->p[1][j] + cur);
            if (mc.kind == 1u) {
                const uint8x16_t a2 = vld1q_u8(sp_b->p[2][j] + cur);
                const uint8x16_t a3 = vld1q_u8(sp_b->p[3][j] + cur);
                const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
                const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
                const poly8x16_t pa2 = vreinterpretq_p8_u8(a2);
                const poly8x16_t pa3 = vreinterpretq_p8_u8(a3);
                NEON_UNROLL_ROWS
                for (int r = 0; r < Rows; ++r) {
                    const poly8x16_t vk = neon_dup_p8(mc.tw[r].m0.k0);
                    neon_pmull_p8_acc(c0_lo[r], c0_hi[r], pa0, vk);
                    neon_pmull_p8_acc(c1_lo[r], c1_hi[r], pa1, vk);
                    neon_pmull_p8_acc(c2_lo[r], c2_hi[r], pa2, vk);
                    neon_pmull_p8_acc(c3_lo[r], c3_hi[r], pa3, vk);
                }
            } else if (mc.kind == 2u) {
                {
                    const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
                    const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
                    const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
                    NEON_UNROLL_ROWS
                    for (int r = 0; r < Rows; ++r) {
                        const LocalTw16& m0 = mc.tw[r].m0;
                        neon_pmull_k16_acc_lowreg(c0_lo[r], c0_hi[r], c1_lo[r], c1_hi[r], pa0, pa1,
                                                  pa01, m0.k0, m0.k1, m0.k2);
                    }
                }
                NEON_SCHED_BARRIER();
                {
                    const uint8x16_t a2 = vld1q_u8(sp_b->p[2][j] + cur);
                    const uint8x16_t a3 = vld1q_u8(sp_b->p[3][j] + cur);
                    const poly8x16_t pa2 = vreinterpretq_p8_u8(a2);
                    const poly8x16_t pa3 = vreinterpretq_p8_u8(a3);
                    const poly8x16_t pa23 = vreinterpretq_p8_u8(veorq_u8(a2, a3));
                    NEON_UNROLL_ROWS
                    for (int r = 0; r < Rows; ++r) {
                        const LocalTw16& m0 = mc.tw[r].m0;
                        neon_pmull_k16_acc_lowreg(c2_lo[r], c2_hi[r], c3_lo[r], c3_hi[r], pa2, pa3,
                                                  pa23, m0.k0, m0.k1, m0.k2);
                    }
                }
            } else {
                {
                    const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
                    const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
                    const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
                    NEON_UNROLL_ROWS
                    for (int r = 0; r < Rows; ++r) {
                        const LocalTw16& m0 = mc.tw[r].m0;
                        neon_pmull_k16_acc_dual(c0_lo[r], c0_hi[r], c1_lo[r], c1_hi[r], c2_lo[r],
                                                c2_hi[r], c3_lo[r], c3_hi[r], pa0, pa1, pa01,
                                                m0.k0, m0.k1, m0.k2);
                        NEON_PIN_VEC(c0_lo[r]);
                        NEON_PIN_VEC(c2_lo[r]);
                        NEON_SCHED_BARRIER();
                    }
                }
                NEON_SCHED_BARRIER();
                {
                    const uint8x16_t a2 = vld1q_u8(sp_b->p[2][j] + cur);
                    a0 = veorq_u8(a0, a2);
                    const uint8x16_t a3 = vld1q_u8(sp_b->p[3][j] + cur);
                    a1 = veorq_u8(a1, a3);
                    const poly8x16_t pa2 = vreinterpretq_p8_u8(a2);
                    const poly8x16_t pa3 = vreinterpretq_p8_u8(a3);
                    const poly8x16_t pa23 = vreinterpretq_p8_u8(veorq_u8(a2, a3));
                    NEON_UNROLL_ROWS
                    for (int r = 0; r < Rows; ++r) {
                        const LocalTw16& m1 = mc.tw[r].m1;
                        neon_pmull_k16_acc_lowreg(c0_lo[r], c0_hi[r], c1_lo[r], c1_hi[r], pa2, pa3,
                                                  pa23, m1.k0, m1.k1, m1.k2);
                        NEON_PIN_VEC(c0_lo[r]);
                    }
                }
                NEON_SCHED_BARRIER();
                {
                    const poly8x16_t ps0 = vreinterpretq_p8_u8(a0);
                    const poly8x16_t ps1 = vreinterpretq_p8_u8(a1);
                    const poly8x16_t ps01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
                    NEON_UNROLL_ROWS
                    for (int r = 0; r < Rows; ++r) {
                        const LocalTw16& m2 = mc.tw[r].m2;
                        neon_pmull_k16_acc_lowreg(c2_lo[r], c2_hi[r], c3_lo[r], c3_hi[r], ps0, ps1,
                                                  ps01, m2.k0, m2.k1, m2.k2);
                        NEON_PIN_VEC(c2_lo[r]);
                    }
                }
            }
        }
        NEON_SCHED_BARRIER();
        const NibblePair* red_p = &tbl_base[0x1Du];
        NEON_PIN_PTR(red_p);
        const uint8x16_t red_lo = vld1q_u8(red_p->lo);
        const uint8x16_t red_hi = vld1q_u8(red_p->hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        NEON_UNROLL_ROWS
        for (int r = 0; r < Rows; ++r) {
            uint8x16_t r0 = neon_reduce_pmull_p8(c0_lo[r], c0_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) r0 = veorq_u8(r0, vld1q_u8(d0[r] + cur));
            vst1q_u8(d0[r] + cur, r0);
            uint8x16_t r1 = neon_reduce_pmull_p8(c1_lo[r], c1_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) r1 = veorq_u8(r1, vld1q_u8(d1[r] + cur));
            vst1q_u8(d1[r] + cur, r1);
            uint8x16_t r2 = neon_reduce_pmull_p8(c2_lo[r], c2_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) r2 = veorq_u8(r2, vld1q_u8(d2[r] + cur));
            vst1q_u8(d2[r] + cur, r2);
            uint8x16_t r3 = neon_reduce_pmull_p8(c3_lo[r], c3_hi[r], red_lo, red_hi, mask_0f);
            if (accumulate) r3 = veorq_u8(r3, vld1q_u8(d3[r] + cur));
            vst1q_u8(d3[r] + cur, r3);
            NEON_SCHED_BARRIER();
        }
    }
    for (; pos < len; ++pos) {
        const size_t cur = offset + pos;
        uint32_t acc[Rows];
        for (int r = 0; r < Rows; ++r) {
            acc[r] = accumulate
                         ? local_gf32_pack4(d0[r][cur], d1[r][cur], d2[r][cur], d3[r][cur])
                         : uint32_t{0u};
        }
        for (uint32_t ci = 0u; ci < num_active; ++ci) {
            const uint32_t j = cols[ci].col;
            const uint32_t xv = local_gf32_pack4(sp_b->p[0][j][cur], sp_b->p[1][j][cur],
                                                 sp_b->p[2][j][cur], sp_b->p[3][j][cur]);
            for (int r = 0; r < Rows; ++r) {
                if (cols[ci].raw[r] != 0u) {
                    acc[r] ^= gf32_mul_lut(xv, cols[ci].raw[r]);
                }
            }
        }
        for (int r = 0; r < Rows; ++r) {
            d0[r][cur] = static_cast<uint8_t>(acc[r] & 0xFFu);
            d1[r][cur] = static_cast<uint8_t>((acc[r] >> 8u) & 0xFFu);
            d2[r][cur] = static_cast<uint8_t>((acc[r] >> 16u) & 0xFFu);
            d3[r][cur] = static_cast<uint8_t>(acc[r] >> 24u);
        }
    }
}

template <int Rows>
inline void neon_matmul_gf32_run_panel(uint8_t* d0[Rows],
                                       uint8_t* d1[Rows],
                                       uint8_t* d2[Rows],
                                       uint8_t* d3[Rows],
                                       const MatmulGf32SrcBatch* sp_b,
                                       const uint32_t* mat,
                                       size_t mat_stride,
                                       uint32_t ccnt,
                                       size_t sb,
                                       size_t len,
                                       bool accumulate) noexcept {
    Mat32Col<Rows> cols[kMatmulSrcBatch];
    uint32_t num_active = 0u;
    for (uint32_t j = 0u; j < ccnt; ++j) {
        uint32_t any = 0u;
        for (int r = 0; r < Rows; ++r) {
            any |= mat[static_cast<size_t>(r) * mat_stride + j];
        }
        if (any == 0u) continue;
        Mat32Col<Rows>& mc = cols[num_active++];
        mc.col = static_cast<uint8_t>(j);
        mc.kind = ((any >> 8u) == 0u) ? 1u : (((any >> 16u) == 0u) ? 2u : 3u);
        for (int r = 0; r < Rows; ++r) {
#if defined(__GNUC__) && !defined(__clang__)
            asm volatile("" : "+r"(r));
#endif
            const uint32_t c = mat[static_cast<size_t>(r) * mat_stride + j];
            mc.raw[r] = c;
            mc.tw[r] = make_local_tw32(c);
        }
    }
    if (num_active == 0u) {
        if (!accumulate) {
            for (int r = 0; r < Rows; ++r) {
                uint8_t* p0 = d0[r] + sb; NEON_PIN_PTR(p0); std::memset(p0, 0, len);
                uint8_t* p1 = d1[r] + sb; NEON_PIN_PTR(p1); std::memset(p1, 0, len);
                uint8_t* p2 = d2[r] + sb; NEON_PIN_PTR(p2); std::memset(p2, 0, len);
                uint8_t* p3 = d3[r] + sb; NEON_PIN_PTR(p3); std::memset(p3, 0, len);
            }
        }
        return;
    }
    neon_matmul_gf32_panel<Rows>(d0, d1, d2, d3, sp_b, cols, num_active, sb, len, accumulate);
}

void neon_matmul_gf32(PlaneRows dsts,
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
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__GNUC__) && !defined(__clang__)
                    asm volatile("" : "+r"(q));
#endif
                    uint8_t* p = pr_mut(dsts, q, r) + byte_begin;
                    NEON_PIN_PTR(p);
                    std::memset(p, 0, nbytes);
                }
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
            MatmulGf32SrcBatch sp_b;  // slots [0, ccnt) assigned below; no 1 KiB zero-fill
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (uint32_t j = 0u; j < ccnt; ++j) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) {
#if defined(__GNUC__) && !defined(__clang__)
                    asm volatile("" : "+r"(q));
#endif
                    const uint8_t* p = pr_const(srcs, q, cb + j);
                    NEON_PIN_PTR(p);
                    sp_b.p[q][j] = p;
                }
            }
            uint32_t r0 = 0u;
            for (; num_dst - r0 >= 2u; r0 += 2u) {
                uint8_t* d0[2]; uint8_t* d1[2]; uint8_t* d2[2]; uint8_t* d3[2];
                for (uint32_t k = 0u; k < 2u; ++k) {
#if defined(__GNUC__) && !defined(__clang__)
                    asm volatile("" : "+r"(k));
#endif
                    uint8_t* p0 = pr_mut(dsts, 0u, r0 + k); NEON_PIN_PTR(p0); d0[k] = p0;
                    uint8_t* p1 = pr_mut(dsts, 1u, r0 + k); NEON_PIN_PTR(p1); d1[k] = p1;
                    uint8_t* p2 = pr_mut(dsts, 2u, r0 + k); NEON_PIN_PTR(p2); d2[k] = p2;
                    uint8_t* p3 = pr_mut(dsts, 3u, r0 + k); NEON_PIN_PTR(p3); d3[k] = p3;
                }
                neon_matmul_gf32_run_panel<2>(
                    d0, d1, d2, d3, &sp_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
            }
            if (r0 < num_dst) {
                uint8_t* p0 = pr_mut(dsts, 0u, r0); NEON_PIN_PTR(p0);
                uint8_t* p1 = pr_mut(dsts, 1u, r0); NEON_PIN_PTR(p1);
                uint8_t* p2 = pr_mut(dsts, 2u, r0); NEON_PIN_PTR(p2);
                uint8_t* p3 = pr_mut(dsts, 3u, r0); NEON_PIN_PTR(p3);
                uint8_t* d0[1] = {p0};
                uint8_t* d1[1] = {p1};
                uint8_t* d2[1] = {p2};
                uint8_t* d3[1] = {p3};
                neon_matmul_gf32_run_panel<1>(
                    d0, d1, d2, d3, &sp_b, mat_row_major + static_cast<size_t>(r0) * num_src + cb,
                    num_src, ccnt, sb, len, acc);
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
            if ((tw7[0] | tw7[1] | tw7[3]) == 0u) {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    neon_gf8_r8_fwd_t<true>(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                            row_step, tw7, len);
                }
            } else {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    neon_gf8_r8_fwd_t<false>(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                             row_step, tw7, len);
                }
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
                neon_gf8_r4_fwd(ptr, ptr + row_step, ptr + 2u * row_step, ptr + 3u * row_step, len,
                                tw02, tw01, tw23);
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
                neon_bfly_r2_fwd_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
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
            if ((tw7[0] | tw7[1] | tw7[3]) == 0u) {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    neon_gf8_r8_inv_t<true>(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                            row_step, tw7, len);
                }
            } else {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    neon_gf8_r8_inv_t<false>(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                             row_step, tw7, len);
                }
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
                neon_gf8_r4_inv(ptr, ptr + row_step, ptr + 2u * row_step, ptr + 3u * row_step, len,
                                tw02, tw01, tw23);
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
                neon_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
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
            const uint16_t raw02 = static_cast<uint16_t>(cur1);
            const uint16_t raw01 = static_cast<uint16_t>(cur0);
            const uint16_t raw23 = static_cast<uint16_t>(raw01 ^ d_l1);
            const LocalTw16 tw02 = make_local_tw16(raw02);
            const LocalTw16 tw01 = make_local_tw16(raw01);
            const LocalTw16 tw23 = make_local_tw16(raw23);
            if (raw02 == 0u) {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                    neon_gf16_r4_fwd_t<true, false>(p0 + off, p1 + off, row_step, tw02, tw01, tw23,
                                                    raw02, raw01, raw23, len);
                }
            } else if (local_gf16_hi(raw02) == 0u) {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                    neon_gf16_r4_fwd_t<false, true>(p0 + off, p1 + off, row_step, tw02, tw01, tw23,
                                                    raw02, raw01, raw23, len);
                }
            } else {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                    neon_gf16_r4_fwd_t<false, false>(p0 + off, p1 + off, row_step, tw02, tw01, tw23,
                                                     raw02, raw01, raw23, len);
                }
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
                neon_bfly_r2_fwd_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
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
            const uint16_t raw02 = static_cast<uint16_t>(cur1);
            const uint16_t raw01 = static_cast<uint16_t>(cur0);
            const uint16_t raw23 = static_cast<uint16_t>(raw01 ^ d_l1);
            const LocalTw16 tw02 = make_local_tw16(raw02);
            const LocalTw16 tw01 = make_local_tw16(raw01);
            const LocalTw16 tw23 = make_local_tw16(raw23);
            if (raw02 == 0u) {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                    neon_gf16_r4_inv_t<true, false>(p0 + off, p1 + off, row_step, tw02, tw01, tw23,
                                                    raw02, raw01, raw23, len);
                }
            } else if (local_gf16_hi(raw02) == 0u) {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                    neon_gf16_r4_inv_t<false, true>(p0 + off, p1 + off, row_step, tw02, tw01, tw23,
                                                    raw02, raw01, raw23, len);
                }
            } else {
                for (uint32_t j = 0u; j < stride_rows; ++j) {
                    const size_t off = static_cast<size_t>(base + j) * row_stride + sb;
                    neon_gf16_r4_inv_t<false, false>(p0 + off, p1 + off, row_step, tw02, tw01, tw23,
                                                     raw02, raw01, raw23, len);
                }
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
                neon_bfly_r2_inv_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, len);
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
        if ((w >> 8u) == 0u) {
            const uint8_t w8 = static_cast<uint8_t>(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    neon_bfly_r2_fwd_gf8(slab.p[q] + ox, slab.p[q] + oy, w8, len);
                }
            }
        } else if ((w >> 16u) == 0u) {
            const uint16_t w16 = static_cast<uint16_t>(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                neon_bfly_r2_fwd_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                      slab.p[1] + oy, w16, len);
                neon_bfly_r2_fwd_gf16(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy,
                                      slab.p[3] + oy, w16, len);
            }
        } else {
            const LocalTw32 tw = make_local_tw32(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                neon_bfly_r2_fwd_gf32_general(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                              slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                              slab.p[2] + oy, slab.p[3] + oy, tw, w, len);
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
    uint32_t del0[kLocalFftDim];
    init_ctz_deltas(st, st + 1u, del0);
    for (uint32_t base = 0u, g = 0u; base < num_rows; base += step, ++g) {
        const uint32_t w = cur0;
        if ((w >> 8u) == 0u) {
            const uint8_t w8 = static_cast<uint8_t>(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    neon_bfly_r2_inv_gf8(slab.p[q] + ox, slab.p[q] + oy, w8, len);
                }
            }
        } else if ((w >> 16u) == 0u) {
            const uint16_t w16 = static_cast<uint16_t>(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                neon_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                      slab.p[1] + oy, w16, len);
                neon_bfly_r2_inv_gf16(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy,
                                      slab.p[3] + oy, w16, len);
            }
        } else {
            const LocalTw32 tw = make_local_tw32(w);
            for (uint32_t j = 0u; j < half; ++j) {
                const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
                neon_bfly_r2_inv_gf32_general(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                              slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                              slab.p[2] + oy, slab.p[3] + oy, tw, w, len);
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
        if ((tw7[0] | tw7[1] | tw7[3]) == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                neon_gf8_r8_fwd_oop_t<true>(dst + static_cast<size_t>(j) * dst_stride + sb,
                                            dst_step,
                                            src + static_cast<size_t>(j) * src_stride + sb,
                                            src_step, tw7, len);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                neon_gf8_r8_fwd_oop_t<false>(dst + static_cast<size_t>(j) * dst_stride + sb,
                                             dst_step,
                                             src + static_cast<size_t>(j) * src_stride + sb,
                                             src_step, tw7, len);
            }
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
            neon_gf8_r4_fwd_oop(dst + static_cast<size_t>(j) * dst_stride + sb, dst_step,
                                src + static_cast<size_t>(j) * src_stride + sb, src_step, len, tw02,
                                tw01, tw23);
        }
    } else {
        const uint32_t s0 = log_n - 1u;
        const uint32_t half = uint32_t{1u} << s0;
        const uint8_t w = static_cast<uint8_t>(eval_s_32(s0, shift32));
        for (uint32_t j = 0u; j < half; ++j) {
            neon_bfly_r2_fwd_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                     dst + static_cast<size_t>(j + half) * dst_stride + sb,
                                     src + static_cast<size_t>(j) * src_stride + sb,
                                     src + static_cast<size_t>(j + half) * src_stride + sb, w, len);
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
        const uint16_t raw02 = static_cast<uint16_t>(eval_s_32(s0 + 1u, shift32));
        const uint16_t raw01 = static_cast<uint16_t>(eval_s_32(s0, shift32));
        const uint16_t raw23 =
            static_cast<uint16_t>(raw01 ^ static_cast<uint16_t>(kLocalTower.s_basis[s0][s0 + 1u]));
        if (((raw02 | raw01 | raw23) >> 8u) == 0u) {
            const uint8_t w02 = static_cast<uint8_t>(raw02);
            const uint8_t w01 = static_cast<uint8_t>(raw01);
            const uint8_t w23 = static_cast<uint8_t>(raw23);
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                const size_t od = static_cast<size_t>(j) * dst_stride + sb;
                const size_t os = static_cast<size_t>(j) * src_stride + sb;
                neon_gf8_r4_fwd_oop(dst0 + od, dst_step, src0 + os, src_step, len, w02, w01, w23);
                neon_gf8_r4_fwd_oop(dst1 + od, dst_step, src1 + os, src_step, len, w02, w01, w23);
            }
            return;
        }
        const LocalTw16 tw02 = make_local_tw16(raw02);
        const LocalTw16 tw01 = make_local_tw16(raw01);
        const LocalTw16 tw23 = make_local_tw16(raw23);
        if (raw02 == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                const size_t od = static_cast<size_t>(j) * dst_stride + sb;
                const size_t os = static_cast<size_t>(j) * src_stride + sb;
                neon_gf16_r4_fwd_oop_t<true, false>(dst0 + od, dst1 + od, dst_step, src0 + os,
                                                    src1 + os, src_step, tw02, tw01, tw23, raw02,
                                                    raw01, raw23, len);
            }
        } else if ((raw02 >> 8u) == 0u) {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                const size_t od = static_cast<size_t>(j) * dst_stride + sb;
                const size_t os = static_cast<size_t>(j) * src_stride + sb;
                neon_gf16_r4_fwd_oop_t<false, true>(dst0 + od, dst1 + od, dst_step, src0 + os,
                                                    src1 + os, src_step, tw02, tw01, tw23, raw02,
                                                    raw01, raw23, len);
            }
        } else {
            for (uint32_t j = 0u; j < stride_rows; ++j) {
                const size_t od = static_cast<size_t>(j) * dst_stride + sb;
                const size_t os = static_cast<size_t>(j) * src_stride + sb;
                neon_gf16_r4_fwd_oop_t<false, false>(dst0 + od, dst1 + od, dst_step, src0 + os,
                                                     src1 + os, src_step, tw02, tw01, tw23, raw02,
                                                     raw01, raw23, len);
            }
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
            neon_bfly_r2_fwd_oop_gf16(dst0 + odx, dst1 + odx, dst0 + ody, dst1 + ody, src0 + osx,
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
                    neon_bfly_r2_fwd_oop_gf32_slab(dst, odx, ody, src, osx, osy, w_top, l);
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

void neon_fft_gf8(uint8_t* p0,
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

void neon_ifft_gf8(uint8_t* p0,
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

void neon_fft_gf16(PlaneSlab slab,
                   uint32_t log_n,
                   uint16_t shift,
                   size_t byte_begin,
                   size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    fft_gf16_l3(slab, log_n, shift, byte_begin, byte_end);
}

void neon_ifft_gf16(PlaneSlab slab,
                    uint32_t log_n,
                    uint16_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    ifft_gf16_l3(slab, log_n, shift, byte_begin, byte_end);
}

void neon_fft_gf32(PlaneSlab slab,
                   uint32_t log_n,
                   uint32_t shift,
                   size_t byte_begin,
                   size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kLocalFftDim || byte_begin >= byte_end) return;
    fft_gf32_l3(slab, log_n, shift, byte_begin, byte_end);
}

void neon_ifft_gf32(PlaneSlab slab,
                    uint32_t log_n,
                    uint32_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kLocalFftDim || byte_begin >= byte_end) return;
    ifft_gf32_l3(slab, log_n, shift, byte_begin, byte_end);
}

// ============================================================================
// 6. Input-Pruned Inverse LCH / PhiLCH Transforms (Poison-Safe + Full R8/R4)
// ============================================================================

CHEETAH_FORCE_INLINE uint32_t count_active_range(uint32_t base,
                                                 uint32_t count,
                                                 uint32_t valid_count,
                                                 const uint8_t* active_mask) noexcept {
    if (base >= valid_count) return 0u;
    const uint32_t lim = min_u32(count, valid_count - base);
    if (active_mask == nullptr) return lim;
    const uint8_t* p = active_mask + base;
    const uint8x16_t ones = vdupq_n_u8(1u);
    uint32_t cnt = 0u;
    uint32_t i = 0u;
    while (lim - i >= 16u) {
        const uint32_t chunk_vecs = min_u32((lim - i) >> 4u, 255u);
        uint8x16_t acc8 = vdupq_n_u8(0u);
        for (uint32_t k = 0u; k < chunk_vecs; ++k) {
            acc8 = vaddq_u8(acc8, vminq_u8(vld1q_u8(p + i), ones));
            i += 16u;
        }
        cnt += static_cast<uint32_t>(vaddlvq_u8(acc8));
    }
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
    for (uint32_t i = 0u; i < lim; ++i) {
        acc += (active_mask == nullptr || active_mask[base + i] != 0u) ? 1u : 0u;
        pref[i + 1u] = static_cast<uint16_t>(acc);
    }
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
        neon_ifft_gf8(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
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
        neon_ifft_gf8(p0 + static_cast<size_t>(base) * row_stride, row_stride, log_n, shift, sb,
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
            neon_r2_inv_zero_hi_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                  p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                  w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            neon_scale_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                         p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            neon_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                               p0 + static_cast<size_t>(base + j + half) * row_stride + sb, w,
                               len);
        }
    }
    return true;
}

void neon_ifft_pruned_gf8(uint8_t* p0,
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
            std::memset(p0 + static_cast<size_t>(r) * row_stride + byte_begin, 0, nbytes);
        }
        return;
    }
    if (active == n) {
        neon_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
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
            neon_r2_inv_zero_hi_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                   slab.p[1] + oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            neon_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                          len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            neon_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                slab.p[1] + oy, w, len);
        }
    }
    return true;
}

void neon_ifft_pruned_gf16(PlaneSlab slab,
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
            std::memset(slab.p[0] + off, 0, nbytes);
            std::memset(slab.p[1] + off, 0, nbytes);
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
            neon_r2_inv_zero_hi_gf32_slab(slab, ox, oy, w, len);
        }
    } else if (!lo_nz && hi_nz) {
        const ConstPlaneSlab cslab = as_cslab(slab);
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            neon_scale_gf32_slab(slab, ox, cslab, oy, w, len);
        }
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t ox = static_cast<size_t>(base + j) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(base + j + half) * slab.row_stride + sb;
            neon_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
        }
    }
    return true;
}

void neon_ifft_pruned_gf32(PlaneSlab slab,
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
            for (uint32_t q = 0u; q < 4u; ++q) std::memset(slab.p[q] + off, 0, nbytes);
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

void neon_fft_subcoset_gf8(uint8_t* dst,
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
                neon_gf8_r4_quarter_oop_group(dst + sb, dst_stride, (from_src ? src : dst) + sb,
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
                        neon_r2_lo_only_oop_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
                                                src + static_cast<size_t>(j) * src_stride + sb,
                                                src + static_cast<size_t>(j + half) * src_stride +
                                                    sb,
                                                w, len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        neon_mul_add_gf8(dst + static_cast<size_t>(j) * dst_stride + sb,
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

void neon_fft_subcoset_gf16(PlaneSlab dst,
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
                const ConstPlaneSlab cur_src = from_src ? src : as_cslab(dst);
                neon_gf16_r4_quarter_oop_group(dst.p[0] + sb, dst.p[1] + sb, dst.row_stride,
                                               cur_src.p[0] + sb, cur_src.p[1] + sb,
                                               cur_src.row_stride, quarter, w1, w0, len);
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
                        neon_r2_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + olo,
                                                 src.p[1] + olo, src.p[0] + ohi, src.p[1] + ohi, w,
                                                 len);
                    }
                    from_src = false;
                } else {
                    for (uint32_t j = 0u; j < half; ++j) {
                        const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                        const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                        neon_mul_add_gf16(dst.p[0] + olo, dst.p[1] + olo, dst.p[0] + ohi,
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

void neon_fft_subcoset_gf32(PlaneSlab dst,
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
                    const ConstPlaneSlab& cur_src = from_src ? src : dst_as_c;
                    const uint16_t w1_16 = static_cast<uint16_t>(w1);
                    const uint16_t w0_16 = static_cast<uint16_t>(w0);
                    uint8_t* dp0 = dst.p[0] + sb; uint8_t* dp1 = dst.p[1] + sb;
                    uint8_t* dp2 = dst.p[2] + sb; uint8_t* dp3 = dst.p[3] + sb;
                    const uint8_t* sp0 = cur_src.p[0] + sb; const uint8_t* sp1 = cur_src.p[1] + sb;
                    const uint8_t* sp2 = cur_src.p[2] + sb; const uint8_t* sp3 = cur_src.p[3] + sb;
                    NEON_PIN_PTR(dp0); NEON_PIN_PTR(dp1); NEON_PIN_PTR(dp2); NEON_PIN_PTR(dp3);
                    NEON_PIN_PTR(sp0); NEON_PIN_PTR(sp1); NEON_PIN_PTR(sp2); NEON_PIN_PTR(sp3);
                    neon_gf16_r4_quarter_oop_group(dp0, dp1, dst.row_stride,
                                                   sp0, sp1,
                                                   cur_src.row_stride, quarter, w1_16, w0_16, len);
                    neon_gf16_r4_quarter_oop_group(dp2, dp3, dst.row_stride,
                                                   sp2, sp3,
                                                   cur_src.row_stride, quarter, w1_16, w0_16, len);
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
                    neon_r2_lo_only_oop_gf32_slab(dst, od, src, olo, ohi, w, len);
                }
                from_src = false;
            } else {
                for (uint32_t j = 0u; j < half; ++j) {
                    const size_t olo = static_cast<size_t>(j) * dst.row_stride + sb;
                    const size_t ohi = static_cast<size_t>(j + half) * dst.row_stride + sb;
                    neon_mul_add_gf32_slab(dst, olo, dst_as_c, ohi, w, len);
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
// 7b. w^1 Subtree-Skipping Arbitrary-Target Output-Pruned FFT (25% Crossover)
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
                neon_gf8_r4_quarter_oop_group(work + sb, work_stride, src + sb, src_stride,
                                              quarter, w1, w0, len);
                fft_targets_gf8_rec(work, work_stride, work, work_stride, s0, shift2,
                                    half_base + (b_lo ? quarter : 0u), targets, t_beg, t_end,
                                    out_targets, sb, len);
                return;
            }
        }
        for (uint32_t j = 0u; j < half; ++j) {
            neon_r2_lo_only_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                    src + static_cast<size_t>(j) * src_stride + sb,
                                    src + static_cast<size_t>(j + half) * src_stride + sb, w1, len);
        }
        fft_targets_gf8_rec(work, work_stride, work, work_stride, st, shift1, half_base, targets,
                            t_beg, t_end, out_targets, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            neon_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(j) * work_stride + sb,
                                     work + static_cast<size_t>(j + half) * work_stride + sb,
                                     src + static_cast<size_t>(j) * src_stride + sb,
                                     src + static_cast<size_t>(j + half) * src_stride + sb, w, len);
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

void neon_fft_targets_gf8(uint8_t* work,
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
                neon_gf16_r4_quarter_oop_group(work.p[0] + sb, work.p[1] + sb, work.row_stride,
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
            neon_r2_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + olo,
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
            neon_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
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

void neon_fft_targets_gf16(PlaneSlab work,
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
                    neon_gf16_r4_quarter_oop_group(work.p[0] + sb, work.p[1] + sb, work.row_stride,
                                                   src.p[0] + sb, src.p[1] + sb, src.row_stride,
                                                   quarter, w1_16, w0_16, len);
                    neon_gf16_r4_quarter_oop_group(work.p[2] + sb, work.p[3] + sb, work.row_stride,
                                                   src.p[2] + sb, src.p[3] + sb, src.row_stride,
                                                   quarter, w1_16, w0_16, len);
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
            neon_r2_lo_only_oop_gf32_slab(work, od, src, olo, ohi, w1, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift1, half_base, targets, t_beg, t_end,
                             out_targets, tiled, sb, len);
    } else {
        for (uint32_t j = 0u; j < half; ++j) {
            const size_t odx = static_cast<size_t>(j) * work.row_stride + sb;
            const size_t ody = static_cast<size_t>(j + half) * work.row_stride + sb;
            const size_t osx = static_cast<size_t>(j) * src.row_stride + sb;
            const size_t osy = static_cast<size_t>(j + half) * src.row_stride + sb;
            neon_bfly_r2_fwd_oop_gf32_slab(work, odx, ody, src, osx, osy, w, len);
        }
        fft_targets_gf32_rec(work, work_as_c, st, shift, base_idx, targets, t_beg, t_mid,
                             out_targets, tiled, sb, len);
        const PlaneSlab work_hi = slab_off(work, half);
        fft_targets_gf32_rec(work_hi, as_cslab(work_hi), st, shift ^ kLocalTower.basis[st],
                             mid_idx, targets, t_mid, t_end, out_targets, tiled, sb, len);
    }
}

void neon_fft_targets_gf32(PlaneSlab work,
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

void neon_ifft_online_step_gf8(uint8_t* p0,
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
                neon_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + j) * row_stride + sb,
                                     p0 + static_cast<size_t>(base + j + half) * row_stride + sb,
                                     w, len);
            }
        }
        sb += len;
    }
}

void neon_ifft_online_step_gf16(PlaneSlab slab,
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
                neon_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                      slab.p[1] + oy, w, len);
            }
        }
        sb += len;
    }
}

void neon_ifft_online_step_gf32(PlaneSlab slab,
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
                neon_bfly_r2_inv_gf32_slab(slab, ox, slab, oy, w, len);
            }
        }
        sb += len;
    }
}

// ============================================================================
// 9. Zero-Multiply Cache-Oblivious Novel-Basis Formal Derivative (Any `len`)
// ============================================================================

CHEETAH_NOINLINE void neon_deriv_4rows(uint8_t* base, size_t row_stride, size_t bytes) noexcept {
    uint8_t* r0 = base;
    uint8_t* r1 = base + row_stride;
    uint8_t* r2 = base + 2u * row_stride;
    uint8_t* r3 = base + 3u * row_stride;
    const uint8x16_t zero = vdupq_n_u8(0u);
    size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t v1 = vld1q_u8(r1 + i);
        const uint8x16_t v2 = vld1q_u8(r2 + i);
        const uint8x16_t v3 = vld1q_u8(r3 + i);
        vst1q_u8(r0 + i, veorq_u8(v1, v2));
        vst1q_u8(r1 + i, v3);
        vst1q_u8(r2 + i, v3);
        vst1q_u8(r3 + i, zero);
    }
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

CHEETAH_NOINLINE void neon_deriv_8rows(uint8_t* base, size_t row_stride, size_t bytes) noexcept {
    uint8_t* b0 = base;
    uint8_t* b4 = base + 4u * row_stride;
    const size_t s1 = row_stride;
    const size_t s2 = 2u * row_stride;
    const size_t s3 = 3u * row_stride;
    const uint8x16_t zero = vdupq_n_u8(0u);
    size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        uint8_t* q0 = b0 + i;
        uint8_t* q4 = b4 + i;
        const uint8x16_t v1 = vld1q_u8(q0 + s1);
        const uint8x16_t v2 = vld1q_u8(q0 + s2);
        const uint8x16_t v3 = vld1q_u8(q0 + s3);
        const uint8x16_t v4 = vld1q_u8(q4);
        const uint8x16_t v5 = vld1q_u8(q4 + s1);
        const uint8x16_t v6 = vld1q_u8(q4 + s2);
        const uint8x16_t v7 = vld1q_u8(q4 + s3);
        vst1q_u8(q0, neon_xor3(v1, v2, v4));
        vst1q_u8(q0 + s1, veorq_u8(v3, v5));
        vst1q_u8(q0 + s2, veorq_u8(v3, v6));
        vst1q_u8(q0 + s3, v7);
        vst1q_u8(q4, veorq_u8(v5, v6));
        vst1q_u8(q4 + s1, v7);
        vst1q_u8(q4 + s2, v7);
        vst1q_u8(q4 + s3, zero);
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
        q0[0] = static_cast<uint8_t>(v1 ^ v2 ^ v4);
        q0[s1] = static_cast<uint8_t>(v3 ^ v5);
        q0[s2] = static_cast<uint8_t>(v3 ^ v6);
        q0[s3] = v7;
        q4[0] = static_cast<uint8_t>(v5 ^ v6);
        q4[s1] = v7;
        q4[s2] = v7;
        q4[s3] = 0u;
    }
}

// Single-pass 16-row ascending block derivative exploiting 32 NEON Q registers (16 live outputs
// + 2 load temps = 18 / 32 Q regs -> 0 spills, 1 store/row, +sha3 EOR3 paired high-block sweep!).
// Folds optional partial high tail block BEFORE final store (zero double-writes on `len = T+1`).
CHEETAH_NOINLINE void neon_deriv_16block(uint8_t* base,
                                         size_t row_stride,
                                         const uint8_t* const* full_hi,
                                         uint32_t n_full,
                                         const uint8_t* part_hi,
                                         uint32_t part_cnt,
                                         size_t bytes) noexcept {
    const size_t s1 = row_stride;
    const size_t s2 = 2u * row_stride;
    const size_t s3 = 3u * row_stride;
    const size_t s4 = 4u * row_stride;
    size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        uint8_t* q0 = base + i;
        uint8_t* q4 = q0 + s4;
        uint8_t* q8 = q4 + s4;
        uint8_t* q12 = q8 + s4;

        uint8x16_t d0, d1, d2, d3, d4, d5, d6, d7;
        uint8x16_t d8, d9, d10, d11, d12, d13, d14, d15;
        {
            const uint8x16_t v1 = vld1q_u8(q0 + s1);
            const uint8x16_t v2 = vld1q_u8(q0 + s2);
            const uint8x16_t v4 = vld1q_u8(q4);
            const uint8x16_t v8 = vld1q_u8(q8);
            d0 = neon_xor3(veorq_u8(v1, v2), v4, v8);
        }
        NEON_PIN_VEC(d0);
        NEON_SCHED_BARRIER();
        {
            const uint8x16_t v3 = vld1q_u8(q0 + s3);
            const uint8x16_t v5 = vld1q_u8(q4 + s1);
            const uint8x16_t v6 = vld1q_u8(q4 + s2);
            const uint8x16_t v9 = vld1q_u8(q8 + s1);
            const uint8x16_t v10 = vld1q_u8(q8 + s2);
            const uint8x16_t v12 = vld1q_u8(q12);
            d1 = neon_xor3(v3, v5, v9);
            d2 = neon_xor3(v3, v6, v10);
            d4 = neon_xor3(v5, v6, v12);
            d8 = neon_xor3(v9, v10, v12);
        }
        NEON_PIN_VEC(d1); NEON_PIN_VEC(d2); NEON_PIN_VEC(d4); NEON_PIN_VEC(d8);
        NEON_SCHED_BARRIER();
        {
            const uint8x16_t v7 = vld1q_u8(q4 + s3);
            const uint8x16_t v11 = vld1q_u8(q8 + s3);
            const uint8x16_t v13 = vld1q_u8(q12 + s1);
            const uint8x16_t v14 = vld1q_u8(q12 + s2);
            d3 = veorq_u8(v7, v11);
            d5 = veorq_u8(v7, v13);
            d6 = veorq_u8(v7, v14);
            d9 = veorq_u8(v11, v13);
            d10 = veorq_u8(v11, v14);
            d12 = veorq_u8(v13, v14);
        }
        NEON_PIN_VEC(d3); NEON_PIN_VEC(d5); NEON_PIN_VEC(d6);
        NEON_PIN_VEC(d9); NEON_PIN_VEC(d10); NEON_PIN_VEC(d12);
        NEON_SCHED_BARRIER();
        {
            const uint8x16_t v15 = vld1q_u8(q12 + s3);
            d7 = v15;
            d11 = v15;
            d13 = v15;
            d14 = v15;
            d15 = vdupq_n_u8(0u);
        }

        uint32_t h = 0u;
        NEON_PIN_VEC(d7);
        NEON_PIN_VEC(d11);
        NEON_PIN_VEC(d13);
        NEON_PIN_VEC(d14);
        NEON_SCHED_BARRIER();
#define SERVAL_NEON_DERIV_ACC2(acc, off_expr)                        \
    do {                                                             \
        const uint8x16_t va_ = vld1q_u8(a + (off_expr));             \
        const uint8x16_t vb_ = vld1q_u8(b + (off_expr));             \
        acc = neon_xor3(acc, va_, vb_);                              \
        NEON_PIN_VEC(acc);                                           \
    } while (0)
        for (; h + 2u <= n_full; h += 2u) {
            const uint8_t* a = full_hi[h] + i;
            const uint8_t* b = full_hi[h + 1u] + i;
            SERVAL_NEON_DERIV_ACC2(d0, 0u);
            SERVAL_NEON_DERIV_ACC2(d1, s1);
            SERVAL_NEON_DERIV_ACC2(d2, s2);
            SERVAL_NEON_DERIV_ACC2(d3, s3);
            a += s4; b += s4;
            SERVAL_NEON_DERIV_ACC2(d4, 0u);
            SERVAL_NEON_DERIV_ACC2(d5, s1);
            SERVAL_NEON_DERIV_ACC2(d6, s2);
            SERVAL_NEON_DERIV_ACC2(d7, s3);
            a += s4; b += s4;
            SERVAL_NEON_DERIV_ACC2(d8, 0u);
            SERVAL_NEON_DERIV_ACC2(d9, s1);
            SERVAL_NEON_DERIV_ACC2(d10, s2);
            SERVAL_NEON_DERIV_ACC2(d11, s3);
            a += s4; b += s4;
            SERVAL_NEON_DERIV_ACC2(d12, 0u);
            SERVAL_NEON_DERIV_ACC2(d13, s1);
            SERVAL_NEON_DERIV_ACC2(d14, s2);
            SERVAL_NEON_DERIV_ACC2(d15, s3);
        }
#undef SERVAL_NEON_DERIV_ACC2
        if (h < n_full) {
            const uint8_t* a = full_hi[h] + i;
            d0 = veorq_u8(d0, vld1q_u8(a));
            d1 = veorq_u8(d1, vld1q_u8(a + s1));
            d2 = veorq_u8(d2, vld1q_u8(a + s2));
            d3 = veorq_u8(d3, vld1q_u8(a + s3));
            a += s4;
            d4 = veorq_u8(d4, vld1q_u8(a));
            d5 = veorq_u8(d5, vld1q_u8(a + s1));
            d6 = veorq_u8(d6, vld1q_u8(a + s2));
            d7 = veorq_u8(d7, vld1q_u8(a + s3));
            a += s4;
            d8 = veorq_u8(d8, vld1q_u8(a));
            d9 = veorq_u8(d9, vld1q_u8(a + s1));
            d10 = veorq_u8(d10, vld1q_u8(a + s2));
            d11 = veorq_u8(d11, vld1q_u8(a + s3));
            a += s4;
            d12 = veorq_u8(d12, vld1q_u8(a));
            d13 = veorq_u8(d13, vld1q_u8(a + s1));
            d14 = veorq_u8(d14, vld1q_u8(a + s2));
            d15 = veorq_u8(d15, vld1q_u8(a + s3));
        }
        if (part_cnt != 0u) {
            const uint8_t* p = part_hi + i;
            d0 = veorq_u8(d0, vld1q_u8(p));
            if (part_cnt > 1u) d1 = veorq_u8(d1, vld1q_u8(p + s1));
            if (part_cnt > 2u) d2 = veorq_u8(d2, vld1q_u8(p + s2));
            if (part_cnt > 3u) d3 = veorq_u8(d3, vld1q_u8(p + s3));
            if (part_cnt > 4u) {
                p += s4;
                d4 = veorq_u8(d4, vld1q_u8(p));
                if (part_cnt > 5u) d5 = veorq_u8(d5, vld1q_u8(p + s1));
                if (part_cnt > 6u) d6 = veorq_u8(d6, vld1q_u8(p + s2));
                if (part_cnt > 7u) d7 = veorq_u8(d7, vld1q_u8(p + s3));
                if (part_cnt > 8u) {
                    p += s4;
                    d8 = veorq_u8(d8, vld1q_u8(p));
                    if (part_cnt > 9u) d9 = veorq_u8(d9, vld1q_u8(p + s1));
                    if (part_cnt > 10u) d10 = veorq_u8(d10, vld1q_u8(p + s2));
                    if (part_cnt > 11u) d11 = veorq_u8(d11, vld1q_u8(p + s3));
                    if (part_cnt > 12u) {
                        p += s4;
                        d12 = veorq_u8(d12, vld1q_u8(p));
                        if (part_cnt > 13u) d13 = veorq_u8(d13, vld1q_u8(p + s1));
                        if (part_cnt > 14u) d14 = veorq_u8(d14, vld1q_u8(p + s2));
                    }
                }
            }
        }

        vst1q_u8(q0, d0);
        vst1q_u8(q0 + s1, d1);
        vst1q_u8(q0 + s2, d2);
        vst1q_u8(q0 + s3, d3);
        vst1q_u8(q4, d4);
        vst1q_u8(q4 + s1, d5);
        vst1q_u8(q4 + s2, d6);
        vst1q_u8(q4 + s3, d7);
        vst1q_u8(q8, d8);
        vst1q_u8(q8 + s1, d9);
        vst1q_u8(q8 + s2, d10);
        vst1q_u8(q8 + s3, d11);
        vst1q_u8(q12, d12);
        vst1q_u8(q12 + s1, d13);
        vst1q_u8(q12 + s2, d14);
        vst1q_u8(q12 + s3, d15);
    }
    for (; i < bytes; ++i) {
        uint8_t* q0 = base + i;
        uint8_t* q4 = q0 + s4;
        uint8_t* q8 = q4 + s4;
        uint8_t* q12 = q8 + s4;
        const uint8_t v1 = q0[s1], v2 = q0[s2], v3 = q0[s3];
        const uint8_t v4 = q4[0], v5 = q4[s1], v6 = q4[s2], v7 = q4[s3];
        const uint8_t v8 = q8[0], v9 = q8[s1], v10 = q8[s2], v11 = q8[s3];
        const uint8_t v12 = q12[0], v13 = q12[s1], v14 = q12[s2], v15 = q12[s3];
        uint8_t d[16];
        d[0] = static_cast<uint8_t>(v1 ^ v2 ^ v4 ^ v8);
        d[1] = static_cast<uint8_t>(v3 ^ v5 ^ v9);
        d[2] = static_cast<uint8_t>(v3 ^ v6 ^ v10);
        d[3] = static_cast<uint8_t>(v7 ^ v11);
        d[4] = static_cast<uint8_t>(v5 ^ v6 ^ v12);
        d[5] = static_cast<uint8_t>(v7 ^ v13);
        d[6] = static_cast<uint8_t>(v7 ^ v14);
        d[7] = v15;
        d[8] = static_cast<uint8_t>(v9 ^ v10 ^ v12);
        d[9] = static_cast<uint8_t>(v11 ^ v13);
        d[10] = static_cast<uint8_t>(v11 ^ v14);
        d[11] = v15;
        d[12] = static_cast<uint8_t>(v13 ^ v14);
        d[13] = v15;
        d[14] = v15;
        d[15] = 0u;
        for (uint32_t h = 0u; h < n_full; ++h) {
            const uint8_t* hp = full_hi[h] + i;
            for (uint32_t r = 0u; r < 16u; ++r) {
                d[r] = static_cast<uint8_t>(d[r] ^ hp[static_cast<size_t>(r) * row_stride]);
            }
        }
        for (uint32_t r = 0u; r < part_cnt; ++r) {
            d[r] = static_cast<uint8_t>(d[r] ^ part_hi[static_cast<size_t>(r) * row_stride + i]);
        }
        for (uint32_t r = 0u; r < 16u; ++r) {
            q0[static_cast<size_t>(r) * row_stride] = d[r];
        }
    }
}

CHEETAH_NOINLINE void neon_deriv_partial_tail(uint8_t* base,
                                              size_t row_stride,
                                              uint32_t tail_rows,
                                              size_t bytes) noexcept {
    if (tail_rows == 0u) return;
    if (tail_rows == 1u) {
        std::memset(base, 0, bytes);
        return;
    }
    if (tail_rows == 2u) {
        safe_copy(base, base + row_stride, bytes);
        std::memset(base + row_stride, 0, bytes);
        return;
    }
    if (tail_rows == 4u) {
        neon_deriv_4rows(base, row_stride, bytes);
        return;
    }
    if (tail_rows == 8u) {
        neon_deriv_8rows(base, row_stride, bytes);
        return;
    }
    for (uint32_t r = 0u; r < tail_rows; ++r) {
        const uint8_t* srcs[4];
        uint32_t cnt = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (uint32_t j = 0u; j < 4u; ++j) {
            if ((r & (uint32_t{1u} << j)) == 0u) {
                const uint32_t nr = r | (uint32_t{1u} << j);
                if (nr < tail_rows) {
                    const uint8_t* p = base + static_cast<size_t>(nr) * row_stride;
                    NEON_PIN_PTR(p);
                    srcs[cnt++] = p;
                }
            }
        }
        uint8_t* dst = base + static_cast<size_t>(r) * row_stride;
        if (cnt == 0u) {
            std::memset(dst, 0, bytes);
        } else if (cnt == 1u) {
            safe_copy(dst, srcs[0], bytes);
        } else {
            size_t i = 0u;
            for (; bytes - i >= 16u; i += 16u) {
                uint8x16_t acc = veorq_u8(vld1q_u8(srcs[0] + i), vld1q_u8(srcs[1] + i));
                if (cnt == 3u) {
                    acc = veorq_u8(acc, vld1q_u8(srcs[2] + i));
                } else if (cnt == 4u) {
                    acc = neon_xor3(acc, vld1q_u8(srcs[2] + i), vld1q_u8(srcs[3] + i));
                }
                vst1q_u8(dst + i, acc);
            }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (; i < bytes; ++i) {
                uint8_t v = static_cast<uint8_t>(srcs[0][i] ^ srcs[1][i]);
                if (cnt >= 3u) v = static_cast<uint8_t>(v ^ srcs[2][i]);
                if (cnt == 4u) v = static_cast<uint8_t>(v ^ srcs[3][i]);
                dst[i] = v;
            }
        }
    }
}

void neon_deriv_plane_slab(uint8_t* p0,
                           size_t row_stride,
                           uint32_t len,
                           size_t sb,
                           size_t bytes) noexcept {
    if (len < 16u) {
        neon_deriv_partial_tail(p0 + sb, row_stride, len, bytes);
        return;
    }
    const uint32_t num_full = len >> 4u;
    const uint32_t tail_rows = len & 15u;
    const uint32_t total_blocks = num_full + (tail_rows != 0u ? 1u : 0u);
    const uint32_t max_k = (total_blocks > 1u) ? (floor_log2_local(total_blocks - 1u) + 1u) : 0u;
    const uint8_t* full_hi[28];
    for (uint32_t b = 0u; b < num_full; ++b) {
        uint32_t n_full = 0u;
        const uint8_t* part_hi = nullptr;
        uint32_t part_cnt = 0u;
        for (uint32_t k = 0u; k < max_k; ++k) {
            const uint32_t bit = uint32_t{1u} << k;
            if ((b & bit) == 0u) {
                const uint32_t hb = b | bit;
                if (hb < num_full) {
                    full_hi[n_full++] = p0 + static_cast<size_t>(hb << 4u) * row_stride + sb;
                } else if (hb == num_full && tail_rows != 0u) {
                    part_hi = p0 + static_cast<size_t>(hb << 4u) * row_stride + sb;
                    part_cnt = tail_rows;
                }
            }
        }
        neon_deriv_16block(p0 + static_cast<size_t>(b << 4u) * row_stride + sb, row_stride,
                           full_hi, n_full, part_hi, part_cnt, bytes);
    }
    if (tail_rows != 0u) {
        neon_deriv_partial_tail(p0 + static_cast<size_t>(num_full << 4u) * row_stride + sb,
                                row_stride, tail_rows, bytes);
    }
}

void neon_deriv_novel_plane(uint8_t* p0,
                            size_t row_stride,
                            uint32_t len,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (p0 == nullptr || len == 0u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(len, 1u);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t bytes = min_sz(sb_step, byte_end - sb);
        neon_deriv_plane_slab(p0, row_stride, len, sb, bytes);
        sb += bytes;
    }
}

// ============================================================================
// 11. Sparse-Regime Row-Wise GF(2^32) Primitives (Track W-2, ARM64 NEON)
//     - scale_rows_gf32 / mul_add_rows_gf32: hoisted 18-LUT Q-reg SIMD paths
//     - mac4_rows_gf32 / mac4_dual_rows_gf32: baseline ARMv8.0-A vmull_p8
//       deferred-reduction fusion (8 widened accs + 1 mod-0x11D reduction per
//       plane after all 4 terms -> 0 inner-loop LUT loads, 0 Q-reg spills!)
// ============================================================================

CHEETAH_FORCE_INLINE bool neon_slab4_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

CHEETAH_FORCE_INLINE bool neon_slab4_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

void neon_scale_rows_gf32(PlaneSlab dst,
                          ConstPlaneSlab src,
                          uint32_t num_rows,
                          const uint32_t* coeffs,
                          size_t byte_begin,
                          size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !neon_slab4_valid(dst) ||
        !neon_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        neon_scale_gf32_slab(dst, doff, src, soff, coeffs[r], nbytes);
    }
}

void neon_mul_add_rows_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr || !neon_slab4_valid(dst) ||
        !neon_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint32_t c = coeffs[r];
        if (c == 0u) continue;
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        neon_mul_add_gf32_slab(dst, doff, src, soff, c, nbytes);
    }
}

// Accumulate one GF(2^32) term into 8 widened unreduced PMULL.P8 accumulators.
// Handles k==0, k==1 (zero-extended 8->16 bit lanes, LE/BE exact), GF8, GF16, and general GF32.
CHEETAH_FORCE_INLINE void neon_gf32_pmull_acc_term(uint8x16_t& c0_lo,
                                                   uint8x16_t& c0_hi,
                                                   uint8x16_t& c1_lo,
                                                   uint8x16_t& c1_hi,
                                                   uint8x16_t& c2_lo,
                                                   uint8x16_t& c2_hi,
                                                   uint8x16_t& c3_lo,
                                                   uint8x16_t& c3_hi,
                                                   uint8x16_t a0,
                                                   uint8x16_t a1,
                                                   uint8x16_t a2,
                                                   uint8x16_t a3,
                                                   uint32_t k,
                                                   const LocalTw32& tw) noexcept {
    if (k == 0u) return;
    if (k == 1u) {
        c0_lo = veorq_u8(c0_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(a0))));
        c0_hi = veorq_u8(c0_hi, vreinterpretq_u8_u16(vmovl_high_u8(a0)));
        c1_lo = veorq_u8(c1_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(a1))));
        c1_hi = veorq_u8(c1_hi, vreinterpretq_u8_u16(vmovl_high_u8(a1)));
        c2_lo = veorq_u8(c2_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(a2))));
        c2_hi = veorq_u8(c2_hi, vreinterpretq_u8_u16(vmovl_high_u8(a2)));
        c3_lo = veorq_u8(c3_lo, vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(a3))));
        c3_hi = veorq_u8(c3_hi, vreinterpretq_u8_u16(vmovl_high_u8(a3)));
        return;
    }
    if ((k >> 8u) == 0u) {
        const poly8x16_t vk = neon_dup_p8(static_cast<uint8_t>(k));
        neon_pmull_p8_acc(c0_lo, c0_hi, vreinterpretq_p8_u8(a0), vk);
        neon_pmull_p8_acc(c1_lo, c1_hi, vreinterpretq_p8_u8(a1), vk);
        neon_pmull_p8_acc(c2_lo, c2_hi, vreinterpretq_p8_u8(a2), vk);
        neon_pmull_p8_acc(c3_lo, c3_hi, vreinterpretq_p8_u8(a3), vk);
        return;
    }
    if ((k >> 16u) == 0u) {
        {
            const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
            const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
            const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
            neon_pmull_k16_acc_lowreg(c0_lo, c0_hi, c1_lo, c1_hi, pa0, pa1, pa01, tw.m0.k0,
                                      tw.m0.k1, tw.m0.k2);
        }
        NEON_SCHED_BARRIER();
        {
            const poly8x16_t pa2 = vreinterpretq_p8_u8(a2);
            const poly8x16_t pa3 = vreinterpretq_p8_u8(a3);
            const poly8x16_t pa23 = vreinterpretq_p8_u8(veorq_u8(a2, a3));
            neon_pmull_k16_acc_lowreg(c2_lo, c2_hi, c3_lo, c3_hi, pa2, pa3, pa23, tw.m0.k0,
                                      tw.m0.k1, tw.m0.k2);
        }
        return;
    }
    {
        const poly8x16_t pa0 = vreinterpretq_p8_u8(a0);
        const poly8x16_t pa1 = vreinterpretq_p8_u8(a1);
        const poly8x16_t pa01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
        neon_pmull_k16_acc_dual(c0_lo, c0_hi, c1_lo, c1_hi, c2_lo, c2_hi, c3_lo, c3_hi, pa0, pa1,
                                pa01, tw.m0.k0, tw.m0.k1, tw.m0.k2);
        NEON_PIN_VEC(c0_lo);
        NEON_PIN_VEC(c2_lo);
    }
    NEON_SCHED_BARRIER();
    {
        const poly8x16_t pa2 = vreinterpretq_p8_u8(a2);
        const poly8x16_t pa3 = vreinterpretq_p8_u8(a3);
        const poly8x16_t pa23 = vreinterpretq_p8_u8(veorq_u8(a2, a3));
        neon_pmull_k16_acc_lowreg(c0_lo, c0_hi, c1_lo, c1_hi, pa2, pa3, pa23, tw.m1.k0, tw.m1.k1,
                                  tw.m1.k2);
        NEON_PIN_VEC(c0_lo);
    }
    NEON_SCHED_BARRIER();
    {
        a0 = veorq_u8(a0, a2);
        a1 = veorq_u8(a1, a3);
        const poly8x16_t ps0 = vreinterpretq_p8_u8(a0);
        const poly8x16_t ps1 = vreinterpretq_p8_u8(a1);
        const poly8x16_t ps01 = vreinterpretq_p8_u8(veorq_u8(a0, a1));
        neon_pmull_k16_acc_lowreg(c2_lo, c2_hi, c3_lo, c3_hi, ps0, ps1, ps01, tw.m2.k0, tw.m2.k1,
                                  tw.m2.k2);
        NEON_PIN_VEC(c2_lo);
    }
}

// Fused 4-way GF(2^32) row MAC using baseline ARMv8.0-A vmull_p8 deferred reduction:
// accumulates all 4 terms into 8 widened Q-regs, then reduces mod 0x11D ONCE per plane.
// Reads all 4 original inputs before storing each 16 B strip / scalar byte -> exact s0 == dst safe.
CHEETAH_NOINLINE void neon_mac4_row_slice_gf32(uint8_t* const dp[4],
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
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(dp[q], 0, nbytes);
        return;
    }
    size_t i = 0u;
    if (nbytes >= 16u) {
        const LocalTw32 tw0 = ((k0 >> 8u) != 0u) ? make_local_tw32(k0) : LocalTw32{};
        const LocalTw32 tw1 = ((k1 >> 8u) != 0u) ? make_local_tw32(k1) : LocalTw32{};
        const LocalTw32 tw2 = ((k2 >> 8u) != 0u) ? make_local_tw32(k2) : LocalTw32{};
        const LocalTw32 tw3 = ((k3 >> 8u) != 0u) ? make_local_tw32(k3) : LocalTw32{};
        const NibblePair* red_p = &kNibbleTbl.entry[0x1Du];
        NEON_PIN_PTR(red_p);
        const uint8x16_t red_lo = vld1q_u8(red_p->lo);
        const uint8x16_t red_hi = vld1q_u8(red_p->hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; nbytes - i >= 16u; i += 16u) {
            uint8x16_t c0_lo = vdupq_n_u8(0u), c0_hi = vdupq_n_u8(0u);
            uint8x16_t c1_lo = vdupq_n_u8(0u), c1_hi = vdupq_n_u8(0u);
            uint8x16_t c2_lo = vdupq_n_u8(0u), c2_hi = vdupq_n_u8(0u);
            uint8x16_t c3_lo = vdupq_n_u8(0u), c3_hi = vdupq_n_u8(0u);
            if (k0 != 0u) {
                neon_gf32_pmull_acc_term(c0_lo, c0_hi, c1_lo, c1_hi, c2_lo, c2_hi, c3_lo, c3_hi,
                                         vld1q_u8(p0[0] + i), vld1q_u8(p0[1] + i),
                                         vld1q_u8(p0[2] + i), vld1q_u8(p0[3] + i), k0, tw0);
            }
            if (k1 != 0u) {
                neon_gf32_pmull_acc_term(c0_lo, c0_hi, c1_lo, c1_hi, c2_lo, c2_hi, c3_lo, c3_hi,
                                         vld1q_u8(p1[0] + i), vld1q_u8(p1[1] + i),
                                         vld1q_u8(p1[2] + i), vld1q_u8(p1[3] + i), k1, tw1);
            }
            if (k2 != 0u) {
                neon_gf32_pmull_acc_term(c0_lo, c0_hi, c1_lo, c1_hi, c2_lo, c2_hi, c3_lo, c3_hi,
                                         vld1q_u8(p2[0] + i), vld1q_u8(p2[1] + i),
                                         vld1q_u8(p2[2] + i), vld1q_u8(p2[3] + i), k2, tw2);
            }
            if (k3 != 0u) {
                neon_gf32_pmull_acc_term(c0_lo, c0_hi, c1_lo, c1_hi, c2_lo, c2_hi, c3_lo, c3_hi,
                                         vld1q_u8(p3[0] + i), vld1q_u8(p3[1] + i),
                                         vld1q_u8(p3[2] + i), vld1q_u8(p3[3] + i), k3, tw3);
            }
            NEON_SCHED_BARRIER();
            vst1q_u8(dp[0] + i, neon_reduce_pmull_p8(c0_lo, c0_hi, red_lo, red_hi, mask_0f));
            vst1q_u8(dp[1] + i, neon_reduce_pmull_p8(c1_lo, c1_hi, red_lo, red_hi, mask_0f));
            vst1q_u8(dp[2] + i, neon_reduce_pmull_p8(c2_lo, c2_hi, red_lo, red_hi, mask_0f));
            vst1q_u8(dp[3] + i, neon_reduce_pmull_p8(c3_lo, c3_hi, red_lo, red_hi, mask_0f));
        }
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

void neon_mac4_rows_gf32(PlaneSlab dst,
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
    if (num_rows == 0u || byte_begin >= byte_end || !neon_slab4_valid(dst) ||
        !neon_slab4_valid(s0) || !neon_slab4_valid(s1) || !neon_slab4_valid(s2) ||
        !neon_slab4_valid(s3) || c0 == nullptr || c1 == nullptr || c2 == nullptr ||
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
        neon_mac4_row_slice_gf32(dp, p0, p1, p2, p3, c0[r], c1[r], c2[r], c3[r], nbytes);
    }
}

void neon_mac4_dual_rows_gf32(PlaneSlab dst,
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
        !neon_slab4_valid(dst) || !neon_slab4_valid(s0) || !neon_slab4_valid(s1) ||
        !neon_slab4_valid(s2) || !neon_slab4_valid(s3) || cL0 == nullptr || cL1 == nullptr ||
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
            neon_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cL0[r], cL1[r], cL2[r], cL3[r], w);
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
            neon_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cR0[r], cR1[r], cR2[r], cR3[r], w);
        }
    }
}

// ============================================================================
// 10. Native ARM64 NEON 1D Element-Wise & Zero-Scratch Evaluators
//     - batch_inv_gf{16,32}: quadratic tower norm + 4x vqtbl4q_u8 GF(2^8) S-box
//       + PMULL.P8 deferred reduction (16 lanes/iter, 0 branches, 0 LUT gathers)
//     - mul_vec_gf32: vld4q_u8 + PMULL.P8 deferred-reduction Karatsuba + vst4q_u8
//     - lch_{fft,ifft}_1d_gf16: hoisted-LUT st>=4 + 4-stage in-register PMULL st=0..3
//     - eval_point_gf{8,16,32} & eval_subcoset_small_gf{8,16,32}: 64B NEON strip folds
// ============================================================================

inline constexpr uint8_t kLocalAlpha2 = local_gf8_mul_slow(kLocalAlpha, kLocalAlpha);

struct LocalInvAnd1dTables {
    alignas(64) uint8_t inv8[256];
    NibblePair alpha_sq;
    NibblePair alpha2_sq;
    NibblePair alpha2pa_sq;
    alignas(16) uint8_t partner_idx[4][16];
    alignas(16) uint8_t ymask[4][16];
    alignas(16) uint8_t dk0[4][16];
    alignas(16) uint8_t dk1[4][16];
    alignas(16) uint8_t dk2[4][16];
    uint16_t diff4[4][16];
};

constexpr NibblePair make_linear_sq_scale_pair(uint8_t c) noexcept {
    NibblePair p{};
    for (uint32_t n = 0u; n < 16u; ++n) {
        const uint8_t b_lo = static_cast<uint8_t>(n);
        const uint8_t b_hi = static_cast<uint8_t>(n << 4u);
        p.lo[n] = local_gf8_mul_slow(c, local_gf8_sq_slow(b_lo));
        p.hi[n] = local_gf8_mul_slow(c, local_gf8_sq_slow(b_hi));
    }
    return p;
}

constexpr LocalInvAnd1dTables make_local_inv_and_1d_tables() noexcept {
    LocalInvAnd1dTables t{};
    t.inv8[0] = 0u;
    for (uint32_t a = 1u; a < 256u; ++a) {
        uint8_t prod = 1u;
        uint8_t base = static_cast<uint8_t>(a);
        uint32_t exp = 254u;
        while (exp != 0u) {
            if ((exp & 1u) != 0u) {
                prod = local_gf8_mul_slow(prod, base);
            }
            base = local_gf8_mul_slow(base, base);
            exp >>= 1u;
        }
        t.inv8[a] = prod;
    }
    t.alpha_sq = make_linear_sq_scale_pair(kLocalAlpha);
    t.alpha2_sq = make_linear_sq_scale_pair(kLocalAlpha2);
    t.alpha2pa_sq = make_linear_sq_scale_pair(static_cast<uint8_t>(kLocalAlpha2 ^ kLocalAlpha));

    for (uint32_t st = 0u; st < 4u; ++st) {
        for (uint32_t e = 0u; e < 16u; ++e) {
            t.partner_idx[st][e] = static_cast<uint8_t>(e ^ (uint32_t{1u} << st));
            t.ymask[st][e] = (((e >> st) & 1u) != 0u) ? 0xFFu : 0x00u;
            const uint32_t blk = e >> (st + 1u);
            uint32_t dlt = 0u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                if (((blk >> b) & 1u) != 0u) {
                    dlt ^= kLocalTower.s_basis[st][st + 1u + b];
                }
            }
            const uint8_t w0 = static_cast<uint8_t>(dlt & 0xFFu);
            const uint8_t w1 = static_cast<uint8_t>((dlt >> 8u) & 0xFFu);
            t.dk0[st][e] = w0;
            t.dk1[st][e] = local_gf8_mul_slow(kLocalAlpha, w1);
            t.dk2[st][e] = static_cast<uint8_t>(w0 ^ w1);
        }
        uint32_t pref = 0u;
        for (uint32_t c = 0u; c < 12u; ++c) {
            pref ^= kLocalTower.s_basis[st][4u + c];
            t.diff4[st][c] = static_cast<uint16_t>(pref);
        }
    }
    return t;
}

alignas(64) static constexpr LocalInvAnd1dTables kLocalInv1d = make_local_inv_and_1d_tables();

constexpr bool verify_local_inv8_table() noexcept {
    if (kLocalInv1d.inv8[0] != 0u || kLocalInv1d.inv8[1] != 1u || kLocalInv1d.inv8[0x53u] != 0x8Cu) {
        return false;
    }
    for (uint32_t a = 1u; a < 256u; ++a) {
        if (local_gf8_mul_slow(static_cast<uint8_t>(a), kLocalInv1d.inv8[a]) != 1u) {
            return false;
        }
    }
    return true;
}
static_assert(verify_local_inv8_table(), "GF(2^8) 0x11D inverse table verification failed");

CHEETAH_FORCE_INLINE void neon_load_deinterleave_u16(const uint8_t* p,
                                                     uint8x16_t& lo,
                                                     uint8x16_t& hi) noexcept {
    const uint8x16_t r0 = vld1q_u8(p);
    const uint8x16_t r1 = vld1q_u8(p + 16u);
#if defined(__AARCH64EB__)
    hi = vuzp1q_u8(r0, r1);
    lo = vuzp2q_u8(r0, r1);
#else
    lo = vuzp1q_u8(r0, r1);
    hi = vuzp2q_u8(r0, r1);
#endif
}

CHEETAH_FORCE_INLINE void neon_store_interleave_u16(uint8_t* p,
                                                    uint8x16_t lo,
                                                    uint8x16_t hi) noexcept {
#if defined(__AARCH64EB__)
    vst1q_u8(p, vzip1q_u8(hi, lo));
    vst1q_u8(p + 16u, vzip2q_u8(hi, lo));
#else
    vst1q_u8(p, vzip1q_u8(lo, hi));
    vst1q_u8(p + 16u, vzip2q_u8(lo, hi));
#endif
}

CHEETAH_FORCE_INLINE void neon_load_deinterleave_u32(const uint8_t* p,
                                                     uint8x16_t& b0,
                                                     uint8x16_t& b1,
                                                     uint8x16_t& b2,
                                                     uint8x16_t& b3) noexcept {
    const uint8x16_t r0 = vld1q_u8(p);
    const uint8x16_t r1 = vld1q_u8(p + 16u);
    const uint8x16_t r2 = vld1q_u8(p + 32u);
    const uint8x16_t r3 = vld1q_u8(p + 48u);
    const uint8x16_t e01 = vuzp1q_u8(r0, r1);
    const uint8x16_t o01 = vuzp2q_u8(r0, r1);
    const uint8x16_t e23 = vuzp1q_u8(r2, r3);
    const uint8x16_t o23 = vuzp2q_u8(r2, r3);
#if defined(__AARCH64EB__)
    b3 = vuzp1q_u8(e01, e23);
    b1 = vuzp2q_u8(e01, e23);
    b2 = vuzp1q_u8(o01, o23);
    b0 = vuzp2q_u8(o01, o23);
#else
    b0 = vuzp1q_u8(e01, e23);
    b2 = vuzp2q_u8(e01, e23);
    b1 = vuzp1q_u8(o01, o23);
    b3 = vuzp2q_u8(o01, o23);
#endif
}

CHEETAH_FORCE_INLINE void neon_store_interleave_u32(uint8_t* p,
                                                    uint8x16_t b0,
                                                    uint8x16_t b1,
                                                    uint8x16_t b2,
                                                    uint8x16_t b3) noexcept {
#if defined(__AARCH64EB__)
    const uint16x8_t p01_lo = vreinterpretq_u16_u8(vzip1q_u8(b3, b2));
    const uint16x8_t p23_lo = vreinterpretq_u16_u8(vzip1q_u8(b1, b0));
    const uint16x8_t p01_hi = vreinterpretq_u16_u8(vzip2q_u8(b3, b2));
    const uint16x8_t p23_hi = vreinterpretq_u16_u8(vzip2q_u8(b1, b0));
#else
    const uint16x8_t p01_lo = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
    const uint16x8_t p23_lo = vreinterpretq_u16_u8(vzip1q_u8(b2, b3));
    const uint16x8_t p01_hi = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
    const uint16x8_t p23_hi = vreinterpretq_u16_u8(vzip2q_u8(b2, b3));
#endif
    vst1q_u8(p + 0u, vreinterpretq_u8_u16(vzip1q_u16(p01_lo, p23_lo)));
    vst1q_u8(p + 16u, vreinterpretq_u8_u16(vzip2q_u16(p01_lo, p23_lo)));
    vst1q_u8(p + 32u, vreinterpretq_u8_u16(vzip1q_u16(p01_hi, p23_hi)));
    vst1q_u8(p + 48u, vreinterpretq_u8_u16(vzip2q_u16(p01_hi, p23_hi)));
}

CHEETAH_FORCE_INLINE void neon_pmull_pair_vec(uint8x16_t a,
                                              uint8x16_t b,
                                              uint8x16_t& out_lo,
                                              uint8x16_t& out_hi) noexcept {
    const poly8x16_t pa = vreinterpretq_p8_u8(a);
    const poly8x16_t pb = vreinterpretq_p8_u8(b);
    out_lo = vreinterpretq_u8_p16(vmull_p8(vget_low_p8(pa), vget_low_p8(pb)));
    out_hi = vreinterpretq_u8_p16(vmull_high_p8(pa, pb));
}

CHEETAH_FORCE_INLINE uint8x16_t neon_var_mul_gf8(uint8x16_t a,
                                                 uint8x16_t b,
                                                 uint8x16_t red_lo,
                                                 uint8x16_t red_hi,
                                                 uint8x16_t mask_0f) noexcept {
    uint8x16_t p_lo, p_hi;
    neon_pmull_pair_vec(a, b, p_lo, p_hi);
    return neon_reduce_pmull_p8(p_lo, p_hi, red_lo, red_hi, mask_0f);
}

// Variable x variable GF(2^16) Karatsuba multiply with deferred mod-0x11D reduction (2 reductions).
CHEETAH_FORCE_INLINE void neon_var_mul_gf16(uint8x16_t a0,
                                            uint8x16_t a1,
                                            uint8x16_t b0,
                                            uint8x16_t b1,
                                            NeonTbl tbl_alpha,
                                            uint8x16_t red_lo,
                                            uint8x16_t red_hi,
                                            uint8x16_t mask_0f,
                                            uint8x16_t& r0,
                                            uint8x16_t& r1) noexcept {
    uint8x16_t p0_lo, p0_hi, p1_lo, p1_hi, p2_lo, p2_hi;
    neon_pmull_pair_vec(a0, b0, p0_lo, p0_hi);
    const uint8x16_t aa1 = neon_gf_mul_vec(a1, tbl_alpha, mask_0f);
    neon_pmull_pair_vec(aa1, b1, p1_lo, p1_hi);
    neon_pmull_pair_vec(veorq_u8(a0, a1), veorq_u8(b0, b1), p2_lo, p2_hi);
    r0 = neon_reduce_pmull_p8(veorq_u8(p0_lo, p1_lo), veorq_u8(p0_hi, p1_hi), red_lo, red_hi,
                              mask_0f);
    r1 = neon_reduce_pmull_p8(veorq_u8(p0_lo, p2_lo), veorq_u8(p0_hi, p2_hi), red_lo, red_hi,
                              mask_0f);
}

struct NeonInv8Banks {
    uint8x16x4_t b0;
    uint8x16x4_t b1;
    uint8x16x4_t b2;
    uint8x16x4_t b3;
};

CHEETAH_FORCE_INLINE NeonInv8Banks neon_load_inv8_banks() noexcept {
    return {
        vld1q_u8_x4(kLocalInv1d.inv8 + 0u),
        vld1q_u8_x4(kLocalInv1d.inv8 + 64u),
        vld1q_u8_x4(kLocalInv1d.inv8 + 128u),
        vld1q_u8_x4(kLocalInv1d.inv8 + 192u),
    };
}

CHEETAH_FORCE_INLINE uint8x16_t neon_inv_gf8_vec(uint8x16_t x,
                                                 const NeonInv8Banks& banks) noexcept {
    const uint8x16_t t0 = vqtbl4q_u8(banks.b0, x);
    const uint8x16_t t1 = vqtbl4q_u8(banks.b1, veorq_u8(x, vdupq_n_u8(0x40u)));
    const uint8x16_t t2 = vqtbl4q_u8(banks.b2, veorq_u8(x, vdupq_n_u8(0x80u)));
    const uint8x16_t t3 = vqtbl4q_u8(banks.b3, veorq_u8(x, vdupq_n_u8(0xC0u)));
    return neon_xor3(veorq_u8(t0, t1), t2, t3);
}

// Low-register variant for GF(2^32) batch inverse: streams one 64-byte `uint8x16x4_t` bank
// at a time from L1d cache (4 bank Q-regs live instead of 16, keeping total loop pressure <= 24/32 Q-regs).
CHEETAH_FORCE_INLINE uint8x16_t neon_inv_gf8_streamed(uint8x16_t x,
                                                      const uint8_t* inv8_base) noexcept {
    const uint8_t* p0 = inv8_base;
    NEON_PIN_PTR(p0);
    uint8x16_t acc = vqtbl4q_u8(vld1q_u8_x4(p0), x);
    NEON_PIN_VEC(acc);
    const uint8_t* p1 = inv8_base + 64u;
    NEON_PIN_PTR(p1);
    acc = veorq_u8(acc, vqtbl4q_u8(vld1q_u8_x4(p1), veorq_u8(x, vdupq_n_u8(0x40u))));
    NEON_PIN_VEC(acc);
    const uint8_t* p2 = inv8_base + 128u;
    NEON_PIN_PTR(p2);
    acc = veorq_u8(acc, vqtbl4q_u8(vld1q_u8_x4(p2), veorq_u8(x, vdupq_n_u8(0x80u))));
    NEON_PIN_VEC(acc);
    const uint8_t* p3 = inv8_base + 192u;
    NEON_PIN_PTR(p3);
    acc = veorq_u8(acc, vqtbl4q_u8(vld1q_u8_x4(p3), veorq_u8(x, vdupq_n_u8(0xC0u))));
    return acc;
}

CHEETAH_FORCE_INLINE void neon_inv_gf16_planes(uint8x16_t a0,
                                               uint8x16_t a1,
                                               const NeonInv8Banks& banks,
                                               NeonTbl tbl_alpha_sq,
                                               uint8x16_t red_lo,
                                               uint8x16_t red_hi,
                                               uint8x16_t mask_0f,
                                               uint8x16_t& r0,
                                               uint8x16_t& r1) noexcept {
    const uint8x16_t d = veorq_u8(a0, a1);
    const uint8x16_t p = neon_var_mul_gf8(a0, d, red_lo, red_hi, mask_0f);
    const uint8x16_t norm = neon_gf_mul_xor_vec(p, a1, tbl_alpha_sq, mask_0f);
    const uint8x16_t n_inv = neon_inv_gf8_vec(norm, banks);
    r0 = neon_var_mul_gf8(d, n_inv, red_lo, red_hi, mask_0f);
    r1 = neon_var_mul_gf8(a1, n_inv, red_lo, red_hi, mask_0f);
}

CHEETAH_FORCE_INLINE void neon_inv_gf16_planes_streamed(uint8x16_t a0,
                                                        uint8x16_t a1,
                                                        const uint8_t* inv8_base,
                                                        NeonTbl tbl_alpha_sq,
                                                        uint8x16_t red_lo,
                                                        uint8x16_t red_hi,
                                                        uint8x16_t mask_0f,
                                                        uint8x16_t& r0,
                                                        uint8x16_t& r1) noexcept {
    const uint8x16_t d = veorq_u8(a0, a1);
    const uint8x16_t p = neon_var_mul_gf8(a0, d, red_lo, red_hi, mask_0f);
    const uint8x16_t norm = neon_gf_mul_xor_vec(p, a1, tbl_alpha_sq, mask_0f);
    const uint8x16_t n_inv = neon_inv_gf8_streamed(norm, inv8_base);
    r0 = neon_var_mul_gf8(d, n_inv, red_lo, red_hi, mask_0f);
    r1 = neon_var_mul_gf8(a1, n_inv, red_lo, red_hi, mask_0f);
}

void neon_batch_inv_gf16(const uint16_t* in, uint16_t* out, size_t n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) {
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonInv8Banks banks = neon_load_inv8_banks();
    const NeonTbl tbl_alpha_sq{vld1q_u8(kLocalInv1d.alpha_sq.lo),
                               vld1q_u8(kLocalInv1d.alpha_sq.hi)};
    const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; n - i >= 16u; i += 16u) {
        uint8x16_t a0, a1, r0, r1;
        neon_load_deinterleave_u16(reinterpret_cast<const uint8_t*>(in + i), a0, a1);
        neon_inv_gf16_planes(a0, a1, banks, tbl_alpha_sq, red_lo, red_hi, mask_0f, r0, r1);
        neon_store_interleave_u16(reinterpret_cast<uint8_t*>(out + i), r0, r1);
    }
    const size_t rem = n - i;
    if (rem > 0u) {
        alignas(16) uint16_t tail[16]{};
        std::memcpy(tail, in + i, rem * sizeof(uint16_t));
        const NeonInv8Banks tbanks = neon_load_inv8_banks();
        const NeonTbl t_alpha_sq{vld1q_u8(kLocalInv1d.alpha_sq.lo),
                                 vld1q_u8(kLocalInv1d.alpha_sq.hi)};
        const uint8x16_t t_red_lo = vld1q_u8(tbl_base[0x1Du].lo);
        const uint8x16_t t_red_hi = vld1q_u8(tbl_base[0x1Du].hi);
        const uint8x16_t t_mask_0f = vdupq_n_u8(0x0Fu);
        uint8x16_t a0, a1, r0, r1;
        neon_load_deinterleave_u16(reinterpret_cast<const uint8_t*>(tail), a0, a1);
        neon_inv_gf16_planes(a0, a1, tbanks, t_alpha_sq, t_red_lo, t_red_hi, t_mask_0f, r0, r1);
        neon_store_interleave_u16(reinterpret_cast<uint8_t*>(tail), r0, r1);
        std::memcpy(out + i, tail, rem * sizeof(uint16_t));
    }
}

CHEETAH_FORCE_INLINE void neon_inv_gf32_planes_streamed(uint8x16_t& b0,
                                                        uint8x16_t& b1,
                                                        uint8x16_t& b2,
                                                        uint8x16_t& b3,
                                                        const uint8_t* inv8_base,
                                                        NeonTbl tbl_alpha,
                                                        NeonTbl tbl_alpha_sq,
                                                        NeonTbl tbl_alpha2_sq,
                                                        NeonTbl tbl_alpha2pa_sq,
                                                        uint8x16_t red_lo,
                                                        uint8x16_t red_hi,
                                                        uint8x16_t mask_0f) noexcept {
    const uint8x16_t d0 = veorq_u8(b0, b2);
    const uint8x16_t d1 = veorq_u8(b1, b3);
    uint8x16_t p0, p1;
    neon_var_mul_gf16(b0, b1, d0, d1, tbl_alpha, red_lo, red_hi, mask_0f, p0, p1);

    const uint8x16_t n0 = neon_gf_mul_xor_vec(p0, b3, tbl_alpha2_sq, mask_0f);
    uint8x16_t n1 = neon_gf_mul_xor_vec(p1, b2, tbl_alpha_sq, mask_0f);
    n1 = neon_gf_mul_xor_vec(n1, b3, tbl_alpha2pa_sq, mask_0f);

    uint8x16_t i0, i1;
    neon_inv_gf16_planes_streamed(n0, n1, inv8_base, tbl_alpha_sq, red_lo, red_hi, mask_0f, i0, i1);

    // R0 = D * I, R1 = A1 * I (share ai1 = alpha * i1 and si = i0 ^ i1 across both GF16 products).
    const uint8x16_t ai1 = neon_gf_mul_vec(i1, tbl_alpha, mask_0f);
    const uint8x16_t si = veorq_u8(i0, i1);
    {
        uint8x16_t m0_lo, m0_hi, m1_lo, m1_hi, m2_lo, m2_hi;
        neon_pmull_pair_vec(d0, i0, m0_lo, m0_hi);
        neon_pmull_pair_vec(d1, ai1, m1_lo, m1_hi);
        neon_pmull_pair_vec(veorq_u8(d0, d1), si, m2_lo, m2_hi);
        b0 = neon_reduce_pmull_p8(veorq_u8(m0_lo, m1_lo), veorq_u8(m0_hi, m1_hi), red_lo, red_hi,
                                  mask_0f);
        b1 = neon_reduce_pmull_p8(veorq_u8(m0_lo, m2_lo), veorq_u8(m0_hi, m2_hi), red_lo, red_hi,
                                  mask_0f);
    }
    NEON_PIN_VEC(b0);
    NEON_PIN_VEC(b1);
    {
        uint8x16_t m0_lo, m0_hi, m1_lo, m1_hi, m2_lo, m2_hi;
        neon_pmull_pair_vec(b2, i0, m0_lo, m0_hi);
        neon_pmull_pair_vec(b3, ai1, m1_lo, m1_hi);
        neon_pmull_pair_vec(veorq_u8(b2, b3), si, m2_lo, m2_hi);
        b2 = neon_reduce_pmull_p8(veorq_u8(m0_lo, m1_lo), veorq_u8(m0_hi, m1_hi), red_lo, red_hi,
                                  mask_0f);
        b3 = neon_reduce_pmull_p8(veorq_u8(m0_lo, m2_lo), veorq_u8(m0_hi, m2_hi), red_lo, red_hi,
                                  mask_0f);
    }
}

void neon_batch_inv_gf32(const uint32_t* in, uint32_t* out, size_t n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) {
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const uint8_t* inv8_base = kLocalInv1d.inv8;
    const NeonTbl tbl_alpha = neon_load_tbl(tbl_base, kLocalAlpha);
    const NeonTbl tbl_alpha_sq{vld1q_u8(kLocalInv1d.alpha_sq.lo),
                               vld1q_u8(kLocalInv1d.alpha_sq.hi)};
    const NeonTbl tbl_alpha2_sq{vld1q_u8(kLocalInv1d.alpha2_sq.lo),
                                vld1q_u8(kLocalInv1d.alpha2_sq.hi)};
    const NeonTbl tbl_alpha2pa_sq{vld1q_u8(kLocalInv1d.alpha2pa_sq.lo),
                                  vld1q_u8(kLocalInv1d.alpha2pa_sq.hi)};
    const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; n - i >= 16u; i += 16u) {
        uint8x16_t b0, b1, b2, b3;
        neon_load_deinterleave_u32(reinterpret_cast<const uint8_t*>(in + i), b0, b1, b2, b3);
        neon_inv_gf32_planes_streamed(b0, b1, b2, b3, inv8_base, tbl_alpha, tbl_alpha_sq,
                                      tbl_alpha2_sq, tbl_alpha2pa_sq, red_lo, red_hi, mask_0f);
        neon_store_interleave_u32(reinterpret_cast<uint8_t*>(out + i), b0, b1, b2, b3);
    }
    const size_t rem = n - i;
    if (rem > 0u) {
        alignas(16) uint32_t tail[16]{};
        std::memcpy(tail, in + i, rem * sizeof(uint32_t));
        uint8x16_t b0, b1, b2, b3;
        neon_load_deinterleave_u32(reinterpret_cast<const uint8_t*>(tail), b0, b1, b2, b3);
        neon_inv_gf32_planes_streamed(b0, b1, b2, b3, inv8_base, tbl_alpha, tbl_alpha_sq,
                                      tbl_alpha2_sq, tbl_alpha2pa_sq, red_lo, red_hi, mask_0f);
        neon_store_interleave_u32(reinterpret_cast<uint8_t*>(tail), b0, b1, b2, b3);
        std::memcpy(out + i, tail, rem * sizeof(uint32_t));
    }
}

CHEETAH_FORCE_INLINE void neon_mul_vec_gf32_planes(uint8x16_t& a0,
                                                   uint8x16_t& a1,
                                                   uint8x16_t& a2,
                                                   uint8x16_t& a3,
                                                   uint8x16_t b0,
                                                   uint8x16_t b1,
                                                   uint8x16_t b2,
                                                   uint8x16_t b3,
                                                   NeonTbl tbl_alpha,
                                                   NeonTbl tbl_alpha2,
                                                   uint8x16_t red_lo,
                                                   uint8x16_t red_hi,
                                                   uint8x16_t mask_0f) noexcept {
    uint8x16_t p00, p01, q0, q1, s0, s1;
    neon_var_mul_gf16(a0, a1, b0, b1, tbl_alpha, red_lo, red_hi, mask_0f, p00, p01);
    neon_var_mul_gf16(a2, a3, b2, b3, tbl_alpha, red_lo, red_hi, mask_0f, q0, q1);
    neon_var_mul_gf16(veorq_u8(a0, a2), veorq_u8(a1, a3), veorq_u8(b0, b2), veorq_u8(b1, b3),
                      tbl_alpha, red_lo, red_hi, mask_0f, s0, s1);
    // beta * (q0 + q1 u) = alpha^2 * q1 + alpha * (q0 ^ q1) u
    a0 = neon_gf_mul_xor_vec(p00, q1, tbl_alpha2, mask_0f);
    a1 = neon_gf_mul_xor_vec(p01, veorq_u8(q0, q1), tbl_alpha, mask_0f);
    a2 = veorq_u8(p00, s0);
    a3 = veorq_u8(p01, s1);
}

void neon_mul_vec_gf32(uint32_t* dst, const uint32_t* a, const uint32_t* b, size_t n) noexcept {
    if (n == 0u || dst == nullptr || a == nullptr || b == nullptr) {
        return;
    }
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const NeonTbl tbl_alpha = neon_load_tbl(tbl_base, kLocalAlpha);
    const NeonTbl tbl_alpha2 = neon_load_tbl(tbl_base, kLocalAlpha2);
    const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);

    size_t i = 0u;
    for (; n - i >= 16u; i += 16u) {
        uint8x16_t a0, a1, a2, a3, b0, b1, b2, b3;
        neon_load_deinterleave_u32(reinterpret_cast<const uint8_t*>(a + i), a0, a1, a2, a3);
        neon_load_deinterleave_u32(reinterpret_cast<const uint8_t*>(b + i), b0, b1, b2, b3);
        neon_mul_vec_gf32_planes(a0, a1, a2, a3, b0, b1, b2, b3, tbl_alpha, tbl_alpha2, red_lo,
                                 red_hi, mask_0f);
        neon_store_interleave_u32(reinterpret_cast<uint8_t*>(dst + i), a0, a1, a2, a3);
    }
    const size_t rem = n - i;
    if (rem > 0u) {
        alignas(16) uint32_t ta[16]{};
        alignas(16) uint32_t tb[16]{};
        std::memcpy(ta, a + i, rem * sizeof(uint32_t));
        std::memcpy(tb, b + i, rem * sizeof(uint32_t));
        uint8x16_t a0, a1, a2, a3, b0, b1, b2, b3;
        neon_load_deinterleave_u32(reinterpret_cast<const uint8_t*>(ta), a0, a1, a2, a3);
        neon_load_deinterleave_u32(reinterpret_cast<const uint8_t*>(tb), b0, b1, b2, b3);
        neon_mul_vec_gf32_planes(a0, a1, a2, a3, b0, b1, b2, b3, tbl_alpha, tbl_alpha2, red_lo,
                                 red_hi, mask_0f);
        neon_store_interleave_u32(reinterpret_cast<uint8_t*>(ta), a0, a1, a2, a3);
        std::memcpy(dst + i, ta, rem * sizeof(uint32_t));
    }
}

// 1D interleaved GF(2^16) LCH-FFT / IFFT (16 elements per register pair).
template <uint32_t St>
CHEETAH_FORCE_INLINE void neon_lch1d_small_fwd_stage(uint8x16_t& v0,
                                                     uint8x16_t& v1,
                                                     uint16_t wbase,
                                                     uint8x16_t red_lo,
                                                     uint8x16_t red_hi,
                                                     uint8x16_t mask_0f) noexcept {
    const uint8x16_t idx = vld1q_u8(kLocalInv1d.partner_idx[St]);
    const uint8x16_t ym = vld1q_u8(kLocalInv1d.ymask[St]);
    const LocalTw16 twb = make_local_tw16(wbase);
    const uint8x16_t wk0 = veorq_u8(vdupq_n_u8(twb.k0), vld1q_u8(kLocalInv1d.dk0[St]));
    const uint8x16_t wk1 = veorq_u8(vdupq_n_u8(twb.k1), vld1q_u8(kLocalInv1d.dk1[St]));
    const uint8x16_t wk2 = veorq_u8(vdupq_n_u8(twb.k2), vld1q_u8(kLocalInv1d.dk2[St]));
    const uint8x16_t p0 = vqtbl1q_u8(v0, idx);
    const uint8x16_t p1 = vqtbl1q_u8(v1, idx);
    const uint8x16_t y0 = vbslq_u8(ym, v0, p0);
    const uint8x16_t y1 = vbslq_u8(ym, v1, p1);
    uint8x16_t m0_lo, m0_hi, m1_lo, m1_hi, m2_lo, m2_hi;
    neon_pmull_pair_vec(y0, wk0, m0_lo, m0_hi);
    neon_pmull_pair_vec(y1, wk1, m1_lo, m1_hi);
    neon_pmull_pair_vec(veorq_u8(y0, y1), wk2, m2_lo, m2_hi);
    const uint8x16_t t0 =
        neon_reduce_pmull_p8(veorq_u8(m0_lo, m1_lo), veorq_u8(m0_hi, m1_hi), red_lo, red_hi, mask_0f);
    const uint8x16_t t1 =
        neon_reduce_pmull_p8(veorq_u8(m0_lo, m2_lo), veorq_u8(m0_hi, m2_hi), red_lo, red_hi, mask_0f);
    v0 = neon_xor3(v0, t0, vandq_u8(p0, ym));
    v1 = neon_xor3(v1, t1, vandq_u8(p1, ym));
}

template <uint32_t St>
CHEETAH_FORCE_INLINE void neon_lch1d_small_inv_stage(uint8x16_t& v0,
                                                     uint8x16_t& v1,
                                                     uint16_t wbase,
                                                     uint8x16_t red_lo,
                                                     uint8x16_t red_hi,
                                                     uint8x16_t mask_0f) noexcept {
    const uint8x16_t idx = vld1q_u8(kLocalInv1d.partner_idx[St]);
    const uint8x16_t ym = vld1q_u8(kLocalInv1d.ymask[St]);
    const LocalTw16 twb = make_local_tw16(wbase);
    const uint8x16_t wk0 = veorq_u8(vdupq_n_u8(twb.k0), vld1q_u8(kLocalInv1d.dk0[St]));
    const uint8x16_t wk1 = veorq_u8(vdupq_n_u8(twb.k1), vld1q_u8(kLocalInv1d.dk1[St]));
    const uint8x16_t wk2 = veorq_u8(vdupq_n_u8(twb.k2), vld1q_u8(kLocalInv1d.dk2[St]));
    const uint8x16_t p0 = vqtbl1q_u8(v0, idx);
    const uint8x16_t p1 = vqtbl1q_u8(v1, idx);
    const uint8x16_t s0 = veorq_u8(v0, p0);
    const uint8x16_t s1 = veorq_u8(v1, p1);
    uint8x16_t m0_lo, m0_hi, m1_lo, m1_hi, m2_lo, m2_hi;
    neon_pmull_pair_vec(s0, wk0, m0_lo, m0_hi);
    neon_pmull_pair_vec(s1, wk1, m1_lo, m1_hi);
    neon_pmull_pair_vec(veorq_u8(s0, s1), wk2, m2_lo, m2_hi);
    const uint8x16_t t0 =
        neon_reduce_pmull_p8(veorq_u8(m0_lo, m1_lo), veorq_u8(m0_hi, m1_hi), red_lo, red_hi, mask_0f);
    const uint8x16_t t1 =
        neon_reduce_pmull_p8(veorq_u8(m0_lo, m2_lo), veorq_u8(m0_hi, m2_hi), red_lo, red_hi, mask_0f);
    v0 = veorq_u8(v0, vbslq_u8(ym, p0, t0));
    v1 = veorq_u8(v1, vbslq_u8(ym, p1, t1));
}

CHEETAH_NOINLINE void neon_lch1d_large_stage(uint16_t* data,
                                             uint32_t n,
                                             uint32_t st,
                                             uint16_t shift,
                                             bool inverse) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t step = half << 1u;
    uint32_t del[kLocalFftDim];
    init_ctz_deltas(st, st + 1u, del);
    uint16_t tw = static_cast<uint16_t>(eval_s_32(st, shift));
    for (uint32_t g = 0u, base = 0u; base < n; ++g, base += step) {
        if (g > 0u) {
            tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(del[ctz32_local(g)]));
        }
        uint8_t* xp = reinterpret_cast<uint8_t*>(data + base);
        uint8_t* yp = reinterpret_cast<uint8_t*>(data + base + half);
        const size_t half_bytes = static_cast<size_t>(half) * sizeof(uint16_t);
        if (tw == 0u) {
            neon_xor_buf(yp, xp, half_bytes);
            continue;
        }
        if (local_gf16_hi(tw) == 0u) {
            if (!inverse) {
                neon_bfly_r2_fwd_gf8(xp, yp, local_gf16_lo(tw), half_bytes);
            } else {
                neon_bfly_r2_inv_gf8(xp, yp, local_gf16_lo(tw), half_bytes);
            }
            continue;
        }
        const NeonTw16Tbl tt = neon_load_tw16(tbl_base, make_local_tw16(tw));
        if (!inverse) {
            for (size_t off = 0u; off < half_bytes; off += 32u) {
                uint8x16_t x0, x1, y0, y1;
                neon_load_deinterleave_u16(xp + off, x0, x1);
                neon_load_deinterleave_u16(yp + off, y0, y1);
                neon_gf16_mac_hoisted(x0, x1, y0, y1, tt, mask_0f);
                y0 = veorq_u8(y0, x0);
                y1 = veorq_u8(y1, x1);
                neon_store_interleave_u16(xp + off, x0, x1);
                neon_store_interleave_u16(yp + off, y0, y1);
            }
        } else {
            for (size_t off = 0u; off < half_bytes; off += 32u) {
                uint8x16_t x0, x1, y0_in, y1_in;
                neon_load_deinterleave_u16(xp + off, x0, x1);
                neon_load_deinterleave_u16(yp + off, y0_in, y1_in);
                const uint8x16_t y0 = veorq_u8(y0_in, x0);
                const uint8x16_t y1 = veorq_u8(y1_in, x1);
                neon_store_interleave_u16(yp + off, y0, y1);
                neon_gf16_mac_hoisted(x0, x1, y0, y1, tt, mask_0f);
                neon_store_interleave_u16(xp + off, x0, x1);
            }
        }
    }
}

CHEETAH_NOINLINE void neon_lch1d_small_stages(uint16_t* data,
                                              uint32_t n,
                                              uint16_t shift,
                                              bool inverse) noexcept {
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
    const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    uint16_t wb[4];
    for (uint32_t st = 0u; st < 4u; ++st) {
        wb[st] = static_cast<uint16_t>(eval_s_32(st, shift));
    }
    const uint32_t nblk = n >> 4u;
    for (uint32_t k = 0u; k < nblk; ++k) {
        if (k > 0u) {
            const uint32_t c = ctz32_local(k);
            for (uint32_t st = 0u; st < 4u; ++st) {
                wb[st] = static_cast<uint16_t>(wb[st] ^ kLocalInv1d.diff4[st][c]);
            }
        }
        uint8_t* p = reinterpret_cast<uint8_t*>(data + (static_cast<size_t>(k) << 4u));
        uint8x16_t v0, v1;
        neon_load_deinterleave_u16(p, v0, v1);
        if (!inverse) {
            neon_lch1d_small_fwd_stage<3u>(v0, v1, wb[3], red_lo, red_hi, mask_0f);
            NEON_PIN_VEC(v0);
            NEON_PIN_VEC(v1);
            neon_lch1d_small_fwd_stage<2u>(v0, v1, wb[2], red_lo, red_hi, mask_0f);
            NEON_PIN_VEC(v0);
            NEON_PIN_VEC(v1);
            neon_lch1d_small_fwd_stage<1u>(v0, v1, wb[1], red_lo, red_hi, mask_0f);
            NEON_PIN_VEC(v0);
            NEON_PIN_VEC(v1);
            neon_lch1d_small_fwd_stage<0u>(v0, v1, wb[0], red_lo, red_hi, mask_0f);
        } else {
            neon_lch1d_small_inv_stage<0u>(v0, v1, wb[0], red_lo, red_hi, mask_0f);
            NEON_PIN_VEC(v0);
            NEON_PIN_VEC(v1);
            neon_lch1d_small_inv_stage<1u>(v0, v1, wb[1], red_lo, red_hi, mask_0f);
            NEON_PIN_VEC(v0);
            NEON_PIN_VEC(v1);
            neon_lch1d_small_inv_stage<2u>(v0, v1, wb[2], red_lo, red_hi, mask_0f);
            NEON_PIN_VEC(v0);
            NEON_PIN_VEC(v1);
            neon_lch1d_small_inv_stage<3u>(v0, v1, wb[3], red_lo, red_hi, mask_0f);
        }
        neon_store_interleave_u16(p, v0, v1);
    }
}

void neon_lch_fft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept {
    if (data == nullptr || log_n == 0u || log_n > 16u) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n < 4u) {
        const NibblePair* tbl_base = kNibbleTbl.entry;
        const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
        const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        alignas(16) uint16_t pad[16]{};
        std::memcpy(pad, data, static_cast<size_t>(n) * sizeof(uint16_t));
        uint8x16_t v0, v1;
        neon_load_deinterleave_u16(reinterpret_cast<const uint8_t*>(pad), v0, v1);
        if (log_n >= 3u) {
            neon_lch1d_small_fwd_stage<2u>(v0, v1, static_cast<uint16_t>(eval_s_32(2u, shift)),
                                           red_lo, red_hi, mask_0f);
        }
        if (log_n >= 2u) {
            neon_lch1d_small_fwd_stage<1u>(v0, v1, static_cast<uint16_t>(eval_s_32(1u, shift)),
                                           red_lo, red_hi, mask_0f);
        }
        neon_lch1d_small_fwd_stage<0u>(v0, v1, static_cast<uint16_t>(eval_s_32(0u, shift)), red_lo,
                                       red_hi, mask_0f);
        neon_store_interleave_u16(reinterpret_cast<uint8_t*>(pad), v0, v1);
        std::memcpy(data, pad, static_cast<size_t>(n) * sizeof(uint16_t));
        return;
    }
    for (uint32_t st = log_n - 1u; st >= 4u; --st) {
        neon_lch1d_large_stage(data, n, st, shift, false);
    }
    neon_lch1d_small_stages(data, n, shift, false);
}

void neon_lch_ifft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept {
    if (data == nullptr || log_n == 0u || log_n > 16u) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    if (log_n < 4u) {
        const NibblePair* tbl_base = kNibbleTbl.entry;
        const uint8x16_t red_lo = vld1q_u8(tbl_base[0x1Du].lo);
        const uint8x16_t red_hi = vld1q_u8(tbl_base[0x1Du].hi);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        alignas(16) uint16_t pad[16]{};
        std::memcpy(pad, data, static_cast<size_t>(n) * sizeof(uint16_t));
        uint8x16_t v0, v1;
        neon_load_deinterleave_u16(reinterpret_cast<const uint8_t*>(pad), v0, v1);
        neon_lch1d_small_inv_stage<0u>(v0, v1, static_cast<uint16_t>(eval_s_32(0u, shift)), red_lo,
                                       red_hi, mask_0f);
        if (log_n >= 2u) {
            neon_lch1d_small_inv_stage<1u>(v0, v1, static_cast<uint16_t>(eval_s_32(1u, shift)),
                                           red_lo, red_hi, mask_0f);
        }
        if (log_n >= 3u) {
            neon_lch1d_small_inv_stage<2u>(v0, v1, static_cast<uint16_t>(eval_s_32(2u, shift)),
                                           red_lo, red_hi, mask_0f);
        }
        neon_store_interleave_u16(reinterpret_cast<uint8_t*>(pad), v0, v1);
        std::memcpy(data, pad, static_cast<size_t>(n) * sizeof(uint16_t));
        return;
    }
    neon_lch1d_small_stages(data, n, shift, true);
    for (uint32_t st = 4u; st < log_n; ++st) {
        neon_lch1d_large_stage(data, n, st, shift, true);
    }
}

// --- 10b. Zero-Scratch Strided Single-Point & <= 16-Row Subcoset Evaluators ---

inline constexpr size_t kNeonEvalStripBytes = 64u;

CHEETAH_FORCE_INLINE bool neon_slab2_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

CHEETAH_FORCE_INLINE bool neon_slab2_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}

CHEETAH_FORCE_INLINE void neon_combine_lr_gf8(uint8_t* out,
                                              const uint8_t* a,
                                              const uint8_t* b,
                                              uint8_t w,
                                              size_t len) noexcept {
    neon_r2_lo_only_oop_gf8(out, a, b, w, len);
}

CHEETAH_FORCE_INLINE void neon_combine_lr_gf16(uint8_t* o0,
                                               uint8_t* o1,
                                               const uint8_t* a0,
                                               const uint8_t* a1,
                                               const uint8_t* b0,
                                               const uint8_t* b1,
                                               uint16_t w,
                                               size_t len) noexcept {
    neon_r2_lo_only_oop_gf16(o0, o1, a0, a1, b0, b1, w, len);
}

CHEETAH_FORCE_INLINE void neon_combine_lr_gf32(uint8_t* const out[4],
                                               const uint8_t* const a[4],
                                               const uint8_t* const b[4],
                                               uint32_t w,
                                               size_t len) noexcept {
    if (len == 0u) return;
    if (w == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) safe_copy(out[q], a[q], len);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (uint32_t q = 0u; q < 4u; ++q) neon_r2_lo_only_oop_gf8(out[q], a[q], b[q], w8, len);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        neon_r2_lo_only_oop_gf16(out[0], out[1], a[0], a[1], b[0], b[1], w16, len);
        neon_r2_lo_only_oop_gf16(out[2], out[3], a[2], a[3], b[2], b[3], w16, len);
        return;
    }
    const PlaneSlab dst_s{{out[0], out[1], out[2], out[3]}, 0u};
    const NibblePair* tbl_base = kNibbleTbl.entry;
    const LocalTw32 tw = make_local_tw32(w);
    size_t i = 0u;
    if (len >= 16u) {
        const NeonTw16Tbl tm0 = neon_load_tw16(tbl_base, tw.m0);
        const NeonTw16Tbl tm1 = neon_load_tw16(tbl_base, tw.m1);
        const NeonTw16Tbl tm2 = neon_load_tw16(tbl_base, tw.m2);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; len - i >= 16u; i += 16u) {
            const uint8x16_t h0 = vld1q_u8(b[0] + i);
            const uint8x16_t h1 = vld1q_u8(b[1] + i);
            const uint8x16_t h2 = vld1q_u8(b[2] + i);
            const uint8x16_t h3 = vld1q_u8(b[3] + i);
            uint8x16_t p0_0, p0_1;
            neon_gf16_mul_hoisted(h0, h1, tm0, mask_0f, p0_0, p0_1);
            uint8x16_t c0 = p0_0, c1 = p0_1, c2 = p0_0, c3 = p0_1;
            neon_gf16_mac_hoisted(c0, c1, h2, h3, tm1, mask_0f);
            vst1q_u8(dst_s.p[0] + i, veorq_u8(vld1q_u8(a[0] + i), c0));
            vst1q_u8(dst_s.p[1] + i, veorq_u8(vld1q_u8(a[1] + i), c1));
            neon_gf16_mac_hoisted(c2, c3, veorq_u8(h0, h2), veorq_u8(h1, h3), tm2, mask_0f);
            vst1q_u8(dst_s.p[2] + i, veorq_u8(vld1q_u8(a[2] + i), c2));
            vst1q_u8(dst_s.p[3] + i, veorq_u8(vld1q_u8(a[3] + i), c3));
        }
    }
    for (; i < len; ++i) {
        const uint32_t lv = local_gf32_pack4(a[0][i], a[1][i], a[2][i], a[3][i]);
        const uint32_t hv = local_gf32_pack4(b[0][i], b[1][i], b[2][i], b[3][i]);
        const uint32_t r = lv ^ gf32_mul_lut(hv, w);
        out[0][i] = static_cast<uint8_t>(r & 0xFFu);
        out[1][i] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
        out[2][i] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
        out[3][i] = static_cast<uint8_t>(r >> 24u);
    }
}

CHEETAH_NOINLINE void neon_r4_leaf_gf8(uint8_t* out,
                                       const uint8_t* r0,
                                       const uint8_t* r1,
                                       const uint8_t* r2,
                                       const uint8_t* r3,
                                       uint8_t w0,
                                       uint8_t w1,
                                       size_t len) noexcept {
    const uint8_t w01 = gf8_mul_lut(w0, w1);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (len >= 16u) {
        const NeonTbl t0 = neon_load_tbl(tbl_base, w0);
        const NeonTbl t1 = neon_load_tbl(tbl_base, w1);
        const NeonTbl t01 = neon_load_tbl(tbl_base, w01);
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; len - i >= 16u; i += 16u) {
            uint8x16_t acc = vld1q_u8(r0 + i);
            if (w0 == 1u) acc = veorq_u8(acc, vld1q_u8(r1 + i));
            else if (w0 != 0u) acc = neon_gf_mul_xor_vec(acc, vld1q_u8(r1 + i), t0, mask_0f);
            if (w1 == 1u) acc = veorq_u8(acc, vld1q_u8(r2 + i));
            else if (w1 != 0u) acc = neon_gf_mul_xor_vec(acc, vld1q_u8(r2 + i), t1, mask_0f);
            if (w01 == 1u) acc = veorq_u8(acc, vld1q_u8(r3 + i));
            else if (w01 != 0u) acc = neon_gf_mul_xor_vec(acc, vld1q_u8(r3 + i), t01, mask_0f);
            vst1q_u8(out + i, acc);
        }
    }
    for (; i < len; ++i) {
        uint8_t v = r0[i];
        if (w0 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w0, r1[i]));
        if (w1 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w1, r2[i]));
        if (w01 != 0u) v = static_cast<uint8_t>(v ^ gf8_mul_lut(w01, r3[i]));
        out[i] = v;
    }
}

CHEETAH_NOINLINE void neon_r4_leaf_gf16(uint8_t* o0,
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
    if (((w0 | w1) >> 8u) == 0u) {
        const uint8_t w0_8 = static_cast<uint8_t>(w0);
        const uint8_t w1_8 = static_cast<uint8_t>(w1);
        neon_r4_leaf_gf8(o0, src.p[0] + o_r0, src.p[0] + o_r1, src.p[0] + o_r2, src.p[0] + o_r3,
                         w0_8, w1_8, len);
        neon_r4_leaf_gf8(o1, src.p[1] + o_r0, src.p[1] + o_r1, src.p[1] + o_r2, src.p[1] + o_r3,
                         w0_8, w1_8, len);
        return;
    }
    const uint16_t w01 = gf16_mul_lut(w0, w1);
    const NibblePair* tbl_base = kNibbleTbl.entry;
    size_t i = 0u;
    if (len >= 16u) {
        const NeonTw16Tbl t0 = neon_load_tw16(tbl_base, make_local_tw16(w0));
        const NeonTw16Tbl t1 = neon_load_tw16(tbl_base, make_local_tw16(w1));
        const NeonTw16Tbl t01 = neon_load_tw16(tbl_base, make_local_tw16(w01));
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        for (; len - i >= 16u; i += 16u) {
            uint8x16_t a0 = vld1q_u8(src.p[0] + o_r0 + i);
            uint8x16_t a1 = vld1q_u8(src.p[1] + o_r0 + i);
            if (w0 != 0u) {
                neon_gf16_mac_hoisted(a0, a1, vld1q_u8(src.p[0] + o_r1 + i),
                                      vld1q_u8(src.p[1] + o_r1 + i), t0, mask_0f);
            }
            if (w1 != 0u) {
                neon_gf16_mac_hoisted(a0, a1, vld1q_u8(src.p[0] + o_r2 + i),
                                      vld1q_u8(src.p[1] + o_r2 + i), t1, mask_0f);
            }
            if (w01 != 0u) {
                neon_gf16_mac_hoisted(a0, a1, vld1q_u8(src.p[0] + o_r3 + i),
                                      vld1q_u8(src.p[1] + o_r3 + i), t01, mask_0f);
            }
            vst1q_u8(o0 + i, a0);
            vst1q_u8(o1 + i, a1);
        }
    }
    for (; i < len; ++i) {
        uint16_t v = local_gf16_pack(src.p[0][o_r0 + i], src.p[1][o_r0 + i]);
        if (w0 != 0u) {
            v = static_cast<uint16_t>(
                v ^ gf16_mul_lut(local_gf16_pack(src.p[0][o_r1 + i], src.p[1][o_r1 + i]), w0));
        }
        if (w1 != 0u) {
            v = static_cast<uint16_t>(
                v ^ gf16_mul_lut(local_gf16_pack(src.p[0][o_r2 + i], src.p[1][o_r2 + i]), w1));
        }
        if (w01 != 0u) {
            v = static_cast<uint16_t>(
                v ^ gf16_mul_lut(local_gf16_pack(src.p[0][o_r3 + i], src.p[1][o_r3 + i]), w01));
        }
        o0[i] = local_gf16_lo(v);
        o1[i] = local_gf16_hi(v);
    }
}

CHEETAH_FORCE_INLINE void neon_r4_leaf_gf32(uint8_t* const out[4],
                                            const ConstPlaneSlab& src,
                                            uint32_t row_base,
                                            uint32_t w0,
                                            uint32_t w1,
                                            size_t sb,
                                            size_t len) noexcept {
    const size_t o0 = static_cast<size_t>(row_base + 0u) * src.row_stride + sb;
    const size_t o1 = static_cast<size_t>(row_base + 1u) * src.row_stride + sb;
    const size_t o2 = static_cast<size_t>(row_base + 2u) * src.row_stride + sb;
    const size_t o3 = static_cast<size_t>(row_base + 3u) * src.row_stride + sb;
    const uint8_t* const p0[4] = {src.p[0] + o0, src.p[1] + o0, src.p[2] + o0, src.p[3] + o0};
    const uint8_t* const p1[4] = {src.p[0] + o1, src.p[1] + o1, src.p[2] + o1, src.p[3] + o1};
    const uint8_t* const p2[4] = {src.p[0] + o2, src.p[1] + o2, src.p[2] + o2, src.p[3] + o2};
    const uint8_t* const p3[4] = {src.p[0] + o3, src.p[1] + o3, src.p[2] + o3, src.p[3] + o3};
    neon_mac4_row_slice_gf32(out, p0, p1, p2, p3, 1u, w0, w1, gf32_mul_lut(w0, w1), len);
}

void neon_fold_r4_groups_gf8(uint8_t stk[22][kNeonEvalStripBytes],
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
    alignas(32) uint8_t cur[kNeonEvalStripBytes];
    alignas(32) uint8_t tmp[kNeonEvalStripBytes];
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t rb = row_start + (g << 2u);
        const uint8_t* r0 = src + static_cast<size_t>(rb + 0u) * src_stride + sb;
        const uint8_t* r1 = src + static_cast<size_t>(rb + 1u) * src_stride + sb;
        const uint8_t* r2 = src + static_cast<size_t>(rb + 2u) * src_stride + sb;
        const uint8_t* r3 = src + static_cast<size_t>(rb + 3u) * src_stride + sb;
        uint8_t* leaf_dst = (write_out && dim == 2u) ? out : cur;
        neon_r4_leaf_gf8(leaf_dst, r0, r1, r2, r3, tw[0], tw[1], len);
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
            neon_combine_lr_gf8(dst_p, stk[lv - 2u], cur, tw[lv], len);
            if (!is_final) std::memcpy(cur, tmp, len);
            gg >>= 1u;
            lv = next_lv;
        }
        if (lv < dim) {
            std::memcpy(stk[lv - 2u], cur, len);
        }
    }
}

void neon_fold_pow2_strip_gf8(uint8_t stk[22][kNeonEvalStripBytes],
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
        neon_combine_lr_gf8(out, src + static_cast<size_t>(row_start) * src_stride + sb,
                            src + static_cast<size_t>(row_start + 1u) * src_stride + sb, tw[0],
                            len);
        return;
    }
    neon_fold_r4_groups_gf8(stk, out, src, src_stride, row_start, uint32_t{1u} << (dim - 2u), dim,
                            true, tw, sb, len);
}

void neon_fold_r4_groups_gf16(uint8_t stk[22][2][kNeonEvalStripBytes],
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
    alignas(32) uint8_t cur[2][kNeonEvalStripBytes];
    alignas(32) uint8_t tmp[2][kNeonEvalStripBytes];
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t rb = row_start + (g << 2u);
        const bool direct = write_out && (dim == 2u);
        neon_r4_leaf_gf16(direct ? out0 : cur[0], direct ? out1 : cur[1], src, rb, tw[0], tw[1], sb,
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
            neon_combine_lr_gf16(is_final ? out0 : tmp[0], is_final ? out1 : tmp[1],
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

void neon_fold_pow2_strip_gf16(uint8_t stk[22][2][kNeonEvalStripBytes],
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
        neon_combine_lr_gf16(out0, out1, src.p[0] + o0, src.p[1] + o0, src.p[0] + o1, src.p[1] + o1,
                             tw[0], len);
        return;
    }
    neon_fold_r4_groups_gf16(stk, out0, out1, src, row_start, uint32_t{1u} << (dim - 2u), dim, true,
                             tw, sb, len);
}

void neon_fold_r4_groups_gf32(uint8_t stk[22][4][kNeonEvalStripBytes],
                              uint8_t* const out[4],
                              const ConstPlaneSlab& src,
                              uint32_t row_start,
                              uint32_t num_groups,
                              uint32_t dim,
                              bool write_out,
                              const uint32_t* tw,
                              size_t sb,
                              size_t len) noexcept {
    alignas(32) uint8_t cur[4][kNeonEvalStripBytes];
    alignas(32) uint8_t tmp[4][kNeonEvalStripBytes];
    uint8_t* const pcur[4] = {cur[0], cur[1], cur[2], cur[3]};
    uint8_t* const ptmp[4] = {tmp[0], tmp[1], tmp[2], tmp[3]};
    const uint8_t* const ccur[4] = {cur[0], cur[1], cur[2], cur[3]};
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t rb = row_start + (g << 2u);
        const bool direct = write_out && (dim == 2u);
        neon_r4_leaf_gf32(direct ? out : pcur, src, rb, tw[0], tw[1], sb, len);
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
            neon_combine_lr_gf32(is_final ? out : ptmp, pstk, ccur, tw[lv], len);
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

void neon_fold_pow2_strip_gf32(uint8_t stk[22][4][kNeonEvalStripBytes],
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
        neon_combine_lr_gf32(out, p0, p1, tw[0], len);
        return;
    }
    neon_fold_r4_groups_gf32(stk, out, src, row_start, uint32_t{1u} << (dim - 2u), dim, true, tw,
                             sb, len);
}

CHEETAH_NOINLINE void neon_eval_point_gf8(uint8_t* dst,
                                          const uint8_t* src,
                                          size_t src_stride,
                                          uint32_t log_n,
                                          uint8_t eval_point,
                                          uint32_t shortened_log_q,
                                          size_t byte_begin,
                                          size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 8u || dst == nullptr || src == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        safe_copy(dst + byte_begin, src + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        neon_combine_lr_gf8(dst + byte_begin, src + byte_begin, src + src_stride + byte_begin,
                            eval_point, nbytes);
        return;
    }
    uint8_t tw[8]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 8u; ++s) {
        tw[s + 1u] = static_cast<uint8_t>(kLocalTower.sq8[tw[s]] ^ tw[s]);
    }
    alignas(16) uint8_t stk[22][kNeonEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
            neon_fold_pow2_strip_gf8(stk, dst + sb, src, src_stride, 0u, log_n, tw, sb, len);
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
    alignas(16) uint8_t a_total[kNeonEvalStripBytes];
    alignas(16) uint8_t a_tail[kNeonEvalStripBytes];
    alignas(16) uint8_t b_tail[kNeonEvalStripBytes];
    alignas(16) uint8_t left1[kNeonEvalStripBytes];
    alignas(16) uint8_t right1[kNeonEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            neon_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb,
                                    len);
            neon_fold_pow2_strip_gf8(stk, a_tail, src, src_stride, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total, a_tail, len);
            for (uint32_t lv = q; lv < p; ++lv) {
                neon_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                neon_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb,
                                        len);
            }
            neon_combine_lr_gf8(left1, src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                src + static_cast<size_t>(h - 3u) * src_stride + sb, tw[0], len);
            neon_combine_lr_gf8(a_tail, src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                src + static_cast<size_t>(h - 1u) * src_stride + sb, tw[0], len);
            neon_combine_lr_gf8(a_total, left1, a_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                neon_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else {
            if (p == 1u) {
                std::memcpy(a_tail, src + src_stride + sb, len);
                neon_combine_lr_gf8(a_total, src + sb, a_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    neon_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw,
                                            sb, len);
                }
                neon_combine_lr_gf8(left1, src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                    src + static_cast<size_t>(h - 3u) * src_stride + sb, tw[0], len);
                std::memcpy(a_tail, src + static_cast<size_t>(h - 1u) * src_stride + sb, len);
                neon_combine_lr_gf8(right1, src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                    a_tail, tw[0], len);
                neon_combine_lr_gf8(a_total, left1, right1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    neon_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                    std::memcpy(a_total, right1, len);
                }
            }
        }
        neon_fold_pow2_strip_gf8(stk, b_tail, src, src_stride, 2u * h - q_rows, q, tw, sb, len);
        neon_xor_buf(b_tail, a_tail, len);
        neon_scale_gf8(dst + sb, a_total, alpha, len);
        neon_mul_add_gf8(dst + sb, b_tail, gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void neon_eval_point_gf16(uint8_t* d0,
                                           uint8_t* d1,
                                           ConstPlaneSlab src,
                                           uint32_t log_n,
                                           uint16_t eval_point,
                                           uint32_t shortened_log_q,
                                           size_t byte_begin,
                                           size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || d0 == nullptr || d1 == nullptr ||
        !neon_slab2_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        safe_copy(d0 + byte_begin, src.p[0] + byte_begin, nbytes);
        safe_copy(d1 + byte_begin, src.p[1] + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        neon_combine_lr_gf16(d0 + byte_begin, d1 + byte_begin, src.p[0] + byte_begin,
                             src.p[1] + byte_begin, src.p[0] + src.row_stride + byte_begin,
                             src.p[1] + src.row_stride + byte_begin, eval_point, nbytes);
        return;
    }
    uint16_t tw[16]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 16u; ++s) {
        tw[s + 1u] = static_cast<uint16_t>(gf16_sq_lut(tw[s]) ^ tw[s]);
    }
    alignas(16) uint8_t stk[22][2][kNeonEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
            neon_fold_pow2_strip_gf16(stk, d0 + sb, d1 + sb, src, 0u, log_n, tw, sb, len);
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
    alignas(16) uint8_t a_total[2][kNeonEvalStripBytes];
    alignas(16) uint8_t a_tail[2][kNeonEvalStripBytes];
    alignas(16) uint8_t b_tail[2][kNeonEvalStripBytes];
    alignas(16) uint8_t left1[2][kNeonEvalStripBytes];
    alignas(16) uint8_t right1[2][kNeonEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            neon_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            neon_fold_pow2_strip_gf16(stk, a_tail[0], a_tail[1], src, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total[0], a_tail[0], len);
            std::memcpy(a_total[1], a_tail[1], len);
            for (uint32_t lv = q; lv < p; ++lv) {
                neon_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                     a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                neon_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb,
                                         len);
            }
            const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
            const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
            const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
            const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
            neon_combine_lr_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4, src.p[0] + om3,
                                 src.p[1] + om3, tw[0], len);
            neon_combine_lr_gf16(a_tail[0], a_tail[1], src.p[0] + om2, src.p[1] + om2,
                                 src.p[0] + om1, src.p[1] + om1, tw[0], len);
            neon_combine_lr_gf16(a_total[0], a_total[1], left1[0], left1[1], a_tail[0], a_tail[1],
                                 tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                neon_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                     a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                std::memcpy(a_tail[0], src.p[0] + o1, len);
                std::memcpy(a_tail[1], src.p[1] + o1, len);
                neon_combine_lr_gf16(a_total[0], a_total[1], src.p[0] + sb, src.p[1] + sb,
                                     a_tail[0], a_tail[1], tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    neon_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw,
                                             sb, len);
                }
                const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
                const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
                const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
                const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
                neon_combine_lr_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4,
                                     src.p[0] + om3, src.p[1] + om3, tw[0], len);
                std::memcpy(a_tail[0], src.p[0] + om1, len);
                std::memcpy(a_tail[1], src.p[1] + om1, len);
                neon_combine_lr_gf16(right1[0], right1[1], src.p[0] + om2, src.p[1] + om2,
                                     a_tail[0], a_tail[1], tw[0], len);
                neon_combine_lr_gf16(a_total[0], a_total[1], left1[0], left1[1], right1[0],
                                     right1[1], tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    neon_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                         a_total[0], a_total[1], tw[lv], len);
                    std::memcpy(a_total[0], right1[0], len);
                    std::memcpy(a_total[1], right1[1], len);
                }
            }
        }
        neon_fold_pow2_strip_gf16(stk, b_tail[0], b_tail[1], src, 2u * h - q_rows, q, tw, sb, len);
        neon_xor_buf(b_tail[0], a_tail[0], len);
        neon_xor_buf(b_tail[1], a_tail[1], len);
        neon_scale_gf16(d0 + sb, d1 + sb, a_total[0], a_total[1], alpha, len);
        neon_mul_add_gf16(d0 + sb, d1 + sb, b_tail[0], b_tail[1], gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void neon_eval_point_gf32(uint8_t* const dst[4],
                                           ConstPlaneSlab src,
                                           uint32_t log_n,
                                           uint32_t eval_point,
                                           uint32_t shortened_log_q,
                                           size_t byte_begin,
                                           size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kLocalFftDim || dst == nullptr ||
        !neon_slab4_valid(src)) {
        return;
    }
    uint8_t* d[4];
    neon_set_ptr4(d, dst, 0u);
    if (d[0] == nullptr || d[1] == nullptr || d[2] == nullptr || d[3] == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (uint32_t q = 0u; q < 4u; ++q) {
            uint8_t* dq = d[q] + byte_begin;
            const uint8_t* sq = src.p[q] + byte_begin;
            NEON_PIN_PTR(dq);
            NEON_PIN_PTR(sq);
            safe_copy(dq, sq, nbytes);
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
        neon_combine_lr_gf32(dp, pr0, pr1, eval_point, nbytes);
        return;
    }
    uint32_t tw[24]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 24u; ++s) {
        tw[s + 1u] = gf32_sq_lut(tw[s]) ^ tw[s];
    }
    alignas(16) uint8_t stk[22][4][kNeonEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
            uint8_t* dp[4]; neon_set_ptr4(dp, d, sb);
            neon_fold_pow2_strip_gf32(stk, dp, src, 0u, log_n, tw, sb, len);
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
    alignas(16) uint8_t a_total[4][kNeonEvalStripBytes];
    alignas(16) uint8_t a_tail[4][kNeonEvalStripBytes];
    alignas(16) uint8_t b_tail[4][kNeonEvalStripBytes];
    alignas(16) uint8_t left1[4][kNeonEvalStripBytes];
    alignas(16) uint8_t right1[4][kNeonEvalStripBytes];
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
        const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
        if (q_dim >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            neon_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            neon_fold_pow2_strip_gf32(stk, pa_tail, src, h - q_rows, q_dim, tw, sb, len);
            #if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], a_tail[q], len);
            for (uint32_t lv = q_dim; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1], stk[lv - 2u][2],
                                                stk[lv - 2u][3]};
                neon_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                #if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else if (q_dim == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                neon_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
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
            neon_combine_lr_gf32(pleft1, pm4, pm3, tw[0], len);
            neon_combine_lr_gf32(pa_tail, pm2, pm1, tw[0], len);
            neon_combine_lr_gf32(pa_tot, cleft1, ca_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1], stk[lv - 2u][2],
                                                stk[lv - 2u][3]};
                neon_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                #if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                const uint8_t* const pr0[4] = {src.p[0] + sb, src.p[1] + sb, src.p[2] + sb,
                                               src.p[3] + sb};
                #if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) { const uint8_t* sp = src.p[q] + o1; NEON_PIN_PTR(sp); std::memcpy(a_tail[q], sp, len); }
                neon_combine_lr_gf32(pa_tot, pr0, ca_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    neon_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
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
                neon_combine_lr_gf32(pleft1, pm4, pm3, tw[0], len);
                #if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) { const uint8_t* sp = src.p[q] + om1; NEON_PIN_PTR(sp); std::memcpy(a_tail[q], sp, len); }
                neon_combine_lr_gf32(pright1, pm2, ca_tail, tw[0], len);
                neon_combine_lr_gf32(pa_tot, cleft1, cright1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                    stk[lv - 2u][2], stk[lv - 2u][3]};
                    neon_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                    #if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
                }
            }
        }
        neon_fold_pow2_strip_gf32(stk, pb_tail, src, 2u * h - q_rows, q_dim, tw, sb, len);
        #if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
        for (uint32_t q = 0u; q < 4u; ++q) neon_xor_buf(b_tail[q], a_tail[q], len);
        uint8_t* dp[4]; neon_set_ptr4(dp, d, sb);
        neon_scale_gf32(dp, ca_tot, alpha, len);
        neon_mul_add_gf32(dp, cb_tail, gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void neon_eval_subcoset_small_gf8_impl(uint8_t* dst,
                                                        size_t dst_stride,
                                                        const uint8_t* src,
                                                        size_t src_stride,
                                                        uint32_t log_n,
                                                        uint32_t sub_log_n,
                                                        uint8_t z,
                                                        uint32_t shortened_log_q,
                                                        size_t byte_begin,
                                                        size_t byte_end) noexcept {
    if (log_n > 8u || sub_log_n > log_n) {
        return;
    }
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            std::memcpy(dst + static_cast<size_t>(l) * dst_stride + byte_begin,
                        src + static_cast<size_t>(l) * src_stride + byte_begin, nbytes);
        }
        neon_fft_gf8(dst, dst_stride, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint8_t w_all[8]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 8u; ++s) {
        w_all[s + 1u] = static_cast<uint8_t>(kLocalTower.sq8[w_all[s]] ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(16) uint8_t acc[16u * kNeonEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc + static_cast<size_t>(l) * kNeonEvalStripBytes, 0, len);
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
                        neon_mul_add_gf8(acc + static_cast<size_t>(l) * kNeonEvalStripBytes,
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
                            neon_mul_add_gf8(acc + static_cast<size_t>(l) * kNeonEvalStripBytes,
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
        neon_fft_gf8(acc, kNeonEvalStripBytes, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memcpy(dst + static_cast<size_t>(l) * dst_stride + sb,
                        acc + static_cast<size_t>(l) * kNeonEvalStripBytes, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void neon_eval_subcoset_small_gf16_impl(PlaneSlab dst,
                                                         ConstPlaneSlab src,
                                                         uint32_t log_n,
                                                         uint32_t sub_log_n,
                                                         uint16_t z,
                                                         uint32_t shortened_log_q,
                                                         size_t byte_begin,
                                                         size_t byte_end) noexcept {
    if (log_n > 16u || sub_log_n > log_n) {
        return;
    }
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.row_stride + byte_begin;
            std::memcpy(dst.p[0] + doff, src.p[0] + soff, nbytes);
            std::memcpy(dst.p[1] + doff, src.p[1] + soff, nbytes);
        }
        neon_fft_gf16(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint16_t w_all[16]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 16u; ++s) {
        w_all[s + 1u] = static_cast<uint16_t>(gf16_sq_lut(w_all[s]) ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(16) uint8_t acc0[16u * kNeonEvalStripBytes];
    alignas(16) uint8_t acc1[16u * kNeonEvalStripBytes];
    const PlaneSlab acc_slab = make_slab2(acc0, acc1, kNeonEvalStripBytes);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc0 + static_cast<size_t>(l) * kNeonEvalStripBytes, 0, len);
            std::memset(acc1 + static_cast<size_t>(l) * kNeonEvalStripBytes, 0, len);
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
                        const size_t aoff = static_cast<size_t>(l) * kNeonEvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        neon_mul_add_gf16(acc0 + aoff, acc1 + aoff, src.p[0] + soff,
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
                            const size_t aoff = static_cast<size_t>(l) * kNeonEvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            neon_mul_add_gf16(acc0 + aoff, acc1 + aoff, src.p[0] + soff,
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
        neon_fft_gf16(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kNeonEvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            std::memcpy(dst.p[0] + doff, acc0 + aoff, len);
            std::memcpy(dst.p[1] + doff, acc1 + aoff, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void neon_eval_subcoset_small_gf32_impl(PlaneSlab dst,
                                                         ConstPlaneSlab src,
                                                         uint32_t log_n,
                                                         uint32_t sub_log_n,
                                                         uint32_t z,
                                                         uint32_t shortened_log_q,
                                                         size_t byte_begin,
                                                         size_t byte_end) noexcept {
    if (log_n > 24u || sub_log_n > log_n) {
        return;
    }
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.row_stride + byte_begin;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(dst.p[q] + doff, src.p[q] + soff, nbytes);
            }
        }
        neon_fft_gf32(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint32_t w_all[24]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n && s + 1u < 24u; ++s) {
        w_all[s + 1u] = gf32_sq_lut(w_all[s]) ^ w_all[s];
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(16) uint8_t acc[4][16u * kNeonEvalStripBytes];
    const PlaneSlab acc_slab = make_slab4(acc[0], acc[1], acc[2], acc[3], kNeonEvalStripBytes);
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kNeonEvalStripBytes, byte_end - sb);
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t l = 0u; l < m; ++l) {
                std::memset(acc[q] + static_cast<size_t>(l) * kNeonEvalStripBytes, 0, len);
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
                        const size_t aoff = static_cast<size_t>(l) * kNeonEvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        uint8_t* const dp[4] = {acc[0] + aoff, acc[1] + aoff, acc[2] + aoff,
                                                acc[3] + aoff};
                        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                                      src.p[2] + soff, src.p[3] + soff};
                        neon_mul_add_gf32(dp, sp, wa, len);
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
                            const size_t aoff = static_cast<size_t>(l) * kNeonEvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            uint8_t* const dp[4] = {acc[0] + aoff, acc[1] + aoff, acc[2] + aoff,
                                                    acc[3] + aoff};
                            const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                                          src.p[2] + soff, src.p[3] + soff};
                            neon_mul_add_gf32(dp, sp, wj, len);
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
        neon_fft_gf32(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kNeonEvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(dst.p[q] + doff, acc[q] + aoff, len);
            }
        }
        sb += len;
    }
}

void neon_eval_subcoset_small_gf8(uint8_t* dst,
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
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) {
        return;
    }
    const uint8_t z = static_cast<uint8_t>(shift ^ kLocalTower.omega8[sub_offset & 0xFFu]);
    if (sub_log_n == 0u) {
        neon_eval_point_gf8(dst, src, src_stride, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    neon_eval_subcoset_small_gf8_impl(dst, dst_stride, src, src_stride, log_n, sub_log_n, z,
                                      shortened_log_q, byte_begin, byte_end);
}

void neon_eval_subcoset_small_gf16(PlaneSlab dst,
                                   ConstPlaneSlab src,
                                   uint32_t log_n,
                                   uint32_t sub_log_n,
                                   uint32_t sub_offset,
                                   uint16_t shift,
                                   uint32_t shortened_log_q,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !neon_slab2_valid(dst) || !neon_slab2_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) {
        return;
    }
    const uint16_t z = static_cast<uint16_t>(shift ^ local_omega16(static_cast<uint16_t>(sub_offset)));
    if (sub_log_n == 0u) {
        neon_eval_point_gf16(dst.p[0], dst.p[1], src, log_n, z, shortened_log_q, byte_begin,
                             byte_end);
        return;
    }
    neon_eval_subcoset_small_gf16_impl(dst, src, log_n, sub_log_n, z, shortened_log_q, byte_begin,
                                       byte_end);
}

void neon_eval_subcoset_small_gf32(PlaneSlab dst,
                                   ConstPlaneSlab src,
                                   uint32_t log_n,
                                   uint32_t sub_log_n,
                                   uint32_t sub_offset,
                                   uint32_t shift,
                                   uint32_t shortened_log_q,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kLocalFftDim || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !neon_slab4_valid(dst) || !neon_slab4_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) {
        return;
    }
    const uint32_t z = shift ^ local_omega32(sub_offset);
    if (sub_log_n == 0u) {
        uint8_t* const drow[4] = {dst.p[0], dst.p[1], dst.p[2], dst.p[3]};
        neon_eval_point_gf32(drow, src, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    neon_eval_subcoset_small_gf32_impl(dst, src, log_n, sub_log_n, z, shortened_log_q, byte_begin,
                                       byte_end);
}

// ============================================================================
// Pure-POD KernelTable Export (All 51/51 Slots Native ARM64 NEON SIMD!)
// ============================================================================

}  // namespace SERVAL_NEON_INTERNAL_NS
}  // namespace
}  // namespace serval
