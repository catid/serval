#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exact Artin-Schreier Finite-Field Tower Arithmetic & End-Around-Carry FWHT:
//   - GF(2^8)  = F_2[x] / (x^8 + x^4 + x^3 + x^2 + 1)          (RS 0x11D, primitive)
//   - GF(2^16) = GF(2^8)[u]  / (u^2 + u + 0x20)                 (alpha = 0x20)
//   - GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000)               (beta = 0x20*u)
//   - 24-dim Frobenius-aligned Cantor subspace W_24 = span(v_0..v_23)
//   - Vanishing polynomials s_0(x)=x, s_{j+1}(x)=s_j(x)^2^s_j(x) with
//     s_j(v_k) = delta_{j,k} (k <= j) and rho_j = kappa_j = s'_j(x) = 1.
//   - GFNI affine matrix & AVX2 split-nibble LUT builders (matching catid/cheetah).
//   - Zero-safe Montgomery batch inversion across all 3 tiers.
//   - End-around-carry FWHT mod 255 & mod 65535 (Scalar + AVX2) for O(N log N)
//     locator evaluation L(omega_m) and L'(omega_l) with arbitrary coset shifts.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>

#include "cheetah_rateless/types.hpp"

namespace serval {

// ============================================================================
// 0. Baseline-ISA Trailing-Zero Helpers (Zero `tzcnt` / `rep bsf` Emissions)
//    Emits plain `bsf` on GCC/Clang x86/x86-64 at every optimization level,
//    preserving `constexpr` evaluation, identical ODR token sequences across
//    `-mbmi`/`-mno-bmi` and `NDEBUG`, and total `0 -> 32/64` semantics.
// ============================================================================

[[nodiscard]] constexpr uint32_t baseline_ctz32(uint32_t x) noexcept {
    if (x == 0u) {
        return 32u;
    }
#if !defined(_M_ARM64EC) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    if (!std::is_constant_evaluated()) {
        uint32_t r = 0u;
        __asm__("{bsfl %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x) : "cc");
        return r;
    }
#elif defined(_M_ARM64EC) || \
    (!defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86))
    if (!std::is_constant_evaluated()) {
        return static_cast<uint32_t>(std::countr_zero(x));
    }
#endif
    uint32_t r = 0u;
    if ((x & 0x0000FFFFu) == 0u) { x >>= 16u; r += 16u; }
    if ((x & 0x000000FFu) == 0u) { x >>= 8u;  r += 8u;  }
    if ((x & 0x0000000Fu) == 0u) { x >>= 4u;  r += 4u;  }
    if ((x & 0x00000003u) == 0u) { x >>= 2u;  r += 2u;  }
    if ((x & 0x00000001u) == 0u) { r += 1u; }
    return r;
}

[[nodiscard]] constexpr uint32_t baseline_ctz64(uint64_t x) noexcept {
    if (x == 0u) {
        return 64u;
    }
#if !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!std::is_constant_evaluated()) {
        uint64_t r = 0u;
        __asm__("{bsfq %1, %0|bsf %0, %1}" : "=r"(r) : "rm"(x) : "cc");
        return static_cast<uint32_t>(r);
    }
#elif !defined(_M_ARM64EC) && defined(__i386__) && (defined(__GNUC__) || defined(__clang__))
    if (!std::is_constant_evaluated()) {
        const uint32_t lo = static_cast<uint32_t>(x);
        if (lo != 0u) {
            return baseline_ctz32(lo);
        }
        return 32u + baseline_ctz32(static_cast<uint32_t>(x >> 32u));
    }
#elif defined(_M_ARM64EC) || \
    (!defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86))
    if (!std::is_constant_evaluated()) {
        return static_cast<uint32_t>(std::countr_zero(x));
    }
#endif
    uint32_t r = 0u;
    if ((x & uint64_t{0x00000000FFFFFFFFu}) == 0u) { x >>= 32u; r += 32u; }
    if ((x & uint64_t{0x000000000000FFFFu}) == 0u) { x >>= 16u; r += 16u; }
    if ((x & uint64_t{0x00000000000000FFu}) == 0u) { x >>= 8u;  r += 8u;  }
    if ((x & uint64_t{0x000000000000000Fu}) == 0u) { x >>= 4u;  r += 4u;  }
    if ((x & uint64_t{0x0000000000000003u}) == 0u) { x >>= 2u;  r += 2u;  }
    if ((x & uint64_t{0x0000000000000001u}) == 0u) { r += 1u; }
    return r;
}

[[nodiscard]] constexpr uint32_t baseline_ctz_size(size_t x) noexcept {
    if constexpr (sizeof(size_t) <= sizeof(uint32_t)) {
        return baseline_ctz32(static_cast<uint32_t>(x));
    } else {
        return baseline_ctz64(static_cast<uint64_t>(x));
    }
}

// ============================================================================
// 1. Base Field GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) (0x11D)
//    Standard primitive RS polynomial (ord(0x02) = 255, Tr(0x20) = 1).
// ============================================================================

inline constexpr uint16_t kGf8Poly = 0x11Du;
inline constexpr uint8_t kGf8Generator = 0x02u;  // Primitive element (order 255)
inline constexpr uint32_t kMod255 = 255u;
inline constexpr uint32_t kMod65535 = 65535u;

[[nodiscard]] constexpr uint8_t gf8_add(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(a ^ b);
}

[[nodiscard]] constexpr uint8_t gf8_sub(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(a ^ b);
}

[[nodiscard]] constexpr uint8_t gf8_mul_slow(uint8_t a, uint8_t b) noexcept {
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

[[nodiscard]] constexpr uint8_t gf8_pow_slow(uint8_t base, uint32_t exp) noexcept {
    if (exp == 0u) {
        return 1u;
    }
    if (base == 0u) {
        return 0u;
    }
    exp %= kMod255;
    uint8_t result = 1u;
    uint8_t cur = base;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            result = gf8_mul_slow(result, cur);
        }
        cur = gf8_mul_slow(cur, cur);
        exp >>= 1u;
    }
    return result;
}

[[nodiscard]] constexpr uint8_t gf8_trace_slow(uint8_t a) noexcept {
    uint8_t acc = a;
    uint8_t cur = a;
    for (int i = 1; i < 8; ++i) {
        cur = gf8_mul_slow(cur, cur);
        acc = static_cast<uint8_t>(acc ^ cur);
    }
    return acc;
}

struct Gf8Tables {
    uint8_t exp_table[512]{};
    uint8_t log_table[256]{};
    uint8_t inv_table[256]{};
    uint8_t trace_table[256]{};
    uint8_t trace_mask = 0u;
};

constexpr Gf8Tables make_gf8_tables() noexcept {
    Gf8Tables t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp_table[i] = cur;
        t.exp_table[i + 255u] = cur;
        t.log_table[cur] = static_cast<uint8_t>(i);
        cur = gf8_mul_slow(cur, kGf8Generator);
    }
    t.exp_table[510] = t.exp_table[0];
    t.exp_table[511] = t.exp_table[1];
    t.log_table[0] = 0u;

    t.inv_table[0] = 0u;
    for (uint32_t a = 1u; a < 256u; ++a) {
        t.inv_table[a] = t.exp_table[255u - t.log_table[a]];
    }

    uint8_t mask = 0u;
    for (int bit = 0; bit < 8; ++bit) {
        if (gf8_trace_slow(static_cast<uint8_t>(1u << bit)) != 0u) {
            mask = static_cast<uint8_t>(mask | (1u << bit));
        }
    }
    t.trace_mask = mask;
    for (uint32_t a = 0u; a < 256u; ++a) {
        t.trace_table[a] = static_cast<uint8_t>(
            std::popcount(static_cast<unsigned>(a & mask)) & 1u);
    }
    return t;
}

inline constexpr Gf8Tables kGf8Tables = make_gf8_tables();
inline constexpr uint8_t kGf8TraceMask = kGf8Tables.trace_mask;

[[nodiscard]] constexpr uint8_t gf8_log(uint8_t a) noexcept {
    return kGf8Tables.log_table[a];
}

[[nodiscard]] constexpr uint8_t gf8_exp(uint32_t e) noexcept {
    return kGf8Tables.exp_table[e < 510u ? e : (e % kMod255)];
}

[[nodiscard]] constexpr uint8_t gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    const uint32_t sum =
        static_cast<uint32_t>(kGf8Tables.log_table[a]) +
        static_cast<uint32_t>(kGf8Tables.log_table[b]);
    return kGf8Tables.exp_table[sum];
}

[[nodiscard]] constexpr uint8_t gf8_square(uint8_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    return kGf8Tables.exp_table[static_cast<uint32_t>(kGf8Tables.log_table[a]) << 1u];
}

[[nodiscard]] constexpr uint8_t gf8_inv(uint8_t a) noexcept {
    return kGf8Tables.inv_table[a];
}

[[nodiscard]] constexpr uint8_t gf8_div(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    const uint32_t idx =
        static_cast<uint32_t>(kGf8Tables.log_table[a]) + 255u -
        static_cast<uint32_t>(kGf8Tables.log_table[b]);
    return kGf8Tables.exp_table[idx];
}

[[nodiscard]] constexpr uint8_t gf8_pow(uint8_t a, uint32_t exp) noexcept {
    if (exp == 0u) {
        return 1u;
    }
    if (a == 0u) {
        return 0u;
    }
    const uint32_t e = static_cast<uint32_t>(
        (static_cast<uint64_t>(kGf8Tables.log_table[a]) * exp) % 255ull);
    return kGf8Tables.exp_table[e];
}

[[nodiscard]] constexpr uint8_t gf8_trace(uint8_t a) noexcept {
    return kGf8Tables.trace_table[a];
}

// ============================================================================
// Subfield F_4 = {0x00, 0x01, 0xD7, 0xD6} & Canonical Cantor-8 Basis
//   Matches catid/cheetah Pascal-isomorphic T(0x11B) Cantor-8 chain bit-for-bit.
// ============================================================================

inline constexpr uint8_t kF4_0  = 0x00u;
inline constexpr uint8_t kF4_1  = 0x01u;
inline constexpr uint8_t kF4_W  = 0xD7u;  // 2^170 in GF(2^8) (0x11D)
inline constexpr uint8_t kF4_W2 = 0xD6u;  // 2^85  in GF(2^8) (0x11D)

inline constexpr std::array<uint8_t, 8> kCantor8 = {
    0x01u, 0xD7u, 0x4Eu, 0x0Au, 0xC5u, 0x48u, 0x09u, 0xFAu
};

static_assert(gf8_pow(kGf8Generator, 170u) == kF4_W);
static_assert(gf8_pow(kGf8Generator, 85u) == kF4_W2);
static_assert((kF4_W ^ kF4_W2) == 1u);
static_assert(gf8_mul(kF4_W, kF4_W) == kF4_W2);
static_assert(gf8_mul(kF4_W, kF4_W2) == 1u);

// ============================================================================
// 2. GFNI Affine Matrix (vgf2p8affineqb) & AVX2 Split-Nibble LUT Builders
//    Exact bit orientation verified against Intel/AMD SDM & catid/cheetah:
//      For output bit i in [0..7] (0=LSB, 7=MSB):
//        out.bit[i] = parity(M.byte[7 - i] & x) ^ imm8.bit[i]
//      where M.byte[k] = (M >> (8 * k)) & 0xFF.
// ============================================================================

inline constexpr uint64_t kGf8AffineIdentity = 0x0102040810204080ull;

[[nodiscard]] constexpr uint64_t gf8_rows_to_affine_mat(const std::array<uint8_t, 8>& rows) noexcept {
    uint64_t mat = 0ull;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const int byte_idx = 7 - out_bit;
        mat |= static_cast<uint64_t>(rows[static_cast<size_t>(out_bit)]) << (8 * byte_idx);
    }
    return mat;
}

[[nodiscard]] constexpr std::array<uint8_t, 8> gf8_affine_mat_to_rows(uint64_t mat) noexcept {
    std::array<uint8_t, 8> rows{};
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const int byte_idx = 7 - out_bit;
        rows[static_cast<size_t>(out_bit)] =
            static_cast<uint8_t>((mat >> (8 * byte_idx)) & 0xFFu);
    }
    return rows;
}

[[nodiscard]] constexpr uint64_t gf8_cols_to_affine_mat(const std::array<uint8_t, 8>& cols) noexcept {
    std::array<uint8_t, 8> rows{};
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        uint8_t row = 0u;
        for (int in_bit = 0; in_bit < 8; ++in_bit) {
            if (((cols[static_cast<size_t>(in_bit)] >> out_bit) & 1u) != 0u) {
                row = static_cast<uint8_t>(row | (1u << in_bit));
            }
        }
        rows[static_cast<size_t>(out_bit)] = row;
    }
    return gf8_rows_to_affine_mat(rows);
}

[[nodiscard]] constexpr uint8_t gf8_affine_eval_scalar(uint8_t x,
                                                       uint64_t mat,
                                                       uint8_t imm8 = 0u) noexcept {
    uint8_t out = 0u;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const int byte_idx = 7 - out_bit;
        const uint8_t row = static_cast<uint8_t>((mat >> (8 * byte_idx)) & 0xFFu);
        const unsigned p = static_cast<unsigned>(std::popcount(static_cast<unsigned>(row & x))) & 1u;
        const unsigned c = static_cast<unsigned>((imm8 >> out_bit) & 1u);
        out = static_cast<uint8_t>(out | ((p ^ c) << out_bit));
    }
    return out;
}

// Build the 64-bit VGF2P8AFFINEQB matrix representing x -> gf8_mul(c, x).
[[nodiscard]] constexpr uint64_t gf8_affine_matrix(uint8_t c) noexcept {
    std::array<uint8_t, 8> cols{};
    for (int k = 0; k < 8; ++k) {
        cols[static_cast<size_t>(k)] = gf8_mul(c, static_cast<uint8_t>(1u << k));
    }
    return gf8_cols_to_affine_mat(cols);
}

[[nodiscard]] constexpr uint64_t gf8_affine_compose(uint64_t outer_mat,
                                                    uint64_t inner_mat) noexcept {
    std::array<uint8_t, 8> cols{};
    for (int k = 0; k < 8; ++k) {
        const uint8_t mid = gf8_affine_eval_scalar(static_cast<uint8_t>(1u << k), inner_mat, 0u);
        cols[static_cast<size_t>(k)] = gf8_affine_eval_scalar(mid, outer_mat, 0u);
    }
    return gf8_cols_to_affine_mat(cols);
}

// Exact self-inverse Pascal shift ring isomorphism T: GF(2^8)/0x11D <-> GF(2^8)/0x11B
// mapping x -> x ^ 1 (T^2 == I, verified over all 65,536 byte pairs and 256 inverses).
inline constexpr uint64_t kPascalIso11B11D = 0xFFAACC88F0A0C080ull;

static_assert(gf8_affine_matrix(0u) == 0ull);
static_assert(gf8_affine_matrix(1u) == kGf8AffineIdentity);
static_assert(gf8_affine_matrix(2u) == 0x8001828488102040ull);
static_assert(gf8_affine_compose(kPascalIso11B11D, kPascalIso11B11D) == kGf8AffineIdentity);
static_assert(gf8_inv(0x53u) == 0x8Cu);
static_assert(gf8_affine_eval_scalar(0x57u, gf8_affine_matrix(0x83u)) == gf8_mul(0x83u, 0x57u));

// Split-nibble 16-byte LUTs for AVX2 vpshufb:
//   gf8_mul(c, x) == lo[x & 0x0F] ^ hi[x >> 4]
struct Gf8NibbleTables {
    alignas(16) uint8_t lo[16]{};
    alignas(16) uint8_t hi[16]{};
};

[[nodiscard]] constexpr Gf8NibbleTables gf8_mul_lo_hi_tables(uint8_t c) noexcept {
    Gf8NibbleTables t{};
    for (uint32_t n = 0u; n < 16u; ++n) {
        t.lo[n] = gf8_mul(c, static_cast<uint8_t>(n));
        t.hi[n] = gf8_mul(c, static_cast<uint8_t>(n << 4u));
    }
    return t;
}

struct Gf8NibbleTableSet {
    alignas(32) uint8_t lo[256][16]{};
    alignas(32) uint8_t hi[256][16]{};
};

// Precomputed table accessors (backed by static read-only tables in tower_tables.cpp).
[[nodiscard]] const Gf8NibbleTableSet& gf8_nibble_tables() noexcept;
[[nodiscard]] const std::array<uint64_t, 256>& gf8_affine_mul_table() noexcept;

// ============================================================================
// 3. Quadratic Tower GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20)
//    Packing: a = a0 + a1*u  <->  uint16_t(a0) | (uint16_t(a1) << 8).
// ============================================================================

inline constexpr uint8_t kTowerAlpha = 0x20u;  // Tr_{GF(2^8)/F_2}(0x20) == 1
static_assert(gf8_trace(kTowerAlpha) == 1u);

[[nodiscard]] constexpr uint16_t gf16_pack(uint8_t a0, uint8_t a1) noexcept {
    return static_cast<uint16_t>(a0) | static_cast<uint16_t>(static_cast<uint16_t>(a1) << 8u);
}

[[nodiscard]] constexpr uint8_t gf16_lo(uint16_t a) noexcept {
    return static_cast<uint8_t>(a & 0xFFu);
}

[[nodiscard]] constexpr uint8_t gf16_hi(uint16_t a) noexcept {
    return static_cast<uint8_t>(a >> 8u);
}

[[nodiscard]] constexpr uint16_t gf16_add(uint16_t a, uint16_t b) noexcept {
    return static_cast<uint16_t>(a ^ b);
}

[[nodiscard]] constexpr uint16_t gf16_sub(uint16_t a, uint16_t b) noexcept {
    return static_cast<uint16_t>(a ^ b);
}

// Frobenius endomorphism phi_8(a) = a^{2^8} = (a0 ^ a1) + a1*u (since u^{2^8} = u + 1).
[[nodiscard]] constexpr uint16_t gf16_frobenius(uint16_t a) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    return gf16_pack(static_cast<uint8_t>(a0 ^ a1), a1);
}

// Relative trace Tr_{GF(2^16)/GF(2^8)}(a) = a + phi_8(a) = a1.
[[nodiscard]] constexpr uint8_t gf16_trace_rel(uint16_t a) noexcept {
    return gf16_hi(a);
}

// Absolute trace Tr_{GF(2^16)/F_2}(a) = Tr_{GF(2^8)/F_2}(a1).
[[nodiscard]] constexpr uint8_t gf16_trace_abs(uint16_t a) noexcept {
    return gf8_trace(gf16_hi(a));
}

// Relative norm N_{GF(2^16)/GF(2^8)}(a) = a * phi_8(a) = a0*(a0^a1) ^ 0x20*a1^2.
[[nodiscard]] constexpr uint8_t gf16_norm(uint16_t a) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    const uint8_t t0 = gf8_mul(a0, static_cast<uint8_t>(a0 ^ a1));
    const uint8_t t1 = gf8_mul(kTowerAlpha, gf8_square(a1));
    return static_cast<uint8_t>(t0 ^ t1);
}

// Exact Karatsuba multiplication modulo u^2 + u + 0x20:
//   p0 = a0*b0, p1 = 0x20*(a1*b1), p2 = (a0^a1)*(b0^b1)
//   c0 = p0 ^ p1, c1 = p0 ^ p2
[[nodiscard]] constexpr uint16_t gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    const uint8_t b0 = gf16_lo(b);
    const uint8_t b1 = gf16_hi(b);
    const uint8_t p0 = gf8_mul(a0, b0);
    const uint8_t p1 = gf8_mul(kTowerAlpha, gf8_mul(a1, b1));
    const uint8_t p2 = gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

[[nodiscard]] constexpr uint16_t gf16_square(uint16_t a) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    const uint8_t a0_sq = gf8_square(a0);
    const uint8_t a1_sq = gf8_square(a1);
    return gf16_pack(static_cast<uint8_t>(a0_sq ^ gf8_mul(kTowerAlpha, a1_sq)), a1_sq);
}

// Exact inverse: a^{-1} = phi_8(a) / N(a). Returns 0 for a == 0.
[[nodiscard]] constexpr uint16_t gf16_inv(uint16_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint8_t inv_n = gf8_inv(gf16_norm(a));
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    return gf16_pack(gf8_mul(static_cast<uint8_t>(a0 ^ a1), inv_n), gf8_mul(a1, inv_n));
}

[[nodiscard]] constexpr uint16_t gf16_div(uint16_t a, uint16_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return gf16_mul(a, gf16_inv(b));
}

[[nodiscard]] constexpr uint16_t gf16_pow(uint16_t base, uint32_t exp) noexcept {
    if (exp == 0u) {
        return 1u;
    }
    if (base == 0u) {
        return 0u;
    }
    exp %= kMod65535;
    uint16_t result = 1u;
    uint16_t cur = base;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            result = gf16_mul(result, cur);
        }
        cur = gf16_square(cur);
        exp >>= 1u;
    }
    return result;
}

// Pre-folded Karatsuba GF(2^16) constant twiddle:
//   K0 = w0, K1 = 0x20 * w1, K2 = w0 ^ w1
//   p0 = a0 * K0, p1 = a1 * K1, p2 = (a0 ^ a1) * K2
//   c0 = p0 ^ p1, c1 = p0 ^ p2
enum class Twiddle16Kind : uint8_t {
    Zero = 0,
    One,
    Subfield,
    ImaginaryUnitW1,
    ImaginaryUnitK1,
    Imaginary,
    DiagonalUnit,
    DiagonalUnitK1,
    Diagonal,
    UnitK0K1,
    UnitK1K2,
    UnitK0,
    UnitK1,
    UnitK2,
    General
};

struct Tower16Twiddle {
    uint8_t k0 = 0u;
    uint8_t k1 = 0u;
    uint8_t k2 = 0u;
    Twiddle16Kind kind = Twiddle16Kind::Zero;
};

[[nodiscard]] constexpr Twiddle16Kind classify_gf16_twiddle(uint8_t w0,
                                                            uint8_t w1,
                                                            uint8_t k1) noexcept {
    const uint8_t k0 = w0;
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    if (w1 == 0u) {
        if (w0 == 0u) return Twiddle16Kind::Zero;
        if (w0 == 1u) return Twiddle16Kind::One;
        return Twiddle16Kind::Subfield;
    }
    if (w0 == 0u) {
        if (w1 == 1u) return Twiddle16Kind::ImaginaryUnitW1;
        if (k1 == 1u) return Twiddle16Kind::ImaginaryUnitK1;
        return Twiddle16Kind::Imaginary;
    }
    if (k2 == 0u) {
        if (k0 == 1u) return Twiddle16Kind::DiagonalUnit;
        if (k1 == 1u) return Twiddle16Kind::DiagonalUnitK1;
        return Twiddle16Kind::Diagonal;
    }
    if (k1 == 1u) {
        if (k0 == 1u) return Twiddle16Kind::UnitK0K1;
        if (k2 == 1u) return Twiddle16Kind::UnitK1K2;
        return Twiddle16Kind::UnitK1;
    }
    if (k0 == 1u) return Twiddle16Kind::UnitK0;
    if (k2 == 1u) return Twiddle16Kind::UnitK2;
    return Twiddle16Kind::General;
}

[[nodiscard]] constexpr Tower16Twiddle make_gf16_twiddle(uint8_t w0, uint8_t w1) noexcept {
    const uint8_t k0 = w0;
    const uint8_t k1 = gf8_mul(kTowerAlpha, w1);
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    return Tower16Twiddle{k0, k1, k2, classify_gf16_twiddle(w0, w1, k1)};
}

[[nodiscard]] constexpr Tower16Twiddle make_gf16_twiddle(uint16_t w) noexcept {
    return make_gf16_twiddle(gf16_lo(w), gf16_hi(w));
}

[[nodiscard]] constexpr uint16_t gf16_mul_twiddle(uint16_t a, const Tower16Twiddle& tw) noexcept {
    const uint8_t a0 = gf16_lo(a);
    const uint8_t a1 = gf16_hi(a);
    switch (tw.kind) {
        case Twiddle16Kind::Zero:
            return 0u;
        case Twiddle16Kind::One:
            return a;
        case Twiddle16Kind::Subfield:
            return gf16_pack(gf8_mul(a0, tw.k0), gf8_mul(a1, tw.k0));
        case Twiddle16Kind::ImaginaryUnitW1:
            return gf16_pack(gf8_mul(a1, tw.k1), static_cast<uint8_t>(a0 ^ a1));
        case Twiddle16Kind::ImaginaryUnitK1:
            return gf16_pack(a1, gf8_mul(static_cast<uint8_t>(a0 ^ a1), tw.k2));
        case Twiddle16Kind::Imaginary:
            return gf16_pack(gf8_mul(a1, tw.k1),
                             gf8_mul(static_cast<uint8_t>(a0 ^ a1), tw.k2));
        case Twiddle16Kind::DiagonalUnit:
            return gf16_pack(static_cast<uint8_t>(a0 ^ gf8_mul(a1, tw.k1)), a0);
        case Twiddle16Kind::DiagonalUnitK1: {
            const uint8_t p0 = gf8_mul(a0, tw.k0);
            return gf16_pack(static_cast<uint8_t>(p0 ^ a1), p0);
        }
        case Twiddle16Kind::Diagonal: {
            const uint8_t p0 = gf8_mul(a0, tw.k0);
            return gf16_pack(static_cast<uint8_t>(p0 ^ gf8_mul(a1, tw.k1)), p0);
        }
        case Twiddle16Kind::UnitK0K1: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            return gf16_pack(s, static_cast<uint8_t>(a0 ^ gf8_mul(s, tw.k2)));
        }
        case Twiddle16Kind::UnitK1K2: {
            const uint8_t p0 = gf8_mul(a0, tw.k0);
            const uint8_t c0 = static_cast<uint8_t>(p0 ^ a1);
            return gf16_pack(c0, static_cast<uint8_t>(c0 ^ a0));
        }
        case Twiddle16Kind::UnitK0: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            return gf16_pack(static_cast<uint8_t>(a0 ^ gf8_mul(a1, tw.k1)),
                             static_cast<uint8_t>(a0 ^ gf8_mul(s, tw.k2)));
        }
        case Twiddle16Kind::UnitK1: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            const uint8_t p0 = gf8_mul(a0, tw.k0);
            return gf16_pack(static_cast<uint8_t>(p0 ^ a1),
                             static_cast<uint8_t>(p0 ^ gf8_mul(s, tw.k2)));
        }
        case Twiddle16Kind::UnitK2: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            const uint8_t p0 = gf8_mul(a0, tw.k0);
            return gf16_pack(static_cast<uint8_t>(p0 ^ gf8_mul(a1, tw.k1)),
                             static_cast<uint8_t>(p0 ^ s));
        }
        case Twiddle16Kind::General: {
            const uint8_t s = static_cast<uint8_t>(a0 ^ a1);
            const uint8_t p0 = gf8_mul(a0, tw.k0);
            const uint8_t p1 = gf8_mul(a1, tw.k1);
            const uint8_t p2 = gf8_mul(s, tw.k2);
            return gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
        }
    }
    return 0u;
}

// Cached GF(2^16) Log/Exp Tables (initialized once, lock-free read after init).
struct Gf16LogExpTables {
    uint16_t generator = 0u;
    uint16_t log_table[65536]{};   // log_table[0] == 0; log_table[g^e] == e in [0..65534]
    uint16_t exp_table[131072]{};  // exp_table[e] == exp_table[e + 65535] == g^e
};

[[nodiscard]] const Gf16LogExpTables& gf16_log_exp_tables() noexcept;

[[nodiscard]] inline uint16_t gf16_log(uint16_t a) noexcept {
    return gf16_log_exp_tables().log_table[a];
}

[[nodiscard]] inline uint16_t gf16_exp(uint32_t e) noexcept {
    const auto& tbl = gf16_log_exp_tables();
    return tbl.exp_table[e < 131070u ? e : (e % kMod65535)];
}

[[nodiscard]] inline uint16_t gf16_mul_log(uint16_t a, uint16_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    const auto& tbl = gf16_log_exp_tables();
    return tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a]) +
                         static_cast<uint32_t>(tbl.log_table[b])];
}

[[nodiscard]] inline uint16_t gf16_div_log(uint16_t a, uint16_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    const auto& tbl = gf16_log_exp_tables();
    return tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a]) + kMod65535 -
                         static_cast<uint32_t>(tbl.log_table[b])];
}

[[nodiscard]] inline uint16_t gf16_inv_log(uint16_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const auto& tbl = gf16_log_exp_tables();
    return tbl.exp_table[kMod65535 - static_cast<uint32_t>(tbl.log_table[a])];
}

// ============================================================================
// 4. Iterated Quadratic Tower GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000)
//    beta = 0x20 * u = 0x2000 (Tr_{GF(2^16)/F_2}(0x2000) == 1).
//    Packing: a = a0 + a1*v = (b0 + b1*u) + (b2 + b3*u)*v
//             <-> uint32_t(a0) | (uint32_t(a1) << 16).
// ============================================================================

inline constexpr uint16_t kTower32Beta = 0x2000u;
static_assert(kTower32Beta == gf16_pack(0u, kTowerAlpha));
static_assert(gf16_trace_abs(kTower32Beta) == 1u);

[[nodiscard]] constexpr uint32_t gf32_pack(uint16_t a0, uint16_t a1) noexcept {
    return static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u);
}

[[nodiscard]] constexpr uint32_t gf32_pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept {
    return static_cast<uint32_t>(b0) |
           (static_cast<uint32_t>(b1) << 8u) |
           (static_cast<uint32_t>(b2) << 16u) |
           (static_cast<uint32_t>(b3) << 24u);
}

[[nodiscard]] constexpr uint16_t gf32_lo16(uint32_t a) noexcept {
    return static_cast<uint16_t>(a & 0xFFFFu);
}

[[nodiscard]] constexpr uint16_t gf32_hi16(uint32_t a) noexcept {
    return static_cast<uint16_t>(a >> 16u);
}

[[nodiscard]] constexpr uint8_t gf32_byte(uint32_t a, uint32_t plane) noexcept {
    if (plane >= 4u) {
        return 0u;
    }
    return static_cast<uint8_t>((a >> (plane * 8u)) & 0xFFu);
}

[[nodiscard]] constexpr uint32_t gf32_add(uint32_t a, uint32_t b) noexcept {
    return a ^ b;
}

[[nodiscard]] constexpr uint32_t gf32_sub(uint32_t a, uint32_t b) noexcept {
    return a ^ b;
}

// Frobenius phi_16(a) = a^{2^16} = (a0 ^ a1) + a1*v (since v^{2^16} = v + 1).
[[nodiscard]] constexpr uint32_t gf32_frobenius16(uint32_t a) noexcept {
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    return gf32_pack(static_cast<uint16_t>(a0 ^ a1), a1);
}

// Relative norm N_{GF(2^32)/GF(2^16)}(a) = a * phi_16(a) = a0*(a0^a1) ^ 0x2000*a1^2.
[[nodiscard]] constexpr uint16_t gf32_norm16(uint32_t a) noexcept {
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t t0 = gf16_mul(a0, static_cast<uint16_t>(a0 ^ a1));
    const uint16_t t1 = gf16_mul(kTower32Beta, gf16_square(a1));
    return static_cast<uint16_t>(t0 ^ t1);
}

[[nodiscard]] constexpr uint32_t gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t b0 = gf32_lo16(b);
    const uint16_t b1 = gf32_hi16(b);
    const uint16_t p0 = gf16_mul(a0, b0);
    const uint16_t p1 = gf16_mul(kTower32Beta, gf16_mul(a1, b1));
    const uint16_t p2 = gf16_mul(static_cast<uint16_t>(a0 ^ a1),
                                 static_cast<uint16_t>(b0 ^ b1));
    return gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

[[nodiscard]] constexpr uint32_t gf32_square(uint32_t a) noexcept {
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t a0_sq = gf16_square(a0);
    const uint16_t a1_sq = gf16_square(a1);
    return gf32_pack(static_cast<uint16_t>(a0_sq ^ gf16_mul(kTower32Beta, a1_sq)), a1_sq);
}

[[nodiscard]] constexpr uint32_t gf32_inv(uint32_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint16_t inv_n = gf16_inv(gf32_norm16(a));
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    return gf32_pack(gf16_mul(static_cast<uint16_t>(a0 ^ a1), inv_n),
                     gf16_mul(a1, inv_n));
}

[[nodiscard]] constexpr uint32_t gf32_div(uint32_t a, uint32_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return gf32_mul(a, gf32_inv(b));
}

// Fast runtime 3-log GF(2^32) multiplication using cached GF(2^16) log/exp tables.
// Guards the 3-log sum log(a1) + log(b1) + log(beta) against exceeding 2*65535 = 131070.
[[nodiscard]] inline uint32_t gf32_mul_log_with_tables(uint32_t a,
                                                       uint32_t b,
                                                       const Gf16LogExpTables& tbl) noexcept {
    const uint32_t log_beta = tbl.log_table[kTower32Beta];
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t b0 = gf32_lo16(b);
    const uint16_t b1 = gf32_hi16(b);
    const uint16_t p = (a0 == 0u || b0 == 0u)
        ? uint16_t{0u}
        : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a0]) +
                        static_cast<uint32_t>(tbl.log_table[b0])];
    uint16_t q = 0u;
    if (a1 != 0u && b1 != 0u) {
        uint32_t s = static_cast<uint32_t>(tbl.log_table[a1]) +
                     static_cast<uint32_t>(tbl.log_table[b1]) + log_beta;
        if (s >= 2u * kMod65535) {
            s -= kMod65535;
        }
        q = tbl.exp_table[s];
    }
    const uint16_t sa = static_cast<uint16_t>(a0 ^ a1);
    const uint16_t sb = static_cast<uint16_t>(b0 ^ b1);
    const uint16_t r = (sa == 0u || sb == 0u)
        ? uint16_t{0u}
        : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[sa]) +
                        static_cast<uint32_t>(tbl.log_table[sb])];
    return gf32_pack(static_cast<uint16_t>(p ^ q), static_cast<uint16_t>(p ^ r));
}

[[nodiscard]] inline uint32_t gf32_mul_log(uint32_t a, uint32_t b) noexcept {
    return gf32_mul_log_with_tables(a, b, gf16_log_exp_tables());
}

[[nodiscard]] inline uint32_t gf32_inv_log(uint32_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    const uint16_t s = static_cast<uint16_t>(a0 ^ a1);
    const uint16_t t0 = (a0 == 0u || s == 0u)
        ? uint16_t{0u}
        : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a0]) +
                        static_cast<uint32_t>(tbl.log_table[s])];
    const uint16_t a1_sq = gf16_square(a1);
    const uint16_t t1 = (a1_sq == 0u)
        ? uint16_t{0u}
        : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[kTower32Beta]) +
                        static_cast<uint32_t>(tbl.log_table[a1_sq])];
    const uint16_t norm = static_cast<uint16_t>(t0 ^ t1);
    const uint32_t log_inv_n = kMod65535 - static_cast<uint32_t>(tbl.log_table[norm]);
    const uint16_t r0 = (s == 0u) ? uint16_t{0u} : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[s]) + log_inv_n];
    const uint16_t r1 = (a1 == 0u) ? uint16_t{0u} : tbl.exp_table[static_cast<uint32_t>(tbl.log_table[a1]) + log_inv_n];
    return gf32_pack(r0, r1);
}

[[nodiscard]] constexpr uint32_t gf32_pow(uint32_t base, uint64_t exp) noexcept {
    if (exp == 0ull) {
        return 1u;
    }
    if (base == 0u) {
        return 0u;
    }
    exp %= 0xFFFFFFFFull;
    uint32_t result = 1u;
    uint32_t cur = base;
    while (exp > 0ull) {
        if ((exp & 1ull) != 0ull) {
            result = gf32_mul(result, cur);
        }
        cur = gf32_square(cur);
        exp >>= 1u;
    }
    return result;
}

// 2-level pre-folded Karatsuba GF(2^32) constant twiddle
enum class Twiddle32Kind : uint8_t {
    Zero = 0,
    One,
    GF256,
    GF65536,
    ImaginaryV,
    DiagonalV,
    General32
};

struct Tower32Twiddle {
    Tower16Twiddle m0{};
    Tower16Twiddle m1{};
    Tower16Twiddle m2{};
    Twiddle32Kind kind = Twiddle32Kind::Zero;
    uint8_t pad[3]{};
};

[[nodiscard]] constexpr Twiddle32Kind classify_gf32_twiddle(uint16_t w0, uint16_t w1) noexcept {
    if (w1 == 0u) {
        if (w0 == 0u) return Twiddle32Kind::Zero;
        if (w0 == 1u) return Twiddle32Kind::One;
        if ((w0 >> 8u) == 0u) return Twiddle32Kind::GF256;
        return Twiddle32Kind::GF65536;
    }
    if (w0 == 0u) return Twiddle32Kind::ImaginaryV;
    if (w0 == w1) return Twiddle32Kind::DiagonalV;
    return Twiddle32Kind::General32;
}

[[nodiscard]] constexpr Tower32Twiddle make_gf32_twiddle(uint32_t w) noexcept {
    const uint16_t w0 = gf32_lo16(w);
    const uint16_t w1 = gf32_hi16(w);
    const Twiddle32Kind kind = classify_gf32_twiddle(w0, w1);
    const Tower16Twiddle m0 = make_gf16_twiddle(w0);
    const Tower16Twiddle m1 = (w1 == 0u) ? Tower16Twiddle{}
                                         : make_gf16_twiddle(gf16_mul(kTower32Beta, w1));
    const Tower16Twiddle m2 = (w1 == 0u || w0 == w1)
                                  ? Tower16Twiddle{}
                                  : make_gf16_twiddle(static_cast<uint16_t>(w0 ^ w1));
    return Tower32Twiddle{m0, m1, m2, kind, {0u, 0u, 0u}};
}

[[nodiscard]] constexpr uint32_t gf32_mul_twiddle(uint32_t a, const Tower32Twiddle& tw) noexcept {
    const uint16_t a0 = gf32_lo16(a);
    const uint16_t a1 = gf32_hi16(a);
    switch (tw.kind) {
        case Twiddle32Kind::Zero:
            return 0u;
        case Twiddle32Kind::One:
            return a;
        case Twiddle32Kind::GF256:
            return gf32_pack4(
                gf8_mul(gf16_lo(a0), tw.m0.k0), gf8_mul(gf16_hi(a0), tw.m0.k0),
                gf8_mul(gf16_lo(a1), tw.m0.k0), gf8_mul(gf16_hi(a1), tw.m0.k0));
        case Twiddle32Kind::GF65536:
            return gf32_pack(gf16_mul_twiddle(a0, tw.m0), gf16_mul_twiddle(a1, tw.m0));
        case Twiddle32Kind::ImaginaryV: {
            const uint16_t s = static_cast<uint16_t>(a0 ^ a1);
            return gf32_pack(gf16_mul_twiddle(a1, tw.m1), gf16_mul_twiddle(s, tw.m2));
        }
        case Twiddle32Kind::DiagonalV: {
            const uint16_t p0 = gf16_mul_twiddle(a0, tw.m0);
            const uint16_t p1 = gf16_mul_twiddle(a1, tw.m1);
            return gf32_pack(static_cast<uint16_t>(p0 ^ p1), p0);
        }
        case Twiddle32Kind::General32: {
            const uint16_t s = static_cast<uint16_t>(a0 ^ a1);
            const uint16_t p0 = gf16_mul_twiddle(a0, tw.m0);
            const uint16_t p1 = gf16_mul_twiddle(a1, tw.m1);
            const uint16_t p2 = gf16_mul_twiddle(s, tw.m2);
            return gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
        }
    }
    return 0u;
}

// Flat 9-byte 2-level Karatsuba twiddle (compatible with SIMD PhiLCH32 kernels).
struct alignas(16) LinTw32 {
    uint8_t k[16]{};  // [m0.k0, m0.k1, m0.k2, m1.k0, m1.k1, m1.k2, m2.k0, m2.k1, m2.k2, 0..0]
};

[[nodiscard]] constexpr LinTw32 make_lin_tw32(uint32_t w) noexcept {
    const uint16_t w0 = gf32_lo16(w);
    const uint16_t w1 = gf32_hi16(w);
    const Tower16Twiddle m0 = make_gf16_twiddle(w0);
    const Tower16Twiddle m1 = make_gf16_twiddle(gf16_mul(kTower32Beta, w1));
    const Tower16Twiddle m2 = make_gf16_twiddle(static_cast<uint16_t>(w0 ^ w1));
    return LinTw32{{
        m0.k0, m0.k1, m0.k2,
        m1.k0, m1.k1, m1.k2,
        m2.k0, m2.k1, m2.k2,
        0u, 0u, 0u, 0u, 0u, 0u, 0u
    }};
}

// ============================================================================
// 5. 24-Dim Cantor Subspace W_24, Evaluation Map omega_i, Vanishing Poly s_j(x)
//    v_j = cb8[j], v_{8+j} = cb8[j]*u, v_{16+j} = cb8[j]*v  (j = 0..7)
//    omega_i = XOR_{j : (i >> j) & 1} v_j  (omega_0 = 0, omega_{i^e} = omega_i^omega_e)
//    s_0(x) = x, s_{j+1}(x) = s_j(x)^2 ^ s_j(x)
// ============================================================================

struct Omega8Tables {
    uint8_t fwd[256]{};
    uint8_t inv[256]{};
};

constexpr Omega8Tables make_omega8_tables() noexcept {
    Omega8Tables t{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint8_t acc = 0u;
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            if (((i >> bit) & 1u) != 0u) {
                acc = static_cast<uint8_t>(acc ^ kCantor8[bit]);
            }
        }
        t.fwd[i] = acc;
        t.inv[acc] = static_cast<uint8_t>(i);
    }
    return t;
}

inline constexpr Omega8Tables kOmega8Tables = make_omega8_tables();

[[nodiscard]] constexpr uint8_t omega8(uint8_t idx) noexcept {
    return kOmega8Tables.fwd[idx];
}

[[nodiscard]] constexpr uint16_t omega16(uint16_t idx) noexcept {
    return gf16_pack(kOmega8Tables.fwd[idx & 0xFFu], kOmega8Tables.fwd[idx >> 8u]);
}

[[nodiscard]] constexpr uint32_t omega32(uint32_t idx) noexcept {
    return gf32_pack4(kOmega8Tables.fwd[idx & 0xFFu],
                      kOmega8Tables.fwd[(idx >> 8u) & 0xFFu],
                      kOmega8Tables.fwd[(idx >> 16u) & 0xFFu],
                      kOmega8Tables.fwd[idx >> 24u]);
}

[[nodiscard]] constexpr uint8_t omega8_index(uint8_t x) noexcept {
    return kOmega8Tables.inv[x];
}

[[nodiscard]] constexpr uint16_t omega16_index(uint16_t x) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(kOmega8Tables.inv[gf16_lo(x)]) |
        static_cast<uint16_t>(static_cast<uint16_t>(kOmega8Tables.inv[gf16_hi(x)]) << 8u));
}

// Exact inverse bijection GF(2^32) -> uint32_t across ALL 2^32 field elements.
[[nodiscard]] constexpr uint32_t omega32_index(uint32_t x) noexcept {
    return static_cast<uint32_t>(kOmega8Tables.inv[x & 0xFFu]) |
           (static_cast<uint32_t>(kOmega8Tables.inv[(x >> 8u) & 0xFFu]) << 8u) |
           (static_cast<uint32_t>(kOmega8Tables.inv[(x >> 16u) & 0xFFu]) << 16u) |
           (static_cast<uint32_t>(kOmega8Tables.inv[x >> 24u]) << 24u);
}

constexpr std::array<uint32_t, kMaxTowerDim> make_tower_basis() noexcept {
    std::array<uint32_t, kMaxTowerDim> v{};
    for (uint32_t j = 0u; j < 8u; ++j) {
        v[j] = static_cast<uint32_t>(kCantor8[j]);
        v[8u + j] = static_cast<uint32_t>(kCantor8[j]) << 8u;
        v[16u + j] = static_cast<uint32_t>(kCantor8[j]) << 16u;
        v[24u + j] = static_cast<uint32_t>(kCantor8[j]) << 24u;
    }
    return v;
}

inline constexpr std::array<uint32_t, kMaxTowerDim> kTowerBasis = make_tower_basis();

// Direct Artin-Schreier recurrence s_0(x) = x, s_{j+1}(x) = s_j(x)^2 ^ s_j(x).
[[nodiscard]] constexpr uint8_t eval_s_direct_gf8(uint32_t j, uint8_t x) noexcept {
    uint8_t y = x;
    for (uint32_t r = 0u; r < j; ++r) {
        y = static_cast<uint8_t>(gf8_square(y) ^ y);
    }
    return y;
}

[[nodiscard]] constexpr uint16_t eval_s_direct_gf16(uint32_t j, uint16_t x) noexcept {
    uint16_t y = x;
    for (uint32_t r = 0u; r < j; ++r) {
        y = static_cast<uint16_t>(gf16_square(y) ^ y);
    }
    return y;
}

[[nodiscard]] constexpr uint32_t eval_s_direct_gf32(uint32_t j, uint32_t x) noexcept {
    uint32_t y = x;
    for (uint32_t r = 0u; r < j; ++r) {
        y = gf32_square(y) ^ y;
    }
    return y;
}

// Fast subfield-collapsed evaluation of s_j(x) exploiting:
//   - s_8(a0 + a1*u)   = a1 in GF(2^8)  (exact on GF(2^16))
//   - s_16(A0 + A1*v)  = A1 in GF(2^16) (exact on GF(2^32))
//   - s_24(x)          = x >> 24 in GF(2^8) (exact on ALL of GF(2^32))
[[nodiscard]] constexpr uint8_t eval_s_gf8(uint32_t j, uint8_t x) noexcept {
    if (j >= 8u) {
        return 0u;
    }
    return eval_s_direct_gf8(j, x);
}

[[nodiscard]] constexpr uint16_t eval_s_gf16(uint32_t j, uint16_t x) noexcept {
    if (j >= 16u) {
        return 0u;
    }
    if (j >= 8u) {
        return static_cast<uint16_t>(eval_s_gf8(j - 8u, gf16_hi(x)));
    }
    return eval_s_direct_gf16(j, x);
}

[[nodiscard]] constexpr uint32_t eval_s_gf32(uint32_t j, uint32_t x) noexcept {
    if (j >= 32u) {
        return 0u;
    }
    if (j >= 24u) {
        return static_cast<uint32_t>(eval_s_gf8(j - 24u, static_cast<uint8_t>(x >> 24u)));
    }
    if (j >= 16u) {
        return static_cast<uint32_t>(eval_s_gf16(j - 16u, gf32_hi16(x)));
    }
    return eval_s_direct_gf32(j, x);
}

// Precomputed 32-stage LCH/PhiLCH basis vanishing & binary-increment twiddle diff tables.
struct TowerLchTables {
    uint32_t s_basis[kMaxTowerDim][kMaxTowerDim]{};  // s_basis[j][k] = s_j(v_k)
    uint32_t tw_diff[kMaxTowerDim][kMaxTowerDim]{};  // tw_diff[st][m] = XOR_{r=0..m} s_st(v_{st+1+r})
};

constexpr TowerLchTables make_tower_lch_tables() noexcept {
    TowerLchTables t{};
    for (uint32_t k = 0u; k < kMaxTowerDim; ++k) {
        t.s_basis[0][k] = kTowerBasis[k];
    }
    for (uint32_t j = 0u; j + 1u < kMaxTowerDim; ++j) {
        for (uint32_t k = 0u; k < kMaxTowerDim; ++k) {
            const uint32_t sv = t.s_basis[j][k];
            t.s_basis[j + 1u][k] = gf32_square(sv) ^ sv;
        }
    }
    for (uint32_t st = 0u; st < kMaxTowerDim; ++st) {
        uint32_t pref = 0u;
        for (uint32_t m = 0u; st + 1u + m < kMaxTowerDim; ++m) {
            pref ^= t.s_basis[st][st + 1u + m];
            t.tw_diff[st][m] = pref;
        }
    }
    return t;
}

inline constexpr TowerLchTables kTowerLchTables = make_tower_lch_tables();

// Compile-time algebraic proof of the full 32-dimensional Artin-Schreier Cantor basis (2^32 elements).
constexpr bool verify_tower_cantor32_constexpr() noexcept {
    for (uint32_t j = 0u; j < kMaxTowerDim; ++j) {
        if (kTowerLchTables.s_basis[j][j] != 1u) {
            return false;
        }
        for (uint32_t k = 0u; k < j; ++k) {
            if (kTowerLchTables.s_basis[j][k] != 0u) {
                return false;
            }
        }
    }
    // Every even stage pair (2r, 2r+1) for r = 0..15 is exact F_4-decoupled with w = kF4_W (0xD7 under 0x11D).
    for (uint32_t j = 0u; j < kMaxTowerDim; j += 2u) {
        if (kTowerLchTables.s_basis[j][j + 1u] != kF4_W) {
            return false;
        }
    }
    // Verify s_{8+r}(v_k) == s_r(s_8(v_k)), s_{16+r}(v_k) == s_r(s_16(v_k)), and s_{24+r}(v_k) == s_r(s_24(v_k)).
    for (uint32_t r = 0u; r < 8u; ++r) {
        for (uint32_t k = 0u; k < kMaxTowerDim; ++k) {
            if (kTowerLchTables.s_basis[8u + r][k] !=
                eval_s_gf32(r, kTowerLchTables.s_basis[8u][k])) {
                return false;
            }
            if (kTowerLchTables.s_basis[16u + r][k] !=
                eval_s_gf32(r, kTowerLchTables.s_basis[16u][k])) {
                return false;
            }
            if (kTowerLchTables.s_basis[24u + r][k] !=
                eval_s_gf32(r, kTowerLchTables.s_basis[24u][k])) {
                return false;
            }
        }
    }
    return true;
}

static_assert(verify_tower_cantor32_constexpr(),
              "32-dim Artin-Schreier Cantor basis failed compile-time algebraic invariants");

// Fast s_j(omega_idx) via F_2-linearity over precomputed s_basis[j][*] for ANY 32-bit idx.
[[nodiscard]] constexpr uint32_t eval_s_omega(uint32_t j, uint32_t idx) noexcept {
    if (j >= kMaxTowerDim) {
        return 0u;
    }
    uint32_t acc = 0u;
    uint32_t bits = idx >> j;
    while (bits != 0u) {
        const uint32_t k = baseline_ctz32(bits);
        acc ^= kTowerLchTables.s_basis[j][j + k];
        bits &= bits - 1u;
    }
    return acc;
}

// LCH/PhiLCH butterfly twiddle at stage `st` for group index aligned to 2^(st+1):
//   w = s_st(omega_{blk_idx & ~((1 << (st+1)) - 1)}).
[[nodiscard]] constexpr uint32_t lch_twiddle_idx(uint32_t st, uint32_t blk_idx) noexcept {
    if (st >= kMaxTowerDim - 1u) {
        return 0u;
    }
    uint32_t acc = 0u;
    uint32_t bits = blk_idx >> (st + 1u);
    while (bits != 0u) {
        const uint32_t k = baseline_ctz32(bits);
        const uint32_t col = st + 1u + k;
        if (col < kMaxTowerDim) {
            acc ^= kTowerLchTables.s_basis[st][col];
        }
        bits &= bits - 1u;
    }
    return acc;
}

// Twiddle for arbitrary coset shift `shift_elem` plus local block index `local_blk`:
//   w = s_st(shift_elem) ^ s_st(omega_{local_blk & ~((1<<(st+1))-1)}).
[[nodiscard]] constexpr uint8_t lch_twiddle_gf8(uint32_t st,
                                                uint8_t shift_elem,
                                                uint32_t local_blk) noexcept {
    if (st >= 8u) {
        return 0u;
    }
    return static_cast<uint8_t>(eval_s_gf8(st, shift_elem) ^
                                static_cast<uint8_t>(lch_twiddle_idx(st, local_blk & 0xFFu)));
}

[[nodiscard]] constexpr uint16_t lch_twiddle_gf16(uint32_t st,
                                                  uint16_t shift_elem,
                                                  uint32_t local_blk) noexcept {
    if (st >= 16u) {
        return 0u;
    }
    return static_cast<uint16_t>(eval_s_gf16(st, shift_elem) ^
                                 static_cast<uint16_t>(lch_twiddle_idx(st, local_blk & 0xFFFFu)));
}

[[nodiscard]] constexpr uint32_t lch_twiddle_gf32(uint32_t st,
                                                  uint32_t shift_elem,
                                                  uint32_t local_blk) noexcept {
    if (st >= kMaxTowerDim) {
        return 0u;
    }
    return eval_s_gf32(st, shift_elem) ^ lch_twiddle_idx(st, local_blk);
}

// O(1) incremental twiddle delta when advancing butterfly group g -> g + 1:
//   tw ^= lch_twiddle_diff(st, baseline_ctz32(g + 1)).
[[nodiscard]] constexpr uint32_t lch_twiddle_diff(uint32_t st, uint32_t ctz_g) noexcept {
    if (st >= kMaxTowerDim || ctz_g >= kMaxTowerDim) {
        return 0u;
    }
    return kTowerLchTables.tw_diff[st][ctz_g];
}

// Dynamic subfield-collapse tier for stage `st` inside a size-2^dim transform
// shifted by `shift_elem` (determines whether all twiddles fit in GF(2^8), GF(2^16), or GF(2^32)).
[[nodiscard]] constexpr Tier stage_tier_for_shift(uint32_t st,
                                                  uint32_t shift_elem,
                                                  uint32_t dim) noexcept {
    if (st >= kMaxTowerDim) {
        return Tier::Tier32;
    }
    uint32_t mask_or = eval_s_gf32(st, shift_elem);
    const uint32_t lim = (dim < kMaxTowerDim) ? dim : kMaxTowerDim;
    for (uint32_t k = st + 1u; k < lim; ++k) {
        mask_or |= kTowerLchTables.s_basis[st][k];
    }
    if ((mask_or >> 8u) == 0u) {
        return Tier::Tier8;
    }
    if ((mask_or >> 16u) == 0u) {
        return Tier::Tier16;
    }
    return Tier::Tier32;
}

// ============================================================================
// 6. Zero-Safe Batch Inversion (All 3 Tiers)
//    Computes out[i] = in[i]^{-1} with inv(0) = 0.
//    - GF(2^8) and GF(2^16): single-pass direct table lookups (fully overlap-safe:
//      disjoint, exact alias `out == in`, and left/right shifted overlaps).
//    - GF(2^32): Montgomery batch inversion (1 inverse + <= 3*n log-domain
//      multiplications; `out` must not alias `in`).
// ============================================================================

inline void batch_inv_gf8(const uint8_t* in, uint8_t* out, size_t n) noexcept {
    if (n == 0u || !in || !out) {
        return;
    }
    const uint8_t* const inv_tbl = kGf8Tables.inv_table;
    const std::less<const uint8_t*> ptr_lt{};
    if (ptr_lt(in, out) && ptr_lt(out, in + n)) {
        for (size_t i = n; i-- > 0u;) {
            out[i] = inv_tbl[in[i]];
        }
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        out[i] = inv_tbl[in[i]];
    }
}

inline void batch_inv_gf16(const uint16_t* in, uint16_t* out, size_t n) noexcept {
    if (n == 0u || !in || !out) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint16_t* const log_tbl = tbl.log_table;
    const uint16_t* const exp_tbl = tbl.exp_table;
    const std::less<const uint16_t*> ptr_lt{};
    if (ptr_lt(in, out) && ptr_lt(out, in + n)) {
        for (size_t i = n; i-- > 0u;) {
            const uint16_t v = in[i];
            const uint16_t inv_v = exp_tbl[kMod65535 - static_cast<uint32_t>(log_tbl[v])];
            out[i] = (v == 0u) ? uint16_t{0u} : inv_v;
        }
        return;
    }
    for (size_t i = 0u; i < n; ++i) {
        const uint16_t v = in[i];
        const uint16_t inv_v = exp_tbl[kMod65535 - static_cast<uint32_t>(log_tbl[v])];
        out[i] = (v == 0u) ? uint16_t{0u} : inv_v;
    }
}

inline void batch_inv_gf32(const uint32_t* in, uint32_t* out, size_t n) noexcept {
    if (n == 0u || !in || !out) {
        return;
    }
    if (n == 1u) {
        out[0] = gf32_inv_log(in[0]);
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    uint32_t acc = 1u;
    for (size_t i = 0u; i < n; ++i) {
        out[i] = acc;
        if (in[i] != 0u) {
            acc = gf32_mul_log_with_tables(acc, in[i], tbl);
        }
    }
    uint32_t inv_acc = gf32_inv_log(acc);
    for (size_t i = n; i-- > 0u;) {
        if (in[i] != 0u) {
            const uint32_t prefix = out[i];
            out[i] = gf32_mul_log_with_tables(inv_acc, prefix, tbl);
            inv_acc = gf32_mul_log_with_tables(inv_acc, in[i], tbl);
        } else {
            out[i] = 0u;
        }
    }
}

inline void batch_inv_inplace_gf8(uint8_t* data, uint8_t* scratch, size_t n) noexcept {
    (void)scratch;
    if (n == 0u || !data) {
        return;
    }
    const uint8_t* const inv_tbl = kGf8Tables.inv_table;
    for (size_t i = 0u; i < n; ++i) {
        data[i] = inv_tbl[data[i]];
    }
}

inline void batch_inv_inplace_gf16(uint16_t* data, uint16_t* scratch, size_t n) noexcept {
    (void)scratch;
    if (n == 0u || !data) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    const uint16_t* const log_tbl = tbl.log_table;
    const uint16_t* const exp_tbl = tbl.exp_table;
    for (size_t i = 0u; i < n; ++i) {
        const uint16_t v = data[i];
        const uint16_t inv_v = exp_tbl[kMod65535 - static_cast<uint32_t>(log_tbl[v])];
        data[i] = (v == 0u) ? uint16_t{0u} : inv_v;
    }
}

// `scratch` must hold >= `n` uint32_t elements and be disjoint from `data` when `n > 1`.
inline void batch_inv_inplace_gf32(uint32_t* data, uint32_t* scratch, size_t n) noexcept {
    if (n == 0u || !data) {
        return;
    }
    if (n == 1u) {
        data[0] = gf32_inv_log(data[0]);
        return;
    }
    if (!scratch) {
        return;
    }
    const auto& tbl = gf16_log_exp_tables();
    uint32_t acc = 1u;
    for (size_t i = 0u; i < n; ++i) {
        scratch[i] = acc;
        if (data[i] != 0u) {
            acc = gf32_mul_log_with_tables(acc, data[i], tbl);
        }
    }
    uint32_t inv_acc = gf32_inv_log(acc);
    for (size_t i = n; i-- > 0u;) {
        const uint32_t v = data[i];
        if (v != 0u) {
            data[i] = gf32_mul_log_with_tables(inv_acc, scratch[i], tbl);
            inv_acc = gf32_mul_log_with_tables(inv_acc, v, tbl);
        } else {
            data[i] = 0u;
        }
    }
}

// ============================================================================
// 7. End-Around-Carry Arithmetic & FWHT mod 255 and mod 65535
//    All outputs are strictly canonical: [0, 254] for mod 255,
//    [0, 65534] for mod 65535.
// ============================================================================

[[nodiscard]] constexpr uint32_t canon_mod255(uint32_t v) noexcept {
    v = (v & 0xFFFFu) + (v >> 16u);
    v = (v & 0xFFu) + (v >> 8u);
    v = (v & 0xFFu) + (v >> 8u);
    return (v + ((v + 1u) >> 8u)) & 0xFFu;
}

// Precondition for add_mod255 / sub_mod255 / mul_mod255: inputs a, b must be canonical (< 255).
[[nodiscard]] constexpr uint32_t add_mod255(uint32_t a, uint32_t b) noexcept {
    const uint32_t s = a + b;
    return (s + ((s + 1u) >> 8u)) & 0xFFu;
}

[[nodiscard]] constexpr uint32_t sub_mod255(uint32_t a, uint32_t b) noexcept {
    const uint32_t d = a - b;
    return (d - (d >> 31u)) & 0xFFu;
}

[[nodiscard]] constexpr uint32_t mul_mod255(uint32_t a, uint32_t b) noexcept {
    const uint32_t p = a * b;
    const uint32_t t = (p & 0xFFu) + (p >> 8u);
    return (t + ((t + 1u) >> 8u)) & 0xFFu;
}

// Multiplicative inverse of power-of-two n = 2^k modulo 255: 2^{(8 - (k mod 8)) mod 8}.
[[nodiscard]] constexpr uint32_t inv_pow2_mod255(size_t n) noexcept {
    if (n <= 1u) {
        return 1u;
    }
    const uint32_t k = baseline_ctz_size(n);
    const uint32_t r = (8u - (k & 7u)) & 7u;
    return uint32_t{1u} << r;
}

[[nodiscard]] constexpr uint32_t canon_mod65535(uint32_t v) noexcept {
    v = (v & 0xFFFFu) + (v >> 16u);
    v = (v & 0xFFFFu) + (v >> 16u);
    return (v + ((v + 1u) >> 16u)) & 0xFFFFu;
}

// Precondition for add_mod65535 / sub_mod65535 / mul_mod65535: inputs a, b must be canonical (< 65535).
[[nodiscard]] constexpr uint32_t add_mod65535(uint32_t a, uint32_t b) noexcept {
    const uint32_t s = a + b;
    return (s + ((s + 1u) >> 16u)) & 0xFFFFu;
}

[[nodiscard]] constexpr uint32_t sub_mod65535(uint32_t a, uint32_t b) noexcept {
    const uint32_t d = a - b;
    return (d - (d >> 31u)) & 0xFFFFu;
}

[[nodiscard]] constexpr uint32_t mul_mod65535(uint32_t a, uint32_t b) noexcept {
    const uint32_t p = a * b;
    const uint32_t t = (p & 0xFFFFu) + (p >> 16u);
    return (t + ((t + 1u) >> 16u)) & 0xFFFFu;
}

// Multiplicative inverse of power-of-two n = 2^k modulo 65535: 2^{(16 - (k mod 16)) mod 16}.
[[nodiscard]] constexpr uint32_t inv_pow2_mod65535(size_t n) noexcept {
    if (n <= 1u) {
        return 1u;
    }
    const uint32_t k = baseline_ctz_size(n);
    const uint32_t r = (16u - (k & 15u)) & 15u;
    return uint32_t{1u} << r;
}

// Runtime-dispatched (respects active_isa()) in-place FWHT:
// `n` must be a power of two (no-op for n == 0 or non-power-of-two; canonicalizes data[0] for n == 1).
void fwht_mod255(uint32_t* data, size_t n) noexcept;
void fwht_mod65535(uint32_t* data, size_t n) noexcept;

// Runtime-dispatched pointwise modular product `dst[i] = canon(dst[i] * rhs[i])` for arbitrary `n`.
// Supports disjoint ranges, exact alias (`dst == rhs`), and arbitrary partial overlap.
void mul_mod255_array(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;
void mul_mod65535_array(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;

// Explicit Scalar (and x86 AVX2 / AVX-512, ARM64 NEON) entry points (for differential testing & microbenchmarks).
void fwht_mod255_scalar(uint32_t* data, size_t n) noexcept;
void fwht_mod65535_scalar(uint32_t* data, size_t n) noexcept;
void mul_mod255_array_scalar(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;
void mul_mod65535_array_scalar(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;

#if defined(__aarch64__) || defined(_M_ARM64)
void fwht_mod255_neon(uint32_t* data, size_t n) noexcept;
void fwht_mod65535_neon(uint32_t* data, size_t n) noexcept;
void mul_mod255_array_neon(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;
void mul_mod65535_array_neon(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
void fwht_mod255_avx2(uint32_t* data, size_t n) noexcept;
void fwht_mod65535_avx2(uint32_t* data, size_t n) noexcept;
void mul_mod255_array_avx2(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;
void mul_mod65535_array_avx2(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;

void fwht_mod255_avx512(uint32_t* data, size_t n) noexcept;
void fwht_mod65535_avx512(uint32_t* data, size_t n) noexcept;
void mul_mod255_array_avx512(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;
void mul_mod65535_array_avx512(uint32_t* dst, const uint32_t* rhs, size_t n) noexcept;
#endif

// Exact XOR-convolution over Z/255Z and Z/65535Z:
//   f_inout[m] = sum_{e=0}^{n-1} f_in[e] * g_in[m ^ e]  (mod M).
// Preconditions: `n` is a power of two (no-op otherwise); `scratch` holds >= `n`
// uint32_t elements and must not alias `f_inout` or `g_in`.
void fwht_convolve_mod255(uint32_t* f_inout,
                          const uint32_t* g_in,
                          uint32_t* scratch,
                          size_t n) noexcept;

void fwht_convolve_mod65535(uint32_t* f_inout,
                            const uint32_t* g_in,
                            uint32_t* scratch,
                            size_t n) noexcept;

// Precompute normalized Walsh-domain locator kernel g_hat[0..domain_n-1]
// (already scaled by domain_n^{-1} mod M) for coset shift `eval_shift`.
void build_locator_fwht_kernel_gf8(size_t domain_n,
                                   uint8_t eval_shift,
                                   uint32_t* out_kernel_hat) noexcept;

void build_locator_fwht_kernel_gf16(size_t domain_n,
                                    uint16_t eval_shift,
                                    uint32_t* out_kernel_hat) noexcept;

// Evaluate monic locator L(x) = prod_{e : root_mask[e] != 0} (x ^ omega_e)
// at points x_m = eval_shift ^ omega_m (m in [0, domain_n)):
//   - If x_m is NOT a root of L: out_vals[m] = L(x_m)
//   - If x_m IS a root of L:     out_vals[m] = L'(x_m)
// Uses zero heap allocations (`scratch_n` >= domain_n; `scratch_2n` >= 2*domain_n).
void eval_locator_gf8_fwht_precomputed(const uint8_t* root_mask,
                                       size_t domain_n,
                                       const uint32_t* kernel_hat,
                                       uint8_t* out_vals,
                                       uint32_t* scratch_n) noexcept;

void eval_locator_gf16_fwht_precomputed(const uint8_t* root_mask,
                                        size_t domain_n,
                                        const uint32_t* kernel_hat,
                                        uint16_t* out_vals,
                                        uint32_t* scratch_n) noexcept;

void eval_locator_gf8_fwht(const uint8_t* root_mask,
                           size_t domain_n,
                           uint8_t eval_shift,
                           uint8_t* out_vals,
                           uint32_t* scratch_2n) noexcept;

void eval_locator_gf16_fwht(const uint8_t* root_mask,
                            size_t domain_n,
                            uint16_t eval_shift,
                            uint16_t* out_vals,
                            uint32_t* scratch_2n) noexcept;

}  // namespace serval
