// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Portable baseline-ISA scalar v2_stream compute leaves covering M2-DEC, R4, T32, and T64:
//   - Precomputed 64 KiB constexpr GF(2^8) direct multiplication table (`kGf8Mul.row[c][x]`)
//     in .rodata (0 .init_array, 0 runtime table-build overhead, 0 store-to-load stalls)
//     with 4x-unrolled byte sweeps for R4 / M2 / GF16 / GF32 streaming kernels
//   - Branchless 4x-unrolled GF(2^16) log/exp tower Karatsuba (`serval::gf16_log_exp_tables()`)
//     with consteval pre-expanded 128-entry twiddles for 64-byte T32 & T64 leaves
//   - 100% baseline ISA pure: ZERO SIMD extensions, ZERO COMDAT, ZERO weak FUNC, ZERO .init_array.

#include "internal/core/tower.hpp"
#include "internal/kernels/kernels.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <bit>
#include <cstring>

namespace {

// ============================================================================
// Constexpr Direct GF(2^8) Multiplication Table (.rodata, 0 .init_array)
// ============================================================================

consteval uint8_t gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) p ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b = static_cast<uint8_t>(b >> 1u);
    }
    return p;
}

using Gf8Mul256Table = serval::detail::Gf8Mul256Table;

consteval Gf8Mul256Table make_gf8_mul256_ce() noexcept {
    Gf8Mul256Table t{};
    // Precompute log/exp locally inside consteval so 65,536-entry fill compiles in < 20 ms.
    uint8_t exp_t[512]{};
    uint16_t log_t[256]{};
    log_t[0] = 512u;
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        exp_t[i] = cur;
        exp_t[i + 255u] = cur;
        log_t[cur] = static_cast<uint16_t>(i);
        cur = gf8_mul_ce(cur, 0x02u);
    }
    for (uint32_t c = 1u; c < 256u; ++c) {
        const uint32_t lc = log_t[c];
        for (uint32_t x = 1u; x < 256u; ++x) {
            t.row[c][x] = exp_t[lc + log_t[x]];
        }
    }
    const uint8_t alpha2 = t.row[0x20u][0x20u];  // 0x74 mod 0x11D
    for (uint32_t c = 0u; c < 256u; ++c) {
        t.a20[c] = t.row[0x20u][c];
        t.a6c[c] = t.row[alpha2][c];
    }
    return t;
}

consteval Gf8Mul256Table make_shared_gf8_ce_wrap() noexcept { return make_gf8_mul256_ce(); }
}  // namespace

namespace serval::detail {
extern constexpr Gf8Mul256Table kSharedGf8Mul = make_shared_gf8_ce_wrap();
}  // namespace serval::detail

namespace {
static constexpr const Gf8Mul256Table& kGf8MulCe = ::serval::detail::kSharedGf8Mul;

consteval uint8_t gf8_inv_ce(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    for (uint32_t b = 1u; b < 256u; ++b) {
        if (kGf8MulCe.row[a][b] == 1u) return static_cast<uint8_t>(b);
    }
    return 0u;
}

consteval uint16_t gf16_mul_ce(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = kGf8MulCe.row[b0][a0];
    const uint8_t p1 = kGf8MulCe.a20[kGf8MulCe.row[b1][a1]];
    const uint8_t p2 = kGf8MulCe.row[static_cast<uint8_t>(b0 ^ b1)][static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p1) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p2) << 8u));
}

consteval uint16_t gf16_inv_ce(uint16_t a) noexcept {
    if (a == 0u) return 0u;
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t norm = static_cast<uint8_t>(
        kGf8MulCe.row[static_cast<uint8_t>(a0 ^ a1)][a0] ^
        kGf8MulCe.a20[kGf8MulCe.row[a1][a1]]);
    const uint8_t inv_n = gf8_inv_ce(norm);
    const uint8_t lo = kGf8MulCe.row[inv_n][static_cast<uint8_t>(a0 ^ a1)];
    const uint8_t hi = kGf8MulCe.row[inv_n][a1];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

consteval uint32_t gf32_inv_ce(uint32_t a) noexcept {
    if (a == 0u) return 0u;
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t norm = static_cast<uint16_t>(
        gf16_mul_ce(a0, static_cast<uint16_t>(a0 ^ a1)) ^
        gf16_mul_ce(0x2000u, gf16_mul_ce(a1, a1)));
    const uint16_t inv_n = gf16_inv_ce(norm);
    const uint16_t lo = gf16_mul_ce(static_cast<uint16_t>(a0 ^ a1), inv_n);
    const uint16_t hi = gf16_mul_ce(a1, inv_n);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}


// Pre-expanded GF(2^16) Karatsuba triples for T32 & T64 indexed kernels
struct Tw32Gf16 {
    uint16_t c0;
    uint16_t bc1;
    uint16_t cs;
};


consteval Tw32Gf16 make_tw32_gf16_ce(uint32_t w) noexcept {
    const uint16_t c0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t c1 = static_cast<uint16_t>(w >> 16u);
    return Tw32Gf16{c0, gf16_mul_ce(0x2000u, c1), static_cast<uint16_t>(c0 ^ c1)};
}

struct TinyTw16Tables {
    Tw32Gf16 tw32[128]{};
};

consteval TinyTw16Tables make_tiny_tw16_ce() noexcept {
    TinyTw16Tables tbl{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        tbl.tw32[z] = make_tw32_gf16_ce(gf32_inv_ce(0x80000000u ^ z));
    }
    return tbl;
}

static constexpr TinyTw16Tables kTinyTw16 = make_tiny_tw16_ce();

struct Tw32Entry {
    uint8_t k[9]{};
};

static SERVAL_FORCE_INLINE uint16_t gf16_mul_beta_rt(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kGf8MulCe.a6c[x1];
    const uint8_t hi = kGf8MulCe.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}


static SERVAL_FORCE_INLINE Tw32Gf16 make_tw32_gf16_rt(uint32_t w) noexcept {
    const uint16_t c0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t c1 = static_cast<uint16_t>(w >> 16u);
    return Tw32Gf16{c0, gf16_mul_beta_rt(c1), static_cast<uint16_t>(c0 ^ c1)};
}

static SERVAL_FORCE_INLINE Tw32Entry make_tw32_rt(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = gf16_mul_beta_rt(w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);
    const uint8_t a0 = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(w0 >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(bw1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(bw1 >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(ws & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(ws >> 8u);
    Tw32Entry e{};
    e.k[0] = a0; e.k[1] = kGf8MulCe.a20[a1]; e.k[2] = static_cast<uint8_t>(a0 ^ a1);
    e.k[3] = b0; e.k[4] = kGf8MulCe.a20[b1]; e.k[5] = static_cast<uint8_t>(b0 ^ b1);
    e.k[6] = c0; e.k[7] = kGf8MulCe.a20[c1]; e.k[8] = static_cast<uint8_t>(c0 ^ c1);
    return e;
}

static SERVAL_FORCE_INLINE uint64_t load_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, 8u);
    return v;
}

static SERVAL_FORCE_INLINE void store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, 8u);
}

// ============================================================================
// Direct Unpacked 4x-Unrolled Byte Sweeps on Precomputed serval::detail::kSharedGf8Mul.row[c]
// ============================================================================

static inline void scalar_xor_range(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    size_t off = 0u;
    for (; off + 8u <= n; off += 8u) {
        store_u64(dst + off, load_u64(dst + off) ^ load_u64(src + off));
    }
    for (; off < n; ++off) dst[off] ^= src[off];
}

static inline void scalar_mul_gf8_range(uint8_t* dst, const uint8_t* src, uint8_t c,
                                        size_t n, bool accumulate) noexcept {
    if (n == 0u) return;
    if (c == 0u) {
        if (!accumulate) std::memset(dst, 0, n);
        return;
    }
    if (c == 1u) {
        if (accumulate) {
            scalar_xor_range(dst, src, n);
        } else if (dst != src) {
            std::memcpy(dst, src, n);
        }
        return;
    }
    const uint8_t* const tbl = serval::detail::kSharedGf8Mul.row[c];
    size_t i = 0u;
    if (accumulate) {
        for (; i + 4u <= n; i += 4u) {
            dst[i + 0u] ^= tbl[src[i + 0u]];
            dst[i + 1u] ^= tbl[src[i + 1u]];
            dst[i + 2u] ^= tbl[src[i + 2u]];
            dst[i + 3u] ^= tbl[src[i + 3u]];
        }
        for (; i < n; ++i) dst[i] ^= tbl[src[i]];
    } else {
        for (; i + 4u <= n; i += 4u) {
            dst[i + 0u] = tbl[src[i + 0u]];
            dst[i + 1u] = tbl[src[i + 1u]];
            dst[i + 2u] = tbl[src[i + 2u]];
            dst[i + 3u] = tbl[src[i + 3u]];
        }
        for (; i < n; ++i) dst[i] = tbl[src[i]];
    }
}

static SERVAL_NOINLINE void scalar_mul_gf16_range(uint8_t* d0, uint8_t* d1,
                                         const uint8_t* s0, const uint8_t* s1,
                                         uint8_t k0, uint8_t k1, uint8_t k2,
                                         size_t n, bool accumulate) noexcept {
    if (n == 0u) return;
    if (k0 == 0u && k1 == 0u && k2 == 0u) {
        if (!accumulate) {
            std::memset(d0, 0, n);
            std::memset(d1, 0, n);
        }
        return;
    }
    if (k1 == 0u && k0 == k2) {
        scalar_mul_gf8_range(d0, s0, k0, n, accumulate);
        scalar_mul_gf8_range(d1, s1, k0, n, accumulate);
        return;
    }
    const uint8_t* const t0 = serval::detail::kSharedGf8Mul.row[k0];
    const uint8_t* const t1 = serval::detail::kSharedGf8Mul.row[k1];
    const uint8_t* const t2 = serval::detail::kSharedGf8Mul.row[k2];
    size_t i = 0u;
    if (accumulate) {
        for (; i + 4u <= n; i += 4u) {
            { const uint8_t a = s0[i + 0u], b = s1[i + 0u], m = t0[a]; d0[i + 0u] ^= static_cast<uint8_t>(m ^ t1[b]); d1[i + 0u] ^= static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
            { const uint8_t a = s0[i + 1u], b = s1[i + 1u], m = t0[a]; d0[i + 1u] ^= static_cast<uint8_t>(m ^ t1[b]); d1[i + 1u] ^= static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
            { const uint8_t a = s0[i + 2u], b = s1[i + 2u], m = t0[a]; d0[i + 2u] ^= static_cast<uint8_t>(m ^ t1[b]); d1[i + 2u] ^= static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
            { const uint8_t a = s0[i + 3u], b = s1[i + 3u], m = t0[a]; d0[i + 3u] ^= static_cast<uint8_t>(m ^ t1[b]); d1[i + 3u] ^= static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
        }
        for (; i < n; ++i) {
            const uint8_t a = s0[i], b = s1[i], m = t0[a];
            d0[i] ^= static_cast<uint8_t>(m ^ t1[b]);
            d1[i] ^= static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]);
        }
    } else {
        for (; i + 4u <= n; i += 4u) {
            { const uint8_t a = s0[i + 0u], b = s1[i + 0u], m = t0[a]; d0[i + 0u] = static_cast<uint8_t>(m ^ t1[b]); d1[i + 0u] = static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
            { const uint8_t a = s0[i + 1u], b = s1[i + 1u], m = t0[a]; d0[i + 1u] = static_cast<uint8_t>(m ^ t1[b]); d1[i + 1u] = static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
            { const uint8_t a = s0[i + 2u], b = s1[i + 2u], m = t0[a]; d0[i + 2u] = static_cast<uint8_t>(m ^ t1[b]); d1[i + 2u] = static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
            { const uint8_t a = s0[i + 3u], b = s1[i + 3u], m = t0[a]; d0[i + 3u] = static_cast<uint8_t>(m ^ t1[b]); d1[i + 3u] = static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]); }
        }
        for (; i < n; ++i) {
            const uint8_t a = s0[i], b = s1[i], m = t0[a];
            d0[i] = static_cast<uint8_t>(m ^ t1[b]);
            d1[i] = static_cast<uint8_t>(m ^ t2[static_cast<uint8_t>(a ^ b)]);
        }
    }
}

static inline void scalar_mul_gf16_c16_range(uint8_t* d0, uint8_t* d1,
                                             const uint8_t* s0, const uint8_t* s1,
                                             uint16_t c16, size_t n, bool accumulate) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    scalar_mul_gf16_range(d0, d1, s0, s1, b0, serval::detail::kSharedGf8Mul.a20[b1], static_cast<uint8_t>(b0 ^ b1), n, accumulate);
}

// ============================================================================
// 1. T32 & T64 64-Byte Planar Leaves (Branchless 4x-Unrolled GF(2^16) Log/Exp)
// ============================================================================

static SERVAL_FORCE_INLINE uint16_t gf16_mul_exp_nz(uint16_t a,
                                                     const uint16_t* log_tbl,
                                                     const uint16_t* exp_b) noexcept {
    if (a == 0u) [[unlikely]] return 0u;
    return exp_b[log_tbl[a]];
}

#if defined(__GNUC__) && !defined(__clang__)
#define SERVAL_SCALAR_NO_VEC __attribute__((optimize("no-tree-vectorize")))
#else
#define SERVAL_SCALAR_NO_VEC
#endif

static SERVAL_FORCE_INLINE SERVAL_SCALAR_NO_VEC void gf32_mac_16sym_gf16(
    uint16_t acc0[16], uint16_t acc1[16],
    const uint8_t* p, const Tw32Gf16& tw,
    const uint16_t* log_tbl, const uint16_t* exp_tbl) noexcept {
    const uint16_t* const e0 = exp_tbl + log_tbl[tw.c0];
    const uint16_t* const e1 = exp_tbl + log_tbl[tw.bc1];
    const uint16_t* const es = exp_tbl + log_tbl[tw.cs];
    if (tw.c0 != 0u && tw.bc1 != 0u && tw.cs != 0u) [[likely]] {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 0u; k < 16u; k += 4u) {
            auto step = [&](uint32_t j) noexcept {
                const uint16_t a0 = static_cast<uint16_t>(static_cast<uint16_t>(p[j]) |
                                                          static_cast<uint16_t>(static_cast<uint16_t>(p[32u + j]) << 8u));
                const uint16_t a1 = static_cast<uint16_t>(static_cast<uint16_t>(p[16u + j]) |
                                                          static_cast<uint16_t>(static_cast<uint16_t>(p[48u + j]) << 8u));
                const uint16_t p0 = gf16_mul_exp_nz(a0, log_tbl, e0);
                const uint16_t p1 = gf16_mul_exp_nz(a1, log_tbl, e1);
                const uint16_t p2 = gf16_mul_exp_nz(static_cast<uint16_t>(a0 ^ a1), log_tbl, es);
                acc0[j] = static_cast<uint16_t>(acc0[j] ^ p0 ^ p1);
                acc1[j] = static_cast<uint16_t>(acc1[j] ^ p0 ^ p2);
            };
            step(k + 0u);
            step(k + 1u);
            step(k + 2u);
            step(k + 3u);
        }
        return;
    }
    const bool z0 = (tw.c0 != 0u), z1 = (tw.bc1 != 0u), zs = (tw.cs != 0u);
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint16_t a0 = static_cast<uint16_t>(static_cast<uint16_t>(p[j]) |
                                                  static_cast<uint16_t>(static_cast<uint16_t>(p[32u + j]) << 8u));
        const uint16_t a1 = static_cast<uint16_t>(static_cast<uint16_t>(p[16u + j]) |
                                                  static_cast<uint16_t>(static_cast<uint16_t>(p[48u + j]) << 8u));
        const uint16_t p0 = (z0 && a0 != 0u) ? e0[log_tbl[a0]] : 0u;
        const uint16_t p1 = (z1 && a1 != 0u) ? e1[log_tbl[a1]] : 0u;
        const uint16_t as = static_cast<uint16_t>(a0 ^ a1);
        const uint16_t p2 = (zs && as != 0u) ? es[log_tbl[as]] : 0u;
        acc0[j] = static_cast<uint16_t>(acc0[j] ^ p0 ^ p1);
        acc1[j] = static_cast<uint16_t>(acc1[j] ^ p0 ^ p2);
    }
}


static inline SERVAL_SCALAR_NO_VEC void finish_gf32_16sym(uint8_t* dst, const uint16_t acc0[16], const uint16_t acc1[16],
                                     bool accumulate) noexcept {
    if (accumulate) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 0u; k < 16u; ++k) {
            dst[k] ^= static_cast<uint8_t>(acc0[k] & 0xFFu);
            dst[32u + k] ^= static_cast<uint8_t>(acc0[k] >> 8u);
            dst[16u + k] ^= static_cast<uint8_t>(acc1[k] & 0xFFu);
            dst[48u + k] ^= static_cast<uint8_t>(acc1[k] >> 8u);
        }
    } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t k = 0u; k < 16u; ++k) {
            dst[k] = static_cast<uint8_t>(acc0[k] & 0xFFu);
            dst[32u + k] = static_cast<uint8_t>(acc0[k] >> 8u);
            dst[16u + k] = static_cast<uint8_t>(acc1[k] & 0xFFu);
            dst[48u + k] = static_cast<uint8_t>(acc1[k] >> 8u);
        }
    }
}


}  // namespace

namespace serval::v2::stream {

SERVAL_SCALAR_NO_VEC void tiny_scale_gf32_64b_scalar(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
    if (c32 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c32 == 1u) {
        if (accumulate) {
            scalar_xor_range(dst, src, 64u);
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    uint16_t acc0[16]{};
    uint16_t acc1[16]{};
    gf32_mac_16sym_gf16(acc0, acc1, src, make_tw32_gf16_rt(c32), tbl.log_table, tbl.exp_table);
    finish_gf32_16sym(dst, acc0, acc1, accumulate);
}

SERVAL_SCALAR_NO_VEC void tiny_dot_gf32_64b_scalar(uint8_t* dst, const uint8_t* const* srcs,
                              const uint32_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        tiny_scale_gf32_64b_scalar(dst, srcs[0], coeffs[0], accumulate);
        return;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    uint16_t acc0[16]{};
    uint16_t acc1[16]{};
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t c = coeffs[i];
        if (c == 0u) continue;
        const uint8_t* const p = srcs[i];
        if (c == 1u) {
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#endif
            for (uint32_t k = 0u; k < 16u; ++k) {
                acc0[k] ^= static_cast<uint16_t>(static_cast<uint16_t>(p[k]) |
                                                 static_cast<uint16_t>(static_cast<uint16_t>(p[32u + k]) << 8u));
                acc1[k] ^= static_cast<uint16_t>(static_cast<uint16_t>(p[16u + k]) |
                                                 static_cast<uint16_t>(static_cast<uint16_t>(p[48u + k]) << 8u));
            }
        } else {
            gf32_mac_16sym_gf16(acc0, acc1, p, make_tw32_gf16_rt(c), tbl.log_table, tbl.exp_table);
        }
    }
    finish_gf32_16sym(dst, acc0, acc1, accumulate);
}

SERVAL_SCALAR_NO_VEC void tiny_dot_gf32_64b_indexed_scalar(uint8_t* dst, const uint8_t* const* srcs,
                                      const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    uint16_t acc0[16]{};
    uint16_t acc1[16]{};
    for (uint32_t i = 0u; i < cnt; ++i) {
        gf32_mac_16sym_gf16(acc0, acc1, srcs[i], kTinyTw16.tw32[z_idx[i] & 127u],
                            tbl.log_table, tbl.exp_table);
    }
    finish_gf32_16sym(dst, acc0, acc1, accumulate);
}




void stream_dot_gf16_1dst_scalar(uint8_t* dst, const uint8_t* const* srcs,
                                 const uint16_t* coeffs, uint32_t cnt,
                                 size_t coded_bytes, bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;
    if (cnt == 1u) {
        scalar_mul_gf16_c16_range(dst, dst_hi, srcs[0], srcs[0] + half, coeffs[0], half, accumulate);
        return;
    }
    bool has_dst_alias = false;
    uint16_t dst_c = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            has_dst_alias = true;
            dst_c = static_cast<uint16_t>(dst_c ^ coeffs[i]);
        }
    }
    if (has_dst_alias) {
        if (dst_c == 0u) {
            accumulate = false;
        } else {
            if (dst_c != 1u) {
                scalar_mul_gf16_c16_range(dst, dst_hi, dst, dst_hi, dst_c, half, false);
            }
            accumulate = true;
        }
    }
    constexpr size_t kStrip = 4096u;
    for (size_t strip = 0u; strip < half; strip += kStrip) {
        const size_t len = (half - strip > kStrip) ? kStrip : (half - strip);
        bool initialized = accumulate;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u || srcs[i] == dst) continue;
            scalar_mul_gf16_c16_range(dst + strip, dst_hi + strip,
                                      srcs[i] + strip, srcs[i] + half + strip,
                                      c, len, initialized);
            initialized = true;
        }
        if (!initialized) {
            std::memset(dst + strip, 0, len);
            std::memset(dst_hi + strip, 0, len);
        }
    }
}

SERVAL_SCALAR_NO_VEC void stream_xor3_buf_scalar(uint8_t* dst,
                                                 const uint8_t* src_a,
                                                 const uint8_t* src_b,
                                                 size_t coded_bytes) noexcept {
    size_t off = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; off + 32u <= coded_bytes; off += 32u) {
        store_u64(dst + off + 0u, load_u64(src_a + off + 0u) ^ load_u64(src_b + off + 0u));
        store_u64(dst + off + 8u, load_u64(src_a + off + 8u) ^ load_u64(src_b + off + 8u));
        store_u64(dst + off + 16u, load_u64(src_a + off + 16u) ^ load_u64(src_b + off + 16u));
        store_u64(dst + off + 24u, load_u64(src_a + off + 24u) ^ load_u64(src_b + off + 24u));
    }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; off + 8u <= coded_bytes; off += 8u) {
        store_u64(dst + off, load_u64(src_a + off) ^ load_u64(src_b + off));
    }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; off < coded_bytes; ++off) {
        dst[off] = static_cast<uint8_t>(src_a[off] ^ src_b[off]);
    }
}

SERVAL_SCALAR_NO_VEC void stream_xor_1dst_scalar(uint8_t* dst,
                                                 const uint8_t* const* srcs,
                                                 uint32_t cnt,
                                                 size_t coded_bytes,
                                                 bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }
    bool keep_dst = accumulate;
    bool any_alias = false;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            any_alias = true;
            keep_dst = !keep_dst;
        }
    }
    if (!keep_dst) std::memset(dst, 0, coded_bytes);
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (!any_alias || srcs[i] != dst) {
            scalar_xor_range(dst, srcs[i], coded_bytes);
        }
    }
}

SERVAL_SCALAR_NO_VEC void stream_scale_gf8_1src_scalar(uint8_t* dst,
                                                       const uint8_t* src,
                                                       uint8_t c8,
                                                       size_t coded_bytes,
                                                       bool accumulate) noexcept {
    scalar_mul_gf8_range(dst, src, c8, coded_bytes, accumulate);
}

SERVAL_SCALAR_NO_VEC void stream_scale_gf16_1src_scalar(uint8_t* dst,
                                                        const uint8_t* src,
                                                        uint16_t c16,
                                                        size_t coded_bytes,
                                                        bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if ((c16 >> 8u) == 0u) {
        scalar_mul_gf8_range(dst, src, static_cast<uint8_t>(c16), coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    scalar_mul_gf16_c16_range(dst, dst + half, src, src + half, c16, half, accumulate);
}

SERVAL_SCALAR_NO_VEC void stream_dot_gf8_1dst_scalar(uint8_t* dst,
                                                     const uint8_t* const* srcs,
                                                     const uint8_t* coeffs,
                                                     uint32_t cnt,
                                                     size_t coded_bytes,
                                                     bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }
    bool has_alias = false;
    uint8_t dst_c = accumulate ? 1u : 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (srcs[i] == dst) {
            has_alias = true;
            dst_c ^= coeffs[i];
        }
    }
    if (has_alias) {
        if (dst_c == 0u) {
            accumulate = false;
        } else {
            if (dst_c != 1u) scalar_mul_gf8_range(dst, dst, dst_c, coded_bytes, false);
            accumulate = true;
        }
    }
    const auto& mul = serval::detail::kSharedGf8Mul.row;
    const uint8_t* nz_p[64];
    uint8_t nz_c[64];
    constexpr size_t kStrip = 2048u;
    for (size_t st = 0u; st < coded_bytes; st += kStrip) {
        const size_t len = (coded_bytes - st > kStrip) ? kStrip : (coded_bytes - st);
        uint8_t* const d = dst + st;
        bool init = accumulate;
        uint32_t i = 0u;
        while (i < cnt) {
            uint32_t n = 0u;
            for (; i < cnt && n < 64u; ++i) {
                const uint8_t c = coeffs[i];
                if (c == 0u || srcs[i] == dst) continue;
                nz_p[n] = srcs[i] + st;
                nz_c[n] = c;
                ++n;
            }
            uint32_t k = 0u;
            for (; k + 4u <= n; k += 4u) {
                const uint8_t* const p0 = nz_p[k + 0u]; const uint8_t* const r0 = mul[nz_c[k + 0u]];
                const uint8_t* const p1 = nz_p[k + 1u]; const uint8_t* const r1 = mul[nz_c[k + 1u]];
                const uint8_t* const p2 = nz_p[k + 2u]; const uint8_t* const r2 = mul[nz_c[k + 2u]];
                const uint8_t* const p3 = nz_p[k + 3u]; const uint8_t* const r3 = mul[nz_c[k + 3u]];
                if (init) {
                    for (size_t b = 0u; b < len; ++b) {
                        d[b] ^= static_cast<uint8_t>(r0[p0[b]] ^ r1[p1[b]] ^ r2[p2[b]] ^ r3[p3[b]]);
                    }
                } else {
                    for (size_t b = 0u; b < len; ++b) {
                        d[b] = static_cast<uint8_t>(r0[p0[b]] ^ r1[p1[b]] ^ r2[p2[b]] ^ r3[p3[b]]);
                    }
                    init = true;
                }
            }
            for (; k < n; ++k) {
                scalar_mul_gf8_range(d, nz_p[k], nz_c[k], len, init);
                init = true;
            }
        }
        if (!init) std::memset(d, 0, len);
    }
}

SERVAL_SCALAR_NO_VEC void stream_mul_add_gf8_1src_scalar(uint8_t* const* dsts,
                                                         uint32_t cnt,
                                                         const uint8_t* src,
                                                         const uint8_t* coeffs,
                                                         size_t coded_bytes,
                                                         bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    for (uint32_t i = 0u; i < cnt; ++i) {
        scalar_mul_gf8_range(dsts[i], src, coeffs[i], coded_bytes, accumulate);
    }
}

SERVAL_SCALAR_NO_VEC void stream_mul_add_gf16_1src_scalar(uint8_t* const* dsts,
                                                          uint32_t cnt,
                                                          const uint8_t* src,
                                                          const uint16_t* coeffs,
                                                          size_t coded_bytes,
                                                          bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    for (uint32_t i = 0u; i < cnt; ++i) {
        stream_scale_gf16_1src_scalar(dsts[i], src, coeffs[i], coded_bytes, accumulate);
    }
}

SERVAL_SCALAR_NO_VEC void stream_v3_eval_cache_scalar(uint8_t* dst,
                                                      const uint8_t* wire_or_null,
                                                      uint8_t* crt_base,
                                                      const uint8_t* const* crt_ptrs_or_null,
                                                      const uint8_t* crt_coeffs,
                                                      uint32_t crt_cnt,
                                                      uint8_t* mom_base,
                                                      const uint16_t* wm16,
                                                      const uint8_t* const* patch_srcs,
                                                      const uint16_t* patch_s0,
                                                      const uint16_t* patch_s1,
                                                      const uint16_t* patch_s2,
                                                      const uint16_t* patch_yp4,
                                                      uint32_t patch_cnt,
                                                      size_t coded_bytes,
                                                      bool reverse_strips) noexcept {
    (void)reverse_strips;
    if (coded_bytes == 0u) return;
    if (patch_cnt > 0u) {
        stream_v3_patch_cache_batch_scalar(
            crt_base, mom_base, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes);
    }
    const uint8_t* const crt_contig_or_null = crt_base;
    if (wire_or_null != nullptr) {
        if (dst != wire_or_null) std::memcpy(dst, wire_or_null, coded_bytes);
    } else {
        std::memset(dst, 0, coded_bytes);
    }
    const uint8_t* nz_ptrs[104];
    uint8_t nz_c[104];
    uint32_t nz = 0u;
    if (((wm16[0] | wm16[1] | wm16[2] | wm16[3]) >> 8u) == 0u) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint8_t c8 = static_cast<uint8_t>(wm16[j] & 0xFFu);
            if (c8 != 0u) {
                nz_ptrs[nz] = mom_base + static_cast<size_t>(j) * coded_bytes;
                nz_c[nz] = c8;
                ++nz;
            }
        }
    } else {
        for (uint32_t j = 0u; j < 4u; ++j) {
            stream_scale_gf16_1src_scalar(dst, mom_base + static_cast<size_t>(j) * coded_bytes,
                                          wm16[j], coded_bytes, true);
        }
    }
    for (uint32_t i = 0u; i < crt_cnt; ++i) {
        const uint8_t c = crt_coeffs[i];
        if (c == 0u) continue;
        nz_ptrs[nz] = (crt_ptrs_or_null != nullptr)
                          ? crt_ptrs_or_null[i]
                          : (crt_contig_or_null + static_cast<size_t>(i) * coded_bytes);
        nz_c[nz] = c;
        ++nz;
    }
    if (nz > 0u) {
        stream_dot_gf8_1dst_scalar(dst, nz_ptrs, nz_c, nz, coded_bytes, true);
    }
}

SERVAL_SCALAR_NO_VEC void stream_v3_add_src_slide_scalar(uint8_t* raw_p,
                                                         uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2,
                                                         uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2,
                                                         uint8_t* mom_base,
                                                         const uint8_t* data,
                                                         const uint16_t* ev_ypows4,
                                                         const uint16_t* in_ypows4,
                                                         size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const auto& mul = serval::detail::kSharedGf8Mul.row;
    const size_t half = coded_bytes >> 1u;
    if ((coded_bytes & 1u) == 0u && half > 0u) {
        uint8_t ek[4][3], ik[4][3];
        uint16_t hi_or = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            hi_or = static_cast<uint16_t>(hi_or | ev_ypows4[j] | in_ypows4[j]);
            const uint8_t eb0 = static_cast<uint8_t>(ev_ypows4[j] & 0xFFu);
            const uint8_t eb1 = static_cast<uint8_t>(ev_ypows4[j] >> 8u);
            ek[j][0] = eb0; ek[j][1] = mul[0x20u][eb1]; ek[j][2] = static_cast<uint8_t>(eb0 ^ eb1);
            const uint8_t ib0 = static_cast<uint8_t>(in_ypows4[j] & 0xFFu);
            const uint8_t ib1 = static_cast<uint8_t>(in_ypows4[j] >> 8u);
            ik[j][0] = ib0; ik[j][1] = mul[0x20u][ib1]; ik[j][2] = static_cast<uint8_t>(ib0 ^ ib1);
        }
        const bool all_gf8 = ((hi_or >> 8u) == 0u);
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint8_t* const mp = mom_base + static_cast<size_t>(j) * coded_bytes;
            if (all_gf8) {
                const uint8_t* const re = mul[ek[j][0]];
                const uint8_t* const ri = mul[ik[j][0]];
                for (size_t b = 0u; b < coded_bytes; ++b) {
                    mp[b] ^= static_cast<uint8_t>(re[raw_p[b]] ^ ri[data[b]]);
                }
            } else {
                const uint8_t* const re0 = mul[ek[j][0]]; const uint8_t* const re1 = mul[ek[j][1]]; const uint8_t* const re2 = mul[ek[j][2]];
                const uint8_t* const ri0 = mul[ik[j][0]]; const uint8_t* const ri1 = mul[ik[j][1]]; const uint8_t* const ri2 = mul[ik[j][2]];
                for (size_t b = 0u; b < half; ++b) {
                    const uint8_t o0 = raw_p[b], o1 = raw_p[half + b];
                    const uint8_t n0 = data[b],  n1 = data[half + b];
                    const uint8_t me = re0[o0], mi = ri0[n0];
                    mp[b]        ^= static_cast<uint8_t>(me ^ re1[o1] ^ mi ^ ri1[n1]);
                    mp[half + b] ^= static_cast<uint8_t>(me ^ re2[static_cast<uint8_t>(o0 ^ o1)] ^ mi ^ ri2[static_cast<uint8_t>(n0 ^ n1)]);
                }
            }
        }
    } else {
        for (uint32_t j = 0u; j < 4u; ++j) {
            stream_scale_gf16_1src_scalar(mom_base + static_cast<size_t>(j) * coded_bytes, raw_p, ev_ypows4[j], coded_bytes, true);
            stream_scale_gf16_1src_scalar(mom_base + static_cast<size_t>(j) * coded_bytes, data, in_ypows4[j], coded_bytes, true);
        }
    }
    if (ev_b0 == in_b0) {
        if (ev_b0 != nullptr) { scalar_xor_range(ev_b0, raw_p, coded_bytes); scalar_xor_range(ev_b0, data, coded_bytes); }
    } else {
        if (ev_b0 != nullptr) scalar_xor_range(ev_b0, raw_p, coded_bytes);
        if (in_b0 != nullptr) scalar_xor_range(in_b0, data, coded_bytes);
    }
    if (ev_b1 == in_b1) {
        if (ev_b1 != nullptr) { scalar_xor_range(ev_b1, raw_p, coded_bytes); scalar_xor_range(ev_b1, data, coded_bytes); }
    } else {
        if (ev_b1 != nullptr) scalar_xor_range(ev_b1, raw_p, coded_bytes);
        if (in_b1 != nullptr) scalar_xor_range(in_b1, data, coded_bytes);
    }
    if (ev_b2 == in_b2) {
        if (ev_b2 != nullptr) { scalar_xor_range(ev_b2, raw_p, coded_bytes); scalar_xor_range(ev_b2, data, coded_bytes); }
    } else {
        if (ev_b2 != nullptr) scalar_xor_range(ev_b2, raw_p, coded_bytes);
        if (in_b2 != nullptr) scalar_xor_range(in_b2, data, coded_bytes);
    }
    std::memcpy(raw_p, data, coded_bytes);
}

[[maybe_unused]] static inline SERVAL_SCALAR_NO_VEC void scalar_xor3_range(uint8_t* dst, const uint8_t* sa, const uint8_t* sb, size_t n) noexcept {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        store_u64(dst + i, load_u64(dst + i) ^ load_u64(sa + i) ^ load_u64(sb + i));
    }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i < n; ++i) {
        dst[i] ^= static_cast<uint8_t>(sa[i] ^ sb[i]);
    }
}

SERVAL_SCALAR_NO_VEC void stream_v3_patch_cache_batch_scalar(uint8_t* crt_base,
                                                             uint8_t* mom_base,
                                                             const uint8_t* const* srcs,
                                                             const uint16_t* slot0s,
                                                             const uint16_t* slot1s,
                                                             const uint16_t* slot2s,
                                                             const uint16_t* ypows4_flat,
                                                             uint32_t cnt,
                                                             size_t coded_bytes) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    const auto& mul = serval::detail::kSharedGf8Mul.row;
    const bool any_mom = (mom_base != nullptr);
    uint8_t* const m0 = any_mom ? (mom_base + 0u * coded_bytes) : nullptr;
    uint8_t* const m1 = any_mom ? (mom_base + 1u * coded_bytes) : nullptr;
    uint8_t* const m2 = any_mom ? (mom_base + 2u * coded_bytes) : nullptr;
    uint8_t* const m3 = any_mom ? (mom_base + 3u * coded_bytes) : nullptr;
    const bool any_crt = (crt_base != nullptr) && (slot0s != nullptr || slot1s != nullptr || slot2s != nullptr);
    auto ptr_of = [&](const uint16_t* sl, uint32_t idx) noexcept -> uint8_t* {
        return (any_crt && sl != nullptr && sl[idx] != 0xFFFFu) ? (crt_base + static_cast<size_t>(sl[idx]) * coded_bytes) : nullptr;
    };

    auto accum_1 = [&](const uint8_t* sp, const uint16_t* yp) noexcept {
        if (!any_mom) return;
        if (((yp[0] | yp[1] | yp[2] | yp[3]) >> 8u) == 0u) {
            const uint8_t* const r0 = mul[yp[0] & 0xFFu];
            const uint8_t* const r1 = mul[yp[1] & 0xFFu];
            const uint8_t* const r2 = mul[yp[2] & 0xFFu];
            const uint8_t* const r3 = mul[yp[3] & 0xFFu];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
            for (size_t b = 0u; b < coded_bytes; ++b) {
                const uint8_t sv = sp[b];
                m0[b] ^= r0[sv];
                m1[b] ^= r1[sv];
                m2[b] ^= r2[sv];
                m3[b] ^= r3[sv];
            }
        } else {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t yv = yp[j];
                if ((yv >> 8u) == 0u) {
                    stream_scale_gf8_1src_scalar(mom_base + static_cast<size_t>(j) * coded_bytes,
                                                 sp, static_cast<uint8_t>(yv & 0xFFu), coded_bytes, true);
                } else {
                    stream_scale_gf16_1src_scalar(mom_base + static_cast<size_t>(j) * coded_bytes,
                                                  sp, yv, coded_bytes, true);
                }
            }
        }
    };

    for (uint32_t i = 0u; i < cnt; ) {
        if (i + 1u < cnt) {
            const uint8_t* const sa = srcs[i];
            const uint8_t* const sb = srcs[i + 1u];
            const uint16_t* const ya = ypows4_flat + 4u * i;
            const uint16_t* const yb = ypows4_flat + 4u * (i + 1u);
            uint8_t* const b0a = ptr_of(slot0s, i); uint8_t* const b0b = ptr_of(slot0s, i + 1u);
            uint8_t* const b1a = ptr_of(slot1s, i); uint8_t* const b1b = ptr_of(slot1s, i + 1u);
            uint8_t* const b2a = ptr_of(slot2s, i); uint8_t* const b2b = ptr_of(slot2s, i + 1u);
            const bool both_gf8 = any_mom && (((ya[0] | ya[1] | ya[2] | ya[3] | yb[0] | yb[1] | yb[2] | yb[3]) >> 8u) == 0u);
            const bool share_crt = (b0a != nullptr && b0a == b0b) || (b1a != nullptr && b1a == b1b) || (b2a != nullptr && b2a == b2b);
            if (share_crt || both_gf8) {
                if (any_crt) {
                    const bool sh0 = (b0a != nullptr && b0a == b0b);
                    const bool sh1 = (b1a != nullptr && b1a == b1b);
                    const bool sh2 = (b2a != nullptr && b2a == b2b);
                    size_t off = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (; off + 8u <= coded_bytes; off += 8u) {
                        uint64_t wa = 0u, wb = 0u, td = 0u;
                        std::memcpy(&wa, sa + off, 8u);
                        std::memcpy(&wb, sb + off, 8u);
                        const uint64_t wx = wa ^ wb;
                        if (sh0) { std::memcpy(&td, b0a + off, 8u); td ^= wx; std::memcpy(b0a + off, &td, 8u); }
                        else {
                            if (b0a) { std::memcpy(&td, b0a + off, 8u); td ^= wa; std::memcpy(b0a + off, &td, 8u); }
                            if (b0b) { std::memcpy(&td, b0b + off, 8u); td ^= wb; std::memcpy(b0b + off, &td, 8u); }
                        }
                        if (sh1) { std::memcpy(&td, b1a + off, 8u); td ^= wx; std::memcpy(b1a + off, &td, 8u); }
                        else {
                            if (b1a) { std::memcpy(&td, b1a + off, 8u); td ^= wa; std::memcpy(b1a + off, &td, 8u); }
                            if (b1b) { std::memcpy(&td, b1b + off, 8u); td ^= wb; std::memcpy(b1b + off, &td, 8u); }
                        }
                        if (sh2) { std::memcpy(&td, b2a + off, 8u); td ^= wx; std::memcpy(b2a + off, &td, 8u); }
                        else {
                            if (b2a) { std::memcpy(&td, b2a + off, 8u); td ^= wa; std::memcpy(b2a + off, &td, 8u); }
                            if (b2b) { std::memcpy(&td, b2b + off, 8u); td ^= wb; std::memcpy(b2b + off, &td, 8u); }
                        }
                    }
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (; off < coded_bytes; ++off) {
                        const uint8_t va = sa[off], vb = sb[off], vx = static_cast<uint8_t>(va ^ vb);
                        if (sh0) b0a[off] ^= vx; else { if (b0a) b0a[off] ^= va; if (b0b) b0b[off] ^= vb; }
                        if (sh1) b1a[off] ^= vx; else { if (b1a) b1a[off] ^= va; if (b1b) b1b[off] ^= vb; }
                        if (sh2) b2a[off] ^= vx; else { if (b2a) b2a[off] ^= va; if (b2b) b2b[off] ^= vb; }
                    }
                }
                if (both_gf8) {
                    const uint8_t* const r0a = mul[ya[0] & 0xFFu]; const uint8_t* const r0b = mul[yb[0] & 0xFFu];
                    const uint8_t* const r1a = mul[ya[1] & 0xFFu]; const uint8_t* const r1b = mul[yb[1] & 0xFFu];
                    const uint8_t* const r2a = mul[ya[2] & 0xFFu]; const uint8_t* const r2b = mul[yb[2] & 0xFFu];
                    const uint8_t* const r3a = mul[ya[3] & 0xFFu]; const uint8_t* const r3b = mul[yb[3] & 0xFFu];
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (size_t b = 0u; b < coded_bytes; ++b) {
                        const uint8_t va = sa[b], vb = sb[b];
                        m0[b] ^= static_cast<uint8_t>(r0a[va] ^ r0b[vb]);
                        m1[b] ^= static_cast<uint8_t>(r1a[va] ^ r1b[vb]);
                        m2[b] ^= static_cast<uint8_t>(r2a[va] ^ r2b[vb]);
                        m3[b] ^= static_cast<uint8_t>(r3a[va] ^ r3b[vb]);
                    }
                } else if (any_mom) {
                    accum_1(sa, ya);
                    accum_1(sb, yb);
                }
                i += 2u;
                continue;
            }
        }
        const uint8_t* const sp = srcs[i];
        if (uint8_t* const b0 = ptr_of(slot0s, i)) scalar_xor_range(b0, sp, coded_bytes);
        if (uint8_t* const b1 = ptr_of(slot1s, i)) scalar_xor_range(b1, sp, coded_bytes);
        if (uint8_t* const b2 = ptr_of(slot2s, i)) scalar_xor_range(b2, sp, coded_bytes);
        accum_1(sp, ypows4_flat + 4u * i);
        ++i;
    }
}

void stream_dot_gf32_1dst_scalar(uint8_t* dst, const uint8_t* const* srcs,
                                 const uint32_t* coeffs, uint32_t cnt,
                                 size_t coded_bytes, bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }
    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    constexpr size_t kChunk = 128u;
    alignas(64) uint8_t p0[kChunk], p1[kChunk], q0[kChunk], q1[kChunk], r0[kChunk], r1[kChunk];
    alignas(64) uint8_t u0[kChunk], u1[kChunk];

    for (size_t off = 0u; off < q; off += kChunk) {
        const size_t len = (q - off > kChunk) ? kChunk : (q - off);
        bool init_acc = false;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t c = coeffs[i];
            if (c == 0u) continue;
            const uint8_t* const sp = srcs[i] + off;
            const Tw32Entry tw = make_tw32_rt(c);
            scalar_mul_gf16_range(p0, p1, sp, sp + q2, tw.k[0], tw.k[1], tw.k[2], len, init_acc);
            scalar_mul_gf16_range(q0, q1, sp + q, sp + q3, tw.k[3], tw.k[4], tw.k[5], len, init_acc);
            size_t j = 0u;
            for (; j + 8u <= len; j += 8u) {
                store_u64(u0 + j, load_u64(sp + j) ^ load_u64(sp + q + j));
                store_u64(u1 + j, load_u64(sp + q2 + j) ^ load_u64(sp + q3 + j));
            }
            for (; j < len; ++j) {
                u0[j] = static_cast<uint8_t>(sp[j] ^ sp[q + j]);
                u1[j] = static_cast<uint8_t>(sp[q2 + j] ^ sp[q3 + j]);
            }
            scalar_mul_gf16_range(r0, r1, u0, u1, tw.k[6], tw.k[7], tw.k[8], len, init_acc);
            init_acc = true;
        }
        if (!init_acc) {
            if (!accumulate) {
                std::memset(dst + off, 0, len);
                std::memset(dst + q + off, 0, len);
                std::memset(dst + q2 + off, 0, len);
                std::memset(dst + q3 + off, 0, len);
            }
            continue;
        }
        size_t j = 0u;
        if (accumulate) {
            for (; j + 8u <= len; j += 8u) {
                const uint64_t vp0 = load_u64(p0 + j), vp1 = load_u64(p1 + j);
                store_u64(dst + off + j, load_u64(dst + off + j) ^ vp0 ^ load_u64(q0 + j));
                store_u64(dst + q + off + j, load_u64(dst + q + off + j) ^ vp0 ^ load_u64(r0 + j));
                store_u64(dst + q2 + off + j, load_u64(dst + q2 + off + j) ^ vp1 ^ load_u64(q1 + j));
                store_u64(dst + q3 + off + j, load_u64(dst + q3 + off + j) ^ vp1 ^ load_u64(r1 + j));
            }
            for (; j < len; ++j) {
                dst[off + j] ^= static_cast<uint8_t>(p0[j] ^ q0[j]);
                dst[q + off + j] ^= static_cast<uint8_t>(p0[j] ^ r0[j]);
                dst[q2 + off + j] ^= static_cast<uint8_t>(p1[j] ^ q1[j]);
                dst[q3 + off + j] ^= static_cast<uint8_t>(p1[j] ^ r1[j]);
            }
        } else {
            for (; j + 8u <= len; j += 8u) {
                const uint64_t vp0 = load_u64(p0 + j), vp1 = load_u64(p1 + j);
                store_u64(dst + off + j, vp0 ^ load_u64(q0 + j));
                store_u64(dst + q + off + j, vp0 ^ load_u64(r0 + j));
                store_u64(dst + q2 + off + j, vp1 ^ load_u64(q1 + j));
                store_u64(dst + q3 + off + j, vp1 ^ load_u64(r1 + j));
            }
            for (; j < len; ++j) {
                dst[off + j] = static_cast<uint8_t>(p0[j] ^ q0[j]);
                dst[q + off + j] = static_cast<uint8_t>(p0[j] ^ r0[j]);
                dst[q2 + off + j] = static_cast<uint8_t>(p1[j] ^ q1[j]);
                dst[q3 + off + j] = static_cast<uint8_t>(p1[j] ^ r1[j]);
            }
        }
    }
}

SERVAL_SCALAR_NO_VEC void stream_mul_add_gf32_1src_scalar(uint8_t* const* dsts, uint32_t cnt,
                                     const uint8_t* src, const uint32_t* coeffs,
                                     size_t coded_bytes, bool accumulate) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    constexpr size_t kChunk = 128u;
    alignas(64) uint8_t p0[kChunk], p1[kChunk], q0[kChunk], q1[kChunk], r0[kChunk], r1[kChunk];
    alignas(64) uint8_t u0[kChunk], u1[kChunk];

    for (size_t off = 0u; off < q; off += kChunk) {
        const size_t len = (q - off > kChunk) ? kChunk : (q - off);
        const uint8_t* const sp = src + off;
        size_t j = 0u;
        for (; j + 8u <= len; j += 8u) {
            store_u64(u0 + j, load_u64(sp + j) ^ load_u64(sp + q + j));
            store_u64(u1 + j, load_u64(sp + q2 + j) ^ load_u64(sp + q3 + j));
        }
        for (; j < len; ++j) {
            u0[j] = static_cast<uint8_t>(sp[j] ^ sp[q + j]);
            u1[j] = static_cast<uint8_t>(sp[q2 + j] ^ sp[q3 + j]);
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            uint8_t* const dp = dsts[i] + off;
            const uint32_t c = coeffs[i];
            if (c == 0u) {
                if (!accumulate) {
                    std::memset(dp, 0, len);
                    std::memset(dp + q, 0, len);
                    std::memset(dp + q2, 0, len);
                    std::memset(dp + q3, 0, len);
                }
                continue;
            }
            const Tw32Entry tw = make_tw32_rt(c);
            scalar_mul_gf16_range(p0, p1, sp, sp + q2, tw.k[0], tw.k[1], tw.k[2], len, false);
            scalar_mul_gf16_range(q0, q1, sp + q, sp + q3, tw.k[3], tw.k[4], tw.k[5], len, false);
            scalar_mul_gf16_range(r0, r1, u0, u1, tw.k[6], tw.k[7], tw.k[8], len, false);
            size_t k = 0u;
            if (accumulate) {
                for (; k + 8u <= len; k += 8u) {
                    const uint64_t vp0 = load_u64(p0 + k), vp1 = load_u64(p1 + k);
                    store_u64(dp + k, load_u64(dp + k) ^ vp0 ^ load_u64(q0 + k));
                    store_u64(dp + q + k, load_u64(dp + q + k) ^ vp0 ^ load_u64(r0 + k));
                    store_u64(dp + q2 + k, load_u64(dp + q2 + k) ^ vp1 ^ load_u64(q1 + k));
                    store_u64(dp + q3 + k, load_u64(dp + q3 + k) ^ vp1 ^ load_u64(r1 + k));
                }
                for (; k < len; ++k) {
                    dp[k] ^= static_cast<uint8_t>(p0[k] ^ q0[k]);
                    dp[q + k] ^= static_cast<uint8_t>(p0[k] ^ r0[k]);
                    dp[q2 + k] ^= static_cast<uint8_t>(p1[k] ^ q1[k]);
                    dp[q3 + k] ^= static_cast<uint8_t>(p1[k] ^ r1[k]);
                }
            } else {
                for (; k + 8u <= len; k += 8u) {
                    const uint64_t vp0 = load_u64(p0 + k), vp1 = load_u64(p1 + k);
                    store_u64(dp + k, vp0 ^ load_u64(q0 + k));
                    store_u64(dp + q + k, vp0 ^ load_u64(r0 + k));
                    store_u64(dp + q2 + k, vp1 ^ load_u64(q1 + k));
                    store_u64(dp + q3 + k, vp1 ^ load_u64(r1 + k));
                }
                for (; k < len; ++k) {
                    dp[k] = static_cast<uint8_t>(p0[k] ^ q0[k]);
                    dp[q + k] = static_cast<uint8_t>(p0[k] ^ r0[k]);
                    dp[q2 + k] = static_cast<uint8_t>(p1[k] ^ q1[k]);
                    dp[q3 + k] = static_cast<uint8_t>(p1[k] ^ r1[k]);
                }
            }
        }
    }
}

void stream_uep_dot_gf32_1dst_scalar(uint8_t* dst, const uint8_t* const* srcs,
                                     const uint32_t* coeffs, uint32_t cnt,
                                     size_t plane_stride, size_t q_simd,
                                     bool accumulate) noexcept {
    if (q_simd == 0u) return;
    const size_t ps = plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, q_simd);
            std::memset(dst + ps, 0, q_simd);
            std::memset(dst + ps2, 0, q_simd);
            std::memset(dst + ps3, 0, q_simd);
        }
        return;
    }
    constexpr size_t kChunk = 128u;
    alignas(64) uint8_t p0[kChunk], p1[kChunk], q0[kChunk], q1[kChunk], r0[kChunk], r1[kChunk];
    alignas(64) uint8_t u0[kChunk], u1[kChunk];

    for (size_t off = 0u; off < q_simd; off += kChunk) {
        const size_t len = (q_simd - off > kChunk) ? kChunk : (q_simd - off);
        bool init_acc = false;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t c = coeffs[i];
            if (c == 0u) continue;
            const uint8_t* const sp = srcs[i] + off;
            const Tw32Entry tw = make_tw32_rt(c);
            scalar_mul_gf16_range(p0, p1, sp, sp + ps2, tw.k[0], tw.k[1], tw.k[2], len, init_acc);
            scalar_mul_gf16_range(q0, q1, sp + ps, sp + ps3, tw.k[3], tw.k[4], tw.k[5], len, init_acc);
            size_t j = 0u;
            for (; j + 8u <= len; j += 8u) {
                store_u64(u0 + j, load_u64(sp + j) ^ load_u64(sp + ps + j));
                store_u64(u1 + j, load_u64(sp + ps2 + j) ^ load_u64(sp + ps3 + j));
            }
            for (; j < len; ++j) {
                u0[j] = static_cast<uint8_t>(sp[j] ^ sp[ps + j]);
                u1[j] = static_cast<uint8_t>(sp[ps2 + j] ^ sp[ps3 + j]);
            }
            scalar_mul_gf16_range(r0, r1, u0, u1, tw.k[6], tw.k[7], tw.k[8], len, init_acc);
            init_acc = true;
        }
        if (!init_acc) {
            if (!accumulate) {
                std::memset(dst + off, 0, len);
                std::memset(dst + ps + off, 0, len);
                std::memset(dst + ps2 + off, 0, len);
                std::memset(dst + ps3 + off, 0, len);
            }
            continue;
        }
        size_t j = 0u;
        if (accumulate) {
            for (; j + 8u <= len; j += 8u) {
                const uint64_t vp0 = load_u64(p0 + j), vp1 = load_u64(p1 + j);
                store_u64(dst + off + j, load_u64(dst + off + j) ^ vp0 ^ load_u64(q0 + j));
                store_u64(dst + ps + off + j, load_u64(dst + ps + off + j) ^ vp0 ^ load_u64(r0 + j));
                store_u64(dst + ps2 + off + j, load_u64(dst + ps2 + off + j) ^ vp1 ^ load_u64(q1 + j));
                store_u64(dst + ps3 + off + j, load_u64(dst + ps3 + off + j) ^ vp1 ^ load_u64(r1 + j));
            }
            for (; j < len; ++j) {
                dst[off + j] ^= static_cast<uint8_t>(p0[j] ^ q0[j]);
                dst[ps + off + j] ^= static_cast<uint8_t>(p0[j] ^ r0[j]);
                dst[ps2 + off + j] ^= static_cast<uint8_t>(p1[j] ^ q1[j]);
                dst[ps3 + off + j] ^= static_cast<uint8_t>(p1[j] ^ r1[j]);
            }
        } else {
            for (; j + 8u <= len; j += 8u) {
                const uint64_t vp0 = load_u64(p0 + j), vp1 = load_u64(p1 + j);
                store_u64(dst + off + j, vp0 ^ load_u64(q0 + j));
                store_u64(dst + ps + off + j, vp0 ^ load_u64(r0 + j));
                store_u64(dst + ps2 + off + j, vp1 ^ load_u64(q1 + j));
                store_u64(dst + ps3 + off + j, vp1 ^ load_u64(r1 + j));
            }
            for (; j < len; ++j) {
                dst[off + j] = static_cast<uint8_t>(p0[j] ^ q0[j]);
                dst[ps + off + j] = static_cast<uint8_t>(p0[j] ^ r0[j]);
                dst[ps2 + off + j] = static_cast<uint8_t>(p1[j] ^ q1[j]);
                dst[ps3 + off + j] = static_cast<uint8_t>(p1[j] ^ r1[j]);
            }
        }
    }
}

SERVAL_SCALAR_NO_VEC void stream_uep_gf8_to_gf32_dot_1dst_scalar(
    uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8,
    const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride,
    size_t dst_qwire, bool accumulate) noexcept {
    if (dst_qwire == 0u) return;
    const size_t ps = dst_plane_stride;
    const size_t ps2 = ps * 2u;
    const size_t ps3 = ps * 3u;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, dst_qwire);
            std::memset(dst + ps, 0, dst_qwire);
            std::memset(dst + ps2, 0, dst_qwire);
            std::memset(dst + ps3, 0, dst_qwire);
        }
        return;
    }

    constexpr size_t kChunk = 128u;
    alignas(64) uint8_t d0[kChunk], d1[kChunk], d2[kChunk], d3[kChunk];
    alignas(64) uint8_t p0[kChunk], p1[kChunk], q0[kChunk], q1[kChunk], r0[kChunk], r1[kChunk];
    alignas(64) uint8_t u0[kChunk], u1[kChunk];

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        Tw32Entry tw_buf[32];
        uint32_t chunk_c[32];
        uint16_t chunk_qs[32];
        bool all_sub16 = true;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = coeffs[base + i];
            chunk_c[i] = c;
            chunk_qs[i] = src_qsimd8[base + i];
            if (c != 0u) {
                if ((c >> 16u) != 0u) all_sub16 = false;
                tw_buf[i] = make_tw32_rt(c);
            }
        }

        if (all_sub16) {
            const uint8_t* sp_act[32];
            uint16_t qs_act[32];
            Tw32Entry tw_act[32];
            uint32_t n_act = 0u;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u || chunk_qs[i] == 0u) continue;
                sp_act[n_act] = srcs[base + i];
                qs_act[n_act] = chunk_qs[i];
                tw_act[n_act] = tw_buf[i];
                ++n_act;
            }
            if (n_act == 0u) {
                if (!acc_chunk) {
                    std::memset(dst, 0, dst_qwire);
                    std::memset(dst + ps, 0, dst_qwire);
                    std::memset(dst + ps2, 0, dst_qwire);
                    std::memset(dst + ps3, 0, dst_qwire);
                }
                continue;
            }
            auto build_dyadic_sub16 = [&](const Tw32Entry& tw, uint16_t (&tlo)[256], uint16_t (&thi)[256]) noexcept {
                const uint8_t* const rk0 = serval::detail::kSharedGf8Mul.row[tw.k[0]];
                const uint8_t* const rk1 = serval::detail::kSharedGf8Mul.row[tw.k[1]];
                const uint8_t* const rk2 = serval::detail::kSharedGf8Mul.row[tw.k[2]];
                auto elo = [&](uint8_t b) noexcept -> uint16_t {
                    return static_cast<uint16_t>(rk0[b]) |
                           static_cast<uint16_t>(static_cast<uint16_t>(rk0[b] ^ rk2[b]) << 8u);
                };
                auto ehi = [&](uint8_t b) noexcept -> uint16_t {
                    return static_cast<uint16_t>(rk1[b]) |
                           static_cast<uint16_t>(static_cast<uint16_t>(rk2[b]) << 8u);
                };
                const uint64_t l1 = elo(1u), l2 = elo(2u), l3 = l1 ^ l2;
                const uint64_t h1 = ehi(1u), h2 = ehi(2u), h3 = h1 ^ h2;
                uint64_t tlo64[64];
                uint64_t thi64[64];
                if constexpr (std::endian::native == std::endian::little) {
                    tlo64[0] = (l1 << 16u) | (l2 << 32u) | (l3 << 48u);
                    thi64[0] = (h1 << 16u) | (h2 << 32u) | (h3 << 48u);
                } else {
                    const uint16_t init_lo[4] = {0u, static_cast<uint16_t>(l1), static_cast<uint16_t>(l2), static_cast<uint16_t>(l3)};
                    const uint16_t init_hi[4] = {0u, static_cast<uint16_t>(h1), static_cast<uint16_t>(h2), static_cast<uint16_t>(h3)};
                    std::memcpy(&tlo64[0], init_lo, sizeof(uint64_t));
                    std::memcpy(&thi64[0], init_hi, sizeof(uint64_t));
                }
                for (uint32_t bit = 2u; bit < 8u; ++bit) {
                    const uint32_t step64 = 1u << (bit - 2u);
                    const uint64_t ml64 = 0x0001000100010001ULL * static_cast<uint64_t>(elo(static_cast<uint8_t>(1u << bit)));
                    const uint64_t mh64 = 0x0001000100010001ULL * static_cast<uint64_t>(ehi(static_cast<uint8_t>(1u << bit)));
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (uint32_t m = 0u; m < step64; ++m) {
                        tlo64[step64 + m] = tlo64[m] ^ ml64;
                        thi64[step64 + m] = thi64[m] ^ mh64;
                    }
                }
                std::memcpy(tlo, tlo64, sizeof(tlo64));
                std::memcpy(thi, thi64, sizeof(thi64));
            };

            alignas(64) uint16_t alo[256], ahi[256], blo[256], bhi[256];
            bool dst_init = acc_chunk;
            uint32_t i = 0u;
            for (; i + 2u <= n_act; i += 2u) {
                build_dyadic_sub16(tw_act[i], alo, ahi);
                build_dyadic_sub16(tw_act[i + 1u], blo, bhi);
                const uint8_t* const sa = sp_act[i];
                const uint8_t* const sb = sp_act[i + 1u];
                const size_t qa = (static_cast<size_t>(qs_act[i]) >> 2u < dst_qwire) ? (static_cast<size_t>(qs_act[i]) >> 2u) : dst_qwire;
                const size_t qb = (static_cast<size_t>(qs_act[i + 1u]) >> 2u < dst_qwire) ? (static_cast<size_t>(qs_act[i + 1u]) >> 2u) : dst_qwire;
                const size_t q_pair = (qa < qb) ? qa : qb;
                size_t q = 0u;
                if (!dst_init) {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (; q + 8u <= q_pair; q += 8u) {
                        const uint8_t* const pa = sa + (q << 2u);
                        const uint8_t* const pb = sb + (q << 2u);
                        alignas(8) uint8_t by0[8], by2[8], by1[8], by3[8];
                        for (uint32_t u = 0u; u < 8u; ++u) {
                            const uint16_t r01 = static_cast<uint16_t>(
                                alo[pa[4u * u + 0u]] ^ ahi[pa[4u * u + 2u]] ^
                                blo[pb[4u * u + 0u]] ^ bhi[pb[4u * u + 2u]]);
                            const uint16_t r23 = static_cast<uint16_t>(
                                alo[pa[4u * u + 1u]] ^ ahi[pa[4u * u + 3u]] ^
                                blo[pb[4u * u + 1u]] ^ bhi[pb[4u * u + 3u]]);
                            by0[u] = static_cast<uint8_t>(r01);
                            by1[u] = static_cast<uint8_t>(r01 >> 8u);
                            by2[u] = static_cast<uint8_t>(r23);
                            by3[u] = static_cast<uint8_t>(r23 >> 8u);
                        }
                        store_u64(dst + q, load_u64(by0));
                        store_u64(dst + ps + q, load_u64(by2));
                        store_u64(dst + ps2 + q, load_u64(by1));
                        store_u64(dst + ps3 + q, load_u64(by3));
                    }
                    if (q < dst_qwire) {
                        const size_t rem_z = dst_qwire - q;
                        std::memset(dst + q, 0, rem_z);
                        std::memset(dst + ps + q, 0, rem_z);
                        std::memset(dst + ps2 + q, 0, rem_z);
                        std::memset(dst + ps3 + q, 0, rem_z);
                    }
                    dst_init = true;
                } else {
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (; q + 8u <= q_pair; q += 8u) {
                        const uint8_t* const pa = sa + (q << 2u);
                        const uint8_t* const pb = sb + (q << 2u);
                        alignas(8) uint8_t by0[8], by2[8], by1[8], by3[8];
                        for (uint32_t u = 0u; u < 8u; ++u) {
                            const uint16_t r01 = static_cast<uint16_t>(
                                alo[pa[4u * u + 0u]] ^ ahi[pa[4u * u + 2u]] ^
                                blo[pb[4u * u + 0u]] ^ bhi[pb[4u * u + 2u]]);
                            const uint16_t r23 = static_cast<uint16_t>(
                                alo[pa[4u * u + 1u]] ^ ahi[pa[4u * u + 3u]] ^
                                blo[pb[4u * u + 1u]] ^ bhi[pb[4u * u + 3u]]);
                            by0[u] = static_cast<uint8_t>(r01);
                            by1[u] = static_cast<uint8_t>(r01 >> 8u);
                            by2[u] = static_cast<uint8_t>(r23);
                            by3[u] = static_cast<uint8_t>(r23 >> 8u);
                        }
                        store_u64(dst + q, load_u64(dst + q) ^ load_u64(by0));
                        store_u64(dst + ps + q, load_u64(dst + ps + q) ^ load_u64(by2));
                        store_u64(dst + ps2 + q, load_u64(dst + ps2 + q) ^ load_u64(by1));
                        store_u64(dst + ps3 + q, load_u64(dst + ps3 + q) ^ load_u64(by3));
                    }
                }
                auto finish_one = [&](const uint8_t* sp_base, size_t qs_one, size_t q_start,
                                      const uint16_t (&tlo)[256], const uint16_t (&thi)[256]) noexcept {
                    const size_t fq = (qs_one >> 2u < dst_qwire) ? (qs_one >> 2u) : dst_qwire;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                    for (; q_start + 8u <= fq; q_start += 8u) {
                        const uint8_t* const p = sp_base + (q_start << 2u);
                        alignas(8) uint8_t by0[8], by2[8], by1[8], by3[8];
                        for (uint32_t u = 0u; u < 8u; ++u) {
                            const uint16_t r01 = static_cast<uint16_t>(tlo[p[4u * u + 0u]] ^ thi[p[4u * u + 2u]]);
                            const uint16_t r23 = static_cast<uint16_t>(tlo[p[4u * u + 1u]] ^ thi[p[4u * u + 3u]]);
                            by0[u] = static_cast<uint8_t>(r01);
                            by1[u] = static_cast<uint8_t>(r01 >> 8u);
                            by2[u] = static_cast<uint8_t>(r23);
                            by3[u] = static_cast<uint8_t>(r23 >> 8u);
                        }
                        store_u64(dst + q_start, load_u64(dst + q_start) ^ load_u64(by0));
                        store_u64(dst + ps + q_start, load_u64(dst + ps + q_start) ^ load_u64(by2));
                        store_u64(dst + ps2 + q_start, load_u64(dst + ps2 + q_start) ^ load_u64(by1));
                        store_u64(dst + ps3 + q_start, load_u64(dst + ps3 + q_start) ^ load_u64(by3));
                    }
                    for (size_t qq = q_start; qq < fq; ++qq) {
                        const uint8_t* const p = sp_base + (qq << 2u);
                        const uint16_t r01 = static_cast<uint16_t>(tlo[p[0]] ^ thi[p[2]]);
                        const uint16_t r23 = static_cast<uint16_t>(tlo[p[1]] ^ thi[p[3]]);
                        dst[qq] ^= static_cast<uint8_t>(r01);
                        dst[ps + qq] ^= static_cast<uint8_t>(r23);
                        dst[ps2 + qq] ^= static_cast<uint8_t>(r01 >> 8u);
                        dst[ps3 + qq] ^= static_cast<uint8_t>(r23 >> 8u);
                    }
                    const size_t used_b = fq << 2u;
                    if (SERVAL_UNLIKELY(fq < dst_qwire && used_b < qs_one)) {
                        const uint8_t* const st = sp_base + used_b;
                        const size_t tb = qs_one - used_b;
                        const uint8_t b0 = st[0];
                        const uint8_t b1 = (tb > 1u) ? st[1] : 0u;
                        const uint8_t b2 = (tb > 2u) ? st[2] : 0u;
                        const uint16_t r01 = static_cast<uint16_t>(tlo[b0] ^ thi[b2]);
                        const uint16_t r23 = tlo[b1];
                        dst[fq] ^= static_cast<uint8_t>(r01);
                        dst[ps + fq] ^= static_cast<uint8_t>(r23);
                        dst[ps2 + fq] ^= static_cast<uint8_t>(r01 >> 8u);
                        dst[ps3 + fq] ^= static_cast<uint8_t>(r23 >> 8u);
                    }
                };
                finish_one(sa, qs_act[i], q, alo, ahi);
                finish_one(sb, qs_act[i + 1u], q, blo, bhi);
            }
            if (!dst_init) {
                std::memset(dst, 0, dst_qwire);
                std::memset(dst + ps, 0, dst_qwire);
                std::memset(dst + ps2, 0, dst_qwire);
                std::memset(dst + ps3, 0, dst_qwire);
                dst_init = true;
            }
            for (; i < n_act; ++i) {
                build_dyadic_sub16(tw_act[i], alo, ahi);
                const uint8_t* const sp_base = sp_act[i];
                const size_t qs_i = qs_act[i];
                const size_t fq = (qs_i >> 2u < dst_qwire) ? (qs_i >> 2u) : dst_qwire;
                size_t q = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
                for (; q + 8u <= fq; q += 8u) {
                    const uint8_t* const p = sp_base + (q << 2u);
                    alignas(8) uint8_t by0[8], by2[8], by1[8], by3[8];
                    for (uint32_t u = 0u; u < 8u; ++u) {
                        const uint16_t r01 = static_cast<uint16_t>(alo[p[4u * u + 0u]] ^ ahi[p[4u * u + 2u]]);
                        const uint16_t r23 = static_cast<uint16_t>(alo[p[4u * u + 1u]] ^ ahi[p[4u * u + 3u]]);
                        by0[u] = static_cast<uint8_t>(r01);
                        by1[u] = static_cast<uint8_t>(r01 >> 8u);
                        by2[u] = static_cast<uint8_t>(r23);
                        by3[u] = static_cast<uint8_t>(r23 >> 8u);
                    }
                    store_u64(dst + q, load_u64(dst + q) ^ load_u64(by0));
                    store_u64(dst + ps + q, load_u64(dst + ps + q) ^ load_u64(by2));
                    store_u64(dst + ps2 + q, load_u64(dst + ps2 + q) ^ load_u64(by1));
                    store_u64(dst + ps3 + q, load_u64(dst + ps3 + q) ^ load_u64(by3));
                }
                for (; q < fq; ++q) {
                    const uint8_t* const p = sp_base + (q << 2u);
                    const uint16_t r01 = static_cast<uint16_t>(alo[p[0]] ^ ahi[p[2]]);
                    const uint16_t r23 = static_cast<uint16_t>(alo[p[1]] ^ ahi[p[3]]);
                    dst[q] ^= static_cast<uint8_t>(r01);
                    dst[ps + q] ^= static_cast<uint8_t>(r23);
                    dst[ps2 + q] ^= static_cast<uint8_t>(r01 >> 8u);
                    dst[ps3 + q] ^= static_cast<uint8_t>(r23 >> 8u);
                }
                const size_t used_b = fq << 2u;
                if (SERVAL_UNLIKELY(fq < dst_qwire && used_b < qs_i)) {
                    const uint8_t* const st = sp_base + used_b;
                    const size_t tb = qs_i - used_b;
                    const uint8_t b0 = st[0];
                    const uint8_t b1 = (tb > 1u) ? st[1] : 0u;
                    const uint8_t b2 = (tb > 2u) ? st[2] : 0u;
                    const uint16_t r01 = static_cast<uint16_t>(alo[b0] ^ ahi[b2]);
                    const uint16_t r23 = alo[b1];
                    dst[fq] ^= static_cast<uint8_t>(r01);
                    dst[ps + fq] ^= static_cast<uint8_t>(r23);
                    dst[ps2 + fq] ^= static_cast<uint8_t>(r01 >> 8u);
                    dst[ps3 + fq] ^= static_cast<uint8_t>(r23 >> 8u);
                }
            }
            continue;
        }
        for (size_t off = 0u; off < dst_qwire; off += kChunk) {
            const size_t len = (dst_qwire - off > kChunk) ? kChunk : (dst_qwire - off);
            const size_t s_off = off << 2u;
            bool init_acc = false;
            std::memset(p0, 0, len);
            std::memset(p1, 0, len);
            std::memset(q0, 0, len);
            std::memset(q1, 0, len);
            std::memset(r0, 0, len);
            std::memset(r1, 0, len);
            for (uint32_t i = 0u; i < n; ++i) {
                const size_t qs_i = chunk_qs[i];
                if (chunk_c[i] == 0u || qs_i <= s_off) continue;
                const size_t rem_s = qs_i - s_off;
                const size_t avail_q = (rem_s >> 2u < len) ? (rem_s >> 2u) : len;
                stream_deinterleave4_scalar(d0, d1, d2, d3, srcs[base + i] + s_off, avail_q);
                size_t cur_q = avail_q;
                const size_t used_b = avail_q << 2u;
                if (SERVAL_UNLIKELY(avail_q < len && used_b < rem_s)) {
                    const uint8_t* const st = srcs[base + i] + s_off + used_b;
                    const size_t tb = rem_s - used_b;
                    d0[cur_q] = st[0];
                    d1[cur_q] = (tb > 1u) ? st[1] : 0u;
                    d2[cur_q] = (tb > 2u) ? st[2] : 0u;
                    d3[cur_q] = 0u;
                    ++cur_q;
                }
                const Tw32Entry& tw = tw_buf[i];
                scalar_mul_gf16_range(p0, p1, d0, d2, tw.k[0], tw.k[1], tw.k[2], cur_q, true);
                if ((chunk_c[i] >> 16u) == 0u) {
                    // Subfield GF(2^16) fastpath: q0=q1=0, and (p0^r0, p1^r1) = (d1, d3)*w0!
                    // Accumulate (d0^d1, d2^d3)*w0 into (r0, r1), or even faster: (d0,d2)*w0XOR into (r0,r1) + (d1,d3)*w0!
                    size_t j = 0u;
                    for (; j + 8u <= cur_q; j += 8u) {
                        store_u64(u0 + j, load_u64(d0 + j) ^ load_u64(d1 + j));
                        store_u64(u1 + j, load_u64(d2 + j) ^ load_u64(d3 + j));
                    }
                    for (; j < cur_q; ++j) {
                        u0[j] = static_cast<uint8_t>(d0[j] ^ d1[j]);
                        u1[j] = static_cast<uint8_t>(d2[j] ^ d3[j]);
                    }
                    scalar_mul_gf16_range(r0, r1, u0, u1, tw.k[0], tw.k[1], tw.k[2], cur_q, true);
                } else {
                    scalar_mul_gf16_range(q0, q1, d1, d3, tw.k[3], tw.k[4], tw.k[5], cur_q, true);
                    size_t j = 0u;
                    for (; j + 8u <= cur_q; j += 8u) {
                        store_u64(u0 + j, load_u64(d0 + j) ^ load_u64(d1 + j));
                        store_u64(u1 + j, load_u64(d2 + j) ^ load_u64(d3 + j));
                    }
                    for (; j < cur_q; ++j) {
                        u0[j] = static_cast<uint8_t>(d0[j] ^ d1[j]);
                        u1[j] = static_cast<uint8_t>(d2[j] ^ d3[j]);
                    }
                    scalar_mul_gf16_range(r0, r1, u0, u1, tw.k[6], tw.k[7], tw.k[8], cur_q, true);
                }
                init_acc = true;
            }
            if (!init_acc) {
                if (!acc_chunk) {
                    std::memset(dst + off, 0, len);
                    std::memset(dst + ps + off, 0, len);
                    std::memset(dst + ps2 + off, 0, len);
                    std::memset(dst + ps3 + off, 0, len);
                }
                continue;
            }
            size_t j = 0u;
            if (acc_chunk) {
                for (; j + 8u <= len; j += 8u) {
                    const uint64_t vp0 = load_u64(p0 + j), vp1 = load_u64(p1 + j);
                    store_u64(dst + off + j, load_u64(dst + off + j) ^ vp0 ^ load_u64(q0 + j));
                    store_u64(dst + ps + off + j, load_u64(dst + ps + off + j) ^ vp0 ^ load_u64(r0 + j));
                    store_u64(dst + ps2 + off + j, load_u64(dst + ps2 + off + j) ^ vp1 ^ load_u64(q1 + j));
                    store_u64(dst + ps3 + off + j, load_u64(dst + ps3 + off + j) ^ vp1 ^ load_u64(r1 + j));
                }
                for (; j < len; ++j) {
                    dst[off + j] ^= static_cast<uint8_t>(p0[j] ^ q0[j]);
                    dst[ps + off + j] ^= static_cast<uint8_t>(p0[j] ^ r0[j]);
                    dst[ps2 + off + j] ^= static_cast<uint8_t>(p1[j] ^ q1[j]);
                    dst[ps3 + off + j] ^= static_cast<uint8_t>(p1[j] ^ r1[j]);
                }
            } else {
                for (; j + 8u <= len; j += 8u) {
                    const uint64_t vp0 = load_u64(p0 + j), vp1 = load_u64(p1 + j);
                    store_u64(dst + off + j, vp0 ^ load_u64(q0 + j));
                    store_u64(dst + ps + off + j, vp0 ^ load_u64(r0 + j));
                    store_u64(dst + ps2 + off + j, vp1 ^ load_u64(q1 + j));
                    store_u64(dst + ps3 + off + j, vp1 ^ load_u64(r1 + j));
                }
                for (; j < len; ++j) {
                    dst[off + j] = static_cast<uint8_t>(p0[j] ^ q0[j]);
                    dst[ps + off + j] = static_cast<uint8_t>(p0[j] ^ r0[j]);
                    dst[ps2 + off + j] = static_cast<uint8_t>(p1[j] ^ q1[j]);
                    dst[ps3 + off + j] = static_cast<uint8_t>(p1[j] ^ r1[j]);
                }
            }
        }
    }
}

void stream_deinterleave4_scalar(uint8_t* SERVAL_RESTRICT d0,
                                 uint8_t* SERVAL_RESTRICT d1,
                                 uint8_t* SERVAL_RESTRICT d2,
                                 uint8_t* SERVAL_RESTRICT d3,
                                 const uint8_t* SERVAL_RESTRICT src,
                                 size_t n_quads) noexcept {
    size_t k = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#elif defined(__GNUC__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
    for (; k + 4u <= n_quads; k += 4u) {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(k));
#endif
        const size_t b = k << 2u;
        d0[k + 0u] = src[b + 0u];  d1[k + 0u] = src[b + 1u];  d2[k + 0u] = src[b + 2u];  d3[k + 0u] = src[b + 3u];
        d0[k + 1u] = src[b + 4u];  d1[k + 1u] = src[b + 5u];  d2[k + 1u] = src[b + 6u];  d3[k + 1u] = src[b + 7u];
        d0[k + 2u] = src[b + 8u];  d1[k + 2u] = src[b + 9u];  d2[k + 2u] = src[b + 10u]; d3[k + 2u] = src[b + 11u];
        d0[k + 3u] = src[b + 12u]; d1[k + 3u] = src[b + 13u]; d2[k + 3u] = src[b + 14u]; d3[k + 3u] = src[b + 15u];
    }
#if defined(__clang__)
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
#elif defined(__GNUC__) && (__GNUC__ >= 14)
#pragma GCC novector
#endif
    for (; k < n_quads; ++k) {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(k));
#endif
        const size_t b = k << 2u;
        d0[k] = src[b + 0u];
        d1[k] = src[b + 1u];
        d2[k] = src[b + 2u];
        d3[k] = src[b + 3u];
    }
}


SERVAL_SCALAR_NO_VEC void stream_uep_xor_1dst_scalar(
    uint8_t* dst, const uint8_t* const* srcs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    if (nbytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, nbytes);
        return;
    }
    size_t off = 0u;
    for (; off + 32u <= nbytes; off += 32u) {
        uint64_t a0, a1, a2, a3;
        uint32_t i = 0u;
        if (accumulate) {
            a0 = load_u64(dst + off);
            a1 = load_u64(dst + off + 8u);
            a2 = load_u64(dst + off + 16u);
            a3 = load_u64(dst + off + 24u);
        } else {
            const uint8_t* const s0 = srcs[0] + off;
            a0 = load_u64(s0);
            a1 = load_u64(s0 + 8u);
            a2 = load_u64(s0 + 16u);
            a3 = load_u64(s0 + 24u);
            i = 1u;
        }
        for (; i < cnt; ++i) {
            const uint8_t* const si = srcs[i] + off;
            a0 ^= load_u64(si);
            a1 ^= load_u64(si + 8u);
            a2 ^= load_u64(si + 16u);
            a3 ^= load_u64(si + 24u);
        }
        store_u64(dst + off, a0);
        store_u64(dst + off + 8u, a1);
        store_u64(dst + off + 16u, a2);
        store_u64(dst + off + 24u, a3);
    }
    for (; off + 8u <= nbytes; off += 8u) {
        uint64_t a0 = accumulate ? load_u64(dst + off) : load_u64(srcs[0] + off);
        for (uint32_t i = accumulate ? 0u : 1u; i < cnt; ++i) {
            a0 ^= load_u64(srcs[i] + off);
        }
        store_u64(dst + off, a0);
    }
    for (; off < nbytes; ++off) {
        uint8_t acc = accumulate ? dst[off] : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) acc ^= srcs[i][off];
        dst[off] = acc;
    }
}


SERVAL_SCALAR_NO_VEC void stream_uep_gf8_varlen_dot_1dst_scalar(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    if (nbytes == 0u) return;
    if (coeffs == nullptr) {
        bool wrote = accumulate;
        for (uint32_t j = 0u; j < cnt; ++j) {
            const size_t qs = src_qsimd8[j];
            if (qs == 0u) continue;
            const size_t lim = (qs < nbytes) ? qs : nbytes;
            const uint8_t* const sp = srcs[j];
            if (!wrote) {
                std::memcpy(dst, sp, lim);
                if (lim < nbytes) std::memset(dst + lim, 0, nbytes - lim);
                wrote = true;
            } else {
                size_t off = 0u;
                for (; off + 32u <= lim; off += 32u) {
                    store_u64(dst + off, load_u64(dst + off) ^ load_u64(sp + off));
                    store_u64(dst + off + 8u, load_u64(dst + off + 8u) ^ load_u64(sp + off + 8u));
                    store_u64(dst + off + 16u, load_u64(dst + off + 16u) ^ load_u64(sp + off + 16u));
                    store_u64(dst + off + 24u, load_u64(dst + off + 24u) ^ load_u64(sp + off + 24u));
                }
                for (; off + 8u <= lim; off += 8u) {
                    store_u64(dst + off, load_u64(dst + off) ^ load_u64(sp + off));
                }
                for (; off < lim; ++off) dst[off] ^= sp[off];
            }
        }
        if (!wrote) std::memset(dst, 0, nbytes);
        return;
    }
    if (!accumulate) {
        std::memset(dst, 0, nbytes);
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t c = coeffs[i];
        const size_t qs = src_qsimd8[i];
        if (c == 0u || qs == 0u) continue;
        const size_t lim = (qs < nbytes) ? qs : nbytes;
        scalar_mul_gf8_range(dst, srcs[i], c, lim, true);
    }
}


SERVAL_SCALAR_NO_VEC bool stream_is_zero_buf_scalar(const uint8_t* p, size_t n) noexcept {
    uint64_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i + 0u, 8u);
        std::memcpy(&w1, p + i + 8u, 8u);
        std::memcpy(&w2, p + i + 16u, 8u);
        std::memcpy(&w3, p + i + 24u, 8u);
        a0 |= w0; a1 |= w1; a2 |= w2; a3 |= w3;
    }
    uint64_t acc = (a0 | a1) | (a2 | a3);
    for (; i + 8u <= n; i += 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p + i, 8u);
        acc |= w;
    }
    if (acc != 0u) return false;
    uint8_t acc8 = 0u;
    for (; i < n; ++i) acc8 = static_cast<uint8_t>(acc8 | p[i]);
    return acc8 == 0u;
}

}  // namespace serval::v2::stream
