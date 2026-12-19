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

#include "cheetah_rateless/tower.hpp"
#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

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

struct alignas(64) Gf8Mul256Table {
    uint8_t row[256][256]{};
    uint8_t a20[256]{};
    uint8_t a6c[256]{};
};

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

static constexpr Gf8Mul256Table kGf8Mul = make_gf8_mul256_ce();

static CHEETAH_FORCE_INLINE constexpr uint8_t gf8_mul_fast(uint8_t a, uint8_t b) noexcept {
    return kGf8Mul.row[b][a];
}

consteval uint8_t gf8_inv_ce(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    for (uint32_t b = 1u; b < 256u; ++b) {
        if (kGf8Mul.row[a][b] == 1u) return static_cast<uint8_t>(b);
    }
    return 0u;
}

consteval uint16_t gf16_mul_ce(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = kGf8Mul.row[b0][a0];
    const uint8_t p1 = kGf8Mul.a20[kGf8Mul.row[b1][a1]];
    const uint8_t p2 = kGf8Mul.row[static_cast<uint8_t>(b0 ^ b1)][static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p1) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p2) << 8u));
}

consteval uint16_t gf16_inv_ce(uint16_t a) noexcept {
    if (a == 0u) return 0u;
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t norm = static_cast<uint8_t>(
        kGf8Mul.row[static_cast<uint8_t>(a0 ^ a1)][a0] ^
        kGf8Mul.a20[kGf8Mul.row[a1][a1]]);
    const uint8_t inv_n = gf8_inv_ce(norm);
    const uint8_t lo = kGf8Mul.row[inv_n][static_cast<uint8_t>(a0 ^ a1)];
    const uint8_t hi = kGf8Mul.row[inv_n][a1];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

consteval uint32_t gf32_mul_ce(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = gf16_mul_ce(a0, b0);
    const uint16_t p1 = gf16_mul_ce(0x2000u, gf16_mul_ce(a1, b1));
    const uint16_t p2 = gf16_mul_ce(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p1)) |
           (static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p2)) << 16u);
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

consteval uint64_t gf64_inv_ce(uint64_t a) noexcept {
    if (a == 0u) return 0u;
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32u);
    const uint32_t norm = gf32_mul_ce(a0, a0 ^ a1) ^
                          gf32_mul_ce(0x20000000u, gf32_mul_ce(a1, a1));
    const uint32_t inv_n = gf32_inv_ce(norm);
    const uint32_t lo = gf32_mul_ce(a0 ^ a1, inv_n);
    const uint32_t hi = gf32_mul_ce(a1, inv_n);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
}

// Pre-expanded GF(2^16) Karatsuba triples for T32 & T64 indexed kernels
struct Tw32Gf16 {
    uint16_t c0;
    uint16_t bc1;
    uint16_t cs;
};

struct Tw64Gf16 {
    Tw32Gf16 a;
    Tw32Gf16 b;
    Tw32Gf16 s;
};

consteval Tw32Gf16 make_tw32_gf16_ce(uint32_t w) noexcept {
    const uint16_t c0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t c1 = static_cast<uint16_t>(w >> 16u);
    return Tw32Gf16{c0, gf16_mul_ce(0x2000u, c1), static_cast<uint16_t>(c0 ^ c1)};
}

struct TinyTw16Tables {
    Tw32Gf16 tw32[128]{};
    Tw64Gf16 tw64[128]{};
};

consteval TinyTw16Tables make_tiny_tw16_ce() noexcept {
    TinyTw16Tables tbl{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        tbl.tw32[z] = make_tw32_gf16_ce(gf32_inv_ce(0x80000000u ^ z));
        const uint64_t c64 = gf64_inv_ce((uint64_t{1u} << 63u) ^ static_cast<uint64_t>(z));
        const uint32_t c0 = static_cast<uint32_t>(c64);
        const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
        tbl.tw64[z].a = make_tw32_gf16_ce(c0);
        tbl.tw64[z].b = make_tw32_gf16_ce(gf32_mul_ce(0x20000000u, c1));
        tbl.tw64[z].s = make_tw32_gf16_ce(c0 ^ c1);
    }
    return tbl;
}

static constexpr TinyTw16Tables kTinyTw16 = make_tiny_tw16_ce();

struct Tw32Entry {
    uint8_t k[9]{};
};

static CHEETAH_FORCE_INLINE uint16_t gf16_mul_beta_rt(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kGf8Mul.a6c[x1];
    const uint8_t hi = kGf8Mul.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

static CHEETAH_FORCE_INLINE uint32_t gf32_mul_gamma_rt(uint32_t x) noexcept {
    const uint16_t x0 = static_cast<uint16_t>(x & 0xFFFFu);
    const uint16_t x1 = static_cast<uint16_t>(x >> 16u);
    const uint16_t lo = gf16_mul_beta_rt(gf16_mul_beta_rt(x1));
    const uint16_t hi = gf16_mul_beta_rt(static_cast<uint16_t>(x0 ^ x1));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

static CHEETAH_FORCE_INLINE Tw32Gf16 make_tw32_gf16_rt(uint32_t w) noexcept {
    const uint16_t c0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t c1 = static_cast<uint16_t>(w >> 16u);
    return Tw32Gf16{c0, gf16_mul_beta_rt(c1), static_cast<uint16_t>(c0 ^ c1)};
}

static CHEETAH_FORCE_INLINE Tw32Entry make_tw32_rt(uint32_t w) noexcept {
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
    e.k[0] = a0; e.k[1] = kGf8Mul.a20[a1]; e.k[2] = static_cast<uint8_t>(a0 ^ a1);
    e.k[3] = b0; e.k[4] = kGf8Mul.a20[b1]; e.k[5] = static_cast<uint8_t>(b0 ^ b1);
    e.k[6] = c0; e.k[7] = kGf8Mul.a20[c1]; e.k[8] = static_cast<uint8_t>(c0 ^ c1);
    return e;
}

static CHEETAH_FORCE_INLINE uint64_t load_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, 8u);
    return v;
}

static CHEETAH_FORCE_INLINE void store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, 8u);
}

// ============================================================================
// Direct Unpacked 4x-Unrolled Byte Sweeps on Precomputed kGf8Mul.row[c]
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
    const uint8_t* const tbl = kGf8Mul.row[c];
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

static CHEETAH_NOINLINE void scalar_mul_gf16_range(uint8_t* d0, uint8_t* d1,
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
    const uint8_t* const t0 = kGf8Mul.row[k0];
    const uint8_t* const t1 = kGf8Mul.row[k1];
    const uint8_t* const t2 = kGf8Mul.row[k2];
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
    scalar_mul_gf16_range(d0, d1, s0, s1, b0, kGf8Mul.a20[b1], static_cast<uint8_t>(b0 ^ b1), n, accumulate);
}

// ============================================================================
// 1. T32 & T64 64-Byte Planar Leaves (Branchless 4x-Unrolled GF(2^16) Log/Exp)
// ============================================================================

static CHEETAH_FORCE_INLINE uint16_t gf16_mul_exp_nz(uint16_t a,
                                                     const uint16_t* log_tbl,
                                                     const uint16_t* exp_b) noexcept {
    if (a == 0u) [[unlikely]] return 0u;
    return exp_b[log_tbl[a]];
}

static CHEETAH_FORCE_INLINE void gf32_mac_16sym_gf16(
    uint16_t acc0[16], uint16_t acc1[16],
    const uint8_t* p, const Tw32Gf16& tw,
    const uint16_t* log_tbl, const uint16_t* exp_tbl) noexcept {
    const uint16_t* const e0 = exp_tbl + log_tbl[tw.c0];
    const uint16_t* const e1 = exp_tbl + log_tbl[tw.bc1];
    const uint16_t* const es = exp_tbl + log_tbl[tw.cs];
    if (tw.c0 != 0u && tw.bc1 != 0u && tw.cs != 0u) [[likely]] {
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

static CHEETAH_FORCE_INLINE void gf64_mac_8sym_gf16(
    uint16_t L0[8], uint16_t L1[8], uint16_t H0[8], uint16_t H1[8],
    const uint8_t* p, const Tw64Gf16& tw,
    const uint16_t* log_tbl, const uint16_t* exp_tbl) noexcept {
    const uint16_t* const ea0 = exp_tbl + log_tbl[tw.a.c0];
    const uint16_t* const ea1 = exp_tbl + log_tbl[tw.a.bc1];
    const uint16_t* const eas = exp_tbl + log_tbl[tw.a.cs];
    const uint16_t* const eb0 = exp_tbl + log_tbl[tw.b.c0];
    const uint16_t* const eb1 = exp_tbl + log_tbl[tw.b.bc1];
    const uint16_t* const ebs = exp_tbl + log_tbl[tw.b.cs];
    const uint16_t* const es0 = exp_tbl + log_tbl[tw.s.c0];
    const uint16_t* const es1 = exp_tbl + log_tbl[tw.s.bc1];
    const uint16_t* const ess = exp_tbl + log_tbl[tw.s.cs];
    const bool all_nz =
        (tw.a.c0 != 0u && tw.a.bc1 != 0u && tw.a.cs != 0u &&
         tw.b.c0 != 0u && tw.b.bc1 != 0u && tw.b.cs != 0u &&
         tw.s.c0 != 0u && tw.s.bc1 != 0u && tw.s.cs != 0u);
    if (all_nz) [[likely]] {
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t a0 = static_cast<uint16_t>(static_cast<uint16_t>(p[j]) |
                                                      static_cast<uint16_t>(static_cast<uint16_t>(p[16u + j]) << 8u));
            const uint16_t a1 = static_cast<uint16_t>(static_cast<uint16_t>(p[8u + j]) |
                                                      static_cast<uint16_t>(static_cast<uint16_t>(p[24u + j]) << 8u));
            const uint16_t b0 = static_cast<uint16_t>(static_cast<uint16_t>(p[32u + j]) |
                                                      static_cast<uint16_t>(static_cast<uint16_t>(p[48u + j]) << 8u));
            const uint16_t b1 = static_cast<uint16_t>(static_cast<uint16_t>(p[40u + j]) |
                                                      static_cast<uint16_t>(static_cast<uint16_t>(p[56u + j]) << 8u));
            const uint16_t s0 = static_cast<uint16_t>(a0 ^ b0);
            const uint16_t s1 = static_cast<uint16_t>(a1 ^ b1);

            const uint16_t pa0 = gf16_mul_exp_nz(a0, log_tbl, ea0);
            const uint16_t pa1 = gf16_mul_exp_nz(a1, log_tbl, ea1);
            const uint16_t pa2 = gf16_mul_exp_nz(static_cast<uint16_t>(a0 ^ a1), log_tbl, eas);
            const uint16_t qa0 = static_cast<uint16_t>(pa0 ^ pa1);
            const uint16_t qa1 = static_cast<uint16_t>(pa0 ^ pa2);

            const uint16_t pb0 = gf16_mul_exp_nz(b0, log_tbl, eb0);
            const uint16_t pb1 = gf16_mul_exp_nz(b1, log_tbl, eb1);
            const uint16_t pb2 = gf16_mul_exp_nz(static_cast<uint16_t>(b0 ^ b1), log_tbl, ebs);

            const uint16_t ps0 = gf16_mul_exp_nz(s0, log_tbl, es0);
            const uint16_t ps1 = gf16_mul_exp_nz(s1, log_tbl, es1);
            const uint16_t ps2 = gf16_mul_exp_nz(static_cast<uint16_t>(s0 ^ s1), log_tbl, ess);

            L0[j] = static_cast<uint16_t>(L0[j] ^ qa0 ^ pb0 ^ pb1);
            L1[j] = static_cast<uint16_t>(L1[j] ^ qa1 ^ pb0 ^ pb2);
            H0[j] = static_cast<uint16_t>(H0[j] ^ qa0 ^ ps0 ^ ps1);
            H1[j] = static_cast<uint16_t>(H1[j] ^ qa1 ^ ps0 ^ ps2);
        }
        return;
    }
    auto mul_opt = [&](uint16_t v, uint16_t c, const uint16_t* eb) noexcept -> uint16_t {
        return (c != 0u && v != 0u) ? eb[log_tbl[v]] : 0u;
    };
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint16_t a0 = static_cast<uint16_t>(static_cast<uint16_t>(p[j]) |
                                                  static_cast<uint16_t>(static_cast<uint16_t>(p[16u + j]) << 8u));
        const uint16_t a1 = static_cast<uint16_t>(static_cast<uint16_t>(p[8u + j]) |
                                                  static_cast<uint16_t>(static_cast<uint16_t>(p[24u + j]) << 8u));
        const uint16_t b0 = static_cast<uint16_t>(static_cast<uint16_t>(p[32u + j]) |
                                                  static_cast<uint16_t>(static_cast<uint16_t>(p[48u + j]) << 8u));
        const uint16_t b1 = static_cast<uint16_t>(static_cast<uint16_t>(p[40u + j]) |
                                                  static_cast<uint16_t>(static_cast<uint16_t>(p[56u + j]) << 8u));
        const uint16_t s0 = static_cast<uint16_t>(a0 ^ b0);
        const uint16_t s1 = static_cast<uint16_t>(a1 ^ b1);
        const uint16_t pa0 = mul_opt(a0, tw.a.c0, ea0);
        const uint16_t qa0 = static_cast<uint16_t>(pa0 ^ mul_opt(a1, tw.a.bc1, ea1));
        const uint16_t qa1 = static_cast<uint16_t>(pa0 ^ mul_opt(static_cast<uint16_t>(a0 ^ a1), tw.a.cs, eas));
        const uint16_t pb0 = mul_opt(b0, tw.b.c0, eb0);
        const uint16_t ps0 = mul_opt(s0, tw.s.c0, es0);
        L0[j] = static_cast<uint16_t>(L0[j] ^ qa0 ^ pb0 ^ mul_opt(b1, tw.b.bc1, eb1));
        L1[j] = static_cast<uint16_t>(L1[j] ^ qa1 ^ pb0 ^ mul_opt(static_cast<uint16_t>(b0 ^ b1), tw.b.cs, ebs));
        H0[j] = static_cast<uint16_t>(H0[j] ^ qa0 ^ ps0 ^ mul_opt(s1, tw.s.bc1, es1));
        H1[j] = static_cast<uint16_t>(H1[j] ^ qa1 ^ ps0 ^ mul_opt(static_cast<uint16_t>(s0 ^ s1), tw.s.cs, ess));
    }
}

static inline void finish_gf32_16sym(uint8_t* dst, const uint16_t acc0[16], const uint16_t acc1[16],
                                     bool accumulate) noexcept {
    if (accumulate) {
        for (uint32_t k = 0u; k < 16u; ++k) {
            dst[k] ^= static_cast<uint8_t>(acc0[k] & 0xFFu);
            dst[32u + k] ^= static_cast<uint8_t>(acc0[k] >> 8u);
            dst[16u + k] ^= static_cast<uint8_t>(acc1[k] & 0xFFu);
            dst[48u + k] ^= static_cast<uint8_t>(acc1[k] >> 8u);
        }
    } else {
        for (uint32_t k = 0u; k < 16u; ++k) {
            dst[k] = static_cast<uint8_t>(acc0[k] & 0xFFu);
            dst[32u + k] = static_cast<uint8_t>(acc0[k] >> 8u);
            dst[16u + k] = static_cast<uint8_t>(acc1[k] & 0xFFu);
            dst[48u + k] = static_cast<uint8_t>(acc1[k] >> 8u);
        }
    }
}

static inline void finish_gf64_8sym(uint8_t* dst,
                                    const uint16_t L0[8], const uint16_t L1[8],
                                    const uint16_t H0[8], const uint16_t H1[8],
                                    bool accumulate) noexcept {
    if (accumulate) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j] ^= static_cast<uint8_t>(L0[j] & 0xFFu);
            dst[16u + j] ^= static_cast<uint8_t>(L0[j] >> 8u);
            dst[8u + j] ^= static_cast<uint8_t>(L1[j] & 0xFFu);
            dst[24u + j] ^= static_cast<uint8_t>(L1[j] >> 8u);
            dst[32u + j] ^= static_cast<uint8_t>(H0[j] & 0xFFu);
            dst[48u + j] ^= static_cast<uint8_t>(H0[j] >> 8u);
            dst[40u + j] ^= static_cast<uint8_t>(H1[j] & 0xFFu);
            dst[56u + j] ^= static_cast<uint8_t>(H1[j] >> 8u);
        }
    } else {
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j] = static_cast<uint8_t>(L0[j] & 0xFFu);
            dst[16u + j] = static_cast<uint8_t>(L0[j] >> 8u);
            dst[8u + j] = static_cast<uint8_t>(L1[j] & 0xFFu);
            dst[24u + j] = static_cast<uint8_t>(L1[j] >> 8u);
            dst[32u + j] = static_cast<uint8_t>(H0[j] & 0xFFu);
            dst[48u + j] = static_cast<uint8_t>(H0[j] >> 8u);
            dst[40u + j] = static_cast<uint8_t>(H1[j] & 0xFFu);
            dst[56u + j] = static_cast<uint8_t>(H1[j] >> 8u);
        }
    }
}

static inline void add_folded5_scaled_scalar(uint8_t* cb, const uint8_t* src, uint16_t c16,
                                             uint8_t k, const uint8_t* rho_pows,
                                             size_t coded_bytes, size_t cache_stride) noexcept {
    const size_t half = coded_bytes >> 1u;
    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    const uint8_t* const tw0 = kGf8Mul.row[b0];
    const uint8_t* const tw1 = kGf8Mul.row[kGf8Mul.a20[b1]];
    const uint8_t* const tws = kGf8Mul.row[static_cast<uint8_t>(b0 ^ b1)];

    uint8_t* const c0 = cb;
    uint8_t* const c1 = cb + cache_stride;
    uint8_t* const c2 = cb + 2u * cache_stride;
    uint8_t* const c3 = cb + 3u * cache_stride;
    uint8_t* const c4 = cb + 4u * cache_stride;

    if (k == 0u) {
        for (size_t off = 0u; off < half; ++off) {
            const size_t oh = half + off;
            const uint8_t v0 = src[off], v1 = src[oh];
            const uint8_t m = tw0[v0];
            const uint8_t t0 = static_cast<uint8_t>(m ^ tw1[v1]);
            const uint8_t t1 = static_cast<uint8_t>(m ^ tws[static_cast<uint8_t>(v0 ^ v1)]);
            c0[off] ^= t0; c0[oh] ^= t1;
            c1[off] ^= t0; c1[oh] ^= t1;
            c2[off] ^= t0; c2[oh] ^= t1;
            c3[off] ^= t0; c3[oh] ^= t1;
            c4[off] ^= t0; c4[oh] ^= t1;
        }
        return;
    }

    const uint8_t* const tr1 = kGf8Mul.row[rho_pows[k % 5u]];
    const uint8_t* const tr2 = kGf8Mul.row[rho_pows[(2u * k) % 5u]];
    const uint8_t* const tr3 = kGf8Mul.row[rho_pows[(3u * k) % 5u]];
    const uint8_t* const tr4 = kGf8Mul.row[rho_pows[(4u * k) % 5u]];

    for (size_t off = 0u; off < half; ++off) {
        const size_t oh = half + off;
        const uint8_t v0 = src[off], v1 = src[oh];
        const uint8_t m = tw0[v0];
        const uint8_t t0 = static_cast<uint8_t>(m ^ tw1[v1]);
        const uint8_t t1 = static_cast<uint8_t>(m ^ tws[static_cast<uint8_t>(v0 ^ v1)]);
        c0[off] ^= t0; c0[oh] ^= t1;
        c1[off] ^= tr1[t0]; c1[oh] ^= tr1[t1];
        c2[off] ^= tr2[t0]; c2[oh] ^= tr2[t1];
        c3[off] ^= tr3[t0]; c3[oh] ^= tr3[t1];
        c4[off] ^= tr4[t0]; c4[oh] ^= tr4[t1];
    }
}

}  // namespace

namespace serval::v2::stream {

void tiny_scale_gf32_64b_scalar(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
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

void tiny_dot_gf32_64b_scalar(uint8_t* dst, const uint8_t* const* srcs,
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

void tiny_dot_gf32_64b_indexed_scalar(uint8_t* dst, const uint8_t* const* srcs,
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

void tiny_scale_gf64_64b_scalar(uint8_t* dst, const uint8_t* src, uint64_t c64, bool accumulate) noexcept {
    if (c64 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c64 == 1u) {
        if (accumulate) {
            scalar_xor_range(dst, src, 64u);
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    const uint32_t c0 = static_cast<uint32_t>(c64);
    const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
    const Tw64Gf16 tw{make_tw32_gf16_rt(c0), make_tw32_gf16_rt(gf32_mul_gamma_rt(c1)),
                      make_tw32_gf16_rt(c0 ^ c1)};
    uint16_t L0[8]{}, L1[8]{}, H0[8]{}, H1[8]{};
    gf64_mac_8sym_gf16(L0, L1, H0, H1, src, tw, tbl.log_table, tbl.exp_table);
    finish_gf64_8sym(dst, L0, L1, H0, H1, accumulate);
}

void tiny_dot_gf64_64b_scalar(uint8_t* dst, const uint8_t* const* srcs,
                              const uint64_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        tiny_scale_gf64_64b_scalar(dst, srcs[0], coeffs[0], accumulate);
        return;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    uint16_t L0[8]{}, L1[8]{}, H0[8]{}, H1[8]{};
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint64_t c = coeffs[i];
        if (c == 0u) continue;
        const uint8_t* const p = srcs[i];
        if (c == 1u) {
            for (uint32_t j = 0u; j < 8u; ++j) {
                L0[j] ^= static_cast<uint16_t>(static_cast<uint16_t>(p[j]) |
                                               static_cast<uint16_t>(static_cast<uint16_t>(p[16u + j]) << 8u));
                L1[j] ^= static_cast<uint16_t>(static_cast<uint16_t>(p[8u + j]) |
                                               static_cast<uint16_t>(static_cast<uint16_t>(p[24u + j]) << 8u));
                H0[j] ^= static_cast<uint16_t>(static_cast<uint16_t>(p[32u + j]) |
                                               static_cast<uint16_t>(static_cast<uint16_t>(p[48u + j]) << 8u));
                H1[j] ^= static_cast<uint16_t>(static_cast<uint16_t>(p[40u + j]) |
                                               static_cast<uint16_t>(static_cast<uint16_t>(p[56u + j]) << 8u));
            }
        } else {
            const uint32_t c0 = static_cast<uint32_t>(c);
            const uint32_t c1 = static_cast<uint32_t>(c >> 32u);
            const Tw64Gf16 tw{make_tw32_gf16_rt(c0), make_tw32_gf16_rt(gf32_mul_gamma_rt(c1)),
                              make_tw32_gf16_rt(c0 ^ c1)};
            gf64_mac_8sym_gf16(L0, L1, H0, H1, p, tw, tbl.log_table, tbl.exp_table);
        }
    }
    finish_gf64_8sym(dst, L0, L1, H0, H1, accumulate);
}

void tiny_dot_gf64_64b_indexed_scalar(uint8_t* dst, const uint8_t* const* srcs,
                                      const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    const auto& tbl = serval::gf16_log_exp_tables();
    uint16_t L0[8]{}, L1[8]{}, H0[8]{}, H1[8]{};
    for (uint32_t i = 0u; i < cnt; ++i) {
        gf64_mac_8sym_gf16(L0, L1, H0, H1, srcs[i], kTinyTw16.tw64[z_idx[i] & 127u],
                           tbl.log_table, tbl.exp_table);
    }
    finish_gf64_8sym(dst, L0, L1, H0, H1, accumulate);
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

void stream_m2_eval_cache_scalar(uint8_t* dst, const uint8_t* cache_base,
                                 uint32_t A, uint32_t d,
                                 const uint8_t* c8_vec, const uint16_t* w16_vec,
                                 size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u || A == 0u) return;
    if (d == 0u) {
        std::memset(dst, 0, coded_bytes);
        return;
    }
    if (d == 1u) {
        const uint8_t* srcs[64];
        for (uint32_t a0 = 0u; a0 < A; a0 += 64u) {
            const uint32_t n = (A - a0 > 64u) ? 64u : (A - a0);
            for (uint32_t i = 0u; i < n; ++i) {
                srcs[i] = cache_base + static_cast<size_t>(a0 + i) * cache_stride;
            }
            stream_dot_gf16_1dst_scalar(dst, srcs, w16_vec + a0, n, coded_bytes, a0 > 0u);
        }
        return;
    }

    const size_t half = coded_bytes >> 1u;
    const size_t stride_A = static_cast<size_t>(A) * cache_stride;
    uint8_t* const dst_hi = dst + half;
    const uint32_t d_lim = (d < 8u) ? d : 8u;
    const uint8_t* tc[8];
    for (uint32_t k = 1u; k < d_lim; ++k) tc[k] = kGf8Mul.row[c8_vec[k]];

    bool dst_init = false;
    for (uint32_t a = 0u; a < A; ++a) {
        const uint16_t w = w16_vec[a];
        if (w == 0u) continue;
        const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * cache_stride;
        const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
        const uint8_t* const tw0 = kGf8Mul.row[b0];
        const uint8_t* const tw1 = kGf8Mul.row[kGf8Mul.a20[b1]];
        const uint8_t* const tws = kGf8Mul.row[static_cast<uint8_t>(b0 ^ b1)];

        for (size_t off = 0u; off < half; ++off) {
            uint8_t f0 = base_a[off];
            uint8_t f1 = base_a[half + off];
            for (uint32_t k = 1u; k < d_lim; ++k) {
                const uint8_t* const pk = base_a + static_cast<size_t>(k) * stride_A;
                f0 ^= tc[k][pk[off]];
                f1 ^= tc[k][pk[half + off]];
            }
            uint8_t r0, r1;
            if (w == 1u) {
                r0 = f0; r1 = f1;
            } else {
                const uint8_t m = tw0[f0];
                r0 = static_cast<uint8_t>(m ^ tw1[f1]);
                r1 = static_cast<uint8_t>(m ^ tws[static_cast<uint8_t>(f0 ^ f1)]);
            }
            if (dst_init) {
                dst[off] ^= r0;
                dst_hi[off] ^= r1;
            } else {
                dst[off] = r0;
                dst_hi[off] = r1;
            }
        }
        dst_init = true;
    }
    if (!dst_init) std::memset(dst, 0, coded_bytes);
}

void stream_m2_eval_cache_cm_d5_scalar(uint8_t* dst, const uint8_t* cache_base,
                                       uint32_t A, const uint8_t* c8_vec,
                                       const uint16_t* w16_vec,
                                       size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u || A == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;
    const size_t s1 = cache_stride;
    const size_t s2 = cache_stride * 2u;
    const size_t s3 = cache_stride * 3u;
    const size_t s4 = cache_stride * 4u;
    const bool all_one = (c8_vec[1] == 1u && c8_vec[2] == 1u && c8_vec[3] == 1u && c8_vec[4] == 1u);

    // 2-stage L1D-hot 512B/plane strip keeps GPR pressure <= 10 (0 GPR spills on x86-64!).
    constexpr size_t kStrip = 512u;
    alignas(64) uint8_t fold_lo[kStrip];
    alignas(64) uint8_t fold_hi[kStrip];
    const uint8_t* const tc1 = kGf8Mul.row[c8_vec[1]];
    const uint8_t* const tc2 = kGf8Mul.row[c8_vec[2]];
    const uint8_t* const tc3 = kGf8Mul.row[c8_vec[3]];
    const uint8_t* const tc4 = kGf8Mul.row[c8_vec[4]];

    for (size_t sl = 0u; sl < half; sl += kStrip) {
        const size_t sl_len = (half - sl > kStrip) ? kStrip : (half - sl);
        bool acc_cur = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a * 5u) * cache_stride + sl;
            const uint8_t* const p0h = p0 + half;
            if (all_one) {
                size_t off = 0u;
                for (; off + 8u <= sl_len; off += 8u) {
                    store_u64(fold_lo + off,
                              load_u64(p0 + off) ^ load_u64(p0 + s1 + off) ^
                              load_u64(p0 + s2 + off) ^ load_u64(p0 + s3 + off) ^ load_u64(p0 + s4 + off));
                    store_u64(fold_hi + off,
                              load_u64(p0h + off) ^ load_u64(p0h + s1 + off) ^
                              load_u64(p0h + s2 + off) ^ load_u64(p0h + s3 + off) ^ load_u64(p0h + s4 + off));
                }
                for (; off < sl_len; ++off) {
                    fold_lo[off] = static_cast<uint8_t>(p0[off] ^ p0[s1 + off] ^ p0[s2 + off] ^ p0[s3 + off] ^ p0[s4 + off]);
                    fold_hi[off] = static_cast<uint8_t>(p0h[off] ^ p0h[s1 + off] ^ p0h[s2 + off] ^ p0h[s3 + off] ^ p0h[s4 + off]);
                }
            } else {
                const uint8_t* const p1 = p0 + s1;
                const uint8_t* const p2 = p0 + s2;
                const uint8_t* const p3 = p0 + s3;
                const uint8_t* const p4 = p0 + s4;
                for (size_t off = 0u; off < sl_len; ++off) {
                    fold_lo[off] = static_cast<uint8_t>(p0[off] ^ tc1[p1[off]] ^ tc2[p2[off]] ^ tc3[p3[off]] ^ tc4[p4[off]]);
                }
                const uint8_t* const p1h = p0h + s1;
                const uint8_t* const p2h = p0h + s2;
                const uint8_t* const p3h = p0h + s3;
                const uint8_t* const p4h = p0h + s4;
                for (size_t off = 0u; off < sl_len; ++off) {
                    fold_hi[off] = static_cast<uint8_t>(p0h[off] ^ tc1[p1h[off]] ^ tc2[p2h[off]] ^ tc3[p3h[off]] ^ tc4[p4h[off]]);
                }
            }
            scalar_mul_gf16_c16_range(dst + sl, dst_hi + sl, fold_lo, fold_hi, w, sl_len, acc_cur);
            acc_cur = true;
        }
        if (!acc_cur) {
            std::memset(dst + sl, 0, sl_len);
            std::memset(dst_hi + sl, 0, sl_len);
        }
    }
}

void stream_batch_mul_add_gf16_scalar(uint8_t* const* dsts, const uint8_t* const* srcs,
                                      const uint16_t* c16s, uint64_t init_mask,
                                      uint32_t cnt, size_t coded_bytes) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const bool is_init = (i < 64u) && (((init_mask >> i) & 1ULL) != 0u);
        scalar_mul_gf16_c16_range(dsts[i], dsts[i] + half,
                                  srcs[i], srcs[i] + half,
                                  c16s[i], half, !is_init);
    }
}

void stream_r4_add_d_gf8_scalar(uint8_t* bank_base, const uint8_t* src,
                                const uint8_t* c8s, uint32_t init_mask,
                                uint32_t d, size_t coded_bytes) noexcept {
    if (d == 0u || coded_bytes == 0u) return;
    const uint32_t d_lim = (d < 8u) ? d : 8u;
    for (uint32_t h = 0u; h < d_lim; ++h) {
        const bool init = ((init_mask >> h) & 1u) != 0u;
        scalar_mul_gf8_range(bank_base + static_cast<size_t>(h) * coded_bytes,
                             src, c8s[h], coded_bytes, !init);
    }
}

void stream_r4_fold_class_gf8_scalar(uint8_t* class_base, uint32_t d,
                                     const uint8_t* rho_pows, size_t coded_bytes, size_t cache_stride) noexcept {
    if (d <= 1u || coded_bytes == 0u) return;
    const uint32_t d_lim = (d < 8u) ? d : 8u;
    if (d_lim == 5u && ((rho_pows[1] ^ rho_pows[2] ^ rho_pows[3] ^ rho_pows[4]) == 1u)) {
        // R4-K05: 5-lookup Winograd/Rader 5-point DFT over GF(2^8) (down from 16 table lookups/byte!)
        const uint8_t* const tA = kGf8Mul.row[static_cast<uint8_t>(rho_pows[1] ^ rho_pows[4])];
        const uint8_t* const tB = kGf8Mul.row[rho_pows[2]];
        const uint8_t* const tC = kGf8Mul.row[static_cast<uint8_t>(rho_pows[1] ^ rho_pows[2])];
        const uint8_t* const tD = kGf8Mul.row[static_cast<uint8_t>(rho_pows[4] ^ rho_pows[2])];
        uint8_t* const c0 = class_base;
        uint8_t* const c1 = class_base + cache_stride;
        uint8_t* const c2 = class_base + 2u * cache_stride;
        uint8_t* const c3 = class_base + 3u * cache_stride;
        uint8_t* const c4 = class_base + 4u * cache_stride;
        for (size_t off = 0u; off < coded_bytes; ++off) {
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off], x3 = c3[off], x4 = c4[off];
            const uint8_t u1 = static_cast<uint8_t>(x1 ^ x4);
            const uint8_t u2 = static_cast<uint8_t>(x2 ^ x3);
            const uint8_t w = static_cast<uint8_t>(u1 ^ u2);
            const uint8_t p0 = tA[w];
            const uint8_t t1 = static_cast<uint8_t>(x0 ^ tB[w] ^ tA[static_cast<uint8_t>(x3 ^ x4)]);
            const uint8_t f1 = static_cast<uint8_t>(t1 ^ x3 ^ tC[u1]);
            const uint8_t f2 = static_cast<uint8_t>(t1 ^ x4 ^ tD[u2]);
            c0[off] = static_cast<uint8_t>(x0 ^ w);
            c1[off] = f1;
            c2[off] = f2;
            c3[off] = static_cast<uint8_t>(f2 ^ p0 ^ u1);
            c4[off] = static_cast<uint8_t>(f1 ^ p0 ^ u2);
        }
        return;
    }
    if (d_lim == 3u && ((rho_pows[1] ^ rho_pows[2]) == 1u)) {
        // R4-K05: 1-multiply 3-point DFT over GF(4) subset of GF(2^8) (down from 4 multiplies, +7.8% m2_decode!)
        uint8_t* const c0 = class_base;
        uint8_t* const c1 = class_base + cache_stride;
        uint8_t* const c2 = class_base + 2u * cache_stride;
        const uint8_t* const t1 = kGf8Mul.row[rho_pows[1]];
        for (size_t off = 0u; off < coded_bytes; ++off) {
            const uint8_t x0 = c0[off], x1 = c1[off], x2 = c2[off];
            const uint8_t u = static_cast<uint8_t>(x1 ^ x2);
            const uint8_t f1 = static_cast<uint8_t>(x0 ^ x2 ^ t1[u]);
            c0[off] = static_cast<uint8_t>(x0 ^ u);
            c1[off] = f1;
            c2[off] = static_cast<uint8_t>(f1 ^ u);
        }
        return;
    }
    for (size_t off = 0u; off < coded_bytes; ++off) {
        uint8_t x[8];
        for (uint32_t k = 0u; k < d_lim; ++k) x[k] = class_base[static_cast<size_t>(k) * cache_stride + off];
        for (uint32_t h = 0u; h < d_lim; ++h) {
            uint8_t fh = x[0];
            uint32_t hk = h;
            for (uint32_t k = 1u; k < d_lim; ++k) {
                fh = static_cast<uint8_t>(fh ^ ((hk == 0u) ? x[k] : kGf8Mul.row[rho_pows[hk]][x[k]]));
                hk += h;
                if (hk >= d_lim) hk -= d_lim;
            }
            class_base[static_cast<size_t>(h) * cache_stride + off] = fh;
        }
    }
}

template <bool AccumEv>
static CHEETAH_FORCE_INLINE void stream_r4_add_src_fused_scalar_impl(
    uint8_t* raw_p, uint8_t* mom_base,
    uint8_t* old_delay, uint8_t* new_delay,
    const uint8_t* data, uint8_t z_s,
    uint16_t ev_c16, uint16_t in_c16,
    size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const m0 = mom_base + 0u * coded_bytes;
    uint8_t* const m1 = mom_base + 1u * coded_bytes;
    uint8_t* const m2 = mom_base + 2u * coded_bytes;
    uint8_t* const m3 = mom_base + 3u * coded_bytes;

    // 3 low-GPR L1D-hot passes (<= 9 live GPRs per loop -> 0 GPR spills!)
    scalar_mul_gf16_c16_range(new_delay, new_delay + half, data, data + half, in_c16, half, false);
    scalar_mul_gf16_c16_range(old_delay, old_delay + half, raw_p, raw_p + half, ev_c16, half, AccumEv);

    const uint8_t z1 = z_s;
    if (z1 == 0u) {
        size_t off = 0u;
        for (; off + 8u <= coded_bytes; off += 8u) {
            const uint64_t n = load_u64(data + off);
            const uint64_t o = load_u64(raw_p + off);
            store_u64(raw_p + off, n);
            store_u64(m0 + off, load_u64(m0 + off) ^ n ^ o);
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t n = data[off], o = raw_p[off];
            raw_p[off] = n;
            m0[off] ^= static_cast<uint8_t>(n ^ o);
        }
        return;
    }

    const uint8_t z2 = gf8_mul_fast(z1, z1);
    const uint8_t z3 = gf8_mul_fast(z2, z1);
    const uint8_t* const tz1 = kGf8Mul.row[z1];
    const uint8_t* const tz2 = kGf8Mul.row[z2];
    const uint8_t* const tz3 = kGf8Mul.row[z3];

    size_t off = 0u;
    for (; off + 4u <= coded_bytes; off += 4u) {
        auto step = [&](size_t o) noexcept {
            const uint8_t n = data[o], old_b = raw_p[o];
            raw_p[o] = n;
            const uint8_t d = static_cast<uint8_t>(n ^ old_b);
            m0[o] ^= d;
            m1[o] ^= tz1[d];
            m2[o] ^= tz2[d];
            m3[o] ^= tz3[d];
        };
        step(off + 0u);
        step(off + 1u);
        step(off + 2u);
        step(off + 3u);
    }
    for (; off < coded_bytes; ++off) {
        const uint8_t n = data[off], old_b = raw_p[off];
        raw_p[off] = n;
        const uint8_t d = static_cast<uint8_t>(n ^ old_b);
        m0[off] ^= d;
        m1[off] ^= tz1[d];
        m2[off] ^= tz2[d];
        m3[off] ^= tz3[d];
    }
}

void stream_r4_add_src_fused_scalar(uint8_t* raw_p, uint8_t* mom_base,
                                    uint8_t* old_delay, uint8_t* new_delay,
                                    const uint8_t* data, uint8_t z_s,
                                    uint16_t ev_c16, uint16_t in_c16,
                                    size_t coded_bytes) noexcept {
    stream_r4_add_src_fused_scalar_impl<true>(raw_p, mom_base, old_delay, new_delay,
                                              data, z_s, ev_c16, in_c16, coded_bytes);
}

void stream_r4_add_src_r0_fused_scalar(uint8_t* raw_p, uint8_t* mom_base,
                                       uint8_t* ev_dst, uint8_t* in_dst,
                                       const uint8_t* data, uint8_t z_s,
                                       uint16_t ev_c16, uint16_t in_c16,
                                       size_t coded_bytes) noexcept {
    stream_r4_add_src_fused_scalar_impl<false>(raw_p, mom_base, ev_dst, in_dst,
                                               data, z_s, ev_c16, in_c16, coded_bytes);
}

void stream_m2_rebuild_chunk_scalar(uint8_t* cache_base, uint8_t* mom_base, uint32_t m_mom,
                                    const uint8_t* const* srcs, const uint8_t* dst_bins,
                                    const uint16_t* c16s, const uint8_t* z8s,
                                    uint32_t cnt, size_t coded_bytes, size_t cache_stride) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    const uint32_t m_lim = (m_mom < 6u) ? m_mom : 6u;

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t* const src = srcs[i];
        uint8_t* const bin0 = cache_base + static_cast<size_t>(dst_bins[i]) * cache_stride;
        uint8_t* const bin1 = bin0 + half;
        const uint16_t c16 = c16s[i];
        const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
        const uint8_t* const tc0 = kGf8Mul.row[b0];
        const uint8_t* const tc1 = kGf8Mul.row[kGf8Mul.a20[b1]];
        const uint8_t* const tcs = kGf8Mul.row[static_cast<uint8_t>(b0 ^ b1)];

        const uint8_t z1 = z8s[i];
        if (m_lim == 4u && z1 != 0u) {
            const uint8_t z2 = gf8_mul_fast(z1, z1);
            const uint8_t z3 = gf8_mul_fast(z2, z1);
            const uint8_t* const tz1 = kGf8Mul.row[z1];
            const uint8_t* const tz2 = kGf8Mul.row[z2];
            const uint8_t* const tz3 = kGf8Mul.row[z3];
            uint8_t* const m0 = mom_base;
            uint8_t* const m1 = mom_base + cache_stride;
            uint8_t* const m2 = mom_base + 2u * cache_stride;
            uint8_t* const m3 = mom_base + 3u * cache_stride;
            for (size_t off = 0u; off < half; ++off) {
                const size_t oh = half + off;
                const uint8_t s0 = src[off], s1 = src[oh];
                const uint8_t m = tc0[s0];
                bin0[off] ^= static_cast<uint8_t>(m ^ tc1[s1]);
                bin1[off] ^= static_cast<uint8_t>(m ^ tcs[static_cast<uint8_t>(s0 ^ s1)]);
                m0[off] ^= s0; m0[oh] ^= s1;
                m1[off] ^= tz1[s0]; m1[oh] ^= tz1[s1];
                m2[off] ^= tz2[s0]; m2[oh] ^= tz2[s1];
                m3[off] ^= tz3[s0]; m3[oh] ^= tz3[s1];
            }
            continue;
        }

        const uint8_t* tz[6];
        if (z1 != 0u && m_lim > 1u) {
            uint8_t zp = z1;
            for (uint32_t k = 1u; k < m_lim; ++k) {
                tz[k] = kGf8Mul.row[zp];
                zp = gf8_mul_fast(zp, z1);
            }
        }
        for (size_t off = 0u; off < half; ++off) {
            const size_t oh = half + off;
            const uint8_t s0 = src[off], s1 = src[oh];
            const uint8_t m = tc0[s0];
            bin0[off] ^= static_cast<uint8_t>(m ^ tc1[s1]);
            bin1[off] ^= static_cast<uint8_t>(m ^ tcs[static_cast<uint8_t>(s0 ^ s1)]);
            if (m_lim > 0u) {
                mom_base[off] ^= s0;
                mom_base[oh] ^= s1;
            }
            if (z1 != 0u) {
                for (uint32_t k = 1u; k < m_lim; ++k) {
                    uint8_t* const mk = mom_base + static_cast<size_t>(k) * cache_stride;
                    mk[off] ^= tz[k][s0];
                    mk[oh] ^= tz[k][s1];
                }
            }
        }
    }
}

void stream_m2_patch_pair_unfolded_scalar(uint8_t* cache_base, uint8_t* mom_base,
                                          const uint8_t* const* srcs_a,
                                          const uint8_t* const* srcs_b,
                                          const uint8_t* dst_bins_a,
                                          const uint8_t* dst_bins_b,
                                          const uint16_t* c16s_a, const uint16_t* c16s_b,
                                          const uint8_t* z8s, uint32_t pair_cnt,
                                          size_t coded_bytes, size_t cache_stride) noexcept {
    if (pair_cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const m0 = mom_base + 0u * cache_stride;
    uint8_t* const m1 = mom_base + 1u * cache_stride;
    uint8_t* const m2 = mom_base + 2u * cache_stride;
    uint8_t* const m3 = mom_base + 3u * cache_stride;

    for (uint32_t i = 0u; i < pair_cnt; ++i) {
        const uint8_t* const sa = srcs_a[i];
        const uint8_t* const sb = srcs_b[i];
        uint8_t* const ba = cache_base + static_cast<size_t>(dst_bins_a[i]) * cache_stride;
        uint8_t* const bb = cache_base + static_cast<size_t>(dst_bins_b[i]) * cache_stride;
        scalar_mul_gf16_c16_range(ba, ba + half, sa, sa + half, c16s_a[i], half, true);
        scalar_mul_gf16_c16_range(bb, bb + half, sb, sb + half, c16s_b[i], half, true);

        const uint8_t z1 = z8s[i];
        if (z1 == 0u) {
            size_t off = 0u;
            for (; off + 8u <= coded_bytes; off += 8u) {
                store_u64(m0 + off, load_u64(m0 + off) ^ load_u64(sa + off) ^ load_u64(sb + off));
            }
            for (; off < coded_bytes; ++off) m0[off] ^= static_cast<uint8_t>(sa[off] ^ sb[off]);
        } else {
            const uint8_t z2 = gf8_mul_fast(z1, z1);
            const uint8_t z3 = gf8_mul_fast(z2, z1);
            const uint8_t* const tz1 = kGf8Mul.row[z1];
            const uint8_t* const tz2 = kGf8Mul.row[z2];
            const uint8_t* const tz3 = kGf8Mul.row[z3];
            for (size_t off = 0u; off < coded_bytes; ++off) {
                const uint8_t d = static_cast<uint8_t>(sa[off] ^ sb[off]);
                m0[off] ^= d;
                m1[off] ^= tz1[d];
                m2[off] ^= tz2[d];
                m3[off] ^= tz3[d];
            }
        }
    }
}

void stream_m2_patch_folded_d5_scalar(uint8_t* cache_base, uint8_t* mom_base,
                                      const uint8_t* rho_pows,
                                      const uint8_t* const* srcs,
                                      const uint8_t* dst_as, const uint8_t* dst_ks,
                                      const uint16_t* c16s, const uint8_t* z8s,
                                      uint32_t pair_cnt, uint32_t total_cnt,
                                      size_t coded_bytes, size_t cache_stride) noexcept {
    if (total_cnt == 0u || coded_bytes == 0u) return;
    uint8_t* const m0 = mom_base + 0u * cache_stride;
    uint8_t* const m1 = mom_base + 1u * cache_stride;
    uint8_t* const m2 = mom_base + 2u * cache_stride;
    uint8_t* const m3 = mom_base + 3u * cache_stride;

    const uint32_t pair_end = pair_cnt * 2u;
    for (uint32_t i = 0u; i + 1u < pair_end && i + 1u < total_cnt; i += 2u) {
        const uint8_t* const sa = srcs[i];
        const uint8_t* const sb = srcs[i + 1u];
        add_folded5_scaled_scalar(cache_base + static_cast<size_t>(dst_as[i]) * 5u * cache_stride,
                                  sa, c16s[i], dst_ks[i], rho_pows, coded_bytes, cache_stride);
        add_folded5_scaled_scalar(cache_base + static_cast<size_t>(dst_as[i + 1u]) * 5u * cache_stride,
                                  sb, c16s[i + 1u], dst_ks[i + 1u], rho_pows, coded_bytes, cache_stride);

        const uint8_t z1 = z8s[i];
        if (z1 == 0u) {
            size_t off = 0u;
            for (; off + 8u <= coded_bytes; off += 8u) {
                store_u64(m0 + off, load_u64(m0 + off) ^ load_u64(sa + off) ^ load_u64(sb + off));
            }
            for (; off < coded_bytes; ++off) m0[off] ^= static_cast<uint8_t>(sa[off] ^ sb[off]);
        } else {
            const uint8_t z2 = gf8_mul_fast(z1, z1);
            const uint8_t z3 = gf8_mul_fast(z2, z1);
            const uint8_t* const tz1 = kGf8Mul.row[z1];
            const uint8_t* const tz2 = kGf8Mul.row[z2];
            const uint8_t* const tz3 = kGf8Mul.row[z3];
            for (size_t off = 0u; off < coded_bytes; ++off) {
                const uint8_t d = static_cast<uint8_t>(sa[off] ^ sb[off]);
                m0[off] ^= d;
                m1[off] ^= tz1[d];
                m2[off] ^= tz2[d];
                m3[off] ^= tz3[d];
            }
        }
    }
    for (uint32_t i = pair_end; i < total_cnt; ++i) {
        const uint8_t* const src = srcs[i];
        add_folded5_scaled_scalar(cache_base + static_cast<size_t>(dst_as[i]) * 5u * cache_stride,
                                  src, c16s[i], dst_ks[i], rho_pows, coded_bytes, cache_stride);
        scalar_xor_range(m0, src, coded_bytes);
        const uint8_t z1 = z8s[i];
        if (z1 != 0u) {
            const uint8_t z2 = gf8_mul_fast(z1, z1);
            const uint8_t z3 = gf8_mul_fast(z2, z1);
            scalar_mul_gf8_range(m1, src, z1, coded_bytes, true);
            scalar_mul_gf8_range(m2, src, z2, coded_bytes, true);
            scalar_mul_gf8_range(m3, src, z3, coded_bytes, true);
        }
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

void stream_mul_add_gf32_1src_scalar(uint8_t* const* dsts, uint32_t cnt,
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

// Self-reciprocal polynomial constant-sharing & loop-inverted register-resident parity leaves:
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>
void stream_uep_sr4_gf8_scalar(uint8_t* sr_cache, size_t slot_stride,
                               const uint8_t* const* srcs, uint32_t cnt,
                               size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    uint8_t* const p0 = sr_cache + 0u * slot_stride;
    uint8_t* const p1 = sr_cache + 1u * slot_stride;
    uint8_t* const p2 = sr_cache + 2u * slot_stride;
    uint8_t* const p3 = sr_cache + 3u * slot_stride;
    if (cnt == 0u) {
        std::memset(p0, 0, coded_bytes);
        std::memset(p1, 0, coded_bytes);
        std::memset(p2, 0, coded_bytes);
        std::memset(p3, 0, coded_bytes);
        return;
    }
    const uint8_t* const t38 = kGf8Mul.row[0x38u];
    const uint8_t* const tCF = kGf8Mul.row[0xCFu];
    size_t off = 0u;
    for (; off + 2u <= coded_bytes; off += 2u) {
        uint8_t r0a = 0u, r1a = 0u, r2a = 0u, r3a = 0u;
        uint8_t r0b = 0u, r1b = 0u, r2b = 0u, r3b = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t* const sp = srcs[t] + off;
            const uint8_t fa = static_cast<uint8_t>(r3a ^ sp[0]);
            const uint8_t fb = static_cast<uint8_t>(r3b ^ sp[1]);
            const uint8_t aa = t38[fa], ba = tCF[fa];
            const uint8_t ab = t38[fb], bb = tCF[fb];
            r3a = static_cast<uint8_t>(r2a ^ aa);
            r2a = static_cast<uint8_t>(r1a ^ ba);
            r1a = static_cast<uint8_t>(r0a ^ aa);
            r0a = fa;
            r3b = static_cast<uint8_t>(r2b ^ ab);
            r2b = static_cast<uint8_t>(r1b ^ bb);
            r1b = static_cast<uint8_t>(r0b ^ ab);
            r0b = fb;
        }
        p0[off] = r0a; p0[off + 1u] = r0b;
        p1[off] = r1a; p1[off + 1u] = r1b;
        p2[off] = r2a; p2[off + 1u] = r2b;
        p3[off] = r3a; p3[off + 1u] = r3b;
    }
    for (; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r3 ^ srcs[t][off]);
            const uint8_t a = t38[f];
            const uint8_t b = tCF[f];
            r3 = static_cast<uint8_t>(r2 ^ a);
            r2 = static_cast<uint8_t>(r1 ^ b);
            r1 = static_cast<uint8_t>(r0 ^ a);
            r0 = f;
        }
        p0[off] = r0;
        p1[off] = r1;
        p2[off] = r2;
        p3[off] = r3;
    }
}

void stream_uep_sr6_gf8_scalar(uint8_t* sr_cache, size_t slot_stride,
                               const uint8_t* const* srcs, uint32_t cnt,
                               size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    uint8_t* const p0 = sr_cache + 0u * slot_stride;
    uint8_t* const p1 = sr_cache + 1u * slot_stride;
    uint8_t* const p2 = sr_cache + 2u * slot_stride;
    uint8_t* const p3 = sr_cache + 3u * slot_stride;
    uint8_t* const p4 = sr_cache + 4u * slot_stride;
    uint8_t* const p5 = sr_cache + 5u * slot_stride;
    if (cnt == 0u) {
        std::memset(p0, 0, coded_bytes);
        std::memset(p1, 0, coded_bytes);
        std::memset(p2, 0, coded_bytes);
        std::memset(p3, 0, coded_bytes);
        std::memset(p4, 0, coded_bytes);
        std::memset(p5, 0, coded_bytes);
        return;
    }
    const uint8_t* const t25 = kGf8Mul.row[0x25u];
    const uint8_t* const t6C = kGf8Mul.row[0x6Cu];
    const uint8_t* const t8E = kGf8Mul.row[0x8Eu];
    for (size_t off = 0u; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, r4 = 0u, r5 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r5 ^ srcs[t][off]);
            const uint8_t a = t25[f];
            const uint8_t b = t6C[f];
            const uint8_t c = t8E[f];
            r5 = static_cast<uint8_t>(r4 ^ a);
            r4 = static_cast<uint8_t>(r3 ^ b);
            r3 = static_cast<uint8_t>(r2 ^ c);
            r2 = static_cast<uint8_t>(r1 ^ b);
            r1 = static_cast<uint8_t>(r0 ^ a);
            r0 = f;
        }
        p0[off] = r0;
        p1[off] = r1;
        p2[off] = r2;
        p3[off] = r3;
        p4[off] = r4;
        p5[off] = r5;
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

}  // namespace serval::v2::stream
