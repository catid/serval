// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2+GFNI v2_stream compute leaves:
//   - 64-byte planar GF(2^32) (T32) & GF(2^64) (T64) dot-products & 1-pkt scales
//   - Fused R4 / M2-DEC GF(2^8), GF(2^16), and GF(2^32) streaming packet kernels
// Strictly AVX2 + GFNI only (0 AVX-512/VAES/COMDAT/.init_array).

#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
#if defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__AVX512F__)
# error "AVX2+GFNI stream TU forbids PCLMUL/VPCLMULQDQ and AVX-512"
#endif

namespace {

static constexpr uint64_t kPascalIso11B11D = UINT64_C(0xFFAACC88F0A0C080);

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

struct Gf8CeTables {
    uint8_t exp[512]{};
    uint8_t log[256]{};
};

consteval Gf8CeTables make_gf8_ce_tables() noexcept {
    Gf8CeTables t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp[i] = cur;
        t.exp[i + 255u] = cur;
        t.log[cur] = static_cast<uint8_t>(i);
        cur = gf8_mul_ce(cur, 0x02u);
    }
    t.exp[510] = t.exp[0];
    t.exp[511] = t.exp[1];
    return t;
}

static constexpr Gf8CeTables kGf8Ce = make_gf8_ce_tables();

consteval uint8_t gf8_iso_ce(uint8_t x) noexcept {
    uint8_t out = 0u;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const uint8_t row = static_cast<uint8_t>((kPascalIso11B11D >> (8 * (7 - out_bit))) & 0xFFu);
        uint8_t v = static_cast<uint8_t>(row & x);
        v = static_cast<uint8_t>(v ^ (v >> 4u));
        v = static_cast<uint8_t>(v ^ (v >> 2u));
        out = static_cast<uint8_t>(out | static_cast<uint8_t>(((v ^ (v >> 1u)) & 1u) << out_bit));
    }
    return out;
}

consteval uint64_t gf8_mul_mat_ce(uint8_t c) noexcept {
    uint8_t cols[8]{};
    for (int k = 0; k < 8; ++k) {
        cols[k] = gf8_mul_ce(c, static_cast<uint8_t>(1u << k));
    }
    uint64_t mat = 0u;
    for (int r = 0; r < 8; ++r) {
        uint8_t row = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((cols[i] >> r) & 1u) != 0u) row = static_cast<uint8_t>(row | (1u << i));
        }
        mat |= static_cast<uint64_t>(row) << (8 * (7 - r));
    }
    return mat;
}

struct Gf8GfniTables {
    uint64_t mul_mat[256]{};
    uint8_t iso[256]{};
};

consteval Gf8GfniTables make_gf8_gfni_tables_ce() noexcept {
    Gf8GfniTables t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        t.mul_mat[c] = gf8_mul_mat_ce(static_cast<uint8_t>(c));
        t.iso[c] = gf8_iso_ce(static_cast<uint8_t>(c));
    }
    return t;
}

static constexpr Gf8GfniTables kGf8Gfni = make_gf8_gfni_tables_ce();

static SERVAL_FORCE_INLINE __m128i bcast_mat128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kGf8Gfni.mul_mat[c]));
}

static SERVAL_FORCE_INLINE __m256i bcast_mat256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kGf8Gfni.mul_mat[c]));
}

static SERVAL_FORCE_INLINE __m128i gfmul128(__m128i a, __m128i m) noexcept {
    return _mm_gf2p8affine_epi64_epi8(a, m, 0);
}

static SERVAL_FORCE_INLINE __m256i gfmul256(__m256i a, __m256i m) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(a, m, 0);
}

static SERVAL_FORCE_INLINE __m128i iso128(__m128i v) noexcept {
    return _mm_gf2p8affine_epi64_epi8(v, _mm_set1_epi64x(static_cast<long long>(kPascalIso11B11D)), 0);
}

static SERVAL_FORCE_INLINE __m256i iso256(__m256i v) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(v, _mm256_set1_epi64x(static_cast<long long>(kPascalIso11B11D)), 0);
}

consteval uint8_t gf8_mul_fast_ce(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kGf8Ce.exp[static_cast<uint32_t>(kGf8Ce.log[a]) + static_cast<uint32_t>(kGf8Ce.log[b])];
}

consteval uint8_t gf8_inv_ce(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    return kGf8Ce.exp[255u - static_cast<uint32_t>(kGf8Ce.log[a])];
}

consteval uint16_t gf16_mul_ce(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = gf8_mul_fast_ce(a0, b0);
    const uint8_t p1 = gf8_mul_fast_ce(0x20u, gf8_mul_fast_ce(a1, b1));
    const uint8_t p2 = gf8_mul_fast_ce(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p1) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(p0 ^ p2) << 8u));
}

consteval uint16_t gf16_inv_ce(uint16_t a) noexcept {
    if (a == 0u) return 0u;
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t norm = static_cast<uint8_t>(
        gf8_mul_fast_ce(a0, static_cast<uint8_t>(a0 ^ a1)) ^
        gf8_mul_fast_ce(0x20u, gf8_mul_fast_ce(a1, a1)));
    const uint8_t inv_n = gf8_inv_ce(norm);
    const uint8_t lo = gf8_mul_fast_ce(static_cast<uint8_t>(a0 ^ a1), inv_n);
    const uint8_t hi = gf8_mul_fast_ce(a1, inv_n);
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



struct AlphaMulTable {
    uint8_t a20[256]{};
    uint8_t a6c[256]{};
};

consteval AlphaMulTable make_alpha_table_ce() noexcept {
    AlphaMulTable t{};
    const uint8_t alpha2 = gf8_mul_ce(0x20u, 0x20u);
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.a20[x] = gf8_mul_ce(0x20u, static_cast<uint8_t>(x));
        t.a6c[x] = gf8_mul_ce(alpha2, static_cast<uint8_t>(x));
    }
    return t;
}

static constexpr AlphaMulTable kAlpha = make_alpha_table_ce();

struct alignas(16) Tw32Entry {
    uint8_t k[16]{};
};


struct TinyTwiddleTables {
    Tw32Entry tw32[128]{};
};

consteval Tw32Entry make_tw32_iso_ce(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = gf16_mul_ce(0x2000u, w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);
    const uint8_t a0 = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(w0 >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(bw1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(bw1 >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(ws & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(ws >> 8u);
    Tw32Entry e{};
    e.k[0] = gf8_iso_ce(a0);
    e.k[1] = gf8_iso_ce(gf8_mul_ce(0x20u, a1));
    e.k[2] = gf8_iso_ce(static_cast<uint8_t>(a0 ^ a1));
    e.k[3] = gf8_iso_ce(b0);
    e.k[4] = gf8_iso_ce(gf8_mul_ce(0x20u, b1));
    e.k[5] = gf8_iso_ce(static_cast<uint8_t>(b0 ^ b1));
    e.k[6] = gf8_iso_ce(c0);
    e.k[7] = gf8_iso_ce(gf8_mul_ce(0x20u, c1));
    e.k[8] = gf8_iso_ce(static_cast<uint8_t>(c0 ^ c1));
    return e;
}


consteval TinyTwiddleTables make_tiny_twiddles_ce() noexcept {
    TinyTwiddleTables tbl{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        const uint32_t c32 = gf32_inv_ce(0x80000000u ^ z);
        tbl.tw32[z] = make_tw32_iso_ce(c32);

    }
    return tbl;
}

static constexpr TinyTwiddleTables kTinyTw = make_tiny_twiddles_ce();

static_assert(gf8_mul_ce(0x20u, 0x20u) == 0x74u);
static_assert(gf32_mul_ce(0x80000000u ^ 42u, gf32_inv_ce(0x80000000u ^ 42u)) == 1u);

struct Gf8PowTbl {
    uint8_t p2[256];
    uint8_t p3[256];
    uint8_t p4[256];
    uint8_t p5[256];
};

static consteval Gf8PowTbl make_gf8_pow_ce() noexcept {
    Gf8PowTbl t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        const uint8_t z1 = static_cast<uint8_t>(x);
        const uint8_t z2 = gf8_mul_ce(z1, z1);
        const uint8_t z3 = gf8_mul_ce(z2, z1);
        const uint8_t z4 = gf8_mul_ce(z3, z1);
        const uint8_t z5 = gf8_mul_ce(z4, z1);
        t.p2[x] = z2;
        t.p3[x] = z3;
        t.p4[x] = z4;
        t.p5[x] = z5;
    }
    return t;
}

static constexpr Gf8PowTbl kGf8Pow = make_gf8_pow_ce();

static inline uint8_t avx2_gfni_gf8_mul_scalar(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return kGf8Ce.exp[static_cast<uint32_t>(kGf8Ce.log[a]) + static_cast<uint32_t>(kGf8Ce.log[b])];
}

static inline uint8_t avx2_gfni_gf8_mul_rt(uint8_t a, uint8_t b) noexcept {
    const __m128i va = _mm_cvtsi32_si128(static_cast<int>(a));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(gfmul128(va, bcast_mat128(b))));
}

static inline uint16_t avx2_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}


static inline Tw32Entry avx2_gfni_make_tw32(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = avx2_gfni_gf16_mul_beta(w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);

    const uint8_t a0 = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(w0 >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(bw1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(bw1 >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(ws & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(ws >> 8u);

    Tw32Entry e{};
    e.k[0] = a0;
    e.k[1] = kAlpha.a20[a1];
    e.k[2] = static_cast<uint8_t>(a0 ^ a1);
    e.k[3] = b0;
    e.k[4] = kAlpha.a20[b1];
    e.k[5] = static_cast<uint8_t>(b0 ^ b1);
    e.k[6] = c0;
    e.k[7] = kAlpha.a20[c1];
    e.k[8] = static_cast<uint8_t>(c0 ^ c1);
    return e;
}

static inline __m128i avx2_gfni_make_tw32_vec128(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = avx2_gfni_gf16_mul_beta(w1);
    const uint16_t ws = static_cast<uint16_t>(w0 ^ w1);

    const uint8_t a0 = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(w0 >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(bw1 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(bw1 >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(ws & 0xFFu);
    const uint8_t c1 = static_cast<uint8_t>(ws >> 8u);

    uint64_t lo64 =
        static_cast<uint64_t>(kGf8Gfni.iso[a0]) |
        (static_cast<uint64_t>(kGf8Gfni.iso[kAlpha.a20[a1]]) << 8u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[static_cast<uint8_t>(a0 ^ a1)]) << 16u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[b0]) << 24u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[kAlpha.a20[b1]]) << 32u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[static_cast<uint8_t>(b0 ^ b1)]) << 40u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[c0]) << 48u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[kAlpha.a20[c1]]) << 56u);
    uint64_t hi64 = static_cast<uint64_t>(kGf8Gfni.iso[static_cast<uint8_t>(c0 ^ c1)]);
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(lo64), "+r"(hi64));
#endif
    return _mm_set_epi64x(static_cast<long long>(hi64), static_cast<long long>(lo64));
}


static inline __m128i avx2_gfni_hxor_2x128(__m256i y) noexcept {
    return _mm_xor_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
}

static inline void avx2_gfni_gf32_mul_8b(const __m128i v0, const __m128i v1,
                                         const __m128i v2, const __m128i v3,
                                         uint32_t w,
                                         __m128i& y0, __m128i& y1,
                                         __m128i& y2, __m128i& y3) noexcept {
    const Tw32Entry tw = avx2_gfni_make_tw32(w);
    const __m128i m0 = gfmul128(v0, bcast_mat128(tw.k[0]));
    const __m128i p0 = _mm_xor_si128(m0, gfmul128(v1, bcast_mat128(tw.k[1])));
    const __m128i p1 = _mm_xor_si128(m0, gfmul128(_mm_xor_si128(v0, v1), bcast_mat128(tw.k[2])));

    const __m128i m1 = gfmul128(v2, bcast_mat128(tw.k[3]));
    const __m128i q0 = _mm_xor_si128(m1, gfmul128(v3, bcast_mat128(tw.k[4])));
    const __m128i q1 = _mm_xor_si128(m1, gfmul128(_mm_xor_si128(v2, v3), bcast_mat128(tw.k[5])));

    const __m128i u0 = _mm_xor_si128(v0, v2);
    const __m128i u1 = _mm_xor_si128(v1, v3);
    const __m128i m2 = gfmul128(u0, bcast_mat128(tw.k[6]));
    const __m128i r0 = _mm_xor_si128(m2, gfmul128(u1, bcast_mat128(tw.k[7])));
    const __m128i r1 = _mm_xor_si128(m2, gfmul128(_mm_xor_si128(u0, u1), bcast_mat128(tw.k[8])));

    y0 = _mm_xor_si128(p0, q0);
    y1 = _mm_xor_si128(p1, q1);
    y2 = _mm_xor_si128(p0, r0);
    y3 = _mm_xor_si128(p1, r1);
}

alignas(32) static constexpr uint8_t kGf32ShufIdx256[9][32] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
    {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2, 2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2},
    {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3},
    {4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4},
    {5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5},
    {6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6, 6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6},
    {7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7},
    {8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8},
};

static inline void avx2_gfni_gf32_mac_2lanes_shuf(__m256i& p0, __m256i& p1,
                                                  __m256i& q0, __m256i& q1,
                                                  __m256i& r0, __m256i& r1,
                                                  __m256i v0, __m256i v1, __m256i v2, __m256i v3,
                                                  __m256i T) noexcept {
    const uint8_t (*shuf_p)[32] = kGf32ShufIdx256;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(shuf_p));
#endif
    auto shuf_t = [&](uint32_t k) noexcept -> __m256i {
        return _mm256_shuffle_epi8(T, _mm256_load_si256(reinterpret_cast<const __m256i*>(shuf_p[k])));
    };
    {
        const __m256i m = _mm256_gf2p8mul_epi8(v0, shuf_t(0u));
        p0 = _mm256_xor_si256(p0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v1, shuf_t(1u))));
        p1 = _mm256_xor_si256(p1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), shuf_t(2u))));
    }
    {
        const __m256i m = _mm256_gf2p8mul_epi8(v2, shuf_t(3u));
        q0 = _mm256_xor_si256(q0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v3, shuf_t(4u))));
        q1 = _mm256_xor_si256(q1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), shuf_t(5u))));
    }
    {
        const __m256i u0 = _mm256_xor_si256(v0, v2);
        const __m256i u1 = _mm256_xor_si256(v1, v3);
        const __m256i m = _mm256_gf2p8mul_epi8(u0, shuf_t(6u));
        r0 = _mm256_xor_si256(r0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(u1, shuf_t(7u))));
        r1 = _mm256_xor_si256(r1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), shuf_t(8u))));
    }
}

static inline void avx2_gfni_finish_gf32_64b(uint8_t* dst,
                                             __m256i p0, __m256i p1,
                                             __m256i q0, __m256i q1,
                                             __m256i r0, __m256i r1,
                                             bool accumulate) noexcept {
    const __m128i y0 = iso128(avx2_gfni_hxor_2x128(_mm256_xor_si256(p0, q0)));
    const __m128i y1 = iso128(avx2_gfni_hxor_2x128(_mm256_xor_si256(p1, q1)));
    const __m128i y2 = iso128(avx2_gfni_hxor_2x128(_mm256_xor_si256(p0, r0)));
    const __m128i y3 = iso128(avx2_gfni_hxor_2x128(_mm256_xor_si256(p1, r1)));
    if (accumulate) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0u)), y0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 16u)), y2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 32u)), y1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 48u)), y3));
    } else {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u), y0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u), y2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u), y1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u), y3);
    }
}

struct alignas(32) ShiftedInvTablesAvx2 {
    uint64_t k32_0_lo[4]{};
    uint64_t k32_0_hi[4]{};
    uint64_t k32_1_hi[4]{};
    uint64_t k64_0_lo[4]{};
    uint64_t k64_0_hi[4]{};
    uint64_t k64_1_lo[4]{};
    uint64_t k64_1_hi[4]{};
    uint64_t k64_2_lo[4]{};
    uint8_t m_k8_3lane[32]{};
};

consteval ShiftedInvTablesAvx2 make_shifted_inv_tables_avx2_ce() noexcept {
    ShiftedInvTablesAvx2 t{};
    const uint8_t k0 = 0x80u;
    const uint8_t k1 = gf8_mul_ce(k0, 0x20u);
    const uint8_t k2 = gf8_mul_ce(k1, 0x20u);
    const uint8_t k3 = gf8_mul_ce(k2, 0x20u);
    const uint8_t k23 = static_cast<uint8_t>(k2 ^ k3);
    const uint8_t k34 = static_cast<uint8_t>(k3 ^ gf8_mul_ce(k3, 0x20u));
    const uint64_t m0 = gf8_mul_mat_ce(k0);
    const uint64_t m1 = gf8_mul_mat_ce(k1);
    const uint64_t m2 = gf8_mul_mat_ce(k2);
    const uint64_t m3 = gf8_mul_mat_ce(k3);
    const uint64_t m23 = gf8_mul_mat_ce(k23);
    const uint64_t m34 = gf8_mul_mat_ce(k34);
    t.k32_0_lo[0] = m2; t.k32_0_lo[1] = m2; t.k32_0_lo[2] = m1; t.k32_0_lo[3] = m1;
    t.k32_0_hi[0] = m1; t.k32_0_hi[1] = m1; t.k32_0_hi[2] = m0; t.k32_0_hi[3] = m0;
    t.k32_1_hi[0] = m2; t.k32_1_hi[1] = m2; t.k32_1_hi[2] = 0u; t.k32_1_hi[3] = 0u;
    t.k64_0_lo[0] = m3;  t.k64_0_lo[1] = m2;  t.k64_0_lo[2] = m23; t.k64_0_lo[3] = m1;
    t.k64_0_hi[0] = m2;  t.k64_0_hi[1] = m1;  t.k64_0_hi[2] = m1;  t.k64_0_hi[3] = m0;
    t.k64_1_lo[0] = m34; t.k64_1_lo[1] = m3;  t.k64_1_lo[2] = m2;  t.k64_1_lo[3] = m23;
    t.k64_1_hi[0] = 0u;  t.k64_1_hi[1] = 0u;  t.k64_1_hi[2] = m2;  t.k64_1_hi[3] = 0u;
    t.k64_2_lo[0] = 0u;  t.k64_2_lo[1] = m34; t.k64_2_lo[2] = 0u;  t.k64_2_lo[3] = m2;
    constexpr uint8_t mk8[4] = {0x00u, 0x01u, 0x02u, 0x80u};
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            t.m_k8_3lane[lane * 8u + b] = mk8[lane];
        }
    }
    return t;
}

static constexpr ShiftedInvTablesAvx2 kShiftedInvAvx2 = make_shifted_inv_tables_avx2_ce();


// Zero-spill 3-lane YMM GF(2^64) 1-packet MAC into 4 YMM accumulators (y0..y3):
// T holds [twA[0..7], twB[0..7], twS[0..7], {twA[8], twB[8], twS[8], 0..}] (32B Tw64Entry).




// 4-packet YMM GF(2^64) helpers with 4-YMM pure-SIMD 4x4 twiddle transpose (0 GPR vpinsrq!).






static SERVAL_NOINLINE void avx2_gfni_scale_gf32_general(uint8_t* dst,
                                                         const uint8_t* src,
                                                         uint32_t c32,
                                                         bool accumulate) noexcept {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0u));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16u));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32u));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48u));

    __m128i y0, y1, y2, y3;
    avx2_gfni_gf32_mul_8b(v0, v1, v2, v3, c32, y0, y1, y2, y3);
    if (accumulate) {
        y0 = _mm_xor_si128(y0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0u)));
        y2 = _mm_xor_si128(y2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 16u)));
        y1 = _mm_xor_si128(y1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 32u)));
        y3 = _mm_xor_si128(y3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 48u)));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u), y0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u), y2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u), y1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u), y3);
}


}  // namespace

namespace serval::v2::stream {

// ============================================================================
// 1. T32 & T64 AVX2+GFNI Leaves
// ============================================================================

void tiny_scale_gf32_64b_avx2_gfni(uint8_t* dst,
                                   const uint8_t* src,
                                   uint32_t c32,
                                   bool accumulate) noexcept {
    if (c32 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c32 == 1u) {
        if (accumulate) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32u))));
        } else if (dst != src) {
            std::memcpy(dst, src, 64u);
        }
        return;
    }
    // Exact factored shifted-Cauchy inverse fastpath: c32 == 0x80000000 ^ z (5 YMM vgf2p8affineqb!).
    if ((c32 & ~0xFFu) == 0x80000000u) {
        const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32u));
        const __m256i vz = bcast_mat256(static_cast<uint8_t>(c32 & 0xFFu));
        const __m256i e3_2 = _mm256_permute2x128_si256(hi, hi, 0x11);
        const __m256i s23_13 = _mm256_xor_si256(_mm256_permute2x128_si256(lo, hi, 0x21), e3_2);
        const __m256i t = _mm256_xor_si256(lo, hi);
        const __m256i sall_2 = _mm256_xor_si256(t, _mm256_permute2x128_si256(t, t, 0x01));
        const __m256i W0_hi = _mm256_permute2x128_si256(t, sall_2, 0x21);

        __m256i out_lo = _mm256_xor_si256(
            gfmul256(lo, vz),
            gfmul256(s23_13, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k32_0_lo))));
        __m256i out_hi = _mm256_xor_si256(
            _mm256_xor_si256(
                gfmul256(hi, vz),
                gfmul256(W0_hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k32_0_hi)))),
            gfmul256(e3_2, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k32_1_hi))));
        if (accumulate) {
            out_lo = _mm256_xor_si256(out_lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)));
            out_hi = _mm256_xor_si256(out_hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), out_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), out_hi);
        return;
    }
    avx2_gfni_scale_gf32_general(dst, src, c32, accumulate);
}


void tiny_dot_gf32_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint32_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        tiny_scale_gf32_64b_avx2_gfni(dst, srcs[0], coeffs[0], accumulate);
        return;
    }

    __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
    __m256i q0 = _mm256_setzero_si256(), q1 = _mm256_setzero_si256();
    __m256i r0 = _mm256_setzero_si256(), r1 = _mm256_setzero_si256();

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 2u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m128i e0 = avx2_gfni_make_tw32_vec128(coeffs[i]);
        const __m128i e1 = (rem > 1u) ? avx2_gfni_make_tw32_vec128(coeffs[i + 1u]) : _mm_setzero_si128();
        const __m256i T = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);

        const __m256i a_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i])));
        const __m256i a_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + 32u)));
        __m256i b_lo = _mm256_setzero_si256(), b_hi = _mm256_setzero_si256();
        if (rem > 1u) {
            b_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u])));
            b_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u] + 32u)));
        }

        const __m256i v0 = _mm256_permute2x128_si256(a_lo, b_lo, 0x20);
        const __m256i v2 = _mm256_permute2x128_si256(a_lo, b_lo, 0x31);
        const __m256i v1 = _mm256_permute2x128_si256(a_hi, b_hi, 0x20);
        const __m256i v3 = _mm256_permute2x128_si256(a_hi, b_hi, 0x31);

        avx2_gfni_gf32_mac_2lanes_shuf(p0, p1, q0, q1, r0, r1, v0, v1, v2, v3, T);
    }

    avx2_gfni_finish_gf32_64b(dst, p0, p1, q0, q1, r0, r1, accumulate);
}

void tiny_dot_gf32_64b_indexed_avx2_gfni(uint8_t* dst,
                                         const uint8_t* const* srcs,
                                         const uint8_t* z_idx,
                                         uint32_t cnt,
                                         bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }

    __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
    __m256i q0 = _mm256_setzero_si256(), q1 = _mm256_setzero_si256();
    __m256i r0 = _mm256_setzero_si256(), r1 = _mm256_setzero_si256();

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 2u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m256i a_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i])));
        const __m256i a_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + 32u)));
        __m256i b_lo = _mm256_setzero_si256(), b_hi = _mm256_setzero_si256();
        if (rem > 1u) {
            b_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u])));
            b_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u] + 32u)));
        }

        const __m256i v0 = _mm256_permute2x128_si256(a_lo, b_lo, 0x20);
        const __m256i v2 = _mm256_permute2x128_si256(a_lo, b_lo, 0x31);
        const __m256i v1 = _mm256_permute2x128_si256(a_hi, b_hi, 0x20);
        const __m256i v3 = _mm256_permute2x128_si256(a_hi, b_hi, 0x31);

        const __m128i e0 = _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i] & 127u].k));
        const __m128i e1 = (rem > 1u) ? _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i + 1u] & 127u].k))
                                      : _mm_setzero_si128();
        const __m256i T = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);

        avx2_gfni_gf32_mac_2lanes_shuf(p0, p1, q0, q1, r0, r1, v0, v1, v2, v3, T);
    }

    avx2_gfni_finish_gf32_64b(dst, p0, p1, q0, q1, r0, r1, accumulate);
}



// ============================================================================
// 2. Fused Streaming GF(2^16) Dot-Product (AVX2+GFNI, 64B register tiles!)
// ============================================================================

#if defined(__GNUC__) && !defined(__clang__)
#define SERVAL_GCC_KEEP_YMM(v) SERVAL_ASM_KEEP("+x"(v))
#else
#define SERVAL_GCC_KEEP_YMM(v) ((void)0)
#endif

alignas(64) static constexpr uint8_t kTailMask64[64] = {
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
    0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,
};

static inline __m256i tail_mask256(size_t rem) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kTailMask64 + rem));
}

static inline void tail_xor_store256(uint8_t* p, __m256i delta, __m256i mask) noexcept {
    const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p),
                        _mm256_xor_si256(cur, _mm256_and_si256(delta, mask)));
}

static inline void tail_blend_store256(uint8_t* p, __m256i val, __m256i mask) noexcept {
    const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i out = _mm256_or_si256(_mm256_and_si256(val, mask),
                                        _mm256_andnot_si256(mask, cur));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), out);
}

static inline void avx2_gfni_mul_gf16_range(
    uint8_t* d0, uint8_t* d1,
    const uint8_t* s0, const uint8_t* s1,
    uint16_t c, size_t len, bool accumulate) noexcept {
    if (c == 0u) {
        if (!accumulate) {
            std::memset(d0, 0, len);
            std::memset(d1, 0, len);
        }
        return;
    }
    if (c == 1u) {
        if (!accumulate) {
            if (d0 != s0) std::memcpy(d0, s0, len);
            if (d1 != s1) std::memcpy(d1, s1, len);
        } else {
            size_t off = 0u;
            for (; off + 32u <= len; off += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + off))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off))));
            }
            if (off < len) {
                if (len >= 32u) {
                    const __m256i tm = tail_mask256(len & 31u);
                    const size_t toff = len - 32u;
                    tail_xor_store256(d0 + toff, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + toff)), tm);
                    tail_xor_store256(d1 + toff, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + toff)), tm);
                } else {
                    for (; off < len; ++off) {
                        d0[off] ^= s0[off];
                        d1[off] ^= s1[off];
                    }
                }
            }
        }
        return;
    }
    const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
    const uint8_t b1a = kAlpha.a20[b1];
    const uint8_t bs = static_cast<uint8_t>(b0 ^ b1);
    const __m256i vc0 = bcast_mat256(b0);
    const __m256i vc1a = bcast_mat256(b1a);
    const __m256i vcs = bcast_mat256(bs);
    size_t off = 0u;
    if (!accumulate) {
        for (; off + 32u <= len; off += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + off));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off));
            const __m256i m = gfmul256(v0, vc0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off), _mm256_xor_si256(m, gfmul256(v1, vc1a)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off), _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
        }
        if (off < len) {
            if (len >= 32u) {
                const __m256i tm = tail_mask256(len & 31u);
                const size_t toff = len - 32u;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + toff));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + toff));
                const __m256i m = gfmul256(v0, vc0);
                tail_blend_store256(d0 + toff, _mm256_xor_si256(m, gfmul256(v1, vc1a)), tm);
                tail_blend_store256(d1 + toff, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)), tm);
            } else {
                for (; off < len; ++off) {
                    const uint8_t v0 = s0[off], v1 = s1[off];
                    const uint8_t m = avx2_gfni_gf8_mul_rt(v0, b0);
                    d0[off] = static_cast<uint8_t>(m ^ avx2_gfni_gf8_mul_rt(v1, b1a));
                    d1[off] = static_cast<uint8_t>(m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), bs));
                }
            }
        }
    } else {
        for (; off + 32u <= len; off += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + off));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off));
            const __m256i m = gfmul256(v0, vc0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + off)),
                                 _mm256_xor_si256(m, gfmul256(v1, vc1a))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + off)),
                                 _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs))));
        }
        if (off < len) {
            if (len >= 32u) {
                const __m256i tm = tail_mask256(len & 31u);
                const size_t toff = len - 32u;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + toff));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + toff));
                const __m256i m = gfmul256(v0, vc0);
                tail_xor_store256(d0 + toff, _mm256_xor_si256(m, gfmul256(v1, vc1a)), tm);
                tail_xor_store256(d1 + toff, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)), tm);
            } else {
                for (; off < len; ++off) {
                    const uint8_t v0 = s0[off], v1 = s1[off];
                    const uint8_t m = avx2_gfni_gf8_mul_rt(v0, b0);
                    d0[off] = static_cast<uint8_t>(d0[off] ^ m ^ avx2_gfni_gf8_mul_rt(v1, b1a));
                    d1[off] = static_cast<uint8_t>(d1[off] ^ m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), bs));
                }
            }
        }
    }
}

void stream_dot_gf16_1dst_avx2_gfni(uint8_t* dst,
                                    const uint8_t* const* srcs,
                                    const uint16_t* coeffs,
                                    uint32_t cnt,
                                    size_t coded_bytes,
                                    bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;

    if (cnt == 1u) {
        avx2_gfni_mul_gf16_range(dst, dst_hi, srcs[0], srcs[0] + half, coeffs[0], half, accumulate);
        return;
    }

    uint16_t dst_c = 0u;
    bool has_dst_alias = false;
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
                avx2_gfni_mul_gf16_range(dst, dst_hi, dst, dst_hi, dst_c, half, false);
            }
            accumulate = true;
        }
    }

    // Chunk active non-alias sources in blocks of 64, keeping 64B (128B lo+hi) of dst in 4 YMM registers!
    bool acc_cur = accumulate;
    for (uint32_t base = 0u; base < cnt; base += 64u) {
        const uint32_t lim = (cnt - base > 64u) ? (base + 64u) : cnt;
        const uint8_t* act_s[64];
        uint8_t act_b0[64];
        uint8_t act_b1a[64];
        uint8_t act_bs[64];
        uint8_t act_one[64];
        uint16_t first_c = 0u;
        uint32_t n_act = 0u;

        for (uint32_t i = base; i < lim; ++i) {
            if (has_dst_alias && srcs[i] == dst) continue;
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            if (n_act == 0u) first_c = c;
            act_s[n_act] = srcs[i];
            act_one[n_act] = static_cast<uint8_t>(c == 1u);
            const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
            act_b0[n_act] = b0;
            act_b1a[n_act] = kAlpha.a20[b1];
            act_bs[n_act] = static_cast<uint8_t>(b0 ^ b1);
            ++n_act;
        }
        if (n_act == 0u) continue;
        if (n_act == 1u) {
            avx2_gfni_mul_gf16_range(dst, dst_hi, act_s[0], act_s[0] + half, first_c, half, acc_cur);
            acc_cur = true;
            continue;
        }

        size_t off = 0u;
        for (; off + 64u <= half; off += 64u) {
            __m256i a0_0 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : _mm256_setzero_si256();
            __m256i a1_0 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)) : _mm256_setzero_si256();
            __m256i a0_1 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : _mm256_setzero_si256();
            __m256i a1_1 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off + 32u)) : _mm256_setzero_si256();

#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t i = 0u; i < n_act; ++i) {
                const uint8_t* const s0 = act_s[i] + off;
                const uint8_t* const s1 = s0 + half;
                if (act_one[i]) {
                    a0_0 = _mm256_xor_si256(a0_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)));
                    a1_0 = _mm256_xor_si256(a1_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1)));
                    a0_1 = _mm256_xor_si256(a0_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u)));
                    a1_1 = _mm256_xor_si256(a1_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32u)));
                } else {
                    const __m256i vc0 = bcast_mat256(act_b0[i]);
                    const __m256i vc1a = bcast_mat256(act_b1a[i]);
                    const __m256i vcs = bcast_mat256(act_bs[i]);
                    {
                        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
                        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1));
                        const __m256i m = gfmul256(v0, vc0);
                        a0_0 = _mm256_xor_si256(a0_0, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                        a1_0 = _mm256_xor_si256(a1_0, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
                    }
                    {
                        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
                        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32u));
                        const __m256i m = gfmul256(v0, vc0);
                        a0_1 = _mm256_xor_si256(a0_1, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                        a1_1 = _mm256_xor_si256(a1_1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
                    }
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0_0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), a1_0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a0_1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off + 32u), a1_1);
        }

        for (; off + 32u <= half; off += 32u) {
            __m256i a0 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : _mm256_setzero_si256();
            __m256i a1 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)) : _mm256_setzero_si256();
            for (uint32_t i = 0u; i < n_act; ++i) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_s[i] + off));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_s[i] + half + off));
                if (act_one[i]) {
                    a0 = _mm256_xor_si256(a0, v0);
                    a1 = _mm256_xor_si256(a1, v1);
                } else {
                    const __m256i m = gfmul256(v0, bcast_mat256(act_b0[i]));
                    a0 = _mm256_xor_si256(a0, _mm256_xor_si256(m, gfmul256(v1, bcast_mat256(act_b1a[i]))));
                    a1 = _mm256_xor_si256(a1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_mat256(act_bs[i]))));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), a1);
        }

        if (off < half) {
            if (half >= 32u) {
                const __m256i tm = tail_mask256(half & 31u);
                const size_t toff = half - 32u;
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_s[i] + toff));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act_s[i] + half + toff));
                    if (act_one[i]) {
                        a0 = _mm256_xor_si256(a0, v0);
                        a1 = _mm256_xor_si256(a1, v1);
                    } else {
                        const __m256i m = gfmul256(v0, bcast_mat256(act_b0[i]));
                        a0 = _mm256_xor_si256(a0, _mm256_xor_si256(m, gfmul256(v1, bcast_mat256(act_b1a[i]))));
                        a1 = _mm256_xor_si256(a1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_mat256(act_bs[i]))));
                    }
                }
                if (acc_cur) {
                    tail_xor_store256(dst + toff, a0, tm);
                    tail_xor_store256(dst_hi + toff, a1, tm);
                } else {
                    tail_blend_store256(dst + toff, a0, tm);
                    tail_blend_store256(dst_hi + toff, a1, tm);
                }
            } else {
                for (; off < half; ++off) {
                    uint8_t a0 = acc_cur ? dst[off] : 0u;
                    uint8_t a1 = acc_cur ? dst_hi[off] : 0u;
                    for (uint32_t i = 0u; i < n_act; ++i) {
                        const uint8_t v0 = act_s[i][off];
                        const uint8_t v1 = act_s[i][half + off];
                        if (act_one[i]) {
                            a0 ^= v0;
                            a1 ^= v1;
                        } else {
                            const uint8_t m = avx2_gfni_gf8_mul_rt(v0, act_b0[i]);
                            a0 = static_cast<uint8_t>(a0 ^ m ^ avx2_gfni_gf8_mul_rt(v1, act_b1a[i]));
                            a1 = static_cast<uint8_t>(a1 ^ m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), act_bs[i]));
                        }
                    }
                    dst[off] = a0;
                    dst_hi[off] = a1;
                }
            }
        }
        acc_cur = true;
    }

    if (!acc_cur) {
        std::memset(dst, 0, coded_bytes);
    }
}

// ============================================================================
// 3. Fused 1-Pass M2-DEC Cache Evaluator (AVX2+GFNI, 0 spills, 100% SIMD tail!)
// ============================================================================

static SERVAL_NOINLINE void stream_m2_eval_cache_tail_scalar(
    uint8_t* dst,
    uint8_t* dst_hi,
    const uint8_t* cache_base,
    uint32_t A,
    uint32_t d_lim,
    size_t stride_bin,
    size_t bin_step_a,
    const uint8_t* c8_vec,
    const uint16_t* w16_vec,
    size_t off_start,
    size_t half) noexcept {
    for (size_t off = off_start; off < half; ++off) {
        uint8_t a0 = 0u, a1 = 0u;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * bin_step_a;
            uint8_t f0 = base_a[off];
            uint8_t f1 = base_a[half + off];
            for (uint32_t k = 1u; k < d_lim; ++k) {
                f0 = static_cast<uint8_t>(f0 ^ avx2_gfni_gf8_mul_scalar(base_a[static_cast<size_t>(k) * stride_bin + off], c8_vec[k]));
                f1 = static_cast<uint8_t>(f1 ^ avx2_gfni_gf8_mul_scalar(base_a[static_cast<size_t>(k) * stride_bin + half + off], c8_vec[k]));
            }
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const uint8_t m = avx2_gfni_gf8_mul_scalar(f0, b0);
            a0 = static_cast<uint8_t>(a0 ^ m ^ avx2_gfni_gf8_mul_scalar(f1, kAlpha.a20[b1]));
            a1 = static_cast<uint8_t>(a1 ^ m ^ avx2_gfni_gf8_mul_scalar(static_cast<uint8_t>(f0 ^ f1), static_cast<uint8_t>(b0 ^ b1)));
        }
        dst[off] = a0;
        dst_hi[off] = a1;
    }
}

static SERVAL_NOINLINE void stream_m2_eval_cache_generic_avx2_gfni(
    uint8_t* dst,
    const uint8_t* cache_base,
    uint32_t A,
    uint32_t d,
    const uint8_t* c8_vec,
    const uint16_t* w16_vec,
    size_t coded_bytes,
    size_t cache_stride) noexcept {
    if (d == 1u) {
        const uint8_t* srcs[64];
        for (uint32_t a0 = 0u; a0 < A; a0 += 64u) {
            const uint32_t n = (A - a0 > 64u) ? 64u : (A - a0);
            for (uint32_t i = 0u; i < n; ++i) {
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(i));
#endif
                srcs[i] = cache_base + static_cast<size_t>(a0 + i) * cache_stride;
            }
            stream_dot_gf16_1dst_avx2_gfni(dst, srcs, w16_vec + a0, n, coded_bytes, a0 > 0u);
        }
        return;
    }
    const size_t half = coded_bytes >> 1u;
    const size_t simd_end = half & ~size_t{31u};
    const size_t rem = half & 31u;
    const size_t stride_A = static_cast<size_t>(A) * cache_stride;
    uint8_t* const dst_hi = dst + half;
    const uint32_t d_lim = (d < 8u) ? d : 8u;
    if (half >= 32u) {
        const size_t toff = half - 32u;
        bool dst_init = false;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a) * cache_stride;
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const __m256i vw0 = bcast_mat256(b0);
            const __m256i vw1a = bcast_mat256(kAlpha.a20[b1]);
            const __m256i vws = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));
            for (size_t off = 0u; off < simd_end; off += 32u) {
                const uint8_t* const lo = p0 + off;
                const uint8_t* const hi = lo + half;
                __m256i f0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
                __m256i f1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi));
                for (uint32_t k = 1u; k < d_lim; ++k) {
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(k));
#endif
                    uint8_t ckv = c8_vec[k];
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(ckv));
#endif
                    const __m256i ck = bcast_mat256(ckv);
                    const size_t koff = static_cast<size_t>(k) * stride_A;
                    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + koff)), ck));
                    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + koff)), ck));
                }
                const __m256i m = gfmul256(f0, vw0);
                const __m256i r0 = _mm256_xor_si256(m, gfmul256(f1, vw1a));
                const __m256i r1 = _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws));
                if (!dst_init) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), r0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), r1);
                } else {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), r0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)), r1));
                }
            }
            if (rem != 0u) {
                const __m256i tm = tail_mask256(rem);
                const uint8_t* const lo = p0 + toff;
                const uint8_t* const hi = lo + half;
                __m256i f0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
                __m256i f1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi));
                for (uint32_t k = 1u; k < d_lim; ++k) {
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(k));
#endif
                    uint8_t ckv = c8_vec[k];
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+r"(ckv));
#endif
                    const __m256i ck = bcast_mat256(ckv);
                    const size_t koff = static_cast<size_t>(k) * stride_A;
                    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + koff)), ck));
                    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + koff)), ck));
                }
                const __m256i m = gfmul256(f0, vw0);
                const __m256i r0 = _mm256_xor_si256(m, gfmul256(f1, vw1a));
                const __m256i r1 = _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws));
                if (!dst_init) {
                    tail_blend_store256(dst + toff, r0, tm);
                    tail_blend_store256(dst_hi + toff, r1, tm);
                } else {
                    tail_xor_store256(dst + toff, r0, tm);
                    tail_xor_store256(dst_hi + toff, r1, tm);
                }
            }
            dst_init = true;
        }
        if (!dst_init) {
            std::memset(dst, 0, coded_bytes);
        }
        return;
    }
    stream_m2_eval_cache_tail_scalar(dst, dst_hi, cache_base, A, d_lim, stride_A, cache_stride,
                                     c8_vec, w16_vec, 0u, half);
}

static inline void eval_cache_fold_scale_step_d3(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* p0, size_t half, size_t s1, size_t s2,
    bool all_one, __m256i c8_1, __m256i c8_2, __m256i vw0, __m256i vw1a, __m256i vws,
    size_t off, bool dst_init, bool masked, __m256i tm) noexcept {
    const uint8_t* const lo = p0 + off;
    const uint8_t* const hi = lo + half;
    __m256i f0, f1;
    if (all_one) {
        f0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo)),
             _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s1)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s2))));
        f1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi)),
             _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s1)),
                              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s2))));
    } else {
        f0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo)),
             _mm256_xor_si256(gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s1)), c8_1),
                              gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s2)), c8_2)));
        f1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi)),
             _mm256_xor_si256(gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s1)), c8_1),
                              gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s2)), c8_2)));
    }
    const __m256i m = gfmul256(f0, vw0);
    const __m256i r0 = _mm256_xor_si256(m, gfmul256(f1, vw1a));
    const __m256i r1 = _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws));
    if (!masked) {
        if (!dst_init) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), r1);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), r0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)), r1));
        }
    } else {
        if (!dst_init) {
            tail_blend_store256(dst + off, r0, tm);
            tail_blend_store256(dst_hi + off, r1, tm);
        } else {
            tail_xor_store256(dst + off, r0, tm);
            tail_xor_store256(dst_hi + off, r1, tm);
        }
    }
}

void stream_m2_eval_cache_avx2_gfni(uint8_t* dst,
                                    const uint8_t* cache_base,
                                    uint32_t A,
                                    uint32_t d,
                                    const uint8_t* c8_vec,
                                    const uint16_t* w16_vec,
                                    size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u) return;
    if (d == 0u || A == 0u) {
        std::memset(dst, 0, coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    if (d != 3u || half < 32u) {
        stream_m2_eval_cache_generic_avx2_gfni(dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes, cache_stride);
        return;
    }

    const size_t simd_end = half & ~size_t{31u};
    const size_t rem = half & 31u;
    const size_t toff = half - 32u;
    uint8_t* const dst_hi = dst + half;
    const size_t s1 = static_cast<size_t>(A) * cache_stride;
    const size_t s2 = s1 * 2u;
    const bool all_one = (c8_vec[1] == 1u && c8_vec[2] == 1u);
    const __m256i c8_1 = bcast_mat256(c8_vec[1]);
    const __m256i c8_2 = bcast_mat256(c8_vec[2]);

    bool dst_init = false;
    for (uint32_t a = 0u; a < A; ++a) {
        const uint16_t w = w16_vec[a];
        if (w == 0u) continue;
        const uint8_t* const p0 = cache_base + static_cast<size_t>(a) * cache_stride;
        const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
        const __m256i vw0 = bcast_mat256(b0);
        const __m256i vw1a = bcast_mat256(kAlpha.a20[b1]);
        const __m256i vws = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));

        for (size_t off = 0u; off < simd_end; off += 32u) {
            eval_cache_fold_scale_step_d3(dst, dst_hi, p0, half, s1, s2, all_one,
                                          c8_1, c8_2, vw0, vw1a, vws, off, dst_init, false, _mm256_setzero_si256());
        }
        if (rem != 0u) {
            eval_cache_fold_scale_step_d3(dst, dst_hi, p0, half, s1, s2, all_one,
                                          c8_1, c8_2, vw0, vw1a, vws, toff, dst_init, true, tail_mask256(rem));
        }
        dst_init = true;
    }
    if (!dst_init) {
        std::memset(dst, 0, coded_bytes);
    }
}

static inline void eval_cm_d5_step_one(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* p0, size_t half,
    size_t s1, size_t s2, size_t s3, size_t s4,
    __m256i vw0, __m256i vw1a, __m256i vws,
    size_t off, bool dst_init, bool masked, size_t rem) noexcept {
    const uint8_t* const lo = p0 + off;
    const uint8_t* const hi = lo + half;
    __m256i f0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
    f0 = _mm256_xor_si256(f0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s1)));
    f0 = _mm256_xor_si256(f0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s2)));
    f0 = _mm256_xor_si256(f0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s3)));
    f0 = _mm256_xor_si256(f0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s4)));
    SERVAL_GCC_KEEP_YMM(f0);
    __m256i f1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi));
    f1 = _mm256_xor_si256(f1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s1)));
    f1 = _mm256_xor_si256(f1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s2)));
    f1 = _mm256_xor_si256(f1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s3)));
    f1 = _mm256_xor_si256(f1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s4)));
    const __m256i m = gfmul256(f0, vw0);
    const __m256i r0 = _mm256_xor_si256(m, gfmul256(f1, vw1a));
    const __m256i r1 = _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws));
    if (!masked) {
        if (!dst_init) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), r1);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), r0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)), r1));
        }
    } else {
        const __m256i tm = tail_mask256(rem);
        if (!dst_init) {
            tail_blend_store256(dst + off, r0, tm);
            tail_blend_store256(dst_hi + off, r1, tm);
        } else {
            tail_xor_store256(dst + off, r0, tm);
            tail_xor_store256(dst_hi + off, r1, tm);
        }
    }
}

static inline __m256i bcast_mat256_streamed(uint8_t c) noexcept {
    uint8_t cv = c;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(cv));
#endif
    return bcast_mat256(cv);
}

static inline void eval_cm_d5_step_mul_hoisted(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* p0, size_t half,
    size_t s1, size_t s2, size_t s3, size_t s4,
    __m256i c8_1, __m256i c8_2, __m256i c8_3, __m256i c8_4,
    __m256i vw0, __m256i vw1a, __m256i vws,
    size_t off, bool dst_init) noexcept {
    const uint8_t* const lo = p0 + off;
    const uint8_t* const hi = lo + half;
    __m256i f0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s1)), c8_1));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s2)), c8_2));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s3)), c8_3));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s4)), c8_4));
    __m256i f1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s1)), c8_1));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s2)), c8_2));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s3)), c8_3));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s4)), c8_4));
    const __m256i m = gfmul256(f0, vw0);
    const __m256i r0 = _mm256_xor_si256(m, gfmul256(f1, vw1a));
    const __m256i r1 = _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws));
    if (!dst_init) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), r1);
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), r0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)), r1));
    }
}

static inline void eval_cm_d5_step_mul(
    uint8_t* dst, uint8_t* dst_hi, const uint8_t* p0, size_t half,
    size_t s1, size_t s2, size_t s3, size_t s4,
    __m256i c8_1, __m256i c8_2, __m256i c8_3, __m256i c8_4,
    uint8_t b0, uint8_t b1a, uint8_t bs,
    size_t off, bool dst_init, bool masked, size_t rem) noexcept {
    const uint8_t* const lo = p0 + off;
    const uint8_t* const hi = lo + half;
    __m256i f0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s1)), c8_1));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s2)), c8_2));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s3)), c8_3));
    f0 = _mm256_xor_si256(f0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s4)), c8_4));
    SERVAL_GCC_KEEP_YMM(f0);
    __m256i f1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s1)), c8_1));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s2)), c8_2));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s3)), c8_3));
    f1 = _mm256_xor_si256(f1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s4)), c8_4));
    SERVAL_GCC_KEEP_YMM(f1);
    const __m256i m = gfmul256(f0, bcast_mat256_streamed(b0));
    const __m256i r0 = _mm256_xor_si256(m, gfmul256(f1, bcast_mat256_streamed(b1a)));
    const __m256i r1 = _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), bcast_mat256_streamed(bs)));
    if (!masked) {
        if (!dst_init) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), r1);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), r0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)), r1));
        }
    } else {
        const __m256i tm = tail_mask256(rem);
        if (!dst_init) {
            tail_blend_store256(dst + off, r0, tm);
            tail_blend_store256(dst_hi + off, r1, tm);
        } else {
            tail_xor_store256(dst + off, r0, tm);
            tail_xor_store256(dst_hi + off, r1, tm);
        }
    }
}

void stream_m2_eval_cache_cm_d5_avx2_gfni(uint8_t* dst,
                                          const uint8_t* cache_base,
                                          uint32_t A,
                                          const uint8_t* c8_vec,
                                          const uint16_t* w16_vec,
                                          size_t coded_bytes, size_t cache_stride) noexcept {
    if (coded_bytes == 0u) return;
    if (A == 0u) {
        std::memset(dst, 0, coded_bytes);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;
    if (half < 32u) {
        stream_m2_eval_cache_tail_scalar(dst, dst_hi, cache_base, A, 5u, cache_stride, 5u * cache_stride,
                                         c8_vec, w16_vec, 0u, half);
        return;
    }

    const size_t simd_end = half & ~size_t{31u};
    const size_t rem = half & 31u;
    const size_t toff = half - 32u;
    const size_t s1 = cache_stride;
    const size_t s2 = cache_stride * 2u;
    const size_t s3 = cache_stride * 3u;
    const size_t s4 = cache_stride * 4u;
    const bool all_one = (c8_vec[1] == 1u && c8_vec[2] == 1u && c8_vec[3] == 1u && c8_vec[4] == 1u);

    bool dst_init = false;
    if (all_one) {
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a * 5u) * cache_stride;
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const __m256i vw0 = bcast_mat256(b0);
            const __m256i vw1a = bcast_mat256(kAlpha.a20[b1]);
            const __m256i vws = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));
            for (size_t off = 0u; off < simd_end; off += 32u) {
                eval_cm_d5_step_one(dst, dst_hi, p0, half, s1, s2, s3, s4, vw0, vw1a, vws, off, dst_init, false, 0u);
            }
            if (rem != 0u) {
                eval_cm_d5_step_one(dst, dst_hi, p0, half, s1, s2, s3, s4, vw0, vw1a, vws, toff, dst_init, true, rem);
            }
            dst_init = true;
        }
    } else {
        const __m256i c8_1 = bcast_mat256(c8_vec[1]);
        const __m256i c8_2 = bcast_mat256(c8_vec[2]);
        const __m256i c8_3 = bcast_mat256(c8_vec[3]);
        const __m256i c8_4 = bcast_mat256(c8_vec[4]);
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p0 = cache_base + static_cast<size_t>(a * 5u) * cache_stride;
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const uint8_t b1a = kAlpha.a20[b1];
            const uint8_t bs = static_cast<uint8_t>(b0 ^ b1);
            const __m256i vw0 = bcast_mat256(b0);
            const __m256i vw1a = bcast_mat256(b1a);
            const __m256i vws = bcast_mat256(bs);
            for (size_t off = 0u; off < simd_end; off += 32u) {
                eval_cm_d5_step_mul_hoisted(dst, dst_hi, p0, half, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4,
                                            vw0, vw1a, vws, off, dst_init);
            }
            if (rem != 0u) {
                eval_cm_d5_step_mul(dst, dst_hi, p0, half, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4,
                                    b0, b1a, bs, toff, dst_init, true, rem);
            }
            dst_init = true;
        }
    }
    if (!dst_init) {
        std::memset(dst, 0, coded_bytes);
    }
}

// ============================================================================
// 4. Batched Per-Dst GF(2^16) Scale/Mul-Add (AVX2+GFNI)
// ============================================================================

void stream_batch_mul_add_gf16_avx2_gfni(uint8_t* const* dsts,
                                         const uint8_t* const* srcs,
                                         const uint16_t* c16s,
                                         uint64_t init_mask,
                                         uint32_t cnt,
                                         size_t coded_bytes) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;

    for (uint32_t i = 0u; i < cnt; ++i) {
        if (i + 1u < cnt) {
            _mm_prefetch(reinterpret_cast<const char*>(srcs[i + 1u]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(dsts[i + 1u]), _MM_HINT_T0);
        }
        uint8_t* const d0 = dsts[i];
        const uint8_t* const s0 = srcs[i];
        const bool is_init = (i < 64u) && (((init_mask >> i) & 1ULL) != 0u);
        avx2_gfni_mul_gf16_range(d0, d0 + half, s0, s0 + half, c16s[i], half, !is_init);
    }
}

// ============================================================================
// 5. Fused R4 Folded-Bank d-Dst GF(2^8) Update (AVX2+GFNI)
// ============================================================================

void stream_r4_add_d_gf8_avx2_gfni(uint8_t* bank_base,
                                   const uint8_t* src,
                                   const uint8_t* c8s,
                                   uint32_t init_mask,
                                   uint32_t d,
                                   size_t coded_bytes) noexcept {
    if (d == 0u || coded_bytes == 0u) return;
    const uint32_t d_lim = (d < 8u) ? d : 8u;

    if (d_lim == 5u) {
        uint8_t* const b0 = bank_base;
        uint8_t* const b1 = bank_base + coded_bytes;
        uint8_t* const b2 = bank_base + 2u * coded_bytes;
        uint8_t* const b3 = bank_base + 3u * coded_bytes;
        uint8_t* const b4 = bank_base + 4u * coded_bytes;
        const bool c0_one = (c8s[0] == 1u);
        const __m256i m1 = bcast_mat256(c8s[1]);
        const __m256i m2 = bcast_mat256(c8s[2]);
        const __m256i m3 = bcast_mat256(c8s[3]);
        const __m256i m4 = bcast_mat256(c8s[4]);
        size_t off = 0u;
        if (c0_one && init_mask == 0u) {
            for (; off + 32u <= coded_bytes; off += 32u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off)), v));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off)), gfmul256(v, m1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off)), gfmul256(v, m2)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b3 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + off)), gfmul256(v, m3)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b4 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b4 + off)), gfmul256(v, m4)));
            }
            if (off < coded_bytes && coded_bytes >= 32u) {
                const __m256i tm = tail_mask256(coded_bytes & 31u);
                const size_t toff = coded_bytes - 32u;
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
                tail_xor_store256(b0 + toff, v, tm);
                tail_xor_store256(b1 + toff, gfmul256(v, m1), tm);
                tail_xor_store256(b2 + toff, gfmul256(v, m2), tm);
                tail_xor_store256(b3 + toff, gfmul256(v, m3), tm);
                tail_xor_store256(b4 + toff, gfmul256(v, m4), tm);
                return;
            }
        } else {
            const __m256i m0 = bcast_mat256(c8s[0]);
            for (; off + 32u <= coded_bytes; off += 32u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                const __m256i p0 = c0_one ? v : gfmul256(v, m0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off),
                    (init_mask & 1u) ? p0 : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off)), p0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off),
                    (init_mask & 2u) ? gfmul256(v, m1) : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off)), gfmul256(v, m1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off),
                    (init_mask & 4u) ? gfmul256(v, m2) : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off)), gfmul256(v, m2)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b3 + off),
                    (init_mask & 8u) ? gfmul256(v, m3) : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + off)), gfmul256(v, m3)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b4 + off),
                    (init_mask & 16u) ? gfmul256(v, m4) : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b4 + off)), gfmul256(v, m4)));
            }
            if (off < coded_bytes && coded_bytes >= 32u) {
                const __m256i tm = tail_mask256(coded_bytes & 31u);
                const size_t toff = coded_bytes - 32u;
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
                const __m256i p0 = c0_one ? v : gfmul256(v, m0);
                if (init_mask & 1u) tail_blend_store256(b0 + toff, p0, tm); else tail_xor_store256(b0 + toff, p0, tm);
                if (init_mask & 2u) tail_blend_store256(b1 + toff, gfmul256(v, m1), tm); else tail_xor_store256(b1 + toff, gfmul256(v, m1), tm);
                if (init_mask & 4u) tail_blend_store256(b2 + toff, gfmul256(v, m2), tm); else tail_xor_store256(b2 + toff, gfmul256(v, m2), tm);
                if (init_mask & 8u) tail_blend_store256(b3 + toff, gfmul256(v, m3), tm); else tail_xor_store256(b3 + toff, gfmul256(v, m3), tm);
                if (init_mask & 16u) tail_blend_store256(b4 + toff, gfmul256(v, m4), tm); else tail_xor_store256(b4 + toff, gfmul256(v, m4), tm);
                return;
            }
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t v = src[off];
            for (uint32_t h = 0u; h < 5u; ++h) {
                uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes + off;
                const uint8_t p = avx2_gfni_gf8_mul_rt(v, c8s[h]);
                *bh = ((init_mask >> h) & 1u) ? p : static_cast<uint8_t>(*bh ^ p);
            }
        }
        return;
    }

    if (d_lim == 3u) {
        uint8_t* const b0 = bank_base;
        uint8_t* const b1 = bank_base + coded_bytes;
        uint8_t* const b2 = bank_base + 2u * coded_bytes;
        const bool c0_one = (c8s[0] == 1u);
        const __m256i m1 = bcast_mat256(c8s[1]);
        const __m256i m2 = bcast_mat256(c8s[2]);
        size_t off = 0u;
        if (c0_one && init_mask == 0u) {
            for (; off + 32u <= coded_bytes; off += 32u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off)), v));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off)), gfmul256(v, m1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off)), gfmul256(v, m2)));
            }
            if (off < coded_bytes && coded_bytes >= 32u) {
                const __m256i tm = tail_mask256(coded_bytes & 31u);
                const size_t toff = coded_bytes - 32u;
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
                tail_xor_store256(b0 + toff, v, tm);
                tail_xor_store256(b1 + toff, gfmul256(v, m1), tm);
                tail_xor_store256(b2 + toff, gfmul256(v, m2), tm);
                return;
            }
        } else {
            const __m256i m0 = bcast_mat256(c8s[0]);
            for (; off + 32u <= coded_bytes; off += 32u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                const __m256i p0 = c0_one ? v : gfmul256(v, m0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off),
                    (init_mask & 1u) ? p0 : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off)), p0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off),
                    (init_mask & 2u) ? gfmul256(v, m1) : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off)), gfmul256(v, m1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off),
                    (init_mask & 4u) ? gfmul256(v, m2) : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off)), gfmul256(v, m2)));
            }
            if (off < coded_bytes && coded_bytes >= 32u) {
                const __m256i tm = tail_mask256(coded_bytes & 31u);
                const size_t toff = coded_bytes - 32u;
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
                const __m256i p0 = c0_one ? v : gfmul256(v, m0);
                if (init_mask & 1u) tail_blend_store256(b0 + toff, p0, tm); else tail_xor_store256(b0 + toff, p0, tm);
                if (init_mask & 2u) tail_blend_store256(b1 + toff, gfmul256(v, m1), tm); else tail_xor_store256(b1 + toff, gfmul256(v, m1), tm);
                if (init_mask & 4u) tail_blend_store256(b2 + toff, gfmul256(v, m2), tm); else tail_xor_store256(b2 + toff, gfmul256(v, m2), tm);
                return;
            }
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t v = src[off];
            for (uint32_t h = 0u; h < 3u; ++h) {
                uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes + off;
                const uint8_t p = avx2_gfni_gf8_mul_rt(v, c8s[h]);
                *bh = ((init_mask >> h) & 1u) ? p : static_cast<uint8_t>(*bh ^ p);
            }
        }
        return;
    }

    for (uint32_t h = 0u; h < d_lim; ++h) {
        uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes;
        const bool is_init = ((init_mask >> h) & 1u) != 0u;
        const uint8_t c = c8s[h];
        if (c == 0u) {
            if (is_init) std::memset(bh, 0, coded_bytes);
            continue;
        }
        size_t off = 0u;
        if (c == 1u) {
            if (is_init) {
                if (bh != src) std::memcpy(bh, src, coded_bytes);
            } else {
                for (; off + 32u <= coded_bytes; off += 32u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(bh + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bh + off)),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off))));
                }
                for (; off < coded_bytes; ++off) bh[off] ^= src[off];
            }
            continue;
        }
        const __m256i mc = bcast_mat256(c);
        if (is_init) {
            for (; off + 32u <= coded_bytes; off += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bh + off),
                    gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)), mc));
            }
            for (; off < coded_bytes; ++off) bh[off] = avx2_gfni_gf8_mul_rt(src[off], c);
        } else {
            for (; off + 32u <= coded_bytes; off += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bh + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bh + off)),
                                     gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)), mc)));
            }
            for (; off < coded_bytes; ++off) bh[off] ^= avx2_gfni_gf8_mul_rt(src[off], c);
        }
    }
}

// ============================================================================
// 6. Fused In-Place R4 Class Fold (AVX2+GFNI)
// ============================================================================

static SERVAL_NOINLINE void stream_r4_fold_class_gf8_generic_avx2_gfni(
    uint8_t* class_base,
    uint32_t d,
    const uint8_t* rho_pows,
    size_t coded_bytes,
    size_t cache_stride) noexcept {
    // Non-production fallback for synthetic d not in {3, 5}: scalar loop (0 YMMs, 0 stack spills).
    if (d > 8u) d = 8u;
    for (size_t off = 0u; off < coded_bytes; ++off) {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(off));
#endif
        uint8_t x[8];
        for (uint32_t k = 0u; k < d; ++k) {
            x[k] = class_base[static_cast<size_t>(k) * cache_stride + off];
        }
        for (uint32_t h = 0u; h < d; ++h) {
            uint8_t fh = x[0];
            uint32_t hk = h;
            for (uint32_t k = 1u; k < d; ++k) {
                fh = static_cast<uint8_t>(fh ^ ((hk == 0u) ? x[k] : avx2_gfni_gf8_mul_scalar(x[k], rho_pows[hk])));
                hk += h;
                if (hk >= d) hk -= d;
            }
            class_base[static_cast<size_t>(h) * cache_stride + off] = fh;
        }
    }
}

void stream_r4_fold_class_gf8_avx2_gfni(uint8_t* class_base,
                                        uint32_t d,
                                        const uint8_t* rho_pows,
                                        size_t coded_bytes, size_t cache_stride) noexcept {
    if (d <= 1u || coded_bytes == 0u) return;
    if (d > 8u) d = 8u;

    if (d == 5u && ((rho_pows[1] ^ rho_pows[2] ^ rho_pows[3] ^ rho_pows[4]) == 1u)) {
        uint8_t* const b0 = class_base + 0u * cache_stride;
        uint8_t* const b1 = class_base + 1u * cache_stride;
        uint8_t* const b2 = class_base + 2u * cache_stride;
        uint8_t* const b3 = class_base + 3u * cache_stride;
        uint8_t* const b4 = class_base + 4u * cache_stride;
        const uint8_t kA = static_cast<uint8_t>(rho_pows[1] ^ rho_pows[4]);
        const uint8_t kB = rho_pows[2];
        const uint8_t kC = static_cast<uint8_t>(rho_pows[1] ^ rho_pows[2]);
        const uint8_t kD = static_cast<uint8_t>(rho_pows[4] ^ rho_pows[2]);
        const __m256i mA = bcast_mat256(kA);
        const __m256i mB = bcast_mat256(kB);
        const __m256i mC = bcast_mat256(kC);
        const __m256i mD = bcast_mat256(kD);

        size_t off = 0u;
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
            const __m256i x4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b4 + off));
            const __m256i u1 = _mm256_xor_si256(x1, x4);
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + off));
            const __m256i u2 = _mm256_xor_si256(x2, x3);
            const __m256i w = _mm256_xor_si256(u1, u2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off), _mm256_xor_si256(x0, w));
            const __m256i p0 = gfmul256(w, mA);
            const __m256i t1 = _mm256_xor_si256(
                _mm256_xor_si256(x0, gfmul256(w, mB)),
                gfmul256(_mm256_xor_si256(x3, x4), mA));
            const __m256i f1 = _mm256_xor_si256(_mm256_xor_si256(t1, x3), gfmul256(u1, mC));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off), f1);
            const __m256i f2 = _mm256_xor_si256(_mm256_xor_si256(t1, x4), gfmul256(u2, mD));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off), f2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b3 + off), _mm256_xor_si256(_mm256_xor_si256(f2, p0), u1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b4 + off), _mm256_xor_si256(_mm256_xor_si256(f1, p0), u2));
        }
        if (off < coded_bytes) {
            if (coded_bytes >= 32u) {
                const __m256i tm = tail_mask256(coded_bytes & 31u);
                const size_t toff = coded_bytes - 32u;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + toff));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + toff));
                const __m256i x4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b4 + toff));
                const __m256i u1 = _mm256_xor_si256(x1, x4);
                const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + toff));
                const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + toff));
                const __m256i u2 = _mm256_xor_si256(x2, x3);
                const __m256i w = _mm256_xor_si256(u1, u2);
                tail_blend_store256(b0 + toff, _mm256_xor_si256(x0, w), tm);
                const __m256i p0 = gfmul256(w, mA);
                const __m256i t1 = _mm256_xor_si256(
                    _mm256_xor_si256(x0, gfmul256(w, mB)),
                    gfmul256(_mm256_xor_si256(x3, x4), mA));
                const __m256i f1 = _mm256_xor_si256(_mm256_xor_si256(t1, x3), gfmul256(u1, mC));
                const __m256i f2 = _mm256_xor_si256(_mm256_xor_si256(t1, x4), gfmul256(u2, mD));
                tail_blend_store256(b1 + toff, f1, tm);
                tail_blend_store256(b2 + toff, f2, tm);
                tail_blend_store256(b3 + toff, _mm256_xor_si256(_mm256_xor_si256(f2, p0), u1), tm);
                tail_blend_store256(b4 + toff, _mm256_xor_si256(_mm256_xor_si256(f1, p0), u2), tm);
            } else {
                for (; off < coded_bytes; ++off) {
                    const uint8_t x0 = b0[off], x1 = b1[off], x2 = b2[off], x3 = b3[off], x4 = b4[off];
                    const uint8_t u1 = static_cast<uint8_t>(x1 ^ x4);
                    const uint8_t u2 = static_cast<uint8_t>(x2 ^ x3);
                    const uint8_t w = static_cast<uint8_t>(u1 ^ u2);
                    const uint8_t p0 = avx2_gfni_gf8_mul_rt(w, kA);
                    const uint8_t t1 = static_cast<uint8_t>(
                        x0 ^ avx2_gfni_gf8_mul_rt(w, kB) ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(x3 ^ x4), kA));
                    const uint8_t f1 = static_cast<uint8_t>(t1 ^ x3 ^ avx2_gfni_gf8_mul_rt(u1, kC));
                    const uint8_t f2 = static_cast<uint8_t>(t1 ^ x4 ^ avx2_gfni_gf8_mul_rt(u2, kD));
                    b0[off] = static_cast<uint8_t>(x0 ^ w);
                    b1[off] = f1;
                    b2[off] = f2;
                    b3[off] = static_cast<uint8_t>(f2 ^ p0 ^ u1);
                    b4[off] = static_cast<uint8_t>(f1 ^ p0 ^ u2);
                }
            }
        }
        return;
    }

    if (d == 3u && ((rho_pows[1] ^ rho_pows[2]) == 1u)) {
        uint8_t* const b0 = class_base + 0u * cache_stride;
        uint8_t* const b1 = class_base + 1u * cache_stride;
        uint8_t* const b2 = class_base + 2u * cache_stride;
        const __m256i r1 = bcast_mat256(rho_pows[1]);
        size_t off = 0u;
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off));
            const __m256i u = _mm256_xor_si256(x1, x2);
            const __m256i f1 = _mm256_xor_si256(_mm256_xor_si256(x0, x2), gfmul256(u, r1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off), _mm256_xor_si256(x0, u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off), f1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off), _mm256_xor_si256(f1, u));
        }
        if (off < coded_bytes) {
            if (coded_bytes >= 32u) {
                const __m256i tm = tail_mask256(coded_bytes & 31u);
                const size_t toff = coded_bytes - 32u;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + toff));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + toff));
                const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + toff));
                const __m256i u = _mm256_xor_si256(x1, x2);
                const __m256i f1 = _mm256_xor_si256(_mm256_xor_si256(x0, x2), gfmul256(u, r1));
                tail_blend_store256(b0 + toff, _mm256_xor_si256(x0, u), tm);
                tail_blend_store256(b1 + toff, f1, tm);
                tail_blend_store256(b2 + toff, _mm256_xor_si256(f1, u), tm);
            } else {
                for (; off < coded_bytes; ++off) {
                    const uint8_t x0 = b0[off], x1 = b1[off], x2 = b2[off];
                    const uint8_t u = static_cast<uint8_t>(x1 ^ x2);
                    const uint8_t f1 = static_cast<uint8_t>(x0 ^ x2 ^ avx2_gfni_gf8_mul_rt(u, rho_pows[1]));
                    b0[off] = static_cast<uint8_t>(x0 ^ u);
                    b1[off] = f1;
                    b2[off] = static_cast<uint8_t>(f1 ^ u);
                }
            }
        }
        return;
    }

    stream_r4_fold_class_gf8_generic_avx2_gfni(class_base, d, rho_pows, coded_bytes, cache_stride);
}

// ============================================================================
// 7. Fused Steady-State R4 add_source (AVX2+GFNI, 3 clean linear 0-spill passes!)
// ============================================================================

template <bool AccumEv>
static inline void stream_r4_add_src_fused_avx2_gfni_impl(
    uint8_t* raw_p,
    uint8_t* mom_base,
    uint8_t* old_delay,
    uint8_t* new_delay,
    const uint8_t* data,
    uint8_t z_s,
    uint16_t ev_c16,
    uint16_t in_c16,
    size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const m0 = mom_base + 0u * coded_bytes;
    uint8_t* const m1 = mom_base + 1u * coded_bytes;
    uint8_t* const m2 = mom_base + 2u * coded_bytes;
    uint8_t* const m3 = mom_base + 3u * coded_bytes;

    avx2_gfni_mul_gf16_range(new_delay, new_delay + half, data, data + half, in_c16, half, false);
    avx2_gfni_mul_gf16_range(old_delay, old_delay + half, raw_p, raw_p + half, ev_c16, half, AccumEv);

    const uint8_t z1 = z_s;
    if (z1 == 0u) {
        size_t off = 0u;
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + off));
            const __m256i o = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + off));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw_p + off), n);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)),
                                 _mm256_xor_si256(n, o)));
        }
        if (off < coded_bytes && coded_bytes >= 32u) {
            const __m256i tm = tail_mask256(coded_bytes & 31u);
            const size_t toff = coded_bytes - 32u;
            const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + toff));
            const __m256i o = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + toff));
            tail_blend_store256(raw_p + toff, n, tm);
            tail_xor_store256(m0 + toff, _mm256_xor_si256(n, o), tm);
            return;
        }
        for (; off < coded_bytes; ++off) {
            const uint8_t n = data[off], o = raw_p[off];
            raw_p[off] = n;
            m0[off] ^= static_cast<uint8_t>(n ^ o);
        }
        return;
    }

    const uint8_t z2 = kGf8Pow.p2[z1];
    const uint8_t z3 = kGf8Pow.p3[z1];
    const __m256i vz1 = bcast_mat256(z1);
    const __m256i vz2 = bcast_mat256(z2);
    const __m256i vz3 = bcast_mat256(z3);
    size_t off = 0u;
    for (; off + 32u <= coded_bytes; off += 32u) {
        const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + off));
        const __m256i o = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw_p + off), n);
        const __m256i d = _mm256_xor_si256(n, o);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), d));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off)), gfmul256(d, vz1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off)), gfmul256(d, vz2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off)), gfmul256(d, vz3)));
    }
    if (off < coded_bytes && coded_bytes >= 32u) {
        const __m256i tm = tail_mask256(coded_bytes & 31u);
        const size_t toff = coded_bytes - 32u;
        const __m256i n = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + toff));
        const __m256i o = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + toff));
        const __m256i d = _mm256_xor_si256(n, o);
        tail_blend_store256(raw_p + toff, n, tm);
        tail_xor_store256(m0 + toff, d, tm);
        tail_xor_store256(m1 + toff, gfmul256(d, vz1), tm);
        tail_xor_store256(m2 + toff, gfmul256(d, vz2), tm);
        tail_xor_store256(m3 + toff, gfmul256(d, vz3), tm);
        return;
    }
    for (; off < coded_bytes; ++off) {
        const uint8_t n = data[off], o = raw_p[off];
        raw_p[off] = n;
        const uint8_t d = static_cast<uint8_t>(n ^ o);
        m0[off] ^= d;
        m1[off] ^= avx2_gfni_gf8_mul_rt(d, z1);
        m2[off] ^= avx2_gfni_gf8_mul_rt(d, z2);
        m3[off] ^= avx2_gfni_gf8_mul_rt(d, z3);
    }
}

void stream_r4_add_src_fused_avx2_gfni(uint8_t* raw_p,
                                       uint8_t* mom_base,
                                       uint8_t* old_delay,
                                       uint8_t* new_delay,
                                       const uint8_t* data,
                                       uint8_t z_s,
                                       uint16_t ev_c16,
                                       uint16_t in_c16,
                                       size_t coded_bytes) noexcept {
    stream_r4_add_src_fused_avx2_gfni_impl<true>(raw_p, mom_base, old_delay, new_delay,
                                                 data, z_s, ev_c16, in_c16, coded_bytes);
}

void stream_r4_add_src_r0_fused_avx2_gfni(uint8_t* raw_p,
                                          uint8_t* mom_base,
                                          uint8_t* ev_dst,
                                          uint8_t* in_dst,
                                          const uint8_t* data,
                                          uint8_t z_s,
                                          uint16_t ev_c16,
                                          uint16_t in_c16,
                                          size_t coded_bytes) noexcept {
    stream_r4_add_src_fused_avx2_gfni_impl<false>(raw_p, mom_base, ev_dst, in_dst,
                                                  data, z_s, ev_c16, in_c16, coded_bytes);
}

// ============================================================================
// 8. 1-Pass Zero-Spill M2-DEC Cache Rebuild & Matched-Pair Patch (AVX2+GFNI)
// ============================================================================

static SERVAL_NOINLINE void stream_m2_rebuild_chunk_generic_avx2_gfni(
    uint8_t* cache_base,
    uint8_t* mom_base,
    uint32_t m_mom,
    const uint8_t* const* srcs,
    const uint8_t* dst_bins,
    const uint16_t* c16s,
    const uint8_t* z8s,
    uint32_t cnt,
    size_t coded_bytes,
    size_t cache_stride) noexcept {
    const size_t half = coded_bytes >> 1u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t* const src = srcs[i];
        uint8_t* const bin0 = cache_base + static_cast<size_t>(dst_bins[i]) * cache_stride;
        uint8_t* const bin1 = bin0 + half;
        avx2_gfni_mul_gf16_range(bin0, bin1, src, src + half, c16s[i], half, true);
        if (m_mom > 0u) {
            size_t off = 0u;
            for (; off + 32u <= coded_bytes; off += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(mom_base + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mom_base + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off))));
            }
            for (; off < coded_bytes; ++off) mom_base[off] ^= src[off];
        }
        const uint8_t z1 = z8s[i];
        if (z1 != 0u) {
            uint8_t zp = 1u;
            for (uint32_t k = 1u; k < m_mom && k < 6u; ++k) {
                zp = avx2_gfni_gf8_mul_scalar(zp, z1);
                uint8_t* const mk_p = mom_base + static_cast<size_t>(k) * cache_stride;
                const __m256i vz = bcast_mat256(zp);
                size_t off = 0u;
                for (; off + 32u <= coded_bytes; off += 32u) {
                    const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mk_p + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mk_p + off)), gfmul256(s, vz)));
                }
                for (; off < coded_bytes; ++off) mk_p[off] ^= avx2_gfni_gf8_mul_scalar(src[off], zp);
            }
        }
    }
}

void stream_m2_rebuild_chunk_avx2_gfni(uint8_t* cache_base,
                                       uint8_t* mom_base,
                                       uint32_t m_mom,
                                       const uint8_t* const* srcs,
                                       const uint8_t* dst_bins,
                                       const uint16_t* c16s,
                                       const uint8_t* z8s,
                                       uint32_t cnt,
                                       size_t coded_bytes, size_t cache_stride) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    if (m_mom != 4u) {
        stream_m2_rebuild_chunk_generic_avx2_gfni(
            cache_base, mom_base, m_mom, srcs, dst_bins, c16s, z8s, cnt, coded_bytes, cache_stride);
        return;
    }

    const size_t half = coded_bytes >> 1u;
    uint8_t* const m0 = mom_base + 0u * cache_stride;
    uint8_t* const m1 = mom_base + 1u * cache_stride;
    uint8_t* const m2 = mom_base + 2u * cache_stride;
    uint8_t* const m3 = mom_base + 3u * cache_stride;
    static constexpr size_t kRebuildStripHalf = 1024u;

    for (size_t b = 0u; b < half; b += kRebuildStripHalf) {
        const size_t strip_end = (half - b > kRebuildStripHalf) ? (b + kRebuildStripHalf) : half;
        const size_t sl_len = strip_end - b;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint8_t* const src = srcs[i];
            uint8_t* const bin0 = cache_base + static_cast<size_t>(dst_bins[i]) * cache_stride;
            uint8_t* const bin1 = bin0 + half;

            const uint16_t c16 = c16s[i];
            const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
            const uint8_t b1a = kAlpha.a20[b1];
            const uint8_t bs = static_cast<uint8_t>(b0 ^ b1);
            const __m256i vc0 = bcast_mat256(b0);
            const __m256i vc1a = bcast_mat256(b1a);
            const __m256i vcs = bcast_mat256(bs);

            const uint8_t z1 = z8s[i];
            const uint8_t z2 = kGf8Pow.p2[z1];
            const uint8_t z3 = kGf8Pow.p3[z1];
            const __m256i vz1 = bcast_mat256(z1);
            const __m256i vz2 = bcast_mat256(z2);
            const __m256i vz3 = bcast_mat256(z3);

            size_t off = b;
            for (; off + 32u <= strip_end; off += 32u) {
                const size_t off_hi = half + off;
                const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off_hi));
                const __m256i mc = gfmul256(s0, vc0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bin0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bin0 + off)),
                                     _mm256_xor_si256(mc, gfmul256(s1, vc1a))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bin1 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bin1 + off)),
                                     _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(s0, s1), vcs))));

                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), s0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off_hi)), s1));
                if (z1 != 0u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off)), gfmul256(s0, vz1)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off_hi)), gfmul256(s1, vz1)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off)), gfmul256(s0, vz2)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off_hi)), gfmul256(s1, vz2)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off)), gfmul256(s0, vz3)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off_hi)), gfmul256(s1, vz3)));
                }
            }
            if (off < strip_end) {
                if (sl_len >= 32u) {
                    const __m256i tm = tail_mask256(sl_len & 31u);
                    const size_t toff = strip_end - 32u;
                    const size_t toff_hi = half + toff;
                    const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
                    const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff_hi));
                    const __m256i mc = gfmul256(s0, vc0);
                    tail_xor_store256(bin0 + toff, _mm256_xor_si256(mc, gfmul256(s1, vc1a)), tm);
                    tail_xor_store256(bin1 + toff, _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(s0, s1), vcs)), tm);
                    tail_xor_store256(m0 + toff, s0, tm);
                    tail_xor_store256(m0 + toff_hi, s1, tm);
                    if (z1 != 0u) {
                        tail_xor_store256(m1 + toff, gfmul256(s0, vz1), tm);
                        tail_xor_store256(m1 + toff_hi, gfmul256(s1, vz1), tm);
                        tail_xor_store256(m2 + toff, gfmul256(s0, vz2), tm);
                        tail_xor_store256(m2 + toff_hi, gfmul256(s1, vz2), tm);
                        tail_xor_store256(m3 + toff, gfmul256(s0, vz3), tm);
                        tail_xor_store256(m3 + toff_hi, gfmul256(s1, vz3), tm);
                    }
                } else {
                    for (; off < strip_end; ++off) {
                        const size_t off_hi = half + off;
                        const uint8_t s0 = src[off], s1 = src[off_hi];
                        const uint8_t mc = avx2_gfni_gf8_mul_scalar(s0, b0);
                        bin0[off] = static_cast<uint8_t>(bin0[off] ^ mc ^ avx2_gfni_gf8_mul_scalar(s1, b1a));
                        bin1[off] = static_cast<uint8_t>(bin1[off] ^ mc ^ avx2_gfni_gf8_mul_scalar(static_cast<uint8_t>(s0 ^ s1), bs));
                        m0[off] ^= s0; m0[off_hi] ^= s1;
                        if (z1 != 0u) {
                            m1[off] ^= avx2_gfni_gf8_mul_scalar(s0, z1); m1[off_hi] ^= avx2_gfni_gf8_mul_scalar(s1, z1);
                            m2[off] ^= avx2_gfni_gf8_mul_scalar(s0, z2); m2[off_hi] ^= avx2_gfni_gf8_mul_scalar(s1, z2);
                            m3[off] ^= avx2_gfni_gf8_mul_scalar(s0, z3); m3[off_hi] ^= avx2_gfni_gf8_mul_scalar(s1, z3);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 8b. Zero-Spill Matched-Pair Unfolded & Folded d==5 Patch (AVX2+GFNI, 100% SIMD tail!)
// ============================================================================

static inline void avx2_gfni_moments_add_delta_pair(
    uint8_t* m0, uint8_t* m1, uint8_t* m2, uint8_t* m3,
    const uint8_t* sa, const uint8_t* sb,
    uint8_t z1, size_t coded_bytes) noexcept {
    size_t off = 0u;
    if (z1 == 0u) {
        for (; off + 32u <= coded_bytes; off += 32u) {
            const __m256i d = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + off)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + off)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off),
                _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), d));
        }
        if (off < coded_bytes && coded_bytes >= 32u) {
            const size_t toff = coded_bytes - 32u;
            const __m256i d = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + toff)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + toff)));
            tail_xor_store256(m0 + toff, d, tail_mask256(coded_bytes & 31u));
            return;
        }
        for (; off < coded_bytes; ++off) m0[off] ^= static_cast<uint8_t>(sa[off] ^ sb[off]);
        return;
    }

    const uint8_t z2 = kGf8Pow.p2[z1];
    const uint8_t z3 = kGf8Pow.p3[z1];
    const __m256i vz1 = bcast_mat256(z1);
    const __m256i vz2 = bcast_mat256(z2);
    const __m256i vz3 = bcast_mat256(z3);
    for (; off + 32u <= coded_bytes; off += 32u) {
        const __m256i d = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + off)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + off)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), d));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off)), gfmul256(d, vz1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off)), gfmul256(d, vz2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off)), gfmul256(d, vz3)));
    }
    if (off < coded_bytes && coded_bytes >= 32u) {
        const __m256i tm = tail_mask256(coded_bytes & 31u);
        const size_t toff = coded_bytes - 32u;
        const __m256i d = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + toff)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + toff)));
        tail_xor_store256(m0 + toff, d, tm);
        tail_xor_store256(m1 + toff, gfmul256(d, vz1), tm);
        tail_xor_store256(m2 + toff, gfmul256(d, vz2), tm);
        tail_xor_store256(m3 + toff, gfmul256(d, vz3), tm);
        return;
    }
    for (; off < coded_bytes; ++off) {
        const uint8_t d = static_cast<uint8_t>(sa[off] ^ sb[off]);
        m0[off] ^= d;
        m1[off] ^= avx2_gfni_gf8_mul_rt(d, z1);
        m2[off] ^= avx2_gfni_gf8_mul_rt(d, z2);
        m3[off] ^= avx2_gfni_gf8_mul_rt(d, z3);
    }
}

void stream_m2_patch_pair_unfolded_avx2_gfni(uint8_t* cache_base,
                                             uint8_t* mom_base,
                                             const uint8_t* const* srcs_a,
                                             const uint8_t* const* srcs_b,
                                             const uint8_t* dst_bins_a,
                                             const uint8_t* dst_bins_b,
                                             const uint16_t* c16s_a,
                                             const uint16_t* c16s_b,
                                             const uint8_t* z8s,
                                             uint32_t pair_cnt,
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
        uint8_t* const ba0 = cache_base + static_cast<size_t>(dst_bins_a[i]) * cache_stride;
        uint8_t* const bb0 = cache_base + static_cast<size_t>(dst_bins_b[i]) * cache_stride;
        avx2_gfni_mul_gf16_range(ba0, ba0 + half, sa, sa + half, c16s_a[i], half, true);
        avx2_gfni_mul_gf16_range(bb0, bb0 + half, sb, sb + half, c16s_b[i], half, true);
        avx2_gfni_moments_add_delta_pair(m0, m1, m2, m3, sa, sb, z8s[i], coded_bytes);
    }
}

static inline void avx2_gfni_folded5_patch_one(
    uint8_t* const cb, size_t S, const uint8_t* src, size_t half,
    uint16_t c16, uint8_t k, const uint8_t* rho_pows) noexcept {
    if (c16 == 0u) return;
    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    const uint8_t b1a = kAlpha.a20[b1];
    const uint8_t bs = static_cast<uint8_t>(b0 ^ b1);
    const __m256i vc0 = bcast_mat256(b0);
    const __m256i vc1a = bcast_mat256(b1a);
    const __m256i vcs = bcast_mat256(bs);
    uint8_t* const c0 = cb;
    uint8_t* const c1 = cb + S;
    uint8_t* const c2 = cb + 2u * S;
    uint8_t* const c3 = cb + 3u * S;
    uint8_t* const c4 = cb + 4u * S;

    size_t off = 0u;
    if (k == 0u) {
        for (; off + 32u <= half; off += 32u) {
            const size_t off_hi = half + off;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off_hi));
            const __m256i mc = gfmul256(s0, vc0);
            const __m256i t0 = _mm256_xor_si256(mc, gfmul256(s1, vc1a));
            const __m256i t1 = _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(s0, s1), vcs));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off)), t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off_hi)), t1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off)), t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off_hi)), t1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off)), t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off_hi)), t1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off)), t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off_hi)), t1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off)), t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off_hi)), t1));
        }
        if (off < half && half >= 32u) {
            const __m256i tm = tail_mask256(half & 31u);
            const size_t toff = half - 32u;
            const size_t toff_hi = half + toff;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff_hi));
            const __m256i mc = gfmul256(s0, vc0);
            const __m256i t0 = _mm256_xor_si256(mc, gfmul256(s1, vc1a));
            const __m256i t1 = _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(s0, s1), vcs));
            tail_xor_store256(c0 + toff, t0, tm); tail_xor_store256(c0 + toff_hi, t1, tm);
            tail_xor_store256(c1 + toff, t0, tm); tail_xor_store256(c1 + toff_hi, t1, tm);
            tail_xor_store256(c2 + toff, t0, tm); tail_xor_store256(c2 + toff_hi, t1, tm);
            tail_xor_store256(c3 + toff, t0, tm); tail_xor_store256(c3 + toff_hi, t1, tm);
            tail_xor_store256(c4 + toff, t0, tm); tail_xor_store256(c4 + toff_hi, t1, tm);
            return;
        }
    } else {
        const __m256i rc1 = bcast_mat256(rho_pows[k % 5u]);
        const __m256i rc2 = bcast_mat256(rho_pows[(2u * k) % 5u]);
        const __m256i rc3 = bcast_mat256(rho_pows[(3u * k) % 5u]);
        const __m256i rc4 = bcast_mat256(rho_pows[(4u * k) % 5u]);
        for (; off + 32u <= half; off += 32u) {
            const size_t off_hi = half + off;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off_hi));
            const __m256i mc = gfmul256(s0, vc0);
            __m256i t0 = _mm256_xor_si256(mc, gfmul256(s1, vc1a));
            __m256i t1 = _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(s0, s1), vcs));
            SERVAL_GCC_KEEP_YMM(t0);
            SERVAL_GCC_KEEP_YMM(t1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off)), t0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off)), gfmul256(t0, rc1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off)), gfmul256(t0, rc2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off)), gfmul256(t0, rc3)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off)), gfmul256(t0, rc4)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off_hi)), t1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off_hi)), gfmul256(t1, rc1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off_hi)), gfmul256(t1, rc2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off_hi)), gfmul256(t1, rc3)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off_hi)), gfmul256(t1, rc4)));
        }
        if (off < half && half >= 32u) {
            const __m256i tm = tail_mask256(half & 31u);
            const size_t toff = half - 32u;
            const size_t toff_hi = half + toff;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff_hi));
            const __m256i mc = gfmul256(s0, vc0);
            __m256i t0 = _mm256_xor_si256(mc, gfmul256(s1, vc1a));
            __m256i t1 = _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(s0, s1), vcs));
            SERVAL_GCC_KEEP_YMM(t0);
            SERVAL_GCC_KEEP_YMM(t1);
            tail_xor_store256(c0 + toff, t0, tm);
            tail_xor_store256(c1 + toff, gfmul256(t0, rc1), tm);
            tail_xor_store256(c2 + toff, gfmul256(t0, rc2), tm);
            tail_xor_store256(c3 + toff, gfmul256(t0, rc3), tm);
            tail_xor_store256(c4 + toff, gfmul256(t0, rc4), tm);
            tail_xor_store256(c0 + toff_hi, t1, tm);
            tail_xor_store256(c1 + toff_hi, gfmul256(t1, rc1), tm);
            tail_xor_store256(c2 + toff_hi, gfmul256(t1, rc2), tm);
            tail_xor_store256(c3 + toff_hi, gfmul256(t1, rc3), tm);
            tail_xor_store256(c4 + toff_hi, gfmul256(t1, rc4), tm);
            return;
        }
    }
    for (; off < half; ++off) {
        const size_t off_hi = half + off;
        const uint8_t s0 = src[off], s1 = src[off_hi];
        const uint8_t mc = avx2_gfni_gf8_mul_rt(s0, b0);
        const uint8_t t0 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(s1, b1a));
        const uint8_t t1 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(s0 ^ s1), bs));
        cb[off] ^= t0;
        cb[off_hi] ^= t1;
        for (uint32_t h = 1u; h < 5u; ++h) {
            const uint8_t r = rho_pows[(h * k) % 5u];
            cb[h * S + off] ^= avx2_gfni_gf8_mul_rt(t0, r);
            cb[h * S + off_hi] ^= avx2_gfni_gf8_mul_rt(t1, r);
        }
    }
}

void stream_m2_patch_folded_d5_avx2_gfni(uint8_t* cache_base,
                                         uint8_t* mom_base,
                                         const uint8_t* rho_pows,
                                         const uint8_t* const* srcs,
                                         const uint8_t* dst_as,
                                         const uint8_t* dst_ks,
                                         const uint16_t* c16s,
                                         const uint8_t* z8s,
                                         uint32_t pair_cnt,
                                         uint32_t total_cnt,
                                         size_t coded_bytes, size_t cache_stride) noexcept {
    if (total_cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const m0 = mom_base + 0u * cache_stride;
    uint8_t* const m1 = mom_base + 1u * cache_stride;
    uint8_t* const m2 = mom_base + 2u * cache_stride;
    uint8_t* const m3 = mom_base + 3u * cache_stride;

    const uint32_t pair_end = pair_cnt * 2u;
    for (uint32_t i = 0u; i + 1u < pair_end && i + 1u < total_cnt; i += 2u) {
        const uint8_t* const sa = srcs[i];
        const uint8_t* const sb = srcs[i + 1u];
        uint8_t* const cba = cache_base + static_cast<size_t>(dst_as[i]) * 5u * cache_stride;
        uint8_t* const cbb = cache_base + static_cast<size_t>(dst_as[i + 1u]) * 5u * cache_stride;
        avx2_gfni_folded5_patch_one(cba, cache_stride, sa, half, c16s[i], dst_ks[i], rho_pows);
        avx2_gfni_folded5_patch_one(cbb, cache_stride, sb, half, c16s[i + 1u], dst_ks[i + 1u], rho_pows);
        avx2_gfni_moments_add_delta_pair(m0, m1, m2, m3, sa, sb, z8s[i], coded_bytes);
    }

    for (uint32_t i = pair_end; i < total_cnt; ++i) {
        const uint8_t* const src = srcs[i];
        uint8_t* const cb = cache_base + static_cast<size_t>(dst_as[i]) * 5u * cache_stride;
        avx2_gfni_folded5_patch_one(cb, cache_stride, src, half, c16s[i], dst_ks[i], rho_pows);
        const uint8_t z1 = z8s[i];
        size_t off = 0u;
        if (z1 == 0u) {
            for (; off + 32u <= coded_bytes; off += 32u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off))));
            }
            if (off < coded_bytes && coded_bytes >= 32u) {
                const size_t toff = coded_bytes - 32u;
                tail_xor_store256(m0 + toff, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff)),
                                  tail_mask256(coded_bytes & 31u));
            } else {
                for (; off < coded_bytes; ++off) m0[off] ^= src[off];
            }
        } else {
            const uint8_t z2 = kGf8Pow.p2[z1];
            const uint8_t z3 = kGf8Pow.p3[z1];
            const __m256i vz1 = bcast_mat256(z1);
            const __m256i vz2 = bcast_mat256(z2);
            const __m256i vz3 = bcast_mat256(z3);
            for (; off + 32u <= coded_bytes; off += 32u) {
                const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), s));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off)), gfmul256(s, vz1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off)), gfmul256(s, vz2)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off)), gfmul256(s, vz3)));
            }
            if (off < coded_bytes && coded_bytes >= 32u) {
                const __m256i tm = tail_mask256(coded_bytes & 31u);
                const size_t toff = coded_bytes - 32u;
                const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
                tail_xor_store256(m0 + toff, s, tm);
                tail_xor_store256(m1 + toff, gfmul256(s, vz1), tm);
                tail_xor_store256(m2 + toff, gfmul256(s, vz2), tm);
                tail_xor_store256(m3 + toff, gfmul256(s, vz3), tm);
            } else {
                for (; off < coded_bytes; ++off) {
                    const uint8_t s = src[off];
                    m0[off] ^= s;
                    m1[off] ^= avx2_gfni_gf8_mul_rt(s, z1);
                    m2[off] ^= avx2_gfni_gf8_mul_rt(s, z2);
                    m3[off] ^= avx2_gfni_gf8_mul_rt(s, z3);
                }
            }
        }
    }
}

// ============================================================================
// 9. Direct Planar GF(2^32) 1-Dst Dot & 1-Src Fan-Out (AVX2+GFNI)
// ============================================================================

void stream_dot_gf32_1dst_avx2_gfni(uint8_t* dst,
                                    const uint8_t* const* srcs,
                                    const uint32_t* coeffs,
                                    uint32_t cnt,
                                    size_t coded_bytes,
                                    bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }

    if (cnt > 1u) {
        bool has_dst_alias = false;
        uint32_t dst_c = accumulate ? 1u : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (srcs[i] == dst) {
                has_dst_alias = true;
                dst_c ^= coeffs[i];
            }
        }
        if (has_dst_alias) {
            if (dst_c == 0u) {
                accumulate = false;
            } else {
                if (dst_c != 1u) {
                    const uint8_t* self_src = dst;
                    stream_dot_gf32_1dst_avx2_gfni(dst, &self_src, &dst_c, 1u, coded_bytes, false);
                }
                accumulate = true;
            }
        }
    }

    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    const bool skip_dst = (cnt > 1u);
    Tw32Entry tw_buf[32];
    uint32_t chunk_c[32];

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = (skip_dst && srcs[base + i] == dst) ? 0u : coeffs[base + i];
            chunk_c[i] = c;
            if (c != 0u) tw_buf[i] = avx2_gfni_make_tw32(c);
        }

        size_t off = 0u;
        for (; off + 32u <= q; off += 32u) {
            const __m256i z = _mm256_setzero_si256();
            __m256i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q2));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q3));
                {
                    const __m256i m = gfmul256(v0, bcast_mat256(static_cast<uint8_t>(tw.k[0])));
                    p0 = _mm256_xor_si256(p0, _mm256_xor_si256(m, gfmul256(v1, bcast_mat256(static_cast<uint8_t>(tw.k[1])))));
                    p1 = _mm256_xor_si256(p1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_mat256(static_cast<uint8_t>(tw.k[2])))));
                }
                {
                    const __m256i m = gfmul256(v2, bcast_mat256(static_cast<uint8_t>(tw.k[3])));
                    q0 = _mm256_xor_si256(q0, _mm256_xor_si256(m, gfmul256(v3, bcast_mat256(static_cast<uint8_t>(tw.k[4])))));
                    q1 = _mm256_xor_si256(q1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v2, v3), bcast_mat256(static_cast<uint8_t>(tw.k[5])))));
                }
                {
                    const __m256i u0 = _mm256_xor_si256(v0, v2);
                    const __m256i u1 = _mm256_xor_si256(v1, v3);
                    const __m256i m = gfmul256(u0, bcast_mat256(static_cast<uint8_t>(tw.k[6])));
                    r0 = _mm256_xor_si256(r0, _mm256_xor_si256(m, gfmul256(u1, bcast_mat256(static_cast<uint8_t>(tw.k[7])))));
                    r1 = _mm256_xor_si256(r1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u0, u1), bcast_mat256(static_cast<uint8_t>(tw.k[8])))));
                }
            }
            const __m256i y0 = _mm256_xor_si256(p0, q0);
            const __m256i y2 = _mm256_xor_si256(p0, r0);
            const __m256i y1 = _mm256_xor_si256(p1, q1);
            const __m256i y3 = _mm256_xor_si256(p1, r1);
            if (acc_chunk) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), y0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + q + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + q + off)), y2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + q2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + q2 + off)), y1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + q3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + q3 + off)), y3));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), y0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + q + off), y2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + q2 + off), y1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + q3 + off), y3);
            }
        }
        if (off < q) {
            if (q >= 32u) {
                const size_t rem = q - off;
                const size_t toff = q - 32u;
                __m256i p0 = _mm256_setzero_si256(), p1 = _mm256_setzero_si256();
                __m256i q0 = _mm256_setzero_si256(), q1 = _mm256_setzero_si256();
                __m256i r0 = _mm256_setzero_si256(), r1 = _mm256_setzero_si256();
                for (uint32_t i = 0u; i < n; ++i) {
                    if (chunk_c[i] == 0u) continue;
                    const uint8_t* const sp = srcs[base + i] + toff;
                    const Tw32Entry& tw = tw_buf[i];
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                    const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q2));
                    const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q3));
                    {
                        const __m256i m = gfmul256(v0, bcast_mat256(static_cast<uint8_t>(tw.k[0])));
                        p0 = _mm256_xor_si256(p0, _mm256_xor_si256(m, gfmul256(v1, bcast_mat256(static_cast<uint8_t>(tw.k[1])))));
                        p1 = _mm256_xor_si256(p1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_mat256(static_cast<uint8_t>(tw.k[2])))));
                    }
                    {
                        const __m256i m = gfmul256(v2, bcast_mat256(static_cast<uint8_t>(tw.k[3])));
                        q0 = _mm256_xor_si256(q0, _mm256_xor_si256(m, gfmul256(v3, bcast_mat256(static_cast<uint8_t>(tw.k[4])))));
                        q1 = _mm256_xor_si256(q1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v2, v3), bcast_mat256(static_cast<uint8_t>(tw.k[5])))));
                    }
                    {
                        const __m256i u0 = _mm256_xor_si256(v0, v2);
                        const __m256i u1 = _mm256_xor_si256(v1, v3);
                        const __m256i m = gfmul256(u0, bcast_mat256(static_cast<uint8_t>(tw.k[6])));
                        r0 = _mm256_xor_si256(r0, _mm256_xor_si256(m, gfmul256(u1, bcast_mat256(static_cast<uint8_t>(tw.k[7])))));
                        r1 = _mm256_xor_si256(r1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(u0, u1), bcast_mat256(static_cast<uint8_t>(tw.k[8])))));
                    }
                }
                const __m256i y0 = _mm256_xor_si256(p0, q0);
                const __m256i y2 = _mm256_xor_si256(p0, r0);
                const __m256i y1 = _mm256_xor_si256(p1, q1);
                const __m256i y3 = _mm256_xor_si256(p1, r1);
                const __m256i tm = tail_mask256(rem);
                if (acc_chunk) {
                    tail_xor_store256(dst + toff, y0, tm);
                    tail_xor_store256(dst + q + toff, y2, tm);
                    tail_xor_store256(dst + q2 + toff, y1, tm);
                    tail_xor_store256(dst + q3 + toff, y3, tm);
                } else {
                    tail_blend_store256(dst + toff, y0, tm);
                    tail_blend_store256(dst + q + toff, y2, tm);
                    tail_blend_store256(dst + q2 + toff, y1, tm);
                    tail_blend_store256(dst + q3 + toff, y3, tm);
                }
            } else {
                for (; off < q; ++off) {
                    uint8_t p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u, r0 = 0u, r1 = 0u;
                    for (uint32_t i = 0u; i < n; ++i) {
                        if (chunk_c[i] == 0u) continue;
                        const uint8_t* const sp = srcs[base + i] + off;
                        const Tw32Entry& tw = tw_buf[i];
                        const uint8_t v0 = sp[0], v2 = sp[q], v1 = sp[q2], v3 = sp[q3];
                        const uint8_t mp = avx2_gfni_gf8_mul_rt(v0, tw.k[0]);
                        p0 = static_cast<uint8_t>(p0 ^ mp ^ avx2_gfni_gf8_mul_rt(v1, tw.k[1]));
                        p1 = static_cast<uint8_t>(p1 ^ mp ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
                        const uint8_t mq = avx2_gfni_gf8_mul_rt(v2, tw.k[3]);
                        q0 = static_cast<uint8_t>(q0 ^ mq ^ avx2_gfni_gf8_mul_rt(v3, tw.k[4]));
                        q1 = static_cast<uint8_t>(q1 ^ mq ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
                        const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2), u1 = static_cast<uint8_t>(v1 ^ v3);
                        const uint8_t mr = avx2_gfni_gf8_mul_rt(u0, tw.k[6]);
                        r0 = static_cast<uint8_t>(r0 ^ mr ^ avx2_gfni_gf8_mul_rt(u1, tw.k[7]));
                        r1 = static_cast<uint8_t>(r1 ^ mr ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
                    }
                    const uint8_t y0 = static_cast<uint8_t>(p0 ^ q0);
                    const uint8_t y2 = static_cast<uint8_t>(p0 ^ r0);
                    const uint8_t y1 = static_cast<uint8_t>(p1 ^ q1);
                    const uint8_t y3 = static_cast<uint8_t>(p1 ^ r1);
                    if (acc_chunk) {
                        dst[off] ^= y0; dst[q + off] ^= y2; dst[q2 + off] ^= y1; dst[q3 + off] ^= y3;
                    } else {
                        dst[off] = y0; dst[q + off] = y2; dst[q2 + off] = y1; dst[q3 + off] = y3;
                    }
                }
            }
        }
    }
}

template <bool Accumulate>
static SERVAL_NOINLINE void avx2_gfni_gf32_1src_tail_1dst(
    uint8_t* d0,
    const uint8_t* s0,
    const uint8_t* k9,
    size_t q,
    size_t rem) noexcept {
    if (rem == 0u) return;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    do {
#if defined(__GNUC__) && !defined(_MSC_VER)
        // Prevent LICM from hoisting all 9 broadcast matrices simultaneously (>16 XMMs with v0..v3, p0..p1).
        asm volatile("" : "+r"(k9));
#endif
        const __m128i v0 = _mm_cvtsi32_si128(static_cast<int>(s0[0]));
        const __m128i v2 = _mm_cvtsi32_si128(static_cast<int>(s0[q]));
        const __m128i v1 = _mm_cvtsi32_si128(static_cast<int>(s0[q2]));
        const __m128i v3 = _mm_cvtsi32_si128(static_cast<int>(s0[q3]));
        const __m128i mp = gfmul128(v0, bcast_mat128(k9[0]));
        const __m128i p0 = _mm_xor_si128(mp, gfmul128(v1, bcast_mat128(k9[1])));
        const __m128i p1 = _mm_xor_si128(mp, gfmul128(_mm_xor_si128(v0, v1), bcast_mat128(k9[2])));
        {
            const __m128i mq = gfmul128(v2, bcast_mat128(k9[3]));
            const uint8_t y0 = static_cast<uint8_t>(_mm_cvtsi128_si32(
                _mm_xor_si128(p0, _mm_xor_si128(mq, gfmul128(v3, bcast_mat128(k9[4]))))));
            if constexpr (Accumulate) {
                d0[0] ^= y0;
            } else {
                d0[0] = y0;
            }
            const uint8_t y1 = static_cast<uint8_t>(_mm_cvtsi128_si32(
                _mm_xor_si128(p1, _mm_xor_si128(mq, gfmul128(_mm_xor_si128(v2, v3), bcast_mat128(k9[5]))))));
            if constexpr (Accumulate) {
                d0[q2] ^= y1;
            } else {
                d0[q2] = y1;
            }
        }
        {
            const __m128i u0 = _mm_xor_si128(v0, v2);
            const __m128i u1 = _mm_xor_si128(v1, v3);
            const __m128i mr = gfmul128(u0, bcast_mat128(k9[6]));
            const uint8_t y2 = static_cast<uint8_t>(_mm_cvtsi128_si32(
                _mm_xor_si128(p0, _mm_xor_si128(mr, gfmul128(u1, bcast_mat128(k9[7]))))));
            if constexpr (Accumulate) {
                d0[q] ^= y2;
            } else {
                d0[q] = y2;
            }
            const uint8_t y3 = static_cast<uint8_t>(_mm_cvtsi128_si32(
                _mm_xor_si128(p1, _mm_xor_si128(mr, gfmul128(_mm_xor_si128(u0, u1), bcast_mat128(k9[8]))))));
            if constexpr (Accumulate) {
                d0[q3] ^= y3;
            } else {
                d0[q3] = y3;
            }
        }
        ++s0;
        ++d0;
    } while (--rem != 0u);
}

void stream_mul_add_gf32_1src_avx2_gfni(uint8_t* const* dsts,
                                        uint32_t cnt,
                                        const uint8_t* src,
                                        const uint32_t* coeffs,
                                        size_t coded_bytes,
                                        bool accumulate) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    Tw32Entry tw_buf[32];

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        for (uint32_t i = 0u; i < n; ++i) {
            tw_buf[i] = avx2_gfni_make_tw32(coeffs[base + i]);
        }

        size_t off = 0u;
        for (; off + 32u <= q; off += 32u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + q + off));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + q2 + off));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + q3 + off));

            for (uint32_t i = 0u; i < n; ++i) {
                uint8_t* const dp = dsts[base + i] + off;
                const uint32_t c = coeffs[base + i];
                if (c == 0u) {
                    if (!accumulate) {
                        const __m256i z = _mm256_setzero_si256();
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), z);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q), z);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q2), z);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q3), z);
                    }
                    continue;
                }
                const Tw32Entry& tw = tw_buf[i];
                __m256i p0, p1;
                {
                    __m256i v01 = _mm256_xor_si256(v0, v1);
#if defined(__GNUC__) && !defined(_MSC_VER)
                    asm volatile("" : "+x"(v01));
#endif
                    const __m256i mp = gfmul256(v0, bcast_mat256(static_cast<uint8_t>(tw.k[0])));
                    p0 = _mm256_xor_si256(mp, gfmul256(v1, bcast_mat256(static_cast<uint8_t>(tw.k[1]))));
                    p1 = _mm256_xor_si256(mp, gfmul256(v01, bcast_mat256(static_cast<uint8_t>(tw.k[2]))));
                }
#if defined(__GNUC__) && !defined(_MSC_VER)
                asm volatile("" : "+x"(p0), "+x"(p1));
#endif
                {
                    __m256i v23 = _mm256_xor_si256(v2, v3);
#if defined(__GNUC__) && !defined(_MSC_VER)
                    asm volatile("" : "+x"(v23));
#endif
                    const __m256i mq = gfmul256(v2, bcast_mat256(static_cast<uint8_t>(tw.k[3])));
                    const __m256i q0 = _mm256_xor_si256(mq, gfmul256(v3, bcast_mat256(static_cast<uint8_t>(tw.k[4]))));
                    const __m256i q1 = _mm256_xor_si256(mq, gfmul256(v23, bcast_mat256(static_cast<uint8_t>(tw.k[5]))));
                    const __m256i y0 = _mm256_xor_si256(p0, q0);
                    const __m256i y1 = _mm256_xor_si256(p1, q1);
                    if (accumulate) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), y0));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q2), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + q2)), y1));
                    } else {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), y0);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q2), y1);
                    }
                }
#if defined(__GNUC__) && !defined(_MSC_VER)
                asm volatile("" : "+x"(p0), "+x"(p1));
#endif
                {
                    __m256i u0 = _mm256_xor_si256(v0, v2);
                    __m256i u1 = _mm256_xor_si256(v1, v3);
#if defined(__GNUC__) && !defined(_MSC_VER)
                    asm volatile("" : "+x"(u0), "+x"(u1));
#endif
                    __m256i u01 = _mm256_xor_si256(u0, u1);
#if defined(__GNUC__) && !defined(_MSC_VER)
                    asm volatile("" : "+x"(u01));
#endif
                    const __m256i mr = gfmul256(u0, bcast_mat256(static_cast<uint8_t>(tw.k[6])));
                    const __m256i r0 = _mm256_xor_si256(mr, gfmul256(u1, bcast_mat256(static_cast<uint8_t>(tw.k[7]))));
                    const __m256i r1 = _mm256_xor_si256(mr, gfmul256(u01, bcast_mat256(static_cast<uint8_t>(tw.k[8]))));
                    const __m256i y2 = _mm256_xor_si256(p0, r0);
                    const __m256i y3 = _mm256_xor_si256(p1, r1);
                    if (accumulate) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + q)), y2));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q3), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + q3)), y3));
                    } else {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q), y2);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q3), y3);
                    }
                }
            }
        }
        if (off < q) {
            const size_t rem = q - off;
            if (q >= 32u) {
                const size_t toff = q - 32u;
                const uint8_t* sp = src + toff;
                const uint8_t* const tm_ptr = kTailMask64 + rem;
                // Register-tight 3-phase masked 32B tail: <= 10/16 live YMMs, 0 calls, 0 spills across GCC/Clang -O2/-O3.
                for (uint32_t i = 0u; i < n; ++i) {
                    uint8_t* const dp = dsts[base + i] + toff;
                    if (coeffs[base + i] == 0u) {
                        if (!accumulate) {
                            const __m256i tm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tm_ptr));
                            const __m256i z = _mm256_setzero_si256();
                            tail_blend_store256(dp, z, tm);
                            tail_blend_store256(dp + q, z, tm);
                            tail_blend_store256(dp + q2, z, tm);
                            tail_blend_store256(dp + q3, z, tm);
                        }
                        continue;
                    }
                    const Tw32Entry* twp = &tw_buf[i];
#if defined(__GNUC__) && !defined(_MSC_VER)
                    asm volatile("" : "+r"(sp), "+r"(twp));
#endif
                    __m256i p0, p1;
                    {
                        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q2));
                        const __m256i v01 = _mm256_xor_si256(v0, v1);
                        const __m256i mp = gfmul256(v0, bcast_mat256(static_cast<uint8_t>(twp->k[0])));
                        p0 = _mm256_xor_si256(mp, gfmul256(v1, bcast_mat256(static_cast<uint8_t>(twp->k[1]))));
                        p1 = _mm256_xor_si256(mp, gfmul256(v01, bcast_mat256(static_cast<uint8_t>(twp->k[2]))));
                    }
#if defined(__GNUC__) && !defined(_MSC_VER)
                    asm volatile("" : "+x"(p0), "+x"(p1), "+r"(sp), "+r"(twp));
#endif
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q));
                    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q3));
                    {
                        const __m256i v23 = _mm256_xor_si256(v2, v3);
                        const __m256i mq = gfmul256(v2, bcast_mat256(static_cast<uint8_t>(twp->k[3])));
                        const __m256i y0 = _mm256_xor_si256(p0, _mm256_xor_si256(mq, gfmul256(v3, bcast_mat256(static_cast<uint8_t>(twp->k[4])))));
                        const __m256i y1 = _mm256_xor_si256(p1, _mm256_xor_si256(mq, gfmul256(v23, bcast_mat256(static_cast<uint8_t>(twp->k[5])))));
                        const __m256i tm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tm_ptr));
                        if (accumulate) {
                            tail_xor_store256(dp, y0, tm);
                            tail_xor_store256(dp + q2, y1, tm);
                        } else {
                            tail_blend_store256(dp, y0, tm);
                            tail_blend_store256(dp + q2, y1, tm);
                        }
                    }
#if defined(__GNUC__) && !defined(_MSC_VER)
                    asm volatile("" : "+x"(p0), "+x"(p1), "+x"(v2), "+x"(v3), "+r"(sp), "+r"(twp));
#endif
                    {
                        const __m256i u0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)), v2);
                        const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + q2)), v3);
                        const __m256i u01 = _mm256_xor_si256(u0, u1);
                        const __m256i mr = gfmul256(u0, bcast_mat256(static_cast<uint8_t>(twp->k[6])));
                        const __m256i y2 = _mm256_xor_si256(p0, _mm256_xor_si256(mr, gfmul256(u1, bcast_mat256(static_cast<uint8_t>(twp->k[7])))));
                        const __m256i y3 = _mm256_xor_si256(p1, _mm256_xor_si256(mr, gfmul256(u01, bcast_mat256(static_cast<uint8_t>(twp->k[8])))));
                        const __m256i tm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tm_ptr));
                        if (accumulate) {
                            tail_xor_store256(dp + q, y2, tm);
                            tail_xor_store256(dp + q3, y3, tm);
                        } else {
                            tail_blend_store256(dp + q, y2, tm);
                            tail_blend_store256(dp + q3, y3, tm);
                        }
                    }
                }
            } else {
                const uint8_t* const s0 = src + off;
                for (uint32_t i = 0u; i < n; ++i) {
                    uint8_t* const d0 = dsts[base + i] + off;
                    if (coeffs[base + i] == 0u) {
                        if (!accumulate) {
                            std::memset(d0, 0, rem);
                            std::memset(d0 + q, 0, rem);
                            std::memset(d0 + q2, 0, rem);
                            std::memset(d0 + q3, 0, rem);
                        }
                        continue;
                    }
                    if (accumulate) {
                        avx2_gfni_gf32_1src_tail_1dst<true>(d0, s0, tw_buf[i].k, q, rem);
                    } else {
                        avx2_gfni_gf32_1src_tail_1dst<false>(d0, s0, tw_buf[i].k, q, rem);
                    }
                }
            }
        }
    }
}

}  // namespace serval::v2::stream

#endif
