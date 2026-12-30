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

static SERVAL_NOINLINE void avx2_gfni_finish_gf32_64b(uint8_t* dst,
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
    uint8_t m_k8_3lane[32]{};
};

consteval ShiftedInvTablesAvx2 make_shifted_inv_tables_avx2_ce() noexcept {
    ShiftedInvTablesAvx2 t{};
    const uint8_t k0 = 0x80u;
    const uint8_t k1 = gf8_mul_ce(k0, 0x20u);
    const uint8_t k2 = gf8_mul_ce(k1, 0x20u);
    const uint64_t m0 = gf8_mul_mat_ce(k0);
    const uint64_t m1 = gf8_mul_mat_ce(k1);
    const uint64_t m2 = gf8_mul_mat_ce(k2);
    t.k32_0_lo[0] = m2; t.k32_0_lo[1] = m2; t.k32_0_lo[2] = m1; t.k32_0_lo[3] = m1;
    t.k32_0_hi[0] = m1; t.k32_0_hi[1] = m1; t.k32_0_hi[2] = m0; t.k32_0_hi[3] = m0;
    t.k32_1_hi[0] = m2; t.k32_1_hi[1] = m2; t.k32_1_hi[2] = 0u; t.k32_1_hi[3] = 0u;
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

static SERVAL_NOINLINE void avx2_gfni_mul_gf16_range(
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

    uint16_t dst_c = accumulate ? 1u : 0u;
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

    auto bcast_m64 = [](const uint64_t* mp) noexcept -> __m256i {
        __m256i r;
        asm("vbroadcastsd %1, %0" : "=x"(r) : "m"(*mp));
        return r;
    };
    static constexpr uint32_t kBatch = 64u;
    uint64_t g16_m_buf[kBatch][3];
    uint64_t (*g16_m)[3] = g16_m_buf;
    uint64_t g8_m_buf[kBatch];
    uint64_t* g8_m = g8_m_buf;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(g16_m), "+r"(g8_m) : : "memory");
#endif

    bool acc_cur = accumulate;
    for (uint32_t base = 0u; base < cnt; base += kBatch) {
        const uint32_t lim = (cnt - base > kBatch) ? (base + kBatch) : cnt;
        const uint8_t* u_s[kBatch];
        const uint8_t* g8_s[kBatch];
        uint8_t g8_c[kBatch];
        const uint8_t* g16_s[kBatch];
        uint8_t g16_b0[kBatch];
        uint8_t g16_b1a[kBatch];
        uint8_t g16_bs[kBatch];
        uint32_t n_u = 0u, n_g8 = 0u, n_g16 = 0u;
        uint16_t single_c = 0u;
        const uint8_t* single_s = nullptr;

#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t i = base; i < lim; ++i) {
            if (has_dst_alias && srcs[i] == dst) continue;
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            single_c = c;
            single_s = srcs[i];
            if (c == 1u) {
                u_s[n_u++] = srcs[i];
            } else if ((c >> 8u) == 0u) {
                const uint8_t c8 = static_cast<uint8_t>(c);
                g8_s[n_g8] = srcs[i];
                g8_c[n_g8] = c8;
                g8_m[n_g8] = kGf8Gfni.mul_mat[c8];
                ++n_g8;
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const uint8_t b1a = kAlpha.a20[b1];
                const uint8_t bs = static_cast<uint8_t>(b0 ^ b1);
                g16_s[n_g16] = srcs[i];
                g16_b0[n_g16] = b0;
                g16_b1a[n_g16] = b1a;
                g16_bs[n_g16] = bs;
                g16_m[n_g16][0] = kGf8Gfni.mul_mat[b0];
                g16_m[n_g16][1] = kGf8Gfni.mul_mat[b1a];
                g16_m[n_g16][2] = kGf8Gfni.mul_mat[bs];
                ++n_g16;
            }
        }
        const uint32_t n_tot = n_u + n_g8 + n_g16;
        if (n_tot == 0u) continue;
        if (n_tot == 1u) {
            avx2_gfni_mul_gf16_range(dst, dst_hi, single_s, single_s + half, single_c, half, acc_cur);
            acc_cur = true;
            continue;
        }

        size_t off = 0u;
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (; off + 128u <= half; off += 128u) {
            __m256i a0_0 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : _mm256_setzero_si256();
            __m256i a1_0 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)) : _mm256_setzero_si256();
            __m256i a0_1 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : _mm256_setzero_si256();
            __m256i a1_1 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off + 32u)) : _mm256_setzero_si256();
            __m256i a0_2 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64u)) : _mm256_setzero_si256();
            __m256i a1_2 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off + 64u)) : _mm256_setzero_si256();
            __m256i a0_3 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96u)) : _mm256_setzero_si256();
            __m256i a1_3 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off + 96u)) : _mm256_setzero_si256();

#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t i = 0u; i < n_u; ++i) {
                const uint8_t* const s0 = u_s[i] + off;
                const uint8_t* const s1 = s0 + half;
                a0_0 = _mm256_xor_si256(a0_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)));
                a1_0 = _mm256_xor_si256(a1_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1)));
                a0_1 = _mm256_xor_si256(a0_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u)));
                a1_1 = _mm256_xor_si256(a1_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32u)));
                a0_2 = _mm256_xor_si256(a0_2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64u)));
                a1_2 = _mm256_xor_si256(a1_2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 64u)));
                a0_3 = _mm256_xor_si256(a0_3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96u)));
                a1_3 = _mm256_xor_si256(a1_3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 96u)));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t i = 0u; i < n_g8; ++i) {
                if (i + 3u < n_g8) {
                    const uint8_t* const pf = g8_s[i + 3u] + off;
                    _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half + 64u), _MM_HINT_T0);
                }
                const uint8_t* const s0 = g8_s[i] + off;
                const uint8_t* const s1 = s0 + half;
                const __m256i mc = bcast_m64(&g8_m[i]);
                a0_0 = _mm256_xor_si256(a0_0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)), mc));
                a1_0 = _mm256_xor_si256(a1_0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1)), mc));
                a0_1 = _mm256_xor_si256(a0_1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u)), mc));
                a1_1 = _mm256_xor_si256(a1_1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32u)), mc));
                a0_2 = _mm256_xor_si256(a0_2, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64u)), mc));
                a1_2 = _mm256_xor_si256(a1_2, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 64u)), mc));
                a0_3 = _mm256_xor_si256(a0_3, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96u)), mc));
                a1_3 = _mm256_xor_si256(a1_3, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 96u)), mc));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t i = 0u; i < n_g16; ++i) {
                if (i + 3u < n_g16) {
                    const uint8_t* const pf = g16_s[i + 3u] + off;
                    _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + 64u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half + 64u), _MM_HINT_T0);
                }
                const uint8_t* const s0 = g16_s[i] + off;
                const uint8_t* const s1 = s0 + half;
                const __m256i vc0 = bcast_m64(&g16_m[i][0]);
                const __m256i vc1a = bcast_m64(&g16_m[i][1]);
                const __m256i vcs = bcast_m64(&g16_m[i][2]);
                {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1));
                    const __m256i m = gfmul256(v0, vc0);
                    a0_0 = _mm256_xor_si256(a0_0, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                    a1_0 = _mm256_xor_si256(a1_0, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
                }
                asm volatile("" : "+x"(a0_0), "+x"(a1_0));
                {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32u));
                    const __m256i m = gfmul256(v0, vc0);
                    a0_1 = _mm256_xor_si256(a0_1, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                    a1_1 = _mm256_xor_si256(a1_1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
                }
                asm volatile("" : "+x"(a0_1), "+x"(a1_1));
                {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64u));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 64u));
                    const __m256i m = gfmul256(v0, vc0);
                    a0_2 = _mm256_xor_si256(a0_2, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                    a1_2 = _mm256_xor_si256(a1_2, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
                }
                asm volatile("" : "+x"(a0_2), "+x"(a1_2));
                {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96u));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 96u));
                    const __m256i m = gfmul256(v0, vc0);
                    a0_3 = _mm256_xor_si256(a0_3, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                    a1_3 = _mm256_xor_si256(a1_3, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0_0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), a1_0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a0_1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off + 32u), a1_1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), a0_2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off + 64u), a1_2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), a0_3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off + 96u), a1_3);
        }

#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (; off + 64u <= half; off += 64u) {
            __m256i a0_0 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : _mm256_setzero_si256();
            __m256i a1_0 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)) : _mm256_setzero_si256();
            __m256i a0_1 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : _mm256_setzero_si256();
            __m256i a1_1 = acc_cur ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off + 32u)) : _mm256_setzero_si256();

#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t i = 0u; i < n_u; ++i) {
                const uint8_t* const s0 = u_s[i] + off;
                a0_0 = _mm256_xor_si256(a0_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)));
                a1_0 = _mm256_xor_si256(a1_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + half)));
                a0_1 = _mm256_xor_si256(a0_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u)));
                a1_1 = _mm256_xor_si256(a1_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + half + 32u)));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t i = 0u; i < n_g8; ++i) {
                if (i + 3u < n_g8) {
                    const uint8_t* const pf = g8_s[i + 3u] + off;
                    _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half), _MM_HINT_T0);
                }
                const uint8_t* const s0 = g8_s[i] + off;
                const __m256i mc = bcast_m64(&g8_m[i]);
                a0_0 = _mm256_xor_si256(a0_0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)), mc));
                a1_0 = _mm256_xor_si256(a1_0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + half)), mc));
                a0_1 = _mm256_xor_si256(a0_1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u)), mc));
                a1_1 = _mm256_xor_si256(a1_1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + half + 32u)), mc));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t i = 0u; i < n_g16; ++i) {
                if (i + 3u < n_g16) {
                    const uint8_t* const pf = g16_s[i + 3u] + off;
                    _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half), _MM_HINT_T0);
                }
                const uint8_t* const s0 = g16_s[i] + off;
                const uint8_t* const s1 = s0 + half;
                const __m256i vc0 = bcast_m64(&g16_m[i][0]);
                const __m256i vc1a = bcast_m64(&g16_m[i][1]);
                const __m256i vcs = bcast_m64(&g16_m[i][2]);
                {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1));
                    const __m256i m = gfmul256(v0, vc0);
                    a0_0 = _mm256_xor_si256(a0_0, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                    a1_0 = _mm256_xor_si256(a1_0, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
                }
                asm volatile("" : "+x"(a0_0), "+x"(a1_0));
                {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32u));
                    const __m256i m = gfmul256(v0, vc0);
                    a0_1 = _mm256_xor_si256(a0_1, _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                    a1_1 = _mm256_xor_si256(a1_1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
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
            for (uint32_t i = 0u; i < n_u; ++i) {
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_s[i] + off)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_s[i] + half + off)));
            }
            for (uint32_t i = 0u; i < n_g8; ++i) {
                const __m256i mc = bcast_m64(&g8_m[i]);
                a0 = _mm256_xor_si256(a0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g8_s[i] + off)), mc));
                a1 = _mm256_xor_si256(a1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g8_s[i] + half + off)), mc));
            }
            for (uint32_t i = 0u; i < n_g16; ++i) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g16_s[i] + off));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g16_s[i] + half + off));
                const __m256i m = gfmul256(v0, bcast_m64(&g16_m[i][0]));
                a0 = _mm256_xor_si256(a0, _mm256_xor_si256(m, gfmul256(v1, bcast_m64(&g16_m[i][1]))));
                a1 = _mm256_xor_si256(a1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_m64(&g16_m[i][2]))));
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
                for (uint32_t i = 0u; i < n_u; ++i) {
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_s[i] + toff)));
                    a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_s[i] + half + toff)));
                }
                for (uint32_t i = 0u; i < n_g8; ++i) {
                    const __m256i mc = bcast_m64(&g8_m[i]);
                    a0 = _mm256_xor_si256(a0, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g8_s[i] + toff)), mc));
                    a1 = _mm256_xor_si256(a1, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g8_s[i] + half + toff)), mc));
                }
                for (uint32_t i = 0u; i < n_g16; ++i) {
                    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g16_s[i] + toff));
                    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(g16_s[i] + half + toff));
                    const __m256i m = gfmul256(v0, bcast_m64(&g16_m[i][0]));
                    a0 = _mm256_xor_si256(a0, _mm256_xor_si256(m, gfmul256(v1, bcast_m64(&g16_m[i][1]))));
                    a1 = _mm256_xor_si256(a1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_m64(&g16_m[i][2]))));
                }
                a0 = _mm256_and_si256(a0, tm);
                a1 = _mm256_and_si256(a1, tm);
                if (acc_cur) {
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + toff)));
                    a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + toff)));
                } else {
                    const __m256i old0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + toff));
                    const __m256i old1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + toff));
                    a0 = _mm256_or_si256(a0, _mm256_andnot_si256(tm, old0));
                    a1 = _mm256_or_si256(a1, _mm256_andnot_si256(tm, old1));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + toff), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + toff), a1);
            } else {
                for (; off < half; ++off) {
                    uint8_t a0 = acc_cur ? dst[off] : 0u;
                    uint8_t a1 = acc_cur ? dst_hi[off] : 0u;
                    for (uint32_t i = 0u; i < n_u; ++i) {
                        a0 ^= u_s[i][off];
                        a1 ^= u_s[i][half + off];
                    }
                    for (uint32_t i = 0u; i < n_g8; ++i) {
                        a0 ^= avx2_gfni_gf8_mul_rt(g8_s[i][off], g8_c[i]);
                        a1 ^= avx2_gfni_gf8_mul_rt(g8_s[i][half + off], g8_c[i]);
                    }
                    for (uint32_t i = 0u; i < n_g16; ++i) {
                        const uint8_t v0 = g16_s[i][off];
                        const uint8_t v1 = g16_s[i][half + off];
                        const uint8_t m = avx2_gfni_gf8_mul_rt(v0, g16_b0[i]);
                        a0 = static_cast<uint8_t>(a0 ^ m ^ avx2_gfni_gf8_mul_rt(v1, g16_b1a[i]));
                        a1 = static_cast<uint8_t>(a1 ^ m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), g16_bs[i]));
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
// 3. Serval v3 Pure-XOR CRT + GF(2^8) + Odd GF(2^16) Moments (AVX2+GFNI)
//    (Zero %ymm stack spills across all 16 YMM registers)
// ============================================================================

void stream_xor3_buf_avx2_gfni(uint8_t* dst,
                               const uint8_t* src_a,
                               const uint8_t* src_b,
                               size_t coded_bytes) noexcept {
    size_t off = 0u;
    for (; off + 128u <= coded_bytes; off += 128u) {
        const __m256i r0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_a + off + 0u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_b + off + 0u)));
        const __m256i r1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_a + off + 32u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_b + off + 32u)));
        const __m256i r2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_a + off + 64u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_b + off + 64u)));
        const __m256i r3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_a + off + 96u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_b + off + 96u)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 0u), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), r3);
    }
    for (; off + 32u <= coded_bytes; off += 32u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_a + off)),
                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_b + off))));
    }
    for (; off < coded_bytes; ++off) {
        dst[off] = static_cast<uint8_t>(src_a[off] ^ src_b[off]);
    }
}

static inline void avx2_gfni_xor_2buf(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    stream_xor3_buf_avx2_gfni(dst, dst, src, n);
}

#ifndef SERVAL_NOINLINE_NOCLONE
#if defined(__GNUC__) && !defined(__clang__)
#define SERVAL_NOINLINE_NOCLONE __attribute__((noinline, noclone))
#else
#define SERVAL_NOINLINE_NOCLONE SERVAL_NOINLINE
#endif
#endif
SERVAL_NOINLINE_NOCLONE void stream_xor_1dst_avx2_gfni(uint8_t* dst,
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
    if (any_alias) {
        if (!keep_dst) std::memset(dst, 0, coded_bytes);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (srcs[i] != dst) avx2_gfni_xor_2buf(dst, srcs[i], coded_bytes);
        }
        return;
    }
    size_t off = 0u;
    for (; off + 128u <= coded_bytes; off += 128u) {
        __m256i a0, a1, a2, a3;
        uint32_t i = 0u;
        if (accumulate) {
            a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 0u));
            a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u));
            a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64u));
            a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96u));
        } else {
            const uint8_t* const s0 = srcs[0] + off;
            a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 0u));
            a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u));
            a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 64u));
            a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 96u));
            i = 1u;
        }
        for (; i < cnt; ++i) {
            const uint8_t* const sp = srcs[i] + off;
            a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 0u)));
            a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
            a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)));
            a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 0u), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), a3);
    }
    for (; off + 32u <= coded_bytes; off += 32u) {
        __m256i a = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off))
                               : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + off));
        for (uint32_t i = accumulate ? 0u : 1u; i < cnt; ++i) {
            a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + off)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a);
    }
    for (; off < coded_bytes; ++off) {
        uint8_t acc = accumulate ? dst[off] : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) acc ^= srcs[i][off];
        dst[off] = acc;
    }
}

void stream_scale_gf8_1src_avx2_gfni(uint8_t* dst,
                                     const uint8_t* src,
                                     uint8_t c8,
                                     size_t coded_bytes,
                                     bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (c8 == 0u) {
        if (!accumulate) std::memset(dst, 0, coded_bytes);
        return;
    }
    if (c8 == 1u) {
        if (accumulate) avx2_gfni_xor_2buf(dst, src, coded_bytes);
        else if (dst != src) std::memcpy(dst, src, coded_bytes);
        return;
    }
    const __m256i vc = bcast_mat256(c8);
    size_t off = 0u;
    if (accumulate) {
        for (; off + 128u <= coded_bytes; off += 128u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 0u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 0u)), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 0u)), vc)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u)), vc)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64u)), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 64u)), vc)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96u)), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 96u)), vc)));
        }
        for (; off + 32u <= coded_bytes; off += 32u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)), vc)));
        }
        if (off < coded_bytes) {
            if (coded_bytes >= 32u) {
                const size_t toff = coded_bytes - 32u;
                const __m256i tm = tail_mask256(coded_bytes - off);
                tail_xor_store256(dst + toff, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff)), vc), tm);
            } else {
                for (; off < coded_bytes; ++off) dst[off] ^= avx2_gfni_gf8_mul_scalar(src[off], c8);
            }
        }
    } else {
        for (; off + 128u <= coded_bytes; off += 128u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 0u), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 0u)), vc));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u)), vc));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 64u)), vc));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 96u)), vc));
        }
        for (; off + 32u <= coded_bytes; off += 32u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off)), vc));
        }
        if (off < coded_bytes) {
            if (coded_bytes >= 32u) {
                const size_t toff = coded_bytes - 32u;
                const __m256i tm = tail_mask256(coded_bytes - off);
                tail_blend_store256(dst + toff, gfmul256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff)), vc), tm);
            } else {
                for (; off < coded_bytes; ++off) dst[off] = avx2_gfni_gf8_mul_scalar(src[off], c8);
            }
        }
    }
}

void stream_scale_gf16_1src_avx2_gfni(uint8_t* dst,
                                      const uint8_t* src,
                                      uint16_t c16,
                                      size_t coded_bytes,
                                      bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if ((c16 >> 8u) == 0u) {
        stream_scale_gf8_1src_avx2_gfni(dst, src, static_cast<uint8_t>(c16), coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    avx2_gfni_mul_gf16_range(dst, dst + half, src, src + half, c16, half, accumulate);
}

void stream_dot_gf8_1dst_avx2_gfni(uint8_t* dst,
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
    if (cnt == 1u) {
        stream_scale_gf8_1src_avx2_gfni(dst, srcs[0], coeffs[0], coded_bytes, accumulate);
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
            if (dst_c != 1u) stream_scale_gf8_1src_avx2_gfni(dst, dst, dst_c, coded_bytes, false);
            accumulate = true;
        }
    }

    static constexpr uint32_t kBatch = 80u;
    alignas(32) uint64_t r_mat_buf[kBatch];
    uint64_t* r_mat = r_mat_buf;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(r_mat) : : "memory");
#endif
    bool any_written = accumulate;
    for (uint32_t base = 0u; base < cnt; base += kBatch) {
        const uint32_t lim = (cnt - base > kBatch) ? (base + kBatch) : cnt;
        const uint8_t* u_srcs[kBatch];
        const uint8_t* m_srcs[kBatch];
        uint8_t r_c[kBatch];
        uint8_t r_off[kBatch];
        uint8_t r_len[kBatch];
        uint32_t n_u = 0u, n_m = 0u, n_r = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t i = base; i < lim; ++i) {
            const uint8_t c = coeffs[i];
            if (c == 0u || srcs[i] == dst) continue;
            if (c == 1u) {
                u_srcs[n_u++] = srcs[i];
            } else {
                if (n_r > 0u && r_c[n_r - 1u] == c) {
                    ++r_len[n_r - 1u];
                } else {
                    r_c[n_r] = c;
                    r_mat[n_r] = kGf8Gfni.mul_mat[c];
                    r_off[n_r] = static_cast<uint8_t>(n_m);
                    r_len[n_r] = 1u;
                    ++n_r;
                }
                m_srcs[n_m++] = srcs[i];
            }
        }
        if (n_u + n_m == 0u) continue;
        if (n_u == 0u && n_m == 1u) {
            stream_scale_gf8_1src_avx2_gfni(dst, m_srcs[0], r_c[0], coded_bytes, any_written);
            any_written = true;
            continue;
        }

        size_t off = 0u;
        for (; off + 128u <= coded_bytes; off += 128u) {
            __m256i a0 = any_written ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 0u))  : _mm256_setzero_si256();
            __m256i a1 = any_written ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : _mm256_setzero_si256();
            __m256i a2 = any_written ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 64u)) : _mm256_setzero_si256();
            __m256i a3 = any_written ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 96u)) : _mm256_setzero_si256();
            for (uint32_t u = 0u; u < n_u; ++u) {
                const uint8_t* const sp = u_srcs[u] + off;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 0u)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
                a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)));
                a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t r = 0u; r < n_r; ++r) {
                if (r + 3u < n_r) {
                    const uint8_t* const pf = m_srcs[r_off[r + 3u]] + off;
                    _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + 64u), _MM_HINT_T0);
                }
                const uint8_t* const* const rp = m_srcs + r_off[r];
                const uint32_t len = r_len[r];
                const __m256i vc = _mm256_set1_epi64x(static_cast<long long>(r_mat[r]));
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + off + 0u));
                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + off + 32u));
                __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + off + 64u));
                __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + off + 96u));
                for (uint32_t j = 1u; j < len; ++j) {
                    const uint8_t* const sp = rp[j] + off;
                    x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 0u)));
                    x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
                    x2 = _mm256_xor_si256(x2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 64u)));
                    x3 = _mm256_xor_si256(x3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 96u)));
                }
                a0 = _mm256_xor_si256(a0, gfmul256(x0, vc));
                a1 = _mm256_xor_si256(a1, gfmul256(x1, vc));
                a2 = _mm256_xor_si256(a2, gfmul256(x2, vc));
                a3 = _mm256_xor_si256(a3, gfmul256(x3, vc));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 0u), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 64u), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 96u), a3);
        }
        for (; off + 64u <= coded_bytes; off += 64u) {
            __m256i a0 = any_written ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 0u))  : _mm256_setzero_si256();
            __m256i a1 = any_written ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : _mm256_setzero_si256();
            for (uint32_t u = 0u; u < n_u; ++u) {
                const uint8_t* const sp = u_srcs[u] + off;
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 0u)));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
            }
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#endif
            for (uint32_t r = 0u; r < n_r; ++r) {
                const uint8_t* const* const rp = m_srcs + r_off[r];
                const uint32_t len = r_len[r];
                const __m256i vc = _mm256_set1_epi64x(static_cast<long long>(r_mat[r]));
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + off + 0u));
                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + off + 32u));
                for (uint32_t j = 1u; j < len; ++j) {
                    const uint8_t* const sp = rp[j] + off;
                    x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 0u)));
                    x1 = _mm256_xor_si256(x1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
                }
                a0 = _mm256_xor_si256(a0, gfmul256(x0, vc));
                a1 = _mm256_xor_si256(a1, gfmul256(x1, vc));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 0u), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32u), a1);
        }
        for (; off + 32u <= coded_bytes; off += 32u) {
            __m256i a0 = any_written ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : _mm256_setzero_si256();
            for (uint32_t u = 0u; u < n_u; ++u) {
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_srcs[u] + off)));
            }
            for (uint32_t r = 0u; r < n_r; ++r) {
                const uint8_t* const* const rp = m_srcs + r_off[r];
                const uint32_t len = r_len[r];
                const __m256i vc = _mm256_set1_epi64x(static_cast<long long>(r_mat[r]));
                __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + off));
                for (uint32_t j = 1u; j < len; ++j) {
                    x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[j] + off)));
                }
                a0 = _mm256_xor_si256(a0, gfmul256(x0, vc));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        }
        if (off < coded_bytes) {
            if (coded_bytes >= 32u) {
                const size_t toff = coded_bytes - 32u;
                const __m256i tm = tail_mask256(coded_bytes - off);
                __m256i a0 = _mm256_setzero_si256();
                for (uint32_t u = 0u; u < n_u; ++u) {
                    a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_srcs[u] + toff)));
                }
                for (uint32_t r = 0u; r < n_r; ++r) {
                    const uint8_t* const* const rp = m_srcs + r_off[r];
                    const uint32_t len = r_len[r];
                    const __m256i vc = _mm256_set1_epi64x(static_cast<long long>(r_mat[r]));
                    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[0] + toff));
                    for (uint32_t j = 1u; j < len; ++j) {
                        x0 = _mm256_xor_si256(x0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp[j] + toff)));
                    }
                    a0 = _mm256_xor_si256(a0, gfmul256(x0, vc));
                }
                if (any_written) tail_xor_store256(dst + toff, a0, tm);
                else             tail_blend_store256(dst + toff, a0, tm);
            } else {
                for (; off < coded_bytes; ++off) {
                    uint8_t acc = any_written ? dst[off] : 0u;
                    for (uint32_t u = 0u; u < n_u; ++u) acc ^= u_srcs[u][off];
                    for (uint32_t r = 0u; r < n_r; ++r) {
                        const uint8_t* const* const rp = m_srcs + r_off[r];
                        uint8_t x = rp[0][off];
                        for (uint32_t j = 1u; j < r_len[r]; ++j) x ^= rp[j][off];
                        acc ^= avx2_gfni_gf8_mul_scalar(x, r_c[r]);
                    }
                    dst[off] = acc;
                }
            }
        }
        any_written = true;
    }
    if (!any_written) std::memset(dst, 0, coded_bytes);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noclone))
#endif
void stream_mul_add_gf8_1src_avx2_gfni(uint8_t* const* dsts,
                                       uint32_t cnt,
                                       const uint8_t* src,
                                       const uint8_t* coeffs,
                                       size_t coded_bytes,
                                       bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    uint8_t* pair_d[2];
    uint8_t pair_c[2];
    uint32_t p_cnt = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t c = coeffs[i];
        if (c <= 1u) {
            stream_scale_gf8_1src_avx2_gfni(dsts[i], src, c, coded_bytes, accumulate);
            continue;
        }
        pair_d[p_cnt] = dsts[i];
        pair_c[p_cnt] = c;
        if (++p_cnt == 2u) {
            const __m256i vc0 = bcast_mat256(pair_c[0]);
            const __m256i vc1 = bcast_mat256(pair_c[1]);
            size_t off = 0u;
            for (; off + 32u <= coded_bytes; off += 32u) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
                __m256i r0 = gfmul256(v, vc0);
                __m256i r1 = gfmul256(v, vc1);
                if (accumulate) {
                    r0 = _mm256_xor_si256(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair_d[0] + off)));
                    r1 = _mm256_xor_si256(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pair_d[1] + off)));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(pair_d[0] + off), r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(pair_d[1] + off), r1);
            }
            if (off < coded_bytes) {
                if (coded_bytes >= 32u) {
                    const size_t toff = coded_bytes - 32u;
                    const __m256i tm = tail_mask256(coded_bytes - off);
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + toff));
                    const __m256i r0 = gfmul256(v, vc0);
                    const __m256i r1 = gfmul256(v, vc1);
                    if (accumulate) {
                        tail_xor_store256(pair_d[0] + toff, r0, tm);
                        tail_xor_store256(pair_d[1] + toff, r1, tm);
                    } else {
                        tail_blend_store256(pair_d[0] + toff, r0, tm);
                        tail_blend_store256(pair_d[1] + toff, r1, tm);
                    }
                } else {
                    const size_t rem = coded_bytes - off;
                    stream_scale_gf8_1src_avx2_gfni(pair_d[0] + off, src + off, pair_c[0], rem, accumulate);
                    stream_scale_gf8_1src_avx2_gfni(pair_d[1] + off, src + off, pair_c[1], rem, accumulate);
                }
            }
            p_cnt = 0u;
        }
    }
    if (p_cnt == 1u) {
        stream_scale_gf8_1src_avx2_gfni(pair_d[0], src, pair_c[0], coded_bytes, accumulate);
    }
}

static SERVAL_NOINLINE void avx2_gfni_mul_add_gf16_2dst(
    uint8_t* da, uint8_t* db, const uint8_t* src, uint16_t ca, uint16_t cb,
    size_t half, bool accumulate) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(ca & 0xFFu), a1 = static_cast<uint8_t>(ca >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(cb & 0xFFu), b1 = static_cast<uint8_t>(cb >> 8u);
    const __m256i va0 = bcast_mat256(a0), va1 = bcast_mat256(kAlpha.a20[a1]), vas = bcast_mat256(static_cast<uint8_t>(a0 ^ a1));
    const __m256i vb0 = bcast_mat256(b0), vb1 = bcast_mat256(kAlpha.a20[b1]), vbs = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));
    const uint8_t* const s0 = src;
    const uint8_t* const s1 = src + half;
    size_t off = 0u;
    for (; off + 32u <= half; off += 32u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + off));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off));
        const __m256i vs = _mm256_xor_si256(v0, v1);
        {
            const __m256i m = gfmul256(v0, va0);
            __m256i r0 = _mm256_xor_si256(m, gfmul256(v1, va1));
            __m256i r1 = _mm256_xor_si256(m, gfmul256(vs, vas));
            if (accumulate) {
                r0 = _mm256_xor_si256(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(da + off)));
                r1 = _mm256_xor_si256(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(da + half + off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(da + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(da + half + off), r1);
        }
        {
            const __m256i m = gfmul256(v0, vb0);
            __m256i r0 = _mm256_xor_si256(m, gfmul256(v1, vb1));
            __m256i r1 = _mm256_xor_si256(m, gfmul256(vs, vbs));
            if (accumulate) {
                r0 = _mm256_xor_si256(r0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + off)));
                r1 = _mm256_xor_si256(r1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(db + half + off)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + off), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + half + off), r1);
        }
    }
    if (off < half) {
        const size_t rem = half - off;
        avx2_gfni_mul_gf16_range(da + off, da + half + off, s0 + off, s1 + off, ca, rem, accumulate);
        avx2_gfni_mul_gf16_range(db + off, db + half + off, s0 + off, s1 + off, cb, rem, accumulate);
    }
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noclone))
#endif
void stream_mul_add_gf16_1src_avx2_gfni(uint8_t* const* dsts,
                                        uint32_t cnt,
                                        const uint8_t* src,
                                        const uint16_t* coeffs,
                                        size_t coded_bytes,
                                        bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    if (cnt == 1u) {
        stream_scale_gf16_1src_avx2_gfni(dsts[0], src, coeffs[0], coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    uint8_t* gf8_d[2];
    uint8_t  gf8_c[2];
    uint32_t n_gf8 = 0u;
    uint8_t* gf16_d[2];
    uint16_t gf16_c[2];
    uint32_t n_gf16 = 0u;

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint16_t c = coeffs[i];
        if ((c >> 8u) == 0u) {
            gf8_d[n_gf8] = dsts[i];
            gf8_c[n_gf8] = static_cast<uint8_t>(c);
            if (++n_gf8 == 2u) {
                stream_mul_add_gf8_1src_avx2_gfni(gf8_d, 2u, src, gf8_c, coded_bytes, accumulate);
                n_gf8 = 0u;
            }
        } else {
            gf16_d[n_gf16] = dsts[i];
            gf16_c[n_gf16] = c;
            if (++n_gf16 == 2u) {
                avx2_gfni_mul_add_gf16_2dst(gf16_d[0], gf16_d[1], src, gf16_c[0], gf16_c[1], half, accumulate);
                n_gf16 = 0u;
            }
        }
    }
    if (n_gf8 == 1u) stream_scale_gf8_1src_avx2_gfni(gf8_d[0], src, gf8_c[0], coded_bytes, accumulate);
    if (n_gf16 == 1u) stream_scale_gf16_1src_avx2_gfni(gf16_d[0], src, gf16_c[0], coded_bytes, accumulate);
}


static SERVAL_NOINLINE void v3_pair_crt_avx2_gfni_core(const uint8_t* const* patch_srcs,
                                                       uint8_t* const* b0p,
                                                       uint8_t* const* b1p,
                                                       uint8_t* const* b2p,
                                                       uint32_t sh02_nn_mask,
                                                       uint32_t sh1_nn_mask,
                                                       uint32_t patch_cnt,
                                                       size_t S) noexcept {
    auto ld256 = [](const uint8_t* p) noexcept -> __m256i {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    auto st256 = [](uint8_t* p, __m256i v) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    };
    uint32_t k = 0u;
    for (; k + 2u <= patch_cnt; k += 2u) {
        const uint8_t* const sp0 = patch_srcs[k];
        const uint8_t* const sp1 = patch_srcs[k + 1u];
        uint8_t* const c0 = b0p[k]; uint8_t* const e0 = b0p[k + 1u];
        uint8_t* const c1 = b1p[k]; uint8_t* const e1 = b1p[k + 1u];
        uint8_t* const c2 = b2p[k]; uint8_t* const e2 = b2p[k + 1u];
        const uint32_t bit = (UINT32_C(1) << (k >> 1u));
        size_t off = 0u;
        if ((sh02_nn_mask & bit) != 0u) {
            for (; off + 64u <= S; off += 64u) {
                const __m256i v0 = ld256(sp0 + off), v1 = ld256(sp0 + off + 32u);
                const __m256i u0 = ld256(sp1 + off), u1 = ld256(sp1 + off + 32u);
                const __m256i x0 = _mm256_xor_si256(v0, u0), x1 = _mm256_xor_si256(v1, u1);
                st256(c0 + off, _mm256_xor_si256(ld256(c0 + off), x0));
                st256(c0 + off + 32u, _mm256_xor_si256(ld256(c0 + off + 32u), x1));
                st256(c2 + off, _mm256_xor_si256(ld256(c2 + off), x0));
                st256(c2 + off + 32u, _mm256_xor_si256(ld256(c2 + off + 32u), x1));
                st256(c1 + off, _mm256_xor_si256(ld256(c1 + off), v0));
                st256(c1 + off + 32u, _mm256_xor_si256(ld256(c1 + off + 32u), v1));
                st256(e1 + off, _mm256_xor_si256(ld256(e1 + off), u0));
                st256(e1 + off + 32u, _mm256_xor_si256(ld256(e1 + off + 32u), u1));
            }
        } else if ((sh1_nn_mask & bit) != 0u) {
            for (; off + 64u <= S; off += 64u) {
                const __m256i v0 = ld256(sp0 + off), v1 = ld256(sp0 + off + 32u);
                const __m256i u0 = ld256(sp1 + off), u1 = ld256(sp1 + off + 32u);
                const __m256i x0 = _mm256_xor_si256(v0, u0), x1 = _mm256_xor_si256(v1, u1);
                st256(c1 + off, _mm256_xor_si256(ld256(c1 + off), x0));
                st256(c1 + off + 32u, _mm256_xor_si256(ld256(c1 + off + 32u), x1));
                st256(c0 + off, _mm256_xor_si256(ld256(c0 + off), v0));
                st256(c0 + off + 32u, _mm256_xor_si256(ld256(c0 + off + 32u), v1));
                st256(e0 + off, _mm256_xor_si256(ld256(e0 + off), u0));
                st256(e0 + off + 32u, _mm256_xor_si256(ld256(e0 + off + 32u), u1));
                st256(c2 + off, _mm256_xor_si256(ld256(c2 + off), v0));
                st256(c2 + off + 32u, _mm256_xor_si256(ld256(c2 + off + 32u), v1));
                st256(e2 + off, _mm256_xor_si256(ld256(e2 + off), u0));
                st256(e2 + off + 32u, _mm256_xor_si256(ld256(e2 + off + 32u), u1));
            }
        } else if (c0 && e0 && c1 && e1 && c2 && e2 && c0 != e0 && c1 != e1 && c2 != e2) {
            for (; off + 64u <= S; off += 64u) {
                const __m256i v0 = ld256(sp0 + off), v1 = ld256(sp0 + off + 32u);
                const __m256i u0 = ld256(sp1 + off), u1 = ld256(sp1 + off + 32u);
                st256(c0 + off, _mm256_xor_si256(ld256(c0 + off), v0));
                st256(c0 + off + 32u, _mm256_xor_si256(ld256(c0 + off + 32u), v1));
                st256(e0 + off, _mm256_xor_si256(ld256(e0 + off), u0));
                st256(e0 + off + 32u, _mm256_xor_si256(ld256(e0 + off + 32u), u1));
                st256(c1 + off, _mm256_xor_si256(ld256(c1 + off), v0));
                st256(c1 + off + 32u, _mm256_xor_si256(ld256(c1 + off + 32u), v1));
                st256(e1 + off, _mm256_xor_si256(ld256(e1 + off), u0));
                st256(e1 + off + 32u, _mm256_xor_si256(ld256(e1 + off + 32u), u1));
                st256(c2 + off, _mm256_xor_si256(ld256(c2 + off), v0));
                st256(c2 + off + 32u, _mm256_xor_si256(ld256(c2 + off + 32u), v1));
                st256(e2 + off, _mm256_xor_si256(ld256(e2 + off), u0));
                st256(e2 + off + 32u, _mm256_xor_si256(ld256(e2 + off + 32u), u1));
            }
        }
        for (; off + 32u <= S; off += 32u) {
            const __m256i v = ld256(sp0 + off), u = ld256(sp1 + off), vx = _mm256_xor_si256(v, u);
            if (c0 == e0) { if (c0) st256(c0 + off, _mm256_xor_si256(ld256(c0 + off), vx)); }
            else { if (c0) st256(c0 + off, _mm256_xor_si256(ld256(c0 + off), v)); if (e0) st256(e0 + off, _mm256_xor_si256(ld256(e0 + off), u)); }
            if (c1 == e1) { if (c1) st256(c1 + off, _mm256_xor_si256(ld256(c1 + off), vx)); }
            else { if (c1) st256(c1 + off, _mm256_xor_si256(ld256(c1 + off), v)); if (e1) st256(e1 + off, _mm256_xor_si256(ld256(e1 + off), u)); }
            if (c2 == e2) { if (c2) st256(c2 + off, _mm256_xor_si256(ld256(c2 + off), vx)); }
            else { if (c2) st256(c2 + off, _mm256_xor_si256(ld256(c2 + off), v)); if (e2) st256(e2 + off, _mm256_xor_si256(ld256(e2 + off), u)); }
        }
        if (off < S) {
            if (S >= 32u) {
                const size_t toff = S - 32u;
                const __m256i tm = tail_mask256(S - off);
                const __m256i v = _mm256_and_si256(ld256(sp0 + toff), tm);
                const __m256i u = _mm256_and_si256(ld256(sp1 + toff), tm);
                const __m256i vx = _mm256_xor_si256(v, u);
                if (c0 == e0) { if (c0) st256(c0 + toff, _mm256_xor_si256(ld256(c0 + toff), vx)); }
                else { if (c0) st256(c0 + toff, _mm256_xor_si256(ld256(c0 + toff), v)); if (e0) st256(e0 + toff, _mm256_xor_si256(ld256(e0 + toff), u)); }
                if (c1 == e1) { if (c1) st256(c1 + toff, _mm256_xor_si256(ld256(c1 + toff), vx)); }
                else { if (c1) st256(c1 + toff, _mm256_xor_si256(ld256(c1 + toff), v)); if (e1) st256(e1 + toff, _mm256_xor_si256(ld256(e1 + toff), u)); }
                if (c2 == e2) { if (c2) st256(c2 + toff, _mm256_xor_si256(ld256(c2 + toff), vx)); }
                else { if (c2) st256(c2 + toff, _mm256_xor_si256(ld256(c2 + toff), v)); if (e2) st256(e2 + toff, _mm256_xor_si256(ld256(e2 + toff), u)); }
            } else {
                for (; off < S; ++off) {
                    asm volatile("" : "+r"(off));
                    const uint8_t sv = sp0[off], su = sp1[off];
                    if (c0) c0[off] ^= sv;
                    if (e0) e0[off] ^= su;
                    if (c1) c1[off] ^= sv;
                    if (e1) e1[off] ^= su;
                    if (c2) c2[off] ^= sv;
                    if (e2) e2[off] ^= su;
                }
            }
        }
    }
    if (k < patch_cnt) {
        const uint8_t* const sp = patch_srcs[k];
        uint8_t* const c0 = b0p[k]; uint8_t* const c1 = b1p[k]; uint8_t* const c2 = b2p[k];
        if (c0 && c1 && c2) {
            size_t off = 0u;
            for (; off + 64u <= S; off += 64u) {
                const __m256i v0 = ld256(sp + off), v1 = ld256(sp + off + 32u);
                st256(c0 + off, _mm256_xor_si256(ld256(c0 + off), v0));
                st256(c0 + off + 32u, _mm256_xor_si256(ld256(c0 + off + 32u), v1));
                st256(c1 + off, _mm256_xor_si256(ld256(c1 + off), v0));
                st256(c1 + off + 32u, _mm256_xor_si256(ld256(c1 + off + 32u), v1));
                st256(c2 + off, _mm256_xor_si256(ld256(c2 + off), v0));
                st256(c2 + off + 32u, _mm256_xor_si256(ld256(c2 + off + 32u), v1));
            }
            for (; off + 32u <= S; off += 32u) {
                const __m256i v0 = ld256(sp + off);
                st256(c0 + off, _mm256_xor_si256(ld256(c0 + off), v0));
                st256(c1 + off, _mm256_xor_si256(ld256(c1 + off), v0));
                st256(c2 + off, _mm256_xor_si256(ld256(c2 + off), v0));
            }
            if (off < S) {
                if (S >= 32u) {
                    const size_t toff = S - 32u;
                    const __m256i v0 = _mm256_and_si256(ld256(sp + toff), tail_mask256(S - off));
                    st256(c0 + toff, _mm256_xor_si256(ld256(c0 + toff), v0));
                    st256(c1 + toff, _mm256_xor_si256(ld256(c1 + toff), v0));
                    st256(c2 + toff, _mm256_xor_si256(ld256(c2 + toff), v0));
                } else {
                    for (; off < S; ++off) {
                        const uint8_t sv = sp[off];
                        c0[off] ^= sv; c1[off] ^= sv; c2[off] ^= sv;
                    }
                }
            }
        } else {
            if (c0) stream_xor_1dst_avx2_gfni(c0, &sp, 1u, S, true);
            if (c1) stream_xor_1dst_avx2_gfni(c1, &sp, 1u, S, true);
            if (c2) stream_xor_1dst_avx2_gfni(c2, &sp, 1u, S, true);
        }
    }
}

struct V3Gf8Pair32Ctx {
    uint8_t* d0;
    uint8_t* d1;
    uint8_t* d2;
    uint8_t* d3;
    const uint8_t* sa;
    const uint8_t* sb;
    uint8_t* b0a;
    uint8_t* b1a;
    uint8_t* b2a;
    uint8_t* b0b;
    uint8_t* b1b;
    uint8_t* b2b;
    uint64_t ma[4];
    uint64_t mb[4];
};

static SERVAL_NOINLINE void v3_patch_gf8_pair32_leaf_avx2_gfni(
    const V3Gf8Pair32Ctx* SERVAL_RESTRICT ctx,
    bool is_sh02,
    size_t S) noexcept {
    auto ld256 = [](const uint8_t* p) noexcept -> __m256i {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    auto st256 = [](uint8_t* p, __m256i v) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    };
    auto bcast_m64 = [](const uint64_t* mp) noexcept -> __m256i {
        __m256i r;
        asm("vbroadcastsd %1, %0" : "=x"(r) : "m"(*mp));
        return r;
    };
    auto xor_rmw32 = [&](uint8_t* bp, size_t off, __m256i x) noexcept {
        st256(bp + off, _mm256_xor_si256(ld256(bp + off), x));
    };

    const __m256i c0 = bcast_m64(&ctx->ma[0]), c1 = bcast_m64(&ctx->ma[1]), c2 = bcast_m64(&ctx->ma[2]), c3 = bcast_m64(&ctx->ma[3]);
    const __m256i e0 = bcast_m64(&ctx->mb[0]), e1 = bcast_m64(&ctx->mb[1]), e2 = bcast_m64(&ctx->mb[2]), e3 = bcast_m64(&ctx->mb[3]);

    uint8_t* const d0 = ctx->d0;
    uint8_t* const d1 = ctx->d1;
    uint8_t* const d2 = ctx->d2;
    uint8_t* const d3 = ctx->d3;
    const uint8_t* const sa = ctx->sa;
    const uint8_t* const sb = ctx->sb;
    uint8_t* const b0a = ctx->b0a;
    uint8_t* const b1a = ctx->b1a;
    uint8_t* const b2a = ctx->b2a;

    if (is_sh02) {
        uint8_t* const b1b = ctx->b1b;
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (size_t off = 0u; off < S; off += 32u) {
            __m256i va = ld256(sa + off);
            const __m256i ua = ld256(sb + off);
            xor_rmw32(d0, off, _mm256_xor_si256(gfmul256(va, c0), gfmul256(ua, e0)));
            xor_rmw32(d1, off, _mm256_xor_si256(gfmul256(va, c1), gfmul256(ua, e1)));
            xor_rmw32(d2, off, _mm256_xor_si256(gfmul256(va, c2), gfmul256(ua, e2)));
            xor_rmw32(d3, off, _mm256_xor_si256(gfmul256(va, c3), gfmul256(ua, e3)));
            xor_rmw32(b1a, off, va);
            xor_rmw32(b1b, off, ua);
            va = _mm256_xor_si256(va, ua);
            xor_rmw32(b0a, off, va);
            xor_rmw32(b2a, off, va);
        }
    } else {
        uint8_t* const b0b = ctx->b0b;
        uint8_t* const b1b = ctx->b1b;
        uint8_t* const b2b = ctx->b2b;
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (size_t off = 0u; off < S; off += 32u) {
            const __m256i va = ld256(sa + off);
            const __m256i ua = ld256(sb + off);
            xor_rmw32(d0, off, _mm256_xor_si256(gfmul256(va, c0), gfmul256(ua, e0)));
            xor_rmw32(d1, off, _mm256_xor_si256(gfmul256(va, c1), gfmul256(ua, e1)));
            xor_rmw32(d2, off, _mm256_xor_si256(gfmul256(va, c2), gfmul256(ua, e2)));
            xor_rmw32(d3, off, _mm256_xor_si256(gfmul256(va, c3), gfmul256(ua, e3)));
            if (b0a) xor_rmw32(b0a, off, va);
            if (b1a) xor_rmw32(b1a, off, va);
            if (b2a) xor_rmw32(b2a, off, va);
            if (b0b) xor_rmw32(b0b, off, ua);
            if (b1b) xor_rmw32(b1b, off, ua);
            if (b2b) xor_rmw32(b2b, off, ua);
        }
    }
}

static SERVAL_NOINLINE void v3_patch_gf8_avx2_gfni_core(uint8_t* SERVAL_RESTRICT mom_base,
                                                         const uint8_t* const* SERVAL_RESTRICT patch_srcs,
                                                         uint8_t* const* SERVAL_RESTRICT b0p,
                                                         uint8_t* const* SERVAL_RESTRICT b1p,
                                                         uint8_t* const* SERVAL_RESTRICT b2p,
                                                         const uint16_t* SERVAL_RESTRICT patch_yp4,
                                                         uint32_t sh02_nn_mask,
                                                         uint32_t sh1_nn_mask,
                                                         bool no_crt_patch,
                                                         uint32_t patch_cnt,
                                                         size_t S) noexcept {
    auto ld256 = [](const uint8_t* p) noexcept -> __m256i {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    auto st256 = [](uint8_t* p, __m256i v) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    };
    auto bcast_m64 = [](const uint64_t* mp) noexcept -> __m256i {
        __m256i r;
        asm("vbroadcastsd %1, %0" : "=x"(r) : "m"(*mp));
        return r;
    };

    if (!no_crt_patch && (S & 31u) == 0u && patch_cnt >= 12u && patch_cnt <= 32u) {
        V3Gf8Pair32Ctx ctx;
        ctx.d0 = mom_base + 0u * S;
        ctx.d1 = mom_base + 1u * S;
        ctx.d2 = mom_base + 2u * S;
        ctx.d3 = mom_base + 3u * S;
        uint32_t k = 0u;
        for (; k + 2u <= patch_cnt; k += 2u) {
            if (k + 2u < patch_cnt) {
                _mm_prefetch(reinterpret_cast<const char*>(patch_srcs[k + 2u]), _MM_HINT_T0);
                if (k + 3u < patch_cnt) {
                    _mm_prefetch(reinterpret_cast<const char*>(patch_srcs[k + 3u]), _MM_HINT_T0);
                }
            }
            ctx.sa = patch_srcs[k];
            ctx.sb = patch_srcs[k + 1u];
            ctx.b0a = b0p[k]; ctx.b1a = b1p[k]; ctx.b2a = b2p[k];
            ctx.b0b = b0p[k + 1u]; ctx.b1b = b1p[k + 1u]; ctx.b2b = b2p[k + 1u];
            ctx.ma[0] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 0u] & 0xFFu];
            ctx.ma[1] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 1u] & 0xFFu];
            ctx.ma[2] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 2u] & 0xFFu];
            ctx.ma[3] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 3u] & 0xFFu];
            ctx.mb[0] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 4u] & 0xFFu];
            ctx.mb[1] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 5u] & 0xFFu];
            ctx.mb[2] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 6u] & 0xFFu];
            ctx.mb[3] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 7u] & 0xFFu];
            const bool is_sh02 = ((sh02_nn_mask & (UINT32_C(1) << (k >> 1u))) != 0u);
            v3_patch_gf8_pair32_leaf_avx2_gfni(&ctx, is_sh02, S);
        }
        if (k < patch_cnt) {
            ctx.sa = patch_srcs[k];
            ctx.sb = patch_srcs[k];
            ctx.b0a = b0p[k]; ctx.b1a = b1p[k]; ctx.b2a = b2p[k];
            ctx.b0b = nullptr; ctx.b1b = nullptr; ctx.b2b = nullptr;
            ctx.ma[0] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 0u] & 0xFFu];
            ctx.ma[1] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 1u] & 0xFFu];
            ctx.ma[2] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 2u] & 0xFFu];
            ctx.ma[3] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 3u] & 0xFFu];
            ctx.mb[0] = 0ULL; ctx.mb[1] = 0ULL; ctx.mb[2] = 0ULL; ctx.mb[3] = 0ULL;
            v3_patch_gf8_pair32_leaf_avx2_gfni(&ctx, false, S);
        }
        return;
    }

    if (!no_crt_patch && patch_cnt > 0u) {
        v3_pair_crt_avx2_gfni_core(patch_srcs, b0p, b1p, b2p, sh02_nn_mask, sh1_nn_mask, patch_cnt, S);
    }

    uint64_t pmat_buf[64][4];
    uint64_t (*pmat)[4] = pmat_buf;
    asm volatile("" : "+r"(pmat) : : "memory");
    for (uint32_t k = 0u; k < patch_cnt; ++k) {
        asm("" : "+r"(k));
        pmat[k][0] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 0u] & 0xFFu];
        pmat[k][1] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 1u] & 0xFFu];
        pmat[k][2] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 2u] & 0xFFu];
        pmat[k][3] = kGf8Gfni.mul_mat[patch_yp4[4u * k + 3u] & 0xFFu];
    }

    uint8_t* const d0 = mom_base + 0u * S;
    uint8_t* const d1 = mom_base + 1u * S;
    uint8_t* const d2 = mom_base + 2u * S;
    uint8_t* const d3 = mom_base + 3u * S;

    size_t off = 0u;
#if defined(__clang__)
    _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
    _Pragma("GCC unroll 1")
#endif
    for (; off + 64u <= S; off += 64u) {
        __m256i m0a = ld256(d0 + off), m0b = ld256(d0 + off + 32u);
        __m256i m1a = ld256(d1 + off), m1b = ld256(d1 + off + 32u);
        __m256i m2a = ld256(d2 + off), m2b = ld256(d2 + off + 32u);
        __m256i m3a = ld256(d3 + off), m3b = ld256(d3 + off + 32u);
        const uint64_t (*mp)[4] = pmat;
        asm volatile("" : "+r"(mp));
        uint32_t k = 0u;
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (; k + 2u <= patch_cnt; k += 2u) {
            if (k + 4u < patch_cnt) {
                _mm_prefetch(reinterpret_cast<const char*>(patch_srcs[k + 4u] + off), _MM_HINT_T0);
            }
            const uint8_t* const sp0 = patch_srcs[k] + off;
            const uint8_t* const sp1 = patch_srcs[k + 1u] + off;
            const __m256i va = ld256(sp0), vb = ld256(sp0 + 32u);
            const __m256i ua = ld256(sp1), ub = ld256(sp1 + 32u);
            { const __m256i c0 = bcast_m64(&mp[k][0]), c1 = bcast_m64(&mp[k + 1u][0]);
              m0a = _mm256_xor_si256(m0a, _mm256_xor_si256(gfmul256(va, c0), gfmul256(ua, c1)));
              m0b = _mm256_xor_si256(m0b, _mm256_xor_si256(gfmul256(vb, c0), gfmul256(ub, c1))); }
            asm volatile("" : "+x"(m0a), "+x"(m0b));
            { const __m256i c0 = bcast_m64(&mp[k][1]), c1 = bcast_m64(&mp[k + 1u][1]);
              m1a = _mm256_xor_si256(m1a, _mm256_xor_si256(gfmul256(va, c0), gfmul256(ua, c1)));
              m1b = _mm256_xor_si256(m1b, _mm256_xor_si256(gfmul256(vb, c0), gfmul256(ub, c1))); }
            asm volatile("" : "+x"(m1a), "+x"(m1b));
            { const __m256i c0 = bcast_m64(&mp[k][2]), c1 = bcast_m64(&mp[k + 1u][2]);
              m2a = _mm256_xor_si256(m2a, _mm256_xor_si256(gfmul256(va, c0), gfmul256(ua, c1)));
              m2b = _mm256_xor_si256(m2b, _mm256_xor_si256(gfmul256(vb, c0), gfmul256(ub, c1))); }
            asm volatile("" : "+x"(m2a), "+x"(m2b));
            { const __m256i c0 = bcast_m64(&mp[k][3]), c1 = bcast_m64(&mp[k + 1u][3]);
              m3a = _mm256_xor_si256(m3a, _mm256_xor_si256(gfmul256(va, c0), gfmul256(ua, c1)));
              m3b = _mm256_xor_si256(m3b, _mm256_xor_si256(gfmul256(vb, c0), gfmul256(ub, c1))); }
        }
        if (k < patch_cnt) {
            const uint8_t* const sp = patch_srcs[k] + off;
            const __m256i va = ld256(sp), vb = ld256(sp + 32u);
            { const __m256i c = bcast_m64(&mp[k][0]); m0a = _mm256_xor_si256(m0a, gfmul256(va, c)); m0b = _mm256_xor_si256(m0b, gfmul256(vb, c)); }
            { const __m256i c = bcast_m64(&mp[k][1]); m1a = _mm256_xor_si256(m1a, gfmul256(va, c)); m1b = _mm256_xor_si256(m1b, gfmul256(vb, c)); }
            asm volatile("" : "+x"(m0a), "+x"(m0b), "+x"(m1a), "+x"(m1b));
            { const __m256i c = bcast_m64(&mp[k][2]); m2a = _mm256_xor_si256(m2a, gfmul256(va, c)); m2b = _mm256_xor_si256(m2b, gfmul256(vb, c)); }
            { const __m256i c = bcast_m64(&mp[k][3]); m3a = _mm256_xor_si256(m3a, gfmul256(va, c)); m3b = _mm256_xor_si256(m3b, gfmul256(vb, c)); }
        }
        st256(d0 + off, m0a); st256(d0 + off + 32u, m0b);
        st256(d1 + off, m1a); st256(d1 + off + 32u, m1b);
        st256(d2 + off, m2a); st256(d2 + off + 32u, m2b);
        st256(d3 + off, m3a); st256(d3 + off + 32u, m3b);
    }
    while (off < S) {
        const bool full32 = (off + 32u <= S);
        const size_t toff = full32 ? off : (S - 32u);
        const size_t rem = full32 ? 32u : (S - off);
        __m256i m0 = ld256(d0 + toff), m1 = ld256(d1 + toff), m2 = ld256(d2 + toff), m3 = ld256(d3 + toff);
        const uint64_t (*mp)[4] = pmat;
        asm volatile("" : "+r"(mp));
#if defined(__clang__)
        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
        _Pragma("GCC unroll 1")
#endif
        for (uint32_t k = 0u; k < patch_cnt; ++k) {
            __m256i v = ld256(patch_srcs[k] + toff);
            if (!full32) v = _mm256_and_si256(v, tail_mask256(rem));
            m0 = _mm256_xor_si256(m0, gfmul256(v, bcast_m64(&mp[k][0])));
            m1 = _mm256_xor_si256(m1, gfmul256(v, bcast_m64(&mp[k][1])));
            m2 = _mm256_xor_si256(m2, gfmul256(v, bcast_m64(&mp[k][2])));
            m3 = _mm256_xor_si256(m3, gfmul256(v, bcast_m64(&mp[k][3])));
        }
        st256(d0 + toff, m0); st256(d1 + toff, m1); st256(d2 + toff, m2); st256(d3 + toff, m3);
        off = full32 ? (off + 32u) : S;
    }
}

// Single-pass per-64B-strip fused GF(2^16) Patch + Pair-CRT + Eval on AVX2+GFNI:
// For each 64B plane strip o (11 strips over S=1408, 0 partial-cache-line evictions!):
//   Sub-block A: loads mom0,1 (8 YMMs), runs Pair-CRT + mom0,1 MAC across all patch_cnt <= 32 packets
//                (pulling all patch_cnt*128B <= 4 KiB of patch_srcs[k][o..o+64] into 48 KiB L1d!),
//                stores mom0,1, and if do_eval folds wire ^ wm0*mom0 ^ wm1*mom1 in-register to dst[o..o+64]!
//   Sub-block B: loads mom2,3 (8 YMMs), runs mom2,3 MAC across the L1d-hot patch_srcs[k][o..o+64],
//                stores mom2,3, and if do_eval folds wm2*mom2 ^ wm3*mom3 + all n_crt CRT banks into dst[o..o+64]!
// Strictly <= 15/16 YMMs = 0 spills on GCC & Clang!
// Zero-spill 64B-per-half (128 B = 4 YMMs) isolated leaves: <= 11/16 YMMs each, 2x fewer vbroadcastsd on patch_srcs, 4x fewer on CRT!
static SERVAL_NOINLINE void v3_patch_4mom_eval_32b_avx2_gfni(
    uint8_t* SERVAL_RESTRICT dst,
    const uint8_t* wire_or_null,
    uint8_t* SERVAL_RESTRICT mom_base,
    const uint8_t* const* SERVAL_RESTRICT srcs,
    const uint64_t (* SERVAL_RESTRICT pmat)[12],
    uint32_t patch_cnt,
    const uint64_t* SERVAL_RESTRICT emat,
    bool do_eval,
    size_t o_end,
    size_t S) noexcept {
    auto ld256 = [](const uint8_t* ptr) noexcept -> __m256i { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)); };
    auto st256 = [](uint8_t* ptr, __m256i v) noexcept { _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), v); };
    auto bcast_m64 = [](const uint64_t* mp) noexcept -> __m256i { __m256i r; asm("vbroadcastsd %1, %0" : "=x"(r) : "m"(*mp)); return r; };

    const size_t half = S >> 1u;
    uint8_t* const d0 = mom_base + 0u * S;
    uint8_t* const d1 = mom_base + 1u * S;
    uint8_t* const d2 = mom_base + 2u * S;
    uint8_t* const d3 = mom_base + 3u * S;

#if defined(__clang__)
    _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
    _Pragma("GCC unroll 1")
#endif
    for (size_t o = 0u; o < o_end; o += 32u) {
        __m256i a00 = ld256(d0 + o), a01 = ld256(d0 + half + o);
        __m256i a10 = ld256(d1 + o), a11 = ld256(d1 + half + o);
        __m256i a20 = ld256(d2 + o), a21 = ld256(d2 + half + o);
        __m256i a30 = ld256(d3 + o), a31 = ld256(d3 + half + o);
        if (patch_cnt > 0u) {
            const uint64_t (*mp)[12] = pmat;
            asm volatile("" : "+r"(mp));
#if defined(__clang__)
            _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
            _Pragma("GCC unroll 1")
#endif
            for (uint32_t k = 0u; k < patch_cnt; ++k) {
                if (k + 3u < patch_cnt && (o & 32u) == 0u) {
                    const uint8_t* const pf = srcs[k + 3u];
                    _mm_prefetch(reinterpret_cast<const char*>(pf + o), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half + o), _MM_HINT_T0);
                }
                const uint8_t* const sp = srcs[k];
                const __m256i v0 = ld256(sp + o);
                const __m256i v1 = ld256(sp + half + o);
                const __m256i vs = _mm256_xor_si256(v0, v1);
                { const __m256i pr = gfmul256(v0, bcast_m64(&mp[k][0]));
                  a00 = _mm256_xor_si256(a00, _mm256_xor_si256(pr, gfmul256(v1, bcast_m64(&mp[k][1]))));
                  a01 = _mm256_xor_si256(a01, _mm256_xor_si256(pr, gfmul256(vs, bcast_m64(&mp[k][2])))); }
                { const __m256i pr = gfmul256(v0, bcast_m64(&mp[k][3]));
                  a10 = _mm256_xor_si256(a10, _mm256_xor_si256(pr, gfmul256(v1, bcast_m64(&mp[k][4]))));
                  a11 = _mm256_xor_si256(a11, _mm256_xor_si256(pr, gfmul256(vs, bcast_m64(&mp[k][5])))); }
                { const __m256i pr = gfmul256(v0, bcast_m64(&mp[k][6]));
                  a20 = _mm256_xor_si256(a20, _mm256_xor_si256(pr, gfmul256(v1, bcast_m64(&mp[k][7]))));
                  a21 = _mm256_xor_si256(a21, _mm256_xor_si256(pr, gfmul256(vs, bcast_m64(&mp[k][8])))); }
                { const __m256i pr = gfmul256(v0, bcast_m64(&mp[k][9]));
                  a30 = _mm256_xor_si256(a30, _mm256_xor_si256(pr, gfmul256(v1, bcast_m64(&mp[k][10]))));
                  a31 = _mm256_xor_si256(a31, _mm256_xor_si256(pr, gfmul256(vs, bcast_m64(&mp[k][11])))); }
            }
            st256(d0 + o, a00); st256(d0 + half + o, a01);
            st256(d1 + o, a10); st256(d1 + half + o, a11);
            st256(d2 + o, a20); st256(d2 + half + o, a21);
            st256(d3 + o, a30); st256(d3 + half + o, a31);
        }
        if (do_eval) {
            const uint64_t* ep = emat;
            asm volatile("" : "+r"(ep));
            __m256i dl = (wire_or_null != nullptr) ? ld256(wire_or_null + o) : _mm256_setzero_si256();
            __m256i dh = (wire_or_null != nullptr) ? ld256(wire_or_null + half + o) : _mm256_setzero_si256();
            { const __m256i pr = gfmul256(a00, bcast_m64(&ep[0]));
              dl = _mm256_xor_si256(dl, _mm256_xor_si256(pr, gfmul256(a01, bcast_m64(&ep[1]))));
              dh = _mm256_xor_si256(dh, _mm256_xor_si256(pr, gfmul256(_mm256_xor_si256(a00, a01), bcast_m64(&ep[2])))); }
            { const __m256i pr = gfmul256(a10, bcast_m64(&ep[3]));
              dl = _mm256_xor_si256(dl, _mm256_xor_si256(pr, gfmul256(a11, bcast_m64(&ep[4]))));
              dh = _mm256_xor_si256(dh, _mm256_xor_si256(pr, gfmul256(_mm256_xor_si256(a10, a11), bcast_m64(&ep[5])))); }
            { const __m256i pr = gfmul256(a20, bcast_m64(&ep[6]));
              dl = _mm256_xor_si256(dl, _mm256_xor_si256(pr, gfmul256(a21, bcast_m64(&ep[7]))));
              dh = _mm256_xor_si256(dh, _mm256_xor_si256(pr, gfmul256(_mm256_xor_si256(a20, a21), bcast_m64(&ep[8])))); }
            { const __m256i pr = gfmul256(a30, bcast_m64(&ep[9]));
              dl = _mm256_xor_si256(dl, _mm256_xor_si256(pr, gfmul256(a31, bcast_m64(&ep[10]))));
              dh = _mm256_xor_si256(dh, _mm256_xor_si256(pr, gfmul256(_mm256_xor_si256(a30, a31), bcast_m64(&ep[11])))); }
            st256(dst + o, dl); st256(dst + half + o, dh);
        }
    }
}

static SERVAL_NOINLINE void v3_patch_eval_gf16_64b_avx2_gfni_core(
    uint8_t* SERVAL_RESTRICT dst,
    const uint8_t* wire_or_null,
    uint8_t* SERVAL_RESTRICT mom_base,
    const uint8_t* const* SERVAL_RESTRICT srcs,
    uint8_t* const* SERVAL_RESTRICT b0p,
    uint8_t* const* SERVAL_RESTRICT b1p,
    uint8_t* const* SERVAL_RESTRICT b2p,
    const uint64_t (* SERVAL_RESTRICT pmat)[12],
    const uint16_t* SERVAL_RESTRICT patch_yp4,
    uint32_t sh02_nn_mask,
    uint32_t sh1_nn_mask,
    bool no_crt_patch,
    uint32_t patch_cnt,
    const uint64_t* SERVAL_RESTRICT emat,
    const uint8_t* SERVAL_RESTRICT km,
    const uint8_t* const* SERVAL_RESTRICT p_act,
    const uint64_t* SERVAL_RESTRICT cmat,
    const uint8_t* SERVAL_RESTRICT c_act,
    uint32_t n_crt,
    size_t S) noexcept {
    auto ld256 = [](const uint8_t* ptr) noexcept -> __m256i { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)); };
    auto st256 = [](uint8_t* ptr, __m256i v) noexcept { _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), v); };
    auto bcast_m64 = [](const uint64_t* mp) noexcept -> __m256i { __m256i r; asm("vbroadcastsd %1, %0" : "=x"(r) : "m"(*mp)); return r; };
    auto gf8_mul_rt = [](uint8_t x, uint8_t y) noexcept -> uint8_t { return (x == 0u || y == 0u) ? 0u : kGf8Ce.exp[static_cast<uint32_t>(kGf8Ce.log[x]) + static_cast<uint32_t>(kGf8Ce.log[y])]; };

    const bool do_eval = (dst != nullptr);
    const size_t half = S >> 1u;
    const size_t o_vec_end = (half / 32u) * 32u;
    if (!no_crt_patch && patch_cnt > 0u) {
        v3_pair_crt_avx2_gfni_core(srcs, b0p, b1p, b2p, sh02_nn_mask, sh1_nn_mask, patch_cnt, S);
    }
    if (o_vec_end > 0u) {
        v3_patch_4mom_eval_32b_avx2_gfni(dst, wire_or_null, mom_base, srcs, pmat, patch_cnt, emat, do_eval, o_vec_end, S);
        if (do_eval && n_crt > 0u) {
            if (SERVAL_LIKELY(o_vec_end == half)) {
                const size_t vec_bytes = 2u * o_vec_end;
                size_t off = 0u;
                for (; off + 128u <= vec_bytes; off += 128u) {
                    __m256i d0 = ld256(dst + off),       d1 = ld256(dst + off + 32u);
                    __m256i d2 = ld256(dst + off + 64u), d3 = ld256(dst + off + 96u);
                    uint32_t i = 0u;
#if defined(__clang__)
                    _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
                    _Pragma("GCC unroll 1")
#endif
                    for (; i + 2u <= n_crt; i += 2u) {
                        if (i + 4u < n_crt) {
                            const uint8_t* const pf = p_act[i + 4u];
                            _mm_prefetch(reinterpret_cast<const char*>(pf + off), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(pf + off + 64u), _MM_HINT_T0);
                        }
                        const __m256i mc0 = bcast_m64(&cmat[i]);
                        const __m256i mc1 = bcast_m64(&cmat[i + 1u]);
                        const uint8_t* const p0 = p_act[i];
                        const uint8_t* const p1 = p_act[i + 1u];
                        d0 = _mm256_xor_si256(d0, _mm256_xor_si256(gfmul256(ld256(p0 + off), mc0),       gfmul256(ld256(p1 + off), mc1)));
                        d1 = _mm256_xor_si256(d1, _mm256_xor_si256(gfmul256(ld256(p0 + off + 32u), mc0), gfmul256(ld256(p1 + off + 32u), mc1)));
                        d2 = _mm256_xor_si256(d2, _mm256_xor_si256(gfmul256(ld256(p0 + off + 64u), mc0), gfmul256(ld256(p1 + off + 64u), mc1)));
                        d3 = _mm256_xor_si256(d3, _mm256_xor_si256(gfmul256(ld256(p0 + off + 96u), mc0), gfmul256(ld256(p1 + off + 96u), mc1)));
                    }
                    if (i < n_crt) {
                        const __m256i mc = bcast_m64(&cmat[i]);
                        const uint8_t* const p0 = p_act[i];
                        d0 = _mm256_xor_si256(d0, gfmul256(ld256(p0 + off), mc));
                        d1 = _mm256_xor_si256(d1, gfmul256(ld256(p0 + off + 32u), mc));
                        d2 = _mm256_xor_si256(d2, gfmul256(ld256(p0 + off + 64u), mc));
                        d3 = _mm256_xor_si256(d3, gfmul256(ld256(p0 + off + 96u), mc));
                    }
                    st256(dst + off, d0);       st256(dst + off + 32u, d1);
                    st256(dst + off + 64u, d2); st256(dst + off + 96u, d3);
                }
                for (; off < vec_bytes; off += 64u) {
                    __m256i d0 = ld256(dst + off), d1 = ld256(dst + off + 32u);
                    for (uint32_t i = 0u; i < n_crt; ++i) {
                        const __m256i mc = bcast_m64(&cmat[i]);
                        const uint8_t* const p0 = p_act[i];
                        d0 = _mm256_xor_si256(d0, gfmul256(ld256(p0 + off), mc));
                        d1 = _mm256_xor_si256(d1, gfmul256(ld256(p0 + off + 32u), mc));
                    }
                    st256(dst + off, d0); st256(dst + off + 32u, d1);
                }
            } else {
                for (size_t oy = 0u; oy < o_vec_end; oy += 32u) {
                    __m256i dl = ld256(dst + oy), dh = ld256(dst + half + oy);
                    for (uint32_t i = 0u; i < n_crt; ++i) {
                        const __m256i mc = bcast_m64(&cmat[i]);
                        const uint8_t* const p0 = p_act[i];
                        dl = _mm256_xor_si256(dl, gfmul256(ld256(p0 + oy), mc));
                        dh = _mm256_xor_si256(dh, gfmul256(ld256(p0 + half + oy), mc));
                    }
                    st256(dst + oy, dl); st256(dst + half + oy, dh);
                }
            }
        }
    }
    for (size_t o = o_vec_end; o < half; ++o) {
        asm volatile("" : "+r"(o));
        if (patch_cnt > 0u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t* const dj = mom_base + static_cast<size_t>(j) * S;
                uint8_t x0 = dj[o], x1 = dj[half + o];
                for (uint32_t k = 0u; k < patch_cnt; ++k) {
                    const uint16_t yv = patch_yp4[4u * k + j];
                    const uint8_t b0 = static_cast<uint8_t>(yv & 0xFFu), b1 = static_cast<uint8_t>(yv >> 8u);
                    const uint8_t r0 = srcs[k][o], r1 = srcs[k][half + o], rs = static_cast<uint8_t>(r0 ^ r1);
                    const uint8_t m = gf8_mul_rt(r0, b0);
                    x0 ^= static_cast<uint8_t>(m ^ gf8_mul_rt(r1, kAlpha.a20[b1]));
                    x1 ^= static_cast<uint8_t>(m ^ gf8_mul_rt(rs, static_cast<uint8_t>(b0 ^ b1)));
                }
                dj[o] = x0; dj[half + o] = x1;
            }
        }
        if (do_eval) {
            uint8_t alo = (wire_or_null != nullptr) ? wire_or_null[o] : 0u;
            uint8_t ahi = (wire_or_null != nullptr) ? wire_or_null[half + o] : 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t* const mp = mom_base + static_cast<size_t>(j) * S;
                const uint8_t v0 = mp[o], v1 = mp[half + o];
                const uint8_t m = gf8_mul_rt(v0, km[3u * j + 0u]);
                alo ^= static_cast<uint8_t>(m ^ gf8_mul_rt(v1, km[3u * j + 1u]));
                ahi ^= static_cast<uint8_t>(m ^ gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), km[3u * j + 2u]));
            }
            for (uint32_t i = 0u; i < n_crt; ++i) {
                alo ^= gf8_mul_rt(p_act[i][o], c_act[i]);
                ahi ^= gf8_mul_rt(p_act[i][half + o], c_act[i]);
            }
            dst[o] = alo; dst[half + o] = ahi;
        }
    }
}

SERVAL_NOINLINE void stream_v3_eval_cache_avx2_gfni(uint8_t* dst,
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
    if (patch_cnt > 64u) {
        stream_v3_patch_cache_batch_avx2_gfni(
            crt_base, mom_base, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes);
        patch_cnt = 0u;
    }

    const size_t S = coded_bytes;
    const size_t half = S >> 1u;
    const bool do_eval = (dst != nullptr);

    const bool no_crt_patch = (crt_base == nullptr) || (patch_s0 == nullptr && patch_s1 == nullptr && patch_s2 == nullptr);
    uint8_t* b0p[64];
    uint8_t* b1p[64];
    uint8_t* b2p[64];
    uint16_t patch_hi_or = 0u;
#if defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (uint32_t k = 0u; k < patch_cnt; ++k) {
        asm("" : "+r"(k));
        b0p[k] = (!no_crt_patch && patch_s0 != nullptr && patch_s0[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(patch_s0[k]) * S) : nullptr;
        b1p[k] = (!no_crt_patch && patch_s1 != nullptr && patch_s1[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(patch_s1[k]) * S) : nullptr;
        b2p[k] = (!no_crt_patch && patch_s2 != nullptr && patch_s2[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(patch_s2[k]) * S) : nullptr;
        patch_hi_or = static_cast<uint16_t>(patch_hi_or | patch_yp4[4u * k + 0u] | patch_yp4[4u * k + 1u] |
                                            patch_yp4[4u * k + 2u] | patch_yp4[4u * k + 3u]);
    }
    uint32_t sh02_nn_mask = 0u;
    uint32_t sh1_nn_mask = 0u;
    if (!no_crt_patch && patch_cnt >= 2u) {
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t k = 0u; k + 2u <= patch_cnt; k += 2u) {
            asm("" : "+r"(k));
            if (b0p[k] != nullptr && b0p[k] == b0p[k + 1u] &&
                b2p[k] != nullptr && b2p[k] == b2p[k + 1u] &&
                b1p[k] != nullptr && b1p[k + 1u] != nullptr && b1p[k] != b1p[k + 1u]) {
                sh02_nn_mask |= (UINT32_C(1) << (k >> 1u));
            } else if (b1p[k] != nullptr && b1p[k] == b1p[k + 1u] &&
                       b0p[k] != nullptr && b0p[k + 1u] != nullptr && b0p[k] != b0p[k + 1u] &&
                       b2p[k] != nullptr && b2p[k + 1u] != nullptr && b2p[k] != b2p[k + 1u]) {
                sh1_nn_mask |= (UINT32_C(1) << (k >> 1u));
            }
        }
    }
    const bool patch_gf8 = ((patch_hi_or >> 8u) == 0u);
    const bool eval_gf8 = do_eval && (((wm16[0] | wm16[1] | wm16[2] | wm16[3]) >> 8u) == 0u);

    // Unified single-pass fused 64B-strip GF(2^16) patch + eval when !patch_gf8 (e.g. W=1024+) or pure GF(2^16) eval!
    if (!patch_gf8 && patch_cnt > 0u && !eval_gf8 && mom_base != nullptr && (S & 1u) == 0u && half >= 32u && (!do_eval || crt_cnt <= 96u)) {
        uint64_t pmat_buf[64][12];
        uint64_t (*pmat)[12] = pmat_buf;
        asm volatile("" : "+r"(pmat) : : "memory");
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t k = 0u; k < patch_cnt; ++k) {
            asm("" : "+r"(k));
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t yv = patch_yp4[4u * k + j];
                const uint8_t b0 = static_cast<uint8_t>(yv & 0xFFu), b1 = static_cast<uint8_t>(yv >> 8u);
                pmat[k][3u * j + 0u] = kGf8Gfni.mul_mat[b0];
                pmat[k][3u * j + 1u] = kGf8Gfni.mul_mat[kAlpha.a20[b1]];
                pmat[k][3u * j + 2u] = kGf8Gfni.mul_mat[static_cast<uint8_t>(b0 ^ b1)];
            }
        }
        uint8_t km[12]{};
        uint64_t emat[12]{};
        const uint8_t* p_act[96];
        uint64_t cmat[96];
        uint8_t c_act[96];
        uint32_t n_crt = 0u;
        if (do_eval) {
#if defined(__clang__)
            _Pragma("clang loop vectorize(disable)")
#endif
            for (uint32_t j = 0u; j < 4u; ++j) {
                asm("" : "+r"(j));
                const uint8_t b0 = static_cast<uint8_t>(wm16[j] & 0xFFu), b1 = static_cast<uint8_t>(wm16[j] >> 8u);
                km[3u * j + 0u] = b0;
                km[3u * j + 1u] = kAlpha.a20[b1];
                km[3u * j + 2u] = static_cast<uint8_t>(b0 ^ b1);
                emat[3u * j + 0u] = kGf8Gfni.mul_mat[km[3u * j + 0u]];
                emat[3u * j + 1u] = kGf8Gfni.mul_mat[km[3u * j + 1u]];
                emat[3u * j + 2u] = kGf8Gfni.mul_mat[km[3u * j + 2u]];
            }
#if defined(__clang__)
            _Pragma("clang loop vectorize(disable)")
#endif
            for (uint32_t i = 0u; i < crt_cnt; ++i) {
                asm("" : "+r"(i));
                const uint8_t c = crt_coeffs[i];
                if (c != 0u) {
                    p_act[n_crt] = (crt_ptrs_or_null != nullptr) ? crt_ptrs_or_null[i] : (crt_base + static_cast<size_t>(i) * S);
                    cmat[n_crt] = kGf8Gfni.mul_mat[c];
                    c_act[n_crt] = c;
                    ++n_crt;
                }
            }
        }
        v3_patch_eval_gf16_64b_avx2_gfni_core(
            dst, wire_or_null, mom_base, patch_srcs, b0p, b1p, b2p, pmat, patch_yp4,
            sh02_nn_mask, sh1_nn_mask, no_crt_patch, patch_cnt,
            emat, km, p_act, cmat, c_act, n_crt, S);
        return;
    }

    if (patch_cnt > 0u) {
        if (patch_gf8 && mom_base != nullptr && S >= 32u) {
            v3_patch_gf8_avx2_gfni_core(mom_base, patch_srcs, b0p, b1p, b2p, patch_yp4, sh02_nn_mask, sh1_nn_mask, no_crt_patch, patch_cnt, S);
        } else {
            if (!no_crt_patch) {
                v3_pair_crt_avx2_gfni_core(patch_srcs, b0p, b1p, b2p, sh02_nn_mask, sh1_nn_mask, patch_cnt, S);
            }
            if (mom_base != nullptr) {
                uint8_t* const m_dsts[4] = {mom_base, mom_base + S, mom_base + 2u * S, mom_base + 3u * S};
                for (uint32_t k = 0u; k < patch_cnt; ++k) {
                    if (patch_gf8) {
                        const uint8_t c8[4] = {
                            static_cast<uint8_t>(patch_yp4[4u * k + 0u]), static_cast<uint8_t>(patch_yp4[4u * k + 1u]),
                            static_cast<uint8_t>(patch_yp4[4u * k + 2u]), static_cast<uint8_t>(patch_yp4[4u * k + 3u])};
                        stream_mul_add_gf8_1src_avx2_gfni(m_dsts, 4u, patch_srcs[k], c8, S, true);
                    } else {
                        stream_mul_add_gf16_1src_avx2_gfni(m_dsts, 4u, patch_srcs[k], patch_yp4 + 4u * k, S, true);
                    }
                }
            }
        }
    }

    if (!do_eval) return;

    const uint8_t* ptr_buf[96];
    const uint8_t* const* c_ptrs = crt_ptrs_or_null;
    if (c_ptrs == nullptr && crt_cnt > 0u) {
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t i = 0u; i < crt_cnt; ++i) {
            asm("" : "+r"(i));
            ptr_buf[i] = crt_base + static_cast<size_t>(i) * S;
        }
        c_ptrs = ptr_buf;
    }

    if (eval_gf8) {
        const uint8_t* all_ptrs[104];
        uint8_t all_c[104];
        uint32_t n_all = 0u;
        if (wire_or_null != nullptr) { all_ptrs[n_all] = wire_or_null; all_c[n_all] = 1u; ++n_all; }
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t j = 0u; j < 4u; ++j) {
            asm("" : "+r"(j));
            const uint8_t c8 = static_cast<uint8_t>(wm16[j] & 0xFFu);
            if (c8 != 0u) { all_ptrs[n_all] = mom_base + static_cast<size_t>(j) * S; all_c[n_all] = c8; ++n_all; }
        }
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t i = 0u; i < crt_cnt; ++i) {
            asm("" : "+r"(i));
            const uint8_t c8 = crt_coeffs[i];
            if (c8 != 0u) { all_ptrs[n_all] = c_ptrs[i]; all_c[n_all] = c8; ++n_all; }
        }
        stream_dot_gf8_1dst_avx2_gfni(dst, all_ptrs, all_c, n_all, S, false);
        return;
    }

    if (crt_cnt <= 96u) {
        const uint8_t* all_s[104];
        uint16_t all_c16[104];
        uint32_t na = 0u;
        if (wire_or_null != nullptr) { all_s[na] = wire_or_null; all_c16[na] = 1u; ++na; }
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t i = 0u; i < crt_cnt; ++i) {
            asm("" : "+r"(i));
            const uint8_t c8 = crt_coeffs[i];
            if (c8 != 0u) { all_s[na] = c_ptrs[i]; all_c16[na] = static_cast<uint16_t>(c8); ++na; }
        }
#if defined(__clang__)
        _Pragma("clang loop vectorize(disable)")
#endif
        for (uint32_t j = 0u; j < 4u; ++j) {
            asm("" : "+r"(j));
            if (wm16[j] != 0u) { all_s[na] = mom_base + static_cast<size_t>(j) * S; all_c16[na] = wm16[j]; ++na; }
        }
        stream_dot_gf16_1dst_avx2_gfni(dst, all_s, all_c16, na, S, false);
        return;
    }

    const uint8_t* m_srcs[5];
    uint16_t m_c16[5];
    uint32_t n_m = 0u;
    if (wire_or_null != nullptr) { m_srcs[n_m] = wire_or_null; m_c16[n_m] = 1u; ++n_m; }
#if defined(__clang__)
    _Pragma("clang loop vectorize(disable)")
#endif
    for (uint32_t j = 0u; j < 4u; ++j) {
        asm("" : "+r"(j));
        if (wm16[j] != 0u) { m_srcs[n_m] = mom_base + static_cast<size_t>(j) * S; m_c16[n_m] = wm16[j]; ++n_m; }
    }
    stream_dot_gf16_1dst_avx2_gfni(dst, m_srcs, m_c16, n_m, S, false);
    if (crt_cnt > 0u) {
        stream_dot_gf8_1dst_avx2_gfni(dst, c_ptrs, crt_coeffs, crt_cnt, S, true);
    }
}

void stream_v3_add_src_slide_avx2_gfni(uint8_t* raw_p,
                                       uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2,
                                       uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2,
                                       uint8_t* mom_base,
                                       const uint8_t* data,
                                       const uint16_t* ev_ypows4,
                                       const uint16_t* in_ypows4,
                                       size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    if (coded_bytes >= 32u &&
        (((ev_ypows4[0] | ev_ypows4[1] | ev_ypows4[2] | ev_ypows4[3] |
           in_ypows4[0] | in_ypows4[1] | in_ypows4[2] | in_ypows4[3]) >> 8u) == 0u)) {
        uint64_t me64[4], mi64[4];
        for (uint32_t j = 0u; j < 4u; ++j) {
            me64[j] = kGf8Gfni.mul_mat[ev_ypows4[j] & 0xFFu];
            mi64[j] = kGf8Gfni.mul_mat[in_ypows4[j] & 0xFFu];
        }
        const bool same0 = (ev_b0 == in_b0);
        const bool same1 = (ev_b1 == in_b1);
        const bool same2 = (ev_b2 == in_b2);
        uint8_t* const m0p = mom_base + 0u * coded_bytes;
        uint8_t* const m1p = mom_base + 1u * coded_bytes;
        uint8_t* const m2p = mom_base + 2u * coded_bytes;
        uint8_t* const m3p = mom_base + 3u * coded_bytes;
        size_t o = 0u;
        for (; o + 32u <= coded_bytes; o += 32u) {
            const __m256i vo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + o));
            const __m256i vn = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + o));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw_p + o), vn);
            const __m256i vd = _mm256_xor_si256(vo, vn);
            if (same0) { if (ev_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + o)), vd)); }
            else {
                if (ev_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + o)), vo));
                if (in_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b0 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b0 + o)), vn));
            }
            if (same1) { if (ev_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + o)), vd)); }
            else {
                if (ev_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + o)), vo));
                if (in_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b1 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b1 + o)), vn));
            }
            if (same2) { if (ev_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + o)), vd)); }
            else {
                if (ev_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + o)), vo));
                if (in_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b2 + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b2 + o)), vn));
            }
            const uint64_t* mep = me64;
            const uint64_t* mip = mi64;
#if defined(__GNUC__) || defined(__clang__)
            asm("" : "+r"(mep), "+r"(mip));
#endif
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0p + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0p + o)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[0]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[0]))))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1p + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1p + o)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[1]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[1]))))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2p + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2p + o)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[2]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[2]))))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3p + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3p + o)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[3]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[3]))))));
        }
        if (o < coded_bytes && coded_bytes >= 32u) {
            const size_t rem = coded_bytes - o;
            const size_t to = coded_bytes - 32u;
            const __m256i tm = tail_mask256(rem);
            const __m256i vo = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + to)), tm);
            const __m256i vn = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + to)), tm);
            std::memcpy(raw_p + o, data + o, rem);
            const __m256i vd = _mm256_xor_si256(vo, vn);
            if (same0) { if (ev_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + to)), vd)); }
            else {
                if (ev_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + to)), vo));
                if (in_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b0 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b0 + to)), vn));
            }
            if (same1) { if (ev_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + to)), vd)); }
            else {
                if (ev_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + to)), vo));
                if (in_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b1 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b1 + to)), vn));
            }
            if (same2) { if (ev_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + to)), vd)); }
            else {
                if (ev_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + to)), vo));
                if (in_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b2 + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b2 + to)), vn));
            }
            const uint64_t* mep = me64;
            const uint64_t* mip = mi64;
#if defined(__GNUC__) || defined(__clang__)
            asm("" : "+r"(mep), "+r"(mip));
#endif
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0p + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0p + to)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[0]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[0]))))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1p + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1p + to)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[1]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[1]))))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2p + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2p + to)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[2]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[2]))))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3p + to), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3p + to)), _mm256_xor_si256(gfmul256(vo, _mm256_set1_epi64x(static_cast<long long>(mep[3]))), gfmul256(vn, _mm256_set1_epi64x(static_cast<long long>(mip[3]))))));
            o = coded_bytes;
        }
        auto gf8_rt = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
            if (a == 0u || b == 0u) return 0u;
            return kGf8Ce.exp[static_cast<uint32_t>(kGf8Ce.log[a]) + static_cast<uint32_t>(kGf8Ce.log[b])];
        };
        for (; o < coded_bytes; ++o) {
            const uint8_t vo = raw_p[o], vn = data[o];
            raw_p[o] = vn;
            const uint8_t vd = static_cast<uint8_t>(vo ^ vn);
            if (same0) { if (ev_b0) ev_b0[o] ^= vd; } else { if (ev_b0) ev_b0[o] ^= vo; if (in_b0) in_b0[o] ^= vn; }
            if (same1) { if (ev_b1) ev_b1[o] ^= vd; } else { if (ev_b1) ev_b1[o] ^= vo; if (in_b1) in_b1[o] ^= vn; }
            if (same2) { if (ev_b2) ev_b2[o] ^= vd; } else { if (ev_b2) ev_b2[o] ^= vo; if (in_b2) in_b2[o] ^= vn; }
            m0p[o] ^= static_cast<uint8_t>(gf8_rt(vo, static_cast<uint8_t>(ev_ypows4[0])) ^ gf8_rt(vn, static_cast<uint8_t>(in_ypows4[0])));
            m1p[o] ^= static_cast<uint8_t>(gf8_rt(vo, static_cast<uint8_t>(ev_ypows4[1])) ^ gf8_rt(vn, static_cast<uint8_t>(in_ypows4[1])));
            m2p[o] ^= static_cast<uint8_t>(gf8_rt(vo, static_cast<uint8_t>(ev_ypows4[2])) ^ gf8_rt(vn, static_cast<uint8_t>(in_ypows4[2])));
            m3p[o] ^= static_cast<uint8_t>(gf8_rt(vo, static_cast<uint8_t>(ev_ypows4[3])) ^ gf8_rt(vn, static_cast<uint8_t>(in_ypows4[3])));
        }
        return;
    }
    const size_t half = coded_bytes >> 1u;
    if (half >= 32u && (coded_bytes & 1u) == 0u) {
        uint64_t em64[4][3], im64[4][3];
        for (uint32_t j = 0u; j < 4u; ++j) {
            asm("" : "+r"(j));
            const uint8_t eb0 = static_cast<uint8_t>(ev_ypows4[j] & 0xFFu), eb1 = static_cast<uint8_t>(ev_ypows4[j] >> 8u);
            const uint8_t ib0 = static_cast<uint8_t>(in_ypows4[j] & 0xFFu), ib1 = static_cast<uint8_t>(in_ypows4[j] >> 8u);
            em64[j][0] = kGf8Gfni.mul_mat[eb0];
            em64[j][1] = kGf8Gfni.mul_mat[kAlpha.a20[eb1]];
            em64[j][2] = kGf8Gfni.mul_mat[static_cast<uint8_t>(eb0 ^ eb1)];
            im64[j][0] = kGf8Gfni.mul_mat[ib0];
            im64[j][1] = kGf8Gfni.mul_mat[kAlpha.a20[ib1]];
            im64[j][2] = kGf8Gfni.mul_mat[static_cast<uint8_t>(ib0 ^ ib1)];
        }
        auto bcast_m64 = [](const uint64_t* mp) noexcept -> __m256i { __m256i r; asm("vbroadcastsd %1, %0" : "=x"(r) : "m"(*mp)); return r; };
        const bool same0 = (ev_b0 == in_b0);
        const bool same1 = (ev_b1 == in_b1);
        const bool same2 = (ev_b2 == in_b2);
        auto slide_32 = [&](size_t off, __m256i vo, __m256i vn) noexcept {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw_p + off), vn);
            const __m256i vd = _mm256_xor_si256(vo, vn);
            if (same0) { if (ev_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + off)), vd)); }
            else {
                if (ev_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + off)), vo));
                if (in_b0) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b0 + off)), vn));
            }
            if (same1) { if (ev_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + off)), vd)); }
            else {
                if (ev_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + off)), vo));
                if (in_b1) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b1 + off)), vn));
            }
            if (same2) { if (ev_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + off)), vd)); }
            else {
                if (ev_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + off)), vo));
                if (in_b2) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b2 + off)), vn));
            }
        };
        size_t o = 0u;
        for (; o + 32u <= half; o += 32u) {
            const __m256i o0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + o));
            const __m256i o1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + half + o));
            const __m256i n0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + o));
            const __m256i n1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + half + o));
            slide_32(o, o0, n0);
            slide_32(half + o, o1, n1);
            const __m256i os = _mm256_xor_si256(o0, o1);
            const __m256i ns = _mm256_xor_si256(n0, n1);
            for (uint32_t j = 0u; j < 4u; ++j) {
                asm("" : "+r"(j));
                uint8_t* const mp = mom_base + static_cast<size_t>(j) * coded_bytes;
                const __m256i m_sum = _mm256_xor_si256(gfmul256(o0, bcast_m64(&em64[j][0])),
                                                       gfmul256(n0, bcast_m64(&im64[j][0])));
                const __m256i d0 = _mm256_xor_si256(m_sum, _mm256_xor_si256(gfmul256(o1, bcast_m64(&em64[j][1])),
                                                                            gfmul256(n1, bcast_m64(&im64[j][1]))));
                const __m256i d1 = _mm256_xor_si256(m_sum, _mm256_xor_si256(gfmul256(os, bcast_m64(&em64[j][2])),
                                                                            gfmul256(ns, bcast_m64(&im64[j][2]))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(mp + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mp + o)), d0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(mp + half + o), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mp + half + o)), d1));
            }
        }
        auto gf8_rt = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
            if (a == 0u || b == 0u) return 0u;
            return kGf8Ce.exp[static_cast<uint32_t>(kGf8Ce.log[a]) + static_cast<uint32_t>(kGf8Ce.log[b])];
        };
        for (; o < half; ++o) {
            asm("" : "+r"(o));
            const uint8_t o0 = raw_p[o], o1 = raw_p[half + o];
            const uint8_t n0 = data[o],  n1 = data[half + o];
            raw_p[o] = n0; raw_p[half + o] = n1;
            const uint8_t d0b = static_cast<uint8_t>(o0 ^ n0), d1b = static_cast<uint8_t>(o1 ^ n1);
            if (same0) { if (ev_b0) { ev_b0[o] ^= d0b; ev_b0[half + o] ^= d1b; } }
            else { if (ev_b0) { ev_b0[o] ^= o0; ev_b0[half + o] ^= o1; } if (in_b0) { in_b0[o] ^= n0; in_b0[half + o] ^= n1; } }
            if (same1) { if (ev_b1) { ev_b1[o] ^= d0b; ev_b1[half + o] ^= d1b; } }
            else { if (ev_b1) { ev_b1[o] ^= o0; ev_b1[half + o] ^= o1; } if (in_b1) { in_b1[o] ^= n0; in_b1[half + o] ^= n1; } }
            if (same2) { if (ev_b2) { ev_b2[o] ^= d0b; ev_b2[half + o] ^= d1b; } }
            else { if (ev_b2) { ev_b2[o] ^= o0; ev_b2[half + o] ^= o1; } if (in_b2) { in_b2[o] ^= n0; in_b2[half + o] ^= n1; } }
            for (uint32_t j = 0u; j < 4u; ++j) {
                if ((ev_ypows4[j] | in_ypows4[j]) == 0u) continue;
                uint8_t* const mp = mom_base + static_cast<size_t>(j) * coded_bytes;
                const uint8_t eb0 = static_cast<uint8_t>(ev_ypows4[j] & 0xFFu), eb1 = static_cast<uint8_t>(ev_ypows4[j] >> 8u);
                const uint8_t ib0 = static_cast<uint8_t>(in_ypows4[j] & 0xFFu), ib1 = static_cast<uint8_t>(in_ypows4[j] >> 8u);
                const uint8_t me = gf8_rt(o0, eb0), mi = gf8_rt(n0, ib0);
                mp[o]        ^= static_cast<uint8_t>(me ^ gf8_rt(o1, kAlpha.a20[eb1]) ^ mi ^ gf8_rt(n1, kAlpha.a20[ib1]));
                mp[half + o] ^= static_cast<uint8_t>(me ^ gf8_rt(static_cast<uint8_t>(o0 ^ o1), static_cast<uint8_t>(eb0 ^ eb1)) ^
                                                     mi ^ gf8_rt(static_cast<uint8_t>(n0 ^ n1), static_cast<uint8_t>(ib0 ^ ib1)));
            }
        }
        return;
    }
    uint8_t* const mom_ptrs[4] = {
        mom_base,
        mom_base + coded_bytes,
        mom_base + 2u * coded_bytes,
        mom_base + 3u * coded_bytes,
    };
    stream_mul_add_gf16_1src_avx2_gfni(mom_ptrs, 4u, raw_p, ev_ypows4, coded_bytes, true);

    const bool same0 = (ev_b0 == in_b0);
    const bool same1 = (ev_b1 == in_b1);
    const bool same2 = (ev_b2 == in_b2);
    size_t off = 0u;
    for (; off + 32u <= coded_bytes; off += 32u) {
        const __m256i vo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + off));
        const __m256i vn = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + off));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw_p + off), vn);
        const __m256i vd = _mm256_xor_si256(vo, vn);
        if (same0) {
            if (ev_b0 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + off)), vd));
        } else {
            if (ev_b0 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b0 + off)), vo));
            if (in_b0 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b0 + off)), vn));
        }
        if (same1) {
            if (ev_b1 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + off)), vd));
        } else {
            if (ev_b1 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b1 + off)), vo));
            if (in_b1 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b1 + off)), vn));
        }
        if (same2) {
            if (ev_b2 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + off)), vd));
        } else {
            if (ev_b2 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(ev_b2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ev_b2 + off)), vo));
            if (in_b2 != nullptr) _mm256_storeu_si256(reinterpret_cast<__m256i*>(in_b2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_b2 + off)), vn));
        }
    }
    for (; off < coded_bytes; ++off) {
        const uint8_t vo = raw_p[off], vn = data[off];
        raw_p[off] = vn;
        const uint8_t vd = static_cast<uint8_t>(vo ^ vn);
        if (same0) { if (ev_b0 != nullptr) ev_b0[off] ^= vd; }
        else { if (ev_b0 != nullptr) ev_b0[off] ^= vo; if (in_b0 != nullptr) in_b0[off] ^= vn; }
        if (same1) { if (ev_b1 != nullptr) ev_b1[off] ^= vd; }
        else { if (ev_b1 != nullptr) ev_b1[off] ^= vo; if (in_b1 != nullptr) in_b1[off] ^= vn; }
        if (same2) { if (ev_b2 != nullptr) ev_b2[off] ^= vd; }
        else { if (ev_b2 != nullptr) ev_b2[off] ^= vo; if (in_b2 != nullptr) in_b2[off] ^= vn; }
    }

    stream_mul_add_gf16_1src_avx2_gfni(mom_ptrs, 4u, data, in_ypows4, coded_bytes, true);
}

void stream_v3_patch_cache_batch_avx2_gfni(uint8_t* crt_base,
                                           uint8_t* mom_base,
                                           const uint8_t* const* srcs,
                                           const uint16_t* slot0s,
                                           const uint16_t* slot1s,
                                           const uint16_t* slot2s,
                                           const uint16_t* ypows4_flat,
                                           uint32_t cnt,
                                           size_t coded_bytes) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    if (SERVAL_UNLIKELY(mom_base == nullptr)) {
        if (crt_base == nullptr) return;
        const uint16_t* const slots[3] = {slot0s, slot1s, slot2s};
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint8_t* const sp = srcs[k];
            for (uint32_t bi = 0u; bi < 3u; ++bi) {
                asm("" : "+r"(bi));
                if (slots[bi] && slots[bi][k] != 0xFFFFu) {
                    stream_xor_1dst_avx2_gfni(crt_base + static_cast<size_t>(slots[bi][k]) * coded_bytes, &sp, 1u, coded_bytes, true);
                }
            }
        }
        return;
    }
    const uint16_t dummy_wm[4] = {0u, 0u, 0u, 0u};
    for (uint32_t i0 = 0u; i0 < cnt; i0 += 64u) {
        const uint16_t* s0p = slot0s ? (slot0s + i0) : nullptr;
        const uint16_t* s1p = slot1s ? (slot1s + i0) : nullptr;
        const uint16_t* s2p = slot2s ? (slot2s + i0) : nullptr;
        asm("" : "+r"(s0p), "+r"(s1p), "+r"(s2p));
        const uint32_t sub = (cnt - i0 > 64u) ? 64u : (cnt - i0);
        stream_v3_eval_cache_avx2_gfni(
            nullptr, nullptr, crt_base, nullptr, nullptr, 0u, mom_base, dummy_wm,
            srcs + i0,
            s0p, s1p, s2p,
            ypows4_flat + 4u * i0, sub, coded_bytes, false);
    }
}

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
