// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2+GFNI v2_stream compute leaves:
//   - 64-byte planar GF(2^32) (T32) & GF(2^64) (T64) dot-products & 1-pkt scales
//   - Fused R4 / M2-DEC GF(2^8), GF(2^16), and GF(2^32) streaming packet kernels
// Strictly AVX2 + GFNI only (0 AVX-512/VAES/COMDAT/.init_array).

#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)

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

static CHEETAH_FORCE_INLINE __m128i bcast_mat128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kGf8Gfni.mul_mat[c]));
}

static CHEETAH_FORCE_INLINE __m256i bcast_mat256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kGf8Gfni.mul_mat[c]));
}

static CHEETAH_FORCE_INLINE __m128i gfmul128(__m128i a, __m128i m) noexcept {
    return _mm_gf2p8affine_epi64_epi8(a, m, 0);
}

static CHEETAH_FORCE_INLINE __m256i gfmul256(__m256i a, __m256i m) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(a, m, 0);
}

static CHEETAH_FORCE_INLINE __m128i iso128(__m128i v) noexcept {
    return _mm_gf2p8affine_epi64_epi8(v, _mm_set1_epi64x(static_cast<long long>(kPascalIso11B11D)), 0);
}

static CHEETAH_FORCE_INLINE __m256i iso256(__m256i v) noexcept {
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

consteval uint64_t gf64_mul_ce(uint64_t a, uint64_t b) noexcept {
    const uint32_t a0 = static_cast<uint32_t>(a);
    const uint32_t a1 = static_cast<uint32_t>(a >> 32u);
    const uint32_t b0 = static_cast<uint32_t>(b);
    const uint32_t b1 = static_cast<uint32_t>(b >> 32u);
    const uint32_t p0 = gf32_mul_ce(a0, b0);
    const uint32_t p1 = gf32_mul_ce(0x20000000u, gf32_mul_ce(a1, b1));
    const uint32_t p2 = gf32_mul_ce(a0 ^ a1, b0 ^ b1);
    return static_cast<uint64_t>(p0 ^ p1) | (static_cast<uint64_t>(p0 ^ p2) << 32u);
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

struct alignas(32) Tw64Entry {
    uint64_t q[4]{};
};

struct TinyTwiddleTables {
    Tw32Entry tw32[128]{};
    Tw64Entry tw64[128]{};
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

consteval uint64_t pack8_ce(const uint8_t b[16]) noexcept {
    uint64_t v = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(b[i]) << (8u * i);
    }
    return v;
}

consteval TinyTwiddleTables make_tiny_twiddles_ce() noexcept {
    TinyTwiddleTables tbl{};
    for (uint32_t z = 0u; z < 128u; ++z) {
        const uint32_t c32 = gf32_inv_ce(0x80000000u ^ z);
        tbl.tw32[z] = make_tw32_iso_ce(c32);

        const uint64_t c64 = gf64_inv_ce((uint64_t{1u} << 63u) ^ static_cast<uint64_t>(z));
        const uint32_t c0 = static_cast<uint32_t>(c64);
        const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
        const Tw32Entry twA = make_tw32_iso_ce(c0);
        const Tw32Entry twB = make_tw32_iso_ce(gf32_mul_ce(0x20000000u, c1));
        const Tw32Entry twS = make_tw32_iso_ce(c0 ^ c1);
        tbl.tw64[z].q[0] = pack8_ce(twA.k);
        tbl.tw64[z].q[1] = pack8_ce(twB.k);
        tbl.tw64[z].q[2] = pack8_ce(twS.k);
        tbl.tw64[z].q[3] = static_cast<uint64_t>(twA.k[8]) |
                           (static_cast<uint64_t>(twB.k[8]) << 8u) |
                           (static_cast<uint64_t>(twS.k[8]) << 16u);
    }
    return tbl;
}

static constexpr TinyTwiddleTables kTinyTw = make_tiny_twiddles_ce();

static_assert(gf8_mul_ce(0x20u, 0x20u) == 0x74u);
static_assert(gf32_mul_ce(0x80000000u ^ 42u, gf32_inv_ce(0x80000000u ^ 42u)) == 1u);
static_assert(gf64_mul_ce((uint64_t{1u} << 63u) ^ 127u,
                          gf64_inv_ce((uint64_t{1u} << 63u) ^ 127u)) == 1u);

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

static inline uint32_t avx2_gfni_gf32_mul_gamma(uint32_t x) noexcept {
    const uint16_t x0 = static_cast<uint16_t>(x & 0xFFFFu);
    const uint16_t x1 = static_cast<uint16_t>(x >> 16u);
    const uint16_t lo = avx2_gfni_gf16_mul_beta(avx2_gfni_gf16_mul_beta(x1));
    const uint16_t hi = avx2_gfni_gf16_mul_beta(static_cast<uint16_t>(x0 ^ x1));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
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

static inline Tw32Entry avx2_gfni_make_tw32_iso(uint32_t w) noexcept {
    const Tw32Entry raw = avx2_gfni_make_tw32(w);
    Tw32Entry e{};
    for (uint32_t i = 0u; i < 9u; ++i) {
        e.k[i] = kGf8Gfni.iso[raw.k[i]];
    }
    return e;
}

static inline uint64_t avx2_gfni_pack_tw8(const Tw32Entry& e) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, e.k, 8u);
    return v;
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

static inline void avx2_gfni_gf32_mac_2lanes_shuf(__m256i& p0, __m256i& p1,
                                                  __m256i& q0, __m256i& q1,
                                                  __m256i& r0, __m256i& r1,
                                                  __m256i v0, __m256i v1, __m256i v2, __m256i v3,
                                                  __m256i T) noexcept {
    const __m256i v_one = _mm256_set1_epi8(1);
    __m256i mk = _mm256_setzero_si256();
    {
        const __m256i c0 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c1 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c2 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i m = _mm256_gf2p8mul_epi8(v0, c0);
        p0 = _mm256_xor_si256(p0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v1, c1)));
        p1 = _mm256_xor_si256(p1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), c2)));
    }
    {
        const __m256i c3 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c4 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c5 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i m = _mm256_gf2p8mul_epi8(v2, c3);
        q0 = _mm256_xor_si256(q0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v3, c4)));
        q1 = _mm256_xor_si256(q1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), c5)));
    }
    {
        const __m256i c6 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c7 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c8 = _mm256_shuffle_epi8(T, mk);
        const __m256i u0 = _mm256_xor_si256(v0, v2);
        const __m256i u1 = _mm256_xor_si256(v1, v3);
        const __m256i m = _mm256_gf2p8mul_epi8(u0, c6);
        r0 = _mm256_xor_si256(r0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(u1, c7)));
        r1 = _mm256_xor_si256(r1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), c8)));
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

static CHEETAH_FORCE_INLINE void avx2_gfni_pack_gf64_1pkt_ymm(const uint8_t* src,
                                                              __m256i& v0, __m256i& v1,
                                                              __m256i& v2, __m256i& v3) noexcept {
    const __m128i a02 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0u)));
    const __m128i a13 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16u)));
    const __m128i b02 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32u)));
    const __m128i b13 = iso128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48u)));
    const __m128i s02 = _mm_xor_si128(a02, b02);
    const __m128i s13 = _mm_xor_si128(a13, b13);
    v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a02, b02)), s02, 1);
    v2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpackhi_epi64(a02, b02)),
                                 _mm_unpackhi_epi64(s02, s02), 1);
    v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a13, b13)), s13, 1);
    v3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpackhi_epi64(a13, b13)),
                                 _mm_unpackhi_epi64(s13, s13), 1);
}

// Zero-spill 3-lane YMM GF(2^64) 1-packet MAC into 4 YMM accumulators (y0..y3):
// T holds [twA[0..7], twB[0..7], twS[0..7], {twA[8], twB[8], twS[8], 0..}] (32B Tw64Entry).
static CHEETAH_FORCE_INLINE void avx2_gfni_gf64_mac_1pkt_3lane(
    __m256i& y0, __m256i& y1, __m256i& y2, __m256i& y3,
    const uint8_t* src,
    __m256i T) noexcept {
    __m256i v0, v1, v2, v3;
    avx2_gfni_pack_gf64_1pkt_ymm(src, v0, v1, v2, v3);

    const __m256i v_one = _mm256_set1_epi8(1);
    __m256i mk = _mm256_setr_epi32(0x00000000, 0x00000000, 0x08080808, 0x08080808,
                                   0x00000000, 0x00000000, 0x08080808, 0x08080808);
    {
        const __m256i m = _mm256_gf2p8mul_epi8(v0, _mm256_shuffle_epi8(T, mk));
        mk = _mm256_add_epi8(mk, v_one);
        const __m256i t0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v1, _mm256_shuffle_epi8(T, mk)));
        mk = _mm256_add_epi8(mk, v_one);
        const __m256i t1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), _mm256_shuffle_epi8(T, mk)));
        mk = _mm256_add_epi8(mk, v_one);
        y0 = _mm256_xor_si256(y0, t0);
        y2 = _mm256_xor_si256(y2, t0);
        y1 = _mm256_xor_si256(y1, t1);
        y3 = _mm256_xor_si256(y3, t1);
    }
    {
        const __m256i m = _mm256_gf2p8mul_epi8(v2, _mm256_shuffle_epi8(T, mk));
        mk = _mm256_add_epi8(mk, v_one);
        y0 = _mm256_xor_si256(y0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v3, _mm256_shuffle_epi8(T, mk))));
        mk = _mm256_add_epi8(mk, v_one);
        y1 = _mm256_xor_si256(y1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), _mm256_shuffle_epi8(T, mk))));
        mk = _mm256_add_epi8(mk, v_one);
    }
    {
        const __m256i u0 = _mm256_xor_si256(v0, v2);
        const __m256i u1 = _mm256_xor_si256(v1, v3);
        const __m256i m = _mm256_gf2p8mul_epi8(u0, _mm256_shuffle_epi8(T, mk));
        mk = _mm256_add_epi8(mk, v_one);
        y2 = _mm256_xor_si256(y2, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(u1, _mm256_shuffle_epi8(T, mk))));
        const __m256i k8 = _mm256_shuffle_epi8(
            _mm256_permute4x64_epi64(T, 0xFF),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.m_k8_3lane)));
        y3 = _mm256_xor_si256(y3, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), k8)));
    }
}

static CHEETAH_FORCE_INLINE void avx2_gfni_finish_gf64_3lane_ymm(uint8_t* dst,
                                                                 __m256i y0, __m256i y1,
                                                                 __m256i y2, __m256i y3,
                                                                 bool accumulate) noexcept {
    const __m128i y0_lo = _mm256_castsi256_si128(y0);
    const __m128i y2_lo = _mm256_castsi256_si128(y2);
    const __m128i y0_hi = _mm256_extracti128_si256(y0, 1);
    const __m128i y2_hi = _mm256_extracti128_si256(y2, 1);
    const __m128i p0_02 = _mm_unpacklo_epi64(y0_lo, y2_lo);
    const __m128i p1_02 = _mm_unpackhi_epi64(y0_lo, y2_lo);
    const __m128i p2_02 = _mm_unpacklo_epi64(y0_hi, y2_hi);
    const __m128i lo0 = iso128(_mm_xor_si128(p0_02, p1_02));
    const __m128i hi0 = iso128(_mm_xor_si128(p0_02, p2_02));

    const __m128i y1_lo = _mm256_castsi256_si128(y1);
    const __m128i y3_lo = _mm256_castsi256_si128(y3);
    const __m128i y1_hi = _mm256_extracti128_si256(y1, 1);
    const __m128i y3_hi = _mm256_extracti128_si256(y3, 1);
    const __m128i p0_13 = _mm_unpacklo_epi64(y1_lo, y3_lo);
    const __m128i p1_13 = _mm_unpackhi_epi64(y1_lo, y3_lo);
    const __m128i p2_13 = _mm_unpacklo_epi64(y1_hi, y3_hi);
    const __m128i lo1 = iso128(_mm_xor_si128(p0_13, p1_13));
    const __m128i hi1 = iso128(_mm_xor_si128(p0_13, p2_13));

    if (accumulate) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0u)), lo0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 16u)), lo1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 32u)), hi0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 48u)), hi1));
    } else {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u), lo0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u), lo1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u), hi0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u), hi1);
    }
}

static inline __m256i avx2_gfni_fold_d_ymm(const uint8_t* base_a,
                                           size_t stride_A,
                                           uint32_t d_lim,
                                           const __m256i c8_v[8],
                                           size_t off) noexcept {
    __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base_a + off));
    for (uint32_t k = 1u; k < d_lim; ++k) {
        const __m256i v = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base_a + static_cast<size_t>(k) * stride_A + off));
        acc = _mm256_xor_si256(acc, gfmul256(v, c8_v[k]));
    }
    return acc;
}

// 4-packet YMM GF(2^64) helpers with 4-YMM pure-SIMD 4x4 twiddle transpose (0 GPR vpinsrq!).
static inline void avx2_gfni_load_half_4x4(const uint8_t* const* srcs,
                                           size_t rem,
                                           size_t byte_off,
                                           __m256i& out0, __m256i& out1,
                                           __m256i& out2, __m256i& out3) noexcept {
    const __m256i z = _mm256_setzero_si256();
    const __m256i p0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + byte_off)));
    const __m256i p1 = (rem > 1u) ? iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[1] + byte_off))) : z;
    const __m256i p2 = (rem > 2u) ? iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[2] + byte_off))) : z;
    const __m256i p3 = (rem > 3u) ? iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[3] + byte_off))) : z;

    const __m256i u0 = _mm256_unpacklo_epi64(p0, p1);
    const __m256i u1 = _mm256_unpackhi_epi64(p0, p1);
    const __m256i u2 = _mm256_unpacklo_epi64(p2, p3);
    const __m256i u3 = _mm256_unpackhi_epi64(p2, p3);

    out0 = _mm256_permute2x128_si256(u0, u2, 0x20);
    out1 = _mm256_permute2x128_si256(u0, u2, 0x31);
    out2 = _mm256_permute2x128_si256(u1, u3, 0x20);
    out3 = _mm256_permute2x128_si256(u1, u3, 0x31);
}

static inline void avx2_gfni_load_half_4x4_full(const uint8_t* const* srcs,
                                                size_t byte_off,
                                                __m256i& out0, __m256i& out1,
                                                __m256i& out2, __m256i& out3) noexcept {
    const __m256i p0 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + byte_off)));
    const __m256i p1 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[1] + byte_off)));
    const __m256i p2 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[2] + byte_off)));
    const __m256i p3 = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[3] + byte_off)));

    const __m256i u0 = _mm256_unpacklo_epi64(p0, p1);
    const __m256i u1 = _mm256_unpackhi_epi64(p0, p1);
    const __m256i u2 = _mm256_unpacklo_epi64(p2, p3);
    const __m256i u3 = _mm256_unpackhi_epi64(p2, p3);

    out0 = _mm256_permute2x128_si256(u0, u2, 0x20);
    out1 = _mm256_permute2x128_si256(u0, u2, 0x31);
    out2 = _mm256_permute2x128_si256(u1, u3, 0x20);
    out3 = _mm256_permute2x128_si256(u1, u3, 0x31);
}

static inline void avx2_gfni_gf32_mac_4lanes_dual(__m256i& L0, __m256i& L1, __m256i& L2, __m256i& L3,
                                                  __m256i& H0, __m256i& H1, __m256i& H2, __m256i& H3,
                                                  __m256i v0, __m256i v1, __m256i v2, __m256i v3,
                                                  __m256i T, __m256i T8) noexcept {
    const __m256i m0 = _mm256_setr_epi32(0x00000000, 0x00000000, 0x08080808, 0x08080808,
                                         0x00000000, 0x00000000, 0x08080808, 0x08080808);
    const __m256i v_one = _mm256_set1_epi8(1);
    __m256i mk = m0;
    {
        const __m256i c0 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c1 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c2 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i m = _mm256_gf2p8mul_epi8(v0, c0);
        const __m256i t0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v1, c1));
        const __m256i t1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), c2));
        L0 = _mm256_xor_si256(L0, t0); L2 = _mm256_xor_si256(L2, t0);
        H0 = _mm256_xor_si256(H0, t0); H2 = _mm256_xor_si256(H2, t0);
        L1 = _mm256_xor_si256(L1, t1); L3 = _mm256_xor_si256(L3, t1);
        H1 = _mm256_xor_si256(H1, t1); H3 = _mm256_xor_si256(H3, t1);
    }
    {
        const __m256i c3 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c4 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c5 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i m = _mm256_gf2p8mul_epi8(v2, c3);
        const __m256i t0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v3, c4));
        const __m256i t1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), c5));
        L0 = _mm256_xor_si256(L0, t0); H0 = _mm256_xor_si256(H0, t0);
        L1 = _mm256_xor_si256(L1, t1); H1 = _mm256_xor_si256(H1, t1);
    }
    {
        const __m256i c6 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c7 = _mm256_shuffle_epi8(T, mk);
        const __m256i c8 = _mm256_shuffle_epi8(T8, m0);
        const __m256i u0 = _mm256_xor_si256(v0, v2);
        const __m256i u1 = _mm256_xor_si256(v1, v3);
        const __m256i m = _mm256_gf2p8mul_epi8(u0, c6);
        const __m256i t0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(u1, c7));
        const __m256i t1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), c8));
        L2 = _mm256_xor_si256(L2, t0); H2 = _mm256_xor_si256(H2, t0);
        L3 = _mm256_xor_si256(L3, t1); H3 = _mm256_xor_si256(H3, t1);
    }
}

static inline void avx2_gfni_gf32_mac_4lanes_one(__m256i& y0, __m256i& y1, __m256i& y2, __m256i& y3,
                                                 __m256i v0, __m256i v1, __m256i v2, __m256i v3,
                                                 __m256i T, __m256i T8,
                                                 int k8_idx) noexcept {
    const __m256i m0 = _mm256_setr_epi32(0x00000000, 0x00000000, 0x08080808, 0x08080808,
                                         0x00000000, 0x00000000, 0x08080808, 0x08080808);
    const __m256i v_one = _mm256_set1_epi8(1);
    __m256i mk = m0;
    {
        const __m256i c0 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c1 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c2 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i m = _mm256_gf2p8mul_epi8(v0, c0);
        const __m256i t0 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v1, c1));
        const __m256i t1 = _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), c2));
        y0 = _mm256_xor_si256(y0, t0); y2 = _mm256_xor_si256(y2, t0);
        y1 = _mm256_xor_si256(y1, t1); y3 = _mm256_xor_si256(y3, t1);
    }
    {
        const __m256i c3 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c4 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c5 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i m = _mm256_gf2p8mul_epi8(v2, c3);
        y0 = _mm256_xor_si256(y0, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(v3, c4)));
        y1 = _mm256_xor_si256(y1, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), c5)));
    }
    {
        const __m256i c6 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
        const __m256i c7 = _mm256_shuffle_epi8(T, mk);
        const __m256i mk8 = (k8_idx == 1)
                                ? _mm256_setr_epi32(0x01010101, 0x01010101, 0x09090909, 0x09090909,
                                                    0x01010101, 0x01010101, 0x09090909, 0x09090909)
                                : _mm256_setr_epi32(0x02020202, 0x02020202, 0x0A0A0A0A, 0x0A0A0A0A,
                                                    0x02020202, 0x02020202, 0x0A0A0A0A, 0x0A0A0A0A);
        const __m256i c8 = _mm256_shuffle_epi8(T8, mk8);
        const __m256i u0 = _mm256_xor_si256(v0, v2);
        const __m256i u1 = _mm256_xor_si256(v1, v3);
        const __m256i m = _mm256_gf2p8mul_epi8(u0, c6);
        y2 = _mm256_xor_si256(y2, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(u1, c7)));
        y3 = _mm256_xor_si256(y3, _mm256_xor_si256(m, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), c8)));
    }
}

static inline __m128i avx2_gfni_hxor_pair64(__m256i y_lo, __m256i y_hi) noexcept {
    const __m128i a = avx2_gfni_hxor_2x128(y_lo);
    const __m128i b = avx2_gfni_hxor_2x128(y_hi);
    return _mm_xor_si128(_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b));
}

static inline void avx2_gfni_finish_gf64_64b(uint8_t* dst,
                                             __m256i L0, __m256i L1, __m256i L2, __m256i L3,
                                             __m256i H0, __m256i H1, __m256i H2, __m256i H3,
                                             bool accumulate) noexcept {
    const __m128i x0 = iso128(avx2_gfni_hxor_pair64(L0, L2));
    const __m128i x1 = iso128(avx2_gfni_hxor_pair64(L1, L3));
    const __m128i x2 = iso128(avx2_gfni_hxor_pair64(H0, H2));
    const __m128i x3 = iso128(avx2_gfni_hxor_pair64(H1, H3));
    if (accumulate) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 0u)), x0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 16u)), x1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 32u)), x2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u),
                         _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 48u)), x3));
    } else {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u), x0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u), x1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32u), x2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 48u), x3);
    }
}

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

static SERVAL_NOINLINE void avx2_gfni_scale_gf64_general(uint8_t* dst,
                                                         const uint8_t* src,
                                                         uint64_t c64,
                                                         bool accumulate) noexcept {
    const uint32_t c0 = static_cast<uint32_t>(c64);
    const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
    const Tw32Entry twA = avx2_gfni_make_tw32_iso(c0);
    const Tw32Entry twB = avx2_gfni_make_tw32_iso(avx2_gfni_gf32_mul_gamma(c1));
    const Tw32Entry twS = avx2_gfni_make_tw32_iso(c0 ^ c1);
    const uint64_t q3 = static_cast<uint64_t>(twA.k[8]) |
                        (static_cast<uint64_t>(twB.k[8]) << 8u) |
                        (static_cast<uint64_t>(twS.k[8]) << 16u);
    const __m256i T = _mm256_set_epi64x(static_cast<long long>(q3),
                                        static_cast<long long>(avx2_gfni_pack_tw8(twS)),
                                        static_cast<long long>(avx2_gfni_pack_tw8(twB)),
                                        static_cast<long long>(avx2_gfni_pack_tw8(twA)));
    const __m256i z = _mm256_setzero_si256();
    __m256i y0 = z, y1 = z, y2 = z, y3 = z;
    avx2_gfni_gf64_mac_1pkt_3lane(y0, y1, y2, y3, src, T);
    avx2_gfni_finish_gf64_3lane_ymm(dst, y0, y1, y2, y3, accumulate);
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

void tiny_scale_gf64_64b_avx2_gfni(uint8_t* dst,
                                   const uint8_t* src,
                                   uint64_t c64,
                                   bool accumulate) noexcept {
    if (c64 == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (c64 == 1u) {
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
    // Exact factored shifted-Cauchy inverse fastpath: c64 == (1ULL << 63) ^ z (7 YMM vgf2p8affineqb!).
    if ((c64 & ~UINT64_C(0xFF)) == (UINT64_C(1) << 63u)) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32u));
        const __m256i vz = bcast_mat256(static_cast<uint8_t>(c64 & 0xFFu));
        const __m256i s = _mm256_xor_si256(a, b);

        const __m256i b_pair = _mm256_xor_si256(b, _mm256_shuffle_epi32(b, 0x4E));
        const __m256i ball_4 = _mm256_xor_si256(b_pair, _mm256_permute4x64_epi64(b_pair, 0x4E));
        const __m256i W0_lo = _mm256_unpacklo_epi64(_mm256_permute4x64_epi64(b_pair, 0x00), ball_4);
        const __m256i W1_lo = _mm256_unpacklo_epi64(_mm256_permute4x64_epi64(b_pair, 0xAA),
                                                    _mm256_permute4x64_epi64(b, 0x55));
        const __m256i W2_lo = _mm256_permute4x64_epi64(b, 0x8C);

        __m256i out_lo = _mm256_xor_si256(
            _mm256_xor_si256(
                gfmul256(a, vz),
                gfmul256(W0_lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k64_0_lo)))),
            _mm256_xor_si256(
                gfmul256(W1_lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k64_1_lo))),
                gfmul256(W2_lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k64_2_lo)))));

        const __m256i s3_4 = _mm256_permute4x64_epi64(s, 0xFF);
        const __m256i s_xor3 = _mm256_xor_si256(s, s3_4);
        const __m256i s_pair = _mm256_xor_si256(s, _mm256_shuffle_epi32(s, 0x4E));
        const __m256i sall_4 = _mm256_xor_si256(s_pair, _mm256_permute4x64_epi64(s_pair, 0x4E));
        const __m256i W0_hi = _mm256_blend_epi32(_mm256_permute4x64_epi64(s_xor3, 0x59), sall_4, 0xC0);

        __m256i out_hi = _mm256_xor_si256(
            _mm256_xor_si256(
                gfmul256(b, vz),
                gfmul256(W0_hi, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k64_0_hi)))),
            gfmul256(s3_4, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInvAvx2.k64_1_hi))));

        if (accumulate) {
            out_lo = _mm256_xor_si256(out_lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)));
            out_hi = _mm256_xor_si256(out_hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), out_lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), out_hi);
        return;
    }
    avx2_gfni_scale_gf64_general(dst, src, c64, accumulate);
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

    const __m256i z = _mm256_setzero_si256();
    __m256i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 2u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m256i a_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i])));
        const __m256i a_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + 32u)));
        __m256i b_lo = z, b_hi = z;
        if (rem > 1u) {
            b_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u])));
            b_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u] + 32u)));
        }

        const __m256i v0 = _mm256_permute2x128_si256(a_lo, b_lo, 0x20);
        const __m256i v2 = _mm256_permute2x128_si256(a_lo, b_lo, 0x31);
        const __m256i v1 = _mm256_permute2x128_si256(a_hi, b_hi, 0x20);
        const __m256i v3 = _mm256_permute2x128_si256(a_hi, b_hi, 0x31);

        const Tw32Entry tw0 = avx2_gfni_make_tw32_iso(coeffs[i]);
        const Tw32Entry tw1 = (rem > 1u) ? avx2_gfni_make_tw32_iso(coeffs[i + 1u]) : Tw32Entry{};
        const __m256i T = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tw0.k))),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw1.k)), 1);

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

    const __m256i z = _mm256_setzero_si256();
    const __m128i z128 = _mm_setzero_si128();
    __m256i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 2u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m256i a_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i])));
        const __m256i a_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + 32u)));
        __m256i b_lo = z, b_hi = z;
        if (rem > 1u) {
            b_lo = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u])));
            b_hi = iso256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i + 1u] + 32u)));
        }

        const __m256i v0 = _mm256_permute2x128_si256(a_lo, b_lo, 0x20);
        const __m256i v2 = _mm256_permute2x128_si256(a_lo, b_lo, 0x31);
        const __m256i v1 = _mm256_permute2x128_si256(a_hi, b_hi, 0x20);
        const __m256i v3 = _mm256_permute2x128_si256(a_hi, b_hi, 0x31);

        const __m128i e0 = _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i] & 127u].k));
        const __m128i e1 = (rem > 1u) ? _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i + 1u] & 127u].k)) : z128;
        const __m256i T = _mm256_inserti128_si256(_mm256_castsi128_si256(e0), e1, 1);

        avx2_gfni_gf32_mac_2lanes_shuf(p0, p1, q0, q1, r0, r1, v0, v1, v2, v3, T);
    }

    avx2_gfni_finish_gf32_64b(dst, p0, p1, q0, q1, r0, r1, accumulate);
}

void tiny_dot_gf64_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint64_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }
    if (cnt == 1u) {
        tiny_scale_gf64_64b_avx2_gfni(dst, srcs[0], coeffs[0], accumulate);
        return;
    }
    if (cnt == 2u) {
        if (srcs[1] == dst) {
            alignas(64) uint8_t tmp[64];
            tiny_scale_gf64_64b_avx2_gfni(tmp, srcs[0], coeffs[0], false);
            tiny_scale_gf64_64b_avx2_gfni(tmp, srcs[1], coeffs[1], true);
            if (accumulate) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + 32u)),
                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp + 32u))));
            } else {
                std::memcpy(dst, tmp, 64u);
            }
            return;
        }
        tiny_scale_gf64_64b_avx2_gfni(dst, srcs[0], coeffs[0], accumulate);
        tiny_scale_gf64_64b_avx2_gfni(dst, srcs[1], coeffs[1], true);
        return;
    }

    const __m256i z = _mm256_setzero_si256();
    __m256i y0 = z, y1 = z, y2 = z, y3 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); ++i) {
        const uint64_t c = coeffs[i];
        if (c == 0u) continue;
        const uint32_t c0 = static_cast<uint32_t>(c);
        const uint32_t c1 = static_cast<uint32_t>(c >> 32u);
        const Tw32Entry twA = avx2_gfni_make_tw32_iso(c0);
        const Tw32Entry twB = avx2_gfni_make_tw32_iso(avx2_gfni_gf32_mul_gamma(c1));
        const Tw32Entry twS = avx2_gfni_make_tw32_iso(c0 ^ c1);
        const uint64_t q3 = static_cast<uint64_t>(twA.k[8]) |
                            (static_cast<uint64_t>(twB.k[8]) << 8u) |
                            (static_cast<uint64_t>(twS.k[8]) << 16u);
        const __m256i T = _mm256_set_epi64x(static_cast<long long>(q3),
                                            static_cast<long long>(avx2_gfni_pack_tw8(twS)),
                                            static_cast<long long>(avx2_gfni_pack_tw8(twB)),
                                            static_cast<long long>(avx2_gfni_pack_tw8(twA)));
        avx2_gfni_gf64_mac_1pkt_3lane(y0, y1, y2, y3, srcs[i], T);
    }

    avx2_gfni_finish_gf64_3lane_ymm(dst, y0, y1, y2, y3, accumulate);
}

void tiny_dot_gf64_64b_indexed_avx2_gfni(uint8_t* dst,
                                         const uint8_t* const* srcs,
                                         const uint8_t* z_idx,
                                         uint32_t cnt,
                                         bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) std::memset(dst, 0, 64u);
        return;
    }

    const __m256i z = _mm256_setzero_si256();
    __m256i L0 = z, L1 = z, L2 = z, L3 = z;
    __m256i H0 = z, H1 = z, H2 = z, H3 = z;

    size_t i = 0u;
    const size_t n = static_cast<size_t>(cnt);
    for (; i + 4u <= n; i += 4u) {
        // 4-YMM pure-SIMD 4x4 twiddle transpose: 4 aligned 32B loads, 0 GPR vpinsrq!
        const __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[i] & 127u].q));
        const __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[i + 1u] & 127u].q));
        const __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[i + 2u] & 127u].q));
        const __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[i + 3u] & 127u].q));
        const __m256i u0 = _mm256_unpacklo_epi64(r0, r1);
        const __m256i u1 = _mm256_unpackhi_epi64(r0, r1);
        const __m256i u2 = _mm256_unpacklo_epi64(r2, r3);
        const __m256i u3 = _mm256_unpackhi_epi64(r2, r3);
        const __m256i TA = _mm256_permute2x128_si256(u0, u2, 0x20);
        const __m256i TS = _mm256_permute2x128_si256(u0, u2, 0x31);
        const __m256i TB = _mm256_permute2x128_si256(u1, u3, 0x20);
        const __m256i T8 = _mm256_permute2x128_si256(u1, u3, 0x31);

        __m256i a0, a1, a2, a3;
        avx2_gfni_load_half_4x4_full(srcs + i, 0u, a0, a1, a2, a3);
        avx2_gfni_gf32_mac_4lanes_dual(L0, L1, L2, L3, H0, H1, H2, H3, a0, a1, a2, a3, TA, T8);

        __m256i b0, b1, b2, b3;
        avx2_gfni_load_half_4x4_full(srcs + i, 32u, b0, b1, b2, b3);
        avx2_gfni_gf32_mac_4lanes_one(L0, L1, L2, L3, b0, b1, b2, b3, TB, T8, 1);

        a0 = _mm256_xor_si256(a0, b0);
        a1 = _mm256_xor_si256(a1, b1);
        a2 = _mm256_xor_si256(a2, b2);
        a3 = _mm256_xor_si256(a3, b3);
        avx2_gfni_gf32_mac_4lanes_one(H0, H1, H2, H3, a0, a1, a2, a3, TS, T8, 2);
    }
    if (i < n) {
        const size_t rem = n - i;
        const __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[i] & 127u].q));
        const __m256i r1 = (rem > 1u) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[i + 1u] & 127u].q)) : z;
        const __m256i r2 = (rem > 2u) ? _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[i + 2u] & 127u].q)) : z;
        const __m256i u0 = _mm256_unpacklo_epi64(r0, r1);
        const __m256i u1 = _mm256_unpackhi_epi64(r0, r1);
        const __m256i u2 = _mm256_unpacklo_epi64(r2, z);
        const __m256i u3 = _mm256_unpackhi_epi64(r2, z);
        const __m256i TA = _mm256_permute2x128_si256(u0, u2, 0x20);
        const __m256i TS = _mm256_permute2x128_si256(u0, u2, 0x31);
        const __m256i TB = _mm256_permute2x128_si256(u1, u3, 0x20);
        const __m256i T8 = _mm256_permute2x128_si256(u1, u3, 0x31);

        __m256i a0, a1, a2, a3;
        avx2_gfni_load_half_4x4(srcs + i, rem, 0u, a0, a1, a2, a3);
        avx2_gfni_gf32_mac_4lanes_dual(L0, L1, L2, L3, H0, H1, H2, H3, a0, a1, a2, a3, TA, T8);

        __m256i b0, b1, b2, b3;
        avx2_gfni_load_half_4x4(srcs + i, rem, 32u, b0, b1, b2, b3);
        avx2_gfni_gf32_mac_4lanes_one(L0, L1, L2, L3, b0, b1, b2, b3, TB, T8, 1);

        a0 = _mm256_xor_si256(a0, b0);
        a1 = _mm256_xor_si256(a1, b1);
        a2 = _mm256_xor_si256(a2, b2);
        a3 = _mm256_xor_si256(a3, b3);
        avx2_gfni_gf32_mac_4lanes_one(H0, H1, H2, H3, a0, a1, a2, a3, TS, T8, 2);
    }

    avx2_gfni_finish_gf64_64b(dst, L0, L1, L2, L3, H0, H1, H2, H3, accumulate);
}

// ============================================================================
// 2. Fused Streaming GF(2^16) Dot-Product (AVX2+GFNI, 64B register tiles!)
// ============================================================================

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

    size_t off = 0u;
    for (; off + 64u <= half; off += 64u) {
        __m256i a0_0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : _mm256_setzero_si256();
        __m256i a1_0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)) : _mm256_setzero_si256();
        __m256i a0_1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off + 32u)) : _mm256_setzero_si256();
        __m256i a1_1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off + 32u)) : _mm256_setzero_si256();

        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            const uint8_t* const s0 = srcs[i] + off;
            const uint8_t* const s1 = s0 + half;
            if (c == 1u) {
                a0_0 = _mm256_xor_si256(a0_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0)));
                a1_0 = _mm256_xor_si256(a1_0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1)));
                a0_1 = _mm256_xor_si256(a0_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + 32u)));
                a1_1 = _mm256_xor_si256(a1_1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + 32u)));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m256i vc0 = bcast_mat256(static_cast<uint8_t>(b0));
                const __m256i vc1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1]));
                const __m256i vcs = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));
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
        __m256i a0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)) : _mm256_setzero_si256();
        __m256i a1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)) : _mm256_setzero_si256();
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + off));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[i] + half + off));
            if (c == 1u) {
                a0 = _mm256_xor_si256(a0, v0);
                a1 = _mm256_xor_si256(a1, v1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m256i m = gfmul256(v0, bcast_mat256(static_cast<uint8_t>(b0)));
                a0 = _mm256_xor_si256(a0, _mm256_xor_si256(m, gfmul256(v1, bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1])))));
                a1 = _mm256_xor_si256(a1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), bcast_mat256(static_cast<uint8_t>(b0 ^ b1)))));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), a1);
    }

    for (; off < half; ++off) {
        uint8_t a0 = accumulate ? dst[off] : 0u;
        uint8_t a1 = accumulate ? dst_hi[off] : 0u;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            const uint8_t v0 = srcs[i][off];
            const uint8_t v1 = srcs[i][half + off];
            const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
            const uint8_t m = avx2_gfni_gf8_mul_rt(v0, b0);
            a0 = static_cast<uint8_t>(a0 ^ m ^ avx2_gfni_gf8_mul_rt(v1, kAlpha.a20[b1]));
            a1 = static_cast<uint8_t>(a1 ^ m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), static_cast<uint8_t>(b0 ^ b1)));
        }
        dst[off] = a0;
        dst_hi[off] = a1;
    }
}

// ============================================================================
// 3. Fused 1-Pass M2-DEC Cache Evaluator (AVX2+GFNI)
// ============================================================================

void stream_m2_eval_cache_avx2_gfni(uint8_t* dst,
                                    const uint8_t* cache_base,
                                    uint32_t A,
                                    uint32_t d,
                                    const uint8_t* c8_vec,
                                    const uint16_t* w16_vec,
                                    size_t coded_bytes) noexcept {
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
                srcs[i] = cache_base + static_cast<size_t>(a0 + i) * coded_bytes;
            }
            stream_dot_gf16_1dst_avx2_gfni(dst, srcs, w16_vec + a0, n, coded_bytes, a0 > 0u);
        }
        return;
    }

    const size_t half = coded_bytes >> 1u;
    const size_t stride_A = static_cast<size_t>(A) * coded_bytes;
    uint8_t* const dst_hi = dst + half;
    const uint32_t d_lim = (d < 8u) ? d : 8u;

    __m256i c8_v[8];
    c8_v[0] = bcast_mat256(static_cast<uint8_t>(1));
    for (uint32_t k = 1u; k < d_lim; ++k) {
        c8_v[k] = bcast_mat256(static_cast<uint8_t>(c8_vec[k]));
    }

    size_t off = 0u;
    for (; off + 32u <= half; off += 32u) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        for (uint32_t a = 0u; a < A; ++a) {
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * coded_bytes;
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const __m256i f0 = avx2_gfni_fold_d_ymm(base_a, stride_A, d_lim, c8_v, off);
            const __m256i f1 = avx2_gfni_fold_d_ymm(base_a, stride_A, d_lim, c8_v, half + off);
            if (w == 1u) {
                a0 = _mm256_xor_si256(a0, f0);
                a1 = _mm256_xor_si256(a1, f1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m256i m = gfmul256(f0, bcast_mat256(static_cast<uint8_t>(b0)));
                a0 = _mm256_xor_si256(a0, _mm256_xor_si256(m, gfmul256(f1, bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1])))));
                a1 = _mm256_xor_si256(a1, _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), bcast_mat256(static_cast<uint8_t>(b0 ^ b1)))));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off), a1);
    }

    for (; off < half; ++off) {
        uint8_t a0 = 0u, a1 = 0u;
        for (uint32_t a = 0u; a < A; ++a) {
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * coded_bytes;
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            uint8_t f0 = base_a[off];
            uint8_t f1 = base_a[half + off];
            for (uint32_t k = 1u; k < d_lim; ++k) {
                f0 = static_cast<uint8_t>(f0 ^ avx2_gfni_gf8_mul_rt(base_a[static_cast<size_t>(k) * stride_A + off], c8_vec[k]));
                f1 = static_cast<uint8_t>(f1 ^ avx2_gfni_gf8_mul_rt(base_a[static_cast<size_t>(k) * stride_A + half + off], c8_vec[k]));
            }
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            const uint8_t m = avx2_gfni_gf8_mul_rt(f0, b0);
            a0 = static_cast<uint8_t>(a0 ^ m ^ avx2_gfni_gf8_mul_rt(f1, kAlpha.a20[b1]));
            a1 = static_cast<uint8_t>(a1 ^ m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1), static_cast<uint8_t>(b0 ^ b1)));
        }
        dst[off] = a0;
        dst_hi[off] = a1;
    }
}

void stream_m2_eval_cache_cm_d5_avx2_gfni(uint8_t* dst,
                                          const uint8_t* cache_base,
                                          uint32_t A,
                                          const uint8_t* c8_vec,
                                          const uint16_t* w16_vec,
                                          size_t coded_bytes) noexcept {
    if (coded_bytes == 0u || A == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;
    const size_t s1 = coded_bytes;
    const size_t s2 = coded_bytes * 2u;
    const size_t s3 = coded_bytes * 3u;
    const size_t s4 = coded_bytes * 4u;
    const bool all_one = (c8_vec[1] == 1u && c8_vec[2] == 1u && c8_vec[3] == 1u && c8_vec[4] == 1u);

    const __m256i c8_1 = bcast_mat256(static_cast<uint8_t>(c8_vec[1]));
    const __m256i c8_2 = bcast_mat256(static_cast<uint8_t>(c8_vec[2]));
    const __m256i c8_3 = bcast_mat256(static_cast<uint8_t>(c8_vec[3]));
    const __m256i c8_4 = bcast_mat256(static_cast<uint8_t>(c8_vec[4]));

    bool dst_init = false;
    for (uint32_t a = 0u; a < A; ++a) {
        const uint16_t w = w16_vec[a];
        if (w == 0u) continue;
        const uint8_t* const p0 = cache_base + static_cast<size_t>(a * 5u) * coded_bytes;
        const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
        const __m256i vw0 = bcast_mat256(static_cast<uint8_t>(b0));
        const __m256i vw1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1]));
        const __m256i vws = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));

        size_t off = 0u;
        if (all_one) {
            if (!dst_init) {
                for (; off + 32u <= half; off += 32u) {
                    const uint8_t* const lo = p0 + off;
                    const uint8_t* const hi = lo + half;
                    const __m256i f0 = _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo)),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s1))),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s2)),
                                         _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s3)),
                                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s4)))));
                    const __m256i f1 = _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi)),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s1))),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s2)),
                                         _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s3)),
                                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s4)))));
                    const __m256i m = gfmul256(f0, vw0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                                        _mm256_xor_si256(m, gfmul256(f1, vw1a)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                                        _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws)));
                }
            } else {
                for (; off + 32u <= half; off += 32u) {
                    const uint8_t* const lo = p0 + off;
                    const uint8_t* const hi = lo + half;
                    const __m256i f0 = _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo)),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s1))),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s2)),
                                         _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s3)),
                                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo + s4)))));
                    const __m256i f1 = _mm256_xor_si256(
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi)),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s1))),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s2)),
                                         _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s3)),
                                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi + s4)))));
                    const __m256i m = gfmul256(f0, vw0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)),
                                         _mm256_xor_si256(m, gfmul256(f1, vw1a))));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)),
                                         _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws))));
                }
            }
        } else {
            if (!dst_init) {
                for (; off + 32u <= half; off += 32u) {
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
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                                        _mm256_xor_si256(m, gfmul256(f1, vw1a)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                                        _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws)));
                }
            } else {
                for (; off + 32u <= half; off += 32u) {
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
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off)),
                                         _mm256_xor_si256(m, gfmul256(f1, vw1a))));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_hi + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_hi + off)),
                                         _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(f0, f1), vws))));
                }
            }
        }
        for (; off < half; ++off) {
            uint8_t f0 = p0[off];
            uint8_t f1 = p0[half + off];
            for (uint32_t k = 1u; k < 5u; ++k) {
                f0 = static_cast<uint8_t>(f0 ^ avx2_gfni_gf8_mul_rt(p0[k * coded_bytes + off], c8_vec[k]));
                f1 = static_cast<uint8_t>(f1 ^ avx2_gfni_gf8_mul_rt(p0[k * coded_bytes + half + off], c8_vec[k]));
            }
            const uint8_t m = avx2_gfni_gf8_mul_rt(f0, b0);
            const uint8_t r0 = static_cast<uint8_t>(m ^ avx2_gfni_gf8_mul_rt(f1, kAlpha.a20[b1]));
            const uint8_t r1 = static_cast<uint8_t>(m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(f0 ^ f1), static_cast<uint8_t>(b0 ^ b1)));
            if (!dst_init) {
                dst[off] = r0;
                dst_hi[off] = r1;
            } else {
                dst[off] ^= r0;
                dst_hi[off] ^= r1;
            }
        }
        dst_init = true;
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
        uint8_t* const d1 = d0 + half;
        const uint8_t* const s0 = srcs[i];
        const uint8_t* const s1 = s0 + half;
        const uint16_t c = c16s[i];
        const bool is_init = (i < 64u) && (((init_mask >> i) & 1ULL) != 0u);

        if (c == 0u) {
            if (is_init) std::memset(d0, 0, coded_bytes);
            continue;
        }
        if (c == 1u) {
            if (is_init) {
                if (d0 != s0) std::memcpy(d0, s0, coded_bytes);
            } else {
                size_t off = 0u;
                for (; off + 32u <= coded_bytes; off += 32u) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + off)),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + off))));
                }
                for (; off < coded_bytes; ++off) d0[off] ^= s0[off];
            }
            continue;
        }

        const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
        const __m256i vc0 = bcast_mat256(static_cast<uint8_t>(b0));
        const __m256i vc1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1]));
        const __m256i vcs = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));

        size_t off = 0u;
        if (is_init) {
            for (; off + 32u <= half; off += 32u) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + off));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + off));
                const __m256i m = gfmul256(v0, vc0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + off), _mm256_xor_si256(m, gfmul256(v1, vc1a)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + off), _mm256_xor_si256(m, gfmul256(_mm256_xor_si256(v0, v1), vcs)));
            }
            for (; off < half; ++off) {
                const uint8_t v0 = s0[off], v1 = s1[off];
                const uint8_t m = avx2_gfni_gf8_mul_rt(v0, b0);
                d0[off] = static_cast<uint8_t>(m ^ avx2_gfni_gf8_mul_rt(v1, kAlpha.a20[b1]));
                d1[off] = static_cast<uint8_t>(m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), static_cast<uint8_t>(b0 ^ b1)));
            }
        } else {
            for (; off + 32u <= half; off += 32u) {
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
            for (; off < half; ++off) {
                const uint8_t v0 = s0[off], v1 = s1[off];
                const uint8_t m = avx2_gfni_gf8_mul_rt(v0, b0);
                d0[off] = static_cast<uint8_t>(d0[off] ^ m ^ avx2_gfni_gf8_mul_rt(v1, kAlpha.a20[b1]));
                d1[off] = static_cast<uint8_t>(d1[off] ^ m ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), static_cast<uint8_t>(b0 ^ b1)));
            }
        }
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

    __m256i vc[8];
    for (uint32_t h = 0u; h < d && h < 8u; ++h) {
        vc[h] = bcast_mat256(static_cast<uint8_t>(c8s[h]));
    }

    size_t off = 0u;
    for (; off + 32u <= coded_bytes; off += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        for (uint32_t h = 0u; h < d && h < 8u; ++h) {
            uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes + off;
            const __m256i prod = (c8s[h] == 1u) ? v : gfmul256(v, vc[h]);
            const bool init = ((init_mask >> h) & 1u) != 0u;
            const __m256i out = init ? prod
                                     : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bh)), prod);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(bh), out);
        }
    }
    for (; off < coded_bytes; ++off) {
        const uint8_t v = src[off];
        for (uint32_t h = 0u; h < d && h < 8u; ++h) {
            uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes + off;
            const uint8_t prod = (c8s[h] == 1u) ? v : avx2_gfni_gf8_mul_rt(v, c8s[h]);
            const bool init = ((init_mask >> h) & 1u) != 0u;
            *bh = init ? prod : static_cast<uint8_t>(*bh ^ prod);
        }
    }
}

// ============================================================================
// 6. Fused In-Place R4 Class Fold (AVX2+GFNI)
// ============================================================================

void stream_r4_fold_class_gf8_avx2_gfni(uint8_t* class_base,
                                        uint32_t d,
                                        const uint8_t* rho_pows,
                                        size_t coded_bytes) noexcept {
    if (d <= 1u || coded_bytes == 0u) return;
    if (d > 8u) d = 8u;

    if (d == 5u && ((rho_pows[1] ^ rho_pows[2] ^ rho_pows[3] ^ rho_pows[4]) == 1u)) {
        uint8_t* const b0 = class_base + 0u * coded_bytes;
        uint8_t* const b1 = class_base + 1u * coded_bytes;
        uint8_t* const b2 = class_base + 2u * coded_bytes;
        uint8_t* const b3 = class_base + 3u * coded_bytes;
        uint8_t* const b4 = class_base + 4u * coded_bytes;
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
            const __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off));
            const __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + off));
            const __m256i x4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b4 + off));
            const __m256i u1 = _mm256_xor_si256(x1, x4);
            const __m256i u2 = _mm256_xor_si256(x2, x3);
            const __m256i w = _mm256_xor_si256(u1, u2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b0 + off), _mm256_xor_si256(x0, w));
            const __m256i p0 = gfmul256(w, mA);
            const __m256i t1 = _mm256_xor_si256(
                _mm256_xor_si256(x0, gfmul256(w, mB)),
                gfmul256(_mm256_xor_si256(x3, x4), mA));
            const __m256i f1 = _mm256_xor_si256(_mm256_xor_si256(t1, x3), gfmul256(u1, mC));
            const __m256i f2 = _mm256_xor_si256(_mm256_xor_si256(t1, x4), gfmul256(u2, mD));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b1 + off), f1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b2 + off), f2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b3 + off), _mm256_xor_si256(_mm256_xor_si256(f2, p0), u1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(b4 + off), _mm256_xor_si256(_mm256_xor_si256(f1, p0), u2));
        }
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
        return;
    }

    if (d == 3u && ((rho_pows[1] ^ rho_pows[2]) == 1u)) {
        uint8_t* const b0 = class_base + 0u * coded_bytes;
        uint8_t* const b1 = class_base + 1u * coded_bytes;
        uint8_t* const b2 = class_base + 2u * coded_bytes;
        const __m256i r1 = bcast_mat256(static_cast<uint8_t>(rho_pows[1]));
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
        for (; off < coded_bytes; ++off) {
            const uint8_t x0 = b0[off], x1 = b1[off], x2 = b2[off];
            const uint8_t u = static_cast<uint8_t>(x1 ^ x2);
            const uint8_t f1 = static_cast<uint8_t>(x0 ^ x2 ^ avx2_gfni_gf8_mul_rt(u, rho_pows[1]));
            b0[off] = static_cast<uint8_t>(x0 ^ u);
            b1[off] = f1;
            b2[off] = static_cast<uint8_t>(f1 ^ u);
        }
        return;
    }

    __m256i rv[8];
    for (uint32_t k = 0u; k < d; ++k) {
        rv[k] = bcast_mat256(static_cast<uint8_t>(rho_pows[k]));
    }

    size_t off = 0u;
    for (; off + 32u <= coded_bytes; off += 32u) {
        __m256i x[8];
        for (uint32_t k = 0u; k < d; ++k) {
            x[k] = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(class_base + static_cast<size_t>(k) * coded_bytes + off));
        }
        for (uint32_t h = 0u; h < d; ++h) {
            __m256i fh = x[0];
            uint32_t hk = h;
            for (uint32_t k = 1u; k < d; ++k) {
                fh = _mm256_xor_si256(fh, (hk == 0u) ? x[k] : gfmul256(x[k], rv[hk]));
                hk += h;
                if (hk >= d) hk -= d;
            }
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(class_base + static_cast<size_t>(h) * coded_bytes + off), fh);
        }
    }
    for (; off < coded_bytes; ++off) {
        uint8_t x[8];
        for (uint32_t k = 0u; k < d; ++k) {
            x[k] = class_base[static_cast<size_t>(k) * coded_bytes + off];
        }
        for (uint32_t h = 0u; h < d; ++h) {
            uint8_t fh = x[0];
            uint32_t hk = h;
            for (uint32_t k = 1u; k < d; ++k) {
                fh = static_cast<uint8_t>(fh ^ ((hk == 0u) ? x[k] : avx2_gfni_gf8_mul_rt(x[k], rho_pows[hk])));
                hk += h;
                if (hk >= d) hk -= d;
            }
            class_base[static_cast<size_t>(h) * coded_bytes + off] = fh;
        }
    }
}

// ============================================================================
// 7. Fused 1-Pass Steady-State R4 add_source (AVX2+GFNI)
// ============================================================================

template <bool AccumEv>
static CHEETAH_FORCE_INLINE void stream_r4_add_src_fused_avx2_gfni_impl(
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

    const uint8_t z1 = z_s;
    const uint8_t z2 = avx2_gfni_gf8_mul_rt(z1, z1);
    const uint8_t z3 = avx2_gfni_gf8_mul_rt(z2, z1);
    const __m256i vz1 = bcast_mat256(static_cast<uint8_t>(z1));
    const __m256i vz2 = bcast_mat256(static_cast<uint8_t>(z2));
    const __m256i vz3 = bcast_mat256(static_cast<uint8_t>(z3));

    const uint8_t eb0 = static_cast<uint8_t>(ev_c16 & 0xFFu);
    const uint8_t eb1 = static_cast<uint8_t>(ev_c16 >> 8u);
    const __m256i ev0 = bcast_mat256(static_cast<uint8_t>(eb0));
    const __m256i ev1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[eb1]));
    const __m256i evs = bcast_mat256(static_cast<uint8_t>(eb0 ^ eb1));

    const uint8_t ib0 = static_cast<uint8_t>(in_c16 & 0xFFu);
    const uint8_t ib1 = static_cast<uint8_t>(in_c16 >> 8u);
    const __m256i in0 = bcast_mat256(static_cast<uint8_t>(ib0));
    const __m256i in1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[ib1]));
    const __m256i ins = bcast_mat256(static_cast<uint8_t>(ib0 ^ ib1));

    size_t off = 0u;
    for (; off + 32u <= half; off += 32u) {
        const size_t off_hi = half + off;
        const __m256i n0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + off));
        const __m256i n1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + off_hi));
        const __m256i o0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + off));
        const __m256i o1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw_p + off_hi));

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw_p + off), n0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(raw_p + off_hi), n1);

        {
            const __m256i mn = gfmul256(n0, in0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(new_delay + off), _mm256_xor_si256(mn, gfmul256(n1, in1a)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(new_delay + off_hi), _mm256_xor_si256(mn, gfmul256(_mm256_xor_si256(n0, n1), ins)));
        }
        {
            const __m256i mo = gfmul256(o0, ev0);
            const __m256i e0 = _mm256_xor_si256(mo, gfmul256(o1, ev1a));
            const __m256i e1 = _mm256_xor_si256(mo, gfmul256(_mm256_xor_si256(o0, o1), evs));
            if constexpr (AccumEv) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(old_delay + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(old_delay + off)), e0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(old_delay + off_hi),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(old_delay + off_hi)), e1));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(old_delay + off), e0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(old_delay + off_hi), e1);
            }
        }
        const __m256i d0 = _mm256_xor_si256(n0, o0);
        const __m256i d1 = _mm256_xor_si256(n1, o1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), d0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off_hi)), d1));
        if (z1 != 0u) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off)), gfmul256(d0, vz1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off_hi)), gfmul256(d1, vz1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off)), gfmul256(d0, vz2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off_hi)), gfmul256(d1, vz2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off)), gfmul256(d0, vz3)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off_hi)), gfmul256(d1, vz3)));
        }
    }
    for (; off < half; ++off) {
        const size_t off_hi = half + off;
        const uint8_t n0 = data[off], n1 = data[off_hi];
        const uint8_t o0 = raw_p[off], o1 = raw_p[off_hi];
        raw_p[off] = n0;
        raw_p[off_hi] = n1;
        const uint8_t mn = avx2_gfni_gf8_mul_rt(n0, ib0);
        new_delay[off] = static_cast<uint8_t>(mn ^ avx2_gfni_gf8_mul_rt(n1, kAlpha.a20[ib1]));
        new_delay[off_hi] = static_cast<uint8_t>(mn ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(n0 ^ n1), static_cast<uint8_t>(ib0 ^ ib1)));
        const uint8_t mo = avx2_gfni_gf8_mul_rt(o0, eb0);
        const uint8_t e0 = static_cast<uint8_t>(mo ^ avx2_gfni_gf8_mul_rt(o1, kAlpha.a20[eb1]));
        const uint8_t e1 = static_cast<uint8_t>(mo ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(o0 ^ o1), static_cast<uint8_t>(eb0 ^ eb1)));
        if constexpr (AccumEv) {
            old_delay[off] ^= e0;
            old_delay[off_hi] ^= e1;
        } else {
            old_delay[off] = e0;
            old_delay[off_hi] = e1;
        }
        const uint8_t d0 = static_cast<uint8_t>(n0 ^ o0), d1 = static_cast<uint8_t>(n1 ^ o1);
        m0[off] ^= d0; m0[off_hi] ^= d1;
        if (z1 != 0u) {
            m1[off] ^= avx2_gfni_gf8_mul_rt(d0, z1); m1[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z1);
            m2[off] ^= avx2_gfni_gf8_mul_rt(d0, z2); m2[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z2);
            m3[off] ^= avx2_gfni_gf8_mul_rt(d0, z3); m3[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z3);
        }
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
// 8. Fused 1-Pass Linear M2-DEC Cache Rebuild Chunk (AVX2+GFNI)
// ============================================================================

void stream_m2_rebuild_chunk_avx2_gfni(uint8_t* cache_base,
                                       uint8_t* mom_base,
                                       uint32_t m_mom,
                                       const uint8_t* const* srcs,
                                       const uint8_t* dst_bins,
                                       const uint16_t* c16s,
                                       const uint8_t* z8s,
                                       uint32_t cnt,
                                       size_t coded_bytes) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;

    if (m_mom == 4u) {
        uint8_t* const m0 = mom_base + 0u * coded_bytes;
        uint8_t* const m1 = mom_base + 1u * coded_bytes;
        uint8_t* const m2 = mom_base + 2u * coded_bytes;
        uint8_t* const m3 = mom_base + 3u * coded_bytes;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint8_t* const src = srcs[i];
            uint8_t* const bin0 = cache_base + static_cast<size_t>(dst_bins[i]) * coded_bytes;
            uint8_t* const bin1 = bin0 + half;
            const uint16_t c16 = c16s[i];
            const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
            const __m256i vc0 = bcast_mat256(static_cast<uint8_t>(b0));
            const __m256i vc1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1]));
            const __m256i vcs = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));

            const uint8_t z1 = z8s[i];
            const uint8_t z2 = avx2_gfni_gf8_mul_rt(z1, z1);
            const uint8_t z3 = avx2_gfni_gf8_mul_rt(z2, z1);
            const __m256i vz1 = bcast_mat256(static_cast<uint8_t>(z1));
            const __m256i vz2 = bcast_mat256(static_cast<uint8_t>(z2));
            const __m256i vz3 = bcast_mat256(static_cast<uint8_t>(z3));

            size_t off = 0u;
            for (; off + 32u <= half; off += 32u) {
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
            for (; off < half; ++off) {
                const size_t off_hi = half + off;
                const uint8_t s0 = src[off], s1 = src[off_hi];
                const uint8_t mc = avx2_gfni_gf8_mul_rt(s0, b0);
                bin0[off] = static_cast<uint8_t>(bin0[off] ^ mc ^ avx2_gfni_gf8_mul_rt(s1, kAlpha.a20[b1]));
                bin1[off] = static_cast<uint8_t>(bin1[off] ^ mc ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(s0 ^ s1), static_cast<uint8_t>(b0 ^ b1)));
                m0[off] ^= s0; m0[off_hi] ^= s1;
                if (z1 != 0u) {
                    m1[off] ^= avx2_gfni_gf8_mul_rt(s0, z1); m1[off_hi] ^= avx2_gfni_gf8_mul_rt(s1, z1);
                    m2[off] ^= avx2_gfni_gf8_mul_rt(s0, z2); m2[off_hi] ^= avx2_gfni_gf8_mul_rt(s1, z2);
                    m3[off] ^= avx2_gfni_gf8_mul_rt(s0, z3); m3[off_hi] ^= avx2_gfni_gf8_mul_rt(s1, z3);
                }
            }
        }
        return;
    }

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t* const src = srcs[i];
        uint8_t* const bin0 = cache_base + static_cast<size_t>(dst_bins[i]) * coded_bytes;
        uint8_t* const bin1 = bin0 + half;
        const uint16_t c16 = c16s[i];
        const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
        const __m256i vc0 = bcast_mat256(static_cast<uint8_t>(b0));
        const __m256i vc1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1]));
        const __m256i vcs = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));

        const uint8_t z1 = z8s[i];
        uint8_t zp_arr[6]{1u, 0u, 0u, 0u, 0u, 0u};
        __m256i vz[6];
        for (uint32_t k = 0u; k < m_mom && k < 6u; ++k) {
            if (k > 0u) zp_arr[k] = avx2_gfni_gf8_mul_rt(zp_arr[k - 1u], z1);
            vz[k] = bcast_mat256(static_cast<uint8_t>(zp_arr[k]));
        }

        size_t off = 0u;
        for (; off + 32u <= half; off += 32u) {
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

            if (m_mom > 0u) {
                uint8_t* const m0 = mom_base;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), s0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off_hi)), s1));
            }
            if (z1 != 0u) {
                for (uint32_t k = 1u; k < m_mom && k < 6u; ++k) {
                    uint8_t* const mk_p = mom_base + static_cast<size_t>(k) * coded_bytes;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mk_p + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mk_p + off)), gfmul256(s0, vz[k])));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(mk_p + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(mk_p + off_hi)), gfmul256(s1, vz[k])));
                }
            }
        }
        for (; off < half; ++off) {
            const size_t off_hi = half + off;
            const uint8_t s0 = src[off], s1 = src[off_hi];
            const uint8_t mc = avx2_gfni_gf8_mul_rt(s0, b0);
            bin0[off] = static_cast<uint8_t>(bin0[off] ^ mc ^ avx2_gfni_gf8_mul_rt(s1, kAlpha.a20[b1]));
            bin1[off] = static_cast<uint8_t>(bin1[off] ^ mc ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(s0 ^ s1), static_cast<uint8_t>(b0 ^ b1)));
            if (m_mom > 0u) {
                mom_base[off] ^= s0;
                mom_base[off_hi] ^= s1;
            }
            if (z1 != 0u) {
                for (uint32_t k = 1u; k < m_mom && k < 6u; ++k) {
                    uint8_t* const mk_p = mom_base + static_cast<size_t>(k) * coded_bytes;
                    mk_p[off] ^= avx2_gfni_gf8_mul_rt(s0, zp_arr[k]);
                    mk_p[off_hi] ^= avx2_gfni_gf8_mul_rt(s1, zp_arr[k]);
                }
            }
        }
    }
}

// ============================================================================
// 8b. Matched-Pair Unfolded & Folded d==5 M2-DEC Cache Patch Kernels (AVX2+GFNI)
// ============================================================================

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
                                             size_t coded_bytes) noexcept {
    if (pair_cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;

    uint8_t* const m0 = mom_base + 0u * coded_bytes;
    uint8_t* const m1 = mom_base + 1u * coded_bytes;
    uint8_t* const m2 = mom_base + 2u * coded_bytes;
    uint8_t* const m3 = mom_base + 3u * coded_bytes;

    for (uint32_t i = 0u; i < pair_cnt; ++i) {
        const uint8_t* const sa = srcs_a[i];
        const uint8_t* const sb = srcs_b[i];
        uint8_t* const ba0 = cache_base + static_cast<size_t>(dst_bins_a[i]) * coded_bytes;
        uint8_t* const ba1 = ba0 + half;
        uint8_t* const bb0 = cache_base + static_cast<size_t>(dst_bins_b[i]) * coded_bytes;
        uint8_t* const bb1 = bb0 + half;

        const uint16_t ca = c16s_a[i];
        const uint8_t ab0 = static_cast<uint8_t>(ca & 0xFFu);
        const uint8_t ab1 = static_cast<uint8_t>(ca >> 8u);
        const __m256i va0 = bcast_mat256(static_cast<uint8_t>(ab0));
        const __m256i va1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[ab1]));
        const __m256i vas = bcast_mat256(static_cast<uint8_t>(ab0 ^ ab1));

        const uint16_t cb = c16s_b[i];
        const uint8_t bb0c = static_cast<uint8_t>(cb & 0xFFu);
        const uint8_t bb1c = static_cast<uint8_t>(cb >> 8u);
        const __m256i vb0 = bcast_mat256(static_cast<uint8_t>(bb0c));
        const __m256i vb1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[bb1c]));
        const __m256i vbs = bcast_mat256(static_cast<uint8_t>(bb0c ^ bb1c));

        const uint8_t z1 = z8s[i];
        const uint8_t z2 = avx2_gfni_gf8_mul_rt(z1, z1);
        const uint8_t z3 = avx2_gfni_gf8_mul_rt(z2, z1);
        const __m256i vz1 = bcast_mat256(static_cast<uint8_t>(z1));
        const __m256i vz2 = bcast_mat256(static_cast<uint8_t>(z2));
        const __m256i vz3 = bcast_mat256(static_cast<uint8_t>(z3));

        size_t off = 0u;
        for (; off + 32u <= half; off += 32u) {
            const size_t off_hi = half + off;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + off));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + off_hi));
            {
                const __m256i ma = gfmul256(x0, va0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ba0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ba0 + off)),
                                     _mm256_xor_si256(ma, gfmul256(x1, va1a))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ba1 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ba1 + off)),
                                     _mm256_xor_si256(ma, gfmul256(_mm256_xor_si256(x0, x1), vas))));
            }
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + off));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + off_hi));
            {
                const __m256i mb = gfmul256(y0, vb0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bb0 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bb0 + off)),
                                     _mm256_xor_si256(mb, gfmul256(y1, vb1a))));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bb1 + off),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bb1 + off)),
                                     _mm256_xor_si256(mb, gfmul256(_mm256_xor_si256(y0, y1), vbs))));
            }
            const __m256i d0 = _mm256_xor_si256(x0, y0);
            const __m256i d1 = _mm256_xor_si256(x1, y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), d0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off_hi)), d1));
            if (z1 != 0u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off)), gfmul256(d0, vz1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off_hi)), gfmul256(d1, vz1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off)), gfmul256(d0, vz2)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off_hi)), gfmul256(d1, vz2)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off)), gfmul256(d0, vz3)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off_hi)), gfmul256(d1, vz3)));
            }
        }
        for (; off < half; ++off) {
            const size_t off_hi = half + off;
            const uint8_t x0 = sa[off], x1 = sa[off_hi];
            const uint8_t ma = avx2_gfni_gf8_mul_rt(x0, ab0);
            ba0[off] = static_cast<uint8_t>(ba0[off] ^ ma ^ avx2_gfni_gf8_mul_rt(x1, kAlpha.a20[ab1]));
            ba1[off] = static_cast<uint8_t>(ba1[off] ^ ma ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(x0 ^ x1), static_cast<uint8_t>(ab0 ^ ab1)));
            const uint8_t y0 = sb[off], y1 = sb[off_hi];
            const uint8_t mb = avx2_gfni_gf8_mul_rt(y0, bb0c);
            bb0[off] = static_cast<uint8_t>(bb0[off] ^ mb ^ avx2_gfni_gf8_mul_rt(y1, kAlpha.a20[bb1c]));
            bb1[off] = static_cast<uint8_t>(bb1[off] ^ mb ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(y0 ^ y1), static_cast<uint8_t>(bb0c ^ bb1c)));
            const uint8_t d0 = static_cast<uint8_t>(x0 ^ y0);
            const uint8_t d1 = static_cast<uint8_t>(x1 ^ y1);
            m0[off] ^= d0; m0[off_hi] ^= d1;
            if (z1 != 0u) {
                m1[off] ^= avx2_gfni_gf8_mul_rt(d0, z1); m1[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z1);
                m2[off] ^= avx2_gfni_gf8_mul_rt(d0, z2); m2[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z2);
                m3[off] ^= avx2_gfni_gf8_mul_rt(d0, z3); m3[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z3);
            }
        }
    }
}

static CHEETAH_FORCE_INLINE void avx2_gfni_folded5_add_32b(
    uint8_t* const cb, size_t S, size_t off, size_t off_hi,
    const __m256i t0, const __m256i t1, uint8_t k,
    const __m256i rc1, const __m256i rc2, const __m256i rc3, const __m256i rc4) noexcept {
    uint8_t* const c0 = cb;
    uint8_t* const c1 = cb + S;
    uint8_t* const c2 = cb + 2u * S;
    uint8_t* const c3 = cb + 3u * S;
    uint8_t* const c4 = cb + 4u * S;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off)), t0));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(c0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0 + off_hi)), t1));
    if (k == 0u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off)), t0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off_hi)), t1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off)), t0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off_hi)), t1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off)), t0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off_hi)), t1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off)), t0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off_hi)), t1));
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off)), gfmul256(t0, rc1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1 + off_hi)), gfmul256(t1, rc1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off)), gfmul256(t0, rc2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c2 + off_hi)), gfmul256(t1, rc2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off)), gfmul256(t0, rc3)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c3 + off_hi)), gfmul256(t1, rc3)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off)), gfmul256(t0, rc4)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(c4 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c4 + off_hi)), gfmul256(t1, rc4)));
    }
}

static CHEETAH_FORCE_INLINE void avx2_gfni_folded5_add_1b(
    uint8_t* const cb, size_t S, size_t off, size_t off_hi,
    uint8_t t0, uint8_t t1, uint8_t k,
    const uint8_t* rho_pows) noexcept {
    cb[off] ^= t0;
    cb[off_hi] ^= t1;
    if (k == 0u) {
        for (uint32_t h = 1u; h < 5u; ++h) {
            cb[h * S + off] ^= t0;
            cb[h * S + off_hi] ^= t1;
        }
    } else {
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
                                         size_t coded_bytes) noexcept {
    if (total_cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t* const m0 = mom_base + 0u * coded_bytes;
    uint8_t* const m1 = mom_base + 1u * coded_bytes;
    uint8_t* const m2 = mom_base + 2u * coded_bytes;
    uint8_t* const m3 = mom_base + 3u * coded_bytes;

    const uint32_t pair_end = pair_cnt * 2u;
    for (uint32_t i = 0u; i + 1u < pair_end && i + 1u < total_cnt; i += 2u) {
        const uint8_t* const sa = srcs[i];
        const uint8_t* const sb = srcs[i + 1u];
        uint8_t* const cba = cache_base + static_cast<size_t>(dst_as[i]) * 5u * coded_bytes;
        uint8_t* const cbb = cache_base + static_cast<size_t>(dst_as[i + 1u]) * 5u * coded_bytes;
        const uint8_t ka = dst_ks[i];
        const uint8_t kb = dst_ks[i + 1u];

        const uint16_t ca = c16s[i];
        const uint8_t a_b0 = static_cast<uint8_t>(ca & 0xFFu);
        const uint8_t a_b1 = static_cast<uint8_t>(ca >> 8u);
        const __m256i va0 = bcast_mat256(static_cast<uint8_t>(a_b0));
        const __m256i va1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[a_b1]));
        const __m256i vas = bcast_mat256(static_cast<uint8_t>(a_b0 ^ a_b1));

        const uint16_t cb_val = c16s[i + 1u];
        const uint8_t b_b0 = static_cast<uint8_t>(cb_val & 0xFFu);
        const uint8_t b_b1 = static_cast<uint8_t>(cb_val >> 8u);
        const __m256i vb0 = bcast_mat256(static_cast<uint8_t>(b_b0));
        const __m256i vb1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b_b1]));
        const __m256i vbs = bcast_mat256(static_cast<uint8_t>(b_b0 ^ b_b1));

        const __m256i rca1 = bcast_mat256(static_cast<uint8_t>(rho_pows[ka % 5u]));
        const __m256i rca2 = bcast_mat256(static_cast<uint8_t>(rho_pows[(2u * ka) % 5u]));
        const __m256i rca3 = bcast_mat256(static_cast<uint8_t>(rho_pows[(3u * ka) % 5u]));
        const __m256i rca4 = bcast_mat256(static_cast<uint8_t>(rho_pows[(4u * ka) % 5u]));

        const __m256i rcb1 = bcast_mat256(static_cast<uint8_t>(rho_pows[kb % 5u]));
        const __m256i rcb2 = bcast_mat256(static_cast<uint8_t>(rho_pows[(2u * kb) % 5u]));
        const __m256i rcb3 = bcast_mat256(static_cast<uint8_t>(rho_pows[(3u * kb) % 5u]));
        const __m256i rcb4 = bcast_mat256(static_cast<uint8_t>(rho_pows[(4u * kb) % 5u]));

        const uint8_t z1 = z8s[i];
        const uint8_t z2 = avx2_gfni_gf8_mul_rt(z1, z1);
        const uint8_t z3 = avx2_gfni_gf8_mul_rt(z2, z1);
        const __m256i vz1 = bcast_mat256(static_cast<uint8_t>(z1));
        const __m256i vz2 = bcast_mat256(static_cast<uint8_t>(z2));
        const __m256i vz3 = bcast_mat256(static_cast<uint8_t>(z3));

        size_t off = 0u;
        for (; off + 32u <= half; off += 32u) {
            const size_t off_hi = half + off;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + off));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sa + off_hi));
            {
                const __m256i mc = gfmul256(x0, va0);
                const __m256i t0 = _mm256_xor_si256(mc, gfmul256(x1, va1a));
                const __m256i t1 = _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(x0, x1), vas));
                avx2_gfni_folded5_add_32b(cba, coded_bytes, off, off_hi, t0, t1, ka, rca1, rca2, rca3, rca4);
            }
            const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + off));
            const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + off_hi));
            {
                const __m256i mc = gfmul256(y0, vb0);
                const __m256i t0 = _mm256_xor_si256(mc, gfmul256(y1, vb1a));
                const __m256i t1 = _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(y0, y1), vbs));
                avx2_gfni_folded5_add_32b(cbb, coded_bytes, off, off_hi, t0, t1, kb, rcb1, rcb2, rcb3, rcb4);
            }
            const __m256i d0 = _mm256_xor_si256(x0, y0);
            const __m256i d1 = _mm256_xor_si256(x1, y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off)), d0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(m0 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m0 + off_hi)), d1));
            if (z1 != 0u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off)), gfmul256(d0, vz1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m1 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m1 + off_hi)), gfmul256(d1, vz1)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off)), gfmul256(d0, vz2)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m2 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m2 + off_hi)), gfmul256(d1, vz2)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off)), gfmul256(d0, vz3)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(m3 + off_hi), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m3 + off_hi)), gfmul256(d1, vz3)));
            }
        }
        for (; off < half; ++off) {
            const size_t off_hi = half + off;
            const uint8_t x0 = sa[off], x1 = sa[off_hi];
            {
                const uint8_t mc = avx2_gfni_gf8_mul_rt(x0, a_b0);
                const uint8_t t0 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(x1, kAlpha.a20[a_b1]));
                const uint8_t t1 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(x0 ^ x1), static_cast<uint8_t>(a_b0 ^ a_b1)));
                avx2_gfni_folded5_add_1b(cba, coded_bytes, off, off_hi, t0, t1, ka, rho_pows);
            }
            const uint8_t y0 = sb[off], y1 = sb[off_hi];
            {
                const uint8_t mc = avx2_gfni_gf8_mul_rt(y0, b_b0);
                const uint8_t t0 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(y1, kAlpha.a20[b_b1]));
                const uint8_t t1 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(y0 ^ y1), static_cast<uint8_t>(b_b0 ^ b_b1)));
                avx2_gfni_folded5_add_1b(cbb, coded_bytes, off, off_hi, t0, t1, kb, rho_pows);
            }
            const uint8_t d0 = static_cast<uint8_t>(x0 ^ y0);
            const uint8_t d1 = static_cast<uint8_t>(x1 ^ y1);
            m0[off] ^= d0; m0[off_hi] ^= d1;
            if (z1 != 0u) {
                m1[off] ^= avx2_gfni_gf8_mul_rt(d0, z1); m1[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z1);
                m2[off] ^= avx2_gfni_gf8_mul_rt(d0, z2); m2[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z2);
                m3[off] ^= avx2_gfni_gf8_mul_rt(d0, z3); m3[off_hi] ^= avx2_gfni_gf8_mul_rt(d1, z3);
            }
        }
    }

    for (uint32_t i = pair_end; i < total_cnt; ++i) {
        const uint8_t* const src = srcs[i];
        uint8_t* const cb = cache_base + static_cast<size_t>(dst_as[i]) * 5u * coded_bytes;
        const uint8_t k = dst_ks[i];
        const uint16_t c16 = c16s[i];
        const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
        const __m256i vc0 = bcast_mat256(static_cast<uint8_t>(b0));
        const __m256i vc1a = bcast_mat256(static_cast<uint8_t>(kAlpha.a20[b1]));
        const __m256i vcs = bcast_mat256(static_cast<uint8_t>(b0 ^ b1));

        const __m256i rc1 = bcast_mat256(static_cast<uint8_t>(rho_pows[k % 5u]));
        const __m256i rc2 = bcast_mat256(static_cast<uint8_t>(rho_pows[(2u * k) % 5u]));
        const __m256i rc3 = bcast_mat256(static_cast<uint8_t>(rho_pows[(3u * k) % 5u]));
        const __m256i rc4 = bcast_mat256(static_cast<uint8_t>(rho_pows[(4u * k) % 5u]));

        const uint8_t z1 = z8s[i];
        const uint8_t z2 = avx2_gfni_gf8_mul_rt(z1, z1);
        const uint8_t z3 = avx2_gfni_gf8_mul_rt(z2, z1);
        const __m256i vz1 = bcast_mat256(static_cast<uint8_t>(z1));
        const __m256i vz2 = bcast_mat256(static_cast<uint8_t>(z2));
        const __m256i vz3 = bcast_mat256(static_cast<uint8_t>(z3));

        size_t off = 0u;
        for (; off + 32u <= half; off += 32u) {
            const size_t off_hi = half + off;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off_hi));
            const __m256i mc = gfmul256(s0, vc0);
            const __m256i t0 = _mm256_xor_si256(mc, gfmul256(s1, vc1a));
            const __m256i t1 = _mm256_xor_si256(mc, gfmul256(_mm256_xor_si256(s0, s1), vcs));
            avx2_gfni_folded5_add_32b(cb, coded_bytes, off, off_hi, t0, t1, k, rc1, rc2, rc3, rc4);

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
        for (; off < half; ++off) {
            const size_t off_hi = half + off;
            const uint8_t s0 = src[off], s1 = src[off_hi];
            const uint8_t mc = avx2_gfni_gf8_mul_rt(s0, b0);
            const uint8_t t0 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(s1, kAlpha.a20[b1]));
            const uint8_t t1 = static_cast<uint8_t>(mc ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(s0 ^ s1), static_cast<uint8_t>(b0 ^ b1)));
            avx2_gfni_folded5_add_1b(cb, coded_bytes, off, off_hi, t0, t1, k, rho_pows);
            m0[off] ^= s0; m0[off_hi] ^= s1;
            if (z1 != 0u) {
                m1[off] ^= avx2_gfni_gf8_mul_rt(s0, z1); m1[off_hi] ^= avx2_gfni_gf8_mul_rt(s1, z1);
                m2[off] ^= avx2_gfni_gf8_mul_rt(s0, z2); m2[off_hi] ^= avx2_gfni_gf8_mul_rt(s1, z2);
                m3[off] ^= avx2_gfni_gf8_mul_rt(s0, z3); m3[off_hi] ^= avx2_gfni_gf8_mul_rt(s1, z3);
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

    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    Tw32Entry tw_buf[32];

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            tw_buf[i] = avx2_gfni_make_tw32(coeffs[base + i]);
        }

        size_t off = 0u;
        for (; off + 32u <= q; off += 32u) {
            const __m256i z = _mm256_setzero_si256();
            __m256i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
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
#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
        if (off + 16u <= q) {
            const __m128i z128 = _mm_setzero_si128();
            __m128i p0 = z128, p1 = z128, q0 = z128, q1 = z128, r0 = z128, r1 = z128;
            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + q));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + q2));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + q3));
                {
                    const __m128i m = gfmul128(v0, bcast_mat128(static_cast<uint8_t>(tw.k[0])));
                    p0 = _mm_xor_si128(p0, _mm_xor_si128(m, gfmul128(v1, bcast_mat128(static_cast<uint8_t>(tw.k[1])))));
                    p1 = _mm_xor_si128(p1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(v0, v1), bcast_mat128(static_cast<uint8_t>(tw.k[2])))));
                }
                {
                    const __m128i m = gfmul128(v2, bcast_mat128(static_cast<uint8_t>(tw.k[3])));
                    q0 = _mm_xor_si128(q0, _mm_xor_si128(m, gfmul128(v3, bcast_mat128(static_cast<uint8_t>(tw.k[4])))));
                    q1 = _mm_xor_si128(q1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(v2, v3), bcast_mat128(static_cast<uint8_t>(tw.k[5])))));
                }
                {
                    const __m128i u0 = _mm_xor_si128(v0, v2);
                    const __m128i u1 = _mm_xor_si128(v1, v3);
                    const __m128i m = gfmul128(u0, bcast_mat128(static_cast<uint8_t>(tw.k[6])));
                    r0 = _mm_xor_si128(r0, _mm_xor_si128(m, gfmul128(u1, bcast_mat128(static_cast<uint8_t>(tw.k[7])))));
                    r1 = _mm_xor_si128(r1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(u0, u1), bcast_mat128(static_cast<uint8_t>(tw.k[8])))));
                }
            }
            const __m128i y0 = _mm_xor_si128(p0, q0);
            const __m128i y2 = _mm_xor_si128(p0, r0);
            const __m128i y1 = _mm_xor_si128(p1, q1);
            const __m128i y3 = _mm_xor_si128(p1, r1);
            if (acc_chunk) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off)), y0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + q + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + q + off)), y2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + q2 + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + q2 + off)), y1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + q3 + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + q3 + off)), y3));
            } else {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), y0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + q + off), y2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + q2 + off), y1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + q3 + off), y3);
            }
            off += 16u;
        }
#endif
        for (; off < q; ++off) {
            uint8_t p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u, r0 = 0u, r1 = 0u;
            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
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
                const __m256i mp = gfmul256(v0, bcast_mat256(static_cast<uint8_t>(tw.k[0])));
                const __m256i p0 = _mm256_xor_si256(mp, gfmul256(v1, bcast_mat256(static_cast<uint8_t>(tw.k[1]))));
                const __m256i p1 = _mm256_xor_si256(mp, gfmul256(_mm256_xor_si256(v0, v1), bcast_mat256(static_cast<uint8_t>(tw.k[2]))));

                const __m256i mq = gfmul256(v2, bcast_mat256(static_cast<uint8_t>(tw.k[3])));
                const __m256i q0 = _mm256_xor_si256(mq, gfmul256(v3, bcast_mat256(static_cast<uint8_t>(tw.k[4]))));
                const __m256i q1 = _mm256_xor_si256(mq, gfmul256(_mm256_xor_si256(v2, v3), bcast_mat256(static_cast<uint8_t>(tw.k[5]))));

                const __m256i u0 = _mm256_xor_si256(v0, v2);
                const __m256i u1 = _mm256_xor_si256(v1, v3);
                const __m256i mr = gfmul256(u0, bcast_mat256(static_cast<uint8_t>(tw.k[6])));
                const __m256i r0 = _mm256_xor_si256(mr, gfmul256(u1, bcast_mat256(static_cast<uint8_t>(tw.k[7]))));
                const __m256i r1 = _mm256_xor_si256(mr, gfmul256(_mm256_xor_si256(u0, u1), bcast_mat256(static_cast<uint8_t>(tw.k[8]))));

                const __m256i y0 = _mm256_xor_si256(p0, q0);
                const __m256i y2 = _mm256_xor_si256(p0, r0);
                const __m256i y1 = _mm256_xor_si256(p1, q1);
                const __m256i y3 = _mm256_xor_si256(p1, r1);
                if (accumulate) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp)), y0));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + q)), y2));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q2), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + q2)), y1));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q3), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + q3)), y3));
                } else {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp), y0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q), y2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q2), y1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + q3), y3);
                }
            }
        }
        for (; off < q; ++off) {
            const uint8_t v0 = src[off], v2 = src[q + off], v1 = src[q2 + off], v3 = src[q3 + off];
            const uint8_t u0 = static_cast<uint8_t>(v0 ^ v2), u1 = static_cast<uint8_t>(v1 ^ v3);
            for (uint32_t i = 0u; i < n; ++i) {
                uint8_t* const dp = dsts[base + i] + off;
                const uint32_t c = coeffs[base + i];
                if (c == 0u) {
                    if (!accumulate) {
                        dp[0] = 0u; dp[q] = 0u; dp[q2] = 0u; dp[q3] = 0u;
                    }
                    continue;
                }
                const Tw32Entry& tw = tw_buf[i];
                const uint8_t mp = avx2_gfni_gf8_mul_rt(v0, tw.k[0]);
                const uint8_t p0 = static_cast<uint8_t>(mp ^ avx2_gfni_gf8_mul_rt(v1, tw.k[1]));
                const uint8_t p1 = static_cast<uint8_t>(mp ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v0 ^ v1), tw.k[2]));
                const uint8_t mq = avx2_gfni_gf8_mul_rt(v2, tw.k[3]);
                const uint8_t q0 = static_cast<uint8_t>(mq ^ avx2_gfni_gf8_mul_rt(v3, tw.k[4]));
                const uint8_t q1 = static_cast<uint8_t>(mq ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(v2 ^ v3), tw.k[5]));
                const uint8_t mr = avx2_gfni_gf8_mul_rt(u0, tw.k[6]);
                const uint8_t r0 = static_cast<uint8_t>(mr ^ avx2_gfni_gf8_mul_rt(u1, tw.k[7]));
                const uint8_t r1 = static_cast<uint8_t>(mr ^ avx2_gfni_gf8_mul_rt(static_cast<uint8_t>(u0 ^ u1), tw.k[8]));
                const uint8_t y0 = static_cast<uint8_t>(p0 ^ q0);
                const uint8_t y2 = static_cast<uint8_t>(p0 ^ r0);
                const uint8_t y1 = static_cast<uint8_t>(p1 ^ q1);
                const uint8_t y3 = static_cast<uint8_t>(p1 ^ r1);
                if (accumulate) {
                    dp[0] ^= y0; dp[q] ^= y2; dp[q2] ^= y1; dp[q3] ^= y3;
                } else {
                    dp[0] = y0; dp[q] = y2; dp[q2] = y1; dp[q3] = y3;
                }
            }
        }
    }
}

#if defined(SERVAL_ENABLE_EXPERIMENTAL_V2) && SERVAL_ENABLE_EXPERIMENTAL_V2
// Self-reciprocal polynomial constant-sharing & loop-inverted register-resident parity leaves:
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>
void stream_uep_sr4_gf8_avx2_gfni(uint8_t* sr_cache, size_t slot_stride,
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

    const __m256i m38_256 = bcast_mat256(0x38u);
    const __m256i mCF_256 = bcast_mat256(0xCFu);
    size_t off = 0u;

    // 64 B paired-YMM schedule (<= 13/16 YMMs live -> 0 spills!)
    for (; off + 64u <= coded_bytes; off += 64u) {
        const __m256i z = _mm256_setzero_si256();
        __m256i r0a = z, r1a = z, r2a = z, r3a = z;
        __m256i r0b = z, r1b = z, r2b = z, r3b = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t* const sp = srcs[t] + off;
            {
                const __m256i fa = _mm256_xor_si256(r3a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
                const __m256i aa = gfmul256(fa, m38_256);
                const __m256i ba = gfmul256(fa, mCF_256);
                r3a = _mm256_xor_si256(r2a, aa);
                r2a = _mm256_xor_si256(r1a, ba);
                r1a = _mm256_xor_si256(r0a, aa);
                r0a = fa;
            }
            {
                const __m256i fb = _mm256_xor_si256(r3b, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32u)));
                const __m256i ab = gfmul256(fb, m38_256);
                const __m256i bb = gfmul256(fb, mCF_256);
                r3b = _mm256_xor_si256(r2b, ab);
                r2b = _mm256_xor_si256(r1b, bb);
                r1b = _mm256_xor_si256(r0b, ab);
                r0b = fb;
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), r0a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off + 32u), r0b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), r1a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off + 32u), r1b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), r2a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off + 32u), r2b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), r3a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off + 32u), r3b);
    }

    if (off + 32u <= coded_bytes) {
        const __m256i z = _mm256_setzero_si256();
        __m256i r0 = z, r1 = z, r2 = z, r3 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m256i f = _mm256_xor_si256(r3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[t] + off)));
            const __m256i a = gfmul256(f, m38_256);
            const __m256i b = gfmul256(f, mCF_256);
            r3 = _mm256_xor_si256(r2, a);
            r2 = _mm256_xor_si256(r1, b);
            r1 = _mm256_xor_si256(r0, a);
            r0 = f;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), r3);
        off += 32u;
    }

    if (off + 16u <= coded_bytes) {
        const __m128i m38_128 = bcast_mat128(0x38u);
        const __m128i mCF_128 = bcast_mat128(0xCFu);
        const __m128i z = _mm_setzero_si128();
        __m128i r0 = z, r1 = z, r2 = z, r3 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m128i f = _mm_xor_si128(r3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[t] + off)));
            const __m128i a = gfmul128(f, m38_128);
            const __m128i b = gfmul128(f, mCF_128);
            r3 = _mm_xor_si128(r2, a);
            r2 = _mm_xor_si128(r1, b);
            r1 = _mm_xor_si128(r0, a);
            r0 = f;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + off), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + off), r1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + off), r2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + off), r3);
        off += 16u;
    }

    for (; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r3 ^ srcs[t][off]);
            const uint8_t a = avx2_gfni_gf8_mul_rt(f, 0x38u);
            const uint8_t b = avx2_gfni_gf8_mul_rt(f, 0xCFu);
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

void stream_uep_sr6_gf8_avx2_gfni(uint8_t* sr_cache, size_t slot_stride,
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

    const __m256i m25_256 = bcast_mat256(0x25u);
    const __m256i m6C_256 = bcast_mat256(0x6Cu);
    const __m256i m8E_256 = bcast_mat256(0x8Eu);
    size_t off = 0u;

    // 32 B YMM schedule (<= 13/16 YMMs live -> 0 spills!)
    for (; off + 32u <= coded_bytes; off += 32u) {
        const __m256i z = _mm256_setzero_si256();
        __m256i r0 = z, r1 = z, r2 = z, r3 = z, r4 = z, r5 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m256i f = _mm256_xor_si256(r5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[t] + off)));
            const __m256i a = gfmul256(f, m25_256);
            const __m256i b = gfmul256(f, m6C_256);
            const __m256i c = gfmul256(f, m8E_256);
            r5 = _mm256_xor_si256(r4, a);
            r4 = _mm256_xor_si256(r3, b);
            r3 = _mm256_xor_si256(r2, c);
            r2 = _mm256_xor_si256(r1, b);
            r1 = _mm256_xor_si256(r0, a);
            r0 = f;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + off), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + off), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p2 + off), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p3 + off), r3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p4 + off), r4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p5 + off), r5);
    }

    if (off + 16u <= coded_bytes) {
        const __m128i m25_128 = bcast_mat128(0x25u);
        const __m128i m6C_128 = bcast_mat128(0x6Cu);
        const __m128i m8E_128 = bcast_mat128(0x8Eu);
        const __m128i z = _mm_setzero_si128();
        __m128i r0 = z, r1 = z, r2 = z, r3 = z, r4 = z, r5 = z;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const __m128i f = _mm_xor_si128(r5, _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[t] + off)));
            const __m128i a = gfmul128(f, m25_128);
            const __m128i b = gfmul128(f, m6C_128);
            const __m128i c = gfmul128(f, m8E_128);
            r5 = _mm_xor_si128(r4, a);
            r4 = _mm_xor_si128(r3, b);
            r3 = _mm_xor_si128(r2, c);
            r2 = _mm_xor_si128(r1, b);
            r1 = _mm_xor_si128(r0, a);
            r0 = f;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + off), r0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + off), r1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p2 + off), r2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p3 + off), r3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p4 + off), r4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p5 + off), r5);
        off += 16u;
    }

    for (; off < coded_bytes; ++off) {
        uint8_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, r4 = 0u, r5 = 0u;
        for (uint32_t t = 0u; t < cnt; ++t) {
            const uint8_t f = static_cast<uint8_t>(r5 ^ srcs[t][off]);
            const uint8_t a = avx2_gfni_gf8_mul_rt(f, 0x25u);
            const uint8_t b = avx2_gfni_gf8_mul_rt(f, 0x6Cu);
            const uint8_t c = avx2_gfni_gf8_mul_rt(f, 0x8Eu);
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

void stream_uep_dot_gf32_1dst_avx2_gfni(uint8_t* dst,
                                        const uint8_t* const* srcs,
                                        const uint32_t* coeffs,
                                        uint32_t cnt,
                                        size_t plane_stride,
                                        size_t q_simd,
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

    Tw32Entry tw_buf[32];
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            tw_buf[i] = avx2_gfni_make_tw32(coeffs[base + i]);
        }

        size_t off = 0u;
        for (; off + 32u <= q_simd; off += 32u) {
            const __m256i z = _mm256_setzero_si256();
            __m256i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + ps));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + ps2));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + ps3));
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
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps + off)), y2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps2 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps2 + off)), y1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps3 + off), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + ps3 + off)), y3));
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), y0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps + off), y2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps2 + off), y1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + ps3 + off), y3);
            }
        }
        if (off + 16u <= q_simd) {
            const __m128i z128 = _mm_setzero_si128();
            __m128i p0 = z128, p1 = z128, q0 = z128, q1 = z128, r0 = z128, r1 = z128;
            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + ps));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + ps2));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + ps3));
                {
                    const __m128i m = gfmul128(v0, bcast_mat128(static_cast<uint8_t>(tw.k[0])));
                    p0 = _mm_xor_si128(p0, _mm_xor_si128(m, gfmul128(v1, bcast_mat128(static_cast<uint8_t>(tw.k[1])))));
                    p1 = _mm_xor_si128(p1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(v0, v1), bcast_mat128(static_cast<uint8_t>(tw.k[2])))));
                }
                {
                    const __m128i m = gfmul128(v2, bcast_mat128(static_cast<uint8_t>(tw.k[3])));
                    q0 = _mm_xor_si128(q0, _mm_xor_si128(m, gfmul128(v3, bcast_mat128(static_cast<uint8_t>(tw.k[4])))));
                    q1 = _mm_xor_si128(q1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(v2, v3), bcast_mat128(static_cast<uint8_t>(tw.k[5])))));
                }
                {
                    const __m128i u0 = _mm_xor_si128(v0, v2);
                    const __m128i u1 = _mm_xor_si128(v1, v3);
                    const __m128i m = gfmul128(u0, bcast_mat128(static_cast<uint8_t>(tw.k[6])));
                    r0 = _mm_xor_si128(r0, _mm_xor_si128(m, gfmul128(u1, bcast_mat128(static_cast<uint8_t>(tw.k[7])))));
                    r1 = _mm_xor_si128(r1, _mm_xor_si128(m, gfmul128(_mm_xor_si128(u0, u1), bcast_mat128(static_cast<uint8_t>(tw.k[8])))));
                }
            }
            const __m128i y0 = _mm_xor_si128(p0, q0);
            const __m128i y2 = _mm_xor_si128(p0, r0);
            const __m128i y1 = _mm_xor_si128(p1, q1);
            const __m128i y3 = _mm_xor_si128(p1, r1);
            if (acc_chunk) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off)), y0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps + off)), y2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps2 + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps2 + off)), y1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps3 + off), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + ps3 + off)), y3));
            } else {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), y0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps + off), y2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps2 + off), y1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + ps3 + off), y3);
            }
            off += 16u;
        }
        for (; off < q_simd; ++off) {
            uint8_t p0 = 0u, p1 = 0u, q0 = 0u, q1 = 0u, r0 = 0u, r1 = 0u;
            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const uint8_t v0 = sp[0], v2 = sp[ps], v1 = sp[ps2], v3 = sp[ps3];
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
                dst[off] ^= y0; dst[ps + off] ^= y2; dst[ps2 + off] ^= y1; dst[ps3 + off] ^= y3;
            } else {
                dst[off] = y0; dst[ps + off] = y2; dst[ps2 + off] = y1; dst[ps3 + off] = y3;
            }
        }
    }
}
#endif

}  // namespace serval::v2::stream

#endif
