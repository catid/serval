// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX-512+GFNI v2_stream compute leaves:
//   - 64-byte planar GF(2^32) (T32) & GF(2^64) (T64) dot-products & 1-pkt scales
//   - Fused R4 / M2-DEC GF(2^8), GF(2^16), and GF(2^32) streaming packet kernels
// Strictly AVX-512F/BW/DQ/VL + GFNI only (0 VBMI/VAES/COMDAT/.init_array/ZMM spills).

#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)

namespace {

consteval uint8_t gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        if ((b & 1u) != 0u) p ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Bu;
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
        cur = gf8_mul_ce(cur, 0x03u);
    }
    t.exp[510] = t.exp[0];
    t.exp[511] = t.exp[1];
    return t;
}

static constexpr Gf8CeTables kGf8Ce = make_gf8_ce_tables();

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
    uint8_t a20[256]{};  // 0x20 * x in GF(2^8)
    uint8_t a6c[256]{};  // 0x20 * 0x20 * x = 0x6C * x in GF(2^8)
};

consteval AlphaMulTable make_alpha_table_ce() noexcept {
    AlphaMulTable t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.a20[x] = gf8_mul_ce(0x20u, static_cast<uint8_t>(x));
        t.a6c[x] = gf8_mul_ce(0x6Cu, static_cast<uint8_t>(x));
    }
    return t;
}

static constexpr AlphaMulTable kAlpha = make_alpha_table_ce();

struct alignas(16) Tw32Entry {
    uint8_t k[16];  // k[0..8] = 9 Karatsuba GF8 coeffs, k[9..15] = 0
};

struct alignas(32) Tw64Entry {
    uint64_t q[4]{};  // q[0]=twA[0..7], q[1]=twB[0..7], q[2]=twS[0..7], q[3]={twA[8],twB[8],twS[8],0..0}
};

struct TinyTwiddleTables {
    Tw32Entry tw32[128]{};
    Tw64Entry tw64[128]{};
};

consteval Tw32Entry make_tw32_ce(uint32_t w) noexcept {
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
    e.k[0] = a0;
    e.k[1] = gf8_mul_ce(0x20u, a1);
    e.k[2] = static_cast<uint8_t>(a0 ^ a1);
    e.k[3] = b0;
    e.k[4] = gf8_mul_ce(0x20u, b1);
    e.k[5] = static_cast<uint8_t>(b0 ^ b1);
    e.k[6] = c0;
    e.k[7] = gf8_mul_ce(0x20u, c1);
    e.k[8] = static_cast<uint8_t>(c0 ^ c1);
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
        tbl.tw32[z] = make_tw32_ce(c32);

        const uint64_t c64 = gf64_inv_ce((uint64_t{1u} << 63u) ^ static_cast<uint64_t>(z));
        const uint32_t c0 = static_cast<uint32_t>(c64);
        const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
        const Tw32Entry twA = make_tw32_ce(c0);
        const Tw32Entry twB = make_tw32_ce(gf32_mul_ce(0x20000000u, c1));
        const Tw32Entry twS = make_tw32_ce(c0 ^ c1);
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

static_assert(gf8_mul_ce(0x20u, 0x20u) == 0x6Cu);
static_assert(gf32_mul_ce(0x80000000u ^ 42u, gf32_inv_ce(0x80000000u ^ 42u)) == 1u);
static_assert(gf64_mul_ce((uint64_t{1u} << 63u) ^ 127u,
                          gf64_inv_ce((uint64_t{1u} << 63u) ^ 127u)) == 1u);

static inline uint8_t avx512_gfni_gf8_mul_rt(uint8_t a, uint8_t b) noexcept {
    const __m128i va = _mm_cvtsi32_si128(static_cast<int>(a));
    const __m128i vb = _mm_cvtsi32_si128(static_cast<int>(b));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(_mm_gf2p8mul_epi8(va, vb)));
}

static inline uint16_t avx512_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

static inline uint32_t avx512_gfni_gf32_mul_gamma(uint32_t x) noexcept {
    const uint16_t x0 = static_cast<uint16_t>(x & 0xFFFFu);
    const uint16_t x1 = static_cast<uint16_t>(x >> 16u);
    const uint16_t lo = avx512_gfni_gf16_mul_beta(avx512_gfni_gf16_mul_beta(x1));
    const uint16_t hi = avx512_gfni_gf16_mul_beta(static_cast<uint16_t>(x0 ^ x1));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

static inline Tw32Entry avx512_gfni_make_tw32(uint32_t w) noexcept {
    const uint16_t w0 = static_cast<uint16_t>(w & 0xFFFFu);
    const uint16_t w1 = static_cast<uint16_t>(w >> 16u);
    const uint16_t bw1 = avx512_gfni_gf16_mul_beta(w1);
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

static inline uint64_t avx512_gfni_pack_tw8(const Tw32Entry& e) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, e.k, 8u);
    return v;
}

static inline __m512i avx512_gfni_zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

static inline __mmask64 avx512_gfni_tail_mask(size_t rem) noexcept {
    return (rem >= 64u) ? static_cast<__mmask64>(~uint64_t{0u})
                        : static_cast<__mmask64>((uint64_t{1u} << rem) - 1u);
}

static inline __m128i avx512_gfni_hxor_lanes128(__m512i z) noexcept {
    const __m256i lo = _mm512_castsi512_si256(z);
    const __m256i hi = _mm512_extracti64x4_epi64(z, 1);
    const __m256i x = _mm256_xor_si256(lo, hi);
    return _mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
}

// 4-packet ZMM GF32 MAC where each 128-bit lane L of T holds Tw32Entry.k[0..8] for packet L.
static inline void avx512_gfni_gf32_mac_4lanes_shuf(__m512i& p0, __m512i& p1,
                                                    __m512i& q0, __m512i& q1,
                                                    __m512i& r0, __m512i& r1,
                                                    __m512i v0, __m512i v1, __m512i v2, __m512i v3,
                                                    __m512i T) noexcept {
    const __m512i v_one = _mm512_set1_epi8(1);
    __m512i mk = _mm512_setzero_si512();
    {
        const __m512i c0 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i c1 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i c2 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i m = _mm512_gf2p8mul_epi8(v0, c0);
        p0 = avx512_gfni_zmm_xor3(p0, m, _mm512_gf2p8mul_epi8(v1, c1));
        p1 = avx512_gfni_zmm_xor3(p1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), c2));
    }
    {
        const __m512i c3 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i c4 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i c5 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i m = _mm512_gf2p8mul_epi8(v2, c3);
        q0 = avx512_gfni_zmm_xor3(q0, m, _mm512_gf2p8mul_epi8(v3, c4));
        q1 = avx512_gfni_zmm_xor3(q1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), c5));
    }
    {
        const __m512i c6 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i c7 = _mm512_shuffle_epi8(T, mk); mk = _mm512_add_epi8(mk, v_one);
        const __m512i c8 = _mm512_shuffle_epi8(T, mk);
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i m = _mm512_gf2p8mul_epi8(u0, c6);
        r0 = avx512_gfni_zmm_xor3(r0, m, _mm512_gf2p8mul_epi8(u1, c7));
        r1 = avx512_gfni_zmm_xor3(r1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), c8));
    }
}

#if defined(__GNUC__) || defined(__clang__)
# define STREAM_AVX512_SCHED_BARRIER(...) asm volatile("" : __VA_ARGS__)
#else
# define STREAM_AVX512_SCHED_BARRIER(...) ((void)0)
#endif

alignas(64) static constexpr uint8_t kZero64[64]{};

struct alignas(64) ShiftedInvTables {
    uint8_t k32_0[64]{};
    uint8_t k32_1[64]{};
    uint8_t k64_0[64]{};
    uint8_t k64_1[64]{};
    uint8_t k64_2_lo[32]{};
};

consteval ShiftedInvTables make_shifted_inv_tables_ce() noexcept {
    ShiftedInvTables t{};
    constexpr uint8_t c32_0[4] = {0xBCu, 0xABu, 0xABu, 0x80u};
    constexpr uint8_t c32_1[4] = {0x00u, 0x00u, 0xBCu, 0x00u};
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        for (uint32_t b = 0u; b < 16u; ++b) {
            t.k32_0[lane * 16u + b] = c32_0[lane];
            t.k32_1[lane * 16u + b] = c32_1[lane];
        }
    }
    constexpr uint8_t c64_0[8] = {0x6Au, 0xBCu, 0xD6u, 0xABu, 0xBCu, 0xABu, 0xABu, 0x80u};
    constexpr uint8_t c64_1[8] = {0x85u, 0x6Au, 0xBCu, 0xD6u, 0x00u, 0x00u, 0xBCu, 0x00u};
    constexpr uint8_t c64_2[4] = {0x00u, 0x85u, 0x00u, 0xBCu};
    for (uint32_t lane = 0u; lane < 8u; ++lane) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            t.k64_0[lane * 8u + b] = c64_0[lane];
            t.k64_1[lane * 8u + b] = c64_1[lane];
        }
    }
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            t.k64_2_lo[lane * 8u + b] = c64_2[lane];
        }
    }
    return t;
}

static constexpr ShiftedInvTables kShiftedInv = make_shifted_inv_tables_ce();

// 8-packet ZMM GF32 MAC (dual-accum into 8 ZMMs L0..L3 & H0..H3 for Karatsuba P0).
static inline void avx512_gfni_gf32_mac_8lanes_dual(__m512i& L0, __m512i& L1, __m512i& L2, __m512i& L3,
                                                    __m512i& H0, __m512i& H1, __m512i& H2, __m512i& H3,
                                                    __m512i v0, __m512i v1, __m512i v2, __m512i v3,
                                                    __m512i T, __m512i T8) noexcept {
    const __m512i m0 = _mm512_set4_epi32(0x08080808, 0x08080808, 0x00000000, 0x00000000);
    const __m512i v_one = _mm512_set1_epi8(1);
    __m512i mk = m0;
    __m512i t0_a, t1_a;
    {
        const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_shuffle_epi8(T, mk));
        mk = _mm512_add_epi8(mk, v_one);
        t0_a = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(v1, _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
        t1_a = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
    }
    {
        const __m512i m = _mm512_gf2p8mul_epi8(v2, _mm512_shuffle_epi8(T, mk));
        mk = _mm512_add_epi8(mk, v_one);
        const __m512i t0 = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(v3, _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
        const __m512i t1 = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
        L0 = avx512_gfni_zmm_xor3(L0, t0_a, t0);
        H0 = avx512_gfni_zmm_xor3(H0, t0_a, t0);
        L1 = avx512_gfni_zmm_xor3(L1, t1_a, t1);
        H1 = avx512_gfni_zmm_xor3(H1, t1_a, t1);
    }
    {
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i m = _mm512_gf2p8mul_epi8(u0, _mm512_shuffle_epi8(T, mk));
        mk = _mm512_add_epi8(mk, v_one);
        const __m512i t0 = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(u1, _mm512_shuffle_epi8(T, mk)));
        const __m512i t1 = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_shuffle_epi8(T8, m0)));
        L2 = avx512_gfni_zmm_xor3(L2, t0_a, t0);
        H2 = avx512_gfni_zmm_xor3(H2, t0_a, t0);
        L3 = avx512_gfni_zmm_xor3(L3, t1_a, t1);
        H3 = avx512_gfni_zmm_xor3(H3, t1_a, t1);
    }
}

// 8-packet ZMM GF32 MAC (single-accum into 4 ZMMs y0..y3 for P1 or P2), k8_idx in {0, 1, 2}.
static inline void avx512_gfni_gf32_mac_8lanes_one(__m512i& y0, __m512i& y1, __m512i& y2, __m512i& y3,
                                                   __m512i v0, __m512i v1, __m512i v2, __m512i v3,
                                                   __m512i T, __m512i T8,
                                                   int k8_idx) noexcept {
    const __m512i v_one = _mm512_set1_epi8(1);
    __m512i mk = _mm512_set4_epi32(0x08080808, 0x08080808, 0x00000000, 0x00000000);
    {
        const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_shuffle_epi8(T, mk));
        mk = _mm512_add_epi8(mk, v_one);
        const __m512i t0 = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(v1, _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
        const __m512i t1 = _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
        y0 = _mm512_xor_si512(y0, t0); y2 = _mm512_xor_si512(y2, t0);
        y1 = _mm512_xor_si512(y1, t1); y3 = _mm512_xor_si512(y3, t1);
    }
    {
        const __m512i m = _mm512_gf2p8mul_epi8(v2, _mm512_shuffle_epi8(T, mk));
        mk = _mm512_add_epi8(mk, v_one);
        y0 = avx512_gfni_zmm_xor3(y0, m, _mm512_gf2p8mul_epi8(v3, _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
        y1 = avx512_gfni_zmm_xor3(y1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), _mm512_shuffle_epi8(T, mk)));
        mk = _mm512_add_epi8(mk, v_one);
    }
    {
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i m = _mm512_gf2p8mul_epi8(u0, _mm512_shuffle_epi8(T, mk));
        mk = _mm512_add_epi8(mk, v_one);
        y2 = avx512_gfni_zmm_xor3(y2, m, _mm512_gf2p8mul_epi8(u1, _mm512_shuffle_epi8(T, mk)));
        const __m512i mk8 = (k8_idx == 0)
                                ? _mm512_set4_epi32(0x08080808, 0x08080808, 0x00000000, 0x00000000)
                                : ((k8_idx == 1)
                                       ? _mm512_set4_epi32(0x09090909, 0x09090909, 0x01010101, 0x01010101)
                                       : _mm512_set4_epi32(0x0A0A0A0A, 0x0A0A0A0A, 0x02020202, 0x02020202));
        y3 = avx512_gfni_zmm_xor3(y3, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_shuffle_epi8(T8, mk8)));
    }
}

static inline __m128i avx512_gfni_hxor_pair64(__m512i z_lo, __m512i z_hi) noexcept {
    const __m128i a = avx512_gfni_hxor_lanes128(z_lo);
    const __m128i b = avx512_gfni_hxor_lanes128(z_hi);
    return _mm_xor_si128(_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b));
}

static inline void avx512_gfni_load_half_8x4_full(const uint8_t* const* srcs,
                                                  size_t byte_off,
                                                  __m512i& out0, __m512i& out1,
                                                  __m512i& out2, __m512i& out3) noexcept {
    __m512i u0, u1;
    {
        const __m512i z0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + byte_off))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[4] + byte_off)), 1);
        const __m512i z1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[1] + byte_off))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[5] + byte_off)), 1);
        u0 = _mm512_unpacklo_epi64(z0, z1);
        u1 = _mm512_unpackhi_epi64(z0, z1);
    }
    __m512i u2, u3;
    {
        const __m512i z2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[2] + byte_off))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[6] + byte_off)), 1);
        const __m512i z3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[3] + byte_off))),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[7] + byte_off)), 1);
        u2 = _mm512_unpacklo_epi64(z2, z3);
        u3 = _mm512_unpackhi_epi64(z2, z3);
    }
    // Output packet lane order is [p0, p1, p4, p5, p2, p3, p6, p7].
    out0 = _mm512_shuffle_i64x2(u0, u2, 0x88);  // off 0 / 32
    out1 = _mm512_shuffle_i64x2(u0, u2, 0xDD);  // off 16 / 48
    out2 = _mm512_shuffle_i64x2(u1, u3, 0x88);  // off 8 / 40
    out3 = _mm512_shuffle_i64x2(u1, u3, 0xDD);  // off 24 / 56
}

static inline void avx512_gfni_finish_gf64_64b(uint8_t* dst,
                                               __m512i L0, __m512i L1, __m512i L2, __m512i L3,
                                               __m512i H0, __m512i H1, __m512i H2, __m512i H3,
                                               bool accumulate) noexcept {
    // Pure-SIMD horizontal reduction: zero XMM->GPR->XMM round-trips!
    const __m128i x0 = avx512_gfni_hxor_pair64(L0, L2);  // [off 0,  off 8]
    const __m128i x1 = avx512_gfni_hxor_pair64(L1, L3);  // [off 16, off 24]
    const __m128i x2 = avx512_gfni_hxor_pair64(H0, H2);  // [off 32, off 40]
    const __m128i x3 = avx512_gfni_hxor_pair64(H1, H3);  // [off 48, off 56]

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

// Pack 1 64-byte packet into 4 YMM registers with 64-bit lanes [A, B, A^B, ?] for 3-lane GF(2^64).
static CHEETAH_FORCE_INLINE void avx512_gfni_pack_gf64_1pkt_ymm(const uint8_t* src,
                                                                __m256i& v0, __m256i& v1,
                                                                __m256i& v2, __m256i& v3) noexcept {
    const __m128i a02 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0u));
    const __m128i a13 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16u));
    const __m128i b02 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32u));
    const __m128i b13 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48u));
    const __m128i s02 = _mm_xor_si128(a02, b02);
    const __m128i s13 = _mm_xor_si128(a13, b13);
    v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a02, b02)), s02, 1);
    v2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpackhi_epi64(a02, b02)),
                                 _mm_unpackhi_epi64(s02, s02), 1);
    v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(a13, b13)), s13, 1);
    v3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpackhi_epi64(a13, b13)),
                                 _mm_unpackhi_epi64(s13, s13), 1);
}

static CHEETAH_FORCE_INLINE void avx512_gfni_pack_gf64_tw_ymm(uint64_t c64,
                                                              __m256i& out_T,
                                                              __m256i& out_T8) noexcept {
    const uint32_t c0 = static_cast<uint32_t>(c64);
    const uint32_t c1 = static_cast<uint32_t>(c64 >> 32u);
    const Tw32Entry twA = avx512_gfni_make_tw32(c0);
    const Tw32Entry twB = avx512_gfni_make_tw32(avx512_gfni_gf32_mul_gamma(c1));
    const Tw32Entry twS = avx512_gfni_make_tw32(c0 ^ c1);
    out_T = _mm256_set_epi64x(0,
                              static_cast<long long>(avx512_gfni_pack_tw8(twS)),
                              static_cast<long long>(avx512_gfni_pack_tw8(twB)),
                              static_cast<long long>(avx512_gfni_pack_tw8(twA)));
    out_T8 = _mm256_set_epi64x(0,
                               static_cast<long long>(twS.k[8]),
                               static_cast<long long>(twB.k[8]),
                               static_cast<long long>(twA.k[8]));
}

static CHEETAH_FORCE_INLINE void avx512_gfni_finish_gf64_3lane_ymm(uint8_t* dst,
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
    const __m128i lo0 = _mm_xor_si128(p0_02, p1_02);
    const __m128i hi0 = _mm_xor_si128(p0_02, p2_02);

    const __m128i y1_lo = _mm256_castsi256_si128(y1);
    const __m128i y3_lo = _mm256_castsi256_si128(y3);
    const __m128i y1_hi = _mm256_extracti128_si256(y1, 1);
    const __m128i y3_hi = _mm256_extracti128_si256(y3, 1);
    const __m128i p0_13 = _mm_unpacklo_epi64(y1_lo, y3_lo);
    const __m128i p1_13 = _mm_unpackhi_epi64(y1_lo, y3_lo);
    const __m128i p2_13 = _mm_unpacklo_epi64(y1_hi, y3_hi);
    const __m128i lo1 = _mm_xor_si128(p0_13, p1_13);
    const __m128i hi1 = _mm_xor_si128(p0_13, p2_13);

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

static inline void avx512_gfni_finish_gf32_64b(uint8_t* dst,
                                               __m512i p0, __m512i p1,
                                               __m512i q0, __m512i q1,
                                               __m512i r0, __m512i r1,
                                               bool accumulate) noexcept {
    const __m128i y0 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p0, q0));  // off 0
    const __m128i y1 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p1, q1));  // off 32
    const __m128i y2 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p0, r0));  // off 16
    const __m128i y3 = avx512_gfni_hxor_lanes128(_mm512_xor_si512(p1, r1));  // off 48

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

// 1-packet 32-byte GF32 scale helper on XMM (8B planes: off 0, 16, 8, 24) for T64 1-pkt ops.
static inline void avx512_gfni_gf32_mul_8b(const __m128i v0, const __m128i v1,
                                           const __m128i v2, const __m128i v3,
                                           uint32_t w,
                                           __m128i& y0, __m128i& y1,
                                           __m128i& y2, __m128i& y3) noexcept {
    const Tw32Entry tw = avx512_gfni_make_tw32(w);
    const __m128i m0 = _mm_gf2p8mul_epi8(v0, _mm_set1_epi8(static_cast<char>(tw.k[0])));
    const __m128i p0 = _mm_xor_si128(m0, _mm_gf2p8mul_epi8(v1, _mm_set1_epi8(static_cast<char>(tw.k[1]))));
    const __m128i p1 = _mm_xor_si128(m0, _mm_gf2p8mul_epi8(_mm_xor_si128(v0, v1), _mm_set1_epi8(static_cast<char>(tw.k[2]))));

    const __m128i m1 = _mm_gf2p8mul_epi8(v2, _mm_set1_epi8(static_cast<char>(tw.k[3])));
    const __m128i q0 = _mm_xor_si128(m1, _mm_gf2p8mul_epi8(v3, _mm_set1_epi8(static_cast<char>(tw.k[4]))));
    const __m128i q1 = _mm_xor_si128(m1, _mm_gf2p8mul_epi8(_mm_xor_si128(v2, v3), _mm_set1_epi8(static_cast<char>(tw.k[5]))));

    const __m128i u0 = _mm_xor_si128(v0, v2);
    const __m128i u1 = _mm_xor_si128(v1, v3);
    const __m128i m2 = _mm_gf2p8mul_epi8(u0, _mm_set1_epi8(static_cast<char>(tw.k[6])));
    const __m128i r0 = _mm_xor_si128(m2, _mm_gf2p8mul_epi8(u1, _mm_set1_epi8(static_cast<char>(tw.k[7]))));
    const __m128i r1 = _mm_xor_si128(m2, _mm_gf2p8mul_epi8(_mm_xor_si128(u0, u1), _mm_set1_epi8(static_cast<char>(tw.k[8]))));

    y0 = _mm_xor_si128(p0, q0);
    y1 = _mm_xor_si128(p1, q1);
    y2 = _mm_xor_si128(p0, r0);
    y3 = _mm_xor_si128(p1, r1);
}

static inline __m512i avx512_gfni_fold3_ptr(const uint8_t* p,
                                            size_t s1, size_t s2,
                                            __m512i c1, __m512i c2) noexcept {
    const __m512i x0 = _mm512_loadu_si512(p);
    const __m512i x1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(p + s1), c1);
    const __m512i x2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(p + s2), c2);
    return avx512_gfni_zmm_xor3(x0, x1, x2);
}

static inline __m512i avx512_gfni_fold5_ptr(const uint8_t* p,
                                            size_t s1, size_t s2, size_t s3, size_t s4,
                                            __m512i c1, __m512i c2, __m512i c3, __m512i c4) noexcept {
    const __m512i x0 = _mm512_loadu_si512(p);
    const __m512i x1 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(p + s1), c1);
    const __m512i x2 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(p + s2), c2);
    const __m512i x3 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(p + s3), c3);
    const __m512i x4 = _mm512_gf2p8mul_epi8(_mm512_loadu_si512(p + s4), c4);
    return avx512_gfni_zmm_xor3(avx512_gfni_zmm_xor3(x0, x1, x2), x3, x4);
}

static inline __m512i avx512_gfni_fold_d_zmm(const uint8_t* base_a,
                                             size_t stride_A,
                                             uint32_t d,
                                             const uint8_t* c8_vec,
                                             size_t off,
                                             __mmask64 mk) noexcept {
    __m512i acc = _mm512_maskz_loadu_epi8(mk, base_a + off);
    for (uint32_t k = 1u; k < d; ++k) {
        const __m512i v = _mm512_maskz_loadu_epi8(mk, base_a + static_cast<size_t>(k) * stride_A + off);
        acc = _mm512_xor_si512(acc, _mm512_gf2p8mul_epi8(v, _mm512_set1_epi8(static_cast<char>(c8_vec[k]))));
    }
    return acc;
}

static SERVAL_NOINLINE void avx512_gfni_scale_gf32_general(uint8_t* dst,
                                                           const uint8_t* src,
                                                           uint32_t c32,
                                                           bool accumulate) noexcept {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0u));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16u));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32u));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48u));

    __m128i y0, y1, y2, y3;
    avx512_gfni_gf32_mul_8b(v0, v1, v2, v3, c32, y0, y1, y2, y3);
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

static SERVAL_NOINLINE void avx512_gfni_scale_gf64_general(uint8_t* dst,
                                                           const uint8_t* src,
                                                           uint64_t c64,
                                                           bool accumulate) noexcept {
    // Single-pass 3-lane YMM Karatsuba GF(2^64): 9 vgf2p8mulb instead of 27!
    __m256i v0, v1, v2, v3, T, T8;
    avx512_gfni_pack_gf64_1pkt_ymm(src, v0, v1, v2, v3);
    avx512_gfni_pack_gf64_tw_ymm(c64, T, T8);

    const __m256i m0 = _mm256_setr_epi32(0x00000000, 0x00000000, 0x08080808, 0x08080808,
                                         0x00000000, 0x00000000, 0x08080808, 0x08080808);
    const __m256i v_one = _mm256_set1_epi8(1);
    __m256i mk = m0;

    const __m256i k0 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
    const __m256i k1 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
    const __m256i k2 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
    const __m256i m_a = _mm256_gf2p8mul_epi8(v0, k0);
    const __m256i p0 = _mm256_xor_si256(m_a, _mm256_gf2p8mul_epi8(v1, k1));
    const __m256i p1 = _mm256_xor_si256(m_a, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v0, v1), k2));

    const __m256i k3 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
    const __m256i k4 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
    const __m256i k5 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
    const __m256i m_b = _mm256_gf2p8mul_epi8(v2, k3);
    const __m256i q0 = _mm256_xor_si256(m_b, _mm256_gf2p8mul_epi8(v3, k4));
    const __m256i q1 = _mm256_xor_si256(m_b, _mm256_gf2p8mul_epi8(_mm256_xor_si256(v2, v3), k5));

    const __m256i k6 = _mm256_shuffle_epi8(T, mk); mk = _mm256_add_epi8(mk, v_one);
    const __m256i k7 = _mm256_shuffle_epi8(T, mk);
    const __m256i k8 = _mm256_shuffle_epi8(T8, m0);
    const __m256i u0 = _mm256_xor_si256(v0, v2);
    const __m256i u1 = _mm256_xor_si256(v1, v3);
    const __m256i m_c = _mm256_gf2p8mul_epi8(u0, k6);
    const __m256i r0 = _mm256_xor_si256(m_c, _mm256_gf2p8mul_epi8(u1, k7));
    const __m256i r1 = _mm256_xor_si256(m_c, _mm256_gf2p8mul_epi8(_mm256_xor_si256(u0, u1), k8));

    avx512_gfni_finish_gf64_3lane_ymm(dst,
                                      _mm256_xor_si256(p0, q0),
                                      _mm256_xor_si256(p1, q1),
                                      _mm256_xor_si256(p0, r0),
                                      _mm256_xor_si256(p1, r1),
                                      accumulate);
}

}  // namespace

namespace serval::v2::stream {

// ============================================================================
// 1. T32 (64B GF(2^32)) & T64 (64B GF(2^64)) Leaves (0 ZMM Spills!)
// ============================================================================

void tiny_scale_gf32_64b_avx512_gfni(uint8_t* dst,
                                     const uint8_t* src,
                                     uint32_t c32,
                                     bool accumulate) noexcept {
    if (c32 == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }
    if (c32 == 1u) {
        if (accumulate) {
            _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_loadu_si512(dst), _mm512_loadu_si512(src)));
        } else if (dst != src) {
            _mm512_storeu_si512(dst, _mm512_loadu_si512(src));
        }
        return;
    }
    // Exact factored shifted-Cauchy inverse fastpath: c32 == 0x80000000 ^ z (3 ZMM vgf2p8mulb, 0 spills/pushes!).
    if (CHEETAH_LIKELY((c32 & ~0xFFu) == 0x80000000u)) {
        const __m512i x = _mm512_loadu_si512(src);
        const __m512i e3_b = _mm512_shuffle_i64x2(x, x, 0xFF);
        const __m512i x_e3 = _mm512_xor_si512(x, e3_b);
        const __m512i t = _mm512_xor_si512(x, _mm512_shuffle_i64x2(x, x, 0x4E));
        const __m512i sall = _mm512_xor_si512(t, _mm512_shuffle_i64x2(t, t, 0xB1));
        const __m512i W0 = _mm512_mask_mov_epi64(_mm512_shuffle_i64x2(x_e3, x_e3, 0x59), 0xC0u, sall);
        const __m512i m0 = _mm512_gf2p8mul_epi8(x, _mm512_set1_epi8(static_cast<char>(c32 & 0xFFu)));
        const __m512i m1 = _mm512_gf2p8mul_epi8(W0, _mm512_load_si512(kShiftedInv.k32_0));
        const __m512i m2 = _mm512_gf2p8mul_epi8(e3_b, _mm512_load_si512(kShiftedInv.k32_1));
        __m512i out = avx512_gfni_zmm_xor3(m0, m1, m2);
        if (accumulate) {
            out = _mm512_xor_si512(out, _mm512_loadu_si512(dst));
        }
        _mm512_storeu_si512(dst, out);
        return;
    }
    avx512_gfni_scale_gf32_general(dst, src, c32, accumulate);
}

void tiny_scale_gf64_64b_avx512_gfni(uint8_t* dst,
                                     const uint8_t* src,
                                     uint64_t c64,
                                     bool accumulate) noexcept {
    if (c64 == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }
    if (c64 == 1u) {
        if (accumulate) {
            _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_loadu_si512(dst), _mm512_loadu_si512(src)));
        } else if (dst != src) {
            _mm512_storeu_si512(dst, _mm512_loadu_si512(src));
        }
        return;
    }
    // Exact factored shifted-Cauchy inverse fastpath: c64 == (1ULL << 63) ^ z (4 vgf2p8mulb, 0 spills/pushes!).
    if (CHEETAH_LIKELY((c64 & ~UINT64_C(0xFF)) == (UINT64_C(1) << 63u))) {
        const __m512i x = _mm512_loadu_si512(src);
        const __m256i a = _mm512_castsi512_si256(x);
        const __m256i b = _mm512_extracti64x4_epi64(x, 1);
        const __m256i s = _mm256_xor_si256(a, b);

        const __m256i b_pair = _mm256_xor_si256(b, _mm256_shuffle_epi32(b, 0x4E));
        const __m256i ball_4 = _mm256_xor_si256(b_pair, _mm256_permute4x64_epi64(b_pair, 0x4E));
        const __m256i W0_lo = _mm256_unpacklo_epi64(_mm256_permute4x64_epi64(b_pair, 0x00), ball_4);
        const __m256i W1_lo = _mm256_unpacklo_epi64(_mm256_permute4x64_epi64(b_pair, 0xAA),
                                                    _mm256_permute4x64_epi64(b, 0x55));
        const __m256i W2_lo = _mm256_permute4x64_epi64(b, 0x8C);

        const __m256i s3_4 = _mm256_permute4x64_epi64(s, 0xFF);
        const __m256i s_xor3 = _mm256_xor_si256(s, s3_4);
        const __m256i s_pair = _mm256_xor_si256(s, _mm256_shuffle_epi32(s, 0x4E));
        const __m256i sall_4 = _mm256_xor_si256(s_pair, _mm256_permute4x64_epi64(s_pair, 0x4E));
        const __m256i W0_hi = _mm256_blend_epi32(_mm256_permute4x64_epi64(s_xor3, 0x59), sall_4, 0xC0);

        const __m512i W0 = _mm512_inserti64x4(_mm512_castsi256_si512(W0_lo), W0_hi, 1);
        const __m512i W1 = _mm512_inserti64x4(_mm512_castsi256_si512(W1_lo), s3_4, 1);

        const __m512i m0 = _mm512_gf2p8mul_epi8(x, _mm512_set1_epi8(static_cast<char>(c64 & 0xFFu)));
        const __m512i m1 = _mm512_gf2p8mul_epi8(W0, _mm512_load_si512(kShiftedInv.k64_0));
        const __m512i m2 = _mm512_gf2p8mul_epi8(W1, _mm512_load_si512(kShiftedInv.k64_1));
        const __m512i m3 = _mm512_zextsi256_si512(
            _mm256_gf2p8mul_epi8(W2_lo, _mm256_load_si256(reinterpret_cast<const __m256i*>(kShiftedInv.k64_2_lo))));

        const __m512i t012 = avx512_gfni_zmm_xor3(m0, m1, m2);
        const __m512i out = accumulate
                                ? avx512_gfni_zmm_xor3(t012, m3, _mm512_loadu_si512(dst))
                                : _mm512_xor_si512(t012, m3);
        _mm512_storeu_si512(dst, out);
        return;
    }
    avx512_gfni_scale_gf64_general(dst, src, c64, accumulate);
}

void tiny_dot_gf32_64b_avx512_gfni(uint8_t* dst,
                                   const uint8_t* const* srcs,
                                   const uint32_t* coeffs,
                                   uint32_t cnt,
                                   bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }
    if (cnt == 1u) {
        tiny_scale_gf32_64b_avx512_gfni(dst, srcs[0], coeffs[0], accumulate);
        return;
    }

    const __m512i z = _mm512_setzero_si512();
    __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 4u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m512i x0 = _mm512_loadu_si512(srcs[i]);
        const __m512i x1 = (rem > 1u) ? _mm512_loadu_si512(srcs[i + 1u]) : z;
        const __m512i x2 = (rem > 2u) ? _mm512_loadu_si512(srcs[i + 2u]) : z;
        const __m512i x3 = (rem > 3u) ? _mm512_loadu_si512(srcs[i + 3u]) : z;

        const __m512i t0 = _mm512_shuffle_i64x2(x0, x1, 0x44);
        const __m512i t1 = _mm512_shuffle_i64x2(x0, x1, 0xEE);
        const __m512i t2 = _mm512_shuffle_i64x2(x2, x3, 0x44);
        const __m512i t3 = _mm512_shuffle_i64x2(x2, x3, 0xEE);

        const __m512i v0 = _mm512_shuffle_i64x2(t0, t2, 0x88);
        const __m512i v2 = _mm512_shuffle_i64x2(t0, t2, 0xDD);
        const __m512i v1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
        const __m512i v3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);

        const Tw32Entry tw0 = avx512_gfni_make_tw32(coeffs[i]);
        const Tw32Entry tw1 = (rem > 1u) ? avx512_gfni_make_tw32(coeffs[i + 1u]) : Tw32Entry{};
        const Tw32Entry tw2 = (rem > 2u) ? avx512_gfni_make_tw32(coeffs[i + 2u]) : Tw32Entry{};
        const Tw32Entry tw3 = (rem > 3u) ? avx512_gfni_make_tw32(coeffs[i + 3u]) : Tw32Entry{};

        __m512i T = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tw0.k)));
        T = _mm512_inserti32x4(T, _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw1.k)), 1);
        T = _mm512_inserti32x4(T, _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw2.k)), 2);
        T = _mm512_inserti32x4(T, _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw3.k)), 3);

        avx512_gfni_gf32_mac_4lanes_shuf(p0, p1, q0, q1, r0, r1, v0, v1, v2, v3, T);
    }

    avx512_gfni_finish_gf32_64b(dst, p0, p1, q0, q1, r0, r1, accumulate);
}

void tiny_dot_gf32_64b_indexed_avx512_gfni(uint8_t* dst,
                                           const uint8_t* const* srcs,
                                           const uint8_t* z_idx,
                                           uint32_t cnt,
                                           bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }

    const __m512i z = _mm512_setzero_si512();
    const __m128i z128 = _mm_setzero_si128();
    __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 4u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const __m512i x0 = _mm512_loadu_si512(srcs[i]);
        const __m512i x1 = (rem > 1u) ? _mm512_loadu_si512(srcs[i + 1u]) : z;
        const __m512i x2 = (rem > 2u) ? _mm512_loadu_si512(srcs[i + 2u]) : z;
        const __m512i x3 = (rem > 3u) ? _mm512_loadu_si512(srcs[i + 3u]) : z;

        const __m512i t0 = _mm512_shuffle_i64x2(x0, x1, 0x44);
        const __m512i t1 = _mm512_shuffle_i64x2(x0, x1, 0xEE);
        const __m512i t2 = _mm512_shuffle_i64x2(x2, x3, 0x44);
        const __m512i t3 = _mm512_shuffle_i64x2(x2, x3, 0xEE);

        const __m512i v0 = _mm512_shuffle_i64x2(t0, t2, 0x88);
        const __m512i v2 = _mm512_shuffle_i64x2(t0, t2, 0xDD);
        const __m512i v1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
        const __m512i v3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);

        const __m128i e0 = _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i] & 127u].k));
        const __m128i e1 = (rem > 1u) ? _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i + 1u] & 127u].k)) : z128;
        const __m128i e2 = (rem > 2u) ? _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i + 2u] & 127u].k)) : z128;
        const __m128i e3 = (rem > 3u) ? _mm_load_si128(reinterpret_cast<const __m128i*>(kTinyTw.tw32[z_idx[i + 3u] & 127u].k)) : z128;

        __m512i T = _mm512_castsi128_si512(e0);
        T = _mm512_inserti32x4(T, e1, 1);
        T = _mm512_inserti32x4(T, e2, 2);
        T = _mm512_inserti32x4(T, e3, 3);

        avx512_gfni_gf32_mac_4lanes_shuf(p0, p1, q0, q1, r0, r1, v0, v1, v2, v3, T);
    }

    avx512_gfni_finish_gf32_64b(dst, p0, p1, q0, q1, r0, r1, accumulate);
}

static CHEETAH_FORCE_INLINE __m512i avx512_gfni_pack8_u64(uint64_t q0, uint64_t q1,
                                            uint64_t q2, uint64_t q3,
                                            uint64_t q4, uint64_t q5,
                                            uint64_t q6, uint64_t q7) noexcept {
    const __m128i l0 = _mm_set_epi64x(static_cast<long long>(q1), static_cast<long long>(q0));
    const __m128i l1 = _mm_set_epi64x(static_cast<long long>(q3), static_cast<long long>(q2));
    const __m128i l2 = _mm_set_epi64x(static_cast<long long>(q5), static_cast<long long>(q4));
    const __m128i l3 = _mm_set_epi64x(static_cast<long long>(q7), static_cast<long long>(q6));
    __m512i z = _mm512_castsi128_si512(l0);
    z = _mm512_inserti32x4(z, l1, 1);
    z = _mm512_inserti32x4(z, l2, 2);
    z = _mm512_inserti32x4(z, l3, 3);
    return z;
}

static CHEETAH_FORCE_INLINE void avx512_gfni_make_tw64_one(uint64_t c,
                                             int mode,
                                             uint64_t& out_q,
                                             uint64_t& out_q8) noexcept {
    const uint32_t c0 = static_cast<uint32_t>(c);
    const uint32_t c1 = static_cast<uint32_t>(c >> 32u);
    const uint32_t w = (mode == 0) ? c0
                                   : ((mode == 1) ? avx512_gfni_gf32_mul_gamma(c1) : (c0 ^ c1));
    const Tw32Entry tw = avx512_gfni_make_tw32(w);
    out_q = avx512_gfni_pack_tw8(tw);
    out_q8 = static_cast<uint64_t>(tw.k[8]);
}

static CHEETAH_FORCE_INLINE __m512i avx512_gfni_pack_tw32_8lanes_full(const uint64_t* coeffs,
                                                        int mode,
                                                        __m512i& out_t8) noexcept {
    uint64_t q0, q1, q2, q3, q4, q5, q6, q7;
    uint64_t k0, k1, k2, k3, k4, k5, k6, k7;
    avx512_gfni_make_tw64_one(coeffs[0], mode, q0, k0);
    avx512_gfni_make_tw64_one(coeffs[1], mode, q1, k1);
    avx512_gfni_make_tw64_one(coeffs[4], mode, q2, k2);
    avx512_gfni_make_tw64_one(coeffs[5], mode, q3, k3);
    avx512_gfni_make_tw64_one(coeffs[2], mode, q4, k4);
    avx512_gfni_make_tw64_one(coeffs[3], mode, q5, k5);
    avx512_gfni_make_tw64_one(coeffs[6], mode, q6, k6);
    avx512_gfni_make_tw64_one(coeffs[7], mode, q7, k7);
    out_t8 = avx512_gfni_pack8_u64(k0, k1, k2, k3, k4, k5, k6, k7);
    return avx512_gfni_pack8_u64(q0, q1, q2, q3, q4, q5, q6, q7);
}

static CHEETAH_FORCE_INLINE void avx512_gfni_gf64_step8_general(
    __m512i& L0, __m512i& L1, __m512i& L2, __m512i& L3,
    __m512i& H0, __m512i& H1, __m512i& H2, __m512i& H3,
    const uint8_t* const* srcs,
    const uint64_t* coeffs) noexcept {
    __m512i a0, a1, a2, a3;
    avx512_gfni_load_half_8x4_full(srcs, 0u, a0, a1, a2, a3);
    {
        __m512i T8a;
        const __m512i TA = avx512_gfni_pack_tw32_8lanes_full(coeffs, 0, T8a);
        avx512_gfni_gf32_mac_8lanes_dual(L0, L1, L2, L3, H0, H1, H2, H3, a0, a1, a2, a3, TA, T8a);
    }
    STREAM_AVX512_SCHED_BARRIER("+v"(L0), "+v"(L1), "+v"(L2), "+v"(L3),
                                "+v"(H0), "+v"(H1), "+v"(H2), "+v"(H3),
                                "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
    __m512i b0, b1, b2, b3;
    avx512_gfni_load_half_8x4_full(srcs, 32u, b0, b1, b2, b3);
    a0 = _mm512_xor_si512(a0, b0);
    a1 = _mm512_xor_si512(a1, b1);
    a2 = _mm512_xor_si512(a2, b2);
    a3 = _mm512_xor_si512(a3, b3);
    {
        __m512i T8b;
        const __m512i TB = avx512_gfni_pack_tw32_8lanes_full(coeffs, 1, T8b);
        avx512_gfni_gf32_mac_8lanes_one(L0, L1, L2, L3, b0, b1, b2, b3, TB, T8b, 0);
    }
    STREAM_AVX512_SCHED_BARRIER("+v"(L0), "+v"(L1), "+v"(L2), "+v"(L3),
                                "+v"(H0), "+v"(H1), "+v"(H2), "+v"(H3),
                                "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
    {
        __m512i T8s;
        const __m512i TS = avx512_gfni_pack_tw32_8lanes_full(coeffs, 2, T8s);
        avx512_gfni_gf32_mac_8lanes_one(H0, H1, H2, H3, a0, a1, a2, a3, TS, T8s, 0);
    }
}

void tiny_dot_gf64_64b_avx512_gfni(uint8_t* dst,
                                   const uint8_t* const* srcs,
                                   const uint64_t* coeffs,
                                   uint32_t cnt,
                                   bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }
    if (cnt <= 3u) {
        const bool alias_tail = (cnt >= 2u && srcs[1] == dst) || (cnt == 3u && srcs[2] == dst);
        if (alias_tail) {
            alignas(64) uint8_t tmp[64];
            tiny_scale_gf64_64b_avx512_gfni(tmp, srcs[0], coeffs[0], false);
            for (uint32_t k = 1u; k < cnt; ++k) {
                tiny_scale_gf64_64b_avx512_gfni(tmp, srcs[k], coeffs[k], true);
            }
            if (accumulate) {
                _mm512_storeu_si512(dst, _mm512_xor_si512(_mm512_loadu_si512(dst), _mm512_load_si512(tmp)));
            } else {
                std::memcpy(dst, tmp, 64u);
            }
            return;
        }
        tiny_scale_gf64_64b_avx512_gfni(dst, srcs[0], coeffs[0], accumulate);
        for (uint32_t k = 1u; k < cnt; ++k) {
            tiny_scale_gf64_64b_avx512_gfni(dst, srcs[k], coeffs[k], true);
        }
        return;
    }

    const __m512i z = _mm512_setzero_si512();
    __m512i L0 = z, L1 = z, L2 = z, L3 = z;
    __m512i H0 = z, H1 = z, H2 = z, H3 = z;

    for (size_t i = 0u; i < static_cast<size_t>(cnt); i += 8u) {
        const size_t rem = static_cast<size_t>(cnt) - i;
        const uint8_t* tsrcs[8];
        uint64_t tcoeffs[8];
        const uint8_t* const* cur_srcs = srcs + i;
        const uint64_t* cur_coeffs = coeffs + i;
        if (rem < 8u) {
            for (size_t k = 0u; k < 8u; ++k) {
                tsrcs[k] = (k < rem) ? srcs[i + k] : kZero64;
                tcoeffs[k] = (k < rem) ? coeffs[i + k] : 0u;
            }
            cur_srcs = tsrcs;
            cur_coeffs = tcoeffs;
        }
        avx512_gfni_gf64_step8_general(L0, L1, L2, L3, H0, H1, H2, H3, cur_srcs, cur_coeffs);
    }

    avx512_gfni_finish_gf64_64b(dst, L0, L1, L2, L3, H0, H1, H2, H3, accumulate);
}

static CHEETAH_FORCE_INLINE void avx512_gfni_gf64_step8_indexed(
    __m512i& L0, __m512i& L1, __m512i& L2, __m512i& L3,
    __m512i& H0, __m512i& H1, __m512i& H2, __m512i& H3,
    const uint8_t* const* srcs,
    const uint8_t* z_idx) noexcept {
    // 4-ZMM pure-SIMD 8x4 twiddle transpose: 8 aligned 32B loads + 4 unpack + 4 shuffle, 0 GPR/stack!
    __m512i u0, u1;
    {
        const __m512i r0 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[0] & 127u].q))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[4] & 127u].q)), 1);
        const __m512i r1 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[1] & 127u].q))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[5] & 127u].q)), 1);
        u0 = _mm512_unpacklo_epi64(r0, r1);
        u1 = _mm512_unpackhi_epi64(r0, r1);
    }
    __m512i u2, u3;
    {
        const __m512i r2 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[2] & 127u].q))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[6] & 127u].q)), 1);
        const __m512i r3 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[3] & 127u].q))),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kTinyTw.tw64[z_idx[7] & 127u].q)), 1);
        u2 = _mm512_unpacklo_epi64(r2, r3);
        u3 = _mm512_unpackhi_epi64(r2, r3);
    }
    const __m512i TA = _mm512_shuffle_i64x2(u0, u2, 0x88);
    __m512i TS = _mm512_shuffle_i64x2(u0, u2, 0xDD);
    __m512i TB = _mm512_shuffle_i64x2(u1, u3, 0x88);
    __m512i T8 = _mm512_shuffle_i64x2(u1, u3, 0xDD);

    __m512i a0, a1, a2, a3;
    avx512_gfni_load_half_8x4_full(srcs, 0u, a0, a1, a2, a3);
    avx512_gfni_gf32_mac_8lanes_dual(L0, L1, L2, L3, H0, H1, H2, H3, a0, a1, a2, a3, TA, T8);
    STREAM_AVX512_SCHED_BARRIER("+v"(L0), "+v"(L1), "+v"(L2), "+v"(L3),
                                "+v"(H0), "+v"(H1), "+v"(H2), "+v"(H3),
                                "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3),
                                "+v"(TB), "+v"(TS), "+v"(T8));
    __m512i b0, b1, b2, b3;
    avx512_gfni_load_half_8x4_full(srcs, 32u, b0, b1, b2, b3);
    a0 = _mm512_xor_si512(a0, b0);
    a1 = _mm512_xor_si512(a1, b1);
    a2 = _mm512_xor_si512(a2, b2);
    a3 = _mm512_xor_si512(a3, b3);
    avx512_gfni_gf32_mac_8lanes_one(L0, L1, L2, L3, b0, b1, b2, b3, TB, T8, 1);
    STREAM_AVX512_SCHED_BARRIER("+v"(L0), "+v"(L1), "+v"(L2), "+v"(L3),
                                "+v"(H0), "+v"(H1), "+v"(H2), "+v"(H3),
                                "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3),
                                "+v"(TS), "+v"(T8));
    avx512_gfni_gf32_mac_8lanes_one(H0, H1, H2, H3, a0, a1, a2, a3, TS, T8, 2);
}

void tiny_dot_gf64_64b_indexed_avx512_gfni(uint8_t* dst,
                                           const uint8_t* const* srcs,
                                           const uint8_t* z_idx,
                                           uint32_t cnt,
                                           bool accumulate) noexcept {
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, 64u);
        }
        return;
    }

    const __m512i z = _mm512_setzero_si512();
    __m512i L0 = z, L1 = z, L2 = z, L3 = z;
    __m512i H0 = z, H1 = z, H2 = z, H3 = z;

    size_t i = 0u;
    const size_t n = static_cast<size_t>(cnt);
    for (; i + 8u <= n; i += 8u) {
        avx512_gfni_gf64_step8_indexed(L0, L1, L2, L3, H0, H1, H2, H3, srcs + i, z_idx + i);
    }
    if (i < n) {
        STREAM_AVX512_SCHED_BARRIER("+v"(L0), "+v"(L1), "+v"(L2), "+v"(L3),
                                    "+v"(H0), "+v"(H1), "+v"(H2), "+v"(H3));
        const size_t rem = n - i;
        const uint8_t* tsrcs[8];
        uint8_t tz[8];
        for (size_t k = 0u; k < 8u; ++k) {
            tsrcs[k] = (k < rem) ? srcs[i + k] : kZero64;
            tz[k] = (k < rem) ? z_idx[i + k] : uint8_t{0u};
        }
        avx512_gfni_gf64_step8_indexed(L0, L1, L2, L3, H0, H1, H2, H3, tsrcs, tz);
    }

    avx512_gfni_finish_gf64_64b(dst, L0, L1, L2, L3, H0, H1, H2, H3, accumulate);
}

// ============================================================================
// 2. Fused Streaming GF(2^16) Dot-Product (384B register tile -> 2 passes @ S=1408!)
// ============================================================================

void stream_dot_gf16_1dst_avx512_gfni(uint8_t* dst,
                                      const uint8_t* const* srcs,
                                      const uint16_t* coeffs,
                                      uint32_t cnt,
                                      size_t coded_bytes,
                                      bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, coded_bytes);
        }
        return;
    }

    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;

    // 4-vector (256B = 8 ZMM accs) main tile: 8 accs + 3 coeffs + 3 temps = 14 ZMMs (0 spills!).
    size_t off = 0u;
    for (; off + 256u <= half; off += 256u) {
        __m512i a0_0 = accumulate ? _mm512_loadu_si512(dst + off + 0u) : _mm512_setzero_si512();
        __m512i a1_0 = accumulate ? _mm512_loadu_si512(dst_hi + off + 0u) : _mm512_setzero_si512();
        __m512i a0_1 = accumulate ? _mm512_loadu_si512(dst + off + 64u) : _mm512_setzero_si512();
        __m512i a1_1 = accumulate ? _mm512_loadu_si512(dst_hi + off + 64u) : _mm512_setzero_si512();
        __m512i a0_2 = accumulate ? _mm512_loadu_si512(dst + off + 128u) : _mm512_setzero_si512();
        __m512i a1_2 = accumulate ? _mm512_loadu_si512(dst_hi + off + 128u) : _mm512_setzero_si512();
        __m512i a0_3 = accumulate ? _mm512_loadu_si512(dst + off + 192u) : _mm512_setzero_si512();
        __m512i a1_3 = accumulate ? _mm512_loadu_si512(dst_hi + off + 192u) : _mm512_setzero_si512();

        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            const uint8_t* const s0 = srcs[i] + off;
            const uint8_t* const s1 = s0 + half;
            if (i + 2u < cnt) {
                const uint8_t* const p0 = srcs[i + 2u] + off;
                const uint8_t* const p1 = p0 + half;
                _mm_prefetch(reinterpret_cast<const char*>(p0 + 0u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p0 + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p0 + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p0 + 192u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p1 + 0u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p1 + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p1 + 128u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(p1 + 192u), _MM_HINT_T0);
            }
            if (c == 1u) {
                a0_0 = _mm512_xor_si512(a0_0, _mm512_loadu_si512(s0 + 0u));
                a1_0 = _mm512_xor_si512(a1_0, _mm512_loadu_si512(s1 + 0u));
                a0_1 = _mm512_xor_si512(a0_1, _mm512_loadu_si512(s0 + 64u));
                a1_1 = _mm512_xor_si512(a1_1, _mm512_loadu_si512(s1 + 64u));
                a0_2 = _mm512_xor_si512(a0_2, _mm512_loadu_si512(s0 + 128u));
                a1_2 = _mm512_xor_si512(a1_2, _mm512_loadu_si512(s1 + 128u));
                a0_3 = _mm512_xor_si512(a0_3, _mm512_loadu_si512(s0 + 192u));
                a1_3 = _mm512_xor_si512(a1_3, _mm512_loadu_si512(s1 + 192u));
            } else if (c < 256u) {
                const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(c));
                a0_0 = _mm512_xor_si512(a0_0, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s0 + 0u), vc0));
                a1_0 = _mm512_xor_si512(a1_0, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s1 + 0u), vc0));
                a0_1 = _mm512_xor_si512(a0_1, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s0 + 64u), vc0));
                a1_1 = _mm512_xor_si512(a1_1, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s1 + 64u), vc0));
                a0_2 = _mm512_xor_si512(a0_2, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s0 + 128u), vc0));
                a1_2 = _mm512_xor_si512(a1_2, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s1 + 128u), vc0));
                a0_3 = _mm512_xor_si512(a0_3, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s0 + 192u), vc0));
                a1_3 = _mm512_xor_si512(a1_3, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s1 + 192u), vc0));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
                const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
                const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 0u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 0u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 64u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 64u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 128u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 128u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_2 = avx512_gfni_zmm_xor3(a0_2, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_2 = avx512_gfni_zmm_xor3(a1_2, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 192u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 192u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_3 = avx512_gfni_zmm_xor3(a0_3, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_3 = avx512_gfni_zmm_xor3(a1_3, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
            }
        }

        _mm512_storeu_si512(dst + off + 0u, a0_0);
        _mm512_storeu_si512(dst_hi + off + 0u, a1_0);
        _mm512_storeu_si512(dst + off + 64u, a0_1);
        _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
        _mm512_storeu_si512(dst + off + 128u, a0_2);
        _mm512_storeu_si512(dst_hi + off + 128u, a1_2);
        _mm512_storeu_si512(dst + off + 192u, a0_3);
        _mm512_storeu_si512(dst_hi + off + 192u, a1_3);
    }

    // 3-vector (192B) exact tail for S=1408 (half = 704 = 256 + 256 + 192)!
    if (off + 192u <= half) {
        __m512i a0_0 = accumulate ? _mm512_loadu_si512(dst + off + 0u) : _mm512_setzero_si512();
        __m512i a1_0 = accumulate ? _mm512_loadu_si512(dst_hi + off + 0u) : _mm512_setzero_si512();
        __m512i a0_1 = accumulate ? _mm512_loadu_si512(dst + off + 64u) : _mm512_setzero_si512();
        __m512i a1_1 = accumulate ? _mm512_loadu_si512(dst_hi + off + 64u) : _mm512_setzero_si512();
        __m512i a0_2 = accumulate ? _mm512_loadu_si512(dst + off + 128u) : _mm512_setzero_si512();
        __m512i a1_2 = accumulate ? _mm512_loadu_si512(dst_hi + off + 128u) : _mm512_setzero_si512();

        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            const uint8_t* const s0 = srcs[i] + off;
            const uint8_t* const s1 = s0 + half;
            if (c == 1u) {
                a0_0 = _mm512_xor_si512(a0_0, _mm512_loadu_si512(s0 + 0u));
                a1_0 = _mm512_xor_si512(a1_0, _mm512_loadu_si512(s1 + 0u));
                a0_1 = _mm512_xor_si512(a0_1, _mm512_loadu_si512(s0 + 64u));
                a1_1 = _mm512_xor_si512(a1_1, _mm512_loadu_si512(s1 + 64u));
                a0_2 = _mm512_xor_si512(a0_2, _mm512_loadu_si512(s0 + 128u));
                a1_2 = _mm512_xor_si512(a1_2, _mm512_loadu_si512(s1 + 128u));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
                const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
                const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 0u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 0u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 64u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 64u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 128u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 128u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_2 = avx512_gfni_zmm_xor3(a0_2, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_2 = avx512_gfni_zmm_xor3(a1_2, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
            }
        }
        _mm512_storeu_si512(dst + off + 0u, a0_0);
        _mm512_storeu_si512(dst_hi + off + 0u, a1_0);
        _mm512_storeu_si512(dst + off + 64u, a0_1);
        _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
        _mm512_storeu_si512(dst + off + 128u, a0_2);
        _mm512_storeu_si512(dst_hi + off + 128u, a1_2);
        off += 192u;
    }

    for (; off < half; off += 64u) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        __m512i a0 = accumulate ? _mm512_maskz_loadu_epi8(mk, dst + off) : _mm512_setzero_si512();
        __m512i a1 = accumulate ? _mm512_maskz_loadu_epi8(mk, dst_hi + off) : _mm512_setzero_si512();
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint16_t c = coeffs[i];
            if (c == 0u) continue;
            const __m512i v0 = _mm512_maskz_loadu_epi8(mk, srcs[i] + off);
            const __m512i v1 = _mm512_maskz_loadu_epi8(mk, srcs[i] + half + off);
            if (c == 1u) {
                a0 = _mm512_xor_si512(a0, v0);
                a1 = _mm512_xor_si512(a1, v1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_set1_epi8(static_cast<char>(b0 ^ b1))));
            }
        }
        _mm512_mask_storeu_epi8(dst + off, mk, a0);
        _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
    }
}

// ============================================================================
// 3. Fused 1-Pass M2-DEC Cache Evaluator (d-fold + GF16 dot, 0 scratch writes!)
// ============================================================================

// Dedicated noinline d == 5 evaluator (2x64B = 128B tile -> 4 accs + 4 c8 + 3 w16 + 5 temps = 16 ZMMs, 0 spills!).
static CHEETAH_NOINLINE void avx512_gfni_eval_cache_d5(uint8_t* dst,
                                                                const uint8_t* cache_base,
                                                                uint32_t A,
                                                                const uint8_t* c8_vec,
                                                                const uint16_t* w16_vec,
                                                                size_t coded_bytes) noexcept {
    const size_t half = coded_bytes >> 1u;
    const size_t stride_A = static_cast<size_t>(A) * coded_bytes;
    const size_t s2 = stride_A * 2u;
    const size_t s3 = stride_A * 3u;
    const size_t s4 = stride_A * 4u;
    uint8_t* const dst_hi = dst + half;

    const __m512i c8_1 = _mm512_set1_epi8(static_cast<char>(c8_vec[1]));
    const __m512i c8_2 = _mm512_set1_epi8(static_cast<char>(c8_vec[2]));
    const __m512i c8_3 = _mm512_set1_epi8(static_cast<char>(c8_vec[3]));
    const __m512i c8_4 = _mm512_set1_epi8(static_cast<char>(c8_vec[4]));

    size_t off = 0u;
    for (; off + 128u <= half; off += 128u) {
        __m512i a0_0 = _mm512_setzero_si512(), a1_0 = _mm512_setzero_si512();
        __m512i a0_1 = _mm512_setzero_si512(), a1_1 = _mm512_setzero_si512();
        const uint8_t* p_lo = cache_base + off;
        for (uint32_t a = 0u; a < A; ++a, p_lo += coded_bytes) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p_hi = p_lo + half;
            if (w == 1u) {
                a0_0 = _mm512_xor_si512(a0_0, avx512_gfni_fold5_ptr(p_lo + 0u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4));
                a1_0 = _mm512_xor_si512(a1_0, avx512_gfni_fold5_ptr(p_hi + 0u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4));
                STREAM_AVX512_SCHED_BARRIER();
                a0_1 = _mm512_xor_si512(a0_1, avx512_gfni_fold5_ptr(p_lo + 64u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4));
                a1_1 = _mm512_xor_si512(a1_1, avx512_gfni_fold5_ptr(p_hi + 64u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m512i vw0 = _mm512_set1_epi8(static_cast<char>(b0));
                const __m512i vw1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
                const __m512i vws = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));
                {
                    const __m512i f0 = avx512_gfni_fold5_ptr(p_lo + 0u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                    const __m512i f1 = avx512_gfni_fold5_ptr(p_hi + 0u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                }
                STREAM_AVX512_SCHED_BARRIER();
                {
                    const __m512i f0 = avx512_gfni_fold5_ptr(p_lo + 64u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                    const __m512i f1 = avx512_gfni_fold5_ptr(p_hi + 64u, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                }
            }
        }
        _mm512_storeu_si512(dst + off + 0u, a0_0);
        _mm512_storeu_si512(dst_hi + off + 0u, a1_0);
        _mm512_storeu_si512(dst + off + 64u, a0_1);
        _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
    }

    for (; off + 64u <= half; off += 64u) {
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        const uint8_t* p_lo = cache_base + off;
        for (uint32_t a = 0u; a < A; ++a, p_lo += coded_bytes) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p_hi = p_lo + half;
            const __m512i f0 = avx512_gfni_fold5_ptr(p_lo, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
            const __m512i f1 = avx512_gfni_fold5_ptr(p_hi, stride_A, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
            if (w == 1u) {
                a0 = _mm512_xor_si512(a0, f0);
                a1 = _mm512_xor_si512(a1, f1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(b0 ^ b1))));
            }
        }
        _mm512_storeu_si512(dst + off, a0);
        _mm512_storeu_si512(dst_hi + off, a1);
    }

    if (off < half) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        for (uint32_t a = 0u; a < A; ++a) {
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * coded_bytes;
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const __m512i f0 = avx512_gfni_fold_d_zmm(base_a, stride_A, 5u, c8_vec, off, mk);
            const __m512i f1 = avx512_gfni_fold_d_zmm(base_a, stride_A, 5u, c8_vec, half + off, mk);
            if (w == 1u) {
                a0 = _mm512_xor_si512(a0, f0);
                a1 = _mm512_xor_si512(a1, f1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(b0 ^ b1))));
            }
        }
        _mm512_mask_storeu_epi8(dst + off, mk, a0);
        _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
    }
}

// Dedicated noinline d == 1 contiguous GF16 dot-product (W=128 M2-DEC, 0 pointer staging, 0 spills!).
static CHEETAH_NOINLINE void avx512_gfni_eval_cache_d1(uint8_t* dst,
                                                                const uint8_t* cache_base,
                                                                uint32_t A,
                                                                const uint16_t* w16_vec,
                                                                size_t coded_bytes) noexcept {
    const size_t half = coded_bytes >> 1u;
    uint8_t* const dst_hi = dst + half;

    size_t off = 0u;
    for (; off + 256u <= half; off += 256u) {
        __m512i a0_0 = _mm512_setzero_si512(), a1_0 = _mm512_setzero_si512();
        __m512i a0_1 = _mm512_setzero_si512(), a1_1 = _mm512_setzero_si512();
        __m512i a0_2 = _mm512_setzero_si512(), a1_2 = _mm512_setzero_si512();
        __m512i a0_3 = _mm512_setzero_si512(), a1_3 = _mm512_setzero_si512();
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t c = w16_vec[a];
            if (c == 0u) continue;
            const uint8_t* const s0 = cache_base + static_cast<size_t>(a) * coded_bytes + off;
            const uint8_t* const s1 = s0 + half;
            if (c == 1u) {
                a0_0 = _mm512_xor_si512(a0_0, _mm512_loadu_si512(s0 + 0u));
                a1_0 = _mm512_xor_si512(a1_0, _mm512_loadu_si512(s1 + 0u));
                a0_1 = _mm512_xor_si512(a0_1, _mm512_loadu_si512(s0 + 64u));
                a1_1 = _mm512_xor_si512(a1_1, _mm512_loadu_si512(s1 + 64u));
                a0_2 = _mm512_xor_si512(a0_2, _mm512_loadu_si512(s0 + 128u));
                a1_2 = _mm512_xor_si512(a1_2, _mm512_loadu_si512(s1 + 128u));
                a0_3 = _mm512_xor_si512(a0_3, _mm512_loadu_si512(s0 + 192u));
                a1_3 = _mm512_xor_si512(a1_3, _mm512_loadu_si512(s1 + 192u));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
                const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
                const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 0u), v1 = _mm512_loadu_si512(s1 + 0u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 64u), v1 = _mm512_loadu_si512(s1 + 64u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 128u), v1 = _mm512_loadu_si512(s1 + 128u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_2 = avx512_gfni_zmm_xor3(a0_2, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_2 = avx512_gfni_zmm_xor3(a1_2, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 192u), v1 = _mm512_loadu_si512(s1 + 192u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_3 = avx512_gfni_zmm_xor3(a0_3, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_3 = avx512_gfni_zmm_xor3(a1_3, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
            }
        }
        _mm512_storeu_si512(dst + off + 0u, a0_0);
        _mm512_storeu_si512(dst_hi + off + 0u, a1_0);
        _mm512_storeu_si512(dst + off + 64u, a0_1);
        _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
        _mm512_storeu_si512(dst + off + 128u, a0_2);
        _mm512_storeu_si512(dst_hi + off + 128u, a1_2);
        _mm512_storeu_si512(dst + off + 192u, a0_3);
        _mm512_storeu_si512(dst_hi + off + 192u, a1_3);
    }
    if (off + 192u <= half) {
        __m512i a0_0 = _mm512_setzero_si512(), a1_0 = _mm512_setzero_si512();
        __m512i a0_1 = _mm512_setzero_si512(), a1_1 = _mm512_setzero_si512();
        __m512i a0_2 = _mm512_setzero_si512(), a1_2 = _mm512_setzero_si512();
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t c = w16_vec[a];
            if (c == 0u) continue;
            const uint8_t* const s0 = cache_base + static_cast<size_t>(a) * coded_bytes + off;
            const uint8_t* const s1 = s0 + half;
            if (c == 1u) {
                a0_0 = _mm512_xor_si512(a0_0, _mm512_loadu_si512(s0 + 0u));
                a1_0 = _mm512_xor_si512(a1_0, _mm512_loadu_si512(s1 + 0u));
                a0_1 = _mm512_xor_si512(a0_1, _mm512_loadu_si512(s0 + 64u));
                a1_1 = _mm512_xor_si512(a1_1, _mm512_loadu_si512(s1 + 64u));
                a0_2 = _mm512_xor_si512(a0_2, _mm512_loadu_si512(s0 + 128u));
                a1_2 = _mm512_xor_si512(a1_2, _mm512_loadu_si512(s1 + 128u));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
                const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
                const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 0u), v1 = _mm512_loadu_si512(s1 + 0u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 64u), v1 = _mm512_loadu_si512(s1 + 64u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 128u), v1 = _mm512_loadu_si512(s1 + 128u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    a0_2 = avx512_gfni_zmm_xor3(a0_2, m, _mm512_gf2p8mul_epi8(v1, vc1a));
                    a1_2 = avx512_gfni_zmm_xor3(a1_2, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs));
                }
            }
        }
        _mm512_storeu_si512(dst + off + 0u, a0_0);
        _mm512_storeu_si512(dst_hi + off + 0u, a1_0);
        _mm512_storeu_si512(dst + off + 64u, a0_1);
        _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
        _mm512_storeu_si512(dst + off + 128u, a0_2);
        _mm512_storeu_si512(dst_hi + off + 128u, a1_2);
        off += 192u;
    }
    for (; off < half; off += 64u) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        for (uint32_t a = 0u; a < A; ++a) {
            const uint16_t c = w16_vec[a];
            if (c == 0u) continue;
            const uint8_t* const s0 = cache_base + static_cast<size_t>(a) * coded_bytes + off;
            const __m512i v0 = _mm512_maskz_loadu_epi8(mk, s0);
            const __m512i v1 = _mm512_maskz_loadu_epi8(mk, s0 + half);
            if (c == 1u) {
                a0 = _mm512_xor_si512(a0, v0);
                a1 = _mm512_xor_si512(a1, v1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_set1_epi8(static_cast<char>(b0 ^ b1))));
            }
        }
        _mm512_mask_storeu_epi8(dst + off, mk, a0);
        _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
    }
}

// Dedicated noinline d == 3 evaluator (W=64/128 M2-DEC, 2x64B tile -> 14 ZMMs, literal 0 ZMM spills!).
static CHEETAH_NOINLINE void avx512_gfni_eval_cache_d3(uint8_t* dst,
                                                                const uint8_t* cache_base,
                                                                uint32_t A,
                                                                const uint8_t* c8_vec,
                                                                const uint16_t* w16_vec,
                                                                size_t coded_bytes) noexcept {
    const size_t half = coded_bytes >> 1u;
    const size_t stride_A = static_cast<size_t>(A) * coded_bytes;
    const size_t s2 = stride_A * 2u;
    uint8_t* const dst_hi = dst + half;

    const __m512i c8_1 = _mm512_set1_epi8(static_cast<char>(c8_vec[1]));
    const __m512i c8_2 = _mm512_set1_epi8(static_cast<char>(c8_vec[2]));

    size_t off = 0u;
    for (; off + 128u <= half; off += 128u) {
        __m512i a0_0 = _mm512_setzero_si512(), a1_0 = _mm512_setzero_si512();
        __m512i a0_1 = _mm512_setzero_si512(), a1_1 = _mm512_setzero_si512();
        const uint8_t* p_lo = cache_base + off;
        for (uint32_t a = 0u; a < A; ++a, p_lo += coded_bytes) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p_hi = p_lo + half;
            if (w == 1u) {
                a0_0 = _mm512_xor_si512(a0_0, avx512_gfni_fold3_ptr(p_lo, stride_A, s2, c8_1, c8_2));
                a1_0 = _mm512_xor_si512(a1_0, avx512_gfni_fold3_ptr(p_hi, stride_A, s2, c8_1, c8_2));
                STREAM_AVX512_SCHED_BARRIER();
                a0_1 = _mm512_xor_si512(a0_1, avx512_gfni_fold3_ptr(p_lo + 64u, stride_A, s2, c8_1, c8_2));
                a1_1 = _mm512_xor_si512(a1_1, avx512_gfni_fold3_ptr(p_hi + 64u, stride_A, s2, c8_1, c8_2));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m512i vw0 = _mm512_set1_epi8(static_cast<char>(b0));
                const __m512i vw1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
                const __m512i vws = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));
                {
                    const __m512i f0 = avx512_gfni_fold3_ptr(p_lo, stride_A, s2, c8_1, c8_2);
                    const __m512i f1 = avx512_gfni_fold3_ptr(p_hi, stride_A, s2, c8_1, c8_2);
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                }
                STREAM_AVX512_SCHED_BARRIER();
                {
                    const __m512i f0 = avx512_gfni_fold3_ptr(p_lo + 64u, stride_A, s2, c8_1, c8_2);
                    const __m512i f1 = avx512_gfni_fold3_ptr(p_hi + 64u, stride_A, s2, c8_1, c8_2);
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                }
            }
        }
        _mm512_storeu_si512(dst + off + 0u, a0_0);
        _mm512_storeu_si512(dst_hi + off + 0u, a1_0);
        _mm512_storeu_si512(dst + off + 64u, a0_1);
        _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
    }

    if (off + 64u <= half) {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        const uint8_t* p_lo = cache_base + off;
        for (uint32_t a = 0u; a < A; ++a, p_lo += coded_bytes) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t* const p_hi = p_lo + half;
            const __m512i f0 = avx512_gfni_fold3_ptr(p_lo, stride_A, s2, c8_1, c8_2);
            const __m512i f1 = avx512_gfni_fold3_ptr(p_hi, stride_A, s2, c8_1, c8_2);
            if (w == 1u) {
                a0 = _mm512_xor_si512(a0, f0);
                a1 = _mm512_xor_si512(a1, f1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(b0 ^ b1))));
            }
        }
        _mm512_storeu_si512(dst + off, a0);
        _mm512_storeu_si512(dst_hi + off, a1);
        off += 64u;
    }

    if (off < half) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        for (uint32_t a = 0u; a < A; ++a) {
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * coded_bytes;
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const __m512i f0 = avx512_gfni_fold_d_zmm(base_a, stride_A, 3u, c8_vec, off, mk);
            const __m512i f1 = avx512_gfni_fold_d_zmm(base_a, stride_A, 3u, c8_vec, half + off, mk);
            if (w == 1u) {
                a0 = _mm512_xor_si512(a0, f0);
                a1 = _mm512_xor_si512(a1, f1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(b0 ^ b1))));
            }
        }
        _mm512_mask_storeu_epi8(dst + off, mk, a0);
        _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
    }
}

void stream_m2_eval_cache_avx512_gfni(uint8_t* dst,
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
        avx512_gfni_eval_cache_d1(dst, cache_base, A, w16_vec, coded_bytes);
        return;
    }
    if (d == 3u) {
        avx512_gfni_eval_cache_d3(dst, cache_base, A, c8_vec, w16_vec, coded_bytes);
        return;
    }
    if (d == 5u) {
        avx512_gfni_eval_cache_d5(dst, cache_base, A, c8_vec, w16_vec, coded_bytes);
        return;
    }

    const size_t half = coded_bytes >> 1u;
    const size_t stride_A = static_cast<size_t>(A) * coded_bytes;
    uint8_t* const dst_hi = dst + half;
    const uint32_t d_lim = (d < 8u) ? d : 8u;

    // General d != 1, 5 path (1x64B per iter -> 8 ZMMs, literal 0 ZMM spills!).
    for (size_t off = 0u; off < half; off += 64u) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        for (uint32_t a = 0u; a < A; ++a) {
            const uint8_t* const base_a = cache_base + static_cast<size_t>(a) * coded_bytes;
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const __m512i f0 = avx512_gfni_fold_d_zmm(base_a, stride_A, d_lim, c8_vec, off, mk);
            const __m512i f1 = avx512_gfni_fold_d_zmm(base_a, stride_A, d_lim, c8_vec, half + off, mk);
            if (w == 1u) {
                a0 = _mm512_xor_si512(a0, f0);
                a1 = _mm512_xor_si512(a1, f1);
            } else {
                const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
                const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(b0 ^ b1))));
            }
        }
        _mm512_mask_storeu_epi8(dst + off, mk, a0);
        _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
    }
}

// Class-major [a * 5 + k] register-tiled off-outer, compacted-nz-inner d == 5 evaluator
// (0 dst RMWs per class, 15/32 ZMMs -> literal 0 ZMM spills!).
void stream_m2_eval_cache_cm_d5_avx512_gfni(uint8_t* dst,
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

    const __m512i c8_1 = _mm512_set1_epi8(static_cast<char>(c8_vec[1]));
    const __m512i c8_2 = _mm512_set1_epi8(static_cast<char>(c8_vec[2]));
    const __m512i c8_3 = _mm512_set1_epi8(static_cast<char>(c8_vec[3]));
    const __m512i c8_4 = _mm512_set1_epi8(static_cast<char>(c8_vec[4]));

    static constexpr uint32_t kChunkA = 64u;
    bool dst_init = false;
    for (uint32_t a0 = 0u; a0 < A; a0 += kChunkA) {
        const uint32_t a_end = (A - a0 < kChunkA) ? A : (a0 + kChunkA);
        const uint8_t* nz_p[kChunkA];
        uint8_t nz_b0[kChunkA];
        uint8_t nz_b1a[kChunkA];
        uint8_t nz_bs[kChunkA];
        uint32_t nz = 0u;
        for (uint32_t a = a0; a < a_end; ++a) {
            const uint16_t w = w16_vec[a];
            if (w == 0u) continue;
            const uint8_t b0 = static_cast<uint8_t>(w & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(w >> 8u);
            nz_p[nz] = cache_base + static_cast<size_t>(a * 5u) * coded_bytes;
            nz_b0[nz] = b0;
            nz_b1a[nz] = kAlpha.a20[b1];
            nz_bs[nz] = static_cast<uint8_t>(b0 ^ b1);
            ++nz;
        }
        if (nz == 0u) continue;
        const bool acc_chunk = dst_init;
        dst_init = true;

        size_t off = 0u;
        if (all_one) {
            // 128 B/plane (4 ZMM accs): zero dst RMWs, pure vpternlogq fold!
            for (; off + 128u <= half; off += 128u) {
                __m512i a0_0 = acc_chunk ? _mm512_loadu_si512(dst + off) : _mm512_setzero_si512();
                __m512i a1_0 = acc_chunk ? _mm512_loadu_si512(dst_hi + off) : _mm512_setzero_si512();
                __m512i a0_1 = acc_chunk ? _mm512_loadu_si512(dst + off + 64u) : _mm512_setzero_si512();
                __m512i a1_1 = acc_chunk ? _mm512_loadu_si512(dst_hi + off + 64u) : _mm512_setzero_si512();
                for (uint32_t i = 0u; i < nz; ++i) {
                    const uint8_t* const lo = nz_p[i] + off;
                    const uint8_t* const hi = lo + half;
                    const __m512i vw0 = _mm512_set1_epi8(static_cast<char>(nz_b0[i]));
                    const __m512i vw1a = _mm512_set1_epi8(static_cast<char>(nz_b1a[i]));
                    const __m512i vws = _mm512_set1_epi8(static_cast<char>(nz_bs[i]));
                    {
                        const __m512i f0 = avx512_gfni_zmm_xor3(
                            avx512_gfni_zmm_xor3(_mm512_loadu_si512(lo), _mm512_loadu_si512(lo + s1), _mm512_loadu_si512(lo + s2)),
                            _mm512_loadu_si512(lo + s3), _mm512_loadu_si512(lo + s4));
                        const __m512i f1 = avx512_gfni_zmm_xor3(
                            avx512_gfni_zmm_xor3(_mm512_loadu_si512(hi), _mm512_loadu_si512(hi + s1), _mm512_loadu_si512(hi + s2)),
                            _mm512_loadu_si512(hi + s3), _mm512_loadu_si512(hi + s4));
                        const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                        a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                        a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                    }
                    STREAM_AVX512_SCHED_BARRIER();
                    {
                        const uint8_t* const lo1 = lo + 64u;
                        const uint8_t* const hi1 = hi + 64u;
                        const __m512i f0 = avx512_gfni_zmm_xor3(
                            avx512_gfni_zmm_xor3(_mm512_loadu_si512(lo1), _mm512_loadu_si512(lo1 + s1), _mm512_loadu_si512(lo1 + s2)),
                            _mm512_loadu_si512(lo1 + s3), _mm512_loadu_si512(lo1 + s4));
                        const __m512i f1 = avx512_gfni_zmm_xor3(
                            avx512_gfni_zmm_xor3(_mm512_loadu_si512(hi1), _mm512_loadu_si512(hi1 + s1), _mm512_loadu_si512(hi1 + s2)),
                            _mm512_loadu_si512(hi1 + s3), _mm512_loadu_si512(hi1 + s4));
                        const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                        a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                        a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                    }
                }
                _mm512_storeu_si512(dst + off, a0_0);
                _mm512_storeu_si512(dst_hi + off, a1_0);
                _mm512_storeu_si512(dst + off + 64u, a0_1);
                _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
            }
            if (off + 64u <= half) {
                __m512i a0 = acc_chunk ? _mm512_loadu_si512(dst + off) : _mm512_setzero_si512();
                __m512i a1 = acc_chunk ? _mm512_loadu_si512(dst_hi + off) : _mm512_setzero_si512();
                for (uint32_t i = 0u; i < nz; ++i) {
                    const uint8_t* const lo = nz_p[i] + off;
                    const uint8_t* const hi = lo + half;
                    const __m512i f0 = avx512_gfni_zmm_xor3(
                        avx512_gfni_zmm_xor3(_mm512_loadu_si512(lo), _mm512_loadu_si512(lo + s1), _mm512_loadu_si512(lo + s2)),
                        _mm512_loadu_si512(lo + s3), _mm512_loadu_si512(lo + s4));
                    const __m512i f1 = avx512_gfni_zmm_xor3(
                        avx512_gfni_zmm_xor3(_mm512_loadu_si512(hi), _mm512_loadu_si512(hi + s1), _mm512_loadu_si512(hi + s2)),
                        _mm512_loadu_si512(hi + s3), _mm512_loadu_si512(hi + s4));
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(nz_b0[i])));
                    a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(nz_b1a[i]))));
                    a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(nz_bs[i]))));
                }
                _mm512_storeu_si512(dst + off, a0);
                _mm512_storeu_si512(dst_hi + off, a1);
                off += 64u;
            }
            if (off < half) {
                const __mmask64 mk = avx512_gfni_tail_mask(half - off);
                __m512i a0 = acc_chunk ? _mm512_maskz_loadu_epi8(mk, dst + off) : _mm512_setzero_si512();
                __m512i a1 = acc_chunk ? _mm512_maskz_loadu_epi8(mk, dst_hi + off) : _mm512_setzero_si512();
                for (uint32_t i = 0u; i < nz; ++i) {
                    const uint8_t* const lo = nz_p[i] + off;
                    const uint8_t* const hi = lo + half;
                    const __m512i f0 = avx512_gfni_zmm_xor3(
                        avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, lo), _mm512_maskz_loadu_epi8(mk, lo + s1), _mm512_maskz_loadu_epi8(mk, lo + s2)),
                        _mm512_maskz_loadu_epi8(mk, lo + s3), _mm512_maskz_loadu_epi8(mk, lo + s4));
                    const __m512i f1 = avx512_gfni_zmm_xor3(
                        avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, hi), _mm512_maskz_loadu_epi8(mk, hi + s1), _mm512_maskz_loadu_epi8(mk, hi + s2)),
                        _mm512_maskz_loadu_epi8(mk, hi + s3), _mm512_maskz_loadu_epi8(mk, hi + s4));
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(nz_b0[i])));
                    a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(nz_b1a[i]))));
                    a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(nz_bs[i]))));
                }
                _mm512_mask_storeu_epi8(dst + off, mk, a0);
                _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
            }
        } else {
            // 128 B/plane (4 ZMM accs + 4 c8 + 3 vw + 4 temps = 15/32 ZMMs, 0 spills!):
            for (; off + 128u <= half; off += 128u) {
                __m512i a0_0 = acc_chunk ? _mm512_loadu_si512(dst + off) : _mm512_setzero_si512();
                __m512i a1_0 = acc_chunk ? _mm512_loadu_si512(dst_hi + off) : _mm512_setzero_si512();
                __m512i a0_1 = acc_chunk ? _mm512_loadu_si512(dst + off + 64u) : _mm512_setzero_si512();
                __m512i a1_1 = acc_chunk ? _mm512_loadu_si512(dst_hi + off + 64u) : _mm512_setzero_si512();
                for (uint32_t i = 0u; i < nz; ++i) {
                    const uint8_t* const lo = nz_p[i] + off;
                    const uint8_t* const hi = lo + half;
                    const __m512i vw0 = _mm512_set1_epi8(static_cast<char>(nz_b0[i]));
                    const __m512i vw1a = _mm512_set1_epi8(static_cast<char>(nz_b1a[i]));
                    const __m512i vws = _mm512_set1_epi8(static_cast<char>(nz_bs[i]));
                    {
                        const __m512i f0 = avx512_gfni_fold5_ptr(lo, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                        const __m512i f1 = avx512_gfni_fold5_ptr(hi, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                        const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                        a0_0 = avx512_gfni_zmm_xor3(a0_0, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                        a1_0 = avx512_gfni_zmm_xor3(a1_0, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                    }
                    STREAM_AVX512_SCHED_BARRIER();
                    {
                        const __m512i f0 = avx512_gfni_fold5_ptr(lo + 64u, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                        const __m512i f1 = avx512_gfni_fold5_ptr(hi + 64u, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                        const __m512i m = _mm512_gf2p8mul_epi8(f0, vw0);
                        a0_1 = avx512_gfni_zmm_xor3(a0_1, m, _mm512_gf2p8mul_epi8(f1, vw1a));
                        a1_1 = avx512_gfni_zmm_xor3(a1_1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), vws));
                    }
                }
                _mm512_storeu_si512(dst + off, a0_0);
                _mm512_storeu_si512(dst_hi + off, a1_0);
                _mm512_storeu_si512(dst + off + 64u, a0_1);
                _mm512_storeu_si512(dst_hi + off + 64u, a1_1);
            }
            if (off + 64u <= half) {
                __m512i a0 = acc_chunk ? _mm512_loadu_si512(dst + off) : _mm512_setzero_si512();
                __m512i a1 = acc_chunk ? _mm512_loadu_si512(dst_hi + off) : _mm512_setzero_si512();
                for (uint32_t i = 0u; i < nz; ++i) {
                    const uint8_t* const lo = nz_p[i] + off;
                    const uint8_t* const hi = lo + half;
                    const __m512i f0 = avx512_gfni_fold5_ptr(lo, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                    const __m512i f1 = avx512_gfni_fold5_ptr(hi, s1, s2, s3, s4, c8_1, c8_2, c8_3, c8_4);
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(nz_b0[i])));
                    a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(nz_b1a[i]))));
                    a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(nz_bs[i]))));
                }
                _mm512_storeu_si512(dst + off, a0);
                _mm512_storeu_si512(dst_hi + off, a1);
                off += 64u;
            }
            if (off < half) {
                const __mmask64 mk = avx512_gfni_tail_mask(half - off);
                __m512i a0 = acc_chunk ? _mm512_maskz_loadu_epi8(mk, dst + off) : _mm512_setzero_si512();
                __m512i a1 = acc_chunk ? _mm512_maskz_loadu_epi8(mk, dst_hi + off) : _mm512_setzero_si512();
                for (uint32_t i = 0u; i < nz; ++i) {
                    const __m512i f0 = avx512_gfni_fold_d_zmm(nz_p[i], s1, 5u, c8_vec, off, mk);
                    const __m512i f1 = avx512_gfni_fold_d_zmm(nz_p[i], s1, 5u, c8_vec, half + off, mk);
                    const __m512i m = _mm512_gf2p8mul_epi8(f0, _mm512_set1_epi8(static_cast<char>(nz_b0[i])));
                    a0 = avx512_gfni_zmm_xor3(a0, m, _mm512_gf2p8mul_epi8(f1, _mm512_set1_epi8(static_cast<char>(nz_b1a[i]))));
                    a1 = avx512_gfni_zmm_xor3(a1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(f0, f1), _mm512_set1_epi8(static_cast<char>(nz_bs[i]))));
                }
                _mm512_mask_storeu_epi8(dst + off, mk, a0);
                _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
            }
        }
    }
    if (!dst_init) {
        std::memset(dst, 0, coded_bytes);
    }
}

// ============================================================================
// 4. Batched Per-Dst GF(2^16) Scale/Mul-Add (R4 scan & M2-DEC cache patches)
// ============================================================================

void stream_batch_mul_add_gf16_avx512_gfni(uint8_t* const* dsts,
                                           const uint8_t* const* srcs,
                                           const uint16_t* c16s,
                                           uint64_t init_mask,
                                           uint32_t cnt,
                                           size_t coded_bytes) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;

    for (uint32_t i = 0u; i < cnt; ++i) {
        if (i + 2u < cnt) {
            const uint8_t* const ns = srcs[i + 2u];
            const uint8_t* const nd = dsts[i + 2u];
            _mm_prefetch(reinterpret_cast<const char*>(ns), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(ns + half), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(nd), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(nd + half), _MM_HINT_T0);
            if (half >= 256u) {
                _mm_prefetch(reinterpret_cast<const char*>(ns + 256u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(ns + half + 256u), _MM_HINT_T0);
            }
        }
        uint8_t* const d0 = dsts[i];
        uint8_t* const d1 = d0 + half;
        const uint8_t* const s0 = srcs[i];
        const uint8_t* const s1 = s0 + half;
        const uint16_t c = c16s[i];
        const bool is_init = (i < 64u) && (((init_mask >> i) & 1ULL) != 0u);

        if (c == 0u) {
            if (is_init) {
                std::memset(d0, 0, coded_bytes);
            }
            continue;
        }
        if (c == 1u) {
            if (is_init) {
                if (d0 != s0) std::memcpy(d0, s0, coded_bytes);
            } else {
                size_t off = 0u;
                for (; off + 64u <= coded_bytes; off += 64u) {
                    _mm512_storeu_si512(d0 + off, _mm512_xor_si512(_mm512_loadu_si512(d0 + off), _mm512_loadu_si512(s0 + off)));
                }
                if (off < coded_bytes) {
                    const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
                    _mm512_mask_storeu_epi8(d0 + off, mk,
                        _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, d0 + off),
                                         _mm512_maskz_loadu_epi8(mk, s0 + off)));
                }
            }
            continue;
        }
        if (c < 256u) {
            const __m512i vc = _mm512_set1_epi8(static_cast<char>(c));
            size_t off = 0u;
            if (is_init) {
                for (; off + 64u <= coded_bytes; off += 64u) {
                    _mm512_storeu_si512(d0 + off, _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s0 + off), vc));
                }
                if (off < coded_bytes) {
                    const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
                    _mm512_mask_storeu_epi8(d0 + off, mk, _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(mk, s0 + off), vc));
                }
            } else {
                for (; off + 64u <= coded_bytes; off += 64u) {
                    _mm512_storeu_si512(d0 + off,
                        _mm512_xor_si512(_mm512_loadu_si512(d0 + off),
                                         _mm512_gf2p8mul_epi8(_mm512_loadu_si512(s0 + off), vc)));
                }
                if (off < coded_bytes) {
                    const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
                    _mm512_mask_storeu_epi8(d0 + off, mk,
                        _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, d0 + off),
                                         _mm512_gf2p8mul_epi8(_mm512_maskz_loadu_epi8(mk, s0 + off), vc)));
                }
            }
            continue;
        }

        const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
        const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
        const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
        const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));

        size_t off = 0u;
        if (is_init) {
            for (; off + 128u <= half; off += 128u) {
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + off);
                    const __m512i v1 = _mm512_loadu_si512(s1 + off);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    _mm512_storeu_si512(d0 + off, _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(v1, vc1a)));
                    _mm512_storeu_si512(d1 + off, _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs)));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + off + 64u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + off + 64u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    _mm512_storeu_si512(d0 + off + 64u, _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(v1, vc1a)));
                    _mm512_storeu_si512(d1 + off + 64u, _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs)));
                }
            }
            for (; off < half; off += 64u) {
                const __mmask64 mk = avx512_gfni_tail_mask(half - off);
                const __m512i v0 = _mm512_maskz_loadu_epi8(mk, s0 + off);
                const __m512i v1 = _mm512_maskz_loadu_epi8(mk, s1 + off);
                const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                _mm512_mask_storeu_epi8(d0 + off, mk, _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(v1, vc1a)));
                _mm512_mask_storeu_epi8(d1 + off, mk, _mm512_xor_si512(m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs)));
            }
        } else {
            for (; off + 128u <= half; off += 128u) {
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + off);
                    const __m512i v1 = _mm512_loadu_si512(s1 + off);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    _mm512_storeu_si512(d0 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d0 + off), m, _mm512_gf2p8mul_epi8(v1, vc1a)));
                    _mm512_storeu_si512(d1 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d1 + off), m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs)));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + off + 64u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + off + 64u);
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                    _mm512_storeu_si512(d0 + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d0 + off + 64u), m, _mm512_gf2p8mul_epi8(v1, vc1a)));
                    _mm512_storeu_si512(d1 + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d1 + off + 64u), m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs)));
                }
            }
            for (; off < half; off += 64u) {
                const __mmask64 mk = avx512_gfni_tail_mask(half - off);
                const __m512i v0 = _mm512_maskz_loadu_epi8(mk, s0 + off);
                const __m512i v1 = _mm512_maskz_loadu_epi8(mk, s1 + off);
                const __m512i m = _mm512_gf2p8mul_epi8(v0, vc0);
                _mm512_mask_storeu_epi8(d0 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, d0 + off), m, _mm512_gf2p8mul_epi8(v1, vc1a)));
                _mm512_mask_storeu_epi8(d1 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, d1 + off), m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), vcs)));
            }
        }
    }
}

// ============================================================================
// 5. Fused R4 Folded-Bank 1-Src -> d-Dst GF(2^8) Update (d <= 8, fastpath d=5!)
// ============================================================================

void stream_r4_add_d_gf8_avx512_gfni(uint8_t* bank_base,
                                     const uint8_t* src,
                                     const uint8_t* c8s,
                                     uint32_t init_mask,
                                     uint32_t d,
                                     size_t coded_bytes) noexcept {
    if (d == 0u || coded_bytes == 0u) return;

    if (d == 5u && init_mask == 0u && c8s[0] == 1u) {
        uint8_t* const b0 = bank_base + 0u * coded_bytes;
        uint8_t* const b1 = bank_base + 1u * coded_bytes;
        uint8_t* const b2 = bank_base + 2u * coded_bytes;
        uint8_t* const b3 = bank_base + 3u * coded_bytes;
        uint8_t* const b4 = bank_base + 4u * coded_bytes;
        const bool all_one =
            (c8s[0] == 1u && c8s[1] == 1u && c8s[2] == 1u && c8s[3] == 1u && c8s[4] == 1u);
        if (all_one) {
            size_t off = 0u;
            for (; off + 64u <= coded_bytes; off += 64u) {
                const __m512i v = _mm512_loadu_si512(src + off);
                _mm512_storeu_si512(b0 + off, _mm512_xor_si512(_mm512_loadu_si512(b0 + off), v));
                _mm512_storeu_si512(b1 + off, _mm512_xor_si512(_mm512_loadu_si512(b1 + off), v));
                _mm512_storeu_si512(b2 + off, _mm512_xor_si512(_mm512_loadu_si512(b2 + off), v));
                _mm512_storeu_si512(b3 + off, _mm512_xor_si512(_mm512_loadu_si512(b3 + off), v));
                _mm512_storeu_si512(b4 + off, _mm512_xor_si512(_mm512_loadu_si512(b4 + off), v));
            }
            if (off < coded_bytes) {
                const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
                const __m512i v = _mm512_maskz_loadu_epi8(mk, src + off);
                _mm512_mask_storeu_epi8(b0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b0 + off), v));
                _mm512_mask_storeu_epi8(b1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b1 + off), v));
                _mm512_mask_storeu_epi8(b2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b2 + off), v));
                _mm512_mask_storeu_epi8(b3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b3 + off), v));
                _mm512_mask_storeu_epi8(b4 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b4 + off), v));
            }
            return;
        }
        const __m512i vc1 = _mm512_set1_epi8(static_cast<char>(c8s[1]));
        const __m512i vc2 = _mm512_set1_epi8(static_cast<char>(c8s[2]));
        const __m512i vc3 = _mm512_set1_epi8(static_cast<char>(c8s[3]));
        const __m512i vc4 = _mm512_set1_epi8(static_cast<char>(c8s[4]));
        size_t off = 0u;
        for (; off + 64u <= coded_bytes; off += 64u) {
            const __m512i v = _mm512_loadu_si512(src + off);
            _mm512_storeu_si512(b0 + off, _mm512_xor_si512(_mm512_loadu_si512(b0 + off), v));
            _mm512_storeu_si512(b1 + off, _mm512_xor_si512(_mm512_loadu_si512(b1 + off), _mm512_gf2p8mul_epi8(v, vc1)));
            _mm512_storeu_si512(b2 + off, _mm512_xor_si512(_mm512_loadu_si512(b2 + off), _mm512_gf2p8mul_epi8(v, vc2)));
            _mm512_storeu_si512(b3 + off, _mm512_xor_si512(_mm512_loadu_si512(b3 + off), _mm512_gf2p8mul_epi8(v, vc3)));
            _mm512_storeu_si512(b4 + off, _mm512_xor_si512(_mm512_loadu_si512(b4 + off), _mm512_gf2p8mul_epi8(v, vc4)));
        }
        if (off < coded_bytes) {
            const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
            const __m512i v = _mm512_maskz_loadu_epi8(mk, src + off);
            _mm512_mask_storeu_epi8(b0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b0 + off), v));
            _mm512_mask_storeu_epi8(b1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b1 + off), _mm512_gf2p8mul_epi8(v, vc1)));
            _mm512_mask_storeu_epi8(b2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b2 + off), _mm512_gf2p8mul_epi8(v, vc2)));
            _mm512_mask_storeu_epi8(b3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b3 + off), _mm512_gf2p8mul_epi8(v, vc3)));
            _mm512_mask_storeu_epi8(b4 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, b4 + off), _mm512_gf2p8mul_epi8(v, vc4)));
        }
        return;
    }

    for (size_t off = 0u; off < coded_bytes; off += 64u) {
        const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
        const __m512i v = _mm512_maskz_loadu_epi8(mk, src + off);
        for (uint32_t h = 0u; h < d && h < 8u; ++h) {
            uint8_t* const bh = bank_base + static_cast<size_t>(h) * coded_bytes + off;
            const __m512i prod = (c8s[h] == 1u)
                                     ? v
                                     : _mm512_gf2p8mul_epi8(v, _mm512_set1_epi8(static_cast<char>(c8s[h])));
            const bool init = ((init_mask >> h) & 1u) != 0u;
            const __m512i out = init ? prod : _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, bh), prod);
            _mm512_mask_storeu_epi8(bh, mk, out);
        }
    }
}

// ============================================================================
// 6. Fused In-Place R4 Class Fold (d contiguous slots, 0 scratch / 0 memcpy!)
// ============================================================================

void stream_r4_fold_class_gf8_avx512_gfni(uint8_t* class_base,
                                          uint32_t d,
                                          const uint8_t* rho_pows,
                                          size_t coded_bytes) noexcept {
    if (d <= 1u || coded_bytes == 0u) return;

    if (d == 5u) {
        uint8_t* const b0 = class_base + 0u * coded_bytes;
        uint8_t* const b1 = class_base + 1u * coded_bytes;
        uint8_t* const b2 = class_base + 2u * coded_bytes;
        uint8_t* const b3 = class_base + 3u * coded_bytes;
        uint8_t* const b4 = class_base + 4u * coded_bytes;
        const __m512i r1 = _mm512_set1_epi8(static_cast<char>(rho_pows[1]));
        const __m512i r2 = _mm512_set1_epi8(static_cast<char>(rho_pows[2]));
        const __m512i r3 = _mm512_set1_epi8(static_cast<char>(rho_pows[3]));
        const __m512i r4 = _mm512_set1_epi8(static_cast<char>(rho_pows[4]));

        size_t off = 0u;
        for (; off + 64u <= coded_bytes; off += 64u) {
            const __m512i x0 = _mm512_loadu_si512(b0 + off);
            const __m512i x1 = _mm512_loadu_si512(b1 + off);
            const __m512i x2 = _mm512_loadu_si512(b2 + off);
            const __m512i x3 = _mm512_loadu_si512(b3 + off);
            const __m512i x4 = _mm512_loadu_si512(b4 + off);

            const __m512i f0 = avx512_gfni_zmm_xor3(avx512_gfni_zmm_xor3(x0, x1, x2), x3, x4);
            const __m512i f1 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r1), _mm512_gf2p8mul_epi8(x2, r2)),
                _mm512_gf2p8mul_epi8(x3, r3), _mm512_gf2p8mul_epi8(x4, r4));
            const __m512i f2 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r2), _mm512_gf2p8mul_epi8(x2, r4)),
                _mm512_gf2p8mul_epi8(x3, r1), _mm512_gf2p8mul_epi8(x4, r3));
            const __m512i f3 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r3), _mm512_gf2p8mul_epi8(x2, r1)),
                _mm512_gf2p8mul_epi8(x3, r4), _mm512_gf2p8mul_epi8(x4, r2));
            const __m512i f4 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r4), _mm512_gf2p8mul_epi8(x2, r3)),
                _mm512_gf2p8mul_epi8(x3, r2), _mm512_gf2p8mul_epi8(x4, r1));

            _mm512_storeu_si512(b0 + off, f0);
            _mm512_storeu_si512(b1 + off, f1);
            _mm512_storeu_si512(b2 + off, f2);
            _mm512_storeu_si512(b3 + off, f3);
            _mm512_storeu_si512(b4 + off, f4);
        }
        if (off < coded_bytes) {
            const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
            const __m512i x0 = _mm512_maskz_loadu_epi8(mk, b0 + off);
            const __m512i x1 = _mm512_maskz_loadu_epi8(mk, b1 + off);
            const __m512i x2 = _mm512_maskz_loadu_epi8(mk, b2 + off);
            const __m512i x3 = _mm512_maskz_loadu_epi8(mk, b3 + off);
            const __m512i x4 = _mm512_maskz_loadu_epi8(mk, b4 + off);

            const __m512i f0 = avx512_gfni_zmm_xor3(avx512_gfni_zmm_xor3(x0, x1, x2), x3, x4);
            const __m512i f1 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r1), _mm512_gf2p8mul_epi8(x2, r2)),
                _mm512_gf2p8mul_epi8(x3, r3), _mm512_gf2p8mul_epi8(x4, r4));
            const __m512i f2 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r2), _mm512_gf2p8mul_epi8(x2, r4)),
                _mm512_gf2p8mul_epi8(x3, r1), _mm512_gf2p8mul_epi8(x4, r3));
            const __m512i f3 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r3), _mm512_gf2p8mul_epi8(x2, r1)),
                _mm512_gf2p8mul_epi8(x3, r4), _mm512_gf2p8mul_epi8(x4, r2));
            const __m512i f4 = avx512_gfni_zmm_xor3(
                avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r4), _mm512_gf2p8mul_epi8(x2, r3)),
                _mm512_gf2p8mul_epi8(x3, r2), _mm512_gf2p8mul_epi8(x4, r1));

            _mm512_mask_storeu_epi8(b0 + off, mk, f0);
            _mm512_mask_storeu_epi8(b1 + off, mk, f1);
            _mm512_mask_storeu_epi8(b2 + off, mk, f2);
            _mm512_mask_storeu_epi8(b3 + off, mk, f3);
            _mm512_mask_storeu_epi8(b4 + off, mk, f4);
        }
        return;
    }

    if (d == 3u) {
        uint8_t* const b0 = class_base + 0u * coded_bytes;
        uint8_t* const b1 = class_base + 1u * coded_bytes;
        uint8_t* const b2 = class_base + 2u * coded_bytes;
        const __m512i r1 = _mm512_set1_epi8(static_cast<char>(rho_pows[1]));
        const __m512i r2 = _mm512_set1_epi8(static_cast<char>(rho_pows[2]));

        for (size_t off = 0u; off < coded_bytes; off += 64u) {
            const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
            const __m512i x0 = _mm512_maskz_loadu_epi8(mk, b0 + off);
            const __m512i x1 = _mm512_maskz_loadu_epi8(mk, b1 + off);
            const __m512i x2 = _mm512_maskz_loadu_epi8(mk, b2 + off);

            const __m512i f0 = avx512_gfni_zmm_xor3(x0, x1, x2);
            const __m512i f1 = avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r1), _mm512_gf2p8mul_epi8(x2, r2));
            const __m512i f2 = avx512_gfni_zmm_xor3(x0, _mm512_gf2p8mul_epi8(x1, r2), _mm512_gf2p8mul_epi8(x2, r1));
            _mm512_mask_storeu_epi8(b0 + off, mk, f0);
            _mm512_mask_storeu_epi8(b1 + off, mk, f1);
            _mm512_mask_storeu_epi8(b2 + off, mk, f2);
        }
        return;
    }

    // General d <= 8 fallback (YMM/scalar, zero ZMM stack arrays!).
    size_t off = 0u;
    for (; off + 32u <= coded_bytes; off += 32u) {
        __m256i x[8];
        for (uint32_t k = 0u; k < d && k < 8u; ++k) {
            x[k] = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(class_base + static_cast<size_t>(k) * coded_bytes + off));
        }
        for (uint32_t h = 0u; h < d && h < 8u; ++h) {
            __m256i fh = x[0];
            uint32_t hk = h;
            for (uint32_t k = 1u; k < d && k < 8u; ++k) {
                fh = _mm256_xor_si256(
                    fh, (hk == 0u) ? x[k] : _mm256_gf2p8mul_epi8(x[k], _mm256_set1_epi8(static_cast<char>(rho_pows[hk]))));
                hk += h;
                if (hk >= d) hk -= d;
            }
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(class_base + static_cast<size_t>(h) * coded_bytes + off), fh);
        }
    }
    for (; off < coded_bytes; ++off) {
        uint8_t x[8];
        for (uint32_t k = 0u; k < d && k < 8u; ++k) {
            x[k] = class_base[static_cast<size_t>(k) * coded_bytes + off];
        }
        for (uint32_t h = 0u; h < d && h < 8u; ++h) {
            uint8_t fh = x[0];
            uint32_t hk = h;
            for (uint32_t k = 1u; k < d && k < 8u; ++k) {
                fh = static_cast<uint8_t>(fh ^ ((hk == 0u) ? x[k] : avx512_gfni_gf8_mul_rt(x[k], rho_pows[hk])));
                hk += h;
                if (hk >= d) hk -= d;
            }
            class_base[static_cast<size_t>(h) * coded_bytes + off] = fh;
        }
    }
}

// ============================================================================
// 7. Fused 1-Pass Steady-State R4 add_source (r_delay==4, m_mom==4, eviction)
// ============================================================================

template <bool AccumEv>
static CHEETAH_FORCE_INLINE void stream_r4_add_src_fused_avx512_gfni_impl(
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
    const uint8_t z2 = avx512_gfni_gf8_mul_rt(z1, z1);
    const uint8_t z3 = avx512_gfni_gf8_mul_rt(z2, z1);
    const __m512i vz1 = _mm512_set1_epi8(static_cast<char>(z1));
    const __m512i vz2 = _mm512_set1_epi8(static_cast<char>(z2));
    const __m512i vz3 = _mm512_set1_epi8(static_cast<char>(z3));

    const uint8_t eb0 = static_cast<uint8_t>(ev_c16 & 0xFFu);
    const uint8_t eb1 = static_cast<uint8_t>(ev_c16 >> 8u);
    const __m512i ev0 = _mm512_set1_epi8(static_cast<char>(eb0));
    const __m512i ev1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[eb1]));
    const __m512i evs = _mm512_set1_epi8(static_cast<char>(eb0 ^ eb1));

    const uint8_t ib0 = static_cast<uint8_t>(in_c16 & 0xFFu);
    const uint8_t ib1 = static_cast<uint8_t>(in_c16 >> 8u);
    const __m512i in0 = _mm512_set1_epi8(static_cast<char>(ib0));
    const __m512i in1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[ib1]));
    const __m512i ins = _mm512_set1_epi8(static_cast<char>(ib0 ^ ib1));

    size_t off = 0u;
    for (; off + 64u <= half; off += 64u) {
        const size_t off_hi = half + off;

        const __m512i n0 = _mm512_loadu_si512(data + off);
        const __m512i n1 = _mm512_loadu_si512(data + off_hi);
        const __m512i o0 = _mm512_loadu_si512(raw_p + off);
        const __m512i o1 = _mm512_loadu_si512(raw_p + off_hi);

        _mm512_storeu_si512(raw_p + off, n0);
        _mm512_storeu_si512(raw_p + off_hi, n1);

        {
            const __m512i mn = _mm512_gf2p8mul_epi8(n0, in0);
            _mm512_storeu_si512(new_delay + off, _mm512_xor_si512(mn, _mm512_gf2p8mul_epi8(n1, in1a)));
            _mm512_storeu_si512(new_delay + off_hi, _mm512_xor_si512(mn, _mm512_gf2p8mul_epi8(_mm512_xor_si512(n0, n1), ins)));
        }
        {
            const __m512i mo = _mm512_gf2p8mul_epi8(o0, ev0);
            if constexpr (AccumEv) {
                _mm512_storeu_si512(old_delay + off,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(old_delay + off), mo, _mm512_gf2p8mul_epi8(o1, ev1a)));
                _mm512_storeu_si512(old_delay + off_hi,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(old_delay + off_hi), mo, _mm512_gf2p8mul_epi8(_mm512_xor_si512(o0, o1), evs)));
            } else {
                _mm512_storeu_si512(old_delay + off, _mm512_xor_si512(mo, _mm512_gf2p8mul_epi8(o1, ev1a)));
                _mm512_storeu_si512(old_delay + off_hi, _mm512_xor_si512(mo, _mm512_gf2p8mul_epi8(_mm512_xor_si512(o0, o1), evs)));
            }
        }

        const __m512i d0 = _mm512_xor_si512(n0, o0);
        const __m512i d1 = _mm512_xor_si512(n1, o1);
        _mm512_storeu_si512(m0 + off, _mm512_xor_si512(_mm512_loadu_si512(m0 + off), d0));
        _mm512_storeu_si512(m0 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m0 + off_hi), d1));
        if (z1 != 0u) {
            _mm512_storeu_si512(m1 + off, _mm512_xor_si512(_mm512_loadu_si512(m1 + off), _mm512_gf2p8mul_epi8(d0, vz1)));
            _mm512_storeu_si512(m1 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m1 + off_hi), _mm512_gf2p8mul_epi8(d1, vz1)));
            _mm512_storeu_si512(m2 + off, _mm512_xor_si512(_mm512_loadu_si512(m2 + off), _mm512_gf2p8mul_epi8(d0, vz2)));
            _mm512_storeu_si512(m2 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m2 + off_hi), _mm512_gf2p8mul_epi8(d1, vz2)));
            _mm512_storeu_si512(m3 + off, _mm512_xor_si512(_mm512_loadu_si512(m3 + off), _mm512_gf2p8mul_epi8(d0, vz3)));
            _mm512_storeu_si512(m3 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m3 + off_hi), _mm512_gf2p8mul_epi8(d1, vz3)));
        }
    }
    if (off < half) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        const size_t off_hi = half + off;

        const __m512i n0 = _mm512_maskz_loadu_epi8(mk, data + off);
        const __m512i n1 = _mm512_maskz_loadu_epi8(mk, data + off_hi);
        const __m512i o0 = _mm512_maskz_loadu_epi8(mk, raw_p + off);
        const __m512i o1 = _mm512_maskz_loadu_epi8(mk, raw_p + off_hi);

        _mm512_mask_storeu_epi8(raw_p + off, mk, n0);
        _mm512_mask_storeu_epi8(raw_p + off_hi, mk, n1);

        {
            const __m512i mn = _mm512_gf2p8mul_epi8(n0, in0);
            _mm512_mask_storeu_epi8(new_delay + off, mk,
                _mm512_xor_si512(mn, _mm512_gf2p8mul_epi8(n1, in1a)));
            _mm512_mask_storeu_epi8(new_delay + off_hi, mk,
                _mm512_xor_si512(mn, _mm512_gf2p8mul_epi8(_mm512_xor_si512(n0, n1), ins)));
        }
        {
            const __m512i mo = _mm512_gf2p8mul_epi8(o0, ev0);
            if constexpr (AccumEv) {
                _mm512_mask_storeu_epi8(old_delay + off, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, old_delay + off), mo,
                                         _mm512_gf2p8mul_epi8(o1, ev1a)));
                _mm512_mask_storeu_epi8(old_delay + off_hi, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, old_delay + off_hi), mo,
                                         _mm512_gf2p8mul_epi8(_mm512_xor_si512(o0, o1), evs)));
            } else {
                _mm512_mask_storeu_epi8(old_delay + off, mk,
                    _mm512_xor_si512(mo, _mm512_gf2p8mul_epi8(o1, ev1a)));
                _mm512_mask_storeu_epi8(old_delay + off_hi, mk,
                    _mm512_xor_si512(mo, _mm512_gf2p8mul_epi8(_mm512_xor_si512(o0, o1), evs)));
            }
        }

        const __m512i d0 = _mm512_xor_si512(n0, o0);
        const __m512i d1 = _mm512_xor_si512(n1, o1);
        _mm512_mask_storeu_epi8(m0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off), d0));
        _mm512_mask_storeu_epi8(m0 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off_hi), d1));
        if (z1 != 0u) {
            _mm512_mask_storeu_epi8(m1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off), _mm512_gf2p8mul_epi8(d0, vz1)));
            _mm512_mask_storeu_epi8(m1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off_hi), _mm512_gf2p8mul_epi8(d1, vz1)));
            _mm512_mask_storeu_epi8(m2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off), _mm512_gf2p8mul_epi8(d0, vz2)));
            _mm512_mask_storeu_epi8(m2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off_hi), _mm512_gf2p8mul_epi8(d1, vz2)));
            _mm512_mask_storeu_epi8(m3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off), _mm512_gf2p8mul_epi8(d0, vz3)));
            _mm512_mask_storeu_epi8(m3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off_hi), _mm512_gf2p8mul_epi8(d1, vz3)));
        }
    }
}

void stream_r4_add_src_fused_avx512_gfni(uint8_t* raw_p,
                                         uint8_t* mom_base,
                                         uint8_t* old_delay,
                                         uint8_t* new_delay,
                                         const uint8_t* data,
                                         uint8_t z_s,
                                         uint16_t ev_c16,
                                         uint16_t in_c16,
                                         size_t coded_bytes) noexcept {
    stream_r4_add_src_fused_avx512_gfni_impl<true>(raw_p, mom_base, old_delay, new_delay,
                                                   data, z_s, ev_c16, in_c16, coded_bytes);
}

void stream_r4_add_src_r0_fused_avx512_gfni(uint8_t* raw_p,
                                            uint8_t* mom_base,
                                            uint8_t* ev_dst,
                                            uint8_t* in_dst,
                                            const uint8_t* data,
                                            uint8_t z_s,
                                            uint16_t ev_c16,
                                            uint16_t in_c16,
                                            size_t coded_bytes) noexcept {
    stream_r4_add_src_fused_avx512_gfni_impl<false>(raw_p, mom_base, ev_dst, in_dst,
                                                    data, z_s, ev_c16, in_c16, coded_bytes);
}

// ============================================================================
// 8. Fused 1-Pass Linear M2-DEC Cache Rebuild Chunk (GF16 bin + GF8 moments!)
// ============================================================================

void stream_m2_rebuild_chunk_avx512_gfni(uint8_t* cache_base,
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
        // 1-pass per-packet fused rebuild: reads each ring packet ONCE (crucial when ring_data is L3-cold!),
        // hoists all GF16/GF8 broadcasts once per packet, and updates L1D-hot moments m0..m3 (0 ZMM spills!).
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (i + 2u < cnt) {
                const uint8_t* const ns = srcs[i + 2u];
                _mm_prefetch(reinterpret_cast<const char*>(ns), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(ns + half), _MM_HINT_T0);
            }
            const uint8_t* const src = srcs[i];
            uint8_t* const bin0 = cache_base + static_cast<size_t>(dst_bins[i]) * coded_bytes;
            uint8_t* const bin1 = bin0 + half;
            const uint16_t c16 = c16s[i];
            const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
            const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
            const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
            const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));

            const uint8_t z1 = z8s[i];
            const uint8_t z2 = avx512_gfni_gf8_mul_rt(z1, z1);
            const uint8_t z3 = avx512_gfni_gf8_mul_rt(z2, z1);
            const __m512i vz1 = _mm512_set1_epi8(static_cast<char>(z1));
            const __m512i vz2 = _mm512_set1_epi8(static_cast<char>(z2));
            const __m512i vz3 = _mm512_set1_epi8(static_cast<char>(z3));

            size_t off = 0u;
            for (; off + 64u <= half; off += 64u) {
                const size_t off_hi = half + off;
                const __m512i s0 = _mm512_loadu_si512(src + off);
                const __m512i s1 = _mm512_loadu_si512(src + off_hi);

                const __m512i mc = _mm512_gf2p8mul_epi8(s0, vc0);
                _mm512_storeu_si512(bin0 + off,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(bin0 + off), mc,
                                         _mm512_gf2p8mul_epi8(s1, vc1a)));
                _mm512_storeu_si512(bin1 + off,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(bin1 + off), mc,
                                         _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), vcs)));

                _mm512_storeu_si512(m0 + off, _mm512_xor_si512(_mm512_loadu_si512(m0 + off), s0));
                _mm512_storeu_si512(m0 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m0 + off_hi), s1));
                if (z1 != 0u) {
                    _mm512_storeu_si512(m1 + off, _mm512_xor_si512(_mm512_loadu_si512(m1 + off), _mm512_gf2p8mul_epi8(s0, vz1)));
                    _mm512_storeu_si512(m1 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m1 + off_hi), _mm512_gf2p8mul_epi8(s1, vz1)));
                    _mm512_storeu_si512(m2 + off, _mm512_xor_si512(_mm512_loadu_si512(m2 + off), _mm512_gf2p8mul_epi8(s0, vz2)));
                    _mm512_storeu_si512(m2 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m2 + off_hi), _mm512_gf2p8mul_epi8(s1, vz2)));
                    _mm512_storeu_si512(m3 + off, _mm512_xor_si512(_mm512_loadu_si512(m3 + off), _mm512_gf2p8mul_epi8(s0, vz3)));
                    _mm512_storeu_si512(m3 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m3 + off_hi), _mm512_gf2p8mul_epi8(s1, vz3)));
                }
            }
            if (off < half) {
                const __mmask64 mk = avx512_gfni_tail_mask(half - off);
                const size_t off_hi = half + off;
                const __m512i s0 = _mm512_maskz_loadu_epi8(mk, src + off);
                const __m512i s1 = _mm512_maskz_loadu_epi8(mk, src + off_hi);

                const __m512i mc = _mm512_gf2p8mul_epi8(s0, vc0);
                _mm512_mask_storeu_epi8(bin0 + off, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, bin0 + off), mc,
                                         _mm512_gf2p8mul_epi8(s1, vc1a)));
                _mm512_mask_storeu_epi8(bin1 + off, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, bin1 + off), mc,
                                         _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), vcs)));

                _mm512_mask_storeu_epi8(m0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off), s0));
                _mm512_mask_storeu_epi8(m0 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off_hi), s1));
                if (z1 != 0u) {
                    _mm512_mask_storeu_epi8(m1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off), _mm512_gf2p8mul_epi8(s0, vz1)));
                    _mm512_mask_storeu_epi8(m1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off_hi), _mm512_gf2p8mul_epi8(s1, vz1)));
                    _mm512_mask_storeu_epi8(m2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off), _mm512_gf2p8mul_epi8(s0, vz2)));
                    _mm512_mask_storeu_epi8(m2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off_hi), _mm512_gf2p8mul_epi8(s1, vz2)));
                    _mm512_mask_storeu_epi8(m3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off), _mm512_gf2p8mul_epi8(s0, vz3)));
                    _mm512_mask_storeu_epi8(m3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off_hi), _mm512_gf2p8mul_epi8(s1, vz3)));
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
        const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
        const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
        const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));

        const uint8_t z1 = z8s[i];
        const uint8_t z2 = avx512_gfni_gf8_mul_rt(z1, z1);
        const uint8_t z3 = avx512_gfni_gf8_mul_rt(z2, z1);
        const uint8_t z4 = avx512_gfni_gf8_mul_rt(z3, z1);
        const uint8_t z5 = avx512_gfni_gf8_mul_rt(z4, z1);
        for (size_t off = 0u; off < half; off += 64u) {
            const __mmask64 mk = avx512_gfni_tail_mask(half - off);
            const size_t off_hi = half + off;
            const __m512i s0 = _mm512_maskz_loadu_epi8(mk, src + off);
            const __m512i s1 = _mm512_maskz_loadu_epi8(mk, src + off_hi);

            const __m512i mc = _mm512_gf2p8mul_epi8(s0, vc0);
            _mm512_mask_storeu_epi8(bin0 + off, mk,
                avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, bin0 + off), mc,
                                     _mm512_gf2p8mul_epi8(s1, vc1a)));
            _mm512_mask_storeu_epi8(bin1 + off, mk,
                avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, bin1 + off), mc,
                                     _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), vcs)));

            if (m_mom > 0u) {
                uint8_t* const m0 = mom_base;
                _mm512_mask_storeu_epi8(m0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off), s0));
                _mm512_mask_storeu_epi8(m0 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off_hi), s1));
            }
            if (z1 != 0u) {
                if (m_mom > 1u) {
                    uint8_t* const m1 = mom_base + 1u * coded_bytes;
                    const __m512i vz = _mm512_set1_epi8(static_cast<char>(z1));
                    _mm512_mask_storeu_epi8(m1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off), _mm512_gf2p8mul_epi8(s0, vz)));
                    _mm512_mask_storeu_epi8(m1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off_hi), _mm512_gf2p8mul_epi8(s1, vz)));
                }
                if (m_mom > 2u) {
                    uint8_t* const m2 = mom_base + 2u * coded_bytes;
                    const __m512i vz = _mm512_set1_epi8(static_cast<char>(z2));
                    _mm512_mask_storeu_epi8(m2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off), _mm512_gf2p8mul_epi8(s0, vz)));
                    _mm512_mask_storeu_epi8(m2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off_hi), _mm512_gf2p8mul_epi8(s1, vz)));
                }
                if (m_mom > 3u) {
                    uint8_t* const m3 = mom_base + 3u * coded_bytes;
                    const __m512i vz = _mm512_set1_epi8(static_cast<char>(z3));
                    _mm512_mask_storeu_epi8(m3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off), _mm512_gf2p8mul_epi8(s0, vz)));
                    _mm512_mask_storeu_epi8(m3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off_hi), _mm512_gf2p8mul_epi8(s1, vz)));
                }
                if (m_mom > 4u) {
                    uint8_t* const m4 = mom_base + 4u * coded_bytes;
                    const __m512i vz = _mm512_set1_epi8(static_cast<char>(z4));
                    _mm512_mask_storeu_epi8(m4 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m4 + off), _mm512_gf2p8mul_epi8(s0, vz)));
                    _mm512_mask_storeu_epi8(m4 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m4 + off_hi), _mm512_gf2p8mul_epi8(s1, vz)));
                }
                if (m_mom > 5u) {
                    uint8_t* const m5 = mom_base + 5u * coded_bytes;
                    const __m512i vz = _mm512_set1_epi8(static_cast<char>(z5));
                    _mm512_mask_storeu_epi8(m5 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m5 + off), _mm512_gf2p8mul_epi8(s0, vz)));
                    _mm512_mask_storeu_epi8(m5 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m5 + off_hi), _mm512_gf2p8mul_epi8(s1, vz)));
                }
            }
        }
    }
}

// ============================================================================
// 8b. Matched-Pair Unfolded & Folded d==5 M2-DEC Cache Patch Kernels (0 Spills!)
// ============================================================================

void stream_m2_patch_pair_unfolded_avx512_gfni(uint8_t* cache_base,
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
        if (i + 1u < pair_cnt) {
            _mm_prefetch(reinterpret_cast<const char*>(srcs_a[i + 1u]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(srcs_b[i + 1u]), _MM_HINT_T0);
        }
        const uint8_t* const sa = srcs_a[i];
        const uint8_t* const sb = srcs_b[i];
        uint8_t* const ba0 = cache_base + static_cast<size_t>(dst_bins_a[i]) * coded_bytes;
        uint8_t* const ba1 = ba0 + half;
        uint8_t* const bb0 = cache_base + static_cast<size_t>(dst_bins_b[i]) * coded_bytes;
        uint8_t* const bb1 = bb0 + half;

        const uint16_t ca = c16s_a[i];
        const uint8_t ab0 = static_cast<uint8_t>(ca & 0xFFu);
        const uint8_t ab1 = static_cast<uint8_t>(ca >> 8u);
        const __m512i va0 = _mm512_set1_epi8(static_cast<char>(ab0));
        const __m512i va1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[ab1]));
        const __m512i vas = _mm512_set1_epi8(static_cast<char>(ab0 ^ ab1));

        const uint16_t cb = c16s_b[i];
        const uint8_t bb0c = static_cast<uint8_t>(cb & 0xFFu);
        const uint8_t bb1c = static_cast<uint8_t>(cb >> 8u);
        const __m512i vb0 = _mm512_set1_epi8(static_cast<char>(bb0c));
        const __m512i vb1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[bb1c]));
        const __m512i vbs = _mm512_set1_epi8(static_cast<char>(bb0c ^ bb1c));

        const uint8_t z1 = z8s[i];
        const uint8_t z2 = avx512_gfni_gf8_mul_rt(z1, z1);
        const uint8_t z3 = avx512_gfni_gf8_mul_rt(z2, z1);
        const __m512i vz1 = _mm512_set1_epi8(static_cast<char>(z1));
        const __m512i vz2 = _mm512_set1_epi8(static_cast<char>(z2));
        const __m512i vz3 = _mm512_set1_epi8(static_cast<char>(z3));

        size_t off = 0u;
        for (; off + 64u <= half; off += 64u) {
            const size_t off_hi = half + off;
            const __m512i x0 = _mm512_loadu_si512(sa + off);
            const __m512i x1 = _mm512_loadu_si512(sa + off_hi);
            {
                const __m512i ma = _mm512_gf2p8mul_epi8(x0, va0);
                _mm512_storeu_si512(ba0 + off,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(ba0 + off), ma, _mm512_gf2p8mul_epi8(x1, va1a)));
                _mm512_storeu_si512(ba1 + off,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(ba1 + off), ma,
                                         _mm512_gf2p8mul_epi8(_mm512_xor_si512(x0, x1), vas)));
            }
            const __m512i y0 = _mm512_loadu_si512(sb + off);
            const __m512i y1 = _mm512_loadu_si512(sb + off_hi);
            {
                const __m512i mb = _mm512_gf2p8mul_epi8(y0, vb0);
                _mm512_storeu_si512(bb0 + off,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(bb0 + off), mb, _mm512_gf2p8mul_epi8(y1, vb1a)));
                _mm512_storeu_si512(bb1 + off,
                    avx512_gfni_zmm_xor3(_mm512_loadu_si512(bb1 + off), mb,
                                         _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), vbs)));
            }
            const __m512i d0 = _mm512_xor_si512(x0, y0);
            const __m512i d1 = _mm512_xor_si512(x1, y1);
            _mm512_storeu_si512(m0 + off, _mm512_xor_si512(_mm512_loadu_si512(m0 + off), d0));
            _mm512_storeu_si512(m0 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m0 + off_hi), d1));
            if (z1 != 0u) {
                _mm512_storeu_si512(m1 + off, _mm512_xor_si512(_mm512_loadu_si512(m1 + off), _mm512_gf2p8mul_epi8(d0, vz1)));
                _mm512_storeu_si512(m1 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m1 + off_hi), _mm512_gf2p8mul_epi8(d1, vz1)));
                _mm512_storeu_si512(m2 + off, _mm512_xor_si512(_mm512_loadu_si512(m2 + off), _mm512_gf2p8mul_epi8(d0, vz2)));
                _mm512_storeu_si512(m2 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m2 + off_hi), _mm512_gf2p8mul_epi8(d1, vz2)));
                _mm512_storeu_si512(m3 + off, _mm512_xor_si512(_mm512_loadu_si512(m3 + off), _mm512_gf2p8mul_epi8(d0, vz3)));
                _mm512_storeu_si512(m3 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m3 + off_hi), _mm512_gf2p8mul_epi8(d1, vz3)));
            }
        }
        if (off < half) {
            const __mmask64 mk = avx512_gfni_tail_mask(half - off);
            const size_t off_hi = half + off;
            const __m512i x0 = _mm512_maskz_loadu_epi8(mk, sa + off);
            const __m512i x1 = _mm512_maskz_loadu_epi8(mk, sa + off_hi);
            {
                const __m512i ma = _mm512_gf2p8mul_epi8(x0, va0);
                _mm512_mask_storeu_epi8(ba0 + off, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, ba0 + off), ma, _mm512_gf2p8mul_epi8(x1, va1a)));
                _mm512_mask_storeu_epi8(ba1 + off, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, ba1 + off), ma,
                                         _mm512_gf2p8mul_epi8(_mm512_xor_si512(x0, x1), vas)));
            }
            const __m512i y0 = _mm512_maskz_loadu_epi8(mk, sb + off);
            const __m512i y1 = _mm512_maskz_loadu_epi8(mk, sb + off_hi);
            {
                const __m512i mb = _mm512_gf2p8mul_epi8(y0, vb0);
                _mm512_mask_storeu_epi8(bb0 + off, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, bb0 + off), mb, _mm512_gf2p8mul_epi8(y1, vb1a)));
                _mm512_mask_storeu_epi8(bb1 + off, mk,
                    avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, bb1 + off), mb,
                                         _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), vbs)));
            }
            const __m512i d0 = _mm512_xor_si512(x0, y0);
            const __m512i d1 = _mm512_xor_si512(x1, y1);
            _mm512_mask_storeu_epi8(m0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off), d0));
            _mm512_mask_storeu_epi8(m0 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off_hi), d1));
            if (z1 != 0u) {
                _mm512_mask_storeu_epi8(m1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off), _mm512_gf2p8mul_epi8(d0, vz1)));
                _mm512_mask_storeu_epi8(m1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off_hi), _mm512_gf2p8mul_epi8(d1, vz1)));
                _mm512_mask_storeu_epi8(m2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off), _mm512_gf2p8mul_epi8(d0, vz2)));
                _mm512_mask_storeu_epi8(m2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off_hi), _mm512_gf2p8mul_epi8(d1, vz2)));
                _mm512_mask_storeu_epi8(m3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off), _mm512_gf2p8mul_epi8(d0, vz3)));
                _mm512_mask_storeu_epi8(m3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off_hi), _mm512_gf2p8mul_epi8(d1, vz3)));
            }
        }
    }
}

static inline void avx512_gfni_folded5_add_full(
    uint8_t* const cb, size_t S, size_t off, size_t off_hi,
    const __m512i t0, const __m512i t1, uint8_t k,
    const __m512i rc1, const __m512i rc2, const __m512i rc3, const __m512i rc4) noexcept {
    uint8_t* const c0 = cb;
    uint8_t* const c1 = cb + S;
    uint8_t* const c2 = cb + 2u * S;
    uint8_t* const c3 = cb + 3u * S;
    uint8_t* const c4 = cb + 4u * S;
    _mm512_storeu_si512(c0 + off, _mm512_xor_si512(_mm512_loadu_si512(c0 + off), t0));
    _mm512_storeu_si512(c0 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c0 + off_hi), t1));
    if (k == 0u) {
        _mm512_storeu_si512(c1 + off, _mm512_xor_si512(_mm512_loadu_si512(c1 + off), t0));
        _mm512_storeu_si512(c1 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c1 + off_hi), t1));
        _mm512_storeu_si512(c2 + off, _mm512_xor_si512(_mm512_loadu_si512(c2 + off), t0));
        _mm512_storeu_si512(c2 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c2 + off_hi), t1));
        _mm512_storeu_si512(c3 + off, _mm512_xor_si512(_mm512_loadu_si512(c3 + off), t0));
        _mm512_storeu_si512(c3 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c3 + off_hi), t1));
        _mm512_storeu_si512(c4 + off, _mm512_xor_si512(_mm512_loadu_si512(c4 + off), t0));
        _mm512_storeu_si512(c4 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c4 + off_hi), t1));
    } else {
        _mm512_storeu_si512(c1 + off, _mm512_xor_si512(_mm512_loadu_si512(c1 + off), _mm512_gf2p8mul_epi8(t0, rc1)));
        _mm512_storeu_si512(c1 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c1 + off_hi), _mm512_gf2p8mul_epi8(t1, rc1)));
        _mm512_storeu_si512(c2 + off, _mm512_xor_si512(_mm512_loadu_si512(c2 + off), _mm512_gf2p8mul_epi8(t0, rc2)));
        _mm512_storeu_si512(c2 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c2 + off_hi), _mm512_gf2p8mul_epi8(t1, rc2)));
        _mm512_storeu_si512(c3 + off, _mm512_xor_si512(_mm512_loadu_si512(c3 + off), _mm512_gf2p8mul_epi8(t0, rc3)));
        _mm512_storeu_si512(c3 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c3 + off_hi), _mm512_gf2p8mul_epi8(t1, rc3)));
        _mm512_storeu_si512(c4 + off, _mm512_xor_si512(_mm512_loadu_si512(c4 + off), _mm512_gf2p8mul_epi8(t0, rc4)));
        _mm512_storeu_si512(c4 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(c4 + off_hi), _mm512_gf2p8mul_epi8(t1, rc4)));
    }
}

static inline void avx512_gfni_folded5_add_tail(
    uint8_t* const cb, size_t S, size_t off, size_t off_hi, __mmask64 mk,
    const __m512i t0, const __m512i t1, uint8_t k,
    const __m512i rc1, const __m512i rc2, const __m512i rc3, const __m512i rc4) noexcept {
    uint8_t* const c0 = cb;
    uint8_t* const c1 = cb + S;
    uint8_t* const c2 = cb + 2u * S;
    uint8_t* const c3 = cb + 3u * S;
    uint8_t* const c4 = cb + 4u * S;
    _mm512_mask_storeu_epi8(c0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c0 + off), t0));
    _mm512_mask_storeu_epi8(c0 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c0 + off_hi), t1));
    if (k == 0u) {
        _mm512_mask_storeu_epi8(c1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c1 + off), t0));
        _mm512_mask_storeu_epi8(c1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c1 + off_hi), t1));
        _mm512_mask_storeu_epi8(c2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c2 + off), t0));
        _mm512_mask_storeu_epi8(c2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c2 + off_hi), t1));
        _mm512_mask_storeu_epi8(c3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c3 + off), t0));
        _mm512_mask_storeu_epi8(c3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c3 + off_hi), t1));
        _mm512_mask_storeu_epi8(c4 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c4 + off), t0));
        _mm512_mask_storeu_epi8(c4 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c4 + off_hi), t1));
    } else {
        _mm512_mask_storeu_epi8(c1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c1 + off), _mm512_gf2p8mul_epi8(t0, rc1)));
        _mm512_mask_storeu_epi8(c1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c1 + off_hi), _mm512_gf2p8mul_epi8(t1, rc1)));
        _mm512_mask_storeu_epi8(c2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c2 + off), _mm512_gf2p8mul_epi8(t0, rc2)));
        _mm512_mask_storeu_epi8(c2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c2 + off_hi), _mm512_gf2p8mul_epi8(t1, rc2)));
        _mm512_mask_storeu_epi8(c3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c3 + off), _mm512_gf2p8mul_epi8(t0, rc3)));
        _mm512_mask_storeu_epi8(c3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c3 + off_hi), _mm512_gf2p8mul_epi8(t1, rc3)));
        _mm512_mask_storeu_epi8(c4 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c4 + off), _mm512_gf2p8mul_epi8(t0, rc4)));
        _mm512_mask_storeu_epi8(c4 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, c4 + off_hi), _mm512_gf2p8mul_epi8(t1, rc4)));
    }
}

static CHEETAH_NOINLINE void avx512_gfni_patch_folded_d5_one(
    uint8_t* cache_base,
    uint8_t* mom_base,
    const uint8_t* rho_pows,
    const uint8_t* src,
    uint8_t a,
    uint8_t k,
    uint16_t c16,
    uint8_t z1,
    size_t coded_bytes) noexcept {
    const size_t half = coded_bytes >> 1u;
    uint8_t* const cb = cache_base + static_cast<size_t>(a) * 5u * coded_bytes;
    uint8_t* const m0 = mom_base + 0u * coded_bytes;
    uint8_t* const m1 = mom_base + 1u * coded_bytes;
    uint8_t* const m2 = mom_base + 2u * coded_bytes;
    uint8_t* const m3 = mom_base + 3u * coded_bytes;

    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    const __m512i vc0 = _mm512_set1_epi8(static_cast<char>(b0));
    const __m512i vc1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b1]));
    const __m512i vcs = _mm512_set1_epi8(static_cast<char>(b0 ^ b1));

    const __m512i rc1 = _mm512_set1_epi8(static_cast<char>(rho_pows[k % 5u]));
    const __m512i rc2 = _mm512_set1_epi8(static_cast<char>(rho_pows[(2u * k) % 5u]));
    const __m512i rc3 = _mm512_set1_epi8(static_cast<char>(rho_pows[(3u * k) % 5u]));
    const __m512i rc4 = _mm512_set1_epi8(static_cast<char>(rho_pows[(4u * k) % 5u]));

    const uint8_t z2 = avx512_gfni_gf8_mul_rt(z1, z1);
    const uint8_t z3 = avx512_gfni_gf8_mul_rt(z2, z1);
    const __m512i vz1 = _mm512_set1_epi8(static_cast<char>(z1));
    const __m512i vz2 = _mm512_set1_epi8(static_cast<char>(z2));
    const __m512i vz3 = _mm512_set1_epi8(static_cast<char>(z3));

    size_t off = 0u;
    for (; off + 64u <= half; off += 64u) {
        const size_t off_hi = half + off;
        const __m512i s0 = _mm512_loadu_si512(src + off);
        const __m512i s1 = _mm512_loadu_si512(src + off_hi);
        const __m512i mc = _mm512_gf2p8mul_epi8(s0, vc0);
        const __m512i t0 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(s1, vc1a));
        const __m512i t1 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), vcs));
        avx512_gfni_folded5_add_full(cb, coded_bytes, off, off_hi, t0, t1, k, rc1, rc2, rc3, rc4);

        _mm512_storeu_si512(m0 + off, _mm512_xor_si512(_mm512_loadu_si512(m0 + off), s0));
        _mm512_storeu_si512(m0 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m0 + off_hi), s1));
        if (z1 != 0u) {
            _mm512_storeu_si512(m1 + off, _mm512_xor_si512(_mm512_loadu_si512(m1 + off), _mm512_gf2p8mul_epi8(s0, vz1)));
            _mm512_storeu_si512(m1 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m1 + off_hi), _mm512_gf2p8mul_epi8(s1, vz1)));
            _mm512_storeu_si512(m2 + off, _mm512_xor_si512(_mm512_loadu_si512(m2 + off), _mm512_gf2p8mul_epi8(s0, vz2)));
            _mm512_storeu_si512(m2 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m2 + off_hi), _mm512_gf2p8mul_epi8(s1, vz2)));
            _mm512_storeu_si512(m3 + off, _mm512_xor_si512(_mm512_loadu_si512(m3 + off), _mm512_gf2p8mul_epi8(s0, vz3)));
            _mm512_storeu_si512(m3 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m3 + off_hi), _mm512_gf2p8mul_epi8(s1, vz3)));
        }
    }
    if (off < half) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        const size_t off_hi = half + off;
        const __m512i s0 = _mm512_maskz_loadu_epi8(mk, src + off);
        const __m512i s1 = _mm512_maskz_loadu_epi8(mk, src + off_hi);
        const __m512i mc = _mm512_gf2p8mul_epi8(s0, vc0);
        const __m512i t0 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(s1, vc1a));
        const __m512i t1 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(_mm512_xor_si512(s0, s1), vcs));
        avx512_gfni_folded5_add_tail(cb, coded_bytes, off, off_hi, mk, t0, t1, k, rc1, rc2, rc3, rc4);

        _mm512_mask_storeu_epi8(m0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off), s0));
        _mm512_mask_storeu_epi8(m0 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off_hi), s1));
        if (z1 != 0u) {
            _mm512_mask_storeu_epi8(m1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off), _mm512_gf2p8mul_epi8(s0, vz1)));
            _mm512_mask_storeu_epi8(m1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off_hi), _mm512_gf2p8mul_epi8(s1, vz1)));
            _mm512_mask_storeu_epi8(m2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off), _mm512_gf2p8mul_epi8(s0, vz2)));
            _mm512_mask_storeu_epi8(m2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off_hi), _mm512_gf2p8mul_epi8(s1, vz2)));
            _mm512_mask_storeu_epi8(m3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off), _mm512_gf2p8mul_epi8(s0, vz3)));
            _mm512_mask_storeu_epi8(m3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off_hi), _mm512_gf2p8mul_epi8(s1, vz3)));
        }
    }
}

static CHEETAH_NOINLINE void avx512_gfni_patch_folded_d5_pair(
    uint8_t* cache_base,
    uint8_t* mom_base,
    const uint8_t* rho_pows,
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t aa, uint8_t ka, uint16_t ca,
    uint8_t ab, uint8_t kb, uint16_t cb_val,
    uint8_t z1,
    size_t coded_bytes) noexcept {
    const size_t half = coded_bytes >> 1u;
    uint8_t* const cba = cache_base + static_cast<size_t>(aa) * 5u * coded_bytes;
    uint8_t* const cbb = cache_base + static_cast<size_t>(ab) * 5u * coded_bytes;
    uint8_t* const m0 = mom_base + 0u * coded_bytes;
    uint8_t* const m1 = mom_base + 1u * coded_bytes;
    uint8_t* const m2 = mom_base + 2u * coded_bytes;
    uint8_t* const m3 = mom_base + 3u * coded_bytes;

    const uint8_t a_b0 = static_cast<uint8_t>(ca & 0xFFu);
    const uint8_t a_b1 = static_cast<uint8_t>(ca >> 8u);
    const __m512i va0 = _mm512_set1_epi8(static_cast<char>(a_b0));
    const __m512i va1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[a_b1]));
    const __m512i vas = _mm512_set1_epi8(static_cast<char>(a_b0 ^ a_b1));

    const uint8_t b_b0 = static_cast<uint8_t>(cb_val & 0xFFu);
    const uint8_t b_b1 = static_cast<uint8_t>(cb_val >> 8u);
    const __m512i vb0 = _mm512_set1_epi8(static_cast<char>(b_b0));
    const __m512i vb1a = _mm512_set1_epi8(static_cast<char>(kAlpha.a20[b_b1]));
    const __m512i vbs = _mm512_set1_epi8(static_cast<char>(b_b0 ^ b_b1));

    const __m512i rca1 = _mm512_set1_epi8(static_cast<char>(rho_pows[ka % 5u]));
    const __m512i rca2 = _mm512_set1_epi8(static_cast<char>(rho_pows[(2u * ka) % 5u]));
    const __m512i rca3 = _mm512_set1_epi8(static_cast<char>(rho_pows[(3u * ka) % 5u]));
    const __m512i rca4 = _mm512_set1_epi8(static_cast<char>(rho_pows[(4u * ka) % 5u]));

    const __m512i rcb1 = _mm512_set1_epi8(static_cast<char>(rho_pows[kb % 5u]));
    const __m512i rcb2 = _mm512_set1_epi8(static_cast<char>(rho_pows[(2u * kb) % 5u]));
    const __m512i rcb3 = _mm512_set1_epi8(static_cast<char>(rho_pows[(3u * kb) % 5u]));
    const __m512i rcb4 = _mm512_set1_epi8(static_cast<char>(rho_pows[(4u * kb) % 5u]));

    const uint8_t z2 = avx512_gfni_gf8_mul_rt(z1, z1);
    const uint8_t z3 = avx512_gfni_gf8_mul_rt(z2, z1);
    const __m512i vz1 = _mm512_set1_epi8(static_cast<char>(z1));
    const __m512i vz2 = _mm512_set1_epi8(static_cast<char>(z2));
    const __m512i vz3 = _mm512_set1_epi8(static_cast<char>(z3));

    size_t off = 0u;
    for (; off + 64u <= half; off += 64u) {
        const size_t off_hi = half + off;
        const __m512i x0 = _mm512_loadu_si512(sa + off);
        const __m512i x1 = _mm512_loadu_si512(sa + off_hi);
        {
            const __m512i mc = _mm512_gf2p8mul_epi8(x0, va0);
            const __m512i t0 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(x1, va1a));
            const __m512i t1 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(_mm512_xor_si512(x0, x1), vas));
            avx512_gfni_folded5_add_full(cba, coded_bytes, off, off_hi, t0, t1, ka, rca1, rca2, rca3, rca4);
        }
        const __m512i y0 = _mm512_loadu_si512(sb + off);
        const __m512i y1 = _mm512_loadu_si512(sb + off_hi);
        {
            const __m512i mc = _mm512_gf2p8mul_epi8(y0, vb0);
            const __m512i t0 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(y1, vb1a));
            const __m512i t1 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), vbs));
            avx512_gfni_folded5_add_full(cbb, coded_bytes, off, off_hi, t0, t1, kb, rcb1, rcb2, rcb3, rcb4);
        }
        const __m512i d0 = _mm512_xor_si512(x0, y0);
        const __m512i d1 = _mm512_xor_si512(x1, y1);
        _mm512_storeu_si512(m0 + off, _mm512_xor_si512(_mm512_loadu_si512(m0 + off), d0));
        _mm512_storeu_si512(m0 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m0 + off_hi), d1));
        if (z1 != 0u) {
            _mm512_storeu_si512(m1 + off, _mm512_xor_si512(_mm512_loadu_si512(m1 + off), _mm512_gf2p8mul_epi8(d0, vz1)));
            _mm512_storeu_si512(m1 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m1 + off_hi), _mm512_gf2p8mul_epi8(d1, vz1)));
            _mm512_storeu_si512(m2 + off, _mm512_xor_si512(_mm512_loadu_si512(m2 + off), _mm512_gf2p8mul_epi8(d0, vz2)));
            _mm512_storeu_si512(m2 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m2 + off_hi), _mm512_gf2p8mul_epi8(d1, vz2)));
            _mm512_storeu_si512(m3 + off, _mm512_xor_si512(_mm512_loadu_si512(m3 + off), _mm512_gf2p8mul_epi8(d0, vz3)));
            _mm512_storeu_si512(m3 + off_hi, _mm512_xor_si512(_mm512_loadu_si512(m3 + off_hi), _mm512_gf2p8mul_epi8(d1, vz3)));
        }
    }
    if (off < half) {
        const __mmask64 mk = avx512_gfni_tail_mask(half - off);
        const size_t off_hi = half + off;
        const __m512i x0 = _mm512_maskz_loadu_epi8(mk, sa + off);
        const __m512i x1 = _mm512_maskz_loadu_epi8(mk, sa + off_hi);
        {
            const __m512i mc = _mm512_gf2p8mul_epi8(x0, va0);
            const __m512i t0 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(x1, va1a));
            const __m512i t1 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(_mm512_xor_si512(x0, x1), vas));
            avx512_gfni_folded5_add_tail(cba, coded_bytes, off, off_hi, mk, t0, t1, ka, rca1, rca2, rca3, rca4);
        }
        const __m512i y0 = _mm512_maskz_loadu_epi8(mk, sb + off);
        const __m512i y1 = _mm512_maskz_loadu_epi8(mk, sb + off_hi);
        {
            const __m512i mc = _mm512_gf2p8mul_epi8(y0, vb0);
            const __m512i t0 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(y1, vb1a));
            const __m512i t1 = _mm512_xor_si512(mc, _mm512_gf2p8mul_epi8(_mm512_xor_si512(y0, y1), vbs));
            avx512_gfni_folded5_add_tail(cbb, coded_bytes, off, off_hi, mk, t0, t1, kb, rcb1, rcb2, rcb3, rcb4);
        }
        const __m512i d0 = _mm512_xor_si512(x0, y0);
        const __m512i d1 = _mm512_xor_si512(x1, y1);
        _mm512_mask_storeu_epi8(m0 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off), d0));
        _mm512_mask_storeu_epi8(m0 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m0 + off_hi), d1));
        if (z1 != 0u) {
            _mm512_mask_storeu_epi8(m1 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off), _mm512_gf2p8mul_epi8(d0, vz1)));
            _mm512_mask_storeu_epi8(m1 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m1 + off_hi), _mm512_gf2p8mul_epi8(d1, vz1)));
            _mm512_mask_storeu_epi8(m2 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off), _mm512_gf2p8mul_epi8(d0, vz2)));
            _mm512_mask_storeu_epi8(m2 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m2 + off_hi), _mm512_gf2p8mul_epi8(d1, vz2)));
            _mm512_mask_storeu_epi8(m3 + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off), _mm512_gf2p8mul_epi8(d0, vz3)));
            _mm512_mask_storeu_epi8(m3 + off_hi, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, m3 + off_hi), _mm512_gf2p8mul_epi8(d1, vz3)));
        }
    }
}

void stream_m2_patch_folded_d5_avx512_gfni(uint8_t* cache_base,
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
    const uint32_t pair_end = pair_cnt * 2u;
    for (uint32_t i = 0u; i + 1u < pair_end && i + 1u < total_cnt; i += 2u) {
        if (i + 3u < pair_end && i + 3u < total_cnt) {
            _mm_prefetch(reinterpret_cast<const char*>(srcs[i + 2u]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(srcs[i + 3u]), _MM_HINT_T0);
        }
        avx512_gfni_patch_folded_d5_pair(cache_base, mom_base, rho_pows,
                                         srcs[i], srcs[i + 1u],
                                         dst_as[i], dst_ks[i], c16s[i],
                                         dst_as[i + 1u], dst_ks[i + 1u], c16s[i + 1u],
                                         z8s[i], coded_bytes);
    }
    for (uint32_t i = pair_end; i < total_cnt; ++i) {
        if (i + 1u < total_cnt) {
            _mm_prefetch(reinterpret_cast<const char*>(srcs[i + 1u]), _MM_HINT_T0);
        }
        avx512_gfni_patch_folded_d5_one(cache_base, mom_base, rho_pows,
                                        srcs[i], dst_as[i], dst_ks[i], c16s[i],
                                        z8s[i], coded_bytes);
    }
}

// ============================================================================
// 9. Direct Planar GF(2^32) 1-Dst Dot & 1-Src Fan-Out (0 Pointer-Array Setup!)
// ============================================================================

// Isolated 1-source fastpath (hoists all 9 GFNI broadcasts once outside the byte loop -> 19 ZMMs,
// 0 spills at -O3, and keeps Clang -O0 frame < 32 KiB).
static CHEETAH_NOINLINE void avx512_gfni_scale_gf32_1src(uint8_t* dst,
                                                         const uint8_t* src,
                                                         uint32_t c,
                                                         size_t coded_bytes,
                                                         bool accumulate) noexcept {
    if (c == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, coded_bytes);
        }
        return;
    }
    if (c == 1u) {
        if (!accumulate) {
            if (dst != src) std::memcpy(dst, src, coded_bytes);
        } else {
            size_t off = 0u;
            for (; off + 64u <= coded_bytes; off += 64u) {
                _mm512_storeu_si512(dst + off, _mm512_xor_si512(_mm512_loadu_si512(dst + off), _mm512_loadu_si512(src + off)));
            }
            if (off < coded_bytes) {
                const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
                _mm512_mask_storeu_epi8(dst + off, mk,
                    _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, dst + off),
                                     _mm512_maskz_loadu_epi8(mk, src + off)));
            }
        }
        return;
    }
    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;
    const Tw32Entry tw = avx512_gfni_make_tw32(c);
    const __m512i c0 = _mm512_set1_epi8(static_cast<char>(tw.k[0]));
    const __m512i c1 = _mm512_set1_epi8(static_cast<char>(tw.k[1]));
    const __m512i c2 = _mm512_set1_epi8(static_cast<char>(tw.k[2]));
    const __m512i c3 = _mm512_set1_epi8(static_cast<char>(tw.k[3]));
    const __m512i c4 = _mm512_set1_epi8(static_cast<char>(tw.k[4]));
    const __m512i c5 = _mm512_set1_epi8(static_cast<char>(tw.k[5]));
    const __m512i c6 = _mm512_set1_epi8(static_cast<char>(tw.k[6]));
    const __m512i c7 = _mm512_set1_epi8(static_cast<char>(tw.k[7]));
    const __m512i c8 = _mm512_set1_epi8(static_cast<char>(tw.k[8]));

    size_t off = 0u;
    for (; off + 64u <= q; off += 64u) {
        const __m512i v0 = _mm512_loadu_si512(src + off);
        const __m512i v2 = _mm512_loadu_si512(src + q + off);
        const __m512i v1 = _mm512_loadu_si512(src + q2 + off);
        const __m512i v3 = _mm512_loadu_si512(src + q3 + off);
        const __m512i mp = _mm512_gf2p8mul_epi8(v0, c0);
        const __m512i p0 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(v1, c1));
        const __m512i p1 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), c2));
        const __m512i mq = _mm512_gf2p8mul_epi8(v2, c3);
        const __m512i q0 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(v3, c4));
        const __m512i q1 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), c5));
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i mr = _mm512_gf2p8mul_epi8(u0, c6);
        const __m512i r0 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(u1, c7));
        const __m512i r1 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), c8));
        if (accumulate) {
            _mm512_storeu_si512(dst + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + off), p0, q0));
            _mm512_storeu_si512(dst + q + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q + off), p0, r0));
            _mm512_storeu_si512(dst + q2 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q2 + off), p1, q1));
            _mm512_storeu_si512(dst + q3 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q3 + off), p1, r1));
        } else {
            _mm512_storeu_si512(dst + off, _mm512_xor_si512(p0, q0));
            _mm512_storeu_si512(dst + q + off, _mm512_xor_si512(p0, r0));
            _mm512_storeu_si512(dst + q2 + off, _mm512_xor_si512(p1, q1));
            _mm512_storeu_si512(dst + q3 + off, _mm512_xor_si512(p1, r1));
        }
    }
    if (off < q) {
        const __mmask64 mk = avx512_gfni_tail_mask(q - off);
        const __m512i v0 = _mm512_maskz_loadu_epi8(mk, src + off);
        const __m512i v2 = _mm512_maskz_loadu_epi8(mk, src + q + off);
        const __m512i v1 = _mm512_maskz_loadu_epi8(mk, src + q2 + off);
        const __m512i v3 = _mm512_maskz_loadu_epi8(mk, src + q3 + off);
        const __m512i mp = _mm512_gf2p8mul_epi8(v0, c0);
        const __m512i p0 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(v1, c1));
        const __m512i p1 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), c2));
        const __m512i mq = _mm512_gf2p8mul_epi8(v2, c3);
        const __m512i q0 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(v3, c4));
        const __m512i q1 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), c5));
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i mr = _mm512_gf2p8mul_epi8(u0, c6);
        const __m512i r0 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(u1, c7));
        const __m512i r1 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), c8));
        if (accumulate) {
            _mm512_mask_storeu_epi8(dst + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + off), p0, q0));
            _mm512_mask_storeu_epi8(dst + q + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + q + off), p0, r0));
            _mm512_mask_storeu_epi8(dst + q2 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + q2 + off), p1, q1));
            _mm512_mask_storeu_epi8(dst + q3 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + q3 + off), p1, r1));
        } else {
            _mm512_mask_storeu_epi8(dst + off, mk, _mm512_xor_si512(p0, q0));
            _mm512_mask_storeu_epi8(dst + q + off, mk, _mm512_xor_si512(p0, r0));
            _mm512_mask_storeu_epi8(dst + q2 + off, mk, _mm512_xor_si512(p1, q1));
            _mm512_mask_storeu_epi8(dst + q3 + off, mk, _mm512_xor_si512(p1, r1));
        }
    }
}

void stream_dot_gf32_1dst_avx512_gfni(uint8_t* dst,
                                      const uint8_t* const* srcs,
                                      const uint32_t* coeffs,
                                      uint32_t cnt,
                                      size_t coded_bytes,
                                      bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if (cnt == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, coded_bytes);
        }
        return;
    }
    if (cnt == 1u) {
        avx512_gfni_scale_gf32_1src(dst, srcs[0], coeffs[0], coded_bytes, accumulate);
        return;
    }

    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;

    // Precompute Karatsuba bytes once per source chunk of <= 32.
    Tw32Entry tw_buf[32];

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            tw_buf[i] = avx512_gfni_make_tw32(coeffs[base + i]);
        }

        // 2x64B = 128B register-tiled delayed Karatsuba (single load of v0..v3 per 64B, 0 spills!).
        size_t off = 0u;
        for (; off + 128u <= q; off += 128u) {
            const __m512i z = _mm512_setzero_si512();
            __m512i p0a = z, p1a = z, q0a = z, q1a = z, r0a = z, r1a = z;
            __m512i p0b = z, p1b = z, q0b = z, q1b = z, r0b = z, r1b = z;

            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                {
                    const __m512i v0 = _mm512_loadu_si512(sp);
                    const __m512i v2 = _mm512_loadu_si512(sp + q);
                    const __m512i v1 = _mm512_loadu_si512(sp + q2);
                    const __m512i v3 = _mm512_loadu_si512(sp + q3);
                    {
                        const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(tw.k[0])));
                        p0a = avx512_gfni_zmm_xor3(p0a, m, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(tw.k[1]))));
                        p1a = avx512_gfni_zmm_xor3(p1a, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_set1_epi8(static_cast<char>(tw.k[2]))));
                    }
                    {
                        const __m512i m = _mm512_gf2p8mul_epi8(v2, _mm512_set1_epi8(static_cast<char>(tw.k[3])));
                        q0a = avx512_gfni_zmm_xor3(q0a, m, _mm512_gf2p8mul_epi8(v3, _mm512_set1_epi8(static_cast<char>(tw.k[4]))));
                        q1a = avx512_gfni_zmm_xor3(q1a, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), _mm512_set1_epi8(static_cast<char>(tw.k[5]))));
                    }
                    {
                        const __m512i u0 = _mm512_xor_si512(v0, v2);
                        const __m512i u1 = _mm512_xor_si512(v1, v3);
                        const __m512i m = _mm512_gf2p8mul_epi8(u0, _mm512_set1_epi8(static_cast<char>(tw.k[6])));
                        r0a = avx512_gfni_zmm_xor3(r0a, m, _mm512_gf2p8mul_epi8(u1, _mm512_set1_epi8(static_cast<char>(tw.k[7]))));
                        r1a = avx512_gfni_zmm_xor3(r1a, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_set1_epi8(static_cast<char>(tw.k[8]))));
                    }
                }
                STREAM_AVX512_SCHED_BARRIER();
                {
                    const __m512i v0 = _mm512_loadu_si512(sp + 64u);
                    const __m512i v2 = _mm512_loadu_si512(sp + q + 64u);
                    const __m512i v1 = _mm512_loadu_si512(sp + q2 + 64u);
                    const __m512i v3 = _mm512_loadu_si512(sp + q3 + 64u);
                    {
                        const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(tw.k[0])));
                        p0b = avx512_gfni_zmm_xor3(p0b, m, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(tw.k[1]))));
                        p1b = avx512_gfni_zmm_xor3(p1b, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_set1_epi8(static_cast<char>(tw.k[2]))));
                    }
                    {
                        const __m512i m = _mm512_gf2p8mul_epi8(v2, _mm512_set1_epi8(static_cast<char>(tw.k[3])));
                        q0b = avx512_gfni_zmm_xor3(q0b, m, _mm512_gf2p8mul_epi8(v3, _mm512_set1_epi8(static_cast<char>(tw.k[4]))));
                        q1b = avx512_gfni_zmm_xor3(q1b, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), _mm512_set1_epi8(static_cast<char>(tw.k[5]))));
                    }
                    {
                        const __m512i u0 = _mm512_xor_si512(v0, v2);
                        const __m512i u1 = _mm512_xor_si512(v1, v3);
                        const __m512i m = _mm512_gf2p8mul_epi8(u0, _mm512_set1_epi8(static_cast<char>(tw.k[6])));
                        r0b = avx512_gfni_zmm_xor3(r0b, m, _mm512_gf2p8mul_epi8(u1, _mm512_set1_epi8(static_cast<char>(tw.k[7]))));
                        r1b = avx512_gfni_zmm_xor3(r1b, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_set1_epi8(static_cast<char>(tw.k[8]))));
                    }
                }
            }

            if (acc_chunk) {
                _mm512_storeu_si512(dst + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + off), p0a, q0a));
                _mm512_storeu_si512(dst + q + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q + off), p0a, r0a));
                _mm512_storeu_si512(dst + q2 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q2 + off), p1a, q1a));
                _mm512_storeu_si512(dst + q3 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q3 + off), p1a, r1a));

                _mm512_storeu_si512(dst + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + off + 64u), p0b, q0b));
                _mm512_storeu_si512(dst + q + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q + off + 64u), p0b, r0b));
                _mm512_storeu_si512(dst + q2 + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q2 + off + 64u), p1b, q1b));
                _mm512_storeu_si512(dst + q3 + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q3 + off + 64u), p1b, r1b));
            } else {
                _mm512_storeu_si512(dst + off, _mm512_xor_si512(p0a, q0a));
                _mm512_storeu_si512(dst + q + off, _mm512_xor_si512(p0a, r0a));
                _mm512_storeu_si512(dst + q2 + off, _mm512_xor_si512(p1a, q1a));
                _mm512_storeu_si512(dst + q3 + off, _mm512_xor_si512(p1a, r1a));

                _mm512_storeu_si512(dst + off + 64u, _mm512_xor_si512(p0b, q0b));
                _mm512_storeu_si512(dst + q + off + 64u, _mm512_xor_si512(p0b, r0b));
                _mm512_storeu_si512(dst + q2 + off + 64u, _mm512_xor_si512(p1b, q1b));
                _mm512_storeu_si512(dst + q3 + off + 64u, _mm512_xor_si512(p1b, r1b));
            }
        }

        if (off + 64u <= q) {
            const __m512i z = _mm512_setzero_si512();
            __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_loadu_si512(sp);
                const __m512i v2 = _mm512_loadu_si512(sp + q);
                const __m512i v1 = _mm512_loadu_si512(sp + q2);
                const __m512i v3 = _mm512_loadu_si512(sp + q3);
                {
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(tw.k[0])));
                    p0 = avx512_gfni_zmm_xor3(p0, m, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(tw.k[1]))));
                    p1 = avx512_gfni_zmm_xor3(p1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_set1_epi8(static_cast<char>(tw.k[2]))));
                }
                {
                    const __m512i m = _mm512_gf2p8mul_epi8(v2, _mm512_set1_epi8(static_cast<char>(tw.k[3])));
                    q0 = avx512_gfni_zmm_xor3(q0, m, _mm512_gf2p8mul_epi8(v3, _mm512_set1_epi8(static_cast<char>(tw.k[4]))));
                    q1 = avx512_gfni_zmm_xor3(q1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), _mm512_set1_epi8(static_cast<char>(tw.k[5]))));
                }
                {
                    const __m512i u0 = _mm512_xor_si512(v0, v2);
                    const __m512i u1 = _mm512_xor_si512(v1, v3);
                    const __m512i m = _mm512_gf2p8mul_epi8(u0, _mm512_set1_epi8(static_cast<char>(tw.k[6])));
                    r0 = avx512_gfni_zmm_xor3(r0, m, _mm512_gf2p8mul_epi8(u1, _mm512_set1_epi8(static_cast<char>(tw.k[7]))));
                    r1 = avx512_gfni_zmm_xor3(r1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_set1_epi8(static_cast<char>(tw.k[8]))));
                }
            }

            if (acc_chunk) {
                _mm512_storeu_si512(dst + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + off), p0, q0));
                _mm512_storeu_si512(dst + q + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q + off), p0, r0));
                _mm512_storeu_si512(dst + q2 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q2 + off), p1, q1));
                _mm512_storeu_si512(dst + q3 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + q3 + off), p1, r1));
            } else {
                _mm512_storeu_si512(dst + off, _mm512_xor_si512(p0, q0));
                _mm512_storeu_si512(dst + q + off, _mm512_xor_si512(p0, r0));
                _mm512_storeu_si512(dst + q2 + off, _mm512_xor_si512(p1, q1));
                _mm512_storeu_si512(dst + q3 + off, _mm512_xor_si512(p1, r1));
            }
            off += 64u;
        }

        if (off < q) {
            const __mmask64 mk = avx512_gfni_tail_mask(q - off);
            const __m512i z = _mm512_setzero_si512();
            __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;

            for (uint32_t i = 0u; i < n; ++i) {
                if (coeffs[base + i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_maskz_loadu_epi8(mk, sp);
                const __m512i v2 = _mm512_maskz_loadu_epi8(mk, sp + q);
                const __m512i v1 = _mm512_maskz_loadu_epi8(mk, sp + q2);
                const __m512i v3 = _mm512_maskz_loadu_epi8(mk, sp + q3);
                {
                    const __m512i m = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(tw.k[0])));
                    p0 = avx512_gfni_zmm_xor3(p0, m, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(tw.k[1]))));
                    p1 = avx512_gfni_zmm_xor3(p1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v0, v1), _mm512_set1_epi8(static_cast<char>(tw.k[2]))));
                }
                {
                    const __m512i m = _mm512_gf2p8mul_epi8(v2, _mm512_set1_epi8(static_cast<char>(tw.k[3])));
                    q0 = avx512_gfni_zmm_xor3(q0, m, _mm512_gf2p8mul_epi8(v3, _mm512_set1_epi8(static_cast<char>(tw.k[4]))));
                    q1 = avx512_gfni_zmm_xor3(q1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(v2, v3), _mm512_set1_epi8(static_cast<char>(tw.k[5]))));
                }
                {
                    const __m512i u0 = _mm512_xor_si512(v0, v2);
                    const __m512i u1 = _mm512_xor_si512(v1, v3);
                    const __m512i m = _mm512_gf2p8mul_epi8(u0, _mm512_set1_epi8(static_cast<char>(tw.k[6])));
                    r0 = avx512_gfni_zmm_xor3(r0, m, _mm512_gf2p8mul_epi8(u1, _mm512_set1_epi8(static_cast<char>(tw.k[7]))));
                    r1 = avx512_gfni_zmm_xor3(r1, m, _mm512_gf2p8mul_epi8(_mm512_xor_si512(u0, u1), _mm512_set1_epi8(static_cast<char>(tw.k[8]))));
                }
            }

            if (acc_chunk) {
                _mm512_mask_storeu_epi8(dst + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + off), p0, q0));
                _mm512_mask_storeu_epi8(dst + q + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + q + off), p0, r0));
                _mm512_mask_storeu_epi8(dst + q2 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + q2 + off), p1, q1));
                _mm512_mask_storeu_epi8(dst + q3 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + q3 + off), p1, r1));
            } else {
                _mm512_mask_storeu_epi8(dst + off, mk, _mm512_xor_si512(p0, q0));
                _mm512_mask_storeu_epi8(dst + q + off, mk, _mm512_xor_si512(p0, r0));
                _mm512_mask_storeu_epi8(dst + q2 + off, mk, _mm512_xor_si512(p1, q1));
                _mm512_mask_storeu_epi8(dst + q3 + off, mk, _mm512_xor_si512(p1, r1));
            }
        }
    }
}

void stream_mul_add_gf32_1src_avx512_gfni(uint8_t* const* dsts,
                                          uint32_t cnt,
                                          const uint8_t* src,
                                          const uint32_t* coeffs,
                                          size_t coded_bytes,
                                          bool accumulate) noexcept {
    if (cnt == 0u || coded_bytes == 0u) return;
    if (cnt == 1u) {
        const uint8_t* srcs[1] = {src};
        stream_dot_gf32_1dst_avx512_gfni(dsts[0], srcs, coeffs, 1u, coded_bytes, accumulate);
        return;
    }
    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;

    Tw32Entry tw_buf[32];

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        for (uint32_t i = 0u; i < n; ++i) {
            tw_buf[i] = avx512_gfni_make_tw32(coeffs[base + i]);
        }

        // Precompute all 9 source combinations ONCE per 64B chunk -> 9 ZMMs + 6 temps = 15 ZMMs (0 spills!).
        size_t off = 0u;
        for (; off + 64u <= q; off += 64u) {
            const __m512i v0 = _mm512_loadu_si512(src + off);
            const __m512i v2 = _mm512_loadu_si512(src + q + off);
            const __m512i v1 = _mm512_loadu_si512(src + q2 + off);
            const __m512i v3 = _mm512_loadu_si512(src + q3 + off);
            const __m512i v01 = _mm512_xor_si512(v0, v1);
            const __m512i v23 = _mm512_xor_si512(v2, v3);
            const __m512i u0 = _mm512_xor_si512(v0, v2);
            const __m512i u1 = _mm512_xor_si512(v1, v3);
            const __m512i u01 = _mm512_xor_si512(u0, u1);

            for (uint32_t i = 0u; i < n; ++i) {
                uint8_t* const dp = dsts[base + i] + off;
                const uint32_t c = coeffs[base + i];
                if (c == 0u) {
                    if (!accumulate) {
                        const __m512i z = _mm512_setzero_si512();
                        _mm512_storeu_si512(dp, z);
                        _mm512_storeu_si512(dp + q, z);
                        _mm512_storeu_si512(dp + q2, z);
                        _mm512_storeu_si512(dp + q3, z);
                    }
                    continue;
                }
                if (i + 1u < n) {
                    const uint8_t* const ndp = dsts[base + i + 1u] + off;
                    _mm_prefetch(reinterpret_cast<const char*>(ndp), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(ndp + q), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(ndp + q2), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(ndp + q3), _MM_HINT_T0);
                }
                const Tw32Entry& tw = tw_buf[i];
                const __m512i mp = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(tw.k[0])));
                const __m512i p0 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(tw.k[1]))));
                const __m512i p1 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(v01, _mm512_set1_epi8(static_cast<char>(tw.k[2]))));

                const __m512i mq = _mm512_gf2p8mul_epi8(v2, _mm512_set1_epi8(static_cast<char>(tw.k[3])));
                const __m512i q0 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(v3, _mm512_set1_epi8(static_cast<char>(tw.k[4]))));
                const __m512i q1 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(v23, _mm512_set1_epi8(static_cast<char>(tw.k[5]))));

                const __m512i mr = _mm512_gf2p8mul_epi8(u0, _mm512_set1_epi8(static_cast<char>(tw.k[6])));
                const __m512i r0 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(u1, _mm512_set1_epi8(static_cast<char>(tw.k[7]))));
                const __m512i r1 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(u01, _mm512_set1_epi8(static_cast<char>(tw.k[8]))));

                if (accumulate) {
                    _mm512_storeu_si512(dp, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dp), p0, q0));
                    _mm512_storeu_si512(dp + q, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dp + q), p0, r0));
                    _mm512_storeu_si512(dp + q2, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dp + q2), p1, q1));
                    _mm512_storeu_si512(dp + q3, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dp + q3), p1, r1));
                } else {
                    _mm512_storeu_si512(dp, _mm512_xor_si512(p0, q0));
                    _mm512_storeu_si512(dp + q, _mm512_xor_si512(p0, r0));
                    _mm512_storeu_si512(dp + q2, _mm512_xor_si512(p1, q1));
                    _mm512_storeu_si512(dp + q3, _mm512_xor_si512(p1, r1));
                }
            }
        }
        if (off < q) {
            const __mmask64 mk = avx512_gfni_tail_mask(q - off);
            const __m512i v0 = _mm512_maskz_loadu_epi8(mk, src + off);
            const __m512i v2 = _mm512_maskz_loadu_epi8(mk, src + q + off);
            const __m512i v1 = _mm512_maskz_loadu_epi8(mk, src + q2 + off);
            const __m512i v3 = _mm512_maskz_loadu_epi8(mk, src + q3 + off);
            const __m512i v01 = _mm512_xor_si512(v0, v1);
            const __m512i v23 = _mm512_xor_si512(v2, v3);
            const __m512i u0 = _mm512_xor_si512(v0, v2);
            const __m512i u1 = _mm512_xor_si512(v1, v3);
            const __m512i u01 = _mm512_xor_si512(u0, u1);

            for (uint32_t i = 0u; i < n; ++i) {
                uint8_t* const dp = dsts[base + i] + off;
                const uint32_t c = coeffs[base + i];
                if (c == 0u) {
                    if (!accumulate) {
                        const __m512i z = _mm512_setzero_si512();
                        _mm512_mask_storeu_epi8(dp, mk, z);
                        _mm512_mask_storeu_epi8(dp + q, mk, z);
                        _mm512_mask_storeu_epi8(dp + q2, mk, z);
                        _mm512_mask_storeu_epi8(dp + q3, mk, z);
                    }
                    continue;
                }
                const Tw32Entry& tw = tw_buf[i];
                const __m512i mp = _mm512_gf2p8mul_epi8(v0, _mm512_set1_epi8(static_cast<char>(tw.k[0])));
                const __m512i p0 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(v1, _mm512_set1_epi8(static_cast<char>(tw.k[1]))));
                const __m512i p1 = _mm512_xor_si512(mp, _mm512_gf2p8mul_epi8(v01, _mm512_set1_epi8(static_cast<char>(tw.k[2]))));

                const __m512i mq = _mm512_gf2p8mul_epi8(v2, _mm512_set1_epi8(static_cast<char>(tw.k[3])));
                const __m512i q0 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(v3, _mm512_set1_epi8(static_cast<char>(tw.k[4]))));
                const __m512i q1 = _mm512_xor_si512(mq, _mm512_gf2p8mul_epi8(v23, _mm512_set1_epi8(static_cast<char>(tw.k[5]))));

                const __m512i mr = _mm512_gf2p8mul_epi8(u0, _mm512_set1_epi8(static_cast<char>(tw.k[6])));
                const __m512i r0 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(u1, _mm512_set1_epi8(static_cast<char>(tw.k[7]))));
                const __m512i r1 = _mm512_xor_si512(mr, _mm512_gf2p8mul_epi8(u01, _mm512_set1_epi8(static_cast<char>(tw.k[8]))));

                if (accumulate) {
                    _mm512_mask_storeu_epi8(dp, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dp), p0, q0));
                    _mm512_mask_storeu_epi8(dp + q, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dp + q), p0, r0));
                    _mm512_mask_storeu_epi8(dp + q2, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dp + q2), p1, q1));
                    _mm512_mask_storeu_epi8(dp + q3, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dp + q3), p1, r1));
                } else {
                    _mm512_mask_storeu_epi8(dp, mk, _mm512_xor_si512(p0, q0));
                    _mm512_mask_storeu_epi8(dp + q, mk, _mm512_xor_si512(p0, r0));
                    _mm512_mask_storeu_epi8(dp + q2, mk, _mm512_xor_si512(p1, q1));
                    _mm512_mask_storeu_epi8(dp + q3, mk, _mm512_xor_si512(p1, r1));
                }
            }
        }
    }
}

}  // namespace serval::v2::stream

#endif
