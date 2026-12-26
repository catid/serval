#include <type_traits>
// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX-512+GFNI v2_stream compute leaves:
//   - 64-byte planar GF(2^32) (T32) & GF(2^64) (T64) dot-products & 1-pkt scales
//   - Fused R4 / M2-DEC GF(2^8), GF(2^16), and GF(2^32) streaming packet kernels
// Strictly AVX-512F/BW/DQ/VL + GFNI only (0 VBMI/VAES/COMDAT/.init_array/ZMM spills).

#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#include <cstring>
#include <immintrin.h>

#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
#if defined(__PCLMUL__) || defined(__VPCLMULQDQ__)
# error "AVX-512+GFNI stream TU forbids PCLMUL/VPCLMULQDQ"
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

[[maybe_unused]] static SERVAL_FORCE_INLINE __m256i bcast_mat256(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kGf8Gfni.mul_mat[c]));
}

static SERVAL_FORCE_INLINE __m512i bcast_mat512(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<long long>(kGf8Gfni.mul_mat[c]));
}

static SERVAL_FORCE_INLINE __m128i gfmul128(__m128i a, __m128i m) noexcept {
    return _mm_gf2p8affine_epi64_epi8(a, m, 0);
}


static SERVAL_FORCE_INLINE __m512i gfmul512(__m512i a, __m512i m) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(a, m, 0);
}

static SERVAL_FORCE_INLINE __m512i gfmul512_evex(__m512i a, uint8_t c) noexcept {
    const uint64_t* p = &kGf8Gfni.mul_mat[c];
#if defined(__GNUC__) || defined(__clang__)
    asm("" : "+r"(p));
#endif
    return _mm512_gf2p8affine_epi64_epi8(a, _mm512_set1_epi64(static_cast<long long>(*p)), 0);
}

static SERVAL_FORCE_INLINE __m128i iso128(__m128i v) noexcept {
    return _mm_gf2p8affine_epi64_epi8(v, _mm_set1_epi64x(static_cast<long long>(kPascalIso11B11D)), 0);
}

static SERVAL_FORCE_INLINE __m512i iso512(__m512i v) noexcept {
    // Allow EVEX {1to8} memory broadcast from .rodata instead of pinning a loop-carried ZMM
    // across 32-ZMM-saturated GF64 dot-product inner loops on GCC.
    static constexpr uint64_t kIsoMem = kPascalIso11B11D;
    const uint64_t* p = &kIsoMem;
#if defined(__GNUC__) && !defined(__clang__)
    asm("" : "+r"(p));
#endif
    return _mm512_gf2p8affine_epi64_epi8(v, _mm512_set1_epi64(static_cast<long long>(*p)), 0);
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
    uint8_t a20[256]{};  // 0x20 * x in GF(2^8)
    uint8_t a6c[256]{};  // 0x20 * 0x20 * x = 0x74 * x in GF(2^8) (0x11D)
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
    uint8_t k[16];  // k[0..8] = 9 Karatsuba GF8 coeffs, k[9..15] = 0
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

static SERVAL_FORCE_INLINE uint16_t avx512_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}


static SERVAL_FORCE_INLINE Tw32Entry avx512_gfni_make_tw32(uint32_t w) noexcept {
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

static SERVAL_FORCE_INLINE __m128i avx512_gfni_make_tw32_vec128(uint32_t w) noexcept {
    const Tw32Entry raw = avx512_gfni_make_tw32(w);
    uint64_t lo64 =
        static_cast<uint64_t>(kGf8Gfni.iso[raw.k[0]]) |
        (static_cast<uint64_t>(kGf8Gfni.iso[raw.k[1]]) << 8u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[raw.k[2]]) << 16u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[raw.k[3]]) << 24u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[raw.k[4]]) << 32u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[raw.k[5]]) << 40u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[raw.k[6]]) << 48u) |
        (static_cast<uint64_t>(kGf8Gfni.iso[raw.k[7]]) << 56u);
    uint64_t hi64 = static_cast<uint64_t>(kGf8Gfni.iso[raw.k[8]]);
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(lo64), "+r"(hi64));
#endif
    return _mm_set_epi64x(static_cast<long long>(hi64), static_cast<long long>(lo64));
}


static SERVAL_FORCE_INLINE __m512i avx512_gfni_zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

static inline __mmask64 avx512_gfni_tail_mask(size_t rem) noexcept {
    return (rem >= 64u) ? static_cast<__mmask64>(~uint64_t{0u})
                        : static_cast<__mmask64>((uint64_t{1u} << rem) - 1u);
}

static SERVAL_FORCE_INLINE __m128i avx512_gfni_hxor_lanes128(__m512i z) noexcept {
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


struct alignas(64) ShiftedInvTables {
    uint64_t k32_0[8]{};
    uint64_t k32_1[8]{};
};

consteval ShiftedInvTables make_shifted_inv_tables_ce() noexcept {
    ShiftedInvTables t{};
    const uint8_t k0 = 0x80u;
    const uint8_t k1 = gf8_mul_ce(k0, 0x20u);
    const uint8_t k2 = gf8_mul_ce(k1, 0x20u);
    const uint8_t c32_0[4] = {k2, k1, k1, k0};
    const uint8_t c32_1[4] = {0u, 0u, k2, 0u};
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        const uint64_t m0 = gf8_mul_mat_ce(c32_0[lane]);
        const uint64_t m1 = gf8_mul_mat_ce(c32_1[lane]);
        t.k32_0[lane * 2u + 0u] = m0;
        t.k32_0[lane * 2u + 1u] = m0;
        t.k32_1[lane * 2u + 0u] = m1;
        t.k32_1[lane * 2u + 1u] = m1;
    }
    return t;
}

static constexpr ShiftedInvTables kShiftedInv = make_shifted_inv_tables_ce();

// 8-packet ZMM GF32 MAC (dual-accum into 8 ZMMs L0..L3 & H0..H3 for Karatsuba P0).

// 8-packet ZMM GF32 MAC (single-accum into 4 ZMMs y0..y3 for P1 or P2), k8_idx in {0, 1, 2}.




// Pack 1 64-byte packet into 4 YMM registers with 64-bit lanes [A, B, A^B, ?] for 3-lane GF(2^64).



static inline void avx512_gfni_finish_gf32_64b(uint8_t* dst,
                                               __m512i p0, __m512i p1,
                                               __m512i q0, __m512i q1,
                                               __m512i r0, __m512i r1,
                                               bool accumulate) noexcept {
    const __m128i y0 = iso128(avx512_gfni_hxor_lanes128(_mm512_xor_si512(p0, q0)));  // off 0
    const __m128i y1 = iso128(avx512_gfni_hxor_lanes128(_mm512_xor_si512(p1, q1)));  // off 32
    const __m128i y2 = iso128(avx512_gfni_hxor_lanes128(_mm512_xor_si512(p0, r0)));  // off 16
    const __m128i y3 = iso128(avx512_gfni_hxor_lanes128(_mm512_xor_si512(p1, r1)));  // off 48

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


}  // namespace

namespace serval::v2::stream {

// ============================================================================
// 1. T32 (64B GF(2^32)) & T64 (64B GF(2^64)) Leaves (0 ZMM Spills!)
// ============================================================================

static SERVAL_NOINLINE void stream_dot_gf16_1dst_avx512_gfni_tile(uint8_t* dst,
                                      const uint8_t* const* srcs,
                                      const uint16_t* coeffs,
                                      uint32_t cnt,
                                      size_t coded_bytes,
                                      bool accumulate) noexcept;

void stream_dot_gf16_1dst_avx512_gfni(uint8_t* dst,
                                      const uint8_t* const* srcs,
                                      const uint16_t* coeffs,
                                      uint32_t cnt,
                                      size_t coded_bytes,
                                      bool accumulate) noexcept {
    if (cnt >= 33u && coded_bytes >= 512u) {
        const uint32_t step = (cnt <= 44u) ? ((cnt + 1u) >> 1u) : 21u;
        bool acc = accumulate;
        const size_t h = coded_bytes >> 1u;
        for (uint32_t b = 0u; b < cnt; b += step) {
            const uint32_t n = (cnt - b > step) ? step : (cnt - b);
            if (b + step < cnt) {
                const uint32_t n_pf = (cnt - (b + step) > step) ? step : (cnt - (b + step));
                for (uint32_t k = 0u; k < n_pf; ++k) {
                    const uint8_t* const p = srcs[b + step + k];
                    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(p + 256u), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(p + 512u), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(p + h), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(p + h + 256u), _MM_HINT_T1);
                    _mm_prefetch(reinterpret_cast<const char*>(p + h + 512u), _MM_HINT_T1);
                }
            }
            stream_dot_gf16_1dst_avx512_gfni_tile(dst, srcs + b, coeffs + b, n, coded_bytes, acc);
            acc = true;
        }
        return;
    }
    stream_dot_gf16_1dst_avx512_gfni_tile(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

static SERVAL_NOINLINE void stream_dot_gf16_1dst_avx512_gfni_tile(uint8_t* dst,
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
                const __m512i vc0 = bcast_mat512(static_cast<uint8_t>(c));
                a0_0 = _mm512_xor_si512(a0_0, gfmul512(_mm512_loadu_si512(s0 + 0u), vc0));
                a1_0 = _mm512_xor_si512(a1_0, gfmul512(_mm512_loadu_si512(s1 + 0u), vc0));
                a0_1 = _mm512_xor_si512(a0_1, gfmul512(_mm512_loadu_si512(s0 + 64u), vc0));
                a1_1 = _mm512_xor_si512(a1_1, gfmul512(_mm512_loadu_si512(s1 + 64u), vc0));
                a0_2 = _mm512_xor_si512(a0_2, gfmul512(_mm512_loadu_si512(s0 + 128u), vc0));
                a1_2 = _mm512_xor_si512(a1_2, gfmul512(_mm512_loadu_si512(s1 + 128u), vc0));
                a0_3 = _mm512_xor_si512(a0_3, gfmul512(_mm512_loadu_si512(s0 + 192u), vc0));
                a1_3 = _mm512_xor_si512(a1_3, gfmul512(_mm512_loadu_si512(s1 + 192u), vc0));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i vc0 = bcast_mat512(static_cast<uint8_t>(b0));
                const __m512i vc1a = bcast_mat512(static_cast<uint8_t>(kAlpha.a20[b1]));
                const __m512i vcs = bcast_mat512(static_cast<uint8_t>(b0 ^ b1));
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 0u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 0u);
                    const __m512i m = gfmul512(v0, vc0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, gfmul512(v1, vc1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 64u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 64u);
                    const __m512i m = gfmul512(v0, vc0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, gfmul512(v1, vc1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 128u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 128u);
                    const __m512i m = gfmul512(v0, vc0);
                    a0_2 = avx512_gfni_zmm_xor3(a0_2, m, gfmul512(v1, vc1a));
                    a1_2 = avx512_gfni_zmm_xor3(a1_2, m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 192u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 192u);
                    const __m512i m = gfmul512(v0, vc0);
                    a0_3 = avx512_gfni_zmm_xor3(a0_3, m, gfmul512(v1, vc1a));
                    a1_3 = avx512_gfni_zmm_xor3(a1_3, m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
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
            } else if (c < 256u) {
                const __m512i vc0 = bcast_mat512(static_cast<uint8_t>(c));
                a0_0 = _mm512_xor_si512(a0_0, gfmul512(_mm512_loadu_si512(s0 + 0u), vc0));
                a1_0 = _mm512_xor_si512(a1_0, gfmul512(_mm512_loadu_si512(s1 + 0u), vc0));
                a0_1 = _mm512_xor_si512(a0_1, gfmul512(_mm512_loadu_si512(s0 + 64u), vc0));
                a1_1 = _mm512_xor_si512(a1_1, gfmul512(_mm512_loadu_si512(s1 + 64u), vc0));
                a0_2 = _mm512_xor_si512(a0_2, gfmul512(_mm512_loadu_si512(s0 + 128u), vc0));
                a1_2 = _mm512_xor_si512(a1_2, gfmul512(_mm512_loadu_si512(s1 + 128u), vc0));
            } else {
                const uint8_t b0 = static_cast<uint8_t>(c & 0xFFu);
                const uint8_t b1 = static_cast<uint8_t>(c >> 8u);
                const __m512i vc0 = bcast_mat512(static_cast<uint8_t>(b0));
                const __m512i vc1a = bcast_mat512(static_cast<uint8_t>(kAlpha.a20[b1]));
                const __m512i vcs = bcast_mat512(static_cast<uint8_t>(b0 ^ b1));
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 0u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 0u);
                    const __m512i m = gfmul512(v0, vc0);
                    a0_0 = avx512_gfni_zmm_xor3(a0_0, m, gfmul512(v1, vc1a));
                    a1_0 = avx512_gfni_zmm_xor3(a1_0, m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 64u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 64u);
                    const __m512i m = gfmul512(v0, vc0);
                    a0_1 = avx512_gfni_zmm_xor3(a0_1, m, gfmul512(v1, vc1a));
                    a1_1 = avx512_gfni_zmm_xor3(a1_1, m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
                }
                {
                    const __m512i v0 = _mm512_loadu_si512(s0 + 128u);
                    const __m512i v1 = _mm512_loadu_si512(s1 + 128u);
                    const __m512i m = gfmul512(v0, vc0);
                    a0_2 = avx512_gfni_zmm_xor3(a0_2, m, gfmul512(v1, vc1a));
                    a1_2 = avx512_gfni_zmm_xor3(a1_2, m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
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
                const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(b0)));
                a0 = avx512_gfni_zmm_xor3(a0, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(kAlpha.a20[b1]))));
                a1 = avx512_gfni_zmm_xor3(a1, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(b0 ^ b1))));
            }
        }
        _mm512_mask_storeu_epi8(dst + off, mk, a0);
        _mm512_mask_storeu_epi8(dst_hi + off, mk, a1);
    }
}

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
    // Exact factored shifted-Cauchy inverse fastpath: c32 == 0x80000000 ^ z (3 ZMM vgf2p8affineqb, 0 spills/pushes!).
    if (SERVAL_LIKELY((c32 & ~0xFFu) == 0x80000000u)) {
        const __m512i x = _mm512_loadu_si512(src);
        const __m512i e3_b = _mm512_shuffle_i64x2(x, x, 0xFF);
        const __m512i x_e3 = _mm512_xor_si512(x, e3_b);
        const __m512i t = _mm512_xor_si512(x, _mm512_shuffle_i64x2(x, x, 0x4E));
        const __m512i sall = _mm512_xor_si512(t, _mm512_shuffle_i64x2(t, t, 0xB1));
        const __m512i W0 = _mm512_mask_mov_epi64(_mm512_shuffle_i64x2(x_e3, x_e3, 0x59), 0xC0u, sall);
        const __m512i m0 = gfmul512(x, bcast_mat512(static_cast<uint8_t>(c32 & 0xFFu)));
        const __m512i m1 = gfmul512(W0, _mm512_load_si512(kShiftedInv.k32_0));
        const __m512i m2 = gfmul512(e3_b, _mm512_load_si512(kShiftedInv.k32_1));
        __m512i out = avx512_gfni_zmm_xor3(m0, m1, m2);
        if (accumulate) {
            out = _mm512_xor_si512(out, _mm512_loadu_si512(dst));
        }
        _mm512_storeu_si512(dst, out);
        return;
    }
    avx512_gfni_scale_gf32_general(dst, src, c32, accumulate);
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
        const __m512i x0 = iso512(_mm512_loadu_si512(srcs[i]));
        const __m512i x1 = (rem > 1u) ? iso512(_mm512_loadu_si512(srcs[i + 1u])) : z;
        const __m512i x2 = (rem > 2u) ? iso512(_mm512_loadu_si512(srcs[i + 2u])) : z;
        const __m512i x3 = (rem > 3u) ? iso512(_mm512_loadu_si512(srcs[i + 3u])) : z;

        const __m512i t0 = _mm512_shuffle_i64x2(x0, x1, 0x44);
        const __m512i t1 = _mm512_shuffle_i64x2(x0, x1, 0xEE);
        const __m512i t2 = _mm512_shuffle_i64x2(x2, x3, 0x44);
        const __m512i t3 = _mm512_shuffle_i64x2(x2, x3, 0xEE);

        const __m512i v0 = _mm512_shuffle_i64x2(t0, t2, 0x88);
        const __m512i v2 = _mm512_shuffle_i64x2(t0, t2, 0xDD);
        const __m512i v1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
        const __m512i v3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);

        const __m128i z128 = _mm_setzero_si128();
        const __m128i e0 = avx512_gfni_make_tw32_vec128(coeffs[i]);
        const __m128i e1 = (rem > 1u) ? avx512_gfni_make_tw32_vec128(coeffs[i + 1u]) : z128;
        const __m128i e2 = (rem > 2u) ? avx512_gfni_make_tw32_vec128(coeffs[i + 2u]) : z128;
        const __m128i e3 = (rem > 3u) ? avx512_gfni_make_tw32_vec128(coeffs[i + 3u]) : z128;

        __m512i T = _mm512_castsi128_si512(e0);
        T = _mm512_inserti32x4(T, e1, 1);
        T = _mm512_inserti32x4(T, e2, 2);
        T = _mm512_inserti32x4(T, e3, 3);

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
        const __m512i x0 = iso512(_mm512_loadu_si512(srcs[i]));
        const __m512i x1 = (rem > 1u) ? iso512(_mm512_loadu_si512(srcs[i + 1u])) : z;
        const __m512i x2 = (rem > 2u) ? iso512(_mm512_loadu_si512(srcs[i + 2u])) : z;
        const __m512i x3 = (rem > 3u) ? iso512(_mm512_loadu_si512(srcs[i + 3u])) : z;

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








// ============================================================================
// 2. Fused Streaming GF(2^16) Dot-Product (384B register tile -> 2 passes @ S=1408!)
// ============================================================================


// ============================================================================
// 3. Serval v3 Pure-XOR CRT + GF(2^8) + Odd GF(2^16) Moments (AVX-512+GFNI)
//    (Zero %zmm stack spills, EVEX vpternlogd 3-way XOR, __mmask64 tails)
// ============================================================================

void stream_xor3_buf_avx512_gfni(uint8_t* dst,
                                 const uint8_t* src_a,
                                 const uint8_t* src_b,
                                 size_t coded_bytes) noexcept {
    size_t off = 0u;
    for (; off + 256u <= coded_bytes; off += 256u) {
        const __m512i r0 = _mm512_xor_si512(_mm512_loadu_si512(src_a + off + 0u), _mm512_loadu_si512(src_b + off + 0u));
        const __m512i r1 = _mm512_xor_si512(_mm512_loadu_si512(src_a + off + 64u), _mm512_loadu_si512(src_b + off + 64u));
        const __m512i r2 = _mm512_xor_si512(_mm512_loadu_si512(src_a + off + 128u), _mm512_loadu_si512(src_b + off + 128u));
        const __m512i r3 = _mm512_xor_si512(_mm512_loadu_si512(src_a + off + 192u), _mm512_loadu_si512(src_b + off + 192u));
        _mm512_storeu_si512(dst + off + 0u, r0);
        _mm512_storeu_si512(dst + off + 64u, r1);
        _mm512_storeu_si512(dst + off + 128u, r2);
        _mm512_storeu_si512(dst + off + 192u, r3);
    }
    for (; off + 64u <= coded_bytes; off += 64u) {
        _mm512_storeu_si512(dst + off, _mm512_xor_si512(_mm512_loadu_si512(src_a + off), _mm512_loadu_si512(src_b + off)));
    }
    if (off < coded_bytes) {
        const __mmask64 mk = (UINT64_C(1) << (coded_bytes - off)) - 1u;
        _mm512_mask_storeu_epi8(dst + off, mk,
                                _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, src_a + off),
                                                 _mm512_maskz_loadu_epi8(mk, src_b + off)));
    }
}

static inline void avx512_gfni_xor_2buf(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    stream_xor3_buf_avx512_gfni(dst, dst, src, n);
}

#ifndef SERVAL_NOINLINE_NOCLONE
#if defined(__GNUC__) && !defined(__clang__)
#define SERVAL_NOINLINE_NOCLONE __attribute__((noinline, noclone))
#else
#define SERVAL_NOINLINE_NOCLONE SERVAL_NOINLINE
#endif
#endif
SERVAL_NOINLINE_NOCLONE void stream_xor_1dst_avx512_gfni(uint8_t* dst,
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
            if (srcs[i] != dst) avx512_gfni_xor_2buf(dst, srcs[i], coded_bytes);
        }
        return;
    }
    size_t off = 0u;
    for (; off + 256u <= coded_bytes; off += 256u) {
        __m512i a0, a1, a2, a3;
        uint32_t i = 0u;
        if (accumulate) {
            a0 = _mm512_loadu_si512(dst + off + 0u);
            a1 = _mm512_loadu_si512(dst + off + 64u);
            a2 = _mm512_loadu_si512(dst + off + 128u);
            a3 = _mm512_loadu_si512(dst + off + 192u);
        } else if (cnt >= 2u) {
            const uint8_t* const s0 = srcs[0] + off;
            const uint8_t* const s1 = srcs[1] + off;
            a0 = _mm512_xor_si512(_mm512_loadu_si512(s0 + 0u), _mm512_loadu_si512(s1 + 0u));
            a1 = _mm512_xor_si512(_mm512_loadu_si512(s0 + 64u), _mm512_loadu_si512(s1 + 64u));
            a2 = _mm512_xor_si512(_mm512_loadu_si512(s0 + 128u), _mm512_loadu_si512(s1 + 128u));
            a3 = _mm512_xor_si512(_mm512_loadu_si512(s0 + 192u), _mm512_loadu_si512(s1 + 192u));
            i = 2u;
        } else {
            const uint8_t* const s0 = srcs[0] + off;
            a0 = _mm512_loadu_si512(s0 + 0u);
            a1 = _mm512_loadu_si512(s0 + 64u);
            a2 = _mm512_loadu_si512(s0 + 128u);
            a3 = _mm512_loadu_si512(s0 + 192u);
            i = 1u;
        }
        for (; i + 2u <= cnt; i += 2u) {
            const uint8_t* const sa = srcs[i] + off;
            const uint8_t* const sb = srcs[i + 1u] + off;
            a0 = avx512_gfni_zmm_xor3(a0, _mm512_loadu_si512(sa + 0u), _mm512_loadu_si512(sb + 0u));
            a1 = avx512_gfni_zmm_xor3(a1, _mm512_loadu_si512(sa + 64u), _mm512_loadu_si512(sb + 64u));
            a2 = avx512_gfni_zmm_xor3(a2, _mm512_loadu_si512(sa + 128u), _mm512_loadu_si512(sb + 128u));
            a3 = avx512_gfni_zmm_xor3(a3, _mm512_loadu_si512(sa + 192u), _mm512_loadu_si512(sb + 192u));
        }
        if (i < cnt) {
            const uint8_t* const sa = srcs[i] + off;
            a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(sa + 0u));
            a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(sa + 64u));
            a2 = _mm512_xor_si512(a2, _mm512_loadu_si512(sa + 128u));
            a3 = _mm512_xor_si512(a3, _mm512_loadu_si512(sa + 192u));
        }
        _mm512_storeu_si512(dst + off + 0u, a0);
        _mm512_storeu_si512(dst + off + 64u, a1);
        _mm512_storeu_si512(dst + off + 128u, a2);
        _mm512_storeu_si512(dst + off + 192u, a3);
    }
    for (; off + 64u <= coded_bytes; off += 64u) {
        __m512i a = accumulate ? _mm512_loadu_si512(dst + off) : _mm512_loadu_si512(srcs[0] + off);
        for (uint32_t i = accumulate ? 0u : 1u; i < cnt; ++i) {
            a = _mm512_xor_si512(a, _mm512_loadu_si512(srcs[i] + off));
        }
        _mm512_storeu_si512(dst + off, a);
    }
    if (off < coded_bytes) {
        const __mmask64 mk = (UINT64_C(1) << (coded_bytes - off)) - 1u;
        __m512i a = accumulate ? _mm512_maskz_loadu_epi8(mk, dst + off) : _mm512_maskz_loadu_epi8(mk, srcs[0] + off);
        for (uint32_t i = accumulate ? 0u : 1u; i < cnt; ++i) {
            a = _mm512_xor_si512(a, _mm512_maskz_loadu_epi8(mk, srcs[i] + off));
        }
        _mm512_mask_storeu_epi8(dst + off, mk, a);
    }
}

void stream_scale_gf8_1src_avx512_gfni(uint8_t* dst,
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
        if (accumulate) avx512_gfni_xor_2buf(dst, src, coded_bytes);
        else if (dst != src) std::memcpy(dst, src, coded_bytes);
        return;
    }
    const __m512i vc = bcast_mat512(c8);
    size_t off = 0u;
    if (accumulate) {
        for (; off + 256u <= coded_bytes; off += 256u) {
            _mm512_storeu_si512(dst + off + 0u, _mm512_xor_si512(_mm512_loadu_si512(dst + off + 0u), gfmul512(_mm512_loadu_si512(src + off + 0u), vc)));
            _mm512_storeu_si512(dst + off + 64u, _mm512_xor_si512(_mm512_loadu_si512(dst + off + 64u), gfmul512(_mm512_loadu_si512(src + off + 64u), vc)));
            _mm512_storeu_si512(dst + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(dst + off + 128u), gfmul512(_mm512_loadu_si512(src + off + 128u), vc)));
            _mm512_storeu_si512(dst + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(dst + off + 192u), gfmul512(_mm512_loadu_si512(src + off + 192u), vc)));
        }
        for (; off + 64u <= coded_bytes; off += 64u) {
            _mm512_storeu_si512(dst + off, _mm512_xor_si512(_mm512_loadu_si512(dst + off), gfmul512(_mm512_loadu_si512(src + off), vc)));
        }
        if (off < coded_bytes) {
            const __mmask64 mk = (UINT64_C(1) << (coded_bytes - off)) - 1u;
            _mm512_mask_storeu_epi8(dst + off, mk,
                                    _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, dst + off),
                                                     gfmul512(_mm512_maskz_loadu_epi8(mk, src + off), vc)));
        }
    } else {
        for (; off + 256u <= coded_bytes; off += 256u) {
            _mm512_storeu_si512(dst + off + 0u, gfmul512(_mm512_loadu_si512(src + off + 0u), vc));
            _mm512_storeu_si512(dst + off + 64u, gfmul512(_mm512_loadu_si512(src + off + 64u), vc));
            _mm512_storeu_si512(dst + off + 128u, gfmul512(_mm512_loadu_si512(src + off + 128u), vc));
            _mm512_storeu_si512(dst + off + 192u, gfmul512(_mm512_loadu_si512(src + off + 192u), vc));
        }
        for (; off + 64u <= coded_bytes; off += 64u) {
            _mm512_storeu_si512(dst + off, gfmul512(_mm512_loadu_si512(src + off), vc));
        }
        if (off < coded_bytes) {
            const __mmask64 mk = (UINT64_C(1) << (coded_bytes - off)) - 1u;
            _mm512_mask_storeu_epi8(dst + off, mk, gfmul512(_mm512_maskz_loadu_epi8(mk, src + off), vc));
        }
    }
}

void stream_scale_gf16_1src_avx512_gfni(uint8_t* dst,
                                        const uint8_t* src,
                                        uint16_t c16,
                                        size_t coded_bytes,
                                        bool accumulate) noexcept {
    if (coded_bytes == 0u) return;
    if ((c16 >> 8u) == 0u) {
        stream_scale_gf8_1src_avx512_gfni(dst, src, static_cast<uint8_t>(c16), coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    const uint8_t b0 = static_cast<uint8_t>(c16 & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(c16 >> 8u);
    const __m512i vc0 = bcast_mat512(b0);
    const __m512i vc1a = bcast_mat512(kAlpha.a20[b1]);
    const __m512i vcs = bcast_mat512(static_cast<uint8_t>(b0 ^ b1));
    uint8_t* const d0 = dst;
    uint8_t* const d1 = dst + half;
    const uint8_t* const s0 = src;
    const uint8_t* const s1 = src + half;
    size_t off = 0u;
    for (; off + 64u <= half; off += 64u) {
        const __m512i v0 = _mm512_loadu_si512(s0 + off);
        const __m512i v1 = _mm512_loadu_si512(s1 + off);
        const __m512i m = gfmul512(v0, vc0);
        __m512i r0 = _mm512_xor_si512(m, gfmul512(v1, vc1a));
        __m512i r1 = _mm512_xor_si512(m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
        if (accumulate) {
            r0 = _mm512_xor_si512(r0, _mm512_loadu_si512(d0 + off));
            r1 = _mm512_xor_si512(r1, _mm512_loadu_si512(d1 + off));
        }
        _mm512_storeu_si512(d0 + off, r0);
        _mm512_storeu_si512(d1 + off, r1);
    }
    if (off < half) {
        const __mmask64 mk = (UINT64_C(1) << (half - off)) - 1u;
        const __m512i v0 = _mm512_maskz_loadu_epi8(mk, s0 + off);
        const __m512i v1 = _mm512_maskz_loadu_epi8(mk, s1 + off);
        const __m512i m = gfmul512(v0, vc0);
        __m512i r0 = _mm512_xor_si512(m, gfmul512(v1, vc1a));
        __m512i r1 = _mm512_xor_si512(m, gfmul512(_mm512_xor_si512(v0, v1), vcs));
        if (accumulate) {
            r0 = _mm512_xor_si512(r0, _mm512_maskz_loadu_epi8(mk, d0 + off));
            r1 = _mm512_xor_si512(r1, _mm512_maskz_loadu_epi8(mk, d1 + off));
        }
        _mm512_mask_storeu_epi8(d0 + off, mk, r0);
        _mm512_mask_storeu_epi8(d1 + off, mk, r1);
    }
}

void stream_dot_gf8_1dst_avx512_gfni(uint8_t* dst,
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
        stream_scale_gf8_1src_avx512_gfni(dst, srcs[0], coeffs[0], coded_bytes, accumulate);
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
            if (dst_c != 1u) stream_scale_gf8_1src_avx512_gfni(dst, dst, dst_c, coded_bytes, false);
            accumulate = true;
        }
    }

    static constexpr uint32_t kBatch = 64u;
    bool any_written = accumulate;
    for (uint32_t base = 0u; base < cnt; base += kBatch) {
        const uint32_t end = (cnt - base > kBatch) ? (base + kBatch) : cnt;
        const uint8_t* u_srcs[kBatch];
        const uint8_t* m_srcs[kBatch];
        uint64_t m_mat[kBatch];
        uint32_t n_u = 0u, n_m = 0u;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t i = base; i < end; ++i) {
            const uint8_t c = coeffs[i];
            if (c == 0u || srcs[i] == dst) continue;
            if (c == 1u) {
                u_srcs[n_u++] = srcs[i];
            } else {
                m_srcs[n_m] = srcs[i];
                m_mat[n_m] = kGf8Gfni.mul_mat[c];
                ++n_m;
            }
        }
        if (n_u + n_m == 0u) continue;
        const bool acc_cur = any_written;
        any_written = true;

        auto bcast_m = [](const uint64_t* mp) noexcept -> __m512i {
#if defined(__GNUC__) || defined(__clang__)
            asm("" : "+r"(mp));
#endif
            return _mm512_set1_epi64(static_cast<long long>(*mp));
        };

        size_t off = 0u;
        for (; off + 64u <= coded_bytes; off += 64u) {
            __m512i a0 = acc_cur ? _mm512_loadu_si512(dst + off) : _mm512_setzero_si512();
            uint32_t ui = 0u;
            for (; ui + 2u <= n_u; ui += 2u) {
                a0 = avx512_gfni_zmm_xor3(a0, _mm512_loadu_si512(u_srcs[ui] + off), _mm512_loadu_si512(u_srcs[ui + 1u] + off));
            }
            if (ui < n_u) a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(u_srcs[ui] + off));
            uint32_t mi = 0u;
            for (; mi + 2u <= n_m; mi += 2u) {
                a0 = avx512_gfni_zmm_xor3(a0, gfmul512(_mm512_loadu_si512(m_srcs[mi] + off), bcast_m(m_mat + mi)), gfmul512(_mm512_loadu_si512(m_srcs[mi + 1u] + off), bcast_m(m_mat + mi + 1u)));
            }
            if (mi < n_m) a0 = _mm512_xor_si512(a0, gfmul512(_mm512_loadu_si512(m_srcs[mi] + off), bcast_m(m_mat + mi)));
            _mm512_storeu_si512(dst + off, a0);
        }
        if (off < coded_bytes) {
            const __mmask64 mk = (UINT64_C(1) << (coded_bytes - off)) - 1u;
            __m512i a0 = acc_cur ? _mm512_maskz_loadu_epi8(mk, dst + off) : _mm512_setzero_si512();
            for (uint32_t i = 0u; i < n_u; ++i) {
                a0 = _mm512_xor_si512(a0, _mm512_maskz_loadu_epi8(mk, u_srcs[i] + off));
            }
            for (uint32_t i = 0u; i < n_m; ++i) {
                a0 = _mm512_xor_si512(a0, gfmul512(_mm512_maskz_loadu_epi8(mk, m_srcs[i] + off), bcast_m(m_mat + i)));
            }
            _mm512_mask_storeu_epi8(dst + off, mk, a0);
        }
    }
    if (!any_written) {
        std::memset(dst, 0, coded_bytes);
    }
}

void stream_mul_add_gf8_1src_avx512_gfni(uint8_t* const* dsts,
                                         uint32_t cnt,
                                         const uint8_t* src,
                                         const uint8_t* coeffs,
                                         size_t coded_bytes,
                                         bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    uint8_t* quad_d[4];
    uint8_t quad_c[4];
    uint32_t q_cnt = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t c = coeffs[i];
        if (c <= 1u) {
            stream_scale_gf8_1src_avx512_gfni(dsts[i], src, c, coded_bytes, accumulate);
            continue;
        }
        quad_d[q_cnt] = dsts[i];
        quad_c[q_cnt] = c;
        if (++q_cnt == 4u) {
            const __m512i vc0 = bcast_mat512(quad_c[0]);
            const __m512i vc1 = bcast_mat512(quad_c[1]);
            const __m512i vc2 = bcast_mat512(quad_c[2]);
            const __m512i vc3 = bcast_mat512(quad_c[3]);
            size_t off = 0u;
            for (; off + 64u <= coded_bytes; off += 64u) {
                const __m512i v = _mm512_loadu_si512(src + off);
                __m512i r0 = gfmul512(v, vc0);
                __m512i r1 = gfmul512(v, vc1);
                __m512i r2 = gfmul512(v, vc2);
                __m512i r3 = gfmul512(v, vc3);
                if (accumulate) {
                    r0 = _mm512_xor_si512(r0, _mm512_loadu_si512(quad_d[0] + off));
                    r1 = _mm512_xor_si512(r1, _mm512_loadu_si512(quad_d[1] + off));
                    r2 = _mm512_xor_si512(r2, _mm512_loadu_si512(quad_d[2] + off));
                    r3 = _mm512_xor_si512(r3, _mm512_loadu_si512(quad_d[3] + off));
                }
                _mm512_storeu_si512(quad_d[0] + off, r0);
                _mm512_storeu_si512(quad_d[1] + off, r1);
                _mm512_storeu_si512(quad_d[2] + off, r2);
                _mm512_storeu_si512(quad_d[3] + off, r3);
            }
            if (off < coded_bytes) {
                const size_t rem = coded_bytes - off;
                for (uint32_t k = 0u; k < 4u; ++k) {
                    stream_scale_gf8_1src_avx512_gfni(quad_d[k] + off, src + off, quad_c[k], rem, accumulate);
                }
            }
            q_cnt = 0u;
        }
    }
    for (uint32_t k = 0u; k < q_cnt; ++k) {
        stream_scale_gf8_1src_avx512_gfni(quad_d[k], src, quad_c[k], coded_bytes, accumulate);
    }
}

static SERVAL_NOINLINE void avx512_gfni_mul_add_gf16_4dst(
    uint8_t* const d[4], const uint8_t* src, const uint16_t c[4],
    size_t half, bool accumulate) noexcept {
    __m512i vc0[4], vc1a[4], vcs[4];
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint8_t b0 = static_cast<uint8_t>(c[j] & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(c[j] >> 8u);
        vc0[j] = bcast_mat512(b0);
        vc1a[j] = bcast_mat512(kAlpha.a20[b1]);
        vcs[j] = bcast_mat512(static_cast<uint8_t>(b0 ^ b1));
    }
    const uint8_t* const s0 = src;
    const uint8_t* const s1 = src + half;
    size_t off = 0u;
    for (; off + 64u <= half; off += 64u) {
        const __m512i v0 = _mm512_loadu_si512(s0 + off);
        const __m512i v1 = _mm512_loadu_si512(s1 + off);
        const __m512i vs = _mm512_xor_si512(v0, v1);
        for (uint32_t j = 0u; j < 4u; ++j) {
            const __m512i m = gfmul512(v0, vc0[j]);
            __m512i r0 = _mm512_xor_si512(m, gfmul512(v1, vc1a[j]));
            __m512i r1 = _mm512_xor_si512(m, gfmul512(vs, vcs[j]));
            if (accumulate) {
                r0 = _mm512_xor_si512(r0, _mm512_loadu_si512(d[j] + off));
                r1 = _mm512_xor_si512(r1, _mm512_loadu_si512(d[j] + half + off));
            }
            _mm512_storeu_si512(d[j] + off, r0);
            _mm512_storeu_si512(d[j] + half + off, r1);
        }
    }
    if (off < half) {
        const __mmask64 mk = (UINT64_C(1) << (half - off)) - 1u;
        const __m512i v0 = _mm512_maskz_loadu_epi8(mk, s0 + off);
        const __m512i v1 = _mm512_maskz_loadu_epi8(mk, s1 + off);
        const __m512i vs = _mm512_xor_si512(v0, v1);
        for (uint32_t j = 0u; j < 4u; ++j) {
            const __m512i m = gfmul512(v0, vc0[j]);
            __m512i r0 = _mm512_xor_si512(m, gfmul512(v1, vc1a[j]));
            __m512i r1 = _mm512_xor_si512(m, gfmul512(vs, vcs[j]));
            if (accumulate) {
                r0 = _mm512_xor_si512(r0, _mm512_maskz_loadu_epi8(mk, d[j] + off));
                r1 = _mm512_xor_si512(r1, _mm512_maskz_loadu_epi8(mk, d[j] + half + off));
            }
            _mm512_mask_storeu_epi8(d[j] + off, mk, r0);
            _mm512_mask_storeu_epi8(d[j] + half + off, mk, r1);
        }
    }
}

void stream_mul_add_gf16_1src_avx512_gfni(uint8_t* const* dsts,
                                          uint32_t cnt,
                                          const uint8_t* src,
                                          const uint16_t* coeffs,
                                          size_t coded_bytes,
                                          bool accumulate) noexcept {
    if (coded_bytes == 0u || cnt == 0u) return;
    if (cnt == 1u) {
        stream_scale_gf16_1src_avx512_gfni(dsts[0], src, coeffs[0], coded_bytes, accumulate);
        return;
    }
    const size_t half = coded_bytes >> 1u;
    uint8_t* gf8_d[4];
    uint8_t  gf8_c[4];
    uint32_t n_gf8 = 0u;
    uint8_t* gf16_d[4];
    uint16_t gf16_c[4];
    uint32_t n_gf16 = 0u;

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint16_t c = coeffs[i];
        if ((c >> 8u) == 0u) {
            gf8_d[n_gf8] = dsts[i];
            gf8_c[n_gf8] = static_cast<uint8_t>(c);
            if (++n_gf8 == 4u) {
                stream_mul_add_gf8_1src_avx512_gfni(gf8_d, 4u, src, gf8_c, coded_bytes, accumulate);
                n_gf8 = 0u;
            }
        } else {
            gf16_d[n_gf16] = dsts[i];
            gf16_c[n_gf16] = c;
            if (++n_gf16 == 4u) {
                avx512_gfni_mul_add_gf16_4dst(gf16_d, src, gf16_c, half, accumulate);
                n_gf16 = 0u;
            }
        }
    }
    if (n_gf8 > 0u) {
        stream_mul_add_gf8_1src_avx512_gfni(gf8_d, n_gf8, src, gf8_c, coded_bytes, accumulate);
    }
    for (uint32_t k = 0u; k < n_gf16; ++k) {
        stream_scale_gf16_1src_avx512_gfni(gf16_d[k], src, gf16_c[k], coded_bytes, accumulate);
    }
}

static SERVAL_FORCE_INLINE __m512i bcast_m64_nolift(const uint64_t* mp) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm("" : "+r"(mp));
#endif
    return _mm512_set1_epi64(static_cast<long long>(*mp));
}


void stream_v3_eval_cache_avx512_gfni(uint8_t* dst,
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
    if (coded_bytes == 0u) return;
    if (patch_cnt > 64u) {
        stream_v3_patch_cache_batch_avx512_gfni(
            crt_base, mom_base, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes);
        patch_cnt = 0u;
    }
    const bool do_eval = (dst != nullptr);
    if (SERVAL_UNLIKELY((coded_bytes & 1u) != 0u)) {
        if (patch_cnt > 0u) {
            uint8_t* const m_dsts[4] = {mom_base, mom_base + coded_bytes, mom_base + 2u * coded_bytes, mom_base + 3u * coded_bytes};
            for (uint32_t k = 0u; k < patch_cnt; ++k) {
                if (crt_base != nullptr) {
                    const uint8_t* const sp = patch_srcs[k];
                    const uint16_t* const ps[3] = {patch_s0, patch_s1, patch_s2};
                    for (uint32_t bi = 0u; bi < 3u; ++bi) {
                        asm("" : "+r"(bi));
                        if (ps[bi] && ps[bi][k] != 0xFFFFu) stream_xor_1dst_avx512_gfni(crt_base + static_cast<size_t>(ps[bi][k]) * coded_bytes, &sp, 1u, coded_bytes, true);
                    }
                }
                if (mom_base != nullptr) stream_mul_add_gf16_1src_avx512_gfni(m_dsts, 4u, patch_srcs[k], patch_yp4 + 4u * k, coded_bytes, true);
            }
        }
        if (do_eval) {
            const uint8_t* ptr_buf[96];
            const uint8_t* const* cp = crt_ptrs_or_null;
            if (cp == nullptr && crt_cnt > 0u) {
                for (uint32_t i = 0u; i < crt_cnt; ++i) ptr_buf[i] = crt_base + static_cast<size_t>(i) * coded_bytes;
                cp = ptr_buf;
            }
            const uint8_t* m_srcs[5];
            uint16_t m_c16[5];
            uint32_t n_m = 0u;
            if (wire_or_null != nullptr) { m_srcs[n_m] = wire_or_null; m_c16[n_m] = 1u; ++n_m; }
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (wm16[j] != 0u) { m_srcs[n_m] = mom_base + static_cast<size_t>(j) * coded_bytes; m_c16[n_m] = wm16[j]; ++n_m; }
            }
            stream_dot_gf16_1dst_avx512_gfni(dst, m_srcs, m_c16, n_m, coded_bytes, false);
            if (crt_cnt > 0u) stream_dot_gf8_1dst_avx512_gfni(dst, cp, crt_coeffs, crt_cnt, coded_bytes, true);
        }
        return;
    }

    const size_t S = coded_bytes;
    const size_t half = S >> 1u;

    const uint8_t* ptr_buf[96];
    const uint8_t* const* c_ptrs = crt_ptrs_or_null;
    uint64_t cmat[96];
    uint64_t emat[12];
    bool eval_gf8 = false;
    if (do_eval) {
        if (c_ptrs == nullptr && crt_cnt > 0u) {
            for (uint32_t i = 0u; i < crt_cnt; ++i) {
                asm("" : "+r"(i));
                ptr_buf[i] = crt_base + static_cast<size_t>(i) * S;
            }
            c_ptrs = ptr_buf;
        }
        for (uint32_t i = 0u; i < crt_cnt; ++i) {
            asm("" : "+r"(i));
            cmat[i] = kGf8Gfni.mul_mat[crt_coeffs[i]];
        }
        eval_gf8 = (((wm16[0] | wm16[1] | wm16[2] | wm16[3]) >> 8u) == 0u);
        for (uint32_t j = 0u; j < 4u; ++j) {
            asm("" : "+r"(j));
            const uint8_t b0 = static_cast<uint8_t>(wm16[j] & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(wm16[j] >> 8u);
            emat[3u * j + 0u] = kGf8Gfni.mul_mat[b0];
            emat[3u * j + 1u] = kGf8Gfni.mul_mat[kAlpha.a20[b1]];
            emat[3u * j + 2u] = kGf8Gfni.mul_mat[static_cast<uint8_t>(b0 ^ b1)];
        }
    }

    const bool no_crt_patch = (crt_base == nullptr) || (patch_s0 == nullptr && patch_s1 == nullptr && patch_s2 == nullptr);
    uint8_t* b0p[64];
    uint8_t* b1p[64];
    uint8_t* b2p[64];
    uint64_t pmat[64][12];
    uint16_t patch_hi_or = 0u;
    for (uint32_t k = 0u; k < patch_cnt; ++k) {
        asm("" : "+r"(k));
        b0p[k] = (!no_crt_patch && patch_s0 != nullptr && patch_s0[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(patch_s0[k]) * S) : nullptr;
        b1p[k] = (!no_crt_patch && patch_s1 != nullptr && patch_s1[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(patch_s1[k]) * S) : nullptr;
        b2p[k] = (!no_crt_patch && patch_s2 != nullptr && patch_s2[k] != 0xFFFFu) ? (crt_base + static_cast<size_t>(patch_s2[k]) * S) : nullptr;
        const uint16_t y0 = patch_yp4[4u * k + 0u];
        const uint16_t y1 = patch_yp4[4u * k + 1u];
        const uint16_t y2 = patch_yp4[4u * k + 2u];
        const uint16_t y3 = patch_yp4[4u * k + 3u];
        patch_hi_or = static_cast<uint16_t>(patch_hi_or | y0 | y1 | y2 | y3);
        pmat[k][0] = kGf8Gfni.mul_mat[y0 & 0xFFu];
        pmat[k][3] = kGf8Gfni.mul_mat[y1 & 0xFFu];
        pmat[k][6] = kGf8Gfni.mul_mat[y2 & 0xFFu];
        pmat[k][9] = kGf8Gfni.mul_mat[y3 & 0xFFu];
    }
    uint32_t sh02_nn_mask = 0u;
    if (!no_crt_patch) {
        for (uint32_t k = 0u; k + 2u <= patch_cnt; k += 2u) {
            if (b0p[k] != nullptr && b0p[k] == b0p[k + 1u] &&
                b2p[k] != nullptr && b2p[k] == b2p[k + 1u] &&
                b1p[k] != nullptr && b1p[k + 1u] != nullptr && b1p[k] != b1p[k + 1u]) {
                sh02_nn_mask |= (UINT32_C(1) << (k >> 1u));
            }
        }
    }
    const bool patch_gf8 = ((patch_hi_or >> 8u) == 0u);
    if (!patch_gf8) {
        for (uint32_t k = 0u; k < patch_cnt; ++k) {
            asm("" : "+r"(k));
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t yv = patch_yp4[4u * k + j];
                const uint8_t x0 = static_cast<uint8_t>(yv & 0xFFu);
                const uint8_t x1 = static_cast<uint8_t>(yv >> 8u);
                pmat[k][3u * j + 1u] = (x1 == 0u) ? 0ULL : kGf8Gfni.mul_mat[kAlpha.a20[x1]];
                pmat[k][3u * j + 2u] = (x1 == 0u) ? pmat[k][3u * j + 0u] : kGf8Gfni.mul_mat[static_cast<uint8_t>(x0 ^ x1)];
            }
        }
    }

#if defined(__clang__)
    auto run_128_masked = [&](size_t off, __mmask64 mk) noexcept {
#else
    auto run_128_masked = [&](size_t off, __mmask64 mk) noexcept SERVAL_NOINLINE {
#endif
        __m512i m00 = _mm512_maskz_loadu_epi8(mk, mom_base + 0u * S + off), m01 = _mm512_maskz_loadu_epi8(mk, mom_base + 0u * S + half + off);
        __m512i m10 = _mm512_maskz_loadu_epi8(mk, mom_base + 1u * S + off), m11 = _mm512_maskz_loadu_epi8(mk, mom_base + 1u * S + half + off);
        __m512i m20 = _mm512_maskz_loadu_epi8(mk, mom_base + 2u * S + off), m21 = _mm512_maskz_loadu_epi8(mk, mom_base + 2u * S + half + off);
        __m512i m30 = _mm512_maskz_loadu_epi8(mk, mom_base + 3u * S + off), m31 = _mm512_maskz_loadu_epi8(mk, mom_base + 3u * S + half + off);

        if (patch_cnt > 0u) {
            auto mac_moms_128 = [&](__m512i v0, __m512i v1, const uint64_t* mp) noexcept {
                const __m512i vs = _mm512_xor_si512(v0, v1);
                { const __m512i m = gfmul512(v0, bcast_m64_nolift(mp + 0)); m00 = avx512_gfni_zmm_xor3(m00, m, gfmul512(v1, bcast_m64_nolift(mp + 1))); m01 = avx512_gfni_zmm_xor3(m01, m, gfmul512(vs, bcast_m64_nolift(mp + 2))); }
                { const __m512i m = gfmul512(v0, bcast_m64_nolift(mp + 3)); m10 = avx512_gfni_zmm_xor3(m10, m, gfmul512(v1, bcast_m64_nolift(mp + 4))); m11 = avx512_gfni_zmm_xor3(m11, m, gfmul512(vs, bcast_m64_nolift(mp + 5))); }
                { const __m512i m = gfmul512(v0, bcast_m64_nolift(mp + 6)); m20 = avx512_gfni_zmm_xor3(m20, m, gfmul512(v1, bcast_m64_nolift(mp + 7))); m21 = avx512_gfni_zmm_xor3(m21, m, gfmul512(vs, bcast_m64_nolift(mp + 8))); }
                { const __m512i m = gfmul512(v0, bcast_m64_nolift(mp + 9)); m30 = avx512_gfni_zmm_xor3(m30, m, gfmul512(v1, bcast_m64_nolift(mp + 10))); m31 = avx512_gfni_zmm_xor3(m31, m, gfmul512(vs, bcast_m64_nolift(mp + 11))); }
            };
            auto upd_bank_128 = [&](uint8_t* d, __m512i v0, __m512i v1) noexcept {
                if (d != nullptr) {
                    _mm512_mask_storeu_epi8(d + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, d + off), v0));
                    _mm512_mask_storeu_epi8(d + half + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, d + half + off), v1));
                }
            };
            for (uint32_t k = 0u; k < patch_cnt; ++k) {
                const uint8_t* const sp = patch_srcs[k];
                const __m512i v0 = _mm512_maskz_loadu_epi8(mk, sp + off), v1 = _mm512_maskz_loadu_epi8(mk, sp + half + off);
                if (!no_crt_patch) {
                    upd_bank_128(b0p[k], v0, v1);
                    upd_bank_128(b1p[k], v0, v1);
                    upd_bank_128(b2p[k], v0, v1);
                }
                mac_moms_128(v0, v1, pmat[k]);
            }
            _mm512_mask_storeu_epi8(mom_base + 0u * S + off, mk, m00); _mm512_mask_storeu_epi8(mom_base + 0u * S + half + off, mk, m01);
            _mm512_mask_storeu_epi8(mom_base + 1u * S + off, mk, m10); _mm512_mask_storeu_epi8(mom_base + 1u * S + half + off, mk, m11);
            _mm512_mask_storeu_epi8(mom_base + 2u * S + off, mk, m20); _mm512_mask_storeu_epi8(mom_base + 2u * S + half + off, mk, m21);
            _mm512_mask_storeu_epi8(mom_base + 3u * S + off, mk, m30); _mm512_mask_storeu_epi8(mom_base + 3u * S + half + off, mk, m31);
        }
        if (!do_eval) return;

        __m512i lo0 = (wire_or_null != nullptr) ? _mm512_maskz_loadu_epi8(mk, wire_or_null + off) : _mm512_setzero_si512();
        __m512i hi0 = (wire_or_null != nullptr) ? _mm512_maskz_loadu_epi8(mk, wire_or_null + half + off) : _mm512_setzero_si512();
        const uint64_t* const emp = emat;
        if (eval_gf8) {
            const __m512i e0 = bcast_m64_nolift(emp + 0), e1 = bcast_m64_nolift(emp + 3);
            const __m512i e2 = bcast_m64_nolift(emp + 6), e3 = bcast_m64_nolift(emp + 9);
            lo0 = avx512_gfni_zmm_xor3(lo0, gfmul512(m00, e0), gfmul512(m10, e1));
            lo0 = avx512_gfni_zmm_xor3(lo0, gfmul512(m20, e2), gfmul512(m30, e3));
            hi0 = avx512_gfni_zmm_xor3(hi0, gfmul512(m01, e0), gfmul512(m11, e1));
            hi0 = avx512_gfni_zmm_xor3(hi0, gfmul512(m21, e2), gfmul512(m31, e3));
        } else {
            { const __m512i m = gfmul512(m00, bcast_m64_nolift(emp + 0)); lo0 = avx512_gfni_zmm_xor3(lo0, m, gfmul512(m01, bcast_m64_nolift(emp + 1))); hi0 = avx512_gfni_zmm_xor3(hi0, m, gfmul512(_mm512_xor_si512(m00, m01), bcast_m64_nolift(emp + 2))); }
            { const __m512i m = gfmul512(m10, bcast_m64_nolift(emp + 3)); lo0 = avx512_gfni_zmm_xor3(lo0, m, gfmul512(m11, bcast_m64_nolift(emp + 4))); hi0 = avx512_gfni_zmm_xor3(hi0, m, gfmul512(_mm512_xor_si512(m10, m11), bcast_m64_nolift(emp + 5))); }
            { const __m512i m = gfmul512(m20, bcast_m64_nolift(emp + 6)); lo0 = avx512_gfni_zmm_xor3(lo0, m, gfmul512(m21, bcast_m64_nolift(emp + 7))); hi0 = avx512_gfni_zmm_xor3(hi0, m, gfmul512(_mm512_xor_si512(m20, m21), bcast_m64_nolift(emp + 8))); }
            { const __m512i m = gfmul512(m30, bcast_m64_nolift(emp + 9)); lo0 = avx512_gfni_zmm_xor3(lo0, m, gfmul512(m31, bcast_m64_nolift(emp + 10))); hi0 = avx512_gfni_zmm_xor3(hi0, m, gfmul512(_mm512_xor_si512(m30, m31), bcast_m64_nolift(emp + 11))); }
        }
        uint32_t i = 0u;
        for (; i + 2u <= crt_cnt; i += 2u) {
            if (i + 4u < crt_cnt) {
                const uint8_t* const pf = c_ptrs[i + 4u];
                _mm_prefetch(reinterpret_cast<const char*>(pf + off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + half + off), _MM_HINT_T0);
            }
            const uint8_t* const p0 = c_ptrs[i + 0u];
            const uint8_t* const p1 = c_ptrs[i + 1u];
            const __m512i mc0 = bcast_m64_nolift(cmat + i + 0u);
            const __m512i mc1 = bcast_m64_nolift(cmat + i + 1u);
            lo0 = avx512_gfni_zmm_xor3(lo0, gfmul512(_mm512_maskz_loadu_epi8(mk, p0 + off), mc0),
                                            gfmul512(_mm512_maskz_loadu_epi8(mk, p1 + off), mc1));
            hi0 = avx512_gfni_zmm_xor3(hi0, gfmul512(_mm512_maskz_loadu_epi8(mk, p0 + half + off), mc0),
                                            gfmul512(_mm512_maskz_loadu_epi8(mk, p1 + half + off), mc1));
        }
        if (i < crt_cnt) {
            const uint8_t* const p0 = c_ptrs[i];
            const __m512i mc0 = bcast_m64_nolift(cmat + i);
            lo0 = _mm512_xor_si512(lo0, gfmul512(_mm512_maskz_loadu_epi8(mk, p0 + off), mc0));
            hi0 = _mm512_xor_si512(hi0, gfmul512(_mm512_maskz_loadu_epi8(mk, p0 + half + off), mc0));
        }
        _mm512_mask_storeu_epi8(dst + off, mk, lo0);
        _mm512_mask_storeu_epi8(dst + half + off, mk, hi0);
    };

    const size_t n_256 = half >> 7u;
    const size_t rem_after_256 = half & 127u;
    auto run_tails = [&]() noexcept {
        size_t off = n_256 << 7u;
        if (rem_after_256 >= 64u) {
            run_128_masked(off, ~uint64_t{0u});
            off += 64u;
        }
        const size_t tail = half - off;
        if (tail > 0u) {
            run_128_masked(off, (UINT64_C(1) << tail) - 1u);
        }
    };

    auto run_256 = [&](size_t off) noexcept {
        __m512i m0a0 = _mm512_loadu_si512(mom_base + 0u * S + off),        m0b0 = _mm512_loadu_si512(mom_base + 0u * S + off + 64u);
        __m512i m0a1 = _mm512_loadu_si512(mom_base + 0u * S + half + off), m0b1 = _mm512_loadu_si512(mom_base + 0u * S + half + off + 64u);
        __m512i m1a0 = _mm512_loadu_si512(mom_base + 1u * S + off),        m1b0 = _mm512_loadu_si512(mom_base + 1u * S + off + 64u);
        __m512i m1a1 = _mm512_loadu_si512(mom_base + 1u * S + half + off), m1b1 = _mm512_loadu_si512(mom_base + 1u * S + half + off + 64u);
        __m512i m2a0 = _mm512_loadu_si512(mom_base + 2u * S + off),        m2b0 = _mm512_loadu_si512(mom_base + 2u * S + off + 64u);
        __m512i m2a1 = _mm512_loadu_si512(mom_base + 2u * S + half + off), m2b1 = _mm512_loadu_si512(mom_base + 2u * S + half + off + 64u);
        __m512i m3a0 = _mm512_loadu_si512(mom_base + 3u * S + off),        m3b0 = _mm512_loadu_si512(mom_base + 3u * S + off + 64u);
        __m512i m3a1 = _mm512_loadu_si512(mom_base + 3u * S + half + off), m3b1 = _mm512_loadu_si512(mom_base + 3u * S + half + off + 64u);

        if (patch_cnt > 0u) {
            auto mac_moms_16 = [&](__m512i va0, __m512i vb0, __m512i va1, __m512i vb1, const uint64_t* mp) noexcept {
                const __m512i vsa = _mm512_xor_si512(va0, va1);
                const __m512i vsb = _mm512_xor_si512(vb0, vb1);
                { const __m512i mk0 = bcast_m64_nolift(mp + 0), mk1 = bcast_m64_nolift(mp + 1), mk2 = bcast_m64_nolift(mp + 2);
                  const __m512i ma = gfmul512(va0, mk0), mb = gfmul512(vb0, mk0);
                  m0a0 = avx512_gfni_zmm_xor3(m0a0, ma, gfmul512(va1, mk1)); m0a1 = avx512_gfni_zmm_xor3(m0a1, ma, gfmul512(vsa, mk2));
                  m0b0 = avx512_gfni_zmm_xor3(m0b0, mb, gfmul512(vb1, mk1)); m0b1 = avx512_gfni_zmm_xor3(m0b1, mb, gfmul512(vsb, mk2)); }
                { const __m512i mk0 = bcast_m64_nolift(mp + 3), mk1 = bcast_m64_nolift(mp + 4), mk2 = bcast_m64_nolift(mp + 5);
                  const __m512i ma = gfmul512(va0, mk0), mb = gfmul512(vb0, mk0);
                  m1a0 = avx512_gfni_zmm_xor3(m1a0, ma, gfmul512(va1, mk1)); m1a1 = avx512_gfni_zmm_xor3(m1a1, ma, gfmul512(vsa, mk2));
                  m1b0 = avx512_gfni_zmm_xor3(m1b0, mb, gfmul512(vb1, mk1)); m1b1 = avx512_gfni_zmm_xor3(m1b1, mb, gfmul512(vsb, mk2)); }
                { const __m512i mk0 = bcast_m64_nolift(mp + 6), mk1 = bcast_m64_nolift(mp + 7), mk2 = bcast_m64_nolift(mp + 8);
                  const __m512i ma = gfmul512(va0, mk0), mb = gfmul512(vb0, mk0);
                  m2a0 = avx512_gfni_zmm_xor3(m2a0, ma, gfmul512(va1, mk1)); m2a1 = avx512_gfni_zmm_xor3(m2a1, ma, gfmul512(vsa, mk2));
                  m2b0 = avx512_gfni_zmm_xor3(m2b0, mb, gfmul512(vb1, mk1)); m2b1 = avx512_gfni_zmm_xor3(m2b1, mb, gfmul512(vsb, mk2)); }
                { const __m512i mk0 = bcast_m64_nolift(mp + 9), mk1 = bcast_m64_nolift(mp + 10), mk2 = bcast_m64_nolift(mp + 11);
                  const __m512i ma = gfmul512(va0, mk0), mb = gfmul512(vb0, mk0);
                  m3a0 = avx512_gfni_zmm_xor3(m3a0, ma, gfmul512(va1, mk1)); m3a1 = avx512_gfni_zmm_xor3(m3a1, ma, gfmul512(vsa, mk2));
                  m3b0 = avx512_gfni_zmm_xor3(m3b0, mb, gfmul512(vb1, mk1)); m3b1 = avx512_gfni_zmm_xor3(m3b1, mb, gfmul512(vsb, mk2)); }
            };
            uint32_t k = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            while (k < patch_cnt) {
                if (k + 2u < patch_cnt) {
                    const uint8_t* const pf = patch_srcs[k + 2u];
                    _mm_prefetch(reinterpret_cast<const char*>(pf + off), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + half + off), _MM_HINT_T0);
                }
                const uint8_t* const sp = patch_srcs[k];
                const __m512i va0 = _mm512_loadu_si512(sp + off),        vb0 = _mm512_loadu_si512(sp + off + 64u);
                const __m512i va1 = _mm512_loadu_si512(sp + half + off), vb1 = _mm512_loadu_si512(sp + half + off + 64u);
                mac_moms_16(va0, vb0, va1, vb1, pmat[k]);
                if (k + 1u < patch_cnt) {
                    const uint8_t* const sp1 = patch_srcs[k + 1u];
                    const __m512i ua0 = _mm512_loadu_si512(sp1 + off),        ub0 = _mm512_loadu_si512(sp1 + off + 64u);
                    const __m512i ua1 = _mm512_loadu_si512(sp1 + half + off), ub1 = _mm512_loadu_si512(sp1 + half + off + 64u);
                    if (!no_crt_patch) {
                        auto upd_pair = [&](uint8_t* d, uint8_t* e) noexcept {
                            if (d == e) {
                                if (d != nullptr) {
                                    _mm512_storeu_si512(d + off,              avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + off), va0, ua0));
                                    _mm512_storeu_si512(d + off + 64u,        avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + off + 64u), vb0, ub0));
                                    _mm512_storeu_si512(d + half + off,       avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + half + off), va1, ua1));
                                    _mm512_storeu_si512(d + half + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + half + off + 64u), vb1, ub1));
                                }
                            } else {
                                if (d != nullptr) {
                                    _mm512_storeu_si512(d + off,              _mm512_xor_si512(_mm512_loadu_si512(d + off), va0));
                                    _mm512_storeu_si512(d + off + 64u,        _mm512_xor_si512(_mm512_loadu_si512(d + off + 64u), vb0));
                                    _mm512_storeu_si512(d + half + off,       _mm512_xor_si512(_mm512_loadu_si512(d + half + off), va1));
                                    _mm512_storeu_si512(d + half + off + 64u, _mm512_xor_si512(_mm512_loadu_si512(d + half + off + 64u), vb1));
                                }
                                if (e != nullptr) {
                                    _mm512_storeu_si512(e + off,              _mm512_xor_si512(_mm512_loadu_si512(e + off), ua0));
                                    _mm512_storeu_si512(e + off + 64u,        _mm512_xor_si512(_mm512_loadu_si512(e + off + 64u), ub0));
                                    _mm512_storeu_si512(e + half + off,       _mm512_xor_si512(_mm512_loadu_si512(e + half + off), ua1));
                                    _mm512_storeu_si512(e + half + off + 64u, _mm512_xor_si512(_mm512_loadu_si512(e + half + off + 64u), ub1));
                                }
                            }
                        };
                        upd_pair(b0p[k], b0p[k + 1u]);
                        upd_pair(b1p[k], b1p[k + 1u]);
                        upd_pair(b2p[k], b2p[k + 1u]);
                    }
                    mac_moms_16(ua0, ub0, ua1, ub1, pmat[k + 1u]);
                    k += 2u;
                } else {
                    if (!no_crt_patch) {
                        uint8_t* const ds[3] = {b0p[k], b1p[k], b2p[k]};
                        for (uint32_t bi = 0u; bi < 3u; ++bi) {
                            uint8_t* const d = ds[bi];
                            if (d != nullptr) {
                                _mm512_storeu_si512(d + off,              _mm512_xor_si512(_mm512_loadu_si512(d + off), va0));
                                _mm512_storeu_si512(d + off + 64u,        _mm512_xor_si512(_mm512_loadu_si512(d + off + 64u), vb0));
                                _mm512_storeu_si512(d + half + off,       _mm512_xor_si512(_mm512_loadu_si512(d + half + off), va1));
                                _mm512_storeu_si512(d + half + off + 64u, _mm512_xor_si512(_mm512_loadu_si512(d + half + off + 64u), vb1));
                            }
                        }
                    }
                    ++k;
                }
            }
            _mm512_storeu_si512(mom_base + 0u * S + off, m0a0);        _mm512_storeu_si512(mom_base + 0u * S + off + 64u, m0b0);
            _mm512_storeu_si512(mom_base + 0u * S + half + off, m0a1); _mm512_storeu_si512(mom_base + 0u * S + half + off + 64u, m0b1);
            _mm512_storeu_si512(mom_base + 1u * S + off, m1a0);        _mm512_storeu_si512(mom_base + 1u * S + off + 64u, m1b0);
            _mm512_storeu_si512(mom_base + 1u * S + half + off, m1a1); _mm512_storeu_si512(mom_base + 1u * S + half + off + 64u, m1b1);
            _mm512_storeu_si512(mom_base + 2u * S + off, m2a0);        _mm512_storeu_si512(mom_base + 2u * S + off + 64u, m2b0);
            _mm512_storeu_si512(mom_base + 2u * S + half + off, m2a1); _mm512_storeu_si512(mom_base + 2u * S + half + off + 64u, m2b1);
            _mm512_storeu_si512(mom_base + 3u * S + off, m3a0);        _mm512_storeu_si512(mom_base + 3u * S + off + 64u, m3b0);
            _mm512_storeu_si512(mom_base + 3u * S + half + off, m3a1); _mm512_storeu_si512(mom_base + 3u * S + half + off + 64u, m3b1);
        }
        if (!do_eval) return;

        __m512i la = _mm512_setzero_si512(), lb = _mm512_setzero_si512();
        __m512i ha = _mm512_setzero_si512(), hb = _mm512_setzero_si512();
        if (wire_or_null != nullptr) {
            la = _mm512_loadu_si512(wire_or_null + off);        lb = _mm512_loadu_si512(wire_or_null + off + 64u);
            ha = _mm512_loadu_si512(wire_or_null + half + off); hb = _mm512_loadu_si512(wire_or_null + half + off + 64u);
        }
        const uint64_t* const emp = emat;
        if (eval_gf8) {
            const __m512i e0 = bcast_m64_nolift(emp + 0), e1 = bcast_m64_nolift(emp + 3);
            const __m512i e2 = bcast_m64_nolift(emp + 6), e3 = bcast_m64_nolift(emp + 9);
            la = avx512_gfni_zmm_xor3(la, gfmul512(m0a0, e0), gfmul512(m1a0, e1));
            la = avx512_gfni_zmm_xor3(la, gfmul512(m2a0, e2), gfmul512(m3a0, e3));
            lb = avx512_gfni_zmm_xor3(lb, gfmul512(m0b0, e0), gfmul512(m1b0, e1));
            lb = avx512_gfni_zmm_xor3(lb, gfmul512(m2b0, e2), gfmul512(m3b0, e3));
            ha = avx512_gfni_zmm_xor3(ha, gfmul512(m0a1, e0), gfmul512(m1a1, e1));
            ha = avx512_gfni_zmm_xor3(ha, gfmul512(m2a1, e2), gfmul512(m3a1, e3));
            hb = avx512_gfni_zmm_xor3(hb, gfmul512(m0b1, e0), gfmul512(m1b1, e1));
            hb = avx512_gfni_zmm_xor3(hb, gfmul512(m2b1, e2), gfmul512(m3b1, e3));
        } else {
            { const __m512i e0 = bcast_m64_nolift(emp + 0), e1 = bcast_m64_nolift(emp + 1), e2 = bcast_m64_nolift(emp + 2);
              const __m512i ma = gfmul512(m0a0, e0), mb = gfmul512(m0b0, e0);
              la = avx512_gfni_zmm_xor3(la, ma, gfmul512(m0a1, e1)); ha = avx512_gfni_zmm_xor3(ha, ma, gfmul512(_mm512_xor_si512(m0a0, m0a1), e2));
              lb = avx512_gfni_zmm_xor3(lb, mb, gfmul512(m0b1, e1)); hb = avx512_gfni_zmm_xor3(hb, mb, gfmul512(_mm512_xor_si512(m0b0, m0b1), e2)); }
            { const __m512i e0 = bcast_m64_nolift(emp + 3), e1 = bcast_m64_nolift(emp + 4), e2 = bcast_m64_nolift(emp + 5);
              const __m512i ma = gfmul512(m1a0, e0), mb = gfmul512(m1b0, e0);
              la = avx512_gfni_zmm_xor3(la, ma, gfmul512(m1a1, e1)); ha = avx512_gfni_zmm_xor3(ha, ma, gfmul512(_mm512_xor_si512(m1a0, m1a1), e2));
              lb = avx512_gfni_zmm_xor3(lb, mb, gfmul512(m1b1, e1)); hb = avx512_gfni_zmm_xor3(hb, mb, gfmul512(_mm512_xor_si512(m1b0, m1b1), e2)); }
            { const __m512i e0 = bcast_m64_nolift(emp + 6), e1 = bcast_m64_nolift(emp + 7), e2 = bcast_m64_nolift(emp + 8);
              const __m512i ma = gfmul512(m2a0, e0), mb = gfmul512(m2b0, e0);
              la = avx512_gfni_zmm_xor3(la, ma, gfmul512(m2a1, e1)); ha = avx512_gfni_zmm_xor3(ha, ma, gfmul512(_mm512_xor_si512(m2a0, m2a1), e2));
              lb = avx512_gfni_zmm_xor3(lb, mb, gfmul512(m2b1, e1)); hb = avx512_gfni_zmm_xor3(hb, mb, gfmul512(_mm512_xor_si512(m2b0, m2b1), e2)); }
            { const __m512i e0 = bcast_m64_nolift(emp + 9), e1 = bcast_m64_nolift(emp + 10), e2 = bcast_m64_nolift(emp + 11);
              const __m512i ma = gfmul512(m3a0, e0), mb = gfmul512(m3b0, e0);
              la = avx512_gfni_zmm_xor3(la, ma, gfmul512(m3a1, e1)); ha = avx512_gfni_zmm_xor3(ha, ma, gfmul512(_mm512_xor_si512(m3a0, m3a1), e2));
              lb = avx512_gfni_zmm_xor3(lb, mb, gfmul512(m3b1, e1)); hb = avx512_gfni_zmm_xor3(hb, mb, gfmul512(_mm512_xor_si512(m3b0, m3b1), e2)); }
        }
        uint32_t i = 0u;
        for (; i + 2u <= crt_cnt; i += 2u) {
            if (i + 4u < crt_cnt) {
                const uint8_t* const pf = c_ptrs[i + 4u];
                _mm_prefetch(reinterpret_cast<const char*>(pf + off), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pf + half + off), _MM_HINT_T0);
            }
            const uint8_t* const p0 = c_ptrs[i + 0u];
            const uint8_t* const p1 = c_ptrs[i + 1u];
            const __m512i mc0 = bcast_m64_nolift(cmat + i + 0u);
            const __m512i mc1 = bcast_m64_nolift(cmat + i + 1u);
            la = avx512_gfni_zmm_xor3(la, gfmul512(_mm512_loadu_si512(p0 + off), mc0),
                                          gfmul512(_mm512_loadu_si512(p1 + off), mc1));
            lb = avx512_gfni_zmm_xor3(lb, gfmul512(_mm512_loadu_si512(p0 + off + 64u), mc0),
                                          gfmul512(_mm512_loadu_si512(p1 + off + 64u), mc1));
            ha = avx512_gfni_zmm_xor3(ha, gfmul512(_mm512_loadu_si512(p0 + half + off), mc0),
                                          gfmul512(_mm512_loadu_si512(p1 + half + off), mc1));
            hb = avx512_gfni_zmm_xor3(hb, gfmul512(_mm512_loadu_si512(p0 + half + off + 64u), mc0),
                                          gfmul512(_mm512_loadu_si512(p1 + half + off + 64u), mc1));
        }
        if (i < crt_cnt) {
            const uint8_t* const p0 = c_ptrs[i];
            const __m512i mc0 = bcast_m64_nolift(cmat + i);
            la = _mm512_xor_si512(la, gfmul512(_mm512_loadu_si512(p0 + off), mc0));
            lb = _mm512_xor_si512(lb, gfmul512(_mm512_loadu_si512(p0 + off + 64u), mc0));
            ha = _mm512_xor_si512(ha, gfmul512(_mm512_loadu_si512(p0 + half + off), mc0));
            hb = _mm512_xor_si512(hb, gfmul512(_mm512_loadu_si512(p0 + half + off + 64u), mc0));
        }
        _mm512_storeu_si512(dst + off, la);        _mm512_storeu_si512(dst + off + 64u, lb);
        _mm512_storeu_si512(dst + half + off, ha); _mm512_storeu_si512(dst + half + off + 64u, hb);
    };

    if (patch_cnt > 0u && patch_gf8) {
        auto run_contig_patch = [&](size_t off, auto is_256_arg) noexcept {
            constexpr bool kIs256 = static_cast<bool>(is_256_arg);
            uint8_t* const mp0 = mom_base + 0u * S + off;
            uint8_t* const mp1 = mom_base + 1u * S + off;
            uint8_t* const mp2 = mom_base + 2u * S + off;
            uint8_t* const mp3 = mom_base + 3u * S + off;
            if constexpr (kIs256) {
                __m512i m00 = _mm512_loadu_si512(mp0), m01 = _mm512_loadu_si512(mp0 + 64u), m02 = _mm512_loadu_si512(mp0 + 128u), m03 = _mm512_loadu_si512(mp0 + 192u);
                __m512i m10 = _mm512_loadu_si512(mp1), m11 = _mm512_loadu_si512(mp1 + 64u), m12 = _mm512_loadu_si512(mp1 + 128u), m13 = _mm512_loadu_si512(mp1 + 192u);
                __m512i m20 = _mm512_loadu_si512(mp2), m21 = _mm512_loadu_si512(mp2 + 64u), m22 = _mm512_loadu_si512(mp2 + 128u), m23 = _mm512_loadu_si512(mp2 + 192u);
                __m512i m30 = _mm512_loadu_si512(mp3), m31 = _mm512_loadu_si512(mp3 + 64u), m32 = _mm512_loadu_si512(mp3 + 128u), m33 = _mm512_loadu_si512(mp3 + 192u);
                auto upd_c256 = [&](uint8_t* d, uint8_t* e, __m512i v0, __m512i v1, __m512i v2, __m512i v3, __m512i u0, __m512i u1, __m512i u2, __m512i u3) noexcept {
                    if (d == e) {
                        if (d != nullptr) {
                            _mm512_storeu_si512(d + off,        avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + off), v0, u0));
                            _mm512_storeu_si512(d + off + 64u,  avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + off + 64u), v1, u1));
                            _mm512_storeu_si512(d + off + 128u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + off + 128u), v2, u2));
                            _mm512_storeu_si512(d + off + 192u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d + off + 192u), v3, u3));
                        }
                    } else {
                        if (d != nullptr) {
                            _mm512_storeu_si512(d + off,        _mm512_xor_si512(_mm512_loadu_si512(d + off), v0));
                            _mm512_storeu_si512(d + off + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d + off + 64u), v1));
                            _mm512_storeu_si512(d + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(d + off + 128u), v2));
                            _mm512_storeu_si512(d + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(d + off + 192u), v3));
                        }
                        if (e != nullptr) {
                            _mm512_storeu_si512(e + off,        _mm512_xor_si512(_mm512_loadu_si512(e + off), u0));
                            _mm512_storeu_si512(e + off + 64u,  _mm512_xor_si512(_mm512_loadu_si512(e + off + 64u), u1));
                            _mm512_storeu_si512(e + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(e + off + 128u), u2));
                            _mm512_storeu_si512(e + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(e + off + 192u), u3));
                        }
                    }
                };
                uint32_t k = 0u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (; k + 2u <= patch_cnt; k += 2u) {
                    const uint8_t* const sp0 = patch_srcs[k];
                    const uint8_t* const sp1 = patch_srcs[k + 1u];
                    const __m512i v0 = _mm512_loadu_si512(sp0 + off), v1 = _mm512_loadu_si512(sp0 + off + 64u), v2 = _mm512_loadu_si512(sp0 + off + 128u), v3 = _mm512_loadu_si512(sp0 + off + 192u);
                    const __m512i u0 = _mm512_loadu_si512(sp1 + off), u1 = _mm512_loadu_si512(sp1 + off + 64u), u2 = _mm512_loadu_si512(sp1 + off + 128u), u3 = _mm512_loadu_si512(sp1 + off + 192u);
                    if ((sh02_nn_mask & (UINT32_C(1) << (k >> 1u))) != 0u) {
                        uint8_t* const d0 = b0p[k]; uint8_t* const d2 = b2p[k]; uint8_t* const d1 = b1p[k]; uint8_t* const e1 = b1p[k + 1u];
                        _mm512_storeu_si512(d0 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d0 + off), v0, u0));
                        _mm512_storeu_si512(d0 + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d0 + off + 64u), v1, u1));
                        _mm512_storeu_si512(d0 + off + 128u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d0 + off + 128u), v2, u2));
                        _mm512_storeu_si512(d0 + off + 192u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d0 + off + 192u), v3, u3));
                        _mm512_storeu_si512(d2 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d2 + off), v0, u0));
                        _mm512_storeu_si512(d2 + off + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d2 + off + 64u), v1, u1));
                        _mm512_storeu_si512(d2 + off + 128u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d2 + off + 128u), v2, u2));
                        _mm512_storeu_si512(d2 + off + 192u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d2 + off + 192u), v3, u3));
                        _mm512_storeu_si512(d1 + off, _mm512_xor_si512(_mm512_loadu_si512(d1 + off), v0));
                        _mm512_storeu_si512(d1 + off + 64u, _mm512_xor_si512(_mm512_loadu_si512(d1 + off + 64u), v1));
                        _mm512_storeu_si512(d1 + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(d1 + off + 128u), v2));
                        _mm512_storeu_si512(d1 + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(d1 + off + 192u), v3));
                        _mm512_storeu_si512(e1 + off, _mm512_xor_si512(_mm512_loadu_si512(e1 + off), u0));
                        _mm512_storeu_si512(e1 + off + 64u, _mm512_xor_si512(_mm512_loadu_si512(e1 + off + 64u), u1));
                        _mm512_storeu_si512(e1 + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(e1 + off + 128u), u2));
                        _mm512_storeu_si512(e1 + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(e1 + off + 192u), u3));
                    } else if (!no_crt_patch) {
                        uint8_t* const ds[3] = {b0p[k], b1p[k], b2p[k]};
                        uint8_t* const es[3] = {b0p[k + 1u], b1p[k + 1u], b2p[k + 1u]};
#if defined(__clang__)
                        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
                        _Pragma("GCC unroll 1")
#endif
                        for (uint32_t bi = 0u; bi < 3u; ++bi) {
                            asm volatile("" : "+r"(bi));
                            upd_c256(ds[bi], es[bi], v0, v1, v2, v3, u0, u1, u2, u3);
                        }
                    }
                    const uint64_t* const pm0 = pmat[k]; const uint64_t* const pm1 = pmat[k + 1u];
                    { const __m512i c0 = bcast_m64_nolift(pm0 + 0), c1 = bcast_m64_nolift(pm1 + 0);
                      m00 = avx512_gfni_zmm_xor3(m00, gfmul512(v0, c0), gfmul512(u0, c1)); m01 = avx512_gfni_zmm_xor3(m01, gfmul512(v1, c0), gfmul512(u1, c1));
                      m02 = avx512_gfni_zmm_xor3(m02, gfmul512(v2, c0), gfmul512(u2, c1)); m03 = avx512_gfni_zmm_xor3(m03, gfmul512(v3, c0), gfmul512(u3, c1)); }
                    { const __m512i c0 = bcast_m64_nolift(pm0 + 3), c1 = bcast_m64_nolift(pm1 + 3);
                      m10 = avx512_gfni_zmm_xor3(m10, gfmul512(v0, c0), gfmul512(u0, c1)); m11 = avx512_gfni_zmm_xor3(m11, gfmul512(v1, c0), gfmul512(u1, c1));
                      m12 = avx512_gfni_zmm_xor3(m12, gfmul512(v2, c0), gfmul512(u2, c1)); m13 = avx512_gfni_zmm_xor3(m13, gfmul512(v3, c0), gfmul512(u3, c1)); }
                    { const __m512i c0 = bcast_m64_nolift(pm0 + 6), c1 = bcast_m64_nolift(pm1 + 6);
                      m20 = avx512_gfni_zmm_xor3(m20, gfmul512(v0, c0), gfmul512(u0, c1)); m21 = avx512_gfni_zmm_xor3(m21, gfmul512(v1, c0), gfmul512(u1, c1));
                      m22 = avx512_gfni_zmm_xor3(m22, gfmul512(v2, c0), gfmul512(u2, c1)); m23 = avx512_gfni_zmm_xor3(m23, gfmul512(v3, c0), gfmul512(u3, c1)); }
                    { const __m512i c0 = bcast_m64_nolift(pm0 + 9), c1 = bcast_m64_nolift(pm1 + 9);
                      m30 = avx512_gfni_zmm_xor3(m30, gfmul512(v0, c0), gfmul512(u0, c1)); m31 = avx512_gfni_zmm_xor3(m31, gfmul512(v1, c0), gfmul512(u1, c1));
                      m32 = avx512_gfni_zmm_xor3(m32, gfmul512(v2, c0), gfmul512(u2, c1)); m33 = avx512_gfni_zmm_xor3(m33, gfmul512(v3, c0), gfmul512(u3, c1)); }
                }
                if (k < patch_cnt) {
                    const uint8_t* const sp = patch_srcs[k];
                    const __m512i v0 = _mm512_loadu_si512(sp + off), v1 = _mm512_loadu_si512(sp + off + 64u), v2 = _mm512_loadu_si512(sp + off + 128u), v3 = _mm512_loadu_si512(sp + off + 192u);
                    if (!no_crt_patch) {
                        uint8_t* const ds[3] = {b0p[k], b1p[k], b2p[k]};
#if defined(__clang__)
                        _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
                        _Pragma("GCC unroll 1")
#endif
                        for (uint32_t bi = 0u; bi < 3u; ++bi) {
                            asm volatile("" : "+r"(bi));
                            if (uint8_t* const d = ds[bi]) {
                                _mm512_storeu_si512(d + off,        _mm512_xor_si512(_mm512_loadu_si512(d + off), v0));
                                _mm512_storeu_si512(d + off + 64u,  _mm512_xor_si512(_mm512_loadu_si512(d + off + 64u), v1));
                                _mm512_storeu_si512(d + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(d + off + 128u), v2));
                                _mm512_storeu_si512(d + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(d + off + 192u), v3));
                            }
                        }
                    }
                    const uint64_t* const pm = pmat[k];
                    const __m512i c0 = bcast_m64_nolift(pm + 0), c1 = bcast_m64_nolift(pm + 3), c2 = bcast_m64_nolift(pm + 6), c3 = bcast_m64_nolift(pm + 9);
                    m00 = _mm512_xor_si512(m00, gfmul512(v0, c0)); m01 = _mm512_xor_si512(m01, gfmul512(v1, c0)); m02 = _mm512_xor_si512(m02, gfmul512(v2, c0)); m03 = _mm512_xor_si512(m03, gfmul512(v3, c0));
                    m10 = _mm512_xor_si512(m10, gfmul512(v0, c1)); m11 = _mm512_xor_si512(m11, gfmul512(v1, c1)); m12 = _mm512_xor_si512(m12, gfmul512(v2, c1)); m13 = _mm512_xor_si512(m13, gfmul512(v3, c1));
                    m20 = _mm512_xor_si512(m20, gfmul512(v0, c2)); m21 = _mm512_xor_si512(m21, gfmul512(v1, c2)); m22 = _mm512_xor_si512(m22, gfmul512(v2, c2)); m23 = _mm512_xor_si512(m23, gfmul512(v3, c2));
                    m30 = _mm512_xor_si512(m30, gfmul512(v0, c3)); m31 = _mm512_xor_si512(m31, gfmul512(v1, c3)); m32 = _mm512_xor_si512(m32, gfmul512(v2, c3)); m33 = _mm512_xor_si512(m33, gfmul512(v3, c3));
                }
                _mm512_storeu_si512(mp0, m00); _mm512_storeu_si512(mp0 + 64u, m01); _mm512_storeu_si512(mp0 + 128u, m02); _mm512_storeu_si512(mp0 + 192u, m03);
                _mm512_storeu_si512(mp1, m10); _mm512_storeu_si512(mp1 + 64u, m11); _mm512_storeu_si512(mp1 + 128u, m12); _mm512_storeu_si512(mp1 + 192u, m13);
                _mm512_storeu_si512(mp2, m20); _mm512_storeu_si512(mp2 + 64u, m21); _mm512_storeu_si512(mp2 + 128u, m22); _mm512_storeu_si512(mp2 + 192u, m23);
                _mm512_storeu_si512(mp3, m30); _mm512_storeu_si512(mp3 + 64u, m31); _mm512_storeu_si512(mp3 + 128u, m32); _mm512_storeu_si512(mp3 + 192u, m33);
            } else {
                __mmask64 mk = (S - off >= 64u) ? ~uint64_t{0u} : ((UINT64_C(1) << (S - off)) - 1u);
                __m512i m00 = _mm512_maskz_loadu_epi8(mk, mp0), m10 = _mm512_maskz_loadu_epi8(mk, mp1);
                __m512i m20 = _mm512_maskz_loadu_epi8(mk, mp2), m30 = _mm512_maskz_loadu_epi8(mk, mp3);
                uint32_t k = 0u;
                for (; k + 2u <= patch_cnt; k += 2u) {
                    const __m512i v0 = _mm512_maskz_loadu_epi8(mk, patch_srcs[k] + off);
                    const __m512i u0 = _mm512_maskz_loadu_epi8(mk, patch_srcs[k + 1u] + off);
                    if (!no_crt_patch) {
                        uint8_t* const ds[3] = {b0p[k], b1p[k], b2p[k]};
                        uint8_t* const es[3] = {b0p[k + 1u], b1p[k + 1u], b2p[k + 1u]};
                        for (uint32_t bi = 0u; bi < 3u; ++bi) {
                            if (ds[bi] == es[bi]) {
                                if (ds[bi] != nullptr) _mm512_mask_storeu_epi8(ds[bi] + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, ds[bi] + off), v0, u0));
                            } else {
                                if (ds[bi] != nullptr) _mm512_mask_storeu_epi8(ds[bi] + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, ds[bi] + off), v0));
                                if (es[bi] != nullptr) _mm512_mask_storeu_epi8(es[bi] + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, es[bi] + off), u0));
                            }
                        }
                    }
                    const uint64_t* const pm0 = pmat[k]; const uint64_t* const pm1 = pmat[k + 1u];
                    m00 = avx512_gfni_zmm_xor3(m00, gfmul512(v0, bcast_m64_nolift(pm0 + 0)), gfmul512(u0, bcast_m64_nolift(pm1 + 0)));
                    m10 = avx512_gfni_zmm_xor3(m10, gfmul512(v0, bcast_m64_nolift(pm0 + 3)), gfmul512(u0, bcast_m64_nolift(pm1 + 3)));
                    m20 = avx512_gfni_zmm_xor3(m20, gfmul512(v0, bcast_m64_nolift(pm0 + 6)), gfmul512(u0, bcast_m64_nolift(pm1 + 6)));
                    m30 = avx512_gfni_zmm_xor3(m30, gfmul512(v0, bcast_m64_nolift(pm0 + 9)), gfmul512(u0, bcast_m64_nolift(pm1 + 9)));
                }
                if (k < patch_cnt) {
                    const __m512i v0 = _mm512_maskz_loadu_epi8(mk, patch_srcs[k] + off);
                    if (!no_crt_patch) {
                        uint8_t* const ds[3] = {b0p[k], b1p[k], b2p[k]};
                        for (uint32_t bi = 0u; bi < 3u; ++bi) {
                            if (ds[bi] != nullptr) _mm512_mask_storeu_epi8(ds[bi] + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, ds[bi] + off), v0));
                        }
                    }
                    const uint64_t* const pm = pmat[k];
                    m00 = _mm512_xor_si512(m00, gfmul512(v0, bcast_m64_nolift(pm + 0)));
                    m10 = _mm512_xor_si512(m10, gfmul512(v0, bcast_m64_nolift(pm + 3)));
                    m20 = _mm512_xor_si512(m20, gfmul512(v0, bcast_m64_nolift(pm + 6)));
                    m30 = _mm512_xor_si512(m30, gfmul512(v0, bcast_m64_nolift(pm + 9)));
                }
                _mm512_mask_storeu_epi8(mp0, mk, m00); _mm512_mask_storeu_epi8(mp1, mk, m10);
                _mm512_mask_storeu_epi8(mp2, mk, m20); _mm512_mask_storeu_epi8(mp3, mk, m30);
            }
        };
        size_t off = 0u;
        for (; off + 256u <= S; off += 256u) run_contig_patch(off, std::true_type{});
        for (; off < S; off += 64u) run_contig_patch(off, std::false_type{});
        if (!do_eval) return;
        patch_cnt = 0u;
    }

    if (reverse_strips) run_tails();
    for (size_t step = 0u; step < n_256; ++step) {
        const size_t s = reverse_strips ? (n_256 - 1u - step) : step;
        run_256(s << 7u);
    }
    if (!reverse_strips) run_tails();
}

void stream_v3_add_src_slide_avx512_gfni(uint8_t* raw_p,
                                         uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2,
                                         uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2,
                                         uint8_t* mom_base,
                                         const uint8_t* data,
                                         const uint16_t* ev_ypows4,
                                         const uint16_t* in_ypows4,
                                         size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const size_t half = coded_bytes >> 1u;
    uint8_t ek[4][3], ik[4][3];
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint8_t eb0 = static_cast<uint8_t>(ev_ypows4[j] & 0xFFu);
        const uint8_t eb1 = static_cast<uint8_t>(ev_ypows4[j] >> 8u);
        ek[j][0] = eb0;
        ek[j][1] = kAlpha.a20[eb1];
        ek[j][2] = static_cast<uint8_t>(eb0 ^ eb1);

        const uint8_t ib0 = static_cast<uint8_t>(in_ypows4[j] & 0xFFu);
        const uint8_t ib1 = static_cast<uint8_t>(in_ypows4[j] >> 8u);
        ik[j][0] = ib0;
        ik[j][1] = kAlpha.a20[ib1];
        ik[j][2] = static_cast<uint8_t>(ib0 ^ ib1);
    }

    const bool same0 = (ev_b0 == in_b0);
    const bool same1 = (ev_b1 == in_b1);
    const bool same2 = (ev_b2 == in_b2);
    auto update_crt_pair = [&](size_t o, __m512i o0, __m512i o1, __m512i n0, __m512i n1) noexcept {
        if (same0) {
            if (ev_b0 != nullptr) {
                _mm512_storeu_si512(ev_b0 + o, avx512_gfni_zmm_xor3(_mm512_loadu_si512(ev_b0 + o), o0, n0));
                _mm512_storeu_si512(ev_b0 + half + o, avx512_gfni_zmm_xor3(_mm512_loadu_si512(ev_b0 + half + o), o1, n1));
            }
        } else {
            if (ev_b0 != nullptr) {
                _mm512_storeu_si512(ev_b0 + o, _mm512_xor_si512(_mm512_loadu_si512(ev_b0 + o), o0));
                _mm512_storeu_si512(ev_b0 + half + o, _mm512_xor_si512(_mm512_loadu_si512(ev_b0 + half + o), o1));
            }
            if (in_b0 != nullptr) {
                _mm512_storeu_si512(in_b0 + o, _mm512_xor_si512(_mm512_loadu_si512(in_b0 + o), n0));
                _mm512_storeu_si512(in_b0 + half + o, _mm512_xor_si512(_mm512_loadu_si512(in_b0 + half + o), n1));
            }
        }
        if (same1) {
            if (ev_b1 != nullptr) {
                _mm512_storeu_si512(ev_b1 + o, avx512_gfni_zmm_xor3(_mm512_loadu_si512(ev_b1 + o), o0, n0));
                _mm512_storeu_si512(ev_b1 + half + o, avx512_gfni_zmm_xor3(_mm512_loadu_si512(ev_b1 + half + o), o1, n1));
            }
        } else {
            if (ev_b1 != nullptr) {
                _mm512_storeu_si512(ev_b1 + o, _mm512_xor_si512(_mm512_loadu_si512(ev_b1 + o), o0));
                _mm512_storeu_si512(ev_b1 + half + o, _mm512_xor_si512(_mm512_loadu_si512(ev_b1 + half + o), o1));
            }
            if (in_b1 != nullptr) {
                _mm512_storeu_si512(in_b1 + o, _mm512_xor_si512(_mm512_loadu_si512(in_b1 + o), n0));
                _mm512_storeu_si512(in_b1 + half + o, _mm512_xor_si512(_mm512_loadu_si512(in_b1 + half + o), n1));
            }
        }
        if (same2) {
            if (ev_b2 != nullptr) {
                _mm512_storeu_si512(ev_b2 + o, avx512_gfni_zmm_xor3(_mm512_loadu_si512(ev_b2 + o), o0, n0));
                _mm512_storeu_si512(ev_b2 + half + o, avx512_gfni_zmm_xor3(_mm512_loadu_si512(ev_b2 + half + o), o1, n1));
            }
        } else {
            if (ev_b2 != nullptr) {
                _mm512_storeu_si512(ev_b2 + o, _mm512_xor_si512(_mm512_loadu_si512(ev_b2 + o), o0));
                _mm512_storeu_si512(ev_b2 + half + o, _mm512_xor_si512(_mm512_loadu_si512(ev_b2 + half + o), o1));
            }
            if (in_b2 != nullptr) {
                _mm512_storeu_si512(in_b2 + o, _mm512_xor_si512(_mm512_loadu_si512(in_b2 + o), n0));
                _mm512_storeu_si512(in_b2 + half + o, _mm512_xor_si512(_mm512_loadu_si512(in_b2 + half + o), n1));
            }
        }
    };

    const bool slide_gf8 =
        (((ev_ypows4[0] | ev_ypows4[1] | ev_ypows4[2] | ev_ypows4[3] |
           in_ypows4[0] | in_ypows4[1] | in_ypows4[2] | in_ypows4[3]) >> 8u) == 0u);
    size_t off = 0u;
    if (slide_gf8) {
        const __m512i ve0 = bcast_mat512(ek[0][0]), vi0 = bcast_mat512(ik[0][0]);
        const __m512i ve1 = bcast_mat512(ek[1][0]), vi1 = bcast_mat512(ik[1][0]);
        const __m512i ve2 = bcast_mat512(ek[2][0]), vi2 = bcast_mat512(ik[2][0]);
        const __m512i ve3 = bcast_mat512(ek[3][0]), vi3 = bcast_mat512(ik[3][0]);
        for (; off + 64u <= half; off += 64u) {
            const __m512i o0 = _mm512_loadu_si512(raw_p + off);
            const __m512i o1 = _mm512_loadu_si512(raw_p + half + off);
            const __m512i n0 = _mm512_loadu_si512(data + off);
            const __m512i n1 = _mm512_loadu_si512(data + half + off);
            _mm512_storeu_si512(raw_p + off, n0);
            _mm512_storeu_si512(raw_p + half + off, n1);
            update_crt_pair(off, o0, o1, n0, n1);
            { uint8_t* const mj = mom_base + 0u * coded_bytes;
              _mm512_storeu_si512(mj + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + off), gfmul512(o0, ve0), gfmul512(n0, vi0)));
              _mm512_storeu_si512(mj + half + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + half + off), gfmul512(o1, ve0), gfmul512(n1, vi0))); }
            { uint8_t* const mj = mom_base + 1u * coded_bytes;
              _mm512_storeu_si512(mj + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + off), gfmul512(o0, ve1), gfmul512(n0, vi1)));
              _mm512_storeu_si512(mj + half + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + half + off), gfmul512(o1, ve1), gfmul512(n1, vi1))); }
            { uint8_t* const mj = mom_base + 2u * coded_bytes;
              _mm512_storeu_si512(mj + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + off), gfmul512(o0, ve2), gfmul512(n0, vi2)));
              _mm512_storeu_si512(mj + half + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + half + off), gfmul512(o1, ve2), gfmul512(n1, vi2))); }
            { uint8_t* const mj = mom_base + 3u * coded_bytes;
              _mm512_storeu_si512(mj + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + off), gfmul512(o0, ve3), gfmul512(n0, vi3)));
              _mm512_storeu_si512(mj + half + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(mj + half + off), gfmul512(o1, ve3), gfmul512(n1, vi3))); }
        }
    }
    for (; off + 64u <= half; off += 64u) {
        const __m512i o0 = _mm512_loadu_si512(raw_p + off);
        const __m512i o1 = _mm512_loadu_si512(raw_p + half + off);
        const __m512i n0 = _mm512_loadu_si512(data + off);
        const __m512i n1 = _mm512_loadu_si512(data + half + off);
        _mm512_storeu_si512(raw_p + off, n0);
        _mm512_storeu_si512(raw_p + half + off, n1);
        update_crt_pair(off, o0, o1, n0, n1);

        const __m512i os = _mm512_xor_si512(o0, o1);
        const __m512i ns = _mm512_xor_si512(n0, n1);
        for (uint32_t j = 0u; j < 3u; ++j) {
            uint8_t* const mj = mom_base + static_cast<size_t>(j) * coded_bytes;
            const __m512i mo = gfmul512(o0, bcast_mat512(ek[j][0]));
            const __m512i mn = gfmul512(n0, bcast_mat512(ik[j][0]));
            const __m512i m_sum = _mm512_xor_si512(mo, mn);
            const __m512i d0 = avx512_gfni_zmm_xor3(m_sum,
                                                    gfmul512(o1, bcast_mat512(ek[j][1])),
                                                    gfmul512(n1, bcast_mat512(ik[j][1])));
            const __m512i d1 = avx512_gfni_zmm_xor3(m_sum,
                                                    gfmul512(os, bcast_mat512(ek[j][2])),
                                                    gfmul512(ns, bcast_mat512(ik[j][2])));
            _mm512_storeu_si512(mj + off, _mm512_xor_si512(_mm512_loadu_si512(mj + off), d0));
            _mm512_storeu_si512(mj + half + off, _mm512_xor_si512(_mm512_loadu_si512(mj + half + off), d1));
        }
        {
            uint8_t* const m3 = mom_base + 3u * coded_bytes;
            const __m512i mo = gfmul512_evex(o0, ek[3][0]);
            const __m512i mn = gfmul512_evex(n0, ik[3][0]);
            const __m512i m_sum = _mm512_xor_si512(mo, mn);
            const __m512i d0 = avx512_gfni_zmm_xor3(m_sum,
                                                    gfmul512_evex(o1, ek[3][1]),
                                                    gfmul512_evex(n1, ik[3][1]));
            const __m512i d1 = avx512_gfni_zmm_xor3(m_sum,
                                                    gfmul512_evex(os, ek[3][2]),
                                                    gfmul512_evex(ns, ik[3][2]));
            _mm512_storeu_si512(m3 + off, _mm512_xor_si512(_mm512_loadu_si512(m3 + off), d0));
            _mm512_storeu_si512(m3 + half + off, _mm512_xor_si512(_mm512_loadu_si512(m3 + half + off), d1));
        }
    }
    if (off < half) {
        const __mmask64 mk = (UINT64_C(1) << (half - off)) - 1u;
        const __m512i o0 = _mm512_maskz_loadu_epi8(mk, raw_p + off);
        const __m512i o1 = _mm512_maskz_loadu_epi8(mk, raw_p + half + off);
        const __m512i n0 = _mm512_maskz_loadu_epi8(mk, data + off);
        const __m512i n1 = _mm512_maskz_loadu_epi8(mk, data + half + off);
        _mm512_mask_storeu_epi8(raw_p + off, mk, n0);
        _mm512_mask_storeu_epi8(raw_p + half + off, mk, n1);

        auto mask_xor = [&](uint8_t* p, __m512i v) noexcept {
            if (p != nullptr) {
                _mm512_mask_storeu_epi8(p + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, p + off), v));
            }
        };
        auto mask_xor_hi = [&](uint8_t* p, __m512i v) noexcept {
            if (p != nullptr) {
                _mm512_mask_storeu_epi8(p + half + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, p + half + off), v));
            }
        };
        mask_xor(ev_b0, o0); mask_xor_hi(ev_b0, o1);
        mask_xor(in_b0, n0); mask_xor_hi(in_b0, n1);
        mask_xor(ev_b1, o0); mask_xor_hi(ev_b1, o1);
        mask_xor(in_b1, n0); mask_xor_hi(in_b1, n1);
        mask_xor(ev_b2, o0); mask_xor_hi(ev_b2, o1);
        mask_xor(in_b2, n0); mask_xor_hi(in_b2, n1);

        const __m512i os = _mm512_xor_si512(o0, o1);
        const __m512i ns = _mm512_xor_si512(n0, n1);
        for (uint32_t j = 0u; j < 4u; ++j) {
#if defined(__GNUC__) || defined(__clang__)
            asm("" : "+r"(j));
#endif
            uint8_t* const mj = mom_base + static_cast<size_t>(j) * coded_bytes;
            const __m512i m_sum = _mm512_xor_si512(gfmul512(o0, bcast_mat512(ek[j][0])),
                                                   gfmul512(n0, bcast_mat512(ik[j][0])));
            const __m512i d0 = avx512_gfni_zmm_xor3(m_sum,
                                                    gfmul512(o1, bcast_mat512(ek[j][1])),
                                                    gfmul512(n1, bcast_mat512(ik[j][1])));
            const __m512i d1 = avx512_gfni_zmm_xor3(m_sum,
                                                    gfmul512(os, bcast_mat512(ek[j][2])),
                                                    gfmul512(ns, bcast_mat512(ik[j][2])));
            _mm512_mask_storeu_epi8(mj + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, mj + off), d0));
            _mm512_mask_storeu_epi8(mj + half + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, mj + half + off), d1));
        }
    }
}

void stream_v3_patch_cache_batch_avx512_gfni(uint8_t* crt_base,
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
                    stream_xor_1dst_avx512_gfni(crt_base + static_cast<size_t>(slots[bi][k]) * coded_bytes, &sp, 1u, coded_bytes, true);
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
        stream_v3_eval_cache_avx512_gfni(
            nullptr, nullptr, crt_base, nullptr, nullptr, 0u, mom_base, dummy_wm,
            srcs + i0,
            s0p, s1p, s2p,
            ypows4_flat + 4u * i0, sub, coded_bytes, false);
    }
}

// ============================================================================
// 9. Direct Planar GF(2^32) 1-Dst Dot & 1-Src Fan-Out (0 Pointer-Array Setup!)
// ============================================================================

// Isolated 1-source fastpath (hoists all 9 GFNI broadcasts once outside the byte loop -> 19 ZMMs,
// 0 spills at -O3, and keeps Clang -O0 frame < 32 KiB).
static SERVAL_NOINLINE void avx512_gfni_scale_gf32_1src(uint8_t* dst,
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
    const __m512i c0 = bcast_mat512(static_cast<uint8_t>(tw.k[0]));
    const __m512i c1 = bcast_mat512(static_cast<uint8_t>(tw.k[1]));
    const __m512i c2 = bcast_mat512(static_cast<uint8_t>(tw.k[2]));
    const __m512i c3 = bcast_mat512(static_cast<uint8_t>(tw.k[3]));
    const __m512i c4 = bcast_mat512(static_cast<uint8_t>(tw.k[4]));
    const __m512i c5 = bcast_mat512(static_cast<uint8_t>(tw.k[5]));
    const __m512i c6 = bcast_mat512(static_cast<uint8_t>(tw.k[6]));
    const __m512i c7 = bcast_mat512(static_cast<uint8_t>(tw.k[7]));
    const __m512i c8 = bcast_mat512(static_cast<uint8_t>(tw.k[8]));

    size_t off = 0u;
    for (; off + 64u <= q; off += 64u) {
        const __m512i v0 = _mm512_loadu_si512(src + off);
        const __m512i v2 = _mm512_loadu_si512(src + q + off);
        const __m512i v1 = _mm512_loadu_si512(src + q2 + off);
        const __m512i v3 = _mm512_loadu_si512(src + q3 + off);
        const __m512i mp = gfmul512(v0, c0);
        const __m512i p0 = _mm512_xor_si512(mp, gfmul512(v1, c1));
        const __m512i p1 = _mm512_xor_si512(mp, gfmul512(_mm512_xor_si512(v0, v1), c2));
        const __m512i mq = gfmul512(v2, c3);
        const __m512i q0 = _mm512_xor_si512(mq, gfmul512(v3, c4));
        const __m512i q1 = _mm512_xor_si512(mq, gfmul512(_mm512_xor_si512(v2, v3), c5));
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i mr = gfmul512(u0, c6);
        const __m512i r0 = _mm512_xor_si512(mr, gfmul512(u1, c7));
        const __m512i r1 = _mm512_xor_si512(mr, gfmul512(_mm512_xor_si512(u0, u1), c8));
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
        const __m512i mp = gfmul512(v0, c0);
        const __m512i p0 = _mm512_xor_si512(mp, gfmul512(v1, c1));
        const __m512i p1 = _mm512_xor_si512(mp, gfmul512(_mm512_xor_si512(v0, v1), c2));
        const __m512i mq = gfmul512(v2, c3);
        const __m512i q0 = _mm512_xor_si512(mq, gfmul512(v3, c4));
        const __m512i q1 = _mm512_xor_si512(mq, gfmul512(_mm512_xor_si512(v2, v3), c5));
        const __m512i u0 = _mm512_xor_si512(v0, v2);
        const __m512i u1 = _mm512_xor_si512(v1, v3);
        const __m512i mr = gfmul512(u0, c6);
        const __m512i r0 = _mm512_xor_si512(mr, gfmul512(u1, c7));
        const __m512i r1 = _mm512_xor_si512(mr, gfmul512(_mm512_xor_si512(u0, u1), c8));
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
                avx512_gfni_scale_gf32_1src(dst, dst, dst_c, coded_bytes, false);
            }
            accumulate = true;
        }
    }

    const size_t q = coded_bytes >> 2u;
    const size_t q2 = q * 2u;
    const size_t q3 = q * 3u;

    // Precompute Karatsuba bytes once per source chunk of <= 32.
    Tw32Entry tw_buf[32];
    uint32_t chunk_c[32];

    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = (srcs[base + i] == dst) ? 0u : coeffs[base + i];
            chunk_c[i] = c;
            if (c != 0u) tw_buf[i] = avx512_gfni_make_tw32(c);
        }

        // 2x64B = 128B register-tiled delayed Karatsuba (single load of v0..v3 per 64B, 0 spills!).
        size_t off = 0u;
        for (; off + 128u <= q; off += 128u) {
            const __m512i z = _mm512_setzero_si512();
            __m512i p0a = z, p1a = z, q0a = z, q1a = z, r0a = z, r1a = z;
            __m512i p0b = z, p1b = z, q0b = z, q1b = z, r0b = z, r1b = z;

            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                {
                    const __m512i v0 = _mm512_loadu_si512(sp);
                    const __m512i v2 = _mm512_loadu_si512(sp + q);
                    const __m512i v1 = _mm512_loadu_si512(sp + q2);
                    const __m512i v3 = _mm512_loadu_si512(sp + q3);
                    {
                        const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                        p0a = avx512_gfni_zmm_xor3(p0a, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                        p1a = avx512_gfni_zmm_xor3(p1a, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                    }
                    {
                        const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                        q0a = avx512_gfni_zmm_xor3(q0a, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                        q1a = avx512_gfni_zmm_xor3(q1a, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                    }
                    {
                        const __m512i u0 = _mm512_xor_si512(v0, v2);
                        const __m512i u1 = _mm512_xor_si512(v1, v3);
                        const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                        r0a = avx512_gfni_zmm_xor3(r0a, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                        r1a = avx512_gfni_zmm_xor3(r1a, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
                    }
                }
                    {
                    const __m512i v0 = _mm512_loadu_si512(sp + 64u);
                    const __m512i v2 = _mm512_loadu_si512(sp + q + 64u);
                    const __m512i v1 = _mm512_loadu_si512(sp + q2 + 64u);
                    const __m512i v3 = _mm512_loadu_si512(sp + q3 + 64u);
                    {
                        const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                        p0b = avx512_gfni_zmm_xor3(p0b, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                        p1b = avx512_gfni_zmm_xor3(p1b, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                    }
                    {
                        const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                        q0b = avx512_gfni_zmm_xor3(q0b, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                        q1b = avx512_gfni_zmm_xor3(q1b, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                    }
                    {
                        const __m512i u0 = _mm512_xor_si512(v0, v2);
                        const __m512i u1 = _mm512_xor_si512(v1, v3);
                        const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                        r0b = avx512_gfni_zmm_xor3(r0b, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                        r1b = avx512_gfni_zmm_xor3(r1b, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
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
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_loadu_si512(sp);
                const __m512i v2 = _mm512_loadu_si512(sp + q);
                const __m512i v1 = _mm512_loadu_si512(sp + q2);
                const __m512i v3 = _mm512_loadu_si512(sp + q3);
                {
                    const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                    p0 = avx512_gfni_zmm_xor3(p0, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                    p1 = avx512_gfni_zmm_xor3(p1, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                }
                {
                    const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                    q0 = avx512_gfni_zmm_xor3(q0, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                    q1 = avx512_gfni_zmm_xor3(q1, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                }
                {
                    const __m512i u0 = _mm512_xor_si512(v0, v2);
                    const __m512i u1 = _mm512_xor_si512(v1, v3);
                    const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                    r0 = avx512_gfni_zmm_xor3(r0, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                    r1 = avx512_gfni_zmm_xor3(r1, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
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
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_maskz_loadu_epi8(mk, sp);
                const __m512i v2 = _mm512_maskz_loadu_epi8(mk, sp + q);
                const __m512i v1 = _mm512_maskz_loadu_epi8(mk, sp + q2);
                const __m512i v3 = _mm512_maskz_loadu_epi8(mk, sp + q3);
                {
                    const __m512i m = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                    p0 = avx512_gfni_zmm_xor3(p0, m, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                    p1 = avx512_gfni_zmm_xor3(p1, m, gfmul512(_mm512_xor_si512(v0, v1), bcast_mat512(static_cast<uint8_t>(tw.k[2]))));
                }
                {
                    const __m512i m = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                    q0 = avx512_gfni_zmm_xor3(q0, m, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                    q1 = avx512_gfni_zmm_xor3(q1, m, gfmul512(_mm512_xor_si512(v2, v3), bcast_mat512(static_cast<uint8_t>(tw.k[5]))));
                }
                {
                    const __m512i u0 = _mm512_xor_si512(v0, v2);
                    const __m512i u1 = _mm512_xor_si512(v1, v3);
                    const __m512i m = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                    r0 = avx512_gfni_zmm_xor3(r0, m, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                    r1 = avx512_gfni_zmm_xor3(r1, m, gfmul512(_mm512_xor_si512(u0, u1), bcast_mat512(static_cast<uint8_t>(tw.k[8]))));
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
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
        for (uint32_t i = 0u; i < n; ++i) {
            tw_buf[i] = avx512_gfni_make_tw32(coeffs[base + i]);
        }

        for (size_t off = 0u; off < q; off += 64u) {
            const __mmask64 mk = (q - off >= 64u) ? ~uint64_t{0u} : avx512_gfni_tail_mask(q - off);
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
                const __m512i mp = gfmul512(v0, bcast_mat512(static_cast<uint8_t>(tw.k[0])));
                const __m512i p0 = _mm512_xor_si512(mp, gfmul512(v1, bcast_mat512(static_cast<uint8_t>(tw.k[1]))));
                const __m512i p1 = _mm512_xor_si512(mp, gfmul512(v01, bcast_mat512(static_cast<uint8_t>(tw.k[2]))));

                const __m512i mq = gfmul512(v2, bcast_mat512(static_cast<uint8_t>(tw.k[3])));
                const __m512i q0 = _mm512_xor_si512(mq, gfmul512(v3, bcast_mat512(static_cast<uint8_t>(tw.k[4]))));
                const __m512i q1 = _mm512_xor_si512(mq, gfmul512(v23, bcast_mat512(static_cast<uint8_t>(tw.k[5]))));

                const __m512i mr = gfmul512(u0, bcast_mat512(static_cast<uint8_t>(tw.k[6])));
                const __m512i r0 = _mm512_xor_si512(mr, gfmul512(u1, bcast_mat512(static_cast<uint8_t>(tw.k[7]))));
                const __m512i r1 = _mm512_xor_si512(mr, gfmul512(u01, bcast_mat512(static_cast<uint8_t>(tw.k[8]))));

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




void stream_v3_fused_lazy_crt_4x1_avx512_gfni(uint8_t* out_rhs,
                                              uint8_t* s0, const uint8_t* x0, uint8_t c0,
                                              uint8_t* s1, const uint8_t* x1, uint8_t c1,
                                              uint8_t* s2, const uint8_t* x2, uint8_t c2,
                                              uint8_t* s3, const uint8_t* x3, uint8_t c3,
                                              size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const __m512i mc0 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[c0]));
    const __m512i mc1 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[c1]));
    const __m512i mc2 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[c2]));
    const __m512i mc3 = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[c3]));
    size_t off = 0u;
    for (; off + 256u <= coded_bytes; off += 256u) {
        __m512i r0 = _mm512_loadu_si512(out_rhs + off);
        __m512i r1 = _mm512_loadu_si512(out_rhs + off + 64u);
        __m512i r2 = _mm512_loadu_si512(out_rhs + off + 128u);
        __m512i r3 = _mm512_loadu_si512(out_rhs + off + 192u);

        {
            const __m512i v0 = _mm512_xor_si512(_mm512_loadu_si512(s0 + off),        _mm512_loadu_si512(x0 + off));
            const __m512i v1 = _mm512_xor_si512(_mm512_loadu_si512(s0 + off + 64u),  _mm512_loadu_si512(x0 + off + 64u));
            const __m512i v2 = _mm512_xor_si512(_mm512_loadu_si512(s0 + off + 128u), _mm512_loadu_si512(x0 + off + 128u));
            const __m512i v3 = _mm512_xor_si512(_mm512_loadu_si512(s0 + off + 192u), _mm512_loadu_si512(x0 + off + 192u));
            _mm512_storeu_si512(s0 + off, v0);        _mm512_storeu_si512(s0 + off + 64u, v1);
            _mm512_storeu_si512(s0 + off + 128u, v2); _mm512_storeu_si512(s0 + off + 192u, v3);
            const __m512i u0 = _mm512_xor_si512(_mm512_loadu_si512(s1 + off),        _mm512_loadu_si512(x1 + off));
            const __m512i u1 = _mm512_xor_si512(_mm512_loadu_si512(s1 + off + 64u),  _mm512_loadu_si512(x1 + off + 64u));
            const __m512i u2 = _mm512_xor_si512(_mm512_loadu_si512(s1 + off + 128u), _mm512_loadu_si512(x1 + off + 128u));
            const __m512i u3 = _mm512_xor_si512(_mm512_loadu_si512(s1 + off + 192u), _mm512_loadu_si512(x1 + off + 192u));
            _mm512_storeu_si512(s1 + off, u0);        _mm512_storeu_si512(s1 + off + 64u, u1);
            _mm512_storeu_si512(s1 + off + 128u, u2); _mm512_storeu_si512(s1 + off + 192u, u3);
            r0 = avx512_gfni_zmm_xor3(r0, gfmul512(v0, mc0), gfmul512(u0, mc1));
            r1 = avx512_gfni_zmm_xor3(r1, gfmul512(v1, mc0), gfmul512(u1, mc1));
            r2 = avx512_gfni_zmm_xor3(r2, gfmul512(v2, mc0), gfmul512(u2, mc1));
            r3 = avx512_gfni_zmm_xor3(r3, gfmul512(v3, mc0), gfmul512(u3, mc1));
        }
        {
            const __m512i v0 = _mm512_xor_si512(_mm512_loadu_si512(s2 + off),        _mm512_loadu_si512(x2 + off));
            const __m512i v1 = _mm512_xor_si512(_mm512_loadu_si512(s2 + off + 64u),  _mm512_loadu_si512(x2 + off + 64u));
            const __m512i v2 = _mm512_xor_si512(_mm512_loadu_si512(s2 + off + 128u), _mm512_loadu_si512(x2 + off + 128u));
            const __m512i v3 = _mm512_xor_si512(_mm512_loadu_si512(s2 + off + 192u), _mm512_loadu_si512(x2 + off + 192u));
            _mm512_storeu_si512(s2 + off, v0);        _mm512_storeu_si512(s2 + off + 64u, v1);
            _mm512_storeu_si512(s2 + off + 128u, v2); _mm512_storeu_si512(s2 + off + 192u, v3);
            const __m512i u0 = _mm512_xor_si512(_mm512_loadu_si512(s3 + off),        _mm512_loadu_si512(x3 + off));
            const __m512i u1 = _mm512_xor_si512(_mm512_loadu_si512(s3 + off + 64u),  _mm512_loadu_si512(x3 + off + 64u));
            const __m512i u2 = _mm512_xor_si512(_mm512_loadu_si512(s3 + off + 128u), _mm512_loadu_si512(x3 + off + 128u));
            const __m512i u3 = _mm512_xor_si512(_mm512_loadu_si512(s3 + off + 192u), _mm512_loadu_si512(x3 + off + 192u));
            _mm512_storeu_si512(s3 + off, u0);        _mm512_storeu_si512(s3 + off + 64u, u1);
            _mm512_storeu_si512(s3 + off + 128u, u2); _mm512_storeu_si512(s3 + off + 192u, u3);
            r0 = avx512_gfni_zmm_xor3(r0, gfmul512(v0, mc2), gfmul512(u0, mc3));
            r1 = avx512_gfni_zmm_xor3(r1, gfmul512(v1, mc2), gfmul512(u1, mc3));
            r2 = avx512_gfni_zmm_xor3(r2, gfmul512(v2, mc2), gfmul512(u2, mc3));
            r3 = avx512_gfni_zmm_xor3(r3, gfmul512(v3, mc2), gfmul512(u3, mc3));
        }

        _mm512_storeu_si512(out_rhs + off, r0);        _mm512_storeu_si512(out_rhs + off + 64u, r1);
        _mm512_storeu_si512(out_rhs + off + 128u, r2); _mm512_storeu_si512(out_rhs + off + 192u, r3);
    }
    for (; off < coded_bytes; off += 64u) {
        const size_t rem = coded_bytes - off;
        const __mmask64 mk = (rem >= 64u) ? ~uint64_t{0u} : ((UINT64_C(1) << rem) - 1u);
        const __m512i v0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, s0 + off), _mm512_maskz_loadu_epi8(mk, x0 + off));
        const __m512i v1 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, s1 + off), _mm512_maskz_loadu_epi8(mk, x1 + off));
        const __m512i v2 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, s2 + off), _mm512_maskz_loadu_epi8(mk, x2 + off));
        const __m512i v3 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, s3 + off), _mm512_maskz_loadu_epi8(mk, x3 + off));
        _mm512_mask_storeu_epi8(s0 + off, mk, v0);
        _mm512_mask_storeu_epi8(s1 + off, mk, v1);
        _mm512_mask_storeu_epi8(s2 + off, mk, v2);
        _mm512_mask_storeu_epi8(s3 + off, mk, v3);
        __m512i r0 = avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, out_rhs + off), gfmul512(v0, mc0), gfmul512(v1, mc1));
        r0 = avx512_gfni_zmm_xor3(r0, gfmul512(v2, mc2), gfmul512(v3, mc3));
        _mm512_mask_storeu_epi8(out_rhs + off, mk, r0);
    }
}



void stream_v3_sfence_avx512_gfni() noexcept {
    _mm_sfence();
}

void stream_v3_fused_lazy_crt_2x3_ovw_avx512_gfni(uint8_t* out_rhs,
                                                  uint8_t* slot_a, const uint8_t* xa0, const uint8_t* xa1, const uint8_t* xa2, uint8_t cf_a,
                                                  uint8_t* slot_b, const uint8_t* xb0, const uint8_t* xb1, const uint8_t* xb2, uint8_t cf_b,
                                                  size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const __m512i mca = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[cf_a]));
    const __m512i mcb = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[cf_b]));
    const bool al_a = ((reinterpret_cast<uintptr_t>(slot_a) & 63u) == 0u);
    const bool al_b = ((reinterpret_cast<uintptr_t>(slot_b) & 63u) == 0u);
    size_t off = 0u;
    for (; off + 256u <= coded_bytes; off += 256u) {
        const __m512i a0 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xa0 + off),        _mm512_loadu_si512(xa1 + off),        _mm512_loadu_si512(xa2 + off));
        const __m512i a1 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xa0 + off + 64u),  _mm512_loadu_si512(xa1 + off + 64u),  _mm512_loadu_si512(xa2 + off + 64u));
        const __m512i a2 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xa0 + off + 128u), _mm512_loadu_si512(xa1 + off + 128u), _mm512_loadu_si512(xa2 + off + 128u));
        const __m512i a3 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xa0 + off + 192u), _mm512_loadu_si512(xa1 + off + 192u), _mm512_loadu_si512(xa2 + off + 192u));
        if (al_a) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_a + off), a0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_a + off + 64u), a1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_a + off + 128u), a2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_a + off + 192u), a3);
        } else {
            _mm512_storeu_si512(slot_a + off, a0);        _mm512_storeu_si512(slot_a + off + 64u, a1);
            _mm512_storeu_si512(slot_a + off + 128u, a2); _mm512_storeu_si512(slot_a + off + 192u, a3);
        }

        const __m512i b0 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xb0 + off),        _mm512_loadu_si512(xb1 + off),        _mm512_loadu_si512(xb2 + off));
        const __m512i b1 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xb0 + off + 64u),  _mm512_loadu_si512(xb1 + off + 64u),  _mm512_loadu_si512(xb2 + off + 64u));
        const __m512i b2 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xb0 + off + 128u), _mm512_loadu_si512(xb1 + off + 128u), _mm512_loadu_si512(xb2 + off + 128u));
        const __m512i b3 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(xb0 + off + 192u), _mm512_loadu_si512(xb1 + off + 192u), _mm512_loadu_si512(xb2 + off + 192u));
        if (al_b) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_b + off), b0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_b + off + 64u), b1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_b + off + 128u), b2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_b + off + 192u), b3);
        } else {
            _mm512_storeu_si512(slot_b + off, b0);        _mm512_storeu_si512(slot_b + off + 64u, b1);
            _mm512_storeu_si512(slot_b + off + 128u, b2); _mm512_storeu_si512(slot_b + off + 192u, b3);
        }

        _mm512_storeu_si512(out_rhs + off,        avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off),        gfmul512(a0, mca), gfmul512(b0, mcb)));
        _mm512_storeu_si512(out_rhs + off + 64u,  avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 64u),  gfmul512(a1, mca), gfmul512(b1, mcb)));
        _mm512_storeu_si512(out_rhs + off + 128u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 128u), gfmul512(a2, mca), gfmul512(b2, mcb)));
        _mm512_storeu_si512(out_rhs + off + 192u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 192u), gfmul512(a3, mca), gfmul512(b3, mcb)));
    }
    for (; off < coded_bytes; off += 64u) {
        const size_t rem = coded_bytes - off;
        const __mmask64 mk = (rem >= 64u) ? ~uint64_t{0u} : ((UINT64_C(1) << rem) - 1u);
        const __m512i a0 = avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, xa0 + off), _mm512_maskz_loadu_epi8(mk, xa1 + off), _mm512_maskz_loadu_epi8(mk, xa2 + off));
        const __m512i b0 = avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, xb0 + off), _mm512_maskz_loadu_epi8(mk, xb1 + off), _mm512_maskz_loadu_epi8(mk, xb2 + off));
        if (rem >= 64u && al_a) _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_a + off), a0);
        else _mm512_mask_storeu_epi8(slot_a + off, mk, a0);
        if (rem >= 64u && al_b) _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_b + off), b0);
        else _mm512_mask_storeu_epi8(slot_b + off, mk, b0);
        _mm512_mask_storeu_epi8(out_rhs + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, out_rhs + off), gfmul512(a0, mca), gfmul512(b0, mcb)));
    }
}

void stream_v3_fused_lazy_crt_2x2_avx512_gfni(uint8_t* out_rhs,
                                              uint8_t* slot_a, const uint8_t* xa0, const uint8_t* xa1, uint8_t cf_a,
                                              uint8_t* slot_b, const uint8_t* xb0, const uint8_t* xb1, uint8_t cf_b,
                                              size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const __m512i mca = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[cf_a]));
    const __m512i mcb = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[cf_b]));
    size_t off = 0u;
    for (; off + 256u <= coded_bytes; off += 256u) {
        const __m512i a0 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_a + off),        _mm512_loadu_si512(xa0 + off),        _mm512_loadu_si512(xa1 + off));
        const __m512i a1 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_a + off + 64u),  _mm512_loadu_si512(xa0 + off + 64u),  _mm512_loadu_si512(xa1 + off + 64u));
        const __m512i a2 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_a + off + 128u), _mm512_loadu_si512(xa0 + off + 128u), _mm512_loadu_si512(xa1 + off + 128u));
        const __m512i a3 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_a + off + 192u), _mm512_loadu_si512(xa0 + off + 192u), _mm512_loadu_si512(xa1 + off + 192u));
        _mm512_storeu_si512(slot_a + off, a0);        _mm512_storeu_si512(slot_a + off + 64u, a1);
        _mm512_storeu_si512(slot_a + off + 128u, a2); _mm512_storeu_si512(slot_a + off + 192u, a3);

        const __m512i b0 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_b + off),        _mm512_loadu_si512(xb0 + off),        _mm512_loadu_si512(xb1 + off));
        const __m512i b1 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_b + off + 64u),  _mm512_loadu_si512(xb0 + off + 64u),  _mm512_loadu_si512(xb1 + off + 64u));
        const __m512i b2 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_b + off + 128u), _mm512_loadu_si512(xb0 + off + 128u), _mm512_loadu_si512(xb1 + off + 128u));
        const __m512i b3 = avx512_gfni_zmm_xor3(_mm512_loadu_si512(slot_b + off + 192u), _mm512_loadu_si512(xb0 + off + 192u), _mm512_loadu_si512(xb1 + off + 192u));
        _mm512_storeu_si512(slot_b + off, b0);        _mm512_storeu_si512(slot_b + off + 64u, b1);
        _mm512_storeu_si512(slot_b + off + 128u, b2); _mm512_storeu_si512(slot_b + off + 192u, b3);

        _mm512_storeu_si512(out_rhs + off,        avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off),        gfmul512(a0, mca), gfmul512(b0, mcb)));
        _mm512_storeu_si512(out_rhs + off + 64u,  avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 64u),  gfmul512(a1, mca), gfmul512(b1, mcb)));
        _mm512_storeu_si512(out_rhs + off + 128u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 128u), gfmul512(a2, mca), gfmul512(b2, mcb)));
        _mm512_storeu_si512(out_rhs + off + 192u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 192u), gfmul512(a3, mca), gfmul512(b3, mcb)));
    }
    for (; off < coded_bytes; off += 64u) {
        const size_t rem = coded_bytes - off;
        const __mmask64 mk = (rem >= 64u) ? ~uint64_t{0u} : ((UINT64_C(1) << rem) - 1u);
        const __m512i a0 = avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, slot_a + off), _mm512_maskz_loadu_epi8(mk, xa0 + off), _mm512_maskz_loadu_epi8(mk, xa1 + off));
        const __m512i b0 = avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, slot_b + off), _mm512_maskz_loadu_epi8(mk, xb0 + off), _mm512_maskz_loadu_epi8(mk, xb1 + off));
        _mm512_mask_storeu_epi8(slot_a + off, mk, a0);
        _mm512_mask_storeu_epi8(slot_b + off, mk, b0);
        _mm512_mask_storeu_epi8(out_rhs + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, out_rhs + off), gfmul512(a0, mca), gfmul512(b0, mcb)));
    }
}

void stream_v3_fused_lazy_crt_2x1_avx512_gfni(uint8_t* out_rhs,
                                              uint8_t* slot_a, const uint8_t* x_a, uint8_t cf_a,
                                              uint8_t* slot_b, const uint8_t* x_b, uint8_t cf_b,
                                              size_t coded_bytes) noexcept {
    if (coded_bytes == 0u) return;
    const __m512i mca = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[cf_a]));
    const __m512i mcb = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[cf_b]));
    size_t off = 0u;
    for (; off + 256u <= coded_bytes; off += 256u) {
        const __m512i a0 = _mm512_xor_si512(_mm512_loadu_si512(slot_a + off),        _mm512_loadu_si512(x_a + off));
        const __m512i a1 = _mm512_xor_si512(_mm512_loadu_si512(slot_a + off + 64u),  _mm512_loadu_si512(x_a + off + 64u));
        const __m512i a2 = _mm512_xor_si512(_mm512_loadu_si512(slot_a + off + 128u), _mm512_loadu_si512(x_a + off + 128u));
        const __m512i a3 = _mm512_xor_si512(_mm512_loadu_si512(slot_a + off + 192u), _mm512_loadu_si512(x_a + off + 192u));
        _mm512_storeu_si512(slot_a + off, a0);        _mm512_storeu_si512(slot_a + off + 64u, a1);
        _mm512_storeu_si512(slot_a + off + 128u, a2); _mm512_storeu_si512(slot_a + off + 192u, a3);

        const __m512i b0 = _mm512_xor_si512(_mm512_loadu_si512(slot_b + off),        _mm512_loadu_si512(x_b + off));
        const __m512i b1 = _mm512_xor_si512(_mm512_loadu_si512(slot_b + off + 64u),  _mm512_loadu_si512(x_b + off + 64u));
        const __m512i b2 = _mm512_xor_si512(_mm512_loadu_si512(slot_b + off + 128u), _mm512_loadu_si512(x_b + off + 128u));
        const __m512i b3 = _mm512_xor_si512(_mm512_loadu_si512(slot_b + off + 192u), _mm512_loadu_si512(x_b + off + 192u));
        _mm512_storeu_si512(slot_b + off, b0);        _mm512_storeu_si512(slot_b + off + 64u, b1);
        _mm512_storeu_si512(slot_b + off + 128u, b2); _mm512_storeu_si512(slot_b + off + 192u, b3);

        _mm512_storeu_si512(out_rhs + off,        avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off),        gfmul512(a0, mca), gfmul512(b0, mcb)));
        _mm512_storeu_si512(out_rhs + off + 64u,  avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 64u),  gfmul512(a1, mca), gfmul512(b1, mcb)));
        _mm512_storeu_si512(out_rhs + off + 128u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 128u), gfmul512(a2, mca), gfmul512(b2, mcb)));
        _mm512_storeu_si512(out_rhs + off + 192u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(out_rhs + off + 192u), gfmul512(a3, mca), gfmul512(b3, mcb)));
    }
    for (; off < coded_bytes; off += 64u) {
        const size_t rem = coded_bytes - off;
        const __mmask64 mk = (rem >= 64u) ? ~uint64_t{0u} : ((UINT64_C(1) << rem) - 1u);
        const __m512i a0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, slot_a + off), _mm512_maskz_loadu_epi8(mk, x_a + off));
        const __m512i b0 = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, slot_b + off), _mm512_maskz_loadu_epi8(mk, x_b + off));
        _mm512_mask_storeu_epi8(slot_a + off, mk, a0);
        _mm512_mask_storeu_epi8(slot_b + off, mk, b0);
        _mm512_mask_storeu_epi8(out_rhs + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, out_rhs + off), gfmul512(a0, mca), gfmul512(b0, mcb)));
    }
}

void stream_v3_fused_lazy_crt_avx512_gfni(uint8_t* out_rhs,
                                          uint8_t* slot_buf,
                                          const uint8_t* const* srcs,
                                          uint32_t cnt,
                                          uint8_t coeff,
                                          size_t coded_bytes,
                                          bool overwrite_slot) noexcept {
    if (coded_bytes == 0u) return;
    const __m512i mc = _mm512_set1_epi64(static_cast<int64_t>(kGf8Gfni.mul_mat[coeff]));
    size_t off = 0u;
    for (; off + 256u <= coded_bytes; off += 256u) {
        __m512i v0, v1, v2, v3;
        uint32_t k = 0u;
        if (overwrite_slot) {
            if (cnt > 0u) {
                const uint8_t* const s0 = srcs[0];
                v0 = _mm512_loadu_si512(s0 + off);
                v1 = _mm512_loadu_si512(s0 + off + 64u);
                v2 = _mm512_loadu_si512(s0 + off + 128u);
                v3 = _mm512_loadu_si512(s0 + off + 192u);
                k = 1u;
            } else {
                v0 = _mm512_setzero_si512(); v1 = v0; v2 = v0; v3 = v0;
            }
        } else {
            v0 = _mm512_loadu_si512(slot_buf + off);
            v1 = _mm512_loadu_si512(slot_buf + off + 64u);
            v2 = _mm512_loadu_si512(slot_buf + off + 128u);
            v3 = _mm512_loadu_si512(slot_buf + off + 192u);
        }
        for (; k + 2u <= cnt; k += 2u) {
            const uint8_t* const sa = srcs[k];
            const uint8_t* const sb = srcs[k + 1u];
            v0 = avx512_gfni_zmm_xor3(v0, _mm512_loadu_si512(sa + off),        _mm512_loadu_si512(sb + off));
            v1 = avx512_gfni_zmm_xor3(v1, _mm512_loadu_si512(sa + off + 64u),  _mm512_loadu_si512(sb + off + 64u));
            v2 = avx512_gfni_zmm_xor3(v2, _mm512_loadu_si512(sa + off + 128u), _mm512_loadu_si512(sb + off + 128u));
            v3 = avx512_gfni_zmm_xor3(v3, _mm512_loadu_si512(sa + off + 192u), _mm512_loadu_si512(sb + off + 192u));
        }
        if (k < cnt) {
            const uint8_t* const sa = srcs[k];
            v0 = _mm512_xor_si512(v0, _mm512_loadu_si512(sa + off));
            v1 = _mm512_xor_si512(v1, _mm512_loadu_si512(sa + off + 64u));
            v2 = _mm512_xor_si512(v2, _mm512_loadu_si512(sa + off + 128u));
            v3 = _mm512_xor_si512(v3, _mm512_loadu_si512(sa + off + 192u));
        }
        if (overwrite_slot && ((reinterpret_cast<uintptr_t>(slot_buf + off) & 63u) == 0u)) {
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_buf + off),        v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_buf + off + 64u),  v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_buf + off + 128u), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_buf + off + 192u), v3);
        } else {
            _mm512_storeu_si512(slot_buf + off,        v0);
            _mm512_storeu_si512(slot_buf + off + 64u,  v1);
            _mm512_storeu_si512(slot_buf + off + 128u, v2);
            _mm512_storeu_si512(slot_buf + off + 192u, v3);
        }
        _mm512_storeu_si512(out_rhs + off,        _mm512_xor_si512(_mm512_loadu_si512(out_rhs + off),        gfmul512(v0, mc)));
        _mm512_storeu_si512(out_rhs + off + 64u,  _mm512_xor_si512(_mm512_loadu_si512(out_rhs + off + 64u),  gfmul512(v1, mc)));
        _mm512_storeu_si512(out_rhs + off + 128u, _mm512_xor_si512(_mm512_loadu_si512(out_rhs + off + 128u), gfmul512(v2, mc)));
        _mm512_storeu_si512(out_rhs + off + 192u, _mm512_xor_si512(_mm512_loadu_si512(out_rhs + off + 192u), gfmul512(v3, mc)));
    }
    for (; off < coded_bytes; off += 64u) {
        const size_t rem = coded_bytes - off;
        const __mmask64 mk = (rem >= 64u) ? ~uint64_t{0u} : ((UINT64_C(1) << rem) - 1u);
        __m512i v0;
        uint32_t k = 0u;
        if (overwrite_slot) {
            if (cnt > 0u) { v0 = _mm512_maskz_loadu_epi8(mk, srcs[0] + off); k = 1u; }
            else v0 = _mm512_setzero_si512();
        } else {
            v0 = _mm512_maskz_loadu_epi8(mk, slot_buf + off);
        }
        for (; k < cnt; ++k) {
            v0 = _mm512_xor_si512(v0, _mm512_maskz_loadu_epi8(mk, srcs[k] + off));
        }
        if (overwrite_slot && rem >= 64u && ((reinterpret_cast<uintptr_t>(slot_buf + off) & 63u) == 0u)) _mm512_stream_si512(reinterpret_cast<__m512i*>(slot_buf + off), v0);
        else _mm512_mask_storeu_epi8(slot_buf + off, mk, v0);
        _mm512_mask_storeu_epi8(out_rhs + off, mk, _mm512_xor_si512(_mm512_maskz_loadu_epi8(mk, out_rhs + off), gfmul512(v0, mc)));
    }
}

}  // namespace serval::v2::stream

#endif
