// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX2 + GFNI (VEX-only, zero EVEX/AVX-512) compute kernels for cheetah-rateless.
// Compiled with: -mavx2 -mgfni -mvpclmulqdq
// Zero heap allocations, zero exceptions, zero RTTI, zero weak COMDAT exports,
// and ZERO YMM stack spills in inner Fused Radix-8 / Radix-4 / Radix-2 / Matmul loops.

#if !defined(__AVX2__) || !(defined(__GFNI__) || defined(CHEETAH_ENABLE_GFNI))
# error "src/internal/kernels/kernels_avx2_gfni.cpp must be compiled with -mavx2 -mgfni"
#endif

#if defined(__AVX512F__) || defined(__AVX512VL__)
# error "src/internal/kernels/kernels_avx2_gfni.cpp must NOT be compiled with EVEX/AVX-512"
#endif

#include "kernels/kernels.hpp"
#include "cheetah_compiler.hpp"
#include "cheetah_rateless/tower.hpp"

#if defined(_MSC_VER)
# include <intrin.h>
#endif
#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__clang__)
# define GFNI_NOVEC_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
# define GFNI_NOVEC_LOOP
#endif

// Force-inline hot helpers in optimized builds (0 ABI spills) while keeping -O0 stack frames tiny.
#if defined(__OPTIMIZE__)
# define GFNI_HOT_INLINE CHEETAH_FORCE_INLINE
#else
# define GFNI_HOT_INLINE inline
#endif

namespace serval {

namespace {

constexpr uint32_t kMaxFftDim = 24u;
constexpr Gf8Tables kLocGf8Tables = kGf8Tables;
constexpr Omega8Tables kLocOmega8Tables = kOmega8Tables;
constexpr TowerLchTables kLocTowerLchTables = kTowerLchTables;

struct AlphaMulTbl {
    uint8_t v[256]{};
};

constexpr AlphaMulTbl make_alpha_mul_tbl() noexcept {
    AlphaMulTbl t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.v[x] = gf8_mul(kTowerAlpha, static_cast<uint8_t>(x));
    }
    return t;
}

constexpr AlphaMulTbl kLocAlphaMul = make_alpha_mul_tbl();

struct Gf8MulMatTbl {
    uint64_t m[256]{};
};

constexpr Gf8MulMatTbl make_gf8_mul_mat_tbl() noexcept {
    Gf8MulMatTbl t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        t.m[c] = gf8_affine_matrix(static_cast<uint8_t>(c));
    }
    return t;
}

constexpr Gf8MulMatTbl kLocGf8MulMat = make_gf8_mul_mat_tbl();

struct IsoByteTbl {
    uint8_t b[256]{};
};

constexpr IsoByteTbl make_iso_byte_tbl() noexcept {
    IsoByteTbl t{};
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.b[x] = gf8_affine_eval_scalar(static_cast<uint8_t>(x), kPascalIso11B11D);
    }
    return t;
}

constexpr IsoByteTbl kLocIsoByte = make_iso_byte_tbl();

constexpr uint16_t loc_iso16(uint16_t w) noexcept {
    return static_cast<uint16_t>(kLocIsoByte.b[w & 0xFFu]) |
           static_cast<uint16_t>(static_cast<uint16_t>(kLocIsoByte.b[w >> 8u]) << 8u);
}

// ============================================================================
// Private Internal-Linkage Scalar Helpers (ZERO Weak COMDAT Exports even at -O0)
// ============================================================================

CHEETAH_FORCE_INLINE uint32_t loc_ctz(uint32_t x) noexcept {
    if (x == 0u) return 32u;
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0u;
    _BitScanForward(&idx, static_cast<unsigned long>(x));
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

CHEETAH_FORCE_INLINE uint8_t loc_gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    const uint32_t s =
        static_cast<uint32_t>(kLocGf8Tables.log_table[a]) + static_cast<uint32_t>(kLocGf8Tables.log_table[b]);
    return kLocGf8Tables.exp_table[s];
}

CHEETAH_FORCE_INLINE uint8_t loc_gf8_square(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    return kLocGf8Tables.exp_table[static_cast<uint32_t>(kLocGf8Tables.log_table[a]) << 1u];
}

CHEETAH_NOINLINE_NOVEC uint8_t loc_gf8_affine_eval(uint8_t x, uint64_t mat) noexcept {
    uint8_t out = 0u;
    for (int out_bit = 0; out_bit < 8; ++out_bit) {
        const uint8_t row = static_cast<uint8_t>((mat >> (8 * (7 - out_bit))) & 0xFFu);
        uint8_t v = static_cast<uint8_t>(row & x);
        v = static_cast<uint8_t>(v ^ (v >> 4u));
        v = static_cast<uint8_t>(v ^ (v >> 2u));
        const uint8_t p = static_cast<uint8_t>((v ^ (v >> 1u)) & 1u);
        out = static_cast<uint8_t>(out | static_cast<uint8_t>(p << out_bit));
    }
    return out;
}

CHEETAH_FORCE_INLINE uint16_t loc_gf16_pack(uint8_t a0, uint8_t a1) noexcept {
    return static_cast<uint16_t>(a0) | static_cast<uint16_t>(static_cast<uint16_t>(a1) << 8u);
}
CHEETAH_FORCE_INLINE uint8_t loc_gf16_lo(uint16_t a) noexcept { return static_cast<uint8_t>(a & 0xFFu); }
CHEETAH_FORCE_INLINE uint8_t loc_gf16_hi(uint16_t a) noexcept { return static_cast<uint8_t>(a >> 8u); }

CHEETAH_FORCE_INLINE uint16_t loc_gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = loc_gf16_lo(a);
    const uint8_t a1 = loc_gf16_hi(a);
    const uint8_t b0 = loc_gf16_lo(b);
    const uint8_t b1 = loc_gf16_hi(b);
    const uint8_t p0 = loc_gf8_mul(a0, b0);
    const uint8_t p1 = loc_gf8_mul(kTowerAlpha, loc_gf8_mul(a1, b1));
    const uint8_t p2 = loc_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return loc_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

CHEETAH_FORCE_INLINE uint16_t loc_gf16_square(uint16_t a) noexcept {
    const uint8_t a0_sq = loc_gf8_square(loc_gf16_lo(a));
    const uint8_t a1_sq = loc_gf8_square(loc_gf16_hi(a));
    return loc_gf16_pack(static_cast<uint8_t>(a0_sq ^ loc_gf8_mul(kTowerAlpha, a1_sq)), a1_sq);
}

// TU-private trivial POD twiddle structs (zero default member initializers -> zero weak COMDAT ctors at -O0).
struct LocTw16 {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    Twiddle16Kind kind;
};

struct alignas(16) LocLinTw32 {
    uint8_t k[16];
};

CHEETAH_FORCE_INLINE LocTw16 loc_make_tw16(uint16_t w) noexcept {
    const uint8_t w0 = loc_gf16_lo(w);
    const uint8_t w1 = loc_gf16_hi(w);
    const uint8_t k0 = w0;
    const uint8_t k1 = loc_gf8_mul(kTowerAlpha, w1);
    const uint8_t k2 = static_cast<uint8_t>(w0 ^ w1);
    Twiddle16Kind kind = Twiddle16Kind::General;
    if (w1 == 0u) {
        kind = (w0 == 0u) ? Twiddle16Kind::Zero
                          : ((w0 == 1u) ? Twiddle16Kind::One : Twiddle16Kind::Subfield);
    }
    return LocTw16{k0, k1, k2, kind};
}

CHEETAH_FORCE_INLINE uint16_t loc_gf16_mul_tw(uint16_t a, const LocTw16& tw) noexcept {
    const uint8_t a0 = loc_gf16_lo(a);
    const uint8_t a1 = loc_gf16_hi(a);
    const uint8_t p0 = loc_gf8_mul(a0, tw.k0);
    const uint8_t p1 = loc_gf8_mul(a1, tw.k1);
    const uint8_t p2 = loc_gf8_mul(static_cast<uint8_t>(a0 ^ a1), tw.k2);
    return loc_gf16_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
}

CHEETAH_FORCE_INLINE uint32_t loc_gf32_pack(uint16_t a0, uint16_t a1) noexcept {
    return static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u);
}

CHEETAH_FORCE_INLINE uint32_t loc_gf32_pack4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) noexcept {
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8u) |
           (static_cast<uint32_t>(b2) << 16u) | (static_cast<uint32_t>(b3) << 24u);
}

CHEETAH_FORCE_INLINE uint16_t loc_gf32_lo16(uint32_t a) noexcept { return static_cast<uint16_t>(a & 0xFFFFu); }
CHEETAH_FORCE_INLINE uint16_t loc_gf32_hi16(uint32_t a) noexcept { return static_cast<uint16_t>(a >> 16u); }
CHEETAH_FORCE_INLINE uint8_t loc_gf32_byte(uint32_t a, uint32_t q) noexcept {
    return static_cast<uint8_t>((a >> (q * 8u)) & 0xFFu);
}

CHEETAH_FORCE_INLINE uint32_t loc_gf32_mul(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = loc_gf32_lo16(a);
    const uint16_t a1 = loc_gf32_hi16(a);
    const uint16_t b0 = loc_gf32_lo16(b);
    const uint16_t b1 = loc_gf32_hi16(b);
    const uint16_t p0 = loc_gf16_mul(a0, b0);
    const uint16_t p1 = loc_gf16_mul(kTower32Beta, loc_gf16_mul(a1, b1));
    const uint16_t p2 = loc_gf16_mul(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    return loc_gf32_pack(static_cast<uint16_t>(p0 ^ p1), static_cast<uint16_t>(p0 ^ p2));
}

CHEETAH_FORCE_INLINE uint32_t loc_gf32_square(uint32_t a) noexcept {
    const uint16_t a0_sq = loc_gf16_square(loc_gf32_lo16(a));
    const uint16_t a1_sq = loc_gf16_square(loc_gf32_hi16(a));
    return loc_gf32_pack(static_cast<uint16_t>(a0_sq ^ loc_gf16_mul(kTower32Beta, a1_sq)), a1_sq);
}

CHEETAH_FORCE_INLINE LocLinTw32 loc_make_lin_tw32(uint32_t w) noexcept {
    const uint16_t w0 = loc_gf32_lo16(w);
    const uint16_t w1 = loc_gf32_hi16(w);
    const LocTw16 m0 = loc_make_tw16(w0);
    const LocTw16 m1 = loc_make_tw16(loc_gf16_mul(kTower32Beta, w1));
    const LocTw16 m2 = loc_make_tw16(static_cast<uint16_t>(w0 ^ w1));
    return LocLinTw32{{
        m0.k0, m0.k1, m0.k2,
        m1.k0, m1.k1, m1.k2,
        m2.k0, m2.k1, m2.k2,
        0u, 0u, 0u, 0u, 0u, 0u, 0u
    }};
}

CHEETAH_FORCE_INLINE uint16_t loc_omega16(uint16_t idx) noexcept {
    return loc_gf16_pack(kLocOmega8Tables.fwd[idx & 0xFFu], kLocOmega8Tables.fwd[idx >> 8u]);
}

CHEETAH_FORCE_INLINE uint32_t loc_omega32(uint32_t idx) noexcept {
    return loc_gf32_pack4(kLocOmega8Tables.fwd[idx & 0xFFu], kLocOmega8Tables.fwd[(idx >> 8u) & 0xFFu],
                          kLocOmega8Tables.fwd[(idx >> 16u) & 0xFFu], kLocOmega8Tables.fwd[idx >> 24u]);
}

CHEETAH_FORCE_INLINE uint8_t loc_eval_s_gf8(uint32_t j, uint8_t x) noexcept {
    if (j >= 8u) return 0u;
    uint8_t y = x;
    for (uint32_t r = 0u; r < j; ++r) y = static_cast<uint8_t>(loc_gf8_square(y) ^ y);
    return y;
}

CHEETAH_FORCE_INLINE uint16_t loc_eval_s_gf16(uint32_t j, uint16_t x) noexcept {
    if (j >= 16u) return 0u;
    if (j >= 8u) return static_cast<uint16_t>(loc_eval_s_gf8(j - 8u, loc_gf16_hi(x)));
    uint16_t y = x;
    for (uint32_t r = 0u; r < j; ++r) y = static_cast<uint16_t>(loc_gf16_square(y) ^ y);
    return y;
}

CHEETAH_NOINLINE_NOVEC uint32_t loc_eval_s_gf32(uint32_t j, uint32_t x) noexcept {
    if (j >= 32u) return 0u;
    if (j >= 16u) return static_cast<uint32_t>(loc_eval_s_gf16(j - 16u, loc_gf32_hi16(x)));
    uint32_t y = x;
    for (uint32_t r = 0u; r < j; ++r) y = loc_gf32_square(y) ^ y;
    return y;
}

CHEETAH_FORCE_INLINE uint32_t loc_lch_twiddle_idx(uint32_t st, uint32_t blk_idx) noexcept {
    if (st >= kMaxFftDim) return 0u;
    uint32_t acc = 0u;
    uint32_t bits = (blk_idx & (kMaxDomainSize - 1u)) >> (st + 1u);
    while (bits != 0u) {
        const uint32_t k = loc_ctz(bits);
        const uint32_t col = st + 1u + k;
        if (col < kMaxFftDim) acc ^= kLocTowerLchTables.s_basis[st][col];
        bits &= bits - 1u;
    }
    return acc;
}

CHEETAH_FORCE_INLINE uint8_t loc_lch_twiddle_gf8(uint32_t st, uint8_t sh, uint32_t blk) noexcept {
    if (st >= 8u) return 0u;
    return static_cast<uint8_t>(loc_eval_s_gf8(st, sh) ^
                                static_cast<uint8_t>(loc_lch_twiddle_idx(st, blk & 0xFFu)));
}

CHEETAH_FORCE_INLINE uint16_t loc_lch_twiddle_gf16(uint32_t st, uint16_t sh, uint32_t blk) noexcept {
    if (st >= 16u) return 0u;
    return static_cast<uint16_t>(loc_eval_s_gf16(st, sh) ^
                                 static_cast<uint16_t>(loc_lch_twiddle_idx(st, blk & 0xFFFFu)));
}

CHEETAH_FORCE_INLINE uint32_t loc_lch_twiddle_gf32(uint32_t st, uint32_t sh, uint32_t blk) noexcept {
    if (st >= kMaxTowerDim) return 0u;
    return loc_eval_s_gf32(st, sh) ^ loc_lch_twiddle_idx(st, blk);
}

CHEETAH_FORCE_INLINE uint32_t loc_lch_twiddle_diff(uint32_t st, uint32_t ctz_g) noexcept {
    if (st >= kMaxTowerDim || ctz_g >= kMaxTowerDim) return 0u;
    return kLocTowerLchTables.tw_diff[st][ctz_g];
}

CHEETAH_FORCE_INLINE Tier loc_stage_tier_for_shift(uint32_t st, uint32_t sh, uint32_t dim) noexcept {
    if (st >= kMaxTowerDim) return Tier::Tier32;
    uint32_t mask_or = loc_eval_s_gf32(st, sh);
    const uint32_t lim = (dim < kMaxTowerDim) ? dim : kMaxTowerDim;
    for (uint32_t k = st + 1u; k < lim; ++k) mask_or |= kLocTowerLchTables.s_basis[st][k];
    if ((mask_or >> 8u) == 0u) return Tier::Tier8;
    if ((mask_or >> 16u) == 0u) return Tier::Tier16;
    return Tier::Tier32;
}

CHEETAH_FORCE_INLINE uint8_t* loc_plane_row_ptr(const PlaneRows& pr, uint32_t q, uint32_t r) noexcept {
    if (q == 0u) return pr.rows[0][r];
    if (pr.rows[1] != nullptr) return pr.rows[q][r];
    return pr.rows[0][r] + static_cast<size_t>(q) * pr.plane_stride;
}

CHEETAH_FORCE_INLINE const uint8_t* loc_plane_row_ptr(const ConstPlaneRows& pr, uint32_t q, uint32_t r) noexcept {
    if (q == 0u) return pr.rows[0][r];
    if (pr.rows[1] != nullptr) return pr.rows[q][r];
    return pr.rows[0][r] + static_cast<size_t>(q) * pr.plane_stride;
}

CHEETAH_FORCE_INLINE PlaneSlab loc_slab_row_offset(const PlaneSlab& s, size_t row_idx) noexcept {
    const size_t delta = row_idx * s.row_stride;
    return PlaneSlab{
        {
            s.p[0] ? s.p[0] + delta : nullptr,
            s.p[1] ? s.p[1] + delta : nullptr,
            s.p[2] ? s.p[2] + delta : nullptr,
            s.p[3] ? s.p[3] + delta : nullptr,
        },
        s.row_stride,
    };
}

// ============================================================================
// Internal Helpers & Intrinsics Shorthands (100% Internal Linkage)
// ============================================================================

CHEETAH_FORCE_INLINE size_t min_sz(size_t a, size_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

CHEETAH_FORCE_INLINE __m256i vload(const uint8_t* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

CHEETAH_FORCE_INLINE void vstore(uint8_t* p, __m256i v) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

CHEETAH_FORCE_INLINE __m256i vxor(__m256i a, __m256i b) noexcept {
    return _mm256_xor_si256(a, b);
}

CHEETAH_FORCE_INLINE __m256i vbcast8(uint8_t c) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(kLocGf8MulMat.m[c]));
}

CHEETAH_FORCE_INLINE __m256i vgfmul(__m256i a, __m256i b) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(a, b, 0);
}

CHEETAH_FORCE_INLINE __m256i vgfaff(__m256i x, __m256i mat) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(x, mat, 0);
}

CHEETAH_FORCE_INLINE __m128i vload128(const uint8_t* p) noexcept {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

CHEETAH_FORCE_INLINE void vstore128(uint8_t* p, __m128i v) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
}

CHEETAH_FORCE_INLINE __m128i vxor128(__m128i a, __m128i b) noexcept {
    return _mm_xor_si128(a, b);
}

CHEETAH_FORCE_INLINE __m128i vbcast8_128(uint8_t c) noexcept {
    return _mm_set1_epi64x(static_cast<long long>(kLocGf8MulMat.m[c]));
}

CHEETAH_FORCE_INLINE __m128i vgfmul128(__m128i a, __m128i b) noexcept {
    return _mm_gf2p8affine_epi64_epi8(a, b, 0);
}

CHEETAH_FORCE_INLINE __m128i vgfaff128(__m128i x, __m128i mat) noexcept {
    return _mm_gf2p8affine_epi64_epi8(x, mat, 0);
}

CHEETAH_FORCE_INLINE __m256i ymm_from_xmm_pair(__m128i lo, __m128i hi) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Compute out = k3 * (a0 + u*a1) in GF(2^16) using pinned 3-byte memory pointer k3 = {k0, k1, k2}.
// Peak extra temps beyond outputs: 2 YMMs.
CHEETAH_FORCE_INLINE void gf16_mul_mem(__m256i a0,
                                       __m256i a1,
                                       const uint8_t* k3,
                                       __m256i& out0,
                                       __m256i& out1) noexcept {
    const __m256i s = vxor(a0, a1);
    const __m256i p0 = vgfmul(a0, vbcast8(k3[0]));
    out0 = vxor(p0, vgfmul(a1, vbcast8(k3[1])));
    out1 = vxor(p0, vgfmul(s, vbcast8(k3[2])));
}

CHEETAH_FORCE_INLINE void gf16_mul_mem128(__m128i a0,
                                          __m128i a1,
                                          const uint8_t* k3,
                                          __m128i& out0,
                                          __m128i& out1) noexcept {
    const __m128i s = vxor128(a0, a1);
    const __m128i p0 = vgfmul128(a0, vbcast8_128(k3[0]));
    out0 = vxor128(p0, vgfmul128(a1, vbcast8_128(k3[1])));
    out1 = vxor128(p0, vgfmul128(s, vbcast8_128(k3[2])));
}

inline size_t choose_slab_bytes(uint32_t num_rows, uint32_t num_planes) noexcept {
    constexpr size_t kL2Target = size_t{768u} * 1024u;
    const size_t denom = static_cast<size_t>(num_rows) * static_cast<size_t>(num_planes);
    if (denom == 0u) {
        return 512u;
    }
    size_t slab = (kL2Target / denom) & ~size_t{31u};
    if (slab < 256u) {
        slab = 256u;
    } else if (slab > 4096u) {
        slab = 4096u;
    }
    return slab;
}

// ============================================================================
// 1. Contiguous Vector Primitives
// ============================================================================

CHEETAH_NOINLINE void gfni_xor_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        vstore(dst + i + 0u, vxor(vload(dst + i + 0u), vload(src + i + 0u)));
        vstore(dst + i + 32u, vxor(vload(dst + i + 32u), vload(src + i + 32u)));
        vstore(dst + i + 64u, vxor(vload(dst + i + 64u), vload(src + i + 64u)));
        vstore(dst + i + 96u, vxor(vload(dst + i + 96u), vload(src + i + 96u)));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(dst + i, vxor(vload(dst + i), vload(src + i)));
    }
    if (nbytes - i >= 16u) {
        vstore128(dst + i, vxor128(vload128(dst + i), vload128(src + i)));
        i += 16u;
    }
    for (; nbytes - i >= 8u; i += 8u) {
        uint64_t a = 0u;
        uint64_t b = 0u;
        std::memcpy(&a, dst + i, 8u);
        std::memcpy(&b, src + i, 8u);
        a ^= b;
        std::memcpy(dst + i, &a, 8u);
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

CHEETAH_NOINLINE void gfni_apply_affine_gf8(uint8_t* dst,
                                            const uint8_t* src,
                                            uint64_t mat,
                                            size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (mat == kGf8AffineIdentity) {
        if (dst != src) std::memcpy(dst, src, nbytes);
        return;
    }
    if (mat == 0ull) {
        std::memset(dst, 0, nbytes);
        return;
    }
    const __m256i vm = _mm256_set1_epi64x(static_cast<long long>(mat));
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m256i v0 = vgfaff(vload(src + i + 0u), vm);
        const __m256i v1 = vgfaff(vload(src + i + 32u), vm);
        const __m256i v2 = vgfaff(vload(src + i + 64u), vm);
        const __m256i v3 = vgfaff(vload(src + i + 96u), vm);
        vstore(dst + i + 0u, v0);
        vstore(dst + i + 32u, v1);
        vstore(dst + i + 64u, v2);
        vstore(dst + i + 96u, v3);
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(dst + i, vgfaff(vload(src + i), vm));
    }
    if (nbytes - i >= 16u) {
        vstore128(dst + i, vgfaff128(vload128(src + i), _mm256_castsi256_si128(vm)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = loc_gf8_affine_eval(src[i], mat);
    }
}

CHEETAH_NOINLINE void gfni_scale_gf8(uint8_t* dst,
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
    const __m256i vc = vbcast8(c);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        const __m256i v0 = vgfmul(vload(src + i + 0u), vc);
        const __m256i v1 = vgfmul(vload(src + i + 32u), vc);
        const __m256i v2 = vgfmul(vload(src + i + 64u), vc);
        const __m256i v3 = vgfmul(vload(src + i + 96u), vc);
        vstore(dst + i + 0u, v0);
        vstore(dst + i + 32u, v1);
        vstore(dst + i + 64u, v2);
        vstore(dst + i + 96u, v3);
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(dst + i, vgfmul(vload(src + i), vc));
    }
    if (nbytes - i >= 16u) {
        vstore128(dst + i, vgfmul128(vload128(src + i), _mm256_castsi256_si128(vc)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = loc_gf8_mul(src[i], c);
    }
}

CHEETAH_NOINLINE void gfni_mul_add_gf8(uint8_t* dst,
                                       const uint8_t* src,
                                       uint8_t c,
                                       size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        gfni_xor_buf(dst, src, nbytes);
        return;
    }
    const __m256i vc = vbcast8(c);
    size_t i = 0u;
    for (; nbytes - i >= 128u; i += 128u) {
        vstore(dst + i + 0u, vxor(vload(dst + i + 0u), vgfmul(vload(src + i + 0u), vc)));
        vstore(dst + i + 32u, vxor(vload(dst + i + 32u), vgfmul(vload(src + i + 32u), vc)));
        vstore(dst + i + 64u, vxor(vload(dst + i + 64u), vgfmul(vload(src + i + 64u), vc)));
        vstore(dst + i + 96u, vxor(vload(dst + i + 96u), vgfmul(vload(src + i + 96u), vc)));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(dst + i, vxor(vload(dst + i), vgfmul(vload(src + i), vc)));
    }
    if (nbytes - i >= 16u) {
        vstore128(dst + i, vxor128(vload128(dst + i),
                                   vgfmul128(vload128(src + i), _mm256_castsi256_si128(vc))));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ loc_gf8_mul(src[i], c));
    }
}

CHEETAH_NOINLINE void gfni_scale_gf16(uint8_t* d0,
                                      uint8_t* d1,
                                      const uint8_t* s0,
                                      const uint8_t* s1,
                                      uint16_t c,
                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    const LocTw16 tw = loc_make_tw16(c);
    if (tw.kind == Twiddle16Kind::Zero) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::One) {
        if (d0 != s0) std::memcpy(d0, s0, nbytes);
        if (d1 != s1) std::memcpy(d1, s1, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::Subfield) {
        gfni_scale_gf8(d0, s0, tw.k0, nbytes);
        gfni_scale_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        const __m256i a0_0 = vload(s0 + i);
        const __m256i a1_0 = vload(s1 + i);
        const __m256i a0_1 = vload(s0 + i + 32u);
        const __m256i a1_1 = vload(s1 + i + 32u);
        const __m256i p0_0 = vgfmul(a0_0, vk0);
        const __m256i p0_1 = vgfmul(a0_1, vk0);
        const __m256i r0_0 = vxor(p0_0, vgfmul(a1_0, vk1));
        const __m256i r1_0 = vxor(p0_0, vgfmul(vxor(a0_0, a1_0), vk2));
        const __m256i r0_1 = vxor(p0_1, vgfmul(a1_1, vk1));
        const __m256i r1_1 = vxor(p0_1, vgfmul(vxor(a0_1, a1_1), vk2));
        vstore(d0 + i, r0_0);
        vstore(d1 + i, r1_0);
        vstore(d0 + i + 32u, r0_1);
        vstore(d1 + i + 32u, r1_1);
    }
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i p0 = vgfmul(a0, vk0);
        const __m256i r0 = vxor(p0, vgfmul(a1, vk1));
        const __m256i r1 = vxor(p0, vgfmul(vxor(a0, a1), vk2));
        vstore(d0 + i, r0);
        vstore(d1 + i, r1);
    }
    if (nbytes - i >= 16u) {
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i p0 = vgfmul128(a0, _mm256_castsi256_si128(vk0));
        const __m128i r0 = vxor128(p0, vgfmul128(a1, _mm256_castsi256_si128(vk1)));
        const __m128i r1 = vxor128(p0, vgfmul128(vxor128(a0, a1), _mm256_castsi256_si128(vk2)));
        vstore128(d0 + i, r0);
        vstore128(d1 + i, r1);
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint16_t r = loc_gf16_mul_tw(loc_gf16_pack(s0[i], s1[i]), tw);
        d0[i] = loc_gf16_lo(r);
        d1[i] = loc_gf16_hi(r);
    }
}

CHEETAH_NOINLINE void gfni_mul_add_gf16(uint8_t* d0,
                                        uint8_t* d1,
                                        const uint8_t* s0,
                                        const uint8_t* s1,
                                        uint16_t c,
                                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    const LocTw16 tw = loc_make_tw16(c);
    if (tw.kind == Twiddle16Kind::One) {
        gfni_xor_buf(d0, s0, nbytes);
        gfni_xor_buf(d1, s1, nbytes);
        return;
    }
    if (tw.kind == Twiddle16Kind::Subfield) {
        gfni_mul_add_gf8(d0, s0, tw.k0, nbytes);
        gfni_mul_add_gf8(d1, s1, tw.k0, nbytes);
        return;
    }
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i p0 = vgfmul(a0, vk0);
        const __m256i r0 = vxor(p0, vgfmul(a1, vk1));
        const __m256i r1 = vxor(p0, vgfmul(vxor(a0, a1), vk2));
        vstore(d0 + i, vxor(vload(d0 + i), r0));
        vstore(d1 + i, vxor(vload(d1 + i), r1));
    }
    if (nbytes - i >= 16u) {
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i p0 = vgfmul128(a0, _mm256_castsi256_si128(vk0));
        const __m128i r0 = vxor128(p0, vgfmul128(a1, _mm256_castsi256_si128(vk1)));
        const __m128i r1 = vxor128(p0, vgfmul128(vxor128(a0, a1), _mm256_castsi256_si128(vk2)));
        vstore128(d0 + i, vxor128(vload128(d0 + i), r0));
        vstore128(d1 + i, vxor128(vload128(d1 + i), r1));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint16_t r = loc_gf16_mul_tw(loc_gf16_pack(s0[i], s1[i]), tw);
        d0[i] = static_cast<uint8_t>(d0[i] ^ loc_gf16_lo(r));
        d1[i] = static_cast<uint8_t>(d1[i] ^ loc_gf16_hi(r));
    }
}

CHEETAH_NOINLINE void gfni_scale_gf32(uint8_t* const d[4],
                                      const uint8_t* const s[4],
                                      uint32_t c,
                                      size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 0u) {
        for (int q = 0; q < 4; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (c == 1u) {
        for (int q = 0; q < 4; ++q) {
            if (d[q] != s[q]) std::memcpy(d[q], s[q], nbytes);
        }
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (int q = 0; q < 4; ++q) gfni_scale_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = loc_gf32_lo16(c);
        gfni_scale_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        gfni_scale_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(c);
    uint8_t* d0 = d[0];
    uint8_t* d1 = d[1];
    uint8_t* d2 = d[2];
    uint8_t* d3 = d[3];
    const uint8_t* s0 = s[0];
    const uint8_t* s1 = s[1];
    const uint8_t* s2 = s[2];
    const uint8_t* s3 = s[3];
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i a2 = vload(s2 + i);
        const __m256i a3 = vload(s3 + i);
        const __m256i x0 = vxor(a0, a2);
        const __m256i x1 = vxor(a1, a3);
        __m256i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(a2, a3, kp + 3, p1_0, p1_1);
        vstore(d0 + i, vxor(p0_0, p1_0));
        vstore(d1 + i, vxor(p0_1, p1_1));
        CHEETAH_ASM_KEEP("+r"(kp));
        gf16_mul_mem(x0, x1, kp + 6, p2_0, p2_1);
        vstore(d2 + i, vxor(p0_0, p2_0));
        vstore(d3 + i, vxor(p0_1, p2_1));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i a2 = vload128(s2 + i);
        const __m128i a3 = vload128(s3 + i);
        const __m128i x0 = vxor128(a0, a2);
        const __m128i x1 = vxor128(a1, a3);
        __m128i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem128(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem128(a2, a3, kp + 3, p1_0, p1_1);
        vstore128(d0 + i, vxor128(p0_0, p1_0));
        vstore128(d1 + i, vxor128(p0_1, p1_1));
        CHEETAH_ASM_KEEP("+r"(kp));
        gf16_mul_mem128(x0, x1, kp + 6, p2_0, p2_1);
        vstore128(d2 + i, vxor128(p0_0, p2_0));
        vstore128(d3 + i, vxor128(p0_1, p2_1));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint32_t a = loc_gf32_pack4(s0[i], s1[i], s2[i], s3[i]);
        const uint32_t r = loc_gf32_mul(a, c);
        d0[i] = loc_gf32_byte(r, 0u);
        d1[i] = loc_gf32_byte(r, 1u);
        d2[i] = loc_gf32_byte(r, 2u);
        d3[i] = loc_gf32_byte(r, 3u);
    }
}

CHEETAH_NOINLINE void gfni_mul_add_gf32(uint8_t* const d[4],
                                        const uint8_t* const s[4],
                                        uint32_t c,
                                        size_t nbytes) noexcept {
    if (nbytes == 0u || c == 0u) return;
    if (c == 1u) {
        for (int q = 0; q < 4; ++q) gfni_xor_buf(d[q], s[q], nbytes);
        return;
    }
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (int q = 0; q < 4; ++q) gfni_mul_add_gf8(d[q], s[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = loc_gf32_lo16(c);
        gfni_mul_add_gf16(d[0], d[1], s[0], s[1], c16, nbytes);
        gfni_mul_add_gf16(d[2], d[3], s[2], s[3], c16, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(c);
    uint8_t* d0 = d[0];
    uint8_t* d1 = d[1];
    uint8_t* d2 = d[2];
    uint8_t* d3 = d[3];
    const uint8_t* s0 = s[0];
    const uint8_t* s1 = s[1];
    const uint8_t* s2 = s[2];
    const uint8_t* s3 = s[3];
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i a0 = vload(s0 + i);
        const __m256i a1 = vload(s1 + i);
        const __m256i a2 = vload(s2 + i);
        const __m256i a3 = vload(s3 + i);
        const __m256i x0 = vxor(a0, a2);
        const __m256i x1 = vxor(a1, a3);
        __m256i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(a2, a3, kp + 3, p1_0, p1_1);
        vstore(d0 + i, vxor(vload(d0 + i), vxor(p0_0, p1_0)));
        vstore(d1 + i, vxor(vload(d1 + i), vxor(p0_1, p1_1)));
        CHEETAH_ASM_KEEP("+r"(kp));
        gf16_mul_mem(x0, x1, kp + 6, p2_0, p2_1);
        vstore(d2 + i, vxor(vload(d2 + i), vxor(p0_0, p2_0)));
        vstore(d3 + i, vxor(vload(d3 + i), vxor(p0_1, p2_1)));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m128i a0 = vload128(s0 + i);
        const __m128i a1 = vload128(s1 + i);
        const __m128i a2 = vload128(s2 + i);
        const __m128i a3 = vload128(s3 + i);
        const __m128i x0 = vxor128(a0, a2);
        const __m128i x1 = vxor128(a1, a3);
        __m128i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem128(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem128(a2, a3, kp + 3, p1_0, p1_1);
        vstore128(d0 + i, vxor128(vload128(d0 + i), vxor128(p0_0, p1_0)));
        vstore128(d1 + i, vxor128(vload128(d1 + i), vxor128(p0_1, p1_1)));
        CHEETAH_ASM_KEEP("+r"(kp));
        gf16_mul_mem128(x0, x1, kp + 6, p2_0, p2_1);
        vstore128(d2 + i, vxor128(vload128(d2 + i), vxor128(p0_0, p2_0)));
        vstore128(d3 + i, vxor128(vload128(d3 + i), vxor128(p0_1, p2_1)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint32_t a = loc_gf32_pack4(s0[i], s1[i], s2[i], s3[i]);
        const uint32_t r = loc_gf32_mul(a, c);
        d0[i] = static_cast<uint8_t>(d0[i] ^ loc_gf32_byte(r, 0u));
        d1[i] = static_cast<uint8_t>(d1[i] ^ loc_gf32_byte(r, 1u));
        d2[i] = static_cast<uint8_t>(d2[i] ^ loc_gf32_byte(r, 2u));
        d3[i] = static_cast<uint8_t>(d3[i] ^ loc_gf32_byte(r, 3u));
    }
}

// ============================================================================
// 2. Standalone Radix-2 LCH Butterflies & Out-of-Place Compaction Helpers
// ============================================================================

CHEETAH_NOINLINE void gfni_bfly_r2_fwd_gf8(uint8_t* CHEETAH_RESTRICT x,
                                           uint8_t* CHEETAH_RESTRICT y,
                                           uint8_t w,
                                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        gfni_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i x0 = vload(x + i);
            const __m256i y0 = vload(y + i);
            const __m256i x1 = vload(x + i + 32u);
            const __m256i y1 = vload(y + i + 32u);
            vstore(x + i, vxor(x0, y0));
            vstore(y + i, x0);
            vstore(x + i + 32u, vxor(x1, y1));
            vstore(y + i + 32u, x1);
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i vx = vload(x + i);
            const __m256i vy = vload(y + i);
            vstore(x + i, vxor(vx, vy));
            vstore(y + i, vx);
        }
        if (nbytes - i >= 16u) {
            const __m128i vx = vload128(x + i);
            const __m128i vy = vload128(y + i);
            vstore128(x + i, vxor128(vx, vy));
            vstore128(y + i, vx);
            i += 16u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t ox = x[i];
            x[i] = static_cast<uint8_t>(ox ^ y[i]);
            y[i] = ox;
        }
        return;
    }
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i vw = vbcast8(w);
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i y0 = vload(y + i);
            const __m256i y1 = vload(y + i + 32u);
            const __m256i nx0 = vxor(vload(x + i), vgfmul(y0, vw));
            const __m256i nx1 = vxor(vload(x + i + 32u), vgfmul(y1, vw));
            vstore(x + i, nx0);
            vstore(y + i, vxor(nx0, y0));
            vstore(x + i + 32u, nx1);
            vstore(y + i + 32u, vxor(nx1, y1));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i vy = vload(y + i);
            const __m256i nx = vxor(vload(x + i), vgfmul(vy, vw));
            vstore(x + i, nx);
            vstore(y + i, vxor(nx, vy));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i vw = vbcast8_128(w);
        const __m128i vy = vload128(y + i);
        const __m128i nx = vxor128(vload128(x + i), vgfmul128(vy, vw));
        vstore128(x + i, nx);
        vstore128(y + i, vxor128(nx, vy));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t oy = y[i];
        const uint8_t nx = static_cast<uint8_t>(x[i] ^ loc_gf8_mul(oy, w));
        x[i] = nx;
        y[i] = static_cast<uint8_t>(nx ^ oy);
    }
}

CHEETAH_NOINLINE void gfni_bfly_r2_inv_gf8(uint8_t* CHEETAH_RESTRICT x,
                                           uint8_t* CHEETAH_RESTRICT y,
                                           uint8_t w,
                                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        gfni_xor_buf(y, x, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i x0 = vload(x + i);
            const __m256i y0 = vload(y + i);
            const __m256i x1 = vload(x + i + 32u);
            const __m256i y1 = vload(y + i + 32u);
            vstore(x + i, y0);
            vstore(y + i, vxor(x0, y0));
            vstore(x + i + 32u, y1);
            vstore(y + i + 32u, vxor(x1, y1));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i vx = vload(x + i);
            const __m256i vy = vload(y + i);
            vstore(x + i, vy);
            vstore(y + i, vxor(vx, vy));
        }
        if (nbytes - i >= 16u) {
            const __m128i vx = vload128(x + i);
            const __m128i vy = vload128(y + i);
            vstore128(x + i, vy);
            vstore128(y + i, vxor128(vx, vy));
            i += 16u;
        }
        for (; i < nbytes; ++i) {
            const uint8_t ox = x[i];
            const uint8_t oy = y[i];
            x[i] = oy;
            y[i] = static_cast<uint8_t>(ox ^ oy);
        }
        return;
    }
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i vw = vbcast8(w);
        for (; nbytes - i >= 64u; i += 64u) {
            const __m256i x0 = vload(x + i);
            const __m256i x1 = vload(x + i + 32u);
            const __m256i ny0 = vxor(x0, vload(y + i));
            const __m256i ny1 = vxor(x1, vload(y + i + 32u));
            vstore(y + i, ny0);
            vstore(x + i, vxor(x0, vgfmul(ny0, vw)));
            vstore(y + i + 32u, ny1);
            vstore(x + i + 32u, vxor(x1, vgfmul(ny1, vw)));
        }
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i vx = vload(x + i);
            const __m256i ny = vxor(vx, vload(y + i));
            vstore(y + i, ny);
            vstore(x + i, vxor(vx, vgfmul(ny, vw)));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i vw = vbcast8_128(w);
        const __m128i vx = vload128(x + i);
        const __m128i ny = vxor128(vx, vload128(y + i));
        vstore128(y + i, ny);
        vstore128(x + i, vxor128(vx, vgfmul128(ny, vw)));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint8_t ox = x[i];
        const uint8_t ny = static_cast<uint8_t>(ox ^ y[i]);
        y[i] = ny;
        x[i] = static_cast<uint8_t>(ox ^ loc_gf8_mul(ny, w));
    }
}

CHEETAH_NOINLINE void gfni_bfly_r2_fwd_gf16(uint8_t* CHEETAH_RESTRICT x0,
                                            uint8_t* CHEETAH_RESTRICT x1,
                                            uint8_t* CHEETAH_RESTRICT y0,
                                            uint8_t* CHEETAH_RESTRICT y1,
                                            uint16_t w,
                                            size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni_bfly_r2_fwd_gf8(x0, y0, w8, nbytes);
        gfni_bfly_r2_fwd_gf8(x1, y1, w8, nbytes);
        return;
    }
    const LocTw16 tw = loc_make_tw16(w);
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i vk0 = vbcast8(tw.k0);
        const __m256i vk1 = vbcast8(tw.k1);
        const __m256i vk2 = vbcast8(tw.k2);
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i vy0 = vload(y0 + i);
            const __m256i vy1 = vload(y1 + i);
            const __m256i p0 = vgfmul(vy0, vk0);
            const __m256i nx0 = vxor(vload(x0 + i), vxor(p0, vgfmul(vy1, vk1)));
            const __m256i nx1 = vxor(vload(x1 + i), vxor(p0, vgfmul(vxor(vy0, vy1), vk2)));
            vstore(x0 + i, nx0);
            vstore(x1 + i, nx1);
            vstore(y0 + i, vxor(nx0, vy0));
            vstore(y1 + i, vxor(nx1, vy1));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i vk0 = vbcast8_128(tw.k0);
        const __m128i vk1 = vbcast8_128(tw.k1);
        const __m128i vk2 = vbcast8_128(tw.k2);
        const __m128i vy0 = vload128(y0 + i);
        const __m128i vy1 = vload128(y1 + i);
        const __m128i p0 = vgfmul128(vy0, vk0);
        const __m128i nx0 = vxor128(vload128(x0 + i), vxor128(p0, vgfmul128(vy1, vk1)));
        const __m128i nx1 = vxor128(vload128(x1 + i), vxor128(p0, vgfmul128(vxor128(vy0, vy1), vk2)));
        vstore128(x0 + i, nx0);
        vstore128(x1 + i, nx1);
        vstore128(y0 + i, vxor128(nx0, vy0));
        vstore128(y1 + i, vxor128(nx1, vy1));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint16_t oy = loc_gf16_pack(y0[i], y1[i]);
        const uint16_t nx = static_cast<uint16_t>(loc_gf16_pack(x0[i], x1[i]) ^ loc_gf16_mul_tw(oy, tw));
        const uint16_t ny = static_cast<uint16_t>(nx ^ oy);
        x0[i] = loc_gf16_lo(nx);
        x1[i] = loc_gf16_hi(nx);
        y0[i] = loc_gf16_lo(ny);
        y1[i] = loc_gf16_hi(ny);
    }
}

CHEETAH_NOINLINE void gfni_bfly_r2_inv_gf16(uint8_t* CHEETAH_RESTRICT x0,
                                            uint8_t* CHEETAH_RESTRICT x1,
                                            uint8_t* CHEETAH_RESTRICT y0,
                                            uint8_t* CHEETAH_RESTRICT y1,
                                            uint16_t w,
                                            size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni_bfly_r2_inv_gf8(x0, y0, w8, nbytes);
        gfni_bfly_r2_inv_gf8(x1, y1, w8, nbytes);
        return;
    }
    const LocTw16 tw = loc_make_tw16(w);
    size_t i = 0u;
    if (nbytes >= 32u) {
        const __m256i vk0 = vbcast8(tw.k0);
        const __m256i vk1 = vbcast8(tw.k1);
        const __m256i vk2 = vbcast8(tw.k2);
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i vx0 = vload(x0 + i);
            const __m256i vx1 = vload(x1 + i);
            const __m256i ny0 = vxor(vx0, vload(y0 + i));
            const __m256i ny1 = vxor(vx1, vload(y1 + i));
            vstore(y0 + i, ny0);
            vstore(y1 + i, ny1);
            const __m256i p0 = vgfmul(ny0, vk0);
            vstore(x0 + i, vxor(vx0, vxor(p0, vgfmul(ny1, vk1))));
            vstore(x1 + i, vxor(vx1, vxor(p0, vgfmul(vxor(ny0, ny1), vk2))));
        }
    }
    if (nbytes - i >= 16u) {
        const __m128i vk0 = vbcast8_128(tw.k0);
        const __m128i vk1 = vbcast8_128(tw.k1);
        const __m128i vk2 = vbcast8_128(tw.k2);
        const __m128i vx0 = vload128(x0 + i);
        const __m128i vx1 = vload128(x1 + i);
        const __m128i ny0 = vxor128(vx0, vload128(y0 + i));
        const __m128i ny1 = vxor128(vx1, vload128(y1 + i));
        vstore128(y0 + i, ny0);
        vstore128(y1 + i, ny1);
        const __m128i p0 = vgfmul128(ny0, vk0);
        vstore128(x0 + i, vxor128(vx0, vxor128(p0, vgfmul128(ny1, vk1))));
        vstore128(x1 + i, vxor128(vx1, vxor128(p0, vgfmul128(vxor128(ny0, ny1), vk2))));
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint16_t ox = loc_gf16_pack(x0[i], x1[i]);
        const uint16_t ny = static_cast<uint16_t>(ox ^ loc_gf16_pack(y0[i], y1[i]));
        const uint16_t nx = static_cast<uint16_t>(ox ^ loc_gf16_mul_tw(ny, tw));
        y0[i] = loc_gf16_lo(ny);
        y1[i] = loc_gf16_hi(ny);
        x0[i] = loc_gf16_lo(nx);
        x1[i] = loc_gf16_hi(nx);
    }
}

CHEETAH_NOINLINE_NOVEC void gfni_bfly_r2_fwd_gf32_tail(uint8_t* x0,
                                                       uint8_t* x1,
                                                       uint8_t* x2,
                                                       uint8_t* x3,
                                                       uint8_t* y0,
                                                       uint8_t* y1,
                                                       uint8_t* y2,
                                                       uint8_t* y3,
                                                       uint32_t w,
                                                       size_t i,
                                                       size_t nbytes) noexcept {
    GFNI_NOVEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t ox = loc_gf32_pack4(x0[i], x1[i], x2[i], x3[i]);
        const uint32_t oy = loc_gf32_pack4(y0[i], y1[i], y2[i], y3[i]);
        const uint32_t nx = ox ^ loc_gf32_mul(oy, w);
        const uint32_t ny = nx ^ oy;
        x0[i] = loc_gf32_byte(nx, 0u);
        x1[i] = loc_gf32_byte(nx, 1u);
        x2[i] = loc_gf32_byte(nx, 2u);
        x3[i] = loc_gf32_byte(nx, 3u);
        y0[i] = loc_gf32_byte(ny, 0u);
        y1[i] = loc_gf32_byte(ny, 1u);
        y2[i] = loc_gf32_byte(ny, 2u);
        y3[i] = loc_gf32_byte(ny, 3u);
    }
}

CHEETAH_NOINLINE_NOVEC void gfni_bfly_r2_inv_gf32_tail(uint8_t* x0,
                                                       uint8_t* x1,
                                                       uint8_t* x2,
                                                       uint8_t* x3,
                                                       uint8_t* y0,
                                                       uint8_t* y1,
                                                       uint8_t* y2,
                                                       uint8_t* y3,
                                                       uint32_t w,
                                                       size_t i,
                                                       size_t nbytes) noexcept {
    GFNI_NOVEC_LOOP
    for (; i < nbytes; ++i) {
        const uint32_t ox = loc_gf32_pack4(x0[i], x1[i], x2[i], x3[i]);
        const uint32_t ny = ox ^ loc_gf32_pack4(y0[i], y1[i], y2[i], y3[i]);
        const uint32_t nx = ox ^ loc_gf32_mul(ny, w);
        y0[i] = loc_gf32_byte(ny, 0u);
        y1[i] = loc_gf32_byte(ny, 1u);
        y2[i] = loc_gf32_byte(ny, 2u);
        y3[i] = loc_gf32_byte(ny, 3u);
        x0[i] = loc_gf32_byte(nx, 0u);
        x1[i] = loc_gf32_byte(nx, 1u);
        x2[i] = loc_gf32_byte(nx, 2u);
        x3[i] = loc_gf32_byte(nx, 3u);
    }
}

// Unspilled GF(2^32) Radix-2 Forward Butterfly (peak <= 12 YMMs, ZERO spills).
CHEETAH_NOINLINE void gfni_bfly_r2_fwd_gf32_core(uint8_t* CHEETAH_RESTRICT x0,
                                                 uint8_t* CHEETAH_RESTRICT x1,
                                                 uint8_t* CHEETAH_RESTRICT x2,
                                                 uint8_t* CHEETAH_RESTRICT x3,
                                                 uint8_t* CHEETAH_RESTRICT y0,
                                                 uint8_t* CHEETAH_RESTRICT y1,
                                                 uint8_t* CHEETAH_RESTRICT y2,
                                                 uint8_t* CHEETAH_RESTRICT y3,
                                                 const LocLinTw32& ltw,
                                                 uint32_t w,
                                                 size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i vy0 = vload(y0 + i);
        const __m256i vy1 = vload(y1 + i);
        const __m256i vy2 = vload(y2 + i);
        const __m256i vy3 = vload(y3 + i);
        const __m256i s0 = vxor(vy0, vy2);
        const __m256i s1 = vxor(vy1, vy3);
        __m256i p0_0, p0_1, p1_0, p1_1;
        gf16_mul_mem(vy0, vy1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(vy2, vy3, kp + 3, p1_0, p1_1);
        const __m256i nx0 = vxor(vload(x0 + i), vxor(p0_0, p1_0));
        const __m256i nx1 = vxor(vload(x1 + i), vxor(p0_1, p1_1));
        vstore(x0 + i, nx0);
        vstore(y0 + i, vxor(nx0, vy0));
        vstore(x1 + i, nx1);
        vstore(y1 + i, vxor(nx1, vy1));
        CHEETAH_ASM_KEEP("+r"(kp));
        __m256i p2_0, p2_1;
        gf16_mul_mem(s0, s1, kp + 6, p2_0, p2_1);
        const __m256i nx2 = vxor(vload(x2 + i), vxor(p0_0, p2_0));
        const __m256i nx3 = vxor(vload(x3 + i), vxor(p0_1, p2_1));
        vstore(x2 + i, nx2);
        vstore(y2 + i, vxor(nx2, vy2));
        vstore(x3 + i, nx3);
        vstore(y3 + i, vxor(nx3, vy3));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m128i vy0 = vload128(y0 + i);
        const __m128i vy1 = vload128(y1 + i);
        const __m128i vy2 = vload128(y2 + i);
        const __m128i vy3 = vload128(y3 + i);
        const __m128i s0 = vxor128(vy0, vy2);
        const __m128i s1 = vxor128(vy1, vy3);
        __m128i p0_0, p0_1, p1_0, p1_1;
        gf16_mul_mem128(vy0, vy1, kp + 0, p0_0, p0_1);
        gf16_mul_mem128(vy2, vy3, kp + 3, p1_0, p1_1);
        const __m128i nx0 = vxor128(vload128(x0 + i), vxor128(p0_0, p1_0));
        const __m128i nx1 = vxor128(vload128(x1 + i), vxor128(p0_1, p1_1));
        vstore128(x0 + i, nx0);
        vstore128(y0 + i, vxor128(nx0, vy0));
        vstore128(x1 + i, nx1);
        vstore128(y1 + i, vxor128(nx1, vy1));
        CHEETAH_ASM_KEEP("+r"(kp));
        __m128i p2_0, p2_1;
        gf16_mul_mem128(s0, s1, kp + 6, p2_0, p2_1);
        const __m128i nx2 = vxor128(vload128(x2 + i), vxor128(p0_0, p2_0));
        const __m128i nx3 = vxor128(vload128(x3 + i), vxor128(p0_1, p2_1));
        vstore128(x2 + i, nx2);
        vstore128(y2 + i, vxor128(nx2, vy2));
        vstore128(x3 + i, nx3);
        vstore128(y3 + i, vxor128(nx3, vy3));
        i += 16u;
    }
    if (CHEETAH_UNLIKELY(i < nbytes)) {
        gfni_bfly_r2_fwd_gf32_tail(x0, x1, x2, x3, y0, y1, y2, y3, w, i, nbytes);
    }
}

// Unspilled GF(2^32) Radix-2 Inverse Butterfly (peak <= 10 YMMs, ZERO spills).
CHEETAH_NOINLINE void gfni_bfly_r2_inv_gf32_core(uint8_t* CHEETAH_RESTRICT x0,
                                                 uint8_t* CHEETAH_RESTRICT x1,
                                                 uint8_t* CHEETAH_RESTRICT x2,
                                                 uint8_t* CHEETAH_RESTRICT x3,
                                                 uint8_t* CHEETAH_RESTRICT y0,
                                                 uint8_t* CHEETAH_RESTRICT y1,
                                                 uint8_t* CHEETAH_RESTRICT y2,
                                                 uint8_t* CHEETAH_RESTRICT y3,
                                                 const LocLinTw32& ltw,
                                                 uint32_t w,
                                                 size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i ny0 = vxor(vload(x0 + i), vload(y0 + i));
        const __m256i ny1 = vxor(vload(x1 + i), vload(y1 + i));
        const __m256i ny2 = vxor(vload(x2 + i), vload(y2 + i));
        const __m256i ny3 = vxor(vload(x3 + i), vload(y3 + i));
        vstore(y0 + i, ny0);
        vstore(y1 + i, ny1);
        vstore(y2 + i, ny2);
        vstore(y3 + i, ny3);
        const __m256i s0 = vxor(ny0, ny2);
        const __m256i s1 = vxor(ny1, ny3);
        __m256i p0_0, p0_1, p1_0, p1_1;
        gf16_mul_mem(ny0, ny1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(ny2, ny3, kp + 3, p1_0, p1_1);
        vstore(x0 + i, vxor(vload(x0 + i), vxor(p0_0, p1_0)));
        vstore(x1 + i, vxor(vload(x1 + i), vxor(p0_1, p1_1)));
        CHEETAH_ASM_KEEP("+r"(kp));
        __m256i p2_0, p2_1;
        gf16_mul_mem(s0, s1, kp + 6, p2_0, p2_1);
        vstore(x2 + i, vxor(vload(x2 + i), vxor(p0_0, p2_0)));
        vstore(x3 + i, vxor(vload(x3 + i), vxor(p0_1, p2_1)));
    }
    if (nbytes - i >= 16u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m128i ny0 = vxor128(vload128(x0 + i), vload128(y0 + i));
        const __m128i ny1 = vxor128(vload128(x1 + i), vload128(y1 + i));
        const __m128i ny2 = vxor128(vload128(x2 + i), vload128(y2 + i));
        const __m128i ny3 = vxor128(vload128(x3 + i), vload128(y3 + i));
        vstore128(y0 + i, ny0);
        vstore128(y1 + i, ny1);
        vstore128(y2 + i, ny2);
        vstore128(y3 + i, ny3);
        const __m128i s0 = vxor128(ny0, ny2);
        const __m128i s1 = vxor128(ny1, ny3);
        __m128i p0_0, p0_1, p1_0, p1_1;
        gf16_mul_mem128(ny0, ny1, kp + 0, p0_0, p0_1);
        gf16_mul_mem128(ny2, ny3, kp + 3, p1_0, p1_1);
        vstore128(x0 + i, vxor128(vload128(x0 + i), vxor128(p0_0, p1_0)));
        vstore128(x1 + i, vxor128(vload128(x1 + i), vxor128(p0_1, p1_1)));
        CHEETAH_ASM_KEEP("+r"(kp));
        __m128i p2_0, p2_1;
        gf16_mul_mem128(s0, s1, kp + 6, p2_0, p2_1);
        vstore128(x2 + i, vxor128(vload128(x2 + i), vxor128(p0_0, p2_0)));
        vstore128(x3 + i, vxor128(vload128(x3 + i), vxor128(p0_1, p2_1)));
        i += 16u;
    }
    if (CHEETAH_UNLIKELY(i < nbytes)) {
        gfni_bfly_r2_inv_gf32_tail(x0, x1, x2, x3, y0, y1, y2, y3, w, i, nbytes);
    }
}

void gfni_bfly_r2_fwd_gf32(uint8_t* const x[4],
                           uint8_t* const y[4],
                           uint32_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (int q = 0; q < 4; ++q) gfni_bfly_r2_fwd_gf8(x[q], y[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni_bfly_r2_fwd_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        gfni_bfly_r2_fwd_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(w);
    gfni_bfly_r2_fwd_gf32_core(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], ltw, w, nbytes);
}

void gfni_bfly_r2_inv_gf32(uint8_t* const x[4],
                           uint8_t* const y[4],
                           uint32_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (int q = 0; q < 4; ++q) gfni_bfly_r2_inv_gf8(x[q], y[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni_bfly_r2_inv_gf16(x[0], x[1], y[0], y[1], w16, nbytes);
        gfni_bfly_r2_inv_gf16(x[2], x[3], y[2], y[3], w16, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(w);
    gfni_bfly_r2_inv_gf32_core(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], ltw, w, nbytes);
}

// Out-of-place low-branch compaction: d = sx ^ w * sy (safe when d == sx)
void gfni_lo_only_oop_gf8(uint8_t* d,
                          const uint8_t* sx,
                          const uint8_t* sy,
                          uint8_t w,
                          size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (w == 0u) {
        if (d != sx) std::memcpy(d, sx, nbytes);
        return;
    }
    if (d == sx) {
        gfni_mul_add_gf8(d, sy, w, nbytes);
        return;
    }
    if (w == 1u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            vstore(d + i, vxor(vload(sx + i), vload(sy + i)));
        }
        for (; i < nbytes; ++i) d[i] = static_cast<uint8_t>(sx[i] ^ sy[i]);
        return;
    }
    const __m256i vw = vbcast8(w);
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        vstore(d + i, vxor(vload(sx + i), vgfmul(vload(sy + i), vw)));
        vstore(d + i + 32u, vxor(vload(sx + i + 32u), vgfmul(vload(sy + i + 32u), vw)));
    }
    for (; nbytes - i >= 32u; i += 32u) {
        vstore(d + i, vxor(vload(sx + i), vgfmul(vload(sy + i), vw)));
    }
    for (; i < nbytes; ++i) d[i] = static_cast<uint8_t>(sx[i] ^ loc_gf8_mul(sy[i], w));
}

void gfni_lo_only_oop_gf16(uint8_t* d0,
                           uint8_t* d1,
                           const uint8_t* sx0,
                           const uint8_t* sx1,
                           const uint8_t* sy0,
                           const uint8_t* sy1,
                           uint16_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni_lo_only_oop_gf8(d0, sx0, sy0, w8, nbytes);
        gfni_lo_only_oop_gf8(d1, sx1, sy1, w8, nbytes);
        return;
    }
    if (d0 == sx0 && d1 == sx1) {
        gfni_mul_add_gf16(d0, d1, sy0, sy1, w, nbytes);
        return;
    }
    const LocTw16 tw = loc_make_tw16(w);
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = vload(sy0 + i);
        const __m256i a1 = vload(sy1 + i);
        const __m256i p0 = vgfmul(a0, vk0);
        vstore(d0 + i, vxor(vload(sx0 + i), vxor(p0, vgfmul(a1, vk1))));
        vstore(d1 + i, vxor(vload(sx1 + i), vxor(p0, vgfmul(vxor(a0, a1), vk2))));
    }
    for (; i < nbytes; ++i) {
        const uint16_t r = static_cast<uint16_t>(
            loc_gf16_pack(sx0[i], sx1[i]) ^ loc_gf16_mul_tw(loc_gf16_pack(sy0[i], sy1[i]), tw));
        d0[i] = loc_gf16_lo(r);
        d1[i] = loc_gf16_hi(r);
    }
}

void gfni_lo_only_oop_gf32(uint8_t* const d[4],
                           const uint8_t* const sx[4],
                           const uint8_t* const sy[4],
                           uint32_t w,
                           size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (int q = 0; q < 4; ++q) gfni_lo_only_oop_gf8(d[q], sx[q], sy[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni_lo_only_oop_gf16(d[0], d[1], sx[0], sx[1], sy[0], sy[1], w16, nbytes);
        gfni_lo_only_oop_gf16(d[2], d[3], sx[2], sx[3], sy[2], sy[3], w16, nbytes);
        return;
    }
    if (d[0] == sx[0] && d[1] == sx[1] && d[2] == sx[2] && d[3] == sx[3]) {
        gfni_mul_add_gf32(d, sy, w, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(w);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i a0 = vload(sy[0] + i);
        const __m256i a1 = vload(sy[1] + i);
        const __m256i a2 = vload(sy[2] + i);
        const __m256i a3 = vload(sy[3] + i);
        const __m256i x0 = vxor(a0, a2);
        const __m256i x1 = vxor(a1, a3);
        __m256i p0_0, p0_1, p1_0, p1_1, p2_0, p2_1;
        gf16_mul_mem(a0, a1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(a2, a3, kp + 3, p1_0, p1_1);
        vstore(d[0] + i, vxor(vload(sx[0] + i), vxor(p0_0, p1_0)));
        vstore(d[1] + i, vxor(vload(sx[1] + i), vxor(p0_1, p1_1)));
        CHEETAH_ASM_KEEP("+r"(kp));
        gf16_mul_mem(x0, x1, kp + 6, p2_0, p2_1);
        vstore(d[2] + i, vxor(vload(sx[2] + i), vxor(p0_0, p2_0)));
        vstore(d[3] + i, vxor(vload(sx[3] + i), vxor(p0_1, p2_1)));
    }
    for (; i < nbytes; ++i) {
        const uint32_t ox = loc_gf32_pack4(sx[0][i], sx[1][i], sx[2][i], sx[3][i]);
        const uint32_t oy = loc_gf32_pack4(sy[0][i], sy[1][i], sy[2][i], sy[3][i]);
        const uint32_t r = ox ^ loc_gf32_mul(oy, w);
        for (int q = 0; q < 4; ++q) d[q][i] = loc_gf32_byte(r, static_cast<uint32_t>(q));
    }
}

void gfni_bfly_r2_fwd_oop_gf8(uint8_t* dx,
                              uint8_t* dy,
                              const uint8_t* sx,
                              const uint8_t* sy,
                              uint8_t w,
                              size_t nbytes) noexcept {
    if (dx == sx && dy == sy) {
        gfni_bfly_r2_fwd_gf8(dx, dy, w, nbytes);
        return;
    }
    if (w == 0u) {
        size_t i = 0u;
        for (; nbytes - i >= 32u; i += 32u) {
            const __m256i a = vload(sx + i);
            const __m256i b = vload(sy + i);
            vstore(dx + i, a);
            vstore(dy + i, vxor(a, b));
        }
        for (; i < nbytes; ++i) {
            const uint8_t a = sx[i];
            const uint8_t b = sy[i];
            dx[i] = a;
            dy[i] = static_cast<uint8_t>(a ^ b);
        }
        return;
    }
    const __m256i vw = vbcast8(w);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i vy = vload(sy + i);
        const __m256i nx = vxor(vload(sx + i), vgfmul(vy, vw));
        vstore(dx + i, nx);
        vstore(dy + i, vxor(nx, vy));
    }
    for (; i < nbytes; ++i) {
        const uint8_t oy = sy[i];
        const uint8_t nx = static_cast<uint8_t>(sx[i] ^ loc_gf8_mul(oy, w));
        dx[i] = nx;
        dy[i] = static_cast<uint8_t>(nx ^ oy);
    }
}

void gfni_bfly_r2_fwd_oop_gf16(uint8_t* dx0,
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
        gfni_bfly_r2_fwd_gf16(dx0, dx1, dy0, dy1, w, nbytes);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        gfni_bfly_r2_fwd_oop_gf8(dx0, dy0, sx0, sy0, w8, nbytes);
        gfni_bfly_r2_fwd_oop_gf8(dx1, dy1, sx1, sy1, w8, nbytes);
        return;
    }
    const LocTw16 tw = loc_make_tw16(w);
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i vy0 = vload(sy0 + i);
        const __m256i vy1 = vload(sy1 + i);
        const __m256i p0 = vgfmul(vy0, vk0);
        const __m256i nx0 = vxor(vload(sx0 + i), vxor(p0, vgfmul(vy1, vk1)));
        const __m256i nx1 = vxor(vload(sx1 + i), vxor(p0, vgfmul(vxor(vy0, vy1), vk2)));
        vstore(dx0 + i, nx0);
        vstore(dx1 + i, nx1);
        vstore(dy0 + i, vxor(nx0, vy0));
        vstore(dy1 + i, vxor(nx1, vy1));
    }
    for (; i < nbytes; ++i) {
        const uint16_t oy = loc_gf16_pack(sy0[i], sy1[i]);
        const uint16_t nx = static_cast<uint16_t>(loc_gf16_pack(sx0[i], sx1[i]) ^ loc_gf16_mul_tw(oy, tw));
        const uint16_t ny = static_cast<uint16_t>(nx ^ oy);
        dx0[i] = loc_gf16_lo(nx);
        dx1[i] = loc_gf16_hi(nx);
        dy0[i] = loc_gf16_lo(ny);
        dy1[i] = loc_gf16_hi(ny);
    }
}

CHEETAH_FORCE_INLINE void safe_copy(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    if (dst != src && len > 0u) {
        std::memcpy(dst, src, len);
    }
}

void gfni_bfly_r2_fwd_oop_gf32(uint8_t* const dx[4],
                               uint8_t* const dy[4],
                               const uint8_t* const sx[4],
                               const uint8_t* const sy[4],
                               uint32_t w,
                               size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (dx[0] == sx[0] && dx[1] == sx[1] && dx[2] == sx[2] && dx[3] == sx[3] &&
        dy[0] == sy[0] && dy[1] == sy[1] && dy[2] == sy[2] && dy[3] == sy[3]) {
        gfni_bfly_r2_fwd_gf32(dx, dy, w, nbytes);
        return;
    }
    if ((w >> 8u) == 0u) {
        const uint8_t w8 = static_cast<uint8_t>(w);
        for (int q = 0; q < 4; ++q) gfni_bfly_r2_fwd_oop_gf8(dx[q], dy[q], sx[q], sy[q], w8, nbytes);
        return;
    }
    if ((w >> 16u) == 0u) {
        const uint16_t w16 = static_cast<uint16_t>(w);
        gfni_bfly_r2_fwd_oop_gf16(dx[0], dx[1], dy[0], dy[1], sx[0], sx[1], sy[0], sy[1], w16, nbytes);
        gfni_bfly_r2_fwd_oop_gf16(dx[2], dx[3], dy[2], dy[3], sx[2], sx[3], sy[2], sy[3], w16, nbytes);
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(w);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = ltw.k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i vy0 = vload(sy[0] + i);
        const __m256i vy1 = vload(sy[1] + i);
        const __m256i vy2 = vload(sy[2] + i);
        const __m256i vy3 = vload(sy[3] + i);
        const __m256i s0 = vxor(vy0, vy2);
        const __m256i s1 = vxor(vy1, vy3);
        __m256i p0_0, p0_1, p1_0, p1_1;
        gf16_mul_mem(vy0, vy1, kp + 0, p0_0, p0_1);
        gf16_mul_mem(vy2, vy3, kp + 3, p1_0, p1_1);
        const __m256i nx0 = vxor(vload(sx[0] + i), vxor(p0_0, p1_0));
        const __m256i nx1 = vxor(vload(sx[1] + i), vxor(p0_1, p1_1));
        vstore(dx[0] + i, nx0);
        vstore(dy[0] + i, vxor(nx0, vy0));
        vstore(dx[1] + i, nx1);
        vstore(dy[1] + i, vxor(nx1, vy1));
        CHEETAH_ASM_KEEP("+r"(kp));
        __m256i p2_0, p2_1;
        gf16_mul_mem(s0, s1, kp + 6, p2_0, p2_1);
        const __m256i nx2 = vxor(vload(sx[2] + i), vxor(p0_0, p2_0));
        const __m256i nx3 = vxor(vload(sx[3] + i), vxor(p0_1, p2_1));
        vstore(dx[2] + i, nx2);
        vstore(dy[2] + i, vxor(nx2, vy2));
        vstore(dx[3] + i, nx3);
        vstore(dy[3] + i, vxor(nx3, vy3));
    }
    for (; i < nbytes; ++i) {
        const uint32_t ox = loc_gf32_pack4(sx[0][i], sx[1][i], sx[2][i], sx[3][i]);
        const uint32_t oy = loc_gf32_pack4(sy[0][i], sy[1][i], sy[2][i], sy[3][i]);
        const uint32_t nx = ox ^ loc_gf32_mul(oy, w);
        const uint32_t ny = nx ^ oy;
        for (int q = 0; q < 4; ++q) {
            dx[q][i] = loc_gf32_byte(nx, static_cast<uint32_t>(q));
            dy[q][i] = loc_gf32_byte(ny, static_cast<uint32_t>(q));
        }
    }
}

// ============================================================================
// 3. L2-Tiled & Conflict-Free Dense / Cauchy Matrix-Matrix Multiply (ZERO YMM Spills)
// ============================================================================

// Exact bounded 1..15 byte XMM tail staging (zero OOB reads/writes, zero memcpy@PLT).
GFNI_HOT_INLINE __m128i matmul_load_tail16(const uint8_t* p, size_t rem) noexcept {
    alignas(16) uint8_t tmp[16]{};
    size_t k = 0u;
    if (rem >= 8u) {
        std::memcpy(tmp, p, 8u);
        k = 8u;
    }
    if (rem - k >= 4u) {
        std::memcpy(tmp + k, p + k, 4u);
        k += 4u;
    }
    if (rem - k >= 2u) {
        std::memcpy(tmp + k, p + k, 2u);
        k += 2u;
    }
    if (k < rem) {
        tmp[k] = p[k];
    }
    return _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
}

GFNI_HOT_INLINE void matmul_store_tail16(uint8_t* p, __m128i v, size_t rem) noexcept {
    alignas(16) uint8_t tmp[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp), v);
    size_t k = 0u;
    if (rem >= 8u) {
        std::memcpy(p, tmp, 8u);
        k = 8u;
    }
    if (rem - k >= 4u) {
        std::memcpy(p + k, tmp + k, 4u);
        k += 4u;
    }
    if (rem - k >= 2u) {
        std::memcpy(p + k, tmp + k, 2u);
        k += 2u;
    }
    if (k < rem) {
        p[k] = tmp[k];
    }
}

// Inline AVX2 micro-panel packer (zero memcpy@PLT / ERMS startup overhead on 256B-512B panels).
template <size_t kBytes>
GFNI_HOT_INLINE void matmul_pack_copy_fixed(uint8_t* CHEETAH_RESTRICT dst,
                                            const uint8_t* CHEETAH_RESTRICT src) noexcept {
    static_assert((kBytes % 128u) == 0u);
    for (size_t j = 0u; j < kBytes; j += 128u) {
        const __m256i v0 = vload(src + j + 0u);
        const __m256i v1 = vload(src + j + 32u);
        const __m256i v2 = vload(src + j + 64u);
        const __m256i v3 = vload(src + j + 96u);
        vstore(dst + j + 0u, v0);
        vstore(dst + j + 32u, v1);
        vstore(dst + j + 64u, v2);
        vstore(dst + j + 96u, v3);
    }
}

template <size_t kPackLen>
GFNI_HOT_INLINE void matmul_pack_copy(uint8_t* CHEETAH_RESTRICT dst,
                                      const uint8_t* CHEETAH_RESTRICT src,
                                      size_t len) noexcept {
    if (CHEETAH_LIKELY(len == kPackLen)) {
        matmul_pack_copy_fixed<kPackLen>(dst, src);
        return;
    }
    size_t j = 0u;
    for (; len - j >= 32u; j += 32u) {
        vstore(dst + j, vload(src + j));
    }
    if (j < len) {
        std::memcpy(dst + j, src + j, len - j);
    }
}

// Fast check for 4 KiB-aliased source row pitch (e.g., S = 64 KiB borrowed wire pointers).
GFNI_HOT_INLINE bool matmul_ptrs_4k_aliased(const uint8_t* p0, const uint8_t* p1) noexcept {
    return ((reinterpret_cast<uintptr_t>(p0) ^ reinterpret_cast<uintptr_t>(p1)) & uintptr_t{4095u}) == 0u;
}

GFNI_HOT_INLINE bool matmul_rows_4k_aliased(const uint8_t* const* srcs, uint32_t num_src) noexcept {
    if (num_src < 2u || !matmul_ptrs_4k_aliased(srcs[0], srcs[1])) return false;
    return (num_src < 4u) || matmul_ptrs_4k_aliased(srcs[1], srcs[2]);
}

GFNI_HOT_INLINE bool matmul_plane_rows_4k_aliased(ConstPlaneRows srcs, uint32_t num_src) noexcept {
    if (num_src < 2u) return false;
    const uint8_t* const p0 = loc_plane_row_ptr(srcs, 0u, 0u);
    const uint8_t* const p1 = loc_plane_row_ptr(srcs, 0u, 1u);
    if (!matmul_ptrs_4k_aliased(p0, p1)) return false;
    return (num_src < 4u) || matmul_ptrs_4k_aliased(p1, loc_plane_row_ptr(srcs, 0u, 2u));
}

template <uint32_t NR>
CHEETAH_NOINLINE void gfni_matmul_gf8_tile(uint8_t* const* dsts,
                                           const uint8_t* const* srcs,
                                           uint32_t nsrc,
                                           const uint8_t* mt,
                                           size_t sb,
                                           size_t len,
                                           bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u || NR == 4u || NR == 8u);
    size_t off = 0u;
    if constexpr (NR == 4u) {
        // 64B (full cache line) unroll: 8 acc YMMs + 2 src + 2 temps = 12 YMMs, halves broadcasts!
        for (; len - off >= 64u; off += 64u) {
            __m256i a0[4], a1[4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                a0[r] = acc ? vload(dsts[r] + sb + off) : _mm256_setzero_si256();
                a1[r] = acc ? vload(dsts[r] + sb + off + 32u) : _mm256_setzero_si256();
            }
            const uint8_t* mp = mt;
            for (uint32_t c = 0u; c < nsrc; ++c) {
                CHEETAH_ASM_KEEP("+r"(mp));
                const uint8_t* sp = srcs[c] + sb + off;
                const __m256i sv0 = vload(sp);
                const __m256i sv1 = vload(sp + 32u);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const __m256i vk = vbcast8(mp[r]);
                    a0[r] = vxor(a0[r], vgfmul(sv0, vk));
                    a1[r] = vxor(a1[r], vgfmul(sv1, vk));
                }
                mp += 4u;
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                vstore(dsts[r] + sb + off, a0[r]);
                vstore(dsts[r] + sb + off + 32u, a1[r]);
            }
        }
    }
    for (; len - off >= 32u; off += 32u) {
        __m256i a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? vload(dsts[r] + sb + off) : _mm256_setzero_si256();
        }
        const uint8_t* mp = mt;
        if constexpr (NR <= 4u) {
            uint32_t c = 0u;
            for (; nsrc - c >= 2u; c += 2u) {
                CHEETAH_ASM_KEEP("+r"(mp));
                const __m256i sv0 = vload(srcs[c + 0u] + sb + off);
                const __m256i sv1 = vload(srcs[c + 1u] + sb + off);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m256i p0 = vgfmul(sv0, vbcast8(mp[r]));
                    const __m256i p1 = vgfmul(sv1, vbcast8(mp[NR + r]));
                    a[r] = vxor(a[r], vxor(p0, p1));
                }
                mp += 2u * NR;
            }
            if (c < nsrc) {
                CHEETAH_ASM_KEEP("+r"(mp));
                const __m256i sv = vload(srcs[c] + sb + off);
                for (uint32_t r = 0u; r < NR; ++r) {
                    a[r] = vxor(a[r], vgfmul(sv, vbcast8(mp[r])));
                }
            }
        } else {
            for (uint32_t c = 0u; c < nsrc; ++c) {
                CHEETAH_ASM_KEEP("+r"(mp));
                const __m256i sv = vload(srcs[c] + sb + off);
                for (uint32_t r = 0u; r < NR; ++r) {
                    a[r] = vxor(a[r], vgfmul(sv, vbcast8(mp[r])));
                }
                mp += NR;
            }
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore(dsts[r] + sb + off, a[r]);
        }
    }
    if (len - off >= 16u) {
        __m128i a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? vload128(dsts[r] + sb + off) : _mm_setzero_si128();
        }
        const uint8_t* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            CHEETAH_ASM_KEEP("+r"(mp));
            const __m128i sv = vload128(srcs[c] + sb + off);
            for (uint32_t r = 0u; r < NR; ++r) {
                a[r] = vxor128(a[r], vgfmul128(sv, vbcast8_128(mp[r])));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore128(dsts[r] + sb + off, a[r]);
        }
        off += 16u;
    }
    const size_t rem = len - off;
    if (rem > 0u) {
        __m128i a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? matmul_load_tail16(dsts[r] + sb + off, rem) : _mm_setzero_si128();
        }
        const uint8_t* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            CHEETAH_ASM_KEEP("+r"(mp));
            const __m128i sv = matmul_load_tail16(srcs[c] + sb + off, rem);
            for (uint32_t r = 0u; r < NR; ++r) {
                a[r] = vxor128(a[r], vgfmul128(sv, vbcast8_128(mp[r])));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            matmul_store_tail16(dsts[r] + sb + off, a[r], rem);
        }
    }
}

// Conflict-free low-NR GF(2^8) sequential streaming (256B = 4 cache lines per source; 10 YMMs!).
CHEETAH_NOINLINE void gfni_matmul_gf8_m1_wide(uint8_t* CHEETAH_RESTRICT dst,
                                              const uint8_t* const* srcs,
                                              uint32_t num_src,
                                              const uint8_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    size_t off = byte_begin;
    for (; byte_end - off >= 256u; off += 256u) {
        __m256i a0 = accumulate ? vload(dst + off + 0u) : _mm256_setzero_si256();
        __m256i a1 = accumulate ? vload(dst + off + 32u) : _mm256_setzero_si256();
        __m256i a2 = accumulate ? vload(dst + off + 64u) : _mm256_setzero_si256();
        __m256i a3 = accumulate ? vload(dst + off + 96u) : _mm256_setzero_si256();
        __m256i a4 = accumulate ? vload(dst + off + 128u) : _mm256_setzero_si256();
        __m256i a5 = accumulate ? vload(dst + off + 160u) : _mm256_setzero_si256();
        __m256i a6 = accumulate ? vload(dst + off + 192u) : _mm256_setzero_si256();
        __m256i a7 = accumulate ? vload(dst + off + 224u) : _mm256_setzero_si256();
        for (uint32_t c = 0u; c < num_src; ++c) {
            const uint8_t w = mat_rm[c];
            if (w == 0u) continue;
            const uint8_t* sp = srcs[c] + off;
            if (w == 1u) {
                a0 = vxor(a0, vload(sp + 0u));
                a1 = vxor(a1, vload(sp + 32u));
                a2 = vxor(a2, vload(sp + 64u));
                a3 = vxor(a3, vload(sp + 96u));
                a4 = vxor(a4, vload(sp + 128u));
                a5 = vxor(a5, vload(sp + 160u));
                a6 = vxor(a6, vload(sp + 192u));
                a7 = vxor(a7, vload(sp + 224u));
            } else {
                const __m256i vk = vbcast8(w);
                a0 = vxor(a0, vgfmul(vload(sp + 0u), vk));
                a1 = vxor(a1, vgfmul(vload(sp + 32u), vk));
                a2 = vxor(a2, vgfmul(vload(sp + 64u), vk));
                a3 = vxor(a3, vgfmul(vload(sp + 96u), vk));
                a4 = vxor(a4, vgfmul(vload(sp + 128u), vk));
                a5 = vxor(a5, vgfmul(vload(sp + 160u), vk));
                a6 = vxor(a6, vgfmul(vload(sp + 192u), vk));
                a7 = vxor(a7, vgfmul(vload(sp + 224u), vk));
            }
        }
        vstore(dst + off + 0u, a0);
        vstore(dst + off + 32u, a1);
        vstore(dst + off + 64u, a2);
        vstore(dst + off + 96u, a3);
        vstore(dst + off + 128u, a4);
        vstore(dst + off + 160u, a5);
        vstore(dst + off + 192u, a6);
        vstore(dst + off + 224u, a7);
    }
    if (off < byte_end) {
        uint8_t* dp[1] = {dst};
        constexpr uint32_t kSrcBatch = 32u;
        uint8_t mt[kSrcBatch];
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
            for (uint32_t c = 0u; c < cn; ++c) mt[c] = mat_rm[cb + c];
            gfni_matmul_gf8_tile<1u>(dp, srcs + cb, cn, mt, off, byte_end - off,
                                     accumulate || (cb > 0u));
            cb += cn;
        }
    }
}

// Conflict-free NR == 2 GF(2^8) sequential streaming (128B = 2 cache lines per source; 11 YMMs!).
CHEETAH_NOINLINE void gfni_matmul_gf8_m2_wide(uint8_t* CHEETAH_RESTRICT d0,
                                              uint8_t* CHEETAH_RESTRICT d1,
                                              const uint8_t* const* srcs,
                                              uint32_t num_src,
                                              const uint8_t* mat_r0,
                                              const uint8_t* mat_r1,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    size_t off = byte_begin;
    for (; byte_end - off >= 128u; off += 128u) {
        __m256i a0 = accumulate ? vload(d0 + off + 0u) : _mm256_setzero_si256();
        __m256i a1 = accumulate ? vload(d0 + off + 32u) : _mm256_setzero_si256();
        __m256i a2 = accumulate ? vload(d0 + off + 64u) : _mm256_setzero_si256();
        __m256i a3 = accumulate ? vload(d0 + off + 96u) : _mm256_setzero_si256();
        __m256i b0 = accumulate ? vload(d1 + off + 0u) : _mm256_setzero_si256();
        __m256i b1 = accumulate ? vload(d1 + off + 32u) : _mm256_setzero_si256();
        __m256i b2 = accumulate ? vload(d1 + off + 64u) : _mm256_setzero_si256();
        __m256i b3 = accumulate ? vload(d1 + off + 96u) : _mm256_setzero_si256();
        for (uint32_t c = 0u; c < num_src; ++c) {
            const uint8_t w0 = mat_r0[c];
            const uint8_t w1 = mat_r1[c];
            if ((w0 | w1) == 0u) continue;
            const uint8_t* sp = srcs[c] + off;
            const __m256i vk0 = vbcast8(w0);
            const __m256i vk1 = vbcast8(w1);
            const __m256i s0 = vload(sp + 0u);
            a0 = vxor(a0, vgfmul(s0, vk0));
            b0 = vxor(b0, vgfmul(s0, vk1));
            const __m256i s1 = vload(sp + 32u);
            a1 = vxor(a1, vgfmul(s1, vk0));
            b1 = vxor(b1, vgfmul(s1, vk1));
            const __m256i s2 = vload(sp + 64u);
            a2 = vxor(a2, vgfmul(s2, vk0));
            b2 = vxor(b2, vgfmul(s2, vk1));
            const __m256i s3 = vload(sp + 96u);
            a3 = vxor(a3, vgfmul(s3, vk0));
            b3 = vxor(b3, vgfmul(s3, vk1));
        }
        vstore(d0 + off + 0u, a0);
        vstore(d0 + off + 32u, a1);
        vstore(d0 + off + 64u, a2);
        vstore(d0 + off + 96u, a3);
        vstore(d1 + off + 0u, b0);
        vstore(d1 + off + 32u, b1);
        vstore(d1 + off + 64u, b2);
        vstore(d1 + off + 96u, b3);
    }
    if (off < byte_end) {
        uint8_t* dp[2] = {d0, d1};
        constexpr uint32_t kSrcBatch = 32u;
        uint8_t mt[kSrcBatch * 2u];
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c * 2u + 0u] = mat_r0[cb + c];
                mt[c * 2u + 1u] = mat_r1[cb + c];
            }
            gfni_matmul_gf8_tile<2u>(dp, srcs + cb, cn, mt, off, byte_end - off,
                                     accumulate || (cb > 0u));
            cb += cn;
        }
    }
}

// Conflict-free L1d micro-panel packed GF(2^8) matmul for 4 KiB-aliased large-width streams.
// Macro-slabbed (4 KiB) for L2-resident dst across arbitrary K, with mt hoisted outside micro-panels
// (<= 11 KiB stack, zero L1d set conflicts via 576B = 9*64B odd packing stride).
CHEETAH_NOINLINE void gfni_matmul_gf8_packed(uint8_t* const* dsts,
                                             uint32_t num_dst,
                                             const uint8_t* const* srcs,
                                             uint32_t num_src,
                                             const uint8_t* mat_rm,
                                             size_t byte_begin,
                                             size_t byte_end,
                                             bool accumulate) noexcept {
    constexpr uint32_t kBatch = 16u;
    constexpr uint32_t kDstBlk = 32u;
    constexpr size_t kPackLen = 512u;
    constexpr size_t kPackStride = 576u;  // 9 * 64B: coprime to 64-set L1d -> zero set conflicts
    constexpr size_t kMacroSlab = 4096u;
    alignas(64) uint8_t spack[kBatch][kPackStride];
    const uint8_t* sp_ptrs[kBatch];
    uint8_t mt[kDstBlk * kBatch];
    uint8_t* dp_off[8];
    for (uint32_t c = 0u; c < kBatch; ++c) sp_ptrs[c] = spack[c];

    for (uint32_t r_blk = 0u; r_blk < num_dst;) {
        const uint32_t r_end = r_blk + min_u32(kDstBlk, num_dst - r_blk);
        for (size_t sb_m = byte_begin; sb_m < byte_end;) {
            const size_t sb_m_end = sb_m + min_sz(kMacroSlab, byte_end - sb_m);
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t cn = min_u32(kBatch, num_src - cb);
                const bool acc = accumulate || (cb > 0u);
                // Precompute transposed mt ONCE for [r_blk, r_end) x [cb, cb + cn).
                uint32_t m_off = 0u;
                uint32_t r = r_blk;
                while (r_end - r >= 8u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            mt[m_off + c * 8u + k] =
                                mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                        }
                    }
                    m_off += cn * 8u;
                    r += 8u;
                }
                while (r_end - r >= 4u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            mt[m_off + c * 4u + k] =
                                mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                        }
                    }
                    m_off += cn * 4u;
                    r += 4u;
                }
                while (r_end - r >= 2u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c * 2u + 0u] =
                            mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c];
                        mt[m_off + c * 2u + 1u] =
                            mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c];
                    }
                    m_off += cn * 2u;
                    r += 2u;
                }
                if (r < r_end) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c] = mat_rm[static_cast<size_t>(r) * num_src + cb + c];
                    }
                }
                for (size_t sb = sb_m; sb < sb_m_end;) {
                    const size_t len = min_sz(kPackLen, sb_m_end - sb);
                    for (uint32_t c = 0u; c < cn; ++c) {
                        matmul_pack_copy<kPackLen>(spack[c], srcs[cb + c] + sb, len);
                    }
                    m_off = 0u;
                    r = r_blk;
                    while (r_end - r >= 8u) {
                        for (uint32_t k = 0u; k < 8u; ++k) dp_off[k] = dsts[r + k] + sb;
                        gfni_matmul_gf8_tile<8u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                        m_off += cn * 8u;
                        r += 8u;
                    }
                    while (r_end - r >= 4u) {
                        for (uint32_t k = 0u; k < 4u; ++k) dp_off[k] = dsts[r + k] + sb;
                        gfni_matmul_gf8_tile<4u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                        m_off += cn * 4u;
                        r += 4u;
                    }
                    while (r_end - r >= 2u) {
                        dp_off[0] = dsts[r + 0u] + sb;
                        dp_off[1] = dsts[r + 1u] + sb;
                        gfni_matmul_gf8_tile<2u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                        m_off += cn * 2u;
                        r += 2u;
                    }
                    if (r < r_end) {
                        dp_off[0] = dsts[r] + sb;
                        gfni_matmul_gf8_tile<1u>(dp_off, sp_ptrs, cn, mt + m_off, 0u, len, acc);
                    }
                    sb += len;
                }
                cb += cn;
            }
            sb_m = sb_m_end;
        }
        r_blk = r_end;
    }
}

void gfni_matmul_gf8(uint8_t* const* dsts,
                     uint32_t num_dst,
                     const uint8_t* const* srcs,
                     uint32_t num_src,
                     const uint8_t* mat_rm,
                     size_t byte_begin,
                     size_t byte_end,
                     bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
    const size_t total = byte_end - byte_begin;
    if (num_src == 0u) {
        if (!accumulate) {
            for (uint32_t r = 0u; r < num_dst; ++r) std::memset(dsts[r] + byte_begin, 0, total);
        }
        return;
    }
    if (num_dst == 1u && total >= 256u) {
        gfni_matmul_gf8_m1_wide(dsts[0], srcs, num_src, mat_rm, byte_begin, byte_end, accumulate);
        return;
    }
    if (num_dst == 2u && total >= 128u) {
        gfni_matmul_gf8_m2_wide(dsts[0], dsts[1], srcs, num_src, mat_rm, mat_rm + num_src,
                                byte_begin, byte_end, accumulate);
        return;
    }
    if (num_dst >= 4u && num_src >= 8u && total >= 4096u &&
        matmul_rows_4k_aliased(srcs, num_src)) {
        gfni_matmul_gf8_packed(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end,
                               accumulate);
        return;
    }
    constexpr uint32_t kSrcBatch = 32u;
    constexpr size_t kSlab = 4096u;
    uint8_t mt[kSrcBatch * 8u];
    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
        const bool acc = accumulate || (cb > 0u);
        uint32_t r = 0u;
        while (num_dst - r >= 8u) {
            for (uint32_t c = 0u; c < cn; ++c) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    mt[c * 8u + k] = mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                }
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<8u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
            r += 8u;
        }
        while (num_dst - r >= 4u) {
            for (uint32_t c = 0u; c < cn; ++c) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    mt[c * 4u + k] = mat_rm[static_cast<size_t>(r + k) * num_src + cb + c];
                }
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<4u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
            r += 4u;
        }
        while (num_dst - r >= 2u) {
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c * 2u + 0u] = mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c];
                mt[c * 2u + 1u] = mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c];
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<2u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
            r += 2u;
        }
        if (r < num_dst) {
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c] = mat_rm[static_cast<size_t>(r) * num_src + cb + c];
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                gfni_matmul_gf8_tile<1u>(dsts + r, srcs + cb, cn, mt, sb, len, acc);
                sb += len;
            }
        }
        cb += cn;
    }
}

template <uint32_t NR>
CHEETAH_NOINLINE void gfni_matmul_gf16_tile(uint8_t* const* d0,
                                            uint8_t* const* d1,
                                            const uint8_t* const* s0,
                                            const uint8_t* const* s1,
                                            uint32_t nsrc,
                                            const LocTw16* mt,
                                            size_t len,
                                            bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u || NR == 4u);
    size_t off = 0u;
    if constexpr (NR == 2u) {
        // 64B (full cache line per plane) single-load NR=2 unroll:
        // 8 acc + 3 src/vx + 3 temp = 14 YMMs -> 0 spills on GCC & Clang, 0 half-line 4K eviction!
        for (; len - off >= 64u; off += 64u) {
            __m256i al0a = acc ? vload(d0[0] + off + 0u) : _mm256_setzero_si256();
            __m256i ah0a = acc ? vload(d1[0] + off + 0u) : _mm256_setzero_si256();
            __m256i al0b = acc ? vload(d0[0] + off + 32u) : _mm256_setzero_si256();
            __m256i ah0b = acc ? vload(d1[0] + off + 32u) : _mm256_setzero_si256();
            __m256i al1a = acc ? vload(d0[1] + off + 0u) : _mm256_setzero_si256();
            __m256i ah1a = acc ? vload(d1[1] + off + 0u) : _mm256_setzero_si256();
            __m256i al1b = acc ? vload(d0[1] + off + 32u) : _mm256_setzero_si256();
            __m256i ah1b = acc ? vload(d1[1] + off + 32u) : _mm256_setzero_si256();
            const LocTw16* mp = mt;
            for (uint32_t c = 0u; c < nsrc; ++c) {
                CHEETAH_ASM_KEEP("+r"(mp));
                const uint8_t* const p0 = s0[c] + off;
                const uint8_t* const p1 = s1[c] + off;
                {
                    const __m256i v0 = vload(p0 + 0u);
                    const __m256i v1 = vload(p1 + 0u);
                    const __m256i vx = vxor(v0, v1);
                    const __m256i p0_0 = vgfmul(v0, vbcast8(mp[0].k0));
                    al0a = vxor(al0a, vxor(p0_0, vgfmul(v1, vbcast8(mp[0].k1))));
                    ah0a = vxor(ah0a, vxor(p0_0, vgfmul(vx, vbcast8(mp[0].k2))));
                    const __m256i p0_1 = vgfmul(v0, vbcast8(mp[1].k0));
                    al1a = vxor(al1a, vxor(p0_1, vgfmul(v1, vbcast8(mp[1].k1))));
                    ah1a = vxor(ah1a, vxor(p0_1, vgfmul(vx, vbcast8(mp[1].k2))));
                }
                {
                    const __m256i v0 = vload(p0 + 32u);
                    const __m256i v1 = vload(p1 + 32u);
                    const __m256i vx = vxor(v0, v1);
                    const __m256i p0_0 = vgfmul(v0, vbcast8(mp[0].k0));
                    al0b = vxor(al0b, vxor(p0_0, vgfmul(v1, vbcast8(mp[0].k1))));
                    ah0b = vxor(ah0b, vxor(p0_0, vgfmul(vx, vbcast8(mp[0].k2))));
                    const __m256i p0_1 = vgfmul(v0, vbcast8(mp[1].k0));
                    al1b = vxor(al1b, vxor(p0_1, vgfmul(v1, vbcast8(mp[1].k1))));
                    ah1b = vxor(ah1b, vxor(p0_1, vgfmul(vx, vbcast8(mp[1].k2))));
                }
                mp += 2u;
            }
            vstore(d0[0] + off + 0u, al0a);
            vstore(d1[0] + off + 0u, ah0a);
            vstore(d0[0] + off + 32u, al0b);
            vstore(d1[0] + off + 32u, ah0b);
            vstore(d0[1] + off + 0u, al1a);
            vstore(d1[1] + off + 0u, ah1a);
            vstore(d0[1] + off + 32u, al1b);
            vstore(d1[1] + off + 32u, ah1b);
        }
    }
    for (; len - off >= 32u; off += 32u) {
        __m256i al[NR];
        __m256i ah[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            if (acc) {
                al[r] = vload(d0[r] + off);
                ah[r] = vload(d1[r] + off);
            } else {
                al[r] = _mm256_setzero_si256();
                ah[r] = _mm256_setzero_si256();
            }
        }
        const LocTw16* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            CHEETAH_ASM_KEEP("+r"(mp));
            const __m256i v0 = vload(s0[c] + off);
            const __m256i v1 = vload(s1[c] + off);
            const __m256i vx = vxor(v0, v1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m256i p0 = vgfmul(v0, vbcast8(mp[r].k0));
                al[r] = vxor(al[r], vxor(p0, vgfmul(v1, vbcast8(mp[r].k1))));
                ah[r] = vxor(ah[r], vxor(p0, vgfmul(vx, vbcast8(mp[r].k2))));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore(d0[r] + off, al[r]);
            vstore(d1[r] + off, ah[r]);
        }
    }
    if (len - off >= 16u) {
        __m128i al[NR];
        __m128i ah[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            if (acc) {
                al[r] = vload128(d0[r] + off);
                ah[r] = vload128(d1[r] + off);
            } else {
                al[r] = _mm_setzero_si128();
                ah[r] = _mm_setzero_si128();
            }
        }
        const LocTw16* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            CHEETAH_ASM_KEEP("+r"(mp));
            const __m128i v0 = vload128(s0[c] + off);
            const __m128i v1 = vload128(s1[c] + off);
            const __m128i vx = vxor128(v0, v1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m128i p0 = vgfmul128(v0, vbcast8_128(mp[r].k0));
                al[r] = vxor128(al[r], vxor128(p0, vgfmul128(v1, vbcast8_128(mp[r].k1))));
                ah[r] = vxor128(ah[r], vxor128(p0, vgfmul128(vx, vbcast8_128(mp[r].k2))));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore128(d0[r] + off, al[r]);
            vstore128(d1[r] + off, ah[r]);
        }
        off += 16u;
    }
    const size_t rem = len - off;
    if (rem > 0u) {
        __m128i al[NR];
        __m128i ah[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            if (acc) {
                al[r] = matmul_load_tail16(d0[r] + off, rem);
                ah[r] = matmul_load_tail16(d1[r] + off, rem);
            } else {
                al[r] = _mm_setzero_si128();
                ah[r] = _mm_setzero_si128();
            }
        }
        const LocTw16* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            CHEETAH_ASM_KEEP("+r"(mp));
            const __m128i v0 = matmul_load_tail16(s0[c] + off, rem);
            const __m128i v1 = matmul_load_tail16(s1[c] + off, rem);
            const __m128i vx = vxor128(v0, v1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m128i p0 = vgfmul128(v0, vbcast8_128(mp[r].k0));
                al[r] = vxor128(al[r], vxor128(p0, vgfmul128(v1, vbcast8_128(mp[r].k1))));
                ah[r] = vxor128(ah[r], vxor128(p0, vgfmul128(vx, vbcast8_128(mp[r].k2))));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            matmul_store_tail16(d0[r] + off, al[r], rem);
            matmul_store_tail16(d1[r] + off, ah[r], rem);
        }
    }
}

// Track W-5 +K: single-row register-resident 2-way ILP GF(2^16) matmul for len in {32, 64}.
// Preserves non-aliasing dst != src, arbitrary num_src (no kSrcBatch reload/cap), split & strided PlaneRows.
CHEETAH_NOINLINE void gfni_matmul_gf16_m1_32(uint8_t* CHEETAH_RESTRICT d0,
                                             uint8_t* CHEETAH_RESTRICT d1,
                                             ConstPlaneRows srcs,
                                             uint32_t num_src,
                                             const uint16_t* mat_rm,
                                             size_t byte_begin,
                                             bool accumulate) noexcept {
    __m256i al0 = accumulate ? vload(d0) : _mm256_setzero_si256();
    __m256i ah0 = accumulate ? vload(d1) : _mm256_setzero_si256();
    __m256i al1 = _mm256_setzero_si256();
    __m256i ah1 = _mm256_setzero_si256();
    const uint8_t* const alpha_tbl = kLocAlphaMul.v;
    uint32_t c = 0u;
    for (; num_src - c >= 2u; c += 2u) {
        const uint16_t w_a = mat_rm[c];
        const uint16_t w_b = mat_rm[c + 1u];
        const uint8_t ka0 = loc_gf16_lo(w_a);
        const uint8_t wa1 = loc_gf16_hi(w_a);
        const uint8_t ka1 = alpha_tbl[wa1];
        const uint8_t ka2 = static_cast<uint8_t>(ka0 ^ wa1);
        const uint8_t kb0 = loc_gf16_lo(w_b);
        const uint8_t wb1 = loc_gf16_hi(w_b);
        const uint8_t kb1 = alpha_tbl[wb1];
        const uint8_t kb2 = static_cast<uint8_t>(kb0 ^ wb1);
        const __m256i va0 = vload(loc_plane_row_ptr(srcs, 0u, c) + byte_begin);
        const __m256i va1 = vload(loc_plane_row_ptr(srcs, 1u, c) + byte_begin);
        const __m256i vb0 = vload(loc_plane_row_ptr(srcs, 0u, c + 1u) + byte_begin);
        const __m256i vb1 = vload(loc_plane_row_ptr(srcs, 1u, c + 1u) + byte_begin);
        const __m256i pa0 = vgfmul(va0, vbcast8(ka0));
        const __m256i pb0 = vgfmul(vb0, vbcast8(kb0));
        al0 = vxor(al0, vxor(pa0, vgfmul(va1, vbcast8(ka1))));
        ah0 = vxor(ah0, vxor(pa0, vgfmul(vxor(va0, va1), vbcast8(ka2))));
        al1 = vxor(al1, vxor(pb0, vgfmul(vb1, vbcast8(kb1))));
        ah1 = vxor(ah1, vxor(pb0, vgfmul(vxor(vb0, vb1), vbcast8(kb2))));
    }
    al0 = vxor(al0, al1);
    ah0 = vxor(ah0, ah1);
    if (c < num_src) {
        const uint16_t w_a = mat_rm[c];
        const uint8_t ka0 = loc_gf16_lo(w_a);
        const uint8_t wa1 = loc_gf16_hi(w_a);
        const uint8_t ka1 = alpha_tbl[wa1];
        const uint8_t ka2 = static_cast<uint8_t>(ka0 ^ wa1);
        const __m256i va0 = vload(loc_plane_row_ptr(srcs, 0u, c) + byte_begin);
        const __m256i va1 = vload(loc_plane_row_ptr(srcs, 1u, c) + byte_begin);
        const __m256i pa0 = vgfmul(va0, vbcast8(ka0));
        al0 = vxor(al0, vxor(pa0, vgfmul(va1, vbcast8(ka1))));
        ah0 = vxor(ah0, vxor(pa0, vgfmul(vxor(va0, va1), vbcast8(ka2))));
    }
    vstore(d0, al0);
    vstore(d1, ah0);
}

CHEETAH_NOINLINE void gfni_matmul_gf16_m1_64(uint8_t* CHEETAH_RESTRICT d0,
                                             uint8_t* CHEETAH_RESTRICT d1,
                                             ConstPlaneRows srcs,
                                             uint32_t num_src,
                                             const uint16_t* mat_rm,
                                             size_t byte_begin,
                                             bool accumulate) noexcept {
    __m256i al0 = accumulate ? vload(d0) : _mm256_setzero_si256();
    __m256i ah0 = accumulate ? vload(d1) : _mm256_setzero_si256();
    __m256i al1 = accumulate ? vload(d0 + 32u) : _mm256_setzero_si256();
    __m256i ah1 = accumulate ? vload(d1 + 32u) : _mm256_setzero_si256();
    const uint8_t* const alpha_tbl = kLocAlphaMul.v;
    for (uint32_t c = 0u; c < num_src; ++c) {
        const uint16_t w = mat_rm[c];
        if (w == 0u) continue;
        const uint8_t k0 = loc_gf16_lo(w);
        const uint8_t w1 = loc_gf16_hi(w);
        const uint8_t* const p0 = loc_plane_row_ptr(srcs, 0u, c) + byte_begin;
        const uint8_t* const p1 = loc_plane_row_ptr(srcs, 1u, c) + byte_begin;
        const __m256i v0_a = vload(p0);
        const __m256i v1_a = vload(p1);
        const __m256i v0_b = vload(p0 + 32u);
        const __m256i v1_b = vload(p1 + 32u);
        const __m256i vk0 = vbcast8(k0);
        const __m256i vk1 = vbcast8(alpha_tbl[w1]);
        const __m256i vk2 = vbcast8(static_cast<uint8_t>(k0 ^ w1));
        const __m256i p0_a = vgfmul(v0_a, vk0);
        const __m256i p0_b = vgfmul(v0_b, vk0);
        al0 = vxor(al0, vxor(p0_a, vgfmul(v1_a, vk1)));
        ah0 = vxor(ah0, vxor(p0_a, vgfmul(vxor(v0_a, v1_a), vk2)));
        al1 = vxor(al1, vxor(p0_b, vgfmul(v1_b, vk1)));
        ah1 = vxor(ah1, vxor(p0_b, vgfmul(vxor(v0_b, v1_b), vk2)));
    }
    vstore(d0, al0);
    vstore(d1, ah0);
    vstore(d0 + 32u, al1);
    vstore(d1 + 32u, ah1);
}

// Conflict-free NR == 1 GF(2^16) sequential streaming: 4 consecutive 32B vectors = 128B (2 cache
// lines/plane) per source; 8 acc + 3 vk + 3 temp = 14 YMMs -> 0 spills, 4x fewer broadcasts!
CHEETAH_NOINLINE void gfni_matmul_gf16_m1_wide(uint8_t* CHEETAH_RESTRICT d0,
                                               uint8_t* CHEETAH_RESTRICT d1,
                                               ConstPlaneRows srcs,
                                               uint32_t num_src,
                                               const uint16_t* mat_rm,
                                               size_t byte_begin,
                                               size_t byte_end,
                                               bool accumulate) noexcept {
    const uint8_t* const alpha_tbl = kLocAlphaMul.v;
    size_t off = byte_begin;
    for (; byte_end - off >= 128u; off += 128u) {
        __m256i al0 = accumulate ? vload(d0 + off + 0u) : _mm256_setzero_si256();
        __m256i ah0 = accumulate ? vload(d1 + off + 0u) : _mm256_setzero_si256();
        __m256i al1 = accumulate ? vload(d0 + off + 32u) : _mm256_setzero_si256();
        __m256i ah1 = accumulate ? vload(d1 + off + 32u) : _mm256_setzero_si256();
        __m256i al2 = accumulate ? vload(d0 + off + 64u) : _mm256_setzero_si256();
        __m256i ah2 = accumulate ? vload(d1 + off + 64u) : _mm256_setzero_si256();
        __m256i al3 = accumulate ? vload(d0 + off + 96u) : _mm256_setzero_si256();
        __m256i ah3 = accumulate ? vload(d1 + off + 96u) : _mm256_setzero_si256();
        for (uint32_t c = 0u; c < num_src; ++c) {
            const uint16_t w = mat_rm[c];
            if (w == 0u) continue;
            const uint8_t k0 = loc_gf16_lo(w);
            const uint8_t w1 = loc_gf16_hi(w);
            const uint8_t* const p0 = loc_plane_row_ptr(srcs, 0u, c) + off;
            const uint8_t* const p1 = loc_plane_row_ptr(srcs, 1u, c) + off;
            const __m256i vk0 = vbcast8(k0);
            const __m256i vk1 = vbcast8(alpha_tbl[w1]);
            const __m256i vk2 = vbcast8(static_cast<uint8_t>(k0 ^ w1));
            {
                const __m256i v0 = vload(p0 + 0u);
                const __m256i v1 = vload(p1 + 0u);
                const __m256i m0 = vgfmul(v0, vk0);
                al0 = vxor(al0, vxor(m0, vgfmul(v1, vk1)));
                ah0 = vxor(ah0, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
            {
                const __m256i v0 = vload(p0 + 32u);
                const __m256i v1 = vload(p1 + 32u);
                const __m256i m0 = vgfmul(v0, vk0);
                al1 = vxor(al1, vxor(m0, vgfmul(v1, vk1)));
                ah1 = vxor(ah1, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
            {
                const __m256i v0 = vload(p0 + 64u);
                const __m256i v1 = vload(p1 + 64u);
                const __m256i m0 = vgfmul(v0, vk0);
                al2 = vxor(al2, vxor(m0, vgfmul(v1, vk1)));
                ah2 = vxor(ah2, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
            {
                const __m256i v0 = vload(p0 + 96u);
                const __m256i v1 = vload(p1 + 96u);
                const __m256i m0 = vgfmul(v0, vk0);
                al3 = vxor(al3, vxor(m0, vgfmul(v1, vk1)));
                ah3 = vxor(ah3, vxor(m0, vgfmul(vxor(v0, v1), vk2)));
            }
        }
        vstore(d0 + off + 0u, al0);
        vstore(d1 + off + 0u, ah0);
        vstore(d0 + off + 32u, al1);
        vstore(d1 + off + 32u, ah1);
        vstore(d0 + off + 64u, al2);
        vstore(d1 + off + 64u, ah2);
        vstore(d0 + off + 96u, al3);
        vstore(d1 + off + 96u, ah3);
    }
    if (off < byte_end) {
        constexpr uint32_t kSrcBatch = 32u;
        LocTw16 mt[kSrcBatch];
        const uint8_t* sp0[kSrcBatch];
        const uint8_t* sp1[kSrcBatch];
        uint8_t* dp0[1] = {d0 + off};
        uint8_t* dp1[1] = {d1 + off};
        for (uint32_t cb = 0u; cb < num_src;) {
            const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
            for (uint32_t c = 0u; c < cn; ++c) {
                sp0[c] = loc_plane_row_ptr(srcs, 0u, cb + c) + off;
                sp1[c] = loc_plane_row_ptr(srcs, 1u, cb + c) + off;
                mt[c] = loc_make_tw16(mat_rm[cb + c]);
            }
            gfni_matmul_gf16_tile<1u>(dp0, dp1, sp0, sp1, cn, mt, byte_end - off,
                                      accumulate || (cb > 0u));
            cb += cn;
        }
    }
}

// Conflict-free L1d micro-panel packed GF(2^16) matmul for 4 KiB-aliased large-width streams.
// Macro-slabbed (4 KiB) for L2-resident dst across arbitrary K, with LocTw16 mt hoisted outside
// micro-panels (<= 13 KiB stack, zero L1d set conflicts via 320B = 5*64B odd packing stride).
CHEETAH_NOINLINE void gfni_matmul_gf16_packed(PlaneRows dsts,
                                              uint32_t num_dst,
                                              ConstPlaneRows srcs,
                                              uint32_t num_src,
                                              const uint16_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    constexpr uint32_t kBatch = 16u;
    constexpr uint32_t kDstBlk = 32u;
    constexpr size_t kPackLen = 256u;
    constexpr size_t kPackStride = 320u;  // 5 * 64B: coprime to 64-set L1d -> zero set conflicts
    constexpr size_t kMacroSlab = 4096u;
    alignas(64) uint8_t spack[2][kBatch][kPackStride];
    const uint8_t* sp0[kBatch];
    const uint8_t* sp1[kBatch];
    const uint8_t* sp0_base[kBatch];
    const uint8_t* sp1_base[kBatch];
    uint8_t* dp0[4];
    uint8_t* dp1[4];
    LocTw16 mt[kDstBlk * kBatch];
    for (uint32_t c = 0u; c < kBatch; ++c) {
        sp0[c] = spack[0][c];
        sp1[c] = spack[1][c];
    }

    for (uint32_t r_blk = 0u; r_blk < num_dst;) {
        const uint32_t r_end = r_blk + min_u32(kDstBlk, num_dst - r_blk);
        for (size_t sb_m = byte_begin; sb_m < byte_end;) {
            const size_t sb_m_end = sb_m + min_sz(kMacroSlab, byte_end - sb_m);
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t cn = min_u32(kBatch, num_src - cb);
                const bool acc = accumulate || (cb > 0u);
                for (uint32_t c = 0u; c < cn; ++c) {
                    sp0_base[c] = loc_plane_row_ptr(srcs, 0u, cb + c);
                    sp1_base[c] = loc_plane_row_ptr(srcs, 1u, cb + c);
                }
                // Precompute LocTw16 mt ONCE per (r_blk, sb_m, cb) instead of every 256B!
                uint32_t m_off = 0u;
                uint32_t r = r_blk;
                while (r_end - r >= 4u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            mt[m_off + c * 4u + k] = loc_make_tw16(
                                mat_rm[static_cast<size_t>(r + k) * num_src + cb + c]);
                        }
                    }
                    m_off += cn * 4u;
                    r += 4u;
                }
                while (r_end - r >= 2u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c * 2u + 0u] = loc_make_tw16(
                            mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c]);
                        mt[m_off + c * 2u + 1u] = loc_make_tw16(
                            mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c]);
                    }
                    m_off += cn * 2u;
                    r += 2u;
                }
                if (r < r_end) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c] =
                            loc_make_tw16(mat_rm[static_cast<size_t>(r) * num_src + cb + c]);
                    }
                }
                for (size_t sb = sb_m; sb < sb_m_end;) {
                    const size_t len = min_sz(kPackLen, sb_m_end - sb);
                    for (uint32_t c = 0u; c < cn; ++c) {
                        matmul_pack_copy<kPackLen>(spack[0][c], sp0_base[c] + sb, len);
                        matmul_pack_copy<kPackLen>(spack[1][c], sp1_base[c] + sb, len);
                    }
                    m_off = 0u;
                    r = r_blk;
                    while (r_end - r >= 4u) {
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            dp0[k] = loc_plane_row_ptr(dsts, 0u, r + k) + sb;
                            dp1[k] = loc_plane_row_ptr(dsts, 1u, r + k) + sb;
                        }
                        gfni_matmul_gf16_tile<4u>(dp0, dp1, sp0, sp1, cn, mt + m_off, len, acc);
                        m_off += cn * 4u;
                        r += 4u;
                    }
                    while (r_end - r >= 2u) {
                        for (uint32_t k = 0u; k < 2u; ++k) {
                            dp0[k] = loc_plane_row_ptr(dsts, 0u, r + k) + sb;
                            dp1[k] = loc_plane_row_ptr(dsts, 1u, r + k) + sb;
                        }
                        gfni_matmul_gf16_tile<2u>(dp0, dp1, sp0, sp1, cn, mt + m_off, len, acc);
                        m_off += cn * 2u;
                        r += 2u;
                    }
                    if (r < r_end) {
                        dp0[0] = loc_plane_row_ptr(dsts, 0u, r) + sb;
                        dp1[0] = loc_plane_row_ptr(dsts, 1u, r) + sb;
                        gfni_matmul_gf16_tile<1u>(dp0, dp1, sp0, sp1, cn, mt + m_off, len, acc);
                    }
                    sb += len;
                }
                cb += cn;
            }
            sb_m = sb_m_end;
        }
        r_blk = r_end;
    }
}

CHEETAH_NOINLINE void gfni_matmul_gf16_direct(PlaneRows dsts,
                                              uint32_t num_dst,
                                              ConstPlaneRows srcs,
                                              uint32_t num_src,
                                              const uint16_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    constexpr uint32_t kSrcBatch = 32u;
    constexpr size_t kSlab = 4096u;
    LocTw16 mt[kSrcBatch * 4u];
    const uint8_t* sp0_base[kSrcBatch];
    const uint8_t* sp1_base[kSrcBatch];
    const uint8_t* sp0[kSrcBatch];
    const uint8_t* sp1[kSrcBatch];
    uint8_t* dp0_base[4];
    uint8_t* dp1_base[4];
    uint8_t* dp0[4];
    uint8_t* dp1[4];

    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
        const bool acc = accumulate || (cb > 0u);
        for (uint32_t c = 0u; c < cn; ++c) {
            sp0_base[c] = loc_plane_row_ptr(srcs, 0u, cb + c);
            sp1_base[c] = loc_plane_row_ptr(srcs, 1u, cb + c);
        }
        uint32_t r = 0u;
        while (num_dst - r >= 4u) {
            for (uint32_t k = 0u; k < 4u; ++k) {
                dp0_base[k] = loc_plane_row_ptr(dsts, 0u, r + k);
                dp1_base[k] = loc_plane_row_ptr(dsts, 1u, r + k);
            }
            for (uint32_t c = 0u; c < cn; ++c) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    mt[c * 4u + k] =
                        loc_make_tw16(mat_rm[static_cast<size_t>(r + k) * num_src + cb + c]);
                }
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) { sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb; }
                for (uint32_t k = 0u; k < 4u; ++k) { dp0[k] = dp0_base[k] + sb; dp1[k] = dp1_base[k] + sb; }
                gfni_matmul_gf16_tile<4u>(dp0, dp1, sp0, sp1, cn, mt, len, acc);
                sb += len;
            }
            r += 4u;
        }
        while (num_dst - r >= 2u) {
            for (uint32_t k = 0u; k < 2u; ++k) {
                dp0_base[k] = loc_plane_row_ptr(dsts, 0u, r + k);
                dp1_base[k] = loc_plane_row_ptr(dsts, 1u, r + k);
            }
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c * 2u + 0u] =
                    loc_make_tw16(mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c]);
                mt[c * 2u + 1u] =
                    loc_make_tw16(mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c]);
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) { sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb; }
                for (uint32_t k = 0u; k < 2u; ++k) { dp0[k] = dp0_base[k] + sb; dp1[k] = dp1_base[k] + sb; }
                gfni_matmul_gf16_tile<2u>(dp0, dp1, sp0, sp1, cn, mt, len, acc);
                sb += len;
            }
            r += 2u;
        }
        if (r < num_dst) {
            dp0_base[0] = loc_plane_row_ptr(dsts, 0u, r);
            dp1_base[0] = loc_plane_row_ptr(dsts, 1u, r);
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c] = loc_make_tw16(mat_rm[static_cast<size_t>(r) * num_src + cb + c]);
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) { sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb; }
                dp0[0] = dp0_base[0] + sb;
                dp1[0] = dp1_base[0] + sb;
                gfni_matmul_gf16_tile<1u>(dp0, dp1, sp0, sp1, cn, mt, len, acc);
                sb += len;
            }
        }
        cb += cn;
    }
}

void gfni_matmul_gf16(PlaneRows dsts,
                      uint32_t num_dst,
                      ConstPlaneRows srcs,
                      uint32_t num_src,
                      const uint16_t* mat_rm,
                      size_t byte_begin,
                      size_t byte_end,
                      bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
    const size_t total = byte_end - byte_begin;
    if (num_src == 0u) {
        if (!accumulate) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                std::memset(loc_plane_row_ptr(dsts, 0u, r) + byte_begin, 0, total);
                std::memset(loc_plane_row_ptr(dsts, 1u, r) + byte_begin, 0, total);
            }
        }
        return;
    }
    if (num_dst == 1u) {
        if (total == 32u) {
            gfni_matmul_gf16_m1_32(loc_plane_row_ptr(dsts, 0u, 0u) + byte_begin,
                                   loc_plane_row_ptr(dsts, 1u, 0u) + byte_begin,
                                   srcs, num_src, mat_rm, byte_begin, accumulate);
            return;
        }
        if (total == 64u) {
            gfni_matmul_gf16_m1_64(loc_plane_row_ptr(dsts, 0u, 0u) + byte_begin,
                                   loc_plane_row_ptr(dsts, 1u, 0u) + byte_begin,
                                   srcs, num_src, mat_rm, byte_begin, accumulate);
            return;
        }
        if (total >= 128u) {
            gfni_matmul_gf16_m1_wide(loc_plane_row_ptr(dsts, 0u, 0u),
                                     loc_plane_row_ptr(dsts, 1u, 0u),
                                     srcs, num_src, mat_rm, byte_begin, byte_end, accumulate);
            return;
        }
    }
    if (num_dst >= 2u && num_src >= 8u && total >= 4096u &&
        matmul_plane_rows_4k_aliased(srcs, num_src)) {
        gfni_matmul_gf16_packed(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end,
                                accumulate);
        return;
    }
    gfni_matmul_gf16_direct(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end, accumulate);
}

// Vectorized 128-bit GFNI tail for rem in 1..15 bytes (eliminates scalar GF32 tail cliff on S=1200!).
template <uint32_t NR>
CHEETAH_NOINLINE void gfni_matmul_gf32_tile_tail(uint8_t* const dp[NR][4],
                                                 const uint8_t* const* sp0,
                                                 const uint8_t* const* sp1,
                                                 const uint8_t* const* sp2,
                                                 const uint8_t* const* sp3,
                                                 uint32_t nsrc,
                                                 const LocLinTw32* mt,
                                                 size_t off,
                                                 size_t rem,
                                                 bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u);
    __m128i a0[NR], a1[NR], a2[NR], a3[NR];
    for (uint32_t r = 0u; r < NR; ++r) {
        if (acc) {
            a0[r] = matmul_load_tail16(dp[r][0] + off, rem);
            a1[r] = matmul_load_tail16(dp[r][1] + off, rem);
            a2[r] = matmul_load_tail16(dp[r][2] + off, rem);
            a3[r] = matmul_load_tail16(dp[r][3] + off, rem);
        } else {
            a0[r] = _mm_setzero_si128();
            a1[r] = _mm_setzero_si128();
            a2[r] = _mm_setzero_si128();
            a3[r] = _mm_setzero_si128();
        }
    }
    const LocLinTw32* mp = mt;
    for (uint32_t c = 0u; c < nsrc; ++c) {
        CHEETAH_ASM_KEEP("+r"(mp));
        __m128i s0 = matmul_load_tail16(sp0[c] + off, rem);
        __m128i s1 = matmul_load_tail16(sp1[c] + off, rem);
        const __m128i s2 = matmul_load_tail16(sp2[c] + off, rem);
        const __m128i s3 = matmul_load_tail16(sp3[c] + off, rem);
        {
            const __m128i sx = vxor128(s0, s1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m128i t0 = vgfmul128(s0, vbcast8_128(mp[r].k[0]));
                const __m128i p0l = vxor128(t0, vgfmul128(s1, vbcast8_128(mp[r].k[1])));
                const __m128i p0h = vxor128(t0, vgfmul128(sx, vbcast8_128(mp[r].k[2])));
                a0[r] = vxor128(a0[r], p0l);
                a2[r] = vxor128(a2[r], p0l);
                a1[r] = vxor128(a1[r], p0h);
                a3[r] = vxor128(a3[r], p0h);
            }
        }
        {
            const __m128i sx = vxor128(s2, s3);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m128i t0 = vgfmul128(s2, vbcast8_128(mp[r].k[3]));
                a0[r] = vxor128(a0[r], vxor128(t0, vgfmul128(s3, vbcast8_128(mp[r].k[4]))));
                a1[r] = vxor128(a1[r], vxor128(t0, vgfmul128(sx, vbcast8_128(mp[r].k[5]))));
            }
        }
        {
            s0 = vxor128(s0, s2);
            s1 = vxor128(s1, s3);
            const __m128i dx = vxor128(s0, s1);
            for (uint32_t r = 0u; r < NR; ++r) {
                const __m128i t0 = vgfmul128(s0, vbcast8_128(mp[r].k[6]));
                a2[r] = vxor128(a2[r], vxor128(t0, vgfmul128(s1, vbcast8_128(mp[r].k[7]))));
                a3[r] = vxor128(a3[r], vxor128(t0, vgfmul128(dx, vbcast8_128(mp[r].k[8]))));
            }
        }
        mp += NR;
    }
    for (uint32_t r = 0u; r < NR; ++r) {
        matmul_store_tail16(dp[r][0] + off, a0[r], rem);
        matmul_store_tail16(dp[r][1] + off, a1[r], rem);
        matmul_store_tail16(dp[r][2] + off, a2[r], rem);
        matmul_store_tail16(dp[r][3] + off, a3[r], rem);
    }
}

// Zero-reload GF(2^32) matmul tile (NR in {1, 2}):
//   - NR == 1: C4.2 deferred 3-product Karatsuba (32B loop, 6 acc + 4 single-pass src loads <= 13 YMMs,
//     cuts loads 8->4 & eliminates per-source p0 double-XORs into a0..a3!).
//   - NR == 2: Single-pass 4-load Karatsuba (8 acc + 4 src + 3 temp = 15 YMMs, cuts loads 8->4!).
template <uint32_t NR>
CHEETAH_NOINLINE void gfni_matmul_gf32_tile(uint8_t* const dp[NR][4],
                                            const uint8_t* const* sp0,
                                            const uint8_t* const* sp1,
                                            const uint8_t* const* sp2,
                                            const uint8_t* const* sp3,
                                            uint32_t nsrc,
                                            const LocLinTw32* mt,
                                            size_t len,
                                            bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u);
    size_t off = 0u;
    if constexpr (NR == 1u) {
        // C4.2 deferred 3-product Karatsuba (6 acc YMMs + 4 single-pass src loads -> <= 13 YMMs, 0 spills!)
        for (; len - off >= 32u; off += 32u) {
            __m256i p0l = _mm256_setzero_si256();
            __m256i p0h = _mm256_setzero_si256();
            __m256i p1l = _mm256_setzero_si256();
            __m256i p1h = _mm256_setzero_si256();
            __m256i p2l = _mm256_setzero_si256();
            __m256i p2h = _mm256_setzero_si256();
            const LocLinTw32* mp = mt;
            for (uint32_t c = 0u; c < nsrc; ++c) {
                CHEETAH_ASM_KEEP("+r"(mp));
                __m256i s0 = vload(sp0[c] + off);
                __m256i s1 = vload(sp1[c] + off);
                const __m256i s2 = vload(sp2[c] + off);
                const __m256i s3 = vload(sp3[c] + off);
                {
                    const __m256i t0 = vgfmul(s0, vbcast8(mp->k[0]));
                    p0l = vxor(p0l, vxor(t0, vgfmul(s1, vbcast8(mp->k[1]))));
                    p0h = vxor(p0h, vxor(t0, vgfmul(vxor(s0, s1), vbcast8(mp->k[2]))));
                }
                {
                    const __m256i t0 = vgfmul(s2, vbcast8(mp->k[3]));
                    p1l = vxor(p1l, vxor(t0, vgfmul(s3, vbcast8(mp->k[4]))));
                    p1h = vxor(p1h, vxor(t0, vgfmul(vxor(s2, s3), vbcast8(mp->k[5]))));
                }
                {
                    s0 = vxor(s0, s2);
                    s1 = vxor(s1, s3);
                    const __m256i t0 = vgfmul(s0, vbcast8(mp->k[6]));
                    p2l = vxor(p2l, vxor(t0, vgfmul(s1, vbcast8(mp->k[7]))));
                    p2h = vxor(p2h, vxor(t0, vgfmul(vxor(s0, s1), vbcast8(mp->k[8]))));
                }
                ++mp;
            }
            __m256i a0 = vxor(p0l, p1l);
            __m256i a1 = vxor(p0h, p1h);
            __m256i a2 = vxor(p0l, p2l);
            __m256i a3 = vxor(p0h, p2h);
            if (acc) {
                a0 = vxor(a0, vload(dp[0][0] + off));
                a1 = vxor(a1, vload(dp[0][1] + off));
                a2 = vxor(a2, vload(dp[0][2] + off));
                a3 = vxor(a3, vload(dp[0][3] + off));
            }
            vstore(dp[0][0] + off, a0);
            vstore(dp[0][1] + off, a1);
            vstore(dp[0][2] + off, a2);
            vstore(dp[0][3] + off, a3);
        }
    } else {
        // NR == 2: single-pass 4-load Karatsuba (8 acc + 4 src + 3 temp = 15 YMMs, ZERO Phase-3 reloads!)
        for (; len - off >= 32u; off += 32u) {
            __m256i a0[2], a1[2], a2[2], a3[2];
            for (uint32_t r = 0u; r < 2u; ++r) {
                if (acc) {
                    a0[r] = vload(dp[r][0] + off);
                    a1[r] = vload(dp[r][1] + off);
                    a2[r] = vload(dp[r][2] + off);
                    a3[r] = vload(dp[r][3] + off);
                } else {
                    a0[r] = _mm256_setzero_si256();
                    a1[r] = _mm256_setzero_si256();
                    a2[r] = _mm256_setzero_si256();
                    a3[r] = _mm256_setzero_si256();
                }
            }
            const LocLinTw32* mp = mt;
            for (uint32_t c = 0u; c < nsrc; ++c) {
                CHEETAH_ASM_KEEP("+r"(mp));
                __m256i s0 = vload(sp0[c] + off);
                __m256i s1 = vload(sp1[c] + off);
                const __m256i s2 = vload(sp2[c] + off);
                const __m256i s3 = vload(sp3[c] + off);
                {
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const __m256i t0 = vgfmul(s0, vbcast8(mp[r].k[0]));
                        {
                            const __m256i p0l = vxor(t0, vgfmul(s1, vbcast8(mp[r].k[1])));
                            a0[r] = vxor(a0[r], p0l);
                            a2[r] = vxor(a2[r], p0l);
                        }
                        {
                            const __m256i p0h = vxor(t0, vgfmul(vxor(s0, s1), vbcast8(mp[r].k[2])));
                            a1[r] = vxor(a1[r], p0h);
                            a3[r] = vxor(a3[r], p0h);
                        }
                    }
                    // Retire p0l/p0h into a0..a3 before P1/P2 (prevents Clang YMM spills!).
                    CHEETAH_ASM_KEEP("+x"(a0[0]), "+x"(a1[0]), "+x"(a2[0]), "+x"(a3[0]),
                                     "+x"(a0[1]), "+x"(a1[1]), "+x"(a2[1]), "+x"(a3[1]));
                }
                {
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const __m256i t0 = vgfmul(s2, vbcast8(mp[r].k[3]));
                        a0[r] = vxor(a0[r], vxor(t0, vgfmul(s3, vbcast8(mp[r].k[4]))));
                        a1[r] = vxor(a1[r], vxor(t0, vgfmul(vxor(s2, s3), vbcast8(mp[r].k[5]))));
                    }
                }
                {
                    s0 = vxor(s0, s2);
                    s1 = vxor(s1, s3);
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const __m256i t0 = vgfmul(s0, vbcast8(mp[r].k[6]));
                        a2[r] = vxor(a2[r], vxor(t0, vgfmul(s1, vbcast8(mp[r].k[7]))));
                        a3[r] = vxor(a3[r], vxor(t0, vgfmul(vxor(s0, s1), vbcast8(mp[r].k[8]))));
                    }
                }
                mp += 2u;
            }
            for (uint32_t r = 0u; r < 2u; ++r) {
                vstore(dp[r][0] + off, a0[r]);
                vstore(dp[r][1] + off, a1[r]);
                vstore(dp[r][2] + off, a2[r]);
                vstore(dp[r][3] + off, a3[r]);
            }
        }
    }
    if (len - off >= 16u) {
        __m128i a0[NR], a1[NR], a2[NR], a3[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            if (acc) {
                a0[r] = vload128(dp[r][0] + off);
                a1[r] = vload128(dp[r][1] + off);
                a2[r] = vload128(dp[r][2] + off);
                a3[r] = vload128(dp[r][3] + off);
            } else {
                a0[r] = _mm_setzero_si128();
                a1[r] = _mm_setzero_si128();
                a2[r] = _mm_setzero_si128();
                a3[r] = _mm_setzero_si128();
            }
        }
        const LocLinTw32* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            CHEETAH_ASM_KEEP("+r"(mp));
            __m128i s0 = vload128(sp0[c] + off);
            __m128i s1 = vload128(sp1[c] + off);
            const __m128i s2 = vload128(sp2[c] + off);
            const __m128i s3 = vload128(sp3[c] + off);
            {
                const __m128i sx = vxor128(s0, s1);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m128i t0 = vgfmul128(s0, vbcast8_128(mp[r].k[0]));
                    const __m128i p0l = vxor128(t0, vgfmul128(s1, vbcast8_128(mp[r].k[1])));
                    const __m128i p0h = vxor128(t0, vgfmul128(sx, vbcast8_128(mp[r].k[2])));
                    a0[r] = vxor128(a0[r], p0l);
                    a2[r] = vxor128(a2[r], p0l);
                    a1[r] = vxor128(a1[r], p0h);
                    a3[r] = vxor128(a3[r], p0h);
                }
            }
            {
                const __m128i sx = vxor128(s2, s3);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m128i t0 = vgfmul128(s2, vbcast8_128(mp[r].k[3]));
                    a0[r] = vxor128(a0[r], vxor128(t0, vgfmul128(s3, vbcast8_128(mp[r].k[4]))));
                    a1[r] = vxor128(a1[r], vxor128(t0, vgfmul128(sx, vbcast8_128(mp[r].k[5]))));
                }
            }
            {
                s0 = vxor128(s0, s2);
                s1 = vxor128(s1, s3);
                const __m128i dx = vxor128(s0, s1);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m128i t0 = vgfmul128(s0, vbcast8_128(mp[r].k[6]));
                    a2[r] = vxor128(a2[r], vxor128(t0, vgfmul128(s1, vbcast8_128(mp[r].k[7]))));
                    a3[r] = vxor128(a3[r], vxor128(t0, vgfmul128(dx, vbcast8_128(mp[r].k[8]))));
                }
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore128(dp[r][0] + off, a0[r]);
            vstore128(dp[r][1] + off, a1[r]);
            vstore128(dp[r][2] + off, a2[r]);
            vstore128(dp[r][3] + off, a3[r]);
        }
        off += 16u;
    }
    if (CHEETAH_UNLIKELY(off < len)) {
        gfni_matmul_gf32_tile_tail<NR>(dp, sp0, sp1, sp2, sp3, nsrc, mt, off, len - off, acc);
    }
}

// Conflict-free L1d micro-panel packed GF(2^32) matmul for 4 KiB-aliased large-width streams.
// Macro-slabbed (4 KiB) for L2-resident dst across arbitrary K, with LocLinTw32 mt hoisted outside
// micro-panels (<= 13 KiB stack, zero L1d set conflicts via 320B = 5*64B odd packing stride).
CHEETAH_NOINLINE void gfni_matmul_gf32_packed(PlaneRows dsts,
                                              uint32_t num_dst,
                                              ConstPlaneRows srcs,
                                              uint32_t num_src,
                                              const uint32_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    constexpr uint32_t kBatch = 8u;
    constexpr uint32_t kDstBlk = 16u;
    constexpr size_t kPackLen = 256u;
    constexpr size_t kPackStride = 320u;  // 5 * 64B: coprime to 64-set L1d -> zero set conflicts
    constexpr size_t kMacroSlab = 4096u;
    alignas(64) uint8_t spack[4][kBatch][kPackStride];
    const uint8_t* sp0[kBatch];
    const uint8_t* sp1[kBatch];
    const uint8_t* sp2[kBatch];
    const uint8_t* sp3[kBatch];
    const uint8_t* sp0_base[kBatch];
    const uint8_t* sp1_base[kBatch];
    const uint8_t* sp2_base[kBatch];
    const uint8_t* sp3_base[kBatch];
    LocLinTw32 mt[kDstBlk * kBatch];
    for (uint32_t c = 0u; c < kBatch; ++c) {
        sp0[c] = spack[0][c];
        sp1[c] = spack[1][c];
        sp2[c] = spack[2][c];
        sp3[c] = spack[3][c];
    }

    for (uint32_t r_blk = 0u; r_blk < num_dst;) {
        const uint32_t r_end = r_blk + min_u32(kDstBlk, num_dst - r_blk);
        for (size_t sb_m = byte_begin; sb_m < byte_end;) {
            const size_t sb_m_end = sb_m + min_sz(kMacroSlab, byte_end - sb_m);
            for (uint32_t cb = 0u; cb < num_src;) {
                const uint32_t cn = min_u32(kBatch, num_src - cb);
                const bool acc = accumulate || (cb > 0u);
                for (uint32_t c = 0u; c < cn; ++c) {
                    sp0_base[c] = loc_plane_row_ptr(srcs, 0u, cb + c);
                    sp1_base[c] = loc_plane_row_ptr(srcs, 1u, cb + c);
                    sp2_base[c] = loc_plane_row_ptr(srcs, 2u, cb + c);
                    sp3_base[c] = loc_plane_row_ptr(srcs, 3u, cb + c);
                }
                // Precompute LocLinTw32 mt ONCE per (r_blk, sb_m, cb) instead of every 256B!
                uint32_t m_off = 0u;
                uint32_t r = r_blk;
                while (r_end - r >= 2u) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c * 2u + 0u] = loc_make_lin_tw32(
                            mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c]);
                        mt[m_off + c * 2u + 1u] = loc_make_lin_tw32(
                            mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c]);
                    }
                    m_off += cn * 2u;
                    r += 2u;
                }
                if (r < r_end) {
                    for (uint32_t c = 0u; c < cn; ++c) {
                        mt[m_off + c] =
                            loc_make_lin_tw32(mat_rm[static_cast<size_t>(r) * num_src + cb + c]);
                    }
                }
                for (size_t sb = sb_m; sb < sb_m_end;) {
                    const size_t len = min_sz(kPackLen, sb_m_end - sb);
                    for (uint32_t c = 0u; c < cn; ++c) {
                        matmul_pack_copy<kPackLen>(spack[0][c], sp0_base[c] + sb, len);
                        matmul_pack_copy<kPackLen>(spack[1][c], sp1_base[c] + sb, len);
                        matmul_pack_copy<kPackLen>(spack[2][c], sp2_base[c] + sb, len);
                        matmul_pack_copy<kPackLen>(spack[3][c], sp3_base[c] + sb, len);
                    }
                    m_off = 0u;
                    r = r_blk;
                    while (r_end - r >= 2u) {
                        uint8_t* dp2[2][4];
                        for (uint32_t k = 0u; k < 2u; ++k) {
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                dp2[k][q] = loc_plane_row_ptr(dsts, q, r + k) + sb;
                            }
                        }
                        gfni_matmul_gf32_tile<2u>(dp2, sp0, sp1, sp2, sp3, cn, mt + m_off, len, acc);
                        m_off += cn * 2u;
                        r += 2u;
                    }
                    if (r < r_end) {
                        uint8_t* dp1[1][4];
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            dp1[0][q] = loc_plane_row_ptr(dsts, q, r) + sb;
                        }
                        gfni_matmul_gf32_tile<1u>(dp1, sp0, sp1, sp2, sp3, cn, mt + m_off, len, acc);
                    }
                    sb += len;
                }
                cb += cn;
            }
            sb_m = sb_m_end;
        }
        r_blk = r_end;
    }
}

CHEETAH_NOINLINE void gfni_matmul_gf32_direct(PlaneRows dsts,
                                              uint32_t num_dst,
                                              ConstPlaneRows srcs,
                                              uint32_t num_src,
                                              const uint32_t* mat_rm,
                                              size_t byte_begin,
                                              size_t byte_end,
                                              bool accumulate) noexcept {
    constexpr uint32_t kSrcBatch = 64u;
    constexpr size_t kSlab = 2048u;
    LocLinTw32 mt[kSrcBatch * 2u];
    const uint8_t* sp0_base[kSrcBatch];
    const uint8_t* sp1_base[kSrcBatch];
    const uint8_t* sp2_base[kSrcBatch];
    const uint8_t* sp3_base[kSrcBatch];
    const uint8_t* sp0[kSrcBatch];
    const uint8_t* sp1[kSrcBatch];
    const uint8_t* sp2[kSrcBatch];
    const uint8_t* sp3[kSrcBatch];

    for (uint32_t cb = 0u; cb < num_src;) {
        const uint32_t cn = min_u32(kSrcBatch, num_src - cb);
        const bool acc = accumulate || (cb > 0u);
        for (uint32_t c = 0u; c < cn; ++c) {
            sp0_base[c] = loc_plane_row_ptr(srcs, 0u, cb + c);
            sp1_base[c] = loc_plane_row_ptr(srcs, 1u, cb + c);
            sp2_base[c] = loc_plane_row_ptr(srcs, 2u, cb + c);
            sp3_base[c] = loc_plane_row_ptr(srcs, 3u, cb + c);
        }
        uint32_t r = 0u;
        while (num_dst - r >= 2u) {
            uint8_t* dp2_base[2][4];
            for (uint32_t k = 0u; k < 2u; ++k) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    dp2_base[k][q] = loc_plane_row_ptr(dsts, q, r + k);
                }
            }
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c * 2u + 0u] =
                    loc_make_lin_tw32(mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c]);
                mt[c * 2u + 1u] =
                    loc_make_lin_tw32(mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c]);
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) {
                    sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb;
                    sp2[c] = sp2_base[c] + sb; sp3[c] = sp3_base[c] + sb;
                }
                uint8_t* dp2[2][4];
                for (uint32_t k = 0u; k < 2u; ++k) {
                    for (uint32_t q = 0u; q < 4u; ++q) dp2[k][q] = dp2_base[k][q] + sb;
                }
                gfni_matmul_gf32_tile<2u>(dp2, sp0, sp1, sp2, sp3, cn, mt, len, acc);
                sb += len;
            }
            r += 2u;
        }
        if (r < num_dst) {
            uint8_t* dp1_base[1][4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                dp1_base[0][q] = loc_plane_row_ptr(dsts, q, r);
            }
            for (uint32_t c = 0u; c < cn; ++c) {
                mt[c] = loc_make_lin_tw32(mat_rm[static_cast<size_t>(r) * num_src + cb + c]);
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) {
                    sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb;
                    sp2[c] = sp2_base[c] + sb; sp3[c] = sp3_base[c] + sb;
                }
                uint8_t* dp1[1][4];
                for (uint32_t q = 0u; q < 4u; ++q) dp1[0][q] = dp1_base[0][q] + sb;
                gfni_matmul_gf32_tile<1u>(dp1, sp0, sp1, sp2, sp3, cn, mt, len, acc);
                sb += len;
            }
        }
        cb += cn;
    }
}

void gfni_matmul_gf32(PlaneRows dsts,
                      uint32_t num_dst,
                      ConstPlaneRows srcs,
                      uint32_t num_src,
                      const uint32_t* mat_rm,
                      size_t byte_begin,
                      size_t byte_end,
                      bool accumulate) noexcept {
    if (num_dst == 0u || byte_begin >= byte_end) return;
    const size_t total = byte_end - byte_begin;
    if (num_src == 0u) {
        if (!accumulate) {
            for (uint32_t r = 0u; r < num_dst; ++r) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    std::memset(loc_plane_row_ptr(dsts, q, r) + byte_begin, 0, total);
                }
            }
        }
        return;
    }
    if (num_src >= 4u && total >= 2048u &&
        matmul_plane_rows_4k_aliased(srcs, num_src)) {
        gfni_matmul_gf32_packed(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end,
                                accumulate);
        return;
    }
    gfni_matmul_gf32_direct(dsts, num_dst, srcs, num_src, mat_rm, byte_begin, byte_end, accumulate);
}

// ============================================================================
// 4. Fused Radix-8 (GF8) & Fused Radix-4 (GF8 & PhiLCH16) Slab Butterflies
//    Strictly ZERO YMM stack spills in every inner loop!
// ============================================================================

// Pure GF(2^8) Fused Radix-8 Forward Butterfly (8 data YMMs + 2 temps = 10/16 YMMs).
// tw7 = {w_hi, w_mid0, w_mid1, w_lo0, w_lo1, w_lo2, w_lo3}.
template <bool ZHi>
CHEETAH_NOINLINE void gfni_bfly_r8_fwd_gf8(uint8_t* CHEETAH_RESTRICT base,
                                           size_t step,
                                           const uint8_t tw7[7],
                                           size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    uint8_t* p0 = base;
    uint8_t* p4 = base + step * 4u;
    size_t rem = len;
    while (rem >= 32u) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i d0 = vload(p0);
        __m256i d1 = vload(p0 + step);
        __m256i d2 = vload(p0 + step2);
        __m256i d3 = vload(p0 + step3);
        __m256i d4 = vload(p4);
        __m256i d5 = vload(p4 + step);
        __m256i d6 = vload(p4 + step2);
        __m256i d7 = vload(p4 + step3);

        // Stage hi (dist 4): w_hi = tw[0]
        if constexpr (!ZHi) {
            const __m256i vw = vbcast8(tw[0]);
            d0 = vxor(d0, vgfmul(d4, vw));
            d1 = vxor(d1, vgfmul(d5, vw));
            d2 = vxor(d2, vgfmul(d6, vw));
            d3 = vxor(d3, vgfmul(d7, vw));
        }
        d4 = vxor(d4, d0);
        d5 = vxor(d5, d1);
        d6 = vxor(d6, d2);
        d7 = vxor(d7, d3);

        // Stage mid (dist 2): tw[1] on (0..3), tw[2] on (4..7)
        {
            const __m256i vw = vbcast8(tw[1]);
            d0 = vxor(d0, vgfmul(d2, vw));
            d1 = vxor(d1, vgfmul(d3, vw));
            d2 = vxor(d2, d0);
            d3 = vxor(d3, d1);
        }
        {
            const __m256i vw = vbcast8(tw[2]);
            d4 = vxor(d4, vgfmul(d6, vw));
            d5 = vxor(d5, vgfmul(d7, vw));
            d6 = vxor(d6, d4);
            d7 = vxor(d7, d5);
        }

        // Stage lo (dist 1): tw[3..6]
        d0 = vxor(d0, vgfmul(d1, vbcast8(tw[3])));
        d1 = vxor(d1, d0);
        d2 = vxor(d2, vgfmul(d3, vbcast8(tw[4])));
        d3 = vxor(d3, d2);
        d4 = vxor(d4, vgfmul(d5, vbcast8(tw[5])));
        d5 = vxor(d5, d4);
        d6 = vxor(d6, vgfmul(d7, vbcast8(tw[6])));
        d7 = vxor(d7, d6);

        vstore(p0, d0);
        vstore(p0 + step, d1);
        vstore(p0 + step2, d2);
        vstore(p0 + step3, d3);
        vstore(p4, d4);
        vstore(p4 + step, d5);
        vstore(p4 + step2, d6);
        vstore(p4 + step3, d7);

        p0 += 32u;
        p4 += 32u;
        rem -= 32u;
    }
    if (rem >= 16u) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m128i d0 = vload128(p0);
        __m128i d1 = vload128(p0 + step);
        __m128i d2 = vload128(p0 + step2);
        __m128i d3 = vload128(p0 + step3);
        __m128i d4 = vload128(p4);
        __m128i d5 = vload128(p4 + step);
        __m128i d6 = vload128(p4 + step2);
        __m128i d7 = vload128(p4 + step3);
        if constexpr (!ZHi) {
            const __m128i vw = vbcast8_128(tw[0]);
            d0 = vxor128(d0, vgfmul128(d4, vw));
            d1 = vxor128(d1, vgfmul128(d5, vw));
            d2 = vxor128(d2, vgfmul128(d6, vw));
            d3 = vxor128(d3, vgfmul128(d7, vw));
        }
        d4 = vxor128(d4, d0); d5 = vxor128(d5, d1); d6 = vxor128(d6, d2); d7 = vxor128(d7, d3);
        {
            const __m128i vw = vbcast8_128(tw[1]);
            d0 = vxor128(d0, vgfmul128(d2, vw)); d2 = vxor128(d2, d0);
            d1 = vxor128(d1, vgfmul128(d3, vw)); d3 = vxor128(d3, d1);
        }
        {
            const __m128i vw = vbcast8_128(tw[2]);
            d4 = vxor128(d4, vgfmul128(d6, vw)); d6 = vxor128(d6, d4);
            d5 = vxor128(d5, vgfmul128(d7, vw)); d7 = vxor128(d7, d5);
        }
        d0 = vxor128(d0, vgfmul128(d1, vbcast8_128(tw[3]))); d1 = vxor128(d1, d0);
        d2 = vxor128(d2, vgfmul128(d3, vbcast8_128(tw[4]))); d3 = vxor128(d3, d2);
        d4 = vxor128(d4, vgfmul128(d5, vbcast8_128(tw[5]))); d5 = vxor128(d5, d4);
        d6 = vxor128(d6, vgfmul128(d7, vbcast8_128(tw[6]))); d7 = vxor128(d7, d6);
        vstore128(p0, d0); vstore128(p0 + step, d1); vstore128(p0 + step2, d2); vstore128(p0 + step3, d3);
        vstore128(p4, d4); vstore128(p4 + step, d5); vstore128(p4 + step2, d6); vstore128(p4 + step3, d7);
        p0 += 16u;
        p4 += 16u;
        rem -= 16u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint8_t d0 = p0[i];
        uint8_t d1 = p0[step + i];
        uint8_t d2 = p0[step2 + i];
        uint8_t d3 = p0[step3 + i];
        uint8_t d4 = p4[i];
        uint8_t d5 = p4[step + i];
        uint8_t d6 = p4[step2 + i];
        uint8_t d7 = p4[step3 + i];
        if constexpr (!ZHi) {
            d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d4, tw7[0]));
            d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d5, tw7[0]));
            d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d6, tw7[0]));
            d3 = static_cast<uint8_t>(d3 ^ loc_gf8_mul(d7, tw7[0]));
        }
        d4 ^= d0; d5 ^= d1; d6 ^= d2; d7 ^= d3;
        d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d2, tw7[1])); d2 ^= d0;
        d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d3, tw7[1])); d3 ^= d1;
        d4 = static_cast<uint8_t>(d4 ^ loc_gf8_mul(d6, tw7[2])); d6 ^= d4;
        d5 = static_cast<uint8_t>(d5 ^ loc_gf8_mul(d7, tw7[2])); d7 ^= d5;
        d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d1, tw7[3])); d1 ^= d0;
        d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d3, tw7[4])); d3 ^= d2;
        d4 = static_cast<uint8_t>(d4 ^ loc_gf8_mul(d5, tw7[5])); d5 ^= d4;
        d6 = static_cast<uint8_t>(d6 ^ loc_gf8_mul(d7, tw7[6])); d7 ^= d6;
        p0[i] = d0; p0[step + i] = d1; p0[step2 + i] = d2; p0[step3 + i] = d3;
        p4[i] = d4; p4[step + i] = d5; p4[step2 + i] = d6; p4[step3 + i] = d7;
    }
}

// Pure GF(2^8) Fused Radix-8 Inverse Butterfly (8 data YMMs + 2 temps = 10/16 YMMs).
template <bool ZHi>
CHEETAH_NOINLINE void gfni_bfly_r8_inv_gf8(uint8_t* CHEETAH_RESTRICT base,
                                           size_t step,
                                           const uint8_t tw7[7],
                                           size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    uint8_t* p0 = base;
    uint8_t* p4 = base + step * 4u;
    size_t rem = len;
    while (rem >= 32u) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i d0 = vload(p0);
        __m256i d1 = vload(p0 + step);
        __m256i d2 = vload(p0 + step2);
        __m256i d3 = vload(p0 + step3);
        __m256i d4 = vload(p4);
        __m256i d5 = vload(p4 + step);
        __m256i d6 = vload(p4 + step2);
        __m256i d7 = vload(p4 + step3);

        // Stage lo (dist 1): tw[3..6]
        d1 = vxor(d1, d0); d0 = vxor(d0, vgfmul(d1, vbcast8(tw[3])));
        d3 = vxor(d3, d2); d2 = vxor(d2, vgfmul(d3, vbcast8(tw[4])));
        d5 = vxor(d5, d4); d4 = vxor(d4, vgfmul(d5, vbcast8(tw[5])));
        d7 = vxor(d7, d6); d6 = vxor(d6, vgfmul(d7, vbcast8(tw[6])));

        // Stage mid (dist 2): tw[1] on (0..3), tw[2] on (4..7)
        {
            const __m256i vw = vbcast8(tw[1]);
            d2 = vxor(d2, d0); d0 = vxor(d0, vgfmul(d2, vw));
            d3 = vxor(d3, d1); d1 = vxor(d1, vgfmul(d3, vw));
        }
        {
            const __m256i vw = vbcast8(tw[2]);
            d6 = vxor(d6, d4); d4 = vxor(d4, vgfmul(d6, vw));
            d7 = vxor(d7, d5); d5 = vxor(d5, vgfmul(d7, vw));
        }

        // Stage hi (dist 4): w_hi = tw[0]
        d4 = vxor(d4, d0);
        d5 = vxor(d5, d1);
        d6 = vxor(d6, d2);
        d7 = vxor(d7, d3);
        if constexpr (!ZHi) {
            const __m256i vw = vbcast8(tw[0]);
            d0 = vxor(d0, vgfmul(d4, vw));
            d1 = vxor(d1, vgfmul(d5, vw));
            d2 = vxor(d2, vgfmul(d6, vw));
            d3 = vxor(d3, vgfmul(d7, vw));
        }

        vstore(p0, d0);
        vstore(p0 + step, d1);
        vstore(p0 + step2, d2);
        vstore(p0 + step3, d3);
        vstore(p4, d4);
        vstore(p4 + step, d5);
        vstore(p4 + step2, d6);
        vstore(p4 + step3, d7);

        p0 += 32u;
        p4 += 32u;
        rem -= 32u;
    }
    if (rem >= 16u) {
        const uint8_t* tw = tw7;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m128i d0 = vload128(p0);
        __m128i d1 = vload128(p0 + step);
        __m128i d2 = vload128(p0 + step2);
        __m128i d3 = vload128(p0 + step3);
        __m128i d4 = vload128(p4);
        __m128i d5 = vload128(p4 + step);
        __m128i d6 = vload128(p4 + step2);
        __m128i d7 = vload128(p4 + step3);
        d1 = vxor128(d1, d0); d0 = vxor128(d0, vgfmul128(d1, vbcast8_128(tw[3])));
        d3 = vxor128(d3, d2); d2 = vxor128(d2, vgfmul128(d3, vbcast8_128(tw[4])));
        d5 = vxor128(d5, d4); d4 = vxor128(d4, vgfmul128(d5, vbcast8_128(tw[5])));
        d7 = vxor128(d7, d6); d6 = vxor128(d6, vgfmul128(d7, vbcast8_128(tw[6])));
        {
            const __m128i vw = vbcast8_128(tw[1]);
            d2 = vxor128(d2, d0); d0 = vxor128(d0, vgfmul128(d2, vw));
            d3 = vxor128(d3, d1); d1 = vxor128(d1, vgfmul128(d3, vw));
        }
        {
            const __m128i vw = vbcast8_128(tw[2]);
            d6 = vxor128(d6, d4); d4 = vxor128(d4, vgfmul128(d6, vw));
            d7 = vxor128(d7, d5); d5 = vxor128(d5, vgfmul128(d7, vw));
        }
        d4 = vxor128(d4, d0); d5 = vxor128(d5, d1); d6 = vxor128(d6, d2); d7 = vxor128(d7, d3);
        if constexpr (!ZHi) {
            const __m128i vw = vbcast8_128(tw[0]);
            d0 = vxor128(d0, vgfmul128(d4, vw));
            d1 = vxor128(d1, vgfmul128(d5, vw));
            d2 = vxor128(d2, vgfmul128(d6, vw));
            d3 = vxor128(d3, vgfmul128(d7, vw));
        }
        vstore128(p0, d0); vstore128(p0 + step, d1); vstore128(p0 + step2, d2); vstore128(p0 + step3, d3);
        vstore128(p4, d4); vstore128(p4 + step, d5); vstore128(p4 + step2, d6); vstore128(p4 + step3, d7);
        p0 += 16u;
        p4 += 16u;
        rem -= 16u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint8_t d0 = p0[i];
        uint8_t d1 = p0[step + i];
        uint8_t d2 = p0[step2 + i];
        uint8_t d3 = p0[step3 + i];
        uint8_t d4 = p4[i];
        uint8_t d5 = p4[step + i];
        uint8_t d6 = p4[step2 + i];
        uint8_t d7 = p4[step3 + i];
        d1 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d1, tw7[3]));
        d3 ^= d2; d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d3, tw7[4]));
        d5 ^= d4; d4 = static_cast<uint8_t>(d4 ^ loc_gf8_mul(d5, tw7[5]));
        d7 ^= d6; d6 = static_cast<uint8_t>(d6 ^ loc_gf8_mul(d7, tw7[6]));
        d2 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d2, tw7[1]));
        d3 ^= d1; d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d3, tw7[1]));
        d6 ^= d4; d4 = static_cast<uint8_t>(d4 ^ loc_gf8_mul(d6, tw7[2]));
        d7 ^= d5; d5 = static_cast<uint8_t>(d5 ^ loc_gf8_mul(d7, tw7[2]));
        d4 ^= d0; d5 ^= d1; d6 ^= d2; d7 ^= d3;
        if constexpr (!ZHi) {
            d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d4, tw7[0]));
            d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d5, tw7[0]));
            d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d6, tw7[0]));
            d3 = static_cast<uint8_t>(d3 ^ loc_gf8_mul(d7, tw7[0]));
        }
        p0[i] = d0; p0[step + i] = d1; p0[step2 + i] = d2; p0[step3 + i] = d3;
        p4[i] = d4; p4[step + i] = d5; p4[step2 + i] = d6; p4[step3 + i] = d7;
    }
}

// Pure GF(2^8) Partial-Mask Fused Radix-8 Inverse Butterfly (loads only active rows, 0 spills).
CHEETAH_NOINLINE void gfni_bfly_r8_inv_masked_gf8(uint8_t* CHEETAH_RESTRICT base,
                                                  size_t step,
                                                  const uint8_t tw7[7],
                                                  uint8_t row_mask,
                                                  size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    const size_t step4 = step * 4u;
    uint8_t* p0 = base;
    uint8_t* p4 = base + step4;
    size_t rem = len;
    while (rem >= 32u) {
        const uint8_t* tp = tw7;
        CHEETAH_ASM_KEEP("+r"(tp));
        const __m256i z = _mm256_setzero_si256();
        __m256i d0 = (row_mask & 0x01u) ? vload(p0) : z;
        __m256i d1 = (row_mask & 0x02u) ? vload(p0 + step) : z;
        __m256i d2 = (row_mask & 0x04u) ? vload(p0 + step2) : z;
        __m256i d3 = (row_mask & 0x08u) ? vload(p0 + step3) : z;
        __m256i d4 = (row_mask & 0x10u) ? vload(p4) : z;
        __m256i d5 = (row_mask & 0x20u) ? vload(p4 + step) : z;
        __m256i d6 = (row_mask & 0x40u) ? vload(p4 + step2) : z;
        __m256i d7 = (row_mask & 0x80u) ? vload(p4 + step3) : z;

        d1 = vxor(d1, d0); d0 = vxor(d0, vgfmul(d1, vbcast8(tp[3])));
        d3 = vxor(d3, d2); d2 = vxor(d2, vgfmul(d3, vbcast8(tp[4])));
        d5 = vxor(d5, d4); d4 = vxor(d4, vgfmul(d5, vbcast8(tp[5])));
        d7 = vxor(d7, d6); d6 = vxor(d6, vgfmul(d7, vbcast8(tp[6])));

        {
            const __m256i vw = vbcast8(tp[1]);
            d2 = vxor(d2, d0); d0 = vxor(d0, vgfmul(d2, vw));
            d3 = vxor(d3, d1); d1 = vxor(d1, vgfmul(d3, vw));
        }
        {
            const __m256i vw = vbcast8(tp[2]);
            d6 = vxor(d6, d4); d4 = vxor(d4, vgfmul(d6, vw));
            d7 = vxor(d7, d5); d5 = vxor(d5, vgfmul(d7, vw));
        }

        d4 = vxor(d4, d0); d5 = vxor(d5, d1); d6 = vxor(d6, d2); d7 = vxor(d7, d3);
        {
            const __m256i vw = vbcast8(tp[0]);
            d0 = vxor(d0, vgfmul(d4, vw));
            d1 = vxor(d1, vgfmul(d5, vw));
            d2 = vxor(d2, vgfmul(d6, vw));
            d3 = vxor(d3, vgfmul(d7, vw));
        }

        vstore(p0, d0);
        vstore(p0 + step, d1);
        vstore(p0 + step2, d2);
        vstore(p0 + step3, d3);
        vstore(p4, d4);
        vstore(p4 + step, d5);
        vstore(p4 + step2, d6);
        vstore(p4 + step3, d7);

        p0 += 32u;
        p4 += 32u;
        rem -= 32u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint8_t d0 = (row_mask & 0x01u) ? p0[i] : 0u;
        uint8_t d1 = (row_mask & 0x02u) ? p0[step + i] : 0u;
        uint8_t d2 = (row_mask & 0x04u) ? p0[step2 + i] : 0u;
        uint8_t d3 = (row_mask & 0x08u) ? p0[step3 + i] : 0u;
        uint8_t d4 = (row_mask & 0x10u) ? p4[i] : 0u;
        uint8_t d5 = (row_mask & 0x20u) ? p4[step + i] : 0u;
        uint8_t d6 = (row_mask & 0x40u) ? p4[step2 + i] : 0u;
        uint8_t d7 = (row_mask & 0x80u) ? p4[step3 + i] : 0u;
        d1 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d1, tw7[3]));
        d3 ^= d2; d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d3, tw7[4]));
        d5 ^= d4; d4 = static_cast<uint8_t>(d4 ^ loc_gf8_mul(d5, tw7[5]));
        d7 ^= d6; d6 = static_cast<uint8_t>(d6 ^ loc_gf8_mul(d7, tw7[6]));
        d2 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d2, tw7[1]));
        d3 ^= d1; d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d3, tw7[1]));
        d6 ^= d4; d4 = static_cast<uint8_t>(d4 ^ loc_gf8_mul(d6, tw7[2]));
        d7 ^= d5; d5 = static_cast<uint8_t>(d5 ^ loc_gf8_mul(d7, tw7[2]));
        d4 ^= d0; d5 ^= d1; d6 ^= d2; d7 ^= d3;
        d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d4, tw7[0]));
        d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d5, tw7[0]));
        d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d6, tw7[0]));
        d3 = static_cast<uint8_t>(d3 ^ loc_gf8_mul(d7, tw7[0]));
        p0[i] = d0; p0[step + i] = d1; p0[step2 + i] = d2; p0[step3 + i] = d3;
        p4[i] = d4; p4[step + i] = d5; p4[step2 + i] = d6; p4[step3 + i] = d7;
    }
}

// Pure GF(2^8) Partial-Mask Fused Radix-4 Inverse Butterfly (loads only active rows, 0 spills).
CHEETAH_NOINLINE void gfni_bfly_r4_inv_masked_gf8(uint8_t* CHEETAH_RESTRICT base,
                                                  size_t step,
                                                  uint8_t w_hi,
                                                  uint8_t w_lo0,
                                                  uint8_t w_lo1,
                                                  uint8_t row_mask,
                                                  size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    const __m256i vwh = vbcast8(w_hi);
    const __m256i vwl0 = vbcast8(w_lo0);
    const __m256i vwl1 = vbcast8(w_lo1);
    uint8_t* p = base;
    size_t rem = len;
    while (rem >= 32u) {
        const __m256i z = _mm256_setzero_si256();
        __m256i d0 = (row_mask & 0x01u) ? vload(p) : z;
        __m256i d1 = (row_mask & 0x02u) ? vload(p + step) : z;
        __m256i d2 = (row_mask & 0x04u) ? vload(p + step2) : z;
        __m256i d3 = (row_mask & 0x08u) ? vload(p + step3) : z;
        d1 = vxor(d1, d0); d0 = vxor(d0, vgfmul(d1, vwl0));
        d3 = vxor(d3, d2); d2 = vxor(d2, vgfmul(d3, vwl1));
        d2 = vxor(d2, d0); d0 = vxor(d0, vgfmul(d2, vwh));
        d3 = vxor(d3, d1); d1 = vxor(d1, vgfmul(d3, vwh));
        vstore(p, d0);
        vstore(p + step, d1);
        vstore(p + step2, d2);
        vstore(p + step3, d3);
        p += 32u;
        rem -= 32u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint8_t d0 = (row_mask & 0x01u) ? p[i] : 0u;
        uint8_t d1 = (row_mask & 0x02u) ? p[step + i] : 0u;
        uint8_t d2 = (row_mask & 0x04u) ? p[step2 + i] : 0u;
        uint8_t d3 = (row_mask & 0x08u) ? p[step3 + i] : 0u;
        d1 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d1, w_lo0));
        d3 ^= d2; d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d3, w_lo1));
        d2 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d2, w_hi));
        d3 ^= d1; d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d3, w_hi));
        p[i] = d0; p[step + i] = d1; p[step2 + i] = d2; p[step3 + i] = d3;
    }
}

CHEETAH_NOINLINE_NOVEC void gfni_bfly_r4_fwd_oop_gf8_tail(uint8_t* dst,
                                                          size_t dstep,
                                                          const uint8_t* src,
                                                          size_t sstep,
                                                          uint8_t w_hi,
                                                          uint8_t w_lo0,
                                                          uint8_t w_lo1,
                                                          size_t rem) noexcept {
    const size_t ds2 = dstep * 2u, ds3 = dstep * 3u;
    const size_t ss2 = sstep * 2u, ss3 = sstep * 3u;
    GFNI_NOVEC_LOOP
    for (size_t i = 0u; i < rem; ++i) {
        uint8_t d0 = src[i];
        uint8_t d1 = src[sstep + i];
        uint8_t d2 = src[ss2 + i];
        uint8_t d3 = src[ss3 + i];
        d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d2, w_hi)); d2 ^= d0;
        d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d3, w_hi)); d3 ^= d1;
        d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d1, w_lo0)); d1 ^= d0;
        d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d3, w_lo1)); d3 ^= d2;
        dst[i] = d0; dst[dstep + i] = d1; dst[ds2 + i] = d2; dst[ds3 + i] = d3;
    }
}

// Out-of-place GF(2^8) Fused Radix-4 Forward Butterfly (4 data + 3 twiddles = 7 YMMs, 0 spills).
CHEETAH_NOINLINE void gfni_bfly_r4_fwd_oop_gf8(uint8_t* CHEETAH_RESTRICT dst,
                                               size_t dstep,
                                               const uint8_t* CHEETAH_RESTRICT src,
                                               size_t sstep,
                                               uint8_t w_hi,
                                               uint8_t w_lo0,
                                               uint8_t w_lo1,
                                               size_t len) noexcept {
    const size_t ds2 = dstep * 2u, ds3 = dstep * 3u;
    const size_t ss2 = sstep * 2u, ss3 = sstep * 3u;
    const __m256i vwh = vbcast8(w_hi);
    const __m256i vwl0 = vbcast8(w_lo0);
    const __m256i vwl1 = vbcast8(w_lo1);
    uint8_t* dp = dst;
    const uint8_t* sp = src;
    size_t rem = len;
    while (rem >= 32u) {
        __m256i d0 = vload(sp);
        __m256i d1 = vload(sp + sstep);
        __m256i d2 = vload(sp + ss2);
        __m256i d3 = vload(sp + ss3);
        d0 = vxor(d0, vgfmul(d2, vwh));
        d1 = vxor(d1, vgfmul(d3, vwh));
        d2 = vxor(d2, d0);
        d3 = vxor(d3, d1);
        d0 = vxor(d0, vgfmul(d1, vwl0));
        d1 = vxor(d1, d0);
        d2 = vxor(d2, vgfmul(d3, vwl1));
        d3 = vxor(d3, d2);
        vstore(dp, d0);
        vstore(dp + dstep, d1);
        vstore(dp + ds2, d2);
        vstore(dp + ds3, d3);
        dp += 32u;
        sp += 32u;
        rem -= 32u;
    }
    if (CHEETAH_UNLIKELY(rem > 0u)) {
        gfni_bfly_r4_fwd_oop_gf8_tail(dp, dstep, sp, sstep, w_hi, w_lo0, w_lo1, rem);
    }
}

CHEETAH_NOINLINE_NOVEC void gfni_bfly_r4_fwd_oop_gf16_tail(uint8_t* dp0,
                                                           uint8_t* dp1,
                                                           size_t dstep,
                                                           const uint8_t* sp0,
                                                           const uint8_t* sp1,
                                                           size_t sstep,
                                                           const LocTw16 tw3[3],
                                                           size_t rem) noexcept {
    const size_t ds2 = dstep * 2u, ds3 = dstep * 3u;
    const size_t ss2 = sstep * 2u, ss3 = sstep * 3u;
    GFNI_NOVEC_LOOP
    for (size_t i = 0u; i < rem; ++i) {
        uint16_t d0 = loc_gf16_pack(sp0[i], sp1[i]);
        uint16_t d1 = loc_gf16_pack(sp0[sstep + i], sp1[sstep + i]);
        uint16_t d2 = loc_gf16_pack(sp0[ss2 + i], sp1[ss2 + i]);
        uint16_t d3 = loc_gf16_pack(sp0[ss3 + i], sp1[ss3 + i]);
        d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d2, tw3[0]));
        d1 = static_cast<uint16_t>(d1 ^ loc_gf16_mul_tw(d3, tw3[0]));
        d2 ^= d0; d3 ^= d1;
        d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d1, tw3[1])); d1 ^= d0;
        d2 = static_cast<uint16_t>(d2 ^ loc_gf16_mul_tw(d3, tw3[2])); d3 ^= d2;
        dp0[i] = loc_gf16_lo(d0); dp1[i] = loc_gf16_hi(d0);
        dp0[dstep + i] = loc_gf16_lo(d1); dp1[dstep + i] = loc_gf16_hi(d1);
        dp0[ds2 + i] = loc_gf16_lo(d2); dp1[ds2 + i] = loc_gf16_hi(d2);
        dp0[ds3 + i] = loc_gf16_lo(d3); dp1[ds3 + i] = loc_gf16_hi(d3);
    }
}

// Out-of-place PhiLCH16 Fused Radix-4 Forward Butterfly (11/16 YMMs, 0 spills).
CHEETAH_NOINLINE void gfni_bfly_r4_fwd_oop_gf16(uint8_t* CHEETAH_RESTRICT dp0,
                                                uint8_t* CHEETAH_RESTRICT dp1,
                                                size_t dstep,
                                                const uint8_t* CHEETAH_RESTRICT sp0,
                                                const uint8_t* CHEETAH_RESTRICT sp1,
                                                size_t sstep,
                                                const LocTw16 tw3[3],
                                                size_t len) noexcept {
    const size_t ds2 = dstep * 2u, ds3 = dstep * 3u;
    const size_t ss2 = sstep * 2u, ss3 = sstep * 3u;
    size_t rem = len;
    while (rem >= 32u) {
        const LocTw16* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i a0l = vload(sp0);
        __m256i a0h = vload(sp1);
        __m256i a1l = vload(sp0 + sstep);
        __m256i a1h = vload(sp1 + sstep);
        __m256i a2l = vload(sp0 + ss2);
        __m256i a2h = vload(sp1 + ss2);
        __m256i a3l = vload(sp0 + ss3);
        __m256i a3h = vload(sp1 + ss3);

        {
            const __m256i vk0 = vbcast8(tw[0].k0);
            const __m256i q2 = vgfmul(a2l, vk0);
            const __m256i q3 = vgfmul(a3l, vk0);
            a0l = vxor(a0l, q2);
            a0h = vxor(a0h, q2);
            a1l = vxor(a1l, q3);
            a1h = vxor(a1h, q3);
        }
        {
            const __m256i vk1 = vbcast8(tw[0].k1);
            a0l = vxor(a0l, vgfmul(a2h, vk1));
            a1l = vxor(a1l, vgfmul(a3h, vk1));
        }
        {
            const __m256i vk2 = vbcast8(tw[0].k2);
            a0h = vxor(a0h, vgfmul(vxor(a2l, a2h), vk2));
            a1h = vxor(a1h, vgfmul(vxor(a3l, a3h), vk2));
        }
        a2l = vxor(a2l, a0l);
        a2h = vxor(a2h, a0h);
        a3l = vxor(a3l, a1l);
        a3h = vxor(a3h, a1h);

        CHEETAH_ASM_KEEP("+r"(tw));
        {
            const __m256i q0 = vgfmul(a1l, vbcast8(tw[1].k0));
            a0l = vxor(vxor(a0l, q0), vgfmul(a1h, vbcast8(tw[1].k1)));
            a0h = vxor(vxor(a0h, q0), vgfmul(vxor(a1l, a1h), vbcast8(tw[1].k2)));
            a1l = vxor(a1l, a0l);
            a1h = vxor(a1h, a0h);
            vstore(dp0, a0l);
            vstore(dp1, a0h);
            vstore(dp0 + dstep, a1l);
            vstore(dp1 + dstep, a1h);
        }

        CHEETAH_ASM_KEEP("+r"(tw));
        {
            const __m256i q0 = vgfmul(a3l, vbcast8(tw[2].k0));
            a2l = vxor(vxor(a2l, q0), vgfmul(a3h, vbcast8(tw[2].k1)));
            a2h = vxor(vxor(a2h, q0), vgfmul(vxor(a3l, a3h), vbcast8(tw[2].k2)));
            a3l = vxor(a3l, a2l);
            a3h = vxor(a3h, a2h);
            vstore(dp0 + ds2, a2l);
            vstore(dp1 + ds2, a2h);
            vstore(dp0 + ds3, a3l);
            vstore(dp1 + ds3, a3h);
        }

        dp0 += 32u; dp1 += 32u;
        sp0 += 32u; sp1 += 32u;
        rem -= 32u;
    }
    if (CHEETAH_UNLIKELY(rem > 0u)) {
        gfni_bfly_r4_fwd_oop_gf16_tail(dp0, dp1, dstep, sp0, sp1, sstep, tw3, rem);
    }
}

// Pure GF(2^8) Fused Radix-4 Forward Butterfly (4 data + 3 twiddles = 7 YMMs).
CHEETAH_NOINLINE void gfni_bfly_r4_fwd_gf8(uint8_t* CHEETAH_RESTRICT base,
                                           size_t step,
                                           uint8_t w_hi,
                                           uint8_t w_lo0,
                                           uint8_t w_lo1,
                                           size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    uint8_t* p = base;
    size_t rem = len;
    if (rem >= 32u) {
        const __m256i vwh = vbcast8(w_hi);
        const __m256i vwl0 = vbcast8(w_lo0);
        const __m256i vwl1 = vbcast8(w_lo1);
        while (rem >= 32u) {
            __m256i d0 = vload(p);
            __m256i d1 = vload(p + step);
            __m256i d2 = vload(p + step2);
            __m256i d3 = vload(p + step3);
            d0 = vxor(d0, vgfmul(d2, vwh));
            d1 = vxor(d1, vgfmul(d3, vwh));
            d2 = vxor(d2, d0);
            d3 = vxor(d3, d1);
            d0 = vxor(d0, vgfmul(d1, vwl0));
            d1 = vxor(d1, d0);
            d2 = vxor(d2, vgfmul(d3, vwl1));
            d3 = vxor(d3, d2);
            vstore(p, d0);
            vstore(p + step, d1);
            vstore(p + step2, d2);
            vstore(p + step3, d3);
            p += 32u;
            rem -= 32u;
        }
    }
    if (rem >= 16u) {
        const __m128i vwh = vbcast8_128(w_hi);
        const __m128i vwl0 = vbcast8_128(w_lo0);
        const __m128i vwl1 = vbcast8_128(w_lo1);
        __m128i d0 = vload128(p);
        __m128i d1 = vload128(p + step);
        __m128i d2 = vload128(p + step2);
        __m128i d3 = vload128(p + step3);
        d0 = vxor128(d0, vgfmul128(d2, vwh));
        d1 = vxor128(d1, vgfmul128(d3, vwh));
        d2 = vxor128(d2, d0);
        d3 = vxor128(d3, d1);
        d0 = vxor128(d0, vgfmul128(d1, vwl0));
        d1 = vxor128(d1, d0);
        d2 = vxor128(d2, vgfmul128(d3, vwl1));
        d3 = vxor128(d3, d2);
        vstore128(p, d0);
        vstore128(p + step, d1);
        vstore128(p + step2, d2);
        vstore128(p + step3, d3);
        p += 16u;
        rem -= 16u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint8_t d0 = p[i];
        uint8_t d1 = p[step + i];
        uint8_t d2 = p[step2 + i];
        uint8_t d3 = p[step3 + i];
        d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d2, w_hi)); d2 ^= d0;
        d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d3, w_hi)); d3 ^= d1;
        d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d1, w_lo0)); d1 ^= d0;
        d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d3, w_lo1)); d3 ^= d2;
        p[i] = d0; p[step + i] = d1; p[step2 + i] = d2; p[step3 + i] = d3;
    }
}

// Pure GF(2^8) Fused Radix-4 Inverse Butterfly (4 data + 3 twiddles = 7 YMMs).
CHEETAH_NOINLINE void gfni_bfly_r4_inv_gf8(uint8_t* CHEETAH_RESTRICT base,
                                           size_t step,
                                           uint8_t w_hi,
                                           uint8_t w_lo0,
                                           uint8_t w_lo1,
                                           size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    uint8_t* p = base;
    size_t rem = len;
    if (rem >= 32u) {
        const __m256i vwh = vbcast8(w_hi);
        const __m256i vwl0 = vbcast8(w_lo0);
        const __m256i vwl1 = vbcast8(w_lo1);
        while (rem >= 32u) {
            __m256i d0 = vload(p);
            __m256i d1 = vload(p + step);
            __m256i d2 = vload(p + step2);
            __m256i d3 = vload(p + step3);
            d1 = vxor(d1, d0); d0 = vxor(d0, vgfmul(d1, vwl0));
            d3 = vxor(d3, d2); d2 = vxor(d2, vgfmul(d3, vwl1));
            d2 = vxor(d2, d0); d0 = vxor(d0, vgfmul(d2, vwh));
            d3 = vxor(d3, d1); d1 = vxor(d1, vgfmul(d3, vwh));
            vstore(p, d0);
            vstore(p + step, d1);
            vstore(p + step2, d2);
            vstore(p + step3, d3);
            p += 32u;
            rem -= 32u;
        }
    }
    if (rem >= 16u) {
        const __m128i vwh = vbcast8_128(w_hi);
        const __m128i vwl0 = vbcast8_128(w_lo0);
        const __m128i vwl1 = vbcast8_128(w_lo1);
        __m128i d0 = vload128(p);
        __m128i d1 = vload128(p + step);
        __m128i d2 = vload128(p + step2);
        __m128i d3 = vload128(p + step3);
        d1 = vxor128(d1, d0); d0 = vxor128(d0, vgfmul128(d1, vwl0));
        d3 = vxor128(d3, d2); d2 = vxor128(d2, vgfmul128(d3, vwl1));
        d2 = vxor128(d2, d0); d0 = vxor128(d0, vgfmul128(d2, vwh));
        d3 = vxor128(d3, d1); d1 = vxor128(d1, vgfmul128(d3, vwh));
        vstore128(p, d0);
        vstore128(p + step, d1);
        vstore128(p + step2, d2);
        vstore128(p + step3, d3);
        p += 16u;
        rem -= 16u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint8_t d0 = p[i];
        uint8_t d1 = p[step + i];
        uint8_t d2 = p[step2 + i];
        uint8_t d3 = p[step3 + i];
        d1 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d1, w_lo0));
        d3 ^= d2; d2 = static_cast<uint8_t>(d2 ^ loc_gf8_mul(d3, w_lo1));
        d2 ^= d0; d0 = static_cast<uint8_t>(d0 ^ loc_gf8_mul(d2, w_hi));
        d3 ^= d1; d1 = static_cast<uint8_t>(d1 ^ loc_gf8_mul(d3, w_hi));
        p[i] = d0; p[step + i] = d1; p[step2 + i] = d2; p[step3 + i] = d3;
    }
}

// PhiLCH16 Fused Radix-4 Forward Butterfly:
//   4 pts x 2 planes = 8 data YMMs + pinned tw3 + early (a0,a1) store -> peak 11/16 YMMs, 0 spills!
//   tw3 = {w_hi, w_lo0, w_lo1}.
template <bool ZHi>
CHEETAH_NOINLINE void gfni_bfly_r4_fwd_gf16(uint8_t* CHEETAH_RESTRICT p0,
                                            uint8_t* CHEETAH_RESTRICT p1,
                                            size_t step,
                                            const LocTw16 tw3[3],
                                            size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    size_t rem = len;
    if (rem >= 32u) {
        const __m256i vhi0 = ZHi ? _mm256_setzero_si256() : vbcast8(tw3[0].k0);
        const __m256i vhi1 = ZHi ? _mm256_setzero_si256() : vbcast8(tw3[0].k1);
        const __m256i vhi2 = ZHi ? _mm256_setzero_si256() : vbcast8(tw3[0].k2);
        while (rem >= 32u) {
            const LocTw16* tw = tw3;
            CHEETAH_ASM_KEEP("+r"(tw));
            __m256i a0l = vload(p0);
            __m256i a0h = vload(p1);
            __m256i a1l = vload(p0 + step);
            __m256i a1h = vload(p1 + step);
            __m256i a2l = vload(p0 + step2);
            __m256i a2h = vload(p1 + step2);
            __m256i a3l = vload(p0 + step3);
            __m256i a3h = vload(p1 + step3);

            if constexpr (!ZHi) {
                const __m256i q2 = vgfmul(a2l, vhi0);
                const __m256i q3 = vgfmul(a3l, vhi0);
                a0l = vxor(vxor(a0l, q2), vgfmul(a2h, vhi1));
                a1l = vxor(vxor(a1l, q3), vgfmul(a3h, vhi1));
                a0h = vxor(vxor(a0h, q2), vgfmul(vxor(a2l, a2h), vhi2));
                a1h = vxor(vxor(a1h, q3), vgfmul(vxor(a3l, a3h), vhi2));
            }
            a2l = vxor(a2l, a0l);
            a2h = vxor(a2h, a0h);
            a3l = vxor(a3l, a1l);
            a3h = vxor(a3h, a1h);

            CHEETAH_ASM_KEEP("+r"(tw));
            {
                const __m256i q0 = vgfmul(a1l, vbcast8(tw[1].k0));
                a0l = vxor(vxor(a0l, q0), vgfmul(a1h, vbcast8(tw[1].k1)));
                a0h = vxor(vxor(a0h, q0), vgfmul(vxor(a1l, a1h), vbcast8(tw[1].k2)));
                a1l = vxor(a1l, a0l);
                a1h = vxor(a1h, a0h);
                vstore(p0, a0l);
                vstore(p1, a0h);
                vstore(p0 + step, a1l);
                vstore(p1 + step, a1h);
            }

            CHEETAH_ASM_KEEP("+r"(tw));
            {
                const __m256i q0 = vgfmul(a3l, vbcast8(tw[2].k0));
                a2l = vxor(vxor(a2l, q0), vgfmul(a3h, vbcast8(tw[2].k1)));
                a2h = vxor(vxor(a2h, q0), vgfmul(vxor(a3l, a3h), vbcast8(tw[2].k2)));
                a3l = vxor(a3l, a2l);
                a3h = vxor(a3h, a2h);
                vstore(p0 + step2, a2l);
                vstore(p1 + step2, a2h);
                vstore(p0 + step3, a3l);
                vstore(p1 + step3, a3h);
            }

            p0 += 32u;
            p1 += 32u;
            rem -= 32u;
        }
    }
    if (rem >= 16u) {
        const LocTw16* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m128i a0l = vload128(p0);
        __m128i a0h = vload128(p1);
        __m128i a1l = vload128(p0 + step);
        __m128i a1h = vload128(p1 + step);
        __m128i a2l = vload128(p0 + step2);
        __m128i a2h = vload128(p1 + step2);
        __m128i a3l = vload128(p0 + step3);
        __m128i a3h = vload128(p1 + step3);
        if constexpr (!ZHi) {
            const __m128i vhi0 = vbcast8_128(tw[0].k0);
            const __m128i vhi1 = vbcast8_128(tw[0].k1);
            const __m128i vhi2 = vbcast8_128(tw[0].k2);
            const __m128i q2 = vgfmul128(a2l, vhi0);
            const __m128i q3 = vgfmul128(a3l, vhi0);
            a0l = vxor128(vxor128(a0l, q2), vgfmul128(a2h, vhi1));
            a1l = vxor128(vxor128(a1l, q3), vgfmul128(a3h, vhi1));
            a0h = vxor128(vxor128(a0h, q2), vgfmul128(vxor128(a2l, a2h), vhi2));
            a1h = vxor128(vxor128(a1h, q3), vgfmul128(vxor128(a3l, a3h), vhi2));
        }
        a2l = vxor128(a2l, a0l); a2h = vxor128(a2h, a0h);
        a3l = vxor128(a3l, a1l); a3h = vxor128(a3h, a1h);
        CHEETAH_ASM_KEEP("+r"(tw));
        {
            const __m128i q0 = vgfmul128(a1l, vbcast8_128(tw[1].k0));
            a0l = vxor128(vxor128(a0l, q0), vgfmul128(a1h, vbcast8_128(tw[1].k1)));
            a0h = vxor128(vxor128(a0h, q0), vgfmul128(vxor128(a1l, a1h), vbcast8_128(tw[1].k2)));
            a1l = vxor128(a1l, a0l); a1h = vxor128(a1h, a0h);
            vstore128(p0, a0l); vstore128(p1, a0h);
            vstore128(p0 + step, a1l); vstore128(p1 + step, a1h);
        }
        CHEETAH_ASM_KEEP("+r"(tw));
        {
            const __m128i q0 = vgfmul128(a3l, vbcast8_128(tw[2].k0));
            a2l = vxor128(vxor128(a2l, q0), vgfmul128(a3h, vbcast8_128(tw[2].k1)));
            a2h = vxor128(vxor128(a2h, q0), vgfmul128(vxor128(a3l, a3h), vbcast8_128(tw[2].k2)));
            a3l = vxor128(a3l, a2l); a3h = vxor128(a3h, a2h);
            vstore128(p0 + step2, a2l); vstore128(p1 + step2, a2h);
            vstore128(p0 + step3, a3l); vstore128(p1 + step3, a3h);
        }
        p0 += 16u;
        p1 += 16u;
        rem -= 16u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint16_t d0 = loc_gf16_pack(p0[i], p1[i]);
        uint16_t d1 = loc_gf16_pack(p0[step + i], p1[step + i]);
        uint16_t d2 = loc_gf16_pack(p0[step2 + i], p1[step2 + i]);
        uint16_t d3 = loc_gf16_pack(p0[step3 + i], p1[step3 + i]);
        if constexpr (!ZHi) {
            d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d2, tw3[0]));
            d1 = static_cast<uint16_t>(d1 ^ loc_gf16_mul_tw(d3, tw3[0]));
        }
        d2 ^= d0; d3 ^= d1;
        d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d1, tw3[1])); d1 ^= d0;
        d2 = static_cast<uint16_t>(d2 ^ loc_gf16_mul_tw(d3, tw3[2])); d3 ^= d2;
        p0[i] = loc_gf16_lo(d0); p1[i] = loc_gf16_hi(d0);
        p0[step + i] = loc_gf16_lo(d1); p1[step + i] = loc_gf16_hi(d1);
        p0[step2 + i] = loc_gf16_lo(d2); p1[step2 + i] = loc_gf16_hi(d2);
        p0[step3 + i] = loc_gf16_lo(d3); p1[step3 + i] = loc_gf16_hi(d3);
    }
}

// PhiLCH16 Fused Radix-4 Inverse Butterfly:
//   Half 0 runs before loading (a2, a3) -> peak 11/16 YMMs, 0 spills!
template <bool ZHi>
CHEETAH_NOINLINE void gfni_bfly_r4_inv_gf16(uint8_t* CHEETAH_RESTRICT p0,
                                            uint8_t* CHEETAH_RESTRICT p1,
                                            size_t step,
                                            const LocTw16 tw3[3],
                                            size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    size_t rem = len;
    while (rem >= 32u) {
        const LocTw16* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i a0l = vload(p0);
        __m256i a0h = vload(p1);
        __m256i a1l = vxor(a0l, vload(p0 + step));
        __m256i a1h = vxor(a0h, vload(p1 + step));
        // Stage lo half 0: tw[1] on (0,1)
        {
            const __m256i q0 = vgfmul(a1l, vbcast8(tw[1].k0));
            a0l = vxor(vxor(a0l, q0), vgfmul(a1h, vbcast8(tw[1].k1)));
            a0h = vxor(vxor(a0h, q0), vgfmul(vxor(a1l, a1h), vbcast8(tw[1].k2)));
        }

        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i a2l = vload(p0 + step2);
        __m256i a2h = vload(p1 + step2);
        __m256i a3l = vxor(a2l, vload(p0 + step3));
        __m256i a3h = vxor(a2h, vload(p1 + step3));
        // Stage lo half 1: tw[2] on (2,3)
        {
            const __m256i q0 = vgfmul(a3l, vbcast8(tw[2].k0));
            a2l = vxor(vxor(a2l, q0), vgfmul(a3h, vbcast8(tw[2].k1)));
            a2h = vxor(vxor(a2h, q0), vgfmul(vxor(a3l, a3h), vbcast8(tw[2].k2)));
        }

        // Stage hi (dist 2): pinned tw[0] across (0,2) and (1,3) -> peak 11/16 YMMs, 0 spills!
        a2l = vxor(a2l, a0l);
        a2h = vxor(a2h, a0h);
        a3l = vxor(a3l, a1l);
        a3h = vxor(a3h, a1h);
        if constexpr (!ZHi) {
            CHEETAH_ASM_KEEP("+r"(tw));
            {
                const __m256i vk0 = vbcast8(tw[0].k0);
                const __m256i q2 = vgfmul(a2l, vk0);
                const __m256i q3 = vgfmul(a3l, vk0);
                a0l = vxor(a0l, q2);
                a0h = vxor(a0h, q2);
                a1l = vxor(a1l, q3);
                a1h = vxor(a1h, q3);
            }
            {
                const __m256i vk1 = vbcast8(tw[0].k1);
                a0l = vxor(a0l, vgfmul(a2h, vk1));
                a1l = vxor(a1l, vgfmul(a3h, vk1));
            }
            {
                const __m256i vk2 = vbcast8(tw[0].k2);
                a0h = vxor(a0h, vgfmul(vxor(a2l, a2h), vk2));
                a1h = vxor(a1h, vgfmul(vxor(a3l, a3h), vk2));
            }
        }

        vstore(p0, a0l);
        vstore(p1, a0h);
        vstore(p0 + step, a1l);
        vstore(p1 + step, a1h);
        vstore(p0 + step2, a2l);
        vstore(p1 + step2, a2h);
        vstore(p0 + step3, a3l);
        vstore(p1 + step3, a3h);

        p0 += 32u;
        p1 += 32u;
        rem -= 32u;
    }
    if (rem >= 16u) {
        const LocTw16* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m128i a0l = vload128(p0);
        __m128i a0h = vload128(p1);
        __m128i a1l = vxor128(a0l, vload128(p0 + step));
        __m128i a1h = vxor128(a0h, vload128(p1 + step));
        {
            const __m128i q0 = vgfmul128(a1l, vbcast8_128(tw[1].k0));
            a0l = vxor128(vxor128(a0l, q0), vgfmul128(a1h, vbcast8_128(tw[1].k1)));
            a0h = vxor128(vxor128(a0h, q0), vgfmul128(vxor128(a1l, a1h), vbcast8_128(tw[1].k2)));
        }
        CHEETAH_ASM_KEEP("+r"(tw));
        __m128i a2l = vload128(p0 + step2);
        __m128i a2h = vload128(p1 + step2);
        __m128i a3l = vxor128(a2l, vload128(p0 + step3));
        __m128i a3h = vxor128(a2h, vload128(p1 + step3));
        {
            const __m128i q0 = vgfmul128(a3l, vbcast8_128(tw[2].k0));
            a2l = vxor128(vxor128(a2l, q0), vgfmul128(a3h, vbcast8_128(tw[2].k1)));
            a2h = vxor128(vxor128(a2h, q0), vgfmul128(vxor128(a3l, a3h), vbcast8_128(tw[2].k2)));
        }
        a2l = vxor128(a2l, a0l); a2h = vxor128(a2h, a0h);
        a3l = vxor128(a3l, a1l); a3h = vxor128(a3h, a1h);
        if constexpr (!ZHi) {
            CHEETAH_ASM_KEEP("+r"(tw));
            {
                const __m128i vk0 = vbcast8_128(tw[0].k0);
                const __m128i q2 = vgfmul128(a2l, vk0);
                const __m128i q3 = vgfmul128(a3l, vk0);
                a0l = vxor128(a0l, q2); a0h = vxor128(a0h, q2);
                a1l = vxor128(a1l, q3); a1h = vxor128(a1h, q3);
            }
            {
                const __m128i vk1 = vbcast8_128(tw[0].k1);
                a0l = vxor128(a0l, vgfmul128(a2h, vk1));
                a1l = vxor128(a1l, vgfmul128(a3h, vk1));
            }
            {
                const __m128i vk2 = vbcast8_128(tw[0].k2);
                a0h = vxor128(a0h, vgfmul128(vxor128(a2l, a2h), vk2));
                a1h = vxor128(a1h, vgfmul128(vxor128(a3l, a3h), vk2));
            }
        }
        vstore128(p0, a0l); vstore128(p1, a0h);
        vstore128(p0 + step, a1l); vstore128(p1 + step, a1h);
        vstore128(p0 + step2, a2l); vstore128(p1 + step2, a2h);
        vstore128(p0 + step3, a3l); vstore128(p1 + step3, a3h);
        p0 += 16u;
        p1 += 16u;
        rem -= 16u;
    }
    for (size_t i = 0u; i < rem; ++i) {
        uint16_t d0 = loc_gf16_pack(p0[i], p1[i]);
        uint16_t d1 = loc_gf16_pack(p0[step + i], p1[step + i]);
        uint16_t d2 = loc_gf16_pack(p0[step2 + i], p1[step2 + i]);
        uint16_t d3 = loc_gf16_pack(p0[step3 + i], p1[step3 + i]);
        d1 ^= d0; d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d1, tw3[1]));
        d3 ^= d2; d2 = static_cast<uint16_t>(d2 ^ loc_gf16_mul_tw(d3, tw3[2]));
        d2 ^= d0; d3 ^= d1;
        if constexpr (!ZHi) {
            d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d2, tw3[0]));
            d1 = static_cast<uint16_t>(d1 ^ loc_gf16_mul_tw(d3, tw3[0]));
        }
        p0[i] = loc_gf16_lo(d0); p1[i] = loc_gf16_hi(d0);
        p0[step + i] = loc_gf16_lo(d1); p1[step + i] = loc_gf16_hi(d1);
        p0[step2 + i] = loc_gf16_lo(d2); p1[step2 + i] = loc_gf16_hi(d2);
        p0[step3 + i] = loc_gf16_lo(d3); p1[step3 + i] = loc_gf16_hi(d3);
    }
}

CHEETAH_NOINLINE_NOVEC void gfni_bfly_r4_inv_masked_gf16_tail(uint8_t* p0,
                                                              uint8_t* p1,
                                                              size_t step,
                                                              const LocTw16 tw3[3],
                                                              uint8_t row_mask,
                                                              size_t rem) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    GFNI_NOVEC_LOOP
    for (size_t i = 0u; i < rem; ++i) {
        uint16_t d0 = (row_mask & 0x01u) ? loc_gf16_pack(p0[i], p1[i]) : 0u;
        uint16_t d1 = (row_mask & 0x02u) ? loc_gf16_pack(p0[step + i], p1[step + i]) : 0u;
        uint16_t d2 = (row_mask & 0x04u) ? loc_gf16_pack(p0[step2 + i], p1[step2 + i]) : 0u;
        uint16_t d3 = (row_mask & 0x08u) ? loc_gf16_pack(p0[step3 + i], p1[step3 + i]) : 0u;
        d1 ^= d0; d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d1, tw3[1]));
        d3 ^= d2; d2 = static_cast<uint16_t>(d2 ^ loc_gf16_mul_tw(d3, tw3[2]));
        d2 ^= d0; d3 ^= d1;
        d0 = static_cast<uint16_t>(d0 ^ loc_gf16_mul_tw(d2, tw3[0]));
        d1 = static_cast<uint16_t>(d1 ^ loc_gf16_mul_tw(d3, tw3[0]));
        p0[i] = loc_gf16_lo(d0); p1[i] = loc_gf16_hi(d0);
        p0[step + i] = loc_gf16_lo(d1); p1[step + i] = loc_gf16_hi(d1);
        p0[step2 + i] = loc_gf16_lo(d2); p1[step2 + i] = loc_gf16_hi(d2);
        p0[step3 + i] = loc_gf16_lo(d3); p1[step3 + i] = loc_gf16_hi(d3);
    }
}

// PhiLCH16 Partial-Mask Fused Radix-4 Inverse Butterfly (loads only active rows, 0 spills).
CHEETAH_NOINLINE void gfni_bfly_r4_inv_masked_gf16(uint8_t* CHEETAH_RESTRICT p0,
                                                   uint8_t* CHEETAH_RESTRICT p1,
                                                   size_t step,
                                                   const LocTw16 tw3[3],
                                                   uint8_t row_mask,
                                                   size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    size_t rem = len;
    while (rem >= 32u) {
        const LocTw16* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i a0l = (row_mask & 0x01u) ? vload(p0) : _mm256_setzero_si256();
        __m256i a0h = (row_mask & 0x01u) ? vload(p1) : _mm256_setzero_si256();
        __m256i a1l = (row_mask & 0x02u) ? vxor(a0l, vload(p0 + step)) : a0l;
        __m256i a1h = (row_mask & 0x02u) ? vxor(a0h, vload(p1 + step)) : a0h;
        {
            const __m256i q0 = vgfmul(a1l, vbcast8(tw[1].k0));
            a0l = vxor(vxor(a0l, q0), vgfmul(a1h, vbcast8(tw[1].k1)));
            a0h = vxor(vxor(a0h, q0), vgfmul(vxor(a1l, a1h), vbcast8(tw[1].k2)));
        }

        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i a2l = (row_mask & 0x04u) ? vload(p0 + step2) : _mm256_setzero_si256();
        __m256i a2h = (row_mask & 0x04u) ? vload(p1 + step2) : _mm256_setzero_si256();
        __m256i a3l = (row_mask & 0x08u) ? vxor(a2l, vload(p0 + step3)) : a2l;
        __m256i a3h = (row_mask & 0x08u) ? vxor(a2h, vload(p1 + step3)) : a2h;
        {
            const __m256i q0 = vgfmul(a3l, vbcast8(tw[2].k0));
            a2l = vxor(vxor(a2l, q0), vgfmul(a3h, vbcast8(tw[2].k1)));
            a2h = vxor(vxor(a2h, q0), vgfmul(vxor(a3l, a3h), vbcast8(tw[2].k2)));
        }

        a2l = vxor(a2l, a0l);
        a2h = vxor(a2h, a0h);
        a3l = vxor(a3l, a1l);
        a3h = vxor(a3h, a1h);
        CHEETAH_ASM_KEEP("+r"(tw));
        {
            const __m256i vk0 = vbcast8(tw[0].k0);
            const __m256i q2 = vgfmul(a2l, vk0);
            const __m256i q3 = vgfmul(a3l, vk0);
            a0l = vxor(a0l, q2);
            a0h = vxor(a0h, q2);
            a1l = vxor(a1l, q3);
            a1h = vxor(a1h, q3);
        }
        {
            const __m256i vk1 = vbcast8(tw[0].k1);
            a0l = vxor(a0l, vgfmul(a2h, vk1));
            a1l = vxor(a1l, vgfmul(a3h, vk1));
        }
        {
            const __m256i vk2 = vbcast8(tw[0].k2);
            a0h = vxor(a0h, vgfmul(vxor(a2l, a2h), vk2));
            a1h = vxor(a1h, vgfmul(vxor(a3l, a3h), vk2));
        }

        vstore(p0, a0l);
        vstore(p1, a0h);
        vstore(p0 + step, a1l);
        vstore(p1 + step, a1h);
        vstore(p0 + step2, a2l);
        vstore(p1 + step2, a2h);
        vstore(p0 + step3, a3l);
        vstore(p1 + step3, a3h);

        p0 += 32u;
        p1 += 32u;
        rem -= 32u;
    }
    if (CHEETAH_UNLIKELY(rem > 0u)) {
        gfni_bfly_r4_inv_masked_gf16_tail(p0, p1, step, tw3, row_mask, rem);
    }
}

// ============================================================================
// 5. Stage Runners & Full LCH / PhiLCH Forward & Inverse Transforms
// ============================================================================

// Run 3 consecutive Tier-8 stages (st, st+1, st+2) on a single plane `p0` across 2^log_n rows.
void run_tier8_r8_plane(uint8_t* p0,
                        size_t row_stride,
                        uint32_t log_n,
                        uint32_t st,
                        uint32_t shift32,
                        size_t sb,
                        size_t len,
                        bool forward) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t q_step = uint32_t{1u} << st;
    const uint32_t blk_rows = q_step << 3u;
    const uint32_t num_g = n >> (st + 3u);
    const size_t step_bytes = static_cast<size_t>(q_step) * row_stride;

    const uint8_t d_mid = static_cast<uint8_t>(kLocTowerLchTables.s_basis[st + 1u][st + 2u]);
    const uint8_t d_lo1 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[st][st + 1u]);
    const uint8_t d_lo2 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[st][st + 2u]);

    uint8_t w_hi = static_cast<uint8_t>(loc_eval_s_gf32(st + 2u, shift32));
    uint8_t w_mid0 = static_cast<uint8_t>(loc_eval_s_gf32(st + 1u, shift32));
    uint8_t w_lo0 = static_cast<uint8_t>(loc_eval_s_gf32(st, shift32));

    uint8_t ctz_hi[kMaxFftDim]{};
    uint8_t ctz_mid[kMaxFftDim]{};
    uint8_t ctz_lo[kMaxFftDim]{};
    {
        uint32_t acc_hi = 0u, acc_mid = 0u, acc_lo = 0u;
        const uint32_t g_bits = (log_n > st + 3u) ? (log_n - (st + 3u)) : 0u;
        for (uint32_t b = 0u; b < g_bits && (st + 3u + b) < kMaxFftDim; ++b) {
            const uint32_t col = st + 3u + b;
            acc_hi ^= kLocTowerLchTables.s_basis[st + 2u][col];
            acc_mid ^= kLocTowerLchTables.s_basis[st + 1u][col];
            acc_lo ^= kLocTowerLchTables.s_basis[st][col];
            ctz_hi[b] = static_cast<uint8_t>(acc_hi);
            ctz_mid[b] = static_cast<uint8_t>(acc_mid);
            ctz_lo[b] = static_cast<uint8_t>(acc_lo);
        }
    }

    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) {
            const uint32_t ctz = static_cast<uint32_t>(loc_ctz(g));
            w_hi = static_cast<uint8_t>(w_hi ^ ctz_hi[ctz]);
            w_mid0 = static_cast<uint8_t>(w_mid0 ^ ctz_mid[ctz]);
            w_lo0 = static_cast<uint8_t>(w_lo0 ^ ctz_lo[ctz]);
        }
        uint8_t tw7[7];
        tw7[0] = w_hi;
        tw7[1] = w_mid0;
        tw7[2] = static_cast<uint8_t>(w_mid0 ^ d_mid);
        tw7[3] = w_lo0;
        tw7[4] = static_cast<uint8_t>(w_lo0 ^ d_lo1);
        tw7[5] = static_cast<uint8_t>(w_lo0 ^ d_lo2);
        tw7[6] = static_cast<uint8_t>(tw7[4] ^ d_lo2);

        const size_t base_row = static_cast<size_t>(g) * blk_rows;
        if (forward) {
            if (w_hi == 0u) {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    gfni_bfly_r8_fwd_gf8<true>(p0 + (base_row + i) * row_stride + sb, step_bytes,
                                               tw7, len);
                }
            } else {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    gfni_bfly_r8_fwd_gf8<false>(p0 + (base_row + i) * row_stride + sb, step_bytes,
                                                tw7, len);
                }
            }
        } else {
            if (w_hi == 0u) {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    gfni_bfly_r8_inv_gf8<true>(p0 + (base_row + i) * row_stride + sb, step_bytes,
                                               tw7, len);
                }
            } else {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    gfni_bfly_r8_inv_gf8<false>(p0 + (base_row + i) * row_stride + sb, step_bytes,
                                                tw7, len);
                }
            }
        }
    }
}

void run_tier8_r4_plane(uint8_t* p0,
                        size_t row_stride,
                        uint32_t log_n,
                        uint32_t st,
                        uint32_t shift32,
                        size_t sb,
                        size_t len,
                        bool forward) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t q_step = uint32_t{1u} << st;
    const uint32_t blk_rows = q_step << 2u;
    const uint32_t num_g = n >> (st + 2u);
    const size_t step_bytes = static_cast<size_t>(q_step) * row_stride;
    const uint8_t d_lo = static_cast<uint8_t>(kLocTowerLchTables.s_basis[st][st + 1u]);

    uint8_t w_hi = static_cast<uint8_t>(loc_eval_s_gf32(st + 1u, shift32));
    uint8_t w_lo0 = static_cast<uint8_t>(loc_eval_s_gf32(st, shift32));

    uint8_t ctz_hi[kMaxFftDim]{};
    uint8_t ctz_lo[kMaxFftDim]{};
    {
        uint32_t acc_hi = 0u, acc_lo = 0u;
        const uint32_t g_bits = (log_n > st + 2u) ? (log_n - (st + 2u)) : 0u;
        for (uint32_t b = 0u; b < g_bits && (st + 2u + b) < kMaxFftDim; ++b) {
            const uint32_t col = st + 2u + b;
            acc_hi ^= kLocTowerLchTables.s_basis[st + 1u][col];
            acc_lo ^= kLocTowerLchTables.s_basis[st][col];
            ctz_hi[b] = static_cast<uint8_t>(acc_hi);
            ctz_lo[b] = static_cast<uint8_t>(acc_lo);
        }
    }

    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) {
            const uint32_t ctz = static_cast<uint32_t>(loc_ctz(g));
            w_hi = static_cast<uint8_t>(w_hi ^ ctz_hi[ctz]);
            w_lo0 = static_cast<uint8_t>(w_lo0 ^ ctz_lo[ctz]);
        }
        const uint8_t w_lo1 = static_cast<uint8_t>(w_lo0 ^ d_lo);
        const size_t base_row = static_cast<size_t>(g) * blk_rows;
        if (forward) {
            for (uint32_t i = 0u; i < q_step; ++i) {
                gfni_bfly_r4_fwd_gf8(p0 + (base_row + i) * row_stride + sb, step_bytes, w_hi, w_lo0,
                                     w_lo1, len);
            }
        } else {
            for (uint32_t i = 0u; i < q_step; ++i) {
                gfni_bfly_r4_inv_gf8(p0 + (base_row + i) * row_stride + sb, step_bytes, w_hi, w_lo0,
                                     w_lo1, len);
            }
        }
    }
}

void run_tier8_r2_plane(uint8_t* p0,
                        size_t row_stride,
                        uint32_t log_n,
                        uint32_t st,
                        uint32_t shift32,
                        size_t sb,
                        size_t len,
                        bool forward) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t step = half << 1u;
    const uint32_t num_g = n >> (st + 1u);
    uint8_t tw = static_cast<uint8_t>(loc_eval_s_gf32(st, shift32));
    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) {
            tw = static_cast<uint8_t>(
                tw ^ static_cast<uint8_t>(loc_lch_twiddle_diff(st, static_cast<uint32_t>(loc_ctz(g)))));
        }
        const size_t base = static_cast<size_t>(g) * step;
        if (forward) {
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_bfly_r2_fwd_gf8(p0 + (base + i) * row_stride + sb,
                                     p0 + (base + i + half) * row_stride + sb, tw, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_bfly_r2_inv_gf8(p0 + (base + i) * row_stride + sb,
                                     p0 + (base + i + half) * row_stride + sb, tw, len);
            }
        }
    }
}

// Run 2 consecutive Tier-16 stages (st, st+1) on a plane pair (p0, p1) across 2^log_n rows.
void run_tier16_r4_pair(uint8_t* p0,
                        uint8_t* p1,
                        size_t row_stride,
                        uint32_t log_n,
                        uint32_t st,
                        uint32_t shift32,
                        size_t sb,
                        size_t len,
                        bool forward) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t q_step = uint32_t{1u} << st;
    const uint32_t blk_rows = q_step << 2u;
    const uint32_t num_g = n >> (st + 2u);
    const size_t step_bytes = static_cast<size_t>(q_step) * row_stride;
    const uint16_t d_lo = static_cast<uint16_t>(kLocTowerLchTables.s_basis[st][st + 1u]);

    uint16_t w_hi = static_cast<uint16_t>(loc_eval_s_gf32(st + 1u, shift32));
    uint16_t w_lo0 = static_cast<uint16_t>(loc_eval_s_gf32(st, shift32));

    uint16_t ctz_hi[kMaxFftDim]{};
    uint16_t ctz_lo[kMaxFftDim]{};
    {
        uint32_t acc_hi = 0u, acc_lo = 0u;
        const uint32_t g_bits = (log_n > st + 2u) ? (log_n - (st + 2u)) : 0u;
        for (uint32_t b = 0u; b < g_bits && (st + 2u + b) < kMaxFftDim; ++b) {
            const uint32_t col = st + 2u + b;
            acc_hi ^= kLocTowerLchTables.s_basis[st + 1u][col];
            acc_lo ^= kLocTowerLchTables.s_basis[st][col];
            ctz_hi[b] = static_cast<uint16_t>(acc_hi);
            ctz_lo[b] = static_cast<uint16_t>(acc_lo);
        }
    }

    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) {
            const uint32_t ctz = static_cast<uint32_t>(loc_ctz(g));
            w_hi = static_cast<uint16_t>(w_hi ^ ctz_hi[ctz]);
            w_lo0 = static_cast<uint16_t>(w_lo0 ^ ctz_lo[ctz]);
        }
        const uint16_t w_lo1 = static_cast<uint16_t>(w_lo0 ^ d_lo);
        LocTw16 tw3[3] = {
            loc_make_tw16(w_hi),
            loc_make_tw16(w_lo0),
            loc_make_tw16(w_lo1),
        };
        const size_t base_row = static_cast<size_t>(g) * blk_rows;
        if (forward) {
            if (w_hi == 0u) {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    const size_t off = (base_row + i) * row_stride + sb;
                    gfni_bfly_r4_fwd_gf16<true>(p0 + off, p1 + off, step_bytes, tw3, len);
                }
            } else {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    const size_t off = (base_row + i) * row_stride + sb;
                    gfni_bfly_r4_fwd_gf16<false>(p0 + off, p1 + off, step_bytes, tw3, len);
                }
            }
        } else {
            if (w_hi == 0u) {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    const size_t off = (base_row + i) * row_stride + sb;
                    gfni_bfly_r4_inv_gf16<true>(p0 + off, p1 + off, step_bytes, tw3, len);
                }
            } else {
                for (uint32_t i = 0u; i < q_step; ++i) {
                    const size_t off = (base_row + i) * row_stride + sb;
                    gfni_bfly_r4_inv_gf16<false>(p0 + off, p1 + off, step_bytes, tw3, len);
                }
            }
        }
    }
}

void run_tier16_r2_pair(uint8_t* p0,
                        uint8_t* p1,
                        size_t row_stride,
                        uint32_t log_n,
                        uint32_t st,
                        uint32_t shift32,
                        size_t sb,
                        size_t len,
                        bool forward) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t step = half << 1u;
    const uint32_t num_g = n >> (st + 1u);
    uint16_t tw = static_cast<uint16_t>(loc_eval_s_gf32(st, shift32));
    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) {
            tw = static_cast<uint16_t>(
                tw ^ static_cast<uint16_t>(loc_lch_twiddle_diff(st, static_cast<uint32_t>(loc_ctz(g)))));
        }
        const size_t base = static_cast<size_t>(g) * step;
        if (forward) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = (base + i) * row_stride + sb;
                const size_t oy = (base + i + half) * row_stride + sb;
                gfni_bfly_r2_fwd_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, tw, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = (base + i) * row_stride + sb;
                const size_t oy = (base + i + half) * row_stride + sb;
                gfni_bfly_r2_inv_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, tw, len);
            }
        }
    }
}

void run_tier32_r2_quad(PlaneSlab slab,
                        uint32_t log_n,
                        uint32_t st,
                        uint32_t shift32,
                        size_t sb,
                        size_t len,
                        bool forward) noexcept {
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t step = half << 1u;
    const uint32_t num_g = n >> (st + 1u);
    uint32_t tw = loc_eval_s_gf32(st, shift32);
    for (uint32_t g = 0u; g < num_g; ++g) {
        if (g > 0u) {
            tw ^= loc_lch_twiddle_diff(st, static_cast<uint32_t>(loc_ctz(g)));
        }
        const size_t base = static_cast<size_t>(g) * step;
        if ((tw >> 8u) == 0u) {
            const uint8_t w8 = static_cast<uint8_t>(tw);
            for (int q = 0; q < 4; ++q) {
                if (forward) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        gfni_bfly_r2_fwd_gf8(slab.p[q] + (base + i) * slab.row_stride + sb,
                                             slab.p[q] + (base + i + half) * slab.row_stride + sb,
                                             w8, len);
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        gfni_bfly_r2_inv_gf8(slab.p[q] + (base + i) * slab.row_stride + sb,
                                             slab.p[q] + (base + i + half) * slab.row_stride + sb,
                                             w8, len);
                    }
                }
            }
        } else if ((tw >> 16u) == 0u) {
            const uint16_t w16 = static_cast<uint16_t>(tw);
            if (forward) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = (base + i) * slab.row_stride + sb;
                    const size_t oy = (base + i + half) * slab.row_stride + sb;
                    gfni_bfly_r2_fwd_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                          slab.p[1] + oy, w16, len);
                    gfni_bfly_r2_fwd_gf16(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy,
                                          slab.p[3] + oy, w16, len);
                }
            } else {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = (base + i) * slab.row_stride + sb;
                    const size_t oy = (base + i + half) * slab.row_stride + sb;
                    gfni_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                          slab.p[1] + oy, w16, len);
                    gfni_bfly_r2_inv_gf16(slab.p[2] + ox, slab.p[3] + ox, slab.p[2] + oy,
                                          slab.p[3] + oy, w16, len);
                }
            }
        } else {
            const LocLinTw32 ltw = loc_make_lin_tw32(tw);
            if (forward) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = (base + i) * slab.row_stride + sb;
                    const size_t oy = (base + i + half) * slab.row_stride + sb;
                    gfni_bfly_r2_fwd_gf32_core(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                               slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                               slab.p[2] + oy, slab.p[3] + oy, ltw, tw, len);
                }
            } else {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = (base + i) * slab.row_stride + sb;
                    const size_t oy = (base + i + half) * slab.row_stride + sb;
                    gfni_bfly_r2_inv_gf32_core(slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox,
                                               slab.p[3] + ox, slab.p[0] + oy, slab.p[1] + oy,
                                               slab.p[2] + oy, slab.p[3] + oy, ltw, tw, len);
                }
            }
        }
    }
}

// Run a contiguous range of stages [st_lo, st_hi) (0 <= st_lo < st_hi <= log_n)
// on a single GF(2^8) plane using Fused R8 / R4 / R2.
void run_stages_gf8(uint8_t* p0,
                    size_t row_stride,
                    uint32_t log_n,
                    uint32_t st_lo,
                    uint32_t st_hi,
                    uint32_t shift32,
                    size_t sb,
                    size_t len,
                    bool forward) noexcept {
    if (forward) {
        uint32_t cur = st_hi;
        while (cur > st_lo) {
            const uint32_t rem = cur - st_lo;
            if (rem >= 3u) {
                run_tier8_r8_plane(p0, row_stride, log_n, cur - 3u, shift32, sb, len, true);
                cur -= 3u;
            } else if (rem == 2u) {
                run_tier8_r4_plane(p0, row_stride, log_n, cur - 2u, shift32, sb, len, true);
                cur -= 2u;
            } else {
                run_tier8_r2_plane(p0, row_stride, log_n, cur - 1u, shift32, sb, len, true);
                cur -= 1u;
            }
        }
    } else {
        uint32_t cur = st_lo;
        while (cur < st_hi) {
            const uint32_t rem = st_hi - cur;
            if (rem >= 3u) {
                run_tier8_r8_plane(p0, row_stride, log_n, cur, shift32, sb, len, false);
                cur += 3u;
            } else if (rem == 2u) {
                run_tier8_r4_plane(p0, row_stride, log_n, cur, shift32, sb, len, false);
                cur += 2u;
            } else {
                run_tier8_r2_plane(p0, row_stride, log_n, cur, shift32, sb, len, false);
                cur += 1u;
            }
        }
    }
}

// Run a contiguous range of stages [st_lo, st_hi) on a 2-plane PhiLCH16 slab with
// dynamic subfield collapse (Tier8 -> independent GF8 R8/R4/R2 on p0, p1; Tier16 -> Fused R4/R2).
void run_stages_gf16(PlaneSlab slab,
                     uint32_t log_n,
                     uint32_t st_lo,
                     uint32_t st_hi,
                     uint16_t shift,
                     size_t sb,
                     size_t len,
                     bool forward) noexcept {
    Tier tiers[16];
    for (uint32_t s = st_lo; s < st_hi; ++s) {
        tiers[s] = loc_stage_tier_for_shift(s, static_cast<uint32_t>(shift), log_n);
    }
    if (forward) {
        uint32_t cur = st_hi;
        while (cur > st_lo) {
            const uint32_t top = cur - 1u;
            if (tiers[top] == Tier::Tier8) {
                uint32_t run = 1u;
                while (run < (cur - st_lo) && tiers[cur - 1u - run] == Tier::Tier8) {
                    ++run;
                }
                run_stages_gf8(slab.p[0], slab.row_stride, log_n, cur - run, cur, shift, sb, len,
                               true);
                run_stages_gf8(slab.p[1], slab.row_stride, log_n, cur - run, cur, shift, sb, len,
                               true);
                cur -= run;
            } else {
                uint32_t run = 1u;
                while (run < (cur - st_lo) && tiers[cur - 1u - run] != Tier::Tier8) {
                    ++run;
                }
                while (run >= 2u) {
                    run_tier16_r4_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur - 2u,
                                       shift, sb, len, true);
                    cur -= 2u;
                    run -= 2u;
                }
                if (run == 1u) {
                    run_tier16_r2_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur - 1u,
                                       shift, sb, len, true);
                    cur -= 1u;
                }
            }
        }
    } else {
        uint32_t cur = st_lo;
        while (cur < st_hi) {
            if (tiers[cur] == Tier::Tier8) {
                uint32_t run = 1u;
                while (cur + run < st_hi && tiers[cur + run] == Tier::Tier8) {
                    ++run;
                }
                run_stages_gf8(slab.p[0], slab.row_stride, log_n, cur, cur + run, shift, sb, len,
                               false);
                run_stages_gf8(slab.p[1], slab.row_stride, log_n, cur, cur + run, shift, sb, len,
                               false);
                cur += run;
            } else {
                uint32_t run = 1u;
                while (cur + run < st_hi && tiers[cur + run] != Tier::Tier8) {
                    ++run;
                }
                while (run >= 2u) {
                    run_tier16_r4_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur, shift, sb,
                                       len, false);
                    cur += 2u;
                    run -= 2u;
                }
                if (run == 1u) {
                    run_tier16_r2_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur, shift, sb,
                                       len, false);
                    cur += 1u;
                }
            }
        }
    }
}

// Run a contiguous range of stages [st_lo, st_hi) on a 4-plane PhiLCH32 slab with
// double subfield collapse (Tier8 -> 4x GF8 R8; Tier16 -> 2x PhiLCH16 Fused R4; Tier32 -> GF32 R2).
void run_stages_gf32(PlaneSlab slab,
                     uint32_t log_n,
                     uint32_t st_lo,
                     uint32_t st_hi,
                     uint32_t shift,
                     size_t sb,
                     size_t len,
                     bool forward) noexcept {
    Tier tiers[kMaxFftDim];
    for (uint32_t s = st_lo; s < st_hi; ++s) {
        tiers[s] = loc_stage_tier_for_shift(s, shift, log_n);
    }
    if (forward) {
        uint32_t cur = st_hi;
        while (cur > st_lo) {
            const Tier t = tiers[cur - 1u];
            if (t == Tier::Tier8) {
                uint32_t run = 1u;
                while (run < (cur - st_lo) && tiers[cur - 1u - run] == Tier::Tier8) ++run;
                for (int q = 0; q < 4; ++q) {
                    run_stages_gf8(slab.p[q], slab.row_stride, log_n, cur - run, cur, shift, sb,
                                   len, true);
                }
                cur -= run;
            } else if (t == Tier::Tier16) {
                uint32_t run = 1u;
                while (run < (cur - st_lo) && tiers[cur - 1u - run] == Tier::Tier16) ++run;
                while (run >= 2u) {
                    run_tier16_r4_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur - 2u,
                                       shift, sb, len, true);
                    run_tier16_r4_pair(slab.p[2], slab.p[3], slab.row_stride, log_n, cur - 2u,
                                       shift, sb, len, true);
                    cur -= 2u;
                    run -= 2u;
                }
                if (run == 1u) {
                    run_tier16_r2_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur - 1u,
                                       shift, sb, len, true);
                    run_tier16_r2_pair(slab.p[2], slab.p[3], slab.row_stride, log_n, cur - 1u,
                                       shift, sb, len, true);
                    cur -= 1u;
                }
            } else {
                run_tier32_r2_quad(slab, log_n, cur - 1u, shift, sb, len, true);
                cur -= 1u;
            }
        }
    } else {
        uint32_t cur = st_lo;
        while (cur < st_hi) {
            const Tier t = tiers[cur];
            if (t == Tier::Tier8) {
                uint32_t run = 1u;
                while (cur + run < st_hi && tiers[cur + run] == Tier::Tier8) ++run;
                for (int q = 0; q < 4; ++q) {
                    run_stages_gf8(slab.p[q], slab.row_stride, log_n, cur, cur + run, shift, sb,
                                   len, false);
                }
                cur += run;
            } else if (t == Tier::Tier16) {
                uint32_t run = 1u;
                while (cur + run < st_hi && tiers[cur + run] == Tier::Tier16) ++run;
                while (run >= 2u) {
                    run_tier16_r4_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur, shift, sb,
                                       len, false);
                    run_tier16_r4_pair(slab.p[2], slab.p[3], slab.row_stride, log_n, cur, shift, sb,
                                       len, false);
                    cur += 2u;
                    run -= 2u;
                }
                if (run == 1u) {
                    run_tier16_r2_pair(slab.p[0], slab.p[1], slab.row_stride, log_n, cur, shift, sb,
                                       len, false);
                    run_tier16_r2_pair(slab.p[2], slab.p[3], slab.row_stride, log_n, cur, shift, sb,
                                       len, false);
                    cur += 1u;
                }
            } else {
                run_tier32_r2_quad(slab, log_n, cur, shift, sb, len, false);
                cur += 1u;
            }
        }
    }
}

void gfni_fft_gf8_slab(uint8_t* p0,
                       size_t row_stride,
                       uint32_t log_n,
                       uint8_t shift,
                       size_t sb,
                       size_t len) noexcept {
    if (log_n == 0u || log_n > 8u) return;
    run_stages_gf8(p0, row_stride, log_n, 0u, log_n, shift, sb, len, true);
}

void gfni_ifft_gf8_slab(uint8_t* p0,
                        size_t row_stride,
                        uint32_t log_n,
                        uint8_t shift,
                        size_t sb,
                        size_t len) noexcept {
    if (log_n == 0u || log_n > 8u) return;
    run_stages_gf8(p0, row_stride, log_n, 0u, log_n, shift, sb, len, false);
}

void gfni_fft_gf16_slab(PlaneSlab slab,
                        uint32_t log_n,
                        uint16_t shift,
                        size_t sb,
                        size_t len) noexcept {
    if (log_n == 0u || log_n > 16u) return;
    if (log_n <= 8u) {
        run_stages_gf16(slab, log_n, 0u, log_n, shift, sb, len, true);
        return;
    }
    // Split at 8-stage boundary: top stages (log_n-1..8) collapse cleanly to GF(2^8)
    // and each 256-row sub-block runs all 8 bottom stages 100% L2-resident!
    run_stages_gf16(slab, log_n, 8u, log_n, shift, sb, len, true);
    const uint32_t num_blks = uint32_t{1u} << (log_n - 8u);
    for (uint32_t b = 0u; b < num_blks; ++b) {
        const uint16_t sub_shift = static_cast<uint16_t>(shift ^ loc_omega16(static_cast<uint16_t>(b << 8u)));
        run_stages_gf16(loc_slab_row_offset(slab, static_cast<size_t>(b) << 8u), 8u, 0u, 8u, sub_shift,
                        sb, len, true);
    }
}

void gfni_ifft_gf16_slab(PlaneSlab slab,
                         uint32_t log_n,
                         uint16_t shift,
                         size_t sb,
                         size_t len) noexcept {
    if (log_n == 0u || log_n > 16u) return;
    if (log_n <= 8u) {
        run_stages_gf16(slab, log_n, 0u, log_n, shift, sb, len, false);
        return;
    }
    const uint32_t num_blks = uint32_t{1u} << (log_n - 8u);
    for (uint32_t b = 0u; b < num_blks; ++b) {
        const uint16_t sub_shift = static_cast<uint16_t>(shift ^ loc_omega16(static_cast<uint16_t>(b << 8u)));
        run_stages_gf16(loc_slab_row_offset(slab, static_cast<size_t>(b) << 8u), 8u, 0u, 8u, sub_shift,
                        sb, len, false);
    }
    run_stages_gf16(slab, log_n, 8u, log_n, shift, sb, len, false);
}

void gfni_fft_gf32_slab(PlaneSlab slab,
                        uint32_t log_n,
                        uint32_t shift,
                        size_t sb,
                        size_t len) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim) return;
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_slab{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_slab{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        gfni_fft_gf16_slab(lo_slab, log_n, sh16, sb, len);
        gfni_fft_gf16_slab(hi_slab, log_n, sh16, sb, len);
        return;
    }
    if (log_n <= 8u) {
        run_stages_gf32(slab, log_n, 0u, log_n, shift, sb, len, true);
        return;
    }
    const uint32_t split = (log_n > 16u) ? 16u : 8u;
    run_stages_gf32(slab, log_n, split, log_n, shift, sb, len, true);
    const uint32_t num_blks = uint32_t{1u} << (log_n - split);
    for (uint32_t b = 0u; b < num_blks; ++b) {
        const uint32_t sub_shift = shift ^ loc_omega32(b << split);
        gfni_fft_gf32_slab(loc_slab_row_offset(slab, static_cast<size_t>(b) << split), split, sub_shift,
                           sb, len);
    }
}

void gfni_ifft_gf32_slab(PlaneSlab slab,
                         uint32_t log_n,
                         uint32_t shift,
                         size_t sb,
                         size_t len) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim) return;
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_slab{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_slab{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        gfni_ifft_gf16_slab(lo_slab, log_n, sh16, sb, len);
        gfni_ifft_gf16_slab(hi_slab, log_n, sh16, sb, len);
        return;
    }
    if (log_n <= 8u) {
        run_stages_gf32(slab, log_n, 0u, log_n, shift, sb, len, false);
        return;
    }
    const uint32_t split = (log_n > 16u) ? 16u : 8u;
    const uint32_t num_blks = uint32_t{1u} << (log_n - split);
    for (uint32_t b = 0u; b < num_blks; ++b) {
        const uint32_t sub_shift = shift ^ loc_omega32(b << split);
        gfni_ifft_gf32_slab(loc_slab_row_offset(slab, static_cast<size_t>(b) << split), split,
                            sub_shift, sb, len);
    }
    run_stages_gf32(slab, log_n, split, log_n, shift, sb, len, false);
}

void gfni_fft_gf8(uint8_t* p0,
                  size_t row_stride,
                  uint32_t log_n,
                  uint8_t shift,
                  size_t byte_begin,
                  size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        gfni_fft_gf8_slab(p0, row_stride, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}

void gfni_ifft_gf8(uint8_t* p0,
                   size_t row_stride,
                   uint32_t log_n,
                   uint8_t shift,
                   size_t byte_begin,
                   size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        gfni_ifft_gf8_slab(p0, row_stride, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}

void gfni_fft_gf16(PlaneSlab slab,
                   uint32_t log_n,
                   uint16_t shift,
                   size_t byte_begin,
                   size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        gfni_fft_gf16_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}

void gfni_ifft_gf16(PlaneSlab slab,
                    uint32_t log_n,
                    uint16_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        gfni_ifft_gf16_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}

void gfni_fft_gf32(PlaneSlab slab,
                   uint32_t log_n,
                   uint32_t shift,
                   size_t byte_begin,
                   size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim || byte_begin >= byte_end) return;
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_slab{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_slab{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        gfni_fft_gf16(lo_slab, log_n, sh16, byte_begin, byte_end);
        gfni_fft_gf16(hi_slab, log_n, sh16, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        gfni_fft_gf32_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}

void gfni_ifft_gf32(PlaneSlab slab,
                    uint32_t log_n,
                    uint32_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept {
    if (log_n == 0u || log_n > kMaxFftDim || byte_begin >= byte_end) return;
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab lo_slab{{slab.p[0], slab.p[1], nullptr, nullptr}, slab.row_stride};
        const PlaneSlab hi_slab{{slab.p[2], slab.p[3], nullptr, nullptr}, slab.row_stride};
        gfni_ifft_gf16(lo_slab, log_n, sh16, byte_begin, byte_end);
        gfni_ifft_gf16(hi_slab, log_n, sh16, byte_begin, byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << log_n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        gfni_ifft_gf32_slab(slab, log_n, shift, sb, min_sz(sb_step, byte_end - sb));
    }
}

// ============================================================================
// 6. Input-Pruned Inverse LCH / PhiLCH Transforms
// ============================================================================

constexpr uint32_t kUnknownAct = ~uint32_t{0u};

CHEETAH_NOINLINE uint32_t gfni_count_nonzero_bytes(const uint8_t* p, uint32_t lim) noexcept {
    uint32_t zeros = 0u;
    uint32_t i = 0u;
    const __m256i z = _mm256_setzero_si256();
    while (lim - i >= 32u) {
        const uint32_t chunks = min_u32((lim - i) >> 5u, 255u);
        __m256i acc = z;
        for (uint32_t c = 0u; c < chunks; ++c, i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            acc = _mm256_sub_epi8(acc, _mm256_cmpeq_epi8(v, z));
        }
        const __m256i s = _mm256_sad_epu8(acc, z);
        const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        const uint64_t l0 = static_cast<uint64_t>(_mm_cvtsi128_si64(s2));
        const uint64_t l1 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_srli_si128(s2, 8)));
        zeros += static_cast<uint32_t>(l0 + l1);
    }
    GFNI_NOVEC_LOOP
    for (; i < lim; ++i) {
        zeros += (p[i] == 0u) ? 1u : 0u;
    }
    return lim - zeros;
}

CHEETAH_FORCE_INLINE uint32_t count_active_range(uint32_t base,
                                                 uint32_t count,
                                                 uint32_t valid_count,
                                                 const uint8_t* active_mask) noexcept {
    if (base >= valid_count) return 0u;
    const uint32_t lim = min_u32(count, valid_count - base);
    if (active_mask == nullptr) return lim;
    return gfni_count_nonzero_bytes(active_mask + base, lim);
}

CHEETAH_FORCE_INLINE bool should_promote_dense_ifft(uint32_t size,
                                                    uint32_t valid_in_node,
                                                    uint32_t lo_act,
                                                    uint32_t hi_act) noexcept {
    if (size < 16u) return false;
    // Split nodes whose shortened zero suffix spans >= 256 rows (one GF8 bottom block, e.g.
    // K=50,000 / T=65,536), while keeping small trailing padding (e.g. K=1,000/1,023 on T=1,024)
    // fused and guarding skewed halves.
    if ((size - valid_in_node) >= 256u) return false;
    const uint32_t half = size >> 1u;
    const uint32_t min_half = ((lo_act == half || hi_act == half) && size > 256u)
                                  ? ((half * 3u) >> 2u)
                                  : (half >> 3u);
    return (lo_act >= min_half) && (hi_act >= min_half) && ((lo_act + hi_act) >= (size >> 2u));
}

CHEETAH_FORCE_INLINE bool should_zero_dense_root_once(uint32_t n,
                                                      uint32_t planes,
                                                      size_t total,
                                                      size_t sb_step) noexcept {
    // Clear inactive rows once across [byte_begin, byte_end) when the full interval fits in L2
    // (<= 1 MiB) OR when even a single slab already exceeds L2 (> 1 MiB, e.g. log_n >= 12), so
    // explicit masks are never rescanned per slab. Keep per-slab zeroing only when each slab fits
    // in L2 while the full interval spills out of L2 (e.g. K=1024, S=64 KiB) for L2 locality.
    constexpr size_t kL2Cap = size_t{1024u} * 1024u;
    const size_t row_planes = static_cast<size_t>(n) * static_cast<size_t>(planes);
    return (total <= sb_step) || (total <= (kL2Cap / row_planes)) ||
           (row_planes * sb_step > kL2Cap);
}

CHEETAH_NOINLINE_NOVEC void gfni_copy_and_scale_gf8_tail(uint8_t* x,
                                                         uint8_t* y,
                                                         uint8_t c,
                                                         size_t i,
                                                         size_t nbytes) noexcept {
    GFNI_NOVEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t v = x[i];
        y[i] = v;
        x[i] = loc_gf8_mul(v, c);
    }
}

// Single-pass low-only inverse butterfly: y = x; x = c * x (where c = w ^ 1).
CHEETAH_NOINLINE void gfni_copy_and_scale_gf8(uint8_t* x,
                                              uint8_t* y,
                                              uint8_t c,
                                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if (c == 1u) {
        safe_copy(y, x, nbytes);
        return;
    }
    if (c == 0u) {
        safe_copy(y, x, nbytes);
        std::memset(x, 0, nbytes);
        return;
    }
    const __m256i vc = vbcast8(c);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i vx = vload(x + i);
        vstore(y + i, vx);
        vstore(x + i, vgfmul(vx, vc));
    }
    if (CHEETAH_UNLIKELY(i < nbytes)) {
        gfni_copy_and_scale_gf8_tail(x, y, c, i, nbytes);
    }
}

CHEETAH_NOINLINE_NOVEC void gfni_copy_and_scale_gf16_tail(uint8_t* x0,
                                                          uint8_t* x1,
                                                          uint8_t* y0,
                                                          uint8_t* y1,
                                                          LocTw16 tw,
                                                          size_t i,
                                                          size_t nbytes) noexcept {
    GFNI_NOVEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t b0 = x0[i];
        const uint8_t b1 = x1[i];
        y0[i] = b0;
        y1[i] = b1;
        const uint16_t p = loc_gf16_mul_tw(loc_gf16_pack(b0, b1), tw);
        x0[i] = loc_gf16_lo(p);
        x1[i] = loc_gf16_hi(p);
    }
}

CHEETAH_NOINLINE void gfni_copy_and_scale_gf16(uint8_t* x0,
                                               uint8_t* x1,
                                               uint8_t* y0,
                                               uint8_t* y1,
                                               uint16_t c,
                                               size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        gfni_copy_and_scale_gf8(x0, y0, c8, nbytes);
        gfni_copy_and_scale_gf8(x1, y1, c8, nbytes);
        return;
    }
    const LocTw16 tw = loc_make_tw16(c);
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const __m256i a0 = vload(x0 + i);
        const __m256i a1 = vload(x1 + i);
        vstore(y0 + i, a0);
        vstore(y1 + i, a1);
        const __m256i p0 = vgfmul(a0, vk0);
        vstore(x0 + i, vxor(p0, vgfmul(a1, vk1)));
        vstore(x1 + i, vxor(p0, vgfmul(vxor(a0, a1), vk2)));
    }
    if (CHEETAH_UNLIKELY(i < nbytes)) {
        gfni_copy_and_scale_gf16_tail(x0, x1, y0, y1, tw, i, nbytes);
    }
}

CHEETAH_NOINLINE_NOVEC void gfni_copy_and_scale_gf32_tail(uint8_t* x0,
                                                          uint8_t* x1,
                                                          uint8_t* x2,
                                                          uint8_t* x3,
                                                          uint8_t* y0,
                                                          uint8_t* y1,
                                                          uint8_t* y2,
                                                          uint8_t* y3,
                                                          uint32_t c,
                                                          size_t i,
                                                          size_t nbytes) noexcept {
    GFNI_NOVEC_LOOP
    for (; i < nbytes; ++i) {
        const uint8_t b0 = x0[i], b1 = x1[i], b2 = x2[i], b3 = x3[i];
        y0[i] = b0;
        y1[i] = b1;
        y2[i] = b2;
        y3[i] = b3;
        const uint32_t p = loc_gf32_mul(loc_gf32_pack4(b0, b1, b2, b3), c);
        x0[i] = loc_gf32_byte(p, 0u);
        x1[i] = loc_gf32_byte(p, 1u);
        x2[i] = loc_gf32_byte(p, 2u);
        x3[i] = loc_gf32_byte(p, 3u);
    }
}

CHEETAH_NOINLINE void gfni_copy_and_scale_gf32_core(uint8_t* x0,
                                                    uint8_t* x1,
                                                    uint8_t* x2,
                                                    uint8_t* x3,
                                                    uint8_t* y0,
                                                    uint8_t* y1,
                                                    uint8_t* y2,
                                                    uint8_t* y3,
                                                    const LocLinTw32* tw,
                                                    uint32_t c,
                                                    size_t nbytes) noexcept {
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        const uint8_t* kp = tw->k;
        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i a0 = vload(x0 + i);
        const __m256i a1 = vload(x1 + i);
        const __m256i a2 = vload(x2 + i);
        const __m256i a3 = vload(x3 + i);
        vstore(y0 + i, a0);
        vstore(y1 + i, a1);
        vstore(y2 + i, a2);
        vstore(y3 + i, a3);

        const __m256i t0 = vgfmul(a0, vbcast8(kp[0]));
        const __m256i p0l = vxor(t0, vgfmul(a1, vbcast8(kp[1])));
        const __m256i p0h = vxor(t0, vgfmul(vxor(a0, a1), vbcast8(kp[2])));

        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i t1 = vgfmul(a2, vbcast8(kp[3]));
        const __m256i o0 = vxor(p0l, vxor(t1, vgfmul(a3, vbcast8(kp[4]))));
        const __m256i o1 = vxor(p0h, vxor(t1, vgfmul(vxor(a2, a3), vbcast8(kp[5]))));
        vstore(x0 + i, o0);
        vstore(x1 + i, o1);

        CHEETAH_ASM_KEEP("+r"(kp));
        const __m256i d0 = vxor(a0, a2);
        const __m256i d1 = vxor(a1, a3);
        const __m256i t2 = vgfmul(d0, vbcast8(kp[6]));
        const __m256i o2 = vxor(p0l, vxor(t2, vgfmul(d1, vbcast8(kp[7]))));
        const __m256i o3 = vxor(p0h, vxor(t2, vgfmul(vxor(d0, d1), vbcast8(kp[8]))));
        vstore(x2 + i, o2);
        vstore(x3 + i, o3);
    }
    if (CHEETAH_UNLIKELY(i < nbytes)) {
        gfni_copy_and_scale_gf32_tail(x0, x1, x2, x3, y0, y1, y2, y3, c, i, nbytes);
    }
}

void gfni_copy_and_scale_gf32(uint8_t* const x[4],
                              uint8_t* const y[4],
                              uint32_t c,
                              size_t nbytes) noexcept {
    if (nbytes == 0u) return;
    if ((c >> 8u) == 0u) {
        const uint8_t c8 = static_cast<uint8_t>(c);
        for (int q = 0; q < 4; ++q) gfni_copy_and_scale_gf8(x[q], y[q], c8, nbytes);
        return;
    }
    if ((c >> 16u) == 0u) {
        const uint16_t c16 = static_cast<uint16_t>(c);
        gfni_copy_and_scale_gf16(x[0], x[1], y[0], y[1], c16, nbytes);
        gfni_copy_and_scale_gf16(x[2], x[3], y[2], y[3], c16, nbytes);
        return;
    }
    const LocLinTw32 tw = loc_make_lin_tw32(c);
    gfni_copy_and_scale_gf32_core(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], &tw, c, nbytes);
}

CHEETAH_FORCE_INLINE uint8_t build_leaf_mask(uint32_t base,
                                             uint32_t count,
                                             uint32_t valid_count,
                                             const uint8_t* active_mask) noexcept {
    uint8_t m = 0u;
    const uint32_t lim = (base < valid_count) ? min_u32(count, valid_count - base) : 0u;
    for (uint32_t i = 0u; i < lim; ++i) {
        if (active_mask == nullptr || active_mask[base + i] != 0u) {
            m = static_cast<uint8_t>(m | static_cast<uint8_t>(1u << i));
        }
    }
    return m;
}

bool gfni_ifft_pruned_gf8_rec(uint8_t* p0,
                              size_t row_stride,
                              uint32_t cq,
                              uint8_t shift,
                              uint32_t local_base,
                              uint32_t valid_count,
                              const uint8_t* active_mask,
                              size_t sb,
                              size_t len,
                              uint32_t known_act,
                              uint32_t pre_lo) noexcept {
    if (known_act == 0u || local_base >= valid_count) return false;
    if (cq == 0u) return true;
    const uint32_t size = uint32_t{1u} << cq;
    if (known_act == size) {
        gfni_ifft_gf8_slab(p0, row_stride, cq, shift, sb, len);
        return true;
    }
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    if (cq >= 4u) {
        const uint32_t lo_act =
            (pre_lo != kUnknownAct)
                ? pre_lo
                : count_active_range(local_base, half, valid_count, active_mask);
        const uint32_t hi_act = known_act - lo_act;
        const uint32_t valid_in_node = min_u32(size, valid_count - local_base);
        if (should_promote_dense_ifft(size, valid_in_node, lo_act, hi_act)) {
            if (active_mask == nullptr) {
                for (uint32_t r = valid_in_node; r < size; ++r) {
                    std::memset(p0 + static_cast<size_t>(r) * row_stride + sb, 0, len);
                }
            } else {
                for (uint32_t r = 0u; r < size; ++r) {
                    const uint32_t idx = local_base + r;
                    if (idx >= valid_count || active_mask[idx] == 0u) {
                        std::memset(p0 + static_cast<size_t>(r) * row_stride + sb, 0, len);
                    }
                }
            }
            gfni_ifft_gf8_slab(p0, row_stride, cq, shift, sb, len);
            return true;
        }
        const uint8_t hi_shift =
            static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][st]));
        const bool nz_lo =
            (lo_act != 0u) && gfni_ifft_pruned_gf8_rec(p0, row_stride, st, shift, local_base,
                                                       valid_count, active_mask, sb, len, lo_act,
                                                       kUnknownAct);
        const bool nz_hi =
            (hi_act != 0u) &&
            gfni_ifft_pruned_gf8_rec(p0 + static_cast<size_t>(half) * row_stride, row_stride, st,
                                     hi_shift, local_base + half, valid_count, active_mask, sb,
                                     len, hi_act, kUnknownAct);
        if (!nz_lo && !nz_hi) return false;
        const uint8_t w = loc_eval_s_gf8(st, shift);
        if (nz_lo && !nz_hi) {
            const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_copy_and_scale_gf8(p0 + static_cast<size_t>(i) * row_stride + sb,
                                        p0 + static_cast<size_t>(i + half) * row_stride + sb, w1,
                                        len);
            }
        } else if (!nz_lo && nz_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                uint8_t* px = p0 + static_cast<size_t>(i) * row_stride + sb;
                const uint8_t* py = p0 + static_cast<size_t>(i + half) * row_stride + sb;
                gfni_scale_gf8(px, py, w, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_bfly_r2_inv_gf8(p0 + static_cast<size_t>(i) * row_stride + sb,
                                     p0 + static_cast<size_t>(i + half) * row_stride + sb, w, len);
            }
        }
        return true;
    }
    if (cq == 3u) {
        const uint8_t rm = build_leaf_mask(local_base, 8u, valid_count, active_mask);
        const uint8_t w_hi = loc_eval_s_gf8(2u, shift);
        const uint8_t w_mid0 = loc_eval_s_gf8(1u, shift);
        const uint8_t d_mid = static_cast<uint8_t>(kLocTowerLchTables.s_basis[1u][2u]);
        const uint8_t d_lo1 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
        const uint8_t d_lo2 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][2u]);
        const uint8_t tw7[7] = {
            w_hi,
            w_mid0,
            static_cast<uint8_t>(w_mid0 ^ d_mid),
            shift,
            static_cast<uint8_t>(shift ^ d_lo1),
            static_cast<uint8_t>(shift ^ d_lo2),
            static_cast<uint8_t>(shift ^ d_lo1 ^ d_lo2),
        };
        gfni_bfly_r8_inv_masked_gf8(p0 + sb, row_stride, tw7, rm, len);
        return true;
    }
    if (cq == 2u) {
        const uint8_t rm = build_leaf_mask(local_base, 4u, valid_count, active_mask);
        const uint8_t w_hi = loc_eval_s_gf8(1u, shift);
        const uint8_t d_lo = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
        gfni_bfly_r4_inv_masked_gf8(p0 + sb, row_stride, w_hi, shift,
                                    static_cast<uint8_t>(shift ^ d_lo), rm, len);
        return true;
    }
    const uint32_t lo_act =
        (pre_lo != kUnknownAct)
            ? pre_lo
            : count_active_range(local_base, half, valid_count, active_mask);
    const uint32_t hi_act = known_act - lo_act;
    const uint8_t hi_shift =
        static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][st]));
    const bool nz_lo =
        (lo_act != 0u) && gfni_ifft_pruned_gf8_rec(p0, row_stride, st, shift, local_base,
                                                   valid_count, active_mask, sb, len, lo_act,
                                                   kUnknownAct);
    const bool nz_hi =
        (hi_act != 0u) &&
        gfni_ifft_pruned_gf8_rec(p0 + static_cast<size_t>(half) * row_stride, row_stride, st,
                                 hi_shift, local_base + half, valid_count, active_mask, sb, len,
                                 hi_act, kUnknownAct);
    if (!nz_lo && !nz_hi) return false;
    const uint8_t w = loc_eval_s_gf8(st, shift);
    if (nz_lo && !nz_hi) {
        const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
        for (uint32_t i = 0u; i < half; ++i) {
            gfni_copy_and_scale_gf8(p0 + static_cast<size_t>(i) * row_stride + sb,
                                    p0 + static_cast<size_t>(i + half) * row_stride + sb, w1, len);
        }
    } else if (!nz_lo && nz_hi) {
        for (uint32_t i = 0u; i < half; ++i) {
            uint8_t* px = p0 + static_cast<size_t>(i) * row_stride + sb;
            const uint8_t* py = p0 + static_cast<size_t>(i + half) * row_stride + sb;
            gfni_scale_gf8(px, py, w, len);
        }
    } else {
        for (uint32_t i = 0u; i < half; ++i) {
            gfni_bfly_r2_inv_gf8(p0 + static_cast<size_t>(i) * row_stride + sb,
                                 p0 + static_cast<size_t>(i + half) * row_stride + sb, w, len);
        }
    }
    return true;
}

void gfni_ifft_pruned_gf8(uint8_t* p0,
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
    const uint32_t half = n >> 1u;
    const uint32_t root_lo = (log_n >= 1u) ? count_active_range(0u, half, vc, active_mask) : 0u;
    const uint32_t root_hi = (log_n >= 1u) ? count_active_range(half, half, vc, active_mask)
                                           : count_active_range(0u, 1u, vc, active_mask);
    const uint32_t root_act = root_lo + root_hi;
    if (root_act == n) {
        gfni_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
        return;
    }
    if (root_act == 0u) {
        const size_t total = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            std::memset(p0 + static_cast<size_t>(r) * row_stride + byte_begin, 0, total);
        }
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 1u);
    if (should_promote_dense_ifft(n, vc, root_lo, root_hi)) {
        const size_t total = byte_end - byte_begin;
        if (should_zero_dense_root_once(n, 1u, total, sb_step)) {
            if (active_mask == nullptr) {
                for (uint32_t r = vc; r < n; ++r) {
                    std::memset(p0 + static_cast<size_t>(r) * row_stride + byte_begin, 0, total);
                }
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    if (r >= vc || active_mask[r] == 0u) {
                        std::memset(p0 + static_cast<size_t>(r) * row_stride + byte_begin, 0,
                                    total);
                    }
                }
            }
            gfni_ifft_gf8(p0, row_stride, log_n, shift, byte_begin, byte_end);
        } else {
            for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
                const size_t len = min_sz(sb_step, byte_end - sb);
                if (active_mask == nullptr) {
                    for (uint32_t r = vc; r < n; ++r) {
                        std::memset(p0 + static_cast<size_t>(r) * row_stride + sb, 0, len);
                    }
                } else {
                    for (uint32_t r = 0u; r < n; ++r) {
                        if (r >= vc || active_mask[r] == 0u) {
                            std::memset(p0 + static_cast<size_t>(r) * row_stride + sb, 0, len);
                        }
                    }
                }
                gfni_ifft_gf8_slab(p0, row_stride, log_n, shift, sb, len);
            }
        }
        return;
    }
    if (log_n == 3u) {
        const uint8_t rm = build_leaf_mask(0u, 8u, vc, active_mask);
        const uint8_t w_hi = loc_eval_s_gf8(2u, shift);
        const uint8_t w_mid0 = loc_eval_s_gf8(1u, shift);
        const uint8_t d_mid = static_cast<uint8_t>(kLocTowerLchTables.s_basis[1u][2u]);
        const uint8_t d_lo1 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
        const uint8_t d_lo2 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][2u]);
        const uint8_t tw7[7] = {
            w_hi,
            w_mid0,
            static_cast<uint8_t>(w_mid0 ^ d_mid),
            shift,
            static_cast<uint8_t>(shift ^ d_lo1),
            static_cast<uint8_t>(shift ^ d_lo2),
            static_cast<uint8_t>(shift ^ d_lo1 ^ d_lo2),
        };
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            gfni_bfly_r8_inv_masked_gf8(p0 + sb, row_stride, tw7, rm, min_sz(sb_step, byte_end - sb));
        }
        return;
    }
    if (log_n == 2u) {
        const uint8_t rm = build_leaf_mask(0u, 4u, vc, active_mask);
        const uint8_t w_hi = loc_eval_s_gf8(1u, shift);
        const uint8_t w_lo1 = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]));
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            gfni_bfly_r4_inv_masked_gf8(p0 + sb, row_stride, w_hi, shift, w_lo1, rm,
                                        min_sz(sb_step, byte_end - sb));
        }
        return;
    }
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (!gfni_ifft_pruned_gf8_rec(p0, row_stride, log_n, shift, 0u, vc, active_mask, sb, len,
                                      root_act, root_lo)) {
            for (uint32_t r = 0u; r < n; ++r) {
                std::memset(p0 + static_cast<size_t>(r) * row_stride + sb, 0, len);
            }
        }
    }
}

bool gfni_ifft_pruned_gf16_rec(PlaneSlab slab,
                               uint32_t cq,
                               uint16_t shift,
                               uint32_t local_base,
                               uint32_t valid_count,
                               const uint8_t* active_mask,
                               size_t sb,
                               size_t len,
                               uint32_t known_act,
                               uint32_t pre_lo) noexcept {
    if (known_act == 0u || local_base >= valid_count) return false;
    if (cq == 0u) return true;
    const uint32_t size = uint32_t{1u} << cq;
    if (known_act == size) {
        gfni_ifft_gf16_slab(slab, cq, shift, sb, len);
        return true;
    }
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    if (cq >= 4u) {
        const uint32_t lo_act =
            (pre_lo != kUnknownAct)
                ? pre_lo
                : count_active_range(local_base, half, valid_count, active_mask);
        const uint32_t hi_act = known_act - lo_act;
        const uint32_t valid_in_node = min_u32(size, valid_count - local_base);
        if (should_promote_dense_ifft(size, valid_in_node, lo_act, hi_act)) {
            if (active_mask == nullptr) {
                for (uint32_t r = valid_in_node; r < size; ++r) {
                    const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                    std::memset(slab.p[0] + off, 0, len);
                    std::memset(slab.p[1] + off, 0, len);
                }
            } else {
                for (uint32_t r = 0u; r < size; ++r) {
                    const uint32_t idx = local_base + r;
                    if (idx >= valid_count || active_mask[idx] == 0u) {
                        const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                        std::memset(slab.p[0] + off, 0, len);
                        std::memset(slab.p[1] + off, 0, len);
                    }
                }
            }
            gfni_ifft_gf16_slab(slab, cq, shift, sb, len);
            return true;
        }
        const uint16_t hi_shift =
            static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][st]));
        const bool nz_lo =
            (lo_act != 0u) && gfni_ifft_pruned_gf16_rec(slab, st, shift, local_base, valid_count,
                                                        active_mask, sb, len, lo_act, kUnknownAct);
        const bool nz_hi =
            (hi_act != 0u) &&
            gfni_ifft_pruned_gf16_rec(loc_slab_row_offset(slab, half), st, hi_shift,
                                      local_base + half, valid_count, active_mask, sb, len, hi_act,
                                      kUnknownAct);
        if (!nz_lo && !nz_hi) return false;
        const uint16_t w = loc_eval_s_gf16(st, shift);
        if (nz_lo && !nz_hi) {
            const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
                gfni_copy_and_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                         slab.p[1] + oy, w1, len);
            }
        } else if (!nz_lo && nz_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
                gfni_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                                len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
                gfni_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                      slab.p[1] + oy, w, len);
            }
        }
        return true;
    }
    if (cq == 3u && (shift >> 8u) == 0u) {
        const uint8_t rm = build_leaf_mask(local_base, 8u, valid_count, active_mask);
        const uint8_t sh8 = static_cast<uint8_t>(shift);
        const uint8_t w_hi = loc_eval_s_gf8(2u, sh8);
        const uint8_t w_mid0 = loc_eval_s_gf8(1u, sh8);
        const uint8_t d_mid = static_cast<uint8_t>(kLocTowerLchTables.s_basis[1u][2u]);
        const uint8_t d_lo1 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
        const uint8_t d_lo2 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][2u]);
        const uint8_t tw7[7] = {
            w_hi,
            w_mid0,
            static_cast<uint8_t>(w_mid0 ^ d_mid),
            sh8,
            static_cast<uint8_t>(sh8 ^ d_lo1),
            static_cast<uint8_t>(sh8 ^ d_lo2),
            static_cast<uint8_t>(sh8 ^ d_lo1 ^ d_lo2),
        };
        gfni_bfly_r8_inv_masked_gf8(slab.p[0] + sb, slab.row_stride, tw7, rm, len);
        gfni_bfly_r8_inv_masked_gf8(slab.p[1] + sb, slab.row_stride, tw7, rm, len);
        return true;
    }
    if (cq == 2u) {
        const uint8_t rm = build_leaf_mask(local_base, 4u, valid_count, active_mask);
        if ((shift >> 8u) == 0u) {
            const uint8_t sh8 = static_cast<uint8_t>(shift);
            const uint8_t w_hi = loc_eval_s_gf8(1u, sh8);
            const uint8_t d_lo = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
            gfni_bfly_r4_inv_masked_gf8(slab.p[0] + sb, slab.row_stride, w_hi, sh8,
                                        static_cast<uint8_t>(sh8 ^ d_lo), rm, len);
            gfni_bfly_r4_inv_masked_gf8(slab.p[1] + sb, slab.row_stride, w_hi, sh8,
                                        static_cast<uint8_t>(sh8 ^ d_lo), rm, len);
        } else {
            const uint16_t w_hi = loc_eval_s_gf16(1u, shift);
            const uint16_t d_lo = static_cast<uint16_t>(kLocTowerLchTables.s_basis[0u][1u]);
            const LocTw16 tw3[3] = {
                loc_make_tw16(w_hi),
                loc_make_tw16(shift),
                loc_make_tw16(static_cast<uint16_t>(shift ^ d_lo)),
            };
            gfni_bfly_r4_inv_masked_gf16(slab.p[0] + sb, slab.p[1] + sb, slab.row_stride, tw3, rm,
                                         len);
        }
        return true;
    }
    const uint32_t lo_act =
        (pre_lo != kUnknownAct)
            ? pre_lo
            : count_active_range(local_base, half, valid_count, active_mask);
    const uint32_t hi_act = known_act - lo_act;
    const uint16_t hi_shift =
        static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][st]));
    const bool nz_lo =
        (lo_act != 0u) && gfni_ifft_pruned_gf16_rec(slab, st, shift, local_base, valid_count,
                                                    active_mask, sb, len, lo_act, kUnknownAct);
    const bool nz_hi =
        (hi_act != 0u) &&
        gfni_ifft_pruned_gf16_rec(loc_slab_row_offset(slab, half), st, hi_shift, local_base + half,
                                  valid_count, active_mask, sb, len, hi_act, kUnknownAct);
    if (!nz_lo && !nz_hi) return false;
    const uint16_t w = loc_eval_s_gf16(st, shift);
    if (nz_lo && !nz_hi) {
        const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            gfni_copy_and_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                     slab.p[1] + oy, w1, len);
        }
    } else if (!nz_lo && nz_hi) {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            gfni_scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w, len);
        }
    } else {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            gfni_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w,
                                  len);
        }
    }
    return true;
}

void gfni_ifft_pruned_gf16(PlaneSlab slab,
                           uint32_t log_n,
                           uint16_t shift,
                           uint32_t valid_count,
                           const uint8_t* active_mask,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (log_n > 16u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    const uint32_t half = n >> 1u;
    const uint32_t root_lo = (log_n >= 1u) ? count_active_range(0u, half, vc, active_mask) : 0u;
    const uint32_t root_hi = (log_n >= 1u) ? count_active_range(half, half, vc, active_mask)
                                           : count_active_range(0u, 1u, vc, active_mask);
    const uint32_t root_act = root_lo + root_hi;
    if (root_act == n) {
        gfni_ifft_gf16(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    if (root_act == 0u) {
        const size_t total = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            std::memset(slab.p[0] + off, 0, total);
            std::memset(slab.p[1] + off, 0, total);
        }
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 2u);
    if (should_promote_dense_ifft(n, vc, root_lo, root_hi)) {
        const size_t total = byte_end - byte_begin;
        if (should_zero_dense_root_once(n, 2u, total, sb_step)) {
            if (active_mask == nullptr) {
                for (uint32_t r = vc; r < n; ++r) {
                    const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
                    std::memset(slab.p[0] + off, 0, total);
                    std::memset(slab.p[1] + off, 0, total);
                }
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    if (r >= vc || active_mask[r] == 0u) {
                        const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
                        std::memset(slab.p[0] + off, 0, total);
                        std::memset(slab.p[1] + off, 0, total);
                    }
                }
            }
            gfni_ifft_gf16(slab, log_n, shift, byte_begin, byte_end);
        } else {
            for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
                const size_t len = min_sz(sb_step, byte_end - sb);
                if (active_mask == nullptr) {
                    for (uint32_t r = vc; r < n; ++r) {
                        const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                        std::memset(slab.p[0] + off, 0, len);
                        std::memset(slab.p[1] + off, 0, len);
                    }
                } else {
                    for (uint32_t r = 0u; r < n; ++r) {
                        if (r >= vc || active_mask[r] == 0u) {
                            const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                            std::memset(slab.p[0] + off, 0, len);
                            std::memset(slab.p[1] + off, 0, len);
                        }
                    }
                }
                gfni_ifft_gf16_slab(slab, log_n, shift, sb, len);
            }
        }
        return;
    }
    if (log_n == 3u && (shift >> 8u) == 0u) {
        const uint8_t rm = build_leaf_mask(0u, 8u, vc, active_mask);
        const uint8_t sh8 = static_cast<uint8_t>(shift);
        const uint8_t w_hi = loc_eval_s_gf8(2u, sh8);
        const uint8_t w_mid0 = loc_eval_s_gf8(1u, sh8);
        const uint8_t d_mid = static_cast<uint8_t>(kLocTowerLchTables.s_basis[1u][2u]);
        const uint8_t d_lo1 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
        const uint8_t d_lo2 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][2u]);
        const uint8_t tw7[7] = {
            w_hi,
            w_mid0,
            static_cast<uint8_t>(w_mid0 ^ d_mid),
            sh8,
            static_cast<uint8_t>(sh8 ^ d_lo1),
            static_cast<uint8_t>(sh8 ^ d_lo2),
            static_cast<uint8_t>(sh8 ^ d_lo1 ^ d_lo2),
        };
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            gfni_bfly_r8_inv_masked_gf8(slab.p[0] + sb, slab.row_stride, tw7, rm, len);
            gfni_bfly_r8_inv_masked_gf8(slab.p[1] + sb, slab.row_stride, tw7, rm, len);
        }
        return;
    }
    if (log_n == 2u) {
        const uint8_t rm = build_leaf_mask(0u, 4u, vc, active_mask);
        if ((shift >> 8u) == 0u) {
            const uint8_t sh8 = static_cast<uint8_t>(shift);
            const uint8_t w_hi = loc_eval_s_gf8(1u, sh8);
            const uint8_t w_lo1 = static_cast<uint8_t>(sh8 ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]));
            for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
                const size_t len = min_sz(sb_step, byte_end - sb);
                gfni_bfly_r4_inv_masked_gf8(slab.p[0] + sb, slab.row_stride, w_hi, sh8, w_lo1, rm,
                                            len);
                gfni_bfly_r4_inv_masked_gf8(slab.p[1] + sb, slab.row_stride, w_hi, sh8, w_lo1, rm,
                                            len);
            }
        } else {
            const uint16_t w_hi = loc_eval_s_gf16(1u, shift);
            const uint16_t d_lo = static_cast<uint16_t>(kLocTowerLchTables.s_basis[0u][1u]);
            const LocTw16 tw3[3] = {
                loc_make_tw16(w_hi),
                loc_make_tw16(shift),
                loc_make_tw16(static_cast<uint16_t>(shift ^ d_lo)),
            };
            for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
                gfni_bfly_r4_inv_masked_gf16(slab.p[0] + sb, slab.p[1] + sb, slab.row_stride, tw3,
                                             rm, min_sz(sb_step, byte_end - sb));
            }
        }
        return;
    }
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (!gfni_ifft_pruned_gf16_rec(slab, log_n, shift, 0u, vc, active_mask, sb, len, root_act,
                                       root_lo)) {
            for (uint32_t r = 0u; r < n; ++r) {
                const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                std::memset(slab.p[0] + off, 0, len);
                std::memset(slab.p[1] + off, 0, len);
            }
        }
    }
}

bool gfni_ifft_pruned_gf32_rec(PlaneSlab slab,
                               uint32_t cq,
                               uint32_t shift,
                               uint32_t local_base,
                               uint32_t valid_count,
                               const uint8_t* active_mask,
                               size_t sb,
                               size_t len,
                               uint32_t known_act,
                               uint32_t pre_lo) noexcept {
    if (known_act == 0u || local_base >= valid_count) return false;
    if (cq == 0u) return true;
    const uint32_t size = uint32_t{1u} << cq;
    if (known_act == size) {
        gfni_ifft_gf32_slab(slab, cq, shift, sb, len);
        return true;
    }
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    if (cq >= 4u) {
        const uint32_t lo_act =
            (pre_lo != kUnknownAct)
                ? pre_lo
                : count_active_range(local_base, half, valid_count, active_mask);
        const uint32_t hi_act = known_act - lo_act;
        const uint32_t valid_in_node = min_u32(size, valid_count - local_base);
        if (should_promote_dense_ifft(size, valid_in_node, lo_act, hi_act)) {
            if (active_mask == nullptr) {
                for (uint32_t r = valid_in_node; r < size; ++r) {
                    const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                    for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, len);
                }
            } else {
                for (uint32_t r = 0u; r < size; ++r) {
                    const uint32_t idx = local_base + r;
                    if (idx >= valid_count || active_mask[idx] == 0u) {
                        const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                        for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, len);
                    }
                }
            }
            gfni_ifft_gf32_slab(slab, cq, shift, sb, len);
            return true;
        }
        const uint32_t hi_shift = shift ^ kLocTowerLchTables.s_basis[0][st];
        const bool nz_lo =
            (lo_act != 0u) && gfni_ifft_pruned_gf32_rec(slab, st, shift, local_base, valid_count,
                                                        active_mask, sb, len, lo_act, kUnknownAct);
        const bool nz_hi =
            (hi_act != 0u) &&
            gfni_ifft_pruned_gf32_rec(loc_slab_row_offset(slab, half), st, hi_shift,
                                      local_base + half, valid_count, active_mask, sb, len, hi_act,
                                      kUnknownAct);
        if (!nz_lo && !nz_hi) return false;
        const uint32_t w = loc_eval_s_gf32(st, shift);
        if (nz_lo && !nz_hi) {
            const uint32_t w1 = w ^ 1u;
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
                uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                gfni_copy_and_scale_gf32(px, py, w1, len);
            }
        } else if (!nz_lo && nz_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
                uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                const uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy,
                                        slab.p[3] + oy};
                gfni_scale_gf32(px, py, w, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
                uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                gfni_bfly_r2_inv_gf32(px, py, w, len);
            }
        }
        return true;
    }
    if (cq == 3u && (shift >> 8u) == 0u) {
        const uint8_t rm = build_leaf_mask(local_base, 8u, valid_count, active_mask);
        const uint8_t sh8 = static_cast<uint8_t>(shift);
        const uint8_t w_hi = loc_eval_s_gf8(2u, sh8);
        const uint8_t w_mid0 = loc_eval_s_gf8(1u, sh8);
        const uint8_t d_mid = static_cast<uint8_t>(kLocTowerLchTables.s_basis[1u][2u]);
        const uint8_t d_lo1 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
        const uint8_t d_lo2 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][2u]);
        const uint8_t tw7[7] = {
            w_hi,
            w_mid0,
            static_cast<uint8_t>(w_mid0 ^ d_mid),
            sh8,
            static_cast<uint8_t>(sh8 ^ d_lo1),
            static_cast<uint8_t>(sh8 ^ d_lo2),
            static_cast<uint8_t>(sh8 ^ d_lo1 ^ d_lo2),
        };
        for (int q = 0; q < 4; ++q) {
            gfni_bfly_r8_inv_masked_gf8(slab.p[q] + sb, slab.row_stride, tw7, rm, len);
        }
        return true;
    }
    if (cq == 2u && (shift >> 16u) == 0u) {
        const uint8_t rm = build_leaf_mask(local_base, 4u, valid_count, active_mask);
        if ((shift >> 8u) == 0u) {
            const uint8_t sh8 = static_cast<uint8_t>(shift);
            const uint8_t w_hi = loc_eval_s_gf8(1u, sh8);
            const uint8_t d_lo = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
            for (int q = 0; q < 4; ++q) {
                gfni_bfly_r4_inv_masked_gf8(slab.p[q] + sb, slab.row_stride, w_hi, sh8,
                                            static_cast<uint8_t>(sh8 ^ d_lo), rm, len);
            }
        } else {
            const uint16_t sh16 = static_cast<uint16_t>(shift);
            const uint16_t w_hi = loc_eval_s_gf16(1u, sh16);
            const uint16_t d_lo = static_cast<uint16_t>(kLocTowerLchTables.s_basis[0u][1u]);
            const LocTw16 tw3[3] = {
                loc_make_tw16(w_hi),
                loc_make_tw16(sh16),
                loc_make_tw16(static_cast<uint16_t>(sh16 ^ d_lo)),
            };
            gfni_bfly_r4_inv_masked_gf16(slab.p[0] + sb, slab.p[1] + sb, slab.row_stride, tw3, rm,
                                         len);
            gfni_bfly_r4_inv_masked_gf16(slab.p[2] + sb, slab.p[3] + sb, slab.row_stride, tw3, rm,
                                         len);
        }
        return true;
    }
    const uint32_t lo_act =
        (pre_lo != kUnknownAct)
            ? pre_lo
            : count_active_range(local_base, half, valid_count, active_mask);
    const uint32_t hi_act = known_act - lo_act;
    const uint32_t hi_shift = shift ^ kLocTowerLchTables.s_basis[0][st];
    const bool nz_lo =
        (lo_act != 0u) && gfni_ifft_pruned_gf32_rec(slab, st, shift, local_base, valid_count,
                                                    active_mask, sb, len, lo_act, kUnknownAct);
    const bool nz_hi =
        (hi_act != 0u) &&
        gfni_ifft_pruned_gf32_rec(loc_slab_row_offset(slab, half), st, hi_shift, local_base + half,
                                  valid_count, active_mask, sb, len, hi_act, kUnknownAct);
    if (!nz_lo && !nz_hi) return false;
    const uint32_t w = loc_eval_s_gf32(st, shift);
    if (nz_lo && !nz_hi) {
        const uint32_t w1 = w ^ 1u;
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
            uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
            gfni_copy_and_scale_gf32(px, py, w1, len);
        }
    } else if (!nz_lo && nz_hi) {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
            const uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
            gfni_scale_gf32(px, py, w, len);
        }
    } else {
        for (uint32_t i = 0u; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * slab.row_stride + sb;
            const size_t oy = static_cast<size_t>(i + half) * slab.row_stride + sb;
            uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
            uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
            gfni_bfly_r2_inv_gf32(px, py, w, len);
        }
    }
    return true;
}

void gfni_ifft_pruned_gf32(PlaneSlab slab,
                           uint32_t log_n,
                           uint32_t shift,
                           uint32_t valid_count,
                           const uint8_t* active_mask,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (log_n > kMaxFftDim || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t vc = min_u32(valid_count, n);
    const uint32_t half = n >> 1u;
    const uint32_t root_lo = (log_n >= 1u) ? count_active_range(0u, half, vc, active_mask) : 0u;
    const uint32_t root_hi = (log_n >= 1u) ? count_active_range(half, half, vc, active_mask)
                                           : count_active_range(0u, 1u, vc, active_mask);
    const uint32_t root_act = root_lo + root_hi;
    if (root_act == n) {
        gfni_ifft_gf32(slab, log_n, shift, byte_begin, byte_end);
        return;
    }
    if (root_act == 0u) {
        const size_t total = byte_end - byte_begin;
        for (uint32_t r = 0u; r < n; ++r) {
            const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
            for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, total);
        }
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 4u);
    if (should_promote_dense_ifft(n, vc, root_lo, root_hi)) {
        const size_t total = byte_end - byte_begin;
        if (should_zero_dense_root_once(n, 4u, total, sb_step)) {
            if (active_mask == nullptr) {
                for (uint32_t r = vc; r < n; ++r) {
                    const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
                    for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, total);
                }
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    if (r >= vc || active_mask[r] == 0u) {
                        const size_t off = static_cast<size_t>(r) * slab.row_stride + byte_begin;
                        for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, total);
                    }
                }
            }
            gfni_ifft_gf32(slab, log_n, shift, byte_begin, byte_end);
        } else {
            for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
                const size_t len = min_sz(sb_step, byte_end - sb);
                if (active_mask == nullptr) {
                    for (uint32_t r = vc; r < n; ++r) {
                        const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                        for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, len);
                    }
                } else {
                    for (uint32_t r = 0u; r < n; ++r) {
                        if (r >= vc || active_mask[r] == 0u) {
                            const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                            for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, len);
                        }
                    }
                }
                gfni_ifft_gf32_slab(slab, log_n, shift, sb, len);
            }
        }
        return;
    }
    if (log_n == 3u && (shift >> 8u) == 0u) {
        const uint8_t rm = build_leaf_mask(0u, 8u, vc, active_mask);
        const uint8_t sh8 = static_cast<uint8_t>(shift);
        const uint8_t w_hi = loc_eval_s_gf8(2u, sh8);
        const uint8_t w_mid0 = loc_eval_s_gf8(1u, sh8);
        const uint8_t d_mid = static_cast<uint8_t>(kLocTowerLchTables.s_basis[1u][2u]);
        const uint8_t d_lo1 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]);
        const uint8_t d_lo2 = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][2u]);
        const uint8_t tw7[7] = {
            w_hi,
            w_mid0,
            static_cast<uint8_t>(w_mid0 ^ d_mid),
            sh8,
            static_cast<uint8_t>(sh8 ^ d_lo1),
            static_cast<uint8_t>(sh8 ^ d_lo2),
            static_cast<uint8_t>(sh8 ^ d_lo1 ^ d_lo2),
        };
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            for (int q = 0; q < 4; ++q) {
                gfni_bfly_r8_inv_masked_gf8(slab.p[q] + sb, slab.row_stride, tw7, rm, len);
            }
        }
        return;
    }
    if (log_n == 2u && (shift >> 16u) == 0u) {
        const uint8_t rm = build_leaf_mask(0u, 4u, vc, active_mask);
        if ((shift >> 8u) == 0u) {
            const uint8_t sh8 = static_cast<uint8_t>(shift);
            const uint8_t w_hi = loc_eval_s_gf8(1u, sh8);
            const uint8_t w_lo1 = static_cast<uint8_t>(sh8 ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0u][1u]));
            for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
                const size_t len = min_sz(sb_step, byte_end - sb);
                for (int q = 0; q < 4; ++q) {
                    gfni_bfly_r4_inv_masked_gf8(slab.p[q] + sb, slab.row_stride, w_hi, sh8, w_lo1,
                                                rm, len);
                }
            }
        } else {
            const uint16_t sh16 = static_cast<uint16_t>(shift);
            const uint16_t w_hi = loc_eval_s_gf16(1u, sh16);
            const uint16_t d_lo = static_cast<uint16_t>(kLocTowerLchTables.s_basis[0u][1u]);
            const LocTw16 tw3[3] = {
                loc_make_tw16(w_hi),
                loc_make_tw16(sh16),
                loc_make_tw16(static_cast<uint16_t>(sh16 ^ d_lo)),
            };
            for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
                const size_t len = min_sz(sb_step, byte_end - sb);
                gfni_bfly_r4_inv_masked_gf16(slab.p[0] + sb, slab.p[1] + sb, slab.row_stride, tw3,
                                             rm, len);
                gfni_bfly_r4_inv_masked_gf16(slab.p[2] + sb, slab.p[3] + sb, slab.row_stride, tw3,
                                             rm, len);
            }
        }
        return;
    }
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (!gfni_ifft_pruned_gf32_rec(slab, log_n, shift, 0u, vc, active_mask, sb, len, root_act,
                                       root_lo)) {
            for (uint32_t r = 0u; r < n; ++r) {
                const size_t off = static_cast<size_t>(r) * slab.row_stride + sb;
                for (int q = 0; q < 4; ++q) std::memset(slab.p[q] + off, 0, len);
            }
        }
    }
}

// ============================================================================
// 7a. w^1 Subtree-Skipping Aligned Sub-Coset Output-Pruned FFT
// ============================================================================

void gfni_fft_subcoset_gf8(uint8_t* dst,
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
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            if (dst != src || dst_stride != src_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(dst + static_cast<size_t>(r) * dst_stride + sb,
                              src + static_cast<size_t>(r) * src_stride + sb, len);
                }
            }
            gfni_fft_gf8_slab(dst, dst_stride, log_n, shift, sb, len);
            continue;
        }
        uint8_t cur_shift = shift;
        uint32_t cur_q = log_n;
        {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint8_t w = loc_eval_s_gf8(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint8_t>(w ^ 1u);
                cur_shift = static_cast<uint8_t>(cur_shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][st]));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_lo_only_oop_gf8(dst + static_cast<size_t>(i) * dst_stride + sb,
                                     src + static_cast<size_t>(i) * src_stride + sb,
                                     src + static_cast<size_t>(i + half) * src_stride + sb, w, len);
            }
            --cur_q;
        }
        while (cur_q > sub_log_n) {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint8_t w = loc_eval_s_gf8(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint8_t>(w ^ 1u);
                cur_shift = static_cast<uint8_t>(cur_shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][st]));
            }
            if (w != 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    gfni_mul_add_gf8(dst + static_cast<size_t>(i) * dst_stride + sb,
                                     dst + static_cast<size_t>(i + half) * dst_stride + sb, w, len);
                }
            }
            --cur_q;
        }
        gfni_fft_gf8_slab(dst, dst_stride, sub_log_n, cur_shift, sb, len);
    }
}

void gfni_fft_subcoset_gf16(PlaneSlab dst,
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
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            if (dst.p[0] != src.p[0] || dst.p[1] != src.p[1] || dst.row_stride != src.row_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(dst.p[0] + static_cast<size_t>(r) * dst.row_stride + sb,
                              src.p[0] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    safe_copy(dst.p[1] + static_cast<size_t>(r) * dst.row_stride + sb,
                              src.p[1] + static_cast<size_t>(r) * src.row_stride + sb, len);
                }
            }
            gfni_fft_gf16_slab(dst, log_n, shift, sb, len);
            continue;
        }
        uint16_t cur_shift = shift;
        uint32_t cur_q = log_n;
        {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint16_t w = loc_eval_s_gf16(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint16_t>(w ^ 1u);
                cur_shift = static_cast<uint16_t>(cur_shift ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][st]));
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * dst.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                gfni_lo_only_oop_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + ox, src.p[1] + ox,
                                      src.p[0] + oy, src.p[1] + oy, w, len);
            }
            --cur_q;
        }
        while (cur_q > sub_log_n) {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint16_t w = loc_eval_s_gf16(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w = static_cast<uint16_t>(w ^ 1u);
                cur_shift = static_cast<uint16_t>(cur_shift ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][st]));
            }
            if (w != 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = static_cast<size_t>(i) * dst.row_stride + sb;
                    const size_t oy = static_cast<size_t>(i + half) * dst.row_stride + sb;
                    gfni_mul_add_gf16(dst.p[0] + ox, dst.p[1] + ox, dst.p[0] + oy, dst.p[1] + oy, w,
                                      len);
                }
            }
            --cur_q;
        }
        gfni_fft_gf16_slab(dst, sub_log_n, cur_shift, sb, len);
    }
}

void gfni_fft_subcoset_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t log_n,
                            uint32_t sub_log_n,
                            uint32_t sub_offset,
                            uint32_t shift,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (log_n > kMaxFftDim || sub_log_n > log_n || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (sub_offset >= n || (sub_offset & ((uint32_t{1u} << sub_log_n) - 1u)) != 0u) return;
    if (log_n <= 16u && (shift >> 16u) == 0u) {
        const uint16_t sh16 = static_cast<uint16_t>(shift);
        const PlaneSlab dst_lo{{dst.p[0], dst.p[1], nullptr, nullptr}, dst.row_stride};
        const PlaneSlab dst_hi{{dst.p[2], dst.p[3], nullptr, nullptr}, dst.row_stride};
        const ConstPlaneSlab src_lo{{src.p[0], src.p[1], nullptr, nullptr}, src.row_stride};
        const ConstPlaneSlab src_hi{{src.p[2], src.p[3], nullptr, nullptr}, src.row_stride};
        gfni_fft_subcoset_gf16(dst_lo, src_lo, log_n, sub_log_n, sub_offset, sh16, byte_begin,
                               byte_end);
        gfni_fft_subcoset_gf16(dst_hi, src_hi, log_n, sub_log_n, sub_offset, sh16, byte_begin,
                               byte_end);
        return;
    }
    const size_t sb_step = choose_slab_bytes(n, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (sub_log_n == log_n) {
            if (dst.p[0] != src.p[0] || dst.p[1] != src.p[1] || dst.p[2] != src.p[2] ||
                dst.p[3] != src.p[3] || dst.row_stride != src.row_stride) {
                for (uint32_t r = 0u; r < n; ++r) {
                    for (int q = 0; q < 4; ++q) {
                        safe_copy(dst.p[q] + static_cast<size_t>(r) * dst.row_stride + sb,
                                  src.p[q] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    }
                }
            }
            gfni_fft_gf32_slab(dst, log_n, shift, sb, len);
            continue;
        }
        uint32_t cur_shift = shift;
        uint32_t cur_q = log_n;
        {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint32_t w = loc_eval_s_gf32(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w ^= 1u;
                cur_shift ^= kLocTowerLchTables.s_basis[0][st];
            }
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * dst.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dp[4] = {dst.p[0] + od, dst.p[1] + od, dst.p[2] + od, dst.p[3] + od};
                const uint8_t* spx[4] = {src.p[0] + ox, src.p[1] + ox, src.p[2] + ox, src.p[3] + ox};
                const uint8_t* spy[4] = {src.p[0] + oy, src.p[1] + oy, src.p[2] + oy, src.p[3] + oy};
                gfni_lo_only_oop_gf32(dp, spx, spy, w, len);
            }
            --cur_q;
        }
        while (cur_q > sub_log_n) {
            const uint32_t st = cur_q - 1u;
            const uint32_t half = uint32_t{1u} << st;
            uint32_t w = loc_eval_s_gf32(st, cur_shift);
            if (((sub_offset >> st) & 1u) != 0u) {
                w ^= 1u;
                cur_shift ^= kLocTowerLchTables.s_basis[0][st];
            }
            if (w != 0u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    const size_t ox = static_cast<size_t>(i) * dst.row_stride + sb;
                    const size_t oy = static_cast<size_t>(i + half) * dst.row_stride + sb;
                    uint8_t* px[4] = {dst.p[0] + ox, dst.p[1] + ox, dst.p[2] + ox, dst.p[3] + ox};
                    const uint8_t* py[4] = {dst.p[0] + oy, dst.p[1] + oy, dst.p[2] + oy, dst.p[3] + oy};
                    gfni_mul_add_gf32(px, py, w, len);
                }
            }
            --cur_q;
        }
        gfni_fft_gf32_slab(dst, sub_log_n, cur_shift, sb, len);
    }
}

// ============================================================================
// 7b. w^1 Subtree-Skipping Arbitrary-Target Output-Pruned FFT
// ============================================================================

inline uint32_t lower_bound_u32(const uint32_t* arr, uint32_t lo, uint32_t hi, uint32_t val) noexcept {
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (arr[mid] < val) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

inline bool valid_sorted_targets(const uint32_t* targets, uint32_t num_targets, uint32_t n) noexcept {
    if (!targets || num_targets == 0u || num_targets > n) return false;
    if (targets[0] >= n) return false;
    for (uint32_t i = 1u; i < num_targets; ++i) {
        if (targets[i] <= targets[i - 1u] || targets[i] >= n) return false;
    }
    return true;
}

void gfni_fft_targets_gf8_rec(uint8_t* work,
                              size_t work_stride,
                              uint32_t cq,
                              uint8_t shift,
                              uint32_t local_base,
                              const uint32_t* targets,
                              uint32_t tb,
                              uint32_t te,
                              uint8_t* const* out_targets,
                              size_t sb,
                              size_t len) noexcept {
    if (tb >= te) return;
    if (cq == 0u) {
        safe_copy(out_targets[tb] + sb, work + sb, len);
        return;
    }
    const uint32_t size = uint32_t{1u} << cq;
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t mid = local_base + half;
    const uint32_t tm = lower_bound_u32(targets, tb, te, mid);
    const bool has_lo = (tm > tb);
    const bool has_hi = (tm < te);
    const uint8_t w = loc_eval_s_gf8(st, shift);

    if (cq == 1u) {
        if (has_lo && !has_hi) {
            gfni_lo_only_oop_gf8(out_targets[tb] + sb, work + sb, work + work_stride + sb, w, len);
        } else if (!has_lo && has_hi) {
            gfni_lo_only_oop_gf8(out_targets[tb] + sb, work + sb, work + work_stride + sb,
                                 static_cast<uint8_t>(w ^ 1u), len);
        } else {
            gfni_bfly_r2_fwd_oop_gf8(out_targets[tb] + sb, out_targets[tb + 1u] + sb, work + sb,
                                     work + work_stride + sb, w, len);
        }
        return;
    }

    if (has_lo && !has_hi) {
        if (w != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_mul_add_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                 work + static_cast<size_t>(i + half) * work_stride + sb, w, len);
            }
        }
        gfni_fft_targets_gf8_rec(work, work_stride, st, shift, local_base, targets, tb, tm,
                                 out_targets, sb, len);
        return;
    }
    if (!has_lo && has_hi) {
        const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
        if (w1 != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_mul_add_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                 work + static_cast<size_t>(i + half) * work_stride + sb, w1, len);
            }
        }
        const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][st]));
        gfni_fft_targets_gf8_rec(work, work_stride, st, hi_shift, mid, targets, tm, te, out_targets,
                                 sb, len);
        return;
    }
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    if ((te - tb) * 4u >= size && (tm - tb) >= min_half && (te - tm) >= min_half) {
        gfni_fft_gf8_slab(work, work_stride, cq, shift, sb, len);
        for (uint32_t k = tb; k < te; ++k) {
            safe_copy(out_targets[k] + sb,
                      work + static_cast<size_t>(targets[k] - local_base) * work_stride + sb, len);
        }
        return;
    }
    for (uint32_t i = 0u; i < half; ++i) {
        gfni_bfly_r2_fwd_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                             work + static_cast<size_t>(i + half) * work_stride + sb, w, len);
    }
    gfni_fft_targets_gf8_rec(work, work_stride, st, shift, local_base, targets, tb, tm, out_targets,
                             sb, len);
    const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][st]));
    gfni_fft_targets_gf8_rec(work + static_cast<size_t>(half) * work_stride, work_stride, st,
                             hi_shift, mid, targets, tm, te, out_targets, sb, len);
}

void gfni_fft_targets_gf8(uint8_t* work,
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
    if (num_targets == 0u || log_n > 8u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!valid_sorted_targets(sorted_targets, num_targets, n)) return;
    const size_t sb_step = choose_slab_bytes(n, 1u);
    if (log_n == 0u) {
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            safe_copy(out_targets[0] + sb, src + sb, min_sz(sb_step, byte_end - sb));
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t tm = lower_bound_u32(sorted_targets, 0u, num_targets, half);
    const bool has_lo = (tm > 0u);
    const bool has_hi = (tm < num_targets);
    const uint8_t w = loc_eval_s_gf8(st, shift);
    if (log_n == 1u) {
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            if (has_lo && !has_hi) {
                gfni_lo_only_oop_gf8(out_targets[0] + sb, src + sb, src + src_stride + sb, w, len);
            } else if (!has_lo && has_hi) {
                gfni_lo_only_oop_gf8(out_targets[0] + sb, src + sb, src + src_stride + sb,
                                     static_cast<uint8_t>(w ^ 1u), len);
            } else {
                gfni_bfly_r2_fwd_oop_gf8(out_targets[0] + sb, out_targets[1] + sb, src + sb,
                                         src + src_stride + sb, w, len);
            }
        }
        return;
    }
    const uint8_t hi_shift = static_cast<uint8_t>(shift ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][st]));
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;

    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_lo_only_oop_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                     src + static_cast<size_t>(i) * src_stride + sb,
                                     src + static_cast<size_t>(i + half) * src_stride + sb, w, len);
            }
            gfni_fft_targets_gf8_rec(work, work_stride, st, shift, 0u, sorted_targets, 0u, tm,
                                     out_targets, sb, len);
        } else if (!has_lo && has_hi) {
            const uint8_t w1 = static_cast<uint8_t>(w ^ 1u);
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_lo_only_oop_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                     src + static_cast<size_t>(i) * src_stride + sb,
                                     src + static_cast<size_t>(i + half) * src_stride + sb, w1,
                                     len);
            }
            gfni_fft_targets_gf8_rec(work, work_stride, st, hi_shift, half, sorted_targets, tm,
                                     num_targets, out_targets, sb, len);
        } else if (num_targets * 4u >= n && tm >= min_half && (num_targets - tm) >= min_half) {
            if (work == src && work_stride == src_stride) {
                gfni_fft_gf8_slab(work, work_stride, log_n, shift, sb, len);
            } else if (work != src) {
                const uint32_t q_st = log_n - 2u;
                const uint32_t quarter = uint32_t{1u} << q_st;
                const uint8_t w_lo0 = loc_eval_s_gf8(q_st, shift);
                const uint8_t w_lo1 = static_cast<uint8_t>(w_lo0 ^ static_cast<uint8_t>(kLocTowerLchTables.s_basis[q_st][st]));
                const size_t dstep = static_cast<size_t>(quarter) * work_stride;
                const size_t sstep = static_cast<size_t>(quarter) * src_stride;
                for (uint32_t i = 0u; i < quarter; ++i) {
                    gfni_bfly_r4_fwd_oop_gf8(work + static_cast<size_t>(i) * work_stride + sb, dstep,
                                             src + static_cast<size_t>(i) * src_stride + sb, sstep,
                                             w, w_lo0, w_lo1, len);
                }
                if (q_st > 0u) {
                    const uint8_t b_lo = static_cast<uint8_t>(kLocTowerLchTables.s_basis[0][q_st]);
                    gfni_fft_gf8_slab(work, work_stride, q_st, shift, sb, len);
                    gfni_fft_gf8_slab(work + dstep, work_stride, q_st, static_cast<uint8_t>(shift ^ b_lo), sb, len);
                    gfni_fft_gf8_slab(work + 2u * dstep, work_stride, q_st, hi_shift, sb, len);
                    gfni_fft_gf8_slab(work + 3u * dstep, work_stride, q_st, static_cast<uint8_t>(hi_shift ^ b_lo), sb, len);
                }
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(work + static_cast<size_t>(r) * work_stride + sb,
                              src + static_cast<size_t>(r) * src_stride + sb, len);
                }
                gfni_fft_gf8_slab(work, work_stride, log_n, shift, sb, len);
            }
            for (uint32_t k = 0u; k < num_targets; ++k) {
                safe_copy(out_targets[k] + sb,
                          work + static_cast<size_t>(sorted_targets[k]) * work_stride + sb, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_bfly_r2_fwd_oop_gf8(work + static_cast<size_t>(i) * work_stride + sb,
                                         work + static_cast<size_t>(i + half) * work_stride + sb,
                                         src + static_cast<size_t>(i) * src_stride + sb,
                                         src + static_cast<size_t>(i + half) * src_stride + sb, w,
                                         len);
            }
            gfni_fft_targets_gf8_rec(work, work_stride, st, shift, 0u, sorted_targets, 0u, tm,
                                     out_targets, sb, len);
            gfni_fft_targets_gf8_rec(work + static_cast<size_t>(half) * work_stride, work_stride,
                                     st, hi_shift, half, sorted_targets, tm, num_targets,
                                     out_targets, sb, len);
        }
    }
}

void gfni_fft_targets_gf16_rec(PlaneSlab work,
                               uint32_t cq,
                               uint16_t shift,
                               uint32_t local_base,
                               const uint32_t* targets,
                               uint32_t tb,
                               uint32_t te,
                               PlaneRows out_targets,
                               size_t sb,
                               size_t len) noexcept {
    if (tb >= te) return;
    if (cq == 0u) {
        safe_copy(loc_plane_row_ptr(out_targets, 0u, tb) + sb, work.p[0] + sb, len);
        safe_copy(loc_plane_row_ptr(out_targets, 1u, tb) + sb, work.p[1] + sb, len);
        return;
    }
    const uint32_t size = uint32_t{1u} << cq;
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t mid = local_base + half;
    const uint32_t tm = lower_bound_u32(targets, tb, te, mid);
    const bool has_lo = (tm > tb);
    const bool has_hi = (tm < te);
    const uint16_t w = loc_eval_s_gf16(st, shift);

    if (cq == 1u) {
        if (has_lo && !has_hi) {
            gfni_lo_only_oop_gf16(loc_plane_row_ptr(out_targets, 0u, tb) + sb,
                                  loc_plane_row_ptr(out_targets, 1u, tb) + sb,
                                  work.p[0] + sb, work.p[1] + sb,
                                  work.p[0] + work.row_stride + sb,
                                  work.p[1] + work.row_stride + sb, w, len);
        } else if (!has_lo && has_hi) {
            gfni_lo_only_oop_gf16(loc_plane_row_ptr(out_targets, 0u, tb) + sb,
                                  loc_plane_row_ptr(out_targets, 1u, tb) + sb,
                                  work.p[0] + sb, work.p[1] + sb,
                                  work.p[0] + work.row_stride + sb,
                                  work.p[1] + work.row_stride + sb,
                                  static_cast<uint16_t>(w ^ 1u), len);
        } else {
            gfni_bfly_r2_fwd_oop_gf16(loc_plane_row_ptr(out_targets, 0u, tb) + sb,
                                      loc_plane_row_ptr(out_targets, 1u, tb) + sb,
                                      loc_plane_row_ptr(out_targets, 0u, tb + 1u) + sb,
                                      loc_plane_row_ptr(out_targets, 1u, tb + 1u) + sb,
                                      work.p[0] + sb, work.p[1] + sb,
                                      work.p[0] + work.row_stride + sb,
                                      work.p[1] + work.row_stride + sb, w, len);
        }
        return;
    }

    if (has_lo && !has_hi) {
        if (w != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                gfni_mul_add_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy, w,
                                  len);
            }
        }
        gfni_fft_targets_gf16_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb,
                                  len);
        return;
    }
    if (!has_lo && has_hi) {
        const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
        if (w1 != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                gfni_mul_add_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy,
                                  w1, len);
            }
        }
        const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][st]));
        gfni_fft_targets_gf16_rec(work, st, hi_shift, mid, targets, tm, te, out_targets, sb, len);
        return;
    }
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    if ((te - tb) * 4u >= size && (tm - tb) >= min_half && (te - tm) >= min_half) {
        gfni_fft_gf16_slab(work, cq, shift, sb, len);
        for (uint32_t k = tb; k < te; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - local_base) * work.row_stride + sb;
            safe_copy(loc_plane_row_ptr(out_targets, 0u, k) + sb, work.p[0] + off, len);
            safe_copy(loc_plane_row_ptr(out_targets, 1u, k) + sb, work.p[1] + off, len);
        }
        return;
    }
    for (uint32_t i = 0u; i < half; ++i) {
        const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
        const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
        gfni_bfly_r2_fwd_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy, w,
                              len);
    }
    gfni_fft_targets_gf16_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb, len);
    const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][st]));
    gfni_fft_targets_gf16_rec(loc_slab_row_offset(work, half), st, hi_shift, mid, targets, tm, te,
                              out_targets, sb, len);
}

void gfni_fft_targets_gf16(PlaneSlab work,
                           ConstPlaneSlab src,
                           uint32_t log_n,
                           uint16_t shift,
                           const uint32_t* sorted_targets,
                           uint32_t num_targets,
                           PlaneRows out_targets,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (num_targets == 0u || log_n > 16u || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!valid_sorted_targets(sorted_targets, num_targets, n)) return;
    const size_t sb_step = choose_slab_bytes(n, 2u);
    if (log_n == 0u) {
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            safe_copy(loc_plane_row_ptr(out_targets, 0u, 0u) + sb, src.p[0] + sb, len);
            safe_copy(loc_plane_row_ptr(out_targets, 1u, 0u) + sb, src.p[1] + sb, len);
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t tm = lower_bound_u32(sorted_targets, 0u, num_targets, half);
    const bool has_lo = (tm > 0u);
    const bool has_hi = (tm < num_targets);
    const uint16_t w = loc_eval_s_gf16(st, shift);
    if (log_n == 1u) {
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            if (has_lo && !has_hi) {
                gfni_lo_only_oop_gf16(loc_plane_row_ptr(out_targets, 0u, 0u) + sb,
                                      loc_plane_row_ptr(out_targets, 1u, 0u) + sb,
                                      src.p[0] + sb, src.p[1] + sb,
                                      src.p[0] + src.row_stride + sb,
                                      src.p[1] + src.row_stride + sb, w, len);
            } else if (!has_lo && has_hi) {
                gfni_lo_only_oop_gf16(loc_plane_row_ptr(out_targets, 0u, 0u) + sb,
                                      loc_plane_row_ptr(out_targets, 1u, 0u) + sb,
                                      src.p[0] + sb, src.p[1] + sb,
                                      src.p[0] + src.row_stride + sb,
                                      src.p[1] + src.row_stride + sb,
                                      static_cast<uint16_t>(w ^ 1u), len);
            } else {
                gfni_bfly_r2_fwd_oop_gf16(loc_plane_row_ptr(out_targets, 0u, 0u) + sb,
                                          loc_plane_row_ptr(out_targets, 1u, 0u) + sb,
                                          loc_plane_row_ptr(out_targets, 0u, 1u) + sb,
                                          loc_plane_row_ptr(out_targets, 1u, 1u) + sb,
                                          src.p[0] + sb, src.p[1] + sb,
                                          src.p[0] + src.row_stride + sb,
                                          src.p[1] + src.row_stride + sb, w, len);
            }
        }
        return;
    }
    const uint16_t hi_shift = static_cast<uint16_t>(shift ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][st]));
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    const bool same_slab = (work.p[0] == src.p[0] && work.p[1] == src.p[1] && work.row_stride == src.row_stride);
    const bool disjoint_slab = (work.p[0] != src.p[0] && work.p[1] != src.p[1] &&
                                work.p[0] != src.p[1] && work.p[1] != src.p[0]);

    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                gfni_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + ox, src.p[1] + ox,
                                      src.p[0] + oy, src.p[1] + oy, w, len);
            }
            gfni_fft_targets_gf16_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets, sb,
                                      len);
        } else if (!has_lo && has_hi) {
            const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                gfni_lo_only_oop_gf16(work.p[0] + od, work.p[1] + od, src.p[0] + ox, src.p[1] + ox,
                                      src.p[0] + oy, src.p[1] + oy, w1, len);
            }
            gfni_fft_targets_gf16_rec(work, st, hi_shift, half, sorted_targets, tm, num_targets,
                                      out_targets, sb, len);
        } else if (num_targets * 4u >= n && tm >= min_half && (num_targets - tm) >= min_half) {
            if (same_slab) {
                gfni_fft_gf16_slab(work, log_n, shift, sb, len);
            } else if (disjoint_slab) {
                const uint32_t q_st = log_n - 2u;
                const uint32_t quarter = uint32_t{1u} << q_st;
                const uint16_t w_lo0 = loc_eval_s_gf16(q_st, shift);
                const uint16_t w_lo1 = static_cast<uint16_t>(w_lo0 ^ static_cast<uint16_t>(kLocTowerLchTables.s_basis[q_st][st]));
                const bool both_gf8 = (((w | w_lo0 | w_lo1) >> 8u) == 0u);
                const bool both_gf16 = ((w >> 8u) != 0u) && (((w_lo0 | w_lo1) >> 8u) != 0u);
                if (both_gf8 || both_gf16) {
                    const size_t dstep = static_cast<size_t>(quarter) * work.row_stride;
                    const size_t sstep = static_cast<size_t>(quarter) * src.row_stride;
                    if (both_gf8) {
                        const uint8_t w8 = static_cast<uint8_t>(w);
                        const uint8_t l0 = static_cast<uint8_t>(w_lo0);
                        const uint8_t l1 = static_cast<uint8_t>(w_lo1);
                        for (uint32_t i = 0u; i < quarter; ++i) {
                            const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                            const size_t os = static_cast<size_t>(i) * src.row_stride + sb;
                            gfni_bfly_r4_fwd_oop_gf8(work.p[0] + od, dstep, src.p[0] + os, sstep, w8, l0, l1, len);
                            gfni_bfly_r4_fwd_oop_gf8(work.p[1] + od, dstep, src.p[1] + os, sstep, w8, l0, l1, len);
                        }
                    } else {
                        const LocTw16 tw3[3] = {loc_make_tw16(w), loc_make_tw16(w_lo0), loc_make_tw16(w_lo1)};
                        for (uint32_t i = 0u; i < quarter; ++i) {
                            const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                            const size_t os = static_cast<size_t>(i) * src.row_stride + sb;
                            gfni_bfly_r4_fwd_oop_gf16(work.p[0] + od, work.p[1] + od, dstep,
                                                      src.p[0] + os, src.p[1] + os, sstep, tw3, len);
                        }
                    }
                    if (q_st > 0u) {
                        const uint16_t b_lo = static_cast<uint16_t>(kLocTowerLchTables.s_basis[0][q_st]);
                        gfni_fft_gf16_slab(work, q_st, shift, sb, len);
                        gfni_fft_gf16_slab(loc_slab_row_offset(work, quarter), q_st, static_cast<uint16_t>(shift ^ b_lo), sb, len);
                        gfni_fft_gf16_slab(loc_slab_row_offset(work, 2u * quarter), q_st, hi_shift, sb, len);
                        gfni_fft_gf16_slab(loc_slab_row_offset(work, 3u * quarter), q_st, static_cast<uint16_t>(hi_shift ^ b_lo), sb, len);
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const size_t odx = static_cast<size_t>(i) * work.row_stride + sb;
                        const size_t ody = static_cast<size_t>(i + half) * work.row_stride + sb;
                        const size_t osx = static_cast<size_t>(i) * src.row_stride + sb;
                        const size_t osy = static_cast<size_t>(i + half) * src.row_stride + sb;
                        gfni_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
                                                  work.p[1] + ody, src.p[0] + osx, src.p[1] + osx,
                                                  src.p[0] + osy, src.p[1] + osy, w, len);
                    }
                    gfni_fft_gf16_slab(work, st, shift, sb, len);
                    gfni_fft_gf16_slab(loc_slab_row_offset(work, half), st, hi_shift, sb, len);
                }
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    safe_copy(work.p[0] + static_cast<size_t>(r) * work.row_stride + sb,
                              src.p[0] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    safe_copy(work.p[1] + static_cast<size_t>(r) * work.row_stride + sb,
                              src.p[1] + static_cast<size_t>(r) * src.row_stride + sb, len);
                }
                gfni_fft_gf16_slab(work, log_n, shift, sb, len);
            }
            for (uint32_t k = 0u; k < num_targets; ++k) {
                const size_t off = static_cast<size_t>(sorted_targets[k]) * work.row_stride + sb;
                safe_copy(loc_plane_row_ptr(out_targets, 0u, k) + sb, work.p[0] + off, len);
                safe_copy(loc_plane_row_ptr(out_targets, 1u, k) + sb, work.p[1] + off, len);
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t odx = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ody = static_cast<size_t>(i + half) * work.row_stride + sb;
                const size_t osx = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t osy = static_cast<size_t>(i + half) * src.row_stride + sb;
                gfni_bfly_r2_fwd_oop_gf16(work.p[0] + odx, work.p[1] + odx, work.p[0] + ody,
                                          work.p[1] + ody, src.p[0] + osx, src.p[1] + osx,
                                          src.p[0] + osy, src.p[1] + osy, w, len);
            }
            gfni_fft_targets_gf16_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets, sb,
                                      len);
            gfni_fft_targets_gf16_rec(loc_slab_row_offset(work, half), st, hi_shift, half,
                                      sorted_targets, tm, num_targets, out_targets, sb, len);
        }
    }
}

void gfni_fft_targets_gf32_rec(PlaneSlab work,
                               uint32_t cq,
                               uint32_t shift,
                               uint32_t local_base,
                               const uint32_t* targets,
                               uint32_t tb,
                               uint32_t te,
                               PlaneRows out_targets,
                               size_t sb,
                               size_t len) noexcept {
    if (tb >= te) return;
    if (cq == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            safe_copy(loc_plane_row_ptr(out_targets, q, tb) + sb, work.p[q] + sb, len);
        }
        return;
    }
    const uint32_t size = uint32_t{1u} << cq;
    const uint32_t st = cq - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t mid = local_base + half;
    const uint32_t tm = lower_bound_u32(targets, tb, te, mid);
    const bool has_lo = (tm > tb);
    const bool has_hi = (tm < te);
    const uint32_t w = loc_eval_s_gf32(st, shift);

    if (cq == 1u) {
        const uint8_t* spx[4] = {work.p[0] + sb, work.p[1] + sb, work.p[2] + sb, work.p[3] + sb};
        const uint8_t* spy[4] = {work.p[0] + work.row_stride + sb, work.p[1] + work.row_stride + sb,
                                 work.p[2] + work.row_stride + sb, work.p[3] + work.row_stride + sb};
        uint8_t* d0[4] = {loc_plane_row_ptr(out_targets, 0u, tb) + sb,
                          loc_plane_row_ptr(out_targets, 1u, tb) + sb,
                          loc_plane_row_ptr(out_targets, 2u, tb) + sb,
                          loc_plane_row_ptr(out_targets, 3u, tb) + sb};
        if (has_lo && !has_hi) {
            gfni_lo_only_oop_gf32(d0, spx, spy, w, len);
        } else if (!has_lo && has_hi) {
            gfni_lo_only_oop_gf32(d0, spx, spy, w ^ 1u, len);
        } else {
            uint8_t* d1[4] = {loc_plane_row_ptr(out_targets, 0u, tb + 1u) + sb,
                              loc_plane_row_ptr(out_targets, 1u, tb + 1u) + sb,
                              loc_plane_row_ptr(out_targets, 2u, tb + 1u) + sb,
                              loc_plane_row_ptr(out_targets, 3u, tb + 1u) + sb};
            gfni_bfly_r2_fwd_oop_gf32(d0, d1, spx, spy, w, len);
        }
        return;
    }

    if (has_lo && !has_hi) {
        if (w != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                uint8_t* px[4] = {work.p[0] + ox, work.p[1] + ox, work.p[2] + ox, work.p[3] + ox};
                const uint8_t* py[4] = {work.p[0] + oy, work.p[1] + oy, work.p[2] + oy, work.p[3] + oy};
                gfni_mul_add_gf32(px, py, w, len);
            }
        }
        gfni_fft_targets_gf32_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb,
                                  len);
        return;
    }
    if (!has_lo && has_hi) {
        const uint32_t w1 = w ^ 1u;
        if (w1 != 0u) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
                uint8_t* px[4] = {work.p[0] + ox, work.p[1] + ox, work.p[2] + ox, work.p[3] + ox};
                const uint8_t* py[4] = {work.p[0] + oy, work.p[1] + oy, work.p[2] + oy, work.p[3] + oy};
                gfni_mul_add_gf32(px, py, w1, len);
            }
        }
        gfni_fft_targets_gf32_rec(work, st, shift ^ kLocTowerLchTables.s_basis[0][st], mid, targets, tm, te,
                                  out_targets, sb, len);
        return;
    }
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    if ((te - tb) * 4u >= size && (tm - tb) >= min_half && (te - tm) >= min_half) {
        gfni_fft_gf32_slab(work, cq, shift, sb, len);
        for (uint32_t k = tb; k < te; ++k) {
            const size_t off = static_cast<size_t>(targets[k] - local_base) * work.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                safe_copy(loc_plane_row_ptr(out_targets, q, k) + sb, work.p[q] + off, len);
            }
        }
        return;
    }
    for (uint32_t i = 0u; i < half; ++i) {
        const size_t ox = static_cast<size_t>(i) * work.row_stride + sb;
        const size_t oy = static_cast<size_t>(i + half) * work.row_stride + sb;
        uint8_t* px[4] = {work.p[0] + ox, work.p[1] + ox, work.p[2] + ox, work.p[3] + ox};
        uint8_t* py[4] = {work.p[0] + oy, work.p[1] + oy, work.p[2] + oy, work.p[3] + oy};
        gfni_bfly_r2_fwd_gf32(px, py, w, len);
    }
    gfni_fft_targets_gf32_rec(work, st, shift, local_base, targets, tb, tm, out_targets, sb, len);
    gfni_fft_targets_gf32_rec(loc_slab_row_offset(work, half), st, shift ^ kLocTowerLchTables.s_basis[0][st], mid,
                              targets, tm, te, out_targets, sb, len);
}

void gfni_fft_targets_gf32(PlaneSlab work,
                           ConstPlaneSlab src,
                           uint32_t log_n,
                           uint32_t shift,
                           const uint32_t* sorted_targets,
                           uint32_t num_targets,
                           PlaneRows out_targets,
                           size_t byte_begin,
                           size_t byte_end) noexcept {
    if (num_targets == 0u || log_n > kMaxFftDim || byte_begin >= byte_end) return;
    const uint32_t n = uint32_t{1u} << log_n;
    if (!valid_sorted_targets(sorted_targets, num_targets, n)) return;
    const size_t sb_step = choose_slab_bytes(n, 4u);
    if (log_n == 0u) {
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            for (uint32_t q = 0u; q < 4u; ++q) {
                safe_copy(loc_plane_row_ptr(out_targets, q, 0u) + sb, src.p[q] + sb, len);
            }
        }
        return;
    }
    const uint32_t st = log_n - 1u;
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t tm = lower_bound_u32(sorted_targets, 0u, num_targets, half);
    const bool has_lo = (tm > 0u);
    const bool has_hi = (tm < num_targets);
    const uint32_t w = loc_eval_s_gf32(st, shift);
    if (log_n == 1u) {
        for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
            const size_t len = min_sz(sb_step, byte_end - sb);
            const uint8_t* spx[4] = {src.p[0] + sb, src.p[1] + sb, src.p[2] + sb, src.p[3] + sb};
            const uint8_t* spy[4] = {src.p[0] + src.row_stride + sb, src.p[1] + src.row_stride + sb,
                                     src.p[2] + src.row_stride + sb, src.p[3] + src.row_stride + sb};
            uint8_t* d0[4] = {loc_plane_row_ptr(out_targets, 0u, 0u) + sb,
                              loc_plane_row_ptr(out_targets, 1u, 0u) + sb,
                              loc_plane_row_ptr(out_targets, 2u, 0u) + sb,
                              loc_plane_row_ptr(out_targets, 3u, 0u) + sb};
            if (has_lo && !has_hi) {
                gfni_lo_only_oop_gf32(d0, spx, spy, w, len);
            } else if (!has_lo && has_hi) {
                gfni_lo_only_oop_gf32(d0, spx, spy, w ^ 1u, len);
            } else {
                uint8_t* d1[4] = {loc_plane_row_ptr(out_targets, 0u, 1u) + sb,
                                  loc_plane_row_ptr(out_targets, 1u, 1u) + sb,
                                  loc_plane_row_ptr(out_targets, 2u, 1u) + sb,
                                  loc_plane_row_ptr(out_targets, 3u, 1u) + sb};
                gfni_bfly_r2_fwd_oop_gf32(d0, d1, spx, spy, w, len);
            }
        }
        return;
    }
    const uint32_t hi_shift = shift ^ kLocTowerLchTables.s_basis[0][st];
    const uint32_t min_half = (half >= 8u) ? (half >> 3u) : 1u;
    const bool same_slab = (work.p[0] == src.p[0] && work.p[1] == src.p[1] &&
                            work.p[2] == src.p[2] && work.p[3] == src.p[3] &&
                            work.row_stride == src.row_stride);
    bool disjoint_slab = true;
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            if (work.p[a] == src.p[b]) disjoint_slab = false;
        }
    }

    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        if (has_lo && !has_hi) {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dp[4] = {work.p[0] + od, work.p[1] + od, work.p[2] + od, work.p[3] + od};
                const uint8_t* spx[4] = {src.p[0] + ox, src.p[1] + ox, src.p[2] + ox, src.p[3] + ox};
                const uint8_t* spy[4] = {src.p[0] + oy, src.p[1] + oy, src.p[2] + oy, src.p[3] + oy};
                gfni_lo_only_oop_gf32(dp, spx, spy, w, len);
            }
            gfni_fft_targets_gf32_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets, sb,
                                      len);
        } else if (!has_lo && has_hi) {
            const uint32_t w1 = w ^ 1u;
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dp[4] = {work.p[0] + od, work.p[1] + od, work.p[2] + od, work.p[3] + od};
                const uint8_t* spx[4] = {src.p[0] + ox, src.p[1] + ox, src.p[2] + ox, src.p[3] + ox};
                const uint8_t* spy[4] = {src.p[0] + oy, src.p[1] + oy, src.p[2] + oy, src.p[3] + oy};
                gfni_lo_only_oop_gf32(dp, spx, spy, w1, len);
            }
            gfni_fft_targets_gf32_rec(work, st, hi_shift, half, sorted_targets, tm,
                                      num_targets, out_targets, sb, len);
        } else if (num_targets * 4u >= n && tm >= min_half && (num_targets - tm) >= min_half) {
            if (same_slab) {
                gfni_fft_gf32_slab(work, log_n, shift, sb, len);
            } else if (disjoint_slab) {
                bool did_r4 = false;
                if (log_n >= 2u) {
                    const uint32_t q_st = log_n - 2u;
                    const uint32_t quarter = uint32_t{1u} << q_st;
                    const uint32_t w_lo0 = loc_eval_s_gf32(q_st, shift);
                    const uint32_t w_lo1 = w_lo0 ^ kLocTowerLchTables.s_basis[q_st][st];
                    const bool both_gf8 = (((w | w_lo0 | w_lo1) >> 8u) == 0u);
                    const bool both_gf16 = (((w | w_lo0 | w_lo1) >> 16u) == 0u) &&
                                           ((w >> 8u) != 0u) && (((w_lo0 | w_lo1) >> 8u) != 0u);
                    if (both_gf8 || both_gf16) {
                        const size_t dstep = static_cast<size_t>(quarter) * work.row_stride;
                        const size_t sstep = static_cast<size_t>(quarter) * src.row_stride;
                        if (both_gf8) {
                            const uint8_t w8 = static_cast<uint8_t>(w);
                            const uint8_t l0 = static_cast<uint8_t>(w_lo0);
                            const uint8_t l1 = static_cast<uint8_t>(w_lo1);
                            for (uint32_t i = 0u; i < quarter; ++i) {
                                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                                const size_t os = static_cast<size_t>(i) * src.row_stride + sb;
                                for (int q = 0; q < 4; ++q) {
                                    gfni_bfly_r4_fwd_oop_gf8(work.p[q] + od, dstep, src.p[q] + os, sstep, w8, l0, l1, len);
                                }
                            }
                        } else {
                            const LocTw16 tw3[3] = {
                                loc_make_tw16(static_cast<uint16_t>(w)),
                                loc_make_tw16(static_cast<uint16_t>(w_lo0)),
                                loc_make_tw16(static_cast<uint16_t>(w_lo1)),
                            };
                            for (uint32_t i = 0u; i < quarter; ++i) {
                                const size_t od = static_cast<size_t>(i) * work.row_stride + sb;
                                const size_t os = static_cast<size_t>(i) * src.row_stride + sb;
                                gfni_bfly_r4_fwd_oop_gf16(work.p[0] + od, work.p[1] + od, dstep,
                                                          src.p[0] + os, src.p[1] + os, sstep, tw3, len);
                                gfni_bfly_r4_fwd_oop_gf16(work.p[2] + od, work.p[3] + od, dstep,
                                                          src.p[2] + os, src.p[3] + os, sstep, tw3, len);
                            }
                        }
                        if (q_st > 0u) {
                            const uint32_t b_lo = kLocTowerLchTables.s_basis[0][q_st];
                            gfni_fft_gf32_slab(work, q_st, shift, sb, len);
                            gfni_fft_gf32_slab(loc_slab_row_offset(work, quarter), q_st, shift ^ b_lo, sb, len);
                            gfni_fft_gf32_slab(loc_slab_row_offset(work, 2u * quarter), q_st, hi_shift, sb, len);
                            gfni_fft_gf32_slab(loc_slab_row_offset(work, 3u * quarter), q_st, hi_shift ^ b_lo, sb, len);
                        }
                        did_r4 = true;
                    }
                }
                if (!did_r4) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const size_t odx = static_cast<size_t>(i) * work.row_stride + sb;
                        const size_t ody = static_cast<size_t>(i + half) * work.row_stride + sb;
                        const size_t osx = static_cast<size_t>(i) * src.row_stride + sb;
                        const size_t osy = static_cast<size_t>(i + half) * src.row_stride + sb;
                        uint8_t* dx[4] = {work.p[0] + odx, work.p[1] + odx, work.p[2] + odx, work.p[3] + odx};
                        uint8_t* dy[4] = {work.p[0] + ody, work.p[1] + ody, work.p[2] + ody, work.p[3] + ody};
                        const uint8_t* sx[4] = {src.p[0] + osx, src.p[1] + osx, src.p[2] + osx, src.p[3] + osx};
                        const uint8_t* sy[4] = {src.p[0] + osy, src.p[1] + osy, src.p[2] + osy, src.p[3] + osy};
                        gfni_bfly_r2_fwd_oop_gf32(dx, dy, sx, sy, w, len);
                    }
                    if (st > 0u) {
                        gfni_fft_gf32_slab(work, st, shift, sb, len);
                        gfni_fft_gf32_slab(loc_slab_row_offset(work, half), st, hi_shift, sb, len);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < n; ++r) {
                    for (int q = 0; q < 4; ++q) {
                        safe_copy(work.p[q] + static_cast<size_t>(r) * work.row_stride + sb,
                                  src.p[q] + static_cast<size_t>(r) * src.row_stride + sb, len);
                    }
                }
                gfni_fft_gf32_slab(work, log_n, shift, sb, len);
            }
            for (uint32_t k = 0u; k < num_targets; ++k) {
                const size_t off = static_cast<size_t>(sorted_targets[k]) * work.row_stride + sb;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    safe_copy(loc_plane_row_ptr(out_targets, q, k) + sb, work.p[q] + off, len);
                }
            }
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t odx = static_cast<size_t>(i) * work.row_stride + sb;
                const size_t ody = static_cast<size_t>(i + half) * work.row_stride + sb;
                const size_t osx = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t osy = static_cast<size_t>(i + half) * src.row_stride + sb;
                uint8_t* dx[4] = {work.p[0] + odx, work.p[1] + odx, work.p[2] + odx, work.p[3] + odx};
                uint8_t* dy[4] = {work.p[0] + ody, work.p[1] + ody, work.p[2] + ody, work.p[3] + ody};
                const uint8_t* sx[4] = {src.p[0] + osx, src.p[1] + osx, src.p[2] + osx, src.p[3] + osx};
                const uint8_t* sy[4] = {src.p[0] + osy, src.p[1] + osy, src.p[2] + osy, src.p[3] + osy};
                gfni_bfly_r2_fwd_oop_gf32(dx, dy, sx, sy, w, len);
            }
            gfni_fft_targets_gf32_rec(work, st, shift, 0u, sorted_targets, 0u, tm, out_targets, sb,
                                      len);
            gfni_fft_targets_gf32_rec(loc_slab_row_offset(work, half), st, hi_shift,
                                      half, sorted_targets, tm, num_targets, out_targets, sb, len);
        }
    }
}

// ============================================================================
// 8. Online Incremental IFFT Step (ctz(idx + 1) Tournament Tree)
// ============================================================================

void gfni_ifft_online_step_gf8(uint8_t* p0,
                               size_t row_stride,
                               uint32_t idx,
                               uint32_t max_levels,
                               uint8_t shift,
                               size_t byte_begin,
                               size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 256u) return;
    uint32_t levels = static_cast<uint32_t>(loc_ctz(idx + 1u));
    if (levels > max_levels) levels = max_levels;
    if (levels > 8u) levels = 8u;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 1u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint8_t w = loc_lch_twiddle_gf8(st, shift, base);
            for (uint32_t i = 0u; i < half; ++i) {
                gfni_bfly_r2_inv_gf8(p0 + static_cast<size_t>(base + i) * row_stride + sb,
                                     p0 + static_cast<size_t>(base + i + half) * row_stride + sb, w,
                                     len);
            }
        }
    }
}

void gfni_ifft_online_step_gf16(PlaneSlab slab,
                                uint32_t idx,
                                uint32_t max_levels,
                                uint16_t shift,
                                size_t byte_begin,
                                size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= 65536u) return;
    uint32_t levels = static_cast<uint32_t>(loc_ctz(idx + 1u));
    if (levels > max_levels) levels = max_levels;
    if (levels > 16u) levels = 16u;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 2u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint16_t w = loc_lch_twiddle_gf16(st, shift, base);
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + i + half) * slab.row_stride + sb;
                gfni_bfly_r2_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy,
                                      slab.p[1] + oy, w, len);
            }
        }
    }
}

void gfni_ifft_online_step_gf32(PlaneSlab slab,
                                uint32_t idx,
                                uint32_t max_levels,
                                uint32_t shift,
                                size_t byte_begin,
                                size_t byte_end) noexcept {
    if (byte_begin >= byte_end || max_levels == 0u || idx >= kMaxDomainSize) return;
    uint32_t levels = static_cast<uint32_t>(loc_ctz(idx + 1u));
    if (levels > max_levels) levels = max_levels;
    if (levels > kMaxFftDim) levels = kMaxFftDim;
    if (levels == 0u) return;
    const size_t sb_step = choose_slab_bytes(uint32_t{1u} << levels, 4u);
    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t len = min_sz(sb_step, byte_end - sb);
        for (uint32_t st = 0u; st < levels; ++st) {
            const uint32_t half = uint32_t{1u} << st;
            const uint32_t step = half << 1u;
            const uint32_t base = (idx + 1u) - step;
            const uint32_t w = loc_lch_twiddle_gf32(st, shift, base);
            for (uint32_t i = 0u; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + i + half) * slab.row_stride + sb;
                uint8_t* px[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* py[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                gfni_bfly_r2_inv_gf32(px, py, w, len);
            }
        }
    }
}

// ============================================================================
// 9. Zero-Multiply Single-Pass Ascending Novel-Basis Formal Derivative (Any `len`)
//    (Df)[i] = XOR_{j : (i & 2^j)==0, (i|2^j) < len} f[i | 2^j]
//    Because (i | 2^j) > i strictly, ascending 8-row register blocks are exact in-place!
//    Peak 10/16 YMMs, 0 spills, 0 recursive xor_buf calls.
// ============================================================================

CHEETAH_NOINLINE_NOVEC void gfni_deriv_block8_tail(uint8_t* dst,
                                                   size_t stride,
                                                   const uint8_t* const* full_partners,
                                                   uint32_t n_full,
                                                   const uint8_t* partial_partner,
                                                   uint32_t partial_cnt,
                                                   size_t off,
                                                   size_t bytes) noexcept {
    GFNI_NOVEC_LOOP
    for (; off < bytes; ++off) {
        const uint8_t v1 = dst[1u * stride + off];
        const uint8_t v2 = dst[2u * stride + off];
        const uint8_t v3 = dst[3u * stride + off];
        const uint8_t v4 = dst[4u * stride + off];
        const uint8_t v5 = dst[5u * stride + off];
        const uint8_t v6 = dst[6u * stride + off];
        const uint8_t v7 = dst[7u * stride + off];
        uint8_t o[8] = {
            static_cast<uint8_t>(v1 ^ v2 ^ v4),
            static_cast<uint8_t>(v3 ^ v5),
            static_cast<uint8_t>(v3 ^ v6),
            v7,
            static_cast<uint8_t>(v5 ^ v6),
            v7,
            v7,
            0u,
        };
        for (uint32_t p = 0u; p < n_full; ++p) {
            const uint8_t* hp = full_partners[p] + off;
            for (uint32_t r = 0u; r < 8u; ++r) {
                o[r] = static_cast<uint8_t>(o[r] ^ hp[r * stride]);
            }
        }
        if (partial_cnt > 0u) {
            const uint8_t* pp = partial_partner + off;
            for (uint32_t r = 0u; r < partial_cnt; ++r) {
                o[r] = static_cast<uint8_t>(o[r] ^ pp[r * stride]);
            }
        }
        for (uint32_t r = 0u; r < 8u; ++r) {
            dst[r * stride + off] = o[r];
        }
    }
}

CHEETAH_NOINLINE void gfni_deriv_block8_avx2(uint8_t* dst,
                                             size_t stride,
                                             const uint8_t* const* full_partners,
                                             uint32_t n_full,
                                             const uint8_t* partial_partner,
                                             uint32_t partial_cnt,
                                             size_t bytes) noexcept {
    const size_t s2 = stride * 2u;
    const size_t s3 = stride * 3u;
    const size_t s4 = stride * 4u;
    const size_t s5 = stride * 5u;
    const size_t s6 = stride * 6u;
    const size_t s7 = stride * 7u;
    size_t off = 0u;
    for (; bytes - off >= 32u; off += 32u) {
        uint8_t* dp = dst + off;
        const __m256i v3 = vload(dp + s3);
        const __m256i v5 = vload(dp + s5);
        const __m256i v6 = vload(dp + s6);
        const __m256i v7 = vload(dp + s7);
        __m256i o0 = vxor(vxor(vload(dp + stride), vload(dp + s2)), vload(dp + s4));
        __m256i o1 = vxor(v3, v5);
        __m256i o2 = vxor(v3, v6);
        __m256i o3 = v7;
        __m256i o4 = vxor(v5, v6);
        __m256i o5 = v7;
        __m256i o6 = v7;
        __m256i o7 = _mm256_setzero_si256();

        for (uint32_t p = 0u; p < n_full; ++p) {
            const uint8_t* hp = full_partners[p] + off;
            o0 = vxor(o0, vload(hp));
            o1 = vxor(o1, vload(hp + stride));
            o2 = vxor(o2, vload(hp + s2));
            o3 = vxor(o3, vload(hp + s3));
            o4 = vxor(o4, vload(hp + s4));
            o5 = vxor(o5, vload(hp + s5));
            o6 = vxor(o6, vload(hp + s6));
            o7 = vxor(o7, vload(hp + s7));
        }
        if (CHEETAH_UNLIKELY(partial_cnt > 0u)) {
            const uint8_t* pp = partial_partner + off;
            o0 = vxor(o0, vload(pp));
            if (partial_cnt > 1u) o1 = vxor(o1, vload(pp + stride));
            if (partial_cnt > 2u) o2 = vxor(o2, vload(pp + s2));
            if (partial_cnt > 3u) o3 = vxor(o3, vload(pp + s3));
            if (partial_cnt > 4u) o4 = vxor(o4, vload(pp + s4));
            if (partial_cnt > 5u) o5 = vxor(o5, vload(pp + s5));
            if (partial_cnt > 6u) o6 = vxor(o6, vload(pp + s6));
        }

        vstore(dp, o0);
        vstore(dp + stride, o1);
        vstore(dp + s2, o2);
        vstore(dp + s3, o3);
        vstore(dp + s4, o4);
        vstore(dp + s5, o5);
        vstore(dp + s6, o6);
        vstore(dp + s7, o7);
    }
    if (CHEETAH_UNLIKELY(off < bytes)) {
        gfni_deriv_block8_tail(dst, stride, full_partners, n_full, partial_partner, partial_cnt,
                               off, bytes);
    }
}

void gfni_deriv_tail_rows(uint8_t* base,
                          size_t stride,
                          uint32_t rem_rows,
                          size_t bytes) noexcept {
    for (uint32_t r = 0u; r < rem_rows; ++r) {
        uint8_t* dst = base + static_cast<size_t>(r) * stride;
        bool first = true;
        for (uint32_t bit = 1u; bit < 8u; bit <<= 1u) {
            if ((r & bit) == 0u) {
                const uint32_t p = r | bit;
                if (p < rem_rows) {
                    const uint8_t* src = base + static_cast<size_t>(p) * stride;
                    if (first) {
                        std::memcpy(dst, src, bytes);
                        first = false;
                    } else {
                        gfni_xor_buf(dst, src, bytes);
                    }
                }
            }
        }
        if (first) {
            std::memset(dst, 0, bytes);
        }
    }
}

void gfni_deriv_novel_plane(uint8_t* p0,
                            size_t row_stride,
                            uint32_t len,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (!p0 || len == 0u || byte_begin >= byte_end) return;
    const size_t sb_step = choose_slab_bytes(len, 1u);
    const uint32_t full_blocks = len >> 3u;
    const uint32_t rem_rows = len & 7u;
    const uint8_t* full_partners[32];

    for (size_t sb = byte_begin; sb < byte_end; sb += min_sz(sb_step, byte_end - sb)) {
        const size_t bytes = min_sz(sb_step, byte_end - sb);
        for (uint32_t b = 0u; b < full_blocks; ++b) {
            const uint32_t base = b << 3u;
            uint32_t n_full = 0u;
            const uint8_t* partial_partner = nullptr;
            uint32_t partial_cnt = 0u;
            for (uint32_t bit = 8u; bit < len;) {
                if ((base & bit) == 0u) {
                    const uint32_t pb = base | bit;
                    if (pb < len) {
                        const uint8_t* ptr = p0 + static_cast<size_t>(pb) * row_stride + sb;
                        if (len - pb >= 8u) {
                            full_partners[n_full++] = ptr;
                        } else {
                            partial_partner = ptr;
                            partial_cnt = len - pb;
                        }
                    }
                }
                if (bit > (UINT32_MAX >> 1u)) break;
                bit <<= 1u;
            }
            gfni_deriv_block8_avx2(p0 + static_cast<size_t>(base) * row_stride + sb, row_stride,
                                   full_partners, n_full, partial_partner, partial_cnt, bytes);
        }
        if (rem_rows > 0u) {
            gfni_deriv_tail_rows(p0 + static_cast<size_t>(full_blocks << 3u) * row_stride + sb,
                                 row_stride, rem_rows, bytes);
        }
    }
}

// ============================================================================
// 9. Element-wise GF(2^16) / GF(2^32) Batch Inversion + 1D Interleaved LCH-FFT
//    (Theorem 1.3, 256-bit GFNI: 32 lanes per block; see kernels_avx512_gfni.cpp.)
// ============================================================================

constexpr uint64_t loc_affine_from_cols(const uint8_t (&cols)[8]) noexcept {
    uint64_t mat = 0u;
    for (int r = 0; r < 8; ++r) {
        uint8_t row = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((cols[i] >> r) & 1u) != 0u) {
                row = static_cast<uint8_t>(row | (1u << i));
            }
        }
        mat |= static_cast<uint64_t>(row) << (8 * (7 - r));
    }
    return mat;
}

constexpr uint64_t loc_affine_mul_sq(uint8_t c) noexcept {
    uint8_t cols[8]{};
    for (int k = 0; k < 8; ++k) {
        const uint8_t e = static_cast<uint8_t>(1u << k);
        cols[k] = gf8_mul(c, gf8_mul(e, e));
    }
    return loc_affine_from_cols(cols);
}

constexpr uint64_t loc_affine_conj(uint64_t m_11d) noexcept {
    uint8_t cols[8]{};
    for (int k = 0; k < 8; ++k) {
        const uint8_t e = static_cast<uint8_t>(1u << k);
        cols[k] = kLocIsoByte.b[gf8_affine_eval_scalar(kLocIsoByte.b[e], m_11d)];
    }
    return loc_affine_from_cols(cols);
}

constexpr uint8_t kLocAlpha2 = gf8_mul(kTowerAlpha, kTowerAlpha);
constexpr uint64_t kLocAffAlpha = gf8_affine_matrix(kTowerAlpha);
constexpr uint64_t kLocAffAlphaSq = loc_affine_mul_sq(kTowerAlpha);
constexpr uint64_t kLocAffAlpha2Sq = loc_affine_mul_sq(kLocAlpha2);
constexpr uint64_t kLocAffAlpha2pASq = loc_affine_mul_sq(static_cast<uint8_t>(kLocAlpha2 ^ kTowerAlpha));
constexpr uint64_t kLocAffAlphaConj = loc_affine_conj(kLocAffAlpha);
constexpr uint64_t kLocAffAlpha2Conj = loc_affine_conj(gf8_affine_matrix(kLocAlpha2));
constexpr uint64_t kLocAffAlphaSqConj = loc_affine_conj(kLocAffAlphaSq);
constexpr uint64_t kLocAffAlpha2SqConj = loc_affine_conj(kLocAffAlpha2Sq);
constexpr uint64_t kLocAffAlpha2pASqConj = loc_affine_conj(kLocAffAlpha2pASq);
constexpr uint64_t kLocAffIdentity = 0x0102040810204080ull;

static_assert(kLocAffIdentity == kGf8AffineIdentity, "identity affine matrix mismatch");
static_assert(gf8_affine_eval_scalar(0x57u, kLocAffAlphaSq) ==
                  gf8_mul(kTowerAlpha, gf8_mul(0x57u, 0x57u)),
              "alpha*x^2 affine matrix mismatch");
static_assert(kLocIsoByte.b[gf8_affine_eval_scalar(kLocIsoByte.b[0x57u], kLocAffAlphaSqConj)] ==
                  gf8_mul(kTowerAlpha, gf8_mul(0x57u, 0x57u)),
              "conjugated alpha*x^2 affine matrix mismatch");

CHEETAH_FORCE_INLINE __m256i ymm_bcast64(uint64_t m) noexcept {
    return _mm256_set1_epi64x(static_cast<long long>(m));
}

CHEETAH_FORCE_INLINE __m256i ymm_lane_pattern(char b0, char b1, char b2, char b3, char b4, char b5,
                                              char b6, char b7, char b8, char b9, char b10, char b11,
                                              char b12, char b13, char b14, char b15) noexcept {
    return _mm256_setr_epi8(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15,
                            b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15);
}

CHEETAH_FORCE_INLINE __m256i ymm_deint16_mask() noexcept {
    return ymm_lane_pattern(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}
CHEETAH_FORCE_INLINE __m256i ymm_int16_mask() noexcept {
    return ymm_lane_pattern(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
}
CHEETAH_FORCE_INLINE __m256i ymm_tr4x4_mask() noexcept {
    return ymm_lane_pattern(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
}
CHEETAH_FORCE_INLINE __m256i ymm_swap8_mask() noexcept {
    return ymm_lane_pattern(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
}

CHEETAH_FORCE_INLINE void gf16_inv_planes_ymm(__m256i a0,
                                              __m256i a1,
                                              __m256i m_alpha_sq,
                                              __m256i m_id,
                                              __m256i& r0,
                                              __m256i& r1) noexcept {
    const __m256i d = _mm256_xor_si256(a0, a1);
    const __m256i nrm = _mm256_xor_si256(_mm256_gf2p8mul_epi8(a0, d),
                                         _mm256_gf2p8affine_epi64_epi8(a1, m_alpha_sq, 0));
    const __m256i inv = _mm256_gf2p8affineinv_epi64_epi8(nrm, m_id, 0);
    r0 = _mm256_gf2p8mul_epi8(d, inv);
    r1 = _mm256_gf2p8mul_epi8(a1, inv);
}

CHEETAH_FORCE_INLINE void gf16_inv_regs_ymm(__m256i x, __m256i y, __m256i& xo, __m256i& yo) noexcept {
    const __m256i deint = ymm_deint16_mask();
    const __m256i inter = ymm_int16_mask();
    const __m256i v_iso = ymm_bcast64(kPascalIso11B11D);
    const __m256i xs = _mm256_shuffle_epi8(_mm256_gf2p8affine_epi64_epi8(x, v_iso, 0), deint);
    const __m256i ys = _mm256_shuffle_epi8(_mm256_gf2p8affine_epi64_epi8(y, v_iso, 0), deint);
    __m256i r0, r1;
    gf16_inv_planes_ymm(_mm256_unpacklo_epi64(xs, ys), _mm256_unpackhi_epi64(xs, ys),
                        ymm_bcast64(kLocAffAlphaSqConj), ymm_bcast64(kLocAffIdentity), r0, r1);
    r0 = _mm256_gf2p8affine_epi64_epi8(r0, v_iso, 0);
    r1 = _mm256_gf2p8affine_epi64_epi8(r1, v_iso, 0);
    xo = _mm256_shuffle_epi8(_mm256_unpacklo_epi64(r0, r1), inter);
    yo = _mm256_shuffle_epi8(_mm256_unpackhi_epi64(r0, r1), inter);
}

void gfni_batch_inv_gf16(const uint16_t* in, uint16_t* out, size_t n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) {
        return;
    }
    size_t i = 0u;
    for (; n - i >= 32u; i += 32u) {
        __m256i xo, yo;
        gf16_inv_regs_ymm(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i)),
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 16u)), xo, yo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), xo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16u), yo);
    }
    const size_t rem = n - i;
    if (rem > 0u) {
        // Aligned staging avoids 2-byte-aligned reinterpret_cast<const int*> into vpmaskmovd
        // (UBSan/strict-aliasing hygiene + zero microcoded maskmov stalls) and handles odd tails.
        alignas(32) uint16_t tmp[32]{};
        std::memcpy(tmp, in + i, rem * sizeof(uint16_t));
        __m256i xo, yo;
        gf16_inv_regs_ymm(_mm256_load_si256(reinterpret_cast<const __m256i*>(tmp)),
                          _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp + 16u)), xo, yo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), xo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp + 16u), yo);
        std::memcpy(out + i, tmp, rem * sizeof(uint16_t));
    }
}

CHEETAH_FORCE_INLINE void transpose4x4_epi32_ymm(__m256i& a, __m256i& b, __m256i& c, __m256i& d) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi32(a, b);
    const __m256i t1 = _mm256_unpackhi_epi32(a, b);
    const __m256i t2 = _mm256_unpacklo_epi32(c, d);
    const __m256i t3 = _mm256_unpackhi_epi32(c, d);
    a = _mm256_unpacklo_epi64(t0, t2);
    b = _mm256_unpackhi_epi64(t0, t2);
    c = _mm256_unpacklo_epi64(t1, t3);
    d = _mm256_unpackhi_epi64(t1, t3);
}

CHEETAH_FORCE_INLINE void gf32_inv_regs_ymm(__m256i (&x)[4]) noexcept {
    const __m256i tr = ymm_tr4x4_mask();
    const __m256i v_iso = ymm_bcast64(kPascalIso11B11D);
    __m256i b0 = _mm256_shuffle_epi8(_mm256_gf2p8affine_epi64_epi8(x[0], v_iso, 0), tr);
    __m256i b1 = _mm256_shuffle_epi8(_mm256_gf2p8affine_epi64_epi8(x[1], v_iso, 0), tr);
    __m256i b2 = _mm256_shuffle_epi8(_mm256_gf2p8affine_epi64_epi8(x[2], v_iso, 0), tr);
    __m256i b3 = _mm256_shuffle_epi8(_mm256_gf2p8affine_epi64_epi8(x[3], v_iso, 0), tr);
    transpose4x4_epi32_ymm(b0, b1, b2, b3);
    const __m256i m_alpha = ymm_bcast64(kLocAffAlphaConj);
    const __m256i m_alpha_sq = ymm_bcast64(kLocAffAlphaSqConj);
    const __m256i d0 = _mm256_xor_si256(b0, b2);
    const __m256i d1 = _mm256_xor_si256(b1, b3);
    const __m256i dd = _mm256_xor_si256(d0, d1);
    const __m256i p0 = _mm256_gf2p8mul_epi8(b0, d0);
    const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_gf2p8affine_epi64_epi8(b1, m_alpha, 0), d1);
    const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(b0, b1), dd);
    const __m256i n0 = _mm256_xor_si256(
        _mm256_xor_si256(p0, p1), _mm256_gf2p8affine_epi64_epi8(b3, ymm_bcast64(kLocAffAlpha2SqConj), 0));
    const __m256i n1 = _mm256_xor_si256(
        _mm256_xor_si256(p0, p2),
        _mm256_xor_si256(_mm256_gf2p8affine_epi64_epi8(b2, m_alpha_sq, 0),
                         _mm256_gf2p8affine_epi64_epi8(b3, ymm_bcast64(kLocAffAlpha2pASqConj), 0)));
    __m256i i0, i1;
    gf16_inv_planes_ymm(n0, n1, m_alpha_sq, ymm_bcast64(kLocAffIdentity), i0, i1);
    const __m256i ai1 = _mm256_gf2p8affine_epi64_epi8(i1, m_alpha, 0);
    const __m256i si = _mm256_xor_si256(i0, i1);
    const __m256i q00 = _mm256_gf2p8mul_epi8(d0, i0);
    const __m256i q10 = _mm256_gf2p8mul_epi8(b2, i0);
    __m256i r0 = _mm256_xor_si256(q00, _mm256_gf2p8mul_epi8(d1, ai1));
    __m256i r1 = _mm256_xor_si256(q00, _mm256_gf2p8mul_epi8(dd, si));
    __m256i r2 = _mm256_xor_si256(q10, _mm256_gf2p8mul_epi8(b3, ai1));
    __m256i r3 = _mm256_xor_si256(q10, _mm256_gf2p8mul_epi8(_mm256_xor_si256(b2, b3), si));
    transpose4x4_epi32_ymm(r0, r1, r2, r3);
    x[0] = _mm256_gf2p8affine_epi64_epi8(_mm256_shuffle_epi8(r0, tr), v_iso, 0);
    x[1] = _mm256_gf2p8affine_epi64_epi8(_mm256_shuffle_epi8(r1, tr), v_iso, 0);
    x[2] = _mm256_gf2p8affine_epi64_epi8(_mm256_shuffle_epi8(r2, tr), v_iso, 0);
    x[3] = _mm256_gf2p8affine_epi64_epi8(_mm256_shuffle_epi8(r3, tr), v_iso, 0);
}

void gfni_batch_inv_gf32(const uint32_t* in, uint32_t* out, size_t n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) {
        return;
    }
    size_t i = 0u;
    for (; n - i >= 32u; i += 32u) {
        __m256i x[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            x[q] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i + 8u * q));
        }
        gf32_inv_regs_ymm(x);
        for (uint32_t q = 0u; q < 4u; ++q) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 8u * q), x[q]);
        }
    }
    const size_t rem = n - i;
    if (rem > 0u) {
        alignas(32) uint32_t tmp[32]{};
        std::memcpy(tmp, in + i, rem * sizeof(uint32_t));
        __m256i x[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            x[q] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp + 8u * q));
        }
        gf32_inv_regs_ymm(x);
        for (uint32_t q = 0u; q < 4u; ++q) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp + 8u * q), x[q]);
        }
        std::memcpy(out + i, tmp, rem * sizeof(uint32_t));
    }
}

// ---------------------------------------------------------------------------
// 1D interleaved GF(2^16) LCH-FFT, 16 elements per YMM (y * w = mul(y,P) ^ mul(swap8(y),Q)).
// ---------------------------------------------------------------------------

constexpr uint16_t loc_tw16i_p(uint16_t w) noexcept {
    return static_cast<uint16_t>((w & 0xFFu) | (((w & 0xFFu) ^ (w >> 8u)) << 8u));
}

constexpr uint16_t loc_tw16i_q(uint16_t w) noexcept {
    return static_cast<uint16_t>(gf8_mul(kTowerAlpha, static_cast<uint8_t>(w >> 8u)) | ((w >> 8u) << 8u));
}

struct Lch1dYmmPatterns {
    alignas(32) uint16_t ym[4][16]{};
    alignas(32) uint16_t pd[4][16]{};
    alignas(32) uint16_t qd[4][16]{};
    uint16_t diff4[4][16]{};
    uint8_t alpha_mul[256]{};
};

constexpr Lch1dYmmPatterns make_lch1d_ymm_patterns() noexcept {
    Lch1dYmmPatterns t{};
    for (uint32_t st = 0u; st < 4u; ++st) {
        for (uint32_t e = 0u; e < 16u; ++e) {
            t.ym[st][e] = static_cast<uint16_t>(((e >> st) & 1u) != 0u ? 0xFFFFu : 0u);
            const uint32_t blk = e >> (st + 1u);
            uint32_t dlt = 0u;
            for (uint32_t b = 0u; (blk >> b) != 0u; ++b) {
                if (((blk >> b) & 1u) != 0u) {
                    dlt ^= kLocTowerLchTables.s_basis[st][st + 1u + b];
                }
            }
            t.pd[st][e] = loc_iso16(loc_tw16i_p(static_cast<uint16_t>(dlt)));
            t.qd[st][e] = loc_iso16(loc_tw16i_q(static_cast<uint16_t>(dlt)));
        }
        uint32_t pref = 0u;
        for (uint32_t c = 0u; c < 16u && 4u + c < 16u; ++c) {
            pref ^= kLocTowerLchTables.s_basis[st][4u + c];
            t.diff4[st][c] = static_cast<uint16_t>(pref);
        }
    }
    for (uint32_t x = 0u; x < 256u; ++x) {
        t.alpha_mul[x] = gf8_mul(kTowerAlpha, static_cast<uint8_t>(x));
    }
    return t;
}

constexpr Lch1dYmmPatterns kLch1dYmm = make_lch1d_ymm_patterns();

CHEETAH_FORCE_INLINE uint16_t tw16i_p_rt(uint16_t w) noexcept {
    const uint32_t w0 = w & 0xFFu;
    const uint32_t w1 = w >> 8u;
    return loc_iso16(static_cast<uint16_t>(w0 | ((w0 ^ w1) << 8u)));
}

CHEETAH_FORCE_INLINE uint16_t tw16i_q_rt(uint16_t w) noexcept {
    const uint32_t w1 = w >> 8u;
    return loc_iso16(static_cast<uint16_t>(static_cast<uint32_t>(kLch1dYmm.alpha_mul[w1]) | (w1 << 8u)));
}

CHEETAH_FORCE_INLINE __m256i gf16i_mul_ymm(__m256i y, __m256i p, __m256i q, __m256i swap8) noexcept {
    return _mm256_xor_si256(_mm256_gf2p8mul_epi8(y, p),
                            _mm256_gf2p8mul_epi8(_mm256_shuffle_epi8(y, swap8), q));
}

CHEETAH_FORCE_INLINE __m256i gf16i_mul_ymm_iso(__m256i y, __m256i p, __m256i q, __m256i swap8,
                                               __m256i v_iso) noexcept {
    const __m256i yi = _mm256_gf2p8affine_epi64_epi8(y, v_iso, 0);
    return _mm256_gf2p8affine_epi64_epi8(gf16i_mul_ymm(yi, p, q, swap8), v_iso, 0);
}

template <uint32_t St>
CHEETAH_FORCE_INLINE __m256i lch1d_partner_ymm(__m256i v) noexcept {
    if constexpr (St == 0u) {
        return _mm256_shuffle_epi8(v, ymm_lane_pattern(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13));
    } else if constexpr (St == 1u) {
        return _mm256_shuffle_epi32(v, 0xB1);
    } else if constexpr (St == 2u) {
        return _mm256_shuffle_epi32(v, 0x4E);
    } else {
        return _mm256_permute4x64_epi64(v, 0x4E);
    }
}

template <uint32_t St>
CHEETAH_FORCE_INLINE void lch1d_small_pq_ymm(uint16_t wbase, __m256i& p, __m256i& q) noexcept {
    p = _mm256_xor_si256(_mm256_set1_epi16(static_cast<short>(tw16i_p_rt(wbase))),
                         _mm256_load_si256(reinterpret_cast<const __m256i*>(kLch1dYmm.pd[St])));
    q = _mm256_xor_si256(_mm256_set1_epi16(static_cast<short>(tw16i_q_rt(wbase))),
                         _mm256_load_si256(reinterpret_cast<const __m256i*>(kLch1dYmm.qd[St])));
}

// Forward: out = v ^ w*(ym ? v : partner) ^ (partner & ym).
template <uint32_t St>
CHEETAH_FORCE_INLINE __m256i lch1d_small_fwd_ymm(__m256i v, uint16_t wbase, __m256i swap8) noexcept {
    const __m256i ym = _mm256_load_si256(reinterpret_cast<const __m256i*>(kLch1dYmm.ym[St]));
    __m256i p, q;
    lch1d_small_pq_ymm<St>(wbase, p, q);
    const __m256i partner = lch1d_partner_ymm<St>(v);
    const __m256i ydup = _mm256_blendv_epi8(partner, v, ym);
    const __m256i x = _mm256_xor_si256(v, gf16i_mul_ymm(ydup, p, q, swap8));
    return _mm256_xor_si256(x, _mm256_and_si256(partner, ym));
}

// Inverse: out = v ^ (ym ? partner : w*(v ^ partner)).
template <uint32_t St>
CHEETAH_FORCE_INLINE __m256i lch1d_small_inv_ymm(__m256i v, uint16_t wbase, __m256i swap8) noexcept {
    const __m256i ym = _mm256_load_si256(reinterpret_cast<const __m256i*>(kLch1dYmm.ym[St]));
    __m256i p, q;
    lch1d_small_pq_ymm<St>(wbase, p, q);
    const __m256i partner = lch1d_partner_ymm<St>(v);
    const __m256i t = gf16i_mul_ymm(_mm256_xor_si256(v, partner), p, q, swap8);
    return _mm256_xor_si256(v, _mm256_blendv_epi8(t, partner, ym));
}

CHEETAH_NOINLINE void lch1d_large_stage_ymm(uint16_t* data, uint32_t n, uint32_t st, uint16_t shift,
                                            bool inverse) noexcept {
    const __m256i swap8 = ymm_swap8_mask();
    const __m256i v_iso = ymm_bcast64(kPascalIso11B11D);
    const uint32_t half = uint32_t{1u} << st;
    const uint32_t step = half << 1u;
    uint16_t tw = loc_eval_s_gf16(st, shift);
    for (uint32_t g = 0u, base = 0u; base < n; ++g, base += step) {
        if (g > 0u) {
            tw = static_cast<uint16_t>(tw ^ static_cast<uint16_t>(kLocTowerLchTables.tw_diff[st][loc_ctz(g)]));
        }
        const __m256i p = _mm256_set1_epi16(static_cast<short>(tw16i_p_rt(tw)));
        const __m256i q = _mm256_set1_epi16(static_cast<short>(tw16i_q_rt(tw)));
        uint16_t* xp = data + base;
        uint16_t* yp = xp + half;
        if (!inverse) {
            for (uint32_t j = 0u; j < half; j += 16u) {
                const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yp + j));
                const __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + j)),
                                                   gf16i_mul_ymm_iso(y, p, q, swap8, v_iso));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xp + j), x);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(yp + j), _mm256_xor_si256(x, y));
            }
        } else {
            for (uint32_t j = 0u; j < half; j += 16u) {
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + j));
                const __m256i y =
                    _mm256_xor_si256(x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yp + j)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(yp + j), y);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(xp + j),
                                    _mm256_xor_si256(x, gf16i_mul_ymm_iso(y, p, q, swap8, v_iso)));
            }
        }
    }
}

CHEETAH_NOINLINE void lch1d_small_stages_ymm(uint16_t* data, uint32_t n, uint16_t shift,
                                             bool inverse) noexcept {
    const __m256i swap8 = ymm_swap8_mask();
    const __m256i v_iso = ymm_bcast64(kPascalIso11B11D);
    uint16_t wb[4];
    for (uint32_t st = 0u; st < 4u; ++st) {
        wb[st] = loc_eval_s_gf16(st, shift);
    }
    const uint32_t nreg = n >> 4u;
    for (uint32_t k = 0u; k < nreg; ++k) {
        if (k > 0u) {
            const uint32_t c = loc_ctz(k);
            for (uint32_t st = 0u; st < 4u; ++st) {
                wb[st] = static_cast<uint16_t>(wb[st] ^ kLch1dYmm.diff4[st][c]);
            }
        }
        uint16_t* p = data + (static_cast<size_t>(k) << 4u);
        __m256i v = _mm256_gf2p8affine_epi64_epi8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), v_iso, 0);
        if (!inverse) {
            v = lch1d_small_fwd_ymm<3u>(v, wb[3], swap8);
            v = lch1d_small_fwd_ymm<2u>(v, wb[2], swap8);
            v = lch1d_small_fwd_ymm<1u>(v, wb[1], swap8);
            v = lch1d_small_fwd_ymm<0u>(v, wb[0], swap8);
        } else {
            v = lch1d_small_inv_ymm<0u>(v, wb[0], swap8);
            v = lch1d_small_inv_ymm<1u>(v, wb[1], swap8);
            v = lch1d_small_inv_ymm<2u>(v, wb[2], swap8);
            v = lch1d_small_inv_ymm<3u>(v, wb[3], swap8);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p),
                            _mm256_gf2p8affine_epi64_epi8(v, v_iso, 0));
    }
}

void gfni_lch_fft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept {
    if (data == nullptr || log_n == 0u || log_n > 16u) {
        return;
    }
    if (log_n < 4u) {
        detail::scalar_lch_fft_1d_gf16(data, log_n, shift);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    for (uint32_t st = log_n - 1u; st >= 4u; --st) {
        lch1d_large_stage_ymm(data, n, st, shift, false);
    }
    lch1d_small_stages_ymm(data, n, shift, false);
}

void gfni_lch_ifft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept {
    if (data == nullptr || log_n == 0u || log_n > 16u) {
        return;
    }
    if (log_n < 4u) {
        detail::scalar_lch_ifft_1d_gf16(data, log_n, shift);
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    lch1d_small_stages_ymm(data, n, shift, true);
    for (uint32_t st = 4u; st < log_n; ++st) {
        lch1d_large_stage_ymm(data, n, st, shift, true);
    }
}

// ============================================================================
// 10. Zero-Scratch Strided Single-Point & <= 16-Row Subcoset Evaluators
//     (Track W-1: Cand 1b + Cand 1d + Cand P5, AVX2+GFNI, 0 EVEX, 0 Spills)
// ============================================================================

constexpr size_t kGfniEvalStripBytes = 64u;

CHEETAH_FORCE_INLINE bool gfni_slab2_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}
CHEETAH_FORCE_INLINE bool gfni_slab2_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr;
}
CHEETAH_FORCE_INLINE bool gfni_slab4_valid(const PlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}
CHEETAH_FORCE_INLINE bool gfni_slab4_valid(const ConstPlaneSlab& s) noexcept {
    return s.p[0] != nullptr && s.p[1] != nullptr && s.p[2] != nullptr && s.p[3] != nullptr;
}

// Inline vector strip copy (<= 64B straight-line cascade, zero memcpy@PLT calls).
GFNI_HOT_INLINE void gfni_copy_strip64(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    if (dst == src || len == 0u) return;
    if (len == 64u) {
        const __m256i v0 = vload(src);
        const __m256i v1 = vload(src + 32u);
        vstore(dst, v0);
        vstore(dst + 32u, v1);
        return;
    }
    size_t i = 0u;
    if (len >= 32u) {
        vstore(dst, vload(src));
        i = 32u;
    }
    if (len - i >= 16u) {
        vstore128(dst + i, vload128(src + i));
        i += 16u;
    }
    if (len - i >= 8u) {
        uint64_t t;
        std::memcpy(&t, src + i, 8u);
        std::memcpy(dst + i, &t, 8u);
        i += 8u;
    }
    if (len - i >= 4u) {
        uint32_t t;
        std::memcpy(&t, src + i, 4u);
        std::memcpy(dst + i, &t, 4u);
        i += 4u;
    }
    if (len - i >= 2u) {
        uint16_t t;
        std::memcpy(&t, src + i, 2u);
        std::memcpy(dst + i, &t, 2u);
        i += 2u;
    }
    if (i < len) {
        dst[i] = src[i];
    }
}

GFNI_HOT_INLINE void gfni_copy_bytes(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    if (dst == src || len == 0u) return;
    if (len <= kGfniEvalStripBytes) {
        gfni_copy_strip64(dst, src, len);
        return;
    }
    size_t i = 0u;
    for (; len - i >= 64u; i += 64u) {
        const __m256i v0 = vload(src + i);
        const __m256i v1 = vload(src + i + 32u);
        vstore(dst + i, v0);
        vstore(dst + i + 32u, v1);
    }
    if (i < len) {
        gfni_copy_strip64(dst + i, src + i, len - i);
    }
}

GFNI_HOT_INLINE void gfni_gf16_mul_ymm(__m256i a0,
                              __m256i a1,
                              const LocTw16& tw,
                              __m256i& o0,
                              __m256i& o1) noexcept {
    if (tw.kind == Twiddle16Kind::Zero) {
        o0 = _mm256_setzero_si256();
        o1 = _mm256_setzero_si256();
    } else if (tw.kind == Twiddle16Kind::One) {
        o0 = a0;
        o1 = a1;
    } else if (tw.kind == Twiddle16Kind::Subfield) {
        const __m256i vk = vbcast8(tw.k0);
        o0 = vgfmul(a0, vk);
        o1 = vgfmul(a1, vk);
    } else {
        const __m256i p0 = vgfmul(a0, vbcast8(tw.k0));
        o0 = vxor(p0, vgfmul(a1, vbcast8(tw.k1)));
        o1 = vxor(p0, vgfmul(vxor(a0, a1), vbcast8(tw.k2)));
    }
}

GFNI_HOT_INLINE void gfni_gf16_mul_xmm(__m128i a0,
                              __m128i a1,
                              const LocTw16& tw,
                              __m128i& o0,
                              __m128i& o1) noexcept {
    if (tw.kind == Twiddle16Kind::Zero) {
        o0 = _mm_setzero_si128();
        o1 = _mm_setzero_si128();
    } else if (tw.kind == Twiddle16Kind::One) {
        o0 = a0;
        o1 = a1;
    } else if (tw.kind == Twiddle16Kind::Subfield) {
        const __m128i vk = vbcast8_128(tw.k0);
        o0 = vgfmul128(a0, vk);
        o1 = vgfmul128(a1, vk);
    } else {
        const __m128i p0 = vgfmul128(a0, vbcast8_128(tw.k0));
        o0 = vxor128(p0, vgfmul128(a1, vbcast8_128(tw.k1)));
        o1 = vxor128(p0, vgfmul128(vxor128(a0, a1), vbcast8_128(tw.k2)));
    }
}

// Straight-line P0-free GF(2^32) LocLinTw32 MAC (exact for ALL 2^32 c; <= 11/16 YMMs, 0 spills!).
GFNI_HOT_INLINE void gfni_gf32_mac_ymm(__m256i& a0,
                              __m256i& a1,
                              __m256i& a2,
                              __m256i& a3,
                              __m256i s0,
                              __m256i s1,
                              __m256i s2,
                              __m256i s3,
                              uint32_t /*c*/,
                              const LocLinTw32& ltw) noexcept {
    const uint8_t* kp = ltw.k;
    CHEETAH_ASM_KEEP("+r"(kp));
    {
        __m256i p0_0, p0_1;
        gf16_mul_mem(s0, s1, kp + 0, p0_0, p0_1);
        a0 = vxor(a0, p0_0);
        a2 = vxor(a2, p0_0);
        a1 = vxor(a1, p0_1);
        a3 = vxor(a3, p0_1);
        CHEETAH_ASM_KEEP("+x"(a0));
        CHEETAH_ASM_KEEP("+x"(a1));
        CHEETAH_ASM_KEEP("+x"(a2));
        CHEETAH_ASM_KEEP("+x"(a3));
    }
    CHEETAH_ASM_KEEP("+r"(kp));
    {
        __m256i p1_0, p1_1;
        gf16_mul_mem(s2, s3, kp + 3, p1_0, p1_1);
        a0 = vxor(a0, p1_0);
        a1 = vxor(a1, p1_1);
        CHEETAH_ASM_KEEP("+x"(a0));
        CHEETAH_ASM_KEEP("+x"(a1));
    }
    CHEETAH_ASM_KEEP("+r"(kp));
    {
        s0 = vxor(s0, s2);
        s1 = vxor(s1, s3);
        __m256i p2_0, p2_1;
        gf16_mul_mem(s0, s1, kp + 6, p2_0, p2_1);
        a2 = vxor(a2, p2_0);
        a3 = vxor(a3, p2_1);
    }
}

GFNI_HOT_INLINE void gfni_gf32_mac_xmm(__m128i& a0,
                              __m128i& a1,
                              __m128i& a2,
                              __m128i& a3,
                              __m128i s0,
                              __m128i s1,
                              __m128i s2,
                              __m128i s3,
                              uint32_t /*c*/,
                              const LocLinTw32& ltw) noexcept {
    const uint8_t* kp = ltw.k;
    CHEETAH_ASM_KEEP("+r"(kp));
    {
        __m128i p0_0, p0_1;
        gf16_mul_mem128(s0, s1, kp + 0, p0_0, p0_1);
        a0 = vxor128(a0, p0_0);
        a2 = vxor128(a2, p0_0);
        a1 = vxor128(a1, p0_1);
        a3 = vxor128(a3, p0_1);
    }
    CHEETAH_ASM_KEEP("+r"(kp));
    {
        __m128i p1_0, p1_1;
        gf16_mul_mem128(s2, s3, kp + 3, p1_0, p1_1);
        a0 = vxor128(a0, p1_0);
        a1 = vxor128(a1, p1_1);
    }
    CHEETAH_ASM_KEEP("+r"(kp));
    {
        s0 = vxor128(s0, s2);
        s1 = vxor128(s1, s3);
        __m128i p2_0, p2_1;
        gf16_mul_mem128(s0, s1, kp + 6, p2_0, p2_1);
        a2 = vxor128(a2, p2_0);
        a3 = vxor128(a3, p2_1);
    }
}

// Single-pass fused GF(2^8) combine: out = left ^ w * right (zero memcpy@PLT!).
GFNI_HOT_INLINE void gfni_combine_lr_gf8(uint8_t* out,
                                const uint8_t* left,
                                const uint8_t* right,
                                uint8_t w,
                                size_t len) noexcept {
    if (w == 0u) {
        gfni_copy_bytes(out, left, len);
        return;
    }
    size_t i = 0u;
    if (w == 1u) {
        for (; len - i >= 32u; i += 32u) {
            vstore(out + i, vxor(vload(left + i), vload(right + i)));
        }
        if (len - i >= 16u) {
            vstore128(out + i, vxor128(vload128(left + i), vload128(right + i)));
            i += 16u;
        }
        if (len - i >= 8u) {
            uint64_t a, b;
            std::memcpy(&a, left + i, 8u);
            std::memcpy(&b, right + i, 8u);
            a ^= b;
            std::memcpy(out + i, &a, 8u);
            i += 8u;
        }
        if (len - i >= 4u) {
            uint32_t a, b;
            std::memcpy(&a, left + i, 4u);
            std::memcpy(&b, right + i, 4u);
            a ^= b;
            std::memcpy(out + i, &a, 4u);
            i += 4u;
        }
        if (len - i >= 2u) {
            uint16_t a, b;
            std::memcpy(&a, left + i, 2u);
            std::memcpy(&b, right + i, 2u);
            a ^= b;
            std::memcpy(out + i, &a, 2u);
            i += 2u;
        }
        if (i < len) {
            out[i] = static_cast<uint8_t>(left[i] ^ right[i]);
        }
        return;
    }
    const __m256i vw = vbcast8(w);
    for (; len - i >= 32u; i += 32u) {
        vstore(out + i, vxor(vload(left + i), vgfmul(vload(right + i), vw)));
    }
    if (len - i >= 16u) {
        vstore128(out + i, vxor128(vload128(left + i),
                                   vgfmul128(vload128(right + i), _mm256_castsi256_si128(vw))));
        i += 16u;
    }
    for (; i < len; ++i) {
        out[i] = static_cast<uint8_t>(left[i] ^ loc_gf8_mul(right[i], w));
    }
}

// Single-pass fused GF(2^16) combine: out = left ^ w * right (zero memcpy@PLT, <= 7/16 YMMs!).
CHEETAH_NOINLINE void gfni_combine_lr_gf16(uint8_t* out0,
                                 uint8_t* out1,
                                 const uint8_t* l0,
                                 const uint8_t* l1,
                                 const uint8_t* r0,
                                 const uint8_t* r1,
                                 uint16_t w,
                                 size_t len) noexcept {
    if (w == 0u) {
        gfni_copy_bytes(out0, l0, len);
        gfni_copy_bytes(out1, l1, len);
        return;
    }
    const LocTw16 tw = loc_make_tw16(w);
    size_t i = 0u;
    for (; len - i >= 32u; i += 32u) {
        __m256i m0, m1;
        gfni_gf16_mul_ymm(vload(r0 + i), vload(r1 + i), tw, m0, m1);
        vstore(out0 + i, vxor(vload(l0 + i), m0));
        vstore(out1 + i, vxor(vload(l1 + i), m1));
    }
    if (len - i >= 16u) {
        __m128i m0, m1;
        gfni_gf16_mul_xmm(vload128(r0 + i), vload128(r1 + i), tw, m0, m1);
        vstore128(out0 + i, vxor128(vload128(l0 + i), m0));
        vstore128(out1 + i, vxor128(vload128(l1 + i), m1));
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint16_t res = static_cast<uint16_t>(
            loc_gf16_pack(l0[i], l1[i]) ^ loc_gf16_mul_tw(loc_gf16_pack(r0[i], r1[i]), tw));
        out0[i] = loc_gf16_lo(res);
        out1[i] = loc_gf16_hi(res);
    }
}

// Single-pass fused GF(2^32) combine: out = left ^ w * right (zero memcpy@PLT, <= 11/16 YMMs!).
CHEETAH_NOINLINE void gfni_combine_lr_gf32(uint8_t* const out[4],
                                           const uint8_t* const left[4],
                                           const uint8_t* const right[4],
                                           uint32_t w,
                                           size_t len) noexcept {
    if (w == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) gfni_copy_bytes(out[q], left[q], len);
        return;
    }
    size_t i = 0u;
    if (w == 1u) {
        for (; len - i >= 32u; i += 32u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                vstore(out[q] + i, vxor(vload(left[q] + i), vload(right[q] + i)));
            }
        }
        if (len - i >= 16u) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                vstore128(out[q] + i, vxor128(vload128(left[q] + i), vload128(right[q] + i)));
            }
            i += 16u;
        }
        for (; i < len; ++i) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                out[q][i] = static_cast<uint8_t>(left[q][i] ^ right[q][i]);
            }
        }
        return;
    }
    const LocLinTw32 ltw = loc_make_lin_tw32(w);
    for (; len - i >= 32u; i += 32u) {
        __m256i a0 = vload(left[0] + i);
        __m256i a1 = vload(left[1] + i);
        __m256i a2 = vload(left[2] + i);
        __m256i a3 = vload(left[3] + i);
        gfni_gf32_mac_ymm(a0, a1, a2, a3,
                          vload(right[0] + i), vload(right[1] + i),
                          vload(right[2] + i), vload(right[3] + i),
                          w, ltw);
        vstore(out[0] + i, a0);
        vstore(out[1] + i, a1);
        vstore(out[2] + i, a2);
        vstore(out[3] + i, a3);
    }
    if (len - i >= 16u) {
        __m128i a0 = vload128(left[0] + i);
        __m128i a1 = vload128(left[1] + i);
        __m128i a2 = vload128(left[2] + i);
        __m128i a3 = vload128(left[3] + i);
        gfni_gf32_mac_xmm(a0, a1, a2, a3,
                          vload128(right[0] + i), vload128(right[1] + i),
                          vload128(right[2] + i), vload128(right[3] + i),
                          w, ltw);
        vstore128(out[0] + i, a0);
        vstore128(out[1] + i, a1);
        vstore128(out[2] + i, a2);
        vstore128(out[3] + i, a3);
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint32_t lv = loc_gf32_pack4(left[0][i], left[1][i], left[2][i], left[3][i]);
        const uint32_t rv = loc_gf32_pack4(right[0][i], right[1][i], right[2][i], right[3][i]);
        const uint32_t res = lv ^ loc_gf32_mul(rv, w);
        out[0][i] = loc_gf32_byte(res, 0u);
        out[1][i] = loc_gf32_byte(res, 1u);
        out[2][i] = loc_gf32_byte(res, 2u);
        out[3][i] = loc_gf32_byte(res, 3u);
    }
}

// Fused Radix-4 leaf in GF(2^8): out = (r0 ^ w0*r1) ^ w1*(r2 ^ w0*r3) == w1*(r2 ^ w0*r3) ^ r0 ^ w0*r1.
GFNI_HOT_INLINE void gfni_r4_leaf_gf8(uint8_t* out,
                             const uint8_t* r0,
                             const uint8_t* r1,
                             const uint8_t* r2,
                             const uint8_t* r3,
                             uint8_t w0,
                             uint8_t w1,
                             size_t len) noexcept {
    const __m256i vw0 = vbcast8(w0);
    const __m256i vw1 = vbcast8(w1);
    size_t i = 0u;
    for (; len - i >= 32u; i += 32u) {
        __m256i acc = _mm256_setzero_si256();
        if (w1 != 0u) {
            __m256i t1 = vload(r2 + i);
            if (w0 != 0u) {
                t1 = vxor(t1, (w0 == 1u) ? vload(r3 + i) : vgfmul(vload(r3 + i), vw0));
            }
            acc = (w1 == 1u) ? t1 : vgfmul(t1, vw1);
        }
        acc = vxor(acc, vload(r0 + i));
        if (w0 != 0u) {
            acc = vxor(acc, (w0 == 1u) ? vload(r1 + i) : vgfmul(vload(r1 + i), vw0));
        }
        vstore(out + i, acc);
    }
    if (len - i >= 16u) {
        const __m128i vw0_128 = _mm256_castsi256_si128(vw0);
        const __m128i vw1_128 = _mm256_castsi256_si128(vw1);
        __m128i acc = _mm_setzero_si128();
        if (w1 != 0u) {
            __m128i t1 = vload128(r2 + i);
            if (w0 != 0u) {
                t1 = vxor128(t1, (w0 == 1u) ? vload128(r3 + i) : vgfmul128(vload128(r3 + i), vw0_128));
            }
            acc = (w1 == 1u) ? t1 : vgfmul128(t1, vw1_128);
        }
        acc = vxor128(acc, vload128(r0 + i));
        if (w0 != 0u) {
            acc = vxor128(acc, (w0 == 1u) ? vload128(r1 + i) : vgfmul128(vload128(r1 + i), vw0_128));
        }
        vstore128(out + i, acc);
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint8_t t0 = static_cast<uint8_t>(r0[i] ^ loc_gf8_mul(r1[i], w0));
        const uint8_t t1 = static_cast<uint8_t>(r2[i] ^ loc_gf8_mul(r3[i], w0));
        out[i] = static_cast<uint8_t>(t0 ^ loc_gf8_mul(t1, w1));
    }
}

CHEETAH_NOINLINE void gfni_r4_leaf_gf16(uint8_t* out0,
                              uint8_t* out1,
                              const uint8_t* r0_0,
                              const uint8_t* r0_1,
                              const uint8_t* r1_0,
                              const uint8_t* r1_1,
                              const uint8_t* r2_0,
                              const uint8_t* r2_1,
                              const uint8_t* r3_0,
                              const uint8_t* r3_1,
                              const LocTw16& tw0,
                              const LocTw16& tw1,
                              size_t len) noexcept {
    size_t i = 0u;
    for (; len - i >= 32u; i += 32u) {
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        if (tw1.kind != Twiddle16Kind::Zero) {
            __m256i t0 = vload(r2_0 + i);
            __m256i t1 = vload(r2_1 + i);
            if (tw0.kind != Twiddle16Kind::Zero) {
                __m256i m0, m1;
                gfni_gf16_mul_ymm(vload(r3_0 + i), vload(r3_1 + i), tw0, m0, m1);
                t0 = vxor(t0, m0);
                t1 = vxor(t1, m1);
            }
            gfni_gf16_mul_ymm(t0, t1, tw1, acc0, acc1);
        }
        acc0 = vxor(acc0, vload(r0_0 + i));
        acc1 = vxor(acc1, vload(r0_1 + i));
        if (tw0.kind != Twiddle16Kind::Zero) {
            __m256i m0, m1;
            gfni_gf16_mul_ymm(vload(r1_0 + i), vload(r1_1 + i), tw0, m0, m1);
            acc0 = vxor(acc0, m0);
            acc1 = vxor(acc1, m1);
        }
        vstore(out0 + i, acc0);
        vstore(out1 + i, acc1);
    }
    if (len - i >= 16u) {
        __m128i acc0 = _mm_setzero_si128();
        __m128i acc1 = _mm_setzero_si128();
        if (tw1.kind != Twiddle16Kind::Zero) {
            __m128i t0 = vload128(r2_0 + i);
            __m128i t1 = vload128(r2_1 + i);
            if (tw0.kind != Twiddle16Kind::Zero) {
                __m128i m0, m1;
                gfni_gf16_mul_xmm(vload128(r3_0 + i), vload128(r3_1 + i), tw0, m0, m1);
                t0 = vxor128(t0, m0);
                t1 = vxor128(t1, m1);
            }
            gfni_gf16_mul_xmm(t0, t1, tw1, acc0, acc1);
        }
        acc0 = vxor128(acc0, vload128(r0_0 + i));
        acc1 = vxor128(acc1, vload128(r0_1 + i));
        if (tw0.kind != Twiddle16Kind::Zero) {
            __m128i m0, m1;
            gfni_gf16_mul_xmm(vload128(r1_0 + i), vload128(r1_1 + i), tw0, m0, m1);
            acc0 = vxor128(acc0, m0);
            acc1 = vxor128(acc1, m1);
        }
        vstore128(out0 + i, acc0);
        vstore128(out1 + i, acc1);
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint16_t t0 = static_cast<uint16_t>(
            loc_gf16_pack(r0_0[i], r0_1[i]) ^ loc_gf16_mul_tw(loc_gf16_pack(r1_0[i], r1_1[i]), tw0));
        const uint16_t t1 = static_cast<uint16_t>(
            loc_gf16_pack(r2_0[i], r2_1[i]) ^ loc_gf16_mul_tw(loc_gf16_pack(r3_0[i], r3_1[i]), tw0));
        const uint16_t res = static_cast<uint16_t>(t0 ^ loc_gf16_mul_tw(t1, tw1));
        out0[i] = loc_gf16_lo(res);
        out1[i] = loc_gf16_hi(res);
    }
}

// Fused Radix-4 leaf in GF(2^32): P0-free 4-acc-YMM -> <= 11/16 YMMs, 0 spills!
CHEETAH_NOINLINE void gfni_r4_leaf_gf32(uint8_t* const out[4],
                                        const ConstPlaneSlab& src,
                                        size_t o0,
                                        size_t o1,
                                        size_t o2,
                                        size_t o3,
                                        uint32_t w0,
                                        const LocLinTw32& ltw0,
                                        uint32_t w1,
                                        const LocLinTw32& ltw1,
                                        size_t len) noexcept {
    size_t i = 0u;
    for (; len - i >= 32u; i += 32u) {
        __m256i a0, a1, a2, a3;
        if (w1 != 0u) {
            __m256i t0 = vload(src.p[0] + o2 + i);
            __m256i t1 = vload(src.p[1] + o2 + i);
            __m256i t2 = vload(src.p[2] + o2 + i);
            __m256i t3 = vload(src.p[3] + o2 + i);
            if (w0 != 0u) {
                gfni_gf32_mac_ymm(t0, t1, t2, t3, vload(src.p[0] + o3 + i),
                                  vload(src.p[1] + o3 + i), vload(src.p[2] + o3 + i),
                                  vload(src.p[3] + o3 + i), w0, ltw0);
            }
            a0 = _mm256_setzero_si256();
            a1 = _mm256_setzero_si256();
            a2 = _mm256_setzero_si256();
            a3 = _mm256_setzero_si256();
            gfni_gf32_mac_ymm(a0, a1, a2, a3, t0, t1, t2, t3, w1, ltw1);
            a0 = vxor(a0, vload(src.p[0] + o0 + i));
            a1 = vxor(a1, vload(src.p[1] + o0 + i));
            a2 = vxor(a2, vload(src.p[2] + o0 + i));
            a3 = vxor(a3, vload(src.p[3] + o0 + i));
        } else {
            a0 = vload(src.p[0] + o0 + i);
            a1 = vload(src.p[1] + o0 + i);
            a2 = vload(src.p[2] + o0 + i);
            a3 = vload(src.p[3] + o0 + i);
        }
        if (w0 != 0u) {
            gfni_gf32_mac_ymm(a0, a1, a2, a3, vload(src.p[0] + o1 + i),
                              vload(src.p[1] + o1 + i), vload(src.p[2] + o1 + i),
                              vload(src.p[3] + o1 + i), w0, ltw0);
        }
        vstore(out[0] + i, a0);
        vstore(out[1] + i, a1);
        vstore(out[2] + i, a2);
        vstore(out[3] + i, a3);
    }
    if (len - i >= 16u) {
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128();
        __m128i a3 = _mm_setzero_si128();
        if (w1 != 0u) {
            __m128i t0 = vload128(src.p[0] + o2 + i);
            __m128i t1 = vload128(src.p[1] + o2 + i);
            __m128i t2 = vload128(src.p[2] + o2 + i);
            __m128i t3 = vload128(src.p[3] + o2 + i);
            if (w0 != 0u) {
                gfni_gf32_mac_xmm(t0, t1, t2, t3, vload128(src.p[0] + o3 + i),
                                  vload128(src.p[1] + o3 + i), vload128(src.p[2] + o3 + i),
                                  vload128(src.p[3] + o3 + i), w0, ltw0);
            }
            gfni_gf32_mac_xmm(a0, a1, a2, a3, t0, t1, t2, t3, w1, ltw1);
        }
        a0 = vxor128(a0, vload128(src.p[0] + o0 + i));
        a1 = vxor128(a1, vload128(src.p[1] + o0 + i));
        a2 = vxor128(a2, vload128(src.p[2] + o0 + i));
        a3 = vxor128(a3, vload128(src.p[3] + o0 + i));
        if (w0 != 0u) {
            gfni_gf32_mac_xmm(a0, a1, a2, a3, vload128(src.p[0] + o1 + i),
                              vload128(src.p[1] + o1 + i), vload128(src.p[2] + o1 + i),
                              vload128(src.p[3] + o1 + i), w0, ltw0);
        }
        vstore128(out[0] + i, a0);
        vstore128(out[1] + i, a1);
        vstore128(out[2] + i, a2);
        vstore128(out[3] + i, a3);
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint32_t v0 = loc_gf32_pack4(src.p[0][o0 + i], src.p[1][o0 + i],
                                           src.p[2][o0 + i], src.p[3][o0 + i]);
        const uint32_t v1 = loc_gf32_pack4(src.p[0][o1 + i], src.p[1][o1 + i],
                                           src.p[2][o1 + i], src.p[3][o1 + i]);
        const uint32_t v2 = loc_gf32_pack4(src.p[0][o2 + i], src.p[1][o2 + i],
                                           src.p[2][o2 + i], src.p[3][o2 + i]);
        const uint32_t v3 = loc_gf32_pack4(src.p[0][o3 + i], src.p[1][o3 + i],
                                           src.p[2][o3 + i], src.p[3][o3 + i]);
        const uint32_t t0 = v0 ^ loc_gf32_mul(v1, w0);
        const uint32_t t1 = v2 ^ loc_gf32_mul(v3, w0);
        const uint32_t res = t0 ^ loc_gf32_mul(t1, w1);
        out[0][i] = loc_gf32_byte(res, 0u);
        out[1][i] = loc_gf32_byte(res, 1u);
        out[2][i] = loc_gf32_byte(res, 2u);
        out[3][i] = loc_gf32_byte(res, 3u);
    }
}

void gfni_fold_r4_groups_gf8(uint8_t stk[22][kGfniEvalStripBytes],
                             uint8_t* out,
                             const uint8_t* src,
                             size_t src_stride,
                             uint32_t row_start,
                             uint32_t num_groups,
                             uint32_t complete_dim,
                             bool is_complete_pow2,
                             const uint8_t* tw,
                             size_t sb,
                             size_t len) noexcept {
    alignas(32) uint8_t t0[kGfniEvalStripBytes];
    alignas(32) uint8_t t1[kGfniEvalStripBytes];
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t r = row_start + (g << 2u);
        const uint32_t tz = loc_ctz(g + 1u);
        const bool to_out = is_complete_pow2 && (2u + tz == complete_dim);
        uint8_t* const fdst = to_out ? out : stk[tz];
        gfni_r4_leaf_gf8((tz == 0u) ? fdst : t0,
                         src + static_cast<size_t>(r) * src_stride + sb,
                         src + static_cast<size_t>(r + 1u) * src_stride + sb,
                         src + static_cast<size_t>(r + 2u) * src_stride + sb,
                         src + static_cast<size_t>(r + 3u) * src_stride + sb,
                         tw[0], tw[1], len);
        if (tz != 0u) {
            uint8_t* cur = t0;
            uint8_t* nxt = t1;
            for (uint32_t lv = 0u; lv < tz; ++lv) {
                const bool last = (lv + 1u == tz);
                gfni_combine_lr_gf8(last ? fdst : nxt, stk[lv], cur, tw[2u + lv], len);
                uint8_t* sw = cur;
                cur = nxt;
                nxt = sw;
            }
        }
    }
}

void gfni_fold_pow2_strip_gf8(uint8_t stk[22][kGfniEvalStripBytes],
                              uint8_t* out,
                              const uint8_t* src,
                              size_t src_stride,
                              uint32_t row_start,
                              uint32_t dim,
                              const uint8_t* tw,
                              size_t sb,
                              size_t len) noexcept {
    if (dim == 0u) {
        gfni_copy_strip64(out, src + static_cast<size_t>(row_start) * src_stride + sb, len);
        return;
    }
    if (dim == 1u) {
        gfni_combine_lr_gf8(out,
                            src + static_cast<size_t>(row_start) * src_stride + sb,
                            src + static_cast<size_t>(row_start + 1u) * src_stride + sb,
                            tw[0], len);
        return;
    }
    gfni_fold_r4_groups_gf8(stk, out, src, src_stride, row_start,
                            uint32_t{1u} << (dim - 2u), dim, true, tw, sb, len);
}

void gfni_fold_r4_groups_gf16(uint8_t stk[22][2][kGfniEvalStripBytes],
                              uint8_t* out0,
                              uint8_t* out1,
                              ConstPlaneSlab src,
                              uint32_t row_start,
                              uint32_t num_groups,
                              uint32_t complete_dim,
                              bool is_complete_pow2,
                              const uint16_t* tw,
                              size_t sb,
                              size_t len) noexcept {
    alignas(32) uint8_t t0[2][kGfniEvalStripBytes];
    alignas(32) uint8_t t1[2][kGfniEvalStripBytes];
    const LocTw16 tw0 = loc_make_tw16(tw[0]);
    const LocTw16 tw1 = loc_make_tw16(tw[1]);
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t r = row_start + (g << 2u);
        const size_t o0 = static_cast<size_t>(r) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(r + 1u) * src.row_stride + sb;
        const size_t o2 = static_cast<size_t>(r + 2u) * src.row_stride + sb;
        const size_t o3 = static_cast<size_t>(r + 3u) * src.row_stride + sb;
        const uint32_t tz = loc_ctz(g + 1u);
        const bool to_out = is_complete_pow2 && (2u + tz == complete_dim);
        uint8_t* const fdst0 = to_out ? out0 : stk[tz][0];
        uint8_t* const fdst1 = to_out ? out1 : stk[tz][1];
        gfni_r4_leaf_gf16((tz == 0u) ? fdst0 : t0[0], (tz == 0u) ? fdst1 : t0[1],
                          src.p[0] + o0, src.p[1] + o0,
                          src.p[0] + o1, src.p[1] + o1,
                          src.p[0] + o2, src.p[1] + o2,
                          src.p[0] + o3, src.p[1] + o3,
                          tw0, tw1, len);
        if (tz != 0u) {
            uint8_t* c0 = t0[0];
            uint8_t* c1 = t0[1];
            uint8_t* n0 = t1[0];
            uint8_t* n1 = t1[1];
            for (uint32_t lv = 0u; lv < tz; ++lv) {
                const bool last = (lv + 1u == tz);
                gfni_combine_lr_gf16(last ? fdst0 : n0, last ? fdst1 : n1,
                                     stk[lv][0], stk[lv][1],
                                     c0, c1, tw[2u + lv], len);
                uint8_t* s0 = c0;
                c0 = n0;
                n0 = s0;
                uint8_t* s1 = c1;
                c1 = n1;
                n1 = s1;
            }
        }
    }
}

void gfni_fold_pow2_strip_gf16(uint8_t stk[22][2][kGfniEvalStripBytes],
                               uint8_t* out0,
                               uint8_t* out1,
                               ConstPlaneSlab src,
                               uint32_t row_start,
                               uint32_t dim,
                               const uint16_t* tw,
                               size_t sb,
                               size_t len) noexcept {
    if (dim == 0u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        gfni_copy_strip64(out0, src.p[0] + o0, len);
        gfni_copy_strip64(out1, src.p[1] + o0, len);
        return;
    }
    if (dim == 1u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(row_start + 1u) * src.row_stride + sb;
        gfni_combine_lr_gf16(out0, out1, src.p[0] + o0, src.p[1] + o0,
                             src.p[0] + o1, src.p[1] + o1, tw[0], len);
        return;
    }
    gfni_fold_r4_groups_gf16(stk, out0, out1, src, row_start,
                             uint32_t{1u} << (dim - 2u), dim, true, tw, sb, len);
}

void gfni_fold_r4_groups_gf32(uint8_t stk[22][4][kGfniEvalStripBytes],
                              uint8_t* const out[4],
                              ConstPlaneSlab src,
                              uint32_t row_start,
                              uint32_t num_groups,
                              uint32_t complete_dim,
                              bool is_complete_pow2,
                              const uint32_t* tw,
                              size_t sb,
                              size_t len) noexcept {
    alignas(32) uint8_t t0[4][kGfniEvalStripBytes];
    alignas(32) uint8_t t1[4][kGfniEvalStripBytes];
    uint8_t* const pt0[4] = {t0[0], t0[1], t0[2], t0[3]};
    const LocLinTw32 ltw0 = loc_make_lin_tw32(tw[0]);
    const LocLinTw32 ltw1 = loc_make_lin_tw32(tw[1]);
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const uint32_t r = row_start + (g << 2u);
        const size_t o0 = static_cast<size_t>(r) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(r + 1u) * src.row_stride + sb;
        const size_t o2 = static_cast<size_t>(r + 2u) * src.row_stride + sb;
        const size_t o3 = static_cast<size_t>(r + 3u) * src.row_stride + sb;
        const uint32_t tz = loc_ctz(g + 1u);
        const bool to_out = is_complete_pow2 && (2u + tz == complete_dim);
        uint8_t* fdst[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            fdst[q] = to_out ? out[q] : stk[tz][q];
        }
        gfni_r4_leaf_gf32((tz == 0u) ? fdst : pt0, src, o0, o1, o2, o3, tw[0], ltw0, tw[1], ltw1, len);
        if (tz != 0u) {
            uint8_t* cur[4] = {t0[0], t0[1], t0[2], t0[3]};
            uint8_t* nxt[4] = {t1[0], t1[1], t1[2], t1[3]};
            for (uint32_t lv = 0u; lv < tz; ++lv) {
                const bool last = (lv + 1u == tz);
                const uint8_t* const pstk[4] = {stk[lv][0], stk[lv][1], stk[lv][2], stk[lv][3]};
                const uint8_t* const pcur[4] = {cur[0], cur[1], cur[2], cur[3]};
                gfni_combine_lr_gf32(last ? fdst : nxt, pstk, pcur, tw[2u + lv], len);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    uint8_t* sw = cur[q];
                    cur[q] = nxt[q];
                    nxt[q] = sw;
                }
            }
        }
    }
}

void gfni_fold_pow2_strip_gf32(uint8_t stk[22][4][kGfniEvalStripBytes],
                               uint8_t* const out[4],
                               ConstPlaneSlab src,
                               uint32_t row_start,
                               uint32_t dim,
                               const uint32_t* tw,
                               size_t sb,
                               size_t len) noexcept {
    if (dim == 0u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        for (uint32_t q = 0u; q < 4u; ++q) gfni_copy_strip64(out[q], src.p[q] + o0, len);
        return;
    }
    if (dim == 1u) {
        const size_t o0 = static_cast<size_t>(row_start) * src.row_stride + sb;
        const size_t o1 = static_cast<size_t>(row_start + 1u) * src.row_stride + sb;
        const uint8_t* const pr0[4] = {src.p[0] + o0, src.p[1] + o0, src.p[2] + o0, src.p[3] + o0};
        const uint8_t* const pr1[4] = {src.p[0] + o1, src.p[1] + o1, src.p[2] + o1, src.p[3] + o1};
        gfni_combine_lr_gf32(out, pr0, pr1, tw[0], len);
        return;
    }
    gfni_fold_r4_groups_gf32(stk, out, src, row_start,
                             uint32_t{1u} << (dim - 2u), dim, true, tw, sb, len);
}

CHEETAH_NOINLINE void gfni_eval_point_gf8(uint8_t* dst,
                                          const uint8_t* src,
                                          size_t src_stride,
                                          uint32_t log_n,
                                          uint8_t eval_point,
                                          uint32_t shortened_log_q,
                                          size_t byte_begin,
                                          size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 8u || dst == nullptr || src == nullptr) return;
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        std::memcpy(dst + byte_begin, src + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        gfni_combine_lr_gf8(dst + byte_begin, src + byte_begin,
                            src + src_stride + byte_begin, eval_point, nbytes);
        return;
    }
    uint8_t tw[8]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = static_cast<uint8_t>(loc_gf8_square(tw[s]) ^ tw[s]);
    }
    alignas(32) uint8_t stk[22][kGfniEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
            gfni_fold_pow2_strip_gf8(stk, dst + sb, src, src_stride, 0u, log_n, tw, sb, len);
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
        const uint8_t sb_sp = static_cast<uint8_t>(kLocTowerLchTables.s_basis[s][p]);
        gamma = loc_gf8_mul(gamma, static_cast<uint8_t>(1u ^ sb_sp ^ tw[s]));
    }
    alignas(32) uint8_t a_total[kGfniEvalStripBytes];
    alignas(32) uint8_t a_tail[kGfniEvalStripBytes];
    alignas(32) uint8_t b_tail[kGfniEvalStripBytes];
    alignas(32) uint8_t left1[kGfniEvalStripBytes];
    alignas(32) uint8_t right1[kGfniEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            gfni_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb, len);
            gfni_fold_pow2_strip_gf8(stk, a_tail, src, src_stride, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total, a_tail, len);
            for (uint32_t lv = q; lv < p; ++lv) {
                gfni_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                gfni_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false, tw, sb, len);
            }
            gfni_combine_lr_gf8(left1,
                                src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                src + static_cast<size_t>(h - 3u) * src_stride + sb,
                                tw[0], len);
            gfni_combine_lr_gf8(a_tail,
                                src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                src + static_cast<size_t>(h - 1u) * src_stride + sb,
                                tw[0], len);
            gfni_combine_lr_gf8(a_total, left1, a_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                gfni_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                std::memcpy(a_total, right1, len);
            }
        } else {
            if (p == 1u) {
                std::memcpy(a_tail, src + src_stride + sb, len);
                gfni_combine_lr_gf8(a_total, src + sb, a_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    gfni_fold_r4_groups_gf8(stk, nullptr, src, src_stride, 0u, g_pref, p, false,
                                            tw, sb, len);
                }
                gfni_combine_lr_gf8(left1,
                                    src + static_cast<size_t>(h - 4u) * src_stride + sb,
                                    src + static_cast<size_t>(h - 3u) * src_stride + sb,
                                    tw[0], len);
                std::memcpy(a_tail, src + static_cast<size_t>(h - 1u) * src_stride + sb, len);
                gfni_combine_lr_gf8(right1,
                                    src + static_cast<size_t>(h - 2u) * src_stride + sb,
                                    a_tail, tw[0], len);
                gfni_combine_lr_gf8(a_total, left1, right1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    gfni_combine_lr_gf8(right1, stk[lv - 2u], a_total, tw[lv], len);
                    std::memcpy(a_total, right1, len);
                }
            }
        }
        gfni_fold_pow2_strip_gf8(stk, b_tail, src, src_stride, 2u * h - q_rows, q, tw, sb, len);
        gfni_xor_buf(b_tail, a_tail, len);
        gfni_scale_gf8(dst + sb, a_total, alpha, len);
        gfni_mul_add_gf8(dst + sb, b_tail, gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void gfni_eval_point_gf16(uint8_t* d0,
                                           uint8_t* d1,
                                           ConstPlaneSlab src,
                                           uint32_t log_n,
                                           uint16_t eval_point,
                                           uint32_t shortened_log_q,
                                           size_t byte_begin,
                                           size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || d0 == nullptr || d1 == nullptr ||
        !gfni_slab2_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        std::memcpy(d0 + byte_begin, src.p[0] + byte_begin, nbytes);
        std::memcpy(d1 + byte_begin, src.p[1] + byte_begin, nbytes);
        return;
    }
    if (log_n == 1u) {
        gfni_combine_lr_gf16(d0 + byte_begin, d1 + byte_begin,
                             src.p[0] + byte_begin, src.p[1] + byte_begin,
                             src.p[0] + src.row_stride + byte_begin,
                             src.p[1] + src.row_stride + byte_begin,
                             eval_point, nbytes);
        return;
    }
    uint16_t tw[16]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = static_cast<uint16_t>(loc_gf16_square(tw[s]) ^ tw[s]);
    }
    alignas(32) uint8_t stk[22][2][kGfniEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
            gfni_fold_pow2_strip_gf16(stk, d0 + sb, d1 + sb, src, 0u, log_n, tw, sb, len);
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
        const uint16_t sb_sp = static_cast<uint16_t>(kLocTowerLchTables.s_basis[s][p]);
        gamma = loc_gf16_mul(gamma, static_cast<uint16_t>(1u ^ sb_sp ^ tw[s]));
    }
    alignas(32) uint8_t a_total[2][kGfniEvalStripBytes];
    alignas(32) uint8_t a_tail[2][kGfniEvalStripBytes];
    alignas(32) uint8_t b_tail[2][kGfniEvalStripBytes];
    alignas(32) uint8_t left1[2][kGfniEvalStripBytes];
    alignas(32) uint8_t right1[2][kGfniEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
        if (q >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            gfni_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            gfni_fold_pow2_strip_gf16(stk, a_tail[0], a_tail[1], src, h - q_rows, q, tw, sb, len);
            std::memcpy(a_total[0], a_tail[0], len);
            std::memcpy(a_total[1], a_tail[1], len);
            for (uint32_t lv = q; lv < p; ++lv) {
                gfni_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                     a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else if (q == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                gfni_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            }
            const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
            const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
            const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
            const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
            gfni_combine_lr_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4,
                                 src.p[0] + om3, src.p[1] + om3, tw[0], len);
            gfni_combine_lr_gf16(a_tail[0], a_tail[1], src.p[0] + om2, src.p[1] + om2,
                                 src.p[0] + om1, src.p[1] + om1, tw[0], len);
            gfni_combine_lr_gf16(a_total[0], a_total[1], left1[0], left1[1],
                                 a_tail[0], a_tail[1], tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                gfni_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                     a_total[0], a_total[1], tw[lv], len);
                std::memcpy(a_total[0], right1[0], len);
                std::memcpy(a_total[1], right1[1], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                std::memcpy(a_tail[0], src.p[0] + o1, len);
                std::memcpy(a_tail[1], src.p[1] + o1, len);
                gfni_combine_lr_gf16(a_total[0], a_total[1], src.p[0] + sb, src.p[1] + sb,
                                     a_tail[0], a_tail[1], tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    gfni_fold_r4_groups_gf16(stk, nullptr, nullptr, src, 0u, g_pref, p, false,
                                             tw, sb, len);
                }
                const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
                const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
                const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
                const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
                gfni_combine_lr_gf16(left1[0], left1[1], src.p[0] + om4, src.p[1] + om4,
                                     src.p[0] + om3, src.p[1] + om3, tw[0], len);
                std::memcpy(a_tail[0], src.p[0] + om1, len);
                std::memcpy(a_tail[1], src.p[1] + om1, len);
                gfni_combine_lr_gf16(right1[0], right1[1], src.p[0] + om2, src.p[1] + om2,
                                     a_tail[0], a_tail[1], tw[0], len);
                gfni_combine_lr_gf16(a_total[0], a_total[1], left1[0], left1[1],
                                     right1[0], right1[1], tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    gfni_combine_lr_gf16(right1[0], right1[1], stk[lv - 2u][0], stk[lv - 2u][1],
                                         a_total[0], a_total[1], tw[lv], len);
                    std::memcpy(a_total[0], right1[0], len);
                    std::memcpy(a_total[1], right1[1], len);
                }
            }
        }
        gfni_fold_pow2_strip_gf16(stk, b_tail[0], b_tail[1], src, 2u * h - q_rows, q, tw, sb, len);
        gfni_xor_buf(b_tail[0], a_tail[0], len);
        gfni_xor_buf(b_tail[1], a_tail[1], len);
        gfni_scale_gf16(d0 + sb, d1 + sb, a_total[0], a_total[1], alpha, len);
        gfni_mul_add_gf16(d0 + sb, d1 + sb, b_tail[0], b_tail[1], gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void gfni_eval_point_gf32(uint8_t* const dst[4],
                                           ConstPlaneSlab src,
                                           uint32_t log_n,
                                           uint32_t eval_point,
                                           uint32_t shortened_log_q,
                                           size_t byte_begin,
                                           size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim || dst == nullptr ||
        !gfni_slab4_valid(src)) {
        return;
    }
    uint8_t* const d[4] = {dst[0], dst[1], dst[2], dst[3]};
    if (d[0] == nullptr || d[1] == nullptr || d[2] == nullptr || d[3] == nullptr) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    if (log_n == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (d[q] != src.p[q]) std::memcpy(d[q] + byte_begin, src.p[q] + byte_begin, nbytes);
        }
        return;
    }
    if (log_n == 1u) {
        uint8_t* const dp[4] = {d[0] + byte_begin, d[1] + byte_begin,
                                d[2] + byte_begin, d[3] + byte_begin};
        const uint8_t* const pr0[4] = {src.p[0] + byte_begin, src.p[1] + byte_begin,
                                       src.p[2] + byte_begin, src.p[3] + byte_begin};
        const size_t o1 = src.row_stride + byte_begin;
        const uint8_t* const pr1[4] = {src.p[0] + o1, src.p[1] + o1,
                                       src.p[2] + o1, src.p[3] + o1};
        gfni_combine_lr_gf32(dp, pr0, pr1, eval_point, nbytes);
        return;
    }
    uint32_t tw[24]{};
    tw[0] = eval_point;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        tw[s + 1u] = loc_gf32_square(tw[s]) ^ tw[s];
    }
    alignas(32) uint8_t stk[22][4][kGfniEvalStripBytes];
    if (shortened_log_q > log_n - 2u) {
        for (size_t sb = byte_begin; sb < byte_end;) {
            const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
            uint8_t* const dp[4] = {d[0] + sb, d[1] + sb, d[2] + sb, d[3] + sb};
            gfni_fold_pow2_strip_gf32(stk, dp, src, 0u, log_n, tw, sb, len);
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
        gamma = loc_gf32_mul(gamma, 1u ^ kLocTowerLchTables.s_basis[s][p] ^ tw[s]);
    }
    alignas(32) uint8_t a_total[4][kGfniEvalStripBytes];
    alignas(32) uint8_t a_tail[4][kGfniEvalStripBytes];
    alignas(32) uint8_t b_tail[4][kGfniEvalStripBytes];
    alignas(32) uint8_t left1[4][kGfniEvalStripBytes];
    alignas(32) uint8_t right1[4][kGfniEvalStripBytes];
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
        const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
        if (q_dim >= 2u) {
            const uint32_t g_pref = (h - q_rows) >> 2u;
            gfni_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            gfni_fold_pow2_strip_gf32(stk, pa_tail, src, h - q_rows, q_dim, tw, sb, len);
            for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], a_tail[q], len);
            for (uint32_t lv = q_dim; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                stk[lv - 2u][2], stk[lv - 2u][3]};
                gfni_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else if (q_dim == 1u) {
            const uint32_t g_pref = (h - 4u) >> 2u;
            if (g_pref > 0u) {
                gfni_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
            }
            const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
            const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
            const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
            const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
            const uint8_t* const pm4[4] = {src.p[0] + om4, src.p[1] + om4, src.p[2] + om4, src.p[3] + om4};
            const uint8_t* const pm3[4] = {src.p[0] + om3, src.p[1] + om3, src.p[2] + om3, src.p[3] + om3};
            const uint8_t* const pm2[4] = {src.p[0] + om2, src.p[1] + om2, src.p[2] + om2, src.p[3] + om2};
            const uint8_t* const pm1[4] = {src.p[0] + om1, src.p[1] + om1, src.p[2] + om1, src.p[3] + om1};
            gfni_combine_lr_gf32(pleft1, pm4, pm3, tw[0], len);
            gfni_combine_lr_gf32(pa_tail, pm2, pm1, tw[0], len);
            gfni_combine_lr_gf32(pa_tot, cleft1, ca_tail, tw[1], len);
            for (uint32_t lv = 2u; lv < p; ++lv) {
                const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                stk[lv - 2u][2], stk[lv - 2u][3]};
                gfni_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
            }
        } else {
            if (p == 1u) {
                const size_t o1 = src.row_stride + sb;
                const uint8_t* const pr0[4] = {src.p[0] + sb, src.p[1] + sb,
                                               src.p[2] + sb, src.p[3] + sb};
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_tail[q], src.p[q] + o1, len);
                gfni_combine_lr_gf32(pa_tot, pr0, ca_tail, tw[0], len);
            } else {
                const uint32_t g_pref = (h - 4u) >> 2u;
                if (g_pref > 0u) {
                    gfni_fold_r4_groups_gf32(stk, nullptr, src, 0u, g_pref, p, false, tw, sb, len);
                }
                const size_t om4 = static_cast<size_t>(h - 4u) * src.row_stride + sb;
                const size_t om3 = static_cast<size_t>(h - 3u) * src.row_stride + sb;
                const size_t om2 = static_cast<size_t>(h - 2u) * src.row_stride + sb;
                const size_t om1 = static_cast<size_t>(h - 1u) * src.row_stride + sb;
                const uint8_t* const pm4[4] = {src.p[0] + om4, src.p[1] + om4, src.p[2] + om4, src.p[3] + om4};
                const uint8_t* const pm3[4] = {src.p[0] + om3, src.p[1] + om3, src.p[2] + om3, src.p[3] + om3};
                const uint8_t* const pm2[4] = {src.p[0] + om2, src.p[1] + om2, src.p[2] + om2, src.p[3] + om2};
                gfni_combine_lr_gf32(pleft1, pm4, pm3, tw[0], len);
                for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_tail[q], src.p[q] + om1, len);
                gfni_combine_lr_gf32(pright1, pm2, ca_tail, tw[0], len);
                gfni_combine_lr_gf32(pa_tot, cleft1, cright1, tw[1], len);
                for (uint32_t lv = 2u; lv < p; ++lv) {
                    const uint8_t* const pstk[4] = {stk[lv - 2u][0], stk[lv - 2u][1],
                                                    stk[lv - 2u][2], stk[lv - 2u][3]};
                    gfni_combine_lr_gf32(pright1, pstk, ca_tot, tw[lv], len);
                    for (uint32_t q = 0u; q < 4u; ++q) std::memcpy(a_total[q], right1[q], len);
                }
            }
        }
        gfni_fold_pow2_strip_gf32(stk, pb_tail, src, 2u * h - q_rows, q_dim, tw, sb, len);
        for (uint32_t q = 0u; q < 4u; ++q) gfni_xor_buf(b_tail[q], a_tail[q], len);
        uint8_t* const dp[4] = {d[0] + sb, d[1] + sb, d[2] + sb, d[3] + sb};
        gfni_scale_gf32(dp, ca_tot, alpha, len);
        gfni_mul_add_gf32(dp, cb_tail, gamma, len);
        sb += len;
    }
}

CHEETAH_NOINLINE void gfni_eval_subcoset_small_gf8_impl(uint8_t* dst,
                                                        size_t dst_stride,
                                                        const uint8_t* src,
                                                        size_t src_stride,
                                                        uint32_t log_n,
                                                        uint32_t sub_log_n,
                                                        uint8_t z,
                                                        uint32_t shortened_log_q,
                                                        size_t byte_begin,
                                                        size_t byte_end) noexcept {
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            std::memcpy(dst + static_cast<size_t>(l) * dst_stride + byte_begin,
                        src + static_cast<size_t>(l) * src_stride + byte_begin, nbytes);
        }
        gfni_fft_gf8(dst, dst_stride, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint8_t w_all[8]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        w_all[s + 1u] = static_cast<uint8_t>(loc_gf8_square(w_all[s]) ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(32) uint8_t acc[16u * kGfniEvalStripBytes];
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc + static_cast<size_t>(l) * kGfniEvalStripBytes, 0, len);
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
                        gfni_mul_add_gf8(acc + static_cast<size_t>(l) * kGfniEvalStripBytes,
                                         src + static_cast<size_t>(base + l) * src_stride + sb,
                                         wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = loc_ctz(a + 1u);
                    const uint8_t nv = loc_gf8_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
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
                const uint8_t sb_sp = static_cast<uint8_t>(kLocTowerLchTables.s_basis[s][p]);
                gamma = loc_gf8_mul(gamma, static_cast<uint8_t>(1u ^ sb_sp ^ w_all[s]));
                w_hi_tail = loc_gf8_mul(w_hi_tail, w_all[s]);
            }
            const uint8_t beta_a = static_cast<uint8_t>(loc_gf8_mul(alpha, w_hi_tail) ^ gamma);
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
                            gfni_mul_add_gf8(acc + static_cast<size_t>(l) * kGfniEvalStripBytes,
                                             src + static_cast<size_t>(base + l) * src_stride + sb,
                                             wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = loc_ctz(j + 1u);
                        const uint8_t nv = loc_gf8_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        gfni_fft_gf8_slab(acc, kGfniEvalStripBytes, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memcpy(dst + static_cast<size_t>(l) * dst_stride + sb,
                        acc + static_cast<size_t>(l) * kGfniEvalStripBytes, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void gfni_eval_subcoset_small_gf16_impl(PlaneSlab dst,
                                                         ConstPlaneSlab src,
                                                         uint32_t log_n,
                                                         uint32_t sub_log_n,
                                                         uint16_t z,
                                                         uint32_t shortened_log_q,
                                                         size_t byte_begin,
                                                         size_t byte_end) noexcept {
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (log_n == sub_log_n) {
        const size_t nbytes = byte_end - byte_begin;
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + byte_begin;
            const size_t soff = static_cast<size_t>(l) * src.row_stride + byte_begin;
            std::memcpy(dst.p[0] + doff, src.p[0] + soff, nbytes);
            std::memcpy(dst.p[1] + doff, src.p[1] + soff, nbytes);
        }
        gfni_fft_gf16(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint16_t w_all[16]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        w_all[s + 1u] = static_cast<uint16_t>(loc_gf16_square(w_all[s]) ^ w_all[s]);
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(32) uint8_t acc0[16u * kGfniEvalStripBytes];
    alignas(32) uint8_t acc1[16u * kGfniEvalStripBytes];
    const PlaneSlab acc_slab{{acc0, acc1, nullptr, nullptr}, kGfniEvalStripBytes};
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
        for (uint32_t l = 0u; l < m; ++l) {
            std::memset(acc0 + static_cast<size_t>(l) * kGfniEvalStripBytes, 0, len);
            std::memset(acc1 + static_cast<size_t>(l) * kGfniEvalStripBytes, 0, len);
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
                        const size_t aoff = static_cast<size_t>(l) * kGfniEvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        gfni_mul_add_gf16(acc0 + aoff, acc1 + aoff,
                                          src.p[0] + soff, src.p[1] + soff, wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = loc_ctz(a + 1u);
                    const uint16_t nv = loc_gf16_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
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
                const uint16_t sb_sp = static_cast<uint16_t>(kLocTowerLchTables.s_basis[s][p]);
                gamma = loc_gf16_mul(gamma, static_cast<uint16_t>(1u ^ sb_sp ^ w_all[s]));
                w_hi_tail = loc_gf16_mul(w_hi_tail, w_all[s]);
            }
            const uint16_t beta_a = static_cast<uint16_t>(loc_gf16_mul(alpha, w_hi_tail) ^ gamma);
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
                            const size_t aoff = static_cast<size_t>(l) * kGfniEvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            gfni_mul_add_gf16(acc0 + aoff, acc1 + aoff,
                                              src.p[0] + soff, src.p[1] + soff, wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = loc_ctz(j + 1u);
                        const uint16_t nv = loc_gf16_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        gfni_fft_gf16_slab(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kGfniEvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            std::memcpy(dst.p[0] + doff, acc0 + aoff, len);
            std::memcpy(dst.p[1] + doff, acc1 + aoff, len);
        }
        sb += len;
    }
}

CHEETAH_NOINLINE void gfni_eval_subcoset_small_gf32_impl(PlaneSlab dst,
                                                         ConstPlaneSlab src,
                                                         uint32_t log_n,
                                                         uint32_t sub_log_n,
                                                         uint32_t z,
                                                         uint32_t shortened_log_q,
                                                         size_t byte_begin,
                                                         size_t byte_end) noexcept {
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
        gfni_fft_gf32(dst, sub_log_n, z, byte_begin, byte_end);
        return;
    }
    uint32_t w_all[24]{};
    w_all[0] = z;
    for (uint32_t s = 0u; s + 1u < log_n; ++s) {
        w_all[s + 1u] = loc_gf32_square(w_all[s]) ^ w_all[s];
    }
    const bool use_shortened =
        (log_n >= 2u) && (shortened_log_q <= log_n - 2u) && (sub_log_n <= shortened_log_q);
    alignas(32) uint8_t acc[4][16u * kGfniEvalStripBytes];
    const PlaneSlab acc_slab{{acc[0], acc[1], acc[2], acc[3]}, kGfniEvalStripBytes};
    for (size_t sb = byte_begin; sb < byte_end;) {
        const size_t len = min_sz(kGfniEvalStripBytes, byte_end - sb);
        for (uint32_t q = 0u; q < 4u; ++q) {
            for (uint32_t l = 0u; l < m; ++l) {
                std::memset(acc[q] + static_cast<size_t>(l) * kGfniEvalStripBytes, 0, len);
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
                        const size_t aoff = static_cast<size_t>(l) * kGfniEvalStripBytes;
                        const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                        uint8_t* const dp[4] = {acc[0] + aoff, acc[1] + aoff,
                                                acc[2] + aoff, acc[3] + aoff};
                        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                                      src.p[2] + soff, src.p[3] + soff};
                        gfni_mul_add_gf32(dp, sp, wa, len);
                    }
                }
                if (a + 1u < num_grp) {
                    const uint32_t tz = loc_ctz(a + 1u);
                    const uint32_t nv = loc_gf32_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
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
                gamma = loc_gf32_mul(gamma, 1u ^ kLocTowerLchTables.s_basis[s][p] ^ w_all[s]);
                w_hi_tail = loc_gf32_mul(w_hi_tail, w_all[s]);
            }
            const uint32_t beta_a = loc_gf32_mul(alpha, w_hi_tail) ^ gamma;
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
                            const size_t aoff = static_cast<size_t>(l) * kGfniEvalStripBytes;
                            const size_t soff = static_cast<size_t>(base + l) * src.row_stride + sb;
                            uint8_t* const dp[4] = {acc[0] + aoff, acc[1] + aoff,
                                                    acc[2] + aoff, acc[3] + aoff};
                            const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff,
                                                          src.p[2] + soff, src.p[3] + soff};
                            gfni_mul_add_gf32(dp, sp, wj, len);
                        }
                    }
                    if (j + 1u < cnt) {
                        const uint32_t tz = loc_ctz(j + 1u);
                        const uint32_t nv = loc_gf32_mul(prod[tz + 1u], w_all[sub_log_n + tz]);
                        for (uint32_t k = 0u; k <= tz; ++k) prod[k] = nv;
                    }
                }
            };
            accum_band(0u, h_grp - q_grp, d_hi_p, alpha);
            accum_band(h_grp - q_grp, q_grp, q_hi, beta_a);
            accum_band(2u * h_grp - q_grp, q_grp, q_hi, gamma);
        }
        gfni_fft_gf32_slab(acc_slab, sub_log_n, z, 0u, len);
        for (uint32_t l = 0u; l < m; ++l) {
            const size_t aoff = static_cast<size_t>(l) * kGfniEvalStripBytes;
            const size_t doff = static_cast<size_t>(l) * dst.row_stride + sb;
            for (uint32_t q = 0u; q < 4u; ++q) {
                std::memcpy(dst.p[q] + doff, acc[q] + aoff, len);
            }
        }
        sb += len;
    }
}

void gfni_eval_subcoset_small_gf8(uint8_t* dst,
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
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) return;
    const uint8_t z = static_cast<uint8_t>(shift ^ kLocOmega8Tables.fwd[sub_offset]);
    if (sub_log_n == 0u) {
        gfni_eval_point_gf8(dst, src, src_stride, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    gfni_eval_subcoset_small_gf8_impl(dst, dst_stride, src, src_stride, log_n, sub_log_n, z,
                                      shortened_log_q, byte_begin, byte_end);
}

void gfni_eval_subcoset_small_gf16(PlaneSlab dst,
                                   ConstPlaneSlab src,
                                   uint32_t log_n,
                                   uint32_t sub_log_n,
                                   uint32_t sub_offset,
                                   uint16_t shift,
                                   uint32_t shortened_log_q,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > 16u || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !gfni_slab2_valid(dst) || !gfni_slab2_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) return;
    const uint16_t z = static_cast<uint16_t>(shift ^ loc_omega16(static_cast<uint16_t>(sub_offset)));
    if (sub_log_n == 0u) {
        gfni_eval_point_gf16(dst.p[0], dst.p[1], src, log_n, z, shortened_log_q,
                             byte_begin, byte_end);
        return;
    }
    gfni_eval_subcoset_small_gf16_impl(dst, src, log_n, sub_log_n, z, shortened_log_q,
                                       byte_begin, byte_end);
}

void gfni_eval_subcoset_small_gf32(PlaneSlab dst,
                                   ConstPlaneSlab src,
                                   uint32_t log_n,
                                   uint32_t sub_log_n,
                                   uint32_t sub_offset,
                                   uint32_t shift,
                                   uint32_t shortened_log_q,
                                   size_t byte_begin,
                                   size_t byte_end) noexcept {
    if (byte_begin >= byte_end || log_n > kMaxFftDim || sub_log_n > kEvalSmallSubcosetMaxLog ||
        sub_log_n > log_n || !gfni_slab4_valid(dst) || !gfni_slab4_valid(src)) {
        return;
    }
    const uint32_t n = uint32_t{1u} << log_n;
    const uint32_t m = uint32_t{1u} << sub_log_n;
    if (sub_offset >= n || (sub_offset & (m - 1u)) != 0u) return;
    const uint32_t z = shift ^ loc_omega32(sub_offset);
    if (sub_log_n == 0u) {
        uint8_t* const drow[4] = {dst.p[0], dst.p[1], dst.p[2], dst.p[3]};
        gfni_eval_point_gf32(drow, src, log_n, z, shortened_log_q, byte_begin, byte_end);
        return;
    }
    gfni_eval_subcoset_small_gf32_impl(dst, src, log_n, sub_log_n, z, shortened_log_q,
                                       byte_begin, byte_end);
}

// ============================================================================
// 11. Sparse-Regime 1D & Row-Wise GF(2^32) Primitives (Track W-2, AVX2+GFNI)
// ============================================================================

CHEETAH_FORCE_INLINE void gf16_mul_planes_ymm(__m256i a0,
                                              __m256i a1,
                                              __m256i b0,
                                              __m256i b1,
                                              __m256i m_alpha_conj,
                                              __m256i& r0,
                                              __m256i& r1) noexcept {
    const __m256i p0 = _mm256_gf2p8mul_epi8(a0, b0);
    const __m256i p1 = vgfaff(_mm256_gf2p8mul_epi8(a1, b1), m_alpha_conj);
    const __m256i p2 = _mm256_gf2p8mul_epi8(vxor(a0, a1), vxor(b0, b1));
    r0 = vxor(p0, p1);
    r1 = vxor(p0, p2);
}

CHEETAH_NOINLINE void gfni_mul_vec_gf32(uint32_t* dst,
                                        const uint32_t* a,
                                        const uint32_t* b,
                                        size_t n) noexcept {
    if (n == 0u || dst == nullptr || a == nullptr || b == nullptr) return;
    const __m256i tr = ymm_tr4x4_mask();
    const __m256i v_iso = ymm_bcast64(kPascalIso11B11D);
    const __m256i m_alpha = ymm_bcast64(kLocAffAlphaConj);
    const __m256i m_alpha2 = ymm_bcast64(kLocAffAlpha2Conj);
    size_t i = 0u;
    for (; n - i >= 32u; i += 32u) {
        __m256i a0 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 0u)), v_iso), tr);
        __m256i a1 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8u)), v_iso), tr);
        __m256i a2 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 16u)), v_iso), tr);
        __m256i a3 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 24u)), v_iso), tr);
        transpose4x4_epi32_ymm(a0, a1, a2, a3);

        __m256i b0 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 0u)), v_iso), tr);
        __m256i b1 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 8u)), v_iso), tr);
        __m256i b2 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 16u)), v_iso), tr);
        __m256i b3 = _mm256_shuffle_epi8(
            vgfaff(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 24u)), v_iso), tr);
        transpose4x4_epi32_ymm(b0, b1, b2, b3);

        // P0 = A_lo * B_lo
        __m256i p00, p01;
        gf16_mul_planes_ymm(a0, a1, b0, b1, m_alpha, p00, p01);
        // S_A = A_lo ^ A_hi, S_B = B_lo ^ B_hi (in-place in a0,a1,b0,b1)
        a0 = vxor(a0, a2);
        a1 = vxor(a1, a3);
        b0 = vxor(b0, b2);
        b1 = vxor(b1, b3);
        // P1 = A_hi * B_hi -> fold beta * P1 = (alpha^2 * p11, alpha * (p10 ^ p11)) into C_lo
        __m256i p10, p11;
        gf16_mul_planes_ymm(a2, a3, b2, b3, m_alpha, p10, p11);
        __m256i c0 = vxor(p00, vgfaff(p11, m_alpha2));
        __m256i c1 = vxor(p01, vgfaff(vxor(p10, p11), m_alpha));
        // P2 = S_A * S_B -> C_hi = P0 ^ P2
        __m256i p20, p21;
        gf16_mul_planes_ymm(a0, a1, b0, b1, m_alpha, p20, p21);
        __m256i c2 = vxor(p00, p20);
        __m256i c3 = vxor(p01, p21);

        transpose4x4_epi32_ymm(c0, c1, c2, c3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 0u),
                            vgfaff(_mm256_shuffle_epi8(c0, tr), v_iso));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8u),
                            vgfaff(_mm256_shuffle_epi8(c1, tr), v_iso));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16u),
                            vgfaff(_mm256_shuffle_epi8(c2, tr), v_iso));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 24u),
                            vgfaff(_mm256_shuffle_epi8(c3, tr), v_iso));
    }
    // P0-2 safe bounded scalar tail: zero out-of-range pointer formation for rem in 1..31.
    for (; i < n; ++i) {
        dst[i] = loc_gf32_mul(a[i], b[i]);
    }
}

void gfni_scale_rows_gf32(PlaneSlab dst,
                          ConstPlaneSlab src,
                          uint32_t num_rows,
                          const uint32_t* coeffs,
                          size_t byte_begin,
                          size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr ||
        !gfni_slab4_valid(dst) || !gfni_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + doff, dst.p[1] + doff, dst.p[2] + doff, dst.p[3] + doff};
        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff, src.p[2] + soff, src.p[3] + soff};
        gfni_scale_gf32(dp, sp, coeffs[r], nbytes);
    }
}

void gfni_mul_add_rows_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    if (num_rows == 0u || byte_begin >= byte_end || coeffs == nullptr ||
        !gfni_slab4_valid(dst) || !gfni_slab4_valid(src)) {
        return;
    }
    const size_t nbytes = byte_end - byte_begin;
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint32_t c = coeffs[r];
        if (c == 0u) continue;
        const size_t doff = static_cast<size_t>(r) * dst.row_stride + byte_begin;
        const size_t soff = static_cast<size_t>(r) * src.row_stride + byte_begin;
        uint8_t* const dp[4] = {dst.p[0] + doff, dst.p[1] + doff, dst.p[2] + doff, dst.p[3] + doff};
        const uint8_t* const sp[4] = {src.p[0] + soff, src.p[1] + soff, src.p[2] + soff, src.p[3] + soff};
        gfni_mul_add_gf32(dp, sp, c, nbytes);
    }
}

// Fused single-pass 4-way GF(2^32) row MAC (1 dst store per plane; exact s0 == dst parity).
CHEETAH_NOINLINE void gfni_mac4_row_slice_gf32(uint8_t* const dp[4],
                                               const uint8_t* const p0[4],
                                               const uint8_t* const p1[4],
                                               const uint8_t* const p2[4],
                                               const uint8_t* const p3[4],
                                               uint32_t k0,
                                               uint32_t k1,
                                               uint32_t k2,
                                               uint32_t k3,
                                               size_t nbytes) noexcept {
    if (k0 == 0u && k1 == 0u && k2 == 0u && k3 == 0u) {
        for (uint32_t q = 0u; q < 4u; ++q) std::memset(dp[q], 0, nbytes);
        return;
    }
    const LocLinTw32 ltw0 = loc_make_lin_tw32(k0);
    const LocLinTw32 ltw1 = loc_make_lin_tw32(k1);
    const LocLinTw32 ltw2 = loc_make_lin_tw32(k2);
    const LocLinTw32 ltw3 = loc_make_lin_tw32(k3);
    size_t i = 0u;
    for (; nbytes - i >= 32u; i += 32u) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        if (k0 != 0u) {
            gfni_gf32_mac_ymm(a0, a1, a2, a3, vload(p0[0] + i), vload(p0[1] + i),
                              vload(p0[2] + i), vload(p0[3] + i), k0, ltw0);
        }
        if (k1 != 0u) {
            gfni_gf32_mac_ymm(a0, a1, a2, a3, vload(p1[0] + i), vload(p1[1] + i),
                              vload(p1[2] + i), vload(p1[3] + i), k1, ltw1);
        }
        if (k2 != 0u) {
            gfni_gf32_mac_ymm(a0, a1, a2, a3, vload(p2[0] + i), vload(p2[1] + i),
                              vload(p2[2] + i), vload(p2[3] + i), k2, ltw2);
        }
        if (k3 != 0u) {
            gfni_gf32_mac_ymm(a0, a1, a2, a3, vload(p3[0] + i), vload(p3[1] + i),
                              vload(p3[2] + i), vload(p3[3] + i), k3, ltw3);
        }
        vstore(dp[0] + i, a0);
        vstore(dp[1] + i, a1);
        vstore(dp[2] + i, a2);
        vstore(dp[3] + i, a3);
    }
    if (nbytes - i >= 16u) {
        __m128i a0 = _mm_setzero_si128();
        __m128i a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128();
        __m128i a3 = _mm_setzero_si128();
        if (k0 != 0u) {
            gfni_gf32_mac_xmm(a0, a1, a2, a3, vload128(p0[0] + i), vload128(p0[1] + i),
                              vload128(p0[2] + i), vload128(p0[3] + i), k0, ltw0);
        }
        if (k1 != 0u) {
            gfni_gf32_mac_xmm(a0, a1, a2, a3, vload128(p1[0] + i), vload128(p1[1] + i),
                              vload128(p1[2] + i), vload128(p1[3] + i), k1, ltw1);
        }
        if (k2 != 0u) {
            gfni_gf32_mac_xmm(a0, a1, a2, a3, vload128(p2[0] + i), vload128(p2[1] + i),
                              vload128(p2[2] + i), vload128(p2[3] + i), k2, ltw2);
        }
        if (k3 != 0u) {
            gfni_gf32_mac_xmm(a0, a1, a2, a3, vload128(p3[0] + i), vload128(p3[1] + i),
                              vload128(p3[2] + i), vload128(p3[3] + i), k3, ltw3);
        }
        vstore128(dp[0] + i, a0);
        vstore128(dp[1] + i, a1);
        vstore128(dp[2] + i, a2);
        vstore128(dp[3] + i, a3);
        i += 16u;
    }
    for (; i < nbytes; ++i) {
        const uint32_t v0 = (k0 != 0u) ? loc_gf32_pack4(p0[0][i], p0[1][i], p0[2][i], p0[3][i]) : 0u;
        const uint32_t v1 = (k1 != 0u) ? loc_gf32_pack4(p1[0][i], p1[1][i], p1[2][i], p1[3][i]) : 0u;
        const uint32_t v2 = (k2 != 0u) ? loc_gf32_pack4(p2[0][i], p2[1][i], p2[2][i], p2[3][i]) : 0u;
        const uint32_t v3 = (k3 != 0u) ? loc_gf32_pack4(p3[0][i], p3[1][i], p3[2][i], p3[3][i]) : 0u;
        uint32_t acc = 0u;
        if (k0 != 0u) acc ^= loc_gf32_mul(v0, k0);
        if (k1 != 0u) acc ^= loc_gf32_mul(v1, k1);
        if (k2 != 0u) acc ^= loc_gf32_mul(v2, k2);
        if (k3 != 0u) acc ^= loc_gf32_mul(v3, k3);
        dp[0][i] = loc_gf32_byte(acc, 0u);
        dp[1][i] = loc_gf32_byte(acc, 1u);
        dp[2][i] = loc_gf32_byte(acc, 2u);
        dp[3][i] = loc_gf32_byte(acc, 3u);
    }
}

void gfni_mac4_rows_gf32(PlaneSlab dst,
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
    if (num_rows == 0u || byte_begin >= byte_end ||
        !gfni_slab4_valid(dst) || !gfni_slab4_valid(s0) || !gfni_slab4_valid(s1) ||
        !gfni_slab4_valid(s2) || !gfni_slab4_valid(s3) ||
        c0 == nullptr || c1 == nullptr || c2 == nullptr || c3 == nullptr) {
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
        gfni_mac4_row_slice_gf32(dp, p0, p1, p2, p3, c0[r], c1[r], c2[r], c3[r], nbytes);
    }
}

// Single dual-128b-lane YMM VGF2P8MULB MAC for w == 16 && r_off == 16:
// low 128b lane = [0..16) with cL, high 128b lane = [16..32) with cR (P0-free -> <= 11/16 YMMs!).
GFNI_HOT_INLINE void gfni_gf32_dual16_mac_ymm(__m256i& a0,
                                                   __m256i& a1,
                                                   __m256i& a2,
                                                   __m256i& a3,
                                                   const uint8_t* sp0,
                                                   const uint8_t* sp1,
                                                   const uint8_t* sp2,
                                                   const uint8_t* sp3,
                                                   uint32_t cL,
                                                   uint32_t cR) noexcept {
    if (cL == 0u && cR == 0u) return;
    __m256i s0 = vload(sp0);
    __m256i s1 = vload(sp1);
    __m256i s2 = vload(sp2);
    __m256i s3 = vload(sp3);
    const LocLinTw32 lL = loc_make_lin_tw32(cL);
    const LocLinTw32 lR = loc_make_lin_tw32(cR);
    const uint8_t* pL = lL.k;
    const uint8_t* pR = lR.k;
    auto bcast_lr = [&](uint32_t idx) noexcept -> __m256i {
        CHEETAH_ASM_KEEP("+r"(pL));
        CHEETAH_ASM_KEEP("+r"(pR));
        return ymm_from_xmm_pair(vbcast8_128(pL[idx]), vbcast8_128(pR[idx]));
    };
    {
        const __m256i p0_m = vgfmul(s0, bcast_lr(0u));
        const __m256i p0_0 = vxor(p0_m, vgfmul(s1, bcast_lr(1u)));
        const __m256i p0_1 = vxor(p0_m, vgfmul(vxor(s0, s1), bcast_lr(2u)));
        a0 = vxor(a0, p0_0);
        a2 = vxor(a2, p0_0);
        a1 = vxor(a1, p0_1);
        a3 = vxor(a3, p0_1);
    }
    {
        const __m256i p1_m = vgfmul(s2, bcast_lr(3u));
        a0 = vxor(a0, vxor(p1_m, vgfmul(s3, bcast_lr(4u))));
        a1 = vxor(a1, vxor(p1_m, vgfmul(vxor(s2, s3), bcast_lr(5u))));
    }
    {
        s0 = vxor(s0, s2);
        s1 = vxor(s1, s3);
        const __m256i p2_m = vgfmul(s0, bcast_lr(6u));
        a2 = vxor(a2, vxor(p2_m, vgfmul(s1, bcast_lr(7u))));
        a3 = vxor(a3, vxor(p2_m, vgfmul(vxor(s0, s1), bcast_lr(8u))));
    }
}

CHEETAH_NOINLINE void gfni_mac4_dual16_rows_gf32(PlaneSlab dst,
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
                                                 const uint32_t* cR3) noexcept {
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const size_t od = static_cast<size_t>(r) * dst.row_stride;
        const size_t o0 = static_cast<size_t>(r) * s0.row_stride;
        const size_t o1 = static_cast<size_t>(r) * s1.row_stride;
        const size_t o2 = static_cast<size_t>(r) * s2.row_stride;
        const size_t o3 = static_cast<size_t>(r) * s3.row_stride;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        gfni_gf32_dual16_mac_ymm(a0, a1, a2, a3, s0.p[0] + o0, s0.p[1] + o0, s0.p[2] + o0,
                                 s0.p[3] + o0, cL0[r], cR0[r]);
        gfni_gf32_dual16_mac_ymm(a0, a1, a2, a3, s1.p[0] + o1, s1.p[1] + o1, s1.p[2] + o1,
                                 s1.p[3] + o1, cL1[r], cR1[r]);
        gfni_gf32_dual16_mac_ymm(a0, a1, a2, a3, s2.p[0] + o2, s2.p[1] + o2, s2.p[2] + o2,
                                 s2.p[3] + o2, cL2[r], cR2[r]);
        gfni_gf32_dual16_mac_ymm(a0, a1, a2, a3, s3.p[0] + o3, s3.p[1] + o3, s3.p[2] + o3,
                                 s3.p[3] + o3, cL3[r], cR3[r]);
        vstore(dst.p[0] + od, a0);
        vstore(dst.p[1] + od, a1);
        vstore(dst.p[2] + od, a2);
        vstore(dst.p[3] + od, a3);
    }
}

void gfni_mac4_dual_rows_gf32(PlaneSlab dst,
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
    if (num_rows == 0u || w == 0u || w > r_off ||
        r_off > (~size_t{0u} - w) ||
        !gfni_slab4_valid(dst) || !gfni_slab4_valid(s0) || !gfni_slab4_valid(s1) ||
        !gfni_slab4_valid(s2) || !gfni_slab4_valid(s3) ||
        cL0 == nullptr || cL1 == nullptr || cL2 == nullptr || cL3 == nullptr ||
        cR0 == nullptr || cR1 == nullptr || cR2 == nullptr || cR3 == nullptr) {
        return;
    }
    if (w == 16u && r_off == 16u) {
        gfni_mac4_dual16_rows_gf32(dst, s0, s1, s2, s3, num_rows,
                                   cL0, cL1, cL2, cL3, cR0, cR1, cR2, cR3);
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
            gfni_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cL0[r], cL1[r], cL2[r], cL3[r], w);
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
            gfni_mac4_row_slice_gf32(dp, p0, p1, p2, p3, cR0[r], cR1[r], cR2[r], cR3[r], w);
        }
    }
}

// ============================================================================
// AVX2+GFNI Kernel Table
// ============================================================================

constexpr KernelTable kAvx2GfniKernelTable{
    IsaLevel::Avx2Gfni,
    "AVX2+GFNI",
    &gfni_xor_buf,
    &gfni_apply_affine_gf8,
    &gfni_scale_gf8,
    &gfni_mul_add_gf8,
    &gfni_scale_gf16,
    &gfni_mul_add_gf16,
    &gfni_scale_gf32,
    &gfni_mul_add_gf32,
    &gfni_bfly_r2_fwd_gf8,
    &gfni_bfly_r2_inv_gf8,
    &gfni_bfly_r2_fwd_gf16,
    &gfni_bfly_r2_inv_gf16,
    &gfni_bfly_r2_fwd_gf32,
    &gfni_bfly_r2_inv_gf32,
    &gfni_matmul_gf8,
    &gfni_matmul_gf16,
    &gfni_matmul_gf32,
    &gfni_fft_gf8,
    &gfni_ifft_gf8,
    &gfni_fft_gf16,
    &gfni_ifft_gf16,
    &gfni_fft_gf32,
    &gfni_ifft_gf32,
    &gfni_ifft_pruned_gf8,
    &gfni_ifft_pruned_gf16,
    &gfni_ifft_pruned_gf32,
    &gfni_fft_subcoset_gf8,
    &gfni_fft_subcoset_gf16,
    &gfni_fft_subcoset_gf32,
    &gfni_fft_targets_gf8,
    &gfni_fft_targets_gf16,
    &gfni_fft_targets_gf32,
    &gfni_ifft_online_step_gf8,
    &gfni_ifft_online_step_gf16,
    &gfni_ifft_online_step_gf32,
    &gfni_deriv_novel_plane,
    &gfni_batch_inv_gf16,
    &gfni_batch_inv_gf32,
    &gfni_lch_fft_1d_gf16,
    &gfni_lch_ifft_1d_gf16,
    &gfni_eval_point_gf8,
    &gfni_eval_point_gf16,
    &gfni_eval_point_gf32,
    &gfni_eval_subcoset_small_gf8,
    &gfni_eval_subcoset_small_gf16,
    &gfni_eval_subcoset_small_gf32,
    &gfni_mul_vec_gf32,
    &gfni_scale_rows_gf32,
    &gfni_mul_add_rows_gf32,
    &gfni_mac4_rows_gf32,
    &gfni_mac4_dual_rows_gf32,
};

static_assert(detail::kernel_table_slots_complete(kAvx2GfniKernelTable),
              "kAvx2GfniKernelTable must explicitly bind all 51 KernelTable slots");
static_assert(detail::kernel_table_ext_scalar_slot_count(kAvx2GfniKernelTable) == 0u,
              "kAvx2GfniKernelTable must bind 0 direct scalar slots across all 51 entries");

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx2_gfni() noexcept {
    return kAvx2GfniKernelTable;
}

}  // namespace detail

}  // namespace serval
