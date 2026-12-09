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

#include <immintrin.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__clang__)
# define GFNI_NOVEC_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
# define GFNI_NOVEC_LOOP
#endif

namespace serval {

namespace {

constexpr uint32_t kMaxFftDim = 24u;
constexpr Gf8Tables kLocGf8Tables = kGf8Tables;
constexpr Omega8Tables kLocOmega8Tables = kOmega8Tables;
constexpr TowerLchTables kLocTowerLchTables = kTowerLchTables;

// ============================================================================
// Private Internal-Linkage Scalar Helpers (ZERO Weak COMDAT Exports even at -O0)
// ============================================================================

CHEETAH_FORCE_INLINE uint32_t loc_ctz(uint32_t x) noexcept {
    return (x == 0u) ? 32u : static_cast<uint32_t>(__builtin_ctz(x));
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
        const unsigned p = static_cast<unsigned>(__builtin_popcount(static_cast<unsigned>(row & x))) & 1u;
        out = static_cast<uint8_t>(out | (p << out_bit));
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

CHEETAH_FORCE_INLINE Tower16Twiddle loc_make_tw16(uint16_t w) noexcept {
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
    return Tower16Twiddle{k0, k1, k2, kind};
}

CHEETAH_FORCE_INLINE uint16_t loc_gf16_mul_tw(uint16_t a, const Tower16Twiddle& tw) noexcept {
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

CHEETAH_FORCE_INLINE LinTw32 loc_make_lin_tw32(uint32_t w) noexcept {
    const uint16_t w0 = loc_gf32_lo16(w);
    const uint16_t w1 = loc_gf32_hi16(w);
    const Tower16Twiddle m0 = loc_make_tw16(w0);
    const Tower16Twiddle m1 = loc_make_tw16(loc_gf16_mul(kTower32Beta, w1));
    const Tower16Twiddle m2 = loc_make_tw16(static_cast<uint16_t>(w0 ^ w1));
    return LinTw32{{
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
    return _mm256_set1_epi8(static_cast<char>(c));
}

CHEETAH_FORCE_INLINE __m256i vgfmul(__m256i a, __m256i b) noexcept {
    return _mm256_gf2p8mul_epi8(a, b);
}

CHEETAH_FORCE_INLINE __m256i vgfaff(__m256i x, __m256i mat) noexcept {
    return _mm256_gf2p8affine_epi64_epi8(x, mat, 0);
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
    const Tower16Twiddle tw = loc_make_tw16(c);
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
    const Tower16Twiddle tw = loc_make_tw16(c);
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
    const LinTw32 ltw = loc_make_lin_tw32(c);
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
    const LinTw32 ltw = loc_make_lin_tw32(c);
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
        for (; i < nbytes; ++i) {
            const uint8_t ox = x[i];
            x[i] = static_cast<uint8_t>(ox ^ y[i]);
            y[i] = ox;
        }
        return;
    }
    const __m256i vw = vbcast8(w);
    size_t i = 0u;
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
        for (; i < nbytes; ++i) {
            const uint8_t ox = x[i];
            const uint8_t oy = y[i];
            x[i] = oy;
            y[i] = static_cast<uint8_t>(ox ^ oy);
        }
        return;
    }
    const __m256i vw = vbcast8(w);
    size_t i = 0u;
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
    const Tower16Twiddle tw = loc_make_tw16(w);
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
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
    const Tower16Twiddle tw = loc_make_tw16(w);
    const __m256i vk0 = vbcast8(tw.k0);
    const __m256i vk1 = vbcast8(tw.k1);
    const __m256i vk2 = vbcast8(tw.k2);
    size_t i = 0u;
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
                                                 const LinTw32& ltw,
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
                                                 const LinTw32& ltw,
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
    const LinTw32 ltw = loc_make_lin_tw32(w);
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
    const LinTw32 ltw = loc_make_lin_tw32(w);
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
    const Tower16Twiddle tw = loc_make_tw16(w);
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
    const LinTw32 ltw = loc_make_lin_tw32(w);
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
    const Tower16Twiddle tw = loc_make_tw16(w);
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
    const LinTw32 ltw = loc_make_lin_tw32(w);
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
// 3. L2-Tiled Dense / Cauchy Matrix-Matrix Multiply (ZERO YMM Spills)
// ============================================================================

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
    for (; off < len; ++off) {
        uint8_t a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? dsts[r][sb + off] : 0u;
        }
        const uint8_t* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            const uint8_t s = srcs[c][sb + off];
            for (uint32_t r = 0u; r < NR; ++r) {
                a[r] = static_cast<uint8_t>(a[r] ^ loc_gf8_mul(s, mp[r]));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            dsts[r][sb + off] = a[r];
        }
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
                                            const Tower16Twiddle* mt,
                                            size_t len,
                                            bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u || NR == 4u);
    size_t off = 0u;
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
        const Tower16Twiddle* mp = mt;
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
    for (; off < len; ++off) {
        uint16_t a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? loc_gf16_pack(d0[r][off], d1[r][off]) : 0u;
        }
        const Tower16Twiddle* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            const uint16_t sv = loc_gf16_pack(s0[c][off], s1[c][off]);
            for (uint32_t r = 0u; r < NR; ++r) {
                a[r] = static_cast<uint16_t>(a[r] ^ loc_gf16_mul_tw(sv, mp[r]));
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            d0[r][off] = loc_gf16_lo(a[r]);
            d1[r][off] = loc_gf16_hi(a[r]);
        }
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
    constexpr uint32_t kSrcBatch = 32u;
    constexpr size_t kSlab = 4096u;
    Tower16Twiddle mt[kSrcBatch * 4u];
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

template <uint32_t NR>
CHEETAH_NOINLINE_NOVEC void gfni_matmul_gf32_tile_tail(uint8_t* const dp[NR][4],
                                                       const uint8_t* const* sp0,
                                                       const uint8_t* const* sp1,
                                                       const uint8_t* const* sp2,
                                                       const uint8_t* const* sp3,
                                                       uint32_t nsrc,
                                                       const uint32_t* raw_m,
                                                       size_t off,
                                                       size_t len,
                                                       bool acc) noexcept {
    GFNI_NOVEC_LOOP
    for (; off < len; ++off) {
        uint32_t a[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
            a[r] = acc ? loc_gf32_pack4(dp[r][0][off], dp[r][1][off], dp[r][2][off], dp[r][3][off])
                       : 0u;
        }
        for (uint32_t c = 0u; c < nsrc; ++c) {
            const uint32_t sv = loc_gf32_pack4(sp0[c][off], sp1[c][off], sp2[c][off], sp3[c][off]);
            for (uint32_t r = 0u; r < NR; ++r) {
                a[r] ^= loc_gf32_mul(sv, raw_m[c * NR + r]);
            }
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            dp[r][0][off] = loc_gf32_byte(a[r], 0u);
            dp[r][1][off] = loc_gf32_byte(a[r], 1u);
            dp[r][2][off] = loc_gf32_byte(a[r], 2u);
            dp[r][3][off] = loc_gf32_byte(a[r], 3u);
        }
    }
}

// 3-phase GF(2^32) matmul tile (NR in {1, 2}): peak <= 12 YMMs, ZERO spills!
template <uint32_t NR>
CHEETAH_NOINLINE void gfni_matmul_gf32_tile(uint8_t* const dp[NR][4],
                                            const uint8_t* const* sp0,
                                            const uint8_t* const* sp1,
                                            const uint8_t* const* sp2,
                                            const uint8_t* const* sp3,
                                            uint32_t nsrc,
                                            const LinTw32* mt,
                                            const uint32_t* raw_m,
                                            size_t len,
                                            bool acc) noexcept {
    static_assert(NR == 1u || NR == 2u);
    size_t off = 0u;
    for (; len - off >= 32u; off += 32u) {
        __m256i a0[NR], a1[NR], a2[NR], a3[NR];
        for (uint32_t r = 0u; r < NR; ++r) {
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
        const LinTw32* mp = mt;
        for (uint32_t c = 0u; c < nsrc; ++c) {
            // Phase 1: P0 = m0 * (s0 + u*s1) -> XOR into (0,1) and (2,3)
            {
                const uint8_t* p_s0 = sp0[c] + off;
                const uint8_t* p_s1 = sp1[c] + off;
                CHEETAH_ASM_KEEP("+r"(p_s0), "+r"(p_s1), "+r"(mp));
                const __m256i s0 = vload(p_s0);
                const __m256i s1 = vload(p_s1);
                const __m256i sx = vxor(s0, s1);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m256i t0 = vgfmul(s0, vbcast8(mp[r].k[0]));
                    const __m256i p0l = vxor(t0, vgfmul(s1, vbcast8(mp[r].k[1])));
                    const __m256i p0h = vxor(t0, vgfmul(sx, vbcast8(mp[r].k[2])));
                    a0[r] = vxor(a0[r], p0l);
                    a2[r] = vxor(a2[r], p0l);
                    a1[r] = vxor(a1[r], p0h);
                    a3[r] = vxor(a3[r], p0h);
                    CHEETAH_ASM_KEEP("+x"(a0[r]), "+x"(a1[r]), "+x"(a2[r]), "+x"(a3[r]), "+r"(mp));
                }
            }
            // Phase 2: P1 = m1 * (s2 + u*s3) -> XOR into (0,1)
            {
                const uint8_t* p_s2 = sp2[c] + off;
                const uint8_t* p_s3 = sp3[c] + off;
                CHEETAH_ASM_KEEP("+r"(p_s2), "+r"(p_s3), "+r"(mp));
                const __m256i s2 = vload(p_s2);
                const __m256i s3 = vload(p_s3);
                const __m256i sx = vxor(s2, s3);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m256i t0 = vgfmul(s2, vbcast8(mp[r].k[3]));
                    a0[r] = vxor(a0[r], t0);
                    a1[r] = vxor(a1[r], t0);
                    a0[r] = vxor(a0[r], vgfmul(s3, vbcast8(mp[r].k[4])));
                    a1[r] = vxor(a1[r], vgfmul(sx, vbcast8(mp[r].k[5])));
                    CHEETAH_ASM_KEEP("+x"(a0[r]), "+x"(a1[r]), "+r"(mp));
                }
            }
            // Phase 3: P2 = m2 * ((s0^s2) + u*(s1^s3)) -> XOR into (2,3)
            {
                const uint8_t* p_s0 = sp0[c] + off;
                const uint8_t* p_s1 = sp1[c] + off;
                const uint8_t* p_s2 = sp2[c] + off;
                const uint8_t* p_s3 = sp3[c] + off;
                CHEETAH_ASM_KEEP("+r"(p_s0), "+r"(p_s1), "+r"(p_s2), "+r"(p_s3), "+r"(mp));
                const __m256i d0 = vxor(vload(p_s0), vload(p_s2));
                const __m256i d1 = vxor(vload(p_s1), vload(p_s3));
                const __m256i dx = vxor(d0, d1);
                for (uint32_t r = 0u; r < NR; ++r) {
                    const __m256i t0 = vgfmul(d0, vbcast8(mp[r].k[6]));
                    a2[r] = vxor(a2[r], t0);
                    a3[r] = vxor(a3[r], t0);
                    a2[r] = vxor(a2[r], vgfmul(d1, vbcast8(mp[r].k[7])));
                    a3[r] = vxor(a3[r], vgfmul(dx, vbcast8(mp[r].k[8])));
                    CHEETAH_ASM_KEEP("+x"(a2[r]), "+x"(a3[r]), "+r"(mp));
                }
            }
            mp += NR;
        }
        for (uint32_t r = 0u; r < NR; ++r) {
            vstore(dp[r][0] + off, a0[r]);
            vstore(dp[r][1] + off, a1[r]);
            vstore(dp[r][2] + off, a2[r]);
            vstore(dp[r][3] + off, a3[r]);
        }
    }
    if (CHEETAH_UNLIKELY(off < len)) {
        gfni_matmul_gf32_tile_tail<NR>(dp, sp0, sp1, sp2, sp3, nsrc, raw_m, off, len, acc);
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
    constexpr uint32_t kSrcBatch = 32u;
    constexpr size_t kSlab = 2048u;
    const bool has_tail = (total & 31u) != 0u;
    LinTw32 mt[kSrcBatch * 2u];
    uint32_t raw_m[kSrcBatch * 2u];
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
                const uint32_t m0 = mat_rm[static_cast<size_t>(r + 0u) * num_src + cb + c];
                const uint32_t m1 = mat_rm[static_cast<size_t>(r + 1u) * num_src + cb + c];
                if (CHEETAH_UNLIKELY(has_tail)) {
                    raw_m[c * 2u + 0u] = m0;
                    raw_m[c * 2u + 1u] = m1;
                }
                mt[c * 2u + 0u] = loc_make_lin_tw32(m0);
                mt[c * 2u + 1u] = loc_make_lin_tw32(m1);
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
                gfni_matmul_gf32_tile<2u>(dp2, sp0, sp1, sp2, sp3, cn, mt, raw_m, len, acc);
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
                const uint32_t m0 = mat_rm[static_cast<size_t>(r) * num_src + cb + c];
                if (CHEETAH_UNLIKELY(has_tail)) {
                    raw_m[c] = m0;
                }
                mt[c] = loc_make_lin_tw32(m0);
            }
            for (size_t sb = byte_begin; sb < byte_end;) {
                const size_t len = min_sz(kSlab, byte_end - sb);
                for (uint32_t c = 0u; c < cn; ++c) {
                    sp0[c] = sp0_base[c] + sb; sp1[c] = sp1_base[c] + sb;
                    sp2[c] = sp2_base[c] + sb; sp3[c] = sp3_base[c] + sb;
                }
                uint8_t* dp1[1][4];
                for (uint32_t q = 0u; q < 4u; ++q) dp1[0][q] = dp1_base[0][q] + sb;
                gfni_matmul_gf32_tile<1u>(dp1, sp0, sp1, sp2, sp3, cn, mt, raw_m, len, acc);
                sb += len;
            }
        }
        cb += cn;
    }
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
                                                           const Tower16Twiddle tw3[3],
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
                                                const Tower16Twiddle tw3[3],
                                                size_t len) noexcept {
    const size_t ds2 = dstep * 2u, ds3 = dstep * 3u;
    const size_t ss2 = sstep * 2u, ss3 = sstep * 3u;
    size_t rem = len;
    while (rem >= 32u) {
        const Tower16Twiddle* tw = tw3;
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
    const __m256i vwh = vbcast8(w_hi);
    const __m256i vwl0 = vbcast8(w_lo0);
    const __m256i vwl1 = vbcast8(w_lo1);
    uint8_t* p = base;
    size_t rem = len;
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
    const __m256i vwh = vbcast8(w_hi);
    const __m256i vwl0 = vbcast8(w_lo0);
    const __m256i vwl1 = vbcast8(w_lo1);
    uint8_t* p = base;
    size_t rem = len;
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
                                            const Tower16Twiddle tw3[3],
                                            size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    const __m256i vhi0 = ZHi ? _mm256_setzero_si256() : vbcast8(tw3[0].k0);
    const __m256i vhi1 = ZHi ? _mm256_setzero_si256() : vbcast8(tw3[0].k1);
    const __m256i vhi2 = ZHi ? _mm256_setzero_si256() : vbcast8(tw3[0].k2);
    size_t rem = len;
    while (rem >= 32u) {
        const Tower16Twiddle* tw = tw3;
        CHEETAH_ASM_KEEP("+r"(tw));
        __m256i a0l = vload(p0);
        __m256i a0h = vload(p1);
        __m256i a1l = vload(p0 + step);
        __m256i a1h = vload(p1 + step);
        __m256i a2l = vload(p0 + step2);
        __m256i a2h = vload(p1 + step2);
        __m256i a3l = vload(p0 + step3);
        __m256i a3h = vload(p1 + step3);

        // Stage hi (dist 2): hoisted tw[0] across (0,2) and (1,3) -> 11/16 YMMs!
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

        // Stage lo half 0: tw[1] on (0,1), then store (a0, a1) immediately to free 4 YMMs!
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

        // Stage lo half 1: tw[2] on (2,3)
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
                                            const Tower16Twiddle tw3[3],
                                            size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    size_t rem = len;
    while (rem >= 32u) {
        const Tower16Twiddle* tw = tw3;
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
                                                              const Tower16Twiddle tw3[3],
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
                                                   const Tower16Twiddle tw3[3],
                                                   uint8_t row_mask,
                                                   size_t len) noexcept {
    const size_t step2 = step * 2u;
    const size_t step3 = step * 3u;
    size_t rem = len;
    while (rem >= 32u) {
        const Tower16Twiddle* tw = tw3;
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
        Tower16Twiddle tw3[3] = {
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
            const LinTw32 ltw = loc_make_lin_tw32(tw);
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
                                                          Tower16Twiddle tw,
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
    const Tower16Twiddle tw = loc_make_tw16(c);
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
                                                    const LinTw32* tw,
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
    const LinTw32 tw = loc_make_lin_tw32(c);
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
            const Tower16Twiddle tw3[3] = {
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
            const Tower16Twiddle tw3[3] = {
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
            const Tower16Twiddle tw3[3] = {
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
            const Tower16Twiddle tw3[3] = {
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
                        const Tower16Twiddle tw3[3] = {loc_make_tw16(w), loc_make_tw16(w_lo0), loc_make_tw16(w_lo1)};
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
                            const Tower16Twiddle tw3[3] = {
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
// AVX2+GFNI Kernel Table
// ============================================================================

const KernelTable kAvx2GfniKernelTable{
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
};

}  // namespace

namespace detail {

const KernelTable& get_kernels_avx2_gfni() noexcept {
    return kAvx2GfniKernelTable;
}

}  // namespace detail

}  // namespace serval
