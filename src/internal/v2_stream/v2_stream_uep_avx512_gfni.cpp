// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// AVX-512+GFNI v2_stream UEP compute leaves:
//   - Retimed 4-Vec (256 B) SR4 & 2-Vec (128 B) SR6 self-reciprocal RS parity kernels
//     (Correspondence with Jeff Reid <jeffareid@jeffareid.net>)
//   - Strided planar GF(2^32) 1-Dst UEP dot-product kernel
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
        if (hi) a ^= 0x1Du;
        b = static_cast<uint8_t>(b >> 1u);
    }
    return p;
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

struct AlphaTables {
    uint64_t mul_mat[256]{};
    uint8_t a20[256]{};
    uint8_t a6c[256]{};
};

consteval AlphaTables make_alpha_tables_ce() noexcept {
    AlphaTables t{};
    const uint8_t alpha2 = gf8_mul_ce(0x20u, 0x20u);
    for (uint32_t c = 0u; c < 256u; ++c) {
        const uint8_t b = static_cast<uint8_t>(c);
        t.mul_mat[c] = gf8_mul_mat_ce(b);
        t.a20[c] = gf8_mul_ce(b, 0x20u);
        t.a6c[c] = gf8_mul_ce(b, alpha2);
    }
    return t;
}

static_assert(gf8_mul_ce(0x20u, 0x20u) == 0x74u);

static constexpr AlphaTables kAlpha = make_alpha_tables_ce();

static CHEETAH_FORCE_INLINE __m512i bcast_mat512(uint8_t c) noexcept {
    return _mm512_set1_epi64(static_cast<long long>(kAlpha.mul_mat[c]));
}

static CHEETAH_FORCE_INLINE __m512i gfmul512(__m512i a, __m512i m) noexcept {
    return _mm512_gf2p8affine_epi64_epi8(a, m, 0);
}

static inline uint16_t avx512_gfni_gf16_mul_beta(uint16_t x) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t lo = kAlpha.a6c[x1];
    const uint8_t hi = kAlpha.a20[static_cast<uint8_t>(x0 ^ x1)];
    return static_cast<uint16_t>(lo) | static_cast<uint16_t>(static_cast<uint16_t>(hi) << 8u);
}

struct Tw32Entry {
    uint8_t k[9]{};
};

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

static inline __m512i avx512_gfni_zmm_xor3(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi64(a, b, c, 0x96);
}

static inline __mmask64 avx512_gfni_tail_mask(size_t rem) noexcept {
    return (rem >= 64u) ? static_cast<__mmask64>(~uint64_t{0u})
                        : static_cast<__mmask64>((uint64_t{1u} << rem) - 1u);
}

}  // namespace

namespace serval::v2::stream {

// Clean-room software-pipelined (retimed) vpternlogq LFSR feedback + static mod-4 / mod-6
// unrolled register rotation (4-Vec 256 B on SR4, 2-Vec 128 B on SR6, 0 shift moves in
// unrolled loop, 4-cycle feedback loop, 0 ZMM/YMM/XMM stack spills):
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>

static CHEETAH_FORCE_INLINE void sr4_step_1zmm(
    __m512i& r0, __m512i& r1, __m512i& r2, __m512i& f,
    __m512i d_next, __m512i m38, __m512i mCF) noexcept {
    const __m512i a = gfmul512(f, m38);
    const __m512i b = gfmul512(f, mCF);
    r2 = avx512_gfni_zmm_xor3(r2, a, d_next);
    r1 = _mm512_xor_si512(r1, b);
    r0 = _mm512_xor_si512(r0, a);
}

static CHEETAH_FORCE_INLINE void sr4_step_2zmm(
    __m512i& r0a, __m512i& r1a, __m512i& r2a, __m512i& fa,
    __m512i& r0b, __m512i& r1b, __m512i& r2b, __m512i& fb,
    const uint8_t* sp_next, __m512i m38, __m512i mCF) noexcept {
    const __m512i da = _mm512_loadu_si512(sp_next);
    const __m512i db = _mm512_loadu_si512(sp_next + 64u);
    const __m512i aa = gfmul512(fa, m38);
    const __m512i ab = gfmul512(fb, m38);
    const __m512i ba = gfmul512(fa, mCF);
    const __m512i bb = gfmul512(fb, mCF);
    r2a = avx512_gfni_zmm_xor3(r2a, aa, da);
    r2b = avx512_gfni_zmm_xor3(r2b, ab, db);
    r1a = _mm512_xor_si512(r1a, ba);
    r1b = _mm512_xor_si512(r1b, bb);
    r0a = _mm512_xor_si512(r0a, aa);
    r0b = _mm512_xor_si512(r0b, ab);
#if defined(__GNUC__) && !defined(__clang__)
    asm("" : "+v"(r0a), "+v"(r1a), "+v"(r2a), "+v"(r0b), "+v"(r1b), "+v"(r2b));
#endif
}

static CHEETAH_FORCE_INLINE void sr4_step_4zmm(
    __m512i& r0a, __m512i& r1a, __m512i& r2a, __m512i& fa,
    __m512i& r0b, __m512i& r1b, __m512i& r2b, __m512i& fb,
    __m512i& r0c, __m512i& r1c, __m512i& r2c, __m512i& fc,
    __m512i& r0d, __m512i& r1d, __m512i& r2d, __m512i& fd,
    const uint8_t* sp_next, __m512i m38, __m512i mCF) noexcept {
    sr4_step_2zmm(r0a, r1a, r2a, fa, r0b, r1b, r2b, fb, sp_next, m38, mCF);
    sr4_step_2zmm(r0c, r1c, r2c, fc, r0d, r1d, r2d, fd, sp_next + 128u, m38, mCF);
}

void stream_uep_sr4_gf8_avx512_gfni(uint8_t* sr_cache, size_t slot_stride,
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

    const __m512i m38 = bcast_mat512(0x38u);
    const __m512i mCF = bcast_mat512(0xCFu);
    const uint32_t steps = cnt - 1u;
    size_t off = 0u;

    for (; off + 256u <= coded_bytes; off += 256u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i s0a = z, s1a = z, s2a = z, s3a = _mm512_loadu_si512(srcs[0] + off);
        __m512i s0b = z, s1b = z, s2b = z, s3b = _mm512_loadu_si512(srcs[0] + off + 64u);
        __m512i s0c = z, s1c = z, s2c = z, s3c = _mm512_loadu_si512(srcs[0] + off + 128u);
        __m512i s0d = z, s1d = z, s2d = z, s3d = _mm512_loadu_si512(srcs[0] + off + 192u);
        uint32_t t = 0u;
        for (; t + 4u <= steps; t += 4u) {
            sr4_step_4zmm(s0a, s1a, s2a, s3a, s0b, s1b, s2b, s3b, s0c, s1c, s2c, s3c, s0d, s1d, s2d, s3d, srcs[t + 1u] + off, m38, mCF);
            sr4_step_4zmm(s3a, s0a, s1a, s2a, s3b, s0b, s1b, s2b, s3c, s0c, s1c, s2c, s3d, s0d, s1d, s2d, srcs[t + 2u] + off, m38, mCF);
            sr4_step_4zmm(s2a, s3a, s0a, s1a, s2b, s3b, s0b, s1b, s2c, s3c, s0c, s1c, s2d, s3d, s0d, s1d, srcs[t + 3u] + off, m38, mCF);
            sr4_step_4zmm(s1a, s2a, s3a, s0a, s1b, s2b, s3b, s0b, s1c, s2c, s3c, s0c, s1d, s2d, s3d, s0d, srcs[t + 4u] + off, m38, mCF);
        }
        for (; t < steps; ++t) {
            sr4_step_4zmm(s0a, s1a, s2a, s3a, s0b, s1b, s2b, s3b, s0c, s1c, s2c, s3c, s0d, s1d, s2d, s3d, srcs[t + 1u] + off, m38, mCF);
            const __m512i na = s3a, nb = s3b, nc = s3c, nd = s3d;
            s3a = s2a; s2a = s1a; s1a = s0a; s0a = na;
            s3b = s2b; s2b = s1b; s1b = s0b; s0b = nb;
            s3c = s2c; s2c = s1c; s1c = s0c; s0c = nc;
            s3d = s2d; s2d = s1d; s1d = s0d; s0d = nd;
        }
        {
            const __m512i aa = gfmul512(s3a, m38), ab = gfmul512(s3b, m38);
            const __m512i ba = gfmul512(s3a, mCF), bb = gfmul512(s3b, mCF);
            _mm512_storeu_si512(p0 + off, s3a);
            _mm512_storeu_si512(p0 + off + 64u, s3b);
            _mm512_storeu_si512(p1 + off, _mm512_xor_si512(s0a, aa));
            _mm512_storeu_si512(p1 + off + 64u, _mm512_xor_si512(s0b, ab));
            _mm512_storeu_si512(p2 + off, _mm512_xor_si512(s1a, ba));
            _mm512_storeu_si512(p2 + off + 64u, _mm512_xor_si512(s1b, bb));
            _mm512_storeu_si512(p3 + off, _mm512_xor_si512(s2a, aa));
            _mm512_storeu_si512(p3 + off + 64u, _mm512_xor_si512(s2b, ab));
        }
        {
            const __m512i ac = gfmul512(s3c, m38), ad = gfmul512(s3d, m38);
            const __m512i bc = gfmul512(s3c, mCF), bd = gfmul512(s3d, mCF);
            _mm512_storeu_si512(p0 + off + 128u, s3c);
            _mm512_storeu_si512(p0 + off + 192u, s3d);
            _mm512_storeu_si512(p1 + off + 128u, _mm512_xor_si512(s0c, ac));
            _mm512_storeu_si512(p1 + off + 192u, _mm512_xor_si512(s0d, ad));
            _mm512_storeu_si512(p2 + off + 128u, _mm512_xor_si512(s1c, bc));
            _mm512_storeu_si512(p2 + off + 192u, _mm512_xor_si512(s1d, bd));
            _mm512_storeu_si512(p3 + off + 128u, _mm512_xor_si512(s2c, ac));
            _mm512_storeu_si512(p3 + off + 192u, _mm512_xor_si512(s2d, ad));
        }
    }

    for (; off + 128u <= coded_bytes; off += 128u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i s0a = z, s1a = z, s2a = z, s3a = _mm512_loadu_si512(srcs[0] + off);
        __m512i s0b = z, s1b = z, s2b = z, s3b = _mm512_loadu_si512(srcs[0] + off + 64u);
        uint32_t t = 0u;
        for (; t + 4u <= steps; t += 4u) {
            sr4_step_2zmm(s0a, s1a, s2a, s3a, s0b, s1b, s2b, s3b, srcs[t + 1u] + off, m38, mCF);
            sr4_step_2zmm(s3a, s0a, s1a, s2a, s3b, s0b, s1b, s2b, srcs[t + 2u] + off, m38, mCF);
            sr4_step_2zmm(s2a, s3a, s0a, s1a, s2b, s3b, s0b, s1b, srcs[t + 3u] + off, m38, mCF);
            sr4_step_2zmm(s1a, s2a, s3a, s0a, s1b, s2b, s3b, s0b, srcs[t + 4u] + off, m38, mCF);
        }
        for (; t < steps; ++t) {
            sr4_step_2zmm(s0a, s1a, s2a, s3a, s0b, s1b, s2b, s3b, srcs[t + 1u] + off, m38, mCF);
            const __m512i nr0a = s3a, nr0b = s3b;
            s3a = s2a; s2a = s1a; s1a = s0a; s0a = nr0a;
            s3b = s2b; s2b = s1b; s1b = s0b; s0b = nr0b;
        }
        const __m512i aa = gfmul512(s3a, m38), ab = gfmul512(s3b, m38);
        const __m512i ba = gfmul512(s3a, mCF), bb = gfmul512(s3b, mCF);
        _mm512_storeu_si512(p0 + off, s3a);
        _mm512_storeu_si512(p0 + off + 64u, s3b);
        _mm512_storeu_si512(p1 + off, _mm512_xor_si512(s0a, aa));
        _mm512_storeu_si512(p1 + off + 64u, _mm512_xor_si512(s0b, ab));
        _mm512_storeu_si512(p2 + off, _mm512_xor_si512(s1a, ba));
        _mm512_storeu_si512(p2 + off + 64u, _mm512_xor_si512(s1b, bb));
        _mm512_storeu_si512(p3 + off, _mm512_xor_si512(s2a, aa));
        _mm512_storeu_si512(p3 + off + 64u, _mm512_xor_si512(s2b, ab));
    }

    if (off + 64u <= coded_bytes) {
        const __m512i z = _mm512_setzero_si512();
        __m512i s0 = z, s1 = z, s2 = z, s3 = _mm512_loadu_si512(srcs[0] + off);
        for (uint32_t t = 0u; t < steps; ++t) {
            sr4_step_1zmm(s0, s1, s2, s3, _mm512_loadu_si512(srcs[t + 1u] + off), m38, mCF);
            const __m512i nr0 = s3;
            s3 = s2; s2 = s1; s1 = s0; s0 = nr0;
        }
        const __m512i a = gfmul512(s3, m38), b = gfmul512(s3, mCF);
        _mm512_storeu_si512(p0 + off, s3);
        _mm512_storeu_si512(p1 + off, _mm512_xor_si512(s0, a));
        _mm512_storeu_si512(p2 + off, _mm512_xor_si512(s1, b));
        _mm512_storeu_si512(p3 + off, _mm512_xor_si512(s2, a));
        off += 64u;
    }

    if (off < coded_bytes) {
        const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
        const __m512i z = _mm512_setzero_si512();
        __m512i s0 = z, s1 = z, s2 = z, s3 = _mm512_maskz_loadu_epi8(mk, srcs[0] + off);
        for (uint32_t t = 0u; t < steps; ++t) {
            sr4_step_1zmm(s0, s1, s2, s3, _mm512_maskz_loadu_epi8(mk, srcs[t + 1u] + off), m38, mCF);
            const __m512i nr0 = s3;
            s3 = s2; s2 = s1; s1 = s0; s0 = nr0;
        }
        const __m512i a = gfmul512(s3, m38), b = gfmul512(s3, mCF);
        _mm512_mask_storeu_epi8(p0 + off, mk, s3);
        _mm512_mask_storeu_epi8(p1 + off, mk, _mm512_xor_si512(s0, a));
        _mm512_mask_storeu_epi8(p2 + off, mk, _mm512_xor_si512(s1, b));
        _mm512_mask_storeu_epi8(p3 + off, mk, _mm512_xor_si512(s2, a));
    }
}

static CHEETAH_FORCE_INLINE void sr6_step_1zmm(
    __m512i& r0, __m512i& r1, __m512i& r2, __m512i& r3, __m512i& r4, __m512i& f,
    __m512i d_next, __m512i m25, __m512i m6C, __m512i m8E) noexcept {
    const __m512i a = gfmul512(f, m25);
    const __m512i b = gfmul512(f, m6C);
    const __m512i c = gfmul512(f, m8E);
    r4 = avx512_gfni_zmm_xor3(r4, a, d_next);
    r3 = _mm512_xor_si512(r3, b);
    r2 = _mm512_xor_si512(r2, c);
    r1 = _mm512_xor_si512(r1, b);
    r0 = _mm512_xor_si512(r0, a);
}

static CHEETAH_FORCE_INLINE void sr6_step_2zmm(
    __m512i& r0a, __m512i& r1a, __m512i& r2a, __m512i& r3a, __m512i& r4a, __m512i& fa,
    __m512i& r0b, __m512i& r1b, __m512i& r2b, __m512i& r3b, __m512i& r4b, __m512i& fb,
    const uint8_t* sp_next, __m512i m25, __m512i m6C, __m512i m8E) noexcept {
    const __m512i da = _mm512_loadu_si512(sp_next);
    const __m512i db = _mm512_loadu_si512(sp_next + 64u);
    const __m512i aa = gfmul512(fa, m25);
    const __m512i ab = gfmul512(fb, m25);
    const __m512i ba = gfmul512(fa, m6C);
    const __m512i bb = gfmul512(fb, m6C);
    const __m512i ca = gfmul512(fa, m8E);
    const __m512i cb = gfmul512(fb, m8E);
    r4a = avx512_gfni_zmm_xor3(r4a, aa, da);
    r4b = avx512_gfni_zmm_xor3(r4b, ab, db);
    r3a = _mm512_xor_si512(r3a, ba);
    r3b = _mm512_xor_si512(r3b, bb);
    r2a = _mm512_xor_si512(r2a, ca);
    r2b = _mm512_xor_si512(r2b, cb);
    r1a = _mm512_xor_si512(r1a, ba);
    r1b = _mm512_xor_si512(r1b, bb);
    r0a = _mm512_xor_si512(r0a, aa);
    r0b = _mm512_xor_si512(r0b, ab);
#if defined(__GNUC__) && !defined(__clang__)
    asm("" : "+v"(r0a), "+v"(r1a), "+v"(r2a), "+v"(r3a), "+v"(r4a),
               "+v"(r0b), "+v"(r1b), "+v"(r2b), "+v"(r3b), "+v"(r4b));
#endif
}

void stream_uep_sr6_gf8_avx512_gfni(uint8_t* sr_cache, size_t slot_stride,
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

    const __m512i m25 = bcast_mat512(0x25u);
    const __m512i m6C = bcast_mat512(0x6Cu);
    const __m512i m8E = bcast_mat512(0x8Eu);
    const uint32_t steps = cnt - 1u;
    size_t off = 0u;

    for (; off + 128u <= coded_bytes; off += 128u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i s0a = z, s1a = z, s2a = z, s3a = z, s4a = z, s5a = _mm512_loadu_si512(srcs[0] + off);
        __m512i s0b = z, s1b = z, s2b = z, s3b = z, s4b = z, s5b = _mm512_loadu_si512(srcs[0] + off + 64u);
        uint32_t t = 0u;
        for (; t + 6u <= steps; t += 6u) {
            sr6_step_2zmm(s0a, s1a, s2a, s3a, s4a, s5a, s0b, s1b, s2b, s3b, s4b, s5b, srcs[t + 1u] + off, m25, m6C, m8E);
            sr6_step_2zmm(s5a, s0a, s1a, s2a, s3a, s4a, s5b, s0b, s1b, s2b, s3b, s4b, srcs[t + 2u] + off, m25, m6C, m8E);
            sr6_step_2zmm(s4a, s5a, s0a, s1a, s2a, s3a, s4b, s5b, s0b, s1b, s2b, s3b, srcs[t + 3u] + off, m25, m6C, m8E);
            sr6_step_2zmm(s3a, s4a, s5a, s0a, s1a, s2a, s3b, s4b, s5b, s0b, s1b, s2b, srcs[t + 4u] + off, m25, m6C, m8E);
            sr6_step_2zmm(s2a, s3a, s4a, s5a, s0a, s1a, s2b, s3b, s4b, s5b, s0b, s1b, srcs[t + 5u] + off, m25, m6C, m8E);
            sr6_step_2zmm(s1a, s2a, s3a, s4a, s5a, s0a, s1b, s2b, s3b, s4b, s5b, s0b, srcs[t + 6u] + off, m25, m6C, m8E);
        }
        for (; t < steps; ++t) {
            sr6_step_2zmm(s0a, s1a, s2a, s3a, s4a, s5a, s0b, s1b, s2b, s3b, s4b, s5b, srcs[t + 1u] + off, m25, m6C, m8E);
            const __m512i nr0a = s5a, nr0b = s5b;
            s5a = s4a; s4a = s3a; s3a = s2a; s2a = s1a; s1a = s0a; s0a = nr0a;
            s5b = s4b; s4b = s3b; s3b = s2b; s2b = s1b; s1b = s0b; s0b = nr0b;
        }
        const __m512i aa = gfmul512(s5a, m25), ab = gfmul512(s5b, m25);
        const __m512i ba = gfmul512(s5a, m6C), bb = gfmul512(s5b, m6C);
        const __m512i ca = gfmul512(s5a, m8E), cb = gfmul512(s5b, m8E);
        _mm512_storeu_si512(p0 + off, s5a);
        _mm512_storeu_si512(p0 + off + 64u, s5b);
        _mm512_storeu_si512(p1 + off, _mm512_xor_si512(s0a, aa));
        _mm512_storeu_si512(p1 + off + 64u, _mm512_xor_si512(s0b, ab));
        _mm512_storeu_si512(p2 + off, _mm512_xor_si512(s1a, ba));
        _mm512_storeu_si512(p2 + off + 64u, _mm512_xor_si512(s1b, bb));
        _mm512_storeu_si512(p3 + off, _mm512_xor_si512(s2a, ca));
        _mm512_storeu_si512(p3 + off + 64u, _mm512_xor_si512(s2b, cb));
        _mm512_storeu_si512(p4 + off, _mm512_xor_si512(s3a, ba));
        _mm512_storeu_si512(p4 + off + 64u, _mm512_xor_si512(s3b, bb));
        _mm512_storeu_si512(p5 + off, _mm512_xor_si512(s4a, aa));
        _mm512_storeu_si512(p5 + off + 64u, _mm512_xor_si512(s4b, ab));
    }

    if (off + 64u <= coded_bytes) {
        const __m512i z = _mm512_setzero_si512();
        __m512i s0 = z, s1 = z, s2 = z, s3 = z, s4 = z, s5 = _mm512_loadu_si512(srcs[0] + off);
        for (uint32_t t = 0u; t < steps; ++t) {
            sr6_step_1zmm(s0, s1, s2, s3, s4, s5, _mm512_loadu_si512(srcs[t + 1u] + off), m25, m6C, m8E);
            const __m512i nr0 = s5;
            s5 = s4; s4 = s3; s3 = s2; s2 = s1; s1 = s0; s0 = nr0;
        }
        const __m512i a = gfmul512(s5, m25), b = gfmul512(s5, m6C), c = gfmul512(s5, m8E);
        _mm512_storeu_si512(p0 + off, s5);
        _mm512_storeu_si512(p1 + off, _mm512_xor_si512(s0, a));
        _mm512_storeu_si512(p2 + off, _mm512_xor_si512(s1, b));
        _mm512_storeu_si512(p3 + off, _mm512_xor_si512(s2, c));
        _mm512_storeu_si512(p4 + off, _mm512_xor_si512(s3, b));
        _mm512_storeu_si512(p5 + off, _mm512_xor_si512(s4, a));
        off += 64u;
    }

    if (off < coded_bytes) {
        const __mmask64 mk = avx512_gfni_tail_mask(coded_bytes - off);
        const __m512i z = _mm512_setzero_si512();
        __m512i s0 = z, s1 = z, s2 = z, s3 = z, s4 = z, s5 = _mm512_maskz_loadu_epi8(mk, srcs[0] + off);
        for (uint32_t t = 0u; t < steps; ++t) {
            sr6_step_1zmm(s0, s1, s2, s3, s4, s5, _mm512_maskz_loadu_epi8(mk, srcs[t + 1u] + off), m25, m6C, m8E);
            const __m512i nr0 = s5;
            s5 = s4; s4 = s3; s3 = s2; s2 = s1; s1 = s0; s0 = nr0;
        }
        const __m512i a = gfmul512(s5, m25), b = gfmul512(s5, m6C), c = gfmul512(s5, m8E);
        _mm512_mask_storeu_epi8(p0 + off, mk, s5);
        _mm512_mask_storeu_epi8(p1 + off, mk, _mm512_xor_si512(s0, a));
        _mm512_mask_storeu_epi8(p2 + off, mk, _mm512_xor_si512(s1, b));
        _mm512_mask_storeu_epi8(p3 + off, mk, _mm512_xor_si512(s2, c));
        _mm512_mask_storeu_epi8(p4 + off, mk, _mm512_xor_si512(s3, b));
        _mm512_mask_storeu_epi8(p5 + off, mk, _mm512_xor_si512(s4, a));
    }
}

void stream_uep_dot_gf32_1dst_avx512_gfni(uint8_t* dst,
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
                    stream_uep_dot_gf32_1dst_avx512_gfni(dst, &self_src, &dst_c, 1u, plane_stride, q_simd, false);
                }
                accumulate = true;
            }
        }
    }

    const bool skip_dst = (cnt > 1u);
    Tw32Entry tw_buf[32];
    uint32_t chunk_c[32];
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t n = (cnt - base > 32u) ? 32u : (cnt - base);
        const bool acc_chunk = accumulate || (base > 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t c = (skip_dst && srcs[base + i] == dst) ? 0u : coeffs[base + i];
            chunk_c[i] = c;
            if (c != 0u) tw_buf[i] = avx512_gfni_make_tw32(c);
        }

        size_t off = 0u;
        for (; off + 128u <= q_simd; off += 128u) {
            const __m512i z = _mm512_setzero_si512();
            __m512i p0a = z, p1a = z, q0a = z, q1a = z, r0a = z, r1a = z;
            __m512i p0b = z, p1b = z, q0b = z, q1b = z, r0b = z, r1b = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                {
                    const __m512i v0 = _mm512_loadu_si512(sp);
                    const __m512i v2 = _mm512_loadu_si512(sp + ps);
                    const __m512i v1 = _mm512_loadu_si512(sp + ps2);
                    const __m512i v3 = _mm512_loadu_si512(sp + ps3);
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
                    const __m512i v2 = _mm512_loadu_si512(sp + ps + 64u);
                    const __m512i v1 = _mm512_loadu_si512(sp + ps2 + 64u);
                    const __m512i v3 = _mm512_loadu_si512(sp + ps3 + 64u);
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
            uint8_t* d_cur = dst + off;
#if defined(__GNUC__) && !defined(__clang__)
            asm volatile("" : "+r"(d_cur), "+v"(p0a), "+v"(p0b));
#endif
            if (acc_chunk) {
                _mm512_storeu_si512(d_cur, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur), p0a, q0a));
                _mm512_storeu_si512(d_cur + ps, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps), p0a, r0a));
                _mm512_storeu_si512(d_cur + ps2, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps2), p1a, q1a));
                _mm512_storeu_si512(d_cur + ps3, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps3), p1a, r1a));

                _mm512_storeu_si512(d_cur + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + 64u), p0b, q0b));
                _mm512_storeu_si512(d_cur + ps + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps + 64u), p0b, r0b));
                _mm512_storeu_si512(d_cur + ps2 + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps2 + 64u), p1b, q1b));
                _mm512_storeu_si512(d_cur + ps3 + 64u, avx512_gfni_zmm_xor3(_mm512_loadu_si512(d_cur + ps3 + 64u), p1b, r1b));
            } else {
                _mm512_storeu_si512(dst + off, _mm512_xor_si512(p0a, q0a));
                _mm512_storeu_si512(dst + ps + off, _mm512_xor_si512(p0a, r0a));
                _mm512_storeu_si512(dst + ps2 + off, _mm512_xor_si512(p1a, q1a));
                _mm512_storeu_si512(dst + ps3 + off, _mm512_xor_si512(p1a, r1a));

                _mm512_storeu_si512(dst + off + 64u, _mm512_xor_si512(p0b, q0b));
                _mm512_storeu_si512(dst + ps + off + 64u, _mm512_xor_si512(p0b, r0b));
                _mm512_storeu_si512(dst + ps2 + off + 64u, _mm512_xor_si512(p1b, q1b));
                _mm512_storeu_si512(dst + ps3 + off + 64u, _mm512_xor_si512(p1b, r1b));
            }
        }

#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(off));
#endif
        if (off + 64u <= q_simd) {
            const __m512i z = _mm512_setzero_si512();
            __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_loadu_si512(sp);
                const __m512i v2 = _mm512_loadu_si512(sp + ps);
                const __m512i v1 = _mm512_loadu_si512(sp + ps2);
                const __m512i v3 = _mm512_loadu_si512(sp + ps3);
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
                _mm512_storeu_si512(dst + ps + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + ps + off), p0, r0));
                _mm512_storeu_si512(dst + ps2 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + ps2 + off), p1, q1));
                _mm512_storeu_si512(dst + ps3 + off, avx512_gfni_zmm_xor3(_mm512_loadu_si512(dst + ps3 + off), p1, r1));
            } else {
                _mm512_storeu_si512(dst + off, _mm512_xor_si512(p0, q0));
                _mm512_storeu_si512(dst + ps + off, _mm512_xor_si512(p0, r0));
                _mm512_storeu_si512(dst + ps2 + off, _mm512_xor_si512(p1, q1));
                _mm512_storeu_si512(dst + ps3 + off, _mm512_xor_si512(p1, r1));
            }
            off += 64u;
        }

#if defined(__GNUC__) && !defined(__clang__)
        asm volatile("" : "+r"(off));
#endif
        if (off < q_simd) {
            const __mmask64 mk = avx512_gfni_tail_mask(q_simd - off);
            const __m512i z = _mm512_setzero_si512();
            __m512i p0 = z, p1 = z, q0 = z, q1 = z, r0 = z, r1 = z;
            for (uint32_t i = 0u; i < n; ++i) {
                if (chunk_c[i] == 0u) continue;
                const uint8_t* const sp = srcs[base + i] + off;
                const Tw32Entry& tw = tw_buf[i];
                const __m512i v0 = _mm512_maskz_loadu_epi8(mk, sp);
                const __m512i v2 = _mm512_maskz_loadu_epi8(mk, sp + ps);
                const __m512i v1 = _mm512_maskz_loadu_epi8(mk, sp + ps2);
                const __m512i v3 = _mm512_maskz_loadu_epi8(mk, sp + ps3);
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
                _mm512_mask_storeu_epi8(dst + ps + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + ps + off), p0, r0));
                _mm512_mask_storeu_epi8(dst + ps2 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + ps2 + off), p1, q1));
                _mm512_mask_storeu_epi8(dst + ps3 + off, mk, avx512_gfni_zmm_xor3(_mm512_maskz_loadu_epi8(mk, dst + ps3 + off), p1, r1));
            } else {
                _mm512_mask_storeu_epi8(dst + off, mk, _mm512_xor_si512(p0, q0));
                _mm512_mask_storeu_epi8(dst + ps + off, mk, _mm512_xor_si512(p0, r0));
                _mm512_mask_storeu_epi8(dst + ps2 + off, mk, _mm512_xor_si512(p1, q1));
                _mm512_mask_storeu_epi8(dst + ps3 + off, mk, _mm512_xor_si512(p1, r1));
            }
        }
    }
}

}  // namespace serval::v2::stream

#endif
