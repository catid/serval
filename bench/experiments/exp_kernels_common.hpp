#pragma once

// Shared templated SIMD kernel engine for exp_kernels_avx2.cpp and exp_kernels_gfni.cpp.
// ALWAYS included inside an anonymous namespace in each ISA TU so ZERO weak COMDAT
// symbols can ever leak across ISA boundaries!

#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace exp_kernels_detail {

using namespace exp_tower;
using exp_kernels::ConstPlaneSlab;
using exp_kernels::Isa;
using exp_kernels::KernelTable;
using exp_kernels::PlaneSlab;

// Determine exact stage subfield tier:
//   0 -> pure GF(2^8) (all twiddles in stage have upper 24 bits == 0)
//   1 -> pure GF(2^16) (all twiddles in stage have upper 16 bits == 0)
//   2 -> full GF(2^32)
inline int stage_tier(uint32_t st, uint32_t log_n, uint32_t shift, const GF16Tables& t) noexcept {
    uint32_t mask = t.eval_s_j(st, shift);
    for (uint32_t bit = st + 1u; bit < log_n; ++bit) {
        mask |= t.s_basis[st][bit];
    }
    if ((mask >> 8) == 0u) return 0;
    if ((mask >> 16) == 0u) return 1;
    return 2;
}

inline size_t choose_slab_bytes(uint32_t N, uint32_t planes) noexcept {
    // Keep active transform working set warm in L2 (<= 512 KB, 1 MB L2/core on Zen 5)
    // and minimum 64B (2 YMM) unless N is huge (65536 -> 32B or 64B).
    const size_t target = 384u * 1024u;
    const size_t denom = static_cast<size_t>(N) * static_cast<size_t>(planes);
    if (denom == 0) return 512u;
    size_t slab = target / denom;
    slab = (slab / 32u) * 32u;
    if (slab < 64u) slab = (N >= 65536u && planes >= 4u) ? 32u : 64u;
    if (slab > 512u) slab = 512u;
    return slab;
}

// Pre-folded GF(2^16) twiddle (k0=w0, k1=alpha*w1, k2=w0^w1)
struct Fold16 {
    uint8_t k0, k1, k2;
    uint8_t is_subfield;  // w1 == 0
    uint8_t is_zero;
    uint8_t is_one;
};

inline Fold16 make_fold16(uint16_t w) noexcept {
    const uint8_t w0 = gf16_lo(w);
    const uint8_t w1 = gf16_hi(w);
    return Fold16{
        w0,
        kGF8.mul_alpha[w1],
        static_cast<uint8_t>(w0 ^ w1),
        static_cast<uint8_t>(w1 == 0),
        static_cast<uint8_t>(w == 0),
        static_cast<uint8_t>(w == 1),
    };
}

struct Fold32 {
    Fold16 f0;  // K0 = w0
    Fold16 f1;  // K1 = beta * w1
    Fold16 f2;  // K2 = w0 ^ w1
    uint8_t is_zero;
    uint8_t is_one;
};

inline Fold32 make_fold32(uint32_t w) noexcept {
    const uint16_t w0 = gf32_lo(w);
    const uint16_t w1 = gf32_hi(w);
    return Fold32{
        make_fold16(w0),
        make_fold16(gf16_mul_beta(w1)),
        make_fold16(static_cast<uint16_t>(w0 ^ w1)),
        static_cast<uint8_t>(w == 0),
        static_cast<uint8_t>(w == 1),
    };
}

template <typename Ops>
struct SimdKernels {
    // ------------------------------------------------------------------------
    // Basic vector helpers
    // ------------------------------------------------------------------------
    static inline void xor_buf(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
        size_t i = 0;
        for (; i + 64 <= n; i += 64) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32));
            __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(a0, b0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32), _mm256_xor_si256(a1, b1));
        }
        for (; i + 32 <= n; i += 32) {
            __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(a, b));
        }
        for (; i < n; ++i) dst[i] ^= src[i];
    }

    static inline void gf16_mul_vec(const Fold16& f, __m256i a0, __m256i a1,
                                    __m256i& r0, __m256i& r1) noexcept {
        if (f.is_zero) {
            r0 = _mm256_setzero_si256();
            r1 = _mm256_setzero_si256();
            return;
        }
        if (f.is_one) {
            r0 = a0;
            r1 = a1;
            return;
        }
        if (f.is_subfield) {
            r0 = Ops::mul8(a0, f.k0);
            r1 = Ops::mul8(a1, f.k0);
            return;
        }
        const __m256i p0 = Ops::mul8(a0, f.k0);
        const __m256i p1 = Ops::mul8(a1, f.k1);
        const __m256i p2 = Ops::mul8(_mm256_xor_si256(a0, a1), f.k2);
        r0 = _mm256_xor_si256(p0, p1);
        r1 = _mm256_xor_si256(p0, p2);
    }

    static inline void gf16_mul_add_vec(const Fold16& f, __m256i& d0, __m256i& d1,
                                        __m256i a0, __m256i a1) noexcept {
        if (f.is_zero) return;
        if (f.is_one) {
            d0 = _mm256_xor_si256(d0, a0);
            d1 = _mm256_xor_si256(d1, a1);
            return;
        }
        if (f.is_subfield) {
            d0 = _mm256_xor_si256(d0, Ops::mul8(a0, f.k0));
            d1 = _mm256_xor_si256(d1, Ops::mul8(a1, f.k0));
            return;
        }
        // Accumulate p0 immediately so p0 dies before p1/p2 (saves 1 YMM register!)
        const __m256i p0 = Ops::mul8(a0, f.k0);
        d0 = _mm256_xor_si256(d0, p0);
        d1 = _mm256_xor_si256(d1, p0);
        const __m256i p1 = Ops::mul8(a1, f.k1);
        d0 = _mm256_xor_si256(d0, p1);
        const __m256i p2 = Ops::mul8(_mm256_xor_si256(a0, a1), f.k2);
        d1 = _mm256_xor_si256(d1, p2);
    }

    static void scale_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t n) noexcept {
        if (c == 0) { std::memset(dst, 0, n); return; }
        if (c == 1) { if (dst != src) std::memcpy(dst, src, n); return; }
        const auto prep = Ops::prep8(c);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), Ops::mul8_prep(v, prep));
        }
        for (; i < n; ++i) dst[i] = gf8_mul(src[i], c);
    }

    static void mul_add_gf8(uint8_t* dst, const uint8_t* src, uint8_t c, size_t n) noexcept {
        if (c == 0) return;
        if (c == 1) { xor_buf(dst, src, n); return; }
        const auto prep = Ops::prep8(c);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
            __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_xor_si256(d, Ops::mul8_prep(s, prep)));
        }
        for (; i < n; ++i) dst[i] ^= gf8_mul(src[i], c);
    }

    static void scale_gf16(uint8_t* d0, uint8_t* d1, const uint8_t* s0, const uint8_t* s1,
                           uint16_t c, size_t n) noexcept {
        if (c == 0) { std::memset(d0, 0, n); std::memset(d1, 0, n); return; }
        if (c == 1) {
            if (d0 != s0) std::memcpy(d0, s0, n);
            if (d1 != s1) std::memcpy(d1, s1, n);
            return;
        }
        if (gf16_hi(c) == 0) {
            scale_gf8(d0, s0, gf16_lo(c), n);
            scale_gf8(d1, s1, gf16_lo(c), n);
            return;
        }
        const Fold16 f = make_fold16(c);
        const auto pk0 = Ops::prep8(f.k0);
        const auto pk1 = Ops::prep8(f.k1);
        const auto pk2 = Ops::prep8(f.k2);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
            const __m256i p0 = Ops::mul8_prep(a0, pk0);
            const __m256i p1 = Ops::mul8_prep(a1, pk1);
            const __m256i p2 = Ops::mul8_prep(_mm256_xor_si256(a0, a1), pk2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_xor_si256(p0, p1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_xor_si256(p0, p2));
        }
        for (; i < n; ++i) {
            const uint16_t p = gf16_mul(gf16_pack(s0[i], s1[i]), c);
            d0[i] = gf16_lo(p);
            d1[i] = gf16_hi(p);
        }
    }

    static void mul_add_gf16(uint8_t* d0, uint8_t* d1, const uint8_t* s0, const uint8_t* s1,
                             uint16_t c, size_t n) noexcept {
        if (c == 0) return;
        if (c == 1) { xor_buf(d0, s0, n); xor_buf(d1, s1, n); return; }
        if (gf16_hi(c) == 0) {
            mul_add_gf8(d0, s0, gf16_lo(c), n);
            mul_add_gf8(d1, s1, gf16_lo(c), n);
            return;
        }
        const Fold16 f = make_fold16(c);
        const auto pk0 = Ops::prep8(f.k0);
        const auto pk1 = Ops::prep8(f.k1);
        const auto pk2 = Ops::prep8(f.k2);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));
            __m256i o0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i));
            __m256i o1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i));
            const __m256i p0 = Ops::mul8_prep(a0, pk0);
            o0 = _mm256_xor_si256(o0, p0);
            o1 = _mm256_xor_si256(o1, p0);
            o0 = _mm256_xor_si256(o0, Ops::mul8_prep(a1, pk1));
            o1 = _mm256_xor_si256(o1, Ops::mul8_prep(_mm256_xor_si256(a0, a1), pk2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), o0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), o1);
        }
        for (; i < n; ++i) {
            const uint16_t p = gf16_mul(gf16_pack(s0[i], s1[i]), c);
            d0[i] ^= gf16_lo(p);
            d1[i] ^= gf16_hi(p);
        }
    }

    static void scale_gf32(uint8_t* const d[4], const uint8_t* const s[4],
                           uint32_t c, size_t n) noexcept {
        if (c == 0) { for (int q = 0; q < 4; ++q) std::memset(d[q], 0, n); return; }
        if (c == 1) { for (int q = 0; q < 4; ++q) if (d[q] != s[q]) std::memcpy(d[q], s[q], n); return; }
        if ((c >> 8) == 0u) {
            for (int q = 0; q < 4; ++q) scale_gf8(d[q], s[q], static_cast<uint8_t>(c), n);
            return;
        }
        if ((c >> 16) == 0u) {
            scale_gf16(d[0], d[1], s[0], s[1], static_cast<uint16_t>(c), n);
            scale_gf16(d[2], d[3], s[2], s[3], static_cast<uint16_t>(c), n);
            return;
        }
        const Fold32 f = make_fold32(c);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[0] + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[1] + i));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[2] + i));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[3] + i));
            __m256i P0_0, P0_1, P1_0, P1_1, P2_0, P2_1;
            gf16_mul_vec(f.f0, a0, a1, P0_0, P0_1);
            gf16_mul_vec(f.f1, a2, a3, P1_0, P1_1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[0] + i), _mm256_xor_si256(P0_0, P1_0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[1] + i), _mm256_xor_si256(P0_1, P1_1));
            gf16_mul_vec(f.f2, _mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3), P2_0, P2_1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[2] + i), _mm256_xor_si256(P0_0, P2_0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[3] + i), _mm256_xor_si256(P0_1, P2_1));
        }
        for (; i < n; ++i) {
            const uint32_t a = static_cast<uint32_t>(s[0][i]) | (static_cast<uint32_t>(s[1][i]) << 8) |
                               (static_cast<uint32_t>(s[2][i]) << 16) | (static_cast<uint32_t>(s[3][i]) << 24);
            const uint32_t p = gf32_mul(a, c);
            d[0][i] = static_cast<uint8_t>(p);
            d[1][i] = static_cast<uint8_t>(p >> 8);
            d[2][i] = static_cast<uint8_t>(p >> 16);
            d[3][i] = static_cast<uint8_t>(p >> 24);
        }
    }

    static void mul_add_gf32(uint8_t* const d[4], const uint8_t* const s[4],
                             uint32_t c, size_t n) noexcept {
        if (c == 0) return;
        if (c == 1) { for (int q = 0; q < 4; ++q) xor_buf(d[q], s[q], n); return; }
        if ((c >> 8) == 0u) {
            for (int q = 0; q < 4; ++q) mul_add_gf8(d[q], s[q], static_cast<uint8_t>(c), n);
            return;
        }
        if ((c >> 16) == 0u) {
            mul_add_gf16(d[0], d[1], s[0], s[1], static_cast<uint16_t>(c), n);
            mul_add_gf16(d[2], d[3], s[2], s[3], static_cast<uint16_t>(c), n);
            return;
        }
        const Fold32 f = make_fold32(c);
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[0] + i));
            __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[1] + i));
            __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[2] + i));
            __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s[3] + i));
            __m256i P0_0, P0_1, P1_0, P1_1, P2_0, P2_1;
            gf16_mul_vec(f.f0, a0, a1, P0_0, P0_1);
            gf16_mul_vec(f.f1, a2, a3, P1_0, P1_1);
            __m256i o0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[0] + i));
            __m256i o1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[1] + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[0] + i),
                                _mm256_xor_si256(o0, _mm256_xor_si256(P0_0, P1_0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[1] + i),
                                _mm256_xor_si256(o1, _mm256_xor_si256(P0_1, P1_1)));
            gf16_mul_vec(f.f2, _mm256_xor_si256(a0, a2), _mm256_xor_si256(a1, a3), P2_0, P2_1);
            __m256i o2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[2] + i));
            __m256i o3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[3] + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[2] + i),
                                _mm256_xor_si256(o2, _mm256_xor_si256(P0_0, P2_0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d[3] + i),
                                _mm256_xor_si256(o3, _mm256_xor_si256(P0_1, P2_1)));
        }
        for (; i < n; ++i) {
            const uint32_t a = static_cast<uint32_t>(s[0][i]) | (static_cast<uint32_t>(s[1][i]) << 8) |
                               (static_cast<uint32_t>(s[2][i]) << 16) | (static_cast<uint32_t>(s[3][i]) << 24);
            const uint32_t p = gf32_mul(a, c);
            d[0][i] ^= static_cast<uint8_t>(p);
            d[1][i] ^= static_cast<uint8_t>(p >> 8);
            d[2][i] ^= static_cast<uint8_t>(p >> 16);
            d[3][i] ^= static_cast<uint8_t>(p >> 24);
        }
    }

    // ------------------------------------------------------------------------
    // Register-Tiled Dense/Cauchy Matmul (4 rows/pass in GF16, 8 rows/pass in GF8)
    // ------------------------------------------------------------------------
    static void matmul_gf8(uint8_t* dst_p0, size_t dst_stride, uint32_t num_dst,
                           const uint8_t* src_p0, size_t src_stride, uint32_t num_src,
                           const uint8_t* mat_rm, size_t byte_begin, size_t byte_end,
                           bool accumulate) noexcept {
        constexpr size_t kSlab = 256;
        for (size_t sb = byte_begin; sb < byte_end; sb += kSlab) {
            const size_t se = std::min(sb + kSlab, byte_end);
            const size_t n = se - sb;
            const size_t n_vec = n & ~size_t(31);
            uint32_t r = 0;
            for (; r + 4 <= num_dst; r += 4) {
                uint8_t* d0 = dst_p0 + static_cast<size_t>(r + 0) * dst_stride + sb;
                uint8_t* d1 = dst_p0 + static_cast<size_t>(r + 1) * dst_stride + sb;
                uint8_t* d2 = dst_p0 + static_cast<size_t>(r + 2) * dst_stride + sb;
                uint8_t* d3 = dst_p0 + static_cast<size_t>(r + 3) * dst_stride + sb;
                const uint8_t* m0 = mat_rm + static_cast<size_t>(r + 0) * num_src;
                const uint8_t* m1 = mat_rm + static_cast<size_t>(r + 1) * num_src;
                const uint8_t* m2 = mat_rm + static_cast<size_t>(r + 2) * num_src;
                const uint8_t* m3 = mat_rm + static_cast<size_t>(r + 3) * num_src;
                for (size_t i = 0; i < n_vec; i += 32) {
                    __m256i a0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)) : _mm256_setzero_si256();
                    __m256i a1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)) : _mm256_setzero_si256();
                    __m256i a2 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d2 + i)) : _mm256_setzero_si256();
                    __m256i a3 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d3 + i)) : _mm256_setzero_si256();
                    for (uint32_t c = 0; c < num_src; ++c) {
                        const __m256i sv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(src_p0 + static_cast<size_t>(c) * src_stride + sb + i));
                        if (m0[c]) a0 = _mm256_xor_si256(a0, Ops::mul8(sv, m0[c]));
                        if (m1[c]) a1 = _mm256_xor_si256(a1, Ops::mul8(sv, m1[c]));
                        if (m2[c]) a2 = _mm256_xor_si256(a2, Ops::mul8(sv, m2[c]));
                        if (m3[c]) a3 = _mm256_xor_si256(a3, Ops::mul8(sv, m3[c]));
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), a0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), a1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + i), a2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + i), a3);
                }
                if (n_vec < n) {
                    for (uint32_t rr = 0; rr < 4; ++rr) {
                        uint8_t* dr = dst_p0 + static_cast<size_t>(r + rr) * dst_stride + sb + n_vec;
                        if (!accumulate) std::memset(dr, 0, n - n_vec);
                        for (uint32_t c = 0; c < num_src; ++c) {
                            const uint8_t mv = mat_rm[static_cast<size_t>(r + rr) * num_src + c];
                            if (mv) {
                                const uint8_t* sc = src_p0 + static_cast<size_t>(c) * src_stride + sb + n_vec;
                                for (size_t i = 0; i < n - n_vec; ++i) dr[i] ^= gf8_mul(sc[i], mv);
                            }
                        }
                    }
                }
            }
            for (; r < num_dst; ++r) {
                uint8_t* dr = dst_p0 + static_cast<size_t>(r) * dst_stride + sb;
                if (!accumulate) std::memset(dr, 0, n);
                const uint8_t* mr = mat_rm + static_cast<size_t>(r) * num_src;
                for (uint32_t c = 0; c < num_src; ++c) {
                    if (mr[c]) mul_add_gf8(dr, src_p0 + static_cast<size_t>(c) * src_stride + sb, mr[c], n);
                }
            }
        }
    }

    static void matmul_gf16(PlaneSlab dst, uint32_t num_dst,
                            ConstPlaneSlab src, uint32_t num_src,
                            const uint16_t* mat_rm, size_t byte_begin, size_t byte_end,
                            bool accumulate) noexcept {
        // Register-tile 4 output rows at a time (8 YMM accumulators: 4 rows x 2 planes)
        // inside a 256B L1/L2 column slab so each survivor row is loaded ONCE per 4 output rows!
        constexpr size_t kSlab = 256;
        for (size_t sb = byte_begin; sb < byte_end; sb += kSlab) {
            const size_t se = std::min(sb + kSlab, byte_end);
            const size_t n = se - sb;
            const size_t n_vec = n & ~size_t(31);
            uint32_t r = 0;
            for (; r + 4 <= num_dst; r += 4) {
                uint8_t* d0[4];
                uint8_t* d1[4];
                const uint16_t* m[4];
                for (int k = 0; k < 4; ++k) {
                    d0[k] = dst.p[0] + static_cast<size_t>(r + k) * dst.row_stride + sb;
                    d1[k] = dst.p[1] + static_cast<size_t>(r + k) * dst.row_stride + sb;
                    m[k] = mat_rm + static_cast<size_t>(r + k) * num_src;
                }
                for (size_t i = 0; i < n_vec; i += 32) {
                    __m256i acc0_0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0[0] + i)) : _mm256_setzero_si256();
                    __m256i acc0_1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1[0] + i)) : _mm256_setzero_si256();
                    __m256i acc1_0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0[1] + i)) : _mm256_setzero_si256();
                    __m256i acc1_1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1[1] + i)) : _mm256_setzero_si256();
                    __m256i acc2_0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0[2] + i)) : _mm256_setzero_si256();
                    __m256i acc2_1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1[2] + i)) : _mm256_setzero_si256();
                    __m256i acc3_0 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0[3] + i)) : _mm256_setzero_si256();
                    __m256i acc3_1 = accumulate ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1[3] + i)) : _mm256_setzero_si256();

                    for (uint32_t c = 0; c < num_src; ++c) {
                        const uint16_t w0 = m[0][c], w1 = m[1][c], w2 = m[2][c], w3 = m[3][c];
                        if ((w0 | w1 | w2 | w3) == 0u) continue;
                        const __m256i s0 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(src.p[0] + static_cast<size_t>(c) * src.row_stride + sb + i));
                        const __m256i s1 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(src.p[1] + static_cast<size_t>(c) * src.row_stride + sb + i));
                        const __m256i sx = _mm256_xor_si256(s0, s1);

                        auto mac_row = [&](uint16_t w, __m256i& o0, __m256i& o1) {
                            if (w == 0) return;
                            if (w == 1) {
                                o0 = _mm256_xor_si256(o0, s0);
                                o1 = _mm256_xor_si256(o1, s1);
                                return;
                            }
                            const uint8_t c0 = gf16_lo(w);
                            const uint8_t c1 = gf16_hi(w);
                            if (c1 == 0) {
                                o0 = _mm256_xor_si256(o0, Ops::mul8(s0, c0));
                                o1 = _mm256_xor_si256(o1, Ops::mul8(s1, c0));
                                return;
                            }
                            const __m256i p0 = Ops::mul8(s0, c0);
                            o0 = _mm256_xor_si256(o0, p0);
                            o1 = _mm256_xor_si256(o1, p0);
                            o0 = _mm256_xor_si256(o0, Ops::mul8(s1, kGF8.mul_alpha[c1]));
                            o1 = _mm256_xor_si256(o1, Ops::mul8(sx, static_cast<uint8_t>(c0 ^ c1)));
                        };
                        mac_row(w0, acc0_0, acc0_1);
                        mac_row(w1, acc1_0, acc1_1);
                        mac_row(w2, acc2_0, acc2_1);
                        mac_row(w3, acc3_0, acc3_1);
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0[0] + i), acc0_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1[0] + i), acc0_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0[1] + i), acc1_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1[1] + i), acc1_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0[2] + i), acc2_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1[2] + i), acc2_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0[3] + i), acc3_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1[3] + i), acc3_1);
                }
                if (n_vec < n) {
                    for (int k = 0; k < 4; ++k) {
                        if (!accumulate) {
                            std::memset(d0[k] + n_vec, 0, n - n_vec);
                            std::memset(d1[k] + n_vec, 0, n - n_vec);
                        }
                        for (uint32_t c = 0; c < num_src; ++c) {
                            const uint16_t w = m[k][c];
                            if (!w) continue;
                            const uint8_t* sc0 = src.p[0] + static_cast<size_t>(c) * src.row_stride + sb + n_vec;
                            const uint8_t* sc1 = src.p[1] + static_cast<size_t>(c) * src.row_stride + sb + n_vec;
                            for (size_t i = 0; i < n - n_vec; ++i) {
                                const uint16_t p = gf16_mul(gf16_pack(sc0[i], sc1[i]), w);
                                d0[k][n_vec + i] ^= gf16_lo(p);
                                d1[k][n_vec + i] ^= gf16_hi(p);
                            }
                        }
                    }
                }
            }
            for (; r < num_dst; ++r) {
                uint8_t* d0 = dst.p[0] + static_cast<size_t>(r) * dst.row_stride + sb;
                uint8_t* d1 = dst.p[1] + static_cast<size_t>(r) * dst.row_stride + sb;
                if (!accumulate) { std::memset(d0, 0, n); std::memset(d1, 0, n); }
                const uint16_t* mr = mat_rm + static_cast<size_t>(r) * num_src;
                for (uint32_t c = 0; c < num_src; ++c) {
                    if (mr[c]) {
                        mul_add_gf16(d0, d1,
                                     src.p[0] + static_cast<size_t>(c) * src.row_stride + sb,
                                     src.p[1] + static_cast<size_t>(c) * src.row_stride + sb,
                                     mr[c], n);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Fused Radix-8 / Radix-4 / Radix-2 Butterflies for Pure GF(2^8) Stages
    // ------------------------------------------------------------------------
    static inline void bfly8_fwd_vec(__m256i& x, __m256i& y, uint8_t w) noexcept {
        if (w == 1u) {
            x = _mm256_xor_si256(x, y);
            y = _mm256_xor_si256(y, x);
            return;
        }
        if (w != 0u) x = _mm256_xor_si256(x, Ops::mul8(y, w));
        y = _mm256_xor_si256(y, x);
    }

    static inline void bfly8_inv_vec(__m256i& x, __m256i& y, uint8_t w) noexcept {
        y = _mm256_xor_si256(y, x);
        if (w == 1u) {
            x = _mm256_xor_si256(x, y);
        } else if (w != 0u) {
            x = _mm256_xor_si256(x, Ops::mul8(y, w));
        }
    }

    static void gf8_stage_r8_fwd_slab(uint8_t* p0, size_t stride, uint32_t N, uint32_t st,
                                      uint8_t s_sh0, uint8_t s_sh1, uint8_t s_sh2,
                                      size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t step = 1u << st;
        const size_t n = se - sb;
        const size_t n_vec = n & ~size_t(31);
        const uint8_t d1_2 = static_cast<uint8_t>(t.s_basis[st + 1u][st + 2u]);
        const uint8_t d0_1 = static_cast<uint8_t>(t.s_basis[st][st + 1u]);
        const uint8_t d0_2 = static_cast<uint8_t>(t.s_basis[st][st + 2u]);

        for (uint32_t base = 0; base < N; base += 8u * step) {
            const uint8_t w2 = static_cast<uint8_t>(s_sh2 ^ t.eval_s_j_omega(st + 2u, base));
            const uint8_t w1_0 = static_cast<uint8_t>(s_sh1 ^ t.eval_s_j_omega(st + 1u, base));
            const uint8_t w1_1 = static_cast<uint8_t>(w1_0 ^ d1_2);
            const uint8_t w0_0 = static_cast<uint8_t>(s_sh0 ^ t.eval_s_j_omega(st, base));
            const uint8_t w0_1 = static_cast<uint8_t>(w0_0 ^ d0_1);
            const uint8_t w0_2 = static_cast<uint8_t>(w0_0 ^ d0_2);
            const uint8_t w0_3 = static_cast<uint8_t>(w0_2 ^ d0_1);

            for (uint32_t idx = 0; idx < step; ++idx) {
                uint8_t* r[8];
                for (int q = 0; q < 8; ++q) {
                    r[q] = p0 + static_cast<size_t>(base + static_cast<uint32_t>(q) * step + idx) * stride + sb;
                }
                for (size_t i = 0; i < n_vec; i += 32) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[0] + i));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[1] + i));
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[2] + i));
                    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[3] + i));
                    __m256i v4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[4] + i));
                    __m256i v5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[5] + i));
                    __m256i v6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[6] + i));
                    __m256i v7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[7] + i));

                    bfly8_fwd_vec(v0, v4, w2);
                    bfly8_fwd_vec(v1, v5, w2);
                    bfly8_fwd_vec(v2, v6, w2);
                    bfly8_fwd_vec(v3, v7, w2);

                    bfly8_fwd_vec(v0, v2, w1_0);
                    bfly8_fwd_vec(v1, v3, w1_0);
                    bfly8_fwd_vec(v4, v6, w1_1);
                    bfly8_fwd_vec(v5, v7, w1_1);

                    bfly8_fwd_vec(v0, v1, w0_0);
                    bfly8_fwd_vec(v2, v3, w0_1);
                    bfly8_fwd_vec(v4, v5, w0_2);
                    bfly8_fwd_vec(v6, v7, w0_3);

                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[0] + i), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[1] + i), v1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[2] + i), v2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[3] + i), v3);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[4] + i), v4);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[5] + i), v5);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[6] + i), v6);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[7] + i), v7);
                }
                for (size_t i = n_vec; i < n; ++i) {
                    uint8_t v[8];
                    for (int q = 0; q < 8; ++q) v[q] = r[q][i];
                    auto bf = [](uint8_t& a, uint8_t& b, uint8_t w) {
                        if (w) a ^= gf8_mul(b, w);
                        b ^= a;
                    };
                    bf(v[0], v[4], w2); bf(v[1], v[5], w2); bf(v[2], v[6], w2); bf(v[3], v[7], w2);
                    bf(v[0], v[2], w1_0); bf(v[1], v[3], w1_0); bf(v[4], v[6], w1_1); bf(v[5], v[7], w1_1);
                    bf(v[0], v[1], w0_0); bf(v[2], v[3], w0_1); bf(v[4], v[5], w0_2); bf(v[6], v[7], w0_3);
                    for (int q = 0; q < 8; ++q) r[q][i] = v[q];
                }
            }
        }
    }

    static void gf8_stage_r8_inv_slab(uint8_t* p0, size_t stride, uint32_t N, uint32_t st,
                                      uint8_t s_sh0, uint8_t s_sh1, uint8_t s_sh2,
                                      size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t step = 1u << st;
        const size_t n = se - sb;
        const size_t n_vec = n & ~size_t(31);
        const uint8_t d1_2 = static_cast<uint8_t>(t.s_basis[st + 1u][st + 2u]);
        const uint8_t d0_1 = static_cast<uint8_t>(t.s_basis[st][st + 1u]);
        const uint8_t d0_2 = static_cast<uint8_t>(t.s_basis[st][st + 2u]);

        for (uint32_t base = 0; base < N; base += 8u * step) {
            const uint8_t w2 = static_cast<uint8_t>(s_sh2 ^ t.eval_s_j_omega(st + 2u, base));
            const uint8_t w1_0 = static_cast<uint8_t>(s_sh1 ^ t.eval_s_j_omega(st + 1u, base));
            const uint8_t w1_1 = static_cast<uint8_t>(w1_0 ^ d1_2);
            const uint8_t w0_0 = static_cast<uint8_t>(s_sh0 ^ t.eval_s_j_omega(st, base));
            const uint8_t w0_1 = static_cast<uint8_t>(w0_0 ^ d0_1);
            const uint8_t w0_2 = static_cast<uint8_t>(w0_0 ^ d0_2);
            const uint8_t w0_3 = static_cast<uint8_t>(w0_2 ^ d0_1);

            for (uint32_t idx = 0; idx < step; ++idx) {
                uint8_t* r[8];
                for (int q = 0; q < 8; ++q) {
                    r[q] = p0 + static_cast<size_t>(base + static_cast<uint32_t>(q) * step + idx) * stride + sb;
                }
                for (size_t i = 0; i < n_vec; i += 32) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[0] + i));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[1] + i));
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[2] + i));
                    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[3] + i));
                    __m256i v4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[4] + i));
                    __m256i v5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[5] + i));
                    __m256i v6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[6] + i));
                    __m256i v7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r[7] + i));

                    bfly8_inv_vec(v0, v1, w0_0);
                    bfly8_inv_vec(v2, v3, w0_1);
                    bfly8_inv_vec(v4, v5, w0_2);
                    bfly8_inv_vec(v6, v7, w0_3);

                    bfly8_inv_vec(v0, v2, w1_0);
                    bfly8_inv_vec(v1, v3, w1_0);
                    bfly8_inv_vec(v4, v6, w1_1);
                    bfly8_inv_vec(v5, v7, w1_1);

                    bfly8_inv_vec(v0, v4, w2);
                    bfly8_inv_vec(v1, v5, w2);
                    bfly8_inv_vec(v2, v6, w2);
                    bfly8_inv_vec(v3, v7, w2);

                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[0] + i), v0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[1] + i), v1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[2] + i), v2);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[3] + i), v3);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[4] + i), v4);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[5] + i), v5);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[6] + i), v6);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(r[7] + i), v7);
                }
                for (size_t i = n_vec; i < n; ++i) {
                    uint8_t v[8];
                    for (int q = 0; q < 8; ++q) v[q] = r[q][i];
                    auto bf = [](uint8_t& a, uint8_t& b, uint8_t w) {
                        b ^= a;
                        if (w) a ^= gf8_mul(b, w);
                    };
                    bf(v[0], v[1], w0_0); bf(v[2], v[3], w0_1); bf(v[4], v[5], w0_2); bf(v[6], v[7], w0_3);
                    bf(v[0], v[2], w1_0); bf(v[1], v[3], w1_0); bf(v[4], v[6], w1_1); bf(v[5], v[7], w1_1);
                    bf(v[0], v[4], w2); bf(v[1], v[5], w2); bf(v[2], v[6], w2); bf(v[3], v[7], w2);
                    for (int q = 0; q < 8; ++q) r[q][i] = v[q];
                }
            }
        }
    }

    static void gf8_stage_r2_fwd_slab(uint8_t* p0, size_t stride, uint32_t N, uint32_t st,
                                      uint8_t s_sh, size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t half = 1u << st;
        const size_t n = se - sb;
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint8_t w = static_cast<uint8_t>(s_sh ^ t.eval_s_j_omega(st, base));
            for (uint32_t idx = 0; idx < half; ++idx) {
                uint8_t* x = p0 + static_cast<size_t>(base + idx) * stride + sb;
                uint8_t* y = p0 + static_cast<size_t>(base + half + idx) * stride + sb;
                if (w != 0) mul_add_gf8(x, y, w, n);
                xor_buf(y, x, n);
            }
        }
    }

    static void gf8_stage_r2_inv_slab(uint8_t* p0, size_t stride, uint32_t N, uint32_t st,
                                      uint8_t s_sh, size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t half = 1u << st;
        const size_t n = se - sb;
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint8_t w = static_cast<uint8_t>(s_sh ^ t.eval_s_j_omega(st, base));
            for (uint32_t idx = 0; idx < half; ++idx) {
                uint8_t* x = p0 + static_cast<size_t>(base + idx) * stride + sb;
                uint8_t* y = p0 + static_cast<size_t>(base + half + idx) * stride + sb;
                xor_buf(y, x, n);
                if (w != 0) mul_add_gf8(x, y, w, n);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Fused Cantor Radix-4 / Radix-2 Butterflies for GF(2^16) Stages
    // ------------------------------------------------------------------------
    static void bfly_fwd_gf16(uint8_t* x0, uint8_t* x1, uint8_t* y0, uint8_t* y1,
                              uint16_t w, size_t n) noexcept {
        if (w != 0) mul_add_gf16(x0, x1, y0, y1, w, n);
        xor_buf(y0, x0, n);
        xor_buf(y1, x1, n);
    }

    static void bfly_inv_gf16(uint8_t* x0, uint8_t* x1, uint8_t* y0, uint8_t* y1,
                              uint16_t w, size_t n) noexcept {
        xor_buf(y0, x0, n);
        xor_buf(y1, x1, n);
        if (w != 0) mul_add_gf16(x0, x1, y0, y1, w, n);
    }

    static void gf16_stage_r4_fwd_slab(uint8_t* p0, uint8_t* p1, size_t stride, uint32_t N, uint32_t st,
                                       uint16_t s_sh0, uint16_t s_sh1,
                                       size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t step = 1u << st;
        const size_t n = se - sb;
        const size_t n_vec = n & ~size_t(31);
        const uint16_t d0_1 = static_cast<uint16_t>(t.s_basis[st][st + 1u]);

        for (uint32_t base = 0; base < N; base += 4u * step) {
            const uint16_t w1 = static_cast<uint16_t>(s_sh1 ^ t.eval_s_j_omega(st + 1u, base));
            const uint16_t w0_0 = static_cast<uint16_t>(s_sh0 ^ t.eval_s_j_omega(st, base));
            const uint16_t w0_1 = static_cast<uint16_t>(w0_0 ^ d0_1);
            const Fold16 f1 = make_fold16(w1);
            const Fold16 f0_0 = make_fold16(w0_0);
            const Fold16 f0_1 = make_fold16(w0_1);

            for (uint32_t idx = 0; idx < step; ++idx) {
                uint8_t* a0[4];
                uint8_t* a1[4];
                for (int q = 0; q < 4; ++q) {
                    const size_t off = static_cast<size_t>(base + static_cast<uint32_t>(q) * step + idx) * stride + sb;
                    a0[q] = p0 + off;
                    a1[q] = p1 + off;
                }
                for (size_t i = 0; i < n_vec; i += 32) {
                    __m256i x0_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[0] + i));
                    __m256i x0_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[0] + i));
                    __m256i x1_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[1] + i));
                    __m256i x1_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[1] + i));
                    __m256i x2_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[2] + i));
                    __m256i x2_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[2] + i));
                    __m256i x3_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[3] + i));
                    __m256i x3_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[3] + i));

                    // Stage st+1: (0,2) and (1,3) with w1
                    gf16_mul_add_vec(f1, x0_0, x0_1, x2_0, x2_1);
                    x2_0 = _mm256_xor_si256(x2_0, x0_0);
                    x2_1 = _mm256_xor_si256(x2_1, x0_1);

                    gf16_mul_add_vec(f1, x1_0, x1_1, x3_0, x3_1);
                    x3_0 = _mm256_xor_si256(x3_0, x1_0);
                    x3_1 = _mm256_xor_si256(x3_1, x1_1);

                    // Stage st: (0,1) with w0_0 -> store early!
                    gf16_mul_add_vec(f0_0, x0_0, x0_1, x1_0, x1_1);
                    x1_0 = _mm256_xor_si256(x1_0, x0_0);
                    x1_1 = _mm256_xor_si256(x1_1, x0_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[0] + i), x0_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[0] + i), x0_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[1] + i), x1_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[1] + i), x1_1);

                    // Stage st: (2,3) with w0_1
                    gf16_mul_add_vec(f0_1, x2_0, x2_1, x3_0, x3_1);
                    x3_0 = _mm256_xor_si256(x3_0, x2_0);
                    x3_1 = _mm256_xor_si256(x3_1, x2_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[2] + i), x2_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[2] + i), x2_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[3] + i), x3_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[3] + i), x3_1);
                }
                for (size_t i = n_vec; i < n; ++i) {
                    uint16_t v[4];
                    for (int q = 0; q < 4; ++q) v[q] = gf16_pack(a0[q][i], a1[q][i]);
                    auto bf = [](uint16_t& a, uint16_t& b, uint16_t w) {
                        if (w) a ^= gf16_mul(b, w);
                        b ^= a;
                    };
                    bf(v[0], v[2], w1); bf(v[1], v[3], w1);
                    bf(v[0], v[1], w0_0); bf(v[2], v[3], w0_1);
                    for (int q = 0; q < 4; ++q) { a0[q][i] = gf16_lo(v[q]); a1[q][i] = gf16_hi(v[q]); }
                }
            }
        }
    }

    static void gf16_stage_r4_inv_slab(uint8_t* p0, uint8_t* p1, size_t stride, uint32_t N, uint32_t st,
                                       uint16_t s_sh0, uint16_t s_sh1,
                                       size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t step = 1u << st;
        const size_t n = se - sb;
        const size_t n_vec = n & ~size_t(31);
        const uint16_t d0_1 = static_cast<uint16_t>(t.s_basis[st][st + 1u]);

        for (uint32_t base = 0; base < N; base += 4u * step) {
            const uint16_t w1 = static_cast<uint16_t>(s_sh1 ^ t.eval_s_j_omega(st + 1u, base));
            const uint16_t w0_0 = static_cast<uint16_t>(s_sh0 ^ t.eval_s_j_omega(st, base));
            const uint16_t w0_1 = static_cast<uint16_t>(w0_0 ^ d0_1);
            const Fold16 f1 = make_fold16(w1);
            const Fold16 f0_0 = make_fold16(w0_0);
            const Fold16 f0_1 = make_fold16(w0_1);

            for (uint32_t idx = 0; idx < step; ++idx) {
                uint8_t* a0[4];
                uint8_t* a1[4];
                for (int q = 0; q < 4; ++q) {
                    const size_t off = static_cast<size_t>(base + static_cast<uint32_t>(q) * step + idx) * stride + sb;
                    a0[q] = p0 + off;
                    a1[q] = p1 + off;
                }
                for (size_t i = 0; i < n_vec; i += 32) {
                    __m256i x0_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[0] + i));
                    __m256i x0_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[0] + i));
                    __m256i x1_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[1] + i));
                    __m256i x1_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[1] + i));
                    __m256i x2_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[2] + i));
                    __m256i x2_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[2] + i));
                    __m256i x3_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a0[3] + i));
                    __m256i x3_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a1[3] + i));

                    // Stage st: (0,1) with w0_0, (2,3) with w0_1
                    x1_0 = _mm256_xor_si256(x1_0, x0_0);
                    x1_1 = _mm256_xor_si256(x1_1, x0_1);
                    gf16_mul_add_vec(f0_0, x0_0, x0_1, x1_0, x1_1);

                    x3_0 = _mm256_xor_si256(x3_0, x2_0);
                    x3_1 = _mm256_xor_si256(x3_1, x2_1);
                    gf16_mul_add_vec(f0_1, x2_0, x2_1, x3_0, x3_1);

                    // Stage st+1: (0,2) and (1,3) with w1
                    x2_0 = _mm256_xor_si256(x2_0, x0_0);
                    x2_1 = _mm256_xor_si256(x2_1, x0_1);
                    gf16_mul_add_vec(f1, x0_0, x0_1, x2_0, x2_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[0] + i), x0_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[0] + i), x0_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[2] + i), x2_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[2] + i), x2_1);

                    x3_0 = _mm256_xor_si256(x3_0, x1_0);
                    x3_1 = _mm256_xor_si256(x3_1, x1_1);
                    gf16_mul_add_vec(f1, x1_0, x1_1, x3_0, x3_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[1] + i), x1_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[1] + i), x1_1);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a0[3] + i), x3_0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(a1[3] + i), x3_1);
                }
                for (size_t i = n_vec; i < n; ++i) {
                    uint16_t v[4];
                    for (int q = 0; q < 4; ++q) v[q] = gf16_pack(a0[q][i], a1[q][i]);
                    auto bf = [](uint16_t& a, uint16_t& b, uint16_t w) {
                        b ^= a;
                        if (w) a ^= gf16_mul(b, w);
                    };
                    bf(v[0], v[1], w0_0); bf(v[2], v[3], w0_1);
                    bf(v[0], v[2], w1); bf(v[1], v[3], w1);
                    for (int q = 0; q < 4; ++q) { a0[q][i] = gf16_lo(v[q]); a1[q][i] = gf16_hi(v[q]); }
                }
            }
        }
    }

    static void gf16_stage_r2_fwd_slab(uint8_t* p0, uint8_t* p1, size_t stride, uint32_t N, uint32_t st,
                                       uint16_t s_sh, size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t half = 1u << st;
        const size_t n = se - sb;
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint16_t w = static_cast<uint16_t>(s_sh ^ t.eval_s_j_omega(st, base));
            for (uint32_t idx = 0; idx < half; ++idx) {
                const size_t ox = static_cast<size_t>(base + idx) * stride + sb;
                const size_t oy = static_cast<size_t>(base + half + idx) * stride + sb;
                bfly_fwd_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, n);
            }
        }
    }

    static void gf16_stage_r2_inv_slab(uint8_t* p0, uint8_t* p1, size_t stride, uint32_t N, uint32_t st,
                                       uint16_t s_sh, size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t half = 1u << st;
        const size_t n = se - sb;
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint16_t w = static_cast<uint16_t>(s_sh ^ t.eval_s_j_omega(st, base));
            for (uint32_t idx = 0; idx < half; ++idx) {
                const size_t ox = static_cast<size_t>(base + idx) * stride + sb;
                const size_t oy = static_cast<size_t>(base + half + idx) * stride + sb;
                bfly_inv_gf16(p0 + ox, p1 + ox, p0 + oy, p1 + oy, w, n);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Full LCH / PhiLCH FFT & IFFT (GF8, PhiLCH16, PhiLCH32)
    // ------------------------------------------------------------------------
    static void fft_gf8(uint8_t* p0, size_t row_stride, uint32_t log_n, uint8_t shift,
                        size_t byte_begin, size_t byte_end) noexcept {
        if (log_n == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab = choose_slab_bytes(N, 1);
        uint8_t s_sh[8];
        for (uint32_t st = 0; st < log_n; ++st) s_sh[st] = static_cast<uint8_t>(t.eval_s_j(st, shift));

        for (size_t sb = byte_begin; sb < byte_end; sb += slab) {
            const size_t se = std::min(sb + slab, byte_end);
            int st = static_cast<int>(log_n) - 1;
            while (st >= 2) {
                gf8_stage_r8_fwd_slab(p0, row_stride, N, static_cast<uint32_t>(st - 2),
                                      s_sh[st - 2], s_sh[st - 1], s_sh[st], sb, se, t);
                st -= 3;
            }
            while (st >= 0) {
                gf8_stage_r2_fwd_slab(p0, row_stride, N, static_cast<uint32_t>(st), s_sh[st], sb, se, t);
                --st;
            }
        }
    }

    static void ifft_gf8(uint8_t* p0, size_t row_stride, uint32_t log_n, uint8_t shift,
                         size_t byte_begin, size_t byte_end) noexcept {
        if (log_n == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab = choose_slab_bytes(N, 1);
        uint8_t s_sh[8];
        for (uint32_t st = 0; st < log_n; ++st) s_sh[st] = static_cast<uint8_t>(t.eval_s_j(st, shift));

        for (size_t sb = byte_begin; sb < byte_end; sb += slab) {
            const size_t se = std::min(sb + slab, byte_end);
            uint32_t st = 0;
            while (st + 3u <= log_n) {
                gf8_stage_r8_inv_slab(p0, row_stride, N, st, s_sh[st], s_sh[st + 1], s_sh[st + 2], sb, se, t);
                st += 3u;
            }
            while (st < log_n) {
                gf8_stage_r2_inv_slab(p0, row_stride, N, st, s_sh[st], sb, se, t);
                ++st;
            }
        }
    }

    static void fft_gf16(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                         size_t byte_begin, size_t byte_end) noexcept {
        if (log_n == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab_b = choose_slab_bytes(N, 2);
        int tiers[16];
        uint16_t s_sh[16];
        for (uint32_t st = 0; st < log_n; ++st) {
            tiers[st] = stage_tier(st, log_n, shift, t);
            s_sh[st] = static_cast<uint16_t>(t.eval_s_j(st, shift));
        }

        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            int st = static_cast<int>(log_n) - 1;
            while (st >= 0) {
                if (tiers[st] == 0) {
                    if (st >= 2 && tiers[st - 1] == 0 && tiers[st - 2] == 0) {
                        for (int q = 0; q < 2; ++q) {
                            gf8_stage_r8_fwd_slab(slab.p[q], slab.row_stride, N, static_cast<uint32_t>(st - 2),
                                                  static_cast<uint8_t>(s_sh[st - 2]),
                                                  static_cast<uint8_t>(s_sh[st - 1]),
                                                  static_cast<uint8_t>(s_sh[st]), sb, se, t);
                        }
                        st -= 3;
                    } else {
                        for (int q = 0; q < 2; ++q) {
                            gf8_stage_r2_fwd_slab(slab.p[q], slab.row_stride, N, static_cast<uint32_t>(st),
                                                  static_cast<uint8_t>(s_sh[st]), sb, se, t);
                        }
                        --st;
                    }
                } else {
                    if (st >= 1 && tiers[st - 1] == 1) {
                        gf16_stage_r4_fwd_slab(slab.p[0], slab.p[1], slab.row_stride, N,
                                               static_cast<uint32_t>(st - 1),
                                               s_sh[st - 1], s_sh[st], sb, se, t);
                        st -= 2;
                    } else {
                        gf16_stage_r2_fwd_slab(slab.p[0], slab.p[1], slab.row_stride, N,
                                               static_cast<uint32_t>(st), s_sh[st], sb, se, t);
                        --st;
                    }
                }
            }
        }
    }

    static void ifft_gf16(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                          size_t byte_begin, size_t byte_end) noexcept {
        if (log_n == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab_b = choose_slab_bytes(N, 2);
        int tiers[16];
        uint16_t s_sh[16];
        for (uint32_t st = 0; st < log_n; ++st) {
            tiers[st] = stage_tier(st, log_n, shift, t);
            s_sh[st] = static_cast<uint16_t>(t.eval_s_j(st, shift));
        }

        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            uint32_t st = 0;
            while (st < log_n) {
                if (tiers[st] == 0) {
                    if (st + 2u < log_n && tiers[st + 1] == 0 && tiers[st + 2] == 0) {
                        for (int q = 0; q < 2; ++q) {
                            gf8_stage_r8_inv_slab(slab.p[q], slab.row_stride, N, st,
                                                  static_cast<uint8_t>(s_sh[st]),
                                                  static_cast<uint8_t>(s_sh[st + 1]),
                                                  static_cast<uint8_t>(s_sh[st + 2]), sb, se, t);
                        }
                        st += 3u;
                    } else {
                        for (int q = 0; q < 2; ++q) {
                            gf8_stage_r2_inv_slab(slab.p[q], slab.row_stride, N, st,
                                                  static_cast<uint8_t>(s_sh[st]), sb, se, t);
                        }
                        ++st;
                    }
                } else {
                    if (st + 1u < log_n && tiers[st + 1] == 1) {
                        gf16_stage_r4_inv_slab(slab.p[0], slab.p[1], slab.row_stride, N, st,
                                               s_sh[st], s_sh[st + 1], sb, se, t);
                        st += 2u;
                    } else {
                        gf16_stage_r2_inv_slab(slab.p[0], slab.p[1], slab.row_stride, N, st,
                                               s_sh[st], sb, se, t);
                        ++st;
                    }
                }
            }
        }
    }

    static void gf32_stage_r2_fwd_slab(PlaneSlab slab, uint32_t N, uint32_t st, uint32_t s_sh,
                                       size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t half = 1u << st;
        const size_t n = se - sb;
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint32_t w = s_sh ^ t.eval_s_j_omega(st, base);
            for (uint32_t idx = 0; idx < half; ++idx) {
                const size_t ox = static_cast<size_t>(base + idx) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + half + idx) * slab.row_stride + sb;
                uint8_t* x[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* y[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                const uint8_t* yc[4] = {y[0], y[1], y[2], y[3]};
                if (w != 0) mul_add_gf32(x, yc, w, n);
                for (int q = 0; q < 4; ++q) xor_buf(y[q], x[q], n);
            }
        }
    }

    static void gf32_stage_r2_inv_slab(PlaneSlab slab, uint32_t N, uint32_t st, uint32_t s_sh,
                                       size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t half = 1u << st;
        const size_t n = se - sb;
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint32_t w = s_sh ^ t.eval_s_j_omega(st, base);
            for (uint32_t idx = 0; idx < half; ++idx) {
                const size_t ox = static_cast<size_t>(base + idx) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + half + idx) * slab.row_stride + sb;
                uint8_t* x[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* y[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                for (int q = 0; q < 4; ++q) xor_buf(y[q], x[q], n);
                const uint8_t* yc[4] = {y[0], y[1], y[2], y[3]};
                if (w != 0) mul_add_gf32(x, yc, w, n);
            }
        }
    }

    static void fft_gf32(PlaneSlab slab, uint32_t log_n, uint32_t shift,
                         size_t byte_begin, size_t byte_end) noexcept {
        if (log_n == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab_b = choose_slab_bytes(N, 4);
        int tiers[24];
        uint32_t s_sh[24];
        for (uint32_t st = 0; st < log_n; ++st) {
            tiers[st] = stage_tier(st, log_n, shift, t);
            s_sh[st] = t.eval_s_j(st, shift);
        }

        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            int st = static_cast<int>(log_n) - 1;
            while (st >= 0) {
                if (tiers[st] == 0) {
                    if (st >= 2 && tiers[st - 1] == 0 && tiers[st - 2] == 0) {
                        for (int q = 0; q < 4; ++q) {
                            gf8_stage_r8_fwd_slab(slab.p[q], slab.row_stride, N, static_cast<uint32_t>(st - 2),
                                                  static_cast<uint8_t>(s_sh[st - 2]),
                                                  static_cast<uint8_t>(s_sh[st - 1]),
                                                  static_cast<uint8_t>(s_sh[st]), sb, se, t);
                        }
                        st -= 3;
                    } else {
                        for (int q = 0; q < 4; ++q) {
                            gf8_stage_r2_fwd_slab(slab.p[q], slab.row_stride, N, static_cast<uint32_t>(st),
                                                  static_cast<uint8_t>(s_sh[st]), sb, se, t);
                        }
                        --st;
                    }
                } else if (tiers[st] == 1) {
                    if (st >= 1 && tiers[st - 1] == 1) {
                        gf16_stage_r4_fwd_slab(slab.p[0], slab.p[1], slab.row_stride, N,
                                               static_cast<uint32_t>(st - 1),
                                               static_cast<uint16_t>(s_sh[st - 1]),
                                               static_cast<uint16_t>(s_sh[st]), sb, se, t);
                        gf16_stage_r4_fwd_slab(slab.p[2], slab.p[3], slab.row_stride, N,
                                               static_cast<uint32_t>(st - 1),
                                               static_cast<uint16_t>(s_sh[st - 1]),
                                               static_cast<uint16_t>(s_sh[st]), sb, se, t);
                        st -= 2;
                    } else {
                        gf16_stage_r2_fwd_slab(slab.p[0], slab.p[1], slab.row_stride, N,
                                               static_cast<uint32_t>(st),
                                               static_cast<uint16_t>(s_sh[st]), sb, se, t);
                        gf16_stage_r2_fwd_slab(slab.p[2], slab.p[3], slab.row_stride, N,
                                               static_cast<uint32_t>(st),
                                               static_cast<uint16_t>(s_sh[st]), sb, se, t);
                        --st;
                    }
                } else {
                    gf32_stage_r2_fwd_slab(slab, N, static_cast<uint32_t>(st), s_sh[st], sb, se, t);
                    --st;
                }
            }
        }
    }

    static void ifft_gf32(PlaneSlab slab, uint32_t log_n, uint32_t shift,
                          size_t byte_begin, size_t byte_end) noexcept {
        if (log_n == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab_b = choose_slab_bytes(N, 4);
        int tiers[24];
        uint32_t s_sh[24];
        for (uint32_t st = 0; st < log_n; ++st) {
            tiers[st] = stage_tier(st, log_n, shift, t);
            s_sh[st] = t.eval_s_j(st, shift);
        }

        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            uint32_t st = 0;
            while (st < log_n) {
                if (tiers[st] == 0) {
                    if (st + 2u < log_n && tiers[st + 1] == 0 && tiers[st + 2] == 0) {
                        for (int q = 0; q < 4; ++q) {
                            gf8_stage_r8_inv_slab(slab.p[q], slab.row_stride, N, st,
                                                  static_cast<uint8_t>(s_sh[st]),
                                                  static_cast<uint8_t>(s_sh[st + 1]),
                                                  static_cast<uint8_t>(s_sh[st + 2]), sb, se, t);
                        }
                        st += 3u;
                    } else {
                        for (int q = 0; q < 4; ++q) {
                            gf8_stage_r2_inv_slab(slab.p[q], slab.row_stride, N, st,
                                                  static_cast<uint8_t>(s_sh[st]), sb, se, t);
                        }
                        ++st;
                    }
                } else if (tiers[st] == 1) {
                    if (st + 1u < log_n && tiers[st + 1] == 1) {
                        gf16_stage_r4_inv_slab(slab.p[0], slab.p[1], slab.row_stride, N, st,
                                               static_cast<uint16_t>(s_sh[st]),
                                               static_cast<uint16_t>(s_sh[st + 1]), sb, se, t);
                        gf16_stage_r4_inv_slab(slab.p[2], slab.p[3], slab.row_stride, N, st,
                                               static_cast<uint16_t>(s_sh[st]),
                                               static_cast<uint16_t>(s_sh[st + 1]), sb, se, t);
                        st += 2u;
                    } else {
                        gf16_stage_r2_inv_slab(slab.p[0], slab.p[1], slab.row_stride, N, st,
                                               static_cast<uint16_t>(s_sh[st]), sb, se, t);
                        gf16_stage_r2_inv_slab(slab.p[2], slab.p[3], slab.row_stride, N, st,
                                               static_cast<uint16_t>(s_sh[st]), sb, se, t);
                        ++st;
                    }
                } else {
                    gf32_stage_r2_inv_slab(slab, N, st, s_sh[st], sb, se, t);
                    ++st;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Input-Pruned IFFT (GF16): bottom-up zero-subtree skipping + fused dense subtrees!
    // ------------------------------------------------------------------------
    static void ifft_pruned_rec_slab(PlaneSlab slab, uint32_t st, uint32_t base, uint16_t shift,
                                     const uint8_t* act_leaf, const uint32_t* prefix_sum,
                                     size_t sb, size_t se, const GF16Tables& t) noexcept {
        const uint32_t len = 1u << st;
        const uint32_t cnt = prefix_sum[base + len] - prefix_sum[base];
        if (cnt == 0u || st == 0u) return;
        if (cnt == len) {
            // 100% active dense subtree -> run fast fused PhiLCH16 IFFT directly!
            PlaneSlab sub = slab;
            const size_t row_off = static_cast<size_t>(base) * slab.row_stride;
            sub.p[0] += row_off;
            sub.p[1] += row_off;
            const uint16_t sub_shift = static_cast<uint16_t>(shift ^ t.omega16(base));
            ifft_gf16(sub, st, sub_shift, sb, se);
            return;
        }
        const uint32_t half = len >> 1;
        const uint32_t cnt_lo = prefix_sum[base + half] - prefix_sum[base];
        const uint32_t cnt_hi = cnt - cnt_lo;
        if (cnt_lo > 0u) ifft_pruned_rec_slab(slab, st - 1u, base, shift, act_leaf, prefix_sum, sb, se, t);
        if (cnt_hi > 0u) ifft_pruned_rec_slab(slab, st - 1u, base + half, shift, act_leaf, prefix_sum, sb, se, t);

        const uint16_t w = static_cast<uint16_t>(
            t.eval_s_j(st - 1u, shift) ^ t.eval_s_j_omega(st - 1u, base));
        const size_t n = se - sb;
        if (cnt_lo > 0u && cnt_hi > 0u) {
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + sb;
                bfly_inv_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w, n);
            }
        } else if (cnt_lo > 0u) {
            const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + sb;
                std::memcpy(slab.p[0] + oy, slab.p[0] + ox, n);
                std::memcpy(slab.p[1] + oy, slab.p[1] + ox, n);
                scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w1, n);
            }
        } else {
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + sb;
                scale_gf16(slab.p[0] + ox, slab.p[1] + ox, slab.p[0] + oy, slab.p[1] + oy, w, n);
            }
        }
    }

    static void ifft_pruned_gf16(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                                 uint32_t valid_count, const uint8_t* active_mask,
                                 size_t byte_begin, size_t byte_end) noexcept {
        if (log_n == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        if (!active_mask && valid_count >= N) {
            ifft_gf16(slab, log_n, shift, byte_begin, byte_end);
            return;
        }
        std::vector<uint32_t> psum(N + 1u, 0u);
        if (active_mask) {
            for (uint32_t i = 0; i < N; ++i) psum[i + 1u] = psum[i] + (active_mask[i] ? 1u : 0u);
        } else {
            const uint32_t vc = std::min(valid_count, N);
            for (uint32_t i = 0; i < N; ++i) psum[i + 1u] = (i < vc) ? (i + 1u) : vc;
        }
        if (psum[N] == 0u) {
            const size_t n = byte_end - byte_begin;
            for (uint32_t i = 0; i < N; ++i) {
                std::memset(slab.p[0] + static_cast<size_t>(i) * slab.row_stride + byte_begin, 0, n);
                std::memset(slab.p[1] + static_cast<size_t>(i) * slab.row_stride + byte_begin, 0, n);
            }
            return;
        }
        const size_t slab_b = choose_slab_bytes(N, 2);
        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            ifft_pruned_rec_slab(slab, log_n, 0, shift, active_mask, psum.data(), sb, se, t);
        }
    }

    // ------------------------------------------------------------------------
    // w^1 Subtree-Skipping Sub-Coset FFT & Arbitrary-Target Output-Pruned FFT
    // ------------------------------------------------------------------------
    static void fft_subcoset_gf16(PlaneSlab dst, ConstPlaneSlab src,
                                  uint32_t log_n, uint32_t sub_log_n, uint32_t sub_offset,
                                  uint16_t shift, size_t byte_begin, size_t byte_end) noexcept {
        if (byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab_b = choose_slab_bytes(N, 2);

        if (sub_log_n == log_n) {
            const size_t n = byte_end - byte_begin;
            if (dst.p[0] != src.p[0] || dst.row_stride != src.row_stride) {
                for (uint32_t i = 0; i < N; ++i) {
                    std::memcpy(dst.p[0] + static_cast<size_t>(i) * dst.row_stride + byte_begin,
                                src.p[0] + static_cast<size_t>(i) * src.row_stride + byte_begin, n);
                    std::memcpy(dst.p[1] + static_cast<size_t>(i) * dst.row_stride + byte_begin,
                                src.p[1] + static_cast<size_t>(i) * src.row_stride + byte_begin, n);
                }
            }
            fft_gf16(dst, log_n, shift, byte_begin, byte_end);
            return;
        }

        const uint16_t eff_shift = static_cast<uint16_t>(shift ^ t.omega16(sub_offset));
        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            const size_t n = se - sb;
            const uint32_t first_st = log_n - 1u;
            const uint32_t first_half = 1u << first_st;
            const uint16_t w_first = static_cast<uint16_t>(
                t.eval_s_j(first_st, shift) ^ ((sub_offset >> first_st) & 1u));
            for (uint32_t i = 0; i < first_half; ++i) {
                const size_t ox = static_cast<size_t>(i) * src.row_stride + sb;
                const size_t oy = static_cast<size_t>(first_half + i) * src.row_stride + sb;
                const size_t od = static_cast<size_t>(i) * dst.row_stride + sb;
                std::memcpy(dst.p[0] + od, src.p[0] + ox, n);
                std::memcpy(dst.p[1] + od, src.p[1] + ox, n);
                if (w_first != 0) mul_add_gf16(dst.p[0] + od, dst.p[1] + od, src.p[0] + oy, src.p[1] + oy, w_first, n);
            }
            for (int st = static_cast<int>(log_n) - 2; st >= static_cast<int>(sub_log_n); --st) {
                const uint32_t half = 1u << st;
                const uint32_t pbase = sub_offset & ~((2u * half) - 1u);
                const uint16_t w = static_cast<uint16_t>(
                    t.eval_s_j(static_cast<uint32_t>(st), shift) ^
                    t.eval_s_j_omega(static_cast<uint32_t>(st), pbase) ^
                    ((sub_offset >> st) & 1u));
                if (w != 0) {
                    for (uint32_t i = 0; i < half; ++i) {
                        const size_t ox = static_cast<size_t>(i) * dst.row_stride + sb;
                        const size_t oy = static_cast<size_t>(half + i) * dst.row_stride + sb;
                        mul_add_gf16(dst.p[0] + ox, dst.p[1] + ox, dst.p[0] + oy, dst.p[1] + oy, w, n);
                    }
                }
            }
            fft_gf16(dst, sub_log_n, eff_shift, sb, se);
        }
    }

    static void fft_targets_rec_slab(PlaneSlab out_dst, PlaneSlab work,
                                     uint32_t st, uint32_t base, uint16_t shift,
                                     const uint32_t* targets, uint32_t t_lo, uint32_t t_hi,
                                     size_t sb, size_t se, const GF16Tables& t) noexcept {
        if (t_lo >= t_hi) return;
        const size_t n = se - sb;
        if (st == 0u) {
            const size_t ow = static_cast<size_t>(base) * work.row_stride + sb;
            const size_t od = static_cast<size_t>(t_lo) * out_dst.row_stride + sb;
            std::memcpy(out_dst.p[0] + od, work.p[0] + ow, n);
            std::memcpy(out_dst.p[1] + od, work.p[1] + ow, n);
            return;
        }
        const uint32_t len = 1u << st;
        if (t_hi - t_lo == len) {
            // Dense subtree: run full fused FFT and copy straight out!
            PlaneSlab sub = work;
            const size_t roff = static_cast<size_t>(base) * work.row_stride;
            sub.p[0] += roff;
            sub.p[1] += roff;
            fft_gf16(sub, st, static_cast<uint16_t>(shift ^ t.omega16(base)), sb, se);
            for (uint32_t k = 0; k < len; ++k) {
                const size_t ow = static_cast<size_t>(base + k) * work.row_stride + sb;
                const size_t od = static_cast<size_t>(t_lo + k) * out_dst.row_stride + sb;
                std::memcpy(out_dst.p[0] + od, work.p[0] + ow, n);
                std::memcpy(out_dst.p[1] + od, work.p[1] + ow, n);
            }
            return;
        }
        const uint32_t half = len >> 1;
        const uint32_t split_pt = base + half;
        uint32_t mid = static_cast<uint32_t>(
            std::lower_bound(targets + t_lo, targets + t_hi, split_pt) - targets);
        const uint16_t w = static_cast<uint16_t>(
            t.eval_s_j(st - 1u, shift) ^ t.eval_s_j_omega(st - 1u, base));
        const bool need_lo = (mid > t_lo);
        const bool need_hi = (mid < t_hi);

        if (need_lo && need_hi) {
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * work.row_stride + sb;
                bfly_fwd_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy, w, n);
            }
            fft_targets_rec_slab(out_dst, work, st - 1u, base, shift, targets, t_lo, mid, sb, se, t);
            fft_targets_rec_slab(out_dst, work, st - 1u, base + half, shift, targets, mid, t_hi, sb, se, t);
        } else if (need_lo) {
            if (w != 0) {
                for (uint32_t i = 0; i < half; ++i) {
                    const size_t ox = static_cast<size_t>(base + i) * work.row_stride + sb;
                    const size_t oy = static_cast<size_t>(base + half + i) * work.row_stride + sb;
                    mul_add_gf16(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy, w, n);
                }
            }
            fft_targets_rec_slab(out_dst, work, st - 1u, base, shift, targets, t_lo, mid, sb, se, t);
        } else {
            const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * work.row_stride + sb;
                const size_t oy = static_cast<size_t>(base + half + i) * work.row_stride + sb;
                if (w1 == 0) {
                    std::memcpy(work.p[0] + oy, work.p[0] + ox, n);
                    std::memcpy(work.p[1] + oy, work.p[1] + ox, n);
                } else {
                    scale_gf16(work.p[0] + oy, work.p[1] + oy, work.p[0] + oy, work.p[1] + oy, w1, n);
                    xor_buf(work.p[0] + oy, work.p[0] + ox, n);
                    xor_buf(work.p[1] + oy, work.p[1] + ox, n);
                }
            }
            fft_targets_rec_slab(out_dst, work, st - 1u, base + half, shift, targets, mid, t_hi, sb, se, t);
        }
    }

    static void fft_targets_gf16(PlaneSlab out_dst, PlaneSlab work, ConstPlaneSlab src,
                                 uint32_t log_n, uint16_t shift,
                                 const uint32_t* sorted_targets, uint32_t num_targets,
                                 size_t byte_begin, size_t byte_end) noexcept {
        if (num_targets == 0 || byte_begin >= byte_end) return;
        const auto& t = tables();
        const uint32_t N = 1u << log_n;
        const size_t slab_b = choose_slab_bytes(N, 2);
        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            const size_t n = se - sb;
            if (work.p[0] != src.p[0] || work.row_stride != src.row_stride) {
                for (uint32_t i = 0; i < N; ++i) {
                    std::memcpy(work.p[0] + static_cast<size_t>(i) * work.row_stride + sb,
                                src.p[0] + static_cast<size_t>(i) * src.row_stride + sb, n);
                    std::memcpy(work.p[1] + static_cast<size_t>(i) * work.row_stride + sb,
                                src.p[1] + static_cast<size_t>(i) * src.row_stride + sb, n);
                }
            }
            fft_targets_rec_slab(out_dst, work, log_n, 0, shift, sorted_targets, 0, num_targets, sb, se, t);
        }
    }

    static void deriv_novel_rec(uint8_t* p0, size_t stride, uint32_t base, uint32_t len,
                                size_t sb, size_t n) noexcept {
        if (len <= 1u) {
            if (len == 1u) std::memset(p0 + static_cast<size_t>(base) * stride + sb, 0, n);
            return;
        }
        const uint32_t half = 1u << (31u - static_cast<uint32_t>(std::countl_zero(len - 1u)));
        deriv_novel_rec(p0, stride, base, half, sb, n);
        const uint32_t hi_len = len - half;
        for (uint32_t i = 0; i < hi_len; ++i) {
            xor_buf(p0 + static_cast<size_t>(base + i) * stride + sb,
                    p0 + static_cast<size_t>(base + half + i) * stride + sb, n);
        }
        deriv_novel_rec(p0, stride, base + half, hi_len, sb, n);
    }

    static void deriv_novel_plane(uint8_t* p0, size_t row_stride, uint32_t len,
                                  size_t byte_begin, size_t byte_end) noexcept {
        if (len == 0 || byte_begin >= byte_end) return;
        const size_t slab_b = choose_slab_bytes(len, 1);
        for (size_t sb = byte_begin; sb < byte_end; sb += slab_b) {
            const size_t se = std::min(sb + slab_b, byte_end);
            deriv_novel_rec(p0, row_stride, 0, len, sb, se - sb);
        }
    }

    static KernelTable make_table(Isa isa, const char* name) noexcept {
        return KernelTable{
            isa,
            name,
            xor_buf,
            scale_gf8,
            mul_add_gf8,
            scale_gf16,
            mul_add_gf16,
            scale_gf32,
            mul_add_gf32,
            matmul_gf8,
            matmul_gf16,
            fft_gf8,
            ifft_gf8,
            fft_gf16,
            ifft_gf16,
            fft_gf32,
            ifft_gf32,
            ifft_pruned_gf16,
            fft_subcoset_gf16,
            fft_targets_gf16,
            deriv_novel_plane,
            bfly_fwd_gf16,
            bfly_inv_gf16,
        };
    }
};

}  // namespace exp_kernels_detail
