// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Non-GFNI AVX-512F+BW+VL+DQ (`vpshufb` + `vpternlogq`) v2_stream compute leaves
// covering M2-DEC, R4, T32, and T64.
// Strictly ZERO GFNI / VPCLMULQDQ / VBMI / VAES / COMDAT / .init_array.

#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#if defined(SERVAL_HAS_AVX512_KERNELS) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)

#if defined(__GFNI__) || defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(SERVAL_TU_AVX512_GFNI)
# error "v2_stream_avx512.cpp must NOT be compiled with GFNI or PCLMUL/VPCLMULQDQ"
#endif

#include <cstring>
#include <immintrin.h>

namespace {

struct Avx512NibbleOps {
    using Vec = __m512i;
    using Vec16 = __m128i;
    static constexpr size_t kW = 64u;
    static constexpr uint32_t kLanes16 = 4u;
    static constexpr bool kLargeRegFile = true;
    static constexpr bool kHasMaskedTail = true;
    using Mask = __mmask64;

    static SERVAL_FORCE_INLINE Mask tail_mask(size_t rem) noexcept {
        return static_cast<__mmask64>((uint64_t{1ull} << rem) - 1ull);
    }
    static SERVAL_FORCE_INLINE Vec maskz_loadu(Mask m, const uint8_t* p) noexcept {
        return _mm512_maskz_loadu_epi8(m, p);
    }
    static SERVAL_FORCE_INLINE void mask_storeu(uint8_t* p, Mask m, Vec v) noexcept {
        _mm512_mask_storeu_epi8(p, m, v);
    }
    static SERVAL_FORCE_INLINE void deinterleave4_vecs(const uint8_t* s,
                                                       Vec& v0, Vec& v2,
                                                       Vec& v1, Vec& v3) noexcept {
        const __m128i sh16 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const __m512i shuf = _mm512_broadcast_i32x4(sh16);
        const __m512i perm512 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 0u), shuf);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 64u), shuf);
        const __m512i s2 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 128u), shuf);
        const __m512i s3 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 192u), shuf);
        const __m512i t01_lo = _mm512_unpacklo_epi32(s0, s1);
        const __m512i t23_lo = _mm512_unpacklo_epi32(s2, s3);
        const __m512i t01_hi = _mm512_unpackhi_epi32(s0, s1);
        const __m512i t23_hi = _mm512_unpackhi_epi32(s2, s3);
        v0 = _mm512_permutexvar_epi32(perm512, _mm512_unpacklo_epi64(t01_lo, t23_lo));
        v2 = _mm512_permutexvar_epi32(perm512, _mm512_unpackhi_epi64(t01_lo, t23_lo));
        v1 = _mm512_permutexvar_epi32(perm512, _mm512_unpacklo_epi64(t01_hi, t23_hi));
        v3 = _mm512_permutexvar_epi32(perm512, _mm512_unpackhi_epi64(t01_hi, t23_hi));
    }

    static SERVAL_FORCE_INLINE void deinterleave_u02_w13_pair(const uint8_t* s128, Vec& u02, Vec& w13) noexcept {
        const __m128i sh16 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const __m512i shuf = _mm512_broadcast_i32x4(sh16);
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s128 + 0u), shuf);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s128 + 64u), shuf);
        u02 = _mm512_unpacklo_epi64(s0, s1);
        w13 = _mm512_unpackhi_epi64(s0, s1);
    }
    static SERVAL_FORCE_INLINE void unscramble_02(Vec acc_a, Vec acc_b, Vec& y0, Vec& y2) noexcept {
        const __m512i k0 = _mm512_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14, 16, 20, 24, 28, 18, 22, 26, 30);
        const __m512i k2 = _mm512_setr_epi32(1, 5, 9, 13, 3, 7, 11, 15, 17, 21, 25, 29, 19, 23, 27, 31);
        y0 = _mm512_permutex2var_epi32(acc_a, k0, acc_b);
        y2 = _mm512_permutex2var_epi32(acc_a, k2, acc_b);
    }

    struct Lut {
        __m512i lo;
        __m512i hi;
    };
    struct Split {
        __m512i lo;
        __m512i hi;
    };

    static SERVAL_FORCE_INLINE Vec16 load_lut16(const uint8_t* p) noexcept {
        return _mm_load_si128(reinterpret_cast<const __m128i*>(p));
    }
    static SERVAL_FORCE_INLINE Lut bcast_lut16(Vec16 lo16, Vec16 hi16) noexcept {
        return Lut{_mm512_broadcast_i32x4(lo16), _mm512_broadcast_i32x4(hi16)};
    }
    static SERVAL_FORCE_INLINE Lut load_lut(const uint8_t* lo, const uint8_t* hi) noexcept {
        return Lut{
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lo))),
            _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(hi)))
        };
    }
    static SERVAL_FORCE_INLINE Lut load_lut_streamed(const uint8_t* lo, const uint8_t* hi) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(lo), "+r"(hi));
#endif
        return load_lut(lo, hi);
    }
    static SERVAL_FORCE_INLINE Lut load_lut_lanes(const uint8_t* const lo_p[4],
                                                   const uint8_t* const hi_p[4]) noexcept {
        __m512i lo = _mm512_castsi128_si512(_mm_load_si128(reinterpret_cast<const __m128i*>(lo_p[0])));
        lo = _mm512_inserti32x4(lo, _mm_load_si128(reinterpret_cast<const __m128i*>(lo_p[1])), 1);
        lo = _mm512_inserti32x4(lo, _mm_load_si128(reinterpret_cast<const __m128i*>(lo_p[2])), 2);
        lo = _mm512_inserti32x4(lo, _mm_load_si128(reinterpret_cast<const __m128i*>(lo_p[3])), 3);
        __m512i hi = _mm512_castsi128_si512(_mm_load_si128(reinterpret_cast<const __m128i*>(hi_p[0])));
        hi = _mm512_inserti32x4(hi, _mm_load_si128(reinterpret_cast<const __m128i*>(hi_p[1])), 1);
        hi = _mm512_inserti32x4(hi, _mm_load_si128(reinterpret_cast<const __m128i*>(hi_p[2])), 2);
        hi = _mm512_inserti32x4(hi, _mm_load_si128(reinterpret_cast<const __m128i*>(hi_p[3])), 3);
        return Lut{lo, hi};
    }
    static SERVAL_FORCE_INLINE Vec loadu(const uint8_t* p) noexcept {
        return _mm512_loadu_si512(reinterpret_cast<const void*>(p));
    }
    static SERVAL_FORCE_INLINE void storeu(uint8_t* p, Vec v) noexcept {
        _mm512_storeu_si512(reinterpret_cast<void*>(p), v);
    }
    static SERVAL_FORCE_INLINE Vec zero() noexcept { return _mm512_setzero_si512(); }
    static SERVAL_FORCE_INLINE Vec vxor(Vec a, Vec b) noexcept { return _mm512_xor_si512(a, b); }
    static SERVAL_FORCE_INLINE Vec vxor3(Vec a, Vec b, Vec c) noexcept {
        return _mm512_ternarylogic_epi64(a, b, c, 0x96);
    }
    static SERVAL_FORCE_INLINE Split split(Vec x) noexcept {
        const Vec m0f = _mm512_set1_epi8(0x0F);
        return Split{
            _mm512_and_si512(x, m0f),
            _mm512_and_si512(_mm512_srli_epi16(x, 4), m0f)
        };
    }
    static SERVAL_FORCE_INLINE Split split_xor(const Split& a, const Split& b) noexcept {
        return Split{_mm512_xor_si512(a.lo, b.lo), _mm512_xor_si512(a.hi, b.hi)};
    }
    static SERVAL_FORCE_INLINE Vec mul_split(const Split& s, const Lut& l) noexcept {
        return _mm512_xor_si512(_mm512_shuffle_epi8(l.lo, s.lo), _mm512_shuffle_epi8(l.hi, s.hi));
    }
    static SERVAL_FORCE_INLINE Vec madd_split(Vec acc, const Split& s, const Lut& l) noexcept {
        return _mm512_ternarylogic_epi64(
            acc, _mm512_shuffle_epi8(l.lo, s.lo), _mm512_shuffle_epi8(l.hi, s.hi), 0x96);
    }
    static SERVAL_FORCE_INLINE void madd_split_both(Vec& a0, Vec& a1, const Split& s, const Lut& l) noexcept {
        const Vec p_lo = _mm512_shuffle_epi8(l.lo, s.lo);
        const Vec p_hi = _mm512_shuffle_epi8(l.hi, s.hi);
        a0 = _mm512_ternarylogic_epi64(a0, p_lo, p_hi, 0x96);
        a1 = _mm512_ternarylogic_epi64(a1, p_lo, p_hi, 0x96);
    }
    static SERVAL_FORCE_INLINE void prefetch_r(const uint8_t* p) noexcept {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    }

    static SERVAL_FORCE_INLINE Vec load_pkt_lanes16(const uint8_t* const* srcs, uint32_t rem, size_t off) noexcept {
        const __m128i z = _mm_setzero_si128();
        __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[0] + off)));
        v = _mm512_inserti32x4(v, (rem > 1u) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[1] + off)) : z, 1);
        v = _mm512_inserti32x4(v, (rem > 2u) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[2] + off)) : z, 2);
        v = _mm512_inserti32x4(v, (rem > 3u) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[3] + off)) : z, 3);
        return v;
    }
static SERVAL_FORCE_INLINE Vec16 hsum_lanes16(Vec v) noexcept {
        const __m256i v256 = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        return _mm_xor_si128(_mm256_castsi256_si128(v256), _mm256_extracti128_si256(v256, 1));
    }
    static SERVAL_FORCE_INLINE Vec16 loadu16(const uint8_t* p) noexcept {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    }
    static SERVAL_FORCE_INLINE void storeu16(uint8_t* p, Vec16 v) noexcept {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    }
static SERVAL_FORCE_INLINE Vec16 vxor16(Vec16 a, Vec16 b) noexcept { return _mm_xor_si128(a, b); }
};

#include "internal/v2_stream/v2_stream_nibble_impl.hpp"

}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_avx512(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b<Avx512NibbleOps>(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf32_64b_indexed_avx512(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b_indexed<Avx512NibbleOps>(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf32_64b_avx512(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
    impl_tiny_scale_gf32_64b<Avx512NibbleOps>(dst, src, c32, accumulate);
}
void stream_dot_gf16_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf16_1dst<Avx512NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_v3_eval_cache_avx512(uint8_t* dst, const uint8_t* wire_or_null, uint8_t* crt_base, const uint8_t* const* crt_ptrs_or_null, const uint8_t* crt_coeffs, uint32_t crt_cnt, uint8_t* mom_base, const uint16_t* wm16, const uint8_t* const* patch_srcs, const uint16_t* patch_s0, const uint16_t* patch_s1, const uint16_t* patch_s2, const uint16_t* patch_yp4, uint32_t patch_cnt, size_t coded_bytes, bool reverse_strips) noexcept {
    impl_stream_v3_eval_cache<Avx512NibbleOps>(dst, wire_or_null, crt_base, crt_ptrs_or_null, crt_coeffs, crt_cnt, mom_base, wm16, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes, reverse_strips);
}
void stream_v3_add_src_slide_avx512(uint8_t* raw_p, uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2, uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2, uint8_t* mom_base, const uint8_t* data, const uint16_t* ev_ypows4, const uint16_t* in_ypows4, size_t coded_bytes) noexcept {
    impl_stream_v3_add_src_slide<Avx512NibbleOps>(raw_p, ev_b0, ev_b1, ev_b2, in_b0, in_b1, in_b2, mom_base, data, ev_ypows4, in_ypows4, coded_bytes);
}
void stream_v3_patch_cache_batch_avx512(uint8_t* crt_base, uint8_t* mom_base, const uint8_t* const* srcs, const uint16_t* slot0s, const uint16_t* slot1s, const uint16_t* slot2s, const uint16_t* ypows4_flat, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_v3_patch_cache_batch<Avx512NibbleOps>(crt_base, mom_base, srcs, slot0s, slot1s, slot2s, ypows4_flat, cnt, coded_bytes);
}
void stream_dot_gf8_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf8_1dst<Avx512NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_xor_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_xor_1dst<Avx512NibbleOps>(dst, srcs, cnt, coded_bytes, accumulate);
}
void stream_xor3_buf_avx512(uint8_t* dst, const uint8_t* src_a, const uint8_t* src_b, size_t coded_bytes) noexcept {
    impl_stream_xor3_buf<Avx512NibbleOps>(dst, src_a, src_b, coded_bytes);
}
void stream_scale_gf8_1src_avx512(uint8_t* dst, const uint8_t* src, uint8_t c8, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf8_1src<Avx512NibbleOps>(dst, src, c8, coded_bytes, accumulate);
}
void stream_mul_add_gf8_1src_avx512(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint8_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf8_1src<Avx512NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_scale_gf16_1src_avx512(uint8_t* dst, const uint8_t* src, uint16_t c16, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf16_1src<Avx512NibbleOps>(dst, src, c16, coded_bytes, accumulate);
}
void stream_mul_add_gf16_1src_avx512(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint16_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf16_1src<Avx512NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

void stream_dot_gf32_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf32_1dst<Avx512NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_mul_add_gf32_1src_avx512(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint32_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<Avx512NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_uep_dot_gf32_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t plane_stride, size_t q_simd, bool accumulate) noexcept {
    impl_stream_uep_dot_gf32_1dst<Avx512NibbleOps>(dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}
void stream_uep_gf8_to_gf32_dot_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8, const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride, size_t dst_qwire, bool accumulate) noexcept {
    impl_stream_uep_gf8_to_gf32_dot_1dst<Avx512NibbleOps>(dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
}

void stream_deinterleave2_avx512(uint8_t* SERVAL_RESTRICT p0, uint8_t* SERVAL_RESTRICT p1,
                                 const uint8_t* SERVAL_RESTRICT src, size_t n_pairs) noexcept {
    const __m128i sh16 = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m512i shuf = _mm512_broadcast_i32x4(sh16);
    const __m512i idx_ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    size_t k = 0u;
    for (; k + 64u <= n_pairs; k += 64u) {
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + 2u * k), shuf);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + 2u * k + 64u), shuf);
        _mm512_storeu_si512(p0 + k, _mm512_permutex2var_epi64(s0, idx_ev, s1));
        _mm512_storeu_si512(p1 + k, _mm512_permutex2var_epi64(s0, idx_od, s1));
    }
    if (k + 32u <= n_pairs) {
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(src + 2u * k), shuf);
        const __m512i ev = _mm512_permutexvar_epi64(idx_ev, s0);
        const __m512i od = _mm512_permutexvar_epi64(idx_od, s0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + k), _mm512_castsi512_si256(ev));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + k), _mm512_castsi512_si256(od));
        k += 32u;
    }
    if (k + 16u <= n_pairs) {
        const __m256i sh256 = _mm512_castsi512_si256(shuf);
        const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2u * k)), sh256);
        const __m128i lo = _mm256_castsi256_si128(s0);
        const __m128i hi = _mm256_extracti128_si256(s0, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + k), _mm_unpacklo_epi64(lo, hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p1 + k), _mm_unpackhi_epi64(lo, hi));
        k += 16u;
    }
    for (; k < n_pairs; ++k) {
        p0[k] = src[2u * k];
        p1[k] = src[2u * k + 1u];
    }
}

void stream_deinterleave4_avx512(uint8_t* SERVAL_RESTRICT d0,
                                 uint8_t* SERVAL_RESTRICT d1,
                                 uint8_t* SERVAL_RESTRICT d2,
                                 uint8_t* SERVAL_RESTRICT d3,
                                 const uint8_t* SERVAL_RESTRICT src,
                                 size_t n_quads) noexcept {
    const __m128i sh16 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i shuf = _mm512_broadcast_i32x4(sh16);
    const __m512i perm512 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    size_t k = 0u;
    for (; k + 64u <= n_quads; k += 64u) {
        const uint8_t* const s = src + (k << 2u);
        const __m512i s0 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 0u), shuf);
        const __m512i s1 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 64u), shuf);
        const __m512i s2 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 128u), shuf);
        const __m512i s3 = _mm512_shuffle_epi8(_mm512_loadu_si512(s + 192u), shuf);
        const __m512i t01_lo = _mm512_unpacklo_epi32(s0, s1);
        const __m512i t23_lo = _mm512_unpacklo_epi32(s2, s3);
        const __m512i t01_hi = _mm512_unpackhi_epi32(s0, s1);
        const __m512i t23_hi = _mm512_unpackhi_epi32(s2, s3);
        _mm512_storeu_si512(d0 + k, _mm512_permutexvar_epi32(perm512, _mm512_unpacklo_epi64(t01_lo, t23_lo)));
        _mm512_storeu_si512(d1 + k, _mm512_permutexvar_epi32(perm512, _mm512_unpackhi_epi64(t01_lo, t23_lo)));
        _mm512_storeu_si512(d2 + k, _mm512_permutexvar_epi32(perm512, _mm512_unpacklo_epi64(t01_hi, t23_hi)));
        _mm512_storeu_si512(d3 + k, _mm512_permutexvar_epi32(perm512, _mm512_unpackhi_epi64(t01_hi, t23_hi)));
    }
    if (k + 32u <= n_quads) {
        const __m256i sh256 = _mm512_castsi512_si256(shuf);
        const __m256i perm256 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const uint8_t* const s = src + (k << 2u);
        const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 0u)), sh256);
        const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 32u)), sh256);
        const __m256i s2 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64u)), sh256);
        const __m256i s3 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 96u)), sh256);
        const __m256i t01_lo = _mm256_unpacklo_epi32(s0, s1);
        const __m256i t23_lo = _mm256_unpacklo_epi32(s2, s3);
        const __m256i t01_hi = _mm256_unpackhi_epi32(s0, s1);
        const __m256i t23_hi = _mm256_unpackhi_epi32(s2, s3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + k), _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_lo, t23_lo), perm256));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + k), _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_lo, t23_lo), perm256));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d2 + k), _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_hi, t23_hi), perm256));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d3 + k), _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_hi, t23_hi), perm256));
        k += 32u;
    }
    if (k + 16u <= n_quads) {
        const uint8_t* const s = src + (k << 2u);
        const __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 0u)), sh16);
        const __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)), sh16);
        const __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)), sh16);
        const __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)), sh16);
        const __m128i t01_lo = _mm_unpacklo_epi32(s0, s1);
        const __m128i t23_lo = _mm_unpacklo_epi32(s2, s3);
        const __m128i t01_hi = _mm_unpackhi_epi32(s0, s1);
        const __m128i t23_hi = _mm_unpackhi_epi32(s2, s3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + k), _mm_unpacklo_epi64(t01_lo, t23_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + k), _mm_unpackhi_epi64(t01_lo, t23_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + k), _mm_unpacklo_epi64(t01_hi, t23_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + k), _mm_unpackhi_epi64(t01_hi, t23_hi));
        k += 16u;
    }
    for (; k < n_quads; ++k) {
        const size_t b = k << 2u;
        d0[k] = src[b + 0u];
        d1[k] = src[b + 1u];
        d2[k] = src[b + 2u];
        d3[k] = src[b + 3u];
    }
}


void stream_uep_xor_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs,
                               uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    nibble_stream_uep_xor_1dst<Avx512NibbleOps>(dst, srcs, cnt, nbytes, accumulate);
}


void stream_uep_gf8_varlen_dot_1dst_avx512(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    nibble_stream_uep_gf8_varlen_dot_1dst<Avx512NibbleOps>(
        dst, srcs, src_qsimd8, coeffs, cnt, nbytes, accumulate);
}


bool stream_is_zero_buf_avx512(const uint8_t* p, size_t n) noexcept {
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    size_t i = 0u;
    for (; i + 128u <= n; i += 128u) {
        a0 = _mm512_or_si512(a0, _mm512_loadu_si512(p + i));
        a1 = _mm512_or_si512(a1, _mm512_loadu_si512(p + i + 64u));
    }
    __m512i acc = _mm512_or_si512(a0, a1);
    if (i + 64u <= n) {
        acc = _mm512_or_si512(acc, _mm512_loadu_si512(p + i));
        i += 64u;
    }
    if (i < n) {
        const __mmask64 mk = (UINT64_C(1) << (n - i)) - 1ULL;
        acc = _mm512_or_si512(acc, _mm512_maskz_loadu_epi8(mk, p + i));
    }
    return _mm512_test_epi64_mask(acc, acc) == 0u;
}

}  // namespace serval::v2::stream

#endif
