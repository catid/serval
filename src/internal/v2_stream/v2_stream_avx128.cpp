// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// 3-operand VEX 128-bit AVX-128 (`vpshufb`/`vpxor`) v2_stream compute leaves covering M2-DEC, R4, T32, and T64.
// Strictly 128-bit VEX; ZERO 256-bit YMM / AVX2 / AVX-512 / GFNI / COMDAT / .init_array.

#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#if defined(SERVAL_HAS_AVX128_KERNELS) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)

#include "internal/kernels/avx128_isa_guard.hpp" 

#include <cstring>
#include <immintrin.h>

namespace {

#if defined(__clang__)
# define SERVAL_AVX128_NOVEC_LOOP _Pragma("clang loop vectorize(disable) unroll(disable)")
#elif defined(__GNUC__) && (__GNUC__ >= 14)
# define SERVAL_AVX128_NOVEC_LOOP _Pragma("GCC novector")
#else
# define SERVAL_AVX128_NOVEC_LOOP
#endif

SERVAL_NOINLINE void avx128_stream_zero_buf(uint8_t* dst, size_t nbytes) noexcept {
    __m128i z = _mm_setzero_si128();
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+x"(z));
#endif
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), z);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), z);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u), z);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u), z);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), z);
    }
    SERVAL_AVX128_NOVEC_LOOP
    for (; i < nbytes; ++i) {
        dst[i] = 0u;
    }
}

SERVAL_NOINLINE void avx128_stream_copy_buf(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    if (dst == src || nbytes == 0u) return;
    size_t i = 0u;
    for (; nbytes - i >= 64u; i += 64u) {
        __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u));
        __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32u));
        __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48u));
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+x"(v0), "+x"(v1), "+x"(v2), "+x"(v3));
#endif
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16u), v1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32u), v2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48u), v3);
    }
    for (; nbytes - i >= 16u; i += 16u) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+x"(v));
#endif
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
    }
    SERVAL_AVX128_NOVEC_LOOP
    for (; i < nbytes; ++i) {
        dst[i] = src[i];
    }
}

struct Avx128NibbleOps {
    static SERVAL_FORCE_INLINE void zero_bytes(uint8_t* dst, size_t n) noexcept {
        avx128_stream_zero_buf(dst, n);
    }
    static SERVAL_FORCE_INLINE void copy_bytes(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
        avx128_stream_copy_buf(dst, src, n);
    }
    using Vec = __m128i;
    using Vec16 = __m128i;
    static constexpr size_t kW = 16u;
    static constexpr uint32_t kLanes16 = 1u;
    static constexpr bool kLargeRegFile = false;
    static constexpr bool kHasMaskedTail = false;
    static SERVAL_FORCE_INLINE void deinterleave4_store(uint8_t* dst4, const uint8_t* s) noexcept {
        const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 0u)), shuf);
        const __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)), shuf);
        const __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)), shuf);
        const __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)), shuf);
        const __m128i t01_lo = _mm_unpacklo_epi32(s0, s1);
        const __m128i t23_lo = _mm_unpacklo_epi32(s2, s3);
        const __m128i t01_hi = _mm_unpackhi_epi32(s0, s1);
        const __m128i t23_hi = _mm_unpackhi_epi32(s2, s3);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst4 + 0u), _mm_unpacklo_epi64(t01_lo, t23_lo));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst4 + 16u), _mm_unpackhi_epi64(t01_lo, t23_lo));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst4 + 32u), _mm_unpacklo_epi64(t01_hi, t23_hi));
        _mm_store_si128(reinterpret_cast<__m128i*>(dst4 + 48u), _mm_unpackhi_epi64(t01_hi, t23_hi));
    }

    static SERVAL_FORCE_INLINE void deinterleave_u02_w13_pair(const uint8_t* s32, Vec& u02, Vec& w13) noexcept {
        const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        const __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s32 + 0u)), shuf);
        const __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s32 + 16u)), shuf);
        u02 = _mm_unpacklo_epi64(s0, s1);
        w13 = _mm_unpackhi_epi64(s0, s1);
    }
    static SERVAL_FORCE_INLINE void unscramble_02(Vec acc_a, Vec acc_b, Vec& y0, Vec& y2) noexcept {
        const __m128i a = _mm_shuffle_epi32(acc_a, _MM_SHUFFLE(3, 1, 2, 0));
        const __m128i b = _mm_shuffle_epi32(acc_b, _MM_SHUFFLE(3, 1, 2, 0));
        y0 = _mm_unpacklo_epi64(a, b);
        y2 = _mm_unpackhi_epi64(a, b);
    }

    struct Lut {
        __m128i lo;
        __m128i hi;
    };
    struct Split {
        __m128i lo;
        __m128i hi;
    };

    static SERVAL_FORCE_INLINE Lut load_lut(const uint8_t* lo, const uint8_t* hi) noexcept {
        return Lut{
            _mm_load_si128(reinterpret_cast<const __m128i*>(lo)),
            _mm_load_si128(reinterpret_cast<const __m128i*>(hi))
        };
    }
    static SERVAL_FORCE_INLINE Lut load_lut_streamed(const uint8_t* lo, const uint8_t* hi) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(lo), "+r"(hi));
#endif
        return load_lut(lo, hi);
    }
    static SERVAL_FORCE_INLINE Lut load_lut_lanes(const uint8_t* const lo_p[1],
                                                   const uint8_t* const hi_p[1]) noexcept {
        return load_lut(lo_p[0], hi_p[0]);
    }
    static SERVAL_FORCE_INLINE Vec loadu(const uint8_t* p) noexcept {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    }
    static SERVAL_FORCE_INLINE void storeu(uint8_t* p, Vec v) noexcept {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    }
    static SERVAL_FORCE_INLINE Vec zero() noexcept { return _mm_setzero_si128(); }
    static SERVAL_FORCE_INLINE Vec vxor(Vec a, Vec b) noexcept { return _mm_xor_si128(a, b); }
    static SERVAL_FORCE_INLINE Vec vxor3(Vec a, Vec b, Vec c) noexcept {
        return _mm_xor_si128(_mm_xor_si128(a, b), c);
    }
    static SERVAL_FORCE_INLINE Split split(Vec x) noexcept {
        const Vec m0f = _mm_set1_epi8(0x0F);
        return Split{
            _mm_and_si128(x, m0f),
            _mm_and_si128(_mm_srli_epi16(x, 4), m0f)
        };
    }
    static SERVAL_FORCE_INLINE Split split_xor(const Split& a, const Split& b) noexcept {
        return Split{_mm_xor_si128(a.lo, b.lo), _mm_xor_si128(a.hi, b.hi)};
    }
    static SERVAL_FORCE_INLINE Vec mul_split(const Split& s, const Lut& l) noexcept {
        return _mm_xor_si128(_mm_shuffle_epi8(l.lo, s.lo), _mm_shuffle_epi8(l.hi, s.hi));
    }
    static SERVAL_FORCE_INLINE Vec madd_split(Vec acc, const Split& s, const Lut& l) noexcept {
        return _mm_xor_si128(acc, mul_split(s, l));
    }
    static SERVAL_FORCE_INLINE void madd_split_both(Vec& a0, Vec& a1, const Split& s, const Lut& l) noexcept {
        const Vec m = mul_split(s, l);
        a0 = _mm_xor_si128(a0, m);
        a1 = _mm_xor_si128(a1, m);
    }
    static SERVAL_FORCE_INLINE void prefetch_r(const uint8_t* p) noexcept {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    }

    static SERVAL_FORCE_INLINE Vec load_pkt_lanes16(const uint8_t* const* srcs, uint32_t, size_t off) noexcept {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[0] + off));
    }
static SERVAL_FORCE_INLINE Vec16 hsum_lanes16(Vec v) noexcept { return v; }
    static SERVAL_FORCE_INLINE Vec16 loadu16(const uint8_t* p) noexcept { return loadu(p); }
    static SERVAL_FORCE_INLINE void storeu16(uint8_t* p, Vec16 v) noexcept { storeu(p, v); }
static SERVAL_FORCE_INLINE Vec16 vxor16(Vec16 a, Vec16 b) noexcept { return _mm_xor_si128(a, b); }
};

#include "internal/v2_stream/v2_stream_nibble_impl.hpp"

}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_avx128(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b<Avx128NibbleOps>(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf32_64b_indexed_avx128(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    impl_tiny_dot_gf32_64b_indexed<Avx128NibbleOps>(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf32_64b_avx128(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
    impl_tiny_scale_gf32_64b<Avx128NibbleOps>(dst, src, c32, accumulate);
}
void stream_dot_gf16_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf16_1dst<Avx128NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_v3_eval_cache_avx128(uint8_t* dst, const uint8_t* wire_or_null, uint8_t* crt_base, const uint8_t* const* crt_ptrs_or_null, const uint8_t* crt_coeffs, uint32_t crt_cnt, uint8_t* mom_base, const uint16_t* wm16, const uint8_t* const* patch_srcs, const uint16_t* patch_s0, const uint16_t* patch_s1, const uint16_t* patch_s2, const uint16_t* patch_yp4, uint32_t patch_cnt, size_t coded_bytes, bool reverse_strips) noexcept {
    impl_stream_v3_eval_cache<Avx128NibbleOps>(dst, wire_or_null, crt_base, crt_ptrs_or_null, crt_coeffs, crt_cnt, mom_base, wm16, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes, reverse_strips);
}
void stream_v3_add_src_slide_avx128(uint8_t* raw_p, uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2, uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2, uint8_t* mom_base, const uint8_t* data, const uint16_t* ev_ypows4, const uint16_t* in_ypows4, size_t coded_bytes) noexcept {
    impl_stream_v3_add_src_slide<Avx128NibbleOps>(raw_p, ev_b0, ev_b1, ev_b2, in_b0, in_b1, in_b2, mom_base, data, ev_ypows4, in_ypows4, coded_bytes);
}
void stream_v3_patch_cache_batch_avx128(uint8_t* crt_base, uint8_t* mom_base, const uint8_t* const* srcs, const uint16_t* slot0s, const uint16_t* slot1s, const uint16_t* slot2s, const uint16_t* ypows4_flat, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_v3_patch_cache_batch<Avx128NibbleOps>(crt_base, mom_base, srcs, slot0s, slot1s, slot2s, ypows4_flat, cnt, coded_bytes);
}
void stream_dot_gf8_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf8_1dst<Avx128NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_xor_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_xor_1dst<Avx128NibbleOps>(dst, srcs, cnt, coded_bytes, accumulate);
}
void stream_xor3_buf_avx128(uint8_t* dst, const uint8_t* src_a, const uint8_t* src_b, size_t coded_bytes) noexcept {
    impl_stream_xor3_buf<Avx128NibbleOps>(dst, src_a, src_b, coded_bytes);
}
void stream_scale_gf8_1src_avx128(uint8_t* dst, const uint8_t* src, uint8_t c8, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf8_1src<Avx128NibbleOps>(dst, src, c8, coded_bytes, accumulate);
}
void stream_mul_add_gf8_1src_avx128(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint8_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf8_1src<Avx128NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_scale_gf16_1src_avx128(uint8_t* dst, const uint8_t* src, uint16_t c16, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf16_1src<Avx128NibbleOps>(dst, src, c16, coded_bytes, accumulate);
}
void stream_mul_add_gf16_1src_avx128(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint16_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf16_1src<Avx128NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

void stream_dot_gf32_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf32_1dst<Avx128NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_mul_add_gf32_1src_avx128(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint32_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<Avx128NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_uep_dot_gf32_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t plane_stride, size_t q_simd, bool accumulate) noexcept {
    impl_stream_uep_dot_gf32_1dst<Avx128NibbleOps>(dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}
void stream_uep_gf8_to_gf32_dot_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8, const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride, size_t dst_qwire, bool accumulate) noexcept {
    impl_stream_uep_gf8_to_gf32_dot_1dst<Avx128NibbleOps>(dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
}

void stream_deinterleave4_avx128(uint8_t* SERVAL_RESTRICT d0,
                                 uint8_t* SERVAL_RESTRICT d1,
                                 uint8_t* SERVAL_RESTRICT d2,
                                 uint8_t* SERVAL_RESTRICT d3,
                                 const uint8_t* SERVAL_RESTRICT src,
                                 size_t n_quads) noexcept {
    const __m128i shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    size_t k = 0u;
    for (; k + 16u <= n_quads; k += 16u) {
        const uint8_t* const s = src + (k << 2u);
        const __m128i s0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 0u)), shuf);
        const __m128i s1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16u)), shuf);
        const __m128i s2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32u)), shuf);
        const __m128i s3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48u)), shuf);
        const __m128i t01_lo = _mm_unpacklo_epi32(s0, s1);
        const __m128i t23_lo = _mm_unpacklo_epi32(s2, s3);
        const __m128i t01_hi = _mm_unpackhi_epi32(s0, s1);
        const __m128i t23_hi = _mm_unpackhi_epi32(s2, s3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d0 + k), _mm_unpacklo_epi64(t01_lo, t23_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d1 + k), _mm_unpackhi_epi64(t01_lo, t23_lo));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d2 + k), _mm_unpacklo_epi64(t01_hi, t23_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d3 + k), _mm_unpackhi_epi64(t01_hi, t23_hi));
    }
    SERVAL_AVX128_NOVEC_LOOP
    for (; k < n_quads; ++k) {
        const size_t b = k << 2u;
        d0[k] = src[b + 0u];
        d1[k] = src[b + 1u];
        d2[k] = src[b + 2u];
        d3[k] = src[b + 3u];
    }
}


void stream_uep_xor_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs,
                               uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    nibble_stream_uep_xor_1dst<Avx128NibbleOps>(dst, srcs, cnt, nbytes, accumulate);
}


void stream_uep_gf8_varlen_dot_1dst_avx128(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    nibble_stream_uep_gf8_varlen_dot_1dst<Avx128NibbleOps>(
        dst, srcs, src_qsimd8, coeffs, cnt, nbytes, accumulate);
}


bool stream_is_zero_buf_avx128(const uint8_t* p, size_t n) noexcept {
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        const __m128i v0 = _mm_or_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i)),
                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + 16u)));
        const __m128i v1 = _mm_or_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + 32u)),
                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + 48u)));
        a0 = _mm_or_si128(a0, v0);
        a1 = _mm_or_si128(a1, v1);
    }
    __m128i acc = _mm_or_si128(a0, a1);
    for (; i + 16u <= n; i += 16u) {
        acc = _mm_or_si128(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i)));
    }
    alignas(16) uint64_t tmp[2];
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp), acc);
    if ((tmp[0] | tmp[1]) != 0u) return false;
    uint8_t tail = 0u;
    SERVAL_AVX128_NOVEC_LOOP
    for (; i < n; ++i) {
        tail = static_cast<uint8_t>(tail | p[i]);
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : "+r"(tail));
#endif
    }
    return tail == 0u;
}

}  // namespace serval::v2::stream

#endif
