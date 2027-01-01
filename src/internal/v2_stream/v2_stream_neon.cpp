// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline ARMv8.0-A ASIMD NEON (`vqtbl1q_u8` + `vmull_p8` + `veorq_u8`) v2_stream compute leaves
// covering M2-DEC, R4, T32, and T64.
// Strictly portable ARMv8.0-A: ZERO EOR3/SHA3, ZERO CRYPTO/AES/PMULL64, ZERO SVE/SME,
// ZERO COMDAT, ZERO weak FUNC, ZERO .init_array.

#if defined(SERVAL_SVE2)
#include "../../serval_sve2.hpp"
#endif
#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64))

#define SERVAL_NEON_NO_SHA3 1
#if !defined(SERVAL_SWIFTPM_BUILD) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) || \
    defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_ATOMICS) || \
    defined(__ARM_FEATURE_SHA3) || defined(__ARM_FEATURE_SHA512) || \
    defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || \
    defined(__ARM_FEATURE_FP16_FML) || defined(__ARM_FEATURE_SM3) || \
    defined(__ARM_FEATURE_SM4) || defined(__ARM_FEATURE_MATMUL_INT8) || \
    defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_SVE) || \
    defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "v2_stream_neon.cpp: portable ARM64 builds must target baseline ARMv8.0-A ASIMD (no +sha3/+crypto/+lse/SVE/SME)"
#endif

#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

namespace {
inline namespace v2_neon_v80 {

#include "internal/v2_stream/v2_stream_arm64_impl.hpp"

}  // namespace v2_neon_v80
}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    arm64_tiny_dot_gf32_64b(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf32_64b_indexed_neon(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    arm64_tiny_dot_gf32_64b_indexed(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf32_64b_neon(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
    arm64_tiny_scale_gf32_64b(dst, src, c32, accumulate);
}
void stream_dot_gf16_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    arm64_stream_dot_gf16_1dst(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_v3_eval_cache_neon(uint8_t* dst, const uint8_t* wire_or_null, uint8_t* crt_base, const uint8_t* const* crt_ptrs_or_null, const uint8_t* crt_coeffs, uint32_t crt_cnt, uint8_t* mom_base, const uint16_t* wm16, const uint8_t* const* patch_srcs, const uint16_t* patch_s0, const uint16_t* patch_s1, const uint16_t* patch_s2, const uint16_t* patch_yp4, uint32_t patch_cnt, size_t coded_bytes, bool reverse_strips) noexcept {
    arm64_stream_v3_eval_cache(dst, wire_or_null, crt_base, crt_ptrs_or_null, crt_coeffs, crt_cnt, mom_base, wm16, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes, reverse_strips);
}
void stream_v3_add_src_slide_neon(uint8_t* raw_p, uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2, uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2, uint8_t* mom_base, const uint8_t* data, const uint16_t* ev_ypows4, const uint16_t* in_ypows4, size_t coded_bytes) noexcept {
    impl_stream_v3_add_src_slide<Arm64NibbleOps>(raw_p, ev_b0, ev_b1, ev_b2, in_b0, in_b1, in_b2, mom_base, data, ev_ypows4, in_ypows4, coded_bytes);
}
void stream_v3_patch_cache_batch_neon(uint8_t* crt_base, uint8_t* mom_base, const uint8_t* const* srcs, const uint16_t* slot0s, const uint16_t* slot1s, const uint16_t* slot2s, const uint16_t* ypows4_flat, uint32_t cnt, size_t coded_bytes) noexcept {
    arm64_stream_v3_patch_cache_batch(crt_base, mom_base, srcs, slot0s, slot1s, slot2s, ypows4_flat, cnt, coded_bytes);
}
void stream_dot_gf8_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    arm64_stream_dot_gf8_1dst(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_xor_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_xor_1dst<Arm64NibbleOps>(dst, srcs, cnt, coded_bytes, accumulate);
}
void stream_xor3_buf_neon(uint8_t* dst, const uint8_t* src_a, const uint8_t* src_b, size_t coded_bytes) noexcept {
    impl_stream_xor3_buf<Arm64NibbleOps>(dst, src_a, src_b, coded_bytes);
}
void stream_scale_gf8_1src_neon(uint8_t* dst, const uint8_t* src, uint8_t c8, size_t coded_bytes, bool accumulate) noexcept {
#if defined(SERVAL_SVE2)
    if (c8 > 1u && coded_bytes >= 256u && serval_sve2::available())
        return serval_sve2::multiply(dst, src, coded_bytes, kNibble.entry[c8].lo, kNibble.entry[c8].hi, accumulate);
#endif
    impl_stream_scale_gf8_1src<Arm64NibbleOps>(dst, src, c8, coded_bytes, accumulate);
}
void stream_mul_add_gf8_1src_neon(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint8_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
#if defined(SERVAL_SVE2)
    if (accumulate && cnt == 5u && coded_bytes >= 256u && coeffs[0] == 1u &&
        dsts[1] == dsts[0] + coded_bytes && dsts[2] == dsts[0] + 2u * coded_bytes &&
        dsts[3] == dsts[0] + 3u * coded_bytes && dsts[4] == dsts[0] + 4u * coded_bytes &&
        serval_sve2::available_wide()) {
        const uint8_t* lut[8];
        for (unsigned j = 0u; j < 4u; ++j) {
            lut[2u * j] = kNibble.entry[coeffs[j + 1u]].lo;
            lut[2u * j + 1u] = kNibble.entry[coeffs[j + 1u]].hi;
        }
        return serval_sve2::r4(dsts[0], src, coded_bytes, lut);
    }
#endif
    impl_stream_mul_add_gf8_1src<Arm64NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_scale_gf16_1src_neon(uint8_t* dst, const uint8_t* src, uint16_t c16, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf16_1src<Arm64NibbleOps>(dst, src, c16, coded_bytes, accumulate);
}
void stream_mul_add_gf16_1src_neon(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint16_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf16_1src<Arm64NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

void stream_dot_gf32_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    arm64_stream_dot_gf32_1dst(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_mul_add_gf32_1src_neon(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint32_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<Arm64NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_uep_dot_gf32_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t plane_stride, size_t q_simd, bool accumulate) noexcept {
    arm64_stream_uep_dot_gf32_1dst(dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}
void stream_uep_gf8_to_gf32_dot_1dst_neon(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8, const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride, size_t dst_qwire, bool accumulate) noexcept {
    arm64_stream_uep_gf8_to_gf32_dot_1dst(dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
}

void stream_deinterleave4_neon(uint8_t* SERVAL_RESTRICT d0,
                               uint8_t* SERVAL_RESTRICT d1,
                               uint8_t* SERVAL_RESTRICT d2,
                               uint8_t* SERVAL_RESTRICT d3,
                               const uint8_t* SERVAL_RESTRICT src,
                               size_t n_quads) noexcept {
    size_t k = 0u;
    for (; k + 16u <= n_quads; k += 16u) {
        const uint8_t* const s = src + (k << 2u);
        const uint8x16_t a = vld1q_u8(s + 0u);
        const uint8x16_t b = vld1q_u8(s + 16u);
        const uint8x16_t c = vld1q_u8(s + 32u);
        const uint8x16_t d = vld1q_u8(s + 48u);
        const uint8x16_t ev01 = vuzp1q_u8(a, b);
        const uint8x16_t od01 = vuzp2q_u8(a, b);
        const uint8x16_t ev23 = vuzp1q_u8(c, d);
        const uint8x16_t od23 = vuzp2q_u8(c, d);
        vst1q_u8(d0 + k, vuzp1q_u8(ev01, ev23));
        vst1q_u8(d1 + k, vuzp1q_u8(od01, od23));
        vst1q_u8(d2 + k, vuzp2q_u8(ev01, ev23));
        vst1q_u8(d3 + k, vuzp2q_u8(od01, od23));
    }
    for (; k < n_quads; ++k) {
        const size_t b = k << 2u;
        d0[k] = src[b + 0u];
        d1[k] = src[b + 1u];
        d2[k] = src[b + 2u];
        d3[k] = src[b + 3u];
    }
}


void stream_uep_xor_1dst_neon(uint8_t* dst, const uint8_t* const* srcs,
                              uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    arm64_stream_uep_xor_1dst(dst, srcs, cnt, nbytes, accumulate);
}

void stream_uep_gf8_varlen_dot_1dst_neon(
    uint8_t* dst, const uint8_t* const* srcs,
    const uint16_t* src_qsimd8, const uint8_t* coeffs,
    uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    arm64_stream_uep_gf8_varlen_dot_1dst(dst, srcs, src_qsimd8, coeffs, cnt, nbytes, accumulate);
}

bool stream_is_zero_buf_neon(const uint8_t* p, size_t n) noexcept {
    uint8x16_t a0 = vdupq_n_u8(0u), a1 = vdupq_n_u8(0u);
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        a0 = vorrq_u8(a0, vorrq_u8(vld1q_u8(p + i), vld1q_u8(p + i + 16u)));
        a1 = vorrq_u8(a1, vorrq_u8(vld1q_u8(p + i + 32u), vld1q_u8(p + i + 48u)));
    }
    uint8x16_t acc = vorrq_u8(a0, a1);
    for (; i + 16u <= n; i += 16u) acc = vorrq_u8(acc, vld1q_u8(p + i));
    if (vmaxvq_u8(acc) != 0u) return false;
    uint8_t tail = 0u;
    for (; i < n; ++i) tail = static_cast<uint8_t>(tail | p[i]);
    return tail == 0u;
}

}  // namespace serval::v2::stream

#endif
