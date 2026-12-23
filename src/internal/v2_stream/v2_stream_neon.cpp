// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline ARMv8.0-A ASIMD NEON (`vqtbl1q_u8` + `vmull_p8` + `veorq_u8`) v2_stream compute leaves
// covering M2-DEC, R4, T32, and T64.
// Strictly portable ARMv8.0-A: ZERO EOR3/SHA3, ZERO CRYPTO/AES/PMULL64, ZERO SVE/SME,
// ZERO COMDAT, ZERO weak FUNC, ZERO .init_array.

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
void stream_m2_eval_cache_neon(uint8_t* dst, const uint8_t* cache_base, uint32_t A, uint32_t d, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_eval_cache<Arm64NibbleOps>(dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes, cache_stride);
}
void stream_m2_eval_cache_cm_d5_neon(uint8_t* dst, const uint8_t* cache_base, uint32_t A, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_eval_cache_cm_d5<Arm64NibbleOps>(dst, cache_base, A, c8_vec, w16_vec, coded_bytes, cache_stride);
}
void stream_batch_mul_add_gf16_neon(uint8_t* const* dsts, const uint8_t* const* srcs, const uint16_t* c16s, uint64_t init_mask, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_batch_mul_add_gf16<Arm64NibbleOps>(dsts, srcs, c16s, init_mask, cnt, coded_bytes);
}
void stream_r4_add_d_gf8_neon(uint8_t* bank_base, const uint8_t* src, const uint8_t* c8s, uint32_t init_mask, uint32_t d, size_t coded_bytes) noexcept {
    impl_stream_r4_add_d_gf8<Arm64NibbleOps>(bank_base, src, c8s, init_mask, d, coded_bytes);
}
void stream_r4_fold_class_gf8_neon(uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_r4_fold_class_gf8<Arm64NibbleOps>(class_base, d, rho_pows, coded_bytes, cache_stride);
}
void stream_r4_add_src_fused_neon(uint8_t* raw_p, uint8_t* mom_base, uint8_t* old_delay, uint8_t* new_delay, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_fused<Arm64NibbleOps>(raw_p, mom_base, old_delay, new_delay, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_r4_add_src_r0_fused_neon(uint8_t* raw_p, uint8_t* mom_base, uint8_t* ev_dst, uint8_t* in_dst, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_r0_fused<Arm64NibbleOps>(raw_p, mom_base, ev_dst, in_dst, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_m2_rebuild_chunk_neon(uint8_t* cache_base, uint8_t* mom_base, uint32_t m_mom, const uint8_t* const* srcs, const uint8_t* dst_bins, const uint16_t* c16s, const uint8_t* z8s, uint32_t cnt, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_rebuild_chunk<Arm64NibbleOps>(cache_base, mom_base, m_mom, srcs, dst_bins, c16s, z8s, cnt, coded_bytes, cache_stride);
}
void stream_m2_patch_pair_unfolded_neon(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* const* srcs_a, const uint8_t* const* srcs_b, const uint8_t* dst_bins_a, const uint8_t* dst_bins_b, const uint16_t* c16s_a, const uint16_t* c16s_b, const uint8_t* z8s, uint32_t pair_cnt, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_patch_pair_unfolded<Arm64NibbleOps>(cache_base, mom_base, srcs_a, srcs_b, dst_bins_a, dst_bins_b, c16s_a, c16s_b, z8s, pair_cnt, coded_bytes, cache_stride);
}
void stream_m2_patch_folded_d5_neon(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* rho_pows, const uint8_t* const* srcs, const uint8_t* dst_as, const uint8_t* dst_ks, const uint16_t* c16s, const uint8_t* z8s, uint32_t pair_cnt, uint32_t total_cnt, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_patch_folded_d5<Arm64NibbleOps>(cache_base, mom_base, rho_pows, srcs, dst_as, dst_ks, c16s, z8s, pair_cnt, total_cnt, coded_bytes, cache_stride);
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

}  // namespace serval::v2::stream

#endif
