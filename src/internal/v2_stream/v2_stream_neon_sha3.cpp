// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Runtime-dispatched ARMv8.2-A + FEAT_SHA3 (`veor3q_u8` 3-way XOR + `vmull_p8`) v2_stream
// compute leaves covering M2-DEC, R4, T32, and T64.
// Only invoked after `getauxval(AT_HWCAP) & HWCAP_SHA3` (or Apple `hw.optional.armv8_2_sha3`)
// confirms FEAT_SHA3 support at runtime.
// ZERO CRYPTO/AES/PMULL64, ZERO SVE/SME, ZERO LSE, ZERO COMDAT, ZERO weak FUNC, ZERO .init_array.

#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64))

#if !defined(__ARM_FEATURE_SHA3)
# error "v2_stream_neon_sha3.cpp must be compiled with FEAT_SHA3 enabled (-march=armv8-a+sha3)"
#endif
#if (!defined(__APPLE__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) || \
                             defined(__ARM_FEATURE_ATOMICS))) || \
    (!(defined(__APPLE__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)) && \
     (defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || \
      defined(__ARM_FEATURE_FP16_FML))) || \
    defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) || defined(__ARM_FEATURE_MATMUL_INT8) || \
    defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_SVE) || \
    defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME)
# error "v2_stream_neon_sha3.cpp: unprobed ARM64 extension enabled (only ARMv8.0-A ASIMD + FEAT_SHA3 allowed)"
#endif

#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

namespace {
inline namespace v2_neon_sha3 {

#include "internal/v2_stream/v2_stream_arm64_impl.hpp"

}  // namespace v2_neon_sha3
}  // namespace

namespace serval::v2::stream {

void tiny_dot_gf32_64b_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    arm64_tiny_dot_gf32_64b(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf32_64b_indexed_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    arm64_tiny_dot_gf32_64b_indexed(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf32_64b_neon_sha3(uint8_t* dst, const uint8_t* src, uint32_t c32, bool accumulate) noexcept {
    arm64_tiny_scale_gf32_64b(dst, src, c32, accumulate);
}
void tiny_dot_gf64_64b_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint64_t* coeffs, uint32_t cnt, bool accumulate) noexcept {
    arm64_tiny_dot_gf64_64b(dst, srcs, coeffs, cnt, accumulate);
}
void tiny_dot_gf64_64b_indexed_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* z_idx, uint32_t cnt, bool accumulate) noexcept {
    arm64_tiny_dot_gf64_64b_indexed(dst, srcs, z_idx, cnt, accumulate);
}
void tiny_scale_gf64_64b_neon_sha3(uint8_t* dst, const uint8_t* src, uint64_t c64, bool accumulate) noexcept {
    arm64_tiny_scale_gf64_64b(dst, src, c64, accumulate);
}
void stream_dot_gf16_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_dot_gf16_1dst<Arm64NibbleOps>(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_m2_eval_cache_neon_sha3(uint8_t* dst, const uint8_t* cache_base, uint32_t A, uint32_t d, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_eval_cache<Arm64NibbleOps>(dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes, cache_stride);
}
void stream_m2_eval_cache_cm_d5_neon_sha3(uint8_t* dst, const uint8_t* cache_base, uint32_t A, const uint8_t* c8_vec, const uint16_t* w16_vec, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_eval_cache_cm_d5<Arm64NibbleOps>(dst, cache_base, A, c8_vec, w16_vec, coded_bytes, cache_stride);
}
void stream_batch_mul_add_gf16_neon_sha3(uint8_t* const* dsts, const uint8_t* const* srcs, const uint16_t* c16s, uint64_t init_mask, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_batch_mul_add_gf16<Arm64NibbleOps>(dsts, srcs, c16s, init_mask, cnt, coded_bytes);
}
void stream_r4_add_d_gf8_neon_sha3(uint8_t* bank_base, const uint8_t* src, const uint8_t* c8s, uint32_t init_mask, uint32_t d, size_t coded_bytes) noexcept {
    impl_stream_r4_add_d_gf8<Arm64NibbleOps>(bank_base, src, c8s, init_mask, d, coded_bytes);
}
void stream_r4_fold_class_gf8_neon_sha3(uint8_t* class_base, uint32_t d, const uint8_t* rho_pows, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_r4_fold_class_gf8<Arm64NibbleOps>(class_base, d, rho_pows, coded_bytes, cache_stride);
}
void stream_r4_add_src_fused_neon_sha3(uint8_t* raw_p, uint8_t* mom_base, uint8_t* old_delay, uint8_t* new_delay, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_fused<Arm64NibbleOps>(raw_p, mom_base, old_delay, new_delay, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_r4_add_src_r0_fused_neon_sha3(uint8_t* raw_p, uint8_t* mom_base, uint8_t* ev_dst, uint8_t* in_dst, const uint8_t* data, uint8_t z_s, uint16_t ev_c16, uint16_t in_c16, size_t coded_bytes) noexcept {
    impl_stream_r4_add_src_r0_fused<Arm64NibbleOps>(raw_p, mom_base, ev_dst, in_dst, data, z_s, ev_c16, in_c16, coded_bytes);
}
void stream_m2_rebuild_chunk_neon_sha3(uint8_t* cache_base, uint8_t* mom_base, uint32_t m_mom, const uint8_t* const* srcs, const uint8_t* dst_bins, const uint16_t* c16s, const uint8_t* z8s, uint32_t cnt, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_rebuild_chunk<Arm64NibbleOps>(cache_base, mom_base, m_mom, srcs, dst_bins, c16s, z8s, cnt, coded_bytes, cache_stride);
}
void stream_m2_patch_pair_unfolded_neon_sha3(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* const* srcs_a, const uint8_t* const* srcs_b, const uint8_t* dst_bins_a, const uint8_t* dst_bins_b, const uint16_t* c16s_a, const uint16_t* c16s_b, const uint8_t* z8s, uint32_t pair_cnt, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_patch_pair_unfolded<Arm64NibbleOps>(cache_base, mom_base, srcs_a, srcs_b, dst_bins_a, dst_bins_b, c16s_a, c16s_b, z8s, pair_cnt, coded_bytes, cache_stride);
}
void stream_m2_patch_folded_d5_neon_sha3(uint8_t* cache_base, uint8_t* mom_base, const uint8_t* rho_pows, const uint8_t* const* srcs, const uint8_t* dst_as, const uint8_t* dst_ks, const uint16_t* c16s, const uint8_t* z8s, uint32_t pair_cnt, uint32_t total_cnt, size_t coded_bytes, size_t cache_stride) noexcept {
    impl_stream_m2_patch_folded_d5<Arm64NibbleOps>(cache_base, mom_base, rho_pows, srcs, dst_as, dst_ks, c16s, z8s, pair_cnt, total_cnt, coded_bytes, cache_stride);
}
void stream_dot_gf32_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    arm64_stream_dot_gf32_1dst(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_mul_add_gf32_1src_neon_sha3(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint32_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<Arm64NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_uep_sr4_gf8_neon_sha3(uint8_t* sr_cache, size_t slot_stride, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_uep_sr4_gf8<Arm64NibbleOps>(sr_cache, slot_stride, srcs, cnt, coded_bytes);
}
void stream_uep_sr6_gf8_neon_sha3(uint8_t* sr_cache, size_t slot_stride, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes) noexcept {
    impl_stream_uep_sr6_gf8<Arm64NibbleOps>(sr_cache, slot_stride, srcs, cnt, coded_bytes);
}
void stream_uep_dot_gf32_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t plane_stride, size_t q_simd, bool accumulate) noexcept {
    impl_stream_uep_dot_gf32_1dst<Arm64NibbleOps>(dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}

}  // namespace serval::v2::stream

#endif
