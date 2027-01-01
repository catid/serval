// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Runtime-dispatched ARMv8.2-A + FEAT_SHA3 (`veor3q_u8` 3-way XOR + `vmull_p8`) v2_stream
// compute leaves covering M2-DEC, R4, T32, and T64.
// Only invoked after `getauxval(AT_HWCAP) & HWCAP_SHA3` (or Apple `hw.optional.armv8_2_sha3`)
// confirms FEAT_SHA3 support at runtime.
// ZERO CRYPTO/AES/PMULL64, ZERO SVE/SME, ZERO LSE, ZERO COMDAT, ZERO weak FUNC, ZERO .init_array.

#if defined(SERVAL_SVE2)
#include "../../serval_sve2.hpp"
#endif
#include "internal/serval_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64))

#if !defined(__ARM_FEATURE_SHA3) && !defined(SERVAL_SWIFTPM_BUILD)
# error "v2_stream_neon_sha3.cpp must be compiled with FEAT_SHA3 enabled (-march=armv8-a+sha3)"
#endif
#if (!defined(__APPLE__) && !defined(SERVAL_SWIFTPM_BUILD) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) || \
                             defined(__ARM_FEATURE_ATOMICS))) || \
    (!defined(__APPLE__) && !defined(SERVAL_SWIFTPM_BUILD) && \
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
#if defined(SERVAL_SWIFTPM_BUILD) && defined(__clang__) && !defined(__ARM_FEATURE_SHA3)
# pragma clang attribute push(__attribute__((target("sha3"))), apply_to=function)
# define SERVAL_V2_SWIFTPM_POP_SHA3 1
# define __ARM_FEATURE_SHA3 1
#endif
inline namespace v2_neon_sha3 {

#include "internal/v2_stream/v2_stream_arm64_impl.hpp"

}  // namespace v2_neon_sha3
#if defined(SERVAL_V2_SWIFTPM_POP_SHA3)
# undef __ARM_FEATURE_SHA3
# undef SERVAL_V2_SWIFTPM_POP_SHA3
# pragma clang attribute pop
#endif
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
void stream_dot_gf16_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    arm64_stream_dot_gf16_1dst(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_v3_eval_cache_neon_sha3(uint8_t* dst, const uint8_t* wire_or_null, uint8_t* crt_base, const uint8_t* const* crt_ptrs_or_null, const uint8_t* crt_coeffs, uint32_t crt_cnt, uint8_t* mom_base, const uint16_t* wm16, const uint8_t* const* patch_srcs, const uint16_t* patch_s0, const uint16_t* patch_s1, const uint16_t* patch_s2, const uint16_t* patch_yp4, uint32_t patch_cnt, size_t coded_bytes, bool reverse_strips) noexcept {
    arm64_stream_v3_eval_cache(dst, wire_or_null, crt_base, crt_ptrs_or_null, crt_coeffs, crt_cnt, mom_base, wm16, patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt, coded_bytes, reverse_strips);
}
void stream_v3_add_src_slide_neon_sha3(uint8_t* raw_p, uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2, uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2, uint8_t* mom_base, const uint8_t* data, const uint16_t* ev_ypows4, const uint16_t* in_ypows4, size_t coded_bytes) noexcept {
    impl_stream_v3_add_src_slide<Arm64NibbleOps>(raw_p, ev_b0, ev_b1, ev_b2, in_b0, in_b1, in_b2, mom_base, data, ev_ypows4, in_ypows4, coded_bytes);
}
void stream_v3_patch_cache_batch_neon_sha3(uint8_t* crt_base, uint8_t* mom_base, const uint8_t* const* srcs, const uint16_t* slot0s, const uint16_t* slot1s, const uint16_t* slot2s, const uint16_t* ypows4_flat, uint32_t cnt, size_t coded_bytes) noexcept {
    arm64_stream_v3_patch_cache_batch(crt_base, mom_base, srcs, slot0s, slot1s, slot2s, ypows4_flat, cnt, coded_bytes);
}
void stream_dot_gf8_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint8_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    arm64_stream_dot_gf8_1dst(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_xor_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_xor_1dst<Arm64NibbleOps>(dst, srcs, cnt, coded_bytes, accumulate);
}
void stream_xor3_buf_neon_sha3(uint8_t* dst, const uint8_t* src_a, const uint8_t* src_b, size_t coded_bytes) noexcept {
    impl_stream_xor3_buf<Arm64NibbleOps>(dst, src_a, src_b, coded_bytes);
}
void stream_scale_gf8_1src_neon_sha3(uint8_t* dst, const uint8_t* src, uint8_t c8, size_t coded_bytes, bool accumulate) noexcept {
#if defined(SERVAL_SVE2)
    if (c8 > 1u && coded_bytes >= 256u && serval_sve2::available())
        return serval_sve2::multiply(dst, src, coded_bytes, kNibble.entry[c8].lo, kNibble.entry[c8].hi, accumulate);
#endif
    impl_stream_scale_gf8_1src<Arm64NibbleOps>(dst, src, c8, coded_bytes, accumulate);
}
void stream_mul_add_gf8_1src_neon_sha3(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint8_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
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
void stream_scale_gf16_1src_neon_sha3(uint8_t* dst, const uint8_t* src, uint16_t c16, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_scale_gf16_1src<Arm64NibbleOps>(dst, src, c16, coded_bytes, accumulate);
}
void stream_mul_add_gf16_1src_neon_sha3(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint16_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf16_1src<Arm64NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

void stream_dot_gf32_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t coded_bytes, bool accumulate) noexcept {
    arm64_stream_dot_gf32_1dst(dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}
void stream_mul_add_gf32_1src_neon_sha3(uint8_t* const* dsts, uint32_t cnt, const uint8_t* src, const uint32_t* coeffs, size_t coded_bytes, bool accumulate) noexcept {
    impl_stream_mul_add_gf32_1src<Arm64NibbleOps>(dsts, cnt, src, coeffs, coded_bytes, accumulate);
}
void stream_uep_dot_gf32_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint32_t* coeffs, uint32_t cnt, size_t plane_stride, size_t q_simd, bool accumulate) noexcept {
    arm64_stream_uep_dot_gf32_1dst(dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}
void stream_uep_gf8_to_gf32_dot_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8, const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride, size_t dst_qwire, bool accumulate) noexcept {
    arm64_stream_uep_gf8_to_gf32_dot_1dst(dst, srcs, src_qsimd8, coeffs, cnt, dst_plane_stride, dst_qwire, accumulate);
}
void stream_uep_xor_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    arm64_stream_uep_xor_1dst(dst, srcs, cnt, nbytes, accumulate);
}
void stream_uep_gf8_varlen_dot_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8, const uint8_t* coeffs, uint32_t cnt, size_t nbytes, bool accumulate) noexcept {
    arm64_stream_uep_gf8_varlen_dot_1dst(dst, srcs, src_qsimd8, coeffs, cnt, nbytes, accumulate);
}

}  // namespace serval::v2::stream

#endif
