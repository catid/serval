#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Specialized v2_stream compute leaves across all ISA tiers:
//   - AVX-512+GFNI (`_avx512_gfni`), AVX2+GFNI (`_avx2_gfni`)
//   - Non-GFNI hoisted split-nibble LUT leaves: AVX-512 (`_avx512`), AVX2 (`_avx2`),
//     SSSE3 (`_ssse3`), baseline ARMv8.0-A NEON (`_neon`), WebAssembly (`_wasm_simd128`)
//   - Baseline-ISA SWAR + Gray-LUT scalar leaf (`_scalar`, always compiled)
//
// Internal Preconditions (enforced by callers in v2_stream/*.cpp):
//   - Disjointness (`__restrict` contract): dst must be disjoint from srcs[0..cnt-1] (and
//     dsts[0..cnt-1] must be pairwise disjoint and disjoint from src in mul_add_1src),
//     except tiny_scale_gf{32,64}_64b_* (in-place dst == src) and stream_uep_dot_gf32_1dst_*
//     (exact srcs[i] == dst self-alias folded before disjoint accumulation). Partial overlap is UB.
//   - Planar GF(2^16) leaves: coded_bytes % 2 == 0 (layout [lo_half | hi_half]).
//   - Planar GF(2^32) leaves: coded_bytes % 4 == 0 (layout [p0 | p2 | p1 | p3]).
//   - 64-byte planar leaves (tiny_*_gf{32,64}_64b*): exact 64-byte buffers.
//   - stream_m2_rebuild_chunk: m_mom <= 6 (typically 4 or 6).
//   - stream_m2_eval_cache: d == 0 || A == 0 zeroes dst; 1 <= d <= 8 supported (d > 8 clamped to 8; c8_vec[0] == 1).
//   - stream_m2_eval_cache_cm_d5 / stream_m2_patch_folded_d5: d == 5 class-major [a * 5 + k].
//   - stream_r4_add_d_gf8 / stream_r4_fold_class_gf8: 1 <= d <= 8 (d > 8 clamped to 8; arbitrary c8s[0..d-1]).
//   - stream_batch_mul_add_gf16: init_mask bit i applies for i < 64 (for i >= 64, accumulate=true).

#include <cstddef>
#include <cstdint>

namespace serval::v2::stream {

#define SERVAL_V2_DECLARE_STREAM_LEAVES(SUFFIX)                                             \
    void tiny_dot_gf32_64b_##SUFFIX(uint8_t* dst, const uint8_t* const* srcs,               \
                                    const uint32_t* coeffs, uint32_t cnt,                   \
                                    bool accumulate) noexcept;                              \
    void tiny_dot_gf32_64b_indexed_##SUFFIX(uint8_t* dst, const uint8_t* const* srcs,       \
                                            const uint8_t* z_idx, uint32_t cnt,             \
                                            bool accumulate) noexcept;                      \
    void tiny_scale_gf32_64b_##SUFFIX(uint8_t* dst, const uint8_t* src,                     \
                                      uint32_t c32, bool accumulate) noexcept;              \
    void stream_dot_gf16_1dst_##SUFFIX(uint8_t* dst, const uint8_t* const* srcs,            \
                                       const uint16_t* coeffs, uint32_t cnt,                \
                                       size_t coded_bytes, bool accumulate) noexcept;       \
    void stream_v3_eval_cache_##SUFFIX(uint8_t* dst,                                        \
                                       const uint8_t* wire_or_null,                         \
                                       uint8_t* crt_base,                                   \
                                       const uint8_t* const* crt_ptrs_or_null,              \
                                       const uint8_t* crt_coeffs, uint32_t crt_cnt,         \
                                       uint8_t* mom_base, const uint16_t* wm16,             \
                                       const uint8_t* const* patch_srcs,                    \
                                       const uint16_t* patch_s0, const uint16_t* patch_s1,  \
                                       const uint16_t* patch_s2, const uint16_t* patch_yp4, \
                                       uint32_t patch_cnt,                                  \
                                       size_t coded_bytes, bool reverse_strips) noexcept;   \
    void stream_v3_add_src_slide_##SUFFIX(uint8_t* raw_p,                                   \
                                          uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2,   \
                                          uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2,   \
                                          uint8_t* mom_base, const uint8_t* data,           \
                                          const uint16_t* ev_ypows4,                        \
                                          const uint16_t* in_ypows4,                        \
                                          size_t coded_bytes) noexcept;                     \
    void stream_v3_patch_cache_batch_##SUFFIX(uint8_t* crt_base, uint8_t* mom_base,         \
                                              const uint8_t* const* srcs,                   \
                                              const uint16_t* slot0s,                       \
                                              const uint16_t* slot1s,                       \
                                              const uint16_t* slot2s,                       \
                                              const uint16_t* ypows4_flat,                  \
                                              uint32_t cnt, size_t coded_bytes) noexcept;   \
    void stream_dot_gf8_1dst_##SUFFIX(uint8_t* dst, const uint8_t* const* srcs,             \
                                      const uint8_t* coeffs, uint32_t cnt,                  \
                                      size_t coded_bytes, bool accumulate) noexcept;        \
    void stream_xor_1dst_##SUFFIX(uint8_t* dst, const uint8_t* const* srcs,                 \
                                  uint32_t cnt, size_t coded_bytes,                         \
                                  bool accumulate) noexcept;                                \
    void stream_xor3_buf_##SUFFIX(uint8_t* dst, const uint8_t* src_a,                       \
                                  const uint8_t* src_b, size_t coded_bytes) noexcept;       \
    void stream_scale_gf8_1src_##SUFFIX(uint8_t* dst, const uint8_t* src,                   \
                                        uint8_t c8, size_t coded_bytes,                     \
                                        bool accumulate) noexcept;                          \
    void stream_mul_add_gf8_1src_##SUFFIX(uint8_t* const* dsts, uint32_t cnt,               \
                                          const uint8_t* src, const uint8_t* coeffs,        \
                                          size_t coded_bytes, bool accumulate) noexcept;    \
    void stream_scale_gf16_1src_##SUFFIX(uint8_t* dst, const uint8_t* src,                  \
                                         uint16_t c16, size_t coded_bytes,                  \
                                         bool accumulate) noexcept;                         \
    void stream_mul_add_gf16_1src_##SUFFIX(uint8_t* const* dsts, uint32_t cnt,              \
                                           const uint8_t* src, const uint16_t* coeffs,      \
                                           size_t coded_bytes, bool accumulate) noexcept;   \
    void stream_dot_gf32_1dst_##SUFFIX(uint8_t* dst, const uint8_t* const* srcs,            \
                                       const uint32_t* coeffs, uint32_t cnt,                \
                                       size_t coded_bytes, bool accumulate) noexcept;       \
    void stream_mul_add_gf32_1src_##SUFFIX(uint8_t* const* dsts, uint32_t cnt,              \
                                           const uint8_t* src, const uint32_t* coeffs,      \
                                           size_t coded_bytes, bool accumulate) noexcept;

#define SERVAL_V2_DECLARE_UEP_SR_LEAVES(SUFFIX)                                              \
    void stream_uep_dot_gf32_1dst_##SUFFIX(uint8_t* dst, const uint8_t* const* srcs,         \
                                           const uint32_t* coeffs, uint32_t cnt,             \
                                           size_t plane_stride, size_t q_simd,               \
                                           bool accumulate) noexcept;                        \
    void stream_uep_gf8_to_gf32_dot_1dst_##SUFFIX(                                           \
        uint8_t* dst, const uint8_t* const* srcs, const uint16_t* src_qsimd8,                \
        const uint32_t* coeffs, uint32_t cnt, size_t dst_plane_stride,                       \
        size_t dst_qwire, bool accumulate) noexcept;

#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
SERVAL_V2_DECLARE_STREAM_LEAVES(avx512_gfni)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(avx512_gfni)
#endif

#if defined(SERVAL_HAS_AVX512_KERNELS)
SERVAL_V2_DECLARE_STREAM_LEAVES(avx512)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(avx512)
#endif

#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
SERVAL_V2_DECLARE_STREAM_LEAVES(avx2_gfni)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(avx2_gfni)
#endif

#if defined(SERVAL_HAS_AVX2_KERNELS)
SERVAL_V2_DECLARE_STREAM_LEAVES(avx2)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(avx2)
#endif

#if defined(SERVAL_HAS_AVX128_KERNELS)
SERVAL_V2_DECLARE_STREAM_LEAVES(avx128)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(avx128)
#endif

#if defined(SERVAL_HAS_SSSE3_KERNELS)
SERVAL_V2_DECLARE_STREAM_LEAVES(ssse3)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(ssse3)
#endif

#if defined(SERVAL_HAS_NEON_SHA3_KERNELS) || (defined(SERVAL_SWIFTPM_BUILD) && (defined(__aarch64__) || defined(_M_ARM64)))
SERVAL_V2_DECLARE_STREAM_LEAVES(neon_sha3)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(neon_sha3)
#endif

#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
SERVAL_V2_DECLARE_STREAM_LEAVES(neon)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(neon)
#endif

#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
SERVAL_V2_DECLARE_STREAM_LEAVES(wasm_simd128)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(wasm_simd128)
void stream_deinterleave2_wasm_simd128(uint8_t* p0, uint8_t* p1,
                                       const uint8_t* src, size_t n_pairs) noexcept;
void stream_deinterleave4_wasm_simd128(uint8_t* d0, uint8_t* d1, uint8_t* d2, uint8_t* d3,
                                       const uint8_t* src, size_t n_quads) noexcept;
void stream_interleave2_wasm_simd128(uint8_t* dst, const uint8_t* p0,
                                     const uint8_t* p1, size_t n_blocks16) noexcept;
#endif

// Baseline scalar SWAR + Gray-LUT leaf is always compiled on every architecture.
SERVAL_V2_DECLARE_STREAM_LEAVES(scalar)
SERVAL_V2_DECLARE_UEP_SR_LEAVES(scalar)

#undef SERVAL_V2_DECLARE_UEP_SR_LEAVES
#undef SERVAL_V2_DECLARE_STREAM_LEAVES


void stream_deinterleave4_scalar(uint8_t* SERVAL_RESTRICT d0,
                                 uint8_t* SERVAL_RESTRICT d1,
                                 uint8_t* SERVAL_RESTRICT d2,
                                 uint8_t* SERVAL_RESTRICT d3,
                                 const uint8_t* SERVAL_RESTRICT src,
                                 size_t n_quads) noexcept;

#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
void stream_deinterleave4_neon(uint8_t* SERVAL_RESTRICT d0,
                               uint8_t* SERVAL_RESTRICT d1,
                               uint8_t* SERVAL_RESTRICT d2,
                               uint8_t* SERVAL_RESTRICT d3,
                               const uint8_t* SERVAL_RESTRICT src,
                               size_t n_quads) noexcept;
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
void stream_deinterleave2_ssse3(uint8_t* SERVAL_RESTRICT p0, uint8_t* SERVAL_RESTRICT p1,
                                const uint8_t* SERVAL_RESTRICT src, size_t n_pairs) noexcept;
void stream_deinterleave4_ssse3(uint8_t* SERVAL_RESTRICT d0,
                                uint8_t* SERVAL_RESTRICT d1,
                                uint8_t* SERVAL_RESTRICT d2,
                                uint8_t* SERVAL_RESTRICT d3,
                                const uint8_t* SERVAL_RESTRICT src,
                                size_t n_quads) noexcept;
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
void stream_deinterleave4_avx128(uint8_t* SERVAL_RESTRICT d0,
                                 uint8_t* SERVAL_RESTRICT d1,
                                 uint8_t* SERVAL_RESTRICT d2,
                                 uint8_t* SERVAL_RESTRICT d3,
                                 const uint8_t* SERVAL_RESTRICT src,
                                 size_t n_quads) noexcept;
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
void stream_deinterleave2_avx2(uint8_t* SERVAL_RESTRICT p0, uint8_t* SERVAL_RESTRICT p1,
                               const uint8_t* SERVAL_RESTRICT src, size_t n_pairs) noexcept;
void stream_deinterleave4_avx2(uint8_t* SERVAL_RESTRICT d0,
                               uint8_t* SERVAL_RESTRICT d1,
                               uint8_t* SERVAL_RESTRICT d2,
                               uint8_t* SERVAL_RESTRICT d3,
                               const uint8_t* SERVAL_RESTRICT src,
                               size_t n_quads) noexcept;
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
void stream_deinterleave2_avx512(uint8_t* SERVAL_RESTRICT p0, uint8_t* SERVAL_RESTRICT p1,
                                 const uint8_t* SERVAL_RESTRICT src, size_t n_pairs) noexcept;
void stream_deinterleave4_avx512(uint8_t* SERVAL_RESTRICT d0,
                                 uint8_t* SERVAL_RESTRICT d1,
                                 uint8_t* SERVAL_RESTRICT d2,
                                 uint8_t* SERVAL_RESTRICT d3,
                                 const uint8_t* SERVAL_RESTRICT src,
                                 size_t n_quads) noexcept;
#endif


#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
void stream_uep_gf8_varlen_dot_1dst_neon(uint8_t* dst, const uint8_t* const* srcs,
                                         const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                         uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
void stream_uep_gf8_varlen_dot_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs,
                                              const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                              uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
void stream_uep_gf8_varlen_dot_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                                 uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
void stream_uep_gf8_varlen_dot_1dst_ssse3(uint8_t* dst, const uint8_t* const* srcs,
                                          const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                          uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
void stream_uep_gf8_varlen_dot_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs,
                                           const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                           uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
void stream_uep_gf8_varlen_dot_1dst_avx2(uint8_t* dst, const uint8_t* const* srcs,
                                         const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                         uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
void stream_uep_gf8_varlen_dot_1dst_avx2_gfni(uint8_t* dst, const uint8_t* const* srcs,
                                              const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                              uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
void stream_uep_gf8_varlen_dot_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs,
                                           const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                           uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
void stream_uep_gf8_varlen_dot_1dst_avx512_gfni(uint8_t* dst, const uint8_t* const* srcs,
                                                const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                                uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif

void stream_uep_gf8_varlen_dot_1dst_scalar(uint8_t* dst, const uint8_t* const* srcs,
                                           const uint16_t* src_qsimd8, const uint8_t* coeffs,
                                           uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
void stream_uep_xor_1dst_scalar(uint8_t* dst, const uint8_t* const* srcs,
                                uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
void stream_uep_xor_1dst_neon(uint8_t* dst, const uint8_t* const* srcs,
                              uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
void stream_uep_xor_1dst_neon_sha3(uint8_t* dst, const uint8_t* const* srcs,
                                   uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
void stream_uep_xor_1dst_wasm_simd128(uint8_t* dst, const uint8_t* const* srcs,
                                      uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
void stream_uep_xor_1dst_ssse3(uint8_t* dst, const uint8_t* const* srcs,
                               uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
void stream_uep_xor_1dst_avx128(uint8_t* dst, const uint8_t* const* srcs,
                                uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
void stream_uep_xor_1dst_avx2(uint8_t* dst, const uint8_t* const* srcs,
                              uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
void stream_uep_xor_1dst_avx512(uint8_t* dst, const uint8_t* const* srcs,
                                uint32_t cnt, size_t nbytes, bool accumulate) noexcept;
#endif


bool stream_is_zero_buf_scalar(const uint8_t* p, size_t nbytes) noexcept;
#if defined(SERVAL_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
bool stream_is_zero_buf_neon(const uint8_t* p, size_t nbytes) noexcept;
#endif
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
bool stream_is_zero_buf_wasm_simd128(const uint8_t* p, size_t nbytes) noexcept;
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
bool stream_is_zero_buf_ssse3(const uint8_t* p, size_t nbytes) noexcept;
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
bool stream_is_zero_buf_avx128(const uint8_t* p, size_t nbytes) noexcept;
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
bool stream_is_zero_buf_avx2(const uint8_t* p, size_t nbytes) noexcept;
#endif
#if defined(SERVAL_HAS_AVX512_KERNELS)
bool stream_is_zero_buf_avx512(const uint8_t* p, size_t nbytes) noexcept;
#endif

#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
void stream_v3_fused_lazy_crt_4x1_avx512_gfni(uint8_t* out_rhs, uint8_t* s0, const uint8_t* x0, uint8_t c0, uint8_t* s1, const uint8_t* x1, uint8_t c1, uint8_t* s2, const uint8_t* x2, uint8_t c2, uint8_t* s3, const uint8_t* x3, uint8_t c3, size_t coded_bytes) noexcept;
void stream_v3_fused_lazy_crt_2x3_ovw_avx512_gfni(uint8_t* out_rhs, uint8_t* slot_a, const uint8_t* xa0, const uint8_t* xa1, const uint8_t* xa2, uint8_t cf_a, uint8_t* slot_b, const uint8_t* xb0, const uint8_t* xb1, const uint8_t* xb2, uint8_t cf_b, size_t coded_bytes) noexcept;
void stream_v3_sfence_avx512_gfni() noexcept;
void stream_v3_fused_lazy_crt_2x2_avx512_gfni(uint8_t* out_rhs, uint8_t* slot_a, const uint8_t* xa0, const uint8_t* xa1, uint8_t cf_a, uint8_t* slot_b, const uint8_t* xb0, const uint8_t* xb1, uint8_t cf_b, size_t coded_bytes) noexcept;
void stream_v3_fused_lazy_crt_2x1_avx512_gfni(uint8_t* out_rhs, uint8_t* slot_a, const uint8_t* x_a, uint8_t cf_a, uint8_t* slot_b, const uint8_t* x_b, uint8_t cf_b, size_t coded_bytes) noexcept;
void stream_v3_fused_lazy_crt_avx512_gfni(uint8_t* out_rhs, uint8_t* slot_buf, const uint8_t* const* srcs, uint32_t cnt, uint8_t coeff, size_t coded_bytes, bool overwrite_slot) noexcept;
#endif
}  // namespace serval::v2::stream
