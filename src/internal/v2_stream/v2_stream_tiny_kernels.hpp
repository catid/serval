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
    void stream_m2_eval_cache_##SUFFIX(uint8_t* dst, const uint8_t* cache_base,             \
                                       uint32_t A, uint32_t d,                              \
                                       const uint8_t* c8_vec, const uint16_t* w16_vec,      \
                                       size_t coded_bytes, size_t cache_stride) noexcept;                        \
    void stream_m2_eval_cache_cm_d5_##SUFFIX(uint8_t* dst, const uint8_t* cache_base,       \
                                             uint32_t A, const uint8_t* c8_vec,             \
                                             const uint16_t* w16_vec,                       \
                                             size_t coded_bytes, size_t cache_stride) noexcept;                  \
    void stream_batch_mul_add_gf16_##SUFFIX(uint8_t* const* dsts,                           \
                                            const uint8_t* const* srcs,                     \
                                            const uint16_t* c16s, uint64_t init_mask,       \
                                            uint32_t cnt, size_t coded_bytes) noexcept;     \
    void stream_r4_add_d_gf8_##SUFFIX(uint8_t* bank_base, const uint8_t* src,               \
                                      const uint8_t* c8s, uint32_t init_mask,               \
                                      uint32_t d, size_t coded_bytes) noexcept;             \
    void stream_r4_fold_class_gf8_##SUFFIX(uint8_t* class_base, uint32_t d,                 \
                                           const uint8_t* rho_pows,                         \
                                           size_t coded_bytes, size_t cache_stride) noexcept;                    \
    void stream_r4_add_src_fused_##SUFFIX(uint8_t* raw_p, uint8_t* mom_base,                \
                                          uint8_t* old_delay, uint8_t* new_delay,           \
                                          const uint8_t* data, uint8_t z_s,                 \
                                          uint16_t ev_c16, uint16_t in_c16,                 \
                                          size_t coded_bytes) noexcept;                     \
    void stream_r4_add_src_r0_fused_##SUFFIX(uint8_t* raw_p, uint8_t* mom_base,             \
                                             uint8_t* ev_dst, uint8_t* in_dst,              \
                                             const uint8_t* data, uint8_t z_s,              \
                                             uint16_t ev_c16, uint16_t in_c16,              \
                                             size_t coded_bytes) noexcept;                  \
    void stream_m2_rebuild_chunk_##SUFFIX(uint8_t* cache_base, uint8_t* mom_base,           \
                                          uint32_t m_mom, const uint8_t* const* srcs,       \
                                          const uint8_t* dst_bins, const uint16_t* c16s,    \
                                          const uint8_t* z8s, uint32_t cnt,                 \
                                          size_t coded_bytes, size_t cache_stride) noexcept;                     \
    void stream_m2_patch_pair_unfolded_##SUFFIX(uint8_t* cache_base, uint8_t* mom_base,     \
                                                const uint8_t* const* srcs_a,               \
                                                const uint8_t* const* srcs_b,               \
                                                const uint8_t* dst_bins_a,                  \
                                                const uint8_t* dst_bins_b,                  \
                                                const uint16_t* c16s_a,                     \
                                                const uint16_t* c16s_b,                     \
                                                const uint8_t* z8s, uint32_t pair_cnt,      \
                                                size_t coded_bytes, size_t cache_stride) noexcept;               \
    void stream_m2_patch_folded_d5_##SUFFIX(uint8_t* cache_base, uint8_t* mom_base,         \
                                            const uint8_t* rho_pows,                        \
                                            const uint8_t* const* srcs,                     \
                                            const uint8_t* dst_as, const uint8_t* dst_ks,   \
                                            const uint16_t* c16s, const uint8_t* z8s,       \
                                            uint32_t pair_cnt, uint32_t total_cnt,          \
                                            size_t coded_bytes, size_t cache_stride) noexcept;                   \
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

}  // namespace serval::v2::stream
