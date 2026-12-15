#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Specialized v2_stream SIMD leaves (AVX-512+GFNI & AVX2+GFNI) with bit-exact
// baseline fallback:
//   - 64-byte planar GF(2^32) (T32) & GF(2^64) (T64) general, indexed, and 1-pkt leaves
//   - Fused R4 / M2-DEC GF(2^8), GF(2^16), and GF(2^32) streaming packet kernels
//
// Internal Preconditions (enforced by callers in v2_stream/*.cpp):
//   - Planar GF(2^16) leaves (stream_dot_gf16_1dst, stream_batch_mul_add_gf16,
//     stream_m2_eval_cache*, stream_m2_rebuild_chunk, stream_m2_patch_*,
//     stream_r4_add_src_fused): coded_bytes % 2 == 0 (layout [lo_half | hi_half]).
//   - Planar GF(2^32) leaves (stream_dot_gf32_1dst, stream_mul_add_gf32_1src):
//     coded_bytes % 4 == 0 (layout [p0 | p2 | p1 | p3] with quarter-plane size coded_bytes / 4).
//   - 64-byte planar leaves (tiny_*_gf{32,64}_64b*): exact 64-byte buffers (4x16 B for GF32,
//     8x8 B for GF64).
//   - stream_m2_rebuild_chunk: m_mom in {4, 6} (handles any m_mom <= 6 safely without OOB ptrs).
//   - stream_m2_eval_cache: d in {1, 3, 5} (d == 0 zeroes dst; general d >= 1 supported).
//   - stream_m2_eval_cache_cm_d5 / stream_m2_patch_folded_d5: d == 5 class-major [a * 5 + k].
//   - stream_r4_add_d_gf8 / stream_r4_fold_class_gf8: d in {1, 3, 5} (d <= 8).
//   - stream_batch_mul_add_gf16: init_mask bit i applies for i < 64 (for i >= 64, accumulate=true).

#include <cstddef>
#include <cstdint>

namespace serval::v2::stream {

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
void tiny_dot_gf32_64b_avx512_gfni(uint8_t* dst,
                                   const uint8_t* const* srcs,
                                   const uint32_t* coeffs,
                                   uint32_t cnt,
                                   bool accumulate) noexcept;

void tiny_dot_gf32_64b_indexed_avx512_gfni(uint8_t* dst,
                                           const uint8_t* const* srcs,
                                           const uint8_t* z_idx,
                                           uint32_t cnt,
                                           bool accumulate) noexcept;

void tiny_scale_gf32_64b_avx512_gfni(uint8_t* dst,
                                     const uint8_t* src,
                                     uint32_t c32,
                                     bool accumulate) noexcept;

void tiny_dot_gf64_64b_avx512_gfni(uint8_t* dst,
                                   const uint8_t* const* srcs,
                                   const uint64_t* coeffs,
                                   uint32_t cnt,
                                   bool accumulate) noexcept;

void tiny_dot_gf64_64b_indexed_avx512_gfni(uint8_t* dst,
                                           const uint8_t* const* srcs,
                                           const uint8_t* z_idx,
                                           uint32_t cnt,
                                           bool accumulate) noexcept;

void tiny_scale_gf64_64b_avx512_gfni(uint8_t* dst,
                                     const uint8_t* src,
                                     uint64_t c64,
                                     bool accumulate) noexcept;

void stream_dot_gf16_1dst_avx512_gfni(uint8_t* dst,
                                      const uint8_t* const* srcs,
                                      const uint16_t* coeffs,
                                      uint32_t cnt,
                                      size_t coded_bytes,
                                      bool accumulate) noexcept;

void stream_m2_eval_cache_avx512_gfni(uint8_t* dst,
                                      const uint8_t* cache_base,
                                      uint32_t A,
                                      uint32_t d,
                                      const uint8_t* c8_vec,
                                      const uint16_t* w16_vec,
                                      size_t coded_bytes) noexcept;

void stream_m2_eval_cache_cm_d5_avx512_gfni(uint8_t* dst,
                                            const uint8_t* cache_base,
                                            uint32_t A,
                                            const uint8_t* c8_vec,
                                            const uint16_t* w16_vec,
                                            size_t coded_bytes) noexcept;

void stream_batch_mul_add_gf16_avx512_gfni(uint8_t* const* dsts,
                                           const uint8_t* const* srcs,
                                           const uint16_t* c16s,
                                           uint64_t init_mask,
                                           uint32_t cnt,
                                           size_t coded_bytes) noexcept;

void stream_r4_add_d_gf8_avx512_gfni(uint8_t* bank_base,
                                     const uint8_t* src,
                                     const uint8_t* c8s,
                                     uint32_t init_mask,
                                     uint32_t d,
                                     size_t coded_bytes) noexcept;

void stream_r4_fold_class_gf8_avx512_gfni(uint8_t* class_base,
                                          uint32_t d,
                                          const uint8_t* rho_pows,
                                          size_t coded_bytes) noexcept;

void stream_r4_add_src_fused_avx512_gfni(uint8_t* raw_p,
                                         uint8_t* mom_base,
                                         uint8_t* old_delay,
                                         uint8_t* new_delay,
                                         const uint8_t* data,
                                         uint8_t z_s,
                                         uint16_t ev_c16,
                                         uint16_t in_c16,
                                         size_t coded_bytes) noexcept;

void stream_m2_rebuild_chunk_avx512_gfni(uint8_t* cache_base,
                                         uint8_t* mom_base,
                                         uint32_t m_mom,
                                         const uint8_t* const* srcs,
                                         const uint8_t* dst_bins,
                                         const uint16_t* c16s,
                                         const uint8_t* z8s,
                                         uint32_t cnt,
                                         size_t coded_bytes) noexcept;

void stream_m2_patch_pair_unfolded_avx512_gfni(uint8_t* cache_base,
                                               uint8_t* mom_base,
                                               const uint8_t* const* srcs_a,
                                               const uint8_t* const* srcs_b,
                                               const uint8_t* dst_bins_a,
                                               const uint8_t* dst_bins_b,
                                               const uint16_t* c16s_a,
                                               const uint16_t* c16s_b,
                                               const uint8_t* z8s,
                                               uint32_t pair_cnt,
                                               size_t coded_bytes) noexcept;

void stream_m2_patch_folded_d5_avx512_gfni(uint8_t* cache_base,
                                           uint8_t* mom_base,
                                           const uint8_t* rho_pows,
                                           const uint8_t* const* srcs,
                                           const uint8_t* dst_as,
                                           const uint8_t* dst_ks,
                                           const uint16_t* c16s,
                                           const uint8_t* z8s,
                                           uint32_t pair_cnt,
                                           uint32_t total_cnt,
                                           size_t coded_bytes) noexcept;

void stream_dot_gf32_1dst_avx512_gfni(uint8_t* dst,
                                      const uint8_t* const* srcs,
                                      const uint32_t* coeffs,
                                      uint32_t cnt,
                                      size_t coded_bytes,
                                      bool accumulate) noexcept;

void stream_mul_add_gf32_1src_avx512_gfni(uint8_t* const* dsts,
                                          uint32_t cnt,
                                          const uint8_t* src,
                                          const uint32_t* coeffs,
                                          size_t coded_bytes,
                                          bool accumulate) noexcept;
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
void tiny_dot_gf32_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint32_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept;

void tiny_dot_gf32_64b_indexed_avx2_gfni(uint8_t* dst,
                                         const uint8_t* const* srcs,
                                         const uint8_t* z_idx,
                                         uint32_t cnt,
                                         bool accumulate) noexcept;

void tiny_scale_gf32_64b_avx2_gfni(uint8_t* dst,
                                   const uint8_t* src,
                                   uint32_t c32,
                                   bool accumulate) noexcept;

void tiny_dot_gf64_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint64_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept;

void tiny_dot_gf64_64b_indexed_avx2_gfni(uint8_t* dst,
                                         const uint8_t* const* srcs,
                                         const uint8_t* z_idx,
                                         uint32_t cnt,
                                         bool accumulate) noexcept;

void tiny_scale_gf64_64b_avx2_gfni(uint8_t* dst,
                                   const uint8_t* src,
                                   uint64_t c64,
                                   bool accumulate) noexcept;

void stream_dot_gf16_1dst_avx2_gfni(uint8_t* dst,
                                    const uint8_t* const* srcs,
                                    const uint16_t* coeffs,
                                    uint32_t cnt,
                                    size_t coded_bytes,
                                    bool accumulate) noexcept;

void stream_m2_eval_cache_avx2_gfni(uint8_t* dst,
                                    const uint8_t* cache_base,
                                    uint32_t A,
                                    uint32_t d,
                                    const uint8_t* c8_vec,
                                    const uint16_t* w16_vec,
                                    size_t coded_bytes) noexcept;

void stream_m2_eval_cache_cm_d5_avx2_gfni(uint8_t* dst,
                                          const uint8_t* cache_base,
                                          uint32_t A,
                                          const uint8_t* c8_vec,
                                          const uint16_t* w16_vec,
                                          size_t coded_bytes) noexcept;

void stream_batch_mul_add_gf16_avx2_gfni(uint8_t* const* dsts,
                                         const uint8_t* const* srcs,
                                         const uint16_t* c16s,
                                         uint64_t init_mask,
                                         uint32_t cnt,
                                         size_t coded_bytes) noexcept;

void stream_r4_add_d_gf8_avx2_gfni(uint8_t* bank_base,
                                   const uint8_t* src,
                                   const uint8_t* c8s,
                                   uint32_t init_mask,
                                   uint32_t d,
                                   size_t coded_bytes) noexcept;

void stream_r4_fold_class_gf8_avx2_gfni(uint8_t* class_base,
                                        uint32_t d,
                                        const uint8_t* rho_pows,
                                        size_t coded_bytes) noexcept;

void stream_r4_add_src_fused_avx2_gfni(uint8_t* raw_p,
                                       uint8_t* mom_base,
                                       uint8_t* old_delay,
                                       uint8_t* new_delay,
                                       const uint8_t* data,
                                       uint8_t z_s,
                                       uint16_t ev_c16,
                                       uint16_t in_c16,
                                       size_t coded_bytes) noexcept;

void stream_m2_rebuild_chunk_avx2_gfni(uint8_t* cache_base,
                                       uint8_t* mom_base,
                                       uint32_t m_mom,
                                       const uint8_t* const* srcs,
                                       const uint8_t* dst_bins,
                                       const uint16_t* c16s,
                                       const uint8_t* z8s,
                                       uint32_t cnt,
                                       size_t coded_bytes) noexcept;

void stream_m2_patch_pair_unfolded_avx2_gfni(uint8_t* cache_base,
                                             uint8_t* mom_base,
                                             const uint8_t* const* srcs_a,
                                             const uint8_t* const* srcs_b,
                                             const uint8_t* dst_bins_a,
                                             const uint8_t* dst_bins_b,
                                             const uint16_t* c16s_a,
                                             const uint16_t* c16s_b,
                                             const uint8_t* z8s,
                                             uint32_t pair_cnt,
                                             size_t coded_bytes) noexcept;

void stream_m2_patch_folded_d5_avx2_gfni(uint8_t* cache_base,
                                         uint8_t* mom_base,
                                         const uint8_t* rho_pows,
                                         const uint8_t* const* srcs,
                                         const uint8_t* dst_as,
                                         const uint8_t* dst_ks,
                                         const uint16_t* c16s,
                                         const uint8_t* z8s,
                                         uint32_t pair_cnt,
                                         uint32_t total_cnt,
                                         size_t coded_bytes) noexcept;

void stream_dot_gf32_1dst_avx2_gfni(uint8_t* dst,
                                    const uint8_t* const* srcs,
                                    const uint32_t* coeffs,
                                    uint32_t cnt,
                                    size_t coded_bytes,
                                    bool accumulate) noexcept;

void stream_mul_add_gf32_1src_avx2_gfni(uint8_t* const* dsts,
                                        uint32_t cnt,
                                        const uint8_t* src,
                                        const uint32_t* coeffs,
                                        size_t coded_bytes,
                                        bool accumulate) noexcept;
#endif

}  // namespace serval::v2::stream
