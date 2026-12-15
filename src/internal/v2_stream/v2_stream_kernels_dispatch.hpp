#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified runtime ISA dispatch wrappers for all 18 v2_stream compute leaves.
// All helpers are `static inline` so every caller TU emits zero COMDAT/weak symbols.

#include "cheetah_rateless/types.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

namespace serval::v2::stream {

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
# define SERVAL_V2_TRY_AVX512_GFNI(FN, ISA, ...) \
    if ((ISA) == serval::IsaLevel::Avx512Gfni) { FN##_avx512_gfni(__VA_ARGS__); return; }
#else
# define SERVAL_V2_TRY_AVX512_GFNI(FN, ISA, ...)
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX512_KERNELS)
# define SERVAL_V2_TRY_AVX512(FN, ISA, ...) \
    if ((ISA) == serval::IsaLevel::Avx512 || (ISA) == serval::IsaLevel::Avx512Gfni) { FN##_avx512(__VA_ARGS__); return; }
#else
# define SERVAL_V2_TRY_AVX512(FN, ISA, ...)
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
# define SERVAL_V2_TRY_AVX2_GFNI(FN, ISA, ...) \
    if ((ISA) == serval::IsaLevel::Avx2Gfni || (ISA) == serval::IsaLevel::Avx512Gfni) { FN##_avx2_gfni(__VA_ARGS__); return; }
#else
# define SERVAL_V2_TRY_AVX2_GFNI(FN, ISA, ...)
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX2_KERNELS)
# define SERVAL_V2_TRY_AVX2(FN, ISA, ...) \
    if ((ISA) == serval::IsaLevel::Avx2 || (ISA) == serval::IsaLevel::Avx2Gfni || \
        (ISA) == serval::IsaLevel::Avx512 || (ISA) == serval::IsaLevel::Avx512Gfni) { FN##_avx2(__VA_ARGS__); return; }
#else
# define SERVAL_V2_TRY_AVX2(FN, ISA, ...)
#endif

#if defined(CHEETAH_RATELESS_HAS_SSSE3_KERNELS)
# define SERVAL_V2_TRY_SSSE3(FN, ISA, ...) \
    if ((ISA) == serval::IsaLevel::Ssse3 || (ISA) == serval::IsaLevel::Avx128 || \
        (ISA) == serval::IsaLevel::Avx2 || (ISA) == serval::IsaLevel::Avx2Gfni || \
        (ISA) == serval::IsaLevel::Avx512 || (ISA) == serval::IsaLevel::Avx512Gfni) { FN##_ssse3(__VA_ARGS__); return; }
#else
# define SERVAL_V2_TRY_SSSE3(FN, ISA, ...)
#endif

#if defined(CHEETAH_RATELESS_HAS_NEON_KERNELS) || defined(__aarch64__) || defined(_M_ARM64)
# define SERVAL_V2_TRY_NEON(FN, ISA, ...) \
    if ((ISA) == serval::IsaLevel::Neon) { FN##_neon(__VA_ARGS__); return; }
#else
# define SERVAL_V2_TRY_NEON(FN, ISA, ...)
#endif

#define SERVAL_V2_DISPATCH_BODY(FN, ISA, ...)           \
    do {                                                \
        SERVAL_V2_TRY_AVX512_GFNI(FN, ISA, __VA_ARGS__) \
        SERVAL_V2_TRY_AVX512(FN, ISA, __VA_ARGS__)      \
        SERVAL_V2_TRY_AVX2_GFNI(FN, ISA, __VA_ARGS__)   \
        SERVAL_V2_TRY_AVX2(FN, ISA, __VA_ARGS__)        \
        SERVAL_V2_TRY_SSSE3(FN, ISA, __VA_ARGS__)       \
        SERVAL_V2_TRY_NEON(FN, ISA, __VA_ARGS__)        \
        FN##_scalar(__VA_ARGS__);                       \
    } while (false)

static inline void dispatch_tiny_dot_gf32_64b(serval::IsaLevel isa,
                                              uint8_t* dst, const uint8_t* const* srcs,
                                              const uint32_t* coeffs, uint32_t cnt,
                                              bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(tiny_dot_gf32_64b, isa, dst, srcs, coeffs, cnt, accumulate);
}

static inline void dispatch_tiny_dot_gf32_64b_indexed(serval::IsaLevel isa,
                                                      uint8_t* dst, const uint8_t* const* srcs,
                                                      const uint8_t* z_idx, uint32_t cnt,
                                                      bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(tiny_dot_gf32_64b_indexed, isa, dst, srcs, z_idx, cnt, accumulate);
}

static inline void dispatch_tiny_scale_gf32_64b(serval::IsaLevel isa,
                                                uint8_t* dst, const uint8_t* src,
                                                uint32_t c32, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(tiny_scale_gf32_64b, isa, dst, src, c32, accumulate);
}

static inline void dispatch_tiny_dot_gf64_64b(serval::IsaLevel isa,
                                              uint8_t* dst, const uint8_t* const* srcs,
                                              const uint64_t* coeffs, uint32_t cnt,
                                              bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(tiny_dot_gf64_64b, isa, dst, srcs, coeffs, cnt, accumulate);
}

static inline void dispatch_tiny_dot_gf64_64b_indexed(serval::IsaLevel isa,
                                                      uint8_t* dst, const uint8_t* const* srcs,
                                                      const uint8_t* z_idx, uint32_t cnt,
                                                      bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(tiny_dot_gf64_64b_indexed, isa, dst, srcs, z_idx, cnt, accumulate);
}

static inline void dispatch_tiny_scale_gf64_64b(serval::IsaLevel isa,
                                                uint8_t* dst, const uint8_t* src,
                                                uint64_t c64, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(tiny_scale_gf64_64b, isa, dst, src, c64, accumulate);
}

static inline void dispatch_stream_dot_gf16_1dst(serval::IsaLevel isa,
                                                 uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint16_t* coeffs, uint32_t cnt,
                                                 size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_dot_gf16_1dst, isa, dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

static inline void dispatch_stream_m2_eval_cache(serval::IsaLevel isa,
                                                 uint8_t* dst, const uint8_t* cache_base,
                                                 uint32_t A, uint32_t d,
                                                 const uint8_t* c8_vec, const uint16_t* w16_vec,
                                                 size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_m2_eval_cache, isa, dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes);
}

static inline void dispatch_stream_m2_eval_cache_cm_d5(serval::IsaLevel isa,
                                                       uint8_t* dst, const uint8_t* cache_base,
                                                       uint32_t A, const uint8_t* c8_vec,
                                                       const uint16_t* w16_vec,
                                                       size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_m2_eval_cache_cm_d5, isa, dst, cache_base, A, c8_vec, w16_vec, coded_bytes);
}

static inline void dispatch_stream_batch_mul_add_gf16(serval::IsaLevel isa,
                                                      uint8_t* const* dsts,
                                                      const uint8_t* const* srcs,
                                                      const uint16_t* c16s, uint64_t init_mask,
                                                      uint32_t cnt, size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_batch_mul_add_gf16, isa, dsts, srcs, c16s, init_mask, cnt, coded_bytes);
}

static inline void dispatch_stream_r4_add_d_gf8(serval::IsaLevel isa,
                                                uint8_t* bank_base, const uint8_t* src,
                                                const uint8_t* c8s, uint32_t init_mask,
                                                uint32_t d, size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_r4_add_d_gf8, isa, bank_base, src, c8s, init_mask, d, coded_bytes);
}

static inline void dispatch_stream_r4_fold_class_gf8(serval::IsaLevel isa,
                                                     uint8_t* class_base, uint32_t d,
                                                     const uint8_t* rho_pows,
                                                     size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_r4_fold_class_gf8, isa, class_base, d, rho_pows, coded_bytes);
}

static inline void dispatch_stream_r4_add_src_fused(serval::IsaLevel isa,
                                                    uint8_t* raw_p, uint8_t* mom_base,
                                                    uint8_t* old_delay, uint8_t* new_delay,
                                                    const uint8_t* data, uint8_t z_s,
                                                    uint16_t ev_c16, uint16_t in_c16,
                                                    size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_r4_add_src_fused, isa, raw_p, mom_base, old_delay, new_delay,
                            data, z_s, ev_c16, in_c16, coded_bytes);
}

static inline void dispatch_stream_m2_rebuild_chunk(serval::IsaLevel isa,
                                                    uint8_t* cache_base, uint8_t* mom_base,
                                                    uint32_t m_mom, const uint8_t* const* srcs,
                                                    const uint8_t* dst_bins, const uint16_t* c16s,
                                                    const uint8_t* z8s, uint32_t cnt,
                                                    size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_m2_rebuild_chunk, isa, cache_base, mom_base, m_mom, srcs,
                            dst_bins, c16s, z8s, cnt, coded_bytes);
}

static inline void dispatch_stream_m2_patch_pair_unfolded(serval::IsaLevel isa,
                                                          uint8_t* cache_base, uint8_t* mom_base,
                                                          const uint8_t* const* srcs_a,
                                                          const uint8_t* const* srcs_b,
                                                          const uint8_t* dst_bins_a,
                                                          const uint8_t* dst_bins_b,
                                                          const uint16_t* c16s_a,
                                                          const uint16_t* c16s_b,
                                                          const uint8_t* z8s, uint32_t pair_cnt,
                                                          size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_m2_patch_pair_unfolded, isa, cache_base, mom_base, srcs_a, srcs_b,
                            dst_bins_a, dst_bins_b, c16s_a, c16s_b, z8s, pair_cnt, coded_bytes);
}

static inline void dispatch_stream_m2_patch_folded_d5(serval::IsaLevel isa,
                                                      uint8_t* cache_base, uint8_t* mom_base,
                                                      const uint8_t* rho_pows,
                                                      const uint8_t* const* srcs,
                                                      const uint8_t* dst_as, const uint8_t* dst_ks,
                                                      const uint16_t* c16s, const uint8_t* z8s,
                                                      uint32_t pair_cnt, uint32_t total_cnt,
                                                      size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_m2_patch_folded_d5, isa, cache_base, mom_base, rho_pows, srcs,
                            dst_as, dst_ks, c16s, z8s, pair_cnt, total_cnt, coded_bytes);
}

static inline void dispatch_stream_dot_gf32_1dst(serval::IsaLevel isa,
                                                 uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint32_t* coeffs, uint32_t cnt,
                                                 size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_dot_gf32_1dst, isa, dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

static inline void dispatch_stream_mul_add_gf32_1src(serval::IsaLevel isa,
                                                     uint8_t* const* dsts, uint32_t cnt,
                                                     const uint8_t* src, const uint32_t* coeffs,
                                                     size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_BODY(stream_mul_add_gf32_1src, isa, dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

#undef SERVAL_V2_DISPATCH_BODY
#undef SERVAL_V2_TRY_AVX512_GFNI
#undef SERVAL_V2_TRY_AVX512
#undef SERVAL_V2_TRY_AVX2_GFNI
#undef SERVAL_V2_TRY_AVX2
#undef SERVAL_V2_TRY_SSSE3
#undef SERVAL_V2_TRY_NEON

}  // namespace serval::v2::stream
