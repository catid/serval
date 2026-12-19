#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified runtime ISA dispatch wrappers for all 18 v2_stream compute leaves.
// All helpers are `static inline` with `static constexpr` 8-entry jump tables so
// every caller TU emits zero COMDAT/weak symbols and zero `.init_array` entries.

#include "cheetah_rateless/types.hpp"
#include "internal/cheetah_compiler.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

namespace serval::detail {
[[nodiscard]] bool arm64_has_sha3() noexcept;
}  // namespace serval::detail

namespace serval::v2::stream {

static_assert(static_cast<uint32_t>(serval::IsaLevel::Scalar) == 0u);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Neon) == 1u);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Ssse3) == 2u);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx128) == 3u);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx2) == 4u);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx2Gfni) == 5u);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx512) == 6u);
static_assert(static_cast<uint32_t>(serval::IsaLevel::Avx512Gfni) == 7u);

#define SERVAL_V2_SLOT_SCALAR(FN) (&FN##_scalar)

#if defined(CHEETAH_RATELESS_HAS_NEON_KERNELS)
# define SERVAL_V2_SLOT_NEON(FN) (&FN##_neon)
#else
# define SERVAL_V2_SLOT_NEON(FN) SERVAL_V2_SLOT_SCALAR(FN)
#endif

#if defined(CHEETAH_RATELESS_HAS_SSSE3_KERNELS)
# define SERVAL_V2_SLOT_SSSE3(FN) (&FN##_ssse3)
#else
# define SERVAL_V2_SLOT_SSSE3(FN) SERVAL_V2_SLOT_SCALAR(FN)
#endif

#define SERVAL_V2_SLOT_AVX128(FN) SERVAL_V2_SLOT_SSSE3(FN)

#if defined(CHEETAH_RATELESS_HAS_AVX2_KERNELS)
# define SERVAL_V2_SLOT_AVX2(FN) (&FN##_avx2)
#else
# define SERVAL_V2_SLOT_AVX2(FN) SERVAL_V2_SLOT_SSSE3(FN)
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
# define SERVAL_V2_SLOT_AVX2_GFNI(FN) (&FN##_avx2_gfni)
#else
# define SERVAL_V2_SLOT_AVX2_GFNI(FN) SERVAL_V2_SLOT_AVX2(FN)
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX512_KERNELS)
# define SERVAL_V2_SLOT_AVX512(FN) (&FN##_avx512)
#else
# define SERVAL_V2_SLOT_AVX512(FN) SERVAL_V2_SLOT_AVX2(FN)
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
# define SERVAL_V2_SLOT_AVX512_GFNI(FN) (&FN##_avx512_gfni)
#elif defined(CHEETAH_RATELESS_HAS_AVX512_KERNELS)
# define SERVAL_V2_SLOT_AVX512_GFNI(FN) (&FN##_avx512)
#else
# define SERVAL_V2_SLOT_AVX512_GFNI(FN) SERVAL_V2_SLOT_AVX2_GFNI(FN)
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS)
# define SERVAL_V2_RESOLVE_SHA3_FASTPATH(FN, ISA)                                 \
    do {                                                                          \
        if ((ISA) == serval::IsaLevel::Neon && serval::detail::arm64_has_sha3()) { \
            return &FN##_neon_sha3;                                               \
        }                                                                         \
    } while (false)
#else
# define SERVAL_V2_RESOLVE_SHA3_FASTPATH(FN, ISA) ((void)0)
#endif

#define SERVAL_V2_RESOLVE_FN(FN)                                                    \
    static inline decltype(&FN##_scalar) resolve_##FN(serval::IsaLevel isa) noexcept { \
        using Fn = decltype(&FN##_scalar);                                          \
        SERVAL_V2_RESOLVE_SHA3_FASTPATH(FN, isa);                                   \
        static constexpr Fn kTable[8] = {                                           \
            SERVAL_V2_SLOT_SCALAR(FN),                                              \
            SERVAL_V2_SLOT_NEON(FN),                                                \
            SERVAL_V2_SLOT_SSSE3(FN),                                               \
            SERVAL_V2_SLOT_AVX128(FN),                                              \
            SERVAL_V2_SLOT_AVX2(FN),                                                \
            SERVAL_V2_SLOT_AVX2_GFNI(FN),                                           \
            SERVAL_V2_SLOT_AVX512(FN),                                              \
            SERVAL_V2_SLOT_AVX512_GFNI(FN),                                         \
        };                                                                          \
        const uint32_t idx = static_cast<uint32_t>(isa);                            \
        return kTable[(idx < 8u) ? idx : 0u];                                       \
    }

SERVAL_V2_RESOLVE_FN(tiny_dot_gf32_64b)
SERVAL_V2_RESOLVE_FN(tiny_dot_gf32_64b_indexed)
SERVAL_V2_RESOLVE_FN(tiny_scale_gf32_64b)
SERVAL_V2_RESOLVE_FN(tiny_dot_gf64_64b)
SERVAL_V2_RESOLVE_FN(tiny_dot_gf64_64b_indexed)
SERVAL_V2_RESOLVE_FN(tiny_scale_gf64_64b)
SERVAL_V2_RESOLVE_FN(stream_dot_gf16_1dst)
SERVAL_V2_RESOLVE_FN(stream_m2_eval_cache)
SERVAL_V2_RESOLVE_FN(stream_m2_eval_cache_cm_d5)
SERVAL_V2_RESOLVE_FN(stream_batch_mul_add_gf16)
SERVAL_V2_RESOLVE_FN(stream_r4_add_d_gf8)
SERVAL_V2_RESOLVE_FN(stream_r4_fold_class_gf8)
SERVAL_V2_RESOLVE_FN(stream_r4_add_src_fused)
SERVAL_V2_RESOLVE_FN(stream_r4_add_src_r0_fused)
SERVAL_V2_RESOLVE_FN(stream_m2_rebuild_chunk)
SERVAL_V2_RESOLVE_FN(stream_m2_patch_pair_unfolded)
SERVAL_V2_RESOLVE_FN(stream_m2_patch_folded_d5)
SERVAL_V2_RESOLVE_FN(stream_dot_gf32_1dst)
SERVAL_V2_RESOLVE_FN(stream_mul_add_gf32_1src)
SERVAL_V2_RESOLVE_FN(stream_uep_sr4_gf8)
SERVAL_V2_RESOLVE_FN(stream_uep_sr6_gf8)
SERVAL_V2_RESOLVE_FN(stream_uep_dot_gf32_1dst)

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        if (CHEETAH_LIKELY((ISA) == serval::IsaLevel::Avx512Gfni)) {          \
            FN##_avx512_gfni(__VA_ARGS__);                                    \
            return;                                                           \
        }                                                                     \
        resolve_##FN(ISA)(__VA_ARGS__);                                       \
    } while (false)
#elif defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        if (CHEETAH_LIKELY((ISA) == serval::IsaLevel::Avx2Gfni)) {            \
            FN##_avx2_gfni(__VA_ARGS__);                                      \
            return;                                                           \
        }                                                                     \
        resolve_##FN(ISA)(__VA_ARGS__);                                       \
    } while (false)
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS)
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        if (CHEETAH_LIKELY((ISA) == serval::IsaLevel::Neon)) {                \
            if (CHEETAH_LIKELY(serval::detail::arm64_has_sha3())) {           \
                FN##_neon_sha3(__VA_ARGS__);                                  \
            } else {                                                          \
                FN##_neon(__VA_ARGS__);                                       \
            }                                                                 \
            return;                                                           \
        }                                                                     \
        resolve_##FN(ISA)(__VA_ARGS__);                                       \
    } while (false)
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(CHEETAH_RATELESS_HAS_NEON_KERNELS)
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        if (CHEETAH_LIKELY((ISA) == serval::IsaLevel::Neon)) {                \
            FN##_neon(__VA_ARGS__);                                           \
            return;                                                           \
        }                                                                     \
        resolve_##FN(ISA)(__VA_ARGS__);                                       \
    } while (false)
#else
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        resolve_##FN(ISA)(__VA_ARGS__);                                       \
    } while (false)
#endif

static inline void dispatch_tiny_dot_gf32_64b(serval::IsaLevel isa,
                                              uint8_t* dst, const uint8_t* const* srcs,
                                              const uint32_t* coeffs, uint32_t cnt,
                                              bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_dot_gf32_64b, isa, dst, srcs, coeffs, cnt, accumulate);
}

static inline void dispatch_tiny_dot_gf32_64b_indexed(serval::IsaLevel isa,
                                                      uint8_t* dst, const uint8_t* const* srcs,
                                                      const uint8_t* z_idx, uint32_t cnt,
                                                      bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_dot_gf32_64b_indexed, isa, dst, srcs, z_idx, cnt, accumulate);
}

static inline void dispatch_tiny_scale_gf32_64b(serval::IsaLevel isa,
                                                uint8_t* dst, const uint8_t* src,
                                                uint32_t c32, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_scale_gf32_64b, isa, dst, src, c32, accumulate);
}

static inline void dispatch_tiny_dot_gf64_64b(serval::IsaLevel isa,
                                              uint8_t* dst, const uint8_t* const* srcs,
                                              const uint64_t* coeffs, uint32_t cnt,
                                              bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_dot_gf64_64b, isa, dst, srcs, coeffs, cnt, accumulate);
}

static inline void dispatch_tiny_dot_gf64_64b_indexed(serval::IsaLevel isa,
                                                      uint8_t* dst, const uint8_t* const* srcs,
                                                      const uint8_t* z_idx, uint32_t cnt,
                                                      bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_dot_gf64_64b_indexed, isa, dst, srcs, z_idx, cnt, accumulate);
}

static inline void dispatch_tiny_scale_gf64_64b(serval::IsaLevel isa,
                                                uint8_t* dst, const uint8_t* src,
                                                uint64_t c64, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_scale_gf64_64b, isa, dst, src, c64, accumulate);
}

static inline void dispatch_stream_dot_gf16_1dst(serval::IsaLevel isa,
                                                 uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint16_t* coeffs, uint32_t cnt,
                                                 size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_dot_gf16_1dst, isa, dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

static inline void dispatch_stream_m2_eval_cache(serval::IsaLevel isa,
                                                 uint8_t* dst, const uint8_t* cache_base,
                                                 uint32_t A, uint32_t d,
                                                 const uint8_t* c8_vec, const uint16_t* w16_vec,
                                                 size_t coded_bytes, size_t cache_stride = 0u) noexcept {
    if (cache_stride == 0u) cache_stride = coded_bytes;
    SERVAL_V2_DISPATCH_CALL(stream_m2_eval_cache, isa, dst, cache_base, A, d, c8_vec, w16_vec, coded_bytes, cache_stride);
}

static inline void dispatch_stream_m2_eval_cache_cm_d5(serval::IsaLevel isa,
                                                       uint8_t* dst, const uint8_t* cache_base,
                                                       uint32_t A, const uint8_t* c8_vec,
                                                       const uint16_t* w16_vec,
                                                       size_t coded_bytes, size_t cache_stride = 0u) noexcept {
    if (cache_stride == 0u) cache_stride = coded_bytes;
    SERVAL_V2_DISPATCH_CALL(stream_m2_eval_cache_cm_d5, isa, dst, cache_base, A, c8_vec, w16_vec, coded_bytes, cache_stride);
}

static inline void dispatch_stream_batch_mul_add_gf16(serval::IsaLevel isa,
                                                      uint8_t* const* dsts,
                                                      const uint8_t* const* srcs,
                                                      const uint16_t* c16s, uint64_t init_mask,
                                                      uint32_t cnt, size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_batch_mul_add_gf16, isa, dsts, srcs, c16s, init_mask, cnt, coded_bytes);
}

static inline void dispatch_stream_r4_add_d_gf8(serval::IsaLevel isa,
                                                uint8_t* bank_base, const uint8_t* src,
                                                const uint8_t* c8s, uint32_t init_mask,
                                                uint32_t d, size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_r4_add_d_gf8, isa, bank_base, src, c8s, init_mask, d, coded_bytes);
}

static inline void dispatch_stream_r4_fold_class_gf8(serval::IsaLevel isa,
                                                     uint8_t* class_base, uint32_t d,
                                                     const uint8_t* rho_pows,
                                                     size_t coded_bytes, size_t cache_stride = 0u) noexcept {
    if (cache_stride == 0u) cache_stride = coded_bytes;
    SERVAL_V2_DISPATCH_CALL(stream_r4_fold_class_gf8, isa, class_base, d, rho_pows, coded_bytes, cache_stride);
}

static inline void dispatch_stream_r4_add_src_fused(serval::IsaLevel isa,
                                                    uint8_t* raw_p, uint8_t* mom_base,
                                                    uint8_t* old_delay, uint8_t* new_delay,
                                                    const uint8_t* data, uint8_t z_s,
                                                    uint16_t ev_c16, uint16_t in_c16,
                                                    size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_r4_add_src_fused, isa, raw_p, mom_base, old_delay, new_delay,
                            data, z_s, ev_c16, in_c16, coded_bytes);
}

static inline void dispatch_stream_r4_add_src_r0_fused(serval::IsaLevel isa,
                                                       uint8_t* raw_p, uint8_t* mom_base,
                                                       uint8_t* ev_dst, uint8_t* in_dst,
                                                       const uint8_t* data, uint8_t z_s,
                                                       uint16_t ev_c16, uint16_t in_c16,
                                                       size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_r4_add_src_r0_fused, isa, raw_p, mom_base, ev_dst, in_dst,
                            data, z_s, ev_c16, in_c16, coded_bytes);
}

static inline void dispatch_stream_m2_rebuild_chunk(serval::IsaLevel isa,
                                                    uint8_t* cache_base, uint8_t* mom_base,
                                                    uint32_t m_mom, const uint8_t* const* srcs,
                                                    const uint8_t* dst_bins, const uint16_t* c16s,
                                                    const uint8_t* z8s, uint32_t cnt,
                                                    size_t coded_bytes, size_t cache_stride = 0u) noexcept {
    if (cache_stride == 0u) cache_stride = coded_bytes;
    SERVAL_V2_DISPATCH_CALL(stream_m2_rebuild_chunk, isa, cache_base, mom_base, m_mom, srcs,
                            dst_bins, c16s, z8s, cnt, coded_bytes, cache_stride);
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
                                                          size_t coded_bytes, size_t cache_stride = 0u) noexcept {
    if (cache_stride == 0u) cache_stride = coded_bytes;
    SERVAL_V2_DISPATCH_CALL(stream_m2_patch_pair_unfolded, isa, cache_base, mom_base, srcs_a, srcs_b,
                            dst_bins_a, dst_bins_b, c16s_a, c16s_b, z8s, pair_cnt, coded_bytes, cache_stride);
}

static inline void dispatch_stream_m2_patch_folded_d5(serval::IsaLevel isa,
                                                      uint8_t* cache_base, uint8_t* mom_base,
                                                      const uint8_t* rho_pows,
                                                      const uint8_t* const* srcs,
                                                      const uint8_t* dst_as, const uint8_t* dst_ks,
                                                      const uint16_t* c16s, const uint8_t* z8s,
                                                      uint32_t pair_cnt, uint32_t total_cnt,
                                                      size_t coded_bytes, size_t cache_stride = 0u) noexcept {
    if (cache_stride == 0u) cache_stride = coded_bytes;
    SERVAL_V2_DISPATCH_CALL(stream_m2_patch_folded_d5, isa, cache_base, mom_base, rho_pows, srcs,
                            dst_as, dst_ks, c16s, z8s, pair_cnt, total_cnt, coded_bytes, cache_stride);
}

static inline void dispatch_stream_dot_gf32_1dst(serval::IsaLevel isa,
                                                 uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint32_t* coeffs, uint32_t cnt,
                                                 size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_dot_gf32_1dst, isa, dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

static inline void dispatch_stream_mul_add_gf32_1src(serval::IsaLevel isa,
                                                     uint8_t* const* dsts, uint32_t cnt,
                                                     const uint8_t* src, const uint32_t* coeffs,
                                                     size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_mul_add_gf32_1src, isa, dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

// Self-reciprocal polynomial constant-sharing & loop-inverted register-resident parity leaves:
// Correspondence with Jeff Reid <jeffareid@jeffareid.net>
static inline void dispatch_stream_uep_sr4_gf8(serval::IsaLevel isa,
                                               uint8_t* sr_cache, size_t slot_stride,
                                               const uint8_t* const* srcs, uint32_t cnt,
                                               size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_uep_sr4_gf8, isa, sr_cache, slot_stride, srcs, cnt, coded_bytes);
}

static inline void dispatch_stream_uep_sr6_gf8(serval::IsaLevel isa,
                                               uint8_t* sr_cache, size_t slot_stride,
                                               const uint8_t* const* srcs, uint32_t cnt,
                                               size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_uep_sr6_gf8, isa, sr_cache, slot_stride, srcs, cnt, coded_bytes);
}

static inline void dispatch_stream_uep_dot_gf32_1dst(serval::IsaLevel isa,
                                                     uint8_t* dst, const uint8_t* const* srcs,
                                                     const uint32_t* coeffs, uint32_t cnt,
                                                     size_t plane_stride, size_t q_simd,
                                                     bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_uep_dot_gf32_1dst, isa, dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}

#undef SERVAL_V2_DISPATCH_CALL
#undef SERVAL_V2_RESOLVE_FN
#undef SERVAL_V2_SLOT_SCALAR
#undef SERVAL_V2_SLOT_NEON
#undef SERVAL_V2_SLOT_SSSE3
#undef SERVAL_V2_SLOT_AVX128
#undef SERVAL_V2_SLOT_AVX2
#undef SERVAL_V2_SLOT_AVX2_GFNI
#undef SERVAL_V2_SLOT_AVX512
#undef SERVAL_V2_SLOT_AVX512_GFNI

}  // namespace serval::v2::stream
