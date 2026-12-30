#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Unified runtime ISA dispatch wrappers for all 17 v2_stream compute leaves.
// All helpers are `static inline` with compile-time function addresses so
// every caller TU emits zero COMDAT/weak symbols and zero `.init_array` entries.

#include <type_traits>

#include "internal/serval_types.hpp"
#include "internal/serval_compiler.hpp"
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

// Pre-resolved dispatch tag cached once at encoder/decoder init (`SV-OPT-02`),
// eliminating per-call cross-TU `arm64_has_sha3()` + atomic loads under `-fno-lto`.
enum class StreamIsa : uint8_t {
    Scalar = 0u,
    Neon = 1u,
    Ssse3 = 2u,
    Avx128 = 3u,
    Avx2 = 4u,
    Avx2Gfni = 5u,
    Avx512 = 6u,
    Avx512Gfni = 7u,
    NeonSha3 = 8u,
    WasmSimd128 = 9u,
};

[[nodiscard]] static inline StreamIsa resolve_stream_isa(serval::IsaLevel isa) noexcept {
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
    return (isa == serval::IsaLevel::WasmSimd128) ? StreamIsa::WasmSimd128 : StreamIsa::Scalar;
#else
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
    if (isa == serval::IsaLevel::Neon && serval::detail::arm64_has_sha3()) {
        return StreamIsa::NeonSha3;
    }
#endif
    const uint32_t idx = static_cast<uint32_t>(isa);
    return (idx < 8u) ? static_cast<StreamIsa>(idx) : StreamIsa::Scalar;
#endif
}

[[nodiscard]] static SERVAL_FORCE_INLINE StreamIsa to_stream_isa(StreamIsa isa) noexcept {
    return isa;
}
[[nodiscard]] static SERVAL_FORCE_INLINE StreamIsa to_stream_isa(serval::IsaLevel isa) noexcept {
    return resolve_stream_isa(isa);
}

#define SERVAL_V2_SLOT_SCALAR(FN) (&FN##_scalar)

#if defined(SERVAL_HAS_NEON_KERNELS) || (defined(SERVAL_SWIFTPM_BUILD) && (defined(__aarch64__) || defined(_M_ARM64)))
# define SERVAL_V2_SLOT_NEON(FN) (&FN##_neon)
#else
# define SERVAL_V2_SLOT_NEON(FN) SERVAL_V2_SLOT_SCALAR(FN)
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
# define SERVAL_V2_SLOT_NEON_SHA3(FN) (&FN##_neon_sha3)
#else
# define SERVAL_V2_SLOT_NEON_SHA3(FN) SERVAL_V2_SLOT_NEON(FN)
#endif

#if defined(SERVAL_HAS_SSSE3_KERNELS)
# define SERVAL_V2_SLOT_SSSE3(FN) (&FN##_ssse3)
#else
# define SERVAL_V2_SLOT_SSSE3(FN) SERVAL_V2_SLOT_SCALAR(FN)
#endif

#if defined(SERVAL_HAS_AVX128_KERNELS)
# define SERVAL_V2_SLOT_AVX128(FN) (&FN##_avx128)
#else
# define SERVAL_V2_SLOT_AVX128(FN) SERVAL_V2_SLOT_SSSE3(FN)
#endif

#if defined(SERVAL_HAS_AVX2_KERNELS)
# define SERVAL_V2_SLOT_AVX2(FN) (&FN##_avx2)
#else
# define SERVAL_V2_SLOT_AVX2(FN) SERVAL_V2_SLOT_SSSE3(FN)
#endif

#if defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
# define SERVAL_V2_SLOT_AVX2_GFNI(FN) (&FN##_avx2_gfni)
#else
# define SERVAL_V2_SLOT_AVX2_GFNI(FN) SERVAL_V2_SLOT_AVX2(FN)
#endif

#if defined(SERVAL_HAS_AVX512_KERNELS)
# define SERVAL_V2_SLOT_AVX512(FN) (&FN##_avx512)
#else
# define SERVAL_V2_SLOT_AVX512(FN) SERVAL_V2_SLOT_AVX2(FN)
#endif

#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
# define SERVAL_V2_SLOT_AVX512_GFNI(FN) (&FN##_avx512_gfni)
#elif defined(SERVAL_HAS_AVX512_KERNELS)
# define SERVAL_V2_SLOT_AVX512_GFNI(FN) (&FN##_avx512)
#else
# define SERVAL_V2_SLOT_AVX512_GFNI(FN) SERVAL_V2_SLOT_AVX2_GFNI(FN)
#endif

#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
#define SERVAL_V2_RESOLVE_FN(FN)                                                    \
    template <typename IsaT>                                                        \
    static inline decltype(&FN##_scalar) resolve_##FN(IsaT isa_in) noexcept {       \
        const StreamIsa isa = to_stream_isa(isa_in);                                \
        return isa == StreamIsa::WasmSimd128 ? &FN##_wasm_simd128 : &FN##_scalar;   \
    }
#else
#define SERVAL_V2_RESOLVE_FN(FN)                                                    \
    template <typename IsaT>                                                        \
    static inline decltype(&FN##_scalar) resolve_##FN(IsaT isa_in) noexcept {       \
        const StreamIsa isa = to_stream_isa(isa_in);                                \
        using Fn = decltype(&FN##_scalar);                                          \
        static constexpr Fn kTable[9] = {                                           \
            SERVAL_V2_SLOT_SCALAR(FN),                                              \
            SERVAL_V2_SLOT_NEON(FN),                                                \
            SERVAL_V2_SLOT_SSSE3(FN),                                               \
            SERVAL_V2_SLOT_AVX128(FN),                                              \
            SERVAL_V2_SLOT_AVX2(FN),                                                \
            SERVAL_V2_SLOT_AVX2_GFNI(FN),                                           \
            SERVAL_V2_SLOT_AVX512(FN),                                              \
            SERVAL_V2_SLOT_AVX512_GFNI(FN),                                         \
            SERVAL_V2_SLOT_NEON_SHA3(FN),                                           \
        };                                                                          \
        const uint32_t idx = static_cast<uint32_t>(isa);                            \
        return kTable[(idx < 9u) ? idx : 0u];                                       \
    }
#endif

SERVAL_V2_RESOLVE_FN(tiny_dot_gf32_64b)
SERVAL_V2_RESOLVE_FN(tiny_dot_gf32_64b_indexed)
SERVAL_V2_RESOLVE_FN(tiny_scale_gf32_64b)
SERVAL_V2_RESOLVE_FN(stream_dot_gf16_1dst)
SERVAL_V2_RESOLVE_FN(stream_v3_eval_cache)
SERVAL_V2_RESOLVE_FN(stream_v3_add_src_slide)
SERVAL_V2_RESOLVE_FN(stream_v3_patch_cache_batch)
SERVAL_V2_RESOLVE_FN(stream_dot_gf8_1dst)
SERVAL_V2_RESOLVE_FN(stream_xor_1dst)
SERVAL_V2_RESOLVE_FN(stream_xor3_buf)
SERVAL_V2_RESOLVE_FN(stream_scale_gf8_1src)
SERVAL_V2_RESOLVE_FN(stream_mul_add_gf8_1src)
SERVAL_V2_RESOLVE_FN(stream_scale_gf16_1src)
SERVAL_V2_RESOLVE_FN(stream_mul_add_gf16_1src)
SERVAL_V2_RESOLVE_FN(stream_dot_gf32_1dst)
SERVAL_V2_RESOLVE_FN(stream_mul_add_gf32_1src)
SERVAL_V2_RESOLVE_FN(stream_uep_dot_gf32_1dst)

#if defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        const StreamIsa s_isa_ = to_stream_isa(ISA);                          \
        if (SERVAL_LIKELY(s_isa_ == StreamIsa::Avx512Gfni)) {                 \
            FN##_avx512_gfni(__VA_ARGS__);                                    \
            return;                                                           \
        }                                                                     \
        resolve_##FN(s_isa_)(__VA_ARGS__);                                    \
    } while (false)
#elif defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        const StreamIsa s_isa_ = to_stream_isa(ISA);                          \
        if (SERVAL_LIKELY(s_isa_ == StreamIsa::Avx2Gfni)) {                   \
            FN##_avx2_gfni(__VA_ARGS__);                                      \
            return;                                                           \
        }                                                                     \
        resolve_##FN(s_isa_)(__VA_ARGS__);                                    \
    } while (false)
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        const StreamIsa s_isa_ = to_stream_isa(ISA);                          \
        if (SERVAL_LIKELY(s_isa_ == StreamIsa::NeonSha3)) {                   \
            FN##_neon_sha3(__VA_ARGS__);                                      \
            return;                                                           \
        }                                                                     \
        if (SERVAL_LIKELY(s_isa_ == StreamIsa::Neon)) {                       \
            FN##_neon(__VA_ARGS__);                                           \
            return;                                                           \
        }                                                                     \
        resolve_##FN(s_isa_)(__VA_ARGS__);                                    \
    } while (false)
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        const StreamIsa s_isa_ = to_stream_isa(ISA);                          \
        if (SERVAL_LIKELY(s_isa_ == StreamIsa::Neon)) {                       \
            FN##_neon(__VA_ARGS__);                                           \
            return;                                                           \
        }                                                                     \
        resolve_##FN(s_isa_)(__VA_ARGS__);                                    \
    } while (false)
#else
# define SERVAL_V2_DISPATCH_CALL(FN, ISA, ...)                                \
    do {                                                                      \
        resolve_##FN(to_stream_isa(ISA))(__VA_ARGS__);                        \
    } while (false)
#endif

template <typename IsaT>
static inline void dispatch_tiny_dot_gf32_64b(IsaT isa,
                                              uint8_t* dst, const uint8_t* const* srcs,
                                              const uint32_t* coeffs, uint32_t cnt,
                                              bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_dot_gf32_64b, isa, dst, srcs, coeffs, cnt, accumulate);
}

template <typename IsaT>
static inline void dispatch_tiny_dot_gf32_64b_indexed(IsaT isa,
                                                      uint8_t* dst, const uint8_t* const* srcs,
                                                      const uint8_t* z_idx, uint32_t cnt,
                                                      bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_dot_gf32_64b_indexed, isa, dst, srcs, z_idx, cnt, accumulate);
}

template <typename IsaT>
static inline void dispatch_tiny_scale_gf32_64b(IsaT isa,
                                                uint8_t* dst, const uint8_t* src,
                                                uint32_t c32, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(tiny_scale_gf32_64b, isa, dst, src, c32, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_dot_gf16_1dst(IsaT isa,
                                                 uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint16_t* coeffs, uint32_t cnt,
                                                 size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_dot_gf16_1dst, isa, dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_v3_eval_cache(IsaT isa,
                                                 uint8_t* dst,
                                                 const uint8_t* wire_or_null,
                                                 uint8_t* crt_base,
                                                 const uint8_t* const* crt_ptrs_or_null,
                                                 const uint8_t* crt_coeffs, uint32_t crt_cnt,
                                                 uint8_t* mom_base, const uint16_t* wm16,
                                                 const uint8_t* const* patch_srcs,
                                                 const uint16_t* patch_s0,
                                                 const uint16_t* patch_s1,
                                                 const uint16_t* patch_s2,
                                                 const uint16_t* patch_yp4,
                                                 uint32_t patch_cnt,
                                                 size_t coded_bytes, bool reverse_strips) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_v3_eval_cache, isa, dst, wire_or_null, crt_base,
                            crt_ptrs_or_null, crt_coeffs, crt_cnt, mom_base, wm16,
                            patch_srcs, patch_s0, patch_s1, patch_s2, patch_yp4, patch_cnt,
                            coded_bytes, reverse_strips);
}

template <typename IsaT>
static inline void dispatch_stream_v3_add_src_slide(IsaT isa,
                                                    uint8_t* raw_p,
                                                    uint8_t* ev_b0, uint8_t* ev_b1, uint8_t* ev_b2,
                                                    uint8_t* in_b0, uint8_t* in_b1, uint8_t* in_b2,
                                                    uint8_t* mom_base, const uint8_t* data,
                                                    const uint16_t* ev_ypows4,
                                                    const uint16_t* in_ypows4,
                                                    size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_v3_add_src_slide, isa, raw_p, ev_b0, ev_b1, ev_b2,
                            in_b0, in_b1, in_b2, mom_base, data, ev_ypows4, in_ypows4, coded_bytes);
}

template <typename IsaT>
static inline void dispatch_stream_v3_patch_cache_batch(IsaT isa,
                                                        uint8_t* crt_base, uint8_t* mom_base,
                                                        const uint8_t* const* srcs,
                                                        const uint16_t* slot0s,
                                                        const uint16_t* slot1s,
                                                        const uint16_t* slot2s,
                                                        const uint16_t* ypows4_flat,
                                                        uint32_t cnt, size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_v3_patch_cache_batch, isa, crt_base, mom_base, srcs,
                            slot0s, slot1s, slot2s, ypows4_flat, cnt, coded_bytes);
}

template <typename IsaT>
static inline void dispatch_stream_dot_gf8_1dst(IsaT isa,
                                                uint8_t* dst, const uint8_t* const* srcs,
                                                const uint8_t* coeffs, uint32_t cnt,
                                                size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_dot_gf8_1dst, isa, dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_xor_1dst(IsaT isa,
                                            uint8_t* dst, const uint8_t* const* srcs,
                                            uint32_t cnt, size_t coded_bytes,
                                            bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_xor_1dst, isa, dst, srcs, cnt, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_xor3_buf(IsaT isa,
                                            uint8_t* dst, const uint8_t* src_a,
                                            const uint8_t* src_b, size_t coded_bytes) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_xor3_buf, isa, dst, src_a, src_b, coded_bytes);
}

template <typename IsaT>
static inline void dispatch_stream_scale_gf8_1src(IsaT isa,
                                                  uint8_t* dst, const uint8_t* src,
                                                  uint8_t c8, size_t coded_bytes,
                                                  bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_scale_gf8_1src, isa, dst, src, c8, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_mul_add_gf8_1src(IsaT isa,
                                                    uint8_t* const* dsts, uint32_t cnt,
                                                    const uint8_t* src, const uint8_t* coeffs,
                                                    size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_mul_add_gf8_1src, isa, dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_scale_gf16_1src(IsaT isa,
                                                   uint8_t* dst, const uint8_t* src,
                                                   uint16_t c16, size_t coded_bytes,
                                                   bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_scale_gf16_1src, isa, dst, src, c16, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_mul_add_gf16_1src(IsaT isa,
                                                     uint8_t* const* dsts, uint32_t cnt,
                                                     const uint8_t* src, const uint16_t* coeffs,
                                                     size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_mul_add_gf16_1src, isa, dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_dot_gf32_1dst(IsaT isa,
                                                 uint8_t* dst, const uint8_t* const* srcs,
                                                 const uint32_t* coeffs, uint32_t cnt,
                                                 size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_dot_gf32_1dst, isa, dst, srcs, coeffs, cnt, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_mul_add_gf32_1src(IsaT isa,
                                                     uint8_t* const* dsts, uint32_t cnt,
                                                     const uint8_t* src, const uint32_t* coeffs,
                                                     size_t coded_bytes, bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_mul_add_gf32_1src, isa, dsts, cnt, src, coeffs, coded_bytes, accumulate);
}

template <typename IsaT>
static inline void dispatch_stream_uep_dot_gf32_1dst(IsaT isa,
                                                     uint8_t* dst, const uint8_t* const* srcs,
                                                     const uint32_t* coeffs, uint32_t cnt,
                                                     size_t plane_stride, size_t q_simd,
                                                     bool accumulate) noexcept {
    SERVAL_V2_DISPATCH_CALL(stream_uep_dot_gf32_1dst, isa, dst, srcs, coeffs, cnt, plane_stride, q_simd, accumulate);
}

template <typename IsaT>
[[nodiscard]] static inline bool dispatch_stream_is_zero_buf(IsaT isa_in,
                                                             const uint8_t* p,
                                                             size_t nbytes) noexcept {
    const StreamIsa isa = to_stream_isa(isa_in);
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
    return (isa == StreamIsa::WasmSimd128) ? stream_is_zero_buf_wasm_simd128(p, nbytes)
                                           : stream_is_zero_buf_scalar(p, nbytes);
#else
#if defined(SERVAL_HAS_AVX512_KERNELS)
    if (SERVAL_LIKELY(isa == StreamIsa::Avx512Gfni || isa == StreamIsa::Avx512)) {
        return stream_is_zero_buf_avx512(p, nbytes);
    }
#endif
#if defined(SERVAL_HAS_AVX2_KERNELS)
    if (isa == StreamIsa::Avx2Gfni || isa == StreamIsa::Avx2) {
        return stream_is_zero_buf_avx2(p, nbytes);
    }
#endif
#if defined(SERVAL_HAS_AVX128_KERNELS)
    if (isa == StreamIsa::Avx128) {
        return stream_is_zero_buf_avx128(p, nbytes);
    }
#endif
#if defined(SERVAL_HAS_SSSE3_KERNELS)
    if (isa == StreamIsa::Ssse3) {
        return stream_is_zero_buf_ssse3(p, nbytes);
    }
#endif
#if defined(SERVAL_HAS_NEON_KERNELS)
    if (isa == StreamIsa::Neon || isa == StreamIsa::NeonSha3) {
        return stream_is_zero_buf_neon(p, nbytes);
    }
#endif
    (void)isa;
    return stream_is_zero_buf_scalar(p, nbytes);
#endif
}

#undef SERVAL_V2_DISPATCH_CALL
#undef SERVAL_V2_RESOLVE_FN
#undef SERVAL_V2_SLOT_SCALAR
#undef SERVAL_V2_SLOT_NEON
#undef SERVAL_V2_SLOT_NEON_SHA3
#undef SERVAL_V2_SLOT_SSSE3
#undef SERVAL_V2_SLOT_AVX128
#undef SERVAL_V2_SLOT_AVX2
#undef SERVAL_V2_SLOT_AVX2_GFNI
#undef SERVAL_V2_SLOT_AVX512
#undef SERVAL_V2_SLOT_AVX512_GFNI

}  // namespace serval::v2::stream
