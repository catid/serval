#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Specialized 64-byte planar GF(2^32) (T32) and GF(2^64) (T64) dot-product
// SIMD leaves (AVX-512+GFNI & AVX2+GFNI) with bit-exact baseline fallback.

#include <cstddef>
#include <cstdint>

namespace serval::v2::stream {

#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
void tiny_dot_gf32_64b_avx512_gfni(uint8_t* dst,
                                   const uint8_t* const* srcs,
                                   const uint32_t* coeffs,
                                   uint32_t cnt,
                                   bool accumulate) noexcept;

void tiny_dot_gf64_64b_avx512_gfni(uint8_t* dst,
                                   const uint8_t* const* srcs,
                                   const uint64_t* coeffs,
                                   uint32_t cnt,
                                   bool accumulate) noexcept;
#endif

#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
void tiny_dot_gf32_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint32_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept;

void tiny_dot_gf64_64b_avx2_gfni(uint8_t* dst,
                                 const uint8_t* const* srcs,
                                 const uint64_t* coeffs,
                                 uint32_t cnt,
                                 bool accumulate) noexcept;
#endif

}  // namespace serval::v2::stream
