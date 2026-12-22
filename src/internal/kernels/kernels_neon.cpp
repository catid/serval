// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline ARMv8.0-A NEON (AArch64 ASIMD: 32 x 128-bit Q registers, vqtbl1q_u8,
// mandatory ARMv8.0-A PMULL.P8 + deferred 0x11D reduction, 0 EOR3) compute kernels.
//
// Microarchitecture & ISA-isolation guarantees:
//   - Guarded strictly by #if defined(__aarch64__) || defined(_M_ARM64).
//   - Unconditionally enforces baseline ARMv8.0-A ASIMD (0 +crypto/+sha3/+dotprod/+fp16/SVE/SME).
//   - Exports strictly 1 global symbol: serval::detail::get_kernels_neon().
//   - Zero COMDAT, zero weak FUNC, zero .init_array, zero external scalar fallback slots.

#if defined(__aarch64__) || defined(_M_ARM64)

#define SERVAL_NEON_NO_SHA3 1
#if !defined(SERVAL_SWIFTPM_BUILD) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) || \
    defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_SHA3) || \
    defined(__ARM_FEATURE_SHA512) || defined(__ARM_FEATURE_DOTPROD) || (!defined(__APPLE__) && defined(__ARM_FEATURE_ATOMICS)) || \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_FML) || \
    defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) || \
    defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || \
    defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "src/internal/kernels/kernels_neon.cpp: portable ARM64 builds must target baseline ARMv8.0-A ASIMD (no +crypto/+sha3/+dotprod/+fp16/SVE/SME)"
#endif

// Tier 1: Baseline ARMv8.0-A NEON (Pi 3 Cortex-A53 / Pi 4 Cortex-A72: 32 KiB L1d slabs, 0 Crypto/SHA3)
#define SERVAL_NEON_KERNEL_NAME "NEON"
#define SERVAL_NEON_GET_KERNELS_FN get_kernels_neon
#define SERVAL_NEON_INTERNAL_NS neon_v80
#define SERVAL_NEON_GF8_SLAB 1024u
#define SERVAL_NEON_GF16_SLAB 512u
#include "internal/kernels/kernels_neon_impl.hpp"
#undef SERVAL_NEON_GF16_SLAB
#undef SERVAL_NEON_GF8_SLAB
#undef SERVAL_NEON_INTERNAL_NS
#undef SERVAL_NEON_GET_KERNELS_FN
#undef SERVAL_NEON_KERNEL_NAME

// Tier 2: Runtime-gated ARMv8 Crypto FEAT_PMULL (Pi 5 Cortex-A76 / Android Crypto: 64 KiB L1d slabs + vmull_p64, 0 SHA3)
#if defined(SERVAL_HAS_NEON_PMULL_KERNELS) || defined(SERVAL_SWIFTPM_BUILD)
# if defined(__clang__)
#  pragma clang attribute push(__attribute__((target("aes,pmull"))), apply_to=function)
# elif defined(__GNUC__)
#  pragma GCC push_options
#  pragma GCC target("+crypto")
# endif
# define SERVAL_NEON_KERNEL_NAME "NEON"
# define SERVAL_NEON_GET_KERNELS_FN get_kernels_neon_pmull
# define SERVAL_NEON_INTERNAL_NS neon_pmull
# define SERVAL_NEON_PMULL64_TIER 1
# define SERVAL_NEON_GF8_SLAB 2048u
# define SERVAL_NEON_GF16_SLAB 1024u
# include "internal/kernels/kernels_neon_impl.hpp"
# undef SERVAL_NEON_GF16_SLAB
# undef SERVAL_NEON_GF8_SLAB
# undef SERVAL_NEON_PMULL64_TIER
# undef SERVAL_NEON_INTERNAL_NS
# undef SERVAL_NEON_GET_KERNELS_FN
# undef SERVAL_NEON_KERNEL_NAME
# if defined(__clang__)
#  pragma clang attribute pop
# elif defined(__GNUC__)
#  pragma GCC pop_options
# endif
#endif

namespace serval {
namespace {
inline namespace neon_v80 {

constexpr KernelTable kNeonKernelTable = {
    IsaLevel::Neon,
    "NEON",
    &neon_xor_buf,
    &neon_scale_gf8,
    &neon_mul_add_gf8,
    &neon_scale_gf16,
    &neon_mul_add_gf16,
    &neon_scale_gf32,
    &neon_mul_add_gf32,
    &neon_matmul_gf8,
    &neon_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kNeonKernelTable),
              "kNeonKernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kNeonKernelTable) == 0u,
              "kNeonKernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace neon_v80

#if defined(SERVAL_HAS_NEON_PMULL_KERNELS) || defined(SERVAL_SWIFTPM_BUILD)
inline namespace neon_pmull {

constexpr KernelTable kNeonPmullKernelTable = {
    IsaLevel::Neon,
    "NEON",
    &neon_pmull::neon_xor_buf,
    &neon_pmull::neon_scale_gf8,
    &neon_pmull::neon_mul_add_gf8,
    &neon_pmull::neon_scale_gf16,
    &neon_pmull::neon_mul_add_gf16,
    &neon_pmull::neon_scale_gf32,
    &neon_pmull::neon_mul_add_gf32,
    &neon_pmull::neon_matmul_gf8,
    &neon_pmull::neon_matmul_gf16,
};

static_assert(detail::kernel_table_slots_complete(kNeonPmullKernelTable),
              "kNeonPmullKernelTable must explicitly initialize all 9 KernelTable slots");
static_assert(detail::kernel_table_any_scalar_slot_count(kNeonPmullKernelTable) == 0u,
              "kNeonPmullKernelTable must bind 0 direct scalar slots across all 9 entries");

}  // namespace neon_pmull
#endif
}  // namespace

namespace detail {

const KernelTable& get_kernels_neon() noexcept {
    return neon_v80::kNeonKernelTable;
}

#if defined(SERVAL_HAS_NEON_PMULL_KERNELS) || defined(SERVAL_SWIFTPM_BUILD)
const KernelTable& get_kernels_neon_pmull() noexcept {
    return neon_pmull::kNeonPmullKernelTable;
}
#endif

}  // namespace detail
}  // namespace serval

#endif  // defined(__aarch64__) || defined(_M_ARM64)
