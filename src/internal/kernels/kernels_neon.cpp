// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Baseline ARMv8.0-A NEON (AArch64 ASIMD: 32 x 128-bit Q registers, vqtbl1q_u8 / vqtbl4q_u8,
// mandatory ARMv8.0-A PMULL.P8 + deferred 0x11D reduction, 0 EOR3) compute kernels.
//
// Microarchitecture & ISA-isolation guarantees:
//   - Guarded strictly by #if defined(__aarch64__) || defined(_M_ARM64).
//   - Rejects optional unprobed ARM extensions (+crypto/+sha3/+dotprod/+fp16/SVE/SME) unless
//     CHEETAH_RATELESS_NEON_TARGET_SPECIFIC=1 (or Apple Silicon macOS target).
//   - Exports strictly 1 global symbol: serval::detail::get_kernels_neon().
//   - Zero COMDAT, zero weak FUNC, zero .init_array, zero external scalar fallback slots.

#if defined(__aarch64__) || defined(_M_ARM64)

#if (!defined(CHEETAH_RATELESS_NEON_TARGET_SPECIFIC) ||                                      \
     (CHEETAH_RATELESS_NEON_TARGET_SPECIFIC != 1)) &&                                        \
    ((!defined(__APPLE__) &&                                                                 \
      (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) ||                         \
       defined(__ARM_FEATURE_SHA2))) ||                                                       \
     (!(defined(__APPLE__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)) &&      \
      (defined(__ARM_FEATURE_SHA3) || defined(__ARM_FEATURE_SHA512) ||                        \
       defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) ||     \
       defined(__ARM_FEATURE_FP16_FML))) ||                                                   \
     defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) ||                              \
     defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) ||   \
     defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "src/internal/kernels/kernels_neon.cpp: portable ARM64 builds must target baseline ARMv8.0-A ASIMD (no +crypto/+sha3/+dotprod/+fp16/SVE/SME); define CHEETAH_RATELESS_NEON_TARGET_SPECIFIC=1 for target-specific builds"
#endif

#define SERVAL_NEON_KERNEL_NAME "NEON"
#define SERVAL_NEON_GET_KERNELS_FN get_kernels_neon
#define SERVAL_NEON_INTERNAL_NS neon_v80
#include "kernels/kernels_neon_impl.hpp"
#undef SERVAL_NEON_INTERNAL_NS
#undef SERVAL_NEON_GET_KERNELS_FN
#undef SERVAL_NEON_KERNEL_NAME

#endif  // defined(__aarch64__) || defined(_M_ARM64)
