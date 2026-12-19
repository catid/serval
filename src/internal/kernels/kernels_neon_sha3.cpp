// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// ARMv8.0-A NEON + FEAT_SHA3 (`-march=armv8-a+sha3`, `veor3q_u8` 3-way XOR fusion)
// compute kernels for cheetah-rateless, dispatched at runtime ONLY when `HWCAP_SHA3`
// (Linux) or `hw.optional.armv8_2_sha3` (macOS) is verified.
//
// Microarchitecture & ISA-isolation guarantees:
//   - Guarded strictly by #if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_SHA3).
//   - Forbids unprobed extensions (`+aes`, `+crypto` PMULL64, `+dotprod`, `+fp16`, `+lse`, SVE/SME).
//     (Note: ACLE implicitly defines `__ARM_FEATURE_SHA2` when `+sha3` is enabled; `audit_isa.py`
//     verifies 0 `sha1*`/`sha256*`/`sha512*` instructions are emitted.)
//   - Exports strictly 1 global symbol: serval::detail::get_kernels_neon_sha3().
//   - Note: `KernelTable::name` stays `"NEON"` to match `IsaLevel::Neon` public C/C++ identity.

#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_SHA3)

#if (!defined(CHEETAH_RATELESS_NEON_TARGET_SPECIFIC) ||                                      \
     (CHEETAH_RATELESS_NEON_TARGET_SPECIFIC != 1)) &&                                        \
    ((!defined(__APPLE__) &&                                                                 \
      (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) ||                         \
       defined(__ARM_FEATURE_ATOMICS))) ||                                                    \
     (!(defined(__APPLE__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)) &&      \
      (defined(__ARM_FEATURE_DOTPROD) ||                                                       \
       defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_FML))) ||  \
     defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) ||                              \
     defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) ||   \
     defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "src/internal/kernels/kernels_neon_sha3.cpp: portable NEON_SHA3 TU must target strictly -march=armv8-a+sha3 (no +crypto/+aes/+lse/+dotprod/+fp16/SVE/SME)"
#endif

#define SERVAL_NEON_KERNEL_NAME "NEON"
#define SERVAL_NEON_GET_KERNELS_FN get_kernels_neon_sha3
#define SERVAL_NEON_INTERNAL_NS neon_sha3
#include "kernels/kernels_neon_impl.hpp"
#undef SERVAL_NEON_INTERNAL_NS
#undef SERVAL_NEON_GET_KERNELS_FN
#undef SERVAL_NEON_KERNEL_NAME

#endif  // (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_SHA3)
