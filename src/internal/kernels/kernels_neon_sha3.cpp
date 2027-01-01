// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// ARMv8.0-A NEON + FEAT_SHA3 (`-march=armv8-a+sha3`, `veor3q_u8` 3-way XOR fusion)
// compute kernels for serval, dispatched at runtime ONLY when `HWCAP_SHA3`
// (Linux) or `hw.optional.armv8_2_sha3` (macOS) is verified.
//
// Microarchitecture & ISA-isolation guarantees:
//   - Guarded strictly by #if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_SHA3).
//   - Forbids unprobed extensions (`+aes`, `+crypto` PMULL64, `+dotprod`, `+fp16`, `+lse`, SVE/SME).
//     (Note: ACLE implicitly defines `__ARM_FEATURE_SHA2` when `+sha3` is enabled; `audit_isa.py`
//     verifies 0 `sha1*`/`sha256*`/`sha512*` instructions are emitted.)
//   - Exports strictly 1 global symbol: serval::detail::get_kernels_neon_sha3().
//   - Note: `KernelTable::name` stays `"NEON"` to match `IsaLevel::Neon` public C/C++ identity.

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ARM_FEATURE_SHA3) || defined(SERVAL_SWIFTPM_BUILD))

#if ((!defined(__APPLE__) && !defined(SERVAL_SWIFTPM_BUILD) &&                                                                 \
      (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES) ||                         \
       defined(__ARM_FEATURE_ATOMICS))) ||                                                    \
     (!defined(__APPLE__) && !defined(SERVAL_SWIFTPM_BUILD) &&      \
      (defined(__ARM_FEATURE_DOTPROD) ||                                                       \
       defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_FP16_FML))) ||  \
     defined(__ARM_FEATURE_SM3) || defined(__ARM_FEATURE_SM4) ||                              \
     defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) ||   \
     defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_SVE2) || defined(__ARM_FEATURE_SME))
# error "src/internal/kernels/kernels_neon_sha3.cpp: portable NEON_SHA3 TU must target strictly -march=armv8-a+sha3 (no +crypto/+aes/+lse/+dotprod/+fp16/SVE/SME)"
#endif

#if defined(SERVAL_SVE2)
#include "../../serval_sve2.hpp"
#endif
#include "internal/kernels/kernels.hpp"
#include "internal/serval_compiler.hpp"
#include "internal/core/tower.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_MSC_VER) && !defined(__clang__)
# include <arm64_neon.h>
#else
# include <arm_neon.h>
#endif

#if defined(SERVAL_SWIFTPM_BUILD) && defined(__clang__) && !defined(__ARM_FEATURE_SHA3)
# pragma clang attribute push(__attribute__((target("sha3"))), apply_to=function)
# define SERVAL_SWIFTPM_POP_SHA3 1
# define __ARM_FEATURE_SHA3 1
#endif

#define SERVAL_NEON_KERNEL_NAME "NEON"
#define SERVAL_NEON_GET_KERNELS_FN get_kernels_neon_sha3
#define SERVAL_NEON_INTERNAL_NS neon_sha3
#define SERVAL_NEON_GF8_SLAB 2048u
#define SERVAL_NEON_GF16_SLAB 1024u
#include "internal/kernels/kernels_neon_impl.hpp"
#undef SERVAL_NEON_GF16_SLAB
#undef SERVAL_NEON_GF8_SLAB
#undef SERVAL_NEON_INTERNAL_NS
#undef SERVAL_NEON_GET_KERNELS_FN
#undef SERVAL_NEON_KERNEL_NAME

#if defined(SERVAL_SWIFTPM_POP_SHA3)
# undef __ARM_FEATURE_SHA3
# undef SERVAL_SWIFTPM_POP_SHA3
# pragma clang attribute pop
#endif

namespace serval {
namespace {
inline namespace neon_sha3 {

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

}  // namespace neon_sha3
}  // namespace

namespace detail {

const KernelTable& get_kernels_neon_sha3() noexcept {
    return neon_sha3::kNeonKernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_SHA3)
