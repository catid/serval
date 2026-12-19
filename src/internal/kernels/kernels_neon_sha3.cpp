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

namespace serval {
namespace {
inline namespace neon_sha3 {

constexpr KernelTable kNeonKernelTable = {
    IsaLevel::Neon,
    "NEON",
    &neon_xor_buf,
    &neon_apply_affine_gf8,
    &neon_scale_gf8,
    &neon_mul_add_gf8,
    &neon_scale_gf16,
    &neon_mul_add_gf16,
    &neon_scale_gf32,
    &neon_mul_add_gf32,
    &neon_bfly_r2_fwd_gf8,
    &neon_bfly_r2_inv_gf8,
    &neon_bfly_r2_fwd_gf16,
    &neon_bfly_r2_inv_gf16,
    &neon_bfly_r2_fwd_gf32,
    &neon_bfly_r2_inv_gf32,
    &neon_matmul_gf8,
    &neon_matmul_gf16,
    &neon_matmul_gf32,
    &neon_fft_gf8,
    &neon_ifft_gf8,
    &neon_fft_gf16,
    &neon_ifft_gf16,
    &neon_fft_gf32,
    &neon_ifft_gf32,
    &neon_ifft_pruned_gf8,
    &neon_ifft_pruned_gf16,
    &neon_ifft_pruned_gf32,
    &neon_fft_subcoset_gf8,
    &neon_fft_subcoset_gf16,
    &neon_fft_subcoset_gf32,
    &neon_fft_targets_gf8,
    &neon_fft_targets_gf16,
    &neon_fft_targets_gf32,
    &neon_ifft_online_step_gf8,
    &neon_ifft_online_step_gf16,
    &neon_ifft_online_step_gf32,
    &neon_deriv_novel_plane,
    &neon_batch_inv_gf16,
    &neon_batch_inv_gf32,
    &neon_lch_fft_1d_gf16,
    &neon_lch_ifft_1d_gf16,
    &neon_eval_point_gf8,
    &neon_eval_point_gf16,
    &neon_eval_point_gf32,
    &neon_eval_subcoset_small_gf8,
    &neon_eval_subcoset_small_gf16,
    &neon_eval_subcoset_small_gf32,
    &neon_mul_vec_gf32,
    &neon_scale_rows_gf32,
    &neon_mul_add_rows_gf32,
    &neon_mac4_rows_gf32,
    &neon_mac4_dual_rows_gf32,
};

static_assert(detail::kernel_table_slots_complete(kNeonKernelTable),
              "kNeonKernelTable must explicitly initialize all 51 KernelTable slots");
static_assert(detail::kernel_table_ext_scalar_slot_count(kNeonKernelTable) == 0u,
              "kNeonSha3KernelTable must bind 0 direct scalar slots across all 51 entries");
static_assert(kNeonKernelTable.batch_inv_gf16 != &detail::scalar_batch_inv_gf16 &&
                  kNeonKernelTable.batch_inv_gf32 != &detail::scalar_batch_inv_gf32 &&
                  kNeonKernelTable.lch_fft_1d_gf16 != &detail::scalar_lch_fft_1d_gf16 &&
                  kNeonKernelTable.lch_ifft_1d_gf16 != &detail::scalar_lch_ifft_1d_gf16 &&
                  kNeonKernelTable.mul_vec_gf32 != &detail::scalar_mul_vec_gf32 &&
                  kNeonKernelTable.scale_rows_gf32 != &detail::scalar_scale_rows_gf32 &&
                  kNeonKernelTable.mul_add_rows_gf32 != &detail::scalar_mul_add_rows_gf32 &&
                  kNeonKernelTable.mac4_rows_gf32 != &detail::scalar_mac4_rows_gf32 &&
                  kNeonKernelTable.mac4_dual_rows_gf32 != &detail::scalar_mac4_dual_rows_gf32,
              "kNeonKernelTable must bind native ARM64 NEON SIMD across all 51 slots");

}  // namespace neon_sha3
}  // namespace

namespace detail {

const KernelTable& get_kernels_neon_sha3() noexcept {
    return neon_sha3::kNeonKernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_SHA3)
