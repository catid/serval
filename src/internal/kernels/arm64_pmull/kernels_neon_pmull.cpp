// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Isolated Runtime-Dispatched ARMv8 Crypto FEAT_PMULL (`vmull_p64` 64x64 polynomial multiply)
// compute kernels for serval (`SV-P0-ISA-03`: strictly separated from baseline ARMv8.0-A `kernels_neon.cpp`).
// Dispatched at runtime ONLY when `arm64_has_pmull()` verifies `HWCAP_PMULL` / `FEAT_PMULL`.

#if defined(__aarch64__) || defined(_M_ARM64)

#define SERVAL_NEON_NO_SHA3 1
#if defined(SERVAL_HAS_NEON_PMULL_KERNELS) || defined(SERVAL_SWIFTPM_BUILD)
#if defined(SERVAL_SVE2)
# include "../../../serval_sve2.hpp"
#endif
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

namespace serval {
namespace {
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
}  // namespace

namespace detail {

const KernelTable& get_kernels_neon_pmull() noexcept {
    return neon_pmull::kNeonPmullKernelTable;
}

}  // namespace detail
}  // namespace serval

#endif  // defined(SERVAL_HAS_NEON_PMULL_KERNELS) || defined(SERVAL_SWIFTPM_BUILD)
#endif  // defined(__aarch64__) || defined(_M_ARM64)
