// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA kernel dispatcher (NO SSSE3/AVX/AVX2/GFNI/AVX-512 instructions).

#if !defined(SERVAL_SWIFTPM_BUILD) && \
    (defined(__SSSE3__) || defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || \
     defined(__GFNI__) || defined(__AVX512F__))
# error "src/internal/kernels/kernels_dispatch.cpp must be compiled at strict baseline ISA"
#endif

#include "internal/kernels/kernels.hpp"

#include <atomic>
#include <cstdint>

namespace serval {

namespace detail {
extern std::atomic<uintptr_t> g_active_kernel_table;
}  // namespace detail

namespace {

static_assert(alignof(KernelTable) >= 2u,
              "KernelTable pointer low bit must be 0 for tagged-sentinel caching");
static_assert(std::atomic<uintptr_t>::is_always_lock_free,
              "KernelTable pointer cache requires lock-free std::atomic<uintptr_t>");

[[nodiscard]] const KernelTable& resolve_and_cache_kernels(uintptr_t sentinel) noexcept {
    const KernelTable& kt = get_kernels_for_isa(detail::active_isa_level());
    uintptr_t expected = sentinel;
    (void)detail::g_active_kernel_table.compare_exchange_strong(
        expected,
        reinterpret_cast<uintptr_t>(&kt),
        std::memory_order_release,
        std::memory_order_relaxed);
    return kt;
}

}  // namespace

const KernelTable& get_kernels_for_isa(IsaLevel isa) noexcept {
    switch (isa) {
#if defined(SERVAL_HAS_WASM_SIMD128_KERNELS)
        case IsaLevel::WasmSimd128:
            return detail::get_kernels_wasm_simd128();
#endif
        case IsaLevel::Avx512Gfni:
#if defined(SERVAL_HAS_X86_SIMD) && defined(SERVAL_HAS_AVX512_GFNI_KERNELS)
            if (isa_supported(IsaLevel::Avx512Gfni)) {
                return detail::get_kernels_avx512_gfni();
            }
#endif
            [[fallthrough]];
        case IsaLevel::Avx512:
#if defined(SERVAL_HAS_X86_SIMD) && defined(SERVAL_HAS_AVX512_KERNELS)
            if (isa_supported(IsaLevel::Avx512)) {
                return detail::get_kernels_avx512();
            }
#endif
            [[fallthrough]];
        case IsaLevel::Avx2Gfni:
#if defined(SERVAL_HAS_X86_SIMD) && defined(SERVAL_HAS_AVX2_GFNI_KERNELS)
            if (isa_supported(IsaLevel::Avx2Gfni)) {
                return detail::get_kernels_avx2_gfni();
            }
#endif
            [[fallthrough]];
        case IsaLevel::Avx2:
#if defined(SERVAL_HAS_X86_SIMD) && defined(SERVAL_HAS_AVX2_KERNELS)
            if (isa_supported(IsaLevel::Avx2)) {
                return detail::get_kernels_avx2();
            }
#endif
            [[fallthrough]];
        case IsaLevel::Avx128:
#if defined(SERVAL_HAS_X86_SIMD) && defined(SERVAL_HAS_AVX128_KERNELS)
            if (isa_supported(IsaLevel::Avx128)) {
                return detail::get_kernels_avx128();
            }
#endif
            [[fallthrough]];
        case IsaLevel::Ssse3:
#if defined(SERVAL_HAS_X86_SIMD) && defined(SERVAL_HAS_SSSE3_KERNELS)
            if (isa_supported(IsaLevel::Ssse3)) {
                return detail::get_kernels_ssse3();
            }
#endif
            [[fallthrough]];
        case IsaLevel::Scalar:
            return detail::get_kernels_scalar();
        case IsaLevel::Neon:
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_SHA3_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
            if (detail::arm64_has_sha3()) {
                return detail::get_kernels_neon_sha3();
            }
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_PMULL_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
            if (detail::arm64_has_pmull()) {
                return detail::get_kernels_neon_pmull();
            }
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(SERVAL_HAS_NEON_KERNELS) || defined(SERVAL_SWIFTPM_BUILD))
            if (isa_supported(IsaLevel::Neon)) {
                return detail::get_kernels_neon();
            }
#endif
            return detail::get_kernels_scalar();
        default:
            return detail::get_kernels_scalar();
    }
}

const KernelTable& get_kernels() noexcept {
    const uintptr_t raw = detail::g_active_kernel_table.load(std::memory_order_acquire);
    if ((raw & uintptr_t{1u}) == 0u) [[likely]] {
        return *reinterpret_cast<const KernelTable*>(raw);
    }
    return resolve_and_cache_kernels(raw);
}

}  // namespace serval
