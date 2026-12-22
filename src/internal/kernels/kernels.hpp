#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure-POD 9-Slot SIMD & Scalar Compute Kernel ABI for Serval.
// ZERO STL containers/templates in ABI -> zero COMDAT pollution across ISA TUs.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "internal/serval_cpuid.hpp"
#include "internal/serval_types.hpp"

namespace serval {

struct PlaneSlab {
    uint8_t* p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t row_stride = 0u;
};

struct ConstPlaneSlab {
    const uint8_t* p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t row_stride = 0u;
};

struct PlaneRows {
    uint8_t* const* rows[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t plane_stride = 0u;
};

struct ConstPlaneRows {
    const uint8_t* const* rows[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t plane_stride = 0u;
};

[[nodiscard]] constexpr PlaneRows make_plane_rows_strided(uint8_t* const* base_rows,
                                                          size_t plane_stride) noexcept {
    return PlaneRows{{base_rows, nullptr, nullptr, nullptr}, plane_stride};
}

[[nodiscard]] constexpr ConstPlaneRows make_const_plane_rows_strided(
    const uint8_t* const* base_rows, size_t plane_stride) noexcept {
    return ConstPlaneRows{{base_rows, nullptr, nullptr, nullptr}, plane_stride};
}

[[nodiscard]] constexpr PlaneRows make_plane_rows2(uint8_t* const* p0,
                                                   uint8_t* const* p1) noexcept {
    return PlaneRows{{p0, p1, nullptr, nullptr}, 0u};
}

[[nodiscard]] constexpr ConstPlaneRows make_const_plane_rows2(const uint8_t* const* p0,
                                                              const uint8_t* const* p1) noexcept {
    return ConstPlaneRows{{p0, p1, nullptr, nullptr}, 0u};
}

[[nodiscard]] constexpr PlaneRows make_plane_rows4(uint8_t* const* p0,
                                                   uint8_t* const* p1,
                                                   uint8_t* const* p2,
                                                   uint8_t* const* p3) noexcept {
    return PlaneRows{{p0, p1, p2, p3}, 0u};
}

[[nodiscard]] constexpr ConstPlaneRows make_const_plane_rows4(const uint8_t* const* p0,
                                                              const uint8_t* const* p1,
                                                              const uint8_t* const* p2,
                                                              const uint8_t* const* p3) noexcept {
    return ConstPlaneRows{{p0, p1, p2, p3}, 0u};
}

[[nodiscard]] inline uint8_t* plane_row_ptr(const PlaneRows& pr,
                                            uint32_t plane,
                                            uint32_t row) noexcept {
    if (plane == 0u) {
        return pr.rows[0][row];
    }
    if (pr.rows[1] != nullptr) {
        return pr.rows[plane][row];
    }
    return pr.rows[0][row] + static_cast<size_t>(plane) * pr.plane_stride;
}

[[nodiscard]] inline const uint8_t* plane_row_ptr(const ConstPlaneRows& pr,
                                                  uint32_t plane,
                                                  uint32_t row) noexcept {
    if (plane == 0u) {
        return pr.rows[0][row];
    }
    if (pr.rows[1] != nullptr) {
        return pr.rows[plane][row];
    }
    return pr.rows[0][row] + static_cast<size_t>(plane) * pr.plane_stride;
}

struct KernelTable {
    IsaLevel isa;
    const char* name;

    void (*xor_buf)(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept;
    void (*scale_gf8)(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept;
    void (*mul_add_gf8)(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept;

    void (*scale_gf16)(uint8_t* d0,
                       uint8_t* d1,
                       const uint8_t* s0,
                       const uint8_t* s1,
                       uint16_t c,
                       size_t nbytes) noexcept;
    void (*mul_add_gf16)(uint8_t* d0,
                         uint8_t* d1,
                         const uint8_t* s0,
                         const uint8_t* s1,
                         uint16_t c,
                         size_t nbytes) noexcept;

    void (*scale_gf32)(uint8_t* const d[4],
                       const uint8_t* const s[4],
                       uint32_t c,
                       size_t nbytes) noexcept;
    void (*mul_add_gf32)(uint8_t* const d[4],
                         const uint8_t* const s[4],
                         uint32_t c,
                         size_t nbytes) noexcept;

    void (*matmul_gf8)(uint8_t* const* dsts,
                       uint32_t num_dst,
                       const uint8_t* const* srcs,
                       uint32_t num_src,
                       const uint8_t* mat_row_major,
                       size_t byte_begin,
                       size_t byte_end,
                       bool accumulate) noexcept;

    void (*matmul_gf16)(PlaneRows dsts,
                        uint32_t num_dst,
                        ConstPlaneRows srcs,
                        uint32_t num_src,
                        const uint16_t* mat_row_major,
                        size_t byte_begin,
                        size_t byte_end,
                        bool accumulate) noexcept;
};

inline constexpr size_t kKernelTableSlotCount = 9u;

#define SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(X)     X(xor_buf)                                   X(scale_gf8)                                 X(mul_add_gf8)                               X(scale_gf16)                                X(mul_add_gf16)                              X(scale_gf32)                                X(mul_add_gf32)                              X(matmul_gf8)                                X(matmul_gf16)

namespace detail {

#define SERVAL_DETAIL_DECL_SCALAR_FN(slot)     std::remove_pointer_t<decltype(KernelTable::slot)> scalar_##slot;
SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_DECL_SCALAR_FN)
#undef SERVAL_DETAIL_DECL_SCALAR_FN

#define SERVAL_DETAIL_KT_BIND(slot) , bind_##slot
#define SERVAL_DETAIL_KT_ADDR_EQ(slot) && (&bind_##slot == &kt.slot)
#define SERVAL_DETAIL_KT_COUNT(slot) + size_t{1u}
#define SERVAL_DETAIL_KT_SLOT_NONNULL(slot)     && ((kt.slot == &detail::scalar_##slot) || (kt.slot != nullptr))

consteval bool verify_kernel_table_manifest() noexcept {
    constexpr KernelTable kt{};
    const auto& [bind_isa, bind_name SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_KT_BIND)] = kt;
    const bool metadata_ok = (&bind_isa == &kt.isa) && (&bind_name == &kt.name);
    const bool order_ok = true SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_KT_ADDR_EQ);
    const size_t slot_count = size_t{0u} SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_KT_COUNT);
    return metadata_ok && order_ok && (slot_count == kKernelTableSlotCount);
}

template <typename FnPtr>
consteval bool slot_matches_any_scalar_ce(FnPtr fn,
                                          FnPtr own_scalar,
                                          bool& cross_slot) noexcept {
    if (fn == own_scalar) {
        return true;
    }
#define SERVAL_DETAIL_MATCH_ANY_SCALAR_CE(cand)                                  if constexpr (std::is_same_v<FnPtr, decltype(&detail::scalar_##cand)>) {         if (fn != own_scalar && fn == &detail::scalar_##cand) {                          cross_slot = true;                                                           return true;                                                             }                                                                        }
    SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_MATCH_ANY_SCALAR_CE)
#undef SERVAL_DETAIL_MATCH_ANY_SCALAR_CE
    return false;
}

consteval size_t kernel_table_any_scalar_slot_count(const KernelTable& kt) noexcept {
    bool cross_slot = false;
    size_t count = 0u;
#define SERVAL_DETAIL_ACCUM_ANY_SCALAR_SLOT(slot)                                      if (slot_matches_any_scalar_ce(kt.slot, &detail::scalar_##slot, cross_slot)) {         ++count;                                                                       }
    SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_ACCUM_ANY_SCALAR_SLOT)
#undef SERVAL_DETAIL_ACCUM_ANY_SCALAR_SLOT
    return cross_slot ? (kKernelTableSlotCount + 1u) : count;
}

consteval bool kernel_table_slots_complete(const KernelTable& kt) noexcept {
    return (kt.name != nullptr) SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_KT_SLOT_NONNULL)
        && (kernel_table_any_scalar_slot_count(kt) <= kKernelTableSlotCount);
}

#undef SERVAL_DETAIL_KT_BIND
#undef SERVAL_DETAIL_KT_ADDR_EQ
#undef SERVAL_DETAIL_KT_COUNT
#undef SERVAL_DETAIL_KT_SLOT_NONNULL

static_assert(std::is_standard_layout_v<KernelTable>,
              "KernelTable must remain a standard-layout POD struct");
static_assert(std::is_trivially_copyable_v<KernelTable>,
              "KernelTable must remain trivially copyable");
static_assert(verify_kernel_table_manifest(),
              "KernelTable fields must match SERVAL_KERNEL_TABLE_FOR_EACH_SLOT (9 slots)");

[[nodiscard]] bool arm64_has_pmull() noexcept;
[[nodiscard]] bool arm64_has_aes() noexcept;
[[nodiscard]] bool arm64_has_dotprod() noexcept;
[[nodiscard]] bool arm64_has_i8mm() noexcept;
[[nodiscard]] bool arm64_has_sha3() noexcept;

[[nodiscard]] const KernelTable& get_kernels_scalar() noexcept;
[[nodiscard]] const KernelTable& get_kernels_wasm_simd128() noexcept;
[[nodiscard]] const KernelTable& get_kernels_neon() noexcept;
[[nodiscard]] const KernelTable& get_kernels_neon_pmull() noexcept;
[[nodiscard]] const KernelTable& get_kernels_neon_sha3() noexcept;
[[nodiscard]] const KernelTable& get_kernels_ssse3() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx128() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx2() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx2_gfni() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx512() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx512_gfni() noexcept;

}  // namespace detail

[[nodiscard]] const KernelTable& get_kernels() noexcept;
[[nodiscard]] const KernelTable& get_kernels_for_isa(IsaLevel isa) noexcept;

namespace kernels {
using serval::ConstPlaneRows;
using serval::KernelTable;
using serval::PlaneRows;
using serval::get_kernels;
using serval::get_kernels_for_isa;
using serval::kKernelTableSlotCount;
using serval::make_const_plane_rows2;
using serval::make_const_plane_rows4;
using serval::make_const_plane_rows_strided;
using serval::make_plane_rows2;
using serval::make_plane_rows4;
using serval::make_plane_rows_strided;
using serval::plane_row_ptr;
}  // namespace kernels

}  // namespace serval
