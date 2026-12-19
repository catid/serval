#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure-POD SIMD & Scalar Compute Kernel ABI for cheetah-rateless.
// ZERO STL containers/templates in ABI -> zero COMDAT pollution across ISA TUs.
//
// Zero-Shuffle Quarter-Plane Layout:
//   All bulk transforms operate on contiguous byte planes (byte-aligned safe across
//   all backends; 32/64-byte aligned slab bases recommended for peak throughput,
//   byte range [byte_begin, byte_end)):
//     - Tier 1 (GF(2^8))  : 1 byte plane  p[0]
//     - Tier 2 (PhiLCH16) : 2 byte planes (p[0], p[1]) representing p[0] + u*p[1]
//     - Tier 3 (PhiLCH32) : 4 byte planes (p[0..3])    representing (p[0]+u*p[1]) + v*(p[2]+u*p[3])
//   Row `r` in plane `q` is at `p[q] + r * row_stride`, supporting BOTH:
//     - Plane-major slabs: p[q] = base + q * N * L, row_stride = L
//     - Row-major quarter-plane slabs: p[q] = base + q * L, row_stride = 4 * L
//
// Evaluation Point / Coset Shift Convention:
//   For a transform of size N = 2^log_n with field shift `shift` in GF(2^b),
//   row i in [0, N) corresponds to evaluation point:
//     x_i = shift ^ omega_i
//   where omega_i = XOR_{j : (i >> j) & 1} v_j over the canonical 24-dim
//   Artin-Schreier Cantor subspace W_24 = span(cb8, u*cb8, v*cb8).
//   Every stage satisfies rho_j = kappa_j = s'_j(x) = 1.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cheetah_rateless/dispatch.hpp"
#include "cheetah_rateless/types.hpp"

namespace serval {

// ============================================================================
// Pure-POD Multi-Plane Slab & Row-Pointer Descriptors
// ============================================================================

// Preconditions for all PlaneSlab / PlaneRows descriptors:
//   - Row/plane byte extents (`row_idx * row_stride + byte_end`, `plane * plane_stride + byte_end`)
//     must be representable in `size_t` without overflow and lie within allocated buffers.
struct PlaneSlab {
    uint8_t* p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t row_stride = 0u;
};

struct ConstPlaneSlab {
    const uint8_t* p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t row_stride = 0u;
};

// Row-pointer array for scatter/gather operations (Cauchy matmul, sparse FFT outputs).
// Two zero-copy modes for multi-plane tiers (Q in {2, 4}):
//   - Split plane arrays: rows[q] != nullptr for q in [0, Q); row r plane q is rows[q][r].
//   - Single packet array: rows[0] != nullptr and rows[1] == nullptr;
//     row r plane q is rows[0][r] + q * plane_stride.
struct PlaneRows {
    uint8_t* const* rows[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t plane_stride = 0u;
};

struct ConstPlaneRows {
    const uint8_t* const* rows[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t plane_stride = 0u;
};

[[nodiscard]] constexpr PlaneSlab make_slab1(uint8_t* p0, size_t row_stride) noexcept {
    return PlaneSlab{{p0, nullptr, nullptr, nullptr}, row_stride};
}

[[nodiscard]] constexpr PlaneSlab make_slab2(uint8_t* p0, uint8_t* p1, size_t row_stride) noexcept {
    return PlaneSlab{{p0, p1, nullptr, nullptr}, row_stride};
}

[[nodiscard]] constexpr PlaneSlab make_slab4(uint8_t* p0,
                                             uint8_t* p1,
                                             uint8_t* p2,
                                             uint8_t* p3,
                                             size_t row_stride) noexcept {
    return PlaneSlab{{p0, p1, p2, p3}, row_stride};
}

[[nodiscard]] constexpr ConstPlaneSlab make_const_slab1(const uint8_t* p0,
                                                        size_t row_stride) noexcept {
    return ConstPlaneSlab{{p0, nullptr, nullptr, nullptr}, row_stride};
}

[[nodiscard]] constexpr ConstPlaneSlab make_const_slab2(const uint8_t* p0,
                                                        const uint8_t* p1,
                                                        size_t row_stride) noexcept {
    return ConstPlaneSlab{{p0, p1, nullptr, nullptr}, row_stride};
}

[[nodiscard]] constexpr ConstPlaneSlab make_const_slab4(const uint8_t* p0,
                                                        const uint8_t* p1,
                                                        const uint8_t* p2,
                                                        const uint8_t* p3,
                                                        size_t row_stride) noexcept {
    return ConstPlaneSlab{{p0, p1, p2, p3}, row_stride};
}

[[nodiscard]] constexpr ConstPlaneSlab as_const_slab(const PlaneSlab& s) noexcept {
    return ConstPlaneSlab{{s.p[0], s.p[1], s.p[2], s.p[3]}, s.row_stride};
}

[[nodiscard]] inline PlaneSlab slab_row_offset(const PlaneSlab& s, size_t row_idx) noexcept {
    const size_t delta = row_idx * s.row_stride;
    return PlaneSlab{
        {
            s.p[0] ? s.p[0] + delta : nullptr,
            s.p[1] ? s.p[1] + delta : nullptr,
            s.p[2] ? s.p[2] + delta : nullptr,
            s.p[3] ? s.p[3] + delta : nullptr,
        },
        s.row_stride,
    };
}

[[nodiscard]] inline ConstPlaneSlab slab_row_offset(const ConstPlaneSlab& s,
                                                    size_t row_idx) noexcept {
    const size_t delta = row_idx * s.row_stride;
    return ConstPlaneSlab{
        {
            s.p[0] ? s.p[0] + delta : nullptr,
            s.p[1] ? s.p[1] + delta : nullptr,
            s.p[2] ? s.p[2] + delta : nullptr,
            s.p[3] ? s.p[3] + delta : nullptr,
        },
        s.row_stride,
    };
}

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

// Sentinel disabling Cand 1d shortened-K evaluation (evaluate all 2^log_n rows).
inline constexpr uint32_t kEvalNoShortening = 0xFFFFFFFFu;
// Maximum subcoset dimension supported by zero-scratch eval_subcoset_small_gf* (m <= 16 rows).
inline constexpr uint32_t kEvalSmallSubcosetMaxLog = 4u;

// ============================================================================
// Exact scalar reference kernels (defined in kernels_scalar.cpp). Every ISA
// KernelTable MUST explicitly initialize all 51 slots (no silent defaults);
// tables that intentionally delegate a slot to scalar reference it explicitly
// as `&detail::scalar_*` so omissions fail at compile time.
// ============================================================================
namespace detail {

// out[i] = in[i]^{-1} in GF(2^16) (inv(0) = 0). `out == in` (exact alias) or disjoint.
void scalar_batch_inv_gf16(const uint16_t* in, uint16_t* out, size_t n) noexcept;
// out[i] = in[i]^{-1} in GF(2^32) (inv(0) = 0). `out == in` (exact alias) or disjoint.
void scalar_batch_inv_gf32(const uint32_t* in, uint32_t* out, size_t n) noexcept;
// In-place 1D LCH-FFT / IFFT over 2^log_n interleaved GF(2^16) elements (log_n <= 16).
void scalar_lch_fft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept;
void scalar_lch_ifft_1d_gf16(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept;

// Zero-scratch strided single-point & <= 16-row subcoset evaluators (Track W-1, Section 10).
void scalar_eval_point_gf8(uint8_t* dst,
                           const uint8_t* src,
                           size_t src_stride,
                           uint32_t log_n,
                           uint8_t eval_point,
                           uint32_t shortened_log_q,
                           size_t byte_begin,
                           size_t byte_end) noexcept;
void scalar_eval_point_gf16(uint8_t* d0,
                            uint8_t* d1,
                            ConstPlaneSlab src,
                            uint32_t log_n,
                            uint16_t eval_point,
                            uint32_t shortened_log_q,
                            size_t byte_begin,
                            size_t byte_end) noexcept;
void scalar_eval_point_gf32(uint8_t* const dst[4],
                            ConstPlaneSlab src,
                            uint32_t log_n,
                            uint32_t eval_point,
                            uint32_t shortened_log_q,
                            size_t byte_begin,
                            size_t byte_end) noexcept;

void scalar_eval_subcoset_small_gf8(uint8_t* dst,
                                    size_t dst_stride,
                                    const uint8_t* src,
                                    size_t src_stride,
                                    uint32_t log_n,
                                    uint32_t sub_log_n,
                                    uint32_t sub_offset,
                                    uint8_t shift,
                                    uint32_t shortened_log_q,
                                    size_t byte_begin,
                                    size_t byte_end) noexcept;
void scalar_eval_subcoset_small_gf16(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint16_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept;
void scalar_eval_subcoset_small_gf32(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint32_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept;

// Sparse-regime 1D & row-wise GF(2^32) primitives (Track W-2, Section 11).
void scalar_mul_vec_gf32(uint32_t* dst,
                         const uint32_t* a,
                         const uint32_t* b,
                         size_t n) noexcept;
void scalar_scale_rows_gf32(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept;
void scalar_mul_add_rows_gf32(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t num_rows,
                              const uint32_t* coeffs,
                              size_t byte_begin,
                              size_t byte_end) noexcept;
void scalar_mac4_rows_gf32(PlaneSlab dst,
                           ConstPlaneSlab s0,
                           ConstPlaneSlab s1,
                           ConstPlaneSlab s2,
                           ConstPlaneSlab s3,
                           uint32_t num_rows,
                           const uint32_t* c0,
                           const uint32_t* c1,
                           const uint32_t* c2,
                           const uint32_t* c3,
                           size_t byte_begin,
                           size_t byte_end) noexcept;
void scalar_mac4_dual_rows_gf32(PlaneSlab dst,
                                ConstPlaneSlab s0,
                                ConstPlaneSlab s1,
                                ConstPlaneSlab s2,
                                ConstPlaneSlab s3,
                                uint32_t num_rows,
                                const uint32_t* cL0,
                                const uint32_t* cL1,
                                const uint32_t* cL2,
                                const uint32_t* cL3,
                                const uint32_t* cR0,
                                const uint32_t* cR1,
                                const uint32_t* cR2,
                                const uint32_t* cR3,
                                size_t w,
                                size_t r_off) noexcept;

}  // namespace detail

// ============================================================================
// Pure-POD Compute Kernel Table (Scalar, NEON, SSSE3, AVX128, AVX2/GFNI, AVX512/GFNI)
// ============================================================================
// ABI/layout invariant: 2 metadata fields + 51 function-pointer slots (53 fields
// total, standard-layout trivially copyable POD). All 51 function-pointer slots
// deliberately omit default member initializers so any backend omitting a slot
// fails compilation (-Werror=missing-field-initializers) and fails the 51-slot
// compile-time manifest checks below.

struct KernelTable {
    IsaLevel isa;
    const char* name;

    // ------------------------------------------------------------------------
    // 1. Contiguous Vector Primitives (32B-chunk SIMD fastpath + scalar tail)
    //    `scale_*` and `apply_affine_gf8` support in-place aliasing (dst == src).
    // ------------------------------------------------------------------------
    void (*xor_buf)(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept;
    void (*apply_affine_gf8)(uint8_t* dst,
                             const uint8_t* src,
                             uint64_t mat,
                             size_t nbytes) noexcept;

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

    // ------------------------------------------------------------------------
    // 2. Standalone Radix-2 LCH Butterflies (in-place on two disjoint rows)
    //    Fwd: x' = x ^ w*y,  y' = x' ^ y
    //    Inv: y' = x ^ y,    x' = x ^ w*y'
    // ------------------------------------------------------------------------
    void (*bfly_r2_fwd_gf8)(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept;
    void (*bfly_r2_inv_gf8)(uint8_t* x, uint8_t* y, uint8_t w, size_t nbytes) noexcept;

    void (*bfly_r2_fwd_gf16)(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept;
    void (*bfly_r2_inv_gf16)(uint8_t* x0,
                             uint8_t* x1,
                             uint8_t* y0,
                             uint8_t* y1,
                             uint16_t w,
                             size_t nbytes) noexcept;

    void (*bfly_r2_fwd_gf32)(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept;
    void (*bfly_r2_inv_gf32)(uint8_t* const x[4],
                             uint8_t* const y[4],
                             uint32_t w,
                             size_t nbytes) noexcept;

    // ------------------------------------------------------------------------
    // 3. L2-Tiled Dense / Cauchy Matrix-Matrix Multiply over [byte_begin, byte_end)
    //    Computes out[r] = (accumulate ? out[r] : 0) ^ sum_{c=0..num_src-1} M[r*num_src + c] * in[c]
    //    Disjointness precondition: written destination byte ranges `[byte_begin, byte_end)`
    //    across all `num_dst` output rows (and active planes) MUST be mutually disjoint,
    //    disjoint from all `num_src` source byte ranges, disjoint from
    //    `mat_row_major[0 .. num_dst * num_src)`, and disjoint from the `dsts` / `srcs`
    //    row-pointer table(s).
    // ------------------------------------------------------------------------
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

    void (*matmul_gf32)(PlaneRows dsts,
                        uint32_t num_dst,
                        ConstPlaneRows srcs,
                        uint32_t num_src,
                        const uint32_t* mat_row_major,
                        size_t byte_begin,
                        size_t byte_end,
                        bool accumulate) noexcept;

    // ------------------------------------------------------------------------
    // 4. Full LCH / PhiLCH Forward & Inverse Transforms (in-place on 2^log_n rows)
    //    - GF(2^8)  : log_n <= 8,  shift in GF(2^8)
    //    - PhiLCH16 : log_n <= 16, shift in GF(2^16) (subfield-collapsed GF8 R8 + GF16 R4)
    //    - PhiLCH32 : log_n <= 24, shift in GF(2^32) (double-collapsed GF8 R8 + GF16 R4 + GF32 R2)
    //    All transforms are L2 column-slab tiled over [byte_begin, byte_end).
    // ------------------------------------------------------------------------
    void (*fft_gf8)(uint8_t* p0,
                    size_t row_stride,
                    uint32_t log_n,
                    uint8_t shift,
                    size_t byte_begin,
                    size_t byte_end) noexcept;
    void (*ifft_gf8)(uint8_t* p0,
                     size_t row_stride,
                     uint32_t log_n,
                     uint8_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept;

    void (*fft_gf16)(PlaneSlab slab,
                     uint32_t log_n,
                     uint16_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept;
    void (*ifft_gf16)(PlaneSlab slab,
                      uint32_t log_n,
                      uint16_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept;

    void (*fft_gf32)(PlaneSlab slab,
                     uint32_t log_n,
                     uint32_t shift,
                     size_t byte_begin,
                     size_t byte_end) noexcept;
    void (*ifft_gf32)(PlaneSlab slab,
                      uint32_t log_n,
                      uint32_t shift,
                      size_t byte_begin,
                      size_t byte_end) noexcept;

    // ------------------------------------------------------------------------
    // 5. Input-Pruned Inverse LCH / PhiLCH Transforms (skip zero subtrees!)
    //    - If active_mask == nullptr: rows [0, valid_count) are active,
    //      rows [valid_count, 2^log_n) are treated as zero (need NOT be pre-zeroed).
    //    - If active_mask != nullptr: row i is active iff i < valid_count && active_mask[i] != 0;
    //      inactive rows are treated as zero (need NOT be pre-zeroed).
    //      `active_mask[0 .. min(valid_count, 2^log_n) - 1]` must be disjoint from the written
    //      byte ranges `[byte_begin, byte_end)` of all active output planes (`p0..p3`).
    //    Outputs the full 2^log_n novel-basis coefficients in `slab` on [byte_begin, byte_end).
    // ------------------------------------------------------------------------
    void (*ifft_pruned_gf8)(uint8_t* p0,
                            size_t row_stride,
                            uint32_t log_n,
                            uint8_t shift,
                            uint32_t valid_count,
                            const uint8_t* active_mask,
                            size_t byte_begin,
                            size_t byte_end) noexcept;

    void (*ifft_pruned_gf16)(PlaneSlab slab,
                             uint32_t log_n,
                             uint16_t shift,
                             uint32_t valid_count,
                             const uint8_t* active_mask,
                             size_t byte_begin,
                             size_t byte_end) noexcept;

    void (*ifft_pruned_gf32)(PlaneSlab slab,
                             uint32_t log_n,
                             uint32_t shift,
                             uint32_t valid_count,
                             const uint8_t* active_mask,
                             size_t byte_begin,
                             size_t byte_end) noexcept;

    // ------------------------------------------------------------------------
    // 6a. w^1 Subtree-Skipping Aligned Sub-Coset Output-Pruned FFT
    //     Evaluates novel-basis polynomial `src[0 .. 2^log_n - 1]` on the aligned
    //     sub-coset [sub_offset .. sub_offset + 2^sub_log_n) (sub_log_n <= log_n,
    //     sub_offset aligned to 2^sub_log_n, sub_offset < 2^log_n), writing the
    //     2^sub_log_n evaluations into `dst[0 .. 2^sub_log_n - 1]`.
    //     `src` is strictly read-only when dst != src. In-place `dst == src` is
    //     allowed when all active plane pointers and `row_stride` match.
    //     Required `dst` row capacity:
    //       (sub_log_n == log_n) ? (1u << log_n) : (1u << (log_n - 1u)) rows.
    //     Executes exactly (2^log_n - 2^sub_log_n) half-butterflies + 1 size-2^sub_log_n FFT!
    // ------------------------------------------------------------------------
    void (*fft_subcoset_gf8)(uint8_t* dst,
                             size_t dst_stride,
                             const uint8_t* src,
                             size_t src_stride,
                             uint32_t log_n,
                             uint32_t sub_log_n,
                             uint32_t sub_offset,
                             uint8_t shift,
                             size_t byte_begin,
                             size_t byte_end) noexcept;

    void (*fft_subcoset_gf16)(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t log_n,
                              uint32_t sub_log_n,
                              uint32_t sub_offset,
                              uint16_t shift,
                              size_t byte_begin,
                              size_t byte_end) noexcept;

    void (*fft_subcoset_gf32)(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t log_n,
                              uint32_t sub_log_n,
                              uint32_t sub_offset,
                              uint32_t shift,
                              size_t byte_begin,
                              size_t byte_end) noexcept;

    // ------------------------------------------------------------------------
    // 6b. w^1 Subtree-Skipping Arbitrary-Target Output-Pruned FFT
    //     Evaluates novel-basis polynomial `src[0 .. 2^log_n - 1]` at strictly
    //     ascending target indices `sorted_targets[0 .. num_targets - 1]` (< 2^log_n),
    //     writing result k into `out_targets[k]` on [byte_begin, byte_end).
    //     `work` is scratch of 2^log_n rows (may alias `src` for in-place execution
    //     when all active plane pointers and `row_stride` match). Written
    //     `out_targets` byte ranges on `[byte_begin, byte_end)` MUST be mutually
    //     disjoint across all `k in [0, num_targets)` and across all active planes,
    //     and disjoint from `work` and `src`; `out_targets` row pointers and
    //     strided plane bases may be arbitrarily byte-aligned (all backends use
    //     unaligned stores/copies, e.g. direct-to-wire odd-S packets).
    //     `sorted_targets[0 .. num_targets - 1]` and the `out_targets` pointer
    //     table(s) must be disjoint from every byte written in `work` and
    //     `out_targets` rows on `[byte_begin, byte_end)`.
    // ------------------------------------------------------------------------
    void (*fft_targets_gf8)(uint8_t* work,
                            size_t work_stride,
                            const uint8_t* src,
                            size_t src_stride,
                            uint32_t log_n,
                            uint8_t shift,
                            const uint32_t* sorted_targets,
                            uint32_t num_targets,
                            uint8_t* const* out_targets,
                            size_t byte_begin,
                            size_t byte_end) noexcept;

    void (*fft_targets_gf16)(PlaneSlab work,
                             ConstPlaneSlab src,
                             uint32_t log_n,
                             uint16_t shift,
                             const uint32_t* sorted_targets,
                             uint32_t num_targets,
                             PlaneRows out_targets,
                             size_t byte_begin,
                             size_t byte_end) noexcept;

    void (*fft_targets_gf32)(PlaneSlab work,
                             ConstPlaneSlab src,
                             uint32_t log_n,
                             uint32_t shift,
                             const uint32_t* sorted_targets,
                             uint32_t num_targets,
                             PlaneRows out_targets,
                             size_t byte_begin,
                             size_t byte_end) noexcept;

    // ------------------------------------------------------------------------
    // 7. Online Incremental IFFT Butterfly Step (ctz(idx + 1) tournament tree)
    //    After placing input packet `idx` (< 2^tier_max_dim) into row `idx`, executes
    //    inverse stages st = 0 .. min(countr_zero(idx + 1), max_levels) - 1 on the completed
    //    dyadic suffix ending at `idx`. Calling sequentially for idx = 0 .. 2^k - 1
    //    with max_levels = k produces bit-identical output to `ifft(..., k, shift)`.
    // ------------------------------------------------------------------------
    void (*ifft_online_step_gf8)(uint8_t* p0,
                                 size_t row_stride,
                                 uint32_t idx,
                                 uint32_t max_levels,
                                 uint8_t shift,
                                 size_t byte_begin,
                                 size_t byte_end) noexcept;

    void (*ifft_online_step_gf16)(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint16_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept;

    void (*ifft_online_step_gf32)(PlaneSlab slab,
                                  uint32_t idx,
                                  uint32_t max_levels,
                                  uint32_t shift,
                                  size_t byte_begin,
                                  size_t byte_end) noexcept;

    // ------------------------------------------------------------------------
    // 8. Zero-Multiply Cache-Oblivious Novel-Basis Formal Derivative (in-place)
    //    Pure XOR across every byte plane (since rho_j = kappa_j = s'_j(x) = 1
    //    across all 24 stages). Supports ANY arbitrary length `len` (including
    //    non-power-of-two `len = T + 1` for degree-T locators!).
    // ------------------------------------------------------------------------
    void (*deriv_novel_plane)(uint8_t* p0,
                              size_t row_stride,
                              uint32_t len,
                              size_t byte_begin,
                              size_t byte_end) noexcept;

    // ------------------------------------------------------------------------
    // 9. Element-wise 1D Field Kernels (interleaved little-endian elements)
    //    - batch_inv_gf{16,32}: out[i] = in[i]^{-1}, inv(0) = 0, any n (n == 0 never
    //      dereferences). `out == in` (exact alias) or disjoint; partial overlap is UB.
    //      GF(2^16) lane = a0 | a1 << 8 (gf16_pack); GF(2^32) lane = gf32_pack4(b0..b3).
    //    - lch_{fft,ifft}_1d_gf16: in-place transform of data[0 .. 2^log_n) for
    //      log_n in [0, 16] (log_n == 0, log_n > 16 or data == nullptr: no-op), any shift.
    //      Bit-identical to fft_gf16 / ifft_gf16 on the 2-plane slab
    //      {p0[i] = lo(data[i]), p1[i] = hi(data[i])} with 1-byte rows.
    //    Every ISA table must bind these slots explicitly (native SIMD on GFNI
    //    backends; explicit `&detail::scalar_*` on backends without 1D SIMD).
    // ------------------------------------------------------------------------
    void (*batch_inv_gf16)(const uint16_t* in, uint16_t* out, size_t n) noexcept;
    void (*batch_inv_gf32)(const uint32_t* in, uint32_t* out, size_t n) noexcept;
    void (*lch_fft_1d_gf16)(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept;
    void (*lch_ifft_1d_gf16)(uint16_t* data, uint32_t log_n, uint16_t shift) noexcept;

    // ------------------------------------------------------------------------
    // 10. Zero-Scratch Strided Single-Point & <= 16-Row Subcoset Evaluators
    //     (Track W-1: Cand 1b + Cand 1d + Cand P5, stateless & thread-safe)
    //
    //     10a. eval_point_gf{8,16,32}:
    //       Evaluates novel-basis polynomial `src[0 .. 2^log_n - 1]` at the packed
    //       field element `eval_point` over [byte_begin, byte_end), reading
    //       `src.p[q] + size_t(row)*src.row_stride + [byte_begin, byte_end)` and
    //       overwriting `dst[q] + [byte_begin, byte_end)`.
    //       - Guards (evaluated before any shift/pointer arithmetic):
    //         `byte_begin >= byte_end || log_n > max_dim (8/16/24)` or any active
    //         pointer null -> immediate no-op without dereference.
    //       - Endpoints: `log_n == 0` copies row 0; `log_n == 1` computes
    //         `src[0] ^ eval_point * src[1]` (both ignore `shortened_log_q`).
    //       - Full mode (`log_n >= 2` and `shortened_log_q >= log_n - 1`, including
    //         `kEvalNoShortening`): evaluates all 2^log_n rows via radix-4 leaves +
    //         bounded stack-only L1d carry buffer (zero heap/workspace; <= 22-24 slots,
    //         <= 6 KiB at 4 planes x 64 B strips, plus small per-strip scratch & twiddles).
    //       - Shortened Cand 1d mode (`log_n >= 2` and `shortened_log_q <= log_n - 2`):
    //         With `p = log_n - 1`, `q = shortened_log_q` (0 <= q <= p - 1),
    //         `h = 1u << p`, `Q = 1u << q <= T/4`: computes
    //           (1 ^ w_p) * E_p(C[0..h)) ^ gamma * E_q(C[h-Q..h) ^ C[2h-Q..2h)),
    //           gamma = w_p * prod_{s=q}^{p-1}(1 ^ s_basis[s][p] ^ w_s),
    //         reading strictly `h + Q` distinct rows (`src[h..2h-Q-1]` are NEVER
    //         accessed). Equivalence precondition: bit-identical to full evaluation
    //         for EVERY `eval_point` ONLY when `src` is an un-rebased `shift == 0`
    //         `ifft_pruned(..., log_n, 0, K)` polynomial with `K <= h + Q` (row-split
    //         chunks and rebased `epoch_dual_` slabs MUST pass `kEvalNoShortening`).
    //       - Aliasing & alignment: active `dst` ranges on `[byte_begin, byte_end)`
    //         must be mutually disjoint, disjoint from read `src` ranges, and (for
    //         `eval_point_gf32`) disjoint from the `dst[0..3]` pointer table itself.
    //         Arbitrary byte alignment supported; zero writes outside `[byte_begin, byte_end)`.
    //
    //     10b. eval_subcoset_small_gf{8,16,32}:
    //       Evaluates `src[0 .. 2^log_n - 1]` on the aligned subcoset
    //       `[sub_offset .. sub_offset + m)` (`m = 1u << sub_log_n <= 16`) with
    //       evaluation coset shift `shift` (so output `t` is at `z ^ omega(t)`,
    //       `z = shift ^ omega(sub_offset)`), overwriting ONLY `dst[0 .. m - 1]` on
    //       `[byte_begin, byte_end)` (zero heap/workspace; stack-only scratch whose
    //       bound is backend-dependent: <= 4 KiB direct strip accumulator [m * P * 64 B]
    //       on strip-accumulating backends, or up to <= 12 KiB carry stack [23 live x
    //       512 B = 11,776 B at GF32 log_n=24, sub_log_n=1, R=2] plus twiddle/temp
    //       frame storage on carry-folding wide-vector backends).
    //       - Guards (before any shift/pointer arithmetic): `byte_begin >= byte_end`,
    //         `log_n > max_dim`, `sub_log_n > kEvalSmallSubcosetMaxLog (4)`,
    //         `sub_log_n > log_n`, active pointer null, `sub_offset >= (1u << log_n)`,
    //         or `(sub_offset & (m - 1u)) != 0u` -> immediate no-op without deref.
    //       - `sub_log_n == 0` delegates directly to `eval_point_gf*` at `z` while
    //         forwarding `shortened_log_q` (skipping the final FFT).
    //       - Gated 1d + P5: shortened `h + Q` contraction engages IFF
    //         `log_n >= 2 && shortened_log_q <= log_n - 2 && sub_log_n <= shortened_log_q`
    //         (same un-rebased `shift == 0` `ifft_pruned` `src` precondition; `shift`
    //         here is the arbitrary evaluation coset shift). When `sub_log_n > shortened_log_q`,
    //         automatically falls back to full 2^log_n contraction (requiring all 2^log_n
    //         rows of `src` to be valid).
    //       - Aliasing & alignment: `dst` needs ONLY `m` rows; `dst[0..m-1]` ranges on
    //         `[byte_begin, byte_end)` must be mutually disjoint and disjoint from read
    //         `src` ranges (`dst == src` NOT allowed). Arbitrary byte alignment supported
    //         (e.g., unaligned `epoch_dual_[q] + L` with `dst.row_stride != src.row_stride`).
    // ------------------------------------------------------------------------
    void (*eval_point_gf8)(uint8_t* dst,
                           const uint8_t* src,
                           size_t src_stride,
                           uint32_t log_n,
                           uint8_t eval_point,
                           uint32_t shortened_log_q,
                           size_t byte_begin,
                           size_t byte_end) noexcept;

    void (*eval_point_gf16)(uint8_t* d0,
                            uint8_t* d1,
                            ConstPlaneSlab src,
                            uint32_t log_n,
                            uint16_t eval_point,
                            uint32_t shortened_log_q,
                            size_t byte_begin,
                            size_t byte_end) noexcept;

    void (*eval_point_gf32)(uint8_t* const dst[4],
                            ConstPlaneSlab src,
                            uint32_t log_n,
                            uint32_t eval_point,
                            uint32_t shortened_log_q,
                            size_t byte_begin,
                            size_t byte_end) noexcept;

    void (*eval_subcoset_small_gf8)(uint8_t* dst,
                                    size_t dst_stride,
                                    const uint8_t* src,
                                    size_t src_stride,
                                    uint32_t log_n,
                                    uint32_t sub_log_n,
                                    uint32_t sub_offset,
                                    uint8_t shift,
                                    uint32_t shortened_log_q,
                                    size_t byte_begin,
                                    size_t byte_end) noexcept;

    void (*eval_subcoset_small_gf16)(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint16_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept;

    void (*eval_subcoset_small_gf32)(PlaneSlab dst,
                                     ConstPlaneSlab src,
                                     uint32_t log_n,
                                     uint32_t sub_log_n,
                                     uint32_t sub_offset,
                                     uint32_t shift,
                                     uint32_t shortened_log_q,
                                     size_t byte_begin,
                                     size_t byte_end) noexcept;

    // ------------------------------------------------------------------------
    // 11. Sparse-Regime 1D & Row-Wise GF(2^32) Primitives (Track W-2)
    //     - mul_vec_gf32: overwrites `dst[i] = a[i] * b[i]` for i in [0, n) in
    //       GF(2^32) (`0x11D / 0x20 / 0x2000`). `n == 0` or null ptr -> no-op.
    //       Naturally aligned `uint32_t*`. Exact alias (`dst==a`, `dst==b`, `a==b`,
    //       or all equal) or disjoint; partial overlap is UB.
    //     - scale_rows_gf32: overwrites `dst[r] = coeffs[r] * src[r]` on [byte_begin, byte_end).
    //     - mul_add_rows_gf32: XOR-accumulates `dst[r] ^= coeffs[r] * src[r]` on [byte_begin, byte_end).
    //       Both honor each slab's independent `row_stride`, permit exact `dst == src`
    //       (identical `p[0..3]` & `row_stride`) or disjoint, require `coeffs` disjoint
    //       from written `dst`, and no-op on `num_rows == 0 || byte_begin >= byte_end`
    //       or null active pointers.
    //     - mac4_rows_gf32: overwrites `dst[r] = c0[r]*s0[r] ^ c1[r]*s1[r] ^ c2[r]*s2[r] ^ c3[r]*s3[r]`
    //       on [byte_begin, byte_end). Exact `s0 == dst` (identical `p[0..3]` & `row_stride`)
    //       is permitted (partial overlap with `s0` is UB); `s1..s3` and `c0..c3` MUST be
    //       disjoint from written `dst` bytes. All backends finish reading every contributing
    //       (nonzero-coefficient) source lane before storing that destination lane.
    //     - mac4_dual_rows_gf32: dual-packed overwrite of two non-overlapping `w`-byte
    //       slices per row:
    //         `dst[r, 0..w)            = XOR_k cLk[r] * s_k[r, 0..w)`
    //         `dst[r, r_off..r_off+w)  = XOR_k cRk[r] * s_k[r, r_off..r_off+w)`
    //       leaving interior gap `[w, r_off)` and tail `[r_off + w, stride)` strictly untouched.
    //       Entry guard: `num_rows == 0 || w == 0 || w > r_off || r_off > SIZE_MAX - w`
    //       or any active pointer null -> immediate safe no-op. Byte range `[0, r_off + w)`
    //       must be valid in every active plane even when `num_rows == 1`, and
    //       `row_stride >= r_off + w` is required whenever `num_rows > 1`. Exact `s0 == dst`
    //       is permitted; `s1..s3` and `cL/cR` MUST be disjoint from written `dst` slices.
    // ------------------------------------------------------------------------
    void (*mul_vec_gf32)(uint32_t* dst,
                         const uint32_t* a,
                         const uint32_t* b,
                         size_t n) noexcept;

    void (*scale_rows_gf32)(PlaneSlab dst,
                            ConstPlaneSlab src,
                            uint32_t num_rows,
                            const uint32_t* coeffs,
                            size_t byte_begin,
                            size_t byte_end) noexcept;

    void (*mul_add_rows_gf32)(PlaneSlab dst,
                              ConstPlaneSlab src,
                              uint32_t num_rows,
                              const uint32_t* coeffs,
                              size_t byte_begin,
                              size_t byte_end) noexcept;

    void (*mac4_rows_gf32)(PlaneSlab dst,
                           ConstPlaneSlab s0,
                           ConstPlaneSlab s1,
                           ConstPlaneSlab s2,
                           ConstPlaneSlab s3,
                           uint32_t num_rows,
                           const uint32_t* c0,
                           const uint32_t* c1,
                           const uint32_t* c2,
                           const uint32_t* c3,
                           size_t byte_begin,
                           size_t byte_end) noexcept;

    void (*mac4_dual_rows_gf32)(PlaneSlab dst,
                                ConstPlaneSlab s0,
                                ConstPlaneSlab s1,
                                ConstPlaneSlab s2,
                                ConstPlaneSlab s3,
                                uint32_t num_rows,
                                const uint32_t* cL0,
                                const uint32_t* cL1,
                                const uint32_t* cL2,
                                const uint32_t* cL3,
                                const uint32_t* cR0,
                                const uint32_t* cR1,
                                const uint32_t* cR2,
                                const uint32_t* cR3,
                                size_t w,
                                size_t r_off) noexcept;
};

// ============================================================================
// Compile-Time 51-Slot KernelTable Manifest & Completeness Verification
// ============================================================================
// Single canonical manifest of every function-pointer slot in KernelTable in
// exact declaration order. Together with the absence of default member
// initializers on KernelTable, this guarantees:
//   1. Adding a 52nd slot to KernelTable without updating kKernelTableSlotCount
//      and SERVAL_KERNEL_TABLE_FOR_EACH_SLOT immediately fails compilation in
//      every TU (via C++20 structured-binding arity + member-address check).
//   2. Any backend KernelTable initializer that omits a slot fails compilation
//      (-Werror=missing-field-initializers) and fails kernel_table_slots_complete().
inline constexpr size_t kKernelTableSlotCount = 51u;

#define SERVAL_KERNEL_TABLE_FOR_EACH_CORE_SLOT(X) \
    X(xor_buf)                                    \
    X(apply_affine_gf8)                           \
    X(scale_gf8)                                  \
    X(mul_add_gf8)                                \
    X(scale_gf16)                                 \
    X(mul_add_gf16)                               \
    X(scale_gf32)                                 \
    X(mul_add_gf32)                               \
    X(bfly_r2_fwd_gf8)                            \
    X(bfly_r2_inv_gf8)                            \
    X(bfly_r2_fwd_gf16)                           \
    X(bfly_r2_inv_gf16)                           \
    X(bfly_r2_fwd_gf32)                           \
    X(bfly_r2_inv_gf32)                           \
    X(matmul_gf8)                                 \
    X(matmul_gf16)                                \
    X(matmul_gf32)                                \
    X(fft_gf8)                                    \
    X(ifft_gf8)                                   \
    X(fft_gf16)                                   \
    X(ifft_gf16)                                  \
    X(fft_gf32)                                   \
    X(ifft_gf32)                                  \
    X(ifft_pruned_gf8)                            \
    X(ifft_pruned_gf16)                           \
    X(ifft_pruned_gf32)                           \
    X(fft_subcoset_gf8)                           \
    X(fft_subcoset_gf16)                          \
    X(fft_subcoset_gf32)                          \
    X(fft_targets_gf8)                            \
    X(fft_targets_gf16)                           \
    X(fft_targets_gf32)                           \
    X(ifft_online_step_gf8)                       \
    X(ifft_online_step_gf16)                      \
    X(ifft_online_step_gf32)                      \
    X(deriv_novel_plane)

#define SERVAL_KERNEL_TABLE_FOR_EACH_EXT_SLOT(X) \
    X(batch_inv_gf16)                            \
    X(batch_inv_gf32)                            \
    X(lch_fft_1d_gf16)                           \
    X(lch_ifft_1d_gf16)                          \
    X(eval_point_gf8)                            \
    X(eval_point_gf16)                           \
    X(eval_point_gf32)                           \
    X(eval_subcoset_small_gf8)                   \
    X(eval_subcoset_small_gf16)                  \
    X(eval_subcoset_small_gf32)                  \
    X(mul_vec_gf32)                              \
    X(scale_rows_gf32)                           \
    X(mul_add_rows_gf32)                         \
    X(mac4_rows_gf32)                            \
    X(mac4_dual_rows_gf32)

#define SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(X) \
    SERVAL_KERNEL_TABLE_FOR_EACH_CORE_SLOT(X) \
    SERVAL_KERNEL_TABLE_FOR_EACH_EXT_SLOT(X)

namespace detail {

#define SERVAL_DETAIL_KT_BIND(slot) , bind_##slot
#define SERVAL_DETAIL_KT_ADDR_EQ(slot) && (&bind_##slot == &kt.slot)
#define SERVAL_DETAIL_KT_COUNT(slot) + size_t{1u}
#define SERVAL_DETAIL_KT_CORE_NONNULL(slot) && (kt.slot != nullptr)
// Short-circuit `== &detail::scalar_<slot>` before `!= nullptr` so GCC 13 under
// `-fsanitize=undefined` (which rejects `extern_fn != nullptr` in constant evaluation)
// accepts explicit scalar bindings while still rejecting nullptr or omitted slots.
#define SERVAL_DETAIL_KT_EXT_NONNULL(slot) \
    && ((kt.slot == &detail::scalar_##slot) || (kt.slot != nullptr))

consteval bool verify_kernel_table_manifest() noexcept {
    constexpr KernelTable kt{};
    const auto& [bind_isa, bind_name SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_KT_BIND)] = kt;
    const bool metadata_ok = (&bind_isa == &kt.isa) && (&bind_name == &kt.name);
    const bool order_ok = true SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_KT_ADDR_EQ);
    const size_t slot_count = size_t{0u} SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_KT_COUNT);
    return metadata_ok && order_ok && (slot_count == kKernelTableSlotCount);
}

// Check whether slot pointer `fn` (whose own scalar counterpart is `own_scalar`)
// matches ANY of the 51 `detail::scalar_*` entry points across the entire manifest.
// Checking `fn == own_scalar` first short-circuits legitimate scalar-backed slots so
// GCC 13 `-fsanitize=undefined` never evaluates `extern_scalar_a == extern_scalar_b`
// on valid tables, while cross-slot scalar substitution (`kt.slot_a = &detail::scalar_slot_b`)
// sets `cross_slot = true` (or fails GCC UBSan constant evaluation) and fails compilation.
template <typename FnPtr>
consteval bool slot_matches_any_ext_scalar_ce(FnPtr fn,
                                              FnPtr own_ext_scalar,
                                              bool has_own_ext,
                                              bool& cross_slot) noexcept {
    if (has_own_ext && fn == own_ext_scalar) {
        return true;
    }
#define SERVAL_DETAIL_MATCH_ANY_SCALAR_CE(cand)                                       \
    if constexpr (std::is_same_v<FnPtr, decltype(&detail::scalar_##cand)>) {          \
        if ((!has_own_ext || fn != own_ext_scalar) && fn == &detail::scalar_##cand) { \
            cross_slot = true;                                                        \
            return true;                                                              \
        }                                                                             \
    }
    SERVAL_KERNEL_TABLE_FOR_EACH_EXT_SLOT(SERVAL_DETAIL_MATCH_ANY_SCALAR_CE)
#undef SERVAL_DETAIL_MATCH_ANY_SCALAR_CE
    return false;
}

template <typename FnPtr>
constexpr bool is_any_scalar_table_fn(const KernelTable& scalar_kt, FnPtr fn) noexcept {
#define SERVAL_DETAIL_MATCH_ANY_SCALAR_RT(cand)                              \
    if constexpr (std::is_same_v<FnPtr, decltype(scalar_kt.cand)>) {         \
        if (fn == scalar_kt.cand) {                                          \
            return true;                                                     \
        }                                                                    \
    }
    SERVAL_KERNEL_TABLE_FOR_EACH_SLOT(SERVAL_DETAIL_MATCH_ANY_SCALAR_RT)
#undef SERVAL_DETAIL_MATCH_ANY_SCALAR_RT
    return false;
}

consteval size_t kernel_table_any_scalar_slot_count(const KernelTable& kt) noexcept {
    bool cross_slot = false;
    size_t count = 0u;
#define SERVAL_DETAIL_ACCUM_CORE_SCALAR_SLOT(slot)                                        \
    if (slot_matches_any_ext_scalar_ce(kt.slot, static_cast<decltype(kt.slot)>(nullptr),  \
                                       false, cross_slot)) {                              \
        ++count;                                                                          \
    }
#define SERVAL_DETAIL_ACCUM_EXT_SCALAR_SLOT(slot)                                         \
    if (slot_matches_any_ext_scalar_ce(kt.slot, &detail::scalar_##slot,                   \
                                       true, cross_slot)) {                               \
        ++count;                                                                          \
    }
    SERVAL_KERNEL_TABLE_FOR_EACH_CORE_SLOT(SERVAL_DETAIL_ACCUM_CORE_SCALAR_SLOT)
    SERVAL_KERNEL_TABLE_FOR_EACH_EXT_SLOT(SERVAL_DETAIL_ACCUM_EXT_SCALAR_SLOT)
#undef SERVAL_DETAIL_ACCUM_CORE_SCALAR_SLOT
#undef SERVAL_DETAIL_ACCUM_EXT_SCALAR_SLOT
    return cross_slot ? (kKernelTableSlotCount + 1u) : count;
}

consteval bool kernel_table_no_cross_slot_scalar(const KernelTable& kt) noexcept {
    return kernel_table_any_scalar_slot_count(kt) <= kKernelTableSlotCount;
}

consteval bool kernel_table_slots_complete(const KernelTable& kt) noexcept {
    return (kt.name != nullptr) SERVAL_KERNEL_TABLE_FOR_EACH_CORE_SLOT(SERVAL_DETAIL_KT_CORE_NONNULL)
        SERVAL_KERNEL_TABLE_FOR_EACH_EXT_SLOT(SERVAL_DETAIL_KT_EXT_NONNULL)
        && kernel_table_no_cross_slot_scalar(kt);
}

consteval size_t kernel_table_ext_scalar_slot_count(const KernelTable& kt) noexcept {
    return kernel_table_any_scalar_slot_count(kt);
}

#undef SERVAL_DETAIL_KT_BIND
#undef SERVAL_DETAIL_KT_ADDR_EQ
#undef SERVAL_DETAIL_KT_COUNT
#undef SERVAL_DETAIL_KT_CORE_NONNULL
#undef SERVAL_DETAIL_KT_EXT_NONNULL

static_assert(std::is_standard_layout_v<KernelTable>,
              "KernelTable must remain a standard-layout POD struct");
static_assert(std::is_trivially_copyable_v<KernelTable>,
              "KernelTable must remain trivially copyable");
static_assert(verify_kernel_table_manifest(),
              "KernelTable fields must match SERVAL_KERNEL_TABLE_FOR_EACH_SLOT (51 slots)");

[[nodiscard]] bool arm64_has_sha3() noexcept;

[[nodiscard]] const KernelTable& get_kernels_scalar() noexcept;
[[nodiscard]] const KernelTable& get_kernels_neon() noexcept;
[[nodiscard]] const KernelTable& get_kernels_neon_sha3() noexcept;
[[nodiscard]] const KernelTable& get_kernels_ssse3() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx128() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx2() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx2_gfni() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx512() noexcept;
[[nodiscard]] const KernelTable& get_kernels_avx512_gfni() noexcept;

}  // namespace detail

// Returns the KernelTable for `serval::active_isa()` (respects set_forced_isa).
[[nodiscard]] const KernelTable& get_kernels() noexcept;

// Returns the KernelTable for an explicit ISA level (falls back cleanly if unavailable).
[[nodiscard]] const KernelTable& get_kernels_for_isa(IsaLevel isa) noexcept;

// ============================================================================
// Inline Multi-Plane Convenience Wrappers for Novel-Basis Derivative
// ============================================================================

inline void deriv_novel_gf8(const KernelTable& kt,
                            uint8_t* p0,
                            size_t row_stride,
                            uint32_t len,
                            size_t byte_begin,
                            size_t byte_end) noexcept {
    kt.deriv_novel_plane(p0, row_stride, len, byte_begin, byte_end);
}

inline void deriv_novel_gf16(const KernelTable& kt,
                             PlaneSlab slab,
                             uint32_t len,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    kt.deriv_novel_plane(slab.p[0], slab.row_stride, len, byte_begin, byte_end);
    kt.deriv_novel_plane(slab.p[1], slab.row_stride, len, byte_begin, byte_end);
}

inline void deriv_novel_gf32(const KernelTable& kt,
                             PlaneSlab slab,
                             uint32_t len,
                             size_t byte_begin,
                             size_t byte_end) noexcept {
    kt.deriv_novel_plane(slab.p[0], slab.row_stride, len, byte_begin, byte_end);
    kt.deriv_novel_plane(slab.p[1], slab.row_stride, len, byte_begin, byte_end);
    kt.deriv_novel_plane(slab.p[2], slab.row_stride, len, byte_begin, byte_end);
    kt.deriv_novel_plane(slab.p[3], slab.row_stride, len, byte_begin, byte_end);
}

namespace kernels {
using serval::ConstPlaneRows;
using serval::ConstPlaneSlab;
using serval::KernelTable;
using serval::PlaneRows;
using serval::PlaneSlab;
using serval::as_const_slab;
using serval::deriv_novel_gf16;
using serval::deriv_novel_gf32;
using serval::deriv_novel_gf8;
using serval::get_kernels;
using serval::get_kernels_for_isa;
using serval::kEvalNoShortening;
using serval::kEvalSmallSubcosetMaxLog;
using serval::kKernelTableSlotCount;
using serval::make_const_plane_rows2;
using serval::make_const_plane_rows4;
using serval::make_const_plane_rows_strided;
using serval::make_const_slab1;
using serval::make_const_slab2;
using serval::make_const_slab4;
using serval::make_plane_rows2;
using serval::make_plane_rows4;
using serval::make_plane_rows_strided;
using serval::make_slab1;
using serval::make_slab2;
using serval::make_slab4;
using serval::plane_row_ptr;
using serval::slab_row_offset;
}  // namespace kernels

}  // namespace serval
