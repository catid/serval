#pragma once

// Shared per-ISA SIMD kernel table for Experiments 2-6:
//   - Scalar (baseline reference, bit-exact oracle)
//   - AVX2 (pure vpshufb, compiled with -mavx2 -mssse3 -mpclmul)
//   - AVX2+GFNI (vgf2p8mulb, compiled with -mavx2 -mgfni -mvpclmulqdq)
//
// Zero-shuffle quarter-plane layout:
//   - GF(2^8):  1 plane  (p[0])
//   - GF(2^16): 2 planes (p[0] + u*p[1])
//   - GF(2^32): 4 planes ((p[0] + u*p[1]) + v*(p[2] + u*p[3]))
// Every transform supports slab range [byte_begin, byte_end) for clean
// multi-core column-slab vs quarter-plane x block parallelism (Exp 6).

#include <cstddef>
#include <cstdint>

namespace exp_kernels {

enum class Isa : uint8_t {
    Scalar = 0,
    Avx2 = 1,
    Avx2Gfni = 2,
};

struct PlaneSlab {
    uint8_t* p[4]{nullptr, nullptr, nullptr, nullptr};
    size_t row_stride = 0;  // bytes between consecutive rows in each plane
};

struct ConstPlaneSlab {
    const uint8_t* p[4]{nullptr, nullptr, nullptr, nullptr};
    size_t row_stride = 0;
};

struct KernelTable {
    Isa isa;
    const char* name;

    // Basic vector ops (nbytes arbitrary; 32B-aligned fastpath + scalar tail)
    void (*xor_buf)(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept;
    void (*scale_gf8)(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept;
    void (*mul_add_gf8)(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept;
    void (*scale_gf16)(uint8_t* d0, uint8_t* d1, const uint8_t* s0, const uint8_t* s1,
                       uint16_t c, size_t nbytes) noexcept;
    void (*mul_add_gf16)(uint8_t* d0, uint8_t* d1, const uint8_t* s0, const uint8_t* s1,
                         uint16_t c, size_t nbytes) noexcept;
    void (*scale_gf32)(uint8_t* const d[4], const uint8_t* const s[4],
                       uint32_t c, size_t nbytes) noexcept;
    void (*mul_add_gf32)(uint8_t* const d[4], const uint8_t* const s[4],
                         uint32_t c, size_t nbytes) noexcept;

    // Register-tiled L2-slabbed dense/Cauchy matmul:
    //   dst[r] = (accumulate ? dst[r] : 0) ^ sum_{c=0..num_src-1} M[r*num_src + c] * src[c]
    // over byte range [byte_begin, byte_end).
    void (*matmul_gf8)(uint8_t* dst_p0, size_t dst_stride, uint32_t num_dst,
                       const uint8_t* src_p0, size_t src_stride, uint32_t num_src,
                       const uint8_t* mat_rm, size_t byte_begin, size_t byte_end,
                       bool accumulate) noexcept;

    void (*matmul_gf16)(PlaneSlab dst, uint32_t num_dst,
                        ConstPlaneSlab src, uint32_t num_src,
                        const uint16_t* mat_rm, size_t byte_begin, size_t byte_end,
                        bool accumulate) noexcept;

    // Full LCH / PhiLCH FFT & IFFT (2^log_n rows, field shift gamma, slab range [byte_begin, byte_end))
    void (*fft_gf8)(uint8_t* p0, size_t row_stride, uint32_t log_n, uint8_t shift,
                    size_t byte_begin, size_t byte_end) noexcept;
    void (*ifft_gf8)(uint8_t* p0, size_t row_stride, uint32_t log_n, uint8_t shift,
                     size_t byte_begin, size_t byte_end) noexcept;

    void (*fft_gf16)(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                     size_t byte_begin, size_t byte_end) noexcept;
    void (*ifft_gf16)(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                      size_t byte_begin, size_t byte_end) noexcept;

    void (*fft_gf32)(PlaneSlab slab, uint32_t log_n, uint32_t shift,
                     size_t byte_begin, size_t byte_end) noexcept;
    void (*ifft_gf32)(PlaneSlab slab, uint32_t log_n, uint32_t shift,
                      size_t byte_begin, size_t byte_end) noexcept;

    // Input-pruned IFFT:
    //   If active_mask == nullptr: prefix [0, valid_count) active, [valid_count, 2^log_n) zero.
    //   Else: active_mask[i] != 0 marks nonzero inputs; all-zero subtrees skipped cleanly.
    void (*ifft_pruned_gf16)(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                             uint32_t valid_count, const uint8_t* active_mask,
                             size_t byte_begin, size_t byte_end) noexcept;

    // w^1 Subtree-skipping aligned sub-coset FFT:
    //   Evaluates [sub_offset .. sub_offset + 2^sub_log_n) into dst[0 .. 2^sub_log_n - 1].
    //   work needs >= 2^(log_n - 1) rows if sub_log_n < log_n (can alias dst if sized >= 2^(log_n-1)).
    void (*fft_subcoset_gf16)(PlaneSlab dst, ConstPlaneSlab src,
                              uint32_t log_n, uint32_t sub_log_n, uint32_t sub_offset,
                              uint16_t shift, size_t byte_begin, size_t byte_end) noexcept;

    // w^1 Subtree-skipping arbitrary-target output-pruned FFT:
    //   sorted_targets[0..num_targets-1] strictly increasing in [0, 2^log_n).
    //   Writes target k to out_dst row k (out_dst has >= num_targets rows).
    //   work scratch needs >= 2^log_n rows (2 planes).
    void (*fft_targets_gf16)(PlaneSlab out_dst, PlaneSlab work, ConstPlaneSlab src,
                             uint32_t log_n, uint16_t shift,
                             const uint32_t* sorted_targets, uint32_t num_targets,
                             size_t byte_begin, size_t byte_end) noexcept;

    // Pure-XOR novel-basis formal derivative on a single byte plane (arbitrary len >= 1)
    void (*deriv_novel_plane)(uint8_t* p0, size_t row_stride, uint32_t len,
                              size_t byte_begin, size_t byte_end) noexcept;

    // Single Radix-2 forward/inverse butterfly slice on [byte_begin, byte_end)
    // (useful for Exp 2 Dyadic Newton Coset Synthesis & Exp 3 FAFFT orbit folding)
    void (*bfly_fwd_gf16)(uint8_t* x0, uint8_t* x1, uint8_t* y0, uint8_t* y1,
                          uint16_t w, size_t nbytes) noexcept;
    void (*bfly_inv_gf16)(uint8_t* x0, uint8_t* x1, uint8_t* y0, uint8_t* y1,
                          uint16_t w, size_t nbytes) noexcept;
};

const KernelTable& get_scalar() noexcept;
const KernelTable& get_avx2() noexcept;
const KernelTable& get_gfni() noexcept;

inline const KernelTable& get(Isa isa) noexcept {
    switch (isa) {
        case Isa::Scalar: return get_scalar();
        case Isa::Avx2: return get_avx2();
        case Isa::Avx2Gfni: return get_gfni();
    }
    return get_scalar();
}

}  // namespace exp_kernels
