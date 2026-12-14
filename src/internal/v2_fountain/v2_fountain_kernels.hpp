#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure-POD SIMD kernel ABI for Serval v2 Mode-1 Fountain (PC6/PC5, P32).
// ZERO inline functions or templates here so SIMD leaf TUs emit zero
// executable .text COMDAT groups and zero weak FUNC symbols even at -O0.

#include <cstddef>
#include <cstdint>

namespace serval {
namespace v2 {
namespace fountain {

struct KrylovChain {
    // Packed: bits [0..47] = dep_mask, bits [48..53] = start, bits [54..59] = length
    uint64_t desc;
    uint64_t p_theta_inv;  // inverse of monic characteristic poly p(theta) in GF(2^64)
};
static_assert(sizeof(KrylovChain) == 16u, "KrylovChain must be 16 bytes");

// Exact 2,432-byte bounded compiled schedule for h <= 48 matrix pencil (A' + theta B') x = r
// (128 B header + 2*48*8 maps + 2*48*8 upper masks + 48*16 chains).
// Supports arbitrary f in [0, h] (h=48 for BLOCK_PC, h=32 for BLOCK_P32/B32),
// singular B' recursive pivots, and Krylov core.
struct alignas(64) PencilSchedule {
    static constexpr uint32_t kMaxH = 48u;

    // 128-byte header & byte permutation maps
    uint8_t  h_rows;       // original rows (48 for BLOCK_PC, 32 for BLOCK_P32/B32)
    uint8_t  f_cols;       // original unknown cols (0 <= f <= h)
    uint8_t  num_rec;      // recursive singular-B' pivot eliminations (0..f)
    uint8_t  core_dim;     // Krylov core dimension m = f - num_rec
    uint8_t  num_chains;   // cyclic Krylov blocks in core (0..core_dim)
    uint8_t  valid;
    uint16_t total_shifts; // diagnostic shift count (<= 94 for h=48 with pulled-out theta)
    uint8_t  rec_piv_row[kMaxH];   // 48 B: original row index for recursive step k in [0, num_rec)
    uint8_t  core_col_map[kMaxH];  // 48 B: original col index for core unknown j in [0, core_dim)
    uint8_t  header_pad[24];       // 8 + 48 + 48 + 24 = 128 B exact

    // 2 * 48 * 8 = 768 B: unified row & col transformation masks
    uint64_t row_map[kMaxH];
    uint64_t col_map[kMaxH];

    // 2 * 48 * 8 = 768 B: recursive back-substitution masks over remaining cols [0..f-1]
    uint64_t upper_A[kMaxH];
    uint64_t upper_B[kMaxH];

    // 48 * 16 = 768 B: Krylov companion chain descriptors
    KrylovChain chains[kMaxH];
};
static_assert(sizeof(PencilSchedule) == 2432u, "PencilSchedule must be exactly 2,432 bytes");

// Pure-POD view of compiled sparse pivot / residual / heavy-tag plan for whole-strip execution.
// Works identically for BLOCK_PC (h=48, fixed rx_supp stride) and BLOCK_P32 (h=32, variable rx CSR).
struct SparseStripPlan {
    const uint16_t* C;              // [n]: [0..p0-1] pivot cols, [p0..n-1] inactive cols
    const uint16_t* O;              // [M]: [0..p0-1] pivot rows, [p0..M-1] residual rows
    const uint32_t* rx_offsets;     // nullptr -> fixed-stride rx_supp (max_supp_deg); else CSR [pkt_count+1]
    const uint16_t* rx_supp;        // pivot col pre-swapped to last slot of each pivot row!
    const uint32_t* pre_offsets;    // [s + 1]
    const uint16_t* pre_cols;       // pivot col pre-swapped to last slot of each pivot row!
    const uint16_t* piv_cols;       // [rank_r]
    const uint16_t* free_cols;      // [free_f]
    const uint8_t*  tag_coords_3;   // [3 * n] unpacked (r0, r1, r2) bytes (0 DIVs!)
    const uint64_t* Q_top_panels;
    const uint64_t* Q_bot_panels;
    const uint64_t* Y_panels;
    const uint64_t* U_p_panels;
    const uint64_t* R_panels;
    const PencilSchedule* pencil;
    const uint64_t* orig_A;
    const uint64_t* orig_B;
    uint32_t n;
    uint32_t pkt_count;
    uint32_t max_supp_deg;          // 5 or 6 (sentinel 0xFFFF in slot 5 marks deg 5 when max==6)
    uint32_t p0;
    uint32_t u;
    uint32_t q;
    uint32_t rank_r;
    uint32_t free_f;
    uint32_t q_chk;
    uint32_t r_blk;
    uint32_t q_blk;
    uint32_t f_blk;
    uint32_t chk_blk;
    uint32_t m;                     // tag_m
    uint32_t m3_blk;                // (3 * tag_m + 7) / 8
    uint32_t h;                     // 48 (BLOCK_PC) or 32 (BLOCK_P32)
    uint32_t h2_blk;                // (2 * h) / 8 = 12 (BLOCK_PC) or 8 (BLOCK_P32)
    // Optional in-place ordered deg-5 pivot tape (stored inside rx_supp, +0 B RAM!):
    // When piv4_cols != nullptr, rx_supp has been reordered into sequential O[0..M-1] order:
    //   piv4_cols:    4 non-pivot cols per packet pivot in step order (0..p0-1)
    //   res5_cols:    5 cols per packet residual row in m_idx order (0..q-1)
    //   piv_run_lens: [num_piv_runs] consecutive packet-pivot run lengths separated by precode pivots
    const uint16_t* piv4_cols;
    const uint16_t* res5_cols;
    const uint16_t* piv_run_lens;
    uint32_t num_piv_runs;
};

struct V2FountainKernelTable {
    const char* isa_name;

    // Arbitrary-length byte XORs (for tail/copy helpers).
    void (*xor_row)(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept;
    void (*xor_row_copy)(uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t bytes) noexcept;

    // 64-byte aligned fixed-strip primitives (8 x GF(2^64) little-endian words per strip).
    void (*xor_64)(uint8_t* dst64, const uint8_t* src64) noexcept;
    // Returns 0u iff all 64 bytes are zero, and 1u iff any byte is nonzero (exact across all ISAs).
    uint64_t (*or_reduce_64)(const uint8_t* src64) noexcept;

    // In-place 8x8 bit-transpose involution over 8 contiguous 64-byte strips (512 B, 64 B-aligned).
    // Bit j of byte c in output plane s equals bit s of byte c in input row j.
    void (*transpose_8x64)(uint8_t* rows_8x64) noexcept;

    // Fused register-pinned 8x8 binary block-matrix multiply over bit-transposed 64-byte strips.
    // dst_transposed and src_transposed MUST be non-overlapping.
    // gfni_blocks has layout [bi * in_blocks + bj] where byte (7 - r) of gfni_blocks[...] holds
    // the 8-bit mask of input rows contributing to output row r (r in 0..7) within the 8x8 block.
    void (*panel_matvec_64)(uint8_t* dst_transposed,
                            const uint8_t* src_transposed,
                            const uint64_t* gfni_blocks,
                            uint32_t out_blocks,
                            uint32_t in_blocks) noexcept;

    void (*panel_matvec_xor_64)(uint8_t* dst_transposed,
                                const uint8_t* src_transposed,
                                const uint64_t* gfni_blocks,
                                uint32_t out_blocks,
                                uint32_t in_blocks) noexcept;

    // GF(2^64) mod (theta^64 + theta^4 + theta^3 + theta + 1, 0x1B) strip primitives (8 lanes / 64 B).
    void (*gf64_mul_64)(uint8_t* dst64, const uint8_t* src64, uint64_t scalar) noexcept;
    void (*gf64_xt_64)(uint8_t* dst64, const uint8_t* src64) noexcept;
    // dst64 = theta * dst64 ^ src64  (Horner accumulation step)
    void (*gf64_xt_xor_64)(uint8_t* dst64, const uint8_t* src64) noexcept;
    // dst64 ^= theta * src64
    void (*gf64_xor_xt_64)(uint8_t* dst64, const uint8_t* src64) noexcept;

    // ---- Cycle-1 Coarse-Grained SIMD Leaves (0 indirect calls / 0 vzeroupper storms!) ----

    // Batched SipHash-2-4 over count 8-byte LE messages with identical key (k0, k1).
    void (*siphash24_batch)(uint64_t k0,
                            uint64_t k1,
                            const uint64_t* msgs,
                            uint64_t* outs,
                            size_t count) noexcept;

    // Phase-2 symbolic F forward propagation + H_aug residual assembly (vectorized u64 rows).
    // Precondition: F[0 .. n*u_words) and H_aug[0 .. q*row_words) MUST be zero-initialized by caller.
    void (*symbolic_f_and_h)(const SparseStripPlan* plan,
                             uint64_t* F,
                             uint64_t* H_aug,
                             uint32_t u_words,
                             uint32_t row_words) noexcept;

    // Phase-2 M4RI 4-column nibble sweep across all q rows outside [blk_row_start .. blk_row_start + blk_cnt).
    // No-op if q == 0 or blk_cnt == 0.
    void (*m4ri_nibble_sweep)(uint64_t* H_aug,
                              const uint64_t* m4ri_tbl,
                              uint32_t q,
                              uint32_t row_words,
                              uint32_t blk_row_start,
                              uint32_t blk_cnt,
                              const uint32_t blk_cols[4]) noexcept;

    // Whole-strip Krylov pencil solver & full h-row verifier (register-pinned, zero indirect calls).
    bool (*execute_pencil_64)(const PencilSchedule* sched,
                              const uint64_t* orig_A,
                              const uint64_t* orig_B,
                              const uint8_t* rhs_h_x64,
                              uint8_t* out_x_f_x64,
                              uint8_t* scratch64) noexcept;

    // Whole-strip 64-byte sparse/dense/heavy solver (Steps 1..6 in ONE coarse SIMD call!).
    bool (*solve_strip_64)(const SparseStripPlan* plan,
                           const uint8_t* const* input_ptrs,
                           size_t off,
                           size_t strip_len,
                           uint8_t* d_stripe,
                           uint8_t* w_buf,
                           uint8_t* shared_stage,
                           uint8_t* ab_buf) noexcept;

    // Batched sparse XOR packet emission for ONE 64-byte strip (stride = 5 or 6 uint16_t cols per entry;
    // when max_supp_deg == 6, cols[5] == 0xFFFFu marks degree 5).
    // Preconditions: 1 <= strip_len <= 64; output buffers MUST be disjoint from d_stripe and
    // from each other across active dst slots.
    // If dst_ptrs != nullptr: writes dst_ptrs[dst_indices[i]] + off.
    // Else: writes dst_base + dst_indices[i] * dst_stride + off.
    void (*emit_sparse_64)(const uint8_t* d_stripe,
                           const uint16_t* emit_cols,
                           const uint16_t* dst_indices,
                           size_t count,
                           uint32_t max_supp_deg,
                           uint8_t* const* dst_ptrs,
                           uint8_t* dst_base,
                           size_t dst_stride,
                           size_t off,
                           size_t strip_len) noexcept;

    // S-5 Tower GF(2^16) (0x11B, u^2+u+0x20) & GF(2^32) (v^2+v+0x2000) row MAC & scale primitives.
    // Operates strictly on complete little-endian elements: bytes & ~1u (GF16), bytes & ~3u (GF32);
    // trailing partial bytes (< 2 B for GF16, < 4 B for GF32) are left untouched across all ISAs.
    void (*gf16_mul_add)(uint8_t* dst, const uint8_t* src, size_t bytes, uint16_t scalar) noexcept;
    void (*gf16_scale)(uint8_t* dst, size_t bytes, uint16_t scalar) noexcept;
    void (*gf32_mul_add)(uint8_t* dst, const uint8_t* src, size_t bytes, uint32_t scalar) noexcept;
    void (*gf32_scale)(uint8_t* dst, size_t bytes, uint32_t scalar) noexcept;
};

// Leaf getters (defined in separate ISA-isolated TUs).
const V2FountainKernelTable& get_v2_fountain_kernels_scalar() noexcept;

#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && CHEETAH_RATELESS_HAS_X86_SIMD
const V2FountainKernelTable& get_v2_fountain_kernels_avx2_gfni() noexcept;
const V2FountainKernelTable& get_v2_fountain_kernels_avx512_gfni() noexcept;
#endif

// Non-inline dispatcher (defined in v2_fountain_kernels_scalar.cpp).
// isa_id uses SERVAL_ISA_* (0..7) or UINT32_MAX (SERVAL_V2_ISA_AUTO).
// Returns nullptr if requested ISA is invalid or unsupported on this host.
const V2FountainKernelTable* select_v2_fountain_kernels(uint32_t isa_id) noexcept;

}  // namespace fountain
}  // namespace v2
}  // namespace serval
