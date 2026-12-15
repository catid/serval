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

// 96-bit heavy tag split into low 48 bits (A) and high 48 bits (B).
struct Tag96 {
    uint64_t a;  // low 48 bits (coeff 1)
    uint64_t b;  // high 48 bits (coeff theta)
};
static_assert(sizeof(Tag96) == 16u && alignof(Tag96) == alignof(uint64_t),
              "Tag96 must be 16 bytes with natural uint64_t alignment");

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

// Stack-resident pre-packed 8x8 GFNI panel matrices for execute_pencil_64 (h <= 48 -> <= 6x6 blocks).
// Kept outside PencilSchedule so sizeof(PencilSchedule) remains 2,432 B and workspace RAM is +0 B!
struct alignas(64) PencilGfniPanels {
    uint64_t L_panels[36];  // m_blk x h_blk: row_map[num_rec .. num_rec+m-1]
    uint64_t W_panels[36];  // f_blk x m_blk: col_map[num_rec .. num_rec+m-1] placed in final 0..f-1 row order
    uint64_t A_panels[36];  // h_blk x f_blk: orig_A[0 .. h-1]
    uint64_t B_panels[36];  // h_blk x f_blk: orig_B[0 .. h-1]
    uint8_t  h_blk;
    uint8_t  m_blk;
    uint8_t  f_blk;
    uint8_t  valid;
    uint32_t pad;
};

struct P32ForestEdge {
    uint16_t child;
    uint16_t parent;
    uint16_t col;
};

struct P32EncodeStripPlan {
    const uint16_t* L;
    const uint16_t* P0;
    const uint64_t* G_inv_gfni;
    const uint64_t* PQT_gfni;
    const uint64_t* U_D_gfni;
    const PencilSchedule* enc_pencil;
    const PencilGfniPanels* pencil_panels;
    const uint64_t* orig_A;
    const uint64_t* orig_B;
    const uint32_t* non_c_off;
    const uint16_t* non_c_cols;
    const uint8_t*  root_num;
    const uint16_t* D_cols;
    const uint64_t* M_inv;
    const uint32_t* d_col_adj_off;
    const uint16_t* d_col_adj_rows;
    const P32ForestEdge* order;
    uint32_t k;
    uint32_t s;
    uint32_t n;
    uint32_t q_ungrounded;
    uint32_t order_len;
};

struct P32DecodeStripPlan {
    const uint32_t* pkt_ids;
    const uint16_t* rep_supp;        // [pkt_count * max_supp_deg]: repair cols, or [0]=(comb<<8)|gmask for sys
    const uint16_t* out_to_slot;     // [k]: pkt row index for surviving sys
    const uint32_t* pre_off;         // [s + 1]
    const uint16_t* pre_cols;        // [pre_nnz]
    const uint16_t* L;               // [k]
    const uint16_t* P0;              // [k]
    const uint64_t* xi_words;        // [(k+31+63)/64 + 1]
    const uint16_t* C;               // [n]
    const uint16_t* O;               // [M]
    const uint16_t* piv_cols;        // [rank_r]
    const uint16_t* free_cols;       // [free_f]
    const uint8_t*  tag_coords;      // [tag_dim * n] (2*n if dim==2, 3*n if dim==3)
    const uint64_t* Q_top_panels;
    const uint64_t* Q_bot_panels;
    const uint64_t* Y_panels;
    const uint64_t* U_p_panels;
    const uint64_t* R_panels;
    const PencilSchedule* pencil;
    const PencilGfniPanels* pencil_panels;
    const uint64_t* orig_A;
    const uint64_t* orig_B;
    const uint64_t* opt_is_p0_col;   // non-null iff w_buf == nullptr (compact streamed mode)
    const uint16_t* sys_leaf_pool;   // nullable; pre-flattened deduplicated L leaves for sys rows (p[3]=0x8000|cnt, p[4]=off);
                                     // in compact streamed mode (w_buf == nullptr), residual-row entries are pre-filtered against opt_is_p0_col!
    uint32_t k;
    uint32_t n;
    uint32_t J;
    uint32_t pkt_count;
    uint32_t num_surv_sys;
    uint32_t max_supp_deg;
    uint32_t tag_dim;
    uint32_t tag_m;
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
    uint32_t m3_blk;
    size_t   shared_stage_bytes;
};

struct P32EmitSysPlan {
    const uint16_t* L;
    const uint16_t* P0;
    const uint8_t*  G_blocks;        // [k] raw row bytes
    const uint64_t* xi_words;
    const uint64_t* opt_pqt_gfni;    // nullable; when non-null, precomputed [(k/8)*4] PQT GFNI panels
    const uint8_t*  sys_present;     // [k/8]
    const uint16_t* out_to_slot;     // [k]
    uint32_t k;
    uint32_t J;
};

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
    // Cycle-2 extensions:
    const PencilGfniPanels* pencil_panels;  // nullable; prepacked 8x8 GFNI pencil panels
    uint8_t reindexed_d_stripe;             // 1 => d_stripe indexed in [0..p0-1, p0..p0+r-1, p0+r..n-1] & tag_coords_3 in step order
    uint8_t pad_plan[7];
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
    // Preconditions: F[0 .. n*u_words) MUST be zero-initialized on pivot columns C[0..p0-1] and
    // identity-initialized on inactive columns F[C[p0 + i]] = e_i (i in 0..u-1); H_aug[0 .. q*row_words)
    // MUST be zero-initialized by caller (this kernel sets the right-hand I_q identity bits).
    // F and H_aug MUST NOT overlap.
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
    // Preconditions: 1 <= strip_len <= 64; d_stripe, w_buf, shared_stage, ab_buf MUST be 64B-aligned
    // and mutually non-overlapping (and disjoint from input_ptrs payloads).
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

    // ---- Cycle-2 Coarse-Grained SIMD Leaves (PC, P32, S-5) ----

    // Batched SipHash-2-4 over consecutive counters [ctr_start .. ctr_start + count - 1].
    void (*siphash24_counter_batch)(uint64_t k0,
                                    uint64_t k1,
                                    uint64_t ctr_start,
                                    uint64_t* outs,
                                    size_t count) noexcept;

    // Fused SIMD retry-0 PC6/PC5 support sampler (writes out_supp; appends any Lemire-rejected
    // packet indices into out_reject_indices[0..*out_reject_count-1], capacity >= count).
    void (*sample_pc_support_retry0)(uint64_t sup_k0,
                                     uint64_t sup_k1,
                                     uint32_t k,
                                     uint32_t a,
                                     uint32_t p,
                                     uint32_t draw_w,
                                     uint32_t max_supp_deg,
                                     const uint32_t* pkt_ids,
                                     uint32_t id_base,
                                     size_t count,
                                     uint16_t* out_supp,
                                     uint32_t* out_reject_indices,
                                     size_t* out_reject_count) noexcept;

    // Whole-matrix M4RI RREF over [H | I_q] (block width dynamically clamped to 1..6 bits based on
    // tbl_max_entries; fails closed returning 0 if q == 0, u == 0, tbl_max_entries < 2, or m4ri_tbl == nullptr).
    // Preconditions: is_piv[0..u-1] MUST be zero-initialized by caller; H_aug and m4ri_tbl MUST NOT overlap.
    // Returns binary rank_r; populates is_piv[0..u-1] and piv_cols[0..rank_r-1].
    uint32_t (*m4ri_rref)(uint64_t* H_aug,
                          uint64_t* m4ri_tbl,
                          uint32_t tbl_max_entries,
                          uint8_t* is_piv,
                          uint16_t* piv_cols,
                          uint32_t q,
                          uint32_t u,
                          uint32_t row_words) noexcept;

    // Phase-3B heavy tag initialization + reverse pivot propagation over typed 128-bit Tag96 arrays.
    // Precondition: tag_R (3*m entries) and TT (n entries) MUST NOT overlap.
    void (*reverse_tag_prop_96)(const SparseStripPlan* plan,
                                const Tag96* tag_R,
                                Tag96* TT) noexcept;

    // GFNI panel-accelerated Krylov pencil executor (falls back to execute_pencil_64 if panels == nullptr).
    bool (*execute_pencil_64_panels)(const PencilSchedule* sched,
                                     const PencilGfniPanels* panels,
                                     const uint64_t* orig_A,
                                     const uint64_t* orig_B,
                                     const uint8_t* rhs_h_x64,
                                     uint8_t* out_x_f_x64,
                                     uint8_t* scratch64) noexcept;

    // P32 coarse-grained SIMD leaves (zero indirect calls in hot decode/encode loops!).
    // p32_symbolic_f_and_h runs BEFORE sys_leaf_pool packing (reads gmask from rep_supp[row][0] & 0xFF);
    // caller MUST initialize F[0..n*sw) with identity bits on slab columns [w0*64..(w0+sw)*64) (zero elsewhere)
    // and zero H_aug[0..q*row_words) (F and H_aug non-overlapping).
    void (*p32_symbolic_f_and_h)(const P32DecodeStripPlan* plan,
                                 uint64_t* F,
                                 uint64_t* H_aug,
                                 uint32_t w0,
                                 uint32_t sw,
                                 uint32_t u_words,
                                 uint32_t row_words) noexcept;

    bool (*p32_encode_strip_64)(const P32EncodeStripPlan* plan,
                                const uint8_t* const* src_ptrs,
                                size_t off,
                                size_t strip_len,
                                uint8_t* d_stripe,
                                uint8_t* B_stripe,
                                uint8_t* scratch16k) noexcept;

    // Preconditions: 1 <= strip_len <= 64; d_stripe, w_buf (nullable for compact_w), shared_stage,
    // ab_buf MUST be 64B-aligned and non-overlapping. Fails closed (returns false) if
    // plan->num_surv_sys > 0 && plan->shared_stage_bytes < 8192 (required for Z_J 8 KiB LUT).
    bool (*p32_solve_strip_64)(const P32DecodeStripPlan* plan,
                               const uint8_t* const* input_ptrs,
                               size_t off,
                               size_t strip_len,
                               uint8_t* d_stripe,
                               uint8_t* w_buf,
                               uint8_t* shared_stage,
                               uint8_t* ab_buf) noexcept;

    void (*p32_emit_sys_64)(const P32EmitSysPlan* plan,
                            const uint8_t* d_stripe,
                            bool borrow,
                            uint8_t* const* pkt_slots,
                            uint8_t* staging_base,
                            size_t stage_stride,
                            size_t off,
                            size_t strip_len,
                            uint8_t* ab_buf) noexcept;

    // S-5 batched multi-destination Cauchy accumulation over one strip [off .. off + strip_len).
    void (*gf16_cauchy_accum)(uint8_t* const* dst_ptrs,
                              size_t dst_count,
                              const uint8_t* const* src_ptrs,
                              size_t src_count,
                              const uint16_t* coeffs,
                              size_t coeff_stride,
                              size_t off,
                              size_t strip_len,
                              bool zero_dst) noexcept;

    void (*gf32_cauchy_accum)(uint8_t* const* dst_ptrs,
                              size_t dst_count,
                              const uint8_t* const* src_ptrs,
                              size_t src_count,
                              const uint32_t* coeffs,
                              size_t coeff_stride,
                              size_t off,
                              size_t strip_len,
                              bool zero_dst) noexcept;

    // S-5 B32_HEAVY batched 64-bit dense tag accumulation (32 A + 32 B checks) for one strip.
    // rhs_a and rhs_b are 2,048 B (32 x 64 B) opaque accumulators between zero_first and finalize_xt.
    void (*b32_dense_accum_64)(uint8_t* rhs_a,
                               uint8_t* rhs_b,
                               const uint64_t* tags,
                               const uint8_t* const* ptrs,
                               size_t count,
                               size_t off,
                               size_t strip_len,
                               bool zero_first,
                               bool finalize_xt) noexcept;

    // Multi-source row XOR accumulation: dst[0..bytes) = (zero_dst ? 0 : dst) ^ XOR_i srcs[i].
    void (*xor_many_rows)(uint8_t* dst,
                          const uint8_t* const* srcs,
                          size_t src_count,
                          size_t bytes,
                          bool zero_dst) noexcept;
};

// Leaf getters (defined in separate ISA-isolated TUs).
const V2FountainKernelTable& get_v2_fountain_kernels_scalar() noexcept;

#if defined(CHEETAH_RATELESS_HAS_X86_SIMD) && CHEETAH_RATELESS_HAS_X86_SIMD
const V2FountainKernelTable& get_v2_fountain_kernels_avx2() noexcept;
const V2FountainKernelTable& get_v2_fountain_kernels_avx2_gfni() noexcept;
const V2FountainKernelTable& get_v2_fountain_kernels_avx512() noexcept;
const V2FountainKernelTable& get_v2_fountain_kernels_avx512_gfni() noexcept;
#endif

// Non-inline dispatcher (defined in v2_fountain_kernels_scalar.cpp).
// isa_id uses SERVAL_ISA_* (0..7) or UINT32_MAX (SERVAL_V2_ISA_AUTO).
// Returns nullptr if requested ISA is invalid or unsupported on this host.
const V2FountainKernelTable* select_v2_fountain_kernels(uint32_t isa_id) noexcept;

}  // namespace fountain
}  // namespace v2
}  // namespace serval
