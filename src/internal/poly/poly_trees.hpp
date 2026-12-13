#pragma once

// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Novel-Basis (X_bar_k) Polynomial Arithmetic, Binary Subproduct Trees,
// O(k log^2 k) Multipoint Evaluation & Derivative, Mode 1 Swap-Ratio Locator
// Synthesis, Regime C Frequency-Cached Payload Subproduct Merge, and Mode 2
// O(E log^2 E) Closed-Form Cauchy Burst Weights over GF(2^8), GF(2^16), GF(2^32).
//
// Compiled strictly at baseline ISA with -fno-exceptions -fno-rtti.
// Zero hot-path heap allocations: all dynamic scratch is carved from Workspace&.

#include <cstddef>
#include <cstdint>

#include "cheetah_rateless/tower.hpp"
#include "cheetah_rateless/types.hpp"
#include "cheetah_rateless/workspace.hpp"
#include "kernels/kernels.hpp"

namespace serval::poly {

// ============================================================================
// 1. Scalar Novel-Basis Polynomial Primitives (All 3 Tiers)
//    Polynomial c[0..len-1] represents P(x) = sum_{k=0}^{len-1} c[k] * X_bar_k(x),
//    where X_bar_k(x) = prod_{j : (k >> j) & 1} s_j(x) (monic, deg == k).
// ============================================================================

// In-place scalar LCH-FFT / IFFT on 2^log_n elements at field shift `shift`.
void lch_fft_scalar_gf8(uint8_t* buf, uint32_t size, uint8_t shift) noexcept;
void lch_ifft_scalar_gf8(uint8_t* buf, uint32_t size, uint8_t shift) noexcept;

void lch_fft_scalar_gf16(uint16_t* buf, uint32_t size, uint16_t shift) noexcept;
void lch_ifft_scalar_gf16(uint16_t* buf, uint32_t size, uint16_t shift) noexcept;

void lch_fft_scalar_gf32(uint32_t* buf, uint32_t size, uint32_t shift) noexcept;
void lch_ifft_scalar_gf32(uint32_t* buf, uint32_t size, uint32_t shift) noexcept;

// Evaluate a novel-basis polynomial with GF(2^16) coefficients `in_poly16[0..size-1]`
// on the GF(2^32) coset `shift ^ V_q` (`size = 2^q`), writing results to `out32[0..size-1]`.
// Top stages stay strictly inside GF(2^8)/GF(2^16) until the first Tier-32 stage (Theorem 1.0).
void lch_fft_scalar_gf32_from_gf16(const uint16_t* in_poly16,
                                   uint32_t* out32,
                                   uint32_t size,
                                   uint32_t shift) noexcept;

// Zero-multiply in-place novel-basis formal derivative supporting ANY `len`
// (including non-power-of-two `len = T + 1`, where R'[0] ^= R[T] and R'[T] = 0).
void deriv_novel_scalar_gf8(uint8_t* poly, size_t len) noexcept;
void deriv_novel_scalar_gf16(uint16_t* poly, size_t len) noexcept;
void deriv_novel_scalar_gf32(uint32_t* poly, size_t len) noexcept;

// Exact O(len) single-point evaluation of a novel-basis polynomial (0 heap/ws allocs).
[[nodiscard]] uint8_t eval_novel_single_gf8(const uint8_t* poly, size_t len, uint8_t x) noexcept;
[[nodiscard]] uint16_t eval_novel_single_gf16(const uint16_t* poly, size_t len, uint16_t x) noexcept;
[[nodiscard]] uint32_t eval_novel_single_gf32(const uint32_t* poly, size_t len, uint32_t x) noexcept;

// Pure-XOR in-place basis conversion between novel basis X_bar_k(x) and monomial basis x^k
// on a power-of-two length `pow2_n` (0 field multiplications, 0 scratch).
void novel_to_monomial_gf8(uint8_t* coeffs, size_t pow2_n) noexcept;
void monomial_to_novel_gf8(uint8_t* coeffs, size_t pow2_n) noexcept;

void novel_to_monomial_gf16(uint16_t* coeffs, size_t pow2_n) noexcept;
void monomial_to_novel_gf16(uint16_t* coeffs, size_t pow2_n) noexcept;

void novel_to_monomial_gf32(uint32_t* coeffs, size_t pow2_n) noexcept;
void monomial_to_novel_gf32(uint32_t* coeffs, size_t pow2_n) noexcept;

// Fold an arbitrary-length novel-basis polynomial `poly[0..len-1]` onto coset
// `shift ^ V_{coset_log_n}` of size N = 2^coset_log_n into `out_coset[0..N-1]`
// so `lch_fft_scalar(out_coset, N, shift)[i] == poly(shift ^ omega_i)`.
// Handles `len == N + 1` (e.g. monic degree-T locator on block blk >= 1) and any `len > N`.
void fold_poly_to_coset_gf8(const uint8_t* poly,
                            size_t len,
                            uint32_t coset_log_n,
                            uint8_t shift,
                            uint8_t* out_coset) noexcept;
void fold_poly_to_coset_gf16(const uint16_t* poly,
                             size_t len,
                             uint32_t coset_log_n,
                             uint16_t shift,
                             uint16_t* out_coset) noexcept;
void fold_poly_to_coset_gf32(const uint32_t* poly,
                             size_t len,
                             uint32_t coset_log_n,
                             uint32_t shift,
                             uint32_t* out_coset) noexcept;

// General novel-basis polynomial multiplication:
//   out[0 .. len_a + len_b - 2] = a * b (requires len_a >= 1, len_b >= 1, and non-null a/b/out;
//   returns false on empty/null inputs, overflow, or insufficient workspace).
bool poly_mul_novel_gf8(const uint8_t* a, size_t len_a,
                        const uint8_t* b, size_t len_b,
                        uint8_t* out, Workspace& ws) noexcept;
bool poly_mul_novel_gf16(const uint16_t* a, size_t len_a,
                         const uint16_t* b, size_t len_b,
                         uint16_t* out, Workspace& ws) noexcept;
bool poly_mul_novel_gf32(const uint32_t* a, size_t len_a,
                         const uint32_t* b, size_t len_b,
                         uint32_t* out, Workspace& ws) noexcept;

// Monic novel-basis multiplication (a has length deg_a+1 with a[deg_a]==1,
// b has length deg_b+1 with b[deg_b]==1; out has length deg_a+deg_b+1 with out[deg_a+deg_b]==1).
// Exploits size = next_pow2(deg_a + deg_b) FFT so deg_a + deg_b == 2^q needs no 2^(q+1) grid!
bool poly_mul_monic_novel_gf8(const uint8_t* a, size_t deg_a,
                              const uint8_t* b, size_t deg_b,
                              uint8_t* out, Workspace& ws) noexcept;
bool poly_mul_monic_novel_gf16(const uint16_t* a, size_t deg_a,
                               const uint16_t* b, size_t deg_b,
                               uint16_t* out, Workspace& ws) noexcept;
bool poly_mul_monic_novel_gf32(const uint32_t* a, size_t deg_a,
                               const uint32_t* b, size_t deg_b,
                               uint32_t* out, Workspace& ws) noexcept;

// Exact novel-basis polynomial remainder: rem_out[0..deg_m-1] = a(x) mod m(x),
// where m is monic of degree `deg_m` (length deg_m + 1, m[deg_m] == 1).
bool poly_rem_novel_gf8(const uint8_t* a, size_t len_a,
                        const uint8_t* m, size_t deg_m,
                        uint8_t* rem_out, Workspace& ws) noexcept;
bool poly_rem_novel_gf16(const uint16_t* a, size_t len_a,
                         const uint16_t* m, size_t deg_m,
                         uint16_t* rem_out, Workspace& ws) noexcept;
bool poly_rem_novel_gf32(const uint32_t* a, size_t len_a,
                         const uint32_t* m, size_t deg_m,
                         uint32_t* rem_out, Workspace& ws) noexcept;

// ============================================================================
// 2. Binary Subproduct Trees, Multipoint Evaluation & Derivative at Roots
//    All tree storage is carved from `Workspace&` (zero heap allocations).
// ============================================================================

template <typename T>
struct SubproductTree {
    static constexpr uint32_t kNoChild = 0xFFFFFFFFu;

    uint32_t num_roots = 0u;
    uint32_t num_nodes = 0u;
    const T* roots = nullptr;          // [num_roots] field elements x_0 .. x_{num_roots-1}
    uint32_t* node_begin = nullptr;    // [num_nodes] inclusive root index start
    uint32_t* node_end = nullptr;      // [num_nodes] exclusive root index end
    uint32_t* left_child = nullptr;    // [num_nodes] left child node index or kNoChild
    uint32_t* right_child = nullptr;   // [num_nodes] right child node index or kNoChild
    size_t* poly_offset = nullptr;     // [num_nodes] offset into `poly_pool`
    T* poly_pool = nullptr;            // concatenated monic novel-basis polys

    [[nodiscard]] bool valid() const noexcept {
        return num_nodes > 0u &&
               (num_roots == 0u || roots != nullptr) &&
               node_begin != nullptr &&
               node_end != nullptr &&
               left_child != nullptr &&
               right_child != nullptr &&
               poly_offset != nullptr &&
               poly_pool != nullptr;
    }
    [[nodiscard]] const T* root_poly() const noexcept { return poly_pool + poly_offset[0]; }
    [[nodiscard]] size_t root_poly_len() const noexcept { return static_cast<size_t>(num_roots) + 1u; }
    [[nodiscard]] const T* node_poly(uint32_t u) const noexcept { return poly_pool + poly_offset[u]; }
    [[nodiscard]] uint32_t node_deg(uint32_t u) const noexcept { return node_end[u] - node_begin[u]; }
};

// Conservative upper bound on Workspace bytes needed to build a SubproductTree
// (including temporary build scratch and multipoint evaluation for polynomials of
// effective length <= num_roots + 1; use `multipoint_eval_workspace_bytes` for longer inputs).
[[nodiscard]] size_t subproduct_tree_workspace_bytes(Tier tier, uint32_t num_roots) noexcept;

// Conservative upper bound on Workspace bytes needed for `eval_multipoint_with_tree_gf*`
// or one-shot `eval_multipoint_gf*` with arbitrary `poly_len` (including long-polynomial
// remainder scratch and optional tree construction).
// Precondition: the tree is a balanced midpoint tree produced by `build_subproduct_tree_*`
// (custom skewed shapes may need more scratch). Returns 0 when the dimensions guarantee
// zero-workspace direct evaluation (num_roots <= 16 or poly_len <= 16); callers that build a tree
// explicitly size it separately with `subproduct_tree_workspace_bytes()`.
[[nodiscard]] size_t multipoint_eval_workspace_bytes(Tier tier,
                                                     uint32_t num_roots,
                                                     size_t poly_len) noexcept;

// Workspace bound for one-shot `eval_multipoint_gf*` (tree construction included). Returns 0
// whenever the one-shot entry point evaluates on the stack only: num_evals <= 24, effective
// poly_len <= 24, or GF(2^8) (256-point stack FFT); otherwise equals
// `multipoint_eval_workspace_bytes(tier, num_evals, poly_len)`.
[[nodiscard]] size_t multipoint_eval_one_shot_workspace_bytes(Tier tier,
                                                              uint32_t num_evals,
                                                              size_t poly_len) noexcept;

// Build binary subproduct tree for monic P(x) = prod_{i=0}^{num_roots-1} (x ^ root_elems[i]).
// The returned `out_tree` points into `ws` (stays valid until `ws` is rewound).
bool build_subproduct_tree_gf8(const uint8_t* root_elems,
                               uint32_t num_roots,
                               SubproductTree<uint8_t>& out_tree,
                               Workspace& ws) noexcept;
bool build_subproduct_tree_gf16(const uint16_t* root_elems,
                                uint32_t num_roots,
                                SubproductTree<uint16_t>& out_tree,
                                Workspace& ws) noexcept;
bool build_subproduct_tree_gf32(const uint32_t* root_elems,
                                uint32_t num_roots,
                                SubproductTree<uint32_t>& out_tree,
                                Workspace& ws) noexcept;

// Convenience builders taking W_24 domain indices `coords[0..num_roots-1]` (mapped via omega_i).
bool build_subproduct_tree_coords_gf8(const uint32_t* coords,
                                      uint32_t num_roots,
                                      SubproductTree<uint8_t>& out_tree,
                                      Workspace& ws) noexcept;
bool build_subproduct_tree_coords_gf16(const uint32_t* coords,
                                       uint32_t num_roots,
                                       SubproductTree<uint16_t>& out_tree,
                                       Workspace& ws) noexcept;
bool build_subproduct_tree_coords_gf32(const uint32_t* coords,
                                       uint32_t num_roots,
                                       SubproductTree<uint32_t>& out_tree,
                                       Workspace& ws) noexcept;

// O(k log^2 k) multipoint evaluation of `poly[0..poly_len-1]` at all `tree.num_roots` points
// when the effective input length L (poly_len capped at |GF(2^b)|, trailing zeros trimmed) is
// O(k), plus an O(min(poly_len, |GF(2^b)|)) trailing-zero trimming scan (paid even when L == 1). Longer inputs first reduce modulo the degree-k root polynomial; products whose transform
// exceeds the field FFT limit F (256 / 65536 / 2^24 for GF8 / GF16 / GF32) are block-split into
// size-F convolutions visiting up to O((L / F)^2) block pairs, each costing O(F log F).
// `out_vals` may alias or overlap `poly` (any offset). It must not overlap the tree's backing
// `poly_pool` / node metadata. Exact aliasing or shifted overlap with `tree.roots` is supported on
// every path (the general path stages outputs in `ws` when shifted overlap is detected).
// Coefficients at indices >= |GF(2^b)| are ignored (they multiply s_b(x) == 0 on GF(2^b)).
bool eval_multipoint_with_tree_gf8(const uint8_t* poly,
                                   size_t poly_len,
                                   const SubproductTree<uint8_t>& tree,
                                   uint8_t* out_vals,
                                   Workspace& ws) noexcept;
bool eval_multipoint_with_tree_gf16(const uint16_t* poly,
                                    size_t poly_len,
                                    const SubproductTree<uint16_t>& tree,
                                    uint16_t* out_vals,
                                    Workspace& ws) noexcept;
bool eval_multipoint_with_tree_gf32(const uint32_t* poly,
                                    size_t poly_len,
                                    const SubproductTree<uint32_t>& tree,
                                    uint32_t* out_vals,
                                    Workspace& ws) noexcept;

// One-shot multipoint evaluation of `poly[0..poly_len-1]` at `eval_elems[0..num_evals-1]`.
// `out_vals` may alias or overlap `poly` and/or `eval_elems` at any offset (points are copied
// into the workspace-backed tree before any output write on the general path).
// Size `ws` with `multipoint_eval_one_shot_workspace_bytes(tier, num_evals, poly_len)`.
bool eval_multipoint_gf8(const uint8_t* poly,
                         size_t poly_len,
                         const uint8_t* eval_elems,
                         uint32_t num_evals,
                         uint8_t* out_vals,
                         Workspace& ws) noexcept;
bool eval_multipoint_gf16(const uint16_t* poly,
                          size_t poly_len,
                          const uint16_t* eval_elems,
                          uint32_t num_evals,
                          uint16_t* out_vals,
                          Workspace& ws) noexcept;
bool eval_multipoint_gf32(const uint32_t* poly,
                          size_t poly_len,
                          const uint32_t* eval_elems,
                          uint32_t num_evals,
                          uint32_t* out_vals,
                          Workspace& ws) noexcept;

// O(k log^2 k) formal derivative evaluation P'(x_i) at all roots x_i in `tree`.
bool eval_derivative_at_roots_gf8(const SubproductTree<uint8_t>& tree,
                                  uint8_t* out_deriv_vals,
                                  Workspace& ws) noexcept;
bool eval_derivative_at_roots_gf16(const SubproductTree<uint16_t>& tree,
                                   uint16_t* out_deriv_vals,
                                   Workspace& ws) noexcept;
bool eval_derivative_at_roots_gf32(const SubproductTree<uint32_t>& tree,
                                   uint32_t* out_deriv_vals,
                                   Workspace& ws) noexcept;

// ============================================================================
// 3. Mode 1 Swap-Ratio Locator Synthesis (locators.cpp)
//    Given T = 2^t >= K, lost_sys L_0 subset [0, K) (|L_0| = e_0), and
//    repair_coords R_set (|R_set| = e_0, all coord >= T):
//      L(x) = prod_{l in L_0} (x ^ omega_l)
//      R(x) = prod_{r in R_set} (x ^ omega_r)
//    Computes:
//      - L_sys[m]      = L(omega_m)  for m not in L_0 (m in [0, T))
//                      = L'(omega_l) for l in L_0
//      - L_rep[i]      = L(omega_{repair_coords[i]})  for i in [0, e_0)
//      - R_sys[m]      = R(omega_m)                   for m in [0, T)
//      - R_deriv_rep[i]= R'(omega_{repair_coords[i]}) for i in [0, e_0)
//    Automatically dispatches FWHT mod 255 / 65535 (Tier 1 & 2, 1-2 blocks)
//    vs Novel-Basis Subproduct Tree (multi-block / scattered / Tier 3).
// ============================================================================

template <typename T>
struct SwapRatioLocators {
    uint32_t T_domain = 0u;
    uint32_t e0 = 0u;
    T* L_sys = nullptr;        // [T_domain]: L(omega_m) on S_0 & shortened, L'(omega_l) on L_0
    T* L_rep = nullptr;        // [e0]:       L(omega_{repair_coords[i]})
    T* R_sys = nullptr;        // [T_domain]: R(omega_m) on all [0, T_domain)
    T* R_deriv_rep = nullptr;  // [e0]:       R'(omega_{repair_coords[i]})
};

[[nodiscard]] size_t swap_ratio_locators_workspace_bytes(Tier tier,
                                                         uint32_t T_domain,
                                                         uint32_t e0) noexcept;

// Optional `out_r_tree` (default nullptr): when non-null AND the multi-block
// SubproductTree path executes, exports the constructed repair SubproductTree
// (backed by `ws`, leaf_deg <= SparsePayloadTree::kMaxLeaf) for pure-sparse Regime C
// reuse via `build_sparse_payload_tree_from_tree_gf*`. Remains `!valid()` whenever
// the direct / 1A / 1B / 1C fastpaths handle the call (or on error).
bool compute_swap_ratio_locators_gf8(uint32_t T_domain,
                                     const uint32_t* lost_sys,
                                     const uint32_t* repair_coords,
                                     uint32_t e0,
                                     SwapRatioLocators<uint8_t>& out,
                                     Workspace& ws,
                                     SubproductTree<uint8_t>* out_r_tree = nullptr) noexcept;

bool compute_swap_ratio_locators_gf16(uint32_t T_domain,
                                      const uint32_t* lost_sys,
                                      const uint32_t* repair_coords,
                                      uint32_t e0,
                                      SwapRatioLocators<uint16_t>& out,
                                      Workspace& ws,
                                      SubproductTree<uint16_t>* out_r_tree = nullptr) noexcept;

bool compute_swap_ratio_locators_gf32(uint32_t T_domain,
                                      const uint32_t* lost_sys,
                                      const uint32_t* repair_coords,
                                      uint32_t e0,
                                      SwapRatioLocators<uint32_t>& out,
                                      Workspace& ws,
                                      SubproductTree<uint32_t>* out_r_tree = nullptr) noexcept;

// ============================================================================
// 4. Mode 1 Regime C: Frequency-Cached Payload Subproduct Merge
//    Given k_s sparse repair coordinates r_0 .. r_{k_s - 1} and weighted payload
//    rows w_i, computes:
//      A_sp(x) = prod_{i=0}^{k_s - 1} (x ^ omega_{r_i})             (deg = k_s)
//      N_sp(x) = sum_{i=0}^{k_s - 1} w_i * A_sp(x) / (x ^ omega_{r_i}) (deg < k_s)
//    so that sum_i w_i / (x ^ omega_{r_i}) == N_sp(x) / A_sp(x).
//
//    Two-phase design for 64-core scalability:
//      Phase A (once per decode): `build_sparse_payload_tree_gf*` computes the
//        scalar subproduct tree AND caches all internal-node LCH-FFT frequency
//        vectors A_L_freq / A_R_freq (read-only across all worker threads!).
//      Phase B (parallel per byte slab): `merge_sparse_payload_slab_gf*` runs
//        the O(k_s log^2 k_s) payload FFT merge over [byte_begin, byte_end)
//        using `const kernels::KernelTable* kt` (nullptr falls back to scalar).
// ============================================================================

template <typename T>
struct SparsePayloadTree {
    static constexpr uint32_t kMaxLeaf = 8u;

    SubproductTree<T> scalar_tree{};
    // For each internal node u (left_child[u] != kNoChild), let S = next_pow2(node_deg(u)):
    //   freq_left_offset[u]  -> S scalars: FFT(A_left,  S, shift = 0)
    //   freq_right_offset[u] -> S scalars: FFT(A_right, S, shift = 0)
    size_t* freq_left_offset = nullptr;
    size_t* freq_right_offset = nullptr;
    uint32_t* node_fft_size = nullptr;
    T* freq_pool = nullptr;
    // For each leaf node u with 2 <= d <= kMaxLeaf:
    //   leaf_mat_offset[u] -> (d - 1) * d scalars in row-major order:
    //   mat[j * d + k] = [X_bar_j] (A_u(x) / (x ^ r_{lo + k})) for j in [0, d-1), k in [0, d).
    //   (Top row j == d - 1 is identically 1 because each quotient polynomial is monic.)
    size_t* leaf_mat_offset = nullptr;
    T* leaf_mat_pool = nullptr;
    bool has_multi_leaf = false;
    // True only when at least one absorbed R4 child polynomial in `scalar_tree.poly_pool` was
    // omitted (fused builders leave this false when no R4 supernodes exist). Omitted absorbed R4
    // child polynomials skip materializing [1..deg-1] and stamp the unambiguous 64-bit magic
    // sentinel pair (0x4F4D4954u, 0x52344F4Du) at (poly[0], poly[deg]) (never 0u or 1u, keeping
    // zeroed/tampered non-monic nodes rejected), while root and non-absorbed polynomials remain
    // monic materialized. Consumers handle omission const-safely without mutating `tree`:
    //   - `eval_deriv_and_cross_with_sparse_tree_gf32` fast path uses cached `fl`/`fr`/`b0..b3`
    //     directly without reading omitted child polynomials; its Bostan fallback recovers
    //     absorbed children from cached `fl`/`fr`.
    //   - Generic `SubproductTree` consumers (`eval_multipoint_with_tree_gf32`,
    //     `eval_derivative_at_roots_gf32`) detect the sentinel and lazily reconstruct omitted
    //     children from materialized grandchildren.
    //   - `build_sparse_payload_tree_from_tree_gf32` validates the sentinel and computes
    //     frequency caches directly from materialized grandchildren.
    bool absorbed_r4_polys_omitted = false;
    // Builder-recorded pool element counts (bounds every cached offset dereference).
    size_t freq_pool_elems = 0u;
    size_t leaf_mat_pool_elems = 0u;

    // Bounds-checked cached frequency vector [off, off + S) (nullptr if outside freq_pool).
    [[nodiscard]] const T* checked_freq(size_t off, uint32_t S) const noexcept {
        if (freq_pool == nullptr || off > freq_pool_elems ||
            static_cast<size_t>(S) > freq_pool_elems - off) {
            return nullptr;
        }
        return freq_pool + off;
    }
    // Bounds-checked (count - 1) x count leaf matrix for node `u` (nullptr if outside leaf_mat_pool).
    [[nodiscard]] const T* checked_leaf_mat(uint32_t u, uint32_t count) const noexcept {
        if (leaf_mat_pool == nullptr || leaf_mat_offset == nullptr || u >= scalar_tree.num_nodes ||
            count < 2u || count > kMaxLeaf) {
            return nullptr;
        }
        const size_t need = static_cast<size_t>(count) * static_cast<size_t>(count - 1u);
        const size_t off = leaf_mat_offset[u];
        if (off > leaf_mat_pool_elems || need > leaf_mat_pool_elems - off) {
            return nullptr;
        }
        return leaf_mat_pool + off;
    }

    [[nodiscard]] bool valid() const noexcept {
        if (!scalar_tree.valid()) {
            return false;
        }
        if (scalar_tree.node_begin[0] != 0u || scalar_tree.node_end[0] != scalar_tree.num_roots) {
            return false;
        }
        const bool root_is_leaf = (scalar_tree.left_child[0] == SubproductTree<T>::kNoChild);
        if (scalar_tree.num_roots <= 1u) {
            return root_is_leaf &&
                   scalar_tree.right_child[0] == SubproductTree<T>::kNoChild &&
                   scalar_tree.num_nodes == 1u;
        }
        // Single-leaf multi-root tree (2 <= num_roots <= kMaxLeaf): no internal FFT nodes.
        if (root_is_leaf) {
            return scalar_tree.right_child[0] == SubproductTree<T>::kNoChild &&
                   scalar_tree.num_nodes == 1u &&
                   scalar_tree.num_roots <= kMaxLeaf &&
                   leaf_mat_offset != nullptr &&
                   leaf_mat_pool != nullptr;
        }
        if (scalar_tree.right_child[0] == SubproductTree<T>::kNoChild) {
            return false;
        }
        if (!freq_left_offset || !freq_right_offset || !node_fft_size ||
            !freq_pool || !leaf_mat_offset) {
            return false;
        }
        if (has_multi_leaf && !leaf_mat_pool) {
            return false;
        }
        return true;
    }
    [[nodiscard]] const T* A_sp_poly() const noexcept { return scalar_tree.root_poly(); }
    [[nodiscard]] size_t A_sp_len() const noexcept { return scalar_tree.root_poly_len(); }
};

[[nodiscard]] size_t sparse_payload_tree_workspace_bytes(Tier tier, uint32_t k_s) noexcept;

// Required scratch bytes in a per-thread Workspace for `merge_sparse_payload_slab_gf*`
// over a byte slab of width `slab_bytes` (aligned up to 64B internally).
[[nodiscard]] size_t sparse_payload_merge_scratch_bytes(Tier tier,
                                                        uint32_t k_s,
                                                        size_t slab_bytes) noexcept;

// Tighter proven scratch bound for single-tree in-place root-reuse merges across ALL
// builder-produced `SparsePayloadTree` cache layouts (`build_sparse_payload_tree_gf*`,
// `build_sparse_payload_tree_gf32_fused`, `build_two_sparse_payload_trees_gf32_par`, and
// `build_sparse_payload_tree_from_tree_gf*` on any accepted balanced midpoint `SubproductTree`,
// which always apply R4 supernode pairing whenever `k_s >= 18`):
//   - `k_s <= 1 || slab_bytes == 0`: `0` bytes
//   - `2 <= k_s <= 17`: `(2 * S - 2)` rows + 16 KiB (exact binary-descent worst case)
//   - `k_s >= 18`: `1.75 * S = (S >> 2) * 7` rows + 16 KiB (-41.7% vs generic `3 * S`; guaranteed
//     R4 root pairing since both halves have degree >= 9 > kMaxLeaf)
// Requires `byte_begin == 0`, `dst_row_cap >= next_pow2(k_s)`, and
// `out_row_stride == align_up(byte_end, 64)`. Do NOT pass this smaller bound to non-reusing
// callers, hand-assembled binary-only caches lacking R4 tags for `k_s >= 18`, or parallel
// dual-packed merges (`merge_sparse_dual_payload_slab[_root_spectrum]_par_gf32`), which require
// `sparse_payload_merge_scratch_bytes`.
[[nodiscard]] size_t sparse_payload_merge_inplace_scratch_bytes(Tier tier,
                                                                uint32_t k_s,
                                                                size_t slab_bytes) noexcept;

bool build_sparse_payload_tree_gf8(const uint32_t* repair_coords,
                                   uint32_t k_s,
                                   SparsePayloadTree<uint8_t>& out_tree,
                                   Workspace& ws) noexcept;
bool build_sparse_payload_tree_gf16(const uint32_t* repair_coords,
                                    uint32_t k_s,
                                    SparsePayloadTree<uint16_t>& out_tree,
                                    Workspace& ws) noexcept;
bool build_sparse_payload_tree_gf32(const uint32_t* repair_coords,
                                    uint32_t k_s,
                                    SparsePayloadTree<uint32_t>& out_tree,
                                    Workspace& ws) noexcept;

// Single-pass bottom-up GF(2^32) SparsePayloadTree builder (Track W-2 [W2-S1a]).
// Builds `scalar_tree`, frequency caches (`fl, fr, b0..b3`), and leaf quotient matrices
// in one bottom-up pass using SIMD `mul_vec_gf32`, skipping redundant child FFTs and
// intermediate absorbed R4 child IFFTs (setting `out_tree.absorbed_r4_polys_omitted = true`
// whenever at least one R4 supernode exists).
// Uses <= `sparse_payload_tree_workspace_bytes(Tier::Tier32, k_s)` bytes.
// On failure, rewinds `ws` to entry mark and clears `out_tree`.
bool build_sparse_payload_tree_gf32_fused(const uint32_t* repair_coords,
                                          uint32_t k_s,
                                          SparsePayloadTree<uint32_t>& out_tree,
                                          Workspace& ws) noexcept;

// 8-way parallel fused builder for two independent GF(2^32) SparsePayloadTrees
// (`left_tree` backed by `ws_left`, `right_tree` backed by `ws_right`; Track W-2 [W2-MT]).
// Runs strictly inline when `eff_threads <= 1` or `!parallel_for.enabled()`.
// On ANY failure, rewinds BOTH `ws_left` and `ws_right` to entry marks and clears both trees.
bool build_two_sparse_payload_trees_gf32_par(const uint32_t* left_coords,
                                             uint32_t deg_l,
                                             const uint32_t* right_coords,
                                             uint32_t deg_r,
                                             SparsePayloadTree<uint32_t>& left_tree,
                                             Workspace& ws_left,
                                             SparsePayloadTree<uint32_t>& right_tree,
                                             Workspace& ws_right,
                                             ParallelForFn parallel_for,
                                             uint32_t eff_threads) noexcept;

// Simultaneous evaluation of A'(r_i) and `other_poly(r_i)` at all roots r_i of `tree`
// (Track W-2 [W2-S1b]), sharing one empty-coset probe, one root FFT(A_0, sigma), one
// `batch_inv_gf32`, and one joint R4/Binary/Leaf adjoint descent reusing `tree`'s cached
// `freq_pool` and `leaf_mat_pool` (+0 B extra tree RAM).
// Const-safe on both standard and fused trees (including `absorbed_r4_polys_omitted == true`
// when R4 supernodes exist): fast path consumes cached `fl`/`fr`/`b0..b3` directly, while the
// coset-exhaustion or tight-scratch Bostan-LS fallback recovers absorbed children from cached
// `fl`/`fr` without mutating `tree`.
bool eval_deriv_and_cross_with_sparse_tree_gf32(const SparsePayloadTree<uint32_t>& tree,
                                                const uint32_t* other_poly,
                                                size_t other_len,
                                                uint32_t* out_deriv,
                                                uint32_t* out_cross,
                                                Workspace& ws) noexcept;

// 4/8-way parallel simultaneous S2 scalar evaluator for a midpoint-split GF(2^32) tree pair
// (Track W-2 [W2-MT]): computes A_L'(r_L), A_R(r_L), A_R'(r_R), A_L(r_R), plus optional
// root shift-0 FFTs `out_fft_l[0..T_domain-1]` = FFT_0(A_L, T_domain) and
// `out_fft_r[0..T_domain-1]` = FFT_0(A_R, T_domain) when `T_domain != 0`.
// Validates `T_domain` is a power of 2 and fits both root polynomial lengths before copying.
// Runs strictly inline when `eff_threads <= 1` or `!parallel_for.enabled()`.
// Rewinds both `ws_left` and `ws_right` to entry marks on exit/failure.
bool eval_deriv_and_cross_two_trees_gf32_par(const SparsePayloadTree<uint32_t>& left_tree,
                                             const SparsePayloadTree<uint32_t>& right_tree,
                                             uint32_t* out_deriv_l,
                                             uint32_t* out_cross_l,
                                             uint32_t* out_deriv_r,
                                             uint32_t* out_cross_r,
                                             uint32_t T_domain,
                                             uint32_t* out_fft_l,
                                             uint32_t* out_fft_r,
                                             Workspace& ws_left,
                                             Workspace& ws_right,
                                             ParallelForFn parallel_for,
                                             uint32_t eff_threads) noexcept;

// Single-channel Radix-4 top-split evaluation of A_full'(r) = A_i'(r) * prod_{j != i} A_j(r)
// at EVERY root r across m in [2, 4] disjoint GF(2^32) SparsePayloadTrees (`trees[0..m-1]`,
// each with 1 <= num_roots <= T_domain / 4, total K < T_domain), bypassing poly_rem_novel_t
// completely and running up to 16-way parallel single-channel adjoint descents (Wave D F1-A1).
// Requires power-of-two `T_domain >= 16` (`<= FieldTraits<uint32_t>::kMaxFftSize`).
// Caller supplies precomputed `fft_A[0..m-1]` where `fft_A[j][0..T_domain-1] = FFT_0(A_j, T_domain)`.
// Writes `out_full_deriv[i][0..trees[i]->num_roots - 1]` for each i = 0..m-1; all output arrays
// must be pairwise disjoint and disjoint from all input trees, `fft_A`, caller pointer tables,
// and `ws`'s writable tail.
// Returns false (rewinding `ws` cleanly) on invalid/aliased arguments, coset exhaustion, or tight scratch.
bool eval_full_product_deriv_multi_tree_gf32_par(
    const SparsePayloadTree<uint32_t>* const* trees,
    uint32_t m,
    uint32_t T_domain,
    const uint32_t* const* fft_A,
    uint32_t* const* out_full_deriv,
    Workspace& ws,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept;

// On-Grid Adjoint Interpolation Weights (R2-1A §4) for m in [2, 4] disjoint GF(2^32)
// SparsePayloadTrees covering U = S_0 U R (|U| = K <= T_domain = 2^t), for any partition
// V_t = S_0 U L_0 U G into disjoint surviving systematic points S_0, missing points L_0
// (|L_0| = |R| = e0), and shortened/ghost zeros G (|G| = T_domain - K).
// Computes exact shortened Lagrange denominator derivatives H'(omega_u) = D_G(omega_u) * A'(omega_u)
// directly on Block 0's natural grid V_t (sigma == 0 always; zero empty-coset search, zero
// shifted GF32 FFTs, zero poly_rem_novel, zero off-grid D_G evaluation on repairs):
//   - All-systematic (e0 == 0, R = empty): H(X) = D_G(X) A(X) = s_t(X) => H'(omega_u) = 1.
//   - Repair u >= T_domain in tree i: H'(omega_u) = s_t(omega_u) * [Adjoint_i(eta * prod_{j!=i} A_j)(u)]^2
//     where eta[z] = sqrt(D_G(omega_z) / A(omega_z)) for z in L0, 0 elsewhere.
//   - Surviving source u < T_domain:  H'(omega_u) = FFT_0(deriv_novel(IFFT_0(H_eval)) ^ 1)[u].
// Requires power-of-two T_domain >= (m == 2 ? 4 : 16) (<= FieldTraits<uint32_t>::kMaxFftSize),
// 1 <= num_roots <= T_domain / (m == 2 ? 2 : 4), total K <= T_domain, omega32(u_coords[i][r]) ==
// trees[i]->scalar_tree.roots[r], and |{u in U : u >= T_domain}| == e0.
// `L0` and `dg_at_L0` may be nullptr when e0 == 0; when e0 > 0 and K < T_domain, `dg_at_L0`
// must supply nonzero D_G(omega_{L0[a]}) for all a in [0, e0) (may be nullptr when K == T_domain).
// Returns false (rewinding `ws`) on invalid/aliased arguments, duplicate L0, singular A(L0[a]) or
// zero D_G(L0[a]), or tight scratch.
bool eval_ongrid_adjoint_weights_gf32_par(
    const SparsePayloadTree<uint32_t>* const* trees,
    const uint32_t* const* u_coords,
    uint32_t m,
    uint32_t T_domain,
    const uint32_t* const* fft_A,
    const uint32_t* L0,
    uint32_t e0,
    const uint32_t* dg_at_L0,
    uint32_t* const* out_H_deriv,
    Workspace& ws,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept;

// Reuse a caller-owned balanced SubproductTree (midpoint-split layout with leaf
// degrees <= SparsePayloadTree::kMaxLeaf, e.g. `out_r_tree` from
// `compute_swap_ratio_locators_gf*` in pure-sparse mode) without rebuilding it.
// Rejects skewed or inconsistent trees so `sparse_payload_merge_scratch_bytes` stays exact.
// `scalar_tree`'s backing Workspace must outlive `out_tree`.
bool build_sparse_payload_tree_from_tree_gf8(const SubproductTree<uint8_t>& scalar_tree,
                                             SparsePayloadTree<uint8_t>& out_tree,
                                             Workspace& ws) noexcept;
bool build_sparse_payload_tree_from_tree_gf16(const SubproductTree<uint16_t>& scalar_tree,
                                              SparsePayloadTree<uint16_t>& out_tree,
                                              Workspace& ws) noexcept;
bool build_sparse_payload_tree_from_tree_gf32(const SubproductTree<uint32_t>& scalar_tree,
                                              SparsePayloadTree<uint32_t>& out_tree,
                                              Workspace& ws) noexcept;

// Merge weighted payloads `weighted_rows` (k_s rows) into `out_N_slab` (first k_s rows
// hold novel-basis coefficients of N_sp(x) on [byte_begin, byte_end)).
// Caller preconditions:
//   - `byte_end` must not exceed the logical per-plane payload length of every input row
//     or output row; all accessed external extents `row * stride + byte_end` and strided
//     `plane * plane_stride + byte_end` (including GF8 raw pointers and `k_s == 1` calls)
//     must be valid and representable.
//   - The destination `[byte_begin, byte_end)` byte ranges of `out_N_p0` / `out_N_slab`
//     MUST be pairwise disjoint across all output rows AND planes, and strictly disjoint
//     from all `weighted_rows` input `[byte_begin, byte_end)` byte ranges (matching
//     `KernelTable::matmul_gf*`).
//   - `tree`'s backing Workspace storage must remain live and immutable across all
//     concurrent slab calls.
// `kt` may be `&kernels::get_kernels()` (full SIMD) or `nullptr` (scalar fallback).
// Optional `dst_row_cap` (default 0): physical row capacity of `out_N_slab`; when
// `byte_begin == 0`, `dst_row_cap >= next_pow2(k_s)`, and `row_stride == align_up(byte_end, 64)`,
// the root merge reuses `out_N_slab` in-place (using rows [k_s, next_pow2(k_s)) as scratch)
// with zero final copy (Track W-2 [W2-P2]).
bool merge_sparse_payload_slab_gf8(const SparsePayloadTree<uint8_t>& tree,
                                   const uint8_t* const* weighted_rows,
                                   uint8_t* out_N_p0,
                                   size_t out_row_stride,
                                   size_t byte_begin,
                                   size_t byte_end,
                                   Workspace& scratch_ws,
                                   const kernels::KernelTable* kt = nullptr,
                                   uint32_t dst_row_cap = 0u) noexcept;

bool merge_sparse_payload_slab_gf16(const SparsePayloadTree<uint16_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt = nullptr,
                                    uint32_t dst_row_cap = 0u) noexcept;

bool merge_sparse_payload_slab_gf32(const SparsePayloadTree<uint32_t>& tree,
                                    kernels::ConstPlaneRows weighted_rows,
                                    kernels::PlaneSlab out_N_slab,
                                    size_t byte_begin,
                                    size_t byte_end,
                                    Workspace& scratch_ws,
                                    const kernels::KernelTable* kt = nullptr,
                                    uint32_t dst_row_cap = 0u) noexcept;

// Horizontal Joint L+R Packed Dual-Tree GF(2^32) Payload Merge (Track W-2 [W2-P3]).
// Requires `left_tree` and `right_tree` to have equal `num_roots` (identical topology).
// Left payload occupies [0, w) and Right payload occupies [r_off, r_off + w) within the
// same 4-plane `weighted_rows` and `out_N_slab` (requires w <= r_off, r_off + w <= row_stride).
// Zero-width calls (`w == 0`) are immediate no-ops returning `true` before all argument checks
// without modifying `out_N_slab`. Positive-width empty-tree calls (`w > 0 && num_roots == 0`)
// validate `w <= r_off`, non-overflowing `r_off + w`, and valid matching trees (returning
// `false` on violation), then return `true` without validating `dst_row_cap`/payloads or
// modifying `out_N_slab`. For positive-width nonempty calls, zeroes any interior gap [w, r_off)
// before inverse transforms (P0-3 guardrail).
bool merge_sparse_dual_payload_slab_gf32(const SparsePayloadTree<uint32_t>& left_tree,
                                         const SparsePayloadTree<uint32_t>& right_tree,
                                         kernels::ConstPlaneRows weighted_rows,
                                         kernels::PlaneSlab out_N_slab,
                                         size_t w,
                                         size_t r_off,
                                         Workspace& scratch_ws,
                                         const kernels::KernelTable* kt = nullptr,
                                         uint32_t dst_row_cap = 0u) noexcept;

// Intra-slab parallel variant of `merge_sparse_dual_payload_slab_gf32` (Track W-2 [W2-MT]).
// Runs strictly inline when `eff_threads <= 1` or `!parallel_for.enabled()`.
// Gracefully steps down (16-way -> 4-way -> 2-way -> serial) on tight custom workspaces.
bool merge_sparse_dual_payload_slab_par_gf32(const SparsePayloadTree<uint32_t>& left_tree,
                                             const SparsePayloadTree<uint32_t>& right_tree,
                                             kernels::ConstPlaneRows weighted_rows,
                                             kernels::PlaneSlab out_N_slab,
                                             size_t w,
                                             size_t r_off,
                                             Workspace& scratch_ws,
                                             const kernels::KernelTable* kt,
                                             uint32_t dst_row_cap,
                                             ParallelForFn parallel_for,
                                             uint32_t eff_threads) noexcept;

// Opt-in midpoint root-spectrum preservation (Wave C-4):
// Identical to `merge_sparse_payload_slab_gf*` / `merge_sparse_dual_payload_slab[_par]_gf32`
// except skips the root `M`-point inverse transform (`M = next_pow2(num_roots)`), writing the
// evaluation spectrum `N(V_M)` directly into `out_N_slab[0..M-1]` on `[byte_begin, byte_end)`
// (for leaf roots `2 <= k_s <= 8`, zero-pads `[k_s..M)` and runs `FFT_0(M)` so the contract
// `out[r] == N(omega(r))` for all `0 <= r < M` holds universally for every `k_s >= 1`).
// Single-tree empty-slice or empty-tree calls (`byte_begin >= byte_end` or `k_s == 0`) and
// dual zero-width calls (`w == 0`) are immediate no-ops returning `true` before argument checks
// without modifying `out_N_slab`. Dual positive-width empty-tree calls (`w > 0 && k_s == 0`)
// validate `w <= r_off`, non-overflowing `r_off + w`, and valid matching trees (returning
// `false` on violation), then return `true` without validating `dst_row_cap`/payloads or
// modifying `out_N_slab`. For every nonempty positive-width call (`k_s >= 1` and
// `byte_begin < byte_end` / `w > 0`), callers MUST provide at least `M` output rows
// (`dst_row_cap == 0 || dst_row_cap >= M`), and dual variants preserve the P0-3 zero-gap
// invariant on `[w, r_off)` across all `M` output rows.
bool merge_sparse_payload_slab_root_spectrum_gf8(const SparsePayloadTree<uint8_t>& tree,
                                                 const uint8_t* const* weighted_rows,
                                                 uint8_t* out_N_p0,
                                                 size_t out_row_stride,
                                                 size_t byte_begin,
                                                 size_t byte_end,
                                                 Workspace& scratch_ws,
                                                 const kernels::KernelTable* kt = nullptr,
                                                 uint32_t dst_row_cap = 0u) noexcept;

bool merge_sparse_payload_slab_root_spectrum_gf16(const SparsePayloadTree<uint16_t>& tree,
                                                  kernels::ConstPlaneRows weighted_rows,
                                                  kernels::PlaneSlab out_N_slab,
                                                  size_t byte_begin,
                                                  size_t byte_end,
                                                  Workspace& scratch_ws,
                                                  const kernels::KernelTable* kt = nullptr,
                                                  uint32_t dst_row_cap = 0u) noexcept;

bool merge_sparse_payload_slab_root_spectrum_gf32(const SparsePayloadTree<uint32_t>& tree,
                                                  kernels::ConstPlaneRows weighted_rows,
                                                  kernels::PlaneSlab out_N_slab,
                                                  size_t byte_begin,
                                                  size_t byte_end,
                                                  Workspace& scratch_ws,
                                                  const kernels::KernelTable* kt = nullptr,
                                                  uint32_t dst_row_cap = 0u) noexcept;

bool merge_sparse_dual_payload_slab_root_spectrum_gf32(
    const SparsePayloadTree<uint32_t>& left_tree,
    const SparsePayloadTree<uint32_t>& right_tree,
    kernels::ConstPlaneRows weighted_rows,
    kernels::PlaneSlab out_N_slab,
    size_t w,
    size_t r_off,
    Workspace& scratch_ws,
    const kernels::KernelTable* kt = nullptr,
    uint32_t dst_row_cap = 0u) noexcept;

bool merge_sparse_dual_payload_slab_root_spectrum_par_gf32(
    const SparsePayloadTree<uint32_t>& left_tree,
    const SparsePayloadTree<uint32_t>& right_tree,
    kernels::ConstPlaneRows weighted_rows,
    kernels::PlaneSlab out_N_slab,
    size_t w,
    size_t r_off,
    Workspace& scratch_ws,
    const kernels::KernelTable* kt,
    uint32_t dst_row_cap,
    ParallelForFn parallel_for,
    uint32_t eff_threads) noexcept;

// ============================================================================
// 4b. Mode 1 Scattered/Random Repair Emission: Transposed Sparse Payload Eval
//     Reuses a read-only `SparsePayloadTree<T>` (k_s evaluation coordinates x_i
//     strictly outside V_t, 0 <= k_s <= T_domain = 2^t) to evaluate a degree-<T
//     payload polynomial P(x) at all k_s arbitrary points in O(T log T + k_s log^2 k_s)
//     via the exact algebraic transpose of `merge_sparse_payload_slab_gf*`:
//       (P(x_i))_{i=0}^{k_s-1} = diag(s_t(x_i)) * M^T * trim_{k_s} * F_T^T * (P(omega_z) / A_sp(omega_z)).
//     Exploits F_S^T = Z_S J_S F_S^{-1}, F_S^{-T} = F_S J_S Z_S, root transform
//     elision when node_fft_size[0] == T_domain, and fused leaf s_t(x_i) matmul.
// ============================================================================

template <typename T>
struct SparseEvalScales {
    uint32_t T_domain = 0u;
    uint32_t k_s = 0u;
    const T* inv_A_eval = nullptr;       // [T_domain]: 1 / A_sp(omega_z) for z in [0, T_domain)
    const T* s_at_x = nullptr;           // [k_s]:      s_t(x_i) for i in [0, k_s)
    const T* bound_roots = nullptr;      // Source tree scalar_tree.roots backing identity
    const T* bound_poly_pool = nullptr;  // Source tree scalar_tree.poly_pool backing identity

    [[nodiscard]] bool valid() const noexcept {
        return is_pow2(T_domain) &&
               k_s <= T_domain &&
               bound_poly_pool != nullptr &&
               (k_s == 0u || (bound_roots != nullptr && inv_A_eval != nullptr && s_at_x != nullptr));
    }
};

// Required Workspace bytes to build `SparseEvalScales<T>` (including build scratch).
[[nodiscard]] size_t sparse_eval_scales_workspace_bytes(Tier tier,
                                                        uint32_t T_domain,
                                                        uint32_t k_s) noexcept;

// Precompute read-only `SparseEvalScales<T>` from `tree` and `T_domain = 2^t`.
// Rejects (returning false and rewinding `ws`) if any root x_i lies inside V_t
// (s_t(x_i) == 0 or A_sp(omega_z) == 0), if k_s > T_domain, or if `ws` is too small.
bool build_sparse_eval_scales_gf8(const SparsePayloadTree<uint8_t>& tree,
                                  uint32_t T_domain,
                                  SparseEvalScales<uint8_t>& out_scales,
                                  Workspace& ws) noexcept;
bool build_sparse_eval_scales_gf16(const SparsePayloadTree<uint16_t>& tree,
                                   uint32_t T_domain,
                                   SparseEvalScales<uint16_t>& out_scales,
                                   Workspace& ws) noexcept;
bool build_sparse_eval_scales_gf32(const SparsePayloadTree<uint32_t>& tree,
                                   uint32_t T_domain,
                                   SparseEvalScales<uint32_t>& out_scales,
                                   Workspace& ws) noexcept;

// Required scratch bytes in a per-thread Workspace for `eval_sparse_payload_slab_gf*`
// over a byte slab of width `slab_bytes` (aligned up to 64B internally).
[[nodiscard]] size_t sparse_payload_eval_scratch_bytes(Tier tier,
                                                       uint32_t T_domain,
                                                       uint32_t k_s,
                                                       size_t slab_bytes) noexcept;

// Evaluate P(x) (given on [byte_begin, byte_end) in `in_poly_slab` as T_domain
// novel-basis coefficients when `input_is_evals == false`, or systematic V_t
// evaluations P(omega_0..T-1) when `input_is_evals == true`) at all k_s points
// in `tree`, writing each result to `out_rows[i]` on [byte_begin, byte_end).
// Caller preconditions:
//   - `scales` MUST have been built from the exact same `tree` backing (entry verifies the
//     scalar `roots` / `poly_pool` addresses). Scales bind to one uninterrupted, immutable
//     lifetime of that backing storage and EXPIRE when its Workspace is rewound, reused, or
//     mutated: a stale `scales` paired with a different tree rebuilt at identical addresses
//     cannot be detected and is a caller precondition violation.
//   - `byte_end` must not exceed the logical per-plane payload length of every input/output
//     row; all accessed external extents `row * stride + byte_end` and strided
//     `plane * plane_stride + byte_end` (including GF8 raw pointers and `T_domain == 1`
//     single-row calls where `in_row_stride` is not traversed) must be valid and in-bounds.
//   - The `[byte_begin, byte_end)` byte ranges of `out_rows[0..k_s-1]` MUST be pairwise
//     disjoint across all rows AND planes, and strictly disjoint from `in_poly_slab`'s
//     `[byte_begin, byte_end)` ranges.
//   - `tree` and `scales` backing storage must remain live and immutable across all
//     concurrent slab calls (safe for parallel slab workers with one scratch_ws per worker).
bool eval_sparse_payload_slab_gf8(const SparsePayloadTree<uint8_t>& tree,
                                  const SparseEvalScales<uint8_t>& scales,
                                  const uint8_t* in_poly_p0,
                                  size_t in_row_stride,
                                  bool input_is_evals,
                                  uint8_t* const* out_rows,
                                  size_t byte_begin,
                                  size_t byte_end,
                                  Workspace& scratch_ws,
                                  const kernels::KernelTable* kt = nullptr) noexcept;

bool eval_sparse_payload_slab_gf16(const SparsePayloadTree<uint16_t>& tree,
                                   const SparseEvalScales<uint16_t>& scales,
                                   kernels::ConstPlaneSlab in_poly_slab,
                                   bool input_is_evals,
                                   kernels::PlaneRows out_rows,
                                   size_t byte_begin,
                                   size_t byte_end,
                                   Workspace& scratch_ws,
                                   const kernels::KernelTable* kt = nullptr) noexcept;

bool eval_sparse_payload_slab_gf32(const SparsePayloadTree<uint32_t>& tree,
                                   const SparseEvalScales<uint32_t>& scales,
                                   kernels::ConstPlaneSlab in_poly_slab,
                                   bool input_is_evals,
                                   kernels::PlaneRows out_rows,
                                   size_t byte_begin,
                                   size_t byte_end,
                                   Workspace& scratch_ws,
                                   const kernels::KernelTable* kt = nullptr) noexcept;

// ============================================================================
// 5. Mode 2 Stage 3: O(E log^2 E) Closed-Form Cauchy Burst Weights
//    Given E erased source field elements y[0..E-1] and E repair field elements
//    x[0..E-1] (disjoint):
//      A(z) = prod_{a=0}^{E-1} (z ^ x[a]),  B(z) = prod_{b=0}^{E-1} (z ^ y[b])
//    Computes A(y_b), A'(x_a), B(x_a), B'(y_b), plus pre-divided weights:
//      row_scale[b] = A(y_b) / B'(y_b)
//      col_scale[a] = B(x_a) / A'(x_a)
//    so the exact Cauchy inverse matrix entry is:
//      C^{-1}[b, a] = row_scale[b] * col_scale[a] / (x[a] ^ y[b]).
// ============================================================================

template <typename T>
struct CauchyBurstWeights {
    uint32_t E = 0u;
    T* A_at_y = nullptr;        // [E]: A(y_b)
    T* A_deriv_at_x = nullptr;  // [E]: A'(x_a)
    T* B_at_x = nullptr;        // [E]: B(x_a)
    T* B_deriv_at_y = nullptr;  // [E]: B'(y_b)
    T* row_scale = nullptr;     // [E]: A(y_b) / B'(y_b)
    T* col_scale = nullptr;     // [E]: B(x_a) / A'(x_a)
};

[[nodiscard]] size_t cauchy_burst_weights_workspace_bytes(Tier tier, uint32_t E) noexcept;

bool compute_cauchy_burst_weights_gf8(const uint8_t* y_erased,
                                      const uint8_t* x_repairs,
                                      uint32_t E,
                                      CauchyBurstWeights<uint8_t>& out,
                                      Workspace& ws) noexcept;

bool compute_cauchy_burst_weights_gf16(const uint16_t* y_erased,
                                       const uint16_t* x_repairs,
                                       uint32_t E,
                                       CauchyBurstWeights<uint16_t>& out,
                                       Workspace& ws) noexcept;

bool compute_cauchy_burst_weights_gf32(const uint32_t* y_erased,
                                       const uint32_t* x_repairs,
                                       uint32_t E,
                                       CauchyBurstWeights<uint32_t>& out,
                                       Workspace& ws) noexcept;

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace detail {

// Internal test hook exercising the exact Bostan-Lecerf-Schost fallback (root reciprocal,
// root product, and child middle products) with a caller-specified power-of-two `fft_limit`
// so unit tests can verify block-split above-limit FFT convolutions cheaply.
bool test_eval_multipoint_bostan_limit_gf32(const uint32_t* poly,
                                            size_t poly_len,
                                            const SubproductTree<uint32_t>& tree,
                                            uint32_t* out_vals,
                                            Workspace& ws,
                                            size_t fft_limit) noexcept;

}  // namespace detail
#endif

}  // namespace serval::poly
