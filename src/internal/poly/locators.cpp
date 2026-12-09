// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Strictly baseline-ISA Swap-Ratio locator synthesis (Mode 1) and O(E log^2 E)
// closed-form Cauchy burst weights (Mode 2 Stage 3) over GF(2^8), GF(2^16), GF(2^32).
// Automatically dispatches AVX2/Scalar end-around-carry FWHT mod 255 / 65535
// vs Novel-Basis Binary Subproduct Trees with zero hot-path heap allocations.

#if defined(__AVX__) || defined(__AVX2__) || defined(__GFNI__) || defined(__AVX512F__)
# error "src/internal/poly/locators.cpp must be compiled at strict baseline ISA"
#endif

#include "poly/poly_trees.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cheetah::poly {

namespace {

constexpr size_t kSatMaxWsBytes =
    std::numeric_limits<size_t>::max() & ~(kWorkspaceAlignment - 1u);

[[nodiscard]] constexpr size_t sat_add(size_t a, size_t b) noexcept {
    return (a > kSatMaxWsBytes - b) ? kSatMaxWsBytes : (a + b);
}

[[nodiscard]] constexpr size_t sat_mul(size_t a, size_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return (a > kSatMaxWsBytes / b) ? kSatMaxWsBytes : (a * b);
}

[[nodiscard]] constexpr size_t sat_align_up_ws(size_t v) noexcept {
    if (v >= kSatMaxWsBytes) {
        return kSatMaxWsBytes;
    }
    const size_t r = align_up(v, kWorkspaceAlignment);
    return (r == 0u) ? kSatMaxWsBytes : r;
}

template <typename T>
struct LocTraits;

template <>
struct LocTraits<uint8_t> {
    static constexpr Tier kTier = Tier::Tier8;
    static constexpr uint32_t kMaxDomain = 256u;
    static inline uint8_t mul(uint8_t a, uint8_t b) noexcept { return gf8_mul(a, b); }
    static inline uint8_t omega(uint32_t idx) noexcept { return omega8(static_cast<uint8_t>(idx)); }
    static inline uint8_t eval_s(uint32_t j, uint8_t x) noexcept { return eval_s_gf8(j, x); }
    static inline void batch_inv(const uint8_t* in, uint8_t* out, size_t n) noexcept {
        batch_inv_gf8(in, out, n);
    }
    static inline void fft(uint8_t* buf, uint32_t n, uint8_t shift) noexcept {
        lch_fft_scalar_gf8(buf, n, shift);
    }
    static inline void ifft(uint8_t* buf, uint32_t n, uint8_t shift) noexcept {
        lch_ifft_scalar_gf8(buf, n, shift);
    }
    static inline void fold(const uint8_t* p, size_t len, uint32_t q, uint8_t sh, uint8_t* o) noexcept {
        fold_poly_to_coset_gf8(p, len, q, sh, o);
    }
    static inline bool build_tree(const uint8_t* r, uint32_t n, SubproductTree<uint8_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_gf8(r, n, t, ws);
    }
    static inline bool build_tree_coords(const uint32_t* c, uint32_t n, SubproductTree<uint8_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_coords_gf8(c, n, t, ws);
    }
    static inline bool eval_mp(const uint8_t* p, size_t len, const SubproductTree<uint8_t>& t, uint8_t* o, Workspace& ws) noexcept {
        return eval_multipoint_with_tree_gf8(p, len, t, o, ws);
    }
    static inline bool eval_deriv(const SubproductTree<uint8_t>& t, uint8_t* o, Workspace& ws) noexcept {
        return eval_derivative_at_roots_gf8(t, o, ws);
    }
    static inline void eval_fwht(const uint8_t* mask, size_t n, uint8_t sh, uint8_t* o, uint32_t* scr2n) noexcept {
        eval_locator_gf8_fwht(mask, n, sh, o, scr2n);
    }
};

template <>
struct LocTraits<uint16_t> {
    static constexpr Tier kTier = Tier::Tier16;
    static constexpr uint32_t kMaxDomain = 65536u;
    static inline uint16_t mul(uint16_t a, uint16_t b) noexcept { return gf16_mul_log(a, b); }
    static inline uint16_t omega(uint32_t idx) noexcept { return omega16(static_cast<uint16_t>(idx)); }
    static inline uint16_t eval_s(uint32_t j, uint16_t x) noexcept { return eval_s_gf16(j, x); }
    static inline void batch_inv(const uint16_t* in, uint16_t* out, size_t n) noexcept {
        batch_inv_gf16(in, out, n);
    }
    static inline void fft(uint16_t* buf, uint32_t n, uint16_t shift) noexcept {
        lch_fft_scalar_gf16(buf, n, shift);
    }
    static inline void ifft(uint16_t* buf, uint32_t n, uint16_t shift) noexcept {
        lch_ifft_scalar_gf16(buf, n, shift);
    }
    static inline void fold(const uint16_t* p, size_t len, uint32_t q, uint16_t sh, uint16_t* o) noexcept {
        fold_poly_to_coset_gf16(p, len, q, sh, o);
    }
    static inline bool build_tree(const uint16_t* r, uint32_t n, SubproductTree<uint16_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_gf16(r, n, t, ws);
    }
    static inline bool build_tree_coords(const uint32_t* c, uint32_t n, SubproductTree<uint16_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_coords_gf16(c, n, t, ws);
    }
    static inline bool eval_mp(const uint16_t* p, size_t len, const SubproductTree<uint16_t>& t, uint16_t* o, Workspace& ws) noexcept {
        return eval_multipoint_with_tree_gf16(p, len, t, o, ws);
    }
    static inline bool eval_deriv(const SubproductTree<uint16_t>& t, uint16_t* o, Workspace& ws) noexcept {
        return eval_derivative_at_roots_gf16(t, o, ws);
    }
    static inline void eval_fwht(const uint8_t* mask, size_t n, uint16_t sh, uint16_t* o, uint32_t* scr2n) noexcept {
        eval_locator_gf16_fwht(mask, n, sh, o, scr2n);
    }
};

template <>
struct LocTraits<uint32_t> {
    static constexpr Tier kTier = Tier::Tier32;
    static constexpr uint32_t kMaxDomain = kMaxDomainSize;
    static inline uint32_t mul(uint32_t a, uint32_t b) noexcept { return gf32_mul(a, b); }
    static inline uint32_t omega(uint32_t idx) noexcept { return omega32(idx); }
    static inline uint32_t eval_s(uint32_t j, uint32_t x) noexcept { return eval_s_gf32(j, x); }
    static inline void batch_inv(const uint32_t* in, uint32_t* out, size_t n) noexcept {
        batch_inv_gf32(in, out, n);
    }
    static inline void fft(uint32_t* buf, uint32_t n, uint32_t shift) noexcept {
        lch_fft_scalar_gf32(buf, n, shift);
    }
    static inline void ifft(uint32_t* buf, uint32_t n, uint32_t shift) noexcept {
        lch_ifft_scalar_gf32(buf, n, shift);
    }
    static inline void fold(const uint32_t* p, size_t len, uint32_t q, uint32_t sh, uint32_t* o) noexcept {
        fold_poly_to_coset_gf32(p, len, q, sh, o);
    }
    static inline bool build_tree(const uint32_t* r, uint32_t n, SubproductTree<uint32_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_gf32(r, n, t, ws);
    }
    static inline bool build_tree_coords(const uint32_t* c, uint32_t n, SubproductTree<uint32_t>& t, Workspace& ws) noexcept {
        return build_subproduct_tree_coords_gf32(c, n, t, ws);
    }
    static inline bool eval_mp(const uint32_t* p, size_t len, const SubproductTree<uint32_t>& t, uint32_t* o, Workspace& ws) noexcept {
        return eval_multipoint_with_tree_gf32(p, len, t, o, ws);
    }
    static inline bool eval_deriv(const SubproductTree<uint32_t>& t, uint32_t* o, Workspace& ws) noexcept {
        return eval_derivative_at_roots_gf32(t, o, ws);
    }
};

// Direct O(e0 * T) locator computation (fast for small e0 <= 32).
// Returns false if lost_sys or repair_coords contains duplicate roots.
template <typename T>
bool compute_swap_ratio_direct_t(uint32_t T_domain,
                                 const uint32_t* lost_sys,
                                 const uint32_t* repair_coords,
                                 uint32_t e0,
                                 SwapRatioLocators<T>& out,
                                 Workspace& ws) noexcept {
    for (uint32_t i = 0u; i < e0; ++i) {
        for (uint32_t j = i + 1u; j < e0; ++j) {
            if (lost_sys[i] == lost_sys[j] || repair_coords[i] == repair_coords[j]) {
                return false;
            }
        }
    }

    Workspace::Scope scope(ws);
    T* l_elems = ws.alloc<T>(e0);
    T* r_elems = ws.alloc<T>(e0);
    // Fallback stack array if e0 <= 32 so direct path never fails on tiny scratch.
    T l_stack[32]{};
    T r_stack[32]{};
    if (!l_elems || !r_elems) {
        l_elems = l_stack;
        r_elems = r_stack;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        l_elems[i] = LocTraits<T>::omega(lost_sys[i]);
        r_elems[i] = LocTraits<T>::omega(repair_coords[i]);
    }

    for (uint32_t m = 0u; m < T_domain; ++m) {
        const T xm = LocTraits<T>::omega(m);
        T acc_l = T{1};
        T acc_r = T{1};
        for (uint32_t i = 0u; i < e0; ++i) {
            const T dl = static_cast<T>(xm ^ l_elems[i]);
            if (dl != 0u) {
                acc_l = LocTraits<T>::mul(acc_l, dl);
            }
            const T dr = static_cast<T>(xm ^ r_elems[i]);
            acc_r = LocTraits<T>::mul(acc_r, dr);
        }
        out.L_sys[m] = acc_l;
        out.R_sys[m] = acc_r;
    }

    for (uint32_t j = 0u; j < e0; ++j) {
        const T xj = r_elems[j];
        T acc_l = T{1};
        T acc_rd = T{1};
        for (uint32_t i = 0u; i < e0; ++i) {
            acc_l = LocTraits<T>::mul(acc_l, static_cast<T>(xj ^ l_elems[i]));
            if (i != j) {
                acc_rd = LocTraits<T>::mul(acc_rd, static_cast<T>(xj ^ r_elems[i]));
            }
        }
        out.L_rep[j] = acc_l;
        out.R_deriv_rep[j] = acc_rd;
    }
    return true;
}

// Tier 1 (GF8) & Tier 2 (GF16) Swap-Ratio locator synthesis with FWHT + Subproduct Tree dispatch.
template <typename T>
bool compute_swap_ratio_fwht_or_tree_t(uint32_t T_domain,
                                       const uint32_t* lost_sys,
                                       const uint32_t* repair_coords,
                                       uint32_t e0,
                                       SwapRatioLocators<T>& out,
                                       Workspace& ws) noexcept {
    out = SwapRatioLocators<T>{};
    if (!is_pow2(T_domain) || T_domain > LocTraits<T>::kMaxDomain || e0 > T_domain) {
        return false;
    }
    if (e0 > 0u && (!lost_sys || !repair_coords)) {
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (lost_sys[i] >= T_domain || repair_coords[i] < T_domain ||
            repair_coords[i] >= LocTraits<T>::kMaxDomain) {
            return false;
        }
    }

    const Workspace::Mark start_mark = ws.mark();
    out.T_domain = T_domain;
    out.e0 = e0;
    out.L_sys = ws.alloc<T>(T_domain);
    out.R_sys = ws.alloc<T>(T_domain);
    if (e0 > 0u) {
        out.L_rep = ws.alloc<T>(e0);
        out.R_deriv_rep = ws.alloc<T>(e0);
    }
    if (!out.L_sys || !out.R_sys || (e0 > 0u && (!out.L_rep || !out.R_deriv_rep))) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<T>{};
        return false;
    }

    if (e0 == 0u) {
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = T{1};
            out.R_sys[m] = T{1};
        }
        return true;
    }

    if (e0 <= 32u && (e0 <= 16u || T_domain <= 2048u)) {
        if (!compute_swap_ratio_direct_t(T_domain, lost_sys, repair_coords, e0, out, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        return true;
    }

    const uint32_t t = floor_log2(T_domain);
    const uint32_t blk_mask = T_domain - 1u;

    Workspace::Scope scope(ws);
    uint8_t* l_mask = ws.alloc_zeroed<uint8_t>(T_domain);
    uint32_t* fwht_scr = ws.alloc<uint32_t>(size_t{2u} * T_domain);
    if (!l_mask || !fwht_scr) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<T>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (l_mask[lost_sys[i]] != 0u) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        l_mask[lost_sys[i]] = 1u;
    }

    // Step 1: Compute L_sys[0..T-1] via FWHT (or O(T) constant 1 when e0 == T_domain).
    if (e0 == T_domain) {
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = T{1};
        }
    } else {
        LocTraits<T>::eval_fwht(l_mask, T_domain, T{0}, out.L_sys, fwht_scr);
    }

    // Step 2: Check whether repairs fall into 1 or 2 aligned blocks of size T_domain.
    uint32_t blk0 = repair_coords[0] >> t;
    uint32_t blk1 = 0xFFFFFFFFu;
    uint32_t num_blks = 1u;
    for (uint32_t i = 1u; i < e0; ++i) {
        const uint32_t b = repair_coords[i] >> t;
        if (b == blk0) {
            continue;
        }
        if (num_blks == 1u) {
            blk1 = b;
            num_blks = 2u;
        } else if (b != blk1) {
            num_blks = 3u;
            break;
        }
    }

    if (num_blks == 1u) {
        // Single-block fastpath: 100% FWHT, zero subproduct trees!
        const T shift0 = LocTraits<T>::omega(blk0 << t);
        T* tmp_T = ws.alloc<T>(T_domain);
        uint8_t* r_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        if (!tmp_T || !r_mask) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t u = repair_coords[i] & blk_mask;
            if (r_mask[u] != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<T>{};
                return false;
            }
            r_mask[u] = 1u;
        }

        // L_rep
        if (e0 == T_domain) {
            const T s_val = LocTraits<T>::eval_s(t, shift0);
            for (uint32_t i = 0u; i < e0; ++i) {
                out.L_rep[i] = s_val;
            }
        } else {
            LocTraits<T>::eval_fwht(l_mask, T_domain, shift0, tmp_T, fwht_scr);
            for (uint32_t i = 0u; i < e0; ++i) {
                out.L_rep[i] = tmp_T[repair_coords[i] & blk_mask];
            }
        }

        // R_deriv_rep (shift cancels inside single block!)
        LocTraits<T>::eval_fwht(r_mask, T_domain, T{0}, tmp_T, fwht_scr);
        for (uint32_t i = 0u; i < e0; ++i) {
            out.R_deriv_rep[i] = tmp_T[repair_coords[i] & blk_mask];
        }

        // R_sys (evaluate R_{blk0} at shift0 ^ omega_m == omega_m ^ omega_{blk0*T})
        LocTraits<T>::eval_fwht(r_mask, T_domain, shift0, out.R_sys, fwht_scr);
        return true;
    }

    if (num_blks == 2u) {
        // Two-block fastpath: 100% FWHT! R(x) = R_0(x) * R_1(x).
        const T shift0 = LocTraits<T>::omega(blk0 << t);
        const T shift1 = LocTraits<T>::omega(blk1 << t);
        const T rel_shift = static_cast<T>(shift0 ^ shift1);

        T* tmp_a = ws.alloc<T>(T_domain);
        T* tmp_b = ws.alloc<T>(T_domain);
        uint8_t* r0_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint8_t* r1_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        if (!tmp_a || !tmp_b || !r0_mask || !r1_mask) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t b = repair_coords[i] >> t;
            const uint32_t u = repair_coords[i] & blk_mask;
            uint8_t& slot = (b == blk0) ? r0_mask[u] : r1_mask[u];
            if (slot != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<T>{};
                return false;
            }
            slot = 1u;
        }

        // L_rep across blk0 and blk1
        if (e0 == T_domain) {
            const T s0 = LocTraits<T>::eval_s(t, shift0);
            const T s1 = LocTraits<T>::eval_s(t, shift1);
            for (uint32_t i = 0u; i < e0; ++i) {
                out.L_rep[i] = ((repair_coords[i] >> t) == blk0) ? s0 : s1;
            }
        } else {
            LocTraits<T>::eval_fwht(l_mask, T_domain, shift0, tmp_a, fwht_scr);
            LocTraits<T>::eval_fwht(l_mask, T_domain, shift1, tmp_b, fwht_scr);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t u = repair_coords[i] & blk_mask;
                out.L_rep[i] = ((repair_coords[i] >> t) == blk0) ? tmp_a[u] : tmp_b[u];
            }
        }

        // R_sys = R_0(omega_m) * R_1(omega_m)
        LocTraits<T>::eval_fwht(r0_mask, T_domain, shift0, out.R_sys, fwht_scr);
        LocTraits<T>::eval_fwht(r1_mask, T_domain, shift1, tmp_a, fwht_scr);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.R_sys[m] = LocTraits<T>::mul(out.R_sys[m], tmp_a[m]);
        }

        // R_deriv_rep:
        //   r in blk0: R'_0(r) * R_1(r)
        //   r in blk1: R_0(r)  * R'_1(r)
        LocTraits<T>::eval_fwht(r0_mask, T_domain, T{0}, tmp_a, fwht_scr);
        LocTraits<T>::eval_fwht(r1_mask, T_domain, rel_shift, tmp_b, fwht_scr);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk0) {
                const uint32_t u = repair_coords[i] & blk_mask;
                out.R_deriv_rep[i] = LocTraits<T>::mul(tmp_a[u], tmp_b[u]);
            }
        }
        LocTraits<T>::eval_fwht(r1_mask, T_domain, T{0}, tmp_a, fwht_scr);
        LocTraits<T>::eval_fwht(r0_mask, T_domain, rel_shift, tmp_b, fwht_scr);
        for (uint32_t i = 0u; i < e0; ++i) {
            if ((repair_coords[i] >> t) == blk1) {
                const uint32_t u = repair_coords[i] & blk_mask;
                out.R_deriv_rep[i] = LocTraits<T>::mul(tmp_a[u], tmp_b[u]);
            }
        }
        return true;
    }

    // Multi-block (>= 3 blocks) / scattered repairs: Binary Subproduct Tree for R(x)
    SubproductTree<T> r_tree{};
    if (!LocTraits<T>::build_tree_coords(repair_coords, e0, r_tree, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<T>{};
        return false;
    }

    // R_deriv_rep via tree derivative evaluation (0 indicates duplicate root in repair_coords).
    if (!LocTraits<T>::eval_deriv(r_tree, out.R_deriv_rep, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<T>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (out.R_deriv_rep[i] == T{0}) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
    }

    // R_sys via fold onto Block 0 + 1 size-T scalar LCH-FFT (handles e0 == T_domain!)
    LocTraits<T>::fold(r_tree.root_poly(), r_tree.root_poly_len(), t, T{0}, out.R_sys);
    LocTraits<T>::fft(out.R_sys, T_domain, T{0});

    // L_rep
    if (e0 == T_domain) {
        for (uint32_t i = 0u; i < e0; ++i) {
            out.L_rep[i] = LocTraits<T>::eval_s(t, LocTraits<T>::omega(repair_coords[i]));
        }
    } else {
        // Interpolate novel-basis L(x) (deg = e0 < T) from L_sys via 1 size-T IFFT!
        T* l_poly = ws.alloc<T>(T_domain);
        if (!l_poly) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
        for (uint32_t m = 0u; m < T_domain; ++m) {
            l_poly[m] = (l_mask[m] != 0u) ? T{0} : out.L_sys[m];
        }
        LocTraits<T>::ifft(l_poly, T_domain, T{0});
        if (!LocTraits<T>::eval_mp(l_poly, static_cast<size_t>(e0) + 1u, r_tree, out.L_rep, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<T>{};
            return false;
        }
    }

    return true;
}

// Mode 2 Stage 3 O(E log^2 E) Cauchy burst weights template.
template <typename T>
bool compute_cauchy_burst_weights_t(const T* y_erased,
                                    const T* x_repairs,
                                    uint32_t E,
                                    CauchyBurstWeights<T>& out,
                                    Workspace& ws) noexcept {
    out = CauchyBurstWeights<T>{};
    if (E == 0u) {
        return true;
    }
    if (!y_erased || !x_repairs) {
        return false;
    }
    // Two disjoint sets of size E require 2*E <= |GF(2^b)|.
    if constexpr (std::is_same_v<T, uint8_t>) {
        if (E > 128u) {
            return false;
        }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        if (E > 32768u) {
            return false;
        }
    }

    const Workspace::Mark start_mark = ws.mark();
    out.E = E;
    out.A_at_y = ws.alloc<T>(E);
    out.A_deriv_at_x = ws.alloc<T>(E);
    out.B_at_x = ws.alloc<T>(E);
    out.B_deriv_at_y = ws.alloc<T>(E);
    out.row_scale = ws.alloc<T>(E);
    out.col_scale = ws.alloc<T>(E);
    if (!out.A_at_y || !out.A_deriv_at_x || !out.B_at_x ||
        !out.B_deriv_at_y || !out.row_scale || !out.col_scale) {
        ws.rewind(start_mark);
        out = CauchyBurstWeights<T>{};
        return false;
    }

    if (E <= 32u) {
        for (uint32_t b = 0u; b < E; ++b) {
            const T yb = y_erased[b];
            T ay = T{1};
            T bdy = T{1};
            for (uint32_t k = 0u; k < E; ++k) {
                ay = LocTraits<T>::mul(ay, static_cast<T>(yb ^ x_repairs[k]));
                if (k != b) {
                    bdy = LocTraits<T>::mul(bdy, static_cast<T>(yb ^ y_erased[k]));
                }
            }
            out.A_at_y[b] = ay;
            out.B_deriv_at_y[b] = bdy;
        }
        for (uint32_t a = 0u; a < E; ++a) {
            const T xa = x_repairs[a];
            T bx = T{1};
            T adx = T{1};
            for (uint32_t k = 0u; k < E; ++k) {
                bx = LocTraits<T>::mul(bx, static_cast<T>(xa ^ y_erased[k]));
                if (k != a) {
                    adx = LocTraits<T>::mul(adx, static_cast<T>(xa ^ x_repairs[k]));
                }
            }
            out.B_at_x[a] = bx;
            out.A_deriv_at_x[a] = adx;
        }
    } else {
        Workspace::Scope scope(ws);
        SubproductTree<T> a_tree{};
        SubproductTree<T> b_tree{};
        if (!LocTraits<T>::build_tree(x_repairs, E, a_tree, ws) ||
            !LocTraits<T>::build_tree(y_erased, E, b_tree, ws)) {
            ws.rewind(start_mark);
            out = CauchyBurstWeights<T>{};
            return false;
        }
        if (!LocTraits<T>::eval_mp(a_tree.root_poly(), a_tree.root_poly_len(), b_tree, out.A_at_y, ws) ||
            !LocTraits<T>::eval_deriv(a_tree, out.A_deriv_at_x, ws) ||
            !LocTraits<T>::eval_mp(b_tree.root_poly(), b_tree.root_poly_len(), a_tree, out.B_at_x, ws) ||
            !LocTraits<T>::eval_deriv(b_tree, out.B_deriv_at_y, ws)) {
            ws.rewind(start_mark);
            out = CauchyBurstWeights<T>{};
            return false;
        }
    }

    // Exact O(E) singularity certificate BEFORE batch inversion:
    //   - A'(x_a) != 0 <-> x_repairs pairwise distinct
    //   - B'(y_b) != 0 <-> y_erased pairwise distinct
    //   - A(y_b) != 0 && B(x_a) != 0 <-> x_repairs and y_erased disjoint
    for (uint32_t i = 0u; i < E; ++i) {
        if (out.A_at_y[i] == T{0} || out.B_at_x[i] == T{0} ||
            out.A_deriv_at_x[i] == T{0} || out.B_deriv_at_y[i] == T{0}) {
            ws.rewind(start_mark);
            out = CauchyBurstWeights<T>{};
            return false;
        }
    }

    // Batch invert B'(y_b) and A'(x_a) -> row_scale[b] = A(y_b)/B'(y_b), col_scale[a] = B(x_a)/A'(x_a).
    Workspace::Scope inv_scope(ws);
    T* inv_tmp = ws.alloc<T>(E);
    if (!inv_tmp) {
        ws.rewind(start_mark);
        out = CauchyBurstWeights<T>{};
        return false;
    }
    LocTraits<T>::batch_inv(out.B_deriv_at_y, inv_tmp, E);
    for (uint32_t b = 0u; b < E; ++b) {
        out.row_scale[b] = LocTraits<T>::mul(out.A_at_y[b], inv_tmp[b]);
    }
    LocTraits<T>::batch_inv(out.A_deriv_at_x, inv_tmp, E);
    for (uint32_t a = 0u; a < E; ++a) {
        out.col_scale[a] = LocTraits<T>::mul(out.B_at_x[a], inv_tmp[a]);
    }
    return true;
}

}  // namespace

size_t swap_ratio_locators_workspace_bytes(Tier tier, uint32_t T_domain, uint32_t e0) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t t_sz = (T_domain < 1u) ? 1u : static_cast<size_t>(T_domain);
    const size_t e_sz = static_cast<size_t>(e0);
    const size_t out_bytes = sat_mul(sat_add(sat_mul(2u, t_sz), sat_mul(2u, e_sz)), elem_bytes);
    const size_t fwht_bytes = sat_add(
        sat_add(sat_mul(sat_mul(2u, t_sz), sizeof(uint32_t)),
                sat_mul(sat_mul(4u, t_sz), elem_bytes)),
        sat_mul(3u, t_sz));
    const size_t trees_bytes = sat_mul(2u, subproduct_tree_workspace_bytes(tier, e0));
    const size_t peak_work = (fwht_bytes > trees_bytes) ? fwht_bytes : trees_bytes;
    return sat_align_up_ws(sat_add(sat_add(sat_add(out_bytes, peak_work), trees_bytes), 16384u));
}

bool compute_swap_ratio_locators_gf8(uint32_t T_domain,
                                     const uint32_t* lost_sys,
                                     const uint32_t* repair_coords,
                                     uint32_t e0,
                                     SwapRatioLocators<uint8_t>& out,
                                     Workspace& ws) noexcept {
    return compute_swap_ratio_fwht_or_tree_t<uint8_t>(T_domain, lost_sys, repair_coords, e0, out, ws);
}

bool compute_swap_ratio_locators_gf16(uint32_t T_domain,
                                      const uint32_t* lost_sys,
                                      const uint32_t* repair_coords,
                                      uint32_t e0,
                                      SwapRatioLocators<uint16_t>& out,
                                      Workspace& ws) noexcept {
    return compute_swap_ratio_fwht_or_tree_t<uint16_t>(T_domain, lost_sys, repair_coords, e0, out, ws);
}

bool compute_swap_ratio_locators_gf32(uint32_t T_domain,
                                      const uint32_t* lost_sys,
                                      const uint32_t* repair_coords,
                                      uint32_t e0,
                                      SwapRatioLocators<uint32_t>& out,
                                      Workspace& ws) noexcept {
    out = SwapRatioLocators<uint32_t>{};
    if (!is_pow2(T_domain) || T_domain > kMaxDomainSize || e0 > T_domain) {
        return false;
    }
    if (e0 > 0u && (!lost_sys || !repair_coords)) {
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (lost_sys[i] >= T_domain || repair_coords[i] < T_domain ||
            repair_coords[i] >= kMaxDomainSize) {
            return false;
        }
    }

    const Workspace::Mark start_mark = ws.mark();
    out.T_domain = T_domain;
    out.e0 = e0;
    out.L_sys = ws.alloc<uint32_t>(T_domain);
    out.R_sys = ws.alloc<uint32_t>(T_domain);
    if (e0 > 0u) {
        out.L_rep = ws.alloc<uint32_t>(e0);
        out.R_deriv_rep = ws.alloc<uint32_t>(e0);
    }
    if (!out.L_sys || !out.R_sys || (e0 > 0u && (!out.L_rep || !out.R_deriv_rep))) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        return false;
    }

    if (e0 == 0u) {
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = 1u;
            out.R_sys[m] = 1u;
        }
        return true;
    }

    if (e0 <= 32u && (e0 <= 16u || T_domain <= 2048u)) {
        if (!compute_swap_ratio_direct_t<uint32_t>(T_domain, lost_sys, repair_coords, e0, out, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
        return true;
    }

    const uint32_t t = floor_log2(T_domain);
    Workspace::Scope scope(ws);

    // Step 1: Build GF(2^32) subproduct tree for R_set -> R_deriv_rep and R_sys.
    SubproductTree<uint32_t> r_tree{};
    if (!build_subproduct_tree_coords_gf32(repair_coords, e0, r_tree, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        return false;
    }
    if (!eval_derivative_at_roots_gf32(r_tree, out.R_deriv_rep, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (out.R_deriv_rep[i] == 0u) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
    }
    fold_poly_to_coset_gf32(r_tree.root_poly(), r_tree.root_poly_len(), t, 0u, out.R_sys);
    lch_fft_scalar_gf32(out.R_sys, T_domain, 0u);

    // Step 2: Compute L_sys and L_rep.
    if (e0 == T_domain) {
        // Verify lost_sys is a permutation of [0, T_domain) with zero duplicates.
        Workspace::Scope dup_scope(ws);
        const size_t bitset_bytes = (static_cast<size_t>(T_domain) + 7u) >> 3u;
        uint8_t* seen_bits = ws.alloc_zeroed<uint8_t>(bitset_bytes);
        if (!seen_bits) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t idx = lost_sys[i];
            const uint8_t mask = static_cast<uint8_t>(1u << (idx & 7u));
            uint8_t& byte = seen_bits[idx >> 3u];
            if ((byte & mask) != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                return false;
            }
            byte = static_cast<uint8_t>(byte | mask);
        }
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = 1u;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            out.L_rep[i] = eval_s_omega(t, repair_coords[i]);
        }
        return true;
    }

    // Fastpath: if T_domain <= 65536, all L_0 roots live inside subfield GF(2^16)!
    // Use 1 AVX2 FWHT mod 65535 for L_sys + 1 GF(2^16) IFFT for novel-basis L(x),
    // then promote coefficients to GF(2^32) to evaluate L(omega_r) on R_tree!
    if (T_domain <= 65536u) {
        uint8_t* l_mask = ws.alloc_zeroed<uint8_t>(T_domain);
        uint16_t* l16_sys = ws.alloc<uint16_t>(T_domain);
        uint32_t* fwht_scr = ws.alloc<uint32_t>(size_t{2u} * T_domain);
        uint32_t* l32_poly = ws.alloc<uint32_t>(static_cast<size_t>(e0) + 1u);
        if (!l_mask || !l16_sys || !fwht_scr || !l32_poly) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            if (l_mask[lost_sys[i]] != 0u) {
                ws.rewind(start_mark);
                out = SwapRatioLocators<uint32_t>{};
                return false;
            }
            l_mask[lost_sys[i]] = 1u;
        }
        eval_locator_gf16_fwht(l_mask, T_domain, uint16_t{0u}, l16_sys, fwht_scr);
        for (uint32_t m = 0u; m < T_domain; ++m) {
            out.L_sys[m] = static_cast<uint32_t>(l16_sys[m]);
            if (l_mask[m] != 0u) {
                l16_sys[m] = 0u;
            }
        }
        lch_ifft_scalar_gf16(l16_sys, T_domain, uint16_t{0u});
        for (uint32_t k = 0u; k <= e0; ++k) {
            l32_poly[k] = static_cast<uint32_t>(l16_sys[k]);
        }
        if (!eval_multipoint_with_tree_gf32(l32_poly, static_cast<size_t>(e0) + 1u, r_tree, out.L_rep, ws)) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
        return true;
    }

    // Large Tier-3 domain (T_domain > 65536): full GF(2^32) subproduct tree for L_0.
    SubproductTree<uint32_t> l_tree{};
    uint32_t* dl_vals = ws.alloc<uint32_t>(e0);
    if (!dl_vals || !build_subproduct_tree_coords_gf32(lost_sys, e0, l_tree, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        return false;
    }
    fold_poly_to_coset_gf32(l_tree.root_poly(), l_tree.root_poly_len(), t, 0u, out.L_sys);
    lch_fft_scalar_gf32(out.L_sys, T_domain, 0u);
    if (!eval_derivative_at_roots_gf32(l_tree, dl_vals, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        return false;
    }
    for (uint32_t i = 0u; i < e0; ++i) {
        if (dl_vals[i] == 0u) {
            ws.rewind(start_mark);
            out = SwapRatioLocators<uint32_t>{};
            return false;
        }
        out.L_sys[lost_sys[i]] = dl_vals[i];
    }
    if (!eval_multipoint_with_tree_gf32(l_tree.root_poly(), l_tree.root_poly_len(), r_tree, out.L_rep, ws)) {
        ws.rewind(start_mark);
        out = SwapRatioLocators<uint32_t>{};
        return false;
    }
    return true;
}

size_t cauchy_burst_weights_workspace_bytes(Tier tier, uint32_t E) noexcept {
    const size_t elem_bytes = tier_planes(tier);
    if (elem_bytes == 0u) {
        return 0u;
    }
    const size_t out_bytes = sat_mul(sat_mul(7u, static_cast<size_t>(E)), elem_bytes);
    const size_t trees_bytes = sat_mul(2u, subproduct_tree_workspace_bytes(tier, E));
    return sat_align_up_ws(sat_add(sat_add(out_bytes, trees_bytes), 8192u));
}

bool compute_cauchy_burst_weights_gf8(const uint8_t* y_erased,
                                      const uint8_t* x_repairs,
                                      uint32_t E,
                                      CauchyBurstWeights<uint8_t>& out,
                                      Workspace& ws) noexcept {
    return compute_cauchy_burst_weights_t<uint8_t>(y_erased, x_repairs, E, out, ws);
}

bool compute_cauchy_burst_weights_gf16(const uint16_t* y_erased,
                                       const uint16_t* x_repairs,
                                       uint32_t E,
                                       CauchyBurstWeights<uint16_t>& out,
                                       Workspace& ws) noexcept {
    return compute_cauchy_burst_weights_t<uint16_t>(y_erased, x_repairs, E, out, ws);
}

bool compute_cauchy_burst_weights_gf32(const uint32_t* y_erased,
                                       const uint32_t* x_repairs,
                                       uint32_t E,
                                       CauchyBurstWeights<uint32_t>& out,
                                       Workspace& ws) noexcept {
    return compute_cauchy_burst_weights_t<uint32_t>(y_erased, x_repairs, E, out, ws);
}

}  // namespace cheetah::poly
