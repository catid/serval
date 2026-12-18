// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Separate Translation Unit for Track-A `D2_Control_B_AA_Check` (`P2-6`):
// Ensures `D2_VirtualPerm_RREF` (TU A) and `D2_Control_B_AA_Check` (TU B) emit
// two genuinely independent compiled machine-code symbols (`-fno-lto`), auditing
// both temporal drift and cross-symbol instruction-alignment variance.

#include "serval_uep_track_a_types.hpp"

#include <utility>

namespace serval_uep_eval {
namespace {
const Gf256Simd g_ctrl_gf{};
}  // namespace

bool solve_d2_virtual_perm_rref_control_b(const CohortProblem& p, DecArena& a) noexcept {
    uint32_t m = 0u;
    for (uint32_t c = 0u; c < p.n_cols; ++c) {
        if (p.is_lost[c]) a.unk_cols[m++] = c;
    }
    if (m == 0u) return true;

    for (uint32_t r = 0u; r < p.n_rep; ++r) {
        a.row_ptr[r] = r;
        uint16_t qb = p.rep_active_b[r];
        std::memcpy(a.piv_rhs[r], p.rep_wire.data() + static_cast<size_t>(r) * kMaxPktStride, qb);
        std::memset(a.piv_rhs[r] + qb, 0, kMaxPktStride - qb);
        std::memset(a.coeffs[r], 0, m);

        for (uint32_t c = 0u; c < p.rep_cov_cols[r]; ++c) {
            const uint8_t cf = prob_coeff_shared(g_ctrl_gf, p, r, c);
            if (!p.is_lost[c]) {
                const uint16_t sb = static_cast<uint16_t>(((2u + p.pkt_len[c] + 63u) / 64u) * 64u);
                if (sb > qb) qb = sb;
                g_ctrl_gf.mul_add(a.piv_rhs[r], p.src_truth.data() + static_cast<size_t>(c) * kMaxPktStride, cf, sb);
            }
        }
        for (uint32_t j = 0u; j < m; ++j) {
            if (a.unk_cols[j] < p.rep_cov_cols[r]) {
                a.coeffs[r][j] = prob_coeff_shared(g_ctrl_gf, p, r, a.unk_cols[j]);
            }
        }
        a.row_b[r] = qb;
    }

    for (uint32_t col = 0u; col < m; ++col) {
        int32_t sel = -1;
        for (uint32_t r = col; r < p.n_rep; ++r) {
            if (a.coeffs[a.row_ptr[r]][col] != 0u) {
                sel = static_cast<int32_t>(r);
                break;
            }
        }
        if (sel < 0) return false;
        if (static_cast<uint32_t>(sel) != col) {
            std::swap(a.row_ptr[col], a.row_ptr[static_cast<uint32_t>(sel)]);
        }
        const uint32_t pr = a.row_ptr[col];
        const uint8_t inv = g_ctrl_gf.inv_tbl[a.coeffs[pr][col]];
        for (uint32_t u = col; u < m; ++u) a.coeffs[pr][u] = g_ctrl_gf.mul(a.coeffs[pr][u], inv);
        g_ctrl_gf.scale(a.piv_rhs[pr], inv, a.row_b[pr]);

        for (uint32_t r2 = 0u; r2 < p.n_rep; ++r2) {
            if (r2 == col) continue;
            const uint32_t rr = a.row_ptr[r2];
            const uint8_t f = a.coeffs[rr][col];
            if (f != 0u) {
                for (uint32_t u = col; u < m; ++u) a.coeffs[rr][u] ^= g_ctrl_gf.mul(f, a.coeffs[pr][u]);
                if (a.row_b[pr] > a.row_b[rr]) a.row_b[rr] = a.row_b[pr];
                g_ctrl_gf.mul_add(a.piv_rhs[rr], a.piv_rhs[pr], f, a.row_b[pr]);
            }
        }
    }

    for (uint32_t j = 0u; j < m; ++j) {
        std::memcpy(a.out_slots[a.unk_cols[j]], a.piv_rhs[a.row_ptr[j]], kMaxPktStride);
    }
    return true;
}

}  // namespace serval_uep_eval
