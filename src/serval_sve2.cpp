// SPDX-License-Identifier: BSD-3-Clause
#include "serval_sve2.hpp"
#include <arm_sve.h>

namespace serval_sve2 {
size_t vl_bytes() noexcept {
    return svcntb();
}

void multiply(uint8_t* dst, const uint8_t* src, size_t n,
              const uint8_t* lo, const uint8_t* hi, bool add) noexcept {
    const auto all = svptrue_b8();
    const auto l = svld1rq_u8(all, lo);
    const auto h = svld1rq_u8(all, hi);
    #pragma GCC unroll 4
    for (size_t i = 0; i < n; i += svcntb()) {
        const auto pg = svwhilelt_b8(i, n);
        const auto x = svld1_u8(pg, src + i);
        const auto a = svtbl_u8(l, svand_n_u8_x(all, x, 15));
        const auto b = svtbl_u8(h, svlsr_n_u8_x(all, x, 4));
        svst1_u8(pg, dst + i, add ? sveor3_u8(svld1_u8(pg, dst + i), a, b) : sveor_u8_x(all, a, b));
    }
}

// Five-row contiguous GF(2^8) update, first coefficient one and no initialization mask.
void r4(uint8_t* dst, const uint8_t* src, size_t n, const uint8_t* const* lut) noexcept {
    const auto all = svptrue_b8();
    const auto t0 = svld1rq_u8(all, lut[0]);
    const auto t1 = svld1rq_u8(all, lut[1]);
    const auto t2 = svld1rq_u8(all, lut[2]);
    const auto t3 = svld1rq_u8(all, lut[3]);
    const auto t4 = svld1rq_u8(all, lut[4]);
    const auto t5 = svld1rq_u8(all, lut[5]);
    const auto t6 = svld1rq_u8(all, lut[6]);
    const auto t7 = svld1rq_u8(all, lut[7]);
    for (size_t i = 0; i < n; i += svcntb()) {
        const auto pg = svwhilelt_b8(i, n);
        const auto x = svld1_u8(pg, src + i);
        const auto lo = svand_n_u8_x(all, x, 15);
        const auto hi = svlsr_n_u8_x(all, x, 4);
        svst1_u8(pg, dst + i, sveor_u8_x(pg, svld1_u8(pg, dst + i), x));
        svst1_u8(pg, dst + 1 * n + i, sveor3_u8(svld1_u8(pg, dst + 1 * n + i),
            svtbl_u8(t0, lo), svtbl_u8(t1, hi)));
        svst1_u8(pg, dst + 2 * n + i, sveor3_u8(svld1_u8(pg, dst + 2 * n + i),
            svtbl_u8(t2, lo), svtbl_u8(t3, hi)));
        svst1_u8(pg, dst + 3 * n + i, sveor3_u8(svld1_u8(pg, dst + 3 * n + i),
            svtbl_u8(t4, lo), svtbl_u8(t5, hi)));
        svst1_u8(pg, dst + 4 * n + i, sveor3_u8(svld1_u8(pg, dst + 4 * n + i),
            svtbl_u8(t6, lo), svtbl_u8(t7, hi)));
    }
}
}
