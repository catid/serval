#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <vector>

namespace exp_kernels {
namespace {

using namespace exp_tower;

void xor_buf_scalar(uint8_t* dst, const uint8_t* src, size_t nbytes) noexcept {
    for (size_t i = 0; i < nbytes; ++i) dst[i] ^= src[i];
}

void scale_gf8_scalar(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (c == 0) {
        std::memset(dst, 0, nbytes);
        return;
    }
    if (c == 1) {
        if (dst != src) std::memcpy(dst, src, nbytes);
        return;
    }
    for (size_t i = 0; i < nbytes; ++i) dst[i] = gf8_mul(src[i], c);
}

void mul_add_gf8_scalar(uint8_t* dst, const uint8_t* src, uint8_t c, size_t nbytes) noexcept {
    if (c == 0) return;
    if (c == 1) {
        xor_buf_scalar(dst, src, nbytes);
        return;
    }
    for (size_t i = 0; i < nbytes; ++i) dst[i] ^= gf8_mul(src[i], c);
}

void scale_gf16_scalar(uint8_t* d0, uint8_t* d1, const uint8_t* s0, const uint8_t* s1,
                       uint16_t c, size_t nbytes) noexcept {
    if (c == 0) {
        std::memset(d0, 0, nbytes);
        std::memset(d1, 0, nbytes);
        return;
    }
    if (c == 1) {
        if (d0 != s0) std::memcpy(d0, s0, nbytes);
        if (d1 != s1) std::memcpy(d1, s1, nbytes);
        return;
    }
    for (size_t i = 0; i < nbytes; ++i) {
        const uint16_t p = gf16_mul(gf16_pack(s0[i], s1[i]), c);
        d0[i] = gf16_lo(p);
        d1[i] = gf16_hi(p);
    }
}

void mul_add_gf16_scalar(uint8_t* d0, uint8_t* d1, const uint8_t* s0, const uint8_t* s1,
                         uint16_t c, size_t nbytes) noexcept {
    if (c == 0) return;
    if (c == 1) {
        xor_buf_scalar(d0, s0, nbytes);
        xor_buf_scalar(d1, s1, nbytes);
        return;
    }
    for (size_t i = 0; i < nbytes; ++i) {
        const uint16_t p = gf16_mul(gf16_pack(s0[i], s1[i]), c);
        d0[i] ^= gf16_lo(p);
        d1[i] ^= gf16_hi(p);
    }
}

void scale_gf32_scalar(uint8_t* const d[4], const uint8_t* const s[4],
                       uint32_t c, size_t nbytes) noexcept {
    if (c == 0) {
        for (int q = 0; q < 4; ++q) std::memset(d[q], 0, nbytes);
        return;
    }
    if (c == 1) {
        for (int q = 0; q < 4; ++q)
            if (d[q] != s[q]) std::memcpy(d[q], s[q], nbytes);
        return;
    }
    for (size_t i = 0; i < nbytes; ++i) {
        const uint32_t a = static_cast<uint32_t>(s[0][i]) |
                           (static_cast<uint32_t>(s[1][i]) << 8) |
                           (static_cast<uint32_t>(s[2][i]) << 16) |
                           (static_cast<uint32_t>(s[3][i]) << 24);
        const uint32_t p = gf32_mul(a, c);
        d[0][i] = static_cast<uint8_t>(p & 0xFFu);
        d[1][i] = static_cast<uint8_t>((p >> 8) & 0xFFu);
        d[2][i] = static_cast<uint8_t>((p >> 16) & 0xFFu);
        d[3][i] = static_cast<uint8_t>((p >> 24) & 0xFFu);
    }
}

void mul_add_gf32_scalar(uint8_t* const d[4], const uint8_t* const s[4],
                         uint32_t c, size_t nbytes) noexcept {
    if (c == 0) return;
    if (c == 1) {
        for (int q = 0; q < 4; ++q) xor_buf_scalar(d[q], s[q], nbytes);
        return;
    }
    for (size_t i = 0; i < nbytes; ++i) {
        const uint32_t a = static_cast<uint32_t>(s[0][i]) |
                           (static_cast<uint32_t>(s[1][i]) << 8) |
                           (static_cast<uint32_t>(s[2][i]) << 16) |
                           (static_cast<uint32_t>(s[3][i]) << 24);
        const uint32_t p = gf32_mul(a, c);
        d[0][i] ^= static_cast<uint8_t>(p & 0xFFu);
        d[1][i] ^= static_cast<uint8_t>((p >> 8) & 0xFFu);
        d[2][i] ^= static_cast<uint8_t>((p >> 16) & 0xFFu);
        d[3][i] ^= static_cast<uint8_t>((p >> 24) & 0xFFu);
    }
}

void matmul_gf8_scalar(uint8_t* dst_p0, size_t dst_stride, uint32_t num_dst,
                       const uint8_t* src_p0, size_t src_stride, uint32_t num_src,
                       const uint8_t* mat_rm, size_t byte_begin, size_t byte_end,
                       bool accumulate) noexcept {
    const size_t n = byte_end - byte_begin;
    for (uint32_t r = 0; r < num_dst; ++r) {
        uint8_t* d = dst_p0 + static_cast<size_t>(r) * dst_stride + byte_begin;
        if (!accumulate) std::memset(d, 0, n);
        for (uint32_t c = 0; c < num_src; ++c) {
            const uint8_t m = mat_rm[static_cast<size_t>(r) * num_src + c];
            if (m != 0) {
                mul_add_gf8_scalar(d, src_p0 + static_cast<size_t>(c) * src_stride + byte_begin, m, n);
            }
        }
    }
}

void matmul_gf16_scalar(PlaneSlab dst, uint32_t num_dst,
                        ConstPlaneSlab src, uint32_t num_src,
                        const uint16_t* mat_rm, size_t byte_begin, size_t byte_end,
                        bool accumulate) noexcept {
    const size_t n = byte_end - byte_begin;
    for (uint32_t r = 0; r < num_dst; ++r) {
        uint8_t* d0 = dst.p[0] + static_cast<size_t>(r) * dst.row_stride + byte_begin;
        uint8_t* d1 = dst.p[1] + static_cast<size_t>(r) * dst.row_stride + byte_begin;
        if (!accumulate) {
            std::memset(d0, 0, n);
            std::memset(d1, 0, n);
        }
        for (uint32_t c = 0; c < num_src; ++c) {
            const uint16_t m = mat_rm[static_cast<size_t>(r) * num_src + c];
            if (m != 0) {
                const uint8_t* s0 = src.p[0] + static_cast<size_t>(c) * src.row_stride + byte_begin;
                const uint8_t* s1 = src.p[1] + static_cast<size_t>(c) * src.row_stride + byte_begin;
                mul_add_gf16_scalar(d0, d1, s0, s1, m, n);
            }
        }
    }
}

void bfly_fwd_gf16_scalar(uint8_t* x0, uint8_t* x1, uint8_t* y0, uint8_t* y1,
                          uint16_t w, size_t nbytes) noexcept {
    if (w != 0) mul_add_gf16_scalar(x0, x1, y0, y1, w, nbytes);
    xor_buf_scalar(y0, x0, nbytes);
    xor_buf_scalar(y1, x1, nbytes);
}

void bfly_inv_gf16_scalar(uint8_t* x0, uint8_t* x1, uint8_t* y0, uint8_t* y1,
                          uint16_t w, size_t nbytes) noexcept {
    xor_buf_scalar(y0, x0, nbytes);
    xor_buf_scalar(y1, x1, nbytes);
    if (w != 0) mul_add_gf16_scalar(x0, x1, y0, y1, w, nbytes);
}

void fft_gf8_scalar(uint8_t* p0, size_t row_stride, uint32_t log_n, uint8_t shift,
                    size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    for (int st = static_cast<int>(log_n) - 1; st >= 0; --st) {
        const uint32_t half = 1u << st;
        const uint8_t s_shift = static_cast<uint8_t>(t.eval_s_j(static_cast<uint32_t>(st), shift));
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint8_t w = static_cast<uint8_t>(
                s_shift ^ t.eval_s_j_omega(static_cast<uint32_t>(st), base));
            for (uint32_t i = 0; i < half; ++i) {
                uint8_t* x = p0 + static_cast<size_t>(base + i) * row_stride + byte_begin;
                uint8_t* y = p0 + static_cast<size_t>(base + half + i) * row_stride + byte_begin;
                if (w != 0) mul_add_gf8_scalar(x, y, w, n);
                xor_buf_scalar(y, x, n);
            }
        }
    }
}

void ifft_gf8_scalar(uint8_t* p0, size_t row_stride, uint32_t log_n, uint8_t shift,
                     size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    for (uint32_t st = 0; st < log_n; ++st) {
        const uint32_t half = 1u << st;
        const uint8_t s_shift = static_cast<uint8_t>(t.eval_s_j(st, shift));
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint8_t w = static_cast<uint8_t>(s_shift ^ t.eval_s_j_omega(st, base));
            for (uint32_t i = 0; i < half; ++i) {
                uint8_t* x = p0 + static_cast<size_t>(base + i) * row_stride + byte_begin;
                uint8_t* y = p0 + static_cast<size_t>(base + half + i) * row_stride + byte_begin;
                xor_buf_scalar(y, x, n);
                if (w != 0) mul_add_gf8_scalar(x, y, w, n);
            }
        }
    }
}

void fft_gf16_scalar(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                     size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    for (int st = static_cast<int>(log_n) - 1; st >= 0; --st) {
        const uint32_t half = 1u << st;
        const uint16_t s_shift = static_cast<uint16_t>(t.eval_s_j(static_cast<uint32_t>(st), shift));
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint16_t w = static_cast<uint16_t>(
                s_shift ^ t.eval_s_j_omega(static_cast<uint32_t>(st), base));
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + byte_begin;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + byte_begin;
                bfly_fwd_gf16_scalar(slab.p[0] + ox, slab.p[1] + ox,
                                     slab.p[0] + oy, slab.p[1] + oy, w, n);
            }
        }
    }
}

void ifft_gf16_scalar(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                      size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    for (uint32_t st = 0; st < log_n; ++st) {
        const uint32_t half = 1u << st;
        const uint16_t s_shift = static_cast<uint16_t>(t.eval_s_j(st, shift));
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint16_t w = static_cast<uint16_t>(s_shift ^ t.eval_s_j_omega(st, base));
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + byte_begin;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + byte_begin;
                bfly_inv_gf16_scalar(slab.p[0] + ox, slab.p[1] + ox,
                                     slab.p[0] + oy, slab.p[1] + oy, w, n);
            }
        }
    }
}

void fft_gf32_scalar(PlaneSlab slab, uint32_t log_n, uint32_t shift,
                     size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    for (int st = static_cast<int>(log_n) - 1; st >= 0; --st) {
        const uint32_t half = 1u << st;
        const uint32_t s_shift = t.eval_s_j(static_cast<uint32_t>(st), shift);
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint32_t w = s_shift ^ t.eval_s_j_omega(static_cast<uint32_t>(st), base);
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + byte_begin;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + byte_begin;
                uint8_t* x[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* y[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                const uint8_t* yc[4] = {y[0], y[1], y[2], y[3]};
                if (w != 0) mul_add_gf32_scalar(x, yc, w, n);
                for (int q = 0; q < 4; ++q) xor_buf_scalar(y[q], x[q], n);
            }
        }
    }
}

void ifft_gf32_scalar(PlaneSlab slab, uint32_t log_n, uint32_t shift,
                      size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    for (uint32_t st = 0; st < log_n; ++st) {
        const uint32_t half = 1u << st;
        const uint32_t s_shift = t.eval_s_j(st, shift);
        for (uint32_t base = 0; base < N; base += 2u * half) {
            const uint32_t w = s_shift ^ t.eval_s_j_omega(st, base);
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + byte_begin;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + byte_begin;
                uint8_t* x[4] = {slab.p[0] + ox, slab.p[1] + ox, slab.p[2] + ox, slab.p[3] + ox};
                uint8_t* y[4] = {slab.p[0] + oy, slab.p[1] + oy, slab.p[2] + oy, slab.p[3] + oy};
                for (int q = 0; q < 4; ++q) xor_buf_scalar(y[q], x[q], n);
                const uint8_t* yc[4] = {y[0], y[1], y[2], y[3]};
                if (w != 0) mul_add_gf32_scalar(x, yc, w, n);
            }
        }
    }
}

void ifft_pruned_gf16_scalar(PlaneSlab slab, uint32_t log_n, uint16_t shift,
                             uint32_t valid_count, const uint8_t* active_mask,
                             size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    std::vector<uint8_t> act(N, 0);
    if (active_mask) {
        for (uint32_t i = 0; i < N; ++i) act[i] = active_mask[i] ? 1 : 0;
    } else {
        const uint32_t vc = std::min(valid_count, N);
        for (uint32_t i = 0; i < vc; ++i) act[i] = 1;
    }
    uint32_t cur_blocks = N;
    for (uint32_t st = 0; st < log_n; ++st) {
        const uint32_t half = 1u << st;
        const uint16_t s_shift = static_cast<uint16_t>(t.eval_s_j(st, shift));
        const uint32_t pairs = cur_blocks >> 1;
        for (uint32_t p = 0; p < pairs; ++p) {
            const uint8_t a_lo = act[2u * p];
            const uint8_t a_hi = act[2u * p + 1u];
            act[p] = static_cast<uint8_t>(a_lo | a_hi);
            if (!a_lo && !a_hi) continue;
            const uint32_t base = p * (2u * half);
            const uint16_t w = static_cast<uint16_t>(s_shift ^ t.eval_s_j_omega(st, base));
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * slab.row_stride + byte_begin;
                const size_t oy = static_cast<size_t>(base + half + i) * slab.row_stride + byte_begin;
                uint8_t* x0 = slab.p[0] + ox;
                uint8_t* x1 = slab.p[1] + ox;
                uint8_t* y0 = slab.p[0] + oy;
                uint8_t* y1 = slab.p[1] + oy;
                if (a_lo && a_hi) {
                    bfly_inv_gf16_scalar(x0, x1, y0, y1, w, n);
                } else if (a_lo) {
                    // y' == 0 -> y = x', x = (w ^ 1) * x'
                    std::memcpy(y0, x0, n);
                    std::memcpy(y1, x1, n);
                    scale_gf16_scalar(x0, x1, y0, y1, static_cast<uint16_t>(w ^ 1u), n);
                } else {
                    // x' == 0 -> y = y', x = w * y'
                    scale_gf16_scalar(x0, x1, y0, y1, w, n);
                }
            }
        }
        cur_blocks = pairs;
    }
    // If whole input was empty, zero all outputs
    if (!act[0]) {
        for (uint32_t i = 0; i < N; ++i) {
            std::memset(slab.p[0] + static_cast<size_t>(i) * slab.row_stride + byte_begin, 0, n);
            std::memset(slab.p[1] + static_cast<size_t>(i) * slab.row_stride + byte_begin, 0, n);
        }
    }
}

void fft_subcoset_gf16_scalar(PlaneSlab dst, ConstPlaneSlab src,
                              uint32_t log_n, uint32_t sub_log_n, uint32_t sub_offset,
                              uint16_t shift, size_t byte_begin, size_t byte_end) noexcept {
    const auto& t = tables();
    const size_t n = byte_end - byte_begin;
    if (sub_log_n == log_n) {
        const uint32_t N = 1u << log_n;
        for (uint32_t i = 0; i < N; ++i) {
            if (dst.p[0] != src.p[0] || dst.row_stride != src.row_stride) {
                std::memcpy(dst.p[0] + static_cast<size_t>(i) * dst.row_stride + byte_begin,
                            src.p[0] + static_cast<size_t>(i) * src.row_stride + byte_begin, n);
                std::memcpy(dst.p[1] + static_cast<size_t>(i) * dst.row_stride + byte_begin,
                            src.p[1] + static_cast<size_t>(i) * src.row_stride + byte_begin, n);
            }
        }
        fft_gf16_scalar(dst, log_n, shift, byte_begin, byte_end);
        return;
    }

    // First reduction stage reads from src -> writes half rows to dst
    const uint32_t first_st = log_n - 1u;
    const uint32_t first_half = 1u << first_st;
    {
        const uint16_t w0 = static_cast<uint16_t>(t.eval_s_j(first_st, shift));
        const uint16_t w = static_cast<uint16_t>(w0 ^ ((sub_offset >> first_st) & 1u));
        for (uint32_t i = 0; i < first_half; ++i) {
            const size_t ox = static_cast<size_t>(i) * src.row_stride + byte_begin;
            const size_t oy = static_cast<size_t>(first_half + i) * src.row_stride + byte_begin;
            const size_t od = static_cast<size_t>(i) * dst.row_stride + byte_begin;
            std::memcpy(dst.p[0] + od, src.p[0] + ox, n);
            std::memcpy(dst.p[1] + od, src.p[1] + ox, n);
            if (w != 0) mul_add_gf16_scalar(dst.p[0] + od, dst.p[1] + od, src.p[0] + oy, src.p[1] + oy, w, n);
        }
    }
    // Subsequent reduction stages in-place on dst
    for (int st = static_cast<int>(log_n) - 2; st >= static_cast<int>(sub_log_n); --st) {
        const uint32_t half = 1u << st;
        const uint32_t parent_base = sub_offset & ~((2u * half) - 1u);
        const uint16_t w0 = static_cast<uint16_t>(
            t.eval_s_j(static_cast<uint32_t>(st), shift) ^
            t.eval_s_j_omega(static_cast<uint32_t>(st), parent_base));
        const uint16_t w = static_cast<uint16_t>(w0 ^ ((sub_offset >> st) & 1u));
        for (uint32_t i = 0; i < half; ++i) {
            const size_t ox = static_cast<size_t>(i) * dst.row_stride + byte_begin;
            const size_t oy = static_cast<size_t>(half + i) * dst.row_stride + byte_begin;
            if (w != 0) mul_add_gf16_scalar(dst.p[0] + ox, dst.p[1] + ox, dst.p[0] + oy, dst.p[1] + oy, w, n);
        }
    }
    const uint16_t eff_shift = static_cast<uint16_t>(shift ^ t.omega16(sub_offset));
    fft_gf16_scalar(dst, sub_log_n, eff_shift, byte_begin, byte_end);
}

void fft_targets_rec_scalar(PlaneSlab out_dst, PlaneSlab work,
                            uint32_t st, uint32_t base, uint16_t shift,
                            const uint32_t* targets, uint32_t t_lo, uint32_t t_hi,
                            size_t byte_begin, size_t byte_end) noexcept {
    if (t_lo >= t_hi) return;
    const size_t n = byte_end - byte_begin;
    if (st == 0) {
        const size_t ow = static_cast<size_t>(base) * work.row_stride + byte_begin;
        const size_t od = static_cast<size_t>(t_lo) * out_dst.row_stride + byte_begin;
        std::memcpy(out_dst.p[0] + od, work.p[0] + ow, n);
        std::memcpy(out_dst.p[1] + od, work.p[1] + ow, n);
        return;
    }
    const auto& t = tables();
    const uint32_t half = 1u << (st - 1u);
    const uint32_t split_pt = base + half;
    uint32_t mid = t_lo;
    while (mid < t_hi && targets[mid] < split_pt) ++mid;

    const uint16_t w = static_cast<uint16_t>(
        t.eval_s_j(st - 1u, shift) ^ t.eval_s_j_omega(st - 1u, base));

    const bool need_lo = (mid > t_lo);
    const bool need_hi = (mid < t_hi);
    if (need_lo && need_hi) {
        for (uint32_t i = 0; i < half; ++i) {
            const size_t ox = static_cast<size_t>(base + i) * work.row_stride + byte_begin;
            const size_t oy = static_cast<size_t>(base + half + i) * work.row_stride + byte_begin;
            bfly_fwd_gf16_scalar(work.p[0] + ox, work.p[1] + ox,
                                 work.p[0] + oy, work.p[1] + oy, w, n);
        }
        fft_targets_rec_scalar(out_dst, work, st - 1u, base, shift, targets, t_lo, mid, byte_begin, byte_end);
        fft_targets_rec_scalar(out_dst, work, st - 1u, base + half, shift, targets, mid, t_hi, byte_begin, byte_end);
    } else if (need_lo) {
        if (w != 0) {
            for (uint32_t i = 0; i < half; ++i) {
                const size_t ox = static_cast<size_t>(base + i) * work.row_stride + byte_begin;
                const size_t oy = static_cast<size_t>(base + half + i) * work.row_stride + byte_begin;
                mul_add_gf16_scalar(work.p[0] + ox, work.p[1] + ox, work.p[0] + oy, work.p[1] + oy, w, n);
            }
        }
        fft_targets_rec_scalar(out_dst, work, st - 1u, base, shift, targets, t_lo, mid, byte_begin, byte_end);
    } else {
        const uint16_t w1 = static_cast<uint16_t>(w ^ 1u);
        for (uint32_t i = 0; i < half; ++i) {
            const size_t ox = static_cast<size_t>(base + i) * work.row_stride + byte_begin;
            const size_t oy = static_cast<size_t>(base + half + i) * work.row_stride + byte_begin;
            // y' = x ^ (w ^ 1) * y
            if (w1 == 0) {
                std::memcpy(work.p[0] + oy, work.p[0] + ox, n);
                std::memcpy(work.p[1] + oy, work.p[1] + ox, n);
            } else {
                scale_gf16_scalar(work.p[0] + oy, work.p[1] + oy, work.p[0] + oy, work.p[1] + oy, w1, n);
                xor_buf_scalar(work.p[0] + oy, work.p[0] + ox, n);
                xor_buf_scalar(work.p[1] + oy, work.p[1] + ox, n);
            }
        }
        fft_targets_rec_scalar(out_dst, work, st - 1u, base + half, shift, targets, mid, t_hi, byte_begin, byte_end);
    }
}

void fft_targets_gf16_scalar(PlaneSlab out_dst, PlaneSlab work, ConstPlaneSlab src,
                             uint32_t log_n, uint16_t shift,
                             const uint32_t* sorted_targets, uint32_t num_targets,
                             size_t byte_begin, size_t byte_end) noexcept {
    if (num_targets == 0) return;
    const uint32_t N = 1u << log_n;
    const size_t n = byte_end - byte_begin;
    for (uint32_t i = 0; i < N; ++i) {
        if (work.p[0] != src.p[0] || work.row_stride != src.row_stride) {
            std::memcpy(work.p[0] + static_cast<size_t>(i) * work.row_stride + byte_begin,
                        src.p[0] + static_cast<size_t>(i) * src.row_stride + byte_begin, n);
            std::memcpy(work.p[1] + static_cast<size_t>(i) * work.row_stride + byte_begin,
                        src.p[1] + static_cast<size_t>(i) * src.row_stride + byte_begin, n);
        }
    }
    fft_targets_rec_scalar(out_dst, work, log_n, 0, shift, sorted_targets, 0, num_targets, byte_begin, byte_end);
}

void deriv_novel_rec_scalar(uint8_t* p0, size_t row_stride, uint32_t base, uint32_t len,
                            size_t byte_begin, size_t n) noexcept {
    if (len <= 1u) {
        if (len == 1u) std::memset(p0 + static_cast<size_t>(base) * row_stride + byte_begin, 0, n);
        return;
    }
    const uint32_t half = 1u << (31u - static_cast<uint32_t>(std::countl_zero(len - 1u)));
    deriv_novel_rec_scalar(p0, row_stride, base, half, byte_begin, n);
    const uint32_t hi_len = len - half;
    for (uint32_t i = 0; i < hi_len; ++i) {
        xor_buf_scalar(p0 + static_cast<size_t>(base + i) * row_stride + byte_begin,
                       p0 + static_cast<size_t>(base + half + i) * row_stride + byte_begin, n);
    }
    deriv_novel_rec_scalar(p0, row_stride, base + half, hi_len, byte_begin, n);
}

void deriv_novel_plane_scalar(uint8_t* p0, size_t row_stride, uint32_t len,
                              size_t byte_begin, size_t byte_end) noexcept {
    deriv_novel_rec_scalar(p0, row_stride, 0, len, byte_begin, byte_end - byte_begin);
}

const KernelTable kScalarTable = {
    Isa::Scalar,
    "Scalar",
    xor_buf_scalar,
    scale_gf8_scalar,
    mul_add_gf8_scalar,
    scale_gf16_scalar,
    mul_add_gf16_scalar,
    scale_gf32_scalar,
    mul_add_gf32_scalar,
    matmul_gf8_scalar,
    matmul_gf16_scalar,
    fft_gf8_scalar,
    ifft_gf8_scalar,
    fft_gf16_scalar,
    ifft_gf16_scalar,
    fft_gf32_scalar,
    ifft_gf32_scalar,
    ifft_pruned_gf16_scalar,
    fft_subcoset_gf16_scalar,
    fft_targets_gf16_scalar,
    deriv_novel_plane_scalar,
    bfly_fwd_gf16_scalar,
    bfly_inv_gf16_scalar,
};

}  // namespace

const KernelTable& get_scalar() noexcept { return kScalarTable; }

}  // namespace exp_kernels
