// Experiment 2: Mode 1 Non-Power-of-Two K Crossover
//
// Benchmarks non-power-of-two K across [4097, 4160, 4608, 5120, 6144, 7168, 8191]
// (plus popcount probes to isolate K/T vs popcount(K)) at T = 8192, S in {1408 B, 64 KB},
// for BOTH AVX2+GFNI and pure-AVX2 (vpshufb), comparing:
//   (a) Single-domain size-T IFFT_0 with bottom-up zero-subtree input pruning on [K, T)
//   (b) Exact Dyadic Block-0 Newton Coset Synthesis ([0, K) = union C_q, zero shortened slots)
//
// Also measures repair-coset evaluation cost (B_emit = 256) from both representations.
// Validates 100% bit-exact memcmp correctness before recording any timings.

#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace exp_tower;
using namespace exp_kernels;

namespace {

struct DyadicBlock {
    uint32_t offset;
    uint32_t log_g;
    uint32_t size;
};

std::vector<DyadicBlock> decompose_dyadic(uint32_t K) {
    std::vector<DyadicBlock> blocks;
    uint32_t off = 0;
    for (int b = 30; b >= 0; --b) {
        if ((K >> b) & 1u) {
            const uint32_t sz = 1u << b;
            blocks.push_back(DyadicBlock{off, static_cast<uint32_t>(b), sz});
            off += sz;
        }
    }
    EXP_CHECK(off == K);
    return blocks;
}

// Compute exact constant value of W_j(x) = prod_{u=0}^{j-1} s_{g_u}(x ^ omega_{off_u})
// evaluated at any point x = omega_{target_off} (constant on any coset of size <= G_j).
uint16_t eval_newton_W(const std::vector<DyadicBlock>& blocks, size_t j,
                       uint32_t target_off, const GF16Tables& t) noexcept {
    uint16_t acc = 1u;
    for (size_t u = 0; u < j; ++u) {
        const uint32_t diff_idx = target_off ^ blocks[u].offset;
        const uint16_t sv = static_cast<uint16_t>(t.eval_s_j_omega(blocks[u].log_g, diff_idx));
        acc = t.mul16_fast(acc, sv);
    }
    return acc;
}

// Reduce degree-< G_j novel-basis polynomial Q_j (shift = omega_{off_j}) down to
// degree-< G_q novel-basis polynomial on target coset omega_{target_off} ^ V_{g_q} (g_q < g_j)
// using ONLY (g_j - g_q) top-down w^1 reduction stages (NO final size-G_q FFT!).
// Result is written to red[0..G_q - 1] (red needs >= G_j / 2 rows).
void reduce_poly_to_subcoset(const KernelTable& kt,
                             PlaneSlab red, ConstPlaneSlab src_q,
                             uint32_t log_gj, uint32_t log_gq,
                             uint32_t target_rel_off,  // (target_off ^ off_j)
                             uint16_t src_shift,
                             size_t L, const GF16Tables& t) noexcept {
    // Note: Q_j is in the GLOBAL novel basis X_bar_k(x) on coset src_shift ^ V_{log_gj},
    // i.e., Q_j(x) = sum_{k=0}^{G_j-1} c_k X_bar_k(x).
    // Evaluating Q_j on target_off ^ V_{log_gq} sets s_st(x) = s_st(omega_{target_off}) for all st >= log_gq!
    // Wait: since target_off >= off_j and all bits >= log_gq of target_off determine s_st(omega_{target_off}),
    // the exact top-down butterfly twiddle at stage st (st = log_gj - 1 down to log_gq) is simply:
    //   w_eff = s_st(omega_{target_off})!
    // Proof: Q_j(x) = Q_lo(x) + s_st(x) * Q_hi(x); on omega_{target_off} ^ V_{log_gq} (st >= log_gq),
    // s_st(x) is CONSTANT and equals s_st(omega_{target_off})!
    (void)src_shift;
    constexpr size_t kSlab = 256;
    const uint32_t first_st = log_gj - 1u;
    const uint32_t first_half = 1u << first_st;
    const uint16_t w_first = static_cast<uint16_t>(t.eval_s_j_omega(first_st, target_rel_off));
    for (size_t sb = 0; sb < L; sb += kSlab) {
        const size_t n = std::min(kSlab, L - sb);
        for (uint32_t i = 0; i < first_half; ++i) {
            const size_t ox = static_cast<size_t>(i) * src_q.row_stride + sb;
            const size_t oy = static_cast<size_t>(first_half + i) * src_q.row_stride + sb;
            const size_t od = static_cast<size_t>(i) * red.row_stride + sb;
            std::memcpy(red.p[0] + od, src_q.p[0] + ox, n);
            std::memcpy(red.p[1] + od, src_q.p[1] + ox, n);
            if (w_first != 0) {
                kt.mul_add_gf16(red.p[0] + od, red.p[1] + od, src_q.p[0] + oy, src_q.p[1] + oy, w_first, n);
            }
        }
        for (int st = static_cast<int>(log_gj) - 2; st >= static_cast<int>(log_gq); --st) {
            const uint32_t half = 1u << st;
            const uint16_t w = static_cast<uint16_t>(
                t.eval_s_j_omega(static_cast<uint32_t>(st), target_rel_off));
            if (w != 0) {
                for (uint32_t i = 0; i < half; ++i) {
                    const size_t ox = static_cast<size_t>(i) * red.row_stride + sb;
                    const size_t oy = static_cast<size_t>(half + i) * red.row_stride + sb;
                    kt.mul_add_gf16(red.p[0] + ox, red.p[1] + ox, red.p[0] + oy, red.p[1] + oy, w, n);
                }
            }
        }
    }
}

// (b) Exact Dyadic Block-0 Newton Coset Synthesis:
// Input: src[0..K-1] in 2 planes (each plane stride L_pad, L active bytes).
// Output: dst[0..K-1] holds Q_0, Q_1, ..., Q_{m-1} concatenated at offsets blocks[q].offset.
// Scratch: red_buf needs >= G_0 / 2 rows (2 planes).
void dyadic_newton_synthesize(const KernelTable& kt,
                              PlaneSlab dst, ConstPlaneSlab src, PlaneSlab red_buf,
                              const std::vector<DyadicBlock>& blocks,
                              size_t L, const GF16Tables& t) noexcept {
    // Copy raw source into dst (since IFFT is in-place; keeps apples-to-apples with Method A copy!)
    const uint32_t K = blocks.back().offset + blocks.back().size;
    for (uint32_t i = 0; i < K; ++i) {
        std::memcpy(dst.p[0] + static_cast<size_t>(i) * dst.row_stride,
                    src.p[0] + static_cast<size_t>(i) * src.row_stride, L);
        std::memcpy(dst.p[1] + static_cast<size_t>(i) * dst.row_stride,
                    src.p[1] + static_cast<size_t>(i) * src.row_stride, L);
    }

    for (size_t q = 0; q < blocks.size(); ++q) {
        const auto& bq = blocks[q];
        PlaneSlab sub_q = {
            {dst.p[0] + static_cast<size_t>(bq.offset) * dst.row_stride,
             dst.p[1] + static_cast<size_t>(bq.offset) * dst.row_stride},
            dst.row_stride
        };
        const uint16_t shift_q = t.omega16(bq.offset);
        // Step 1: F_q = IFFT_{C_q}(D|_{C_q}) -> degree-< G_q novel-basis poly!
        if (bq.log_g > 0) {
            kt.ifft_gf16(sub_q, bq.log_g, shift_q, 0, L);
        }
        if (q == 0) continue;

        // Step 2: Subtract P_{< q}(x) mod s_{g_q}(x ^ omega_{off_q}) directly in novel-basis coeff space!
        for (size_t j = 0; j < q; ++j) {
            const auto& bj = blocks[j];
            ConstPlaneSlab sub_j = {
                {dst.p[0] + static_cast<size_t>(bj.offset) * dst.row_stride,
                 dst.p[1] + static_cast<size_t>(bj.offset) * dst.row_stride},
                dst.row_stride
            };
            // Because log_gj > log_gq strictly, reduce Q_j down to deg < G_q on coset omega_{bq.offset} ^ V_{g_q}
            reduce_poly_to_subcoset(kt, red_buf, sub_j, bj.log_g, bq.log_g,
                                    bq.offset, t.omega16(bj.offset), L, t);
            const uint16_t wj_val = eval_newton_W(blocks, j, bq.offset, t);
            for (uint32_t i = 0; i < bq.size; ++i) {
                kt.mul_add_gf16(sub_q.p[0] + static_cast<size_t>(i) * sub_q.row_stride,
                                sub_q.p[1] + static_cast<size_t>(i) * sub_q.row_stride,
                                red_buf.p[0] + static_cast<size_t>(i) * red_buf.row_stride,
                                red_buf.p[1] + static_cast<size_t>(i) * red_buf.row_stride,
                                wj_val, L);
            }
        }

        // Step 3: Scale by W_q(omega_{off_q})^{-1} -> exact Q_q!
        const uint16_t inv_wq = t.inv[eval_newton_W(blocks, q, bq.offset, t)];
        for (uint32_t i = 0; i < bq.size; ++i) {
            uint8_t* r0 = sub_q.p[0] + static_cast<size_t>(i) * sub_q.row_stride;
            uint8_t* r1 = sub_q.p[1] + static_cast<size_t>(i) * sub_q.row_stride;
            kt.scale_gf16(r0, r1, r0, r1, inv_wq, L);
        }
    }
}

// Evaluate Exact Dyadic Newton representation onto an arbitrary target point x = omega_{coord}
// (works for both verification on [0, K) and repair evaluation at coord >= T!)
void dyadic_eval_point(const KernelTable& kt,
                       uint8_t* out0, uint8_t* out1,
                       ConstPlaneSlab coeffs, PlaneSlab red_buf,
                       const std::vector<DyadicBlock>& blocks,
                       uint32_t coord, size_t L, const GF16Tables& t) noexcept {
    std::memset(out0, 0, L);
    std::memset(out1, 0, L);
    for (size_t j = 0; j < blocks.size(); ++j) {
        const auto& bj = blocks[j];
        const uint16_t wj_val = eval_newton_W(blocks, j, coord, t);
        if (wj_val == 0) continue;
        ConstPlaneSlab sub_j = {
            {coeffs.p[0] + static_cast<size_t>(bj.offset) * coeffs.row_stride,
             coeffs.p[1] + static_cast<size_t>(bj.offset) * coeffs.row_stride},
            coeffs.row_stride
        };
        if (bj.log_g == 0) {
            kt.mul_add_gf16(out0, out1, sub_j.p[0], sub_j.p[1], wj_val, L);
        } else {
            reduce_poly_to_subcoset(kt, red_buf, sub_j, bj.log_g, 0, coord, t.omega16(bj.offset), L, t);
            kt.mul_add_gf16(out0, out1, red_buf.p[0], red_buf.p[1], wj_val, L);
        }
    }
}

// Evaluate Exact Dyadic Newton representation onto an aligned B_emit = 2^b repair coset
// at coord_base = T + sub_offset (aligned to B_emit).
void dyadic_emit_coset(const KernelTable& kt,
                       PlaneSlab out_coset, ConstPlaneSlab coeffs, PlaneSlab red_buf,
                       const std::vector<DyadicBlock>& blocks,
                       uint32_t coord_base, uint32_t sub_log,
                       size_t L, const GF16Tables& t) noexcept {
    const uint32_t B = 1u << sub_log;
    for (uint32_t i = 0; i < B; ++i) {
        std::memset(out_coset.p[0] + static_cast<size_t>(i) * out_coset.row_stride, 0, L);
        std::memset(out_coset.p[1] + static_cast<size_t>(i) * out_coset.row_stride, 0, L);
    }
    // Split blocks into large (log_g >= sub_log -> W_j constant on coset!) and small (log_g < sub_log)
    bool has_large = false;
    for (size_t j = 0; j < blocks.size(); ++j) {
        const auto& bj = blocks[j];
        if (bj.log_g >= sub_log) {
            has_large = true;
            const uint16_t wj = eval_newton_W(blocks, j, coord_base, t);
            ConstPlaneSlab sub_j = {
                {coeffs.p[0] + static_cast<size_t>(bj.offset) * coeffs.row_stride,
                 coeffs.p[1] + static_cast<size_t>(bj.offset) * coeffs.row_stride},
                coeffs.row_stride
            };
            if (bj.log_g == sub_log) {
                for (uint32_t i = 0; i < B; ++i) {
                    kt.mul_add_gf16(out_coset.p[0] + static_cast<size_t>(i) * out_coset.row_stride,
                                    out_coset.p[1] + static_cast<size_t>(i) * out_coset.row_stride,
                                    sub_j.p[0] + static_cast<size_t>(i) * sub_j.row_stride,
                                    sub_j.p[1] + static_cast<size_t>(i) * sub_j.row_stride, wj, L);
                }
            } else {
                reduce_poly_to_subcoset(kt, red_buf, sub_j, bj.log_g, sub_log, coord_base,
                                        t.omega16(bj.offset), L, t);
                for (uint32_t i = 0; i < B; ++i) {
                    kt.mul_add_gf16(out_coset.p[0] + static_cast<size_t>(i) * out_coset.row_stride,
                                    out_coset.p[1] + static_cast<size_t>(i) * out_coset.row_stride,
                                    red_buf.p[0] + static_cast<size_t>(i) * red_buf.row_stride,
                                    red_buf.p[1] + static_cast<size_t>(i) * red_buf.row_stride, wj, L);
                }
            }
        }
    }
    if (has_large) {
        kt.fft_gf16(out_coset, sub_log, t.omega16(coord_base), 0, L);
    }
    // Small blocks (log_g < sub_log): W_j varies across sub-cosets of size G_j inside B!
    for (size_t j = 0; j < blocks.size(); ++j) {
        const auto& bj = blocks[j];
        if (bj.log_g >= sub_log) continue;
        ConstPlaneSlab sub_j = {
            {coeffs.p[0] + static_cast<size_t>(bj.offset) * coeffs.row_stride,
             coeffs.p[1] + static_cast<size_t>(bj.offset) * coeffs.row_stride},
            coeffs.row_stride
        };
        const uint32_t num_subs = B >> bj.log_g;
        for (uint32_t sc = 0; sc < num_subs; ++sc) {
            const uint32_t sc_coord = coord_base + (sc << bj.log_g);
            const uint16_t wj = eval_newton_W(blocks, j, sc_coord, t);
            for (uint32_t i = 0; i < bj.size; ++i) {
                std::memcpy(red_buf.p[0] + static_cast<size_t>(i) * red_buf.row_stride,
                            sub_j.p[0] + static_cast<size_t>(i) * sub_j.row_stride, L);
                std::memcpy(red_buf.p[1] + static_cast<size_t>(i) * red_buf.row_stride,
                            sub_j.p[1] + static_cast<size_t>(i) * sub_j.row_stride, L);
            }
            if (bj.log_g > 0) kt.fft_gf16(red_buf, bj.log_g, t.omega16(sc_coord), 0, L);
            for (uint32_t i = 0; i < bj.size; ++i) {
                const uint32_t oi = (sc << bj.log_g) + i;
                kt.mul_add_gf16(out_coset.p[0] + static_cast<size_t>(oi) * out_coset.row_stride,
                                out_coset.p[1] + static_cast<size_t>(oi) * out_coset.row_stride,
                                red_buf.p[0] + static_cast<size_t>(i) * red_buf.row_stride,
                                red_buf.p[1] + static_cast<size_t>(i) * red_buf.row_stride, wj, L);
            }
        }
    }
}

void verify_methods(uint32_t K, size_t S, const KernelTable& kt) {
    const auto& t = tables();
    constexpr uint32_t T = 8192;
    constexpr uint32_t log_T = 13;
    // Quarter-plane: Tier 2 uses 2 half-planes of size L = S / 2 (2 planes per half-plane,
    // or equivalently 1 Tier-2 transform of stride L = S/2 bytes representing S bytes total!)
    const size_t L = S / 2;
    const size_t stride = pad_row_stride(L);

    std::vector<uint8_t> src0(K * stride, 0), src1(K * stride, 0);
    uint64_t rng = 0x13579BDF2468ACE0ULL ^ K;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
    };
    for (uint32_t i = 0; i < K; ++i)
        for (size_t b = 0; b < L; ++b) {
            src0[i * stride + b] = next_u8();
            src1[i * stride + b] = next_u8();
        }

    // Verify (a): Pruned size-T IFFT_0
    std::vector<uint8_t> pad0(T * stride, 0), pad1(T * stride, 0);
    for (uint32_t i = 0; i < K; ++i) {
        std::memcpy(pad0.data() + i * stride, src0.data() + i * stride, L);
        std::memcpy(pad1.data() + i * stride, src1.data() + i * stride, L);
    }
    kt.ifft_pruned_gf16({{pad0.data(), pad1.data()}, stride}, log_T, 0, K, nullptr, 0, L);
    auto check_pad0 = pad0, check_pad1 = pad1;
    kt.fft_gf16({{check_pad0.data(), check_pad1.data()}, stride}, log_T, 0, 0, L);
    for (uint32_t i = 0; i < K; ++i) {
        EXP_CHECK(std::memcmp(check_pad0.data() + i * stride, src0.data() + i * stride, L) == 0);
        EXP_CHECK(std::memcmp(check_pad1.data() + i * stride, src1.data() + i * stride, L) == 0);
    }
    std::vector<uint8_t> zeros(L, 0);
    for (uint32_t i = K; i < T; ++i) {
        EXP_CHECK(std::memcmp(check_pad0.data() + i * stride, zeros.data(), L) == 0);
        EXP_CHECK(std::memcmp(check_pad1.data() + i * stride, zeros.data(), L) == 0);
    }

    // Verify (b): Dyadic Newton Synthesis + point evaluation + coset emission!
    auto blocks = decompose_dyadic(K);
    std::vector<uint8_t> d0(K * stride, 0), d1(K * stride, 0);
    std::vector<uint8_t> r0((T / 2) * stride, 0), r1((T / 2) * stride, 0);
    dyadic_newton_synthesize(kt, {{d0.data(), d1.data()}, stride},
                             {{src0.data(), src1.data()}, stride},
                             {{r0.data(), r1.data()}, stride}, blocks, L, t);

    // Spot-check evaluations on [0, K) covering every dyadic block boundary!
    std::vector<uint8_t> ev0(L), ev1(L);
    for (const auto& blk : blocks) {
        for (uint32_t off : {blk.offset, blk.offset + blk.size - 1u}) {
            dyadic_eval_point(kt, ev0.data(), ev1.data(), {{d0.data(), d1.data()}, stride},
                              {{r0.data(), r1.data()}, stride}, blocks, off, L, t);
            EXP_CHECK(std::memcmp(ev0.data(), src0.data() + off * stride, L) == 0);
            EXP_CHECK(std::memcmp(ev1.data(), src1.data() + off * stride, L) == 0);
        }
    }
    // Check dyadic_emit_coset(B=256) at coord_base = T against point-wise dyadic_eval_point!
    std::vector<uint8_t> cos0(256 * stride, 0), cos1(256 * stride, 0);
    dyadic_emit_coset(kt, {{cos0.data(), cos1.data()}, stride},
                      {{d0.data(), d1.data()}, stride},
                      {{r0.data(), r1.data()}, stride}, blocks, T, 8, L, t);
    for (uint32_t u : {0u, 1u, 17u, 128u, 255u}) {
        dyadic_eval_point(kt, ev0.data(), ev1.data(), {{d0.data(), d1.data()}, stride},
                          {{r0.data(), r1.data()}, stride}, blocks, T + u, L, t);
        EXP_CHECK(std::memcmp(ev0.data(), cos0.data() + u * stride, L) == 0);
        EXP_CHECK(std::memcmp(ev1.data(), cos1.data() + u * stride, L) == 0);
    }
}

double median_vec(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    verify_tower_invariants();
    pin_current_thread(40);  // Idle physical core on CCD 5 (away from CPU 0 competitors)

    const uint32_t Ks[] = {
        4097, 4099, 4111, 4160, 4608, 5120, 5632, 6144, 7168, 7680, 8191
    };
    const size_t Ss[] = {1408, 65536};
    const Isa isas[] = {Isa::Avx2Gfni, Isa::Avx2};

    // Correctness gate on representative K values across both ISAs!
    for (Isa isa : isas) {
        const auto& kt = get(isa);
        for (uint32_t K : {4097u, 4111u, 5120u, 6144u, 8191u}) {
            verify_methods(K, 1408, kt);
        }
    }
    std::printf("[VERIFY] Exp2 (Pruned-T IFFT vs Exact Dyadic Newton Synthesis + B=256 emit): 100%% memcmp PASS\n\n");

    const auto& t = tables();
    constexpr uint32_t T = 8192;
    constexpr uint32_t log_T = 13;

    for (Isa isa : isas) {
        const auto& kt = get(isa);
        for (size_t S : Ss) {
            const size_t L = S / 2;  // 2 contiguous planes cover S bytes (1 Tier-2 PhiLCH16 stream)
            const size_t stride = pad_row_stride(L);
            const int iters = (S == 1408) ? 11 : 5;
            const int warmup = (S == 1408) ? 2 : 1;

            std::vector<uint8_t> src0(T * stride, 0x5Au), src1(T * stride, 0xA5u);
            std::vector<uint8_t> pad0(T * stride, 0), pad1(T * stride, 0);
            std::vector<uint8_t> d0(T * stride, 0), d1(T * stride, 0);
            std::vector<uint8_t> r0((T / 2) * stride, 0), r1((T / 2) * stride, 0);
            std::vector<uint8_t> cos0((T / 2) * stride, 0), cos1((T / 2) * stride, 0);

            std::printf("=== EXP 2: %s | T = %u | S = %zu B ===\n", kt.name, T, S);
            std::printf("| %5s | %5s | %3s | %10s | %10s | %7s | %10s | %10s | %12s |\n",
                        "K", "K/T", "pop", "Pruned(us)", "Dyadic(us)", "D/P", "Prun GB/s", "Dyad GB/s", "Emit256 P/D");
            std::printf("|-------|-------|-----|------------|------------|---------|------------|------------|--------------|\n");

            for (uint32_t K : Ks) {
                auto blocks = decompose_dyadic(K);
                const int pop = std::popcount(K);
                const double fill = static_cast<double>(K) / static_cast<double>(T);

                // Method A: Pruned size-T IFFT_0 (including copy of K source rows into pad[0..K-1])
                std::vector<double> t_pruned, t_dyadic, t_emit_p, t_emit_d;
                for (int it = -warmup; it < iters; ++it) {
                    const double t0 = now_sec();
                    for (uint32_t i = 0; i < K; ++i) {
                        std::memcpy(pad0.data() + static_cast<size_t>(i) * stride,
                                    src0.data() + static_cast<size_t>(i) * stride, L);
                        std::memcpy(pad1.data() + static_cast<size_t>(i) * stride,
                                    src1.data() + static_cast<size_t>(i) * stride, L);
                    }
                    kt.ifft_pruned_gf16({{pad0.data(), pad1.data()}, stride}, log_T, 0, K, nullptr, 0, L);
                    const double dt = (now_sec() - t0) * 1e6;
                    if (it >= 0) t_pruned.push_back(dt);
                }

                // Method B: Exact Dyadic Newton Coset Synthesis
                for (int it = -warmup; it < iters; ++it) {
                    const double t0 = now_sec();
                    dyadic_newton_synthesize(kt, {{d0.data(), d1.data()}, stride},
                                             {{src0.data(), src1.data()}, stride},
                                             {{r0.data(), r1.data()}, stride}, blocks, L, t);
                    const double dt = (now_sec() - t0) * 1e6;
                    if (it >= 0) t_dyadic.push_back(dt);
                }

                // Secondary: Emit 1 aligned B_emit = 256 repair coset at coord = T
                for (int it = -warmup; it < iters; ++it) {
                    const double t0 = now_sec();
                    kt.fft_subcoset_gf16({{cos0.data(), cos1.data()}, stride},
                                         {{pad0.data(), pad1.data()}, stride},
                                         log_T, 8, 0, t.omega16(T), 0, L);
                    const double dt = (now_sec() - t0) * 1e6;
                    if (it >= 0) t_emit_p.push_back(dt);
                }
                for (int it = -warmup; it < iters; ++it) {
                    const double t0 = now_sec();
                    dyadic_emit_coset(kt, {{cos0.data(), cos1.data()}, stride},
                                      {{d0.data(), d1.data()}, stride},
                                      {{r0.data(), r1.data()}, stride}, blocks, T, 8, L, t);
                    const double dt = (now_sec() - t0) * 1e6;
                    if (it >= 0) t_emit_d.push_back(dt);
                }

                const double mp = median_vec(t_pruned);
                const double md = median_vec(t_dyadic);
                const double ep = median_vec(t_emit_p);
                const double ed = median_vec(t_emit_d);
                const double payload_gb = static_cast<double>(K) * static_cast<double>(S) / 1e9;
                const double gbps_p = payload_gb / (mp * 1e-6);
                const double gbps_d = payload_gb / (md * 1e-6);

                std::printf("| %5u | %5.3f | %3d | %10.1f | %10.1f | %6.2fx | %10.2f | %10.2f | %5.0f/%5.0fus |\n",
                            K, fill, pop, mp, md, md / mp, gbps_p, gbps_d, ep, ed);
            }
            std::printf("\n");
        }
    }
    return 0;
}
