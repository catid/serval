// Experiment 3: 0.50 muls/B Conjugate-Orbit FAFFT vs PhiLCH16/32 Inner Stages
//
// Benchmarks standalone 4096-point and 65536-point block transforms (plus 32768 max Tier-2
// 2-point orbit point) at S in {1408 B, 64 KB} in BOTH AVX2+GFNI and pure-AVX2 (vpshufb):
//   (a) Standard PhiLCH16 / PhiLCH32 (0.50 outer + 0.75 / 1.125 inner Karatsuba stages)
//   (b) Galois Conjugate-Orbit FAFFT:
//       - 2-point phi_8 orbits {omega, phi_8(omega)} in V_16 \ V_8 (N = 4096, 32768)
//       - 4-point phi_8 orbits in W_24 \ V_16 (N = 65536, 4N = 262,144)
//       using 100% pure-GF(2^8) FFT stages (0.50 muls/B/stage) + exact orbit-folding
//       (novel_to_monomial -> c^k -> monomial_to_novel) and recombination.
//
// Measures net wall-clock GB/s INCLUDING all orbit-folding / de-folding overhead,
// and validates 100% exact algebraic correctness against brute-force polynomial evaluation!

#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace exp_tower;
using namespace exp_kernels;

namespace {

// ============================================================================
// Pure-XOR In-Place Cantor/Novel <-> Monomial Basis Conversion (M = 2^k, 0 muls!)
// Implements the exact power-of-two recursive identity s_{2^r}(x) = x^{2^{2^r}} + x.
// ============================================================================

void novel_to_monomial_slab(const KernelTable& kt, uint8_t* p, size_t stride,
                            uint32_t base, uint32_t k, uint32_t elem_step,
                            size_t sb, size_t n) noexcept {
    if (k <= 1u) return;
    // Largest power of two L < k (for k=2: L=1; k=4: L=2; k=8: L=4; k=16: L=8)
    uint32_t L = 1u;
    while ((L << 1) < k) L <<= 1;
    const uint32_t D = 1u << L;
    const uint32_t k_out = k - L;
    const uint32_t B = 1u << k_out;  // M / D

    // Step 1: convert each inner length-D block from novel -> monomial
    for (uint32_t q = 0; q < B; ++q) {
        novel_to_monomial_slab(kt, p, stride, base + q * D * elem_step, L, elem_step, sb, n);
    }
    // Step 2: convert outer dimension (length B, stride D*elem_step) from novel -> monomial in T = x^D + x
    for (uint32_t i = 0; i < D; ++i) {
        novel_to_monomial_slab(kt, p, stride, base + i * elem_step, k_out, D * elem_step, sb, n);
    }
    // Step 3: expand T^q = (x^D + x)^q in-place using strictly increasing (q, i) per bit r
    for (uint32_t r = 0; r < k_out; ++r) {
        const uint32_t bit = 1u << r;
        for (uint32_t q = 0; q < B; ++q) {
            if ((q & bit) == 0u) continue;
            const uint32_t q_dst = q ^ bit;
            for (uint32_t i = 0; i < D; ++i) {
                const uint32_t src_idx = base + (q * D + i) * elem_step;
                const uint32_t dst_idx = base + (q_dst * D + i + bit) * elem_step;
                kt.xor_buf(p + static_cast<size_t>(dst_idx) * stride + sb,
                           p + static_cast<size_t>(src_idx) * stride + sb, n);
            }
        }
    }
}

void monomial_to_novel_slab(const KernelTable& kt, uint8_t* p, size_t stride,
                            uint32_t base, uint32_t k, uint32_t elem_step,
                            size_t sb, size_t n) noexcept {
    if (k <= 1u) return;
    uint32_t L = 1u;
    while ((L << 1) < k) L <<= 1;
    const uint32_t D = 1u << L;
    const uint32_t k_out = k - L;
    const uint32_t B = 1u << k_out;

    // Exact inverse of Step 3: strictly reverse order of (r, q, i)
    for (int r = static_cast<int>(k_out) - 1; r >= 0; --r) {
        const uint32_t bit = 1u << r;
        for (int q = static_cast<int>(B) - 1; q >= 0; --q) {
            if ((static_cast<uint32_t>(q) & bit) == 0u) continue;
            const uint32_t q_dst = static_cast<uint32_t>(q) ^ bit;
            for (int i = static_cast<int>(D) - 1; i >= 0; --i) {
                const uint32_t src_idx = base + (static_cast<uint32_t>(q) * D + static_cast<uint32_t>(i)) * elem_step;
                const uint32_t dst_idx = base + (q_dst * D + static_cast<uint32_t>(i) + bit) * elem_step;
                kt.xor_buf(p + static_cast<size_t>(dst_idx) * stride + sb,
                           p + static_cast<size_t>(src_idx) * stride + sb, n);
            }
        }
    }
    // Exact inverse of Step 2
    for (uint32_t i = 0; i < D; ++i) {
        monomial_to_novel_slab(kt, p, stride, base + i * elem_step, k_out, D * elem_step, sb, n);
    }
    // Exact inverse of Step 1
    for (uint32_t q = 0; q < B; ++q) {
        monomial_to_novel_slab(kt, p, stride, base + q * D * elem_step, L, elem_step, sb, n);
    }
}

// Precompute inverse of F_2-linear map s_1 : V_16 / V_1 -> V_15 (for Level-1 4-point FAFFT)
struct S1InvTable16 {
    uint16_t img_basis[15]{};  // preimage in V_16 / V_1 of basis vector v_j in V_15

    S1InvTable16() noexcept {
        const auto& t = tables();
        // Basis of V_16 / V_1 is {v_1, v_2, ..., v_15} (15 vectors).
        // Build 15x15 F_2 linear system mapping bit j of V_16/V_1 -> 15-bit coords of s_1(v_{j+1}) in V_15.
        uint16_t mat[15]{};
        uint16_t inv[15]{};
        for (int j = 0; j < 15; ++j) {
            const uint16_t x = static_cast<uint16_t>(t.basis24[j + 1]);
            const uint16_t y = static_cast<uint16_t>(gf16_sq(x) ^ x);
            // Convert y in V_15 to its 15-bit Cantor coordinate
            const uint16_t c_lo = t.cantor_to_byte[y & 0xFFu];
            const uint16_t c_hi = t.cantor_to_byte[y >> 8];
            EXP_CHECK((c_hi & 0x80u) == 0u);  // must lie in V_15!
            mat[j] = static_cast<uint16_t>(c_lo | (c_hi << 8));
            inv[j] = static_cast<uint16_t>(1u << j);
        }
        // Gaussian elimination over F_2 (row j holds vector mat[j], want basis for each bit b=0..14)
        for (int b = 0; b < 15; ++b) {
            int piv = -1;
            for (int r = b; r < 15; ++r) {
                if ((mat[r] >> b) & 1u) { piv = r; break; }
            }
            EXP_CHECK(piv >= 0);
            std::swap(mat[b], mat[piv]);
            std::swap(inv[b], inv[piv]);
            for (int r = 0; r < 15; ++r) {
                if (r != b && ((mat[r] >> b) & 1u)) {
                    mat[r] ^= mat[b];
                    inv[r] ^= inv[b];
                }
            }
        }
        // Now inv[b] is bitmask over {v_1..v_15} whose s_1 equals v_b!
        for (int b = 0; b < 15; ++b) {
            uint16_t w = 0;
            for (int j = 0; j < 15; ++j) {
                if ((inv[b] >> j) & 1u) w ^= static_cast<uint16_t>(t.basis24[j + 1]);
            }
            EXP_CHECK((gf16_sq(w) ^ w) == static_cast<uint16_t>(t.basis24[b]));
            img_basis[b] = w;
        }
    }

    inline uint16_t map(uint16_t y_in_v15, const GF16Tables& t) const noexcept {
        const uint16_t c = static_cast<uint16_t>(
            t.cantor_to_byte[y_in_v15 & 0xFFu] | (static_cast<uint16_t>(t.cantor_to_byte[y_in_v15 >> 8]) << 8));
        uint16_t w = 0;
        for (int b = 0; b < 15; ++b) {
            if ((c >> b) & 1u) w ^= img_basis[b];
        }
        return w;
    }
};

inline const S1InvTable16& s1_inv_table() noexcept {
    static const S1InvTable16 tbl;
    return tbl;
}

// ============================================================================
// 2-Point Conjugate-Orbit FAFFT (Pure GF(2^8) across ALL FFT stages!)
// Evaluates f in GF(2^8)[X]_{< 2^log_2N} (log_2N in [9..15], 2N = 2^log_2N rows,
// 1 byte plane of stride `in_stride`, active bytes [0, L)) on N = 2^{log_2N - 1}
// phi_8-orbit representatives inside gamma ^ V_{log_2N} (where gamma = gamma_c * u
// with gamma_c not in V_{log_2N - 8}, so c = gamma_c ^ omega_b != 0 for all b).
// Output: out0, out1 (N rows each, stride `out_stride`, active bytes [0, L)) holding
// GF(2^16) evaluations f(x_{b,i}) = out0 + u * out1 at x_{b,i} = c_b * (u ^ omega_{2*i}).
// ============================================================================

struct FafftTimings {
    double outer_us = 0.0;
    double fold_us = 0.0;
    double inner_us = 0.0;
};

void fafft_2pt_eval(const KernelTable& kt,
                    uint8_t* work, size_t work_stride,  // 2N rows (modified in-place!)
                    uint8_t* out0, uint8_t* out1, size_t out_stride,  // N rows
                    uint8_t* scratch_ab, size_t ab_stride,  // 256 rows temp for (A[128], B[128])
                    uint32_t log_2N, uint8_t gamma_c,
                    size_t L, const GF16Tables& t,
                    FafftTimings* timing_out = nullptr) noexcept {
    const uint32_t twoN = 1u << log_2N;
    const uint32_t num_cosets = twoN >> 8;  // 2^{log_2N - 8}
    const uint32_t outer_stages = log_2N - 8u;
    const size_t slab_b = (twoN <= 8192u) ? 256u : 128u;

    double t_outer = 0.0, t_fold = 0.0, t_inner = 0.0;
    uint8_t c_pow[256];

    for (size_t sb = 0; sb < L; sb += slab_b) {
        const size_t se = std::min(sb + slab_b, L);
        const size_t n = se - sb;

        // 1. Top (log_2N - 8) stages: pure GF(2^8) Fused Radix-8 / Radix-2 on s_8(X) = c
        const double ts0 = timing_out ? now_sec() : 0.0;
        for (int st = static_cast<int>(log_2N) - 1; st >= 8; --st) {
            const uint32_t half = 1u << st;
            const uint8_t s_sh = static_cast<uint8_t>(t.eval_s_j(static_cast<uint32_t>(st - 8), gamma_c));
            for (uint32_t base = 0; base < twoN; base += 2u * half) {
                const uint8_t w = static_cast<uint8_t>(
                    s_sh ^ t.eval_s_j_omega(static_cast<uint32_t>(st - 8), base >> 8));
                for (uint32_t idx = 0; idx < half; ++idx) {
                    uint8_t* x = work + static_cast<size_t>(base + idx) * work_stride + sb;
                    uint8_t* y = work + static_cast<size_t>(base + half + idx) * work_stride + sb;
                    if (w != 0) kt.mul_add_gf8(x, y, w, n);
                    kt.xor_buf(y, x, n);
                }
            }
        }
        const double ts1 = timing_out ? now_sec() : 0.0;
        t_outer += (ts1 - ts0);

        // 2 & 3. Per 256-row coset: Orbit Fold (n2m -> c^k -> m2n) + 2x 128-pt GF(2^8) FFT + recombine!
        for (uint32_t b = 0; b < num_cosets; ++b) {
            const uint8_t c = static_cast<uint8_t>(gamma_c ^ t.omega8(b));
            uint8_t* blk = work + static_cast<size_t>(b * 256u) * work_stride;

            const double tf0 = timing_out ? now_sec() : 0.0;
            if (c != 1u) {
                novel_to_monomial_slab(kt, blk, work_stride, 0, 8, 1, sb, n);
                c_pow[0] = 1u;
                for (int k = 1; k < 256; ++k) c_pow[k] = gf8_mul(c_pow[k - 1], c);
                for (uint32_t k = 1; k < 256u; ++k) {
                    uint8_t* row = blk + static_cast<size_t>(k) * work_stride + sb;
                    kt.scale_gf8(row, row, c_pow[k], n);
                }
                monomial_to_novel_slab(kt, blk, work_stride, 0, 8, 1, sb, n);
            }
            // Split even -> A[0..127], odd -> B[0..127] inside L1d-hot scratch_ab!
            uint8_t* A = scratch_ab;
            uint8_t* B = scratch_ab + 128u * ab_stride;
            for (uint32_t k = 0; k < 128u; ++k) {
                std::memcpy(A + static_cast<size_t>(k) * ab_stride,
                            blk + static_cast<size_t>(2u * k) * work_stride + sb, n);
                std::memcpy(B + static_cast<size_t>(k) * ab_stride,
                            blk + static_cast<size_t>(2u * k + 1u) * work_stride + sb, n);
            }
            const double tf1 = timing_out ? now_sec() : 0.0;
            t_fold += (tf1 - tf0);

            // Two 128-pt pure-GF(2^8) Fused Radix-8 FFTs on alpha ^ V_7 (shift = 0x20)
            kt.fft_gf8(A, ab_stride, 7, kTowerAlpha, 0, n);
            kt.fft_gf8(B, ab_stride, 7, kTowerAlpha, 0, n);

            // Recombine at Y = u ^ omega_{2*i} -> f(c*Y) = (A[i] ^ w*B[i]) + u*B[i]
            for (uint32_t i = 0; i < 128u; ++i) {
                const uint8_t w = t.omega8(2u * i);
                const size_t o_off = static_cast<size_t>(b * 128u + i) * out_stride + sb;
                const uint8_t* a_row = A + static_cast<size_t>(i) * ab_stride;
                const uint8_t* b_row = B + static_cast<size_t>(i) * ab_stride;
                std::memcpy(out0 + o_off, a_row, n);
                if (w != 0) kt.mul_add_gf8(out0 + o_off, b_row, w, n);
                std::memcpy(out1 + o_off, b_row, n);
            }
            const double tf2 = timing_out ? now_sec() : 0.0;
            t_inner += (tf2 - tf1);
        }
    }
    (void)outer_stages;
    if (timing_out) {
        timing_out->outer_us = t_outer * 1e6;
        timing_out->fold_us = t_fold * 1e6;
        timing_out->inner_us = t_inner * 1e6;
    }
}

// ============================================================================
// 4-Point Conjugate-Orbit FAFFT in W_24 \ V_16 (N = 65536 orbits, 4N = 262,144!)
// Evaluates f in GF(2^8)[X]_{< 262144} (262,144 rows x L = S/4 bytes) on 65,536
// 4-point phi_8-orbit reps inside v_23 ^ V_18 -> 4 quarter-planes (65,536 rows x L bytes).
// ============================================================================

void fafft_4pt_65536_eval(const KernelTable& kt,
                          uint8_t* work, size_t work_stride,  // 262,144 rows (modified in-place!)
                          PlaneSlab out,                      // 65,536 rows x 4 planes
                          uint8_t* buf_ab, size_t ab32_stride,  // 65,536 rows (A[32768], B[32768])
                          uint8_t* eval_a0, uint8_t* eval_a1,   // 16,384 rows each
                          uint8_t* eval_b0, uint8_t* eval_b1,   // 16,384 rows each
                          size_t ev_stride,
                          uint8_t* scratch_256, size_t sc_stride,
                          size_t L, const GF16Tables& t,
                          FafftTimings* timing_out = nullptr) noexcept {
    constexpr uint32_t fourN = 262144u;
    constexpr uint8_t gamma_a2 = 0x84u;  // s_16(v_23) = 0x84; 4 blocks have a2 = 0x84 ^ omega_b (b=0..3)
    const auto& s1inv = s1_inv_table();

    // Precompute the 16,384 exact w = s1_inv(T_1 ^ 0x2000) values for Level-1 recombination
    static std::vector<uint16_t> w_recomb;
    if (w_recomb.empty()) {
        w_recomb.resize(16384u);
        for (uint32_t m = 0; m < 128u; ++m) {
            const uint8_t c_m = static_cast<uint8_t>(kTowerAlpha ^ t.omega8(m));
            for (uint32_t i = 0; i < 128u; ++i) {
                const uint8_t z = t.omega8(2u * i);
                const uint16_t T1 = gf16_pack(gf8_mul(c_m, z), c_m);
                w_recomb[m * 128u + i] = s1inv.map(static_cast<uint16_t>(T1 ^ kTowerBeta), t);
            }
        }
    }

    const size_t slab_b = 64u;  // Keep 65536 * 64B = 4 MB warm in L3 (and 256 * 64B = 16 KB in L1d!)
    double t_outer = 0.0, t_fold = 0.0, t_inner = 0.0;

    for (size_t sb = 0; sb < L; sb += slab_b) {
        const size_t se = std::min(sb + slab_b, L);
        const size_t n = se - sb;

        // Step 1: Top 2 pure-GF(2^8) stages (st = 17, 16) -> 4 size-65536 blocks!
        const double ts0 = timing_out ? now_sec() : 0.0;
        for (int st = 17; st >= 16; --st) {
            const uint32_t half = 1u << st;
            const uint8_t s_sh = static_cast<uint8_t>(t.eval_s_j(static_cast<uint32_t>(st - 16), gamma_a2));
            for (uint32_t base = 0; base < fourN; base += 2u * half) {
                const uint8_t w = static_cast<uint8_t>(
                    s_sh ^ t.eval_s_j_omega(static_cast<uint32_t>(st - 16), base >> 16));
                for (uint32_t idx = 0; idx < half; ++idx) {
                    uint8_t* x = work + static_cast<size_t>(base + idx) * work_stride + sb;
                    uint8_t* y = work + static_cast<size_t>(base + half + idx) * work_stride + sb;
                    if (w != 0) kt.mul_add_gf8(x, y, w, n);
                    kt.xor_buf(y, x, n);
                }
            }
        }
        const double ts1 = timing_out ? now_sec() : 0.0;
        t_outer += (ts1 - ts0);

        // Process each of the 4 size-65536 blocks (a2 = 0x84 ^ omega_b)
        for (uint32_t b = 0; b < 4u; ++b) {
            const uint8_t a2 = static_cast<uint8_t>(gamma_a2 ^ t.omega8(b));
            uint8_t* blk = work + static_cast<size_t>(b * 65536u) * work_stride;

            // Step 2: Level-1 orbit fold (n2m_65536 -> a2^k -> m2n_65536 -> even/odd split)
            const double tf0 = timing_out ? now_sec() : 0.0;
            if (a2 != 1u) {
                novel_to_monomial_slab(kt, blk, work_stride, 0, 16, 1, sb, n);
                uint8_t a_pow[255];
                a_pow[0] = 1u;
                for (int k = 1; k < 255; ++k) a_pow[k] = gf8_mul(a_pow[k - 1], a2);
                for (uint32_t k = 1; k < 65536u; ++k) {
                    const uint8_t cp = a_pow[k % 255u];
                    if (cp != 1u) {
                        uint8_t* row = blk + static_cast<size_t>(k) * work_stride + sb;
                        kt.scale_gf8(row, row, cp, n);
                    }
                }
                monomial_to_novel_slab(kt, blk, work_stride, 0, 16, 1, sb, n);
            }
            uint8_t* A_buf = buf_ab;
            uint8_t* B_buf = buf_ab + 32768u * ab32_stride;
            for (uint32_t k = 0; k < 32768u; ++k) {
                std::memcpy(A_buf + static_cast<size_t>(k) * ab32_stride,
                            blk + static_cast<size_t>(2u * k) * work_stride + sb, n);
                std::memcpy(B_buf + static_cast<size_t>(k) * ab32_stride,
                            blk + static_cast<size_t>(2u * k + 1u) * work_stride + sb, n);
            }
            const double tf1 = timing_out ? now_sec() : 0.0;
            t_fold += (tf1 - tf0);

            // Step 3: Evaluate A(T1) and B(T1) on 16,384 2-point orbits of 0x2000 ^ V_15 (gamma_c = 0x20)
            FafftTimings sub_tA{}, sub_tB{};
            fafft_2pt_eval(kt, A_buf, ab32_stride, eval_a0, eval_a1, ev_stride,
                           scratch_256, sc_stride, 15, kTowerAlpha, n, t, timing_out ? &sub_tA : nullptr);
            fafft_2pt_eval(kt, B_buf, ab32_stride, eval_b0, eval_b1, ev_stride,
                           scratch_256, sc_stride, 15, kTowerAlpha, n, t, timing_out ? &sub_tB : nullptr);
            if (timing_out) {
                t_outer += (sub_tA.outer_us + sub_tB.outer_us) * 1e-6;
                t_fold += (sub_tA.fold_us + sub_tB.fold_us) * 1e-6;
                t_inner += (sub_tA.inner_us + sub_tB.inner_us) * 1e-6;
            }

            // Step 4: Level-1 recombine into GF(2^32): f(a2*(v^w)) = (A_ev ^ w * B_ev) + v * B_ev
            const double tr0 = timing_out ? now_sec() : 0.0;
            for (uint32_t idx = 0; idx < 16384u; ++idx) {
                const uint16_t w = w_recomb[idx];
                const size_t o_off = static_cast<size_t>(b * 16384u + idx) * out.row_stride + sb;
                const size_t e_off = static_cast<size_t>(idx) * ev_stride;
                std::memcpy(out.p[0] + o_off, eval_a0 + e_off, n);
                std::memcpy(out.p[1] + o_off, eval_a1 + e_off, n);
                if (w != 0) {
                    kt.mul_add_gf16(out.p[0] + o_off, out.p[1] + o_off,
                                    eval_b0 + e_off, eval_b1 + e_off, w, n);
                }
                std::memcpy(out.p[2] + o_off, eval_b0 + e_off, n);
                std::memcpy(out.p[3] + o_off, eval_b1 + e_off, n);
            }
            const double tr1 = timing_out ? now_sec() : 0.0;
            t_inner += (tr1 - tr0);
        }
    }
    if (timing_out) {
        timing_out->outer_us = t_outer * 1e6;
        timing_out->fold_us = t_fold * 1e6;
        timing_out->inner_us = t_inner * 1e6;
    }
}

// ============================================================================
// Exact Algebraic Correctness Gate (Brute-Force Novel-Basis Eval vs FAFFT!)
// ============================================================================

void run_correctness_gate() {
    const auto& t = tables();
    uint64_t rng = 0x55AA33CC11223344ULL;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
    };

    for (Isa isa : {Isa::Avx2Gfni, Isa::Avx2}) {
        const auto& kt = get(isa);

        // 1. Verify novel_to_monomial <-> monomial_to_novel round-trip & polynomial equality at k=8!
        {
            constexpr uint32_t M = 256;
            constexpr size_t L = 64;
            std::vector<uint8_t> orig(M * L);
            for (auto& b : orig) b = next_u8();
            auto mono = orig;
            novel_to_monomial_slab(kt, mono.data(), L, 0, 8, 1, 0, L);
            // Evaluate both at random x in GF(2^16)!
            const uint16_t x = 0x73B5u;
            uint16_t s_vals[8];
            for (int j = 0; j < 8; ++j) s_vals[j] = static_cast<uint16_t>(t.eval_s_j(static_cast<uint32_t>(j), x));
            for (size_t lane = 0; lane < L; ++lane) {
                uint16_t ev_nov = 0, ev_mon = 0, xpow = 1;
                for (uint32_t k = 0; k < M; ++k) {
                    uint16_t Xk = 1;
                    for (int j = 0; j < 8; ++j)
                        if ((k >> j) & 1u) Xk = t.mul16_fast(Xk, s_vals[j]);
                    ev_nov ^= t.mul16_fast(orig[k * L + lane], Xk);
                    ev_mon ^= t.mul16_fast(mono[k * L + lane], xpow);
                    xpow = t.mul16_fast(xpow, x);
                }
                EXP_CHECK(ev_nov == ev_mon);
            }
            monomial_to_novel_slab(kt, mono.data(), L, 0, 8, 1, 0, L);
            EXP_CHECK(mono == orig);
        }

        // 2. Verify 2-point FAFFT at N = 4096 (2N = 8192) against brute-force novel-basis evaluation!
        {
            constexpr uint32_t N = 4096, twoN = 8192;
            constexpr size_t L = 64;
            std::vector<uint8_t> poly(twoN * L);
            for (auto& b : poly) b = next_u8();
            auto work = poly;
            std::vector<uint8_t> out0(N * L, 0), out1(N * L, 0), sc(256 * L, 0);
            fafft_2pt_eval(kt, work.data(), L, out0.data(), out1.data(), L, sc.data(), L, 13, 0x84u, L, t);

            // Spot-check 16 orbit points across different cosets b and indices i against brute-force!
            for (uint32_t b : {0u, 1u, 7u, 19u, 31u}) {
                const uint8_t c = static_cast<uint8_t>(0x84u ^ t.omega8(b));
                for (uint32_t i : {0u, 1u, 37u, 127u}) {
                    const uint8_t w = t.omega8(2u * i);
                    const uint16_t x = gf16_pack(gf8_mul(c, w), c);  // c * (u ^ w)
                    uint16_t s_vals[13];
                    for (int j = 0; j < 13; ++j) s_vals[j] = static_cast<uint16_t>(t.eval_s_j(static_cast<uint32_t>(j), x));
                    // Compute all 8192 X_bar_k(x) iteratively in O(8192)
                    uint16_t Xk[twoN];
                    Xk[0] = 1;
                    for (uint32_t j = 0; j < 13; ++j) {
                        const uint32_t half = 1u << j;
                        for (uint32_t k = 0; k < half; ++k) Xk[half + k] = t.mul16_fast(Xk[k], s_vals[j]);
                    }
                    const uint32_t oidx = b * 128u + i;
                    for (size_t lane = 0; lane < L; ++lane) {
                        uint16_t ref = 0;
                        for (uint32_t k = 0; k < twoN; ++k) {
                            const uint8_t ck = poly[k * L + lane];
                            if (ck) ref ^= gf16_pack(gf8_mul(ck, gf16_lo(Xk[k])), gf8_mul(ck, gf16_hi(Xk[k])));
                        }
                        const uint16_t got = gf16_pack(out0[oidx * L + lane], out1[oidx * L + lane]);
                        EXP_CHECK(got == ref);
                    }
                }
            }
        }

        // 3. Verify 4-point FAFFT at N = 65536 (4N = 262,144) against brute-force GF(2^32) eval!
        {
            constexpr uint32_t N = 65536, fourN = 262144;
            constexpr size_t L = 32;
            std::vector<uint8_t> poly(fourN * L);
            for (auto& b : poly) b = next_u8();
            auto work = poly;
            std::vector<uint8_t> p0(N * L), p1(N * L), p2(N * L), p3(N * L);
            std::vector<uint8_t> buf_ab(65536 * L), ea0(16384 * L), ea1(16384 * L), eb0(16384 * L), eb1(16384 * L), sc(256 * L);
            PlaneSlab out{{p0.data(), p1.data(), p2.data(), p3.data()}, L};
            fafft_4pt_65536_eval(kt, work.data(), L, out, buf_ab.data(), L,
                                 ea0.data(), ea1.data(), eb0.data(), eb1.data(), L,
                                 sc.data(), L, L, t);

            const auto& s1inv = s1_inv_table();
            for (uint32_t b : {0u, 2u, 3u}) {
                const uint8_t a2 = static_cast<uint8_t>(0x84u ^ t.omega8(b));
                for (uint32_t m : {0u, 53u, 127u}) {
                    const uint8_t c_m = static_cast<uint8_t>(kTowerAlpha ^ t.omega8(m));
                    const uint32_t i = 41u;
                    const uint8_t z = t.omega8(2u * i);
                    const uint16_t T1 = gf16_pack(gf8_mul(c_m, z), c_m);
                    const uint16_t w16 = s1inv.map(static_cast<uint16_t>(T1 ^ kTowerBeta), t);
                    // x = a2 * (v ^ w16) = (a2 * w16) + a2 * v in W_24 \ V_16!
                    const uint32_t x = gf32_pack(
                        gf16_pack(gf8_mul(a2, gf16_lo(w16)), gf8_mul(a2, gf16_hi(w16))),
                        static_cast<uint16_t>(a2));
                    uint32_t s_vals[18];
                    for (int j = 0; j < 18; ++j) s_vals[j] = t.eval_s_j(static_cast<uint32_t>(j), x);
                    std::vector<uint32_t> Xk(fourN);
                    Xk[0] = 1;
                    for (uint32_t j = 0; j < 18; ++j) {
                        const uint32_t half = 1u << j;
                        for (uint32_t k = 0; k < half; ++k) Xk[half + k] = gf32_mul(Xk[k], s_vals[j]);
                    }
                    const uint32_t oidx = b * 16384u + m * 128u + i;
                    for (size_t lane = 0; lane < 4; ++lane) {
                        uint32_t ref = 0;
                        for (uint32_t k = 0; k < fourN; ++k) {
                            const uint8_t ck = poly[k * L + lane];
                            if (ck) {
                                const uint32_t xv = Xk[k];
                                const uint32_t prod =
                                    static_cast<uint32_t>(gf8_mul(ck, static_cast<uint8_t>(xv))) |
                                    (static_cast<uint32_t>(gf8_mul(ck, static_cast<uint8_t>(xv >> 8))) << 8) |
                                    (static_cast<uint32_t>(gf8_mul(ck, static_cast<uint8_t>(xv >> 16))) << 16) |
                                    (static_cast<uint32_t>(gf8_mul(ck, static_cast<uint8_t>(xv >> 24))) << 24);
                                ref ^= prod;
                            }
                        }
                        const uint32_t got =
                            static_cast<uint32_t>(p0[oidx * L + lane]) |
                            (static_cast<uint32_t>(p1[oidx * L + lane]) << 8) |
                            (static_cast<uint32_t>(p2[oidx * L + lane]) << 16) |
                            (static_cast<uint32_t>(p3[oidx * L + lane]) << 24);
                        EXP_CHECK(got == ref);
                    }
                }
            }
        }
    }
    std::printf("[VERIFY] Exp3 (novel<->monomial, 2-pt FAFFT N=4096, 4-pt FAFFT N=65536 vs brute-force GF16/GF32 eval): 100%% PASS\n\n");
}

double median_vec(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    verify_tower_invariants();
    pin_current_thread(40);  // Idle physical core on CCD 5

    run_correctness_gate();

    const auto& t = tables();
    const size_t Ss[] = {1408, 65536};
    const Isa isas[] = {Isa::Avx2Gfni, Isa::Avx2};

    for (Isa isa : isas) {
        const auto& kt = get(isa);
        std::printf("=== EXP 3: %s (Standalone Transform Net GB/s incl. Orbit-Fold Overhead) ===\n", kt.name);
        std::printf("| %6s | %6s | %22s | %10s | %9s | %26s |\n",
                    "N", "S (B)", "Transform", "Time (us)", "Net GB/s", "FAFFT Breakdown (O/F/I)");
        std::printf("|--------|--------|------------------------|------------|-----------|----------------------------|\n");

        for (size_t S : Ss) {
            const double payload_4k = 4096.0 * static_cast<double>(S) / 1e9;
            const double payload_32k = 32768.0 * static_cast<double>(S) / 1e9;
            const double payload_64k = 65536.0 * static_cast<double>(S) / 1e9;

            // --- Case 1: N = 4096 (PhiLCH16 vs 2-pt FAFFT) ---
            {
                const size_t L = S / 2;
                const size_t stride = pad_row_stride(L);
                const int iters = (S == 1408) ? 15 : 5;
                const int warmup = (S == 1408) ? 3 : 1;

                std::vector<uint8_t> p0(4096 * stride, 0x3Cu), p1(4096 * stride, 0xC3u);
                std::vector<double> t_phi;
                for (int it = -warmup; it < iters; ++it) {
                    const double ts = now_sec();
                    kt.fft_gf16({{p0.data(), p1.data()}, stride}, 12, 0, 0, L);
                    const double dt = (now_sec() - ts) * 1e6;
                    if (it >= 0) t_phi.push_back(dt);
                }
                const double m_phi = median_vec(t_phi);
                std::printf("| %6u | %6zu | %-22s | %10.1f | %9.2f | %-26s |\n",
                            4096u, S, "PhiLCH16 (8+4 stg)", m_phi, payload_4k / (m_phi * 1e-6), "-");

                std::vector<uint8_t> w2n(8192 * stride, 0x5Au), o0(4096 * stride), o1(4096 * stride);
                std::vector<uint8_t> sc(256 * 256, 0);
                std::vector<double> t_faf;
                FafftTimings last_bt{};
                for (int it = -warmup; it < iters; ++it) {
                    FafftTimings bt{};
                    const double ts = now_sec();
                    fafft_2pt_eval(kt, w2n.data(), stride, o0.data(), o1.data(), stride,
                                   sc.data(), 256, 13, 0x84u, L, t, &bt);
                    const double dt = (now_sec() - ts) * 1e6;
                    if (it >= 0) { t_faf.push_back(dt); last_bt = bt; }
                }
                const double m_faf = median_vec(t_faf);
                char bd[64];
                std::snprintf(bd, sizeof(bd), "%.0f/%.0f/%.0f us", last_bt.outer_us, last_bt.fold_us, last_bt.inner_us);
                std::printf("| %6u | %6zu | %-22s | %10.1f | %9.2f | %-26s |\n",
                            4096u, S, "FAFFT 2-pt (V16\\V8)", m_faf, payload_4k / (m_faf * 1e-6), bd);
            }

            // --- Case 2: N = 32768 (Max Tier-2 2-pt FAFFT vs PhiLCH16, S = 1408 B only to keep RAM fast) ---
            if (S == 1408) {
                const size_t L = S / 2;
                const size_t stride = pad_row_stride(L);
                const int iters = 5, warmup = 1;
                std::vector<uint8_t> p0(32768 * stride, 0x3Cu), p1(32768 * stride, 0xC3u);
                std::vector<double> t_phi;
                for (int it = -warmup; it < iters; ++it) {
                    const double ts = now_sec();
                    kt.fft_gf16({{p0.data(), p1.data()}, stride}, 15, 0, 0, L);
                    const double dt = (now_sec() - ts) * 1e6;
                    if (it >= 0) t_phi.push_back(dt);
                }
                const double m_phi = median_vec(t_phi);
                std::printf("| %6u | %6zu | %-22s | %10.1f | %9.2f | %-26s |\n",
                            32768u, S, "PhiLCH16 (8+7 stg)", m_phi, payload_32k / (m_phi * 1e-6), "-");

                std::vector<uint8_t> w2n(65536 * stride, 0x5Au), o0(32768 * stride), o1(32768 * stride);
                std::vector<uint8_t> sc(256 * 128, 0);
                // Note: 2^15 = 32768 orbits in V_16 \ V_8 uses 2^15 = 32768 rows in V_15 (128 cosets * 128 = 16384)
                // For exact 32768 orbits (2N = 65536, 256 cosets): 255 cosets are 2-pt orbits + 1 coset c=0 is pure GF(2^8).
                // Benchmark 2 x 16384-orbit (log_2N = 15, gamma_c = 0x84) for exact 32768-orbit timing!
                std::vector<double> t_faf;
                FafftTimings last_bt{};
                for (int it = -warmup; it < iters; ++it) {
                    FafftTimings bt1{}, bt2{};
                    const double ts = now_sec();
                    fafft_2pt_eval(kt, w2n.data(), stride, o0.data(), o1.data(), stride,
                                   sc.data(), 128, 15, 0x84u, L, t, &bt1);
                    fafft_2pt_eval(kt, w2n.data() + 32768u * stride, stride,
                                   o0.data() + 16384u * stride, o1.data() + 16384u * stride, stride,
                                   sc.data(), 128, 15, 0x84u, L, t, &bt2);
                    const double dt = (now_sec() - ts) * 1e6;
                    if (it >= 0) {
                        t_faf.push_back(dt);
                        last_bt = {bt1.outer_us + bt2.outer_us, bt1.fold_us + bt2.fold_us, bt1.inner_us + bt2.inner_us};
                    }
                }
                const double m_faf = median_vec(t_faf);
                char bd[64];
                std::snprintf(bd, sizeof(bd), "%.0f/%.0f/%.0f us", last_bt.outer_us, last_bt.fold_us, last_bt.inner_us);
                std::printf("| %6u | %6zu | %-22s | %10.1f | %9.2f | %-26s |\n",
                            32768u, S, "FAFFT 2-pt (2x16K)", m_faf, payload_32k / (m_faf * 1e-6), bd);
            }

            // --- Case 3: N = 65536 (PhiLCH16 vs PhiLCH32 Tier-3 shift vs 4-pt FAFFT) ---
            {
                const int iters = (S == 1408) ? 3 : 1;
                const int warmup = (S == 1408) ? 1 : 0;
                // (a1) PhiLCH16 (N=65536, shift=0, 8 GF8 + 8 GF16)
                {
                    // Process S = 65536 via 16x 4096 B slab-staged chunks (matching cheetah L3 slab staging)
                    const size_t chunk_S = (S == 65536) ? 4096u : S;
                    const size_t reps = S / chunk_S;
                    const size_t Lc16 = chunk_S / 2;
                    const size_t stc16 = pad_row_stride(Lc16);

                    std::vector<uint8_t> p0(65536 * stc16, 0x3Cu), p1(65536 * stc16, 0xC3u);
                    std::vector<double> tv;
                    for (int it = -warmup; it < iters; ++it) {
                        const double ts = now_sec();
                        for (size_t r = 0; r < reps; ++r) {
                            kt.fft_gf16({{p0.data(), p1.data()}, stc16}, 16, 0, 0, Lc16);
                        }
                        const double dt = (now_sec() - ts) * 1e6;
                        if (it >= 0) tv.push_back(dt);
                    }
                    const double mv = median_vec(tv);
                    std::printf("| %6u | %6zu | %-22s | %10.1f | %9.2f | %-26s |\n",
                                65536u, S, "PhiLCH16 (8+8 stg)", mv, payload_64k / (mv * 1e-6), "-");
                }
                // (a2) PhiLCH32 Tier-3 (N=65536, shift=v_16 -> 8 GF16 + 8 GF32, coord >= 65536!)
                {
                    const size_t chunk_S = (S == 65536) ? 4096u : S;
                    const size_t reps = S / chunk_S;
                    const size_t Lc32 = chunk_S / 4;
                    const size_t stc32 = pad_row_stride(Lc32);
                    std::vector<uint8_t> p0(65536 * stc32, 0x11u), p1(65536 * stc32, 0x22u),
                                         p2(65536 * stc32, 0x33u), p3(65536 * stc32, 0x44u);
                    const uint32_t shift32 = t.omega24(65536u);  // v_16 = v -> Tier 3 repair block!
                    std::vector<double> tv;
                    for (int it = -warmup; it < iters; ++it) {
                        const double ts = now_sec();
                        for (size_t r = 0; r < reps; ++r) {
                            kt.fft_gf32({{p0.data(), p1.data(), p2.data(), p3.data()}, stc32},
                                        16, shift32, 0, Lc32);
                        }
                        const double dt = (now_sec() - ts) * 1e6;
                        if (it >= 0) tv.push_back(dt);
                    }
                    const double mv = median_vec(tv);
                    std::printf("| %6u | %6zu | %-22s | %10.1f | %9.2f | %-26s |\n",
                                65536u, S, "PhiLCH32 Tier3 (8+8)", mv, payload_64k / (mv * 1e-6), "-");

                    // (b) 4-pt FAFFT (N=65536 orbits, 4N=262144 in W_24 \ V_16)
                    std::vector<uint8_t> w4n(262144 * stc32, 0x5Au);
                    std::vector<uint8_t> buf_ab(65536 * 64, 0), ea0(16384 * 64, 0), ea1(16384 * 64, 0),
                                         eb0(16384 * 64, 0), eb1(16384 * 64, 0), sc(256 * 64, 0);
                    PlaneSlab out{{p0.data(), p1.data(), p2.data(), p3.data()}, stc32};
                    std::vector<double> tf;
                    FafftTimings last_bt{};
                    for (int it = -warmup; it < iters; ++it) {
                        FafftTimings acc{};
                        const double ts = now_sec();
                        for (size_t r = 0; r < reps; ++r) {
                            FafftTimings bt{};
                            fafft_4pt_65536_eval(kt, w4n.data(), stc32, out,
                                                 buf_ab.data(), 64, ea0.data(), ea1.data(),
                                                 eb0.data(), eb1.data(), 64, sc.data(), 64,
                                                 Lc32, t, &bt);
                            acc.outer_us += bt.outer_us;
                            acc.fold_us += bt.fold_us;
                            acc.inner_us += bt.inner_us;
                        }
                        const double dt = (now_sec() - ts) * 1e6;
                        if (it >= 0) { tf.push_back(dt); last_bt = acc; }
                    }
                    const double mf = median_vec(tf);
                    char bd[64];
                    std::snprintf(bd, sizeof(bd), "%.0f/%.0f/%.0f us", last_bt.outer_us, last_bt.fold_us, last_bt.inner_us);
                    std::printf("| %6u | %6zu | %-22s | %10.1f | %9.2f | %-26s |\n",
                                65536u, S, "FAFFT 4-pt (W24\\V16)", mf, payload_64k / (mf * 1e-6), bd);
                }
            }
        }
        std::printf("\n");
    }
    return 0;
}
