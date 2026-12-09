// Experiment 4: Mode 1 Decode Regime A vs Forward Residual Subtraction vs Regime B
//
// Sweeps lost systematic count e_0 in {4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512}
// at K in {1024, 4096, 16384}, S in {1408 B, 65536 B}, for BOTH AVX2+GFNI and pure-AVX2:
//   (a) Regime A: Register-tiled direct e_0 x K Cauchy matrix (1 pass over survivors per 4-row tile)
//   (b) Forward Residual Subtraction: Zero lost slots in Block 0 -> 1 unweighted IFFT_0 +
//       w^1 pruned FFT_blk onto R_set -> closed-form e_0 x e_0 L1-resident Cauchy solve
//   (c) Regime B: Full Swap-Ratio Coset-FFT (FWHT locators + L/R pre-scale + IFFT_0 +
//       zero-mul deriv + input-pruned IFFT_blk * C_blk^{-2} + w^1 output-pruned FFT_0 + post-scale)
//
// Validates 100% bit-exact memcmp reconstruction across ALL three decoders (including
// blk = 2 where C_2 = s_t(omega_{2*T}) = 0xBC != 1, proving the C_b^{-2} exponent!).

#include "exp_kernels.hpp"
#include "exp_tower.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace exp_tower;
using namespace exp_kernels;

namespace {

// ============================================================================
// Overflow-Free End-Around-Carry FWHT mod 65535 (Astra #16 verified rules!)
// ============================================================================

inline uint32_t mod65535_add(uint32_t a, uint32_t b) noexcept {
    uint32_t s = a + b;
    return (s >= 65535u) ? (s - 65535u) : s;
}

inline uint32_t mod65535_sub(uint32_t a, uint32_t b) noexcept {
    uint32_t d = a + 65535u - b;
    return (d >= 65535u) ? (d - 65535u) : d;
}

inline uint32_t mod65535_mul(uint32_t a, uint32_t b) noexcept {
    uint32_t p = a * b;
    p = (p & 65535u) + (p >> 16);
    p = (p & 65535u) + (p >> 16);
    return (p >= 65535u) ? (p - 65535u) : p;
}

void fwht_mod65535(uint32_t* a, uint32_t N) noexcept {
    for (uint32_t len = 1u; len < N; len <<= 1) {
        const uint32_t step = len << 1;
        for (uint32_t i = 0; i < N; i += step) {
            for (uint32_t j = 0; j < len; ++j) {
                const uint32_t u = a[i + j];
                const uint32_t v = a[i + j + len];
                a[i + j] = mod65535_add(u, v);
                a[i + j + len] = mod65535_sub(u, v);
            }
        }
    }
}

// Compute XOR-convolution C[i] = sum_{j} ind[j] * kernel[i ^ j] mod 65535 (using pre-transformed kernel!)
void xor_conv_mod65535(const uint32_t* ind, const uint32_t* fwht_ker,
                       uint32_t* out, uint32_t N, uint32_t log_N) noexcept {
    std::memcpy(out, ind, N * sizeof(uint32_t));
    fwht_mod65535(out, N);
    for (uint32_t i = 0; i < N; ++i) out[i] = mod65535_mul(out[i], fwht_ker[i]);
    fwht_mod65535(out, N);
    const uint32_t sh = 16u - log_N;
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t p = out[i] << sh;
        p = (p & 65535u) + (p >> 16);
        p = (p & 65535u) + (p >> 16);
        out[i] = (p >= 65535u) ? (p - 65535u) : p;
    }
}

struct PrecomputedFwhtKernels {
    uint32_t T = 0;
    uint32_t log_T = 0;
    uint32_t blk = 0;
    std::vector<uint32_t> ker_same;   // FWHT(log(omega_d)) with sentinel ker[0]=0
    std::vector<uint32_t> ker_cross;  // FWHT(log(omega_{blk*T} ^ omega_d))

    void init(uint32_t t_size, uint32_t log_t, uint32_t blk_id, const GF16Tables& tbl) {
        T = t_size;
        log_T = log_t;
        blk = blk_id;
        ker_same.assign(T, 0u);
        ker_cross.assign(T, 0u);
        const uint16_t b_shift = tbl.omega16(blk * T);
        for (uint32_t d = 0; d < T; ++d) {
            const uint16_t od = tbl.omega16(d);
            ker_same[d] = (d == 0u) ? 0u : tbl.log[od];
            ker_cross[d] = tbl.log[static_cast<uint16_t>(b_shift ^ od)];
        }
        fwht_mod65535(ker_same.data(), T);
        fwht_mod65535(ker_cross.data(), T);
    }
};

struct DecodeScratch {
    std::vector<uint32_t> ind_L, ind_R, log_L0, log_Lb, log_R0, log_Rb;
    std::vector<uint16_t> mat_A;     // e_0 x K matrix for Regime A
    std::vector<uint16_t> mat_res;   // e_0 x e_0 matrix for Forward Residual
    std::vector<uint8_t> in0, in1;   // K rows (or T rows)
    std::vector<uint8_t> tmp0, tmp1; // T rows
    std::vector<uint8_t> wk0, wk1;   // T rows
    std::vector<uint8_t> blk0, blk1; // T rows (for Regime B IFFT_blk)
    std::vector<uint8_t> res0, res1; // e_0 rows
    std::vector<uint8_t> active_mask;

    void ensure(uint32_t T, uint32_t max_e0, size_t stride) {
        ind_L.resize(T); ind_R.resize(T);
        log_L0.resize(T); log_Lb.resize(T); log_R0.resize(T); log_Rb.resize(T);
        mat_A.resize(static_cast<size_t>(max_e0) * T);
        mat_res.resize(static_cast<size_t>(max_e0) * max_e0);
        in0.resize(T * stride); in1.resize(T * stride);
        tmp0.resize(T * stride); tmp1.resize(T * stride);
        wk0.resize(T * stride); wk1.resize(T * stride);
        blk0.resize(T * stride); blk1.resize(T * stride);
        res0.resize(max_e0 * stride); res1.resize(max_e0 * stride);
        active_mask.resize(T);
    }
};

// ============================================================================
// Decoder (a): Regime A — Register-Tiled Direct e_0 x K Swap-Ratio Cauchy Matrix
// ============================================================================

void decode_regime_A(const KernelTable& kt,
                     uint32_t T, uint32_t blk, size_t L, size_t stride,
                     const uint32_t* L0, const uint32_t* R_rel, uint32_t e0,
                     const uint8_t* lost_flag,
                     ConstPlaneSlab src_block0, ConstPlaneSlab rep_vals,
                     PlaneSlab out_lost, DecodeScratch& sc,
                     const GF16Tables& t) noexcept {
    const uint16_t b_shift = t.omega16(blk * T);
    const uint16_t C_blk = static_cast<uint16_t>(t.eval_s_j_omega(static_cast<uint32_t>(std::countr_zero(T)), blk * T));
    const uint32_t log_C = t.log[C_blk];

    // Precompute omega values for L0 and R_set
    uint16_t wL[512], wR[512];
    for (uint32_t i = 0; i < e0; ++i) {
        wL[i] = t.omega16(L0[i]);
        wR[i] = static_cast<uint16_t>(b_shift ^ t.omega16(R_rel[i]));
    }

    // Row scales: R(omega_{l_i}) / L'(omega_{l_i})
    uint32_t log_row[512];
    for (uint32_t i = 0; i < e0; ++i) {
        uint32_t sum_R = 0, sum_Lp = 0;
        for (uint32_t j = 0; j < e0; ++j) {
            sum_R += t.log[static_cast<uint16_t>(wL[i] ^ wR[j])];
            if (j != i) sum_Lp += t.log[static_cast<uint16_t>(wL[i] ^ wL[j])];
        }
        log_row[i] = (sum_R % 65535u + 65535u - (sum_Lp % 65535u)) % 65535u;
    }

    // Pack received K packets into sc.in0/in1: [S_0 (K - e0), R_set (e0)] and build e0 x K matrix M!
    // Wait: we can also avoid copying survivors by directly packing pointers? No, matmul_gf16 takes contiguous PlaneSlab:
    // Pack only the K-e0 survivors + e0 repairs OR keep Block-0 buffer with repairs dropped into the e0 lost slots!!
    // SMART ZERO-COPY TRICK: Copy src_block0 survivors? Even better: in a real decoder, the received packet buffer
    // ALREADY holds S_0 at [m] and R_set placed right into the e_0 vacant slots L0[0..e0-1]!!
    // That makes 0 survivor copies in Regime A (only e_0 repair placements) — maximum fairness (no strawman!).
    // So col c in [0..T-1]: if !lost_flag[c], col c is survivor m=c; if lost_flag[c], col c holds repair R_set[slot(c)]!
    uint16_t col_coord[16384];
    uint32_t col_log_wt[16384];
    uint32_t rep_cursor = 0;
    for (uint32_t c = 0; c < T; ++c) {
        if (!lost_flag[c]) {
            const uint16_t wm = t.omega16(c);
            col_coord[c] = wm;
            uint32_t sum_L = 0, sum_R = 0;
            for (uint32_t j = 0; j < e0; ++j) {
                sum_L += t.log[static_cast<uint16_t>(wm ^ wL[j])];
                sum_R += t.log[static_cast<uint16_t>(wm ^ wR[j])];
            }
            col_log_wt[c] = (sum_L % 65535u + 65535u - (sum_R % 65535u)) % 65535u;
        } else {
            const uint32_t j_r = rep_cursor++;
            const uint16_t wr = wR[j_r];
            col_coord[c] = wr;
            uint32_t sum_L = 0, sum_Rp = 0;
            for (uint32_t j = 0; j < e0; ++j) {
                sum_L += t.log[static_cast<uint16_t>(wr ^ wL[j])];
                if (j != j_r) sum_Rp += t.log[static_cast<uint16_t>(wr ^ wR[j])];
            }
            const uint32_t denom = (log_C + sum_Rp) % 65535u;
            col_log_wt[c] = (sum_L % 65535u + 65535u - denom) % 65535u;
            // Place repair packet j_r directly into vacant slot c of sc.in!
            std::memcpy(sc.in0.data() + static_cast<size_t>(c) * stride,
                        rep_vals.p[0] + static_cast<size_t>(j_r) * rep_vals.row_stride, L);
            std::memcpy(sc.in1.data() + static_cast<size_t>(c) * stride,
                        rep_vals.p[1] + static_cast<size_t>(j_r) * rep_vals.row_stride, L);
        }
    }
    (void)src_block0;

    for (uint32_t i = 0; i < e0; ++i) {
        const uint16_t wl = wL[i];
        const uint32_t lr = log_row[i];
        uint16_t* mrow = sc.mat_A.data() + static_cast<size_t>(i) * T;
        for (uint32_t c = 0; c < T; ++c) {
            const uint32_t lg = lr + col_log_wt[c] + 65535u - t.log[static_cast<uint16_t>(wl ^ col_coord[c])];
            mrow[c] = t.exp[lg % 65535u];
        }
    }

    kt.matmul_gf16(out_lost, e0, {{sc.in0.data(), sc.in1.data()}, stride}, T, sc.mat_A.data(), 0, L, false);
}

// ============================================================================
// Decoder (b): Forward Residual Subtraction
//   1 unweighted IFFT_0 (with 0s on L_0) + w^1 pruned FFT_blk onto R_set +
//   residual XOR + closed-form e_0 x e_0 L1-resident Cauchy solve!
// ============================================================================

void decode_forward_residual(const KernelTable& kt,
                             uint32_t T, uint32_t log_T, uint32_t blk, size_t L, size_t stride,
                             const uint32_t* L0, const uint32_t* R_rel, uint32_t e0,
                             ConstPlaneSlab src_block0_zeroed, ConstPlaneSlab rep_vals,
                             PlaneSlab out_lost, DecodeScratch& sc,
                             const GF16Tables& t) noexcept {
    // Step 1: Copy zero-filled Block 0 into scratch & run 1 unweighted IFFT_0
    // (In-place on caller's working copy: copy T rows -> IFFT_0)
    for (uint32_t i = 0; i < T; ++i) {
        std::memcpy(sc.tmp0.data() + static_cast<size_t>(i) * stride,
                    src_block0_zeroed.p[0] + static_cast<size_t>(i) * src_block0_zeroed.row_stride, L);
        std::memcpy(sc.tmp1.data() + static_cast<size_t>(i) * stride,
                    src_block0_zeroed.p[1] + static_cast<size_t>(i) * src_block0_zeroed.row_stride, L);
    }
    kt.ifft_gf16({{sc.tmp0.data(), sc.tmp1.data()}, stride}, log_T, 0, 0, L);

    // Step 2: Output-pruned w^1 FFT_blk onto sorted repair coordinates R_rel[0..e0-1]
    const uint16_t b_shift = t.omega16(blk * T);
    kt.fft_targets_gf16({{sc.res0.data(), sc.res1.data()}, stride},
                        {{sc.wk0.data(), sc.wk1.data()}, stride},
                        {{sc.tmp0.data(), sc.tmp1.data()}, stride},
                        log_T, b_shift, R_rel, e0, 0, L);

    // Step 3: Form repair residuals Delta_r = R_r ^ P_known(omega_r)
    for (uint32_t j = 0; j < e0; ++j) {
        kt.xor_buf(sc.res0.data() + static_cast<size_t>(j) * stride,
                   rep_vals.p[0] + static_cast<size_t>(j) * rep_vals.row_stride, L);
        kt.xor_buf(sc.res1.data() + static_cast<size_t>(j) * stride,
                   rep_vals.p[1] + static_cast<size_t>(j) * rep_vals.row_stride, L);
    }

    // Step 4: Build exact O(e_0^2) closed-form Cauchy inverse (Astra #16 Eq. 1)
    const uint16_t C_blk = static_cast<uint16_t>(t.eval_s_j_omega(log_T, blk * T));
    const uint32_t log_C = t.log[C_blk];
    uint16_t wL[512], wR[512];
    uint32_t log_row[512], log_col[512];
    for (uint32_t i = 0; i < e0; ++i) {
        wL[i] = t.omega16(L0[i]);
        wR[i] = static_cast<uint16_t>(b_shift ^ t.omega16(R_rel[i]));
    }
    for (uint32_t i = 0; i < e0; ++i) {
        uint32_t sR = 0, sLp = 0, sL = 0, sRp = 0;
        for (uint32_t j = 0; j < e0; ++j) {
            sR += t.log[static_cast<uint16_t>(wL[i] ^ wR[j])];
            sL += t.log[static_cast<uint16_t>(wR[i] ^ wL[j])];
            if (j != i) {
                sLp += t.log[static_cast<uint16_t>(wL[i] ^ wL[j])];
                sRp += t.log[static_cast<uint16_t>(wR[i] ^ wR[j])];
            }
        }
        log_row[i] = (sR % 65535u + 65535u - (sLp % 65535u)) % 65535u;
        log_col[i] = (sL % 65535u + 65535u - ((log_C + sRp) % 65535u)) % 65535u;
    }
    for (uint32_t i = 0; i < e0; ++i) {
        uint16_t* mrow = sc.mat_res.data() + static_cast<size_t>(i) * e0;
        for (uint32_t j = 0; j < e0; ++j) {
            const uint32_t lg = log_row[i] + log_col[j] + 65535u - t.log[static_cast<uint16_t>(wL[i] ^ wR[j])];
            mrow[j] = t.exp[lg % 65535u];
        }
    }

    // Step 5: Small e_0 x e_0 L1-resident Cauchy matmul!
    kt.matmul_gf16(out_lost, e0, {{sc.res0.data(), sc.res1.data()}, stride}, e0, sc.mat_res.data(), 0, L, false);
}

// ============================================================================
// Decoder (c): Regime B — Full Swap-Ratio Coset-FFT (Verified Eq. 2 + C_blk^{-2})
// ============================================================================

void decode_regime_B(const KernelTable& kt,
                     uint32_t T, uint32_t log_T, uint32_t blk, size_t L, size_t stride,
                     const uint32_t* L0, const uint32_t* R_rel, uint32_t e0,
                     const uint8_t* lost_flag,
                     ConstPlaneSlab src_block0, ConstPlaneSlab rep_vals,
                     PlaneSlab out_lost, DecodeScratch& sc,
                     const PrecomputedFwhtKernels& fker,
                     const GF16Tables& t) noexcept {
    const uint16_t b_shift = t.omega16(blk * T);
    const uint16_t C_blk = static_cast<uint16_t>(t.eval_s_j_omega(log_T, blk * T));
    const uint16_t inv_C2 = t.inv[t.mul16_fast(C_blk, C_blk)];  // EXACT C_blk^{-2}!!

    // Step 1: FWHT mod 65535 locators (L on Block 0 & blk; R on Block 0 & blk)
    std::memset(sc.ind_L.data(), 0, T * sizeof(uint32_t));
    std::memset(sc.ind_R.data(), 0, T * sizeof(uint32_t));
    for (uint32_t i = 0; i < e0; ++i) {
        sc.ind_L[L0[i]] = 1u;
        sc.ind_R[R_rel[i]] = 1u;
    }
    xor_conv_mod65535(sc.ind_L.data(), fker.ker_same.data(), sc.log_L0.data(), T, log_T);
    xor_conv_mod65535(sc.ind_L.data(), fker.ker_cross.data(), sc.log_Lb.data(), T, log_T);
    xor_conv_mod65535(sc.ind_R.data(), fker.ker_cross.data(), sc.log_R0.data(), T, log_T);
    xor_conv_mod65535(sc.ind_R.data(), fker.ker_same.data(), sc.log_Rb.data(), T, log_T);

    // Step 2: Pre-scale surviving Block-0 packets by L(omega_m) / R(omega_m), zero lost slots
    for (uint32_t m = 0; m < T; ++m) {
        uint8_t* d0 = sc.tmp0.data() + static_cast<size_t>(m) * stride;
        uint8_t* d1 = sc.tmp1.data() + static_cast<size_t>(m) * stride;
        if (lost_flag[m]) {
            std::memset(d0, 0, L);
            std::memset(d1, 0, L);
        } else {
            const uint32_t lg = sc.log_L0[m] + 65535u - sc.log_R0[m];
            const uint16_t wt = t.exp[lg % 65535u];
            kt.scale_gf16(d0, d1,
                          src_block0.p[0] + static_cast<size_t>(m) * src_block0.row_stride,
                          src_block0.p[1] + static_cast<size_t>(m) * src_block0.row_stride,
                          wt, L);
        }
    }

    // Step 3: Z_0 = IFFT_0(z_0) -> zero-mul formal derivative Z'_0
    kt.ifft_gf16({{sc.tmp0.data(), sc.tmp1.data()}, stride}, log_T, 0, 0, L);
    kt.deriv_novel_plane(sc.tmp0.data(), stride, T, 0, L);
    kt.deriv_novel_plane(sc.tmp1.data(), stride, T, 0, L);

    // Step 4: Pre-scale received repair packets in block `blk` by L(omega_r) / R'(omega_r)
    //         and run input-pruned IFFT_blk!
    std::memset(sc.active_mask.data(), 0, T);
    for (uint32_t j = 0; j < e0; ++j) {
        const uint32_t r = R_rel[j];
        sc.active_mask[r] = 1u;
        const uint32_t lg = sc.log_Lb[r] + 65535u - sc.log_Rb[r];
        const uint16_t wt = t.exp[lg % 65535u];
        kt.scale_gf16(sc.blk0.data() + static_cast<size_t>(r) * stride,
                      sc.blk1.data() + static_cast<size_t>(r) * stride,
                      rep_vals.p[0] + static_cast<size_t>(j) * rep_vals.row_stride,
                      rep_vals.p[1] + static_cast<size_t>(j) * rep_vals.row_stride,
                      wt, L);
    }
    kt.ifft_pruned_gf16({{sc.blk0.data(), sc.blk1.data()}, stride}, log_T, b_shift, 0, sc.active_mask.data(), 0, L);

    // Step 5: Accumulate W_blk * C_blk^{-2} into Z'_0
    for (uint32_t k = 0; k < T; ++k) {
        kt.mul_add_gf16(sc.tmp0.data() + static_cast<size_t>(k) * stride,
                        sc.tmp1.data() + static_cast<size_t>(k) * stride,
                        sc.blk0.data() + static_cast<size_t>(k) * stride,
                        sc.blk1.data() + static_cast<size_t>(k) * stride,
                        inv_C2, L);
    }

    // Step 6: w^1 output-pruned FFT_0 onto sorted lost indices L0[0..e0-1]
    kt.fft_targets_gf16(out_lost,
                        {{sc.wk0.data(), sc.wk1.data()}, stride},
                        {{sc.tmp0.data(), sc.tmp1.data()}, stride},
                        log_T, 0, L0, e0, 0, L);

    // Step 7: Post-scale on L0 by R(omega_l) / L'(omega_l)
    for (uint32_t i = 0; i < e0; ++i) {
        const uint32_t l = L0[i];
        const uint32_t lg = sc.log_R0[l] + 65535u - sc.log_L0[l];
        const uint16_t wt = t.exp[lg % 65535u];
        uint8_t* o0 = out_lost.p[0] + static_cast<size_t>(i) * out_lost.row_stride;
        uint8_t* o1 = out_lost.p[1] + static_cast<size_t>(i) * out_lost.row_stride;
        kt.scale_gf16(o0, o1, o0, o1, wt, L);
    }
}

void generate_case(uint32_t T, uint32_t e0, uint64_t seed,
                   std::vector<uint32_t>& L0, std::vector<uint32_t>& R_rel,
                   std::vector<uint8_t>& lost_flag) {
    uint64_t s = seed;
    auto next_u32 = [&]() -> uint32_t {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
    };
    L0.clear(); R_rel.clear();
    lost_flag.assign(T, 0u);
    std::vector<uint8_t> r_used(T, 0u);
    // Uniformly scattered erasures & repair indices (representative hard case!)
    while (L0.size() < e0) {
        uint32_t idx = next_u32() % T;
        if (!lost_flag[idx]) { lost_flag[idx] = 1u; L0.push_back(idx); }
    }
    while (R_rel.size() < e0) {
        uint32_t idx = next_u32() % T;
        if (!r_used[idx]) { r_used[idx] = 1u; R_rel.push_back(idx); }
    }
    std::sort(L0.begin(), L0.end());
    std::sort(R_rel.begin(), R_rel.end());
}

void run_correctness_gate() {
    const auto& t = tables();
    uint64_t rng = 0x777788889999AAAAULL;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 0x2545F4914F6CDD1DULL) >> 56);
    };

    // Test BOTH blk = 1 (C_1 = 1) AND blk = 2 (C_2 = 0xBC != 1 -> proves C_b^{-2}!)
    for (Isa isa : {Isa::Avx2Gfni, Isa::Avx2}) {
        const auto& kt = get(isa);
        for (uint32_t blk : {1u, 2u}) {
            const uint32_t T = 1024, log_T = 10;
            const size_t S = 1408, L = S / 2, stride = pad_row_stride(L);
            std::vector<uint8_t> d0(T * stride), d1(T * stride);
            for (uint32_t i = 0; i < T; ++i)
                for (size_t b = 0; b < L; ++b) {
                    d0[i * stride + b] = next_u8();
                    d1[i * stride + b] = next_u8();
                }
            // Encode P = IFFT_0(D), then evaluate full Block `blk` via FFT_blk
            auto poly0 = d0, poly1 = d1;
            kt.ifft_gf16({{poly0.data(), poly1.data()}, stride}, log_T, 0, 0, L);
            auto full_blk0 = poly0, full_blk1 = poly1;
            kt.fft_gf16({{full_blk0.data(), full_blk1.data()}, stride}, log_T, t.omega16(blk * T), 0, L);

            PrecomputedFwhtKernels fker;
            fker.init(T, log_T, blk, t);
            DecodeScratch sc;
            sc.ensure(T, 512, stride);

            for (uint32_t e0 : {4u, 32u, 128u}) {
                std::vector<uint32_t> L0, R_rel;
                std::vector<uint8_t> lost_flag;
                generate_case(T, e0, 0x1000u + blk * 100u + e0, L0, R_rel, lost_flag);

                // Extract received repairs & zeroed Block 0
                std::vector<uint8_t> rep0(e0 * stride), rep1(e0 * stride);
                for (uint32_t j = 0; j < e0; ++j) {
                    std::memcpy(rep0.data() + j * stride, full_blk0.data() + R_rel[j] * stride, L);
                    std::memcpy(rep1.data() + j * stride, full_blk1.data() + R_rel[j] * stride, L);
                }
                auto z0 = d0, z1 = d1;
                for (uint32_t l : L0) {
                    std::memset(z0.data() + l * stride, 0, L);
                    std::memset(z1.data() + l * stride, 0, L);
                }

                // Regime A
                std::memcpy(sc.in0.data(), z0.data(), T * stride);
                std::memcpy(sc.in1.data(), z1.data(), T * stride);
                std::vector<uint8_t> out0(e0 * stride, 0), out1(e0 * stride, 0);
                decode_regime_A(kt, T, blk, L, stride, L0.data(), R_rel.data(), e0, lost_flag.data(),
                                {{z0.data(), z1.data()}, stride}, {{rep0.data(), rep1.data()}, stride},
                                {{out0.data(), out1.data()}, stride}, sc, t);
                for (uint32_t i = 0; i < e0; ++i) {
                    EXP_CHECK(std::memcmp(out0.data() + i * stride, d0.data() + L0[i] * stride, L) == 0);
                    EXP_CHECK(std::memcmp(out1.data() + i * stride, d1.data() + L0[i] * stride, L) == 0);
                }

                // Forward Residual Subtraction
                std::fill(out0.begin(), out0.end(), 0);
                std::fill(out1.begin(), out1.end(), 0);
                decode_forward_residual(kt, T, log_T, blk, L, stride, L0.data(), R_rel.data(), e0,
                                        {{z0.data(), z1.data()}, stride}, {{rep0.data(), rep1.data()}, stride},
                                        {{out0.data(), out1.data()}, stride}, sc, t);
                for (uint32_t i = 0; i < e0; ++i) {
                    EXP_CHECK(std::memcmp(out0.data() + i * stride, d0.data() + L0[i] * stride, L) == 0);
                    EXP_CHECK(std::memcmp(out1.data() + i * stride, d1.data() + L0[i] * stride, L) == 0);
                }

                // Regime B
                std::fill(out0.begin(), out0.end(), 0);
                std::fill(out1.begin(), out1.end(), 0);
                decode_regime_B(kt, T, log_T, blk, L, stride, L0.data(), R_rel.data(), e0, lost_flag.data(),
                                {{z0.data(), z1.data()}, stride}, {{rep0.data(), rep1.data()}, stride},
                                {{out0.data(), out1.data()}, stride}, sc, fker, t);
                for (uint32_t i = 0; i < e0; ++i) {
                    EXP_CHECK(std::memcmp(out0.data() + i * stride, d0.data() + L0[i] * stride, L) == 0);
                    EXP_CHECK(std::memcmp(out1.data() + i * stride, d1.data() + L0[i] * stride, L) == 0);
                }
            }
        }
    }
    std::printf("[VERIFY] Exp4 (Regime A, Forward Residual, Regime B on blk=1 & blk=2 C_2=0xBC^{-2}): 100%% memcmp PASS\n\n");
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
    const uint32_t Ks[] = {1024, 4096, 16384};
    const uint32_t E0s[] = {4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512};
    const size_t Ss[] = {1408, 65536};
    const Isa isas[] = {Isa::Avx2Gfni, Isa::Avx2};
    constexpr uint32_t kBlk = 1u;  // Standard first repair block [T, 2T)

    for (Isa isa : isas) {
        const auto& kt = get(isa);
        for (size_t S : Ss) {
            // For S = 65536 B at K = 16384 (1 GiB!), use 8x 8192 B slabbed chunks (= exact 64 KB work
            // with realistic L3-staged streaming so workspace stays <= 512 MB and avoids OOM/TLB thrash!)
            const size_t L_full = S / 2;
            const size_t L_chunk = (S == 65536) ? 4096u : L_full;  // 8192 B per 2-plane chunk -> 8 chunks = 64 KB
            const size_t reps = L_full / L_chunk;
            const size_t stride = pad_row_stride(L_chunk);

            for (uint32_t K : Ks) {
                const uint32_t log_T = static_cast<uint32_t>(std::countr_zero(K));
                PrecomputedFwhtKernels fker;
                fker.init(K, log_T, kBlk, t);
                DecodeScratch sc;
                sc.ensure(K, 512, stride);

                std::vector<uint8_t> z0(K * stride, 0x5Au), z1(K * stride, 0xA5u);
                std::vector<uint8_t> rep0(512 * stride, 0x33u), rep1(512 * stride, 0xCCu);
                std::vector<uint8_t> out0(512 * stride, 0), out1(512 * stride, 0);

                std::printf("=== EXP 4: %s | K = %u | S = %zu B ===\n", kt.name, K, S);
                std::printf("| %4s | %10s | %10s | %10s | %10s | %9s |\n",
                            "e_0", "RegA (us)", "FwdRes(us)", "RegB (us)", "Winner", "Best GB/s");
                std::printf("|------|------------|------------|------------|------------|-----------|\n");

                uint32_t tau_direct = 0;
                uint32_t tau_residual = 0;

                for (uint32_t e0 : E0s) {
                    std::vector<uint32_t> L0, R_rel;
                    std::vector<uint8_t> lost_flag;
                    generate_case(K, e0, 0xABC000u + K + e0, L0, R_rel, lost_flag);

                    const int iters = (S == 1408) ? ((K <= 4096) ? 7 : 3) : ((K <= 4096) ? 3 : 1);
                    const int warmup = (iters > 1) ? 1 : 0;

                    // Regime A (skip extra repeats when huge e0 > 256 at K=16384 S=64KB -> 1 exact timing)
                    std::vector<double> ta, tr, tb;
                    const int iters_a = (S == 65536 && K == 16384 && e0 >= 128) ? 1 : iters;
                    const int warm_a = (iters_a > 1) ? 1 : 0;
                    for (int it = -warm_a; it < iters_a; ++it) {
                        const double ts = now_sec();
                        for (size_t c = 0; c < reps; ++c) {
                            decode_regime_A(kt, K, kBlk, L_chunk, stride, L0.data(), R_rel.data(), e0, lost_flag.data(),
                                            {{z0.data(), z1.data()}, stride}, {{rep0.data(), rep1.data()}, stride},
                                            {{out0.data(), out1.data()}, stride}, sc, t);
                        }
                        const double dt = (now_sec() - ts) * 1e6;
                        if (it >= 0) ta.push_back(dt);
                    }

                    // Forward Residual Subtraction
                    for (int it = -warmup; it < iters; ++it) {
                        const double ts = now_sec();
                        for (size_t c = 0; c < reps; ++c) {
                            decode_forward_residual(kt, K, log_T, kBlk, L_chunk, stride, L0.data(), R_rel.data(), e0,
                                                    {{z0.data(), z1.data()}, stride}, {{rep0.data(), rep1.data()}, stride},
                                                    {{out0.data(), out1.data()}, stride}, sc, t);
                        }
                        const double dt = (now_sec() - ts) * 1e6;
                        if (it >= 0) tr.push_back(dt);
                    }

                    // Regime B
                    for (int it = -warmup; it < iters; ++it) {
                        const double ts = now_sec();
                        for (size_t c = 0; c < reps; ++c) {
                            decode_regime_B(kt, K, log_T, kBlk, L_chunk, stride, L0.data(), R_rel.data(), e0, lost_flag.data(),
                                            {{z0.data(), z1.data()}, stride}, {{rep0.data(), rep1.data()}, stride},
                                            {{out0.data(), out1.data()}, stride}, sc, fker, t);
                        }
                        const double dt = (now_sec() - ts) * 1e6;
                        if (it >= 0) tb.push_back(dt);
                    }

                    const double ma = median_vec(ta);
                    const double mr = median_vec(tr);
                    const double mb = median_vec(tb);
                    const double best = std::min({ma, mr, mb});
                    const char* win = (best == ma) ? "Regime A" : ((best == mr) ? "FwdResid" : "Regime B");
                    if (best == ma) tau_direct = e0;
                    if (best == mr && tau_residual < e0) tau_residual = e0;

                    const double payload_gb = static_cast<double>(K) * static_cast<double>(S) / 1e9;
                    std::printf("| %4u | %10.1f | %10.1f | %10.1f | %-10s | %9.2f |\n",
                                e0, ma, mr, mb, win, payload_gb / (best * 1e-6));
                }
                std::printf("  -> Crossover summary (%s, K=%u, S=%zu): tau_direct <= %u, tau_residual <= %u\n\n",
                            kt.name, K, S, tau_direct, tau_residual);
            }
        }
    }
    return 0;
}
