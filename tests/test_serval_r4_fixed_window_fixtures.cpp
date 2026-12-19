// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Regression & Guidance Verification Suite for Serval R4 Fixed-Window & v1 Batch Recovery:
//   1. R4 W=1024 (L=85, B=24) fixed-window rank-24 witnesses (`kFirstMask` and `kSharedMask`),
//      all 351 lost pairs via 2x27 left-nullspace H minors AND direct 25x25 GF(2^32) elimination,
//      two-stream 1,024x1,408 B payload indistinguishability, and b=1..24 balanced schedules
//      (including b=11 exclusive failure at ordinals (257, 342) == indices (11, 14) while its
//      final-two deletion (ords[25], ords[26]) retains full rank 25).
//   2. M2-DEC reorder-capacity lag admission boundary (lag <= 64 accepted, lag >= 65 expired).
//   3. Valid W=128 (L=15, B=16, scale=257) 5-hole same-residue mod 15 fixture ({18, 33, 63, 93, 138}):
//      sequential ordinals 195..225 (31 sends, 26 dependent) vs bank jump 195..198 + 240 (5 sends, 0 dependent).
//   4. Public v1 contiguous batch API (`serval_stream_encoder_emit_repair_batch_contiguous` +
//      `serval_stream_decoder_add_repair_batch`) recovering 351/351 (100%) 2-erasure pairs across
//      all three 25-hole witness masks on frozen W=1024 windows.

#include "serval.hpp"
#include "cheetah_rateless/workspace.hpp"
#include "serval/serval_c.h"

#include "internal/kernels/kernels.hpp"
#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/m2_dec.hpp"
#include "internal/v2_stream/r4_stream.hpp"
#include "internal/v2_stream/uep_stream.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace serval;
using namespace serval::v2;
using namespace serval::v2::stream;

inline constexpr uint32_t kWindow = 1024u;
inline constexpr uint32_t kMoments = 4u;
inline constexpr uint32_t kL = 85u;
inline constexpr uint32_t kMaxHoles = 25u;
inline constexpr uint32_t kGroupSends = 27u;

int g_failures = 0;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                                     \
            return;                                                                           \
        }                                                                                     \
    } while (0)

struct AlignedBuf {
    void* ptr = nullptr;
    size_t bytes = 0u;

    explicit AlignedBuf(size_t n) : bytes(n) {
        const size_t alloc_sz = ((n + 63u) / 64u) * 64u;
        const size_t req = (alloc_sz == 0u) ? 64u : alloc_sz;
        ptr = serval::aligned_alloc_bytes(req, 64u);
        if (ptr != nullptr) {
            std::memset(ptr, 0, req);
        }
    }
    ~AlignedBuf() { serval::aligned_free_bytes(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

// Direct GF(2^32) Gaussian elimination rank and optional 1D right-nullspace vector.
unsigned direct_gf32_rank(const std::vector<std::vector<uint32_t>>& mat_in,
                          std::vector<uint32_t>* opt_nullvec = nullptr) noexcept {
    if (mat_in.empty() || mat_in[0].empty()) return 0u;
    auto a = mat_in;
    const size_t rows = a.size();
    const size_t cols = a[0].size();
    unsigned rank = 0u;
    std::vector<size_t> piv_cols;
    piv_cols.reserve(cols);

    for (size_t col = 0u; col < cols && rank < rows; ++col) {
        size_t piv = rank;
        while (piv < rows && a[piv][col] == 0u) ++piv;
        if (piv == rows) continue;
        std::swap(a[piv], a[rank]);
        const uint32_t inv = gf32_inv(a[rank][col]);
        for (size_t j = col; j < cols; ++j) {
            a[rank][j] = gf32_mul(a[rank][j], inv);
        }
        for (size_t r = 0u; r < rows; ++r) {
            if (r != rank && a[r][col] != 0u) {
                const uint32_t f = a[r][col];
                for (size_t j = col; j < cols; ++j) {
                    a[r][j] ^= gf32_mul(f, a[rank][j]);
                }
            }
        }
        piv_cols.push_back(col);
        ++rank;
    }

    if (opt_nullvec != nullptr && rank < cols) {
        size_t free_c = cols;
        for (size_t c = cols; c > 0u; --c) {
            const size_t cand = c - 1u;
            if (std::find(piv_cols.begin(), piv_cols.end(), cand) == piv_cols.end()) {
                free_c = cand;
                break;
            }
        }
        opt_nullvec->assign(cols, 0u);
        (*opt_nullvec)[free_c] = 1u;
        for (size_t r = 0u; r < rank; ++r) {
            (*opt_nullvec)[piv_cols[r]] = a[r][free_c];
        }
    }
    return rank;
}

// Balanced b-bank schedule of 27 native R4 ordinals starting at base_ord.
void build_balanced27_ordinals(uint64_t base_ord, uint32_t b, uint64_t out_ords27[kGroupSends]) noexcept {
    uint32_t wr = 0u;
    const uint32_t q_base = kGroupSends / b;
    const uint32_t q_rem = kGroupSends % b;
    for (uint32_t q = 0u; q < b; ++q) {
        const uint32_t cnt = q_base + ((q < q_rem) ? 1u : 0u);
        for (uint32_t j = 0u; j < cnt; ++j) {
            out_ords27[wr++] = base_ord + static_cast<uint64_t>(q) * kL + j;
        }
    }
}

// Hoisted R4 coefficient evaluation for R rows x C holes (cross-checked against r4_coeff).
void eval_r4_matrix_fast(const R4ProfileParams& r4,
                         const uint8_t code_seed[32],
                         uint64_t session_epoch,
                         bool ref_shake128,
                         const uint64_t* ords,
                         uint32_t n_rows,
                         const uint64_t* holes,
                         uint32_t n_cols,
                         uint32_t out_mat[/*n_rows*/][kMaxHoles]) noexcept {
    uint16_t y_pow[kMaxHoles][kMoments]{};
    const auto& tbl = serval::gf16_log_exp_tables();
    for (uint32_t c = 0u; c < n_cols; ++c) {
        const uint16_t y = static_cast<uint16_t>(holes[c] & (kWindow - 1u));
        y_pow[c][0] = 1u;
        for (uint32_t m = 1u; m < kMoments; ++m) {
            y_pow[c][m] = serval::gf16_mul_log(y_pow[c][m - 1u], y);
        }
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        uint32_t a[6]{};
        r4_row_moments(ref_shake128, kMoments, code_seed, session_epoch, ords[r], a);
        const uint32_t freq = r4_freq(r4, ords[r]);
        for (uint32_t c = 0u; c < n_cols; ++c) {
            const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(freq) * (holes[c] % 65535ULL)) % 65535ULL);
            uint32_t val = tbl.exp_table[idx];
            for (uint32_t m = 0u; m < kMoments; ++m) {
                val ^= gf32_mul_gf16(a[m], y_pow[c][m]);
            }
            out_mat[r][c] = val;
        }
    }
}

// Compute 2 x 27 left-nullspace H of a 27 x 25 matrix A (returns false if rank(A) < 25)
// and test all 351 2x2 determinants of H. out_fail_pairs receives the exact failing pair count.
bool certify_27x25_two_erasure_nullspace(const uint32_t A_in[kGroupSends][kMaxHoles],
                                         uint32_t H_out[2][kGroupSends],
                                         uint32_t& out_fail_pairs,
                                         uint32_t* opt_first_fail_a = nullptr,
                                         uint32_t* opt_first_fail_b = nullptr) noexcept {
    out_fail_pairs = 351u;
    uint32_t aug[kGroupSends][kMaxHoles + kGroupSends]{};
    for (uint32_t r = 0u; r < kGroupSends; ++r) {
        for (uint32_t c = 0u; c < kMaxHoles; ++c) {
            aug[r][c] = A_in[r][c];
        }
        aug[r][kMaxHoles + r] = 1u;
    }

    for (uint32_t col = 0u; col < kMaxHoles; ++col) {
        uint32_t piv = col;
        while (piv < kGroupSends && aug[piv][col] == 0u) ++piv;
        if (piv == kGroupSends) {
            return false;
        }
        if (piv != col) {
            for (uint32_t j = col; j < kMaxHoles + kGroupSends; ++j) {
                const uint32_t tmp = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        const uint32_t inv = gf32_inv(aug[col][col]);
        for (uint32_t j = col; j < kMaxHoles + kGroupSends; ++j) {
            aug[col][j] = gf32_mul(aug[col][j], inv);
        }
        for (uint32_t r = col + 1u; r < kGroupSends; ++r) {
            const uint32_t f = aug[r][col];
            if (f != 0u) {
                for (uint32_t j = col; j < kMaxHoles + kGroupSends; ++j) {
                    aug[r][j] ^= gf32_mul(f, aug[col][j]);
                }
            }
        }
    }

    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t j = 0u; j < kGroupSends; ++j) {
            H_out[r][j] = aug[kMaxHoles + r][kMaxHoles + j];
        }
    }

    uint32_t fails = 0u;
    for (uint32_t i = 0u; i < kGroupSends; ++i) {
        for (uint32_t j = i + 1u; j < kGroupSends; ++j) {
            const uint32_t det2 = gf32_mul(H_out[0][i], H_out[1][j]) ^ gf32_mul(H_out[0][j], H_out[1][i]);
            if (det2 == 0u) {
                if (fails == 0u) {
                    if (opt_first_fail_a) *opt_first_fail_a = i;
                    if (opt_first_fail_b) *opt_first_fail_b = j;
                }
                ++fails;
            }
        }
    }
    out_fail_pairs = fails;
    return (fails == 0u);
}

constexpr uint64_t kFirstMask[25] = {
    5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    62, 460, 944
};

constexpr uint64_t kSharedMask[25] = {
    3, 88, 134, 152, 173, 234, 237, 258, 322, 343, 407, 428, 492,
    513, 577, 598, 662, 683, 768, 832, 853, 917, 938, 1002, 1023
};

constexpr uint64_t kDistinctSingularMask[25] = {
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    239, 480, 562
};

// ----------------------------------------------------------------------------
// 1. R4 W=1024 Rank-24 Fixed-Window Witnesses, Nullspace H, Two-Stream Payloads & b=1..24 Schedules
// ----------------------------------------------------------------------------
void test_rank24_witnesses_nullspace_and_payloads() {
    std::printf("[1/4] Verifying R4 W=1024 rank-24 witnesses (351 pairs, H minors + direct GE + 2-stream payloads)...\n");
    constexpr size_t S = 1408u;

    serval_v2_options_t enc_opts{};
    CHECK(stream_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_R4, false) == SERVAL_STATUS_OK);
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.w = kWindow;
    enc_opts.packet_bytes = S;

    R4ProfileParams r4_params{};
    CHECK(r4_get_profile_params(kWindow, r4_params));
    CHECK(r4_params.L == 85u && r4_params.B_period == 24u);

    uint64_t bal12[kGroupSends]{};
    build_balanced27_ordinals(0ULL, 12u, bal12);
    CHECK(bal12[25] == 935ULL && bal12[26] == 936ULL);

    const uint64_t* masks[2] = {kFirstMask, kSharedMask};
    for (int m_idx = 0; m_idx < 2; ++m_idx) {
        const uint64_t* holes = masks[m_idx];
        uint32_t A_fast[kGroupSends][kMaxHoles]{};
        eval_r4_matrix_fast(r4_params, enc_opts.code_seed, enc_opts.session_epoch, false,
                            bal12, kGroupSends, holes, kMaxHoles, A_fast);

        std::vector<std::vector<uint32_t>> A_vec(kGroupSends, std::vector<uint32_t>(kMaxHoles));
        for (uint32_t r = 0u; r < kGroupSends; ++r) {
            for (uint32_t c = 0u; c < kMaxHoles; ++c) {
                const uint32_t ref_c = r4_coeff(false, kMoments, r4_params, enc_opts.code_seed,
                                                enc_opts.session_epoch, bal12[r], holes[c]);
                CHECK(A_fast[r][c] == ref_c);
                A_vec[r][c] = ref_c;
            }
        }
        CHECK(direct_gf32_rank(A_vec) == 25u);

        uint32_t H[2][kGroupSends]{};
        uint32_t fail_pairs = 0u;
        uint32_t fa = 0u, fb = 0u;
        const bool all_ok = certify_27x25_two_erasure_nullspace(A_fast, H, fail_pairs, &fa, &fb);
        CHECK(!all_ok);
        CHECK(fail_pairs == 1u);
        CHECK(fa == 25u && fb == 26u);

        // Verify H * A == 0 and rank(H) == 2
        for (uint32_t r = 0u; r < 2u; ++r) {
            for (uint32_t c = 0u; c < kMaxHoles; ++c) {
                uint32_t acc = 0u;
                for (uint32_t k = 0u; k < kGroupSends; ++k) {
                    acc ^= gf32_mul(H[r][k], A_fast[k][c]);
                }
                CHECK(acc == 0u);
            }
        }
        std::vector<std::vector<uint32_t>> H_vec = {
            std::vector<uint32_t>(H[0], H[0] + kGroupSends),
            std::vector<uint32_t>(H[1], H[1] + kGroupSends)
        };
        CHECK(direct_gf32_rank(H_vec) == 2u);

        // Exhaust all 351 lost pairs by BOTH 2x2 H minor AND direct 25x25 Gaussian elimination!
        uint32_t direct_fails = 0u;
        std::vector<uint32_t> kernel25;
        for (uint32_t i = 0u; i < kGroupSends; ++i) {
            for (uint32_t j = i + 1u; j < kGroupSends; ++j) {
                const uint32_t det2 = gf32_mul(H[0][i], H[1][j]) ^ gf32_mul(H[0][j], H[1][i]);
                std::vector<std::vector<uint32_t>> surv;
                surv.reserve(25u);
                for (uint32_t r = 0u; r < kGroupSends; ++r) {
                    if (r != i && r != j) surv.push_back(A_vec[r]);
                }
                std::vector<uint32_t> nv;
                const unsigned rk = direct_gf32_rank(surv, (i == 25u && j == 26u) ? &nv : nullptr);
                if (det2 == 0u) {
                    CHECK(rk == 24u);
                    CHECK(i == 25u && j == 26u);
                    kernel25 = nv;
                    ++direct_fails;
                } else {
                    CHECK(rk == 25u);
                }
            }
        }
        CHECK(direct_fails == 1u);
        CHECK(kernel25.size() == 25u);
        for (uint32_t x : kernel25) {
            CHECK(x != 0u);
        }

        if (m_idx == 0) {
            CHECK(kernel25[0] == 0xf9f7c5d2u && kernel25[24] == 0x00000001u);
            uint32_t dot25 = 0u, dot26 = 0u;
            for (uint32_t c = 0u; c < 25u; ++c) {
                dot25 ^= gf32_mul(A_fast[25][c], kernel25[c]);
                dot26 ^= gf32_mul(A_fast[26][c], kernel25[c]);
            }
            CHECK(dot25 == 0xa1d7287cu && dot26 == 0x98f71f31u);
        }

        // Real encoder + M2 decoder two-stream indistinguishability test!
        serval_v2_options_t dec_opts = enc_opts;
        dec_opts.role = SERVAL_V2_ROLE_DECODER;
        size_t enc_ws = 0u, dec_ws = 0u;
        CHECK(r4_encoder_workspace_bytes(&enc_opts, &enc_ws) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_workspace_bytes(&dec_opts, &dec_ws) == SERVAL_STATUS_OK);
        AlignedBuf ew0(enc_ws), ew1(enc_ws), dw(dec_ws);

        R4Encoder* enc0 = nullptr;
        R4Encoder* enc1 = nullptr;
        M2Decoder* dec = nullptr;
        CHECK(r4_encoder_create(&enc_opts, ew0.ptr, enc_ws, &enc0) == SERVAL_STATUS_OK);
        CHECK(r4_encoder_create(&enc_opts, ew1.ptr, enc_ws, &enc1) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_create(&dec_opts, dw.ptr, dec_ws, &dec) == SERVAL_STATUS_OK);

        std::vector<std::array<uint8_t, S>> src0(kWindow), src1(kWindow);
        bool is_hole[kWindow]{};
        int hole_pos[kWindow];
        std::fill(std::begin(hole_pos), std::end(hole_pos), -1);
        for (uint32_t c = 0u; c < 25u; ++c) {
            is_hole[holes[c]] = true;
            hole_pos[holes[c]] = static_cast<int>(c);
        }
        uint32_t prng = 0x12345678u + static_cast<uint32_t>(m_idx);
        const serval::KernelTable* v2_kt = nullptr;
        CHECK(resolve_v2_kernels(enc_opts.isa, v2_kt) == SERVAL_STATUS_OK);

        for (uint32_t s = 0u; s < kWindow; ++s) {
            for (size_t b = 0u; b < S; ++b) {
                prng = prng * 1664525u + 1013904223u;
                src0[s][b] = static_cast<uint8_t>(prng >> 24u);
            }
            src1[s] = src0[s];
            if (is_hole[s]) {
                std::array<uint8_t, S> base_mask{};
                for (size_t b = 0u; b < S; ++b) base_mask[b] = static_cast<uint8_t>((b * 73u + 0x5Au) | 1u);
                packet_mul_add_gf32(*v2_kt, src1[s].data(), base_mask.data(),
                                    kernel25[static_cast<size_t>(hole_pos[s])], S);
                CHECK(src1[s] != src0[s]);
            }
            CHECK(r4_encoder_add_source(enc0, s, src0[s].data(), S) == SERVAL_STATUS_OK);
            CHECK(r4_encoder_add_source(enc1, s, src1[s].data(), S) == SERVAL_STATUS_OK);
            if (!is_hole[s]) {
                CHECK(src0[s] == src1[s]);
                CHECK(m2_decoder_add_source(dec, s, src0[s].data(), S) == SERVAL_STATUS_OK);
            }
        }

        std::vector<std::array<uint8_t, S>> rep0(kGroupSends), rep1(kGroupSends);
        for (uint32_t r = 0u; r < kGroupSends; ++r) {
            size_t w0 = 0u, w1 = 0u;
            CHECK(r4_encoder_emit_repair(enc0, bal12[r], rep0[r].data(), S, &w0) == SERVAL_STATUS_OK && w0 == S);
            CHECK(r4_encoder_emit_repair(enc1, bal12[r], rep1[r].data(), S, &w1) == SERVAL_STATUS_OK && w1 == S);
            if (r < 25u) {
                CHECK(rep0[r] == rep1[r]);
            } else {
                CHECK(rep0[r] != rep1[r]);
            }
        }

        uint32_t dep_cnt = 0u;
        for (uint32_t r = 0u; r < 25u; ++r) {
            const serval_status_t st = m2_decoder_add_repair(dec, bal12[r], kWindow - 1u, rep0[r].data(), S);
            CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
            if (st == SERVAL_STATUS_DEPENDENT_REPAIR) ++dep_cnt;
        }
        const auto st_bad = m2_decoder_stats(dec);
        CHECK(dep_cnt == 1u);
        CHECK(st_bad.active_pivots == 24u);
        CHECK(st_bad.pending_deliveries == 0u);
        CHECK(st_bad.total_recovered == 0u);

        CHECK(m2_decoder_reset(dec, 0ULL) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < kWindow; ++s) {
            if (!is_hole[s]) {
                CHECK(m2_decoder_add_source(dec, s, src0[s].data(), S) == SERVAL_STATUS_OK);
            }
        }
        uint32_t rec_good = 0u;
        std::array<uint8_t, S> out_pkt{};
        for (uint32_t r = 2u; r < kGroupSends; ++r) {
            const serval_status_t st = m2_decoder_add_repair(dec, bal12[r], kWindow - 1u, rep0[r].data(), S);
            CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
            while (m2_decoder_stats(dec).pending_deliveries > 0u) {
                uint64_t seq = 0u;
                size_t len = 0u;
                CHECK(m2_decoder_pop_recovered(dec, &seq, nullptr, out_pkt.data(), S, &len) == SERVAL_STATUS_OK);
                CHECK(len == S && seq < kWindow && is_hole[seq]);
                CHECK(out_pkt == src0[seq]);
                ++rec_good;
            }
        }
        CHECK(rec_good == 25u);

        r4_encoder_destroy(enc0);
        r4_encoder_destroy(enc1);
        m2_decoder_destroy(dec);
    }

    // Verify kSharedMask defeats EVERY b = 1..12 balanced schedule, while b = 13..24 pass on kSharedMask!
    for (uint32_t b = 1u; b <= 24u; ++b) {
        uint64_t ords[kGroupSends]{};
        build_balanced27_ordinals(0ULL, b, ords);
        uint32_t A_b[kGroupSends][kMaxHoles]{};
        eval_r4_matrix_fast(r4_params, enc_opts.code_seed, enc_opts.session_epoch, false,
                            ords, kGroupSends, kSharedMask, kMaxHoles, A_b);
        uint32_t H_b[2][kGroupSends]{};
        uint32_t fails_b = 0u;
        uint32_t fa_b = 0u, fb_b = 0u;
        const bool ok_b = certify_27x25_two_erasure_nullspace(A_b, H_b, fails_b, &fa_b, &fb_b);
        if (b <= 12u) {
            CHECK(!ok_b && fails_b >= 1u);
            if (b == 11u) {
                // On b=11, failure occurs EXCLUSIVELY at indices (11, 14) == ordinals (257, 342),
                // leaving the exact same 25 surviving rows as b=12 without {935, 936}; deleting
                // b=11 final two ordinals (ords[25], ords[26]) retains full rank 25!
                CHECK(fails_b == 1u);
                CHECK(fa_b == 11u && fb_b == 14u);
                CHECK(ords[11] == 257ULL && ords[14] == 342ULL);
                std::vector<std::vector<uint32_t>> surv_tail25(25u, std::vector<uint32_t>(25u));
                for (uint32_t r = 0u; r < 25u; ++r) {
                    for (uint32_t c = 0u; c < 25u; ++c) {
                        surv_tail25[r][c] = A_b[r][c];
                    }
                }
                CHECK(direct_gf32_rank(surv_tail25) == 25u);
            }
        } else {
            CHECK(ok_b && fails_b == 0u);
        }
    }

    // Verify kDistinctSingularMask: consecutive ordinals 0..24 have rank 24, replacing 24 -> 2040 has rank 25!
    {
        std::vector<std::vector<uint32_t>> M_pref(25u, std::vector<uint32_t>(25u));
        for (uint32_t r = 0u; r < 25u; ++r) {
            for (uint32_t c = 0u; c < 25u; ++c) {
                M_pref[r][c] = r4_coeff(false, kMoments, r4_params, enc_opts.code_seed,
                                        enc_opts.session_epoch, r, kDistinctSingularMask[c]);
            }
        }
        CHECK(direct_gf32_rank(M_pref) == 24u);
        for (uint32_t c = 0u; c < 25u; ++c) {
            M_pref[24][c] = r4_coeff(false, kMoments, r4_params, enc_opts.code_seed,
                                     enc_opts.session_epoch, 2040ULL, kDistinctSingularMask[c]);
        }
        CHECK(direct_gf32_rank(M_pref) == 25u);
    }
}

// ----------------------------------------------------------------------------
// 2. M2 Reorder-Capacity Lag Admission Boundary (lag <= 64 vs lag >= 65)
// ----------------------------------------------------------------------------
void test_lag_horizon_admission_boundary() {
    std::printf("[2/4] Verifying M2-DEC lag=64/65 reorder-capacity admission boundary...\n");
    constexpr size_t S = 1408u;

    serval_v2_options_t enc_opts{};
    CHECK(stream_config_default(&enc_opts, SERVAL_WIRE_V2_STREAM_R4, false) == SERVAL_STATUS_OK);
    enc_opts.role = SERVAL_V2_ROLE_ENCODER;
    enc_opts.w = kWindow;
    enc_opts.packet_bytes = S;
    serval_v2_options_t dec_opts = enc_opts;
    dec_opts.role = SERVAL_V2_ROLE_DECODER;

    size_t enc_ws = 0u, dec_ws = 0u;
    CHECK(r4_encoder_workspace_bytes(&enc_opts, &enc_ws) == SERVAL_STATUS_OK);
    CHECK(m2_decoder_workspace_bytes(&dec_opts, &dec_ws) == SERVAL_STATUS_OK);
    AlignedBuf ew(enc_ws), dw(dec_ws);
    R4Encoder* enc = nullptr;
    M2Decoder* dec = nullptr;
    CHECK(r4_encoder_create(&enc_opts, ew.ptr, enc_ws, &enc) == SERVAL_STATUS_OK);
    CHECK(m2_decoder_create(&dec_opts, dw.ptr, dec_ws, &dec) == SERVAL_STATUS_OK);

    std::vector<std::array<uint8_t, S>> src(kWindow + 100u);
    for (uint32_t s = 0u; s < src.size(); ++s) {
        std::memset(src[s].data(), static_cast<int>((s * 37u + 11u) & 0xFFu), S);
    }
    bool is_hole[kWindow]{};
    for (uint64_t h : kFirstMask) is_hole[h] = true;

    for (uint32_t s = 0u; s < kWindow; ++s) {
        CHECK(r4_encoder_add_source(enc, s, src[s].data(), S) == SERVAL_STATUS_OK);
    }
    uint64_t bal12[kGroupSends]{};
    build_balanced27_ordinals(0ULL, 12u, bal12);
    std::vector<std::array<uint8_t, S>> rep(kGroupSends);
    for (uint32_t r = 0u; r < kGroupSends; ++r) {
        size_t wr = 0u;
        CHECK(r4_encoder_emit_repair(enc, bal12[r], rep[r].data(), S, &wr) == SERVAL_STATUS_OK && wr == S);
    }

    for (uint32_t lag : {0u, 1u, 32u, 63u, 64u, 65u, 90u}) {
        CHECK(m2_decoder_reset(dec, 0ULL) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < kWindow; ++s) {
            if (!is_hole[s]) CHECK(m2_decoder_add_source(dec, s, src[s].data(), S) == SERVAL_STATUS_OK);
        }
        for (uint32_t s = kWindow; s < kWindow + lag; ++s) {
            CHECK(m2_decoder_add_source(dec, s, src[s].data(), S) == SERVAL_STATUS_OK);
        }
        uint32_t expired = 0u, rec = 0u;
        std::array<uint8_t, S> out_pkt{};
        for (uint32_t r = 2u; r < kGroupSends; ++r) {
            const serval_status_t st = m2_decoder_add_repair(dec, bal12[r], kWindow - 1u, rep[r].data(), S);
            if (st == SERVAL_STATUS_EXPIRED_UNRECOVERABLE) ++expired;
            while (m2_decoder_stats(dec).pending_deliveries > 0u) {
                uint64_t seq = 0u;
                size_t len = 0u;
                CHECK(m2_decoder_pop_recovered(dec, &seq, nullptr, out_pkt.data(), S, &len) == SERVAL_STATUS_OK);
                CHECK(out_pkt == src[seq]);
                ++rec;
            }
        }
        if (lag <= 64u) {
            CHECK(expired == 0u && rec == 25u);
        } else {
            CHECK(expired == 25u && rec == 0u);
        }
    }
    r4_encoder_destroy(enc);
    m2_decoder_destroy(dec);
}

// ----------------------------------------------------------------------------
// 3. Valid W=128 (L=15, B=16, scale=257) 5-Hole Same-Residue mod 15 Fixture
// ----------------------------------------------------------------------------
void test_w128_five_hole_same_residue_fixture() {
    std::printf("[3/4] Verifying W=128 (L=15, B=16) 5-hole same-residue mod 15 fixture ({18, 33, 63, 93, 138})...\n");
    constexpr size_t S = 1408u;

    R4ProfileParams rp128{};
    CHECK(r4_get_profile_params(128u, rp128));
    CHECK(rp128.L == 15u && rp128.B_period == 16u && rp128.base_scale == 257u);

    serval_v2_options_t e128{};
    CHECK(stream_config_default(&e128, SERVAL_WIRE_V2_STREAM_R4, false) == SERVAL_STATUS_OK);
    e128.role = SERVAL_V2_ROLE_ENCODER;
    e128.w = 128u;
    e128.packet_bytes = S;
    serval_v2_options_t d128 = e128;
    d128.role = SERVAL_V2_ROLE_DECODER;

    size_t nw_e = 0u, nw_d = 0u;
    CHECK(r4_encoder_workspace_bytes(&e128, &nw_e) == SERVAL_STATUS_OK);
    CHECK(m2_decoder_workspace_bytes(&d128, &nw_d) == SERVAL_STATUS_OK);
    AlignedBuf bw_e(nw_e), bw_d(nw_d);

    std::vector<std::array<uint8_t, S>> src(140u);
    for (uint32_t s = 0u; s < src.size(); ++s) {
        std::memset(src[s].data(), static_cast<int>((s * 37u + 11u) & 0xFFu), S);
    }

    const uint32_t holes5[5] = {18u, 33u, 63u, 93u, 138u};
    for (uint32_t h : holes5) {
        CHECK((h % 15u) == 3u);
    }

    for (int jump_mode = 0; jump_mode < 2; ++jump_mode) {
        R4Encoder* en = nullptr;
        M2Decoder* de = nullptr;
        CHECK(r4_encoder_create(&e128, bw_e.ptr, nw_e, &en) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_create(&d128, bw_d.ptr, nw_d, &de) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s <= 138u; ++s) {
            CHECK(r4_encoder_add_source(en, s, src[s].data(), S) == SERVAL_STATUS_OK);
            bool miss = false;
            for (uint32_t h : holes5) if (h == s) miss = true;
            if (!miss) CHECK(m2_decoder_add_source(de, s, src[s].data(), S) == SERVAL_STATUS_OK);
        }
        uint32_t sent = 0u, rec = 0u, dep = 0u;
        std::array<uint8_t, S> wire{}, out_pkt{};
        for (uint32_t k = 0u; rec < 5u && k < 40u; ++k) {
            const uint64_t ord = (jump_mode == 0) ? (195ULL + k) : ((k < 4u) ? (195ULL + k) : 240ULL);
            size_t wr = 0u;
            CHECK(r4_encoder_emit_repair(en, ord, wire.data(), S, &wr) == SERVAL_STATUS_OK && wr == S);
            ++sent;
            const serval_status_t st = m2_decoder_add_repair(de, ord, 138ULL, wire.data(), S);
            if (st == SERVAL_STATUS_DEPENDENT_REPAIR) ++dep;
            while (m2_decoder_stats(de).pending_deliveries > 0u) {
                uint64_t seq = 0u;
                size_t len = 0u;
                CHECK(m2_decoder_pop_recovered(de, &seq, nullptr, out_pkt.data(), S, &len) == SERVAL_STATUS_OK);
                CHECK(out_pkt == src[seq]);
                ++rec;
            }
        }
        CHECK(rec == 5u);
        if (jump_mode == 0) {
            CHECK(sent == 31u && dep == 26u);
        } else {
            CHECK(sent == 5u && dep == 0u);
        }
        r4_encoder_destroy(en);
        m2_decoder_destroy(de);
    }
}

// ----------------------------------------------------------------------------
// 4. Public v1 Contiguous Batch API Across All 351/351 Pairs on Frozen W=1024 Witness Masks
// ----------------------------------------------------------------------------
void test_public_v1_contiguous_batch_all_351_pairs() {
    std::printf("[4/4] Verifying public v1 contiguous batch API across all 351/351 pairs on all 3 witness masks...\n");
    constexpr size_t S = 1408u;

    serval_stream_config_t v1_cfg{};
    serval_stream_config_default(&v1_cfg);
    v1_cfg.window_size = kWindow;
    v1_cfg.packet_bytes = S;
    serval_stream_encoder_t* v1_enc = nullptr;
    serval_stream_decoder_t* v1_dec = nullptr;
    CHECK(serval_stream_encoder_create(&v1_cfg, &v1_enc) == SERVAL_STATUS_OK);
    CHECK(serval_stream_decoder_create(&v1_cfg, nullptr, nullptr, &v1_dec) == SERVAL_STATUS_OK);

    std::vector<std::array<uint8_t, S>> src(kWindow);
    uint32_t prng = 0x9E3779B9u;
    for (uint32_t s = 0u; s < kWindow; ++s) {
        for (size_t b = 0u; b < S; ++b) {
            prng = prng * 1664525u + 1013904223u;
            src[s][b] = static_cast<uint8_t>(prng >> 24u);
        }
    }

    const uint64_t* test_masks[3] = {kFirstMask, kSharedMask, kDistinctSingularMask};
    for (int m_idx = 0; m_idx < 3; ++m_idx) {
        const uint64_t* holes = test_masks[m_idx];
        bool is_hole[kWindow]{};
        for (uint32_t c = 0u; c < kMaxHoles; ++c) is_hole[holes[c]] = true;

        CHECK(serval_stream_encoder_reset(v1_enc, &v1_cfg) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < kWindow; ++s) {
            CHECK(serval_stream_encoder_add_source_packet(v1_enc, s, src[s].data(), S) == SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> v1_wire(kGroupSends * S);
        serval_stream_repair_header_t v1_hdrs[kGroupSends]{};
        CHECK(serval_stream_encoder_emit_repair_batch_contiguous(
                  v1_enc, kGroupSends, v1_wire.data(), v1_wire.size(), S, v1_hdrs) == SERVAL_STATUS_OK);

        for (uint32_t da = 0u; da < kGroupSends; ++da) {
            for (uint32_t db = da + 1u; db < kGroupSends; ++db) {
                CHECK(serval_stream_decoder_reset(v1_dec, &v1_cfg, nullptr, nullptr) == SERVAL_STATUS_OK);
                for (uint32_t s = 0u; s < kWindow; ++s) {
                    if (!is_hole[s]) {
                        CHECK(serval_stream_decoder_add_source_packet(v1_dec, s, src[s].data(), S) == SERVAL_STATUS_OK);
                    }
                }
                serval_stream_repair_header_t kept_h[kMaxHoles]{};
                const uint8_t* kept_p[kMaxHoles]{};
                uint32_t kp = 0u;
                for (uint32_t i = 0u; i < kGroupSends; ++i) {
                    if (i != da && i != db) {
                        kept_h[kp] = v1_hdrs[i];
                        kept_p[kp] = v1_wire.data() + i * S;
                        ++kp;
                    }
                }
                CHECK(kp == kMaxHoles);
                CHECK(serval_stream_decoder_add_repair_batch(v1_dec, kept_h, kept_p, nullptr, kMaxHoles) == SERVAL_STATUS_OK);
                uint32_t rec = 0u;
                std::array<uint8_t, S> out_pkt{};
                while (serval_stream_decoder_recovered_count(v1_dec) > 0u) {
                    uint64_t seq = 0u;
                    size_t len = 0u;
                    CHECK(serval_stream_decoder_pop_recovered(v1_dec, &seq, out_pkt.data(), S, &len) == SERVAL_STATUS_OK);
                    CHECK(len == S && seq < kWindow && is_hole[seq] && out_pkt == src[seq]);
                    ++rec;
                }
                CHECK(rec == kMaxHoles);
            }
        }
    }

    serval_stream_encoder_destroy(v1_enc);
    serval_stream_decoder_destroy(v1_dec);
}

} // namespace


// 5. Astra §1.3.1-1.3.4 protocol & ordinal-period regression fixtures:
//    - UEP GF16 32,768-ordinal row period (r vs r + 32768) vs full 31-bit UEP GF32
//    - UEP GF8 context-local A -> B -> A duplicate-row tracking
//    - UEP packed-directive scheduling hints (low 31-bit CRC binding) & STRICT_KNOWN_CHECK
//    - T32 127/128 ordinal horizon, 255/256 endpoint wrap, nonzero decoder join & zero-source emission
void test_uep_and_t32_protocol_contract_fixtures() {
    // (a) §1.3.1: UEP GF16 32,768-ordinal Cauchy row period vs UEP GF32 full 31-bit domain
    for (uint32_t law : {uint32_t{SERVAL_V2_LAW_UEP_GF16_CAUCHY}, uint32_t{SERVAL_V2_LAW_UEP_2TIER_EGS}}) {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.packet_bytes = 64u;
        opts.coding_law = law;
        size_t enc_ws = 0u, dec_ws = 0u, max_wire = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_ws) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec_ws) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&opts, &max_wire) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(enc_ws), dbuf(dec_ws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ebuf.ptr, enc_ws, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dbuf.ptr, dec_ws, &dec) == SERVAL_STATUS_OK);

        std::array<uint8_t, 64> p0{}, p1{}, p2{};
        for (size_t i = 0u; i < 64u; ++i) {
            p0[i] = static_cast<uint8_t>(0x11u + i);
            p1[i] = static_cast<uint8_t>(0x55u + 3u * i);
            p2[i] = static_cast<uint8_t>(0x99u + 7u * i);
        }
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, p0.data(), 64u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, p1.data(), 64u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 2u, SERVAL_UEP_TIER_HIGH, p2.data(), 64u) == SERVAL_STATUS_OK);
        // Receiver gets seq 2 only (holes at seq 0 and seq 1).
        CHECK(serval_stream_v2_decoder_add_source(dec, 2u, SERVAL_UEP_TIER_HIGH, p2.data(), 64u) == SERVAL_STATUS_OK);

        std::vector<uint8_t> rep_a(max_wire), rep_b(max_wire), rep_c(max_wire);
        size_t len_a = 0u, len_b = 0u, len_c = 0u;
        const uint64_t ord_r = 5u;
        const uint64_t ord_alias = ord_r + 32768u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_r, rep_a.data(), max_wire, &len_a) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_alias, rep_b.data(), max_wire, &len_b) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_r + 2u, rep_c.data(), max_wire, &len_c) == SERVAL_STATUS_OK);

        CHECK(serval_stream_v2_decoder_add_repair(dec, ord_r, 2u, rep_a.data(), len_a) == SERVAL_STATUS_OK);
        const serval_status_t st_b = serval_stream_v2_decoder_add_repair(dec, ord_alias, 2u, rep_b.data(), len_b);
        if (law == SERVAL_V2_LAW_UEP_GF16_CAUCHY) {
            // Exact 32,768-ordinal period: identical GF16 wire payload & dependent row on unchanged support!
            CHECK(len_a == len_b && std::memcmp(rep_a.data() + 16u, rep_b.data() + 16u, len_a - 16u) == 0);
            CHECK(st_b == SERVAL_STATUS_DEPENDENT_REPAIR);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_r + 2u, 2u, rep_c.data(), len_c) == SERVAL_STATUS_OK);
        } else {
            // GF32 uses full 31-bit domain: (r, r + 32768) is full rank and recovers both holes immediately!
            CHECK(st_b == SERVAL_STATUS_OK);
        }
        uint32_t popped = 0u;
        std::array<uint8_t, 64> out{};
        uint64_t rseq = 0u;
        size_t rlen = 0u;
        while (serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, out.data(), 64u, &rlen) == SERVAL_STATUS_OK) {
            CHECK(rlen == 64u && ((rseq == 0u && out == p0) || (rseq == 1u && out == p1)));
            ++popped;
        }
        CHECK(popped == 2u);
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }

    // (b) §1.3.2 & §1.3.3: UEP GF8 context-local A -> B -> A duplicate tracking,
    //     packed-directive low-31-bit CRC hint contract, and STRICT_KNOWN_CHECK all-known verification
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.packet_bytes = 32u;
        opts.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        size_t enc_ws = 0u, dec_ws = 0u, max_wire = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_ws) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec_ws) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&opts, &max_wire) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(enc_ws), dbuf_fast(dec_ws), dbuf_strict(dec_ws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec_fast = nullptr;
        serval_stream_v2_decoder_t* dec_strict = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ebuf.ptr, enc_ws, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dbuf_fast.ptr, dec_ws, &dec_fast) == SERVAL_STATUS_OK);
        serval_v2_options_t opts_strict = opts;
        opts_strict.flags |= SERVAL_V2_FLAG_UEP_STRICT_KNOWN_CHECK;
        CHECK(serval_stream_v2_decoder_create(&opts_strict, dbuf_strict.ptr, dec_ws, &dec_strict) == SERVAL_STATUS_OK);

        std::array<uint8_t, 32> s0{}, s1{};
        for (size_t i = 0u; i < 32u; ++i) {
            s0[i] = static_cast<uint8_t>(0x21u + i);
            s1[i] = static_cast<uint8_t>(0x84u ^ i);
        }
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, s0.data(), 32u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_LOW, s1.data(), 32u) == SERVAL_STATUS_OK);

        // Context A (HIGH_ONLY on seq {0}) -> duplicate ord31=1 in Context A -> Context B (FULL on seq {0,1}) -> back to Context A!
        uint64_t ord_a = 0u, ord_b = 0u, ord_b_hint = 0u;
        CHECK(serval_stream_v2_pack_uep_repair_ord(1u, SERVAL_UEP_DIRECTIVE_HIGH_ONLY, 0u, 0u, &ord_a) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_pack_uep_repair_ord(2u, SERVAL_UEP_DIRECTIVE_FULL, 0u, 0u, &ord_b) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_pack_uep_repair_ord(2u, SERVAL_UEP_DIRECTIVE_HIGH_MID, 0u, 0u, &ord_b_hint) == SERVAL_STATUS_OK);

        std::vector<uint8_t> w_a1(max_wire), w_b(max_wire), w_a2(max_wire);
        size_t la1 = 0u, lb = 0u, la2 = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_a, w_a1.data(), max_wire, &la1) == SERVAL_STATUS_OK);
        // Same context A with duplicate row label ord31=1 is rejected by context-local GF8 tracker:
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_a, w_a2.data(), max_wire, &la2) == SERVAL_STATUS_CAPACITY_EXCEEDED);
        // Switching to Context B (FULL) succeeds, and switching back to Context A resets the single-context tracker cleanly:
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_b, w_b.data(), max_wire, &lb) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_a, w_a2.data(), max_wire, &la2) == SERVAL_STATUS_OK);
        CHECK(la1 == la2 && std::memcmp(w_a1.data(), w_a2.data(), la1) == 0);

        // §1.3.3: Both decoders know s0 & s1 (all-known n_unk == 0 path).
        // First verify a distinct packed directive hint with the SAME low-31-bit ord31=2 passes CRC16 cleanly!
        for (serval_stream_v2_decoder_t* d : {dec_fast, dec_strict}) {
            CHECK(serval_stream_v2_decoder_add_source(d, 0u, SERVAL_UEP_TIER_HIGH, s0.data(), 32u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_source(d, 1u, SERVAL_UEP_TIER_LOW, s1.data(), 32u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(d, ord_b_hint, 1u, w_b.data(), lb) == SERVAL_STATUS_DEPENDENT_REPAIR);
        }
        // Now flip one payload byte in w_b (leaving header & CRC16 valid):
        // default fast decoder takes zero-unknown early-out (DEPENDENT_REPAIR),
        // while STRICT_KNOWN_CHECK verifies the equation and returns INCONSISTENT_EQUATION!
        std::vector<uint8_t> w_b_corrupt = w_b;
        w_b_corrupt[16u] ^= 0x01u;
        CHECK(serval_stream_v2_decoder_add_repair(dec_fast, 2u, 1u, w_b_corrupt.data(), lb) == SERVAL_STATUS_DEPENDENT_REPAIR);
        CHECK(serval_stream_v2_decoder_add_repair(dec_strict, 2u, 1u, w_b_corrupt.data(), lb) == SERVAL_STATUS_INCONSISTENT_EQUATION);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec_fast);
        serval_stream_v2_decoder_destroy(dec_strict);
    }

    // (c) §1.3.4: T32 zero-source emission, nonzero decoder mid-stream join, 255->256 endpoint wrap, and 127/128 ordinal horizon
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.packet_bytes = 64u;
        size_t enc_ws = 0u, dec_ws = 0u, max_wire = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_ws) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec_ws) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&opts, &max_wire) == SERVAL_STATUS_OK);
        CHECK(max_wire == 67u);
        AlignedBuf ebuf(enc_ws), dbuf(dec_ws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ebuf.ptr, enc_ws, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dbuf.ptr, dec_ws, &dec) == SERVAL_STATUS_OK);

        // Encoder enforces contiguous 0-based initial sequence (nonzero initial seq rejected fail-closed):
        std::array<uint8_t, 64> dummy{};
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, 0u, dummy.data(), 64u) == SERVAL_STATUS_INVALID_ARGUMENT);

        // Zero-source emission before any source is added produces a valid 67-byte all-zero body:
        std::array<uint8_t, 67> rep0{};
        size_t rep0_len = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep0.data(), rep0.size(), &rep0_len) == SERVAL_STATUS_OK);
        CHECK(rep0_len == 67u);
        for (size_t i = 3u; i < 67u; ++i) CHECK(rep0[i] == 0u);
        CHECK(serval_stream_v2_encoder_reset(enc, opts.session_epoch) == SERVAL_STATUS_OK);

        // Stream advances 0..259 while receiver joins mid-stream at seq = 196 (full W=64 window 196..259 crossing 255 -> 256 wrap, holes at 255 & 256):
        std::array<uint8_t, 64> p255{}, p256{};
        for (uint64_t seq = 0u; seq <= 259u; ++seq) {
            std::array<uint8_t, 64> pkt{};
            for (size_t i = 0u; i < 64u; ++i) pkt[i] = static_cast<uint8_t>((seq * 13u + i) & 0xFFu);
            if (seq == 255u) p255 = pkt;
            if (seq == 256u) p256 = pkt;
            CHECK(serval_stream_v2_encoder_add_source(enc, seq, 0u, pkt.data(), 64u) == SERVAL_STATUS_OK);
            if (seq >= 196u && seq != 255u && seq != 256u) {
                CHECK(serval_stream_v2_decoder_add_source(dec, seq, 0u, pkt.data(), 64u) == SERVAL_STATUS_OK);
            }
        }
        // Ordinal horizon: ord=10 then ord=10+127=137 accepted, while stale ord=9 (128 behind 137) is rejected!
        std::array<uint8_t, 67> r_lo{}, r_hi{}, r_bad{};
        size_t l_lo = 0u, l_hi = 0u, l_bad = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 10u, r_lo.data(), 67u, &l_lo) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 137u, r_hi.data(), 67u, &l_hi) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 9u, r_bad.data(), 67u, &l_bad) == SERVAL_STATUS_CAPACITY_EXCEEDED);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 138u, r_bad.data(), 67u, &l_bad) == SERVAL_STATUS_CAPACITY_EXCEEDED);

        CHECK(serval_stream_v2_decoder_add_repair(dec, 10u, 259u, r_lo.data(), l_lo) == SERVAL_STATUS_OK);
        // Stale repair ord=9 (128 behind newest repair 137 once 137 is admitted) is rejected on decoder too:
        CHECK(serval_stream_v2_decoder_add_repair(dec, 137u, 259u, r_hi.data(), l_hi) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 9u, 259u, r_lo.data(), l_lo) != SERVAL_STATUS_OK);
        uint32_t mask = 0u;
        for (int k = 0; k < 2; ++k) {
            uint64_t rseq = 0u;
            size_t rlen = 0u;
            std::array<uint8_t, 64> out{};
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, out.data(), 64u, &rlen) == SERVAL_STATUS_OK);
            CHECK(rlen == 64u && ((rseq == 255u && out == p255) || (rseq == 256u && out == p256)));
            mask |= (rseq == 255u) ? 1u : 2u;
        }
        CHECK(mask == 3u);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
}


#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS)
void test_uep_fused_dot_self_alias_all_isas() {
    // P1-3 regression suite: exercise fused_dot_1dst_gf16 and fused_dot_1dst_gf8 exact dst == srcs[i]
    // self-aliasing (including cnt=1, coeff=2, accumulate=false, q_simd=16, plane_stride=32 AND
    // q_simd == plane_stride, accumulate=true, multi-alias cancellation, and mixed disjoint sources)
    // across EVERY compiled KernelTable backend without violating matmul disjointness preconditions.
    const serval::KernelTable& scalar_kt = serval::get_kernels_for_isa(serval::IsaLevel::Scalar);
    const serval::IsaLevel isas[] = {
        serval::IsaLevel::Scalar,
        serval::IsaLevel::Ssse3,
        serval::IsaLevel::Avx128,
        serval::IsaLevel::Avx2,
        serval::IsaLevel::Avx2Gfni,
        serval::IsaLevel::Avx512,
        serval::IsaLevel::Avx512Gfni,
        serval::IsaLevel::Neon,
    };
    const size_t strides[] = {32u, 64u, 192u};
    const size_t q_simds[] = {16u, 32u, 64u, 192u};

    for (serval::IsaLevel req_isa : isas) {
        const serval::KernelTable& kt = serval::get_kernels_for_isa(req_isa);
        for (size_t ps : strides) {
            for (size_t qs : q_simds) {
                if (qs > ps) continue;
                AlignedBuf init_dst(2u * ps), s_a(2u * ps), s_b(2u * ps);
                AlignedBuf got(2u * ps), ref(2u * ps), clean_self(2u * ps);
                auto* p_init = static_cast<uint8_t*>(init_dst.ptr);
                auto* p_a = static_cast<uint8_t*>(s_a.ptr);
                auto* p_b = static_cast<uint8_t*>(s_b.ptr);
                auto* p_got = static_cast<uint8_t*>(got.ptr);
                auto* p_ref = static_cast<uint8_t*>(ref.ptr);
                auto* p_self = static_cast<uint8_t*>(clean_self.ptr);
                for (size_t b = 0u; b < 2u * ps; ++b) {
                    p_init[b] = static_cast<uint8_t>((b * 37u + 11u) ^ 0xA5u);
                    p_a[b] = static_cast<uint8_t>((b * 53u + 7u) ^ 0x3Cu);
                    p_b[b] = static_cast<uint8_t>((b * 97u + 23u) ^ 0x69u);
                }

                // 1) Minimal single-source self-alias (cnt=1, srcs[0]==dst, coeff=2 and 0x5A3C, acc=false/true)
                for (uint16_t c16 : {uint16_t{0u}, uint16_t{1u}, uint16_t{2u}, uint16_t{0x5A3Cu}}) {
                    for (bool acc : {false, true}) {
                        std::memcpy(p_got, p_init, 2u * ps);
                        std::memcpy(p_ref, p_init, 2u * ps);
                        std::memcpy(p_self, p_init, 2u * ps);
                        const uint8_t* alias_srcs[1] = {p_got};
                        const uint8_t* disj_srcs[1] = {p_self};
                        serval::v2::stream::uep_test_fused_dot_1dst_gf16(
                            kt, p_got, alias_srcs, &c16, 1u, ps, qs, acc);
                        serval::v2::stream::uep_test_fused_dot_1dst_gf16(
                            scalar_kt, p_ref, disj_srcs, &c16, 1u, ps, qs, acc);
                        CHECK(std::memcmp(p_got, p_ref, 2u * ps) == 0);
                    }
                }

                // 2) Mixed multi-alias + disjoint sources in GF16
                for (bool acc : {false, true}) {
                    std::memcpy(p_got, p_init, 2u * ps);
                    std::memcpy(p_ref, p_init, 2u * ps);
                    std::memcpy(p_self, p_init, 2u * ps);
                    const uint8_t* alias_srcs[4] = {p_got, p_a, p_got, p_b};
                    const uint8_t* disj_srcs[4] = {p_self, p_a, p_self, p_b};
                    const uint16_t c16s[4] = {0x1234u, 0xBEEFu, 0x1236u, 0x0042u};  // net self coeff = 2 (or 3 w/ acc)
                    serval::v2::stream::uep_test_fused_dot_1dst_gf16(
                        kt, p_got, alias_srcs, c16s, 4u, ps, qs, acc);
                    serval::v2::stream::uep_test_fused_dot_1dst_gf16(
                        scalar_kt, p_ref, disj_srcs, c16s, 4u, ps, qs, acc);
                    CHECK(std::memcmp(p_got, p_ref, 2u * ps) == 0);
                }

                // 3) Minimal single-source & mixed self-alias in GF8 (both general and all_ones_xor)
                for (uint8_t c8 : {uint8_t{0u}, uint8_t{1u}, uint8_t{2u}, uint8_t{0xB7u}}) {
                    for (bool acc : {false, true}) {
                        std::memcpy(p_got, p_init, ps);
                        std::memcpy(p_ref, p_init, ps);
                        std::memcpy(p_self, p_init, ps);
                        const uint8_t* alias_srcs[1] = {p_got};
                        const uint8_t* disj_srcs[1] = {p_self};
                        serval::v2::stream::uep_test_fused_dot_1dst_gf8(
                            kt, p_got, alias_srcs, &c8, 1u, qs, acc, false);
                        serval::v2::stream::uep_test_fused_dot_1dst_gf8(
                            scalar_kt, p_ref, disj_srcs, &c8, 1u, qs, acc, false);
                        CHECK(std::memcmp(p_got, p_ref, ps) == 0);
                    }
                }
                for (bool all_ones : {false, true}) {
                    for (bool acc : {false, true}) {
                        std::memcpy(p_got, p_init, ps);
                        std::memcpy(p_ref, p_init, ps);
                        std::memcpy(p_self, p_init, ps);
                        const uint8_t* alias_srcs[3] = {p_got, p_a, p_b};
                        const uint8_t* disj_srcs[3] = {p_self, p_a, p_b};
                        const uint8_t c8s[3] = {all_ones ? uint8_t{1u} : uint8_t{2u},
                                                all_ones ? uint8_t{1u} : uint8_t{0x53u},
                                                all_ones ? uint8_t{1u} : uint8_t{0xCAu}};
                        serval::v2::stream::uep_test_fused_dot_1dst_gf8(
                            kt, p_got, alias_srcs, c8s, 3u, qs, acc, all_ones);
                        serval::v2::stream::uep_test_fused_dot_1dst_gf8(
                            scalar_kt, p_ref, disj_srcs, c8s, 3u, qs, acc, all_ones);
                        CHECK(std::memcmp(p_got, p_ref, ps) == 0);
                    }
                }
            }
        }
    }
}
#endif

int main() {
    test_rank24_witnesses_nullspace_and_payloads();
    test_lag_horizon_admission_boundary();
    test_w128_five_hole_same_residue_fixture();
    test_public_v1_contiguous_batch_all_351_pairs();
    test_uep_and_t32_protocol_contract_fixtures();
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS)
    test_uep_fused_dot_self_alias_all_isas();
#endif

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    std::printf("ALL SERVAL R4 FIXED-WINDOW & V1 BATCH FIXTURE TESTS PASSED!\n");
    return 0;
}
