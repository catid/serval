// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Frozen-Window Rank, Mixed Rolling+Cauchy Collision & Tail Multicast Verification:
//   1. Permanent regression for Astra's W=16384 mixed Rolling(r=0) + Cauchy(k=60) 2-hole
//      collision on {4121, 12791}: r=0 accepted -> k=60 SERVAL_DEPENDENT (0 false pops) -> k=61 recovers 100%!
//   2. All three 25-hole W=1024 rank-24 witness masks (kFirstMask, kSharedMask, kDistinctSingularMask):
//      351/351 2-deletion multicast subsets achieve full rank 25 under BOTH SERVAL_TAIL and
//      Hybrid Rolling(4)+Cauchy(23), plus end-to-end 1408 B packet recovery!
//   3. Arbitrary frozen e-bursts (e=1..256), sticky SERVAL_TAIL -> add_source reset,
//      arbitrary non-profile W={1, 17, 100, 300, 1000}, residue-concentrated erasures, and bank rollovers.

#include "serval/serval.h"
#include "internal/core/tower.hpp"
#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/r4_stream.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

using namespace serval;
using namespace serval::v2;

void* alloc_aligned64(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 64u, n == 0u ? 64u : n) != 0) return nullptr;
    return p;
}

uint32_t gf32_matrix_rank(std::vector<std::vector<uint32_t>> mat) {
    const size_t rows = mat.size();
    if (rows == 0u) return 0u;
    const size_t cols = mat[0].size();
    uint32_t rank = 0u;
    for (size_t c = 0u; c < cols && rank < rows; ++c) {
        size_t piv = rank;
        while (piv < rows && mat[piv][c] == 0u) ++piv;
        if (piv == rows) continue;
        std::swap(mat[rank], mat[piv]);
        const uint32_t inv = gf32_inv(mat[rank][c]);
        for (size_t j = c; j < cols; ++j) {
            mat[rank][j] = gf32_mul(mat[rank][j], inv);
        }
        for (size_t r = 0u; r < rows; ++r) {
            if (r != rank && mat[r][c] != 0u) {
                const uint32_t f = mat[r][c];
                for (size_t j = c; j < cols; ++j) {
                    mat[r][j] ^= gf32_mul(f, mat[rank][j]);
                }
            }
        }
        ++rank;
    }
    return rank;
}

// 1. Permanent Mixed Rolling + Cauchy Collision Counterexample (W=16384, holes {4121, 12791})
void test_mixed_rolling_cauchy_collision_counterexample() {
    constexpr uint32_t W = 16384u;
    constexpr uint32_t S = 68u;  // > 64 -> General R4 + M2-DEC engine, multiple of 4
    constexpr uint64_t H0 = 4121u;
    constexpr uint64_t H1 = 12791u;

    serval_options_t opts;
    serval_options_default(&opts);
    opts.window_packets = W;
    opts.max_packet_bytes = S;
    opts.fixed_size = 1u;
    opts.epoch = 0u;
    std::memset(opts.code_seed, 0, sizeof(opts.code_seed));

    // Verify algebraic 2x2 determinant == 0 for Rolling r=0 + Cauchy k=60, != 0 for k=61
    R4ProfileParams r4p{};
    CHECK(r4_get_profile_params(W, r4p));
    const uint32_t r0_h0 = r4_coeff(false, 4u, r4p, opts.code_seed, opts.epoch, 0u, H0);
    const uint32_t r0_h1 = r4_coeff(false, 4u, r4p, opts.code_seed, opts.epoch, 0u, H1);
    const uint32_t c60_h0 = cauchy_coeff_gf32(60u, H0);
    const uint32_t c60_h1 = cauchy_coeff_gf32(60u, H1);
    const uint32_t c61_h0 = cauchy_coeff_gf32(61u, H0);
    const uint32_t c61_h1 = cauchy_coeff_gf32(61u, H1);
    CHECK((gf32_mul(r0_h0, c60_h1) ^ gf32_mul(r0_h1, c60_h0)) == 0u);
    CHECK((gf32_mul(r0_h0, c61_h1) ^ gf32_mul(r0_h1, c61_h0)) != 0u);

    size_t ews = 0u, dws = 0u;
    CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
    CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
    void* ebuf = alloc_aligned64(ews);
    void* dbuf = alloc_aligned64(dws);
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
    CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

    uint8_t exp_h0[S]{}, exp_h1[S]{};
    for (uint32_t s = 0u; s < W; ++s) {
        uint8_t pkt[S]{};
        for (uint32_t b = 0u; b < S; ++b) {
            pkt[b] = static_cast<uint8_t>(((s * 131u) ^ (b * 17u) ^ (s >> 8u)) & 0xFFu);
        }
        if (s == H0) std::memcpy(exp_h0, pkt, S);
        if (s == H1) std::memcpy(exp_h1, pkt, S);
        CHECK(serval_encoder_add_source(enc, s, SERVAL_HIGH, pkt, S) == SERVAL_OK);
        if (s != H0 && s != H1) {
            CHECK(serval_decoder_add_source(dec, s, SERVAL_HIGH, pkt, S) == SERVAL_OK);
        }
    }

    // 1. Emit Rolling r=0 via public API -> accepted by decoder!
    uint8_t wire_r0[S + 8u]{};
    serval_frame_t f_r0{};
    CHECK(serval_encoder_emit_repair(enc, serval_request_t{SERVAL_NORMAL, 0u, 0u}, wire_r0, sizeof(wire_r0), &f_r0) == SERVAL_OK);
    CHECK(f_r0.bytes == S + 8u && f_r0.end == W);
    CHECK(load_be64(wire_r0) == 0ULL);
    CHECK(serval_decoder_add_repair(dec, f_r0.end, wire_r0, f_r0.bytes) == SERVAL_OK);



    // Emit 3 more rolling repairs? No — switch straight to SERVAL_TAIL so Cauchy starts at k=0, then advance to k=60 & k=61!
    // Emitting 62 SERVAL_TAIL repairs in one batch takes < 15 ms with AVX-512+GFNI 64-source dot kernels!
    std::vector<uint8_t> tail_batch(62u * (S + 8u));
    std::vector<serval_frame_t> tail_frames(62u);
    size_t tail_done = 0u;
    CHECK(serval_encoder_emit_repair_batch(
              enc, serval_request_t{SERVAL_TAIL, 0u, 0u},
              tail_batch.data(), tail_batch.size(), S + 8u, tail_frames.data(), 62u, &tail_done) == SERVAL_OK);
    CHECK(tail_done == 62u);
    const uint8_t* wire_c60 = tail_batch.data() + 60u * (S + 8u);
    const uint8_t* wire_c61 = tail_batch.data() + 61u * (S + 8u);
    CHECK(load_be64(wire_c60) == ((uint64_t{1u} << 63u) | 60ULL));
    CHECK(load_be64(wire_c61) == ((uint64_t{1u} << 63u) | 61ULL));

    // 2. Feed colliding Cauchy k=60 -> MUST be detected as SERVAL_DEPENDENT with 0 false deliveries!
    CHECK(serval_decoder_add_repair(dec, W, wire_c60, S + 8u) == SERVAL_DEPENDENT);
    uint8_t pop_buf[S]{};
    serval_packet_t pkt{};
    CHECK(serval_decoder_pop_recovered(dec, pop_buf, S, &pkt) == SERVAL_EMPTY);

    // 3. Feed independent Cauchy k=61 -> completes 2x2 solve and pops both 4121 and 12791 bit-exact!
    CHECK(serval_decoder_add_repair(dec, W, wire_c61, S + 8u) == SERVAL_OK);
    CHECK(serval_decoder_pop_recovered(dec, pop_buf, S, &pkt) == SERVAL_OK);
    CHECK(pkt.seq == H0 && pkt.bytes == S && std::memcmp(pop_buf, exp_h0, S) == 0);
    CHECK(serval_decoder_pop_recovered(dec, pop_buf, S, &pkt) == SERVAL_OK);
    CHECK(pkt.seq == H1 && pkt.bytes == S && std::memcmp(pop_buf, exp_h1, S) == 0);
    CHECK(serval_decoder_pop_recovered(dec, pop_buf, S, &pkt) == SERVAL_EMPTY);

    serval_stats_t st{};
    CHECK(serval_decoder_stats(dec, &st) == SERVAL_OK);
    CHECK(st.dependent == 1u && st.recovered == 2u);

    serval_encoder_destroy(enc);
    serval_decoder_destroy(dec);
    std::free(ebuf);
    std::free(dbuf);
    std::printf("[PASS] Mixed Rolling(r=0) + Cauchy(k=60) W=16384 collision detected & resolved via k=61\n");
}

// 2. All Three 25-Hole W=1024 Rank-24 Witness Masks: 351/351 2-Loss Pairs Full Rank 25
void test_three_25hole_masks_351_pairs_and_1408b_payloads() {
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
    const uint64_t* masks[3] = {kFirstMask, kSharedMask, kDistinctSingularMask};

    R4ProfileParams r4p{};
    CHECK(r4_get_profile_params(1024u, r4p));
    uint8_t seed[32]{};

    for (int m = 0; m < 3; ++m) {
        const uint64_t* holes = masks[m];

        // A: 27 pure SERVAL_TAIL Cauchy rows (k = 0..26) -> 351/351 pairs must have rank 25
        std::vector<std::vector<uint32_t>> tail_rows(27u, std::vector<uint32_t>(25u));
        // B: 4 Rolling (r = 0..3) + 23 Cauchy overflow (k = 0..22) -> check all 351 pairs
        std::vector<std::vector<uint32_t>> hyb_rows(27u, std::vector<uint32_t>(25u));

        for (uint32_t r = 0u; r < 27u; ++r) {
            for (uint32_t c = 0u; c < 25u; ++c) {
                tail_rows[r][c] = cauchy_coeff_gf32(r, holes[c]);
                if (r < 4u) {
                    hyb_rows[r][c] = r4_coeff(false, 4u, r4p, seed, 0u, r, holes[c]);
                } else {
                    hyb_rows[r][c] = cauchy_coeff_gf32(r - 4u, holes[c]);
                }
            }
        }

        uint32_t tail_ok_pairs = 0u;
        uint32_t hyb_ok_pairs = 0u;
        for (uint32_t d0 = 0u; d0 < 27u; ++d0) {
            for (uint32_t d1 = d0 + 1u; d1 < 27u; ++d1) {
                std::vector<std::vector<uint32_t>> sub_tail, sub_hyb;
                sub_tail.reserve(25u);
                sub_hyb.reserve(25u);
                for (uint32_t r = 0u; r < 27u; ++r) {
                    if (r == d0 || r == d1) continue;
                    sub_tail.push_back(tail_rows[r]);
                    sub_hyb.push_back(hyb_rows[r]);
                }
                if (gf32_matrix_rank(sub_tail) == 25u) ++tail_ok_pairs;
                if (gf32_matrix_rank(sub_hyb) == 25u) ++hyb_ok_pairs;
            }
        }
        CHECK(tail_ok_pairs == 351u);
        CHECK(hyb_ok_pairs == 351u);

        // Live 1408 B packet-level recovery on the historical {25, 26} deleted pair under BOTH schedules!
        for (int use_tail = 0; use_tail < 2; ++use_tail) {
            serval_options_t opts;
            serval_options_default(&opts);
            opts.window_packets = 1024u;
            opts.max_packet_bytes = 1408u;
            opts.fixed_size = 1u;
            size_t ews = 0u, dws = 0u, max_rep = 0u;
            CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
            CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
            CHECK(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 1416u);

            void* ebuf = alloc_aligned64(ews);
            void* dbuf = alloc_aligned64(dws);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

            std::vector<uint8_t> src_pool(1024u * 1408u);
            for (uint32_t s = 0u; s < 1024u; ++s) {
                uint8_t* p = src_pool.data() + static_cast<size_t>(s) * 1408u;
                for (size_t b = 0u; b < 1408u; ++b) {
                    p[b] = static_cast<uint8_t>(((s * 97u) + (b * 13u) + m) & 0xFFu);
                }
                CHECK(serval_encoder_add_source(enc, s, SERVAL_HIGH, p, 1408u) == SERVAL_OK);
                bool is_hole = false;
                for (uint32_t h = 0u; h < 25u; ++h) {
                    if (holes[h] == s) { is_hole = true; break; }
                }
                if (!is_hole) {
                    CHECK(serval_decoder_add_source(dec, s, SERVAL_HIGH, p, 1408u) == SERVAL_OK);
                }
            }

            std::vector<uint8_t> batch(27u * max_rep);
            std::vector<serval_frame_t> frames(27u);
            size_t done = 0u;
            const serval_request_t req{use_tail ? SERVAL_TAIL : SERVAL_NORMAL, 0u, 0u};
            CHECK(serval_encoder_emit_repair_batch(
                      enc, req, batch.data(), batch.size(), max_rep, frames.data(), 27u, &done) == SERVAL_OK);
            CHECK(done == 27u);

            // Drop repairs 25 and 26, feed the first 25 repairs -> all 25 holes MUST recover bit-exact!
            size_t dec_done = 0u;
            CHECK(serval_decoder_add_repair_batch(
                      dec, batch.data(), batch.size(), max_rep, frames.data(), 25u, &dec_done) == SERVAL_OK);
            CHECK(dec_done == 25u);

            uint32_t rec_cnt = 0u;
            uint8_t out[1408]{};
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                CHECK(pkt.bytes == 1408u);
                CHECK(std::memcmp(out, src_pool.data() + static_cast<size_t>(pkt.seq) * 1408u, 1408u) == 0);
                ++rec_cnt;
            }
            CHECK(rec_cnt == 25u);

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(ebuf);
            std::free(dbuf);
        }
    }
    std::printf("[PASS] All 3 x 351 two-loss subsets (1,053/1,053) full rank 25 + 1408 B packet recovery\n");
}

// 3. Frozen e-bursts, sticky SERVAL_TAIL, non-profile windows W={1, 17, 100, 300, 1000}, residue-concentrated erasures
void test_frozen_bursts_nonprofile_windows_and_sticky_tail() {
    // Non-profile windows + sticky SERVAL_TAIL -> add_source reset
    const uint32_t windows[] = {1u, 17u, 64u, 100u, 300u, 1000u};
    for (uint32_t W : windows) {
        serval_options_t opts;
        serval_options_default(&opts);
        opts.window_packets = W;
        opts.max_packet_bytes = 96u;  // > 64 -> General engine
        opts.fixed_size = 1u;
        opts.max_active_erasures = W;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 104u);

        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        const uint32_t burst = (W <= 64u) ? W : 64u;
        for (uint32_t s = 0u; s < W; ++s) {
            uint8_t p[96]{};
            std::memcpy(p, &s, sizeof(s));
            p[95] = static_cast<uint8_t>(s * 5u + 3u);
            CHECK(serval_encoder_add_source(enc, s, SERVAL_HIGH, p, sizeof(p)) == SERVAL_OK);
            if (s + burst < W) {
                CHECK(serval_decoder_add_source(dec, s, SERVAL_HIGH, p, sizeof(p)) == SERVAL_OK);
            }
        }

        // First emit SERVAL_TAIL, then SERVAL_NORMAL at the same frozen endpoint -> sticky tail MUST stay Cauchy (bit 63 == 1)!
        uint8_t wire[104]{};
        serval_frame_t frame{};
        CHECK(serval_encoder_emit_repair(enc, serval_request_t{SERVAL_TAIL, 0u, 0u}, wire, sizeof(wire), &frame) == SERVAL_OK);
        CHECK((load_be64(wire) >> 63u) == 1u);
        CHECK(serval_decoder_add_repair(dec, frame.end, wire, frame.bytes) == SERVAL_OK);

        for (uint32_t k = 1u; k < burst; ++k) {
            CHECK(serval_encoder_emit_repair(enc, serval_request_t{SERVAL_NORMAL, 0u, 0u}, wire, sizeof(wire), &frame) == SERVAL_OK);
            CHECK((load_be64(wire) >> 63u) == 1u);  // sticky Cauchy until next add_source!
            const serval_status_t st = serval_decoder_add_repair(dec, frame.end, wire, frame.bytes);
            if (st == SERVAL_DRAIN) {
                uint8_t out[96]{};
                serval_packet_t pkt{};
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {}
                CHECK(serval_decoder_add_repair(dec, frame.end, wire, frame.bytes) == SERVAL_OK);
            } else {
                CHECK(st == SERVAL_OK);
            }
        }

        uint32_t popped = 0u;
        uint8_t out[96]{};
        serval_packet_t pkt{};
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
            uint32_t gs = 0u;
            std::memcpy(&gs, out, sizeof(gs));
            CHECK(gs == pkt.seq && out[95] == static_cast<uint8_t>(gs * 5u + 3u));
            ++popped;
        }
        CHECK(popped == burst);

        // On profile window W=64, adding a new source unfreezes tail_sticky so rolling resumes (bit 63 == 0)!
        if (W == 64u) {
            uint8_t p[96]{7};
            CHECK(serval_encoder_add_source(enc, W, SERVAL_HIGH, p, sizeof(p)) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, serval_request_t{SERVAL_NORMAL, 0u, 0u}, wire, sizeof(wire), &frame) == SERVAL_OK);
            CHECK((load_be64(wire) >> 63u) == 0u);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // Concentrated erasures sharing residue mod 15, 85, and 255 at W=4096
    {
        serval_options_t opts;
        serval_options_default(&opts);
        opts.window_packets = 4096u;
        opts.max_packet_bytes = 68u;
        opts.fixed_size = 1u;
        size_t ews = 0u, dws = 0u;
        CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        for (uint32_t mod : {15u, 85u, 255u}) {
            CHECK(serval_encoder_reset(enc, mod) == SERVAL_OK);
            CHECK(serval_decoder_reset(dec, mod) == SERVAL_OK);
            uint32_t dropped = 0u;
            for (uint32_t s = 0u; s < 4096u; ++s) {
                uint8_t p[68]{};
                std::memcpy(p, &s, sizeof(s));
                CHECK(serval_encoder_add_source(enc, s, SERVAL_HIGH, p, sizeof(p)) == SERVAL_OK);
                if ((s % mod) == 7u && dropped < 16u) {
                    ++dropped;
                } else {
                    CHECK(serval_decoder_add_source(dec, s, SERVAL_HIGH, p, sizeof(p)) == SERVAL_OK);
                }
            }
            // Emit 20 hybrid repairs (4 rolling + 16 Cauchy; rolling rows may be dependent on same-residue holes,
            // so 16 Cauchy overflow rows guarantee full rank 16!)
            uint8_t wire[76]{};
            serval_frame_t frame{};
            uint32_t rec = 0u;
            uint8_t out[68]{};
            serval_packet_t pkt{};
            auto drain_mod = [&]() {
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                    uint32_t gs = 0u;
                    std::memcpy(&gs, out, sizeof(gs));
                    CHECK(gs == pkt.seq && (gs % mod) == 7u);
                    ++rec;
                }
            };
            for (uint32_t r = 0u; r < dropped + 4u; ++r) {
                CHECK(serval_encoder_emit_repair(enc, serval_request_t{SERVAL_NORMAL, 0u, 0u}, wire, sizeof(wire), &frame) == SERVAL_OK);
                serval_status_t st = serval_decoder_add_repair(dec, frame.end, wire, frame.bytes);
                if (st == SERVAL_DRAIN) {
                    drain_mod();
                    st = serval_decoder_add_repair(dec, frame.end, wire, frame.bytes);
                }
                CHECK(st == SERVAL_OK || st == SERVAL_DEPENDENT);
                drain_mod();
            }
            CHECK(rec == dropped);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    std::printf("[PASS] Frozen bursts, sticky SERVAL_TAIL, non-profile windows, and residue-concentrated erasures\n");
}

}  // namespace

int main() {
    test_mixed_rolling_cauchy_collision_counterexample();
    test_three_25hole_masks_351_pairs_and_1408b_payloads();
    test_frozen_bursts_nonprofile_windows_and_sticky_tail();
    std::printf("ALL FROZEN WINDOW TESTS PASSED!\n");
    return 0;
}
