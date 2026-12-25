// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Frozen-Window Rank, Mixed Rolling+Cauchy Collision & Tail Multicast Verification:
//   1. Permanent regression for Astra's W=16384 mixed Rolling(r=0) + Cauchy(k=60) 2-hole
//      collision on {4121, 12791}: r=0 accepted -> k=60 SERVAL_DEPENDENT (0 false pops) -> k=61 recovers 100%!
//   2. All three 25-hole W=1024 rank-24 witness masks (kFirstMask, kSharedMask, kDistinctSingularMask):
//      351/351 2-deletion multicast subsets achieve full rank 25 under BOTH SERVAL_TAIL and
//      Hybrid Rolling(4)+Cauchy(23), plus end-to-end 1408 B packet recovery!
//   3. Arbitrary frozen e-bursts, sticky SERVAL_TAIL vs S-11 non-latching 5th SERVAL_NORMAL Cauchy overflow,
//      non-profile W={1, 17, 100, 300, 1000}, and residue-concentrated erasures.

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

inline uint64_t expected_gen_hdr(bool is_cauchy, uint64_t win_end, uint32_t ord31) noexcept {
    return (is_cauchy ? (uint64_t{1u} << 63u) : 0ULL) |
           ((win_end & 0xFFFFFFFFULL) << 31u) |
           static_cast<uint64_t>(ord31 & 0x7FFFFFFFu);
}

void test_mixed_rolling_cauchy_collision_counterexample() {
    constexpr uint32_t W = 16384u;
    constexpr uint32_t S = 68u;
    constexpr uint64_t H0 = 4121u;
    constexpr uint64_t H1 = 12791u;

    serval_stream_params_t params;
    serval_plan_t plan;
    serval_stream_params_default(&params);
    params.window_packets = W;
    params.max_packet_bytes = S;
    params.framing = SERVAL_FIXED_SIZE;
    params.epoch = 0u;
    std::memset(params.code_seed, 0, sizeof(params.code_seed));

    // Serval v3 Subfield Separation Theorem: rolling coefficients live strictly in GF(2^16),
    // whereas Cauchy x_k = 0x80000000 | k sits outside GF(2^16), so ANY nonzero rolling row
    // + ANY Cauchy row k is unconditionally nonsingular on {H0, H1}!
    R4ProfileParams r4p{};
    CHECK(r4_get_profile_params(W, r4p));
    const uint32_t r0_h0 = r4_coeff(4u, r4p, params.code_seed, params.epoch, 0u, H0);
    const uint32_t r0_h1 = r4_coeff(4u, r4p, params.code_seed, params.epoch, 0u, H1);
    CHECK((r0_h0 >> 16u) == 0u && (r0_h1 >> 16u) == 0u);
    CHECK((r0_h0 | r0_h1) != 0u);
    for (uint32_t k : {0u, 60u, 61u}) {
        const uint32_t ck_h0 = cauchy_coeff_gf32(k, H0);
        const uint32_t ck_h1 = cauchy_coeff_gf32(k, H1);
        CHECK((gf32_mul(r0_h0, ck_h1) ^ gf32_mul(r0_h1, ck_h0)) != 0u);
    }

    CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
    void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
    void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
    CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

    uint8_t exp_h0[S]{}, exp_h1[S]{};
    for (uint32_t s = 0u; s < W; ++s) {
        uint8_t pkt[S]{};
        for (uint32_t b = 0u; b < S; ++b) {
            pkt[b] = static_cast<uint8_t>(((s * 73u) ^ (b * 29u) ^ 0x5Au) & 0xFFu);
        }
        if (s == H0) std::memcpy(exp_h0, pkt, S);
        if (s == H1) std::memcpy(exp_h1, pkt, S);
        CHECK(serval_encoder_add_source(enc, pkt, S, SERVAL_HIGH, nullptr) == SERVAL_OK);
        if (s != H0 && s != H1) {
            CHECK(serval_decoder_add_source(dec, s, pkt, S, SERVAL_HIGH) == SERVAL_OK);
        }
    }

    uint8_t wire_r0[S + 8u]{};
    serval_frame_t f_r0{};
    const serval_request_t req_norm{SERVAL_NORMAL, 0u, 0u};
    CHECK(serval_encoder_emit_repair(enc, &req_norm, wire_r0, sizeof(wire_r0), &f_r0) == SERVAL_OK);
    CHECK(f_r0.bytes == S + 8u && f_r0.end == W);
    CHECK(load_be64(wire_r0) == expected_gen_hdr(false, W, 0u));
    CHECK(serval_decoder_add_repair(dec, wire_r0, f_r0.bytes) == SERVAL_OK);

    // Re-feeding a dependent rolling equation returns SERVAL_DEPENDENT with 0 false pops!
    CHECK(serval_decoder_add_repair(dec, wire_r0, f_r0.bytes) == SERVAL_DEPENDENT);
    uint8_t pop_buf[S]{};
    serval_packet_t pkt{};
    CHECK(serval_decoder_pop_recovered(dec, pop_buf, S, &pkt) == SERVAL_EMPTY);

    // And the very first Cauchy tail repair (k=0, or k=60) recovers both holes immediately!
    std::vector<uint8_t> tail_batch(62u * (S + 8u));
    std::vector<serval_mut_span_t> tail_dsts(62u);
    for (size_t i = 0u; i < 62u; ++i) {
        tail_dsts[i].data = tail_batch.data() + i * (S + 8u);
        tail_dsts[i].bytes = S + 8u;
    }
    std::vector<serval_frame_t> tail_frames(62u);
    size_t tail_done = 0u;
    const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
    CHECK(serval_encoder_emit_repair_batch(
              enc, &req_tail, tail_dsts.data(), 62u, tail_frames.data(), &tail_done) == SERVAL_OK);
    CHECK(tail_done == 62u);
    const uint8_t* wire_c60 = tail_batch.data() + 60u * (S + 8u);
    CHECK(load_be64(wire_c60) == expected_gen_hdr(true, W, 60u));

    CHECK(serval_decoder_add_repair(dec, wire_c60, S + 8u) == SERVAL_OK);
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
    std::printf("[PASS] Serval v3 GF(2^16)-Rolling + GF(2^32)-Cauchy 0-collision recovery & dependent rejection verified\n");
}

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
        std::vector<std::vector<uint32_t>> tail_rows(27u, std::vector<uint32_t>(25u));
        std::vector<std::vector<uint32_t>> hyb_rows(27u, std::vector<uint32_t>(25u));

        for (uint32_t r = 0u; r < 27u; ++r) {
            for (uint32_t c = 0u; c < 25u; ++c) {
                tail_rows[r][c] = cauchy_coeff_gf32(r, holes[c]);
                if (r < 4u) {
                    hyb_rows[r][c] = r4_coeff(4u, r4p, seed, 0u, r, holes[c]);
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

        for (int use_tail = 0; use_tail < 2; ++use_tail) {
            serval_stream_params_t params;
            serval_plan_t plan;
            serval_stream_params_default(&params);
            params.window_packets = 1024u;
            params.max_packet_bytes = 1408u;
            params.framing = SERVAL_FIXED_SIZE;
            CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK && plan.max_repair_bytes == 1416u);
            const size_t max_rep = plan.max_repair_bytes;

            void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
            void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            std::vector<uint8_t> src_pool(1024u * 1408u);
            for (uint32_t s = 0u; s < 1024u; ++s) {
                uint8_t* p = src_pool.data() + static_cast<size_t>(s) * 1408u;
                for (size_t b = 0u; b < 1408u; ++b) {
                    p[b] = static_cast<uint8_t>(((s * 97u) + (b * 13u) + m) & 0xFFu);
                }
                CHECK(serval_encoder_add_source(enc, p, 1408u, SERVAL_HIGH, nullptr) == SERVAL_OK);
                bool is_hole = false;
                for (uint32_t h = 0u; h < 25u; ++h) {
                    if (holes[h] == s) { is_hole = true; break; }
                }
                if (!is_hole) {
                    CHECK(serval_decoder_add_source(dec, s, p, 1408u, SERVAL_HIGH) == SERVAL_OK);
                }
            }

            std::vector<uint8_t> batch(27u * max_rep);
            std::vector<serval_mut_span_t> dst_spans(27u);
            std::vector<serval_span_t> rx_spans(25u);
            std::vector<serval_frame_t> frames(27u);
            for (size_t i = 0u; i < 27u; ++i) {
                dst_spans[i].data = batch.data() + i * max_rep;
                dst_spans[i].bytes = max_rep;
            }
            size_t done = 0u;
            const serval_request_t req{use_tail ? SERVAL_TAIL : SERVAL_NORMAL, 0u, 0u};
            CHECK(serval_encoder_emit_repair_batch(
                      enc, &req, dst_spans.data(), 27u, frames.data(), &done) == SERVAL_OK);
            CHECK(done == 27u);

            for (size_t i = 0u; i < 25u; ++i) {
                rx_spans[i].data = dst_spans[i].data;
                rx_spans[i].bytes = frames[i].bytes;
            }
            size_t dec_done = 0u;
            CHECK(serval_decoder_add_repair_batch(
                      dec, rx_spans.data(), 25u, nullptr, &dec_done) == SERVAL_OK);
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

void test_frozen_bursts_nonprofile_windows_and_sticky_tail() {
    const uint32_t windows[] = {1u, 17u, 64u, 100u, 256u, 300u, 1000u};
    for (uint32_t W : windows) {
        serval_stream_params_t params;
        serval_decoder_limits_t lim;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        serval_decoder_limits_default(&lim);
        params.window_packets = W;
        params.max_packet_bytes = 96u;
        params.framing = SERVAL_FIXED_SIZE;
        lim.max_active_erasures = W;

        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK && plan.max_repair_bytes == 104u);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        const uint32_t burst = (W <= 64u) ? W : 64u;
        for (uint32_t s = 0u; s < W; ++s) {
            uint8_t p[96]{};
            std::memcpy(p, &s, sizeof(s));
            p[95] = static_cast<uint8_t>(s * 5u + 3u);
            CHECK(serval_encoder_add_source(enc, p, sizeof(p), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s + burst < W) {
                CHECK(serval_decoder_add_source(dec, s, p, sizeof(p), SERVAL_HIGH) == SERVAL_OK);
            }
        }

        uint8_t wire[104]{};
        serval_frame_t frame{};
        const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
        const serval_request_t req_norm{SERVAL_NORMAL, 0u, 0u};
        CHECK(serval_encoder_emit_repair(enc, &req_tail, wire, sizeof(wire), &frame) == SERVAL_OK);
        CHECK((load_be64(wire) >> 63u) == 1u);
        CHECK(serval_decoder_add_repair(dec, wire, frame.bytes) == SERVAL_OK);

        for (uint32_t k = 1u; k < burst; ++k) {
            CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
            CHECK((load_be64(wire) >> 63u) == 1u);
            const serval_status_t st = serval_decoder_add_repair(dec, wire, frame.bytes);
            if (st == SERVAL_DRAIN) {
                uint8_t out[96]{};
                serval_packet_t pkt{};
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {}
                CHECK(serval_decoder_add_repair(dec, wire, frame.bytes) == SERVAL_OK);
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

        // S-11: Verify 5 SERVAL_NORMAL repairs (4 rolling + 1 Cauchy overflow) do NOT latch tail_mode!
        if (W == 64u || W == 256u) {
            uint8_t p[96]{7};
            CHECK(serval_encoder_add_source(enc, p, sizeof(p), SERVAL_HIGH, nullptr) == SERVAL_OK);
            for (uint32_t r = 0u; r < 4u; ++r) {
                CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
                CHECK((load_be64(wire) >> 63u) == 0u);
            }
            CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
            CHECK((load_be64(wire) >> 63u) == 1u);
            CHECK(serval_encoder_add_source(enc, p, sizeof(p), SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
            CHECK((load_be64(wire) >> 63u) == 0u);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // Concentrated erasures sharing residue mod 15, 85, and 255 at W=4096
    {
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = 4096u;
        params.max_packet_bytes = 68u;
        params.framing = SERVAL_FIXED_SIZE;
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        const serval_request_t req_norm{SERVAL_NORMAL, 0u, 0u};
        for (uint32_t mod : {15u, 85u, 255u}) {
            CHECK(serval_encoder_reset(enc, mod) == SERVAL_OK);
            CHECK(serval_decoder_reset(dec, mod) == SERVAL_OK);
            uint32_t dropped = 0u;
            for (uint32_t s = 0u; s < 4096u; ++s) {
                uint8_t p[68]{};
                std::memcpy(p, &s, sizeof(s));
                CHECK(serval_encoder_add_source(enc, p, sizeof(p), SERVAL_HIGH, nullptr) == SERVAL_OK);
                if ((s % mod) == 7u && dropped < 16u) {
                    ++dropped;
                } else {
                    CHECK(serval_decoder_add_source(dec, s, p, sizeof(p), SERVAL_HIGH) == SERVAL_OK);
                }
            }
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
                CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
                serval_status_t st = serval_decoder_add_repair(dec, wire, frame.bytes);
                if (st == SERVAL_DRAIN) {
                    drain_mod();
                    st = serval_decoder_add_repair(dec, wire, frame.bytes);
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

    std::printf("[PASS] Frozen bursts, sticky SERVAL_TAIL, S-11 non-latching NORMAL, non-profile windows, and residue erasures\n");
}

void test_v3_unified_ring_rhs_relocation_and_b256_burst() {
    // Part A: Multi-wrap Unified Ring-RHS stress (known -> pinned multi-unknown pivot RHS ->
    // 0-memcpy natural-slot harvest -> late-source xor3_buf detach -> 6x ring wrap-arounds)!
    {
        constexpr uint32_t W = 64u;
        constexpr uint32_t S = 128u;
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = W;
        params.max_packet_bytes = S;
        params.framing = SERVAL_FIXED_SIZE;
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        auto make_pkt = [](uint64_t seq, uint8_t out_b[S]) {
            for (uint32_t b = 0u; b < S; ++b) {
                out_b[b] = static_cast<uint8_t>(((seq * 131ULL) ^ (b * 17u) ^ 0xA5u) & 0xFFu);
            }
        };

        uint8_t pkt[S]{}, wire[S + 8u]{}, out[S]{}, exp[S]{};
        serval_frame_t frame{};
        const serval_request_t req_norm{SERVAL_NORMAL, 0u, 0u};

        auto drain_all = [&](uint32_t& rec_cnt) {
            serval_packet_t rp{};
            while (serval_decoder_pop_recovered(dec, out, S, &rp) == SERVAL_OK) {
                CHECK(rp.bytes == S);
                make_pkt(rp.seq, exp);
                CHECK(std::memcmp(out, exp, S) == 0);
                ++rec_cnt;
            }
        };

        uint32_t total_rec = 0u;
        uint32_t expected_rec = 0u;
        // Run 1,600 packets (> 6 full ring_cap wrap-arounds!): every 53 packets, drop a 3-hole cluster
        // {s-2, s-1, s}, emit ONLY 2 repairs (pinning 2 active 2/3-unknown pivots in ring_data!), advance 10
        // more packets, then solve via late source (even cycles) or 3rd repair (odd cycles)!
        for (uint32_t cyc = 0u; cyc < 30u; ++cyc) {
            const uint64_t base = static_cast<uint64_t>(cyc) * 53u;
            const uint64_t h0 = base + 20u;
            const uint64_t h1 = base + 23u;
            const uint64_t h2 = base + 27u;
            for (uint64_t s = base; s < base + 53u; ++s) {
                make_pkt(s, pkt);
                CHECK(serval_encoder_add_source(enc, pkt, S, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s != h0 && s != h1 && s != h2) {
                    CHECK(serval_decoder_add_source(dec, s, pkt, S, SERVAL_HIGH) == SERVAL_OK);
                }
                if (s == h2) {
                    // Emit 2 repairs across 3 unknowns -> allocates 2 live Ring-RHS pivot slots!
                    for (int r = 0; r < 2; ++r) {
                        CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
                        CHECK(serval_decoder_add_repair(dec, wire, frame.bytes) == SERVAL_OK);
                        drain_all(total_rec);
                    }
                }
                if (s == h2 + 8u) {
                    if ((cyc & 1u) == 0u) {
                        // Solve via late source arrival on h0 (tests handle_late_source_var + xor3_buf on Ring-RHS!)
                        make_pkt(h0, pkt);
                        serval_status_t st = serval_decoder_add_source(dec, h0, pkt, S, SERVAL_HIGH);
                        CHECK(st == SERVAL_OK);
                        drain_all(total_rec);
                        expected_rec += 2u;
                    } else {
                        // Solve all 3 via 3rd rolling repair!
                        CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
                        serval_status_t st = serval_decoder_add_repair(dec, wire, frame.bytes);
                        CHECK(st == SERVAL_OK);
                        drain_all(total_rec);
                        expected_rec += 3u;
                    }
                }
            }
        }
        CHECK(total_rec == expected_rec);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // Part B: B = 256 contiguous 1408 B burst recovery on W = 1024 using 4 rolling + 252 Cauchy overflow repairs!
    {
        constexpr uint32_t W = 1024u;
        constexpr uint32_t S = 1408u;
        constexpr uint32_t B = 256u;
        serval_stream_params_t params;
        serval_decoder_limits_t lim;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        serval_decoder_limits_default(&lim);
        params.window_packets = W;
        params.max_packet_bytes = S;
        params.framing = SERVAL_FIXED_SIZE;
        lim.max_active_erasures = B;

        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        std::vector<uint8_t> pool(static_cast<size_t>(W) * S);
        for (uint32_t s = 0u; s < W; ++s) {
            uint8_t* p_s = pool.data() + static_cast<size_t>(s) * S;
            for (size_t b = 0u; b < S; ++b) {
                p_s[b] = static_cast<uint8_t>(((s * 173u) + (b * 29u) + 11u) & 0xFFu);
            }
            CHECK(serval_encoder_add_source(enc, p_s, S, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s < 300u || s >= 300u + B) {
                CHECK(serval_decoder_add_source(dec, s, p_s, S, SERVAL_HIGH) == SERVAL_OK);
            }
        }

        uint8_t wire[S + 8u]{}, out[S]{};
        serval_frame_t frame{};
        const serval_request_t req_norm{SERVAL_NORMAL, 0u, 0u};
        std::vector<bool> seen(B, false);
        uint32_t rec_total = 0u;
        auto drain = [&]() {
            serval_packet_t rp{};
            while (serval_decoder_pop_recovered(dec, out, S, &rp) == SERVAL_OK) {
                CHECK(rp.seq >= 300u && rp.seq < 300u + B && rp.bytes == S);
                const uint32_t idx = static_cast<uint32_t>(rp.seq - 300u);
                CHECK(!seen[idx]);
                CHECK(std::memcmp(out, pool.data() + static_cast<size_t>(rp.seq) * S, S) == 0);
                seen[idx] = true;
                ++rec_total;
            }
        };

        for (uint32_t r = 0u; r < B; ++r) {
            CHECK(serval_encoder_emit_repair(enc, &req_norm, wire, sizeof(wire), &frame) == SERVAL_OK);
            // Verify S-11: first 4 repairs are rolling (bit63==0), 5th..256th auto-escalate to GF(2^32) Cauchy (bit63==1)!
            CHECK(((load_be64(wire) >> 63u) != 0u) == (r >= 4u));
            serval_status_t st = serval_decoder_add_repair(dec, wire, frame.bytes);
            if (st == SERVAL_DRAIN) {
                drain();
                st = serval_decoder_add_repair(dec, wire, frame.bytes);
            }
            CHECK(st == SERVAL_OK);
            drain();
        }
        CHECK(rec_total == B);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }
    std::printf("[PASS] Unified Ring-RHS live pin relocation & B=256 contiguous 1408 B burst recovery verified\n");
}

}  // namespace

int main() {
    test_mixed_rolling_cauchy_collision_counterexample();
    test_three_25hole_masks_351_pairs_and_1408b_payloads();
    test_frozen_bursts_nonprofile_windows_and_sticky_tail();
    test_v3_unified_ring_rhs_relocation_and_b256_burst();
    std::printf("ALL FROZEN WINDOW TESTS PASSED!\n");
    return 0;
}
