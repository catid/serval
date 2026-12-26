// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Adversarial Boundary, Pointer-Overlap, Alignment & Malformed-Wire Tests for SERVAL_1.0.

#include "serval/serval.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
# include <pthread.h>
#endif

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

void* alloc_aligned64(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 64u, n == 0u ? 64u : n) != 0) return nullptr;
    return p;
}

void test_null_alignment_invalid_options_and_s11_out_zeroing() {
    serval_plan_t plan{};
    CHECK(serval_plan(nullptr, nullptr, &plan) == SERVAL_INVALID);

    serval_stream_params_t params;
    serval_stream_params_default(&params);
    CHECK(serval_plan(&params, nullptr, nullptr) == SERVAL_INVALID);

    // Invalid parameter & limit fields
    {
        serval_stream_params_t bad = params;
        bad.window_packets = 16385u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_INVALID);

        bad = params;
        bad.max_packet_bytes = 65537u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_SIZE);

        bad = params;
        bad.mode = SERVAL_MODE_TINY;
        bad.max_packet_bytes = 65u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_SIZE);

        bad = params;
        bad.mode = SERVAL_MODE_PRIORITY;
        bad.window_packets = 257u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_INVALID);

        bad = params;
        bad.mode = SERVAL_MODE_PRIORITY_8;
        bad.window_packets = 225u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_INVALID);

        bad = params;
        bad.mode = SERVAL_MODE_PRIORITY;
        bad.window_packets = 128u;
        bad.max_packet_bytes = 16384u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_SIZE);

        bad = params;
        bad.framing = 2u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_INVALID);

        bad = params;
        bad.mode = 99u;
        CHECK(serval_plan(&bad, nullptr, &plan) == SERVAL_INVALID);

        serval_decoder_limits_t bad_lim{};
        serval_decoder_limits_default(&bad_lim);
        bad_lim.isa = 999u;
        CHECK(serval_plan(&params, &bad_lim, &plan) == SERVAL_UNSUPPORTED ||
              serval_plan(&params, &bad_lim, &plan) == SERVAL_INVALID);
    }

    CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
    const size_t ews = plan.encoder_workspace_bytes;
    const size_t dws = plan.decoder_workspace_bytes;
    uint8_t* raw_e = static_cast<uint8_t*>(alloc_aligned64(ews + 64u));
    uint8_t* raw_d = static_cast<uint8_t*>(alloc_aligned64(dws + 64u));

    // S-11: *out_enc and *out_dec are zeroed to nullptr on error when valid & non-overlapping (and left untouched when overlapping workspace)!
    serval_encoder_t* sentinel_e = reinterpret_cast<serval_encoder_t*>(uintptr_t{1});
    serval_decoder_t* sentinel_d = reinterpret_cast<serval_decoder_t*>(uintptr_t{1});

    serval_encoder_t* enc = sentinel_e;
    CHECK(serval_encoder_create(&params, SERVAL_AUTO, raw_e + 1u, ews, &enc) == SERVAL_ALIGNMENT && enc == nullptr);
    serval_decoder_t* dec = sentinel_d;
    CHECK(serval_decoder_create(&params, nullptr, raw_d + 32u, dws, &dec) == SERVAL_ALIGNMENT && dec == nullptr);

    enc = sentinel_e;
    CHECK(serval_encoder_create(&params, SERVAL_AUTO, raw_e, ews - 1u, &enc) == SERVAL_SIZE && enc == nullptr);
    dec = sentinel_d;
    CHECK(serval_decoder_create(&params, nullptr, raw_d, dws - 1u, &dec) == SERVAL_SIZE && dec == nullptr);

    enc = sentinel_e;
    CHECK(serval_encoder_create(&params, SERVAL_AUTO, nullptr, ews, &enc) == SERVAL_INVALID && enc == nullptr);
    enc = sentinel_e;
    CHECK(serval_encoder_create(nullptr, SERVAL_AUTO, raw_e, ews, &enc) == SERVAL_INVALID && enc == nullptr);
    serval_encoder_t** overlap_out_e = reinterpret_cast<serval_encoder_t**>(raw_e);
    *overlap_out_e = sentinel_e;
    CHECK(serval_encoder_create(&params, SERVAL_AUTO, raw_e, ews, overlap_out_e) == SERVAL_INVALID && *overlap_out_e == sentinel_e);

    serval_decoder_t** overlap_out_d = reinterpret_cast<serval_decoder_t**>(raw_d);
    *overlap_out_d = sentinel_d;
    CHECK(serval_decoder_create(&params, nullptr, raw_d, dws, overlap_out_d) == SERVAL_INVALID && *overlap_out_d == sentinel_d);

    CHECK(serval_encoder_create(&params, SERVAL_AUTO, raw_e, ews, nullptr) == SERVAL_INVALID);
    CHECK(serval_decoder_create(&params, nullptr, raw_d, dws, nullptr) == SERVAL_INVALID);

    serval_encoder_destroy(nullptr);
    serval_decoder_destroy(nullptr);

    std::free(raw_e);
    std::free(raw_d);
    std::printf("[PASS] NULL, alignment, workspace size, invalid options, and S-11 *out zeroing checks\n");
}

void test_overlap_sequence_and_malformed_wire() {
    // 1. General variable-length forged length/padding & workspace overlap
    {
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = 32u;
        params.max_packet_bytes = 100u;
        params.framing = SERVAL_VARLEN;

        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK && plan.max_repair_bytes == 112u);
        const size_t ews = plan.encoder_workspace_bytes;
        const size_t dws = plan.decoder_workspace_bytes;
        const size_t max_rep = plan.max_repair_bytes;

        uint8_t* ebuf = static_cast<uint8_t*>(alloc_aligned64(ews));
        uint8_t* dbuf = static_cast<uint8_t*>(alloc_aligned64(dws));
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, dws, &dec) == SERVAL_OK);

        CHECK(serval_encoder_add_source(enc, ebuf + 16u, 32u, SERVAL_HIGH, nullptr) == SERVAL_INVALID);
        CHECK(serval_decoder_add_source(dec, 0u, dbuf + 16u, 32u, SERVAL_HIGH) == SERVAL_INVALID);

        uint8_t p[32]{1, 2, 3};
        CHECK(serval_encoder_add_source(enc, nullptr, 5u, SERVAL_HIGH, nullptr) == SERVAL_INVALID);
        CHECK(serval_encoder_add_source(enc, p, sizeof(p), 99u, nullptr) == SERVAL_INVALID);
        CHECK(serval_encoder_add_source(enc, p, sizeof(p), SERVAL_LOW, nullptr) == SERVAL_UNSUPPORTED);

        uint8_t wire[128]{};
        serval_frame_t frame{};
        const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
        CHECK(serval_encoder_emit_repair(enc, &req, wire, sizeof(wire), &frame) == SERVAL_EMPTY);

        uint64_t out_seq = 77u;
        CHECK(serval_encoder_add_source(enc, p, sizeof(p), SERVAL_HIGH, &out_seq) == SERVAL_OK && out_seq == 0u);
        CHECK(serval_encoder_emit_repair(enc, &req, wire, max_rep - 1u, &frame) == SERVAL_SIZE && frame.bytes == max_rep);
        CHECK(serval_encoder_emit_repair(enc, &req, wire, sizeof(wire), &frame) == SERVAL_OK);

        uint8_t zero_hdr_wire[128]{};
        CHECK(serval_decoder_add_repair(dec, zero_hdr_wire, frame.bytes) == SERVAL_INCONSISTENT);
        CHECK(serval_decoder_add_repair(dec, wire, 7u) == SERVAL_SIZE);
        CHECK(serval_decoder_add_repair(dec, wire, frame.bytes - 1u) == SERVAL_SIZE);

        uint8_t bad_wire[128];
        std::memcpy(bad_wire, wire, frame.bytes);
        bad_wire[frame.bytes - 1u] ^= 0x80u;
        CHECK(serval_decoder_add_repair(dec, bad_wire, frame.bytes) == SERVAL_INCONSISTENT);
        uint8_t out[100]{};
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_EMPTY);
        CHECK(serval_decoder_add_repair(dec, wire, frame.bytes) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == 0u && pkt.bytes == sizeof(p) && std::memcmp(out, p, sizeof(p)) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 2. Tiny frozen-endpoint 128-label exhaustion + endpoint advance renewal
    {
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = 64u;
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        const uint8_t msg[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(serval_encoder_add_source(enc, msg, sizeof(msg), SERVAL_HIGH, nullptr) == SERVAL_OK);
        uint8_t wire[67]{};
        serval_frame_t frame{};
        for (uint32_t k = 0u; k < 128u; ++k) {
            CHECK(serval_encoder_emit_repair(enc, nullptr, wire, sizeof(wire), &frame) == SERVAL_OK);
        }
        CHECK(serval_encoder_emit_repair(enc, nullptr, wire, sizeof(wire), &frame) == SERVAL_EXHAUSTED);
        CHECK(serval_encoder_add_source(enc, msg, sizeof(msg), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, nullptr, wire, sizeof(wire), &frame) == SERVAL_OK);

        // R11-A2: Tiny doubly-invalid (workspace overlap + wrong length) must return SERVAL_INVALID
        // on both callback-free and callback-enabled decoders, while bytes == 0 returns SERVAL_SIZE.
        void* dbuf_t = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_decoder_t* dec_t = nullptr;
        CHECK(serval_decoder_create(&params, nullptr, dbuf_t, plan.decoder_workspace_bytes, &dec_t) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec_t, static_cast<const uint8_t*>(dbuf_t), 0u) == SERVAL_SIZE);
        CHECK(serval_decoder_add_repair(dec_t, static_cast<const uint8_t*>(dbuf_t), 12u) == SERVAL_INVALID);
        CHECK(serval_decoder_add_repair(dec_t, wire, 12u) == SERVAL_SIZE);
        serval_decoder_destroy(dec_t);
        serval_decoder_limits_t tlim{};
        serval_decoder_limits_default(&tlim);
        tlim.on_recovered = [](void*, serval_packet_t, const uint8_t*) noexcept {};
        serval_plan_t plan_cb{};
        CHECK(serval_plan(&params, &tlim, &plan_cb) == SERVAL_OK);
        void* dbuf_cb = alloc_aligned64(plan_cb.decoder_workspace_bytes);
        CHECK(serval_decoder_create(&params, &tlim, dbuf_cb, plan_cb.decoder_workspace_bytes, &dec_t) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec_t, static_cast<const uint8_t*>(dbuf_cb), 0u) == SERVAL_SIZE);
        CHECK(serval_decoder_add_repair(dec_t, static_cast<const uint8_t*>(dbuf_cb), 12u) == SERVAL_INVALID);
        CHECK(serval_decoder_add_repair(dec_t, wire, 12u) == SERVAL_SIZE);
        serval_decoder_destroy(dec_t);
        std::free(dbuf_cb);
        std::free(dbuf_t);

        serval_encoder_destroy(enc);
        std::free(ebuf);
    }

    // 3. Priority UEP self-describing 20-byte header CRC-16 tamper rejection
    {
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = 32u;
        params.max_packet_bytes = 256u;
        params.mode = SERVAL_MODE_PRIORITY;
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        const uint8_t msg[40] = "priority-crc16-header-integrity-check!!";
        CHECK(serval_encoder_add_source(enc, msg, sizeof(msg), SERVAL_HIGH, nullptr) == SERVAL_OK);
        std::vector<uint8_t> wire(plan.max_repair_bytes);
        serval_frame_t frame{};
        const serval_request_t req{SERVAL_HIGH_ONLY, 0u, 0u};
        CHECK(serval_encoder_emit_repair(enc, &req, wire.data(), wire.size(), &frame) == SERVAL_OK);

        for (size_t b = 0u; b < 20u; ++b) {
            std::vector<uint8_t> tampered = wire;
            tampered[b] ^= 0x01u;
            const serval_status_t tst = serval_decoder_add_repair(dec, tampered.data(), frame.bytes);
            CHECK(tst < 0);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    std::printf("[PASS] Overlap, sequence, forged framing, Tiny frozen exhaustion, and UEP 20B CRC-16 checks\n");
}

#if defined(__unix__) || defined(__APPLE__)
struct ConstReaderCtx {
    const serval_decoder_t* dec = nullptr;
    serval_status_t expected_peek = SERVAL_EMPTY;
    uint64_t expected_seq = 0u;
    uint32_t expected_bytes = 0u;
    uint32_t iters = 2000u;
};

void* const_reader_thread_fn(void* arg) noexcept {
    const auto* ctx = static_cast<const ConstReaderCtx*>(arg);
    for (uint32_t i = 0u; i < ctx->iters; ++i) {
        serval_packet_t pkt{};
        const serval_status_t pst = serval_decoder_peek_recovered(ctx->dec, &pkt);
        CHECK(pst == ctx->expected_peek);
        if (pst == SERVAL_OK) {
            CHECK(pkt.seq == ctx->expected_seq);
            CHECK(pkt.bytes == ctx->expected_bytes);
        }
        serval_stats_t st{};
        CHECK(serval_decoder_stats(ctx->dec, &st) == SERVAL_OK);
    }
    return nullptr;
}

struct StreamWorkerCtx {
    uint32_t worker_id = 0u;
};

void* concurrent_stream_worker_fn(void* arg) noexcept {
    const uint32_t wid = static_cast<const StreamWorkerCtx*>(arg)->worker_id;
    serval_stream_params_t params{};
    serval_stream_params_default(&params);
    params.epoch = 0x9000ULL + wid;
    if (wid == 0u) {
        params.mode = SERVAL_MODE_GENERAL;
        params.window_packets = 64u;
        params.max_packet_bytes = 128u;
    } else if (wid == 1u) {
        params.mode = SERVAL_MODE_GENERAL;
        params.window_packets = 512u;  // Tier-1 g_live_tier1_decoders atomic lifecycle
        params.max_packet_bytes = 128u;
    } else if (wid == 2u) {
        params.mode = SERVAL_MODE_TINY;
        params.window_packets = 64u;
        params.max_packet_bytes = 48u;
    } else {
        params.mode = (wid & 1u) ? SERVAL_MODE_PRIORITY_16 : SERVAL_MODE_PRIORITY_8;
        params.window_packets = 64u;
        params.max_packet_bytes = 96u;
    }
    params.framing = SERVAL_VARLEN;

    for (uint32_t round = 0u; round < 6u; ++round) {
        serval::Encoder enc(params);
        serval::Decoder dec(params);
        CHECK(static_cast<bool>(enc) && static_cast<bool>(dec));
        const size_t plen = 17u + ((wid * 7u + round * 5u) % 24u);
        std::vector<uint8_t> src0(plen, static_cast<uint8_t>(0x30u + wid + round));
        std::vector<uint8_t> src1(plen / 2u, static_cast<uint8_t>(0x70u + wid + round));
        const serval_priority_t pri1 =
            (params.mode == SERVAL_MODE_PRIORITY_8 || params.mode == SERVAL_MODE_PRIORITY_16)
                ? SERVAL_LOW
                : SERVAL_HIGH;
        CHECK(enc.add_source(src0, SERVAL_HIGH) == SERVAL_OK);
        CHECK(enc.add_source(src1, pri1) == SERVAL_OK);
        CHECK(dec.add_source(1u, src1, pri1) == SERVAL_OK);

        serval::Plan wplan{};
        CHECK(serval::make_plan(params, wplan) == SERVAL_OK);
        std::vector<uint8_t> wire(wplan.max_repair_bytes);
        serval::Frame fr{};
        const serval::Request req{SERVAL_TAIL, 0u, 0u};
        CHECK(enc.emit_repair(wire, fr, req) == SERVAL_OK);
        CHECK(dec.add_repair(std::span<const uint8_t>(wire.data(), fr.bytes)) == SERVAL_OK);

        std::vector<uint8_t> out(params.max_packet_bytes);
        serval::Packet pkt{};
        CHECK(dec.pop_recovered(out, pkt) == SERVAL_OK);
        CHECK(pkt.seq == 0u && pkt.bytes == src0.size());
        CHECK(std::memcmp(out.data(), src0.data(), src0.size()) == 0);
    }
    return nullptr;
}
#endif

void test_r6_deferred_replay_const_peek_tsan_and_cauchy_batch() {
    // 1. [SV-R6-01] Callback mode + multi-inconsistent deferred replay must NOT strand a valid
    //    deferred repair queued behind 1 or 2 corrupt deferred repairs, and must report each
    //    SERVAL_INCONSISTENT 1-for-1!
    for (int num_bad = 1; num_bad <= 2; ++num_bad) {
        for (int cb_mode = 0; cb_mode < 2; ++cb_mode) {
            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.mode = SERVAL_MODE_GENERAL;
            params.framing = SERVAL_VARLEN;
            params.window_packets = 6u;
            params.max_packet_bytes = 64u;

            struct CbRec {
                uint32_t count = 0u;
                uint64_t last_seq = 0u;
                uint32_t last_bytes = 0u;
                uint8_t last_data[64]{};
            } cb_rec{};

            serval_decoder_limits_t lim{};
            serval_decoder_limits_default(&lim);
            lim.max_active_erasures = 3u;  // U=3, V=6
            lim.reorder_packets = 16u;
            lim.pending_repairs = 8u;
            if (cb_mode == 1) {
                lim.user_context = &cb_rec;
                lim.on_recovered = [](void* ctx, serval_packet_t pkt, const uint8_t* pay) noexcept {
                    auto* r = static_cast<CbRec*>(ctx);
                    ++r->count;
                    r->last_seq = pkt.seq;
                    r->last_bytes = pkt.bytes;
                    if (pkt.bytes > 0u && pkt.bytes <= sizeof(r->last_data)) {
                        std::memcpy(r->last_data, pay, pkt.bytes);
                    }
                };
            }

            serval_plan_t plan{};
            CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
            void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
            void* db = alloc_aligned64(plan.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, &lim, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t p[12][24]{};
            std::vector<uint8_t> r0_5(plan.max_repair_bytes), r_bad1(plan.max_repair_bytes),
                r_bad2(plan.max_repair_bytes), r_good(plan.max_repair_bytes);
            serval_frame_t f05{}, fb1{}, fb2{}, fg{};
            const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};

            for (uint32_t s = 0u; s < 12u; ++s) {
                std::memset(p[s], static_cast<int>(0x20u + s), sizeof(p[s]));
                CHECK(serval_encoder_add_source(enc, p[s], sizeof(p[s]), SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s == 5u) {
                    CHECK(serval_encoder_emit_repair(enc, &tail_req, r0_5.data(), r0_5.size(), &f05) == SERVAL_OK);
                } else if (s == 11u) {
                    CHECK(serval_encoder_emit_repair(enc, &tail_req, r_bad1.data(), r_bad1.size(), &fb1) == SERVAL_OK);
                    CHECK(serval_encoder_emit_repair(enc, &tail_req, r_bad2.data(), r_bad2.size(), &fb2) == SERVAL_OK);
                    CHECK(serval_encoder_emit_repair(enc, &tail_req, r_good.data(), r_good.size(), &fg) == SERVAL_OK);
                    r_bad1[8] ^= 0xFFu;  // corrupt varlen header on seq=11
                    r_bad2[9] ^= 0xFFu;  // corrupt varlen header on seq=11
                }
            }

            // Store known seq 6..10, occupy all V=6 variable slots with {0..5}, and defer future repairs at seq=11!
            for (uint32_t s = 6u; s <= 10u; ++s) {
                CHECK(serval_decoder_add_source(dec, s, p[s], sizeof(p[s]), SERVAL_HIGH) == SERVAL_OK);
            }
            CHECK(serval_decoder_add_repair(dec, r0_5.data(), f05.bytes) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, r_bad1.data(), fb1.bytes) == SERVAL_DEFERRED);
            if (num_bad == 2) {
                CHECK(serval_decoder_add_repair(dec, r_bad2.data(), fb2.bytes) == SERVAL_DEFERRED);
            }
            CHECK(serval_decoder_add_repair(dec, r_good.data(), fg.bytes) == SERVAL_DEFERRED);

            // Late source seq=0 frees 1 variable slot -> replays r_bad1 (and r_bad2) AND r_good (sole unknown seq=11)!
            CHECK(serval_decoder_add_source(dec, 0u, p[0], sizeof(p[0]), SERVAL_HIGH) == SERVAL_INCONSISTENT);

            if (cb_mode == 1) {
                // seq=11 MUST have been delivered to on_recovered without stranding!
                CHECK(cb_rec.count == 1u);
                CHECK(cb_rec.last_seq == 11u);
                CHECK(cb_rec.last_bytes == sizeof(p[11]));
                CHECK(std::memcmp(cb_rec.last_data, p[11], sizeof(p[11])) == 0);
                if (num_bad == 2) {
                    // Test count=32 add_repair_batch early pre-drain status population too!
                    std::vector<serval_span_t> reps32(32, serval_span_t{r_good.data(), fg.bytes});
                    std::vector<serval_status_t> sts32(32, SERVAL_OK);
                    size_t cons32 = 99u;
                    CHECK(serval_decoder_add_repair_batch(dec, reps32.data(), 32u, sts32.data(), &cons32) ==
                          SERVAL_INCONSISTENT);
                    CHECK(cons32 == 0u);
                    CHECK(sts32[0] == SERVAL_INCONSISTENT);
                }
                CHECK(serval_decoder_flush(dec) == SERVAL_OK);
            } else {
                serval_packet_t pkt{};
                CHECK(serval_decoder_peek_recovered(dec, &pkt) == SERVAL_OK);
                CHECK(pkt.seq == 11u && pkt.bytes == sizeof(p[11]));
                uint8_t out[64]{};
                CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
                CHECK(pkt.seq == 11u && pkt.bytes == sizeof(p[11]));
                CHECK(std::memcmp(out, p[11], sizeof(p[11])) == 0);
                if (num_bad == 2) {
                    CHECK(serval_decoder_flush(dec) == SERVAL_INCONSISTENT);
                }
                CHECK(serval_decoder_flush(dec) == SERVAL_OK);
            }

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }
    }

    // 2. [SV-R6-03] C++20 Decoder::add_repair_batch reentrant callback rejection + 32-repair Cauchy batch
    //    duplicate/corrupt-varlen fallback verification!
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.mode = SERVAL_MODE_GENERAL;
        params.framing = SERVAL_VARLEN;
        params.window_packets = 64u;
        params.max_packet_bytes = 64u;

        serval::Plan cplan{};
        CHECK(serval::make_plan(params, cplan) == SERVAL_OK);
        serval::Encoder enc(params);
        serval::Decoder dec;
        struct ReentrantCtx {
            serval::Decoder* dec_ptr = nullptr;
            uint32_t checks = 0u;
        } rctx{&dec, 0u};
        serval_decoder_limits_t rlim{};
        serval_decoder_limits_default(&rlim);
        rlim.user_context = &rctx;
        rlim.on_recovered = [](void* ctx, serval_packet_t, const uint8_t*) noexcept {
            auto* rc = static_cast<ReentrantCtx*>(ctx);
            ++rc->checks;
            serval::Span dummy_sp{};
            size_t cons = 77u;
            serval::Status st_arr[1] = {SERVAL_OK};
            CHECK(rc->dec_ptr->add_repair_batch(std::span<const serval::Span>(&dummy_sp, 1u),
                                                cons,
                                                std::span<serval::Status>(st_arr, 1u)) == SERVAL_INVALID);
            CHECK(cons == 0u);
        };
        CHECK(dec.init(params, &rlim) == SERVAL_OK);

        constexpr uint32_t kTotal = 40u;
        constexpr uint32_t kErase = 32u;
        uint8_t payloads[kTotal][32]{};
        for (uint32_t s = 0u; s < kTotal; ++s) {
            const size_t len = 1u + (s % 31u);
            std::memset(payloads[s], static_cast<int>(0x40u + s), len);
            CHECK(enc.add_source(std::span<const uint8_t>(payloads[s], len)) == SERVAL_OK);
            if (s >= kErase) {
                CHECK(dec.add_source(s, std::span<const uint8_t>(payloads[s], len)) == SERVAL_OK);
            }
        }

        const size_t max_rep = cplan.max_repair_bytes;
        std::vector<uint8_t> slab(kErase * max_rep);
        serval::MutSpan dsts[kErase]{};
        serval::Frame frames[kErase]{};
        for (uint32_t i = 0u; i < kErase; ++i) {
            dsts[i] = {slab.data() + i * max_rep, max_rep};
        }
        size_t emitted = 0u;
        const serval::Request tail_req{SERVAL_TAIL, 0u, 0u};
        CHECK(enc.emit_repair_batch(dsts, frames, emitted, &tail_req) == SERVAL_OK);
        CHECK(emitted == kErase);

        // 2a. Corrupt the last repair's payload in a 32-repair Cauchy batch -> Schechter precheck
        //     must reject zero-mutatingly and sequential RREF must reject the bad final equation!
        std::vector<uint8_t> bad_slab = slab;
        bad_slab[(kErase - 1u) * max_rep + 8u] ^= 0xFFu;
        serval::Span bad_reps[kErase]{};
        for (uint32_t i = 0u; i < kErase; ++i) {
            bad_reps[i] = {bad_slab.data() + i * max_rep, frames[i].bytes};
        }
        serval::Decoder dec_bad(params);
        for (uint32_t s = kErase; s < kTotal; ++s) {
            const size_t len = 1u + (s % 31u);
            CHECK(dec_bad.add_source(s, std::span<const uint8_t>(payloads[s], len)) == SERVAL_OK);
        }
        serval::Status bad_sts[kErase]{};
        size_t bad_cons = 0u;
        CHECK(dec_bad.add_repair_batch(bad_reps, bad_cons, bad_sts) == SERVAL_INCONSISTENT);
        CHECK(bad_cons == kErase - 1u);
        CHECK(bad_sts[kErase - 1u] == SERVAL_INCONSISTENT);

        // 2b. Valid 32-repair Schechter Cauchy batch recovers all 32 missing packets & fires callback!
        serval::Span good_reps[kErase]{};
        for (uint32_t i = 0u; i < kErase; ++i) {
            good_reps[i] = {slab.data() + i * max_rep, frames[i].bytes};
        }
        serval::Status good_sts[kErase]{};
        size_t good_cons = 0u;
        CHECK(dec.add_repair_batch(good_reps, good_cons, good_sts) == SERVAL_OK);
        CHECK(good_cons == kErase);
        CHECK(rctx.checks == kErase);
    }

#if defined(__unix__) || defined(__APPLE__)
    // 3. [SV-R6-01] Multi-threaded TSan stress test: concurrent const peek_recovered & stats readers
    //    across latched-error + queued-packet + empty states, plus concurrent multi-mode streams!
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.mode = SERVAL_MODE_GENERAL;
        params.framing = SERVAL_VARLEN;
        params.window_packets = 64u;
        params.max_packet_bytes = 64u;

        serval_decoder_limits_t lim{};
        serval_decoder_limits_default(&lim);
        lim.max_active_erasures = 1u;
        lim.reorder_packets = 4u;
        lim.pending_repairs = 8u;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
        void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
        void* db = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t p0[20]{}, p1[20]{}, p2[20]{};
        std::memset(p0, 0x11, sizeof(p0));
        std::memset(p1, 0x22, sizeof(p1));
        std::memset(p2, 0x33, sizeof(p2));
        std::vector<uint8_t> ra(plan.max_repair_bytes), rb(plan.max_repair_bytes), rbad(plan.max_repair_bytes);
        serval_frame_t fa{}, fb{}, fc{};
        const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};

        CHECK(serval_encoder_add_source(enc, p0, sizeof(p0), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, p1, sizeof(p1), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, &tail_req, ra.data(), ra.size(), &fa) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, &tail_req, rb.data(), rb.size(), &fb) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, p2, sizeof(p2), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, &tail_req, rbad.data(), rbad.size(), &fc) == SERVAL_OK);
        rbad[8] ^= 0xFFu;

        CHECK(serval_decoder_add_repair(dec, ra.data(), fa.bytes) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, rbad.data(), fc.bytes) == SERVAL_DEFERRED);
        CHECK(serval_decoder_add_repair(dec, rb.data(), fb.bytes) == SERVAL_OK);

        // State A: queued recovered packets (m2_fast_empty == false, delivery_count == 2)
        {
            ConstReaderCtx rctx{dec, SERVAL_OK, 0u, sizeof(p0), 1500u};
            pthread_t th[4]{};
            for (int t = 0; t < 4; ++t) CHECK(pthread_create(&th[t], nullptr, &const_reader_thread_fn, &rctx) == 0);
            for (int t = 0; t < 4; ++t) CHECK(pthread_join(th[t], nullptr) == 0);
        }

        // Pop both packets so post-pop deferred replay latches pending_replay_inconsistent != 0
        // (m2_fast_empty == false, delivery_count == 0 — the exact pre-fix const_cast race state!)
        uint8_t out[64]{};
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);

        // State B: latched pending_replay_inconsistent (m2_fast_empty == false, delivery_count == 0)
        {
            ConstReaderCtx rctx{dec, SERVAL_EMPTY, 0u, 0u, 1500u};
            pthread_t th[4]{};
            for (int t = 0; t < 4; ++t) CHECK(pthread_create(&th[t], nullptr, &const_reader_thread_fn, &rctx) == 0);
            for (int t = 0; t < 4; ++t) CHECK(pthread_join(th[t], nullptr) == 0);
        }
        CHECK(serval_decoder_flush(dec) == SERVAL_INCONSISTENT);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(eb);
        std::free(db);

        // Concurrent independent multi-mode streams (General Tier-0 & Tier-1, Tiny, Priority-8/16)
        StreamWorkerCtx wctx[4] = {{0u}, {1u}, {2u}, {3u}};
        pthread_t wth[4]{};
        for (int t = 0; t < 4; ++t) CHECK(pthread_create(&wth[t], nullptr, &concurrent_stream_worker_fn, &wctx[t]) == 0);
        for (int t = 0; t < 4; ++t) CHECK(pthread_join(wth[t], nullptr) == 0);
    }
#endif

    std::printf("[PASS] Round-6 const peek TSan safety, deferred replay callback non-stranding, and 32-repair Cauchy batch checks\n");
}

}  // namespace

int main() {
    test_null_alignment_invalid_options_and_s11_out_zeroing();
    test_overlap_sequence_and_malformed_wire();
    test_r6_deferred_replay_const_peek_tsan_and_cauchy_batch();
    std::printf("ALL ADVERSARIAL API TESTS PASSED!\n");
    return 0;
}
