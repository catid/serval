// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Adversarial Boundary, Pointer-Overlap, Alignment & Malformed-Wire Tests for SERVAL_1.0.

#include "serval/serval.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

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

        // R11-A1: Tiny doubly-invalid (workspace overlap + wrong length) must return SERVAL_INVALID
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

}  // namespace

int main() {
    test_null_alignment_invalid_options_and_s11_out_zeroing();
    test_overlap_sequence_and_malformed_wire();
    std::printf("ALL ADVERSARIAL API TESTS PASSED!\n");
    return 0;
}
