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

void test_null_alignment_and_invalid_options() {
    size_t out_b = 0u;
    CHECK(serval_encoder_workspace_bytes(nullptr, &out_b) == SERVAL_INVALID);
    CHECK(serval_decoder_workspace_bytes(nullptr, &out_b) == SERVAL_INVALID);
    CHECK(serval_repair_max_bytes(nullptr, &out_b) == SERVAL_INVALID);

    serval_options_t opts;
    serval_options_default(&opts);
    CHECK(serval_encoder_workspace_bytes(&opts, nullptr) == SERVAL_INVALID);
    CHECK(serval_decoder_workspace_bytes(&opts, nullptr) == SERVAL_INVALID);
    CHECK(serval_repair_max_bytes(&opts, nullptr) == SERVAL_INVALID);

    // Invalid option fields
    {
        serval_options_t bad = opts;
        bad.window_packets = 0u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_INVALID);
        bad = opts;
        bad.window_packets = 16385u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_INVALID);
        bad = opts;
        bad.max_packet_bytes = 0u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_SIZE);
        bad = opts;
        bad.max_packet_bytes = 65537u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_SIZE);
        bad = opts;
        bad.enable_priority = 1u;
        bad.window_packets = 257u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_INVALID);
        bad = opts;
        bad.enable_priority = 1u;
        bad.window_packets = 128u;
        bad.max_packet_bytes = 16384u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_SIZE);
        bad = opts;
        bad.fixed_size = 2u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_INVALID);
        bad = opts;
        bad.isa = 999u;
        CHECK(serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_UNSUPPORTED ||
              serval_encoder_workspace_bytes(&bad, &out_b) == SERVAL_INVALID);
    }

    // Alignment and workspace size failures
    size_t ews = 0u, dws = 0u;
    CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
    CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
    uint8_t* raw_e = static_cast<uint8_t*>(alloc_aligned64(ews + 64u));
    uint8_t* raw_d = static_cast<uint8_t*>(alloc_aligned64(dws + 64u));
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    CHECK(serval_encoder_create(&opts, raw_e + 1u, ews, &enc) == SERVAL_ALIGNMENT);
    CHECK(serval_decoder_create(&opts, raw_d + 32u, dws, &dec) == SERVAL_ALIGNMENT);
    CHECK(serval_encoder_create(&opts, raw_e, ews - 1u, &enc) == SERVAL_SIZE);
    CHECK(serval_decoder_create(&opts, raw_d, dws - 1u, &dec) == SERVAL_SIZE);
    CHECK(serval_encoder_create(&opts, nullptr, ews, &enc) == SERVAL_INVALID);
    CHECK(serval_encoder_create(&opts, raw_e, ews, nullptr) == SERVAL_INVALID);

    // Destroy NULL is safe no-op
    serval_encoder_destroy(nullptr);
    serval_decoder_destroy(nullptr);

    std::free(raw_e);
    std::free(raw_d);
    std::printf("[PASS] NULL, alignment, workspace size, and invalid options checks\n");
}

void test_overlap_sequence_and_malformed_wire() {
    // 1. General variable-length forged length/padding & workspace overlap
    {
        serval_options_t opts;
        serval_options_default(&opts);
        opts.window_packets = 32u;
        opts.max_packet_bytes = 100u;
        opts.fixed_size = 0u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 112u);

        uint8_t* ebuf = static_cast<uint8_t*>(alloc_aligned64(ews));
        uint8_t* dbuf = static_cast<uint8_t*>(alloc_aligned64(dws));
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        // Workspace overlap must be rejected
        CHECK(serval_encoder_add_source(enc, 0u, SERVAL_HIGH, ebuf + 16u, 32u) == SERVAL_INVALID);
        CHECK(serval_decoder_add_source(dec, 0u, SERVAL_HIGH, dbuf + 16u, 32u) == SERVAL_INVALID);

        // Non-zero sequence at start or non-contiguous encoder sequence rejected
        uint8_t p[32]{1, 2, 3};
        CHECK(serval_encoder_add_source(enc, 1u, SERVAL_HIGH, p, sizeof(p)) == SERVAL_INVALID);
        // NULL with non-zero length rejected
        CHECK(serval_encoder_add_source(enc, 0u, SERVAL_HIGH, nullptr, 5u) == SERVAL_INVALID);
        // Bad priority rejected
        CHECK(serval_encoder_add_source(enc, 0u, 99u, p, sizeof(p)) == SERVAL_INVALID);
        // Emit before any source -> SERVAL_EMPTY
        uint8_t wire[128]{};
        serval_frame_t frame{};
        const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
        CHECK(serval_encoder_emit_repair(enc, req, wire, sizeof(wire), &frame) == SERVAL_EMPTY);

        CHECK(serval_encoder_add_source(enc, 0u, SERVAL_HIGH, p, sizeof(p)) == SERVAL_OK);
        // undersized output buffer -> SERVAL_SIZE
        CHECK(serval_encoder_emit_repair(enc, req, wire, max_rep - 1u, &frame) == SERVAL_SIZE);
        CHECK(serval_encoder_emit_repair(enc, req, wire, sizeof(wire), &frame) == SERVAL_OK);

        // end == 0 or wrong wire length rejected
        CHECK(serval_decoder_add_repair(dec, 0u, wire, frame.bytes) == SERVAL_INVALID);
        CHECK(serval_decoder_add_repair(dec, frame.end, wire, 7u) == SERVAL_SIZE);
        CHECK(serval_decoder_add_repair(dec, frame.end, wire, frame.bytes - 1u) == SERVAL_SIZE);

        // Corrupt a byte in the zero-padded tail of the 1-source repair -> rejected immediately on add_repair with 0 state poisoning!
        uint8_t bad_wire[128];
        std::memcpy(bad_wire, wire, frame.bytes);
        bad_wire[frame.bytes - 1u] ^= 0x80u;
        CHECK(serval_decoder_add_repair(dec, frame.end, bad_wire, frame.bytes) == SERVAL_INCONSISTENT);
        uint8_t out[100]{};
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_EMPTY);
        // Valid repair still recovers seq=0 cleanly because bad_wire did not poison ring_tags!
        CHECK(serval_decoder_add_repair(dec, frame.end, wire, frame.bytes) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == 0u && pkt.bytes == sizeof(p) && std::memcmp(out, p, sizeof(p)) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 2. Tiny frozen-endpoint 128-label exhaustion + reset recovery
    {
        serval_options_t opts;
        serval_options_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 64u;
        size_t ews = 0u;
        CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        serval_encoder_t* enc = nullptr;
        CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        const uint8_t msg[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(serval_encoder_add_source(enc, 0u, SERVAL_HIGH, msg, sizeof(msg)) == SERVAL_OK);
        uint8_t wire[67]{};
        serval_frame_t frame{};
        const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
        for (uint32_t k = 0u; k < 128u; ++k) {
            CHECK(serval_encoder_emit_repair(enc, req, wire, sizeof(wire), &frame) == SERVAL_OK);
        }
        // 129th repair at the exact same frozen endpoint must fail closed with SERVAL_EXHAUSTED
        CHECK(serval_encoder_emit_repair(enc, req, wire, sizeof(wire), &frame) == SERVAL_EXHAUSTED);
        // Advancing the endpoint by 1 source immediately renews the 128-label budget!
        CHECK(serval_encoder_add_source(enc, 1u, SERVAL_HIGH, msg, sizeof(msg)) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, req, wire, sizeof(wire), &frame) == SERVAL_OK);

        serval_encoder_destroy(enc);
        std::free(ebuf);
    }

    // 3. Priority UEP 20-byte header CRC-16 tamper rejection
    {
        serval_options_t opts;
        serval_options_default(&opts);
        opts.window_packets = 32u;
        opts.max_packet_bytes = 256u;
        opts.enable_priority = 1u;
        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(serval_encoder_workspace_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(serval_decoder_workspace_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(serval_repair_max_bytes(&opts, &max_rep) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        const uint8_t msg[40] = "priority-crc16-header-integrity-check!!";
        CHECK(serval_encoder_add_source(enc, 0u, SERVAL_HIGH, msg, sizeof(msg)) == SERVAL_OK);
        std::vector<uint8_t> wire(max_rep);
        serval_frame_t frame{};
        const serval_request_t req{SERVAL_HIGH_ONLY, 0u, 0u};
        CHECK(serval_encoder_emit_repair(enc, req, wire.data(), wire.size(), &frame) == SERVAL_OK);

        // Flip every one of the 20 header bytes and verify deterministic rejection!
        for (size_t b = 0u; b < 20u; ++b) {
            std::vector<uint8_t> tampered = wire;
            tampered[b] ^= 0x01u;
            const serval_status_t tst = serval_decoder_add_repair(dec, frame.end, tampered.data(), frame.bytes);
            CHECK(tst < 0);
        }
        // Wrong window end (CRC binds newest_seq = end - 1!) must also fail CRC-16!
        CHECK(serval_decoder_add_repair(dec, frame.end + 1u, wire.data(), frame.bytes) < 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    std::printf("[PASS] Overlap, sequence, forged framing, Tiny frozen exhaustion, and UEP 20B CRC-16 checks\n");
}

}  // namespace

int main() {
    test_null_alignment_and_invalid_options();
    test_overlap_sequence_and_malformed_wire();
    std::printf("ALL ADVERSARIAL API TESTS PASSED!\n");
    return 0;
}
