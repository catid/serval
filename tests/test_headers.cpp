// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Verifies include/serval/serval.h + include/serval/serval.hpp C++20 RAII surface:
//   - Zero exceptions, zero RTTI compatibility
//   - Move construction, move assignment, external workspace borrowing vs internal RAII arena
//   - General, Tiny, and Priority modes + batch APIs + flush + stats.

#include "serval/serval.hpp"
#include "serval/serval.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

void test_cpp_raii_general_move_and_batch() {
    serval::Options opts;
    opts.window_packets = 128u;
    opts.max_packet_bytes = 256u;
    opts.fixed_size = 0u;

    size_t enc_ws = 0u, dec_ws = 0u, max_rep = 0u;
    CHECK(opts.encoder_workspace_bytes(enc_ws) == SERVAL_OK && enc_ws > 0u);
    CHECK(opts.decoder_workspace_bytes(dec_ws) == SERVAL_OK && dec_ws > 0u);
    CHECK(opts.repair_max_bytes(max_rep) == SERVAL_OK && max_rep == 268u);

    serval::Encoder enc1(opts);
    CHECK(enc1.status() == SERVAL_OK && static_cast<bool>(enc1));
    serval::Decoder dec1(opts);
    CHECK(dec1.status() == SERVAL_OK && static_cast<bool>(dec1));

    serval::Encoder enc = std::move(enc1);
    CHECK(!enc1 && static_cast<bool>(enc));
    serval::Decoder dec;
    dec = std::move(dec1);
    CHECK(!dec1 && static_cast<bool>(dec));

    for (uint32_t i = 0u; i < 16u; ++i) {
        std::vector<uint8_t> payload(17u + i * 7u);
        for (size_t b = 0u; b < payload.size(); ++b) {
            payload[b] = static_cast<uint8_t>((i * 37u + b * 13u) & 0xFFu);
        }
        CHECK(enc.add_source(i, payload) == SERVAL_OK);
        if (i != 3u && i != 9u && i != 14u) {
            CHECK(dec.add_source(i, payload) == SERVAL_OK);
        }
    }

    std::vector<uint8_t> batch_wire(4u * max_rep);
    serval::Frame frames[3]{};
    size_t done = 0u;
    serval::Request req{SERVAL_TAIL, 0u, 0u};
    CHECK(enc.emit_repair_batch(batch_wire, max_rep, frames, done, req) == SERVAL_OK);
    CHECK(done == 3u);

    size_t dec_done = 0u;
    CHECK(dec.add_repair_batch(batch_wire, max_rep, frames, dec_done) == SERVAL_OK);
    CHECK(dec_done == 3u);

    uint32_t popped_mask = 0u;
    for (;;) {
        uint8_t out[256]{};
        serval::Packet pkt{};
        const serval::Status pst = dec.pop_recovered(out, pkt);
        if (pst == SERVAL_EMPTY) break;
        CHECK(pst == SERVAL_OK);
        const size_t exp_len = 17u + static_cast<size_t>(pkt.seq) * 7u;
        CHECK(pkt.bytes == exp_len);
        for (size_t b = 0u; b < exp_len; ++b) {
            CHECK(out[b] == static_cast<uint8_t>((pkt.seq * 37u + b * 13u) & 0xFFu));
        }
        popped_mask |= (1u << static_cast<uint32_t>(pkt.seq));
    }
    CHECK(popped_mask == ((1u << 3u) | (1u << 9u) | (1u << 14u)));

    serval::Stats stats{};
    CHECK(dec.stats(stats) == SERVAL_OK);
    CHECK(stats.recovered == 3u);
    const serval::Status fst = dec.flush();
    CHECK(fst == SERVAL_EMPTY || fst == SERVAL_OK);
}

void test_cpp_raii_priority_and_borrowed_workspace() {
    serval::Options opts;
    opts.window_packets = 64u;
    opts.max_packet_bytes = 512u;
    opts.enable_priority = 1u;

    size_t ews = 0u, dws = 0u;
    CHECK(opts.encoder_workspace_bytes(ews) == SERVAL_OK);
    CHECK(opts.decoder_workspace_bytes(dws) == SERVAL_OK);

    auto alloc_a64 = [](size_t n) -> void* {
        const size_t sz = ((n == 0u ? 64u : n) + 63u) & ~size_t{63u};
#if defined(_WIN32)
        return _aligned_malloc(sz, 64u);
#else
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 64u, sz) != 0) return nullptr;
        return ptr;
#endif
    };
    auto free_a64 = [](void* ptr) {
        if (!ptr) return;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    };
    void* ebuf = alloc_a64(ews);
    void* dbuf = alloc_a64(dws);
    CHECK(ebuf != nullptr && dbuf != nullptr);

    {
        serval::Encoder enc(opts, std::span<std::byte>(static_cast<std::byte*>(ebuf), ews));
        CHECK(enc.status() == SERVAL_OK && static_cast<bool>(enc));
        serval::Decoder dec(opts, std::span<std::byte>(static_cast<std::byte*>(dbuf), dws));
        CHECK(dec.status() == SERVAL_OK && static_cast<bool>(dec));

        uint8_t hi[120]{}, lo[200]{};
        std::memset(hi, 0xA5, sizeof(hi));
        std::memset(lo, 0x5A, sizeof(lo));
        CHECK(enc.add_source(0u, hi, SERVAL_HIGH) == SERVAL_OK);
        CHECK(enc.add_source(1u, lo, SERVAL_LOW) == SERVAL_OK);

        size_t max_rep = 0u;
        CHECK(opts.repair_max_bytes(max_rep) == SERVAL_OK);
        std::vector<uint8_t> wire(max_rep);
        serval::Frame frame{};
        serval::Request req{SERVAL_HIGH_ONLY, 0u, 0u};
        CHECK(enc.emit_repair(wire, frame, req) == SERVAL_OK);
        CHECK(dec.add_repair(frame.end, serval::In(wire.data(), frame.bytes)) == SERVAL_OK);

        uint8_t out[512]{};
        serval::Packet pkt{};
        CHECK(dec.pop_recovered(out, pkt) == SERVAL_OK);
        CHECK(pkt.seq == 0u && pkt.bytes == sizeof(hi) && pkt.priority == SERVAL_HIGH);
        CHECK(std::memcmp(out, hi, sizeof(hi)) == 0);
    }

    free_a64(ebuf);
    free_a64(dbuf);
}

}  // namespace

int main() {
    CHECK(serval::version() != nullptr && serval::version()[0] != '\0');
    CHECK(serval::isa_supported(SERVAL_SCALAR));
    CHECK(serval::isa_supported(serval::active_isa()));
    CHECK(std::strcmp(serval::status_string(SERVAL_OK), "SERVAL_OK") == 0);
    test_cpp_raii_general_move_and_batch();
    test_cpp_raii_priority_and_borrowed_workspace();
    std::printf("[PASS] test_headers (C++20 RAII unified surface)\n");
    return 0;
}
