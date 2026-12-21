// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// C99 22-Symbol ABI boundary & batch fuzzer for Unified Serval Codec.

#include "serval/serval.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < sizeof(serval_options_t)) return 0;

    serval::Options opts;
    std::memcpy(&opts, data, sizeof(serval_options_t));
    opts.window_packets = (opts.window_packets % 260u);
    opts.max_packet_bytes = (opts.max_packet_bytes % 1028u);
    opts.max_active_erasures = (opts.max_active_erasures % 260u);
    opts.reorder_packets = (opts.reorder_packets & 1u) ? SERVAL_AUTO : (opts.reorder_packets % 66u);
    opts.pending_repairs = (opts.pending_repairs & 1u) ? SERVAL_AUTO : (opts.pending_repairs % 66u);
    opts.isa = (opts.isa & 1u) ? SERVAL_AUTO : (opts.isa % 9u);
    opts.enable_priority &= 3u;
    opts.fixed_size &= 3u;

    size_t max_rep = 0u;
    if (opts.repair_max_bytes(max_rep) != SERVAL_OK) {
        return 0;
    }

    serval::Encoder enc(opts);
    serval::Decoder dec(opts);
    if (!enc || !dec) return 0;

    const size_t rem = size - sizeof(serval_options_t);
    const uint8_t* body = data + sizeof(serval_options_t);
    const size_t plen = opts.fixed_size ? opts.max_packet_bytes : std::min<size_t>(rem, opts.max_packet_bytes);
    std::vector<uint8_t> pkt(plen, 0x42u);
    if (rem > 0u && plen > 0u) {
        std::memcpy(pkt.data(), body, std::min(rem, plen));
    }
    (void)enc.add_source(0u, pkt, SERVAL_HIGH);

    std::vector<uint8_t> batch(2u * max_rep);
    serval::Frame frames[2]{};
    size_t done = 0u;
    if (enc.emit_repair_batch(batch, max_rep, frames, done) == SERVAL_OK && done > 0u) {
        size_t ddone = 0u;
        (void)dec.add_repair_batch(batch, max_rep, std::span<const serval::Frame>(frames, done), ddone);
        std::vector<uint8_t> out(opts.max_packet_bytes);
        serval::Packet rpkt{};
        (void)dec.pop_recovered(out, rpkt);
    }
    return 0;
}
