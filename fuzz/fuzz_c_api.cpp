// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// C99 21-Symbol ABI boundary & scatter-gather batch fuzzer for Unified Serval Codec.

#include "serval/serval.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < sizeof(serval_stream_params_t) + 8u) return 0;

    serval::StreamParams params{};
    std::memcpy(&params, data, sizeof(serval_stream_params_t));
    params.window_packets = params.window_packets % 260u;
    params.max_packet_bytes = params.max_packet_bytes % 1028u;
    params.mode = params.mode % 7u;
    params.framing = params.framing & 3u;

    const uint8_t* meta = data + sizeof(serval_stream_params_t);
    serval::DecoderLimits lim{};
    lim.max_active_erasures = static_cast<uint32_t>(meta[0]) + (static_cast<uint32_t>(meta[1] & 1u) << 8u);
    lim.reorder_packets = (meta[2] == 255u) ? SERVAL_NONE : (meta[2] % 66u);
    lim.pending_repairs = (meta[3] == 255u) ? SERVAL_NONE : (meta[3] % 66u);
    lim.isa = meta[4] % 10u;

    serval::Plan plan{};
    if (serval::make_plan(params, plan, &lim) != SERVAL_OK) {
        return 0;
    }

    serval::Encoder enc(params, lim.isa);
    serval::Decoder dec;
    if (!enc || dec.init(params, &lim) != SERVAL_OK) return 0;

    const size_t rem = size - (sizeof(serval_stream_params_t) + 8u);
    const uint8_t* body = data + sizeof(serval_stream_params_t) + 8u;
    const size_t plen = (plan.framing == SERVAL_FIXED_SIZE)
                            ? plan.max_packet_bytes
                            : std::min<size_t>(rem, plan.max_packet_bytes);
    std::vector<uint8_t> pkt(plen, 0x42u);
    if (rem > 0u && plen > 0u) {
        std::memcpy(pkt.data(), body, std::min(rem, plen));
    }
    (void)enc.add_source(pkt, SERVAL_HIGH);

    std::vector<uint8_t> r0(plan.max_repair_bytes), r1(plan.max_repair_bytes);
    const serval::MutSpan dsts[2] = {{r0.data(), r0.size()}, {r1.data(), r1.size()}};
    serval::Frame frames[2]{};
    size_t done = 0u;
    if (enc.emit_repair_batch(dsts, frames, done) == SERVAL_OK && done > 0u) {
        serval::Span reps[2] = {{r0.data(), frames[0].bytes}, {r1.data(), frames[1].bytes}};
        size_t ddone = 0u;
        (void)dec.add_repair_batch(std::span<const serval::Span>(reps, done), ddone);
        serval::Packet ppeek{};
        (void)dec.peek_recovered(ppeek);
        std::vector<uint8_t> out(plan.max_packet_bytes);
        serval::Packet rpkt{};
        (void)dec.pop_recovered(out, rpkt);
    }
    return 0;
}
