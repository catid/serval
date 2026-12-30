// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Second translation unit including serval/serval.hpp to verify ODR link safety
// for default_stream_params(), default_decoder_limits(), and bind_recovered_callback().

#include "serval/serval.hpp"

namespace {
struct Tu2Sink {
    uint32_t count = 0u;
    void operator()(serval::Packet pkt, std::span<const uint8_t> data) noexcept {
        if (pkt.bytes == data.size()) {
            ++count;
        }
    }
};
}  // namespace

bool verify_serval_hpp_second_tu_odr() noexcept {
    const serval_stream_params_t p = serval::default_stream_params();
    const serval_decoder_limits_t l = serval::default_decoder_limits();
    if (p.window_packets != 128u || p.max_packet_bytes != 1408u) {
        return false;
    }
    if (l.on_recovered != nullptr || l.user_context != nullptr) {
        return false;
    }
    Tu2Sink sink{};
    serval::DecoderLimits lim{};
    serval::bind_recovered_callback(lim, sink);
    const uint8_t byte = 0x42u;
    serval_packet_t pkt{0u, 1u, SERVAL_HIGH};
    lim.on_recovered(lim.user_context, pkt, &byte);
    return sink.count == 1u;
}
