// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Malformed wire-header & framing libFuzzer target across General, Tiny, and Priority decoders.

#include "serval/serval.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 3u) return 0;

    for (uint32_t mode = 0u; mode < 3u; ++mode) {
        serval_options_t opts;
        serval_options_default(&opts);
        if (mode == 0u) {
            opts.window_packets = 64u;
            opts.max_packet_bytes = 128u;
            opts.fixed_size = data[0] & 1u;
        } else if (mode == 1u) {
            opts.window_packets = 64u;
            opts.max_packet_bytes = 64u;
        } else {
            opts.window_packets = 64u;
            opts.max_packet_bytes = 128u;
            opts.enable_priority = 1u;
        }

        size_t dws = 0u;
        if (serval_decoder_workspace_bytes(&opts, &dws) != SERVAL_OK) continue;
        void* dbuf = nullptr;
        if (posix_memalign(&dbuf, 64u, dws) != 0) continue;
        serval_decoder_t* dec = nullptr;
        if (serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK) {
            const uint64_t end_seq = static_cast<uint64_t>(data[1]) + 1u;
            (void)serval_decoder_add_repair(dec, end_seq, data + 2u, size - 2u);
            uint8_t out[128]{};
            serval_packet_t pkt{};
            (void)serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt);
            (void)serval_decoder_flush(dec);
        }
        serval_decoder_destroy(dec);
        std::free(dbuf);
    }
    return 0;
}
