// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Malformed self-describing wire-header & framing libFuzzer target across General, Tiny, and Priority decoders.

#include "serval/serval.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 2u) return 0;

    for (uint32_t m = 0u; m < 4u; ++m) {
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        if (m == 0u) {
            params.window_packets = 64u;
            params.max_packet_bytes = 128u;
            params.mode = SERVAL_MODE_GENERAL;
            params.framing = (data[0] & 1u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        } else if (m == 1u) {
            params.window_packets = 64u;
            params.max_packet_bytes = 64u;
            params.mode = SERVAL_MODE_TINY;
            params.framing = (data[0] & 2u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        } else if (m == 2u) {
            params.window_packets = 64u;
            params.max_packet_bytes = 128u;
            params.mode = SERVAL_MODE_PRIORITY_8;
        } else {
            params.window_packets = 64u;
            params.max_packet_bytes = 128u;
            params.mode = SERVAL_MODE_PRIORITY_16;
        }

        if (serval_plan(&params, nullptr, &plan) != SERVAL_OK) continue;
        void* dbuf = nullptr;
        if (posix_memalign(&dbuf, 64u, plan.decoder_workspace_bytes) != 0) continue;
        serval_decoder_t* dec = nullptr;
        if (serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK) {
            (void)serval_decoder_add_repair(dec, data + 1u, size - 1u);
            serval_packet_t pkt{};
            (void)serval_decoder_peek_recovered(dec, &pkt);
            uint8_t out[128]{};
            (void)serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt);
            (void)serval_decoder_flush(dec);
        }
        serval_decoder_destroy(dec);
        std::free(dbuf);
    }
    return 0;
}
