// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// LibFuzzer harness for untrusted wire headers across General (8B R4/Cauchy, varlen/fixed/padded),
// Tiny (67B T32), Priority-8 (20B CRC-16 GF8/GF32), and Priority-16 (20B CRC-16 GF16), covering
// both unanchored and anchored decoders (including 8/16/32-bit wraparound horizons).

#include "serval/serval.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 3u) return 0;

    static constexpr uint64_t kAnchors[8] = {
        0ULL,
        127ULL,
        128ULL,
        255ULL,
        32767ULL,
        65535ULL,
        0xFFFFFFFDULL,
        0xFFFFFFFFFFFFFFFAULL,
    };

    const uint8_t ctrl0 = data[0];
    const uint8_t ctrl1 = data[1];
    const uint8_t* wire = data + 2u;
    const size_t wire_len = size - 2u;

    for (uint32_t m = 0u; m < 5u; ++m) {
        serval_stream_params_t params;
        serval_decoder_limits_t lim;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        serval_decoder_limits_default(&lim);
        params.epoch = (ctrl0 & 0x10u) ? (uint64_t(ctrl1) | (uint64_t(ctrl0) << 56u)) : 0ULL;

        if (m == 0u) {
            params.window_packets = (ctrl0 & 0x20u) ? 100u : 64u;  // Cauchy-only & R4
            params.max_packet_bytes = (ctrl0 & 0x40u) ? 65u : 128u;
            params.mode = SERVAL_MODE_GENERAL;
            params.framing = (ctrl0 & 1u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        } else if (m == 1u) {
            params.window_packets = (ctrl0 & 0x20u) ? 16u : 64u;
            params.max_packet_bytes = (ctrl0 & 0x40u) ? 17u : 64u;
            params.mode = SERVAL_MODE_TINY;
            params.framing = (ctrl0 & 2u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        } else if (m == 2u) {
            params.window_packets = (ctrl0 & 0x20u) ? 176u : 64u;
            params.max_packet_bytes = 128u;
            params.mode = SERVAL_MODE_PRIORITY_8;
            params.framing = (ctrl0 & 4u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        } else if (m == 3u) {
            params.window_packets = (ctrl0 & 0x20u) ? 256u : 64u;
            params.max_packet_bytes = 128u;
            params.mode = SERVAL_MODE_PRIORITY_16;
            params.framing = (ctrl0 & 8u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        } else {
            params.window_packets = 1u;
            params.max_packet_bytes = 1u;
            params.mode = SERVAL_MODE_GENERAL;
            params.framing = (ctrl0 & 1u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        }

        if (serval_plan(&params, &lim, &plan) != SERVAL_OK) continue;
        void* dbuf = nullptr;
        if (posix_memalign(&dbuf, 64u, plan.decoder_workspace_bytes) != 0) continue;
        serval_decoder_t* dec = nullptr;
        if (serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK) {
            // Optional anchor source near 8/16/32/64-bit wraparound boundaries
            if ((ctrl1 & 1u) != 0u) {
                uint8_t anchor_pay[128]{};
                const size_t alen = (plan.framing == SERVAL_FIXED_SIZE)
                                        ? plan.max_packet_bytes
                                        : std::min<size_t>(wire_len, plan.max_packet_bytes);
                if (alen > 0u && wire_len > 0u) {
                    std::memcpy(anchor_pay, wire, std::min(alen, wire_len));
                }
                const uint64_t aseq = kAnchors[(ctrl1 >> 1u) & 7u];
                (void)serval_decoder_add_source(dec, aseq, anchor_pay, alen, SERVAL_HIGH);
            }

            if ((ctrl1 & 0x10u) != 0u && wire_len >= 2u) {
                const size_t half = wire_len / 2u;
                const serval_span_t spans[2] = {
                    {wire, half},
                    {wire + half, wire_len - half},
                };
                serval_status_t sts[2]{};
                size_t consumed = 0u;
                (void)serval_decoder_add_repair_batch(dec, spans, 2u, sts, &consumed);
            } else {
                (void)serval_decoder_add_repair(dec, wire, wire_len);
            }

            serval_packet_t pkt{};
            (void)serval_decoder_peek_recovered(dec, &pkt);
            uint8_t out[128]{};
            (void)serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt);
            (void)serval_decoder_flush(dec);
            serval_stats_t stats{};
            (void)serval_decoder_stats(dec, &stats);
        }
        serval_decoder_destroy(dec);
        std::free(dbuf);
    }
    return 0;
}
