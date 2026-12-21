// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Stateful libFuzzer harness for Unified Serval Streaming Codec (General, Tiny, Priority).

#include "serval/serval.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 6u) return 0;

    serval_stream_params_t params;
    serval_stream_params_default(&params);
    const uint8_t mode_sel = data[0] % 4u;
    const bool is_pri = (mode_sel >= 2u);
    if (mode_sel == 0u) {
        params.window_packets = 64u + static_cast<uint32_t>(data[1] & 63u);
        params.max_packet_bytes = 68u + static_cast<uint32_t>(data[2]);
        params.mode = SERVAL_MODE_GENERAL;
        params.framing = (data[3] & 1u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
    } else if (mode_sel == 1u) {
        params.window_packets = 1u + static_cast<uint32_t>(data[1] & 127u);
        params.max_packet_bytes = 1u + static_cast<uint32_t>(data[2] & 63u);
        params.mode = SERVAL_MODE_TINY;
        params.framing = (data[3] & 1u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
    } else {
        params.window_packets = 16u + static_cast<uint32_t>(data[1] % 240u);
        params.max_packet_bytes = 16u + static_cast<uint32_t>(data[2]);
        params.mode = (mode_sel == 2u) ? SERVAL_MODE_PRIORITY : SERVAL_MODE_PRIORITY_16;
        params.framing = (data[3] & 1u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
    }

    serval_plan_t plan{};
    if (serval_plan(&params, nullptr, &plan) != SERVAL_OK) {
        return 0;
    }

    void* ebuf = nullptr;
    void* dbuf = nullptr;
    if (posix_memalign(&ebuf, 64u, plan.encoder_workspace_bytes) != 0 ||
        posix_memalign(&dbuf, 64u, plan.decoder_workspace_bytes) != 0) {
        std::free(ebuf);
        std::free(dbuf);
        return 0;
    }

    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    if (serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK &&
        serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK) {
        std::vector<uint8_t> wire(plan.max_repair_bytes);
        std::vector<uint8_t> pop_buf(plan.max_packet_bytes);
        size_t pos = 4u;

        while (pos < size) {
            const uint8_t op = data[pos++] % 6u;
            if (op == 0u && pos < size) {
                const size_t plen = (plan.framing == SERVAL_FIXED_SIZE)
                                        ? plan.max_packet_bytes
                                        : (static_cast<size_t>(data[pos++]) % (plan.max_packet_bytes + 1u));
                std::vector<uint8_t> src(plen, static_cast<uint8_t>(pos));
                const size_t copy_n = (pos < size) ? std::min(plen, size - pos) : 0u;
                if (copy_n > 0u) {
                    std::memcpy(src.data(), data + pos, copy_n);
                    pos += copy_n;
                }
                const serval_priority_t pr = is_pri
                                                 ? static_cast<serval_priority_t>(pos % 3u)
                                                 : static_cast<serval_priority_t>(SERVAL_HIGH);
                uint64_t seq = 0u;
                if (serval_encoder_add_source(enc, plen ? src.data() : nullptr, plen, pr, &seq) == SERVAL_OK) {
                    if ((op + seq) & 1u) {
                        (void)serval_decoder_add_source(dec, seq, plen ? src.data() : nullptr, plen, pr);
                    }
                }
            } else if (op == 1u && pos < size) {
                const uint32_t scope = is_pri
                                           ? (data[pos++] % 5u)
                                           : ((data[pos++] & 1u) ? static_cast<uint32_t>(SERVAL_TAIL) : static_cast<uint32_t>(SERVAL_NORMAL));
                const serval_request_t req{scope, 0u, 0u};
                serval_frame_t fr{};
                if (serval_encoder_emit_repair(enc, &req, wire.data(), wire.size(), &fr) == SERVAL_OK) {
                    if (pos < size && (data[pos++] & 3u) == 0u && fr.bytes > 0u) {
                        wire[data[pos % size] % fr.bytes] ^= 0x55u;
                    }
                    (void)serval_decoder_add_repair(dec, wire.data(), fr.bytes);
                }
            } else if (op == 2u && pos + 1u <= size) {
                const size_t rlen = std::min(size - pos, plan.max_repair_bytes);
                (void)serval_decoder_add_repair(dec, data + pos, rlen);
                pos += rlen;
            } else if (op == 3u) {
                serval_packet_t pkt{};
                (void)serval_decoder_peek_recovered(dec, &pkt);
                (void)serval_decoder_pop_recovered(dec, pop_buf.data(), pop_buf.size(), &pkt);
            } else if (op == 4u) {
                (void)serval_decoder_flush(dec);
            } else {
                serval_stats_t st{};
                (void)serval_decoder_stats(dec, &st);
            }
        }
    }

    serval_encoder_destroy(enc);
    serval_decoder_destroy(dec);
    std::free(ebuf);
    std::free(dbuf);
    return 0;
}
