// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Stateful libFuzzer harness for Unified Serval Streaming Codec (General, Tiny, Priority).

#include "serval/serval.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 6u) return 0;

    serval_options_t opts;
    serval_options_default(&opts);
    const uint8_t mode = data[0] % 3u;
    if (mode == 0u) {
        opts.window_packets = 64u + static_cast<uint32_t>(data[1] & 63u);
        opts.max_packet_bytes = 68u + static_cast<uint32_t>(data[2]);
        opts.fixed_size = data[3] & 1u;
    } else if (mode == 1u) {
        opts.window_packets = 1u + static_cast<uint32_t>(data[1] & 127u);
        opts.max_packet_bytes = 1u + static_cast<uint32_t>(data[2] & 63u);
        opts.fixed_size = data[3] & 1u;
    } else {
        opts.window_packets = 16u + static_cast<uint32_t>(data[1] % 240u);
        opts.max_packet_bytes = 16u + static_cast<uint32_t>(data[2]);
        opts.enable_priority = 1u;
        opts.fixed_size = data[3] & 1u;
    }

    size_t ews = 0u, dws = 0u, max_rep = 0u;
    if (serval_encoder_workspace_bytes(&opts, &ews) != SERVAL_OK ||
        serval_decoder_workspace_bytes(&opts, &dws) != SERVAL_OK ||
        serval_repair_max_bytes(&opts, &max_rep) != SERVAL_OK) {
        return 0;
    }

    void* ebuf = nullptr;
    void* dbuf = nullptr;
    if (posix_memalign(&ebuf, 64u, ews) != 0 || posix_memalign(&dbuf, 64u, dws) != 0) {
        std::free(ebuf);
        std::free(dbuf);
        return 0;
    }

    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    if (serval_encoder_create(&opts, ebuf, ews, &enc) == SERVAL_OK &&
        serval_decoder_create(&opts, dbuf, dws, &dec) == SERVAL_OK) {
        std::vector<uint8_t> wire(max_rep);
        std::vector<uint8_t> pop_buf(opts.max_packet_bytes);
        uint64_t next_seq = 0u;
        size_t pos = 4u;

        while (pos < size) {
            const uint8_t op = data[pos++] % 6u;
            if (op == 0u && pos < size) {
                const size_t plen = opts.fixed_size
                                        ? opts.max_packet_bytes
                                        : (static_cast<size_t>(data[pos++]) % (opts.max_packet_bytes + 1u));
                std::vector<uint8_t> src(plen, static_cast<uint8_t>(next_seq));
                const size_t copy_n = (pos < size) ? std::min(plen, size - pos) : 0u;
                if (copy_n > 0u) {
                    std::memcpy(src.data(), data + pos, copy_n);
                    pos += copy_n;
                }
                const serval_priority_t pr = opts.enable_priority
                                                 ? static_cast<serval_priority_t>(next_seq % 3u)
                                                 : static_cast<serval_priority_t>(SERVAL_HIGH);
                (void)serval_encoder_add_source(enc, next_seq, pr, plen ? src.data() : nullptr, plen);
                if ((op + next_seq) & 1u) {
                    (void)serval_decoder_add_source(dec, next_seq, pr, plen ? src.data() : nullptr, plen);
                }
                ++next_seq;
            } else if (op == 1u && pos < size) {
                const uint32_t scope = opts.enable_priority
                                           ? (data[pos++] % 5u)
                                           : ((data[pos++] & 1u) ? static_cast<uint32_t>(SERVAL_TAIL) : static_cast<uint32_t>(SERVAL_NORMAL));
                serval_frame_t fr{};
                if (serval_encoder_emit_repair(enc, serval_request_t{scope, 0u, 0u}, wire.data(), wire.size(), &fr) == SERVAL_OK) {
                    if (pos < size && (data[pos++] & 3u) == 0u && fr.bytes > 0u) {
                        wire[data[pos % size] % fr.bytes] ^= 0x55u;
                    }
                    (void)serval_decoder_add_repair(dec, fr.end, wire.data(), fr.bytes);
                }
            } else if (op == 2u && pos + 2u <= size) {
                const uint64_t f_end = static_cast<uint64_t>(data[pos++]) + 1u;
                const size_t rlen = std::min(size - pos, max_rep);
                (void)serval_decoder_add_repair(dec, f_end, data + pos, rlen);
                pos += rlen;
            } else if (op == 3u) {
                serval_packet_t pkt{};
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
