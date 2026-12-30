// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// LibFuzzer adversarial state-machine harness across all 6 SERVAL_1.0 modes (Auto, General,
// Tiny, Priority, Priority-8, Priority-16), custom decoder limits, on_recovered callbacks,
// scatter-gather repair batches, UEP custom span/max_source_bytes requests, wire tampering,
// out-of-order/duplicate/expired source packets, and mid-stream epoch resets.

#include "serval/serval.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void stream_cb_noop(void* ctx, serval_packet_t pkt, const uint8_t* payload) noexcept {
    auto* count = static_cast<uint32_t*>(ctx);
    if (count != nullptr) ++(*count);
    (void)pkt;
    (void)payload;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 12u) return 0;

    static constexpr uint32_t kWinChoices[8] = {1u, 16u, 32u, 64u, 100u, 128u, 176u, 256u};
    static constexpr uint32_t kPktChoices[8] = {1u, 16u, 63u, 64u, 65u, 128u, 256u, 512u};

    serval_stream_params_t params;
    serval_decoder_limits_t lim;
    serval_plan_t plan;
    serval_stream_params_default(&params);
    serval_decoder_limits_default(&lim);

    params.epoch = static_cast<uint64_t>(data[0]) | (static_cast<uint64_t>(data[1]) << 8u);
    params.mode = static_cast<uint32_t>(data[2] % 6u);
    params.framing = (data[3] & 1u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
    params.window_packets = kWinChoices[(data[3] >> 1u) & 7u];
    params.max_packet_bytes = kPktChoices[(data[3] >> 4u) & 7u];
    for (size_t i = 0u; i < 32u && (4u + i) < size; ++i) {
        params.code_seed[i] = data[4u + i];
    }

    uint32_t cb_count = 0u;
    const bool use_cb = (data[4] & 1u) != 0u;
    if ((data[4] & 2u) != 0u) {
        lim.max_active_erasures = 1u + (data[5] % 32u);
        lim.reorder_packets = (data[6] == 255u) ? SERVAL_NONE : (data[6] % 33u);
        lim.pending_repairs = (data[7] == 255u) ? SERVAL_NONE : (data[7] % 17u);
    }
    if (use_cb) {
        lim.on_recovered = &stream_cb_noop;
        lim.user_context = &cb_count;
    }

    if (serval_plan(&params, &lim, &plan) != SERVAL_OK) {
        return 0;
    }
    const bool is_pri =
        (plan.resolved_mode == SERVAL_MODE_PRIORITY_8 || plan.resolved_mode == SERVAL_MODE_PRIORITY_16);

    void* ebuf = nullptr;
    void* dbuf = nullptr;
    if (posix_memalign(&ebuf, 64u, plan.encoder_workspace_bytes) != 0) return 0;
    if (posix_memalign(&dbuf, 64u, plan.decoder_workspace_bytes) != 0) {
        std::free(ebuf);
        return 0;
    }

    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    if (serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK &&
        serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK) {
        std::vector<uint8_t> wire(plan.max_repair_bytes);
        std::vector<uint8_t> pop_buf(plan.max_packet_bytes);
        std::vector<uint8_t> batch_slab(8u * plan.max_repair_bytes);
        uint64_t next_enc_seq = 0u;
        size_t pos = 8u;

        while (pos < size) {
            const uint8_t op = data[pos++] & 7u;
            if (op == 0u && pos < size) {
                const uint8_t hdr = data[pos++];
                const size_t raw_len = (plan.framing == SERVAL_FIXED_SIZE)
                                           ? plan.max_packet_bytes
                                           : (static_cast<size_t>(hdr) % (plan.max_packet_bytes + 1u));
                const size_t avail = std::min(raw_len, size - pos);
                std::vector<uint8_t> src(raw_len, static_cast<uint8_t>(hdr ^ 0xA5u));
                if (avail > 0u) {
                    std::memcpy(src.data(), data + pos, avail);
                }
                pos += avail;
                const uint32_t pri = is_pri ? (hdr % 3u) : SERVAL_HIGH;
                uint64_t seq = 0u;
                if (serval_encoder_add_source(enc, src.data(), src.size(), pri, &seq) == SERVAL_OK) {
                    next_enc_seq = seq + 1u;
                    if ((hdr & 0x80u) != 0u) {
                        (void)serval_decoder_add_source(dec, seq, src.data(), src.size(), pri);
                        if ((hdr & 0x40u) != 0u && !src.empty()) {
                            // Duplicate or conflicting replay on same seq!
                            if ((hdr & 0x20u) != 0u) src[0] ^= 0x01u;
                            (void)serval_decoder_add_source(dec, seq, src.data(), src.size(), pri);
                        }
                    }
                }
            } else if (op == 1u && pos < size) {
                const uint8_t ctl = data[pos++];
                const uint32_t scope = is_pri
                                           ? (ctl % 5u)
                                           : ((ctl & 1u) ? static_cast<uint32_t>(SERVAL_TAIL)
                                                         : static_cast<uint32_t>(SERVAL_NORMAL));
                const uint32_t span = (is_pri && (ctl & 0x20u) != 0u && pos < size) ? data[pos++] : 0u;
                const uint32_t max_sb = (is_pri && (ctl & 0x40u) != 0u && pos < size)
                                            ? (static_cast<uint32_t>(data[pos++]) * 4u)
                                            : 0u;
                const serval_request_t req{scope, span, max_sb};
                serval_frame_t fr{};
                if (serval_encoder_emit_repair(enc, &req, wire.data(), wire.size(), &fr) == SERVAL_OK) {
                    size_t wbytes = fr.bytes;
                    if ((ctl & 0x18u) == 0x08u && wbytes > 0u && pos < size) {
                        wire[data[pos++] % wbytes] ^= 0x55u;
                    } else if ((ctl & 0x18u) == 0x10u && wbytes > 1u) {
                        wbytes -= 1u;  // truncated wire repair!
                    }
                    (void)serval_decoder_add_repair(dec, wire.data(), wbytes);
                }
            } else if (op == 2u && pos < size) {
                const size_t rlen = std::min(size - pos, plan.max_repair_bytes + 4u);
                (void)serval_decoder_add_repair(dec, data + pos, rlen);
                pos += std::min(rlen, size_t{24u});
            } else if (op == 3u) {
                serval_packet_t pkt{};
                (void)serval_decoder_peek_recovered(dec, &pkt);
                if (!use_cb) {
                    (void)serval_decoder_pop_recovered(dec, pop_buf.data(), pop_buf.size(), &pkt);
                }
            } else if (op == 4u && pos < size) {
                const uint32_t bcnt = 1u + (data[pos++] & 7u);
                serval_mut_span_t dsts[8]{};
                serval_frame_t frs[8]{};
                for (uint32_t i = 0u; i < bcnt; ++i) {
                    dsts[i] = {batch_slab.data() + i * plan.max_repair_bytes, plan.max_repair_bytes};
                }
                size_t emitted = 0u;
                if (serval_encoder_emit_repair_batch(enc, nullptr, dsts, bcnt, frs, &emitted) == SERVAL_OK &&
                    emitted > 0u) {
                    if (pos < size && (data[pos] & 3u) == 0u) {
                        const uint32_t ci = data[pos++] % static_cast<uint32_t>(emitted);
                        if (frs[ci].bytes > 0u) {
                            dsts[ci].data[ci % frs[ci].bytes] ^= 0xFFu;
                        }
                    }
                    serval_span_t reps[8]{};
                    for (size_t i = 0u; i < emitted; ++i) {
                        reps[i] = {dsts[i].data, frs[i].bytes};
                    }
                    serval_status_t sts[8]{};
                    size_t consumed = 0u;
                    (void)serval_decoder_add_repair_batch(dec, reps, emitted, sts, &consumed);
                }
            } else if (op == 5u && pos < size) {
                // Out-of-order / forged-length / high-seq source injection
                const uint8_t ctl = data[pos++];
                const uint64_t forged_seq = (ctl & 1u) ? (next_enc_seq + (ctl >> 2u)) : (ctl >> 1u);
                const size_t slen = std::min<size_t>(ctl, pop_buf.size());
                (void)serval_decoder_add_source(dec, forged_seq, pop_buf.data(), slen, SERVAL_HIGH);
            } else if (op == 6u) {
                (void)serval_decoder_flush(dec);
                serval_stats_t st{};
                (void)serval_decoder_stats(dec, &st);
            } else if (pos < size) {
                const uint64_t new_ep = params.epoch + data[pos++];
                (void)serval_encoder_reset(enc, new_ep);
                (void)serval_decoder_reset(dec, new_ep);
                next_enc_seq = 0u;
            }
        }
    }

    serval_encoder_destroy(enc);
    serval_decoder_destroy(dec);
    std::free(ebuf);
    std::free(dbuf);
    return 0;
}
