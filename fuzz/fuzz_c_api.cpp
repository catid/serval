// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// LibFuzzer harness for serval_plan, extreme window/payload/limits boundaries, C++20 RAII wrappers,
// on_recovered callback reentrancy, and count >= 32 Schechter Cauchy batch recovery/corruption.

#include "serval/serval.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct FuzzCbCtx {
    serval_decoder_t* raw_dec = nullptr;
    uint32_t delivered = 0u;
    uint8_t action = 0u;
};

void fuzz_on_recovered(void* user_ctx, serval_packet_t pkt, const uint8_t* payload) noexcept {
    auto* ctx = static_cast<FuzzCbCtx*>(user_ctx);
    if (ctx == nullptr) return;
    ++ctx->delivered;
    (void)pkt;
    (void)payload;
    if (ctx->raw_dec == nullptr) return;

    // Exercise read-only const queries vs forbidden reentrant mutators inside callback!
    serval_stats_t st{};
    (void)serval_decoder_stats(ctx->raw_dec, &st);
    serval_packet_t peek_pkt{};
    (void)serval_decoder_peek_recovered(ctx->raw_dec, &peek_pkt);

    const uint8_t act = static_cast<uint8_t>((ctx->action + ctx->delivered) & 7u);
    if (act == 1u) {
        uint8_t dummy[8]{};
        (void)serval_decoder_add_source(ctx->raw_dec, 0u, dummy, sizeof(dummy), SERVAL_HIGH);
        (void)serval_decoder_add_repair(ctx->raw_dec, dummy, sizeof(dummy));
        (void)serval_decoder_flush(ctx->raw_dec);
        (void)serval_decoder_reset(ctx->raw_dec, 1u);
    } else if (act == 2u) {
        const serval_span_t sp{reinterpret_cast<const uint8_t*>(&st), 1u};
        serval_status_t out_st = SERVAL_OK;
        size_t cons = 99u;
        (void)serval_decoder_add_repair_batch(ctx->raw_dec, &sp, 1u, &out_st, &cons);
    } else if (act == 7u && ctx->delivered >= 2u) {
        serval_decoder_t* victim = ctx->raw_dec;
        ctx->raw_dec = nullptr;
        serval_decoder_destroy(victim);
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < sizeof(serval_stream_params_t) + 12u) return 0;

    static constexpr uint32_t kExtremeW[16] = {
        0u, 1u, 15u, 16u, 32u, 63u, 64u, 100u,
        128u, 176u, 177u, 224u, 256u, 1024u, 16384u, 16385u,
    };
    static constexpr uint32_t kExtremeS[16] = {
        0u, 1u, 16u, 63u, 64u, 65u, 128u, 512u,
        1204u, 1408u, 4096u, 16383u, 16384u, 65535u, 65536u, 65537u,
    };

    serval_stream_params_t params{};
    std::memcpy(&params, data, sizeof(params));
    const uint8_t* tail = data + sizeof(params);
    if ((tail[8] & 1u) != 0u) {
        params.window_packets = kExtremeW[tail[9] & 15u];
    } else {
        params.window_packets %= 512u;
    }
    if ((tail[8] & 2u) != 0u) {
        params.max_packet_bytes = kExtremeS[(tail[9] >> 4u) & 15u];
    } else {
        params.max_packet_bytes %= 2048u;
    }
    if ((tail[8] & 4u) == 0u) {
        params.mode %= 7u;
        params.framing %= 3u;
    }

    serval_decoder_limits_t lim{};
    serval_decoder_limits_default(&lim);
    lim.max_active_erasures = (tail[0] == 255u) ? SERVAL_NONE : (static_cast<uint32_t>(tail[0]) % 130u);
    lim.reorder_packets = (tail[2] == 255u) ? SERVAL_NONE : (static_cast<uint32_t>(tail[2]) % 130u);
    lim.pending_repairs = (tail[4] == 255u) ? SERVAL_NONE : (static_cast<uint32_t>(tail[4]) % 70u);
    lim.isa = static_cast<uint32_t>(tail[6] % 11u);

    serval_plan_t plan{};
    if (serval::make_plan(params, plan, &lim) != SERVAL_OK) {
        return 0;
    }
    // Cap fuzz allocation footprint while still validating plan math for giant W=16384 / S=65536!
    if (plan.encoder_workspace_bytes > (16u << 20u) ||
        plan.decoder_workspace_bytes > (16u << 20u) ||
        plan.max_repair_bytes > 8192u) {
        return 0;
    }

    const size_t rem = size - (sizeof(serval_stream_params_t) + 12u);
    const uint8_t* body = data + sizeof(serval_stream_params_t) + 12u;

    // Path A: Exercise count >= 32 Schechter Cauchy batch fastpath & corruption handling on General!
    if ((tail[10] & 3u) == 0u &&
        plan.resolved_mode == SERVAL_MODE_GENERAL &&
        plan.window_packets >= 36u &&
        plan.max_active_erasures >= 34u &&
        plan.max_packet_bytes <= 256u) {
        FuzzCbCtx cb_ctx{};
        cb_ctx.action = tail[11];
        const bool use_cb = (tail[10] & 4u) != 0u;
        if (use_cb) {
            lim.on_recovered = &fuzz_on_recovered;
            lim.user_context = &cb_ctx;
            if (serval::make_plan(params, plan, &lim) != SERVAL_OK) return 0;
        }

        void* ebuf = nullptr;
        void* dbuf = nullptr;
        if (posix_memalign(&ebuf, 64u, plan.encoder_workspace_bytes) != 0) return 0;
        if (posix_memalign(&dbuf, 64u, plan.decoder_workspace_bytes) != 0) {
            std::free(ebuf);
            return 0;
        }
        serval_encoder_t* cenc = nullptr;
        serval_decoder_t* cdec = nullptr;
        if (serval_encoder_create(&params, lim.isa, ebuf, plan.encoder_workspace_bytes, &cenc) == SERVAL_OK &&
            serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &cdec) == SERVAL_OK) {
            cb_ctx.raw_dec = cdec;
            constexpr uint32_t kTotal = 36u;
            constexpr uint32_t kErase = 32u;
            for (uint32_t s = 0u; s < kTotal; ++s) {
                const size_t plen = (plan.framing == SERVAL_FIXED_SIZE)
                                        ? plan.max_packet_bytes
                                        : ((s + (rem > 0u ? body[s % rem] : 0u)) % (plan.max_packet_bytes + 1u));
                std::vector<uint8_t> spkt(plen, static_cast<uint8_t>(0x30u + s));
                (void)serval_encoder_add_source(cenc, spkt.data(), spkt.size(), SERVAL_HIGH, nullptr);
                if (s >= kErase) {
                    (void)serval_decoder_add_source(cdec, s, spkt.data(), spkt.size(), SERVAL_HIGH);
                }
            }
            std::vector<uint8_t> slab(kErase * plan.max_repair_bytes);
            serval_mut_span_t mdsts[kErase]{};
            serval_frame_t mframes[kErase]{};
            for (uint32_t i = 0u; i < kErase; ++i) {
                mdsts[i] = {slab.data() + i * plan.max_repair_bytes, plan.max_repair_bytes};
            }
            const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
            size_t emitted = 0u;
            if (serval_encoder_emit_repair_batch(cenc, &tail_req, mdsts, kErase, mframes, &emitted) == SERVAL_OK &&
                emitted == kErase) {
                // Corrupt header or payload on fuzz-selected batch entries to test Cauchy batch fallback!
                if ((tail[10] & 8u) != 0u && rem >= 2u) {
                    const uint32_t idx = body[0] % kErase;
                    const size_t bpos = body[1] % mframes[idx].bytes;
                    mdsts[idx].data[bpos] ^= static_cast<uint8_t>(0x01u | tail[11]);
                }
                serval_span_t rspans[kErase]{};
                for (uint32_t i = 0u; i < kErase; ++i) {
                    rspans[i] = {mdsts[i].data, mframes[i].bytes};
                }
                serval_status_t rsts[kErase]{};
                size_t consumed = 0u;
                (void)serval_decoder_add_repair_batch(cdec, rspans, kErase, rsts, &consumed);
                if (cb_ctx.raw_dec != nullptr && !use_cb) {
                    std::vector<uint8_t> out(plan.max_packet_bytes);
                    serval_packet_t pkt{};
                    while (serval_decoder_pop_recovered(cdec, out.data(), out.size(), &pkt) == SERVAL_OK) {}
                }
            }
        }
        if (cb_ctx.raw_dec != nullptr) {
            serval_decoder_destroy(cb_ctx.raw_dec);
        } else if (!use_cb && cdec != nullptr) {
            serval_decoder_destroy(cdec);
        }
        serval_encoder_destroy(cenc);
        std::free(dbuf);
        std::free(ebuf);
        return 0;
    }

    // Path B: C++20 RAII Encoder + Decoder (with optional callback & reset)
    serval::Encoder enc(params, lim.isa);
    serval::Decoder dec;
    struct CppFuzzCb {
        serval::Decoder* dec_ptr = nullptr;
        uint32_t cnt = 0u;
    } cpp_cb{&dec, 0u};
    if ((tail[10] & 16u) != 0u) {
        lim.user_context = &cpp_cb;
        lim.on_recovered = [](void* ctx, serval_packet_t, const uint8_t*) noexcept {
            auto* c = static_cast<CppFuzzCb*>(ctx);
            ++c->cnt;
            size_t dummy_cons = 7u;
            (void)c->dec_ptr->add_repair_batch({}, dummy_cons);
        };
    }
    if (!enc || dec.init(params, &lim) != SERVAL_OK) return 0;

    const size_t plen = (plan.framing == SERVAL_FIXED_SIZE)
                            ? plan.max_packet_bytes
                            : std::min<size_t>(rem, plan.max_packet_bytes);
    std::vector<uint8_t> pkt(plen, 0x42u);
    if (rem > 0u && plen > 0u) {
        std::memcpy(pkt.data(), body, std::min(rem, plen));
    }
    const serval_priority_t pri =
        (plan.resolved_mode == SERVAL_MODE_PRIORITY_8 || plan.resolved_mode == SERVAL_MODE_PRIORITY_16)
            ? static_cast<serval_priority_t>(tail[11] % 3u)
            : SERVAL_HIGH;
    (void)enc.add_source(pkt, pri);

    std::vector<uint8_t> r0(plan.max_repair_bytes), r1(plan.max_repair_bytes);
    const serval::MutSpan dsts[2] = {{r0.data(), r0.size()}, {r1.data(), r1.size()}};
    serval::Frame frames[2]{};
    size_t done = 0u;
    if (enc.emit_repair_batch(dsts, frames, done) == SERVAL_OK && done > 0u) {
        if ((tail[10] & 32u) != 0u && frames[0].bytes > 0u) {
            r0[tail[11] % frames[0].bytes] ^= 0x81u;
        }
        serval::Span reps[2] = {{r0.data(), frames[0].bytes}, {r1.data(), frames[1].bytes}};
        serval::Status sts[2]{};
        size_t ddone = 0u;
        (void)dec.add_repair_batch(
            std::span<const serval::Span>(reps, done),
            ddone,
            std::span<serval::Status>(sts, done));
        serval::Packet ppeek{};
        (void)dec.peek_recovered(ppeek);
        if ((tail[10] & 16u) == 0u) {
            std::vector<uint8_t> out(plan.max_packet_bytes);
            serval::Packet rpkt{};
            (void)dec.pop_recovered(out, rpkt);
        }
        (void)dec.flush();
    }
    if ((tail[10] & 64u) != 0u) {
        (void)enc.reset(params.epoch + 1u);
        (void)dec.reset(params.epoch + 1u);
    }
    return 0;
}
