// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Verifies include/serval/serval.h + include/serval/serval.hpp C++20 RAII surface:
//   - Zero exceptions, zero RTTI compatibility
//   - Move construction, move assignment, external workspace borrowing vs internal RAII arena
//   - General, Tiny, and Priority modes + scatter-gather batch APIs + 0-byte empty-span pop (S-7).

#include "serval/serval.hpp"
#include "serval/serval.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {

void test_cpp_raii_general_move_zero_byte_and_batch() {
    serval::StreamParams params{};
    params.window_packets = 128u;
    params.max_packet_bytes = 256u;
    params.framing = SERVAL_VARLEN;

    serval::Plan plan{};
    CHECK(serval::make_plan(params, plan) == SERVAL_OK);
    CHECK(plan.encoder_workspace_bytes > 0u && plan.decoder_workspace_bytes > 0u);
    CHECK(plan.max_repair_bytes == 268u);

    serval::Encoder enc1(params);
    CHECK(enc1.status() == SERVAL_OK && static_cast<bool>(enc1));
    serval::Decoder dec1(params);
    CHECK(dec1.status() == SERVAL_OK && static_cast<bool>(dec1));

    serval::Encoder enc = std::move(enc1);
    CHECK(!enc1 && static_cast<bool>(enc));
    serval::Decoder dec;
    dec = std::move(dec1);
    CHECK(!dec1 && static_cast<bool>(dec));

    for (uint32_t i = 0u; i < 16u; ++i) {
        const size_t len = (i == 3u) ? 0u : (17u + i * 7u);  // seq=3 is a 0-byte packet (S-7)!
        std::vector<uint8_t> payload(len);
        for (size_t b = 0u; b < payload.size(); ++b) {
            payload[b] = static_cast<uint8_t>((i * 37u + b * 13u) & 0xFFu);
        }
        uint64_t assigned = 0u;
        CHECK(enc.add_source(payload, SERVAL_HIGH, &assigned) == SERVAL_OK && assigned == i);
        if (i != 3u && i != 9u && i != 14u) {
            CHECK(dec.add_source(i, payload) == SERVAL_OK);
        }
    }

    std::vector<uint8_t> r0(plan.max_repair_bytes), r1(plan.max_repair_bytes), r2(plan.max_repair_bytes);
    const serval::MutSpan dst_spans[3] = {
        {r0.data(), r0.size()}, {r1.data(), r1.size()}, {r2.data(), r2.size()}
    };
    serval::Frame frames[3]{};
    size_t done = 0u;
    serval::Request req{SERVAL_TAIL, 0u, 0u};
    CHECK(enc.emit_repair_batch(dst_spans, frames, done, &req) == SERVAL_OK);
    CHECK(done == 3u);

    const serval::Span rx_spans[3] = {
        {r0.data(), frames[0].bytes}, {r1.data(), frames[1].bytes}, {r2.data(), frames[2].bytes}
    };
    size_t dec_done = 0u;
    CHECK(dec.add_repair_batch(rx_spans, dec_done) == SERVAL_OK);
    CHECK(dec_done == 3u);

    // S-7: Verify peek() and pop_recovered({}, pkt) on 0-byte packet seq=3 with empty std::span!
    const auto p0 = dec.peek();
    CHECK(p0.has_value() && p0->seq == 3u && p0->bytes == 0u);
    serval::Packet zpkt{};
    CHECK(dec.pop_recovered({}, zpkt) == SERVAL_OK);
    CHECK(zpkt.seq == 3u && zpkt.bytes == 0u);

    uint32_t popped_mask = (1u << 3u);
    for (;;) {
        uint8_t out[256]{};
        serval::Status pst = SERVAL_OK;
        const auto pkt = dec.pop(out, &pst);
        if (!pkt) {
            CHECK(pst == SERVAL_EMPTY);
            break;
        }
        const size_t exp_len = 17u + static_cast<size_t>(pkt->seq) * 7u;
        CHECK(pkt->bytes == exp_len);
        for (size_t b = 0u; b < exp_len; ++b) {
            CHECK(out[b] == static_cast<uint8_t>((pkt->seq * 37u + b * 13u) & 0xFFu));
        }
        popped_mask |= (1u << static_cast<uint32_t>(pkt->seq));
    }
    CHECK(popped_mask == ((1u << 3u) | (1u << 9u) | (1u << 14u)));

    serval::Stats stats{};
    CHECK(dec.stats(stats) == SERVAL_OK);
    CHECK(stats.recovered == 3u);
    const serval::Status fst = dec.flush();
    CHECK(fst == SERVAL_EMPTY || fst == SERVAL_OK);
}

void test_cpp_raii_priority_and_borrowed_workspace() {
    serval::StreamParams params{};
    params.window_packets = 64u;
    params.max_packet_bytes = 512u;
    params.mode = SERVAL_MODE_PRIORITY;

    serval::Plan plan{};
    CHECK(serval::make_plan(params, plan) == SERVAL_OK);

    auto alloc_a64 = [](size_t n) -> void* {
        const size_t sz = ((n == 0u ? 64u : n) + 63u) & ~size_t{63u};
#if defined(_WIN32)
        return _aligned_malloc(sz, 64u);
#else
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 64u, sz) != 0) return nullptr;
        return ptr;
#endif
    };
    auto free_a64 = [](void* ptr) {
        if (!ptr) return;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    };
    void* ebuf = alloc_a64(plan.encoder_workspace_bytes);
    void* dbuf = alloc_a64(plan.decoder_workspace_bytes);
    CHECK(ebuf != nullptr && dbuf != nullptr);

    {
        serval::Encoder enc(params, std::span<std::byte>(static_cast<std::byte*>(ebuf), plan.encoder_workspace_bytes));
        CHECK(enc.status() == SERVAL_OK && static_cast<bool>(enc));
        serval::Decoder dec(params, std::span<std::byte>(static_cast<std::byte*>(dbuf), plan.decoder_workspace_bytes));
        CHECK(dec.status() == SERVAL_OK && static_cast<bool>(dec));

        uint8_t hi[120]{}, lo[200]{};
        std::memset(hi, 0xA5, sizeof(hi));
        std::memset(lo, 0x5A, sizeof(lo));
        CHECK(enc.add_source(hi, SERVAL_HIGH) == SERVAL_OK);
        CHECK(enc.add_source(lo, SERVAL_LOW) == SERVAL_OK);

        std::vector<uint8_t> wire(plan.max_repair_bytes);
        serval::Request req{SERVAL_HIGH_ONLY, 0u, 0u};
        const auto frame = enc.try_emit_repair(wire, &req);
        CHECK(frame.has_value());
        CHECK(dec.add_repair({wire.data(), frame->bytes}) == SERVAL_OK);

        uint8_t out[512]{};
        serval::Packet pkt{};
        CHECK(dec.pop_recovered(out, pkt) == SERVAL_OK);
        CHECK(pkt.seq == 0u && pkt.bytes == sizeof(hi) && pkt.priority == SERVAL_HIGH);
        CHECK(std::memcmp(out, hi, sizeof(hi)) == 0);
    }

    free_a64(ebuf);
    free_a64(dbuf);
}

}  // namespace


void test_cpp_raii_reentrancy_self_move_and_zero_byte_priority() {
    // 1. Self-move, repeated peek_recovered, and 0-byte Priority metadata preservation
    {
        serval::StreamParams params{};
        params.window_packets = 32u;
        params.max_packet_bytes = 256u;
        params.mode = SERVAL_MODE_PRIORITY;

        serval::Encoder enc(params);
        serval::Decoder dec(params);
        CHECK(enc && dec);

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wself-move"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wself-move"
#endif
        enc = std::move(enc);
        dec = std::move(dec);
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
        CHECK(enc && dec);

        CHECK(enc.add_source(std::span<const uint8_t>{}, SERVAL_MED) == SERVAL_OK);
        uint8_t wire[512]{};
        const auto frame = enc.try_emit_repair(wire);
        CHECK(frame.has_value());
        CHECK(dec.add_repair({wire, frame->bytes}) == SERVAL_OK);

        const auto p1 = dec.peek();
        const auto p2 = dec.peek();
        CHECK(p1.has_value() && p2.has_value());
        CHECK(p1->seq == 0u && p1->bytes == 0u && p1->priority == SERVAL_MED);
        CHECK(p2->seq == p1->seq && p2->bytes == p1->bytes && p2->priority == p1->priority);

        const auto popped = dec.pop(std::span<uint8_t>{});
        CHECK(popped.has_value() && popped->seq == 0u && popped->bytes == 0u && popped->priority == SERVAL_MED);
        CHECK(!dec.peek().has_value());
    }

    // 2. bind_recovered_callback + reentrant add_repair/reset rejection + deferred Decoder::destroy()
    {
        serval::StreamParams params{};
        params.window_packets = 32u;
        params.max_packet_bytes = 128u;
        serval::Encoder enc(params);
        CHECK(enc);

        const uint8_t msg[16] = "reentrant-raii!";
        CHECK(enc.add_source(msg) == SERVAL_OK);
        uint8_t wire[256]{};
        const auto frame = enc.try_emit_repair(wire);
        CHECK(frame.has_value());

        struct ReentrantHandler {
            serval::Decoder* dec = nullptr;
            const uint8_t* wire_ptr = nullptr;
            size_t wire_len = 0u;
            uint32_t fired = 0u;
            serval::Status nested_repair = SERVAL_OK;
            serval::Status nested_reset = SERVAL_OK;

            void operator()(serval::Packet pkt, std::span<const uint8_t> payload) noexcept {
                ++fired;
                CHECK(pkt.seq == 0u && payload.size() == 16u);
                nested_repair = dec->add_repair({wire_ptr, wire_len});
                nested_reset = dec->reset(99u);
                dec->destroy();
            }
        } handler;

        serval::DecoderLimits lim{};
        serval::bind_recovered_callback(lim, handler);
        serval::Decoder dec(params, lim);
        CHECK(dec);
        handler.dec = &dec;
        handler.wire_ptr = wire;
        handler.wire_len = frame->bytes;

        CHECK(dec.add_repair({wire, frame->bytes}) == SERVAL_INVALID);
        CHECK(handler.fired == 1u);
        CHECK(handler.nested_repair == SERVAL_INVALID);
        CHECK(handler.nested_reset == SERVAL_INVALID);
        CHECK(!static_cast<bool>(dec));

        // 2b. R2-P0-3a: Direct C serval_decoder_add_repair(dec.raw(), ...) bypassing Decoder::add_repair,
        //     calling dec.destroy() inside callback AND reading payload after dec.destroy()!
        struct DirectRawDestroyHandler {
            serval::Decoder* dec = nullptr;
            uint32_t fired = 0u;
            uint8_t first_byte_after_destroy = 0u;
            void operator()(serval::Packet pkt, std::span<const uint8_t> payload) noexcept {
                ++fired;
                CHECK(pkt.seq == 0u && payload.size() == 16u);
                dec->destroy();
                first_byte_after_destroy = payload[0];
            }
        } raw_handler;
        serval::DecoderLimits lim_raw{};
        serval::bind_recovered_callback(lim_raw, raw_handler);
        serval::Decoder dec_raw(params, lim_raw);
        CHECK(dec_raw);
        raw_handler.dec = &dec_raw;
        CHECK(serval_decoder_add_repair(dec_raw.raw(), wire, frame->bytes) == SERVAL_INVALID);
        CHECK(raw_handler.fired == 1u && raw_handler.first_byte_after_destroy == static_cast<uint8_t>('r'));
        CHECK(!static_cast<bool>(dec_raw));

        // 2c. R2-P0-3b: Actual ~Decoder() + ~AlignedArena() destruction (std::optional<Decoder>::reset())
        //     inside on_recovered, via BOTH direct C raw() and C++ add_repair()!
        for (int via_cpp = 0; via_cpp < 2; ++via_cpp) {
            std::optional<serval::Decoder> opt_dec;
            uint32_t opt_fired = 0u;
            uint8_t opt_byte = 0u;
            auto opt_cb = [&](serval::Packet pkt, std::span<const uint8_t> payload) noexcept {
                ++opt_fired;
                CHECK(pkt.seq == 0u && payload.size() == 16u);
                opt_dec.reset();
                opt_byte = payload[1];
            };
            serval::DecoderLimits lim_opt{};
            serval::bind_recovered_callback(lim_opt, opt_cb);
            opt_dec.emplace(params, lim_opt);
            CHECK(opt_dec.has_value() && static_cast<bool>(*opt_dec));
            const serval::Status ost = via_cpp
                ? opt_dec->add_repair({wire, frame->bytes})
                : serval_decoder_add_repair(opt_dec->raw(), wire, frame->bytes);
            CHECK(ost == SERVAL_INVALID);
            CHECK(!opt_dec.has_value());
            CHECK(opt_fired == 1u && opt_byte == static_cast<uint8_t>('e'));
        }

        // 2d. R2-A3 P1-1 & P1-2: const lambda, overloaded lvalue-noexcept functor, lvalue function-pointer,
        struct OverloadedLvalueCb {
            uint32_t hits = 0u;
            void operator()(serval::Packet&, const std::span<const uint8_t>&) noexcept { ++hits; }
            void operator()(serval::Packet&&, std::span<const uint8_t>&&) { ++hits; }
        } ov_cb;
        serval::DecoderLimits lim_ov{};
        serval::bind_recovered_callback(lim_ov, ov_cb);
        {
            serval::Decoder d_ov(params, lim_ov);
            CHECK(d_ov.add_repair({wire, frame->bytes}) == SERVAL_OK && ov_cb.hits == 1u);
        }
        // Also test const lambda, lvalue function-pointer,
        //     and compile-time free function bind_recovered_callback<&fn>!
        static uint32_t g_free_hits = 0u;
        struct FreeCbHolder {
            static void on_pkt(serval::Packet pkt, std::span<const uint8_t> sp) noexcept {
                if (pkt.seq == 0u && sp.size() == 16u) {
                    ++g_free_hits;
                }
            }
        };
        uint32_t const_hits = 0u;
        const auto const_lambda = [&const_hits](serval::Packet pkt, std::span<const uint8_t> sp) noexcept {
            if (pkt.seq == 0u && sp.size() == 16u) {
                ++const_hits;
            }
        };
        serval::DecoderLimits lim_const{};
        serval::bind_recovered_callback(lim_const, const_lambda);
        {
            serval::Decoder d_const(params, lim_const);
            CHECK(d_const.add_repair({wire, frame->bytes}) == SERVAL_OK && const_hits == 1u);
        }
        auto fn_ptr_obj = &FreeCbHolder::on_pkt;
        serval::DecoderLimits lim_fp{};
        serval::bind_recovered_callback(lim_fp, fn_ptr_obj);
        {
            serval::Decoder d_fp(params, lim_fp);
            CHECK(d_fp.add_repair({wire, frame->bytes}) == SERVAL_OK && g_free_hits == 1u);
        }
        serval::DecoderLimits lim_nttp{};
        serval::bind_recovered_callback<&FreeCbHolder::on_pkt>(lim_nttp);
        {
            serval::Decoder d_nttp(params, lim_nttp);
            CHECK(d_nttp.add_repair({wire, frame->bytes}) == SERVAL_OK && g_free_hits == 2u);
        }

        // 2e. R2-A3 P1-3: C++ undersized out_frames / out_statuses with aliased progress reference -> ZERO mutation!
        serval::MutSpan msp[2] = {{wire, sizeof(wire)}, {wire, sizeof(wire)}};
        const size_t saved_m0 = msp[0].bytes;
        serval::Frame short_fr[1]{};
        CHECK(enc.emit_repair_batch(msp, short_fr, *reinterpret_cast<size_t*>(&msp[0].bytes)) == SERVAL_INVALID);
        CHECK(msp[0].bytes == saved_m0);

        serval::Decoder d_batch(params);
        serval::Span rsp[2] = {{wire, frame->bytes}, {wire, frame->bytes}};
        const size_t saved_r0 = rsp[0].bytes;
        serval::Status short_st[1]{};
        CHECK(d_batch.add_repair_batch(rsp, *reinterpret_cast<size_t*>(&rsp[0].bytes), short_st) == SERVAL_INVALID);
        CHECK(rsp[0].bytes == saved_r0);
    }
}

void test_r4_borrowed_decoder_reentrancy_and_self_destroy() {
    struct AlignedDel {
        void operator()(std::byte* p) const noexcept {
            ::operator delete(p, std::align_val_t{SERVAL_ALIGNMENT_BYTES});
        }
    };
    auto make_aligned_ws = [](size_t bytes) {
        return std::unique_ptr<std::byte[], AlignedDel>(
            static_cast<std::byte*>(::operator new(bytes, std::align_val_t{SERVAL_ALIGNMENT_BYTES})));
    };
    serval::StreamParams params = serval::default_stream_params();
    params.window_packets = 32u;
    params.max_packet_bytes = 128u;
    serval::Encoder enc(params);
    CHECK(enc);
    const uint8_t msg[16] = "borrow-reentry!";
    CHECK(enc.add_source(msg) == SERVAL_OK);
    uint8_t wire[256]{};
    auto frame = enc.try_emit_repair(wire);
    CHECK(frame.has_value());

    serval::Plan plan{};
    serval::DecoderLimits probe_lim{};
    probe_lim.on_recovered = [](void*, serval::Packet, const uint8_t*) noexcept {};
    CHECK(serval::make_plan(params, plan, &probe_lim) == SERVAL_OK);

    // 1. Borrowed Decoder reentrancy: destroy/init/move/reset/add_*/flush/undersized add_repair_batch all rejected!
    {
        auto ws_raw = make_aligned_ws(plan.decoder_workspace_bytes);
        std::span<std::byte> ws(ws_raw.get(), plan.decoder_workspace_bytes);
        serval::Decoder* dec_ptr = nullptr;
        uint32_t hits = 0u;
        auto cb = [&](serval::Packet pkt, std::span<const uint8_t> data) noexcept {
            ++hits;
            CHECK(pkt.seq == 0u && data.size() == sizeof(msg));
            CHECK(std::memcmp(data.data(), msg, sizeof(msg)) == 0);
            serval::Decoder& dec = *dec_ptr;
            serval::DecoderLimits inner_lim{};
            dec.destroy();
            CHECK(static_cast<bool>(dec));
            CHECK(dec.init(params, ws, &inner_lim) == SERVAL_INVALID);
            CHECK(dec.init(params, &inner_lim) == SERVAL_INVALID);
            serval::Decoder moved(std::move(dec));
            CHECK(!moved && static_cast<bool>(dec));
            serval::Decoder assign_dst;
            assign_dst = std::move(dec);
            CHECK(!assign_dst && static_cast<bool>(dec));
            CHECK(dec.reset() == SERVAL_INVALID);
            CHECK(dec.add_source(1u, msg) == SERVAL_INVALID);
            CHECK(dec.add_repair({wire, frame->bytes}) == SERVAL_INVALID);
            CHECK(dec.flush() == SERVAL_INVALID);
            serval::Span rsp[2] = {{wire, frame->bytes}, {wire, frame->bytes}};
            serval::Status short_st[1]{};
            size_t consumed = 99u;
            CHECK(dec.add_repair_batch(rsp, consumed, short_st) == SERVAL_INVALID);
            CHECK(consumed == 0u);
            // Payload buffer must remain intact after rejected destroy/reinit/move attempts!
            CHECK(std::memcmp(data.data(), msg, sizeof(msg)) == 0);
        };
        serval::DecoderLimits lim{};
        serval::bind_recovered_callback(lim, cb);
        // Nested scope guarantees `dec` is literally destroyed before bound callable `cb`.
        {
            serval::Decoder dec;
            dec_ptr = &dec;
            CHECK(dec.init(params, ws, &lim) == SERVAL_OK);
            CHECK(dec.add_repair({wire, frame->bytes}) == SERVAL_OK);
            CHECK(hits == 1u);
            // After callback returns, destroy and reinit must work again.
            CHECK(dec.init(params, ws, &lim) == SERVAL_OK);
            dec.destroy();
            CHECK(!static_cast<bool>(dec));
        }
    }

    // 1b. Borrowed Decoder reentrancy when invoked directly via C API `serval_decoder_add_repair(dec.raw(), ...)`:
    // bypasses C++ ActiveGuard yet must still reject destroy(); init()/move/undersized batch/reentrant C++ calls!
    {
        auto ws_raw = make_aligned_ws(plan.decoder_workspace_bytes);
        std::span<std::byte> ws(ws_raw.get(), plan.decoder_workspace_bytes);
        auto idle_ws_raw = make_aligned_ws(plan.decoder_workspace_bytes);
        std::span<std::byte> idle_ws(idle_ws_raw.get(), plan.decoder_workspace_bytes);
        serval::Decoder idle_dec(params, idle_ws);
        CHECK(idle_dec);
        serval::Decoder* dec_ptr = nullptr;
        uint32_t hits = 0u;
        auto cb = [&](serval::Packet pkt, std::span<const uint8_t> data) noexcept {
            ++hits;
            CHECK(pkt.seq == 0u && data.size() == sizeof(msg));
            CHECK(std::memcmp(data.data(), msg, sizeof(msg)) == 0);
            serval::Decoder& dec = *dec_ptr;
            serval::DecoderLimits inner_lim{};
            // Calling destroy() followed by init() during direct C raw() callback must NOT bypass the probe!
            dec.destroy();
            CHECK(static_cast<bool>(dec));
            CHECK(dec.init(params, ws, &inner_lim) == SERVAL_INVALID);
            CHECK(dec.init(params, &inner_lim) == SERVAL_INVALID);
            serval::Decoder moved(std::move(dec));
            CHECK(!moved && static_cast<bool>(dec));
            serval::Decoder assign_dst;
            assign_dst = std::move(dec);
            CHECK(!assign_dst && static_cast<bool>(dec));
            dec = std::move(idle_dec);
            CHECK(static_cast<bool>(dec) && static_cast<bool>(idle_dec));
            CHECK(dec.reset() == SERVAL_INVALID);
            CHECK(dec.add_source(1u, msg) == SERVAL_INVALID);
            CHECK(dec.add_repair({wire, frame->bytes}) == SERVAL_INVALID);
            CHECK(dec.flush() == SERVAL_INVALID);
            serval::Span rsp[2] = {{wire, frame->bytes}, {wire, frame->bytes}};
            serval::Status short_st[1]{};
            size_t consumed = 99u;
            CHECK(dec.add_repair_batch(rsp, consumed, short_st) == SERVAL_INVALID);
            CHECK(consumed == 0u);
            CHECK(std::memcmp(data.data(), msg, sizeof(msg)) == 0);
        };
        serval::DecoderLimits lim{};
        serval::bind_recovered_callback(lim, cb);
        {
            serval::Decoder dec;
            dec_ptr = &dec;
            CHECK(dec.init(params, ws, &lim) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec.raw(), wire, frame->bytes) == SERVAL_OK);
            CHECK(hits == 1u);
            CHECK(dec.init(params, ws, &lim) == SERVAL_OK);
            dec.destroy();
            CHECK(!static_cast<bool>(dec));
        }
    }

    // 2. Moving a borrowed Decoder BEFORE callback runs must remain completely valid (0 dangling pointers).
    {
        auto ws_raw = make_aligned_ws(plan.decoder_workspace_bytes);
        std::span<std::byte> ws(ws_raw.get(), plan.decoder_workspace_bytes);
        uint32_t hits = 0u;
        auto cb = [&](serval::Packet pkt, std::span<const uint8_t> data) noexcept {
            ++hits;
            CHECK(pkt.seq == 0u && data.size() == sizeof(msg));
            CHECK(std::memcmp(data.data(), msg, sizeof(msg)) == 0);
        };
        serval::DecoderLimits lim{};
        serval::bind_recovered_callback(lim, cb);
        serval::Decoder d1(params, ws, &lim);
        CHECK(d1);
        serval::Decoder d2(std::move(d1));
        CHECK(!d1 && d2);
        CHECK(d2.add_repair({wire, frame->bytes}) == SERVAL_OK);
        CHECK(hits == 1u);
    }

    // 3. Heap-allocated borrowed Decoder self-deleting inside its own callback (zero UAF under ASan!).
    {
        auto ws_raw = make_aligned_ws(plan.decoder_workspace_bytes);
        std::span<std::byte> ws(ws_raw.get(), plan.decoder_workspace_bytes);
        serval::Decoder* dyn_dec = nullptr;
        uint32_t hits = 0u;
        auto cb = [&](serval::Packet pkt, std::span<const uint8_t> data) noexcept {
            ++hits;
            CHECK(pkt.seq == 0u && data.size() == sizeof(msg));
            delete dyn_dec;
            dyn_dec = nullptr;
            // Borrowed caller workspace still holds cb_scratch safely until callback returns.
            CHECK(std::memcmp(data.data(), msg, sizeof(msg)) == 0);
        };
        serval::DecoderLimits lim{};
        serval::bind_recovered_callback(lim, cb);
        dyn_dec = new serval::Decoder(params, ws, &lim);
        CHECK(*dyn_dec);
        CHECK(dyn_dec->add_repair({wire, frame->bytes}) == SERVAL_INVALID);
        CHECK(hits == 1u && dyn_dec == nullptr);
    }
}

int main() {
    CHECK(serval::version() != nullptr && serval::version()[0] != 0);
    CHECK(serval::isa_supported(SERVAL_SCALAR));
    CHECK(serval::isa_supported(serval::active_isa()));
    CHECK(std::strcmp(serval::status_string(SERVAL_OK), "SERVAL_OK") == 0);

    test_cpp_raii_general_move_zero_byte_and_batch();
    test_cpp_raii_priority_and_borrowed_workspace();
    test_cpp_raii_reentrancy_self_move_and_zero_byte_priority();
    test_r4_borrowed_decoder_reentrancy_and_self_destroy();

    // TA-S22: Encoder::try_emit_repair and Decoder::pop reject out_status aliasing dst before mutating state!
    {
        serval::StreamParams params;
        params.mode = SERVAL_MODE_GENERAL;
        params.framing = SERVAL_FIXED_SIZE;
        params.window_packets = 64u;
        params.max_packet_bytes = 64u;

        serval::Encoder enc(params);
        serval::Decoder dec(params);
        CHECK(enc && dec);

        uint8_t src[64]{};
        for (size_t i = 0u; i < sizeof(src); ++i) src[i] = static_cast<uint8_t>(0x31u + i);
        CHECK(enc.add_source(src) == SERVAL_OK);

        alignas(serval::Status) uint8_t wire_buf[128]{};
        auto* aliased_enc_st = reinterpret_cast<serval::Status*>(wire_buf);
        CHECK(!enc.try_emit_repair(wire_buf, nullptr, aliased_enc_st).has_value());
        CHECK(*aliased_enc_st == SERVAL_INVALID);

        serval::Status clean_st = SERVAL_INVALID;
        auto fr = enc.try_emit_repair(wire_buf, nullptr, &clean_st);
        CHECK(fr.has_value() && clean_st == SERVAL_OK && fr->end == 1u && fr->bytes > 0u);

        CHECK(dec.add_repair({wire_buf, fr->bytes}) == SERVAL_OK);
        alignas(serval::Status) uint8_t pop_buf[64]{};
        auto* aliased_dec_st = reinterpret_cast<serval::Status*>(pop_buf + 16u);
        CHECK(!dec.pop(pop_buf, aliased_dec_st).has_value());
        CHECK(*aliased_dec_st == SERVAL_INVALID);

        auto pkt = dec.pop(pop_buf, &clean_st);
        CHECK(pkt.has_value() && clean_st == SERVAL_OK && pkt->seq == 0u && pkt->bytes == 64u);
        CHECK(std::memcmp(pop_buf, src, 64u) == 0);
    }

    std::printf("ALL HEADER & C++20 RAII TESTS PASSED!\n");
    return 0;
}
