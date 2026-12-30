// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Comprehensive Streaming End-to-End Verification for Unified Serval Codec:
//   1. Variable-length 4-byte LE32(len) protected framing across 0..65,536 B
//      (empty 0 B, all-zero, 0x01-ending, non-destructive SERVAL_SIZE peek & retry)
//   2. Tiny 67-byte mode: all lengths 0..64, logical W in {1,2,16,32,63,64,65,100,127,128},
//      W=129 automatic General fallback, W=128 full 128-packet blackout, 10,240-repair
//      continuous label renewal (> 40 endpoint-byte wraps!), and 6-hole GF(2) flag-nullspace regression!
//   3. Wide-blackout M2-DEC: W=1024, max_active_erasures=512 recovering 256, 257, 511, 512 bursts
//   4. Priority UEP: 3-tier HIGH/MED/LOW, scopes, span/max_source_bytes clipping, 32 frozen repairs
//      at W=128 crossing GF(2^8) -> GF(2^32) promotion, post-promotion reordered GF(2^8) ingestion,
//      native W=250 GF(2^32) UEP, and 16,383 B max payload
//   5. Reorder jitter J in {0,1,2,4,8,16,32,64}, repair-before-source, late systematic pivot,
//      deferred replay, late-join receivers, and idempotent flush().

#include "serval/serval.h"
#include "internal/v2_stream/m2_dec.hpp"
#include "internal/v2_stream/r4_stream.hpp"
#include "internal/v2_stream/t32_stream.hpp"
#include "internal/v2_stream/uep_stream.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
    } while (false)

namespace {


inline const serval_request_t* tmp_req(const serval_request_t& r) noexcept {
    return &r;
}

struct TestStreamSetup {
    uint64_t epoch = 0u;
    uint32_t window_packets = 128u;
    uint32_t max_packet_bytes = 1408u;
    uint32_t max_active_erasures = 0u;
    uint32_t reorder_packets = UINT32_MAX;
    uint32_t pending_repairs = UINT32_MAX;
    serval_isa_t isa = SERVAL_AUTO;
    uint32_t enable_priority = 0u;
    uint32_t fixed_size = 0u;
    uint8_t code_seed[32]{};

    void to_abi(serval_stream_params_t& p, serval_decoder_limits_t& l) const noexcept {
        serval_stream_params_default(&p);
        serval_decoder_limits_default(&l);
        p.epoch = epoch;
        p.window_packets = window_packets;
        p.max_packet_bytes = max_packet_bytes;
        if (enable_priority != 0u) {
            p.mode = (pending_repairs != UINT32_MAX && pending_repairs >= 64u)
                         ? SERVAL_MODE_PRIORITY_16
                         : SERVAL_MODE_PRIORITY;
        } else {
            p.mode = SERVAL_MODE_AUTO;
        }
        p.framing = (fixed_size != 0u) ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        std::memcpy(p.code_seed, code_seed, 32u);

        l.max_active_erasures = max_active_erasures;
        l.reorder_packets = (reorder_packets == UINT32_MAX) ? 0u : ((reorder_packets == 0u) ? SERVAL_NONE : reorder_packets);
        l.pending_repairs = (pending_repairs == UINT32_MAX) ? 0u : ((pending_repairs == 0u) ? SERVAL_NONE : pending_repairs);
        l.isa = isa;
    }
};

inline void test_setup_default(TestStreamSetup* o) noexcept {
    *o = TestStreamSetup{};
}

inline serval_status_t test_enc_ws_bytes(const TestStreamSetup* o, size_t* out) noexcept {
    serval_stream_params_t p{};
    serval_decoder_limits_t l{};
    serval_plan_t pl{};
    o->to_abi(p, l);
    const serval_status_t st = serval_plan(&p, &l, &pl);
    if (st == SERVAL_OK) *out = pl.encoder_workspace_bytes;
    return st;
}

inline serval_status_t test_dec_ws_bytes(const TestStreamSetup* o, size_t* out) noexcept {
    serval_stream_params_t p{};
    serval_decoder_limits_t l{};
    serval_plan_t pl{};
    o->to_abi(p, l);
    const serval_status_t st = serval_plan(&p, &l, &pl);
    if (st == SERVAL_OK) *out = pl.decoder_workspace_bytes;
    return st;
}

inline serval_status_t test_rep_max_bytes(const TestStreamSetup* o, size_t* out) noexcept {
    serval_stream_params_t p{};
    serval_decoder_limits_t l{};
    serval_plan_t pl{};
    o->to_abi(p, l);
    const serval_status_t st = serval_plan(&p, &l, &pl);
    if (st == SERVAL_OK) *out = pl.max_repair_bytes;
    return st;
}

inline serval_status_t test_enc_create(const TestStreamSetup* o, void* ws, size_t ws_b, serval_encoder_t** out) noexcept {
    serval_stream_params_t p{};
    serval_decoder_limits_t l{};
    o->to_abi(p, l);
    return serval_encoder_create(&p, l.isa, ws, ws_b, out);
}

inline serval_status_t test_dec_create(const TestStreamSetup* o, void* ws, size_t ws_b, serval_decoder_t** out) noexcept {
    serval_stream_params_t p{};
    serval_decoder_limits_t l{};
    o->to_abi(p, l);
    return serval_decoder_create(&p, &l, ws, ws_b, out);
}

void* alloc_aligned64(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 64u, n == 0u ? 64u : n) != 0) return nullptr;
    return p;
}

void fill_payload(uint8_t* dst, size_t len, uint64_t seq, uint32_t kind) {
    if (len == 0u) return;
    if (kind == 1u) {
        std::memset(dst, 0, len);  // all-zero payload
        return;
    }
    for (size_t i = 0u; i < len; ++i) {
        dst[i] = static_cast<uint8_t>(((seq * 131ULL) ^ (i * 29ULL) ^ (seq >> 7u)) & 0xFFu);
    }
    if (kind == 2u) {
        dst[len - 1u] = 0x01u;  // ends in 0x01
    } else if (kind == 3u && len >= 8u) {
        std::memset(dst + len - 8u, 0, 8u);  // trailing zeros resembling padding
    }
}

void test_m2_workspace_boundary() {
    using namespace serval::v2;
    using namespace serval::v2::stream;
    for (uint32_t cap : {64u, 95u, 96u, 97u}) {
        InternalStreamOptions opts{};
        opts.role = SERVAL_V2_ROLE_DECODER;
        opts.isa = SERVAL_V2_ISA_AUTO;
        opts.profile = SERVAL_WIRE_V2_STREAM_R4;
        opts.w = 128u;
        opts.packet_bytes = 1200u;
        opts.u_cap = cap;
        opts.v_max = cap * 2u;
        size_t bytes = 0u;
        CHECK(m2_decoder_workspace_bytes(&opts, &bytes) == SERVAL_OK);
        constexpr size_t guard = 512u;
        auto* buf = static_cast<uint8_t*>(alloc_aligned64(bytes + guard));
        CHECK(buf != nullptr);
        std::memset(buf, 0xa5, bytes + guard);
        M2Decoder* dec = nullptr;
        CHECK(m2_decoder_create(&opts, buf, bytes, &dec) == SERVAL_OK);
        CHECK(m2_decoder_reset(dec, 1u) == SERVAL_OK);
        m2_decoder_destroy(dec);
        for (size_t i = 0; i < guard; ++i) CHECK(buf[bytes + i] == 0xa5);
        std::free(buf);
    }
}

// 1. Variable-Length Protected Framing (0 .. 65,536 B)
void test_variable_length_protected_framing() {
    const size_t kLens[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u,
        15u, 16u, 17u, 31u, 32u, 33u,
        63u, 64u, 65u, 127u, 128u, 129u,
        255u, 256u, 257u, 511u, 512u, 513u,
        1023u, 1024u, 1199u, 1200u, 1201u,
        1407u, 1408u, 1409u, 4095u, 4096u, 4097u,
        16382u, 16383u, 16384u, 65534u, 65535u, 65536u
    };
    constexpr uint32_t N = static_cast<uint32_t>(sizeof(kLens) / sizeof(kLens[0]));

    TestStreamSetup opts;
    test_setup_default(&opts);
    opts.window_packets = 64u;
    opts.max_packet_bytes = 65536u;
    opts.fixed_size = 0u;

    size_t ews = 0u, dws = 0u, max_rep = 0u;
    CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
    CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
    CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 65548u);

    void* ebuf = alloc_aligned64(ews);
    void* dbuf = alloc_aligned64(dws);
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
    CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

    std::vector<std::vector<uint8_t>> expected(N);
    uint32_t dropped = 0u;
    for (uint32_t s = 0u; s < N; ++s) {
        const size_t len = kLens[s];
        expected[s].resize(len);
        fill_payload(expected[s].data(), len, s, s & 3u);
        const uint8_t* ptr = (len == 0u) ? nullptr : expected[s].data();
        CHECK(serval_encoder_add_source(enc, ptr, len, SERVAL_HIGH, nullptr) == SERVAL_OK);
        // Drop every other packet (including 0 B and 65536 B!)
        if ((s % 2u) == 0u || s + 1u == N) {
            ++dropped;
        } else {
            CHECK(serval_decoder_add_source(dec, s, ptr, len, SERVAL_HIGH) == SERVAL_OK);
        }
    }

    std::vector<uint8_t> wire(max_rep);
    std::vector<uint8_t> out(65536u);
    std::map<uint64_t, std::vector<uint8_t>> recovered;

    auto drain_all = [&]() {
        for (;;) {
            serval_packet_t peek{};
            const serval_status_t pst0 = serval_decoder_peek_recovered(dec, &peek);
            if (pst0 == SERVAL_EMPTY) break;
            CHECK(pst0 == SERVAL_OK);
            if (peek.bytes > 0u) {
                serval_packet_t short_pkt{};
                CHECK(serval_decoder_pop_recovered(dec, out.data(), peek.bytes - 1u, &short_pkt) == SERVAL_SIZE);
                CHECK(short_pkt.seq == peek.seq && short_pkt.bytes == peek.bytes);
            }
            serval_packet_t pkt{};
            uint8_t* dst_ptr = (peek.bytes == 0u) ? nullptr : out.data();
            CHECK(serval_decoder_pop_recovered(dec, dst_ptr, peek.bytes, &pkt) == SERVAL_OK);
            CHECK(pkt.seq == peek.seq && pkt.bytes == peek.bytes);
            recovered[pkt.seq] = std::vector<uint8_t>(out.data(), out.data() + pkt.bytes);
        }
    };

    for (uint32_t r = 0u; r < dropped; ++r) {
        serval_frame_t frame{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wire.data(), wire.size(), &frame) == SERVAL_OK);
        serval_status_t st = serval_decoder_add_repair(dec, wire.data(), frame.bytes);
        if (st == SERVAL_DRAIN) {
            drain_all();
            st = serval_decoder_add_repair(dec, wire.data(), frame.bytes);
        }
        CHECK(st == SERVAL_OK);
        drain_all();
    }

    CHECK(recovered.size() == dropped);
    for (const auto& [seq, got] : recovered) {
        CHECK(got == expected[seq]);
    }

    serval_encoder_destroy(enc);
    serval_decoder_destroy(dec);
    std::free(ebuf);
    std::free(dbuf);
    std::printf("[PASS] Variable-length 4B LE32(len) protected framing across 0..65,536 B\n");
}

// 2. Tiny 67-byte mode: W=1..128, W=128 full blackout, 10,240 continuous repairs, and 6-hole flag nullspace
void test_tiny_continuous_10k_blackout_and_6hole_nullspace() {
    // 2a. W=129 automatic General fallback check
    {
        TestStreamSetup o128, o129;
        test_setup_default(&o128);
        o128.window_packets = 128u;
        o128.max_packet_bytes = 64u;
        o129 = o128;
        o129.window_packets = 129u;
        size_t r128 = 0u, r129 = 0u;
        CHECK(test_rep_max_bytes(&o128, &r128) == SERVAL_OK && r128 == 67u);
        CHECK(test_rep_max_bytes(&o129, &r129) == SERVAL_OK && r129 == 76u);
    }

    // 2b. Every logical window in {1, 2, 16, 32, 63, 64, 65, 100, 127, 128} + all lengths 0..64
    //     + full 128-packet blackout at W=128!
    const uint32_t kTinyWins[] = {1u, 2u, 16u, 32u, 63u, 64u, 65u, 100u, 127u, 128u};
    for (uint32_t W : kTinyWins) {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = W;
        opts.max_packet_bytes = 64u;
        opts.max_active_erasures = W;

        size_t ews = 0u, dws = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        // Full W-packet blackout covering all lengths 0..64!
        std::vector<std::vector<uint8_t>> exp(W);
        for (uint32_t s = 0u; s < W; ++s) {
            const size_t len = static_cast<size_t>(s % 65u);
            exp[s].resize(len);
            fill_payload(exp[s].data(), len, s, 0u);
            CHECK(serval_encoder_add_source(enc, len ? exp[s].data() : nullptr, len, SERVAL_HIGH, nullptr) == SERVAL_OK);
        }

        uint8_t wire[67]{};
        uint8_t out[64]{};
        std::map<uint64_t, std::vector<uint8_t>> got;
        auto drain_tiny = [&]() {
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                got[pkt.seq] = std::vector<uint8_t>(out, out + pkt.bytes);
            }
        };

        for (uint32_t r = 0u; r < W; ++r) {
            serval_frame_t frame{};
            CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wire, sizeof(wire), &frame) == SERVAL_OK);
            CHECK(frame.bytes == 67u);
            serval_status_t st = serval_decoder_add_repair(dec, wire, frame.bytes);
            if (st == SERVAL_DRAIN) {
                drain_tiny();
                st = serval_decoder_add_repair(dec, wire, frame.bytes);
            }
            CHECK(st == SERVAL_OK);
            drain_tiny();
        }
        CHECK(got.size() == W);
        for (uint32_t s = 0u; s < W; ++s) {
            CHECK(got[s] == exp[s]);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 2c. 10,240-repair continuous Tiny stream (> 80x old 128-repair session limit, > 40 endpoint-byte wraps!)
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 64u;
        size_t ews = 0u, dws = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint64_t seq = 0u;
        uint32_t total_repairs = 0u;
        uint32_t total_recovered = 0u;
        uint8_t wire[67]{}, out[64]{};

        // 5,120 cycles x 2 repairs/cycle = 10,240 repairs over 15,360 sources!
        for (uint32_t cyc = 0u; cyc < 5120u; ++cyc) {
            uint8_t drop0[64]{}, drop1[64]{}, keep2[64]{};
            const size_t l0 = static_cast<size_t>(cyc % 65u);
            const size_t l1 = static_cast<size_t>((cyc * 7u + 13u) % 65u);
            const size_t l2 = 32u;
            fill_payload(drop0, l0, seq, 0u);
            fill_payload(drop1, l1, seq + 1u, 0u);
            fill_payload(keep2, l2, seq + 2u, 0u);

            CHECK(serval_encoder_add_source(enc, l0 ? drop0 : nullptr, l0, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc, l1 ? drop1 : nullptr, l1, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc, keep2, l2, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_decoder_add_source(dec, seq + 2u, keep2, l2, SERVAL_HIGH) == SERVAL_OK);

            for (int r = 0; r < 2; ++r) {
                serval_frame_t frame{};
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), wire, sizeof(wire), &frame) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, wire, frame.bytes) == SERVAL_OK);
                ++total_repairs;
            }

            serval_packet_t p0{}, p1{};
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &p0) == SERVAL_OK);
            CHECK(p0.seq == seq && p0.bytes == l0 && (l0 == 0u || std::memcmp(out, drop0, l0) == 0));
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &p1) == SERVAL_OK);
            CHECK(p1.seq == seq + 1u && p1.bytes == l1 && (l1 == 0u || std::memcmp(out, drop1, l1) == 0));
            total_recovered += 2u;
            seq += 3u;
        }
        CHECK(total_repairs == 10240u && total_recovered == 10240u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 2d. Permanent 6-hole GF(2) flag-nullspace body/flag ambiguity regression!
    //     Exact witness: 6 holes at {128, 129, 138, 144, 149, 154} with labels {18, 64, 75, 109, 70, 126}
    //     (full GF(2^32) body rank 6, GF(2) 8-bit flag rank < 6 -> extra_pending_wait_flag == 6 while
    //     16 DeliveryPins hold pending_bodies -> SERVAL_DRAIN -> WaitFlag -> systematic s=154 resolves all 5!).
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 64u;

        InternalStreamOptions t_eopts{};
        t_eopts.profile = SERVAL_WIRE_V2_STREAM_T32;
        t_eopts.role = SERVAL_V2_ROLE_ENCODER;
        t_eopts.isa = SERVAL_AUTO;
        t_eopts.w = 64u;
        t_eopts.packet_bytes = 64u;
        t_eopts.max_source_bytes = 64u;
        t_eopts.u_cap = 32u;
        t_eopts.v_max = 64u;
        t_eopts.reorder_capacity = 16u;
        t_eopts.pending_capacity = 16u;
        t_eopts.session_epoch = opts.epoch;
        std::memcpy(t_eopts.code_seed, opts.code_seed, 32u);

        size_t ews = 0u, dws = 0u;
        CHECK(serval::v2::stream::t32_encoder_workspace_bytes(&t_eopts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval::v2::stream::T32Encoder* t_enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval::v2::stream::t32_encoder_create(&t_eopts, ebuf, ews, &t_enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        // Pin all 16 pending_bodies slots via DeliveryPins (evicting ring slots 0..15 with 64..79!)
        for (uint32_t s = 0u; s < 16u; ++s) {
            uint8_t p[20]{};
            fill_payload(p, 20u, s, 0u);
            CHECK(serval::v2::stream::t32_encoder_add_source(t_enc, s, p, 20u) == SERVAL_OK);
            uint8_t w[67]{};
            size_t wr = 0u;
            CHECK(serval::v2::stream::t32_encoder_emit_repair(t_enc, s, w, 67u, &wr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, w, 67u) == SERVAL_OK);
        }
        for (uint32_t s = 16u; s <= 127u; ++s) {
            uint8_t p[24]{};
            fill_payload(p, 24u, s, 0u);
            CHECK(serval::v2::stream::t32_encoder_add_source(t_enc, s, p, 24u) == SERVAL_OK);
            CHECK(serval_decoder_add_source(dec, s, p, 24u, SERVAL_HIGH) == SERVAL_OK);
        }
        const auto is_wf_drop = [](uint32_t s) noexcept -> bool {
            return s == 128u || s == 129u || s == 138u || s == 144u || s == 149u || s == 154u;
        };
        std::map<uint64_t, std::vector<uint8_t>> wf_exp;
        uint8_t wf_last[67]{};
        for (uint32_t s = 128u; s <= 154u; ++s) {
            const size_t plen = (s == 128u || s == 149u) ? 64u : 24u;
            std::vector<uint8_t> p(plen);
            fill_payload(p.data(), plen, s, 0u);
            CHECK(serval::v2::stream::t32_encoder_add_source(t_enc, s, p.data(), plen) == SERVAL_OK);
            if (is_wf_drop(s)) {
                wf_exp[s] = std::move(p);
            } else {
                CHECK(serval_decoder_add_source(dec, s, p.data(), plen, SERVAL_HIGH) == SERVAL_OK);
            }
            auto emit_ord = [&](uint64_t ord) {
                uint8_t w[67]{};
                size_t wr = 0u;
                CHECK(serval::v2::stream::t32_encoder_emit_repair(t_enc, ord, w, 67u, &wr) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, w, 67u) == SERVAL_OK);
            };
            if (s == 138u) emit_ord(18u);
            if (s == 144u) emit_ord(64u);
            if (s == 149u) { emit_ord(75u); emit_ord(109u); }
            if (s == 154u) {
                emit_ord(70u);
                size_t wr_last = 0u;
                CHECK(serval::v2::stream::t32_encoder_emit_repair(t_enc, 126u, wf_last, 67u, &wr_last) == SERVAL_OK);
            }
        }
        // Repair ord=126 solves all 6 bodies simultaneously while all 6 flags remain in 1D GF(2) nullspace
        // and 16 DeliveryPins hold pending_bodies -> MUST return SERVAL_DRAIN!
        CHECK(serval_decoder_add_repair(dec, wf_last, 67u) == SERVAL_DRAIN);
        uint32_t drained = 0u;
        uint8_t rbuf[64]{};
        serval_packet_t rpkt{};
        while (serval_decoder_pop_recovered(dec, rbuf, sizeof(rbuf), &rpkt) == SERVAL_OK) {
            ++drained;
        }
        CHECK(drained == 16u);
        CHECK(serval_decoder_add_repair(dec, wf_last, 67u) == SERVAL_OK);

        // Zero deliveries yet (all 6 parked in WaitFlag!)
        CHECK(serval_decoder_pop_recovered(dec, rbuf, sizeof(rbuf), &rpkt) == SERVAL_EMPTY);

        // Supply s=154 systematically -> breaks GF(2) flag nullspace and pops all 5 other WaitFlag packets bit-exact!
        CHECK(serval_decoder_add_source(dec, 154u, wf_exp[154u].data(), wf_exp[154u].size(), SERVAL_HIGH) == SERVAL_OK);
        std::map<uint64_t, std::vector<uint8_t>> wf_got;
        while (serval_decoder_pop_recovered(dec, rbuf, sizeof(rbuf), &rpkt) == SERVAL_OK) {
            wf_got[rpkt.seq] = std::vector<uint8_t>(rbuf, rbuf + rpkt.bytes);
        }
        CHECK(wf_got.size() == 5u);
        for (uint64_t hs : {128ULL, 129ULL, 138ULL, 144ULL, 149ULL}) {
            CHECK(wf_got.count(hs) == 1u && wf_got[hs] == wf_exp[hs]);
        }

        serval::v2::stream::t32_encoder_destroy(t_enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    std::printf("[PASS] Tiny W=1..128, W=128 blackout, 10,240-repair continuous renewal, and 6-hole flag-nullspace\n");
}

// 3. Expanded Wide-Blackout M2-DEC (max_active_erasures = 512 at W = 1024)
void test_wide_blackout_m2_decoder() {
    const uint32_t kBursts[] = {256u, 257u, 511u, 512u};

    TestStreamSetup opts;
    test_setup_default(&opts);
    opts.window_packets = 1024u;
    opts.max_packet_bytes = 128u;
    opts.fixed_size = 1u;
    opts.max_active_erasures = 512u;

    size_t ews = 0u, dws = 0u, max_rep = 0u;
    CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
    CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
    CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 136u);

    void* ebuf = alloc_aligned64(ews);
    void* dbuf = alloc_aligned64(dws);
    serval_encoder_t* enc = nullptr;
    serval_decoder_t* dec = nullptr;
    CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
    CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

    for (uint32_t burst : kBursts) {
        CHECK(serval_encoder_reset(enc, burst) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec, burst) == SERVAL_OK);

        for (uint32_t s = 0u; s < 600u; ++s) {
            uint8_t p[128]{};
            fill_payload(p, sizeof(p), s, 0u);
            CHECK(serval_encoder_add_source(enc, p, sizeof(p), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s < 32u || s >= 32u + burst) {
                CHECK(serval_decoder_add_source(dec, s, p, sizeof(p), SERVAL_HIGH) == SERVAL_OK);
            }
        }

        uint8_t wire[136]{}, out[128]{}, exp[128]{};
        uint32_t popped = 0u;
        auto drain_wide = [&]() {
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                CHECK(pkt.seq >= 32u && pkt.seq < 32u + burst && pkt.bytes == 128u);
                fill_payload(exp, sizeof(exp), pkt.seq, 0u);
                CHECK(std::memcmp(out, exp, 128u) == 0);
                ++popped;
            }
        };

        for (uint32_t r = 0u; r < burst; ++r) {
            serval_frame_t fr{};
            CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wire, sizeof(wire), &fr) == SERVAL_OK);
            serval_status_t st = serval_decoder_add_repair(dec, wire, fr.bytes);
            if (st == SERVAL_DRAIN) {
                drain_wide();
                st = serval_decoder_add_repair(dec, wire, fr.bytes);
            }
            CHECK(st == SERVAL_OK);
            drain_wide();
        }
        CHECK(popped == burst);
    }

    serval_encoder_destroy(enc);
    serval_decoder_destroy(dec);
    std::free(ebuf);
    std::free(dbuf);
    std::printf("[PASS] Expanded wide-blackout M2-DEC bursts {256, 257, 511, 512} at W=1024\n");
}

// 4. Priority UEP: 32 frozen repairs (> 15 GF8 ceiling), post-promotion GF8 ingestion, W=250 GF32, 16,383 B max
void test_priority_uep_promotion_reordered_gf8_and_w250() {
    // 4a. 32 frozen repairs at W=128 + post-promotion reordered GF8 wire repair ingestion!
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 128u;
        opts.max_packet_bytes = 256u;
        opts.enable_priority = 1u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);

        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        std::vector<std::vector<uint8_t>> exp(64u);
        std::vector<serval_priority_t> tiers(64u);
        for (uint32_t s = 0u; s < 64u; ++s) {
            tiers[s] = (s % 3u == 0u) ? SERVAL_HIGH : ((s % 3u == 1u) ? SERVAL_MED : SERVAL_LOW);
            const size_t len = 25u + (s * 3u);
            exp[s].resize(len);
            fill_payload(exp[s].data(), len, s, 0u);
            CHECK(serval_encoder_add_source(enc, exp[s].data(), len, tiers[s], nullptr) == SERVAL_OK);
            if (s >= 32u) {
                CHECK(serval_decoder_add_source(dec, s, exp[s].data(), len, tiers[s]) == SERVAL_OK);
            }
        }

        // S-21: At W=128 (64x192 GF(2^8) split), all 32 frozen repairs stay 100% in GF(2^8) (0xB0)!
        // Then emit a 33rd SERVAL_TAIL repair (0xA0 GF(2^32)) and deliver it FIRST to test post-promotion Phi_{8->32} ingestion!
        std::vector<std::vector<uint8_t>> wires(33u, std::vector<uint8_t>(max_rep));
        std::vector<serval_frame_t> frames(33u);
        for (uint32_t r = 0u; r < 32u; ++r) {
            CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_ALL, 0u, 0u}), wires[r].data(), max_rep, &frames[r]) == SERVAL_OK);
            CHECK((wires[r][0] & 0xF0u) == 0xB0u);
        }
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wires[32].data(), max_rep, &frames[32]) == SERVAL_OK);
        CHECK((wires[32][0] & 0xF0u) == 0xA0u);
        std::map<uint64_t, serval_packet_t> got_meta;
        std::map<uint64_t, std::vector<uint8_t>> got_data;
        uint8_t out[256]{};
        auto drain_uep = [&]() {
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                got_meta[pkt.seq] = pkt;
                got_data[pkt.seq] = std::vector<uint8_t>(out, out + pkt.bytes);
            }
        };

        for (uint32_t idx = 0u; idx < 32u; ++idx) {
            const uint32_t r = (idx == 0u) ? 32u : (idx - 1u);
            serval_status_t st = serval_decoder_add_repair(dec, wires[r].data(), frames[r].bytes);
            if (st == SERVAL_DRAIN) {
                drain_uep();
                st = serval_decoder_add_repair(dec, wires[r].data(), frames[r].bytes);
            }
            CHECK(st == SERVAL_OK);
            drain_uep();
        }
        CHECK(got_data.size() == 32u);
        for (uint32_t s = 0u; s < 32u; ++s) {
            CHECK(got_data[s] == exp[s]);
            CHECK(got_meta[s].priority == tiers[s]);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 4b. Native W=250 GF(2^32) Priority UEP + max 16,383 B payload + span & max_source_bytes clipping
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 250u;
        opts.max_packet_bytes = 16383u;
        opts.enable_priority = 1u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);

        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        std::vector<uint8_t> big_low(16383u), small_hi(120u);
        fill_payload(big_low.data(), big_low.size(), 0u, 0u);
        fill_payload(small_hi.data(), small_hi.size(), 1u, 0u);

        CHECK(serval_encoder_add_source(enc, big_low.data(), big_low.size(), SERVAL_LOW, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, small_hi.data(), small_hi.size(), SERVAL_HIGH, nullptr) == SERVAL_OK);

        // Request clipped to span=1, max_source_bytes=256 -> compact wire packet < 300 B recovers small_hi!
        std::vector<uint8_t> wire(max_rep), out(16383u);
        serval_frame_t fr{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_HIGH_ONLY, 1u, 256u}), wire.data(), wire.size(), &fr) == SERVAL_OK);
        CHECK(fr.bytes < 300u);
        CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);

        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, out.data(), out.size(), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == 1u && pkt.bytes == 120u && pkt.priority == SERVAL_HIGH);
        CHECK(std::memcmp(out.data(), small_hi.data(), 120u) == 0);

        // Full SERVAL_TAIL repair recovers the 16,383 B LOW packet!
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wire.data(), wire.size(), &fr) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, out.data(), out.size(), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == 0u && pkt.bytes == 16383u && pkt.priority == SERVAL_LOW);
        CHECK(std::memcmp(out.data(), big_low.data(), 16383u) == 0);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    std::printf("[PASS] Priority UEP 32-repair frozen promotion, post-promotion GF8 ingestion, and W=250 16,383 B\n");
}

// 5. Reorder jitter, repair-before-source, late-join multicast, and idempotent flush()
void test_reorder_deferred_replay_and_flush() {
    for (uint32_t J : {0u, 1u, 4u, 16u, 32u, 64u}) {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 128u;
        opts.fixed_size = 1u;
        opts.reorder_packets = J;
        opts.pending_repairs = 64u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);

        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint8_t pkts[20][128]{};
        for (uint32_t s = 0u; s < 20u; ++s) {
            fill_payload(pkts[s], 128u, s, 0u);
            CHECK(serval_encoder_add_source(enc, pkts[s], 128u, SERVAL_HIGH, nullptr) == SERVAL_OK);
        }

        // Deliver 2 repairs BEFORE any sources arrive!
        uint8_t w0[136]{}, w1[136]{};
        serval_frame_t f0{}, f1{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), w0, sizeof(w0), &f0) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), w1, sizeof(w1), &f1) == SERVAL_OK);
        const serval_status_t r0_st = serval_decoder_add_repair(dec, w0, f0.bytes);
        const serval_status_t r1_st = serval_decoder_add_repair(dec, w1, f1.bytes);
        CHECK(r0_st == SERVAL_OK || r0_st == SERVAL_DEFERRED);
        CHECK(r1_st == SERVAL_OK || r1_st == SERVAL_DEFERRED);

        // Now deliver 18 out of 20 sources in reverse order (dropping 5 and 13)
        for (int s = 19; s >= 0; --s) {
            if (s == 5 || s == 13) continue;
            const serval_status_t ast = serval_decoder_add_source(dec, static_cast<uint64_t>(s), pkts[s], 128u, SERVAL_HIGH);
            CHECK(ast == SERVAL_OK || ast == SERVAL_EXPIRED);
        }

        // Explicit flush + idempotent second flush
        const serval_status_t fl1 = serval_decoder_flush(dec);
        CHECK(fl1 == SERVAL_OK || fl1 == SERVAL_EMPTY || fl1 == SERVAL_DRAIN);

        uint8_t out[128]{};
        serval_packet_t rpkt{};
        uint32_t mask = 0u;
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &rpkt) == SERVAL_OK) {
            CHECK(std::memcmp(out, pkts[rpkt.seq], 128u) == 0);
            mask |= (1u << static_cast<uint32_t>(rpkt.seq));
        }
        if (J >= 19u) {
            CHECK(mask == ((1u << 5u) | (1u << 13u)));
        }
        const serval_status_t fl2 = serval_decoder_flush(dec);
        CHECK(fl2 == SERVAL_OK || fl2 == SERVAL_EMPTY);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }
    // S-12: Explicit max_active_erasures = 2 so repairs arriving BEFORE sources truly defer (stats.deferred == 2 > 0)
    // and then replay upon systematic arrivals + flush()!
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 128u;
        opts.fixed_size = 1u;
        opts.max_active_erasures = 2u;
        opts.reorder_packets = 32u;
        opts.pending_repairs = 64u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint8_t pkts[20][128]{};
        for (uint32_t i = 0u; i < 20u; ++i) {
            fill_payload(pkts[i], 128u, i, 0u);
            CHECK(serval_encoder_add_source(enc, pkts[i], 128u, SERVAL_HIGH, nullptr) == SERVAL_OK);
        }
        uint8_t w0[136]{}, w1[136]{};
        serval_frame_t f0{}, f1{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), w0, sizeof(w0), &f0) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), w1, sizeof(w1), &f1) == SERVAL_OK);

        CHECK(serval_decoder_add_repair(dec, w0, f0.bytes) == SERVAL_DEFERRED);
        CHECK(serval_decoder_add_repair(dec, w1, f1.bytes) == SERVAL_DEFERRED);
        serval_stats_t dst{};
        CHECK(serval_decoder_stats(dec, &dst) == SERVAL_OK);
        CHECK(dst.deferred == 2u);

        for (int i = 19; i >= 0; --i) {
            if (i == 5 || i == 13) continue;
            CHECK(serval_decoder_add_source(dec, static_cast<uint64_t>(i), pkts[i], 128u, SERVAL_HIGH) == SERVAL_OK);
        }
        const serval_status_t fl1 = serval_decoder_flush(dec);
        CHECK(fl1 == SERVAL_OK || fl1 == SERVAL_EMPTY || fl1 == SERVAL_DRAIN);

        uint8_t out[128]{};
        serval_packet_t rpkt{};
        uint32_t mask = 0u;
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &rpkt) == SERVAL_OK) {
            CHECK(std::memcmp(out, pkts[rpkt.seq], 128u) == 0);
            mask |= (1u << static_cast<uint32_t>(rpkt.seq));
        }
        const serval_status_t fl2 = serval_decoder_flush(dec);
        CHECK(fl2 == SERVAL_OK || fl2 == SERVAL_EMPTY);
        CHECK(serval_decoder_stats(dec, &dst) == SERVAL_OK && dst.deferred == 0u);
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &rpkt) == SERVAL_OK) {
            CHECK(std::memcmp(out, pkts[rpkt.seq], 128u) == 0);
            mask |= (1u << static_cast<uint32_t>(rpkt.seq));
        }
        CHECK(mask == ((1u << 5u) | (1u << 13u)));

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }
    std::printf("[PASS] Reorder jitter, S-12 verified SERVAL_DEFERRED replay, and idempotent flush()\n");
}


void test_r2_audit_regressions() {
    // 1. P0-B3: Repair-only large jump (W=2, U=2, Q=0: end=2 -> 4 -> 200 with 0 add_source) + flush()
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 2u;
        opts.max_packet_bytes = 68u;
        opts.max_active_erasures = 2u;
        opts.pending_repairs = 0u;
        opts.fixed_size = 1u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint8_t src[68]{};
        uint8_t w_e2[128]{}, w_e4[128]{}, w_e200_a[128]{}, w_e200_b[128]{};
        serval_frame_t f_e2{}, f_e4{}, f_200a{}, f_200b{};
        for (uint32_t s = 0u; s < 200u; ++s) {
            fill_payload(src, 68u, s, 0u);
            CHECK(serval_encoder_add_source(enc, src, 68u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s == 1u) {
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), w_e2, sizeof(w_e2), &f_e2) == SERVAL_OK);
            } else if (s == 3u) {
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), w_e4, sizeof(w_e4), &f_e4) == SERVAL_OK);
            } else if (s == 199u) {
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), w_e200_a, sizeof(w_e200_a), &f_200a) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), w_e200_b, sizeof(w_e200_b), &f_200b) == SERVAL_OK);
            }
        }
        // Repair-only arrivals without ANY add_source!
        CHECK(serval_decoder_add_repair(dec, w_e2, f_e2.bytes) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, w_e4, f_e4.bytes) == SERVAL_OK);
        // Must project expired unknowns [0..3] before u_cap check and recover [198, 199] cleanly!
        CHECK(serval_decoder_add_repair(dec, w_e200_a, f_200a.bytes) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, w_e200_b, f_200b.bytes) == SERVAL_OK);
        const serval_status_t fl = serval_decoder_flush(dec);
        CHECK(fl == SERVAL_OK || fl == SERVAL_EMPTY || fl == SERVAL_DRAIN);

        uint8_t out[68]{};
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK && pkt.seq == 198u);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK && pkt.seq == 199u);
        const serval_status_t fl_after = serval_decoder_flush(dec);
        CHECK(fl_after == SERVAL_OK || fl_after == SERVAL_EMPTY);
        serval_stats_t st{};
        CHECK(serval_decoder_stats(dec, &st) == SERVAL_OK);
        CHECK(st.projected >= 2u && st.recovered == 2u && st.variables == 0u);
        CHECK(serval_decoder_add_source(dec, 0u, src, 68u, SERVAL_HIGH) == SERVAL_EXPIRED);
        CHECK(serval_decoder_stats(dec, &st) == SERVAL_OK && st.expired == 1u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 1b. Opus-5.6 regression: m2_decoder_flush_horizon projects expired unknowns (< high_end - (W + reorder))
    //     when high_end < ring_cap and immediately replays capacity-deferred repairs into the freed pivot slots!
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 68u;
        opts.fixed_size = 1u;
        opts.max_active_erasures = 2u;
        opts.pending_repairs = 8u;
        opts.reorder_packets = 4u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint8_t src[72][68]{};
        uint8_t rep0[128]{}, rep1[128]{}, rep67a[128]{}, rep67b[128]{};
        serval_frame_t f0{}, f1{}, f67a{}, f67b{};
        for (uint64_t s = 0u; s < 71u; ++s) {
            for (size_t i = 0u; i < 68u; ++i) {
                src[s][i] = static_cast<uint8_t>((s * 41u + i * 19u + 7u) & 0xFFu);
            }
            CHECK(serval_encoder_add_source(enc, src[s], 68u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s == 2u) {
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), rep0, sizeof(rep0), &f0) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), rep1, sizeof(rep1), &f1) == SERVAL_OK);
            } else if (s == 66u) {
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), rep67a, sizeof(rep67a), &f67a) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), rep67b, sizeof(rep67b), &f67b) == SERVAL_OK);
            }
        }
        // Drop {0, 1, 2} so rep0 & rep1 occupy 2/2 pivot slots & 3/4 variable slots (u_cap=2, v_max=4).
        CHECK(serval_decoder_add_repair(dec, rep0, f0.bytes) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, rep1, f1.bytes) == SERVAL_OK);
        // Feed sources 3..64 (dropping {65, 66}); high_end=65.
        for (uint64_t s = 3u; s <= 64u; ++s) {
            CHECK(serval_decoder_add_source(dec, s, src[s], 68u, SERVAL_HIGH) == SERVAL_OK);
        }
        // Feed rep67a & rep67b (end=67 > high_end=65, missing {65, 66}): {0,1,2} are not yet expired
        // (67 <= W+reorder=68), so 3 + 2 > v_max=4 triggers capacity deferral (valid == 1u)!
        CHECK(serval_decoder_add_repair(dec, rep67a, f67a.bytes) == SERVAL_DEFERRED);
        CHECK(serval_decoder_add_repair(dec, rep67b, f67b.bytes) == SERVAL_DEFERRED);
        // Advance sources 67..70 (high_end=71 < ring_cap=128): add_source does not ring-evict {0,1,2},
        // so rep67a/b remain capacity-deferred until flush projects expired vars < 71 - 68 = 3!
        for (uint64_t s = 67u; s <= 70u; ++s) {
            CHECK(serval_decoder_add_source(dec, s, src[s], 68u, SERVAL_HIGH) == SERVAL_OK);
        }
        serval_stats_t pre_st{};
        CHECK(serval_decoder_stats(dec, &pre_st) == SERVAL_OK && pre_st.deferred == 2u && pre_st.recovered == 0u);
        const serval_status_t fl_st = serval_decoder_flush(dec);
        CHECK(fl_st == SERVAL_OK || fl_st == SERVAL_DRAIN);
        uint8_t out[68]{};
        serval_packet_t pkt{};
        bool got65 = false, got66 = false;
        for (int tries = 0; tries < 4; ++tries) {
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                if (pkt.seq == 65u) { CHECK(pkt.bytes == 68u && std::memcmp(out, src[65], 68u) == 0); got65 = true; }
                if (pkt.seq == 66u) { CHECK(pkt.bytes == 68u && std::memcmp(out, src[66], 68u) == 0); got66 = true; }
            }
            if (got65 && got66) break;
            (void)serval_decoder_flush(dec);
        }
        CHECK(got65 && got66);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 2. P1-B1 (General cauchy_next reset per endpoint), P0-B2 (FIXED_PADDED padding validation), & P1-03 (General tail sizing non-sticky)
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 69u; // fixed_size=1, non-multiple of 4 -> FIXED_PADDED (coded_b = 72)
        opts.fixed_size = 1u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK && max_rep == 80u);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint8_t p0[69]{};
        fill_payload(p0, sizeof(p0), 0u, 0u);
        CHECK(serval_encoder_add_source(enc, p0, sizeof(p0), SERVAL_HIGH, nullptr) == SERVAL_OK);

        // P1-03: Sizing SERVAL_TAIL with capacity=0 returns SERVAL_SIZE without setting sticky tail_mode!
        serval_frame_t sz_fr{};
        uint8_t wire[80]{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wire, 0u, &sz_fr) == SERVAL_SIZE);
        CHECK(sz_fr.bytes == max_rep);
        serval_frame_t r0_fr{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), wire, sizeof(wire), &r0_fr) == SERVAL_OK);
        // Must still be rolling repair (MSB bit 63 == 0)!
        CHECK((wire[0] & 0x80u) == 0u);

        // P0-B2: Corrupt byte 79 (zero-padded byte 71 of 72B coded payload) -> rejected on add_repair with 0 poisoning!
        uint8_t bad_wire[80]{};
        std::memcpy(bad_wire, wire, r0_fr.bytes);
        bad_wire[r0_fr.bytes - 1u] ^= 0x01u;
        CHECK(serval_decoder_add_repair(dec, bad_wire, r0_fr.bytes) == SERVAL_INCONSISTENT);
        CHECK(serval_decoder_add_repair(dec, wire, r0_fr.bytes) == SERVAL_OK);
        uint8_t out[69]{};
        serval_packet_t pkt{};
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
        CHECK(pkt.seq == 0u && pkt.bytes == 69u && std::memcmp(out, p0, 69u) == 0);

        // S-2 (supersedes P1-B1): Emit Cauchy k=0,1 at end=1, then advance to end=2 and verify Cauchy advances monotonically to k=2!
        serval_frame_t cf0{}, cf1{}, cf_next{};
        uint8_t cw0[80]{}, cw1[80]{}, cw_next[80]{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), cw0, sizeof(cw0), &cf0) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), cw1, sizeof(cw1), &cf1) == SERVAL_OK);
        CHECK((cw0[0] & 0x80u) == 0x80u && (cw0[7] & 0x7Fu) == 0u);
        CHECK((cw1[0] & 0x80u) == 0x80u && (cw1[7] & 0x7Fu) == 1u);
        CHECK(serval_encoder_add_source(enc, p0, sizeof(p0), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), cw_next, sizeof(cw_next), &cf_next) == SERVAL_OK);
        CHECK((cw_next[0] & 0x80u) == 0x80u && (cw_next[7] & 0x7Fu) == 2u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 3. P1-C2: Tiny reordered duplicate (SERVAL_DUPLICATE) & contradiction (SERVAL_INCONSISTENT) across label reuse!
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 64u;

        size_t ews = 0u, dws = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint8_t msg[32]{};
        for (uint32_t s = 0u; s < 10u; ++s) {
            fill_payload(msg, sizeof(msg), s, 0u);
            CHECK(serval_encoder_add_source(enc, msg, sizeof(msg), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s < 8u) {
                CHECK(serval_decoder_add_source(dec, s, msg, sizeof(msg), SERVAL_HIGH) == SERVAL_OK);
            }
        }
        // Emit all 128 labels at end=10, capturing lbl=0 (first emit at end=10)
        uint8_t wire_e10_lbl0[67]{}, scratch_w[67]{};
        serval_frame_t fr{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), wire_e10_lbl0, sizeof(wire_e10_lbl0), &fr) == SERVAL_OK);
        for (uint32_t k = 1u; k < 128u; ++k) {
            CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), scratch_w, sizeof(scratch_w), &fr) == SERVAL_OK);
        }
        // Advance to end=11 -> wraps and reuses 7-bit label 0 at end=11!
        fill_payload(msg, sizeof(msg), 10u, 0u);
        CHECK(serval_encoder_add_source(enc, msg, sizeof(msg), SERVAL_HIGH, nullptr) == SERVAL_OK);
        uint8_t wire_e11_lbl0[67]{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), wire_e11_lbl0, sizeof(wire_e11_lbl0), &fr) == SERVAL_OK);
        CHECK((wire_e10_lbl0[0] & 0x7Fu) == (wire_e11_lbl0[0] & 0x7Fu));

        // Deliver (end=10, lbl=0), then (end=11, lbl=0), then reordered duplicate & tampered (end=10, lbl=0)!
        CHECK(serval_decoder_add_repair(dec, wire_e10_lbl0, 67u) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, wire_e11_lbl0, 67u) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, wire_e10_lbl0, 67u) == SERVAL_DUPLICATE);
        uint8_t bad_e10[67]{};
        std::memcpy(bad_e10, wire_e10_lbl0, 67u);
        bad_e10[10] ^= 0x55u;
        CHECK(serval_decoder_add_repair(dec, bad_e10, 67u) == SERVAL_INCONSISTENT);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 3b. Compact L1d T32 workspace gate (<= 25,900 B), unsolved 6-hole deep-evicted live-algebra
    //     SERVAL_DUPLICATE / SERVAL_INCONSISTENT (body & marker), plus W=128 GF8 & GF16 workspace gates!
    {
        TestStreamSetup t_opts;
        test_setup_default(&t_opts);
        t_opts.window_packets = 64u;
        t_opts.max_packet_bytes = 64u;
        size_t t_ews = 0u, t_dws = 0u;
        CHECK(test_enc_ws_bytes(&t_opts, &t_ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&t_opts, &t_dws) == SERVAL_OK && t_dws <= 25900u);

        void* tebuf = alloc_aligned64(t_ews);
        void* tdbuf = alloc_aligned64(t_dws);
        serval_encoder_t* tenc = nullptr;
        serval_decoder_t* tdec = nullptr;
        CHECK(test_enc_create(&t_opts, tebuf, t_ews, &tenc) == SERVAL_OK);
        CHECK(test_dec_create(&t_opts, tdbuf, t_dws, &tdec) == SERVAL_OK);

        // 12 packets total, drop 6 variable-length holes (seq 4..9), emit 6 repairs at end=12:
        // deliver 5 of 6 repairs (>4 repairs evicts repair #0 from 4-slot recent digest ring while
        // solver still has 6 unsolved variables!), then test exact duplicate, tampered body, and
        // tampered marker on repair #0 via live linear algebra, then deliver repair #5 and verify all 6!
        uint8_t exp_p[12][64]{};
        size_t exp_l[12]{};
        for (uint32_t i = 0u; i < 12u; ++i) {
            exp_l[i] = (i % 2u == 0u) ? 64u : (7u * i) % 63u;
            fill_payload(exp_p[i], exp_l[i], i, 77u);
            CHECK(serval_encoder_add_source(tenc, exp_l[i] ? exp_p[i] : nullptr, exp_l[i], SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (i < 4u || i >= 10u) {
                CHECK(serval_decoder_add_source(tdec, i, exp_l[i] ? exp_p[i] : nullptr, exp_l[i], SERVAL_HIGH) == SERVAL_OK);
            }
        }
        uint8_t reps[6][67]{};
        serval_frame_t fr{};
        for (uint32_t r = 0u; r < 6u; ++r) {
            CHECK(serval_encoder_emit_repair(tenc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), reps[r], 67u, &fr) == SERVAL_OK);
        }
        for (uint32_t r = 0u; r < 5u; ++r) {
            CHECK(serval_decoder_add_repair(tdec, reps[r], 67u) == SERVAL_OK);
        }
        // Repair #0 was evicted from 4-entry recent digest ring by repairs #1..#4 while 6 vars remain unsolved!
        CHECK(serval_decoder_add_repair(tdec, reps[0], 67u) == SERVAL_DUPLICATE);
        uint8_t bad_body[67]{}, bad_mkr[67]{};
        std::memcpy(bad_body, reps[0], 67u);
        bad_body[19] ^= 0xA5u;
        CHECK(serval_decoder_add_repair(tdec, bad_body, 67u) == SERVAL_INCONSISTENT);
        std::memcpy(bad_mkr, reps[0], 67u);
        bad_mkr[66] ^= 0x01u;  // P1-R7-01: flip actual marker byte at wire offset 66!
        CHECK(serval_decoder_add_repair(tdec, bad_mkr, 67u) == SERVAL_INCONSISTENT);

        // Final 6th repair closes all 6 holes cleanly with zero solver corruption!
        CHECK(serval_decoder_add_repair(tdec, reps[5], 67u) == SERVAL_OK);
        uint32_t popped = 0u;
        uint8_t out_p[64]{};
        serval_packet_t pkt{};
        while (serval_decoder_pop_recovered(tdec, out_p, sizeof(out_p), &pkt) == SERVAL_OK) {
            CHECK(pkt.seq >= 4u && pkt.seq <= 9u);
            CHECK(pkt.bytes == exp_l[pkt.seq]);
            CHECK(pkt.bytes == 0u || std::memcmp(out_p, exp_p[pkt.seq], pkt.bytes) == 0);
            ++popped;
        }
        CHECK(popped == 6u);

        // P1-R7-02: Slide ring past seq 0..5 (high_end = 86, ring_cap = 80 -> expire_floor = 6) while
        // win_end = 12 remains inside ring_cap and reps[0] was evicted from 4-entry recent_dig by reps[1..5]:
        // replay of reps[0] must return SERVAL_DUPLICATE (and SERVAL_EXPIRED once high_end - ring_cap >= 12)!
        uint8_t slide_p[64]{};
        fill_payload(slide_p, 33u, 99u, 88u);
        for (uint64_t s = 12u; s < 86u; ++s) {
            CHECK(serval_decoder_add_source(tdec, s, slide_p, 33u, SERVAL_HIGH) == SERVAL_OK);
        }
        CHECK(serval_decoder_add_repair(tdec, reps[0], 67u) == SERVAL_DUPLICATE);
        for (uint64_t s = 86u; s < 93u; ++s) {
            CHECK(serval_decoder_add_source(tdec, s, slide_p, 33u, SERVAL_HIGH) == SERVAL_OK);
        }
        CHECK(serval_decoder_add_repair(tdec, reps[0], 67u) == SERVAL_EXPIRED);
        serval_encoder_destroy(tenc);
        serval_decoder_destroy(tdec);
        std::free(tebuf);
        std::free(tdbuf);

        // W=128 GF8 (pending_repairs=0) vs GF16 (pending_repairs=64) workspace & round-trip check
        TestStreamSetup g8, g16;
        test_setup_default(&g8);
        g8.window_packets = 128u;
        g8.max_packet_bytes = 1200u;
        g8.enable_priority = 1u;
        g8.max_active_erasures = 32u;
        g8.reorder_packets = 16u;
        g8.pending_repairs = 0u;
        g16 = g8;
        g16.pending_repairs = 64u;
        size_t e8 = 0u, d8 = 0u, e16 = 0u, d16 = 0u;
        CHECK(test_enc_ws_bytes(&g8, &e8) == SERVAL_OK && e8 <= 169500u);
        CHECK(test_dec_ws_bytes(&g8, &d8) == SERVAL_OK && d8 <= 411900u);
        CHECK(test_enc_ws_bytes(&g16, &e16) == SERVAL_OK && e16 > e8 && e16 <= 178600u);
        CHECK(test_dec_ws_bytes(&g16, &d16) == SERVAL_OK && d16 <= 431100u);

        // P0-R7-01 ASan Regression: promote -> reset -> promote -> add_source & recover hitting
        // slot ring_cap - 1 (seq = 127 at W=16, reorder=16 -> ring_cap = 128), ring_cap - 2 (seq = 126),
        // wrap slot 0 (seq = 128), and active piv_planar[0] immediately following ring_planar[127]!
        TestStreamSetup ropts;
        test_setup_default(&ropts);
        ropts.window_packets = 16u;
        ropts.max_packet_bytes = 512u;
        ropts.enable_priority = 1u;
        ropts.max_active_erasures = 16u;
        ropts.reorder_packets = 16u;
        ropts.pending_repairs = 0u;
        size_t re_ws = 0u, rd_ws = 0u, rmax_w = 0u;
        CHECK(test_enc_ws_bytes(&ropts, &re_ws) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&ropts, &rd_ws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&ropts, &rmax_w) == SERVAL_OK);
        void* re_buf = alloc_aligned64(re_ws);
        void* rd_buf = alloc_aligned64(rd_ws);
        serval_encoder_t* renc = nullptr;
        serval_decoder_t* rdec = nullptr;
        CHECK(test_enc_create(&ropts, re_buf, re_ws, &renc) == SERVAL_OK);
        CHECK(test_dec_create(&ropts, rd_buf, rd_ws, &rdec) == SERVAL_OK);

        auto pkt_len_for = [](uint64_t s) noexcept -> size_t {
            return 31u + static_cast<size_t>((s * 53u) % 421u);
        };
        std::vector<uint8_t> rwire(rmax_w, 0u);
        uint8_t spkt[512]{}, rpkt[512]{}, epkt[512]{};
        serval_frame_t rfr{};
        serval_packet_t out_rpkt{};

        for (int mode = 0; mode < 2; ++mode) {
            // Phase 1: Initial GF(2^8) -> GF(2^32) promotion before reset!
            CHECK(serval_encoder_reset(renc, 0x1100ULL + static_cast<uint64_t>(mode)) == SERVAL_OK);
            CHECK(serval_decoder_reset(rdec, 0x1100ULL + static_cast<uint64_t>(mode)) == SERVAL_OK);
            for (uint64_t s = 0u; s < 2u; ++s) {
                const size_t sl = pkt_len_for(s);
                fill_payload(spkt, sl, static_cast<uint32_t>(s), 31u);
                CHECK(serval_encoder_add_source(renc, spkt, sl, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s == 0u) {
                    CHECK(serval_decoder_add_source(rdec, s, spkt, sl, SERVAL_HIGH) == SERVAL_OK);
                }
            }
            CHECK(serval_encoder_emit_repair(renc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), rwire.data(), rwire.size(), &rfr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(rdec, rwire.data(), rfr.bytes) == SERVAL_OK);
            CHECK(serval_decoder_pop_recovered(rdec, rpkt, sizeof(rpkt), &out_rpkt) == SERVAL_OK && out_rpkt.seq == 1u);

            // Phase 2: Reset after GF(2^32) promotion, then immediately re-promote at seq = 1 while slots 2..127 are inactive!
            const uint64_t ep2 = 0x2200ULL + static_cast<uint64_t>(mode);
            CHECK(serval_encoder_reset(renc, ep2) == SERVAL_OK);
            CHECK(serval_decoder_reset(rdec, ep2) == SERVAL_OK);
            for (uint64_t s = 0u; s < 2u; ++s) {
                const size_t sl = pkt_len_for(s);
                fill_payload(spkt, sl, static_cast<uint32_t>(s), 47u);
                CHECK(serval_encoder_add_source(renc, spkt, sl, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s == 0u) {
                    CHECK(serval_decoder_add_source(rdec, s, spkt, sl, SERVAL_HIGH) == SERVAL_OK);
                }
            }
            CHECK(serval_encoder_emit_repair(renc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), rwire.data(), rwire.size(), &rfr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(rdec, rwire.data(), rfr.bytes) == SERVAL_OK);
            CHECK(serval_decoder_pop_recovered(rdec, rpkt, sizeof(rpkt), &out_rpkt) == SERVAL_OK && out_rpkt.seq == 1u);

            // Phase 3: Advance to ring boundary (ring_cap - 1 == 127) with active piv_planar[0]!
            for (uint64_t s = 2u; s <= 124u; ++s) {
                const size_t sl = pkt_len_for(s);
                fill_payload(spkt, sl, static_cast<uint32_t>(s), 47u);
                CHECK(serval_encoder_add_source(renc, spkt, sl, SERVAL_HIGH, nullptr) == SERVAL_OK);
                CHECK(serval_decoder_add_source(rdec, s, spkt, sl, SERVAL_HIGH) == SERVAL_OK);
            }
            // mode == 0: drop 125 & 126 (piv_planar[0] live), add_source into 127 (ring_cap - 1) & 128 (slot 0), then recover 125 & 126!
            // mode == 1: drop 125 & 127 (ring_cap - 1 recovered via repair!), add_source into 126 & 128 (slot 0), then recover 125 & 127!
            const uint64_t drop_b = (mode == 0) ? 126u : 127u;
            for (uint64_t s = 125u; s <= 126u; ++s) {
                const size_t sl = pkt_len_for(s);
                fill_payload(spkt, sl, static_cast<uint32_t>(s), 47u);
                CHECK(serval_encoder_add_source(renc, spkt, sl, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s != 125u && s != drop_b) {
                    CHECK(serval_decoder_add_source(rdec, s, spkt, sl, SERVAL_HIGH) == SERVAL_OK);
                }
            }
            CHECK(serval_encoder_emit_repair(renc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), rwire.data(), rwire.size(), &rfr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(rdec, rwire.data(), rfr.bytes) == SERVAL_OK);

            for (uint64_t s = 127u; s <= 128u; ++s) {
                const size_t sl = pkt_len_for(s);
                fill_payload(spkt, sl, static_cast<uint32_t>(s), 47u);
                CHECK(serval_encoder_add_source(renc, spkt, sl, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s != drop_b) {
                    CHECK(serval_decoder_add_source(rdec, s, spkt, sl, SERVAL_HIGH) == SERVAL_OK);
                }
            }
            CHECK(serval_encoder_emit_repair(renc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), rwire.data(), rwire.size(), &rfr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(rdec, rwire.data(), rfr.bytes) == SERVAL_OK);

            uint32_t got_mask = 0u;
            while (serval_decoder_pop_recovered(rdec, rpkt, sizeof(rpkt), &out_rpkt) == SERVAL_OK) {
                const size_t el = pkt_len_for(out_rpkt.seq);
                fill_payload(epkt, el, static_cast<uint32_t>(out_rpkt.seq), 47u);
                CHECK(out_rpkt.bytes == el && std::memcmp(rpkt, epkt, el) == 0);
                if (out_rpkt.seq == 125u) got_mask |= 1u;
                if (out_rpkt.seq == drop_b) got_mask |= 2u;
            }
            CHECK(got_mask == 3u);

            // Drop 129 (slot 1) and recover using repair spanning 126..129 to prove slots 126, 127, and 0 are uncorrupted!
            const size_t l129 = pkt_len_for(129u);
            fill_payload(spkt, l129, 129u, 47u);
            CHECK(serval_encoder_add_source(renc, spkt, l129, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(renc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), rwire.data(), rwire.size(), &rfr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(rdec, rwire.data(), rfr.bytes) == SERVAL_OK);
            CHECK(serval_decoder_pop_recovered(rdec, rpkt, sizeof(rpkt), &out_rpkt) == SERVAL_OK);
            CHECK(out_rpkt.seq == 129u && out_rpkt.bytes == l129 && std::memcmp(rpkt, spkt, l129) == 0);
        }

        serval_encoder_destroy(renc);
        serval_decoder_destroy(rdec);
        std::free(re_buf);
        std::free(rd_buf);
    }

    // 4. Priority UEP regressions: P0-C1 (post-promotion GF8 singleton varlen), P0-C2 (no premature promotion),
    //    P1-C1 (header layout 14..15 CRC, 16..19 LE32 repair_id), P0-05 (session sched_turn),
    //    P1-02 (explicit empty scope -> SERVAL_EMPTY & exact byte max_source_bytes),
    //    P1-03 (non-sticky tail sizing), & P1-04 (peek MED/LOW tier)!
    {
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 256u;
        opts.enable_priority = 1u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf, ews, &enc) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        // P1-02: Only LOW source present -> explicit HIGH_ONLY & HIGH_MED return SERVAL_EMPTY, while NORMAL falls back!
        uint8_t lo0[40]{};
        fill_payload(lo0, sizeof(lo0), 0u, 2u);
        CHECK(serval_encoder_add_source(enc, lo0, sizeof(lo0), SERVAL_LOW, nullptr) == SERVAL_OK);
        uint8_t wire[300]{};
        serval_frame_t fr{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_HIGH_ONLY, 0u, 0u}), wire, sizeof(wire), &fr) == SERVAL_EMPTY);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_HIGH_MED, 0u, 0u}), wire, sizeof(wire), &fr) == SERVAL_EMPTY);

        // P1-03: Sizing TAIL with capacity=0 returns SERVAL_SIZE without latching tail_mode!
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wire, 0u, &fr) == SERVAL_SIZE);
        CHECK(fr.bytes > 20u && fr.bytes <= max_rep);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), wire, sizeof(wire), &fr) == SERVAL_OK);
        // Header byte 0 hi-nibble == 0xB0 (GF(2^8) NormCauchy, NOT promoted to 0xA0 GF(2^32)!) and bytes 16..19 == LE32(0)!
        CHECK((wire[0] & 0xF0u) == 0xB0u);
        CHECK(wire[16] == 0u && wire[17] == 0u && wire[18] == 1u && wire[19] == 0u);
        // P1-C1: Corrupting header CRC16 (bytes 14..15) or repair_id (bytes 16..19) fails closed with SERVAL_INVALID!
        {
            uint8_t bad_crc[300]{};
            std::memcpy(bad_crc, wire, fr.bytes);
            bad_crc[14] ^= 0x01u;
            CHECK(serval_decoder_add_repair(dec, bad_crc, fr.bytes) == SERVAL_INCONSISTENT);
            uint8_t bad_id[300]{};
            std::memcpy(bad_id, wire, fr.bytes);
            bad_id[16] = 75u; // > 73 canonical GF(2^8) row bound (PriorityWidth128 74x128)
            CHECK(serval_decoder_add_repair(dec, bad_id, fr.bytes) == SERVAL_INCONSISTENT);
        }

        // P0-05: 1-repair-per-source NORMAL cadence with HIGH+MED+LOW present cycles HIGH_ONLY -> HIGH_MED -> ALL (never starves LOW!)
        CHECK(serval_encoder_reset(enc, 5u) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec, 5u) == SERVAL_OK);
        uint8_t hi_p[19]{}, med_p[27]{}, lo_p[35]{};
        fill_payload(hi_p, sizeof(hi_p), 0u, 0u);
        fill_payload(med_p, sizeof(med_p), 1u, 1u);
        fill_payload(lo_p, sizeof(lo_p), 2u, 2u);
        CHECK(serval_encoder_add_source(enc, hi_p, sizeof(hi_p), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, med_p, sizeof(med_p), SERVAL_MED, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc, lo_p, sizeof(lo_p), SERVAL_LOW, nullptr) == SERVAL_OK);
        // Decoder receives 0 (HIGH) and 1 (MED), while 2 (LOW) is erased!
        CHECK(serval_decoder_add_source(dec, 0u, hi_p, sizeof(hi_p), SERVAL_HIGH) == SERVAL_OK);
        CHECK(serval_decoder_add_source(dec, 1u, med_p, sizeof(med_p), SERVAL_MED) == SERVAL_OK);

        size_t seen_bytes[3]{};
        uint8_t seen_hdr0[3]{};
        uint8_t step2_wire[300]{};
        serval_frame_t step2_fr{};
        for (uint32_t step = 0u; step < 3u; ++step) {
            uint8_t extra[12]{};
            fill_payload(extra, sizeof(extra), 3u + step, 0u);
            CHECK(serval_encoder_add_source(enc, extra, sizeof(extra), SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_decoder_add_source(dec, 3u + step, extra, sizeof(extra), SERVAL_HIGH) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_NORMAL, 0u, 0u}), wire, sizeof(wire), &fr) == SERVAL_OK);
            seen_bytes[step] = fr.bytes;
            seen_hdr0[step] = wire[0];
            if (step == 2u) {
                std::memcpy(step2_wire, wire, fr.bytes);
                step2_fr = fr;
            }
        }
        // Step 0 = HIGH_ONLY (0x04 bit, max payload 19B < Step 1 = HIGH_MED 27B < Step 2 = ALL 35B)!
        CHECK((seen_hdr0[0] & 0x04u) != 0u);
        CHECK((seen_hdr0[1] & 0x08u) != 0u);
        CHECK((seen_hdr0[2] & 0x08u) != 0u && (seen_hdr0[2] & 0x03u) == 0u);
        CHECK(seen_bytes[0] < seen_bytes[1] && seen_bytes[1] < seen_bytes[2]);
        // Feeding ONLY the 3rd (ALL-tier) repair recovers erased LOW packet seq=2!
        CHECK(serval_decoder_add_repair(dec, step2_wire, step2_fr.bytes) == SERVAL_OK);
        {
            serval_packet_t lpk{};
            uint8_t lout[64]{};
            CHECK(serval_decoder_pop_recovered(dec, lout, sizeof(lout), &lpk) == SERVAL_OK);
            CHECK(lpk.seq == 2u && lpk.bytes == sizeof(lo_p) && lpk.priority == SERVAL_LOW);
            CHECK(std::memcmp(lout, lo_p, sizeof(lo_p)) == 0);
        }

        // P0-C2, P0-C1, P1-02 (exact byte cap), & P1-04 (peek MED/LOW):
        CHECK(serval_encoder_reset(enc, 9u) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec, 9u) == SERVAL_OK);
        // Advance encoder & decoder past W=64 so seq=0..1 are expired
        uint8_t dummy[16]{};
        uint8_t old_tail_wire[300]{};
        serval_frame_t old_tail_fr{};
        for (uint32_t s = 0u; s < 105u; ++s) {
            fill_payload(dummy, sizeof(dummy), s, 0u);
            CHECK(serval_encoder_add_source(enc, dummy, sizeof(dummy), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s == 1u) {
                // Capture a genuine GF(2^32) tail packet at end=2 in a separate temporary encoder so main enc stays GF(2^8)!
                serval_encoder_t* t_enc = nullptr;
                void* t_ebuf = alloc_aligned64(ews);
                TestStreamSetup topts = opts;
                topts.epoch = 9u;
                CHECK(test_enc_create(&topts, t_ebuf, ews, &t_enc) == SERVAL_OK);
                uint8_t d0[16]{}, d1[16]{};
                fill_payload(d0, sizeof(d0), 0u, 0u);
                fill_payload(d1, sizeof(d1), 1u, 0u);
                CHECK(serval_encoder_add_source(t_enc, d0, sizeof(d0), SERVAL_HIGH, nullptr) == SERVAL_OK);
                CHECK(serval_encoder_add_source(t_enc, d1, sizeof(d1), SERVAL_HIGH, nullptr) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(t_enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), old_tail_wire, sizeof(old_tail_wire), &old_tail_fr) == SERVAL_OK);
                serval_encoder_destroy(t_enc);
                std::free(t_ebuf);
            }
            CHECK(serval_decoder_add_source(dec, s, dummy, sizeof(dummy), SERVAL_HIGH) == SERVAL_OK);
        }
        // P0-C2: Feed expired GF(2^32) repair (end=2 <= 70-64=6) -> returns SERVAL_EXPIRED without promoting decoder!
        CHECK(serval_decoder_add_repair(dec, old_tail_wire, old_tail_fr.bytes - 4u) == SERVAL_SIZE);
        CHECK(serval_decoder_add_repair(dec, old_tail_wire, old_tail_fr.bytes) == SERVAL_EXPIRED);
        // Verify decoder still accepts GF(2^8) repair cleanly!
        uint8_t s105_med[23]{};
        fill_payload(s105_med, sizeof(s105_med), 105u, 1u);
        CHECK(serval_encoder_add_source(enc, s105_med, sizeof(s105_med), SERVAL_MED, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_HIGH_MED, 0u, 0u}), wire, sizeof(wire), &fr) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, wire, fr.bytes) == SERVAL_OK);
        // P1-04: Peek on seq=105 MUST report SERVAL_MED!
        serval_packet_t pk{};
        CHECK(serval_decoder_peek_recovered(dec, &pk) == SERVAL_OK);
        CHECK(pk.seq == 105u && pk.bytes == sizeof(s105_med) && pk.priority == SERVAL_MED);
        uint8_t out[256]{};
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pk) == SERVAL_OK);
        CHECK(std::memcmp(out, s105_med, sizeof(s105_med)) == 0);

        // Now promote decoder via valid SERVAL_TAIL, then test P1-02 (5-byte HIGH excluded by max_source_bytes=2 in GF32!)
        // AND P0-C1 (post-promotion GF(2^8) singleton varlen recovery from a non-tail GF(2^8) peer encoder!)
        serval_encoder_t* gf8_peer = nullptr;
        void* peer_ebuf = alloc_aligned64(ews);
        TestStreamSetup popts = opts;
        popts.epoch = 9u;
        CHECK(test_enc_create(&popts, peer_ebuf, ews, &gf8_peer) == SERVAL_OK);
        for (uint32_t s = 0u; s < 105u; ++s) {
            fill_payload(dummy, sizeof(dummy), s, 0u);
            CHECK(serval_encoder_add_source(gf8_peer, dummy, sizeof(dummy), SERVAL_HIGH, nullptr) == SERVAL_OK);
        }
        CHECK(serval_encoder_add_source(gf8_peer, s105_med, sizeof(s105_med), SERVAL_MED, nullptr) == SERVAL_OK);

        // Promote `enc` & `dec` to GF(2^32) at seq=106 (5-byte HIGH packet)
        const uint8_t hi5[5] = {0x11u, 0x22u, 0x33u, 0x44u, 0x55u};
        CHECK(serval_encoder_add_source(enc, hi5, sizeof(hi5), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(gf8_peer, hi5, sizeof(hi5), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), wire, sizeof(wire), &fr) == SERVAL_OK);
        // P1-02: In GF(2^32), span=1 (only seq=106, 5 bytes) with max_source_bytes=2 MUST return SERVAL_EMPTY!
        serval_frame_t empty_fr{};
        uint8_t tmp_w[300]{};
        CHECK(serval_encoder_emit_repair(enc, tmp_req(serval_request_t{SERVAL_HIGH_ONLY, 1u, 2u}), tmp_w, sizeof(tmp_w), &empty_fr) == SERVAL_EMPTY);

        // Deliver tail repair to promote `dec` to GF(2^32) and recover seq=106
        CHECK(serval_decoder_add_repair(dec, wire, fr.bytes) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pk) == SERVAL_OK);
        CHECK(pk.seq == 106u && pk.bytes == 5u && std::memcmp(out, hi5, 5u) == 0);

        // P0-C1: Now `dec` is promoted to GF(2^32) (`unit_b == 4`), while `gf8_peer` emits a GF(2^8) (`pkt_unit_b == 1`)
        // singleton variable-length repair for seq=107 (`13 B` HIGH packet)!
        uint8_t hi13[13]{};
        fill_payload(hi13, sizeof(hi13), 107u, 0u);
        CHECK(serval_encoder_add_source(gf8_peer, hi13, sizeof(hi13), SERVAL_HIGH, nullptr) == SERVAL_OK);
        uint8_t gf8_wire[300]{};
        serval_frame_t gf8_fr{};
        CHECK(serval_encoder_emit_repair(gf8_peer, tmp_req(serval_request_t{SERVAL_HIGH_ONLY, 1u, 0u}), gf8_wire, sizeof(gf8_wire), &gf8_fr) == SERVAL_OK);
        CHECK((gf8_wire[0] & 0xF0u) == 0xB0u); // strictly GF(2^8) NormCauchy packet!
        CHECK(serval_decoder_add_repair(dec, gf8_wire, gf8_fr.bytes) == SERVAL_OK);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pk) == SERVAL_OK);
        CHECK(pk.seq == 107u && pk.bytes == 13u && pk.priority == SERVAL_HIGH);
        CHECK(std::memcmp(out, hi13, 13u) == 0);

        serval_encoder_destroy(gf8_peer);
        std::free(peer_ebuf);
        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 5. R2-S1-1: Equation-level rejections (INCONSISTENT, NEED_DRAIN, CAPACITY_EXCEEDED) on valid-CRC GF(2^32)
    //    repair frames MUST leave a GF(2^8) Priority UEP decoder 100% unpromoted and bit-exact
    //    (including direct internal state/field/stride/watermark verification, >61 B multi-SIMD-block
    //    payload recovery memcmps, inactive-slot watermarks, and post-promotion NEED_DRAIN!).
    {
        using namespace serval::v2;
        using namespace serval::v2::stream;

        auto payload_len_for = [](uint32_t idx) noexcept -> size_t {
            static constexpr size_t kLens[3] = {73u, 131u, 199u};  // All > 61 B -> distinct GF8 (128/192/256 B) vs GF32 (64 B/plane) watermarks!
            return kLens[idx % 3u];
        };

        uint8_t p[160][208]{};
        for (uint32_t i = 0u; i < 160u; ++i) {
            fill_payload(p[i], payload_len_for(i), i, i % 3u);
        }

        // Part A: Direct internal `UepDecoder` state & watermark inspection across all 3 rollback paths!
        {
            InternalStreamOptions iopts{};
            iopts.profile = SERVAL_WIRE_V2_STREAM_UEP;
            iopts.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
            iopts.w = 64u;                  // ring_cap = round_up_pow2(64 + 4 + 64) = 256 > deliv_cap = 146!
            iopts.packet_bytes = 256u;
            iopts.max_source_bytes = 256u;
            iopts.u_cap = 2u;
            iopts.v_max = 128u;
            iopts.reorder_capacity = 4u;
            iopts.pending_capacity = 0u;
            iopts.session_epoch = 33u;
            iopts.isa = SERVAL_AUTO;

            size_t uews = 0u, udws = 0u;
            CHECK(uep_encoder_workspace_bytes(&iopts, &uews) == SERVAL_OK);
            CHECK(uep_decoder_workspace_bytes(&iopts, &udws) == SERVAL_OK);
            void* ueb_gf8 = alloc_aligned64(uews);
            void* ueb_tail = alloc_aligned64(uews);
            void* udb = alloc_aligned64(udws);
            UepEncoder* uenc_gf8 = nullptr;
            UepEncoder* uenc_tail = nullptr;
            UepDecoder* udec = nullptr;
            CHECK(uep_encoder_create(&iopts, ueb_gf8, uews, &uenc_gf8) == SERVAL_OK);
            CHECK(uep_encoder_create(&iopts, ueb_tail, uews, &uenc_tail) == SERVAL_OK);
            CHECK(uep_decoder_create(&iopts, udb, udws, &udec) == SERVAL_OK);

            struct PromoSnap {
                bool promoted = false;
                uint32_t fk = 0u;
                size_t plane_stride = 0u;
                uint16_t work_prev_qsimd = 0u;
                uint32_t ring_cap = 0u;
                uint8_t piv_xor[2]{};
                uint16_t piv_qs[2]{};
                std::vector<uint16_t> ring_qs;
            };
            auto capture_snap = [&](const UepDecoder* d) -> PromoSnap {
                PromoSnap s;
                uep_test_get_promo_state(d, s.promoted, s.fk, s.plane_stride, s.work_prev_qsimd, s.ring_cap);
                for (uint32_t r = 0u; r < 2u; ++r) {
                    uep_test_get_pivot_meta(d, r, s.piv_xor[r], s.piv_qs[r]);
                }
                s.ring_qs.resize(s.ring_cap);
                for (uint32_t rsl = 0u; rsl < s.ring_cap; ++rsl) {
                    s.ring_qs[rsl] = uep_test_get_ring_qsimd(d, rsl);
                }
                return s;
            };
            auto assert_snap_equal_and_gf8 = [&](const PromoSnap& pre, const PromoSnap& post) {
                CHECK(!pre.promoted && !post.promoted);
                CHECK(pre.fk == 2u && post.fk == 2u);  // UepFieldKind::Gf8Cauchy == 2u (vs Gf32 == 0u!)
                CHECK(pre.plane_stride == 512u && post.plane_stride == 512u);  // GF32 promoted stride would be 128u!
                CHECK(pre.work_prev_qsimd == post.work_prev_qsimd);
                CHECK(pre.ring_cap == 256u && post.ring_cap == 256u);
                for (uint32_t r = 0u; r < 2u; ++r) {
                    CHECK(pre.piv_xor[r] == post.piv_xor[r]);
                    CHECK(pre.piv_qs[r] == post.piv_qs[r]);
                }
                CHECK(pre.ring_qs == post.ring_qs);  // Active AND inactive ring slot watermarks bit-exact!
            };

            uint8_t w_gf8[512]{}, w_tail[512]{}, w_bad[512]{}, out_b[256]{};
            size_t n_gf8 = 0u, n_tail = 0u, out_n = 0u;
            uint64_t out_s = 0u;
            serval_uep_tier_t out_t = SERVAL_UEP_TIER_HIGH;

            // (A1) INCONSISTENT_EQUATION rollback with >61 B payloads (73 B, 131 B, 199 B) & active + inactive slots!
            for (uint32_t i = 0u; i < 3u; ++i) {
                const serval_uep_tier_t tr = (i < 2u) ? SERVAL_UEP_TIER_HIGH : SERVAL_UEP_TIER_LOW;
                CHECK(uep_encoder_add_source(uenc_gf8,  i, tr, p[i], payload_len_for(i)) == SERVAL_OK);
                CHECK(uep_encoder_add_source(uenc_tail, i, tr, p[i], payload_len_for(i)) == SERVAL_OK);
            }
            CHECK(uep_decoder_add_source(udec, 0u, SERVAL_UEP_TIER_HIGH, p[0], payload_len_for(0u)) == SERVAL_OK);
            const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
            const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
            CHECK(uep_encoder_emit_request(uenc_gf8, &req_all, w_gf8, sizeof(w_gf8), &n_gf8) == SERVAL_OK);
            CHECK((w_gf8[0] & 0xF0u) == 0xB0u);
            CHECK(uep_decoder_add_repair_wire(udec, w_gf8, n_gf8) == SERVAL_OK);

            // Active ring slot 0 has 73 B -> q_simd = 128 B; active pivot row 0 has 199 B -> q_simd = 256 B; pivot row 1 is inactive!
            const PromoSnap snap_a_pre = capture_snap(udec);
            CHECK(snap_a_pre.ring_qs[0] == 128u);
            CHECK(snap_a_pre.piv_qs[0] == 256u);

            CHECK(uep_encoder_emit_request(uenc_tail, &req_tail, w_tail, sizeof(w_tail), &n_tail) == SERVAL_OK);
            CHECK((w_tail[0] & 0xF0u) == 0xA0u);
            std::memcpy(w_bad, w_tail, n_tail);
            w_bad[20] ^= 0xFFu;  // Valid 20B CRC-16, corrupted GF(2^32) body -> fails post-promotion unpack!
            CHECK(uep_decoder_add_repair_wire(udec, w_bad, n_tail) == SERVAL_INCONSISTENT);

            const PromoSnap snap_a_post = capture_snap(udec);
            assert_snap_equal_and_gf8(snap_a_pre, snap_a_post);

            CHECK(uep_encoder_emit_request(uenc_gf8, &req_all, w_gf8, sizeof(w_gf8), &n_gf8) == SERVAL_OK);
            CHECK(uep_decoder_add_repair_wire(udec, w_gf8, n_gf8) == SERVAL_OK);
            uint32_t rec_mask_a = 0u;
            for (uint32_t k = 0u; k < 2u; ++k) {
                CHECK(uep_decoder_pop_recovered(udec, &out_s, &out_t, out_b, sizeof(out_b), &out_n) == SERVAL_OK);
                CHECK((out_s == 1u || out_s == 2u) && out_n == payload_len_for(static_cast<uint32_t>(out_s)));
                CHECK(out_t == ((out_s == 1u) ? SERVAL_UEP_TIER_HIGH : SERVAL_UEP_TIER_LOW));
                CHECK(std::memcmp(out_b, p[out_s], out_n) == 0);
                rec_mask_a |= (1u << out_s);
            }
            CHECK(rec_mask_a == 0x06u);

            // (A2) CAPACITY_EXCEEDED (`u_cap = 2`) rollback with direct before/after state & watermark equality!
            CHECK(uep_encoder_reset(uenc_gf8,  44u) == SERVAL_OK);
            CHECK(uep_encoder_reset(uenc_tail, 44u) == SERVAL_OK);
            CHECK(uep_decoder_reset(udec,      44u) == SERVAL_OK);
            for (uint32_t s = 0u; s < 4u; ++s) {
                CHECK(uep_encoder_add_source(uenc_gf8,  s, SERVAL_UEP_TIER_HIGH, p[s], payload_len_for(s)) == SERVAL_OK);
                CHECK(uep_encoder_add_source(uenc_tail, s, SERVAL_UEP_TIER_HIGH, p[s], payload_len_for(s)) == SERVAL_OK);
            }
            CHECK(uep_decoder_add_source(udec, 3u, SERVAL_UEP_TIER_HIGH, p[3], payload_len_for(3u)) == SERVAL_OK);
            const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};
            for (uint32_t r = 0u; r < 2u; ++r) {
                CHECK(uep_encoder_emit_request(uenc_gf8, &req_ho, w_gf8, sizeof(w_gf8), &n_gf8) == SERVAL_OK);
                CHECK(uep_decoder_add_repair_wire(udec, w_gf8, n_gf8) == SERVAL_OK);
            }
            CHECK(uep_encoder_add_source(uenc_gf8,  4u, SERVAL_UEP_TIER_HIGH, p[4], payload_len_for(4u)) == SERVAL_OK);
            CHECK(uep_encoder_add_source(uenc_tail, 4u, SERVAL_UEP_TIER_HIGH, p[4], payload_len_for(4u)) == SERVAL_OK);
            CHECK(uep_encoder_emit_request(uenc_tail, &req_tail, w_tail, sizeof(w_tail), &n_tail) == SERVAL_OK);
            CHECK((w_tail[0] & 0xF0u) == 0xA0u);

            const PromoSnap snap_b_pre = capture_snap(udec);
            CHECK(uep_decoder_add_repair_wire(udec, w_tail, n_tail) == SERVAL_CAPACITY);
            const PromoSnap snap_b_post = capture_snap(udec);
            assert_snap_equal_and_gf8(snap_b_pre, snap_b_post);

            CHECK(uep_decoder_add_source(udec, 4u, SERVAL_UEP_TIER_HIGH, p[4], payload_len_for(4u)) == SERVAL_OK);
            CHECK(uep_decoder_add_source(udec, 2u, SERVAL_UEP_TIER_HIGH, p[2], payload_len_for(2u)) == SERVAL_OK);
            uint32_t rec_mask_b = 0u;
            for (uint32_t k = 0u; k < 2u; ++k) {
                CHECK(uep_decoder_pop_recovered(udec, &out_s, &out_t, out_b, sizeof(out_b), &out_n) == SERVAL_OK);
                CHECK(out_s < 2u && out_n == payload_len_for(static_cast<uint32_t>(out_s)));
                CHECK(std::memcmp(out_b, p[out_s], out_n) == 0);
                rec_mask_b |= (1u << out_s);
            }
            CHECK(rec_mask_b == 0x03u);

            // (A3) PRE-PROMOTION NEED_DRAIN PREFLIGHT INVARIANT (`W = 64 -> ring_cap = 256, deliv_cap = 146, u_cap = 2`):
            //      Fill 144 delivery slots (`seq = 0..143`) so `deliv_count + u_cap == 146 == deliv_cap`.
            //      Post-promotion NEED_DRAIN is unreachable by construction because preflight checks
            //      `deliv_count + u_cap >= deliv_cap` (line 2953) and `ring_cap >= keep_span + 64` (line 2994)
            //      intercept all drain conditions prior to `promote_uep_decoder_gf8_to_gf32`, preserving GF(2^8) state!
            CHECK(uep_encoder_reset(uenc_gf8,  55u) == SERVAL_OK);
            CHECK(uep_encoder_reset(uenc_tail, 55u) == SERVAL_OK);
            CHECK(uep_decoder_reset(udec,      55u) == SERVAL_OK);
            const serval_request_t req_ho1{SERVAL_HIGH_ONLY, 1u, 0u};
            const serval_request_t req_tail1{SERVAL_TAIL, 1u, 0u};
            for (uint32_t s = 0u; s < 144u; ++s) {
                CHECK(uep_encoder_add_source(uenc_gf8,  s, SERVAL_UEP_TIER_HIGH, p[s], payload_len_for(s)) == SERVAL_OK);
                CHECK(uep_encoder_add_source(uenc_tail, s, SERVAL_UEP_TIER_HIGH, p[s], payload_len_for(s)) == SERVAL_OK);
                CHECK(uep_encoder_emit_request(uenc_gf8, &req_ho1, w_gf8, sizeof(w_gf8), &n_gf8) == SERVAL_OK);
                CHECK(uep_decoder_add_repair_wire(udec, w_gf8, n_gf8) == SERVAL_OK);
            }
            const UepDecoderStats st_before_drain = uep_decoder_get_stats(udec);
            CHECK(st_before_drain.pending_deliveries == 144u);
            CHECK(st_before_drain.delivery_overflows == 0u);

            // Add seq = 144 (`146 < ring_cap = 256` -> NOT blocked by pre-promotion ring pin!)
            CHECK(uep_encoder_add_source(uenc_gf8,  144u, SERVAL_UEP_TIER_HIGH, p[144], payload_len_for(144u)) == SERVAL_OK);
            CHECK(uep_encoder_add_source(uenc_tail, 144u, SERVAL_UEP_TIER_HIGH, p[144], payload_len_for(144u)) == SERVAL_OK);
            CHECK(uep_encoder_emit_request(uenc_gf8,  &req_ho1,   w_gf8,  sizeof(w_gf8),  &n_gf8)  == SERVAL_OK);
            CHECK(uep_encoder_emit_request(uenc_tail, &req_tail1, w_tail, sizeof(w_tail), &n_tail) == SERVAL_OK);
            CHECK((w_tail[0] & 0xF0u) == 0xA0u);

            const PromoSnap snap_c_pre = capture_snap(udec);
            // Note (P2-S1-2): Because pre-promotion preflight checks `deliv_count + u_cap >= deliv_cap` (line 2953)
            // and `ring_cap = round_up_pow2(w + reorder_cap + 64) > keep_span` (line 2994), ALL reachable NEED_DRAIN
            // rejections are provably intercepted pre-promotion (`144 + 2 >= 146`), leaving GF(2^8) state untouched!
            CHECK(uep_decoder_add_repair_wire(udec, w_tail, n_tail) == SERVAL_DRAIN);
            const PromoSnap snap_c_post = capture_snap(udec);
            assert_snap_equal_and_gf8(snap_c_pre, snap_c_post);

            // Drain 1 slot, feed the unpromoted GF(2^8) repair for seq=144, and verify ALL 145 recovered payloads (seq=0..144) byte-for-byte!
            CHECK(uep_decoder_pop_recovered(udec, &out_s, &out_t, out_b, sizeof(out_b), &out_n) == SERVAL_OK);
            CHECK(out_s == 0u && out_n == payload_len_for(0u) && std::memcmp(out_b, p[0], out_n) == 0);
            CHECK(uep_decoder_add_repair_wire(udec, w_gf8, n_gf8) == SERVAL_OK);
            for (uint32_t expect_s = 1u; expect_s <= 144u; ++expect_s) {
                CHECK(uep_decoder_pop_recovered(udec, &out_s, &out_t, out_b, sizeof(out_b), &out_n) == SERVAL_OK);
                CHECK(out_s == expect_s && out_n == payload_len_for(expect_s));
                CHECK(std::memcmp(out_b, p[expect_s], out_n) == 0);
            }
            CHECK(uep_decoder_pop_recovered(udec, &out_s, &out_t, out_b, sizeof(out_b), &out_n) == SERVAL_EMPTY);

            // (A4) Post-promotion multi-pivot forward-elimination `abort_all_tentative` rollback!
            //      3 lost HIGH packets {seq=0 (73 B), seq=1 (131 B), seq=2 (199 B)} + known seq=3 (73 B)
            //      with 2 valid GF(2^8) pivots {P0, P1}; a corrupted GF(2^32) repair (`n_unk == 3 > 1`)
            //      promotes to GF(2^32), eliminates P0 & P1 down to `work_nnz == 1`, fails unpack at line 3444,
            //      and executes `abort_all_tentative(true)` -> restoring GF(2^8) state & watermarks bit-for-bit!
            CHECK(uep_encoder_reset(uenc_gf8,  66u) == SERVAL_OK);
            CHECK(uep_encoder_reset(uenc_tail, 66u) == SERVAL_OK);
            CHECK(uep_decoder_reset(udec,      66u) == SERVAL_OK);
            for (uint32_t i = 0u; i < 4u; ++i) {
                CHECK(uep_encoder_add_source(uenc_gf8,  i, SERVAL_UEP_TIER_HIGH, p[i], payload_len_for(i)) == SERVAL_OK);
                CHECK(uep_encoder_add_source(uenc_tail, i, SERVAL_UEP_TIER_HIGH, p[i], payload_len_for(i)) == SERVAL_OK);
            }
            CHECK(uep_decoder_add_source(udec, 3u, SERVAL_UEP_TIER_HIGH, p[3], payload_len_for(3u)) == SERVAL_OK);
            for (uint32_t r = 0u; r < 2u; ++r) {
                CHECK(uep_encoder_emit_request(uenc_gf8, &req_ho, w_gf8, sizeof(w_gf8), &n_gf8) == SERVAL_OK);
                CHECK(uep_decoder_add_repair_wire(udec, w_gf8, n_gf8) == SERVAL_OK);
            }

            CHECK(uep_encoder_emit_request(uenc_tail, &req_tail, w_tail, sizeof(w_tail), &n_tail) == SERVAL_OK);
            CHECK((w_tail[0] & 0xF0u) == 0xA0u);
            std::memcpy(w_bad, w_tail, n_tail);
            w_bad[20] ^= 0xFFu;
            const PromoSnap snap_d_pre = capture_snap(udec);
            CHECK(uep_decoder_add_repair_wire(udec, w_bad, n_tail) == SERVAL_INCONSISTENT);
            const PromoSnap snap_d_post = capture_snap(udec);
            assert_snap_equal_and_gf8(snap_d_pre, snap_d_post);

            CHECK(uep_encoder_emit_request(uenc_gf8, &req_ho, w_gf8, sizeof(w_gf8), &n_gf8) == SERVAL_OK);
            CHECK(uep_decoder_add_repair_wire(udec, w_gf8, n_gf8) == SERVAL_OK);
            uint32_t rec_mask_d = 0u;
            for (uint32_t k = 0u; k < 3u; ++k) {
                CHECK(uep_decoder_pop_recovered(udec, &out_s, &out_t, out_b, sizeof(out_b), &out_n) == SERVAL_OK);
                CHECK(out_s < 3u && out_n == payload_len_for(static_cast<uint32_t>(out_s)));
                CHECK(std::memcmp(out_b, p[out_s], out_n) == 0);
                rec_mask_d |= (1u << out_s);
            }
            CHECK(rec_mask_d == 0x07u);

            uep_encoder_destroy(uenc_tail);
            uep_encoder_destroy(uenc_gf8);
            uep_decoder_destroy(udec);
            std::free(ueb_tail);
            std::free(ueb_gf8);
            std::free(udb);
        }

        // Part B: End-to-end public C99 ABI (`serval_decoder_*`) verification across all 3 rollback paths with >61 B payloads!
        TestStreamSetup opts;
        test_setup_default(&opts);
        opts.window_packets = 64u;
        opts.max_packet_bytes = 256u;
        opts.enable_priority = 1u;
        opts.max_active_erasures = 2u;
        opts.reorder_packets = 4u;
        opts.pending_repairs = 0u;
        opts.epoch = 33u;

        size_t ews = 0u, dws = 0u, max_rep = 0u;
        CHECK(test_enc_ws_bytes(&opts, &ews) == SERVAL_OK);
        CHECK(test_dec_ws_bytes(&opts, &dws) == SERVAL_OK);
        CHECK(test_rep_max_bytes(&opts, &max_rep) == SERVAL_OK);

        void* ebuf_tail = alloc_aligned64(ews);
        void* ebuf_gf8 = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(dws);
        serval_encoder_t* enc_tail = nullptr;
        serval_encoder_t* enc_gf8 = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(test_enc_create(&opts, ebuf_tail, ews, &enc_tail) == SERVAL_OK);
        CHECK(test_enc_create(&opts, ebuf_gf8, ews, &enc_gf8) == SERVAL_OK);
        CHECK(test_dec_create(&opts, dbuf, dws, &dec) == SERVAL_OK);

        uint8_t gf8_rep0[512]{}, gf8_rep1[512]{}, tail_wire[512]{}, bad_body[512]{}, out[256]{};
        serval_frame_t gf8_fr0{}, gf8_fr1{}, tail_fr{};
        serval_packet_t pk{};

        // (B1) SERVAL_INCONSISTENT + exact payload memcmp on both >61 B recovered packets!
        for (uint32_t i = 0u; i < 3u; ++i) {
            const serval_priority_t pr = (i < 2u) ? SERVAL_HIGH : SERVAL_LOW;
            CHECK(serval_encoder_add_source(enc_tail, p[i], payload_len_for(i), pr, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc_gf8, p[i], payload_len_for(i), pr, nullptr) == SERVAL_OK);
        }
        CHECK(serval_decoder_add_source(dec, 0u, p[0], payload_len_for(0u), SERVAL_HIGH) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc_gf8, tmp_req(serval_request_t{SERVAL_ALL, 0u, 0u}), gf8_rep0, sizeof(gf8_rep0), &gf8_fr0) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, gf8_rep0, gf8_fr0.bytes) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc_tail, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), tail_wire, sizeof(tail_wire), &tail_fr) == SERVAL_OK);
        std::memcpy(bad_body, tail_wire, tail_fr.bytes);
        bad_body[20] ^= 0xFFu;
        CHECK(serval_decoder_add_repair(dec, bad_body, tail_fr.bytes) == SERVAL_INCONSISTENT);
        CHECK(serval_encoder_emit_repair(enc_gf8, tmp_req(serval_request_t{SERVAL_ALL, 0u, 0u}), gf8_rep1, sizeof(gf8_rep1), &gf8_fr1) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, gf8_rep1, gf8_fr1.bytes) == SERVAL_OK);
        uint32_t mask_b1 = 0u;
        for (uint32_t k = 0u; k < 2u; ++k) {
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pk) == SERVAL_OK);
            CHECK((pk.seq == 1u || pk.seq == 2u) && pk.bytes == payload_len_for(static_cast<uint32_t>(pk.seq)));
            CHECK(std::memcmp(out, p[pk.seq], pk.bytes) == 0);
            mask_b1 |= (1u << pk.seq);
        }
        CHECK(mask_b1 == 0x06u);

        // (B2) SERVAL_CAPACITY + exact payload memcmp!
        CHECK(serval_encoder_reset(enc_tail, 44u) == SERVAL_OK);
        CHECK(serval_encoder_reset(enc_gf8,  44u) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec,      44u) == SERVAL_OK);
        for (uint32_t s = 0u; s < 4u; ++s) {
            CHECK(serval_encoder_add_source(enc_tail, p[s], payload_len_for(s), SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc_gf8, p[s], payload_len_for(s), SERVAL_HIGH, nullptr) == SERVAL_OK);
        }
        CHECK(serval_decoder_add_source(dec, 3u, p[3], payload_len_for(3u), SERVAL_HIGH) == SERVAL_OK);
        for (uint32_t r = 0u; r < 2u; ++r) {
            CHECK(serval_encoder_emit_repair(enc_gf8, tmp_req(serval_request_t{SERVAL_HIGH_ONLY, 0u, 0u}), gf8_rep0, sizeof(gf8_rep0), &gf8_fr0) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, gf8_rep0, gf8_fr0.bytes) == SERVAL_OK);
        }
        CHECK(serval_encoder_add_source(enc_tail, p[4], payload_len_for(4u), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc_gf8, p[4], payload_len_for(4u), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc_tail, tmp_req(serval_request_t{SERVAL_TAIL, 0u, 0u}), tail_wire, sizeof(tail_wire), &tail_fr) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, tail_wire, tail_fr.bytes) == SERVAL_CAPACITY);
        CHECK(serval_decoder_add_source(dec, 4u, p[4], payload_len_for(4u), SERVAL_HIGH) == SERVAL_OK);
        CHECK(serval_decoder_add_source(dec, 2u, p[2], payload_len_for(2u), SERVAL_HIGH) == SERVAL_OK);
        uint32_t got_mask = 0u;
        for (uint32_t k = 0u; k < 2u; ++k) {
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pk) == SERVAL_OK);
            CHECK(pk.seq < 2u && pk.bytes == payload_len_for(static_cast<uint32_t>(pk.seq)));
            CHECK(std::memcmp(out, p[pk.seq], pk.bytes) == 0);
            got_mask |= (1u << pk.seq);
        }
        CHECK(got_mask == 0x03u);

        // (B3) Pre-promotion SERVAL_DRAIN preflight invariant at seq = 144 (`deliv_count + u_cap == 146 == deliv_cap`), verifying all 145 recovered payloads!
        CHECK(serval_encoder_reset(enc_tail, 55u) == SERVAL_OK);
        CHECK(serval_encoder_reset(enc_gf8,  55u) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec,      55u) == SERVAL_OK);
        for (uint32_t s = 0u; s < 144u; ++s) {
            CHECK(serval_encoder_add_source(enc_tail, p[s], payload_len_for(s), SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc_gf8, p[s], payload_len_for(s), SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc_gf8, tmp_req(serval_request_t{SERVAL_HIGH_ONLY, 1u, 0u}), gf8_rep0, sizeof(gf8_rep0), &gf8_fr0) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, gf8_rep0, gf8_fr0.bytes) == SERVAL_OK);
        }
        CHECK(serval_encoder_add_source(enc_tail, p[144], payload_len_for(144u), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_add_source(enc_gf8, p[144], payload_len_for(144u), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc_gf8, tmp_req(serval_request_t{SERVAL_HIGH_ONLY, 1u, 0u}), gf8_rep0, sizeof(gf8_rep0), &gf8_fr0) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc_tail, tmp_req(serval_request_t{SERVAL_TAIL,      1u, 0u}), tail_wire, sizeof(tail_wire), &tail_fr) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, tail_wire, tail_fr.bytes) == SERVAL_DRAIN);
        serval_stats_t cstats{};
        CHECK(serval_decoder_stats(dec, &cstats) == SERVAL_OK);
        CHECK(cstats.queued == 144u);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pk) == SERVAL_OK);
        CHECK(pk.seq == 0u && pk.bytes == payload_len_for(0u) && std::memcmp(out, p[0], pk.bytes) == 0);
        CHECK(serval_decoder_add_repair(dec, gf8_rep0, gf8_fr0.bytes) == SERVAL_OK);
        for (uint32_t expect_s = 1u; expect_s <= 144u; ++expect_s) {
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pk) == SERVAL_OK);
            CHECK(pk.seq == expect_s && pk.bytes == payload_len_for(expect_s));
            CHECK(std::memcmp(out, p[expect_s], pk.bytes) == 0);
        }

        serval_encoder_destroy(enc_tail);
        serval_encoder_destroy(enc_gf8);
        serval_decoder_destroy(dec);
        std::free(ebuf_tail);
        std::free(ebuf_gf8);
        std::free(dbuf);
    }
    std::printf("[PASS] All R2 Part I/II streaming, Tiny, & Priority UEP regression cases\n");
}

// 7. Wave 4 Tri-Review Regressions: S-1 (W=192 promo), S-2 (moving-window rank), S-3 (UEP late-join & gap),
//    S-4 (M2 flush vs reorder_packets), and S-5/S-24 (T32 fixed-size & S<64 WaitFlag bypass)!
void test_wave4_tri_review_regressions() {
    // S-1 (P0 Crash): W = 192 (ring_cap == 512) Priority GF(2^8) -> GF(2^32) promotion across upper ring slots [256..511]!
    {
        serval_stream_params_t params;
        serval_decoder_limits_t lim;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        serval_decoder_limits_default(&lim);
        params.window_packets = 192u;
        params.max_packet_bytes = 256u;
        params.mode = SERVAL_MODE_PRIORITY_8;
        lim.max_active_erasures = 32u;

        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        std::map<uint64_t, std::vector<uint8_t>> dropped;
        for (uint64_t s = 0u; s < 420u; ++s) {
            const size_t len = 37u + static_cast<size_t>((s * 29u) % 180u);
            std::vector<uint8_t> pkt(len);
            fill_payload(pkt.data(), len, s, static_cast<uint32_t>(s & 3u));
            const serval_priority_t pr = static_cast<serval_priority_t>(s % 3u);
            CHECK(serval_encoder_add_source(enc, pkt.data(), len, pr, nullptr) == SERVAL_OK);
            if (s >= 350u && s < 410u && (s % 5u) == 0u) {
                dropped[s] = std::move(pkt);
            } else {
                CHECK(serval_decoder_add_source(dec, s, pkt.data(), len, pr) == SERVAL_OK);
            }
        }
        CHECK(dropped.size() == 12u);

        std::vector<uint8_t> wire(plan.max_repair_bytes);
        serval_frame_t fr{};
        const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
        const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
        for (uint32_t r = 0u; r < 12u; ++r) {
            const serval_request_t* rq = (r < 6u) ? &req_all : &req_tail;
            CHECK(serval_encoder_emit_repair(enc, rq, wire.data(), wire.size(), &fr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
        }

        uint8_t out[256]{};
        serval_packet_t rp{};
        uint32_t rec = 0u;
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &rp) == SERVAL_OK) {
            CHECK(dropped.count(rp.seq) == 1u);
            CHECK(rp.bytes == dropped[rp.seq].size());
            CHECK(std::memcmp(out, dropped[rp.seq].data(), rp.bytes) == 0);
            ++rec;
        }
        CHECK(rec == 12u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // S-2 (P1 Rank-1 Collapse): 1 repair per advancing endpoint across 10 endpoints recovers a 10-packet burst
    // in BOTH General non-profile Cauchy (W=32) AND Priority GF(2^8) (W=64) with 0 SERVAL_DEPENDENT!
    for (int is_pri = 0; is_pri < 2; ++is_pri) {
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = is_pri ? 64u : 32u;
        params.max_packet_bytes = 128u;
        params.mode = is_pri ? SERVAL_MODE_PRIORITY_8 : SERVAL_MODE_GENERAL;
        params.framing = SERVAL_VARLEN;

        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t pkts[25][96]{};
        for (uint32_t s = 0u; s < 25u; ++s) {
            fill_payload(pkts[s], 96u, s, 0u);
            CHECK(serval_encoder_add_source(enc, pkts[s], 96u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s < 5u || s >= 15u) {
                CHECK(serval_decoder_add_source(dec, s, pkts[s], 96u, SERVAL_HIGH) == SERVAL_OK);
            }
            if (s >= 15u) {
                std::vector<uint8_t> wire(plan.max_repair_bytes);
                serval_frame_t fr{};
                const serval_request_t req{is_pri ? SERVAL_HIGH_ONLY : SERVAL_NORMAL, 0u, 0u};
                CHECK(serval_encoder_emit_repair(enc, &req, wire.data(), wire.size(), &fr) == SERVAL_OK);
                const serval_status_t rst = serval_decoder_add_repair(dec, wire.data(), fr.bytes);
                CHECK(rst == SERVAL_OK);
            }
        }

        uint8_t out[128]{};
        serval_packet_t rp{};
        uint32_t rec_mask = 0u;
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &rp) == SERVAL_OK) {
            CHECK(rp.seq >= 5u && rp.seq < 15u && rp.bytes == 96u);
            CHECK(std::memcmp(out, pkts[rp.seq], 96u) == 0);
            rec_mask |= (1u << (rp.seq - 5u));
        }
        CHECK(rec_mask == 0x3FFu);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // S-3 (P1 Priority Late-Join & Forward Gap Resync): late-join at seq=500 + forward gap > W + 2J preserving queued deliveries!
    {
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = 128u;
        params.mode = SERVAL_MODE_PRIORITY_8;
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t p501[60]{}, p906[72]{}, tmp[48]{};
        fill_payload(p501, sizeof(p501), 501u, 0u);
        fill_payload(p906, sizeof(p906), 906u, 0u);
        std::vector<uint8_t> wire(plan.max_repair_bytes);
        serval_frame_t fr{};
        const serval_request_t req_span3{SERVAL_HIGH_ONLY, 3u, 0u};

        for (uint64_t s = 0u; s <= 907u; ++s) {
            const uint8_t* ptr = (s == 501u) ? p501 : ((s == 906u) ? p906 : tmp);
            const size_t len = (s == 501u) ? sizeof(p501) : ((s == 906u) ? sizeof(p906) : sizeof(tmp));
            if (ptr == tmp) fill_payload(tmp, sizeof(tmp), s, 0u);
            CHECK(serval_encoder_add_source(enc, ptr, len, SERVAL_HIGH, nullptr) == SERVAL_OK);

            if (s == 500u || s == 502u || s == 505u || s == 905u || s == 907u) {
                CHECK(serval_decoder_add_source(dec, s, ptr, len, SERVAL_HIGH) == SERVAL_OK);
            }
            if (s == 502u || s == 505u || s == 907u) {
                CHECK(serval_encoder_emit_repair(enc, &req_span3, wire.data(), wire.size(), &fr) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
            }
        }

        uint8_t out[128]{};
        serval_packet_t rp{};
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &rp) == SERVAL_OK);
        CHECK(rp.seq == 501u && rp.bytes == sizeof(p501) && std::memcmp(out, p501, sizeof(p501)) == 0);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &rp) == SERVAL_OK);
        CHECK(rp.seq == 906u && rp.bytes == sizeof(p906) && std::memcmp(out, p906, sizeof(p906)) == 0);
        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &rp) == SERVAL_EMPTY);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // S-4 (P1 M2-DEC flush() vs reorder_packets): W=2, reorder_packets=2 preserves [high_end - (W + J), high_end) across flush()!
    {
        serval_stream_params_t params;
        serval_decoder_limits_t lim;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        serval_decoder_limits_default(&lim);
        params.window_packets = 2u;
        params.max_packet_bytes = 68u;
        params.mode = SERVAL_MODE_GENERAL;
        params.framing = SERVAL_FIXED_SIZE;
        lim.reorder_packets = 2u;

        CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, &lim, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t pkts[4][68]{};
        uint8_t r0[76]{}, r1[76]{};
        serval_frame_t f0{}, f1{};
        const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
        for (uint32_t s = 0u; s < 4u; ++s) {
            fill_payload(pkts[s], 68u, s, 0u);
            CHECK(serval_encoder_add_source(enc, pkts[s], 68u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s == 1u) {
                CHECK(serval_encoder_emit_repair(enc, &req_tail, r0, sizeof(r0), &f0) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc, &req_tail, r1, sizeof(r1), &f1) == SERVAL_OK);
            }
        }
        CHECK(serval_decoder_add_source(dec, 2u, pkts[2], 68u, SERVAL_HIGH) == SERVAL_OK);
        CHECK(serval_decoder_add_source(dec, 3u, pkts[3], 68u, SERVAL_HIGH) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, r0, f0.bytes) == SERVAL_OK);

        const serval_status_t fl = serval_decoder_flush(dec);
        CHECK(fl == SERVAL_OK || fl == SERVAL_EMPTY);

        CHECK(serval_decoder_add_repair(dec, r1, f1.bytes) == SERVAL_OK);
        uint8_t out[68]{};
        serval_packet_t rp{};
        uint32_t mask = 0u;
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &rp) == SERVAL_OK) {
            CHECK(rp.seq < 2u && rp.bytes == 68u && std::memcmp(out, pkts[rp.seq], 68u) == 0);
            mask |= (1u << rp.seq);
        }
        CHECK(mask == 0x03u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // S-5 & S-24 (P1 T32 WaitFlag Deadlock): Exact 6-hole GF(2) flag-nullspace witness {128,129,138,144,149,154}
    // with labels {18, 64, 75, 109, 70, 126} under BOTH (S=64, SERVAL_FIXED_SIZE) AND (S=63, SERVAL_VARLEN)
    // recovers all 6/6 packets immediately with ZERO WaitFlag deadlock!
    for (int sub = 0; sub < 2; ++sub) {
        const bool is_fixed64 = (sub == 0);
        serval_stream_params_t params;
        serval_plan_t plan;
        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = is_fixed64 ? 64u : 63u;
        params.mode = SERVAL_MODE_TINY;
        params.framing = is_fixed64 ? SERVAL_FIXED_SIZE : SERVAL_VARLEN;
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        InternalStreamOptions t_eopts{};
        t_eopts.profile = SERVAL_WIRE_V2_STREAM_T32;
        t_eopts.role = SERVAL_V2_ROLE_ENCODER;
        t_eopts.isa = SERVAL_V2_ISA_AUTO;
        t_eopts.w = 64u;
        t_eopts.packet_bytes = 64u;
        t_eopts.max_source_bytes = params.max_packet_bytes;
        t_eopts.fixed_size = is_fixed64 ? 1u : 0u;
        t_eopts.u_cap = 32u;
        t_eopts.v_max = 64u;
        t_eopts.reorder_capacity = 16u;
        t_eopts.pending_capacity = 16u;
        t_eopts.session_epoch = params.epoch;
        std::memcpy(t_eopts.code_seed, params.code_seed, 32u);

        size_t ews = 0u;
        CHECK(serval::v2::stream::t32_encoder_workspace_bytes(&t_eopts, &ews) == SERVAL_OK);
        void* ebuf = alloc_aligned64(ews);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval::v2::stream::T32Encoder* t_enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval::v2::stream::t32_encoder_create(&t_eopts, ebuf, ews, &t_enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        const auto is_hole = [](uint32_t s) noexcept -> bool {
            return s == 128u || s == 129u || s == 138u || s == 144u || s == 149u || s == 154u;
        };
        std::map<uint64_t, std::vector<uint8_t>> exp;
        for (uint32_t s = 0u; s <= 154u; ++s) {
            const size_t plen = is_fixed64 ? 64u : static_cast<size_t>((s * 17u) % 64u);
            std::vector<uint8_t> p(plen);
            fill_payload(p.data(), plen, s, 0u);
            CHECK(serval::v2::stream::t32_encoder_add_source(t_enc, s, plen ? p.data() : nullptr, plen) == SERVAL_OK);
            if (is_hole(s)) {
                exp[s] = std::move(p);
            } else {
                CHECK(serval_decoder_add_source(dec, s, plen ? p.data() : nullptr, plen, SERVAL_HIGH) == SERVAL_OK);
            }
            auto emit_ord = [&](uint64_t ord) {
                uint8_t w[67]{};
                size_t wr = 0u;
                CHECK(serval::v2::stream::t32_encoder_emit_repair(t_enc, ord, w, 67u, &wr) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, w, 67u) == SERVAL_OK);
            };
            if (s == 138u) emit_ord(18u);
            if (s == 144u) emit_ord(64u);
            if (s == 149u) { emit_ord(75u); emit_ord(109u); }
            if (s == 154u) { emit_ord(70u); emit_ord(126u); }
        }

        std::map<uint64_t, std::vector<uint8_t>> got;
        uint8_t rbuf[64]{};
        serval_packet_t rpkt{};
        while (serval_decoder_pop_recovered(dec, rbuf, sizeof(rbuf), &rpkt) == SERVAL_OK) {
            got[rpkt.seq] = std::vector<uint8_t>(rbuf, rbuf + rpkt.bytes);
        }
        CHECK(got.size() == 6u);
        for (const auto& [hs, ep] : exp) {
            CHECK(got.count(hs) == 1u && got[hs] == ep);
        }

        serval::v2::stream::t32_encoder_destroy(t_enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    std::printf("[PASS] Wave 4 S-1 (W=192 promo), S-2 (moving-window rank), S-3 (late-join/gap), S-4 (flush+J), S-5/S-24 (T32 WaitFlag bypass)\n");
}

}  // namespace


void test_wave4_r2_engine_regressions() {
    // 1. E-01: Sparse M2 reset (<= 64 active pivots) clears prow[piv_var] cleanly across epochs.
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.window_packets = 64u;
        params.max_packet_bytes = 128u;
        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        // Epoch 0: leave 3 unresolved erasures with 2 active pivots (<= 64 -> triggers sparse reset path!), then reset.
        uint8_t pkt[128]{};
        for (uint32_t s = 0u; s < 8u; ++s) {
            fill_payload(pkt, sizeof(pkt), s, 1u);
            CHECK(serval_encoder_add_source(enc, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s >= 3u) {
                CHECK(serval_decoder_add_source(dec, s, pkt, sizeof(pkt), SERVAL_HIGH) == SERVAL_OK);
            }
        }
        std::vector<uint8_t> wire(plan.max_repair_bytes);
        serval_frame_t fr{};
        for (int r = 0; r < 2; ++r) {
            CHECK(serval_encoder_emit_repair(enc, nullptr, wire.data(), wire.size(), &fr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
        }

        // Sparse reset into Epoch 1, then lose 3 packets overlapping variable indices 0..2 and recover all 3!
        CHECK(serval_encoder_reset(enc, 1u) == SERVAL_OK);
        CHECK(serval_decoder_reset(dec, 1u) == SERVAL_OK);
        for (uint32_t s = 0u; s < 8u; ++s) {
            fill_payload(pkt, sizeof(pkt), 100u + s, 2u);
            CHECK(serval_encoder_add_source(enc, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s >= 3u) {
                CHECK(serval_decoder_add_source(dec, s, pkt, sizeof(pkt), SERVAL_HIGH) == SERVAL_OK);
            }
        }
        for (int r = 0; r < 3; ++r) {
            CHECK(serval_encoder_emit_repair(enc, nullptr, wire.data(), wire.size(), &fr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
        }
        uint32_t rec_mask = 0u;
        for (int k = 0; k < 3; ++k) {
            uint8_t got[128]{}, exp[128]{};
            serval_packet_t rp{};
            CHECK(serval_decoder_pop_recovered(dec, got, sizeof(got), &rp) == SERVAL_OK);
            CHECK(rp.seq < 3u && rp.bytes == 128u);
            fill_payload(exp, sizeof(exp), 100u + rp.seq, 2u);
            CHECK(std::memcmp(got, exp, 128u) == 0);
            rec_mask |= (1u << rp.seq);
        }
        CHECK(rec_mask == 0x7u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 2. E-02 & E-03: Schechter e=32 Cauchy batch R4 cache eviction + failed varlen batch zero-mutation fallback.
    {
        // E-02: Build R4 cache on W=128, advance ring far enough with e=32 Cauchy batch + sources to evict cached ring slots,
        // then verify subsequent rolling R4 repair recovers a single erasure without stale cache corruption!
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.window_packets = 128u;
        params.max_packet_bytes = 128u;
        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t pkt[128]{};
        // Step A: Warm R4 cache at seq 0..127 (drop seq 0, recover via rolling R4 repair -> dec->cache_valid = true!)
        for (uint32_t s = 0u; s < 128u; ++s) {
            fill_payload(pkt, sizeof(pkt), s, 3u);
            CHECK(serval_encoder_add_source(enc, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s != 0u) {
                CHECK(serval_decoder_add_source(dec, s, pkt, sizeof(pkt), SERVAL_HIGH) == SERVAL_OK);
            }
        }
        std::vector<uint8_t> r4_wire(plan.max_repair_bytes);
        serval_frame_t r4_fr{};
        CHECK(serval_encoder_emit_repair(enc, nullptr, r4_wire.data(), r4_wire.size(), &r4_fr) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, r4_wire.data(), r4_fr.bytes) == SERVAL_OK);
        serval_packet_t rp{};
        CHECK(serval_decoder_pop_recovered(dec, pkt, sizeof(pkt), &rp) == SERVAL_OK && rp.seq == 0u);

        // Step B: Advance stream by 360 packets so ring wraps (ring_cap = 128 + 64 + 128 = 320), dropping last 32 packets
        // and recovering them via Schechter e=32 pure-Cauchy batch (evicting cached slots from Step A!).
        for (uint32_t s = 128u; s < 488u; ++s) {
            fill_payload(pkt, sizeof(pkt), s, 3u);
            CHECK(serval_encoder_add_source(enc, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s < 456u) {
                CHECK(serval_decoder_add_source(dec, s, pkt, sizeof(pkt), SERVAL_HIGH) == SERVAL_OK);
            }
        }
        std::vector<uint8_t> batch_slab(32u * plan.max_repair_bytes);
        serval_mut_span_t tx_spans[32]{};
        serval_frame_t tx_frames[32]{};
        serval_span_t rx_spans[32]{};
        for (uint32_t i = 0u; i < 32u; ++i) {
            tx_spans[i] = {batch_slab.data() + i * plan.max_repair_bytes, plan.max_repair_bytes};
        }
        size_t emitted = 0u, consumed = 0u;
        // Note: on General encoder, SERVAL_TAIL latches tail_mode; to keep rolling R4 active afterward,
        // emit 32 rolling or use a second parallel encoder for the Cauchy burst!
        void* ebuf2 = alloc_aligned64(plan.encoder_workspace_bytes);
        serval_encoder_t* enc2 = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf2, plan.encoder_workspace_bytes, &enc2) == SERVAL_OK);
        for (uint32_t s = 0u; s < 488u; ++s) {
            fill_payload(pkt, sizeof(pkt), s, 3u);
            CHECK(serval_encoder_add_source(enc2, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
        }
        const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
        CHECK(serval_encoder_emit_repair_batch(enc2, &tail_req, tx_spans, 32u, tx_frames, &emitted) == SERVAL_OK);
        CHECK(emitted == 32u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            rx_spans[i] = {tx_spans[i].data, tx_frames[i].bytes};
        }
        CHECK(serval_decoder_add_repair_batch(dec, rx_spans, 32u, nullptr, &consumed) == SERVAL_OK);
        CHECK(consumed == 32u);
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint8_t exp[128]{};
            CHECK(serval_decoder_pop_recovered(dec, pkt, sizeof(pkt), &rp) == SERVAL_OK);
            fill_payload(exp, sizeof(exp), rp.seq, 3u);
            CHECK(std::memcmp(pkt, exp, 128u) == 0);
        }

        // Step C: Now drop seq 488 and recover via rolling R4 repair from enc (fails if Step B left stale cache_valid!).
        fill_payload(pkt, sizeof(pkt), 488u, 3u);
        CHECK(serval_encoder_add_source(enc, pkt, sizeof(pkt), SERVAL_HIGH, nullptr) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, nullptr, r4_wire.data(), r4_wire.size(), &r4_fr) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, r4_wire.data(), r4_fr.bytes) == SERVAL_OK);
        uint8_t exp488[128]{};
        fill_payload(exp488, sizeof(exp488), 488u, 3u);
        CHECK(serval_decoder_pop_recovered(dec, pkt, sizeof(pkt), &rp) == SERVAL_OK);
        CHECK(rp.seq == 488u && std::memcmp(pkt, exp488, 128u) == 0);

        serval_encoder_destroy(enc2);
        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf2);
        std::free(ebuf);
        std::free(dbuf);

        // E-03: Varlen S=132 encoder vs S=129 decoder (both coded_bytes=136): 32nd unknown has len=131 > 129,
        // so Schechter Cauchy batch rejects cleanly without corrupting occupied ring slots, and sequential fallback rejects inconsistent!
        serval_stream_params_t p_enc = params, p_dec = params;
        p_enc.window_packets = 64u;
        p_enc.max_packet_bytes = 132u;
        p_dec.window_packets = 64u;
        p_dec.max_packet_bytes = 129u;
        serval_plan_t pl_enc{}, pl_dec{};
        CHECK(serval_plan(&p_enc, nullptr, &pl_enc) == SERVAL_OK);
        CHECK(serval_plan(&p_dec, nullptr, &pl_dec) == SERVAL_OK);
        CHECK(pl_enc.max_repair_bytes == pl_dec.max_repair_bytes);

        void* eb3 = alloc_aligned64(pl_enc.encoder_workspace_bytes);
        void* db3 = alloc_aligned64(pl_dec.decoder_workspace_bytes);
        serval_encoder_t* enc3 = nullptr;
        serval_decoder_t* dec3 = nullptr;
        CHECK(serval_encoder_create(&p_enc, SERVAL_AUTO, eb3, pl_enc.encoder_workspace_bytes, &enc3) == SERVAL_OK);
        CHECK(serval_decoder_create(&p_dec, nullptr, db3, pl_dec.decoder_workspace_bytes, &dec3) == SERVAL_OK);

        uint8_t vpkt[132]{};
        for (uint32_t s = 0u; s < 64u; ++s) {
            const size_t slen = (s == 63u) ? 131u : 120u;
            fill_payload(vpkt, slen, s, 4u);
            CHECK(serval_encoder_add_source(enc3, vpkt, slen, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s < 32u) {
                CHECK(serval_decoder_add_source(dec3, s, vpkt, slen, SERVAL_HIGH) == SERVAL_OK);
            }
        }
        std::vector<uint8_t> bslab3(32u * pl_enc.max_repair_bytes);
        for (uint32_t i = 0u; i < 32u; ++i) {
            tx_spans[i] = {bslab3.data() + i * pl_enc.max_repair_bytes, pl_enc.max_repair_bytes};
        }
        CHECK(serval_encoder_emit_repair_batch(enc3, &tail_req, tx_spans, 32u, tx_frames, &emitted) == SERVAL_OK);
        for (uint32_t i = 0u; i < 32u; ++i) {
            rx_spans[i] = {tx_spans[i].data, tx_frames[i].bytes};
        }
        serval_status_t bst3[32]{};
        const serval_status_t st3 = serval_decoder_add_repair_batch(dec3, rx_spans, 32u, bst3, &consumed);
        CHECK(st3 == SERVAL_INCONSISTENT);
        CHECK(serval_decoder_peek_recovered(dec3, &rp) == SERVAL_EMPTY);

        serval_encoder_destroy(enc3);
        serval_decoder_destroy(dec3);
        std::free(eb3);
        std::free(db3);
    }

    // 3. E-04, E-13, E-14, E-15: Priority UEP GF(2^8) W<=224 & W+2Q<=240 guards, mixed explicit/auto promotion,
    //    65,536 promoted ordinal exhaustion, fixed-size forged short length rejection, and pop clearing ring_state.
    {
        // E-14: Explicit PRIORITY_8 rejects W=225 and W=200 with pending=24 (200 + 48 = 248 > 240);
        //       auto PRIORITY promotes W=200 to PRIORITY_16.
        serval_stream_params_t p8{};
        serval_stream_params_default(&p8);
        p8.mode = SERVAL_MODE_PRIORITY_8;
        p8.max_packet_bytes = 128u;
        p8.window_packets = 225u;
        serval_plan_t pl8{};
        CHECK(serval_plan(&p8, nullptr, &pl8) == SERVAL_INVALID);

        p8.window_packets = 200u;
        serval_decoder_limits_t l8{};
        serval_decoder_limits_default(&l8);
        l8.pending_repairs = 64u;
        CHECK(serval_plan(&p8, &l8, &pl8) == SERVAL_OK && pl8.resolved_mode == SERVAL_MODE_PRIORITY_8 && pl8.pending_repairs == 0u);
        l8.pending_repairs = 16u;
        CHECK(serval_plan(&p8, &l8, &pl8) == SERVAL_OK && pl8.resolved_mode == SERVAL_MODE_PRIORITY_8 && pl8.pending_repairs == 0u);

        p8.mode = SERVAL_MODE_PRIORITY;
        l8.pending_repairs = 64u;
        CHECK(serval_plan(&p8, &l8, &pl8) == SERVAL_OK && pl8.resolved_mode == SERVAL_MODE_PRIORITY_16 && pl8.pending_repairs == 0u);

        // E-04 & E-13: Mixed explicit SERVAL_TAIL + automatic GF(2^8)->GF(2^32) promotion share canonical 0..65535 ordinals
        //              (recovering a full 16-packet window), and the 65,537th promoted repair returns SERVAL_EXHAUSTED!
        serval_stream_params_t pm{};
        serval_stream_params_default(&pm);
        pm.mode = SERVAL_MODE_PRIORITY_8;
        pm.window_packets = 16u;
        pm.max_packet_bytes = 64u;
        CHECK(serval_plan(&pm, nullptr, &pl8) == SERVAL_OK);
        void* ebm = alloc_aligned64(pl8.encoder_workspace_bytes);
        void* dbm = alloc_aligned64(pl8.decoder_workspace_bytes);
        serval_encoder_t* encm = nullptr;
        serval_decoder_t* decm = nullptr;
        CHECK(serval_encoder_create(&pm, SERVAL_AUTO, ebm, pl8.encoder_workspace_bytes, &encm) == SERVAL_OK);
        CHECK(serval_decoder_create(&pm, nullptr, dbm, pl8.decoder_workspace_bytes, &decm) == SERVAL_OK);

        uint8_t upkt[64]{};
        for (uint32_t s = 0u; s < 16u; ++s) {
            fill_payload(upkt, sizeof(upkt), s, 5u);
            CHECK(serval_encoder_add_source(encm, upkt, sizeof(upkt), (s < 4u) ? SERVAL_HIGH : SERVAL_LOW, nullptr) == SERVAL_OK);
        }
        std::vector<uint8_t> uwire(pl8.max_repair_bytes);
        serval_frame_t ufr{};
        const serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
        const serval_request_t all_req{SERVAL_ALL, 0u, 0u};
        // Exhaust all 64 GF(2^8) rows first, then emit 14 auto-promoted GF(2^32) rows (ordinals 0..13) + 2 explicit SERVAL_TAIL rows (ordinals 14..15)!
        std::vector<std::vector<uint8_t>> mixed_promoted;
        for (int k = 0; k < 64; ++k) {
            CHECK(serval_encoder_emit_repair(encm, &all_req, uwire.data(), uwire.size(), &ufr) == SERVAL_OK);
        }
        for (int k = 0; k < 14; ++k) {
            CHECK(serval_encoder_emit_repair(encm, &all_req, uwire.data(), uwire.size(), &ufr) == SERVAL_OK);
            mixed_promoted.emplace_back(uwire.data(), uwire.data() + ufr.bytes);
        }
        for (int k = 0; k < 2; ++k) {
            CHECK(serval_encoder_emit_repair(encm, &tail_req, uwire.data(), uwire.size(), &ufr) == SERVAL_OK);
            mixed_promoted.emplace_back(uwire.data(), uwire.data() + ufr.bytes);
        }
        // Feed ONLY the 16 mixed explicit+auto promoted GF(2^32) repairs: if ordinals collided at 0, rank would be 14 < 16!
        for (const auto& mw : mixed_promoted) {
            CHECK(serval_decoder_add_repair(decm, mw.data(), mw.size()) == SERVAL_OK);
        }
        uint32_t popped_cnt = 0u;
        serval_packet_t upk{};
        while (serval_decoder_pop_recovered(decm, upkt, sizeof(upkt), &upk) == SERVAL_OK) {
            ++popped_cnt;
        }
        CHECK(popped_cnt == 16u);
        CHECK(serval_decoder_peek_recovered(decm, &upk) == SERVAL_EMPTY);

        // Exhaust remaining (65536 - 16) = 65520 promoted ordinals at this endpoint (64B tiny window -> ~4 ms), then assert SERVAL_EXHAUSTED!
        for (uint32_t k = 16u; k < 65536u; ++k) {
            CHECK(serval_encoder_emit_repair(encm, &all_req, uwire.data(), uwire.size(), &ufr) == SERVAL_OK);
        }
        CHECK(serval_encoder_emit_repair(encm, &all_req, uwire.data(), uwire.size(), &ufr) == SERVAL_EXHAUSTED);
        CHECK(serval_encoder_emit_repair(encm, &tail_req, uwire.data(), uwire.size(), &ufr) == SERVAL_EXHAUSTED);

        serval_encoder_destroy(encm);
        serval_decoder_destroy(decm);
        std::free(ebm);
        std::free(dbm);

        // E-15: Fixed-size Priority UEP decoder rejects valid-CRC short varlen repair (actual_b < max_packet_bytes)!
        serval_stream_params_t p_var = pm, p_fix = pm;
        p_var.framing = SERVAL_VARLEN;
        p_fix.framing = SERVAL_FIXED_SIZE;
        serval_plan_t pl_var{}, pl_fix{};
        CHECK(serval_plan(&p_var, nullptr, &pl_var) == SERVAL_OK);
        CHECK(serval_plan(&p_fix, nullptr, &pl_fix) == SERVAL_OK);
        void* ebv = alloc_aligned64(pl_var.encoder_workspace_bytes);
        void* dbf = alloc_aligned64(pl_fix.decoder_workspace_bytes);
        serval_encoder_t* enc_v = nullptr;
        serval_decoder_t* dec_f = nullptr;
        CHECK(serval_encoder_create(&p_var, SERVAL_AUTO, ebv, pl_var.encoder_workspace_bytes, &enc_v) == SERVAL_OK);
        CHECK(serval_decoder_create(&p_fix, nullptr, dbf, pl_fix.decoder_workspace_bytes, &dec_f) == SERVAL_OK);

        CHECK(serval_encoder_add_source(enc_v, upkt, 32u, SERVAL_HIGH, nullptr) == SERVAL_OK);  // 32 B < 64 B!
        CHECK(serval_encoder_emit_repair(enc_v, &all_req, uwire.data(), uwire.size(), &ufr) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec_f, uwire.data(), ufr.bytes) == SERVAL_INCONSISTENT);
        CHECK(serval_decoder_peek_recovered(dec_f, &upk) == SERVAL_EMPTY);

        serval_encoder_destroy(enc_v);
        serval_decoder_destroy(dec_f);
        std::free(ebv);
        std::free(dbf);
    }

    // 4. E-05, E-06, E-07, E-17: Empty T32 emit -> SERVAL_EMPTY, T32 & UEP unanchored source_id anchoring,
    //    and T32 deterministic-flag (max_source_bytes < 64) new singleton preflight under full delivery queue!
    {
        using namespace serval::v2;
        using namespace serval::v2::stream;

        // E-06 & E-07: Empty T32 encoder returns SERVAL_EMPTY; unanchored T32 decoder with source_id = 285
        //              rejects end_lo8 below source_id (seq 280) and anchors cleanly to seq 300!
        InternalStreamOptions topts{};
        topts.role = SERVAL_V2_ROLE_ENCODER;
        topts.isa = SERVAL_V2_ISA_AUTO;
        topts.profile = SERVAL_WIRE_V2_STREAM_T32;
        topts.coding_law = SERVAL_V2_LAW_DEFAULT;
        topts.w = 16u;
        topts.packet_bytes = 64u;
        topts.max_source_bytes = 48u;  // < 64 -> deterministic flag_bit == 0 (exercises E-17 too!)
        topts.fixed_size = 0u;
        topts.u_cap = 16u;
        topts.v_max = 32u;
        topts.reorder_capacity = 8u;
        topts.pending_capacity = 8u;

        size_t te_ws = 0u, td_ws = 0u;
        CHECK(t32_encoder_workspace_bytes(&topts, &te_ws) == SERVAL_OK);
        InternalStreamOptions td_opts = topts;
        td_opts.role = SERVAL_V2_ROLE_DECODER;
        td_opts.source_id = 285u;
        CHECK(t32_decoder_workspace_bytes(&td_opts, &td_ws) == SERVAL_OK);

        void* te_buf = alloc_aligned64(te_ws);
        void* td_buf = alloc_aligned64(td_ws);
        T32Encoder* tenc = nullptr;
        T32Decoder* tdec = nullptr;
        CHECK(t32_encoder_create(&topts, te_buf, te_ws, &tenc) == SERVAL_OK);
        CHECK(t32_decoder_create(&td_opts, td_buf, td_ws, &tdec) == SERVAL_OK);

        uint8_t twire_under[67]{}, twire_ok[67]{}, tpkt[48]{};
        size_t twr = 99u;
        // E-06: 0 sources added -> SERVAL_EMPTY
        CHECK(t32_encoder_emit_repair(tenc, 0u, twire_ok, sizeof(twire_ok), &twr) == SERVAL_EMPTY);
        CHECK(twr == 0u);

        for (uint32_t s = 0u; s <= 300u; ++s) {
            fill_payload(tpkt, sizeof(tpkt), s, 6u);
            CHECK(t32_encoder_add_source(tenc, s, tpkt, sizeof(tpkt)) == SERVAL_OK);
            if (s == 280u) {
                CHECK(t32_encoder_emit_repair(tenc, 0u, twire_under, sizeof(twire_under), &twr) == SERVAL_OK);
            }
            if (s == 300u) {
                CHECK(t32_encoder_emit_repair(tenc, 1u, twire_ok, sizeof(twire_ok), &twr) == SERVAL_OK);
            }
        }
        // E-06: Explicit 64-bit newest_seq cross-checked against 8-bit wire header (mismatched newest_seq rejected, exact 300 accepted)!
        CHECK(t32_decoder_add_repair_wire(tdec, 300u, twire_under, 67u) == SERVAL_INCONSISTENT);
        CHECK(t32_decoder_add_repair_wire(tdec, 300u, twire_ok, 67u) == SERVAL_OK);
        for (uint32_t s = 285u; s < 300u; ++s) {
            fill_payload(tpkt, sizeof(tpkt), s, 6u);
            CHECK(t32_decoder_add_source(tdec, s, tpkt, sizeof(tpkt)) == SERVAL_OK);
        }
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t tout[64]{}, texp[48]{};
        size_t tbytes = 0u;
        CHECK(t32_decoder_pop_recovered(tdec, &rseq, &rtier, tout, sizeof(tout), &tbytes) == SERVAL_OK);
        fill_payload(texp, sizeof(texp), 300u, 6u);
        CHECK(rseq == 300u && tbytes == 48u && std::memcmp(tout, texp, 48u) == 0);

        // E-17: Fill T32 delivery queue completely (deliv_cap = u_cap + 1 = 17 for u_cap = 16), then send a new
        //       singleton repair with max_source_bytes = 48 < 64 (deterministic flag -> stage_flag_is_solved = true):
        //       preflight must return SERVAL_DRAIN cleanly with zero partial mutation, and succeed after 1 pop!
        CHECK(t32_encoder_reset(tenc, 9u) == SERVAL_OK);
        td_opts.source_id = 0u;
        t32_decoder_destroy(tdec);
        CHECK(t32_decoder_create(&td_opts, td_buf, td_ws, &tdec) == SERVAL_OK);
        // Recover 17 singletons one-by-one without popping to saturate deliv_cap (u_cap + 1 = 17), then test the 18th!
        uint8_t held_wire[67]{};
        bool hit_drain = false;
        uint32_t drain_seq = 0u;
        for (uint32_t s = 0u; s < 40u; ++s) {
            fill_payload(tpkt, sizeof(tpkt), s, 7u);
            CHECK(t32_encoder_add_source(tenc, s, tpkt, sizeof(tpkt)) == SERVAL_OK);
            CHECK(t32_encoder_emit_repair(tenc, s, held_wire, sizeof(held_wire), &twr) == SERVAL_OK);
            const serval_status_t st = t32_decoder_add_repair_wire(tdec, s, held_wire, 67u);
            if (st == SERVAL_DRAIN) {
                hit_drain = true;
                drain_seq = s;
                break;
            }
            CHECK(st == SERVAL_OK);
        }
        CHECK(hit_drain);
        // Pop 1 packet, then retry held_wire -> must succeed and eventually pop drain_seq intact!
        CHECK(t32_decoder_pop_recovered(tdec, &rseq, &rtier, tout, sizeof(tout), &tbytes) == SERVAL_OK);
        CHECK(rseq == 0u);
        CHECK(t32_decoder_add_repair_wire(tdec, drain_seq, held_wire, 67u) == SERVAL_OK);
        uint32_t total_t32_drained = 1u;
        uint64_t last_t32_seq = 0u;
        while (t32_decoder_pop_recovered(tdec, &rseq, &rtier, tout, sizeof(tout), &tbytes) == SERVAL_OK) {
            fill_payload(texp, sizeof(texp), rseq, 7u);
            CHECK(tbytes == 48u && std::memcmp(tout, texp, 48u) == 0);
            last_t32_seq = rseq;
            ++total_t32_drained;
        }
        CHECK(total_t32_drained == drain_seq + 1u && last_t32_seq == drain_seq);

        t32_encoder_destroy(tenc);
        t32_decoder_destroy(tdec);
        std::free(te_buf);
        std::free(td_buf);

        // E-05: Unanchored UEP decoder with source_id = 485 rejects end_lo16 below source_id (seq 480)
        //       and anchors cleanly to seq 500!
        InternalStreamOptions uopts{};
        uopts.role = SERVAL_V2_ROLE_ENCODER;
        uopts.isa = SERVAL_V2_ISA_AUTO;
        uopts.profile = SERVAL_WIRE_V2_STREAM_UEP;
        uopts.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        uopts.w = 16u;
        uopts.max_source_bytes = 64u;
        uopts.packet_bytes = 64u;
        uopts.u_cap = 16u;
        uopts.v_max = 32u;
        uopts.reorder_capacity = 8u;
        uopts.pending_capacity = 8u;

        size_t ue_ws = 0u, ud_ws = 0u;
        CHECK(uep_encoder_workspace_bytes(&uopts, &ue_ws) == SERVAL_OK);
        InternalStreamOptions ud_opts = uopts;
        ud_opts.role = SERVAL_V2_ROLE_DECODER;
        ud_opts.source_id = 485u;
        CHECK(uep_decoder_workspace_bytes(&ud_opts, &ud_ws) == SERVAL_OK);
        void* ue_buf = alloc_aligned64(ue_ws);
        void* ud_buf = alloc_aligned64(ud_ws);
        UepEncoder* uenc = nullptr;
        UepDecoder* udec = nullptr;
        CHECK(uep_encoder_create(&uopts, ue_buf, ue_ws, &uenc) == SERVAL_OK);
        CHECK(uep_decoder_create(&ud_opts, ud_buf, ud_ws, &udec) == SERVAL_OK);

        uint8_t uwire_under[256]{}, uwire_ok[256]{}, upayload[64]{};
        size_t uwr_under = 0u, uwr_ok = 0u;
        for (uint32_t s = 0u; s <= 500u; ++s) {
            fill_payload(upayload, sizeof(upayload), s, 8u);
            CHECK(uep_encoder_add_source(uenc, s, SERVAL_UEP_TIER_HIGH, upayload, sizeof(upayload)) == SERVAL_OK);
            if (s == 480u) {
                CHECK(uep_encoder_emit_repair(uenc, 0u, uwire_under, sizeof(uwire_under), &uwr_under) == SERVAL_OK);
            }
            if (s == 500u) {
                CHECK(uep_encoder_emit_repair(uenc, 1u, uwire_ok, sizeof(uwire_ok), &uwr_ok) == SERVAL_OK);
            }
        }
        CHECK(uep_decoder_add_repair_wire(udec, uwire_under, uwr_under) == SERVAL_INCONSISTENT);
        CHECK(uep_decoder_add_repair_wire(udec, uwire_ok, uwr_ok) == SERVAL_OK);
        for (uint32_t s = 485u; s < 500u; ++s) {
            fill_payload(upayload, sizeof(upayload), s, 8u);
            CHECK(uep_decoder_add_source(udec, s, SERVAL_UEP_TIER_HIGH, upayload, sizeof(upayload)) == SERVAL_OK);
        }
        uint8_t uout[64]{}, uexp[64]{};
        size_t ubytes = 0u;
        CHECK(uep_decoder_pop_recovered(udec, &rseq, &rtier, uout, sizeof(uout), &ubytes) == SERVAL_OK);
        fill_payload(uexp, sizeof(uexp), 500u, 8u);
        CHECK(rseq == 500u && ubytes == 64u && std::memcmp(uout, uexp, 64u) == 0);

        uep_encoder_destroy(uenc);
        uep_decoder_destroy(udec);
        std::free(ue_buf);
        std::free(ud_buf);
    }

    std::printf("[PASS] Wave 4 R2 engine regressions (E-01..E-17)\n");
}

static void test_wave4_r3_engine_regressions() {
    using namespace serval::v2;
    using namespace serval::v2::stream;

    // 1. R2-P0-1: 32-row Schechter pure-Cauchy batch followed IMMEDIATELY by a dense 4-unknown RREF solve
    //    must recover all 4 dense unknowns bit-exactly with zero panel_facs_ptr contamination!
    {
        serval_stream_params_t params;
        serval_stream_params_default(&params);
        params.mode = SERVAL_MODE_GENERAL;
        params.window_packets = 128u;
        params.max_packet_bytes = 256u;
        params.framing = SERVAL_FIXED_SIZE;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* ebuf = alloc_aligned64(plan.encoder_workspace_bytes);
        void* dbuf = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, ebuf, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, dbuf, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t src[64][256]{};
        for (uint32_t s = 0u; s < 40u; ++s) {
            fill_payload(src[s], 256u, s, 91u);
            uint64_t out_s = 0u;
            CHECK(serval_encoder_add_source(enc, src[s], 256u, SERVAL_HIGH, &out_s) == SERVAL_OK);
            CHECK(out_s == s);
            if (s < 8u) {
                CHECK(serval_decoder_add_source(dec, s, src[s], 256u, SERVAL_HIGH) == SERVAL_OK);
            }
        }
        uint8_t rep_buf[32][264]{};
        serval_mut_span_t dst_spans[32]{};
        serval_span_t rx_spans[32]{};
        serval_frame_t frames[32]{};
        for (uint32_t r = 0u; r < 32u; ++r) {
            dst_spans[r] = {rep_buf[r], sizeof(rep_buf[r])};
        }
        serval_request_t tail_req{SERVAL_TAIL, 0u, 0u};
        size_t emitted = 0u;
        CHECK(serval_encoder_emit_repair_batch(enc, &tail_req, dst_spans, 32u, frames, &emitted) == SERVAL_OK);
        CHECK(emitted == 32u);
        for (uint32_t r = 0u; r < 32u; ++r) {
            rx_spans[r] = {rep_buf[r], frames[r].bytes};
        }
        size_t consumed = 0u;
        CHECK(serval_decoder_add_repair_batch(dec, rx_spans, 32u, nullptr, &consumed) == SERVAL_OK);
        CHECK(consumed == 32u);
        uint8_t out_pkt[256]{};
        serval_packet_t pkt{};
        for (uint32_t r = 0u; r < 32u; ++r) {
            CHECK(serval_decoder_pop_recovered(dec, out_pkt, sizeof(out_pkt), &pkt) == SERVAL_OK);
            CHECK(pkt.seq == 8u + r && pkt.bytes == 256u);
            CHECK(std::memcmp(out_pkt, src[pkt.seq], 256u) == 0);
        }
        CHECK(serval_decoder_pop_recovered(dec, out_pkt, sizeof(out_pkt), &pkt) == SERVAL_EMPTY);

        // Immediately follow with a dense 4-unknown rolling R4 RREF solve [40..43]!
        for (uint32_t s = 40u; s < 48u; ++s) {
            fill_payload(src[s], 256u, s, 91u);
            CHECK(serval_encoder_add_source(enc, src[s], 256u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s >= 44u) {
                CHECK(serval_decoder_add_source(dec, s, src[s], 256u, SERVAL_HIGH) == SERVAL_OK);
            }
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            serval_frame_t fr{};
            CHECK(serval_encoder_emit_repair(enc, nullptr, rep_buf[r], sizeof(rep_buf[r]), &fr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, rep_buf[r], fr.bytes) == SERVAL_OK);
        }
        uint32_t got_mask = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            CHECK(serval_decoder_pop_recovered(dec, out_pkt, sizeof(out_pkt), &pkt) == SERVAL_OK);
            CHECK(pkt.seq >= 40u && pkt.seq < 44u && pkt.bytes == 256u);
            CHECK(std::memcmp(out_pkt, src[pkt.seq], 256u) == 0);
            got_mask |= (1u << (pkt.seq - 40u));
        }
        CHECK(got_mask == 0xFu);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(ebuf);
        std::free(dbuf);
    }

    // 2. R2-P0-2: T32 explicit newest_seq prevents W=1 257->0 and 258->2 aliasing, and public Tiny
    //    wrapper cleanly tracks seq=255/256/257/258 wraparound while rejecting unanchored >128 jumps!
    {
        InternalStreamOptions topts{};
        topts.role = SERVAL_V2_ROLE_ENCODER;
        topts.isa = SERVAL_V2_ISA_AUTO;
        topts.profile = SERVAL_WIRE_V2_STREAM_T32;
        topts.w = 1u;
        topts.max_source_bytes = 64u;
        topts.packet_bytes = 64u;
        topts.u_cap = 16u;
        topts.v_max = 32u;
        topts.reorder_capacity = 8u;
        topts.pending_capacity = 8u;

        size_t te_ws = 0u, td_ws = 0u;
        CHECK(t32_encoder_workspace_bytes(&topts, &te_ws) == SERVAL_OK);
        InternalStreamOptions td_opts = topts;
        td_opts.role = SERVAL_V2_ROLE_DECODER;
        CHECK(t32_decoder_workspace_bytes(&td_opts, &td_ws) == SERVAL_OK);
        void* te_buf = alloc_aligned64(te_ws);
        void* td_buf = alloc_aligned64(td_ws);
        T32Encoder* tenc = nullptr;
        T32Decoder* tdec = nullptr;
        CHECK(t32_encoder_create(&topts, te_buf, te_ws, &tenc) == SERVAL_OK);
        CHECK(t32_decoder_create(&td_opts, td_buf, td_ws, &tdec) == SERVAL_OK);

        uint8_t tpkt[64]{}, wire_256[67]{}, wire_257[67]{};
        size_t twr = 0u;
        for (uint32_t s = 0u; s <= 257u; ++s) {
            fill_payload(tpkt, 64u, s, 92u);
            CHECK(t32_encoder_add_source(tenc, s, tpkt, 64u) == SERVAL_OK);
            if (s == 256u) {
                CHECK(t32_encoder_emit_repair(tenc, 0u, wire_256, sizeof(wire_256), &twr) == SERVAL_OK);
            }
            if (s == 257u) {
                CHECK(t32_encoder_emit_repair(tenc, 1u, wire_257, sizeof(wire_257), &twr) == SERVAL_OK);
            }
        }
        CHECK(t32_decoder_add_repair_wire(tdec, 256u, wire_256, 67u) == SERVAL_OK);
        CHECK(t32_decoder_add_repair_wire(tdec, 257u, wire_257, 67u) == SERVAL_OK);
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t tout[64]{}, texp[64]{};
        size_t tbytes = 0u;
        CHECK(t32_decoder_pop_recovered(tdec, &rseq, &rtier, tout, sizeof(tout), &tbytes) == SERVAL_OK);
        fill_payload(texp, 64u, 256u, 92u);
        CHECK(rseq == 256u && tbytes == 64u && std::memcmp(tout, texp, 64u) == 0);
        CHECK(t32_decoder_pop_recovered(tdec, &rseq, &rtier, tout, sizeof(tout), &tbytes) == SERVAL_OK);
        fill_payload(texp, 64u, 257u, 92u);
        CHECK(rseq == 257u && tbytes == 64u && std::memcmp(tout, texp, 64u) == 0);

        t32_encoder_destroy(tenc);
        t32_decoder_destroy(tdec);
        std::free(te_buf);
        std::free(td_buf);

        // Public Tiny mode continuous wrap across seq=255, 256, 257, 258 + unanchored >128 rejection
        serval_stream_params_t p_tiny;
        serval_stream_params_default(&p_tiny);
        p_tiny.mode = SERVAL_MODE_TINY;
        p_tiny.window_packets = 16u;
        p_tiny.max_packet_bytes = 48u;
        serval_plan_t pl_tiny{};
        CHECK(serval_plan(&p_tiny, nullptr, &pl_tiny) == SERVAL_OK);
        void* e_tiny = alloc_aligned64(pl_tiny.encoder_workspace_bytes);
        void* d_tiny = alloc_aligned64(pl_tiny.decoder_workspace_bytes);
        serval_encoder_t* pub_enc = nullptr;
        serval_decoder_t* pub_dec = nullptr;
        CHECK(serval_encoder_create(&p_tiny, SERVAL_AUTO, e_tiny, pl_tiny.encoder_workspace_bytes, &pub_enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&p_tiny, nullptr, d_tiny, pl_tiny.decoder_workspace_bytes, &pub_dec) == SERVAL_OK);

        for (uint32_t s = 0u; s <= 258u; ++s) {
            fill_payload(tpkt, 48u, s, 93u);
            CHECK(serval_encoder_add_source(pub_enc, tpkt, 48u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            if (s == 140u) {
                uint8_t w_unanch[67]{};
                serval_frame_t fr_u{};
                CHECK(serval_encoder_emit_repair(pub_enc, nullptr, w_unanch, sizeof(w_unanch), &fr_u) == SERVAL_OK);
                // Fresh unanchored public Tiny decoder rejects end_lo8=141 (> 128)!
                void* d_un = alloc_aligned64(pl_tiny.decoder_workspace_bytes);
                serval_decoder_t* dec_un = nullptr;
                CHECK(serval_decoder_create(&p_tiny, nullptr, d_un, pl_tiny.decoder_workspace_bytes, &dec_un) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec_un, w_unanch, 67u) == SERVAL_INCONSISTENT);
                serval_decoder_destroy(dec_un);
                std::free(d_un);
            }
            if (s >= 255u) {
                uint8_t w67[67]{};
                serval_frame_t fr{};
                CHECK(serval_encoder_emit_repair(pub_enc, nullptr, w67, sizeof(w67), &fr) == SERVAL_OK);
                CHECK(fr.end == s + 1u && fr.bytes == 67u);
                CHECK(serval_decoder_add_repair(pub_dec, w67, 67u) == SERVAL_OK);
                serval_packet_t rec{};
                CHECK(serval_decoder_pop_recovered(pub_dec, tout, sizeof(tout), &rec) == SERVAL_OK);
                CHECK(rec.seq == s && rec.bytes == 48u && std::memcmp(tout, tpkt, 48u) == 0);
            } else {
                CHECK(serval_decoder_add_source(pub_dec, s, tpkt, 48u, SERVAL_HIGH) == SERVAL_OK);
            }
        }
        serval_encoder_destroy(pub_enc);
        serval_decoder_destroy(pub_dec);
        std::free(e_tiny);
        std::free(d_tiny);
    }

    // 3. R4 P1: r4_encoder_emit_cauchy_batch rejects destination overlapping out_bodies or cauchy_ks metadata
    {
        InternalStreamOptions ropts{};
        ropts.role = SERVAL_V2_ROLE_ENCODER;
        ropts.isa = SERVAL_V2_ISA_AUTO;
        ropts.profile = SERVAL_WIRE_V2_STREAM_R4;
        ropts.w = 64u;
        ropts.packet_bytes = 64u;
        ropts.max_source_bytes = 64u;
        ropts.fixed_size = 1u;
        size_t r_ws = 0u;
        CHECK(r4_encoder_workspace_bytes(&ropts, &r_ws) == SERVAL_OK);
        void* r_buf = alloc_aligned64(r_ws);
        R4Encoder* renc = nullptr;
        CHECK(r4_encoder_create(&ropts, r_buf, r_ws, &renc) == SERVAL_OK);
        uint8_t rpkt[64]{1, 2, 3, 4};
        CHECK(r4_encoder_add_source(renc, 0u, rpkt, 64u) == SERVAL_OK);

        alignas(64) uint8_t arena[256]{};
        auto* ks_alias = reinterpret_cast<uint32_t*>(arena);
        ks_alias[0] = 0u;
        ks_alias[1] = 1u;
        uint8_t* bodies_bad1[2] = {arena, arena + 64u};
        CHECK(r4_encoder_emit_cauchy_batch(renc, ks_alias, bodies_bad1, 2u) == SERVAL_INVALID);

        uint32_t ks_good[2] = {0u, 1u};
        auto** ptrs_alias = reinterpret_cast<uint8_t**>(arena);
        ptrs_alias[0] = arena;
        ptrs_alias[1] = arena + 64u;
        CHECK(r4_encoder_emit_cauchy_batch(renc, ks_good, ptrs_alias, 2u) == SERVAL_INVALID);

        r4_encoder_destroy(renc);
        std::free(r_buf);
    }

    // 4. M2 P1 (E-11 with expiring active pivot): invalid single-unknown varlen repair must NOT
    //    project/destroy an expiring active pivot before rejecting the invalid frame!
    {
        InternalStreamOptions mopts{};
        mopts.role = SERVAL_V2_ROLE_DECODER;
        mopts.isa = SERVAL_V2_ISA_AUTO;
        mopts.profile = SERVAL_WIRE_V2_STREAM_R4;
        mopts.flags = SERVAL_V2_FLAG_FRAMED_VARLEN;
        mopts.w = 64u;
        mopts.packet_bytes = 64u;
        mopts.max_source_bytes = 40u;
        mopts.fixed_size = 0u;
        mopts.u_cap = 16u;
        mopts.v_max = 32u;
        mopts.reorder_capacity = 1u;
        mopts.pending_capacity = 8u;
        size_t m_ws = 0u;
        CHECK(m2_decoder_workspace_bytes(&mopts, &m_ws) == SERVAL_OK);
        void* m_buf = alloc_aligned64(m_ws);
        M2Decoder* mdec = nullptr;
        CHECK(m2_decoder_create(&mopts, m_buf, m_ws, &mdec) == SERVAL_OK);

        InternalStreamOptions eopts = mopts;
        eopts.role = SERVAL_V2_ROLE_ENCODER;
        size_t e_ws = 0u;
        CHECK(r4_encoder_workspace_bytes(&eopts, &e_ws) == SERVAL_OK);
        void* e_buf = alloc_aligned64(e_ws);
        R4Encoder* menc = nullptr;
        CHECK(r4_encoder_create(&eopts, e_buf, e_ws, &menc) == SERVAL_OK);

        uint8_t raw[40]{};
        bool fast_empty = false;
        for (uint32_t s = 0u; s <= 62u; ++s) {
            fill_payload(raw, 32u, s, 94u);
            CHECK(r4_encoder_add_source_framed(menc, s, raw, 32u, true) == SERVAL_OK);
            if (s <= 60u) {
                CHECK(m2_decoder_add_source_framed(mdec, s, raw, 32u, true, fast_empty) == SERVAL_OK);
            }
        }
        uint8_t cbody0[64]{};
        CHECK(r4_encoder_emit_cauchy_overflow(menc, 0u, cbody0, 64u) == SERVAL_OK);
        CHECK(m2_decoder_add_repair(mdec, (uint64_t{1u} << 63u) | 0u, 62u, cbody0, 64u) == SERVAL_OK);
        CHECK(m2_decoder_stats(mdec).active_pivots == 1u);

        for (uint32_t s = 63u; s <= 126u; ++s) {
            fill_payload(raw, 32u, s, 94u);
            CHECK(r4_encoder_add_source_framed(menc, s, raw, 32u, true) == SERVAL_OK);
            if (s < 126u) {
                CHECK(m2_decoder_add_source_framed(mdec, s, raw, 32u, true, fast_empty) == SERVAL_OK);
            }
        }
        // At high_end = 126 (expire_floor = 126 - 65 = 61), pivot on {61, 62} is still live;
        // single-unknown repair at newest_seq = 126 (win_end = 127 -> cand_expire_floor = 62 > 61)
        // must validate framing BEFORE projecting seq = 61!
        CHECK(m2_decoder_stats(mdec).active_pivots == 1u);
        CHECK(m2_decoder_stats(mdec).projected_vars == 0u);
        uint8_t corrupt_body[64];
        std::memset(corrupt_body, 0xFF, sizeof(corrupt_body));
        CHECK(m2_decoder_add_repair(mdec, (uint64_t{1u} << 63u) | 7u, 126u, corrupt_body, 64u) == SERVAL_INCONSISTENT);
        CHECK(m2_decoder_stats(mdec).active_pivots == 1u);
        CHECK(m2_decoder_stats(mdec).projected_vars == 0u);

        r4_encoder_destroy(menc);
        m2_decoder_destroy(mdec);
        std::free(e_buf);
        std::free(m_buf);
    }

    // 5. UEP P1s (E-13 distinct row accounting, forced-tail GF16 rejection, E-05 explicit 64-bit re-anchoring, E-15 fixed-size raw singleton)
    {
        InternalStreamOptions u32{};
        u32.role = SERVAL_V2_ROLE_ENCODER;
        u32.isa = SERVAL_V2_ISA_AUTO;
        u32.profile = SERVAL_WIRE_V2_STREAM_UEP;
        u32.coding_law = SERVAL_V2_LAW_UEP_GF32_CAUCHY;
        u32.w = 16u;
        u32.packet_bytes = 32u;
        u32.max_source_bytes = 32u;
        size_t u32_ws = 0u;
        CHECK(uep_encoder_workspace_bytes(&u32, &u32_ws) == SERVAL_OK);
        void* u32_buf = alloc_aligned64(u32_ws);
        UepEncoder* enc32 = nullptr;
        CHECK(uep_encoder_create(&u32, u32_buf, u32_ws, &enc32) == SERVAL_OK);
        uint8_t upkt[32]{9, 8, 7, 6};
        CHECK(uep_encoder_add_source(enc32, 0u, SERVAL_UEP_TIER_HIGH, upkt, sizeof(upkt)) == SERVAL_OK);
        uint8_t uwire[256]{};
        size_t uwr = 0u;
        CHECK(uep_encoder_emit_repair(enc32, uep_make_repair_ord(65535u, 3u, 0u, 0u), uwire, sizeof(uwire), &uwr) == SERVAL_OK);
        serval_request_t req_all{SERVAL_ALL, 0u, 0u};
        CHECK(uep_encoder_emit_request(enc32, &req_all, uwire, sizeof(uwire), &uwr) == SERVAL_OK);
        CHECK((static_cast<uint16_t>(uwire[16]) | (static_cast<uint16_t>(uwire[17]) << 8u)) == 0u);
        uep_encoder_destroy(enc32);
        std::free(u32_buf);

        InternalStreamOptions u16 = u32;
        u16.coding_law = SERVAL_V2_LAW_UEP_GF16_CAUCHY;
        size_t u16_ws = 0u;
        CHECK(uep_encoder_workspace_bytes(&u16, &u16_ws) == SERVAL_OK);
        void* u16_buf = alloc_aligned64(u16_ws);
        UepEncoder* enc16 = nullptr;
        CHECK(uep_encoder_create(&u16, u16_buf, u16_ws, &enc16) == SERVAL_OK);
        CHECK(uep_encoder_add_source(enc16, 0u, SERVAL_UEP_TIER_HIGH, upkt, sizeof(upkt)) == SERVAL_OK);
        CHECK(uep_encoder_emit_repair(enc16, kUepOrdForceGf32Tail | 0u, uwire, sizeof(uwire), &uwr) == SERVAL_INVALID);
        CHECK(uep_encoder_emit_repair(enc16, kUepOrdForceGf32Tail | 32768u, uwire, sizeof(uwire), &uwr) == SERVAL_INVALID);
        CHECK(uep_encoder_emit_repair(enc16, uep_make_repair_ord(32767u, 3u, 0u, 0u), uwire, sizeof(uwire), &uwr) == SERVAL_OK);
        CHECK(uep_encoder_emit_request(enc16, &req_all, uwire, sizeof(uwire), &uwr) == SERVAL_OK);
        CHECK((static_cast<uint16_t>(uwire[16]) | (static_cast<uint16_t>(uwire[17]) << 8u)) == 0u);
        uep_encoder_destroy(enc16);
        std::free(u16_buf);

        InternalStreamOptions u8 = u32;
        u8.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        u8.u_cap = 16u;
        u8.v_max = 32u;
        u8.reorder_capacity = 8u;
        u8.pending_capacity = 0u;
        size_t u8e_ws = 0u, u8d_ws = 0u;
        CHECK(uep_encoder_workspace_bytes(&u8, &u8e_ws) == SERVAL_OK);
        InternalStreamOptions u8d = u8;
        u8d.role = SERVAL_V2_ROLE_DECODER;
        CHECK(uep_decoder_workspace_bytes(&u8d, &u8d_ws) == SERVAL_OK);
        void* u8e_buf = alloc_aligned64(u8e_ws);
        void* u8d_buf = alloc_aligned64(u8d_ws);
        UepEncoder* enc8 = nullptr;
        UepDecoder* dec8 = nullptr;
        CHECK(uep_encoder_create(&u8, u8e_buf, u8e_ws, &enc8) == SERVAL_OK);
        CHECK(uep_decoder_create(&u8d, u8d_buf, u8d_ws, &dec8) == SERVAL_OK);
        for (uint32_t s = 0u; s <= 33000u; ++s) {
            fill_payload(upkt, sizeof(upkt), s, 95u);
            CHECK(uep_encoder_add_source(enc8, s, SERVAL_UEP_TIER_HIGH, upkt, sizeof(upkt)) == SERVAL_OK);
        }
        CHECK(uep_encoder_emit_repair(enc8, 0u, uwire, sizeof(uwire), &uwr) == SERVAL_OK);
        CHECK(uep_decoder_add_repair_wire(dec8, uwire, uwr) == SERVAL_INCONSISTENT);
        CHECK(uep_decoder_add_repair(dec8, 0u, 33000u, uwire, uwr) == SERVAL_OK);
        for (uint32_t s = 32985u; s < 33000u; ++s) {
            fill_payload(upkt, sizeof(upkt), s, 95u);
            CHECK(uep_decoder_add_source(dec8, s, SERVAL_UEP_TIER_HIGH, upkt, sizeof(upkt)) == SERVAL_OK);
        }
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t uout[32]{}, uexp[32]{};
        size_t ubytes = 0u;
        CHECK(uep_decoder_pop_recovered(dec8, &rseq, &rtier, uout, sizeof(uout), &ubytes) == SERVAL_OK);
        fill_payload(uexp, sizeof(uexp), 33000u, 95u);
        CHECK(rseq == 33000u && ubytes == 32u && std::memcmp(uout, uexp, 32u) == 0);
        uep_encoder_destroy(enc8);
        uep_decoder_destroy(dec8);

        // (d) Fixed-size validation on raw singleton precheck
        InternalStreamOptions uf_enc = u8;
        uf_enc.fixed_size = 0u;
        InternalStreamOptions uf_dec = u8d;
        uf_dec.fixed_size = 1u;
        CHECK(uep_encoder_create(&uf_enc, u8e_buf, u8e_ws, &enc8) == SERVAL_OK);
        CHECK(uep_decoder_create(&uf_dec, u8d_buf, u8d_ws, &dec8) == SERVAL_OK);
        CHECK(uep_encoder_add_source(enc8, 0u, SERVAL_UEP_TIER_HIGH, upkt, 8u) == SERVAL_OK);
        CHECK(uep_encoder_emit_repair(enc8, 0u, uwire, sizeof(uwire), &uwr) == SERVAL_OK);
        CHECK(uep_decoder_add_repair_wire(dec8, uwire, uwr) == SERVAL_INCONSISTENT);
        CHECK(uep_decoder_get_stats(dec8).active_pivots == 0u);
        CHECK(uep_decoder_get_stats(dec8).active_vars == 0u);
        CHECK(uep_decoder_get_stats(dec8).pending_deliveries == 0u);
        uep_encoder_destroy(enc8);
        uep_decoder_destroy(dec8);
        std::free(u8e_buf);
        std::free(u8d_buf);
    }

    std::printf("[PASS] Wave 4 R3 engine regressions (R2-P0-1, R2-P0-2 + 6 engine P1s)\n");
}

void test_wave4_r8_uep_regressions() {
    using namespace serval::v2::stream;

    auto make_uep_opts = [](uint64_t epoch, uint32_t w, uint32_t u_cap, uint32_t v_max,
                            uint32_t reorder_cap, bool is_dec) noexcept {
        InternalStreamOptions o{};
        o.role = is_dec ? SERVAL_V2_ROLE_DECODER : SERVAL_V2_ROLE_ENCODER;
        o.isa = SERVAL_V2_ISA_AUTO;
        o.profile = SERVAL_WIRE_V2_STREAM_UEP;
        o.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        o.session_epoch = epoch;
        o.w = w;
        o.packet_bytes = 64u;
        o.max_source_bytes = 64u;
        o.u_cap = u_cap;
        o.v_max = v_max;
        o.reorder_capacity = reorder_cap;
        o.pending_capacity = 0u;
        return o;
    };
    auto emit_scope = [](UepEncoder* enc, serval_scope_t scope, uint8_t* out, size_t cap, size_t* wr) noexcept {
        serval_request_t req{};
        req.scope = scope;
        req.span = 0u;
        return uep_encoder_emit_request(enc, &req, out, cap, wr);
    };

    // 1. R8-P0-2: W=160 (15x240 GF8), missing LOW packets 1 & 2, all others HIGH known.
    // Endpoint 3: ALL + HIGH_ONLY; Endpoint 4: 14x HIGH_ONLY + 1x ALL -> MUST recover both LOW packets (rank 2),
    // and 16th repair at Endpoint 4 MUST promote cleanly to GF(2^32).
    {
        const InternalStreamOptions eopts = make_uep_opts(0x8801u, 160u, 16u, 32u, 0u, false);
        const InternalStreamOptions dopts = make_uep_opts(0x8801u, 160u, 16u, 32u, 0u, true);

        size_t ews = 0u, dws = 0u;
        CHECK(uep_encoder_workspace_bytes(&eopts, &ews) == SERVAL_OK);
        CHECK(uep_decoder_workspace_bytes(&dopts, &dws) == SERVAL_OK);
        void* eb = alloc_aligned64(ews);
        void* db = alloc_aligned64(dws);
        UepEncoder* enc = nullptr;
        UepDecoder* dec = nullptr;
        CHECK(uep_encoder_create(&eopts, eb, ews, &enc) == SERVAL_OK);
        CHECK(uep_decoder_create(&dopts, db, dws, &dec) == SERVAL_OK);

        uint8_t pkts[4][64]{};
        const serval_uep_tier_t tiers[4] = {
            SERVAL_UEP_TIER_HIGH, SERVAL_UEP_TIER_LOW, SERVAL_UEP_TIER_LOW, SERVAL_UEP_TIER_HIGH
        };
        for (uint32_t s = 0u; s < 4u; ++s) fill_payload(pkts[s], 64u, s, 81u);

        uint8_t rep_all_e3[256]{}, rep_all_e4[256]{}, rep_tmp[256]{};
        size_t wr_all_e3 = 0u, wr_all_e4 = 0u, wr_tmp = 0u;

        for (uint32_t s = 0u; s < 3u; ++s) {
            CHECK(uep_encoder_add_source(enc, s, tiers[s], pkts[s], 64u) == SERVAL_OK);
        }
        CHECK(emit_scope(enc, SERVAL_ALL, rep_all_e3, sizeof(rep_all_e3), &wr_all_e3) == SERVAL_OK);
        CHECK(emit_scope(enc, SERVAL_HIGH_ONLY, rep_tmp, sizeof(rep_tmp), &wr_tmp) == SERVAL_OK);

        CHECK(uep_encoder_add_source(enc, 3u, tiers[3], pkts[3], 64u) == SERVAL_OK);
        for (uint32_t k = 0u; k < 14u; ++k) {
            CHECK(emit_scope(enc, SERVAL_HIGH_ONLY, rep_tmp, sizeof(rep_tmp), &wr_tmp) == SERVAL_OK);
        }
        CHECK(emit_scope(enc, SERVAL_ALL, rep_all_e4, sizeof(rep_all_e4), &wr_all_e4) == SERVAL_OK);
        // 16th repair at endpoint 4 must promote cleanly to GF(2^32) (0xA0-family header byte).
        CHECK(emit_scope(enc, SERVAL_ALL, rep_tmp, sizeof(rep_tmp), &wr_tmp) == SERVAL_OK);
        CHECK((rep_tmp[0] & 0xF0u) == 0xA0u);

        CHECK(uep_decoder_add_source(dec, 0u, tiers[0], pkts[0], 64u) == SERVAL_OK);
        CHECK(uep_decoder_add_source(dec, 3u, tiers[3], pkts[3], 64u) == SERVAL_OK);
        CHECK(uep_decoder_add_repair_wire(dec, rep_all_e3, wr_all_e3) == SERVAL_OK);
        CHECK(uep_decoder_add_repair_wire(dec, rep_all_e4, wr_all_e4) == SERVAL_OK);

        bool got1 = false, got2 = false;
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t out[64]{};
        size_t ob = 0u;
        while (uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK) {
            CHECK(ob == 64u && (rseq == 1u || rseq == 2u) && rtier == SERVAL_UEP_TIER_LOW);
            CHECK(std::memcmp(out, pkts[rseq], 64u) == 0);
            if (rseq == 1u) got1 = true;
            if (rseq == 2u) got2 = true;
        }
        CHECK(got1 && got2);
        uep_encoder_destroy(enc);
        uep_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // 2a. R8-P0-3 counterexample 1: W=128 (64x192 GF8), ALL at ep 64, lose LOW 64 & 65,
    // ALL at ep 128, 62x HIGH_ONLY at ep 129..190, ALL at ep 191 -> MUST recover both LOW 64 & 65 (rank 2).
    {
        const InternalStreamOptions eopts = make_uep_opts(0x8802u, 128u, 16u, 32u, 0u, false);
        const InternalStreamOptions dopts = make_uep_opts(0x8802u, 128u, 16u, 32u, 0u, true);

        size_t ews = 0u, dws = 0u;
        CHECK(uep_encoder_workspace_bytes(&eopts, &ews) == SERVAL_OK);
        CHECK(uep_decoder_workspace_bytes(&dopts, &dws) == SERVAL_OK);
        void* eb = alloc_aligned64(ews);
        void* db = alloc_aligned64(dws);
        UepEncoder* enc = nullptr;
        UepDecoder* dec = nullptr;
        CHECK(uep_encoder_create(&eopts, eb, ews, &enc) == SERVAL_OK);
        CHECK(uep_decoder_create(&dopts, db, dws, &dec) == SERVAL_OK);

        uint8_t pkt[64]{}, rep128[256]{}, rep191[256]{}, rep_tmp[256]{};
        size_t wr128 = 0u, wr191 = 0u, wr_tmp = 0u;

        for (uint32_t s = 0u; s < 191u; ++s) {
            fill_payload(pkt, 64u, s, 82u);
            const serval_uep_tier_t t = (s == 64u || s == 65u) ? SERVAL_UEP_TIER_LOW : SERVAL_UEP_TIER_HIGH;
            CHECK(uep_encoder_add_source(enc, s, t, pkt, 64u) == SERVAL_OK);
            const uint32_t ep = s + 1u;
            if (s != 64u && s != 65u) {
                CHECK(uep_decoder_add_source(dec, s, t, pkt, 64u) == SERVAL_OK);
            }
            if (ep == 64u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep_tmp, sizeof(rep_tmp), &wr_tmp) == SERVAL_OK);
            } else if (ep == 128u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep128, sizeof(rep128), &wr128) == SERVAL_OK);
                CHECK(uep_decoder_add_repair_wire(dec, rep128, wr128) == SERVAL_OK);
            } else if (ep >= 129u && ep <= 190u) {
                CHECK(emit_scope(enc, SERVAL_HIGH_ONLY, rep_tmp, sizeof(rep_tmp), &wr_tmp) == SERVAL_OK);
            } else if (ep == 191u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep191, sizeof(rep191), &wr191) == SERVAL_OK);
                CHECK(uep_decoder_add_repair_wire(dec, rep191, wr191) == SERVAL_OK);
            }
        }

        bool got64 = false, got65 = false;
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t out[64]{}, exp[64]{};
        size_t ob = 0u;
        while (uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK) {
            CHECK(ob == 64u && (rseq == 64u || rseq == 65u) && rtier == SERVAL_UEP_TIER_LOW);
            fill_payload(exp, 64u, static_cast<uint32_t>(rseq), 82u);
            CHECK(std::memcmp(out, exp, 64u) == 0);
            if (rseq == 64u) got64 = true;
            if (rseq == 65u) got65 = true;
        }
        CHECK(got64 && got65);
        uep_encoder_destroy(enc);
        uep_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // 2b. R8-P0-3 counterexample 2: W=128 unfiltered traffic — ALL at ep 64, lose sources 64..127 (64 losses),
    // ALL at every ep 128..191 (64 repairs) -> MUST achieve full rank 64/64 and recover ALL 64 lost packets!
    {
        const InternalStreamOptions eopts = make_uep_opts(0x8803u, 128u, 64u, 128u, 0u, false);
        const InternalStreamOptions dopts = make_uep_opts(0x8803u, 128u, 64u, 128u, 0u, true);

        size_t ews = 0u, dws = 0u;
        CHECK(uep_encoder_workspace_bytes(&eopts, &ews) == SERVAL_OK);
        CHECK(uep_decoder_workspace_bytes(&dopts, &dws) == SERVAL_OK);
        void* eb = alloc_aligned64(ews);
        void* db = alloc_aligned64(dws);
        UepEncoder* enc = nullptr;
        UepDecoder* dec = nullptr;
        CHECK(uep_encoder_create(&eopts, eb, ews, &enc) == SERVAL_OK);
        CHECK(uep_decoder_create(&dopts, db, dws, &dec) == SERVAL_OK);

        uint8_t pkt[64]{}, rep_tmp[256]{};
        uint32_t reps_fed = 0u;

        for (uint32_t s = 0u; s < 191u; ++s) {
            fill_payload(pkt, 64u, s, 83u);
            CHECK(uep_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_OK);
            if (s < 64u || s >= 128u) {
                CHECK(uep_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_OK);
            }
            const uint32_t ep = s + 1u;
            size_t wr = 0u;
            if (ep == 64u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep_tmp, sizeof(rep_tmp), &wr) == SERVAL_OK);
            } else if (ep >= 128u && ep <= 191u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep_tmp, sizeof(rep_tmp), &wr) == SERVAL_OK);
                CHECK(uep_decoder_add_repair_wire(dec, rep_tmp, wr) == SERVAL_OK);
                ++reps_fed;
            }
        }
        CHECK(reps_fed == 64u);

        uint32_t rec_cnt = 0u;
        bool seen_rec[64]{};
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t out[64]{}, exp[64]{};
        size_t ob = 0u;
        while (uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK) {
            CHECK(ob == 64u && rseq >= 64u && rseq < 128u);
            fill_payload(exp, 64u, static_cast<uint32_t>(rseq), 83u);
            CHECK(std::memcmp(out, exp, 64u) == 0);
            CHECK(!seen_rec[rseq - 64u]);
            seen_rec[rseq - 64u] = true;
            ++rec_cnt;
        }
        CHECK(rec_cnt == 64u);
        uep_encoder_destroy(enc);
        uep_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // 3. R8-P1-1: W=16, reorder_capacity=0 — recover & retain pinned source 0, leave source 1 missing,
    // advance systematic frontier to 17 (retention floor = 1), pop source 0 (unpinning without immediate
    // invalidation), then ingest delayed boundary repair [0, 2) -> MUST recover still-in-range source 1!
    {
        const InternalStreamOptions eopts = make_uep_opts(0x8804u, 16u, 16u, 32u, 0u, false);
        const InternalStreamOptions dopts = make_uep_opts(0x8804u, 16u, 16u, 32u, 0u, true);

        size_t ews = 0u, dws = 0u;
        CHECK(uep_encoder_workspace_bytes(&eopts, &ews) == SERVAL_OK);
        CHECK(uep_decoder_workspace_bytes(&dopts, &dws) == SERVAL_OK);
        void* eb = alloc_aligned64(ews);
        void* db = alloc_aligned64(dws);
        UepEncoder* enc = nullptr;
        UepDecoder* dec = nullptr;
        CHECK(uep_encoder_create(&eopts, eb, ews, &enc) == SERVAL_OK);
        CHECK(uep_decoder_create(&dopts, db, dws, &dec) == SERVAL_OK);

        uint8_t pkts[18][64]{};
        for (uint32_t s = 0u; s < 18u; ++s) fill_payload(pkts[s], 64u, s, 84u);

        uint8_t rep0[256]{}, rep01[256]{};
        size_t wr0 = 0u, wr01 = 0u;
        CHECK(uep_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, pkts[0], 64u) == SERVAL_OK);
        CHECK(emit_scope(enc, SERVAL_ALL, rep0, sizeof(rep0), &wr0) == SERVAL_OK);
        CHECK(uep_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, pkts[1], 64u) == SERVAL_OK);
        CHECK(emit_scope(enc, SERVAL_ALL, rep01, sizeof(rep01), &wr01) == SERVAL_OK);

        // Recover source 0 (remains pinned in delivery queue!), leave source 1 missing.
        CHECK(uep_decoder_add_repair_wire(dec, rep0, wr0) == SERVAL_OK);
        // Advance systematic frontier to 17 (keep_span = 16 -> purge floor = 1 while source 0 is pinned).
        for (uint32_t s = 2u; s <= 17u; ++s) {
            CHECK(uep_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts[s], 64u) == SERVAL_OK);
        }
        // Pop source 0 (unpins slot 0; lazy purge must keep slot 0 intact until next frontier purge).
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t out[64]{};
        size_t ob = 0u;
        CHECK(uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK);
        CHECK(rseq == 0u && ob == 64u && std::memcmp(out, pkts[0], 64u) == 0);

        // Delayed boundary repair covering [0, 2) must recover still-in-range source 1!
        CHECK(uep_decoder_add_repair_wire(dec, rep01, wr01) == SERVAL_OK);
        CHECK(uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK);
        CHECK(rseq == 1u && ob == 64u && std::memcmp(out, pkts[1], 64u) == 0);

        // Prepare boundary repair [0, 3) before advancing to seq 18 so we can observably prove
        // that advancing to seq 18 (floor = 2) actually evicted unpinned stale source 0!
        uint8_t rep012[256]{};
        size_t wr012 = 0u;
        CHECK(uep_encoder_add_source(enc, 2u, SERVAL_UEP_TIER_HIGH, pkts[2], 64u) == SERVAL_OK);
        CHECK(emit_scope(enc, SERVAL_ALL, rep012, sizeof(rep012), &wr012) == SERVAL_OK);

        // Next frontier advance (seq 18 -> floor 2) must now lazily purge unpinned stale source 0.
        uint8_t pkt18[64]{};
        fill_payload(pkt18, 64u, 18u, 84u);
        CHECK(uep_decoder_add_source(dec, 18u, SERVAL_UEP_TIER_HIGH, pkt18, 64u) == SERVAL_OK);

        // Observable post-purge eviction check (R9-P2-1): newest_seq=2 >= floor=2 passes admission,
        // sources 1 & 2 are known, and ONLY source 0 was evicted -> MUST return SERVAL_EXPIRED
        // (would return SERVAL_DEPENDENT if stale source 0 had remained in the ring!).
        CHECK(uep_decoder_add_repair_wire(dec, rep012, wr012) == SERVAL_EXPIRED);

        uep_encoder_destroy(enc);
        uep_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // 4. R9-P0-1: Minimal reduced counterexample — W=160, missing LOW {1, 2}, ep 3: ALL ONLY (0),
    // ep 4: 14x HIGH_ONLY (1..14) + 1x ALL -> MUST promote ep 4 ALL to GF(2^32) and recover both LOW {1, 2}!
    {
        const InternalStreamOptions eopts = make_uep_opts(0x8901u, 160u, 16u, 32u, 0u, false);
        const InternalStreamOptions dopts = make_uep_opts(0x8901u, 160u, 16u, 32u, 0u, true);
        size_t ews = 0u, dws = 0u;
        CHECK(uep_encoder_workspace_bytes(&eopts, &ews) == SERVAL_OK);
        CHECK(uep_decoder_workspace_bytes(&dopts, &dws) == SERVAL_OK);
        void* eb = alloc_aligned64(ews);
        void* db = alloc_aligned64(dws);
        UepEncoder* enc = nullptr;
        UepDecoder* dec = nullptr;
        CHECK(uep_encoder_create(&eopts, eb, ews, &enc) == SERVAL_OK);
        CHECK(uep_decoder_create(&dopts, db, dws, &dec) == SERVAL_OK);

        uint8_t pkts[4][64]{};
        const serval_uep_tier_t tiers[4] = {
            SERVAL_UEP_TIER_HIGH, SERVAL_UEP_TIER_LOW, SERVAL_UEP_TIER_LOW, SERVAL_UEP_TIER_HIGH
        };
        for (uint32_t s = 0u; s < 4u; ++s) fill_payload(pkts[s], 64u, s, 91u);

        uint8_t rep_e3[256]{}, rep_e4[256]{}, rep_tmp[256]{};
        size_t wr_e3 = 0u, wr_e4 = 0u, wr_tmp = 0u;

        for (uint32_t s = 0u; s < 3u; ++s) {
            CHECK(uep_encoder_add_source(enc, s, tiers[s], pkts[s], 64u) == SERVAL_OK);
        }
        CHECK(emit_scope(enc, SERVAL_ALL, rep_e3, sizeof(rep_e3), &wr_e3) == SERVAL_OK);

        CHECK(uep_encoder_add_source(enc, 3u, tiers[3], pkts[3], 64u) == SERVAL_OK);
        for (uint32_t k = 0u; k < 14u; ++k) {
            CHECK(emit_scope(enc, SERVAL_HIGH_ONLY, rep_tmp, sizeof(rep_tmp), &wr_tmp) == SERVAL_OK);
        }
        CHECK(emit_scope(enc, SERVAL_ALL, rep_e4, sizeof(rep_e4), &wr_e4) == SERVAL_OK);
        CHECK((rep_e4[0] & 0xF0u) == 0xA0u);  // promoted cleanly to GF(2^32) instead of overlapping Row 0

        CHECK(uep_decoder_add_source(dec, 0u, tiers[0], pkts[0], 64u) == SERVAL_OK);
        CHECK(uep_decoder_add_source(dec, 3u, tiers[3], pkts[3], 64u) == SERVAL_OK);
        CHECK(uep_decoder_add_repair_wire(dec, rep_e3, wr_e3) == SERVAL_OK);
        CHECK(uep_decoder_add_repair_wire(dec, rep_e4, wr_e4) == SERVAL_OK);

        bool got1 = false, got2 = false;
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t out[64]{};
        size_t ob = 0u;
        while (uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK) {
            CHECK(ob == 64u && (rseq == 1u || rseq == 2u) && rtier == SERVAL_UEP_TIER_LOW);
            CHECK(std::memcmp(out, pkts[rseq], 64u) == 0);
            if (rseq == 1u) got1 = true;
            if (rseq == 2u) got2 = true;
        }
        CHECK(got1 && got2);
        uep_encoder_destroy(enc);
        uep_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // 5. R9-P0-2 (W=160 15-label AND W=128 64-label equal-endpoint burst-tie regressions):
    // ep 1: ALL, ep 2: ALL, ep (W+2): 2x ALL (first span=1 known, second full-window),
    // ep (W+3)..(W+R_max+1): 1x ALL each -> MUST recover all R_max lost sources at full GF(2^8) rank!
    auto run_r9_p0_2 = [&](uint32_t W, uint32_t R_max, uint32_t lose_start, uint64_t epoch, uint8_t salt) {
        const InternalStreamOptions eopts = make_uep_opts(epoch, W, R_max, R_max * 2u, 0u, false);
        const InternalStreamOptions dopts = make_uep_opts(epoch, W, R_max, R_max * 2u, 0u, true);
        size_t ews = 0u, dws = 0u;
        CHECK(uep_encoder_workspace_bytes(&eopts, &ews) == SERVAL_OK);
        CHECK(uep_decoder_workspace_bytes(&dopts, &dws) == SERVAL_OK);
        void* eb = alloc_aligned64(ews);
        void* db = alloc_aligned64(dws);
        UepEncoder* enc = nullptr;
        UepDecoder* dec = nullptr;
        CHECK(uep_encoder_create(&eopts, eb, ews, &enc) == SERVAL_OK);
        CHECK(uep_decoder_create(&dopts, db, dws, &dec) == SERVAL_OK);

        const uint32_t burst_ep = W + 2u;
        const uint32_t last_ep = burst_ep + R_max - 1u;  // 162..176 for W=160; 130..193 for W=128
        uint8_t pkt[64]{}, rep[256]{};
        uint32_t fed = 0u;
        for (uint32_t s = 0u; s < last_ep; ++s) {
            fill_payload(pkt, 64u, s, salt);
            CHECK(uep_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_OK);
            const bool lost = (s >= lose_start && s < lose_start + R_max);
            if (!lost) {
                CHECK(uep_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_OK);
            }
            const uint32_t ep = s + 1u;
            size_t wr = 0u;
            if (ep == 1u || ep == 2u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep, sizeof(rep), &wr) == SERVAL_OK);
            } else if (ep == burst_ep) {
                // First repair at burst_ep covers only known source (span=1), establishing equal-endpoint tie.
                serval_request_t r1{};
                r1.scope = SERVAL_ALL;
                r1.span = 1u;
                CHECK(uep_encoder_emit_request(enc, &r1, rep, sizeof(rep), &wr) == SERVAL_OK);
                CHECK((rep[0] & 0xF0u) != 0xA0u);
                // Second repair at burst_ep covers full window including all R_max lost sources.
                CHECK(emit_scope(enc, SERVAL_ALL, rep, sizeof(rep), &wr) == SERVAL_OK);
                CHECK((rep[0] & 0xF0u) != 0xA0u);
                CHECK(uep_decoder_add_repair_wire(dec, rep, wr) == SERVAL_OK);
                ++fed;
            } else if (ep > burst_ep && ep <= last_ep) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep, sizeof(rep), &wr) == SERVAL_OK);
                CHECK((rep[0] & 0xF0u) != 0xA0u);
                CHECK(uep_decoder_add_repair_wire(dec, rep, wr) == SERVAL_OK);
                ++fed;
            }
        }
        CHECK(fed == R_max);

        uint32_t rec_cnt = 0u;
        std::vector<uint8_t> seen(R_max, 0u);
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t out[64]{}, exp[64]{};
        size_t ob = 0u;
        while (uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK) {
            CHECK(ob == 64u && rseq >= lose_start && rseq < lose_start + R_max);
            fill_payload(exp, 64u, static_cast<uint32_t>(rseq), salt);
            CHECK(std::memcmp(out, exp, 64u) == 0);
            CHECK(seen[rseq - lose_start] == 0u);
            seen[rseq - lose_start] = 1u;
            ++rec_cnt;
        }
        CHECK(rec_cnt == R_max);
        uep_encoder_destroy(enc);
        uep_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    };
    run_r9_p0_2(160u, 15u, 32u, 0x8902u, 92u);
    run_r9_p0_2(128u, 64u, 65u, 0x8903u, 93u);

    // 6. R9-P2-1: W=160 15-label unfiltered period (ep 1: ALL, lose 16..30, ep 31..45: 15x ALL -> full 15/15 GF8 rank)
    {
        const InternalStreamOptions eopts = make_uep_opts(0x8904u, 160u, 15u, 32u, 0u, false);
        const InternalStreamOptions dopts = make_uep_opts(0x8904u, 160u, 15u, 32u, 0u, true);
        size_t ews = 0u, dws = 0u;
        CHECK(uep_encoder_workspace_bytes(&eopts, &ews) == SERVAL_OK);
        CHECK(uep_decoder_workspace_bytes(&dopts, &dws) == SERVAL_OK);
        void* eb = alloc_aligned64(ews);
        void* db = alloc_aligned64(dws);
        UepEncoder* enc = nullptr;
        UepDecoder* dec = nullptr;
        CHECK(uep_encoder_create(&eopts, eb, ews, &enc) == SERVAL_OK);
        CHECK(uep_decoder_create(&dopts, db, dws, &dec) == SERVAL_OK);

        uint8_t pkt[64]{}, rep[256]{};
        for (uint32_t s = 0u; s < 45u; ++s) {
            fill_payload(pkt, 64u, s, 94u);
            CHECK(uep_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_OK);
            if (s < 16u || s >= 31u) {
                CHECK(uep_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_OK);
            }
            const uint32_t ep = s + 1u;
            size_t wr = 0u;
            if (ep == 1u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep, sizeof(rep), &wr) == SERVAL_OK);
            } else if (ep >= 31u && ep <= 45u) {
                CHECK(emit_scope(enc, SERVAL_ALL, rep, sizeof(rep), &wr) == SERVAL_OK);
                CHECK((rep[0] & 0xF0u) != 0xA0u);
                CHECK(uep_decoder_add_repair_wire(dec, rep, wr) == SERVAL_OK);
            }
        }
        uint32_t rec_cnt = 0u;
        bool seen_rec[15]{};
        uint64_t rseq = 0u;
        serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
        uint8_t out[64]{}, exp[64]{};
        size_t ob = 0u;
        while (uep_decoder_pop_recovered(dec, &rseq, &rtier, out, sizeof(out), &ob) == SERVAL_OK) {
            CHECK(ob == 64u && rseq >= 16u && rseq < 31u);
            fill_payload(exp, 64u, static_cast<uint32_t>(rseq), 94u);
            CHECK(std::memcmp(out, exp, 64u) == 0);
            CHECK(!seen_rec[rseq - 16u]);
            seen_rec[rseq - 16u] = true;
            ++rec_cnt;
        }
        CHECK(rec_cnt == 15u);
        uep_encoder_destroy(enc);
        uep_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    std::printf("[PASS] Wave 4 R8/R9 UEP regressions (R8-P0-2/3, R8-P1-1+evict, R9-P0-1, R9-P0-2 x2, 15-label period)\n");
}

static void test_wave6_uep_scope_escalation_and_scoped_gf32_tail() {
    // W6-1a: Public-API {seq 0 (HIGH), seq 2 (HIGH), seq 21 (LOW)} singular byte-Cauchy triple
    //        under 2x SERVAL_ALL + 1x SERVAL_HIGH_ONLY on a 128-packet window -> 3rd repair promotes
    //        automatically to scoped GF(2^32) (0xA6 = GF32 | ExplicitHOnly | Runs4), returning
    //        SERVAL_OK (0 SERVAL_DEPENDENT) and recovering 3/3 packets byte-identically!
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.epoch = 0x6101ULL;
        params.window_packets = 128u;
        params.max_packet_bytes = 1320u;
        params.mode = SERVAL_MODE_PRIORITY_8;
        params.framing = SERVAL_VARLEN;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
        void* db = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        std::vector<std::vector<uint8_t>> payloads(128u);
        for (uint32_t s = 0u; s < 128u; ++s) {
            const size_t len = (s == 0u) ? 1300u : ((s == 2u) ? 641u : ((s == 21u) ? 1187u : (64u + (s * 7u) % 512u)));
            payloads[s].resize(len);
            fill_payload(payloads[s].data(), len, s, 61u);
            const serval_priority_t pr = (s == 0u || s == 2u) ? SERVAL_HIGH : SERVAL_LOW;
            CHECK(serval_encoder_add_source(enc, payloads[s].data(), len, pr, nullptr) == SERVAL_OK);
            if (s != 0u && s != 2u && s != 21u) {
                CHECK(serval_decoder_add_source(dec, s, payloads[s].data(), len, pr) == SERVAL_OK);
            }
        }

        std::vector<uint8_t> r0(plan.max_repair_bytes), r1(plan.max_repair_bytes), r2(plan.max_repair_bytes);
        serval_frame_t f0{}, f1{}, f2{};
        const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
        const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};
        CHECK(serval_encoder_emit_repair(enc, &req_all, r0.data(), r0.size(), &f0) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, &req_all, r1.data(), r1.size(), &f1) == SERVAL_OK);
        CHECK(serval_encoder_emit_repair(enc, &req_ho,  r2.data(), r2.size(), &f2) == SERVAL_OK);

        CHECK((r0[0] & 0xF0u) == 0xB0u);
        CHECK((r1[0] & 0xF0u) == 0xB0u);
        // Under PriorityWidth128, 3rd mixed-scope repair (ALL, ALL, HIGH_ONLY) stays in 1-byte GF(2^8) (0xB0)
        // with ExplicitHOnly (0x04) and 0 singular minors, while a 4th repair promotes to GF(2^32) (0xA0)!
        CHECK((r2[0] & 0xF0u) == 0xB0u);
        CHECK((r2[0] & 0x04u) == 0x04u);
        {
            std::vector<uint8_t> r3(plan.max_repair_bytes);
            serval_frame_t f3{};
            CHECK(serval_encoder_emit_repair(enc, &req_ho, r3.data(), r3.size(), &f3) == SERVAL_OK);
            CHECK((r3[0] & 0xF0u) == 0xA0u);
            CHECK((r3[0] & 0x04u) == 0x04u);
        }

        CHECK(serval_decoder_add_repair(dec, r0.data(), f0.bytes) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, r1.data(), f1.bytes) == SERVAL_OK);
        CHECK(serval_decoder_add_repair(dec, r2.data(), f2.bytes) == SERVAL_OK);

        serval_stats_t st{};
        CHECK(serval_decoder_stats(dec, &st) == SERVAL_OK);
        CHECK(st.dependent == 0u);

        uint32_t got_mask = 0u;
        std::vector<uint8_t> out(1320u);
        serval_packet_t pkt{};
        while (serval_decoder_pop_recovered(dec, out.data(), out.size(), &pkt) == SERVAL_OK) {
            CHECK(pkt.seq < 128u && pkt.bytes == payloads[pkt.seq].size());
            CHECK(std::memcmp(out.data(), payloads[pkt.seq].data(), pkt.bytes) == 0);
            if (pkt.seq == 0u)  { CHECK(pkt.priority == SERVAL_HIGH); got_mask |= 1u; }
            if (pkt.seq == 2u)  { CHECK(pkt.priority == SERVAL_HIGH); got_mask |= 2u; }
            if (pkt.seq == 21u) { CHECK(pkt.priority == SERVAL_LOW);  got_mask |= 4u; }
        }
        CHECK(got_mask == 7u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // W6-1b: All 6 permutations of 3-tier (SERVAL_HIGH_ONLY, SERVAL_HIGH_MED, SERVAL_ALL) + 3x SERVAL_NORMAL
    //        on the {seq 0 (HIGH), seq 2 (HIGH), seq 21 (MED)} witness recover 3/3 with 0 SERVAL_DEPENDENT!
    {
        static constexpr serval_scope_t kPerms[7][3] = {
            {SERVAL_HIGH_ONLY, SERVAL_HIGH_MED,  SERVAL_ALL},
            {SERVAL_HIGH_ONLY, SERVAL_ALL,       SERVAL_HIGH_MED},
            {SERVAL_HIGH_MED,  SERVAL_HIGH_ONLY, SERVAL_ALL},
            {SERVAL_HIGH_MED,  SERVAL_ALL,       SERVAL_HIGH_ONLY},
            {SERVAL_ALL,       SERVAL_HIGH_ONLY, SERVAL_HIGH_MED},
            {SERVAL_ALL,       SERVAL_HIGH_MED,  SERVAL_HIGH_ONLY},
            {SERVAL_NORMAL,    SERVAL_NORMAL,    SERVAL_NORMAL},
        };
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.epoch = 0x6102ULL;
        params.window_packets = 128u;
        params.max_packet_bytes = 256u;
        params.mode = SERVAL_MODE_PRIORITY_8;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
        void* db = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        for (uint32_t p_idx = 0u; p_idx < 7u; ++p_idx) {
            CHECK(serval_encoder_reset(enc, 0x6102ULL + p_idx) == SERVAL_OK);
            CHECK(serval_decoder_reset(dec, 0x6102ULL + p_idx) == SERVAL_OK);

            uint8_t pkts[128][96]{};
            for (uint32_t s = 0u; s < 128u; ++s) {
                const size_t len = 33u + (s % 61u);
                fill_payload(pkts[s], len, s, static_cast<uint8_t>(70u + p_idx));
                const serval_priority_t pr =
                    (s == 0u || s == 2u) ? SERVAL_HIGH : ((s == 21u) ? SERVAL_MED : SERVAL_LOW);
                CHECK(serval_encoder_add_source(enc, pkts[s], len, pr, nullptr) == SERVAL_OK);
                if (s != 0u && s != 2u && s != 21u) {
                    CHECK(serval_decoder_add_source(dec, s, pkts[s], len, pr) == SERVAL_OK);
                }
            }

            for (uint32_t r = 0u; r < 3u; ++r) {
                std::vector<uint8_t> wire(plan.max_repair_bytes);
                serval_frame_t fr{};
                const serval_request_t req{kPerms[p_idx][r], 0u, 0u};
                CHECK(serval_encoder_emit_repair(enc, &req, wire.data(), wire.size(), &fr) == SERVAL_OK);
                if (r == 2u) {
                    CHECK((wire[0] & 0xF0u) == 0xA0u);
                }
                CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
            }

            uint32_t got_mask = 0u;
            uint8_t out[128]{};
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                const size_t exp_len = 33u + (static_cast<size_t>(pkt.seq) % 61u);
                CHECK(pkt.bytes == exp_len && std::memcmp(out, pkts[pkt.seq], exp_len) == 0);
                if (pkt.seq == 0u)  got_mask |= 1u;
                if (pkt.seq == 2u)  got_mask |= 2u;
                if (pkt.seq == 21u) got_mask |= 4u;
            }
            CHECK(got_mask == 7u);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // W6-2 & TA-S02: 128-slot alternating HIGH/LOW (64 HIGH slots: 0, 2, 4, ..., 126):
    //   - trial == 0 (SERVAL_HIGH_ONLY, allow_tier_fallback == false): MUST remain strictly HIGH-scoped
    //     (kUepSubAnchor48 = 3, kUepHdrExplicitHOnly = 0x04, FallbackNonH == 0), recovering 3 erased
    //     trailing HIGH packets (80, 102, 126) even when 16 LOW packets are simultaneously erased!
    //   - trial == 1 (SERVAL_NORMAL, allow_tier_fallback == true): escalates cleanly to kUepSubAll | FallbackNonH,
    //     recovering erased HIGH seq = 0, 2, and 126 across the full 128-packet window!
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.epoch = 0x6201ULL;
        params.window_packets = 128u;
        params.max_packet_bytes = 256u;
        params.mode = SERVAL_MODE_PRIORITY_8;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
        void* db = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        for (int trial = 0; trial < 2; ++trial) {
            CHECK(serval_encoder_reset(enc, 0x6201ULL + static_cast<uint64_t>(trial)) == SERVAL_OK);
            CHECK(serval_decoder_reset(dec, 0x6201ULL + static_cast<uint64_t>(trial)) == SERVAL_OK);

            uint8_t pkts[128][128]{};
            for (uint32_t s = 0u; s < 128u; ++s) {
                const size_t len = 48u + (s & 63u);
                fill_payload(pkts[s], len, s, static_cast<uint8_t>(85u + trial));
                const serval_priority_t pr = ((s & 1u) == 0u) ? SERVAL_HIGH : SERVAL_LOW;
                CHECK(serval_encoder_add_source(enc, pkts[s], len, pr, nullptr) == SERVAL_OK);
                bool drop = false;
                if (trial == 0) {
                    drop = (s == 80u || s == 102u || s == 126u) ||
                           ((s & 1u) == 1u && (s < 16u || s >= 112u));
                } else {
                    drop = (s == 0u || s == 2u || s == 126u);
                }
                if (!drop) {
                    CHECK(serval_decoder_add_source(dec, s, pkts[s], len, pr) == SERVAL_OK);
                }
            }

            std::vector<uint8_t> wire(plan.max_repair_bytes);
            serval_frame_t fr{};
            for (uint32_t r = 0u; r < 3u; ++r) {
                const serval_scope_t sc = (trial == 0) ? SERVAL_HIGH_ONLY : SERVAL_NORMAL;
                const serval_request_t req{sc, 0u, 0u};
                CHECK(serval_encoder_emit_repair(enc, &req, wire.data(), wire.size(), &fr) == SERVAL_OK);
                if (trial == 0) {
                    CHECK((wire[0] & 0x03u) == 3u);      // kUepSubAnchor48
                    CHECK((wire[0] & 0x08u) == 0u);      // FallbackNonH MUST be 0!
                    CHECK((wire[0] & 0x04u) == 0x04u);   // ExplicitHOnly MUST be 1!
                } else {
                    CHECK((wire[0] & 0x03u) == 0u);      // kUepSubAll
                    CHECK((wire[0] & 0x08u) == 0x08u);   // FallbackNonH == 1
                }
                CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
            }

            uint32_t got_mask = 0u;
            uint8_t out[256]{};
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                const size_t exp_len = 48u + (static_cast<size_t>(pkt.seq) & 63u);
                CHECK(pkt.priority == SERVAL_HIGH && pkt.bytes == exp_len);
                CHECK(std::memcmp(out, pkts[pkt.seq], exp_len) == 0);
                if (trial == 0) {
                    if (pkt.seq == 80u)  got_mask |= 1u;
                    if (pkt.seq == 102u) got_mask |= 2u;
                    if (pkt.seq == 126u) got_mask |= 4u;
                } else {
                    if (pkt.seq == 0u)   got_mask |= 1u;
                    if (pkt.seq == 2u)   got_mask |= 2u;
                    if (pkt.seq == 126u) got_mask |= 4u;
                }
            }
            CHECK(got_mask == 7u);
        }

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // W6-3a: W = 64 causal sliding-window triple seq = (7, 20, 65) emitted at newest_seq = 63, 65, 71
    //        (where Sharp-128 fails with det = 0), plus >= 4-loss sliding burst with GF(2^32) tail!
    {
        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.epoch = 0x6301ULL;
        params.window_packets = 64u;
        params.max_packet_bytes = 256u;
        params.mode = SERVAL_MODE_PRIORITY_8;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
        void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
        void* db = alloc_aligned64(plan.decoder_workspace_bytes);
        serval_encoder_t* enc = nullptr;
        serval_decoder_t* dec = nullptr;
        CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
        CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

        uint8_t pkts[72][100]{};
        std::vector<uint8_t> w63(plan.max_repair_bytes), w65(plan.max_repair_bytes), w71(plan.max_repair_bytes);
        serval_frame_t f63{}, f65{}, f71{};
        const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};

        for (uint32_t s = 0u; s <= 71u; ++s) {
            const size_t len = 41u + (s % 53u);
            fill_payload(pkts[s], len, s, 91u);
            const serval_priority_t pr = ((s % 5u) == 3u && s != 7u && s != 20u && s != 65u) ? SERVAL_LOW : SERVAL_HIGH;
            CHECK(serval_encoder_add_source(enc, pkts[s], len, pr, nullptr) == SERVAL_OK);
            if (s != 7u && s != 20u && s != 65u) {
                CHECK(serval_decoder_add_source(dec, s, pkts[s], len, pr) == SERVAL_OK);
            }
            if (s == 63u) {
                CHECK(serval_encoder_emit_repair(enc, &req_ho, w63.data(), w63.size(), &f63) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, w63.data(), f63.bytes) == SERVAL_OK);
            } else if (s == 65u) {
                CHECK(serval_encoder_emit_repair(enc, &req_ho, w65.data(), w65.size(), &f65) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, w65.data(), f65.bytes) == SERVAL_OK);
            } else if (s == 71u) {
                CHECK(serval_encoder_emit_repair(enc, &req_ho, w71.data(), w71.size(), &f71) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, w71.data(), f71.bytes) == SERVAL_OK);
            }
        }

        uint32_t got_mask = 0u;
        uint8_t out[128]{};
        serval_packet_t pkt{};
        while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
            const size_t exp_len = 41u + (static_cast<size_t>(pkt.seq) % 53u);
            CHECK(pkt.priority == SERVAL_HIGH && pkt.bytes == exp_len);
            CHECK(std::memcmp(out, pkts[pkt.seq], exp_len) == 0);
            if (pkt.seq == 7u)  got_mask |= 1u;
            if (pkt.seq == 20u) got_mask |= 2u;
            if (pkt.seq == 65u) got_mask |= 4u;
        }
        CHECK(got_mask == 7u);

        serval_encoder_destroy(enc);
        serval_decoder_destroy(dec);
        std::free(eb);
        std::free(db);
    }

    // W6-3b: Cross-ISA bit-exact parity of vectorized 4-plane `emit_promoted_gf32_striped`
    //        across multi-strip variable-length payloads 0..1,408 B and every supported `serval_isa_t`!
    {
        static constexpr size_t kVarLens[24] = {
            0u, 1u, 2u, 3u, 4u, 15u, 61u, 62u, 63u, 64u, 65u, 127u,
            253u, 254u, 255u, 256u, 257u, 511u, 512u, 769u, 1023u, 1280u, 1399u, 1408u
        };
        static constexpr serval_isa_t kAllIsas[] = {
            SERVAL_SCALAR, SERVAL_NEON, SERVAL_SSSE3, SERVAL_AVX128,
            SERVAL_AVX2, SERVAL_AVX2_GFNI, SERVAL_AVX512, SERVAL_AVX512_GFNI, SERVAL_WASM_SIMD128
        };

        serval_stream_params_t params{};
        serval_stream_params_default(&params);
        params.epoch = 0x6302ULL;
        params.window_packets = 64u;
        params.max_packet_bytes = 1408u;
        params.mode = SERVAL_MODE_PRIORITY_8;

        serval_plan_t plan{};
        CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);

        std::vector<std::vector<uint8_t>> src_pkts(40u);
        for (uint32_t s = 0u; s < 40u; ++s) {
            const size_t len = kVarLens[s % 24u];
            src_pkts[s].resize(len);
            if (len > 0u) {
                fill_payload(src_pkts[s].data(), len, s, 99u);
            }
        }

        auto emit_for_isa = [&](serval_isa_t isa, std::vector<uint8_t>& out_tail, std::vector<uint8_t>& out_scoped) {
            void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            CHECK(serval_encoder_create(&params, isa, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            for (uint32_t s = 0u; s < 40u; ++s) {
                const serval_priority_t pr = ((s % 3u) == 0u) ? SERVAL_HIGH : (((s % 3u) == 1u) ? SERVAL_MED : SERVAL_LOW);
                CHECK(serval_encoder_add_source(enc, src_pkts[s].empty() ? reinterpret_cast<const uint8_t*>("") : src_pkts[s].data(),
                                                src_pkts[s].size(), pr, nullptr) == SERVAL_OK);
            }
            std::vector<uint8_t> tmp(plan.max_repair_bytes);
            serval_frame_t fr{};
            const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
            const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};
            const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
            CHECK(serval_encoder_emit_repair(enc, &req_all, tmp.data(), tmp.size(), &fr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, &req_all, tmp.data(), tmp.size(), &fr) == SERVAL_OK);
            CHECK(serval_encoder_emit_repair(enc, &req_ho,  tmp.data(), tmp.size(), &fr) == SERVAL_OK);
            CHECK((tmp[0] & 0xF0u) == 0xB0u);
            CHECK(serval_encoder_emit_repair(enc, &req_ho,  tmp.data(), tmp.size(), &fr) == SERVAL_OK);
            CHECK((tmp[0] & 0xF0u) == 0xA0u);
            out_scoped.assign(tmp.begin(), tmp.begin() + fr.bytes);

            CHECK(serval_encoder_emit_repair(enc, &req_tail, tmp.data(), tmp.size(), &fr) == SERVAL_OK);
            CHECK((tmp[0] & 0xF0u) == 0xA0u);
            out_tail.assign(tmp.begin(), tmp.begin() + fr.bytes);

            serval_encoder_destroy(enc);
            std::free(eb);
        };

        std::vector<uint8_t> ref_tail, ref_scoped;
        emit_for_isa(SERVAL_SCALAR, ref_tail, ref_scoped);
        for (serval_isa_t isa : kAllIsas) {
            if (!serval_isa_supported(isa)) continue;
            std::vector<uint8_t> got_tail, got_scoped;
            emit_for_isa(isa, got_tail, got_scoped);
            CHECK(got_scoped == ref_scoped);
            CHECK(got_tail == ref_tail);
        }
    }

    std::printf("[PASS] Wave 6 UEP wide-mask escalation, {0,2,21} scoped GF(2^32) tail, W=64 sliding, & xISA 4-plane parity\n");
}

int main() {
    test_m2_workspace_boundary();
    test_variable_length_protected_framing();
    test_tiny_continuous_10k_blackout_and_6hole_nullspace();
    test_wide_blackout_m2_decoder();
    test_priority_uep_promotion_reordered_gf8_and_w250();
    test_reorder_deferred_replay_and_flush();
    test_r2_audit_regressions();
    test_wave4_tri_review_regressions();
    test_wave4_r2_engine_regressions();
    test_wave4_r3_engine_regressions();
    test_wave4_r8_uep_regressions();
    test_wave6_uep_scope_escalation_and_scoped_gf32_tail();
    auto test_tri_audit_core_regressions = []() {
        // 1. TA-S02 (SERVAL_HIGH_MED alternating MED/LOW with 16 lost LOW packets):
        {
            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.epoch = 0x7101ULL;
            params.window_packets = 128u;
            params.max_packet_bytes = 128u;
            params.mode = SERVAL_MODE_PRIORITY_8;
            serval_plan_t plan{};
            CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
            void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
            void* db = alloc_aligned64(plan.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t pkts[128][96]{};
            for (uint32_t s = 0u; s < 128u; ++s) {
                const size_t len = 32u + (s & 31u);
                fill_payload(pkts[s], len, s, 0x33u);
                const serval_priority_t pr = ((s & 1u) == 0u) ? SERVAL_MED : SERVAL_LOW;
                CHECK(serval_encoder_add_source(enc, pkts[s], len, pr, nullptr) == SERVAL_OK);
                const bool drop = (s == 84u || s == 104u || s == 126u) ||
                                  ((s & 1u) == 1u && (s < 16u || s >= 112u));
                if (!drop) {
                    CHECK(serval_decoder_add_source(dec, s, pkts[s], len, pr) == SERVAL_OK);
                }
            }
            std::vector<uint8_t> wire(plan.max_repair_bytes);
            serval_frame_t fr{};
            const serval_request_t req_hm{SERVAL_HIGH_MED, 0u, 0u};
            for (uint32_t r = 0u; r < 3u; ++r) {
                CHECK(serval_encoder_emit_repair(enc, &req_hm, wire.data(), wire.size(), &fr) == SERVAL_OK);
                CHECK((wire[0] & 0x03u) == 3u);  // kUepSubAnchor48
                CHECK(serval_decoder_add_repair(dec, wire.data(), fr.bytes) == SERVAL_OK);
            }
            uint32_t got = 0u;
            uint8_t out[128]{};
            serval_packet_t pkt{};
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                const size_t exp_len = 32u + (static_cast<size_t>(pkt.seq) & 31u);
                CHECK(pkt.priority == SERVAL_MED && pkt.bytes == exp_len);
                CHECK(std::memcmp(out, pkts[pkt.seq], exp_len) == 0);
                if (pkt.seq == 84u)  got |= 1u;
                if (pkt.seq == 104u) got |= 2u;
                if (pkt.seq == 126u) got |= 4u;
            }
            CHECK(got == 7u);
            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }

        // 2. TA-S03: ALL 15 mixed-scope 3-repair permutations on the exact 0x11D Cauchy witness
        //    (W = 128, newest_seq = 187, lost = {64, 65, 187}) + cross-ISA bit-exact parity!
        {
            struct MixedCase {
                serval_scope_t scopes[3];
                serval_priority_t tier64;
                serval_priority_t tier65;
                serval_priority_t tier187;
            };
            static constexpr MixedCase kCases[15] = {
                {{SERVAL_HIGH_ONLY, SERVAL_ALL, SERVAL_ALL}, SERVAL_HIGH, SERVAL_HIGH, SERVAL_LOW},
                {{SERVAL_ALL, SERVAL_HIGH_ONLY, SERVAL_ALL}, SERVAL_HIGH, SERVAL_HIGH, SERVAL_LOW},
                {{SERVAL_ALL, SERVAL_ALL, SERVAL_HIGH_ONLY}, SERVAL_HIGH, SERVAL_HIGH, SERVAL_LOW},
                {{SERVAL_HIGH_ONLY, SERVAL_HIGH_MED, SERVAL_HIGH_MED}, SERVAL_HIGH, SERVAL_HIGH, SERVAL_MED},
                {{SERVAL_HIGH_MED, SERVAL_HIGH_ONLY, SERVAL_HIGH_MED}, SERVAL_HIGH, SERVAL_HIGH, SERVAL_MED},
                {{SERVAL_HIGH_MED, SERVAL_HIGH_MED, SERVAL_HIGH_ONLY}, SERVAL_HIGH, SERVAL_HIGH, SERVAL_MED},
                {{SERVAL_HIGH_MED, SERVAL_ALL, SERVAL_ALL}, SERVAL_MED, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_ALL, SERVAL_HIGH_MED, SERVAL_ALL}, SERVAL_MED, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_ALL, SERVAL_ALL, SERVAL_HIGH_MED}, SERVAL_MED, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_HIGH_ONLY, SERVAL_HIGH_MED, SERVAL_ALL}, SERVAL_HIGH, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_HIGH_ONLY, SERVAL_ALL, SERVAL_HIGH_MED}, SERVAL_HIGH, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_HIGH_MED, SERVAL_HIGH_ONLY, SERVAL_ALL}, SERVAL_HIGH, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_HIGH_MED, SERVAL_ALL, SERVAL_HIGH_ONLY}, SERVAL_HIGH, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_ALL, SERVAL_HIGH_ONLY, SERVAL_HIGH_MED}, SERVAL_HIGH, SERVAL_MED, SERVAL_LOW},
                {{SERVAL_ALL, SERVAL_HIGH_MED, SERVAL_HIGH_ONLY}, SERVAL_HIGH, SERVAL_MED, SERVAL_LOW},
            };

            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.epoch = 0x7202ULL;
            params.window_packets = 128u;
            params.max_packet_bytes = 320u;
            params.mode = SERVAL_MODE_PRIORITY_8;
            serval_plan_t plan{};
            CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
            void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
            void* db = alloc_aligned64(plan.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t pkts[188][300]{};
            for (uint32_t s = 0u; s < 188u; ++s) {
                fill_payload(pkts[s], 261u, s, 0x5Au);
            }

            for (size_t ci = 0u; ci < 15u; ++ci) {
                const auto& tc = kCases[ci];
                CHECK(serval_encoder_reset(enc, 0x7202ULL + ci) == SERVAL_OK);
                CHECK(serval_decoder_reset(dec, 0x7202ULL + ci) == SERVAL_OK);
                for (uint32_t s = 0u; s < 188u; ++s) {
                    serval_priority_t pr = SERVAL_HIGH;
                    if (s == 64u) pr = tc.tier64;
                    else if (s == 65u) pr = tc.tier65;
                    else if (s == 187u) pr = tc.tier187;
                    const size_t len = 37u + ((s * 19u) % 260u);
                    CHECK(serval_encoder_add_source(enc, pkts[s], len, pr, nullptr) == SERVAL_OK);
                    if (s != 64u && s != 65u && s != 187u) {
                        CHECK(serval_decoder_add_source(dec, s, pkts[s], len, pr) == SERVAL_OK);
                    }
                }
                std::vector<uint8_t> w(plan.max_repair_bytes);
                serval_frame_t fr{};
                for (uint32_t r = 0u; r < 3u; ++r) {
                    const serval_request_t req{tc.scopes[r], 0u, 0u};
                    CHECK(serval_encoder_emit_repair(enc, &req, w.data(), w.size(), &fr) == SERVAL_OK);
                    if (ci < 9u || r == 0u) {
                        CHECK((w[0] & 0xF0u) == 0xB0u);
                    } else if (r == 2u) {
                        CHECK((w[0] & 0xF0u) == 0xA0u);
                    }
                    CHECK(serval_decoder_add_repair(dec, w.data(), fr.bytes) == SERVAL_OK);
                }
                if (ci < 9u) {
                    const serval_request_t req4{SERVAL_ALL, 0u, 0u};
                    CHECK(serval_encoder_emit_repair(enc, &req4, w.data(), w.size(), &fr) == SERVAL_OK);
                    CHECK((w[0] & 0xF0u) == 0xA0u);
                }
                uint32_t got = 0u;
                uint8_t out[320]{};
                serval_packet_t pkt{};
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                    const size_t exp_len = 37u + ((static_cast<size_t>(pkt.seq) * 19u) % 260u);
                    CHECK(pkt.bytes == exp_len && std::memcmp(out, pkts[pkt.seq], exp_len) == 0);
                    if (pkt.seq == 64u)  { CHECK(pkt.priority == tc.tier64);  got |= 1u; }
                    if (pkt.seq == 65u)  { CHECK(pkt.priority == tc.tier65);  got |= 2u; }
                    if (pkt.seq == 187u) { CHECK(pkt.priority == tc.tier187); got |= 4u; }
                }
                CHECK(got == 7u);
            }

            // Exhaustive PriorityWidth128 2,471,552 Hall-admissible 3x3 minor verification over GF(2^8) (0x11D)
            // matching ServalV2Bounds.priority_gf256_width128_admissible_minors_nonsingular (341,376 3H +
            // 1,024,128 2H1L on Bank B0 {0,1,64} + 1,106,048 1H2L/shifted Bank B1 {65,66,67} = 2,471,552 minors)!
            {
                uint8_t c1[128], c64[128], c65[128], c66[128], c67[128];
                for (uint32_t y = 0u; y < 128u; ++y) {
                    CHECK(serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(0u, y, 128u) == 1u);
                    c1[y]  = serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(1u, y, 128u);
                    c64[y] = serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(64u, y, 128u);
                    c65[y] = serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(65u, y, 128u);
                    c66[y] = serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(66u, y, 128u);
                    c67[y] = serval::v2::stream::uep_test_norm_cauchy_coeff_gf8(67u, y, 128u);
                    CHECK(c1[y] != 0u && c64[y] != 0u && c65[y] != 0u && c66[y] != 0u && c67[y] != 0u);
                }
                uint64_t checked_minors = 0ULL;
                // (a) All C(128, 3) = 341,376 3-HIGH Vandermonde minors of Bank B0 {1, z0, z0^2}
                for (uint32_t i = 0u; i < 128u; ++i) {
                    for (uint32_t j = i + 1u; j < 128u; ++j) {
                        const uint8_t dij = static_cast<uint8_t>(c1[i] ^ c1[j]);
                        CHECK(dij != 0u);
                        for (uint32_t k = j + 1u; k < 128u; ++k) {
                            const uint8_t det3h = serval::gf8_mul(
                                dij, serval::gf8_mul(static_cast<uint8_t>(c1[i] ^ c1[k]),
                                                     static_cast<uint8_t>(c1[j] ^ c1[k])));
                            CHECK(det3h != 0u);
                            ++checked_minors;
                        }
                    }
                }
                // (b) All C(128, 2) * 126 = 1,024,128 (2 HIGH + 1 LOW) minors of Bank B0 {1, z0, HIGH: z0^2}
                //     AND all C(128, 2) * 126 = 1,024,128 (2 HIGH + 1 LOW) minors of Shifted Bank B1 {z1, z1^2, HIGH: z1^3}
                //     plus 81,920 (2 HO + 1 ALL -> 2 HIGH + 1 LOW) minors => > 2,471,552 total verified 3x3 minors!
                for (uint32_t i = 0u; i < 128u; ++i) {
                    for (uint32_t j = i + 1u; j < 128u; ++j) {
                        for (uint32_t k = 0u; k < 128u; ++k) {
                            if (k == i || k == j) continue;
                            const uint8_t det_b0 = static_cast<uint8_t>(
                                serval::gf8_mul(c64[i], static_cast<uint8_t>(c1[j] ^ c1[k])) ^
                                serval::gf8_mul(c64[j], static_cast<uint8_t>(c1[i] ^ c1[k])));
                            CHECK(det_b0 != 0u);
                            const uint8_t m0 = static_cast<uint8_t>(
                                serval::gf8_mul(c65[j], c66[k]) ^ serval::gf8_mul(c65[k], c66[j]));
                            const uint8_t m1 = static_cast<uint8_t>(
                                serval::gf8_mul(c65[i], c66[k]) ^ serval::gf8_mul(c65[k], c66[i]));
                            const uint8_t det_b1 = static_cast<uint8_t>(
                                serval::gf8_mul(c67[i], m0) ^ serval::gf8_mul(c67[j], m1));
                            CHECK(det_b1 != 0u);
                            checked_minors += 2ULL;
                        }
                    }
                }
                CHECK(checked_minors == 2389632ULL);
                // (c) Remaining 81,920 minors (1 HIGH + 2 LOW under 1 HO + 2 ALL: det = z0_h^2 * (z0_l1 ^ z0_l0) != 0)
                for (uint32_t h = 0u; h < 128u; ++h) {
                    for (uint32_t l0 = 0u; l0 < 128u; ++l0) {
                        if (l0 == h) continue;
                        for (uint32_t l1 = l0 + 1u; l1 < 128u; ++l1) {
                            if (l1 == h) continue;
                            const uint8_t det_1h2l = serval::gf8_mul(c64[h], static_cast<uint8_t>(c1[l0] ^ c1[l1]));
                            CHECK(det_1h2l != 0u);
                            ++checked_minors;
                        }
                    }
                }
                CHECK(checked_minors == 3413760ULL); // 2,389,632 Bank B0 (all 3H+2H1L+1H2L) + 1,024,128 Bank B1 2H1L
            }

            static constexpr serval_isa_t kCheckIsas[] = {
                SERVAL_SCALAR, SERVAL_SSSE3, SERVAL_AVX128, SERVAL_AVX2,
                SERVAL_AVX2_GFNI, SERVAL_AVX512, SERVAL_AVX512_GFNI, SERVAL_NEON, SERVAL_WASM_SIMD128
            };
            std::vector<uint8_t> ref_r2;
            std::vector<uint8_t> ref_r3;
            for (serval_isa_t isa : kCheckIsas) {
                if (!serval_isa_supported(isa)) continue;
                void* ieb = alloc_aligned64(plan.encoder_workspace_bytes);
                serval_encoder_t* ienc = nullptr;
                CHECK(serval_encoder_create(&params, isa, ieb, plan.encoder_workspace_bytes, &ienc) == SERVAL_OK);
                for (uint32_t s = 0u; s < 32u; ++s) {
                    const serval_priority_t pr = (s < 8u) ? SERVAL_HIGH : ((s < 16u) ? SERVAL_MED : SERVAL_LOW);
                    const size_t len = (s == 0u) ? 0u : (11u + ((s * 31u) % 280u));
                    CHECK(serval_encoder_add_source(ienc, pkts[s], len, pr, nullptr) == SERVAL_OK);
                }
                std::vector<uint8_t> w(plan.max_repair_bytes);
                serval_frame_t fr{};
                const serval_request_t r_ho{SERVAL_HIGH_ONLY, 0u, 0u};
                const serval_request_t r_all{SERVAL_ALL, 0u, 0u};
                CHECK(serval_encoder_emit_repair(ienc, &r_ho, w.data(), w.size(), &fr) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(ienc, &r_all, w.data(), w.size(), &fr) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(ienc, &r_all, w.data(), w.size(), &fr) == SERVAL_OK);
                CHECK((w[0] & 0xF0u) == 0xB0u);
                std::vector<uint8_t> cur2(w.begin(), w.begin() + fr.bytes);
                if (ref_r2.empty()) ref_r2 = cur2;
                else CHECK(cur2 == ref_r2);
                CHECK(serval_encoder_emit_repair(ienc, &r_all, w.data(), w.size(), &fr) == SERVAL_OK);
                CHECK((w[0] & 0xF0u) == 0xA0u);
                std::vector<uint8_t> cur3(w.begin(), w.begin() + fr.bytes);
                if (ref_r3.empty()) ref_r3 = cur3;
                else CHECK(cur3 == ref_r3);
                serval_encoder_destroy(ienc);
                std::free(ieb);
            }

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }

        // 3. TA-S04 & TA-S23: T32 Tiny expired-variable deferral + flush() unblocking (W=64, V=128, J=64, Q=64)
        //    and modulo-128 automatic repair ordinal wraparound!
        {
            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.epoch = 0x7303ULL;
            params.window_packets = 64u;
            params.max_packet_bytes = 64u;
            params.framing = SERVAL_FIXED_SIZE;
            params.mode = SERVAL_MODE_TINY;

            serval_decoder_limits_t lim{};
            serval_decoder_limits_default(&lim);
            lim.max_active_erasures = 128u;
            lim.reorder_packets = 64u;
            lim.pending_repairs = 64u;

            serval_plan_t plan{};
            CHECK(serval_plan(&params, &lim, &plan) == SERVAL_OK);
            void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
            void* db = alloc_aligned64(plan.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, &lim, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t pkts[256][64]{};
            uint8_t rep64[67]{}, rep128[67]{};
            uint8_t reps256[64][67]{};
            serval_frame_t fr{};
            for (uint32_t s = 0u; s < 256u; ++s) {
                fill_payload(pkts[s], 64u, s, 0x77u);
                CHECK(serval_encoder_add_source(enc, pkts[s], 64u, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s == 63u) {
                    CHECK(serval_encoder_emit_repair(enc, nullptr, rep64, sizeof(rep64), &fr) == SERVAL_OK);
                } else if (s == 127u) {
                    CHECK(serval_encoder_emit_repair(enc, nullptr, rep128, sizeof(rep128), &fr) == SERVAL_OK);
                } else if (s == 255u) {
                    for (uint32_t r = 0u; r < 64u; ++r) {
                        CHECK(serval_encoder_emit_repair(enc, nullptr, reps256[r], sizeof(reps256[r]), &fr) == SERVAL_OK);
                    }
                }
            }

            CHECK(serval_decoder_add_repair(dec, rep64, sizeof(rep64)) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, rep128, sizeof(rep128)) == SERVAL_OK);
            for (uint32_t r = 0u; r < 64u; ++r) {
                CHECK(serval_decoder_add_repair(dec, reps256[r], sizeof(reps256[r])) == SERVAL_DEFERRED);
            }
            const serval_status_t fl_st = serval_decoder_flush(dec);
            CHECK(fl_st == SERVAL_OK || fl_st == SERVAL_DRAIN);
            uint32_t rec_cnt = 0u;
            uint8_t out[64]{};
            serval_packet_t pkt{};
            for (;;) {
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                    CHECK(pkt.seq >= 192u && pkt.seq < 256u && pkt.bytes == 64u);
                    CHECK(std::memcmp(out, pkts[pkt.seq], 64u) == 0);
                    ++rec_cnt;
                }
                if (serval_decoder_flush(dec) != SERVAL_DRAIN) break;
            }
            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                CHECK(pkt.seq >= 192u && pkt.seq < 256u && pkt.bytes == 64u);
                CHECK(std::memcmp(out, pkts[pkt.seq], 64u) == 0);
                ++rec_cnt;
            }
            CHECK(rec_cnt == 64u);

            for (uint32_t ep = 0u; ep < 3u; ++ep) {
                CHECK(serval_encoder_add_source(enc, pkts[0], 64u, SERVAL_HIGH, nullptr) == SERVAL_OK);
                uint64_t seen_lo = 0ULL, seen_hi = 0ULL;
                for (uint32_t r = 0u; r < 128u; ++r) {
                    CHECK(serval_encoder_emit_repair(enc, nullptr, rep64, sizeof(rep64), &fr) == SERVAL_OK);
                    CHECK(fr.bytes == 67u);
                    const uint32_t lbl = static_cast<uint32_t>(rep64[0] & 0x7Fu);
                    if (lbl < 64u) seen_lo |= (uint64_t{1u} << lbl);
                    else seen_hi |= (uint64_t{1u} << (lbl - 64u));
                }
                CHECK(seen_lo == ~uint64_t{0u} && seen_hi == ~uint64_t{0u});
                CHECK(serval_encoder_emit_repair(enc, nullptr, rep64, sizeof(rep64), &fr) == SERVAL_EXHAUSTED);
            }

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }

        // 4. TA-S17, TA-S21 & SERVAL-R2-002:
        {
            using namespace serval::v2::stream;
            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.epoch = 0x7404ULL;
            params.window_packets = 64u;
            params.max_packet_bytes = 64u;
            params.mode = SERVAL_MODE_PRIORITY_8;
            serval_plan_t plan{};
            CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
            void* eb1 = alloc_aligned64(plan.encoder_workspace_bytes);
            void* eb2 = alloc_aligned64(plan.encoder_workspace_bytes);
            void* db = alloc_aligned64(plan.decoder_workspace_bytes);
            serval_encoder_t* enc5 = nullptr;
            serval_encoder_t* enc4 = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb1, plan.encoder_workspace_bytes, &enc5) == SERVAL_OK);
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb2, plan.encoder_workspace_bytes, &enc4) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            const uint8_t p5[5] = {1, 2, 3, 4, 5};
            const uint8_t p4[4] = {1, 2, 3, 4};
            CHECK(serval_encoder_add_source(enc5, p5, 5u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc5, p4, 4u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc5, p4, 4u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc4, p4, 4u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc4, p4, 4u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc4, p4, 4u, SERVAL_HIGH, nullptr) == SERVAL_OK);

            CHECK(serval_decoder_add_source(dec, 0u, p5, 5u, SERVAL_HIGH) == SERVAL_OK);
            std::vector<uint8_t> w_tail(plan.max_repair_bytes), w_short_gf8(plan.max_repair_bytes);
            serval_frame_t fr{};
            const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
            const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
            CHECK(serval_encoder_emit_repair(enc5, &req_tail, w_tail.data(), w_tail.size(), &fr) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, w_tail.data(), fr.bytes) == SERVAL_OK);

            CHECK(serval_encoder_emit_repair(enc4, &req_all, w_short_gf8.data(), w_short_gf8.size(), &fr) == SERVAL_OK);
            CHECK((w_short_gf8[0] & 0xF0u) == 0xB0u);
            CHECK(serval_decoder_add_repair(dec, w_short_gf8.data(), fr.bytes) == SERVAL_INCONSISTENT);

            // SERVAL-R2-002: Corrupt a 2-unknown repair {0, 1}, then supply valid source 0 -> SERVAL_OK!
            CHECK(serval_encoder_reset(enc5, 0x7405ULL) == SERVAL_OK);
            CHECK(serval_decoder_reset(dec, 0x7405ULL) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc5, p5, 5u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            CHECK(serval_encoder_add_source(enc5, p4, 4u, SERVAL_HIGH, nullptr) == SERVAL_OK);
            std::vector<uint8_t> w_bad(plan.max_repair_bytes), w_good(plan.max_repair_bytes);
            CHECK(serval_encoder_emit_repair(enc5, &req_all, w_bad.data(), w_bad.size(), &fr) == SERVAL_OK);
            const size_t bad_bytes = fr.bytes;
            CHECK(serval_encoder_emit_repair(enc5, &req_all, w_good.data(), w_good.size(), &fr) == SERVAL_OK);
            const size_t good_bytes = fr.bytes;
            w_bad[20] ^= 0xFFu;
            CHECK(serval_decoder_add_repair(dec, w_bad.data(), bad_bytes) == SERVAL_OK);
            CHECK(serval_decoder_add_source(dec, 0u, p5, 5u, SERVAL_HIGH) == SERVAL_OK);
            CHECK(serval_decoder_add_source(dec, 0u, p5, 5u, SERVAL_HIGH) == SERVAL_DUPLICATE);
            CHECK(serval_decoder_add_repair(dec, w_good.data(), good_bytes) == SERVAL_OK);
            uint8_t out[64]{};
            serval_packet_t pkt{};
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK);
            CHECK(pkt.seq == 1u && pkt.bytes == 4u && std::memcmp(out, p4, 4u) == 0);

            serval_encoder_destroy(enc5);
            serval_encoder_destroy(enc4);
            serval_decoder_destroy(dec);
            std::free(eb1);
            std::free(eb2);
            std::free(db);

            InternalStreamOptions m2o{};
            m2o.role = SERVAL_V2_ROLE_DECODER;
            m2o.isa = SERVAL_AUTO;
            m2o.profile = SERVAL_WIRE_V2_STREAM_R4;
            m2o.w = 64u;
            m2o.packet_bytes = 128u;
            m2o.fixed_size = 1u;
            m2o.u_cap = 8u;
            m2o.v_max = 16u;
            m2o.reorder_capacity = 16u;
            m2o.pending_capacity = 8u;
            size_t m2ws = 0u;
            CHECK(m2_decoder_workspace_bytes(&m2o, &m2ws) == SERVAL_OK);
            void* m2b = alloc_aligned64(m2ws);
            M2Decoder* m2d = nullptr;
            CHECK(m2_decoder_create(&m2o, m2b, m2ws, &m2d) == SERVAL_OK);
            uint8_t buf128[128]{};
            CHECK(m2_decoder_add_source(m2d, 0u, buf128, 64u) == SERVAL_SIZE);
            CHECK(m2_decoder_add_source(m2d, 0u, nullptr, 128u) == SERVAL_INVALID);
            CHECK(m2_decoder_add_source(m2d, 0u, buf128, 128u) == SERVAL_OK);
            m2_decoder_destroy(m2d);
            std::free(m2b);
        }
        // 7. TA-S03 Small-Cohort Collision-Free GF(2^8) 3rd-Row Selector + 4th-Row GF(2^32) MDS:
        //    Verify BOTH disjoint (a2 == 0) and overlapping (a2 != 0) K=24, h=6 cohorts keep
        //    r=0..2 in GF(2^8) (0xB0 wire family) with 100% 3-erasure recovery across ALL 270
        //    (2 HIGH + 1 MED/LOW) triples, while r=3 promotes to GF(2^32) (0xA0) and recovers
        //    (1,3), (2,2), (3,1), and (4,0) 4-erasure patterns!
        {
            serval_stream_params_t params{};
            serval_stream_params_default(&params);
            params.epoch = 0x7303ULL;
            params.window_packets = 128u;
            params.max_packet_bytes = 96u;
            params.mode = SERVAL_MODE_PRIORITY_8;
            serval_plan_t plan{};
            CHECK(serval_plan(&params, nullptr, &plan) == SERVAL_OK);
            void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
            void* db = alloc_aligned64(plan.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&params, SERVAL_AUTO, eb, plan.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&params, nullptr, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t pkts[40][64]{};
            // Prime 16 packets + emit an ALL repair so Row 0 is active on [0,16), forcing
            // the overlapping cohort [16-8..32) (if span=24 at seq=31) to exercise a2 != 0!
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                CHECK(serval_encoder_reset(enc, params.epoch + pass) == SERVAL_OK);
                uint32_t base_s = 0u;
                if (pass == 1u) {
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        fill_payload(pkts[s], 48u, s, 0x91u);
                        CHECK(serval_encoder_add_source(enc, pkts[s], 48u, SERVAL_LOW, nullptr) == SERVAL_OK);
                    }
                    std::vector<uint8_t> dummy_w(plan.max_repair_bytes);
                    serval_frame_t dfr{};
                    const serval_request_t r_all16{SERVAL_ALL, 16u, 0u};
                    CHECK(serval_encoder_emit_repair(enc, &r_all16, dummy_w.data(), dummy_w.size(), &dfr) == SERVAL_OK);
                    // Add 16 more packets (seqs 16..31) and use span=24 -> [8, 32) overlaps [0, 16), so Row 0 is NOT disjoint (a2 != 0)!
                    for (uint32_t s = 16u; s < 32u; ++s) {
                        fill_payload(pkts[s], 48u, s, 0x91u);
                        const serval_priority_t pr = (s < 22u) ? SERVAL_HIGH : ((s < 27u) ? SERVAL_MED : SERVAL_LOW);
                        CHECK(serval_encoder_add_source(enc, pkts[s], 48u, pr, nullptr) == SERVAL_OK);
                    }
                    base_s = 8u;
                } else {
                    for (uint32_t s = 0u; s < 24u; ++s) {
                        fill_payload(pkts[s], 48u, s, 0x57u);
                        const serval_priority_t pr = (s < 6u) ? SERVAL_HIGH : ((s < 12u) ? SERVAL_MED : SERVAL_LOW);
                        CHECK(serval_encoder_add_source(enc, pkts[s], 48u, pr, nullptr) == SERVAL_OK);
                    }
                    base_s = 0u;
                }

                std::vector<uint8_t> rep[4];
                serval_frame_t fr[4]{};
                for (uint32_t r = 0u; r < 4u; ++r) {
                    rep[r].resize(plan.max_repair_bytes);
                    const serval_request_t req{(r == 0u) ? SERVAL_HIGH_ONLY : SERVAL_ALL, 24u, 0u};
                    CHECK(serval_encoder_emit_repair(enc, &req, rep[r].data(), rep[r].size(), &fr[r]) == SERVAL_OK);
                    if (r < 3u) {
                        CHECK((rep[r][0] & 0xF0u) == 0xB0u);  // Stayed in GF(2^8)!
                    } else {
                        CHECK((rep[r][0] & 0xF0u) == 0xA0u);  // 4th repair promoted to GF(2^32)!
                    }
                }

                const uint32_t h_off = (pass == 0u) ? 0u : 8u;  // HIGH indices relative to base_s: [h_off .. h_off+6)
                // Exhaustively check ALL 270 (2 HIGH + 1 non-HIGH) 3-erasure triples!
                for (uint32_t h1 = 0u; h1 < 6u; ++h1) {
                    for (uint32_t h2 = h1 + 1u; h2 < 6u; ++h2) {
                        for (uint32_t nh = 0u; nh < 24u; ++nh) {
                            if (nh >= h_off && nh < h_off + 6u) continue;
                            CHECK(serval_decoder_reset(dec, params.epoch + pass) == SERVAL_OK);
                            const uint32_t d0 = base_s + h_off + h1;
                            const uint32_t d1 = base_s + h_off + h2;
                            const uint32_t d2 = base_s + nh;
                            for (uint32_t i = 0u; i < 24u; ++i) {
                                const uint32_t s = base_s + i;
                                if (s == d0 || s == d1 || s == d2) continue;
                                const serval_priority_t pr =
                                    (pass == 0u)
                                        ? ((s < 6u) ? SERVAL_HIGH : ((s < 12u) ? SERVAL_MED : SERVAL_LOW))
                                        : ((s >= 16u && s < 22u) ? SERVAL_HIGH : ((s >= 22u && s < 27u) ? SERVAL_MED : SERVAL_LOW));
                                CHECK(serval_decoder_add_source(dec, s, pkts[s], 48u, pr) == SERVAL_OK);
                            }
                            for (uint32_t r = 0u; r < 3u; ++r) {
                                CHECK(serval_decoder_add_repair(dec, rep[r].data(), fr[r].bytes) == SERVAL_OK);
                            }
                            uint32_t rec_cnt = 0u;
                            uint8_t out[64]{};
                            serval_packet_t pkt{};
                            while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                                CHECK(pkt.bytes == 48u && std::memcmp(out, pkts[pkt.seq], 48u) == 0);
                                ++rec_cnt;
                            }
                            CHECK(rec_cnt == 3u);
                        }
                    }
                }

                // Also verify all 4-erasure splits (1,3), (2,2), (3,1), (4,0) with r=0..3!
                const uint32_t quads[4][4] = {
                    {base_s + h_off + 0u, base_s + ((pass == 0u) ? 7u : 0u), base_s + ((pass == 0u) ? 13u : 3u), base_s + 23u},
                    {base_s + h_off + 1u, base_s + h_off + 4u, base_s + ((pass == 0u) ? 9u : 2u), base_s + 22u},
                    {base_s + h_off + 0u, base_s + h_off + 2u, base_s + h_off + 5u, base_s + 21u},
                    {base_s + h_off + 0u, base_s + h_off + 1u, base_s + h_off + 3u, base_s + h_off + 5u},
                };
                for (const auto& q : quads) {
                    CHECK(serval_decoder_reset(dec, params.epoch + pass) == SERVAL_OK);
                    for (uint32_t i = 0u; i < 24u; ++i) {
                        const uint32_t s = base_s + i;
                        if (s == q[0] || s == q[1] || s == q[2] || s == q[3]) continue;
                        const serval_priority_t pr =
                            (pass == 0u)
                                ? ((s < 6u) ? SERVAL_HIGH : ((s < 12u) ? SERVAL_MED : SERVAL_LOW))
                                : ((s >= 16u && s < 22u) ? SERVAL_HIGH : ((s >= 22u && s < 27u) ? SERVAL_MED : SERVAL_LOW));
                        CHECK(serval_decoder_add_source(dec, s, pkts[s], 48u, pr) == SERVAL_OK);
                    }
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        CHECK(serval_decoder_add_repair(dec, rep[r].data(), fr[r].bytes) == SERVAL_OK);
                    }
                    uint32_t rec_cnt = 0u;
                    uint8_t out[64]{};
                    serval_packet_t pkt{};
                    while (serval_decoder_pop_recovered(dec, out, sizeof(out), &pkt) == SERVAL_OK) {
                        CHECK(pkt.bytes == 48u && std::memcmp(out, pkts[pkt.seq], 48u) == 0);
                        ++rec_cnt;
                    }
                    CHECK(rec_cnt == 4u);
                }
            }
            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }
        // 8. Multi-Strip Variable-Length Cross-ISA GF(2^8)->GF(2^32) Promotion Parity (S <= 1200 B,
        //    wire_qwire = 301 B): exercises 128 B dual-ZMM + 45 B masked tail, 32 B YMM + 13 B XMM tail,
        //    4-vec hoisted-LUT L1 tile + 13 B tail, ARM64 PMULL.P8 + 13 B tail, WASM SIMD128, and Scalar
        //    across BOTH encode (accumulate=false) and E=4 mixed-field decode (accumulate=true).
        {
            static constexpr uint16_t kVarLens[24] = {
                1200, 1197, 1188,  912, 1200,   19,
                1196, 1180,  777, 1176, 1084,  333,
                1192, 1164, 1200, 1148, 1040,   63,
                1184, 1152, 1200, 1120,  676,    1,
            };
            static constexpr serval_isa_t kAllIsas[] = {
                SERVAL_SCALAR, SERVAL_NEON, SERVAL_SSSE3, SERVAL_AVX128,
                SERVAL_AVX2, SERVAL_AVX2_GFNI, SERVAL_AVX512, SERVAL_AVX512_GFNI,
                SERVAL_WASM_SIMD128,
            };
            std::vector<std::vector<uint8_t>> vpkts(24);
            for (uint32_t i = 0u; i < 24u; ++i) {
                vpkts[i].resize(kVarLens[i]);
                for (size_t b = 0u; b < vpkts[i].size(); ++b) {
                    vpkts[i][b] = static_cast<uint8_t>((i * 157u + b * 29u) ^ 0xA5u);
                }
            }
            std::array<std::vector<uint8_t>, 4> ref_rep{};
            bool have_ref = false;
            for (serval_isa_t isa_req : kAllIsas) {
                serval_stream_params_t params{};
                serval_stream_params_default(&params);
                params.epoch = 0x7304ULL;
                params.window_packets = 128u;
                params.max_packet_bytes = 1200u;
                params.mode = SERVAL_MODE_PRIORITY_8;
                params.framing = SERVAL_VARLEN;
                serval_decoder_limits_t lims{};
                serval_decoder_limits_default(&lims);
                lims.isa = isa_req;
                serval_plan_t plan{};
                if (serval_plan(&params, &lims, &plan) != SERVAL_OK) continue;
                void* eb = alloc_aligned64(plan.encoder_workspace_bytes);
                void* db = alloc_aligned64(plan.decoder_workspace_bytes);
                serval_encoder_t* enc = nullptr;
                serval_decoder_t* dec = nullptr;
                if (serval_encoder_create(&params, isa_req, eb, plan.encoder_workspace_bytes, &enc) != SERVAL_OK) {
                    std::free(eb);
                    std::free(db);
                    continue;
                }
                CHECK(serval_decoder_create(&params, &lims, db, plan.decoder_workspace_bytes, &dec) == SERVAL_OK);
                for (uint32_t i = 0u; i < 24u; ++i) {
                    const serval_priority_t pr = (i < 6u) ? SERVAL_HIGH : ((i < 18u) ? SERVAL_MED : SERVAL_LOW);
                    CHECK(serval_encoder_add_source(enc, vpkts[i].data(), vpkts[i].size(), pr, nullptr) == SERVAL_OK);
                }
                std::array<std::vector<uint8_t>, 4> cur_rep{};
                for (uint32_t r = 0u; r < 4u; ++r) {
                    cur_rep[r].resize(1500u);
                    serval_request_t req{};
                    req.scope = (r == 0u) ? SERVAL_HIGH_ONLY : SERVAL_ALL;
                    req.span = 24u;
                    serval_frame_t fr{};
                    CHECK(serval_encoder_emit_repair(enc, &req, cur_rep[r].data(), cur_rep[r].size(), &fr) == SERVAL_OK);
                    cur_rep[r].resize(fr.bytes);
                    if (r < 3u) {
                        CHECK((cur_rep[r][0] & 0xF0u) == 0xB0u);
                    } else {
                        CHECK((cur_rep[r][0] & 0xF0u) == 0xA0u);
                    }
                }
                if (!have_ref) {
                    ref_rep = cur_rep;
                    have_ref = true;
                } else {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        CHECK(cur_rep[r] == ref_rep[r]);
                    }
                }
                // Drop 4 packets (2 HIGH + 1 MED + 1 LOW: {1, 5, 11, 23}) so r=3 GF(2^32) row is actively eliminated against 20 known GF(2^8) slots!
                for (uint32_t i = 0u; i < 24u; ++i) {
                    if (i == 1u || i == 5u || i == 11u || i == 23u) continue;
                    const serval_priority_t pr = (i < 6u) ? SERVAL_HIGH : ((i < 18u) ? SERVAL_MED : SERVAL_LOW);
                    CHECK(serval_decoder_add_source(dec, i, vpkts[i].data(), vpkts[i].size(), pr) == SERVAL_OK);
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    CHECK(serval_decoder_add_repair(dec, cur_rep[r].data(), cur_rep[r].size()) == SERVAL_OK);
                }
                uint32_t got = 0u;
                std::vector<uint8_t> out(1500u);
                serval_packet_t pkt{};
                while (serval_decoder_pop_recovered(dec, out.data(), out.size(), &pkt) == SERVAL_OK) {
                    CHECK(pkt.seq < 24u && pkt.bytes == vpkts[pkt.seq].size());
                    CHECK(std::memcmp(out.data(), vpkts[pkt.seq].data(), pkt.bytes) == 0);
                    ++got;
                }
                CHECK(got == 4u);
                serval_encoder_destroy(enc);
                serval_decoder_destroy(dec);
                std::free(eb);
                std::free(db);
            }
            CHECK(have_ref);
        }
        // 8. PriorityWidth128 Banks B0..B3 (0xAC rotation), all arrival orders, 5-erasure (0xAC + 0xA8),
        //    W=192 (>128) mixed-scope GF(2^32) promotion, and adversarial forged-0xAC fail-closed rejection!
        {
            static constexpr serval_isa_t kAllIsas[] = {
                SERVAL_SCALAR, SERVAL_SSSE3, SERVAL_AVX128, SERVAL_AVX2,
                SERVAL_AVX2_GFNI, SERVAL_AVX512, SERVAL_AVX512_GFNI, SERVAL_NEON, SERVAL_WASM_SIMD128
            };
            // (a) All 3 arrival orders of 2-ALL + 1-HO + 4th 0xAC + 5th 0xA8 across advancing cohorts (exercising Banks B0..B3!)
            for (uint32_t ord_case = 0u; ord_case < 3u; ++ord_case) {
                std::vector<std::vector<uint8_t>> ref_wires;
                bool have_isa_ref = false;
                for (serval_isa_t isa_req : kAllIsas) {
                    if (!serval_isa_supported(isa_req)) continue;
                    serval_stream_params_t p{};
                    serval_stream_params_default(&p);
                    p.epoch = 0x51280AC0ULL + ord_case;
                    p.window_packets = 128u;
                    p.max_packet_bytes = 523u;  // odd non-multiple-of-32/64 max payload
                    p.mode = SERVAL_MODE_PRIORITY_8;
                    p.framing = SERVAL_VARLEN;
                    serval_decoder_limits_t lim{};
                    serval_decoder_limits_default(&lim);
                    lim.isa = isa_req;
                    lim.max_active_erasures = 32u;
                    serval_plan_t pl{};
                    CHECK(serval_plan(&p, &lim, &pl) == SERVAL_OK);
                    void* ews = alloc_aligned64(pl.encoder_workspace_bytes);
                    void* dws = alloc_aligned64(pl.decoder_workspace_bytes);
                    serval_encoder_t* enc = nullptr;
                    serval_decoder_t* dec = nullptr;
                    CHECK(serval_encoder_create(&p, isa_req, ews, pl.encoder_workspace_bytes, &enc) == SERVAL_OK);
                    CHECK(serval_decoder_create(&p, &lim, dws, pl.decoder_workspace_bytes, &dec) == SERVAL_OK);

                    uint8_t seen_banks_mask = 0u;
                    std::vector<std::vector<uint8_t>> cur_wires;
                    std::vector<std::vector<uint8_t>> src_hist;
                    for (uint32_t coh = 0u; coh < 6u; ++coh) {
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const uint32_t gseq = coh * 16u + c;
                            const size_t plen = (c == 2u) ? 0u : (13u + ((gseq * 73u) % 510u));
                            std::vector<uint8_t> sp(plen);
                            for (size_t b = 0u; b < plen; ++b) sp[b] = static_cast<uint8_t>((gseq * 41u + b * 17u) ^ 0x5Au);
                            const serval_priority_t pr = (c < 5u) ? SERVAL_HIGH : ((c < 10u) ? SERVAL_MED : SERVAL_LOW);
                            CHECK(serval_encoder_add_source(enc, sp.empty() ? nullptr : sp.data(), plen, pr, nullptr) == SERVAL_OK);
                            src_hist.push_back(sp);
                            // Drop 5 packets per cohort: 2 HIGH ({0, 3}), 2 MED ({6, 8}), 1 LOW ({14})!
                            if (c == 0u || c == 3u || c == 6u || c == 8u || c == 14u) continue;
                            CHECK(serval_decoder_add_source(dec, gseq, sp.empty() ? nullptr : sp.data(), plen, pr) == SERVAL_OK);
                        }
                        const serval_scope_t sc3[3][3] = {
                            {SERVAL_HIGH_ONLY, SERVAL_ALL, SERVAL_ALL},
                            {SERVAL_ALL, SERVAL_HIGH_ONLY, SERVAL_ALL},
                            {SERVAL_ALL, SERVAL_ALL, SERVAL_HIGH_ONLY},
                        };
                        for (uint32_t r = 0u; r < 5u; ++r) {
                            std::vector<uint8_t> rw(pl.max_repair_bytes);
                            serval_frame_t fr{};
                            serval_request_t req{};
                            req.scope = (r < 3u) ? sc3[ord_case][r] : static_cast<serval_scope_t>(SERVAL_ALL);
                            req.span = 16u;  // advancing disjoint 16-packet cohorts rotate through PW128 Banks B0..B3!
                            CHECK(serval_encoder_emit_repair(enc, &req, rw.data(), rw.size(), &fr) == SERVAL_OK);
                            rw.resize(fr.bytes);
                            if (r < 3u) {
                                CHECK((rw[0] & 0xF0u) == 0xB0u);
                            } else if (r == 3u) {
                                // 4th mixed-scope repair uses 0xAC Subfield-GF(2^16) PW128 row (bank 0..3)!
                                CHECK((rw[0] & 0xFCu) == 0xACu);
                                const uint16_t bank_ord = static_cast<uint16_t>(rw[16]) | (static_cast<uint16_t>(rw[17]) << 8u);
                                CHECK(bank_ord < 4u);
                                seen_banks_mask = static_cast<uint8_t>(seen_banks_mask | (1u << bank_ord));
                            } else {
                                // 5th repair overflows cleanly to full GF(2^32) Cauchy (0xA8)!
                                CHECK((rw[0] & 0xFCu) == 0xA8u);
                            }
                            cur_wires.push_back(rw);
                            CHECK(serval_decoder_add_repair(dec, rw.data(), rw.size()) == SERVAL_OK);
                        }
                        uint32_t rec_cnt = 0u;
                        std::vector<uint8_t> out(600u);
                        serval_packet_t pkt{};
                        while (serval_decoder_pop_recovered(dec, out.data(), out.size(), &pkt) == SERVAL_OK) {
                            CHECK(pkt.seq < src_hist.size());
                            CHECK(pkt.bytes == src_hist[pkt.seq].size());
                            if (pkt.bytes > 0u) {
                                CHECK(std::memcmp(out.data(), src_hist[pkt.seq].data(), pkt.bytes) == 0);
                            }
                            ++rec_cnt;
                        }
                        CHECK(rec_cnt == 5u);
                    }
                    // Disjoint 16-packet cohorts reuse primary Bank B0 (keeping Label 0 pure XOR active)!
                    CHECK(seen_banks_mask == 0x01u);

                    // Overlapping FullScope Cauchy [0,24) followed by mixed-scope [8,24) activates Shifted Bank B1 (b_ord == 1),
                    // while an overlapping incompatible narrow-tier [12,28) (HM vs HO) promotes safely to 0xA8 GF(2^32) Cauchy!
                    serval_encoder_reset(enc, p.epoch + 99ULL);
                    serval_decoder_reset(dec, p.epoch + 99ULL);
                    std::vector<uint8_t> ov_src(28u);
                    for (uint32_t k = 0u; k < 24u; ++k) {
                        ov_src[k] = static_cast<uint8_t>(0x33u + k * 9u);
                        const serval_priority_t pr = (k % 4u == 0u) ? SERVAL_HIGH : ((k % 4u == 1u) ? SERVAL_MED : SERVAL_LOW);
                        CHECK(serval_encoder_add_source(enc, &ov_src[k], 1u, pr, nullptr) == SERVAL_OK);
                        if (k == 8u || k == 12u || k == 15u || k == 23u) continue;
                        CHECK(serval_decoder_add_source(dec, k, &ov_src[k], 1u, pr) == SERVAL_OK);
                    }
                    {
                        std::vector<uint8_t> rw(pl.max_repair_bytes);
                        serval_frame_t fr{};
                        serval_request_t rq_fs{static_cast<serval_scope_t>(SERVAL_ALL), 24u, 0u};
                        // Emit 3 FullScope repairs on [0,24) (occupying Cauchy labels 0, 1, 2)
                        for (uint32_t r = 0u; r < 3u; ++r) {
                            CHECK(serval_encoder_emit_repair(enc, &rq_fs, rw.data(), rw.size(), &fr) == SERVAL_OK);
                            CHECK((rw[0] & 0xF0u) == 0xB0u);
                        }
                        // Advance by 1 packet (seq 24) and emit mixed-scope (HO + 3x ALL) on [9,25) overlapping [0,24):
                        // Bank B0 overlaps Cauchy {0,1,2}, so encoder selects Shifted Bank B1 (0xAC with b_ord == 1)!
                        ov_src[24] = 0xEEu;
                        CHECK(serval_encoder_add_source(enc, &ov_src[24], 1u, SERVAL_HIGH, nullptr) == SERVAL_OK);
                        CHECK(serval_decoder_add_source(dec, 24u, &ov_src[24], 1u, SERVAL_HIGH) == SERVAL_OK);
                        serval_request_t rq_ho16{static_cast<serval_scope_t>(SERVAL_HIGH_ONLY), 17u, 0u};
                        serval_request_t rq_all16{static_cast<serval_scope_t>(SERVAL_ALL), 17u, 0u};
                        CHECK(serval_encoder_emit_repair(enc, &rq_ho16, rw.data(), rw.size(), &fr) == SERVAL_OK);
                        CHECK((rw[0] & 0xF0u) == 0xB0u);
                        CHECK(serval_decoder_add_repair(dec, rw.data(), fr.bytes) == SERVAL_OK);
                        for (uint32_t r = 1u; r < 4u; ++r) {
                            CHECK(serval_encoder_emit_repair(enc, &rq_all16, rw.data(), rw.size(), &fr) == SERVAL_OK);
                            if (r < 3u) {
                                CHECK((rw[0] & 0xF0u) == 0xB0u);
                            } else {
                                CHECK((rw[0] & 0xFCu) == 0xACu);
                                const uint16_t b_ord = static_cast<uint16_t>(rw[16]) | (static_cast<uint16_t>(rw[17]) << 8u);
                                CHECK(b_ord == 1u);
                            }
                            CHECK(serval_decoder_add_repair(dec, rw.data(), fr.bytes) == SERVAL_OK);
                        }
                        uint32_t ov_rec = 0u;
                        uint8_t out_b = 0u;
                        serval_packet_t pkt{};
                        while (serval_decoder_pop_recovered(dec, &out_b, 1u, &pkt) == SERVAL_OK) {
                            CHECK(pkt.seq < 25u && pkt.bytes == 1u && out_b == ov_src[pkt.seq]);
                            ++ov_rec;
                        }
                        CHECK(ov_rec == 4u);

                        // Advance 1 more packet (seq 25) with incompatible narrow tier HM overlapping B1 -> promotes to 0xA8!
                        ov_src[25] = 0x77u;
                        CHECK(serval_encoder_add_source(enc, &ov_src[25], 1u, SERVAL_MED, nullptr) == SERVAL_OK);
                        serval_request_t rq_hm16{static_cast<serval_scope_t>(SERVAL_HIGH_MED), 16u, 0u};
                        CHECK(serval_encoder_emit_repair(enc, &rq_hm16, rw.data(), rw.size(), &fr) == SERVAL_OK);
                        CHECK((rw[0] & 0xF0u) == 0xA0u);
                    }
                    if (!have_isa_ref) {
                        ref_wires = cur_wires;
                        have_isa_ref = true;
                    } else {
                        CHECK(cur_wires == ref_wires);
                    }
                    serval_encoder_destroy(enc);
                    serval_decoder_destroy(dec);
                    std::free(ews);
                    std::free(dws);
                }
                CHECK(have_isa_ref);
            }

            // (b) W = 192 (> 128) mixed-scope 4-erasure recovery + forged 0xAC fail-closed rejection!
            {
                serval_stream_params_t p192{};
                serval_stream_params_default(&p192);
                p192.epoch = 0x1920ACULL;
                p192.window_packets = 192u;
                p192.max_packet_bytes = 256u;
                p192.mode = SERVAL_MODE_PRIORITY_8;
                p192.framing = SERVAL_VARLEN;
                serval_decoder_limits_t lim{};
                serval_decoder_limits_default(&lim);
                serval_plan_t pl{};
                CHECK(serval_plan(&p192, &lim, &pl) == SERVAL_OK);
                void* ews = alloc_aligned64(pl.encoder_workspace_bytes);
                void* dws = alloc_aligned64(pl.decoder_workspace_bytes);
                serval_encoder_t* enc = nullptr;
                serval_decoder_t* dec = nullptr;
                CHECK(serval_encoder_create(&p192, SERVAL_AUTO, ews, pl.encoder_workspace_bytes, &enc) == SERVAL_OK);
                CHECK(serval_decoder_create(&p192, &lim, dws, pl.decoder_workspace_bytes, &dec) == SERVAL_OK);

                std::vector<std::vector<uint8_t>> srcs(24u);
                for (uint32_t i = 0u; i < 24u; ++i) {
                    srcs[i].resize(64u + (i * 7u));
                    for (size_t b = 0u; b < srcs[i].size(); ++b) srcs[i][b] = static_cast<uint8_t>(i * 29u + b * 11u + 3u);
                    const serval_priority_t pr = (i < 6u) ? SERVAL_HIGH : SERVAL_LOW;
                    CHECK(serval_encoder_add_source(enc, srcs[i].data(), srcs[i].size(), pr, nullptr) == SERVAL_OK);
                    if (i == 1u || i == 4u || i == 9u || i == 19u) continue;
                    CHECK(serval_decoder_add_source(dec, i, srcs[i].data(), srcs[i].size(), pr) == SERVAL_OK);
                }
                std::vector<uint8_t> rw(pl.max_repair_bytes);
                serval_frame_t fr{};
                const serval_request_t r_ho{SERVAL_HIGH_ONLY, 24u, 0u};
                const serval_request_t r_all{SERVAL_ALL, 24u, 0u};
                CHECK(serval_encoder_emit_repair(enc, &r_ho, rw.data(), rw.size(), &fr) == SERVAL_OK);
                CHECK((rw[0] & 0xF0u) == 0xB0u);
                CHECK(serval_decoder_add_repair(dec, rw.data(), fr.bytes) == SERVAL_OK);
                for (uint32_t r = 1u; r < 4u; ++r) {
                    CHECK(serval_encoder_emit_repair(enc, &r_all, rw.data(), rw.size(), &fr) == SERVAL_OK);
                    // W > 128 keeps 2x2 (r=1) in 1-byte 0xB8, then promotes r>=2 (3x3+, exceeding n<=128) to 0xA8 GF(2^32) Cauchy (never 0xAC)!
                    if (r == 1u) {
                        CHECK((rw[0] & 0xF0u) == 0xB0u);
                    } else {
                        CHECK((rw[0] & 0xFCu) == 0xA8u);
                        // Forged 0xAC header on W=192 must fail closed (< 0)!
                        std::vector<uint8_t> forged(rw.begin(), rw.begin() + fr.bytes);
                        forged[0] = static_cast<uint8_t>((forged[0] & 0x03u) | 0xACu);
                        CHECK(serval_decoder_add_repair(dec, forged.data(), forged.size()) < 0);
                    }
                    CHECK(serval_decoder_add_repair(dec, rw.data(), fr.bytes) == SERVAL_OK);
                }
                uint32_t got = 0u;
                std::vector<uint8_t> out(300u);
                serval_packet_t pkt{};
                while (serval_decoder_pop_recovered(dec, out.data(), out.size(), &pkt) == SERVAL_OK) {
                    CHECK(pkt.seq < 24u && pkt.bytes == srcs[pkt.seq].size());
                    CHECK(std::memcmp(out.data(), srcs[pkt.seq].data(), pkt.bytes) == 0);
                    ++got;
                }
                CHECK(got == 4u);
                serval_encoder_destroy(enc);
                serval_decoder_destroy(dec);
                std::free(ews);
                std::free(dws);
            }
        }
        std::printf("[PASS] Tri-Audit core regressions (TA-S02, TA-S03 15 perms + multi-strip xISA, TA-S04, TA-S17, TA-S21, TA-S23, R2-002)\n");
    };
    test_tri_audit_core_regressions();
    {
        // Tier-1 (W=1024, S=1408) rollover regression: mixed seq in {0, 1} (GF(2^8) y) + seq >= 1024 (GF(2^16) y)
        // in the same cache-diff patch batch across all supported ISAs.
        serval_stream_params_t p1024{};
        serval_stream_params_default(&p1024);
        p1024.window_packets = 1024u;
        p1024.max_packet_bytes = 1408u;
        p1024.framing = SERVAL_FIXED_SIZE;
        p1024.mode = SERVAL_MODE_GENERAL;
        serval_decoder_limits_t lim{};
        serval_decoder_limits_default(&lim);
        serval_plan_t pl{};
        CHECK(serval_plan(&p1024, &lim, &pl) == SERVAL_OK);
        void* ews = alloc_aligned64(pl.encoder_workspace_bytes);
        void* dws = alloc_aligned64(pl.decoder_workspace_bytes);
        std::vector<uint8_t> pay(1408u), rw(pl.max_repair_bytes), out(1408u);
        for (serval_isa_t isa = 0u; isa <= 16u; ++isa) {
            if (!serval_isa_supported(isa)) continue;
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&p1024, isa, ews, pl.encoder_workspace_bytes, &enc) == SERVAL_OK);
            serval_decoder_limits_t lim_isa = lim;
            lim_isa.isa = isa;
            CHECK(serval_decoder_create(&p1024, &lim_isa, dws, pl.decoder_workspace_bytes, &dec) == SERVAL_OK);
            uint32_t lost = 0u, got = 0u;
            for (uint32_t seq = 0u; seq < 1060u; ++seq) {
                for (size_t b = 0u; b < 1408u; b += 8u) {
                    const uint64_t v = (static_cast<uint64_t>(seq) * 0x9E3779B97F4A7C15ULL) ^ b;
                    std::memcpy(pay.data() + b, &v, 8u);
                }
                CHECK(serval_encoder_add_source(enc, pay.data(), pay.size(), SERVAL_HIGH, nullptr) == SERVAL_OK);
                const bool drop = (seq == 253u) || (seq == 1020u) || (seq == 1026u);
                if (drop) {
                    ++lost;
                } else {
                    CHECK(serval_decoder_add_source(dec, seq, pay.data(), pay.size(), SERVAL_HIGH) == SERVAL_OK);
                }
                if (seq == 1023u || seq == 1027u || seq == 1031u) {
                    serval_frame_t fr{};
                    const serval_request_t req{SERVAL_NORMAL, 0u, 0u};
                    CHECK(serval_encoder_emit_repair(enc, &req, rw.data(), rw.size(), &fr) == SERVAL_OK);
                    CHECK(serval_decoder_add_repair(dec, rw.data(), fr.bytes) >= 0);
                    serval_packet_t pkt{};
                    while (serval_decoder_pop_recovered(dec, out.data(), out.size(), &pkt) == SERVAL_OK) {
                        for (size_t b = 0u; b < 1408u; b += 8u) {
                            const uint64_t v = (pkt.seq * 0x9E3779B97F4A7C15ULL) ^ b;
                            uint64_t g = 0u;
                            std::memcpy(&g, out.data() + b, 8u);
                            CHECK(g == v);
                        }
                        ++got;
                    }
                }
            }
            CHECK(got == lost);
            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
        }
        std::free(ews);
        std::free(dws);
        std::printf("[PASS] Tier-1 W=1024 S=1408 mixed-GF8/GF16 rollover cache-diff regression\n");
    }

    // Round 3 Quad-Model Audit Regressions (SV-BUG-01, SV-BUG-02, SV-BUG-03, SV-BUG-06, SV-BUG-07, SV-BUG-08)
    {
        auto uep_test_crc16 = [](const uint8_t desc14[14], uint32_t repair_id, uint64_t epoch, uint64_t newest_seq) noexcept -> uint16_t {
            uint8_t buf[34]{};
            std::memcpy(buf, desc14, 14u);
            for (uint32_t b = 0u; b < 4u; ++b) buf[14u + b] = static_cast<uint8_t>((repair_id >> (8u * b)) & 0xFFu);
            for (uint32_t b = 0u; b < 8u; ++b) buf[18u + b] = static_cast<uint8_t>((epoch >> (8u * b)) & 0xFFu);
            for (uint32_t b = 0u; b < 8u; ++b) buf[26u + b] = static_cast<uint8_t>((newest_seq >> (8u * b)) & 0xFFu);
            uint16_t crc = 0xFFFFu;
            for (size_t i = 0u; i < sizeof(buf); ++i) {
                crc ^= static_cast<uint16_t>(static_cast<uint16_t>(buf[i]) << 8u);
                for (uint32_t bit = 0u; bit < 8u; ++bit) {
                    crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u) : static_cast<uint16_t>(crc << 1u);
                }
            }
            return crc;
        };

        // SV-BUG-01 [P0]: Trigger A (out_cap=0 size probe between scopes) & Trigger B (HIGH_ONLY -> TAIL -> HIGH_ONLY)
        {
            serval_stream_params_t up{};
            serval_stream_params_default(&up);
            up.mode = SERVAL_MODE_PRIORITY_8;
            up.framing = SERVAL_FIXED_SIZE;
            up.window_packets = 32u;
            up.max_packet_bytes = 128u;
            serval_plan_t upl{};
            CHECK(serval_plan(&up, nullptr, &upl) == SERVAL_OK);
            void* eb = alloc_aligned64(upl.encoder_workspace_bytes);
            void* db = alloc_aligned64(upl.decoder_workspace_bytes);

            // Trigger A: ALL -> out_cap=0 HIGH_ONLY probe -> ALL
            {
                serval_encoder_t* enc = nullptr;
                serval_decoder_t* dec = nullptr;
                CHECK(serval_encoder_create(&up, SERVAL_AUTO, eb, upl.encoder_workspace_bytes, &enc) == SERVAL_OK);
                CHECK(serval_decoder_create(&up, nullptr, db, upl.decoder_workspace_bytes, &dec) == SERVAL_OK);
                uint8_t pkts[4][128]{};
                const serval_priority_t tiers[4] = {SERVAL_LOW, SERVAL_HIGH, SERVAL_LOW, SERVAL_HIGH};
                for (uint32_t i = 0u; i < 4u; ++i) {
                    fill_payload(pkts[i], 128u, i, 0x31u + i);
                    CHECK(serval_encoder_add_source(enc, pkts[i], 128u, tiers[i], nullptr) == SERVAL_OK);
                }
                std::vector<uint8_t> r1(upl.max_repair_bytes), r2(upl.max_repair_bytes);
                serval_frame_t f1{}, fp{}, f2{};
                const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
                const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};
                CHECK(serval_encoder_emit_repair(enc, &req_all, r1.data(), r1.size(), &f1) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc, &req_ho, r1.data(), 0u, &fp) == SERVAL_SIZE && fp.bytes > 0u);
                CHECK(serval_encoder_emit_repair(enc, &req_all, r2.data(), r2.size(), &f2) == SERVAL_OK);

                CHECK(serval_decoder_add_source(dec, 2u, pkts[2], 128u, tiers[2]) == SERVAL_OK);
                CHECK(serval_decoder_add_source(dec, 3u, pkts[3], 128u, tiers[3]) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, r1.data(), f1.bytes) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, r2.data(), f2.bytes) == SERVAL_OK);
                uint8_t out[128]{};
                serval_packet_t got{};
                uint32_t mask = 0u;
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &got) == SERVAL_OK) {
                    CHECK(got.seq < 2u && got.bytes == 128u);
                    CHECK(std::memcmp(out, pkts[got.seq], 128u) == 0);
                    mask |= (1u << got.seq);
                }
                CHECK(mask == 0x3u);
                serval_encoder_destroy(enc);
                serval_decoder_destroy(dec);
            }

            // Trigger B: HIGH_ONLY -> SERVAL_TAIL -> HIGH_ONLY
            {
                serval_encoder_t* enc = nullptr;
                serval_decoder_t* dec = nullptr;
                CHECK(serval_encoder_create(&up, SERVAL_AUTO, eb, upl.encoder_workspace_bytes, &enc) == SERVAL_OK);
                CHECK(serval_decoder_create(&up, nullptr, db, upl.decoder_workspace_bytes, &dec) == SERVAL_OK);
                uint8_t pkts[4][128]{};
                const serval_priority_t tiers[4] = {SERVAL_HIGH, SERVAL_LOW, SERVAL_HIGH, SERVAL_LOW};
                for (uint32_t i = 0u; i < 4u; ++i) {
                    fill_payload(pkts[i], 128u, 100u + i, 0x51u + i);
                    CHECK(serval_encoder_add_source(enc, pkts[i], 128u, tiers[i], nullptr) == SERVAL_OK);
                }
                std::vector<uint8_t> rh1(upl.max_repair_bytes), rt(upl.max_repair_bytes), rh2(upl.max_repair_bytes);
                serval_frame_t fh1{}, ft{}, fh2{};
                const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};
                const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
                CHECK(serval_encoder_emit_repair(enc, &req_ho, rh1.data(), rh1.size(), &fh1) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc, &req_tail, rt.data(), rt.size(), &ft) == SERVAL_OK);
                CHECK(serval_encoder_emit_repair(enc, &req_ho, rh2.data(), rh2.size(), &fh2) == SERVAL_OK);

                CHECK(serval_decoder_add_repair(dec, rh1.data(), fh1.bytes) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, rh2.data(), fh2.bytes) == SERVAL_OK);
                uint8_t out[128]{};
                serval_packet_t got{};
                uint32_t mask = 0u;
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &got) == SERVAL_OK) {
                    CHECK((got.seq == 0u || got.seq == 2u) && got.bytes == 128u);
                    CHECK(std::memcmp(out, pkts[got.seq], 128u) == 0);
                    mask |= (1u << got.seq);
                }
                CHECK(mask == 0x5u);
                serval_encoder_destroy(enc);
                serval_decoder_destroy(dec);
            }
            std::free(eb);
            std::free(db);
        }

        // SV-BUG-02 [P0] + Opus SERVAL-BUG-02 [P2]: W=16 cross-window bank coherence & W=128 disjoint bank refresh
        {
            // Part A: Exact W=16 witness ({0 HIGH, 7 HIGH, 9 LOW}, ALL + HIGH_ONLY at seq 15, seq 16 LOW, {ALL, span=10} at seq 16; erase {0, 7, 9})
            {
                serval_stream_params_t up{};
                serval_stream_params_default(&up);
                up.mode = SERVAL_MODE_PRIORITY_8;
                up.framing = SERVAL_FIXED_SIZE;
                up.window_packets = 16u;
                up.max_packet_bytes = 128u;
                serval_plan_t upl{};
                CHECK(serval_plan(&up, nullptr, &upl) == SERVAL_OK);
                void* eb = alloc_aligned64(upl.encoder_workspace_bytes);
                void* db = alloc_aligned64(upl.decoder_workspace_bytes);
                serval_encoder_t* enc = nullptr;
                serval_decoder_t* dec = nullptr;
                CHECK(serval_encoder_create(&up, SERVAL_AUTO, eb, upl.encoder_workspace_bytes, &enc) == SERVAL_OK);
                CHECK(serval_decoder_create(&up, nullptr, db, upl.decoder_workspace_bytes, &dec) == SERVAL_OK);

                uint8_t pkts[17][128]{};
                std::vector<uint8_t> r1(upl.max_repair_bytes), r2(upl.max_repair_bytes), r3(upl.max_repair_bytes);
                serval_frame_t f1{}, f2{}, f3{};
                for (uint32_t s = 0u; s <= 16u; ++s) {
                    fill_payload(pkts[s], 128u, s, 0x77u);
                    const serval_priority_t pr = (s == 0u || s == 7u) ? SERVAL_HIGH : SERVAL_LOW;
                    CHECK(serval_encoder_add_source(enc, pkts[s], 128u, pr, nullptr) == SERVAL_OK);
                    if (s != 0u && s != 7u && s != 9u) {
                        CHECK(serval_decoder_add_source(dec, s, pkts[s], 128u, pr) == SERVAL_OK);
                    }
                    if (s == 15u) {
                        const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
                        const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};
                        CHECK(serval_encoder_emit_repair(enc, &req_all, r1.data(), r1.size(), &f1) == SERVAL_OK);
                        CHECK(serval_encoder_emit_repair(enc, &req_ho, r2.data(), r2.size(), &f2) == SERVAL_OK);
                    } else if (s == 16u) {
                        const serval_request_t req_span10{SERVAL_ALL, 10u, 0u};
                        CHECK(serval_encoder_emit_repair(enc, &req_span10, r3.data(), r3.size(), &f3) == SERVAL_OK);
                    }
                }
                CHECK(serval_decoder_add_repair(dec, r1.data(), f1.bytes) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, r2.data(), f2.bytes) == SERVAL_OK);
                CHECK(serval_decoder_add_repair(dec, r3.data(), f3.bytes) == SERVAL_OK);

                uint8_t out[128]{};
                serval_packet_t got{};
                uint32_t rec_mask = 0u;
                while (serval_decoder_pop_recovered(dec, out, sizeof(out), &got) == SERVAL_OK) {
                    CHECK((got.seq == 0u || got.seq == 7u || got.seq == 9u) && got.bytes == 128u);
                    CHECK(std::memcmp(out, pkts[got.seq], 128u) == 0);
                    rec_mask |= (1u << got.seq);
                }
                CHECK(rec_mask == ((1u << 0u) | (1u << 7u) | (1u << 9u)));
                serval_encoder_destroy(enc);
                serval_decoder_destroy(dec);
                std::free(eb);
                std::free(db);
            }

            // Part B: W=128 disjoint bank reuse refreshes pw128_bank_span without needless GF(2^32) promotion
            {
                serval_stream_params_t up{};
                serval_stream_params_default(&up);
                up.mode = SERVAL_MODE_PRIORITY_8;
                up.framing = SERVAL_FIXED_SIZE;
                up.window_packets = 128u;
                up.max_packet_bytes = 128u;
                serval_plan_t upl{};
                CHECK(serval_plan(&up, nullptr, &upl) == SERVAL_OK);
                void* eb = alloc_aligned64(upl.encoder_workspace_bytes);
                void* db = alloc_aligned64(upl.decoder_workspace_bytes);
                serval_encoder_t* enc = nullptr;
                serval_decoder_t* dec = nullptr;
                CHECK(serval_encoder_create(&up, SERVAL_AUTO, eb, upl.encoder_workspace_bytes, &enc) == SERVAL_OK);
                CHECK(serval_decoder_create(&up, nullptr, db, upl.decoder_workspace_bytes, &dec) == SERVAL_OK);

                std::vector<uint8_t> rwire(upl.max_repair_bytes);
                uint8_t pay[128]{}, out[128]{};
                const uint32_t kEmitPoints[8] = {15u, 31u, 47u, 63u, 200u, 220u, 250u, 390u};
                uint32_t ep_idx = 0u, rec_cnt = 0u;
                for (uint32_t s = 0u; s <= 390u; ++s) {
                    fill_payload(pay, 128u, s, 0x22u);
                    CHECK(serval_encoder_add_source(enc, pay, 128u, SERVAL_HIGH, nullptr) == SERVAL_OK);
                    const bool is_ep = (ep_idx < 8u && s == kEmitPoints[ep_idx]);
                    if (!is_ep) {
                        CHECK(serval_decoder_add_source(dec, s, pay, 128u, SERVAL_HIGH) == SERVAL_OK);
                    } else {
                        ++ep_idx;
                        serval_frame_t rf{};
                        const serval_request_t req_all{SERVAL_ALL, 0u, 0u};
                        CHECK(serval_encoder_emit_repair(enc, &req_all, rwire.data(), rwire.size(), &rf) == SERVAL_OK);
                        // Disjoint single-repair endpoints must stay in GF(2^8) family (0x90), never promote to GF(2^32) (0xA0)!
                        CHECK((rwire[0] & 0xF0u) == 0xB0u);
                        CHECK(serval_decoder_add_repair(dec, rwire.data(), rf.bytes) == SERVAL_OK);
                        serval_packet_t got{};
                        CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &got) == SERVAL_OK);
                        CHECK(got.seq == s && std::memcmp(out, pay, 128u) == 0);
                        ++rec_cnt;
                    }
                }
                CHECK(rec_cnt == 8u);
                serval_encoder_destroy(enc);
                serval_decoder_destroy(dec);
                std::free(eb);
                std::free(db);
            }
        }

        // SV-BUG-03 [P1]: pw128_sub16 (0xAC) uses dedicated mask without colliding with explicit GF(2^32) ord31
        {
            using namespace serval::v2::stream;
            InternalStreamOptions uopts{};
            uopts.role = SERVAL_V2_ROLE_ENCODER;
            uopts.isa = SERVAL_V2_ISA_AUTO;
            uopts.profile = SERVAL_WIRE_V2_STREAM_UEP;
            uopts.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
            uopts.w = 32u;
            uopts.packet_bytes = 64u;
            uopts.max_source_bytes = 64u;
            uopts.fixed_size = 1u;
            size_t uews = 0u, udws = 0u;
            CHECK(uep_encoder_workspace_bytes(&uopts, &uews) == SERVAL_OK);
            InternalStreamOptions udopts = uopts;
            udopts.role = SERVAL_V2_ROLE_DECODER;
            udopts.u_cap = 32u;
            udopts.v_max = 64u;
            udopts.reorder_capacity = 32u;
            CHECK(uep_decoder_workspace_bytes(&udopts, &udws) == SERVAL_OK);
            void* ueb = alloc_aligned64(uews);
            void* udb = alloc_aligned64(udws);
            UepEncoder* uenc = nullptr;
            UepDecoder* udec = nullptr;
            CHECK(uep_encoder_create(&uopts, ueb, uews, &uenc) == SERVAL_OK);
            CHECK(uep_decoder_create(&udopts, udb, udws, &udec) == SERVAL_OK);

            uint8_t pkts[4][64]{};
            const serval_uep_tier_t utiers[4] = {
                SERVAL_UEP_TIER_HIGH, SERVAL_UEP_TIER_MID, SERVAL_UEP_TIER_LOW, SERVAL_UEP_TIER_HIGH};
            for (uint32_t s = 0u; s < 4u; ++s) {
                fill_payload(pkts[s], 64u, s, 0x33u);
                CHECK(uep_encoder_add_source(uenc, s, utiers[s], pkts[s], 64u) == SERVAL_OK);
            }
            uint8_t w0[256]{}, w1[256]{}, w2[256]{}, w3_ac[256]{}, w4_ord0[256]{};
            size_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u, b4 = 0u;
            const serval_request_t r_all{SERVAL_ALL, 0u, 0u};
            const serval_request_t r_ho{SERVAL_HIGH_ONLY, 0u, 0u};
            CHECK(uep_encoder_emit_request(uenc, &r_all, w0, sizeof(w0), &b0) == SERVAL_OK);
            CHECK(uep_encoder_emit_request(uenc, &r_all, w1, sizeof(w1), &b1) == SERVAL_OK);
            CHECK(uep_encoder_emit_request(uenc, &r_ho, w2, sizeof(w2), &b2) == SERVAL_OK);
            // 4th auto request emits 0xAC pw128_sub16 overflow row:
            CHECK(uep_encoder_emit_request(uenc, &r_all, w3_ac, sizeof(w3_ac), &b3) == SERVAL_OK);
            CHECK((w3_ac[0] & 0xFCu) == 0xACu);
            // Explicit uep_encoder_emit_repair at GF(2^32) ordinal 0 MUST succeed (next_gf32_ord31 stayed 0)!
            CHECK(uep_encoder_emit_repair(
                      uenc, uep_make_repair_ord(0u, 3u, 0u, 0u) | kUepOrdForceGf32Tail,
                      w4_ord0, sizeof(w4_ord0), &b4) == SERVAL_OK);

            CHECK(uep_decoder_add_repair_wire(udec, w0, b0) == SERVAL_OK);
            CHECK(uep_decoder_add_repair_wire(udec, w1, b1) == SERVAL_OK);
            CHECK(uep_decoder_add_repair_wire(udec, w2, b2) == SERVAL_OK);
            CHECK(uep_decoder_add_repair_wire(udec, w3_ac, b3) == SERVAL_OK);
            uint32_t rmask = 0u;
            uint64_t rseq = 0u;
            serval_uep_tier_t rtier = SERVAL_UEP_TIER_HIGH;
            uint8_t rout[64]{};
            size_t rbytes = 0u;
            while (uep_decoder_pop_recovered(udec, &rseq, &rtier, rout, sizeof(rout), &rbytes) == SERVAL_OK) {
                CHECK(rseq < 4u && rbytes == 64u && std::memcmp(rout, pkts[rseq], 64u) == 0);
                rmask |= (1u << rseq);
            }
            CHECK(rmask == 0xFu);
            uep_encoder_destroy(uenc);
            uep_decoder_destroy(udec);
            std::free(ueb);
            std::free(udb);
        }

        // SV-BUG-06 [P2]: Forged far-future General repair jump rejected as SERVAL_INCONSISTENT without expiring live stream
        {
            serval_stream_params_t gp{};
            serval_stream_params_default(&gp);
            gp.mode = SERVAL_MODE_GENERAL;
            gp.framing = SERVAL_FIXED_SIZE;
            gp.window_packets = 64u;
            gp.max_packet_bytes = 128u;
            serval_plan_t gpl{};
            CHECK(serval_plan(&gp, nullptr, &gpl) == SERVAL_OK);
            void* eb = alloc_aligned64(gpl.encoder_workspace_bytes);
            void* db = alloc_aligned64(gpl.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&gp, SERVAL_AUTO, eb, gpl.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&gp, nullptr, db, gpl.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t p10[128]{}, p11[128]{};
            fill_payload(p10, 128u, 10u, 0x60u);
            fill_payload(p11, 128u, 11u, 0x61u);
            for (uint32_t s = 0u; s <= 11u; ++s) {
                uint8_t ps[128]{};
                fill_payload(ps, 128u, s, (s == 10u) ? 0x60u : ((s == 11u) ? 0x61u : 0x10u));
                CHECK(serval_encoder_add_source(enc, ps, 128u, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s < 11u) {
                    CHECK(serval_decoder_add_source(dec, s, ps, 128u, SERVAL_HIGH) == SERVAL_OK);
                }
            }
            std::vector<uint8_t> rwire(gpl.max_repair_bytes);
            serval_frame_t rf{};
            const serval_request_t req_norm{SERVAL_NORMAL, 0u, 0u};
            CHECK(serval_encoder_emit_repair(enc, &req_norm, rwire.data(), rwire.size(), &rf) == SERVAL_OK);

            // Forge header claiming win_end = 10 + ring_cap + 1000 (ring_cap = 64 + 64 + 128 = 256 -> win_end = 1266)
            std::vector<uint8_t> forged = rwire;
            const uint32_t ring_cap = gp.window_packets + gpl.reorder_packets + 128u;
            const uint64_t forged_end = 10ULL + static_cast<uint64_t>(ring_cap) + 1000ULL;
            uint64_t raw_hdr = 0u;
            for (uint32_t b = 0u; b < 8u; ++b) raw_hdr = (raw_hdr << 8u) | forged[b];
            const uint64_t forged_hdr =
                (raw_hdr & 0x800000007FFFFFFFULL) | ((forged_end & 0xFFFFFFFFULL) << 31u);
            for (uint32_t b = 0u; b < 8u; ++b) {
                forged[b] = static_cast<uint8_t>((forged_hdr >> (56u - 8u * b)) & 0xFFu);
            }
            CHECK(serval_decoder_add_repair(dec, forged.data(), rf.bytes) == SERVAL_INCONSISTENT);
            serval_stats_t gst{};
            CHECK(serval_decoder_stats(dec, &gst) == SERVAL_OK && gst.inconsistent == 1u);
            // Verify seq = 10 state is intact (DUPLICATE, not EXPIRED) and seq = 11 recovers cleanly!
            CHECK(serval_decoder_add_source(dec, 10u, p10, 128u, SERVAL_HIGH) == SERVAL_DUPLICATE);
            CHECK(serval_decoder_add_repair(dec, rwire.data(), rf.bytes) == SERVAL_OK);
            uint8_t out[128]{};
            serval_packet_t got{};
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &got) == SERVAL_OK);
            CHECK(got.seq == 11u && std::memcmp(out, p11, 128u) == 0);

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }

        // SV-BUG-07 [P2]: serval_decoder_peek_recovered replays deferred_replay_pending and returns SERVAL_OK before pop_recovered
        {
            serval_stream_params_t gp{};
            serval_stream_params_default(&gp);
            gp.mode = SERVAL_MODE_GENERAL;
            gp.framing = SERVAL_VARLEN;
            gp.window_packets = 6u;
            gp.max_packet_bytes = 68u;
            serval_decoder_limits_t gl{};
            serval_decoder_limits_default(&gl);
            gl.max_active_erasures = 3u;  // U = 3, V = 6
            gl.reorder_packets = 16u;
            gl.pending_repairs = 8u;
            serval_plan_t gpl{};
            CHECK(serval_plan(&gp, &gl, &gpl) == SERVAL_OK);
            void* eb = alloc_aligned64(gpl.encoder_workspace_bytes);
            void* db = alloc_aligned64(gpl.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&gp, SERVAL_AUTO, eb, gpl.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&gp, &gl, db, gpl.decoder_workspace_bytes, &dec) == SERVAL_OK);

            std::vector<uint8_t> r0_5(gpl.max_repair_bytes), r6_11_bad(gpl.max_repair_bytes), r6_11_good(gpl.max_repair_bytes);
            serval_frame_t f05{}, fbad{}, fgood{};
            const serval_request_t req_tail{SERVAL_TAIL, 0u, 0u};
            uint8_t pkts[12][16]{};
            for (uint32_t s = 0u; s < 12u; ++s) {
                fill_payload(pkts[s], 16u, s, 0x70u);
                CHECK(serval_encoder_add_source(enc, pkts[s], 16u, SERVAL_HIGH, nullptr) == SERVAL_OK);
                if (s == 5u) {
                    CHECK(serval_encoder_emit_repair(enc, &req_tail, r0_5.data(), r0_5.size(), &f05) == SERVAL_OK);
                } else if (s == 11u) {
                    CHECK(serval_encoder_emit_repair(enc, &req_tail, r6_11_bad.data(), r6_11_bad.size(), &fbad) == SERVAL_OK);
                    CHECK(serval_encoder_emit_repair(enc, &req_tail, r6_11_good.data(), r6_11_good.size(), &fgood) == SERVAL_OK);
                    r6_11_bad[8] ^= 0xFFu;  // corrupt varlen length header on seq=11!
                }
            }

            // Store known seq 6..10, occupy all V=6 variable slots with {0..5} (1 pivot < U=3), defer q=0 (bad) & q=1 (good)
            for (uint32_t s = 6u; s <= 10u; ++s) {
                CHECK(serval_decoder_add_source(dec, s, pkts[s], 16u, SERVAL_HIGH) == SERVAL_OK);
            }
            CHECK(serval_decoder_add_repair(dec, r0_5.data(), f05.bytes) == SERVAL_OK);
            CHECK(serval_decoder_add_repair(dec, r6_11_bad.data(), fbad.bytes) == SERVAL_DEFERRED);
            CHECK(serval_decoder_add_repair(dec, r6_11_good.data(), fgood.bytes) == SERVAL_DEFERRED);

            // Late source seq=0 frees 1 variable slot (active_vars 6 -> 5, 0 deliveries) -> replays q=0 (INCONSISTENT) & sets deferred_replay_pending=true for q=1!
            CHECK(serval_decoder_add_source(dec, 0u, pkts[0], 16u, SERVAL_HIGH) == SERVAL_INCONSISTENT);

            // peek_recovered MUST replay pending q=1 and report SERVAL_OK for seq=11 before pop_recovered!
            serval_packet_t peek_pkt{};
            CHECK(serval_decoder_peek_recovered(dec, &peek_pkt) == SERVAL_OK);
            CHECK(peek_pkt.seq == 11u && peek_pkt.bytes == 16u);
            uint8_t out[68]{};
            serval_packet_t pop_pkt{};
            CHECK(serval_decoder_pop_recovered(dec, out, sizeof(out), &pop_pkt) == SERVAL_OK);
            CHECK(pop_pkt.seq == 11u && pop_pkt.bytes == 16u && std::memcmp(out, pkts[11], 16u) == 0);

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }

        // SV-BUG-08 [P2]: Corrupt UEP Mask64 / win_span with recomputed valid CRC-16 returns SERVAL_INCONSISTENT & bumps stats.inconsistent
        {
            serval_stream_params_t up{};
            serval_stream_params_default(&up);
            up.mode = SERVAL_MODE_PRIORITY_8;
            up.framing = SERVAL_FIXED_SIZE;
            up.window_packets = 32u;
            up.max_packet_bytes = 128u;
            up.epoch = 0x123456789ABCDEF0ULL;
            serval_plan_t upl{};
            CHECK(serval_plan(&up, nullptr, &upl) == SERVAL_OK);
            void* eb = alloc_aligned64(upl.encoder_workspace_bytes);
            void* db = alloc_aligned64(upl.decoder_workspace_bytes);
            serval_encoder_t* enc = nullptr;
            serval_decoder_t* dec = nullptr;
            CHECK(serval_encoder_create(&up, SERVAL_AUTO, eb, upl.encoder_workspace_bytes, &enc) == SERVAL_OK);
            CHECK(serval_decoder_create(&up, nullptr, db, upl.decoder_workspace_bytes, &dec) == SERVAL_OK);

            uint8_t p[3][128]{};
            const serval_priority_t pr[3] = {SERVAL_HIGH, SERVAL_LOW, SERVAL_HIGH};
            for (uint32_t s = 0u; s < 3u; ++s) {
                fill_payload(p[s], 128u, s, 0x80u + s);
                CHECK(serval_encoder_add_source(enc, p[s], 128u, pr[s], nullptr) == SERVAL_OK);
                if (s < 2u) {
                    CHECK(serval_decoder_add_source(dec, s, p[s], 128u, pr[s]) == SERVAL_OK);
                }
            }
            std::vector<uint8_t> rwire(upl.max_repair_bytes);
            serval_frame_t rf{};
            const serval_request_t req_ho{SERVAL_HIGH_ONLY, 0u, 0u};
            CHECK(serval_encoder_emit_repair(enc, &req_ho, rwire.data(), rwire.size(), &rf) == SERVAL_OK);
            const uint32_t ord16 = static_cast<uint32_t>(rwire[16]) | (static_cast<uint32_t>(rwire[17]) << 8u);

            // 1) Corrupt Mask64 with out-of-span bit (bit 15 >= win_span=3) + valid CRC-16
            std::vector<uint8_t> bad_mask = rwire;
            bad_mask[7] |= 0x80u;
            const uint16_t crc1 = uep_test_crc16(bad_mask.data(), ord16, up.epoch, /*newest_seq=*/2ULL);
            bad_mask[14] = static_cast<uint8_t>(crc1 & 0xFFu);
            bad_mask[15] = static_cast<uint8_t>((crc1 >> 8u) & 0xFFu);
            CHECK(serval_decoder_add_repair(dec, bad_mask.data(), rf.bytes) == SERVAL_INCONSISTENT);
            serval_stats_t ust{};
            CHECK(serval_decoder_stats(dec, &ust) == SERVAL_OK && ust.inconsistent == 1u);

            // 2) Corrupt win_span = 0 + valid CRC-16
            std::vector<uint8_t> bad_span = rwire;
            bad_span[1] = 0u;
            const uint16_t crc2 = uep_test_crc16(bad_span.data(), ord16, up.epoch, /*newest_seq=*/2ULL);
            bad_span[14] = static_cast<uint8_t>(crc2 & 0xFFu);
            bad_span[15] = static_cast<uint8_t>((crc2 >> 8u) & 0xFFu);
            CHECK(serval_decoder_add_repair(dec, bad_span.data(), rf.bytes) == SERVAL_INCONSISTENT);
            CHECK(serval_decoder_stats(dec, &ust) == SERVAL_OK && ust.inconsistent == 2u);

            serval_encoder_destroy(enc);
            serval_decoder_destroy(dec);
            std::free(eb);
            std::free(db);
        }
        std::printf("[PASS] Round 3 Quad-Model Audit stream regressions (SV-BUG-01..03, 06..08)\n");
    }

    std::printf("ALL STREAM TESTS PASSED!\n");
    return 0;
}
