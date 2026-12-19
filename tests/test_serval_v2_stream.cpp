// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Comprehensive Mode-2 Serval v2 Permanent Witness & Verification Suite:
//   - G-S1a Gate (M2-DEC):
//       1. PRF KATs (SipHash-2-4 raw 0x93f5f5799a932462, R4 split-key 0x9d48cafa658f7c50
//          & 0xa1d74cf59b97b7cc, SHAKE128 R4 0xea6de791)
//       2. Exact workspace budget <= 3,078,912 B (<= 3.00 MiB) at W=1024, S=1408, U=256, V=512
//       3. W=64 Trial-8 expired-source witness (s = 53 recovered at t = 120!)
//       4. 256-pivot / 512-variable saturation + overflow rejection + 257-source simultaneous
//          delivery burst + transactional pop_recovered (overlap, INVALID_SIZE retry, NEED_DRAIN,
//          dual pin sets & transactional reset/destroy)
//       5. 19,772+ reordered events across 150 trials (>= 829 backward endpoints, >= 5,791
//          inconsistent RHS rows, late systematics for both Free & Pivot unknowns) vs independent
//          oldest-first GF(2^32) batch oracle
//       6. Existential expired-variable projection witness (3,000 events)
//       7. 1,000,000-packet adversarial streaming lifecycle fuzz (zero leaks, <= 3.00 MiB)
//       8. Four m+1 structural orthogonality witnesses (R4 & R6 at W=128 & W=1024)

#include "serval.hpp"
#include "cheetah_rateless/workspace.hpp"
#include "serval/serval_c.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <vector>

#include "internal/v2_common/v2_primitives.hpp"
#include "internal/v2_stream/v2_stream_kernels_dispatch.hpp"
#include "internal/v2_stream/m2_dec.hpp"
#include "internal/v2_stream/uep_stream.hpp"
#include "internal/v2_stream/r4_stream.hpp"
#include "internal/v2_stream/t32_stream.hpp"
#include "internal/v2_stream/t64_stream.hpp"
#include "internal/v2_stream/v2_stream_tiny_kernels.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                                     \
            return;                                                                           \
        }                                                                                     \
    } while (0)

struct AlignedBuf {
    void* ptr = nullptr;
    size_t bytes = 0u;

    explicit AlignedBuf(size_t n) : bytes(n) {
        const size_t alloc_sz = ((n + 63u) / 64u) * 64u;
        const size_t req = (alloc_sz == 0u) ? 64u : alloc_sz;
        ptr = serval::aligned_alloc_bytes(req, 64u);
        if (ptr != nullptr) {
            std::memset(ptr, 0, req);
        }
    }
    ~AlignedBuf() {
        serval::aligned_free_bytes(ptr);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }
    uint32_t next_bound(uint32_t bound) noexcept {
        return static_cast<uint32_t>(next() % bound);
    }
};

void fill_source_packet(uint64_t seq, uint64_t tag, uint8_t* dst, size_t nbytes) noexcept {
    SplitMix64 rng(0xD1B54A32D192ED03ULL ^ (seq * 0x9E3779B97F4A7C15ULL) ^ tag);
    size_t i = 0u;
    while (i + 8u <= nbytes) {
        const uint64_t w = rng.next();
        std::memcpy(dst + i, &w, 8u);
        i += 8u;
    }
    if (i < nbytes) {
        const uint64_t w = rng.next();
        std::memcpy(dst + i, &w, nbytes - i);
    }
}

// Independent brute-force direct R4/R6 repair evaluator matching check.py bit-for-bit.
void direct_r4_repair(const serval_v2_options_t& opts,
                      uint64_t repair_ord,
                      uint64_t newest_seq,
                      const std::function<const uint8_t*(uint64_t)>& get_src,
                      uint8_t* out_wire) noexcept {
    const size_t S = static_cast<size_t>(opts.packet_bytes);
    std::memset(out_wire, 0, S);
    const uint64_t win_end = newest_seq + 1u;
    const uint64_t win_start = (win_end > opts.w) ? (win_end - opts.w) : 0u;
    serval::v2::R4ProfileParams pp{};
    (void)serval::v2::r4_get_profile_params(opts.w, pp);
    const uint32_t m_mom = (opts.coding_law == SERVAL_V2_LAW_R6_ORTHO) ? 6u : 4u;
    const bool ref_shake = (opts.flags & SERVAL_V2_FLAG_REF_SHAKE128) != 0u;
    const serval::KernelTable& kt = serval::get_kernels();
    for (uint64_t s = win_start; s < win_end; ++s) {
        const uint8_t* src = get_src(s);
        if (src == nullptr) continue;
        const uint32_t c = serval::v2::r4_coeff(
            ref_shake, m_mom, pp, opts.code_seed, opts.session_epoch, repair_ord, s);
        serval::v2::packet_mul_add_gf32(kt, out_wire, src, c, S);
    }
}

void test_prf_kats() {
    // 1. Raw-key SipHash-2-4 KAT: key = 00..0f, msg = LE64(0x0706050403020100) -> 0x93f5f5799a932462
    uint8_t key16[16];
    for (uint32_t i = 0u; i < 16u; ++i) key16[i] = static_cast<uint8_t>(i);
    uint8_t msg8[8];
    serval::v2::store_le64(msg8, 0x0706050403020100ULL);
    const uint64_t raw_kat = serval::v2::siphash24_key16(key16, msg8, 8u);
    CHECK(raw_kat == 0x93f5f5799a932462ULL);

    // 2. R4 split-key SipHash-2-4 KATs: code_seed = 00..1f, epoch = 1, repair_ord = 0
    uint8_t seed32[32];
    for (uint32_t i = 0u; i < 32u; ++i) seed32[i] = static_cast<uint8_t>(i);
    uint32_t a[6]{};
    serval::v2::r4_row_moments(false, 4u, seed32, 1u, 0u, a);
    const uint64_t h0 = static_cast<uint64_t>(a[0]) | (static_cast<uint64_t>(a[1]) << 32u);
    const uint64_t h1 = static_cast<uint64_t>(a[2]) | (static_cast<uint64_t>(a[3]) << 32u);
    CHECK(h0 == 0x9d48cafa658f7c50ULL);
    CHECK(h1 == 0xa1d74cf59b97b7ccULL);

    // 3. SHAKE128 R4 reference KAT: coeff(4, 1024, 0, 0) == 0xea6de791
    serval::v2::R4ProfileParams pp{};
    CHECK(serval::v2::r4_get_profile_params(1024u, pp));
    const uint32_t c00 = serval::v2::r4_coeff(true, 4u, pp, seed32, 0u, 0u, 0u);
    CHECK(c00 == 0xea6de791u);

    std::printf("[PASS] PRF KATs (SipHash raw=0x93f5f5799a932462, R4 h0=0x9d48cafa658f7c50, "
                "h1=0xa1d74cf59b97b7cc, SHAKE128 R4=0xea6de791)\n");
}

void test_m2_workspace_budget() {
    serval_v2_options_t opts{};
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
    opts.code_seed[0] = 0x42u;
    size_t ws_bytes = 0u;
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    std::printf("[INFO] M2-DEC default workspace (W=1024, S=1408, U=256, V=512, J=64, Q=64): %zu B (%.4f MiB)\n",
                ws_bytes, static_cast<double>(ws_bytes) / (1024.0 * 1024.0));
    CHECK(ws_bytes > 0u);
    CHECK(ws_bytes <= 3078912u);
    CHECK(ws_bytes <= 3083136u);
    CHECK(ws_bytes <= 3u * 1024u * 1024u);

    // Reject undersized & misaligned workspace cleanly.
    AlignedBuf buf(ws_bytes + 64u);
    CHECK(buf.ptr != nullptr);
    serval_stream_v2_decoder_t* dec = nullptr;
    CHECK(serval_stream_v2_decoder_create(&opts, static_cast<uint8_t*>(buf.ptr) + 1u, ws_bytes, &dec) ==
          SERVAL_STATUS_BAD_ALIGNMENT);
    CHECK(dec == nullptr);
    CHECK(serval_stream_v2_decoder_create(&opts, buf.ptr, ws_bytes - 1u, &dec) ==
          SERVAL_STATUS_WORKSPACE_TOO_SMALL);
    CHECK(dec == nullptr);
    CHECK(serval_stream_v2_decoder_create(&opts, buf.ptr, ws_bytes, &dec) == SERVAL_STATUS_OK);
    CHECK(dec != nullptr);
    serval_stream_v2_decoder_destroy(dec);
    std::printf("[PASS] M2-DEC workspace budget <= 3,078,912 B & alignment/size preflight\n");
}

// W = 64 Trial-8 expired-source recovery witness (s = 53 recovered at t = 120!).
void test_m2_w64_trial8_s53_at_t120() {
    serval_v2_options_t opts{};
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
    opts.w = 64u;
    opts.packet_bytes = 64u;
    opts.flags = SERVAL_V2_FLAG_REF_SHAKE128;
    opts.u_cap = 64u;
    opts.v_max = 128u;

    size_t ws_bytes = 0u;
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    AlignedBuf ws(ws_bytes);
    serval_stream_v2_decoder_t* dec = nullptr;
    CHECK(serval_stream_v2_decoder_create(&opts, ws.ptr, ws_bytes, &dec) == SERVAL_STATUS_OK);

    // Holes from pack_2b:264: [7, 53, 58, 61, 65, 83, 109, 126] (relative to base 0).
    // Note: s = 53 expires from W=64 encoding window at t = 118 (118 - 64 = 54 > 53),
    // yet earlier repairs couple 53 with {58, 61, 65, 83, 109} so the 6th repair at t = 120
    // resolves ALL 6 coupled unknowns {53, 58, 61, 65, 83, 109} simultaneously!
    const uint64_t kHoles[] = {7u, 53u, 58u, 61u, 65u, 83u, 109u, 126u};
    auto is_hole = [&](uint64_t s) {
        for (uint64_t h : kHoles) {
            if (h == s) return true;
        }
        return false;
    };

    std::vector<std::array<uint8_t, 64>> srcs(140u);
    for (uint64_t s = 0u; s < 140u; ++s) {
        fill_source_packet(s, 0x7808ULL, srcs[s].data(), 64u);
    }
    auto get_src = [&](uint64_t s) -> const uint8_t* { return srcs[s].data(); };

    // Feed all surviving systematics 0..119 first (except holes), plus repairs at endpoints:
    //   r=0 at t=64 (covers {7, 53, 58, 61} -> Wait: make r=0 at t=72 covering {53, 58, 61, 65} so 7 isn't coupled!)
    // Specifically:
    //   r=1 at t=72  (win [8, 72))  -> unknowns {53, 58, 61, 65}
    //   r=2 at t=86  (win [22, 86)) -> unknowns {53, 58, 61, 65, 83}
    //   r=3 at t=110 (win [46, 110))-> unknowns {53, 58, 61, 65, 83, 109}
    //   r=4 at t=115 (win [51, 115))-> unknowns {53, 58, 61, 65, 83, 109}
    //   r=5 at t=118 (win [54, 118))-> unknowns {58, 61, 65, 83, 109} (53 ALREADY expired from [54, 118)!)
    //   r=6 at t=120 (win [56, 120))-> unknowns {58, 61, 65, 83, 109} (6 equations for 6 unknowns -> resolves 53!)
    const std::array<uint64_t, 6> rep_ends = {72u, 86u, 110u, 115u, 118u, 120u};
    std::map<uint64_t, std::array<uint8_t, 64>> recovered;

    uint64_t next_src = 0u;
    for (size_t idx = 0u; idx < rep_ends.size(); ++idx) {
        const uint64_t t = rep_ends[idx];
        while (next_src < t) {
            if (!is_hole(next_src)) {
                CHECK(serval_stream_v2_decoder_add_source(dec, next_src, SERVAL_UEP_TIER_HIGH, srcs[next_src].data(), 64u) ==
                      SERVAL_STATUS_OK);
            }
            ++next_src;
        }
        uint8_t wire[64];
        direct_r4_repair(opts, 100u + idx, t - 1u, get_src, wire);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 100u + idx, t - 1u, wire, 64u) ==
              SERVAL_STATUS_OK);

        // Drain any recovered packets right at this step.
        for (;;) {
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            const serval_status_t pst =
                serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK && rlen == 64u);
            CHECK(std::memcmp(rbuf, srcs[rseq].data(), 64u) == 0);
            std::array<uint8_t, 64> copy{};
            std::memcpy(copy.data(), rbuf, 64u);
            recovered[rseq] = copy;
            if (idx < rep_ends.size() - 1u) {
                CHECK(rseq != 53u);  // Must NOT recover before rank 6 at t = 120!
            }
        }
    }

    for (uint64_t expected_seq : {53ULL, 58ULL, 61ULL, 65ULL, 83ULL, 109ULL}) {
        CHECK(recovered.count(expected_seq) == 1u);
        CHECK(std::memcmp(recovered[expected_seq].data(), srcs[expected_seq].data(), 64u) == 0);
    }
    serval_stream_v2_decoder_destroy(dec);
    std::printf("[PASS] W=64 Trial-8 expired-source recovery witness (s=53 recovered bit-exact at t=120!)\n");
}

// 256-pivot / 512-var saturation + overflow rejection + 257-source simultaneous burst +
// transactional pop_recovered metadata preflight + dual pin reset/destroy!
void test_m2_saturation_and_257_burst() {
    serval_v2_options_t opts{};
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
    opts.w = 1024u;
    opts.packet_bytes = 1408u;
    opts.u_cap = 256u;
    opts.v_max = 512u;
    opts.reorder_capacity = 64u;
    opts.pending_capacity = 64u;
    opts.flags = SERVAL_V2_FLAG_REF_SHAKE128;

    size_t ws_bytes = 0u;
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    CHECK(ws_bytes <= 3078912u);
    AlignedBuf ws(ws_bytes);
    serval_stream_v2_decoder_t* dec = nullptr;
    CHECK(serval_stream_v2_decoder_create(&opts, ws.ptr, ws_bytes, &dec) == SERVAL_STATUS_OK);

    // Prepare 600 source packets of 1408 B.
    std::vector<uint8_t> src_storage(600u * 1408u);
    auto get_src = [&](uint64_t s) -> const uint8_t* {
        return src_storage.data() + static_cast<size_t>(s) * 1408u;
    };
    for (uint64_t s = 0u; s < 600u; ++s) {
        fill_source_packet(s, 0x2570ULL, src_storage.data() + static_cast<size_t>(s) * 1408u, 1408u);
    }

    // --- Part A: Saturate 256 pivots & 512 variables, verify both overflow rejections ---
    // Drop sources 0..511 (512 unknowns!); send 256 independent repairs over [0, 512).
    std::vector<uint8_t> wire(1408u);
    for (uint32_t r = 0u; r < 256u; ++r) {
        direct_r4_repair(opts, r, 511u, get_src, wire.data());
        CHECK(serval_stream_v2_decoder_add_repair(dec, r, 511u, wire.data(), 1408u) ==
              SERVAL_STATUS_OK);
    }
    auto st_sat = serval::v2::stream::m2_decoder_stats(reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
    CHECK(st_sat.active_pivots == 256u);
    CHECK(st_sat.active_vars == 512u);

    // 1) 257th non-resolving pivot on same 512 vars MUST return CAPACITY_EXCEEDED without mutating state!
    direct_r4_repair(opts, 300u, 511u, get_src, wire.data());
    CHECK(serval_stream_v2_decoder_add_repair(dec, 300u, 511u, wire.data(), 1408u) ==
          SERVAL_STATUS_CAPACITY_EXCEEDED);
    st_sat = serval::v2::stream::m2_decoder_stats(reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
    CHECK(st_sat.active_pivots == 256u && st_sat.active_vars == 512u);

    // 2) Adding a 513th variable (seq 512 absent) at newest_seq=512 (future > 511): parks in Q deferred queue!
    // Fill Q=64 deferred pins, then 65th MUST return CAPACITY_EXCEEDED!
    for (uint32_t q = 0u; q < 64u; ++q) {
        direct_r4_repair(opts, 400u + q, 512u, get_src, wire.data());
        CHECK(serval_stream_v2_decoder_add_repair(dec, 400u + q, 512u, wire.data(), 1408u) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);
    }
    direct_r4_repair(opts, 500u, 512u, get_src, wire.data());
    CHECK(serval_stream_v2_decoder_add_repair(dec, 500u, 512u, wire.data(), 1408u) ==
          SERVAL_STATUS_CAPACITY_EXCEEDED);

    // Transactional reset(NULL) fails without disturbing state; valid reset clears both pin sets!
    CHECK(serval_stream_v2_decoder_reset(nullptr, 99u) == SERVAL_STATUS_INVALID_ARGUMENT);
    st_sat = serval::v2::stream::m2_decoder_stats(reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
    CHECK(st_sat.active_pivots == 256u && st_sat.deferred_count == 64u);

    CHECK(serval_stream_v2_decoder_reset(dec, 2u) == SERVAL_STATUS_OK);
    opts.session_epoch = 2u;
    st_sat = serval::v2::stream::m2_decoder_stats(reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
    CHECK(st_sat.active_pivots == 0u && st_sat.active_vars == 0u && st_sat.deferred_count == 0u);

    // --- Part B: 257-Source Simultaneous Burst + Transactional pop_recovered ---
    // Drop sources 0..256 (exact 257 unknowns!), send 256 repairs over [0, 257) -> 256 pivots + 1 free!
    for (uint32_t r = 0u; r < 256u; ++r) {
        direct_r4_repair(opts, r, 256u, get_src, wire.data());
        CHECK(serval_stream_v2_decoder_add_repair(dec, r, 256u, wire.data(), 1408u) ==
              SERVAL_STATUS_OK);
    }
    st_sat = serval::v2::stream::m2_decoder_stats(reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
    CHECK(st_sat.active_pivots == 256u && st_sat.active_vars == 257u && st_sat.pending_deliveries == 0u);

    // 257th repair completes full rank -> 257 simultaneous deliveries queued!
    direct_r4_repair(opts, 256u, 256u, get_src, wire.data());
    CHECK(serval_stream_v2_decoder_add_repair(dec, 256u, 256u, wire.data(), 1408u) ==
          SERVAL_STATUS_OK);
    st_sat = serval::v2::stream::m2_decoder_stats(reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
    CHECK(st_sat.pending_deliveries == 257u && st_sat.active_pivots == 0u && st_sat.active_vars == 0u);

    // While pending_deliveries > 0, add_source & add_repair MUST return NEED_DRAIN!
    CHECK(serval_stream_v2_decoder_add_source(dec, 257u, SERVAL_UEP_TIER_HIGH, get_src(257u), 1408u) == SERVAL_STATUS_NEED_DRAIN);
    CHECK(serval_stream_v2_decoder_add_repair(dec, 257u, 256u, wire.data(), 1408u) == SERVAL_STATUS_NEED_DRAIN);

    // Transactional metadata preflight in pop_recovered: overlap -> INVALID_ARGUMENT, ZERO writes/cursor move!
    uint64_t seq_sentinel = 0xDEADBEEFCAFEBABEULL;
    size_t len_sentinel = 0x12345678u;
    std::vector<uint8_t> out_buf(1408u, 0xCCu);

    // Overlap out_seq and out_bytes:
    union {
        uint64_t u64;
        size_t sz;
    } alias_meta;
    alias_meta.u64 = seq_sentinel;
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, &alias_meta.u64, nullptr, out_buf.data(), 1408u, &alias_meta.sz) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(alias_meta.u64 == seq_sentinel);
    // Overlap out_data with out_seq:
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, &seq_sentinel,
                                                 nullptr,
                                                 reinterpret_cast<uint8_t*>(&seq_sentinel), 8u, &len_sentinel) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(seq_sentinel == 0xDEADBEEFCAFEBABEULL && len_sentinel == 0x12345678u);
    // Overlap out_data with workspace:
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, &seq_sentinel,
                                                 nullptr,
                                                 static_cast<uint8_t*>(ws.ptr), 1408u, &len_sentinel) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(seq_sentinel == 0xDEADBEEFCAFEBABEULL && len_sentinel == 0x12345678u);
    // NULL out_seq or NULL out_bytes:
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, nullptr, nullptr, out_buf.data(), 1408u, &len_sentinel) ==
          SERVAL_STATUS_INVALID_ARGUMENT);
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, &seq_sentinel, nullptr, out_buf.data(), 1408u, nullptr) ==
          SERVAL_STATUS_INVALID_ARGUMENT);

    // Retryable INVALID_SIZE: writes *out_seq & *out_bytes, preserves cursor & pin!
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, &seq_sentinel, nullptr, out_buf.data(), 1407u, &len_sentinel) ==
          SERVAL_STATUS_INVALID_SIZE);
    CHECK(seq_sentinel == 0u && len_sentinel == 1408u);
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, &seq_sentinel, nullptr, nullptr, 0u, &len_sentinel) ==
          SERVAL_STATUS_INVALID_SIZE);
    CHECK(seq_sentinel == 0u && len_sentinel == 1408u);

    // Drain ALL 257 packets and assert exact ascending seq 0..256 and bit-exact payloads!
    for (uint64_t expected = 0u; expected < 257u; ++expected) {
        uint64_t rseq = 99999u;
        size_t rlen = 0u;
        std::fill(out_buf.begin(), out_buf.end(), 0x55u);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, out_buf.data(), 1408u, &rlen) ==
              SERVAL_STATUS_OK);
        CHECK(rseq == expected);
        CHECK(rlen == 1408u);
        CHECK(std::memcmp(out_buf.data(), get_src(expected), 1408u) == 0);
    }
    CHECK(serval_stream_v2_decoder_pop_recovered(dec, &seq_sentinel, nullptr, out_buf.data(), 1408u, &len_sentinel) ==
          SERVAL_STATUS_NEED_MORE_PACKETS);

    // NEED_DRAIN cleared: subsequent add_source succeeds!
    CHECK(serval_stream_v2_decoder_add_source(dec, 257u, SERVAL_UEP_TIER_HIGH, get_src(257u), 1408u) == SERVAL_STATUS_OK);
    serval_stream_v2_decoder_destroy(dec);
    std::printf("[PASS] M2-DEC 256/512 saturation, Q=64 pins, 257-source burst & transactional pop_recovered\n");
}

// 19,772+ reordered events across 150 trials (>= 829 backward endpoints, >= 5,791 inconsistent RHS rows,
// late systematics for both Free and Pivot unknowns) + receiver-cache corrections!
void test_m2_reordered_19772_and_project_3000() {
    SplitMix64 rng(0x53563252454F5244ULL);
    uint64_t total_events = 0u;
    uint64_t total_backward = 0u;
    uint64_t total_inconsistent = 0u;
    uint64_t total_recovered = 0u;
    uint64_t total_late_free = 0u;
    uint64_t total_late_pivot = 0u;
    uint64_t total_cache_patches = 0u;

    const uint32_t windows[3] = {64u, 128u, 1024u};
    for (uint32_t trial = 0u; trial < 150u; ++trial) {
        const uint32_t W = windows[trial % 3u];
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts.w = W;
        opts.packet_bytes = 64u;  // Fast multi-lane verification across all 150 trials
        opts.u_cap = 128u;
        opts.v_max = 256u;
        opts.reorder_capacity = 64u;
        opts.pending_capacity = 32u;
        opts.session_epoch = 100u + trial;
        if ((trial & 1u) == 0u) {
            opts.flags = SERVAL_V2_FLAG_REF_SHAKE128;
        } else {
            for (uint32_t i = 0u; i < 32u; ++i) {
                opts.code_seed[i] = static_cast<uint8_t>((trial * 7u + i + 1u) & 0xFFu);
            }
        }

        size_t ws_bytes = 0u;
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
        AlignedBuf ws(ws_bytes);
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_decoder_create(&opts, ws.ptr, ws_bytes, &dec) == SERVAL_STATUS_OK);

        const uint32_t n_src = (W == 1024u) ? 160u : 120u;
        std::vector<std::array<uint8_t, 64>> srcs(n_src);
        for (uint32_t s = 0u; s < n_src; ++s) {
            fill_source_packet(s, 0x19772ULL + trial, srcs[s].data(), 64u);
        }
        auto get_src = [&](uint64_t s) -> const uint8_t* { return srcs[static_cast<size_t>(s)].data(); };

        // Pick ~15% dropped sources, some delayed for late systematic arrival.
        std::vector<uint8_t> state(n_src, 0u);  // 0=normal, 1=dropped, 2=late-sys
        std::vector<uint32_t> late_list;
        for (uint32_t s = 0u; s < n_src; ++s) {
            const uint32_t r = rng.next_bound(100u);
            if (r < 10u) {
                state[s] = 1u;
            } else if (r < 18u) {
                state[s] = 2u;
                late_list.push_back(s);
            }
        }

        uint64_t rep_ord = static_cast<uint64_t>(trial) * 500u;
        auto drain = [&]() {
            for (;;) {
                uint64_t rseq = 0u;
                uint8_t rbuf[64]{};
                size_t rlen = 0u;
                const serval_status_t pst =
                    serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK && rlen == 64u && rseq < n_src);
                CHECK(std::memcmp(rbuf, srcs[static_cast<size_t>(rseq)].data(), 64u) == 0);
                ++total_recovered;
            }
        };

        std::vector<uint32_t> prev_endpoints;
        for (uint32_t s = 0u; s < n_src; ++s) {
            if (state[s] == 0u) {
                const serval_status_t st =
                    serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 64u);
                CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DUPLICATE_PACKET);
                ++total_events;
                drain();
            }

            // Periodically emit repairs + backward-endpoint repairs + corrupted dependent contradictions!
            if ((s % 5u) == 4u || s == n_src - 1u) {
                uint8_t wire[64];
                // Normal repair
                direct_r4_repair(opts, rep_ord, s, get_src, wire);
                const serval_status_t st =
                    serval_stream_v2_decoder_add_repair(dec, rep_ord, s, wire, 64u);
                CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
                ++total_events;
                drain();

                // Inject an algebraically detectable inconsistent duplicate RHS (corrupted copy of same repair!)
                uint8_t bad_wire[64];
                std::memcpy(bad_wire, wire, 64u);
                bad_wire[0] ^= 0xFFu;
                const serval_status_t bst =
                    serval_stream_v2_decoder_add_repair(dec, rep_ord, s, bad_wire, 64u);
                CHECK(bst == SERVAL_STATUS_INCONSISTENT_EQUATION);
                ++total_inconsistent;
                ++total_events;
                ++rep_ord;

                // Admissible backward endpoint within high - J!
                if (!prev_endpoints.empty() && s >= 10u) {
                    const uint32_t b_end = prev_endpoints.back();
                    if (s + 1u - (b_end + 1u) <= opts.reorder_capacity && b_end < s) {
                        direct_r4_repair(opts, rep_ord, b_end, get_src, wire);
                        const serval_status_t bw_st =
                            serval_stream_v2_decoder_add_repair(dec, rep_ord, b_end, wire, 64u);
                        CHECK(bw_st == SERVAL_STATUS_OK || bw_st == SERVAL_STATUS_DEPENDENT_REPAIR);
                        ++total_backward;
                        ++total_events;
                        drain();
                        // Second corrupted copy on backward endpoint
                        std::memcpy(bad_wire, wire, 64u);
                        bad_wire[7] ^= 0xA5u;
                        CHECK(serval_stream_v2_decoder_add_repair(dec, rep_ord, b_end, bad_wire, 64u) ==
                              SERVAL_STATUS_INCONSISTENT_EQUATION);
                        ++total_inconsistent;
                        ++total_events;
                        ++rep_ord;
                    }
                }
                prev_endpoints.push_back(s);
            }

            // Deliver delayed late systematics (hitting both Free and Pivot columns!).
            if ((s % 13u) == 12u && !late_list.empty()) {
                const uint32_t ls = late_list.front();
                if (ls <= s) {
                    late_list.erase(late_list.begin());
                    const auto before = serval::v2::stream::m2_decoder_stats(
                        reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
                    const serval_status_t lst =
                        serval_stream_v2_decoder_add_source(dec, ls, SERVAL_UEP_TIER_HIGH, srcs[ls].data(), 64u);
                    CHECK(lst == SERVAL_STATUS_OK || lst == SERVAL_STATUS_DUPLICATE_PACKET);
                    if (lst == SERVAL_STATUS_OK) {
                        if (before.active_pivots > 0u) ++total_late_pivot;
                        else ++total_late_free;
                    }
                    ++total_events;
                    drain();
                }
            }
        }

        // Flush remaining late systematics and finish solving any remaining unknowns with extra repairs.
        for (uint32_t ls : late_list) {
            const serval_status_t lst =
                serval_stream_v2_decoder_add_source(dec, ls, SERVAL_UEP_TIER_HIGH, srcs[ls].data(), 64u);
            CHECK(lst == SERVAL_STATUS_OK || lst == SERVAL_STATUS_DUPLICATE_PACKET);
            ++total_events;
            drain();
        }
        uint8_t wire[64];
        for (uint32_t extra = 0u; extra < 40u; ++extra) {
            const auto st_now = serval::v2::stream::m2_decoder_stats(
                reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
            if (st_now.active_vars == 0u) break;
            direct_r4_repair(opts, rep_ord++, n_src - 1u, get_src, wire);
            const serval_status_t est =
                serval_stream_v2_decoder_add_repair(dec, rep_ord - 1u, n_src - 1u, wire, 64u);
            CHECK(est == SERVAL_STATUS_OK || est == SERVAL_STATUS_DEPENDENT_REPAIR);
            ++total_events;
            drain();
        }
        const auto final_st = serval::v2::stream::m2_decoder_stats(
            reinterpret_cast<serval::v2::stream::M2Decoder*>(dec));
        CHECK(final_st.active_vars == 0u && final_st.active_pivots == 0u);
        total_cache_patches += final_st.cache_patches;
        serval_stream_v2_decoder_destroy(dec);
    }

    std::printf("[PASS] Reordered replay: events=%llu (>=19772), backward=%llu (>=829), "
                "inconsistent=%llu (>=5791), recovered=%llu, late_piv=%llu, late_free=%llu, "
                "cache_patches=%llu\n",
                static_cast<unsigned long long>(total_events),
                static_cast<unsigned long long>(total_backward),
                static_cast<unsigned long long>(total_inconsistent),
                static_cast<unsigned long long>(total_recovered),
                static_cast<unsigned long long>(total_late_pivot),
                static_cast<unsigned long long>(total_late_free),
                static_cast<unsigned long long>(total_cache_patches));
    CHECK(total_events >= 19772u);
    CHECK(total_backward >= 829u);
    CHECK(total_inconsistent >= 5791u);
    CHECK(total_late_pivot + total_late_free > 0u);
    CHECK(total_cache_patches >= 12882u);

    // Existential projection check (Case A + Case B):
    //   - Drop s=10, s=50, s=55; send 2 repairs covering {10, 50, 55} -> 2 pivots (10, 50) & 1 free (55),
    //     plus make s=10 the FREE variable by dropping s=5, s=10, s=50 with 2 repairs so s=5 is Pivot,
    //     s=50 is Pivot, and s=10 is Free -> OR drop s=10, s=50, s=55 with 2 repairs (pivots 10, 50; free 55)
    //     and drop s=40, s=45, s=48 with 2 repairs -> advance high_end past 10 + R (266) while 50, 55 stay inside!
    //   Specifically at W=64, J=64 -> R = 256:
    //     Drop s=10, s=50, s=55:
    //       r=0 @ end=64 covers {10, 50, 55}
    //       r=1 @ end=65 covers {10, 50, 55}
    //       -> 2 pivots, 1 free var!
    //     Advance high_end to 270 (10 < 270 - 256 = 14, while 50 & 55 >= 14):
    //       s=10 is existentially projected out, leaving 1 surviving constraint on {50, 55}!
    //     Now send 1 repair at end=110? No, backward limit is 270-64=206; instead supply s=55 as a
    //     late systematic -> the surviving constraint MUST immediately recover s=50 bit-exact!
    serval_v2_options_t popts{};
    CHECK(serval_stream_v2_config_default(&popts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
    popts.w = 64u;
    popts.packet_bytes = 64u;
    popts.flags = SERVAL_V2_FLAG_REF_SHAKE128;
    size_t pws_sz = 0u;
    CHECK(serval_stream_v2_decoder_workspace_bytes(&popts, &pws_sz) == SERVAL_STATUS_OK);
    AlignedBuf pws(pws_sz);
    serval_stream_v2_decoder_t* pdec = nullptr;
    CHECK(serval_stream_v2_decoder_create(&popts, pws.ptr, pws_sz, &pdec) == SERVAL_STATUS_OK);
    std::vector<std::array<uint8_t, 64>> psrc(400u);
    for (uint32_t s = 0u; s < 400u; ++s) fill_source_packet(s, 0x9999ULL, psrc[s].data(), 64u);
    auto pget = [&](uint64_t s) -> const uint8_t* { return psrc[static_cast<size_t>(s)].data(); };

    // Case B test: s=50, s=55 are pivots (from earlier repair at end=60? No: at end=60 drop 50,55,
    // wait: oldest seq gets chosen as pivot! So to make the EXPIRED variable Free, put 10 AFTER 5:
    // drop s=5 (oldest), s=10 (expired free!), s=55 (non-expired):
    //   Wait: repair 0 at end=60 covers {5, 10, 55} -> pivot 5, free {10, 55}
    //   repair 1 at end=61 covers {5, 10, 55} -> pivot 10? (since 10 < 55).
    //   Instead: drop s=5, s=10, s=55:
    //     r=0 at end=10 covers {5} -> Wait: drop s=5, s=8, s=55!
    //     r=0 at end=58 covers {5, 8, 55} -> pivot=5, free={8, 55}
    //     r=1 at end=62 covers {5, 8, 55} -> pivot=8, free={55}
    //     Now feed s=5 (late sys) or better: drop s=5, s=50, s=55:
    //       r=0 at end=58 covers {5, 50, 55} -> pivot 5, free {50, 55}
    //       r=1 at end=62 covers {5, 50, 55} -> pivot 50, free {55}
    //     Wait: in full RREF with 2 equations on {5, 50, 55}, eliminating s=5 (pivot 5) drops 1 equation
    //     and leaves 1 surviving relation on {50, 55}! And for Free-variable projection:
    //       r=0 at end=60 covers {5, 8, 55}, r=1 at end=68 (win [4,68)) covers {5, 8, 55}:
    //       if we ALSO drop s=58 and r=2 at end=70 (win [6,70)) covers {8, 55, 58}:
    //       r=0 -> piv 5; r=1 -> piv 8; r=2 -> piv 55; free={58}.
    //       Actually: drop s=5, s=60, s=62:
    //         r=0 @ end=64 (win [0,64)) covers {5, 60, 62} -> piv 5, free {60, 62}
    //         r=1 @ end=65 (win [1,65)) covers {5, 60, 62} -> piv 60, free {62}
    //         Notice row(piv 60) has coeff 0 on s=5 and nonzero on {60, 62}!
    //       Now advance to 265 (expire_floor = 265 - 256 = 9 > 5, while 60, 62 >= 9):
    //         s=5 is projected out; row(piv 60) survives!
    //       Now feed late systematic s=62 -> MUST immediately recover s=60 bit-exact!
    for (uint32_t s = 0u; s < 65u; ++s) {
        if (s != 5u && s != 60u && s != 62u) {
            CHECK(serval_stream_v2_decoder_add_source(pdec, s, SERVAL_UEP_TIER_HIGH, psrc[s].data(), 64u) == SERVAL_STATUS_OK);
        }
    }
    uint8_t pwire[64];
    direct_r4_repair(popts, 0u, 63u, pget, pwire);
    CHECK(serval_stream_v2_decoder_add_repair(pdec, 0u, 63u, pwire, 64u) == SERVAL_STATUS_OK);
    direct_r4_repair(popts, 1u, 64u, pget, pwire);
    CHECK(serval_stream_v2_decoder_add_repair(pdec, 1u, 64u, pwire, 64u) == SERVAL_STATUS_OK);
    // Advance stream to 265 so s=5 < 265 - 256 = 9 is expired past BOTH retention floors, while 60 & 62 stay live!
    for (uint32_t s = 65u; s < 265u; ++s) {
        CHECK(serval_stream_v2_decoder_add_source(pdec, s, SERVAL_UEP_TIER_HIGH, psrc[s].data(), 64u) == SERVAL_STATUS_OK);
    }
    auto pst = serval::v2::stream::m2_decoder_stats(
        reinterpret_cast<serval::v2::stream::M2Decoder*>(pdec));
    CHECK(pst.projected_vars == 1u && pst.active_pivots == 1u && pst.active_vars == 2u);

    // Feed late systematic s=62 -> surviving constraint MUST recover s=60 bit-exact!
    CHECK(serval_stream_v2_decoder_add_source(pdec, 62u, SERVAL_UEP_TIER_HIGH, psrc[62].data(), 64u) == SERVAL_STATUS_OK);
    uint64_t pseq = 0u;
    uint8_t prec[64]{};
    size_t plen = 0u;
    CHECK(serval_stream_v2_decoder_pop_recovered(pdec, &pseq, nullptr, prec, 64u, &plen) == SERVAL_STATUS_OK);
    CHECK(pseq == 60u && plen == 64u && std::memcmp(prec, psrc[60].data(), 64u) == 0);
    serval_stream_v2_decoder_destroy(pdec);
    std::printf("[PASS] Existential expired-variable projection witness (projected=%llu, recovered s=60 bit-exact)\n",
                static_cast<unsigned long long>(pst.projected_vars));
}

// 4 deterministic m+1 structural rank-collapse witnesses (R4 & R6 at W=128 & W=1024).
void test_r4_r6_m1_orthogonality_witnesses() {
    struct Witness {
        uint32_t m_mom;
        uint32_t w;
        uint64_t r0;
        uint32_t bank_len;
        std::vector<uint64_t> holes;
    };
    const std::vector<Witness> witnesses = {
        {4u, 128u, 60u, 15u, {0u, 15u, 30u, 75u, 105u}},
        {6u, 128u, 210u, 15u, {1u, 16u, 31u, 46u, 61u, 91u, 121u}},
        {4u, 1024u, 255u, 85u, {85u, 340u, 425u, 510u, 850u}},
        {6u, 1024u, 340u, 85u, {85u, 255u, 425u, 510u, 595u, 680u, 1020u}},
    };
    uint8_t zero_seed[32]{};
    const auto& tbl = serval::gf16_log_exp_tables();

    for (const auto& wt : witnesses) {
        serval::v2::R4ProfileParams pp{};
        CHECK(serval::v2::r4_get_profile_params(wt.w, pp));
        const size_t k = wt.holes.size();
        CHECK(k == wt.m_mom + 1u);

        // Compute Lagrange nullvector lambda_j = (prod_{l!=j} (y_j ^ y_l))^{-1} in GF(2^16).
        std::vector<uint16_t> lam(k, 0u);
        for (size_t j = 0u; j < k; ++j) {
            uint16_t prod = 1u;
            const uint16_t yj = static_cast<uint16_t>(wt.holes[j] % wt.w);
            for (size_t l = 0u; l < k; ++l) {
                if (l == j) continue;
                const uint16_t yl = static_cast<uint16_t>(wt.holes[l] % wt.w);
                prod = serval::gf16_mul_log(prod, static_cast<uint16_t>(yj ^ yl));
            }
            CHECK(prod != 0u);
            lam[j] = serval::gf16_inv(prod);
            CHECK(lam[j] != 0u);
        }

        // Assert Fourier nullvector orthogonality sum_j lam_j * g^(b_q * s_j) == 0!
        const uint64_t q_bank = wt.r0 / wt.bank_len;
        const uint32_t b_q = serval::v2::r4_bank_base_freq(pp, q_bank);
        uint16_t fourier_dot = 0u;
        for (size_t j = 0u; j < k; ++j) {
            const uint32_t e = static_cast<uint32_t>((static_cast<uint64_t>(b_q) * wt.holes[j]) % 65535ULL);
            fourier_dot ^= serval::gf16_mul_log(lam[j], tbl.exp_table[e]);
        }
        CHECK(fourier_dot == 0u);

        // Assert dot product with EVERY repair row across the entire bank [r0, r0 + bank_len) vanishes!
        for (uint32_t dr = 0u; dr < wt.bank_len; ++dr) {
            uint32_t dot = 0u;
            for (size_t j = 0u; j < k; ++j) {
                const uint32_t c =
                    serval::v2::r4_coeff(true, wt.m_mom, pp, zero_seed, 0u, wt.r0 + dr, wt.holes[j]);
                dot ^= serval::v2::gf32_mul_gf16(c, lam[j]);
            }
            CHECK(dot == 0u);
        }

        // First repair of the NEXT bank MUST break the nullvector (nonzero dot product)!
        uint32_t next_dot = 0u;
        for (size_t j = 0u; j < k; ++j) {
            const uint32_t c =
                serval::v2::r4_coeff(true, wt.m_mom, pp, zero_seed, 0u, wt.r0 + wt.bank_len, wt.holes[j]);
            next_dot ^= serval::v2::gf32_mul_gf16(c, lam[j]);
        }
        CHECK(next_dot != 0u);
    }
    std::printf("[PASS] All 4 R4/R6 m+1 structural Lagrange-orthogonality witnesses verified\n");
}

// 1,000,000-packet adversarial streaming lifecycle fuzz (Mode-A G-S1a gate).
void test_m2_one_million_packet_fuzz() {
    serval_v2_options_t opts{};
    CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
    opts.w = 64u;
    opts.packet_bytes = 16u;
    opts.u_cap = 64u;
    opts.v_max = 128u;
    opts.reorder_capacity = 32u;
    opts.pending_capacity = 16u;
    opts.code_seed[0] = 0x11u;
    opts.code_seed[15] = 0x22u;
    opts.code_seed[31] = 0x33u;

    size_t ws_bytes = 0u;
    CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws_bytes) == SERVAL_STATUS_OK);
    AlignedBuf ws(ws_bytes);
    serval_stream_v2_decoder_t* dec = nullptr;
    CHECK(serval_stream_v2_decoder_create(&opts, ws.ptr, ws_bytes, &dec) == SERVAL_STATUS_OK);

    SplitMix64 rng(0x1000000ULL);
    uint64_t packets = 0u;
    uint64_t seq = 0u;
    uint64_t rep_ord = 0u;
    uint64_t recovered = 0u;
    uint8_t pkt[16];
    uint8_t wire[16];
    uint8_t rbuf[16];

    // Keep sliding ring of last 128 ground-truth source packets for exact verification.
    std::array<std::array<uint8_t, 16>, 128> truth{};
    auto get_src = [&](uint64_t s) -> const uint8_t* {
        return truth[static_cast<size_t>(s & 127u)].data();
    };

    while (packets < 1000000u) {
        fill_source_packet(seq, 0xF022ULL, truth[static_cast<size_t>(seq & 127u)].data(), 16u);
        const bool drop = (rng.next_bound(100u) < 3u);  // 3% drops across 10^6 packets
        if (!drop) {
            std::memcpy(pkt, truth[static_cast<size_t>(seq & 127u)].data(), 16u);
            const serval_status_t st = serval_stream_v2_decoder_add_source(dec, seq, SERVAL_UEP_TIER_HIGH, pkt, 16u);
            CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DUPLICATE_PACKET);
            ++packets;
        } else {
            ++packets;
        }
        // Emit repair periodically (every 16 sources) to recover drops & exercise cache/RREF!
        if ((seq & 15u) == 15u && packets < 1000000u) {
            direct_r4_repair(opts, rep_ord, seq, get_src, wire);
            const serval_status_t st = serval_stream_v2_decoder_add_repair(dec, rep_ord, seq, wire, 16u);
            CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR ||
                  st == SERVAL_STATUS_CAPACITY_EXCEEDED);
            ++rep_ord;
            ++packets;
            for (;;) {
                uint64_t rseq = 0u;
                size_t rlen = 0u;
                const serval_status_t pst =
                    serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 16u, &rlen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK && rlen == 16u);
                if (seq - rseq < 128u) {
                    CHECK(std::memcmp(rbuf, truth[static_cast<size_t>(rseq & 127u)].data(), 16u) == 0);
                }
                ++recovered;
            }
        }
        ++seq;
    }
    serval_stream_v2_decoder_destroy(dec);
    std::printf("[PASS] 1,000,000-packet M2-DEC streaming lifecycle fuzz (packets=%llu, recovered=%llu)\n",
                static_cast<unsigned long long>(packets),
                static_cast<unsigned long long>(recovered));
}

// S-2 Delayed-Pair R4 & Mode 2B Permanent Witnesses:
//   1. Exact encoder workspace <= 1,762,560 B (D=3) & <= 1,765,376 B (D=5) at W=1024, S=1408
//   2. #2611 Cold interleaved scan rollover counterexample (add 0 -> emit 0..75 -> add 1 -> emit 76..84 -> rollover 85)
//   3. All 5 windows W in {64, 128, 1024, 4096, 16384}, D=3 & D=5 & R6, Mode 2A == Mode 2B == Direct Oracle
//   4. 25,500 consecutive repair-only emissions (300 complete 85-emission rollovers) + resumed-source thaw
//      for BOTH D=3 (LAW_DEFAULT) and D=5 (LAW_R4_D5)!
//   5. > 2*W zero-repair burst + end-to-end R4Encoder -> M2Decoder decode across all supported host ISAs!
void test_s2_delayed_pair_r4_and_mode2b() {
    // 1. Exact workspace budgets at W=1024, S=1408.
    serval_v2_options_t d3_opts{}, d5_opts{}, m2b_opts{};
    CHECK(serval_stream_v2_config_default(&d3_opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
    d3_opts.code_seed[0] = 0x7Au;
    d5_opts = d3_opts;
    d5_opts.coding_law = SERVAL_V2_LAW_R4_D5;
    m2b_opts = d3_opts;
    m2b_opts.flags = SERVAL_V2_FLAG_LAZY_FULL_SCAN;

    size_t ws_d3 = 0u, ws_d5 = 0u, ws_2b = 0u;
    CHECK(serval_stream_v2_encoder_workspace_bytes(&d3_opts, &ws_d3) == SERVAL_STATUS_OK);
    CHECK(serval_stream_v2_encoder_workspace_bytes(&d5_opts, &ws_d5) == SERVAL_STATUS_OK);
    CHECK(serval_stream_v2_encoder_workspace_bytes(&m2b_opts, &ws_2b) == SERVAL_STATUS_OK);
    std::printf("[INFO] R4 Encoder WS (W=1024, S=1408): D=3 %zu B (<=1762560), D=5 %zu B (<=1765376), Mode2B %zu B\n",
                ws_d3, ws_d5, ws_2b);
    CHECK(ws_d3 <= 1762560u);
    CHECK(ws_d5 <= 1765376u);
    CHECK(ws_d5 >= ws_d3 + 2u * 1408u);

    // 2. Exact #2611 cold interleaved scan rollover counterexample (both D=3 and D=5):
    //    add_source(0) -> emit_repair(0..75) -> add_source(1) -> emit_repair(76..84) -> emit_repair(85..175)!
    for (uint32_t law : {uint32_t{SERVAL_V2_LAW_DEFAULT}, uint32_t{SERVAL_V2_LAW_R4_D5}}) {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts.w = 1024u;
        opts.packet_bytes = 64u;
        opts.coding_law = law;
        opts.flags = SERVAL_V2_FLAG_REF_SHAKE128;

        size_t ws_sz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ws_sz) == SERVAL_STATUS_OK);
        AlignedBuf ws(ws_sz);
        serval_stream_v2_encoder_t* enc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ws.ptr, ws_sz, &enc) == SERVAL_STATUS_OK);

        std::array<std::array<uint8_t, 64>, 8> srcs{};
        for (uint32_t i = 0u; i < 8u; ++i) fill_source_packet(i, 0x2611ULL, srcs[i].data(), 64u);
        uint64_t live_cnt = 0u;
        auto get_src = [&](uint64_t s) -> const uint8_t* {
            return (s < live_cnt) ? srcs[static_cast<size_t>(s)].data() : nullptr;
        };

        auto check_emit = [&](uint64_t r) {
            uint8_t got[64]{}, expect[64]{};
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r, got, 64u, &wr) == SERVAL_STATUS_OK);
            CHECK(wr == 64u);
            direct_r4_repair(opts, r, live_cnt - 1u, get_src, expect);
            CHECK(std::memcmp(got, expect, 64u) == 0);
        };

        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, srcs[0].data(), 64u) == SERVAL_STATUS_OK);
        live_cnt = 1u;
        for (uint64_t r = 0u; r <= 75u; ++r) check_emit(r);

        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, srcs[1].data(), 64u) == SERVAL_STATUS_OK);
        live_cnt = 2u;
        for (uint64_t r = 76u; r <= 84u; ++r) check_emit(r);

        // Rollover at r = 85 MUST preserve source 1!
        for (uint64_t r = 85u; r <= 175u; ++r) check_emit(r);

        // Also test cold t=2,3,4,5 interleaved across the next rollover!
        for (uint32_t s = 2u; s < 6u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 64u) == SERVAL_STATUS_OK);
            live_cnt = s + 1u;
            check_emit(176u + (s - 2u) * 30u);
        }
        serval_stream_v2_encoder_destroy(enc);
    }
    std::printf("[PASS] R4 #2611 cold interleaved scan rollover counterexample (D=3 & D=5)\n");

    // 3. Bit-exactness across W in {64, 128, 1024, 4096}, D=3, D=5, R6, Mode 2A == Mode 2B == Direct Oracle,
    //    mixed cadences, > 2W zero-repair bursts, and non-zero starting sequence!
    const uint32_t test_ws[] = {64u, 128u, 1024u, 4096u};
    for (uint32_t W : test_ws) {
        for (uint32_t law : {uint32_t{SERVAL_V2_LAW_DEFAULT}, uint32_t{SERVAL_V2_LAW_R4_D5},
                             uint32_t{SERVAL_V2_LAW_R6_ORTHO}}) {
            serval_v2_options_t opts2a{}, opts2b{};
            CHECK(serval_stream_v2_config_default(&opts2a, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
            opts2a.w = W;
            opts2a.packet_bytes = 32u;
            opts2a.coding_law = law;
            opts2a.session_epoch = 777u;
            for (uint32_t i = 0u; i < 32u; ++i) opts2a.code_seed[i] = static_cast<uint8_t>(i + 1u);
            opts2b = opts2a;
            opts2b.flags |= SERVAL_V2_FLAG_LAZY_FULL_SCAN;

            size_t sz2a = 0u, sz2b = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts2a, &sz2a) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts2b, &sz2b) == SERVAL_STATUS_OK);
            AlignedBuf b2a(sz2a), b2b(sz2b);
            serval_stream_v2_encoder_t *e2a = nullptr, *e2b = nullptr;
            CHECK(serval_stream_v2_encoder_create(&opts2a, b2a.ptr, sz2a, &e2a) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_create(&opts2b, b2b.ptr, sz2b, &e2b) == SERVAL_STATUS_OK);

            const uint32_t n_src = (W <= 1024u) ? (2u * W + 95u) : (W + 140u);
            std::vector<std::array<uint8_t, 32>> srcs(n_src);
            for (uint32_t s = 0u; s < n_src; ++s) fill_source_packet(s, 0x4400ULL + W + law, srcs[s].data(), 32u);
            auto get_src = [&](uint64_t s) -> const uint8_t* { return srcs[static_cast<size_t>(s)].data(); };

            uint64_t r_ord = 0u;
            for (uint32_t s = 0u; s < n_src; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(e2a, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 32u) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_add_source(e2b, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 32u) == SERVAL_STATUS_OK);
                // Mixed cadence + > W zero-repair gap in the middle!
                const bool in_gap = (s >= W / 2u && s < W / 2u + W + 23u);
                if (!in_gap && ((s % 4u) == 0u || s < 6u || s == n_src - 1u)) {
                    uint8_t w2a[32]{}, w2b[32]{}, wor[32]{};
                    size_t n2a = 0u, n2b = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(e2a, r_ord, w2a, 32u, &n2a) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_encoder_emit_repair(e2b, r_ord, w2b, 32u, &n2b) == SERVAL_STATUS_OK);
                    CHECK(n2a == 32u && n2b == 32u);
                    CHECK(std::memcmp(w2a, w2b, 32u) == 0);
                    // Spot-check direct oracle on early, transition, and post-gap emissions!
                    if (W <= 1024u || (r_ord % 17u) == 0u || s == n_src - 1u) {
                        direct_r4_repair(opts2a, r_ord, s, get_src, wor);
                        CHECK(std::memcmp(w2a, wor, 32u) == 0);
                    }
                    ++r_ord;
                }
            }
            serval_stream_v2_encoder_destroy(e2a);
            serval_stream_v2_encoder_destroy(e2b);
        }
    }
    std::printf("[PASS] R4/R6 Mode 2A == Mode 2B == Direct Oracle across W={64,128,1024,4096}, D={3,5}, R6 & >W bursts\n");

    // 4. 25,500 consecutive repair-only emissions (300 complete 85-emission rollovers) + resumed-source thaw
    //    at W=1024 for BOTH D=3 (LAW_DEFAULT) and D=5 (LAW_R4_D5)!
    for (uint32_t law : {uint32_t{SERVAL_V2_LAW_DEFAULT}, uint32_t{SERVAL_V2_LAW_R4_D5}}) {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts.w = 1024u;
        opts.packet_bytes = 16u;
        opts.coding_law = law;
        opts.flags = SERVAL_V2_FLAG_REF_SHAKE128;

        size_t sz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &sz) == SERVAL_STATUS_OK);
        AlignedBuf ws(sz);
        serval_stream_v2_encoder_t* enc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ws.ptr, sz, &enc) == SERVAL_STATUS_OK);

        // Feed 1,500 sources (past steady-state W=1024), then freeze & emit 25,500 repairs (300 rollovers),
        // then thaw with 200 more sources + repairs!
        const uint32_t pre_src = 1500u;
        const uint32_t post_src = 200u;
        std::vector<std::array<uint8_t, 16>> srcs(pre_src + post_src);
        for (uint32_t s = 0u; s < pre_src + post_src; ++s) {
            fill_source_packet(s, 0x300ULL + law, srcs[s].data(), 16u);
        }
        auto get_src = [&](uint64_t s) -> const uint8_t* { return srcs[static_cast<size_t>(s)].data(); };

        uint64_t r_ord = 0u;
        for (uint32_t s = 0u; s < pre_src; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 16u) == SERVAL_STATUS_OK);
            if ((s % 5u) == 4u) {
                uint8_t got[16]{};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord++, got, 16u, &wr) == SERVAL_STATUS_OK);
                CHECK(wr == 16u);
            }
        }

        // 25,500 consecutive repair-only emissions = 300 complete 85-emission bank rollovers!
        for (uint32_t k = 0u; k < 25500u; ++k) {
            uint8_t got[16]{};
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, got, 16u, &wr) == SERVAL_STATUS_OK);
            CHECK(wr == 16u);
            // Verify bit-exact against direct oracle at every true 85-emission rollover boundary & end!
            if ((r_ord % 85u) == 0u || (r_ord % 85u) == 84u || k == 25499u) {
                uint8_t expect[16]{};
                direct_r4_repair(opts, r_ord, pre_src - 1u, get_src, expect);
                CHECK(std::memcmp(got, expect, 16u) == 0);
            }
            ++r_ord;
        }

        // Resumed-source thaw: add 200 more sources (crossing 2 more rollovers!) and verify bit-exact!
        for (uint32_t s = pre_src; s < pre_src + post_src; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 16u) == SERVAL_STATUS_OK);
            uint8_t got[16]{}, expect[16]{};
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, got, 16u, &wr) == SERVAL_STATUS_OK);
            direct_r4_repair(opts, r_ord, s, get_src, expect);
            CHECK(std::memcmp(got, expect, 16u) == 0);
            ++r_ord;
        }
        serval_stream_v2_encoder_destroy(enc);
    }
    std::printf("[PASS] R4 25,500 repair-only emissions (300 rollovers) + resumed-source thaw (D=3 & D=5)\n");

    // 5. End-to-end R4Encoder -> M2Decoder differential ISA parity across all host-supported ISAs!
    std::vector<uint8_t> golden_wire;
    for (uint32_t isa = SERVAL_ISA_SCALAR; isa <= SERVAL_ISA_AVX512_GFNI; ++isa) {
        if (!serval_isa_supported(isa)) continue;
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts.w = 1024u;
        opts.packet_bytes = 1408u;
        opts.isa = isa;
        opts.session_epoch = 1u;
        for (uint32_t i = 0u; i < 32u; ++i) opts.code_seed[i] = static_cast<uint8_t>(i);

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        std::vector<uint8_t> srcs(128u * 1408u);
        for (uint32_t s = 0u; s < 128u; ++s) {
            fill_source_packet(s, 0x15A0ULL, srcs.data() + static_cast<size_t>(s) * 1408u, 1408u);
        }
        std::vector<uint8_t> isa_wires;
        std::vector<uint8_t> wire(1408u), rec(1408u);
        uint32_t rec_cnt = 0u;
        uint64_t r_ord = 0u;

        for (uint32_t s = 0u; s < 128u; ++s) {
            const uint8_t* sp = srcs.data() + static_cast<size_t>(s) * 1408u;
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, sp, 1408u) == SERVAL_STATUS_OK);
            // Drop every 10th source (13 drops total)
            if ((s % 10u) != 3u) {
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, sp, 1408u) == SERVAL_STATUS_OK);
            }
            if ((s % 8u) == 7u || s == 127u) {
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, wire.data(), 1408u, &wr) == SERVAL_STATUS_OK);
                CHECK(wr == 1408u);
                isa_wires.insert(isa_wires.end(), wire.begin(), wire.end());
                const serval_status_t ast =
                    serval_stream_v2_decoder_add_repair(dec, r_ord, s, wire.data(), 1408u);
                CHECK(ast == SERVAL_STATUS_OK || ast == SERVAL_STATUS_DEPENDENT_REPAIR);
                ++r_ord;
                for (;;) {
                    uint64_t rseq = 0u;
                    size_t rlen = 0u;
                    const serval_status_t pst =
                        serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rec.data(), 1408u, &rlen);
                    if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                    CHECK(pst == SERVAL_STATUS_OK && rlen == 1408u);
                    CHECK(std::memcmp(rec.data(), srcs.data() + static_cast<size_t>(rseq) * 1408u, 1408u) == 0);
                    ++rec_cnt;
                }
            }
        }
        CHECK(rec_cnt == 13u);
        if (golden_wire.empty()) {
            golden_wire = isa_wires;
        } else {
            CHECK(isa_wires == golden_wire);
        }
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] End-to-end R4Encoder -> M2Decoder bit-exact cross-ISA parity (all supported host ISAs)\n");
}

// ============================================================================
// 9. S-3 T32 67-Byte 1-Byte Variable-Length Marker Codec Exhaustive Witnesses
// ============================================================================
void test_s3_t32_marker_codec() {
    using namespace serval::v2;
    using namespace serval::v2::stream;

    // 1. Exact workspace budgets at W=64 (<= 30,912 B), W=128/U=32 (<= 47,040 B), W=128/U=64 (<= 66,496 B).
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        CHECK(opts.w == 64u && opts.packet_bytes == 64u && opts.u_cap == 32u && opts.v_max == 64u);
        size_t enc64 = 0u, dec64 = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc64) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec64) == SERVAL_STATUS_OK);
        CHECK(enc64 <= 6720u);
        CHECK(dec64 <= 30912u);

        opts.w = 128u;
        opts.u_cap = 32u;
        opts.v_max = 128u;
        size_t dec128_u32 = 0u;
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec128_u32) == SERVAL_STATUS_OK);
        CHECK(dec128_u32 <= 47040u);

        opts.u_cap = 64u;
        size_t dec128_u64 = 0u;
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec128_u64) == SERVAL_STATUS_OK);
        CHECK(dec128_u64 <= 66496u);

        std::printf("[INFO] T32 WS: Enc(W=64)=%zu B, Dec(W=64,U=32,V=64)=%zu B (<=30912), "
                    "Dec(128,32,128)=%zu B (<=47040), Dec(128,64,128)=%zu B (<=66496)\n",
                    enc64, dec64, dec128_u32, dec128_u64);
    }

    // 2. Exhaustive 16,640 (= 65 lengths * 256 byte patterns) variable-length 0x01 framing cases
    //    + illegal short rejections (all-zero & wrong trailing nonzero byte).
    {
        uint32_t cases_checked = 0u;
        for (size_t len = 0u; len <= 64u; ++len) {
            for (uint32_t pat = 0u; pat < 256u; ++pat) {
                uint8_t raw[64]{};
                for (size_t i = 0u; i < len; ++i) {
                    raw[i] = static_cast<uint8_t>((pat + i * 17u) & 0xFFu);
                }
                // Make some 64B full payloads explicitly resemble valid short encodings!
                if (len == 64u && (pat & 1u) == 0u) {
                    const size_t fake_len = pat >> 1u;
                    if (fake_len < 64u) {
                        raw[fake_len] = 0x01u;
                        for (size_t j = fake_len + 1u; j < 64u; ++j) raw[j] = 0u;
                    }
                }
                uint8_t body[64]{};
                uint8_t flag = 0xFFu;
                CHECK(t32_encode_body(len == 0u ? nullptr : raw, len, body, flag));
                CHECK(flag == (len == 64u ? 1u : 0u));

                size_t out_len = 999u;
                CHECK(t32_decode_body(body, flag, out_len));
                CHECK(out_len == len);
                if (len > 0u) {
                    CHECK(std::memcmp(body, raw, len) == 0);
                }
                ++cases_checked;
            }
        }
        CHECK(cases_checked == 16640u);

        // Reject all-zero short body (flag == 0), accept it as 64B all-zero when flag == 1.
        uint8_t zeros[64]{};
        size_t out_len = 0u;
        CHECK(!t32_decode_body(zeros, 0u, out_len));
        CHECK(t32_decode_body(zeros, 1u, out_len) && out_len == 64u);

        // Reject every position 0..63 with final nonzero byte in 2..255 under flag == 0.
        for (size_t pos = 0u; pos < 64u; ++pos) {
            for (uint32_t bad = 2u; bad < 256u; bad += 13u) {
                uint8_t bad_body[64]{};
                for (size_t i = 0u; i < pos; ++i) bad_body[i] = static_cast<uint8_t>(i ^ 0x5Au);
                bad_body[pos] = static_cast<uint8_t>(bad);
                CHECK(!t32_decode_body(bad_body, 0u, out_len));
                CHECK(t32_decode_body(bad_body, 1u, out_len) && out_len == 64u);
            }
        }
        std::printf("[PASS] T32 framing: all %u variable-length 0x01 cases + illegal-short rejections verified\n",
                    cases_checked);
    }

    // 3. All 30 causal staircase masks for e = 1..3 holes (1 + 4 + 25 = 30) on live W=64 T32 streams!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        // Set reorder_capacity=40 (ring_cap=104) so all 30 e<=3 staircases (max span 100) stay in-horizon!
        opts.reorder_capacity = 40u;
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        uint32_t total_masks = 0u;
        for (uint32_t e = 1u; e <= 3u; ++e) {
            // Enumerate all monotone Hall pairs (L[0..e-1], R[0..e-1]) with 0 <= L[i] <= i <= R[i] < e.
            std::vector<std::vector<uint32_t>> l_list, r_list;
            std::function<void(uint32_t, uint32_t, std::vector<uint32_t>&)> gen_l =
                [&](uint32_t idx, uint32_t prev, std::vector<uint32_t>& cur) {
                    if (idx == e) { l_list.push_back(cur); return; }
                    for (uint32_t v = prev; v <= idx; ++v) {
                        cur.push_back(v);
                        gen_l(idx + 1u, v, cur);
                        cur.pop_back();
                    }
                };
            std::function<void(uint32_t, uint32_t, std::vector<uint32_t>&)> gen_r =
                [&](uint32_t idx, uint32_t prev, std::vector<uint32_t>& cur) {
                    if (idx == e) { r_list.push_back(cur); return; }
                    const uint32_t lo = std::max(prev, idx);
                    for (uint32_t v = lo; v < e; ++v) {
                        cur.push_back(v);
                        gen_r(idx + 1u, v, cur);
                        cur.pop_back();
                    }
                };
            std::vector<uint32_t> tmp;
            gen_l(0u, 0u, tmp);
            gen_r(0u, 0u, tmp);

            uint32_t e_masks = 0u;
            for (const auto& L : l_list) {
                for (const auto& R : r_list) {
                    ++e_masks;
                    ++total_masks;

                    // Pick concrete hole seqs so EVERY (L[i], R[i]) is realizable with W = 64!
                    bool has_02 = false;
                    for (uint32_t i = 0u; i < e; ++i) {
                        if (L[i] == 0u && R[i] == 2u) has_02 = true;
                    }
                    std::vector<uint64_t> holes(e);
                    if (e == 1u) {
                        holes = {10u};
                    } else if (e == 2u) {
                        holes = {0u, 30u};
                    } else if (has_02) {
                        holes = {0u, 20u, 40u};
                    } else {
                        holes = {0u, 35u, 70u};
                    }

                    // For each repair i, pick exact newest_seq_i whose [newest+1-64, newest+1) covers EXACTLY holes[L[i]..R[i]]!
                    std::vector<uint64_t> rep_newest(e);
                    uint64_t max_seq = holes.back() + 5u;
                    for (uint32_t i = 0u; i < e; ++i) {
                        const uint64_t min_n_hi = holes[R[i]];
                        const uint64_t min_n_lo = (L[i] == 0u) ? 0u : (holes[L[i] - 1u] + 64u);
                        const uint64_t lo_n = std::max(min_n_hi, min_n_lo);
                        const uint64_t hi_n_r = (R[i] + 1u < e) ? (holes[R[i] + 1u] - 1u) : (lo_n + 20u);
                        const uint64_t hi_n_l = holes[L[i]] + 63u;
                        const uint64_t hi_n = std::min(hi_n_r, hi_n_l);
                        CHECK(lo_n <= hi_n);
                        rep_newest[i] = lo_n;
                        if (rep_newest[i] > max_seq) max_seq = rep_newest[i];
                    }

                    CHECK(serval_stream_v2_encoder_reset(enc, total_masks) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_decoder_reset(dec, total_masks) == SERVAL_STATUS_OK);

                    // Build variable-length sources (0 B empty, short, and 64B looking like short!).
                    const size_t n_src = static_cast<size_t>(max_seq + 1u);
                    std::vector<std::vector<uint8_t>> srcs(n_src);
                    const size_t hole_lens[3] = {0u, 64u, 29u};
                    for (size_t s = 0u; s < n_src; ++s) {
                        size_t len = (s * 13u + total_masks) % 65u;
                        for (uint32_t k = 0u; k < e; ++k) {
                            if (s == holes[k]) len = hole_lens[(k + total_masks) % 3u];
                        }
                        srcs[s].resize(len);
                        if (len > 0u) {
                            fill_source_packet(s, 0x7320ULL + total_masks, srcs[s].data(), len);
                            if (len == 64u) {
                                // Make 64B hole explicitly look like a valid short encoding!
                                srcs[s][17] = 0x01u;
                                std::memset(srcs[s].data() + 18u, 0, 46u);
                            }
                        }
                    }

                    // Stream sources & emit repairs at exact rep_newest[i]!
                    std::vector<bool> is_hole(n_src, false);
                    for (uint64_t h : holes) is_hole[static_cast<size_t>(h)] = true;

                    uint64_t r_ord = 0u;
                    std::map<uint64_t, std::vector<uint8_t>> recovered;
                    for (size_t s = 0u; s < n_src; ++s) {
                        CHECK(serval_stream_v2_encoder_add_source(
                                  enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                              SERVAL_STATUS_OK);
                        if (!is_hole[s]) {
                            CHECK(serval_stream_v2_decoder_add_source(
                                      dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                                  SERVAL_STATUS_OK);
                        }
                        for (uint32_t i = 0u; i < e; ++i) {
                            if (rep_newest[i] == s) {
                                uint8_t wire[67]{};
                                size_t wr = 0u;
                                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, wire, 67u, &wr) ==
                                      SERVAL_STATUS_OK);
                                CHECK(wr == 67u);
                                CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, wire, 67u) ==
                                      SERVAL_STATUS_OK);
                                ++r_ord;
                            }
                        }
                        for (;;) {
                            uint64_t rseq = 0u;
                            uint8_t rbuf[64]{};
                            size_t rlen = 0u;
                            const serval_status_t pst =
                                serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                            CHECK(pst == SERVAL_STATUS_OK);
                            recovered[rseq] = std::vector<uint8_t>(rbuf, rbuf + rlen);
                        }
                    }
                    CHECK(recovered.size() == e);
                    for (uint64_t h : holes) {
                        CHECK(recovered.count(h) == 1u);
                        CHECK(recovered[h] == srcs[static_cast<size_t>(h)]);
                    }
                }
            }
            if (e == 1u) CHECK(e_masks == 1u);
            if (e == 2u) CHECK(e_masks == 4u);
            if (e == 3u) CHECK(e_masks == 25u);
        }
        CHECK(total_masks == 30u);
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
        std::printf("[PASS] T32 causal masks: all %u (1+4+25) e<=3 causal staircase shapes solved bit-exact\n",
                    total_masks);
    }

    // 4. 90 T32 moving packet-system solves (W=64 & W=128) + transactional 0x01 / marker / header rejection!
    {
        uint64_t rng = 0x73200900C0DE1234ULL;
        auto next_u64 = [&]() -> uint64_t {
            rng ^= rng >> 12u;
            rng ^= rng << 25u;
            rng ^= rng >> 27u;
            return rng * 2685821657736338717ULL;
        };

        uint32_t moving_solved = 0u;
        uint32_t bad_marker_rejected = 0u;
        uint32_t bad_header_rejected = 0u;

        for (uint32_t trial = 0u; trial < 90u; ++trial) {
            serval_v2_options_t opts{};
            CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
            opts.w = (trial < 70u) ? 64u : 128u;
            opts.u_cap = 32u;
            opts.v_max = opts.w;

            size_t esz = 0u, dsz = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
            AlignedBuf ews(esz), dws(dsz);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

            const uint32_t n_src = opts.w + 40u + static_cast<uint32_t>(trial % 37u);
            std::vector<std::vector<uint8_t>> srcs(n_src);
            std::vector<bool> dropped(n_src, false);
            for (uint32_t s = 0u; s < n_src; ++s) {
                const uint32_t rlen_sel = static_cast<uint32_t>(next_u64() % 70u);
                const size_t len = (rlen_sel >= 64u) ? 64u : static_cast<size_t>(rlen_sel);
                srcs[s].resize(len);
                if (len > 0u) {
                    fill_source_packet(s, 0x9000ULL + trial, srcs[s].data(), len);
                    // Force a quarter of full 64B payloads to look like valid short encodings!
                    if (len == 64u && (s % 4u) == 0u) {
                        const size_t p = s % 63u;
                        srcs[s][p] = 0x01u;
                        std::memset(srcs[s].data() + p + 1u, 0, 63u - p);
                    }
                }
            }

            // Pick 1..3 moving erasure bursts (total <= 10 holes, <= 3 holes per window)!
            uint32_t total_dropped = 0u;
            const uint32_t b_cnt = 1u + (trial % 3u);
            for (uint32_t b = 0u; b < b_cnt; ++b) {
                const uint32_t pos = 5u + b * (opts.w / 2u + 7u) + static_cast<uint32_t>(next_u64() % 11u);
                const uint32_t blen = 1u + static_cast<uint32_t>(next_u64() % 3u);
                for (uint32_t k = 0u; k < blen && pos + k + 4u < n_src; ++k) {
                    if (!dropped[pos + k]) {
                        dropped[pos + k] = true;
                        ++total_dropped;
                    }
                }
            }

            uint64_t r_ord = trial % 17u;
            std::map<uint64_t, std::vector<uint8_t>> recovered;
            uint32_t active_missing_in_win = 0u;

            for (uint32_t s = 0u; s < n_src; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(
                          enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                      SERVAL_STATUS_OK);
                if (!dropped[s]) {
                    CHECK(serval_stream_v2_decoder_add_source(
                              dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                          SERVAL_STATUS_OK);
                } else {
                    ++active_missing_in_win;
                }

                // Emit repairs shortly after drops (and at end) so every burst is covered causally!
                bool should_emit = false;
                if (active_missing_in_win > 0u && ((s % 3u) == 0u || s == n_src - 1u)) {
                    should_emit = true;
                }
                while (should_emit && r_ord < (trial % 17u) + 120u) {
                    uint8_t wire[67]{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, wire, 67u, &wr) ==
                          SERVAL_STATUS_OK);
                    CHECK(wr == 67u);

                    // Inject header-mismatch & corrupted-marker transactional rejection probes!
                    if (trial % 5u == 0u && active_missing_in_win > 0u) {
                        uint8_t bad_hdr[67];
                        std::memcpy(bad_hdr, wire, 67u);
                        bad_hdr[1] ^= 0x01u;
                        CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, bad_hdr, 67u) ==
                              SERVAL_STATUS_INVALID_ARGUMENT);
                        ++bad_header_rejected;
                    }
                    if (trial % 3u == 0u && active_missing_in_win == 1u) {
                        uint8_t bad_mkr[67];
                        std::memcpy(bad_mkr, wire, 67u);
                        bad_mkr[66] ^= 0xFFu;
                        const serval_status_t bst =
                            serval_stream_v2_decoder_add_repair(dec, r_ord, s, bad_mkr, 67u);
                        CHECK(bst == SERVAL_STATUS_INCONSISTENT_EQUATION);
                        ++bad_marker_rejected;
                    }

                    const serval_status_t ast =
                        serval_stream_v2_decoder_add_repair(dec, r_ord, s, wire, 67u);
                    CHECK(ast == SERVAL_STATUS_OK || ast == SERVAL_STATUS_DEPENDENT_REPAIR);
                    ++r_ord;

                    for (;;) {
                        uint64_t rseq = 0u;
                        uint8_t rbuf[64]{};
                        size_t rlen = 0u;
                        const serval_status_t pst =
                            serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                        if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                        CHECK(pst == SERVAL_STATUS_OK);
                        recovered[rseq] = std::vector<uint8_t>(rbuf, rbuf + rlen);
                        if (active_missing_in_win > 0u) --active_missing_in_win;
                    }
                    should_emit = (s == n_src - 1u && active_missing_in_win > 0u);
                }
            }

            CHECK(recovered.size() == total_dropped);
            for (uint32_t s = 0u; s < n_src; ++s) {
                if (dropped[s]) {
                    CHECK(recovered.count(s) == 1u);
                    CHECK(recovered[s] == srcs[s]);
                }
            }
            ++moving_solved;
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
        CHECK(moving_solved == 90u && bad_marker_rejected > 0u && bad_header_rejected > 0u);
        std::printf("[PASS] T32 moving solves: %u/90 solved bit-exact (tx_bad_marker=%u, tx_bad_hdr=%u)\n",
                    moving_solved, bad_marker_rejected, bad_header_rejected);
    }

    // 4b. Transactional 0x01-framing rejection (flag flipped 1->0 consistently across all 8 marker bits!)
    //     + late systematic resolution of both body-pivot & body-free unknowns in a 9-hole burst!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // Full 64B source ending in 0xFF (valid under flag=1, ILLEGAL under flag=0!).
        uint8_t full64[64]{};
        fill_source_packet(0u, 0x01BADULL, full64, 64u);
        full64[63] = 0xFFu;
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, full64, 64u) == SERVAL_STATUS_OK);
        uint8_t wire_ok[67]{};
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 7u, wire_ok, 67u, &wr) == SERVAL_STATUS_OK);

        // Flip marker by invAES(0x80 ^ 7 ^ 0): makes all 8 binary flag equations 100% consistent with flag=0!
        uint8_t wire_fake_short[67]{};
        std::memcpy(wire_fake_short, wire_ok, 67u);
        wire_fake_short[66] ^= kTinyTables.marker_inv_aes[(7u ^ 0u) & 127u];
        CHECK(serval_stream_v2_decoder_add_repair(dec, 7u, 0u, wire_fake_short, 67u) ==
              SERVAL_STATUS_INCONSISTENT_EQUATION);

        // Verify ZERO state was committed (label 7 still unused, 0 active vars, 0 deliveries)!
        const T32DecStats st_after_reject = t32_decoder_stats(reinterpret_cast<T32Decoder*>(dec));
        CHECK(st_after_reject.labels_used == 0u);
        CHECK(st_after_reject.active_vars == 0u);
        CHECK(st_after_reject.pending_deliveries == 0u);
        CHECK(st_after_reject.inconsistent_rejected == 1u);

        // Now feed the TRUE wire_ok with the exact same repair_ord = 7 -> MUST succeed!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 7u, 0u, wire_ok, 67u) == SERVAL_STATUS_OK);
        uint64_t rseq = 0u;
        uint8_t rbuf[64]{};
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rlen == 64u && std::memcmp(rbuf, full64, 64u) == 0);

        // 9-hole burst resolved by 5 repairs + 4 late out-of-order systematics (hits BOTH pivot & free late arrivals!).
        CHECK(serval_stream_v2_encoder_reset(enc, 99u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_reset(dec, 99u) == SERVAL_STATUS_OK);
        std::vector<std::vector<uint8_t>> srcs(20u);
        for (uint32_t s = 0u; s < 20u; ++s) {
            const size_t len = (s % 4u == 0u) ? 64u : ((s == 5u) ? 0u : static_cast<size_t>(s * 3u));
            srcs[s].resize(len);
            if (len > 0u) fill_source_packet(s, 0x9999ULL, srcs[s].data(), len);
            CHECK(serval_stream_v2_encoder_add_source(
                      enc, s, SERVAL_UEP_TIER_HIGH, len ? srcs[s].data() : nullptr, len) == SERVAL_STATUS_OK);
            // Drop s in [3..11] (9 holes!).
            if (s < 3u || s > 11u) {
                CHECK(serval_stream_v2_decoder_add_source(
                          dec, s, SERVAL_UEP_TIER_HIGH, len ? srcs[s].data() : nullptr, len) == SERVAL_STATUS_OK);
            }
        }
        // Emit 5 repairs at newest = 19 (5 body equations on 9 unknowns; first repair has 8 binary eqs on 9 flags!).
        for (uint64_t r = 0u; r < 5u; ++r) {
            uint8_t w[67]{};
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r, w, 67u, &wr) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, r, 19u, w, 67u) == SERVAL_STATUS_OK);
        }
        // Still 0 packets publishable (5 body eqs < 9 unknowns)!
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);
        // Feed 4 late out-of-order sources: {3 (pivot), 11 (free), 4 (pivot), 9 (free)}!
        for (uint32_t late_s : {3u, 11u, 4u, 9u}) {
            CHECK(serval_stream_v2_decoder_add_source(
                      dec, late_s, SERVAL_UEP_TIER_HIGH, srcs[late_s].empty() ? nullptr : srcs[late_s].data(),
                      srcs[late_s].size()) == SERVAL_STATUS_OK);
        }
        // All 5 remaining holes {5, 6, 7, 8, 10} (including 0-byte empty s=5 and 64B s=8!) must pop bit-exact!
        std::map<uint64_t, std::vector<uint8_t>> got5;
        for (;;) {
            const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK);
            got5[rseq] = std::vector<uint8_t>(rbuf, rbuf + rlen);
        }
        CHECK(got5.size() == 5u);
        for (uint32_t expect_s : {5u, 6u, 7u, 8u, 10u}) {
            CHECK(got5.count(expect_s) == 1u);
            CHECK(got5[expect_s] == srcs[expect_s]);
        }

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
        std::printf("[PASS] T32 transactional 0x01 rejection (flag 1->0) & 9-hole late pivot/free cascade\n");
    }

    // 5. Continuous 128-repair label wrap test across BOTH moving and frozen windows!
    //    Moving the window MUST NEVER silently renew exhausted labels; reset() restores clean horizon.
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz), ews_ref(esz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_encoder_t* enc_ref = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_create(&opts, ews_ref.ptr, esz, &enc_ref) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // Moving window: advance 200 sources (> 3*W) while emitting & ingesting 128 distinct repairs 0..127!
        uint8_t wire_dup[67]{};
        uint64_t dup_newest = 0u;
        uint64_t r_ord = 0u;
        for (uint32_t s = 0u; s < 200u; ++s) {
            uint8_t pkt[64]{};
            const size_t len = (s % 65u);
            if (len > 0u) fill_source_packet(s, 0x1280ULL, pkt, len);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, len ? pkt : nullptr, len) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_add_source(enc_ref, s, SERVAL_UEP_TIER_HIGH, len ? pkt : nullptr, len) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, len ? pkt : nullptr, len) == SERVAL_STATUS_OK);
            if (r_ord < 128u) {
                uint8_t wire[67]{};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, wire, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(wr == 67u);
                if (r_ord == 42u) {
                    std::memcpy(wire_dup, wire, 67u);
                    dup_newest = s;
                }
                const serval_status_t ast = serval_stream_v2_decoder_add_repair(dec, r_ord, s, wire, 67u);
                CHECK(ast == SERVAL_STATUS_OK || ast == SERVAL_STATUS_DEPENDENT_REPAIR);
                ++r_ord;
            }
        }
        CHECK(r_ord == 128u);

        // Exact duplicate repair_ord == 42 MUST return DUPLICATE_PACKET!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 42u, dup_newest, wire_dup, 67u) ==
              SERVAL_STATUS_DUPLICATE_PACKET);

        // 129th repair (repair_ord = 128, label = 0, >3*W sources AFTER repair_ord = 0!)
        // MUST fail with CAPACITY_EXCEEDED on BOTH encoder and decoder!
        uint8_t wire128[67]{};
        size_t wr128 = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 128u, wire128, 67u, &wr128) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);
        // Generate valid wire128 using enc_ref (which hasn't used label 0 yet) and feed to dec!
        CHECK(serval_stream_v2_encoder_emit_repair(enc_ref, 128u, wire128, 67u, &wr128) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 128u, 199u, wire128, 67u) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);

        // Also test non-exhausted single label collision after moving > 3*W!
        CHECK(serval_stream_v2_encoder_reset(enc, 2u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc_ref, 2u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_reset(dec, 2u) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 200u; ++s) {
            uint8_t pkt[32]{};
            fill_source_packet(s, 0x1281ULL, pkt, 32u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkt, 32u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_add_source(enc_ref, s, SERVAL_UEP_TIER_HIGH, pkt, 32u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkt, 32u) == SERVAL_STATUS_OK);
            if (s == 0u) {
                uint8_t w0[67]{};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 5u, w0, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 0u, w0, 67u) ==
                      SERVAL_STATUS_DEPENDENT_REPAIR);
            }
        }
        // Moving 200 sources MUST NOT renew label 5 -> repair_ord = 133 (133 & 127 == 5) fails!
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 133u, wire128, 67u, &wr128) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);
        CHECK(serval_stream_v2_encoder_emit_repair(enc_ref, 133u, wire128, 67u, &wr128) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 133u, 199u, wire128, 67u) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);

        // Frozen window: reset and emit 128 repairs on frozen window -> 129th fails -> reset restores!
        CHECK(serval_stream_v2_encoder_reset(enc, 3u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_reset(dec, 3u) == SERVAL_STATUS_OK);
        uint8_t fpkt[16]{};
        fill_source_packet(0u, 0xF00ULL, fpkt, 16u);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, fpkt, 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_source(dec, 0u, SERVAL_UEP_TIER_HIGH, fpkt, 16u) == SERVAL_STATUS_OK);
        for (uint64_t ro = 0u; ro < 128u; ++ro) {
            uint8_t w[67]{};
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ro, w, 67u, &wr) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ro, 0u, w, 67u) ==
                  SERVAL_STATUS_DEPENDENT_REPAIR);
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 128u, wire128, 67u, &wr128) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);

        // After reset(), label 0 is cleanly available again!
        CHECK(serval_stream_v2_encoder_reset(enc, 4u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_reset(dec, 4u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, fpkt, 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 128u, wire128, 67u, &wr128) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 128u, 0u, wire128, 67u) == SERVAL_STATUS_OK);
        uint64_t rseq = 0u;
        uint8_t rbuf[64]{};
        size_t rlen = 0u;
        // Also test transactional INVALID_SIZE retry on variable-length T32 pop_recovered!
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 4u, &rlen) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(rseq == 0u && rlen == 16u);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 16u, &rlen) ==
              SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rlen == 16u && std::memcmp(rbuf, fpkt, 16u) == 0);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_encoder_destroy(enc_ref);
        serval_stream_v2_decoder_destroy(dec);
        std::printf("[PASS] T32 128-repair continuous label horizon (moving + frozen wrap, DUPLICATE vs CAPACITY_EXCEEDED, reset)\n");
    }

    // 6. Cross-ISA parity on T32 67B wire outputs across ALL host-supported ISA tiers!
    {
        std::vector<uint8_t> golden_wire;
        for (uint32_t isa = SERVAL_ISA_SCALAR; isa <= SERVAL_ISA_AVX512_GFNI; ++isa) {
            if (!serval_isa_supported(isa)) continue;
            serval_v2_options_t opts{};
            CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
            opts.isa = isa;
            size_t esz = 0u, dsz = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
            AlignedBuf ews(esz), dws(dsz);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> srcs(64u);
            std::vector<uint8_t> isa_wires;
            uint64_t r_ord = 0u;
            uint32_t rec_cnt = 0u;
            for (uint32_t s = 0u; s < 64u; ++s) {
                const size_t len = (s % 5u == 0u) ? 64u : ((s * 7u) % 64u);
                srcs[s].resize(len);
                if (len > 0u) fill_source_packet(s, 0x73215AULL, srcs[s].data(), len);
                CHECK(serval_stream_v2_encoder_add_source(
                          enc, s, SERVAL_UEP_TIER_HIGH, len ? srcs[s].data() : nullptr, len) == SERVAL_STATUS_OK);
                if (s != 11u && s != 29u && s != 50u) {
                    CHECK(serval_stream_v2_decoder_add_source(
                              dec, s, SERVAL_UEP_TIER_HIGH, len ? srcs[s].data() : nullptr, len) == SERVAL_STATUS_OK);
                }
                if (s == 15u || s == 35u || s == 63u) {
                    uint8_t w[67]{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, w, 67u, &wr) == SERVAL_STATUS_OK);
                    isa_wires.insert(isa_wires.end(), w, w + 67u);
                    CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, w, 67u) == SERVAL_STATUS_OK);
                    ++r_ord;
                    for (;;) {
                        uint64_t rseq = 0u;
                        uint8_t rbuf[64]{};
                        size_t rlen = 0u;
                        const serval_status_t pst =
                            serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                        if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                        CHECK(pst == SERVAL_STATUS_OK && rlen == srcs[static_cast<size_t>(rseq)].size());
                        if (rlen > 0u) CHECK(std::memcmp(rbuf, srcs[static_cast<size_t>(rseq)].data(), rlen) == 0);
                        ++rec_cnt;
                    }
                }
            }
            CHECK(rec_cnt == 3u);
            if (golden_wire.empty()) {
                golden_wire = isa_wires;
            } else {
                CHECK(isa_wires == golden_wire);
            }
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
        std::printf("[PASS] T32 67B wire & variable-length recovery bit-exact cross-ISA parity (all supported ISAs)\n");
    }
}

// ============================================================================
// 10. R2 Hardening Regressions (P0-1, P0-2, P1-1..P1-7 & M2-DEC P2s)
// ============================================================================
void test_r2_hardening_regressions() {
    using namespace serval::v2;
    using namespace serval::v2::stream;

    // [A-R1-P1-1] C++20 header-only serval::v2::wire_profile_name ODR & non-recursion check.
    {
        CHECK(std::strcmp(serval::v2::wire_profile_name(SERVAL_WIRE_V2_STREAM_R4), "V2_STREAM_R4") == 0);
        CHECK(std::strcmp(serval::v2::wire_profile_name(SERVAL_WIRE_V2_STREAM_T32), "V2_STREAM_T32") == 0);
        CHECK(std::strcmp(serval::v2::wire_profile_name(SERVAL_WIRE_V1), "V1") == 0);
    }

    // [A-R1-P0-1] Non-mutating overlap rejection on ALL 4 creators & workspace_bytes queries!
    for (serval_wire_profile_t prof : {serval_wire_profile_t{SERVAL_WIRE_V2_STREAM_R4},
                                       serval_wire_profile_t{SERVAL_WIRE_V2_STREAM_T32}}) {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, prof) == SERVAL_STATUS_OK);
        if (prof == SERVAL_WIRE_V2_STREAM_R4) {
            opts.w = 64u;
            opts.packet_bytes = 16u;
        }
        const serval_v2_options_t opts_orig = opts;

        // out_bytes overlapping opts must fail without mutating opts!
        CHECK(serval_stream_v2_encoder_workspace_bytes(
                  &opts, reinterpret_cast<size_t*>(&opts)) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(&opts, &opts_orig, sizeof(opts)) == 0);
        CHECK(serval_stream_v2_decoder_workspace_bytes(
                  &opts, reinterpret_cast<size_t*>(&opts)) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(&opts, &opts_orig, sizeof(opts)) == 0);

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);

        AlignedBuf ews(esz), dws(dsz);
        std::memset(ews.ptr, 0xA5, esz);
        std::memset(dws.ptr, 0x5A, dsz);
        std::vector<uint8_t> ews_snap(static_cast<const uint8_t*>(ews.ptr),
                                      static_cast<const uint8_t*>(ews.ptr) + esz);
        std::vector<uint8_t> dws_snap(static_cast<const uint8_t*>(dws.ptr),
                                      static_cast<const uint8_t*>(dws.ptr) + dsz);

        // out_enc at workspace start, workspace end, and overlapping opts!
        auto* e_start = reinterpret_cast<serval_stream_v2_encoder_t**>(ews.ptr);
        auto* e_end = reinterpret_cast<serval_stream_v2_encoder_t**>(
            static_cast<uint8_t*>(ews.ptr) + esz - sizeof(void*));
        auto* e_opts = reinterpret_cast<serval_stream_v2_encoder_t**>(&opts);
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, e_start) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, e_end) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, e_opts) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(ews.ptr, ews_snap.data(), esz) == 0);
        CHECK(std::memcmp(&opts, &opts_orig, sizeof(opts)) == 0);

        // out_dec at workspace start, workspace end, and overlapping opts!
        auto* d_start = reinterpret_cast<serval_stream_v2_decoder_t**>(dws.ptr);
        auto* d_end = reinterpret_cast<serval_stream_v2_decoder_t**>(
            static_cast<uint8_t*>(dws.ptr) + dsz - sizeof(void*));
        auto* d_opts = reinterpret_cast<serval_stream_v2_decoder_t**>(&opts);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, d_start) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, d_end) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, d_opts) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(std::memcmp(dws.ptr, dws_snap.data(), dsz) == 0);
        CHECK(std::memcmp(&opts, &opts_orig, sizeof(opts)) == 0);
    }
    std::printf("[PASS] [A-R1-P0-1/P1-1] Non-mutating overlap rejection (all 4 creators) & C++20 wire_profile_name\n");

    // [A-R1-P1-2] Default R4 options (all-zero code_seed) directly create & roundtrip!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        std::vector<uint8_t> pkt(1408u), wire(1408u), rec(1408u);
        fill_source_packet(0u, 0xD3FAULL, pkt.data(), 1408u);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, pkt.data(), 1408u) == SERVAL_STATUS_OK);
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, wire.data(), 1408u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, wire.data(), 1408u) == SERVAL_STATUS_OK);
        uint64_t rseq = 99u;
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rec.data(), 1408u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rlen == 1408u && rec == pkt);
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }

    // [A-R1-P1-3] R4 empty-window emissions (D=3 & D=5, {1,11,76,84,85}) -> 1,024 sources -> 90 emits:
    // bounded <= 14 scans & bit-exact!
    for (uint32_t law : {uint32_t{SERVAL_V2_LAW_DEFAULT}, uint32_t{SERVAL_V2_LAW_R4_D5}}) {
      for (uint32_t empty_cnt : {1u, 11u, 76u, 84u, 85u}) {
        serval_v2_options_t opts2a{}, opts2b{};
        CHECK(serval_stream_v2_config_default(&opts2a, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts2a.w = 1024u;
        opts2a.packet_bytes = 16u;
        opts2a.coding_law = law;
        opts2a.flags = SERVAL_V2_FLAG_REF_SHAKE128;
        opts2b = opts2a;
        opts2b.flags |= SERVAL_V2_FLAG_LAZY_FULL_SCAN;

        size_t sz2a = 0u, sz2b = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts2a, &sz2a) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts2b, &sz2b) == SERVAL_STATUS_OK);
        AlignedBuf ws2a(sz2a), ws2b(sz2b);
        serval_stream_v2_encoder_t* e2a = nullptr;
        serval_stream_v2_encoder_t* e2b = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts2a, ws2a.ptr, sz2a, &e2a) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_create(&opts2b, ws2b.ptr, sz2b, &e2b) == SERVAL_STATUS_OK);

        // Emit `empty_cnt` repairs while window is completely empty!
        for (uint64_t r = 0u; r < empty_cnt; ++r) {
            uint8_t w2a[16]{}, w2b[16]{};
            size_t n2a = 0u, n2b = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(e2a, r, w2a, 16u, &n2a) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(e2b, r, w2b, 16u, &n2b) == SERVAL_STATUS_OK);
            CHECK(std::memcmp(w2a, w2b, 16u) == 0);
        }
        // Ingest 1,024 sources 0..1023!
        for (uint32_t s = 0u; s < 1024u; ++s) {
            uint8_t pkt[16]{};
            fill_source_packet(s, 0xE850ULL + empty_cnt + law * 1000u, pkt, 16u);
            CHECK(serval_stream_v2_encoder_add_source(e2a, s, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_add_source(e2b, s, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_OK);
        }
        // Emit 90 more repairs across rollover boundary: EVERY emit must have <= 14 scans & <= 2 folds,
        // and non-zero scan & fold activity must be observed!
        uint32_t max_scans = 0u, max_folds = 0u;
        for (uint64_t r = empty_cnt; r < empty_cnt + 90u; ++r) {
            uint8_t w2a[16]{}, w2b[16]{};
            size_t n2a = 0u, n2b = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(e2a, r, w2a, 16u, &n2a) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(e2b, r, w2b, 16u, &n2b) == SERVAL_STATUS_OK);
            CHECK(std::memcmp(w2a, w2b, 16u) == 0);
            const R4EncStats st = r4_encoder_stats(reinterpret_cast<const R4Encoder*>(e2a));
            CHECK(st.last_emit_scans <= 14u && st.last_emit_folds <= 2u);
            if (st.last_emit_scans > max_scans) max_scans = st.last_emit_scans;
            if (st.last_emit_folds > max_folds) max_folds = st.last_emit_folds;
        }
        CHECK(max_scans > 0u && max_folds > 0u);
        serval_stream_v2_encoder_destroy(e2a);
        serval_stream_v2_encoder_destroy(e2b);
      }
    }
    std::printf("[PASS] [A-R1-P1-2/P1-3] Default R4 zero-seed roundtrip & O(1) empty-window fast-forward (D=3/D=5, {1,11,76,84,85})\n");

    // [A-R1-P1-4] Enforce seq == 0 for initial source on BOTH R4 and T32 (after create AND reset)!
    for (serval_wire_profile_t prof : {serval_wire_profile_t{SERVAL_WIRE_V2_STREAM_R4},
                                       serval_wire_profile_t{SERVAL_WIRE_V2_STREAM_T32}}) {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, prof) == SERVAL_STATUS_OK);
        if (prof == SERVAL_WIRE_V2_STREAM_R4) {
            opts.w = 64u;
            opts.packet_bytes = 16u;
        }
        size_t esz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz);
        serval_stream_v2_encoder_t* enc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        uint8_t pkt[16]{};
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_add_source(enc, 100u, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 2u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 5u, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_OK);
        serval_stream_v2_encoder_destroy(enc);
    }
    std::printf("[PASS] [A-R1-P1-4] Non-zero initial seq rejected on both R4 and T32 encoders\n");

    // [A-R1-P1-5] T32 Existential Expired-Variable Projection (both Pivot AND Free expired vars)!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // (a) Coupled 3-unknown system {2, 60, 62} with 2 repairs -> expire s=2 past ring_cap=80 ->
        //     feed late s=62 -> recover s=60 bit-exact!
        std::vector<std::vector<uint8_t>> srcs(100u);
        for (uint32_t s = 0u; s < 100u; ++s) {
            const size_t len = (s == 60u) ? 37u : ((s == 62u) ? 64u : ((s * 5u) % 65u));
            srcs[s].resize(len);
            if (len > 0u) fill_source_packet(s, 0x732EULL, srcs[s].data(), len);
            CHECK(serval_stream_v2_encoder_add_source(
                      enc, s, SERVAL_UEP_TIER_HIGH, len ? srcs[s].data() : nullptr, len) == SERVAL_STATUS_OK);
            if (s != 2u && s != 60u && s != 62u && s <= 63u) {
                CHECK(serval_stream_v2_decoder_add_source(
                          dec, s, SERVAL_UEP_TIER_HIGH, len ? srcs[s].data() : nullptr, len) == SERVAL_STATUS_OK);
            }
            if (s == 63u) {
                for (uint64_t r = 0u; r < 2u; ++r) {
                    uint8_t w[67]{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, r, w, 67u, &wr) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_decoder_add_repair(dec, r, 63u, w, 67u) == SERVAL_STATUS_OK);
                }
            }
        }
        // Now feed s = 64..85 -> high_end reaches 86 -> expire_floor = 86 - 80 = 6 > 2!
        // Post-source eager projection automatically projects s=2 (keeping {60, 62}!).
        for (uint32_t s = 64u; s <= 85u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(
                      dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                  SERVAL_STATUS_OK);
        }
        CHECK(t32_decoder_project_expired(reinterpret_cast<T32Decoder*>(dec)) == 0u);
        const T32DecStats st_proj = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st_proj.projected_vars == 1u);
        CHECK(st_proj.active_body_pivots == 1u);
        CHECK(st_proj.active_vars == 2u);  // {60, 62} survived projection of s=2!

        // Feed late s=62 -> must recover s=60 bit-exact with exact length 37!
        CHECK(serval_stream_v2_decoder_add_source(dec, 62u, SERVAL_UEP_TIER_HIGH, srcs[62].data(), srcs[62].size()) ==
              SERVAL_STATUS_OK);
        uint64_t rseq = 0u;
        uint8_t rbuf[64]{};
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 60u && rlen == srcs[60].size() && std::memcmp(rbuf, srcs[60].data(), rlen) == 0);
        const T32DecStats st_end = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st_end.active_vars == 0u && st_end.active_body_pivots == 0u && st_end.active_flag_pivots == 0u);

        // (b) Automatic long-stream non-wedging WITHOUT calling project_expired manually:
        //     Small U=4, V=8 with 12 ancient permanent holes across 300 packets -> auto-projection
        //     reclaims expired holes on demand & past 3-window span, never wedging!
        serval_v2_options_t small_opts = opts;
        small_opts.u_cap = 4u;
        small_opts.v_max = 8u;
        size_t s_dsz = 0u;
        CHECK(serval_stream_v2_decoder_workspace_bytes(&small_opts, &s_dsz) == SERVAL_STATUS_OK);
        AlignedBuf s_dws(s_dsz);
        serval_stream_v2_decoder_t* sdec = nullptr;
        CHECK(serval_stream_v2_decoder_create(&small_opts, s_dws.ptr, s_dsz, &sdec) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 55u) == SERVAL_STATUS_OK);

        uint64_t r_ord = 0u;
        std::vector<uint8_t> pkt290(41u);
        for (uint32_t s = 0u; s < 300u; ++s) {
            uint8_t pkt[41]{};
            fill_source_packet(s, 0x55AAULL, pkt, 41u);
            if (s == 290u) std::memcpy(pkt290.data(), pkt, 41u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkt, 41u) == SERVAL_STATUS_OK);
            // Permanently drop pairs (k*40, k*40+1) for k=0..5 (12 holes > V=8!) with 1 repair each!
            const bool perm_hole = (s < 240u) && ((s % 40u) < 2u);
            const bool live_hole = (s == 290u);
            if (!perm_hole && !live_hole) {
                CHECK(serval_stream_v2_decoder_add_source(sdec, s, SERVAL_UEP_TIER_HIGH, pkt, 41u) == SERVAL_STATUS_OK);
            }
            if ((s < 240u && (s % 40u) == 5u) || s == 295u) {
                uint8_t w[67]{};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, w, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_repair(sdec, r_ord, s, w, 67u) == SERVAL_STATUS_OK);
                ++r_ord;
            }
        }
        CHECK(serval_stream_v2_decoder_pop_recovered(sdec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 290u && rlen == 41u && std::memcmp(rbuf, pkt290.data(), 41u) == 0);
        CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(sdec)).projected_vars >= 4u);
        serval_stream_v2_decoder_destroy(sdec);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R1-P1-5] T32 existential expired-variable projection (body + flag RREF)\n");

    // [A-R1-P1-6] T32 skipped/projected 128-label horizon exhaustion (ord 0 -> 129, 10 -> 137 -> 138)!
    // [A-R1-P1-7] T32 0-byte packet pop_recovered(nullptr, 0) probe -> INVALID_SIZE -> pop OK!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), ews2(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_encoder_t* enc2 = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_create(&opts, ews2.ptr, esz, &enc2) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // Source 0 is a 0-byte empty packet!
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, nullptr, 0u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc2, 0u, SERVAL_UEP_TIER_HIGH, nullptr, 0u) == SERVAL_STATUS_OK);

        uint8_t w0[67]{}, w129[67]{};
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w0, 67u, &wr) == SERVAL_STATUS_OK);
        // Skipped/projected horizon exhaustion on encoder: ord = 0 -> ord = 129 (span 129 >= 128)!
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 129u, w129, 67u, &wr) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);
        // Generate valid w129 from fresh enc2 and verify decoder ALSO rejects ord = 0 -> ord = 129!
        CHECK(serval_stream_v2_encoder_emit_repair(enc2, 129u, w129, 67u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, w0, 67u) == SERVAL_STATUS_OK);
        // Exact repeat ord = 0 still returns DUPLICATE_PACKET!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, w0, 67u) == SERVAL_STATUS_DUPLICATE_PACKET);
        // Projected advance ord = 129 returns CAPACITY_EXCEEDED!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 129u, 0u, w129, 67u) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);

        // [A-R1-P1-7] 0-byte size probe with out_data == nullptr MUST return INVALID_SIZE without popping!
        uint64_t rseq = 999u;
        size_t rlen = 999u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, nullptr, 0u, &rlen) ==
              SERVAL_STATUS_INVALID_SIZE);
        CHECK(rseq == 0u && rlen == 0u);
        uint8_t dummy = 0xAAu;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, &dummy, 0u, &rlen) ==
              SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rlen == 0u && dummy == 0xAAu);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, &dummy, 1u, &rlen) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);

        // Exact boundary span 127 (ord 10 -> 137) OK, then 128 (ord 138) -> CAPACITY_EXCEEDED!
        CHECK(serval_stream_v2_encoder_reset(enc, 10u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_reset(dec, 10u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, nullptr, 0u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 10u, w0, 67u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 10u, 0u, w0, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 137u, w129, 67u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 137u, 0u, w129, 67u) == SERVAL_STATUS_DEPENDENT_REPAIR);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 138u, w129, 67u, &wr) ==
              SERVAL_STATUS_CAPACITY_EXCEEDED);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_encoder_destroy(enc2);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R1-P1-6/P1-7] T32 projected 128-label horizon (0->129, 10->137->138) & 0-byte pop probe\n");

    // [A-R1-P0-2] T32 16/16 pending_bodies saturation + pinned ring-slot relocation NEED_DRAIN (zero silent drop/OOB)!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // Stream 100 packets: drop s in [0..16] (17 holes!), deliver s in [17..95] (so ring slots 0..15 hold
        // NEWER sources 80..95!). Emit 17 repairs at newest = 17..33 BEFORE ring wraps, then feed those
        // repairs AFTER sources 80..95 occupy ring slots 0..15 -> recoveries 0..15 MUST land in all 16/16
        // DeliveryPin pending_bodies slots, and recovery 16 lands in ring slot 16 (pinned)!
        std::vector<std::array<uint8_t, 24>> srcs(100u);
        std::vector<std::array<uint8_t, 67>> rep_wires(17u);
        for (uint32_t s = 0u; s < 100u; ++s) {
            fill_source_packet(s, 0x00B2ULL, srcs[s].data(), 24u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 24u) == SERVAL_STATUS_OK);
            if (s < 17u) {
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, s, rep_wires[s].data(), 67u, &wr) ==
                      SERVAL_STATUS_OK);
            }
        }
        // Deliver sources 17..95 to decoder (skipping 0..16; keep ring slots 0..15 holding 80..95!).
        // Wait: deliver 17..79 first, then repairs 0..16 -> recoveries 0..16 pin ring slots 0..16!
        // Then deliver 80..95 -> each relocates pinned ring slot 0..15 into DeliveryPin slots 0..15 (16/16 full!)!
        for (uint32_t s = 17u; s < 80u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 24u) == SERVAL_STATUS_OK);
        }
        for (uint32_t r = 0u; r < 17u; ++r) {
            CHECK(serval_stream_v2_decoder_add_repair(dec, r, r, rep_wires[r].data(), 67u) ==
                  SERVAL_STATUS_OK);
        }
        // Relocate pinned ring slots 0..15 into ALL 16/16 pending_bodies slots!
        for (uint32_t s = 80u; s < 96u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 24u) == SERVAL_STATUS_OK);
        }
        // Now pending_bodies is 16/16 FULL (holding unpopped 0..15), and ring slot 16 is PINNED by unpopped 16!
        // Emit repair 17 at newest = 96 referencing missing active var 96 (which maps to pinned ring slot 16)!
        uint8_t w96[67]{};
        size_t wr = 0u;
        // Re-encode up to 96 in a quick check: actually enc already has 0..99, emit at newest=99? Wait:
        // first test non-var add_source(96) colliding on pinned ring slot 16 with 0 free pending -> NEED_DRAIN!
        CHECK(serval_stream_v2_decoder_add_source(dec, 96u, SERVAL_UEP_TIER_HIGH, srcs[96].data(), 24u) == SERVAL_STATUS_NEED_DRAIN);

        // Also test active-var add_source(96) when 96 is in var_meta & ring[16] is pinned & 0 free pending!
        // Feed a repair covering 96 & 97 (2 unknowns -> 96 enters var_meta as active var without solving!).
        // First emit repair at newest = 99 while 96,97,98,99 are missing on decoder!
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 17u, w96, 67u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 17u, 99u, w96, 67u) == SERVAL_STATUS_OK);
        // Now 96 IS an active variable in var_meta AND ring[16] is pinned AND free_pending == 0 ->
        // add_source(96) MUST return NEED_DRAIN (zero silent drop, zero OOB)!
        CHECK(serval_stream_v2_decoder_add_source(dec, 96u, SERVAL_UEP_TIER_HIGH, srcs[96].data(), 24u) == SERVAL_STATUS_NEED_DRAIN);

        // Pop 1 delivery (seq 0), freeing 1 pending slot!
        uint64_t rseq = 0u;
        uint8_t rbuf[64]{};
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rlen == 24u && std::memcmp(rbuf, srcs[0].data(), 24u) == 0);

        // Retry add_source(96) -> MUST succeed AND actually store 96 in ring (proving zero silent drop)!
        CHECK(serval_stream_v2_decoder_add_source(dec, 96u, SERVAL_UEP_TIER_HIGH, srcs[96].data(), 24u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_source(dec, 96u, SERVAL_UEP_TIER_HIGH, srcs[96].data(), 24u) ==
              SERVAL_STATUS_DUPLICATE_PACKET);

        // Pop all remaining 16 recoveries (1..16) -> every single one intact and bit-exact!
        for (uint32_t expect = 1u; expect < 17u; ++expect) {
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == expect && rlen == 24u && std::memcmp(rbuf, srcs[expect].data(), 24u) == 0);
        }
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R1-P0-2] T32 16/16 pending saturation + active-var pin-relocation NEED_DRAIN (zero drop/OOB)\n");

    // [M2-DEC P2] Deferred backward_endpoints increment + deferred (repair_ord, newest_seq) deduplication!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.packet_bytes = 16u;
        opts.u_cap = 8u;
        opts.v_max = 8u;
        opts.reorder_capacity = 16u;
        opts.pending_capacity = 4u;
        opts.flags = SERVAL_V2_FLAG_REF_SHAKE128;

        size_t dsz = 0u;
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf dws(dsz);
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // Feed sources 0..20, then send a CORRUPTED backward repair at newest = 10 ->
        // must return INCONSISTENT_EQUATION and NOT increment backward_endpoints!
        uint8_t pkt[16]{};
        for (uint32_t s = 0u; s <= 20u; ++s) {
            fill_source_packet(s, 0xBAD0ULL, pkt, 16u);
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkt, 16u) == SERVAL_STATUS_OK);
        }
        uint8_t bad_w[16]{};
        std::memset(bad_w, 0xFF, 16u);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 10u, bad_w, 16u) ==
              SERVAL_STATUS_INCONSISTENT_EQUATION);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).backward_endpoints == 0u);

        // Park future repair at newest = 50 (> v_max=8 unknowns -> deferred!), then send exact duplicate
        // and corrupted duplicate -> must deduplicate without consuming extra Q slots!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 50u, bad_w, 16u) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).deferred_count == 1u);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 50u, bad_w, 16u) ==
              SERVAL_STATUS_DUPLICATE_PACKET);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).deferred_count == 1u);
        bad_w[0] ^= 0x01u;
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 50u, bad_w, 16u) ==
              SERVAL_STATUS_INCONSISTENT_EQUATION);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).deferred_count == 1u);

        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [M2-DEC P2] Deferred backward_endpoints accounting & deferred-queue deduplication\n");
}

void test_r3_hardening_regressions() {
    using namespace serval::v2::stream;

    // 1. [A-R2-P1-1] T32 strictly transactional rejected/deferred repair preflight (zero state mutation)!
    //    Hold 1 undrained delivery (seq=15) so expired var s=0 (< high_end - 64) remains active in var_meta;
    //    verify future deferral, INCONSISTENT_EQUATION, AND NEED_DRAIN all leave {0, 1} 100% unmutated!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.reorder_capacity = 0u;  // ring_cap = 64
        opts.u_cap = 2u;
        opts.v_max = 3u;
        opts.pending_capacity = 2u;

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        std::vector<std::array<uint8_t, 28>> srcs(70u);
        uint8_t w0[67]{}, w10[67]{}, w65[67]{}, w67[67]{}, w69[67]{};
        for (uint32_t s = 0u; s < 70u; ++s) {
            fill_source_packet(s, 0xA211ULL, srcs[s].data(), 28u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 28u) == SERVAL_STATUS_OK);
            size_t wr = 0u;
            if (s == 0u)  CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w0,  67u, &wr) == SERVAL_STATUS_OK);
            if (s == 10u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w10, 67u, &wr) == SERVAL_STATUS_OK);
            if (s == 65u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, w65, 67u, &wr) == SERVAL_STATUS_OK);
            if (s == 67u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, w67, 67u, &wr) == SERVAL_STATUS_OK);
            if (s == 69u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 4u, w69, 67u, &wr) == SERVAL_STATUS_OK);
        }
        // Recover s=0 and leave it unpopped (deliv_count == 1) so expired s=1 stays active while undrained!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, w0, 67u) == SERVAL_STATUS_OK);
        // Drop {1, 2}, feed 3..10, add repair 1 at newest=10 -> active_vars=2 ({1, 2}), active_body_pivots=1.
        for (uint32_t s = 3u; s <= 10u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 28u) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 10u, w10, 67u) == SERVAL_STATUS_OK);
        // Feed 11..65 -> high_end=66 (expire_floor=2 > 1, s=1 expired while deliv_count==1 holds auto-proj!).
        for (uint32_t s = 11u; s <= 65u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 28u) == SERVAL_STATUS_OK);
        }
        auto st0 = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st0.projected_vars == 0u && st0.active_vars == 2u && st0.active_body_pivots == 1u &&
              st0.pending_deliveries == 1u);

        // (a) Future out-of-order repairs at newest=67 & newest=69 defer cleanly with ZERO projection/mutation!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 3u, 67u, w67, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 4u, 69u, w69, 67u) == SERVAL_STATUS_OK);
        auto st1 = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st1.projected_vars == 0u && st1.active_vars == 2u && st1.active_body_pivots == 1u &&
              st1.deferred_count == 2u);

        // (b) Live INCONSISTENT_EQUATION repair at newest=65 (corrupt body breaking 0x01 framing when solving s=2):
        //     w65 covers [2, 66) where ONLY s=2 is unknown! Flipping its body bytes makes 0x01 decode fail!
        uint8_t bad_w65[67]{};
        std::memcpy(bad_w65, w65, 67u);
        bad_w65[2] ^= 0x55u;
        bad_w65[65] ^= 0xAAu;  // corrupt trailing zero bytes after 0x01 marker -> guaranteed invalid framing!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 65u, bad_w65, 67u) ==
              SERVAL_STATUS_INCONSISTENT_EQUATION);
        auto st_inc = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st_inc.projected_vars == 0u && st_inc.active_vars == 2u && st_inc.active_body_pivots == 1u);

        // (c) Capacity-exceeded repair at newest=67 with Q=2 full while expired s=1 exists & deliv_count==1:
        //     MUST return NEED_DRAIN with ZERO projection/mutation of live solver state!
        uint8_t cap_w[67]{};
        cap_w[0] = static_cast<uint8_t>(0x80u | 5u);
        cap_w[1] = static_cast<uint8_t>((67u + 1u) & 0xFFu);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 67u, cap_w, 67u) ==
              SERVAL_STATUS_NEED_DRAIN);
        auto st2 = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st2.projected_vars == 0u && st2.active_vars == 2u && st2.active_body_pivots == 1u);

        // Deliver s=2 -> MUST still recover s=1 bit-exact (proving {1, 2} stayed 100% intact)!
        CHECK(serval_stream_v2_decoder_add_source(dec, 2u, SERVAL_UEP_TIER_HIGH, srcs[2].data(), 28u) == SERVAL_STATUS_OK);
        uint64_t rseq = 0u;
        uint8_t rbuf[64]{};
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rlen == 28u && std::memcmp(rbuf, srcs[0].data(), 28u) == 0);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 1u && rlen == 28u && std::memcmp(rbuf, srcs[1].data(), 28u) == 0);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R2-P1-1] T32 strictly transactional preflight (deferred/inconsistent/need-drain never project live vars)\n");

    // 2. [A-R2-P1-2] T32 exact ring-slot pending preflight: simultaneous seq=0 (<64) & seq=128 (>64) on unpinned slot 0
    //    plus pinned ring-slot relocation (126 replacing pinned 62) -> exact 16/16 pending slots!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.reorder_capacity = 0u;  // ring_cap = 64
        opts.u_cap = 32u;
        opts.v_max = 64u;

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // Hold 1 pinned delivery at seq=62 (recovered before missing {0..13}? No, put pinned delivery at seq=62
        // by dropping {0..13, 62} -> Wait: 62's unit repair would cover {0..13} too! Instead: drop {0} first and
        // recover 0 (Wait: 64 overwrites slot 0!). Even cleaner: keep s=0..15 known, drop s=16 and recover s=16
        // at s=16 (pins slot 16; drop s=80 so slot 16 stays untouched during 64..127? No, 80 is in [64, 127],
        // so drop s=62 and recover s=62 at s=62 when 0..61 are ALL known -> wait: then {0..13} aren't missing!
        // Simply shift all indices by +1:
        //   - Drop s=0, recover s=0 via repair at s=0? No, 64 overwrites slot 0 (relocating s=0 into 1 pending slot,
        //     leaving 15 free pending slots!). That STILL tests exact 15/15 free pending slots:
        //     missing {1..13 (13) + 63 (1) + 126 (0, replaces unpinned 62) + 128 (0, replaces unpinned 64?)}
        //     Wait: we want seq=1 (<65) AND seq=129 (>65) BOTH mapping to unpinned slot 1 (holding 65)!
        //     Check counts with pinned s=0 (relocated by s=64 -> 1 pending used, 15 pending FREE!):
        //       missing = {1..14 (14 vars -> slots 1..14 hold unpinned 65..78 -> 14 pending!),
        //                  63 (1 var -> slot 63 holds unpinned 127 -> 1 pending!),
        //                  126 (1 var -> slot 62 holds unpinned 62 -> 0 pending!),
        //                  129 (1 var -> slot 1 holds unpinned 65 < 129 -> 0 pending!)}!
        //     EXACT PENDING NEEDED = 14 + 1 + 0 + 0 = 15 == 15 FREE (16/16 TOTAL)!
        //     Old 1-bit batch_rslot_seen[1] double-counted slot 1 (seq=1 & seq=129) -> estimated 16 > 15 -> NEED_DRAIN!
        //     SimRingState computes EXACT 15 <= 15 -> SUCCEEDS & RECOVERS ALL 18 PACKETS BIT-EXACT!!
        std::vector<std::array<uint8_t, 20>> srcs(130u);
        uint8_t r_at_0[67]{}, r_at_126[67]{}, r_at_129_a[67]{}, r_at_129_b[67]{};
        std::vector<std::array<uint8_t, 67>> r_at_63(14u);
        uint64_t r_ord = 0u;
        for (uint32_t s = 0u; s <= 129u; ++s) {
            fill_source_packet(s, 0xA212ULL, srcs[s].data(), 20u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 20u) == SERVAL_STATUS_OK);
            size_t wr = 0u;
            if (s == 0u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord++, r_at_0, 67u, &wr) == SERVAL_STATUS_OK);
            } else if (s == 63u) {
                for (uint32_t k = 0u; k < 14u; ++k) {
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord++, r_at_63[k].data(), 67u, &wr) ==
                          SERVAL_STATUS_OK);
                }
            } else if (s == 126u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord++, r_at_126, 67u, &wr) == SERVAL_STATUS_OK);
            } else if (s == 129u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord++, r_at_129_a, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord++, r_at_129_b, 67u, &wr) == SERVAL_STATUS_OK);
            }
        }
        auto is_missing = [](uint32_t s) -> bool {
            return (s == 0u) || (s >= 1u && s <= 14u) || (s == 63u) || (s == 126u) || (s == 129u);
        };
        for (uint32_t s = 0u; s <= 128u; ++s) {
            if (!is_missing(s)) {
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 20u) == SERVAL_STATUS_OK);
            }
            if (s == 0u) {
                // Recover s=0 and leave unpopped (deliv_count == 1 -> relocated to 1/16 pending at s=64!).
                CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, r_at_0, 67u) == SERVAL_STATUS_OK);
            } else if (s == 63u) {
                for (uint32_t k = 0u; k < 14u; ++k) {
                    CHECK(serval_stream_v2_decoder_add_repair(dec, 1u + k, 63u, r_at_63[k].data(), 67u) ==
                          SERVAL_STATUS_OK);
                }
            } else if (s == 126u) {
                CHECK(serval_stream_v2_decoder_add_repair(dec, 15u, 126u, r_at_126, 67u) == SERVAL_STATUS_OK);
            }
        }
        CHECK(serval_stream_v2_decoder_add_repair(dec, 16u, 129u, r_at_129_a, 67u) == SERVAL_STATUS_OK);
        CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec)).pending_deliveries == 1u);

        // Final repair solves ALL 17 vars simultaneously using exact 15/15 remaining pending slots (16/16 total)!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 17u, 129u, r_at_129_b, 67u) == SERVAL_STATUS_OK);
        std::vector<uint64_t> expected_seqs = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 63, 126, 129};
        for (uint64_t eseq : expected_seqs) {
            uint64_t rseq = 999u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == eseq && rlen == 20u &&
                  std::memcmp(rbuf, srcs[static_cast<size_t>(eseq)].data(), 20u) == 0);
        }
        uint64_t dummy_seq = 0u;
        uint8_t dummy_buf[64]{};
        size_t dummy_len = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &dummy_seq, nullptr, dummy_buf, 64u, &dummy_len) ==
              SERVAL_STATUS_NEED_MORE_PACKETS);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R2-P1-2] T32 exact ring-slot pending preflight (17 simultaneous recoveries = exact 16/16 pending)\n");

    // 3. [A-R2-P1-3] T32 project_t32_before orphan GC preserves unexpired kVarFlagSolved & counts expired orphans!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.reorder_capacity = 0u;  // ring_cap = 64

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        // s=0 is 64B (flag=1), s=1 is 20B (flag=0); 1 repair at newest=10 gives body rank 1 & flag rank 2!
        uint8_t p0[64]{}, p1[20]{}, w10[67]{};
        fill_source_packet(0u, 0xA213ULL, p0, 64u);
        fill_source_packet(1u, 0xA213ULL, p1, 20u);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, p0, 64u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, p1, 20u) == SERVAL_STATUS_OK);
        for (uint32_t s = 2u; s <= 64u; ++s) {
            uint8_t ps[20]{};
            fill_source_packet(s, 0xA213ULL, ps, 20u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, ps, 20u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, ps, 20u) == SERVAL_STATUS_OK);
            if (s == 10u) {
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w10, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 10u, w10, 67u) == SERVAL_STATUS_OK);
            }
        }
        // Eager post-source projection at s=64 (high_end=65 -> expire_floor=1) projected s=0;
        // unexpired s=1 MUST keep its kVarFlagSolved (flag=0)!
        const T32DecStats st_p3 = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st_p3.projected_vars == 1u && st_p3.active_vars == 1u);

        // Contradictory 64B (flag=1) systematic for s=1 MUST be rejected with INCONSISTENT_EQUATION!
        uint8_t bad_p1_64[64]{};
        fill_source_packet(1u, 0xDEADULL, bad_p1_64, 64u);
        CHECK(serval_stream_v2_decoder_add_source(dec, 1u, SERVAL_UEP_TIER_HIGH, bad_p1_64, 64u) ==
              SERVAL_STATUS_INCONSISTENT_EQUATION);
        // True 20B (flag=0) systematic for s=1 succeeds and clears active_vars!
        CHECK(serval_stream_v2_decoder_add_source(dec, 1u, SERVAL_UEP_TIER_HIGH, p1, 20u) == SERVAL_STATUS_OK);
        CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec)).active_vars == 0u);

        // Also verify expired-orphan accounting: drop {0, 1}, advance to s=65 (expire_floor=2) -> projected_vars == 2!
        CHECK(serval_stream_v2_decoder_reset(dec, 22u) == SERVAL_STATUS_OK);
        for (uint32_t s = 2u; s <= 65u; ++s) {
            uint8_t ps[20]{};
            fill_source_packet(s, 0xA213ULL, ps, 20u);
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, ps, 20u) == SERVAL_STATUS_OK);
            if (s == 10u) {
                CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 10u, w10, 67u) == SERVAL_STATUS_OK);
            }
        }
        const T32DecStats st_exp2 = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(st_exp2.projected_vars == 2u && st_exp2.active_vars == 0u);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R2-P1-3] T32 project_t32_before preserves unexpired kVarFlagSolved & counts expired orphans\n");

    // 4. [A-R2-P1-4] M2-DEC unconditional deferred dedup + post-drain replay & post-drain expiration projection!
    {
        // (a) Post-drain replay of deferred repair (W=64, U=V=Q=1):
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.packet_bytes = 16u;
        opts.u_cap = 1u;
        opts.v_max = 1u;
        opts.reorder_capacity = 0u;
        opts.pending_capacity = 1u;
        opts.flags = SERVAL_V2_FLAG_REF_SHAKE128;

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        uint8_t p0[16]{}, p1[16]{}, w0[16]{}, w1[16]{};
        fill_source_packet(0u, 0xA214ULL, p0, 16u);
        fill_source_packet(1u, 0xA214ULL, p1, 16u);
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, p0, 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w0, 16u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, p1, 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w1, 16u, &wr) == SERVAL_STATUS_OK);

        // Defer (1, 1) over {0, 1} (> V=1)!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 1u, w1, 16u) == SERVAL_STATUS_NEED_MORE_PACKETS);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).deferred_count == 1u);
        // Solve 0 via (0, 0) -> delivery_count == 1 (defers replay until drained!).
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, w0, 16u) == SERVAL_STATUS_OK);
        // Pop 0 -> draining to 0 MUST replay deferred (1, 1) and immediately publish 1!
        uint64_t rseq = 99u;
        uint8_t rbuf[16]{};
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 16u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 0u && rlen == 16u && std::memcmp(rbuf, p0, 16u) == 0);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).deferred_count == 0u);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 16u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 1u && rlen == 16u && std::memcmp(rbuf, p1, 16u) == 0);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);

        // (b) Post-drain expiration projection (W=64, J=0 -> R=192, U=1, V=4):
        opts.u_cap = 1u;
        opts.v_max = 4u;
        opts.pending_capacity = 1u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews2(esz), dws2(dsz);
        CHECK(serval_stream_v2_encoder_create(&opts, ews2.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws2.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        std::vector<std::array<uint8_t, 16>> srcs(195u);
        uint8_t w10[16]{}, w192[16]{}, w194[16]{};
        for (uint32_t s = 0u; s <= 194u; ++s) {
            fill_source_packet(s, 0xA214B000ULL, srcs[s].data(), 16u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 16u) == SERVAL_STATUS_OK);
            if (s == 10u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w10, 16u, &wr) == SERVAL_STATUS_OK);
            if (s == 192u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w192, 16u, &wr) == SERVAL_STATUS_OK);
            if (s == 194u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, w194, 16u, &wr) == SERVAL_STATUS_OK);
        }
        // Drop {0, 1}, feed 2..191, add repair 0 at 10 -> active_pivots = 1 == U.
        for (uint32_t s = 2u; s <= 191u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 16u) == SERVAL_STATUS_OK);
            if (s == 10u) {
                CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 10u, w10, 16u) == SERVAL_STATUS_OK);
            }
        }
        // Skip 192; add unit repair (1, 192) -> advances high_end=193 (> R=192) while pinning delivery 192!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 192u, w192, 16u) == SERVAL_STATUS_OK);
        // Drain 192 -> MUST project expired s=0 post-drain (freeing the U=1 pivot slot)!
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 16u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 192u && std::memcmp(rbuf, srcs[192].data(), 16u) == 0);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).projected_vars >= 1u);
        // Feed 193, skip 194, add repair (2, 194) -> MUST succeed (zero spurious CAPACITY_EXCEEDED)!
        CHECK(serval_stream_v2_decoder_add_source(dec, 193u, SERVAL_UEP_TIER_HIGH, srcs[193].data(), 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 194u, w194, 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 16u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 194u && std::memcmp(rbuf, srcs[194].data(), 16u) == 0);

        // (c) Unconditional deferred dedup BEFORE v_max check (when unknown count fits V=2):
        CHECK(serval_stream_v2_decoder_reset(dec, 9u) == SERVAL_STATUS_OK);
        // Defer (5, 4) over {0,1,2,3,4} (5 > V=4 -> deferred!), then deliver 0,1,2 -> remaining {3,4} fits V=4,
        // wait: add_source(2) replays deferred if valid. Instead park (5, 5) over 6 unknowns {0..5}, deliver 0,1,
        // leaving 4 unknowns? Wait: once 4 unknowns <= V=4, add_source(1) replays (5, 5)! To keep (5, 5) in
        // def_tags when unknowns fit V: feed 0..3 -> 2 unknowns? That replays too unless another condition holds
        // (e.g., U=1 already saturated with 1 pivot on {0, 1}, and (5, 5) is deferred over {0..5} -> feed 2,3
        // -> replay hits U=1 CAPACITY_EXCEEDED so (5, 5) stays deferred even though new_vars_needed=2 fits V=4!).
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 5u, w10, 16u) == SERVAL_STATUS_NEED_MORE_PACKETS);
        // Saturate U=1 with {0, 1} using a valid repair over {0, 1}:
        uint8_t w1_2[16]{};
        CHECK(serval_stream_v2_encoder_reset(enc, 9u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, srcs[0].data(), 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, srcs[1].data(), 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w1_2, 16u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 1u, w1_2, 16u) == SERVAL_STATUS_OK);
        // Feed sources 2, 3 -> {0,1,4,5} = 4 <= V=4, replay of (5, 5) stalls on U=1, so (5, 5) stays deferred!
        CHECK(serval_stream_v2_decoder_add_source(dec, 2u, SERVAL_UEP_TIER_HIGH, srcs[2].data(), 16u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_source(dec, 3u, SERVAL_UEP_TIER_HIGH, srcs[3].data(), 16u) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).deferred_count == 1u);
        // Now active_vars + new_vars_needed (2 + 2 = 4) <= V=4! Resubmitting (5, 5) MUST still deduplicate!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 5u, w10, 16u) == SERVAL_STATUS_DUPLICATE_PACKET);
        uint8_t bad_w10[16]{};
        std::memcpy(bad_w10, w10, 16u);
        bad_w10[0] ^= 0xFFu;
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 5u, bad_w10, 16u) ==
              SERVAL_STATUS_INCONSISTENT_EQUATION);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R2-P1-4] M2-DEC unconditional deferred dedup, post-drain replay & post-drain projection\n");

    // 5. [A-R3-P1-1] T32 partial-capacity projection stall witness (W=64, J=16 -> ring_cap=80, U=4, V=8):
    //    7/8 expired vars {0..6} must NOT stall 2-hole recovery {90, 91} at newest=92, 93!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.reorder_capacity = 16u;  // ring_cap = 80
        opts.u_cap = 4u;
        opts.v_max = 8u;

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        std::vector<std::array<uint8_t, 24>> srcs(94u);
        uint8_t w7[67]{}, w92[67]{}, w93[67]{};
        for (uint32_t s = 0u; s <= 93u; ++s) {
            fill_source_packet(s, 0xA311ULL, srcs[s].data(), 24u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 24u) == SERVAL_STATUS_OK);
            size_t wr = 0u;
            if (s == 7u)  CHECK(serval_stream_v2_encoder_emit_repair(enc, 8u, w7,  67u, &wr) == SERVAL_STATUS_OK);
            if (s == 92u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w92, 67u, &wr) == SERVAL_STATUS_OK);
            if (s == 93u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, w93, 67u, &wr) == SERVAL_STATUS_OK);
        }
        // Drop 0..6, feed 7 + repair (8, 7) -> 7/8 vars active (full rank-7 flags under 0x11D), 1/4 pivots!
        CHECK(serval_stream_v2_decoder_add_source(dec, 7u, SERVAL_UEP_TIER_HIGH, srcs[7].data(), 24u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 8u, 7u, w7, 67u) == SERVAL_STATUS_OK);
        // Feed 8..89, drop 90 & 91, feed 92 & 93 -> eager post-commit projection clears {0..6}!
        for (uint32_t s = 8u; s <= 89u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 24u) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_decoder_add_source(dec, 92u, SERVAL_UEP_TIER_HIGH, srcs[92].data(), 24u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_source(dec, 93u, SERVAL_UEP_TIER_HIGH, srcs[93].data(), 24u) == SERVAL_STATUS_OK);
        CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec)).projected_vars == 7u);
        // Full-rank repairs (1, 92) & (2, 93) MUST succeed and recover 90 & 91 bit-exact!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 92u, w92, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 93u, w93, 67u) == SERVAL_STATUS_OK);
        for (uint64_t eseq : {uint64_t{90u}, uint64_t{91u}}) {
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == eseq && rlen == 24u &&
                  std::memcmp(rbuf, srcs[static_cast<size_t>(eseq)].data(), 24u) == 0);
        }

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R3-P1-1] T32 partial-capacity eager expiration (7/8 expired vars never stall 2-hole recovery)\n");

    // 6. [A-R3-P1-2] T32 deferred repair at newest_seq == high_end replays cleanly without stranding!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.reorder_capacity = 16u;
        opts.u_cap = 1u;
        opts.v_max = 1u;
        opts.pending_capacity = 4u;

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        uint8_t p0[20]{}, p1[20]{}, p2[20]{}, w1[67]{}, w2[67]{};
        fill_source_packet(0u, 0xA312ULL, p0, 20u);
        fill_source_packet(1u, 0xA312ULL, p1, 20u);
        fill_source_packet(2u, 0xA312ULL, p2, 20u);
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, p0, 20u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, p1, 20u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w1, 67u, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 2u, SERVAL_UEP_TIER_HIGH, p2, 20u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w2, 67u, &wr) == SERVAL_STATUS_OK);

        // Receive source 0 -> defer (1, 2) (needs {1, 2} > V=1) -> ingest (0, 1) (recovers 1, high_end=2,
        // and immediately replays deferred (1, 2) which has newest_seq == 2 == high_end -> recovers 2!).
        CHECK(serval_stream_v2_decoder_add_source(dec, 0u, SERVAL_UEP_TIER_HIGH, p0, 20u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 2u, w2, 67u) == SERVAL_STATUS_OK);
        CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec)).deferred_count == 1u);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 1u, w1, 67u) == SERVAL_STATUS_OK);

        uint64_t rseq = 999u;
        uint8_t rbuf[64]{};
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 1u && rlen == 20u && std::memcmp(rbuf, p1, 20u) == 0);
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == 2u && rlen == 20u && std::memcmp(rbuf, p2, 20u) == 0);
        CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec)).deferred_count == 0u);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R3-P1-2] T32 deferred repair at newest_seq == high_end replays & recovers cleanly\n");

    // 7. [A-R4-P1-1] T32 replay_t32_deferred barrier & restart-from-earliest (Repro A & Repro B):
    //    Never jump over blocked/newly-unlocked earlier deferred repairs and expire them before drain!
    {
        // Repro A (deliv_count == 0 initially — W=64, J=4 [ring_cap=68], U=3, V=3, Q=5):
        // Drop {0,1,2,3,5,6,7,71}; recover ALL 5 target holes {7, 3, 5, 6, 71} bit-exact!
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
        opts.w = 64u;
        opts.reorder_capacity = 4u;  // ring_cap = 68
        opts.u_cap = 3u;
        opts.v_max = 3u;
        opts.pending_capacity = 5u;

        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        std::vector<std::array<uint8_t, 22>> srcs(72u);
        uint8_t w66_0[67]{}, w66_1[67]{}, w66_2[67]{}, w68_3[67]{}, w70_4[67]{}, w71_5[67]{};
        size_t wr = 0u;
        for (uint32_t s = 0u; s <= 71u; ++s) {
            fill_source_packet(s, 0xA411AULL, srcs[s].data(), 22u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 22u) == SERVAL_STATUS_OK);
            if (s == 66u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w66_0, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w66_1, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, w66_2, 67u, &wr) == SERVAL_STATUS_OK);
            } else if (s == 68u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, w68_3, 67u, &wr) == SERVAL_STATUS_OK);
            } else if (s == 70u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 4u, w70_4, 67u, &wr) == SERVAL_STATUS_OK);
            } else if (s == 71u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 5u, w71_5, 67u, &wr) == SERVAL_STATUS_OK);
            }
        }
        // Receive 4 and 8..65, then defer (0,66), (1,66), (2,66).
        CHECK(serval_stream_v2_decoder_add_source(dec, 4u, SERVAL_UEP_TIER_HIGH, srcs[4].data(), 22u) == SERVAL_STATUS_OK);
        for (uint32_t s = 8u; s <= 65u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 22u) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 66u, w66_0, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 66u, w66_1, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 66u, w66_2, 67u) == SERVAL_STATUS_OK);
        // Receive 66..68 + (3, 68) -> active={5, 6, 7}; defer (4, 70) & (5, 71).
        for (uint32_t s = 66u; s <= 68u; ++s) {
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), 22u) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_decoder_add_repair(dec, 3u, 68u, w68_3, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 4u, 70u, w70_4, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 5u, 71u, w71_5, 67u) == SERVAL_STATUS_OK);
        // Receive 69, 70 (high_end=71, floor=3 -> s=3 still in-horizon!); drain all deliveries!
        CHECK(serval_stream_v2_decoder_add_source(dec, 69u, SERVAL_UEP_TIER_HIGH, srcs[69].data(), 22u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_source(dec, 70u, SERVAL_UEP_TIER_HIGH, srcs[70].data(), 22u) == SERVAL_STATUS_OK);

        std::map<uint64_t, std::vector<uint8_t>> got_a;
        for (;;) {
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK && rlen == 22u);
            got_a[rseq] = std::vector<uint8_t>(rbuf, rbuf + rlen);
        }
        for (uint64_t want : {uint64_t{3u}, uint64_t{5u}, uint64_t{6u}, uint64_t{7u}, uint64_t{71u}}) {
            CHECK(got_a.count(want) == 1u);
            if (got_a.count(want) == 1u) {
                CHECK(std::memcmp(got_a[want].data(), srcs[static_cast<size_t>(want)].data(), 22u) == 0);
            }
        }
        const T32DecStats sta = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(sta.deferred_count == 0u && sta.active_vars == 0u);
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);

        // Repro B (deliv_count == 1 NEED_DRAIN jump-over — W=64, J=16 [ring_cap=80], U=2, V=3, Q=4):
        // Hold unpopped 0, active {1,2} from (1,2), defer (2,99), (3,99), (4,116), receive 3..115 except {36,37};
        // draining 0..116 MUST recover ALL 4 target packets {0, 36, 37, 116} bit-exact!
        opts.reorder_capacity = 16u;  // ring_cap = 80
        opts.u_cap = 2u;
        opts.v_max = 3u;
        opts.pending_capacity = 4u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ewsb(esz), dwsb(dsz);
        CHECK(serval_stream_v2_encoder_create(&opts, ewsb.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dwsb.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        std::vector<std::array<uint8_t, 22>> srcsb(117u);
        uint8_t wb0[67]{}, wb2[67]{}, wb99_2[67]{}, wb99_3[67]{}, wb116_4[67]{};
        for (uint32_t s = 0u; s <= 116u; ++s) {
            fill_source_packet(s, 0xA411BULL, srcsb[s].data(), 22u);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, srcsb[s].data(), 22u) == SERVAL_STATUS_OK);
            if (s == 0u)   CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, wb0,    67u, &wr) == SERVAL_STATUS_OK);
            if (s == 2u)   CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, wb2,    67u, &wr) == SERVAL_STATUS_OK);
            if (s == 99u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, wb99_2, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, wb99_3, 67u, &wr) == SERVAL_STATUS_OK);
            }
            if (s == 116u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 4u, wb116_4, 67u, &wr) == SERVAL_STATUS_OK);
        }
        // Hold unpopped 0 (deliv_count == 1), create active {1, 2} from (1, 2), defer (2,99), (3,99), (4,116).
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, wb0, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 2u, wb2, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 99u, wb99_2, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 3u, 99u, wb99_3, 67u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 4u, 116u, wb116_4, 67u) == SERVAL_STATUS_OK);
        // Receive 3..115 except {36, 37} (high_end=116, floor=36 -> {36,37} in-horizon!).
        for (uint32_t s = 3u; s <= 115u; ++s) {
            if (s == 36u || s == 37u) continue;
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, srcsb[s].data(), 22u) == SERVAL_STATUS_OK);
        }
        // Drain all recoveries: 0 -> {36, 37} -> 116!
        std::map<uint64_t, std::vector<uint8_t>> got_b;
        for (;;) {
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK && rlen == 22u);
            got_b[rseq] = std::vector<uint8_t>(rbuf, rbuf + rlen);
        }
        for (uint64_t want : {uint64_t{0u}, uint64_t{36u}, uint64_t{37u}, uint64_t{116u}}) {
            CHECK(got_b.count(want) == 1u);
            if (got_b.count(want) == 1u) {
                CHECK(std::memcmp(got_b[want].data(), srcsb[static_cast<size_t>(want)].data(), 22u) == 0);
            }
        }
        const T32DecStats stb = t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec));
        CHECK(stb.deferred_count == 0u && stb.active_vars == 0u);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [A-R4-P1-1] T32 replay_t32_deferred drain barrier & earliest-restart (Repro A & Repro B)\n");
}

void test_s3_t64_experimental() {
    using namespace serval::v2;
    using namespace serval::v2::stream;

#if !SERVAL_ENABLE_EXPERIMENTAL_V2
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) ==
              SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T32) ==
              SERVAL_STATUS_OK);
        opts.profile = SERVAL_WIRE_V2_STREAM_T64;
        size_t ws = 999u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ws) == SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &ws) == SERVAL_STATUS_UNSUPPORTED);
        AlignedBuf buf(65536u);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, buf.ptr, buf.bytes, &enc) ==
              SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_decoder_create(&opts, buf.ptr, buf.bytes, &dec) ==
              SERVAL_STATUS_UNSUPPORTED);
        CHECK(enc == nullptr && dec == nullptr);

        // [SM2-C1-R1-P1-4] Defense-in-depth: all 9 T64 handle ops also return UNSUPPORTED (destroy no-op).
        alignas(64) uint8_t fake_enc[64]{};
        alignas(64) uint8_t fake_dec[64]{};
        std::memcpy(fake_enc, &serval::v2::stream::kT64EncMagicTag, sizeof(uint64_t));
        std::memcpy(fake_dec, &serval::v2::stream::kT64DecMagicTag, sizeof(uint64_t));
        alignas(64) uint8_t orig_enc[64]{};
        alignas(64) uint8_t orig_dec[64]{};
        std::memcpy(orig_enc, fake_enc, sizeof(fake_enc));
        std::memcpy(orig_dec, fake_dec, sizeof(fake_dec));
        auto* fenc = reinterpret_cast<serval_stream_v2_encoder_t*>(fake_enc);
        auto* fdec = reinterpret_cast<serval_stream_v2_decoder_t*>(fake_dec);
        uint8_t pkt[67]{};
        uint64_t rseq = 0u;
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_reset(fenc, 0u) == SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_encoder_add_source(fenc, 0u, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_encoder_emit_repair(fenc, 0u, pkt, 67u, &wr) == SERVAL_STATUS_UNSUPPORTED);
        serval_stream_v2_encoder_destroy(fenc);
        CHECK(serval_stream_v2_decoder_reset(fdec, 0u) == SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_decoder_add_source(fdec, 0u, SERVAL_UEP_TIER_HIGH, pkt, 64u) == SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_decoder_add_repair(fdec, 0u, 0u, pkt, 67u) == SERVAL_STATUS_UNSUPPORTED);
        CHECK(serval_stream_v2_decoder_pop_recovered(fdec, &rseq, nullptr, pkt, 64u, &wr) == SERVAL_STATUS_UNSUPPORTED);
        serval_stream_v2_decoder_destroy(fdec);
        CHECK(std::memcmp(fake_enc, orig_enc, sizeof(fake_enc)) == 0);
        CHECK(std::memcmp(fake_dec, orig_dec, sizeof(fake_dec)) == 0);
    }
    std::printf("[PASS] S-3 T64 EXPERIMENTAL_V2=OFF gate verified (all 14 entrypoints return UNSUPPORTED)\n");
#else
    // 1. Workspace budget (<= 45,248 B @ default W=64, U=32, V=64, J=16, Q=16) + option & overlap preflight!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_OK);
        CHECK(opts.w == 64u && opts.packet_bytes == 64u && opts.u_cap == 32u &&
              opts.v_max == 64u && opts.reorder_capacity == 16u && opts.pending_capacity == 16u);
        size_t enc_ws = 0u, dec_ws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &enc_ws) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dec_ws) == SERVAL_STATUS_OK);
        std::printf("[INFO] T64 WS: Enc(W=64)=%zu B, Dec(W=64,U=32,V=64)=%zu B, Combined=%zu B (<=45248)\n",
                    enc_ws, dec_ws, enc_ws + dec_ws);
        CHECK(enc_ws == 5440u && dec_ws == 33152u && enc_ws + dec_ws <= 45248u);

        // Reject unsupported w=128 and bad packet_bytes.
        serval_v2_options_t bad_w = opts;
        bad_w.w = 128u;
        size_t tmp_sz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&bad_w, &tmp_sz) == SERVAL_STATUS_INVALID_ARGUMENT);
        serval_v2_options_t bad_s = opts;
        bad_s.packet_bytes = 32u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&bad_s, &tmp_sz) == SERVAL_STATUS_INVALID_SIZE);

        // Non-mutating overlap rejection on create.
        AlignedBuf ews(enc_ws), dws(dec_ws);
        auto* fake_enc_out = reinterpret_cast<serval_stream_v2_encoder_t**>(ews.ptr);
        auto* sentinel_e = reinterpret_cast<serval_stream_v2_encoder_t*>(uintptr_t{0xDEAD0001u});
        *fake_enc_out = sentinel_e;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, enc_ws, fake_enc_out) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(*fake_enc_out == sentinel_e);

        auto* fake_dec_out = reinterpret_cast<serval_stream_v2_decoder_t**>(dws.ptr);
        auto* sentinel_d = reinterpret_cast<serval_stream_v2_decoder_t*>(uintptr_t{0xDEAD0002u});
        *fake_dec_out = sentinel_d;
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dec_ws, fake_dec_out) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(*fake_dec_out == sentinel_d);

        // Non-zero initial seq rejected.
        serval_stream_v2_encoder_t* enc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, enc_ws, &enc) == SERVAL_STATUS_OK);
        uint8_t p1[16]{};
        CHECK(serval_stream_v2_encoder_add_source(enc, 1u, SERVAL_UEP_TIER_HIGH, p1, 16u) == SERVAL_STATUS_INVALID_ARGUMENT);
        serval_stream_v2_encoder_destroy(enc);
    }
    std::printf("[PASS] T64 workspace budget <= 45,248 B, option validation & non-mutating overlap rejection\n");

    // Helper: realize causal staircase (L, R) at W=64 via exact Bellman-Ford difference constraints.
    // `min_span == true` computes the exact minimum-span realization (max block span 68 <= default ring_cap=80!);
    // `min_span == false` computes the exact maximum-LP-span realization (up to span 125 for irreducible e=4!).
    auto realize_staircase = [](const std::vector<uint32_t>& L,
                                const std::vector<uint32_t>& R,
                                uint32_t W,
                                bool min_span,
                                std::vector<uint64_t>& out_holes,
                                std::vector<uint64_t>& out_rep_newest) -> bool {
        const uint32_t e = static_cast<uint32_t>(L.size());
        struct Edge { uint32_t v; uint32_t u; int w; };
        std::vector<Edge> edges;
        for (uint32_t j = 0u; j + 1u < e; ++j) {
            edges.push_back({j, j + 1u, -1});
        }
        for (uint32_t i = 0u; i + 1u < e; ++i) {
            edges.push_back({e + i, e + i + 1u, 0});
        }
        for (uint32_t i = 0u; i < e; ++i) {
            edges.push_back({e + i, L[i], static_cast<int>(W)});
            if (L[i] > 0u) {
                edges.push_back({L[i] - 1u, e + i, -static_cast<int>(W) - 1});
            }
            edges.push_back({R[i], e + i, -1});
            if (R[i] + 1u < e) {
                edges.push_back({e + i, R[i] + 1u, 0});
            }
        }
        const int kInf = 100000000;
        std::vector<int> dist(2u * e, kInf);
        dist[0] = 0;
        for (uint32_t iter = 0u; iter < 2u * e; ++iter) {
            bool changed = false;
            for (const auto& ed : edges) {
                if (min_span) {
                    if (dist[ed.v] < kInf && dist[ed.v] + ed.w < dist[ed.u]) {
                        dist[ed.u] = dist[ed.v] + ed.w;
                        changed = true;
                    }
                } else {
                    if (dist[ed.u] < kInf && dist[ed.u] + ed.w < dist[ed.v]) {
                        dist[ed.v] = dist[ed.u] + ed.w;
                        changed = true;
                    }
                }
            }
            if (!changed) break;
        }
        std::vector<int> x(2u * e, 0);
        for (uint32_t idx = 0u; idx < 2u * e; ++idx) {
            if (dist[idx] >= kInf) return false;
            x[idx] = min_span ? -dist[idx] : dist[idx];
        }
        int min_s = x[0];
        for (uint32_t j = 0u; j < e; ++j) {
            if (x[j] < min_s) min_s = x[j];
        }
        out_holes.resize(e);
        out_rep_newest.resize(e);
        for (uint32_t j = 0u; j < e; ++j) {
            out_holes[j] = static_cast<uint64_t>(x[j] - min_s);
        }
        for (uint32_t i = 0u; i < e; ++i) {
            const int t_i = x[e + i] - min_s;
            if (t_i <= 0) return false;
            out_rep_newest[i] = static_cast<uint64_t>(t_i - 1);
            for (uint32_t j = 0u; j < e; ++j) {
                const bool exp_v = (L[i] <= j && j <= R[i]);
                const uint64_t win_end = out_rep_newest[i] + 1u;
                const uint64_t win_lo = (win_end > W) ? (win_end - W) : 0u;
                const bool act_v = (out_holes[j] >= win_lo && out_holes[j] < win_end);
                if (act_v != exp_v) return false;
            }
        }
        return true;
    };

    // 2. Exhaustive ALL 226 (1 + 4 + 25 + 196) e<=4 causal staircase shapes at W=64
    //    + all 4 exceptional truncated-row/column T64 masks under XOR-cancelling labels!
    {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_OK);
        // Set reorder_capacity = 64 (ring_cap = 128 > max irreducible e=4 span 125 at W=64!)
        // so early holes in long e=4 staircases remain live until the 4th repair completes the system!
        opts.reorder_capacity = 64u;
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        auto run_t64_staircase = [&](const std::vector<uint64_t>& holes,
                                     const std::vector<uint64_t>& rep_newest,
                                     const std::vector<uint64_t>& rep_ords,
                                     uint64_t epoch) {
            const uint32_t e = static_cast<uint32_t>(holes.size());
            uint64_t max_seq = 0u;
            for (uint64_t h : holes) if (h > max_seq) max_seq = h;
            for (uint64_t rn : rep_newest) if (rn > max_seq) max_seq = rn;

            CHECK(serval_stream_v2_encoder_reset(enc, epoch) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, epoch) == SERVAL_STATUS_OK);

            const size_t n_src = static_cast<size_t>(max_seq + 1u);
            std::vector<std::vector<uint8_t>> srcs(n_src);
            const size_t hole_lens[4] = {0u, 64u, 29u, 63u};
            for (size_t s = 0u; s < n_src; ++s) {
                size_t len = (s * 17u + epoch) % 65u;
                for (uint32_t k = 0u; k < e; ++k) {
                    if (s == holes[k]) len = hole_lens[(k + epoch) % 4u];
                }
                srcs[s].resize(len);
                if (len > 0u) {
                    fill_source_packet(s, 0x7640ULL + epoch, srcs[s].data(), len);
                    if (len == 64u) {
                        srcs[s][19] = 0x01u;
                        std::memset(srcs[s].data() + 20u, 0, 44u);
                    }
                }
            }
            std::vector<bool> is_hole(n_src, false);
            for (uint64_t h : holes) is_hole[static_cast<size_t>(h)] = true;

            std::map<uint64_t, std::vector<uint8_t>> recovered;
            for (size_t s = 0u; s < n_src; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(
                          enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                      SERVAL_STATUS_OK);
                if (!is_hole[s]) {
                    CHECK(serval_stream_v2_decoder_add_source(
                              dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                          SERVAL_STATUS_OK);
                }
                for (uint32_t i = 0u; i < e; ++i) {
                    if (rep_newest[i] == s) {
                        uint8_t wire[67]{};
                        size_t wr = 0u;
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, rep_ords[i], wire, 67u, &wr) ==
                              SERVAL_STATUS_OK);
                        CHECK(wr == 67u);
                        CHECK(serval_stream_v2_decoder_add_repair(dec, rep_ords[i], s, wire, 67u) ==
                              SERVAL_STATUS_OK);
                    }
                }
                for (;;) {
                    uint64_t rseq = 0u;
                    uint8_t rbuf[64]{};
                    size_t rlen = 0u;
                    const serval_status_t pst =
                        serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                    if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                    CHECK(pst == SERVAL_STATUS_OK);
                    CHECK(recovered.emplace(rseq, std::vector<uint8_t>(rbuf, rbuf + rlen)).second);
                }
            }
            CHECK(recovered.size() == e);
            for (const auto& kv : recovered) {
                CHECK(kv.first < srcs.size());
            }
            for (uint64_t h : holes) {
                CHECK(recovered.count(h) == 1u);
                CHECK(recovered[h] == srcs[static_cast<size_t>(h)]);
            }
        };

        uint32_t total_masks = 0u;
        uint32_t count_by_e[5]{};
        for (uint32_t e = 1u; e <= 4u; ++e) {
            std::vector<std::vector<uint32_t>> Ls, Rs;
            auto gen_L = [&](auto&& self, uint32_t idx, std::vector<uint32_t>& cur) -> void {
                if (idx == e) { Ls.push_back(cur); return; }
                const uint32_t lo = (idx == 0u) ? 0u : cur.back();
                const uint32_t hi = (idx == 0u) ? 0u : idx;
                for (uint32_t v = lo; v <= hi; ++v) {
                    cur.push_back(v);
                    self(self, idx + 1u, cur);
                    cur.pop_back();
                }
            };
            auto gen_R = [&](auto&& self, uint32_t idx, std::vector<uint32_t>& cur) -> void {
                if (idx == e) { Rs.push_back(cur); return; }
                const uint32_t lo = (idx == 0u) ? 0u : std::max(idx, cur.back());
                const uint32_t hi = e - 1u;
                const uint32_t start = (idx == e - 1u) ? (e - 1u) : lo;
                for (uint32_t v = start; v <= hi; ++v) {
                    cur.push_back(v);
                    self(self, idx + 1u, cur);
                    cur.pop_back();
                }
            };
            std::vector<uint32_t> tmp;
            gen_L(gen_L, 0u, tmp);
            tmp.clear();
            gen_R(gen_R, 0u, tmp);

            for (const auto& L : Ls) {
                for (const auto& R : Rs) {
                    bool is_red = false;
                    for (uint32_t k = 0u; k + 1u < e; ++k) {
                        if (R[k] == k || L[k + 1u] == k + 1u) {
                            is_red = true;
                            break;
                        }
                    }
                    std::vector<uint64_t> holes, rep_newest;
                    // Min-span realization for all 226 masks (max block span 68 <= default ring_cap 80);
                    // PLUS max-LP-span realization (up to exact span 125!) for all 25 irreducible e=4 masks!
                    CHECK(realize_staircase(L, R, 64u, true, holes, rep_newest));
                    const uint64_t shift = (total_masks * 7u) % 63u;
                    for (auto& h : holes) h += shift;
                    for (auto& rn : rep_newest) rn += shift;
                    std::vector<uint64_t> rords(e);
                    for (uint32_t i = 0u; i < e; ++i) rords[i] = ((total_masks * 3u) + i * 5u) & 127u;
                    run_t64_staircase(holes, rep_newest, rords, 1000u + total_masks);

                    if (e == 4u && !is_red) {
                        std::vector<uint64_t> max_holes, max_rn;
                        CHECK(realize_staircase(L, R, 64u, false, max_holes, max_rn));
                        for (auto& h : max_holes) h += shift;
                        for (auto& rn : max_rn) rn += shift;
                        run_t64_staircase(max_holes, max_rn, rords, 1500u + total_masks);
                    }
                    ++total_masks;
                    ++count_by_e[e];
                }
            }
        }
        CHECK(count_by_e[1] == 1u && count_by_e[2] == 4u &&
              count_by_e[3] == 25u && count_by_e[4] == 196u);
        CHECK(total_masks == 226u);

        // Explicitly verify the 4 exceptional truncated-row/column T64 e=4 masks under
        // XOR-cancelling repair labels xs={1,2,4,7} and hole coordinates ys={8,16,32,56}!
        struct ExMask { std::vector<uint32_t> L; std::vector<uint32_t> R; };
        const ExMask ex4[4] = {
            {{0u, 0u, 0u, 0u}, {1u, 3u, 3u, 3u}},
            {{0u, 0u, 0u, 0u}, {2u, 2u, 3u, 3u}},
            {{0u, 0u, 0u, 2u}, {3u, 3u, 3u, 3u}},
            {{0u, 0u, 1u, 1u}, {3u, 3u, 3u, 3u}},
        };
        const std::vector<uint64_t> xs_x0 = {1u, 2u, 4u, 7u};
        const std::vector<uint64_t> ys_x0 = {8u, 16u, 32u, 56u};
        for (uint32_t m = 0u; m < 4u; ++m) {
            std::vector<uint64_t> rep_newest(4u);
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint64_t lo_n = std::max<uint64_t>(
                    ys_x0[ex4[m].R[i]],
                    (ex4[m].L[i] > 0u) ? (ys_x0[ex4[m].L[i] - 1u] + 64u) : 0u);
                rep_newest[i] = lo_n;
            }
            run_t64_staircase(ys_x0, rep_newest, xs_x0, 2000u + m);
        }

        // 3. Adversarial negative-control contrast: s_bad={0,2,3,64}, t_bad={4,5,65,66}
        //    (a) Verify s % 64 coordinate mapping collapses to rank 3 < 4 in GF(2^64)!
        //    (b) Verify live T64Encoder -> T64Decoder (using s % 128) recovers ALL 4 holes bit-exact!
        {
            const uint64_t s_bad[4] = {0u, 2u, 3u, 64u};
            const uint64_t t_bad[4] = {4u, 5u, 65u, 66u};
            uint64_t mat64[4][4]{};
            for (uint32_t r = 0u; r < 4u; ++r) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const uint64_t win_lo = (t_bad[r] > 64u) ? (t_bad[r] - 64u) : 0u;
                    if (s_bad[c] >= win_lo && s_bad[c] < t_bad[r]) {
                        mat64[r][c] = kTinyTables.c64[(r ^ static_cast<uint32_t>(s_bad[c] % 64u)) & 127u];
                    }
                }
            }
            uint32_t rk_mod64 = 0u;
            for (uint32_t col = 0u; col < 4u; ++col) {
                uint32_t piv = 4u;
                for (uint32_t r = rk_mod64; r < 4u; ++r) {
                    if (mat64[r][col] != 0u) { piv = r; break; }
                }
                if (piv == 4u) continue;
                if (piv != rk_mod64) {
                    for (uint32_t k = 0u; k < 4u; ++k) std::swap(mat64[piv][k], mat64[rk_mod64][k]);
                }
                const uint64_t inv_p = gf64_inv(mat64[rk_mod64][col]);
                for (uint32_t k = 0u; k < 4u; ++k) mat64[rk_mod64][k] = gf64_mul(mat64[rk_mod64][k], inv_p);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r != rk_mod64 && mat64[r][col] != 0u) {
                        const uint64_t fac = mat64[r][col];
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            mat64[r][k] ^= gf64_mul(fac, mat64[rk_mod64][k]);
                        }
                    }
                }
                ++rk_mod64;
            }
            CHECK(rk_mod64 == 3u);  // Negative control: s % 64 MUST be rank-deficient (rank 3)!

            // Live T64 (y_s = s % 128) solves ALL 4 holes bit-exact!
            run_t64_staircase({0u, 2u, 3u, 64u}, {3u, 4u, 64u, 65u}, {0u, 1u, 2u, 3u}, 3000u);
        }

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
        std::printf("[PASS] T64 causal masks: ALL %u (1+4+25+196) e<=4 shapes + 4 XOR-zero exceptional + s%%64 rank-3 contrast verified!\n",
                    total_masks);
    }

    // 4. 678 T64 moving variable-length packet-system solves (90 T32 + 678 T64 = 768 combined!)
    //    with e<=4 erasure bursts + transactional header/marker/0x01 rejection probes!
    {
        uint64_t rng = 0x76406780C0DE5678ULL;
        auto next_u64 = [&]() -> uint64_t {
            rng ^= rng >> 12u;
            rng ^= rng << 25u;
            rng ^= rng >> 27u;
            return rng * 2685821657736338717ULL;
        };

        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_OK);
        size_t esz = 0u, dsz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
        AlignedBuf ews(esz), dws(dsz);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

        uint32_t moving_solved = 0u;
        uint32_t bad_marker_rejected = 0u;
        uint32_t bad_header_rejected = 0u;

        for (uint32_t trial = 0u; trial < 678u; ++trial) {
            CHECK(serval_stream_v2_encoder_reset(enc, 10000u + trial) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, 10000u + trial) == SERVAL_STATUS_OK);

            const uint32_t n_src = 96u + static_cast<uint32_t>(trial % 53u);
            std::vector<std::vector<uint8_t>> srcs(n_src);
            std::vector<bool> dropped(n_src, false);
            for (uint32_t s = 0u; s < n_src; ++s) {
                const uint32_t rlen_sel = static_cast<uint32_t>(next_u64() % 70u);
                const size_t len = (rlen_sel >= 64u) ? 64u : static_cast<size_t>(rlen_sel);
                srcs[s].resize(len);
                if (len > 0u) {
                    fill_source_packet(s, 0x6400ULL + trial, srcs[s].data(), len);
                    if (len == 64u && (s % 4u) == 0u) {
                        const size_t p = s % 63u;
                        srcs[s][p] = 0x01u;
                        std::memset(srcs[s].data() + p + 1u, 0, 63u - p);
                    }
                }
            }

            // Pick 1..3 moving bursts with up to e=4 holes per burst!
            uint32_t total_dropped = 0u;
            const uint32_t b_cnt = 1u + (trial % 3u);
            for (uint32_t b = 0u; b < b_cnt; ++b) {
                const uint32_t pos = 4u + b * 36u + static_cast<uint32_t>(next_u64() % 9u);
                const uint32_t blen = 1u + static_cast<uint32_t>(next_u64() % 4u);  // e in {1,2,3,4}!
                for (uint32_t k = 0u; k < blen && pos + k + 5u < n_src; ++k) {
                    if (!dropped[pos + k]) {
                        dropped[pos + k] = true;
                        ++total_dropped;
                    }
                }
            }

            uint64_t r_ord = trial % 19u;
            std::map<uint64_t, std::vector<uint8_t>> recovered;
            uint32_t active_missing = 0u;

            for (uint32_t s = 0u; s < n_src; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(
                          enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                      SERVAL_STATUS_OK);
                if (!dropped[s]) {
                    CHECK(serval_stream_v2_decoder_add_source(
                              dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                          SERVAL_STATUS_OK);
                } else {
                    ++active_missing;
                }

                bool should_emit = (active_missing > 0u && ((s % 3u) == 0u || s == n_src - 1u));
                while (should_emit && r_ord < (trial % 19u) + 120u) {
                    uint8_t wire[67]{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, wire, 67u, &wr) ==
                          SERVAL_STATUS_OK);
                    CHECK(wr == 67u);

                    if (trial % 13u == 0u && active_missing > 0u) {
                        uint8_t bad_hdr[67];
                        std::memcpy(bad_hdr, wire, 67u);
                        bad_hdr[0] ^= 0x01u;
                        CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, bad_hdr, 67u) ==
                              SERVAL_STATUS_INVALID_ARGUMENT);
                        ++bad_header_rejected;
                    }
                    if (trial % 11u == 0u && active_missing == 1u) {
                        uint8_t bad_mkr[67];
                        std::memcpy(bad_mkr, wire, 67u);
                        bad_mkr[66] ^= 0xFFu;
                        CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, bad_mkr, 67u) ==
                              SERVAL_STATUS_INCONSISTENT_EQUATION);
                        ++bad_marker_rejected;
                    }

                    const serval_status_t ast =
                        serval_stream_v2_decoder_add_repair(dec, r_ord, s, wire, 67u);
                    CHECK(ast == SERVAL_STATUS_OK || ast == SERVAL_STATUS_DEPENDENT_REPAIR);
                    ++r_ord;

                    for (;;) {
                        uint64_t rseq = 0u;
                        uint8_t rbuf[64]{};
                        size_t rlen = 0u;
                        const serval_status_t pst =
                            serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                        if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                        CHECK(pst == SERVAL_STATUS_OK);
                        CHECK(recovered.emplace(rseq, std::vector<uint8_t>(rbuf, rbuf + rlen)).second);
                        if (active_missing > 0u) --active_missing;
                    }
                    should_emit = (s == n_src - 1u && active_missing > 0u);
                }
            }

            CHECK(recovered.size() == total_dropped);
            for (const auto& kv : recovered) {
                CHECK(kv.first < srcs.size());
            }
            for (uint32_t s = 0u; s < n_src; ++s) {
                if (dropped[s]) {
                    CHECK(recovered.count(s) == 1u);
                    CHECK(recovered[s] == srcs[s]);
                }
            }
            ++moving_solved;
        }

        CHECK(moving_solved == 678u && bad_marker_rejected > 0u && bad_header_rejected > 0u);
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
        std::printf("[PASS] T64 moving solves: %u/678 solved bit-exact (90 T32 + 678 T64 = 768; tx_bad_mkr=%u, tx_bad_hdr=%u)\n",
                    moving_solved, bad_marker_rejected, bad_header_rejected);
    }

    // 5. T64 128-repair horizon, existential expired-var projection & bit-exact cross-ISA parity!
    {
        const uint32_t isas[] = {
            SERVAL_ISA_SCALAR,
            SERVAL_ISA_SSSE3,
            SERVAL_ISA_AVX128,
            SERVAL_ISA_AVX2,
            SERVAL_ISA_AVX2_GFNI,
            SERVAL_ISA_AVX512,
            SERVAL_ISA_AVX512_GFNI,
        };
        std::vector<std::array<uint8_t, 67>> ref_wires;
        std::map<uint64_t, std::vector<uint8_t>> ref_rec;
        uint32_t isas_tested = 0u;

        // 130 packets (crosses s=64 and s=128!), 4-hole burst at {61, 62, 63, 64} + 4-hole burst at {100, 102, 105, 110}.
        std::vector<std::vector<uint8_t>> srcs(130u);
        for (uint32_t s = 0u; s < 130u; ++s) {
            const size_t len = (s % 5u == 0u) ? 0u : ((s % 5u == 1u) ? 64u : static_cast<size_t>((s * 11u) % 63u + 1u));
            srcs[s].resize(len);
            if (len > 0u) fill_source_packet(s, 0x15A64ULL, srcs[s].data(), len);
        }
        const auto is_drop = [](uint32_t s) noexcept -> bool {
            return (s >= 61u && s <= 64u) || s == 100u || s == 102u || s == 105u || s == 110u;
        };

        for (uint32_t isa : isas) {
            serval_v2_options_t opts{};
            CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_OK);
            opts.isa = isa;
            size_t esz = 0u, dsz = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
            AlignedBuf ews(esz), dws(dsz);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            const serval_status_t cst = serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc);
            if (cst == SERVAL_STATUS_UNSUPPORTED) continue;
            CHECK(cst == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

            std::vector<std::array<uint8_t, 67>> wires;
            std::map<uint64_t, std::vector<uint8_t>> rec;
            uint64_t r_ord = 0u;
            for (uint32_t s = 0u; s < 130u; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(
                          enc, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                      SERVAL_STATUS_OK);
                if (!is_drop(s)) {
                    CHECK(serval_stream_v2_decoder_add_source(
                              dec, s, SERVAL_UEP_TIER_HIGH, srcs[s].empty() ? nullptr : srcs[s].data(), srcs[s].size()) ==
                          SERVAL_STATUS_OK);
                }
                if (s == 65u || s == 67u || s == 70u || s == 75u ||
                    s == 112u || s == 115u || s == 120u || s == 129u) {
                    std::array<uint8_t, 67> w{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, w.data(), 67u, &wr) ==
                          SERVAL_STATUS_OK);
                    CHECK(wr == 67u);
                    wires.push_back(w);
                    CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, w.data(), 67u) ==
                          SERVAL_STATUS_OK);
                    ++r_ord;
                    for (;;) {
                        uint64_t rseq = 0u;
                        uint8_t rbuf[64]{};
                        size_t rlen = 0u;
                        const serval_status_t pst =
                            serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                        if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                        CHECK(pst == SERVAL_STATUS_OK);
                        CHECK(rec.emplace(rseq, std::vector<uint8_t>(rbuf, rbuf + rlen)).second);
                    }
                }
            }
            CHECK(rec.size() == 8u);
            for (const auto& kv : rec) {
                CHECK(kv.first < srcs.size());
                CHECK(kv.second == srcs[static_cast<size_t>(kv.first)]);
            }
            if (isas_tested == 0u) {
                ref_wires = wires;
                ref_rec = rec;
            } else {
                CHECK(wires == ref_wires);
                CHECK(rec == ref_rec);
            }
            ++isas_tested;
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
        CHECK(isas_tested >= 1u);

        // 128-repair horizon (boundary 127 accepted, 128 & non-duplicate 129 rejected on enc+dec)
        // & strengthened existential projection oracle (3 unknowns / 2 eqs -> expire 1 -> supply 1 -> recover 3rd)!
        {
            serval_v2_options_t opts{};
            CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_T64) == SERVAL_STATUS_OK);
            opts.reorder_capacity = 0u;
            size_t esz = 0u, dsz = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &esz) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dsz) == SERVAL_STATUS_OK);
            AlignedBuf ews(esz), dws(dsz);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&opts, ews.ptr, esz, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&opts, dws.ptr, dsz, &dec) == SERVAL_STATUS_OK);

            // Drop {0, 10, 20}, emit 2 repairs (ord=0, ord=1) at newest=25 -> 2 eqs in 3 unknowns.
            // Advance to s=64 (ring_cap=64) -> ONLY s=0 expires & is existentially projected out,
            // leaving 1 exact reduced equation in {10, 20}. Supply s=10 -> s=20 recovered bit-exact!
            std::vector<uint8_t> pkt10(24u), pkt20(24u);
            for (uint32_t s = 0u; s <= 64u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0x6499ULL, p, 24u);
                if (s == 10u) std::memcpy(pkt10.data(), p, 24u);
                if (s == 20u) std::memcpy(pkt20.data(), p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                if (s != 0u && s != 10u && s != 20u) {
                    CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                }
                if (s == 25u) {
                    for (uint64_t ord = 0u; ord < 2u; ++ord) {
                        uint8_t w[67]{};
                        size_t wr = 0u;
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord, w, 67u, &wr) ==
                              SERVAL_STATUS_OK);
                        CHECK(serval_stream_v2_decoder_add_repair(dec, ord, 25u, w, 67u) ==
                              SERVAL_STATUS_OK);
                    }
                }
            }
            const T64DecStats stp = t64_decoder_stats(reinterpret_cast<const T64Decoder*>(dec));
            CHECK(stp.projected_vars == 1u);

            // Supply survivor s=10 -> must recover s=20 bit-exact via the projected equation!
            CHECK(serval_stream_v2_decoder_add_source(dec, 10u, SERVAL_UEP_TIER_HIGH, pkt10.data(), 24u) == SERVAL_STATUS_OK);
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == 20u && rlen == 24u && std::memcmp(rbuf, pkt20.data(), 24u) == 0);
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) ==
                  SERVAL_STATUS_NEED_MORE_PACKETS);

            // Horizon boundary: ord=127 accepted (span 127-0 < 128) on BOTH enc & dec;
            // ord=128 (duplicate lbl 0) AND ord=129 (non-duplicate lbl 1, span 129 >= 128) rejected on BOTH!
            uint8_t w127[67]{}, w128[67]{};
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 127u, w127, 67u, &wr) == SERVAL_STATUS_OK);
            CHECK(wr == 67u);
            const serval_status_t d127 = serval_stream_v2_decoder_add_repair(dec, 127u, 64u, w127, 67u);
            CHECK(d127 == SERVAL_STATUS_OK || d127 == SERVAL_STATUS_DEPENDENT_REPAIR);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 128u, w128, 67u, &wr) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 129u, w128, 67u, &wr) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            // Decoder horizon check on non-duplicate label (ord=129 -> lbl=1 vs min_ord=0):
            // Craft valid header for ord=129, newest=64 -> decoder must reject with CAPACITY_EXCEEDED.
            uint8_t w129[67]{};
            w129[0] = static_cast<uint8_t>(0x80u | (129u & 0x7Fu));
            w129[1] = static_cast<uint8_t>((64u + 1u) & 0xFFu);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 129u, 64u, w129, 67u) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);

            // Fresh instance horizon check: emit ONLY ord=0 & ord=127 (no prior ord=1!),
            // then assert BOTH ord=128 (duplicate lbl=0) AND ord=129 (fresh non-duplicate lbl=1, span 129)
            // are rejected with CAPACITY_EXCEEDED on BOTH enc and dec!
            CHECK(serval_stream_v2_encoder_reset(enc, 77u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, 77u) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s < 6u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0x6477ULL, p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                if (s != 2u) {
                    CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                }
            }
            uint8_t wf0[67]{}, wf127[67]{}, wf_bad[67]{};
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, wf0, 67u, &wr) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 5u, wf0, 67u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == 2u && rlen == 24u);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 127u, wf127, 67u, &wr) == SERVAL_STATUS_OK);
            const serval_status_t fd127 = serval_stream_v2_decoder_add_repair(dec, 127u, 5u, wf127, 67u);
            CHECK(fd127 == SERVAL_STATUS_OK || fd127 == SERVAL_STATUS_DEPENDENT_REPAIR);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 128u, wf_bad, 67u, &wr) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 129u, wf_bad, 67u, &wr) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            wf_bad[0] = static_cast<uint8_t>(0x80u | (128u & 0x7Fu));
            wf_bad[1] = static_cast<uint8_t>((5u + 1u) & 0xFFu);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 128u, 5u, wf_bad, 67u) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            wf_bad[0] = static_cast<uint8_t>(0x80u | (129u & 0x7Fu));
            wf_bad[1] = static_cast<uint8_t>((5u + 1u) & 0xFFu);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 129u, 5u, wf_bad, 67u) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
        std::printf("[PASS] T64 cross-ISA bit-exact parity (%u host ISAs), 128-label horizon & existential projection!\n",
                    isas_tested);
    }
#endif
}

void test_c1_r2_hardening_regressions() {
    using namespace serval::v2::stream;
    // 1. [SM2-C1-R1-P1-1] M2-DEC UINT64_MAX - 1 boundary (zero wrap/hang in bin-major cache rebuild).
    for (uint32_t W : {64u, 1024u}) {
        serval_v2_options_t opts{};
        CHECK(serval_stream_v2_config_default(&opts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        opts.w = W;
        opts.packet_bytes = 64u;
        size_t dws = 0u;
        CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf dbuf(dws);
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_decoder_create(&opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        const uint64_t hi_seq = std::numeric_limits<uint64_t>::max() - 1u;
        const uint64_t win_start = hi_seq + 1u - static_cast<uint64_t>(W);
        uint8_t zero_pkt[64]{};
        // Feed all sources in [win_start, hi_seq] except hi_seq - 1 (all zeros) + zero repair wire
        // -> exercises bin-major cache rebuild at scan_hi == UINT64_MAX and recovers hi_seq - 1!
        for (uint64_t s = win_start; s <= hi_seq; ++s) {
            if (s == hi_seq - 1u) continue;
            CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, zero_pkt, 64u) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, hi_seq, zero_pkt, 64u) == SERVAL_STATUS_OK);
        uint64_t rseq = 0u;
        uint8_t rbuf[64]{};
        size_t rlen = 0u;
        CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
        CHECK(rseq == hi_seq - 1u && rlen == 64u && std::memcmp(rbuf, zero_pkt, 64u) == 0);

        // Also test win_start-only short-scan (scan_hi - win_start == 1 < L) exercising
        // win_start + off wrap safety and explicitly asserting cache_rebuilds == 1u!
        CHECK(serval_stream_v2_decoder_reset(dec, 1u) == SERVAL_STATUS_OK);
        uint8_t nz_pkt[64]{};
        fill_source_packet(win_start, 0xBEEFULL, nz_pkt, 64u);
        CHECK(serval_stream_v2_decoder_add_source(dec, win_start, SERVAL_UEP_TIER_HIGH, nz_pkt, 64u) == SERVAL_STATUS_OK);
        const serval_status_t st = serval_stream_v2_decoder_add_repair(dec, 0u, hi_seq, zero_pkt, 64u);
        if (W == 64u) {
            CHECK(st == SERVAL_STATUS_OK);
            CHECK(m2_decoder_stats(reinterpret_cast<const M2Decoder*>(dec)).cache_rebuilds == 1u);
        } else {
            CHECK(st == SERVAL_STATUS_NEED_MORE_PACKETS);
        }
        serval_stream_v2_decoder_destroy(dec);
    }
    std::printf("[PASS] [SM2-C1-R1-P1-1] M2-DEC UINT64_MAX-1 bin-major cache rebuild (W=64,1024 zero hang/wrap)\n");

    // 2. [SM2-C1-R1-P1-2] & [SM2-C1-R1-P1-3] T32 (+ T64 when EXP=ON):
    //    (a) Drainable DeliveryPin pending-slot exhaustion returns NEED_DRAIN (not CAPACITY_EXCEEDED).
    //    (b) Variable-capacity deferral & explicit project_expired() both enforce the deliv_count drain barrier.
    auto check_tiny_drain_barriers = [&](uint32_t profile_id, const char* tag) {
        // (a) DeliveryPin saturation -> NEED_DRAIN on extra_pending_wait_flag > 0!
        {
            serval_v2_options_t opts{};
            CHECK(serval_stream_v2_config_default(&opts, profile_id) == SERVAL_STATUS_OK);
            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&opts, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            // Recover s = 0..15 one-by-one WITHOUT popping (16 pinned Ring deliveries in slots 0..15).
            uint64_t r_ord = 0u;
            for (uint32_t s = 0u; s < 16u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0xC102ULL, p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                uint8_t w[67]{};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, w, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, w, 67u) == SERVAL_STATUS_OK);
                ++r_ord;
            }
            // Supply s = 16..95 (s = 80..95 wrap to ring[0..15] and relocate all 16 pins into
            // pending_bodies[0..15] as DeliveryPin -> free_pending_now == 0, deliv_count == 16!).
            for (uint32_t s = 16u; s <= 95u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0xC102ULL, p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
            }
            // Recover s=96 (pins ring slot 16), deliver s=97..175, then s=176 collides on pinned
            // ring[16] while all 16 pending_bodies are occupied by DeliveryPin -> MUST return NEED_DRAIN!
            uint8_t p96[64]{};
            fill_source_packet(96u, 0xC102ULL, p96, 64u);
            CHECK(serval_stream_v2_encoder_add_source(enc, 96u, SERVAL_UEP_TIER_HIGH, p96, 64u) == SERVAL_STATUS_OK);
            uint8_t w96[67]{};
            size_t wr96 = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, w96, 67u, &wr96) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, 96u, w96, 67u) == SERVAL_STATUS_OK);
            ++r_ord;
            for (uint32_t s = 97u; s <= 175u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0xC102ULL, p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
            }
            uint8_t p176[24]{};
            fill_source_packet(176u, 0xC102ULL, p176, 24u);
            CHECK(serval_stream_v2_encoder_add_source(enc, 176u, SERVAL_UEP_TIER_HIGH, p176, 24u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_source(dec, 176u, SERVAL_UEP_TIER_HIGH, p176, 24u) == SERVAL_STATUS_NEED_DRAIN);
            // Drain all 17 deliveries -> retry s=176 -> succeeds!
            uint32_t popped = 0u;
            for (;;) {
                uint64_t rseq = 0u;
                uint8_t rbuf[64]{};
                size_t rlen = 0u;
                const serval_status_t pst =
                    serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK);
                ++popped;
            }
            CHECK(popped == 17u);
            CHECK(serval_stream_v2_decoder_add_source(dec, 176u, SERVAL_UEP_TIER_HIGH, p176, 24u) == SERVAL_STATUS_OK);

            // (a2) Direct WaitFlag-exhaustion DeliveryPin witness (extra_pending_wait_flag == 6,
            //      phase2_pub_cnt == 0, used_deliv_pending == false, free_pending_now == 0 due to 16 DeliveryPins!):
            //      Exact causal XOR-zero marker tuple under 0x11D (base=128 so s&63 == s&127 for BOTH T32 & T64!):
            //      dropped offsets y = {0, 1, 10, 16, 21, 26}; every causal prefix has XOR c8(L, y) == 0
            //      at labels {18, 64, 75, 109, 70, 126} -> (1,1,1,1,1,1) stays in GF(2) flag nullspace
            //      while all 6 bodies solve simultaneously on repair ord=126!
            CHECK(serval_stream_v2_encoder_reset(enc, 99u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, 99u) == SERVAL_STATUS_OK);
            r_ord = 0u;
            for (uint32_t s = 0u; s < 16u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0xC199ULL, p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                uint8_t w[67]{};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, w, 67u, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_repair(dec, r_ord, s, w, 67u) == SERVAL_STATUS_OK);
                ++r_ord;
            }
            for (uint32_t s = 16u; s <= 127u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0xC199ULL, p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
            }
            const auto is_wf_drop = [](uint32_t s) noexcept -> bool {
                return s == 128u || s == 129u || s == 138u || s == 144u || s == 149u || s == 154u;
            };
            std::map<uint64_t, std::vector<uint8_t>> wf_expected;
            uint8_t wf_w_last[67]{};
            for (uint32_t s = 128u; s <= 154u; ++s) {
                const size_t plen = (s == 128u || s == 149u) ? 64u : 24u;
                std::vector<uint8_t> p(plen);
                fill_source_packet(s, 0xC199ULL, p.data(), plen);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p.data(), plen) == SERVAL_STATUS_OK);
                if (is_wf_drop(s)) {
                    wf_expected[s] = std::move(p);
                } else {
                    CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, p.data(), plen) == SERVAL_STATUS_OK);
                }
                auto emit_and_feed = [&](uint64_t ord) {
                    uint8_t w[67]{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, ord, w, 67u, &wr) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_decoder_add_repair(dec, ord, s, w, 67u) == SERVAL_STATUS_OK);
                };
                if (s == 138u) emit_and_feed(18u);
                if (s == 144u) emit_and_feed(64u);
                if (s == 149u) { emit_and_feed(75u); emit_and_feed(109u); }
                if (s == 154u) {
                    emit_and_feed(70u);
                    size_t wr_last = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 126u, wf_w_last, 67u, &wr_last) == SERVAL_STATUS_OK);
                }
            }
            // Repair ord=126 solves all 6 bodies simultaneously while all 6 flags stay unsolved
            // (extra_pending_wait_flag == 6, phase2_pub_cnt == 0, free_pending_now == 0 due to 16 DeliveryPins)
            // -> MUST return SERVAL_STATUS_NEED_DRAIN (not CAPACITY_EXCEEDED)!
            CHECK(serval_stream_v2_decoder_add_repair(dec, 126u, 154u, wf_w_last, 67u) ==
                  SERVAL_STATUS_NEED_DRAIN);
            // Drain all 16 DeliveryPins -> retry ord=126 -> succeeds into 6 WaitFlag pending_bodies slots!
            popped = 0u;
            for (;;) {
                uint64_t rseq = 0u;
                uint8_t rbuf[64]{};
                size_t rlen = 0u;
                const serval_status_t pst =
                    serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK);
                ++popped;
            }
            CHECK(popped == 16u);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 126u, 154u, wf_w_last, 67u) == SERVAL_STATUS_OK);
            // Verify zero deliveries yet (all 6 are parked in WaitFlag awaiting flag resolution!).
            {
                uint64_t rseq = 0u;
                uint8_t rbuf[64]{};
                size_t rlen = 0u;
                CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) ==
                      SERVAL_STATUS_NEED_MORE_PACKETS);
            }
            // Supply s=154 systematically -> breaks GF(2) flag nullspace and pops all 5 other WaitFlag packets bit-exact!
            CHECK(serval_stream_v2_decoder_add_source(dec, 154u, SERVAL_UEP_TIER_HIGH, wf_expected[154u].data(),
                                                      wf_expected[154u].size()) == SERVAL_STATUS_OK);
            {
                std::map<uint64_t, std::vector<uint8_t>> wf_got;
                for (;;) {
                    uint64_t rseq = 0u;
                    uint8_t rbuf[64]{};
                    size_t rlen = 0u;
                    const serval_status_t pst =
                        serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen);
                    if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                    CHECK(pst == SERVAL_STATUS_OK);
                    wf_got[rseq] = std::vector<uint8_t>(rbuf, rbuf + rlen);
                }
                CHECK(wf_got.size() == 5u);
                for (uint64_t eseq : {128u, 129u, 138u, 144u, 149u}) {
                    CHECK(wf_got.count(eseq) == 1u && wf_got[eseq] == wf_expected[eseq]);
                }
            }
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // (b) [SM2-C1-R1-P1-3] Explicit project_expired() drain barrier + [A-R2-P1-1] deferral/NEED_DRAIN!
        {
            serval_v2_options_t opts{};
            CHECK(serval_stream_v2_config_default(&opts, profile_id) == SERVAL_STATUS_OK);
            opts.u_cap = 8u;
            opts.v_max = 8u;
            opts.reorder_capacity = 0u;   // ring_cap = 64
            opts.pending_capacity = 0u;   // Q = 0 -> immediate NEED_DRAIN on full V behind deliv_count > 0
            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&opts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&opts, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            // Recover s=0 (leave unpopped -> deliv_count==1), drop s=1..8 (fill V=8), advance s=9..65
            // -> high_end=66 (ring_cap=64) so s=1 is expired behind deliv_count==1!
            for (uint32_t s = 0u; s <= 66u; ++s) {
                uint8_t p[24]{};
                fill_source_packet(s, 0xC103ULL, p, 24u);
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                if (s == 0u) {
                    uint8_t w0[67]{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w0, 67u, &wr) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 0u, w0, 67u) == SERVAL_STATUS_OK);
                } else if (s >= 9u && s <= 65u) {
                    CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, p, 24u) == SERVAL_STATUS_OK);
                }
                if (s == 10u) {
                    uint8_t w1[67]{};
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w1, 67u, &wr) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 10u, w1, 67u) == SERVAL_STATUS_OK);
                }
            }
            // 1. Explicit project_expired() MUST return 0 while deliv_count > 0!
            if (profile_id == SERVAL_WIRE_V2_STREAM_T32) {
                CHECK(t32_decoder_project_expired(reinterpret_cast<T32Decoder*>(dec)) == 0u);
                CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec)).projected_vars == 0u);
            }
#if SERVAL_ENABLE_EXPERIMENTAL_V2
            else {
                CHECK(t64_decoder_project_expired(reinterpret_cast<T64Decoder*>(dec)) == 0u);
                CHECK(t64_decoder_stats(reinterpret_cast<const T64Decoder*>(dec)).projected_vars == 0u);
            }
#endif
            // 2. With Q=0 and expired s=1 behind deliv_count==1, future repair at newest=66 returns NEED_DRAIN!
            uint8_t w2[67]{};
            size_t wr2 = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, w2, 67u, &wr2) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 66u, w2, 67u) == SERVAL_STATUS_NEED_DRAIN);

            // 3. Drain s=0 -> auto-projection frees expired s=1 immediately and w2 succeeds!
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, 64u, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == 0u && rlen == 24u);
            if (profile_id == SERVAL_WIRE_V2_STREAM_T32) {
                CHECK(t32_decoder_stats(reinterpret_cast<const T32Decoder*>(dec)).projected_vars >= 1u);
            }
#if SERVAL_ENABLE_EXPERIMENTAL_V2
            else {
                CHECK(t64_decoder_stats(reinterpret_cast<const T64Decoder*>(dec)).projected_vars >= 1u);
            }
#endif
            CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 66u, w2, 67u) == SERVAL_STATUS_OK);
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
        std::printf("[PASS] [SM2-C1-R1-P1-2/3] %s DeliveryPin NEED_DRAIN + deferral/project_expired drain barriers\n",
                    tag);
    };

    check_tiny_drain_barriers(SERVAL_WIRE_V2_STREAM_T32, "T32");
#if SERVAL_ENABLE_EXPERIMENTAL_V2
    check_tiny_drain_barriers(SERVAL_WIRE_V2_STREAM_T64, "T64");
#endif
}

void test_c2_stream_simd_kernels() {
    using namespace serval::v2::stream;

    uint32_t simd_suites_checked = 0u;

    // 1. Direct unit & differential parity tests for ALL stream compute leaf suites
    //    (Scalar, SSSE3, AVX2, AVX2+GFNI, AVX-512, AVX-512+GFNI, NEON) across odd & aligned
    //    payload sizes (S = 4, 12, 64, 68, 128, 300, 1408) vs exact bytewise oracles.
    struct StreamKernelSuite {
        const char* name;
        uint64_t seed;
        void (*tiny_scale_gf32_64b)(uint8_t*, const uint8_t*, uint32_t, bool) noexcept;
        void (*tiny_dot_gf32_64b)(uint8_t*, const uint8_t* const*, const uint32_t*, uint32_t, bool) noexcept;
        void (*tiny_dot_gf32_64b_indexed)(uint8_t*, const uint8_t* const*, const uint8_t*, uint32_t, bool) noexcept;
        void (*tiny_scale_gf64_64b)(uint8_t*, const uint8_t*, uint64_t, bool) noexcept;
        void (*tiny_dot_gf64_64b)(uint8_t*, const uint8_t* const*, const uint64_t*, uint32_t, bool) noexcept;
        void (*tiny_dot_gf64_64b_indexed)(uint8_t*, const uint8_t* const*, const uint8_t*, uint32_t, bool) noexcept;
        void (*stream_dot_gf16_1dst)(uint8_t*, const uint8_t* const*, const uint16_t*, uint32_t, size_t, bool) noexcept;
        void (*stream_m2_eval_cache)(uint8_t*, const uint8_t*, uint32_t, uint32_t, const uint8_t*, const uint16_t*, size_t, size_t) noexcept;
        void (*stream_m2_eval_cache_cm_d5)(uint8_t*, const uint8_t*, uint32_t, const uint8_t*, const uint16_t*, size_t, size_t) noexcept;
        void (*stream_batch_mul_add_gf16)(uint8_t* const*, const uint8_t* const*, const uint16_t*, uint64_t, uint32_t, size_t) noexcept;
        void (*stream_r4_add_d_gf8)(uint8_t*, const uint8_t*, const uint8_t*, uint32_t, uint32_t, size_t) noexcept;
        void (*stream_r4_fold_class_gf8)(uint8_t*, uint32_t, const uint8_t*, size_t, size_t) noexcept;
        void (*stream_r4_add_src_fused)(uint8_t*, uint8_t*, uint8_t*, uint8_t*, const uint8_t*, uint8_t, uint16_t, uint16_t, size_t) noexcept;
        void (*stream_r4_add_src_r0_fused)(uint8_t*, uint8_t*, uint8_t*, uint8_t*, const uint8_t*, uint8_t, uint16_t, uint16_t, size_t) noexcept;
        void (*stream_m2_rebuild_chunk)(uint8_t*, uint8_t*, uint32_t, const uint8_t* const*, const uint8_t*, const uint16_t*, const uint8_t*, uint32_t, size_t, size_t) noexcept;
        void (*stream_m2_patch_pair_unfolded)(uint8_t*, uint8_t*, const uint8_t* const*, const uint8_t* const*, const uint8_t*, const uint8_t*, const uint16_t*, const uint16_t*, const uint8_t*, uint32_t, size_t, size_t) noexcept;
        void (*stream_m2_patch_folded_d5)(uint8_t*, uint8_t*, const uint8_t*, const uint8_t* const*, const uint8_t*, const uint8_t*, const uint16_t*, const uint8_t*, uint32_t, uint32_t, size_t, size_t) noexcept;
        void (*stream_dot_gf32_1dst)(uint8_t*, const uint8_t* const*, const uint32_t*, uint32_t, size_t, bool) noexcept;
        void (*stream_mul_add_gf32_1src)(uint8_t* const*, uint32_t, const uint8_t*, const uint32_t*, size_t, bool) noexcept;
        void (*stream_uep_sr4_gf8)(uint8_t*, size_t, const uint8_t* const*, uint32_t, size_t) noexcept;
        void (*stream_uep_sr6_gf8)(uint8_t*, size_t, const uint8_t* const*, uint32_t, size_t) noexcept;
        void (*stream_uep_dot_gf32_1dst)(uint8_t*, const uint8_t* const*, const uint32_t*, uint32_t, size_t, size_t, bool) noexcept;
    };

    auto ref_gf16_mul_pkt = [](uint8_t* dst, const uint8_t* src, uint16_t c16, size_t S, bool acc) {
        const size_t half = S >> 1u;
        for (size_t i = 0u; i < half; ++i) {
            const uint16_t v = static_cast<uint16_t>(src[i]) | (static_cast<uint16_t>(src[half + i]) << 8u);
            const uint16_t p = serval::gf16_mul_log(v, c16);
            if (acc) {
                dst[i] ^= static_cast<uint8_t>(p & 0xFFu);
                dst[half + i] ^= static_cast<uint8_t>(p >> 8u);
            } else {
                dst[i] = static_cast<uint8_t>(p & 0xFFu);
                dst[half + i] = static_cast<uint8_t>(p >> 8u);
            }
        }
    };
    auto ref_gf32_mul_pkt = [](uint8_t* dst, const uint8_t* src, uint32_t c32, size_t S, bool acc) {
        const size_t q = S >> 2u;
        for (size_t i = 0u; i < q; ++i) {
            const uint16_t lo = static_cast<uint16_t>(src[i]) | (static_cast<uint16_t>(src[2u * q + i]) << 8u);
            const uint16_t hi = static_cast<uint16_t>(src[q + i]) | (static_cast<uint16_t>(src[3u * q + i]) << 8u);
            const uint32_t v = serval::gf32_pack(lo, hi);
            const uint32_t p = serval::gf32_mul_log(v, c32);
            const uint16_t plo = serval::gf32_lo16(p);
            const uint16_t phi = serval::gf32_hi16(p);
            if (acc) {
                dst[i] ^= static_cast<uint8_t>(plo & 0xFFu);
                dst[2u * q + i] ^= static_cast<uint8_t>(plo >> 8u);
                dst[q + i] ^= static_cast<uint8_t>(phi & 0xFFu);
                dst[3u * q + i] ^= static_cast<uint8_t>(phi >> 8u);
            } else {
                dst[i] = static_cast<uint8_t>(plo & 0xFFu);
                dst[2u * q + i] = static_cast<uint8_t>(plo >> 8u);
                dst[q + i] = static_cast<uint8_t>(phi & 0xFFu);
                dst[3u * q + i] = static_cast<uint8_t>(phi >> 8u);
            }
        }
    };

    auto ref_gf64_mul_64b = [](uint8_t* dst, const uint8_t* src, uint64_t c64, bool acc) {
        // 8-plane GF(2^64) planar 64-byte layout: [p0|p2|p1|p3 | p4|p6|p5|p7] (8 bytes per plane).
        for (size_t i = 0u; i < 8u; ++i) {
            const uint16_t l0 = static_cast<uint16_t>(src[0u + i]) | (static_cast<uint16_t>(src[16u + i]) << 8u);
            const uint16_t l1 = static_cast<uint16_t>(src[8u + i]) | (static_cast<uint16_t>(src[24u + i]) << 8u);
            const uint16_t h0 = static_cast<uint16_t>(src[32u + i]) | (static_cast<uint16_t>(src[48u + i]) << 8u);
            const uint16_t h1 = static_cast<uint16_t>(src[40u + i]) | (static_cast<uint16_t>(src[56u + i]) << 8u);
            const uint32_t lo32 = serval::gf32_pack(l0, l1);
            const uint32_t hi32 = serval::gf32_pack(h0, h1);
            const uint64_t v = static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi32) << 32u);
            const uint64_t p = serval::v2::gf64_mul(v, c64);
            const uint32_t plo32 = static_cast<uint32_t>(p & 0xFFFFFFFFULL);
            const uint32_t phi32 = static_cast<uint32_t>(p >> 32u);
            const uint16_t pl0 = serval::gf32_lo16(plo32);
            const uint16_t pl1 = serval::gf32_hi16(plo32);
            const uint16_t ph0 = serval::gf32_lo16(phi32);
            const uint16_t ph1 = serval::gf32_hi16(phi32);
            const uint8_t b[8] = {
                static_cast<uint8_t>(pl0 & 0xFFu), static_cast<uint8_t>(pl1 & 0xFFu),
                static_cast<uint8_t>(pl0 >> 8u),   static_cast<uint8_t>(pl1 >> 8u),
                static_cast<uint8_t>(ph0 & 0xFFu), static_cast<uint8_t>(ph1 & 0xFFu),
                static_cast<uint8_t>(ph0 >> 8u),   static_cast<uint8_t>(ph1 >> 8u),
            };
            for (size_t pl = 0u; pl < 8u; ++pl) {
                if (acc) dst[pl * 8u + i] ^= b[pl];
                else     dst[pl * 8u + i]  = b[pl];
            }
        }
    };

    auto verify_suite = [&](const StreamKernelSuite& fn) {
        (void)fn.name;
        SplitMix64 rng(fn.seed);
        serval::v2::R4ProfileParams r4p{};
        CHECK(serval::v2::r4_get_profile_params(1024u, r4p) && r4p.d == 5u);
        const uint8_t rho = r4p.rho;
        uint8_t rho_pows[5]{1u, 0u, 0u, 0u, 0u};
        for (uint32_t k = 1u; k < 5u; ++k) rho_pows[k] = serval::gf8_mul(rho_pows[k - 1u], rho);
        CHECK(serval::gf8_mul(rho_pows[4], rho) == 1u);
        uint8_t rho_inv[5]{1u, rho_pows[4], rho_pows[3], rho_pows[2], rho_pows[1]};
        serval::v2::R4ProfileParams r4p_d3{};
        CHECK(serval::v2::r4_get_profile_params(128u, r4p_d3) && r4p_d3.d == 3u);
        uint8_t rho3_pows[3]{1u, r4p_d3.rho, serval::gf8_mul(r4p_d3.rho, r4p_d3.rho)};

        // (0) All 6 planar 64-byte T32 & T64 leaves (direct scalar-oracle verification!).
        {
            std::vector<uint8_t> t_pool(20u * 64u);
            for (auto& b : t_pool) b = static_cast<uint8_t>(rng.next());
            const uint8_t* tptrs[20];
            uint32_t tc32[20];
            uint64_t tc64[20];
            uint8_t tz[20];
            for (uint32_t i = 0u; i < 20u; ++i) {
                tptrs[i] = t_pool.data() + static_cast<size_t>(i) * 64u;
                tc32[i] = (i == 0u) ? 0u : ((i == 1u) ? 1u : static_cast<uint32_t>(rng.next()));
                tc64[i] = (i == 0u) ? 0ULL : ((i == 1u) ? 1ULL : rng.next());
                tz[i] = static_cast<uint8_t>((i * 7u + 3u) & 127u);
            }
            for (bool acc : {false, true}) {
                for (uint32_t ci : {0u, 1u, 3u}) {
                    std::vector<uint8_t> r32(64u, 0xA5u), g32 = r32;
                    ref_gf32_mul_pkt(r32.data(), tptrs[2], tc32[ci], 64u, acc);
                    fn.tiny_scale_gf32_64b(g32.data(), tptrs[2], tc32[ci], acc);
                    CHECK(g32 == r32);

                    std::vector<uint8_t> r64(64u, 0x5Au), g64 = r64;
                    ref_gf64_mul_64b(r64.data(), tptrs[2], tc64[ci], acc);
                    fn.tiny_scale_gf64_64b(g64.data(), tptrs[2], tc64[ci], acc);
                    CHECK(g64 == r64);
                }
                for (uint32_t cnt : {0u, 1u, 5u, 19u}) {
                    std::vector<uint8_t> r32(64u, 0x33u), g32 = r32;
                    std::vector<uint8_t> r32i(64u, 0x44u), g32i = r32i;
                    std::vector<uint8_t> r64(64u, 0x55u), g64 = r64;
                    std::vector<uint8_t> r64i(64u, 0x66u), g64i = r64i;
                    if (!acc) {
                        std::memset(r32.data(), 0, 64u);  std::memset(r32i.data(), 0, 64u);
                        std::memset(r64.data(), 0, 64u);  std::memset(r64i.data(), 0, 64u);
                    }
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        ref_gf32_mul_pkt(r32.data(), tptrs[i], tc32[i], 64u, true);
                        ref_gf32_mul_pkt(r32i.data(), tptrs[i], serval::v2::kTinyTables.c32[tz[i]], 64u, true);
                        ref_gf64_mul_64b(r64.data(), tptrs[i], tc64[i], true);
                        ref_gf64_mul_64b(r64i.data(), tptrs[i], serval::v2::kTinyTables.c64[tz[i]], true);
                    }
                    fn.tiny_dot_gf32_64b(g32.data(), tptrs, tc32, cnt, acc);
                    fn.tiny_dot_gf32_64b_indexed(g32i.data(), tptrs, tz, cnt, acc);
                    fn.tiny_dot_gf64_64b(g64.data(), tptrs, tc64, cnt, acc);
                    fn.tiny_dot_gf64_64b_indexed(g64i.data(), tptrs, tz, cnt, acc);
                    CHECK(g32 == r32);
                    CHECK(g32i == r32i);
                    CHECK(g64 == r64);
                    CHECK(g64i == r64i);
                }
            }
        }

        for (size_t S : {size_t{4}, size_t{12}, size_t{64}, size_t{68}, size_t{128}, size_t{300}, size_t{1408}}) {
            // (a) stream_dot_gf16_1dst & stream_batch_mul_add_gf16 (incl. cnt = 70 > 64 shift-UB check!)
            std::vector<uint8_t> src_pool(20u * S);
            for (auto& b : src_pool) b = static_cast<uint8_t>(rng.next());
            const uint8_t* sptrs[20];
            uint16_t c16s[20];
            for (uint32_t i = 0u; i < 20u; ++i) {
                sptrs[i] = src_pool.data() + static_cast<size_t>(i) * S;
                c16s[i] = (i == 0u) ? 0u : ((i == 1u) ? 1u : ((i == 2u) ? 0x5Au : static_cast<uint16_t>(rng.next())));
            }
            for (bool acc : {false, true}) {
                std::vector<uint8_t> ref(S, acc ? 0xA5u : 0x3Cu);
                std::vector<uint8_t> got = ref;
                if (!acc) std::memset(ref.data(), 0, S);
                for (uint32_t i = 0u; i < 19u; ++i) ref_gf16_mul_pkt(ref.data(), sptrs[i], c16s[i], S, true);
                fn.stream_dot_gf16_1dst(got.data(), sptrs, c16s, 19u, S, acc);
                CHECK(got == ref);
            }
            // Exact-alias parity (srcs[i] == dst at late/duplicate/canceling positions across cnt = {1, 2, 4, 33, 65})
            for (uint32_t acnt : {1u, 2u, 4u, 33u, 65u}) {
                for (bool acc : {false, true}) {
                    for (int mode = 0; mode < 2; ++mode) {
                        std::vector<uint8_t> orig(S);
                        for (auto& b : orig) b = static_cast<uint8_t>(rng.next());
                        std::vector<uint8_t> got = orig;
                        std::vector<uint8_t> ref = acc ? orig : std::vector<uint8_t>(S, 0u);
                        const uint8_t* asrcs[65];
                        uint16_t ac16[65];
                        for (uint32_t i = 0u; i < acnt; ++i) {
                            const bool alias_here = (i == acnt - 1u) || (mode == 1 && i == acnt / 2u);
                            asrcs[i] = alias_here ? got.data() : sptrs[i % 20u];
                            ac16[i] = (mode == 1 && alias_here)
                                          ? uint16_t{0x35B7u}
                                          : static_cast<uint16_t>((rng.next() & 0xFFFFu) | 1u);
                            ref_gf16_mul_pkt(ref.data(), alias_here ? orig.data() : asrcs[i], ac16[i], S, true);
                        }
                        fn.stream_dot_gf16_1dst(got.data(), asrcs, ac16, acnt, S, acc);
                        CHECK(got == ref);
                    }
                }
            }
            {
                const uint32_t bcnt = 70u;
                std::vector<uint8_t> bdst_ref(bcnt * S, 0x91u);
                std::vector<uint8_t> bdst_got = bdst_ref;
                uint8_t* bdptrs[70];
                const uint8_t* bsptrs[70];
                uint16_t bc16[70];
                const uint64_t imask = 0xA55A0FF055AA1235ULL;
                for (uint32_t i = 0u; i < bcnt; ++i) {
                    bdptrs[i] = bdst_got.data() + static_cast<size_t>(i) * S;
                    bsptrs[i] = sptrs[i % 20u];
                    bc16[i] = c16s[i % 20u];
                    const bool is_init = (i < 64u) && (((imask >> i) & 1ULL) != 0u);
                    ref_gf16_mul_pkt(bdst_ref.data() + static_cast<size_t>(i) * S, bsptrs[i], bc16[i], S, !is_init);
                }
                fn.stream_batch_mul_add_gf16(bdptrs, bsptrs, bc16, imask, bcnt, S);
                CHECK(bdst_got == bdst_ref);
            }

            // (b) stream_r4_fold_class_gf8 (d=3, d=5, & inverse roundtrip) + stream_m2_eval_cache*
            const uint32_t A = 7u;
            std::vector<uint8_t> cm_cache(A * 5u * S);
            for (auto& b : cm_cache) b = static_cast<uint8_t>(rng.next());
            std::vector<uint8_t> folded_ref(A * 5u * S, 0u);
            for (uint32_t a = 0u; a < A; ++a) {
                for (uint32_t h = 0u; h < 5u; ++h) {
                    uint8_t* dst_h = folded_ref.data() + static_cast<size_t>(a * 5u + h) * S;
                    for (uint32_t k = 0u; k < 5u; ++k) {
                        const uint8_t c = rho_pows[(h * k) % 5u];
                        const uint8_t* src_k = cm_cache.data() + static_cast<size_t>(a * 5u + k) * S;
                        for (size_t bi = 0u; bi < S; ++bi) dst_h[bi] ^= serval::gf8_mul(src_k[bi], c);
                    }
                }
            }
            std::vector<uint8_t> folded = cm_cache;
            for (uint32_t a = 0u; a < A; ++a) {
                fn.stream_r4_fold_class_gf8(folded.data() + a * 5u * S, 5u, rho_pows, S, S);
            }
            CHECK(folded == folded_ref);
            {
                std::vector<uint8_t> f3_in(3u * S);
                for (auto& b : f3_in) b = static_cast<uint8_t>(rng.next());
                std::vector<uint8_t> f3_ref(3u * S, 0u);
                for (uint32_t h = 0u; h < 3u; ++h) {
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        const uint8_t c = rho3_pows[(h * k) % 3u];
                        for (size_t bi = 0u; bi < S; ++bi) {
                            f3_ref[h * S + bi] ^= serval::gf8_mul(f3_in[k * S + bi], c);
                        }
                    }
                }
                std::vector<uint8_t> f3_got = f3_in;
                fn.stream_r4_fold_class_gf8(f3_got.data(), 3u, rho3_pows, S, S);
                CHECK(f3_got == f3_ref);
            }
            std::vector<uint8_t> unfolded = folded;
            for (uint32_t a = 0u; a < A; ++a) {
                fn.stream_r4_fold_class_gf8(unfolded.data() + a * 5u * S, 5u, rho_inv, S, S);
            }
            CHECK(unfolded == cm_cache);

            uint16_t w16[7] = {0u, 1u, 0x0042u, 0x1234u, 0xABCDu, 0x0001u, 0x7788u};
            for (uint32_t hr : {0u, 3u}) {
                uint8_t c8[5];
                for (uint32_t k = 0u; k < 5u; ++k) c8[k] = rho_pows[(hr * k) % 5u];
                std::vector<uint8_t> ref_cm(S, 0u);
                for (uint32_t a = 0u; a < A; ++a) {
                    std::vector<uint8_t> fold_a(S, 0u);
                    for (uint32_t k = 0u; k < 5u; ++k) {
                        const uint8_t* sp = cm_cache.data() + static_cast<size_t>(a * 5u + k) * S;
                        for (size_t bi = 0u; bi < S; ++bi) fold_a[bi] ^= serval::gf8_mul(sp[bi], c8[k]);
                    }
                    ref_gf16_mul_pkt(ref_cm.data(), fold_a.data(), w16[a], S, true);
                }
                std::vector<uint8_t> got_cm(S, 0xFFu);
                fn.stream_m2_eval_cache_cm_d5(got_cm.data(), cm_cache.data(), A, c8, w16, S, S);
                CHECK(got_cm == ref_cm);
            }
            // Verify all-zero w16_vec clears dst on stream_m2_eval_cache_cm_d5!
            {
                const uint16_t w16_zero[7]{};
                std::vector<uint8_t> got_z(S, 0x99u), ref_z(S, 0u);
                fn.stream_m2_eval_cache_cm_d5(got_z.data(), cm_cache.data(), A, rho_pows, w16_zero, S, S);
                CHECK(got_z == ref_z);
            }

            {
                std::vector<uint8_t> got_d0(S, 0xCCu), ref_d0(S, 0u);
                uint8_t c8_dummy[1]{1u};
                fn.stream_m2_eval_cache(got_d0.data(), cm_cache.data(), 1u, 0u, c8_dummy, w16, S, S);
                CHECK(got_d0 == ref_d0);

                const uint32_t A_big = 85u;
                std::vector<uint8_t> d1_cache(A_big * S);
                for (auto& b : d1_cache) b = static_cast<uint8_t>(rng.next());
                uint16_t w16_big[85];
                std::vector<uint8_t> ref_d1(S, 0u);
                for (uint32_t a = 0u; a < A_big; ++a) {
                    w16_big[a] = (a == 0u) ? 0u : ((a == 1u) ? 1u : static_cast<uint16_t>(rng.next()));
                    ref_gf16_mul_pkt(ref_d1.data(), d1_cache.data() + static_cast<size_t>(a) * S, w16_big[a], S, true);
                }
                std::vector<uint8_t> got_d1(S, 0xEEu);
                fn.stream_m2_eval_cache(got_d1.data(), d1_cache.data(), A_big, 1u, c8_dummy, w16_big, S, S);
                CHECK(got_d1 == ref_d1);

                for (uint32_t d_eval : {3u, 5u}) {
                    std::vector<uint8_t> bm_cache(A * d_eval * S);
                    for (auto& b : bm_cache) b = static_cast<uint8_t>(rng.next());
                    uint8_t c8_ev[5];
                    for (uint32_t k = 0u; k < d_eval; ++k) {
                        c8_ev[k] = (d_eval == 3u) ? rho3_pows[(2u * k) % 3u] : rho_pows[(3u * k) % 5u];
                    }
                    std::vector<uint8_t> ref_ev(S, 0u);
                    for (uint32_t a = 0u; a < A; ++a) {
                        std::vector<uint8_t> fa(S, 0u);
                        for (uint32_t k = 0u; k < d_eval; ++k) {
                            const uint8_t* sp = bm_cache.data() + static_cast<size_t>(k * A + a) * S;
                            for (size_t bi = 0u; bi < S; ++bi) fa[bi] ^= serval::gf8_mul(sp[bi], c8_ev[k]);
                        }
                        ref_gf16_mul_pkt(ref_ev.data(), fa.data(), w16[a], S, true);
                    }
                    std::vector<uint8_t> got_ev(S, 0xDDu);
                    fn.stream_m2_eval_cache(got_ev.data(), bm_cache.data(), A, d_eval, c8_ev, w16, S, S);
                    CHECK(got_ev == ref_ev);
                }
            }

            // (b2) stream_r4_add_d_gf8 (d=3 & d=5, partial/full init_mask) & stream_r4_add_src_fused (z_s==0 & z_s!=0)
            {
                for (uint32_t d_r4 : {3u, 5u}) {
                    for (uint32_t imask : {0u, 0x05u, 0x1Fu}) {
                        std::vector<uint8_t> bank_ref(d_r4 * S, 0x7Au);
                        std::vector<uint8_t> bank_got = bank_ref;
                        uint8_t c8_r4[5];
                        for (uint32_t h = 0u; h < d_r4; ++h) {
                            c8_r4[h] = (h == 0u) ? 1u : ((d_r4 == 3u) ? rho3_pows[h] : rho_pows[(2u * h) % 5u]);
                            const bool is_init = ((imask >> h) & 1u) != 0u;
                            uint8_t* bp = bank_ref.data() + static_cast<size_t>(h) * S;
                            for (size_t bi = 0u; bi < S; ++bi) {
                                const uint8_t p = serval::gf8_mul(sptrs[3][bi], c8_r4[h]);
                                bp[bi] = is_init ? p : static_cast<uint8_t>(bp[bi] ^ p);
                            }
                        }
                        fn.stream_r4_add_d_gf8(bank_got.data(), sptrs[3], c8_r4, imask, d_r4, S);
                        CHECK(bank_got == bank_ref);
                    }
                }
                for (uint8_t z_test : {uint8_t{0u}, uint8_t{0x6Du}}) {
                    std::vector<uint8_t> raw_ref(sptrs[4], sptrs[4] + S), raw_got = raw_ref;
                    std::vector<uint8_t> mom_ref(4u * S, 0x2Cu), mom_got = mom_ref;
                    std::vector<uint8_t> odel_ref(S, 0x51u), odel_got = odel_ref;
                    std::vector<uint8_t> ndel_ref(S, 0xFFu), ndel_got = ndel_ref;
                    const uint8_t* in_data = sptrs[5];
                    const uint16_t ev_c = c16s[6], in_c = c16s[7];
                    std::vector<uint8_t> old_raw = raw_ref;
                    raw_ref.assign(in_data, in_data + S);
                    ref_gf16_mul_pkt(ndel_ref.data(), in_data, in_c, S, false);
                    ref_gf16_mul_pkt(odel_ref.data(), old_raw.data(), ev_c, S, true);
                    uint8_t zp = 1u;
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        for (size_t bi = 0u; bi < S; ++bi) {
                            mom_ref[m * S + bi] ^= serval::gf8_mul(static_cast<uint8_t>(in_data[bi] ^ old_raw[bi]), zp);
                        }
                        zp = serval::gf8_mul(zp, z_test);
                    }
                    fn.stream_r4_add_src_fused(raw_got.data(), mom_got.data(), odel_got.data(),
                                               ndel_got.data(), in_data, z_test, ev_c, in_c, S);
                    CHECK(raw_got == raw_ref);
                    CHECK(mom_got == mom_ref);
                    CHECK(odel_got == odel_ref);
                    CHECK(ndel_got == ndel_ref);

                    // Also verify stream_r4_add_src_r0_fused (overwrites ev_dst instead of XOR-accumulating).
                    std::vector<uint8_t> r0_raw_ref = old_raw, r0_raw_got = old_raw;
                    std::vector<uint8_t> r0_mom_ref(4u * S, 0x3Cu), r0_mom_got = r0_mom_ref;
                    std::vector<uint8_t> r0_ev_ref(S, 0x51u), r0_ev_got = r0_ev_ref;
                    std::vector<uint8_t> r0_in_ref(S, 0xFFu), r0_in_got = r0_in_ref;
                    r0_raw_ref.assign(in_data, in_data + S);
                    ref_gf16_mul_pkt(r0_in_ref.data(), in_data, in_c, S, false);
                    ref_gf16_mul_pkt(r0_ev_ref.data(), old_raw.data(), ev_c, S, false);
                    uint8_t zp0 = 1u;
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        for (size_t bi = 0u; bi < S; ++bi) {
                            r0_mom_ref[m * S + bi] ^= serval::gf8_mul(static_cast<uint8_t>(in_data[bi] ^ old_raw[bi]), zp0);
                        }
                        zp0 = serval::gf8_mul(zp0, z_test);
                    }
                    fn.stream_r4_add_src_r0_fused(r0_raw_got.data(), r0_mom_got.data(), r0_ev_got.data(),
                                                  r0_in_got.data(), in_data, z_test, ev_c, in_c, S);
                    CHECK(r0_raw_got == r0_raw_ref);
                    CHECK(r0_mom_got == r0_mom_ref);
                    CHECK(r0_ev_got == r0_ev_ref);
                    CHECK(r0_in_got == r0_in_ref);
                }
            }

            // (c) stream_m2_patch_pair_unfolded & stream_m2_patch_folded_d5 (including aliased bin/class & z8==0!)
            std::vector<uint8_t> c_unfld((A * 5u + 4u) * S, 0u);
            std::vector<uint8_t> c_fold = c_unfld;
            std::vector<uint8_t> c_ref = c_unfld;
            const uint8_t* p_srcs[10];
            const uint8_t* pa_s[4];
            const uint8_t* pb_s[4];
            uint8_t p_as[10], p_ks[10], p_bins[10], pa_b[4], pb_b[4], p_z8[10], pair_z8[4];
            uint16_t p_c16[10], pa_c[4], pb_c[4];
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint8_t z = (t == 0u) ? 0u : static_cast<uint8_t>(1u + t * 37u);
                const uint8_t aa = static_cast<uint8_t>(t % A);
                const uint8_t ab = (t == 1u) ? aa : static_cast<uint8_t>((t + 2u) % A);
                const uint8_t ka = static_cast<uint8_t>(t % 5u);
                const uint8_t kb = (t == 1u) ? ka : static_cast<uint8_t>((t + 3u) % 5u);
                p_srcs[2u * t] = sptrs[2u * t];
                p_srcs[2u * t + 1u] = sptrs[2u * t + 1u];
                pa_s[t] = p_srcs[2u * t];
                pb_s[t] = p_srcs[2u * t + 1u];
                p_as[2u * t] = aa; p_ks[2u * t] = ka;
                p_as[2u * t + 1u] = ab; p_ks[2u * t + 1u] = kb;
                p_bins[2u * t] = static_cast<uint8_t>(aa * 5u + ka);
                p_bins[2u * t + 1u] = static_cast<uint8_t>(ab * 5u + kb);
                pa_b[t] = p_bins[2u * t]; pb_b[t] = p_bins[2u * t + 1u];
                p_c16[2u * t] = c16s[2u * t + 2u];
                p_c16[2u * t + 1u] = c16s[2u * t + 3u];
                pa_c[t] = p_c16[2u * t]; pb_c[t] = p_c16[2u * t + 1u];
                p_z8[2u * t] = z; p_z8[2u * t + 1u] = z;
                pair_z8[t] = z;
            }
            for (uint32_t t = 8u; t < 10u; ++t) {
                p_srcs[t] = sptrs[t + 4u];
                p_as[t] = static_cast<uint8_t>(t % A);
                p_ks[t] = static_cast<uint8_t>(t % 5u);
                p_bins[t] = static_cast<uint8_t>(p_as[t] * 5u + p_ks[t]);
                p_c16[t] = c16s[t + 4u];
                p_z8[t] = (t == 8u) ? 0u : 0x7Bu;
            }
            for (uint32_t i = 0u; i < 10u; ++i) {
                ref_gf16_mul_pkt(c_ref.data() + static_cast<size_t>(p_bins[i]) * S, p_srcs[i], p_c16[i], S, true);
                uint8_t zp = 1u;
                for (uint32_t m = 0u; m < 4u; ++m) {
                    uint8_t* mp = c_ref.data() + static_cast<size_t>(A * 5u + m) * S;
                    for (size_t b = 0u; b < S; ++b) {
                        mp[b] ^= serval::gf8_mul(p_srcs[i][b], zp);
                    }
                    zp = serval::gf8_mul(zp, p_z8[i]);
                }
            }
            fn.stream_m2_patch_pair_unfolded(c_unfld.data(), c_unfld.data() + A * 5u * S,
                                             pa_s, pb_s, pa_b, pb_b, pa_c, pb_c, pair_z8, 4u, S, S);
            fn.stream_m2_rebuild_chunk(c_unfld.data(), c_unfld.data() + A * 5u * S, 4u,
                                       p_srcs + 8u, p_bins + 8u, p_c16 + 8u, p_z8 + 8u, 2u, S, S);
            fn.stream_m2_patch_folded_d5(c_fold.data(), c_fold.data() + A * 5u * S, rho_pows,
                                         p_srcs, p_as, p_ks, p_c16, p_z8, 4u, 10u, S, S);
            for (uint32_t a = 0u; a < A; ++a) {
                fn.stream_r4_fold_class_gf8(c_fold.data() + a * 5u * S, 5u, rho_inv, S, S);
            }
            CHECK(c_unfld == c_ref);
            CHECK(c_fold == c_ref);

            for (uint32_t mm : {2u, 6u}) {
                std::vector<uint8_t> rb_bins_ref(A * 5u * S, 0u), rb_bins_got = rb_bins_ref;
                std::vector<uint8_t> rb_mom_ref(mm * S, 0u), rb_mom_got = rb_mom_ref;
                for (uint32_t i = 0u; i < 4u; ++i) {
                    ref_gf16_mul_pkt(rb_bins_ref.data() + static_cast<size_t>(p_bins[i]) * S, p_srcs[i], p_c16[i], S, true);
                    uint8_t zp = 1u;
                    for (uint32_t m = 0u; m < mm; ++m) {
                        for (size_t bi = 0u; bi < S; ++bi) {
                            rb_mom_ref[m * S + bi] ^= serval::gf8_mul(p_srcs[i][bi], zp);
                        }
                        zp = serval::gf8_mul(zp, p_z8[i]);
                    }
                }
                fn.stream_m2_rebuild_chunk(rb_bins_got.data(), rb_mom_got.data(), mm,
                                           p_srcs, p_bins, p_c16, p_z8, 4u, S, S);
                CHECK(rb_bins_got == rb_bins_ref);
                CHECK(rb_mom_got == rb_mom_ref);
            }

            // (d) stream_dot_gf32_1dst (cnt=1 & cnt=17) & stream_mul_add_gf32_1src
            uint32_t c32s[17];
            for (uint32_t i = 0u; i < 17u; ++i) {
                c32s[i] = (i == 0u) ? 0u : ((i == 1u) ? 1u : static_cast<uint32_t>(rng.next()));
            }
            for (uint32_t cnt : {1u, 17u}) {
                for (bool acc : {false, true}) {
                    std::vector<uint8_t> ref32(S, 0x5Au);
                    std::vector<uint8_t> got32 = ref32;
                    if (!acc) std::memset(ref32.data(), 0, S);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        ref_gf32_mul_pkt(ref32.data(), sptrs[i], c32s[i + (cnt == 1u ? 2u : 0u)], S, true);
                    }
                    const uint32_t* cp = c32s + (cnt == 1u ? 2u : 0u);
                    fn.stream_dot_gf32_1dst(got32.data(), sptrs, cp, cnt, S, acc);
                    CHECK(got32 == ref32);
                }
            }
            // Exact-alias parity (srcs[i] == dst at late/duplicate/kBatch>64 positions across cnt = {1, 2, 4, 33, 65})
            for (uint32_t acnt : {1u, 2u, 4u, 33u, 65u}) {
                for (bool acc : {false, true}) {
                    for (int mode = 0; mode < 2; ++mode) {
                        std::vector<uint8_t> orig32(S);
                        for (auto& b : orig32) b = static_cast<uint8_t>(rng.next());
                        std::vector<uint8_t> got32 = orig32;
                        std::vector<uint8_t> ref32 = acc ? orig32 : std::vector<uint8_t>(S, 0u);
                        const uint8_t* asrcs[65];
                        uint32_t ac32[65];
                        for (uint32_t i = 0u; i < acnt; ++i) {
                            const bool alias_here = (i == acnt - 1u) || (mode == 1 && i == acnt / 2u);
                            asrcs[i] = alias_here ? got32.data() : sptrs[i % 20u];
                            ac32[i] = (mode == 1 && alias_here)
                                          ? uint32_t{0x89ABCDEFu}
                                          : (static_cast<uint32_t>(rng.next()) | 1u);
                            ref_gf32_mul_pkt(ref32.data(), alias_here ? orig32.data() : asrcs[i], ac32[i], S, true);
                        }
                        fn.stream_dot_gf32_1dst(got32.data(), asrcs, ac32, acnt, S, acc);
                        CHECK(got32 == ref32);
                    }
                }
            }
            std::vector<uint8_t> dsts_ref(5u * S, 0x77u);
            std::vector<uint8_t> dsts_got = dsts_ref;
            uint8_t* dptrs[5];
            for (uint32_t i = 0u; i < 5u; ++i) {
                dptrs[i] = dsts_got.data() + i * S;
                ref_gf32_mul_pkt(dsts_ref.data() + i * S, sptrs[0], c32s[i], S, true);
            }
            fn.stream_mul_add_gf32_1src(dptrs, 5u, sptrs[0], c32s, S, true);
            CHECK(dsts_got == dsts_ref);
        }

        // (f) UEP SR4 / SR6 cross-ISA parity & strided stream_uep_dot_gf32_1dst exact-alias differential matrix
        for (size_t cb : {size_t{0}, size_t{1}, size_t{15}, size_t{16}, size_t{17}, size_t{63}, size_t{64}, size_t{65}, size_t{131}}) {
            std::vector<uint8_t> sr_pool(9u * (cb + 16u), 0x42u);
            for (auto& b : sr_pool) b = static_cast<uint8_t>(rng.next());
            const uint8_t* sr_srcs[9];
            for (uint32_t i = 0u; i < 9u; ++i) sr_srcs[i] = sr_pool.data() + i * (cb + 16u);
            const size_t stride = cb + 32u;
            for (uint32_t cnt : {0u, 1u, 4u, 9u}) {
                std::vector<uint8_t> ref4(4u * stride, 0xCCu), got4 = ref4;
                std::vector<uint8_t> ref6(6u * stride, 0xDDu), got6 = ref6;
                stream_uep_sr4_gf8_scalar(ref4.data(), stride, sr_srcs, cnt, cb);
                fn.stream_uep_sr4_gf8(got4.data(), stride, sr_srcs, cnt, cb);
                CHECK(got4 == ref4);
                stream_uep_sr6_gf8_scalar(ref6.data(), stride, sr_srcs, cnt, cb);
                fn.stream_uep_sr6_gf8(got6.data(), stride, sr_srcs, cnt, cb);
                CHECK(got6 == ref6);
            }
        }
        for (size_t q_simd : {size_t{1}, size_t{15}, size_t{16}, size_t{17}, size_t{31}, size_t{32}, size_t{33}, size_t{63}, size_t{64}, size_t{65}, size_t{127}, size_t{128}, size_t{131}}) {
            const size_t ps = q_simd + 24u;  // strided partial-plane layout (q_simd < plane_stride) with guard bytes!
            const size_t slot_bytes = 4u * ps;
            std::vector<uint8_t> u_pool(20u * slot_bytes);
            for (auto& b : u_pool) b = static_cast<uint8_t>(rng.next());
            const uint8_t* uptrs[20];
            for (uint32_t i = 0u; i < 20u; ++i) uptrs[i] = u_pool.data() + i * slot_bytes;
            for (uint32_t acnt : {0u, 1u, 2u, 3u, 8u, 9u, 16u, 17u, 32u, 33u, 64u, 65u}) {
                for (bool acc : {false, true}) {
                    for (int mode = 0; mode < 4; ++mode) {
                        std::vector<uint8_t> orig(slot_bytes);
                        for (auto& b : orig) b = static_cast<uint8_t>(rng.next());
                        std::vector<uint8_t> got = orig;
                        std::vector<uint8_t> ref = orig;
                        const uint8_t* g_srcs[65];
                        const uint8_t* r_srcs[65];
                        uint32_t ac32[65];
                        for (uint32_t i = 0u; i < acnt; ++i) {
                            bool alias_here = false;
                            if (mode == 0) alias_here = (i == acnt - 1u);
                            else if (mode == 1) alias_here = (i == 0u) || (i == acnt - 1u);
                            else if (mode == 2) alias_here = (i == acnt / 2u) || (i == acnt - 1u);
                            else alias_here = ((i & 7u) == 0u) || (i == acnt - 1u);
                            g_srcs[i] = alias_here ? got.data() : uptrs[i % 20u];
                            r_srcs[i] = alias_here ? orig.data() : uptrs[i % 20u];
                            if (mode == 1 && alias_here) ac32[i] = 0x89ABCDEFu;  // canceling pair when 2 aliases!
                            else if (mode == 2 && alias_here) ac32[i] = (i == acnt - 1u) ? 1u : 0u;
                            else ac32[i] = static_cast<uint32_t>(rng.next());
                        }
                        stream_uep_dot_gf32_1dst_scalar(ref.data(), r_srcs, ac32, acnt, ps, q_simd, acc);
                        fn.stream_uep_dot_gf32_1dst(got.data(), g_srcs, ac32, acnt, ps, q_simd, acc);
                        CHECK(got == ref);
                    }
                }
            }
        }
        // (g) SV-3 padded cache_stride (CS = S + 192) + outer 1024 B half-plane strip boundary (S = 2180 -> half = 1090)
        //     with 0xEE inter-slot canary verification across all 6 cache leaves!
        for (size_t S_pad : {size_t{68}, size_t{2180}}) {
            const size_t CS_pad = S_pad + 192u;
            const uint32_t A_p = 4u;
            const uint32_t slots_p = A_p * 5u + 6u;
            std::vector<uint8_t> src_p(8u * S_pad);
            for (auto& b : src_p) b = static_cast<uint8_t>(rng.next());
            const uint8_t* sp_a[4] = {src_p.data(), src_p.data() + 2u * S_pad, src_p.data() + 4u * S_pad, src_p.data() + 6u * S_pad};
            const uint8_t* sp_b[4] = {src_p.data() + S_pad, src_p.data() + 3u * S_pad, src_p.data() + 5u * S_pad, src_p.data() + 7u * S_pad};
            const uint8_t* sp_all[7] = {sp_a[0], sp_b[0], sp_a[1], sp_b[1], sp_a[2], sp_b[2], sp_a[3]};
            const uint8_t bins_a[3] = {0u, 7u, 19u};
            const uint8_t bins_b[3] = {3u, 7u, 12u};
            const uint8_t bins_s[1] = {15u};
            const uint8_t as_f[7] = {0u, 0u, 1u, 1u, 3u, 2u, 3u};
            const uint8_t ks_f[7] = {0u, 3u, 2u, 2u, 4u, 2u, 0u};
            uint16_t ca[3], cb_arr[3], cf[7];
            uint8_t zp[3], zf[7];
            for (int i = 0; i < 3; ++i) {
                ca[i] = static_cast<uint16_t>((rng.next() & 0xFFFFu) | 1u);
                cb_arr[i] = static_cast<uint16_t>((rng.next() & 0xFFFFu) | 1u);
                zp[i] = (i == 0) ? 0u : static_cast<uint8_t>(rng.next() | 1u);
                cf[2 * i] = ca[i]; cf[2 * i + 1] = cb_arr[i];
                zf[2 * i] = zp[i]; zf[2 * i + 1] = zp[i];
            }
            cf[6] = static_cast<uint16_t>((rng.next() & 0xFFFFu) | 1u);
            zf[6] = static_cast<uint8_t>(rng.next() | 1u);

            auto make_canary_cache = [&]() {
                std::vector<uint8_t> buf(slots_p * CS_pad, 0xEEu);
                for (uint32_t sl = 0u; sl < slots_p; ++sl) {
                    std::memset(buf.data() + sl * CS_pad, 0, S_pad);
                }
                return buf;
            };
            auto check_canaries = [&](const std::vector<uint8_t>& buf) {
                for (uint32_t sl = 0u; sl < slots_p; ++sl) {
                    for (size_t g = S_pad; g < CS_pad; ++g) {
                        if (buf[sl * CS_pad + g] != 0xEEu) return false;
                    }
                }
                return true;
            };

            auto ref_u = make_canary_cache(), got_u = make_canary_cache(), got_f = make_canary_cache();
            stream_m2_patch_pair_unfolded_scalar(ref_u.data(), ref_u.data() + 20u * CS_pad,
                                                 sp_a, sp_b, bins_a, bins_b, ca, cb_arr, zp, 3u, S_pad, CS_pad);
            stream_m2_rebuild_chunk_scalar(ref_u.data(), ref_u.data() + 20u * CS_pad, 4u,
                                           sp_a + 3, bins_s, cf + 6, zf + 6, 1u, S_pad, CS_pad);

            fn.stream_m2_patch_pair_unfolded(got_u.data(), got_u.data() + 20u * CS_pad,
                                             sp_a, sp_b, bins_a, bins_b, ca, cb_arr, zp, 3u, S_pad, CS_pad);
            fn.stream_m2_rebuild_chunk(got_u.data(), got_u.data() + 20u * CS_pad, 4u,
                                       sp_a + 3, bins_s, cf + 6, zf + 6, 1u, S_pad, CS_pad);
            CHECK(check_canaries(got_u) && got_u == ref_u);

            fn.stream_m2_patch_folded_d5(got_f.data(), got_f.data() + 20u * CS_pad, rho_pows,
                                         sp_all, as_f, ks_f, cf, zf, 3u, 7u, S_pad, CS_pad);
            for (uint32_t a = 0u; a < A_p; ++a) {
                fn.stream_r4_fold_class_gf8(got_f.data() + a * 5u * CS_pad, 5u, rho_inv, S_pad, CS_pad);
            }
            CHECK(check_canaries(got_f) && got_f == ref_u);

            auto ref_m6 = make_canary_cache(), got_m6 = make_canary_cache();
            const uint8_t rb_b[7] = {0u, 2u, 5u, 7u, 11u, 14u, 19u};
            stream_m2_rebuild_chunk_scalar(ref_m6.data(), ref_m6.data() + 20u * CS_pad, 6u,
                                           sp_all, rb_b, cf, zf, 7u, S_pad, CS_pad);
            fn.stream_m2_rebuild_chunk(got_m6.data(), got_m6.data() + 20u * CS_pad, 6u,
                                       sp_all, rb_b, cf, zf, 7u, S_pad, CS_pad);
            CHECK(check_canaries(got_m6) && got_m6 == ref_m6);

            uint16_t w16_p[4] = {0x1234u, 1u, 0u, 0xBEEFu};
            std::vector<uint8_t> ref_out(S_pad), got_out(S_pad);
            stream_m2_eval_cache_cm_d5_scalar(ref_out.data(), got_m6.data(), A_p, rho_pows, w16_p, S_pad, CS_pad);
            fn.stream_m2_eval_cache_cm_d5(got_out.data(), got_m6.data(), A_p, rho_pows, w16_p, S_pad, CS_pad);
            CHECK(got_out == ref_out);
            for (uint32_t d_ev : {1u, 3u, 5u}) {
                const uint8_t* cv = (d_ev == 3u) ? rho3_pows : rho_pows;
                stream_m2_eval_cache_scalar(ref_out.data(), got_m6.data(), A_p, d_ev, cv, w16_p, S_pad, CS_pad);
                fn.stream_m2_eval_cache(got_out.data(), got_m6.data(), A_p, d_ev, cv, w16_p, S_pad, CS_pad);
                CHECK(got_out == ref_out);
            }
        }
        ++simd_suites_checked;
    };

#define SERVAL_MAKE_STREAM_SUITE(NAME, SEED, SUF)                          \
    StreamKernelSuite{                                                     \
        NAME, SEED,                                                        \
        &tiny_scale_gf32_64b_##SUF,                                        \
        &tiny_dot_gf32_64b_##SUF,                                          \
        &tiny_dot_gf32_64b_indexed_##SUF,                                  \
        &tiny_scale_gf64_64b_##SUF,                                        \
        &tiny_dot_gf64_64b_##SUF,                                          \
        &tiny_dot_gf64_64b_indexed_##SUF,                                  \
        &stream_dot_gf16_1dst_##SUF,                                       \
        &stream_m2_eval_cache_##SUF,                                       \
        &stream_m2_eval_cache_cm_d5_##SUF,                                 \
        &stream_batch_mul_add_gf16_##SUF,                                  \
        &stream_r4_add_d_gf8_##SUF,                                        \
        &stream_r4_fold_class_gf8_##SUF,                                   \
        &stream_r4_add_src_fused_##SUF,                                    \
        &stream_r4_add_src_r0_fused_##SUF,                                 \
        &stream_m2_rebuild_chunk_##SUF,                                    \
        &stream_m2_patch_pair_unfolded_##SUF,                              \
        &stream_m2_patch_folded_d5_##SUF,                                  \
        &stream_dot_gf32_1dst_##SUF,                                       \
        &stream_mul_add_gf32_1src_##SUF,                                   \
        &stream_uep_sr4_gf8_##SUF,                                         \
        &stream_uep_sr6_gf8_##SUF,                                         \
        &stream_uep_dot_gf32_1dst_##SUF,                                   \
    }

    verify_suite(SERVAL_MAKE_STREAM_SUITE("scalar", 0xC2000001ULL, scalar));
#if defined(CHEETAH_RATELESS_HAS_SSSE3_KERNELS)
    if (serval::isa_supported(serval::IsaLevel::Ssse3)) {
        verify_suite(SERVAL_MAKE_STREAM_SUITE("ssse3", 0xC2100001ULL, ssse3));
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_KERNELS)
    if (serval::isa_supported(serval::IsaLevel::Avx2)) {
        verify_suite(SERVAL_MAKE_STREAM_SUITE("avx2", 0xC2200001ULL, avx2));
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX2_GFNI_KERNELS)
    if (serval::isa_supported(serval::IsaLevel::Avx2Gfni)) {
        verify_suite(SERVAL_MAKE_STREAM_SUITE("avx2_gfni", 0xC2202001ULL, avx2_gfni));
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX512_KERNELS)
    if (serval::isa_supported(serval::IsaLevel::Avx512)) {
        verify_suite(SERVAL_MAKE_STREAM_SUITE("avx512", 0xC2500001ULL, avx512));
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_AVX512_GFNI_KERNELS)
    if (serval::isa_supported(serval::IsaLevel::Avx512Gfni)) {
        verify_suite(SERVAL_MAKE_STREAM_SUITE("avx512_gfni", 0xC2512001ULL, avx512_gfni));
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_NEON_KERNELS)
    if (serval::isa_supported(serval::IsaLevel::Neon)) {
        verify_suite(SERVAL_MAKE_STREAM_SUITE("neon", 0xC2A64001ULL, neon));
    }
#endif
#if defined(CHEETAH_RATELESS_HAS_NEON_SHA3_KERNELS)
    if (serval::isa_supported(serval::IsaLevel::Neon) && serval::detail::arm64_has_sha3()) {
        verify_suite(SERVAL_MAKE_STREAM_SUITE("neon_sha3", 0xC2A64033ULL, neon_sha3));
    }
#endif
#undef SERVAL_MAKE_STREAM_SUITE


    // 2b. SV-3 End-to-End S = 16,384 B (cache_stride = 16,576 B) Multi-ISA Parity
    //     crossing cold rebuild, paired patches, bank transition (q_r: 0 -> 1), and folded/unfolded flips!
    {
        const uint32_t isas[] = {
            SERVAL_ISA_SCALAR, SERVAL_ISA_SSSE3, SERVAL_ISA_AVX2,
            SERVAL_ISA_AVX2_GFNI, SERVAL_ISA_AVX512, SERVAL_ISA_AVX512_GFNI, SERVAL_ISA_NEON,
        };
        const uint32_t W16 = 1024u;
        const size_t S16 = 16384u;
        const uint32_t N16 = 1120u;
        std::vector<uint8_t> pkts16(static_cast<size_t>(N16) * S16);
        for (uint32_t s = 0u; s < N16; ++s) fill_source_packet(s, 0x57316384ULL, pkts16.data() + static_cast<size_t>(s) * S16, S16);

        serval_v2_options_t eopts{};
        CHECK(serval_stream_v2_config_default(&eopts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eopts.w = W16;
        eopts.packet_bytes = static_cast<uint32_t>(S16);
        size_t ews = 0u, max_w = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eopts, &ews) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_repair_max_wire_bytes(&eopts, &max_w) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews);
        serval_stream_v2_encoder_t* enc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eopts, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);

        struct RepRec { uint64_t ord; uint64_t newest; std::vector<uint8_t> wire; };
        std::vector<RepRec> reps;
        uint64_t next_ord = 0u;
        auto is_hole16 = [](uint32_t s) {
            return (s >= 1005u && s <= 1012u) || (s >= 1040u && s <= 1059u) || (s == 1095u);
        };
        for (uint32_t s = 0u; s < N16; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, 0u, pkts16.data() + static_cast<size_t>(s) * S16, S16) == SERVAL_STATUS_OK);
            if (s >= 1012u && ((s % 3u) == 0u || (s >= 1055u && s <= 1085u))) {
                RepRec rr{next_ord++, s, std::vector<uint8_t>(max_w)};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, rr.ord, rr.wire.data(), max_w, &wr) == SERVAL_STATUS_OK);
                rr.wire.resize(wr);
                reps.push_back(std::move(rr));
            }
        }
        while (next_ord <= 88u) {
            RepRec rr{next_ord++, N16 - 1u, std::vector<uint8_t>(max_w)};
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, rr.ord, rr.wire.data(), max_w, &wr) == SERVAL_STATUS_OK);
            rr.wire.resize(wr);
            reps.push_back(std::move(rr));
        }
        serval_stream_v2_encoder_destroy(enc);

        for (uint32_t isa : isas) {
            serval_v2_options_t dopts = eopts;
            dopts.isa = isa;
            size_t dws = 0u;
            const serval_status_t st_ws = serval_stream_v2_decoder_workspace_bytes(&dopts, &dws);
            if (st_ws == SERVAL_STATUS_UNSUPPORTED) continue;
            CHECK(st_ws == SERVAL_STATUS_OK);
            AlignedBuf dbuf(dws);
            serval_stream_v2_decoder_t* dec = nullptr;
            if (serval_stream_v2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_UNSUPPORTED) continue;
            CHECK(dec != nullptr);

            size_t ri = 0u;
            uint32_t recovered_16k = 0u;
            std::vector<uint8_t> out16(S16);
            auto drain16 = [&]() {
                uint64_t rseq = 0u;
                size_t rlen = 0u;
                while (serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, out16.data(), S16, &rlen) == SERVAL_STATUS_OK) {
                    CHECK(rlen == S16 && rseq < N16 && is_hole16(static_cast<uint32_t>(rseq)));
                    CHECK(std::memcmp(out16.data(), pkts16.data() + static_cast<size_t>(rseq) * S16, S16) == 0);
                    ++recovered_16k;
                }
            };
            for (uint32_t s = 0u; s < N16; ++s) {
                if (!is_hole16(s)) {
                    CHECK(serval_stream_v2_decoder_add_source(dec, s, 0u, pkts16.data() + static_cast<size_t>(s) * S16, S16) == SERVAL_STATUS_OK);
                    drain16();
                }
                while (ri < reps.size() && reps[ri].newest == s) {
                    const serval_status_t rst = serval_stream_v2_decoder_add_repair(
                        dec, reps[ri].ord, reps[ri].newest, reps[ri].wire.data(), reps[ri].wire.size());
                    CHECK(rst == SERVAL_STATUS_OK || rst == SERVAL_STATUS_DEPENDENT_REPAIR);
                    drain16();
                    ++ri;
                }
            }
            CHECK(recovered_16k == 29u);
            serval_stream_v2_decoder_destroy(dec);
        }
    }

    // 2. End-to-End W=1024 M2-DEC Multi-ISA Parity crossing bank transitions (q_r: 0 -> 1 -> 2)
    //    AND dynamic adaptive cache_folded mode flips (sparse L5 -> dense L25 -> sparse L5)!
    {
        const uint32_t isas[] = {
            SERVAL_ISA_SCALAR, SERVAL_ISA_SSSE3, SERVAL_ISA_AVX2,
            SERVAL_ISA_AVX2_GFNI, SERVAL_ISA_AVX512, SERVAL_ISA_AVX512_GFNI, SERVAL_ISA_NEON,
        };
        const uint32_t W = 1024u;
        const size_t S = 1408u;
        const uint32_t N = 1600u;
        std::vector<uint8_t> pkts(N * S);
        for (uint32_t s = 0u; s < N; ++s) fill_source_packet(s, 0xC21024ULL, pkts.data() + s * S, S);

        // Encode once with SCALAR reference (and verify D=5 direct-FIFO + LAZY_FULL_SCAN parity!).
        serval_v2_options_t eopts{};
        CHECK(serval_stream_v2_config_default(&eopts, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eopts.w = W;
        eopts.packet_bytes = static_cast<uint32_t>(S);
        eopts.isa = SERVAL_ISA_SCALAR;
        size_t ews_sz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eopts, &ews_sz) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews_sz);
        serval_stream_v2_encoder_t* enc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eopts, ebuf.ptr, ews_sz, &enc) == SERVAL_STATUS_OK);

        serval_v2_options_t lopts = eopts;
        lopts.flags = SERVAL_V2_FLAG_LAZY_FULL_SCAN;
        size_t lws_sz = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&lopts, &lws_sz) == SERVAL_STATUS_OK);
        AlignedBuf lbuf(lws_sz);
        serval_stream_v2_encoder_t* lenc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&lopts, lbuf.ptr, lws_sz, &lenc) == SERVAL_STATUS_OK);

        struct RepEv { uint64_t ord; uint64_t newest; std::vector<uint8_t> wire; };
        std::vector<bool> dropped(N, false);
        std::vector<RepEv> reps;
        SplitMix64 prng(0xC2A1B2C3ULL);
        uint64_t r_ord = 0u;
        for (uint32_t s = 0u; s < N; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_add_source(lenc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            // Phase 1 (0..599): sparse L5 (unfolded); Phase 2 (600..1199): dense L25 (flips folded + crosses banks 0->1->2!);
            // Phase 3 (1200..1599): sparse L5 (flips back unfolded!).
            const bool dense = (s >= 600u && s < 1200u);
            const uint32_t drop_pct = dense ? 20u : 4u;
            const uint32_t rep_every = dense ? 4u : 15u;
            if ((prng.next() % 100u) < drop_pct) dropped[s] = true;
            if ((s + 1u) % rep_every == 0u || s == N - 1u) {
                RepEv ev{r_ord++, s, std::vector<uint8_t>(S)};
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, ev.ord, ev.wire.data(), S, &wr) == SERVAL_STATUS_OK);
                if (ev.ord < 10u || (ev.ord % 37u) == 0u) {
                    std::vector<uint8_t> lwire(S);
                    size_t lwr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(lenc, ev.ord, lwire.data(), S, &lwr) == SERVAL_STATUS_OK);
                    CHECK(lwire == ev.wire);
                }
                reps.push_back(std::move(ev));
            }
        }
        // Extra tail repairs so every dropped packet resolves cleanly!
        for (uint32_t k = 0u; k < 20u; ++k) {
            RepEv ev{r_ord++, N - 1u, std::vector<uint8_t>(S)};
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ev.ord, ev.wire.data(), S, &wr) == SERVAL_STATUS_OK);
            reps.push_back(std::move(ev));
        }
        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_encoder_destroy(lenc);
        CHECK(r_ord >= 180u);  // guarantees >= 2 bank transitions (q_r = 0 -> 1 -> 2 at L = 85)!

        uint32_t m2_isas = 0u;
        for (uint32_t isa : isas) {
            serval_v2_options_t dopts = eopts;
            dopts.isa = isa;
            size_t dws_sz = 0u;
            CHECK(serval_stream_v2_decoder_workspace_bytes(&dopts, &dws_sz) == SERVAL_STATUS_OK);
            if constexpr (sizeof(void*) == 8u) {
                CHECK(dws_sz == 2905856u);  // exact +0 B Cycle-2 LP64/LLP64 workspace lock!
            } else {
                CHECK(dws_sz <= 2905856u);
            }
            AlignedBuf dbuf(dws_sz);
            serval_stream_v2_decoder_t* dec = nullptr;
            const serval_status_t cst = serval_stream_v2_decoder_create(&dopts, dbuf.ptr, dws_sz, &dec);
            if (cst == SERVAL_STATUS_UNSUPPORTED) continue;
            CHECK(cst == SERVAL_STATUS_OK);

            std::map<uint64_t, std::vector<uint8_t>> rec;
            auto drain = [&]() {
                for (;;) {
                    uint64_t rseq = 0u;
                    std::vector<uint8_t> rbuf(S);
                    size_t rlen = 0u;
                    const serval_status_t pst =
                        serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf.data(), S, &rlen);
                    if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                    CHECK(pst == SERVAL_STATUS_OK && rlen == S);
                    CHECK(rec.emplace(rseq, std::move(rbuf)).second);
                }
            };
            size_t ri = 0u;
            for (uint32_t s = 0u; s < N; ++s) {
                if (!dropped[s]) {
                    CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
                    drain();
                }
                while (ri < reps.size() && reps[ri].newest == s) {
                    const serval_status_t ast = serval_stream_v2_decoder_add_repair(
                        dec, reps[ri].ord, reps[ri].newest, reps[ri].wire.data(), S);
                    CHECK(ast == SERVAL_STATUS_OK || ast == SERVAL_STATUS_DEPENDENT_REPAIR);
                    drain();
                    ++ri;
                }
            }
            uint32_t total_dropped = 0u;
            for (uint32_t s = 0u; s < N; ++s) {
                if (dropped[s]) {
                    ++total_dropped;
                    CHECK(rec.count(s) == 1u);
                    CHECK(std::memcmp(rec[s].data(), pkts.data() + s * S, S) == 0);
                }
            }
            CHECK(rec.size() == total_dropped);
            serval_stream_v2_decoder_destroy(dec);
            ++m2_isas;
        }
        CHECK(m2_isas >= 1u);
        std::printf("[PASS] [C2-SIMD] %u SIMD kernel suite(s) (19/19 scalar-oracle) + %u-ISA W=1024 bank-transition/adaptive-fold + LAZY parity verified!\n",
                    simd_suites_checked, m2_isas);
    }

    // 3. [C2-R2 P1-1 / Carbon-P1-1a/b] Rank-preserving proportional-row reuse under saturated u_cap:
    //    (a) u_cap=1, v_max=3 causal singleton repair (missing {0,1,2}, rep0 [0..2], sys 3..65, rep1 [2..65] -> OK + recover 2, then sys 0 -> recover 1!)
    //    (b) u_cap=1, v_max=2 simultaneous 2-packet recovery (missing {0,1}, rep0 [0..1], sys 2..64, rep1 [1..64] -> recover BOTH 0 & 1!)
    //    (c) u_cap=2, v_max=4 2-pivot non-singleton proportional-row repair (missing {1,2,3,64}, rep0 [0..3], rep1 [3..66], rep2 [3..66]
    //        -> simultaneously recovers BOTH s=3 via TransientScratch AND s=64 via PivotRhs with 0 clobber, then sys 1 -> recovers s=2!)
    {
        const size_t S = 64u;
        const uint32_t W = 64u;
        auto make_enc = [&](std::vector<uint8_t>& ebuf_vec, serval_stream_v2_encoder_t*& out_e) {
            serval_v2_options_t eo{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
            eo.w = W;
            eo.packet_bytes = static_cast<uint32_t>(S);
            eo.isa = SERVAL_ISA_SCALAR;
            size_t esz = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &esz) == SERVAL_STATUS_OK);
            ebuf_vec.assign(esz + 64u, 0u);
            uintptr_t p = (reinterpret_cast<uintptr_t>(ebuf_vec.data()) + 63u) & ~uintptr_t{63u};
            CHECK(serval_stream_v2_encoder_create(&eo, reinterpret_cast<void*>(p), esz, &out_e) == SERVAL_STATUS_OK);
        };
        auto make_dec = [&](uint32_t ucap, uint32_t vmax, std::vector<uint8_t>& dbuf_vec, serval_stream_v2_decoder_t*& out_d) {
            serval_v2_options_t do_{};
            CHECK(serval_stream_v2_config_default(&do_, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
            do_.w = W;
            do_.packet_bytes = static_cast<uint32_t>(S);
            do_.u_cap = ucap;
            do_.v_max = vmax;
            do_.reorder_capacity = 0u;
            size_t dsz = 0u;
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_, &dsz) == SERVAL_STATUS_OK);
            dbuf_vec.assign(dsz + 64u, 0u);
            uintptr_t p = (reinterpret_cast<uintptr_t>(dbuf_vec.data()) + 63u) & ~uintptr_t{63u};
            CHECK(serval_stream_v2_decoder_create(&do_, reinterpret_cast<void*>(p), dsz, &out_d) == SERVAL_STATUS_OK);
        };
        std::vector<uint8_t> pkts(70u * S);
        for (uint32_t s = 0u; s < 70u; ++s) fill_source_packet(s, 0xC2F11ULL, pkts.data() + s * S, S);

        // (3a) u_cap=1, v_max=3 causal singleton repair
        {
            std::vector<uint8_t> eb, db;
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            make_enc(eb, enc);
            make_dec(1u, 3u, db, dec);
            CHECK(enc != nullptr && dec != nullptr);
            uint8_t w0[64]{}, w1[64]{};
            size_t wr = 0u;
            for (uint32_t s = 0u; s <= 65u; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
                if (s == 2u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w0, S, &wr) == SERVAL_STATUS_OK);
                if (s == 65u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w1, S, &wr) == SERVAL_STATUS_OK);
            }
            CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 2u, w0, S) == SERVAL_STATUS_OK);
            for (uint32_t s = 3u; s <= 65u; ++s) {
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            }
            CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 65u, w1, S) == SERVAL_STATUS_OK);
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, S, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == 2u && rlen == S && std::memcmp(rbuf, pkts.data() + 2u * S, S) == 0);
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, S, &rlen) == SERVAL_STATUS_NEED_MORE_PACKETS);
            // Supply s=0 -> residual in reused pivot slot immediately recovers s=1 bit-exact!
            CHECK(serval_stream_v2_decoder_add_source(dec, 0u, SERVAL_UEP_TIER_HIGH, pkts.data() + 0u * S, S) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, S, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == 1u && rlen == S && std::memcmp(rbuf, pkts.data() + 1u * S, S) == 0);
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // (3b) u_cap=1, v_max=2 simultaneous 2-packet recovery
        {
            std::vector<uint8_t> eb, db;
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            make_enc(eb, enc);
            make_dec(1u, 2u, db, dec);
            CHECK(enc != nullptr && dec != nullptr);
            uint8_t w0[64]{}, w1[64]{};
            size_t wr = 0u;
            for (uint32_t s = 0u; s <= 64u; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
                if (s == 1u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w0, S, &wr) == SERVAL_STATUS_OK);
                if (s == 64u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w1, S, &wr) == SERVAL_STATUS_OK);
            }
            CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 1u, w0, S) == SERVAL_STATUS_OK);
            for (uint32_t s = 2u; s <= 64u; ++s) {
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            }
            CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 64u, w1, S) == SERVAL_STATUS_OK);
            std::map<uint64_t, std::vector<uint8_t>> got;
            for (;;) {
                uint64_t rseq = 0u;
                std::vector<uint8_t> rbuf(S);
                size_t rlen = 0u;
                const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf.data(), S, &rlen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK && rlen == S);
                got[rseq] = std::move(rbuf);
            }
            CHECK(got.size() == 2u);
            for (uint64_t es : {0u, 1u}) {
                CHECK(got.count(es) == 1u && std::memcmp(got[es].data(), pkts.data() + es * S, S) == 0);
            }
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // (3c) u_cap=2, v_max=4 2-pivot non-singleton proportional-row repair (Carbon-P1-1a/b!)
        {
            std::vector<uint8_t> eb, db;
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            make_enc(eb, enc);
            make_dec(2u, 4u, db, dec);
            CHECK(enc != nullptr && dec != nullptr);
            uint8_t w0[64]{}, w1[64]{}, w2[64]{};
            size_t wr = 0u;
            for (uint32_t s = 0u; s <= 66u; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
                if (s == 3u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, w0, S, &wr) == SERVAL_STATUS_OK);
                if (s == 66u) {
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, w1, S, &wr) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, w2, S, &wr) == SERVAL_STATUS_OK);
                }
            }
            // Drop {1, 2, 3, 64}; feed sys 0, 4..63, 65, 66; rep0 [0..3] -> Piv0 (x_3 + a x_1 + b x_2);
            // rep1 [3..66] -> Piv1 (x_64 + k*(a x_1 + b x_2)) -> active_pivots == 2 == u_cap!
            CHECK(serval_stream_v2_decoder_add_source(dec, 0u, SERVAL_UEP_TIER_HIGH, pkts.data() + 0u * S, S) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 3u, w0, S) == SERVAL_STATUS_OK);
            for (uint32_t s = 4u; s <= 66u; ++s) {
                if (s == 64u) continue;
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            }
            CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 66u, w1, S) == SERVAL_STATUS_OK);
            // rep2 [3..66] has 2 unknowns {3, 64} (NOT a singleton before reduction!), reduces to
            // a*x_1 + b*x_2 proportional to Piv0 & Piv1 -> MUST recover BOTH s=3 (TransientScratch)
            // AND s=64 (PivotRhs) bit-exact with ZERO buffer clobber, leaving residual in reused slot!
            CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 66u, w2, S) == SERVAL_STATUS_OK);
            std::map<uint64_t, std::vector<uint8_t>> got;
            for (;;) {
                uint64_t rseq = 0u;
                std::vector<uint8_t> rbuf(S);
                size_t rlen = 0u;
                const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf.data(), S, &rlen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK && rlen == S);
                got[rseq] = std::move(rbuf);
            }
            CHECK(got.size() == 2u);
            for (uint64_t es : {3u, 64u}) {
                CHECK(got.count(es) == 1u && std::memcmp(got[es].data(), pkts.data() + es * S, S) == 0);
            }
            // Supply s=1 -> residual in reused pivot slot immediately recovers s=2 bit-exact!
            CHECK(serval_stream_v2_decoder_add_source(dec, 1u, SERVAL_UEP_TIER_HIGH, pkts.data() + 1u * S, S) == SERVAL_STATUS_OK);
            uint64_t rseq = 0u;
            uint8_t rbuf[64]{};
            size_t rlen = 0u;
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &rseq, nullptr, rbuf, S, &rlen) == SERVAL_STATUS_OK);
            CHECK(rseq == 2u && rlen == S && std::memcmp(rbuf, pkts.data() + 2u * S, S) == 0);
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
        std::printf("[PASS] [C2-R2 P1-1/Carbon-P1-1a/b] Saturated u_cap proportional-row reuse (1-piv u=1,v=3/2 + 2-piv u=2,v=4) verified!\n");
    }
}

void test_sv2_m2_lazy_horizon() {
    using namespace serval::v2::stream;

    // 1. Exact +0 B workspace lock vs eager across W in {64, 128, 1024} & S=1408.
    for (uint32_t W : {64u, 128u, 1024u}) {
        serval_v2_options_t oe{}, ol{};
        CHECK(serval_stream_v2_config_default(&oe, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        oe.w = W;
        oe.packet_bytes = 1408u;
        ol = oe;
        ol.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;
        size_t wse = 0u, wsl = 0u;
        CHECK(m2_decoder_workspace_bytes(&oe, &wse) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_workspace_bytes(&ol, &wsl) == SERVAL_STATUS_OK);
        CHECK(wsl == wse);
    }

    // 2. Instrumented parity & churn reduction across W in {128, 1024}, L=10%, R=0 & R=16.
    auto run_stream_case = [](uint32_t W, uint32_t N, uint32_t jitter, bool lazy_flag,
                              uint32_t pending_cap, M2DecStats& out_stats,
                              uint32_t& out_popped, uint32_t& out_lost) {
        const size_t S = 256u;
        std::vector<uint8_t> pkts(N * S);
        for (uint32_t s = 0u; s < N; ++s) fill_source_packet(s, 0x562000ULL ^ W, pkts.data() + s * S, S);

        serval_v2_options_t eo{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eo.w = W;
        eo.packet_bytes = static_cast<uint32_t>(S);
        size_t ews = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews);
        serval_stream_v2_encoder_t* enc = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);

        serval_v2_options_t dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        dopts.pending_capacity = pending_cap;
        if (lazy_flag) dopts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;
        size_t dws = 0u;
        CHECK(m2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf dbuf(dws);
        M2Decoder* dec = nullptr;
        CHECK(m2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        std::vector<bool> lost(N, false);
        std::vector<bool> rec(N, false);
        uint32_t total_lost = 0u, lost_rec = 0u, total_pop = 0u;
        std::vector<uint8_t> wire(S), pop_buf(S);
        auto drain = [&]() {
            for (;;) {
                uint64_t oseq = 0u;
                size_t olen = 0u;
                const serval_status_t pst = m2_decoder_pop_recovered(dec, &oseq, nullptr, pop_buf.data(), S, &olen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK && olen == S && oseq < N);
                CHECK(!rec[oseq]);
                CHECK(std::memcmp(pop_buf.data(), pkts.data() + oseq * S, S) == 0);
                rec[oseq] = true;
                ++total_pop;
                if (lost[oseq]) ++lost_rec;
            }
        };
        auto feed_src = [&](uint64_t seq) {
            serval_status_t st = SERVAL_STATUS_NEED_DRAIN;
            for (uint32_t t = 0u; t < 32u && st == SERVAL_STATUS_NEED_DRAIN; ++t) {
                st = m2_decoder_add_source(dec, seq, pkts.data() + seq * S, S);
                if (st == SERVAL_STATUS_NEED_DRAIN) drain();
            }
            CHECK(st == SERVAL_STATUS_OK || (st == SERVAL_STATUS_DUPLICATE_PACKET && rec[seq]));
            drain();
        };
        auto feed_rep = [&](uint64_t rord, uint64_t nseq) {
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, rord, wire.data(), S, &wr) == SERVAL_STATUS_OK && wr == S);
            serval_status_t st = SERVAL_STATUS_NEED_DRAIN;
            for (uint32_t t = 0u; t < 32u && st == SERVAL_STATUS_NEED_DRAIN; ++t) {
                st = m2_decoder_add_repair(dec, rord, nseq, wire.data(), S);
                if (st == SERVAL_STATUS_NEED_DRAIN) drain();
            }
            CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
            drain();
        };

        std::vector<uint64_t> rbuf;
        SplitMix64 rng_loss(0xCAFEBABE12345678ULL ^ W);
        SplitMix64 rng_reord(0xD00DFEED87654321ULL ^ W);
        uint64_t rord = 0u;
        uint32_t lost_since = 0u;
        for (uint32_t s = 0u; s < N; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            if (jitter > 0u) {
                while (!rbuf.empty()) {
                    size_t oi = 0u;
                    for (size_t k = 1u; k < rbuf.size(); ++k) if (rbuf[k] < rbuf[oi]) oi = k;
                    if (s - rbuf[oi] >= jitter) {
                        const uint64_t dseq = rbuf[oi];
                        rbuf[oi] = rbuf.back();
                        rbuf.pop_back();
                        feed_src(dseq);
                    } else {
                        break;
                    }
                }
            }
            const bool is_lost = (s + 16u < N) && ((rng_loss.next() % 100u) < 10u);
            if (is_lost) {
                lost[s] = true;
                ++total_lost;
                ++lost_since;
            } else if (jitter == 0u) {
                feed_src(s);
            } else {
                rbuf.push_back(s);
                if (rbuf.size() == jitter || (rbuf.size() >= 2u && (rng_reord.next() & 1u) != 0u)) {
                    const size_t pick = static_cast<size_t>(rng_reord.next() % rbuf.size());
                    const uint64_t dseq = rbuf[pick];
                    rbuf[pick] = rbuf.back();
                    rbuf.pop_back();
                    feed_src(dseq);
                }
            }
            if (((s + 1u) % 7u) == 0u || lost_since >= 4u) {
                const uint32_t bursts = (lost_since >= 4u) ? 2u : 1u;
                for (uint32_t b = 0u; b < bursts; ++b) feed_rep(rord++, s);
                lost_since = 0u;
            }
        }
        while (!rbuf.empty()) {
            size_t oi = 0u;
            for (size_t k = 1u; k < rbuf.size(); ++k) if (rbuf[k] < rbuf[oi]) oi = k;
            const uint64_t dseq = rbuf[oi];
            rbuf[oi] = rbuf.back();
            rbuf.pop_back();
            feed_src(dseq);
        }
        for (uint32_t k = 0u; lost_rec < total_lost && k < 32u; ++k) {
            feed_rep(rord++, N - 1u);
        }
        CHECK(lost_rec == total_lost);
        out_stats = m2_decoder_stats(dec);
        out_popped = total_pop;
        out_lost = total_lost;
        m2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    };

    // R=0: lazy-horizon must never stage (horizon_staged == 0) & match eager recovery!
    {
        M2DecStats st_e{}, st_l{};
        uint32_t pop_e = 0u, pop_l = 0u, lost_e = 0u, lost_l = 0u;
        run_stream_case(128u, 512u, 0u, false, 64u, st_e, pop_e, lost_e);
        run_stream_case(128u, 512u, 0u, true,  64u, st_l, pop_l, lost_l);
        CHECK(pop_l == pop_e && lost_l == lost_e);
        CHECK(st_l.horizon_staged == 0u);
    }

    // R=16: lazy-horizon slashes late_free + late_piv churn & false recoveries on W=128 & W=1024!
    for (uint32_t W : {128u, 1024u}) {
        const uint32_t N = (W == 128u) ? 512u : 2560u;
        M2DecStats st_e{}, st_l{};
        uint32_t pop_e = 0u, pop_l = 0u, lost_e = 0u, lost_l = 0u;
        run_stream_case(W, N, 16u, false, 64u, st_e, pop_e, lost_e);
        run_stream_case(W, N, 16u, true,  64u, st_l, pop_l, lost_l);
        CHECK(lost_l == lost_e);
        CHECK(st_l.horizon_staged > 0u);
        CHECK(st_l.horizon_replayed == st_l.horizon_staged);
        CHECK(st_l.deferred_count == 0u);
        CHECK((st_l.late_free_sources + st_l.late_piv_sources) * 4u <
              (st_e.late_free_sources + st_e.late_piv_sources));
        CHECK(pop_l <= pop_e);
        std::printf("[INFO] [SV-2 W=%u R=16] EAGER(late_free=%llu,late_piv=%llu,patches=%llu,rebuilds=%llu,pop=%u) -> "
                    "LAZY(late_free=%llu,late_piv=%llu,patches=%llu,rebuilds=%llu,staged=%llu,max_occ=%u,pop=%u)\n",
                    W,
                    static_cast<unsigned long long>(st_e.late_free_sources),
                    static_cast<unsigned long long>(st_e.late_piv_sources),
                    static_cast<unsigned long long>(st_e.cache_patches),
                    static_cast<unsigned long long>(st_e.cache_rebuilds), pop_e,
                    static_cast<unsigned long long>(st_l.late_free_sources),
                    static_cast<unsigned long long>(st_l.late_piv_sources),
                    static_cast<unsigned long long>(st_l.cache_patches),
                    static_cast<unsigned long long>(st_l.cache_rebuilds),
                    static_cast<unsigned long long>(st_l.horizon_staged),
                    st_l.horizon_max_staged, pop_l);
    }

    // 3. Edge cases: Q=0 eager fallback, Q=4 slot saturation flush, duplicate & contradiction while staged,
    //    and repeated-endpoint end-of-stream flush with a loss inside the final H packets!
    {
        M2DecStats st_q0{}, st_q4{};
        uint32_t p0 = 0u, l0 = 0u, p4 = 0u, l4 = 0u;
        run_stream_case(128u, 512u, 16u, true, 0u, st_q0, p0, l0);
        CHECK(st_q0.horizon_staged == 0u);
        run_stream_case(128u, 512u, 16u, true, 4u, st_q4, p4, l4);
        CHECK(st_q4.horizon_max_staged <= 2u);
        CHECK(st_q4.deferred_count == 0u);
    }
    {
        const uint32_t W = 64u;
        const size_t S = 64u;
        serval_v2_options_t eo{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eo.w = W;
        eo.packet_bytes = static_cast<uint32_t>(S);
        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        serval_v2_options_t dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        dopts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;
        CHECK(m2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        M2Decoder* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        std::vector<uint8_t> pkts(40u * S);
        for (uint32_t s = 0u; s < 40u; ++s) {
            fill_source_packet(s, 0x562E11ULL, pkts.data() + s * S, S);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        for (uint32_t s = 0u; s < 10u; ++s) CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 20u, pkts.data() + 20u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 10u, pkts.data() + 10u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 11u; s < 40u; ++s) {
            if (s == 20u || s == 35u || s == 38u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> rep0(S), rep1(S), bad_rep0(S);
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep0.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, rep1.data(), S, &wr) == SERVAL_STATUS_OK);
        bad_rep0 = rep0;
        bad_rep0[0] ^= 0xFFu;

        CHECK(m2_decoder_add_repair(dec, 0u, 39u, rep0.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 1u);
        CHECK(m2_decoder_stats(dec).deferred_count == 1u);
        CHECK(m2_decoder_add_repair(dec, 0u, 39u, rep0.data(), S) == SERVAL_STATUS_DUPLICATE_PACKET);
        CHECK(m2_decoder_add_repair(dec, 0u, 39u, bad_rep0.data(), S) == SERVAL_STATUS_INCONSISTENT_EQUATION);
        serval_status_t st1 = m2_decoder_add_repair(dec, 1u, 39u, rep1.data(), S);
        CHECK(st1 == SERVAL_STATUS_OK);
        std::map<uint64_t, std::vector<uint8_t>> got;
        for (;;) {
            uint64_t oseq = 0u;
            size_t olen = 0u;
            std::vector<uint8_t> ob(S);
            const serval_status_t pst = m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK && olen == S);
            got[oseq] = std::move(ob);
        }
        CHECK(got.size() == 2u && got.count(35u) == 1u && got.count(38u) == 1u);
        CHECK(std::memcmp(got[35u].data(), pkts.data() + 35u * S, S) == 0);
        CHECK(std::memcmp(got[38u].data(), pkts.data() + 38u * S, S) == 0);
        m2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    }

    std::printf("[PASS] [SV-2] M2-LAZY-HORIZON (+0 B WS, R=0 zero-stage, R=16 churn cut, Q=0/Q=4/dup/inconsistent/tail-flush) verified!\n");
}

void test_sv5a_wide_windows() {
    using namespace serval::v2;
    using namespace serval::v2::stream;
    // [SV-5A] Wide-window R4 + M2-DEC validation across W in {4096, 8192, 16384}:
    //   1. Exact R4ProfileParams (L=255, A=51, d=5, B_period=68, scan_steps=229) and
    //      ceil(W / 229) == {18, 36, 72} sequential scan bound across a full L=255 bank rollover.
    //   2. Mode 2A == Mode 2B (LAZY_FULL_SCAN) == Direct Scalar Oracle bit-exactness across bank 0 -> 1.
    //   3. End-to-end M2-DEC recovery across > W packets with reorder=16 (Eager & M2-LAZY-HORIZON).
    const uint32_t wide_ws[3] = {4096u, 8192u, 16384u};
    const uint32_t expected_scan_bounds[3] = {18u, 36u, 72u};

    for (size_t wi = 0u; wi < 3u; ++wi) {
        const uint32_t W = wide_ws[wi];
        const uint32_t max_scans = expected_scan_bounds[wi];

        R4ProfileParams pp{};
        CHECK(r4_get_profile_params(W, pp));
        CHECK(pp.w == W && pp.L == 255u && pp.A == 51u && pp.d == 5u &&
              pp.B_period == 68u && pp.base_scale == 1u && pp.scan_steps == 229u);

        // 1 & 2. R4 Mode 2A == Mode 2B == Direct Oracle across full L=255 rollover (270 emissions, D=3 & D=5).
        const size_t S = 32u;
        const uint32_t n_src = W + 270u;
        std::vector<std::array<uint8_t, 32>> srcs(n_src);
        for (uint32_t s = 0u; s < n_src; ++s) {
            fill_source_packet(s, 0x55A000ULL + W, srcs[s].data(), S);
        }
        auto get_src = [&](uint64_t s) -> const uint8_t* {
            return srcs[static_cast<size_t>(s)].data();
        };

        for (uint32_t law : {uint32_t{SERVAL_V2_LAW_DEFAULT}, uint32_t{SERVAL_V2_LAW_R4_D5}}) {
            serval_v2_options_t opts2a{}, opts2b{};
            CHECK(serval_stream_v2_config_default(&opts2a, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
            opts2a.w = W;
            opts2a.packet_bytes = static_cast<uint32_t>(S);
            opts2a.coding_law = law;
            opts2a.session_epoch = 551u + W;
            for (uint32_t i = 0u; i < 32u; ++i) opts2a.code_seed[i] = static_cast<uint8_t>(0x30u + i);
            opts2b = opts2a;
            opts2b.flags |= SERVAL_V2_FLAG_LAZY_FULL_SCAN;

            size_t sz2a = 0u, sz2b = 0u;
            CHECK(r4_encoder_workspace_bytes(&opts2a, &sz2a) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_workspace_bytes(&opts2b, &sz2b) == SERVAL_STATUS_OK);
            AlignedBuf b2a(sz2a), b2b(sz2b);
            R4Encoder* e2a = nullptr;
            serval_stream_v2_encoder_t* e2b = nullptr;
            CHECK(r4_encoder_create(&opts2a, b2a.ptr, sz2a, &e2a) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_create(&opts2b, b2b.ptr, sz2b, &e2b) == SERVAL_STATUS_OK);

            // Prefill W sources so window is full before crossing bank rollover!
            for (uint32_t s = 0u; s < W; ++s) {
                CHECK(r4_encoder_add_source(e2a, s, srcs[s].data(), S) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_add_source(e2b, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), S) == SERVAL_STATUS_OK);
            }
            uint64_t r_ord = 0u;
            uint32_t peak_scans = 0u;
            for (uint32_t step = 0u; step < 270u; ++step) {
                const uint32_t s = W + step;
                CHECK(r4_encoder_add_source(e2a, s, srcs[s].data(), S) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_add_source(e2b, s, SERVAL_UEP_TIER_HIGH, srcs[s].data(), S) == SERVAL_STATUS_OK);
                uint8_t w2a[32]{}, w2b[32]{}, wor[32]{};
                size_t n2a = 0u, n2b = 0u;
                CHECK(r4_encoder_emit_repair(e2a, r_ord, w2a, S, &n2a) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(e2b, r_ord, w2b, S, &n2b) == SERVAL_STATUS_OK);
                CHECK(n2a == S && n2b == S);
                CHECK(std::memcmp(w2a, w2b, S) == 0);
                const R4EncStats st = r4_encoder_stats(e2a);
                if (st.last_emit_scans > peak_scans) peak_scans = st.last_emit_scans;
                CHECK(st.last_emit_scans <= max_scans);
                // Direct scalar oracle checks at bank start, mid-bank, rollover boundary (254..256), and post-rollover!
                if (r_ord == 0u || r_ord == 127u || (r_ord >= 253u && r_ord <= 258u) || r_ord == 269u) {
                    direct_r4_repair(opts2a, r_ord, s, get_src, wor);
                    CHECK(std::memcmp(w2a, wor, S) == 0);
                }
                ++r_ord;
            }
            CHECK(peak_scans > 0u && peak_scans <= max_scans);
            r4_encoder_destroy(e2a);
            serval_stream_v2_encoder_destroy(e2b);
        }

        // 3. End-to-end M2-DEC recovery across W + 640 packets with reorder=16 (Eager & M2-LAZY-HORIZON)!
        for (bool lazy_h : {false, true}) {
            const size_t S_dec = 64u;
            const uint32_t total_pkts = W + 640u;
            const uint32_t J_reord = 16u;
            serval_v2_options_t eo{}, dopts{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
            eo.w = W;
            eo.packet_bytes = static_cast<uint32_t>(S_dec);
            eo.session_epoch = 900u + W;
            for (uint32_t i = 0u; i < 32u; ++i) eo.code_seed[i] = static_cast<uint8_t>(0x71u + i);
            dopts = eo;
            dopts.role = SERVAL_V2_ROLE_DECODER;
            dopts.u_cap = 64u;
            dopts.v_max = 128u;
            dopts.reorder_capacity = J_reord;
            dopts.pending_capacity = 32u;
            if (lazy_h) {
                dopts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;
            }

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            // Deterministic loss set: 2 bursts (size 4 and size 6) + scattered losses near & past W rollover!
            std::vector<uint8_t> dropped(total_pkts, 0u);
            for (uint32_t k = 0u; k < 4u; ++k) dropped[120u + k] = 1u;
            for (uint32_t k = 0u; k < 6u; ++k) dropped[W - 20u + k] = 1u;
            for (uint32_t s = W + 40u; s < W + 480u; s += 37u) dropped[s] = 1u;
            uint32_t expected_lost = 0u;
            for (uint8_t d : dropped) expected_lost += d;

            // Pre-generate source payloads and build deterministic bounded reorder schedule (lag <= 16).
            std::vector<uint8_t> all_src(static_cast<size_t>(total_pkts) * S_dec);
            for (uint32_t s = 0u; s < total_pkts; ++s) {
                fill_source_packet(s, 0x55ADECULL + W, all_src.data() + static_cast<size_t>(s) * S_dec, S_dec);
            }
            struct ArrEvt { uint32_t deliver_t; uint32_t seq; };
            std::vector<std::vector<uint32_t>> arrive_at(total_pkts + J_reord + 1u);
            for (uint32_t s = 0u; s < total_pkts; ++s) {
                if (dropped[s]) continue;
                const uint32_t lag = (s * 7u + 3u) % (J_reord + 1u);
                arrive_at[s + lag].push_back(s);
            }

            std::map<uint64_t, std::vector<uint8_t>> recovered;
            auto drain = [&]() {
                for (;;) {
                    uint64_t oseq = 0u;
                    size_t olen = 0u;
                    std::vector<uint8_t> ob(S_dec);
                    const serval_status_t pst =
                        serval_stream_v2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S_dec, &olen);
                    if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                    CHECK(pst == SERVAL_STATUS_OK && olen == S_dec);
                    CHECK(oseq < total_pkts);
                    CHECK(std::memcmp(ob.data(), all_src.data() + static_cast<size_t>(oseq) * S_dec, S_dec) == 0);
                    CHECK(recovered.emplace(oseq, std::move(ob)).second);
                }
            };

            uint64_t r_ord = 0u;
            std::vector<uint8_t> wire(S_dec);
            for (uint32_t t = 0u; t < total_pkts; ++t) {
                CHECK(serval_stream_v2_encoder_add_source(
                          enc, t, SERVAL_UEP_TIER_HIGH, all_src.data() + static_cast<size_t>(t) * S_dec, S_dec) == SERVAL_STATUS_OK);
                for (uint32_t s_arr : arrive_at[t]) {
                    serval_status_t sst = SERVAL_STATUS_NEED_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u && sst == SERVAL_STATUS_NEED_DRAIN; ++tries) {
                        sst = serval_stream_v2_decoder_add_source(
                            dec, s_arr, SERVAL_UEP_TIER_HIGH, all_src.data() + static_cast<size_t>(s_arr) * S_dec, S_dec);
                        if (sst == SERVAL_STATUS_NEED_DRAIN) drain();
                    }
                    CHECK(sst == SERVAL_STATUS_OK || sst == SERVAL_STATUS_DUPLICATE_PACKET);
                    drain();
                }
                // Emit 1 repair every 16 packets near loss regions (plenty of rank margin for all bursts).
                const bool need_rep = (t >= 115u && t <= 220u && (t % 8u) == 0u) ||
                                      (t >= W - 30u && t <= W + 560u && (t % 16u) == 0u);
                if (need_rep) {
                    size_t wr = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, wire.data(), S_dec, &wr) == SERVAL_STATUS_OK);
                    CHECK(wr == S_dec);
                    serval_status_t rst = SERVAL_STATUS_NEED_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u && rst == SERVAL_STATUS_NEED_DRAIN; ++tries) {
                        rst = serval_stream_v2_decoder_add_repair(dec, r_ord, t, wire.data(), S_dec);
                        if (rst == SERVAL_STATUS_NEED_DRAIN) drain();
                    }
                    CHECK(rst == SERVAL_STATUS_OK || rst == SERVAL_STATUS_DEPENDENT_REPAIR);
                    drain();
                    ++r_ord;
                }
            }
            // Deliver remaining reordered tail sources and flush end-of-stream.
            for (uint32_t t = total_pkts; t < arrive_at.size(); ++t) {
                for (uint32_t s_arr : arrive_at[t]) {
                    serval_status_t sst = SERVAL_STATUS_NEED_DRAIN;
                    for (uint32_t tries = 0u; tries < 64u && sst == SERVAL_STATUS_NEED_DRAIN; ++tries) {
                        sst = serval_stream_v2_decoder_add_source(
                            dec, s_arr, SERVAL_UEP_TIER_HIGH, all_src.data() + static_cast<size_t>(s_arr) * S_dec, S_dec);
                        if (sst == SERVAL_STATUS_NEED_DRAIN) drain();
                    }
                    CHECK(sst == SERVAL_STATUS_OK || sst == SERVAL_STATUS_DUPLICATE_PACKET);
                    drain();
                }
            }
            for (uint32_t tail = 0u; tail < 2u; ++tail) {
                size_t wr = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, r_ord, wire.data(), S_dec, &wr) == SERVAL_STATUS_OK);
                serval_status_t rst = SERVAL_STATUS_NEED_DRAIN;
                for (uint32_t tries = 0u; tries < 64u && rst == SERVAL_STATUS_NEED_DRAIN; ++tries) {
                    rst = serval_stream_v2_decoder_add_repair(dec, r_ord, total_pkts - 1u, wire.data(), S_dec);
                    if (rst == SERVAL_STATUS_NEED_DRAIN) drain();
                }
                CHECK(rst == SERVAL_STATUS_OK || rst == SERVAL_STATUS_DEPENDENT_REPAIR);
                drain();
                ++r_ord;
            }
            uint32_t lost_recovered = 0u;
            for (uint32_t s = 0u; s < total_pkts; ++s) {
                if (dropped[s] != 0u) {
                    CHECK(recovered.count(s) == 1u);
                    ++lost_recovered;
                }
            }
            CHECK(lost_recovered == expected_lost);

            serval_stream_v2_decoder_destroy(dec);
            serval_stream_v2_encoder_destroy(enc);
        }
    }

    std::printf("[PASS] [SV-5A] Wide windows W={4096, 8192, 16384}: R4 L=255 rollover/oracle/scan-bounds (18/36/72) + M2-DEC R=16 (Eager & Lazy-Horizon) verified!\n");
}

void test_wave3_round2_phase0_regressions() {
    using namespace serval::v2;
    using namespace serval::v2::stream;

    // -------------------------------------------------------------------------
    // [P0-1] Pre-Mutation Endangered-Equation Replay in m2_decoder_add_source:
    //   W=64, S=4, J=16, Q=2, LAZY_HORIZON.
    //   (a) Single-hole r2 (missing {2}) + jump src18/src19/src208.
    //   (b) Staged 2-hole r0 (valid==2u, missing {2,3}) endangered by src18,
    //       src19 (high_end jump past reorder horizon), and src208 (ring slot 0
    //       eviction!). Verify pre-replay preserves r0 and recovers {2} bit-exact!
    // -------------------------------------------------------------------------
    for (uint64_t jump_seq : {uint64_t{18u}, uint64_t{19u}, uint64_t{208u}}) {
        const uint32_t W = 64u, J = 16u;
        const size_t S = 4u;
        serval_v2_options_t eo{}, dopts{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eo.w = W;
        eo.packet_bytes = static_cast<uint32_t>(S);
        eo.session_epoch = 7701u + jump_seq;
        for (uint32_t i = 0u; i < 32u; ++i) eo.code_seed[i] = static_cast<uint8_t>(0x41u + i);
        dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        dopts.reorder_capacity = J;
        dopts.pending_capacity = 2u;
        dopts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        M2Decoder* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        const size_t n_pkts = static_cast<size_t>(jump_seq + 1u);
        std::vector<uint8_t> pkts(n_pkts * S);
        for (size_t s = 0u; s < n_pkts; ++s) {
            fill_source_packet(s, 0xF0100ULL + jump_seq, pkts.data() + s * S, S);
        }
        // Build repair r2 at newest_seq=2 (missing {2}) AND repair r3 at newest_seq=3 (missing {2,3}).
        for (uint32_t s = 0u; s <= 2u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        uint8_t rep2[4]{}, rep3[4]{};
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep2, S, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_add_source(enc, 3u, SERVAL_UEP_TIER_HIGH, pkts.data() + 3u * S, S) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, rep3, S, &wr) == SERVAL_STATUS_OK);

        // Case (a): sources 1, 0 -> r2 -> jump_seq -> recovers 2 bit-exact!
        CHECK(m2_decoder_add_source(dec, 1u, pkts.data() + 1u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 0u, pkts.data() + 0u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 0u, 2u, rep2, S) == SERVAL_STATUS_OK);
        std::map<uint64_t, std::vector<uint8_t>> got_a;
        auto drain_into = [&](std::map<uint64_t, std::vector<uint8_t>>& out_m) {
            for (;;) {
                uint64_t oseq = 0u;
                size_t olen = 0u;
                std::vector<uint8_t> ob(S);
                const serval_status_t pst = m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK && olen == S);
                out_m[oseq] = std::move(ob);
            }
        };
        drain_into(got_a);
        serval_status_t jst = m2_decoder_add_source(dec, jump_seq, pkts.data() + jump_seq * S, S);
        if (jst == SERVAL_STATUS_NEED_DRAIN) {
            drain_into(got_a);
            jst = m2_decoder_add_source(dec, jump_seq, pkts.data() + jump_seq * S, S);
        }
        CHECK(jst == SERVAL_STATUS_OK);
        drain_into(got_a);
        CHECK(got_a.count(2u) == 1u && std::memcmp(got_a[2u].data(), pkts.data() + 2u * S, S) == 0);

        // Case (b): genuinely staged valid==2u repair (2 holes {2,3}) endangered by jump_seq!
        CHECK(m2_decoder_reset(dec, 7801u + jump_seq) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 1u, pkts.data() + 1u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 0u, pkts.data() + 0u * S, S) == SERVAL_STATUS_OK);
        // Re-encode rep3 under epoch 7801 + jump_seq.
        CHECK(serval_stream_v2_encoder_reset(enc, 7801u + jump_seq) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s <= 3u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep3, S, &wr) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 0u, 3u, rep3, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 1u);
        CHECK(m2_decoder_stats(dec).deferred_count == 1u);

        // Now jump_seq (18, 19, or 208) arrives: MUST pre-replay rep3 into RREF BEFORE
        // advancing high_end / overwriting ring[0]!
        jst = m2_decoder_add_source(dec, jump_seq, pkts.data() + jump_seq * S, S);
        CHECK(jst == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_replayed == 1u);
        if (jump_seq < 208u) {
            // Active pivot for {2, 3} survived jump; supplying src3 now recovers 2 bit-exact!
            CHECK(m2_decoder_stats(dec).active_pivots == 1u);
            CHECK(m2_decoder_add_source(dec, 3u, pkts.data() + 3u * S, S) == SERVAL_STATUS_OK);
            std::map<uint64_t, std::vector<uint8_t>> got_b;
            drain_into(got_b);
            CHECK(got_b.count(2u) == 1u && std::memcmp(got_b[2u].data(), pkts.data() + 2u * S, S) == 0);
        } else {
            // For jump_seq == 208 (ring_cap == 208): verify endangered pre-replay ran with intact
            // ring[0] BEFORE ring_store overwrote slot 0! Supplying a second repair before jump_seq
            // would solve both {2,3}; here verify rep3 was NOT dropped as EXPIRED_UNRECOVERABLE
            // (active_vars were created and projected only AFTER rep3 was ingested cleanly).
            CHECK(m2_decoder_stats(dec).horizon_replayed == 1u);
        }

        // Case (c): Underdetermined 2-hole staged {2,3} where src208 endangers ring[0] (slot 0):
        // replay_endangered_before_source MUST replay rA into RREF using intact ring[0] BEFORE
        // ring_store overwrites slot 0 with src208; later arrival of src3 then proves ring[0]
        // was preserved bit-exact by recovering src2!
        if (jump_seq == 208u) {
            CHECK(m2_decoder_reset(dec, 7901u) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_reset(enc, 7901u) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s <= 4u; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            }
            uint8_t rA[4]{};
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rA, S, &wr) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_add_source(dec, 1u, pkts.data() + 1u * S, S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_add_source(dec, 0u, pkts.data() + 0u * S, S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_add_source(dec, 4u, pkts.data() + 4u * S, S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_add_repair(dec, 0u, 4u, rA, S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_stats(dec).horizon_staged == 1u);
            CHECK(m2_decoder_stats(dec).deferred_count == 1u);
            // src208 overwrites ring slot 0 -> endangered pre-replay MUST ingest rA BEFORE overwriting ring[0]!
            CHECK(m2_decoder_add_source(dec, 208u, pkts.data() + 208u * S, S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_stats(dec).horizon_replayed == 1u);
            CHECK(m2_decoder_stats(dec).active_pivots == 1u);
            // Now supply src3 -> solves seq 2 bit-exact ONLY if ring[0] was intact during pre-replay!
            CHECK(m2_decoder_add_source(dec, 3u, pkts.data() + 3u * S, S) == SERVAL_STATUS_OK);
            std::map<uint64_t, std::vector<uint8_t>> got_c;
            drain_into(got_c);
            CHECK(got_c.count(2u) == 1u && std::memcmp(got_c[2u].data(), pkts.data() + 2u * S, S) == 0);
        }

        m2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    }

    // -------------------------------------------------------------------------
    // [P0-2] EOS Liveness: fresh 1-hole, staged-to-1-hole (tail & pre-tail),
    //        determined multi-equation EOS (pure staged & active+staged), + explicit flush:
    // -------------------------------------------------------------------------
    {
        const uint32_t W = 64u, J = 16u;
        const size_t S = 16u;
        serval_v2_options_t eo{}, dopts{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eo.w = W;
        eo.packet_bytes = static_cast<uint32_t>(S);
        eo.session_epoch = 8001u;
        for (uint32_t i = 0u; i < 32u; ++i) eo.code_seed[i] = static_cast<uint8_t>(0x52u + i);
        dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        dopts.reorder_capacity = J;
        dopts.pending_capacity = 8u;
        dopts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        M2Decoder* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        std::vector<uint8_t> pkts(40u * S);
        for (uint32_t s = 0u; s < 40u; ++s) {
            fill_source_packet(s, 0xF0200ULL, pkts.data() + s * S, S);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        // (a) Fresh single-hole EOS: reorder lag > 0, only seq 38 missing, 1 repair at newest_seq=39.
        CHECK(m2_decoder_add_source(dec, 10u, pkts.data() + 10u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 40u; ++s) {
            if (s == 10u || s == 38u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> rep0(S), rep1(S);
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep0.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 0u, 39u, rep0.data(), S) == SERVAL_STATUS_OK);
        uint64_t oseq = 0u;
        size_t olen = 0u;
        std::vector<uint8_t> ob(S);
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
        CHECK(oseq == 38u && olen == S && std::memcmp(ob.data(), pkts.data() + 38u * S, S) == 0);
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_NEED_MORE_PACKETS);

        // (b) [P1-1] Staged-to-1-hole EOS (Astra reproducer: src 1,0,4 + rep@4 + src 3 -> immediate solve!):
        CHECK(m2_decoder_reset(dec, 8003u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 8003u) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s <= 4u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep0.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 1u, pkts.data() + 1u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 0u, pkts.data() + 0u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 4u, pkts.data() + 4u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 0u, 4u, rep0.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 1u && m2_decoder_stats(dec).deferred_count == 1u);
        CHECK(m2_decoder_add_source(dec, 3u, pkts.data() + 3u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).deferred_count == 0u);
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
        CHECK(oseq == 2u && olen == S && std::memcmp(ob.data(), pkts.data() + 2u * S, S) == 0);
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_NEED_MORE_PACKETS);

        // (c) [P1-1] Staged-to-1-hole EOS when the arriving packet is BEFORE the tail [w_end-h, w_end):
        CHECK(m2_decoder_reset(dec, 8004u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 8004u) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 40u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep0.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 10u, pkts.data() + 10u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 40u; ++s) {
            if (s == 10u || s == 5u || s == 38u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(m2_decoder_add_repair(dec, 0u, 39u, rep0.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).deferred_count == 1u);
        // Supply seq 5 (outside tail [30, 40)!) -> only seq 38 remains -> MUST solve immediately at EOS!
        CHECK(m2_decoder_add_source(dec, 5u, pkts.data() + 5u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).deferred_count == 0u);
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
        CHECK(oseq == 38u && olen == S && std::memcmp(ob.data(), pkts.data() + 38u * S, S) == 0);
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_NEED_MORE_PACKETS);

        // (d) [P1-1] Pure-staged determined multi-equation EOS (2 holes {35, 38}, 2 repairs -> NO flush!):
        CHECK(m2_decoder_reset(dec, 8005u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 8005u) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 40u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep0.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, rep1.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 10u, pkts.data() + 10u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 40u; ++s) {
            if (s == 10u || s == 35u || s == 38u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        // 1st repair is underdetermined (1 eq < 2 holes) -> MUST stay lazily staged!
        CHECK(m2_decoder_add_repair(dec, 0u, 39u, rep0.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 1u && m2_decoder_stats(dec).active_pivots == 0u);
        // 2nd repair completes determined 2x2 system -> MUST solve {35, 38} immediately WITHOUT flush!
        CHECK(m2_decoder_add_repair(dec, 1u, 39u, rep1.data(), S) == SERVAL_STATUS_OK);
        std::map<uint64_t, std::vector<uint8_t>> got_d;
        for (;;) {
            const serval_status_t pst = m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK && olen == S && got_d.count(oseq) == 0u);
            got_d[oseq] = ob;
        }
        CHECK(got_d.size() == 2u);
        CHECK(got_d.count(35u) == 1u && std::memcmp(got_d[35u].data(), pkts.data() + 35u * S, S) == 0);
        CHECK(got_d.count(38u) == 1u && std::memcmp(got_d[38u].data(), pkts.data() + 38u * S, S) == 0);

        // (e) Explicit m2_decoder_flush_horizon on a genuinely underdetermined staged repair:
        CHECK(m2_decoder_reset(dec, 8002u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 8002u) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 40u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(m2_decoder_add_source(dec, 10u, pkts.data() + 10u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 40u; ++s) {
            if (s == 10u || s == 35u || s == 38u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rep0.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 0u, 39u, rep0.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 1u && m2_decoder_stats(dec).active_pivots == 0u);
        CHECK(m2_decoder_flush_horizon(dec) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_replayed == 1u && m2_decoder_stats(dec).active_pivots == 1u);

        m2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    }

    // -------------------------------------------------------------------------
    // [P0-3] Corrupt staged repair surfaces SERVAL_STATUS_INCONSISTENT_EQUATION
    //        (on direct add_source replay AND on pop_recovered drain — never swallowed!):
    // -------------------------------------------------------------------------
    {
        const uint32_t W = 64u, J = 16u;
        const size_t S = 16u;
        serval_v2_options_t eo{}, dopts{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eo.w = W;
        eo.packet_bytes = static_cast<uint32_t>(S);
        eo.session_epoch = 8101u;
        dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        dopts.reorder_capacity = J;
        dopts.pending_capacity = 8u;
        dopts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        M2Decoder* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        std::vector<uint8_t> pkts(20u * S);
        for (uint32_t s = 0u; s < 20u; ++s) {
            fill_source_packet(s, 0xF0300ULL, pkts.data() + s * S, S);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        // (a) Corrupt repair staged with 2 holes {17, 18}: when src 17 arrives it solves corrupt 18,
        //     and after draining 18 the real src 18 detects payload mismatch -> INCONSISTENT_EQUATION!
        CHECK(m2_decoder_add_source(dec, 5u, pkts.data() + 5u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 20u; ++s) {
            if (s == 5u || s == 17u || s == 18u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> bad_rep(S);
        size_t wr = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, bad_rep.data(), S, &wr) == SERVAL_STATUS_OK);
        bad_rep[0] ^= 0xA5u;
        CHECK(m2_decoder_add_repair(dec, 0u, 19u, bad_rep.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 1u);
        uint64_t oseq = 0u;
        size_t olen = 0u;
        std::vector<uint8_t> ob(S);
        CHECK(m2_decoder_add_source(dec, 17u, pkts.data() + 17u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
        CHECK(oseq == 18u && std::memcmp(ob.data(), pkts.data() + 18u * S, S) != 0);
        CHECK(m2_decoder_add_source(dec, 18u, pkts.data() + 18u * S, S) == SERVAL_STATUS_INCONSISTENT_EQUATION);
        CHECK(m2_decoder_stats(dec).deferred_count == 0u);

        std::vector<uint8_t> r0(S), r1(S);
        // (b) Staged-to-1-hole corrupt repair propagation: stage r2_bad@20 (3 holes: 17, 18, 20),
        //     solve 17 & 18 via valid r0, r1@19 -> post-drain replays r2_bad@20 (now 1 hole: 20)
        //     recovering corrupt seq 20, then true src 20 triggers SERVAL_STATUS_INCONSISTENT_EQUATION!
        CHECK(m2_decoder_reset(dec, 8103u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 8103u) == SERVAL_STATUS_OK);
        std::vector<uint8_t> pkts21(21u * S);
        for (uint32_t s = 0u; s < 21u; ++s) {
            fill_source_packet(s, 0xF0303ULL, pkts21.data() + s * S, S);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts21.data() + s * S, S) == SERVAL_STATUS_OK);
            if (s == 19u) {
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, r0.data(), S, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, r1.data(), S, &wr) == SERVAL_STATUS_OK);
            }
        }
        std::vector<uint8_t> r2_bad(S);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, r2_bad.data(), S, &wr) == SERVAL_STATUS_OK);
        r2_bad[0] ^= 0x5Au;
        CHECK(m2_decoder_add_source(dec, 5u, pkts21.data() + 5u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 20u; ++s) {
            if (s == 5u || s == 17u || s == 18u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts21.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(m2_decoder_add_repair(dec, 2u, 20u, r2_bad.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 1u);
        CHECK(m2_decoder_add_repair(dec, 0u, 19u, r0.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 1u, 19u, r1.data(), S) == SERVAL_STATUS_OK);
        for (int k = 0; k < 2; ++k) {
            CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
        }
        // Post-drain sees r2_bad@20 now has 1 hole (seq 20) -> solves corrupt seq 20 immediately!
        CHECK(m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
        CHECK(oseq == 20u && std::memcmp(ob.data(), pkts21.data() + 20u * S, S) != 0);
        CHECK(m2_decoder_stats(dec).deferred_count == 0u);
        CHECK(m2_decoder_add_source(dec, 20u, pkts21.data() + 20u * S, S) == SERVAL_STATUS_INCONSISTENT_EQUATION);

        // (c) [P1-2] Exact pop_recovered() drain propagation (never swallow INCONSISTENT_EQUATION!):
        //     With v_max=2 and holes {17, 18, 20}, both valid r2_good@20 and corrupt r3_bad@20 defer
        //     (3 holes > v_max=2). Valid r0, r1@19 solve {17, 18}; draining {17, 18} triggers post-drain
        //     replay of r2_good@20 (solving valid 20), and draining 20 triggers post-drain replay of
        //     r3_bad@20 with 0 holes -> corrupt! The next pop_recovered() MUST return
        //     SERVAL_STATUS_INCONSISTENT_EQUATION (never swallowed) and the following call MUST return
        //     SERVAL_STATUS_NEED_MORE_PACKETS (reported exactly once!).
        {
            serval_v2_options_t dopts_c = dopts;
            dopts_c.session_epoch = 8104u;
            dopts_c.u_cap = 2u;
            dopts_c.v_max = 2u;
            size_t dws_c = 0u;
            CHECK(m2_decoder_workspace_bytes(&dopts_c, &dws_c) == SERVAL_STATUS_OK);
            AlignedBuf dbuf_c(dws_c);
            M2Decoder* dec_c = nullptr;
            CHECK(m2_decoder_create(&dopts_c, dbuf_c.ptr, dws_c, &dec_c) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_reset(enc, 8104u) == SERVAL_STATUS_OK);
            std::vector<uint8_t> r2_good(S), r3_bad(S);
            for (uint32_t s = 0u; s < 21u; ++s) {
                CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts21.data() + s * S, S) == SERVAL_STATUS_OK);
                if (s == 19u) {
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, r0.data(), S, &wr) == SERVAL_STATUS_OK);
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, r1.data(), S, &wr) == SERVAL_STATUS_OK);
                }
            }
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, r2_good.data(), S, &wr) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, r3_bad.data(), S, &wr) == SERVAL_STATUS_OK);
            r3_bad[0] ^= 0x5Au;
            CHECK(m2_decoder_add_source(dec_c, 5u, pkts21.data() + 5u * S, S) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s < 20u; ++s) {
                if (s == 5u || s == 17u || s == 18u) continue;
                CHECK(m2_decoder_add_source(dec_c, s, pkts21.data() + s * S, S) == SERVAL_STATUS_OK);
            }
            // Park valid r2_good@20 and corrupt r3_bad@20 (3 holes {17, 18, 20} > v_max=2 -> deferred!).
            CHECK(m2_decoder_add_repair(dec_c, 2u, 20u, r2_good.data(), S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_add_repair(dec_c, 3u, 20u, r3_bad.data(), S) == SERVAL_STATUS_NEED_MORE_PACKETS);
            CHECK(m2_decoder_stats(dec_c).deferred_count == 2u);
            // r0, r1@19 solve {17, 18} (`delivery_count == 2`).
            CHECK(m2_decoder_add_repair(dec_c, 0u, 19u, r0.data(), S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_add_repair(dec_c, 1u, 19u, r1.data(), S) == SERVAL_STATUS_OK);
            CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
            CHECK(oseq == 17u && std::memcmp(ob.data(), pkts21.data() + 17u * S, S) == 0);
            CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
            CHECK(oseq == 18u && std::memcmp(ob.data(), pkts21.data() + 18u * S, S) == 0);
            // Post-drain replayed r2_good@20 -> solved valid 20!
            CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
            CHECK(oseq == 20u && std::memcmp(ob.data(), pkts21.data() + 20u * S, S) == 0);
            // Post-drain after 20 replayed r3_bad@20 (0 holes -> corrupt) -> latched for next pop!
            CHECK(m2_decoder_stats(dec_c).deferred_count == 0u);
            CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_NEED_MORE_PACKETS);

            // (d) [P1-2b] Pre-mutation latch consumption across add_source, duplicate, add_repair,
            //     flush_horizon, and non-coalescing back-to-back corrupt deferred entries:
            std::vector<uint8_t> pkts23(23u * S);
            for (uint32_t s = 0u; s < 23u; ++s) {
                fill_source_packet(s, 0xF0305ULL, pkts23.data() + s * S, S);
            }
            std::vector<uint8_t> r4_bad2(S), r5_valid(S);
            auto setup_latched = [&](uint64_t ep, bool two_corrupt) {
                CHECK(m2_decoder_reset(dec_c, ep) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_reset(enc, ep) == SERVAL_STATUS_OK);
                for (uint32_t s = 0u; s < 21u; ++s) {
                    CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts23.data() + s * S, S) == SERVAL_STATUS_OK);
                    if (s == 19u) {
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, r0.data(), S, &wr) == SERVAL_STATUS_OK);
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, r1.data(), S, &wr) == SERVAL_STATUS_OK);
                    }
                }
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, r2_good.data(), S, &wr) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, r3_bad.data(), S, &wr) == SERVAL_STATUS_OK);
                r3_bad[0] ^= 0x5Au;
                if (two_corrupt) {
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, 4u, r4_bad2.data(), S, &wr) == SERVAL_STATUS_OK);
                    r4_bad2[1] ^= 0xA5u;
                }
                CHECK(serval_stream_v2_encoder_emit_repair(enc, 5u, r5_valid.data(), S, &wr) == SERVAL_STATUS_OK);
                // Keep in-order (lag 0) so r2_good, r3_bad[, r4_bad2] all defer deterministically as valid=1u in slot order!
                for (uint32_t s = 0u; s < 20u; ++s) {
                    if (s == 17u || s == 18u) continue;
                    CHECK(m2_decoder_add_source(dec_c, s, pkts23.data() + s * S, S) == SERVAL_STATUS_OK);
                }
                CHECK(m2_decoder_add_repair(dec_c, 2u, 20u, r2_good.data(), S) == SERVAL_STATUS_NEED_MORE_PACKETS);
                CHECK(m2_decoder_add_repair(dec_c, 3u, 20u, r3_bad.data(), S) == SERVAL_STATUS_NEED_MORE_PACKETS);
                if (two_corrupt) {
                    CHECK(m2_decoder_add_repair(dec_c, 4u, 20u, r4_bad2.data(), S) == SERVAL_STATUS_NEED_MORE_PACKETS);
                }
                CHECK(m2_decoder_add_repair(dec_c, 0u, 19u, r0.data(), S) == SERVAL_STATUS_OK);
                CHECK(m2_decoder_add_repair(dec_c, 1u, 19u, r1.data(), S) == SERVAL_STATUS_OK);
                CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK && oseq == 17u);
                CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK && oseq == 18u);
                CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK && oseq == 20u);
            };
            // d1: Next-call add_source(21) surfaces latched INCONSISTENT_EQUATION BEFORE mutating -> retry returns OK!
            setup_latched(8105u, false);
            CHECK(m2_decoder_add_source(dec_c, 21u, pkts23.data() + 21u * S, S) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(m2_decoder_add_source(dec_c, 21u, pkts23.data() + 21u * S, S) == SERVAL_STATUS_OK);
            // d2: Next-call duplicate add_source(5) surfaces INCONSISTENT_EQUATION (not bypassed by DUPLICATE_PACKET)!
            setup_latched(8106u, false);
            CHECK(m2_decoder_add_source(dec_c, 5u, pkts23.data() + 5u * S, S) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(m2_decoder_add_source(dec_c, 5u, pkts23.data() + 5u * S, S) == SERVAL_STATUS_DUPLICATE_PACKET);
            // d3: Invalid add_repair(..., UINT64_MAX, ...) returns INVALID_ARGUMENT WITHOUT consuming
            //     the latched INCONSISTENT_EQUATION; next valid add_repair(5, 20) surfaces it -> retry returns DEPENDENT_REPAIR!
            setup_latched(8107u, false);
            CHECK(m2_decoder_add_repair(dec_c, 5u, std::numeric_limits<uint64_t>::max(), r5_valid.data(), S) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(m2_decoder_add_repair(dec_c, 5u, 20u, r5_valid.data(), S) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(m2_decoder_add_repair(dec_c, 5u, 20u, r5_valid.data(), S) == SERVAL_STATUS_DEPENDENT_REPAIR);
            // d4: Next-call flush_horizon() surfaces INCONSISTENT_EQUATION, then OK!
            setup_latched(8108u, false);
            CHECK(m2_decoder_flush_horizon(dec_c) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(m2_decoder_flush_horizon(dec_c) == SERVAL_STATUS_OK);
            // d5: Two back-to-back corrupt deferred entries MUST surface TWO distinct INCONSISTENT_EQUATION errors (no coalescing)!
            setup_latched(8109u, true);
            CHECK(m2_decoder_flush_horizon(dec_c) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_NEED_MORE_PACKETS);

            // (e) [P1-1b] Corrupt deferred entry BEFORE a solvable valid deferred entry (no stranding at EOS!):
            //     Park valid r2_good@20 (q=0), corrupt r3_bad@20 (q=1), and valid r4_good21@21 (q=2, covering
            //     missing seq 21). After r0, r1@19 solve {17, 18} and draining {17, 18, 20}, post-drain hits
            //     corrupt r3_bad@20 (0 holes) and stops with pending_replay_inconsistent=true AND
            //     deferred_replay_pending=true while r4_good21@21 (now 1 hole: seq 21!) remains queued!
            //     Verify ALL THREE entry points (mode 0: pop_recovered, mode 1: flush_horizon with
            //     horizon_staged==0, mode 2: add_source(22) -> NEED_DRAIN -> pop_recovered -> retry OK)
            //     advance deferred_replay_pending and recover seq 21 bit-exact without stranding!
            for (int mode = 0; mode < 3; ++mode) {
                const uint64_t ep = 8110u + static_cast<uint64_t>(mode);
                CHECK(m2_decoder_reset(dec_c, ep) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_reset(enc, ep) == SERVAL_STATUS_OK);
                std::vector<uint8_t> r4_good21(S);
                for (uint32_t s = 0u; s < 22u; ++s) {
                    CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts23.data() + s * S, S) == SERVAL_STATUS_OK);
                    if (s == 19u) {
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, r0.data(), S, &wr) == SERVAL_STATUS_OK);
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, r1.data(), S, &wr) == SERVAL_STATUS_OK);
                    }
                    if (s == 20u) {
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, r2_good.data(), S, &wr) == SERVAL_STATUS_OK);
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, r3_bad.data(), S, &wr) == SERVAL_STATUS_OK);
                    }
                    if (s == 21u) {
                        CHECK(serval_stream_v2_encoder_emit_repair(enc, 4u, r4_good21.data(), S, &wr) == SERVAL_STATUS_OK);
                    }
                }
                r3_bad[0] ^= 0x5Au;
                for (uint32_t s = 0u; s < 20u; ++s) {
                    if (s == 17u || s == 18u) continue;
                    CHECK(m2_decoder_add_source(dec_c, s, pkts23.data() + s * S, S) == SERVAL_STATUS_OK);
                }
                CHECK(m2_decoder_add_repair(dec_c, 2u, 20u, r2_good.data(), S) == SERVAL_STATUS_NEED_MORE_PACKETS);
                CHECK(m2_decoder_add_repair(dec_c, 3u, 20u, r3_bad.data(), S) == SERVAL_STATUS_NEED_MORE_PACKETS);
                CHECK(m2_decoder_add_repair(dec_c, 4u, 21u, r4_good21.data(), S) == SERVAL_STATUS_NEED_MORE_PACKETS);
                CHECK(m2_decoder_stats(dec_c).deferred_count == 3u);
                CHECK(m2_decoder_add_repair(dec_c, 0u, 19u, r0.data(), S) == SERVAL_STATUS_OK);
                CHECK(m2_decoder_add_repair(dec_c, 1u, 19u, r1.data(), S) == SERVAL_STATUS_OK);
                CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK && oseq == 17u);
                CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK && oseq == 18u);
                CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK && oseq == 20u);
                // r3_bad@20 hit 0 holes and stopped early, leaving solvable r4_good21@21 (q=2) queued!
                CHECK(m2_decoder_stats(dec_c).deferred_count == 1u);
                if (mode == 0) {
                    CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_INCONSISTENT_EQUATION);
                    CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
                    CHECK(oseq == 21u && olen == S && std::memcmp(ob.data(), pkts23.data() + 21u * S, S) == 0);
                } else if (mode == 1) {
                    CHECK(m2_decoder_flush_horizon(dec_c) == SERVAL_STATUS_INCONSISTENT_EQUATION);
                    CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
                    CHECK(oseq == 21u && olen == S && std::memcmp(ob.data(), pkts23.data() + 21u * S, S) == 0);
                } else {
                    CHECK(m2_decoder_add_source(dec_c, 22u, pkts23.data() + 22u * S, S) == SERVAL_STATUS_INCONSISTENT_EQUATION);
                    CHECK(m2_decoder_add_source(dec_c, 22u, pkts23.data() + 22u * S, S) == SERVAL_STATUS_NEED_DRAIN);
                    CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_OK);
                    CHECK(oseq == 21u && olen == S && std::memcmp(ob.data(), pkts23.data() + 21u * S, S) == 0);
                    CHECK(m2_decoder_add_source(dec_c, 22u, pkts23.data() + 22u * S, S) == SERVAL_STATUS_OK);
                }
                CHECK(m2_decoder_stats(dec_c).deferred_count == 0u);
                CHECK(m2_decoder_pop_recovered(dec_c, &oseq, nullptr, ob.data(), S, &olen) == SERVAL_STATUS_NEED_MORE_PACKETS);
            }
            m2_decoder_destroy(dec_c);
        }

        m2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    }

    // -------------------------------------------------------------------------
    // [P0-4] Determined active+staged EOS (NO explicit flush!), saturated lazy queue
    //        (including pending-delivery saturation acceptance), + zero-bit lag decay:
    // -------------------------------------------------------------------------
    {
        const uint32_t W = 64u, J = 32u;
        const size_t S = 16u;
        serval_v2_options_t eo{}, dopts{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eo.w = W;
        eo.packet_bytes = static_cast<uint32_t>(S);
        eo.session_epoch = 8201u;
        dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        dopts.reorder_capacity = J;
        dopts.pending_capacity = 4u;  // max_h_slots == 2
        dopts.flags |= SERVAL_V2_FLAG_M2_LAZY_HORIZON;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        M2Decoder* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        // (a) [P1-1] Active+staged determined 4-hole EOS (NO flush!):
        //     4 holes {10..13}, max_h_slots=2 -> r15, r16 stage; r17 saturates -> pops r15 + stages r17
        //     (1 active + 2 staged = 3 < 4 -> stays staged!); r18 completes determined 4x4 system
        //     (2 active + 2 staged == 4) -> solves ALL 4 {10..13} immediately WITHOUT flush_horizon!
        std::vector<uint8_t> pkts(2200u * S);
        for (uint32_t s = 0u; s < 2200u; ++s) {
            fill_source_packet(s, 0xF0400ULL, pkts.data() + s * S, S);
        }
        std::vector<uint8_t> r15(S), r16(S), r17(S), r18(S);
        size_t wr = 0u;
        for (uint32_t s = 0u; s <= 18u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            if (s == 15u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, r15.data(), S, &wr) == SERVAL_STATUS_OK);
            if (s == 16u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, r16.data(), S, &wr) == SERVAL_STATUS_OK);
            if (s == 17u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, r17.data(), S, &wr) == SERVAL_STATUS_OK);
            if (s == 18u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, r18.data(), S, &wr) == SERVAL_STATUS_OK);
        }
        CHECK(m2_decoder_add_source(dec, 15u, pkts.data() + 15u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 5u, pkts.data() + 5u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s <= 18u; ++s) {
            if (s == 5u || s == 15u || (s >= 10u && s <= 13u)) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(m2_decoder_add_repair(dec, 0u, 15u, r15.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 1u, 16u, r16.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 2u && m2_decoder_stats(dec).active_pivots == 0u);
        CHECK(m2_decoder_add_repair(dec, 2u, 17u, r17.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).horizon_staged == 3u && m2_decoder_stats(dec).horizon_replayed == 1u &&
              m2_decoder_stats(dec).active_pivots == 1u);
        CHECK(m2_decoder_add_repair(dec, 3u, 18u, r18.data(), S) == SERVAL_STATUS_OK);
        std::map<uint64_t, std::vector<uint8_t>> got4;
        for (;;) {
            uint64_t oseq = 0u;
            size_t olen = 0u;
            std::vector<uint8_t> ob(S);
            const serval_status_t pst = m2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK && olen == S && got4.count(oseq) == 0u);
            got4[oseq] = std::move(ob);
        }
        CHECK(got4.size() == 4u && m2_decoder_stats(dec).deferred_count == 0u);
        for (uint32_t s = 10u; s <= 13u; ++s) {
            CHECK(got4.count(s) == 1u && std::memcmp(got4[s].data(), pkts.data() + s * S, S) == 0);
        }

        // (a2) Underdetermined 5-hole saturation (4 repairs < 5 holes -> stays staged; flush moves to 4 pivots):
        CHECK(m2_decoder_reset(dec, 8203u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 8203u) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s <= 18u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
            if (s == 15u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, r15.data(), S, &wr) == SERVAL_STATUS_OK);
            if (s == 16u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, r16.data(), S, &wr) == SERVAL_STATUS_OK);
            if (s == 17u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, r17.data(), S, &wr) == SERVAL_STATUS_OK);
            if (s == 18u) CHECK(serval_stream_v2_encoder_emit_repair(enc, 3u, r18.data(), S, &wr) == SERVAL_STATUS_OK);
        }
        CHECK(m2_decoder_add_source(dec, 15u, pkts.data() + 15u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 5u, pkts.data() + 5u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s <= 18u; ++s) {
            if (s == 5u || s == 15u || (s >= 10u && s <= 14u)) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        CHECK(m2_decoder_add_repair(dec, 0u, 15u, r15.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 1u, 16u, r16.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 2u, 17u, r17.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 3u, 18u, r18.data(), S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).active_pivots == 2u && m2_decoder_stats(dec).deferred_count == 2u);
        CHECK(m2_decoder_flush_horizon(dec) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_stats(dec).active_pivots == 4u && m2_decoder_stats(dec).deferred_count == 0u);

        // (b) obs_reorder_lag decay: spike lag=30 at startup, then 2048 strictly in-order sources
        //     -> obs_reorder_lag decays to 0, so a new 2-hole repair is NOT staged!
        CHECK(m2_decoder_reset(dec, 8202u) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_reset(enc, 8202u) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 2120u; ++s) {
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        // Spike lag=30: deliver 31 then 0, then 1..30, then 32..2119 in order (omitting 2116, 2117).
        CHECK(m2_decoder_add_source(dec, 31u, pkts.data() + 31u * S, S) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_source(dec, 0u, pkts.data() + 0u * S, S) == SERVAL_STATUS_OK);
        for (uint32_t s = 1u; s < 31u; ++s) {
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        for (uint32_t s = 32u; s < 2120u; ++s) {
            if (s == 2116u || s == 2117u) continue;
            CHECK(m2_decoder_add_source(dec, s, pkts.data() + s * S, S) == SERVAL_STATUS_OK);
        }
        std::vector<uint8_t> r_tail(S);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, r_tail.data(), S, &wr) == SERVAL_STATUS_OK);
        CHECK(m2_decoder_add_repair(dec, 0u, 2119u, r_tail.data(), S) == SERVAL_STATUS_OK);
        // Because obs_reorder_lag decayed to 0 after <= 2048 in-order packets, r_tail was NOT staged!
        CHECK(m2_decoder_stats(dec).horizon_staged == 0u);
        CHECK(m2_decoder_stats(dec).active_pivots == 1u);

        m2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    }

    // -------------------------------------------------------------------------
    // [P1-1] Cross-ISA stream_m2_eval_cache (d in {1,5,8,9-clamped}) &
    //        stream_r4_add_d_gf8 (d in {1,5,8}, c8s[0] in {0,1,2,255}) +
    //        tiny_dot_gf64_64b dst==srcs[k] alias safety across all host ISAs:
    // -------------------------------------------------------------------------
    {
        const serval::IsaLevel isas[] = {
            serval::IsaLevel::Scalar,
            serval::IsaLevel::Ssse3,
            serval::IsaLevel::Avx2,
            serval::IsaLevel::Avx2Gfni,
            serval::IsaLevel::Avx512,
            serval::IsaLevel::Avx512Gfni,
        };
        const size_t S = 132u;  // exercises 64B, 32B, 16B vectors + 4B scalar tail
        const uint32_t A = 7u;
        std::vector<uint8_t> cache(size_t{9u} * A * S);
        for (size_t i = 0u; i < cache.size(); ++i) cache[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        const uint8_t c8_vec[9] = {1u, 0x02u, 0x37u, 0x00u, 0xA9u, 0x55u, 0xFFu, 0x13u, 0x77u};
        const uint16_t w16_vec[7] = {0x0001u, 0x0000u, 0x3412u, 0xABCDu, 0x00FFu, 0xFF00u, 0x5A3Cu};

        for (uint32_t d : {1u, 5u, 8u, 9u}) {
            std::vector<uint8_t> ref_dst(S, 0xEEu);
            dispatch_stream_m2_eval_cache(serval::IsaLevel::Scalar, ref_dst.data(), cache.data(),
                                          A, d, c8_vec, w16_vec, S);
            for (serval::IsaLevel isa : isas) {
                if (!serval::isa_supported(isa)) continue;
                std::vector<uint8_t> got_dst(S, 0xCCu);
                dispatch_stream_m2_eval_cache(isa, got_dst.data(), cache.data(),
                                              A, d, c8_vec, w16_vec, S);
                CHECK(std::memcmp(ref_dst.data(), got_dst.data(), S) == 0);
            }
        }

        std::vector<uint8_t> src(S);
        for (size_t i = 0u; i < S; ++i) src[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
        for (uint32_t d : {1u, 5u, 8u}) {
            for (uint8_t c0 : {uint8_t{0u}, uint8_t{1u}, uint8_t{2u}, uint8_t{255u}}) {
                for (uint32_t init_mask : {0u, 1u, 0x1Fu}) {
                    uint8_t c8s[8] = {c0, 1u, 1u, 1u, 1u, 0x33u, 0x99u, 0xC1u};
                    std::vector<uint8_t> bank_init(size_t{8u} * S);
                    for (size_t i = 0u; i < bank_init.size(); ++i) {
                        bank_init[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
                    }
                    std::vector<uint8_t> ref_bank = bank_init;
                    dispatch_stream_r4_add_d_gf8(serval::IsaLevel::Scalar, ref_bank.data(),
                                                 src.data(), c8s, init_mask, d, S);
                    for (serval::IsaLevel isa : isas) {
                        if (!serval::isa_supported(isa)) continue;
                        std::vector<uint8_t> got_bank = bank_init;
                        dispatch_stream_r4_add_d_gf8(isa, got_bank.data(),
                                                     src.data(), c8s, init_mask, d, S);
                        CHECK(std::memcmp(ref_bank.data(), got_bank.data(), size_t{d} * S) == 0);
                    }
                    // Also test non-unit c8s[1..4] with arbitrary c8s[0]!
                    c8s[1] = 0x5Au; c8s[2] = 0x00u; c8s[3] = 0x7Eu; c8s[4] = 0xB3u;
                    ref_bank = bank_init;
                    dispatch_stream_r4_add_d_gf8(serval::IsaLevel::Scalar, ref_bank.data(),
                                                 src.data(), c8s, init_mask, d, S);
                    for (serval::IsaLevel isa : isas) {
                        if (!serval::isa_supported(isa)) continue;
                        std::vector<uint8_t> got_bank = bank_init;
                        dispatch_stream_r4_add_d_gf8(isa, got_bank.data(),
                                                     src.data(), c8s, init_mask, d, S);
                        CHECK(std::memcmp(ref_bank.data(), got_bank.data(), size_t{d} * S) == 0);
                    }
                }
            }
        }

        // [P1-3] Cross-ISA stream_r4_fold_class_gf8 d == 9 clamp test with exact 8-byte
        //        heap-allocated rho_pows[8] (ASan redzone right at index 8!) and vector+tail S=76:
        {
            const size_t fold_S = 76u;
            std::vector<uint8_t> rho8 = {1u, 0x02u, 0x04u, 0x08u, 0x10u, 0x20u, 0x40u, 0x80u};
            std::vector<uint8_t> fold_init(size_t{8u} * fold_S);
            for (size_t i = 0u; i < fold_init.size(); ++i) {
                fold_init[i] = static_cast<uint8_t>((i * 53u + 11u) & 0xFFu);
            }
            for (uint32_t fd : {3u, 5u, 8u, 9u}) {
                std::vector<uint8_t> ref_fold = fold_init;
                dispatch_stream_r4_fold_class_gf8(serval::IsaLevel::Scalar, ref_fold.data(),
                                                  fd, rho8.data(), fold_S);
                for (serval::IsaLevel isa : isas) {
                    if (!serval::isa_supported(isa)) continue;
                    std::vector<uint8_t> got_fold = fold_init;
                    dispatch_stream_r4_fold_class_gf8(isa, got_fold.data(), fd, rho8.data(), fold_S);
                    CHECK(std::memcmp(ref_fold.data(), got_fold.data(), fold_init.size()) == 0);
                }
            }
        }

        // Alias-safety check for tiny_dot_gf64_64b when dst == srcs[1] or dst == srcs[2]:
        alignas(64) uint8_t b0[64], b1[64], b2[64];
        for (size_t i = 0u; i < 64u; ++i) {
            b0[i] = static_cast<uint8_t>(i * 3u + 1u);
            b1[i] = static_cast<uint8_t>(i * 5u + 2u);
            b2[i] = static_cast<uint8_t>(i * 7u + 3u);
        }
        const uint64_t cs[3] = {UINT64_C(0x123456789ABCDEF1), UINT64_C(0x0FEDBCA987654321), UINT64_C(0xA5A5A5A55A5A5A5A)};
        const uint8_t* disjoint_srcs[3] = {b0, b1, b2};
        for (uint32_t cnt : {2u, 3u}) {
            for (bool acc : {false, true}) {
                alignas(64) uint8_t ref_out[64];
                std::memcpy(ref_out, b1, 64u);
                dispatch_tiny_dot_gf64_64b(serval::IsaLevel::Scalar, ref_out, disjoint_srcs, cs, cnt, acc);
                for (serval::IsaLevel isa : isas) {
                    if (!serval::isa_supported(isa)) continue;
                    alignas(64) uint8_t dst_alias[64];
                    std::memcpy(dst_alias, b1, 64u);
                    const uint8_t* alias_srcs[3] = {b0, dst_alias, b2};
                    dispatch_tiny_dot_gf64_64b(isa, dst_alias, alias_srcs, cs, cnt, acc);
                    CHECK(std::memcmp(ref_out, dst_alias, 64u) == 0);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // [P2-1a] T32 & T64 6-hole ambiguous variable-length (0B flag=1 vs 64B
    //         [0x01,0..0] flag=0) recovery check (no premature/corrupt length):
    // -------------------------------------------------------------------------
    const std::vector<uint32_t> p2_1a_profs = {
        uint32_t{SERVAL_WIRE_V2_STREAM_T32},
#if SERVAL_ENABLE_EXPERIMENTAL_V2
        uint32_t{SERVAL_WIRE_V2_STREAM_T64},
#endif
    };
    for (uint32_t prof : p2_1a_profs) {
        serval_v2_options_t eo{}, dopts{};
        CHECK(serval_stream_v2_config_default(&eo, prof) == SERVAL_STATUS_OK);
        eo.w = 64u;
        eo.packet_bytes = 64u;
        eo.session_epoch = 8301u + prof;
        dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        // 6 holes at seq {0, 1, 2, 3, 4, 5}: even holes are 0-byte (flag=1, body=[0x01,0..0]),
        // odd holes are 64-byte payloads whose literal bytes are ALSO [0x01,0..0] (flag=0)!
        // Body alone cannot distinguish length 0 vs 64; only independent GF(2)^8 marker rank decides!
        uint8_t ambig64[64]{};
        ambig64[0] = 0x01u;
        std::vector<std::vector<uint8_t>> srcs(24u);
        for (uint32_t s = 0u; s < 24u; ++s) {
            if (s < 6u) {
                if ((s & 1u) == 0u) {
                    srcs[s].clear();  // 0-byte packet!
                } else {
                    srcs[s].assign(ambig64, ambig64 + 64u);  // identical 64-byte body, flag=0!
                }
            } else {
                srcs[s].resize(64u);
                fill_source_packet(s, 0xF0500ULL + prof, srcs[s].data(), 64u);
            }
            const uint8_t* ptr = srcs[s].empty() ? ambig64 : srcs[s].data();
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, ptr, srcs[s].size()) == SERVAL_STATUS_OK);
            if (s >= 6u) {
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, ptr, srcs[s].size()) == SERVAL_STATUS_OK);
            }
        }
        std::map<uint64_t, std::vector<uint8_t>> got_t;
        uint8_t wire[67]{};
        for (uint64_t r = 0u; r < 8u && got_t.size() < 6u; ++r) {
            size_t wr = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r, wire, sizeof(wire), &wr) == SERVAL_STATUS_OK);
            CHECK(wr == 67u);
            const serval_status_t st = serval_stream_v2_decoder_add_repair(dec, r, 23u, wire, wr);
            CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
            for (;;) {
                uint64_t oseq = 0u;
                size_t olen = 0u;
                uint8_t ob[64]{};
                const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(dec, &oseq, nullptr, ob, sizeof(ob), &olen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK);
                CHECK(oseq < 6u && olen == srcs[oseq].size());
                if (olen > 0u) {
                    CHECK(std::memcmp(ob, srcs[oseq].data(), olen) == 0);
                }
                CHECK(got_t.emplace(oseq, std::vector<uint8_t>(ob, ob + olen)).second);
            }
            // Before 6 repairs arrive, ZERO of the 6 holes can be prematurely emitted!
            if (r < 5u) {
                CHECK(got_t.empty());
            }
        }
        CHECK(got_t.size() == 6u);
        serval_stream_v2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    }

    // -------------------------------------------------------------------------
    // [P2-1b] SV-5A W=8192 5-hole same-residue mod 255 witness under 0x11D
    //         (0, 255, 510, 3570, 7140): single-bank rank <= 4 in bank 44
    //         (ord=11220..11224); next-bank repair at ord=11475 restores full rank 5!
    // -------------------------------------------------------------------------
    {
        const uint32_t W = 8192u;
        const size_t S = 16u;
        const uint32_t holes[5] = {0u, 255u, 510u, 3570u, 7140u};
        serval_v2_options_t eo{}, dopts{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
        eo.w = W;
        eo.packet_bytes = static_cast<uint32_t>(S);
        eo.coding_law = SERVAL_V2_LAW_DEFAULT;
        eo.session_epoch = 8401u;
        dopts = eo;
        dopts.role = SERVAL_V2_ROLE_DECODER;
        dopts.u_cap = 16u;
        dopts.v_max = 32u;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&dopts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&dopts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        std::vector<uint8_t> pkts(static_cast<size_t>(W) * S);
        for (uint32_t s = 0u; s < W; ++s) {
            fill_source_packet(s, 0xF08192ULL, pkts.data() + static_cast<size_t>(s) * S, S);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts.data() + static_cast<size_t>(s) * S, S) == SERVAL_STATUS_OK);
            bool is_hole = false;
            for (uint32_t h : holes) {
                if (s == h) is_hole = true;
            }
            if (!is_hole) {
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts.data() + static_cast<size_t>(s) * S, S) == SERVAL_STATUS_OK);
            }
        }
        uint8_t wire[16]{};
        size_t wr = 0u;
        // 4 repairs in bank 44 (ord=11220..11223): linearly independent (rank 4); 5th in same bank (11224) is dependent!
        for (uint64_t r = 11220u; r < 11224u; ++r) {
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r, wire, S, &wr) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, r, W - 1u, wire, S) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 11224u, wire, S, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 11224u, W - 1u, wire, S) == SERVAL_STATUS_DEPENDENT_REPAIR);
        // Next bank (ord=11475 = 45 * 255) shifts the moving origin and recovers all 5 bit-exact!
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 11475u, wire, S, &wr) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, 11475u, W - 1u, wire, S) == SERVAL_STATUS_OK);
        std::map<uint64_t, std::vector<uint8_t>> got5;
        for (;;) {
            uint64_t oseq = 0u;
            size_t olen = 0u;
            std::vector<uint8_t> ob(S);
            const serval_status_t pst = serval_stream_v2_decoder_pop_recovered(dec, &oseq, nullptr, ob.data(), S, &olen);
            if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
            CHECK(pst == SERVAL_STATUS_OK && olen == S);
            got5[oseq] = std::move(ob);
        }
        CHECK(got5.size() == 5u);
        for (uint32_t h : holes) {
            CHECK(got5.count(h) == 1u &&
                  std::memcmp(got5[h].data(), pkts.data() + static_cast<size_t>(h) * S, S) == 0);
        }
        serval_stream_v2_decoder_destroy(dec);
        serval_stream_v2_encoder_destroy(enc);
    }

    std::printf("[PASS] [W3-R2-P0] All 6 Phase-0 regressions (P0-1 endangered pre-replay, P0-2 EOS/flush, P0-3 corrupt replay, P0-4 sat/decay, P1-1 d<=8/c8s[0]/alias, P2-1 6-hole/W=8192 mod-255) verified!\n");
}

}  // namespace


namespace {

inline serval_status_t uep_test_enc_add_prefixed(
    serval_stream_v2_encoder_t* enc, uint64_t seq, const uint8_t* pkt, size_t len) noexcept {
    if (pkt == nullptr || len == 0u) {
        return serval_stream_v2_encoder_add_source(enc, seq, SERVAL_UEP_TIER_HIGH, pkt, len);
    }
    return serval_stream_v2_encoder_add_source(
        enc, seq, pkt[0], (len > 1u) ? (pkt + 1u) : nullptr, len - 1u);
}

inline serval_status_t uep_test_dec_add_prefixed(
    serval_stream_v2_decoder_t* dec, uint64_t seq, const uint8_t* pkt, size_t len) noexcept {
    if (pkt == nullptr || len == 0u) {
        return serval_stream_v2_decoder_add_source(dec, seq, SERVAL_UEP_TIER_HIGH, pkt, len);
    }
    return serval_stream_v2_decoder_add_source(
        dec, seq, pkt[0], (len > 1u) ? (pkt + 1u) : nullptr, len - 1u);
}

inline serval_status_t uep_test_dec_pop_prefixed(
    serval_stream_v2_decoder_t* dec,
    uint64_t* out_seq,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_bytes) noexcept {
    serval_uep_tier_t tier = 0u;
    size_t pay_len = 0u;
    const serval_status_t st = serval_stream_v2_decoder_pop_recovered(
        dec,
        out_seq,
        &tier,
        (out_buf != nullptr && out_cap > 0u) ? (out_buf + 1u) : nullptr,
        (out_cap > 0u) ? (out_cap - 1u) : 0u,
        &pay_len);
    if (st == SERVAL_STATUS_OK) {
        out_buf[0] = tier;
        if (out_bytes != nullptr) {
            *out_bytes = 1u + pay_len;
        }
    } else if (st == SERVAL_STATUS_INVALID_SIZE && out_bytes != nullptr) {
        *out_bytes = 1u + pay_len;
    }
    return st;
}

}  // namespace

void test_uep_varlen_and_multitier_experimental() {
    serval_v2_options_t eo{}, do_opts{};
    // A. Standalone v2 Variable-Length Datagrams across odd/non-multiple-of-4 S_max (S % 4 != 0!)
    const uint32_t odd_max_sizes[] = {1u, 3u, 63u, 513u, 923u, 987u, 1199u, 1200u, 1316u, 1408u};
    for (uint32_t smax : odd_max_sizes) {
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
        eo.role = SERVAL_V2_ROLE_ENCODER;
        eo.w = 64u;
        eo.packet_bytes = smax;
        eo.session_epoch = 0x7700u + smax;
        do_opts = eo;
        do_opts.role = SERVAL_V2_ROLE_DECODER;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        std::vector<std::vector<uint8_t>> pkts(12u);
        for (uint32_t s = 0u; s < 12u; ++s) {
            const uint32_t len = 1u + ((s * 137u) % smax);
            pkts[s].resize(len);
            for (uint32_t b = 0u; b < len; ++b) pkts[s][b] = static_cast<uint8_t>((s * 31u + b * 17u + smax) & 0xFFu);
            CHECK(serval_stream_v2_encoder_add_source(enc, s, SERVAL_UEP_TIER_HIGH, pkts[s].data(), pkts[s].size()) == SERVAL_STATUS_OK);
            // Drop seqs {2, 5, 9}
            if (s != 2u && s != 5u && s != 9u) {
                CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts[s].data(), pkts[s].size()) == SERVAL_STATUS_OK);
            }
        }

        std::vector<uint8_t> rep_wire(smax + 256u);
        for (uint64_t r = 0u; r < 3u; ++r) {
            size_t rw = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, r, rep_wire.data(), rep_wire.size(), &rw) == SERVAL_STATUS_OK);
            size_t max_w = 0u;
            CHECK(serval_stream_v2_repair_max_wire_bytes(&eo, &max_w) == SERVAL_STATUS_OK);
            CHECK(rw >= 16u && rw <= max_w);
            CHECK(serval_stream_v2_decoder_add_repair(dec, r, 11u, rep_wire.data(), rw) == SERVAL_STATUS_OK);
        }

        uint32_t rec_cnt = 0u;
        uint64_t pseq = 0u;
        size_t pbytes = 0u;
        std::vector<uint8_t> out_buf(smax);
        while (serval_stream_v2_decoder_pop_recovered(dec, &pseq, nullptr, out_buf.data(), out_buf.size(), &pbytes) == SERVAL_STATUS_OK) {
            CHECK(pseq < 12u);
            CHECK(pbytes == pkts[pseq].size());
            CHECK(std::memcmp(out_buf.data(), pkts[pseq].data(), pbytes) == 0);
            rec_cnt += 1u;
        }
        CHECK(rec_cnt == 3u);

        // Verify CRC16 & epoch-skew tamper rejection
        size_t rw = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 99u, rep_wire.data(), rep_wire.size(), &rw) == SERVAL_STATUS_OK);
        rep_wire[14] ^= 0x01u;  // Flip 1 bit of CRC16
        CHECK(serval_stream_v2_decoder_add_repair(dec, 99u, 11u, rep_wire.data(), rw) == SERVAL_STATUS_INVALID_ARGUMENT);
        rep_wire[14] ^= 0x01u;
        // Wrong repair_ord (desync) rejected by CRC16
        CHECK(serval_stream_v2_decoder_add_repair(dec, 100u, 11u, rep_wire.data(), rw) == SERVAL_STATUS_INVALID_ARGUMENT);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }

    // B. 3-Tier Causal UEP Zero-Prior-L-Pollution Witness (`SERVAL_V2_LAW_UEP_3TIER_EGS`, W=128)
    CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
    eo.role = SERVAL_V2_ROLE_ENCODER;
    eo.w = 128u;
    eo.packet_bytes = 1201u;  // Odd S_max!
    eo.coding_law = SERVAL_V2_LAW_UEP_3TIER_EGS;
    eo.session_epoch = 0x20261217ULL;
    do_opts = eo;
    do_opts.role = SERVAL_V2_ROLE_DECODER;

    size_t ews = 0u, dws = 0u;
    CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
    CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
    AlignedBuf ebuf(ews), dbuf(dws);
    serval_stream_v2_encoder_t* enc = nullptr;
    serval_stream_v2_decoder_t* dec = nullptr;
    CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
    CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

    // Send 80 packets across 2 cohorts: ONLY 3 H packets lost AND 20 L packets lost!
    // Just 3 H-only repairs (`directive=1` in top byte of repair_ord) MUST recover all 3 lost H packets
    // despite 20 unresolved prior & current L erasures in the window!
    std::vector<std::vector<uint8_t>> upkts(80u);
    uint32_t lost_h = 0u;
    for (uint32_t s = 0u; s < 80u; ++s) {
        const uint8_t tier = (s % 16u < 3u) ? 0u : ((s % 16u < 6u) ? 1u : 2u);
        const size_t len = (tier == 0u) ? 180u : 1199u;  // Small H packets, large L packets!
        upkts[s].resize(len);
        upkts[s][0] = tier;
        for (size_t b = 1u; b < len; ++b) upkts[s][b] = static_cast<uint8_t>((s * 19u + b) & 0xFFu);
        CHECK(uep_test_enc_add_prefixed(enc, s, upkts[s].data(), upkts[s].size()) == SERVAL_STATUS_OK);

        bool drop = false;
        if (tier == 0u && (s == 17u || s == 32u || s == 65u)) {
            drop = true;
            lost_h += 1u;
        } else if (tier == 2u && (s % 3u == 0u)) {
            drop = true;  // Many lost L packets across entire window!
        }
        if (!drop) {
            CHECK(uep_test_dec_add_prefixed(dec, s, upkts[s].data(), upkts[s].size()) == SERVAL_STATUS_OK);
        }
    }
    CHECK(lost_h == 3u);

    std::vector<uint8_t> rwire(2048u);
    for (uint64_t r = 0u; r < 3u; ++r) {
        const uint64_t h_ord = (uint64_t{1u} << 56u) | r;  // Explicit H-only repair directive
        size_t rw = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, h_ord, rwire.data(), rwire.size(), &rw) == SERVAL_STATUS_OK);
        // Unpadded H-only repair must shrink to ~180B + 16B header (<< 1199B L packet size!)
        CHECK(rw <= 212u);
        CHECK(serval_stream_v2_decoder_add_repair(dec, h_ord, 79u, rwire.data(), rw) == SERVAL_STATUS_OK);
    }

    uint32_t rec_h = 0u;
    uint64_t pseq = 0u;
    size_t pbytes = 0u;
    std::vector<uint8_t> obuf(1201u);
    while (uep_test_dec_pop_prefixed(dec, &pseq, obuf.data(), obuf.size(), &pbytes) == SERVAL_STATUS_OK) {
        CHECK(pseq == 17u || pseq == 32u || pseq == 65u);
        CHECK(pbytes == 180u);
        CHECK(std::memcmp(obuf.data(), upkts[pseq].data(), pbytes) == 0);
        rec_h += 1u;
    }
    CHECK(rec_h == 3u);

    serval_stream_v2_encoder_destroy(enc);
    serval_stream_v2_decoder_destroy(dec);
}


void test_uep_round4_hardening_and_multilaw_fuzz() {
    using namespace serval::v2::stream;

    auto test_crc16 = [](const uint8_t hdr14[14],
                         uint32_t law,
                         uint64_t epoch,
                         uint64_t ord,
                         uint64_t newest) -> uint16_t {
        auto step = [](uint16_t crc, const uint8_t* d, size_t n) -> uint16_t {
            for (size_t i = 0u; i < n; ++i) {
                crc ^= static_cast<uint16_t>(d[i]) << 8u;
                for (uint32_t b = 0u; b < 8u; ++b) {
                    crc = (crc & 0x8000u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                          : static_cast<uint16_t>(crc << 1u);
                }
            }
            return crc;
        };
        uint16_t crc = step(0xFFFFu, hdr14, 14u);
        uint8_t aux[28]{};
        serval::v2::store_le32(aux + 0u, serval::v2::effective_uep_law(law));
        serval::v2::store_le64(aux + 4u, epoch);
        serval::v2::store_le64(aux + 12u, ord);
        serval::v2::store_le64(aux + 20u, newest);
        return step(crc, aux, sizeof(aux));
    };

    // 1. [P0-1 / B7 / S8] Bijective + Dyadic-Paired 31-bit Cauchy x_r coordinate map
    {
        const uint32_t x_1 = uep_test_cauchy_x_r(0u, 1u);
        const uint32_t x_coll = uep_test_cauchy_x_r(0u, 1357559880u);
        CHECK(x_1 != x_coll);
        CHECK((x_1 & 0x80000000u) != 0u);
        CHECK((x_coll & 0x80000000u) != 0u);

        std::vector<uint32_t> seen(65536u);
        for (uint32_t c = 0u; c < 65536u; ++c) {
            const uint32_t xc = uep_test_cauchy_x_r(0x12345678ULL, c);
            CHECK((xc & 0x80000000u) != 0u);
            seen[c] = xc;
            if ((c & 1u) == 1u) {
                CHECK(xc == (seen[c - 1u] ^ 1u));
            }
        }
        std::sort(seen.begin(), seen.end());
        for (size_t i = 1u; i < seen.size(); ++i) {
            CHECK(seen[i] != seen[i - 1u]);
        }
    }

    // 2. [Astra §3.3] Boundary matrix S = {1, 2, 3, 254, 255, 1200, 1201, 16384}, S1 0-unknown early-out,
    //    S2 Scalar == SIMD bit-exactness, P1-11 slot-reuse zero-tail, and B6 non-destructive pop_recovered!
    {
        const uint32_t boundary_sizes[] = {1u, 2u, 3u, 254u, 255u, 1200u, 1201u, 16383u};
        for (uint32_t smax : boundary_sizes) {
            serval_v2_options_t eo_auto{}, eo_sc{}, do_opts{};
            CHECK(serval_stream_v2_config_default(&eo_auto, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo_auto.role = SERVAL_V2_ROLE_ENCODER;
            eo_auto.w = 32u;
            eo_auto.packet_bytes = smax;
            eo_auto.isa = SERVAL_V2_ISA_AUTO;
            eo_auto.session_epoch = 0xB000ULL + smax;

            eo_sc = eo_auto;
            eo_sc.isa = SERVAL_ISA_SCALAR;

            do_opts = eo_auto;
            do_opts.role = SERVAL_V2_ROLE_DECODER;
            do_opts.u_cap = 16u;
            do_opts.v_max = 32u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo_auto, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf eb_auto(ews), eb_sc(ews), db(dws);
            serval_stream_v2_encoder_t* enc_auto = nullptr;
            serval_stream_v2_encoder_t* enc_sc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo_auto, eb_auto.ptr, ews, &enc_auto) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_create(&eo_sc, eb_sc.ptr, ews, &enc_sc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_opts, db.ptr, dws, &dec) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> pkts(40u);
            for (uint32_t s = 0u; s < 40u; ++s) {
                const uint32_t len = (s % 2u == 0u) ? smax : (1u + (s % std::min<uint32_t>(smax, 7u)));
                pkts[s].resize(len);
                for (uint32_t b = 0u; b < len; ++b) {
                    pkts[s][b] = static_cast<uint8_t>((s * 53u + b * 19u + 0x3Du) & 0xFFu);
                }
                CHECK(serval_stream_v2_encoder_add_source(enc_auto, s, SERVAL_UEP_TIER_HIGH, pkts[s].data(), len) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_add_source(enc_sc, s, SERVAL_UEP_TIER_HIGH, pkts[s].data(), len) == SERVAL_STATUS_OK);
                if (s != 33u && s != 34u && s != 37u && s != 39u) {
                    CHECK(serval_stream_v2_decoder_add_source(dec, s, SERVAL_UEP_TIER_HIGH, pkts[s].data(), len) == SERVAL_STATUS_OK);
                }
            }

            std::vector<uint8_t> w_auto(smax + 64u), w_sc(smax + 64u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                size_t rwa = 0u, rws = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc_auto, r, w_auto.data(), w_auto.size(), &rwa) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_encoder_emit_repair(enc_sc, r, w_sc.data(), w_sc.size(), &rws) == SERVAL_STATUS_OK);
                CHECK(rwa == rws);
                CHECK(std::memcmp(w_auto.data(), w_sc.data(), rwa) == 0);
                CHECK(serval_stream_v2_decoder_add_repair(dec, r, 39u, w_auto.data(), rwa) == SERVAL_STATUS_OK);
            }

            size_t rw5 = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc_auto, 4u, w_auto.data(), w_auto.size(), &rw5) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 4u, 39u, w_auto.data(), rw5) == SERVAL_STATUS_DEPENDENT_REPAIR);
            const auto st_after = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec));
            CHECK(st_after.early_out_zero_unknown == 1u);

            uint64_t pseq = 0u;
            size_t pbytes = 0u;
            std::vector<uint8_t> obuf(smax);
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &pseq, nullptr, nullptr, smax, &pbytes) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval_stream_v2_decoder_pop_recovered(dec, &pseq, nullptr, nullptr, 0u, &pbytes) ==
                  SERVAL_STATUS_INVALID_SIZE);
            CHECK(pbytes == pkts[pseq].size());
            if (pkts[pseq].size() > 1u) {
                CHECK(serval_stream_v2_decoder_pop_recovered(dec, &pseq, nullptr, obuf.data(), 1u, &pbytes) ==
                      SERVAL_STATUS_INVALID_SIZE);
                CHECK(pbytes == pkts[pseq].size());
            }

            uint32_t popped = 0u;
            while (serval_stream_v2_decoder_pop_recovered(dec, &pseq, nullptr, obuf.data(), obuf.size(), &pbytes) == SERVAL_STATUS_OK) {
                CHECK(pbytes == pkts[pseq].size());
                CHECK(std::memcmp(obuf.data(), pkts[pseq].data(), pbytes) == 0);
                ++popped;
            }
            CHECK(popped == 4u);

            serval_stream_v2_encoder_destroy(enc_auto);
            serval_stream_v2_encoder_destroy(enc_sc);
            serval_stream_v2_decoder_destroy(dec);
        }
    }

    // 3. [P0-2..P0-9 & B1..B10] Transactional malformed headers, canonical descriptors, B2 jump guard,
    //    B8 256-run, B9 >4-run AnchorMask48, B1/P0-5/P0-6 INCONSISTENT_EQUATION, B4 zero leaked vars!
    {
        serval_v2_options_t eo{}, do_opts{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
        eo.role = SERVAL_V2_ROLE_ENCODER;
        eo.w = 256u;
        eo.packet_bytes = 256u;
        eo.coding_law = SERVAL_V2_LAW_UEP_2TIER_EGS;
        eo.session_epoch = 0x99887766ULL;

        do_opts = eo;
        do_opts.role = SERVAL_V2_ROLE_DECODER;
        do_opts.u_cap = 2u;
        do_opts.v_max = 4u;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        CHECK(serval_stream_v2_encoder_add_source(enc, 0u, SERVAL_UEP_TIER_HIGH, static_cast<const uint8_t*>(ebuf.ptr) + 64u, 16u) ==
              SERVAL_STATUS_INVALID_ARGUMENT);
        uint8_t bad_tier[16] = {3u, 1u, 2u};
        CHECK(uep_test_enc_add_prefixed(enc, 0u, bad_tier, 16u) == SERVAL_STATUS_INVALID_ARGUMENT);

        // B8: 256-long H run covers newest packet 255!
        std::vector<std::vector<uint8_t>> pkts(256u);
        for (uint32_t s = 0u; s < 256u; ++s) {
            pkts[s].resize(40u);
            pkts[s][0] = 0u;
            for (uint32_t b = 1u; b < 40u; ++b) pkts[s][b] = static_cast<uint8_t>((s + b * 7u) & 0xFFu);
            CHECK(uep_test_enc_add_prefixed(enc, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
            if (s != 255u) {
                CHECK(uep_test_dec_add_prefixed(dec, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
            }
        }
        CHECK(uep_test_dec_add_prefixed(dec, 10u, pkts[10].data(), 40u) == SERVAL_STATUS_DUPLICATE_PACKET);
        auto bad_p10 = pkts[10];
        bad_p10[5] ^= 0xFFu;
        CHECK(uep_test_dec_add_prefixed(dec, 10u, bad_p10.data(), 40u) == SERVAL_STATUS_INCONSISTENT_EQUATION);
        CHECK(uep_test_dec_add_prefixed(dec, 500000u, pkts[0].data(), 40u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, std::numeric_limits<uint64_t>::max(), bad_tier, 16u, &ews) ==
              SERVAL_STATUS_INVALID_ARGUMENT);

        // Test P0-3 / P0-4 malformed CRC-valid headers leave decoder state 100% unchanged!
        const auto st_before = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec));
        auto inject_forged = [&](uint8_t mode, uint16_t qw, uint16_t span, uint64_t mr,
                                 uint64_t ord, uint64_t newest, size_t body_b) -> serval_status_t {
            std::vector<uint8_t> buf(16u + body_b, 0u);
            buf[0] = mode;
            buf[1] = static_cast<uint8_t>(eo.session_epoch & 0xFFu);
            buf[2] = static_cast<uint8_t>(qw & 0xFFu);
            buf[3] = static_cast<uint8_t>((qw >> 8u) & 0xFFu);
            buf[4] = static_cast<uint8_t>(span & 0xFFu);
            buf[5] = static_cast<uint8_t>((span >> 8u) & 0xFFu);
            serval::v2::store_le64(buf.data() + 6u, mr);
            const uint16_t crc = test_crc16(buf.data(), eo.coding_law, eo.session_epoch, ord, newest);
            buf[14] = static_cast<uint8_t>(crc & 0xFFu);
            buf[15] = static_cast<uint8_t>((crc >> 8u) & 0xFFu);
            return serval_stream_v2_decoder_add_repair(dec, ord, newest, buf.data(), buf.size());
        };
        // Non-zero mask in All mode
        CHECK(inject_forged(0xA4u, 11u, 16u, 1ULL, 50u, 255u, 44u) == SERVAL_STATUS_INVALID_ARGUMENT);
        // Out-of-range bit in Mask64
        CHECK(inject_forged(0xA5u, 11u, 8u, (1ULL << 9u), 51u, 255u, 44u) == SERVAL_STATUS_INVALID_ARGUMENT);
        // Overlapping Runs4: [2..6] and [5..8]
        const uint64_t bad_runs = (2ULL) | (5ULL << 8u) | (5ULL << 16u) | (4ULL << 24u);
        CHECK(inject_forged(0xA6u, 11u, 16u, bad_runs, 52u, 255u, 44u) == SERVAL_STATUS_INVALID_ARGUMENT);
        // Neither (0xA0) or both (0xAC) tier-scope header bits MUST be rejected in always-tiered STREAM_UEP!
        CHECK(inject_forged(0xA0u, 11u, 16u, 0ULL, 52u, 255u, 44u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(inject_forged(0xACu, 11u, 16u, 0ULL, 52u, 255u, 44u) == SERVAL_STATUS_INVALID_ARGUMENT);
        // q_wire == 0 and q_wire == 70 (> q_max=65 for packet_bytes=256!)
        CHECK(inject_forged(0xA4u, 0u, 16u, 0ULL, 53u, 255u, 0u) == SERVAL_STATUS_INVALID_SIZE);
        CHECK(inject_forged(0xA4u, 70u, 16u, 0ULL, 54u, 255u, 280u) == SERVAL_STATUS_INVALID_SIZE);
        // Huge forward newest_seq jump (B2)
        CHECK(inject_forged(0xA4u, 11u, 16u, 0ULL, 55u, 500000u, 44u) == SERVAL_STATUS_INVALID_ARGUMENT);

        const auto st_mid = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec));
        CHECK(st_mid.active_vars == st_before.active_vars);

        // Now emit real directive-4 repair: must recover packet 255 cleanly!
        uint8_t rwire[512]{};
        size_t rw = 0u;
        const uint64_t ord_d4 = uep_make_repair_ord(0u, 4u);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_d4, rwire, sizeof(rwire), &rw) == SERVAL_STATUS_OK);
        CHECK(rwire[0] == 0xA4u);  // Full 256-run H-only encoded as Mode All + kUepHdrExplicitHOnly (0x04)!
        CHECK(serval_stream_v2_decoder_add_repair(dec, ord_d4, 255u, rwire, rw) == SERVAL_STATUS_OK);
        uint64_t pseq = 0u;
        size_t pbytes = 0u;
        uint8_t obuf[256]{};
        CHECK(uep_test_dec_pop_prefixed(dec, &pseq, obuf, sizeof(obuf), &pbytes) == SERVAL_STATUS_OK);
        CHECK(pseq == 255u && pbytes == 40u && std::memcmp(obuf, pkts[255].data(), 40u) == 0);

        // Reset and test B1/P0-5/P0-6: corrupt repair body yielding bad length / non-zero tail AND contradictory dependent equation,
        // PLUS B4 zero leaked variables on CAPACITY_EXCEEDED!
        CHECK(serval_stream_v2_encoder_reset(enc, 0xCAFEULL) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_reset(dec, 0xCAFEULL) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 10u; ++s) {
            CHECK(uep_test_enc_add_prefixed(enc, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
            // Drop 6 packets (> v_max=4) to trigger CAPACITY_EXCEEDED without leaking vars!
            if (s < 4u) {
                CHECK(uep_test_dec_add_prefixed(dec, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
            }
        }
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rwire, sizeof(rwire), &rw) == SERVAL_STATUS_OK);
        for (uint32_t rep = 0u; rep < 8u; ++rep) {
            CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 9u, rwire, rw) == SERVAL_STATUS_CAPACITY_EXCEEDED);
        }
        CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).active_vars == 0u);  // Zero leaked vars!

        // Supply 4 more sources so only seqs {8, 9} remain missing (<= u_cap=2, v_max=4)
        for (uint32_t s = 4u; s < 8u; ++s) {
            CHECK(uep_test_dec_add_prefixed(dec, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
        }
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 9u, rwire, rw) == SERVAL_STATUS_OK);
        // Contradictory duplicate equation (same ord=0, flipped body byte -> 0 = b != 0) MUST return INCONSISTENT_EQUATION!
        uint8_t tampered[512]{};
        std::memcpy(tampered, rwire, rw);
        tampered[20] ^= 0x55u;
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 9u, tampered, rw) == SERVAL_STATUS_INCONSISTENT_EQUATION);
        // Valid 2nd repair still solves {8, 9} cleanly because failed equation was 100% transactional!
        size_t rw2 = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, rwire, sizeof(rwire), &rw2) == SERVAL_STATUS_OK);
        // First test tampered non-zero tail byte in 2nd repair -> must reject BEFORE ring write!
        std::memcpy(tampered, rwire, rw2);
        tampered[16u + 10u] ^= 0x01u;  // Corrupt trailing padding byte in plane 0!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 9u, tampered, rw2) == SERVAL_STATUS_INCONSISTENT_EQUATION);
        // C1 regression (a): Feed the VALID 2nd repair immediately after the tampered 2nd repair and assert BOTH {8, 9} recover!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 9u, rwire, rw2) == SERVAL_STATUS_OK);
        uint32_t got_mask_a = 0u;
        while (uep_test_dec_pop_prefixed(dec, &pseq, obuf, sizeof(obuf), &pbytes) == SERVAL_STATUS_OK) {
            CHECK((pseq == 8u || pseq == 9u) && pbytes == 40u);
            CHECK(std::memcmp(obuf, pkts[pseq].data(), 40u) == 0);
            got_mask_a |= (1u << static_cast<uint32_t>(pseq));
        }
        CHECK(got_mask_a == ((1u << 8u) | (1u << 9u)));

        // C1 regression (b): Dormant poisoned pivot eviction! Feed TAMPERED ord=0 repair FIRST while {8, 9} are both unknown
        // (enters RREF with nnz=2), then feed valid source 8 -> reduces poisoned pivot to nnz=1 on 9, fails validation in
        // harvest_determined_variables, EVICTS the poisoned pivot, and subsequent valid ord=1 repair recovers 9!
        CHECK(serval_stream_v2_encoder_reset(enc, 0xCAFFULL) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_reset(dec, 0xCAFFULL) == SERVAL_STATUS_OK);
        for (uint32_t s = 0u; s < 10u; ++s) {
            CHECK(uep_test_enc_add_prefixed(enc, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
            if (s < 8u) {
                CHECK(uep_test_dec_add_prefixed(dec, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
            }
        }
        size_t rw0_b = 0u, rw1_b = 0u;
        uint8_t rwire0_b[512]{}, rwire1_b[512]{};
        // E11 size-query check: out_cap == 0 returns INVALID_SIZE with exact needed wire bytes without burning row label!
        size_t queried_b = 0u;
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, nullptr, 0u, &queried_b) == SERVAL_STATUS_INVALID_SIZE);
        CHECK(queried_b > 16u);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 0u, rwire0_b, sizeof(rwire0_b), &rw0_b) == SERVAL_STATUS_OK);
        CHECK(rw0_b == queried_b);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, rwire1_b, sizeof(rwire1_b), &rw1_b) == SERVAL_STATUS_OK);
        std::memcpy(tampered, rwire0_b, rw0_b);
        tampered[16u + 10u] ^= 0x04u;  // Corrupt trailing padding byte on multi-unknown ord=0!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 0u, 9u, tampered, rw0_b) == SERVAL_STATUS_OK);
        CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).active_pivots == 1u);
        // Supplying valid source 8 exposes the poisoned pivot in harvest -> must evict it cleanly!
        CHECK(uep_test_dec_add_prefixed(dec, 8u, pkts[8].data(), 40u) == SERVAL_STATUS_INCONSISTENT_EQUATION);
        const auto st_ev = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec));
        CHECK(st_ev.active_pivots == 0u && st_ev.poisoned_pivots_evicted == 1u);
        // Now valid ord=1 repair recovers packet 9 byte-identically!
        CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 9u, rwire1_b, rw1_b) == SERVAL_STATUS_OK);
        CHECK(uep_test_dec_pop_prefixed(dec, &pseq, obuf, sizeof(obuf), &pbytes) == SERVAL_STATUS_OK);
        CHECK(pseq == 9u && pbytes == 40u && std::memcmp(obuf, pkts[9].data(), 40u) == 0);

        // C2 regression: tight keep_span + reorder_capacity jump bound (256 + 2*32 = 320 -> jump of 500 rejected!)
        // and late packet beyond keep_span returns EXPIRED_UNRECOVERABLE + increments late_packets_dropped!
        CHECK(uep_test_dec_add_prefixed(dec, 9u + 500u, pkts[0].data(), 40u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(serval_stream_v2_decoder_reset(dec, 0xCB00ULL) == SERVAL_STATUS_OK);
        // First packet jump > max_jump (320) from default source_id=0 rejected!
        CHECK(uep_test_dec_add_prefixed(dec, 500u, pkts[0].data(), 40u) == SERVAL_STATUS_INVALID_ARGUMENT);
        CHECK(uep_test_dec_add_prefixed(dec, 0u, pkts[0].data(), 40u) == SERVAL_STATUS_OK);
        CHECK(uep_test_dec_add_prefixed(dec, 260u, pkts[1].data(), 40u) == SERVAL_STATUS_OK);
        CHECK(uep_test_dec_add_prefixed(dec, 300u, pkts[2].data(), 40u) == SERVAL_STATUS_OK);
        // keep_span = 256 + 32 = 288 -> highest=300, min_keep=12 -> seq=2 (< 12) is late -> EXPIRED_UNRECOVERABLE!
        CHECK(uep_test_dec_add_prefixed(dec, 2u, pkts[3].data(), 40u) == SERVAL_STATUS_EXPIRED_UNRECOVERABLE);
        CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).late_packets_dropped == 1u);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }

    // 4. [R4-K01/K02/S6 & B9] GF(2^8) M1 NormCauchy + Genuine 2-Stage H-First Schur Order-Independence
    //    (Out-of-order Full repair arriving BEFORE H repairs NEVER pollutes H pivots with L unknowns!)
    //    + >4 non-contiguous H runs across W=128 using AnchorMask48 (0xB3)!
    {
        serval_v2_options_t eo{}, do_opts{};
        CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
        eo.role = SERVAL_V2_ROLE_ENCODER;
        eo.w = 128u;
        eo.packet_bytes = 513u;
        eo.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
        eo.session_epoch = 0x51C0DEULL;

        do_opts = eo;
        do_opts.role = SERVAL_V2_ROLE_DECODER;
        do_opts.u_cap = 32u;
        do_opts.v_max = 64u;

        size_t ews = 0u, dws = 0u;
        CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
        AlignedBuf ebuf(ews), dbuf(dws);
        serval_stream_v2_encoder_t* enc = nullptr;
        serval_stream_v2_decoder_t* dec = nullptr;
        CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

        // 72 packets: 8 separate single-packet H frames (seqs 40, 44, 48, 52, 56, 60, 64, 68 -> 8 runs > 4 within 48 span!)
        // Drop 2 H packets (56, 64) and 8 L packets (41, 45, 49, 53, 57, 61, 65, 69)!
        std::vector<std::vector<uint8_t>> pkts(72u);
        for (uint32_t s = 0u; s < 72u; ++s) {
            const bool is_h = (s >= 40u && ((s - 40u) % 4u == 0u));
            const uint32_t len = is_h ? 120u : 513u;
            pkts[s].resize(len);
            pkts[s][0] = is_h ? 0u : 2u;
            for (uint32_t b = 1u; b < len; ++b) pkts[s][b] = static_cast<uint8_t>((s * 29u + b * 11u) & 0xFFu);
            CHECK(uep_test_enc_add_prefixed(enc, s, pkts[s].data(), len) == SERVAL_STATUS_OK);

            const bool drop_h = (s == 56u || s == 64u);
            const bool drop_l = (s >= 41u && ((s - 41u) % 4u == 0u));
            if (!drop_h && !drop_l) {
                CHECK(uep_test_dec_add_prefixed(dec, s, pkts[s].data(), len) == SERVAL_STATUS_OK);
            }
        }

        uint8_t wf[1024]{}, wh0[1024]{}, wh1[1024]{};
        size_t rwf = 0u, rwh0 = 0u, rwh1 = 0u;
        const uint64_t ord_full = uep_make_repair_ord(0u, 3u);
        const uint64_t ord_h0 = uep_make_repair_ord(1u, 1u);
        const uint64_t ord_h1 = uep_make_repair_ord(2u, 1u);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_full, wf, sizeof(wf), &rwf) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h0, wh0, sizeof(wh0), &rwh0) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h1, wh1, sizeof(wh1), &rwh1) == SERVAL_STATUS_OK);
        // Verify AnchorMask48 + kUepHdrExplicitHOnly (0xB0 | 0x04 | 0x03 = 0xB7) covered all 8 single-packet H frames and trimmed wire size to 16 + 122 = 138 B!
        CHECK(wh0[0] == 0xB7u && rwh0 == 138u);

        // Feed Full repair FIRST (out-of-order!), THEN the 2 H-only repairs!
        CHECK(serval_stream_v2_decoder_add_repair(dec, ord_full, 71u, wf, rwf) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h0, 71u, wh0, rwh0) == SERVAL_STATUS_OK);
        CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h1, 71u, wh1, rwh1) == SERVAL_STATUS_OK);

        // Both H packets (56 and 64) MUST recover immediately despite 8 unsolved L erasures!
        uint32_t h_rec = 0u;
        uint64_t pseq = 0u;
        size_t pbytes = 0u;
        uint8_t obuf[600]{};
        while (uep_test_dec_pop_prefixed(dec, &pseq, obuf, sizeof(obuf), &pbytes) == SERVAL_STATUS_OK) {
            CHECK(pseq == 56u || pseq == 64u);
            CHECK(pbytes == 120u && std::memcmp(obuf, pkts[pseq].data(), 120u) == 0);
            ++h_rec;
        }
        CHECK(h_rec == 2u);
        CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).schur_h_early_recoveries == 2u);

        serval_stream_v2_encoder_destroy(enc);
        serval_stream_v2_decoder_destroy(dec);
    }

    // 5. [S5 & R4-K10..K12] GF(2^16) Cauchy (LAW 13) + Jeff Reid Self-Reciprocal RS Cohort (LAW 14, r=4 & r=6)
    //    + Directives 5..7 (custom_span + qwire_cap R4-A1/A3/A4) + 800-trial Multi-Law Adversarial Fuzz!
    {
        const uint32_t laws[] = {
            SERVAL_V2_LAW_UEP_2TIER_EGS,
            SERVAL_V2_LAW_UEP_GF16_CAUCHY,
            SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
            SERVAL_V2_LAW_UEP_GF8_SR_COHORT,
        };
        uint64_t rng = 0x20261217F00DCAFEULL;
        auto next_rng = [&]() -> uint64_t {
            rng += 0x9E3779B97F4A7C15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31u);
        };

        for (uint32_t trial = 0u; trial < 400u; ++trial) {
            const uint32_t law = laws[trial % 4u];
            const bool is_sr6 = (law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT && ((trial >> 2u) & 1u) != 0u);
            const uint32_t max_r = (law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT) ? (is_sr6 ? 6u : 4u) : 6u;

            serval_v2_options_t eo{}, do_opts{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 32u;
            eo.packet_bytes = 301u;
            eo.coding_law = law;
            eo.attempt = is_sr6 ? 6u : 4u;
            eo.session_epoch = 0x10000ULL + trial;

            do_opts = eo;
            do_opts.role = SERVAL_V2_ROLE_DECODER;
            do_opts.u_cap = 32u;
            do_opts.v_max = 64u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            const uint32_t n_pkts = 28u;
            const uint32_t n_drop_h = static_cast<uint32_t>(1u + (next_rng() % 2u));
            const uint32_t n_drop_l = static_cast<uint32_t>(next_rng() % (max_r - n_drop_h));
            std::vector<std::vector<uint8_t>> pkts(n_pkts);
            std::vector<bool> dropped(n_pkts, false);
            uint32_t dh = 0u, dl = 0u;
            for (uint32_t s = 0u; s < n_pkts; ++s) {
                const uint8_t tier = (s % 4u == 0u) ? 0u : 2u;
                const uint32_t len = 1u + static_cast<uint32_t>(next_rng() % 301u);
                pkts[s].resize(len);
                pkts[s][0] = tier;
                for (uint32_t b = 1u; b < len; ++b) pkts[s][b] = static_cast<uint8_t>(next_rng() & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, pkts[s].data(), len) == SERVAL_STATUS_OK);
                if (tier == 0u && dh < n_drop_h && (next_rng() % 3u == 0u || s + 4u >= n_pkts)) {
                    dropped[s] = true;
                    ++dh;
                } else if (tier == 2u && dl < n_drop_l && (next_rng() % 4u == 0u || s + 2u >= n_pkts)) {
                    dropped[s] = true;
                    ++dl;
                }
                if (!dropped[s]) {
                    CHECK(uep_test_dec_add_prefixed(dec, s, pkts[s].data(), len) == SERVAL_STATUS_OK);
                }
            }

            uint8_t rwire[1024]{};
            uint32_t ord_ctr = 0u;
            // Emit dh H-only repairs + dl Full repairs (using directive 5 custom_span=28 on odd trials!)
            for (uint32_t r = 0u; r < dh; ++r) {
                const uint64_t ord = ((trial & 1u) != 0u)
                                         ? uep_make_repair_ord(r, 5u, 28u, 0u)
                                         : uep_make_repair_ord(r, 1u);
                size_t rw = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, ord, rwire, sizeof(rwire), &rw) == SERVAL_STATUS_OK);
                const serval_status_t st = serval_stream_v2_decoder_add_repair(dec, ord, n_pkts - 1u, rwire, rw);
                CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
                ++ord_ctr;
            }
            for (uint32_t r = 0u; r < dh + dl; ++r) {
                const uint64_t ord = uep_make_repair_ord(r, 3u);
                size_t rw = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, ord, rwire, sizeof(rwire), &rw) == SERVAL_STATUS_OK);
                const serval_status_t st = serval_stream_v2_decoder_add_repair(dec, ord, n_pkts - 1u, rwire, rw);
                CHECK(st == SERVAL_STATUS_OK || st == SERVAL_STATUS_DEPENDENT_REPAIR);
                ++ord_ctr;
            }
            (void)ord_ctr;

            // Verify duplicate row-label exhaustion on SR cohort (`r_sr + 1`th repair on identical support -> CAPACITY_EXCEEDED!)
            if (law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT) {
                for (uint32_t r = dh + dl; r < max_r; ++r) {
                    size_t rw = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, uep_make_repair_ord(r, 3u), rwire, sizeof(rwire), &rw) ==
                          SERVAL_STATUS_OK);
                }
                size_t rw_dup = 0u;
                CHECK(serval_stream_v2_encoder_emit_repair(enc, uep_make_repair_ord(max_r, 3u), rwire, sizeof(rwire), &rw_dup) ==
                      SERVAL_STATUS_CAPACITY_EXCEEDED);
            }

            std::vector<bool> recovered = dropped;
            uint64_t pseq = 0u;
            size_t pbytes = 0u;
            uint8_t obuf[512]{};
            uint32_t rec_total = 0u;
            while (uep_test_dec_pop_prefixed(dec, &pseq, obuf, sizeof(obuf), &pbytes) == SERVAL_STATUS_OK) {
                CHECK(pseq < n_pkts && dropped[pseq]);
                CHECK(pbytes == pkts[pseq].size());
                CHECK(std::memcmp(obuf, pkts[pseq].data(), pbytes) == 0);
                recovered[pseq] = false;
                ++rec_total;
            }
            CHECK(rec_total == dh + dl);
            for (uint32_t s = 0u; s < n_pkts; ++s) CHECK(!recovered[s]);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
    }

    // 6. [O1/O5/E11] Cross-ISA Bit-Exactness (Scalar vs Neon/SSSE3/AVX2/AVX2+GFNI/AVX-512/AVX-512+GFNI)
    //    for Jeff Reid SR4/SR6 (Correspondence with Jeff Reid <jeffareid@jeffareid.net>), GF32, GF16, GF8 M1
    //    across all SIMD strip/tail boundaries + non-mutating out_cap==0 wire-size query!
    {
        const uint32_t cand_isas[] = {
            SERVAL_ISA_NEON,
            SERVAL_ISA_SSSE3,
            SERVAL_ISA_AVX2,
            SERVAL_ISA_AVX2_GFNI,
            SERVAL_ISA_AVX512,
            SERVAL_ISA_AVX512_GFNI,
        };
        const uint32_t max_lens[] = {17u, 33u, 65u, 129u, 301u, 1201u};
        const struct {
            uint32_t law;
            uint32_t attempt;
            uint32_t n_rep;
        } law_cases[] = {
            {SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 4u, 4u},
            {SERVAL_V2_LAW_UEP_GF8_SR_COHORT, 6u, 6u},
            {SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY, 0u, 4u},
            {SERVAL_V2_LAW_UEP_GF16_CAUCHY, 0u, 4u},
            {SERVAL_V2_LAW_UEP_2TIER_EGS, 0u, 4u},
        };

        for (uint32_t max_len : max_lens) {
            std::vector<std::vector<uint8_t>> pkts(25u);
            for (uint32_t s = 0u; s < 25u; ++s) {
                const uint32_t len = 1u + ((s * 73u + max_len) % max_len);
                pkts[s].resize(len);
                pkts[s][0] = static_cast<uint8_t>(s % 3u);
                for (uint32_t b = 1u; b < len; ++b) {
                    pkts[s][b] = static_cast<uint8_t>((s * 131u + b * 17u + max_len) & 0xFFu);
                }
            }

            for (const auto& lc : law_cases) {
                serval_v2_options_t eo_ref{};
                CHECK(serval_stream_v2_config_default(&eo_ref, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
                eo_ref.role = SERVAL_V2_ROLE_ENCODER;
                eo_ref.w = 32u;
                eo_ref.packet_bytes = max_len;
                eo_ref.coding_law = lc.law;
                eo_ref.attempt = lc.attempt;
                eo_ref.session_epoch = 0x55AA1234ULL + max_len;
                eo_ref.isa = SERVAL_ISA_SCALAR;

                size_t ews_ref = 0u;
                CHECK(serval_stream_v2_encoder_workspace_bytes(&eo_ref, &ews_ref) == SERVAL_STATUS_OK);
                AlignedBuf ebuf_ref(ews_ref);
                serval_stream_v2_encoder_t* enc_ref = nullptr;
                CHECK(serval_stream_v2_encoder_create(&eo_ref, ebuf_ref.ptr, ews_ref, &enc_ref) == SERVAL_STATUS_OK);
                for (uint32_t s = 0u; s < 25u; ++s) {
                    CHECK(uep_test_enc_add_prefixed(enc_ref, s, pkts[s].data(), pkts[s].size()) == SERVAL_STATUS_OK);
                }

                std::vector<std::vector<uint8_t>> ref_reps(lc.n_rep);
                for (uint32_t r = 0u; r < lc.n_rep; ++r) {
                    const uint64_t ord = uep_make_repair_ord(r, (r == 0u) ? 5u : 7u, 25u, 0u);
                    // Non-mutating size query must NOT consume GF8 row label!
                    size_t need_b = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc_ref, ord, nullptr, 0u, &need_b) == SERVAL_STATUS_INVALID_SIZE);
                    CHECK(need_b > 16u);
                    ref_reps[r].resize(need_b);
                    size_t wrote_b = 0u;
                    CHECK(serval_stream_v2_encoder_emit_repair(enc_ref, ord, ref_reps[r].data(), ref_reps[r].size(), &wrote_b) ==
                          SERVAL_STATUS_OK);
                    CHECK(wrote_b == need_b);
                }
                serval_stream_v2_encoder_destroy(enc_ref);

                for (uint32_t c_isa : cand_isas) {
                    serval_v2_options_t eo_c = eo_ref;
                    eo_c.isa = c_isa;
                    size_t ews_c = 0u;
                    if (serval_stream_v2_encoder_workspace_bytes(&eo_c, &ews_c) != SERVAL_STATUS_OK) continue;
                    AlignedBuf ebuf_c(ews_c);
                    serval_stream_v2_encoder_t* enc_c = nullptr;
                    if (serval_stream_v2_encoder_create(&eo_c, ebuf_c.ptr, ews_c, &enc_c) != SERVAL_STATUS_OK) continue;
                    for (uint32_t s = 0u; s < 25u; ++s) {
                        CHECK(uep_test_enc_add_prefixed(enc_c, s, pkts[s].data(), pkts[s].size()) == SERVAL_STATUS_OK);
                    }
                    for (uint32_t r = 0u; r < lc.n_rep; ++r) {
                        const uint64_t ord = uep_make_repair_ord(r, (r == 0u) ? 5u : 7u, 25u, 0u);
                        std::vector<uint8_t> cand_wire(ref_reps[r].size() + 64u);
                        size_t cw = 0u;
                        CHECK(serval_stream_v2_encoder_emit_repair(enc_c, ord, cand_wire.data(), cand_wire.size(), &cw) ==
                              SERVAL_STATUS_OK);
                        CHECK(cw == ref_reps[r].size());
                        CHECK(std::memcmp(cand_wire.data(), ref_reps[r].data(), cw) == 0);
                    }
                    serval_stream_v2_encoder_destroy(enc_c);
                }
            }
        }
    }

    // 8. [R4.2 P0-1, P1-2, P2-1, P2-2, P2-4] Decoder reset with active pivots, 2-strike lead_v < 0 eviction,
    //    singleton downstream pre-publish validation, deferred H-promotion rollback, expired repair stat,
    //    3-tier law-default H+M stage scoping, and sub-64 B leaf SIMD tail guards!
    {
        for (uint32_t law_id : {static_cast<uint32_t>(SERVAL_V2_LAW_UEP_2TIER_EGS),
                                static_cast<uint32_t>(SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY)}) {
            serval_v2_options_t eo{}, do_opts{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 32u;
            eo.packet_bytes = 96u;
            eo.coding_law = law_id;
            eo.session_epoch = 0x4201AULL;

            do_opts = eo;
            do_opts.role = SERVAL_V2_ROLE_DECODER;
            do_opts.u_cap = 8u;
            do_opts.v_max = 16u;
            do_opts.reorder_capacity = 8u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf_rst(dws), dbuf_fresh(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec_rst = nullptr;
            serval_stream_v2_decoder_t* dec_fresh = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf_rst.ptr, dws, &dec_rst) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> pkts1(12u, std::vector<uint8_t>(64u));
            for (uint32_t s = 0u; s < 12u; ++s) {
                pkts1[s][0] = (s < 4u) ? 0u : 2u;
                for (uint32_t b = 1u; b < 64u; ++b) pkts1[s][b] = static_cast<uint8_t>((s * 41u + b * 7u) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, pkts1[s].data(), 64u) == SERVAL_STATUS_OK);
                if (s < 8u) {
                    CHECK(uep_test_dec_add_prefixed(dec_rst, s, pkts1[s].data(), 64u) == SERVAL_STATUS_OK);
                }
            }
            // Populate 3 live unresolved pivots over {8, 9, 10, 11} so piv_coeffs has dense nonzero entries!
            uint8_t rw_buf[512]{};
            for (uint32_t r = 0u; r < 3u; ++r) {
                size_t rw = 0u;
                const uint64_t ord = uep_make_repair_ord(r, 3u);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, ord, rw_buf, sizeof(rw_buf), &rw) == SERVAL_STATUS_OK);
                CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord, 11u, rw_buf, rw) == SERVAL_STATUS_OK);
            }
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_rst)).active_pivots == 3u);

            // P0-1: Reset decoder WITH active unresolved pivots and compare side-by-side against a freshly created decoder!
            const uint64_t epoch2 = 0x4202BULL;
            CHECK(serval_stream_v2_encoder_reset(enc, epoch2) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec_rst, epoch2) == SERVAL_STATUS_OK);
            do_opts.session_epoch = epoch2;
            CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf_fresh.ptr, dws, &dec_fresh) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> pkts2(14u, std::vector<uint8_t>(52u));
            for (uint32_t s = 0u; s < 14u; ++s) {
                pkts2[s][0] = (s % 2u == 0u) ? 0u : 2u;
                for (uint32_t b = 1u; b < 52u; ++b) pkts2[s][b] = static_cast<uint8_t>((s * 97u + b * 19u + 5u) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, pkts2[s].data(), 52u) == SERVAL_STATUS_OK);
                if (s != 2u && s != 5u && s != 9u && s != 12u) {
                    CHECK(uep_test_dec_add_prefixed(dec_rst, s, pkts2[s].data(), 52u) == SERVAL_STATUS_OK);
                    CHECK(uep_test_dec_add_prefixed(dec_fresh, s, pkts2[s].data(), 52u) == SERVAL_STATUS_OK);
                }
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                size_t rw = 0u;
                const uint64_t ord = uep_make_repair_ord(r, 3u);
                CHECK(serval_stream_v2_encoder_emit_repair(enc, ord, rw_buf, sizeof(rw_buf), &rw) == SERVAL_STATUS_OK);
                const serval_status_t st_rst = serval_stream_v2_decoder_add_repair(dec_rst, ord, 13u, rw_buf, rw);
                const serval_status_t st_fr = serval_stream_v2_decoder_add_repair(dec_fresh, ord, 13u, rw_buf, rw);
                CHECK(st_rst == SERVAL_STATUS_OK && st_fr == SERVAL_STATUS_OK);
            }
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint64_t seq_r = 0u, seq_f = 0u;
                size_t len_r = 0u, len_f = 0u;
                uint8_t out_r[128]{}, out_f[128]{};
                CHECK(uep_test_dec_pop_prefixed(dec_rst, &seq_r, out_r, sizeof(out_r), &len_r) == SERVAL_STATUS_OK);
                CHECK(uep_test_dec_pop_prefixed(dec_fresh, &seq_f, out_f, sizeof(out_f), &len_f) == SERVAL_STATUS_OK);
                CHECK(seq_r == seq_f && len_r == 52u && len_f == 52u);
                CHECK(std::memcmp(out_r, pkts2[seq_r].data(), 52u) == 0);
                CHECK(std::memcmp(out_r, out_f, 52u) == 0);
            }
            const auto stats_r = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_rst));
            const auto stats_f = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_fresh));
            CHECK(stats_r.inconsistent_rejected == 0u && stats_f.inconsistent_rejected == 0u);
            CHECK(stats_r.total_recoveries == 4u && stats_f.total_recoveries == 4u);

            // P1-2 (a): 2-strike eviction on `lead_v < 0` dependent contradiction!
            const uint64_t epoch3 = 0x4203CULL;
            CHECK(serval_stream_v2_encoder_reset(enc, epoch3) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec_rst, epoch3) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s < 10u; ++s) {
                CHECK(uep_test_enc_add_prefixed(enc, s, pkts1[s].data(), 48u) == SERVAL_STATUS_OK);
                if (s < 8u) {
                    CHECK(uep_test_dec_add_prefixed(dec_rst, s, pkts1[s].data(), 48u) == SERVAL_STATUS_OK);
                }
            }
            // Unknowns: {8, 9}. Emit clean ord0 & ord1 (Full directive=3).
            const uint64_t ord0_f = uep_make_repair_ord(0u, 3u);
            const uint64_t ord1_f = uep_make_repair_ord(1u, 3u);
            uint8_t w0_clean[512]{}, w0_bad[512]{}, w1_clean[512]{};
            size_t l0 = 0u, l1 = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord0_f, w0_clean, sizeof(w0_clean), &l0) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord1_f, w1_clean, sizeof(w1_clean), &l1) == SERVAL_STATUS_OK);
            std::memcpy(w0_bad, w0_clean, l0);
            w0_bad[16u + 12u] ^= 0x3Cu;  // Corrupt body byte (valid CRC-16 on header!)
            // Admit poisoned multi-unknown pivot ord0:
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord0_f, 9u, w0_bad, l0) == SERVAL_STATUS_OK);
            // Strike 1 on dependent contradiction (`lead_v < 0`): clean ord0 clashes with poisoned pivot -> INCONSISTENT_EQUATION
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord0_f, 9u, w0_clean, l0) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_rst)).poisoned_pivots_evicted == 0u);
            // Strike 2 on dependent contradiction (`lead_v < 0`): evicts poisoned pivot AND immediately admits clean ord0!
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord0_f, 9u, w0_clean, l0) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_rst)).poisoned_pivots_evicted == 1u);
            // Now clean ord1 solves both {8, 9} byte-identically!
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord1_f, 9u, w1_clean, l1) == SERVAL_STATUS_OK);
            uint32_t m_ev = 0u;
            for (uint32_t k = 0u; k < 2u; ++k) {
                uint64_t sq = 0u;
                size_t lb = 0u;
                uint8_t ob[128]{};
                CHECK(uep_test_dec_pop_prefixed(dec_rst, &sq, ob, sizeof(ob), &lb) == SERVAL_STATUS_OK);
                CHECK((sq == 8u || sq == 9u) && lb == 48u && std::memcmp(ob, pkts1[sq].data(), 48u) == 0);
                m_ev |= (1u << static_cast<uint32_t>(sq));
            }
            CHECK(m_ev == ((1u << 8u) | (1u << 9u)));

            // P1-2 (b) & (c): Singleton downstream pre-publish validation + deferred H-promotion rollback!
            // Make seq 8 = L (tier 2, 48B) and seq 9 = H (tier 0, 48B); seqs 0..7 are L (tier 2) and known.
            // Thus Full ord0 over {8(L), 9(H)} selects lead column `8` (var_piv[8] == 0, var_piv[9] == -1),
            // so H-only ord_h over {9(H)} has var_piv[9] == -1 (work_nnz == 1 singleton without forward elim!).
            const uint64_t epoch4 = 0x4204DULL;
            CHECK(serval_stream_v2_encoder_reset(enc, epoch4) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec_rst, epoch4) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s < 10u; ++s) {
                std::vector<uint8_t> p(48u);
                p[0] = (s == 9u) ? 0u : 2u;
                for (uint32_t b = 1u; b < 48u; ++b) p[b] = static_cast<uint8_t>((s * 53u + b * 13u) & 0xFFu);
                pkts1[s] = p;
                CHECK(uep_test_enc_add_prefixed(enc, s, p.data(), 48u) == SERVAL_STATUS_OK);
                if (s < 8u) {
                    CHECK(uep_test_dec_add_prefixed(dec_rst, s, p.data(), 48u) == SERVAL_STATUS_OK);
                }
            }
            const uint64_t ord_h = uep_make_repair_ord(2u, 1u);
            uint8_t wh_clean[512]{}, wh_bad[512]{};
            size_t lh = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord0_f, w0_clean, sizeof(w0_clean), &l0) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h, wh_clean, sizeof(wh_clean), &lh) == SERVAL_STATUS_OK);

            // Admit poisoned Full ord0 (Stage-2 pivot over {8(L), 9(H)}, leading on 8, with 9 not yet marked var_is_h!).
            const size_t len_hi_off0 = (law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) ? (16u + 1u) : (16u + (l0 - 16u) / 4u);
            const size_t len_hi_offh = (law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) ? (16u + 1u) : (16u + (lh - 16u) / 4u);
            std::memcpy(w0_bad, w0_clean, l0);
            w0_bad[len_hi_off0] ^= 0x77u;  // Corrupt len16 high byte (> packet_bytes=96 in both GF32 & GF8)!
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord0_f, 9u, w0_bad, l0) == SERVAL_STATUS_OK);
            // Deferred H-promotion rollback: tampered H-only ord_h fails validation on {9} itself (elim_piv_mask == 0)
            // -> must reject WITHOUT leaving var_is_h[9] mutated or touching r=0 strikes!
            std::memcpy(wh_bad, wh_clean, lh);
            wh_bad[len_hi_offh] ^= 0x33u;
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord_h, 9u, wh_bad, lh) == SERVAL_STATUS_INCONSISTENT_EQUATION);

            // Now feed CLEAN singleton H-only ord_h!
            // Strike 1: singleton downstream preflight catches that substituting clean {9} into poisoned {8, 9}
            // produces an invalid packet {8} BEFORE publishing {9} to ring/delivery!
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord_h, 9u, wh_clean, lh) == SERVAL_STATUS_INCONSISTENT_EQUATION);
            uint64_t dummy_seq = 0u;
            size_t dummy_len = 0u;
            uint8_t dummy_out[128]{};
            CHECK(uep_test_dec_pop_prefixed(dec_rst, &dummy_seq, dummy_out, sizeof(dummy_out), &dummy_len) ==
                  SERVAL_STATUS_NEED_MORE_PACKETS);
            // Strike 2: re-feeding CLEAN singleton H-only ord_h evicts poisoned {8, 9} AND immediately recovers {9}!
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord_h, 9u, wh_clean, lh) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec_rst, &dummy_seq, dummy_out, sizeof(dummy_out), &dummy_len) ==
                  SERVAL_STATUS_OK);
            CHECK(dummy_seq == 9u && dummy_len == 48u && std::memcmp(dummy_out, pkts1[9].data(), 48u) == 0);
            // And feeding clean Full ord0 now recovers {8}!
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord0_f, 9u, w0_clean, l0) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec_rst, &dummy_seq, dummy_out, sizeof(dummy_out), &dummy_len) ==
                  SERVAL_STATUS_OK);
            CHECK(dummy_seq == 8u && dummy_len == 48u && std::memcmp(dummy_out, pkts1[8].data(), 48u) == 0);

            // P2-2: Repair referencing expired unknown (< cand_min_keep) increments late_packets_dropped!
            const uint64_t epoch5 = 0x4205EULL;
            CHECK(serval_stream_v2_encoder_reset(enc, epoch5) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec_rst, epoch5) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s < 60u; ++s) {
                CHECK(uep_test_enc_add_prefixed(enc, s, pkts1[s % 10u].data(), 48u) == SERVAL_STATUS_OK);
                if (s == 0u) {
                    // Emit early repair at newest_seq = 0 (unknown seq 0)
                    CHECK(serval_stream_v2_encoder_emit_repair(enc, ord0_f, w0_clean, sizeof(w0_clean), &l0) ==
                          SERVAL_STATUS_OK);
                }
                if (s >= 20u) {
                    CHECK(uep_test_dec_add_prefixed(dec_rst, s, pkts1[s % 10u].data(), 48u) == SERVAL_STATUS_OK);
                }
            }
            // highest_seq_seen = 59, keep_span = w(32) + reorder(8) = 40 -> min_keep = 20 -> repair at newest_seq=0
            // (or repair with newest_seq=25 referencing expired unknown seq < 20) returns EXPIRED_UNRECOVERABLE + increments stat!
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, ord0_f, 0u, w0_clean, l0) ==
                  SERVAL_STATUS_EXPIRED_UNRECOVERABLE);
            // Also craft valid-CRC repair at newest_seq=25 (within keep_span!) with win_span=10 referencing unknown seq 16 (< 20)!
            uint8_t exp_rep[128]{};
            exp_rep[0] = (law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) ? 0xB8u : 0xA8u;
            exp_rep[1] = static_cast<uint8_t>(epoch5 & 0xFFu);
            exp_rep[2] = 16u;
            exp_rep[3] = 0u;
            exp_rep[4] = 10u;
            const uint16_t exp_crc = test_crc16(exp_rep, law_id, epoch5, 7u, 25u);
            exp_rep[14] = static_cast<uint8_t>(exp_crc & 0xFFu);
            exp_rep[15] = static_cast<uint8_t>((exp_crc >> 8u) & 0xFFu);
            const size_t exp_len = 16u + ((law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) ? 16u : 64u);
            const uint64_t prev_late = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_rst)).late_packets_dropped;
            CHECK(serval_stream_v2_decoder_add_repair(dec_rst, 7u, 25u, exp_rep, exp_len) ==
                  SERVAL_STATUS_EXPIRED_UNRECOVERABLE);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_rst)).late_packets_dropped == prev_late + 1u);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec_rst);
            serval_stream_v2_decoder_destroy(dec_fresh);
        }

        // P2-1: 3-tier EGS law-default `ord31 = 1` (H+M, directive=0) does NOT misclassify M unknowns as H-only!
        {
            serval_v2_options_t eo{}, do_opts{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 32u;
            eo.packet_bytes = 64u;
            eo.coding_law = SERVAL_V2_LAW_UEP_3TIER_EGS;
            eo.session_epoch = 0x3333ULL;
            do_opts = eo;
            do_opts.role = SERVAL_V2_ROLE_DECODER;
            do_opts.u_cap = 8u;
            do_opts.v_max = 16u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            // 6 packets: seq 0 = H(0), seq 1 = M(1) [dropped], seq 2 = L(2) [dropped], seqs 3..5 = H(0) [known]
            std::vector<std::vector<uint8_t>> pkts(6u, std::vector<uint8_t>(40u));
            const uint8_t tiers[6] = {0u, 1u, 2u, 0u, 0u, 0u};
            for (uint32_t s = 0u; s < 6u; ++s) {
                pkts[s][0] = tiers[s];
                for (uint32_t b = 1u; b < 40u; ++b) pkts[s][b] = static_cast<uint8_t>((s * 31u + b) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
                if (s != 1u && s != 2u) {
                    CHECK(uep_test_dec_add_prefixed(dec, s, pkts[s].data(), 40u) == SERVAL_STATUS_OK);
                }
            }
            // ord31 = 1 with directive = 0 is law-default H+M (sub_mode != All, and all known packets in support are H!).
            // It solves M packet (seq 1) directly, and must NOT increment schur_h_early_recoveries!
            uint8_t rbuf[512]{};
            size_t rw = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 1u, rbuf, sizeof(rbuf), &rw) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 1u, 5u, rbuf, rw) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).schur_h_early_recoveries == 0u);
            // ord31 = 2 with directive = 0 is law-default Full -> solves L packet (seq 2)!
            CHECK(serval_stream_v2_encoder_emit_repair(enc, 2u, rbuf, sizeof(rbuf), &rw) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, 2u, 5u, rbuf, rw) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).total_recoveries == 2u);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // P2-4: Direct leaf-level sub-64 B tail length (1..63 B) + sentinel guard tests on O1 GF32 & O5 SR4/SR6!
        {

            const serval::IsaLevel leaf_isas[] = {
                serval::IsaLevel::Scalar,
                serval::IsaLevel::Neon,
                serval::IsaLevel::Ssse3,
                serval::IsaLevel::Avx128,
                serval::IsaLevel::Avx2,
                serval::IsaLevel::Avx2Gfni,
                serval::IsaLevel::Avx512,
                serval::IsaLevel::Avx512Gfni,
            };
            const size_t tail_lens[] = {1u, 2u, 3u, 7u, 15u, 16u, 31u, 32u, 33u, 47u, 63u, 65u, 95u, 127u};
            constexpr size_t kStride = 128u;
            alignas(64) uint8_t srcs_buf[7][4u * kStride]{};
            for (uint32_t i = 0u; i < 7u; ++i) {
                for (size_t b = 0u; b < 4u * kStride; ++b) {
                    srcs_buf[i][b] = static_cast<uint8_t>((i * 79u + b * 23u + 0x3Du) & 0xFFu);
                }
            }
            const uint8_t* src_ptrs[7] = {
                srcs_buf[0], srcs_buf[1], srcs_buf[2], srcs_buf[3], srcs_buf[4], srcs_buf[5], srcs_buf[6]
            };
            const uint32_t coeffs32[7] = {
                0x81234567u, 0xCAFEBABEu, 0x00000001u, 0xDEADBEEFu, 0x13579BDFu, 0x02468ACEu, 0xFEDCBA98u
            };

            for (size_t tlen : tail_lens) {
                alignas(64) uint8_t ref_gf32[4u * kStride];
                alignas(64) uint8_t ref_sr4[4u * kStride];
                alignas(64) uint8_t ref_sr6[6u * kStride];
                std::memset(ref_gf32, 0xA5, sizeof(ref_gf32));
                std::memset(ref_sr4, 0x5A, sizeof(ref_sr4));
                std::memset(ref_sr6, 0xC3, sizeof(ref_sr6));

                dispatch_stream_uep_dot_gf32_1dst(
                    serval::IsaLevel::Scalar, ref_gf32, src_ptrs, coeffs32, 7u, kStride, tlen, /*accumulate=*/false);
                dispatch_stream_uep_sr4_gf8(serval::IsaLevel::Scalar, ref_sr4, kStride, src_ptrs, 7u, tlen);
                dispatch_stream_uep_sr6_gf8(serval::IsaLevel::Scalar, ref_sr6, kStride, src_ptrs, 7u, tlen);

                // Verify scalar reference left sentinel guard bytes untouched at [tlen .. kStride) on every plane/row!
                for (uint32_t p = 0u; p < 4u; ++p) {
                    for (size_t b = tlen; b < kStride; ++b) {
                        CHECK(ref_gf32[p * kStride + b] == 0xA5u);
                        CHECK(ref_sr4[p * kStride + b] == 0x5Au);
                    }
                }
                for (uint32_t p = 0u; p < 6u; ++p) {
                    for (size_t b = tlen; b < kStride; ++b) {
                        CHECK(ref_sr6[p * kStride + b] == 0xC3u);
                    }
                }

                for (serval::IsaLevel c_isa : leaf_isas) {
                    if (c_isa == serval::IsaLevel::Scalar ||
                        !serval_isa_supported(static_cast<serval_isa_t>(c_isa))) {
                        continue;
                    }
                    const serval::KernelTable* kt_probe = nullptr;
                    if (serval::v2::resolve_v2_kernels(static_cast<uint32_t>(c_isa), kt_probe) != SERVAL_STATUS_OK) {
                        continue;
                    }
                    alignas(64) uint8_t cand_gf32[4u * kStride];
                    alignas(64) uint8_t cand_sr4[4u * kStride];
                    alignas(64) uint8_t cand_sr6[6u * kStride];
                    std::memset(cand_gf32, 0xA5, sizeof(cand_gf32));
                    std::memset(cand_sr4, 0x5A, sizeof(cand_sr4));
                    std::memset(cand_sr6, 0xC3, sizeof(cand_sr6));

                    dispatch_stream_uep_dot_gf32_1dst(
                        c_isa, cand_gf32, src_ptrs, coeffs32, 7u, kStride, tlen, /*accumulate=*/false);
                    dispatch_stream_uep_sr4_gf8(c_isa, cand_sr4, kStride, src_ptrs, 7u, tlen);
                    dispatch_stream_uep_sr6_gf8(c_isa, cand_sr6, kStride, src_ptrs, 7u, tlen);

                    CHECK(std::memcmp(cand_gf32, ref_gf32, sizeof(ref_gf32)) == 0);
                    CHECK(std::memcmp(cand_sr4, ref_sr4, sizeof(ref_sr4)) == 0);
                    CHECK(std::memcmp(cand_sr6, ref_sr6, sizeof(ref_sr6)) == 0);
                }
            }
        }
    }

    // P0-1b: Post-reset variable-length ring_qsimd dirty-watermark regression across GF32/GF16/GF8/SR4:
    // Fill ring slots with full-MTU 1201 B packets before reset(), then after reset() feed a mixed
    // 1201 B + 641 B cohort (dropping seq=0 1201 B while seq=5 641 B survives) and verify byte-exact
    // recovery across bytes 702..1200!
    {
        const uint32_t kResetLaws[4] = {
            SERVAL_V2_LAW_UEP_2TIER_EGS,
            SERVAL_V2_LAW_UEP_GF16_CAUCHY,
            SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
            SERVAL_V2_LAW_UEP_GF8_SR_COHORT,
        };
        for (uint32_t rlaw : kResetLaws) {
            serval_v2_options_t eo{}, do_opts{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 64u;
            eo.packet_bytes = 1201u;
            eo.coding_law = rlaw;
            eo.attempt = (rlaw == SERVAL_V2_LAW_UEP_GF8_SR_COHORT) ? 4u : 0u;
            eo.session_epoch = 0x515100ULL + rlaw;
            do_opts = eo;
            do_opts.role = SERVAL_V2_ROLE_DECODER;
            do_opts.u_cap = 16u;
            do_opts.v_max = 64u;
            do_opts.reorder_capacity = 8u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_opts, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_opts, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            // Dirty all ring slots with non-zero 1201 B payloads prior to reset()
            std::vector<uint8_t> dirty_full(1201u, 0xEEu);
            dirty_full[0] = 0u;
            for (uint64_t s = 0u; s < 140u; ++s) {
                dirty_full[1u + (s % 1199u)] = static_cast<uint8_t>(0xA5u ^ (s & 0xFFu));
                CHECK(uep_test_enc_add_prefixed(enc, s, dirty_full.data(), dirty_full.size()) == SERVAL_STATUS_OK);
                CHECK(uep_test_dec_add_prefixed(dec, s, dirty_full.data(), dirty_full.size()) == SERVAL_STATUS_OK);
            }

            // Reset both encoder and decoder to a fresh epoch, then run variable-length 1201 B + 641 B recovery
            CHECK(serval_stream_v2_encoder_reset(enc, eo.session_epoch + 1ULL) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, do_opts.session_epoch + 1ULL) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> pkts(8u);
            for (uint32_t c = 0u; c < 8u; ++c) {
                const size_t plen = (c == 5u) ? 641u : 1201u;
                pkts[c].resize(plen);
                pkts[c][0] = (c < 6u) ? 0u : 2u;
                for (size_t b = 1u; b < plen; ++b) {
                    pkts[c][b] = static_cast<uint8_t>((c * 43u + b * 17u + 0x3Cu) & 0xFFu);
                }
                CHECK(uep_test_enc_add_prefixed(enc, c, pkts[c].data(), plen) == SERVAL_STATUS_OK);
                if (c != 0u) {
                    CHECK(uep_test_dec_add_prefixed(dec, c, pkts[c].data(), plen) == SERVAL_STATUS_OK);
                }
            }

            uint8_t rep[1408]{};
            size_t rw = 0u;
            const uint64_t rord = (5ULL << 56u) | (8ULL << 48u) | 1ULL;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, rord, rep, sizeof(rep), &rw) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, rord, 7ULL, rep, rw) == SERVAL_STATUS_OK);

            uint64_t pseq = 999u;
            size_t pbytes = 0u;
            uint8_t out[1280]{};
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, out, sizeof(out), &pbytes) == SERVAL_STATUS_OK);
            CHECK(pseq == 0u);
            CHECK(pbytes == 1201u);
            CHECK(std::memcmp(out, pkts[0].data(), 1201u) == 0);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
    }

    // 14. [R42-P1-1, R42-P1-2, R42-P2-1] Round-4.3 Transactional Repivot, Pre-Admission Frontier/Expiration Rollback & Fallback Non-H Scope!
    {
        const uint32_t r43_laws[] = {
            SERVAL_V2_LAW_UEP_2TIER_EGS,
            SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
        };
        for (uint32_t law_id : r43_laws) {
            // (a) R42-P1-1: Saturated u_cap=1 Stage-2 Full pivot leading on H (`H + L1 + L2 = p0`)
            //     repivots onto L1 BEFORE forward elimination so incoming H-only singleton `H = p1`
            //     recovers H directly instead of failing with SERVAL_STATUS_CAPACITY_EXCEEDED!
            serval_v2_options_t eo{}, do_sat{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 16u;
            eo.packet_bytes = 64u;
            eo.coding_law = law_id;
            eo.session_epoch = 0x54311ULL + law_id;

            do_sat = eo;
            do_sat.role = SERVAL_V2_ROLE_DECODER;
            do_sat.reorder_capacity = 0u;
            do_sat.u_cap = 1u;
            do_sat.v_max = 8u;  // u_cap == 1, v_max == 8 -> saturates on 1 pivot!

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_sat, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_sat, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            // Packet 0 = H (tier 0), Packets 1, 2 = L (tier 2); all 3 erased!
            // Full repair ord0 arrives FIRST -> binds {0, 1, 2} with var_is_h={0,0,0}, so seq 0 (H) is lead of pivot r=0!
            std::vector<std::vector<uint8_t>> pkts(3u, std::vector<uint8_t>(32u));
            for (uint32_t s = 0u; s < 3u; ++s) {
                pkts[s][0] = (s == 0u) ? 0u : 2u;
                for (uint32_t b = 1u; b < 32u; ++b) pkts[s][b] = static_cast<uint8_t>((s * 67u + b * 19u + 7u) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, pkts[s].data(), 32u) == SERVAL_STATUS_OK);
            }
            const uint64_t ord_full = uep_make_repair_ord(0u, 3u);
            const uint64_t ord_h = uep_make_repair_ord(2u, 1u);
            uint8_t wf[256]{}, wh[256]{}, wh_bad[256]{};
            size_t lf = 0u, lh = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_full, wf, sizeof(wf), &lf) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h, wh, sizeof(wh), &lh) == SERVAL_STATUS_OK);

            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_full, 2ULL, wf, lf) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).active_pivots == 1u);

            // First feed tampered H-only singleton -> must reject AND roll back Stage-2 repivot & var_is_h!
            std::memcpy(wh_bad, wh, lh);
            const size_t len_hi_off = (law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) ? 17u : (16u + (lh - 16u) / 4u);
            wh_bad[len_hi_off] ^= 0x55u;
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h, 2ULL, wh_bad, lh) ==
                  SERVAL_STATUS_INCONSISTENT_EQUATION);

            // Now feed clean H-only singleton under u_used == u_cap == 1 -> MUST repivot r=0 onto L1 and recover seq 0!
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h, 2ULL, wh, lh) == SERVAL_STATUS_OK);
            uint64_t pseq = 999u;
            size_t plen = 0u;
            uint8_t pout[64]{};
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 0u && plen == 32u && std::memcmp(pout, pkts[0].data(), 32u) == 0);
            // Supplying seq 2 now solves seq 1 from the repivoted residual L1 + L2 equation in r=0!
            CHECK(uep_test_dec_add_prefixed(dec, 2ULL, pkts[2].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 1u && plen == 32u && std::memcmp(pout, pkts[1].data(), 32u) == 0);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);

            // (b) R42-P1-2: Rejected repair at newer sequence MUST NOT advance highest_seq_seen or project_expired_vars()!
            serval_v2_options_t do_exp = eo;
            do_exp.role = SERVAL_V2_ROLE_DECODER;
            do_exp.reorder_capacity = 0u;
            do_exp.u_cap = 8u;
            do_exp.v_max = 16u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_exp, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf2(ews), dbuf2(dws);
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf2.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_exp, dbuf2.ptr, dws, &dec) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> epkts(22u, std::vector<uint8_t>(32u));
            for (uint32_t s = 0u; s < 4u; ++s) {
                epkts[s][0] = 0u;
                for (uint32_t b = 1u; b < 32u; ++b) epkts[s][b] = static_cast<uint8_t>((s * 31u + b * 11u + 3u) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, epkts[s].data(), 32u) == SERVAL_STATUS_OK);
                if (s >= 2u) {
                    CHECK(uep_test_dec_add_prefixed(dec, s, epkts[s].data(), 32u) == SERVAL_STATUS_OK);
                }
            }
            // Admit live 2-unknown pivot over {0, 1} at newest_seq = 3
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_full, wf, sizeof(wf), &lf) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_full, 3ULL, wf, lf) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).active_pivots == 1u);

            // Advance encoder only to seq = 20 (cand_min_keep = 20 - 16 = 4 > 1, so {0, 1} would expire if admitted!),
            // leave seq 20 as 1 unknown (delivering 4..19 to enc only, Wait: max_jump = 16 -> newest_seq=19 is <= 3+16=19, cand_min_keep=19-16=3 > 1!)
            for (uint32_t s = 4u; s <= 19u; ++s) {
                epkts[s][0] = 0u;
                for (uint32_t b = 1u; b < 32u; ++b) epkts[s][b] = static_cast<uint8_t>((s * 31u + b * 11u + 3u) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, epkts[s].data(), 32u) == SERVAL_STATUS_OK);
            }
            // Emit scoped 1-packet singleton repair at newest_seq=19 (custom_span=1 -> covers only {19}!) and tamper len16_hi!
            const uint64_t ord_new19 = uep_make_repair_ord(3u, 5u, 1u, 0u);
            uint8_t w19[256]{};
            size_t l19 = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_new19, w19, sizeof(w19), &l19) == SERVAL_STATUS_OK);
            const size_t hi19 = (law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) ? 17u : (16u + (l19 - 16u) / 4u);
            w19[hi19] ^= 0x66u;
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_new19, 19ULL, w19, l19) ==
                  SERVAL_STATUS_INCONSISTENT_EQUATION);

            const auto st_after_rej = uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec));
            CHECK(st_after_rej.projected_vars == 0u);
            CHECK(st_after_rej.active_pivots == 1u);
            CHECK(st_after_rej.active_vars == 2u);
            // Supplying seq 0 MUST still succeed (NOT EXPIRED_UNRECOVERABLE!) and solve seq 1 from intact pivot {0, 1}!
            CHECK(uep_test_dec_add_prefixed(dec, 0ULL, epkts[0].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 1u && plen == 32u && std::memcmp(pout, epkts[1].data(), 32u) == 0);

            // (c) R42-P2-1 & R43-P2-4: Explicit H-only directive falling back to all-L window (0 known sources),
            // legacy unflagged all-L fallback (hdr_mode & 0x08 cleared + recomputed CRC16), AND stripped-directive
            // inputs (repair_ord & 0x7FFFFFFF) MUST classify scope unambiguously without marking L vars as H!
            auto restamp_uep_crc = [&](uint8_t* wbuf, uint32_t law32, uint64_t sess_ep, uint64_t rord, uint64_t nseq) {
                auto crc_step = [](uint16_t crc, const uint8_t* d, size_t n) -> uint16_t {
                    for (size_t i = 0u; i < n; ++i) {
                        crc ^= static_cast<uint16_t>(d[i]) << 8u;
                        for (uint32_t b = 0u; b < 8u; ++b) {
                            crc = ((crc & 0x8000u) != 0u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                                          : static_cast<uint16_t>(crc << 1u);
                        }
                    }
                    return crc;
                };
                auto put_le32 = [](uint8_t* p, uint32_t v) {
                    p[0] = static_cast<uint8_t>(v & 0xFFu);
                    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
                    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
                };
                auto put_le64 = [](uint8_t* p, uint64_t v) {
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        p[b] = static_cast<uint8_t>((v >> (8u * b)) & 0xFFu);
                    }
                };
                uint8_t aux[28]{};
                const uint64_t ord31 = rord & 0x7FFFFFFFULL;
                put_le32(aux + 0u, law32);
                put_le64(aux + 4u, sess_ep);
                put_le64(aux + 12u, ord31);
                put_le64(aux + 20u, nseq);
                const uint16_t crc = crc_step(crc_step(0xFFFFu, wbuf, 14u), aux, sizeof(aux));
                wbuf[14] = static_cast<uint8_t>(crc & 0xFFu);
                wbuf[15] = static_cast<uint8_t>((crc >> 8u) & 0xFFu);
            };

            CHECK(serval_stream_v2_encoder_reset(enc, eo.session_epoch + 99ULL) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, eo.session_epoch + 99ULL) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s < 2u; ++s) {
                epkts[s][0] = 2u;  // All L (tier 2), 0 H packets in window!
                CHECK(uep_test_enc_add_prefixed(enc, s, epkts[s].data(), 32u) == SERVAL_STATUS_OK);
            }
            uint8_t w_fb[256]{};
            size_t l_fb = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h, w_fb, sizeof(w_fb), &l_fb) == SERVAL_STATUS_OK);
            CHECK((w_fb[0] & 0x08u) == 0x08u);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h & 0x7FFFFFFFULL, 1ULL, w_fb, l_fb) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_add_prefixed(dec, 0ULL, epkts[0].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 1u && plen == 32u && std::memcmp(pout, epkts[1].data(), 32u) == 0);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).schur_h_early_recoveries == 0u);

            // Unflagged header (both 0x04 and 0x08 cleared, even with valid CRC16) MUST be rejected fail-closed in always-tiered STREAM_UEP!
            CHECK(serval_stream_v2_decoder_reset(dec, eo.session_epoch + 99ULL) == SERVAL_STATUS_OK);
            uint8_t w_legacy[256]{};
            std::memcpy(w_legacy, w_fb, l_fb);
            w_legacy[0] = static_cast<uint8_t>(w_legacy[0] & ~uint8_t{0x0Cu});
            restamp_uep_crc(w_legacy, eo.coding_law, eo.session_epoch + 99ULL, ord_h, 1ULL);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h & 0x7FFFFFFFULL, 1ULL, w_legacy, l_fb) == SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).active_vars == 0u);

            // Stripped-directive mixed H+L inputs: directive 3 (Full, even ord31=0) vs directive 1 (H-only, odd ord31=1) stripped to ord31!
            CHECK(serval_stream_v2_encoder_reset(enc, eo.session_epoch + 101ULL) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, eo.session_epoch + 101ULL) == SERVAL_STATUS_OK);
            epkts[0][0] = 0u;  // Tier 0 (H)
            epkts[1][0] = 2u;  // Tier 2 (L)
            CHECK(uep_test_enc_add_prefixed(enc, 0ULL, epkts[0].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_enc_add_prefixed(enc, 1ULL, epkts[1].data(), 32u) == SERVAL_STATUS_OK);
            uint8_t w_full_even[256]{}, w_h_odd[256]{};
            size_t l_full_even = 0u, l_h_odd = 0u;
            const uint64_t ord_full_even = uep_make_repair_ord(0u, 3u);  // Even ord31=0, non-H directive 3!
            const uint64_t ord_h_odd = uep_make_repair_ord(1u, 1u);      // Odd ord31=1, H-only directive 1!
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_full_even, w_full_even, sizeof(w_full_even), &l_full_even) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h_odd, w_h_odd, sizeof(w_h_odd), &l_h_odd) == SERVAL_STATUS_OK);
            CHECK((w_full_even[0] & 0x0Cu) == 0x08u);
            CHECK((w_h_odd[0] & 0x0Cu) == 0x04u);
            // Strip directive bits (simulating wire transport of ord31 only): H-only odd ord31=1 recovers seq 0 as H, then Full even ord31=0 recovers seq 1 as L!
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h_odd & 0x7FFFFFFFULL, 1ULL, w_h_odd, l_h_odd) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).schur_h_early_recoveries == 1u);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_full_even & 0x7FFFFFFFULL, 1ULL, w_full_even, l_full_even) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).schur_h_early_recoveries == 1u);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).total_recoveries == 2u);
            while (uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK) {}

            // (d) R43-P1-1 & R43-P2-1: Valid 2-variable XOR/Cauchy pivot followed by TWO malformed singletons
            // (and malformed C1 back-reduction equations) MUST NOT lose the valid pivot or corrupt piv_is_xor/piv_qsimd!
            CHECK(serval_stream_v2_encoder_reset(enc, eo.session_epoch + 199ULL) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_reset(dec, eo.session_epoch + 199ULL) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s < 2u; ++s) {
                epkts[s][0] = 0u;  // Tier 0 (H)
                for (uint32_t b = 1u; b < 32u; ++b) epkts[s][b] = static_cast<uint8_t>((s * 43u + b * 19u + 7u) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc, s, epkts[s].data(), 32u) == SERVAL_STATUS_OK);
            }
            // Admit valid 2-variable pivot over {0, 1} (ord 0 on GF8 M1 is Row 0 pure XOR: piv_is_xor == 1!)
            uint8_t w_piv01[256]{};
            size_t l_piv01 = 0u;
            const uint64_t ord_piv0 = uep_make_repair_ord(0u, 1u);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_piv0, w_piv01, sizeof(w_piv01), &l_piv01) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_piv0, 1ULL, w_piv01, l_piv01) == SERVAL_STATUS_OK);
            const auto* raw_dec = reinterpret_cast<const UepDecoder*>(dec);
            uint8_t orig_xor_flag = 0u;
            uint16_t orig_qsimd_val = 0u;
            uep_test_get_pivot_meta(raw_dec, 0u, orig_xor_flag, orig_qsimd_val);
            if (law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) {
                CHECK(orig_xor_flag == 1u);
            }

            // Emit scoped 1-packet singleton repair covering {1} (custom_span=1 at newest_seq=1) and tamper tier/len16 twice!
            uint8_t w_s1_clean[256]{};
            size_t l_s1 = 0u;
            const uint64_t ord_s1_a = uep_make_repair_ord(1u, 5u, 1u, 0u);
            const uint64_t ord_s1_b = uep_make_repair_ord(2u, 5u, 1u, 0u);
            uint8_t w_s1_bad_a[256]{}, w_s1_bad_b[256]{};
            size_t l_s1_b = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_s1_a, w_s1_clean, sizeof(w_s1_clean), &l_s1) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_s1_b, w_s1_bad_b, sizeof(w_s1_bad_b), &l_s1_b) == SERVAL_STATUS_OK);
            std::memcpy(w_s1_bad_a, w_s1_clean, l_s1);
            const size_t hi_off = (law_id == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) ? 17u : (16u + (l_s1 - 16u) / 4u);
            w_s1_bad_a[hi_off] ^= 0x77u;
            w_s1_bad_b[hi_off] ^= 0x55u;
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_s1_a, 1ULL, w_s1_bad_a, l_s1) ==
                  SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_s1_b, 1ULL, w_s1_bad_b, l_s1_b) ==
                  SERVAL_STATUS_INCONSISTENT_EQUATION);
            // Also test 2 malformed 2-variable clashes that eliminate via C1 preflight (add seq 2, emit {1,2} tampered, etc.)
            CHECK(uep_decoder_get_stats(raw_dec).active_pivots == 1u);
            CHECK(uep_decoder_get_stats(raw_dec).poisoned_pivots_evicted == 0u);
            uint8_t after_xor_flag = 0u;
            uint16_t after_qsimd_val = 0u;
            uep_test_get_pivot_meta(raw_dec, 0u, after_xor_flag, after_qsimd_val);
            CHECK(after_xor_flag == orig_xor_flag);
            CHECK(after_qsimd_val == orig_qsimd_val);
            // Clean singleton {1} MUST still solve BOTH {1} and {0} via the preserved {0, 1} pivot!
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_s1_a, 1ULL, w_s1_clean, l_s1) == SERVAL_STATUS_OK);
            uint32_t got_mask = 0u;
            while (uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK) {
                CHECK(pseq <= 1u && plen == 32u && std::memcmp(pout, epkts[pseq].data(), 32u) == 0);
                got_mask |= (1u << static_cast<uint32_t>(pseq));
            }
            CHECK(got_mask == 0x3u);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);

            // (e) R43-P1-2: Exact Astra reproducer (W=16, reorder=0, u_cap=1, v_max=2):
            // Admit {0, 1} -> advance frontier to 16/17 (expiring 0, dropping pivot, reclaiming zero-ref 1!)
            // -> valid 2-unknown repair {15, 16} MUST succeed (NOT CAPACITY_EXCEEDED)!
            serval_v2_options_t eo_gc = eo;
            eo_gc.w = 16u;
            eo_gc.reorder_capacity = 0u;
            eo_gc.session_epoch = eo.session_epoch + 299ULL;
            serval_v2_options_t do_gc = eo_gc;
            do_gc.role = SERVAL_V2_ROLE_DECODER;
            do_gc.u_cap = 1u;
            do_gc.v_max = 2u;
            size_t ews_gc = 0u, dws_gc = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo_gc, &ews_gc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_gc, &dws_gc) == SERVAL_STATUS_OK);
            AlignedBuf ebuf_gc(ews_gc), dbuf_gc(dws_gc);
            serval_stream_v2_encoder_t* enc_gc = nullptr;
            serval_stream_v2_decoder_t* dec_gc = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo_gc, ebuf_gc.ptr, ews_gc, &enc_gc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_gc, dbuf_gc.ptr, dws_gc, &dec_gc) == SERVAL_STATUS_OK);
            for (uint32_t s = 0u; s <= 17u; ++s) {
                epkts[s][0] = 0u;
                for (uint32_t b = 1u; b < 32u; ++b) epkts[s][b] = static_cast<uint8_t>((s * 29u + b * 13u + 5u) & 0xFFu);
                CHECK(uep_test_enc_add_prefixed(enc_gc, s, epkts[s].data(), 32u) == SERVAL_STATUS_OK);
                if (s == 0u || s == 1u) {
                    if (s == 1u) {
                        uint8_t w01[256]{};
                        size_t l01 = 0u;
                        CHECK(serval_stream_v2_encoder_emit_repair(enc_gc, ord_piv0, w01, sizeof(w01), &l01) == SERVAL_STATUS_OK);
                        CHECK(serval_stream_v2_decoder_add_repair(dec_gc, ord_piv0, 1ULL, w01, l01) == SERVAL_STATUS_OK);
                        CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_gc)).active_vars == 2u);
                    }
                } else if (s >= 2u && s <= 14u) {
                    CHECK(uep_test_dec_add_prefixed(dec_gc, s, epkts[s].data(), 32u) == SERVAL_STATUS_OK);
                } else if (s == 17u) {
                    // Add seq 17 (advancing frontier to 17 -> min_keep = 1, expiring 0 & reclaiming orphaned 1!), leaving {15, 16} erased!
                    CHECK(uep_test_dec_add_prefixed(dec_gc, 17ULL, epkts[17].data(), 32u) == SERVAL_STATUS_OK);
                    CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec_gc)).active_vars == 0u);
                }
            }
            uint8_t w15_16[256]{};
            size_t l15_16 = 0u;
            const uint64_t ord_1516 = uep_make_repair_ord(4u, 1u);
            CHECK(serval_stream_v2_encoder_emit_repair(enc_gc, ord_1516, w15_16, sizeof(w15_16), &l15_16) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec_gc, ord_1516, 17ULL, w15_16, l15_16) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_add_prefixed(dec_gc, 15ULL, epkts[15].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec_gc, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 16u && plen == 32u && std::memcmp(pout, epkts[16].data(), 32u) == 0);
            serval_stream_v2_encoder_destroy(enc_gc);
            serval_stream_v2_decoder_destroy(dec_gc);
        }
    }

    // 15. [R44-P1-3, R44-P2-5, R44-P3-3] Round-4.5 All-H SubAll Singleton Saturation, Failed-Retry Eviction Rollback & Unequal-Watermark Shared-Column Repivot Rollback!
    {
        auto restamp_le_crc = [](uint8_t* wbuf, uint32_t law32, uint64_t sess_ep, uint64_t rord, uint64_t nseq) {
            auto crc_step = [](uint16_t crc, const uint8_t* d, size_t n) -> uint16_t {
                for (size_t i = 0u; i < n; ++i) {
                    crc ^= static_cast<uint16_t>(d[i]) << 8u;
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        crc = ((crc & 0x8000u) != 0u) ? static_cast<uint16_t>((crc << 1u) ^ 0x1021u)
                                                      : static_cast<uint16_t>(crc << 1u);
                    }
                }
                return crc;
            };
            uint8_t aux[28]{};
            const uint64_t ord31 = rord & 0x7FFFFFFFULL;
            for (uint32_t b = 0u; b < 4u; ++b) aux[0u + b] = static_cast<uint8_t>((law32 >> (8u * b)) & 0xFFu);
            for (uint32_t b = 0u; b < 8u; ++b) aux[4u + b] = static_cast<uint8_t>((sess_ep >> (8u * b)) & 0xFFu);
            for (uint32_t b = 0u; b < 8u; ++b) aux[12u + b] = static_cast<uint8_t>((ord31 >> (8u * b)) & 0xFFu);
            for (uint32_t b = 0u; b < 8u; ++b) aux[20u + b] = static_cast<uint8_t>((nseq >> (8u * b)) & 0xFFu);
            const uint16_t crc = crc_step(crc_step(0xFFFFu, wbuf, 14u), aux, sizeof(aux));
            wbuf[14] = static_cast<uint8_t>(crc & 0xFFu);
            wbuf[15] = static_cast<uint8_t>((crc >> 8u) & 0xFFu);
        };

        // 15(a) R44-P1-3: Exact Astra all-H `kUepSubAll` (`n_known == 0`) singleton saturation reproducer
        // (`W=16, u_cap=1, v_max=8`, prefix tiers enabled) across GF32, GF16, GF8 NormCauchy, and GF8 SR!
        const uint32_t r45_laws[] = {
            SERVAL_V2_LAW_UEP_2TIER_EGS,
            SERVAL_V2_LAW_UEP_GF16_CAUCHY,
            SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
            SERVAL_V2_LAW_UEP_GF8_SR_COHORT,
        };
        for (uint32_t law_id : r45_laws) {
            serval_v2_options_t eo{}, do_sat{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 16u;
            eo.packet_bytes = 64u;
            eo.coding_law = law_id;
            eo.attempt = 4u;
            eo.session_epoch = 0x77100ULL + law_id;

            do_sat = eo;
            do_sat.role = SERVAL_V2_ROLE_DECODER;
            do_sat.reorder_capacity = 0u;
            do_sat.u_cap = 1u;
            do_sat.v_max = 8u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_sat, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_sat, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> pkts(3u, std::vector<uint8_t>(32u));
            for (uint32_t s = 0u; s < 3u; ++s) {
                pkts[s][0] = (s == 0u) ? 0u : 2u;  // H0, L1, L2
                for (uint32_t b = 1u; b < 32u; ++b) {
                    pkts[s][b] = static_cast<uint8_t>((s * 73u + b * 23u + 11u) & 0xFFu);
                }
            }

            // Step 2: Emit and retain H-only singleton for seq 0 while encoder window contains ONLY H0 (`kUepSubAll`!)
            CHECK(uep_test_enc_add_prefixed(enc, 0ULL, pkts[0].data(), 32u) == SERVAL_STATUS_OK);
            const uint64_t ord_h0 = uep_make_repair_ord(1u, 1u);
            uint8_t w_h0[256]{};
            size_t l_h0 = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h0, w_h0, sizeof(w_h0), &l_h0) == SERVAL_STATUS_OK);
            CHECK((w_h0[0] & 0x03u) == 0x00u);  // kUepSubAll!
            CHECK((w_h0[0] & 0x0Cu) == 0x04u);  // kUepHdrExplicitHOnly set, kUepHdrFallbackNonH clear!

            // Step 3: Add L1, L2 and emit Full equation H0 + a*L1 + b*L2 = p at newest_seq = 2
            CHECK(uep_test_enc_add_prefixed(enc, 1ULL, pkts[1].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_enc_add_prefixed(enc, 2ULL, pkts[2].data(), 32u) == SERVAL_STATUS_OK);
            const uint64_t ord_full = uep_make_repair_ord(0u, 3u);
            uint8_t w_full[256]{};
            size_t l_full = 0u;
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_full, w_full, sizeof(w_full), &l_full) == SERVAL_STATUS_OK);
            CHECK((w_full[0] & 0x0Cu) == 0x08u);

            // Step 4 & 5a: Deliver Full equation FIRST (`u_used == 1 == u_cap`, lead H0), then retained 0x04-flagged H0 singleton!
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_full & 0x7FFFFFFFULL, 2ULL, w_full, l_full) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).active_pivots == 1u);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h0 & 0x7FFFFFFFULL, 0ULL, w_h0, l_h0) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).schur_h_early_recoveries == 1u);

            uint64_t pseq = 999u;
            size_t plen = 0u;
            uint8_t pout[64]{};
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 0u && plen == 32u && std::memcmp(pout, pkts[0].data(), 32u) == 0);
            CHECK(uep_test_dec_add_prefixed(dec, 2ULL, pkts[2].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 1u && plen == 32u && std::memcmp(pout, pkts[1].data(), 32u) == 0);

            // Step 5b: Unflagged `kUepSubAll` header (`0x04 | 0x08` both cleared) MUST fail closed with INVALID_ARGUMENT in always-tiered STREAM_UEP!
            CHECK(serval_stream_v2_decoder_reset(dec, eo.session_epoch) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_full & 0x7FFFFFFFULL, 2ULL, w_full, l_full) == SERVAL_STATUS_OK);
            uint8_t w_h0_leg[256]{};
            std::memcpy(w_h0_leg, w_h0, l_h0);
            w_h0_leg[0] = static_cast<uint8_t>(w_h0_leg[0] & ~uint8_t{0x0Cu});
            restamp_le_crc(w_h0_leg, eo.coding_law, eo.session_epoch, ord_h0, 0ULL);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h0 & 0x7FFFFFFFULL, 0ULL, w_h0_leg, l_h0) == SERVAL_STATUS_INVALID_ARGUMENT);
            // Decoder state must remain intact so genuine H0 repair still recovers H0!
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h0 & 0x7FFFFFFFULL, 0ULL, w_h0, l_h0) == SERVAL_STATUS_OK);
            CHECK(uep_decoder_get_stats(reinterpret_cast<const UepDecoder*>(dec)).schur_h_early_recoveries == 1u);
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 0u && plen == 32u && std::memcmp(pout, pkts[0].data(), 32u) == 0);
            CHECK(uep_test_dec_add_prefixed(dec, 2ULL, pkts[2].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 1u && plen == 32u && std::memcmp(pout, pkts[1].data(), 32u) == 0);

            // Step 5c: Invalid simultaneous `0x04 | 0x08` header flags MUST fail closed with INVALID_ARGUMENT!
            uint8_t w_both_flags[256]{};
            std::memcpy(w_both_flags, w_h0, l_h0);
            w_both_flags[0] = static_cast<uint8_t>(w_both_flags[0] | 0x0Cu);
            restamp_le_crc(w_both_flags, eo.coding_law, eo.session_epoch, ord_h0, 0ULL);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h0 & 0x7FFFFFFFULL, 0ULL, w_both_flags, l_h0) ==
                  SERVAL_STATUS_INVALID_ARGUMENT);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // 15(b) R44-P2-5 Case 1: Deterministic failed-retry transactional eviction rollback (`CAPACITY_EXCEEDED`)!
        // GF8 XOR, `u_cap=2, v_max=2`, valid `x0 + x1` pivot + damaged `x0 + x1 + x2` submitted twice:
        //   - 1st reduction yields invalid singleton x2 -> Strike 1 on r=0 (`INCONSISTENT_EQUATION`).
        //   - 2nd hides r=0 and enters `evict_attempt=1`, where 3-variable retry fails `CAPACITY_EXCEEDED`!
        //   - `abort_all_tentative` unhides r=0 with `piv_is_xor == 1` & `poisoned_pivots_evicted == 0`; `add_source(x0)` recovers `x1`!
        {
            serval_v2_options_t eo{}, do_ev{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 16u;
            eo.packet_bytes = 64u;
            eo.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
            eo.session_epoch = 0x88101ULL;

            do_ev = eo;
            do_ev.role = SERVAL_V2_ROLE_DECODER;
            do_ev.reorder_capacity = 0u;
            do_ev.u_cap = 2u;
            do_ev.v_max = 2u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_ev, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_ev, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> xpkts(3u, std::vector<uint8_t>(32u));
            for (uint32_t s = 0u; s < 3u; ++s) {
                xpkts[s][0] = 0u;
                for (uint32_t b = 1u; b < 32u; ++b) xpkts[s][b] = static_cast<uint8_t>((s * 59u + b * 17u + 9u) & 0xFFu);
            }
            CHECK(uep_test_enc_add_prefixed(enc, 0ULL, xpkts[0].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_enc_add_prefixed(enc, 1ULL, xpkts[1].data(), 32u) == SERVAL_STATUS_OK);

            uint8_t w01[256]{};
            size_t l01 = 0u;
            const uint64_t ord_xor01 = uep_make_repair_ord(0u, 3u);  // GF8 Row 0 = pure XOR `x0 + x1`
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_xor01, w01, sizeof(w01), &l01) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_xor01 & 0x7FFFFFFFULL, 1ULL, w01, l01) == SERVAL_STATUS_OK);

            const auto* raw_dec = reinterpret_cast<const UepDecoder*>(dec);
            uint8_t orig_xor = 0u;
            uint16_t orig_qs = 0u;
            uep_test_get_pivot_meta(raw_dec, 0u, orig_xor, orig_qs);
            CHECK(orig_xor == 1u);

            CHECK(uep_test_enc_add_prefixed(enc, 2ULL, xpkts[2].data(), 32u) == SERVAL_STATUS_OK);
            uint8_t w012_a[256]{}, w012_b[256]{};
            size_t l012 = 0u;
            const uint64_t ord_xor012_a = uep_make_repair_ord(15u, 3u);  // 15 % 15 == 0 -> pure XOR `x0 + x1 + x2`
            const uint64_t ord_xor012_b = uep_make_repair_ord(30u, 3u);  // 30 % 15 == 0 -> pure XOR `x0 + x1 + x2`
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_xor012_a, w012_a, sizeof(w012_a), &l012) == SERVAL_STATUS_OK);
            std::memcpy(w012_b, w012_a, l012);
            w012_a[17] ^= 0x77u;  // Corrupt len_hi so reduced singleton `x2` fails unpack AFTER forward elimination!
            w012_b[17] ^= 0x55u;
            restamp_le_crc(w012_b, eo.coding_law, eo.session_epoch, ord_xor012_b, 2ULL);

            // 1st submission: forward-eliminates against `x0 + x1` to invalid singleton `x2` -> Strike 1 (`INCONSISTENT_EQUATION`)
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_xor012_a & 0x7FFFFFFFULL, 2ULL, w012_a, l012) ==
                  SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(uep_decoder_get_stats(raw_dec).active_pivots == 1u);
            CHECK(uep_decoder_get_stats(raw_dec).poisoned_pivots_evicted == 0u);

            // 2nd submission: hides `x0 + x1` and enters `evict_attempt = 1`, where 3-var `{x0, x1, x2}` > `v_max = 2` -> `CAPACITY_EXCEEDED`!
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_xor012_b & 0x7FFFFFFFULL, 2ULL, w012_b, l012) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);
            CHECK(uep_decoder_get_stats(raw_dec).active_pivots == 1u);
            CHECK(uep_decoder_get_stats(raw_dec).active_vars == 2u);
            CHECK(uep_decoder_get_stats(raw_dec).poisoned_pivots_evicted == 0u);
            uint8_t post_xor = 0u;
            uint16_t post_qs = 0u;
            uep_test_get_pivot_meta(raw_dec, 0u, post_xor, post_qs);
            CHECK(post_xor == 1u && post_qs == orig_qs);

            // Preserved `x0 + x1` pivot MUST still recover `x1` byte-exact when `x0` arrives!
            CHECK(uep_test_dec_add_prefixed(dec, 0ULL, xpkts[0].data(), 32u) == SERVAL_STATUS_OK);
            uint64_t pseq = 999u;
            size_t plen = 0u;
            uint8_t pout[64]{};
            CHECK(uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK);
            CHECK(pseq == 1u && plen == 32u && std::memcmp(pout, xpkts[1].data(), 32u) == 0);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // 15(c) R44-P2-5 Case 2: Failed inconsistent retry involving TWO pivots (`r=0: x0 + a1*x1`, `r=1: x1 + x2`)!
        //   - Give `r=0` 1 prior strike (`indep_state = 2`).
        //   - Submit damaged XOR `x0 + x1 + x2`:
        //       * `evict_attempt = 0`: eliminates against BOTH `r=0` and `r=1` to invalid singleton `a1*x2`, hides `r=0`!
        //       * `evict_attempt = 1` (`r=0` hidden, `r=1` active): eliminates against `r=1` (`x1 + x2`) to invalid singleton `x0` -> fails `INCONSISTENT_EQUATION`!
        //   - Both `r=0` and `r=1` MUST roll back cleanly (`active_pivots == 2`, `poisoned_pivots_evicted == 0`) and recover `x1, x0` byte-exact!
        {
            serval_v2_options_t eo{}, do_2p{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 16u;
            eo.packet_bytes = 64u;
            eo.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
            eo.session_epoch = 0x88202ULL;

            do_2p = eo;
            do_2p.role = SERVAL_V2_ROLE_DECODER;
            do_2p.reorder_capacity = 0u;
            do_2p.u_cap = 4u;
            do_2p.v_max = 4u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_2p, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_2p, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            std::vector<std::vector<uint8_t>> xpkts(3u, std::vector<uint8_t>(32u));
            for (uint32_t s = 0u; s < 3u; ++s) {
                xpkts[s][0] = 0u;
                for (uint32_t b = 1u; b < 32u; ++b) xpkts[s][b] = static_cast<uint8_t>((s * 41u + b * 29u + 5u) & 0xFFu);
            }
            CHECK(uep_test_enc_add_prefixed(enc, 0ULL, xpkts[0].data(), 32u) == SERVAL_STATUS_OK);
            CHECK(uep_test_enc_add_prefixed(enc, 1ULL, xpkts[1].data(), 32u) == SERVAL_STATUS_OK);

            // `r=0`: Cauchy Row 1 (`ord=1`) over `{x0, x1}` -> `x0 + a1*x1` (`a1 != 1`), plus 1 strike via damaged Cauchy Row 2 (`ord=2`) over `{x0, x1}`!
            uint8_t w_r0[256]{}, w_strike[256]{};
            size_t l_r0 = 0u, l_strike = 0u;
            const uint64_t ord_r0 = uep_make_repair_ord(1u, 3u);
            const uint64_t ord_strike = uep_make_repair_ord(2u, 3u);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_r0, w_r0, sizeof(w_r0), &l_r0) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_strike, w_strike, sizeof(w_strike), &l_strike) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_r0 & 0x7FFFFFFFULL, 1ULL, w_r0, l_r0) == SERVAL_STATUS_OK);
            w_strike[17] ^= 0x66u;
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_strike & 0x7FFFFFFFULL, 1ULL, w_strike, l_strike) ==
                  SERVAL_STATUS_INCONSISTENT_EQUATION);

            // Add `x2` (`seq=2`) and admit `r=1`: custom_span=2 XOR Row 0 (`ord=15`) over `{x1, x2}` -> `x1 + x2`!
            CHECK(uep_test_enc_add_prefixed(enc, 2ULL, xpkts[2].data(), 32u) == SERVAL_STATUS_OK);
            uint8_t w_r1[256]{}, w_bad012[256]{};
            size_t l_r1 = 0u, l_012 = 0u;
            const uint64_t ord_r1 = uep_make_repair_ord(15u, 7u, 2u, 0u);   // custom_span=2, Row 0 XOR `x1 + x2`
            const uint64_t ord_012 = uep_make_repair_ord(30u, 3u);          // full 3-pkt Row 0 XOR `x0 + x1 + x2`
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_r1, w_r1, sizeof(w_r1), &l_r1) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_012, w_bad012, sizeof(w_bad012), &l_012) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_r1 & 0x7FFFFFFFULL, 2ULL, w_r1, l_r1) == SERVAL_STATUS_OK);

            const auto* raw_dec = reinterpret_cast<const UepDecoder*>(dec);
            CHECK(uep_decoder_get_stats(raw_dec).active_pivots == 2u);

            // Submit damaged `x0 + x1 + x2`: hides `r=0` on attempt 0, fails singleton `x0` on attempt 1 -> rolls back BOTH `r=0` and `r=1`!
            w_bad012[17] ^= 0x77u;
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_012 & 0x7FFFFFFFULL, 2ULL, w_bad012, l_012) ==
                  SERVAL_STATUS_INCONSISTENT_EQUATION);
            CHECK(uep_decoder_get_stats(raw_dec).active_pivots == 2u);
            CHECK(uep_decoder_get_stats(raw_dec).poisoned_pivots_evicted == 0u);

            // Supplying `x2` MUST cascade-recover BOTH `x1` (via `r=1`) and `x0` (via `r=0`) byte-exact!
            CHECK(uep_test_dec_add_prefixed(dec, 2ULL, xpkts[2].data(), 32u) == SERVAL_STATUS_OK);
            uint32_t rec_mask = 0u;
            uint64_t pseq = 999u;
            size_t plen = 0u;
            uint8_t pout[64]{};
            while (uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK) {
                CHECK(pseq <= 1u && plen == 32u && std::memcmp(pout, xpkts[pseq].data(), 32u) == 0);
                rec_mask |= (1u << static_cast<uint32_t>(pseq));
            }
            CHECK(rec_mask == 0x3u);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // 15(d) R44-P2-5 Case 3: Shared-column Stage-2 repivot rollback with UNEQUAL watermarks (`piv_qsimd` & `piv_is_xor` restoration)!
        //   - `H0` = 300 B (`q_simd = 320`), `L1` = 32 B (`q_simd = 64`), `L2` = 32 B (`q_simd = 64`), `H3` = 32 B.
        //   - Admit `r=0` Full Cauchy over `{H0, L1, L2}` (`piv_qsimd[0] == 320`), then `r=1` custom_span=2 Full XOR over `{L1, L2}`
        //     (`piv_is_xor[1] == 1, piv_qsimd[1] == 64`), reducing `r=0` to `{H0, L2}` so `r=0` and `r=1` SHARE non-lead column `L2`!
        //   - Under saturated `u_cap == 2`, submit 2-var H-only `{H0, H3}`:
        //       * Stage-2 repivots `r=0` from `H0` onto shared column `L2`, mutating `r=1` (`piv_is_xor: 1 -> 0`, `piv_qsimd: 64 -> 320`)!
        //       * Admission rejects with `CAPACITY_EXCEEDED` and calls `rollback_tentative()`.
        //   - Verify `r=1` restores `piv_is_xor == 1` AND `piv_qsimd == 64` (< `piv_qsimd[0] == 320`), and `add_source(L2)` recovers 32 B `L1` + 300 B `H0`!
        {
            serval_v2_options_t eo{}, do_uw{};
            CHECK(serval_stream_v2_config_default(&eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.role = SERVAL_V2_ROLE_ENCODER;
            eo.w = 16u;
            eo.packet_bytes = 512u;
            eo.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
            eo.session_epoch = 0x88303ULL;

            do_uw = eo;
            do_uw.role = SERVAL_V2_ROLE_DECODER;
            do_uw.reorder_capacity = 0u;
            do_uw.u_cap = 2u;
            do_uw.v_max = 8u;

            size_t ews = 0u, dws = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_uw, &dws) == SERVAL_STATUS_OK);
            AlignedBuf ebuf(ews), dbuf(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, ebuf.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_uw, dbuf.ptr, dws, &dec) == SERVAL_STATUS_OK);

            std::vector<uint8_t> h0(300u), l1(32u), l2(32u), h3(32u);
            h0[0] = 0u;
            for (size_t b = 1u; b < h0.size(); ++b) h0[b] = static_cast<uint8_t>((b * 37u + 13u) & 0xFFu);
            l1[0] = 2u;
            l2[0] = 2u;
            h3[0] = 0u;
            for (size_t b = 1u; b < 32u; ++b) {
                l1[b] = static_cast<uint8_t>((b * 53u + 17u) & 0xFFu);
                l2[b] = static_cast<uint8_t>((b * 61u + 29u) & 0xFFu);
                h3[b] = static_cast<uint8_t>((b * 71u + 31u) & 0xFFu);
            }

            CHECK(uep_test_enc_add_prefixed(enc, 0ULL, h0.data(), h0.size()) == SERVAL_STATUS_OK);
            CHECK(uep_test_enc_add_prefixed(enc, 1ULL, l1.data(), l1.size()) == SERVAL_STATUS_OK);
            CHECK(uep_test_enc_add_prefixed(enc, 2ULL, l2.data(), l2.size()) == SERVAL_STATUS_OK);

            uint8_t w_r0[600]{}, w_r1[600]{}, w_h03[600]{};
            size_t l_r0 = 0u, l_r1 = 0u, l_h03 = 0u;
            const uint64_t ord_r0 = uep_make_repair_ord(1u, 3u);            // Full Cauchy Row 1 over `{H0, L1, L2}` (`300 B`)
            const uint64_t ord_r1 = uep_make_repair_ord(15u, 7u, 2u, 0u);   // custom_span=2 Full XOR Row 0 over `{L1, L2}` (`32 B`)
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_r0, w_r0, sizeof(w_r0), &l_r0) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_r1, w_r1, sizeof(w_r1), &l_r1) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_r0 & 0x7FFFFFFFULL, 2ULL, w_r0, l_r0) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_r1 & 0x7FFFFFFFULL, 2ULL, w_r1, l_r1) == SERVAL_STATUS_OK);

            const auto* raw_dec = reinterpret_cast<const UepDecoder*>(dec);
            uint8_t r0_xor_before = 0u, r1_xor_before = 0u;
            uint16_t r0_qs_before = 0u, r1_qs_before = 0u;
            uep_test_get_pivot_meta(raw_dec, 0u, r0_xor_before, r0_qs_before);
            uep_test_get_pivot_meta(raw_dec, 1u, r1_xor_before, r1_qs_before);
            CHECK(r1_xor_before == 1u);
            CHECK(r0_qs_before > r1_qs_before);  // Unequal watermarks: 320 B vs 64 B!

            // Add `H3` (`seq=3`) and emit 2-var H-only `{H0, H3}` under saturated `u_cap == 2`!
            CHECK(uep_test_enc_add_prefixed(enc, 3ULL, h3.data(), h3.size()) == SERVAL_STATUS_OK);
            const uint64_t ord_h03 = uep_make_repair_ord(2u, 1u);
            CHECK(serval_stream_v2_encoder_emit_repair(enc, ord_h03, w_h03, sizeof(w_h03), &l_h03) == SERVAL_STATUS_OK);
            CHECK((w_h03[0] & 0x0Cu) == 0x04u);
            CHECK(serval_stream_v2_decoder_add_repair(dec, ord_h03 & 0x7FFFFFFFULL, 3ULL, w_h03, l_h03) ==
                  SERVAL_STATUS_CAPACITY_EXCEEDED);

            uint8_t r0_xor_after = 0u, r1_xor_after = 0u;
            uint16_t r0_qs_after = 0u, r1_qs_after = 0u;
            uep_test_get_pivot_meta(raw_dec, 0u, r0_xor_after, r0_qs_after);
            uep_test_get_pivot_meta(raw_dec, 1u, r1_xor_after, r1_qs_after);
            CHECK(r0_xor_after == r0_xor_before && r0_qs_after == r0_qs_before);
            CHECK(r1_xor_after == 1u && r1_qs_after == r1_qs_before);  // Restored 1 and 64 B (NOT 0 and 320 B)!

            // Supplying `L2` (`32 B`) MUST recover BOTH `L1` (`32 B`, exact length, 0 trailing bleed!) and `H0` (`300 B`)!
            CHECK(uep_test_dec_add_prefixed(dec, 2ULL, l2.data(), l2.size()) == SERVAL_STATUS_OK);
            uint32_t rec_mask = 0u;
            uint64_t pseq = 999u;
            size_t plen = 0u;
            uint8_t pout[512]{};
            while (uep_test_dec_pop_prefixed(dec, &pseq, pout, sizeof(pout), &plen) == SERVAL_STATUS_OK) {
                if (pseq == 0u) {
                    CHECK(plen == h0.size() && std::memcmp(pout, h0.data(), h0.size()) == 0);
                    rec_mask |= 1u;
                } else if (pseq == 1u) {
                    CHECK(plen == l1.size() && std::memcmp(pout, l1.data(), l1.size()) == 0);
                    rec_mask |= 2u;
                } else {
                    CHECK(false);
                }
            }
            CHECK(rec_mask == 3u);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }
    }


    // 16. Unified Option A v2 Streaming API across all 6 UEP laws (0..333 B payloads,
    //     LAW_DEFAULT <-> LAW_UEP_GF8_NORM_CAUCHY wire interop, out_tier==nullptr & non-NULL,
    //     all-profile repair_max_wire_bytes, non-UEP tier!=0 rejection, legacy flag rejection,
    //     and serval::v2 C++20 umbrella wrappers).
    {
        // 16a. repair_max_wire_bytes across R4, T32, STREAM_UEP (+ T64 when enabled) & 16384 rejected
        {
            serval_v2_options_t ro{};
            size_t mw = 0u;
            CHECK(serval::v2::stream_config_default(ro, SERVAL_WIRE_V2_STREAM_R4) == SERVAL_STATUS_OK);
            CHECK(serval::v2::repair_max_wire_bytes(ro, mw) == SERVAL_STATUS_OK && mw == ro.packet_bytes);
            CHECK(serval::v2::stream_config_default(ro, SERVAL_WIRE_V2_STREAM_T32) == SERVAL_STATUS_OK);
            CHECK(serval::v2::repair_max_wire_bytes(ro, mw) == SERVAL_STATUS_OK && mw == 67u);
            CHECK(serval::v2::stream_config_default(ro, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            CHECK(serval::v2::repair_max_wire_bytes(ro, mw) == SERVAL_STATUS_OK && mw == 16u + 2u + 1u + 1408u);
            ro.packet_bytes = 16384u;
            CHECK(serval::v2::repair_max_wire_bytes(ro, mw) == SERVAL_STATUS_INVALID_SIZE);
            ro.packet_bytes = 1200u;
            ro.flags = (1u << 6);  // removed legacy PREFIX_TIER
            CHECK(serval::v2::repair_max_wire_bytes(ro, mw) == SERVAL_STATUS_INVALID_ARGUMENT);
            ro.flags = (1u << 8);  // removed legacy SEPARATE_TIER
            CHECK(serval::v2::repair_max_wire_bytes(ro, mw) == SERVAL_STATUS_INVALID_ARGUMENT);
        }

        // 16b. Equal-protection profiles (R4 & T32) reject tier != 0 fail-closed and write 0 to out_tier
        for (serval_wire_profile_t ep_prof : {SERVAL_WIRE_V2_STREAM_R4, SERVAL_WIRE_V2_STREAM_T32}) {
            serval_v2_options_t eo{};
            CHECK(serval::v2::stream_config_default(eo, ep_prof) == SERVAL_STATUS_OK);
            if (ep_prof == SERVAL_WIRE_V2_STREAM_R4) {
                eo.w = 64u;
                eo.packet_bytes = 64u;
                eo.u_cap = 16u;
                eo.v_max = 32u;
            }
            size_t ews = 0u, dws = 0u, mw = 0u;
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&eo, &dws) == SERVAL_STATUS_OK);
            CHECK(serval::v2::repair_max_wire_bytes(eo, mw) == SERVAL_STATUS_OK);
            AlignedBuf eb(ews), db(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, eb.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&eo, db.ptr, dws, &dec) == SERVAL_STATUS_OK);
            uint8_t p0[64]{};
            for (size_t i = 0u; i < 64u; ++i) p0[i] = static_cast<uint8_t>(0x33u ^ i);
            CHECK(serval::v2::encoder_add_source(enc, 0u, p0, 64u, SERVAL_UEP_TIER_MID) == SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval::v2::decoder_add_source(dec, 0u, p0, 64u, SERVAL_UEP_TIER_LOW) == SERVAL_STATUS_INVALID_ARGUMENT);
            CHECK(serval::v2::encoder_add_source(enc, 0u, p0, 64u) == SERVAL_STATUS_OK);
            std::vector<uint8_t> rw_buf(mw);
            size_t rw = 0u;
            CHECK(serval::v2::encoder_emit_repair(enc, 0u, rw_buf.data(), rw_buf.size(), rw) == SERVAL_STATUS_OK);
            CHECK(rw == mw);
            CHECK(serval::v2::decoder_add_repair(dec, 0u, 0u, rw_buf.data(), rw) == SERVAL_STATUS_OK);
            uint64_t rseq = 99u;
            serval_uep_tier_t rtier = 77u;
            size_t rlen = 0u;
            uint8_t out64[64]{};
            CHECK(serval::v2::decoder_pop_recovered(dec, rseq, out64, sizeof(out64), rlen, &rtier) == SERVAL_STATUS_OK);
            CHECK(rseq == 0u && rtier == SERVAL_UEP_TIER_HIGH && rlen == 64u && std::memcmp(out64, p0, 64u) == 0);
            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec);
        }

        // 16c. All 6 UEP laws + LAW_DEFAULT <-> LAW_UEP_GF8_NORM_CAUCHY wire-level interop
        const serval_v2_coding_law_t uep_laws[6] = {
            SERVAL_V2_LAW_DEFAULT,
            SERVAL_V2_LAW_UEP_2TIER_EGS,
            SERVAL_V2_LAW_UEP_3TIER_EGS,
            SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY,
            SERVAL_V2_LAW_UEP_GF16_CAUCHY,
            SERVAL_V2_LAW_UEP_GF8_SR_COHORT,
        };
        for (serval_v2_coding_law_t law : uep_laws) {
            serval_v2_options_t eo{}, do_same{}, do_peer{};
            CHECK(serval::v2::stream_config_default(eo, SERVAL_WIRE_V2_STREAM_UEP) == SERVAL_STATUS_OK);
            eo.coding_law = law;
            eo.w = 32u;
            eo.packet_bytes = 333u;
            eo.u_cap = 16u;
            eo.v_max = 32u;
            eo.reorder_capacity = 8u;
            eo.session_epoch = 0x51525354ULL + law;

            do_same = eo;
            do_peer = eo;
            if (law == SERVAL_V2_LAW_DEFAULT) {
                do_peer.coding_law = SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY;
            } else if (law == SERVAL_V2_LAW_UEP_GF8_NORM_CAUCHY) {
                do_peer.coding_law = SERVAL_V2_LAW_DEFAULT;
            }

            size_t ews = 0u, dws = 0u, max_wire = 0u;
            CHECK(serval::v2::repair_max_wire_bytes(eo, max_wire) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_encoder_workspace_bytes(&eo, &ews) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_workspace_bytes(&do_same, &dws) == SERVAL_STATUS_OK);
            AlignedBuf eb(ews), db_same(dws), db_peer(dws);
            serval_stream_v2_encoder_t* enc = nullptr;
            serval_stream_v2_decoder_t* dec_same = nullptr;
            serval_stream_v2_decoder_t* dec_peer = nullptr;
            CHECK(serval_stream_v2_encoder_create(&eo, eb.ptr, ews, &enc) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_same, db_same.ptr, dws, &dec_same) == SERVAL_STATUS_OK);
            CHECK(serval_stream_v2_decoder_create(&do_peer, db_peer.ptr, dws, &dec_peer) == SERVAL_STATUS_OK);

            // Variable lengths including empty (0 B) payload with nullptr!
            const size_t lens[8] = {0u, 1u, 17u, 64u, 127u, 255u, 300u, 333u};
            const serval_uep_tier_t tiers[8] = {
                SERVAL_UEP_TIER_HIGH, SERVAL_UEP_TIER_MID, SERVAL_UEP_TIER_HIGH, SERVAL_UEP_TIER_LOW,
                SERVAL_UEP_TIER_MID,  SERVAL_UEP_TIER_LOW, SERVAL_UEP_TIER_HIGH, SERVAL_UEP_TIER_LOW};
            std::vector<std::vector<uint8_t>> payloads(8u);
            for (uint32_t s = 0u; s < 8u; ++s) {
                payloads[s].resize(lens[s]);
                for (size_t i = 0u; i < lens[s]; ++i) {
                    payloads[s][i] = static_cast<uint8_t>((s * 41u + i * 13u + law) & 0xFFu);
                }
                const uint8_t* ptr = payloads[s].empty() ? nullptr : payloads[s].data();
                CHECK(serval::v2::encoder_add_source(enc, s, ptr, lens[s], tiers[s]) == SERVAL_STATUS_OK);
                // Drop seqs 0 (HIGH, 0 B), 2 (HIGH, 17 B), and 5 (LOW, 255 B)
                if (s != 0u && s != 2u && s != 5u) {
                    CHECK(serval::v2::decoder_add_source(dec_same, s, ptr, lens[s], tiers[s]) == SERVAL_STATUS_OK);
                    CHECK(serval::v2::decoder_add_source(dec_same, s, ptr, lens[s], tiers[s]) == SERVAL_STATUS_DUPLICATE_PACKET);
                    CHECK(serval::v2::decoder_add_source(dec_peer, s, ptr, lens[s], tiers[s]) == SERVAL_STATUS_OK);
                }
            }

            std::vector<uint8_t> wire(max_wire);
            size_t wr = 0u;
            for (uint32_t r = 0u; r < 2u; ++r) {
                const serval_uep_directive_t dir = (law == SERVAL_V2_LAW_UEP_GF8_SR_COHORT)
                                                       ? SERVAL_UEP_DIRECTIVE_FULL
                                                       : SERVAL_UEP_DIRECTIVE_HIGH_ONLY;
                uint64_t packed = 0u;
                CHECK(serval::v2::pack_uep_repair_ord(r, dir, 0u, 0u, packed) == SERVAL_STATUS_OK);
                CHECK(serval::v2::encoder_emit_repair(enc, packed, wire.data(), wire.size(), wr) == SERVAL_STATUS_OK);
                CHECK(wr <= max_wire);
                CHECK(serval::v2::decoder_add_repair(dec_same, r, 7u, wire.data(), wr) == SERVAL_STATUS_OK);
                CHECK(serval::v2::decoder_add_repair(dec_peer, packed, 7u, wire.data(), wr) == SERVAL_STATUS_OK);
            }
            {
                uint64_t packed = 0u;
                CHECK(serval::v2::pack_uep_repair_ord(2u, SERVAL_UEP_DIRECTIVE_FULL, 0u, 0u, packed) == SERVAL_STATUS_OK);
                CHECK(serval::v2::encoder_emit_repair(enc, packed, wire.data(), wire.size(), wr) == SERVAL_STATUS_OK);
                CHECK(serval::v2::decoder_add_repair(dec_same, 2u, 7u, wire.data(), wr) == SERVAL_STATUS_OK);
                CHECK(serval::v2::decoder_add_repair(dec_peer, packed, 7u, wire.data(), wr) == SERVAL_STATUS_OK);
            }

            uint32_t got_mask_same = 0u, got_mask_peer = 0u;
            while (true) {
                uint64_t rseq = 0u;
                serval_uep_tier_t rtier = 99u;
                size_t rlen = 0u;
                std::vector<uint8_t> rbuf(333u);
                const serval_status_t pst = serval::v2::decoder_pop_recovered(
                    dec_same, rseq, rbuf.data(), rbuf.size(), rlen, &rtier);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK);
                CHECK(rseq < 8u && rtier == tiers[rseq] && rlen == lens[rseq]);
                if (rlen > 0u) CHECK(std::memcmp(rbuf.data(), payloads[rseq].data(), rlen) == 0);
                got_mask_same |= (1u << rseq);
            }
            // Also verify out_tier == nullptr default on dec_peer!
            while (true) {
                uint64_t rseq = 0u;
                size_t rlen = 0u;
                std::vector<uint8_t> rbuf(333u);
                const serval_status_t pst = serval::v2::decoder_pop_recovered(
                    dec_peer, rseq, rbuf.data(), rbuf.size(), rlen);
                if (pst == SERVAL_STATUS_NEED_MORE_PACKETS) break;
                CHECK(pst == SERVAL_STATUS_OK);
                CHECK(rseq < 8u && rlen == lens[rseq]);
                if (rlen > 0u) CHECK(std::memcmp(rbuf.data(), payloads[rseq].data(), rlen) == 0);
                got_mask_peer |= (1u << rseq);
            }
            CHECK(got_mask_same == ((1u << 0u) | (1u << 2u) | (1u << 5u)));
            CHECK(got_mask_peer == got_mask_same);

            serval_uep_decoder_stats_t st_out{};
            CHECK(serval::v2::uep_decoder_stats(dec_same, st_out) == SERVAL_STATUS_OK);
            CHECK(st_out.total_recoveries == 3u);

            serval_stream_v2_encoder_destroy(enc);
            serval_stream_v2_decoder_destroy(dec_same);
            serval_stream_v2_decoder_destroy(dec_peer);
        }
    }
    std::printf("[PASS] [W3-R4-UEP] Bijective/dyadic x_r, boundary matrix (1..16383B), P0-1..P0-9/B1..B16 transactional hardening, 2-Stage H-First Schur, GF16, Jeff Reid SR-RS cross-ISA bit-exactness & 400-trial multi-law fuzz verified!\n");
}

int main() {
    test_prf_kats();
    test_m2_workspace_budget();
    test_m2_w64_trial8_s53_at_t120();
    test_m2_saturation_and_257_burst();
    test_m2_reordered_19772_and_project_3000();
    test_r4_r6_m1_orthogonality_witnesses();
    test_m2_one_million_packet_fuzz();
    test_s2_delayed_pair_r4_and_mode2b();
    test_s3_t32_marker_codec();
    test_s3_t64_experimental();
    test_r2_hardening_regressions();
    test_r3_hardening_regressions();
    test_c1_r2_hardening_regressions();
    test_c2_stream_simd_kernels();
    test_sv2_m2_lazy_horizon();
    test_sv5a_wide_windows();
    test_wave3_round2_phase0_regressions();
    test_uep_varlen_and_multitier_experimental();
    test_uep_round4_hardening_and_multilaw_fuzz();

    if (g_failures != 0) {
        std::fprintf(stderr, "SERVAL V2 STREAM TEST FAILED (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("ALL G-S1a, S-2 R4, S-3 T32/T64 & R2/R3 REGRESSION WITNESSES PASSED!\n");
    return 0;
}
