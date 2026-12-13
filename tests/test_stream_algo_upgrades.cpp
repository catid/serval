// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track T2 (Mode 2 StreamEncoder Algorithmic Upgrades) Verification Suite:
//   1. Power-of-two encoder chunk cap `clamp(floor_pow2(W / 4), 64, 256)` for W >= 129,
//      W <= 128 -> 16 preservation, explicit caller cfg.max_chunk_size <= cap overrides,
//      and exact workspace / leaf-scratch-free scratch bounds (incl. misaligned offsets
//      and WorkspaceTooSmall transactional state preservation).
//   2. Exhaustive pre-shifted GF(2^8) IFFT & zero-inversion sibling merge bit-exact
//      Cauchy oracle verification across W in {16..4096}, S in {1..8320}, GF16 & GF32,
//      Flat256 & DyadicRamp, and explicit max_chunk_size in {16..256}.
//   3. Astra-6.2 #1013 Guardrail #6 targeted regression: unaligned seq_base = 17/33/65/129/241
//      nonzero-offset leaves + advance_window before & after first emit_repair + pending_front
//      splits (0, partial, full saved_rows) + evict_stash drain & overflow (> 64 rows) + reset().
//   4. Mixed (0,0)/(1,0)/(0,1)/(1,1) sibling coalescing & deferred_promote_pending/pos
//      state transitions (back-to-back pf >= 128, stale pos eviction, bank invalidation/swap).
//   5. Wrap-safe 64-bit sequence arithmetic across 32,768 rollover, 2^32, 2^48, and
//      kStreamMaxSequence (plus kStreamMaxSequence + 1 rejection).
//   6. Multi-repair emit_repair_batch (counts 1..48 crossing coset & bank boundaries).
//   7. Differential ISA parity across all host-supported x86-64 ISAs (Scalar .. Avx512Gfni)
//      + 4-thread ThreadPool parallel determinism (S = 8320, 65536).
//   8. End-to-end StreamEncoder -> StreamDecoder recovery across capped windows.

#include "cheetah_rateless.hpp"
#include "kernels/kernels.hpp"

#if !defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) || !CHEETAH_RATELESS_ENABLE_TEST_HOOKS
#error "test_stream_algo_upgrades requires CHEETAH_RATELESS_ENABLE_TEST_HOOKS=1"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace serval;

void fail_check(const char* expr, int line) noexcept {
    std::fprintf(stderr, "FAIL test_stream_algo_upgrades.cpp:%d: %s\n", line, expr);
    std::abort();
}

#define REQUIRE(cond)                      \
    do {                                   \
        if (!(cond)) {                     \
            fail_check(#cond, __LINE__);   \
        }                                  \
    } while (false)

constexpr uint32_t kMetricActiveState = 0u;
constexpr uint32_t kMetricNextState = 1u;
constexpr uint32_t kMetricNextCosets = 3u;
constexpr uint32_t kMetricNextCovLo = 8u;
constexpr uint32_t kMetricNextCovHi = 9u;
constexpr uint32_t kMetricPendingSize = 10u;
constexpr uint32_t kMetricPendingSaved = 11u;
constexpr uint32_t kMetricEvictRowCap = 12u;
constexpr uint32_t kMetricRebuildCount = 14u;
constexpr uint32_t kMetricEffMaxChunk = 15u;
constexpr uint32_t kMetricChunkCount = 16u;
constexpr uint32_t kMetricFrontCurLog = 17u;
constexpr uint32_t kMetricMaxChunkCurLog = 18u;
constexpr uint32_t kMetricNextPartialDone = 19u;
constexpr uint32_t kMetricNextPartialDir = 20u;
constexpr uint32_t kMetricNextPartialLo = 21u;
constexpr uint32_t kMetricActivePartialDone = 22u;
constexpr uint32_t kMetricHybridDirectMode = 23u;
constexpr uint32_t kMetricActiveLiveFirst = 24u;

struct Wave4CountingPF {
    ParallelForFn inner{};
    std::atomic<uint64_t> calls{0u};
    std::atomic<size_t> max_tasks{0u};

    static void dispatch_fn(void* user_ctx,
                            size_t begin,
                            size_t end,
                            ParallelRangeFn task,
                            void* task_ctx) noexcept {
        auto* self = static_cast<Wave4CountingPF*>(user_ctx);
        const size_t n = (end > begin) ? (end - begin) : 0u;
        self->calls.fetch_add(1u, std::memory_order_relaxed);
        size_t prev = self->max_tasks.load(std::memory_order_relaxed);
        while (n > prev && !self->max_tasks.compare_exchange_weak(prev, n, std::memory_order_relaxed)) {
        }
        self->inner.dispatch(self->inner.user_ctx, begin, end, task, task_ctx);
    }

    ParallelForFn fn() noexcept {
        return ParallelForFn(&dispatch_fn, this, inner.num_threads);
    }

    void reset() noexcept {
        calls.store(0u, std::memory_order_relaxed);
        max_tasks.store(0u, std::memory_order_relaxed);
    }
};

struct OracleLaneRange {
    size_t lo;
    size_t hi;
};

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

inline void fill_packet(uint64_t seq, uint64_t salt, uint8_t* dst, size_t S) noexcept {
    uint64_t state = splitmix64(seq ^ salt);
    size_t i = 0u;
    while (i + 8u <= S) {
        state = splitmix64(state);
        std::memcpy(dst + i, &state, 8u);
        i += 8u;
    }
    if (i < S) {
        state = splitmix64(state);
        std::memcpy(dst + i, &state, S - i);
    }
}

// Independent brute-force Cauchy oracle:
//   R(x_r) = XOR_{seq = win_start}^{win_end - 1} D[seq] / (x_r ^ y(seq))
void compute_oracle_repair(const RepairHeader& hdr,
                           const StreamConfig& cfg,
                           uint64_t salt,
                           std::vector<uint8_t>& out_wire) {
    const size_t S = cfg.packet_bytes;
    const size_t wire_bytes = stream_repair_wire_bytes(S, cfg.parity_field);
    out_wire.assign(wire_bytes, 0u);
    if (hdr.win_end_exclusive <= hdr.win_start) {
        return;
    }

    const size_t L = stream_plane_bytes(S, cfg.parity_field);
    std::vector<uint8_t> pkt(S);
    if (cfg.parity_field == StreamParityField::GF16) {
        const uint16_t x_r = omega16(static_cast<uint16_t>(hdr.repair_coord));
        for (uint64_t seq = hdr.win_start; seq < hdr.win_end_exclusive; ++seq) {
            fill_packet(seq, salt, pkt.data(), S);
            const uint16_t y_j = omega16(static_cast<uint16_t>(stream_source_coord(seq)));
            const uint16_t diff = static_cast<uint16_t>(x_r ^ y_j);
            REQUIRE(diff != 0u);
            const uint16_t coeff = gf16_inv_log(diff);
            for (size_t lane = 0u; lane < L; ++lane) {
                const uint8_t lo = pkt[lane];
                const uint8_t hi = (lane + L < S) ? pkt[lane + L] : 0u;
                const uint16_t val = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u);
                const uint16_t prod = gf16_mul_log(val, coeff);
                out_wire[lane] ^= static_cast<uint8_t>(prod & 0xFFu);
                out_wire[L + lane] ^= static_cast<uint8_t>(prod >> 8u);
            }
        }
    } else {
        const Gf16LogExpTables& tbl = gf16_log_exp_tables();
        const uint32_t x_r = omega32(hdr.repair_coord);
        for (uint64_t seq = hdr.win_start; seq < hdr.win_end_exclusive; ++seq) {
            fill_packet(seq, salt, pkt.data(), S);
            const uint32_t y_j = omega32(stream_source_coord(seq));
            const uint32_t diff = x_r ^ y_j;
            REQUIRE(diff != 0u);
            const uint32_t coeff = gf32_inv_log(diff);
            for (size_t lane = 0u; lane < L; ++lane) {
                const uint8_t b0 = pkt[lane];
                const uint8_t b1 = (lane + L < S) ? pkt[lane + L] : 0u;
                const uint8_t b2 = (lane + 2u * L < S) ? pkt[lane + 2u * L] : 0u;
                const uint8_t b3 = (lane + 3u * L < S) ? pkt[lane + 3u * L] : 0u;
                const uint32_t val = static_cast<uint32_t>(b0) |
                                     (static_cast<uint32_t>(b1) << 8u) |
                                     (static_cast<uint32_t>(b2) << 16u) |
                                     (static_cast<uint32_t>(b3) << 24u);
                const uint32_t prod = gf32_mul_log_with_tables(val, coeff, tbl);
                out_wire[lane] ^= static_cast<uint8_t>(prod & 0xFFu);
                out_wire[L + lane] ^= static_cast<uint8_t>((prod >> 8u) & 0xFFu);
                out_wire[2u * L + lane] ^= static_cast<uint8_t>((prod >> 16u) & 0xFFu);
                out_wire[3u * L + lane] ^= static_cast<uint8_t>((prod >> 24u) & 0xFFu);
            }
        }
    }
}

inline void verify_repair_matches_oracle(const RepairHeader& hdr,
                                         const std::vector<uint8_t>& wire,
                                         const StreamConfig& cfg,
                                         uint64_t salt,
                                         uint64_t expected_win_start,
                                         uint64_t expected_win_end,
                                         uint64_t expected_rseq) {
    REQUIRE(hdr.win_start == expected_win_start);
    REQUIRE(hdr.win_end_exclusive == expected_win_end);
    REQUIRE(hdr.repair_seq == expected_rseq);
    REQUIRE(hdr.repair_coord == stream_repair_coord(expected_rseq, cfg.parity_field, cfg.key_seed));
    REQUIRE(hdr.flags == stream_parity_field_flags(cfg.parity_field));
    REQUIRE(hdr.reserved == 0u);
    std::vector<uint8_t> expected;
    compute_oracle_repair(hdr, cfg, salt, expected);
    REQUIRE(wire.size() == expected.size());
    REQUIRE(std::memcmp(wire.data(), expected.data(), expected.size()) == 0);
}

inline void verify_repair_matches_oracle_lanes(const RepairHeader& hdr,
                                               const std::vector<uint8_t>& wire,
                                               const StreamConfig& cfg,
                                               uint64_t salt,
                                               uint64_t expected_win_start,
                                               uint64_t expected_win_end,
                                               uint64_t expected_rseq,
                                               const std::vector<OracleLaneRange>& ranges) {
    REQUIRE(hdr.win_start == expected_win_start);
    REQUIRE(hdr.win_end_exclusive == expected_win_end);
    REQUIRE(hdr.repair_seq == expected_rseq);
    REQUIRE(hdr.repair_coord == stream_repair_coord(expected_rseq, cfg.parity_field, cfg.key_seed));
    REQUIRE(hdr.flags == stream_parity_field_flags(cfg.parity_field));
    REQUIRE(hdr.reserved == 0u);
    REQUIRE(cfg.parity_field == StreamParityField::GF16);

    const size_t S = cfg.packet_bytes;
    const size_t L = stream_plane_bytes(S, cfg.parity_field);
    REQUIRE(wire.size() == stream_repair_wire_bytes(S, cfg.parity_field));

    std::vector<std::vector<uint8_t>> exp0(ranges.size());
    std::vector<std::vector<uint8_t>> exp1(ranges.size());
    for (size_t ri = 0u; ri < ranges.size(); ++ri) {
        const size_t lo = ranges[ri].lo;
        const size_t hi = (ranges[ri].hi < L) ? ranges[ri].hi : L;
        REQUIRE(lo < hi);
        exp0[ri].assign(hi - lo, 0u);
        exp1[ri].assign(hi - lo, 0u);
    }

    const uint16_t x_r = omega16(static_cast<uint16_t>(hdr.repair_coord));
    std::vector<uint8_t> pkt(S);
    for (uint64_t seq = hdr.win_start; seq < hdr.win_end_exclusive; ++seq) {
        fill_packet(seq, salt, pkt.data(), S);
        const uint16_t y_j = omega16(static_cast<uint16_t>(stream_source_coord(seq)));
        const uint16_t diff = static_cast<uint16_t>(x_r ^ y_j);
        REQUIRE(diff != 0u);
        const uint16_t coeff = gf16_inv_log(diff);
        for (size_t ri = 0u; ri < ranges.size(); ++ri) {
            const size_t lo = ranges[ri].lo;
            const size_t hi = (ranges[ri].hi < L) ? ranges[ri].hi : L;
            for (size_t lane = lo; lane < hi; ++lane) {
                const uint8_t b0 = pkt[lane];
                const uint8_t b1 = (lane + L < S) ? pkt[lane + L] : 0u;
                const uint16_t val = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8u);
                const uint16_t prod = gf16_mul_log(val, coeff);
                exp0[ri][lane - lo] ^= static_cast<uint8_t>(prod & 0xFFu);
                exp1[ri][lane - lo] ^= static_cast<uint8_t>(prod >> 8u);
            }
        }
    }

    for (size_t ri = 0u; ri < ranges.size(); ++ri) {
        const size_t lo = ranges[ri].lo;
        const size_t hi = (ranges[ri].hi < L) ? ranges[ri].hi : L;
        REQUIRE(std::memcmp(wire.data() + lo, exp0[ri].data(), hi - lo) == 0);
        REQUIRE(std::memcmp(wire.data() + L + lo, exp1[ri].data(), hi - lo) == 0);
    }
}

inline uint32_t expected_eff_max_chunk(uint32_t W, uint32_t cfg_max_chunk) noexcept {
    if (W <= 128u) {
        return 16u;
    }
    const uint32_t q = W >> 2u;
    uint32_t cap = 1u;
    while ((cap << 1u) <= q) {
        cap <<= 1u;
    }
    if (cap < 64u) {
        cap = 64u;
    }
    if (cap > 256u) {
        cap = 256u;
    }
    uint32_t g = (cfg_max_chunk < cap) ? cfg_max_chunk : cap;
    if (g < 16u) {
        g = 16u;
    }
    return g;
}

// ============================================================================
// Test 1: Effective Chunk Cap, Exact Workspace/Scratch Bounds, Misaligned Offsets
// ============================================================================
void test_chunk_cap_and_memory_bounds() {
    std::printf("[Test 1] Chunk cap table, exact workspace/scratch bounds, misaligned offsets...\n");
    const uint32_t windows[] = {
        16u, 32u, 64u, 128u, 129u, 192u, 255u, 256u, 257u, 384u,
        511u, 512u, 513u, 1023u, 1024u, 2048u, 4096u, 16384u
    };
    const uint32_t max_chunks[] = {16u, 32u, 64u, 128u, 256u};
    const StreamParityField fields[] = {StreamParityField::GF16, StreamParityField::GF32};

    for (StreamParityField field : fields) {
        for (uint32_t W : windows) {
            for (uint32_t g_cfg : max_chunks) {
                StreamConfig cfg{};
                cfg.window_size = W;
                cfg.packet_bytes = 1408u;
                cfg.parity_field = field;
                cfg.max_chunk_size = g_cfg;
                cfg.chunk_schedule = StreamChunkSchedule::Flat256;

                const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
                const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
                REQUIRE(req_ws > 0u);
                REQUIRE(req_scr > 0u);

                // Exact workspace + misaligned initial offset (used() % 64 == 37, ZERO extra slack!).
                std::vector<uint8_t> raw_ws(req_ws + 37u + 64u, 0u);
                const uintptr_t raw_ws_addr = reinterpret_cast<uintptr_t>(raw_ws.data());
                uint8_t* aligned_ws = raw_ws.data() + ((64u - (raw_ws_addr & 63u)) & 63u);
                Workspace ws = Workspace::from_external(aligned_ws, req_ws + 37u);
                REQUIRE(ws.alloc_bytes(37u, 1u) != nullptr);
                REQUIRE(ws.used() == 37u);
                REQUIRE(ws.remaining() == req_ws);
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                const uint64_t eff_g = detail::stream_encoder_test_get_metric(enc, kMetricEffMaxChunk);
                REQUIRE(eff_g == expected_eff_max_chunk(W, g_cfg));

                // Exact scratch + misaligned offset (used() % 64 == 37, ZERO extra slack!).
                std::vector<uint8_t> raw_scr(req_scr + 37u + 64u, 0u);
                const uintptr_t raw_scr_addr = reinterpret_cast<uintptr_t>(raw_scr.data());
                uint8_t* aligned_scr = raw_scr.data() + ((64u - (raw_scr_addr & 63u)) & 63u);
                Workspace scr = Workspace::from_external(aligned_scr, req_scr + 37u);
                REQUIRE(scr.alloc_bytes(37u, 1u) != nullptr);
                REQUIRE(scr.used() == 37u);
                REQUIRE(scr.remaining() == req_scr);
                std::vector<uint8_t> pkt(cfg.packet_bytes, 0x5Au);
                for (uint32_t i = 0u; i < 20u; ++i) {
                    REQUIRE(is_ok(enc.add_source_packet(i, pkt.data())));
                }
                std::vector<uint8_t> wire(enc.repair_wire_bytes());
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));

                // Verify exact Workspace(req_ws) & Workspace(req_scr) at offset 0.
                Workspace exact_ws(req_ws);
                Workspace exact_scr(req_scr);
                StreamEncoder enc2;
                REQUIRE(is_ok(enc2.reset(cfg, exact_ws)));
                REQUIRE(is_ok(enc2.add_source_packet(0u, pkt.data())));
                REQUIRE(is_ok(enc2.emit_repair(wire.data(), &hdr, exact_scr)));
            }
        }
    }

    // Verify leaf_scratch removal strictly shrinks scratch for W >= 128 (S = 1408, GF16):
    // bank_m = 1, 2 planes * (16 * 704) + 64 slack = 22,592 B (vs 45,120 B with leaf_scratch),
    // untouched by enabling use_next_bank for W >= 128 ([M2-PGO-3C]).
    for (uint32_t W : {128u, 256u, 512u, 1024u}) {
        StreamConfig cfg{};
        cfg.window_size = W;
        cfg.packet_bytes = 1408u;
        cfg.parity_field = StreamParityField::GF16;
        REQUIRE(StreamEncoder::required_scratch_bytes(cfg) == 22592u);
    }

    // Verify W = 256 & W = 512 workspace reduction from eff_max_chunk cap (64 & 128 vs 128 & 256):
    // default cfg.max_chunk_size = 256 MUST equal explicit cfg.max_chunk_size = 64 (W=256) / 128 (W=512).
    {
        StreamConfig c256_def{};
        c256_def.window_size = 256u;
        c256_def.packet_bytes = 1408u;
        StreamConfig c256_64 = c256_def;
        c256_64.max_chunk_size = 64u;
        REQUIRE(StreamEncoder::required_workspace_bytes(c256_def) ==
                StreamEncoder::required_workspace_bytes(c256_64));

        StreamConfig c512_def{};
        c512_def.window_size = 512u;
        c512_def.packet_bytes = 1408u;
        StreamConfig c512_128 = c512_def;
        c512_128.max_chunk_size = 128u;
        REQUIRE(StreamEncoder::required_workspace_bytes(c512_def) ==
                StreamEncoder::required_workspace_bytes(c512_128));
    }

    // Verify WorkspaceTooSmall transactional preservation on reset() and emit_repair().
    {
        StreamConfig cfg{};
        cfg.window_size = 256u;
        cfg.packet_bytes = 1408u;
        cfg.parity_field = StreamParityField::GF16;
        const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
        const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);

        Workspace ws(req_ws);
        Workspace scr(req_scr);
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, ws)));

        const uint64_t salt = 0x1122334455667788ull;
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        for (uint64_t s = 0u; s < 100u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }

        // Failing reset with too-small workspace must preserve live encoder!
        Workspace tiny_ws(req_ws / 2u);
        REQUIRE(enc.reset(cfg, tiny_ws) == Status::WorkspaceTooSmall);
        REQUIRE(enc.window_start() == 0u);
        REQUIRE(enc.window_end_exclusive() == 100u);

        // Failing emit with too-small scratch must preserve repair_seq and state!
        Workspace tiny_scr(req_scr - 128u);
        std::vector<uint8_t> wire(enc.repair_wire_bytes());
        RepairHeader hdr{};
        REQUIRE(enc.emit_repair(wire.data(), &hdr, tiny_scr) == Status::WorkspaceTooSmall);
        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
        verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 100u, 0u);
    }

    // Verify public Flat256 vs DyadicRamp chunk-schedule contract (Astra #1058 T2-P0-1):
    //   - Flat256 keeps 16-row leaves unmerged until a full aligned G-row run completes
    //     (0..31 -> 2 chunks, 0..239 -> 15 chunks, 0..255 -> 1 chunk of size 256).
    //   - DyadicRamp merges aligned siblings incrementally (0..31 -> 1 chunk of size 32).
    {
        for (StreamParityField field : fields) {
            StreamConfig c_flat{};
            c_flat.window_size = 1024u;
            c_flat.packet_bytes = 1408u;
            c_flat.parity_field = field;
            c_flat.chunk_schedule = StreamChunkSchedule::Flat256;

            StreamConfig c_dyad = c_flat;
            c_dyad.chunk_schedule = StreamChunkSchedule::DyadicRamp;

            Workspace ws_f(StreamEncoder::required_workspace_bytes(c_flat));
            Workspace scr_f(StreamEncoder::required_scratch_bytes(c_flat));
            Workspace ws_d(StreamEncoder::required_workspace_bytes(c_dyad));
            Workspace scr_d(StreamEncoder::required_scratch_bytes(c_dyad));
            StreamEncoder enc_f, enc_d;
            REQUIRE(is_ok(enc_f.reset(c_flat, ws_f)));
            REQUIRE(is_ok(enc_d.reset(c_dyad, ws_d)));

            const uint64_t salt = 0xF1A7256000000001ull ^ static_cast<uint64_t>(field);
            std::vector<uint8_t> pkt(c_flat.packet_bytes);
            std::vector<uint8_t> wf(enc_f.repair_wire_bytes()), wd(enc_d.repair_wire_bytes());
            RepairHeader hf{}, hd{};

            for (uint64_t s = 0u; s < 32u; ++s) {
                fill_packet(s, salt, pkt.data(), c_flat.packet_bytes);
                REQUIRE(is_ok(enc_f.add_source_packet(s, pkt.data())));
                REQUIRE(is_ok(enc_d.add_source_packet(s, pkt.data())));
            }
            REQUIRE(enc_f.committed_chunk_count() == 2u);
            REQUIRE(enc_d.committed_chunk_count() == 1u);

            // Emitting a repair transforms leaves in place; Flat256 MUST still have 2 leaves!
            REQUIRE(is_ok(enc_f.emit_repair(wf.data(), &hf, scr_f)));
            REQUIRE(is_ok(enc_d.emit_repair(wd.data(), &hd, scr_d)));
            REQUIRE(enc_f.committed_chunk_count() == 2u);
            REQUIRE(enc_d.committed_chunk_count() == 1u);
            verify_repair_matches_oracle(hf, wf, c_flat, salt, 0u, 32u, 0u);
            verify_repair_matches_oracle(hd, wd, c_dyad, salt, 0u, 32u, 0u);

            // Add packets 32..239 (15 total leaves in Flat256), emit -> still 15 leaves.
            for (uint64_t s = 32u; s < 240u; ++s) {
                fill_packet(s, salt, pkt.data(), c_flat.packet_bytes);
                REQUIRE(is_ok(enc_f.add_source_packet(s, pkt.data())));
            }
            REQUIRE(enc_f.committed_chunk_count() == 15u);
            REQUIRE(is_ok(enc_f.emit_repair(wf.data(), &hf, scr_f)));
            REQUIRE(enc_f.committed_chunk_count() == 15u);
            verify_repair_matches_oracle(hf, wf, c_flat, salt, 0u, 240u, 1u);

            // Complete leaf 15 (packets 240..255) -> emit promotes whole 16-leaf run to 1 chunk!
            for (uint64_t s = 240u; s < 256u; ++s) {
                fill_packet(s, salt, pkt.data(), c_flat.packet_bytes);
                REQUIRE(is_ok(enc_f.add_source_packet(s, pkt.data())));
            }
            REQUIRE(is_ok(enc_f.emit_repair(wf.data(), &hf, scr_f)));
            REQUIRE(enc_f.committed_chunk_count() == 1u);
            verify_repair_matches_oracle(hf, wf, c_flat, salt, 0u, 256u, 2u);

            // Pure-raw Flat256 run (packets 256..511 with 0 emits) coalesces raw leaves on add!
            for (uint64_t s = 256u; s < 511u; ++s) {
                fill_packet(s, salt, pkt.data(), c_flat.packet_bytes);
                REQUIRE(is_ok(enc_f.add_source_packet(s, pkt.data())));
            }
            REQUIRE(enc_f.committed_chunk_count() == 1u + 15u);
            fill_packet(511u, salt, pkt.data(), c_flat.packet_bytes);
            REQUIRE(is_ok(enc_f.add_source_packet(511u, pkt.data())));
            REQUIRE(enc_f.committed_chunk_count() == 2u);
            REQUIRE(is_ok(enc_f.emit_repair(wf.data(), &hf, scr_f)));
            verify_repair_matches_oracle(hf, wf, c_flat, salt, 0u, 512u, 3u);
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 2: Exhaustive Pre-Shifted Oracle Across Windows, S, Fields, Schedules, Caps
// ============================================================================
void test_exhaustive_preshifted_oracle() {
    std::printf("[Test 2] Exhaustive pre-shifted Cauchy oracle (W, S, GF16/GF32, Flat256/DyadicRamp, caps)...\n");

    struct Case {
        uint32_t W;
        size_t S;
        uint32_t g_cfg;
        StreamParityField field;
        StreamChunkSchedule sched;
        uint32_t total_pkts;
        uint32_t emit_every;
    };

    const Case cases[] = {
        {  16u,    1u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,    64u,  3u},
        {  32u,    3u, 256u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp, 96u,  5u},
        {  64u,   17u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,   160u,  7u},
        { 128u,   64u, 256u, StreamParityField::GF32, StreamChunkSchedule::Flat256,   280u,  9u},
        { 129u,   73u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,   320u,  7u},
        { 255u, 1408u, 256u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp, 560u, 11u},
        { 256u, 1408u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,   640u,  9u},
        { 256u, 1409u, 256u, StreamParityField::GF32, StreamChunkSchedule::Flat256,   600u, 13u},
        { 256u, 1408u,  32u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp, 560u,  9u},
        { 511u,  512u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,  1100u, 13u},
        { 512u, 1408u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,  1200u, 11u},
        { 512u, 1408u, 256u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp, 1150u, 13u},
        { 512u, 1408u,  64u, StreamParityField::GF16, StreamChunkSchedule::Flat256,  1150u, 11u},
        {1023u,  257u, 256u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp, 2200u, 17u},
        {1024u, 1408u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,  2400u, 13u},
        {1024u, 1409u, 256u, StreamParityField::GF32, StreamChunkSchedule::Flat256,  2200u, 19u},
        {1024u, 4096u, 128u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp, 2200u, 23u},
        {1024u, 8192u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,  1600u, 29u},
        {1024u, 8320u, 256u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp, 1500u, 31u},
        {4096u,  128u, 256u, StreamParityField::GF16, StreamChunkSchedule::Flat256,  5200u, 41u},
        {4096u,  129u, 256u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp, 4800u, 47u},
    };

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const Case& tc = cases[ci];
        StreamConfig cfg{};
        cfg.window_size = tc.W;
        cfg.packet_bytes = tc.S;
        cfg.max_chunk_size = tc.g_cfg;
        cfg.parity_field = tc.field;
        cfg.chunk_schedule = tc.sched;
        cfg.key_seed = static_cast<uint32_t>(0xA500u + ci * 131u);

        Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, ws)));
        const uint32_t eff_g = static_cast<uint32_t>(
            detail::stream_encoder_test_get_metric(enc, kMetricEffMaxChunk));
        REQUIRE(eff_g == expected_eff_max_chunk(tc.W, tc.g_cfg));

        const uint64_t salt = 0xCAFE000000000000ull ^ (static_cast<uint64_t>(ci) * 0x9E37ull);
        std::vector<uint8_t> pkt(tc.S);
        std::vector<uint8_t> wire(enc.repair_wire_bytes());
        uint64_t rseq = 0u;

        for (uint32_t i = 0u; i < tc.total_pkts; ++i) {
            fill_packet(i, salt, pkt.data(), tc.S);
            REQUIRE(is_ok(enc.add_source_packet(i, pkt.data())));
            if ((i + 1u) % tc.emit_every == 0u || i + 1u == tc.total_pkts) {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                const uint64_t exp_lo = (i + 1u > tc.W) ? (static_cast<uint64_t>(i + 1u) - tc.W) : 0u;
                const uint64_t exp_hi = static_cast<uint64_t>(i) + 1u;
                // Sample oracle densely: every repair for W <= 1024, every 3rd for W=4096.
                if (tc.W <= 1024u || (rseq % 3u) == 0u || i + 1u == tc.total_pkts) {
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_hi, rseq);
                }
                ++rseq;
            }
        }

        // Verify chunk coalescing actually compacted chunks down toward eff_max_chunk!
        if (tc.total_pkts >= tc.W && eff_g >= 64u) {
            const uint64_t ch_cnt = detail::stream_encoder_test_get_metric(enc, kMetricChunkCount);
            const uint64_t max_expected = static_cast<uint64_t>(tc.W / eff_g) + 24u;
            REQUIRE(ch_cnt <= max_expected);
        }
    }

    std::printf("  -> PASS (%zu configs verified bit-exact)\n", sizeof(cases) / sizeof(cases[0]));
}

// ============================================================================
// Test 3: Astra-6.2 #1013 Guardrail #6 Targeted Regression
//   Unaligned seq_base (17, 33, 65, 129, 241), nonzero-offset leaves,
//   advance_window into RAW & TRANSFORMED chunks (before & after first emit),
//   pending_front 0/partial/full saved_rows, evict_stash drain & overflow, reset() reuse.
// ============================================================================
void test_unaligned_start_and_pending_front_shifts() {
    std::printf("[Test 3] Astra-6.2 #1013 Guardrail #6: unaligned seq_base, pending_front shifts, evict_stash, reset()...\n");

    const uint64_t bases[] = {17u, 33u, 65u, 129u, 241u};
    const size_t sizes[] = {73u, 1408u, 8192u};  // Covers direct/non-direct wire, contiguous & compact-slab paths!
    const StreamParityField fields[] = {StreamParityField::GF16, StreamParityField::GF32};
    const StreamChunkSchedule scheds[] = {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp};

    for (StreamParityField field : fields) {
        for (StreamChunkSchedule sched : scheds) {
            for (size_t S : sizes) {
                StreamConfig cfg{};
                cfg.window_size = 512u;  // eff_max_chunk = 128
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                cfg.chunk_schedule = sched;
                cfg.key_seed = 0x7711u + static_cast<uint32_t>(S);

                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;

                for (size_t bi = 0u; bi < sizeof(bases) / sizeof(bases[0]); ++bi) {
                    const uint64_t seq_base = bases[bi];
                    // Reuse the SAME workspace via reset() across all bases!
                    ws.reset();
                    REQUIRE(is_ok(enc.reset(cfg, ws)));

                    const uint64_t salt = 0xDEADBEEF00000000ull ^ (seq_base << 16u) ^ S;
                    std::vector<uint8_t> pkt(S);
                    std::vector<uint8_t> wire(enc.repair_wire_bytes());
                    uint64_t cur = seq_base;
                    uint64_t rseq = 0u;

                    // Phase A0 (Astra #1058 T2-P1-4): Dedicated nonzero-offset 16-row leaf regression!
                    // Start at seq_base, stop right after the first 16-row leaf completes
                    // (cur = leaf_base + 16), and verify advance_window into that 16-row leaf
                    // both BEFORE first emit (raw split) and AFTER first emit (transformed pending_front
                    // with pf.size == 16 and shift8 = omega8(leaf_base & 127) != 0) across all 16 slots!
                    {
                        const uint64_t leaf_base = (seq_base + 15u) & ~15ull;
                        const uint64_t leaf_end = leaf_base + 16u;
                        const uint64_t adv_mid = leaf_base + 7u;

                        // (a) Advance into RAW 16-row leaf BEFORE first emit_repair -> check all 16 slots.
                        for (uint64_t s = seq_base; s < leaf_end; ++s) {
                            fill_packet(s, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        }
                        REQUIRE(enc.committed_chunk_count() == 1u);
                        REQUIRE(is_ok(enc.advance_window(adv_mid)));
                        for (uint64_t slot = 0u; slot < 16u; ++slot) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, adv_mid, leaf_end, slot);
                        }

                        // (b) Reset on SAME workspace -> emit once (transforms 16-leaf in place with
                        //     nonzero shift8!), advance into its middle (pending_front.size == 16,
                        //     saved_rows == 0), and verify all 16 repair slots!
                        ws.reset();
                        REQUIRE(is_ok(enc.reset(cfg, ws)));
                        for (uint64_t s = seq_base; s < leaf_end; ++s) {
                            fill_packet(s, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        }
                        {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, seq_base, leaf_end, 0u);
                        }
                        REQUIRE(is_ok(enc.advance_window(adv_mid)));
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 16u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSaved) == 0u);
                        for (uint64_t slot = 1u; slot <= 16u; ++slot) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, adv_mid, leaf_end, slot);
                        }

                        // Reset cleanly for full multi-phase stream starting at seq_base!
                        ws.reset();
                        REQUIRE(is_ok(enc.reset(cfg, ws)));
                    }

                    // Phase A: Ingest enough to complete nonzero-offset chunks (e.g. [32,48), [48,64) -> [32,64),
                    // [64,128) for seq_base=17), then advance_window into a RAW chunk BEFORE first emit_repair!
                    for (uint32_t i = 0u; i < 140u; ++i, ++cur) {
                        fill_packet(cur, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(cur, pkt.data())));
                    }
                    // Advance into middle of first committed nonzero-offset chunk (still RAW since 0 emits!).
                    const uint64_t adv_raw = ((seq_base + 15u) & ~15ull) + 7u;
                    REQUIRE(is_ok(enc.advance_window(adv_raw)));
                    {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, adv_raw, cur, rseq++);
                    }

                    // Phase B: Now chunks are TRANSFORMED in place with nonzero shift8!
                    // Advance into the MIDDLE of a nonzero-offset transformed chunk (creating pending_front
                    // with saved_rows == 0), then emit_repair (exercises pf.saved_rows == 0 fft_gf8 path!).
                    const uint64_t pf_target1 = ((adv_raw + 15u) & ~15ull) + 19u;
                    REQUIRE(pf_target1 < cur);
                    REQUIRE(is_ok(enc.advance_window(pf_target1)));
                    {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, pf_target1, cur, rseq++);
                    }

                    // Phase C: Fill to full window W = 512 so sliding overwrite triggers pending_front with
                    // PARTIAL saved_rows > 0 on a nonzero-offset transformed chunk!
                    while (cur - enc.window_start() < cfg.window_size) {
                        fill_packet(cur, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(cur, pkt.data())));
                        ++cur;
                    }
                    // Emit 1 repair so front chunk is definitely transformed (ifft_valid == 1).
                    {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, enc.window_start(), cur, rseq++);
                    }
                    // Slide by 35 packets: enters transformed front chunk AND overwrites ring slots -> saved_rows > 0!
                    for (uint32_t i = 0u; i < 35u; ++i, ++cur) {
                        fill_packet(cur, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(cur, pkt.data())));
                    }
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSaved) > 0u);
                    {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, enc.window_start(), cur, rseq++);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                    }

                    // Phase D: Explicitly verify evict_stash drain (<= 64 rows for small S -> 0 rebuilds)
                    // AND evict_stash overflow (> 64 rows -> bank invalidation & rebuild_count increments)!
                    {
                        // First settle active_bank cleanly at a chunk boundary.
                        const uint64_t rb_before = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                        // Slide by 32 packets (<= 64 rows when plane_stride <= 4096 -> evict_stash drains cleanly!).
                        for (uint32_t i = 0u; i < 32u; ++i, ++cur) {
                            fill_packet(cur, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(cur, pkt.data())));
                        }
                        for (uint32_t e = 0u; e < 3u; ++e) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, enc.window_start(), cur, rseq++);
                        }
                        // Now slide by 200 packets (> 64 rows and >= evict_row_cap) to force evict_stash
                        // overflow / bank invalidation, then verify rebuild_count increments and oracle matches!
                        const uint64_t rb_pre_ovf = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                        if (detail::stream_encoder_test_get_metric(enc, kMetricEvictRowCap) >= 64u) {
                            REQUIRE(rb_pre_ovf == rb_before);
                        }
                        for (uint32_t i = 0u; i < 200u; ++i, ++cur) {
                            fill_packet(cur, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(cur, pkt.data())));
                        }
                        // Advance past any pending_front so whole-chunk stash overflow is guaranteed.
                        for (uint32_t e = 0u; e < 6u; ++e) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, enc.window_start(), cur, rseq++);
                        }
                        const uint64_t rb_post_ovf = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                        REQUIRE(rb_post_ovf > rb_pre_ovf);
                    }

                    // Phase E: Advance past the entire window (all-expired path), ingest 19 more packets, emit!
                    REQUIRE(is_ok(enc.advance_window(cur)));
                    for (uint32_t i = 0u; i < 19u; ++i, ++cur) {
                        fill_packet(cur, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(cur, pkt.data())));
                    }
                    {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, enc.window_start(), cur, rseq++);
                    }
                }
            }
        }
    }

    // Phase D-isolated (Astra #1093 T2-P1-4): Isolate evict_stash overflow (> 64 rows) strictly
    // BELOW half-window drift (< 224 rows) at W = 512, S = 1408, max_chunk_size = 16!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 512u;
        cfg.packet_bytes = 1408u;
        cfg.parity_field = field;
        cfg.chunk_schedule = StreamChunkSchedule::Flat256;
        cfg.max_chunk_size = 16u;
        cfg.key_seed = 0xD150u;

        const uint64_t salt = 0x123456789ABCDEF0ull ^ static_cast<uint64_t>(field);
        Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, ws)));
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricEvictRowCap) == 64u);

        std::vector<uint8_t> pkt(cfg.packet_bytes);
        std::vector<uint8_t> wire(enc.repair_wire_bytes());
        for (uint64_t s = 0u; s < 512u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        uint64_t rseq = 0u;
        {
            RepairHeader hdr{};
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 512u, rseq++);
        }
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
        const uint64_t rb_base = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);

        // 1. Within-cap evict_stash drain (64 rows == evict_row_cap): bank stays Ready, 0 rebuilds!
        REQUIRE(is_ok(enc.advance_window(64u)));
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
        {
            RepairHeader hdr{};
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            verify_repair_matches_oracle(hdr, wire, cfg, salt, 64u, 512u, rseq++);
        }
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_base);

        // 2. Isolated evict_stash overflow (80 rows > 64 cap, strictly < 224 half-window drift):
        //    active_bank MUST transition Ready (2) -> Empty (0) IMMEDIATELY inside advance_window()
        //    BEFORE emitting, and the next emit MUST increment rebuild_count by exactly 1!
        REQUIRE(is_ok(enc.advance_window(144u)));  // 80 retired rows, 368 remaining (80*2 = 160 < 368)
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 0u);
        {
            RepairHeader hdr{};
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            verify_repair_matches_oracle(hdr, wire, cfg, salt, 144u, 512u, rseq++);
        }
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_base + 1u);
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 4: Mixed Coalescing, Quiet-Emit Flush, Consecutive Deferrals (T2-P1-1),
//         Stale advance_window(), & Deterministic Bank-Swap Preservation (T2-P1-3)
// ============================================================================
void test_mixed_coalescing_and_deferred_promote() {
    std::printf("[Test 4] Mixed ifft_valid coalescing, quiet-emit flush, consecutive deferrals & bank swap...\n");

    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        const uint64_t salt = 0x55AA55AA12345678ull ^ static_cast<uint64_t>(field);

        // 4A. Quiet-emit deferred promotion flush proof (DyadicRamp mixed (1,0) & Flat256 full-run):
        //     Assert chunks stay unmerged on the pf==256 emit, then merge on the quiet emit (0 new pkts)!
        {
            // (i) DyadicRamp (W = 1280, G = 256): mixed (1,0) sibling [1024,1040) + [1040,1056)
            //     deferred on pf = [0, 256) emit, then flushed on quiet emit (0 new packets!).
            StreamConfig cfg{};
            cfg.window_size = 1280u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::DyadicRamp;
            cfg.key_seed = 0x4242u;

            Workspace ws_d(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr_d(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws_d)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            uint64_t seq = 0u;
            uint64_t rseq = 0u;

            for (; seq < 1040u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr_d)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 1040u, rseq++);
            }
            REQUIRE(enc.committed_chunk_count() == 5u);  // 4 x 256 + transformed [1024, 1040)

            // Add RAW [1040, 1056) (mixed (1,0) sibling!) and trigger pf = [0, 256) via advance_window(1).
            for (; seq < 1056u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            REQUIRE(is_ok(enc.advance_window(1u)));
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 256u);

            // Emit on pf = 256 -> defer_promote defers merging [1024,1040) + [1040,1056)!
            // Committed chunks: 4 surviving subchunks [16,32), [32,64), [64,128), [128,256) + 3x256 + 2x16 = 9.
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr_d)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 1u, 1056u, rseq++);
            }
            REQUIRE(enc.committed_chunk_count() == 9u);

            // Quiet emit (ZERO new packets!) flushes deferred_promote -> 9 drops strictly to 8!
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr_d)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 1u, 1056u, rseq++);
            }
            REQUIRE(enc.committed_chunk_count() == 8u);
        }

        {
            // (ii) Flat256 (W = 1280, G = 256): whole-run 16-leaf promotion deferred on pf = 256,
            //      then flushed on quiet emit (drops 23 -> 8 chunks!).
            StreamConfig cfg{};
            cfg.window_size = 1280u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg.key_seed = 0x4243u;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            uint64_t seq = 0u;
            uint64_t rseq = 0u;

            for (; seq < 1040u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 1040u, rseq++);
            }
            REQUIRE(enc.committed_chunk_count() == 5u);

            // Add 15 RAW leaves [1040, 1280) -> leaf 0 is transformed so all 16 leaves stay separate in add().
            for (; seq < 1280u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            REQUIRE(enc.committed_chunk_count() == 4u + 16u);
            REQUIRE(is_ok(enc.advance_window(1u)));
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 256u);

            // Emit on pf = 256 -> defers whole-run merge (4 surviving + 3x256 + 16 leaves = 23 chunks!).
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 1u, 1280u, rseq++);
            }
            REQUIRE(enc.committed_chunk_count() == 23u);

            // Quiet emit (ZERO new packets!) flushes deferred whole-run merge -> 23 drops strictly to 8!
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 1u, 1280u, rseq++);
            }
            REQUIRE(enc.committed_chunk_count() == 8u);
        }

        // 4B. Astra #1058 T2-P1-1 exact consecutive-deferral interior-block regression:
        //     W = 4096, G = 256: fill [0, 4096), emit once, append 255, 256, 256, 256, 256 packets
        //     emitting once after each group (5 consecutive pf=256 deferrals!), then quiet emit ->
        //     EVERY interior block [4096,4352), [4352,4608), [4608,4864), [4864,5120) MUST be promoted!
        for (StreamChunkSchedule sched : {StreamChunkSchedule::DyadicRamp, StreamChunkSchedule::Flat256}) {
            StreamConfig cfg{};
            cfg.window_size = 4096u;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            cfg.chunk_schedule = sched;
            cfg.key_seed = 0x4244u;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            uint64_t seq = 0u;
            uint64_t rseq = 0u;

            for (; seq < 4096u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 4096u, rseq++);
            }
            REQUIRE(enc.committed_chunk_count() == 16u);

            const uint32_t groups[] = {255u, 256u, 256u, 256u, 256u};
            for (uint32_t g : groups) {
                for (uint32_t i = 0u; i < g; ++i, ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 256u);
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, enc.window_start(), seq, rseq++);
            }
            // Guard against premature promotion during consecutive deferrals (Astra #1093):
            //   11 original 256-blocks [1280,4096) + 4 deferred unmerged blocks [4096,5120)
            //   + 240-row tail [5120,5360) = 35 (DyadicRamp) / 90 (Flat256) chunks before quiet emit!
            const uint32_t expected_pre_quiet =
                (sched == StreamChunkSchedule::DyadicRamp) ? 35u : 90u;
            REQUIRE(enc.committed_chunk_count() == expected_pre_quiet);
            // Quiet emit flushes ALL interior deferred blocks [4096, 5120)!
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, enc.window_start(), seq, rseq++);
            }
            // Committed range is [1280, 5360) = 15 full 256-blocks [1280, 5120) + 240-row tail [5120, 5360):
            //   DyadicRamp: 15 + 4 (128+64+32+16) = 19 exact chunks.
            //   Flat256:    15 + 15 (15x16 leaves) = 30 exact chunks.
            const uint32_t expected_chunks =
                (sched == StreamChunkSchedule::DyadicRamp) ? 19u : 30u;
            REQUIRE(enc.committed_chunk_count() == expected_chunks);
        }

        // 4C. Isolated Ready-bank stale deferred_promote_pos consumption + deterministic Building
        //     next_bank swap preserving deferred_promote_pending across an interior block that
        //     finish_building_bank() cannot merge independently (Astra #1058/#1093 T2-P1-3):
        {
            // (i) Ready-bank stale deferred_promote_pos flush (ZERO bank invalidation / ZERO rebuild!):
            //     W = 1024, G = 128, Flat256, S = 1408 (evict_row_cap = 64, next_bank Empty for rseq < 6).
            StreamConfig cfg1{};
            cfg1.window_size = 1024u;
            cfg1.packet_bytes = 1408u;
            cfg1.parity_field = field;
            cfg1.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg1.max_chunk_size = 128u;
            cfg1.key_seed = 0x4245u;

            Workspace ws1(StreamEncoder::required_workspace_bytes(cfg1));
            Workspace scr1(StreamEncoder::required_scratch_bytes(cfg1));
            StreamEncoder enc1;
            REQUIRE(is_ok(enc1.reset(cfg1, ws1)));

            std::vector<uint8_t> pkt(cfg1.packet_bytes);
            std::vector<uint8_t> wire(enc1.repair_wire_bytes());
            uint64_t seq = 0u;
            uint64_t rseq = 0u;

            // Fill [0, 640) = 5x128 chunks, emit rseq=0 -> Ready [0, 640), rebuild_count == 1.
            for (; seq < 640u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg1.packet_bytes);
                REQUIRE(is_ok(enc1.add_source_packet(seq, pkt.data())));
            }
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc1.emit_repair(wire.data(), &hdr, scr1)));
                verify_repair_matches_oracle(hdr, wire, cfg1, salt, 0u, 640u, rseq++);
            }
            REQUIRE(detail::stream_encoder_test_get_metric(enc1, kMetricActiveState) == 2u);
            const uint64_t rb_ready = detail::stream_encoder_test_get_metric(enc1, kMetricRebuildCount);

            // 5 consecutive deferrals (rseq=1..5): c_lo marches 0->640 while deferred_promote_pos
            // stays anchored at 640, active_bank stays Ready with 0 rebuilds, and next_bank is Empty!
            for (uint32_t step = 0u; step < 5u; ++step) {
                const uint32_t add_n = (step == 0u) ? 112u : 128u;
                for (uint32_t i = 0u; i < add_n; ++i, ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg1.packet_bytes);
                    REQUIRE(is_ok(enc1.add_source_packet(seq, pkt.data())));
                }
                const uint64_t adv_target = static_cast<uint64_t>(step + 1u) * 128u - 1u;
                REQUIRE(is_ok(enc1.advance_window(adv_target)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc1, kMetricPendingSize) == 128u);
                RepairHeader hdr{};
                REQUIRE(is_ok(enc1.emit_repair(wire.data(), &hdr, scr1)));
                verify_repair_matches_oracle(hdr, wire, cfg1, salt, adv_target, seq, rseq++);
            }
            REQUIRE(detail::stream_encoder_test_get_metric(enc1, kMetricActiveState) == 2u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc1, kMetricRebuildCount) == rb_ready);
            // [640, 1264) = 39 unmerged 16-row leaves (4 deferred 128-blocks [640,1152) + 7 tail leaves).
            REQUIRE(enc1.committed_chunk_count() == 39u);

            // Advance c_lo from 640 -> 656 (16 rows <= 64 evict_row_cap -> bank STAYS Ready!)
            // pushing c_lo strictly PAST stale deferred_promote_pos == 640!
            REQUIRE(is_ok(enc1.advance_window(656u)));
            REQUIRE(detail::stream_encoder_test_get_metric(enc1, kMetricActiveState) == 2u);
            REQUIRE(enc1.committed_chunk_count() == 38u);

            // Quiet emit on the Ready bank MUST clamp past stale 640 < 656 with ZERO rebuilds
            // and promote [768, 1152) into 3x128 chunks: 7 ([656,768)) + 3 + 7 ([1152,1264)) = 17!
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc1.emit_repair(wire.data(), &hdr, scr1)));
                verify_repair_matches_oracle(hdr, wire, cfg1, salt, 656u, seq, rseq++);
            }
            REQUIRE(detail::stream_encoder_test_get_metric(enc1, kMetricActiveState) == 2u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc1, kMetricRebuildCount) == rb_ready);
            REQUIRE(enc1.committed_chunk_count() == 17u);

            // (ii) Deterministic Building next_bank swap preserving deferred_promote_pending across
            //      an interior deferred DyadicRamp block that finish_building_bank() CANNOT merge!
            //      At W = 4096, G = 128, bank_m = 4 (64 slots/bank, threshold = 36): emit rseq=0..44
            //      so next_bank is Building with > 50% coverage (cov_lo <= 2048, cov_hi == 4096 ->
            //      zero drift-rebuild on swap!). Six consecutive deferrals create 5 deferred 128-blocks
            //      [4096, 4736), leaving >= 1 interior block strictly between old_cov_hi and the 2
            //      rightmost blocks [4480, 4736); finish_building_bank() leaves that interior block
            //      at 3 chunks (64+32+32), so ONLY preserved flush_deferred_promotions() merges it
            //      down to 1 chunk (final exact count == 34, vs >= 36 if cleared on swap!).
            StreamConfig cfg2{};
            cfg2.window_size = 4096u;
            cfg2.packet_bytes = 1408u;
            cfg2.parity_field = field;
            cfg2.chunk_schedule = StreamChunkSchedule::DyadicRamp;
            cfg2.max_chunk_size = 128u;
            cfg2.key_seed = 0x4246u;

            Workspace ws2(StreamEncoder::required_workspace_bytes(cfg2));
            Workspace scr2(StreamEncoder::required_scratch_bytes(cfg2));
            StreamEncoder enc2;
            REQUIRE(is_ok(enc2.reset(cfg2, ws2)));
            seq = 0u;
            rseq = 0u;

            for (; seq < 4096u; ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg2.packet_bytes);
                REQUIRE(is_ok(enc2.add_source_packet(seq, pkt.data())));
            }
            for (uint32_t e = 0u; e < 45u; ++e) {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc2.emit_repair(wire.data(), &hdr, scr2)));
                if (e == 0u || e == 44u) {
                    verify_repair_matches_oracle(hdr, wire, cfg2, salt, 0u, 4096u, rseq);
                }
                ++rseq;
            }
            REQUIRE(detail::stream_encoder_test_get_metric(enc2, kMetricNextState) == 1u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc2, kMetricNextCovHi) == 4096u);

            const uint32_t defer_groups[] = {127u, 128u, 128u, 128u, 128u, 128u};
            for (uint32_t g : defer_groups) {
                for (uint32_t i = 0u; i < g; ++i, ++seq) {
                    fill_packet(seq, salt, pkt.data(), cfg2.packet_bytes);
                    REQUIRE(is_ok(enc2.add_source_packet(seq, pkt.data())));
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc2, kMetricPendingSize) == 128u);
                RepairHeader hdr{};
                REQUIRE(is_ok(enc2.emit_repair(wire.data(), &hdr, scr2)));
                verify_repair_matches_oracle(hdr, wire, cfg2, salt, enc2.window_start(), seq, rseq++);
            }
            // next_bank MUST be strictly Building (1), with >= 4 full 128-blocks between
            // blk(next_bank.cov_hi) and aligned_end == 4736 (at least 1 interior block unreachable
            // by finish_building_bank()'s old_cov_hi / 2-block right-frontier promotions!).
            REQUIRE(detail::stream_encoder_test_get_metric(enc2, kMetricNextState) == 1u);
            const uint64_t nb_cov_hi = detail::stream_encoder_test_get_metric(enc2, kMetricNextCovHi);
            const uint64_t blk_nb_hi = nb_cov_hi & ~uint64_t{127u};
            REQUIRE(4736u >= blk_nb_hi + 512u);
            const uint64_t rb_before_swap = detail::stream_encoder_test_get_metric(enc2, kMetricRebuildCount);

            REQUIRE(is_ok(detail::stream_encoder_test_swap_to_next_bank(enc2)));
            rseq = enc2.next_repair_seq();

            // Quiet emit on swapped-in Building bank finishes building (0 rebuilds) AND flushes
            // preserved deferred_promote_pending across the interior block -> exact 34 chunks!
            // ([768, 4736) = 31 full 128-blocks + [4736, 4848) = 3 tail chunks (64+32+16) = 34.)
            {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc2.emit_repair(wire.data(), &hdr, scr2)));
                verify_repair_matches_oracle(hdr, wire, cfg2, salt, enc2.window_start(), seq, rseq++);
            }
            REQUIRE(detail::stream_encoder_test_get_metric(enc2, kMetricRebuildCount) == rb_before_swap);
            REQUIRE(enc2.committed_chunk_count() == 34u);
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 5: Sequence Rollover & Wrap-Safe 64-bit Arithmetic (32768, 2^32, 2^48, kStreamMaxSequence)
// ============================================================================
void test_high_sequence_and_rollover() {
    std::printf("[Test 5] Sequence rollovers (32,768, 2^32, 2^48, kStreamMaxSequence)...\n");

    const uint64_t start_seqs[] = {
        32768ull - 275ull,
        (1ull << 32u) - 275ull,
        (1ull << 48u) - 275ull,
        kStreamMaxSequence - 299ull,
    };

    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 512u;  // eff_max_chunk = 128
        cfg.packet_bytes = 259u; // odd S
        cfg.parity_field = field;
        cfg.chunk_schedule = StreamChunkSchedule::Flat256;
        cfg.key_seed = 0x9988u;

        Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;

        for (size_t si = 0u; si < sizeof(start_seqs) / sizeof(start_seqs[0]); ++si) {
            ws.reset();
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            const uint64_t seq0 = start_seqs[si];
            const bool hits_max = (si == 3u);
            const uint32_t count = hits_max ? 300u : 600u;
            const uint64_t salt = 0xF00DCAFE00000000ull ^ seq0;
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            uint64_t rseq = 0u;

            for (uint32_t i = 0u; i < count; ++i) {
                const uint64_t seq = seq0 + i;
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if ((i + 1u) % 19u == 0u || i + 1u == count) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    const uint64_t exp_lo =
                        (i + 1u > cfg.window_size) ? (seq0 + (i + 1u - cfg.window_size)) : seq0;
                    const uint64_t exp_hi = seq + 1u;
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_hi, rseq++);
                }
            }

            if (hits_max) {
                REQUIRE(enc.window_end_exclusive() == kStreamMaxSequence + 1u);
                // Reject kStreamMaxSequence + 1 cleanly!
                REQUIRE(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) ==
                        Status::InvalidArgument);
                // Live encoder must remain intact and emit a valid repair!
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt,
                                             seq0, kStreamMaxSequence + 1u, rseq++);
            }
        }
    }

    // P0-R4-1 / P1-R4-1: Cold cross-coset emit_repair_batch(17) ending right at kStreamMaxSequence
    // across 64-bit super-block / dyadic boundary starts (0xFFFFFFFFFFFFFF00, -80, -C0), covering
    // W in {256, 1024}, GF16 & GF32, Flat256 & DyadicRamp, and both 1T & 4T!
    {
        ThreadPool pool(4u);
        const ParallelForFn pf4 = pool.parallel_for_fn();
        const uint64_t hi_starts[3] = {
            0xFFFFFFFFFFFFFF00ull,
            0xFFFFFFFFFFFFFF80ull,
            0xFFFFFFFFFFFFFFC0ull,
        };
        for (uint32_t W : {256u, 1024u}) {
            for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                for (StreamChunkSchedule sched :
                     {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
                    StreamConfig bcfg{};
                    bcfg.window_size = W;
                    bcfg.packet_bytes = 259u;
                    bcfg.parity_field = field;
                    bcfg.chunk_schedule = sched;
                    bcfg.key_seed = 0x5A5Au;
                    Workspace ws(StreamEncoder::required_workspace_bytes(bcfg));
                    Workspace scr(StreamEncoder::required_scratch_bytes(bcfg));
                    StreamEncoder enc;
                    std::vector<uint8_t> pkt(bcfg.packet_bytes);

                    for (uint64_t seq0 : hi_starts) {
                        for (int use_4t = 0; use_4t < 2; ++use_4t) {
                            ws.reset();
                            REQUIRE(is_ok(enc.reset(bcfg, ws)));
                            const uint64_t salt =
                                0xABCD012300000000ull ^ seq0 ^ (static_cast<uint64_t>(W) << 8u) ^
                                static_cast<uint64_t>(use_4t);
                            for (uint64_t s = seq0;; ++s) {
                                fill_packet(s, salt, pkt.data(), bcfg.packet_bytes);
                                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                                if (s == kStreamMaxSequence) {
                                    break;
                                }
                            }
                            REQUIRE(enc.window_end_exclusive() == kStreamMaxSequence + 1u);
                            REQUIRE(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) ==
                                    Status::InvalidArgument);

                            constexpr uint32_t kBatch = 17u;
                            const size_t wlen = enc.repair_wire_bytes();
                            std::vector<std::vector<uint8_t>> bufs(kBatch, std::vector<uint8_t>(wlen));
                            uint8_t* ptrs[kBatch]{};
                            RepairHeader hdrs[kBatch]{};
                            for (uint32_t k = 0u; k < kBatch; ++k) {
                                ptrs[k] = bufs[k].data();
                            }
                            const Status est = (use_4t != 0)
                                                   ? enc.emit_repair_batch(kBatch, ptrs, hdrs, scr, pf4)
                                                   : enc.emit_repair_batch(kBatch, ptrs, hdrs, scr);
                            REQUIRE(is_ok(est));
                            REQUIRE(enc.next_repair_seq() == kBatch);
                            for (uint32_t k = 0u; k < kBatch; ++k) {
                                verify_repair_matches_oracle(hdrs[k], bufs[k], bcfg, salt,
                                                             seq0, kStreamMaxSequence + 1u, k);
                            }
                        }
                    }
                }
            }
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 6: Multi-Repair emit_repair_batch Crossing Coset & Bank Boundaries
// ============================================================================
void test_emit_repair_batch() {
    std::printf("[Test 6] Multi-repair emit_repair_batch (counts 1..48, coset/bank rollovers)...\n");

    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 512u;
        cfg.packet_bytes = 1408u;
        cfg.parity_field = field;
        cfg.chunk_schedule = StreamChunkSchedule::Flat256;
        cfg.key_seed = 0x31415u;

        Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, ws)));

        const uint64_t salt = 0xABCDEF0123456789ull;
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        const size_t rbytes = enc.repair_wire_bytes();
        uint64_t seq = 17u;  // Unaligned start!
        uint64_t rseq = 0u;

        const uint32_t batch_counts[] = {1u, 7u, 16u, 17u, 32u, 48u};
        for (uint32_t round = 0u; round < 6u; ++round) {
            const uint32_t add_n = (round == 0u) ? 540u : 137u;
            for (uint32_t i = 0u; i < add_n; ++i, ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
            }
            const uint32_t cnt = batch_counts[round];
            std::vector<std::vector<uint8_t>> rbufs(cnt, std::vector<uint8_t>(rbytes));
            std::vector<uint8_t*> rptrs(cnt);
            std::vector<RepairHeader> hdrs(cnt);
            for (uint32_t k = 0u; k < cnt; ++k) {
                rptrs[k] = rbufs[k].data();
            }
            REQUIRE(is_ok(enc.emit_repair_batch(cnt, rptrs.data(), hdrs.data(), scr)));
            for (uint32_t k = 0u; k < cnt; ++k) {
                if (k < 4u || k == cnt - 1u || (k % 15u) == 0u) {
                    verify_repair_matches_oracle(hdrs[k], rbufs[k], cfg, salt,
                                                 enc.window_start(), seq, rseq + k);
                }
            }
            rseq += cnt;
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 7: Differential Cross-ISA Parity (Scalar .. Avx512Gfni) & 4T ThreadPool
// ============================================================================
void test_cross_isa_and_threadpool_parity() {
    std::printf("[Test 7] Cross-ISA bit-exact parity & 4T ThreadPool determinism...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
        IsaLevel::Neon,
    };

    std::vector<IsaLevel> host_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            host_isas.push_back(isa);
        }
    }
    REQUIRE(!host_isas.empty());

    struct IsaCase {
        uint32_t W;
        size_t S;
        StreamParityField field;
        StreamChunkSchedule sched;
    };
    const IsaCase isa_cases[] = {
        { 256u,   73u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
        { 512u, 1408u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp},
        { 512u, 1409u, StreamParityField::GF32, StreamChunkSchedule::Flat256},
        {1024u, 8320u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
    };

    for (size_t ci = 0u; ci < sizeof(isa_cases) / sizeof(isa_cases[0]); ++ci) {
        const IsaCase& tc = isa_cases[ci];
        StreamConfig cfg{};
        cfg.window_size = tc.W;
        cfg.packet_bytes = tc.S;
        cfg.parity_field = tc.field;
        cfg.chunk_schedule = tc.sched;
        cfg.key_seed = 0x5150u + static_cast<uint32_t>(ci);

        const uint64_t salt = 0x1020304050607080ull ^ ci;
        std::vector<std::vector<uint8_t>> scalar_outputs;
        std::vector<RepairHeader> scalar_hdrs;

        for (IsaLevel isa : host_isas) {
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            REQUIRE(get_kernels().isa == isa);

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(tc.S);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            const uint32_t n_pkts = tc.W + 300u;
            size_t out_idx = 0u;

            for (uint32_t i = 0u; i < n_pkts; ++i) {
                const uint64_t seq = 17u + i;
                fill_packet(seq, salt, pkt.data(), tc.S);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if ((i + 1u) % 23u == 0u || i + 1u == n_pkts) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    if (isa == IsaLevel::Scalar) {
                        if (out_idx < 4u || i + 1u == n_pkts) {
                            verify_repair_matches_oracle(hdr, wire, cfg, salt,
                                                         enc.window_start(), seq + 1u, out_idx);
                        }
                        scalar_outputs.push_back(wire);
                        scalar_hdrs.push_back(hdr);
                    } else {
                        REQUIRE(out_idx < scalar_outputs.size());
                        REQUIRE(hdr.win_start == scalar_hdrs[out_idx].win_start);
                        REQUIRE(hdr.win_end_exclusive == scalar_hdrs[out_idx].win_end_exclusive);
                        REQUIRE(hdr.repair_coord == scalar_hdrs[out_idx].repair_coord);
                        REQUIRE(hdr.repair_seq == scalar_hdrs[out_idx].repair_seq);
                        REQUIRE(wire == scalar_outputs[out_idx]);
                    }
                    ++out_idx;
                }
            }
            REQUIRE(out_idx == scalar_outputs.size());
        }
    }

    // 4-thread ThreadPool parallel determinism at S = 8321 (odd), S = 65536 (even), S = 65537 (odd),
    // asserting per-operation multi-thread dispatch specifically around sibling/run merge AND
    // pending_front fft_gf8 inversion (Astra #1058 T2-P1-5)!
    ThreadPool pool(4u);
    struct CountingPF {
        ParallelForFn inner{};
        std::atomic<uint64_t> multi_calls{0u};
        static void fn(void* ctx, size_t b, size_t e, ParallelRangeFn task, void* tctx) noexcept {
            auto* self = static_cast<CountingPF*>(ctx);
            if (e > b + 1u) {
                self->multi_calls.fetch_add(1u, std::memory_order_relaxed);
            }
            self->inner.dispatch(self->inner.user_ctx, b, e, task, tctx);
        }
    };

    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (StreamChunkSchedule sched : {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
            for (size_t S : {size_t{8321u}, size_t{65536u}, size_t{65537u}}) {
                StreamConfig cfg{};
                cfg.window_size = 512u;  // eff_max_chunk = 128
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                cfg.chunk_schedule = sched;
                cfg.key_seed = 0x7777u;

                const uint64_t salt = 0x9988776655443322ull ^ S ^ static_cast<uint64_t>(sched);
                Workspace ws1(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr1(StreamEncoder::required_scratch_bytes(cfg));
                Workspace ws4(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr4(StreamEncoder::required_scratch_bytes(cfg));

                StreamEncoder enc1;
                StreamEncoder enc4;
                REQUIRE(is_ok(enc1.reset(cfg, ws1)));
                REQUIRE(is_ok(enc4.reset(cfg, ws4)));

                CountingPF cpf{};
                cpf.inner = pool.parallel_for_fn();
                const ParallelForFn pf{&CountingPF::fn, &cpf, cpf.inner.num_threads};

                std::vector<uint8_t> pkt(S);
                std::vector<uint8_t> wire1(enc1.repair_wire_bytes());
                std::vector<uint8_t> wire4(enc4.repair_wire_bytes());

                auto check_emit = [&]() {
                    RepairHeader h1{};
                    RepairHeader h4{};
                    REQUIRE(is_ok(enc1.emit_repair(wire1.data(), &h1, scr1)));
                    REQUIRE(is_ok(enc4.emit_repair(wire4.data(), &h4, scr4, pf)));
                    REQUIRE(h1.win_start == h4.win_start);
                    REQUIRE(h1.win_end_exclusive == h4.win_end_exclusive);
                    REQUIRE(h1.repair_coord == h4.repair_coord);
                    REQUIRE(h1.repair_seq == h4.repair_seq);
                    REQUIRE(wire1 == wire4);
                };

                // Phase 1 (Zero-confound 4T merge isolation, Astra #1093 T2-P1-5):
                //   Fill [0, 496), emit rseq=0 (next_bank Empty until rseq >= 10), then add
                //   [496, 512) + advance_window(16) (pf = [0, 128), 0 live tails) and emit rseq=1
                //   to defer promotion of [384, 512). On quiet emit rseq=2 (0 new chunks, 0 retired
                //   chunks, 0 pending_front, 0 live tails, next_bank Empty), ONLY merge_stage_in_place
                //   (DyadicRamp) / merge_run_stages_in_place (Flat256) can dispatch parallel_for!
                uint64_t seq = 0u;
                for (; seq < 496u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), S);
                    REQUIRE(is_ok(enc1.add_source_packet(seq, pkt.data())));
                    REQUIRE(is_ok(enc4.add_source_packet(seq, pkt.data())));
                }
                check_emit();  // rseq = 0
                for (; seq < 512u; ++seq) {
                    fill_packet(seq, salt, pkt.data(), S);
                    REQUIRE(is_ok(enc1.add_source_packet(seq, pkt.data())));
                    REQUIRE(is_ok(enc4.add_source_packet(seq, pkt.data())));
                }
                REQUIRE(is_ok(enc1.advance_window(16u)));
                REQUIRE(is_ok(enc4.advance_window(16u)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc4, kMetricPendingSize) == 128u);
                check_emit();  // rseq = 1 (defers [384, 512) merge!)
                const uint32_t expected_deferred_chunks =
                    (sched == StreamChunkSchedule::DyadicRamp) ? 9u : 13u;
                REQUIRE(enc4.committed_chunk_count() == expected_deferred_chunks);
                REQUIRE(detail::stream_encoder_test_get_metric(enc4, kMetricNextState) == 0u);

                const uint64_t mc_pre_merge = cpf.multi_calls.load(std::memory_order_relaxed);
                check_emit();  // rseq = 2 (pure quiet-emit merge, ZERO folds/tails/pacing!)
                const uint64_t mc_post_merge = cpf.multi_calls.load(std::memory_order_relaxed);
                REQUIRE(enc4.committed_chunk_count() == 6u);
                const uint64_t expected_merge_dispatches =
                    (sched == StreamChunkSchedule::Flat256) ? 1u : 3u;
                REQUIRE(mc_post_merge - mc_pre_merge == expected_merge_dispatches);

                // Phase 2A (Isolated 4T pending_front fft_gf8 with saved_rows == 0, 0 live tails):
                //   Fresh [0, 512), emit rseq=0, advance_window(16) -> pf = [0, 128), ret_end = 16.
                //   At S=8321: 16-row retired fold is ~133 KiB (< 256 KiB -> 0 fold dispatches), so
                //   ONLY fft_gf8 dispatches (exact delta == 1)!
                //   At S>=65536: 16-row retired fold (1) + fft_gf8 (1) -> exact delta == 2!
                ws1.reset();
                ws4.reset();
                REQUIRE(is_ok(enc1.reset(cfg, ws1)));
                REQUIRE(is_ok(enc4.reset(cfg, ws4)));
                for (uint64_t s = 0u; s < 512u; ++s) {
                    fill_packet(s, salt ^ 0xA1u, pkt.data(), S);
                    REQUIRE(is_ok(enc1.add_source_packet(s, pkt.data())));
                    REQUIRE(is_ok(enc4.add_source_packet(s, pkt.data())));
                }
                check_emit();  // rseq = 0
                REQUIRE(is_ok(enc1.advance_window(16u)));
                REQUIRE(is_ok(enc4.advance_window(16u)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc4, kMetricPendingSize) == 128u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc4, kMetricPendingSaved) == 0u);
                const uint64_t mc_pre_pf0 = cpf.multi_calls.load(std::memory_order_relaxed);
                check_emit();  // rseq = 1
                const uint64_t mc_post_pf0 = cpf.multi_calls.load(std::memory_order_relaxed);
                const uint64_t expected_pf0_dispatches = (S >= 65536u) ? 2u : 1u;
                REQUIRE(mc_post_pf0 - mc_pre_pf0 == expected_pf0_dispatches);

                // Phase 2B (Isolated 4T pending_front fft_gf8 with saved_rows == 15 > 0, 0 new chunks):
                //   Fresh [0, 512), emit rseq=0, add 15 packets (win_start = 15, saved_rows = 15,
                //   0 new committed chunks, ret_end = 16, 16 live tails).
                //   At S=8321: 16-row retired fold (~133 KiB) & 16-row live tail (~133 KiB) are BOTH
                //   < 256 KiB (0 dispatches), so ONLY saved_rows > 0 fft_gf8 dispatches (exact == 1)!
                //   At S>=65536: fft_gf8 (1) + 16-row retired fold (1) + 16-row tail (1) -> exact == 3!
                ws1.reset();
                ws4.reset();
                REQUIRE(is_ok(enc1.reset(cfg, ws1)));
                REQUIRE(is_ok(enc4.reset(cfg, ws4)));
                for (uint64_t s = 0u; s < 512u; ++s) {
                    fill_packet(s, salt ^ 0xB2u, pkt.data(), S);
                    REQUIRE(is_ok(enc1.add_source_packet(s, pkt.data())));
                    REQUIRE(is_ok(enc4.add_source_packet(s, pkt.data())));
                }
                check_emit();  // rseq = 0
                for (uint64_t s = 512u; s < 527u; ++s) {
                    fill_packet(s, salt ^ 0xB2u, pkt.data(), S);
                    REQUIRE(is_ok(enc1.add_source_packet(s, pkt.data())));
                    REQUIRE(is_ok(enc4.add_source_packet(s, pkt.data())));
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc4, kMetricPendingSize) == 128u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc4, kMetricPendingSaved) == 15u);
                const uint64_t mc_pre_pf1 = cpf.multi_calls.load(std::memory_order_relaxed);
                check_emit();  // rseq = 1
                const uint64_t mc_post_pf1 = cpf.multi_calls.load(std::memory_order_relaxed);
                const uint64_t expected_pf1_dispatches = (S >= 65536u) ? 3u : 1u;
                REQUIRE(mc_post_pf1 - mc_pre_pf1 == expected_pf1_dispatches);
            }
        }
    }

    std::printf("  -> PASS (%zu ISAs + 4T ThreadPool bit-identical)\n", host_isas.size());
}

// ============================================================================
// Test 8: End-to-End StreamEncoder -> StreamDecoder Recovery Across Capped Windows
// ============================================================================
struct RecoveryCheck {
    uint64_t salt = 0u;
    size_t S = 0u;
    std::vector<uint64_t> recovered;

    static void callback(void* ctx, uint64_t seq, const uint8_t* data, size_t bytes) noexcept {
        auto* self = static_cast<RecoveryCheck*>(ctx);
        REQUIRE(bytes == self->S);
        std::vector<uint8_t> expected(self->S);
        fill_packet(seq, self->salt, expected.data(), self->S);
        REQUIRE(std::memcmp(data, expected.data(), self->S) == 0);
        self->recovered.push_back(seq);
    }
};

void test_end_to_end_decoder_recovery() {
    std::printf("[Test 8] End-to-end StreamEncoder -> StreamDecoder recovery (W=256, 512, 1024)...\n");

    struct E2ECase {
        uint32_t W;
        uint32_t E;
        size_t S;
        StreamParityField field;
        StreamChunkSchedule sched;
    };
    const E2ECase cases[] = {
        { 256u,  32u, 1408u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
        { 256u,  48u, 1409u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
        { 512u,  64u, 1408u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
        { 512u,  96u,  777u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
        {1024u, 128u, 1408u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
        {1024u,  80u, 8192u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp},
    };

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const E2ECase& tc = cases[ci];
        StreamConfig cfg{};
        cfg.window_size = tc.W;
        cfg.packet_bytes = tc.S;
        cfg.parity_field = tc.field;
        cfg.chunk_schedule = tc.sched;
        cfg.key_seed = 0xE2E0u + static_cast<uint32_t>(ci);

        Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

        StreamEncoder enc;
        StreamDecoder dec;
        const uint64_t salt = 0xBEEF000000000000ull ^ (ci * 7919ull);
        RecoveryCheck rec{salt, tc.S, {}};
        REQUIRE(is_ok(enc.reset(cfg, enc_ws)));
        REQUIRE(is_ok(dec.reset(cfg, dec_ws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));

        // Unaligned start seq = 17, stream across > 2*W packets with 2 bursts of size E/2 + random drops!
        const uint64_t seq0 = 17u;
        const uint64_t total_src = static_cast<uint64_t>(tc.W) * 2u + 130u;
        const uint64_t b1_lo = seq0 + tc.W / 2u + 23u;
        const uint64_t b1_hi = b1_lo + tc.E / 2u;
        const uint64_t b2_lo = seq0 + tc.W + tc.W / 3u + 11u;
        const uint64_t b2_hi = b2_lo + tc.E;

        std::vector<uint8_t> pkt(tc.S);
        std::vector<uint8_t> wire(enc.repair_wire_bytes());
        std::vector<uint64_t> expected_lost;

        for (uint64_t i = 0u; i < total_src; ++i) {
            const uint64_t seq = seq0 + i;
            fill_packet(seq, salt, pkt.data(), tc.S);
            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));

            const bool dropped = (seq >= b1_lo && seq < b1_hi) || (seq >= b2_lo && seq < b2_hi);
            if (dropped) {
                expected_lost.push_back(seq);
            } else {
                REQUIRE(is_ok(dec.add_source_packet(seq, pkt.data(), dec_scr)));
            }

            if (seq == b1_hi + 25u) {
                for (uint32_t r = 0u; r < tc.E / 2u; ++r) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, enc_scr)));
                    REQUIRE(is_ok(dec.add_repair_packet(hdr, wire.data(), wire.size(), dec_scr)));
                }
            }
            if (seq == b2_hi + 31u) {
                for (uint32_t r = 0u; r < tc.E; ++r) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, enc_scr)));
                    REQUIRE(is_ok(dec.add_repair_packet(hdr, wire.data(), wire.size(), dec_scr)));
                }
            }
        }

        REQUIRE(rec.recovered == expected_lost);
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 0: [M2-PGO-3A] Concurrent First-Initialization Warmup in reset()
//         MUST run FIRST in main() on a fresh process BEFORE any active_isa(),
//         get_kernels(), gf16_log_exp_tables(), reset(), or emit_repair() call
//         so Clang TSan genuinely races concurrent first-publication!
// ============================================================================
void test_concurrent_reset_first_init() {
    std::printf("[Test 0] [M2-PGO-3A] Concurrent 4-thread first-init reset() warmup (fresh process)...\n");

    StreamConfig cfg{};
    cfg.window_size = 128u;
    cfg.packet_bytes = 1200u;
    cfg.parity_field = StreamParityField::GF16;
    const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
    const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
    REQUIRE(req_ws > 0u && req_scr > 0u);

    constexpr size_t kThreads = 4u;
    std::atomic<size_t> ready{0u};
    std::atomic<bool> go{false};
    std::atomic<uint32_t> ok_cnt{0u};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (size_t idx = 0u; idx < kThreads; ++idx) {
        threads.emplace_back([&, idx]() {
            Workspace ws(req_ws);
            Workspace scr(req_scr);
            StreamEncoder enc;
            StreamConfig lc = cfg;
            lc.key_seed = static_cast<uint32_t>(0x3A00u + idx);
            std::vector<uint8_t> pkt(lc.packet_bytes, static_cast<uint8_t>(0x41u + idx));

            // Synchronize all 4 threads immediately before first-ever enc.reset()!
            ready.fetch_add(1u, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            REQUIRE(is_ok(enc.reset(lc, ws)));
            for (uint64_t s = 0u; s < 32u; ++s) {
                pkt[0] = static_cast<uint8_t>(s);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            RepairHeader hdr{};
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            REQUIRE(hdr.win_start == 0u && hdr.win_end_exclusive == 32u && hdr.repair_seq == 0u);
            ok_cnt.fetch_add(1u, std::memory_order_relaxed);
        });
    }

    while (ready.load(std::memory_order_acquire) < kThreads) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (std::thread& t : threads) {
        t.join();
    }
    REQUIRE(ok_cnt.load(std::memory_order_relaxed) == kThreads);
    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 9: [M2-PGO-3A + 3C] Reset Failure Atomicity & W = 128..256 next_bank
//         Minority-Suffix Pacing, Zero-Rebuild Rollover, Full Cartesian Phases & Wraps
// ============================================================================
void test_small_window_next_bank_and_reset_warmup() {
    std::printf("[Test 9] [M2-PGO-3A + 3C] Reset atomicity & W=128..256 next_bank pacing/wrap/phases...\n");

    // 9A. [M2-PGO-3A]: Failure atomicity on invalid config & WorkspaceTooSmall
    //     (leaves caller ws.used() & live encoder intact; 0 B extra arena).
    {
        StreamConfig cfg{};
        cfg.window_size = 128u;
        cfg.packet_bytes = 1200u;
        cfg.parity_field = StreamParityField::GF16;
        const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
        const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
        REQUIRE(req_ws > 0u && req_scr > 0u);

        Workspace live_ws(req_ws);
        Workspace live_scr(req_scr);
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, live_ws)));
        const uint64_t salt = 0x3A3C000011223344ull;
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        for (uint64_t s = 0u; s < 24u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        StreamConfig bad_cfg = cfg;
        bad_cfg.window_size = 8u;
        Workspace probe_ws(req_ws);
        REQUIRE(probe_ws.alloc_bytes(19u, 1u) != nullptr);
        const size_t used_before = probe_ws.used();
        REQUIRE(enc.reset(bad_cfg, probe_ws) == Status::InvalidArgument);
        REQUIRE(probe_ws.used() == used_before);
        Workspace small_ws(req_ws / 2u);
        REQUIRE(small_ws.alloc_bytes(13u, 1u) != nullptr);
        const size_t small_used_before = small_ws.used();
        REQUIRE(enc.reset(cfg, small_ws) == Status::WorkspaceTooSmall);
        REQUIRE(small_ws.used() == small_used_before);
        REQUIRE(enc.window_start() == 0u && enc.window_end_exclusive() == 24u);
        std::vector<uint8_t> wire(enc.repair_wire_bytes());
        RepairHeader hdr{};
        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, live_scr)));
        verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 24u, 0u);
    }

    // 9B. [M2-PGO-3C]: Verify W <= 127 (incl. W=64, W=127) keeps use_next_bank DISABLED,
    //     while W = 128 and W = 256 enable use_next_bank with strict minority-suffix threshold <= 6
    //     (Empty for rseq=0..9 [rem_after=15..6], Building at rseq=10 [rem_after=5], 0-rebuild rollover)!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        // W = 64 and W = 127 MUST keep next_bank permanently Empty.
        for (uint32_t W_off : {64u, 127u}) {
            StreamConfig cfg{};
            cfg.window_size = W_off;
            cfg.packet_bytes = 256u;
            cfg.parity_field = field;
            cfg.key_seed = 0x3C00u + W_off;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            const uint64_t salt = 0x3C010000ull ^ W_off ^ static_cast<uint64_t>(field);
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            for (uint64_t s = 0u; s < W_off; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            for (uint32_t r = 0u; r < 16u; ++r) {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 0u);
                if (r == 0u || r == 15u) {
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, W_off, r);
                }
            }
            REQUIRE(detail::stream_encoder_test_swap_to_next_bank(enc) == Status::InvalidArgument);
        }

        // W = 128 (eff_max_chunk=16, base_chunks=8), W = 256 default (eff_max_chunk=64, base_chunks=4),
        // and W = 256 max_chunk_size=16 (base_chunks=16): ALL MUST respect threshold <= 6!
        struct PacingCase {
            uint32_t W;
            uint32_t max_chunk;
            size_t S;
        };
        const PacingCase pcases[] = {
            {128u, 256u, 1200u},
            {256u, 256u, 1408u},
            {256u,  16u, 1408u},
        };
        for (const PacingCase& pc : pcases) {
            StreamConfig cfg{};
            cfg.window_size = pc.W;
            cfg.max_chunk_size = pc.max_chunk;
            cfg.packet_bytes = pc.S;
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg.key_seed = 0x3C10u + pc.W + pc.max_chunk;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            const uint64_t salt = 0x3C220000ull ^ pc.W ^ pc.max_chunk ^ static_cast<uint64_t>(field);
            std::vector<uint8_t> pkt(pc.S);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            for (uint64_t s = 0u; s < pc.W; ++s) {
                fill_packet(s, salt, pkt.data(), pc.S);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }

            uint64_t rb0 = 0u;
            for (uint32_t r = 0u; r < 18u; ++r) {
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, pc.W, r);
                const uint64_t next_st = detail::stream_encoder_test_get_metric(enc, kMetricNextState);
                if (r == 0u) {
                    rb0 = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                    REQUIRE(rb0 == 1u);
                }
                if (r <= 9u) {
                    // Minority-suffix cap: rem_after in [6..15] >= 6 -> next_bank MUST stay Empty!
                    REQUIRE(next_st == 0u);
                } else if (r == 10u) {
                    // First suffix slot: rem_after == 5 < 6 -> next_bank MUST begin Building!
                    REQUIRE(next_st == 1u);
                } else if (r <= 14u) {
                    REQUIRE(next_st != 0u);
                } else if (r == 15u) {
                    // Rollover swapped next_bank -> active_bank (Ready) and invalidated old next_bank!
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                    REQUIRE(next_st == 0u);
                } else {
                    // Batch-1 slots r=16..17 MUST run with ZERO rollover rebuild!
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb0);
                }
            }
        }
    }

    // 9C. Full Cartesian multi-phase sliding-window & multi-bank rollover oracle stress:
    //     Independently sweeps W in {128, 129, 192, 256} x {GF16, GF32} x {Flat256, DyadicRamp}
    //     across phases {0, 1, 7, 15} (+ {16, 31, 63} for W=256) with compact odd S=67, PLUS
    //     full-MTU S=1200 (W=128) & S=1408 (W=256) across all 4 (field, sched) combinations!
    //     Derives expected_win_start strictly from test inputs (Astra #1326 P1-2 & P1-4).
    {
        auto run_phase_case = [](uint32_t W, size_t S, StreamParityField field,
                                 StreamChunkSchedule sched, uint32_t phase, uint32_t seed_id) {
            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = S;
            cfg.parity_field = field;
            cfg.chunk_schedule = sched;
            cfg.key_seed = 0x3C40u + seed_id;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            const uint64_t salt = 0x3C440000ull ^ (static_cast<uint64_t>(seed_id) * 65537ull);
            std::vector<uint8_t> pkt(S);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());

            uint64_t seq = 0u;
            uint64_t rseq = 0u;
            const uint32_t warmup = W + 64u + phase;
            for (uint32_t i = 0u; i < warmup; ++i, ++seq) {
                fill_packet(seq, salt, pkt.data(), S);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if (i >= phase && ((i - phase + 1u) % 4u == 0u)) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    ++rseq;
                }
            }
            const uint64_t rb_warm = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
            // P1-10: Ensure banked path actually executed (never silently routed to E1!).
            REQUIRE(rb_warm >= 1u);

            // Stream 256 more packets (64 repairs = 4 full 16-slot bank rollovers) checking every oracle!
            for (uint32_t i = 0u; i < 256u; ++i, ++seq) {
                fill_packet(seq, salt, pkt.data(), S);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if ((i + 1u) % 4u == 0u) {
                    const uint64_t exp_end = seq + 1u;
                    const uint64_t exp_lo = exp_end - static_cast<uint64_t>(W);
                    REQUIRE(enc.window_start() == exp_lo);
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq++);
                }
            }
            // Zero steady-state rollover rebuilds across all 4 bank rollovers!
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_warm);
        };

        uint32_t sid = 0u;
        for (uint32_t W : {128u, 129u, 192u, 256u}) {
            // P1-10: Use S = 195 (> 128) for W = 128 so banked W = 128 phase sweep executes
            // (W <= 128 && S <= 128 routes to W-5 E1 direct-Cauchy!).
            const size_t small_s = (W <= 128u) ? 195u : 67u;
            for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                for (StreamChunkSchedule sched : {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
                    for (uint32_t ph : {0u, 1u, 7u, 15u}) {
                        run_phase_case(W, small_s, field, sched, ph, sid++);
                    }
                    if (W == 256u) {
                        for (uint32_t ph : {16u, 31u, 63u}) {
                            run_phase_case(W, small_s, field, sched, ph, sid++);
                        }
                    }
                }
            }
        }
        // Full-MTU S = 1200 (W = 128) & S = 1408 (W = 256) across all 4 (field, sched) combos:
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (StreamChunkSchedule sched : {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
                for (uint32_t ph : {0u, 1u, 15u}) {
                    run_phase_case(128u, 1200u, field, sched, ph, sid++);
                    run_phase_case(256u, 1408u, field, sched, ph, sid++);
                }
            }
        }
    }

    // 9D. W = 128 & W = 256 deep 32,768 coordinate wrap (folding post-wrap leaves/chunks into
    //     next_bank and swapping next_bank -> active_bank), kStreamMaxSequence ceiling + rejection,
    //     and repair_seq UINT64_MAX saturation (Astra #1326 P1-2 & P1-3)!
    for (uint32_t W : {128u, 256u}) {
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = 257u;  // odd S
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg.key_seed = 0x3C90u + W;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;

            // (i) Deep 32,768 coordinate wrap: stream from 32768 - W - 19 through 32768 + W + 80
            //     so multiple post-wrap leaves/chunks commit, fold into next_bank, and swap banks!
            {
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                const uint64_t s0 = 32768ull - static_cast<uint64_t>(W) - 19u;
                const uint64_t s_last = 32768ull + static_cast<uint64_t>(W) + 80u;
                const uint64_t salt = 0x3C990000ull ^ s0 ^ W ^ static_cast<uint64_t>(field);
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> wire(enc.repair_wire_bytes());
                uint64_t rseq = 0u;
                uint64_t rb_post_warm = 0u;
                bool captured_rb = false;
                for (uint64_t s = s0; s <= s_last; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    const uint64_t ingested = (s - s0) + 1u;
                    const uint64_t exp_end = s + 1u;
                    const uint64_t exp_lo = (ingested > W) ? (exp_end - W) : s0;
                    REQUIRE(enc.window_start() == exp_lo);
                    if ((ingested % 4u) == 0u) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq++);
                        if (!captured_rb && s >= 32768ull) {
                            rb_post_warm = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                            captured_rb = true;
                        }
                    }
                }
                REQUIRE(captured_rb);
                // Zero rollover rebuilds across post-32,768 next_bank -> active_bank swaps!
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_post_warm);
            }

            // (ii) kStreamMaxSequence ceiling: stream up to kStreamMaxSequence (crossing rollovers),
            //      verify kStreamMaxSequence + 1 rejection, and emit 20 repairs across a promoted-bank
            //      rollover at win_end == kStreamMaxSequence + 1!
            {
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                const uint64_t s0 = kStreamMaxSequence - static_cast<uint64_t>(W) - 83u;
                const uint64_t salt = 0x3CAA0000ull ^ s0 ^ W ^ static_cast<uint64_t>(field);
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> wire(enc.repair_wire_bytes());
                uint64_t rseq = 0u;
                for (uint64_t s = s0; s <= kStreamMaxSequence; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    const uint64_t ingested = (s - s0) + 1u;
                    const uint64_t exp_end = s + 1u;
                    const uint64_t exp_lo = (ingested > W) ? (exp_end - W) : s0;
                    REQUIRE(enc.window_start() == exp_lo);
                    if ((ingested % 4u) == 0u) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq++);
                    }
                }
                REQUIRE(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) == Status::InvalidArgument);
                const uint64_t exp_end = kStreamMaxSequence + 1u;
                const uint64_t exp_lo = exp_end - W;
                REQUIRE(enc.window_start() == exp_lo);
                const uint64_t rb_ceil = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                for (uint32_t r = 0u; r < 20u; ++r) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq++);
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_ceil);
            }

            // (iii) repair_seq saturation across final coset boundary up to UINT64_MAX (kMaxCosetBatchId guard):
            ws.reset();
            REQUIRE(is_ok(enc.reset(cfg, ws)));
            const uint64_t salt = 0x3CFF0000ull ^ W ^ static_cast<uint64_t>(field);
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            for (uint64_t s = 0u; s < W; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            const uint64_t r_start = std::numeric_limits<uint64_t>::max() - 20u;
            REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(enc, r_start)));
            for (uint64_t step = 0u; step <= 20u; ++step) {
                const uint64_t cur_r = r_start + step;
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, W, cur_r);
            }
            RepairHeader overflow_hdr{};
            REQUIRE(enc.emit_repair(wire.data(), &overflow_hdr, scr) == Status::CapacityExceeded);
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 10: Wave C-2.5 Track 4A-2 (W-3) — Zero-Bloat Non-Tiny WS (+0 B),
//          Mixed 1T <-> 4T Same-Instance Differential Oracle, W=4096 Batch-64
//          Zero-Rollover-Rebuild (rb == 1), W3-ZM GF16/GF32 Low-Rate & Small-G
// ============================================================================
void test_w3_zero_merge_superblock_and_pacing() {
    std::printf("[Test 10] [W-3] +0 B non-tiny WS, mixed 1T<->4T oracle, W=4096 batch-64 rb==1, low-rate/small-G...\n");

    // 10A. Exact +0 B non-tiny workspace pins (P1-3: sizeof(Impl)==768, sizeof(CosetBank)==176).
    {
        StreamConfig c128{};
        c128.window_size = 128u;
        c128.packet_bytes = 1200u;
        c128.parity_field = StreamParityField::GF16;
        const size_t ws128 = StreamEncoder::required_workspace_bytes(c128);
        REQUIRE(ws128 > 0u);

        StreamConfig c1024{};
        c1024.window_size = 1024u;
        c1024.packet_bytes = 1200u;
        c1024.parity_field = StreamParityField::GF16;
        const size_t ws1024_16 = StreamEncoder::required_workspace_bytes(c1024);
        c1024.parity_field = StreamParityField::GF32;
        const size_t ws1024_32 = StreamEncoder::required_workspace_bytes(c1024);
        REQUIRE(ws1024_16 > 0u && ws1024_32 > 0u);

        StreamConfig c4096{};
        c4096.window_size = 4096u;
        c4096.packet_bytes = 1200u;
        c4096.parity_field = StreamParityField::GF16;
        const size_t ws4096_16 = StreamEncoder::required_workspace_bytes(c4096);
        c4096.parity_field = StreamParityField::GF32;
        const size_t ws4096_32 = StreamEncoder::required_workspace_bytes(c4096);
        REQUIRE(ws4096_16 > 0u && ws4096_32 > 0u);

        const size_t scr128 = StreamEncoder::required_scratch_bytes(c128);
        c1024.parity_field = StreamParityField::GF16;
        const size_t scr1024_16 = StreamEncoder::required_scratch_bytes(c1024);
        c1024.parity_field = StreamParityField::GF32;
        const size_t scr1024_32 = StreamEncoder::required_scratch_bytes(c1024);
        c4096.parity_field = StreamParityField::GF16;
        const size_t scr4096_16 = StreamEncoder::required_scratch_bytes(c4096);
        c4096.parity_field = StreamParityField::GF32;
        const size_t scr4096_32 = StreamEncoder::required_scratch_bytes(c4096);
        StreamConfig c1024_big{};
        c1024_big.window_size = 1024u;
        c1024_big.packet_bytes = 16384u;
        c1024_big.parity_field = StreamParityField::GF16;
        const size_t scr1024_big = StreamEncoder::required_scratch_bytes(c1024_big);
        REQUIRE(scr128 > 0u && scr1024_16 > 0u && scr1024_32 > 0u &&
                scr4096_16 > 0u && scr4096_32 > 0u && scr1024_big > 0u);

        if constexpr (sizeof(void*) == 8u && sizeof(size_t) == 8u) {
            REQUIRE(ws128 == 308288u);
            REQUIRE(ws1024_16 == 1764160u);
            REQUIRE(ws1024_32 == 1764160u);
            REQUIRE(ws4096_16 == 5825344u);
            REQUIRE(ws4096_32 == 5825344u);
            REQUIRE(scr128 == 41024u);
            REQUIRE(scr1024_16 == 41024u);
            REQUIRE(scr1024_32 == 41024u);
            REQUIRE(scr4096_16 == 102464u);
            REQUIRE(scr4096_32 == 102464u);
            REQUIRE(scr1024_big == 284736u);
        }
    }

    // 10B. Mixed 1T <-> 4T same-instance differential oracle across S in {1200, 65536},
    //      GF16 & GF32, Flat256 & DyadicRamp, and all 5 max_chunk_size values {16..256},
    //      specifically exercising cur_log==4 <-> cur_log>4 sibling merges, right-spine un-merge
    //      (ret_end = 32, win_start = 25), saved_rows == 0 & > 0, and bank rollovers!
    {
        ThreadPool pool(4u);
        const ParallelForFn pf4 = pool.parallel_for_fn();

        struct MixCase {
            uint32_t W;
            size_t S;
            uint32_t max_chunk;
            StreamParityField field;
            StreamChunkSchedule sched;
        };
        const MixCase cases[] = {
            { 512u,  1200u,  16u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            { 512u,  1200u,  32u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
            { 512u,  1200u,  64u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp},
            { 512u,  1200u, 128u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            {1024u,  1200u, 256u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp},
            {1024u,  1200u, 256u, StreamParityField::GF32, StreamChunkSchedule::Flat256},
            { 512u, 65536u, 128u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            { 512u, 65536u, 128u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
        };

        for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const MixCase& tc = cases[ci];
            StreamConfig cfg{};
            cfg.window_size = tc.W;
            cfg.packet_bytes = tc.S;
            cfg.max_chunk_size = tc.max_chunk;
            cfg.parity_field = tc.field;
            cfg.chunk_schedule = tc.sched;
            cfg.key_seed = static_cast<uint32_t>(0x10B0u + ci * 17u);

            const uint64_t salt = 0x10B1000000000000ull ^ (static_cast<uint64_t>(ci) * 0x9E3779B9ull);
            Workspace ws_mix(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr_mix(StreamEncoder::required_scratch_bytes(cfg));
            Workspace ws_ref(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr_ref(StreamEncoder::required_scratch_bytes(cfg));

            StreamEncoder enc_mix;
            StreamEncoder enc_ref;
            REQUIRE(is_ok(enc_mix.reset(cfg, ws_mix)));
            REQUIRE(is_ok(enc_ref.reset(cfg, ws_ref)));

            std::vector<uint8_t> pkt(tc.S);
            const size_t rbytes = enc_mix.repair_wire_bytes();
            std::vector<uint8_t> w_mix(rbytes);
            std::vector<uint8_t> w_ref(rbytes);
            uint64_t seq = 17u;  // Unaligned start exercises nonzero shift8!
            uint64_t rseq = 0u;

            auto emit_both = [&](bool use_4t, bool check_oracle, uint64_t exp_end) {
                RepairHeader hm{};
                RepairHeader hr{};
                if (use_4t) {
                    REQUIRE(is_ok(enc_mix.emit_repair(w_mix.data(), &hm, scr_mix, pf4)));
                } else {
                    REQUIRE(is_ok(enc_mix.emit_repair(w_mix.data(), &hm, scr_mix)));
                }
                REQUIRE(is_ok(enc_ref.emit_repair(w_ref.data(), &hr, scr_ref)));
                REQUIRE(hm.win_start == hr.win_start);
                REQUIRE(hm.win_end_exclusive == hr.win_end_exclusive);
                REQUIRE(hm.repair_seq == hr.repair_seq);
                REQUIRE(hm.repair_coord == hr.repair_coord);
                REQUIRE(w_mix == w_ref);
                if (check_oracle) {
                    verify_repair_matches_oracle(hm, w_mix, cfg, salt,
                                                 enc_mix.window_start(), exp_end, rseq);
                }
                ++rseq;
            };

            // Phase 1: Interleave 1T and 4T across partial blocks, promotions, and full window!
            const uint32_t total_steps = (tc.S >= 65536u) ? (tc.W + 190u) : (tc.W + 340u);
            const uint32_t emit_stride = (tc.S >= 65536u) ? 29u : 11u;
            uint32_t emit_idx = 0u;
            for (uint32_t i = 0u; i < total_steps; ++i, ++seq) {
                fill_packet(seq, salt, pkt.data(), tc.S);
                REQUIRE(is_ok(enc_mix.add_source_packet(seq, pkt.data())));
                REQUIRE(is_ok(enc_ref.add_source_packet(seq, pkt.data())));
                if ((i + 1u) % emit_stride == 0u || i + 1u == total_steps) {
                    // Alternate 1T -> 4T -> 4T -> 1T -> 1T -> 4T to stress every cur_log transition!
                    const bool use_4t = ((emit_idx % 3u) == 1u) || ((emit_idx % 5u) == 0u);
                    const bool check_orc = (tc.S <= 1200u)
                                               ? ((emit_idx < 6u) || (i + 1u == total_steps))
                                               : (emit_idx == 0u || i + 1u == total_steps);
                    emit_both(use_4t, check_orc, seq + 1u);
                    ++emit_idx;
                }
            }

            // Phase 2: Explicit right-spine un-merge on a cur_log > 4 pending_front
            //          (advance_window by +25 into aligned front -> ret_end = base + 32, win_start = base + 25!).
            const uint64_t c_begin = enc_mix.committed_begin();
            if (c_begin + 40u < seq) {
                const uint64_t target = c_begin + 25u;
                REQUIRE(is_ok(enc_mix.advance_window(target)));
                REQUIRE(is_ok(enc_ref.advance_window(target)));
                emit_both(/*use_4t=*/false, /*check_oracle=*/true, seq);
                emit_both(/*use_4t=*/true, /*check_oracle=*/false, seq);
            }
        }

        // Phase 2B: Targeted Branch B (cur_log == 7 > 4) right-spine un-merge with saved_rows == 0
        //           AND saved_rows == 25 > leaf_row (exercises fold_scratch straddling leaf path!).
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (size_t S : {size_t{1200u}, size_t{8321u}}) {
                StreamConfig cfg{};
                cfg.window_size = 512u;
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                cfg.chunk_schedule = StreamChunkSchedule::Flat256;
                cfg.key_seed = 0x10B9u + static_cast<uint32_t>(S);
                const uint64_t salt = 0x10B90000ull ^ S ^ static_cast<uint64_t>(field);
                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                std::vector<uint8_t> pkt(S);
                std::vector<uint8_t> wire(stream_repair_wire_bytes(S, field));

                // (a) saved_rows == 0, ret_end = 32, win_start = 25 (right-spine [0,32) -> [0,16)+[16,32)):
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                for (uint64_t s = 0u; s < 512u; ++s) {
                    fill_packet(s, salt, pkt.data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                REQUIRE(is_ok(enc.advance_window(25u)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 128u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSaved) == 0u);
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 25u, 512u, 1u);

                // (b) saved_rows == 25 > leaf_row (16), ret_end = 32, win_start = 25 (fold_scratch path!):
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                for (uint64_t s = 0u; s < 512u; ++s) {
                    fill_packet(s, salt ^ 1u, pkt.data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                for (uint64_t s = 512u; s < 537u; ++s) {
                    fill_packet(s, salt ^ 1u, pkt.data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 128u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSaved) == 25u);
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt ^ 1u, 25u, 537u, 1u);

                // (c) ret_end == pf_end (win_start = 121, saved_rows == 121 > leaf_row == 112):
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                for (uint64_t s = 0u; s < 512u; ++s) {
                    fill_packet(s, salt ^ 2u, pkt.data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                for (uint64_t s = 512u; s < 633u; ++s) {
                    fill_packet(s, salt ^ 2u, pkt.data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 128u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSaved) == 121u);
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt ^ 2u, 121u, 633u, 1u);
            }
        }
    }

    // 10C. W = 4096 batch-64 zero-rollover-rebuild test (P1-4 strict `>` 50% at rem_after == 0):
    //      Emit two full 64-repair batches back-to-back -> rebuild_count MUST stay == 1!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (StreamChunkSchedule sched : {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
            StreamConfig cfg{};
            cfg.window_size = 4096u;
            cfg.packet_bytes = 1200u;
            cfg.parity_field = field;
            cfg.chunk_schedule = sched;
            cfg.key_seed = 0x10C0u + static_cast<uint32_t>(field) * 16u + static_cast<uint32_t>(sched);

            const uint64_t salt = 0x10C00000ull ^ cfg.key_seed;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 4096u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }

            const size_t rbytes = enc.repair_wire_bytes();
            std::vector<std::vector<uint8_t>> rbufs(64u, std::vector<uint8_t>(rbytes));
            std::vector<uint8_t*> rptrs(64u);
            std::vector<RepairHeader> hdrs(64u);
            for (uint32_t k = 0u; k < 64u; ++k) {
                rptrs[k] = rbufs[k].data();
            }

            // Batch 1 (rseq = 0..63): initial active_bank rebuild (rb == 1), paces next_bank to Ready & swaps!
            REQUIRE(is_ok(enc.emit_repair_batch(64u, rptrs.data(), hdrs.data(), scr)));
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
            verify_repair_matches_oracle(hdrs[0], rbufs[0], cfg, salt, 0u, 4096u, 0u);
            verify_repair_matches_oracle(hdrs[63], rbufs[63], cfg, salt, 0u, 4096u, 63u);

            // Batch 2 (rseq = 64..127): runs on swapped-in bank, paces bank 2, swaps -> STILL rb == 1!
            REQUIRE(is_ok(enc.emit_repair_batch(64u, rptrs.data(), hdrs.data(), scr)));
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
            verify_repair_matches_oracle(hdrs[0], rbufs[0], cfg, salt, 0u, 4096u, 64u);
            verify_repair_matches_oracle(hdrs[63], rbufs[63], cfg, salt, 0u, 4096u, 127u);
        }
    }

    // 10D. W3-ZM GF16 & GF32 steady-state (r = 0.25), low-rate (r = 0.05..0.0625), and small-G
    //      (P1-4 W = 1024, G = 16 / 64) rollover oracle + zero-rebuild verification!
    {
        struct ZmCase {
            uint32_t W;
            uint32_t max_chunk;
            uint32_t emit_every;
            uint32_t stream_extra;
            StreamParityField field;
            bool check_zero_rollover_rb;
        };
        const ZmCase zcases[] = {
            {1024u, 256u,  4u, 320u, StreamParityField::GF16, true},
            {1024u, 256u,  4u, 320u, StreamParityField::GF32, true},
            {1024u, 256u, 16u, 512u, StreamParityField::GF16, false},  // r = 0.0625 low rate
            {1024u, 256u, 20u, 520u, StreamParityField::GF32, false},  // r = 0.05 low rate
            {1024u,  16u,  4u, 256u, StreamParityField::GF16, true},   // P1-4 small-G guardrail
            {1024u,  64u,  4u, 256u, StreamParityField::GF32, true},   // P1-4 small-G guardrail
            {4096u, 256u,  4u, 512u, StreamParityField::GF16, true},   // 2 full M=4 64-slot rollovers
            {4096u, 256u,  4u, 512u, StreamParityField::GF32, true},   // 2 full M=4 64-slot rollovers
        };

        for (size_t ci = 0u; ci < sizeof(zcases) / sizeof(zcases[0]); ++ci) {
            const ZmCase& tc = zcases[ci];
            StreamConfig cfg{};
            cfg.window_size = tc.W;
            cfg.packet_bytes = 1200u;
            cfg.max_chunk_size = tc.max_chunk;
            cfg.parity_field = tc.field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg.key_seed = static_cast<uint32_t>(0x10D0u + ci * 13u);

            const uint64_t salt = 0x10D0000000000000ull ^ ci;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            uint64_t seq = 0u;
            uint64_t rseq = 0u;
            const uint32_t warmup = tc.W + 256u;
            for (uint32_t i = 0u; i < warmup; ++i, ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if ((i + 1u) % tc.emit_every == 0u) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    ++rseq;
                }
            }
            const uint64_t rb_warm = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);

            for (uint32_t i = 0u; i < tc.stream_extra; ++i, ++seq) {
                fill_packet(seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                if ((i + 1u) % tc.emit_every == 0u) {
                    const uint64_t exp_end = seq + 1u;
                    const uint64_t exp_lo = exp_end - tc.W;
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    if (tc.W <= 1024u || (rseq % 16u) == 0u || (rseq % 16u) == 15u) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq);
                    }
                    ++rseq;
                }
            }
            if (tc.check_zero_rollover_rb) {
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_warm);
            }
        }
    }

    // 10E. P1-6 & P1-7 Mutation-Kill Invariants:
    //      (a) 1T W3-ZM keeps cur_log == 4 on W=1024 GF16 & GF32 (never merges to cur_log=8 on 1T);
    //      (b) Both Branch A (1T) and Branch B (4T) revert the immediate 16-row s_front survivor
    //          to RAW (cur_log == 0) immediately after pending_front materialization;
    //      (c) P1-4 eff_max_chunk >= 128 pacing gate: W=1024, G=64 with 2 super-blocks starts
    //          next_bank at threshold = 4 (rem_after == 3), NOT expanded threshold = 8 (rem_after == 7),
    //          across both Flat256 and DyadicRamp (contrasted with G=256 starting at rem_after == 7);
    //      (d) P1-6 one-block rollover exception: both drain_evict has_written == 0 reset with
    //          rem_folds == 1 (W=256, G=16, S=257) AND empty-bank f_init == 1 at rem_after == 0
    //          complete via single overwrite fold with ZERO rebuild_count increment!
    {
        ThreadPool pool(4u);
        const ParallelForFn pf4 = pool.parallel_for_fn();

        // (a) 1T W3-ZM cur_log == 4 invariant across GF16 & GF32, BOTH full-window AND
        //     incremental emit-then-promote across Flat256 & DyadicRamp (P1-R2-3 Gap (a):
        //     kills mutants that force full 1T merges in merge_two_siblings or Flat256 promotion!).
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1200u;
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));
            std::vector<uint8_t> pkt(cfg.packet_bytes, 0x42u);
            for (uint64_t s = 0u; s < 1024u; ++s) {
                pkt[0] = static_cast<uint8_t>(s);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            RepairHeader hdr{};
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            REQUIRE(enc.committed_chunk_count() == 4u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricFrontCurLog) == 4u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricMaxChunkCurLog) == 4u);

            for (StreamChunkSchedule sched : {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
                cfg.chunk_schedule = sched;
                const uint64_t salt = 0x10EA0000ull ^ static_cast<uint64_t>(field) ^
                                      (static_cast<uint64_t>(sched) << 8u);
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                for (uint64_t s = 0u; s < 16u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 16u, 0u);
                for (uint64_t s = 16u; s < 256u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 256u, 1u);
                REQUIRE(enc.committed_chunk_count() == 1u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricFrontCurLog) == 4u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricMaxChunkCurLog) == 4u);
            }
        }

        // (b) Branch A (1T) and Branch B (4T) s_front RAW reversion (front cur_log == 0u).
        for (bool use_4t : {false, true}) {
            StreamConfig cfg{};
            cfg.window_size = 512u;
            cfg.packet_bytes = 1200u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            const uint64_t salt = use_4t ? 0x10E4B001ull : 0x10E4A001ull;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            for (uint64_t s = 0u; s < 512u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            RepairHeader hdr{};
            if (use_4t) {
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricFrontCurLog) == 7u);
            } else {
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricFrontCurLog) == 4u);
            }
            // Advance to 105 -> ret_end = 112, sole surviving subchunk of [0,128) is [112,128) (16 rows = s_front)!
            REQUIRE(is_ok(enc.advance_window(105u)));
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 128u);
            if (use_4t) {
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
            } else {
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            }
            verify_repair_matches_oracle(hdr, wire, cfg, salt, 105u, 512u, 1u);
            REQUIRE(enc.committed_begin() == 112u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricFrontCurLog) == 0u);
        }

        // (c) P1-4 eff_max_chunk >= 128 pacing horizon gate across both schedules!
        for (StreamChunkSchedule sched : {StreamChunkSchedule::Flat256, StreamChunkSchedule::DyadicRamp}) {
            // W=1024, G=64 (< 128), 2 committed super-blocks [0, 128) -> f_init = 2, threshold = 4!
            {
                StreamConfig cfg{};
                cfg.window_size = 1024u;
                cfg.packet_bytes = 257u;
                cfg.max_chunk_size = 64u;
                cfg.parity_field = StreamParityField::GF16;
                cfg.chunk_schedule = sched;
                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                std::vector<uint8_t> pkt(cfg.packet_bytes, 0x31u);
                for (uint64_t s = 0u; s < 128u; ++s) {
                    pkt[0] = static_cast<uint8_t>(s);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                std::vector<uint8_t> wire(enc.repair_wire_bytes());
                RepairHeader hdr{};
                // Slots 0..11 have rem_after = 15..4 >= threshold (4) -> next_bank MUST stay Empty!
                for (uint32_t r = 0u; r < 12u; ++r) {
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 0u);
                }
                // Slot 12 has rem_after = 3 < 4 -> next_bank MUST start Building!
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 1u);
            }
            // Contrast: W=1024, G=256 (>= 128), 2 committed super-blocks [0, 512) -> expanded threshold = 8!
            {
                StreamConfig cfg{};
                cfg.window_size = 1024u;
                cfg.packet_bytes = 257u;
                cfg.max_chunk_size = 256u;
                cfg.parity_field = StreamParityField::GF16;
                cfg.chunk_schedule = sched;
                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                std::vector<uint8_t> pkt(cfg.packet_bytes, 0x32u);
                for (uint64_t s = 0u; s < 512u; ++s) {
                    pkt[0] = static_cast<uint8_t>(s);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                std::vector<uint8_t> wire(enc.repair_wire_bytes());
                RepairHeader hdr{};
                for (uint32_t r = 0u; r < 8u; ++r) {
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 0u);
                }
                // Slot 8 has rem_after = 7 < 8 -> next_bank MUST start Building!
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 1u);
            }
        }

        // (d) P1-6 one-block rollover exception:
        //   (i) drain_evict resets next_bank to has_written == 0 with rem_folds == 1 at rem_after == 0;
        //  (ii) empty next_bank with f_init == 1 at rem_after == 0 (single 16-repair batch!).
        {
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 257u;
            cfg.max_chunk_size = 16u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            const uint64_t salt = 0x10E60001ull;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(stream_repair_wire_bytes(cfg.packet_bytes, cfg.parity_field));
            RepairHeader hdr{};

            // (i) Astra #1393 P1-6 exact repro:
            REQUIRE(is_ok(enc.reset(cfg, ws)));
            for (uint64_t s = 0u; s < 32u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            for (uint32_t r = 0u; r < 13u; ++r) {
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 32u, r);
            }
            for (uint64_t s = 32u; s < 48u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            REQUIRE(is_ok(enc.advance_window(32u)));
            // P1-R2-3 Gap (b): Single 3-repair batch reaches rem_after == 0 directly while next_bank
            // is Building with has_written == 0 and rem_folds == 1 (killing any mutant that rebuilds!).
            {
                std::vector<std::vector<uint8_t>> b3(3u, std::vector<uint8_t>(wire.size()));
                uint8_t* p3[3] = {b3[0].data(), b3[1].data(), b3[2].data()};
                RepairHeader h3[3]{};
                REQUIRE(is_ok(enc.emit_repair_batch(3u, p3, h3, scr)));
                for (uint32_t k = 0u; k < 3u; ++k) {
                    verify_repair_matches_oracle(h3[k], b3[k], cfg, salt, 32u, 48u, 13u + k);
                }
            }
            // active_bank rebuilt once initially (1) and once on full window replacement (2);
            // next_bank MUST complete its single remaining block via overwrite fold (rb == 2, NOT 3!).
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 2u);
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            verify_repair_matches_oracle(hdr, wire, cfg, salt, 32u, 48u, 16u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 2u);

            // (ii) Empty next_bank with f_init == 1 at rem_after == 0 (full 16-repair batch):
            ws.reset();
            REQUIRE(is_ok(enc.reset(cfg, ws)));
            for (uint64_t s = 0u; s < 16u; ++s) {
                fill_packet(s, salt ^ 1u, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<std::vector<uint8_t>> bbufs(16u, std::vector<uint8_t>(wire.size()));
            std::vector<uint8_t*> bptrs(16u);
            RepairHeader bhdrs[16]{};
            for (uint32_t k = 0u; k < 16u; ++k) {
                bptrs[k] = bbufs[k].data();
            }
            REQUIRE(is_ok(enc.emit_repair_batch(16u, bptrs.data(), bhdrs, scr)));
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            verify_repair_matches_oracle(hdr, wire, cfg, salt ^ 1u, 0u, 16u, 16u);
            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 11: Wave C-2.5 Track 4A-2 (W-5 E1) — Tiny-Window Direct-Cauchy
//          (W <= 128 && S <= 128): Workspace Shrink, Exact-Fit & 1B-Short
//          Across Misaligned Offsets, 0xCC-Poisoned 7-ISA Oracle, Guard Canaries,
//          Chunk-Getter Parity, Coordinate Wraps & E2E Decoder Recovery
// ============================================================================
void test_w5_e1_tiny_direct_cauchy() {
    std::printf("[Test 11] [W-5 E1] Tiny direct-Cauchy (W<=128, S<=128): WS shrink, 1B-short, 0xCC 7-ISA oracle...\n");

    // 11A. Shrunk workspace bounds & immutable boundary predicate (W<=128 && S<=128 vs 129).
    {
        auto ws_of = [](uint32_t W, size_t S, StreamParityField f) noexcept -> size_t {
            StreamConfig c{};
            c.window_size = W;
            c.packet_bytes = S;
            c.parity_field = f;
            return StreamEncoder::required_workspace_bytes(c);
        };
        const size_t ws_32_16 = ws_of(32u, 32u, StreamParityField::GF16);
        const size_t ws_64_16 = ws_of(64u, 64u, StreamParityField::GF16);
        const size_t ws_128_16 = ws_of(128u, 128u, StreamParityField::GF16);
        const size_t ws_64_32 = ws_of(64u, 64u, StreamParityField::GF32);
        const size_t ws_128_32 = ws_of(128u, 128u, StreamParityField::GF32);
        REQUIRE(ws_32_16 > 0u && ws_64_16 > 0u && ws_128_16 > 0u);
        REQUIRE(ws_64_32 > 0u && ws_128_32 > 0u);
        REQUIRE(ws_64_16 <= 9600u);
        REQUIRE(ws_128_16 <= 18048u);
        REQUIRE(ws_128_16 < ws_of(128u, 129u, StreamParityField::GF16));
        REQUIRE(ws_128_16 < ws_of(129u, 128u, StreamParityField::GF16));
        if constexpr (sizeof(void*) == 8u && sizeof(size_t) == 8u) {
            REQUIRE(ws_32_16 == 5248u);
            REQUIRE(ws_64_16 == 9408u);
            REQUIRE(ws_128_16 == 17728u);
            REQUIRE(ws_64_32 == 17728u);
            REQUIRE(ws_128_32 == 34368u);
        }

        // Predicate boundary check: (128, 128) -> E1 (banks permanently Empty, rb == 0);
        // (128, 129) and (129, 128) -> banked path (active_bank == Ready, rb == 1).
        auto check_mode = [](uint32_t W, size_t S, bool expect_e1) {
            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = S;
            cfg.parity_field = StreamParityField::GF16;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));
            std::vector<uint8_t> pkt(S, 0x33u);
            for (uint64_t s = 0u; s < 32u; ++s) {
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            RepairHeader hdr{};
            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
            if (expect_e1) {
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 0u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 0u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                REQUIRE(detail::stream_encoder_test_swap_to_next_bank(enc) == Status::InvalidArgument);
            } else {
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
            }
        };
        check_mode(128u, 128u, true);
        check_mode(128u, 129u, false);
        check_mode(129u, 128u, false);
    }

    // 11B. Exact-fit & 1B-short workspace and scratch across misaligned offsets (0..63),
    //      verifying atomic state preservation on WorkspaceTooSmall!
    {
        const uint32_t ws_list[] = {16u, 31u, 32u, 63u, 64u, 127u, 128u};
        const size_t s_list[] = {1u, 2u, 3u, 15u, 16u, 31u, 32u, 33u, 63u, 64u, 65u, 96u, 127u, 128u};
        const size_t offsets[] = {0u, 1u, 7u, 13u, 37u, 63u};

        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (uint32_t W : ws_list) {
                for (size_t S : s_list) {
                    StreamConfig cfg{};
                    cfg.window_size = W;
                    cfg.packet_bytes = S;
                    cfg.parity_field = field;
                    cfg.chunk_schedule = ((W ^ S) & 1u) ? StreamChunkSchedule::DyadicRamp
                                                        : StreamChunkSchedule::Flat256;
                    const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
                    const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
                    REQUIRE(req_ws > 0u && req_scr > 0u);

                    std::vector<uint8_t> raw_ws(req_ws + 128u, 0xCCu);
                    std::vector<uint8_t> raw_scr(req_scr + 128u, 0xCCu);
                    uint8_t* p_ws = reinterpret_cast<uint8_t*>(
                        align_up(reinterpret_cast<uintptr_t>(raw_ws.data()), kWorkspaceAlignment));
                    uint8_t* p_scr = reinterpret_cast<uint8_t*>(
                        align_up(reinterpret_cast<uintptr_t>(raw_scr.data()), kWorkspaceAlignment));

                    std::vector<uint8_t> pkt(S, 0x7Au);
                    const size_t wire_len = stream_repair_wire_bytes(S, field);
                    std::vector<uint8_t> wire(wire_len, 0xEEu);
                    RepairHeader hdr{};

                    for (size_t off : offsets) {
                        std::memset(p_ws, 0xCC, req_ws + off);
                        std::memset(p_scr, 0xCC, req_scr + off);

                        Workspace ws = Workspace::from_external(p_ws, req_ws + off);
                        Workspace scr = Workspace::from_external(p_scr, req_scr + off);
                        if (off > 0u) {
                            REQUIRE(ws.alloc_bytes(off, 1u) != nullptr);
                            REQUIRE(scr.alloc_bytes(off, 1u) != nullptr);
                        }
                        REQUIRE(ws.remaining() == req_ws);
                        REQUIRE(scr.remaining() == req_scr);

                        StreamEncoder enc;
                        REQUIRE(is_ok(enc.reset(cfg, ws)));
                        const size_t exact_ws_used = ws.used();
                        REQUIRE(exact_ws_used > off);

                        const uint64_t salt = 0x11B00000ull ^ W ^ (S << 16u) ^ (off << 24u) ^
                                              static_cast<uint64_t>(field);
                        const uint32_t n_add = (W < 20u) ? W : 20u;
                        for (uint64_t s = 0u; s < n_add; ++s) {
                            fill_packet(s, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        }
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        REQUIRE(scr.used() == off);
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, n_add, 0u);

                        // P1-9: 1B-short workspace on POPULATED live encoder (both separate & same-storage
                        // backing!) MUST fail atomically without corrupting live encoder or its next repair!
                        {
                            std::vector<uint8_t> short_raw(exact_ws_used + 64u, 0xCCu);
                            uint8_t* p_short = reinterpret_cast<uint8_t*>(
                                align_up(reinterpret_cast<uintptr_t>(short_raw.data()), kWorkspaceAlignment));
                            Workspace ws_1b = Workspace::from_external(p_short, exact_ws_used - 1u);
                            if (off > 0u) {
                                REQUIRE(ws_1b.alloc_bytes(off, 1u) != nullptr);
                            }
                            REQUIRE(enc.reset(cfg, ws_1b) == Status::WorkspaceTooSmall);
                            REQUIRE(ws_1b.used() == off);
                            REQUIRE(ws_1b.high_water_mark() == off);
                        }
                        if (off == 0u) {
                            // Same-storage 1B-short failed reset aliasing live p_ws!
                            Workspace ws_same_1b = Workspace::from_external(p_ws, exact_ws_used - 1u);
                            REQUIRE(enc.reset(cfg, ws_same_1b) == Status::WorkspaceTooSmall);
                            REQUIRE(ws_same_1b.used() == 0u);
                            REQUIRE(ws_same_1b.high_water_mark() == 0u);
                        }
                        // Live encoder MUST still produce bit-exact repair #1 after failed resets!
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        REQUIRE(scr.used() == off);
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, n_add, 1u);

                        // 1B-short scratch MUST fail atomically, keeping repair_seq, high_water_mark(),
                        // output wire, AND output header bytes completely untouched!
                        const size_t pad_scr = (off == 0u) ? 0u : (kWorkspaceAlignment - off);
                        const size_t exact_scr_need =
                            off + pad_scr + static_cast<size_t>(stream_plane_count(field)) * 16u * 64u;
                        std::vector<uint8_t> short_scr_raw(exact_scr_need + 64u, 0xCCu);
                        uint8_t* p_sscr = reinterpret_cast<uint8_t*>(
                            align_up(reinterpret_cast<uintptr_t>(short_scr_raw.data()), kWorkspaceAlignment));
                        Workspace scr_1b = Workspace::from_external(p_sscr, exact_scr_need - 1u);
                        if (off > 0u) {
                            REQUIRE(scr_1b.alloc_bytes(off, 1u) != nullptr);
                        }
                        std::vector<uint8_t> sentinel_wire(wire_len, 0xA5u);
                        RepairHeader sentinel_hdr{
                            0x5A5A5A5A5A5A5A5Aull, 0x5B5B5B5B5B5B5B5Bull,
                            0x5C5C5C5C5C5C5C5Cull, 0x5D5D5D5Du, 0x5E5Eu, 0x5F5Fu};
                        uint8_t hdr_snap[sizeof(RepairHeader)];
                        std::memcpy(hdr_snap, &sentinel_hdr, sizeof(hdr_snap));
                        const uint64_t rseq_before = enc.next_repair_seq();
                        REQUIRE(enc.emit_repair(sentinel_wire.data(), &sentinel_hdr, scr_1b) ==
                                Status::WorkspaceTooSmall);
                        REQUIRE(enc.next_repair_seq() == rseq_before);
                        REQUIRE(scr_1b.used() == off);
                        REQUIRE(scr_1b.high_water_mark() == off);
                        REQUIRE(std::memcmp(&sentinel_hdr, hdr_snap, sizeof(hdr_snap)) == 0);
                        for (uint8_t b : sentinel_wire) {
                            REQUIRE(b == 0xA5u);
                        }
                        if (off == 1u) {
                            std::vector<std::vector<uint8_t>> bw(5u, std::vector<uint8_t>(wire_len, 0xA6u));
                            uint8_t* bptrs[5] = {bw[0].data(), bw[1].data(), bw[2].data(), bw[3].data(), bw[4].data()};
                            RepairHeader bhdrs[5]{
                                {0x5151515151515151ull, 0x5252525252525252ull, 0x5353535353535353ull, 0x54545454u, 0x5555u, 0x5656u},
                                {0x5151515151515151ull, 0x5252525252525252ull, 0x5353535353535353ull, 0x54545454u, 0x5555u, 0x5656u},
                                {0x5151515151515151ull, 0x5252525252525252ull, 0x5353535353535353ull, 0x54545454u, 0x5555u, 0x5656u},
                                {0x5151515151515151ull, 0x5252525252525252ull, 0x5353535353535353ull, 0x54545454u, 0x5555u, 0x5656u},
                                {0x5151515151515151ull, 0x5252525252525252ull, 0x5353535353535353ull, 0x54545454u, 0x5555u, 0x5656u},
                            };
                            uint8_t bhdrs_snap[sizeof(bhdrs)];
                            std::memcpy(bhdrs_snap, bhdrs, sizeof(bhdrs_snap));
                            REQUIRE(enc.emit_repair_batch(5u, bptrs, bhdrs, scr_1b) ==
                                    Status::WorkspaceTooSmall);
                            REQUIRE(enc.next_repair_seq() == rseq_before);
                            REQUIRE(scr_1b.used() == off);
                            REQUIRE(scr_1b.high_water_mark() == off);
                            REQUIRE(std::memcmp(bhdrs, bhdrs_snap, sizeof(bhdrs_snap)) == 0);
                            for (const auto& v : bw) {
                                for (uint8_t b : v) {
                                    REQUIRE(b == 0xA6u);
                                }
                            }
                        }
                    }
                }
            }
        }

        // P1-9: Same-instance tiny <-> banked mode transitions on shared arena (both directions!).
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig c_tiny{};
            c_tiny.window_size = 64u;
            c_tiny.packet_bytes = 64u;
            c_tiny.parity_field = field;
            StreamConfig c_bank{};
            c_bank.window_size = 128u;
            c_bank.packet_bytes = 192u;
            c_bank.parity_field = field;
            Workspace ws(StreamEncoder::required_workspace_bytes(c_bank));
            Workspace scr(StreamEncoder::required_scratch_bytes(c_bank));
            StreamEncoder enc;

            auto run_mode_step = [&](const StreamConfig& c, bool expect_e1, uint64_t salt) {
                ws.reset();
                REQUIRE(is_ok(enc.reset(c, ws)));
                std::vector<uint8_t> pkt(c.packet_bytes);
                for (uint64_t s = 0u; s < 40u; ++s) {
                    fill_packet(s, salt, pkt.data(), c.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                std::vector<uint8_t> w(enc.repair_wire_bytes());
                RepairHeader h{};
                REQUIRE(is_ok(enc.emit_repair(w.data(), &h, scr)));
                verify_repair_matches_oracle(h, w, c, salt, 0u, 40u, 0u);
                if (expect_e1) {
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                } else {
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
                }
            };
            run_mode_step(c_tiny, true, 0x11B71001ull ^ static_cast<uint64_t>(field));
            run_mode_step(c_bank, false, 0x11B72002ull ^ static_cast<uint64_t>(field));
            run_mode_step(c_tiny, true, 0x11B73003ull ^ static_cast<uint64_t>(field));
        }
    }

    // 11C. 0xCC-poisoned arena differential oracle across ALL supported host ISAs
    //      (Scalar .. Avx512Gfni), covering pad_to_vec32 edge sizes S in {1..128},
    //      single & multi-repair batches (1, 4, 5, 16, 17), guard canaries around
    //      out_data, AND exact committed_chunk_count/begin/end getter parity!
    {
        const IsaLevel all_isas[] = {
            IsaLevel::Scalar,
            IsaLevel::Ssse3,
            IsaLevel::Avx128,
            IsaLevel::Avx2,
            IsaLevel::Avx2Gfni,
            IsaLevel::Avx512,
            IsaLevel::Avx512Gfni,
            IsaLevel::Neon,
        };
        std::vector<IsaLevel> host_isas;
        for (IsaLevel isa : all_isas) {
            if (isa_supported(isa)) {
                host_isas.push_back(isa);
            }
        }
        REQUIRE(!host_isas.empty());

        struct E1Case {
            uint32_t W;
            size_t S;
            StreamParityField field;
            StreamChunkSchedule sched;
        };
        const E1Case e1_cases[] = {
            { 16u,   1u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            { 32u,   3u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
            { 32u,  31u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            { 64u,  32u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            { 64u,  33u, StreamParityField::GF16, StreamChunkSchedule::DyadicRamp},
            { 64u,  63u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            { 64u,  64u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            { 64u,  64u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
            { 64u,  65u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            {128u,  95u, StreamParityField::GF32, StreamChunkSchedule::Flat256},
            {128u, 125u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
            {128u, 127u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            {128u, 128u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            {128u, 128u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
        };

        constexpr size_t kCanary = 33u;  // Odd 1-byte misalignment stresses unaligned direct-wire stores!
        for (size_t ci = 0u; ci < sizeof(e1_cases) / sizeof(e1_cases[0]); ++ci) {
            const E1Case& tc = e1_cases[ci];
            StreamConfig cfg{};
            cfg.window_size = tc.W;
            cfg.packet_bytes = tc.S;
            cfg.parity_field = tc.field;
            cfg.chunk_schedule = tc.sched;
            cfg.key_seed = static_cast<uint32_t>(0xE100u + ci * 29u);

            const uint64_t salt = 0xE1CAFE0000000000ull ^ ci;
            const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
            const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
            const size_t wire_len = stream_repair_wire_bytes(tc.S, tc.field);

            std::vector<std::vector<uint8_t>> scalar_outputs;
            std::vector<RepairHeader> scalar_hdrs;

            for (IsaLevel isa : host_isas) {
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());

                std::vector<uint8_t> ws_raw(req_ws + 64u, 0xCCu);
                std::vector<uint8_t> scr_raw(req_scr + 64u, 0xCCu);
                uint8_t* p_ws = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(ws_raw.data()), kWorkspaceAlignment));
                uint8_t* p_scr = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(scr_raw.data()), kWorkspaceAlignment));
                Workspace ws = Workspace::from_external(p_ws, req_ws);
                Workspace scr = Workspace::from_external(p_scr, req_scr);

                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));

                std::vector<uint8_t> pkt(tc.S);
                const uint32_t batch_plan[] = {1u, 4u, 5u, 16u, 17u};
                uint64_t seq = 17u;  // Unaligned start!
                uint64_t exp_ws_lo = 17u;
                uint64_t rseq = 0u;
                size_t out_idx = 0u;

                for (uint32_t round = 0u; round < 5u; ++round) {
                    const uint32_t add_n = (round == 0u) ? (tc.W + 19u) : 37u;
                    for (uint32_t i = 0u; i < add_n; ++i, ++seq) {
                        fill_packet(seq, salt, pkt.data(), tc.S);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                        if ((seq + 1u) - exp_ws_lo > tc.W) {
                            exp_ws_lo = (seq + 1u) - tc.W;
                        }
                    }
                    // Verify exact window_start & committed_chunk_count/begin/end getter invariants!
                    REQUIRE(enc.window_start() == exp_ws_lo);
                    const uint64_t al_lo = (exp_ws_lo + 15u) & ~15ull;
                    const uint64_t al_hi = seq & ~15ull;
                    if (al_lo < al_hi) {
                        REQUIRE(enc.committed_begin() == al_lo);
                        REQUIRE(enc.committed_end() == al_hi);
                        REQUIRE(enc.committed_chunk_count() ==
                                static_cast<uint32_t>((al_hi - al_lo) >> 4u));
                    } else {
                        REQUIRE(enc.committed_chunk_count() == 0u);
                    }

                    const uint32_t cnt = batch_plan[round];
                    std::vector<std::vector<uint8_t>> guarded(
                        cnt, std::vector<uint8_t>(wire_len + 2u * kCanary, 0xDDu));
                    std::vector<uint8_t*> ptrs(cnt);
                    std::vector<RepairHeader> hdrs(cnt);
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        ptrs[k] = guarded[k].data() + kCanary;
                    }

                    REQUIRE(is_ok(enc.emit_repair_batch(cnt, ptrs.data(), hdrs.data(), scr)));
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        // Verify pad_to_vec32 NEVER overwrote guard canaries!
                        for (size_t b = 0u; b < kCanary; ++b) {
                            REQUIRE(guarded[k][b] == 0xDDu);
                            REQUIRE(guarded[k][kCanary + wire_len + b] == 0xDDu);
                        }
                        std::vector<uint8_t> wire_vec(ptrs[k], ptrs[k] + wire_len);
                        if (isa == IsaLevel::Scalar) {
                            // P1-8: Verify EVERY interior & boundary row k = 0..cnt-1 against independent oracle!
                            verify_repair_matches_oracle(hdrs[k], wire_vec, cfg, salt,
                                                         exp_ws_lo, seq, rseq + k);
                            scalar_outputs.push_back(std::move(wire_vec));
                            scalar_hdrs.push_back(hdrs[k]);
                        } else {
                            REQUIRE(out_idx < scalar_outputs.size());
                            REQUIRE(hdrs[k].win_start == scalar_hdrs[out_idx].win_start);
                            REQUIRE(hdrs[k].win_end_exclusive == scalar_hdrs[out_idx].win_end_exclusive);
                            REQUIRE(hdrs[k].repair_coord == scalar_hdrs[out_idx].repair_coord);
                            REQUIRE(hdrs[k].repair_seq == scalar_hdrs[out_idx].repair_seq);
                            REQUIRE(hdrs[k].flags == scalar_hdrs[out_idx].flags);
                            REQUIRE(hdrs[k].reserved == 0u);
                            REQUIRE(wire_vec == scalar_outputs[out_idx]);
                        }
                        ++out_idx;
                    }
                    rseq += cnt;

                    // Exercise advance_window mid-stream (partial & exact)!
                    if (round == 2u && seq > exp_ws_lo + 11u) {
                        exp_ws_lo += 11u;
                        REQUIRE(is_ok(enc.advance_window(exp_ws_lo)));
                    }
                }
                REQUIRE(out_idx == scalar_outputs.size());
            }
        }

        // P1-8: Large batch counts (64 & 100) with ThreadPool(4) on E1 (verifying every row 0..count-1)!
        {
            ThreadPool pool(4u);
            const ParallelForFn pf4 = pool.parallel_for_fn();
            for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                for (uint32_t W : {64u, 128u}) {
                    StreamConfig cfg{};
                    cfg.window_size = W;
                    cfg.packet_bytes = W;
                    cfg.parity_field = field;
                    cfg.key_seed = 0xE147u + W;
                    const uint64_t salt = 0xE1470000ull ^ W ^ static_cast<uint64_t>(field);
                    Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    std::vector<uint8_t> pkt(cfg.packet_bytes);
                    for (uint64_t s = 0u; s < W + 23u; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    }
                    const uint64_t exp_lo = 23u;
                    const uint64_t exp_hi = W + 23u;
                    const size_t wlen = enc.repair_wire_bytes();
                    uint64_t rseq = 0u;
                    for (uint32_t cnt : {64u, 100u}) {
                        std::vector<std::vector<uint8_t>> rbufs(cnt, std::vector<uint8_t>(wlen));
                        std::vector<uint8_t*> rptrs(cnt);
                        std::vector<RepairHeader> hdrs(cnt);
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            rptrs[k] = rbufs[k].data();
                        }
                        REQUIRE(is_ok(enc.emit_repair_batch(cnt, rptrs.data(), hdrs.data(), scr, pf4)));
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            verify_repair_matches_oracle(hdrs[k], rbufs[k], cfg, salt,
                                                         exp_lo, exp_hi, rseq + k);
                        }
                        rseq += cnt;
                    }
                }
            }
        }
    }

    // 11D. E1 rollovers (32,768 & kStreamMaxSequence + rejection), UINT64_MAX repair_seq
    //      saturation, and live StreamEncoder -> StreamDecoder E2E recovery!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        for (uint32_t W : {64u, 128u}) {
            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = (W == 64u) ? 64u : 128u;
            cfg.parity_field = field;
            cfg.key_seed = 0xE1D0u + W;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;

            // (i) 32,768 coordinate wrap & kStreamMaxSequence ceiling + rejection.
            const uint64_t starts[2] = {32768ull - W - 13u, kStreamMaxSequence - W - 19u};
            for (uint32_t si = 0u; si < 2u; ++si) {
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                const uint64_t s0 = starts[si];
                const uint64_t s_end = (si == 0u) ? (32768ull + W + 27u) : kStreamMaxSequence;
                const uint64_t salt = 0xE1D10000ull ^ s0 ^ static_cast<uint64_t>(field);
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> wire(enc.repair_wire_bytes());
                uint64_t rseq = 0u;
                for (uint64_t s = s0; s <= s_end; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    if (((s - s0 + 1u) % 13u) == 0u || s == s_end) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        const uint64_t ingested = (s - s0) + 1u;
                        const uint64_t exp_lo = (ingested > W) ? (s + 1u - W) : s0;
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, s + 1u, rseq++);
                    }
                }
                if (si == 1u) {
                    REQUIRE(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) ==
                            Status::InvalidArgument);
                }
            }

            // (ii) UINT64_MAX repair_seq saturation (both single & batch).
            {
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                const uint64_t salt = 0xE1FF0000ull ^ W;
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                for (uint64_t s = 0u; s < W; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                const uint64_t r_start = std::numeric_limits<uint64_t>::max() - 5u;
                REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(enc, r_start)));
                std::vector<std::vector<uint8_t>> rbufs(6u, std::vector<uint8_t>(enc.repair_wire_bytes()));
                std::vector<uint8_t*> rptrs(6u);
                RepairHeader hdrs[6]{};
                for (uint32_t k = 0u; k < 6u; ++k) {
                    rptrs[k] = rbufs[k].data();
                }
                REQUIRE(is_ok(enc.emit_repair_batch(6u, rptrs.data(), hdrs, scr)));
                verify_repair_matches_oracle(hdrs[5], rbufs[5], cfg, salt, 0u, W,
                                             std::numeric_limits<uint64_t>::max());
                REQUIRE(enc.next_repair_seq() == std::numeric_limits<uint64_t>::max());
                std::vector<uint8_t> ovf_buf(enc.repair_wire_bytes(), 0x77u);
                RepairHeader ovf_hdr{
                    0x5A5A5A5A5A5A5A5Aull, 0x5B5B5B5B5B5B5B5Bull,
                    0x5C5C5C5C5C5C5C5Cull, 0x5D5D5D5Du, 0x5E5Eu, 0x5F5Fu};
                uint8_t ovf_snap[sizeof(RepairHeader)];
                std::memcpy(ovf_snap, &ovf_hdr, sizeof(ovf_snap));
                REQUIRE(enc.emit_repair(ovf_buf.data(), &ovf_hdr, scr) == Status::CapacityExceeded);
                REQUIRE(enc.next_repair_seq() == std::numeric_limits<uint64_t>::max());
                REQUIRE(std::memcmp(&ovf_hdr, ovf_snap, sizeof(ovf_snap)) == 0);
                for (uint8_t b : ovf_buf) {
                    REQUIRE(b == 0x77u);
                }
            }

            // (iii) Live StreamEncoder (E1) -> StreamDecoder bit-exact recovery!
            {
                ws.reset();
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                StreamDecoder dec;
                const uint64_t salt = 0xE1E2E300ull ^ W ^ static_cast<uint64_t>(field);
                RecoveryCheck rec{salt, cfg.packet_bytes, {}};
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));

                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> wire(enc.repair_wire_bytes());
                std::vector<uint64_t> expected_lost;
                const uint32_t E = W / 4u;
                for (uint64_t s = 0u; s < W * 2u + 32u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    const bool lost = (s >= W / 2u + 5u && s < W / 2u + 5u + E);
                    if (lost) {
                        expected_lost.push_back(s);
                    } else {
                        REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                    }
                    if (s == W / 2u + 5u + E + 7u) {
                        for (uint32_t r = 0u; r < E; ++r) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            REQUIRE(is_ok(dec.add_repair_packet(hdr, wire.data(), wire.size(), dscr)));
                        }
                    }
                }
                REQUIRE(rec.recovered == expected_lost);
            }
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 12: Wave C-4 Track C4-4 — BUG-12 Scalable Disjointness Validator,
//          C1/C2/C3 Jumbo Partial-Slab Cursor State-Machine Torture & ISA
//          Compact Parity, and C5 Rate-Sensitive W <= 128 Direct-Cauchy Sweep
// ============================================================================
void test_wave_c4_bug12_c2_c3_c5() {
    std::printf("[Test 12] [Wave C-4] BUG-12 disjointness, C1/C2/C3 partial-slab torture, C5 W<=128 sweep...\n");

    // 12A. BUG-12: Zero-heap, zero-scratch 3-tier disjointness validator
    //      (Tier 1 <= 512 heapsort, Tier 2 <= 32 runs R-way merge, Tier 3 > 32 runs
    //      Pigeonhole + 512-element max-heap window sweep with min_evicted boundary!).
    {
        StreamConfig cfg{};
        cfg.window_size = 32u;
        cfg.packet_bytes = 64u;
        cfg.parity_field = StreamParityField::GF16;
        cfg.key_seed = 0xC412u;

        const size_t wlen = stream_repair_wire_bytes(cfg.packet_bytes, cfg.parity_field);
        const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
        Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
        Workspace scr(req_scr);
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, ws)));

        const uint64_t salt = 0xC4120000ull;
        std::vector<uint8_t> pkt(cfg.packet_bytes);
        for (uint64_t s = 0u; s < 32u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }

        // Helper: assert invalid overlapping batch rejects with InvalidArgument,
        //         0 scratch used/high_water_mark() on a FRESH Workspace, full slab & full
        //         header-array immutability, unchanged repair_seq, and clean subsequent emit!
        auto expect_overlap_reject = [&](std::vector<uint8_t*>& ptrs, std::vector<uint8_t>& slab) {
            const uint32_t cnt = static_cast<uint32_t>(ptrs.size());
            const RepairHeader sentinel{
                0xA5A5A5A5A5A5A5A5ull, 0xA5A5A5A5A5A5A5A5ull,
                0xA5A5A5A5A5A5A5A5ull, 0xA5A5A5A5u, 0xA5A5u, 0xA5A5u};
            std::vector<RepairHeader> hdrs(cnt, sentinel);
            const std::vector<RepairHeader> hdrs_before = hdrs;
            const std::vector<uint8_t> slab_before = slab;
            const uint64_t rseq_before = enc.next_repair_seq();
            Workspace fresh_scr(req_scr);
            REQUIRE(fresh_scr.used() == 0u);
            REQUIRE(fresh_scr.high_water_mark() == 0u);
            REQUIRE(enc.emit_repair_batch(cnt, ptrs.data(), hdrs.data(), fresh_scr) ==
                    Status::InvalidArgument);
            REQUIRE(enc.next_repair_seq() == rseq_before);
            REQUIRE(fresh_scr.used() == 0u);
            REQUIRE(fresh_scr.high_water_mark() == 0u);
            REQUIRE(slab == slab_before);
            REQUIRE(std::memcmp(hdrs.data(), hdrs_before.data(),
                                static_cast<size_t>(cnt) * sizeof(RepairHeader)) == 0);

            // Prove encoder remains completely healthy with a valid oracle-verified emit!
            std::vector<uint8_t> ok_wire(wlen, 0xEEu);
            RepairHeader ok_hdr{};
            REQUIRE(is_ok(enc.emit_repair(ok_wire.data(), &ok_hdr, scr)));
            verify_repair_matches_oracle(ok_hdr, ok_wire, cfg, salt, 0u, 32u, rseq_before);
        };

        // (i) Tier 1 / Tier 2 / Tier 3 exact count boundary sweep: cnt in {511, 512, 513}
        //     (511 & 512 -> Tier-1 heapsort; 513 shuffled -> Tier-3 window sweep!).
        for (uint32_t cnt : {511u, 512u, 513u}) {
            std::vector<uint8_t> slab(static_cast<size_t>(cnt) * wlen + wlen, 0x5Au);
            std::vector<uint8_t*> ptrs(cnt);
            for (uint32_t i = 0u; i < cnt; ++i) {
                ptrs[i] = slab.data() + static_cast<size_t>(i) * wlen;
            }
            uint64_t rng = 0x123456789ABCDEF0ull ^ cnt;
            for (uint32_t i = cnt - 1u; i > 0u; --i) {
                rng = splitmix64(rng);
                std::swap(ptrs[i], ptrs[static_cast<uint32_t>(rng % (i + 1u))]);
            }
            std::vector<RepairHeader> hdrs(cnt);
            const uint64_t r0 = enc.next_repair_seq();
            REQUIRE(is_ok(enc.emit_repair_batch(cnt, ptrs.data(), hdrs.data(), scr)));
            std::vector<uint8_t> v0(ptrs[0], ptrs[0] + wlen);
            std::vector<uint8_t> v_last(ptrs[cnt - 1u], ptrs[cnt - 1u] + wlen);
            verify_repair_matches_oracle(hdrs[0], v0, cfg, salt, 0u, 32u, r0);
            verify_repair_matches_oracle(hdrs[cnt - 1u], v_last, cfg, salt, 0u, 32u, r0 + cnt - 1u);

            // Inject 1-byte overlap between two shuffled entries!
            ptrs[cnt - 1u] = ptrs[17u] + (wlen - 1u);
            expect_overlap_reject(ptrs, slab);
        }

        // (ii) True Tier 2 (count > 512, R <= 32 monotonic runs) valid disjoint + overlap reject,
        //      AND exact R = 32 (Tier-2 ceiling) vs R = 33 (Tier-2 -> Tier-3 crossing)!
        {
            // (a) R = 2 runs (2 ascending 512-slot blocks in swapped order, count = 1024):
            {
                const uint32_t cnt = 1024u;
                std::vector<uint8_t> slab(static_cast<size_t>(cnt) * wlen + wlen, 0x22u);
                std::vector<uint8_t*> ptrs(cnt);
                for (uint32_t j = 0u; j < 512u; ++j) {
                    ptrs[j] = slab.data() + static_cast<size_t>(512u + j) * wlen;
                    ptrs[512u + j] = slab.data() + static_cast<size_t>(j) * wlen;
                }
                std::vector<RepairHeader> hdrs(cnt);
                const uint64_t r0 = enc.next_repair_seq();
                REQUIRE(is_ok(enc.emit_repair_batch(cnt, ptrs.data(), hdrs.data(), scr)));
                std::vector<uint8_t> v0(ptrs[0], ptrs[0] + wlen);
                std::vector<uint8_t> v_mid(ptrs[512u], ptrs[512u] + wlen);
                std::vector<uint8_t> v_last(ptrs[cnt - 1u], ptrs[cnt - 1u] + wlen);
                verify_repair_matches_oracle(hdrs[0], v0, cfg, salt, 0u, 32u, r0);
                verify_repair_matches_oracle(hdrs[512u], v_mid, cfg, salt, 0u, 32u, r0 + 512u);
                verify_repair_matches_oracle(hdrs[cnt - 1u], v_last, cfg, salt, 0u, 32u, r0 + cnt - 1u);

                // Keep exact 2 ascending runs (512..1023, 0..511): ptrs[cnt - 1] is slot 511,
                // so ptrs[0] = ptrs[cnt - 1] + (wlen - 1) sits 1 byte before slot 512 (gap wlen + 1
                // to ptrs[1] = slot 513), preserving R = 2 ascending runs with 1-byte overlap!
                ptrs[0] = ptrs[cnt - 1u] + (wlen - 1u);
                expect_overlap_reject(ptrs, slab);
            }

            // (b) R = 16 reversed blocks (count = 1024 valid disjoint + count = 8192 overlap):
            {
                const uint32_t cnt = 1024u;
                std::vector<uint8_t> slab(static_cast<size_t>(cnt) * wlen + wlen, 0x31u);
                std::vector<uint8_t*> ptrs(cnt);
                for (uint32_t b = 0u; b < 16u; ++b) {
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        const uint32_t slot = b * 64u + (63u - j);
                        ptrs[b * 64u + j] = slab.data() + static_cast<size_t>(slot) * wlen;
                    }
                }
                std::vector<RepairHeader> hdrs(cnt);
                const uint64_t r0 = enc.next_repair_seq();
                REQUIRE(is_ok(enc.emit_repair_batch(cnt, ptrs.data(), hdrs.data(), scr)));
                std::vector<uint8_t> v_last(ptrs[cnt - 1u], ptrs[cnt - 1u] + wlen);
                verify_repair_matches_oracle(hdrs[cnt - 1u], v_last, cfg, salt, 0u, 32u, r0 + cnt - 1u);

                // Large R = 16 reversed blocks (count = 8192), overlap at run 15 -> Tier-2 reject!
                const uint32_t cnt_rev = 8192u;
                std::vector<uint8_t> slab_rev(static_cast<size_t>(cnt_rev) * wlen + wlen, 0x66u);
                std::vector<uint8_t*> ptrs_rev(cnt_rev);
                for (uint32_t b = 0u; b < 16u; ++b) {
                    for (uint32_t j = 0u; j < 512u; ++j) {
                        const uint32_t slot = b * 512u + (511u - j);
                        ptrs_rev[b * 512u + j] = slab_rev.data() + static_cast<size_t>(slot) * wlen;
                    }
                }
                ptrs_rev[cnt_rev - 1u] = ptrs_rev[512u] + 1u;
                expect_overlap_reject(ptrs_rev, slab_rev);
            }

            // (c) R = 32 (exact Tier-2 ceiling, count = 1024) AND R = 33 (exact Tier-2 -> Tier-3
            //     crossing, count = 1056): alternating ascending/descending blocks of 32 slots!
            for (uint32_t num_runs : {32u, 33u}) {
                const uint32_t blk = 32u;
                const uint32_t cnt = num_runs * blk;
                std::vector<uint8_t> slab(static_cast<size_t>(cnt) * wlen + wlen, 0x39u);
                std::vector<uint8_t*> ptrs(cnt);
                for (uint32_t r = 0u; r < num_runs; ++r) {
                    // Permute block base order (reverse block order) + alternate asc/desc inside block
                    // so consecutive blocks never coalesce into fewer than `num_runs` monotonic runs!
                    const uint32_t blk_id = (num_runs - 1u) - r;
                    for (uint32_t j = 0u; j < blk; ++j) {
                        const uint32_t in_blk = ((r & 1u) == 0u) ? j : (blk - 1u - j);
                        const uint32_t slot = blk_id * blk + in_blk;
                        ptrs[r * blk + j] = slab.data() + static_cast<size_t>(slot) * wlen;
                    }
                }
                std::vector<RepairHeader> hdrs(cnt);
                const uint64_t r0 = enc.next_repair_seq();
                REQUIRE(is_ok(enc.emit_repair_batch(cnt, ptrs.data(), hdrs.data(), scr)));
                std::vector<uint8_t> v0(ptrs[0], ptrs[0] + wlen);
                std::vector<uint8_t> v_last(ptrs[cnt - 1u], ptrs[cnt - 1u] + wlen);
                verify_repair_matches_oracle(hdrs[0], v0, cfg, salt, 0u, 32u, r0);
                verify_repair_matches_oracle(hdrs[cnt - 1u], v_last, cfg, salt, 0u, 32u, r0 + cnt - 1u);

                // Keep r = 0 strictly ascending with gap >= wlen and preserve full [0, cnt-1] span:
                // ptrs[32] is the start of descending r = 1 (slot (num_runs-2)*32 + 31), ptrs[1] is
                // slot (num_runs-1)*32 + 1, so ptrs[0] = ptrs[32] + (wlen - 1) keeps exact `num_runs`
                // runs (32 -> genuine Tier-2 R-way min-heap merge reject; 33 -> genuine Tier-3 reject!).
                ptrs[0] = ptrs[32u] + (wlen - 1u);
                expect_overlap_reject(ptrs, slab);
            }
        }

        // (iii) Tier 3 (count > 512, > 32 runs — swapped pairs & arbitrary shuffles):
        //       Exercises adjacent-pair swaps (N/2 runs -> Tier 3, up to count = 65536),
        //       tight contiguous & sparse gapped shuffles (forcing multi-pass 512-window sweep),
        //       1-byte overlap across sorted ranks 511/512, AND exact duplicate across ranks 511/512!
        {
            // Disjoint swapped-pair count = 1024 (512 runs -> Tier 3) succeeds!
            const uint32_t cnt_ok = 1024u;
            std::vector<uint8_t> slab_ok(static_cast<size_t>(cnt_ok) * wlen, 0x33u);
            std::vector<uint8_t*> ptrs_ok(cnt_ok);
            for (uint32_t i = 0u; i < cnt_ok; i += 2u) {
                ptrs_ok[i] = slab_ok.data() + static_cast<size_t>(i + 1u) * wlen;
                ptrs_ok[i + 1u] = slab_ok.data() + static_cast<size_t>(i) * wlen;
            }
            std::vector<RepairHeader> hdrs_ok(cnt_ok);
            const uint64_t r0 = enc.next_repair_seq();
            REQUIRE(is_ok(enc.emit_repair_batch(cnt_ok, ptrs_ok.data(), hdrs_ok.data(), scr)));
            std::vector<uint8_t> v_last(ptrs_ok[cnt_ok - 1u], ptrs_ok[cnt_ok - 1u] + wlen);
            verify_repair_matches_oracle(hdrs_ok[cnt_ok - 1u], v_last, cfg, salt, 0u, 32u, r0 + cnt_ok - 1u);

            // Large count = 65536 swapped-pair (32768 runs -> Tier 3) with 1-byte overlap -> fast reject!
            const uint32_t cnt_big = 65536u;
            std::vector<uint8_t> slab_big(static_cast<size_t>(cnt_big) * wlen + wlen, 0x77u);
            std::vector<uint8_t*> ptrs_big(cnt_big);
            for (uint32_t i = 0u; i < cnt_big; i += 2u) {
                ptrs_big[i] = slab_big.data() + static_cast<size_t>(i + 1u) * wlen;
                ptrs_big[i + 1u] = slab_big.data() + static_cast<size_t>(i) * wlen;
            }
            ptrs_big[cnt_big - 2u] = ptrs_big[3u] + (wlen - 1u);
            expect_overlap_reject(ptrs_big, slab_big);
        }
        for (size_t stride_mult : {size_t{1u}, size_t{2u}}) {
            const uint32_t cnt = 1536u;
            const size_t step = wlen * stride_mult;
            std::vector<uint8_t> slab(static_cast<size_t>(cnt) * step + wlen, 0x44u);
            std::vector<uint8_t*> ptrs(cnt);
            for (uint32_t i = 0u; i < cnt; ++i) {
                ptrs[i] = slab.data() + static_cast<size_t>(i) * step;
            }
            uint64_t rng = 0xCAFEBABE00000001ull ^ stride_mult;
            for (uint32_t i = cnt - 1u; i > 0u; --i) {
                rng = splitmix64(rng);
                std::swap(ptrs[i], ptrs[static_cast<uint32_t>(rng % (i + 1u))]);
            }
            // Disjoint shuffled count = 1536 succeeds!
            std::vector<RepairHeader> hdrs(cnt);
            const uint64_t r0 = enc.next_repair_seq();
            REQUIRE(is_ok(enc.emit_repair_batch(cnt, ptrs.data(), hdrs.data(), scr)));
            std::vector<uint8_t> v_mid(ptrs[777u], ptrs[777u] + wlen);
            verify_repair_matches_oracle(hdrs[777u], v_mid, cfg, salt, 0u, 32u, r0 + 777u);

            // Inject 1-byte overlap right across the 511 / 512 window eviction boundary!
            uint8_t* const p511 = slab.data() + static_cast<size_t>(511u) * step;
            uint8_t* const p512 = slab.data() + static_cast<size_t>(512u) * step;
            std::vector<uint8_t*> bad_boundary = ptrs;
            bool patched = false;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (bad_boundary[i] == p512) {
                    bad_boundary[i] = p511 + (wlen - 1u);
                    patched = true;
                    break;
                }
            }
            REQUIRE(patched);
            expect_overlap_reject(bad_boundary, slab);

            // Inject EXACT duplicate pointer right across the 511 / 512 rank boundary (min_evicted == chunk_max)!
            std::vector<uint8_t*> bad_rank_dup = ptrs;
            bool patched_dup = false;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (bad_rank_dup[i] == p512) {
                    bad_rank_dup[i] = p511;
                    patched_dup = true;
                    break;
                }
            }
            REQUIRE(patched_dup);
            expect_overlap_reject(bad_rank_dup, slab);

            // Inject exact duplicate pointer separated by > 1000 positions in input array!
            std::vector<uint8_t*> bad_dup = ptrs;
            bad_dup[cnt - 3u] = bad_dup[7u];
            expect_overlap_reject(bad_dup, slab);
        }

        // (iv) Raw vs ByteSpan overlap/null error precedence parity (a63-3 P1-2 / a63-4 P1-H1):
        //      Overlapping or null output pointers MUST return Status::InvalidArgument BEFORE
        //      NeedMorePackets (empty window) and CapacityExceeded (exhausted/overflowing repair_seq)!
        {
            StreamConfig pcfg{};
            pcfg.window_size = 16u;
            pcfg.packet_bytes = 1u;
            pcfg.parity_field = StreamParityField::GF16;
            pcfg.key_seed = 0xC419u;
            const size_t pwlen = stream_repair_wire_bytes(pcfg.packet_bytes, pcfg.parity_field);
            const size_t preq_scr = StreamEncoder::required_scratch_bytes(pcfg);

            Workspace pws(StreamEncoder::required_workspace_bytes(pcfg));
            StreamEncoder penc;
            REQUIRE(is_ok(penc.reset(pcfg, pws)));

            const RepairHeader sent{
                0xC3C3C3C3C3C3C3C3ull, 0xC3C3C3C3C3C3C3C3ull,
                0xC3C3C3C3C3C3C3C3ull, 0xC3C3C3C3u, 0xC3C3u, 0xC3C3u};

            // Helper: verify raw & span overlap/null reject with InvalidArgument (0 scratch HWM)
            // while disjoint valid buffers return expected_disjoint_status!
            auto check_precedence = [&](Status expected_disjoint_status) {
                const uint64_t rseq0 = penc.next_repair_seq();

                // 1) Raw vs ByteSpan single-repair overlap: out_data overlaps out_hdr
                {
                    alignas(RepairHeader) uint8_t ov_box[128u];
                    std::memset(ov_box, 0xA5u, sizeof(ov_box));
                    RepairHeader* oh = ::new (static_cast<void*>(ov_box)) RepairHeader(sent);
                    uint8_t snap[sizeof(ov_box)];
                    std::memcpy(snap, ov_box, sizeof(ov_box));

                    Workspace s_raw(preq_scr);
                    REQUIRE(penc.emit_repair(ov_box, oh, s_raw) == Status::InvalidArgument);
                    REQUIRE(s_raw.used() == 0u && s_raw.high_water_mark() == 0u);
                    REQUIRE(std::memcmp(ov_box, snap, sizeof(ov_box)) == 0);
                    REQUIRE(penc.next_repair_seq() == rseq0);

                    Workspace s_span(preq_scr);
                    REQUIRE(penc.emit_repair(ByteSpan{ov_box, pwlen}, *oh, s_span) ==
                            Status::InvalidArgument);
                    REQUIRE(s_span.used() == 0u && s_span.high_water_mark() == 0u);
                    REQUIRE(std::memcmp(ov_box, snap, sizeof(ov_box)) == 0);
                    REQUIRE(penc.next_repair_seq() == rseq0);
                }

                // 2) Batch pairwise payload overlap & null element pointer -> InvalidArgument
                {
                    uint8_t buf[64u];
                    std::memset(buf, 0x5Au, sizeof(buf));
                    RepairHeader bh[2]{sent, sent};
                    uint8_t* dup_p[2] = {buf, buf};
                    Workspace s_dup(preq_scr);
                    REQUIRE(penc.emit_repair_batch(2u, dup_p, bh, s_dup) == Status::InvalidArgument);
                    REQUIRE(s_dup.used() == 0u && s_dup.high_water_mark() == 0u);
                    REQUIRE(std::memcmp(&bh[0], &sent, sizeof(RepairHeader)) == 0);
                    REQUIRE(std::memcmp(&bh[1], &sent, sizeof(RepairHeader)) == 0);
                    for (uint8_t b : buf) {
                        REQUIRE(b == 0x5Au);
                    }

                    uint8_t* null_p[2] = {buf, nullptr};
                    Workspace s_null(preq_scr);
                    REQUIRE(penc.emit_repair_batch(2u, null_p, bh, s_null) == Status::InvalidArgument);
                    REQUIRE(s_null.used() == 0u && s_null.high_water_mark() == 0u);

                    // Disjoint valid buffers MUST yield expected_disjoint_status!
                    uint8_t* ok_p[2] = {buf, buf + pwlen};
                    Workspace s_ok(preq_scr);
                    REQUIRE(penc.emit_repair(buf, &bh[0], s_ok) == expected_disjoint_status);
                    REQUIRE(penc.emit_repair(ByteSpan{buf, pwlen}, bh[0], s_ok) ==
                            expected_disjoint_status);
                    REQUIRE(penc.emit_repair_batch(2u, ok_p, bh, s_ok) == expected_disjoint_status);
                    REQUIRE(s_ok.used() == 0u && s_ok.high_water_mark() == 0u);
                    REQUIRE(penc.next_repair_seq() == rseq0);
                }
            };

            // (a) Brand-new empty window (!has_started): overlap -> InvalidArgument; disjoint -> NeedMorePackets
            check_precedence(Status::NeedMorePackets);

            // (b) Emptied window via advance_window (win_start == win_end): same precedence!
            uint8_t one_pkt[1] = {0x42u};
            REQUIRE(is_ok(penc.add_source_packet(0u, one_pkt)));
            REQUIRE(is_ok(penc.advance_window(1u)));
            check_precedence(Status::NeedMorePackets);

            // (c) Count-overflowing repair_seq == UINT64_MAX (count=2 overflows, count=1 still valid?):
            //     first push a packet, set repair_seq = UINT64_MAX, emit final repair -> exhausted!
            REQUIRE(is_ok(penc.add_source_packet(1u, one_pkt)));
            REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(
                penc, std::numeric_limits<uint64_t>::max())));
            {
                // At repair_seq == UINT64_MAX (not yet exhausted), count=2 would overflow:
                // overlapping batch MUST still return InvalidArgument, disjoint returns CapacityExceeded!
                uint8_t b2[16u];
                std::memset(b2, 0x6Cu, sizeof(b2));
                RepairHeader h2[2]{sent, sent};
                uint8_t* dup2[2] = {b2, b2};
                uint8_t* ok2[2] = {b2, b2 + pwlen};
                Workspace s2(preq_scr);
                REQUIRE(penc.emit_repair_batch(2u, dup2, h2, s2) == Status::InvalidArgument);
                REQUIRE(penc.emit_repair_batch(2u, ok2, h2, s2) == Status::CapacityExceeded);
                REQUIRE(s2.used() == 0u && s2.high_water_mark() == 0u);
                // Now emit the final UINT64_MAX repair to exhaust repair_seq!
                RepairHeader h_last{};
                REQUIRE(is_ok(penc.emit_repair(b2, &h_last, s2)));
            }
            // (d) Exhausted encoder: overlap -> InvalidArgument; disjoint -> CapacityExceeded!
            check_precedence(Status::CapacityExceeded);
        }
    }

    // 12B. C1 + C2 + C3 Jumbo Partial-Slab Cursor State-Machine Torture & ISA Compact Parity:
    //      Verifies concrete partial_slabs_done cursor creation/advance/completion, advance_window
    //      crossing partial_lo, same-instance 1T -> 4T (CountingPF) -> 1T rollover, late
    //      swap_to_next_bank hitting finish_building_bank (rb unchanged!) at BOTH live_first == 0
    //      and live_first == 2 > 0 on W=4096, UINT64_MAX truncated next_bank (num_cosets == 2),
    //      C3 expiring-left-edge deferral ([224,256) & [224,272), 1T & 4T), exact total_slabs in
    //      {3, 4, 255, 256} boundaries, and full cross-ISA compact parity (incl. Neon)!
    {
        ThreadPool pool(4u);
        Wave4CountingPF cpf{pool.parallel_for_fn()};

        struct JumboTortureCase {
            uint32_t W;
            size_t S;
            StreamParityField field;
            StreamChunkSchedule sched;
        };
        const JumboTortureCase jcases[] = {
            {1024u, 65536u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            {1024u, 65535u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
            {4096u, 65536u, StreamParityField::GF16, StreamChunkSchedule::Flat256},
            {4096u, 65535u, StreamParityField::GF32, StreamChunkSchedule::DyadicRamp},
        };

        for (size_t ci = 0u; ci < sizeof(jcases) / sizeof(jcases[0]); ++ci) {
            const JumboTortureCase& tc = jcases[ci];
            StreamConfig cfg{};
            cfg.window_size = tc.W;
            cfg.packet_bytes = tc.S;
            cfg.parity_field = tc.field;
            cfg.chunk_schedule = tc.sched;
            cfg.key_seed = static_cast<uint32_t>(0xC420u + ci * 19u);

            const uint64_t salt = 0xC42B000000000000ull ^ (static_cast<uint64_t>(ci) * 0x517CC1B7ull);
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            std::vector<uint8_t> pkt(tc.S);
            const size_t wlen = stream_repair_wire_bytes(tc.S, tc.field);
            std::vector<uint8_t> wire(wlen);
            const uint32_t bank_slots = (tc.W > 1024u) ? 64u : 16u;

            // Helper: initialize encoder with full window + slide 4 pkts/emit until next_bank
            // is deterministically mid-Building WITH partial_slabs_done > 0 (and optionally
            // > 50% coverage so forced swap hits finish_building_bank with 0 rebuilds!).
            auto setup_mid_partial = [&](uint64_t& seq, uint64_t& rseq, bool require_over_half) {
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                seq = 0u;
                rseq = 0u;
                for (uint32_t i = 0u; i < tc.W; ++i, ++seq) {
                    fill_packet(seq, salt, pkt.data(), tc.S);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                }
                bool reached = false;
                for (uint32_t e = 0u; e + 1u < bank_slots; ++e) {
                    for (uint32_t k = 0u; k < 4u; ++k, ++seq) {
                        fill_packet(seq, salt, pkt.data(), tc.S);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    }
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    ++rseq;
                    const uint64_t nstate = detail::stream_encoder_test_get_metric(enc, kMetricNextState);
                    const uint64_t pdone = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone);
                    if (nstate == 1u && pdone > 0u) {
                        if (!require_over_half) {
                            reached = true;
                            break;
                        }
                        const uint64_t cov_lo = detail::stream_encoder_test_get_metric(enc, kMetricNextCovLo);
                        const uint64_t cov_hi = detail::stream_encoder_test_get_metric(enc, kMetricNextCovHi);
                        const uint64_t c_lo = enc.committed_begin();
                        const uint64_t c_hi = enc.committed_end();
                        const uint64_t ret_r = (cov_lo < c_lo) ? (c_lo - cov_lo) : 0u;
                        const uint64_t unf_l = (cov_lo > c_lo) ? (cov_lo - c_lo) : 0u;
                        const uint64_t unf_r = (cov_hi < c_hi) ? (c_hi - cov_hi) : 0u;
                        const uint64_t delta_r = ret_r + unf_l + unf_r;
                        if (cov_hi > c_lo && cov_lo < c_hi && delta_r * 2u < (c_hi - c_lo)) {
                            reached = true;
                            break;
                        }
                    }
                }
                REQUIRE(reached);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 1u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone) > 0u);
                const uint64_t pdir = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDir);
                REQUIRE(pdir == 1u || pdir == 2u);
            };

            // (i) Normal rollover completion: assert partial_slabs_done > 0, observe cursor advance
            //     and completion to 0, then roll over with 0 rollover rebuilds + oracle verify!
            {
                uint64_t seq = 0u;
                uint64_t rseq = 0u;
                setup_mid_partial(seq, rseq, /*require_over_half=*/false);
                const uint64_t rb_before = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                uint64_t prev_pdone = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone);
                REQUIRE(prev_pdone > 0u);
                bool saw_pre_roll_change = false;
                bool saw_swap_ready = false;

                const uint32_t rem_to_roll = bank_slots - static_cast<uint32_t>(rseq % bank_slots) + 2u;
                for (uint32_t e = 0u; e < rem_to_roll; ++e) {
                    for (uint32_t k = 0u; k < 4u; ++k, ++seq) {
                        fill_packet(seq, salt, pkt.data(), tc.S);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    }
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    if (e + 3u < rem_to_roll) {
                        // Strictly pre-swap: observe partial cursor advancing before rollover!
                        const uint64_t nstate = detail::stream_encoder_test_get_metric(enc, kMetricNextState);
                        const uint64_t pdone = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone);
                        REQUIRE(nstate == 1u || nstate == 2u);
                        if (pdone != prev_pdone) {
                            saw_pre_roll_change = true;
                            prev_pdone = pdone;
                        }
                    } else if (e + 3u == rem_to_roll) {
                        // Final slot of outgoing bank promotes completed next_bank -> active_bank Ready!
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActivePartialDone) == 0u);
                        saw_swap_ready = true;
                    }
                    if (e + 2u >= rem_to_roll) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, seq - tc.W, seq, rseq);
                    }
                    ++rseq;
                }
                REQUIRE(saw_pre_roll_change);
                REQUIRE(saw_swap_ready);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_before);
            }

            // (ii) Mid-partial advance_window DIRECTLY crossing partial_lo: must immediately
            //      invalidate next_bank (state == Empty && partial_slabs_done == 0), then emit!
            {
                uint64_t seq = 0u;
                uint64_t rseq = 0u;
                setup_mid_partial(seq, rseq, /*require_over_half=*/false);
                const uint64_t p_lo = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialLo);
                REQUIRE(p_lo > enc.window_start());
                REQUIRE(p_lo + 1u < seq);
                const uint64_t adv_target = p_lo + 1u;
                REQUIRE(is_ok(enc.advance_window(adv_target)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 0u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone) == 0u);
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                verify_repair_matches_oracle(hdr, wire, cfg, salt, adv_target, seq, rseq++);
            }

            // (iii) SAME-INSTANCE mid-partial 1T -> 4T (CountingPF) -> 1T through bank rollover,
            //       PLUS emit_repair_batch crossing bank boundary while partial_slabs_done > 0!
            {
                uint64_t seq = 0u;
                uint64_t rseq = 0u;
                setup_mid_partial(seq, rseq, /*require_over_half=*/false);
                const uint64_t rb_before = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                // 1T -> 4T mid-partial finishes partial block in parallel!
                cpf.reset();
                RepairHeader hdr{};
                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, cpf.fn())));
                REQUIRE(cpf.calls.load(std::memory_order_relaxed) > 0u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone) == 0u);
                verify_repair_matches_oracle(hdr, wire, cfg, salt, seq - tc.W, seq, rseq++);

                // Stay on SAME encoder instance back on 1T through full bank rollover!
                const uint32_t rem_to_roll = bank_slots - static_cast<uint32_t>(rseq % bank_slots) + 2u;
                for (uint32_t e = 0u; e < rem_to_roll; ++e) {
                    for (uint32_t k = 0u; k < 4u; ++k, ++seq) {
                        fill_packet(seq, salt, pkt.data(), tc.S);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    }
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    if (e + 2u >= rem_to_roll) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, seq - tc.W, seq, rseq);
                    }
                    ++rseq;
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_before);

                // Re-enter mid-partial on 1T, then jump directly into next_bank via emit_repair_batch!
                setup_mid_partial(seq, rseq, /*require_over_half=*/false);
                const uint32_t rem_in_bank = bank_slots - static_cast<uint32_t>(rseq % bank_slots);
                const uint32_t jump_cnt = rem_in_bank + ((tc.W > 1024u) ? 35u : 5u);
                std::vector<std::vector<uint8_t>> bbufs(jump_cnt, std::vector<uint8_t>(wlen));
                std::vector<uint8_t*> bptrs(jump_cnt);
                std::vector<RepairHeader> bhdrs(jump_cnt);
                for (uint32_t k = 0u; k < jump_cnt; ++k) {
                    bptrs[k] = bbufs[k].data();
                }
                REQUIRE(is_ok(enc.emit_repair_batch(jump_cnt, bptrs.data(), bhdrs.data(), scr)));
                verify_repair_matches_oracle(bhdrs[rem_in_bank], bbufs[rem_in_bank],
                                             cfg, salt, seq - tc.W, seq, rseq + rem_in_bank);
                verify_repair_matches_oracle(bhdrs[jump_cnt - 1u], bbufs[jump_cnt - 1u],
                                             cfg, salt, seq - tc.W, seq, rseq + jump_cnt - 1u);
            }

            // (iv) Late mid-partial (> 50% coverage!) stream_encoder_test_swap_to_next_bank:
            //      proves finish_building_bank completes partial slabs with 0 rebuilds (rb == rb_before)
            //      at live_first == 0 (1T & 4T) AND at live_first == 2 > 0 on W=4096 (M=4)!
            {
                uint64_t seq = 0u;
                uint64_t rseq = 0u;
                setup_mid_partial(seq, rseq, /*require_over_half=*/true);
                const uint64_t rb_before = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                REQUIRE(is_ok(detail::stream_encoder_test_swap_to_next_bank(enc)));
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 1u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActivePartialDone) > 0u);
                const uint64_t swapped_rseq = enc.next_repair_seq();

                RepairHeader hdr{};
                if (tc.W > 1024u) {
                    cpf.reset();
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, cpf.fn())));
                    REQUIRE(cpf.calls.load(std::memory_order_relaxed) > 0u);
                } else {
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActivePartialDone) == 0u);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_before);
                verify_repair_matches_oracle(hdr, wire, cfg, salt, seq - tc.W, seq, swapped_rseq);

                // On W=4096 (M=4): also exercise live_first == 2 > 0 directly on partial active_bank!
                // Proves advance_partial_slab_block indexes slabs via bank.num_cosets (4), NOT m_cnt (2)!
                if (tc.W > 1024u) {
                    for (bool use_mt : {false, true}) {
                        setup_mid_partial(seq, rseq, /*require_over_half=*/true);
                        const uint64_t rb_lf = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                        REQUIRE(is_ok(detail::stream_encoder_test_swap_to_next_bank(enc)));
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 1u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActivePartialDone) > 0u);
                        const uint64_t base_rseq = enc.next_repair_seq();
                        // Jump forward 2 cosets inside partial active_bank -> live_first = 2!
                        const uint64_t jumped_rseq = base_rseq + 32u;
                        REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(enc, jumped_rseq)));
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 1u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActivePartialDone) > 0u);

                        if (use_mt) {
                            cpf.reset();
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, cpf.fn())));
                            REQUIRE(cpf.calls.load(std::memory_order_relaxed) > 0u);
                        } else {
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        }
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActivePartialDone) == 0u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveLiveFirst) == 2u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_lf);
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, seq - tc.W, seq, jumped_rseq);

                        // Also emit into final coset (batch base + 3) and oracle-verify!
                        const uint64_t coset3_rseq = base_rseq + 48u;
                        REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(enc, coset3_rseq)));
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_lf);
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, seq - tc.W, seq, coset3_rseq);
                    }
                }
            }

            // (v) Mid-partial near UINT64_MAX: W=4096 uses UINT64_MAX - 89 so active_bank has 4
            //     cosets and next_bank paces as a truncated 2-coset partial bank (num_cosets == 2)!
            {
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                for (uint64_t s = 0u; s < tc.W; ++s) {
                    fill_packet(s, salt, pkt.data(), tc.S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                const uint64_t span = (tc.W > 1024u) ? 89u : 25u;
                const uint64_t r_start = std::numeric_limits<uint64_t>::max() - span;
                const uint64_t roll_step = (tc.W > 1024u) ? 58u : 10u;
                REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(enc, r_start)));

                uint64_t rb_after_first = 0u;
                bool saw_truncated_partial = false;
                for (uint64_t step = 0u; step <= span; ++step) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    if (step == 0u) {
                        rb_after_first = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                    }
                    if (step < roll_step) {
                        const uint64_t nstate = detail::stream_encoder_test_get_metric(enc, kMetricNextState);
                        const uint64_t pdone = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone);
                        const uint64_t ncosets = detail::stream_encoder_test_get_metric(enc, kMetricNextCosets);
                        if (nstate == 1u && pdone > 0u) {
                            if (tc.W > 1024u) {
                                REQUIRE(ncosets == 2u);
                            } else {
                                REQUIRE(ncosets == 1u);
                            }
                            saw_truncated_partial = true;
                        }
                    }
                    if (step == 0u || step == roll_step || step == span) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, tc.W, r_start + step);
                    }
                }
                REQUIRE(saw_truncated_partial);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_after_first);
                RepairHeader ovf{};
                REQUIRE(enc.emit_repair(wire.data(), &ovf, scr) == Status::CapacityExceeded);
            }
        }

        // (vi) C3 Expiring-Left-Edge Avoidance on frozen W=1024, S=65536, GF16 windows [224, 256)
        //      and [224, 272) across BOTH 1T (partial-slab path) and 4T (whole-block path + CountingPF)!
        for (bool has_right : {false, true}) {
            for (bool use_mt : {false, true}) {
                StreamConfig cfg{};
                cfg.window_size = 1024u;
                cfg.packet_bytes = 65536u;
                cfg.parity_field = StreamParityField::GF16;
                cfg.chunk_schedule = StreamChunkSchedule::Flat256;
                cfg.key_seed = 0xC430u + (has_right ? 1u : 0u) + (use_mt ? 2u : 0u);
                const uint64_t salt = 0xC430000000000000ull ^ (has_right ? 0x11ull : 0x22ull);

                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));

                std::vector<uint8_t> pkt(cfg.packet_bytes);
                const uint64_t win_end = has_right ? 272u : 256u;
                for (uint64_t s = 0u; s < win_end; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(is_ok(enc.advance_window(224u)));
                REQUIRE(enc.committed_begin() == 224u);
                REQUIRE(enc.committed_end() == win_end);

                const size_t wlen = stream_repair_wire_bytes(cfg.packet_bytes, cfg.parity_field);
                std::vector<uint8_t> wire(wlen);
                uint64_t rb_after_first = 0u;
                cpf.reset();

                for (uint64_t r = 0u; r <= 16u; ++r) {
                    RepairHeader hdr{};
                    if (use_mt) {
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, cpf.fn())));
                    } else {
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    }
                    if (r == 0u) {
                        rb_after_first = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                    }
                    if (r >= 10u && r <= 13u) {
                        // rem_after in {5, 4, 3, 2}: expiring left [224, 256) MUST stay deferred!
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 1u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextCovLo) == 256u);
                        if (has_right) {
                            // Stable right [256, 272) folds BEFORE expiring left!
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextCovHi) == 272u);
                        } else {
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextCovHi) == 256u);
                        }
                    } else if (r == 14u) {
                        // rem_after == 1: expiring left [224, 256) completes cleanly -> Ready!
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextState) == 2u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextCovLo) == 224u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextCovHi) == win_end);
                    }
                    if (r == 0u || r == 14u || r == 16u) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, 224u, win_end, r);
                    }
                }
                if (use_mt) {
                    REQUIRE(cpf.calls.load(std::memory_order_relaxed) > 0u);
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_after_first);
            }
        }

        // (vii) Exact C2 total_slabs enable/disable boundaries: total_slabs in {3, 4, 255, 256}
        //       (W=1024, GF16, Flat256, step=4096 B: S in {24576, 24577, 2080770, 2088962}).
        //       Asserts ts==3 & ts==256 stay whole-block (partial_slabs_done == 0), while ts==4 &
        //       ts==255 pace partial slabs with 0 rollover rebuilds and exact output parity!
        {
            struct SlabBoundCase {
                size_t S;
                bool expect_partial;
            };
            const SlabBoundCase sbounds[] = {
                {  24576u, false},  // active_bytes =   12,288 -> total_slabs =   3 (< 4)
                {  24577u, true },  // active_bytes =   12,352 -> total_slabs =   4 (min enabled)
                {2080770u, true },  // active_bytes = 1,040,448 -> total_slabs = 255 (max enabled)
                {2088962u, false},  // active_bytes = 1,044,544 -> total_slabs = 256 (> 255)
            };
            for (size_t bi = 0u; bi < sizeof(sbounds) / sizeof(sbounds[0]); ++bi) {
                const SlabBoundCase& bc = sbounds[bi];
                StreamConfig cfg{};
                cfg.window_size = 1024u;
                cfg.packet_bytes = bc.S;
                cfg.parity_field = StreamParityField::GF16;
                cfg.chunk_schedule = StreamChunkSchedule::Flat256;
                cfg.key_seed = static_cast<uint32_t>(0xC470u + bi);
                const uint64_t salt = 0xC470000000000000ull ^ bc.S;

                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));

                std::vector<uint8_t> pkt(bc.S);
                for (uint64_t s = 0u; s < 256u; ++s) {
                    fill_packet(s, salt, pkt.data(), bc.S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                const size_t wlen = stream_repair_wire_bytes(bc.S, cfg.parity_field);
                std::vector<uint8_t> wire(wlen);
                uint64_t rb_after_first = 0u;
                bool saw_partial = false;
                RepairHeader hdr16{};

                for (uint64_t r = 0u; r <= 16u; ++r) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    if (r == 0u) {
                        rb_after_first = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                    }
                    if (detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDone) > 0u) {
                        saw_partial = true;
                    }
                    if (r == 16u) {
                        hdr16 = hdr;
                    }
                }
                REQUIRE(saw_partial == bc.expect_partial);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_after_first);

                if (bc.S <= 65536u) {
                    verify_repair_matches_oracle(hdr16, wire, cfg, salt, 0u, 256u, 16u);
                } else {
                    // For 2 MB boundary sizes: verify 100% full-wire byte equality against a fresh
                    // zero-pacing reference rebuild at r=16 AND brute-force Cauchy oracle across
                    // 8 critical partial-slab seam windows (slabs 0, 1, 43, 86, 129, 215, 254, end)!
                    ws.reset();
                    StreamEncoder ref_enc;
                    REQUIRE(is_ok(ref_enc.reset(cfg, ws)));
                    for (uint64_t s = 0u; s < 256u; ++s) {
                        fill_packet(s, salt, pkt.data(), bc.S);
                        REQUIRE(is_ok(ref_enc.add_source_packet(s, pkt.data())));
                    }
                    REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(ref_enc, 16u)));
                    std::vector<uint8_t> ref_wire(wlen);
                    RepairHeader ref_hdr{};
                    REQUIRE(is_ok(ref_enc.emit_repair(ref_wire.data(), &ref_hdr, scr)));
                    REQUIRE(std::memcmp(&hdr16, &ref_hdr, sizeof(RepairHeader)) == 0);
                    REQUIRE(wire == ref_wire);

                    const size_t L = stream_plane_bytes(bc.S, cfg.parity_field);
                    const std::vector<OracleLaneRange> seams = {
                        {0u, 64u},
                        {4096u - 32u, 4096u + 32u},
                        {43u * 4096u - 32u, 43u * 4096u + 32u},
                        {86u * 4096u - 32u, 86u * 4096u + 32u},
                        {129u * 4096u - 32u, 129u * 4096u + 32u},
                        {215u * 4096u - 32u, 215u * 4096u + 32u},
                        {254u * 4096u - 32u, 254u * 4096u + 32u},
                        {L - 64u, L},
                    };
                    verify_repair_matches_oracle_lanes(hdr16, wire, cfg, salt, 0u, 256u, 16u, seams);
                }
            }
        }

        // Cross-ISA bit-exact parity on C1 compact jumbo (GFNI matmul vs non-GFNI, incl. Neon)!
        {
            const IsaLevel all_isas[] = {
                IsaLevel::Scalar, IsaLevel::Ssse3, IsaLevel::Avx128, IsaLevel::Avx2,
                IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni, IsaLevel::Neon,
            };
            std::vector<IsaLevel> isas;
            for (IsaLevel isa : all_isas) {
                if (isa_supported(isa)) {
                    isas.push_back(isa);
                }
            }
            REQUIRE(!isas.empty());
            for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                StreamConfig cfg{};
                cfg.window_size = 4096u;
                cfg.packet_bytes = 16384u;  // compact_descs_needed == true, M=4, 16 groups!
                cfg.parity_field = field;
                cfg.chunk_schedule = StreamChunkSchedule::Flat256;
                cfg.key_seed = 0xC415u + static_cast<uint32_t>(field);
                const uint64_t salt = 0xC4150000ull ^ static_cast<uint64_t>(field);

                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                const size_t wlen = stream_repair_wire_bytes(cfg.packet_bytes, field);
                std::vector<uint8_t> ref_wire;

                for (IsaLevel isa : isas) {
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ws.reset();
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    for (uint64_t s = 0u; s < 512u; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    }
                    std::vector<uint8_t> cur_wire(wlen);
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(cur_wire.data(), &hdr, scr)));
                    if (isa == IsaLevel::Scalar) {
                        verify_repair_matches_oracle(hdr, cur_wire, cfg, salt, 0u, 512u, 0u);
                        ref_wire = cur_wire;
                    } else {
                        REQUIRE(cur_wire == ref_wire);
                    }
                }
            }
        }
    }

    // 12C. C5 Rate-Sensitive Raw-Start W <= 128 Direct-Cauchy Exhaustive Sweep:
    //      - Exact measured-fit & 1B-short atomic rejection in BOTH RawStart & RawDirectActive
    //        (plus misaligned req_scr offsets {0, 1, 31, 63} & untouched wire/header/mode checks)
    //      - Odd-S eval_bytes + 0xCC guard-canary sweep across S in {1..65536}, incl. 4T
    //        eval_bytes % 64 == 32 (!direct_wire & direct_wire) with CountingPF & EVERY parallel
    //        output oracle-verified!
    //      - All cadence policies: 10%, 5%, exact src_delta 6/7 streak, count==0 in C5 & exhausted,
    //        RawStart multi-repair batch, 10%->25%, 10%->frozen, 10%->batch(4)
    //      - 32,768 wrap, exact kStreamMaxSequence final emit, UINT64_MAX exhaustion, full-sequence
    //        cross-ISA parity (incl. Neon), and live E2E recovery verifying C5 -> Banked switch!
    {
        ThreadPool pool(4u);
        Wave4CountingPF cpf{pool.parallel_for_fn()};
        constexpr size_t kCanary = 33u;  // Odd 1-byte misalignment stresses unaligned direct-wire stores!

        // (0) Exact measured-fit & 1B-short scratch preflight in BOTH RawStart & RawDirectActive,
        //     plus misaligned exact req_scr (offsets 0, 1, 31, 63) across direct_wire & !direct_wire!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (size_t S : {size_t{1200u}, size_t{1408u}, size_t{1409u}, size_t{65536u}}) {
                StreamConfig cfg{};
                cfg.window_size = 128u;
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                cfg.key_seed = static_cast<uint32_t>(0xC510u + S + static_cast<uint32_t>(field));

                const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
                const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
                const size_t wlen = stream_repair_wire_bytes(S, field);
                const uint64_t salt = 0xC510000000000000ull ^ S ^ static_cast<uint64_t>(field);
                std::vector<uint8_t> pkt(S);
                std::vector<uint8_t> wire(wlen, 0xCCu);

                // Measure exact singleton scratch usage on a 64B-aligned external buffer!
                Workspace ws_probe(req_ws);
                StreamEncoder enc_probe;
                REQUIRE(is_ok(enc_probe.reset(cfg, ws_probe)));
                for (uint64_t s = 0u; s < 10u; ++s) {
                    fill_packet(s, salt, pkt.data(), S);
                    REQUIRE(is_ok(enc_probe.add_source_packet(s, pkt.data())));
                }
                std::vector<uint8_t> probe_buf(req_scr + 128u, 0xEEu);
                uint8_t* p_probe = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(probe_buf.data()), kWorkspaceAlignment));
                Workspace probe_scr = Workspace::from_external(p_probe, req_scr);
                RepairHeader probe_hdr{};
                REQUIRE(is_ok(enc_probe.emit_repair(wire.data(), &probe_hdr, probe_scr)));
                const size_t exact_single_scr = probe_scr.high_water_mark();
                REQUIRE(exact_single_scr > 0u);
                REQUIRE(exact_single_scr <= req_scr);

                // Test exact 1B-short rejection & clean retry in BOTH RawStart (1) and RawDirectActive (2)!
                Workspace ws(req_ws);
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                for (uint64_t s = 0u; s < 10u; ++s) {
                    fill_packet(s, salt, pkt.data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                }
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 1u);

                const RepairHeader hdr_sentinel{
                    0xB4B4B4B4B4B4B4B4ull, 0xB4B4B4B4B4B4B4B4ull,
                    0xB4B4B4B4B4B4B4B4ull, 0xB4B4B4B4u, 0xB4B4u, 0xB4B4u};
                std::vector<uint8_t> ext_buf(req_scr + 256u, 0xDDu);
                uint8_t* const ext_aligned = reinterpret_cast<uint8_t*>(
                    align_up(reinterpret_cast<uintptr_t>(ext_buf.data()), kWorkspaceAlignment));

                uint64_t seq = 10u;
                uint64_t rseq = 0u;
                for (uint32_t phase = 0u; phase < 2u; ++phase) {
                    const uint64_t expected_mode = (phase == 0u) ? 1u : 2u;
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) ==
                            expected_mode);

                    // 1 byte short of exact aligned singleton usage -> MUST reject cleanly!
                    std::fill(wire.begin(), wire.end(), 0xCCu);
                    RepairHeader h_fail = hdr_sentinel;
                    Workspace short_scr = Workspace::from_external(ext_aligned, exact_single_scr - 1u);
                    REQUIRE(enc.emit_repair(wire.data(), &h_fail, short_scr) == Status::WorkspaceTooSmall);
                    REQUIRE(enc.next_repair_seq() == rseq);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) ==
                            expected_mode);
                    REQUIRE(std::memcmp(&h_fail, &hdr_sentinel, sizeof(RepairHeader)) == 0);
                    for (uint8_t b : wire) {
                        REQUIRE(b == 0xCCu);
                    }

                    // For direct_wire_emit (exact_single_scr + 64 == req_scr), also test misaligned
                    // offset=1 at req_scr - 2 (1 byte short after 63B alignment loss)!
                    if (exact_single_scr + kWorkspaceAlignment == req_scr) {
                        Workspace short_unaligned = Workspace::from_external(ext_aligned + 1u, req_scr - 2u);
                        REQUIRE(enc.emit_repair(wire.data(), &h_fail, short_unaligned) ==
                                Status::WorkspaceTooSmall);
                        REQUIRE(enc.next_repair_seq() == rseq);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) ==
                                expected_mode);
                        REQUIRE(std::memcmp(&h_fail, &hdr_sentinel, sizeof(RepairHeader)) == 0);
                        for (uint8_t b : wire) {
                            REQUIRE(b == 0xCCu);
                        }
                    }

                    // Exact-fit aligned singleton scratch succeeds & matches oracle!
                    Workspace fit_scr = Workspace::from_external(ext_aligned, exact_single_scr);
                    RepairHeader h_ok{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &h_ok, fit_scr)));
                    verify_repair_matches_oracle(h_ok, wire, cfg, salt, 0u, seq, rseq++);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);

                    // Advance 10 packets before next phase / misaligned checks
                    for (uint32_t k = 0u; k < 10u; ++k, ++seq) {
                        fill_packet(seq, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    }
                }

                // Misaligned exact req_scr offsets {0, 1, 31, 63} all succeed in RawDirectActive!
                for (size_t off : {size_t{0u}, size_t{1u}, size_t{31u}, size_t{63u}}) {
                    Workspace mscr = Workspace::from_external(ext_aligned + off, req_scr);
                    RepairHeader h_ok{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &h_ok, mscr)));
                    verify_repair_matches_oracle(h_ok, wire, cfg, salt, 0u, seq, rseq++);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                    for (uint32_t k = 0u; k < 10u; ++k, ++seq) {
                        fill_packet(seq, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    }
                }
            }
        }

        // (i) Odd-S eval_bytes + 0xCC guard-canary sweep across W in {16, 64, 127, 128}
        //     and S from 1 to 65536 (both GF16 and GF32), INCLUDING 4T eval_bytes % 64 == 32
        //     in BOTH !direct_wire (32673 GF16 / 65345 GF32) and direct_wire (32704 GF16 / 65408 GF32),
        //     oracle-verifying EVERY genuinely parallel 4T output and asserting CountingPF dispatch!
        const size_t sweep_S_gf16[] = {
            1u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 130u,
            195u, 255u, 256u, 257u, 1199u, 1200u, 1408u, 1409u,
            32673u, 32704u, 65535u, 65536u,
        };
        const size_t sweep_S_gf32[] = {
            1u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 130u,
            195u, 255u, 256u, 257u, 1199u, 1200u, 1408u, 1409u,
            65345u, 65408u, 65535u, 65536u,
        };
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            const size_t* sweep_S = (field == StreamParityField::GF16) ? sweep_S_gf16 : sweep_S_gf32;
            const size_t sweep_N = (field == StreamParityField::GF16)
                                       ? (sizeof(sweep_S_gf16) / sizeof(sweep_S_gf16[0]))
                                       : (sizeof(sweep_S_gf32) / sizeof(sweep_S_gf32[0]));
            for (size_t si = 0u; si < sweep_N; ++si) {
                const size_t S = sweep_S[si];
                const uint32_t W = (S == 129u || S == 1409u || S == 65535u) ? 127u
                                   : ((S == 130u) ? 16u : ((S == 195u) ? 64u : 128u));
                StreamConfig cfg{};
                cfg.window_size = W;
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                cfg.key_seed = static_cast<uint32_t>(0xC500u + S + W);

                const size_t req_ws = StreamEncoder::required_workspace_bytes(cfg);
                const size_t req_scr = StreamEncoder::required_scratch_bytes(cfg);
                const size_t wlen = stream_repair_wire_bytes(S, field);

                Workspace ws(req_ws);
                Workspace scr(req_scr);
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));

                const uint64_t salt = 0xC500000000000000ull ^ (static_cast<uint64_t>(S) << 16u) ^
                                      static_cast<uint64_t>(field);
                std::vector<uint8_t> pkt(S);
                std::vector<uint8_t> guarded(wlen + 2u * kCanary, 0xCCu);
                uint8_t* wire_ptr = guarded.data() + kCanary;

                // Stream 2*W + 30 packets at 10% cadence (cad=10) -> MUST stay direct (rb == 0)!
                uint64_t rseq = 0u;
                uint64_t par_verified_count = 0u;
                cpf.reset();
                const uint64_t total_src = static_cast<uint64_t>(W) * 2u + 30u;
                for (uint64_t s = 0u; s < total_src; ++s) {
                    fill_packet(s, salt, pkt.data(), S);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    if (((s + 1u) % 10u) == 0u) {
                        std::fill(guarded.begin(), guarded.end(), 0xCCu);
                        RepairHeader hdr{};
                        const bool use_par = (S >= 1408u && (rseq % 3u) == 1u);
                        if (use_par) {
                            REQUIRE(is_ok(enc.emit_repair(wire_ptr, &hdr, scr, cpf.fn())));
                        } else {
                            REQUIRE(is_ok(enc.emit_repair(wire_ptr, &hdr, scr)));
                        }
                        for (size_t b = 0u; b < kCanary; ++b) {
                            REQUIRE(guarded[b] == 0xCCu);
                            REQUIRE(guarded[kCanary + wlen + b] == 0xCCu);
                        }
                        const uint64_t exp_end = s + 1u;
                        const uint64_t exp_lo = (exp_end > W) ? (exp_end - W) : 0u;
                        // Oracle-verify EVERY S <= 1409 emit, EVERY use_par emit, plus first & last!
                        if (S <= 1409u || use_par || rseq == 0u || s + 10u >= total_src) {
                            std::vector<uint8_t> wv(wire_ptr, wire_ptr + wlen);
                            verify_repair_matches_oracle(hdr, wv, cfg, salt, exp_lo, exp_end, rseq);
                            if (use_par) {
                                ++par_verified_count;
                            }
                        }
                        // Confirm C5 raw-direct (or E1 tiny-direct for S <= 128) remained active with 0 rebuilds!
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 0u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                        if (S > 128u) {
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                        }
                        ++rseq;
                    }
                }
                if (S >= 32673u) {
                    REQUIRE(par_verified_count >= 9u);
                    REQUIRE(cpf.calls.load(std::memory_order_relaxed) >= par_verified_count);
                    REQUIRE(cpf.max_tasks.load(std::memory_order_relaxed) >= 2u);
                }
            }
        }

        // (ii) Complete cadence & transition state machine on W = 128, S in {1409, 65536}, GF16/GF32:
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            for (size_t S : {size_t{1409u}, size_t{65536u}}) {
                StreamConfig cfg{};
                cfg.window_size = 128u;
                cfg.packet_bytes = S;
                cfg.parity_field = field;
                cfg.key_seed = static_cast<uint32_t>(0xC550u + S + static_cast<uint32_t>(field));
                const uint64_t salt = 0xC5500000ull ^ S ^ static_cast<uint64_t>(field);
                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                std::vector<uint8_t> pkt(S);
                const size_t wlen = stream_repair_wire_bytes(S, field);
                std::vector<uint8_t> wire(wlen);

                // (a) 5% steady (cad=20, chunk_count==1 at r==0) + single dense jitter (4) -> stays direct!
                {
                    ws.reset();
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    uint64_t seq = 0u;
                    uint64_t rseq = 0u;
                    const uint32_t gaps[] = {20u, 20u, 20u, 4u, 20u, 20u, 20u, 4u, 20u, 20u};
                    for (uint32_t g : gaps) {
                        for (uint32_t k = 0u; k < g; ++k, ++seq) {
                            fill_packet(seq, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                        }
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        const uint64_t exp_lo = (seq > 128u) ? (seq - 128u) : 0u;
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, seq, rseq++);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 0u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                    }
                }

                // (a2) Exact src_delta 6/7 boundary cadence ({10, 6, 7, 6, 6}) + count == 0 no-op
                //      in RawStart & RawDirectActive + RawStart multi-repair batch (n0=20, count=2)!
                {
                    ws.reset();
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 1u);
                    // count == 0 in RawStart preserves state!
                    REQUIRE(is_ok(enc.emit_repair_batch(0u, nullptr, nullptr, scr)));
                    REQUIRE(enc.next_repair_seq() == 0u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 1u);

                    uint64_t seq = 0u;
                    uint64_t rseq = 0u;
                    const uint32_t edge_gaps[] = {10u, 6u, 7u, 6u, 6u};
                    for (size_t gi = 0u; gi < 5u; ++gi) {
                        for (uint32_t k = 0u; k < edge_gaps[gi]; ++k, ++seq) {
                            fill_packet(seq, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                        }
                        if (gi == 1u) {
                            // count == 0 in RawDirectActive must be a complete no-op!
                            REQUIRE(is_ok(enc.emit_repair_batch(0u, nullptr, nullptr, scr)));
                            REQUIRE(enc.next_repair_seq() == rseq);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                        }
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, seq, rseq++);
                        if (gi < 4u) {
                            // 10 -> mode=2; 6 -> streak=1; 7 -> streak=0 (reset!); 6 -> streak=1!
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 0u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                        } else {
                            // 2nd consecutive 6 -> switches immediately to Banked!
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 0u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
                        }
                    }

                    // RawStart multi-repair batch (n0=20, chunk_count==1, count==2 -> immediate Banked!)
                    ws.reset();
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    for (uint64_t s = 0u; s < 20u; ++s) {
                        fill_packet(s, salt, pkt.data(), S);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    }
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricChunkCount) == 1u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 1u);
                    std::vector<std::vector<uint8_t>> b2(2u, std::vector<uint8_t>(wlen));
                    uint8_t* p2[2] = {b2[0].data(), b2[1].data()};
                    RepairHeader h2[2]{};
                    REQUIRE(is_ok(enc.emit_repair_batch(2u, p2, h2, scr)));
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 0u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
                    verify_repair_matches_oracle(h2[0], b2[0], cfg, salt, 0u, 20u, 0u);
                    verify_repair_matches_oracle(h2[1], b2[1], cfg, salt, 0u, 20u, 1u);
                }

                // (b) 10% -> 25% switch + advance_window mid-direct -> clean one-way switch to banked!
                {
                    ws.reset();
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    uint64_t seq = 17u;  // nonzero start!
                    uint64_t exp_lo = 17u;
                    uint64_t rseq = 0u;
                    for (uint32_t step = 0u; step < 16u; ++step) {
                        for (uint32_t k = 0u; k < 10u; ++k, ++seq) {
                            fill_packet(seq, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                            if ((seq + 1u) - exp_lo > 128u) exp_lo = (seq + 1u) - 128u;
                        }
                        if (step == 14u) {
                            exp_lo += 19u;
                            REQUIRE(is_ok(enc.advance_window(exp_lo)));
                        }
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        if (step == 0u || step >= 14u) {
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, seq, rseq);
                        }
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                        ++rseq;
                    }
                    // Now switch cadence to 25% (cad=4): 1st dense stays direct, 2nd dense switches to banked!
                    for (uint32_t step = 0u; step < 6u; ++step) {
                        for (uint32_t k = 0u; k < 4u; ++k, ++seq) {
                            fill_packet(seq, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                            if ((seq + 1u) - exp_lo > 128u) exp_lo = (seq + 1u) - 128u;
                        }
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, seq, rseq++);
                        if (step == 0u) {
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                        } else {
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 0u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) >= 1u);
                        }
                    }
                }

                // (c) 10% -> frozen burst tail AND 10% -> emit_repair_batch(4) switch!
                {
                    ws.reset();
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    uint64_t seq = 0u;
                    uint64_t rseq = 0u;
                    for (uint32_t step = 0u; step < 14u; ++step) {
                        for (uint32_t k = 0u; k < 10u; ++k, ++seq) {
                            fill_packet(seq, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                        }
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        ++rseq;
                    }
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                    // Multi-repair batch(4) at rseq=14..17 crosses coset 0->1 and switches immediately to banked!
                    std::vector<std::vector<uint8_t>> b4(4u, std::vector<uint8_t>(wlen));
                    uint8_t* p4[4] = {b4[0].data(), b4[1].data(), b4[2].data(), b4[3].data()};
                    RepairHeader h4[4]{};
                    REQUIRE(is_ok(enc.emit_repair_batch(4u, p4, h4, scr)));
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 0u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 2u);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        verify_repair_matches_oracle(h4[k], b4[k], cfg, salt, seq - 128u, seq, rseq + k);
                    }
                    // Also verify 10% -> frozen burst tail transitions on 2nd frozen emit!
                    ws.reset();
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    seq = 0u;
                    rseq = 0u;
                    for (uint32_t step = 0u; step < 14u; ++step) {
                        for (uint32_t k = 0u; k < 10u; ++k, ++seq) {
                            fill_packet(seq, salt, pkt.data(), S);
                            REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                        }
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        ++rseq;
                    }
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                    for (uint32_t f = 0u; f < 4u; ++f) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, seq - 128u, seq, rseq++);
                        if (f == 0u) {
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                        } else {
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 0u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) >= 1u);
                        }
                    }
                }
            }
        }

        // (iii) C5 Rollovers (32,768 & exact kStreamMaxSequence final emit), UINT64_MAX exhaustion
        //       (+ count == 0 post-exhaustion no-op), full-sequence cross-ISA parity (incl. Neon),
        //       and live StreamEncoder -> StreamDecoder recovery explicitly proving C5 -> Banked!
        {
            const IsaLevel all_isas[] = {
                IsaLevel::Scalar, IsaLevel::Ssse3, IsaLevel::Avx128, IsaLevel::Avx2,
                IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni, IsaLevel::Neon,
            };
            std::vector<IsaLevel> isas;
            for (IsaLevel isa : all_isas) {
                if (isa_supported(isa)) {
                    isas.push_back(isa);
                }
            }
            REQUIRE(!isas.empty());
            for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
                StreamConfig cfg{};
                cfg.window_size = 128u;
                cfg.packet_bytes = 1409u;  // odd > 128!
                cfg.parity_field = field;
                cfg.key_seed = 0xC599u + static_cast<uint32_t>(field);
                const uint64_t salt = 0xC5990000ull ^ static_cast<uint64_t>(field);
                const size_t wlen = stream_repair_wire_bytes(cfg.packet_bytes, field);
                Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                std::vector<uint8_t> wire(wlen);

                // 32,768 wrap & exact kStreamMaxSequence ceiling emit in C5 direct mode!
                const uint64_t starts[2] = {32768ull - 128u - 17u, kStreamMaxSequence - 128u - 19u};
                for (uint32_t si = 0u; si < 2u; ++si) {
                    ws.reset();
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    const uint64_t s0 = starts[si];
                    const uint64_t s_end = (si == 0u) ? (32768ull + 128u + 23u) : kStreamMaxSequence;
                    uint64_t rseq = 0u;
                    bool emitted_at_max_seq = false;
                    for (uint64_t s = s0; s <= s_end; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        const bool cadence_hit = (((s - s0 + 1u) % 10u) == 0u);
                        const bool final_max_hit = (si == 1u && s == kStreamMaxSequence && !cadence_hit);
                        if (cadence_hit || final_max_hit) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            const uint64_t ingested = (s - s0) + 1u;
                            const uint64_t exp_lo = (ingested > 128u) ? (s + 1u - 128u) : s0;
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, s + 1u, rseq++);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                            if (s == kStreamMaxSequence) {
                                emitted_at_max_seq = true;
                            }
                        }
                    }
                    if (si == 1u) {
                        REQUIRE(emitted_at_max_seq);
                        REQUIRE(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) ==
                                Status::InvalidArgument);
                    }
                }

                // UINT64_MAX saturation directly inside C5 RawDirectActive + post-exhaustion count==0!
                {
                    ws.reset();
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(
                        enc, std::numeric_limits<uint64_t>::max() - 1u)));
                    for (uint64_t s = 0u; s < 10u; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    }
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 10u,
                                                 std::numeric_limits<uint64_t>::max() - 1u);
                    for (uint64_t s = 10u; s < 20u; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    }
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, 0u, 20u,
                                                 std::numeric_limits<uint64_t>::max());
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                    REQUIRE(enc.emit_repair(wire.data(), &hdr, scr) == Status::CapacityExceeded);
                    REQUIRE(is_ok(enc.emit_repair_batch(0u, nullptr, nullptr, scr)));
                    REQUIRE(enc.next_repair_seq() == std::numeric_limits<uint64_t>::max());
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                }

                // Full-sequence cross-ISA bit-exact parity in C5 direct mode (ALL 16 wires & headers!)
                std::vector<std::vector<uint8_t>> ref_isa_wires;
                std::vector<RepairHeader> ref_isa_hdrs;
                for (IsaLevel isa : isas) {
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());
                    ws.reset();
                    StreamEncoder enc;
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    std::vector<std::vector<uint8_t>> cur_wires;
                    std::vector<RepairHeader> cur_hdrs;
                    uint64_t rseq = 0u;
                    for (uint64_t s = 0u; s < 160u; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        if (((s + 1u) % 10u) == 0u) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            if (isa == IsaLevel::Scalar) {
                                const uint64_t exp_end = s + 1u;
                                const uint64_t exp_lo = (exp_end > 128u) ? (exp_end - 128u) : 0u;
                                verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq);
                            }
                            cur_wires.push_back(wire);
                            cur_hdrs.push_back(hdr);
                            ++rseq;
                        }
                    }
                    REQUIRE(cur_wires.size() == 16u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                    if (isa == IsaLevel::Scalar) {
                        ref_isa_wires = cur_wires;
                        ref_isa_hdrs = cur_hdrs;
                    } else {
                        REQUIRE(cur_wires == ref_isa_wires);
                        REQUIRE(std::memcmp(cur_hdrs.data(), ref_isa_hdrs.data(),
                                            cur_hdrs.size() * sizeof(RepairHeader)) == 0);
                    }
                }

                // Live StreamEncoder (C5 direct -> frozen tail banked) -> StreamDecoder E2E recovery!
                // Withholds the repair at s==159 so 10 live repairs + 1 direct tail (t==0) leave
                // recovery incomplete, and t==1 triggers C5 -> Banked (rb==1) to complete 12/12!
                {
                    ws.reset();
                    Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                    Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
                    StreamEncoder enc;
                    StreamDecoder dec;
                    RecoveryCheck rec{salt, cfg.packet_bytes, {}};
                    REQUIRE(is_ok(enc.reset(cfg, ws)));
                    REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));
                    std::vector<uint64_t> expected_lost;
                    for (uint64_t s = 0u; s < 260u; ++s) {
                        fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                        const bool lost = (s >= 140u && s < 152u);  // 12-pkt burst
                        if (lost) {
                            expected_lost.push_back(s);
                        } else {
                            REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dscr)));
                        }
                        if (((s + 1u) % 10u) == 0u) {
                            RepairHeader hdr{};
                            REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                            if (s >= 152u && s != 159u) {
                                REQUIRE(is_ok(dec.add_repair_packet(hdr, wire.data(), wire.size(), dscr)));
                            }
                        }
                    }
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                    REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                    REQUIRE(rec.recovered.size() < expected_lost.size());

                    // Tail emit t == 0: stays RawDirectActive (rb == 0), 11 eqs for 12 erasures -> incomplete!
                    {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        REQUIRE(is_ok(dec.add_repair_packet(hdr, wire.data(), wire.size(), dscr)));
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 2u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 0u);
                        REQUIRE(rec.recovered.size() < expected_lost.size());
                    }
                    // Tail emit t == 1: triggers exact C5 -> Banked switch (rb == 1) and completes 12/12!
                    {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        REQUIRE(is_ok(dec.add_repair_packet(hdr, wire.data(), wire.size(), dscr)));
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricHybridDirectMode) == 0u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricActiveState) == 2u);
                        REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == 1u);
                        REQUIRE(rec.recovered == expected_lost);
                    }
                }
            }
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 13: Round-2 R2-2A-Enc-Surgical — 1T Sliding-Window Zero-FFT V_4
//          PartialPolyAcc (partial_dir in {3, 4}), W<=128 DeferredFrontEmit &
//          Multi-Leaf Super-Block Fusion, Lazy Right-Leaf Deferral, Terminal
//          Singleton Fastpath, +0 B S=1408 WS/Scratch Pins, 0 Steady-State
//          Rebuilds, 7-ISA Bit-Parity, Mixed 1T<->4T<->Batch & Evict Disjointness,
//          and 64-Bit Sequence / UINT64_MAX Wraparound Torture
// ============================================================================
void test_r2_2a_sliding_window_poly_and_leaf_pacing() {
    std::printf("[Test 13] [R2-2A] +0 B S=1408 WS pins, 0-rebuild sliding sweep, PartialPolyAcc/DeferredFront, 7-ISA & wrap...\n");

    // 13A. Exact +0 B workspace & scratch invariance pins across S = 1408 (GF16 & GF32, W = 32..4096).
    {
        struct WsPin {
            StreamParityField field;
            uint32_t W;
            size_t ws;
            size_t scr;
        };
        const WsPin pins[] = {
            {StreamParityField::GF16,   32u,  181312u,  22592u},
            {StreamParityField::GF16,   64u,  226368u,  22592u},
            {StreamParityField::GF16,  128u,  339008u,  22592u},
            {StreamParityField::GF16,  256u,  587072u,  22592u},
            {StreamParityField::GF16,  512u, 1038144u,  22592u},
            {StreamParityField::GF16, 1024u, 1940288u,  22592u},
            {StreamParityField::GF16, 4096u, 6406976u,  90176u},
            {StreamParityField::GF32,   32u,  197696u,  49216u},
            {StreamParityField::GF32,   64u,  246848u,  49216u},
            {StreamParityField::GF32,  128u,  369728u,  49216u},
            {StreamParityField::GF32,  256u,  640320u,  49216u},
            {StreamParityField::GF32,  512u, 1132352u,  49216u},
            {StreamParityField::GF32, 1024u, 2116416u,  49216u},
            {StreamParityField::GF32, 4096u, 6988608u, 122944u},
        };
        for (size_t pi = 0u; pi < sizeof(pins) / sizeof(pins[0]); ++pi) {
            StreamConfig c{};
            c.window_size = pins[pi].W;
            c.packet_bytes = 1408u;
            c.parity_field = pins[pi].field;
            const size_t got_ws = StreamEncoder::required_workspace_bytes(c);
            const size_t got_scr = StreamEncoder::required_scratch_bytes(c);
            REQUIRE(got_ws > 0u && got_scr > 0u);
            if constexpr (sizeof(void*) == 8u && sizeof(size_t) == 8u) {
                REQUIRE(got_ws == pins[pi].ws);
                REQUIRE(got_scr == pins[pi].scr);
            }
        }
    }

    // 13B. Sliding-window sweep across GF16 & GF32, W in {32, 64, 100, 128, 256, 512, 700, 1024, 4096},
    //      S in {64, 512, 1200, 1408, 4096, 16384}, and cadences spanning 1..32!
    //      Verifies bit-exact direct-Cauchy oracle match, 0 steady-state rebuilds on W>=128 MTU
    //      streams, AND proves PartialPolyAcc left (dir==3) & right (dir==4) both activate on W=1024.
    {
        struct SweepCase {
            uint32_t W;
            size_t S;
            uint32_t cad;
            uint32_t extra_pkts;
            StreamParityField field;
            bool require_zero_steady_rb;
            bool require_poly_left;
            bool require_poly_right;
        };
        const SweepCase scases[] = {
            // Core MTU S=1408 GF16 & GF32 steady-state 0-rebuild & PartialPolyAcc activation:
            {  32u,  1408u,  4u,  128u, StreamParityField::GF16, false, false, false},
            {  64u,  1408u,  5u,  192u, StreamParityField::GF32, false, false, false},
            { 100u,  1408u,  4u,  256u, StreamParityField::GF16, false, false, false},
            { 128u,  1408u,  4u,  320u, StreamParityField::GF16,  true, false, false},
            { 128u,  1408u, 10u,  320u, StreamParityField::GF16,  true, false, false},
            { 128u,  1408u,  4u,  320u, StreamParityField::GF32,  true, false, false},
            { 256u,  1408u,  4u,  384u, StreamParityField::GF16,  true,  true, false},
            { 256u,  1408u, 10u,  480u, StreamParityField::GF32,  true,  true, false},
            { 512u,  1408u,  4u,  448u, StreamParityField::GF16,  true,  true, false},
            { 512u,  1408u, 10u,  560u, StreamParityField::GF32,  true,  true, false},
            { 700u,  1408u, 10u,  560u, StreamParityField::GF16,  true,  true, false},
            {1024u,  1408u,  4u,  640u, StreamParityField::GF16,  true,  true, false},
            {1024u,  1408u, 10u,  800u, StreamParityField::GF16,  true,  true,  true},
            {1024u,  1408u,  4u,  640u, StreamParityField::GF32,  true,  true, false},
            {1024u,  1408u, 10u,  800u, StreamParityField::GF32,  true,  true,  true},
            {4096u,  1408u,  4u,  512u, StreamParityField::GF16,  true, false, false},
            {4096u,  1408u, 10u,  640u, StreamParityField::GF32,  true, false, false},
            // Full cadence spectrum 1..32 & packet sizes {64, 512, 1200, 4096, 16384}:
            { 128u,    64u,  1u,  160u, StreamParityField::GF16, false, false, false},
            { 128u,   512u,  2u,  200u, StreamParityField::GF32,  true, false, false},
            { 256u,   512u,  3u,  260u, StreamParityField::GF16,  true,  true, false},
            { 512u,  1200u,  7u,  420u, StreamParityField::GF16,  true,  true, false},
            {1024u,  1200u, 13u,  650u, StreamParityField::GF16,  true,  true, false},
            {1024u,  4096u, 16u,  640u, StreamParityField::GF32, false, false, false},
            {1024u,  1408u, 20u,  720u, StreamParityField::GF16, false,  true, false},
            {1024u,  1408u, 25u,  750u, StreamParityField::GF32, false,  true, false},
            {1024u, 16384u, 32u,  640u, StreamParityField::GF16, false, false, false},
            // Odd packet sizes S in {63, 513, 1407, 1409} (direct_wire_emit == false, active_bytes == plane_stride):
            { 128u,    63u,  4u,  256u, StreamParityField::GF16, false, false, false},
            {1024u,    63u, 10u,  800u, StreamParityField::GF32,  true,  true,  true},
            { 128u,   513u,  4u,  256u, StreamParityField::GF16,  true, false, false},
            {1024u,   513u,  4u,  640u, StreamParityField::GF32,  true,  true, false},
            { 128u,  1407u,  4u,  256u, StreamParityField::GF32,  true, false, false},
            {1024u,  1407u, 10u,  800u, StreamParityField::GF16,  true,  true,  true},
            { 128u,  1409u,  4u,  256u, StreamParityField::GF16,  true, false, false},
            {1024u,  1409u, 10u,  800u, StreamParityField::GF32,  true,  true,  true},
        };

        for (size_t si = 0u; si < sizeof(scases) / sizeof(scases[0]); ++si) {
            const SweepCase& tc = scases[si];
            StreamConfig cfg{};
            cfg.window_size = tc.W;
            cfg.packet_bytes = tc.S;
            cfg.parity_field = tc.field;
            cfg.chunk_schedule = (si & 1u) ? StreamChunkSchedule::DyadicRamp : StreamChunkSchedule::Flat256;
            cfg.key_seed = static_cast<uint32_t>(0x13B0u + si * 31u);

            const uint64_t salt = 0x13B0000000000000ull ^ (static_cast<uint64_t>(si) * 0x9E3779B9ull);
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(tc.S);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            const uint32_t total_pkts = tc.W + tc.extra_pkts;
            uint64_t rseq = 0u;
            uint64_t rb_at_steady = 0u;
            bool captured_steady = false;
            bool saw_poly_left = false;
            bool saw_poly_right = false;

            for (uint32_t s = 0u; s < total_pkts; ++s) {
                fill_packet(s, salt, pkt.data(), tc.S);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (((s + 1u) % tc.cad) == 0u) {
                    if (!captured_steady && (s + 1u) >= tc.W + 128u) {
                        rb_at_steady = detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount);
                        captured_steady = true;
                    }
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    const uint64_t pdir = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDir);
                    if (pdir == 3u) {
                        saw_poly_left = true;
                    } else if (pdir == 4u) {
                        saw_poly_right = true;
                    }
                    const uint64_t exp_end = static_cast<uint64_t>(s) + 1u;
                    const uint64_t exp_lo = (exp_end > tc.W) ? (exp_end - tc.W) : 0u;
                    // Verify oracle at coset boundaries, during active poly partials, and regularly in steady state!
                    const bool check_orc =
                        (tc.S <= 1408u && tc.W <= 1024u)
                            ? ((rseq % 16u) == 0u || (rseq % 16u) == 6u || (rseq % 16u) == 13u ||
                               (rseq % 16u) == 15u || pdir == 3u || pdir == 4u)
                            : ((rseq % 16u) == 0u || (rseq % 16u) == 15u || s + tc.cad >= total_pkts);
                    if (check_orc) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq);
                    }
                    ++rseq;
                }
            }
            REQUIRE(rseq >= 16u);
            if (tc.require_zero_steady_rb) {
                REQUIRE(captured_steady);
                REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricRebuildCount) == rb_at_steady);
            }
            if (tc.require_poly_left) {
                REQUIRE(saw_poly_left);
            }
            if (tc.require_poly_right) {
                REQUIRE(saw_poly_right);
            }
        }
    }

    // 13C. Exact 7-ISA Bit-Parity across all host-supported ISAs (Scalar .. Avx512Gfni) on
    //      sliding-window MTU S=1408 (W=128 25% & W=1024 10%/25%, GF16 & GF32), PLUS mixed
    //      1T <-> 4T <-> emit_repair_batch(m=2..19) transitions & evict_stash tail-row disjointness
    //      torture while PartialPolyAcc is live!
    {
        const IsaLevel all_isas[] = {
            IsaLevel::Scalar,
            IsaLevel::Ssse3,
            IsaLevel::Avx128,
            IsaLevel::Avx2,
            IsaLevel::Avx2Gfni,
            IsaLevel::Avx512,
            IsaLevel::Avx512Gfni,
            IsaLevel::Neon,
        };
        std::vector<IsaLevel> host_isas;
        for (IsaLevel isa : all_isas) {
            if (isa_supported(isa)) {
                host_isas.push_back(isa);
            }
        }
        REQUIRE(!host_isas.empty());

        struct ParityCase {
            uint32_t W;
            uint32_t cad;
            uint32_t extra_pkts;
            StreamParityField field;
        };
        const ParityCase pcases[] = {
            { 128u,  4u, 192u, StreamParityField::GF16},
            { 128u,  4u, 192u, StreamParityField::GF32},
            {1024u,  4u, 320u, StreamParityField::GF16},
            {1024u, 10u, 480u, StreamParityField::GF16},
            {1024u, 10u, 480u, StreamParityField::GF32},
        };

        for (size_t pci = 0u; pci < sizeof(pcases) / sizeof(pcases[0]); ++pci) {
            const ParityCase& pc = pcases[pci];
            StreamConfig cfg{};
            cfg.window_size = pc.W;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = pc.field;
            cfg.key_seed = static_cast<uint32_t>(0x13C0u + pci * 19u);
            const uint64_t salt = 0x13C0000000000000ull ^ pci;

            std::vector<std::vector<uint8_t>> ref_wires;
            std::vector<RepairHeader> ref_hdrs;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(stream_repair_wire_bytes(cfg.packet_bytes, cfg.parity_field));

            for (IsaLevel isa : host_isas) {
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                ws.reset();
                StreamEncoder enc;
                REQUIRE(is_ok(enc.reset(cfg, ws)));

                std::vector<std::vector<uint8_t>> cur_wires;
                std::vector<RepairHeader> cur_hdrs;
                uint64_t rseq = 0u;
                const uint32_t total = pc.W + pc.extra_pkts;
                for (uint32_t s = 0u; s < total; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                    if (((s + 1u) % pc.cad) == 0u) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        if (isa == IsaLevel::Scalar && ((rseq % 16u) == 0u || (rseq % 16u) == 15u)) {
                            const uint64_t exp_end = static_cast<uint64_t>(s) + 1u;
                            const uint64_t exp_lo = (exp_end > pc.W) ? (exp_end - pc.W) : 0u;
                            verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq);
                        }
                        if (s + 1u >= pc.W) {
                            cur_wires.push_back(wire);
                            cur_hdrs.push_back(hdr);
                        }
                        ++rseq;
                    }
                }
                REQUIRE(!cur_wires.empty());
                if (isa == IsaLevel::Scalar) {
                    ref_wires = cur_wires;
                    ref_hdrs = cur_hdrs;
                } else {
                    REQUIRE(cur_wires == ref_wires);
                    REQUIRE(cur_hdrs.size() == ref_hdrs.size());
                    for (size_t hi = 0u; hi < cur_hdrs.size(); ++hi) {
                        REQUIRE(cur_hdrs[hi].win_start == ref_hdrs[hi].win_start);
                        REQUIRE(cur_hdrs[hi].win_end_exclusive == ref_hdrs[hi].win_end_exclusive);
                        REQUIRE(cur_hdrs[hi].repair_seq == ref_hdrs[hi].repair_seq);
                        REQUIRE(cur_hdrs[hi].repair_coord == ref_hdrs[hi].repair_coord);
                        REQUIRE(cur_hdrs[hi].flags == ref_hdrs[hi].flags);
                        REQUIRE(cur_hdrs[hi].reserved == ref_hdrs[hi].reserved);
                    }
                }
            }
        }

        // Mixed 1T PartialPolyAcc -> 4T ThreadPool -> emit_repair_batch(m in {2, 7, 15, 16, 19}) &
        // evict_stash tail-row disjointness torture (crossing evict_row_cap - 16 with has_written == 1)!
        ThreadPool pool(4u);
        const ParallelForFn pf4 = pool.parallel_for_fn();
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            cfg.key_seed = 0x13CDu ^ static_cast<uint32_t>(field);
            const uint64_t salt = 0x13CD000000000000ull ^ static_cast<uint64_t>(field);

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            const size_t rbytes = enc.repair_wire_bytes();
            std::vector<uint8_t> wire(rbytes);
            uint64_t seq = 0u;
            uint64_t rseq = 0u;
            uint64_t exp_ws = 0u;

            auto ingest_one = [&](uint64_t s_cur) {
                fill_packet(s_cur, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s_cur, pkt.data())));
                if (s_cur + 1u > cfg.window_size) {
                    const uint64_t slide_ws = (s_cur + 1u) - cfg.window_size;
                    if (slide_ws > exp_ws) {
                        exp_ws = slide_ws;
                    }
                }
                REQUIRE(enc.window_start() == exp_ws);
            };

            // (i) Advance sliding stream until next_bank has an active PartialPolyAcc (dir == 3 or 4):
            bool hit_live_poly_4t = false;
            for (; seq < 1600u; ++seq) {
                ingest_one(seq);
                if (((seq + 1u) % 10u) == 0u) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    ++rseq;
                    const uint64_t pdir = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDir);
                    if (seq >= 1100u && (pdir == 3u || pdir == 4u)) {
                        // Switch abruptly to 4T while PartialPolyAcc is live!
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_ws, seq + 1u, rseq);
                        ++rseq;
                        hit_live_poly_4t = true;
                        ++seq;
                        break;
                    }
                }
            }
            REQUIRE(hit_live_poly_4t);

            // (ii) Trigger live PartialPolyAcc before EACH burst m in {2, 7, 15, 16, 19} and oracle-verify ALL outputs!
            const uint32_t batch_sizes[] = {2u, 7u, 15u, 16u, 19u};
            for (size_t bsi = 0u; bsi < sizeof(batch_sizes) / sizeof(batch_sizes[0]); ++bsi) {
                const uint32_t burst_m = batch_sizes[bsi];
                bool hit_batch = false;
                const uint64_t seq_limit = seq + 800u;
                for (; seq < seq_limit; ++seq) {
                    ingest_one(seq);
                    if (((seq + 1u) % 10u) == 0u) {
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        ++rseq;
                        const uint64_t pdir = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDir);
                        if (pdir == 3u || pdir == 4u) {
                            std::vector<std::vector<uint8_t>> bbufs(burst_m, std::vector<uint8_t>(rbytes));
                            std::vector<uint8_t*> bptrs(burst_m);
                            std::vector<RepairHeader> bhdrs(burst_m);
                            for (uint32_t bi = 0u; bi < burst_m; ++bi) {
                                bptrs[bi] = bbufs[bi].data();
                            }
                            REQUIRE(is_ok(enc.emit_repair_batch(burst_m, bptrs.data(), bhdrs.data(), scr)));
                            for (uint32_t bi = 0u; bi < burst_m; ++bi) {
                                verify_repair_matches_oracle(bhdrs[bi], bbufs[bi], cfg, salt,
                                                             exp_ws, seq + 1u, rseq + bi);
                            }
                            rseq += burst_m;
                            hit_batch = true;
                            ++seq;
                            break;
                        }
                    }
                }
                REQUIRE(hit_batch);
            }

            // (iii) Prove evict_stash tail-row disjointness (evict_rows_used + c.size > evict_row_cap - 16):
            //       Wait for live PartialPolyAcc with next_bank.cov_lo < next_bank.cov_hi (has_written == 1,
            //       so PartialPolyAcc lives in evict_planes[evict_row_cap - 16 ..]) AND c_lo + 128 <= partial_lo,
            //       then retire 128 committed rows (> evict_row_cap - 16 = 48) strictly BEFORE partial_lo!
            //       Assert immediate PartialPolyAcc invalidation (pdir -> 0) and oracle-verify 32 repairs (>= 2 rollovers).
            const uint64_t ev_cap = detail::stream_encoder_test_get_metric(enc, kMetricEvictRowCap);
            REQUIRE(ev_cap == 64u);
            bool hit_live_poly_evict = false;
            const uint64_t ev_limit = seq + 1200u;
            for (; seq < ev_limit; ++seq) {
                ingest_one(seq);
                if (((seq + 1u) % 10u) == 0u) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    ++rseq;
                    const uint64_t pdir = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDir);
                    const uint64_t nlo = detail::stream_encoder_test_get_metric(enc, kMetricNextCovLo);
                    const uint64_t nhi = detail::stream_encoder_test_get_metric(enc, kMetricNextCovHi);
                    const uint64_t c_begin = enc.committed_begin();
                    if ((pdir == 3u || pdir == 4u) && (nlo < nhi)) {
                        const uint64_t p_lo = detail::stream_encoder_test_get_metric(enc, kMetricNextPartialLo);
                        // Ensure advancing to c_begin + 128 retires > ev_cap - 16 = 48 committed rows
                        // strictly BEFORE p_lo (so only the evict_stash tail-row disjointness guard fires!).
                        if (c_begin + 128u <= p_lo) {
                            const uint64_t target_ws = c_begin + 128u;
                            REQUIRE(target_ws > exp_ws);
                            REQUIRE(is_ok(enc.advance_window(target_ws)));
                            exp_ws = target_ws;
                            REQUIRE(enc.window_start() == exp_ws);
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricNextPartialDir) == 0u);
                            // Emit 32 repairs (>= 2 full 16-slot coset rollovers) and oracle-verify every single one!
                            for (uint32_t k = 0u; k < 32u; ++k) {
                                REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                                verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_ws, seq + 1u, rseq);
                                ++rseq;
                            }
                            hit_live_poly_evict = true;
                            break;
                        }
                    }
                }
            }
            REQUIRE(hit_live_poly_evict);
        }

        // (iv) W <= 128 DeferredFrontEmit interruption torture (GF16 & GF32, even S=1408 & odd S=1409):
        //      Trigger a straddling 16-row front chunk (DeferredFrontEmit -> evict_entries[0] live),
        //      then immediately interrupt before the next quiet drain slot with:
        //      (a) advance_window, (b) add_source_packet burst, (c) emit_repair_batch(m in {2,7,15,16,19}),
        //      and (d) 4T ThreadPool emit_repair — oracle-verifying EVERY emitted repair!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            const size_t pkt_sz = (field == StreamParityField::GF16) ? 1408u : 1409u;
            StreamConfig cfg{};
            cfg.window_size = 128u;
            cfg.packet_bytes = pkt_sz;
            cfg.parity_field = field;
            cfg.key_seed = 0x13CEu ^ static_cast<uint32_t>(field);
            const uint64_t salt = 0x13CE000000000000ull ^ static_cast<uint64_t>(field);

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            std::vector<uint8_t> pkt(pkt_sz);
            const size_t rbytes = stream_repair_wire_bytes(pkt_sz, field);
            std::vector<uint8_t> wire(rbytes);

            auto setup_deferred_front = [&](StreamEncoder& enc, uint64_t& seq_out,
                                            uint64_t& rseq_out, uint64_t& ws_out) {
                ws.reset();
                REQUIRE(is_ok(enc.reset(cfg, ws)));
                seq_out = 0u;
                rseq_out = 0u;
                ws_out = 0u;
                bool triggered = false;
                for (; seq_out < 320u; ++seq_out) {
                    fill_packet(seq_out, salt, pkt.data(), pkt_sz);
                    REQUIRE(is_ok(enc.add_source_packet(seq_out, pkt.data())));
                    if (seq_out + 1u > cfg.window_size) {
                        ws_out = (seq_out + 1u) - cfg.window_size;
                    }
                    if (((seq_out + 1u) % 4u) == 0u) {
                        const uint64_t pf_before = detail::stream_encoder_test_get_metric(enc, kMetricPendingSize);
                        const bool non_terminal = ((rseq_out & 15u) < 15u);
                        RepairHeader hdr{};
                        REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, ws_out, seq_out + 1u, rseq_out);
                        ++rseq_out;
                        if (seq_out >= 128u && pf_before == 16u && non_terminal) {
                            REQUIRE(detail::stream_encoder_test_get_metric(enc, kMetricPendingSize) == 0u);
                            ++seq_out;
                            triggered = true;
                            break;
                        }
                    }
                }
                REQUIRE(triggered);
            };

            // (iv-a) Immediate advance_window while DeferredFrontEmit evict_entries[0] is pending drain:
            {
                StreamEncoder enc;
                uint64_t seq = 0u, rseq = 0u, exp_ws = 0u;
                setup_deferred_front(enc, seq, rseq, exp_ws);
                exp_ws += 20u;
                REQUIRE(is_ok(enc.advance_window(exp_ws)));
                REQUIRE(enc.window_start() == exp_ws);
                for (uint32_t k = 0u; k < 20u; ++k) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_ws, seq, rseq++);
                }
            }

            // (iv-b) Immediate add_source_packet burst (+18 pkts crossing another chunk boundary):
            {
                StreamEncoder enc;
                uint64_t seq = 0u, rseq = 0u, exp_ws = 0u;
                setup_deferred_front(enc, seq, rseq, exp_ws);
                for (uint32_t add = 0u; add < 18u; ++add, ++seq) {
                    fill_packet(seq, salt, pkt.data(), pkt_sz);
                    REQUIRE(is_ok(enc.add_source_packet(seq, pkt.data())));
                    exp_ws = (seq + 1u) - cfg.window_size;
                }
                REQUIRE(enc.window_start() == exp_ws);
                for (uint32_t k = 0u; k < 20u; ++k) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_ws, seq, rseq++);
                }
            }

            // (iv-c) Immediate emit_repair_batch for m in {2, 7, 15, 16, 19}:
            for (uint32_t burst_m : {2u, 7u, 15u, 16u, 19u}) {
                StreamEncoder enc;
                uint64_t seq = 0u, rseq = 0u, exp_ws = 0u;
                setup_deferred_front(enc, seq, rseq, exp_ws);
                std::vector<std::vector<uint8_t>> bbufs(burst_m, std::vector<uint8_t>(rbytes));
                std::vector<uint8_t*> bptrs(burst_m);
                std::vector<RepairHeader> bhdrs(burst_m);
                for (uint32_t bi = 0u; bi < burst_m; ++bi) {
                    bptrs[bi] = bbufs[bi].data();
                }
                REQUIRE(is_ok(enc.emit_repair_batch(burst_m, bptrs.data(), bhdrs.data(), scr)));
                for (uint32_t bi = 0u; bi < burst_m; ++bi) {
                    verify_repair_matches_oracle(bhdrs[bi], bbufs[bi], cfg, salt, exp_ws, seq, rseq + bi);
                }
            }

            // (iv-d) Immediate 4T ThreadPool emit_repair:
            {
                StreamEncoder enc;
                uint64_t seq = 0u, rseq = 0u, exp_ws = 0u;
                setup_deferred_front(enc, seq, rseq, exp_ws);
                for (uint32_t k = 0u; k < 20u; ++k) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr, pf4)));
                    verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_ws, seq, rseq++);
                }
            }
        }
    }

    // 13D. 64-Bit Sequence Wraparound (32,768, 2^32, 2^48, kStreamMaxSequence) + UINT64_MAX
    //      repair_seq exhaustion during active sliding-window MTU leaf/poly pacing!
    {
        struct WrapCase {
            uint64_t boundary;
            uint32_t W;
            uint32_t cad;
            StreamParityField field;
            uint64_t base;
            uint32_t count;
            bool is_max_seq;
        };
        const WrapCase wcases[] = {
            {32768ull,             128u,  4u, StreamParityField::GF16, 32768ull - 256ull,             640u,  false},
            {uint64_t{1u} << 32u, 1024u, 10u, StreamParityField::GF16, (uint64_t{1u} << 32u) - 1152u, 2400u, false},
            {uint64_t{1u} << 48u,  128u,  4u, StreamParityField::GF32, (uint64_t{1u} << 48u) - 256u,  640u,  false},
            {kStreamMaxSequence,  1024u, 10u, StreamParityField::GF32, kStreamMaxSequence + 1ull - 1408ull, 1408u, true},
        };
        for (size_t bi = 0u; bi < sizeof(wcases) / sizeof(wcases[0]); ++bi) {
            const WrapCase& wc = wcases[bi];
            if (!wc.is_max_seq) {
                // Guarantee full sliding window strictly precedes boundary AND strictly passes boundary!
                REQUIRE(wc.base + wc.W < wc.boundary);
                REQUIRE(wc.base + wc.count > wc.boundary + wc.W);
            } else {
                REQUIRE(wc.base + (wc.count - 1u) == kStreamMaxSequence);
            }
            StreamConfig cfg{};
            cfg.window_size = wc.W;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = wc.field;
            cfg.key_seed = static_cast<uint32_t>(0x13D0u + bi * 23u);
            const uint64_t salt = 0x13D0000000000000ull ^ bi;

            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            uint64_t rseq = 0u;
            bool emitted_before_boundary = false;
            bool emitted_straddling_boundary = false;
            bool emitted_after_boundary = false;
            for (uint32_t i = 0u; i < wc.count; ++i) {
                const uint64_t cur_seq = wc.base + i;
                fill_packet(cur_seq, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(cur_seq, pkt.data())));
                if (((i + 1u) % wc.cad) == 0u) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    const uint64_t exp_end = cur_seq + 1u;
                    const uint64_t exp_lo = (i + 1u > wc.W) ? (exp_end - wc.W) : wc.base;
                    if (exp_end <= wc.boundary) {
                        emitted_before_boundary = true;
                    } else if (exp_lo < wc.boundary && exp_end > wc.boundary) {
                        emitted_straddling_boundary = true;
                    } else if (exp_lo >= wc.boundary) {
                        emitted_after_boundary = true;
                    }
                    if ((rseq % 16u) == 0u || (rseq % 16u) == 15u || i + wc.cad >= wc.count ||
                        (exp_lo < wc.boundary && exp_end >= wc.boundary && (rseq % 4u) == 0u)) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, rseq);
                    }
                    ++rseq;
                }
            }
            if (!wc.is_max_seq) {
                REQUIRE(emitted_before_boundary);
                REQUIRE(emitted_straddling_boundary);
                REQUIRE(emitted_after_boundary);
            } else {
                REQUIRE(enc.add_source_packet(kStreamMaxSequence + 1u, pkt.data()) == Status::InvalidArgument);
            }
        }

        // UINT64_MAX exhaustion while sliding W=1024 (PartialPolyAcc & terminal singleton) & W=128 (DeferredFrontEmit):
        for (uint32_t W : {128u, 1024u}) {
            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = (W == 1024u) ? StreamParityField::GF16 : StreamParityField::GF32;
            cfg.key_seed = 0x13DFu ^ W;
            const uint64_t salt = 0x13DF000000000000ull ^ W;
            Workspace ws(StreamEncoder::required_workspace_bytes(cfg));
            Workspace scr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ws)));

            const uint32_t cad = (W == 1024u) ? 10u : 4u;
            const uint64_t total_repairs = static_cast<uint64_t>((W + 256u) / cad);
            const uint64_t r_start = std::numeric_limits<uint64_t>::max() - (total_repairs - 1u);
            REQUIRE(is_ok(detail::stream_encoder_test_set_repair_seq(enc, r_start)));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            std::vector<uint8_t> wire(enc.repair_wire_bytes());
            uint64_t cur_r = r_start;
            uint64_t emitted_cnt = 0u;
            for (uint32_t s = 0u; s < W + 256u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (((s + 1u) % cad) == 0u) {
                    RepairHeader hdr{};
                    REQUIRE(is_ok(enc.emit_repair(wire.data(), &hdr, scr)));
                    const uint64_t exp_end = static_cast<uint64_t>(s) + 1u;
                    const uint64_t exp_lo = (exp_end > W) ? (exp_end - W) : 0u;
                    if (emitted_cnt + 20u >= total_repairs) {
                        verify_repair_matches_oracle(hdr, wire, cfg, salt, exp_lo, exp_end, cur_r);
                    }
                    ++emitted_cnt;
                    if (emitted_cnt < total_repairs) {
                        ++cur_r;
                    }
                }
            }
            REQUIRE(emitted_cnt == total_repairs);
            REQUIRE(cur_r == std::numeric_limits<uint64_t>::max());
            RepairHeader ov_hdr{};
            REQUIRE(enc.emit_repair(wire.data(), &ov_hdr, scr) == Status::CapacityExceeded);
        }
    }

    std::printf("  -> PASS\n");
}

// ============================================================================
// Test 14: [NW-1 / R2-2A-Dec] StreamDecoder Hot/Cold Working-Set Split,
//          Bounded Hot Scratch, Hot<->Cold Equation & prref Promotion,
//          Transactional Rollback Parity, 64-Offset Alignment, and 7-ISA/4T
// ============================================================================
void test_nw1_decoder_hot_cold_working_set() {
    std::printf("[Test 14] [NW-1 / R2-2A-Dec] Hot/cold 0xA5 resident cap, cold overflow/return, prref promo, tx rollback, 7-ISA/4T...\n");

    auto count_touched_pages = [](const uint8_t* buf, size_t nbytes, uint8_t poison) noexcept -> size_t {
        size_t pages = 0u;
        for (size_t off = 0u; off < nbytes; off += 4096u) {
            const size_t lim = (off + 4096u < nbytes) ? (off + 4096u) : nbytes;
            for (size_t i = off; i < lim; ++i) {
                if (buf[i] != poison) {
                    ++pages;
                    break;
                }
            }
        }
        return pages;
    };

    auto range_all_equal = [](const uint8_t* buf, size_t begin, size_t end, uint8_t poison) noexcept -> bool {
        for (size_t i = begin; i < end; ++i) {
            if (buf[i] != poison) {
                return false;
            }
        }
        return true;
    };

    auto next_rng64 = [](uint64_t& st) noexcept -> uint64_t {
        st ^= st << 13u;
        st ^= st >> 7u;
        st ^= st << 17u;
        return st;
    };

    // 14A. Exact 0xA5 Hot Prefix / Untouched Cold Tail & Resident Page Budget Audit (seed = 987):
    //      W = 1024, S in {1200, 1408}, GF16 & GF32, 10% (5% drop) & 25% (15% drop),
    //      verifying both verify_wire_consistency = false & true, reset() <= 64 KiB,
    //      dec_sc hwm <= 96/128 KiB, total touched pages <= 2.87 / 3.35 / 3.55 MiB,
    //      and 100% untouched 0xA5 cold tail!
    {
        struct MemCase {
            size_t S;
            StreamParityField field;
            uint32_t cad;
            uint32_t drop_pct;
            bool verify_wire;
            size_t max_total_bytes;
            size_t max_sc_hwm;
            size_t cold_tail_bytes;
        };
        const MemCase mcases[] = {
            {1200u, StreamParityField::GF16, 10u,  5u, false, 3009413u,  98304u, 3407872u},  // <= 2.87 MiB, >= 3.25 MiB cold tail
            {1200u, StreamParityField::GF16,  4u, 15u, true,  3040870u,  98304u, 3407872u},  // <= 2.90 MiB
            {1408u, StreamParityField::GF16, 10u,  5u, false, 3512729u,  98304u, 3932160u},  // <= 3.35 MiB, >= 3.75 MiB cold tail
            {1408u, StreamParityField::GF16,  4u, 15u, true,  3512729u,  98304u, 3932160u},  // <= 3.35 MiB
            {1408u, StreamParityField::GF32, 10u,  5u, false, 3722444u, 131072u, 4980736u},  // <= 3.55 MiB, >= 4.75 MiB cold tail
        };

        for (size_t ci = 0u; ci < sizeof(mcases) / sizeof(mcases[0]); ++ci) {
            const MemCase& mc = mcases[ci];
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = mc.S;
            cfg.parity_field = mc.field;
            cfg.key_seed = 987u;
            cfg.verify_wire_consistency = mc.verify_wire;

            const size_t ews_b = StreamEncoder::required_workspace_bytes(cfg);
            const size_t esc_b = StreamEncoder::required_scratch_bytes(cfg);
            const size_t dws_b = StreamDecoder::required_workspace_bytes(cfg);
            const size_t dsc_b = StreamDecoder::required_scratch_bytes(cfg);
            REQUIRE(dws_b > mc.cold_tail_bytes);

            Workspace ews(ews_b);
            Workspace esc(esc_b);
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));

            constexpr uint8_t kPoison = 0xA5u;
            std::vector<uint8_t> dws_raw(dws_b + 64u, kPoison);
            std::vector<uint8_t> dsc_raw(dsc_b + 64u, kPoison);
            const uintptr_t dws_p = (reinterpret_cast<uintptr_t>(dws_raw.data()) + 63u) & ~uintptr_t{63u};
            const uintptr_t dsc_p = (reinterpret_cast<uintptr_t>(dsc_raw.data()) + 63u) & ~uintptr_t{63u};
            uint8_t* dws_buf = reinterpret_cast<uint8_t*>(dws_p);
            uint8_t* dsc_buf = reinterpret_cast<uint8_t*>(dsc_p);

            Workspace dws = Workspace::from_external(dws_buf, dws_b);
            Workspace dsc = Workspace::from_external(dsc_buf, dsc_b);

            const uint64_t salt = 0x14A0000000000000ull ^ (ci * 977ull);
            RecoveryCheck rec{salt, mc.S, {}};
            StreamDecoder dec;
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));

            // Lazy reset invariant: reset() must touch <= 64 KiB (no O(max_eqs) zero/init loop!).
            const size_t rst_pages = count_touched_pages(dws_buf, dws_b, kPoison);
            REQUIRE(rst_pages * 4096u <= 65536u);

            std::vector<uint8_t> pkt(mc.S);
            const size_t rwire = enc.repair_wire_bytes();
            std::vector<uint8_t> rbuf(rwire);
            uint64_t rng = 987ull ^ (ci * 0x9E3779B97F4A7C15ull);
            uint64_t expected_drops = 0u;
            size_t max_sc_hwm = 0u;

            // Stream 3,072 packets (crossing full ring_cap = 2,048 wraparound!) + up to 32 trailing repairs.
            for (uint64_t s = 0u; s < 3072u; ++s) {
                fill_packet(s, salt, pkt.data(), mc.S);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                const bool drop = (s >= 64u) && (s < 3008u) && ((next_rng64(rng) % 100u) < mc.drop_pct);
                if (!drop) {
                    dsc.reset();
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
                    if (dsc.high_water_mark() > max_sc_hwm) {
                        max_sc_hwm = dsc.high_water_mark();
                    }
                } else {
                    ++expected_drops;
                }
                if (((s + 1u) % mc.cad) == 0u) {
                    RepairHeader hdr{};
                    esc.reset();
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                    dsc.reset();
                    REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
                    if (dsc.high_water_mark() > max_sc_hwm) {
                        max_sc_hwm = dsc.high_water_mark();
                    }
                }
            }
            for (uint32_t tail_r = 0u; tail_r < 32u && dec.unresolved_erasure_count() > 0u; ++tail_r) {
                RepairHeader hdr{};
                esc.reset();
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                dsc.reset();
                REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
                if (dsc.high_water_mark() > max_sc_hwm) {
                    max_sc_hwm = dsc.high_water_mark();
                }
            }
            REQUIRE(expected_drops > 50u);
            REQUIRE(rec.recovered.size() == expected_drops);
            REQUIRE(dec.active_equation_count() == 0u);
            REQUIRE(dec.unresolved_erasure_count() == 0u);

            const size_t ws_pages = count_touched_pages(dws_buf, dws_b, kPoison);
            const size_t sc_pages = count_touched_pages(dsc_buf, dsc_b, kPoison);
            REQUIRE(max_sc_hwm <= mc.max_sc_hwm);
            REQUIRE((ws_pages + sc_pages) * 4096u <= mc.max_total_bytes);
            // Every byte in the cold tail MUST remain 0xA5 untouched!
            REQUIRE(range_all_equal(dws_buf, dws_b - mc.cold_tail_bytes, dws_b, kPoison));
        }
    }

    // 14B. Hot -> Cold -> Hot Equation Pool Overflow (E = 128 > kHotEqCap = 64) & Priority Return:
    //      Overflow into cold_eq_planes + cold_free_stack, recover bit-exact, re-poison cold tail
    //      back to 0xA5 once active_equation_count() == 0, then stream 1,500 steady-state packets
    //      and assert EVERY byte of the re-poisoned cold tail stays 0xA5 (proving hot_free_stack
    //      priority immediately re-confines active equations to [0..63])!
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 1024u;
        cfg.packet_bytes = (field == StreamParityField::GF16) ? 1408u : 1409u;
        cfg.parity_field = field;
        cfg.key_seed = 0x14B0u + static_cast<uint32_t>(field);
        cfg.verify_wire_consistency = true;

        const size_t dws_b = StreamDecoder::required_workspace_bytes(cfg);
        const size_t dsc_b = StreamDecoder::required_scratch_bytes(cfg);
        const size_t cold_tail = (field == StreamParityField::GF16) ? 3932160u : 4980736u;
        REQUIRE(dws_b > cold_tail);

        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, ews)));

        constexpr uint8_t kPoison = 0xA5u;
        std::vector<uint8_t> dws_raw(dws_b + 64u, kPoison);
        uint8_t* dws_buf = reinterpret_cast<uint8_t*>(
            (reinterpret_cast<uintptr_t>(dws_raw.data()) + 63u) & ~uintptr_t{63u});
        Workspace dws = Workspace::from_external(dws_buf, dws_b);
        Workspace dsc(dsc_b);

        const uint64_t salt = 0x14B0000000000000ull ^ static_cast<uint64_t>(field);
        RecoveryCheck rec{salt, cfg.packet_bytes, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));

        std::vector<uint8_t> pkt(cfg.packet_bytes);
        const size_t rwire = enc.repair_wire_bytes();
        std::vector<uint8_t> rbuf(rwire);

        // Phase 1: Drop 128 contiguous packets [200..327] inside [0..1023], emit 128 repairs -> cold overflow!
        for (uint64_t s = 0u; s < 1024u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            if (s < 200u || s >= 328u) {
                dsc.reset();
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
            }
        }
        for (uint32_t r = 0u; r < 128u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
            if (r == 80u) {
                REQUIRE(dec.active_equation_count() > 64u);
            }
        }
        REQUIRE(rec.recovered.size() == 128u);
        REQUIRE(dec.active_equation_count() == 0u);
        // Confirm cold_eq_planes WAS actually used during E = 128 (> 64)!
        REQUIRE(!range_all_equal(dws_buf, dws_b - cold_tail, dws_b, kPoison));

        // Phase 2: Re-poison cold tail back to 0xA5 and stream 1,500 steady-state packets (5% loss).
        std::memset(dws_buf + (dws_b - cold_tail), kPoison, cold_tail);
        uint64_t rng = 0x14B2987ull ^ static_cast<uint64_t>(field);
        uint64_t phase2_drops = 0u;
        for (uint64_t s = 1024u; s < 2524u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            const bool drop = (s < 2480u) && ((next_rng64(rng) % 100u) < 5u);
            if (!drop) {
                dsc.reset();
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
            } else {
                ++phase2_drops;
            }
            if (((s + 1u) % 10u) == 0u) {
                RepairHeader hdr{};
                esc.reset();
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                dsc.reset();
                REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
            }
        }
        for (uint32_t tail_r = 0u; tail_r < 32u && dec.unresolved_erasure_count() > 0u; ++tail_r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        REQUIRE(phase2_drops > 20u);
        REQUIRE(rec.recovered.size() == 128u + phase2_drops);
        REQUIRE(dec.active_equation_count() == 0u);
        // Priority hot_free_stack return: cold tail MUST stay 100% 0xA5 untouched!
        REQUIRE(range_all_equal(dws_buf, dws_b - cold_tail, dws_b, kPoison));
    }

    // 14C. Hot -> Cold `prref` Lossless Promotion & Re-bind (E = 48 -> E = 96 Mid-Component
    //      Staggered Staircase, then E = 24 Re-bind to hot_prref, GF16 & GF32, odd S = 1409):
    for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
        StreamConfig cfg{};
        cfg.window_size = 1024u;
        cfg.packet_bytes = 1409u;
        cfg.parity_field = field;
        cfg.key_seed = 0x14C0u + static_cast<uint32_t>(field);
        cfg.verify_wire_consistency = true;

        const size_t dws_b = StreamDecoder::required_workspace_bytes(cfg);
        const size_t dsc_b = StreamDecoder::required_scratch_bytes(cfg);
        // `cold_prref` occupies the final >= 1.0 MiB (GF16) / >= 2.0 MiB (GF32) of dec_ws!
        const size_t cold_prref_tail = (field == StreamParityField::GF16) ? 1048576u : 2097152u;
        REQUIRE(dws_b > cold_prref_tail);

        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        REQUIRE(is_ok(enc.reset(cfg, ews)));

        constexpr uint8_t kPoison = 0xA5u;
        std::vector<uint8_t> dws_raw(dws_b + 64u, kPoison);
        uint8_t* dws_buf = reinterpret_cast<uint8_t*>(
            (reinterpret_cast<uintptr_t>(dws_raw.data()) + 63u) & ~uintptr_t{63u});
        Workspace dws = Workspace::from_external(dws_buf, dws_b);
        Workspace dsc(dsc_b);

        const uint64_t salt = 0x14C0000000000000ull ^ static_cast<uint64_t>(field);
        RecoveryCheck rec{salt, cfg.packet_bytes, {}};
        StreamDecoder dec;
        REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));

        std::vector<uint8_t> pkt(cfg.packet_bytes);
        const size_t rwire = enc.repair_wire_bytes();
        std::vector<uint8_t> rbuf(rwire);

        // Staggered staircase part 1: sources [0..147] with [100..147] (48 pkts) dropped;
        // emit 16 repairs spanning [0..124) and 16 repairs spanning [0..148) -> triggers hot_prref (E = 48 <= 64)!
        for (uint64_t s = 0u; s < 124u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            if (s < 100u) {
                dsc.reset();
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
            }
        }
        for (uint32_t r = 0u; r < 16u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        for (uint64_t s = 124u; s < 148u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        for (uint32_t r = 0u; r < 16u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        // At E = 48 <= 64, prref MUST still reside in hot_prref -> cold_prref tail 100% 0xA5!
        REQUIRE(dec.active_equation_count() == 32u);
        REQUIRE(range_all_equal(dws_buf, dws_b - cold_prref_tail, dws_b, kPoison));

        // Part 2: Extend staircase by dropping [148..195] (total E = 96 > 64) and emitting 64 repairs
        // over [0..196) -> promotes hot_prref -> cold_prref losslessly and solves all 96 packets!
        for (uint64_t s = 148u; s < 196u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        for (uint32_t r = 0u; r < 64u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        REQUIRE(rec.recovered.size() == 96u);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(!range_all_equal(dws_buf, dws_b - cold_prref_tail, dws_b, kPoison));

        // Part 3: Re-poison cold_prref tail back to 0xA5, run a small E = 24 staggered staircase
        // over [300..323] -> recovers all 24 packets bit-exact while cold_prref stays 100% 0xA5!
        std::memset(dws_buf + (dws_b - cold_prref_tail), kPoison, cold_prref_tail);
        for (uint64_t s = 196u; s < 312u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            if (s < 300u) {
                dsc.reset();
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
            }
        }
        for (uint32_t r = 0u; r < 8u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        for (uint64_t s = 312u; s < 324u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        for (uint32_t r = 0u; r < 16u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        REQUIRE(rec.recovered.size() == 120u);
        REQUIRE(dec.active_equation_count() == 0u);
        REQUIRE(range_all_equal(dws_buf, dws_b - cold_prref_tail, dws_b, kPoison));

        // Part 4 (P1-1 regression): Coexisting live hot_prref component (E = 24 <= 64) + disjoint
        // scratch-only staircase component (E = 534 > prref_col_cap = 512, <= rref_limit = 1024)
        // MUST NOT fault or promote `cold_prref_*`!
        for (uint64_t s = 324u; s < 412u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            if (s < 400u) {
                dsc.reset();
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
            }
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        for (uint64_t s = 412u; s < 424u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        REQUIRE(dec.active_equation_count() == 8u);
        REQUIRE(range_all_equal(dws_buf, dws_b - cold_prref_tail, dws_b, kPoison));

        // Advance to disjoint component B [1440..1973] (E = 534 > prref_col_cap = 512) while
        // component A [400..423] stays retained in ring_cap = 2048 (`min_retained = 0`).
        for (uint64_t s = 424u; s < 1970u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            if (s < 1440u) {
                dsc.reset();
                REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
            }
        }
        for (uint32_t r = 0u; r < 2u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        for (uint64_t s = 1970u; s < 1974u; ++s) {
            fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
            REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
        }
        for (uint32_t r = 0u; r < 2u; ++r) {
            RepairHeader hdr{};
            esc.reset();
            REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
            dsc.reset();
            REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
        }
        REQUIRE(dec.active_equation_count() == 12u);
        REQUIRE(range_all_equal(dws_buf, dws_b - cold_prref_tail, dws_b, kPoison));
    }

    // 14D. Bounded Hot Transient Scratch Transactional Rollback Parity (hot_outer vs cold_outer,
    //      non-evicting & evicting EvictionTx, WorkspaceTooSmall retry) + 64-Offset Alignment Sweep:
    {
        // (1) Exact 64-offset external arena alignment sweep (offsets 0..63, req - 1 -> WorkspaceTooSmall):
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = field;
            const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
            REQUIRE(req_ws > 0u);
            if (field == StreamParityField::GF16) {
                REQUIRE(req_ws < 7500000u);
            } else {
                REQUIRE(req_ws < 9200000u);
            }
            std::vector<uint8_t> arena(req_ws + 64u, 0xCCu);
            StreamDecoder dec;
            for (size_t off = 0u; off < 64u; ++off) {
                uint8_t* ptr = arena.data() + off;
                const size_t align_slack =
                    (64u - (reinterpret_cast<uintptr_t>(ptr) & 63u)) & 63u;
                Workspace ws_ok = Workspace::from_external(ptr, req_ws);
                REQUIRE(is_ok(dec.reset(cfg, ws_ok)));
                const size_t exact_used = ws_ok.used();
                REQUIRE(exact_used > 0u && exact_used + align_slack <= req_ws);
                Workspace ws_exact = Workspace::from_external(ptr, exact_used + align_slack);
                REQUIRE(ws_exact.capacity() == exact_used);
                REQUIRE(is_ok(dec.reset(cfg, ws_exact)));
                Workspace ws_one_short =
                    Workspace::from_external(ptr, exact_used + align_slack - 1u);
                REQUIRE(ws_one_short.capacity() == exact_used - 1u);
                REQUIRE(dec.reset(cfg, ws_one_short) == Status::WorkspaceTooSmall);
            }
        }

        // (2) Corrupt-repair rollback under hot_outer (count == 1, num_active < 64) BOTH non-evicting
        //     and evicting (EvictionTx across ring_cap = 512 wraparound), plus cold_outer batch (count == 4):
        for (bool use_batch : {false, true}) {
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 513u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.key_seed = use_batch ? 0x14D2u : 0x14D1u;
            cfg.verify_wire_consistency = true;

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            const size_t dsc_b = StreamDecoder::required_scratch_bytes(cfg);
            Workspace dsc(dsc_b);

            StreamEncoder enc;
            StreamDecoder dec;
            const uint64_t salt = use_batch ? 0x14D2000000000000ull : 0x14D1000000000000ull;
            RecoveryCheck rec{salt, cfg.packet_bytes, {}};
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));

            std::vector<uint8_t> pkt(cfg.packet_bytes);
            const size_t rwire = enc.repair_wire_bytes();
            std::vector<uint8_t> rbuf(rwire);

            // Feed [0..511] (fills ring_cap = 512), dropping [400..405] (6 pkts) and adding 5 valid repairs:
            for (uint64_t s = 0u; s < 512u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                if (s < 400u || s >= 406u) {
                    dsc.reset();
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
                }
            }
            for (uint32_t r = 0u; r < 5u; ++r) {
                RepairHeader hdr{};
                esc.reset();
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                dsc.reset();
                REQUIRE(is_ok(dec.add_repair_packet(hdr, rbuf.data(), rwire, dsc)));
            }
            REQUIRE(dec.active_equation_count() == 5u);
            REQUIRE(rec.recovered.empty());

            // Advance encoder by 20 packets [512..531] (which forces ring eviction of [0..19] when
            // the repair arrives at decoder!) and emit 2 valid repairs + 1 corrupted copy.
            for (uint64_t s = 512u; s < 532u; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
            }
            RepairHeader h_good[4]{};
            std::vector<std::vector<uint8_t>> r_good(4u, std::vector<uint8_t>(rwire));
            for (uint32_t k = 0u; k < 4u; ++k) {
                esc.reset();
                REQUIRE(is_ok(enc.emit_repair(r_good[k].data(), &h_good[k], esc)));
            }
            // Verify ALL S bytes of a retained source packet via duplicate-source `matches_retained_source`
            // (exact payload == Ok; 1-bit flipped first & last bytes == InvalidArgument).
            auto verify_retained_payload = [&](uint64_t check_seq) {
                REQUIRE(dec.has_source_packet(check_seq));
                std::vector<uint8_t> exact_pkt(cfg.packet_bytes);
                fill_packet(check_seq, salt, exact_pkt.data(), cfg.packet_bytes);
                dsc.reset();
                REQUIRE(is_ok(dec.add_source_packet(check_seq, exact_pkt.data(), dsc)));
                std::vector<uint8_t> flipped_first = exact_pkt;
                flipped_first[0] ^= 0x01u;
                dsc.reset();
                REQUIRE(dec.add_source_packet(check_seq, flipped_first.data(), dsc) ==
                        Status::InvalidArgument);
                std::vector<uint8_t> flipped_last = exact_pkt;
                flipped_last[cfg.packet_bytes - 1u] ^= 0x80u;
                dsc.reset();
                REQUIRE(dec.add_source_packet(check_seq, flipped_last.data(), dsc) ==
                        Status::InvalidArgument);
            };

            // Corrupt closing repair and verify transactional rollback / retry parity!
            std::vector<uint8_t> r_bad = r_good[1];
            r_bad[0] ^= 0xFFu;
            if (!use_batch) {
                // Single-repair `hot_outer` (`count == 1 && num_active < 64`):
                // (a) WorkspaceTooSmall preflight preserves state untouched;
                // (b) Non-evicting failing `hot_outer` `ComponentTx` rollback (odd S = 513:
                //     flipping last wire byte induces nonzero logical source padding on recovered
                //     candidates -> ComponentTx rolls back all 5 committed equations untouched!);
                // (c) Valid 6th repair closes [400..405], corrupt 7th redundant repair rejected;
                // (d) Evicting failing `hot_outer` `EvictionTx + ComponentTx` rollback:
                //     with 1 committed equation (win_start=44 < new_min=48, clamped by EvictionTx)
                //     and occupied ring slot 47 (`seq = 47`), an evicting single repair (`win_end = 560`)
                //     with corrupted padding backs up & overwrites slot 47 with bogus `seq = 559`,
                //     fails `InvalidArgument`, and rolls back BOTH `ComponentTx` & `EvictionTx` —
                //     verified bit-exact across ALL 513 bytes of restored `seq = 47`!
                for (uint64_t s = 512u; s < 532u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    dsc.reset();
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
                }
                Workspace tiny_sc(4096u);
                REQUIRE(dec.add_repair_packet(h_good[0], r_good[0].data(), rwire, tiny_sc) ==
                        Status::WorkspaceTooSmall);
                REQUIRE(dec.active_equation_count() == 5u);
                REQUIRE(rec.recovered.empty());

                // (b) Non-evicting failing `hot_outer` `ComponentTx` rollback:
                std::vector<uint8_t> r_pad_bad0 = r_good[0];
                r_pad_bad0[rwire - 1u] ^= 0x80u;
                dsc.reset();
                REQUIRE(dec.add_repair_packet(h_good[0], r_pad_bad0.data(), rwire, dsc) ==
                        Status::InvalidArgument);
                REQUIRE(dec.active_equation_count() == 5u);
                REQUIRE(rec.recovered.empty());
                REQUIRE(!dec.has_source_packet(400u));
                verify_retained_payload(410u);

                // (c) Valid 6th repair recovers [400..405]; corrupt 7th redundant repair rejected:
                dsc.reset();
                REQUIRE(is_ok(dec.add_repair_packet(h_good[0], r_good[0].data(), rwire, dsc)));
                REQUIRE(rec.recovered.size() == 6u);
                REQUIRE(dec.active_equation_count() == 0u);
                dsc.reset();
                REQUIRE(dec.add_repair_packet(h_good[1], r_bad.data(), rwire, dsc) ==
                        Status::InvalidArgument);
                REQUIRE(dec.active_equation_count() == 0u);

                // (d) Evicting failing `hot_outer` `EvictionTx + ComponentTx` rollback:
                //     Set up a fresh decoder state with 1 committed active equation spanning
                //     `[44, 300)` (clamped on eviction of 47!) and `seq = 559` unknown at
                //     `slot = 559 & 511 == 47` (colliding with retained `seq = 47`!).
                {
                    Workspace ews_ev(StreamEncoder::required_workspace_bytes(cfg));
                    Workspace esc_ev(StreamEncoder::required_scratch_bytes(cfg));
                    Workspace dws_ev(StreamDecoder::required_workspace_bytes(cfg));
                    StreamEncoder enc_ev;
                    StreamDecoder dec_ev;
                    const uint64_t salt_ev = 0x14D9000000000000ull;
                    RecoveryCheck rec_ev{salt_ev, cfg.packet_bytes, {}};
                    REQUIRE(is_ok(enc_ev.reset(cfg, ews_ev)));
                    REQUIRE(is_ok(dec_ev.reset(
                        cfg, dws_ev, StreamRecoverCallback(&RecoveryCheck::callback, &rec_ev))));

                    // Feed [0..299], dropping {280, 281}; emit 1 repair over [44..300) -> 1 committed eq!
                    for (uint64_t s = 0u; s < 300u; ++s) {
                        fill_packet(s, salt_ev, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc_ev.add_source_packet(s, pkt.data())));
                        if (s != 280u && s != 281u) {
                            dsc.reset();
                            REQUIRE(is_ok(dec_ev.add_source_packet(s, pkt.data(), dsc)));
                        }
                    }
                    RepairHeader h_comm{};
                    esc_ev.reset();
                    REQUIRE(is_ok(enc_ev.emit_repair(rbuf.data(), &h_comm, esc_ev)));
                    dsc.reset();
                    REQUIRE(is_ok(dec_ev.add_repair_packet(h_comm, rbuf.data(), rwire, dsc)));
                    REQUIRE(dec_ev.active_equation_count() == 1u);

                    // Feed [300..558] to both encoder & decoder (`horizon = 558`, `min_retained = 47`);
                    // feed 559 to encoder ONLY (`559 & 511 == 47` -> collides with retained `seq = 47`!).
                    for (uint64_t s = 300u; s < 560u; ++s) {
                        fill_packet(s, salt_ev, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(enc_ev.add_source_packet(s, pkt.data())));
                        if (s < 559u) {
                            dsc.reset();
                            REQUIRE(is_ok(dec_ev.add_source_packet(s, pkt.data(), dsc)));
                        }
                    }
                    REQUIRE(dec_ev.has_source_packet(47u));
                    REQUIRE(dec_ev.active_equation_count() == 1u);

                    RepairHeader h_ev{};
                    std::vector<uint8_t> r_ev(rwire);
                    esc_ev.reset();
                    REQUIRE(is_ok(enc_ev.emit_repair(r_ev.data(), &h_ev, esc_ev)));
                    std::vector<uint8_t> r_ev_bad = r_ev;
                    r_ev_bad[rwire - 1u] ^= 0x80u;

                    // Single-repair evicting call (`hot_outer == true`, `num_active == 1 < 64`):
                    // backs up & overwrites slot 47 with bogus 559, fails padding check -> rolls back
                    // BOTH ComponentTx & EvictionTx (restoring slot 47 AND clamped eq win_start=44)!
                    dsc.reset();
                    REQUIRE(dec_ev.add_repair_packet(h_ev, r_ev_bad.data(), rwire, dsc) ==
                            Status::InvalidArgument);
                    REQUIRE(dec_ev.has_source_packet(47u));
                    REQUIRE(!dec_ev.has_source_packet(559u));
                    REQUIRE(dec_ev.active_equation_count() == 1u);
                    REQUIRE(rec_ev.recovered.empty());
                    // Bit-exact verification of all 513 restored bytes in slot 47!
                    std::vector<uint8_t> exact47(cfg.packet_bytes);
                    fill_packet(47u, salt_ev, exact47.data(), cfg.packet_bytes);
                    dsc.reset();
                    REQUIRE(is_ok(dec_ev.add_source_packet(47u, exact47.data(), dsc)));
                    std::vector<uint8_t> bad47 = exact47;
                    bad47[0] ^= 0x01u;
                    dsc.reset();
                    REQUIRE(dec_ev.add_source_packet(47u, bad47.data(), dsc) ==
                            Status::InvalidArgument);
                    std::vector<uint8_t> bad47_end = exact47;
                    bad47_end[cfg.packet_bytes - 1u] ^= 0x80u;
                    dsc.reset();
                    REQUIRE(dec_ev.add_source_packet(47u, bad47_end.data(), dsc) ==
                            Status::InvalidArgument);

                    // Clean retry with valid evicting single repair commits & recovers 559 bit-exact!
                    dsc.reset();
                    REQUIRE(is_ok(dec_ev.add_repair_packet(h_ev, r_ev.data(), rwire, dsc)));
                    REQUIRE(rec_ev.recovered.size() == 1u);
                    REQUIRE(rec_ev.recovered[0] == 559u);
                    REQUIRE(dec_ev.has_source_packet(559u));
                    REQUIRE(!dec_ev.has_source_packet(47u));
                    REQUIRE(dec_ev.active_equation_count() == 1u);
                }
            } else {
                // Batch (count == 4 -> cold_outer) evicting corrupt-repair rollback:
                // Decoder horizon is 511 (`has_source_packet(0) == true`). Feed [512..530] (horizon = 530,
                // `has_source_packet(19) == true`, `531` unknown), so 7 unknowns [400..405, 531] + 5 active eqs.
                // Batch of 4 repairs spanning [276..532): repairs 0,1 close the 7x7 system, repair 2 is corrupted ->
                // MUST reject whole evicting batch with InvalidArgument and roll back `slot 19` bit-exact!
                for (uint64_t s = 512u; s < 531u; ++s) {
                    fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                    dsc.reset();
                    REQUIRE(is_ok(dec.add_source_packet(s, pkt.data(), dsc)));
                }
                REQUIRE(dec.has_source_packet(19u));
                std::vector<uint8_t> r_bad2 = r_good[2];
                r_bad2[0] ^= 0x5Au;
                const uint8_t* bad_ptrs[4] = {
                    r_good[0].data(), r_good[1].data(), r_bad2.data(), r_good[3].data()};
                const size_t batch_lens[4] = {rwire, rwire, rwire, rwire};
                dsc.reset();
                REQUIRE(dec.add_repair_batch(h_good, bad_ptrs, batch_lens, 4u, dsc) ==
                        Status::InvalidArgument);
                // Rollback MUST preserve slot 19 (all 513 bytes bit-exact!) AND exact 5 active eqs!
                verify_retained_payload(19u);
                REQUIRE(dec.active_equation_count() == 5u);
                REQUIRE(rec.recovered.empty());
                // Exact retry with valid batch MUST recover all 7 dropped packets [400..405, 531] bit-exact!
                const uint8_t* good_ptrs[4] = {
                    r_good[0].data(), r_good[1].data(), r_good[2].data(), r_good[3].data()};
                dsc.reset();
                REQUIRE(is_ok(dec.add_repair_batch(h_good, good_ptrs, batch_lens, 4u, dsc)));
                REQUIRE(rec.recovered.size() == 7u);
                REQUIRE(dec.active_equation_count() == 0u);
            }
        }
    }

    // 14E. NW-1c (L1d-Hot Exiting-Leaf RAW Reversion in (1 MiB, 4 MiB] Rings) + NW-1d
    //      (`skipped_cosets` EMA Protection under 0%-loss Trust-Mode Gaps) + All Host ISAs
    //      & 4T ThreadPool Parity + Boundary Windows (W = 128 <= 1 MiB, W = 4096 > 4 MiB):
    {
        const IsaLevel all_isas[] = {
            IsaLevel::Scalar,
            IsaLevel::Ssse3,
            IsaLevel::Avx128,
            IsaLevel::Avx2,
            IsaLevel::Avx2Gfni,
            IsaLevel::Avx512,
            IsaLevel::Avx512Gfni,
            IsaLevel::Neon,
        };
        std::vector<IsaLevel> host_isas;
        for (IsaLevel isa : all_isas) {
            if (isa_supported(isa)) {
                host_isas.push_back(isa);
            }
        }
        REQUIRE(!host_isas.empty());

        // Pre-generate one deterministic W = 1024, S = 1408, GF16 stream crossing ring_cap = 2048
        // with: normal 5% loss -> 512-pkt 0%-loss skipped-coset region (exercises NW-1d skipped_cosets!)
        // -> E = 40 burst -> normal 5% loss (exercises NW-1c across full ring wraparound!).
        {
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = 1408u;
            cfg.parity_field = StreamParityField::GF16;
            cfg.key_seed = 0x14E1u;
            cfg.verify_wire_consistency = false;  // Trust mode: unk_count == 0 skips cosets cleanly!

            const uint64_t salt = 0x14E1000000000000ull;
            const uint32_t total_src = 2800u;
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t rwire = enc.repair_wire_bytes();

            struct Ev {
                bool is_rep;
                uint64_t seq;
                RepairHeader hdr;
                size_t rep_idx;
            };
            std::vector<Ev> events;
            std::vector<std::vector<uint8_t>> rep_payloads;
            std::vector<uint8_t> pkt(cfg.packet_bytes);
            uint64_t rng = 0x14E1987ull;
            uint64_t total_drops = 0u;
            for (uint64_t s = 0u; s < total_src; ++s) {
                fill_packet(s, salt, pkt.data(), cfg.packet_bytes);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                bool drop = false;
                if (s >= 100u && s < 1200u) {
                    drop = ((next_rng64(rng) % 100u) < 5u);
                } else if (s >= 1200u && s < 1712u) {
                    drop = false;  // 0%-loss skipped-coset region (NW-1d)
                } else if (s >= 1800u && s < 1840u) {
                    drop = true;   // E = 40 burst
                } else if (s >= 2100u && s < 2700u) {
                    drop = ((next_rng64(rng) % 100u) < 5u);
                }
                if (!drop) {
                    events.push_back(Ev{false, s, RepairHeader{}, 0u});
                } else {
                    ++total_drops;
                }
                if (((s + 1u) % 10u) == 0u) {
                    RepairHeader hdr{};
                    std::vector<uint8_t> rbuf(rwire);
                    esc.reset();
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                    const size_t ridx = rep_payloads.size();
                    rep_payloads.push_back(std::move(rbuf));
                    events.push_back(Ev{true, s, hdr, ridx});
                }
            }
            for (uint32_t tr = 0u; tr < 48u; ++tr) {
                RepairHeader hdr{};
                std::vector<uint8_t> rbuf(rwire);
                esc.reset();
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                const size_t ridx = rep_payloads.size();
                rep_payloads.push_back(std::move(rbuf));
                events.push_back(Ev{true, total_src, hdr, ridx});
            }

            std::vector<uint64_t> ref_recovered;
            for (IsaLevel isa : host_isas) {
                ScopedIsaOverride guard(isa);
                REQUIRE(guard.applied());
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dsc(StreamDecoder::required_scratch_bytes(cfg));
                RecoveryCheck rec{salt, cfg.packet_bytes, {}};
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &rec))));
                for (const Ev& ev : events) {
                    dsc.reset();
                    if (!ev.is_rep) {
                        fill_packet(ev.seq, salt, pkt.data(), cfg.packet_bytes);
                        REQUIRE(is_ok(dec.add_source_packet(ev.seq, pkt.data(), dsc)));
                    } else {
                        REQUIRE(is_ok(dec.add_repair_packet(
                            ev.hdr, rep_payloads[ev.rep_idx].data(), rwire, dsc)));
                    }
                }
                REQUIRE(rec.recovered.size() == total_drops);
                REQUIRE(dec.active_equation_count() == 0u);
                if (isa == host_isas[0]) {
                    ref_recovered = rec.recovered;
                } else {
                    REQUIRE(rec.recovered == ref_recovered);
                }
            }
        }

        // 4T-vs-1T ThreadPool determinism + cache-hierarchy boundary windows (W = 128, W = 1024@8320B,
        // W = 1024@GF32, W = 4096 wrapping past ring_cap = 8192!):
        ThreadPool pool(4u);
        const ParallelForFn pf4 = pool.parallel_for_fn();
        struct BoundCase {
            uint32_t W;
            size_t S;
            StreamParityField field;
            uint32_t total_src;
            bool use_4t;
        };
        const BoundCase bcases[] = {
            { 128u, 1408u, StreamParityField::GF16,  600u, false},  // ring_bytes = 352 KiB <= 1 MiB
            {1024u, 8320u, StreamParityField::GF16, 2300u, true},   // 4T vs 1T determinism + large payload
            {1024u, 1408u, StreamParityField::GF32, 2400u, true},   // ring_bytes = 3.00 MiB in (1, 4] MiB
            {4096u, 1408u, StreamParityField::GF16, 9000u, false},  // ring_bytes = 11.0 MiB > 4 MiB, wraps 8192!
        };
        for (size_t bi = 0u; bi < sizeof(bcases) / sizeof(bcases[0]); ++bi) {
            const BoundCase& bc = bcases[bi];
            StreamConfig cfg{};
            cfg.window_size = bc.W;
            cfg.packet_bytes = bc.S;
            cfg.parity_field = bc.field;
            cfg.key_seed = 0x14E5u + static_cast<uint32_t>(bi);
            cfg.verify_wire_consistency = false;

            const uint64_t salt = 0x14E5000000000000ull ^ bi;
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace esc(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            REQUIRE(is_ok(enc.reset(cfg, ews)));
            const size_t rwire = enc.repair_wire_bytes();

            struct BoundEv {
                bool is_rep;
                uint64_t seq;
                RepairHeader hdr;
                size_t rep_idx;
            };
            std::vector<BoundEv> bevents;
            std::vector<std::vector<uint8_t>> breps;
            std::vector<uint8_t> pkt(bc.S);
            uint64_t rng = 0x14E5987ull ^ bi;
            uint64_t drops = 0u;
            for (uint64_t s = 0u; s < bc.total_src; ++s) {
                fill_packet(s, salt, pkt.data(), bc.S);
                REQUIRE(is_ok(enc.add_source_packet(s, pkt.data())));
                const bool drop =
                    (s >= 32u) && (s + 64u < bc.total_src) && ((next_rng64(rng) % 100u) < 5u);
                if (!drop) {
                    bevents.push_back(BoundEv{false, s, RepairHeader{}, 0u});
                } else {
                    ++drops;
                }
                if (((s + 1u) % 10u) == 0u) {
                    RepairHeader hdr{};
                    std::vector<uint8_t> rbuf(rwire);
                    esc.reset();
                    REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                    const size_t ridx = breps.size();
                    breps.push_back(std::move(rbuf));
                    bevents.push_back(BoundEv{true, s, hdr, ridx});
                }
            }
            for (uint32_t tr = 0u; tr < 32u; ++tr) {
                RepairHeader hdr{};
                std::vector<uint8_t> rbuf(rwire);
                esc.reset();
                REQUIRE(is_ok(enc.emit_repair(rbuf.data(), &hdr, esc)));
                const size_t ridx = breps.size();
                breps.push_back(std::move(rbuf));
                bevents.push_back(BoundEv{true, bc.total_src, hdr, ridx});
            }
            REQUIRE(drops > 10u);

            auto run_bound_decode = [&](ParallelForFn pf, RecoveryCheck& out_rec) {
                Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dsc(StreamDecoder::required_scratch_bytes(cfg));
                StreamDecoder dec;
                REQUIRE(is_ok(dec.reset(
                    cfg, dws, StreamRecoverCallback(&RecoveryCheck::callback, &out_rec))));
                for (const BoundEv& ev : bevents) {
                    dsc.reset();
                    if (!ev.is_rep) {
                        fill_packet(ev.seq, salt, pkt.data(), bc.S);
                        REQUIRE(is_ok(dec.add_source_packet(ev.seq, pkt.data(), dsc, pf)));
                    } else {
                        REQUIRE(is_ok(dec.add_repair_packet(
                            ev.hdr, breps[ev.rep_idx].data(), rwire, dsc, pf)));
                    }
                }
                REQUIRE(out_rec.recovered.size() == drops);
                REQUIRE(dec.active_equation_count() == 0u);
            };

            RecoveryCheck rec_1t{salt, bc.S, {}};
            run_bound_decode(ParallelForFn{}, rec_1t);
            if (bc.use_4t) {
                Wave4CountingPF cpf{pf4};
                RecoveryCheck rec_4t{salt, bc.S, {}};
                run_bound_decode(cpf.fn(), rec_4t);
                REQUIRE(rec_4t.recovered == rec_1t.recovered);
                if (bc.S >= 8320u) {
                    REQUIRE(cpf.calls.load(std::memory_order_relaxed) > 0u);
                }
            }
        }
    }

    std::printf("  -> PASS\n");
}

}  // namespace

int main() {
    std::printf("=== Track T2 + Phase 4A-2 + Wave C-4 + R2-2A + NW-1 Mode 2 Stream Verification Suite ===\n");
    // Run Test 0 BEFORE active_isa() / any encoder call so TSan tests true first-publication race!
    test_concurrent_reset_first_init();
    std::printf("Host active ISA: %s\n", isa_level_name(active_isa()));
    test_chunk_cap_and_memory_bounds();
    test_exhaustive_preshifted_oracle();
    test_unaligned_start_and_pending_front_shifts();
    test_mixed_coalescing_and_deferred_promote();
    test_high_sequence_and_rollover();
    test_emit_repair_batch();
    test_cross_isa_and_threadpool_parity();
    test_end_to_end_decoder_recovery();
    test_small_window_next_bank_and_reset_warmup();
    test_w3_zero_merge_superblock_and_pacing();
    test_w5_e1_tiny_direct_cauchy();
    test_wave_c4_bug12_c2_c3_c5();
    test_r2_2a_sliding_window_poly_and_leaf_pacing();
    test_nw1_decoder_hot_cold_working_set();
    std::printf("=== ALL 15 STREAM ALGO UPGRADE TESTS PASSED ===\n");
    return 0;
}
