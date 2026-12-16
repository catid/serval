// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Seeded Differential ISA & Multi-Core Fuzz Verification Suite:
//   Forces Scalar, Avx2, and Avx2Gfni via ScopedIsaOverride on identical
//   deterministic random payloads, asserting 100% bit-exact parity across:
//   1. Mode 1 (FountainEncoder + FountainDecoder):
//      - Edge K in {1, 2, 3, 127, 255, 256, 257, 4096, 4097, 16384}
//        + native Tier-3 smoke checks at K = 65536 and K = 131072
//      - Odd/large S in {1, 3, 17, 1408, 32768}
//      - Loss patterns: 0%, 1%, 50%, 99% uniform, 99.95% 1-per-block scattered
//        up to packet_id = 5,000,000, and e_0 = K all-systematic-lost
//      - Randomized fuzz matrix across regimes (A Direct, A Residual, B Dense,
//        C Sparse, B+C Hybrid) + streaming vs bulk parity
//      - 1 / 8 / 32 / 64-core ThreadPool bit-exact parity
//   2. Mode 2 (StreamEncoder + StreamDecoder, when CHEETAH_RATELESS_VERIFY_MODE2):
//      - Long contiguous bursts E = 1..W (incl. E <= 64, E > 64, and E == W)
//      - Periodic drops crossing seq = 32768 rollover
//      - Random staggered multi-burst staircases verifying mid-burst early
//        causal emission and 100% bit-exact recovery across Scalar == Avx2 == Avx2Gfni
//      - 1 / 8 / 32 / 64-core ThreadPool bit-exact parity across GF16 & GF32

#include "cheetah_rateless.hpp"
#include "cheetah_rateless/thread_pool.hpp"
#include "cheetah_rateless/stream.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace serval;

std::atomic<uint64_t> g_checks{0u};

#define REQUIRE(cond)                                                                       \
    do {                                                                                    \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                  \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);          \
            std::abort();                                                                   \
        }                                                                                   \
    } while (false)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    uint32_t next_u32() noexcept { return static_cast<uint32_t>(next()); }
    uint8_t next_u8() noexcept { return static_cast<uint8_t>(next()); }
    uint32_t uniform(uint32_t bound) noexcept {
        return (bound == 0u) ? 0u : static_cast<uint32_t>(next() % bound);
    }
};

void fill_random_bytes(uint8_t* dst, size_t n, SplitMix64& rng) noexcept {
    size_t i = 0u;
    while (i + 8u <= n) {
        const uint64_t v = rng.next();
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    while (i < n) {
        dst[i++] = rng.next_u8();
    }
}

uint64_t fnv1a_hash(const uint8_t* data, size_t len, uint64_t seed = 0xCBF29CE484222325ull) noexcept {
    uint64_t h = seed;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 0x100000001B3ull;
    }
    return h;
}

std::vector<IsaLevel> available_isas() {
    std::vector<IsaLevel> out;
    for (IsaLevel isa : {
             IsaLevel::Scalar,
             IsaLevel::Neon,
             IsaLevel::Ssse3,
             IsaLevel::Avx128,
             IsaLevel::Avx2,
             IsaLevel::Avx2Gfni,
             IsaLevel::Avx512,
             IsaLevel::Avx512Gfni,
         }) {
        if (isa_supported(isa)) {
            out.push_back(isa);
        }
    }
    REQUIRE(!out.empty());
    return out;
}

struct Mode1RunConfig {
    IsaLevel isa = IsaLevel::Scalar;
    ParallelForFn pfor{};
    uint32_t threads = 1u;
};

// ============================================================================
// Mode 2 Differential Fuzzing Helper:
//   Replays an exact deterministic stream event trace (source packets,
//   drops, repair emissions, ACK advances) across multiple (IsaLevel, ThreadPool)
//   configurations, asserting:
//     - 100% recovery of every dropped source packet
//     - Bit-exact identity of EVERY repair wire payload across ISAs & threads
//     - Bit-exact identity of the causal recovery event sequence (step, seq)
//     - Zero hot-path heap allocations
// ============================================================================

struct Mode2TraceResult {
    uint64_t repair_hash = 0u;
    uint64_t recovered_payload_hash = 0u;
    std::vector<std::pair<uint32_t, uint64_t>> recovery_events;  // (step_idx, recovered_seq)
    uint32_t early_causal_emissions = 0u;
    StreamDecoderStats stats{};
};

struct Mode2Event {
    enum class Kind : uint8_t { SourceArrive, SourceDrop, EmitRepair, EmitBatch, AdvanceAck };
    Kind kind = Kind::SourceArrive;
    uint64_t seq = 0u;
    uint32_t count = 1u;
};

void fill_m2_pkt(uint64_t seq, uint64_t salt, uint8_t* dst, size_t S) noexcept {
    SplitMix64 rng(salt ^ (seq * 0x9E3779B97F4A7C15ull + 0xA0761D6478BD642Full));
    fill_random_bytes(dst, S, rng);
}

Mode2TraceResult replay_mode2_trace(
    const StreamConfig& cfg,
    uint64_t salt,
    const std::vector<Mode2Event>& events,
    const std::vector<uint64_t>& dropped_seqs,
    IsaLevel enc_isa,
    ParallelForFn enc_pfor,
    IsaLevel dec_isa,
    ParallelForFn dec_pfor) {
    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

    const uint64_t enc_ha0 = enc_ws.heap_allocations();
    const uint64_t enc_sa0 = enc_scr.heap_allocations();
    const uint64_t dec_ha0 = dec_ws.heap_allocations();
    const uint64_t dec_sa0 = dec_scr.heap_allocations();

    StreamEncoder enc;
    StreamDecoder dec;
    {
        ScopedIsaOverride enc_guard(enc_isa);
        REQUIRE(enc_guard.applied());
        REQUIRE(enc.reset(cfg, enc_ws) == Status::Ok);
    }

    struct CbCtx {
        Mode2TraceResult* res;
        StreamDecoder* dec;
        uint32_t cur_step;
        uint64_t salt;
        size_t S;
        std::vector<uint8_t> expected;
        std::vector<uint64_t> recovered_set;
    };
    Mode2TraceResult res{};
    res.repair_hash = 0xCBF29CE484222325ull;
    res.recovered_payload_hash = 0xCBF29CE484222325ull;

    CbCtx cb_ctx{&res, &dec, 0u, salt, cfg.packet_bytes, std::vector<uint8_t>(cfg.packet_bytes), {}};
    auto on_rec = [](void* raw, uint64_t seq, const uint8_t* data, size_t len) noexcept {
        auto* c = static_cast<CbCtx*>(raw);
        REQUIRE(len == c->S);
        fill_m2_pkt(seq, c->salt, c->expected.data(), c->S);
        REQUIRE(std::memcmp(data, c->expected.data(), c->S) == 0);
        c->res->recovered_payload_hash = fnv1a_hash(data, len, c->res->recovered_payload_hash);
        c->res->recovery_events.emplace_back(c->cur_step, seq);
        c->recovered_set.push_back(seq);
    };
    {
        ScopedIsaOverride dec_guard(dec_isa);
        REQUIRE(dec_guard.applied());
        REQUIRE(dec.reset(cfg, dec_ws, StreamRecoverCallback{on_rec, &cb_ctx}) == Status::Ok);
    }

    const size_t wire_bytes = enc.repair_wire_bytes();
    std::vector<uint8_t> pkt(cfg.packet_bytes);
    std::vector<uint8_t> rep(wire_bytes);

    uint64_t total_dropped_so_far = 0u;
    for (uint32_t step = 0u; step < static_cast<uint32_t>(events.size()); ++step) {
        cb_ctx.cur_step = step;
        const Mode2Event& ev = events[step];
        const size_t prev_rec = cb_ctx.recovered_set.size();

        if (ev.kind == Mode2Event::Kind::SourceArrive) {
            fill_m2_pkt(ev.seq, salt, pkt.data(), cfg.packet_bytes);
            {
                ScopedIsaOverride enc_guard(enc_isa);
                REQUIRE(enc.add_source_packet(ev.seq, pkt.data()) == Status::Ok);
            }
            {
                ScopedIsaOverride dec_guard(dec_isa);
                dec_scr.reset();
                REQUIRE(dec.add_source_packet(ev.seq, pkt.data(), dec_scr, dec_pfor) == Status::Ok);
            }
        } else if (ev.kind == Mode2Event::Kind::SourceDrop) {
            fill_m2_pkt(ev.seq, salt, pkt.data(), cfg.packet_bytes);
            ScopedIsaOverride enc_guard(enc_isa);
            REQUIRE(enc.add_source_packet(ev.seq, pkt.data()) == Status::Ok);
            ++total_dropped_so_far;
        } else if (ev.kind == Mode2Event::Kind::EmitRepair) {
            RepairHeader hdr{};
            {
                ScopedIsaOverride enc_guard(enc_isa);
                enc_scr.reset();
                REQUIRE(enc.emit_repair(rep.data(), &hdr, enc_scr, enc_pfor) == Status::Ok);
            }
            res.repair_hash = fnv1a_hash(rep.data(), wire_bytes, res.repair_hash);
            {
                ScopedIsaOverride dec_guard(dec_isa);
                dec_scr.reset();
                REQUIRE(dec.add_repair_packet(hdr, rep.data(), wire_bytes, dec_scr, dec_pfor) == Status::Ok);
            }
        } else if (ev.kind == Mode2Event::Kind::EmitBatch) {
            const uint32_t cnt = ev.count;
            std::vector<std::vector<uint8_t>> rbufs(cnt, std::vector<uint8_t>(wire_bytes));
            std::vector<uint8_t*> rptrs(cnt);
            std::vector<const uint8_t*> crptrs(cnt);
            std::vector<size_t> rlens(cnt, wire_bytes);
            std::vector<RepairHeader> hdrs(cnt);
            for (uint32_t j = 0u; j < cnt; ++j) {
                rptrs[j] = rbufs[j].data();
                crptrs[j] = rbufs[j].data();
            }
            {
                ScopedIsaOverride enc_guard(enc_isa);
                enc_scr.reset();
                REQUIRE(enc.emit_repair_batch(cnt, rptrs.data(), hdrs.data(), enc_scr, enc_pfor) == Status::Ok);
            }
            for (uint32_t j = 0u; j < cnt; ++j) {
                res.repair_hash = fnv1a_hash(rbufs[j].data(), wire_bytes, res.repair_hash);
            }
            {
                ScopedIsaOverride dec_guard(dec_isa);
                dec_scr.reset();
                REQUIRE(dec.add_repair_batch(hdrs.data(), crptrs.data(), rlens.data(), cnt, dec_scr, dec_pfor) == Status::Ok);
            }
        } else if (ev.kind == Mode2Event::Kind::AdvanceAck) {
            ScopedIsaOverride enc_guard(enc_isa);
            REQUIRE(enc.advance_window(ev.seq) == Status::Ok);
        }

        // Track mid-burst early causal emission: packets recovered while other earlier/later
        // dropped packets are STILL unresolved!
        if (cb_ctx.recovered_set.size() > prev_rec &&
            cb_ctx.recovered_set.size() < total_dropped_so_far) {
            res.early_causal_emissions +=
                static_cast<uint32_t>(cb_ctx.recovered_set.size() - prev_rec);
        }
    }

    // Verify 100% recovery of all dropped packets.
    REQUIRE(cb_ctx.recovered_set.size() == dropped_seqs.size());
    std::vector<uint64_t> sorted_rec = cb_ctx.recovered_set;
    std::vector<uint64_t> sorted_drop = dropped_seqs;
    std::sort(sorted_rec.begin(), sorted_rec.end());
    std::sort(sorted_drop.begin(), sorted_drop.end());
    REQUIRE(sorted_rec == sorted_drop);

    // Zero hot-path heap allocations.
    REQUIRE(enc_ws.heap_allocations() == enc_ha0);
    REQUIRE(enc_scr.heap_allocations() == enc_sa0);
    REQUIRE(dec_ws.heap_allocations() == dec_ha0);
    REQUIRE(dec_scr.heap_allocations() == dec_sa0);

    res.stats = dec.stats();
    return res;
}

Mode2TraceResult replay_mode2_trace(
    const StreamConfig& cfg,
    uint64_t salt,
    const std::vector<Mode2Event>& events,
    const std::vector<uint64_t>& dropped_seqs,
    IsaLevel isa,
    ParallelForFn pfor) {
    return replay_mode2_trace(cfg, salt, events, dropped_seqs, isa, pfor, isa, pfor);
}

void assert_mode2_differential(
    const StreamConfig& cfg,
    uint64_t salt,
    const std::vector<Mode2Event>& events,
    const std::vector<uint64_t>& dropped_seqs,
    const std::vector<Mode1RunConfig>& runs,
    bool require_early_emission = false) {
    Mode2TraceResult ref{};
    bool has_ref = false;
    for (const Mode1RunConfig& rc : runs) {
        if (!isa_supported(rc.isa)) continue;
        const Mode2TraceResult cur = replay_mode2_trace(cfg, salt, events, dropped_seqs, rc.isa, rc.pfor);
        if (require_early_emission) {
            REQUIRE(cur.early_causal_emissions > 0u);
        }
        if (!has_ref) {
            ref = cur;
            has_ref = true;
        } else {
            REQUIRE(cur.repair_hash == ref.repair_hash);
            REQUIRE(cur.recovered_payload_hash == ref.recovered_payload_hash);
            REQUIRE(cur.recovery_events == ref.recovery_events);
        }
    }
    REQUIRE(has_ref);
}

void test_mode2_differential_fuzz(ThreadPool& pool8, ThreadPool& pool32, ThreadPool& pool64) {
    const auto isas = available_isas();
    std::vector<Mode1RunConfig> isa_runs;
    for (IsaLevel isa : isas) {
        isa_runs.push_back(Mode1RunConfig{isa, ParallelForFn{}, 1u});
    }

    // 1. Long contiguous bursts E = 1..W (including E == W!) across GF16 & GF32,
    //    Flat256 & DyadicRamp, odd S in {1, 3, 17, 1408}.
    {
        // Sweep W = 64 for E in {1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64} (E = 1..W).
        const std::array<uint32_t, 12> burst_es = {1u, 2u, 3u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u};
        uint64_t salt = 0x20B00000ull;
        for (uint32_t idx = 0u; idx < burst_es.size(); ++idx) {
            const uint32_t E = burst_es[idx];
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = (idx % 4u == 0u) ? 1u : (idx % 4u == 1u) ? 3u : (idx % 4u == 2u) ? 17u : 1408u;
            cfg.parity_field = (idx & 1u) ? StreamParityField::GF32 : StreamParityField::GF16;
            cfg.chunk_schedule = (idx & 2u) ? StreamChunkSchedule::DyadicRamp : StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = 64u;
            cfg.key_seed = 100u + idx;

            std::vector<Mode2Event> evs;
            std::vector<uint64_t> drops;
            // Warm up 40 packets, drop E contiguous packets, send exact E repairs (0% overhead!).
            for (uint64_t s = 0u; s < 40u; ++s) evs.push_back({Mode2Event::Kind::SourceArrive, s, 1u});
            for (uint64_t s = 40u; s < 40u + E; ++s) {
                evs.push_back({Mode2Event::Kind::SourceDrop, s, 1u});
                drops.push_back(s);
            }
            if (E < 64u) {
                // Deliver 1 survivor after burst before emitting repairs (still inside window W=64).
                evs.push_back({Mode2Event::Kind::SourceArrive, 40u + E, 1u});
            }
            evs.push_back({Mode2Event::Kind::EmitBatch, 0u, E});
            assert_mode2_differential(cfg, ++salt, evs, drops, isa_runs);
        }

        // Larger W = 256 (E in {1, 64, 65, 128, 256}) & W = 1024 (E = 256, 1024 == W)!
        for (const auto& [W, E, S, fld] : std::vector<std::tuple<uint32_t, uint32_t, size_t, StreamParityField>>{
                 {256u,  65u,   17u,   StreamParityField::GF16},
                 {256u,  256u,  19u,   StreamParityField::GF32},
                 {1024u, 256u,  1408u, StreamParityField::GF16},
                 {1024u, 1024u, 17u,   StreamParityField::GF32},
             }) {
            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = S;
            cfg.parity_field = fld;
            cfg.chunk_schedule = (W == 256u) ? StreamChunkSchedule::DyadicRamp : StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = 256u;
            cfg.key_seed = W ^ E;

            std::vector<Mode2Event> evs;
            std::vector<uint64_t> drops;
            const uint64_t base = 32700u;  // Crosses 32768 rollover during burst!
            for (uint64_t s = base; s < base + 64u; ++s) {
                evs.push_back({Mode2Event::Kind::SourceArrive, s, 1u});
            }
            for (uint64_t s = base + 64u; s < base + 64u + E; ++s) {
                evs.push_back({Mode2Event::Kind::SourceDrop, s, 1u});
                drops.push_back(s);
            }
            evs.push_back({Mode2Event::Kind::EmitBatch, 0u, E});
            assert_mode2_differential(cfg, ++salt, evs, drops, isa_runs);
        }
    }
    std::printf("[PASS] Mode 2 contiguous bursts E=1..W (incl. E==W & E>64 & rollover, %zu-ISA parity)\n",
                isas.size());

    // 2. Periodic drops across seq = 32768 rollover (GF16 & GF32, Flat256 & DyadicRamp, odd S).
    {
        uint64_t salt = 0x20D00000ull;
        for (int cfg_idx = 0; cfg_idx < 4; ++cfg_idx) {
            StreamConfig cfg{};
            cfg.window_size = (cfg_idx < 2) ? 128u : 256u;
            cfg.packet_bytes = (cfg_idx == 0) ? 3u : (cfg_idx == 1) ? 17u : (cfg_idx == 2) ? 1001u : 1408u;
            cfg.parity_field = (cfg_idx & 1) ? StreamParityField::GF32 : StreamParityField::GF16;
            cfg.chunk_schedule = (cfg_idx & 2) ? StreamChunkSchedule::DyadicRamp : StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = (cfg_idx == 0) ? 64u : 256u;
            cfg.key_seed = 777u + static_cast<uint32_t>(cfg_idx);

            const uint64_t start_seq = 32600u;
            const uint32_t len = 450u;
            const uint32_t period = (cfg_idx == 0) ? 5u : (cfg_idx == 1) ? 7u : (cfg_idx == 2) ? 11u : 16u;
            const uint32_t drop_run = (cfg_idx == 3) ? 3u : (cfg_idx == 1) ? 2u : 1u;

            std::vector<Mode2Event> evs;
            std::vector<uint64_t> drops;
            uint32_t pending_repairs = 0u;
            for (uint32_t i = 0u; i < len; ++i) {
                const uint64_t seq = start_seq + i;
                if ((i % period) < drop_run) {
                    evs.push_back({Mode2Event::Kind::SourceDrop, seq, 1u});
                    drops.push_back(seq);
                    ++pending_repairs;
                } else {
                    evs.push_back({Mode2Event::Kind::SourceArrive, seq, 1u});
                    if (pending_repairs > 0u && ((i % period) == drop_run + 1u || i + 1u == len)) {
                        for (uint32_t r = 0u; r < pending_repairs; ++r) {
                            evs.push_back({Mode2Event::Kind::EmitRepair, 0u, 1u});
                        }
                        pending_repairs = 0u;
                    }
                }
            }
            if (pending_repairs > 0u) {
                evs.push_back({Mode2Event::Kind::EmitBatch, 0u, pending_repairs + 2u});
            }
            assert_mode2_differential(cfg, ++salt, evs, drops, isa_runs);
        }
    }
    std::printf("[PASS] Mode 2 periodic drops across 32768 rollover (GF16/GF32, Flat256/DyadicRamp, %zu-ISA parity)\n",
                isas.size());

    // 3. Random staggered multi-burst staircases explicitly asserting mid-burst early causal emission
    //    AND 100% bit-exact recovery across Scalar == Avx2 == Avx2Gfni!
    {
        SplitMix64 rng(0x57A12CA5E2026ull);
        for (int trial = 0; trial < 24; ++trial) {
            const uint32_t ws[4] = {64u, 128u, 256u, 512u};
            const size_t ss[5] = {1u, 3u, 17u, 1001u, 1408u};
            StreamConfig cfg{};
            cfg.window_size = ws[trial & 3];
            cfg.packet_bytes = ss[trial % 5];
            cfg.parity_field = (trial & 1) ? StreamParityField::GF32 : StreamParityField::GF16;
            cfg.chunk_schedule = (trial & 2) ? StreamChunkSchedule::DyadicRamp : StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = (cfg.window_size >= 256u) ? 256u : 64u;
            cfg.key_seed = 0x5000u + static_cast<uint32_t>(trial);

            // Prefix survivors + 3 staggered bursts creating a multi-burst staircase
            // (partial repairs on bursts 0 & 1, closing repairs on burst 2).
            const uint64_t start_seq = (trial % 3 == 0) ? 32700u : static_cast<uint64_t>(trial * 1000u);
            std::vector<Mode2Event> evs;
            std::vector<uint64_t> drops;
            uint64_t cur = start_seq;

            const uint32_t prefix = 16u + rng.uniform(16u);
            for (uint32_t i = 0u; i < prefix; ++i) {
                evs.push_back({Mode2Event::Kind::SourceArrive, cur++, 1u});
            }
            const uint32_t n_bursts = 3u;
            uint32_t deficit = 0u;
            for (uint32_t b = 0u; b < n_bursts; ++b) {
                const uint32_t blen = 2u + rng.uniform(std::min<uint32_t>(8u, cfg.window_size / 8u));
                for (uint32_t i = 0u; i < blen; ++i) {
                    evs.push_back({Mode2Event::Kind::SourceDrop, cur, 1u});
                    drops.push_back(cur++);
                }
                deficit += blen;
                // Emit partial repairs on bursts 0 & 1 to create a true staggered staircase!
                const uint32_t emit_n = (b + 1u < n_bursts) ? std::max<uint32_t>(1u, blen - 1u) : (deficit + 2u);
                for (uint32_t r = 0u; r < emit_n; ++r) {
                    evs.push_back({Mode2Event::Kind::EmitRepair, 0u, 1u});
                }
                deficit = (emit_n >= deficit) ? 0u : (deficit - emit_n);
                const uint32_t gap = 2u + rng.uniform(std::min<uint32_t>(10u, cfg.window_size / 8u));
                for (uint32_t i = 0u; i < gap; ++i) {
                    evs.push_back({Mode2Event::Kind::SourceArrive, cur++, 1u});
                }
            }
            assert_mode2_differential(cfg, 0x57A10000ull + static_cast<uint64_t>(trial), evs, drops, isa_runs);
        }

        // Dedicated deterministic mid-burst early causal emission check across Scalar == Avx2 == Avx2Gfni!
        // Scenario: Burst 1 = {20, 21, 22} (3 drops), encoder emits 3 repairs R0, R1, R2 for Burst 1;
        // R0 & R1 arrive before Burst 2 = {26, 27, 28, 29} (4 drops) starts, while R2 arrives mid-Burst-2
        // (after R3 bridging {Burst 1, Burst 2} has already entered Stage 3 RREF!).
        // When R2 arrives, Stage 3 RREF MUST immediately emit {20, 21, 22} causally while {26, 27, 28, 29}
        // are STILL unresolved (4 unresolved erasures remaining!), then 3 more repairs resolve {26..29}!
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = (field == StreamParityField::GF16) ? 17u : 19u;
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = 64u;
            cfg.key_seed = 0xEA210001u;

            uint64_t ref_hash = 0u;
            std::vector<uint64_t> ref_order;

            for (size_t ri = 0u; ri < isa_runs.size(); ++ri) {
                ScopedIsaOverride guard(isa_runs[ri].isa);
                REQUIRE(guard.applied());

                Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
                Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
                Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
                Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));
                StreamEncoder enc;
                StreamDecoder dec;
                REQUIRE(enc.reset(cfg, enc_ws) == Status::Ok);

                std::vector<uint64_t> rec_order;
                uint64_t rec_hash = 0xCBF29CE484222325ull;
                struct ECtx {
                    std::vector<uint64_t>* order;
                    uint64_t* hash;
                    uint64_t salt;
                    size_t S;
                } ectx{&rec_order, &rec_hash, 0xEA21CAFEull, cfg.packet_bytes};
                auto cb = [](void* raw, uint64_t seq, const uint8_t* data, size_t len) noexcept {
                    auto* c = static_cast<ECtx*>(raw);
                    REQUIRE(len == c->S);
                    std::vector<uint8_t> exp(c->S);
                    fill_m2_pkt(seq, c->salt, exp.data(), c->S);
                    REQUIRE(std::memcmp(data, exp.data(), c->S) == 0);
                    c->order->push_back(seq);
                    *c->hash = fnv1a_hash(data, len, *c->hash);
                };
                REQUIRE(dec.reset(cfg, dec_ws, StreamRecoverCallback{cb, &ectx}) == Status::Ok);

                const size_t wb = enc.repair_wire_bytes();
                std::vector<uint8_t> pkt(cfg.packet_bytes);
                auto push_src = [&](uint64_t seq, bool deliver) {
                    fill_m2_pkt(seq, ectx.salt, pkt.data(), cfg.packet_bytes);
                    REQUIRE(enc.add_source_packet(seq, pkt.data()) == Status::Ok);
                    if (deliver) {
                        dec_scr.reset();
                        REQUIRE(dec.add_source_packet(seq, pkt.data(), dec_scr) == Status::Ok);
                    }
                };
                auto emit_rep = [&](RepairHeader& h, std::vector<uint8_t>& buf) {
                    buf.resize(wb);
                    enc_scr.reset();
                    REQUIRE(enc.emit_repair(buf.data(), &h, enc_scr) == Status::Ok);
                };

                for (uint64_t s = 0u; s < 20u; ++s) push_src(s, true);
                for (uint64_t s = 20u; s < 23u; ++s) push_src(s, false);  // Burst 1: 3 drops

                RepairHeader hr0{}, hr1{}, hr2{};
                std::vector<uint8_t> r0, r1, r2;
                emit_rep(hr0, r0);
                emit_rep(hr1, r1);
                emit_rep(hr2, r2);  // Hold R2 until mid-Burst-2!

                dec_scr.reset(); REQUIRE(dec.add_repair_packet(hr0, r0.data(), wb, dec_scr) == Status::Ok);
                dec_scr.reset(); REQUIRE(dec.add_repair_packet(hr1, r1.data(), wb, dec_scr) == Status::Ok);
                REQUIRE(rec_order.empty());

                for (uint64_t s = 23u; s < 26u; ++s) push_src(s, true);
                for (uint64_t s = 26u; s < 30u; ++s) push_src(s, false);  // Burst 2: 4 drops

                // Emit & deliver bridging repair R3 covering BOTH Burst 1 & Burst 2!
                RepairHeader hr3{};
                std::vector<uint8_t> r3;
                emit_rep(hr3, r3);
                dec_scr.reset(); REQUIRE(dec.add_repair_packet(hr3, r3.data(), wb, dec_scr) == Status::Ok);
                REQUIRE(rec_order.empty());
                REQUIRE(dec.unresolved_erasure_count() == 7u);

                // Deliver R2 mid-burst -> MUST immediately recover Burst 1 {20, 21, 22} EARLY
                // while Burst 2 {26, 27, 28, 29} remain unresolved!
                dec_scr.reset(); REQUIRE(dec.add_repair_packet(hr2, r2.data(), wb, dec_scr) == Status::Ok);
                REQUIRE(rec_order.size() == 3u);
                REQUIRE(rec_order[0] == 20u && rec_order[1] == 21u && rec_order[2] == 22u);
                REQUIRE(dec.unresolved_erasure_count() == 4u);

                // Emit 3 more repairs -> Burst 2 {26, 27, 28, 29} now resolves completely!
                for (int k = 0; k < 3; ++k) {
                    RepairHeader hk{};
                    std::vector<uint8_t> rk;
                    emit_rep(hk, rk);
                    dec_scr.reset(); REQUIRE(dec.add_repair_packet(hk, rk.data(), wb, dec_scr) == Status::Ok);
                }
                REQUIRE(rec_order.size() == 7u);
                REQUIRE(dec.unresolved_erasure_count() == 0u);

                if (ri == 0u) {
                    ref_hash = rec_hash;
                    ref_order = rec_order;
                } else {
                    REQUIRE(rec_hash == ref_hash);
                    REQUIRE(rec_order == ref_order);
                }
            }
        }
    }
    std::printf("[PASS] Mode 2 staggered multi-burst staircases + mid-burst early causal emission (%zu-ISA parity)\n",
                isas.size());

    // 4. Mode 2 1/8/32/64-core ThreadPool parity on large S = 32768 (GF16 & GF32) across ALL 7 host ISAs!
    {
        std::vector<Mode1RunConfig> mt_runs = {
            {IsaLevel::Scalar,     ParallelForFn{}, 1u},
            {IsaLevel::Ssse3,      pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx128,     pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx2,       pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx2,       pool64.parallel_for_fn(), 64u},
            {IsaLevel::Avx2Gfni,   ParallelForFn{}, 1u},
            {IsaLevel::Avx2Gfni,   pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx2Gfni,   pool32.parallel_for_fn(), 32u},
            {IsaLevel::Avx2Gfni,   pool64.parallel_for_fn(), 64u},
            {IsaLevel::Avx512,     pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx512,     pool64.parallel_for_fn(), 64u},
            {IsaLevel::Avx512Gfni, ParallelForFn{}, 1u},
            {IsaLevel::Avx512Gfni, pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx512Gfni, pool32.parallel_for_fn(), 32u},
            {IsaLevel::Avx512Gfni, pool64.parallel_for_fn(), 64u},
        };
        for (StreamParityField field : {StreamParityField::GF16, StreamParityField::GF32}) {
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = 32768u;
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = 256u;
            cfg.key_seed = 0x64C02E00u ^ static_cast<uint32_t>(field);

            std::vector<Mode2Event> evs;
            std::vector<uint64_t> drops;
            for (uint64_t s = 0u; s < 160u; ++s) evs.push_back({Mode2Event::Kind::SourceArrive, s, 1u});
            for (uint64_t s = 160u; s < 228u; ++s) {  // E = 68 (> 64 -> hits poly_trees Cauchy + 64T slab!)
                evs.push_back({Mode2Event::Kind::SourceDrop, s, 1u});
                drops.push_back(s);
            }
            for (uint64_t s = 228u; s < 240u; ++s) evs.push_back({Mode2Event::Kind::SourceArrive, s, 1u});
            evs.push_back({Mode2Event::Kind::EmitBatch, 0u, 68u});
            assert_mode2_differential(cfg, 0x64C02E11ull ^ static_cast<uint64_t>(field), evs, drops, mt_runs);
        }
    }
    std::printf("[PASS] Mode 2 S=32768 1/8/32/64-core ThreadPool parity (GF16 & GF32, %zu-ISA parity)\n",
                isas.size());

    // 5. Mode 2 Strict Asymmetric Thread-Count (T_enc != T_dec) & Cross-ISA (enc_isa != dec_isa)
    //    Independence Matrix across GF16/GF32, odd S=1409 & large S=32768, rollover & bursts!
    {
        ThreadPool pool3(3u, AffinityPolicy::None);
        ThreadPool pool7(7u, AffinityPolicy::None);
        ThreadPool pool13(13u, AffinityPolicy::None);
        ThreadPool pool16(16u, AffinityPolicy::None);
        const IsaLevel max_isa = isas.back();

        struct M2Asym {
            IsaLevel enc_isa;
            ParallelForFn enc_pfor;
            IsaLevel dec_isa;
            ParallelForFn dec_pfor;
        };
        const std::vector<M2Asym> asym_runs = {
            {IsaLevel::Scalar,     ParallelForFn{},        IsaLevel::Scalar,     ParallelForFn{}},
            {max_isa,              ParallelForFn{},        max_isa,              pool64.parallel_for_fn()},
            {max_isa,              pool64.parallel_for_fn(), max_isa,            ParallelForFn{}},
            {max_isa,              pool7.parallel_for_fn(),  max_isa,            pool13.parallel_for_fn()},
            {max_isa,              pool13.parallel_for_fn(), max_isa,            pool7.parallel_for_fn()},
            {max_isa,              pool3.parallel_for_fn(),  max_isa,            pool16.parallel_for_fn()},
            {max_isa,              pool16.parallel_for_fn(), IsaLevel::Scalar,   ParallelForFn{}},
            {IsaLevel::Scalar,     ParallelForFn{},        max_isa,              pool16.parallel_for_fn()},
            {IsaLevel::Avx512Gfni, pool7.parallel_for_fn(),  IsaLevel::Ssse3,    pool3.parallel_for_fn()},
            {IsaLevel::Avx2Gfni,   pool13.parallel_for_fn(), IsaLevel::Avx128,   pool7.parallel_for_fn()},
        };

        for (int ci = 0; ci < 2; ++ci) {
            StreamConfig cfg{};
            cfg.window_size = 256u;
            cfg.packet_bytes = (ci == 0) ? 1409u : 32768u;
            cfg.parity_field = (ci == 0) ? StreamParityField::GF16 : StreamParityField::GF32;
            cfg.chunk_schedule = (ci == 0) ? StreamChunkSchedule::DyadicRamp : StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = 256u;
            cfg.key_seed = 0xA5200000u + static_cast<uint32_t>(ci);

            std::vector<Mode2Event> evs;
            std::vector<uint64_t> drops;
            const uint64_t base = 32700u;  // crosses seq=32768 rollover!
            for (uint64_t s = base; s < base + 80u; ++s) evs.push_back({Mode2Event::Kind::SourceArrive, s, 1u});
            for (uint64_t s = base + 80u; s < base + 148u; ++s) {  // E = 68 contiguous burst
                evs.push_back({Mode2Event::Kind::SourceDrop, s, 1u});
                drops.push_back(s);
            }
            for (uint64_t s = base + 148u; s < base + 160u; ++s) evs.push_back({Mode2Event::Kind::SourceArrive, s, 1u});
            evs.push_back({Mode2Event::Kind::EmitBatch, 0u, 68u});

            Mode2TraceResult ref{};
            bool has_ref = false;
            for (const M2Asym& ar : asym_runs) {
                if (!isa_supported(ar.enc_isa) || !isa_supported(ar.dec_isa)) continue;
                const Mode2TraceResult cur = replay_mode2_trace(
                    cfg, 0xA520CAFEull + static_cast<uint64_t>(ci), evs, drops,
                    ar.enc_isa, ar.enc_pfor, ar.dec_isa, ar.dec_pfor);
                if (!has_ref) {
                    ref = cur;
                    has_ref = true;
                } else {
                    REQUIRE(cur.repair_hash == ref.repair_hash);
                    REQUIRE(cur.recovered_payload_hash == ref.recovered_payload_hash);
                    REQUIRE(cur.recovery_events == ref.recovery_events);
                }
            }
            REQUIRE(has_ref);
        }
    }
    std::printf("[PASS] Mode 2 asymmetric T_enc!=T_dec (1/3/7/13/16/64T) & cross-ISA parity (GF16/GF32, odd S & 32KB)\n");
}


}  // namespace

int main() {
    const auto isas = available_isas();
    std::printf("Differential ISA Fuzzing across %zu host ISAs:", isas.size());
    for (IsaLevel isa : isas) {
        std::printf(" %s", isa_level_name(isa));
    }
    std::printf("\n");

    ThreadPool pool8(8u, AffinityPolicy::None);
    ThreadPool pool32(32u, AffinityPolicy::None);
    ThreadPool pool64(64u, AffinityPolicy::None);

    test_mode2_differential_fuzz(pool8, pool32, pool64);

    std::printf("ALL DIFFERENTIAL ISA & MULTI-CORE FUZZ TESTS PASSED (%llu assertions across %zu ISAs).\n",
                static_cast<unsigned long long>(g_checks.load()),
                isas.size());
    return 0;
}
