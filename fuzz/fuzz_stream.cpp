// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Mode 2 StreamEncoder + StreamDecoder end-to-end & adversarial.
// Covers:
//   - W in [16, 512], S in [1, 512] (odd & aligned), GF16 & GF32,
//     Flat256 & DyadicRamp, max_chunk_size in {16, 32, 64, 128, 256}
//   - seq_base spanning 0, V_15 rollover (32768), 2^32, 2^48, and near kStreamMaxSequence
//   - Interleaved source arrivals, drops, reorderings, duplicates, advance_window()
//   - Legacy 32 B, M2-Var, StreamCompactFrame, and M2-R wire framing round-trips
//   - Deterministic synchronous ParallelForFn across emit & decode paths
//   - Adversarial/corrupted repair headers, random repair payloads, re-entrant
//     on_recover callbacks, invalid configs, and undersized workspaces
// Enforces bit-exact ground-truth recovery on clean streams and zero crashes/UB/leaks.

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "serval.hpp"

namespace {

[[noreturn]] void fuzz_fail(const char* expr, int line) noexcept {
    std::fprintf(stderr, "fuzz_stream invariant violation at line %d: %s\n", line, expr);
    std::fflush(stderr);
    std::abort();
}

#define FUZZ_CHECK(cond)                      \
    do {                                      \
        if (!(cond)) {                        \
            fuzz_fail(#cond, __LINE__);       \
        }                                     \
    } while (false)

struct SyncParallelCtx {
    uint32_t num_threads = 1u;
    bool reverse_order = false;
};

void sync_parallel_dispatch(void* user_ctx,
                            size_t begin,
                            size_t end,
                            serval::ParallelRangeFn task,
                            void* task_ctx) noexcept {
    const auto* ctx = static_cast<const SyncParallelCtx*>(user_ctx);
    const size_t total = (end > begin) ? (end - begin) : 0u;
    const uint32_t workers = (ctx->num_threads == 0u) ? 1u : ctx->num_threads;
    if (total == 0u) {
        return;
    }
    const size_t active = (total < workers) ? total : static_cast<size_t>(workers);
    const size_t base = total / active;
    const size_t rem = total % active;
    for (size_t step = 0u; step < active; ++step) {
        const size_t idx = ctx->reverse_order ? (active - 1u - step) : step;
        const size_t lo = begin + idx * base + ((idx < rem) ? idx : rem);
        const size_t len = base + ((idx < rem) ? 1u : 0u);
        task(task_ctx, static_cast<uint32_t>(idx), lo, lo + len);
    }
}

uint64_t splitmix64(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

void fill_deterministic_packet(uint8_t* dst, size_t len, uint64_t seed) noexcept {
    uint64_t s = seed;
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = splitmix64(s);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = splitmix64(s);
        std::memcpy(dst + i, &v, len - i);
    }
}

uint32_t pick_w(FuzzedDataProvider& fdp) noexcept {
    static constexpr uint32_t kEdges[] = {
        16u, 17u, 24u, 31u, 32u, 33u, 48u, 63u, 64u, 65u,
        100u, 127u, 128u, 129u, 255u, 256u, 257u, 384u, 511u, 512u,
    };
    if (fdp.ConsumeBool()) {
        return fdp.PickValueInArray(kEdges);
    }
    return fdp.ConsumeIntegralInRange<uint32_t>(16u, 512u);
}

size_t pick_s(FuzzedDataProvider& fdp) noexcept {
    static constexpr size_t kEdges[] = {
        1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u,
        255u, 256u, 257u, 511u, 512u,
    };
    if (fdp.ConsumeBool()) {
        return fdp.PickValueInArray(kEdges);
    }
    return fdp.ConsumeIntegralInRange<size_t>(1u, 512u);
}

uint64_t pick_seq_base(FuzzedDataProvider& fdp) noexcept {
    static constexpr uint64_t kBases[] = {
        0ull,
        1ull,
        15ull,
        32752ull,  // Crosses V_15 32,768 wraparound!
        262130ull, // Crosses M2-R 2^18 wraparound!
        (uint64_t{1u} << 32u) - 16ull,  // Crosses M2-Var 4B -> 6B boundary!
        (uint64_t{1u} << 32u),
        (uint64_t{1u} << 48u) - 16ull,  // Crosses M2-Var 6B -> 8B boundary!
        (uint64_t{1u} << 48u),
        serval::kStreamMaxSequence - 48ull,
        serval::kStreamMaxSequence - 180ull,
    };
    return fdp.PickValueInArray(kBases);
}

serval::StreamConfig pick_valid_config(FuzzedDataProvider& fdp, uint32_t max_w, size_t max_s) noexcept {
    using namespace serval;
    static constexpr uint32_t kChunks[] = {16u, 32u, 64u, 128u, 256u};
    static constexpr uint32_t kMaxRepairs[] = {0u, 16u, 32u, 64u, 256u};

    StreamConfig cfg{};
    cfg.window_size = std::min(pick_w(fdp), max_w);
    cfg.packet_bytes = std::min(pick_s(fdp), max_s);
    cfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
    cfg.chunk_schedule =
        fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
    cfg.max_chunk_size = fdp.PickValueInArray(kChunks);
    cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
    cfg.decoder_history_windows = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    cfg.decoder_max_active_repairs = fdp.PickValueInArray(kMaxRepairs);
    return cfg;
}

struct CleanRecoverCtx {
    uint64_t seq_base = 0u;
    size_t S = 0u;
    const std::vector<uint8_t>* truth_storage = nullptr;
    size_t truth_count = 0u;
    uint64_t cb_count = 0u;
};

void on_clean_recover(void* user_ctx,
                      uint64_t seq,
                      const uint8_t* data,
                      size_t packet_bytes) noexcept {
    auto* ctx = static_cast<CleanRecoverCtx*>(user_ctx);
    FUZZ_CHECK(data != nullptr);
    FUZZ_CHECK(packet_bytes == ctx->S);
    FUZZ_CHECK(seq >= ctx->seq_base);
    const uint64_t rel = seq - ctx->seq_base;
    FUZZ_CHECK(rel < ctx->truth_count);
    const uint8_t* expected = ctx->truth_storage->data() + static_cast<size_t>(rel) * ctx->S;
    FUZZ_CHECK(std::memcmp(data, expected, ctx->S) == 0);
    ++ctx->cb_count;
}

// Round-trip a RepairHeader emitted by StreamEncoder through legacy 32B, M2-Var,
// StreamCompactFrame, or M2-R and verify exact structural preservation.
serval::RepairHeader roundtrip_repair_header(const serval::RepairHeader& hdr,
                                             uint8_t wire_mode,
                                             FuzzedDataProvider& fdp) noexcept {
    using namespace serval;
    FUZZ_CHECK(hdr.is_canonical_anchored_repair());

    if (wire_mode == 0u) {
        std::array<uint8_t, RepairHeader::kEncodedBytes> buf{};
        FUZZ_CHECK(hdr.serialize(ByteSpan{buf.data(), buf.size()}) == Status::Ok);
        RepairHeader out{};
        FUZZ_CHECK(RepairHeader::deserialize(ConstByteSpan{buf.data(), buf.size()}, out) == Status::Ok);
        FUZZ_CHECK(out.win_start == hdr.win_start &&
                   out.win_end_exclusive == hdr.win_end_exclusive &&
                   out.repair_seq == hdr.repair_seq &&
                   out.repair_coord == hdr.repair_coord &&
                   out.flags == hdr.flags &&
                   out.reserved == hdr.reserved);
        return out;
    }

    if (wire_mode == 1u) {
        std::array<uint8_t, RepairHeader::kMaxCompactBytes> buf{};
        size_t written = 0u;
        FUZZ_CHECK(hdr.serialize_compact(ByteSpan{buf.data(), buf.size()}, written) == Status::Ok);
        RepairHeader out{};
        size_t consumed = 0u;
        FUZZ_CHECK(RepairHeader::deserialize_compact(
                       ConstByteSpan{buf.data(), written}, out, consumed) == Status::Ok);
        FUZZ_CHECK(consumed == written);
        FUZZ_CHECK(out.win_start == hdr.win_start &&
                   out.win_end_exclusive == hdr.win_end_exclusive &&
                   out.repair_seq == 0u &&
                   out.repair_coord == hdr.repair_coord &&
                   out.flags == hdr.flags &&
                   out.reserved == 0u);
        return out;
    }

    if (wire_mode == 2u) {
        std::array<uint8_t, StreamCompactFrame::kMaxBytes> buf{};
        size_t written = 0u;
        FUZZ_CHECK(StreamCompactFrame::serialize_repair(
                       hdr, ByteSpan{buf.data(), buf.size()}, written) == Status::Ok);
        StreamCompactFrame fr{};
        size_t consumed = 0u;
        FUZZ_CHECK(StreamCompactFrame::deserialize(
                       ConstByteSpan{buf.data(), written}, fr, consumed) == Status::Ok);
        FUZZ_CHECK(consumed == written && fr.kind == StreamCompactFrame::Kind::Repair);
        FUZZ_CHECK(fr.repair.win_start == hdr.win_start &&
                   fr.repair.win_end_exclusive == hdr.win_end_exclusive &&
                   fr.repair.repair_coord == hdr.repair_coord &&
                   fr.repair.flags == hdr.flags);
        return fr.repair;
    }

    // wire_mode == 3u: M2-R relative header round-trip with valid enclosing interval.
    std::array<uint8_t, RepairHeader::kRelativeGf32Bytes> buf{};
    size_t written = 0u;
    FUZZ_CHECK(hdr.serialize_relative(ByteSpan{buf.data(), buf.size()}, written) == Status::Ok);
    const uint64_t max_back = std::min<uint64_t>(hdr.win_start, 2000u);
    const uint64_t back = fdp.ConsumeIntegralInRange<uint64_t>(0u, max_back);
    const uint64_t min_ws = hdr.win_start - back;
    const uint64_t max_fwd = std::min<uint64_t>(
        RepairHeader::kRelativeMaxSpan - 1u - back,
        std::numeric_limits<uint64_t>::max() - hdr.win_start);
    const uint64_t fwd = fdp.ConsumeIntegralInRange<uint64_t>(0u, std::min<uint64_t>(max_fwd, 2000u));
    const uint64_t max_ws = hdr.win_start + fwd;
    RepairHeader out{};
    size_t consumed = 0u;
    FUZZ_CHECK(RepairHeader::deserialize_relative(
                   ConstByteSpan{buf.data(), written}, min_ws, max_ws, out, consumed) == Status::Ok);
    FUZZ_CHECK(consumed == written);
    FUZZ_CHECK(out.win_start == hdr.win_start &&
               out.win_end_exclusive == hdr.win_end_exclusive &&
               out.repair_seq == 0u &&
               out.repair_coord == hdr.repair_coord &&
               out.flags == hdr.flags);
    return out;
}

// ----------------------------------------------------------------------------
// Track A: Clean End-to-End Stream Simulation with Bit-Exact Verification
// ----------------------------------------------------------------------------
void fuzz_clean_stream(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const StreamConfig cfg = pick_valid_config(fdp, 512u, 512u);
    const size_t S = cfg.packet_bytes;
    const size_t wire_bytes = stream_repair_wire_bytes(S, cfg.parity_field);
    FUZZ_CHECK(wire_bytes > 0u);

    const uint64_t seq_base = pick_seq_base(fdp);
    const uint64_t data_seed = fdp.ConsumeIntegral<uint64_t>();
    const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    SyncParallelCtx pctx{num_threads, fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                           : ParallelForFn{};

    const size_t enc_ws_req = StreamEncoder::required_workspace_bytes(cfg);
    const size_t enc_scr_req = StreamEncoder::required_scratch_bytes(cfg);
    const size_t dec_ws_req = StreamDecoder::required_workspace_bytes(cfg);
    const size_t dec_scr_req = StreamDecoder::required_scratch_bytes(cfg);
    FUZZ_CHECK(enc_ws_req > 0u && enc_scr_req > 0u && dec_ws_req > 0u && dec_scr_req > 0u);

    Workspace enc_ws(enc_ws_req);
    Workspace enc_scr(enc_scr_req);
    Workspace dec_ws(dec_ws_req);
    Workspace dec_scr(dec_scr_req);

    StreamEncoder enc;
    StreamDecoder dec;
    // Mandatory positive recovery check (1 withheld source + 1 covering repair => guaranteed
    // 1-equation/1-unknown degree-1 recovery with nonzero Cauchy weight in both GF16 and GF32).
    {
        const uint32_t probe_n =
            std::min<uint32_t>(cfg.window_size, fdp.ConsumeIntegralInRange<uint32_t>(2u, 16u));
        const uint64_t probe_base =
            (seq_base <= kStreamMaxSequence - static_cast<uint64_t>(probe_n)) ? seq_base : 0ull;
        const uint32_t erased_i = fdp.ConsumeIntegralInRange<uint32_t>(0u, probe_n - 1u);

        std::vector<uint8_t> probe_truth(static_cast<size_t>(probe_n) * S);
        CleanRecoverCtx probe_ctx{probe_base, S, &probe_truth, probe_n, 0u};
        FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);
        FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &probe_ctx}) ==
                   Status::Ok);

        for (uint32_t i = 0u; i < probe_n; ++i) {
            uint8_t* row = probe_truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(
                row, S, data_seed ^ (static_cast<uint64_t>(i) * 0xA0761D6478BD642Full));
            const uint64_t seq = probe_base + i;
            FUZZ_CHECK(enc.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
            if (i != erased_i) {
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
        }
        std::vector<uint8_t> probe_rep(wire_bytes, 0xAAu);
        RepairHeader probe_hdr{};
        FUZZ_CHECK(enc.emit_repair(ByteSpan{probe_rep.data(), probe_rep.size()}, probe_hdr, enc_scr, pfor) ==
                   Status::Ok);
        const RepairHeader rx_probe_hdr = roundtrip_repair_header(
            probe_hdr, fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u), fdp);
        FUZZ_CHECK(dec.add_repair_packet(
                       rx_probe_hdr, ConstByteSpan{probe_rep.data(), probe_rep.size()}, dec_scr, pfor) ==
                   Status::Ok);

        const uint64_t want_seq = probe_base + erased_i;
        const uint8_t* want_data = probe_truth.data() + static_cast<size_t>(erased_i) * S;
        FUZZ_CHECK(probe_ctx.cb_count == 1u);
        FUZZ_CHECK(dec.pending_recovered_count() == 1u);
        uint64_t got_seq = 0u;
        std::vector<uint8_t> got_buf(S, 0x55u);
        FUZZ_CHECK(dec.pop_recovered(&got_seq, got_buf.data()));
        FUZZ_CHECK(got_seq == want_seq);
        FUZZ_CHECK(std::memcmp(got_buf.data(), want_data, S) == 0);
        FUZZ_CHECK(!dec.pop_recovered(&got_seq, got_buf.data()));
        FUZZ_CHECK(dec.has_source_packet(want_seq));
        std::vector<uint8_t> copy_buf(S, 0x33u);
        FUZZ_CHECK(dec.copy_source_packet(want_seq, ByteSpan{copy_buf.data(), copy_buf.size()}) ==
                   Status::Ok);
        FUZZ_CHECK(std::memcmp(copy_buf.data(), want_data, S) == 0);

        enc_ws.reset();
        dec_ws.reset();
    }

    FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);
    FUZZ_CHECK(enc.repair_wire_bytes() == wire_bytes);

    constexpr size_t kMaxSources = 140u;
    std::vector<uint8_t> truth_storage(kMaxSources * S);
    CleanRecoverCtx rec_ctx{seq_base, S, &truth_storage, 0u, 0u};

    const bool attach_cb_initially = fdp.ConsumeBool();
    FUZZ_CHECK(dec.reset(
                   cfg,
                   dec_ws,
                   attach_cb_initially ? StreamRecoverCallback{&on_clean_recover, &rec_ctx}
                                       : StreamRecoverCallback{}) == Status::Ok);
    FUZZ_CHECK(dec.repair_wire_bytes() == wire_bytes);

    struct PendingSource {
        uint64_t seq = 0u;
        size_t rel_idx = 0u;
    };
    struct PendingRepair {
        RepairHeader hdr{};
        std::vector<uint8_t> data;
    };
    std::vector<PendingSource> delayed_sources;
    std::vector<PendingRepair> delayed_repairs;
    std::vector<uint8_t> pop_buf(S);

    auto drain_recovered = [&]() noexcept {
        uint64_t rseq = 0u;
        while (dec.pop_recovered(&rseq, pop_buf.data())) {
            FUZZ_CHECK(rseq >= seq_base);
            const uint64_t rel = rseq - seq_base;
            FUZZ_CHECK(rel < rec_ctx.truth_count);
            const uint8_t* expected = truth_storage.data() + static_cast<size_t>(rel) * S;
            FUZZ_CHECK(std::memcmp(pop_buf.data(), expected, S) == 0);
            if (dec.has_source_packet(rseq)) {
                std::vector<uint8_t> copy_buf(S, 0xCCu);
                FUZZ_CHECK(dec.copy_source_packet(rseq, ByteSpan{copy_buf.data(), copy_buf.size()}) ==
                           Status::Ok);
                FUZZ_CHECK(std::memcmp(copy_buf.data(), expected, S) == 0);
            }
        }
    };

    const uint32_t max_ops = fdp.ConsumeIntegralInRange<uint32_t>(8u, 160u);
    uint64_t next_seq = seq_base;

    for (uint32_t op_i = 0u; op_i < max_ops && fdp.remaining_bytes() > 0u; ++op_i) {
        const uint8_t action = fdp.ConsumeIntegralInRange<uint8_t>(0u, 9u);

        if (action <= 4u && rec_ctx.truth_count < kMaxSources && next_seq <= kStreamMaxSequence) {
            // Emit next causal source packet.
            const size_t rel = rec_ctx.truth_count;
            uint8_t* row = truth_storage.data() + rel * S;
            fill_deterministic_packet(
                row, S, data_seed ^ (static_cast<uint64_t>(rel) * 0xD1B54A32D192ED03ull));
            ++rec_ctx.truth_count;

            const uint64_t seq = next_seq++;
            FUZZ_CHECK(enc.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);

            // Round-trip source sequence through StreamCompactFrame.
            std::array<uint8_t, StreamCompactFrame::kMaxBytes> sf_buf{};
            size_t sf_w = 0u;
            FUZZ_CHECK(StreamCompactFrame::serialize_source(
                           seq, ByteSpan{sf_buf.data(), sf_buf.size()}, sf_w) == Status::Ok);
            StreamCompactFrame sf{};
            size_t sf_c = 0u;
            FUZZ_CHECK(StreamCompactFrame::deserialize(
                           ConstByteSpan{sf_buf.data(), sf_w}, sf, sf_c) == Status::Ok);
            FUZZ_CHECK(sf_c == sf_w && sf.kind == StreamCompactFrame::Kind::Source &&
                       sf.source_seq == seq);

            const uint8_t rx_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
            if (rx_mode == 0u) {
                // Immediate in-order arrival.
                FUZZ_CHECK(dec.add_source_packet(sf.source_seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            } else if (rx_mode == 1u) {
                // Drop (erasure).
            } else if (rx_mode == 2u) {
                // Reorder queue.
                delayed_sources.push_back(PendingSource{seq, rel});
            } else {
                // Immediate arrival + duplicate arrival (must succeed with identical payload).
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
        } else if (action == 5u && enc.active_window_count() > 0u) {
            // Emit a single repair packet.
            std::vector<uint8_t> rbuf(wire_bytes, 0xAAu);
            RepairHeader hdr{};
            FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), rbuf.size()}, hdr, enc_scr, pfor) ==
                       Status::Ok);
            const uint8_t wm = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
            const RepairHeader rx_hdr = roundtrip_repair_header(hdr, wm, fdp);

            const uint8_t r_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
            if (r_mode == 0u) {
                const Status st = dec.add_repair_packet(
                    rx_hdr, ConstByteSpan{rbuf.data(), rbuf.size()}, dec_scr, pfor);
                if (cfg.decoder_max_active_repairs == 0u) {
                    FUZZ_CHECK(st == Status::Ok);
                } else {
                    FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
                }
            } else if (r_mode == 1u) {
                delayed_repairs.push_back(PendingRepair{rx_hdr, std::move(rbuf)});
            } else if (r_mode == 2u) {
                // Deliver repair twice (duplicate repair equation).
                const Status st1 = dec.add_repair_packet(
                    rx_hdr, ConstByteSpan{rbuf.data(), rbuf.size()}, dec_scr, pfor);
                const Status st2 = dec.add_repair_packet(
                    rx_hdr, ConstByteSpan{rbuf.data(), rbuf.size()}, dec_scr, pfor);
                if (cfg.decoder_max_active_repairs == 0u) {
                    FUZZ_CHECK(st1 == Status::Ok && st2 == Status::Ok);
                } else {
                    FUZZ_CHECK((st1 == Status::Ok || st1 == Status::CapacityExceeded) &&
                               (st2 == Status::Ok || st2 == Status::CapacityExceeded));
                }
            }
        } else if (action == 6u && enc.active_window_count() > 0u) {
            // Emit a batch of consecutive repair packets.
            const uint32_t batch_n = fdp.ConsumeIntegralInRange<uint32_t>(1u, 12u);
            std::vector<uint8_t> bbuf(static_cast<size_t>(batch_n) * wire_bytes, 0xBBu);
            std::vector<uint8_t*> bptrs(batch_n);
            std::vector<RepairHeader> bhdrs(batch_n);
            for (uint32_t i = 0u; i < batch_n; ++i) {
                bptrs[i] = bbuf.data() + static_cast<size_t>(i) * wire_bytes;
            }
            FUZZ_CHECK(enc.emit_repair_batch(batch_n, bptrs.data(), bhdrs.data(), enc_scr, pfor) ==
                       Status::Ok);
            std::vector<RepairHeader> rx_hdrs(batch_n);
            std::vector<const uint8_t*> rx_ptrs(batch_n);
            std::vector<size_t> rx_lens(batch_n, wire_bytes);
            for (uint32_t i = 0u; i < batch_n; ++i) {
                rx_hdrs[i] =
                    roundtrip_repair_header(bhdrs[i], static_cast<uint8_t>(i & 3u), fdp);
                rx_ptrs[i] = bptrs[i];
            }
            const Status st = dec.add_repair_batch(
                rx_hdrs.data(), rx_ptrs.data(), rx_lens.data(), batch_n, dec_scr, pfor);
            if (cfg.decoder_max_active_repairs == 0u) {
                FUZZ_CHECK(st == Status::Ok);
            } else {
                FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
            }
        } else if (action == 7u) {
            // Advance encoder window (simulate receiver cumulative ACK).
            if (enc.window_end_exclusive() > enc.window_start()) {
                const uint64_t avail = enc.window_end_exclusive() - enc.window_start();
                const uint64_t adv = fdp.ConsumeIntegralInRange<uint64_t>(0u, avail + 4u);
                const uint64_t target =
                    (enc.window_start() <= std::numeric_limits<uint64_t>::max() - adv)
                        ? (enc.window_start() + adv)
                        : std::numeric_limits<uint64_t>::max();
                FUZZ_CHECK(enc.advance_window(target) == Status::Ok);
            }
        } else if (action == 8u) {
            // Flush some delayed out-of-order sources and repairs.
            if (!delayed_sources.empty()) {
                const size_t idx =
                    fdp.ConsumeIntegralInRange<size_t>(0u, delayed_sources.size() - 1u);
                const PendingSource ps = delayed_sources[idx];
                delayed_sources.erase(delayed_sources.begin() + static_cast<std::ptrdiff_t>(idx));
                const uint8_t* row = truth_storage.data() + ps.rel_idx * S;
                FUZZ_CHECK(dec.add_source_packet(ps.seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
            if (!delayed_repairs.empty()) {
                const size_t n = std::min<size_t>(delayed_repairs.size(), 6u);
                std::vector<RepairHeader> hdrs(n);
                std::vector<const uint8_t*> ptrs(n);
                std::vector<size_t> lens(n);
                for (size_t i = 0u; i < n; ++i) {
                    hdrs[i] = delayed_repairs[i].hdr;
                    ptrs[i] = delayed_repairs[i].data.data();
                    lens[i] = delayed_repairs[i].data.size();
                }
                const Status st = dec.add_repair_batch(
                    hdrs.data(), ptrs.data(), lens.data(), static_cast<uint32_t>(n), dec_scr, pfor);
                if (cfg.decoder_max_active_repairs == 0u) {
                    FUZZ_CHECK(st == Status::Ok);
                } else {
                    FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
                }
                delayed_repairs.erase(
                    delayed_repairs.begin(),
                    delayed_repairs.begin() + static_cast<std::ptrdiff_t>(n));
            }
        } else {
            // Drain FIFO and optionally hot-swap callback.
            drain_recovered();
            if (fdp.ConsumeBool()) {
                dec.set_recover_callback(
                    fdp.ConsumeBool() ? StreamRecoverCallback{&on_clean_recover, &rec_ctx}
                                      : StreamRecoverCallback{});
            }
        }
    }

    // Flush remaining delayed packets and drain final recovered FIFO.
    for (const PendingSource& ps : delayed_sources) {
        const uint8_t* row = truth_storage.data() + ps.rel_idx * S;
        FUZZ_CHECK(dec.add_source_packet(ps.seq, ConstByteSpan{row, S}, dec_scr, pfor) == Status::Ok);
    }
    for (const PendingRepair& pr : delayed_repairs) {
        const Status st = dec.add_repair_packet(
            pr.hdr, ConstByteSpan{pr.data.data(), pr.data.size()}, dec_scr, pfor);
        if (cfg.decoder_max_active_repairs == 0u) {
            FUZZ_CHECK(st == Status::Ok);
        } else {
            FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
        }
    }
    drain_recovered();

    const StreamDecoderStats st = dec.stats();
    FUZZ_CHECK(dec.pending_recovered_count() == 0u);
    (void)st;
}

// ----------------------------------------------------------------------------
// Track B: Adversarial / Corrupted Stream Packets, Headers & Re-Entrancy
// ----------------------------------------------------------------------------
struct ReentrantCtx {
    serval::StreamDecoder* dec = nullptr;
    serval::Workspace* ws = nullptr;
    serval::Workspace* scr = nullptr;
    serval::StreamConfig cfg{};
    uint32_t fires = 0u;
};

void on_reentrant_recover(void* user_ctx,
                          uint64_t seq,
                          const uint8_t* data,
                          size_t packet_bytes) noexcept {
    using namespace serval;
    auto* ctx = static_cast<ReentrantCtx*>(user_ctx);
    ++ctx->fires;
    FUZZ_CHECK(data != nullptr && packet_bytes == ctx->cfg.packet_bytes);

    // Re-entrant mutating operations MUST be rejected cleanly!
    FUZZ_CHECK(ctx->dec->reset(ctx->cfg, *ctx->ws) == Status::InvalidArgument);
    FUZZ_CHECK(ctx->dec->add_source_packet(seq, ConstByteSpan{data, packet_bytes}, *ctx->scr) ==
               Status::InvalidArgument);
    uint64_t popped_seq = 0u;
    FUZZ_CHECK(!ctx->dec->pop_recovered(&popped_seq, nullptr));

    // Read-only queries and callback swap ARE permitted.
    (void)ctx->dec->has_source_packet(seq);
    (void)ctx->dec->active_equation_count();
    (void)ctx->dec->unresolved_erasure_count();
}

void fuzz_adversarial_stream(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    // 1. Test invalid StreamConfig rejection on both encoder & decoder.
    {
        StreamConfig bad{};
        bad.window_size = fdp.ConsumeIntegral<uint32_t>();
        bad.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(0u, 64u);
        bad.parity_field = static_cast<StreamParityField>(fdp.ConsumeIntegral<uint8_t>());
        bad.chunk_schedule = static_cast<StreamChunkSchedule>(fdp.ConsumeIntegral<uint8_t>());
        bad.max_chunk_size = fdp.ConsumeIntegral<uint32_t>();
        bad.decoder_history_windows = fdp.ConsumeIntegral<uint32_t>();
        bad.decoder_max_active_repairs = fdp.ConsumeIntegral<uint32_t>();
        if (!validate_stream_config(bad)) {
            FUZZ_CHECK(StreamEncoder::required_workspace_bytes(bad) == 0u);
            FUZZ_CHECK(StreamEncoder::required_scratch_bytes(bad) == 0u);
            FUZZ_CHECK(StreamDecoder::required_workspace_bytes(bad) == 0u);
            FUZZ_CHECK(StreamDecoder::required_scratch_bytes(bad) == 0u);
            Workspace tiny(1024u);
            StreamEncoder e;
            StreamDecoder d;
            FUZZ_CHECK(e.reset(bad, tiny) == Status::InvalidArgument);
            FUZZ_CHECK(d.reset(bad, tiny) == Status::InvalidArgument);
        }
    }

    // 2. Valid decoder + adversarial/corrupted sources, repair headers & payloads.
    const StreamConfig cfg = pick_valid_config(fdp, 128u, 128u);
    const size_t S = cfg.packet_bytes;
    const size_t wire_bytes = stream_repair_wire_bytes(S, cfg.parity_field);

    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

    StreamEncoder enc;
    StreamDecoder dec;
    FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);

    // Emit on empty window MUST return NeedMorePackets.
    {
        std::vector<uint8_t> tmp(wire_bytes, 0u);
        RepairHeader rh{};
        FUZZ_CHECK(enc.emit_repair(ByteSpan{tmp.data(), tmp.size()}, rh, enc_scr) ==
                   Status::NeedMorePackets);
    }

    ReentrantCtx rctx{&dec, &dec_ws, &dec_scr, cfg, 0u};
    FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_reentrant_recover, &rctx}) ==
               Status::Ok);

    const uint64_t base = pick_seq_base(fdp);
    const uint32_t ops = fdp.ConsumeIntegralInRange<uint32_t>(4u, 80u);
    std::vector<uint8_t> pkt(S + 8u, 0u);
    std::vector<uint8_t> rep(wire_bytes + 8u, 0u);
    std::vector<uint8_t> pop_buf(S, 0u);

    for (uint32_t i = 0u; i < ops && fdp.remaining_bytes() > 0u; ++i) {
        const uint8_t kind = fdp.ConsumeIntegralInRange<uint8_t>(0u, 5u);
        if (kind == 0u) {
            // Arbitrary source packet (in-window, out-of-window, duplicate mismatch, or wrong size).
            const uint64_t seq = fdp.ConsumeBool()
                                     ? (base + fdp.ConsumeIntegralInRange<uint64_t>(0u, 64u))
                                     : fdp.ConsumeIntegral<uint64_t>();
            const size_t len = fdp.ConsumeBool()
                                   ? S
                                   : fdp.ConsumeIntegralInRange<size_t>(0u, S + 4u);
            if (len > 0u) {
                fill_deterministic_packet(pkt.data(), len, fdp.ConsumeIntegral<uint64_t>());
            }
            const ConstByteSpan sp =
                (len == 0u && fdp.ConsumeBool()) ? ConstByteSpan{} : ConstByteSpan{pkt.data(), len};
            (void)dec.add_source_packet(seq, sp, dec_scr);
        } else if (kind == 1u || kind == 2u) {
            // Repair packet with EITHER valid-ish header + corrupted payload OR totally wild header.
            RepairHeader hdr{};
            if (kind == 1u) {
                const uint64_t ws = base + fdp.ConsumeIntegralInRange<uint64_t>(0u, 32u);
                const uint64_t wlen = fdp.ConsumeIntegralInRange<uint64_t>(1u, cfg.window_size);
                hdr.win_start = ws;
                hdr.win_end_exclusive =
                    (ws <= std::numeric_limits<uint64_t>::max() - wlen) ? (ws + wlen) : ws;
                hdr.repair_seq = i;
                hdr.flags = stream_parity_field_flags(cfg.parity_field);
                hdr.reserved = 0u;
                hdr.repair_coord = stream_repair_coord(
                    fdp.ConsumeIntegralInRange<uint64_t>(0u, 64u), cfg.parity_field, cfg.key_seed);
            } else {
                hdr.win_start = fdp.ConsumeIntegral<uint64_t>();
                hdr.win_end_exclusive = fdp.ConsumeIntegral<uint64_t>();
                hdr.repair_seq = fdp.ConsumeIntegral<uint64_t>();
                hdr.repair_coord = fdp.ConsumeIntegral<uint32_t>();
                hdr.flags = fdp.ConsumeIntegral<uint16_t>();
                hdr.reserved = fdp.ConsumeIntegral<uint16_t>();
            }
            const size_t len = fdp.ConsumeBool()
                                   ? wire_bytes
                                   : fdp.ConsumeIntegralInRange<size_t>(0u, wire_bytes + 4u);
            if (len > 0u) {
                fill_deterministic_packet(rep.data(), len, fdp.ConsumeIntegral<uint64_t>());
            }
            const ConstByteSpan sp =
                (len == 0u && fdp.ConsumeBool()) ? ConstByteSpan{} : ConstByteSpan{rep.data(), len};
            (void)dec.add_repair_packet(hdr, sp, dec_scr);
        } else if (kind == 3u) {
            // Adversarial add_repair_batch with mixed valid/corrupted headers & lengths.
            const uint32_t cnt = fdp.ConsumeIntegralInRange<uint32_t>(0u, 6u);
            std::vector<RepairHeader> hdrs(cnt);
            std::vector<const uint8_t*> ptrs(cnt);
            std::vector<size_t> lens(cnt);
            std::vector<std::vector<uint8_t>> rbufs(cnt);
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint64_t ws = base + fdp.ConsumeIntegralInRange<uint64_t>(0u, 24u);
                const uint64_t wlen = fdp.ConsumeIntegralInRange<uint64_t>(0u, cfg.window_size + 4u);
                hdrs[j].win_start = ws;
                hdrs[j].win_end_exclusive =
                    (ws <= std::numeric_limits<uint64_t>::max() - wlen) ? (ws + wlen) : 0u;
                hdrs[j].flags = fdp.ConsumeBool() ? stream_parity_field_flags(cfg.parity_field)
                                                  : fdp.ConsumeIntegral<uint16_t>();
                hdrs[j].reserved = fdp.ConsumeBool() ? uint16_t{0u} : uint16_t{1u};
                hdrs[j].repair_coord = stream_repair_coord(j + i, cfg.parity_field, cfg.key_seed);
                const size_t rlen = fdp.ConsumeBool() ? wire_bytes : (wire_bytes - 1u);
                rbufs[j].resize(rlen);
                if (rlen > 0u) {
                    fill_deterministic_packet(rbufs[j].data(), rlen, fdp.ConsumeIntegral<uint64_t>());
                }
                ptrs[j] = rbufs[j].empty() ? nullptr : rbufs[j].data();
                lens[j] = rlen;
            }
            (void)dec.add_repair_batch(
                cnt > 0u ? hdrs.data() : nullptr,
                cnt > 0u ? ptrs.data() : nullptr,
                cnt > 0u ? lens.data() : nullptr,
                cnt,
                dec_scr);
        } else if (kind == 4u) {
            // Exercise encoder adversarial seq jumps, advance_window extremes, and tight scratch.
            const uint64_t seq = fdp.ConsumeBool()
                                     ? enc.window_end_exclusive()
                                     : fdp.ConsumeIntegral<uint64_t>();
            fill_deterministic_packet(pkt.data(), S, fdp.ConsumeIntegral<uint64_t>());
            (void)enc.add_source_packet(seq, ConstByteSpan{pkt.data(), S});
            if (fdp.ConsumeBool()) {
                (void)enc.advance_window(fdp.ConsumeIntegral<uint64_t>());
            }
            if (fdp.ConsumeBool()) {
                Workspace tiny_scr(16u);
                RepairHeader rh{};
                (void)enc.emit_repair(ByteSpan{rep.data(), wire_bytes}, rh, tiny_scr);
            }
        } else {
            // Pop recovered with null/non-null outputs and test copy_source_packet edge cases.
            uint64_t out_seq = 0u;
            const bool want_seq = fdp.ConsumeBool();
            const bool want_data = fdp.ConsumeBool();
            (void)dec.pop_recovered(want_seq ? &out_seq : nullptr,
                                    want_data ? pop_buf.data() : nullptr);
            (void)dec.copy_source_packet(
                base + fdp.ConsumeIntegralInRange<uint64_t>(0u, 64u),
                ByteSpan{pop_buf.data(), fdp.ConsumeIntegralInRange<size_t>(0u, S)});
        }
    }

    // Drain any remaining recovered packets cleanly.
    while (dec.pop_recovered(nullptr, nullptr)) {
    }
    (void)dec.stats();
}

// ----------------------------------------------------------------------------
// Track C: Full 256-Source Chunk & 128->256 Dyadic Merge Coverage + Recovery
//   Exercises complete 256-source aligned chunks (Flat256 promotion & DyadicRamp
//   16->32->64->128->256 sibling merges) plus Stage 1/2/3 recovery across both
//   GF16 and GF32 using compact S for high exec/s.
// ----------------------------------------------------------------------------
void fuzz_full_chunk256_stream(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    StreamConfig cfg{};
    cfg.window_size = fdp.ConsumeIntegralInRange<uint32_t>(276u, 512u);
    cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(1u, 32u);
    cfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
    cfg.chunk_schedule =
        fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
    cfg.max_chunk_size = kStreamMaxChunkSize;  // 256
    cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
    cfg.decoder_history_windows = fdp.ConsumeIntegralInRange<uint32_t>(1u, 2u);
    cfg.decoder_max_active_repairs = 0u;

    const size_t S = cfg.packet_bytes;
    const size_t wire_bytes = stream_repair_wire_bytes(S, cfg.parity_field);
    FUZZ_CHECK(wire_bytes > 0u);

    static constexpr uint64_t kAlignedBases[] = {
        0ull,
        256ull,
        32512ull,  // Crosses V_15 32,768 boundary inside the 256-source chunk!
        261888ull, // Crosses M2-R 2^18 boundary!
        (uint64_t{1u} << 32u) - 256ull,
        (uint64_t{1u} << 48u) - 256ull,
        (kStreamMaxSequence - 512ull) & ~uint64_t{255ull},
    };
    const uint64_t seq_base = fdp.PickValueInArray(kAlignedBases);
    const uint32_t n_total = fdp.ConsumeIntegralInRange<uint32_t>(256u, 276u);
    const uint64_t data_seed = fdp.ConsumeIntegral<uint64_t>();
    const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    SyncParallelCtx pctx{num_threads, fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                           : ParallelForFn{};

    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws(StreamDecoder::required_workspace_bytes(cfg));
    Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

    StreamEncoder enc;
    StreamDecoder dec;
    FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);

    std::vector<uint8_t> truth(static_cast<size_t>(n_total) * S);
    CleanRecoverCtx rec_ctx{seq_base, S, &truth, n_total, 0u};
    FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
               Status::Ok);

    // Choose 1..4 distinct erasures (always at least 1 inside the committed 256-source chunk
    // OR optionally 0 inside the chunk and 1 in the tail so Stage 1 intact-256-chunk cancellation
    // AND Stage 2 damaged-256-chunk cancellation are both thoroughly exercised!).
    const uint32_t e_count = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    std::vector<uint8_t> erased(n_total, 0u);
    uint32_t erased_actual = 0u;
    const bool intact_chunk_mode = (n_total > 256u) && fdp.ConsumeBool();
    for (uint32_t i = 0u; i < e_count; ++i) {
        uint32_t idx = intact_chunk_mode
                           ? fdp.ConsumeIntegralInRange<uint32_t>(256u, n_total - 1u)
                           : fdp.ConsumeIntegralInRange<uint32_t>(0u, n_total - 1u);
        while (erased[idx] != 0u) {
            idx = intact_chunk_mode
                      ? (256u + ((idx - 256u + 1u) % (n_total - 256u)))
                      : ((idx + 1u) % n_total);
            if (intact_chunk_mode && erased_actual >= (n_total - 256u)) {
                break;
            }
        }
        if (erased[idx] == 0u) {
            erased[idx] = 1u;
            ++erased_actual;
        }
    }
    FUZZ_CHECK(erased_actual >= 1u);

    for (uint32_t i = 0u; i < n_total; ++i) {
        uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
        fill_deterministic_packet(
            row, S, data_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
        const uint64_t seq = seq_base + i;
        FUZZ_CHECK(enc.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
        if (erased[i] == 0u) {
            FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                       Status::Ok);
        }
    }

    // Confirm a full 256-source aligned chunk was committed on the encoder!
    FUZZ_CHECK(enc.committed_chunk_count() >= 1u);
    FUZZ_CHECK(enc.committed_end() - enc.committed_begin() >= kStreamMaxChunkSize);

    // Emit exactly `erased_actual` consecutive repairs over this fixed window: forms an exact
    // square Cauchy matrix (guaranteed invertible in both GF16 and GF32 -> 100% recovery!).
    std::vector<uint8_t> rbuf(static_cast<size_t>(erased_actual) * wire_bytes, 0xCCu);
    std::vector<uint8_t*> rptrs(erased_actual);
    std::vector<const uint8_t*> rx_ptrs(erased_actual);
    std::vector<size_t> rx_lens(erased_actual, wire_bytes);
    std::vector<RepairHeader> rhdrs(erased_actual);
    for (uint32_t i = 0u; i < erased_actual; ++i) {
        rptrs[i] = rbuf.data() + static_cast<size_t>(i) * wire_bytes;
        rx_ptrs[i] = rptrs[i];
    }
    FUZZ_CHECK(enc.emit_repair_batch(erased_actual, rptrs.data(), rhdrs.data(), enc_scr, pfor) ==
               Status::Ok);
    for (uint32_t i = 0u; i < erased_actual; ++i) {
        rhdrs[i] = roundtrip_repair_header(rhdrs[i], static_cast<uint8_t>(i & 3u), fdp);
    }

    if (fdp.ConsumeBool()) {
        FUZZ_CHECK(dec.add_repair_batch(
                       rhdrs.data(), rx_ptrs.data(), rx_lens.data(), erased_actual, dec_scr, pfor) ==
                   Status::Ok);
    } else {
        for (uint32_t i = 0u; i < erased_actual; ++i) {
            FUZZ_CHECK(dec.add_repair_packet(
                           rhdrs[i], ConstByteSpan{rx_ptrs[i], wire_bytes}, dec_scr, pfor) ==
                       Status::Ok);
        }
    }

    FUZZ_CHECK(rec_ctx.cb_count == erased_actual);
    FUZZ_CHECK(dec.pending_recovered_count() == erased_actual);
    uint32_t popped = 0u;
    uint64_t rseq = 0u;
    std::vector<uint8_t> pop_buf(S, 0x55u);
    while (dec.pop_recovered(&rseq, pop_buf.data())) {
        FUZZ_CHECK(rseq >= seq_base && (rseq - seq_base) < n_total);
        const size_t rel = static_cast<size_t>(rseq - seq_base);
        FUZZ_CHECK(erased[rel] == 1u);
        FUZZ_CHECK(std::memcmp(pop_buf.data(), truth.data() + rel * S, S) == 0);
        ++popped;
    }
    FUZZ_CHECK(popped == erased_actual);

    std::vector<uint8_t> copy_buf(S, 0x33u);
    for (uint32_t i = 0u; i < n_total; ++i) {
        if (erased[i] != 0u) {
            FUZZ_CHECK(dec.has_source_packet(seq_base + i));
            FUZZ_CHECK(dec.copy_source_packet(
                           seq_base + i, ByteSpan{copy_buf.data(), copy_buf.size()}) == Status::Ok);
            FUZZ_CHECK(std::memcmp(copy_buf.data(), truth.data() + static_cast<size_t>(i) * S, S) == 0);
        }
    }
}

void maybe_apply_startup_isa_override() noexcept {
    const char* env = std::getenv("SERVAL_FUZZ_ISA");
    if (env == nullptr || env[0] == '\0') {
        return;
    }
    static constexpr serval::IsaLevel kLevels[] = {
        serval::IsaLevel::Scalar,
        serval::IsaLevel::Neon,
        serval::IsaLevel::Ssse3,
        serval::IsaLevel::Avx128,
        serval::IsaLevel::Avx2,
        serval::IsaLevel::Avx2Gfni,
        serval::IsaLevel::Avx512,
        serval::IsaLevel::Avx512Gfni,
    };
    for (serval::IsaLevel lvl : kLevels) {
        if (std::strcmp(env, serval::isa_level_name(lvl)) == 0) {
            if (!serval::set_forced_isa(lvl)) {
                std::fprintf(stderr, "fuzz_stream: host does not support SERVAL_FUZZ_ISA=%s\n", env);
                std::abort();
            }
            return;
        }
    }
    std::fprintf(stderr, "fuzz_stream: unknown SERVAL_FUZZ_ISA=%s\n", env);
    std::abort();
}

}  // namespace

extern "C" int LLVMFuzzerInitialize(int* /*argc*/, char*** /*argv*/) {
    maybe_apply_startup_isa_override();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size == 0u) {
        return 0;
    }
    FuzzedDataProvider fdp(data, size);
    const uint8_t track = fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u);
    if (track <= 1u) {
        fuzz_clean_stream(fdp);
    } else if (track <= 3u) {
        fuzz_adversarial_stream(fdp);
    } else {
        fuzz_full_chunk256_stream(fdp);
    }
    return 0;
}
