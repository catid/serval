// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Mode 2 StreamEncoder + StreamDecoder (Wave A/B/B-2B/C-2.5/C-4/C-4.5/D).
// Covers:
//   - Track A (Clean Stream + Mandatory 1-Erasure Recovery): W in [16, 512], S in [1, 512],
//     GF16 & GF32, Flat256 & DyadicRamp, verify_wire_consistency false & true, seq_base spanning
//     0 / V_15 (32768) / 2^18 / 2^32 / 2^48 / kStreamMaxSequence, W2 0xCC-poisoned external arena
//     reset() reuse, HWM bounds, legacy 32B / M2-Var / StreamCompactFrame / M2-R / F1 / F2 framing
//   - Track B (Adversarial & Hostile PersistentRref): invalid configs, corrupted repair headers
//     & random payloads, re-entrancy guards (incl. set_verify_wire_consistency), AND hostile
//     3+-window overlapping/colliding/rank-deficient/wraparound/m > max_m_rref staircases
//   - Track C (Full 256-Source Chunk & R2-U6(a..d) s1_planes LRU / Cauchy Patch / slot_q==15)
//   - Track D (Wave B-2B 2-Window Hankel 3b+ & Clean 3+-Window PersistentRref Staircases)
//   - Track E (Wave C-2.5 Mode 2 Fastpaths & Invariants: E0 W3-ZM, E1 Tiny Direct Cauchy, E2 A1_fast_GO)
//   - Track F (Wave C-4 + C-4.5 + a63-7 7C Blind-Spot Closure):
//     F0: verify_wire_consistency false vs true (1A/1B/3A), Two-Mode ComponentTx CancelWave
//         multi-wave rollback (count==1 & Stage 3b count==2), always-on odd-S padding & empty-window
//     F1: #3.3 tiny-window zero-cache (W<=128 && L<=64, 64-offset alignment & exact-1 preflight),
//         paired W=128/129 & S=128/129, and C5 W<=128 rate-sensitive cadence transitions
//     F2: C2 jumbo partial-slab pacing (G=256, S=32767/32768), BUG-12 non-monotonic emit_repair_batch
//         overlap checks (<=512, >512 <=32 runs, >512 >32 runs), W3-F W=1023/1024/1025 127/128B,
//         and repair_seq near UINT64_MAX (unconditional decoder + guarded encoder hook)
//     F3: Item 3 in-place IFFT4 leaves, const copy_source_packet / DirectLeafProj, EvictionTx
//         speculative overwrite rollback, and commit_ev_tx wrapped-eviction leaf clearing
//     F4: BUG-04/05/06/17 (persistent/ephemeral RREF scalar basis survival, same-coord #1695 P0-1
//         1-gap & shared-col_hi, strict kStreamMaxSequence zero-mutation OOB rejection)
//     F5: Sampled exact-boundary ComponentTx/EvictionTx scratch-exhaustion rollback with full
//         state/stats/FIFO/retained-data + clean-reference retry equivalence
//     F6: Stage 3c E=256/512 staggered Hankel + reducible wide multi-block Schur (sE=1026 > 1024)
//     F7: In-process Scalar vs host-ISA differential parity on clean Mode 2 streams
//   - Track G (Wave D Mode 2 — D-3 4B.4 / 4B.1 / 4B.2):
//     G0: 4B.4 global rolling Q_gamma (W >= 1024, plane_stride <= 8192): out-of-order slot_q==15
//         before 0, dead-lane damaged leaves, live set_verify_wire_consistency false<->true toggle,
//         and EvictionTx global-coord IFFT4 leaf rollback
//     G1: 4B.1 Route 1 Adaptive V_b + pure-XOR shared-coset derivative F'_u(y) (b=4 & b>=5, GF16/32)
//     G2: 4B.1 Route 2 s_4-Quotient SparsePayloadTree + 4B.2 s_4-FWHT (E >= 1024, +7 & 32768 rollover)
//     G3: 4B.1 Route 3 GF16 Factored V_15 = V_8 x V_7 transform + 4B.2 E=2048 scattered bursts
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
    cfg.verify_wire_consistency = fdp.ConsumeBool();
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

    if (wire_mode == 3u) {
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

    if (wire_mode == 4u) {
        // wire_mode == 4u: Wave C-2.5 F1 StreamShortFrame (6..8 B anchored GF16 or M2-Var fallback).
        std::array<uint8_t, StreamShortFrame::kMaxBytes> buf{};
        size_t written = 0u;
        FUZZ_CHECK(StreamShortFrame::serialize_repair(
                       hdr, ByteSpan{buf.data(), buf.size()}, written) == Status::Ok);
        FUZZ_CHECK(written >= StreamShortFrame::kMinRepairBytes &&
                   written <= StreamShortFrame::kMaxBytes);
        FUZZ_CHECK(StreamShortFrame::encoded_size_from_prefix(ConstByteSpan{buf.data(), written}) ==
                   written);
        StreamShortFrame fr{};
        size_t consumed = 0u;
        FUZZ_CHECK(StreamShortFrame::deserialize(
                       ConstByteSpan{buf.data(), written}, fr, consumed) == Status::Ok);
        FUZZ_CHECK(consumed == written && fr.kind == StreamShortFrame::Kind::Repair);
        FUZZ_CHECK(fr.repair.win_start == hdr.win_start &&
                   fr.repair.win_end_exclusive == hdr.win_end_exclusive &&
                   fr.repair.repair_seq == 0u &&
                   fr.repair.repair_coord == hdr.repair_coord &&
                   fr.repair.flags == hdr.flags &&
                   fr.repair.reserved == 0u);
        return fr.repair;
    }

    // wire_mode == 5u: Wave C-2.5 F2 StreamRelativeFrame (5/6/7 B relative authenticated interval).
    std::array<uint8_t, StreamRelativeFrame::kMaxBytes> buf{};
    size_t written = 0u;
    FUZZ_CHECK(StreamRelativeFrame::serialize_repair(
                   hdr, ByteSpan{buf.data(), buf.size()}, written) == Status::Ok);
    FUZZ_CHECK(written >= StreamRelativeFrame::kTinyRepairBytes &&
               written <= StreamRelativeFrame::kMaxBytes);
    FUZZ_CHECK(StreamRelativeFrame::encoded_size_from_prefix(ConstByteSpan{buf.data(), 1u}) ==
               written);
    const uint64_t max_back = std::min<uint64_t>(hdr.win_start, 2000u);
    const uint64_t back = fdp.ConsumeIntegralInRange<uint64_t>(0u, max_back);
    const uint64_t min_ws = hdr.win_start - back;
    const uint64_t max_fwd = std::min<uint64_t>(
        StreamRelativeFrame::kMaxSpan - 1u - back,
        std::numeric_limits<uint64_t>::max() - hdr.win_start);
    const uint64_t fwd = fdp.ConsumeIntegralInRange<uint64_t>(0u, std::min<uint64_t>(max_fwd, 2000u));
    const uint64_t max_ws = hdr.win_start + fwd;
    StreamRelativeFrame fr{};
    size_t consumed = 0u;
    FUZZ_CHECK(StreamRelativeFrame::deserialize(
                   ConstByteSpan{buf.data(), written}, min_ws, max_ws, fr, consumed) == Status::Ok);
    FUZZ_CHECK(consumed == written && fr.kind == StreamRelativeFrame::Kind::Repair);
    FUZZ_CHECK(fr.repair.win_start == hdr.win_start &&
               fr.repair.win_end_exclusive == hdr.win_end_exclusive &&
               fr.repair.repair_seq == 0u &&
               fr.repair.repair_coord == hdr.repair_coord &&
               fr.repair.flags == hdr.flags &&
               fr.repair.reserved == 0u);
    return fr.repair;
}

// ----------------------------------------------------------------------------
// Track A: Clean End-to-End Stream Simulation + W2 0xCC-Poisoned Arena Reset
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

    // W2 0xCC-poisoned external backing arenas catch any uninitialized read of workspace or stride tails!
    const bool use_poisoned_ext = fdp.ConsumeBool();
    std::vector<uint8_t> ext_enc_buf;
    std::vector<uint8_t> ext_dec_buf;
    std::vector<uint8_t> ext_dscr_buf;
    Workspace enc_ws;
    Workspace enc_scr(enc_scr_req);
    Workspace dec_ws;
    Workspace dec_scr;
    if (use_poisoned_ext) {
        ext_enc_buf.assign(enc_ws_req + 64u, 0xCCu);
        ext_dec_buf.assign(dec_ws_req + 64u, 0xCCu);
        ext_dscr_buf.assign(dec_scr_req + 64u, 0xCCu);
        enc_ws = Workspace::from_external(ext_enc_buf.data(), ext_enc_buf.size());
        dec_ws = Workspace::from_external(ext_dec_buf.data(), ext_dec_buf.size());
        dec_scr = Workspace::from_external(ext_dscr_buf.data(), ext_dscr_buf.size());
    } else {
        FUZZ_CHECK(enc_ws.reserve(enc_ws_req));
        FUZZ_CHECK(dec_ws.reserve(dec_ws_req));
        FUZZ_CHECK(dec_scr.reserve(dec_scr_req));
    }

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
            probe_hdr, fdp.ConsumeIntegralInRange<uint8_t>(0u, 5u), fdp);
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

        // Re-poison external arenas before reusing via reset()!
        enc_ws.reset();
        dec_ws.reset();
        if (use_poisoned_ext) {
            std::memset(ext_enc_buf.data(), 0xCC, ext_enc_buf.size());
            std::memset(ext_dec_buf.data(), 0xCC, ext_dec_buf.size());
            enc_ws = Workspace::from_external(ext_enc_buf.data(), ext_enc_buf.size());
            dec_ws = Workspace::from_external(ext_dec_buf.data(), ext_dec_buf.size());
        }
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
            const size_t rel = rec_ctx.truth_count;
            uint8_t* row = truth_storage.data() + rel * S;
            fill_deterministic_packet(
                row, S, data_seed ^ (static_cast<uint64_t>(rel) * 0xD1B54A32D192ED03ull));
            ++rec_ctx.truth_count;

            const uint64_t seq = next_seq++;
            FUZZ_CHECK(enc.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);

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

            // Also round-trip Wave C-2.5 F1 StreamShortFrame & F2 StreamRelativeFrame source framing.
            std::array<uint8_t, StreamShortFrame::kMaxBytes> ssf_buf{};
            size_t ssf_w = 0u;
            FUZZ_CHECK(StreamShortFrame::serialize_source(
                           seq, ByteSpan{ssf_buf.data(), ssf_buf.size()}, ssf_w) == Status::Ok);
            StreamShortFrame ssf{};
            size_t ssf_c = 0u;
            FUZZ_CHECK(StreamShortFrame::deserialize(
                           ConstByteSpan{ssf_buf.data(), ssf_w}, ssf, ssf_c) == Status::Ok);
            FUZZ_CHECK(ssf_c == ssf_w && ssf.kind == StreamShortFrame::Kind::Source &&
                       ssf.source_seq == seq);

            std::array<uint8_t, StreamRelativeFrame::kSourceBytes> srf_buf{};
            size_t srf_w = 0u;
            FUZZ_CHECK(StreamRelativeFrame::serialize_source(
                           seq, ByteSpan{srf_buf.data(), srf_buf.size()}, srf_w) == Status::Ok);
            const uint64_t rel_back = std::min<uint64_t>(seq, 512u);
            const uint64_t rel_min = seq - rel_back;
            const uint64_t rel_max =
                seq + std::min<uint64_t>(512u, std::numeric_limits<uint64_t>::max() - seq);
            StreamRelativeFrame srf{};
            size_t srf_c = 0u;
            FUZZ_CHECK(StreamRelativeFrame::deserialize(
                           ConstByteSpan{srf_buf.data(), srf_w}, rel_min, rel_max, srf, srf_c) ==
                       Status::Ok);
            FUZZ_CHECK(srf_c == srf_w && srf.kind == StreamRelativeFrame::Kind::Source &&
                       srf.source_seq == seq);

            const uint8_t rx_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
            if (rx_mode == 0u) {
                FUZZ_CHECK(dec.add_source_packet(sf.source_seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            } else if (rx_mode == 1u) {
                // Drop (erasure).
            } else if (rx_mode == 2u) {
                delayed_sources.push_back(PendingSource{seq, rel});
            } else {
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
        } else if (action == 5u && enc.active_window_count() > 0u) {
            std::vector<uint8_t> rbuf(wire_bytes, 0xAAu);
            RepairHeader hdr{};
            FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), rbuf.size()}, hdr, enc_scr, pfor) ==
                       Status::Ok);
            const uint8_t wm = fdp.ConsumeIntegralInRange<uint8_t>(0u, 5u);
            const RepairHeader rx_hdr = roundtrip_repair_header(hdr, wm, fdp);

            const uint8_t r_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
            if (r_mode == 0u) {
                const Status st = dec.add_repair_packet(
                    rx_hdr, ConstByteSpan{rbuf.data(), rbuf.size()}, dec_scr, pfor);
                // P1-C1: decoder_max_active_repairs == 0 selects auto_cap = max(256, 2*W),
                // not unbounded; CapacityExceeded is legitimate under deep unsolved chains.
                FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
            } else if (r_mode == 1u) {
                delayed_repairs.push_back(PendingRepair{rx_hdr, std::move(rbuf)});
            } else if (r_mode == 2u) {
                const Status st1 = dec.add_repair_packet(
                    rx_hdr, ConstByteSpan{rbuf.data(), rbuf.size()}, dec_scr, pfor);
                const Status st2 = dec.add_repair_packet(
                    rx_hdr, ConstByteSpan{rbuf.data(), rbuf.size()}, dec_scr, pfor);
                FUZZ_CHECK((st1 == Status::Ok || st1 == Status::CapacityExceeded) &&
                           (st2 == Status::Ok || st2 == Status::CapacityExceeded));
            }
        } else if (action == 6u && enc.active_window_count() > 0u) {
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
                    roundtrip_repair_header(bhdrs[i], static_cast<uint8_t>(i % 6u), fdp);
                rx_ptrs[i] = bptrs[i];
            }
            const Status st = dec.add_repair_batch(
                rx_hdrs.data(), rx_ptrs.data(), rx_lens.data(), batch_n, dec_scr, pfor);
            FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
        } else if (action == 7u) {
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
                FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
                delayed_repairs.erase(
                    delayed_repairs.begin(),
                    delayed_repairs.begin() + static_cast<std::ptrdiff_t>(n));
            }
        } else {
            drain_recovered();
            if (fdp.ConsumeBool()) {
                dec.set_recover_callback(
                    fdp.ConsumeBool() ? StreamRecoverCallback{&on_clean_recover, &rec_ctx}
                                      : StreamRecoverCallback{});
            }
        }
    }

    for (const PendingSource& ps : delayed_sources) {
        const uint8_t* row = truth_storage.data() + ps.rel_idx * S;
        FUZZ_CHECK(dec.add_source_packet(ps.seq, ConstByteSpan{row, S}, dec_scr, pfor) == Status::Ok);
    }
    for (const PendingRepair& pr : delayed_repairs) {
        const Status st = dec.add_repair_packet(
            pr.hdr, ConstByteSpan{pr.data.data(), pr.data.size()}, dec_scr, pfor);
        FUZZ_CHECK(st == Status::Ok || st == Status::CapacityExceeded);
    }
    drain_recovered();

    const StreamDecoderStats st = dec.stats();
    FUZZ_CHECK(dec.pending_recovered_count() == 0u);
    FUZZ_CHECK(enc_ws.high_water_mark() <= (use_poisoned_ext ? (enc_ws_req + 64u) : enc_ws_req));
    FUZZ_CHECK(dec_ws.high_water_mark() <= (use_poisoned_ext ? (dec_ws_req + 64u) : dec_ws_req));
    FUZZ_CHECK(enc_scr.high_water_mark() <= enc_scr_req);
    FUZZ_CHECK(dec_scr.high_water_mark() <= (use_poisoned_ext ? (dec_scr_req + 64u) : dec_scr_req));
    (void)st;
}

// ----------------------------------------------------------------------------
// Track B: Adversarial / Corrupted Stream Packets, Re-Entrancy, & Hostile
//          PersistentRref (3+-Window Colliding / Rank-Deficient / m > max_m_rref)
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

    FUZZ_CHECK(ctx->dec->reset(ctx->cfg, *ctx->ws) == Status::InvalidArgument);
    const bool prev_verify = ctx->dec->verify_wire_consistency();
    FUZZ_CHECK(ctx->dec->set_verify_wire_consistency(!prev_verify) == Status::InvalidArgument);
    FUZZ_CHECK(ctx->dec->verify_wire_consistency() == prev_verify);
    FUZZ_CHECK(ctx->dec->add_source_packet(seq, ConstByteSpan{data, packet_bytes}, *ctx->scr) ==
               Status::InvalidArgument);
    uint64_t popped_seq = 0u;
    FUZZ_CHECK(!ctx->dec->pop_recovered(&popped_seq, nullptr));

    (void)ctx->dec->has_source_packet(seq);
    (void)ctx->dec->active_equation_count();
    (void)ctx->dec->unresolved_erasure_count();
}

void fuzz_adversarial_stream(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    // 1. Invalid StreamConfig rejection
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

    // 2. Hostile 3+-window PersistentRref stress (colliding repair_coords, rank-deficient,
    //    V_15 wraparound, m > max_m_rref overflow guard, Step-1b invalidations)!
    if (fdp.ConsumeBool()) {
        StreamConfig hcfg{};
        hcfg.window_size = fdp.ConsumeIntegralInRange<uint32_t>(16u, 32u);
        hcfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(1u, 32u);
        hcfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        hcfg.chunk_schedule =
            fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
        hcfg.max_chunk_size = 16u;
        hcfg.decoder_history_windows = 2u;
        hcfg.decoder_max_active_repairs = 256u;

        const size_t S = hcfg.packet_bytes;
        const size_t wb = stream_repair_wire_bytes(S, hcfg.parity_field);
        std::vector<uint8_t> d_arena(StreamDecoder::required_workspace_bytes(hcfg) + 64u, 0xCCu);
        Workspace d_ws = Workspace::from_external(d_arena.data(), d_arena.size());
        Workspace d_scr(StreamDecoder::required_scratch_bytes(hcfg));
        StreamDecoder dec;
        FUZZ_CHECK(dec.reset(hcfg, d_ws) == Status::Ok);

        const uint64_t base = fdp.ConsumeBool() ? 32756ull : 0ull;  // V_15 32,768 wraparound!
        const uint32_t n_rep = fdp.ConsumeIntegralInRange<uint32_t>(64u, 140u);
        std::vector<uint8_t> rep(wb, 0u);
        std::vector<uint8_t> src(S, 0u);

        for (uint32_t i = 0u; i < n_rep && fdp.remaining_bytes() > 0u; ++i) {
            const uint32_t win_k = i % 5u;  // 5 staggered overlapping windows!
            const uint64_t ws = base + win_k * 3u;
            const uint64_t wlen =
                std::min<uint64_t>(hcfg.window_size, fdp.ConsumeIntegralInRange<uint64_t>(6u, hcfg.window_size));
            RepairHeader hdr{};
            hdr.win_start = ws;
            hdr.win_end_exclusive = ws + wlen;
            hdr.repair_seq = i;
            hdr.flags = stream_parity_field_flags(hcfg.parity_field);
            hdr.reserved = 0u;
            // Deliberately mix colliding/repeated repair_coords with distinct ones!
            const uint64_t rseq_idx = fdp.ConsumeBool() ? (i % 6u) : static_cast<uint64_t>(i);
            hdr.repair_coord = stream_repair_coord(rseq_idx, hcfg.parity_field, hcfg.key_seed);
            fill_deterministic_packet(rep.data(), wb, fdp.ConsumeIntegral<uint64_t>());
            (void)dec.add_repair_packet(hdr, ConstByteSpan{rep.data(), wb}, d_scr);

            // Periodically inject surviving source packets to trigger Step-1b / PersistentRref column drops!
            if ((i & 7u) == 3u) {
                const uint64_t sseq = base + fdp.ConsumeIntegralInRange<uint64_t>(0u, 36u);
                fill_deterministic_packet(src.data(), S, fdp.ConsumeIntegral<uint64_t>());
                (void)dec.add_source_packet(sseq, ConstByteSpan{src.data(), S}, d_scr);
            }
        }
        while (dec.pop_recovered(nullptr, nullptr)) {
        }
        (void)dec.stats();
        return;
    }

    // 3. General adversarial decoder + encoder + re-entrancy stress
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

    while (dec.pop_recovered(nullptr, nullptr)) {
    }
    (void)dec.stats();
}

// ----------------------------------------------------------------------------
// Track C: True 256-Source Decoder Chunks (W >= 1024 -> g_max == 256) &
//          R2-U6(a..d) s1_planes Cauchy Delta Patch / Full 16-Lane Coset Sweep
//          / Genuine chunk_cache LRU Eviction & Revisit (> 16 Cache Slots!)
// ----------------------------------------------------------------------------
void fuzz_full_chunk256_and_coset_lru(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    // P1-9: R2-U6(a) caps decoder g_max = max(32, floor_pow2(W/4)), so W >= 1024 is REQUIRED
    // for true 256-source decoder chunks (g_max == 256, chunk_cache slots = (1024/256) + 12 = 16)!
    StreamConfig cfg{};
    cfg.window_size = 1024u;
    cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(1u, 16u);
    cfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
    cfg.chunk_schedule =
        fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
    cfg.max_chunk_size = kStreamMaxChunkSize;  // 256 -> decoder g_max == 256 at W == 1024!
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
        (kStreamMaxSequence - 1024ull) & ~uint64_t{255ull},
    };
    const uint64_t seq_base = fdp.PickValueInArray(kAlignedBases);
    const uint64_t data_seed = fdp.ConsumeIntegral<uint64_t>();
    const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    SyncParallelCtx pctx{num_threads, fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                           : ParallelForFn{};

    std::vector<uint8_t> enc_arena(StreamEncoder::required_workspace_bytes(cfg) + 64u, 0xCCu);
    std::vector<uint8_t> dec_arena(StreamDecoder::required_workspace_bytes(cfg) + 64u, 0xCCu);
    Workspace enc_ws = Workspace::from_external(enc_arena.data(), enc_arena.size());
    Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws = Workspace::from_external(dec_arena.data(), dec_arena.size());
    Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

    StreamEncoder enc;
    StreamDecoder dec;
    FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);

    const uint8_t sub_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);

    if (sub_mode == 0u) {
        // Sub-mode 0: R2-U6(a..d) damaged->intact Cauchy delta patch + slot_q = 0..15 + coset 1
        // on a TRUE 256-source decoder chunk (W == 1024, g_max == 256)!
        const uint32_t n_total = 276u;
        std::vector<uint8_t> truth(static_cast<size_t>(n_total) * S);
        CleanRecoverCtx rec_ctx{seq_base, S, &truth, n_total, 0u};
        FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
                   Status::Ok);

        const uint32_t patch_idx = fdp.ConsumeIntegralInRange<uint32_t>(0u, 255u);
        const uint32_t tail_erased_begin = 256u;
        const uint32_t tail_erased_count = 18u;
        for (uint32_t i = 0u; i < n_total; ++i) {
            uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(
                row, S, data_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            const uint64_t seq = seq_base + i;
            FUZZ_CHECK(enc.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
            const bool is_tail_erased =
                (i >= tail_erased_begin && i < tail_erased_begin + tail_erased_count);
            if (i != patch_idx && !is_tail_erased) {
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
        }
        FUZZ_CHECK(enc.committed_chunk_count() >= 1u);

        constexpr uint32_t kCosetRepairs = 20u;
        std::vector<uint8_t> rbuf(kCosetRepairs * wire_bytes, 0xCCu);
        std::vector<uint8_t*> rptrs(kCosetRepairs);
        std::vector<RepairHeader> rhdrs(kCosetRepairs);
        for (uint32_t i = 0u; i < kCosetRepairs; ++i) {
            rptrs[i] = rbuf.data() + static_cast<size_t>(i) * wire_bytes;
        }
        FUZZ_CHECK(enc.emit_repair_batch(kCosetRepairs, rptrs.data(), rhdrs.data(), enc_scr, pfor) ==
                   Status::Ok);

        // Feed slot_q = 0..2 while chunk 0 is damaged (3 < 19 erasures -> populates s1_planes for damaged chunk),
        // then deliver patch_idx (promotes damaged->intact via Cauchy delta patch!), then feed slot_q = 3..19!
        for (uint32_t i = 0u; i < 3u; ++i) {
            const RepairHeader rx_h = roundtrip_repair_header(rhdrs[i], static_cast<uint8_t>(i & 3u), fdp);
            FUZZ_CHECK(dec.add_repair_packet(
                           rx_h, ConstByteSpan{rptrs[i], wire_bytes}, dec_scr, pfor) == Status::Ok);
        }
        FUZZ_CHECK(!dec.has_source_packet(seq_base + patch_idx));
        FUZZ_CHECK(dec.add_source_packet(
                       seq_base + patch_idx,
                       ConstByteSpan{truth.data() + static_cast<size_t>(patch_idx) * S, S},
                       dec_scr,
                       pfor) == Status::Ok);
        for (uint32_t i = 3u; i < kCosetRepairs; ++i) {
            const RepairHeader rx_h = roundtrip_repair_header(rhdrs[i], static_cast<uint8_t>(i & 3u), fdp);
            FUZZ_CHECK(dec.add_repair_packet(
                           rx_h, ConstByteSpan{rptrs[i], wire_bytes}, dec_scr, pfor) == Status::Ok);
        }
        FUZZ_CHECK(rec_ctx.cb_count == tail_erased_count);
        std::vector<uint8_t> cbuf(S, 0x33u);
        for (uint32_t i = tail_erased_begin; i < tail_erased_begin + tail_erased_count; ++i) {
            FUZZ_CHECK(dec.has_source_packet(seq_base + i));
            FUZZ_CHECK(dec.copy_source_packet(seq_base + i, ByteSpan{cbuf.data(), cbuf.size()}) ==
                       Status::Ok);
            FUZZ_CHECK(std::memcmp(cbuf.data(), truth.data() + static_cast<size_t>(i) * S, S) == 0);
        }
        uint64_t rseq = 0u;
        uint32_t popped_n = 0u;
        while (dec.pop_recovered(&rseq, cbuf.data())) {
            FUZZ_CHECK(rseq >= seq_base && (rseq - seq_base) < n_total);
            FUZZ_CHECK(std::memcmp(cbuf.data(), truth.data() + static_cast<size_t>(rseq - seq_base) * S, S) == 0);
            ++popped_n;
        }
        FUZZ_CHECK(popped_n == tail_erased_count);
        return;
    }

    if (sub_mode == 1u) {
        // Sub-mode 1 (P1-9): Genuine chunk_cache LRU eviction + evicted-entry revisit!
        // At W == 1024, g_max == 256 -> chunk_cache has exactly 16 slots ((1024/256) + 12 = 16).
        // Feed 3 intact 256-source chunks [0..767] + 18 erased tail packets [768..785] (+ anchors 786..789).
        // Emit 96 repairs spanning 6 distinct V_4 cosets (6 * 3 = 18 > 16 slots!).
        // Feed 1 repair from each of the 6 cosets (6 < 18 -> overflows all 16 LRU slots, evicting coset 0!),
        // then revisit coset 0 (rep[1..12], bringing total to 18 -> re-populates evicted coset 0 & solves all 18!).
        constexpr uint32_t kLruTotal = 790u;
        constexpr uint32_t kLruTailBegin = 768u;
        constexpr uint32_t kLruTailErased = 18u;
        std::vector<uint8_t> truth(static_cast<size_t>(kLruTotal) * S);
        CleanRecoverCtx rec_ctx{seq_base, S, &truth, kLruTotal, 0u};
        FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
                   Status::Ok);

        for (uint32_t i = 0u; i < kLruTotal; ++i) {
            uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(
                row, S, data_seed ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ull));
            const uint64_t seq = seq_base + i;
            FUZZ_CHECK(enc.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
            const bool is_erased = (i >= kLruTailBegin && i < kLruTailBegin + kLruTailErased);
            if (!is_erased) {
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
        }
        FUZZ_CHECK(enc.committed_chunk_count() >= 3u);

        constexpr uint32_t kSixCosets = 96u;  // 6 cosets x 16 lanes each
        std::vector<uint8_t> rbuf(kSixCosets * wire_bytes, 0xCCu);
        std::vector<uint8_t*> rptrs(kSixCosets);
        std::vector<RepairHeader> rhdrs(kSixCosets);
        for (uint32_t i = 0u; i < kSixCosets; ++i) {
            rptrs[i] = rbuf.data() + static_cast<size_t>(i) * wire_bytes;
        }
        FUZZ_CHECK(enc.emit_repair_batch(kSixCosets, rptrs.data(), rhdrs.data(), enc_scr, pfor) ==
                   Status::Ok);

        // Phase 1: 1 repair per coset across 6 cosets -> 6 * 3 = 18 > 16 cache slots -> evicts coset 0!
        for (uint32_t c = 0u; c < 6u; ++c) {
            const uint32_t ri = c * 16u;
            FUZZ_CHECK(dec.add_repair_packet(
                           rhdrs[ri], ConstByteSpan{rptrs[ri], wire_bytes}, dec_scr, pfor) ==
                       Status::Ok);
        }
        FUZZ_CHECK(dec.unresolved_erasure_count() == kLruTailErased);

        // Phase 2: Revisit evicted coset 0 (lanes 1..12 -> total 18 repairs) -> solves all 18 bit-exact!
        for (uint32_t lane = 1u; lane <= 12u; ++lane) {
            FUZZ_CHECK(dec.add_repair_packet(
                           rhdrs[lane], ConstByteSpan{rptrs[lane], wire_bytes}, dec_scr, pfor) ==
                       Status::Ok);
        }
        FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
        FUZZ_CHECK(rec_ctx.cb_count == kLruTailErased);
        std::vector<uint8_t> cbuf(S, 0x33u);
        for (uint32_t i = kLruTailBegin; i < kLruTailBegin + kLruTailErased; ++i) {
            FUZZ_CHECK(dec.has_source_packet(seq_base + i));
            FUZZ_CHECK(dec.copy_source_packet(seq_base + i, ByteSpan{cbuf.data(), cbuf.size()}) ==
                       Status::Ok);
            FUZZ_CHECK(std::memcmp(cbuf.data(), truth.data() + static_cast<size_t>(i) * S, S) == 0);
        }
        uint64_t rseq = 0u;
        uint32_t popped_n = 0u;
        while (dec.pop_recovered(&rseq, cbuf.data())) {
            FUZZ_CHECK(rseq >= seq_base && (rseq - seq_base) < kLruTotal);
            FUZZ_CHECK(std::memcmp(cbuf.data(), truth.data() + static_cast<size_t>(rseq - seq_base) * S, S) == 0);
            ++popped_n;
        }
        FUZZ_CHECK(popped_n == kLruTailErased);
        return;
    }

    // Sub-mode 2: Standard full 256-source chunk Stage 1 (intact) & Stage 2 (damaged) exact Cauchy recovery!
    const uint32_t n_total = fdp.ConsumeIntegralInRange<uint32_t>(256u, 276u);
    std::vector<uint8_t> truth(static_cast<size_t>(n_total) * S);
    CleanRecoverCtx rec_ctx{seq_base, S, &truth, n_total, 0u};
    FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
               Status::Ok);
    const uint32_t e_count = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    std::vector<uint8_t> erased(n_total, 0u);
    uint32_t erased_actual = 0u;
    const bool intact_chunk_mode = (n_total > 256u) && fdp.ConsumeBool();
    for (uint32_t i = 0u; i < e_count; ++i) {
        // When !intact_chunk_mode (damaged chunk 0), guarantee the first erasure lands inside [0, 255]!
        uint32_t idx = intact_chunk_mode
                           ? fdp.ConsumeIntegralInRange<uint32_t>(256u, n_total - 1u)
                           : ((i == 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(0u, 255u)
                                        : fdp.ConsumeIntegralInRange<uint32_t>(0u, n_total - 1u));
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

    FUZZ_CHECK(enc.committed_chunk_count() >= 1u);
    FUZZ_CHECK(enc.committed_end() - enc.committed_begin() >= kStreamMaxChunkSize);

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

// ----------------------------------------------------------------------------
// Track D: Wave B-2B 2-Window Staggered Hankel 3b+ (E >= 16) & Clean 3..5-Window
//          PersistentRref Staircases + Delayed-Source Step-1b Invalidations
// ----------------------------------------------------------------------------
void fuzz_hankel_and_persistent_rref(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    StreamConfig cfg{};
    cfg.window_size = fdp.ConsumeIntegralInRange<uint32_t>(32u, 256u);
    cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(1u, 64u);
    cfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
    cfg.chunk_schedule =
        fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
    static constexpr uint32_t kChunks[] = {16u, 32u, 64u, 128u};
    cfg.max_chunk_size = fdp.PickValueInArray(kChunks);
    cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
    cfg.decoder_history_windows = 2u;
    cfg.decoder_max_active_repairs = 0u;

    const size_t S = cfg.packet_bytes;
    const size_t wire_bytes = stream_repair_wire_bytes(S, cfg.parity_field);
    const uint64_t seq_base = fdp.ConsumeBool() ? 32752ull : pick_seq_base(fdp);
    const uint64_t safe_base =
        (seq_base <= kStreamMaxSequence - 256ull) ? seq_base : 0ull;
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    SyncParallelCtx pctx{num_threads, fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                           : ParallelForFn{};

    std::vector<uint8_t> dec_arena(StreamDecoder::required_workspace_bytes(cfg) + 64u, 0xCCu);
    Workspace enc_ws(StreamEncoder::required_workspace_bytes(cfg));
    Workspace enc_scr(StreamEncoder::required_scratch_bytes(cfg));
    Workspace dec_ws = Workspace::from_external(dec_arena.data(), dec_arena.size());
    Workspace dec_scr(StreamDecoder::required_scratch_bytes(cfg));

    StreamEncoder enc;
    StreamDecoder dec;
    FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);

    if (fdp.ConsumeBool()) {
        // (1) Exact 2-Window Staggered Staircase Hankel 3b+ (E in [16, 36] >= kTwoWindowHankelMinE)!
        const uint32_t e1 = fdp.ConsumeIntegralInRange<uint32_t>(8u, 18u);
        const uint32_t e2 = fdp.ConsumeIntegralInRange<uint32_t>(8u, 18u);
        const uint32_t E = e1 + e2;  // Strictly in [16, 36]!
        const uint32_t pre = fdp.ConsumeIntegralInRange<uint32_t>(1u, 8u);
        const uint32_t mid_ok = fdp.ConsumeIntegralInRange<uint32_t>(1u, 8u);
        const uint32_t post = fdp.ConsumeIntegralInRange<uint32_t>(1u, 8u);
        const uint32_t total = pre + e1 + mid_ok + e2 + post;
        if (total > cfg.window_size) {
            cfg.window_size = std::min<uint32_t>(total, 256u);
            enc_ws.reset();
            FUZZ_CHECK(enc_ws.ensure(StreamEncoder::required_workspace_bytes(cfg)));
            FUZZ_CHECK(enc_scr.ensure(StreamEncoder::required_scratch_bytes(cfg)));
            FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);
            dec_arena.assign(StreamDecoder::required_workspace_bytes(cfg) + 64u, 0xCCu);
            dec_ws = Workspace::from_external(dec_arena.data(), dec_arena.size());
            FUZZ_CHECK(dec_scr.ensure(StreamDecoder::required_scratch_bytes(cfg)));
        }

        std::vector<uint8_t> truth(static_cast<size_t>(total) * S);
        CleanRecoverCtx rec_ctx{safe_base, S, &truth, total, 0u};
        FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
                   Status::Ok);

        std::vector<uint8_t> erased(total, 0u);
        for (uint32_t i = 0u; i < e1; ++i) {
            erased[pre + i] = 1u;
        }
        for (uint32_t i = 0u; i < e2; ++i) {
            erased[pre + e1 + mid_ok + i] = 1u;
        }

        const uint32_t w1_end = pre + e1 + mid_ok;
        for (uint32_t i = 0u; i < w1_end; ++i) {
            uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            FUZZ_CHECK(enc.add_source_packet(safe_base + i, ConstByteSpan{row, S}) == Status::Ok);
            if (!erased[i]) {
                FUZZ_CHECK(dec.add_source_packet(safe_base + i, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
        }

        // Emit r1 < e1 repairs on Window 1 (leaves Window 1 underdetermined -> queues into Stage 3).
        const uint32_t r1 = fdp.ConsumeIntegralInRange<uint32_t>(1u, e1 - 1u);
        std::vector<uint8_t> w1_buf(static_cast<size_t>(r1) * wire_bytes, 0xAAu);
        std::vector<uint8_t*> w1_ptrs(r1);
        std::vector<RepairHeader> w1_hdrs(r1);
        for (uint32_t i = 0u; i < r1; ++i) {
            w1_ptrs[i] = w1_buf.data() + static_cast<size_t>(i) * wire_bytes;
        }
        FUZZ_CHECK(enc.emit_repair_batch(r1, w1_ptrs.data(), w1_hdrs.data(), enc_scr, pfor) == Status::Ok);

        // P1-10a: Guaranteed full-rank staggered 2-window Hankel 3b+ (adv in [1, r1], r1 < e1, r2 >= E - r1)
        // vs optional rank-deficient advance (adv in [r1 + 1, e1 - 1])!
        const bool guaranteed_full_rank = fdp.ConsumeBool();
        uint32_t chosen_adv = 0u;
        if (guaranteed_full_rank) {
            // Half the time use adv == r1 (strictly block upper-triangular Cauchy MDS -> ALWAYS non-singular!);
            // half the time use coupled 1 <= adv < r1 (Hall-full-rank, ~1/65536 GF16 accidental singularity
            // handled via singular_holds > 0 assertion + square-Cauchy W2 completion!).
            chosen_adv = fdp.ConsumeBool()
                             ? r1
                             : fdp.ConsumeIntegralInRange<uint32_t>(1u, r1);
            FUZZ_CHECK(enc.advance_window(safe_base + pre + chosen_adv) == Status::Ok);
        } else if (fdp.ConsumeBool() && r1 + 1u < e1) {
            chosen_adv = fdp.ConsumeIntegralInRange<uint32_t>(r1 + 1u, e1 - 1u);
            FUZZ_CHECK(enc.advance_window(safe_base + pre + chosen_adv) == Status::Ok);
        }

        for (uint32_t i = w1_end; i < total; ++i) {
            uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            FUZZ_CHECK(enc.add_source_packet(safe_base + i, ConstByteSpan{row, S}) == Status::Ok);
            if (!erased[i]) {
                FUZZ_CHECK(dec.add_source_packet(safe_base + i, ConstByteSpan{row, S}, dec_scr, pfor) ==
                           Status::Ok);
            }
        }

        // Emit r2 repairs on Window 2 (bringing total equations >= E to trigger Hankel 3b+ solve!).
        const uint32_t r2 = (E - r1) + fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u);
        std::vector<uint8_t> w2_buf(static_cast<size_t>(r2) * wire_bytes, 0xBBu);
        std::vector<uint8_t*> w2_ptrs(r2);
        std::vector<RepairHeader> w2_hdrs(r2);
        for (uint32_t i = 0u; i < r2; ++i) {
            w2_ptrs[i] = w2_buf.data() + static_cast<size_t>(i) * wire_bytes;
        }
        FUZZ_CHECK(enc.emit_repair_batch(r2, w2_ptrs.data(), w2_hdrs.data(), enc_scr, pfor) == Status::Ok);

        for (uint32_t i = 0u; i < r1; ++i) {
            FUZZ_CHECK(dec.add_repair_packet(w1_hdrs[i], ConstByteSpan{w1_ptrs[i], wire_bytes}, dec_scr, pfor) ==
                       Status::Ok);
        }
        for (uint32_t i = 0u; i < r2; ++i) {
            FUZZ_CHECK(dec.add_repair_packet(w2_hdrs[i], ConstByteSpan{w2_ptrs[i], wire_bytes}, dec_scr, pfor) ==
                       Status::Ok);
        }

        if (guaranteed_full_rank) {
            if (chosen_adv == r1) {
                // Strictly block upper-triangular Cauchy MDS: unconditionally resolves EVERY erasure
                // with zero extra rescue repairs! (Note: under 1-by-1 arrival at m < E, a genuine
                // early singleton recovery can legitimately solve one unknown early and retire the
                // consumed linear combination on the next pass, incrementing singular_holds while
                // still guaranteeing unresolved_erasure_count() == 0u on the E-th repair.)
                FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
            } else if (dec.unresolved_erasure_count() > 0u) {
                // Coupled staggered Hankel (adv < r1) hit a rare GF(2^16)/GF(2^32) determinant zero:
                // forbid silent stalls (MUST have recorded singular_holds > 0!), then supply up to
                // (e1 - chosen_adv) extra Window-2 repairs (making Window 2 square Cauchy MDS ->
                // unconditionally resolves Window 2, then Window 1!).
                FUZZ_CHECK(dec.stats().singular_holds > 0u);
                std::vector<uint8_t> extra_rep(wire_bytes, 0xCCu);
                const uint32_t extra_max = e1 - chosen_adv;
                for (uint32_t ex = 0u; ex < extra_max && dec.unresolved_erasure_count() > 0u; ++ex) {
                    RepairHeader eh{};
                    FUZZ_CHECK(enc.emit_repair(ByteSpan{extra_rep.data(), wire_bytes}, eh, enc_scr, pfor) ==
                               Status::Ok);
                    FUZZ_CHECK(dec.add_repair_packet(
                                   eh, ConstByteSpan{extra_rep.data(), wire_bytes}, dec_scr, pfor) ==
                               Status::Ok);
                }
            }
        }

        uint64_t rseq = 0u;
        uint32_t popped = 0u;
        std::vector<uint8_t> pop_buf(S, 0u);
        while (dec.pop_recovered(&rseq, pop_buf.data())) {
            FUZZ_CHECK(rseq >= safe_base && (rseq - safe_base) < total);
            FUZZ_CHECK(std::memcmp(pop_buf.data(), truth.data() + static_cast<size_t>(rseq - safe_base) * S, S) == 0);
            ++popped;
        }
        if (guaranteed_full_rank) {
            // Non-vacuous oracle: MUST recover EVERY erased sequence bit-exact (zero silent stalls!).
            FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
            FUZZ_CHECK(rec_ctx.cb_count == E);
            FUZZ_CHECK(popped == E);
            std::vector<uint8_t> cbuf(S, 0x33u);
            for (uint32_t i = 0u; i < total; ++i) {
                if (erased[i]) {
                    FUZZ_CHECK(dec.has_source_packet(safe_base + i));
                    FUZZ_CHECK(dec.copy_source_packet(safe_base + i, ByteSpan{cbuf.data(), cbuf.size()}) ==
                               Status::Ok);
                    FUZZ_CHECK(std::memcmp(cbuf.data(), truth.data() + static_cast<size_t>(i) * S, S) == 0);
                }
            }
        } else if (dec.unresolved_erasure_count() == 0u) {
            FUZZ_CHECK(rec_ctx.cb_count == E && popped == E);
        }
    } else {
        // (2) P1-10b: Clean 3..5-Window PersistentRref Staircase + Delayed-Source Step-1b Invalidations!
        // Half the time run a Hall-full-rank staggered multi-window staircase (asserting
        // singular_holds > 0 + square-Cauchy final-window rescue on rare GF16 algebraic singularity,
        // and UNCONDITIONAL 100% bit-exact recovery — zero silent stalls!);
        // half the time run arbitrary randomized staircases!
        if (fdp.ConsumeBool()) {
            const uint32_t stages = fdp.ConsumeIntegralInRange<uint32_t>(3u, 5u);
            const uint32_t step = fdp.ConsumeIntegralInRange<uint32_t>(5u, 8u);
            const uint32_t total = stages * step;
            std::vector<uint8_t> truth(static_cast<size_t>(total) * S);
            CleanRecoverCtx rec_ctx{safe_base, S, &truth, total, 0u};
            FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
                       Status::Ok);

            std::vector<uint8_t> erased(total, 0u);
            const uint32_t delayed_idx = step + 1u;  // Delivered after opening 3rd window -> Step-1b!
            std::vector<uint8_t> rbuf(wire_bytes, 0xAAu);
            uint32_t cum_repairs = 0u;
            uint32_t cum_repairs_before_final = 0u;
            uint32_t expected_recovered = 0u;

            for (uint32_t stg = 0u; stg < stages; ++stg) {
                // Strictly advance win_start across stages 1..stages-1 by 1 erased packet per stage
                // (prefix dropped <= stg <= cum_repairs -> Hall prefix & suffix conditions hold strictly!).
                if (stg >= 1u) {
                    FUZZ_CHECK(enc.advance_window(safe_base + stg + 1u) == Status::Ok);
                }
                for (uint32_t j = 0u; j < step; ++j) {
                    const uint32_t idx = stg * step + j;
                    uint8_t* row = truth.data() + static_cast<size_t>(idx) * S;
                    fill_deterministic_packet(
                        row, S, seed ^ (static_cast<uint64_t>(idx) * 0xD1B54A32D192ED03ull));
                    FUZZ_CHECK(enc.add_source_packet(safe_base + idx, ConstByteSpan{row, S}) == Status::Ok);
                    if (j == 0u) {
                        // Stage anchor delivered immediately.
                        FUZZ_CHECK(dec.add_source_packet(safe_base + idx, ConstByteSpan{row, S}, dec_scr, pfor) ==
                                   Status::Ok);
                    } else if (idx != delayed_idx) {
                        erased[idx] = 1u;
                        ++expected_recovered;
                    }
                }

                uint32_t nrep = 0u;
                if (stg == 0u) {
                    nrep = (step - 1u) - 1u;  // e_0 - 1 (underdetermined -> enters PersistentRref!)
                } else if (stg == 1u) {
                    nrep = (step - 1u) - 2u;  // Leaves stage 1 underdetermined even after delayed_idx arrives!
                } else if (stg + 1u < stages) {
                    nrep = (step - 1u) - 1u;  // Keeps all intermediate stages coupled in PersistentRref!
                } else {
                    // Final stage supplies exact remaining repairs to reach Hall-full-rank == expected_recovered!
                    cum_repairs_before_final = cum_repairs;
                    FUZZ_CHECK(expected_recovered >= cum_repairs);
                    nrep = expected_recovered - cum_repairs;
                }
                for (uint32_t r = 0u; r < nrep; ++r) {
                    RepairHeader rh{};
                    FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire_bytes}, rh, enc_scr, pfor) ==
                               Status::Ok);
                    FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rbuf.data(), wire_bytes}, dec_scr, pfor) ==
                               Status::Ok);
                    ++cum_repairs;
                    // Deliver delayed_idx right after the 1st repair of Stage 2 so ALL 3 staggered
                    // windows are already active inside PersistentRref when Step-1b elimination runs!
                    if (stg == 2u && r == 0u) {
                        FUZZ_CHECK(!dec.has_source_packet(safe_base + delayed_idx));
                        FUZZ_CHECK(dec.add_source_packet(
                                       safe_base + delayed_idx,
                                       ConstByteSpan{truth.data() + static_cast<size_t>(delayed_idx) * S, S},
                                       dec_scr,
                                       pfor) == Status::Ok);
                    }
                }
            }

            // P1-10b: If the coupled multi-window Cauchy matrix hit a rare GF16/GF32 determinant zero,
            // forbid silent stalls (MUST have recorded singular_holds > 0!), then add up to
            // cum_repairs_before_final extra final-stage repairs so the final window alone reaches
            // square Cauchy MDS and peels strictly backward (stages-1 -> ... -> 0) unconditionally!
            if (dec.unresolved_erasure_count() > 0u) {
                FUZZ_CHECK(dec.stats().singular_holds > 0u);
                for (uint32_t ex = 0u;
                     ex < cum_repairs_before_final && dec.unresolved_erasure_count() > 0u;
                     ++ex) {
                    RepairHeader rh{};
                    FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire_bytes}, rh, enc_scr, pfor) ==
                               Status::Ok);
                    FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rbuf.data(), wire_bytes}, dec_scr, pfor) ==
                               Status::Ok);
                }
            }

            // Non-vacuous oracle: EVERY single erased sequence MUST be recovered bit-exact!
            FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
            FUZZ_CHECK(rec_ctx.cb_count == expected_recovered);
            uint64_t rseq = 0u;
            uint32_t popped = 0u;
            std::vector<uint8_t> pop_buf(S, 0u);
            while (dec.pop_recovered(&rseq, pop_buf.data())) {
                FUZZ_CHECK(rseq >= safe_base && (rseq - safe_base) < total);
                const size_t rel = static_cast<size_t>(rseq - safe_base);
                FUZZ_CHECK(erased[rel] == 1u);
                FUZZ_CHECK(std::memcmp(pop_buf.data(), truth.data() + rel * S, S) == 0);
                ++popped;
            }
            FUZZ_CHECK(popped == expected_recovered);
            std::vector<uint8_t> cbuf(S, 0x33u);
            for (uint32_t i = 0u; i < total; ++i) {
                if (erased[i]) {
                    FUZZ_CHECK(dec.has_source_packet(safe_base + i));
                    FUZZ_CHECK(dec.copy_source_packet(safe_base + i, ByteSpan{cbuf.data(), cbuf.size()}) ==
                               Status::Ok);
                    FUZZ_CHECK(std::memcmp(cbuf.data(), truth.data() + static_cast<size_t>(i) * S, S) == 0);
                }
            }
        } else {
            const uint32_t stages = fdp.ConsumeIntegralInRange<uint32_t>(3u, 5u);
            const uint32_t step = fdp.ConsumeIntegralInRange<uint32_t>(4u, 10u);
            const uint32_t total = stages * step;
            std::vector<uint8_t> truth(static_cast<size_t>(total) * S);
            CleanRecoverCtx rec_ctx{safe_base, S, &truth, total, 0u};
            FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
                       Status::Ok);

            std::vector<uint32_t> delayed_src;
            std::vector<uint8_t> rbuf(wire_bytes, 0xAAu);

            for (uint32_t stg = 0u; stg < stages; ++stg) {
                if (stg > 0u && fdp.ConsumeBool()) {
                    FUZZ_CHECK(enc.advance_window(safe_base + (stg - 1u) * step + 1u) == Status::Ok);
                }
                for (uint32_t j = 0u; j < step; ++j) {
                    const uint32_t idx = stg * step + j;
                    uint8_t* row = truth.data() + static_cast<size_t>(idx) * S;
                    fill_deterministic_packet(
                        row, S, seed ^ (static_cast<uint64_t>(idx) * 0xD1B54A32D192ED03ull));
                    FUZZ_CHECK(enc.add_source_packet(safe_base + idx, ConstByteSpan{row, S}) == Status::Ok);
                    const uint8_t dmode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
                    if (dmode == 0u) {
                        FUZZ_CHECK(dec.add_source_packet(safe_base + idx, ConstByteSpan{row, S}, dec_scr, pfor) ==
                                   Status::Ok);
                    } else if (dmode == 1u) {
                        delayed_src.push_back(idx);
                    }
                }
                const uint32_t nrep = fdp.ConsumeIntegralInRange<uint32_t>(1u, step);
                for (uint32_t r = 0u; r < nrep; ++r) {
                    RepairHeader rh{};
                    FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire_bytes}, rh, enc_scr, pfor) ==
                               Status::Ok);
                    // Randomized staircase emits <= 5 * 10 = 50 repairs (<< 256 auto-cap) -> strict Ok!
                    FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rbuf.data(), wire_bytes}, dec_scr, pfor) ==
                               Status::Ok);
                }
                if (!delayed_src.empty() && fdp.ConsumeBool()) {
                    const uint32_t di = delayed_src.back();
                    delayed_src.pop_back();
                    FUZZ_CHECK(dec.add_source_packet(
                                   safe_base + di,
                                   ConstByteSpan{truth.data() + static_cast<size_t>(di) * S, S},
                                   dec_scr,
                                   pfor) == Status::Ok);
                }
            }
            for (uint32_t di : delayed_src) {
                FUZZ_CHECK(dec.add_source_packet(
                               safe_base + di,
                               ConstByteSpan{truth.data() + static_cast<size_t>(di) * S, S},
                               dec_scr,
                               pfor) == Status::Ok);
            }
            uint64_t rseq = 0u;
            std::vector<uint8_t> pop_buf(S, 0u);
            while (dec.pop_recovered(&rseq, pop_buf.data())) {
                FUZZ_CHECK(rseq >= safe_base && (rseq - safe_base) < total);
                FUZZ_CHECK(std::memcmp(pop_buf.data(), truth.data() + static_cast<size_t>(rseq - safe_base) * S, S) == 0);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Track E: Wave C-2.5 Mode 2 Fastpaths & Invariants (W-3, W-5 E1, W-4 A1_fast_GO)
// ----------------------------------------------------------------------------
void fuzz_wave_c25_mode2_paths(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();

    if (sub == 0u) {
        // E0 (W-3): W3-ZM cur_log=4 (1T) <-> log_size (4T) parity on GF16/GF32,
        // Flat256/DyadicRamp, near-kStreamMaxSequence, cross-coset emit_repair_batch (>16).
        StreamConfig cfg{};
        cfg.window_size = fdp.ConsumeBool() ? 256u : 512u;
        static constexpr size_t kW3Sizes[] = {129u, 131u, 191u, 192u, 255u, 256u, 384u, 512u, 1408u, 2048u};
        cfg.packet_bytes = fdp.PickValueInArray(kW3Sizes);
        if (cfg.window_size == 512u && cfg.packet_bytes > 512u) {
            cfg.packet_bytes = 256u;  // Keep exec/s brisk on W=512.
        }
        cfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        cfg.chunk_schedule =
            fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
        cfg.max_chunk_size = 256u;
        cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
        cfg.decoder_history_windows = 2u;
        cfg.decoder_max_active_repairs = 0u;

        const size_t S = cfg.packet_bytes;
        const size_t wire_bytes = stream_repair_wire_bytes(S, cfg.parity_field);
        const uint32_t extra = fdp.ConsumeIntegralInRange<uint32_t>(32u, 96u);
        const uint32_t total = cfg.window_size + extra;

        static constexpr uint64_t kW3Bases[] = {
            0ull,
            17ull,
            32752ull,
            (uint64_t{1u} << 32u) - 32ull,
            kStreamMaxSequence - 650ull,
        };
        uint64_t seq_base = fdp.PickValueInArray(kW3Bases);
        if (seq_base > kStreamMaxSequence - static_cast<uint64_t>(total)) {
            seq_base = kStreamMaxSequence - static_cast<uint64_t>(total);
        }

        const size_t enc_ws_req = StreamEncoder::required_workspace_bytes(cfg);
        const size_t enc_scr_req = StreamEncoder::required_scratch_bytes(cfg);
        const size_t dec_ws_req = StreamDecoder::required_workspace_bytes(cfg);
        const size_t dec_scr_req = StreamDecoder::required_scratch_bytes(cfg);
        FUZZ_CHECK(enc_ws_req > 0u && enc_scr_req > 0u && dec_ws_req > 0u && dec_scr_req > 0u);

        Workspace ws_mix(enc_ws_req);
        Workspace scr_mix(enc_scr_req);
        Workspace ws_ref(enc_ws_req);
        Workspace scr_ref(enc_scr_req);
        Workspace dec_ws(dec_ws_req);
        Workspace dec_scr(dec_scr_req);

        StreamEncoder enc_mix;
        StreamEncoder enc_ref;
        StreamDecoder dec;
        std::vector<uint8_t> truth(static_cast<size_t>(total) * S);
        CleanRecoverCtx rec_ctx{seq_base, S, &truth, total, 0u};

        FUZZ_CHECK(enc_mix.reset(cfg, ws_mix) == Status::Ok);
        FUZZ_CHECK(enc_ref.reset(cfg, ws_ref) == Status::Ok);
        FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
                   Status::Ok);

        SyncParallelCtx pctx4{4u, fdp.ConsumeBool()};
        const ParallelForFn pfor4{&sync_parallel_dispatch, &pctx4, 4u};

        // Pick 2 distinct erased indices inside the final active window for bit-exact check.
        const uint32_t erase_a = total - 1u - fdp.ConsumeIntegralInRange<uint32_t>(0u, 31u);
        const uint32_t erase_b = total - 33u - fdp.ConsumeIntegralInRange<uint32_t>(0u, 31u);

        std::vector<uint8_t> mix_buf;
        std::vector<uint8_t> ref_buf;
        std::vector<uint8_t*> mix_ptrs;
        std::vector<uint8_t*> ref_ptrs;
        std::vector<RepairHeader> mix_hdrs;
        std::vector<RepairHeader> ref_hdrs;

        auto emit_and_verify_batch = [&](uint32_t count, bool use_4t, bool feed_dec) noexcept {
            mix_buf.assign(static_cast<size_t>(count) * wire_bytes, 0xAAu);
            ref_buf.assign(static_cast<size_t>(count) * wire_bytes, 0x55u);
            mix_ptrs.resize(count);
            ref_ptrs.resize(count);
            mix_hdrs.assign(count, RepairHeader{});
            ref_hdrs.assign(count, RepairHeader{});
            for (uint32_t k = 0u; k < count; ++k) {
                mix_ptrs[k] = mix_buf.data() + static_cast<size_t>(k) * wire_bytes;
                ref_ptrs[k] = ref_buf.data() + static_cast<size_t>(k) * wire_bytes;
            }
            const ParallelForFn pf = use_4t ? pfor4 : ParallelForFn{};
            FUZZ_CHECK(enc_mix.emit_repair_batch(count, mix_ptrs.data(), mix_hdrs.data(), scr_mix, pf) ==
                       Status::Ok);
            FUZZ_CHECK(enc_ref.emit_repair_batch(
                           count, ref_ptrs.data(), ref_hdrs.data(), scr_ref, ParallelForFn{}) ==
                       Status::Ok);
            FUZZ_CHECK(enc_mix.next_repair_seq() == enc_ref.next_repair_seq());
            FUZZ_CHECK(std::memcmp(mix_buf.data(), ref_buf.data(), mix_buf.size()) == 0);
            for (uint32_t k = 0u; k < count; ++k) {
                FUZZ_CHECK(mix_hdrs[k].win_start == ref_hdrs[k].win_start &&
                           mix_hdrs[k].win_end_exclusive == ref_hdrs[k].win_end_exclusive &&
                           mix_hdrs[k].repair_seq == ref_hdrs[k].repair_seq &&
                           mix_hdrs[k].repair_coord == ref_hdrs[k].repair_coord &&
                           mix_hdrs[k].flags == ref_hdrs[k].flags &&
                           mix_hdrs[k].reserved == ref_hdrs[k].reserved);
            }
            if (feed_dec) {
                // Feed 6 repairs covering ALL 6 wire_modes 0..5 (including F1 [4] & F2 [5] on
                // long W = 512 GF16 windows so F1 M2-Var fallback & F2 6B 1000xxxx run E2E!).
                const uint32_t feed_n = std::min<uint32_t>(count, 6u);
                for (uint32_t k = 0u; k < feed_n; ++k) {
                    const uint8_t wm = static_cast<uint8_t>(k % 6u);
                    if (wm == 4u && cfg.parity_field == StreamParityField::GF16 &&
                        (mix_hdrs[k].win_end_exclusive - mix_hdrs[k].win_start) > 256u) {
                        std::array<uint8_t, StreamShortFrame::kMaxBytes> fb{};
                        size_t fw = 0u;
                        FUZZ_CHECK(StreamShortFrame::serialize_repair(
                                       mix_hdrs[k], ByteSpan{fb.data(), fb.size()}, fw) == Status::Ok);
                        FUZZ_CHECK(fb[0] <= 0xC0u);  // Must use canonical M2-Var fallback for W > 256!
                    } else if (wm == 5u && cfg.parity_field == StreamParityField::GF16 &&
                               (mix_hdrs[k].win_end_exclusive - mix_hdrs[k].win_start) > 256u) {
                        std::array<uint8_t, StreamRelativeFrame::kMaxBytes> fb{};
                        size_t fw = 0u;
                        FUZZ_CHECK(StreamRelativeFrame::serialize_repair(
                                       mix_hdrs[k], ByteSpan{fb.data(), fb.size()}, fw) == Status::Ok);
                        FUZZ_CHECK(fw == StreamRelativeFrame::kFullGf16Bytes &&
                                   (fb[0] & 0xF0u) == 0x80u);  // Must use 6 B 1000xxxx full GF16!
                    }
                    const RepairHeader rx = roundtrip_repair_header(mix_hdrs[k], wm, fdp);
                    FUZZ_CHECK(dec.add_repair_packet(
                                   rx, ConstByteSpan{mix_ptrs[k], wire_bytes}, dec_scr, pf) ==
                               Status::Ok);
                }
            }
        };

        bool toggle_4t = fdp.ConsumeBool();
        for (uint32_t i = 0u; i < total; ++i) {
            uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(
                row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            const uint64_t seq = seq_base + i;
            FUZZ_CHECK(enc_mix.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
            FUZZ_CHECK(enc_ref.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
            if (i != erase_a && i != erase_b) {
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr,
                                                 toggle_4t ? pfor4 : ParallelForFn{}) == Status::Ok);
            }
            // Emit cross-coset batches (>16) across chunk commits, evictions, and mixed 1T<->4T transitions!
            if (i == 260u || i == cfg.window_size + 8u || i == total - 1u) {
                const uint32_t bn = fdp.ConsumeIntegralInRange<uint32_t>(17u, 36u);
                emit_and_verify_batch(bn, toggle_4t, /*feed_dec=*/(i == total - 1u));
                toggle_4t = !toggle_4t;
                // Optional early advance_window between checkpoints to stress pending_front + evict_entries!
                if (i < total - 1u && fdp.ConsumeBool()) {
                    const uint64_t adv = enc_mix.window_start() + 19u;
                    FUZZ_CHECK(enc_mix.advance_window(adv) == Status::Ok);
                    FUZZ_CHECK(enc_ref.advance_window(adv) == Status::Ok);
                }
            }
        }
        // Final toggle pass (1T <-> 4T flip on identical final window) + guaranteed 2-erasure recovery check.
        emit_and_verify_batch(fdp.ConsumeIntegralInRange<uint32_t>(17u, 24u), toggle_4t, /*feed_dec=*/false);
        FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
        FUZZ_CHECK(dec.has_source_packet(seq_base + erase_a));
        FUZZ_CHECK(dec.has_source_packet(seq_base + erase_b));
        uint64_t rseq = 0u;
        std::vector<uint8_t> pop_buf(S, 0u);
        uint32_t popped = 0u;
        while (dec.pop_recovered(&rseq, pop_buf.data())) {
            FUZZ_CHECK(rseq == seq_base + erase_a || rseq == seq_base + erase_b);
            const size_t rel = static_cast<size_t>(rseq - seq_base);
            FUZZ_CHECK(std::memcmp(pop_buf.data(), truth.data() + rel * S, S) == 0);
            ++popped;
        }
        FUZZ_CHECK(popped == 2u);
        FUZZ_CHECK(rec_ctx.cb_count == 2u);
        return;
    }

    if (sub == 1u) {
        // E1 (W-5 E1): Tiny Direct Cauchy (W <= 128 && S <= 128) — exact-fit vs 1B-short atomic
        // scratch preflight (0 HWM mutation on strictly 64B-aligned external buffer + nonzero prefix),
        // multi-chunk batches (1..13 across kTinyBatchRows=4), and bit-exact parity vs W=256 ref!
        static constexpr uint32_t kTinyW[] = {16u, 17u, 32u, 63u, 64u, 96u, 127u, 128u};
        static constexpr size_t kTinyS[] = {1u, 2u, 3u, 7u, 15u, 16u, 31u, 32u, 63u, 64u, 95u, 127u, 128u};
        static constexpr uint32_t kChunks[] = {16u, 32u, 64u, 128u, 256u};

        StreamConfig cfg_tiny{};
        cfg_tiny.window_size = fdp.PickValueInArray(kTinyW);
        cfg_tiny.packet_bytes = fdp.PickValueInArray(kTinyS);
        cfg_tiny.parity_field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        cfg_tiny.chunk_schedule =
            fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
        cfg_tiny.max_chunk_size = fdp.PickValueInArray(kChunks);
        cfg_tiny.key_seed = fdp.ConsumeIntegral<uint32_t>();
        cfg_tiny.decoder_history_windows = 2u;
        cfg_tiny.decoder_max_active_repairs = 0u;

        StreamConfig cfg_ref = cfg_tiny;
        cfg_ref.window_size = 256u;  // Strictly non-tiny (> 128)!

        const size_t S = cfg_tiny.packet_bytes;
        const size_t wire_bytes = stream_repair_wire_bytes(S, cfg_tiny.parity_field);
        const uint32_t total =
            fdp.ConsumeIntegralInRange<uint32_t>(2u, cfg_tiny.window_size + 40u);
        uint64_t seq_base = pick_seq_base(fdp);
        if (seq_base > kStreamMaxSequence - static_cast<uint64_t>(total)) {
            seq_base = kStreamMaxSequence - static_cast<uint64_t>(total);
        }

        const size_t tiny_ws_req = StreamEncoder::required_workspace_bytes(cfg_tiny);
        const size_t tiny_scr_req = StreamEncoder::required_scratch_bytes(cfg_tiny);
        const size_t ref_ws_req = StreamEncoder::required_workspace_bytes(cfg_ref);
        const size_t ref_scr_req = StreamEncoder::required_scratch_bytes(cfg_ref);
        const size_t dec_ws_req = StreamDecoder::required_workspace_bytes(cfg_tiny);
        const size_t dec_scr_req = StreamDecoder::required_scratch_bytes(cfg_tiny);
        FUZZ_CHECK(tiny_ws_req > 0u && tiny_scr_req > 64u && ref_ws_req > 0u && ref_scr_req > 0u);

        Workspace tiny_ws(tiny_ws_req);
        Workspace ref_ws(ref_ws_req);
        Workspace ref_scr(ref_scr_req);
        Workspace dec_ws(dec_ws_req);
        Workspace dec_scr(dec_scr_req);

        StreamEncoder enc_tiny;
        StreamEncoder enc_ref;
        StreamDecoder dec;
        std::vector<uint8_t> truth(static_cast<size_t>(total) * S);
        CleanRecoverCtx rec_ctx{seq_base, S, &truth, total, 0u};

        FUZZ_CHECK(enc_tiny.reset(cfg_tiny, tiny_ws) == Status::Ok);
        FUZZ_CHECK(enc_ref.reset(cfg_ref, ref_ws) == Status::Ok);
        FUZZ_CHECK(dec.reset(cfg_tiny, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
                   Status::Ok);

        const uint32_t active_lo_idx =
            (total > cfg_tiny.window_size) ? (total - cfg_tiny.window_size) : 0u;
        const uint32_t erased_i =
            fdp.ConsumeIntegralInRange<uint32_t>(active_lo_idx, total - 1u);

        for (uint32_t i = 0u; i < total; ++i) {
            uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(
                row, S, seed ^ (static_cast<uint64_t>(i) * 0xA0761D6478BD642Full));
            const uint64_t seq = seq_base + i;
            FUZZ_CHECK(enc_tiny.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
            FUZZ_CHECK(enc_ref.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
            if (i != erased_i) {
                FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr) ==
                           Status::Ok);
            }
        }
        // Optional explicit advance_window (clamped so erased_i stays inside active window!).
        if (fdp.ConsumeBool() && seq_base + erased_i > enc_tiny.window_start()) {
            const uint64_t max_adv = seq_base + erased_i;
            const uint64_t adv = fdp.ConsumeIntegralInRange<uint64_t>(
                enc_tiny.window_start(), max_adv);
            FUZZ_CHECK(enc_tiny.advance_window(adv) == Status::Ok);
        }
        // Sync enc_ref window_start to match enc_tiny's active window exactly!
        FUZZ_CHECK(enc_ref.advance_window(enc_tiny.window_start()) == Status::Ok);
        FUZZ_CHECK(enc_ref.window_start() == enc_tiny.window_start() &&
                   enc_ref.window_end_exclusive() == enc_tiny.window_end_exclusive());

        // Strictly 64B-aligned external backing buffer + nonzero prefix in [1, 63]:
        //   cap = tiny_scr_req - 1 -> guaranteed Status::WorkspaceTooSmall with 0 HWM mutation!
        //   cap = tiny_scr_req     -> guaranteed Status::Ok!
        std::vector<uint8_t> raw_scr(tiny_scr_req + 128u, 0xCCu);
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_scr.data());
        const uintptr_t aligned_addr = (raw_addr + 63u) & ~uintptr_t{63u};
        uint8_t* const aligned_ptr = reinterpret_cast<uint8_t*>(aligned_addr);
        const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);

        const uint32_t batch_n = fdp.ConsumeIntegralInRange<uint32_t>(1u, 13u);
        const bool use_single_api = (batch_n == 1u) && fdp.ConsumeBool();
        SyncParallelCtx pctx{fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u), fdp.ConsumeBool()};
        const ParallelForFn pfor =
            (pctx.num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, pctx.num_threads}
                                    : ParallelForFn{};

        std::vector<uint8_t> out_buf(static_cast<size_t>(batch_n) * wire_bytes, 0xCCu);
        std::vector<uint8_t*> out_ptrs(batch_n);
        for (uint32_t k = 0u; k < batch_n; ++k) {
            out_ptrs[k] = out_buf.data() + static_cast<size_t>(k) * wire_bytes;
        }
        const RepairHeader kHdrSentinel{
            0x1122334455667788ull,
            0x2233445566778899ull,
            0x33445566778899AAull,
            0xAABBCCDDu,
            0xEEu,
            0xFFu,
        };
        std::vector<RepairHeader> out_hdrs(batch_n, kHdrSentinel);
        const uint64_t rseq_before = enc_tiny.next_repair_seq();

        // 1) 1B-short atomic preflight check (zero HWM / prefix / output / state mutation!)
        {
            Workspace short_scr = Workspace::from_external(aligned_ptr, tiny_scr_req - 1u);
            uint8_t* pfx = static_cast<uint8_t*>(short_scr.alloc_bytes(pfx_len, 1u));
            FUZZ_CHECK(pfx != nullptr);
            std::memset(pfx, 0xA5, pfx_len);
            FUZZ_CHECK(short_scr.used() == pfx_len && short_scr.high_water_mark() == pfx_len);

            const Status st = use_single_api
                                  ? enc_tiny.emit_repair(
                                        ByteSpan{out_buf.data(), wire_bytes}, out_hdrs[0], short_scr, pfor)
                                  : enc_tiny.emit_repair_batch(
                                        batch_n, out_ptrs.data(), out_hdrs.data(), short_scr, pfor);
            FUZZ_CHECK(st == Status::WorkspaceTooSmall);
            FUZZ_CHECK(short_scr.used() == pfx_len);
            FUZZ_CHECK(short_scr.high_water_mark() == pfx_len);
            FUZZ_CHECK(enc_tiny.next_repair_seq() == rseq_before);
            for (size_t b = 0u; b < pfx_len; ++b) {
                FUZZ_CHECK(pfx[b] == 0xA5u);
            }
            for (uint8_t b : out_buf) {
                FUZZ_CHECK(b == 0xCCu);
            }
            for (uint32_t k = 0u; k < batch_n; ++k) {
                FUZZ_CHECK(out_hdrs[k].win_start == kHdrSentinel.win_start &&
                           out_hdrs[k].win_end_exclusive == kHdrSentinel.win_end_exclusive &&
                           out_hdrs[k].repair_seq == kHdrSentinel.repair_seq &&
                           out_hdrs[k].repair_coord == kHdrSentinel.repair_coord &&
                           out_hdrs[k].flags == kHdrSentinel.flags &&
                           out_hdrs[k].reserved == kHdrSentinel.reserved);
            }
        }

        // 2) Exact-fit emit (Status::Ok) + bit-exact parity vs non-tiny W=256 enc_ref!
        {
            Workspace exact_scr = Workspace::from_external(aligned_ptr, tiny_scr_req);
            uint8_t* pfx = static_cast<uint8_t*>(exact_scr.alloc_bytes(pfx_len, 1u));
            FUZZ_CHECK(pfx != nullptr);
            std::memset(pfx, 0xA5, pfx_len);

            const Status st = use_single_api
                                  ? enc_tiny.emit_repair(
                                        ByteSpan{out_buf.data(), wire_bytes}, out_hdrs[0], exact_scr, pfor)
                                  : enc_tiny.emit_repair_batch(
                                        batch_n, out_ptrs.data(), out_hdrs.data(), exact_scr, pfor);
            FUZZ_CHECK(st == Status::Ok);
            FUZZ_CHECK(exact_scr.used() == pfx_len);
            FUZZ_CHECK(enc_tiny.next_repair_seq() == rseq_before + batch_n);
            for (size_t b = 0u; b < pfx_len; ++b) {
                FUZZ_CHECK(pfx[b] == 0xA5u);
            }
        }

        std::vector<uint8_t> ref_buf(static_cast<size_t>(batch_n) * wire_bytes, 0x55u);
        std::vector<uint8_t*> ref_ptrs(batch_n);
        for (uint32_t k = 0u; k < batch_n; ++k) {
            ref_ptrs[k] = ref_buf.data() + static_cast<size_t>(k) * wire_bytes;
        }
        std::vector<RepairHeader> ref_hdrs(batch_n);
        FUZZ_CHECK(enc_ref.emit_repair_batch(
                       batch_n, ref_ptrs.data(), ref_hdrs.data(), ref_scr, ParallelForFn{}) ==
                   Status::Ok);
        FUZZ_CHECK(std::memcmp(out_buf.data(), ref_buf.data(), out_buf.size()) == 0);
        for (uint32_t k = 0u; k < batch_n; ++k) {
            FUZZ_CHECK(out_hdrs[k].win_start == ref_hdrs[k].win_start &&
                       out_hdrs[k].win_end_exclusive == ref_hdrs[k].win_end_exclusive &&
                       out_hdrs[k].repair_seq == ref_hdrs[k].repair_seq &&
                       out_hdrs[k].repair_coord == ref_hdrs[k].repair_coord &&
                       out_hdrs[k].flags == ref_hdrs[k].flags &&
                       out_hdrs[k].reserved == ref_hdrs[k].reserved);
        }

        // 3) Feed first tiny repair through F1/F2 framing into StreamDecoder -> bit-exact recovery!
        const RepairHeader rx0 =
            roundtrip_repair_header(out_hdrs[0], fdp.ConsumeIntegralInRange<uint8_t>(4u, 5u), fdp);
        FUZZ_CHECK(dec.add_repair_packet(
                       rx0, ConstByteSpan{out_ptrs[0], wire_bytes}, dec_scr, pfor) == Status::Ok);
        FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
        FUZZ_CHECK(rec_ctx.cb_count == 1u);
        uint64_t rseq = 0u;
        std::vector<uint8_t> pop_buf(S, 0u);
        FUZZ_CHECK(dec.pop_recovered(&rseq, pop_buf.data()));
        FUZZ_CHECK(rseq == seq_base + erased_i);
        FUZZ_CHECK(std::memcmp(pop_buf.data(), truth.data() + static_cast<size_t>(erased_i) * S, S) == 0);
        return;
    }

    // E2 (W-4 A1_fast_GO): dtilde_slots = 6 (W = 1024, wrap = 1536) & 18 (W = 4096, wrap = 4608),
    // full_live active-window slot reuse on modulo wrap, subchunk bidirectional overlap
    // invalidation (16 -> 32 -> 64 -> 128 + nested 32), and tight-scratch / mid-batch rollback!
    const bool use_w4096 = (fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u) == 0u);
    StreamConfig cfg{};
    cfg.window_size = use_w4096 ? 4096u : 1024u;
    cfg.packet_bytes = use_w4096 ? fdp.ConsumeIntegralInRange<size_t>(1u, 8u)
                                 : fdp.ConsumeIntegralInRange<size_t>(1u, 16u);
    cfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
    cfg.chunk_schedule =
        fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
    cfg.max_chunk_size = 256u;
    cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
    cfg.decoder_history_windows = 2u;
    cfg.decoder_max_active_repairs = 0u;

    const uint32_t dtilde_slots = (cfg.window_size / cfg.max_chunk_size) + 2u;  // 6 or 18
    const uint32_t wrap_offset = dtilde_slots * cfg.max_chunk_size;             // 1536 or 4608
    const uint32_t total = wrap_offset + 144u;  // 1680 (W=1024) or 4752 (W=4096), < 2 * W!
    const size_t S = cfg.packet_bytes;
    const size_t wire_bytes = stream_repair_wire_bytes(S, cfg.parity_field);

    // 256-aligned seq_base so chunk 0 and wrap_offset share the exact same dtilde slot index!
    static constexpr uint64_t kAlignedBases[] = {0ull, 32768ull, (uint64_t{1u} << 32u)};
    const uint64_t seq_base = fdp.PickValueInArray(kAlignedBases);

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
    std::vector<uint8_t> truth(static_cast<size_t>(total) * S);
    CleanRecoverCtx rec_ctx{seq_base, S, &truth, total, 0u};

    FUZZ_CHECK(enc.reset(cfg, enc_ws) == Status::Ok);
    FUZZ_CHECK(dec.reset(cfg, dec_ws, StreamRecoverCallback{&on_clean_recover, &rec_ctx}) ==
               Status::Ok);

    // Phase 1: Deliver [0, 256) intact + withhold index 256 -> repair populates dtilde slot 0
    // with FULL 256-chunk (ds.valid = 1, ds.base = seq_base)!
    std::vector<uint8_t> rbuf(wire_bytes, 0xAAu);
    auto push_pkt = [&](uint32_t idx, bool deliver_to_dec) noexcept {
        uint8_t* row = truth.data() + static_cast<size_t>(idx) * S;
        fill_deterministic_packet(
            row, S, seed ^ (static_cast<uint64_t>(idx) * 0xD1B54A32D192ED03ull));
        const uint64_t seq = seq_base + idx;
        FUZZ_CHECK(enc.add_source_packet(seq, ConstByteSpan{row, S}) == Status::Ok);
        if (deliver_to_dec) {
            FUZZ_CHECK(dec.add_source_packet(seq, ConstByteSpan{row, S}, dec_scr) == Status::Ok);
        }
    };

    for (uint32_t i = 0u; i < 256u; ++i) {
        push_pkt(i, true);
    }
    push_pkt(256u, false);  // Erase 256 so repair must cancel full intact chunk [0, 256)!
    {
        RepairHeader rh{};
        FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire_bytes}, rh, enc_scr) == Status::Ok);
        FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rbuf.data(), wire_bytes}, dec_scr) ==
                   Status::Ok);
        FUZZ_CHECK(dec.has_source_packet(seq_base + 256u));
    }

    // Phase 2: Advance cleanly up to wrap_offset (1536 or 4608). Since total < 2 * W (history=2),
    // ds.base = seq_base is STILL >= min_retained_seq, while parent_base - ds.base = wrap_offset > W!
    // Thus full_live == false, triggering active-window subchunk slot 0 reuse!
    for (uint32_t i = 257u; i < wrap_offset; ++i) {
        push_pkt(i, true);
    }

    // Helper: emit a repair in a strictly fresh V_4 coset relative to `prev_coord` so
    // StreamDecoder misses the per-coset chunk cache and genuinely hits kDiagDtildeSubHits!
    std::vector<uint8_t> skip_buf(16u * wire_bytes, 0xCCu);
    std::vector<uint8_t*> skip_ptrs(16u);
    std::vector<RepairHeader> skip_hdrs(16u);
    for (uint32_t s = 0u; s < 16u; ++s) {
        skip_ptrs[s] = skip_buf.data() + static_cast<size_t>(s) * wire_bytes;
    }
    auto emit_fresh_coset_repair = [&](uint32_t prev_coord,
                                       uint8_t* out_data,
                                       RepairHeader& out_hdr) noexcept {
        FUZZ_CHECK(enc.emit_repair_batch(16u, skip_ptrs.data(), skip_hdrs.data(), enc_scr) ==
                   Status::Ok);
        FUZZ_CHECK(enc.emit_repair(ByteSpan{out_data, wire_bytes}, out_hdr, enc_scr) == Status::Ok);
        FUZZ_CHECK((out_hdr.repair_coord & ~uint32_t{15u}) != (prev_coord & ~uint32_t{15u}));
    };

    // Phase 3: Build growing intact subchunks inside [wrap_offset, wrap_offset + 128) (16 -> 32 -> 64 -> 128).
    // Withhold TWO tail packets at each milestone so rh1 stores the subchunk (1 eq / 2 unknowns ->
    // buffered without solving) and fresh-coset rh2 genuinely misses the per-coset cache and
    // HITS kDiagDtildeSubHits before solving the 2x2 nonsingular Cauchy system bit-exact!
    uint32_t expected_recovered = 1u;  // index 256 already recovered
    static constexpr uint32_t kMilestones[] = {16u, 32u, 64u, 128u};
    uint32_t cur = wrap_offset;
    for (uint32_t m_idx = 0u; m_idx < 4u; ++m_idx) {
        const uint32_t target_end = wrap_offset + kMilestones[m_idx];
        while (cur < target_end) {
            push_pkt(cur, true);
            ++cur;
        }
        // Withhold two consecutive packets immediately past the intact subchunk.
        const uint32_t erased_a = cur;
        push_pkt(cur, false);
        ++cur;
        const uint32_t erased_b = cur;
        push_pkt(cur, false);
        ++cur;
        expected_recovered += 2u;

        // First repair (populates / overwrites subchunk in dtilde slot 0) + second repair in a
        // strictly fresh V_4 coset (misses per-coset cache -> genuinely hits dtilde subchunk cache!).
        RepairHeader rh1{};
        RepairHeader rh2{};
        std::vector<uint8_t> rbuf2(wire_bytes, 0xBBu);
        FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire_bytes}, rh1, enc_scr) == Status::Ok);
        emit_fresh_coset_repair(rh1.repair_coord, rbuf2.data(), rh2);

        // On milestone 1 (32-subchunk): test strict WorkspaceTooSmall on 16-byte scratch AND
        // REAL mid-batch rollback via a valid-length conflicting duplicate after tentative rh1!
        if (m_idx == 1u) {
            const uint32_t eq_before = dec.active_equation_count();
            const uint32_t unres_before = dec.unresolved_erasure_count();

            alignas(64) uint8_t tiny_buf[64]{};
            Workspace tiny_scr = Workspace::from_external(tiny_buf, 16u);
            const Status ws_rc =
                dec.add_repair_packet(rh1, ConstByteSpan{rbuf.data(), wire_bytes}, tiny_scr);
            FUZZ_CHECK(ws_rc == Status::WorkspaceTooSmall);
            FUZZ_CHECK(dec.active_equation_count() == eq_before);

            // Real mid-batch transactional rollback under strict verify_wire_consistency == true:
            // item 0 (rh1) passes pre-validation & is tentatively admitted (2 unknowns), then item 1
            // (same rh1 header, valid wire_bytes, flipped payload byte) fails verify_duplicate_repair
            // with InvalidArgument -> rolls back cleanly! Restore default false afterwards.
            const bool prev_verify = dec.verify_wire_consistency();
            FUZZ_CHECK(dec.set_verify_wire_consistency(true) == Status::Ok);
            FUZZ_CHECK(dec.verify_wire_consistency());
            std::vector<uint8_t> rbuf_bad = rbuf;
            rbuf_bad[0] ^= 0xFFu;
            const RepairHeader dup_hdrs[2] = {rh1, rh1};
            const uint8_t* dup_ptrs[2] = {rbuf.data(), rbuf_bad.data()};
            const size_t dup_lens[2] = {wire_bytes, wire_bytes};
            const Status b_rc = dec.add_repair_batch(dup_hdrs, dup_ptrs, dup_lens, 2u, dec_scr);
            FUZZ_CHECK(b_rc == Status::InvalidArgument);
            FUZZ_CHECK(dec.active_equation_count() == eq_before);
            FUZZ_CHECK(dec.unresolved_erasure_count() == unres_before);
            FUZZ_CHECK(dec.set_verify_wire_consistency(prev_verify) == Status::Ok);
            FUZZ_CHECK(dec.verify_wire_consistency() == prev_verify);
        }

        // Now deliver rh1 + fresh-coset rh2 cleanly with full scratch -> 2x2 Cauchy solves both bit-exact!
        FUZZ_CHECK(dec.add_repair_packet(rh1, ConstByteSpan{rbuf.data(), wire_bytes}, dec_scr) ==
                   Status::Ok);
        FUZZ_CHECK(dec.add_repair_packet(rh2, ConstByteSpan{rbuf2.data(), wire_bytes}, dec_scr) ==
                   Status::Ok);
        FUZZ_CHECK(dec.has_source_packet(seq_base + erased_a));
        FUZZ_CHECK(dec.has_source_packet(seq_base + erased_b));
    }

    // Reverse-direction bidirectional subchunk overlap invalidation + revisit larger extent:
    // Currently [wrap_offset, wrap_offset + 128) is cached at leaf0 = 0 (lg = 7).
    // 1) Withhold 2 tail packets, emit `rh_big` covering [wrap_offset, wrap_offset + 132) (128-subchunk).
    // 2) Advance encoder to 64-aligned `wrap_offset + 64` and emit fresh-coset `rh_small` covering
    //    aligned 64-row subchunk [wrap_offset + 64, wrap_offset + 128).
    // 3) Feed `rh_small` FIRST (1 eq / 2 unknowns -> aligned 64-chunk at leaf0=4 invalidates old
    //    128-chunk at leaf0=0!).
    // 4) Feed `rh_big` SECOND (revisits larger 128-chunk at leaf0=0 -> invalidates 64-chunk at
    //    leaf0=4 -> solves both withheld tail packets bit-exact!).
    if (cur + 1u < total) {
        const uint32_t tail_a = cur;
        push_pkt(cur, false);
        ++cur;
        const uint32_t tail_b = cur;
        push_pkt(cur, false);
        ++cur;
        expected_recovered += 2u;

        RepairHeader rh_big{};
        std::vector<uint8_t> rbuf_big(wire_bytes, 0xAAu);
        FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf_big.data(), wire_bytes}, rh_big, enc_scr) == Status::Ok);

        FUZZ_CHECK(enc.advance_window(seq_base + wrap_offset + 64u) == Status::Ok);
        RepairHeader rh_small{};
        std::vector<uint8_t> rbuf_small(wire_bytes, 0xBBu);
        emit_fresh_coset_repair(rh_big.repair_coord, rbuf_small.data(), rh_small);

        FUZZ_CHECK(dec.add_repair_packet(rh_small, ConstByteSpan{rbuf_small.data(), wire_bytes}, dec_scr) ==
                   Status::Ok);
        FUZZ_CHECK(dec.add_repair_packet(rh_big, ConstByteSpan{rbuf_big.data(), wire_bytes}, dec_scr) ==
                   Status::Ok);
        FUZZ_CHECK(dec.has_source_packet(seq_base + tail_a));
        FUZZ_CHECK(dec.has_source_packet(seq_base + tail_b));
    }

    FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
    FUZZ_CHECK(rec_ctx.cb_count == expected_recovered);
    uint64_t rseq = 0u;
    std::vector<uint8_t> pop_buf(S, 0u);
    uint32_t popped = 0u;
    while (dec.pop_recovered(&rseq, pop_buf.data())) {
        FUZZ_CHECK(rseq >= seq_base && (rseq - seq_base) < total);
        const size_t rel = static_cast<size_t>(rseq - seq_base);
        FUZZ_CHECK(std::memcmp(pop_buf.data(), truth.data() + rel * S, S) == 0);
        ++popped;
    }
    FUZZ_CHECK(popped == expected_recovered);
}

// ----------------------------------------------------------------------------
// Track F: Wave C-4 + Wave C-4.5 + a63-7 (7C) Mode 2 Blind-Spot Closure
// ----------------------------------------------------------------------------
void fill_seq_packet(uint64_t seq, uint64_t salt, uint8_t* dst, size_t len) noexcept {
    fill_deterministic_packet(dst, len, salt ^ (seq * 0x9E3779B97F4A7C15ull));
}

void synth_oracle_repair(uint64_t ws,
                         uint64_t we,
                         uint32_t coord,
                         serval::StreamParityField field,
                         size_t S,
                         uint64_t salt,
                         std::vector<uint8_t>& out_wire,
                         serval::RepairHeader& out_hdr) noexcept {
    using namespace serval;
    out_hdr = RepairHeader{ws, we, 0u, coord, stream_parity_field_flags(field), 0u};
    const size_t l_bytes = stream_plane_bytes(S, field);
    const size_t wire_bytes = stream_repair_wire_bytes(S, field);
    out_wire.assign(wire_bytes, 0u);
    std::vector<uint8_t> pkt(S);
    if (field == StreamParityField::GF16) {
        const uint16_t x_r = omega16(static_cast<uint16_t>(coord));
        for (uint64_t seq = ws; seq < we; ++seq) {
            fill_seq_packet(seq, salt, pkt.data(), S);
            const uint16_t y_j = stream_source_elem_gf16(seq);
            const uint16_t inv_d = gf16_inv(static_cast<uint16_t>(x_r ^ y_j));
            for (size_t k = 0u; k < l_bytes; ++k) {
                const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                const uint8_t b1 = (l_bytes + k < S) ? pkt[l_bytes + k] : uint8_t{0u};
                const uint16_t prod = gf16_mul(gf16_pack(b0, b1), inv_d);
                out_wire[k] ^= gf16_lo(prod);
                out_wire[l_bytes + k] ^= gf16_hi(prod);
            }
        }
    } else {
        const uint32_t x_r = omega32(coord);
        for (uint64_t seq = ws; seq < we; ++seq) {
            fill_seq_packet(seq, salt, pkt.data(), S);
            const uint32_t y_j = stream_source_elem_gf32(seq);
            const uint32_t inv_d = gf32_inv(x_r ^ y_j);
            for (size_t k = 0u; k < l_bytes; ++k) {
                const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                const uint8_t b1 = (l_bytes + k < S) ? pkt[l_bytes + k] : uint8_t{0u};
                const uint8_t b2 = (2u * l_bytes + k < S) ? pkt[2u * l_bytes + k] : uint8_t{0u};
                const uint8_t b3 = (3u * l_bytes + k < S) ? pkt[3u * l_bytes + k] : uint8_t{0u};
                const uint32_t prod = gf32_mul(gf32_pack4(b0, b1, b2, b3), inv_d);
                out_wire[k] ^= gf32_byte(prod, 0u);
                out_wire[l_bytes + k] ^= gf32_byte(prod, 1u);
                out_wire[2u * l_bytes + k] ^= gf32_byte(prod, 2u);
                out_wire[3u * l_bytes + k] ^= gf32_byte(prod, 3u);
            }
        }
    }
}

struct SeqRecoverCtx {
    uint64_t salt = 0u;
    size_t S = 0u;
    std::vector<uint64_t> seqs;
};

void on_seq_recover(void* user_ctx,
                    uint64_t seq,
                    const uint8_t* data,
                    size_t packet_bytes) noexcept {
    auto* ctx = static_cast<SeqRecoverCtx*>(user_ctx);
    FUZZ_CHECK(data != nullptr && packet_bytes == ctx->S);
    std::vector<uint8_t> exp(ctx->S);
    fill_seq_packet(seq, ctx->salt, exp.data(), ctx->S);
    FUZZ_CHECK(std::memcmp(data, exp.data(), ctx->S) == 0);
    ctx->seqs.push_back(seq);
}

void fuzz_wave_c45_mode2_blindspots(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u);
    const uint64_t salt = fdp.ConsumeIntegral<uint64_t>() | 1ull;

    if (sub == 0u) {
        // F0: verify_wire_consistency (false vs true), 1A/1B/3A, always-on odd-S padding &
        //     empty-window checks, and Two-Mode ComponentTx CancelWave multi-wave rollback!
        StreamDecoder uninit_dec;
        FUZZ_CHECK(!uninit_dec.verify_wire_consistency());
        FUZZ_CHECK(uninit_dec.set_verify_wire_consistency(true) == Status::InvalidArgument);

        const bool verify_mode = fdp.ConsumeBool();
        const StreamParityField field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        const size_t odd_s = (field == StreamParityField::GF32) ? 5u : 3u;
        const size_t wire = stream_repair_wire_bytes(odd_s, field);
        const size_t l_b = stream_plane_bytes(odd_s, field);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        StreamConfig cfg{};
        cfg.window_size = 64u;
        cfg.packet_bytes = odd_s;
        cfg.parity_field = field;
        FUZZ_CHECK(!cfg.verify_wire_consistency);  // Default MUST remain false!
        cfg.verify_wire_consistency = verify_mode;

        auto make_bad_pad = [&](uint64_t seq, uint32_t coord,
                                std::vector<uint8_t>& out_w, RepairHeader& out_h) noexcept {
            out_h = RepairHeader{seq, seq + 1u, 0u, coord, stream_parity_field_flags(field), 0u};
            out_w.assign(wire, 0u);
            out_w[l_b - 1u] = 1u;
        };

        // (a) 1A retained dup source + 1B all-known corrupt repair + always-on empty-window &
        //     bad odd-S padding + live mid-stream toggle!
        {
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws) == Status::Ok);
            FUZZ_CHECK(dec.verify_wire_consistency() == verify_mode);

            std::vector<uint8_t> pkt0(odd_s), pkt1(odd_s), got(odd_s);
            fill_seq_packet(0u, salt, pkt0.data(), odd_s);
            fill_seq_packet(1u, salt, pkt1.data(), odd_s);
            FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{pkt0.data(), odd_s}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.add_source_packet(1u, ConstByteSpan{pkt1.data(), odd_s}, dscr) == Status::Ok);

            // Exact duplicate source -> Ok in both modes.
            FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{pkt0.data(), odd_s}, dscr) == Status::Ok);
            // Conflicting duplicate source -> Ok (ignored) when false; InvalidArgument when true!
            std::vector<uint8_t> bad0 = pkt0;
            bad0[0] ^= 0x55u;
            const Status dup_rc = dec.add_source_packet(0u, ConstByteSpan{bad0.data(), odd_s}, dscr);
            FUZZ_CHECK(dup_rc == (verify_mode ? Status::InvalidArgument : Status::Ok));
            FUZZ_CHECK(dec.copy_source_packet(0u, ByteSpan{got.data(), odd_s}) == Status::Ok);
            FUZZ_CHECK(got == pkt0);  // Original payload NEVER overwritten!

            // Redundant all-known repair with flipped payload -> Ok when false; InvalidArgument when true!
            std::vector<uint8_t> rw_all;
            RepairHeader rh_all{};
            synth_oracle_repair(0u, 2u, c0, field, odd_s, salt, rw_all, rh_all);
            rw_all[0] ^= 0xFFu;
            const Status ak_rc = dec.add_repair_packet(rh_all, ConstByteSpan{rw_all.data(), wire}, dscr);
            FUZZ_CHECK(ak_rc == (verify_mode ? Status::InvalidArgument : Status::Ok));

            // Always-on empty-window nonzero payload rejection (BOTH false & true!).
            RepairHeader h_empty{5u, 5u, 0u, c0 + 1u, stream_parity_field_flags(field), 0u};
            std::vector<uint8_t> nz(wire, 0u);
            nz[0] = 1u;
            FUZZ_CHECK(dec.add_repair_packet(h_empty, ConstByteSpan{nz.data(), wire}, dscr) ==
                       Status::InvalidArgument);

            // Always-on odd-S bad padding rejection (BOTH false & true!).
            std::vector<uint8_t> w_pad;
            RepairHeader h_pad{};
            make_bad_pad(4u, c0 + 2u, w_pad, h_pad);
            FUZZ_CHECK(dec.add_repair_packet(h_pad, ConstByteSpan{w_pad.data(), wire}, dscr) ==
                       Status::InvalidArgument);

            // Live mid-stream toggle flips dup/all-known behavior immediately!
            FUZZ_CHECK(dec.set_verify_wire_consistency(!verify_mode) == Status::Ok);
            FUZZ_CHECK(dec.verify_wire_consistency() == !verify_mode);
            const Status dup_rc2 = dec.add_source_packet(0u, ConstByteSpan{bad0.data(), odd_s}, dscr);
            FUZZ_CHECK(dup_rc2 == (!verify_mode ? Status::InvalidArgument : Status::Ok));
            const Status ak_rc2 = dec.add_repair_packet(rh_all, ConstByteSpan{rw_all.data(), wire}, dscr);
            FUZZ_CHECK(ak_rc2 == (!verify_mode ? Status::InvalidArgument : Status::Ok));
            FUZZ_CHECK(dec.set_verify_wire_consistency(verify_mode) == Status::Ok);
            FUZZ_CHECK(dec.verify_wire_consistency() == verify_mode);
        }

        // (b) Two-mode ComponentTx CancelWave rollback: count == 1 chain OR Stage 3b count == 2 wave!
        {
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            SeqRecoverCtx rec{salt, odd_s, {}};
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            if (fdp.ConsumeBool()) {
                // Single-packet multi-wave (count == 1):
                std::vector<uint8_t> w_e0, w_e1, w_t0, w_t1, w_tbad;
                RepairHeader h_e0{}, h_e1{}, h_t0{}, h_t1{}, h_tbad{};
                synth_oracle_repair(0u, 2u, c0 + 0u, field, odd_s, salt, w_e0, h_e0);
                synth_oracle_repair(1u, 3u, c0 + 1u, field, odd_s, salt, w_e1, h_e1);
                FUZZ_CHECK(dec.add_repair_packet(h_e0, ConstByteSpan{w_e0.data(), wire}, dscr) == Status::Ok);
                FUZZ_CHECK(dec.add_repair_packet(h_e1, ConstByteSpan{w_e1.data(), wire}, dscr) == Status::Ok);
                const StreamDecoderStats st0 = dec.stats();

                synth_oracle_repair(0u, 1u, c0 + 2u, field, odd_s, salt, w_t0, h_t0);
                synth_oracle_repair(1u, 2u, c0 + 3u, field, odd_s, salt, w_t1, h_t1);
                make_bad_pad(2u, c0 + 4u, w_tbad, h_tbad);
                const RepairHeader bh[3] = {h_t0, h_t1, h_tbad};
                const uint8_t* bp[3] = {w_t0.data(), w_t1.data(), w_tbad.data()};
                const size_t bs[3] = {wire, wire, wire};
                FUZZ_CHECK(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                FUZZ_CHECK(rec.seqs.empty() && dec.pending_recovered_count() == 0u &&
                           dec.active_equation_count() == 2u);
                const StreamDecoderStats st1 = dec.stats();
                FUZZ_CHECK(st1.source_received == st0.source_received &&
                           st1.packets_recovered == st0.packets_recovered &&
                           st1.stage3_deg1_peels == st0.stage3_deg1_peels &&
                           st1.stage3_dense_cauchy_solves == st0.stage3_dense_cauchy_solves &&
                           st1.stage3_staircase_pivots == st0.stage3_staircase_pivots &&
                           st1.singular_holds == st0.singular_holds);

                std::vector<uint8_t> src0(odd_s);
                fill_seq_packet(0u, salt, src0.data(), odd_s);
                FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{src0.data(), odd_s}, dscr) == Status::Ok);
                FUZZ_CHECK(dec.active_equation_count() == 0u && rec.seqs.size() == 2u &&
                           rec.seqs[0] == 1u && rec.seqs[1] == 2u);
            } else {
                // Stage 3b batch wave (count == 2):
                uint32_t cs[3] = {c0 + 10u, c0 + 11u, c0 + 12u};
                auto xe = [&](uint32_t c) noexcept -> uint32_t {
                    return (field == StreamParityField::GF16)
                               ? static_cast<uint32_t>(omega16(static_cast<uint16_t>(c)))
                               : omega32(c);
                };
                std::sort(cs, cs + 3u, [&](uint32_t a, uint32_t b) noexcept { return xe(a) < xe(b); });
                std::vector<uint8_t> w_e0, w_e1, w_t0, w_t1, w_s1, w_pad, w_tbad;
                RepairHeader h_e0{}, h_e1{}, h_t0{}, h_t1{}, h_s1{}, h_p{}, h_tbad{};
                synth_oracle_repair(0u, 2u, cs[2], field, odd_s, salt, w_e0, h_e0);
                synth_oracle_repair(1u, 4u, c0 + 13u, field, odd_s, salt, w_e1, h_e1);
                FUZZ_CHECK(dec.add_repair_packet(h_e0, ConstByteSpan{w_e0.data(), wire}, dscr) == Status::Ok);
                FUZZ_CHECK(dec.add_repair_packet(h_e1, ConstByteSpan{w_e1.data(), wire}, dscr) == Status::Ok);
                const StreamDecoderStats st0 = dec.stats();

                synth_oracle_repair(0u, 2u, cs[0], field, odd_s, salt, w_t0, h_t0);
                synth_oracle_repair(0u, 2u, cs[1], field, odd_s, salt, w_t1, h_t1);
                synth_oracle_repair(1u, 2u, c0 + 14u, field, odd_s, salt, w_s1, h_s1);
                make_bad_pad(2u, c0 + 14u, w_pad, h_p);
                w_tbad.resize(wire);
                for (size_t b = 0u; b < wire; ++b) {
                    w_tbad[b] = static_cast<uint8_t>(w_s1[b] ^ w_pad[b]);
                }
                h_tbad = RepairHeader{1u, 3u, 0u, c0 + 14u, stream_parity_field_flags(field), 0u};
                const RepairHeader bh[3] = {h_t0, h_t1, h_tbad};
                const uint8_t* bp[3] = {w_t0.data(), w_t1.data(), w_tbad.data()};
                const size_t bs[3] = {wire, wire, wire};
                FUZZ_CHECK(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
                FUZZ_CHECK(rec.seqs.empty() && dec.pending_recovered_count() == 0u &&
                           dec.active_equation_count() == 2u);
                const StreamDecoderStats st1 = dec.stats();
                FUZZ_CHECK(st1.source_received == st0.source_received &&
                           st1.packets_recovered == st0.packets_recovered &&
                           st1.stage3_deg1_peels == st0.stage3_deg1_peels &&
                           st1.stage3_dense_cauchy_solves == st0.stage3_dense_cauchy_solves &&
                           st1.stage3_staircase_pivots == st0.stage3_staircase_pivots &&
                           st1.singular_holds == st0.singular_holds);

                std::vector<uint8_t> src0(odd_s), src3(odd_s);
                fill_seq_packet(0u, salt, src0.data(), odd_s);
                fill_seq_packet(3u, salt, src3.data(), odd_s);
                FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{src0.data(), odd_s}, dscr) == Status::Ok);
                FUZZ_CHECK(dec.has_source_packet(1u) && dec.active_equation_count() == 1u);
                FUZZ_CHECK(dec.add_source_packet(3u, ConstByteSpan{src3.data(), odd_s}, dscr) == Status::Ok);
                FUZZ_CHECK(dec.has_source_packet(2u) && dec.active_equation_count() == 0u);
                FUZZ_CHECK(rec.seqs.size() == 2u && rec.seqs[0] == 1u && rec.seqs[1] == 2u);
            }
        }
        return;
    }

    if (sub == 1u) {
        // F1: #3.3 Tiny-Packet Zero-Cache (W <= 128 && L <= 64, 64-offset alignment & exact-1
        //     preflight) + C5 W <= 128 Rate-Sensitive Cadence Transitions vs W = 129 reference!
        const StreamParityField field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        if (fdp.ConsumeBool()) {
            const size_t tiny_max_s = (field == StreamParityField::GF32) ? 256u : 128u;
            const size_t above_l64 = (field == StreamParityField::GF32) ? 260u : 130u;
            StreamConfig c_tiny{};
            c_tiny.window_size = 128u;
            c_tiny.packet_bytes = tiny_max_s;
            c_tiny.parity_field = field;
            StreamConfig c_l65 = c_tiny;
            c_l65.packet_bytes = above_l64;
            StreamConfig c_w129 = c_tiny;
            c_w129.window_size = 129u;
            const size_t min_save = (field == StreamParityField::GF32) ? 65536u : 32768u;
            FUZZ_CHECK(StreamDecoder::required_workspace_bytes(c_tiny) + min_save <
                       StreamDecoder::required_workspace_bytes(c_l65));
            FUZZ_CHECK(StreamDecoder::required_workspace_bytes(c_tiny) + min_save <
                       StreamDecoder::required_workspace_bytes(c_w129));

            const size_t pkt_s = fdp.ConsumeBool() ? 17u : tiny_max_s;
            StreamConfig cfg{};
            cfg.window_size = 128u;
            cfg.packet_bytes = pkt_s;
            cfg.parity_field = field;
            const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
            const size_t req_scr = StreamDecoder::required_scratch_bytes(cfg);
            const size_t off = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
            const size_t wire = enc.repair_wire_bytes();

            std::vector<uint8_t> pkts(128u * pkt_s);
            for (uint64_t s = 0u; s < 128u; ++s) {
                fill_seq_packet(s, salt, pkts.data() + static_cast<size_t>(s) * pkt_s, pkt_s);
                FUZZ_CHECK(enc.add_source_packet(
                               s, ConstByteSpan{pkts.data() + static_cast<size_t>(s) * pkt_s, pkt_s}) ==
                           Status::Ok);
            }
            RepairHeader rh[4]{};
            std::vector<uint8_t> rw(4u * wire, 0xCCu);
            const uint8_t* rp[4]{};
            size_t rs[4] = {wire, wire, wire, wire};
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint8_t* dst = rw.data() + static_cast<size_t>(k) * wire;
                FUZZ_CHECK(enc.emit_repair(ByteSpan{dst, wire}, rh[k], escr) == Status::Ok);
                rp[k] = dst;
            }

            std::vector<uint8_t> ws_mem(req_ws + 128u, 0xCCu);
            std::vector<uint8_t> scr_mem(req_scr + 128u, 0xA5u);
            Workspace dws = Workspace::from_external(ws_mem.data() + off, req_ws);
            Workspace dscr = Workspace::from_external(scr_mem.data() + off, req_scr);
            SeqRecoverCtx rec{salt, pkt_s, {}};
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);
            const size_t exact_used = dws.used();
            FUZZ_CHECK(exact_used > 0u && exact_used <= req_ws);
            {
                // Dedicated 64B-aligned exact_used - 1u buffer so alignment padding never masks
                // the tight 1-byte workspace boundary when `off > 0`!
                std::vector<uint8_t> small_mem(exact_used + 64u, 0xCCu);
                const uintptr_t addr = reinterpret_cast<uintptr_t>(small_mem.data());
                const size_t align_pad = (64u - (addr & 63u)) & 63u;
                Workspace small_ws = Workspace::from_external(small_mem.data() + align_pad, exact_used - 1u);
                StreamDecoder sdec;
                FUZZ_CHECK(sdec.reset(cfg, small_ws) == Status::WorkspaceTooSmall);
            }
            for (uint64_t s = 0u; s < 128u; ++s) {
                if (s >= 10u && s < 14u) {
                    continue;
                }
                FUZZ_CHECK(dec.add_source_packet(
                               s, ConstByteSpan{pkts.data() + static_cast<size_t>(s) * pkt_s, pkt_s},
                               dscr) == Status::Ok);
            }
            FUZZ_CHECK(dec.add_repair_batch(rh, rp, rs, 4u, dscr) == Status::Ok);
            FUZZ_CHECK(rec.seqs.size() == 4u && dec.active_equation_count() == 0u);
            FUZZ_CHECK(dws.heap_allocations() == 0u && dscr.heap_allocations() == 0u);
        } else {
            // C5 W <= 128 rate-sensitive cadence transitions (S > 128): low-rate direct singleton
            // (src_delta >= 7) -> dense streak OR multi-repair batch -> banked, bit-exact vs W=129!
            static constexpr size_t kC5Sizes[] = {129u, 131u, 256u, 512u};
            StreamConfig cfg{};
            cfg.window_size = fdp.ConsumeBool() ? 128u : 64u;
            cfg.packet_bytes = fdp.PickValueInArray(kC5Sizes);
            cfg.parity_field = field;
            cfg.chunk_schedule =
                fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
            cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();

            StreamConfig cfg_ref = cfg;
            cfg_ref.window_size = 129u;  // Strictly outside W <= 128 C5 policy!

            const size_t S = cfg.packet_bytes;
            const size_t wire = stream_repair_wire_bytes(S, field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace rws(StreamEncoder::required_workspace_bytes(cfg_ref));
            Workspace rscr(StreamEncoder::required_scratch_bytes(cfg_ref));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));

            StreamEncoder enc;
            StreamEncoder ref;
            StreamDecoder dec;
            SeqRecoverCtx rec{salt, S, {}};
            FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
            FUZZ_CHECK(ref.reset(cfg_ref, rws) == Status::Ok);
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            std::vector<uint8_t> pkt(S);
            std::vector<uint8_t> w1(wire), w2(wire);
            uint64_t next_s = 0u;
            const uint64_t drop_s = 12u;
            auto push_n = [&](uint32_t n) noexcept {
                for (uint32_t i = 0u; i < n; ++i) {
                    fill_seq_packet(next_s, salt, pkt.data(), S);
                    FUZZ_CHECK(enc.add_source_packet(next_s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                    FUZZ_CHECK(ref.add_source_packet(next_s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                    if (next_s != drop_s) {
                        FUZZ_CHECK(dec.add_source_packet(next_s, ConstByteSpan{pkt.data(), S}, dscr) ==
                                   Status::Ok);
                    }
                    ++next_s;
                }
            };
            auto check_single = [&](bool feed_dec) noexcept {
                FUZZ_CHECK(ref.advance_window(enc.window_start()) == Status::Ok);
                RepairHeader h1{}, h2{};
                FUZZ_CHECK(enc.emit_repair(ByteSpan{w1.data(), wire}, h1, escr) == Status::Ok);
                FUZZ_CHECK(ref.emit_repair(ByteSpan{w2.data(), wire}, h2, rscr) == Status::Ok);
                FUZZ_CHECK(h1.win_start == h2.win_start &&
                           h1.win_end_exclusive == h2.win_end_exclusive &&
                           h1.repair_coord == h2.repair_coord && h1.flags == h2.flags);
                FUZZ_CHECK(std::memcmp(w1.data(), w2.data(), wire) == 0);
                if (feed_dec) {
                    FUZZ_CHECK(dec.add_repair_packet(h1, ConstByteSpan{w1.data(), wire}, dscr) == Status::Ok);
                }
            };

            // Phase 1: low-rate singleton streaming (src_delta = 10 >= 7 -> stays direct mode 2!)
            push_n(16u);
            check_single(true);
            FUZZ_CHECK(dec.has_source_packet(drop_s));
            for (uint32_t step = 0u; step < 3u; ++step) {
                push_n(10u);
                check_single(false);
            }
            // Phase 2: transition 2 -> 0 banked via EITHER dense streak (src_delta < 7) OR batch!
            if (fdp.ConsumeBool()) {
                for (uint32_t step = 0u; step < 6u; ++step) {
                    push_n(2u);
                    check_single(false);
                }
            } else {
                push_n(4u);
                FUZZ_CHECK(ref.advance_window(enc.window_start()) == Status::Ok);
                constexpr uint32_t kBn = 4u;
                std::vector<uint8_t> b1(kBn * wire), b2(kBn * wire);
                uint8_t* p1[kBn]{};
                uint8_t* p2[kBn]{};
                RepairHeader bh1[kBn]{}, bh2[kBn]{};
                for (uint32_t i = 0u; i < kBn; ++i) {
                    p1[i] = b1.data() + static_cast<size_t>(i) * wire;
                    p2[i] = b2.data() + static_cast<size_t>(i) * wire;
                }
                FUZZ_CHECK(enc.emit_repair_batch(kBn, p1, bh1, escr) == Status::Ok);
                FUZZ_CHECK(ref.emit_repair_batch(kBn, p2, bh2, rscr) == Status::Ok);
                FUZZ_CHECK(std::memcmp(b1.data(), b2.data(), b1.size()) == 0);
            }
            push_n(24u);
            check_single(false);
        }
        return;
    }

    if (sub == 2u) {
        // F2: StreamEncoder C2 jumbo partial-slab pacing, BUG-12 non-monotonic emit_repair_batch
        //     disjointness (<=512, >512 <=32 runs, >512 >32 runs), W3-F W=1023/1024/1025 127/128B,
        //     and repair_seq near UINT64_MAX!
        const uint8_t kind = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
        const StreamParityField field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;

        if (kind == 0u) {
            // C2 jumbo partial-slab pacing: W == 1024 -> eff_max_chunk == 256 (quarter == 256),
            // bank_m == 1 (16 repairs/bank), S in {32767, 32768} -> total_slabs == 4 for both
            // GF16 (4 KiB slabs) and GF32 (2 KiB slabs) -> hits step_next_bank_pacing AND
            // finish_bank_build `advance_partial_slab_block` with post-swap bit-exact decode!
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = fdp.ConsumeBool() ? 32768u : 32767u;
            cfg.parity_field = field;
            cfg.chunk_schedule = StreamChunkSchedule::Flat256;
            cfg.max_chunk_size = 256u;
            cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();

            const size_t S = cfg.packet_bytes;
            const size_t wire = stream_repair_wire_bytes(S, field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;
            SeqRecoverCtx rec{salt, S, {}};
            FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            std::vector<uint8_t> pkt(S);
            std::vector<uint8_t> rbuf(wire);
            constexpr uint64_t kInitPkts = 1024u;
            const uint64_t drop_a = 1000u;
            const uint64_t drop_b = 1018u;
            for (uint64_t s = 0u; s < kInitPkts; ++s) {
                fill_seq_packet(s, salt, pkt.data(), S);
                FUZZ_CHECK(enc.add_source_packet(s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                if (s != drop_a && s != drop_b) {
                    FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
                }
            }
            const bool slide_mid_partial = fdp.ConsumeBool();
            const bool batch_finish_partial = fdp.ConsumeBool();
            uint64_t next_s = kInitPkts;
            // Bank 0 has 16 slots (r = 0..15). Threshold = 6 -> pacing starts at r = 10 (rem_after = 5)
            // with rem_slabs = 16 -> deadline_pace = 3 < 4 -> leaves next_bank.has_partial() == true!
            for (uint32_t r = 0u; r < 12u; ++r) {
                RepairHeader rh{};
                FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire}, rh, escr) == Status::Ok);
                if (r == 10u && slide_mid_partial) {
                    // Slide window by 1 while next_bank has an active C2 partial-slab block!
                    fill_seq_packet(next_s, salt, pkt.data(), S);
                    FUZZ_CHECK(enc.add_source_packet(next_s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                    FUZZ_CHECK(dec.add_source_packet(next_s, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
                    ++next_s;
                }
            }
            if (batch_finish_partial) {
                // Crossing the bank boundary via batch exercises finish_bank_build(max_slabs=0)
                // on any active partial block and emits post-swap repairs from bank 1!
                constexpr uint32_t kBn = 7u;
                std::vector<uint8_t> bbuf(kBn * wire);
                uint8_t* ptrs[kBn]{};
                RepairHeader bhs[kBn]{};
                for (uint32_t i = 0u; i < kBn; ++i) {
                    ptrs[i] = bbuf.data() + static_cast<size_t>(i) * wire;
                }
                FUZZ_CHECK(enc.emit_repair_batch(kBn, ptrs, bhs, escr) == Status::Ok);
                // Feed the last 2 post-swap bank-1 repairs to StreamDecoder.
                FUZZ_CHECK(dec.add_repair_packet(bhs[kBn - 2u], ConstByteSpan{ptrs[kBn - 2u], wire}, dscr) ==
                           Status::Ok);
                FUZZ_CHECK(dec.add_repair_packet(bhs[kBn - 1u], ConstByteSpan{ptrs[kBn - 1u], wire}, dscr) ==
                           Status::Ok);
            } else {
                // Singleton continuation across bank swap (r = 12..18 -> bank 1 at r = 16..18).
                for (uint32_t r = 12u; r < 19u; ++r) {
                    RepairHeader rh{};
                    FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire}, rh, escr) == Status::Ok);
                    if (r >= 17u) {
                        FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rbuf.data(), wire}, dscr) ==
                                   Status::Ok);
                    }
                }
            }
            FUZZ_CHECK(dec.has_source_packet(drop_a) && dec.has_source_packet(drop_b));
            FUZZ_CHECK(rec.seqs.size() == 2u);
        } else if (kind == 1u) {
            // BUG-12: non-monotonic emit_repair_batch disjointness across all 3 tiers:
            //   mode 0: count <= 512 (stack heapsort)
            //   mode 1: count = 530, <= 32 monotonic runs (R-way min-heap merge)
            //   mode 2: count = 530, > 32 runs arbitrary permutation (Pigeonhole + 512-heap sweep)
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(2u, 4u);
            cfg.parity_field = field;
            const size_t S = cfg.packet_bytes;
            const size_t wire = stream_repair_wire_bytes(S, field);

            Workspace ews1(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr1(StreamEncoder::required_scratch_bytes(cfg));
            Workspace ews2(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr2(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamEncoder ref;
            FUZZ_CHECK(enc.reset(cfg, ews1) == Status::Ok);
            FUZZ_CHECK(ref.reset(cfg, ews2) == Status::Ok);
            std::vector<uint8_t> pkt(S);
            for (uint64_t s = 0u; s < 16u; ++s) {
                fill_seq_packet(s, salt, pkt.data(), S);
                FUZZ_CHECK(enc.add_source_packet(s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                FUZZ_CHECK(ref.add_source_packet(s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
            }

            const uint8_t tier_m = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
            const uint32_t cnt = (tier_m == 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(4u, 96u) : 530u;
            std::vector<uint32_t> perm(cnt);
            if (tier_m == 1u) {
                // 4 strictly ascending chunks permuted in descending chunk order -> exactly 4 runs (<= 32)!
                const uint32_t c0_n = 132u;
                const uint32_t c1_n = 132u;
                const uint32_t c2_n = 133u;
                const uint32_t c3_n = cnt - c0_n - c1_n - c2_n;
                uint32_t k = 0u;
                for (uint32_t i = 0u; i < c3_n; ++i) perm[k++] = c0_n + c1_n + c2_n + i;
                for (uint32_t i = 0u; i < c1_n; ++i) perm[k++] = c0_n + i;
                for (uint32_t i = 0u; i < c2_n; ++i) perm[k++] = c0_n + c1_n + i;
                for (uint32_t i = 0u; i < c0_n; ++i) perm[k++] = i;
            } else {
                for (uint32_t i = 0u; i < cnt; ++i) {
                    perm[i] = i;
                }
                uint64_t rng = salt ^ (uint64_t{tier_m} << 8u);
                for (uint32_t i = cnt - 1u; i > 0u; --i) {
                    const uint32_t j = static_cast<uint32_t>(splitmix64(rng) % (i + 1u));
                    std::swap(perm[i], perm[j]);
                }
            }

            std::vector<uint8_t> out_nm(static_cast<size_t>(cnt + 1u) * wire, 0xCCu);
            std::vector<uint8_t> out_ref(static_cast<size_t>(cnt) * wire, 0x55u);
            std::vector<uint8_t*> ptrs_nm(cnt), ptrs_ref(cnt);
            std::vector<RepairHeader> hdrs_nm(cnt), hdrs_ref(cnt);
            for (uint32_t i = 0u; i < cnt; ++i) {
                ptrs_nm[i] = out_nm.data() + static_cast<size_t>(perm[i]) * wire;
                ptrs_ref[i] = out_ref.data() + static_cast<size_t>(i) * wire;
            }

            // 1) Inject 1-byte overlap between two distinct slots -> MUST fail atomically!
            {
                const uint32_t bad_i = fdp.ConsumeIntegralInRange<uint32_t>(1u, cnt - 1u);
                const uint32_t alias_i = fdp.ConsumeIntegralInRange<uint32_t>(0u, bad_i - 1u);
                uint8_t* saved = ptrs_nm[bad_i];
                ptrs_nm[bad_i] = ptrs_nm[alias_i] + 1u;
                const uint64_t rseq0 = enc.next_repair_seq();
                FUZZ_CHECK(enc.emit_repair_batch(cnt, ptrs_nm.data(), hdrs_nm.data(), escr1) ==
                           Status::InvalidArgument);
                FUZZ_CHECK(enc.next_repair_seq() == rseq0);
                for (uint8_t b : out_nm) {
                    FUZZ_CHECK(b == 0xCCu);
                }
                ptrs_nm[bad_i] = saved;
            }

            // 2) Disjoint non-monotonic batch -> Status::Ok matching monotonic reference bit-exact!
            FUZZ_CHECK(enc.emit_repair_batch(cnt, ptrs_nm.data(), hdrs_nm.data(), escr1) == Status::Ok);
            FUZZ_CHECK(ref.emit_repair_batch(cnt, ptrs_ref.data(), hdrs_ref.data(), escr2) == Status::Ok);
            for (uint32_t i = 0u; i < cnt; ++i) {
                FUZZ_CHECK(std::memcmp(ptrs_nm[i], ptrs_ref[i], wire) == 0);
                FUZZ_CHECK(hdrs_nm[i].repair_coord == hdrs_ref[i].repair_coord);
            }
        } else if (kind == 2u) {
            // W3-F wide-row 127/128 B crossover on W in {1023, 1024, 1025}!
            static constexpr uint32_t kWideW[] = {1023u, 1024u, 1025u};
            static constexpr size_t kCrossS[] = {254u, 255u, 256u, 258u};
            StreamConfig cfg{};
            cfg.window_size = fdp.PickValueInArray(kWideW);
            cfg.packet_bytes = fdp.PickValueInArray(kCrossS);
            cfg.parity_field = field;
            cfg.chunk_schedule =
                fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;

            const size_t S = cfg.packet_bytes;
            const size_t wire = stream_repair_wire_bytes(S, field);
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;
            SeqRecoverCtx rec{salt, S, {}};
            FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            const uint64_t total = static_cast<uint64_t>(cfg.window_size) + 8u;
            const uint64_t d0 = total - 20u;
            const uint64_t d1 = total - 3u;
            std::vector<uint8_t> pkt(S);
            for (uint64_t s = 0u; s < total; ++s) {
                fill_seq_packet(s, salt, pkt.data(), S);
                FUZZ_CHECK(enc.add_source_packet(s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                if (s != d0 && s != d1) {
                    FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
                }
            }
            std::vector<uint8_t> rbuf(2u * wire);
            uint8_t* rptrs[2] = {rbuf.data(), rbuf.data() + wire};
            const uint8_t* cptrs[2] = {rbuf.data(), rbuf.data() + wire};
            size_t rlens[2] = {wire, wire};
            RepairHeader rh[2]{};
            FUZZ_CHECK(enc.emit_repair_batch(2u, rptrs, rh, escr) == Status::Ok);
            FUZZ_CHECK(dec.add_repair_batch(rh, cptrs, rlens, 2u, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(d0) && dec.has_source_packet(d1) && rec.seqs.size() == 2u);
        } else {
            // repair_seq near UINT64_MAX: unconditional decoder + legacy 32B round-trip,
            // plus guarded StreamEncoder saturation & CapacityExceeded rollback!
            StreamConfig cfg{};
            cfg.window_size = 32u;
            cfg.packet_bytes = fdp.ConsumeIntegralInRange<size_t>(2u, 17u);
            cfg.parity_field = field;
            const size_t S = cfg.packet_bytes;
            const size_t wire = stream_repair_wire_bytes(S, field);
            const uint32_t c0 =
                (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            SeqRecoverCtx rec{salt, S, {}};
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);
            std::vector<uint8_t> pkt(S);
            fill_seq_packet(0u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            synth_oracle_repair(0u, 2u, c0, field, S, salt, rw, rh);
            rh.repair_seq = std::numeric_limits<uint64_t>::max() -
                            fdp.ConsumeIntegralInRange<uint64_t>(0u, 16u);
            const RepairHeader rt = roundtrip_repair_header(rh, 0u, fdp);
            FUZZ_CHECK(rt.repair_seq == rh.repair_seq);
            FUZZ_CHECK(dec.add_repair_packet(rt, ConstByteSpan{rw.data(), wire}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(1u) && rec.seqs.size() == 1u && rec.seqs[0] == 1u);

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
            FUZZ_CHECK(enc.add_source_packet(0u, ConstByteSpan{pkt.data(), S}) == Status::Ok);
            const uint64_t delta = fdp.ConsumeIntegralInRange<uint64_t>(0u, 16u);
            const uint64_t start_rseq = std::numeric_limits<uint64_t>::max() - delta;
            FUZZ_CHECK(detail::stream_encoder_test_set_repair_seq(enc, start_rseq) == Status::Ok);
            FUZZ_CHECK(enc.next_repair_seq() == start_rseq);
            const uint32_t over_n = static_cast<uint32_t>(delta) + 2u;
            std::vector<uint8_t> obuf(static_cast<size_t>(over_n) * wire, 0xCCu);
            std::vector<uint8_t*> optrs(over_n);
            std::vector<RepairHeader> ohdrs(over_n);
            for (uint32_t i = 0u; i < over_n; ++i) {
                optrs[i] = obuf.data() + static_cast<size_t>(i) * wire;
            }
            FUZZ_CHECK(enc.emit_repair_batch(over_n, optrs.data(), ohdrs.data(), escr) ==
                       Status::CapacityExceeded);
            FUZZ_CHECK(enc.next_repair_seq() == start_rseq);
            for (uint8_t b : obuf) {
                FUZZ_CHECK(b == 0xCCu);
            }
            const uint32_t exact_n = static_cast<uint32_t>(delta) + 1u;
            FUZZ_CHECK(enc.emit_repair_batch(exact_n, optrs.data(), ohdrs.data(), escr) == Status::Ok);
            FUZZ_CHECK(ohdrs[exact_n - 1u].repair_seq == std::numeric_limits<uint64_t>::max());
            FUZZ_CHECK(enc.next_repair_seq() == std::numeric_limits<uint64_t>::max());
            FUZZ_CHECK(enc.emit_repair(ByteSpan{obuf.data(), wire}, ohdrs[0], escr) ==
                       Status::CapacityExceeded);
            FUZZ_CHECK(enc.emit_repair_batch(0u, nullptr, nullptr, escr) == Status::Ok);
#endif
        }
        return;
    }

    if (sub == 3u) {
        // F3: Item 3 in-place IFFT4 leaves, const copy_source_packet & DirectLeafProj,
        //     EvictionTx speculative overwrite rollback, and commit_ev_tx wrapped eviction!
        const StreamParityField field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        static constexpr size_t kIfftSizes[] = {1u, 3u, 17u, 129u, 257u};
        const size_t S = fdp.PickValueInArray(kIfftSizes);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        StreamConfig cfg{};
        cfg.window_size = 256u;
        cfg.packet_bytes = S;
        cfg.parity_field = field;
        cfg.decoder_history_windows = 1u;  // ring_cap = 256
        cfg.verify_wire_consistency = true;

        const size_t dws_need = StreamDecoder::required_workspace_bytes(cfg);
        const size_t dscr_need = StreamDecoder::required_scratch_bytes(cfg);
        std::vector<uint8_t> poison_ws(dws_need + 64u, 0xCCu);
        std::vector<uint8_t> poison_scr(dscr_need + 64u, 0xA5u);
        const size_t off_ws = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        const size_t off_scr = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        Workspace dws = Workspace::from_external(poison_ws.data() + off_ws, dws_need);
        Workspace dscr = Workspace::from_external(poison_scr.data() + off_scr, dscr_need);
        SeqRecoverCtx rec{salt, S, {}};
        StreamDecoder dec;
        FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

        std::vector<uint8_t> pkt(S), got(S), bad(S), rw;
        RepairHeader rh{};
        for (uint64_t s = 0u; s < 256u; ++s) {
            fill_seq_packet(s, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
        }
        // Deg-0 repair warms all 16 leaves [0..256) to in-place IFFT4!
        synth_oracle_repair(0u, 256u, c0, field, S, salt, rw, rh);
        FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);

        // Const copy_source_packet + matches_retained_source across all 16 intra-leaf shifts!
        const StreamDecoder& cdec = dec;
        for (uint32_t u = 0u; u < 16u; ++u) {
            const uint64_t s = static_cast<uint64_t>(u) * 17u % 256u;
            fill_seq_packet(s, salt, pkt.data(), S);
            std::fill(got.begin(), got.end(), uint8_t{0xA5u});
            FUZZ_CHECK(cdec.copy_source_packet(s, ByteSpan{got.data(), S}) == Status::Ok);
            FUZZ_CHECK(got == pkt);
            FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            bad = pkt;
            bad[static_cast<size_t>(s % S)] ^= 0x80u;
            FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{bad.data(), S}, dscr) ==
                       Status::InvalidArgument);
        }

        // Partial overhangs [3, 253) and [7, 8) exercise zero-mutation DirectLeafProj on IFFT4 leaves!
        synth_oracle_repair(3u, 253u, c0 + 16u, field, S, salt, rw, rh);
        FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
        synth_oracle_repair(7u, 8u, c0 + 32u, field, S, salt, rw, rh);
        FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);

        // EvictionTx speculative overwrite of evicted IFFT4 leaf 0 + conflicting batch rollback!
        std::vector<uint8_t> w_ev0, w_ev1, w_jump;
        RepairHeader h_ev0{}, h_ev1{}, h_jump{};
        synth_oracle_repair(256u, 257u, c0 + 48u, field, S, salt, w_ev0, h_ev0);
        synth_oracle_repair(256u, 257u, c0 + 49u, field, S, salt, w_ev1, h_ev1);
        w_ev1[0] ^= 0xFFu;
        synth_oracle_repair(271u, 272u, c0 + 64u, field, S, salt, w_jump, h_jump);
        const RepairHeader bh[3] = {h_jump, h_ev0, h_ev1};
        const uint8_t* bp[3] = {w_jump.data(), w_ev0.data(), w_ev1.data()};
        const size_t bs[3] = {w_jump.size(), w_ev0.size(), w_ev1.size()};
        FUZZ_CHECK(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::InvalidArgument);
        FUZZ_CHECK(rec.seqs.empty() && dec.active_equation_count() == 0u);
        for (uint64_t s = 0u; s < 256u; ++s) {
            fill_seq_packet(s, salt, pkt.data(), S);
            FUZZ_CHECK(dec.has_source_packet(s));
            FUZZ_CHECK(dec.copy_source_packet(s, ByteSpan{got.data(), S}) == Status::Ok);
            FUZZ_CHECK(got == pkt);
        }

        // Wrapped eviction commit_ev_tx -> clears leaf_ifft_bits on evicted leaf 1 -> write fresh seq 272!
        std::vector<uint8_t> w_commit;
        RepairHeader h_commit{};
        synth_oracle_repair(303u, 304u, c0 + 80u, field, S, salt, w_commit, h_commit);
        FUZZ_CHECK(dec.add_repair_packet(h_commit, ConstByteSpan{w_commit.data(), w_commit.size()}, dscr) ==
                   Status::Ok);
        FUZZ_CHECK(dec.has_source_packet(303u) && !dec.has_source_packet(16u));
        fill_seq_packet(272u, salt, pkt.data(), S);
        FUZZ_CHECK(dec.add_source_packet(272u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
        FUZZ_CHECK(dec.copy_source_packet(272u, ByteSpan{got.data(), S}) == Status::Ok);
        FUZZ_CHECK(got == pkt);
        return;
    }

    if (sub == 4u) {
        // F4: BUG-04 (committed bad-pad retirement) + BUG-06 (persistent & ephemeral 19-col RREF
        //     scalar basis survival + same-coord #1695 P0-1 1-gap & shared-col_hi) + BUG-17
        //     (strict kStreamMaxSequence zero-mutation OOB rejection)!
        const StreamParityField field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        const uint32_t cBase =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;
        const uint8_t which = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);

        if (which == 0u) {
            // BUG-06 persistent RREF (both verify_wire_consistency false & true) + ephemeral 19-col RREF!
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = fdp.ConsumeBool();
            const size_t S = cfg.packet_bytes;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            SeqRecoverCtx rec{salt, S, {}};
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            std::vector<uint8_t> rw;
            RepairHeader rh{};
            synth_oracle_repair(0u, 3u, 0x8000u, field, S, salt, rw, rh);
            FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
            synth_oracle_repair(0u, 3u, 0x8003u, field, S, salt, rw, rh);
            FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
            const bool ephemeral_19 = fdp.ConsumeBool();
            if (ephemeral_19) {
                synth_oracle_repair(2u, 18u, cBase + 16u, field, S, salt, rw, rh);
                FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
                synth_oracle_repair(2u, 18u, cBase + 17u, field, S, salt, rw, rh);
                FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
                synth_oracle_repair(3u, 19u, cBase + 32u, field, S, salt, rw, rh);
                FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
                synth_oracle_repair(3u, 19u, cBase + 33u, field, S, salt, rw, rh);
                FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
            }
            synth_oracle_repair(1u, 3u, 0x0003u, field, S, salt, rw, rh);
            FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), rw.size()}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.active_equation_count() == (ephemeral_19 ? 7u : 3u));

            std::vector<uint8_t> pkt(S);
            fill_seq_packet(256u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(256u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            fill_seq_packet(1u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(1u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(2u) && rec.seqs.size() == 1u && rec.seqs[0] == 2u);
        } else if (which == 1u) {
            // Same-coord #1695 P0-1 ([0,2), [0,5), [2,4)) + shared-col_hi ([0,5), [2,5))!
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
            cfg.parity_field = field;
            cfg.verify_wire_consistency = fdp.ConsumeBool();
            const size_t S = cfg.packet_bytes;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            SeqRecoverCtx rec{salt, S, {}};
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            std::vector<uint8_t> w0, w1, w2;
            RepairHeader h0{}, h1{}, h2{};
            synth_oracle_repair(0u, 2u, cBase, field, S, salt, w0, h0);
            synth_oracle_repair(0u, 5u, cBase, field, S, salt, w1, h1);
            synth_oracle_repair(2u, 4u, cBase, field, S, salt, w2, h2);
            const RepairHeader bh[3] = {h0, h1, h2};
            const uint8_t* bp[3] = {w0.data(), w1.data(), w2.data()};
            const size_t bs[3] = {w0.size(), w1.size(), w2.size()};
            FUZZ_CHECK(dec.add_repair_batch(bh, bp, bs, 3u, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(4u) && rec.seqs.size() == 1u && rec.seqs[0] == 4u);

            std::vector<uint8_t> pkt(S);
            fill_seq_packet(0u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            fill_seq_packet(2u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(2u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(1u) && dec.has_source_packet(3u) &&
                       dec.active_equation_count() == 0u);

            // Shared-col_hi safeguard: [0,5) + [2,5) -> evict seq 0 -> [2,5) survives!
            rec.seqs.clear();
            dws.reset();
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);
            synth_oracle_repair(0u, 5u, cBase, field, S, salt, w0, h0);
            synth_oracle_repair(2u, 5u, cBase, field, S, salt, w1, h1);
            FUZZ_CHECK(dec.add_repair_packet(h0, ConstByteSpan{w0.data(), w0.size()}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.add_repair_packet(h1, ConstByteSpan{w1.data(), w1.size()}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.active_equation_count() == 2u);
            fill_seq_packet(256u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(256u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.active_equation_count() == 1u);
            fill_seq_packet(2u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(2u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            fill_seq_packet(3u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(3u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(4u) && dec.active_equation_count() == 0u);
        } else if (which == 2u) {
            // BUG-04: Committed padding-invalid deg-1 equation MUST retire on InvalidArgument!
            const size_t odd_s = (field == StreamParityField::GF32) ? 5u : 3u;
            const size_t wire = stream_repair_wire_bytes(odd_s, field);
            const size_t l_b = stream_plane_bytes(odd_s, field);
            StreamConfig cfg{};
            cfg.window_size = 16u;
            cfg.packet_bytes = odd_s;
            cfg.parity_field = field;
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws) == Status::Ok);

            std::vector<uint8_t> bad_w(wire, 0u);
            bad_w[l_b - 1u] = 1u;
            RepairHeader h_bad{0u, 2u, 0u, cBase, stream_parity_field_flags(field), 0u};
            FUZZ_CHECK(dec.add_repair_packet(h_bad, ConstByteSpan{bad_w.data(), wire}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.active_equation_count() == 1u);
            // Delivering zero source 0 reduces h_bad to deg-1 with nonzero padding -> InvalidArgument & retires!
            std::vector<uint8_t> z0(odd_s, 0u);
            FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{z0.data(), odd_s}, dscr) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(dec.active_equation_count() == 0u);
            // Subsequent clean ingestion is NEVER wedged!
            std::vector<uint8_t> pkt(odd_s);
            fill_seq_packet(5u, salt, pkt.data(), odd_s);
            FUZZ_CHECK(dec.add_source_packet(5u, ConstByteSpan{pkt.data(), odd_s}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(5u));
        } else {
            // BUG-17 / 7B1-P2-02: Strict kStreamMaxSequence OOB rejection with 0 mutation!
            StreamConfig cfg{};
            cfg.window_size = 64u;
            cfg.packet_bytes = 17u;
            cfg.parity_field = field;
            const size_t S = cfg.packet_bytes;
            const size_t wire = stream_repair_wire_bytes(S, field);
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            SeqRecoverCtx rec{salt, S, {}};
            StreamDecoder dec;
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            std::vector<uint8_t> pkt(S), rw;
            RepairHeader rh{};
            fill_seq_packet(0u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(0u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            synth_oracle_repair(0u, 2u, cBase, field, S, salt, rw, rh);
            FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), wire}, dscr) == Status::Ok);
            synth_oracle_repair(2u, 4u, cBase + 1u, field, S, salt, rw, rh);
            FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rw.data(), wire}, dscr) == Status::Ok);

            const StreamDecoderStats st0 = dec.stats();
            const size_t fifo0 = dec.pending_recovered_count();
            FUZZ_CHECK(dec.add_source_packet(kStreamMaxSequence + 1u, ConstByteSpan{pkt.data(), S}, dscr) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(dec.add_source_packet(std::numeric_limits<uint64_t>::max(),
                                             ConstByteSpan{pkt.data(), S}, dscr) ==
                       Status::InvalidArgument);
            RepairHeader h_oob{kStreamMaxSequence, kStreamMaxSequence + 2u, 0u, cBase,
                               stream_parity_field_flags(field), 0u};
            FUZZ_CHECK(dec.add_repair_packet(h_oob, ConstByteSpan{rw.data(), wire}, dscr) ==
                       Status::InvalidArgument);

            const StreamDecoderStats st1 = dec.stats();
            FUZZ_CHECK(std::memcmp(&st0, &st1, sizeof(StreamDecoderStats)) == 0);
            FUZZ_CHECK(dec.pending_recovered_count() == fifo0 && dec.active_equation_count() == 1u);
            FUZZ_CHECK(rec.seqs.size() == 1u && rec.seqs[0] == 1u);

            fill_seq_packet(2u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(2u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(3u) && dec.active_equation_count() == 0u);
            FUZZ_CHECK(dec.add_source_packet(kStreamMaxSequence, ConstByteSpan{pkt.data(), S}, dscr) ==
                       Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(kStreamMaxSequence));
        }
        return;
    }

    if (sub == 5u) {
        // F5: Sampled exact-boundary ComponentTx / EvictionTx scratch-exhaustion rollback with
        //     full state/stats/FIFO/retained-data + clean-reference retry equivalence!
        const StreamParityField field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        StreamConfig cfg{};
        cfg.window_size = fdp.ConsumeBool() ? 32u : 64u;
        cfg.packet_bytes = fdp.ConsumeBool() ? 3u : fdp.ConsumeIntegralInRange<size_t>(16u, 33u);
        cfg.parity_field = field;
        cfg.decoder_history_windows = fdp.ConsumeBool() ? 1u : 2u;
        cfg.verify_wire_consistency = fdp.ConsumeBool();
        const size_t S = cfg.packet_bytes;
        const size_t wire = stream_repair_wire_bytes(S, field);
        const uint32_t c0 =
            (field == StreamParityField::GF32) ? kStreamGf32AnchorBit : kStreamGf16AnchorBit;

        const size_t req_ws = StreamDecoder::required_workspace_bytes(cfg);
        const size_t req_scr = StreamDecoder::required_scratch_bytes(cfg);
        Workspace dws1(req_ws), dscr_full1(req_scr);
        Workspace dws2(req_ws), dscr_full2(req_scr);
        SeqRecoverCtx rec1{salt, S, {}};
        SeqRecoverCtx rec2{salt, S, {}};
        StreamDecoder dec;
        StreamDecoder ref_dec;
        FUZZ_CHECK(dec.reset(cfg, dws1, StreamRecoverCallback{&on_seq_recover, &rec1}) == Status::Ok);
        FUZZ_CHECK(ref_dec.reset(cfg, dws2, StreamRecoverCallback{&on_seq_recover, &rec2}) == Status::Ok);

        // Seed identical initial state: retained sources {0, 1, 2, 3}, 1 recovered FIFO item {4},
        // and 2 active equations covering {5, 6, 7}!
        std::vector<uint8_t> pkt(S);
        for (uint64_t s = 0u; s < 4u; ++s) {
            fill_seq_packet(s, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr_full1) == Status::Ok);
            FUZZ_CHECK(ref_dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr_full2) == Status::Ok);
        }
        std::vector<uint8_t> w_init, w_eq0, w_eq1;
        RepairHeader h_init{}, h_eq0{}, h_eq1{};
        synth_oracle_repair(0u, 5u, c0, field, S, salt, w_init, h_init);
        synth_oracle_repair(5u, 8u, c0 + 1u, field, S, salt, w_eq0, h_eq0);
        synth_oracle_repair(6u, 8u, c0 + 2u, field, S, salt, w_eq1, h_eq1);
        for (const auto& pair_hr : std::array<std::pair<RepairHeader, const std::vector<uint8_t>*>, 3u>{
                 {{h_init, &w_init}, {h_eq0, &w_eq0}, {h_eq1, &w_eq1}}}) {
            FUZZ_CHECK(dec.add_repair_packet(
                           pair_hr.first, ConstByteSpan{pair_hr.second->data(), wire}, dscr_full1) ==
                       Status::Ok);
            FUZZ_CHECK(ref_dec.add_repair_packet(
                           pair_hr.first, ConstByteSpan{pair_hr.second->data(), wire}, dscr_full2) ==
                       Status::Ok);
        }

        // Build triggering batch: either solving wave on {5, 6, 7} OR evicting horizon jump + solve!
        std::vector<uint8_t> w_trig0, w_trig1;
        RepairHeader h_trig0{}, h_trig1{};
        const bool evict_case = (cfg.decoder_history_windows == 1u) && fdp.ConsumeBool();
        if (evict_case) {
            synth_oracle_repair(260u, 261u, c0 + 16u, field, S, salt, w_trig0, h_trig0);
            synth_oracle_repair(5u, 7u, c0 + 17u, field, S, salt, w_trig1, h_trig1);
        } else {
            synth_oracle_repair(5u, 8u, c0 + 16u, field, S, salt, w_trig0, h_trig0);
            synth_oracle_repair(5u, 6u, c0 + 17u, field, S, salt, w_trig1, h_trig1);
        }
        const RepairHeader bh[2] = {h_trig0, h_trig1};
        const uint8_t* bp[2] = {w_trig0.data(), w_trig1.data()};
        const size_t bs[2] = {wire, wire};

        const StreamDecoderStats st_pre = dec.stats();
        const uint32_t eq_pre = dec.active_equation_count();
        const uint32_t unres_pre = dec.unresolved_erasure_count();
        const size_t fifo_pre = dec.pending_recovered_count();
        const size_t rec_pre = rec1.seqs.size();

        // Probe a fuzzed tight scratch capacity in [16, min(req_scr - 1, 8192)]!
        const size_t max_probe = std::min<size_t>(req_scr - 1u, 8192u);
        const size_t tight_cap = (max_probe > 16u) ? fdp.ConsumeIntegralInRange<size_t>(16u, max_probe) : 16u;
        std::vector<uint8_t> tight_mem(tight_cap + 64u, 0xCCu);
        Workspace tight_scr = Workspace::from_external(tight_mem.data(), tight_cap);

        const Status rc_tight = dec.add_repair_batch(bh, bp, bs, 2u, tight_scr);
        FUZZ_CHECK(rc_tight == Status::WorkspaceTooSmall || rc_tight == Status::Ok);
        FUZZ_CHECK(tight_scr.used() == 0u);

        if (rc_tight == Status::WorkspaceTooSmall) {
            const StreamDecoderStats st_post = dec.stats();
            FUZZ_CHECK(st_post.source_received == st_pre.source_received &&
                       st_post.packets_recovered == st_pre.packets_recovered &&
                       st_post.stage3_deg1_peels == st_pre.stage3_deg1_peels &&
                       st_post.stage3_dense_cauchy_solves == st_pre.stage3_dense_cauchy_solves &&
                       st_post.stage3_staircase_pivots == st_pre.stage3_staircase_pivots &&
                       st_post.singular_holds == st_pre.singular_holds);
            FUZZ_CHECK(dec.active_equation_count() == eq_pre);
            FUZZ_CHECK(dec.unresolved_erasure_count() == unres_pre);
            FUZZ_CHECK(dec.pending_recovered_count() == fifo_pre);
            FUZZ_CHECK(rec1.seqs.size() == rec_pre);
            std::vector<uint8_t> got(S), exp(S);
            for (uint64_t s = 0u; s < 5u; ++s) {
                fill_seq_packet(s, salt, exp.data(), S);
                FUZZ_CHECK(dec.has_source_packet(s));
                FUZZ_CHECK(dec.copy_source_packet(s, ByteSpan{got.data(), S}) == Status::Ok);
                FUZZ_CHECK(got == exp);
            }
            // Retry with full scratch and prove 1:1 equivalence against clean ref_dec!
            FUZZ_CHECK(dec.add_repair_batch(bh, bp, bs, 2u, dscr_full1) == Status::Ok);
        }
        FUZZ_CHECK(ref_dec.add_repair_batch(bh, bp, bs, 2u, dscr_full2) == Status::Ok);
        FUZZ_CHECK(rec1.seqs == rec2.seqs);
        FUZZ_CHECK(dec.active_equation_count() == ref_dec.active_equation_count());
        FUZZ_CHECK(dec.unresolved_erasure_count() == ref_dec.unresolved_erasure_count());
        FUZZ_CHECK(dec.pending_recovered_count() == ref_dec.pending_recovered_count());
        uint64_t s1 = 0u, s2 = 0u;
        std::vector<uint8_t> p1(S), p2(S);
        while (dec.pop_recovered(&s1, p1.data())) {
            FUZZ_CHECK(ref_dec.pop_recovered(&s2, p2.data()));
            FUZZ_CHECK(s1 == s2 && p1 == p2);
        }
        FUZZ_CHECK(!ref_dec.pop_recovered(&s2, p2.data()));
        return;
    }

    if (sub == 6u) {
        // F6: Stage 3c E = 256 / 512 staggered Hankel + reducible wide multi-block Schur (sE = 1026)!
        const StreamParityField field =
            fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
        const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u);

        if (mode <= 6u) {
            // 7/8: E = 256 (or 1/8 E = 512) block upper-triangular 2-window Hankel (compact S)!
            const bool use_e512 = (mode == 6u);
            const uint32_t E = use_e512 ? 512u : 256u;
            const uint32_t e1 = E / 2u;
            const uint32_t e2 = E / 2u;
            const uint32_t W = use_e512 ? 1024u : 512u;
            const size_t S = use_e512 ? fdp.ConsumeIntegralInRange<size_t>(1u, 2u)
                                      : fdp.ConsumeIntegralInRange<size_t>(1u, 4u);

            StreamConfig cfg{};
            cfg.window_size = W;
            cfg.packet_bytes = S;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;
            cfg.decoder_max_active_repairs = E + 64u;
            const size_t wire = stream_repair_wire_bytes(S, field);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;
            SeqRecoverCtx rec{salt, S, {}};
            FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            const uint32_t pre = 4u;
            const uint32_t mid = 4u;
            const uint32_t post = 4u;
            const uint32_t total = pre + e1 + mid + e2 + post;
            const uint32_t w1_end = pre + e1 + mid;
            std::vector<uint8_t> pkt(S);
            for (uint32_t i = 0u; i < w1_end; ++i) {
                fill_seq_packet(i, salt, pkt.data(), S);
                FUZZ_CHECK(enc.add_source_packet(i, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                if (i < pre || i >= pre + e1) {
                    FUZZ_CHECK(dec.add_source_packet(i, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
                }
            }
            const uint32_t r1 = use_e512 ? 128u : fdp.ConsumeIntegralInRange<uint32_t>(32u, 96u);
            std::vector<uint8_t> w1_buf(static_cast<size_t>(r1) * wire);
            std::vector<uint8_t*> w1_p(r1);
            std::vector<const uint8_t*> w1_cp(r1);
            std::vector<size_t> w1_l(r1, wire);
            std::vector<RepairHeader> w1_h(r1);
            for (uint32_t i = 0u; i < r1; ++i) {
                w1_p[i] = w1_buf.data() + static_cast<size_t>(i) * wire;
                w1_cp[i] = w1_p[i];
            }
            FUZZ_CHECK(enc.emit_repair_batch(r1, w1_p.data(), w1_h.data(), escr) == Status::Ok);
            FUZZ_CHECK(enc.advance_window(pre + r1) == Status::Ok);

            for (uint32_t i = w1_end; i < total; ++i) {
                fill_seq_packet(i, salt, pkt.data(), S);
                FUZZ_CHECK(enc.add_source_packet(i, ConstByteSpan{pkt.data(), S}) == Status::Ok);
                if (i >= w1_end + e2) {
                    FUZZ_CHECK(dec.add_source_packet(i, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
                }
            }
            const uint32_t r2 = E - r1;
            std::vector<uint8_t> w2_buf(static_cast<size_t>(r2) * wire);
            std::vector<uint8_t*> w2_p(r2);
            std::vector<const uint8_t*> w2_cp(r2);
            std::vector<size_t> w2_l(r2, wire);
            std::vector<RepairHeader> w2_h(r2);
            for (uint32_t i = 0u; i < r2; ++i) {
                w2_p[i] = w2_buf.data() + static_cast<size_t>(i) * wire;
                w2_cp[i] = w2_p[i];
            }
            FUZZ_CHECK(enc.emit_repair_batch(r2, w2_p.data(), w2_h.data(), escr) == Status::Ok);

            FUZZ_CHECK(dec.add_repair_batch(w1_h.data(), w1_cp.data(), w1_l.data(), r1, dscr) == Status::Ok);
            FUZZ_CHECK(dec.add_repair_batch(w2_h.data(), w2_cp.data(), w2_l.data(), r2, dscr) == Status::Ok);
            FUZZ_CHECK(dec.unresolved_erasure_count() == 0u);
            FUZZ_CHECK(rec.seqs.size() == E);
        } else {
            // 1/8: Wide Multi-Block Schur (sE = 1026 > rref_limit = 1024) + BUG-06 R_2 survival!
            StreamConfig cfg{};
            cfg.window_size = 1024u;
            cfg.packet_bytes = (field == StreamParityField::GF32) ? 4u : 2u;
            cfg.parity_field = field;
            cfg.decoder_history_windows = 2u;
            cfg.decoder_max_active_repairs = 1100u;
            const size_t S = cfg.packet_bytes;
            const size_t wire = stream_repair_wire_bytes(S, field);

            Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
            Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
            Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
            Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
            StreamEncoder enc;
            StreamDecoder dec;
            SeqRecoverCtx rec{salt, S, {}};
            FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
            FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

            std::vector<uint8_t> pkt(S);
            for (uint64_t s = 0u; s < 1026u; ++s) {
                fill_seq_packet(s, salt, pkt.data(), S);
                FUZZ_CHECK(enc.add_source_packet(s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
            }
            constexpr uint32_t kR1 = 1023u;
            std::vector<uint8_t> r1_buf(static_cast<size_t>(kR1) * wire);
            std::vector<uint8_t*> r1_p(kR1);
            std::vector<const uint8_t*> r1_cp(kR1);
            std::vector<size_t> r1_l(kR1, wire);
            std::vector<RepairHeader> r1_h(kR1);
            for (uint32_t i = 0u; i < kR1; ++i) {
                r1_p[i] = r1_buf.data() + static_cast<size_t>(i) * wire;
                r1_cp[i] = r1_p[i];
            }
            FUZZ_CHECK(enc.emit_repair_batch(kR1, r1_p.data(), r1_h.data(), escr) == Status::Ok);
            FUZZ_CHECK(dec.add_repair_batch(r1_h.data(), r1_cp.data(), r1_l.data(), kR1, dscr) == Status::Ok);

            std::vector<uint8_t> wA, wB, wC;
            RepairHeader hA{}, hB{}, hC{};
            synth_oracle_repair(0u, 3u, 0x8000u, field, S, salt, wA, hA);
            synth_oracle_repair(0u, 3u, 0x8003u, field, S, salt, wB, hB);
            synth_oracle_repair(1u, 3u, 0x0003u, field, S, salt, wC, hC);
            FUZZ_CHECK(dec.add_repair_packet(hA, ConstByteSpan{wA.data(), wire}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.add_repair_packet(hB, ConstByteSpan{wB.data(), wire}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.add_repair_packet(hC, ConstByteSpan{wC.data(), wire}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.active_equation_count() == 1026u);

            fill_seq_packet(2048u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(2048u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.active_equation_count() == 1024u);
            fill_seq_packet(1u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.add_source_packet(1u, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            FUZZ_CHECK(dec.has_source_packet(2u) && rec.seqs.size() >= 1u && rec.seqs[0] == 2u);
        }
        return;
    }

    // F7: In-process Scalar vs Host-ISA differential check on clean Mode 2 stream
    //     (only active when SERVAL_FUZZ_ISA is not forced, restoring clear_forced_isa on exit)!
    if (has_forced_isa()) {
        return;
    }
    struct ScopedIsaReset {
        ~ScopedIsaReset() noexcept { serval::clear_forced_isa(); }
    } isa_reset;
    (void)isa_reset;

    static constexpr uint32_t kDiffW[] = {32u, 64u, 128u, 256u};
    static constexpr size_t kDiffS[] = {1u, 3u, 17u, 64u, 129u, 257u};
    StreamConfig cfg{};
    cfg.window_size = fdp.PickValueInArray(kDiffW);
    cfg.packet_bytes = fdp.PickValueInArray(kDiffS);
    cfg.parity_field = fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;
    cfg.chunk_schedule =
        fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
    cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
    const size_t S = cfg.packet_bytes;
    const size_t wire = stream_repair_wire_bytes(S, cfg.parity_field);
    const uint32_t total = cfg.window_size + 12u;
    const uint32_t drop0 = total - 10u;
    const uint32_t drop1 = total - 3u;

    auto run_for_isa = [&](bool force_scalar,
                           std::vector<uint8_t>& out_repairs,
                           std::vector<uint8_t>& out_rec0,
                           std::vector<uint8_t>& out_rec1) noexcept {
        if (force_scalar) {
            FUZZ_CHECK(set_forced_isa(IsaLevel::Scalar));
        } else {
            clear_forced_isa();
        }
        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        StreamDecoder dec;
        FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
        FUZZ_CHECK(dec.reset(cfg, dws) == Status::Ok);
        std::vector<uint8_t> pkt(S);
        for (uint32_t i = 0u; i < total; ++i) {
            fill_seq_packet(i, salt, pkt.data(), S);
            FUZZ_CHECK(enc.add_source_packet(i, ConstByteSpan{pkt.data(), S}) == Status::Ok);
            if (i != drop0 && i != drop1) {
                FUZZ_CHECK(dec.add_source_packet(i, ConstByteSpan{pkt.data(), S}, dscr) == Status::Ok);
            }
        }
        out_repairs.assign(2u * wire, 0u);
        uint8_t* rp[2] = {out_repairs.data(), out_repairs.data() + wire};
        const uint8_t* cp[2] = {out_repairs.data(), out_repairs.data() + wire};
        size_t rl[2] = {wire, wire};
        RepairHeader rh[2]{};
        FUZZ_CHECK(enc.emit_repair_batch(2u, rp, rh, escr) == Status::Ok);
        FUZZ_CHECK(dec.add_repair_batch(rh, cp, rl, 2u, dscr) == Status::Ok);
        out_rec0.assign(S, 0u);
        out_rec1.assign(S, 0u);
        FUZZ_CHECK(dec.copy_source_packet(drop0, ByteSpan{out_rec0.data(), S}) == Status::Ok);
        FUZZ_CHECK(dec.copy_source_packet(drop1, ByteSpan{out_rec1.data(), S}) == Status::Ok);
    };

    std::vector<uint8_t> rep_host, r0_host, r1_host;
    std::vector<uint8_t> rep_sc, r0_sc, r1_sc;
    run_for_isa(false, rep_host, r0_host, r1_host);
    run_for_isa(true, rep_sc, r0_sc, r1_sc);
    FUZZ_CHECK(rep_host == rep_sc && r0_host == r0_sc && r1_host == r1_sc);
    std::vector<uint8_t> exp0(S), exp1(S);
    fill_seq_packet(drop0, salt, exp0.data(), S);
    fill_seq_packet(drop1, salt, exp1.data(), S);
    FUZZ_CHECK(r0_host == exp0 && r1_host == exp1);
}

// ----------------------------------------------------------------------------
// Track G: Wave D Mode 2 (4B.4 Global Q_gamma, 4B.1 3-Route Stage 3b, 4B.2 s_4-FWHT)
// ----------------------------------------------------------------------------
struct SparseOracleCtx {
    size_t S = 0u;
    const std::vector<uint8_t>* truth = nullptr;
    uint32_t E = 0u;
    uint32_t recovered = 0u;
    std::vector<uint8_t> seen;
};

void on_sparse_oracle_recover(void* user_ctx,
                              uint64_t seq,
                              const uint8_t* data,
                              size_t packet_bytes) noexcept {
    auto* ctx = static_cast<SparseOracleCtx*>(user_ctx);
    FUZZ_CHECK(data != nullptr && packet_bytes == ctx->S && seq < ctx->E);
    FUZZ_CHECK(ctx->seen.size() == ctx->E && ctx->seen[static_cast<size_t>(seq)] == 0u);
    FUZZ_CHECK(std::memcmp(data, ctx->truth->data() + static_cast<size_t>(seq) * ctx->S, ctx->S) == 0);
    ctx->seen[static_cast<size_t>(seq)] = 1u;
    ++ctx->recovered;
}

void check_outer_sentinels(const std::vector<uint8_t>& buf,
                           size_t off,
                           size_t span,
                           uint8_t sentinel) noexcept {
    for (size_t i = 0u; i < off; ++i) {
        FUZZ_CHECK(buf[i] == sentinel);
    }
    for (size_t i = off + span; i < buf.size(); ++i) {
        FUZZ_CHECK(buf[i] == sentinel);
    }
}

void fuzz_wave_d_mode2(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;
    const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    const uint64_t salt = fdp.ConsumeIntegral<uint64_t>();
    const StreamParityField field =
        fdp.ConsumeBool() ? StreamParityField::GF16 : StreamParityField::GF32;

    if (sub == 0u) {
        // G0 (4B.4): Global rolling Q_gamma (W >= 1024, plane_stride <= 8192):
        //   - Out-of-order leaf arrival (slot_q == 15 BEFORE slot_q == 0..14!)
        //   - Dead-lane slot_q == 15 damaged leaves
        //   - Live set_verify_wire_consistency false -> true -> false -> true mid-stream toggle
        //   - Speculative EvictionTx rollback preserving intact global-coord IFFT4 leaves!
        StreamConfig cfg{};
        cfg.window_size = 1024u;
        static constexpr size_t kSs[] = {1u, 17u, 64u, 257u, 1408u};
        cfg.packet_bytes = fdp.PickValueInArray(kSs);
        cfg.parity_field = field;
        cfg.chunk_schedule =
            fdp.ConsumeBool() ? StreamChunkSchedule::Flat256 : StreamChunkSchedule::DyadicRamp;
        cfg.max_chunk_size = 256u;
        cfg.decoder_history_windows = fdp.ConsumeBool() ? 1u : 2u;
        cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();
        cfg.verify_wire_consistency = false;

        const size_t S = cfg.packet_bytes;
        const size_t wire = stream_repair_wire_bytes(S, field);
        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        Workspace dws(StreamDecoder::required_workspace_bytes(cfg));
        Workspace dscr(StreamDecoder::required_scratch_bytes(cfg));
        StreamEncoder enc;
        StreamDecoder dec;
        SeqRecoverCtx rec{salt, S, {}};
        FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
        FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

        constexpr uint64_t kTotal = 1088u;
        std::vector<uint8_t> pkt(S);
        std::vector<uint8_t> rbuf(wire);
        // Drop 4 packets across distinct leaves: leaf 1 damaged with slot_q==15 PRESENT (arrives first!),
        // leaf 32 (512..527) damaged with dead-lane slot_q==15 DROPPED, and post-slide leaf 65 damaged!
        const uint64_t drop0 = 16u + 3u;     // leaf 1 damaged (slot 15 arrives first!)
        const uint64_t drop1 = 16u + 11u;    // leaf 1 second drop
        const uint64_t drop2 = 512u + 15u;   // mid-window dead-lane slot_q == 15 drop!
        const uint64_t drop3 = 1040u + 5u;   // post-slide drop
        auto is_drop = [&](uint64_t s) noexcept {
            return s == drop0 || s == drop1 || s == drop2 || s == drop3;
        };

        // Feed encoder in causal order; feed decoder with slot_q == 15 BEFORE slot_q == 0..14
        // on leaves 0..3 and 64..67 to exercise global-coord IFFT4 out-of-order leaf completion!
        for (uint64_t leaf = 0u; leaf < kTotal; leaf += 16u) {
            for (uint64_t q = 0u; q < 16u; ++q) {
                const uint64_t s = leaf + q;
                fill_seq_packet(s, salt, pkt.data(), S);
                FUZZ_CHECK(enc.add_source_packet(s, ConstByteSpan{pkt.data(), S}) == Status::Ok);
            }
            const bool rev_15_first = (leaf < 64u || leaf >= 1024u);
            if (rev_15_first) {
                const uint64_t s15 = leaf + 15u;
                if (!is_drop(s15)) {
                    fill_seq_packet(s15, salt, pkt.data(), S);
                    FUZZ_CHECK(dec.add_source_packet(s15, ConstByteSpan{pkt.data(), S}, dscr) ==
                               Status::Ok);
                }
                for (uint64_t q = 0u; q < 15u; ++q) {
                    const uint64_t s = leaf + q;
                    if (!is_drop(s)) {
                        fill_seq_packet(s, salt, pkt.data(), S);
                        FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr) ==
                                   Status::Ok);
                    }
                }
            } else {
                for (uint64_t q = 0u; q < 16u; ++q) {
                    const uint64_t s = leaf + q;
                    if (!is_drop(s)) {
                        fill_seq_packet(s, salt, pkt.data(), S);
                        FUZZ_CHECK(dec.add_source_packet(s, ConstByteSpan{pkt.data(), S}, dscr) ==
                                   Status::Ok);
                    }
                }
            }

            // Mid-stream repairs & live verify_wire_consistency toggle false -> true -> false -> true!
            if (leaf == 512u) {
                // Emit 3 repairs while drop0..drop2 are in-window -> triggers Q_gamma cancel + recover!
                for (uint32_t r = 0u; r < 3u; ++r) {
                    RepairHeader rh{};
                    FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire}, rh, escr) == Status::Ok);
                    FUZZ_CHECK(dec.add_repair_packet(rh, ConstByteSpan{rbuf.data(), wire}, dscr) ==
                               Status::Ok);
                }
                FUZZ_CHECK(dec.has_source_packet(drop0) && dec.has_source_packet(drop1) &&
                           dec.has_source_packet(drop2));
                // Toggle verify_wire_consistency: false -> true (rejects 1-bit flipped dup & bad all-known!)
                FUZZ_CHECK(!dec.verify_wire_consistency());
                FUZZ_CHECK(dec.set_verify_wire_consistency(true) == Status::Ok);
                FUZZ_CHECK(dec.verify_wire_consistency());
                std::vector<uint8_t> flip(S);
                fill_seq_packet(512u, salt, flip.data(), S);
                flip[0] ^= 0x01u;
                FUZZ_CHECK(dec.add_source_packet(512u, ConstByteSpan{flip.data(), S}, dscr) ==
                           Status::InvalidArgument);
                RepairHeader akh{};
                FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire}, akh, escr) == Status::Ok);
                rbuf[0] ^= 0x01u;
                FUZZ_CHECK(dec.add_repair_packet(akh, ConstByteSpan{rbuf.data(), wire}, dscr) ==
                           Status::InvalidArgument);
                // Toggle back to false -> accepts/drops dup & all-known without error!
                FUZZ_CHECK(dec.set_verify_wire_consistency(false) == Status::Ok);
                FUZZ_CHECK(!dec.verify_wire_consistency());
                FUZZ_CHECK(dec.add_source_packet(512u, ConstByteSpan{flip.data(), S}, dscr) ==
                           Status::Ok);
                FUZZ_CHECK(dec.add_repair_packet(akh, ConstByteSpan{rbuf.data(), wire}, dscr) ==
                           Status::Ok);
                // Intact global-coord IFFT4 leaf 512..527 must still unpack exact original bytes!
                std::vector<uint8_t> chk(S, 0u);
                fill_seq_packet(512u, salt, pkt.data(), S);
                FUZZ_CHECK(dec.copy_source_packet(512u, ByteSpan{chk.data(), S}) == Status::Ok);
                FUZZ_CHECK(chk == pkt);
            }
        }

        // Recover drop3 with a clean repair across the slid Q_gamma window!
        RepairHeader rh_end{};
        FUZZ_CHECK(enc.emit_repair(ByteSpan{rbuf.data(), wire}, rh_end, escr) == Status::Ok);
        FUZZ_CHECK(dec.add_repair_packet(rh_end, ConstByteSpan{rbuf.data(), wire}, dscr) == Status::Ok);
        FUZZ_CHECK(dec.has_source_packet(drop3) && rec.seqs.size() == 4u);

        // Final toggle false -> true (completes full false -> true -> false -> true lifecycle!)
        FUZZ_CHECK(dec.set_verify_wire_consistency(true) == Status::Ok);
        FUZZ_CHECK(dec.verify_wire_consistency());
        {
            std::vector<uint8_t> flip_end(S);
            fill_seq_packet(1056u, salt, flip_end.data(), S);
            flip_end[0] ^= 0x01u;
            FUZZ_CHECK(dec.add_source_packet(1056u, ConstByteSpan{flip_end.data(), S}, dscr) ==
                       Status::InvalidArgument);
        }

        // Speculative EvictionTx rollback + positive control under global Q_gamma via degree-1 odd-S bad padding!
        // Ingest true seq 1088 into enc and advance window to [1056, 1089) so clean_ev natively covers
        // exact 1 unknown (seq 1088 -> triggers speculative eviction of seq 64 when history_windows == 1).
        // First submit slack-corrupted bad_rbuf -> InvalidArgument + rollback; then submit clean_rbuf -> Ok + recovery!
        if ((S & 1u) != 0u || (field == StreamParityField::GF32 && (S & 3u) != 0u)) {
            fill_seq_packet(kTotal, salt, pkt.data(), S);
            FUZZ_CHECK(enc.add_source_packet(kTotal, ConstByteSpan{pkt.data(), S}) == Status::Ok);
            FUZZ_CHECK(enc.advance_window(1056u) == Status::Ok);
            RepairHeader clean_ev{};
            std::vector<uint8_t> clean_rbuf(wire, 0u);
            FUZZ_CHECK(enc.emit_repair(ByteSpan{clean_rbuf.data(), wire}, clean_ev, escr) == Status::Ok);
            FUZZ_CHECK(clean_ev.win_start == 1056u && clean_ev.win_end_exclusive == kTotal + 1u);

            std::vector<uint8_t> bad_rbuf = clean_rbuf;
            const size_t l_bytes = stream_plane_bytes(S, field);
            const size_t last_k = l_bytes - 1u;
            if (field == StreamParityField::GF16) {
                const uint16_t x_r = omega16(static_cast<uint16_t>(clean_ev.repair_coord));
                const uint16_t y_u = stream_source_elem_gf16(kTotal);
                const uint16_t inv_d = gf16_inv(static_cast<uint16_t>(x_r ^ y_u));
                const uint16_t prod = gf16_mul(gf16_pack(0u, 0x80u), inv_d);
                bad_rbuf[last_k] ^= gf16_lo(prod);
                bad_rbuf[l_bytes + last_k] ^= gf16_hi(prod);
            } else {
                const uint32_t x_r = omega32(clean_ev.repair_coord);
                const uint32_t y_u = stream_source_elem_gf32(kTotal);
                const uint32_t inv_d = gf32_inv(x_r ^ y_u);
                const uint32_t prod = gf32_mul(gf32_pack4(0u, 0u, 0u, 0x80u), inv_d);
                bad_rbuf[last_k] ^= gf32_byte(prod, 0u);
                bad_rbuf[l_bytes + last_k] ^= gf32_byte(prod, 1u);
                bad_rbuf[2u * l_bytes + last_k] ^= gf32_byte(prod, 2u);
                bad_rbuf[3u * l_bytes + last_k] ^= gf32_byte(prod, 3u);
            }
            FUZZ_CHECK(dec.add_repair_packet(clean_ev, ConstByteSpan{bad_rbuf.data(), wire}, dscr) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(rec.seqs.size() == 4u && !dec.has_source_packet(kTotal));
            // Retained intact global-coord IFFT4 leaves must remain bit-exact after EvictionTx rollback!
            std::vector<uint8_t> chk(S, 0u);
            fill_seq_packet(1056u, salt, pkt.data(), S);
            FUZZ_CHECK(dec.copy_source_packet(1056u, ByteSpan{chk.data(), S}) == Status::Ok);
            FUZZ_CHECK(chk == pkt);
            if (cfg.decoder_history_windows == 1u) {
                fill_seq_packet(64u, salt, pkt.data(), S);
                FUZZ_CHECK(dec.copy_source_packet(64u, ByteSpan{chk.data(), S}) == Status::Ok);
                FUZZ_CHECK(chk == pkt);
            }
            // Positive control: clean_rbuf with identical clean_ev MUST recover seq 1088 bit-exact!
            FUZZ_CHECK(dec.add_repair_packet(clean_ev, ConstByteSpan{clean_rbuf.data(), wire}, dscr) ==
                       Status::Ok);
            FUZZ_CHECK(rec.seqs.size() == 5u && dec.has_source_packet(kTotal));
            fill_seq_packet(kTotal, salt, pkt.data(), S);
            FUZZ_CHECK(dec.copy_source_packet(kTotal, ByteSpan{chk.data(), S}) == Status::Ok);
            FUZZ_CHECK(chk == pkt);
        }
        return;
    }

    if (sub == 1u) {
        // G1 (4B.1 Route 1): Adaptive V_b + pure-XOR shared-coset derivative F'_u(y)
        //   (b = 4 E = 40, b >= 5 E = 600 shared V_b coset, AND contiguous x E = 512!)
        const uint8_t variant = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
        const uint32_t E = (variant == 0u) ? 40u : ((variant == 1u) ? 600u : 512u);
        const uint32_t x_start =
            (variant == 2u)
                ? ((field == StreamParityField::GF32) ? kStreamGf32AnchorBit : 0x8000u)
                : E;
        const size_t S = (variant == 0u) ? fdp.ConsumeIntegralInRange<size_t>(1u, 33u)
                                         : fdp.ConsumeIntegralInRange<size_t>(1u, 8u);
        const size_t l_bytes = stream_plane_bytes(S, field);
        const size_t wire = stream_repair_wire_bytes(S, field);

        StreamConfig cfg{};
        cfg.window_size = (E <= 64u) ? 64u : 1024u;
        cfg.packet_bytes = S;
        cfg.parity_field = field;
        cfg.decoder_max_active_repairs = E * 2u;

        // Build sparse ground truth (8 non-zero random packets out of E) so exact Cauchy oracle
        // generation takes < 15 us while StreamDecoder solves the FULL E x E dense system!
        std::vector<uint8_t> truth(static_cast<size_t>(E) * S, 0u);
        uint32_t nz_idx[8]{};
        for (uint32_t k = 0u; k < 8u; ++k) {
            nz_idx[k] = fdp.ConsumeIntegralInRange<uint32_t>(0u, E - 1u);
            fill_seq_packet(static_cast<uint64_t>(nz_idx[k]) + 1u, salt ^ (uint64_t{k} << 40u),
                            truth.data() + static_cast<size_t>(nz_idx[k]) * S, S);
        }
        // Deduplicate nz_idx so each non-zero source is summed exactly once!
        std::sort(nz_idx, nz_idx + 8u);
        const size_t n_nz = static_cast<size_t>(std::unique(nz_idx, nz_idx + 8u) - nz_idx);

        std::vector<RepairHeader> hs(E);
        std::vector<uint8_t> rbuf(static_cast<size_t>(E) * wire, 0u);
        std::vector<const uint8_t*> ptrs(E);
        std::vector<size_t> szs(E, wire);
        const uint16_t rflags = stream_parity_field_flags(field);
        for (uint32_t a = 0u; a < E; ++a) {
            hs[a] = RepairHeader{0u, E, a, x_start + a, rflags, 0u};
            uint8_t* dst = rbuf.data() + static_cast<size_t>(a) * wire;
            ptrs[a] = dst;
            if (field == StreamParityField::GF16) {
                const uint16_t x_r = omega16(static_cast<uint16_t>(hs[a].repair_coord));
                for (size_t u = 0u; u < n_nz; ++u) {
                    const uint32_t j = nz_idx[u];
                    const uint8_t* pkt = truth.data() + static_cast<size_t>(j) * S;
                    const uint16_t y_j = stream_source_elem_gf16(j);
                    const uint16_t inv_d = gf16_inv(static_cast<uint16_t>(x_r ^ y_j));
                    for (size_t k = 0u; k < l_bytes; ++k) {
                        const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                        const uint8_t b1 = (l_bytes + k < S) ? pkt[l_bytes + k] : uint8_t{0u};
                        const uint16_t prod = gf16_mul(gf16_pack(b0, b1), inv_d);
                        dst[k] ^= gf16_lo(prod);
                        dst[l_bytes + k] ^= gf16_hi(prod);
                    }
                }
            } else {
                const uint32_t x_r = omega32(hs[a].repair_coord);
                for (size_t u = 0u; u < n_nz; ++u) {
                    const uint32_t j = nz_idx[u];
                    const uint8_t* pkt = truth.data() + static_cast<size_t>(j) * S;
                    const uint32_t y_j = stream_source_elem_gf32(j);
                    const uint32_t inv_d = gf32_inv(x_r ^ y_j);
                    for (size_t k = 0u; k < l_bytes; ++k) {
                        const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                        const uint8_t b1 = (l_bytes + k < S) ? pkt[l_bytes + k] : uint8_t{0u};
                        const uint8_t b2 = (2u * l_bytes + k < S) ? pkt[2u * l_bytes + k] : uint8_t{0u};
                        const uint8_t b3 = (3u * l_bytes + k < S) ? pkt[3u * l_bytes + k] : uint8_t{0u};
                        const uint32_t prod = gf32_mul(gf32_pack4(b0, b1, b2, b3), inv_d);
                        dst[k] ^= gf32_byte(prod, 0u);
                        dst[l_bytes + k] ^= gf32_byte(prod, 1u);
                        dst[2u * l_bytes + k] ^= gf32_byte(prod, 2u);
                        dst[3u * l_bytes + k] ^= gf32_byte(prod, 3u);
                    }
                }
            }
        }

        const size_t dws_req = StreamDecoder::required_workspace_bytes(cfg);
        const size_t dsc_req = StreamDecoder::required_scratch_bytes(cfg);
        const size_t off = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> ws_mem(dws_req + 64u, 0xCCu);
        std::vector<uint8_t> sc_mem(dsc_req + 64u, 0xA5u);
        Workspace dws = Workspace::from_external(ws_mem.data() + off, dws_req);
        Workspace dscr = Workspace::from_external(sc_mem.data() + off, dsc_req);
        SparseOracleCtx octx{S, &truth, E, 0u, std::vector<uint8_t>(E, 0u)};
        StreamDecoder dec;
        FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_sparse_oracle_recover, &octx}) ==
                   Status::Ok);
        FUZZ_CHECK(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), E, dscr) == Status::Ok);
        FUZZ_CHECK(octx.recovered == E && dec.active_equation_count() == 0u);
        FUZZ_CHECK(dws.heap_allocations() == 0u && dscr.heap_allocations() == 0u);
        check_outer_sentinels(ws_mem, off, dws_req, 0xCCu);
        check_outer_sentinels(sc_mem, off, dsc_req, 0xA5u);
        return;
    }

    if (sub == 2u) {
        // G2 (4B.1 Route 2 s_4-Quotient SparsePayloadTree + 4B.2 s_4-FWHT at E >= 1024):
        //   Covers BOTH GF16 and GF32, aligned & +7 unaligned, 32768 rollover, and odd S!
        static constexpr uint32_t kEs[] = {1024u, 1040u, 1088u};
        static constexpr uint64_t kBases[] = {0u, 7u, 32700u};
        const uint32_t E = fdp.PickValueInArray(kEs);
        const uint64_t base_seq = fdp.PickValueInArray(kBases);
        const uint32_t skip_rep = fdp.ConsumeIntegralInRange<uint32_t>(0u, 11u);
        const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 17u);

        StreamConfig cfg{};
        cfg.window_size = 2048u;
        cfg.packet_bytes = S;
        cfg.parity_field = field;
        cfg.decoder_max_active_repairs = E * 2u;
        cfg.key_seed = fdp.ConsumeIntegral<uint32_t>();

        const size_t wire = stream_repair_wire_bytes(S, field);
        Workspace ews(StreamEncoder::required_workspace_bytes(cfg));
        Workspace escr(StreamEncoder::required_scratch_bytes(cfg));
        const size_t dws_req = StreamDecoder::required_workspace_bytes(cfg);
        const size_t dsc_req = StreamDecoder::required_scratch_bytes(cfg);
        const size_t off = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> ws_mem(dws_req + 64u, 0xCCu);
        std::vector<uint8_t> sc_mem(dsc_req + 64u, 0xA5u);
        Workspace dws = Workspace::from_external(ws_mem.data() + off, dws_req);
        Workspace dscr = Workspace::from_external(sc_mem.data() + off, dsc_req);

        StreamEncoder enc;
        StreamDecoder dec;
        SeqRecoverCtx rec{salt, S, {}};
        FUZZ_CHECK(enc.reset(cfg, ews) == Status::Ok);
        FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_seq_recover, &rec}) == Status::Ok);

        std::vector<uint8_t> pkt(S);
        for (uint32_t i = 0u; i < E; ++i) {
            fill_seq_packet(base_seq + i, salt, pkt.data(), S);
            FUZZ_CHECK(enc.add_source_packet(base_seq + i, ConstByteSpan{pkt.data(), S}) == Status::Ok);
        }
        std::vector<uint8_t> dummy(wire);
        RepairHeader dh{};
        for (uint32_t k = 0u; k < skip_rep; ++k) {
            FUZZ_CHECK(enc.emit_repair(ByteSpan{dummy.data(), wire}, dh, escr) == Status::Ok);
        }
        std::vector<RepairHeader> hs(E);
        std::vector<uint8_t> rbuf(static_cast<size_t>(E) * wire);
        std::vector<uint8_t*> outp(E);
        std::vector<const uint8_t*> ptrs(E);
        std::vector<size_t> szs(E, wire);
        for (uint32_t k = 0u; k < E; ++k) {
            outp[k] = rbuf.data() + static_cast<size_t>(k) * wire;
            ptrs[k] = outp[k];
        }
        FUZZ_CHECK(enc.emit_repair_batch(E, outp.data(), hs.data(), escr) == Status::Ok);
        FUZZ_CHECK(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), E, dscr) == Status::Ok);
        FUZZ_CHECK(rec.seqs.size() == E && dec.active_equation_count() == 0u);
        FUZZ_CHECK(dws.heap_allocations() == 0u && dscr.heap_allocations() == 0u);
        check_outer_sentinels(ws_mem, off, dws_req, 0xCCu);
        check_outer_sentinels(sc_mem, off, dsc_req, 0xA5u);
        return;
    }

    // G3 (4B.1 Route 3 GF16 Factored V_15 = V_8 x V_7 + 4B.2 E = 2048 scattered):
    //   1/4 sampled (guarded on remaining_bytes) so smoke stays fast while blitz exercises E = 2048 bursts!
    if (fdp.remaining_bytes() == 0u || (fdp.ConsumeIntegral<uint8_t>() & 0x03u) != 0u) {
        return;
    }
    constexpr uint32_t E = 2048u;
    const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 4u);
    StreamConfig cfg{};
    cfg.window_size = 2048u;
    cfg.packet_bytes = S;
    cfg.parity_field = StreamParityField::GF16;
    cfg.decoder_max_active_repairs = E * 2u;

    const size_t wire = stream_repair_wire_bytes(S, StreamParityField::GF16);
    const size_t l_bytes = stream_plane_bytes(S, StreamParityField::GF16);
    std::vector<uint8_t> truth(static_cast<size_t>(E) * S, 0u);
    uint32_t nz_idx[4]{};
    for (uint32_t k = 0u; k < 4u; ++k) {
        nz_idx[k] = fdp.ConsumeIntegralInRange<uint32_t>(0u, E - 1u);
        fill_seq_packet(static_cast<uint64_t>(nz_idx[k]) + 1u, salt ^ (uint64_t{k} << 36u),
                        truth.data() + static_cast<size_t>(nz_idx[k]) * S, S);
    }
    std::sort(nz_idx, nz_idx + 4u);
    const size_t n_nz = static_cast<size_t>(std::unique(nz_idx, nz_idx + 4u) - nz_idx);

    // 1 repair per distinct V_4 coset (`x = 0x8000 + 16*a + (a & 15)`) -> K_x4 = 2048 > 320
    // guarantees Route 3 GF16 V_8 x V_7 factored transform AND 4B.2 E=2048 scattered FWHT!
    std::vector<RepairHeader> hs(E);
    std::vector<uint8_t> rbuf(static_cast<size_t>(E) * wire, 0u);
    std::vector<const uint8_t*> ptrs(E);
    std::vector<size_t> szs(E, wire);
    for (uint32_t a = 0u; a < E; ++a) {
        const uint32_t coord = 0x8000u + a * 16u + (a & 15u);
        hs[a] = RepairHeader{0u, E, a, coord, 0u, 0u};
        uint8_t* dst = rbuf.data() + static_cast<size_t>(a) * wire;
        ptrs[a] = dst;
        const uint16_t x_r = omega16(static_cast<uint16_t>(coord));
        for (size_t u = 0u; u < n_nz; ++u) {
            const uint32_t j = nz_idx[u];
            const uint8_t* pkt = truth.data() + static_cast<size_t>(j) * S;
            const uint16_t y_j = stream_source_elem_gf16(j);
            const uint16_t inv_d = gf16_inv(static_cast<uint16_t>(x_r ^ y_j));
            for (size_t k = 0u; k < l_bytes; ++k) {
                const uint8_t b0 = (k < S) ? pkt[k] : uint8_t{0u};
                const uint8_t b1 = (l_bytes + k < S) ? pkt[l_bytes + k] : uint8_t{0u};
                const uint16_t prod = gf16_mul(gf16_pack(b0, b1), inv_d);
                dst[k] ^= gf16_lo(prod);
                dst[l_bytes + k] ^= gf16_hi(prod);
            }
        }
    }

    const size_t dws_req = StreamDecoder::required_workspace_bytes(cfg);
    const size_t dsc_req = StreamDecoder::required_scratch_bytes(cfg);
    const size_t off = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
    std::vector<uint8_t> ws_mem(dws_req + 64u, 0xCCu);
    std::vector<uint8_t> sc_mem(dsc_req + 64u, 0xA5u);
    Workspace dws = Workspace::from_external(ws_mem.data() + off, dws_req);
    Workspace dscr = Workspace::from_external(sc_mem.data() + off, dsc_req);
    SparseOracleCtx octx{S, &truth, E, 0u, std::vector<uint8_t>(E, 0u)};
    StreamDecoder dec;
    FUZZ_CHECK(dec.reset(cfg, dws, StreamRecoverCallback{&on_sparse_oracle_recover, &octx}) ==
               Status::Ok);
    FUZZ_CHECK(dec.add_repair_batch(hs.data(), ptrs.data(), szs.data(), E, dscr) == Status::Ok);
    FUZZ_CHECK(octx.recovered == E && dec.active_equation_count() == 0u);
    FUZZ_CHECK(dws.heap_allocations() == 0u && dscr.heap_allocations() == 0u);
    check_outer_sentinels(ws_mem, off, dws_req, 0xCCu);
    check_outer_sentinels(sc_mem, off, dsc_req, 0xA5u);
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
    const uint8_t track = fdp.ConsumeIntegralInRange<uint8_t>(0u, 13u);
    if (track <= 2u) {
        fuzz_clean_stream(fdp);
    } else if (track <= 4u) {
        fuzz_adversarial_stream(fdp);
    } else if (track == 5u) {
        fuzz_full_chunk256_and_coset_lru(fdp);
    } else if (track <= 7u) {
        fuzz_hankel_and_persistent_rref(fdp);
    } else if (track <= 9u) {
        fuzz_wave_c25_mode2_paths(fdp);
    } else if (track <= 11u) {
        fuzz_wave_c45_mode2_blindspots(fdp);
    } else {
        fuzz_wave_d_mode2(fdp);
    }
    return 0;
}
