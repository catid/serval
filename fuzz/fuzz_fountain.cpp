// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Mode 1 FountainEncoder + FountainDecoder end-to-end.
// Covers:
//   - K in [1, 512], S in [1, 1024] (odd, aligned, boundary sizes)
//   - All 3 FountainCachePolicy values (Full, NoDfs, Minimal) + cross-policy bit equality
//   - Arbitrary FountainConfig regime/cache/parallelism knobs + deterministic ParallelForFn
//   - Streaming add_source_packet/finalize_source vs bulk encode_block
//   - emit_repair, emit_repair_planes, emit_repair_batch, emit_repair_set across
//     Tier 1 / Tier 2 / Tier 3 coordinates up to UINT32_MAX
//   - M1-Var header framing round-trips
//   - Arbitrary packet loss, late-join (e_0 == K), straddling blocks, duplicates,
//     odd-S slack bytes, malformed/out-of-horizon packet IDs, and one-shot decode_block
// Enforces bit-exact memcmp == 0 on every valid K-packet decode and zero crashes/UB/leaks.

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "serval.hpp"

namespace {

[[noreturn]] void fuzz_fail(const char* expr, int line) noexcept {
    std::fprintf(stderr, "fuzz_fountain invariant violation at line %d: %s\n", line, expr);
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

uint32_t pick_k(FuzzedDataProvider& fdp) noexcept {
    static constexpr uint32_t kEdges[] = {
        1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u,
        255u, 256u, 257u, 384u, 511u, 512u,
    };
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    if (mode == 0u) {
        return fdp.PickValueInArray(kEdges);
    }
    if (mode <= 2u) {
        return fdp.ConsumeIntegralInRange<uint32_t>(1u, 64u);
    }
    return fdp.ConsumeIntegralInRange<uint32_t>(65u, 512u);
}

size_t pick_s(FuzzedDataProvider& fdp) noexcept {
    static constexpr size_t kEdges[] = {
        1u, 2u, 3u, 4u, 5u, 7u, 8u, 13u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u,
        255u, 256u, 257u, 511u, 512u, 1023u, 1024u,
    };
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    if (mode == 0u) {
        return fdp.PickValueInArray(kEdges);
    }
    if (mode <= 2u) {
        return fdp.ConsumeIntegralInRange<size_t>(1u, 256u);
    }
    return fdp.ConsumeIntegralInRange<size_t>(257u, 1024u);
}

serval::FountainConfig pick_config(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;
    FountainConfig cfg{};
    static constexpr uint32_t kThresh[] = {
        FountainConfig::kAutoThreshold, 0u, 1u, 2u, 4u, 8u, 16u, 32u, 64u,
    };
    static constexpr uint32_t kDenseMin[] = {0u, 1u, 2u, 4u, 8u, 16u, 64u, 1000u};
    static constexpr uint32_t kSparseDir[] = {0u, 1u, 2u, 4u, 8u, 32u};
    static constexpr uint32_t kCacheRows[] = {0u, 1u, 2u, 4u, 8u, 16u, 32u, 64u, 256u, 1000u};
    static constexpr size_t kWorkBytes[] = {0u, 64u, 1024u, 16384u, 256u * 1024u};
    static constexpr size_t kSlabBytes[] = {64u, 128u, 256u, 512u};

    cfg.direct_cauchy_max_erasures = fdp.PickValueInArray(kThresh);
    cfg.residual_fastpath_max_erasures = fdp.PickValueInArray(kThresh);
    cfg.dense_block_min_packets = fdp.PickValueInArray(kDenseMin);
    cfg.sparse_direct_max_count = fdp.PickValueInArray(kSparseDir);
    cfg.single_emit_cache_rows = fdp.PickValueInArray(kCacheRows);
    cfg.parallel_min_work_bytes = fdp.PickValueInArray(kWorkBytes);
    cfg.parallel_min_slab_bytes = fdp.PickValueInArray(kSlabBytes);
    cfg.max_parallel_threads = fdp.ConsumeIntegralInRange<uint32_t>(0u, 4u);
    return cfg;
}

serval::FountainCachePolicy pick_policy(FuzzedDataProvider& fdp) noexcept {
    const uint8_t p = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
    return static_cast<serval::FountainCachePolicy>(p);
}

uint32_t pick_repair_index(FuzzedDataProvider& fdp, uint32_t K, uint32_t max_r) noexcept {
    const uint32_t T = serval::FountainEncoder::domain_size(K);
    const uint8_t band = fdp.ConsumeIntegralInRange<uint8_t>(0u, 6u);
    switch (band) {
        case 0u:  // Tier 1 / early Block 1
            return fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(max_r - 1u, 255u));
        case 1u: {  // Straddling Tier 1 -> Tier 2 boundary (coord 256)
            const uint32_t base = (T < 256u) ? (256u - T) : 0u;
            const uint32_t lo = (base >= 8u) ? (base - 8u) : 0u;
            const uint32_t hi = std::min<uint32_t>(max_r - 1u, base + 64u);
            return fdp.ConsumeIntegralInRange<uint32_t>(lo, hi);
        }
        case 2u:  // Tier 2 cosets
            return fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(max_r - 1u, 65535u));
        case 3u: {  // Straddling Tier 2 -> Tier 3 boundary (coord 65536)
            const uint32_t base = (T < 65536u) ? (65536u - T) : 0u;
            const uint32_t lo = (base >= 16u) ? (base - 16u) : 0u;
            const uint32_t hi = std::min<uint32_t>(max_r - 1u, base + 128u);
            return fdp.ConsumeIntegralInRange<uint32_t>(lo, hi);
        }
        case 4u: {  // Near UINT32_MAX horizon
            const uint32_t lo = (max_r > 256u) ? (max_r - 256u) : 0u;
            return fdp.ConsumeIntegralInRange<uint32_t>(lo, max_r - 1u);
        }
        case 5u: {  // Specific dense block in Tier 3
            const uint32_t blk = fdp.ConsumeIntegralInRange<uint32_t>(1u, 200u);
            const uint64_t r = static_cast<uint64_t>(blk) * T +
                               fdp.ConsumeIntegralInRange<uint32_t>(0u, T - 1u);
            return (r < max_r) ? static_cast<uint32_t>(r) : (max_r - 1u);
        }
        default:
            return fdp.ConsumeIntegralInRange<uint32_t>(0u, max_r - 1u);
    }
}

void fuzz_adversarial_mode1(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 32u);
    const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 128u);
    const FountainConfig cfg = pick_config(fdp);

    // Invalid policy enum rejection without mutating encoder or workspace.
    const uint8_t bad_p_raw = fdp.ConsumeIntegralInRange<uint8_t>(3u, 255u);
    const auto bad_policy = static_cast<FountainCachePolicy>(bad_p_raw);
    FUZZ_CHECK(FountainEncoder::required_workspace_bytes(K, S, cfg, bad_policy) == 0u);
    FUZZ_CHECK(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, bad_policy) == 0u);

    const size_t enc_req = FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Full);
    FUZZ_CHECK(enc_req > 0u);
    Workspace enc_ws(enc_req);
    FountainEncoder enc;
    FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, bad_policy) == Status::InvalidArgument);
    FUZZ_CHECK(!enc.initialized());
    FUZZ_CHECK(enc_ws.used() == 0u);

    // Undersized workspace rejection (64 B is strictly smaller than 4 quarter-plane rows).
    {
        Workspace tiny_ws(64u);
        FUZZ_CHECK(enc.reset(K, S, tiny_ws, cfg, FountainCachePolicy::Full) ==
                   Status::WorkspaceTooSmall);
        FUZZ_CHECK(!enc.initialized());
    }

    // Overflowing config slab bytes rejection (leaves encoder & workspace untouched).
    FountainConfig bad_cfg = cfg;
    bad_cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max() - 5u;
    FUZZ_CHECK(FountainEncoder::required_workspace_bytes(K, S, bad_cfg, FountainCachePolicy::Full) == 0u);
    FUZZ_CHECK(enc.reset(K, S, enc_ws, bad_cfg, FountainCachePolicy::Full) == Status::InvalidArgument);
    FUZZ_CHECK(!enc.initialized());
    FUZZ_CHECK(enc_ws.used() == 0u);

    // Valid encoder, attempt emit before finalize.
    enc_ws.reset();
    FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
    const size_t scr_req =
        FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Minimal);
    Workspace scr_ws(scr_req);
    std::vector<uint8_t> tmp(FountainEncoder::max_repair_wire_bytes(S), 0u);
    FUZZ_CHECK(enc.emit_repair(0u, ByteSpan{tmp.data(), tmp.size()}, scr_ws) ==
               Status::InvalidArgument);

    // Feed arbitrary packet IDs / lengths into FountainDecoder.
    const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
    FUZZ_CHECK(dec_req > 0u);
    Workspace dec_ws(dec_req);
    FountainDecoder dec;
    FUZZ_CHECK(dec.reset(K, S, dec_ws, cfg) == Status::Ok);

    const uint32_t max_r = FountainEncoder::max_repair_count(K);
    const uint32_t ops = fdp.ConsumeIntegralInRange<uint32_t>(1u, 48u);
    for (uint32_t i = 0u; i < ops && fdp.remaining_bytes() > 0u; ++i) {
        uint32_t pid = 0u;
        const uint8_t pid_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u);
        if (pid_mode == 0u) {
            pid = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
        } else if (pid_mode == 1u) {
            pid = K + fdp.ConsumeIntegralInRange<uint32_t>(0u, 64u);
        } else if (pid_mode == 2u) {
            // Invalid out-of-horizon packet ID when K < T.
            pid = (K + max_r > K) ? (K + max_r) : std::numeric_limits<uint32_t>::max();
        } else {
            pid = fdp.ConsumeIntegral<uint32_t>();
        }

        const size_t len = fdp.ConsumeIntegralInRange<size_t>(0u, S + 8u);
        std::vector<uint8_t> pkt(len);
        if (len > 0u) {
            fill_deterministic_packet(pkt.data(), len, fdp.ConsumeIntegral<uint64_t>());
        }
        const Status st = dec.add_packet(
            pid,
            (len == 0u && fdp.ConsumeBool()) ? ConstByteSpan{} : ConstByteSpan{pkt.data(), pkt.size()});
        if (!FountainEncoder::is_valid_packet_id(K, pid)) {
            FUZZ_CHECK(st == Status::CapacityExceeded || st == Status::InvalidArgument);
        }
    }

    std::vector<std::vector<uint8_t>> out_bufs(K, std::vector<uint8_t>(S, 0u));
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_bufs[i].data();
    }
    const Status dst = dec.decode(out_ptrs.data());
    if (!dec.can_decode()) {
        FUZZ_CHECK(dst == Status::NeedMorePackets);
    } else {
        FUZZ_CHECK(dst == Status::Ok);
    }
}

void fuzz_end_to_end_mode1(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint32_t K = pick_k(fdp);
    const size_t S = pick_s(fdp);
    const FountainConfig cfg = pick_config(fdp);
    const FountainCachePolicy primary_policy = pick_policy(fdp);
    const FountainCachePolicy alt_policy =
        static_cast<FountainCachePolicy>((static_cast<uint8_t>(primary_policy) + 1u) % 3u);
    const uint32_t max_r = FountainEncoder::max_repair_count(K);
    const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

    const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    SyncParallelCtx pctx{num_threads, fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                           : ParallelForFn{};

    // Generate deterministic K source packets (first packet mixes direct fuzzer bytes).
    const uint64_t data_seed = fdp.ConsumeIntegral<uint64_t>();
    std::vector<uint8_t> src_storage(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* row = src_storage.data() + static_cast<size_t>(i) * S;
        fill_deterministic_packet(row, S, data_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
        src_ptrs[i] = row;
    }
    if (fdp.remaining_bytes() > 0u) {
        const size_t inject = std::min<size_t>(S, std::min<size_t>(16u, fdp.remaining_bytes()));
        const std::vector<uint8_t> raw_patch = fdp.ConsumeBytes<uint8_t>(inject);
        if (!raw_patch.empty()) {
            std::memcpy(src_storage.data(), raw_patch.data(), raw_patch.size());
        }
    }

    // Exact-sized workspace tests workspace accounting under ASan redzones.
    const size_t enc_req = FountainEncoder::required_workspace_bytes(K, S, cfg, primary_policy);
    FUZZ_CHECK(enc_req > 0u);
    Workspace enc_ws(enc_req);
    FountainEncoder enc;
    FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, primary_policy) == Status::Ok);
    FUZZ_CHECK(enc.cache_policy() == primary_policy);

    // Choose streaming ingestion (sequential or shuffled) vs bulk encode_block.
    if (fdp.ConsumeBool()) {
        std::vector<uint32_t> order(K);
        std::iota(order.begin(), order.end(), 0u);
        if (fdp.ConsumeBool() && K > 1u) {
            uint64_t shuf_seed = fdp.ConsumeIntegral<uint64_t>();
            for (uint32_t i = K - 1u; i > 0u; --i) {
                const uint32_t j = static_cast<uint32_t>(splitmix64(shuf_seed) % (i + 1u));
                std::swap(order[i], order[j]);
            }
        }
        for (uint32_t idx : order) {
            FUZZ_CHECK(enc.add_source_packet(idx, ConstByteSpan{src_ptrs[idx], S}) == Status::Ok);
        }
        // Duplicate & OOB sanity checks before finalize.
        FUZZ_CHECK(enc.add_source_packet(order[0], ConstByteSpan{src_ptrs[order[0]], S}) ==
                   Status::DuplicatePacket);
        FUZZ_CHECK(enc.add_source_packet(K, ConstByteSpan{src_ptrs[0], S}) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(enc.finalize_source(pfor) == Status::Ok);
    } else {
        FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);
    }
    FUZZ_CHECK(enc.finalized());

    // Choose loss pattern: zero-loss, partial loss, or full late-join (e_0 == K).
    uint32_t e0 = 0u;
    const uint8_t loss_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u);
    if (loss_mode == 0u) {
        e0 = 0u;
    } else if (loss_mode == 1u) {
        e0 = K;  // Late-join: zero source packets!
    } else if (loss_mode == 2u) {
        e0 = fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min<uint32_t>(K, 16u));
    } else {
        e0 = fdp.ConsumeIntegralInRange<uint32_t>(1u, K);
    }

    // Pick which e0 source indices are lost.
    std::vector<uint32_t> perm(K);
    std::iota(perm.begin(), perm.end(), 0u);
    {
        uint64_t loss_seed = fdp.ConsumeIntegral<uint64_t>();
        for (uint32_t i = K - 1u; i > 0u; --i) {
            const uint32_t j = static_cast<uint32_t>(splitmix64(loss_seed) % (i + 1u));
            std::swap(perm[i], perm[j]);
        }
    }
    std::vector<uint8_t> lost(K, 0u);
    for (uint32_t i = 0u; i < e0; ++i) {
        lost[perm[i]] = 1u;
    }

    // Choose distinct repair indices (e0 + optional surplus up to +4).
    const uint32_t surplus = fdp.ConsumeIntegralInRange<uint32_t>(0u, 4u);
    const uint32_t total_repairs = e0 + surplus;
    std::vector<uint32_t> repair_indices;
    repair_indices.reserve(total_repairs);

    const uint8_t pattern = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    if (total_repairs > 0u) {
        if (pattern == 0u) {
            // Contiguous batch starting at a fuzzed offset (exercises emit_repair_batch + Regime B).
            const uint32_t max_start = (max_r > total_repairs) ? (max_r - total_repairs) : 0u;
            uint32_t start = pick_repair_index(fdp, K, max_r);
            if (start > max_start) {
                start = max_start;
            }
            for (uint32_t i = 0u; i < total_repairs; ++i) {
                repair_indices.push_back(start + i);
            }
        } else if (pattern == 1u) {
            // Straddling two blocks (dense + sparse -> exercises Hybrid B+C).
            const uint32_t half = total_repairs / 2u;
            const uint32_t b1_max = (max_r > half + 1u) ? (max_r - half - 1u) : 0u;
            uint32_t start1 = pick_repair_index(fdp, K, max_r);
            if (start1 > b1_max) {
                start1 = b1_max;
            }
            for (uint32_t i = 0u; i < half; ++i) {
                repair_indices.push_back(start1 + i);
            }
            uint64_t rng = fdp.ConsumeIntegral<uint64_t>();
            while (repair_indices.size() < total_repairs) {
                uint32_t cand = pick_repair_index(fdp, K, max_r);
                while (std::find(repair_indices.begin(), repair_indices.end(), cand) !=
                       repair_indices.end()) {
                    cand = static_cast<uint32_t>(splitmix64(rng) % max_r);
                }
                repair_indices.push_back(cand);
            }
        } else {
            // Fully scattered across Tiers 1/2/3 up to UINT32_MAX.
            uint64_t rng = fdp.ConsumeIntegral<uint64_t>();
            for (uint32_t i = 0u; i < total_repairs; ++i) {
                uint32_t cand = (i < 8u && fdp.remaining_bytes() > 0u)
                                    ? pick_repair_index(fdp, K, max_r)
                                    : static_cast<uint32_t>(splitmix64(rng) % max_r);
                while (std::find(repair_indices.begin(), repair_indices.end(), cand) !=
                       repair_indices.end()) {
                    cand = (cand + 1u < max_r) ? (cand + 1u) : 0u;
                }
                repair_indices.push_back(cand);
            }
        }
    }

    // Emit repairs via fuzzed choice of emit_repair / emit_repair_batch / emit_repair_set.
    std::vector<uint8_t> repair_storage(static_cast<size_t>(total_repairs) * max_wire, 0xCCu);
    std::vector<uint8_t*> repair_ptrs(total_repairs);
    std::vector<size_t> repair_lens(total_repairs, 0u);
    for (uint32_t i = 0u; i < total_repairs; ++i) {
        repair_ptrs[i] = repair_storage.data() + static_cast<size_t>(i) * max_wire;
        repair_lens[i] = FountainEncoder::repair_wire_bytes_for_index(S, K, repair_indices[i]);
        FUZZ_CHECK(repair_lens[i] > 0u && repair_lens[i] <= max_wire);
    }

    const size_t emit_scr_req =
        FountainEncoder::required_emit_scratch_bytes(K, S, num_threads, primary_policy);
    const size_t set_scr_req =
        (total_repairs > 0u)
            ? FountainEncoder::required_emit_set_scratch_bytes(K, S, total_repairs, num_threads)
            : 64u;
    const size_t scr_req = std::max(emit_scr_req, set_scr_req);
    FUZZ_CHECK(scr_req > 0u);
    Workspace scratch_ws(scr_req);

    if (total_repairs > 0u) {
        const uint8_t emit_api = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
        if (emit_api == 0u && pattern == 0u) {
            FUZZ_CHECK(enc.emit_repair_batch(
                           repair_indices[0], total_repairs, repair_ptrs.data(), scratch_ws, pfor) ==
                       Status::Ok);
        } else if (emit_api == 1u) {
            // Include an optional duplicate index in emit_repair_set to verify duplicate parity.
            std::vector<uint32_t> set_idx = repair_indices;
            std::vector<uint8_t> dup_buf(max_wire, 0xEEu);
            std::vector<uint8_t*> set_ptrs = repair_ptrs;
            const bool add_dup = fdp.ConsumeBool();
            if (add_dup) {
                set_idx.push_back(repair_indices[0]);
                set_ptrs.push_back(dup_buf.data());
                const size_t dup_req = FountainEncoder::required_emit_set_scratch_bytes(
                    K, S, static_cast<uint32_t>(set_idx.size()), num_threads);
                if (dup_req > scratch_ws.capacity()) {
                    FUZZ_CHECK(scratch_ws.ensure(dup_req));
                }
            }
            FUZZ_CHECK(enc.emit_repair_set(
                           set_idx.data(),
                           static_cast<uint32_t>(set_idx.size()),
                           set_ptrs.data(),
                           scratch_ws,
                           pfor) == Status::Ok);
            if (add_dup) {
                FUZZ_CHECK(std::memcmp(dup_buf.data(), repair_ptrs[0], repair_lens[0]) == 0);
            }
        } else {
            for (uint32_t i = 0u; i < total_repairs; ++i) {
                size_t written = 0u;
                FUZZ_CHECK(enc.emit_repair(
                               repair_indices[i],
                               ByteSpan{repair_ptrs[i], max_wire},
                               scratch_ws,
                               &written) == Status::Ok);
                FUZZ_CHECK(written == repair_lens[i]);
            }
        }

        // Cross-check emit_repair_planes against repair_ptrs[0] on the first emitted repair.
        {
            const size_t L = quarter_plane_bytes(S);
            std::vector<uint8_t> pbuf(4u * L, 0xBBu);
            QuarterPlaneView view{};
            for (size_t q = 0u; q < 4u; ++q) {
                view.plane[q] = pbuf.data() + q * L;
            }
            view.plane_bytes = L;
            view.stride_bytes = L;
            FUZZ_CHECK(enc.emit_repair_planes(repair_indices[0], view, scratch_ws) == Status::Ok);
            std::vector<uint8_t> packed(repair_lens[0], 0u);
            fountain_pack_from_planes(
                view.plane[0], view.plane[1], view.plane[2], view.plane[3], S, repair_lens[0], packed.data());
            FUZZ_CHECK(std::memcmp(packed.data(), repair_ptrs[0], repair_lens[0]) == 0);
        }

        // Cross-policy bit-exactness check (Full vs NoDfs vs Minimal) on sampled repairs!
        if (K <= 128u || fdp.ConsumeBool()) {
            const size_t alt_req = FountainEncoder::required_workspace_bytes(K, S, cfg, alt_policy);
            FUZZ_CHECK(alt_req > 0u);
            Workspace alt_ws(alt_req);
            FountainEncoder alt_enc;
            FUZZ_CHECK(alt_enc.reset(K, S, alt_ws, cfg, alt_policy) == Status::Ok);
            FUZZ_CHECK(alt_enc.cache_policy() == alt_policy);
            FUZZ_CHECK(alt_enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);

            const size_t alt_scr_req =
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, alt_policy);
            Workspace alt_scr(alt_scr_req);
            const uint32_t check_n = std::min<uint32_t>(total_repairs, 4u);
            std::vector<uint8_t> cmp_buf(max_wire, 0u);
            for (uint32_t i = 0u; i < check_n; ++i) {
                size_t w2 = 0u;
                FUZZ_CHECK(alt_enc.emit_repair(
                               repair_indices[i],
                               ByteSpan{cmp_buf.data(), max_wire},
                               alt_scr,
                               &w2) == Status::Ok);
                FUZZ_CHECK(w2 == repair_lens[i]);
                FUZZ_CHECK(std::memcmp(cmp_buf.data(), repair_ptrs[i], repair_lens[i]) == 0);
            }
        }
    }

    // Assemble received packet stream (surviving sources + repairs) with M1-Var header round-trip.
    struct RxPkt {
        uint32_t packet_id = 0u;
        const uint8_t* ptr = nullptr;
        size_t len = 0u;
    };
    std::vector<RxPkt> rx;
    rx.reserve(K + surplus);

    const uint32_t block_id = fdp.ConsumeIntegral<uint32_t>();
    // Optional padded buffer for odd-S slack safety verification on surviving sources / Tier-1 repairs.
    const bool test_odd_slack = ((S & 3u) != 0u) && fdp.ConsumeBool();
    std::vector<uint8_t> slack_storage;
    if (test_odd_slack) {
        slack_storage.assign(static_cast<size_t>(K + total_repairs) * max_wire, 0xFFu);
    }

    size_t slack_slot = 0u;
    auto push_framed = [&](uint32_t pid, const uint8_t* ptr, size_t wire_len) noexcept {
        FountainPacketHeader hdr{};
        FUZZ_CHECK(FountainPacketHeader::make(block_id, pid, K, S, hdr));
        std::array<uint8_t, FountainPacketHeader::kMaxCompactBytes> wire_hdr{};
        size_t hw = 0u;
        FUZZ_CHECK(hdr.serialize_compact(ByteSpan{wire_hdr.data(), wire_hdr.size()}, hw) ==
                   Status::Ok);
        FountainPacketHeader parsed{};
        size_t hc = 0u;
        FUZZ_CHECK(FountainPacketHeader::deserialize_compact(
                       ConstByteSpan{wire_hdr.data(), hw}, parsed, hc) == Status::Ok);
        FUZZ_CHECK(hc == hw && parsed.block_id == block_id && parsed.packet_id == pid &&
                   parsed.k == K && parsed.payload_bytes == S);

        if (test_odd_slack && wire_len == S && S < max_wire) {
            uint8_t* dst = slack_storage.data() + slack_slot * max_wire;
            ++slack_slot;
            std::memcpy(dst, ptr, S);
            // Bytes [S, max_wire) remain 0xFF: decoder MUST ignore slack bytes!
            rx.push_back(RxPkt{parsed.packet_id, dst, max_wire});
        } else {
            rx.push_back(RxPkt{parsed.packet_id, ptr, wire_len});
        }
    };

    for (uint32_t i = 0u; i < K; ++i) {
        if (!lost[i]) {
            push_framed(i, src_ptrs[i], S);
        }
    }
    for (uint32_t i = 0u; i < total_repairs; ++i) {
        const uint32_t pid = FountainEncoder::repair_packet_id(K, repair_indices[i]);
        FUZZ_CHECK(pid == K + repair_indices[i]);
        push_framed(pid, repair_ptrs[i], repair_lens[i]);
    }

    // Shuffle arrival order deterministically.
    if (rx.size() > 1u) {
        uint64_t rx_seed = fdp.ConsumeIntegral<uint64_t>();
        for (size_t i = rx.size() - 1u; i > 0u; --i) {
            const size_t j = static_cast<size_t>(splitmix64(rx_seed) % (i + 1u));
            std::swap(rx[i], rx[j]);
        }
    }

    // Decode via stateful add_packet + decode OR one-shot decode_block.
    const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, num_threads);
    FUZZ_CHECK(dec_req > 0u);
    Workspace dec_ws(dec_req);
    FountainDecoder dec;

    std::vector<uint8_t> out_storage(static_cast<size_t>(K) * S, 0x5Au);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_storage.data() + static_cast<size_t>(i) * S;
    }

    if (fdp.ConsumeBool()) {
        // Stateful add_packet + decode (with optional duplicate & malformed injection).
        FUZZ_CHECK(dec.reset(K, S, dec_ws, cfg) == Status::Ok);
        for (size_t i = 0u; i < rx.size(); ++i) {
            const Status ast = dec.add_packet(rx[i].packet_id, ConstByteSpan{rx[i].ptr, rx[i].len});
            FUZZ_CHECK(ast == Status::Ok);
            if (i == 0u && rx[0].packet_id < K) {
                FUZZ_CHECK(dec.add_packet(rx[0].packet_id, ConstByteSpan{rx[0].ptr, rx[0].len}) ==
                           Status::DuplicatePacket);
            }
            if (i + 1u < K && !dec.can_decode() && i == 0u) {
                FUZZ_CHECK(dec.decode(out_ptrs.data(), pfor) == Status::NeedMorePackets);
            }
        }
        // Inject an invalid out-of-horizon packet ID and a wrong-size packet; must not break state!
        if (K < FountainEncoder::domain_size(K)) {
            const uint32_t bad_pid = K + max_r;
            FUZZ_CHECK(dec.add_packet(bad_pid, ConstByteSpan{src_ptrs[0], S}) ==
                       Status::CapacityExceeded);
        }
        if (S > 1u) {
            FUZZ_CHECK(dec.add_packet(0u, ConstByteSpan{src_ptrs[0], S - 1u}) ==
                       Status::InvalidSize);
        }
        FUZZ_CHECK(dec.can_decode());
        FUZZ_CHECK(dec.decode(out_ptrs.data(), pfor) == Status::Ok);
    } else {
        // One-shot decode_block (with explicit lens or nullptr canonical lens).
        std::vector<uint32_t> ids(rx.size());
        std::vector<const uint8_t*> ptrs(rx.size());
        std::vector<size_t> lens(rx.size());
        for (size_t i = 0u; i < rx.size(); ++i) {
            ids[i] = rx[i].packet_id;
            ptrs[i] = rx[i].ptr;
            lens[i] = rx[i].len;
        }
        const bool pass_null_lens = (!test_odd_slack) && fdp.ConsumeBool();
        FUZZ_CHECK(dec.decode_block(
                       K,
                       S,
                       ids.data(),
                       ptrs.data(),
                       pass_null_lens ? nullptr : lens.data(),
                       static_cast<uint32_t>(rx.size()),
                       out_ptrs.data(),
                       dec_ws,
                       pfor,
                       cfg) == Status::Ok);
    }

    // Bit-exact reconstruction verification across ALL K source packets!
    for (uint32_t i = 0u; i < K; ++i) {
        FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
    }
    FUZZ_CHECK(dec.last_stats().k == K);
    FUZZ_CHECK(dec.last_stats().lost_source_count == e0);
    FUZZ_CHECK(dec.last_stats().repair_used_count == e0);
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
                std::fprintf(stderr, "fuzz_fountain: host does not support SERVAL_FUZZ_ISA=%s\n", env);
                std::abort();
            }
            return;
        }
    }
    std::fprintf(stderr, "fuzz_fountain: unknown SERVAL_FUZZ_ISA=%s\n", env);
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
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 9u);
    if (mode == 0u) {
        fuzz_adversarial_mode1(fdp);
    } else {
        fuzz_end_to_end_mode1(fdp);
    }
    return 0;
}
