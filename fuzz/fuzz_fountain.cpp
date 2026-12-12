// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Mode 1 FountainEncoder + FountainDecoder end-to-end (Wave A/B/B-3D/C-2.5/C-4/C-4.5/D).
// Covers:
//   - Track 0 (Adversarial): invalid policies/configs, tight/undersized/0-scratch
//     batch & mixed-tier set preflight, malformed/duplicate/out-of-horizon IDs
//   - Track 1 (General E2E): K in [1, 512], S in [1, 1024], all 3 FountainCachePolicy
//     values, streaming vs bulk encode, all mutable + const emit_repair* APIs,
//     M1-Var framing, odd-S slack immunity, HWM bounds, stateful decode + decode_block +
//     FountainDecoder::decode_block_stateless (unaligned prefix, exact/-1B workspace)
//   - Track 2 (Multi-Radix DFS + L3 Frontier + Horizon 0xFFFFFFFF + Const Parity)
//   - Track 3 (Wave B Decoder Regimes: Midpoint RegimeC_Sparse + R2-U4 4-Boundary Fusion)
//   - Track 4 (Wave C-2.5 W-1 Encoder & W-2 Decoder Fastpaths)
//   - Track 5 (Wave C-4 + C-4.5 + a63-7 7C Blind-Spot Closure):
//     5a: BUG-01 post-decode_block detached sentinel (ws destruction, move, cross-decoder reuse)
//     5b: #3.1 required_disjoint_decode_block_workspace_bytes sizing + live 1T/4T HWM & tight fits
//     5c: BUG-07 backward-seek sequential DFS continuation (emit_repair & planes + 0xFFFFFFFF wrap)
//     5d: S in {8191, 8192, 8193} vertical slabs + constrained-scratch borrowed-survivor overlap
//         (SerialDescMemmove, SerialAscMemmove, StripeStage, SelfMemmove, T5-P0-1 guard)
//     5e: NoDfs 0->1->0 real std::thread concurrent const emission + S=4096 even->odd tensor rebase
//     5f: K in {2049, 4096, 4097} + sampled K in {16385, 32769, 65537} Tier32 2D Cantor q=11..16
//     5g: In-process Scalar vs host-ISA differential parity on Mode 1 encode & decode regimes
//   - Track 6 (Wave D Mode 1):
//     6a: F3-Alt incremental_epoch_rebase (Full/NoDfs/Minimal multi-epoch, straddles, reset, move)
//     6b: F2-A FountainRandomRepairIndex (Balanced/Fast/Compact, bit-exact vs emit_repair, planes,
//         atomic init rollback, cross-encoder re-init rollback, concurrent std::thread const emit)
//     6c: F1-A1 ragged dyadic non-pow2 K in (T/2, 7T/8] & F1-A2 Radix-4 supernode scattered decode
//     6d: 7.4a verify_extra_packet (canonical-K arrival-order invariance, displaced surplus, 1-bit
//         flip deterministic catch, error precedence, odd-S slack, concurrent const verify)
//     6e: 7.5a FountainDecodePlan (all scalar regimes, left-to-right scan precedence, multi-stripe
//         different S, nullable surviving outputs, survivor in-place/swap aliasing, concurrent decode)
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
#include <thread>
#include <utility>
#include <vector>

#include "serval.hpp"

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
namespace serval::detail {
void fountain_diag_set_enabled(bool enabled) noexcept;
void fountain_diag_reset() noexcept;
uint64_t fountain_diag_get(uint32_t id) noexcept;
}  // namespace serval::detail
#endif

namespace {

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
constexpr uint32_t kDiagMidpointBypass = 7u;
constexpr uint32_t kDiagMidpointParScalar = 15u;
constexpr uint32_t kDiagRegbFused4B = 17u;
constexpr uint32_t kDiagLastBypassDualPacked = 26u;

struct ScopedFountainDiag {
    ScopedFountainDiag() noexcept {
        serval::detail::fountain_diag_reset();
        serval::detail::fountain_diag_set_enabled(true);
    }
    ~ScopedFountainDiag() noexcept {
        serval::detail::fountain_diag_set_enabled(false);
        serval::detail::fountain_diag_reset();
    }
    ScopedFountainDiag(const ScopedFountainDiag&) = delete;
    ScopedFountainDiag& operator=(const ScopedFountainDiag&) = delete;
};
#endif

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
    bool high_worker_ids = false;  // Supplies contract-valid worker_ids near num_threads - 1!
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
        const uint32_t wid = ctx->high_worker_ids
                                 ? static_cast<uint32_t>(workers - 1u - idx)
                                 : static_cast<uint32_t>(idx);
        task(task_ctx, wid, lo, lo + len);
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

void check_all_filled(const uint8_t* p, size_t n, uint8_t val) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        FUZZ_CHECK(p[i] == val);
    }
}

serval::FountainDecodeStats make_stats_sentinel() noexcept {
    serval::FountainDecodeStats s{};
    s.regime = serval::FountainDecodeRegime::RegimeC_Sparse;
    s.active_tier = serval::Tier::Tier32;
    s.k = 0xDEADBEEFu;
    s.domain_t = 0x11223344u;
    s.lost_source_count = 0x55667788u;
    s.repair_used_count = 0x99AABBCCu;
    s.dense_block_count = 0x13579BDFu;
    s.sparse_repair_count = 0x2468ACE0u;
    s.max_coord = 0xCAFEBABEu;
    return s;
}

bool stats_equal(const serval::FountainDecodeStats& a,
                 const serval::FountainDecodeStats& b) noexcept {
    return a.regime == b.regime &&
           a.active_tier == b.active_tier &&
           a.k == b.k &&
           a.domain_t == b.domain_t &&
           a.lost_source_count == b.lost_source_count &&
           a.repair_used_count == b.repair_used_count &&
           a.dense_block_count == b.dense_block_count &&
           a.sparse_repair_count == b.sparse_repair_count &&
           a.max_coord == b.max_coord;
}

// ----------------------------------------------------------------------------
// Track 0: Adversarial Configs, Tight/0-Scratch Emit, Mixed-Tier Preflight,
//          Const Emit & Stateless Decode Error Contracts
// ----------------------------------------------------------------------------
void fuzz_adversarial_mode1(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 32u);
    const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 128u);
    const FountainConfig cfg = pick_config(fdp);
    const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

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

    // Valid encoder: attempt mutable & const emit before finalize.
    enc_ws.reset();
    FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
    const size_t scr_req =
        FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u);
    Workspace scr_ws(scr_req);
    std::vector<uint8_t> tmp(max_wire, 0xA5u);
    FUZZ_CHECK(enc.emit_repair(0u, ByteSpan{tmp.data(), tmp.size()}, scr_ws) ==
               Status::InvalidArgument);
    FUZZ_CHECK(std::as_const(enc).emit_repair(0u, ByteSpan{tmp.data(), tmp.size()}, scr_ws) ==
               Status::InvalidArgument);
    check_all_filled(tmp.data(), tmp.size(), 0xA5u);

    // Finalize encoder so we can hammer 0-scratch / tight-scratch emit_repair_batch
    // and mixed-tier emit_repair_set (both mutable and const) atomicity!
    std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
        fill_deterministic_packet(row, S, fdp.ConsumeIntegral<uint64_t>() ^ i);
        src_ptrs[i] = row;
    }
    FUZZ_CHECK(enc.encode_block(src_ptrs.data()) == Status::Ok);

    const uint32_t max_r = FountainEncoder::max_repair_count(K);
    const FountainEncoder& cenc = enc;
    const Tier tier_before = cenc.active_tier();
    const uint64_t emitted_before = cenc.emitted_repairs();

    // 0-scratch and tight-scratch const & mutable emit_repair_batch / mixed-tier emit_repair_set!
    {
        Workspace zero_ws;
        const size_t tight_cap = fdp.ConsumeIntegralInRange<size_t>(0u, (scr_req > 0u) ? (scr_req - 1u) : 0u);
        std::vector<uint8_t> tight_backing(tight_cap + 1u, 0xCCu);
        Workspace tight_ws = Workspace::from_external(tight_backing.data(), tight_cap);
        const Workspace::Mark tight_mark = tight_ws.mark();

        // Mixed-tier indices: Tier 1 (0), Tier 2 (256), Tier 3 (65536), near horizon (max_r - 1).
        std::array<uint32_t, 4u> mixed_idx = {
            0u,
            std::min<uint32_t>(256u, max_r - 1u),
            std::min<uint32_t>(65536u, max_r - 1u),
            max_r - 1u,
        };
        std::array<size_t, 4u> batch_lens{};
        std::array<size_t, 4u> mixed_lens{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            batch_lens[i] = FountainEncoder::repair_wire_bytes_for_index(S, K, i);
            mixed_lens[i] = FountainEncoder::repair_wire_bytes_for_index(S, K, mixed_idx[i]);
        }

        // Compute exact reference bytes up front so tight-Ok outcomes are checked bit-exact!
        std::vector<uint8_t> ref_batch_flat(4u * max_wire, 0x11u);
        std::vector<uint8_t> ref_mixed_flat(4u * max_wire, 0x22u);
        std::array<uint8_t*, 4u> ref_batch_ptrs = {
            ref_batch_flat.data() + 0u * max_wire,
            ref_batch_flat.data() + 1u * max_wire,
            ref_batch_flat.data() + 2u * max_wire,
            ref_batch_flat.data() + 3u * max_wire,
        };
        std::array<uint8_t*, 4u> ref_mixed_ptrs = {
            ref_mixed_flat.data() + 0u * max_wire,
            ref_mixed_flat.data() + 1u * max_wire,
            ref_mixed_flat.data() + 2u * max_wire,
            ref_mixed_flat.data() + 3u * max_wire,
        };
        FUZZ_CHECK(cenc.emit_repair_batch(0u, 4u, ref_batch_ptrs.data(), scr_ws) == Status::Ok);
        FUZZ_CHECK(cenc.emit_repair_set(mixed_idx.data(), 4u, ref_mixed_ptrs.data(), scr_ws) ==
                   Status::Ok);

        std::vector<uint8_t> out_flat(4u * max_wire, 0x77u);
        std::array<uint8_t*, 4u> out_ptrs = {
            out_flat.data() + 0u * max_wire,
            out_flat.data() + 1u * max_wire,
            out_flat.data() + 2u * max_wire,
            out_flat.data() + 3u * max_wire,
        };

        // 1. 0-scratch nonempty batch failure atomicity on BOTH const & mutable encoders!
        const Status b0_const = cenc.emit_repair_batch(0u, 4u, out_ptrs.data(), zero_ws);
        if (K == 1u) {
            FUZZ_CHECK(b0_const == Status::Ok);
            for (uint32_t i = 0u; i < 4u; ++i) {
                FUZZ_CHECK(std::memcmp(out_ptrs[i], ref_batch_ptrs[i], batch_lens[i]) == 0);
            }
        } else {
            FUZZ_CHECK(b0_const == Status::WorkspaceTooSmall);
            check_all_filled(out_flat.data(), out_flat.size(), 0x77u);
        }
        std::fill(out_flat.begin(), out_flat.end(), uint8_t{0x77u});
        const Status b0_mut = enc.emit_repair_batch(0u, 4u, out_ptrs.data(), zero_ws);
        if (K == 1u) {
            FUZZ_CHECK(b0_mut == Status::Ok);
            for (uint32_t i = 0u; i < 4u; ++i) {
                FUZZ_CHECK(std::memcmp(out_ptrs[i], ref_batch_ptrs[i], batch_lens[i]) == 0);
            }
        } else {
            FUZZ_CHECK(b0_mut == Status::WorkspaceTooSmall);
            check_all_filled(out_flat.data(), out_flat.size(), 0x77u);
            FUZZ_CHECK(enc.active_tier() == tier_before && enc.emitted_repairs() == emitted_before);
        }

        // 2. Deterministic 0-capacity mixed-tier emit_repair_set on BOTH const & mutable encoders!
        {
            const Tier t_z0 = enc.active_tier();
            const uint64_t e_z0 = enc.emitted_repairs();
            std::fill(out_flat.begin(), out_flat.end(), uint8_t{0x77u});
            const Status s0_c = cenc.emit_repair_set(mixed_idx.data(), 4u, out_ptrs.data(), zero_ws);
            if (K == 1u) {
                FUZZ_CHECK(s0_c == Status::Ok);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    FUZZ_CHECK(std::memcmp(out_ptrs[i], ref_mixed_ptrs[i], mixed_lens[i]) == 0);
                }
            } else {
                FUZZ_CHECK(s0_c == Status::WorkspaceTooSmall);
                check_all_filled(out_flat.data(), out_flat.size(), 0x77u);
            }
            FUZZ_CHECK(enc.active_tier() == t_z0 && enc.emitted_repairs() == e_z0);

            std::fill(out_flat.begin(), out_flat.end(), uint8_t{0x77u});
            const Status s0_m = enc.emit_repair_set(mixed_idx.data(), 4u, out_ptrs.data(), zero_ws);
            if (K == 1u) {
                FUZZ_CHECK(s0_m == Status::Ok);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    FUZZ_CHECK(std::memcmp(out_ptrs[i], ref_mixed_ptrs[i], mixed_lens[i]) == 0);
                }
            } else {
                FUZZ_CHECK(s0_m == Status::WorkspaceTooSmall);
                check_all_filled(out_flat.data(), out_flat.size(), 0x77u);
                FUZZ_CHECK(enc.active_tier() == t_z0 && enc.emitted_repairs() == e_z0);
            }
        }

        // 3. Tight external scratch on BOTH const & mutable mixed-tier emit_repair_set
        //    (snapshot telemetry BEFORE each call to catch any mutation during either overload!).
        {
            const Tier c_tier_pre = enc.active_tier();
            const uint64_t c_emit_pre = enc.emitted_repairs();
            std::fill(out_flat.begin(), out_flat.end(), uint8_t{0x77u});
            const Status s_tight_c = cenc.emit_repair_set(mixed_idx.data(), 4u, out_ptrs.data(), tight_ws);
            if (s_tight_c == Status::Ok) {
                FUZZ_CHECK(K == 1u || tight_cap > 0u);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    FUZZ_CHECK(std::memcmp(out_ptrs[i], ref_mixed_ptrs[i], mixed_lens[i]) == 0);
                }
            } else {
                FUZZ_CHECK(s_tight_c == Status::WorkspaceTooSmall);
                check_all_filled(out_flat.data(), out_flat.size(), 0x77u);
            }
            FUZZ_CHECK(enc.active_tier() == c_tier_pre && enc.emitted_repairs() == c_emit_pre);
            FUZZ_CHECK(tight_ws.mark().offset == tight_mark.offset &&
                       tight_ws.mark().generation == tight_mark.generation);

            const Tier mut_tier_pre = enc.active_tier();
            const uint64_t mut_emit_pre = enc.emitted_repairs();
            std::fill(out_flat.begin(), out_flat.end(), uint8_t{0x77u});
            const Status s_tight_m = enc.emit_repair_set(mixed_idx.data(), 4u, out_ptrs.data(), tight_ws);
            if (s_tight_m == Status::Ok) {
                FUZZ_CHECK(K == 1u || tight_cap > 0u);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    FUZZ_CHECK(std::memcmp(out_ptrs[i], ref_mixed_ptrs[i], mixed_lens[i]) == 0);
                }
            } else {
                FUZZ_CHECK(s_tight_m == Status::WorkspaceTooSmall);
                check_all_filled(out_flat.data(), out_flat.size(), 0x77u);
                FUZZ_CHECK(enc.active_tier() == mut_tier_pre && enc.emitted_repairs() == mut_emit_pre);
            }
            FUZZ_CHECK(tight_ws.mark().offset == tight_mark.offset &&
                       tight_ws.mark().generation == tight_mark.generation);
        }

        // 3. Empty count == 0 emit_repair_set / batch MUST succeed without bumping active_tier or emitted_repairs.
        const Tier t_z = enc.active_tier();
        const uint64_t e_z = enc.emitted_repairs();
        FUZZ_CHECK(cenc.emit_repair_set(nullptr, 0u, nullptr, zero_ws) == Status::Ok);
        FUZZ_CHECK(enc.emit_repair_set(nullptr, 0u, nullptr, zero_ws) == Status::Ok);
        FUZZ_CHECK(cenc.emit_repair_batch(0u, 0u, nullptr, zero_ws) == Status::Ok);
        FUZZ_CHECK(enc.emit_repair_batch(0u, 0u, nullptr, zero_ws) == Status::Ok);
        FUZZ_CHECK(enc.active_tier() == t_z && enc.emitted_repairs() == e_z);

        // 4. Out-of-horizon repair index in emit_repair_set MUST fail atomically on BOTH const & mutable!
        if (max_r < std::numeric_limits<uint32_t>::max()) {
            std::array<uint32_t, 2u> oob_idx = {0u, max_r};
            std::fill(out_flat.begin(), out_flat.end(), uint8_t{0x66u});
            FUZZ_CHECK(cenc.emit_repair_set(oob_idx.data(), 2u, out_ptrs.data(), scr_ws) ==
                       Status::CapacityExceeded);
            check_all_filled(out_flat.data(), out_flat.size(), 0x66u);
            FUZZ_CHECK(enc.emit_repair_set(oob_idx.data(), 2u, out_ptrs.data(), scr_ws) ==
                       Status::CapacityExceeded);
            check_all_filled(out_flat.data(), out_flat.size(), 0x66u);
            FUZZ_CHECK(enc.active_tier() == t_z && enc.emitted_repairs() == e_z);
        }

        // 5. Warmed Full policy 0-scratch resident batch replay (when T >= 32, i.e., K >= 17)!
        const uint32_t T_adv = FountainEncoder::domain_size(K);
        if (T_adv >= 32u) {
            const size_t full_req = FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Full);
            Workspace full_ws(full_req);
            FountainEncoder full_enc;
            FUZZ_CHECK(full_enc.reset(K, S, full_ws, cfg, FountainCachePolicy::Full) == Status::Ok);
            FUZZ_CHECK(full_enc.encode_block(src_ptrs.data()) == Status::Ok);
            // Epoch 32 (coord = 2^21) satisfies should_use_epoch_rebase(log_t, 32) for ALL T >= 32!
            const uint32_t t3_start = (uint32_t{32u} << 16u) - T_adv;
            std::vector<uint8_t> w16_ref(16u * max_wire, 0x33u);
            std::vector<uint8_t> w16_res(16u * max_wire, 0x44u);
            std::array<uint8_t*, 16u> p16_ref{};
            std::array<uint8_t*, 16u> p16_res{};
            for (size_t i = 0u; i < 16u; ++i) {
                p16_ref[i] = w16_ref.data() + i * max_wire;
                p16_res[i] = w16_res.data() + i * max_wire;
            }
            const size_t full_scr_req =
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full);
            Workspace full_scr(full_scr_req);
            // Cold 16-repair Tier-3 batch warms DFS leaves in epoch 1, block 0.
            FUZZ_CHECK(full_enc.emit_repair_batch(t3_start, 16u, p16_ref.data(), full_scr) == Status::Ok);
            // Warm 0-scratch resident replay of the exact warmed leaves MUST succeed bit-exact!
            FUZZ_CHECK(full_enc.emit_repair_batch(t3_start, 16u, p16_res.data(), zero_ws) == Status::Ok);
            const size_t t3_wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, t3_start);
            for (size_t i = 0u; i < 16u; ++i) {
                FUZZ_CHECK(std::memcmp(p16_res[i], p16_ref[i], t3_wlen) == 0);
            }
            // Unwarmed block with 0 scratch MUST fail atomically with WorkspaceTooSmall!
            const Tier ft_pre = full_enc.active_tier();
            const uint64_t fe_pre = full_enc.emitted_repairs();
            std::fill(w16_res.begin(), w16_res.end(), uint8_t{0x88u});
            FUZZ_CHECK(full_enc.emit_repair_batch(t3_start + T_adv, 16u, p16_res.data(), zero_ws) ==
                       Status::WorkspaceTooSmall);
            check_all_filled(w16_res.data(), w16_res.size(), 0x88u);
            FUZZ_CHECK(full_enc.active_tier() == ft_pre && full_enc.emitted_repairs() == fe_pre);
        }
    }

    // Feed arbitrary packet IDs / lengths into FountainDecoder AND decode_block_stateless.
    const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, 1u);
    FUZZ_CHECK(dec_req > 0u);
    Workspace dec_ws(dec_req);
    FountainDecoder dec;
    FUZZ_CHECK(dec.reset(K, S, dec_ws, cfg) == Status::Ok);

    const uint32_t ops = fdp.ConsumeIntegralInRange<uint32_t>(1u, 48u);
    std::vector<uint32_t> sl_ids;
    std::vector<std::vector<uint8_t>> sl_bufs;
    std::vector<size_t> sl_lens;
    for (uint32_t i = 0u; i < ops && fdp.remaining_bytes() > 0u; ++i) {
        uint32_t pid = 0u;
        const uint8_t pid_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u);
        if (pid_mode == 0u) {
            pid = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
        } else if (pid_mode == 1u) {
            pid = K + fdp.ConsumeIntegralInRange<uint32_t>(0u, 64u);
        } else if (pid_mode == 2u) {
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
        sl_ids.push_back(pid);
        sl_lens.push_back(len);
        sl_bufs.push_back(std::move(pkt));
    }

    std::vector<std::vector<uint8_t>> out_bufs(K, std::vector<uint8_t>(S, 0x5Au));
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

    // Feed the exact same hostile packet stream to decode_block_stateless with unaligned prefix,
    // verifying full 9-field stats preservation, output preservation, and full Workspace::Mark!
    {
        const size_t prefix = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> sl_backing(dec_req + prefix + 128u, 0xCCu);
        Workspace sl_ws = Workspace::from_external(sl_backing.data(), sl_backing.size());
        uint8_t* pfx_ptr = (prefix > 0u) ? static_cast<uint8_t*>(sl_ws.alloc_bytes(prefix, 1u)) : nullptr;
        if (pfx_ptr != nullptr) {
            std::memset(pfx_ptr, 0xA5, prefix);
        }
        const Workspace::Mark mark_before = sl_ws.mark();

        for (uint32_t i = 0u; i < K; ++i) {
            std::fill(out_bufs[i].begin(), out_bufs[i].end(), uint8_t{0x5Au});
        }
        std::vector<const uint8_t*> sl_ptrs(sl_bufs.size());
        for (size_t i = 0u; i < sl_bufs.size(); ++i) {
            sl_ptrs[i] = sl_bufs[i].empty() ? nullptr : sl_bufs[i].data();
        }
        const FountainDecodeStats sentinel_stats = make_stats_sentinel();
        FountainDecodeStats stats = sentinel_stats;
        const Status sl_st = FountainDecoder::decode_block_stateless(
            K,
            S,
            sl_ids.empty() ? nullptr : sl_ids.data(),
            sl_ptrs.empty() ? nullptr : sl_ptrs.data(),
            sl_lens.empty() ? nullptr : sl_lens.data(),
            static_cast<uint32_t>(sl_ids.size()),
            out_ptrs.data(),
            sl_ws,
            ParallelForFn{},
            cfg,
            &stats);
        // Must ALWAYS rewind ws to exact entry mark (offset & generation) and preserve prefix!
        FUZZ_CHECK(sl_ws.mark().offset == mark_before.offset &&
                   sl_ws.mark().generation == mark_before.generation);
        if (pfx_ptr != nullptr) {
            check_all_filled(pfx_ptr, prefix, 0xA5u);
        }
        if (sl_st != Status::Ok) {
            FUZZ_CHECK(stats_equal(stats, sentinel_stats));
            for (uint32_t i = 0u; i < K; ++i) {
                check_all_filled(out_bufs[i].data(), S, 0x5Au);
            }
        }

        // Deterministic exact-status rollback checks (NeedMorePackets, DuplicatePacket,
        // CapacityExceeded, InvalidSize, WorkspaceTooSmall) verifying ALL 9 stats fields,
        // EVERY output byte, prefix, and Workspace::Mark stay untouched!
        auto verify_stateless_err = [&](const uint32_t* ids_p,
                                        const uint8_t* const* data_p,
                                        const size_t* lens_p,
                                        uint32_t cnt,
                                        Workspace& ws_ref,
                                        Status expected_st) noexcept {
            for (uint32_t i = 0u; i < K; ++i) {
                std::fill(out_bufs[i].begin(), out_bufs[i].end(), uint8_t{0x5Au});
            }
            const Workspace::Mark m0 = ws_ref.mark();
            FountainDecodeStats st_out = sentinel_stats;
            const Status got = FountainDecoder::decode_block_stateless(
                K, S, ids_p, data_p, lens_p, cnt, out_ptrs.data(), ws_ref, ParallelForFn{}, cfg, &st_out);
            FUZZ_CHECK(got == expected_st);
            FUZZ_CHECK(stats_equal(st_out, sentinel_stats));
            FUZZ_CHECK(ws_ref.mark().offset == m0.offset && ws_ref.mark().generation == m0.generation);
            for (uint32_t i = 0u; i < K; ++i) {
                check_all_filled(out_bufs[i].data(), S, 0x5Au);
            }
        };

        verify_stateless_err(nullptr, nullptr, nullptr, 0u, sl_ws, Status::NeedMorePackets);
        {
            const std::array<uint32_t, 2u> dup_ids = {0u, 0u};
            const std::array<const uint8_t*, 2u> dup_ptrs = {src_ptrs[0], src_ptrs[0]};
            const std::array<size_t, 2u> dup_lens = {S, S};
            verify_stateless_err(dup_ids.data(), dup_ptrs.data(), dup_lens.data(), 2u, sl_ws,
                                 Status::DuplicatePacket);
        }
        if (K < FountainEncoder::domain_size(K)) {
            const uint32_t oob_pid = K + max_r;
            verify_stateless_err(&oob_pid, &src_ptrs[0], &S, 1u, sl_ws, Status::CapacityExceeded);
        }
        if (S > 1u) {
            const uint32_t id0 = 0u;
            const size_t short_s = S - 1u;
            verify_stateless_err(&id0, &src_ptrs[0], &short_s, 1u, sl_ws, Status::InvalidSize);
        }
        {
            std::vector<uint8_t> tiny_b(64u, 0xCCu);
            Workspace tiny_ext = Workspace::from_external(tiny_b.data(), tiny_b.size());
            std::vector<uint32_t> full_ids(K);
            std::iota(full_ids.begin(), full_ids.end(), 0u);
            std::vector<size_t> full_lens(K, S);
            verify_stateless_err(full_ids.data(), src_ptrs.data(), full_lens.data(), K, tiny_ext,
                                 Status::WorkspaceTooSmall);
        }
        if (pfx_ptr != nullptr) {
            check_all_filled(pfx_ptr, prefix, 0xA5u);
        }
    }
}

// ----------------------------------------------------------------------------
// Track 1: General End-to-End (Mutable + Const Emit, All 3 Policies, Stateful
//          + decode_block + decode_block_stateless, M1-Var Framing, Odd-S Slack)
// ----------------------------------------------------------------------------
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

    // Optionally use a 0xCC-poisoned external backing arena (tests W3 uninitialized memory safety).
    const size_t enc_req = FountainEncoder::required_workspace_bytes(K, S, cfg, primary_policy);
    FUZZ_CHECK(enc_req > 0u);
    std::vector<uint8_t> ext_enc_backing;
    Workspace enc_ws;
    if (fdp.ConsumeBool()) {
        ext_enc_backing.assign(enc_req + 64u, 0xCCu);
        enc_ws = Workspace::from_external(ext_enc_backing.data(), ext_enc_backing.size());
    } else {
        FUZZ_CHECK(enc_ws.reserve(enc_req));
    }

    FountainEncoder enc;
    FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, primary_policy) == Status::Ok);
    FUZZ_CHECK(enc.cache_policy() == primary_policy);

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
        FUZZ_CHECK(enc.add_source_packet(order[0], ConstByteSpan{src_ptrs[order[0]], S}) ==
                   Status::DuplicatePacket);
        FUZZ_CHECK(enc.add_source_packet(K, ConstByteSpan{src_ptrs[0], S}) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(enc.finalize_source(pfor) == Status::Ok);
    } else {
        FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);
    }
    FUZZ_CHECK(enc.finalized());

    uint32_t e0 = 0u;
    const uint8_t loss_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u);
    if (loss_mode == 0u) {
        e0 = 0u;
    } else if (loss_mode == 1u) {
        e0 = K;  // Late-join
    } else if (loss_mode == 2u) {
        e0 = fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min<uint32_t>(K, 16u));
    } else {
        e0 = fdp.ConsumeIntegralInRange<uint32_t>(1u, K);
    }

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

    const uint32_t surplus = fdp.ConsumeIntegralInRange<uint32_t>(0u, 4u);
    const uint32_t total_repairs = e0 + surplus;
    std::vector<uint32_t> repair_indices;
    repair_indices.reserve(total_repairs);

    const uint8_t pattern = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    if (total_repairs > 0u) {
        if (pattern == 0u) {
            const uint32_t max_start = (max_r > total_repairs) ? (max_r - total_repairs) : 0u;
            uint32_t start = pick_repair_index(fdp, K, max_r);
            if (start > max_start) {
                start = max_start;
            }
            for (uint32_t i = 0u; i < total_repairs; ++i) {
                repair_indices.push_back(start + i);
            }
        } else if (pattern == 1u) {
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
    const size_t const_scr_req =
        FountainEncoder::required_const_emit_scratch_bytes(K, S, num_threads);
    const size_t set_scr_req =
        (total_repairs > 0u)
            ? FountainEncoder::required_emit_set_scratch_bytes(K, S, total_repairs, num_threads)
            : 64u;
    const size_t scr_req = std::max({emit_scr_req, const_scr_req, set_scr_req});
    FUZZ_CHECK(scr_req > 0u);
    Workspace scratch_ws(scr_req);

    if (total_repairs > 0u) {
        const bool use_const_emit = fdp.ConsumeBool();
        const uint8_t emit_api = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
        const Tier tier_pre = enc.active_tier();
        const uint64_t emitted_pre = enc.emitted_repairs();

        if (emit_api == 0u && pattern == 0u) {
            if (use_const_emit) {
                FUZZ_CHECK(std::as_const(enc).emit_repair_batch(
                               repair_indices[0], total_repairs, repair_ptrs.data(), scratch_ws, pfor) ==
                           Status::Ok);
            } else {
                FUZZ_CHECK(enc.emit_repair_batch(
                               repair_indices[0], total_repairs, repair_ptrs.data(), scratch_ws, pfor) ==
                           Status::Ok);
            }
        } else if (emit_api == 1u) {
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
            if (use_const_emit) {
                FUZZ_CHECK(std::as_const(enc).emit_repair_set(
                               set_idx.data(),
                               static_cast<uint32_t>(set_idx.size()),
                               set_ptrs.data(),
                               scratch_ws,
                               pfor) == Status::Ok);
            } else {
                FUZZ_CHECK(enc.emit_repair_set(
                               set_idx.data(),
                               static_cast<uint32_t>(set_idx.size()),
                               set_ptrs.data(),
                               scratch_ws,
                               pfor) == Status::Ok);
            }
            if (add_dup) {
                FUZZ_CHECK(std::memcmp(dup_buf.data(), repair_ptrs[0], repair_lens[0]) == 0);
            }
        } else {
            for (uint32_t i = 0u; i < total_repairs; ++i) {
                size_t written = 0u;
                const Status est = use_const_emit
                                       ? std::as_const(enc).emit_repair(
                                             repair_indices[i],
                                             ByteSpan{repair_ptrs[i], max_wire},
                                             scratch_ws,
                                             &written)
                                       : enc.emit_repair(
                                             repair_indices[i],
                                             ByteSpan{repair_ptrs[i], max_wire},
                                             scratch_ws,
                                             &written);
                FUZZ_CHECK(est == Status::Ok);
                FUZZ_CHECK(written == repair_lens[i]);
            }
        }
        if (use_const_emit) {
            FUZZ_CHECK(enc.active_tier() == tier_pre);
            FUZZ_CHECK(enc.emitted_repairs() == emitted_pre);
        }

        // Cross-check const emit_repair_planes AND const emit_repair against repair_ptrs[0]!
        {
            const size_t L = quarter_plane_bytes(S);
            std::vector<uint8_t> pbuf(4u * L, 0xBBu);
            QuarterPlaneView view{};
            for (size_t q = 0u; q < 4u; ++q) {
                view.plane[q] = pbuf.data() + q * L;
            }
            view.plane_bytes = L;
            view.stride_bytes = L;
            const Tier t_now = enc.active_tier();
            const uint64_t em_now = enc.emitted_repairs();
            FUZZ_CHECK(std::as_const(enc).emit_repair_planes(repair_indices[0], view, scratch_ws) ==
                       Status::Ok);
            FUZZ_CHECK(enc.active_tier() == t_now && enc.emitted_repairs() == em_now);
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

    // Assemble received packet stream with M1-Var header round-trip.
    struct RxPkt {
        uint32_t packet_id = 0u;
        const uint8_t* ptr = nullptr;
        size_t len = 0u;
    };
    std::vector<RxPkt> rx;
    rx.reserve(K + surplus);

    const uint32_t block_id = fdp.ConsumeIntegral<uint32_t>();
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

    if (rx.size() > 1u) {
        uint64_t rx_seed = fdp.ConsumeIntegral<uint64_t>();
        for (size_t i = rx.size() - 1u; i > 0u; --i) {
            const size_t j = static_cast<size_t>(splitmix64(rx_seed) % (i + 1u));
            std::swap(rx[i], rx[j]);
        }
    }

    const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, num_threads);
    FUZZ_CHECK(dec_req > 0u);

    std::vector<uint8_t> out_storage(static_cast<size_t>(K) * S, 0x5Au);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_storage.data() + static_cast<size_t>(i) * S;
    }

    const uint8_t dec_path = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
    FountainDecodeStats got_stats{};

    if (dec_path == 0u) {
        // Stateful add_packet + decode
        Workspace dec_ws(dec_req);
        FountainDecoder dec;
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
        FUZZ_CHECK(dec_ws.high_water_mark() <= dec_req);
        got_stats = dec.last_stats();
    } else if (dec_path == 1u) {
        // Member one-shot decode_block
        Workspace dec_ws(dec_req);
        FountainDecoder dec;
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
        got_stats = dec.last_stats();
    } else {
        // Wave B-3D static FountainDecoder::decode_block_stateless with unaligned prefix!
        const size_t prefix = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> backing(dec_req + prefix + 128u, 0xCCu);
        Workspace dec_ws = Workspace::from_external(backing.data(), backing.size());
        uint8_t* pfx = (prefix > 0u) ? static_cast<uint8_t*>(dec_ws.alloc_bytes(prefix, 1u)) : nullptr;
        if (pfx != nullptr) {
            std::memset(pfx, 0xA5, prefix);
        }
        const Workspace::Mark entry_mark = dec_ws.mark();

        std::vector<uint32_t> ids(rx.size());
        std::vector<const uint8_t*> ptrs(rx.size());
        std::vector<size_t> lens(rx.size());
        for (size_t i = 0u; i < rx.size(); ++i) {
            ids[i] = rx[i].packet_id;
            ptrs[i] = rx[i].ptr;
            lens[i] = rx[i].len;
        }
        // Optionally skip copying some surviving sources via nullptr out_src_ptrs[s].
        std::vector<uint8_t*> sl_out = out_ptrs;
        std::vector<uint8_t> skipped_surv(K, 0u);
        if (fdp.ConsumeBool()) {
            for (uint32_t i = 0u; i < K; ++i) {
                if (!lost[i] && (i & 1u) == 0u) {
                    sl_out[i] = nullptr;
                    skipped_surv[i] = 1u;
                }
            }
        }
        const bool pass_null_lens = (!test_odd_slack) && fdp.ConsumeBool();
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K,
                       S,
                       ids.data(),
                       ptrs.data(),
                       pass_null_lens ? nullptr : lens.data(),
                       static_cast<uint32_t>(rx.size()),
                       sl_out.data(),
                       dec_ws,
                       pfor,
                       cfg,
                       &got_stats) == Status::Ok);
        FUZZ_CHECK(dec_ws.mark().offset == entry_mark.offset &&
                   dec_ws.mark().generation == entry_mark.generation);
        if (pfx != nullptr) {
            check_all_filled(pfx, prefix, 0xA5u);
        }
        for (uint32_t i = 0u; i < K; ++i) {
            if (skipped_surv[i]) {
                // Skipped surviving source slot must remain untouched sentinel.
                check_all_filled(out_ptrs[i], S, 0x5Au);
                std::memcpy(out_ptrs[i], src_ptrs[i], S);
            }
        }
    }

    for (uint32_t i = 0u; i < K; ++i) {
        FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
    }
    FUZZ_CHECK(got_stats.k == K);
    FUZZ_CHECK(got_stats.lost_source_count == e0);
    FUZZ_CHECK(got_stats.repair_used_count == e0);
    FUZZ_CHECK(enc_ws.high_water_mark() <= (ext_enc_backing.empty() ? enc_req : ext_enc_backing.size()));
    FUZZ_CHECK(scratch_ws.high_water_mark() <= scratch_ws.capacity());
}

// ----------------------------------------------------------------------------
// Track 2: Multi-Radix R8/R4/R2 DFS + L3 Frontier Checkpoints + Backward /
//          Forward / Horizon 0xFFFFFFFF Replay + Const Parity + W3 Workspace Reuse
// ----------------------------------------------------------------------------
void fuzz_dfs_frontier_and_const_parity(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    static constexpr uint32_t kFrontierKs[] = {512u, 513u, 1024u, 1025u, 2048u};
    const uint32_t K = fdp.PickValueInArray(kFrontierKs);
    const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 32u);
    const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
    const uint32_t max_r = FountainEncoder::max_repair_count(K);
    const FountainCachePolicy pol = pick_policy(fdp);
    const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    SyncParallelCtx pctx{num_threads, fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                           : ParallelForFn{};

    FountainConfig cfg{};
    cfg.parallel_min_work_bytes = 0u;
    cfg.parallel_min_slab_bytes = 64u;

    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
        fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
        src_ptrs[i] = row;
    }

    // W3 Workspace reuse over 0xCC-poisoned external arena across 2 policies!
    const size_t full_req = FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Full);
    std::vector<uint8_t> arena(full_req + 64u, 0xCCu);
    Workspace ws = Workspace::from_external(arena.data(), arena.size());

    FountainEncoder enc;
    FUZZ_CHECK(enc.reset(K, S, ws, cfg, pol) == Status::Ok);
    FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);

    const size_t m_scr = FountainEncoder::required_emit_scratch_bytes(K, S, num_threads, pol);
    const size_t c_scr = FountainEncoder::required_const_emit_scratch_bytes(K, S, num_threads);
    Workspace mut_scr(m_scr);
    Workspace const_scr(c_scr);

    // P1-5: Exercise REAL Multi-Radix DFS + L3 Frontier Checkpoints (Full bulk/seq frontier,
    // NoDfs root/sub-frontier, warm 0-scratch Full replay, backward jumps, & 0xFFFFFFFF horizon)!
    const uint32_t T = FountainEncoder::domain_size(K);
    const uint32_t t3_base = (T < 65536u) ? (65536u - T) : 0u;

    // 1. Aligned Tier-2 sequential 256-row waves (ep_span = 256 >= 16 AND < T -> enters Path B
    //    cold Tier-16 DFS + sequential frontier promotion on Full and wavefront on NoDfs!).
    {
        constexpr uint32_t kLeafWave = 256u;
        std::vector<uint8_t> fw_mut(kLeafWave * max_wire, 0xAAu);
        std::vector<uint8_t> fw_con(kLeafWave * max_wire, 0x55u);
        std::vector<uint8_t*> pm(kLeafWave);
        std::vector<uint8_t*> pc(kLeafWave);
        for (uint32_t i = 0u; i < kLeafWave; ++i) {
            pm[i] = fw_mut.data() + static_cast<size_t>(i) * max_wire;
            pc[i] = fw_con.data() + static_cast<size_t>(i) * max_wire;
        }
        const uint32_t t2_starts[2] = {0u, 256u};
        for (uint32_t st_i : t2_starts) {
            FUZZ_CHECK(enc.emit_repair_batch(st_i, kLeafWave, pm.data(), mut_scr, pfor) == Status::Ok);
            const Tier t_pre = enc.active_tier();
            const uint64_t e_pre = enc.emitted_repairs();
            FUZZ_CHECK(std::as_const(enc).emit_repair_batch(st_i, kLeafWave, pc.data(), const_scr, pfor) ==
                       Status::Ok);
            FUZZ_CHECK(enc.active_tier() == t_pre && enc.emitted_repairs() == e_pre);
            const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, st_i);
            for (uint32_t i = 0u; i < kLeafWave; ++i) {
                FUZZ_CHECK(std::memcmp(pm[i], pc[i], wlen) == 0);
            }
        }
        // On Full policy, the warmed Tier-2 frontier leaves [0..255] MUST replay with 0-byte scratch!
        if (pol == FountainCachePolicy::Full) {
            Workspace zero_ws;
            std::fill(fw_mut.begin(), fw_mut.end(), uint8_t{0x33u});
            FUZZ_CHECK(enc.emit_repair_batch(0u, 32u, pm.data(), zero_ws, pfor) == Status::Ok);
            const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, 0u);
            // Cross-check 0-scratch resident output against const emit!
            FUZZ_CHECK(std::as_const(enc).emit_repair_batch(0u, 32u, pc.data(), const_scr, pfor) ==
                       Status::Ok);
            for (uint32_t i = 0u; i < 32u; ++i) {
                FUZZ_CHECK(std::memcmp(pm[i], pc[i], wlen) == 0);
            }
        }
    }

    // 2. Aligned full-M Tier-3 frontier wave (in_blk == 0, rem == T == M in {512, 1024, 2048})
    //    -> triggers Full bulk_frontier AND NoDfs root_l3_ok / sub_l3_ok L3 frontier checkpoints!
    {
        const uint32_t f_cnt = T;  // 512, 1024, or 2048 (S <= 32 -> <= 64 KiB total!)
        std::vector<uint8_t> b_mut(static_cast<size_t>(f_cnt) * max_wire, 0xAAu);
        std::vector<uint8_t> b_con(static_cast<size_t>(f_cnt) * max_wire, 0x55u);
        std::vector<uint8_t*> p_mut(f_cnt);
        std::vector<uint8_t*> p_con(f_cnt);
        for (uint32_t i = 0u; i < f_cnt; ++i) {
            p_mut[i] = b_mut.data() + static_cast<size_t>(i) * max_wire;
            p_con[i] = b_con.data() + static_cast<size_t>(i) * max_wire;
        }
        FUZZ_CHECK(enc.emit_repair_batch(t3_base, f_cnt, p_mut.data(), mut_scr, pfor) == Status::Ok);
        const Tier t_before = enc.active_tier();
        const uint64_t e_before = enc.emitted_repairs();
        FUZZ_CHECK(std::as_const(enc).emit_repair_batch(t3_base, f_cnt, p_con.data(), const_scr, pfor) ==
                   Status::Ok);
        FUZZ_CHECK(enc.active_tier() == t_before && enc.emitted_repairs() == e_before);
        const size_t t3_wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, t3_base);
        for (uint32_t i = 0u; i < f_cnt; ++i) {
            FUZZ_CHECK(std::memcmp(p_mut[i], p_con[i], t3_wlen) == 0);
        }
        // Warm Full 0-scratch resident replay from the Tier-3 frontier (both start & end of frontier)!
        if (pol == FountainCachePolicy::Full) {
            Workspace zero_ws;
            std::fill(b_mut.begin(), b_mut.begin() + static_cast<std::ptrdiff_t>(32u * max_wire), uint8_t{0x44u});
            FUZZ_CHECK(enc.emit_repair_batch(t3_base + f_cnt - 32u, 32u, p_mut.data(), zero_ws, pfor) ==
                       Status::Ok);
            for (uint32_t i = 0u; i < 32u; ++i) {
                FUZZ_CHECK(std::memcmp(p_mut[i], p_con[f_cnt - 32u + i], t3_wlen) == 0);
            }
        }
    }

    // 3. Backward jumps + exact 0xFFFFFFFF horizon wave parity (>= 16 repairs -> engages Path A/B!).
    constexpr uint32_t kShortCnt = 16u;
    const uint32_t wave_starts[] = {
        0u,                                 // backward jump back into Block 1!
        std::min<uint32_t>(t3_base, max_r - kShortCnt),
        std::min<uint32_t>(t3_base + 16u, max_r - kShortCnt),
        max_r - kShortCnt,                  // exact 0xFFFFFFFF horizon!
    };
    std::vector<uint8_t> b_mut(kShortCnt * max_wire, 0xAAu);
    std::vector<uint8_t> b_con(kShortCnt * max_wire, 0x55u);
    std::array<uint8_t*, kShortCnt> p_mut{};
    std::array<uint8_t*, kShortCnt> p_con{};
    for (size_t i = 0u; i < kShortCnt; ++i) {
        p_mut[i] = b_mut.data() + i * max_wire;
        p_con[i] = b_con.data() + i * max_wire;
    }
    for (uint32_t s_idx : wave_starts) {
        FUZZ_CHECK(enc.emit_repair_batch(s_idx, kShortCnt, p_mut.data(), mut_scr, pfor) == Status::Ok);
        const Tier t_before = enc.active_tier();
        const uint64_t e_before = enc.emitted_repairs();
        FUZZ_CHECK(std::as_const(enc).emit_repair_batch(s_idx, kShortCnt, p_con.data(), const_scr, pfor) ==
                   Status::Ok);
        FUZZ_CHECK(enc.active_tier() == t_before && enc.emitted_repairs() == e_before);
        for (uint32_t i = 0u; i < kShortCnt; ++i) {
            const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, s_idx + i);
            FUZZ_CHECK(std::memcmp(p_mut[i], p_con[i], wlen) == 0);
        }
    }

    // 4. P1-5: Dedicated Full seq_frontier (T = 4096, offsets 768 -> 1024) AND fresh NoDfs
    //    sub-frontier (T = 2048, 1024-row half-block wave -> hits fountain_encoder.cpp:6067 & :6167)!
    if (fdp.ConsumeBool()) {
        const size_t sf_s = fdp.ConsumeIntegralInRange<size_t>(1u, 16u);
        const size_t sf_mw = FountainEncoder::max_repair_wire_bytes(sf_s);
        if (fdp.ConsumeBool()) {
            // Full policy T = 4096: f_rows = 1024 (4 leaves). Emitting 256 rows at offset 768 (leaf 3)
            // then 256 rows at offset 1024 (leaf 4, f_idx = 1, rem = 256 < 1024) hits seq_frontier!
            constexpr uint32_t kSfK = 4096u;
            std::vector<uint8_t> sf_src(static_cast<size_t>(kSfK) * sf_s);
            std::vector<const uint8_t*> sf_ptrs(kSfK);
            for (uint32_t i = 0u; i < kSfK; ++i) {
                uint8_t* row = sf_src.data() + static_cast<size_t>(i) * sf_s;
                fill_deterministic_packet(row, sf_s, seed ^ (static_cast<uint64_t>(i) * 0x94D049BB133111EBull));
                sf_ptrs[i] = row;
            }
            Workspace sf_ws(FountainEncoder::required_workspace_bytes(kSfK, sf_s, cfg, FountainCachePolicy::Full));
            Workspace sf_mscr(FountainEncoder::required_emit_scratch_bytes(kSfK, sf_s, 1u, FountainCachePolicy::Full));
            Workspace sf_cscr(FountainEncoder::required_const_emit_scratch_bytes(kSfK, sf_s, 1u));
            FountainEncoder sf_enc;
            FUZZ_CHECK(sf_enc.reset(kSfK, sf_s, sf_ws, cfg, FountainCachePolicy::Full) == Status::Ok);
            FUZZ_CHECK(sf_enc.encode_block(sf_ptrs.data()) == Status::Ok);

            constexpr uint32_t kLeaf = 256u;
            std::vector<uint8_t> m_b(kLeaf * sf_mw, 0xAAu);
            std::vector<uint8_t> c_b(kLeaf * sf_mw, 0x55u);
            std::vector<uint8_t*> mp(kLeaf), cp(kLeaf);
            for (uint32_t i = 0u; i < kLeaf; ++i) {
                mp[i] = m_b.data() + static_cast<size_t>(i) * sf_mw;
                cp[i] = c_b.data() + static_cast<size_t>(i) * sf_mw;
            }
            // Leaf 3 (768..1023) -> sets dfs_last_leaf = 3; Leaf 4 (1024..1279) -> triggers seq_frontier!
            FUZZ_CHECK(sf_enc.emit_repair_batch(768u, kLeaf, mp.data(), sf_mscr) == Status::Ok);
            FUZZ_CHECK(sf_enc.emit_repair_batch(1024u, kLeaf, mp.data(), sf_mscr) == Status::Ok);
            FUZZ_CHECK(std::as_const(sf_enc).emit_repair_batch(1024u, kLeaf, cp.data(), sf_cscr) == Status::Ok);
            const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(sf_s, kSfK, 1024u);
            for (uint32_t i = 0u; i < kLeaf; ++i) {
                FUZZ_CHECK(std::memcmp(mp[i], cp[i], wlen) == 0);
            }
            // Because seq_frontier evaluated all 4 leaves [1024..2047], leaf 7 (1792..2047) MUST now
            // replay with 0-byte scratch bit-exact!
            Workspace zero_ws;
            std::fill(m_b.begin(), m_b.end(), uint8_t{0x33u});
            FUZZ_CHECK(sf_enc.emit_repair_batch(1792u, 32u, mp.data(), zero_ws) == Status::Ok);
            FUZZ_CHECK(std::as_const(sf_enc).emit_repair_batch(1792u, 32u, cp.data(), sf_cscr) == Status::Ok);
            for (uint32_t i = 0u; i < 32u; ++i) {
                FUZZ_CHECK(std::memcmp(mp[i], cp[i], wlen) == 0);
            }
        } else {
            // Fresh NoDfs T = 2048 (dual_bytes <= 64 -> prefer_r2_root -> rad = {1, 2}, sub_f_rows = 1024):
            // Aligned 1024-row half-block wave has rem = 1024 < M = 2048 -> skips root_l3_ok and hits sub_l3_ok!
            constexpr uint32_t kSubK = 2048u;
            std::vector<uint8_t> sub_src(static_cast<size_t>(kSubK) * sf_s);
            std::vector<const uint8_t*> sub_ptrs(kSubK);
            for (uint32_t i = 0u; i < kSubK; ++i) {
                uint8_t* row = sub_src.data() + static_cast<size_t>(i) * sf_s;
                fill_deterministic_packet(row, sf_s, seed ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ull));
                sub_ptrs[i] = row;
            }
            Workspace sub_ws(FountainEncoder::required_workspace_bytes(kSubK, sf_s, cfg, FountainCachePolicy::NoDfs));
            Workspace sub_mscr(FountainEncoder::required_emit_scratch_bytes(kSubK, sf_s, 1u, FountainCachePolicy::NoDfs));
            Workspace sub_cscr(FountainEncoder::required_const_emit_scratch_bytes(kSubK, sf_s, 1u));
            FountainEncoder sub_enc;
            FUZZ_CHECK(sub_enc.reset(kSubK, sf_s, sub_ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
            FUZZ_CHECK(sub_enc.encode_block(sub_ptrs.data()) == Status::Ok);

            constexpr uint32_t kHalf = 1024u;
            const uint32_t start_sub = fdp.ConsumeBool() ? 0u : (65536u - kSubK);
            std::vector<uint8_t> m_b(kHalf * sf_mw, 0xAAu);
            std::vector<uint8_t> c_b(kHalf * sf_mw, 0x55u);
            std::vector<uint8_t*> mp(kHalf), cp(kHalf);
            for (uint32_t i = 0u; i < kHalf; ++i) {
                mp[i] = m_b.data() + static_cast<size_t>(i) * sf_mw;
                cp[i] = c_b.data() + static_cast<size_t>(i) * sf_mw;
            }
            FUZZ_CHECK(sub_enc.emit_repair_batch(start_sub, kHalf, mp.data(), sub_mscr) == Status::Ok);
            FUZZ_CHECK(std::as_const(sub_enc).emit_repair_batch(start_sub, kHalf, cp.data(), sub_cscr) == Status::Ok);
            const size_t wlen = FountainEncoder::repair_wire_bytes_for_index(sf_s, kSubK, start_sub);
            for (uint32_t i = 0u; i < kHalf; ++i) {
                FUZZ_CHECK(std::memcmp(mp[i], cp[i], wlen) == 0);
            }
        }
    }

    // P1-6: Exact 64B-aligned external subspan with nonzero unaligned prefix (pfx_len in [1, 63]),
    // proving byte-sharp boundary: EXACT min_half - 1 usable bytes -> WorkspaceTooSmall,
    // and EXACT min_half usable bytes -> Status::Ok (bit-exact vs p_con)!
    {
        const size_t row_st = fountain_plane_row_stride(S);
        const size_t w_tile_est = std::min<size_t>(row_st, (T >= 65536u) ? size_t{128u} : size_t{256u});
        const size_t min_half = static_cast<size_t>(T >> 1u) * w_tile_est * 4u;
        FUZZ_CHECK(min_half > 1u);
        const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
        // Align backing subspan strictly to 64 B so Workspace::from_external loses 0 bytes to base_pad;
        // after allocating pfx_len in [1, 63], the next 64B-aligned offset is exact byte 64!
        std::vector<uint8_t> aligned_storage(64u + 64u + min_half + 64u, 0xCCu);
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(aligned_storage.data());
        const size_t base_off = static_cast<size_t>(((raw_addr + 63u) & ~uintptr_t{63u}) - raw_addr);
        uint8_t* const aligned_base = aligned_storage.data() + base_off;

        // Probe A: EXACT min_half - 1 usable bytes after prefix alignment -> UNCONDITIONAL WorkspaceTooSmall!
        {
            Workspace under_scr = Workspace::from_external(aligned_base, 64u + (min_half - 1u));
            uint8_t* pfx = static_cast<uint8_t*>(under_scr.alloc_bytes(pfx_len, 1u));
            FUZZ_CHECK(pfx != nullptr && under_scr.used() == pfx_len);
            std::memset(pfx, 0xA5, pfx_len);
            const Workspace::Mark m_pre = under_scr.mark();

            std::vector<uint8_t> sentinel_out(max_wire, 0xEEu);
            size_t w_out = 0x1234u;
            const Status ust = std::as_const(enc).emit_repair(
                max_r - 1u, ByteSpan{sentinel_out.data(), sentinel_out.size()}, under_scr, &w_out);
            FUZZ_CHECK(ust == Status::WorkspaceTooSmall);
            check_all_filled(sentinel_out.data(), sentinel_out.size(), 0xEEu);
            FUZZ_CHECK(w_out == 0x1234u);
            check_all_filled(pfx, pfx_len, 0xA5u);
            FUZZ_CHECK(under_scr.mark().offset == m_pre.offset &&
                       under_scr.mark().generation == m_pre.generation);
        }

        // Probe B: EXACT min_half usable bytes after prefix alignment -> UNCONDITIONAL Status::Ok!
        {
            std::memset(aligned_base, 0xCC, 64u + min_half);
            Workspace exact_scr = Workspace::from_external(aligned_base, 64u + min_half);
            uint8_t* pfx = static_cast<uint8_t*>(exact_scr.alloc_bytes(pfx_len, 1u));
            FUZZ_CHECK(pfx != nullptr && exact_scr.used() == pfx_len);
            std::memset(pfx, 0xA5, pfx_len);
            const Workspace::Mark m_pre = exact_scr.mark();

            std::vector<uint8_t> ok_out(max_wire, 0xEEu);
            size_t w_out = 0u;
            const Status ost = std::as_const(enc).emit_repair(
                max_r - 1u, ByteSpan{ok_out.data(), ok_out.size()}, exact_scr, &w_out);
            const size_t exp_w = FountainEncoder::repair_wire_bytes_for_index(S, K, max_r - 1u);
            FUZZ_CHECK(ost == Status::Ok && w_out == exp_w);
            FUZZ_CHECK(std::memcmp(ok_out.data(), p_con[kShortCnt - 1u], exp_w) == 0);
            check_all_filled(pfx, pfx_len, 0xA5u);
            FUZZ_CHECK(exact_scr.mark().offset == m_pre.offset &&
                       exact_scr.mark().generation == m_pre.generation);
        }
    }

    // P1-6: Compact column-tiling path (w_tile < row_stride_, i.e. S = 1409 -> row_stride = 384 > 256!)
    // Exercising Minimal & const emit_repair / emit_repair_planes / emit_repair_batch with exact
    // external scratch after nonzero prefix + exact sub-minimum rejection + Full parity!
    if (fdp.ConsumeBool()) {
        constexpr uint32_t kTileK = 64u;
        const size_t tile_s = fdp.ConsumeBool() ? 1409u : 1537u;  // row_stride = 384/448 > w_tile = 256!
        const size_t tile_mw = FountainEncoder::max_repair_wire_bytes(tile_s);
        std::vector<uint8_t> tsrc(static_cast<size_t>(kTileK) * tile_s);
        std::vector<const uint8_t*> tptrs(kTileK);
        for (uint32_t i = 0u; i < kTileK; ++i) {
            uint8_t* row = tsrc.data() + static_cast<size_t>(i) * tile_s;
            fill_deterministic_packet(row, tile_s, seed ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ull));
            tptrs[i] = row;
        }
        Workspace full_tws(FountainEncoder::required_workspace_bytes(kTileK, tile_s, cfg, FountainCachePolicy::Full));
        Workspace min_tws(FountainEncoder::required_workspace_bytes(kTileK, tile_s, cfg, FountainCachePolicy::Minimal));
        FountainEncoder f_tenc;
        FountainEncoder m_tenc;
        FUZZ_CHECK(f_tenc.reset(kTileK, tile_s, full_tws, cfg, FountainCachePolicy::Full) == Status::Ok);
        FUZZ_CHECK(m_tenc.reset(kTileK, tile_s, min_tws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(f_tenc.encode_block(tptrs.data()) == Status::Ok);
        FUZZ_CHECK(m_tenc.encode_block(tptrs.data()) == Status::Ok);

        const size_t req_tc = FountainEncoder::required_const_emit_scratch_bytes(kTileK, tile_s, 1u);
        const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
        std::vector<uint8_t> ext_sb(pfx_len + req_tc, 0xCCu);
        Workspace ext_scr = Workspace::from_external(ext_sb.data(), ext_sb.size());
        uint8_t* pfx = static_cast<uint8_t*>(ext_scr.alloc_bytes(pfx_len, 1u));
        FUZZ_CHECK(pfx != nullptr);
        std::memset(pfx, 0xA5, pfx_len);
        const Workspace::Mark em0 = ext_scr.mark();

        constexpr uint32_t kTileBatch = 4u;
        const uint32_t r0 = fdp.ConsumeBool() ? 0u : 65536u;
        std::vector<uint8_t> out_full(kTileBatch * tile_mw, 0x11u);
        std::vector<uint8_t> out_const(kTileBatch * tile_mw, 0x22u);
        std::vector<uint8_t> out_min(kTileBatch * tile_mw, 0x33u);
        std::array<uint8_t*, kTileBatch> pf{}, pc_t{}, pm_t{};
        for (uint32_t i = 0u; i < kTileBatch; ++i) {
            pf[i] = out_full.data() + static_cast<size_t>(i) * tile_mw;
            pc_t[i] = out_const.data() + static_cast<size_t>(i) * tile_mw;
            pm_t[i] = out_min.data() + static_cast<size_t>(i) * tile_mw;
        }
        Workspace full_tscr(FountainEncoder::required_emit_scratch_bytes(kTileK, tile_s, 1u, FountainCachePolicy::Full));
        FUZZ_CHECK(f_tenc.emit_repair_batch(r0, kTileBatch, pf.data(), full_tscr) == Status::Ok);
        FUZZ_CHECK(std::as_const(f_tenc).emit_repair_batch(r0, kTileBatch, pc_t.data(), ext_scr) == Status::Ok);
        FUZZ_CHECK(m_tenc.emit_repair_batch(r0, kTileBatch, pm_t.data(), ext_scr) == Status::Ok);
        FUZZ_CHECK(ext_scr.mark().offset == em0.offset && ext_scr.mark().generation == em0.generation);
        check_all_filled(pfx, pfx_len, 0xA5u);

        const size_t twlen = FountainEncoder::repair_wire_bytes_for_index(tile_s, kTileK, r0);
        for (uint32_t i = 0u; i < kTileBatch; ++i) {
            FUZZ_CHECK(std::memcmp(pc_t[i], pf[i], twlen) == 0);
            FUZZ_CHECK(std::memcmp(pm_t[i], pf[i], twlen) == 0);
        }
        // Single-point tiled const emit + planes parity:
        std::vector<uint8_t> s_out(tile_mw, 0x44u);
        size_t sw = 0u;
        FUZZ_CHECK(std::as_const(m_tenc).emit_repair(r0, ByteSpan{s_out.data(), s_out.size()}, ext_scr, &sw) ==
                   Status::Ok);
        FUZZ_CHECK(sw == twlen && std::memcmp(s_out.data(), pf[0], twlen) == 0);
        const size_t L_t = quarter_plane_bytes(tile_s);
        std::vector<uint8_t> pl_buf(4u * L_t, 0x55u);
        QuarterPlaneView plv{{pl_buf.data(), pl_buf.data() + L_t, pl_buf.data() + 2u * L_t, pl_buf.data() + 3u * L_t},
                             L_t, L_t};
        FUZZ_CHECK(std::as_const(m_tenc).emit_repair_planes(r0, plv, ext_scr) == Status::Ok);
        std::vector<uint8_t> packed_t(twlen, 0u);
        fountain_pack_from_planes(plv.plane[0], plv.plane[1], plv.plane[2], plv.plane[3],
                                  tile_s, twlen, packed_t.data());
        FUZZ_CHECK(std::memcmp(packed_t.data(), pf[0], twlen) == 0);
        FUZZ_CHECK(ext_scr.mark().offset == em0.offset && ext_scr.mark().generation == em0.generation);
        check_all_filled(pfx, pfx_len, 0xA5u);
    }

    // W3 Workspace reuse: rewind poisoned arena and re-reset with Minimal policy!
    ws.reset();
    std::memset(arena.data(), 0xCC, arena.size());
    ws = Workspace::from_external(arena.data(), arena.size());
    FUZZ_CHECK(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
    FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);
    std::vector<uint8_t> h_check(max_wire, 0u);
    size_t hw = 0u;
    FUZZ_CHECK(enc.emit_repair(max_r - 1u, ByteSpan{h_check.data(), h_check.size()}, const_scr, &hw) ==
               Status::Ok);
    const size_t last_wlen = FountainEncoder::repair_wire_bytes_for_index(S, K, max_r - 1u);
    FUZZ_CHECK(hw == last_wlen);
    FUZZ_CHECK(std::memcmp(h_check.data(), p_con[kShortCnt - 1u], last_wlen) == 0);
}

// ----------------------------------------------------------------------------
// Track 3: Wave B Decoder Regimes — Midpoint RegimeC_Sparse + Radix-4 Supernodes
//          + W1 Decoupled GF32 FFT + W5+ EvalWorkMode + R2-U4 4-Boundary Fusion
// ----------------------------------------------------------------------------
void fuzz_wave_b_decoder_regimes(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
    SyncParallelCtx pctx{num_threads, fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                           : ParallelForFn{};

    if (fdp.ConsumeBool()) {
        // (a) Midpoint RegimeC_Sparse + Radix-4 supernodes + W1 GF32 decoupled FFT + W5+ EvalWorkMode
        // Gate: num_dense_blocks == 0 && k_s == e0 && k_s > sparse_direct_max_count && K >= 32 && e0 >= 65% K.
        const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(32u, 192u);
        const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 64u);
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1000u;  // Force pure RegimeC_Sparse
        cfg.sparse_direct_max_count = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
        cfg.parallel_min_work_bytes = 0u;
        cfg.parallel_min_slab_bytes = 64u;

        const uint32_t min_e0 = (K * 65u + 99u) / 100u;
        const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(min_e0, K);

        const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            src_ptrs[i] = row;
        }

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);

        // Place 1 repair per distinct T-aligned block (Tier 2 or Tier 3 -> W1 decoupled GF32 FFT!).
        const bool force_tier3 = fdp.ConsumeBool();
        const uint32_t tier3_base_blk =
            (T == 32u) ? 2048u : ((T == 64u) ? 1024u : ((T == 128u) ? 512u : 256u));
        const uint32_t start_blk = force_tier3
                                       ? (tier3_base_blk + fdp.ConsumeIntegralInRange<uint32_t>(1u, 128u))
                                       : fdp.ConsumeIntegralInRange<uint32_t>(1u, 32u);
        std::vector<uint32_t> r_idx(e0);
        uint64_t rng = fdp.ConsumeIntegral<uint64_t>();
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint64_t blk = static_cast<uint64_t>(start_blk) + static_cast<uint64_t>(i) * 2u;
            const uint32_t off = static_cast<uint32_t>(splitmix64(rng) % T);
            const uint64_t coord = blk * T + off;
            const uint64_t r = (coord >= T && coord - T < max_r) ? (coord - T) : (i % max_r);
            r_idx[i] = static_cast<uint32_t>(r);
        }

        std::vector<uint8_t> r_buf(static_cast<size_t>(e0) * max_wire, 0xCCu);
        std::vector<uint8_t*> r_ptrs(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            r_ptrs[i] = r_buf.data() + static_cast<size_t>(i) * max_wire;
        }
        Workspace scr_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, num_threads));
        FUZZ_CHECK(std::as_const(enc).emit_repair_set(r_idx.data(), e0, r_ptrs.data(), scr_ws, pfor) ==
                   Status::Ok);

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        rx_ids.reserve(K);
        rx_ptrs.reserve(K);
        for (uint32_t i = e0; i < K; ++i) {
            rx_ids.push_back(i);
            rx_ptrs.push_back(src_ptrs[i]);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            rx_ids.push_back(K + r_idx[i]);
            rx_ptrs.push_back(r_ptrs[i]);
        }

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
        }
        const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, num_threads);
        Workspace dec_ws(dec_req);
        FountainDecodeStats st{};
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                       dec_ws, pfor, cfg, &st) == Status::Ok);
        FUZZ_CHECK(st.regime == FountainDecodeRegime::RegimeC_Sparse);
        for (uint32_t i = 0u; i < K; ++i) {
            FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
        }
    } else {
        // (b) P1-4: True R2-U4 4-Boundary Fusion RegimeB_Dense trigger!
        // Gate (fountain_decoder.cpp:424, 6675, 6762):
        //   - kDualGf16 (Tier 2: start_r = 0, coord in [2048, 2048 + e0) < 65536)
        //   - log_t = 11 (K in [1025, 1280] -> T = 2048), S in [512, 516] -> w_slab >= 128 B, T * w_slab >= 256 KiB
        //   - !use_fft_targets: a_l0[4] * 4 > (T >> 4) = 128 => >= 33 distinct 16-row leaves contain a lost source!
        //   - k_s == 0u, num_dense_blocks >= 1u
        // Spreading e0 in [36, 64] losses 1-per-16-row-leaf GUARANTEES a_l0[4] = e0 >= 36 > 32 -> !use_fft_targets!
        const uint32_t K = fdp.ConsumeBool() ? 1025u : fdp.ConsumeIntegralInRange<uint32_t>(1025u, 1280u);
        const size_t S = fdp.ConsumeIntegralInRange<size_t>(512u, 516u);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 4u;
        cfg.parallel_min_work_bytes = 0u;
        cfg.parallel_min_slab_bytes = 64u;

        const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(36u, 64u);
        const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0xD1B54A32D192ED03ull));
            src_ptrs[i] = row;
        }

        // Spread 1 lost source per distinct 16-row leaf (all indices < 64 * 16 = 1024 < K)!
        std::vector<uint8_t> is_lost(K, 0u);
        uint64_t leaf_rng = fdp.ConsumeIntegral<uint64_t>();
        for (uint32_t leaf = 0u; leaf < e0; ++leaf) {
            const uint32_t idx = leaf * 16u + static_cast<uint32_t>(splitmix64(leaf_rng) & 15u);
            is_lost[idx] = 1u;
        }

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);

        // 75% Tier 2 (kDualGf16 -> GUARANTEED R2-U4 4-Boundary Fusion on 1T!), 25% Tier 3 (GF32 RegimeB_Dense).
        const uint32_t T = FountainEncoder::domain_size(K);
        const bool tier2_fused = (fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u) != 0u);
        // P1-4: Reserve a deterministic 1-worker subcase on Tier 2 so cand_w = 256 >= 128 and
        // T * cand_w = 512 KiB >= 256 KiB unconditionally triggers R2-U4 4-Boundary Fusion!
        const bool force_1t_fused = tier2_fused && fdp.ConsumeBool();
        const uint32_t dec_threads = force_1t_fused ? 1u : num_threads;
        const ParallelForFn dec_pfor = force_1t_fused ? ParallelForFn{} : pfor;
        const uint32_t start_r = tier2_fused ? 0u : (65536u - T);
        std::vector<uint8_t> r_buf(static_cast<size_t>(e0) * max_wire, 0xCCu);
        std::vector<uint8_t*> r_ptrs(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            r_ptrs[i] = r_buf.data() + static_cast<size_t>(i) * max_wire;
        }
        Workspace scr_ws(FountainEncoder::required_const_emit_scratch_bytes(K, S, num_threads));
        FUZZ_CHECK(std::as_const(enc).emit_repair_batch(start_r, e0, r_ptrs.data(), scr_ws, pfor) ==
                   Status::Ok);

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        rx_ids.reserve(K);
        rx_ptrs.reserve(K);
        for (uint32_t i = 0u; i < K; ++i) {
            if (!is_lost[i]) {
                rx_ids.push_back(i);
                rx_ptrs.push_back(src_ptrs[i]);
            }
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            rx_ids.push_back(K + start_r + i);
            rx_ptrs.push_back(r_ptrs[i]);
        }
        FUZZ_CHECK(rx_ids.size() == K);

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
        }
        const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, dec_threads);
        Workspace dec_ws(dec_req);
        FountainDecodeStats st{};
        if (force_1t_fused) {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            ScopedFountainDiag diag_guard;
#endif
            FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                           K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                           dec_ws, dec_pfor, cfg, &st) == Status::Ok);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            // Unconditional proof that R2-U4 4-Boundary Fusion actually executed!
            FUZZ_CHECK(serval::detail::fountain_diag_get(kDiagRegbFused4B) > 0u);
#endif
        } else {
            FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                           K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                           dec_ws, dec_pfor, cfg, &st) == Status::Ok);
        }
        FUZZ_CHECK(st.regime == FountainDecodeRegime::RegimeB_Dense);
        FUZZ_CHECK(st.active_tier == (tier2_fused ? Tier::Tier16 : Tier::Tier32));
        FUZZ_CHECK(st.dense_block_count == 1u && st.sparse_repair_count == 0u &&
                   st.lost_source_count == e0);
        for (uint32_t i = 0u; i < K; ++i) {
            FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
        }
    }
}

// ----------------------------------------------------------------------------
// Track 4: Wave C-2.5 W-1 Encoder (Cand 1b/1d/P5, Cand 2 ParallelForFn, NoDfs 1C+)
//          & W-2 Decoder (Fused R4 + Bostan, Dual-Packed P0-3, Tight-WS, S0_prep U32)
// ----------------------------------------------------------------------------
void fuzz_wave_c25_mode1_paths(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u);
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();

    if (sub <= 2u) {
        // 4a (W-1): Cand 1b/1d/P5 + Cand 2 ParallelForFn wire/planes + NoDfs 1C+ epoch 0 <-> ep>=1
        static constexpr uint32_t kW1Ks[] = {
            64u, 65u, 128u, 129u, 256u, 257u, 272u, 512u, 513u, 528u, 1024u, 1025u,
        };
        static constexpr size_t kW1Sizes[] = {
            1u, 3u, 15u, 64u, 123u, 127u, 128u, 257u, 512u, 1408u, 4096u,
        };
        static constexpr uint32_t kCacheOpts[] = {0u, 8u, 16u, 32u};

        const uint32_t K = fdp.PickValueInArray(kW1Ks);
        size_t S = fdp.PickValueInArray(kW1Sizes);
        if (K > 513u && S > 257u) {
            S = fdp.ConsumeBool() ? 64u : 127u;  // Keep large-K exec/s brisk.
        } else if (K > 272u && S > 1408u) {
            S = 1408u;
        }
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
        const size_t L = quarter_plane_bytes(S);

        FountainConfig cfg{};
        cfg.single_emit_cache_rows = fdp.PickValueInArray(kCacheOpts);
        cfg.parallel_min_work_bytes = 0u;
        static constexpr size_t kSlabOpts[] = {64u, 64u, 256u, 16384u};
        cfg.parallel_min_slab_bytes = fdp.PickValueInArray(kSlabOpts);
        cfg.max_parallel_threads = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);

        // Bias 75% to NoDfs (especially when T in [512, 32768] -> W-1/W-4 1C+ epoch-0 borrowing!).
        const FountainCachePolicy pol =
            (fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u) != 0u) ? FountainCachePolicy::NoDfs
                                                                : pick_policy(fdp);
        const FountainCachePolicy ref_pol =
            (pol == FountainCachePolicy::Full) ? FountainCachePolicy::Minimal
                                               : FountainCachePolicy::Full;

        const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(2u, 8u);
        SyncParallelCtx pctx{num_threads, fdp.ConsumeBool(), fdp.ConsumeBool()};
        const ParallelForFn pfor{&sync_parallel_dispatch, &pctx, num_threads};

        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(
                row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            src_ptrs[i] = row;
        }

        const size_t ws_req = FountainEncoder::required_workspace_bytes(K, S, cfg, pol);
        const size_t ref_ws_req = FountainEncoder::required_workspace_bytes(K, S, cfg, ref_pol);
        FUZZ_CHECK(ws_req > 0u && ref_ws_req > 0u);

        // 0xCC-poisoned external workspace for main encoder.
        std::vector<uint8_t> ext_ws_buf(ws_req + 64u, 0xCCu);
        Workspace enc_ws = Workspace::from_external(ext_ws_buf.data(), ext_ws_buf.size());
        Workspace ref_ws(ref_ws_req);

        FountainEncoder enc;
        FountainEncoder ref_enc;
        FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, pol) == Status::Ok);
        FUZZ_CHECK(ref_enc.reset(K, S, ref_ws, cfg, ref_pol) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);
        FUZZ_CHECK(ref_enc.encode_block(src_ptrs.data(), ParallelForFn{}) == Status::Ok);

        // Construct an explicit epoch-bouncing sequence:
        //   Tier 1 (if T < 256) -> Tier 2 (ep 0) -> Tier 3 (ep 1) -> Tier 2 (ep 0) ->
        //   Tier 3 (ep 2) -> Tier 2 (ep 0) -> Tier 3 near 0xFFFFFFFF!
        const uint32_t ep0_lo = (T < 256u) ? (256u - T) : 0u;
        const uint32_t ep0_hi = (65536u > T) ? (65536u - T - 1u) : 0u;
        const uint32_t ep1_base = (65536u > T) ? (65536u - T) : 0u;
        const uint32_t ep2_base = (131072u > T) ? (131072u - T) : 0u;
        std::vector<uint32_t> r_seq;
        r_seq.reserve(10u);
        if (T < 256u) {
            r_seq.push_back(fdp.ConsumeIntegralInRange<uint32_t>(0u, 255u - T));
        }
        const uint32_t off0 = fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(ep0_hi - ep0_lo, 511u));
        const uint32_t off1 = fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(ep0_hi - ep0_lo, 511u));
        const uint32_t off2 = fdp.ConsumeIntegralInRange<uint32_t>(0u, 1023u);
        const uint32_t off3 = fdp.ConsumeIntegralInRange<uint32_t>(0u, 1023u);
        r_seq.push_back(ep0_lo + off0);                           // ep 0 (borrow epoch_dual_)
        r_seq.push_back(ep1_base + off2);                         // ep 1 (reclaim via Direct Rebase)
        r_seq.push_back(ep0_lo + off1);                           // ep 0 (re-borrow!)
        r_seq.push_back(ep2_base + off3);                         // ep 2 (reclaim again!)
        r_seq.push_back(ep0_lo + ((off0 + 17u) % (ep0_hi - ep0_lo + 1u)));  // ep 0 again!
        r_seq.push_back(max_r - 1u);                              // Exact 0xFFFFFFFF coord!
        r_seq.push_back(max_r - 1u - fdp.ConsumeIntegralInRange<uint32_t>(1u, 31u));

        const size_t scr_req = std::max(
            FountainEncoder::required_emit_scratch_bytes(K, S, num_threads, pol),
            FountainEncoder::required_const_emit_scratch_bytes(K, S, num_threads));
        const size_t ref_scr_req = FountainEncoder::required_emit_scratch_bytes(K, S, 1u, ref_pol);
        FUZZ_CHECK(scr_req > 0u && ref_scr_req > 0u);

        // Strictly 64B-aligned external scratch with nonzero 0xA5 prefix!
        const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
        std::vector<uint8_t> scr_backing(scr_req + 128u, 0xCCu);
        const uintptr_t s_addr = (reinterpret_cast<uintptr_t>(scr_backing.data()) + 63u) & ~uintptr_t{63u};
        Workspace scr_ws = Workspace::from_external(reinterpret_cast<uint8_t*>(s_addr), scr_req + 64u);
        uint8_t* pfx = static_cast<uint8_t*>(scr_ws.alloc_bytes(pfx_len, 1u));
        FUZZ_CHECK(pfx != nullptr);
        std::memset(pfx, 0xA5, pfx_len);
        const Workspace::Mark scr_mark = scr_ws.mark();

        Workspace ref_scr(ref_scr_req);

        std::vector<uint8_t> w_mut(max_wire, 0x11u);
        std::vector<uint8_t> w_cst(max_wire, 0x22u);
        std::vector<uint8_t> w_ref(max_wire, 0x33u);
        std::vector<uint8_t> p_mut(4u * L, 0x44u);
        std::vector<uint8_t> p_cst(4u * L, 0x55u);
        std::vector<uint8_t> p_packed(max_wire, 0x66u);

        QuarterPlaneView v_mut{};
        QuarterPlaneView v_cst{};
        for (size_t q = 0u; q < 4u; ++q) {
            v_mut.plane[q] = p_mut.data() + q * L;
            v_cst.plane[q] = p_cst.data() + q * L;
        }
        v_mut.plane_bytes = L;
        v_mut.stride_bytes = L;
        v_cst.plane_bytes = L;
        v_cst.stride_bytes = L;

        // Overlapping QuarterPlaneView rejection check on Cand 2 ParallelForFn overloads!
        {
            QuarterPlaneView v_ov = v_mut;
            v_ov.plane[1] = v_ov.plane[0] + (L / 2u);
            FUZZ_CHECK(enc.emit_repair_planes(r_seq[0], v_ov, scr_ws, pfor) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(std::as_const(enc).emit_repair_planes(r_seq[0], v_ov, scr_ws, pfor) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(scr_ws.mark().offset == scr_mark.offset);
            check_all_filled(pfx, pfx_len, 0xA5u);
        }

        // Deduplicate & store emitted repairs for a final bit-exact E2E decode check.
        std::vector<uint32_t> uniq_r;
        std::vector<std::vector<uint8_t>> uniq_wire;

        for (uint32_t idx = 0u; idx < r_seq.size(); ++idx) {
            const uint32_t r = r_seq[idx];
            const size_t want_len = FountainEncoder::repair_wire_bytes_for_index(S, K, r);
            FUZZ_CHECK(want_len > 0u && want_len <= max_wire);

            // 1) Reference 1T emit on alternate policy
            size_t ref_w = 0u;
            FUZZ_CHECK(ref_enc.emit_repair(r, ByteSpan{w_ref.data(), max_wire}, ref_scr, &ref_w) ==
                       Status::Ok);
            FUZZ_CHECK(ref_w == want_len);

            // 2) Cand 2 ParallelForFn const wire emit (ZERO encoder mutation!)
            const Tier t_before = enc.active_tier();
            const uint64_t em_before = enc.emitted_repairs();
            size_t cst_w = 0u;
            FUZZ_CHECK(std::as_const(enc).emit_repair(
                           r, ByteSpan{w_cst.data(), max_wire}, scr_ws, &cst_w, pfor) == Status::Ok);
            FUZZ_CHECK(cst_w == want_len);
            FUZZ_CHECK(enc.active_tier() == t_before && enc.emitted_repairs() == em_before);
            FUZZ_CHECK(scr_ws.mark().offset == scr_mark.offset);
            check_all_filled(pfx, pfx_len, 0xA5u);
            FUZZ_CHECK(std::memcmp(w_cst.data(), w_ref.data(), want_len) == 0);

            // 3) Cand 2 ParallelForFn const planes emit (ZERO encoder mutation!)
            FUZZ_CHECK(std::as_const(enc).emit_repair_planes(r, v_cst, scr_ws, pfor) == Status::Ok);
            FUZZ_CHECK(enc.active_tier() == t_before && enc.emitted_repairs() == em_before);
            FUZZ_CHECK(scr_ws.mark().offset == scr_mark.offset);
            fountain_pack_from_planes(
                v_cst.plane[0], v_cst.plane[1], v_cst.plane[2], v_cst.plane[3], S, want_len, p_packed.data());
            FUZZ_CHECK(std::memcmp(p_packed.data(), w_ref.data(), want_len) == 0);

            // 4) Cand 2 ParallelForFn mutable wire emit (mutates caches / borrows & reclaims epoch_dual_!)
            size_t mut_w = 0u;
            FUZZ_CHECK(enc.emit_repair(r, ByteSpan{w_mut.data(), max_wire}, scr_ws, &mut_w, pfor) ==
                       Status::Ok);
            FUZZ_CHECK(mut_w == want_len);
            FUZZ_CHECK(scr_ws.mark().offset == scr_mark.offset);
            FUZZ_CHECK(std::memcmp(w_mut.data(), w_ref.data(), want_len) == 0);

            // 5) Cand 2 ParallelForFn mutable planes emit
            FUZZ_CHECK(enc.emit_repair_planes(r, v_mut, scr_ws, pfor) == Status::Ok);
            FUZZ_CHECK(scr_ws.mark().offset == scr_mark.offset);
            fountain_pack_from_planes(
                v_mut.plane[0], v_mut.plane[1], v_mut.plane[2], v_mut.plane[3], S, want_len, p_packed.data());
            FUZZ_CHECK(std::memcmp(p_packed.data(), w_ref.data(), want_len) == 0);
            check_all_filled(pfx, pfx_len, 0xA5u);

            if (std::find(uniq_r.begin(), uniq_r.end(), r) == uniq_r.end()) {
                uniq_r.push_back(r);
                uniq_wire.emplace_back(w_mut.data(), w_mut.data() + want_len);
            }
        }

        // Also test Cand P5 / NoDfs 1C+ via consecutive emit_repair_batch crossing ep0 and ep1,
        // then follow up with fresh ep1 single-repair wire & planes emits while epoch_dual_ is warm
        // (directly exercising eval_subcoset_p5_epoch_dual, eval_subcoset_p5_planes, &
        // eval_point_epoch_dual_to_planes)!
        {
            const uint32_t bn =
                (K >= 257u && S <= 257u && fdp.ConsumeBool()) ? 16u
                                                              : fdp.ConsumeIntegralInRange<uint32_t>(2u, 8u);
            const uint32_t b_start = fdp.ConsumeBool() ? ep1_base : ep0_lo;
            std::vector<uint8_t> b_mut(static_cast<size_t>(bn) * max_wire, 0xAAu);
            std::vector<uint8_t> b_ref(static_cast<size_t>(bn) * max_wire, 0x55u);
            std::vector<uint8_t*> b_mptrs(bn);
            std::vector<uint8_t*> b_rptrs(bn);
            for (uint32_t j = 0u; j < bn; ++j) {
                b_mptrs[j] = b_mut.data() + static_cast<size_t>(j) * max_wire;
                b_rptrs[j] = b_ref.data() + static_cast<size_t>(j) * max_wire;
            }
            FUZZ_CHECK(enc.emit_repair_batch(b_start, bn, b_mptrs.data(), scr_ws, pfor) == Status::Ok);
            FUZZ_CHECK(ref_enc.emit_repair_batch(b_start, bn, b_rptrs.data(), ref_scr, ParallelForFn{}) ==
                       Status::Ok);
            for (uint32_t j = 0u; j < bn; ++j) {
                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, b_start + j);
                FUZZ_CHECK(std::memcmp(b_mptrs[j], b_rptrs[j], wl) == 0);
            }

            // Warm `epoch_dual_` on epoch >= 1 (oracle-checking EVERY primed packet against ref_enc!):
            //  - cache_rows_ > 0: two sequential calls crossing the micro-cache boundary (31 -> 32)
            //    arm `is_seq_next` -> `ensure_epoch_dual_(1)` -> exercises `eval_subcoset_p5_epoch_dual`.
            //  - cache_rows_ == 0 (compact S <= 128, K >= 257): 16 hits in epoch 1 reach
            //    `prospective_t3_hits >= 16` -> exercises `eval_point_epoch_dual_to_planes` across
            //    low-offset Cantor stage collapse (`u == 0`, `u == 7`) AND high-offset (`u == 32775`)!
            if (ep1_base + 32775u < max_r) {
                size_t w_seq = 0u;
                size_t w_seq_ref = 0u;
                if (cfg.single_emit_cache_rows > 0u) {
                    static constexpr uint32_t kPrimeOffs[] = {31u, 32u};
                    for (uint32_t poff : kPrimeOffs) {
                        const uint32_t rp = ep1_base + poff;
                        const size_t wlp = FountainEncoder::repair_wire_bytes_for_index(S, K, rp);
                        FUZZ_CHECK(enc.emit_repair(rp, ByteSpan{w_mut.data(), max_wire}, scr_ws, &w_seq, pfor) ==
                                   Status::Ok);
                        FUZZ_CHECK(ref_enc.emit_repair(rp, ByteSpan{w_ref.data(), max_wire}, ref_scr, &w_seq_ref) ==
                                   Status::Ok);
                        FUZZ_CHECK(w_seq == wlp && w_seq_ref == wlp &&
                                   std::memcmp(w_mut.data(), w_ref.data(), wlp) == 0);
                    }
                } else if (K >= 257u && S <= 128u) {
                    for (uint32_t h = 0u; h < 16u; ++h) {
                        const uint32_t rh = ep1_base + 128u + h * 17u;
                        const size_t wlh = FountainEncoder::repair_wire_bytes_for_index(S, K, rh);
                        FUZZ_CHECK(enc.emit_repair(rh, ByteSpan{w_mut.data(), max_wire}, scr_ws, &w_seq, pfor) ==
                                   Status::Ok);
                        FUZZ_CHECK(ref_enc.emit_repair(rh, ByteSpan{w_ref.data(), max_wire}, ref_scr, &w_seq_ref) ==
                                   Status::Ok);
                        FUZZ_CHECK(w_seq == wlh && w_seq_ref == wlh &&
                                   std::memcmp(w_mut.data(), w_ref.data(), wlh) == 0);
                    }
                    // Directly test u == 0 (row-0 copy), u == 7 (eff_log collapse), and u == 32775 (high offset)!
                    static constexpr uint32_t kEpOffsets[] = {0u, 7u, 32775u};
                    for (uint32_t u_off : kEpOffsets) {
                        const uint32_t r_u = ep1_base + u_off;
                        const size_t wl_u = FountainEncoder::repair_wire_bytes_for_index(S, K, r_u);
                        size_t w_ru = 0u;
                        FUZZ_CHECK(enc.emit_repair_planes(r_u, v_mut, scr_ws, pfor) == Status::Ok);
                        FUZZ_CHECK(ref_enc.emit_repair(r_u, ByteSpan{w_ref.data(), max_wire}, ref_scr, &w_ru) ==
                                   Status::Ok);
                        FUZZ_CHECK(w_ru == wl_u);
                        fountain_pack_from_planes(
                            v_mut.plane[0], v_mut.plane[1], v_mut.plane[2], v_mut.plane[3], S, wl_u, p_packed.data());
                        FUZZ_CHECK(std::memcmp(p_packed.data(), w_ref.data(), wl_u) == 0);
                    }
                }
            }

            // Fresh post-batch single-point wire & planes emits in epoch 1 (outside cache window).
            const uint32_t r_w1 = ep1_base + 512u;
            const uint32_t r_p1 = ep1_base + 576u;
            if (r_p1 < max_r) {
                size_t w_a = 0u;
                size_t w_b = 0u;
                const size_t wl_a = FountainEncoder::repair_wire_bytes_for_index(S, K, r_w1);
                const size_t wl_b = FountainEncoder::repair_wire_bytes_for_index(S, K, r_p1);
                FUZZ_CHECK(enc.emit_repair(r_w1, ByteSpan{w_mut.data(), max_wire}, scr_ws, &w_a, pfor) ==
                           Status::Ok);
                FUZZ_CHECK(ref_enc.emit_repair(r_w1, ByteSpan{w_ref.data(), max_wire}, ref_scr, &w_b) ==
                           Status::Ok);
                FUZZ_CHECK(w_a == wl_a && w_b == wl_a &&
                           std::memcmp(w_mut.data(), w_ref.data(), wl_a) == 0);

                FUZZ_CHECK(enc.emit_repair_planes(r_p1, v_mut, scr_ws, pfor) == Status::Ok);
                FUZZ_CHECK(ref_enc.emit_repair(r_p1, ByteSpan{w_ref.data(), max_wire}, ref_scr, &w_b) ==
                           Status::Ok);
                FUZZ_CHECK(w_b == wl_b);
                fountain_pack_from_planes(
                    v_mut.plane[0], v_mut.plane[1], v_mut.plane[2], v_mut.plane[3], S, wl_b, p_packed.data());
                FUZZ_CHECK(std::memcmp(p_packed.data(), w_ref.data(), wl_b) == 0);
            }

            // Complete the full NoDfs 1C+ borrow(ep0) -> reclaim(ep1) -> re-borrow(ep0) lifecycle
            // on the SAME encoder via qualifying sequential + batch ep0 emits, verifying byte parity!
            if (ep0_lo + 80u <= ep0_hi) {
                static constexpr uint32_t kRetOffs[] = {31u, 32u, 33u};
                for (uint32_t roff : kRetOffs) {
                    const uint32_t r_ep0 = ep0_lo + roff;
                    const size_t wl0 = FountainEncoder::repair_wire_bytes_for_index(S, K, r_ep0);
                    size_t w0 = 0u;
                    size_t w0_ref = 0u;
                    FUZZ_CHECK(enc.emit_repair(r_ep0, ByteSpan{w_mut.data(), max_wire}, scr_ws, &w0, pfor) ==
                               Status::Ok);
                    FUZZ_CHECK(ref_enc.emit_repair(r_ep0, ByteSpan{w_ref.data(), max_wire}, ref_scr, &w0_ref) ==
                               Status::Ok);
                    FUZZ_CHECK(w0 == wl0 && w0_ref == wl0 &&
                               std::memcmp(w_mut.data(), w_ref.data(), wl0) == 0);
                }
                const uint32_t ret_bn = (S <= 257u) ? 16u : 4u;
                std::vector<uint8_t> rb_mut(static_cast<size_t>(ret_bn) * max_wire, 0xCCu);
                std::vector<uint8_t> rb_ref(static_cast<size_t>(ret_bn) * max_wire, 0x33u);
                std::vector<uint8_t*> rb_mp(ret_bn);
                std::vector<uint8_t*> rb_rp(ret_bn);
                for (uint32_t j = 0u; j < ret_bn; ++j) {
                    rb_mp[j] = rb_mut.data() + static_cast<size_t>(j) * max_wire;
                    rb_rp[j] = rb_ref.data() + static_cast<size_t>(j) * max_wire;
                }
                const uint32_t ret_start = ep0_lo + 64u;
                FUZZ_CHECK(enc.emit_repair_batch(ret_start, ret_bn, rb_mp.data(), scr_ws, pfor) == Status::Ok);
                FUZZ_CHECK(ref_enc.emit_repair_batch(ret_start, ret_bn, rb_rp.data(), ref_scr, ParallelForFn{}) ==
                           Status::Ok);
                for (uint32_t j = 0u; j < ret_bn; ++j) {
                    const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, ret_start + j);
                    FUZZ_CHECK(std::memcmp(rb_mp[j], rb_rp[j], wl) == 0);
                }
            }
        }

        // E2E bit-exact decode replacing `uniq_r.size()` erased sources with the emitted mixed-epoch repairs!
        const uint32_t e0 = static_cast<uint32_t>(uniq_r.size());
        FUZZ_CHECK(e0 > 0u && e0 < K);
        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        std::vector<size_t> rx_lens;
        rx_ids.reserve(K);
        rx_ptrs.reserve(K);
        rx_lens.reserve(K);
        for (uint32_t i = e0; i < K; ++i) {
            rx_ids.push_back(i);
            rx_ptrs.push_back(src_ptrs[i]);
            rx_lens.push_back(S);
        }
        for (uint32_t j = 0u; j < e0; ++j) {
            rx_ids.push_back(K + uniq_r[j]);
            rx_ptrs.push_back(uniq_wire[j].data());
            rx_lens.push_back(uniq_wire[j].size());
        }
        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
        }
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, num_threads));
        FountainDecodeStats st{};
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K, S, rx_ids.data(), rx_ptrs.data(), rx_lens.data(), K, out_ptrs.data(),
                       dec_ws, pfor, cfg, &st) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
        }
        return;
    }

    if (sub <= 4u) {
        // 4c (W-2 P0-3 + Tight-WS Rollback):
        //   Part 1: Dual-packed L <= 32 odd-S interior-gap zeroing (incl. S=123 L=31 & S=127 L=32)
        //           on 0xA5-poisoned arena, 1T & parallel, verifying kDiagLastBypassDualPacked!
        //   Part 2: Pooled GF32 tight-WS sweep on K=258, e0=170, S=64 verifying clean rollback &
        //           bit-exact fallback/parallel recovery!
        if (fdp.ConsumeBool()) {
            static constexpr uint32_t kP03Ks[] = {64u, 65u, 128u, 256u};
            static constexpr size_t kP03Sizes[] = {
                1u, 2u, 3u, 5u, 17u, 63u, 64u, 65u, 123u, 127u, 128u,
            };
            const uint32_t K = fdp.PickValueInArray(kP03Ks);
            const size_t S = fdp.PickValueInArray(kP03Sizes);
            const uint32_t T = FountainEncoder::domain_size(K);
            const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = K + 1u;  // Force pure-sparse RegimeC_Sparse -> Midpoint!
            cfg.parallel_min_work_bytes = 0u;
            cfg.parallel_min_slab_bytes = 64u;
            const uint32_t num_threads = fdp.ConsumeBool() ? 1u : fdp.ConsumeIntegralInRange<uint32_t>(2u, 8u);
            cfg.max_parallel_threads = fdp.ConsumeBool() ? 0u : fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
            SyncParallelCtx pctx{num_threads, fdp.ConsumeBool(), fdp.ConsumeBool()};
            const ParallelForFn pfor =
                (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                                   : ParallelForFn{};

            std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
            std::vector<const uint8_t*> src_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
                fill_deterministic_packet(
                    row, S, seed ^ (static_cast<uint64_t>(i) * 0xA0761D6478BD642Full));
                src_ptrs[i] = row;
            }
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            FUZZ_CHECK(enc.encode_block(src_ptrs.data(), ParallelForFn{}) == Status::Ok);

            const uint32_t e0 = K - 1u;
            std::vector<uint32_t> reps(e0);
            const uint32_t base_r = 70000u + fdp.ConsumeIntegralInRange<uint32_t>(0u, 1024u);
            for (uint32_t j = 0u; j < e0; ++j) {
                reps[j] = base_r + j * (T + 17u);
            }
            std::vector<uint8_t> r_buf(static_cast<size_t>(e0) * max_wire, 0xCCu);
            std::vector<uint8_t*> r_ptrs(e0);
            for (uint32_t j = 0u; j < e0; ++j) {
                r_ptrs[j] = r_buf.data() + static_cast<size_t>(j) * max_wire;
            }
            Workspace enc_scr(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, 1u));
            FUZZ_CHECK(std::as_const(enc).emit_repair_set(reps.data(), e0, r_ptrs.data(), enc_scr) ==
                       Status::Ok);

            std::vector<uint32_t> rx_ids;
            std::vector<const uint8_t*> rx_ptrs;
            rx_ids.reserve(K);
            rx_ptrs.reserve(K);
            rx_ids.push_back(0u);
            rx_ptrs.push_back(src_ptrs[0]);
            for (uint32_t j = 0u; j < e0; ++j) {
                rx_ids.push_back(K + reps[j]);
                rx_ptrs.push_back(r_ptrs[j]);
            }

            // Strictly 64B-aligned 0xA5-poisoned external workspace with nonzero prefix!
            const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, num_threads);
            const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
            std::vector<uint8_t> backing(dec_req + 128u, 0xA5u);
            const uintptr_t d_addr = (reinterpret_cast<uintptr_t>(backing.data()) + 63u) & ~uintptr_t{63u};
            Workspace dec_ws = Workspace::from_external(reinterpret_cast<uint8_t*>(d_addr), dec_req + 64u);
            uint8_t* pfx = static_cast<uint8_t*>(dec_ws.alloc_bytes(pfx_len, 1u));
            FUZZ_CHECK(pfx != nullptr);
            std::memset(pfx, 0xA5, pfx_len);

            std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
            }
            FountainDecodeStats st{};
            {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                ScopedFountainDiag diag_guard;
#endif
                FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                               K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                               dec_ws, pfor, cfg, &st) == Status::Ok);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                FUZZ_CHECK(serval::detail::fountain_diag_get(kDiagMidpointBypass) == 1u);
                FUZZ_CHECK(serval::detail::fountain_diag_get(kDiagLastBypassDualPacked) ==
                           ((K % 2u == 0u) ? 1u : 0u));
#endif
            }
            FUZZ_CHECK(dec_ws.used() == pfx_len);
            check_all_filled(pfx, pfx_len, 0xA5u);
            FUZZ_CHECK(st.regime == FountainDecodeRegime::RegimeC_Sparse);
            FUZZ_CHECK(st.lost_source_count == e0);
            for (uint32_t i = 0u; i < K; ++i) {
                FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
            }
        } else {
            // Part 2: Pooled GF32 tight-WS rollback -> fallback Status::Ok witness (K=258, e0=170, S=64)
            constexpr uint32_t K = 258u;
            constexpr uint32_t e0 = 170u;
            constexpr size_t S = 64u;
            const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = K + 1u;
            cfg.parallel_min_work_bytes = 0u;
            cfg.parallel_min_slab_bytes = 64u;

            const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(2u, 8u);
            SyncParallelCtx pctx{num_threads, fdp.ConsumeBool(), fdp.ConsumeBool()};
            const ParallelForFn pfor{&sync_parallel_dispatch, &pctx, num_threads};

            std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
            std::vector<const uint8_t*> src_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
                fill_deterministic_packet(
                    row, S, seed ^ (static_cast<uint64_t>(i) * 0xD1B54A32D192ED03ull));
                src_ptrs[i] = row;
            }
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            FUZZ_CHECK(enc.encode_block(src_ptrs.data(), ParallelForFn{}) == Status::Ok);

            std::vector<uint32_t> reps(e0);
            for (uint32_t j = 0u; j < e0; ++j) {
                reps[j] = 70000u + j * 131u;
            }
            std::vector<uint8_t> r_buf(static_cast<size_t>(e0) * max_wire, 0xCCu);
            std::vector<uint8_t*> r_ptrs(e0);
            for (uint32_t j = 0u; j < e0; ++j) {
                r_ptrs[j] = r_buf.data() + static_cast<size_t>(j) * max_wire;
            }
            Workspace enc_scr(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, 1u));
            FUZZ_CHECK(std::as_const(enc).emit_repair_set(reps.data(), e0, r_ptrs.data(), enc_scr) ==
                       Status::Ok);

            std::vector<uint32_t> rx_ids;
            std::vector<const uint8_t*> rx_ptrs;
            rx_ids.reserve(K);
            rx_ptrs.reserve(K);
            for (uint32_t i = 0u; i < K - e0; ++i) {
                rx_ids.push_back(i);
                rx_ptrs.push_back(src_ptrs[i]);
            }
            for (uint32_t j = 0u; j < e0; ++j) {
                rx_ids.push_back(K + reps[j]);
                rx_ptrs.push_back(r_ptrs[j]);
            }

            // Sweep tight capacity across [384 KiB, 768 KiB] hitting OOM, fallback Ok, and par Ok,
            // plus verify strict error sentinels on WorkspaceTooSmall AND a guaranteed-succeeding
            // tight fallback capacity (544 KiB) so regressions rejecting [384, 768] KiB cannot hide!
            const size_t tight_cap =
                fdp.ConsumeIntegralInRange<size_t>(384u * 1024u, 768u * 1024u);
            const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
            std::vector<uint8_t> backing(tight_cap + 128u, 0xA5u);
            const uintptr_t d_addr = (reinterpret_cast<uintptr_t>(backing.data()) + 63u) & ~uintptr_t{63u};
            Workspace dec_ws = Workspace::from_external(reinterpret_cast<uint8_t*>(d_addr), tight_cap + 64u);
            uint8_t* pfx = static_cast<uint8_t*>(dec_ws.alloc_bytes(pfx_len, 1u));
            FUZZ_CHECK(pfx != nullptr);
            std::memset(pfx, 0xA5, pfx_len);

            std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
            }
            const FountainDecodeStats st_sentinel = make_stats_sentinel();
            FountainDecodeStats st = st_sentinel;
            const Status rc = FountainDecoder::decode_block_stateless(
                K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(), dec_ws, pfor, cfg, &st);
            FUZZ_CHECK(rc == Status::Ok || rc == Status::WorkspaceTooSmall);
            FUZZ_CHECK(dec_ws.used() == pfx_len);
            check_all_filled(pfx, pfx_len, 0xA5u);
            if (rc == Status::Ok) {
                FUZZ_CHECK(st.k == K && st.lost_source_count == e0);
                for (uint32_t i = 0u; i < K; ++i) {
                    FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
                }
            } else {
                // On WorkspaceTooSmall, caller stats & output buffers MUST remain untouched!
                FUZZ_CHECK(stats_equal(st, st_sentinel));
                check_all_filled(out_buf.data(), out_buf.size(), 0x5Au);

                // Guaranteed-succeeding tight fallback witness (544 KiB, well inside [467, 631] KiB):
                constexpr size_t kTightFallbackCap = 544u * 1024u;
                std::vector<uint8_t> fb_backing(kTightFallbackCap + 128u, 0xA5u);
                const uintptr_t fb_addr =
                    (reinterpret_cast<uintptr_t>(fb_backing.data()) + 63u) & ~uintptr_t{63u};
                Workspace fb_ws = Workspace::from_external(
                    reinterpret_cast<uint8_t*>(fb_addr), kTightFallbackCap + 64u);
                uint8_t* fb_pfx = static_cast<uint8_t*>(fb_ws.alloc_bytes(pfx_len, 1u));
                FUZZ_CHECK(fb_pfx != nullptr);
                std::memset(fb_pfx, 0xA5, pfx_len);
                FountainDecodeStats fb_st = st_sentinel;
                FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                               K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                               fb_ws, pfor, cfg, &fb_st) == Status::Ok);
                FUZZ_CHECK(fb_ws.used() == pfx_len);
                check_all_filled(fb_pfx, pfx_len, 0xA5u);
                FUZZ_CHECK(fb_st.k == K && fb_st.lost_source_count == e0);
                for (uint32_t i = 0u; i < K; ++i) {
                    FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
                }
            }
        }
        return;
    }

    if (sub <= 6u) {
        // 4d (W-2 [W2-S0] Auto 32-Band Memo & Min-Heap + High-Coord U32 + Shortened eval_ghost +
        //     sort_repair_pairs 32/33 Final-Pair Inversion + Forced Hybrid):
        //   sub4d == 0: Forced RegimeBC_Hybrid (dense_block_min_packets = 4)
        //   sub4d == 1: Automatic [W2-S0] classification (dense_block_min_packets = 0, T >= 512 > 256,
        //               multiple singleton blocks sharing upper bands -> single_blk_memo[32] + min-heap!)
        //   sub4d == 2: Forced pure-sparse (dense_block_min_packets = K + 1) with 32/33 inversion + 0xFFFFFFFF!
        const uint8_t sub4d = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
        static constexpr uint32_t kS0Ks[] = {33u, 65u, 129u, 257u, 513u, 1025u};
        static constexpr uint32_t kAutoKs[] = {257u, 513u, 1025u};  // Guarantees T >= 512 > 256!
        static constexpr size_t kS0Sizes[] = {1u, 17u, 64u, 123u, 127u, 257u};
        const uint32_t K = (sub4d == 1u) ? fdp.PickValueInArray(kAutoKs) : fdp.PickValueInArray(kS0Ks);
        const size_t S = fdp.PickValueInArray(kS0Sizes);
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

        const bool hybrid_mode = (sub4d == 0u) && (K >= 65u);
        const bool auto_s0_mode = (sub4d == 1u);
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = hybrid_mode ? 4u : (auto_s0_mode ? 0u : (K + 1u));
        cfg.parallel_min_work_bytes = 0u;
        cfg.parallel_min_slab_bytes = 64u;
        const uint32_t num_threads = fdp.ConsumeIntegralInRange<uint32_t>(1u, 4u);
        SyncParallelCtx pctx{num_threads, fdp.ConsumeBool(), fdp.ConsumeBool()};
        const ParallelForFn pfor =
            (num_threads > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, num_threads}
                               : ParallelForFn{};

        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(
                row, S, seed ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ull));
            src_ptrs[i] = row;
        }
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);

        const bool test_32_33_inv = (K >= 65u) && !hybrid_mode && !auto_s0_mode && fdp.ConsumeBool();
        uint32_t e0 = 0u;
        std::vector<uint32_t> reps;
        if (test_32_33_inv) {
            e0 = fdp.ConsumeBool() ? 32u : 33u;
            const uint32_t surplus = fdp.ConsumeBool() ? 1u : 0u;
            reps.reserve(e0 + surplus);
            // Scatter across upper U32 bands [17..31], ending with an inverted final pair!
            uint64_t rng = fdp.ConsumeIntegral<uint64_t>();
            for (uint32_t j = 0u; j < e0 + surplus; ++j) {
                const uint32_t band = 17u + (j % 15u);
                const uint32_t lo_coord = (uint32_t{1u} << band);
                const uint32_t span = (band == 31u) ? (0x7FFFFFFFu) : (uint32_t{1u} << band);
                uint32_t coord = lo_coord + static_cast<uint32_t>(splitmix64(rng) % span);
                if (coord < T) {
                    coord = T + j;
                }
                const uint32_t r = coord - T;
                if (std::find(reps.begin(), reps.end(), r) == reps.end()) {
                    reps.push_back(r);
                }
            }
            // Guarantee exact 0xFFFFFFFF coordinate is present AND final pair is strictly inverted!
            if (std::find(reps.begin(), reps.end(), max_r - 1u) == reps.end() && !reps.empty()) {
                reps.back() = max_r - 1u;
            }
            // P0-1: Always advance `fill_cand` unconditionally on every iteration including collisions!
            uint32_t fill_cand = max_r - 2u;
            while (reps.size() < e0 + surplus) {
                if (std::find(reps.begin(), reps.end(), fill_cand) == reps.end()) {
                    reps.push_back(fill_cand);
                }
                --fill_cand;
            }
            std::sort(reps.begin(), reps.end());
            // Invert ONLY the final pair (classic sort_repair_pairs 32/33 boundary regression)!
            if (reps.size() >= 2u) {
                std::swap(reps[reps.size() - 2u], reps[reps.size() - 1u]);
            }
        } else if (auto_s0_mode) {
            // [W2-S0] Automatic classification (dense_block_min_packets = 0, T >= 512):
            // Place multiple singleton blocks in the SAME upper bands (hitting single_blk_memo[32]!)
            // plus half the time a multi-packet block (hitting make_block_cost_min_heap + branch-and-bound!).
            const bool add_multi_blk = fdp.ConsumeBool();
            const uint32_t multi_n = add_multi_blk ? fdp.ConsumeIntegralInRange<uint32_t>(4u, 12u) : 0u;
            const uint32_t sing_n = fdp.ConsumeIntegralInRange<uint32_t>(16u, 36u);
            e0 = std::min<uint32_t>(K - 1u, multi_n + sing_n);
            if (multi_n > 0u) {
                const uint32_t blk1 = (65536u > T) ? (65536u - T) : 0u;
                for (uint32_t j = 0u; j < multi_n && reps.size() < e0; ++j) {
                    reps.push_back(blk1 + j);
                }
            }
            if (reps.size() < e0) {
                reps.push_back(max_r - 1u);  // 0xFFFFFFFF!
            }
            // Deliberately emit 3+ distinct singleton blocks per upper band so single_blk_seen[band] hits!
            uint64_t rng = fdp.ConsumeIntegral<uint64_t>();
            uint32_t step = 0u;
            while (reps.size() < e0) {
                const uint32_t band = 18u + ((step / 3u) % 13u);  // 3 distinct blocks per band in [18..30]!
                const uint32_t blk_in_band = (uint32_t{1u} << (band - 11u)) + 1u +
                                             static_cast<uint32_t>(splitmix64(rng) & 0x3Fu);
                const uint64_t coord64 = (static_cast<uint64_t>(blk_in_band) * T) +
                                         static_cast<uint64_t>(splitmix64(rng) & (T - 1u));
                if (coord64 >= T && coord64 <= 0xFFFFFFFFull) {
                    const uint32_t r = static_cast<uint32_t>(coord64 - T);
                    if (std::find(reps.begin(), reps.end(), r) == reps.end()) {
                        reps.push_back(r);
                    }
                }
                ++step;
                if (step > 512u) {
                    uint32_t fc = max_r - 2u;
                    while (reps.size() < e0) {
                        if (std::find(reps.begin(), reps.end(), fc) == reps.end()) {
                            reps.push_back(fc);
                        }
                        --fc;
                    }
                    break;
                }
            }
        } else if (hybrid_mode) {
            // 1 dense Tier-3 block (8 consecutive repairs) + scattered high-coord U32 repairs incl. 0xFFFFFFFF!
            const uint32_t dense_n = 8u;
            const uint32_t sparse_n = std::min<uint32_t>(K - dense_n - 1u, 24u);
            e0 = dense_n + sparse_n;
            const uint32_t blk_start = (65536u > T) ? (65536u - T) : 0u;
            for (uint32_t j = 0u; j < dense_n; ++j) {
                reps.push_back(blk_start + j);
            }
            uint64_t rng = fdp.ConsumeIntegral<uint64_t>();
            reps.push_back(max_r - 1u);  // 0xFFFFFFFF!
            uint32_t fb_cand = max_r - 2u;
            while (reps.size() < e0) {
                const uint32_t band = 18u + static_cast<uint32_t>(reps.size() % 14u);
                const uint32_t lo_coord = uint32_t{1u} << band;
                const uint32_t coord = lo_coord | static_cast<uint32_t>(splitmix64(rng) & ((uint32_t{1u} << 16u) - 1u));
                const uint32_t r = (coord >= T) ? (coord - T) : fb_cand--;
                if (std::find(reps.begin(), reps.end(), r) == reps.end()) {
                    reps.push_back(r);
                }
            }
        } else {
            // Pure-sparse U32 across all 20 upper bands [log2(T)..31], including 0xFFFFFFFF!
            e0 = std::min<uint32_t>(K - 1u, fdp.ConsumeIntegralInRange<uint32_t>(20u, 64u));
            reps.push_back(max_r - 1u);
            uint64_t rng = fdp.ConsumeIntegral<uint64_t>();
            for (uint32_t b = 12u; b <= 31u && reps.size() < e0; ++b) {
                const uint32_t lo_c = uint32_t{1u} << b;
                if (lo_c < T) {
                    continue;
                }
                const uint32_t coord = lo_c + static_cast<uint32_t>(splitmix64(rng) & (lo_c - 1u));
                const uint32_t r = coord - T;
                if (std::find(reps.begin(), reps.end(), r) == reps.end()) {
                    reps.push_back(r);
                }
            }
            while (reps.size() < e0) {
                const uint32_t r = static_cast<uint32_t>(splitmix64(rng) % max_r);
                if (std::find(reps.begin(), reps.end(), r) == reps.end()) {
                    reps.push_back(r);
                }
            }
        }

        const uint32_t total_reps = static_cast<uint32_t>(reps.size());
        std::vector<uint8_t> r_buf(static_cast<size_t>(total_reps) * max_wire, 0xCCu);
        std::vector<uint8_t*> r_ptrs(total_reps);
        for (uint32_t j = 0u; j < total_reps; ++j) {
            r_ptrs[j] = r_buf.data() + static_cast<size_t>(j) * max_wire;
        }
        Workspace enc_scr(FountainEncoder::required_emit_set_scratch_bytes(K, S, total_reps, num_threads));
        FUZZ_CHECK(std::as_const(enc).emit_repair_set(
                       reps.data(), total_reps, r_ptrs.data(), enc_scr, pfor) == Status::Ok);

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        rx_ids.reserve(K + (total_reps - e0));
        rx_ptrs.reserve(K + (total_reps - e0));
        for (uint32_t i = e0; i < K; ++i) {
            rx_ids.push_back(i);
            rx_ptrs.push_back(src_ptrs[i]);
        }
        for (uint32_t j = 0u; j < total_reps; ++j) {
            rx_ids.push_back(K + reps[j]);
            rx_ptrs.push_back(r_ptrs[j]);
        }

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
        }
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, num_threads));
        FountainDecodeStats st{};
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K, S, rx_ids.data(), rx_ptrs.data(), nullptr,
                       static_cast<uint32_t>(rx_ids.size()), out_ptrs.data(),
                       dec_ws, pfor, cfg, &st) == Status::Ok);
        FUZZ_CHECK(st.k == K && st.lost_source_count == e0 && st.repair_used_count == e0);
        if (hybrid_mode) {
            FUZZ_CHECK(st.regime == FountainDecodeRegime::RegimeBC_Hybrid);
            FUZZ_CHECK(st.dense_block_count >= 1u && st.sparse_repair_count >= 1u);
        } else if (total_reps == e0) {
            FUZZ_CHECK(st.max_coord == 0xFFFFFFFFu);
        } else if (test_32_33_inv && total_reps == e0 + 1u) {
            // Final pair was swapped so 0xFFFFFFFFu was at reps[n-2] and second-largest at reps[n-1];
            // sort_repair_pairs must exclude 0xFFFFFFFFu as surplus and keep reps.back() as max_coord!
            FUZZ_CHECK(st.max_coord == FountainEncoder::repair_coord(K, reps.back()));
        }
        for (uint32_t i = 0u; i < K; ++i) {
            FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
        }
        return;
    }

    // 4b (sub == 7u — W-2 P0-1): K = T = 2048 1,024-coset-exhaustion Bostan fallback
    //    (both linear subspace AND non-subspace 2048 -> 2049), plus CappedParallelFor high worker IDs!
    constexpr uint32_t K = 2048u;
    constexpr uint32_t T = 2048u;
    const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 16u);
    const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
    const bool non_subspace = fdp.ConsumeBool();

    std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
        fill_deterministic_packet(
            row, S, seed ^ (static_cast<uint64_t>(i) * 0x94D049BB133111EBull));
        src_ptrs[i] = row;
    }

    FountainConfig cfg{};
    cfg.direct_cauchy_max_erasures = 0u;
    cfg.residual_fastpath_max_erasures = 0u;
    cfg.dense_block_min_packets = K + 1u;  // Force pure-sparse RegimeC_Sparse -> Midpoint!
    cfg.parallel_min_work_bytes = 0u;
    cfg.parallel_min_slab_bytes = 64u;
    static constexpr uint32_t kCaps[] = {0u, 1u, 4u};
    cfg.max_parallel_threads = fdp.PickValueInArray(kCaps);

    const bool use_par = fdp.ConsumeBool();
    const uint32_t raw_threads = use_par ? (fdp.ConsumeBool() ? 16u : 4u) : 1u;
    SyncParallelCtx pctx{raw_threads, fdp.ConsumeBool(), /*high_worker_ids=*/use_par};
    const ParallelForFn pfor =
        use_par ? ParallelForFn{&sync_parallel_dispatch, &pctx, raw_threads} : ParallelForFn{};

    Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
    FountainEncoder enc;
    FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
    FUZZ_CHECK(enc.encode_block(src_ptrs.data(), ParallelForFn{}) == Status::Ok);

    // Keep 2 sources in cosets 0 & 1; place remaining 1,022 Left coords in cosets 2..1023
    // (with non_subspace shifting j=2 from 2048 -> 2049 so A_L' is non-constant!), plus 1,024 Right coords.
    std::vector<uint32_t> reps;
    reps.reserve(K - 2u);
    for (uint32_t j = 2u; j < 1024u; ++j) {
        uint32_t coord = j * 1024u;
        if (non_subspace && j == 2u) {
            coord += 1u;
        }
        reps.push_back(coord - T);
    }
    for (uint32_t j = 0u; j < 1024u; ++j) {
        reps.push_back((uint32_t{1u} << 20u) - T + j);
    }
    FUZZ_CHECK(reps.size() == K - 2u);

    std::vector<uint8_t> r_buf(reps.size() * max_wire, 0xCCu);
    std::vector<uint8_t*> r_ptrs(reps.size());
    for (size_t j = 0u; j < reps.size(); ++j) {
        r_ptrs[j] = r_buf.data() + j * max_wire;
    }
    Workspace enc_scr(FountainEncoder::required_emit_set_scratch_bytes(K, S, K - 2u, 1u));
    FUZZ_CHECK(std::as_const(enc).emit_repair_set(
                   reps.data(), static_cast<uint32_t>(reps.size()), r_ptrs.data(), enc_scr) ==
               Status::Ok);

    std::vector<uint32_t> rx_ids;
    std::vector<const uint8_t*> rx_ptrs;
    rx_ids.reserve(K);
    rx_ptrs.reserve(K);
    rx_ids.push_back(0u);
    rx_ptrs.push_back(src_ptrs[0]);
    rx_ids.push_back(1024u);
    rx_ptrs.push_back(src_ptrs[1024]);
    for (size_t j = 0u; j < reps.size(); ++j) {
        rx_ids.push_back(K + reps[j]);
        rx_ptrs.push_back(r_ptrs[j]);
    }

    const size_t dec_req = FountainDecoder::required_workspace_bytes(K, S, cfg, raw_threads);
    const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
    std::vector<uint8_t> backing(dec_req + 128u, 0xA5u);
    const uintptr_t d_addr = (reinterpret_cast<uintptr_t>(backing.data()) + 63u) & ~uintptr_t{63u};
    Workspace dec_ws = Workspace::from_external(reinterpret_cast<uint8_t*>(d_addr), dec_req + 64u);
    uint8_t* pfx = static_cast<uint8_t*>(dec_ws.alloc_bytes(pfx_len, 1u));
    FUZZ_CHECK(pfx != nullptr);
    std::memset(pfx, 0xA5, pfx_len);

    std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
    }
    FountainDecodeStats st{};
    {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
        ScopedFountainDiag diag_guard;
#endif
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                       dec_ws, pfor, cfg, &st) == Status::Ok);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
        FUZZ_CHECK(serval::detail::fountain_diag_get(kDiagMidpointBypass) == 1u);
        if (use_par && cfg.max_parallel_threads != 1u) {
            FUZZ_CHECK(serval::detail::fountain_diag_get(kDiagMidpointParScalar) == 1u);
        } else {
            FUZZ_CHECK(serval::detail::fountain_diag_get(kDiagMidpointParScalar) == 0u);
        }
#endif
    }
    FUZZ_CHECK(dec_ws.used() == pfx_len);
    check_all_filled(pfx, pfx_len, 0xA5u);
    FUZZ_CHECK(st.regime == FountainDecodeRegime::RegimeC_Sparse);
    FUZZ_CHECK(st.lost_source_count == K - 2u);
    for (uint32_t i = 0u; i < K; ++i) {
        FUZZ_CHECK(std::memcmp(out_ptrs[i], src_ptrs[i], S) == 0);
    }
}

// ----------------------------------------------------------------------------
// Track 5: Wave C-4 + Wave C-4.5 + a63-7 (7C) Mode 1 Blind-Spot Closure
// ----------------------------------------------------------------------------
void fuzz_wave_c45_mode1_blindspots(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;

    const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 6u);
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>() | 1ull;

    if (sub == 0u) {
        // 5a (BUG-01): Post-decode_block detached sentinel — immediate workspace destruction,
        //     move semantics, and cross-decoder workspace reuse without UAF or corruption!
        const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 32u);
        const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 64u);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            src_ptrs[i] = row;
        }

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
        Workspace enc_scr(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, enc_ws, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data()) == Status::Ok);

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        std::vector<size_t> rx_lens;
        std::vector<uint8_t> rep0(max_wire, 0u);
        if (K == 1u) {
            rx_ids.push_back(0u);
            rx_ptrs.push_back(src_ptrs[0]);
            rx_lens.push_back(S);
        } else {
            size_t rw = 0u;
            FUZZ_CHECK(std::as_const(enc).emit_repair(0u, ByteSpan{rep0.data(), max_wire}, enc_scr, &rw) ==
                       Status::Ok);
            for (uint32_t i = 1u; i < K; ++i) {
                rx_ids.push_back(i);
                rx_ptrs.push_back(src_ptrs[i]);
                rx_lens.push_back(S);
            }
            rx_ids.push_back(K);
            rx_ptrs.push_back(rep0.data());
            rx_lens.push_back(rw);
        }

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
        }

        // (1) Scoped workspace destroyed immediately after decode_block() -> zero heap-UAF!
        {
            FountainDecoder dec;
            {
                const size_t req = FountainDecoder::required_workspace_bytes(K, S);
                std::vector<uint8_t> tmp_arena(req + 64u, 0xCCu);
                Workspace tmp_ws = Workspace::from_external(tmp_arena.data(), tmp_arena.size());
                FUZZ_CHECK(dec.decode_block(K, S, rx_ids.data(), rx_ptrs.data(), rx_lens.data(),
                                            K, out_ptrs.data(), tmp_ws) == Status::Ok);
                FUZZ_CHECK(std::memcmp(out_buf.data(), src_buf.data(), src_buf.size()) == 0);
                std::memset(tmp_arena.data(), 0xDD, tmp_arena.size());
            }
            FUZZ_CHECK(dec.initialized() && !dec.can_decode());
            FUZZ_CHECK(dec.source_count() == K && dec.packet_bytes() == S && dec.last_stats().k == K);
            FUZZ_CHECK(dec.add_packet(0u, ConstByteSpan{src_ptrs[0], S}) == Status::InvalidArgument);
            FUZZ_CHECK(dec.decode(out_ptrs.data()) == Status::InvalidArgument);

            FountainDecoder moved_dec(std::move(dec));
            FUZZ_CHECK(!dec.initialized() && !dec.can_decode());
            FUZZ_CHECK(moved_dec.initialized() && !moved_dec.can_decode());
            FUZZ_CHECK(moved_dec.add_packet(0u, ConstByteSpan{src_ptrs[0], S}) == Status::InvalidArgument);
            FUZZ_CHECK(moved_dec.decode(out_ptrs.data()) == Status::InvalidArgument);

            FountainDecoder assigned_dec;
            assigned_dec = std::move(moved_dec);
            FUZZ_CHECK(!moved_dec.initialized() && assigned_dec.initialized() && !assigned_dec.can_decode());
            FUZZ_CHECK(assigned_dec.add_packet(0u, ConstByteSpan{src_ptrs[0], S}) == Status::InvalidArgument);
            FUZZ_CHECK(assigned_dec.decode(out_ptrs.data()) == Status::InvalidArgument);
        }

        // (2) Cross-decoder workspace reuse (a.decode_block -> ws.reset -> b.reset):
        {
            const size_t req = FountainDecoder::required_workspace_bytes(K, S);
            std::vector<uint8_t> shared_mem(req + 64u, 0xCCu);
            Workspace ws = Workspace::from_external(shared_mem.data(), shared_mem.size());
            FountainDecoder a;
            FUZZ_CHECK(a.decode_block(K, S, rx_ids.data(), rx_ptrs.data(), rx_lens.data(),
                                      K, out_ptrs.data(), ws) == Status::Ok);
            FUZZ_CHECK(a.initialized() && !a.can_decode());

            ws.reset();
            FountainDecoder b;
            FUZZ_CHECK(b.reset(K, S, ws) == Status::Ok);
            FUZZ_CHECK(a.add_packet(rx_ids[0], ConstByteSpan{rx_ptrs[0], rx_lens[0]}) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(a.decode(out_ptrs.data()) == Status::InvalidArgument);
            FUZZ_CHECK(b.received_count() == 0u && !b.can_decode());

            for (uint32_t i = 0u; i < K; ++i) {
                FUZZ_CHECK(b.add_packet(rx_ids[i], ConstByteSpan{rx_ptrs[i], rx_lens[i]}) == Status::Ok);
            }
            FUZZ_CHECK(b.can_decode());
            std::fill(out_buf.begin(), out_buf.end(), uint8_t{0x33u});
            FUZZ_CHECK(b.decode(out_ptrs.data()) == Status::Ok);
            FUZZ_CHECK(std::memcmp(out_buf.data(), src_buf.data(), src_buf.size()) == 0);
        }
        return;
    }

    if (sub == 1u) {
        // 5b (#3.1): FountainDecoder::required_disjoint_decode_block_workspace_bytes sizing
        //     + live 1T/4T exact-fit decode_block & decode_block_stateless with HWM bounds!
        FUZZ_CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(0u, 64u) == 0u);
        FUZZ_CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(64u, 0u) == 0u);
        FUZZ_CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                       kMaxDomainSize, 64u) == 0u);
        FUZZ_CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(1024u, 1408u, {}, 0u) ==
                   FountainDecoder::required_disjoint_decode_block_workspace_bytes(1024u, 1408u, {}, 1u));
        FUZZ_CHECK(FountainDecoder::required_disjoint_decode_block_workspace_bytes(1024u, 1408u, {}, 1u) <
                   FountainDecoder::required_workspace_bytes(1024u, 1408u, {}, 1u));
        const size_t disj_16k =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(16384u, 65536u, {}, 1u);
#if SIZE_MAX > UINT32_MAX
        FUZZ_CHECK(disj_16k > 0u && disj_16k < size_t{128u} * 1024u * 1024u);
#else
        FUZZ_CHECK(disj_16k == 0u);
#endif

        static constexpr uint32_t kKs[] = {1u, 8u, 32u, 64u, 129u, 257u};
        static constexpr size_t kSs[] = {1u, 17u, 128u, 513u, 1408u};
        const uint32_t K = fdp.PickValueInArray(kKs);
        size_t S = fdp.PickValueInArray(kSs);
        if (K >= 257u && S > 513u) {
            S = 513u;
        }
        const FountainConfig cfg = pick_config(fdp);
        const uint32_t nt = fdp.ConsumeBool() ? 1u : fdp.ConsumeIntegralInRange<uint32_t>(2u, 4u);
        SyncParallelCtx pctx{nt, fdp.ConsumeBool(), fdp.ConsumeBool()};
        const ParallelForFn pfor =
            (nt > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, nt} : ParallelForFn{};

        const size_t disj_req =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, nt);
        const size_t full_req = FountainDecoder::required_workspace_bytes(K, S, cfg, nt);
        FUZZ_CHECK(disj_req > 0u && disj_req <= full_req);

        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ull));
            src_ptrs[i] = row;
        }

        const uint32_t e0 = (K == 1u) ? 0u : fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min<uint32_t>(K, 16u));
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
        Workspace enc_scr(FountainEncoder::required_const_emit_scratch_bytes(K, S, nt));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data(), pfor) == Status::Ok);

        std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_wire, 0u);
        std::vector<uint8_t*> rep_ptrs(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            rep_ptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_wire;
        }
        if (e0 > 0u) {
            FUZZ_CHECK(std::as_const(enc).emit_repair_batch(0u, e0, rep_ptrs.data(), enc_scr, pfor) ==
                       Status::Ok);
        }

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        std::vector<size_t> rx_lens;
        rx_ids.reserve(K);
        rx_ptrs.reserve(K);
        rx_lens.reserve(K);
        for (uint32_t i = e0; i < K; ++i) {
            rx_ids.push_back(i);
            rx_ptrs.push_back(src_ptrs[i]);
            rx_lens.push_back(S);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            rx_ids.push_back(K + i);
            rx_ptrs.push_back(rep_ptrs[i]);
            rx_lens.push_back(FountainEncoder::repair_wire_bytes_for_index(S, K, i));
        }

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
        }

        const size_t skew = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        const size_t pfx_len = fdp.ConsumeIntegralInRange<size_t>(0u, 63u);
        std::vector<uint8_t> ws_mem(skew + pfx_len + disj_req + 64u, 0xCCu);
        Workspace ws = Workspace::from_external(ws_mem.data() + skew, pfx_len + disj_req);
        uint8_t* pfx = (pfx_len > 0u) ? static_cast<uint8_t*>(ws.alloc_bytes(pfx_len, 1u)) : nullptr;
        if (pfx != nullptr) {
            std::memset(pfx, 0xA5, pfx_len);
        }
        const Workspace::Mark m0 = ws.mark();
        FountainDecodeStats st{};
        if (fdp.ConsumeBool()) {
            FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                           K, S, rx_ids.data(), rx_ptrs.data(), rx_lens.data(), K,
                           out_ptrs.data(), ws, pfor, cfg, &st) == Status::Ok);
            FUZZ_CHECK(ws.mark().offset == m0.offset && ws.mark().generation == m0.generation);
        } else {
            FountainDecoder dec;
            FUZZ_CHECK(dec.decode_block(K, S, rx_ids.data(), rx_ptrs.data(), rx_lens.data(), K,
                                        out_ptrs.data(), ws, pfor, cfg) == Status::Ok);
            st = dec.last_stats();
            FUZZ_CHECK(dec.initialized() && !dec.can_decode());
        }
        FUZZ_CHECK(ws.high_water_mark() <= pfx_len + disj_req);
        if (pfx != nullptr) {
            check_all_filled(pfx, pfx_len, 0xA5u);
        }
        FUZZ_CHECK(st.k == K && st.lost_source_count == e0);
        FUZZ_CHECK(std::memcmp(out_buf.data(), src_buf.data(), src_buf.size()) == 0);
        return;
    }

    if (sub == 2u) {
        // 5c (BUG-07): Backward-seek sequential DFS continuation in BOTH emit_repair &
        //     emit_repair_planes (Full policy), plus terminal 0xFFFFFC00..0xFFFFFFFF wrap-free!
        const bool terminal_case = fdp.ConsumeBool();
        const uint32_t K = terminal_case ? 1024u : (fdp.ConsumeBool() ? 1024u : 1025u);
        const uint32_t T = FountainEncoder::domain_size(K);
        static constexpr size_t kB7Sizes[] = {1u, 17u, 128u, 1408u, 1409u};
        size_t S = fdp.PickValueInArray(kB7Sizes);
        if (K > 1024u && S > 128u) {
            S = 128u;
        }
        const size_t L = quarter_plane_bytes(S);
        const size_t wl = FountainEncoder::max_repair_wire_bytes(S);

        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0xD1B54A32D192ED03ull));
            src_ptrs[i] = row;
        }

        Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
        Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full));
        Workspace csc(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
        Workspace zero_scr;
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data()) == Status::Ok);

        std::vector<uint8_t> bbuf(256u * wl), got(wl), ref(wl);
        std::vector<uint8_t*> bptrs(256u);
        for (uint32_t i = 0u; i < 256u; ++i) {
            bptrs[i] = bbuf.data() + static_cast<size_t>(i) * wl;
        }
        std::vector<uint8_t> pbuf(4u * L);
        QuarterPlaneView qv{{pbuf.data(), pbuf.data() + L, pbuf.data() + 2u * L, pbuf.data() + 3u * L},
                            L, L};
        std::vector<uint8_t> packed(wl);

        auto verify_zero_wire = [&](uint32_t coord) noexcept {
            const uint32_t ridx = coord - T;
            size_t w1 = 0u, w2 = 0u;
            FUZZ_CHECK(enc.emit_repair(ridx, ByteSpan{got.data(), wl}, zero_scr, &w1) == Status::Ok);
            FUZZ_CHECK(std::as_const(enc).emit_repair(ridx, ByteSpan{ref.data(), wl}, csc, &w2) ==
                       Status::Ok);
            FUZZ_CHECK(w1 == w2 && std::memcmp(got.data(), ref.data(), w1) == 0);
        };
        auto verify_zero_planes = [&](uint32_t coord) noexcept {
            const uint32_t ridx = coord - T;
            size_t w2 = 0u;
            FUZZ_CHECK(enc.emit_repair_planes(ridx, qv, zero_scr) == Status::Ok);
            FUZZ_CHECK(std::as_const(enc).emit_repair(ridx, ByteSpan{ref.data(), wl}, csc, &w2) ==
                       Status::Ok);
            fountain_pack_from_planes(qv.plane[0], qv.plane[1], qv.plane[2], qv.plane[3],
                                      S, w2, packed.data());
            FUZZ_CHECK(std::memcmp(packed.data(), ref.data(), w2) == 0);
        };

        if (!terminal_case) {
            const uint32_t ep2 = 2u << 16u;
            // Warm leaf 3 -> backward batch leaf 0 -> 0-scratch seq leaf 1 (wire) & leaf 2 (planes)
            // -> backward hit leaf 0 -> 0-scratch high-water leaf 4!
            FUZZ_CHECK(enc.emit_repair_batch((ep2 + 3u * 256u) - T, 256u, bptrs.data(), sc) == Status::Ok);
            FUZZ_CHECK(enc.emit_repair_batch(ep2 - T, 256u, bptrs.data(), sc) == Status::Ok);
            verify_zero_wire(ep2 + 256u);
            verify_zero_planes(ep2 + 512u);
            verify_zero_wire(ep2 + 7u);
            verify_zero_wire(ep2 + 4u * 256u);

            // Fresh epoch 5: batch 0 -> batch 3 -> resident single leaf 0 -> 0-scratch unseen leaf 1!
            const uint32_t ep5 = 5u << 16u;
            FUZZ_CHECK(enc.emit_repair_batch(ep5 - T, 256u, bptrs.data(), sc) == Status::Ok);
            FUZZ_CHECK(enc.emit_repair_batch((ep5 + 3u * 256u) - T, 256u, bptrs.data(), sc) == Status::Ok);
            verify_zero_wire(ep5 + 19u);
            verify_zero_wire(ep5 + 256u);
        } else {
            // Terminal 0xFFFFFC00..0xFFFFFFFF wrap-free backward-seek continuation!
            // Warm leaf 2 (0xFFFFFE00) -> backward leaf 0 (0xFFFFFC00) -> 0-scratch sequential
            // continuation across leaf 1 (0xFFFFFD00), resident leaf 2 (0xFFFFFE00),
            // leaf 3 start (0xFFFFFF00), and resident terminal coord 0xFFFFFFFF!
            const uint32_t term_base = 0xFFFFFC00u;
            FUZZ_CHECK(enc.emit_repair_batch((term_base + 2u * 256u) - T, 256u, bptrs.data(), sc) ==
                       Status::Ok);
            FUZZ_CHECK(enc.emit_repair_batch(term_base - T, 256u, bptrs.data(), sc) == Status::Ok);
            for (uint32_t tc : {uint32_t{0xFFFFFD00u}, uint32_t{0xFFFFFE00u},
                                uint32_t{0xFFFFFF00u}, uint32_t{0xFFFFFFFFu}}) {
                verify_zero_wire(tc);
                verify_zero_planes(tc);
            }
            FUZZ_CHECK(enc.emit_repair(FountainEncoder::max_repair_count(K),
                                       ByteSpan{got.data(), wl}, zero_scr) ==
                       Status::CapacityExceeded);
            FUZZ_CHECK(enc.emit_repair_planes(FountainEncoder::max_repair_count(K), qv, zero_scr) ==
                       Status::CapacityExceeded);
        }
        return;
    }

    if (sub == 3u) {
        // 5d: S in {8191, 8192, 8193} vertical slabs + constrained-scratch borrowed-survivor overlap
        //     (SerialDescMemmove, SerialAscMemmove, StripeStage, SelfMemmove, T5-P0-1 guard)!
        if (fdp.ConsumeBool()) {
            // Vertical slabs S in {8191, 8192, 8193}:
            static constexpr size_t kSlabSs[] = {8191u, 8192u, 8193u};
            const uint32_t K = fdp.ConsumeBool() ? 16u : 32u;
            const size_t S = fdp.PickValueInArray(kSlabSs);
            const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
            const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(1u, K / 2u);

            std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
            std::vector<const uint8_t*> src_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
                fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x94D049BB133111EBull));
                src_ptrs[i] = row;
            }
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = fdp.ConsumeBool() ? FountainConfig::kAutoThreshold : 0u;
            cfg.residual_fastpath_max_erasures = fdp.ConsumeBool() ? FountainConfig::kAutoThreshold : 0u;
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
            Workspace enc_scr(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
            FountainEncoder enc;
            FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            FUZZ_CHECK(enc.encode_block(src_ptrs.data()) == Status::Ok);

            const uint32_t start_r = fdp.ConsumeBool() ? 0u : 65536u;
            std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_wire);
            std::vector<uint8_t*> rep_ptrs(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                rep_ptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_wire;
            }
            FUZZ_CHECK(std::as_const(enc).emit_repair_batch(start_r, e0, rep_ptrs.data(), enc_scr) ==
                       Status::Ok);

            std::vector<uint32_t> rx_ids;
            std::vector<const uint8_t*> rx_ptrs;
            rx_ids.reserve(K);
            rx_ptrs.reserve(K);
            for (uint32_t i = e0; i < K; ++i) {
                rx_ids.push_back(i);
                rx_ptrs.push_back(src_ptrs[i]);
            }
            for (uint32_t i = 0u; i < e0; ++i) {
                rx_ids.push_back(K + start_r + i);
                rx_ptrs.push_back(rep_ptrs[i]);
            }
            std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
            }
            Workspace dec_ws(FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 1u));
            FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                           K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                           dec_ws, ParallelForFn{}, cfg) == Status::Ok);
            FUZZ_CHECK(std::memcmp(out_buf.data(), src_buf.data(), src_buf.size()) == 0);
        } else {
            // Constrained-scratch borrowed-survivor overlap modes (SerialDescMemmove,
            // SerialAscMemmove, StripeStage, SelfMemmove, & T5-P0-1 mixed cross+self guard)!
            const uint8_t ov_kind = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
            SyncParallelCtx pctx{4u, fdp.ConsumeBool(), fdp.ConsumeBool()};
            const ParallelForFn pfor{&sync_parallel_dispatch, &pctx, 4u};

            if (ov_kind <= 2u) {
                constexpr uint32_t K = 64u;
                constexpr size_t S = 4096u;  // 256 KiB total >> 64 KiB tight workspace!
                std::vector<uint8_t> truth(static_cast<size_t>(K) * S);
                for (uint32_t i = 0u; i < K; ++i) {
                    fill_deterministic_packet(
                        truth.data() + static_cast<size_t>(i) * S, S,
                        seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
                }
                std::vector<uint32_t> ids(K);
                std::iota(ids.begin(), ids.end(), 0u);
                std::vector<size_t> lens(K, S);
                std::vector<const uint8_t*> in_p(K);
                std::vector<uint8_t*> out_p(K);
                std::vector<uint8_t> arena(static_cast<size_t>(K) * S + 64u, 0x55u);

                if (ov_kind == 0u) {
                    // Monotonic +1 (SerialDescMemmove) AND -1 (SerialAscMemmove)!
                    for (bool desc : {true, false}) {
                        const size_t in_off = desc ? 0u : 1u;
                        const size_t out_off = desc ? 1u : 0u;
                        std::memcpy(arena.data() + in_off, truth.data(), truth.size());
                        for (uint32_t i = 0u; i < K; ++i) {
                            in_p[i] = arena.data() + in_off + static_cast<size_t>(i) * S;
                            out_p[i] = arena.data() + out_off + static_cast<size_t>(i) * S;
                        }
                        Workspace tight_ws(64u * 1024u);
                        FountainDecoder dec;
                        FUZZ_CHECK(dec.decode_block(K, S, ids.data(), in_p.data(), lens.data(), K,
                                                    out_p.data(), tight_ws, pfor) == Status::Ok);
                        for (uint32_t i = 0u; i < K; ++i) {
                            FUZZ_CHECK(std::memcmp(out_p[i], truth.data() + static_cast<size_t>(i) * S, S) == 0);
                        }
                    }
                    return;
                } else if (ov_kind == 1u) {
                    // Exact cyclic permutation out[i] = in[(i + 7) % K] (StripeStage)!
                    std::memcpy(arena.data(), truth.data(), truth.size());
                    for (uint32_t i = 0u; i < K; ++i) {
                        in_p[i] = arena.data() + static_cast<size_t>(i) * S;
                        out_p[i] = arena.data() + static_cast<size_t>((i + 7u) % K) * S;
                    }
                } else {
                    // Self-overlap only: out[i] = in[i] + 3 inside independent (S+8) slots (SelfMemmove)!
                    arena.assign(static_cast<size_t>(K) * (S + 8u), 0x33u);
                    for (uint32_t i = 0u; i < K; ++i) {
                        uint8_t* slot = arena.data() + static_cast<size_t>(i) * (S + 8u);
                        std::memcpy(slot, truth.data() + static_cast<size_t>(i) * S, S);
                        in_p[i] = slot;
                        out_p[i] = slot + 3u;
                    }
                }
                Workspace tight_ws(64u * 1024u);
                FountainDecoder dec;
                FUZZ_CHECK(dec.decode_block(K, S, ids.data(), in_p.data(), lens.data(), K,
                                            out_p.data(), tight_ws, pfor) == Status::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    FUZZ_CHECK(std::memcmp(out_p[i], truth.data() + static_cast<size_t>(i) * S, S) == 0);
                }
            } else {
                // T5-P0-1 guard: K=3, S=65, {A, B, C} -> {B, A, C+1} MUST NEVER select StripeStage!
                constexpr uint32_t K = 3u;
                constexpr size_t S = 65u;
                std::vector<uint8_t> origA(S), origB(S), origC(S);
                fill_deterministic_packet(origA.data(), S, seed ^ 1ull);
                fill_deterministic_packet(origB.data(), S, seed ^ 2ull);
                fill_deterministic_packet(origC.data(), S, seed ^ 3ull);
                const uint32_t pids[3] = {0u, 1u, 2u};
                const size_t plens[3] = {S, S, S};
                const size_t cap = fdp.ConsumeIntegralInRange<size_t>(512u, 2048u);
                std::vector<uint8_t> bufA = origA;
                std::vector<uint8_t> bufB = origB;
                std::vector<uint8_t> bufC(S + 1u, 0xEEu);
                std::memcpy(bufC.data(), origC.data(), S);
                const uint8_t* in_p[3] = {bufA.data(), bufB.data(), bufC.data()};
                uint8_t* out_p[3] = {bufB.data(), bufA.data(), bufC.data() + 1u};
                Workspace tws(cap);
                FountainDecoder dec;
                const Status rc = dec.decode_block(K, S, pids, in_p, plens, K, out_p, tws);
                FUZZ_CHECK(rc == Status::WorkspaceTooSmall || rc == Status::Ok);
                if (rc == Status::WorkspaceTooSmall) {
                    FUZZ_CHECK(bufA == origA && bufB == origB &&
                               std::memcmp(bufC.data(), origC.data(), S) == 0 && bufC[S] == 0xEEu);
                } else {
                    FUZZ_CHECK(std::memcmp(out_p[0], origA.data(), S) == 0 &&
                               std::memcmp(out_p[1], origB.data(), S) == 0 &&
                               std::memcmp(out_p[2], origC.data(), S) == 0);
                }
            }
        }
        return;
    }

    if (sub == 4u) {
        // 5e: NoDfs 0 -> 1 -> 2 -> 3 -> 0 (incl. S = 4096 consecutive even -> odd epoch
        //     tensor-split rebase) + real std::thread concurrent const emission parity!
        const bool jumbo_tensor = fdp.ConsumeBool();
        const uint32_t K = jumbo_tensor ? 257u : (fdp.ConsumeBool() ? 257u : 513u);
        const size_t S = jumbo_tensor ? 4096u : (fdp.ConsumeBool() ? 17u : 128u);
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
        const size_t L = quarter_plane_bytes(S);

        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0xA0761D6478BD642Full));
            src_ptrs[i] = row;
        }

        Workspace nodfs_ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
        Workspace min_ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
        Workspace mscr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::NoDfs));
        Workspace rscr(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
        FountainEncoder enc;
        FountainEncoder ref_enc;
        FUZZ_CHECK(enc.reset(K, S, nodfs_ws, FountainCachePolicy::NoDfs) == Status::Ok);
        FUZZ_CHECK(ref_enc.reset(K, S, min_ws, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data()) == Status::Ok);
        FUZZ_CHECK(ref_enc.encode_block(src_ptrs.data()) == Status::Ok);

        // Warm NoDfs lifecycle: ep 0 (borrow) -> ep 1 (reclaim) -> ep 2 (even) -> ep 3 (odd tensor-split!) -> ep 0!
        const uint32_t ep0 = 0u;
        const uint32_t ep1 = 65536u - T;
        const uint32_t ep2 = (2u << 16u) - T;
        const uint32_t ep3 = (3u << 16u) - T;
        const std::array<uint32_t, 5u> warm_seq = {ep0 + 7u, ep1 + 11u, ep2 + 5u, ep3 + 9u, ep0 + 19u};
        std::vector<uint8_t> tmp_m(wl), tmp_r(wl);
        for (uint32_t r : warm_seq) {
            size_t wm = 0u, wr = 0u;
            FUZZ_CHECK(enc.emit_repair(r, ByteSpan{tmp_m.data(), wl}, mscr, &wm) == Status::Ok);
            FUZZ_CHECK(std::as_const(ref_enc).emit_repair(r, ByteSpan{tmp_r.data(), wl}, rscr, &wr) ==
                       Status::Ok);
            FUZZ_CHECK(wm == wr && std::memcmp(tmp_m.data(), tmp_r.data(), wm) == 0);
        }

        // Precompute exact reference bytes for 4 distinct targets across epochs 0/1/3/horizon.
        const std::array<uint32_t, 4u> targets = {ep0 + 31u, ep1 + 43u, ep3 + 17u, max_r - 1u};
        std::array<std::vector<uint8_t>, 4u> ref_wires;
        std::array<size_t, 4u> ref_lens{};
        for (size_t i = 0u; i < 4u; ++i) {
            ref_wires[i].assign(wl, 0u);
            FUZZ_CHECK(std::as_const(ref_enc).emit_repair(
                           targets[i], ByteSpan{ref_wires[i].data(), wl}, rscr, &ref_lens[i]) ==
                       Status::Ok);
        }

        // Spawn 2..3 real std::threads concurrently calling const emit_repair* on the warmed NoDfs encoder!
        const uint32_t n_threads = fdp.ConsumeBool() ? 2u : 3u;
        const Tier t_pre = enc.active_tier();
        const uint64_t em_pre = enc.emitted_repairs();
        const FountainEncoder& cenc = enc;
        const size_t cscr_req = std::max(
            FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u),
            FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u, 1u));

        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (uint32_t tid = 0u; tid < n_threads; ++tid) {
            threads.emplace_back([&, tid]() noexcept {
                Workspace tscr(cscr_req);
                std::vector<uint8_t> out(wl, 0xCCu);
                for (size_t i = 0u; i < 4u; ++i) {
                    const size_t idx = (i + tid) & 3u;
                    size_t w = 0u;
                    FUZZ_CHECK(cenc.emit_repair(targets[idx], ByteSpan{out.data(), wl}, tscr, &w) ==
                               Status::Ok);
                    FUZZ_CHECK(w == ref_lens[idx] &&
                               std::memcmp(out.data(), ref_wires[idx].data(), w) == 0);
                }
                std::vector<uint8_t> pbuf(4u * L, 0xBBu);
                QuarterPlaneView pv{{pbuf.data(), pbuf.data() + L, pbuf.data() + 2u * L, pbuf.data() + 3u * L},
                                    L, L};
                const size_t pidx = tid & 3u;
                FUZZ_CHECK(cenc.emit_repair_planes(targets[pidx], pv, tscr) == Status::Ok);
                fountain_pack_from_planes(pv.plane[0], pv.plane[1], pv.plane[2], pv.plane[3],
                                          S, ref_lens[pidx], out.data());
                FUZZ_CHECK(std::memcmp(out.data(), ref_wires[pidx].data(), ref_lens[pidx]) == 0);

                std::vector<uint8_t> set_flat(4u * wl, 0xAAu);
                std::array<uint8_t*, 4u> set_ptrs = {
                    set_flat.data(), set_flat.data() + wl, set_flat.data() + 2u * wl, set_flat.data() + 3u * wl};
                FUZZ_CHECK(cenc.emit_repair_set(targets.data(), 4u, set_ptrs.data(), tscr) == Status::Ok);
                for (size_t i = 0u; i < 4u; ++i) {
                    FUZZ_CHECK(std::memcmp(set_ptrs[i], ref_wires[i].data(), ref_lens[i]) == 0);
                }
            });
        }
        for (std::thread& th : threads) {
            th.join();
        }
        FUZZ_CHECK(enc.active_tier() == t_pre && enc.emitted_repairs() == em_pre);
        return;
    }

    if (sub == 5u) {
        // 5f: K in {2049, 4096, 4097} + rare sampled K in {16385, 32769, 65537} forced pure-sparse
        //     Tier32 RegimeC_Sparse exercising 2D Cantor planar q = 11..16 (incl. q = 14 -> 15 split)!
        const bool rare_large = (fdp.ConsumeIntegralInRange<uint8_t>(0u, 31u) == 0u);
        uint32_t K = 2049u;
        size_t S = 1u;
        if (!rare_large) {
            static constexpr uint32_t kPlanarKs[] = {2049u, 4096u, 4097u};
            K = fdp.PickValueInArray(kPlanarKs);
            S = fdp.ConsumeIntegralInRange<size_t>(1u, 4u);
        } else {
            static constexpr uint32_t kLargeKs[] = {16385u, 32769u, 65537u};
            K = fdp.PickValueInArray(kLargeKs);
            S = 1u;  // Compact 1B payload so q=14/15/16 stays fast under ASan+UBSan!
        }
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = K + 1u;  // Force pure-sparse RegimeC_Sparse!
        cfg.sparse_direct_max_count = 0u;

        // Choose e0 so subproduct tree hits q = 12..13 (regular) or q = 14 / 15 / 16 (rare_large)!
        const uint32_t e0 = (K == 65537u) ? 33000u : ((K * 66u) / 100u);
        std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> src_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            src_ptrs[i] = row;
        }

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data()) == Status::Ok);

        // High-shift Tier32 repairs (coord >= 65536) across scattered distinct coordinates:
        const uint32_t base_r = (T < 65536u) ? (65536u - T) : 0u;
        std::vector<uint32_t> r_idx(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint64_t r = static_cast<uint64_t>(base_r) + static_cast<uint64_t>(i) * 3u;
            r_idx[i] = static_cast<uint32_t>(r % max_r);
        }
        std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_wire);
        std::vector<uint8_t*> rep_ptrs(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            rep_ptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_wire;
        }
        Workspace enc_scr(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, 1u));
        FUZZ_CHECK(std::as_const(enc).emit_repair_set(r_idx.data(), e0, rep_ptrs.data(), enc_scr) ==
                   Status::Ok);

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        rx_ids.reserve(K);
        rx_ptrs.reserve(K);
        for (uint32_t i = e0; i < K; ++i) {
            rx_ids.push_back(i);
            rx_ptrs.push_back(src_ptrs[i]);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            rx_ids.push_back(K + r_idx[i]);
            rx_ptrs.push_back(rep_ptrs[i]);
        }

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
        }
        Workspace dec_ws(FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 1u));
        FountainDecodeStats st{};
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, out_ptrs.data(),
                       dec_ws, ParallelForFn{}, cfg, &st) == Status::Ok);
        FUZZ_CHECK(st.regime == FountainDecodeRegime::RegimeC_Sparse);
        FUZZ_CHECK(st.lost_source_count == e0);
        FUZZ_CHECK(std::memcmp(out_buf.data(), src_buf.data(), src_buf.size()) == 0);
        return;
    }

    // 5g: In-process Scalar vs Host-ISA differential parity on Mode 1 encode & decode!
    if (has_forced_isa()) {
        return;
    }
    struct ScopedIsaReset {
        ~ScopedIsaReset() noexcept { serval::clear_forced_isa(); }
    } isa_reset;
    (void)isa_reset;

    static constexpr uint32_t kDiffKs[] = {17u, 64u, 129u, 257u};
    static constexpr size_t kDiffSs[] = {1u, 3u, 17u, 64u, 129u, 257u};
    const uint32_t K = fdp.PickValueInArray(kDiffKs);
    const size_t S = fdp.PickValueInArray(kDiffSs);
    const FountainCachePolicy pol = pick_policy(fdp);
    const FountainConfig cfg = pick_config(fdp);
    const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min<uint32_t>(K, 48u));
    const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
    const uint32_t start_r = fdp.ConsumeBool() ? 0u : 65536u;

    std::vector<uint8_t> src_buf(static_cast<size_t>(K) * S);
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* row = src_buf.data() + static_cast<size_t>(i) * S;
        fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ull));
        src_ptrs[i] = row;
    }

    auto run_for_isa = [&](bool force_scalar,
                           std::vector<uint8_t>& out_repairs,
                           std::vector<uint8_t>& out_decoded) noexcept {
        if (force_scalar) {
            FUZZ_CHECK(set_forced_isa(IsaLevel::Scalar));
        } else {
            clear_forced_isa();
        }
        Workspace ews(FountainEncoder::required_workspace_bytes(K, S, cfg, pol));
        Workspace escr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, ews, cfg, pol) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(src_ptrs.data()) == Status::Ok);

        out_repairs.assign(static_cast<size_t>(e0) * max_wire, 0u);
        std::vector<uint8_t*> rp(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            rp[i] = out_repairs.data() + static_cast<size_t>(i) * max_wire;
        }
        FUZZ_CHECK(enc.emit_repair_batch(start_r, e0, rp.data(), escr) == Status::Ok);

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        rx_ids.reserve(K);
        rx_ptrs.reserve(K);
        for (uint32_t i = e0; i < K; ++i) {
            rx_ids.push_back(i);
            rx_ptrs.push_back(src_ptrs[i]);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            rx_ids.push_back(K + start_r + i);
            rx_ptrs.push_back(rp[i]);
        }
        out_decoded.assign(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> op(K);
        for (uint32_t i = 0u; i < K; ++i) {
            op[i] = out_decoded.data() + static_cast<size_t>(i) * S;
        }
        Workspace dws(FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 1u));
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K, S, rx_ids.data(), rx_ptrs.data(), nullptr, K, op.data(),
                       dws, ParallelForFn{}, cfg) == Status::Ok);
    };

    std::vector<uint8_t> rep_host, dec_host;
    std::vector<uint8_t> rep_sc, dec_sc;
    run_for_isa(false, rep_host, dec_host);
    run_for_isa(true, rep_sc, dec_sc);
    FUZZ_CHECK(rep_host == rep_sc);
    FUZZ_CHECK(dec_host == dec_sc && dec_host == src_buf);
}

// ----------------------------------------------------------------------------
// Track 6: Wave D Mode 1 (F3-Alt, F2-A, F1-A1/F1-A2, 7.4a, 7.5a)
// ----------------------------------------------------------------------------
void fuzz_wave_d_mode1(FuzzedDataProvider& fdp) noexcept {
    using namespace serval;
    const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u);
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();

    if (sub == 0u) {
        // 6a (F3-Alt): Opt-in incremental_epoch_rebase across Full / NoDfs / Minimal,
        //     multi-epoch Tier-3 crossings, mid-epoch straddle, backward seek, move, re-encode,
        //     AND sampled M==16384 (K=8193, S<=4, Full) zero-L3-thrash TDM path!
        static constexpr uint32_t kKs[] = {16u, 64u, 257u, 513u, 1025u};
        const bool tdm_mode =
            (fdp.remaining_bytes() > 0u) && ((fdp.ConsumeIntegral<uint8_t>() & 0x07u) == 0u);
        const uint32_t K = tdm_mode ? 8193u : fdp.PickValueInArray(kKs);
        const bool compact_mtu =
            !tdm_mode && (fdp.remaining_bytes() > 0u) &&
            ((fdp.ConsumeIntegral<uint8_t>() & 0x07u) == 0u) && (K <= 513u);
        const size_t S = tdm_mode
                             ? fdp.ConsumeIntegralInRange<size_t>(1u, 4u)
                             : (compact_mtu ? size_t{1408u}
                                            : fdp.ConsumeIntegralInRange<size_t>(
                                                  1u, (K >= 513u) ? 65u : 129u));
        const uint32_t T = FountainEncoder::domain_size(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
        const FountainCachePolicy pol =
            tdm_mode ? FountainCachePolicy::Full
                     : static_cast<FountainCachePolicy>(fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u));

        FountainConfig cfg_off{};
        cfg_off.incremental_epoch_rebase = false;
        cfg_off.single_emit_cache_rows = fdp.ConsumeBool() ? 32u : 0u;
        FountainConfig cfg_on = cfg_off;
        cfg_on.incremental_epoch_rebase = true;

        const size_t ws_off = FountainEncoder::required_workspace_bytes(K, S, cfg_off, pol);
        const size_t ws_on = FountainEncoder::required_workspace_bytes(K, S, cfg_on, pol);
        FUZZ_CHECK(ws_off > 0u && ws_on >= ws_off);
        if (pol == FountainCachePolicy::Minimal) {
            FUZZ_CHECK(ws_on == ws_off);
        }

        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> sp(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            sp[i] = row;
        }

        Workspace ews_on(ws_on);
        Workspace ews_ref(FountainEncoder::required_workspace_bytes(
            K, S, cfg_off, FountainCachePolicy::Minimal));
        Workspace scr_on(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol) + 128u);
        uint8_t* const scr_canary = scr_on.alloc<uint8_t>(64u);
        FUZZ_CHECK(scr_canary != nullptr);
        std::memset(scr_canary, 0xA5, 64u);
        const size_t scr_entry_mark = scr_on.used();
        auto check_scr_canary = [&]() noexcept {
            FUZZ_CHECK(scr_on.used() == scr_entry_mark);
            for (size_t bi = 0u; bi < 64u; ++bi) {
                FUZZ_CHECK(scr_canary[bi] == 0xA5u);
            }
        };
        Workspace scr_ref(FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, FountainCachePolicy::Minimal));
        FountainEncoder enc_on;
        FountainEncoder enc_ref;
        FUZZ_CHECK(enc_on.reset(K, S, ews_on, cfg_on, pol) == Status::Ok);
        FUZZ_CHECK(ews_on.high_water_mark() <= ws_on);
        FUZZ_CHECK(enc_ref.reset(K, S, ews_ref, cfg_off, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc_on.encode_block(sp.data()) == Status::Ok);
        FUZZ_CHECK(enc_ref.encode_block(sp.data()) == Status::Ok);

        // Pick active rebase epoch: should_use_epoch_rebase(log_t, ep) is active at ep >= 1
        // for T >= 512 (log_t >= 9), and at ep >= 32 for T < 512 (K <= 256).
        const uint32_t base_ep = (T >= 512u) ? 1u : 32u;
        const uint32_t ep1 = base_ep * 65536u - T;
        const uint32_t ep2 = (base_ep + 1u) * 65536u - T;
        const uint32_t ep3 = (base_ep + 2u) * 65536u - T;
        std::vector<uint8_t> r_on(max_wire, 0xCCu);
        std::vector<uint8_t> r_ref(max_wire, 0x55u);

        auto check_emit = [&](FountainEncoder& e, uint32_t ridx) noexcept {
            const size_t exp_w = FountainEncoder::repair_wire_bytes_for_index(S, K, ridx);
            size_t w1 = 0u, w2 = 0u;
            FUZZ_CHECK(e.emit_repair(ridx, ByteSpan{r_on.data(), r_on.size()}, scr_on, &w1) ==
                       Status::Ok);
            check_scr_canary();
            FUZZ_CHECK(std::as_const(enc_ref).emit_repair(
                           ridx, ByteSpan{r_ref.data(), r_ref.size()}, scr_ref, &w2) == Status::Ok);
            FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && w1 == exp_w && w2 == exp_w &&
                       std::memcmp(r_on.data(), r_ref.data(), exp_w) == 0);
        };

        auto check_batch = [&](FountainEncoder& e, uint32_t start_r, uint32_t count) noexcept {
            std::vector<uint8_t> b_on(static_cast<size_t>(count) * max_wire, 0u);
            std::vector<uint8_t*> bptrs(count);
            for (uint32_t i = 0u; i < count; ++i) {
                bptrs[i] = b_on.data() + static_cast<size_t>(i) * max_wire;
            }
            FUZZ_CHECK(e.emit_repair_batch(start_r, count, bptrs.data(), scr_on) == Status::Ok);
            check_scr_canary();
            // Spot-check first 4, middle straddle pair (count/2 - 1 & count/2), and last 4 packets!
            for (uint32_t i = 0u; i < count; ++i) {
                if (i < 4u || i + 4u >= count || i == count / 2u || i + 1u == count / 2u) {
                    const uint32_t r = start_r + i;
                    const size_t exp_w = FountainEncoder::repair_wire_bytes_for_index(S, K, r);
                    size_t rw = 0u;
                    FUZZ_CHECK(std::as_const(enc_ref).emit_repair(
                                   r, ByteSpan{r_ref.data(), r_ref.size()}, scr_ref, &rw) ==
                               Status::Ok);
                    FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && rw == exp_w &&
                               std::memcmp(bptrs[i], r_ref.data(), exp_w) == 0);
                }
            }
        };

        if (tdm_mode) {
            // Zero-L3-thrash TDM path (M == 16384, dst_stride < 4096, start_off == 0):
            // Step across all 4 16K blocks of ep1 (use_c0=false) -> swap ep2 -> step ep2 (use_c0=true) -> swap ep3!
            check_batch(enc_on, ep1, 16u);
            check_batch(enc_on, ep1 + 16384u - 8u, 16u);
            check_batch(enc_on, ep1 + 32768u - 8u, 16u);
            check_batch(enc_on, ep1 + 49152u - 8u, 16u);
            check_batch(enc_on, ep2 - 8u, 16u);
            check_batch(enc_on, ep2 + 32768u - 8u, 16u);
            check_batch(enc_on, ep3 - 8u, 16u);
            return;
        }

        // Drive full incremental epoch lifecycle: build ep1 -> step mid-ep1 -> straddle ep1->ep2
        // (activates double-buffered inc_try_activate_epoch_impl!) -> step ep2 -> cross ep2->ep3!
        check_batch(enc_on, ep1, 32u);
        // Sequential singletons across ep1+32..ep1+51 (exercises NoDfs Step-2 cache_plane_ stepping!)
        for (uint32_t off = 32u; off < 52u; ++off) {
            check_emit(enc_on, ep1 + off);
        }
        check_batch(enc_on, ep1 + 32768u, 32u);
        check_batch(enc_on, ep2 - 16u, 32u);  // intra-batch epoch 1 -> epoch 2 straddle + swap!
        // Mid-epoch move ctor + move assign + backward seek + ep2->ep3 incremental swap!
        FountainEncoder moved_enc(std::move(enc_on));
        check_batch(moved_enc, ep2 + 32768u, 32u);
        check_emit(moved_enc, ep1 + 3u);  // backward seek!
        FountainEncoder moved_enc2;
        moved_enc2 = std::move(moved_enc);
        check_batch(moved_enc2, ep3 - 16u, 32u);  // epoch 2 -> epoch 3 swap!
        check_emit(moved_enc2, ep3 + fdp.ConsumeIntegralInRange<uint32_t>(32u, 255u));

        // emit_repair_planes parity on incremental epoch state
        {
            const size_t pb = moved_enc2.plane_bytes();
            std::vector<uint8_t> pbuf(4u * pb, 0xA5u);
            QuarterPlaneView pv{
                {pbuf.data(), pbuf.data() + pb, pbuf.data() + 2u * pb, pbuf.data() + 3u * pb},
                pb, pb};
            const uint32_t pr = ep3 + 257u;
            const size_t exp_w = FountainEncoder::repair_wire_bytes_for_index(S, K, pr);
            FUZZ_CHECK(moved_enc2.emit_repair_planes(pr, pv, scr_on) == Status::Ok);
            check_scr_canary();
            size_t rw = 0u;
            FUZZ_CHECK(std::as_const(enc_ref).emit_repair(
                           pr, ByteSpan{r_ref.data(), r_ref.size()}, scr_ref, &rw) == Status::Ok);
            FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && rw == exp_w);
            std::vector<uint8_t> packed(exp_w, 0u);
            fountain_pack_from_planes(
                pv.plane[0], pv.plane[1], pv.plane[2], pv.plane[3], S, exp_w, packed.data());
            FUZZ_CHECK(std::memcmp(packed.data(), r_ref.data(), exp_w) == 0);
        }

        // Re-encode same encoder with flipped source data -> must clear incremental aux state!
        src[0] ^= 0x5Au;
        ews_on.reset();
        ews_ref.reset();
        FUZZ_CHECK(moved_enc2.reset(K, S, ews_on, cfg_on, pol) == Status::Ok);
        FUZZ_CHECK(enc_ref.reset(K, S, ews_ref, cfg_off, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(moved_enc2.encode_block(sp.data()) == Status::Ok);
        FUZZ_CHECK(enc_ref.encode_block(sp.data()) == Status::Ok);
        check_emit(moved_enc2, ep2 + 5u);
        return;
    }

    if (sub == 1u) {
        // 6b (F2-A): FountainRandomRepairIndex (Balanced / Fast / Compact, direct & indexed,
        //     atomic rollback, cross-encoder re-init rollback, planes, concurrent std::thread emit)
        static constexpr uint32_t kKs[] = {1u, 16u, 256u, 257u, 513u, 1025u, 1500u};
        const uint32_t K = fdp.PickValueInArray(kKs);
        const size_t S = (K >= 513u) ? fdp.ConsumeIntegralInRange<size_t>(1u, 33u)
                                     : fdp.ConsumeIntegralInRange<size_t>(1u, 65u);
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
        const RandomRepairIndexMode mode = static_cast<RandomRepairIndexMode>(
            fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u));

        const size_t ws_bal = FountainRandomRepairIndex::required_workspace_bytes(
            K, S, RandomRepairIndexMode::Balanced);
        const size_t ws_fast = FountainRandomRepairIndex::required_workspace_bytes(
            K, S, RandomRepairIndexMode::Fast);
        const size_t ws_cmp = FountainRandomRepairIndex::required_workspace_bytes(
            K, S, RandomRepairIndexMode::Compact);
        FUZZ_CHECK(ws_bal > 0u && ws_fast > 0u && ws_cmp > 0u);
        if (T >= 512u) {
            FUZZ_CHECK(ws_cmp < ws_bal && ws_bal < ws_fast);
        }
        const size_t ws_req = FountainRandomRepairIndex::required_workspace_bytes(K, S, mode);
        const size_t is_req = FountainRandomRepairIndex::required_init_scratch_bytes(K, S, mode, 2u);
        const size_t es_req = FountainRandomRepairIndex::required_emit_scratch_bytes(K, S, mode, 2u);
        FUZZ_CHECK(ws_req > 0u && is_req > 0u && es_req > 0u);

        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> sp(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            sp[i] = row;
        }

        FountainConfig ecfg{};
        Workspace ews(FountainEncoder::required_workspace_bytes(
            K, S, ecfg, FountainCachePolicy::Minimal));
        Workspace escr(FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, ews, ecfg, FountainCachePolicy::Minimal) == Status::Ok);

        // Unfinalized encoder must fail init cleanly leaving ws rewound!
        Workspace iws(ws_req);
        Workspace iscr(is_req);
        FountainRandomRepairIndex idx;
        FUZZ_CHECK(idx.init(enc, iws, iscr, mode) == Status::InvalidArgument);
        FUZZ_CHECK(!idx.initialized() && iws.used() == 0u && iscr.used() == 0u);

        FUZZ_CHECK(enc.encode_block(sp.data()) == Status::Ok);

        // Aliased init_scratch must fail cleanly leaving idx uninitialized & ws rewound!
        FUZZ_CHECK(idx.init(enc, iws, iws, mode) == Status::InvalidArgument);
        FUZZ_CHECK(!idx.initialized() && iws.used() == 0u);

        const uint32_t nt = fdp.ConsumeBool() ? 1u : 2u;
        SyncParallelCtx pctx{nt, fdp.ConsumeBool(), fdp.ConsumeBool()};
        const ParallelForFn pfor =
            (nt > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, nt} : ParallelForFn{};
        FUZZ_CHECK(idx.init(enc, iws, iscr, mode, pfor) == Status::Ok);
        const size_t exact_ws_used = iws.used();
        FUZZ_CHECK(idx.initialized() && exact_ws_used > 0u && exact_ws_used <= ws_req &&
                   iscr.used() == 0u);
        FUZZ_CHECK(idx.source_count() == K && idx.domain_size() == T &&
                   idx.packet_bytes() == S && idx.mode() == mode);

        // Tight 64B-aligned exact_ws_used - 1u check with identical pfor -> WorkspaceTooSmall leaving idx_small untouched!
        {
            std::vector<uint8_t> sm(exact_ws_used + 64u, 0xCCu);
            const size_t apad = (64u - (reinterpret_cast<uintptr_t>(sm.data()) & 63u)) & 63u;
            Workspace small_ws = Workspace::from_external(sm.data() + apad, exact_ws_used - 1u);
            FountainRandomRepairIndex idx_small;
            FUZZ_CHECK(idx_small.init(enc, small_ws, iscr, mode, pfor) == Status::WorkspaceTooSmall);
            FUZZ_CHECK(!idx_small.initialized() && small_ws.used() == 0u && iscr.used() == 0u);
        }

        // Cross-encoder failed re-init rollback using a DISTINCT finalized enc2 (flipped source bytes)
        // must leave existing `idx` bound to original `enc` and rewind tiny_ws & iscr cleanly!
        {
            std::vector<uint8_t> src2 = src;
            src2[0] ^= 0xA5u;
            std::vector<const uint8_t*> sp2(K);
            for (uint32_t i = 0u; i < K; ++i) {
                sp2[i] = src2.data() + static_cast<size_t>(i) * S;
            }
            Workspace ews2(FountainEncoder::required_workspace_bytes(
                K, S, ecfg, FountainCachePolicy::Minimal));
            FountainEncoder enc2;
            FUZZ_CHECK(enc2.reset(K, S, ews2, ecfg, FountainCachePolicy::Minimal) == Status::Ok);
            FUZZ_CHECK(enc2.encode_block(sp2.data()) == Status::Ok);
            Workspace tiny_ws(16u);
            FUZZ_CHECK(idx.init(enc2, tiny_ws, iscr, mode, pfor) == Status::WorkspaceTooSmall);
            FUZZ_CHECK(tiny_ws.used() == 0u && iscr.used() == 0u);
            FUZZ_CHECK(idx.initialized() && idx.source_count() == K);
        }

        // Move semantics check
        FountainRandomRepairIndex idx_m(std::move(idx));
        FUZZ_CHECK(!idx.initialized() && idx_m.initialized());

        Workspace qscr(es_req + 128u);
        uint8_t* const qscr_canary = qscr.alloc<uint8_t>(64u);
        FUZZ_CHECK(qscr_canary != nullptr);
        std::memset(qscr_canary, 0xA5, 64u);
        const size_t qscr_mark = qscr.used();
        auto check_qscr_canary = [&]() noexcept {
            FUZZ_CHECK(qscr.used() == qscr_mark);
            for (size_t bi = 0u; bi < 64u; ++bi) {
                FUZZ_CHECK(qscr_canary[bi] == 0xA5u);
            }
        };
        std::vector<uint8_t> qout(max_wire, 0xCCu);
        std::vector<uint8_t> qref(max_wire, 0x55u);
        // Error-path canary checks on emit_repair: qout & out_w must stay untouched!
        {
            size_t err_w = 0x1234u;
            FUZZ_CHECK(idx_m.emit_repair(max_r, ByteSpan{qout.data(), qout.size()}, qscr, &err_w, pfor) ==
                       Status::CapacityExceeded);
            FUZZ_CHECK(err_w == 0x1234u);
            check_qscr_canary();
            const size_t w0 = FountainEncoder::repair_wire_bytes_for_index(S, K, 0u);
            FUZZ_CHECK(idx_m.emit_repair(0u, ByteSpan{qout.data(), w0 - 1u}, qscr, &err_w, pfor) ==
                       Status::InvalidSize);
            FUZZ_CHECK(err_w == 0x1234u);
            check_qscr_canary();
            for (uint8_t b : qout) {
                FUZZ_CHECK(b == 0xCCu);
            }
        }
        const uint32_t queries[] = {
            0u,
            fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(max_r - 1u, 1024u)),
            (max_r > 65536u) ? (65536u - T + fdp.ConsumeIntegralInRange<uint32_t>(0u, 1023u)) : 0u,
            fdp.ConsumeIntegralInRange<uint32_t>(0u, max_r - 1u),
            max_r - 1u,
        };
        for (uint32_t r : queries) {
            const size_t exp_w = FountainEncoder::repair_wire_bytes_for_index(S, K, r);
            size_t w1 = 0u, w2 = 0u;
            FUZZ_CHECK(idx_m.emit_repair(r, ByteSpan{qout.data(), qout.size()}, qscr, &w1, pfor) ==
                       Status::Ok);
            check_qscr_canary();
            FUZZ_CHECK(std::as_const(enc).emit_repair(
                           r, ByteSpan{qref.data(), qref.size()}, escr, &w2) == Status::Ok);
            FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && w1 == exp_w && w2 == exp_w &&
                       std::memcmp(qout.data(), qref.data(), exp_w) == 0);
        }

        // emit_repair_planes parity (packed wire AND raw 4-plane parity vs enc.emit_repair_planes!)
        {
            const size_t pb = idx_m.plane_bytes();
            std::vector<uint8_t> pbuf(4u * pb, 0xA5u);
            std::vector<uint8_t> rbuf_p(4u * pb, 0x5Au);
            QuarterPlaneView pv{
                {pbuf.data(), pbuf.data() + pb, pbuf.data() + 2u * pb, pbuf.data() + 3u * pb},
                pb, pb};
            QuarterPlaneView rv{
                {rbuf_p.data(), rbuf_p.data() + pb, rbuf_p.data() + 2u * pb, rbuf_p.data() + 3u * pb},
                pb, pb};
            const uint32_t pr = queries[3];
            const size_t exp_w = FountainEncoder::repair_wire_bytes_for_index(S, K, pr);
            FUZZ_CHECK(idx_m.emit_repair_planes(pr, pv, qscr, pfor) == Status::Ok);
            check_qscr_canary();
            FUZZ_CHECK(std::as_const(enc).emit_repair_planes(pr, rv, escr) == Status::Ok);
            FUZZ_CHECK(pbuf == rbuf_p);
            size_t rw = 0u;
            FUZZ_CHECK(std::as_const(enc).emit_repair(
                           pr, ByteSpan{qref.data(), qref.size()}, escr, &rw) == Status::Ok);
            FUZZ_CHECK(exp_w > 0u && exp_w <= max_wire && rw == exp_w);
            std::vector<uint8_t> packed(exp_w, 0u);
            fountain_pack_from_planes(
                pv.plane[0], pv.plane[1], pv.plane[2], pv.plane[3], S, exp_w, packed.data());
            FUZZ_CHECK(std::memcmp(packed.data(), qref.data(), exp_w) == 0);
        }

        // Sampled 2-thread real std::thread concurrent lock-free const emit_repair!
        if (fdp.remaining_bytes() > 0u && (fdp.ConsumeIntegral<uint8_t>() & 0x03u) == 0u) {
            const uint32_t q0 = queries[1];
            const uint32_t q1 = queries[3];
            const size_t exp_w0 = FountainEncoder::repair_wire_bytes_for_index(S, K, q0);
            const size_t exp_w1 = FountainEncoder::repair_wire_bytes_for_index(S, K, q1);
            std::vector<uint8_t> o0(max_wire), o1(max_wire), r0(max_wire), r1(max_wire);
            size_t w0 = 0u, w1 = 0u, rw0 = 0u, rw1 = 0u;
            FUZZ_CHECK(std::as_const(enc).emit_repair(q0, ByteSpan{r0.data(), r0.size()}, escr, &rw0) ==
                       Status::Ok);
            FUZZ_CHECK(std::as_const(enc).emit_repair(q1, ByteSpan{r1.data(), r1.size()}, escr, &rw1) ==
                       Status::Ok);
            const size_t sc1 = FountainRandomRepairIndex::required_emit_scratch_bytes(K, S, mode, 1u);
            const FountainRandomRepairIndex& cidx = idx_m;
            std::thread t0([&]() {
                Workspace ws0(sc1 + 128u);
                uint8_t* const c0 = ws0.alloc<uint8_t>(64u);
                std::memset(c0, 0xA5, 64u);
                const size_t m0 = ws0.used();
                FUZZ_CHECK(cidx.emit_repair(q0, ByteSpan{o0.data(), o0.size()}, ws0, &w0) == Status::Ok);
                FUZZ_CHECK(ws0.used() == m0);
                for (size_t bi = 0u; bi < 64u; ++bi) {
                    FUZZ_CHECK(c0[bi] == 0xA5u);
                }
            });
            std::thread t1([&]() {
                Workspace ws1(sc1 + 128u);
                uint8_t* const c1 = ws1.alloc<uint8_t>(64u);
                std::memset(c1, 0x5A, 64u);
                const size_t m1 = ws1.used();
                FUZZ_CHECK(cidx.emit_repair(q1, ByteSpan{o1.data(), o1.size()}, ws1, &w1) == Status::Ok);
                FUZZ_CHECK(ws1.used() == m1);
                for (size_t bi = 0u; bi < 64u; ++bi) {
                    FUZZ_CHECK(c1[bi] == 0x5Au);
                }
            });
            t0.join();
            t1.join();
            FUZZ_CHECK(exp_w0 > 0u && exp_w0 <= max_wire && w0 == exp_w0 && rw0 == exp_w0 &&
                       std::memcmp(o0.data(), r0.data(), exp_w0) == 0);
            FUZZ_CHECK(exp_w1 > 0u && exp_w1 <= max_wire && w1 == exp_w1 && rw1 == exp_w1 &&
                       std::memcmp(o1.data(), r1.data(), exp_w1) == 0);
        }
        return;
    }

    if (sub == 2u) {
        // 6c (F1-A1 & F1-A2): Non-pow2 ragged dyadic K in (T/2, 7T/8] AND pow2 Radix-4 supernodes!
        static constexpr uint32_t kRaggedKs[] = {
            9u, 10u, 12u, 13u, 17u, 24u, 28u, 33u, 48u, 56u,
            65u, 96u, 112u, 193u, 224u, 385u, 448u, 513u, 769u, 896u,
        };
        static constexpr uint32_t kPow2Ks[] = {64u, 128u, 256u, 512u, 1024u};
        const bool ragged = fdp.ConsumeBool();
        const uint32_t K = ragged ? fdp.PickValueInArray(kRaggedKs) : fdp.PickValueInArray(kPow2Ks);
        const size_t S = (K >= 512u) ? fdp.ConsumeIntegralInRange<size_t>(1u, 33u)
                                     : fdp.ConsumeIntegralInRange<size_t>(1u, 129u);
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = K + 100u;  // Force pure RegimeC_Sparse
        cfg.sparse_direct_max_count = 0u;
        cfg.parallel_min_work_bytes = 0u;
        cfg.parallel_min_slab_bytes = 64u;

        // 90%..100% erasures with 1 repair per distinct T-aligned block (pure scattered!)
        const uint32_t min_e0 = (K * 90u + 99u) / 100u;
        const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(min_e0, K);

        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> sp(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            sp[i] = row;
        }
        Workspace ews(FountainEncoder::required_workspace_bytes(
            K, S, cfg, FountainCachePolicy::Minimal));
        Workspace escr(FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, ews, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(sp.data()) == Status::Ok);

        uint32_t tier3_blk = 64u;
        switch (T) {
            case 16u:   tier3_blk = 4096u; break;
            case 32u:   tier3_blk = 2048u; break;
            case 64u:   tier3_blk = 1024u; break;
            case 128u:  tier3_blk = 512u; break;
            case 256u:  tier3_blk = 256u; break;
            case 512u:  tier3_blk = 128u; break;
            case 1024u: tier3_blk = 64u; break;
            default:    tier3_blk = 32u; break;
        }
        const uint32_t start_blk = fdp.ConsumeBool()
                                       ? (tier3_blk + fdp.ConsumeIntegralInRange<uint32_t>(1u, 32u))
                                       : fdp.ConsumeIntegralInRange<uint32_t>(1u, 16u);
        uint64_t rng = seed ^ 0x55AA33CC11223344ull;
        std::vector<uint32_t> r_idx(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint64_t blk = static_cast<uint64_t>(start_blk) + static_cast<uint64_t>(i) * 2u;
            const uint32_t off = static_cast<uint32_t>(splitmix64(rng) % T);
            const uint64_t coord = blk * T + off;
            r_idx[i] = static_cast<uint32_t>((coord >= T && coord - T < max_r) ? (coord - T) : i);
        }
        std::vector<uint8_t> rbuf(static_cast<size_t>(e0) * max_wire);
        std::vector<uint8_t*> rptrs(e0);
        std::vector<size_t> rlens(e0, 0u);
        for (uint32_t i = 0u; i < e0; ++i) {
            rptrs[i] = rbuf.data() + static_cast<size_t>(i) * max_wire;
            rlens[i] = FountainEncoder::repair_wire_bytes_for_index(S, K, r_idx[i]);
        }
        FUZZ_CHECK(enc.emit_repair_set(r_idx.data(), e0, rptrs.data(), escr) == Status::Ok);

        std::vector<uint32_t> rx_ids;
        std::vector<const uint8_t*> rx_ptrs;
        std::vector<size_t> rx_lens;
        rx_ids.reserve(K);
        rx_ptrs.reserve(K);
        rx_lens.reserve(K);
        for (uint32_t i = e0; i < K; ++i) {
            rx_ids.push_back(i);
            rx_ptrs.push_back(sp[i]);
            rx_lens.push_back(S);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            rx_ids.push_back(FountainEncoder::repair_packet_id(K, r_idx[i]));
            rx_ptrs.push_back(rptrs[i]);
            rx_lens.push_back(rlens[i]);
        }

        const uint32_t nt = fdp.ConsumeBool() ? 1u : 2u;
        SyncParallelCtx pctx{nt, fdp.ConsumeBool(), fdp.ConsumeBool()};
        const ParallelForFn pfor =
            (nt > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, nt} : ParallelForFn{};
        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> op(K);
        for (uint32_t i = 0u; i < K; ++i) {
            op[i] = out.data() + static_cast<size_t>(i) * S;
        }
        const size_t disj_ws_req =
            FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, nt);
        Workspace dws(disj_ws_req);
        FountainDecodeStats st{};
        FUZZ_CHECK(FountainDecoder::decode_block_stateless(
                       K, S, rx_ids.data(), rx_ptrs.data(), rx_lens.data(), K, op.data(),
                       dws, pfor, cfg, &st) == Status::Ok);
        FUZZ_CHECK(st.regime == FountainDecodeRegime::RegimeC_Sparse && st.k == K &&
                   st.domain_t == T && st.lost_source_count == e0 && st.repair_used_count == e0 &&
                   st.dense_block_count == 0u && st.sparse_repair_count == e0);
        FUZZ_CHECK(dws.high_water_mark() <= disj_ws_req && dws.used() == 0u);
        FUZZ_CHECK(out == src);
        return;
    }

    if (sub == 3u) {
        // 6d (7.4a): FountainDecoder::verify_extra_packet — canonical physical-K arrival-order
        //     invariance, displaced surplus repair, 1-bit flip catch, odd-S slack, concurrent const!
        const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 129u);
        const size_t S = fdp.ConsumeIntegralInRange<size_t>(1u, 129u);
        const uint32_t T = FountainEncoder::domain_size(K);
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t max_wire = FountainEncoder::max_repair_wire_bytes(S);
        const FountainConfig cfg = pick_config(fdp);

        std::vector<uint8_t> src(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> sp(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = src.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            sp[i] = row;
        }
        Workspace ews(FountainEncoder::required_workspace_bytes(
            K, S, cfg, FountainCachePolicy::Minimal));
        Workspace escr(FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, ews, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(sp.data()) == Status::Ok);

        const uint32_t r_lo = fdp.ConsumeIntegralInRange<uint32_t>(0u, 32u);
        const uint32_t r_mid = r_lo + fdp.ConsumeIntegralInRange<uint32_t>(1u, 512u);
        const uint32_t r_hi =
            (max_r > 70000u && fdp.ConsumeBool())
                ? (65536u - T + fdp.ConsumeIntegralInRange<uint32_t>(0u, 511u))
                : std::min<uint32_t>(max_r - 1u, r_mid + fdp.ConsumeIntegralInRange<uint32_t>(1u, 1024u));
        std::vector<uint8_t> rep_lo(max_wire), rep_mid(max_wire), rep_hi(max_wire);
        size_t w_lo = 0u, w_mid = 0u, w_hi = 0u;
        FUZZ_CHECK(enc.emit_repair(r_lo, ByteSpan{rep_lo.data(), max_wire}, escr, &w_lo) == Status::Ok);
        FUZZ_CHECK(enc.emit_repair(r_mid, ByteSpan{rep_mid.data(), max_wire}, escr, &w_mid) == Status::Ok);
        FUZZ_CHECK(enc.emit_repair(r_hi, ByteSpan{rep_hi.data(), max_wire}, escr, &w_hi) == Status::Ok);
        FUZZ_CHECK(w_lo == FountainEncoder::repair_wire_bytes_for_index(S, K, r_lo) &&
                   w_mid == FountainEncoder::repair_wire_bytes_for_index(S, K, r_mid) &&
                   w_hi == FountainEncoder::repair_wire_bytes_for_index(S, K, r_hi));
        const uint32_t pid_lo = FountainEncoder::repair_packet_id(K, r_lo);
        const uint32_t pid_mid = FountainEncoder::repair_packet_id(K, r_mid);
        const uint32_t pid_hi = FountainEncoder::repair_packet_id(K, r_hi);

        const size_t v_req = FountainDecoder::required_verify_extra_scratch_bytes(K, S, cfg, 2u);
        FUZZ_CHECK(v_req > 0u);
        Workspace dws(FountainDecoder::required_workspace_bytes(K, S, cfg, 1u));
        Workspace vscr(v_req);
        FountainDecoder dec;
        FUZZ_CHECK(dec.reset(K, S, dws, cfg) == Status::Ok);

        for (uint32_t i = 1u; i < K; ++i) {
            FUZZ_CHECK(dec.add_packet(i, sp[i], S) == Status::Ok);
        }
        bool ok_flag = true;
        FUZZ_CHECK(dec.verify_extra_packet(pid_mid, ConstByteSpan{rep_mid.data(), w_mid}, vscr, &ok_flag) ==
                   Status::NeedMorePackets);
        FUZZ_CHECK(ok_flag && vscr.used() == 0u);

        // Add r_hi first (reaches K), then displace r_hi with lower-coord r_lo!
        FUZZ_CHECK(dec.add_packet(pid_hi, rep_hi.data(), w_hi) == Status::Ok);
        FUZZ_CHECK(dec.add_packet(pid_lo, rep_lo.data(), w_lo) == Status::Ok);

        // Canonical resident packet (pid_lo) -> DuplicatePacket leaving ok_flag untouched!
        ok_flag = false;
        FUZZ_CHECK(dec.verify_extra_packet(pid_lo, rep_lo.data(), w_lo, vscr, &ok_flag) ==
                   Status::DuplicatePacket);
        FUZZ_CHECK(!ok_flag && vscr.used() == 0u);

        // Displaced surplus repair pid_hi MUST verify consistent!
        FUZZ_CHECK(dec.verify_extra_packet(pid_hi, rep_hi.data(), w_hi, vscr, &ok_flag) == Status::Ok);
        FUZZ_CHECK(ok_flag && vscr.used() == 0u);

        // True arrival-order invariance: clean reversed-order peer decoder (pid_lo -> pid_hi)
        // MUST yield identical canonical DuplicatePacket on pid_lo and Ok (consistent == true) on pid_hi!
        {
            Workspace dws_rev(FountainDecoder::required_workspace_bytes(K, S, cfg, 1u));
            FountainDecoder dec_rev;
            FUZZ_CHECK(dec_rev.reset(K, S, dws_rev, cfg) == Status::Ok);
            for (uint32_t i = 1u; i < K; ++i) {
                FUZZ_CHECK(dec_rev.add_packet(i, sp[i], S) == Status::Ok);
            }
            FUZZ_CHECK(dec_rev.add_packet(pid_lo, rep_lo.data(), w_lo) == Status::Ok);
            FUZZ_CHECK(dec_rev.add_packet(pid_hi, rep_hi.data(), w_hi) == Status::Ok);
            bool rev_ok = false;
            FUZZ_CHECK(dec_rev.verify_extra_packet(pid_lo, rep_lo.data(), w_lo, vscr, &rev_ok) ==
                       Status::DuplicatePacket);
            FUZZ_CHECK(!rev_ok && vscr.used() == 0u);
            FUZZ_CHECK(dec_rev.verify_extra_packet(pid_hi, rep_hi.data(), w_hi, vscr, &rev_ok) ==
                       Status::Ok);
            FUZZ_CHECK(rev_ok && vscr.used() == 0u);
        }

        // Missing source 0 with odd-S 0xFF trailing slack bytes + out_consistent == nullptr
        std::vector<uint8_t> s0_slack(max_wire, 0xFFu);
        std::memcpy(s0_slack.data(), sp[0], S);
        FUZZ_CHECK(dec.verify_extra_packet(0u, s0_slack.data(), max_wire, vscr, nullptr) == Status::Ok);
        FUZZ_CHECK(vscr.used() == 0u);

        // Deterministic 1-bit flip catch on extra packet!
        std::vector<uint8_t> bad_mid = rep_mid;
        const size_t fb = fdp.ConsumeIntegralInRange<size_t>(0u, w_mid - 1u);
        bad_mid[fb] ^= static_cast<uint8_t>(1u << fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u));
        ok_flag = true;
        FUZZ_CHECK(dec.verify_extra_packet(pid_mid, bad_mid.data(), w_mid, vscr, &ok_flag) ==
                   Status::InvalidArgument);
        FUZZ_CHECK(!ok_flag && vscr.used() == 0u);

        // Also test corrupting 1 resident packet inside a fresh decoder -> clean extra catches it!
        {
            Workspace dws2(FountainDecoder::required_workspace_bytes(K, S, cfg, 1u));
            FountainDecoder dec2;
            FUZZ_CHECK(dec2.reset(K, S, dws2, cfg) == Status::Ok);
            for (uint32_t i = 1u; i < K; ++i) {
                FUZZ_CHECK(dec2.add_packet(i, sp[i], S) == Status::Ok);
            }
            std::vector<uint8_t> bad_lo = rep_lo;
            bad_lo[fdp.ConsumeIntegralInRange<size_t>(0u, w_lo - 1u)] ^=
                static_cast<uint8_t>(1u << fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u));
            FUZZ_CHECK(dec2.add_packet(pid_lo, bad_lo.data(), w_lo) == Status::Ok);
            bool c2 = true;
            FUZZ_CHECK(dec2.verify_extra_packet(pid_mid, rep_mid.data(), w_mid, vscr, &c2) ==
                       Status::InvalidArgument);
            FUZZ_CHECK(!c2 && vscr.used() == 0u);
        }

        // Sampled 2-thread real std::thread concurrent const verify_extra_packet!
        if (fdp.remaining_bytes() > 0u && (fdp.ConsumeIntegral<uint8_t>() & 0x03u) == 0u) {
            const size_t v1 = FountainDecoder::required_verify_extra_scratch_bytes(K, S, cfg, 1u);
            const FountainDecoder& cdec = dec;
            bool c0 = false, c1 = true;
            std::thread t0([&]() {
                Workspace s0(v1 + 128u);
                uint8_t* const k0 = s0.alloc<uint8_t>(64u);
                std::memset(k0, 0xA5, 64u);
                const size_t m0 = s0.used();
                FUZZ_CHECK(cdec.verify_extra_packet(pid_mid, rep_mid.data(), w_mid, s0, &c0) ==
                           Status::Ok);
                FUZZ_CHECK(s0.used() == m0);
                for (size_t bi = 0u; bi < 64u; ++bi) {
                    FUZZ_CHECK(k0[bi] == 0xA5u);
                }
            });
            std::thread t1([&]() {
                Workspace s1(v1 + 128u);
                uint8_t* const k1 = s1.alloc<uint8_t>(64u);
                std::memset(k1, 0x5A, 64u);
                const size_t m1 = s1.used();
                FUZZ_CHECK(cdec.verify_extra_packet(pid_mid, bad_mid.data(), w_mid, s1, &c1) ==
                           Status::InvalidArgument);
                FUZZ_CHECK(s1.used() == m1);
                for (size_t bi = 0u; bi < 64u; ++bi) {
                    FUZZ_CHECK(k1[bi] == 0x5Au);
                }
            });
            t0.join();
            t1.join();
            FUZZ_CHECK(c0 && !c1);
        }
        return;
    }

    // 6e (7.5a): FountainDecodePlan — all scalar regimes, left-to-right scan precedence,
    //     multi-stripe different S, nullable surviving outputs, survivor overlap, concurrent decode!
    static constexpr uint32_t kPlanKs[] = {1u, 3u, 9u, 16u, 24u, 33u, 64u, 65u, 129u, 193u};
    const uint32_t K = fdp.PickValueInArray(kPlanKs);
    const size_t S1 = fdp.ConsumeIntegralInRange<size_t>(1u, 65u);
    const size_t S2 = (S1 == 1u) ? 19u : (S1 + 11u);
    const uint32_t T = FountainEncoder::domain_size(K);
    const uint32_t max_r = FountainEncoder::max_repair_count(K);
    const FountainConfig cfg = pick_config(fdp);
    const uint32_t e0 = fdp.ConsumeIntegralInRange<uint32_t>(0u, K);
    const uint32_t extra_r = fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u);
    const uint32_t total_r = e0 + extra_r;

    uint64_t rng = seed ^ 0x13579BDF2468ACE0ull;
    const uint32_t rcap = std::min<uint32_t>(max_r, fdp.ConsumeBool() ? 256u : 80000u);
    std::vector<uint32_t> r_idx;
    r_idx.reserve(total_r);
    for (uint32_t i = 0u; i < total_r; ++i) {
        uint32_t cand = static_cast<uint32_t>(splitmix64(rng) % rcap);
        while (std::find(r_idx.begin(), r_idx.end(), cand) != r_idx.end()) {
            cand = (cand + 1u) % rcap;
        }
        r_idx.push_back(cand);
    }

    std::vector<uint32_t> rx_ids;
    rx_ids.reserve(static_cast<size_t>(K) + extra_r);
    for (uint32_t i = e0; i < K; ++i) {
        rx_ids.push_back(i);
    }
    for (uint32_t r : r_idx) {
        rx_ids.push_back(FountainEncoder::repair_packet_id(K, r));
    }
    const uint32_t pkt_cnt = static_cast<uint32_t>(rx_ids.size());

    const size_t p_ws = FountainDecodePlan::required_workspace_bytes(K, rx_ids.data(), pkt_cnt, cfg);
    const size_t p_is = FountainDecodePlan::required_init_scratch_bytes(K, rx_ids.data(), pkt_cnt, cfg, 2u);
    const size_t cons_s1 = FountainDecodePlan::required_stripe_scratch_bytes(K, S1, cfg, 2u);
    const size_t cons_s2 = FountainDecodePlan::required_stripe_scratch_bytes(K, S2, cfg, 2u);
    FUZZ_CHECK(p_ws > 0u && p_is > 0u && cons_s1 > 0u && cons_s2 > 0u);

    // Left-to-right scan precedence & atomic rollback on tiny ws
    FountainDecodePlan plan;
    Workspace pws(p_ws);
    Workspace pis(p_is);
    {
        uint32_t dup2[2] = {rx_ids[0], rx_ids[0]};
        Workspace tiny_ws(16u);
        FUZZ_CHECK(plan.init(K, dup2, 2u, cfg, tiny_ws, pis) == Status::DuplicatePacket);
        FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);
        if (K < T) {
            uint32_t oob1 = K + max_r;
            FUZZ_CHECK(plan.init(K, &oob1, 1u, cfg, tiny_ws, pis) == Status::CapacityExceeded);
            FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);
        }
        if (K >= 2u) {
            FUZZ_CHECK(plan.init(K, rx_ids.data(), K - 1u, cfg, tiny_ws, pis) ==
                       Status::NeedMorePackets);
            FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);
        }
        // Exact K=3 competing-error left-to-right scan precedence matrix!
        const uint32_t oob3 = 3u + FountainEncoder::max_repair_count(3u);
        const uint32_t seq_a[5] = {1u, 2u, 5u, 3u, 5u};
        const uint32_t seq_b[5] = {1u, 2u, 5u, 3u, 3u};
        const uint32_t seq_c[3] = {1u, 1u, oob3};
        const uint32_t seq_d[3] = {1u, oob3, 1u};
        FUZZ_CHECK(plan.init(3u, seq_a, 5u, cfg, tiny_ws, pis) == Status::DuplicatePacket);
        FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);
        FUZZ_CHECK(plan.init(3u, seq_b, 5u, cfg, tiny_ws, pis) == Status::DuplicatePacket);
        FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);
        FUZZ_CHECK(plan.init(3u, seq_c, 3u, cfg, tiny_ws, pis) == Status::DuplicatePacket);
        FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);
        FUZZ_CHECK(plan.init(3u, seq_d, 3u, cfg, tiny_ws, pis) == Status::CapacityExceeded);
        FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);

        FUZZ_CHECK(plan.init(K, rx_ids.data(), pkt_cnt, cfg, tiny_ws, pis) ==
                   Status::WorkspaceTooSmall);
        FUZZ_CHECK(!plan.initialized() && tiny_ws.used() == 0u && pis.used() == 0u);
    }

    const uint32_t nt = fdp.ConsumeBool() ? 1u : 2u;
    SyncParallelCtx pctx{nt, fdp.ConsumeBool(), fdp.ConsumeBool()};
    const ParallelForFn pfor =
        (nt > 1u) ? ParallelForFn{&sync_parallel_dispatch, &pctx, nt} : ParallelForFn{};
    FUZZ_CHECK(plan.init(K, rx_ids.data(), pkt_cnt, cfg, pws, pis, pfor) == Status::Ok);
    FUZZ_CHECK(plan.initialized() && pws.used() <= p_ws && pis.used() == 0u);
    FUZZ_CHECK(plan.source_count() == K && plan.domain_size() == T &&
               plan.input_packet_count() == pkt_cnt && plan.lost_source_count() == e0);

    const size_t tight_s1 = plan.stripe_scratch_bytes(S1, nt);
    const size_t tight_s2 = plan.stripe_scratch_bytes(S2, nt);
    FUZZ_CHECK(tight_s1 > 0u && tight_s1 <= cons_s1);
    FUZZ_CHECK(tight_s2 > 0u && tight_s2 <= cons_s2);

    // Move semantics check
    FountainDecodePlan plan_m(std::move(plan));
    FUZZ_CHECK(!plan.initialized() && plan_m.initialized());

    auto make_stripe = [&](size_t S, uint64_t s_seed,
                           std::vector<uint8_t>& truth,
                           std::vector<uint8_t>& reps,
                           std::vector<const uint8_t*>& ptrs,
                           std::vector<size_t>& lens) {
        const size_t mw = FountainEncoder::max_repair_wire_bytes(S);
        truth.resize(static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> sp(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* row = truth.data() + static_cast<size_t>(i) * S;
            fill_deterministic_packet(row, S, s_seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull));
            sp[i] = row;
        }
        Workspace ews(FountainEncoder::required_workspace_bytes(
            K, S, cfg, FountainCachePolicy::Minimal));
        Workspace escr(FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        FUZZ_CHECK(enc.reset(K, S, ews, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        FUZZ_CHECK(enc.encode_block(sp.data()) == Status::Ok);
        reps.resize(static_cast<size_t>(total_r) * mw);
        ptrs.clear();
        lens.clear();
        ptrs.reserve(pkt_cnt);
        lens.reserve(pkt_cnt);
        for (uint32_t i = e0; i < K; ++i) {
            ptrs.push_back(sp[i]);
            lens.push_back(S);
        }
        for (uint32_t i = 0u; i < total_r; ++i) {
            uint8_t* dst = reps.data() + static_cast<size_t>(i) * mw;
            size_t rw = 0u;
            FUZZ_CHECK(enc.emit_repair(r_idx[i], ByteSpan{dst, mw}, escr, &rw) == Status::Ok);
            ptrs.push_back(dst);
            lens.push_back(rw);
        }
    };

    std::vector<uint8_t> s1_truth, s1_reps, s2_truth, s2_reps;
    std::vector<const uint8_t*> s1_ptrs, s2_ptrs;
    std::vector<size_t> s1_lens, s2_lens;
    make_stripe(S1, seed ^ 0xAAAAull, s1_truth, s1_reps, s1_ptrs, s1_lens);
    make_stripe(S2, seed ^ 0xBBBBull, s2_truth, s2_reps, s2_ptrs, s2_lens);

    // Stripe 1: nullable surviving outputs + optional in-place/rotated survivor overlap!
    {
        std::vector<uint8_t> s1_in_copy = s1_truth;
        std::vector<const uint8_t*> p1 = s1_ptrs;
        const uint32_t num_surv = K - e0;
        for (uint32_t i = 0u; i < num_surv; ++i) {
            p1[i] = s1_in_copy.data() + static_cast<size_t>(e0 + i) * S1;
        }
        std::vector<uint8_t> lost_out(static_cast<size_t>(e0) * S1, 0x5Au);
        std::vector<uint8_t*> op1(K, nullptr);
        for (uint32_t i = 0u; i < e0; ++i) {
            op1[i] = lost_out.data() + static_cast<size_t>(i) * S1;
        }
        const bool do_surv_swap = (num_surv >= 2u) && fdp.ConsumeBool();
        for (uint32_t i = 0u; i < num_surv; ++i) {
            const uint32_t s_idx = e0 + i;
            if (do_surv_swap) {
                // Reverse-order survivor destination swap aliasing the live survivor input buffer!
                op1[s_idx] = s1_in_copy.data() + static_cast<size_t>(e0 + (num_surv - 1u - i)) * S1;
            } else if (fdp.ConsumeBool()) {
                // Exact in-place survivor no-op OR nullable skip!
                op1[s_idx] = s1_in_copy.data() + static_cast<size_t>(s_idx) * S1;
            }
        }
        // Error-path canary checks on decode_stripe: poisoned stats & output buffers untouched!
        {
            FountainDecodeStats st_err{};
            std::memset(&st_err, 0xA5, sizeof(st_err));
            uint8_t st_saved[sizeof(st_err)]{};
            std::memcpy(st_saved, &st_err, sizeof(st_err));
            Workspace tiny_ss;
            FUZZ_CHECK(plan_m.decode_stripe(
                           S1, p1.data(), op1.data(), tiny_ss, pfor, s1_lens.data(), &st_err) ==
                       Status::WorkspaceTooSmall);
            FUZZ_CHECK(tiny_ss.used() == 0u && std::memcmp(&st_err, st_saved, sizeof(st_err)) == 0);
            for (uint8_t b : lost_out) {
                FUZZ_CHECK(b == 0x5Au);
            }
            if (e0 > 0u) {
                uint8_t* const saved_op0 = op1[0];
                op1[0] = nullptr;
                Workspace ss_chk(tight_s1);
                FUZZ_CHECK(plan_m.decode_stripe(
                               S1, p1.data(), op1.data(), ss_chk, pfor, s1_lens.data(), &st_err) ==
                           Status::InvalidArgument);
                FUZZ_CHECK(ss_chk.used() == 0u && std::memcmp(&st_err, st_saved, sizeof(st_err)) == 0);
                op1[0] = saved_op0;
            }
        }
        // Optional odd-S1 slack-byte test on first surviving source (0xFF slack ignored when len == align_up(S1, 4))!
        std::vector<uint8_t> surv0_slack;
        std::vector<size_t> lens1 = s1_lens;
        bool use_explicit_lens = fdp.ConsumeBool();
        if (!do_surv_swap && num_surv > 0u && (S1 & 3u) != 0u && fdp.ConsumeBool()) {
            const size_t mw1 = FountainEncoder::max_repair_wire_bytes(S1);
            surv0_slack.assign(mw1, 0xFFu);
            std::memcpy(surv0_slack.data(), s1_truth.data() + static_cast<size_t>(e0) * S1, S1);
            p1[0] = surv0_slack.data();
            lens1[0] = mw1;
            use_explicit_lens = true;
        }
        Workspace ss1(tight_s1);
        FountainDecodeStats st1{};
        FUZZ_CHECK(plan_m.decode_stripe(
                       S1, p1.data(), op1.data(), ss1, pfor,
                       use_explicit_lens ? lens1.data() : nullptr, &st1) == Status::Ok);
        FUZZ_CHECK(ss1.used() == 0u && st1.k == K && st1.domain_t == T &&
                   st1.lost_source_count == e0 && st1.repair_used_count == e0 &&
                   st1.dense_block_count == plan_m.dense_block_count() &&
                   st1.sparse_repair_count == plan_m.sparse_repair_count() &&
                   st1.active_tier == plan_m.active_tier());
        for (uint32_t i = 0u; i < K; ++i) {
            if (op1[i] != nullptr) {
                FUZZ_CHECK(std::memcmp(op1[i], s1_truth.data() + static_cast<size_t>(i) * S1, S1) == 0);
            }
        }
    }

    // Stripe 2: disjoint decode with DIFFERENT S2 + sampled 2-thread concurrent decode_stripe!
    {
        std::vector<uint8_t> o2(static_cast<size_t>(K) * S2, 0x5Au);
        std::vector<uint8_t*> op2(K);
        for (uint32_t i = 0u; i < K; ++i) {
            op2[i] = o2.data() + static_cast<size_t>(i) * S2;
        }
        Workspace ss2(tight_s2);
        FUZZ_CHECK(plan_m.decode_stripe(K, S2, s2_ptrs.data(), op2.data(), ss2, pfor,
                                        s2_lens.data(), nullptr) == Status::Ok);
        FUZZ_CHECK(ss2.used() == 0u && o2 == s2_truth);
    }
    if (fdp.remaining_bytes() > 0u && (fdp.ConsumeIntegral<uint8_t>() & 0x03u) == 0u) {
        const size_t sc1 = plan_m.stripe_scratch_bytes(S1, 1u);
        const size_t sc2 = plan_m.stripe_scratch_bytes(S2, 1u);
        std::vector<uint8_t> o1(static_cast<size_t>(K) * S1, 0u);
        std::vector<uint8_t> o2(static_cast<size_t>(K) * S2, 0u);
        std::vector<uint8_t*> op1(K), op2(K);
        for (uint32_t i = 0u; i < K; ++i) {
            op1[i] = o1.data() + static_cast<size_t>(i) * S1;
            op2[i] = o2.data() + static_cast<size_t>(i) * S2;
        }
        const FountainDecodePlan& cplan = plan_m;
        std::thread t0([&]() {
            Workspace ws0(sc1 + 128u);
            uint8_t* const k0 = ws0.alloc<uint8_t>(64u);
            std::memset(k0, 0xA5, 64u);
            const size_t m0 = ws0.used();
            FUZZ_CHECK(cplan.decode_stripe(S1, s1_ptrs.data(), op1.data(), ws0) == Status::Ok);
            FUZZ_CHECK(ws0.used() == m0);
            for (size_t bi = 0u; bi < 64u; ++bi) {
                FUZZ_CHECK(k0[bi] == 0xA5u);
            }
        });
        std::thread t1([&]() {
            Workspace ws1(sc2 + 128u);
            uint8_t* const k1 = ws1.alloc<uint8_t>(64u);
            std::memset(k1, 0x5A, 64u);
            const size_t m1 = ws1.used();
            FUZZ_CHECK(cplan.decode_stripe(S2, s2_ptrs.data(), op2.data(), ws1) == Status::Ok);
            FUZZ_CHECK(ws1.used() == m1);
            for (size_t bi = 0u; bi < 64u; ++bi) {
                FUZZ_CHECK(k1[bi] == 0x5Au);
            }
        });
        t0.join();
        t1.join();
        FUZZ_CHECK(o1 == s1_truth && o2 == s2_truth);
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
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 15u);
    if (mode == 0u) {
        fuzz_adversarial_mode1(fdp);
    } else if (mode <= 4u) {
        fuzz_end_to_end_mode1(fdp);
    } else if (mode == 5u) {
        fuzz_dfs_frontier_and_const_parity(fdp);
    } else if (mode <= 7u) {
        fuzz_wave_b_decoder_regimes(fdp);
    } else if (mode <= 10u) {
        fuzz_wave_c25_mode1_paths(fdp);
    } else if (mode <= 12u) {
        fuzz_wave_c45_mode1_blindspots(fdp);
    } else {
        fuzz_wave_d_mode1(fdp);
    }
    return 0;
}
