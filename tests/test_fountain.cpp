// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive Mode 1 FountainEncoder + FountainDecoder Verification Suite:
//   1. Astra-6.2 golden C_b^-2 regression vector (T=2, D_0=1, D_1=0, r=4 -> C_b=0xBC)
//      verified across ALL regimes (Direct, Residual, Dense B, Sparse C).
//   2. Theorem 1.1 lazy Tier 1 -> 2 -> 3 escalation bit-identity across
//      coord 255 -> 256 and 65535 -> 65536 (incl. mixed-tier decodes & odd S).
//   3. All edge K in {1, 2, 3, 7, 16, 127, 255, 256, 257, 1000, 4096, 4097, 16384}
//      plus Tier-3 smoke checks for K = 65536 and K = 131072; odd S in {1,3,5,13,17,1001,1408,4096}.
//   4. All loss regimes: e_0=0 (ZeroLoss), e_0=1 & e_0=32 (Regime A), Residual Fastpath,
//      e_0=33 & 50% (Regime B), 99.9% 1-per-block scattered up to packet_id=5,000,000 (Regime C),
//      Hybrid B+C (direct & subproduct tree), and e_0==K 100% systematic loss on both
//      power-of-two (K=256, 1024) and non-power-of-two (K=300) blocks.
//   5. Streaming add_source_packet == bulk encode_block bit-identity.
//   6. Differential ISA parity (all host-supported ISAs across Scalar/NEON/SSSE3/AVX128/
//      AVX2/AVX2+GFNI/AVX-512/AVX-512+GFNI) & multi-threaded ThreadPool parity.
//   7. API error handling, duplicate rejection, move semantics, and zero hot-path heap allocations.
//   8. Exp 4/6 empirical thresholds & Zen-5 anti-alias row strides.
//   9. Full 2^32 rateless horizon (coord = 0xFFFFFFFF, packet_id > 3,000,000,000, K=1/256/1000/262144 @ 99% loss).
//  10. Rank #2b mask-geometry tau_dense cost selector (99% auto C2 vs override, prefix/scattered,
//      C1-cutoff, C2 out_r_tree borrow vs 1A/1B fallback) and Rank #5b Pure-B compact column-slab
//      fusion + fused post_scale (dispatch observer, uneven callbacks, 4*e0==T, narrow-slab clamp, canaries).
//  11. Rank #5a FountainEncoder::emit_repair_set + required_emit_set_scratch_bytes permanent CTest suite.
//  12. K=1024 Wave-1 decoder speedup regression suite: zero-staging borrowed decode_block() across
//      all regimes/tiers/odd-S with tail canaries, in-place survivor aliasing, nullptr survivors,
//      0xFF odd-S slack poisoning, surplus eviction/downgrade, post-decode_block staged-API guard,
//      direct GF8/GF16 log-domain Cauchy inverse matrix parity (incl. tight-scratch fallback),
//      Dual-Group Tier-2 tiling, leaf-occupancy fft_targets guard, and asymmetric T_enc != T_dec.
//  13. C++20 ByteSpan/ConstByteSpan forwarding overloads (add_source_packet, emit_repair,
//      add_packet) + FountainDecoder::required_workspace_bytes 3-arg overload + error precedence.
//  14. Diode Upgrade 3/3: AdditiveRebasePlan (T <= 65536 & T > 65536 outer GF16 fold) +
//      persistent Dual-Group PhiLCH16 DFS parity vs direct scalar GF(2^32) oracle across all
//      edge K (1..65537), odd S, epoch boundaries up to 0xFFFFFFFF, all 7 ISAs & T_enc != T_dec.

#include "cheetah_rateless.hpp"
#include "cheetah_rateless/fountain.hpp"
#include "core/thresholds.hpp"
#include "poly/poly_trees.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <thread>
#include <vector>
#if defined(__linux__)
# include <sys/mman.h>
# include <unistd.h>
#endif

namespace serval::detail {
void fountain_diag_set_enabled(bool enabled) noexcept;
void fountain_diag_reset() noexcept;
uint64_t fountain_diag_get(uint32_t id) noexcept;
void fountain_set_test_residual_step3_cap(size_t max_bytes) noexcept;
void fountain_set_test_cauchy_matmul_cap(size_t max_bytes) noexcept;
}  // namespace serval::detail

namespace {

constexpr uint32_t kDiagRegbFftTargets = 0u;
constexpr uint32_t kDiagRegbFullFft = 1u;
constexpr uint32_t kDiagRegbCompact = 2u;
constexpr uint32_t kDiagRegbFullStride = 3u;
constexpr uint32_t kDiagResidualLogDirect = 4u;
constexpr uint32_t kDiagResidualTiledFallback = 5u;

std::atomic<uint64_t> g_checks{0u};

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                 \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                  \
        }                                                                                  \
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
};

void fill_random_bytes(std::vector<uint8_t>& buf, SplitMix64& rng) {
    size_t i = 0u;
    while (i + 8u <= buf.size()) {
        const uint64_t v = rng.next();
        std::memcpy(buf.data() + i, &v, 8u);
        i += 8u;
    }
    while (i < buf.size()) {
        buf[i++] = rng.next_u8();
    }
}

struct BlockFixture {
    uint32_t K = 0u;
    size_t S = 0u;
    std::vector<uint8_t> src_storage;
    std::vector<const uint8_t*> src_ptrs;

    void init(uint32_t k, size_t s, uint64_t seed) {
        K = k;
        S = s;
        src_storage.resize(static_cast<size_t>(K) * S);
        SplitMix64 rng(seed);
        fill_random_bytes(src_storage, rng);
        src_ptrs.resize(K);
        for (uint32_t i = 0u; i < K; ++i) {
            src_ptrs[i] = src_storage.data() + static_cast<size_t>(i) * S;
        }
    }
};

struct ObservingParallelFor {
    serval::ThreadPool* pool = nullptr;
    uint32_t advertised_threads = 4u;
    bool uneven_multi_index = false;
    std::atomic<uint32_t> calls{0u};
    std::atomic<size_t> max_count{0u};

    static void dispatch_fn(void* user_ctx,
                            size_t begin,
                            size_t end,
                            serval::ParallelRangeFn task,
                            void* task_ctx) noexcept {
        auto* self = static_cast<ObservingParallelFor*>(user_ctx);
        const size_t count = (end > begin) ? (end - begin) : 0u;
        self->calls.fetch_add(1u, std::memory_order_relaxed);
        size_t prev = self->max_count.load(std::memory_order_relaxed);
        while (count > prev &&
               !self->max_count.compare_exchange_weak(prev, count, std::memory_order_relaxed)) {
        }
        if (count == 0u) {
            return;
        }
        if (self->uneven_multi_index && count >= 3u) {
            // Deliberately uneven multi-index subranges exercising worker slot reuse on [b, e)
            // across concurrent threads (e.g. [0, 1), [1, 4), [4, count)).
            const size_t cut1 = begin + 1u;
            const size_t cut2 = std::min<size_t>(end, begin + 4u);
            std::vector<std::pair<size_t, size_t>> ranges;
            ranges.emplace_back(begin, cut1);
            if (cut1 < cut2) {
                ranges.emplace_back(cut1, cut2);
            }
            if (cut2 < end) {
                ranges.emplace_back(cut2, end);
            }
            std::vector<std::thread> workers;
            workers.reserve(ranges.size());
            for (size_t wi = 0u; wi < ranges.size(); ++wi) {
                const auto r = ranges[wi];
                workers.emplace_back([task, task_ctx, wi, r]() noexcept {
                    task(task_ctx, static_cast<uint32_t>(wi), r.first, r.second);
                });
            }
            for (auto& t : workers) {
                t.join();
            }
            return;
        }
        if (self->pool != nullptr) {
            const serval::ParallelForFn inner = self->pool->parallel_for_fn();
            if (inner.dispatch != nullptr) {
                inner.dispatch(inner.user_ctx, begin, end, task, task_ctx);
                return;
            }
        }
        task(task_ctx, 0u, begin, end);
    }

    [[nodiscard]] serval::ParallelForFn fn() noexcept {
        return serval::ParallelForFn{&dispatch_fn, this, advertised_threads};
    }
};

// Reusable helper: encode block, emit chosen repairs, drop lost_mask sources, decode, verify bit-exactness + canaries.
serval::FountainDecodeStats run_roundtrip(
    const BlockFixture& fx,
    const std::vector<uint8_t>& lost_mask,
    const std::vector<uint32_t>& repair_indices,
    const serval::FountainConfig& cfg = {},
    serval::ParallelForFn parallel_for = {},
    bool verify_zero_alloc = true,
    bool use_decode_block = false) {
    using namespace serval;

    const uint32_t K = fx.K;
    const size_t S = fx.S;
    const uint32_t threads = parallel_for.enabled() ? parallel_for.num_threads : 1u;

    Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
    Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S, threads));
    FountainEncoder enc;
    REQUIRE(enc.reset(K, S, enc_ws, cfg) == Status::Ok);
    REQUIRE(enc.encode_block(fx.src_ptrs.data(), parallel_for) == Status::Ok);

    const size_t max_rep_bytes = FountainEncoder::max_repair_wire_bytes(S);
    std::vector<uint8_t> rep_storage(repair_indices.size() * max_rep_bytes, 0xCCu);
    std::vector<size_t> rep_lens(repair_indices.size(), 0u);

    for (size_t i = 0u; i < repair_indices.size();) {
        size_t j = i + 1u;
        while (j < repair_indices.size() && repair_indices[j] == repair_indices[j - 1u] + 1u) {
            ++j;
        }
        const uint32_t run_len = static_cast<uint32_t>(j - i);
        if (run_len >= 4u) {
            std::vector<uint8_t*> batch_ptrs(run_len);
            for (uint32_t k = 0u; k < run_len; ++k) {
                batch_ptrs[k] = rep_storage.data() + (i + k) * max_rep_bytes;
                const uint32_t pid = FountainEncoder::repair_packet_id(K, repair_indices[i + k]);
                rep_lens[i + k] = FountainEncoder::packet_wire_bytes(S, K, pid);
            }
            emit_ws.reset();
            REQUIRE(enc.emit_repair_batch(repair_indices[i], run_len, batch_ptrs.data(),
                                          emit_ws, parallel_for) == Status::Ok);
            i = j;
        } else {
            const uint32_t ridx = repair_indices[i];
            uint8_t* dst = rep_storage.data() + i * max_rep_bytes;
            size_t written = 0u;
            emit_ws.reset();
            REQUIRE(enc.emit_repair(ridx, dst, emit_ws, &written) == Status::Ok);
            const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx);
            REQUIRE(written == FountainEncoder::packet_wire_bytes(S, K, pid));
            rep_lens[i] = written;
            ++i;
        }
    }

    const size_t dec_ws_bytes = FountainDecoder::required_workspace_bytes(K, S, cfg, threads);
    REQUIRE(dec_ws_bytes > 0u);
    Workspace dec_ws(dec_ws_bytes);
    const uint64_t allocs_before = dec_ws.heap_allocations();

    constexpr size_t kCanaryBytes = 16u;
    const size_t out_stride = S + kCanaryBytes;
    std::vector<uint8_t> out_storage(static_cast<size_t>(K) * out_stride, 0xA5u);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_storage.data() + static_cast<size_t>(i) * out_stride;
    }

    FountainDecoder dec;
    if (use_decode_block) {
        std::vector<uint32_t> pids;
        std::vector<const uint8_t*> pptrs;
        std::vector<size_t> plens;
        pids.reserve(K + repair_indices.size());
        pptrs.reserve(K + repair_indices.size());
        plens.reserve(K + repair_indices.size());

        for (uint32_t i = 0u; i < K; ++i) {
            if (!lost_mask[i]) {
                pids.push_back(i);
                pptrs.push_back(fx.src_ptrs[i]);
                plens.push_back(S);
            }
        }
        for (size_t i = 0u; i < repair_indices.size(); ++i) {
            pids.push_back(FountainEncoder::repair_packet_id(K, repair_indices[i]));
            pptrs.push_back(rep_storage.data() + i * max_rep_bytes);
            plens.push_back(rep_lens[i]);
        }

        REQUIRE(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(),
                                 static_cast<uint32_t>(pids.size()),
                                 out_ptrs.data(), dec_ws, parallel_for, cfg) == Status::Ok);
    } else {
        REQUIRE(dec.reset(K, S, dec_ws, cfg) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            if (!lost_mask[i]) {
                REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
            }
        }
        for (size_t i = 0u; i < repair_indices.size(); ++i) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, repair_indices[i]);
            REQUIRE(dec.add_packet(pid, rep_storage.data() + i * max_rep_bytes,
                                   rep_lens[i]) == Status::Ok);
        }
        REQUIRE(dec.can_decode());
        REQUIRE(dec.decode(out_ptrs.data(), parallel_for) == Status::Ok);
    }

    if (verify_zero_alloc) {
        REQUIRE(dec_ws.heap_allocations() == allocs_before);
    }

    for (uint32_t i = 0u; i < K; ++i) {
        REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        for (size_t c = 0u; c < kCanaryBytes; ++c) {
            REQUIRE(out_ptrs[i][S + c] == 0xA5u);
        }
    }

    return dec.last_stats();
}

// ============================================================================
// Test 1: Astra-6.2 Golden C_b^-2 Regression Vector (#16)
//   T=2, K=2, S=1, D_0=0x01, D_1=0x00, erase D_0, repair coord=4 (ridx=2):
//   omega_4 = 0x5C, C_b = s_1(0x5C) = 0xBC, R_4 = 0x5D.
//   Wrong C_b^-1 gives 0xBC; exact C_b^-2 gives 0x01!
// ============================================================================
void test_astra_cb_inv2_golden_vector() {
    using namespace serval;
    std::printf("[Test 1] Astra-6.2 golden C_b^-2 regression vector...\n");

    REQUIRE(omega8(4u) == 0x5Cu);
    REQUIRE(eval_s_omega(1u, 4u) == 0xBCu);

    BlockFixture fx;
    fx.K = 2u;
    fx.S = 1u;
    fx.src_storage = {0x01u, 0x00u};
    fx.src_ptrs = {&fx.src_storage[0], &fx.src_storage[1]};

    // Verify exact repair emission R_4 = 0x5D.
    Workspace enc_ws(FountainEncoder::required_workspace_bytes(2u, 1u));
    Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(2u, 1u));
    FountainEncoder enc;
    REQUIRE(enc.reset(2u, 1u, enc_ws) == Status::Ok);
    REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

    uint8_t rep_byte = 0u;
    size_t written = 0u;
    // coord = T + repair_idx = 2 + 2 = 4.
    REQUIRE(enc.emit_repair(2u, &rep_byte, emit_ws, &written) == Status::Ok);
    REQUIRE(written == 1u);
    REQUIRE(rep_byte == 0x5Du);

    const std::vector<uint8_t> lost = {1u, 0u};
    const std::vector<uint32_t> reps = {2u};

    // (a) Regime A Direct
    {
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 32u;
        const auto stats = run_roundtrip(fx, lost, reps, cfg);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Direct);
        REQUIRE(stats.active_tier == Tier::Tier8);
    }

    // (b) Regime A Residual Fastpath
    {
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 4u;
        const auto stats = run_roundtrip(fx, lost, reps, cfg);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Residual);
        REQUIRE(stats.active_tier == Tier::Tier8);
    }

    // (c) Regime B Dense Coset Swap-Ratio (DIRECTLY exercises C_b^-2!)
    {
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;
        const auto stats = run_roundtrip(fx, lost, reps, cfg);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(stats.dense_block_count == 1u);
        REQUIRE(stats.active_tier == Tier::Tier8);
    }

    // (d) Regime C Sparse (direct C1 AND subproduct-tree C2)
    for (uint32_t sp_thresh : {0u, 32u}) {
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 2u;
        cfg.sparse_direct_max_count = sp_thresh;
        const auto stats = run_roundtrip(fx, lost, reps, cfg);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeC_Sparse);
        REQUIRE(stats.sparse_repair_count == 1u);
    }

    // (d2) #102 Test Gap #3: Pin exact higher-tier C_b != 1 golden vectors for K=2, S=1, D=(1,0):
    //      coord 256 (u = 0x0100, C_b = 0x20, P(u) = {01,01,00,00})
    //      coord 65536 (v = 0x00010000, C_b = 0x2000, P(v) = {01,00,01,00}) under forced Regime B!
    {
        REQUIRE(eval_s_omega(1u, 256u) == 0x20u);
        REQUIRE(eval_s_omega(1u, 65536u) == 0x2000u);

        uint8_t rep256[4]{}, rep65536[4]{};
        size_t w256 = 0u, w65536 = 0u;
        emit_ws.reset();
        REQUIRE(enc.emit_repair(254u, rep256, emit_ws, &w256) == Status::Ok);
        emit_ws.reset();
        REQUIRE(enc.emit_repair(65534u, rep65536, emit_ws, &w65536) == Status::Ok);
        REQUIRE(w256 == 4u && w65536 == 4u);
        const uint8_t exp256[4] = {0x01u, 0x01u, 0x00u, 0x00u};
        const uint8_t exp65536[4] = {0x01u, 0x00u, 0x01u, 0x00u};
        REQUIRE(std::memcmp(rep256, exp256, 4u) == 0);
        REQUIRE(std::memcmp(rep65536, exp65536, 4u) == 0);

        FountainConfig cfg_b{};
        cfg_b.direct_cauchy_max_erasures = 0u;
        cfg_b.residual_fastpath_max_erasures = 0u;
        cfg_b.dense_block_min_packets = 1u;
        const auto s256 = run_roundtrip(fx, lost, {254u}, cfg_b);
        REQUIRE(s256.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(s256.active_tier == Tier::Tier16);
        const auto s65536 = run_roundtrip(fx, lost, {65534u}, cfg_b);
        REQUIRE(s65536.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(s65536.active_tier == Tier::Tier32);
    }

    // (e) Multi-block C_b != 1 in GF(2^8), GF(2^16), and GF(2^32) under Regime B!
    for (uint32_t blk : {2u, 3u, 5u, 20u, 300u, 5000u}) {
        const uint32_t K = 16u;
        const uint32_t T = 16u;
        const uint32_t cb = eval_s_omega(4u, blk * T);
        REQUIRE(cb != 0u && cb != 1u);
        BlockFixture fx2;
        fx2.init(K, 13u, 0xA57A0000ull + blk);
        std::vector<uint8_t> lmask(K, 0u);
        std::vector<uint32_t> ridx;
        for (uint32_t i = 0u; i < 8u; ++i) {
            lmask[i * 2u] = 1u;
            // coord = blk * T + i -> repair_idx = coord - T = (blk - 1) * T + i
            ridx.push_back((blk - 1u) * T + i);
        }
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 4u;
        const auto stats = run_roundtrip(fx2, lmask, ridx, cfg);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(stats.dense_block_count == 1u);
        REQUIRE(stats.active_tier == tier_for_coord(blk * T + 7u));
    }
}

// ============================================================================
// Test 2: Theorem 1.1 Lazy Tier Escalation (coord 255 -> 256, 65535 -> 65536)
//   Also verifies mixed-tier decoding (Tier 1 + Tier 2 + Tier 3 repairs together)
//   and odd S wire sizing across every tier boundary!
// ============================================================================
void test_lazy_tier_escalation_boundaries() {
    using namespace serval;
    std::printf("[Test 2] Theorem 1.1 lazy tier escalation (255->256, 65535->65536)...\n");

    const uint32_t odd_sizes[] = {1u, 2u, 3u, 5u, 13u, 17u, 63u, 64u, 65u, 1001u, 1408u};

    for (uint32_t S : odd_sizes) {
        const uint32_t K = 16u;
        BlockFixture fx;
        fx.init(K, S, 0x11223344ull ^ S);

        // (a) Pure Tier 1 up to coord 255 (repair_idx = 255 - 16 = 239)
        {
            std::vector<uint8_t> lost(K, 0u);
            lost[0] = lost[5] = lost[15] = 1u;
            std::vector<uint32_t> reps = {237u, 238u, 239u};  // coords 253, 254, 255
            const auto stats = run_roundtrip(fx, lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier8);
            REQUIRE(stats.max_coord == 255u);
        }

        // (b) Straddling 255 -> 256 (Tier 1 + Tier 2 repairs mixed!)
        {
            std::vector<uint8_t> lost(K, 0u);
            lost[1] = lost[7] = lost[14] = 1u;
            std::vector<uint32_t> reps = {239u, 240u, 241u};  // coords 255 (T1), 256 (T2), 257 (T2)
            const auto stats = run_roundtrip(fx, lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier16);
            REQUIRE(stats.max_coord == 257u);
        }

        // (c) Pure Tier 2 right at 65535 (repair_idx = 65535 - 16 = 65519)
        {
            std::vector<uint8_t> lost(K, 0u);
            lost[2] = lost[9] = 1u;
            std::vector<uint32_t> reps = {65518u, 65519u};  // coords 65534, 65535
            const auto stats = run_roundtrip(fx, lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier16);
            REQUIRE(stats.max_coord == 65535u);
        }

        // (d) Straddling 65535 -> 65536 AND mixing all 3 tiers (Tier 1 + Tier 2 + Tier 3)!
        {
            std::vector<uint8_t> lost(K, 0u);
            lost[0] = lost[3] = lost[8] = lost[12] = 1u;
            // coords: 255 (Tier 1), 256 (Tier 2), 65535 (Tier 2), 65536 (Tier 3)
            std::vector<uint32_t> reps = {239u, 240u, 65519u, 65520u};
            const auto stats = run_roundtrip(fx, lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.max_coord == 65536u);

            // Also verify forced Regime B/C on the exact same mixed-tier set!
            FountainConfig cfg{};
            cfg.direct_cauchy_max_erasures = 0u;
            cfg.residual_fastpath_max_erasures = 0u;
            cfg.dense_block_min_packets = 2u;
            const auto stats_c = run_roundtrip(fx, lost, reps, cfg);
            REQUIRE(stats_c.active_tier == Tier::Tier32);
            REQUIRE(stats_c.regime == FountainDecodeRegime::RegimeC_Sparse);
        }
    }

    // Check K = 255, 256, 257 boundary behavior (T = 256 vs T = 512).
    for (uint32_t K : {255u, 256u, 257u}) {
        BlockFixture fx;
        fx.init(K, 17u, 0x256000ull + K);
        std::vector<uint8_t> lost(K, 0u);
        std::vector<uint32_t> reps;
        for (uint32_t i = 0u; i < 40u; ++i) {
            lost[i * 5u] = 1u;
            reps.push_back(i);  // coords T + i >= 256 (Tier 2!)
        }
        // Under Exp 4 auto thresholds: e0 = 40 <= 4*sqrt(255) = 60 -> RegimeA_Residual (1 block).
        const auto stats_auto = run_roundtrip(fx, lost, reps);
        REQUIRE(stats_auto.active_tier == Tier::Tier16);
        REQUIRE(stats_auto.regime == FountainDecodeRegime::RegimeA_Residual);

        // With residual disabled -> RegimeB_Dense!
        FountainConfig cfg_b{};
        cfg_b.residual_fastpath_max_erasures = 0u;
        const auto stats_b = run_roundtrip(fx, lost, reps, cfg_b);
        REQUIRE(stats_b.active_tier == Tier::Tier16);
        REQUIRE(stats_b.regime == FountainDecodeRegime::RegimeB_Dense);
    }
}

// ============================================================================
// Test 3: All Edge K & Odd S Across Regimes (incl. K = 65536, 131072 smoke)
// ============================================================================
void test_edge_k_and_odd_s() {
    using namespace serval;
    std::printf("[Test 3] Edge K sweep & odd packet sizes...\n");

    const uint32_t edge_ks[] = {
        1u, 2u, 3u, 7u, 16u, 127u, 255u, 256u, 257u, 1000u, 4096u, 4097u, 16384u
    };
    const size_t odd_s[] = {1u, 3u, 5u, 17u, 1001u, 1408u, 4096u};

    SplitMix64 rng(0xC0FFEE1234567890ull);

    for (size_t ki = 0u; ki < std::size(edge_ks); ++ki) {
        const uint32_t K = edge_ks[ki];
        const size_t S = (K >= 4096u) ? odd_s[ki % 5u] : odd_s[ki % std::size(odd_s)];
        BlockFixture fx;
        fx.init(K, S, 0x700000ull + K * 131u + S);

        // (a) Zero loss (e_0 = 0)
        {
            std::vector<uint8_t> lost(K, 0u);
            const auto stats = run_roundtrip(fx, lost, {});
            REQUIRE(stats.regime == FountainDecodeRegime::ZeroLoss);
            REQUIRE(stats.lost_source_count == 0u);
        }

        // (b) Single erasure (e_0 = 1 -> Regime A)
        {
            std::vector<uint8_t> lost(K, 0u);
            lost[K - 1u] = 1u;
            const auto stats = run_roundtrip(fx, lost, {0u});
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Direct);
            REQUIRE(stats.lost_source_count == 1u);
        }

        // (c) ~35% loss (or all K if K <= 3): exercises Regime A for small K and Regime B for K >= 100.
        {
            const uint32_t e0 = std::max<uint32_t>(1u, (K * 35u) / 100u);
            std::vector<uint32_t> perm(K);
            std::iota(perm.begin(), perm.end(), 0u);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t j = i + (rng.next_u32() % (K - i));
                std::swap(perm[i], perm[j]);
            }
            std::vector<uint8_t> lost(K, 0u);
            for (uint32_t i = 0u; i < e0; ++i) {
                lost[perm[i]] = 1u;
            }
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                // Span across block 1 and block 2 when e0 is large.
                reps.push_back(i * 2u + 1u);
            }
            const auto stats = run_roundtrip(fx, lost, reps, {}, {}, true, (ki & 1u) != 0u);
            REQUIRE(stats.lost_source_count == e0);
            const uint32_t tau_d = thresholds::mode1_tau_direct(K, S, active_isa());
            const uint32_t tau_r = thresholds::mode1_tau_residual(K, active_isa());
            if (e0 <= tau_d) {
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Direct);
            } else if (e0 <= tau_r) {
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Residual);
            } else {
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            }
        }
    }

    // Odd S full matrix on representative K = 100 (shortened Tier 1 -> Tier 2) and K = 300 (Tier 2).
    for (size_t S : odd_s) {
        for (uint32_t K : {100u, 300u}) {
            BlockFixture fx;
            fx.init(K, S, 0x55550000ull + K * 17u + S);
            const uint32_t e0 = 40u;
            std::vector<uint8_t> lost(K, 0u);
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < e0; ++i) {
                lost[i * 2u] = 1u;
                reps.push_back(10u + i);
            }
            FountainConfig cfg_b{};
            cfg_b.residual_fastpath_max_erasures = 0u;
            const auto stats = run_roundtrip(fx, lost, reps, cfg_b);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
        }
    }

    // Quick Tier 3 large-K smoke check: K = 65536 and K = 131072 (small S for fast test execution).
    for (uint32_t K : {65536u, 131072u}) {
        const size_t S = 17u;
        BlockFixture fx;
        fx.init(K, S, 0x99990000ull + K);

        // Regime A Direct (e_0 = 5)
        {
            std::vector<uint8_t> lost(K, 0u);
            lost[0] = lost[1234] = lost[32768] = lost[K - 2] = lost[K - 1] = 1u;
            std::vector<uint32_t> reps = {0u, 17u, 1000u, 50000u, 500000u};
            const auto stats = run_roundtrip(fx, lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Direct);
        }

        // Regime A Residual (auto, e_0 = 64 in 1 block <= tau_residual = 1024) AND Regime B (residual=0)
        {
            std::vector<uint8_t> lost(K, 0u);
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 64u; ++i) {
                lost[i * 997u % K] = 1u;
                reps.push_back(i * 3u);
            }
            uint32_t e0 = 0u;
            for (uint8_t v : lost) e0 += v;
            reps.resize(e0);
            const auto stats_auto = run_roundtrip(fx, lost, reps);
            REQUIRE(stats_auto.active_tier == Tier::Tier32);
            REQUIRE(stats_auto.regime == FountainDecodeRegime::RegimeA_Residual);

            FountainConfig cfg_b{};
            cfg_b.residual_fastpath_max_erasures = 0u;
            const auto stats_b = run_roundtrip(fx, lost, reps, cfg_b);
            REQUIRE(stats_b.active_tier == Tier::Tier32);
            REQUIRE(stats_b.regime == FountainDecodeRegime::RegimeB_Dense);
        }
    }

    // Real-world MTU payload S = 1408 on K = 4097 (shortened) and K = 16384 (10% loss) with ThreadPool!
    {
        ThreadPool pool(4u);
        for (uint32_t K : {4097u, 16384u}) {
            const size_t S = 1408u;
            BlockFixture fx;
            fx.init(K, S, 0x14080000ull + K);
            const uint32_t e0 = K / 10u;
            std::vector<uint8_t> lost(K, 0u);
            std::vector<uint32_t> reps;
            reps.reserve(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                lost[i * 10u] = 1u;
                reps.push_back(i * 2u);
            }
            const auto stats = run_roundtrip(fx, lost, reps, {}, pool.parallel_for_fn());
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(stats.lost_source_count == e0);
        }
    }

    // K = 1 exhaustive check across all 3 tiers & all 4 regimes!
    {
        BlockFixture fx;
        fx.init(1u, 13u, 0x00010013ull);
        const std::vector<uint8_t> lost = {1u};
        for (uint32_t ridx : {0u, 255u, 65535u}) {  // coords 1 (T1), 256 (T2), 65536 (T3)
            const std::vector<uint32_t> reps = {ridx};
            const Tier exp_tier = tier_for_coord(1u + ridx);
            REQUIRE(run_roundtrip(fx, lost, reps).active_tier == exp_tier);

            FountainConfig cfg_res{};
            cfg_res.direct_cauchy_max_erasures = 0u;
            cfg_res.residual_fastpath_max_erasures = 4u;
            REQUIRE(run_roundtrip(fx, lost, reps, cfg_res).regime ==
                    FountainDecodeRegime::RegimeA_Residual);

            FountainConfig cfg_b{};
            cfg_b.direct_cauchy_max_erasures = 0u;
            cfg_b.residual_fastpath_max_erasures = 0u;
            cfg_b.dense_block_min_packets = 1u;
            REQUIRE(run_roundtrip(fx, lost, reps, cfg_b).regime ==
                    FountainDecodeRegime::RegimeB_Dense);

            FountainConfig cfg_c{};
            cfg_c.direct_cauchy_max_erasures = 0u;
            cfg_c.residual_fastpath_max_erasures = 0u;
            cfg_c.dense_block_min_packets = 2u;
            cfg_c.sparse_direct_max_count = 0u;
            REQUIRE(run_roundtrip(fx, lost, reps, cfg_c).regime ==
                    FountainDecodeRegime::RegimeC_Sparse);
        }
    }

    // > 16 dense repair blocks (exercises streaming single-mask Regime B path!)
    {
        const uint32_t K = 128u;
        const uint32_t T = 128u;
        const size_t S = 131u;
        BlockFixture fx;
        fx.init(K, S, 0x20B10C00ull);
        const uint32_t num_blks = 20u;
        const uint32_t per_blk = 4u;
        const uint32_t e0 = num_blks * per_blk;  // 80
        std::vector<uint8_t> lost(K, 0u);
        for (uint32_t i = 0u; i < e0; ++i) lost[i] = 1u;
        std::vector<uint32_t> reps;
        reps.reserve(e0);
        for (uint32_t b = 0u; b < num_blks; ++b) {
            for (uint32_t j = 0u; j < per_blk; ++j) {
                reps.push_back(b * T + j * 17u);
            }
        }
        FountainConfig cfg{};
        cfg.dense_block_min_packets = 4u;
        const auto stats = run_roundtrip(fx, lost, reps, cfg);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(stats.dense_block_count == num_blks);
    }
}

// ============================================================================
// Test 4: Exhaustive Loss Regimes (A=1/32, Residual, B=33/50%, C=99.9% @ 5M,
//         Hybrid B+C, and e_0==K 100% Systematic Loss on pow2 & non-pow2)
// ============================================================================
void test_all_loss_regimes() {
    using namespace serval;
    std::printf("[Test 4] All loss regimes (A, Residual, B, C @ 5M+, Hybrid B+C, e_0==K)...\n");

    // 4a. Exact boundary e_0 = 32 (Regime A) vs e_0 = 33 (Regime B) + Exp 4 auto transitions
    {
        const uint32_t K = 200u;
        const size_t S = 1408u;
        BlockFixture fx;
        fx.init(K, S, 0x32330001ull);

        FountainConfig cfg_explicit{};
        cfg_explicit.direct_cauchy_max_erasures = 32u;
        cfg_explicit.residual_fastpath_max_erasures = 0u;

        for (uint32_t e0 : {1u, 8u, 9u, 32u, 33u, 100u}) {
            std::vector<uint8_t> lost(K, 0u);
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < e0; ++i) {
                lost[(i * 7u) % K] = 1u;
            }
            uint32_t actual_e0 = 0u;
            for (uint8_t v : lost) actual_e0 += v;
            for (uint32_t i = 0u; i < actual_e0; ++i) {
                reps.push_back(i);
            }
            const auto stats = run_roundtrip(fx, lost, reps, cfg_explicit);
            REQUIRE(stats.lost_source_count == actual_e0);
            if (actual_e0 <= 32u) {
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Direct);
            } else {
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            }

            // Also verify default Exp 4 auto regime selection on the exact same inputs!
            const auto stats_auto = run_roundtrip(fx, lost, reps);
            const uint32_t td = thresholds::mode1_tau_direct(K, S, active_isa());
            const uint32_t tr = thresholds::mode1_tau_residual(K, active_isa());
            if (actual_e0 <= td) {
                REQUIRE(stats_auto.regime == FountainDecodeRegime::RegimeA_Direct);
            } else if (actual_e0 <= tr) {
                REQUIRE(stats_auto.regime == FountainDecodeRegime::RegimeA_Residual);
            } else {
                REQUIRE(stats_auto.regime == FountainDecodeRegime::RegimeB_Dense);
            }
        }
    }

    // 4b. Optional Forward Residual Subtraction Fastpath (1 block AND 2 blocks, Tier 1, 2, 3)
    {
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 16u;
        cfg.residual_fastpath_max_erasures = 64u;

        // Tier 1 (K=100, T=128, 1 block inside [128..255])
        {
            BlockFixture fx;
            fx.init(100u, 137u, 0x4B01u);
            std::vector<uint8_t> lost(100u, 0u);
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 40u; ++i) {
                lost[i * 2u] = 1u;
                reps.push_back(i * 3u);  // coords 128 + 3i <= 245 < 256 -> Tier 1
            }
            const auto stats = run_roundtrip(fx, lost, reps, cfg);
            REQUIRE(stats.active_tier == Tier::Tier8);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Residual);
        }

        // Tier 2 (K=300, T=512, 2 repair blocks!)
        {
            BlockFixture fx;
            fx.init(300u, 1001u, 0x4B02u);
            std::vector<uint8_t> lost(300u, 0u);
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 50u; ++i) {
                lost[i * 5u] = 1u;
                // First 25 in block 1 (repair_idx 0..24), next 25 in block 3 (repair_idx 2*512..2*512+24)
                reps.push_back(i < 25u ? i : (1024u + (i - 25u)));
            }
            const auto stats = run_roundtrip(fx, lost, reps, cfg);
            REQUIRE(stats.active_tier == Tier::Tier16);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Residual);
        }

        // Tier 3 (K=200, T=256, 2 repair blocks beyond 65536!)
        {
            BlockFixture fx;
            fx.init(200u, 333u, 0x4B03u);
            std::vector<uint8_t> lost(200u, 0u);
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 48u; ++i) {
                lost[i * 4u] = 1u;
                reps.push_back(i < 24u ? (70000u + i) : (200000u + (i - 24u)));
            }
            const auto stats = run_roundtrip(fx, lost, reps, cfg);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Residual);
        }

        // #74 regression: RegimeA_Residual with e_0 == K == 40 (num_sys == 0, 1 block AND 2 blocks!)
        {
            BlockFixture fx;
            fx.init(40u, 131u, 0x4B04u);
            std::vector<uint8_t> all_lost(40u, 1u);
            // 1 repair block
            std::vector<uint32_t> reps1(40u);
            std::iota(reps1.begin(), reps1.end(), 0u);
            const auto s1 = run_roundtrip(fx, all_lost, reps1, cfg);
            REQUIRE(s1.regime == FountainDecodeRegime::RegimeA_Residual);
            REQUIRE(s1.lost_source_count == 40u);
            // 2 repair blocks (T = 64 -> block 1 + block 3)
            std::vector<uint32_t> reps2;
            for (uint32_t i = 0u; i < 20u; ++i) reps2.push_back(i);
            for (uint32_t i = 0u; i < 20u; ++i) reps2.push_back(128u + i);
            const auto s2 = run_roundtrip(fx, all_lost, reps2, cfg);
            REQUIRE(s2.regime == FountainDecodeRegime::RegimeA_Residual);
            REQUIRE(s2.lost_source_count == 40u);
        }
    }

    // 4b2. #74 P1 #3 regression: 2D row+column Cauchy tiling (num_dst = e_0 > 65,536!)
    //      K = 70,000, T = 131,072, S = 4, e_0 = 66,000: 65,996 dense repairs + 4 sparse repairs
    //      -> Hybrid B+C Sub-case C1 calls run_tiled_cauchy_matmul with num_dst = 66,000 > 65,536!
    {
        const uint32_t K = 70000u;
        const uint32_t T = 131072u;
        const size_t S = 4u;
        const uint32_t e0 = 66000u;
        const uint32_t k_s = 4u;
        BlockFixture fx;
        fx.init(K, S, 0x2D711E00ull);
        std::vector<uint8_t> lost(K, 0u);
        for (uint32_t i = 0u; i < e0; ++i) {
            lost[i] = 1u;
        }
        std::vector<uint32_t> reps;
        reps.reserve(e0);
        for (uint32_t i = 0u; i < e0 - k_s; ++i) {
            reps.push_back(i);  // block 1 dense
        }
        for (uint32_t j = 0u; j < k_s; ++j) {
            const uint32_t blk = 3u + j * 2u;  // 1 repair per distinct block -> sparse!
            reps.push_back(blk * T + j - T);
        }
        const auto stats = run_roundtrip(fx, lost, reps);
        REQUIRE(stats.active_tier == Tier::Tier32);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
        REQUIRE(stats.dense_block_count == 1u);
        REQUIRE(stats.sparse_repair_count == k_s);
        REQUIRE(stats.lost_source_count == e0);
    }

    // 4c. Regime C: 99.9% scattered 1-per-block loss up to packet_id = 5,000,000+!
    {
        const uint32_t K = 1000u;
        const uint32_t T = 1024u;
        const size_t S = 257u;  // odd S
        BlockFixture fx;
        fx.init(K, S, 0x5000000ull);

        std::vector<uint8_t> lost(K, 1u);
        lost[500] = 0u;  // 99.9% loss (999 lost out of 1000!)
        std::vector<uint32_t> reps;
        reps.reserve(999u);
        for (uint32_t i = 0u; i < 999u; ++i) {
            // Strictly 1 repair per distinct block, reaching packet_id > 5,000,000!
            // blk = 1 + i * 5 -> coord = blk * 1024 + (i % 1024) -> max coord ~ 5,115,000!
            const uint32_t blk = 1u + i * 5u;
            const uint32_t coord = blk * T + ((i * 73u) & (T - 1u));
            reps.push_back(coord - T);
        }
        REQUIRE(FountainEncoder::repair_packet_id(K, reps.back()) > 5000000u);

        const auto stats = run_roundtrip(fx, lost, reps);
        REQUIRE(stats.active_tier == Tier::Tier32);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeC_Sparse);
        REQUIRE(stats.dense_block_count == 0u);
        REQUIRE(stats.sparse_repair_count == 999u);
        REQUIRE(stats.max_coord > 5000000u);
    }

    // 4d. Hybrid Regime B + C: BOTH k_s <= 32 (direct C1) AND k_s > 32 (subproduct-tree C2)!
    for (uint32_t k_s : {12u, 80u}) {
        const uint32_t K = 512u;
        const uint32_t T = 512u;
        const size_t S = 517u;
        BlockFixture fx;
        fx.init(K, S, 0xBC0000ull + k_s);

        const uint32_t dense_cnt = 120u;
        const uint32_t e0 = dense_cnt + k_s;
        std::vector<uint8_t> lost(K, 0u);
        for (uint32_t i = 0u; i < e0; ++i) {
            lost[(i * 3u) % K] = 1u;
        }
        uint32_t actual_e0 = 0u;
        for (uint8_t v : lost) actual_e0 += v;
        REQUIRE(actual_e0 == e0);

        std::vector<uint32_t> reps;
        reps.reserve(e0);
        // 60 dense repairs in block 1, 60 dense repairs in block 2
        for (uint32_t i = 0u; i < 60u; ++i) {
            reps.push_back(i * 7u);
        }
        for (uint32_t i = 0u; i < 60u; ++i) {
            reps.push_back(T + i * 5u);
        }
        // k_s scattered 1-per-block repairs reaching > 5,000,000
        for (uint32_t j = 0u; j < k_s; ++j) {
            const uint32_t blk = 100u + j * 120u;
            const uint32_t coord = blk * T + ((j * 29u) & (T - 1u));
            reps.push_back(coord - T);
        }

        const auto stats = run_roundtrip(fx, lost, reps);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
        REQUIRE(stats.dense_block_count == 2u);
        REQUIRE(stats.sparse_repair_count == k_s);
        REQUIRE(stats.active_tier == Tier::Tier32);
    }

    // 4d2. #102 Test Gap #2: Hybrid B+C multipoint A_sp branch (8 * e_0 < T, k_s > sparse_direct)!
    //      T = 128, e_0 = 8 (5 dense in block 1 + 3 singleton sparse in blocks 3, 5, 7 -> 8*8=64 < 128).
    {
        const uint32_t K = 128u;
        const uint32_t T = 128u;
        const size_t S = 137u;
        BlockFixture fx;
        fx.init(K, S, 0xBC008001ull);
        std::vector<uint8_t> lost(K, 0u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            lost[i * 15u] = 1u;
        }
        std::vector<uint32_t> reps = {
            0u, 3u, 9u, 17u, 42u,                    // 5 dense in block 1
            2u * T + 5u, 4u * T + 19u, 600u * T + 7u // 3 singleton sparse (incl. Tier 3!)
        };
        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 4u;
        cfg.sparse_direct_max_count = 2u;  // forces C2 subproduct-tree + multipoint A_sp!
        const auto stats = run_roundtrip(fx, lost, reps, cfg);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
        REQUIRE(stats.dense_block_count == 1u);
        REQUIRE(stats.sparse_repair_count == 3u);
        REQUIRE(stats.active_tier == Tier::Tier32);
    }

    // 4e. 100% Systematic Loss (e_0 == K):
    //     Power-of-two K = 256, 1024 AND non-power-of-two K = 300!
    for (uint32_t K : {256u, 300u, 1024u}) {
        const uint32_t T = next_pow2(K);
        const size_t S = 389u;
        BlockFixture fx;
        fx.init(K, S, 0x100E000ull + K);
        std::vector<uint8_t> all_lost(K, 1u);

        // (i) Single contiguous repair block (exercises complete-block fastpath for K=256, 1024,
        //     and shortened-gap invariance [300, 512) for K=300!)
        {
            std::vector<uint32_t> reps(K);
            for (uint32_t i = 0u; i < K; ++i) {
                reps[i] = 2u * T + i;  // block 3 (C_b != 1!)
            }
            const auto stats = run_roundtrip(fx, all_lost, reps);
            REQUIRE(stats.lost_source_count == K);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
        }

        // (ii) Split across 2 dense blocks (exercises deg(R) == T with T+1 coeffs in full Regime B!)
        {
            std::vector<uint32_t> reps;
            reps.reserve(K);
            const uint32_t half = K / 2u;
            for (uint32_t i = 0u; i < half; ++i) {
                reps.push_back(i * 2u);            // block 1
            }
            for (uint32_t i = 0u; i < K - half; ++i) {
                reps.push_back(2u * T + i * 2u + 1u);  // block 3
            }
            const auto stats = run_roundtrip(fx, all_lost, reps);
            REQUIRE(stats.lost_source_count == K);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(stats.dense_block_count == 2u);
        }

        // (iii) 100% scattered 1-per-block (e_0 == K == k_s in Regime C, including K == T == 256!)
        if (K <= 300u) {
            std::vector<uint32_t> reps;
            reps.reserve(K);
            for (uint32_t i = 0u; i < K; ++i) {
                const uint32_t blk = 10u + i * 37u;
                const uint32_t coord = blk * T + (i & (T - 1u));
                reps.push_back(coord - T);
            }
            const auto stats = run_roundtrip(fx, all_lost, reps);
            REQUIRE(stats.lost_source_count == K);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(stats.sparse_repair_count == K);
        }
    }
}

// ============================================================================
// Test 5: Streaming add_source_packet == Bulk encode_block Bit-Identity
// ============================================================================
void test_streaming_vs_bulk_identity() {
    using namespace serval;
    std::printf("[Test 5] Streaming add_source_packet == bulk encode_block bit-identity...\n");

    SplitMix64 rng(0x57EA3116ull);
    for (uint32_t K : {1u, 3u, 16u, 127u, 256u, 300u, 1000u}) {
        const size_t S = (K == 1000u) ? 1408u : 131u;
        BlockFixture fx;
        fx.init(K, S, 0x57EA0000ull + K);

        Workspace ws_bulk(FountainEncoder::required_workspace_bytes(K, S));
        Workspace ws_seq(FountainEncoder::required_workspace_bytes(K, S));
        Workspace ws_shuf(FountainEncoder::required_workspace_bytes(K, S));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));

        FountainEncoder enc_bulk, enc_seq, enc_shuf;
        REQUIRE(enc_bulk.reset(K, S, ws_bulk) == Status::Ok);
        REQUIRE(enc_seq.reset(K, S, ws_seq) == Status::Ok);
        REQUIRE(enc_shuf.reset(K, S, ws_shuf) == Status::Ok);

        REQUIRE(enc_bulk.encode_block(fx.src_ptrs.data()) == Status::Ok);

        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(enc_seq.add_source_packet(i, fx.src_ptrs[i]) == Status::Ok);
        }
        REQUIRE(enc_seq.finalize_source() == Status::Ok);

        std::vector<uint32_t> order(K);
        std::iota(order.begin(), order.end(), 0u);
        for (uint32_t i = 0u; i < K; ++i) {
            const uint32_t j = i + (rng.next_u32() % (K - i));
            std::swap(order[i], order[j]);
        }
        for (uint32_t idx : order) {
            REQUIRE(enc_shuf.add_source_packet(idx, fx.src_ptrs[idx]) == Status::Ok);
        }
        REQUIRE(enc_shuf.finalize_source() == Status::Ok);

        // Check repairs across Tier 1, Tier 2, and Tier 3 coordinates!
        const uint32_t test_ridxs[] = {0u, 1u, 7u, 260u, 70000u, 500000u};
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        std::vector<uint8_t> b_bulk(max_w), b_seq(max_w), b_shuf(max_w);

        for (uint32_t ridx : test_ridxs) {
            if (ridx >= FountainEncoder::max_repair_count(K)) continue;
            size_t n1 = 0u, n2 = 0u, n3 = 0u;
            emit_ws.reset();
            REQUIRE(enc_bulk.emit_repair(ridx, b_bulk.data(), emit_ws, &n1) == Status::Ok);
            emit_ws.reset();
            REQUIRE(enc_seq.emit_repair(ridx, b_seq.data(), emit_ws, &n2) == Status::Ok);
            emit_ws.reset();
            REQUIRE(enc_shuf.emit_repair(ridx, b_shuf.data(), emit_ws, &n3) == Status::Ok);
            REQUIRE(n1 == n2 && n2 == n3);
            REQUIRE(std::memcmp(b_bulk.data(), b_seq.data(), n1) == 0);
            REQUIRE(std::memcmp(b_bulk.data(), b_shuf.data(), n1) == 0);
        }

        // Decode from streaming-encoded batch repairs!
        const uint32_t e0 = std::max<uint32_t>(1u, K / 3u);
        std::vector<uint8_t> rep_batch(e0 * max_w);
        std::vector<uint8_t*> rep_ptrs(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            rep_ptrs[i] = rep_batch.data() + i * max_w;
        }
        emit_ws.reset();
        REQUIRE(enc_seq.emit_repair_batch(5u, e0, rep_ptrs.data(), emit_ws) == Status::Ok);

        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
        for (uint32_t i = e0; i < K; ++i) {
            REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, 5u + i);
            const size_t wlen = FountainEncoder::packet_wire_bytes(S, K, pid);
            REQUIRE(dec.add_packet(pid, rep_ptrs[i], wlen) == Status::Ok);
        }
        std::vector<uint8_t> out(static_cast<size_t>(K) * S);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + i * S;
        REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }
    }
}

// ============================================================================
// Test 6: Differential ISA Parity (Scalar == AVX2 == AVX2+GFNI) &
//         Multi-Threaded ThreadPool Parity (Large S, Multi-Block Small S, Regime C)
// ============================================================================
void test_isa_and_threadpool_parity() {
    using namespace serval;
    std::printf("[Test 6] Differential ISA parity (all host ISAs) & ThreadPool parity...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };

    // Scenarios covering Tier 1, Tier 2, Tier 3, Regime A, Residual (incl. Tier2->Tier3),
    // Regime B, Regime C, Hybrid B+C.
    struct Scenario {
        const char* name;
        uint32_t K;
        size_t S;
        uint32_t e0;
        FountainConfig cfg;
        uint32_t mode;  // 0=dense(1 blk), 1=scattered, 2=hybrid, 3=multi-dense(4 blk), 4=2-blk Tier2, 5=2-blk Tier3
        FountainDecodeRegime expected_regime;
    };

    FountainConfig cfg_def{};
    FountainConfig cfg_dir{};
    cfg_dir.direct_cauchy_max_erasures = 16u;
    cfg_dir.residual_fastpath_max_erasures = 0u;
    FountainConfig cfg_res{};
    cfg_res.direct_cauchy_max_erasures = 8u;
    cfg_res.residual_fastpath_max_erasures = 64u;
    FountainConfig cfg_b{};
    cfg_b.direct_cauchy_max_erasures = 8u;
    cfg_b.residual_fastpath_max_erasures = 0u;

    const Scenario scenarios[] = {
        {"Tier1_RegimeA",         64u,  317u,  12u, cfg_dir, 0u, FountainDecodeRegime::RegimeA_Direct},
        {"Tier1_RegimeB",         100u, 1408u, 45u, cfg_b,   0u, FountainDecodeRegime::RegimeB_Dense},
        {"Tier2_Residual_2Blk",   256u, 1001u, 40u, cfg_res, 4u, FountainDecodeRegime::RegimeA_Residual},
        {"Tier2to3_Residual",     300u, 1001u, 44u, cfg_res, 5u, FountainDecodeRegime::RegimeA_Residual},
        {"Tier2_MultiDense",      512u, 1408u, 200u, cfg_def, 3u, FountainDecodeRegime::RegimeB_Dense},
        {"Tier3_RegimeC",         256u, 521u,  96u, cfg_def, 1u, FountainDecodeRegime::RegimeC_Sparse},
        {"Tier3_HybridBC",        300u, 1408u, 120u, cfg_def, 2u, FountainDecodeRegime::RegimeBC_Hybrid},
    };

    for (const auto& sc : scenarios) {
        BlockFixture fx;
        fx.init(sc.K, sc.S, 0x15A00000ull + sc.K * 31u + sc.S + sc.mode * 997u);
        const uint32_t T = next_pow2(sc.K);

        std::vector<uint8_t> lost(sc.K, 0u);
        for (uint32_t i = 0u; i < sc.e0; ++i) {
            lost[(i * 3u) % sc.K] = 1u;
        }
        uint32_t actual_e0 = 0u;
        for (uint8_t v : lost) actual_e0 += v;

        std::vector<uint32_t> reps;
        reps.reserve(actual_e0);
        if (sc.mode == 0u) {
            for (uint32_t i = 0u; i < actual_e0; ++i) reps.push_back(i);
        } else if (sc.mode == 1u) {
            for (uint32_t i = 0u; i < actual_e0; ++i) {
                const uint32_t blk = 300u + i * 19u;
                reps.push_back(blk * T + ((i * 11u) & (T - 1u)) - T);
            }
        } else if (sc.mode == 2u) {
            const uint32_t half = actual_e0 / 2u;
            for (uint32_t i = 0u; i < half; ++i) reps.push_back(i * 3u);
            for (uint32_t i = half; i < actual_e0; ++i) {
                const uint32_t blk = 400u + (i - half) * 13u;
                reps.push_back(blk * T + ((i * 7u) & (T - 1u)) - T);
            }
        } else if (sc.mode == 4u) {
            // Exactly 2 repair blocks in Tier 2 (exercises Residual 2-block path under every ISA!)
            const uint32_t half = actual_e0 / 2u;
            for (uint32_t i = 0u; i < half; ++i) reps.push_back(i * 3u);
            for (uint32_t i = half; i < actual_e0; ++i) reps.push_back(2u * T + (i - half) * 3u);
        } else if (sc.mode == 5u) {
            // Base Tier 2 (K=300, T=512) -> Work Tier 3 (2 blocks beyond 65536) with surviving sources!
            const uint32_t half = actual_e0 / 2u;
            for (uint32_t i = 0u; i < half; ++i) reps.push_back(200u * T + i * 2u);
            for (uint32_t i = half; i < actual_e0; ++i) reps.push_back(205u * T + (i - half) * 2u);
        } else {
            // Multi-dense: 4 blocks
            for (uint32_t i = 0u; i < actual_e0; ++i) {
                const uint32_t b = i & 3u;
                const uint32_t off = i >> 2u;
                reps.push_back(b * T + off * 2u);
            }
        }

        // Cross-check EVERY supported ISA produces bit-identical repairs & decoded outputs!
        std::vector<uint8_t> ref_rep;
        for (IsaLevel isa : all_isas) {
            if (!isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            REQUIRE(guard.applied());
            REQUIRE(active_isa() == isa);

            // Check encoder repair bit-identity across ISAs
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(sc.K, sc.S, sc.cfg));
            Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(sc.K, sc.S));
            FountainEncoder enc;
            REQUIRE(enc.reset(sc.K, sc.S, enc_ws, sc.cfg) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(sc.S);
            std::vector<uint8_t> cur_rep(reps.size() * max_w, 0u);
            for (size_t i = 0u; i < reps.size(); ++i) {
                emit_ws.reset();
                REQUIRE(enc.emit_repair(reps[i], cur_rep.data() + i * max_w, emit_ws) == Status::Ok);
            }
            if (ref_rep.empty()) {
                ref_rep = cur_rep;
            } else {
                REQUIRE(cur_rep == ref_rep);
            }

            // Full roundtrip under forced ISA + assert exact expected regime!
            const auto stats = run_roundtrip(fx, lost, reps, sc.cfg);
            REQUIRE(stats.regime == sc.expected_regime);
        }
    }

    // Multi-threaded ThreadPool parity (2, 4, 8 threads) on:
    //   (a) Large S = 16384 (byte-slab parallel across Regime A, B, C, Hybrid)
    //   (b) Small S = 1408 with 4 dense blocks (multi-block parallel)
    for (uint32_t nt : {2u, 4u, 8u}) {
        ThreadPool pool(nt);
        ParallelForFn pfn = pool.parallel_for_fn();

        FountainConfig mt_cfg{};
        mt_cfg.parallel_min_work_bytes = 1024u;  // Force parallel dispatch even on medium tests

        // (a) Large S = 16384, Tier 2 Regime B + Tier 3 Hybrid B+C + Regime C
        {
            const uint32_t K = 256u;
            const uint32_t T = 256u;
            const size_t S = 16384u;
            BlockFixture fx;
            fx.init(K, S, 0x77700000ull + nt);

            // Regime A Direct (e_0 = 8 <= tau_direct(256) = 8) & Residual (e_0 = 16)
            {
                std::vector<uint8_t> lost(K, 0u);
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    lost[i * 31u] = 1u;
                    reps.push_back(i * 3u);
                }
                const auto stats = run_roundtrip(fx, lost, reps, mt_cfg, pfn);
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Direct);
            }
            {
                std::vector<uint8_t> lost(K, 0u);
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    lost[i * 15u] = 1u;
                    reps.push_back(i * 3u);
                }
                const auto stats = run_roundtrip(fx, lost, reps, mt_cfg, pfn);
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeA_Residual);
            }

            // Regime B (50% loss, 2 dense blocks)
            {
                std::vector<uint8_t> lost(K, 0u);
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < 128u; ++i) {
                    lost[i * 2u] = 1u;
                    reps.push_back(i < 64u ? i : (T + i - 64u));
                }
                const auto stats = run_roundtrip(fx, lost, reps, mt_cfg, pfn);
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            }

            // Hybrid B+C with k_s = 48 (parallel subproduct-tree payload merge!)
            {
                std::vector<uint8_t> lost(K, 0u);
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < 96u; ++i) {
                    lost[i * 2u + 1u] = 1u;
                }
                for (uint32_t i = 0u; i < 48u; ++i) {
                    reps.push_back(i);  // block 1 dense
                }
                for (uint32_t j = 0u; j < 48u; ++j) {
                    const uint32_t blk = 300u + j * 11u;
                    reps.push_back(blk * T + ((j * 5u) & (T - 1u)) - T);
                }
                const auto stats = run_roundtrip(fx, lost, reps, mt_cfg, pfn);
                REQUIRE(stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
                REQUIRE(stats.sparse_repair_count == 48u);
            }
        }

        // (b) Small S = 1408 with 4 dense repair blocks (exercises multi-dense-block parallel path!)
        {
            const uint32_t K = 512u;
            const uint32_t T = 512u;
            const size_t S = 1408u;
            BlockFixture fx;
            fx.init(K, S, 0x88800000ull + nt);

            std::vector<uint8_t> lost(K, 0u);
            std::vector<uint32_t> reps;
            for (uint32_t i = 0u; i < 200u; ++i) {
                lost[i * 2u] = 1u;
                const uint32_t blk = i & 3u;  // 4 dense blocks (50 each)
                reps.push_back(blk * T + (i >> 2u) * 3u);
            }
            const auto stats = run_roundtrip(fx, lost, reps, mt_cfg, pfn);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(stats.dense_block_count == 4u);
        }

        // (c) Verify graceful fallback when caller only reserved 1-thread workspace but passed 8T!
        if (nt == 8u) {
            const uint32_t K = 128u;
            const uint32_t T = 128u;
            const size_t S = 4096u;
            BlockFixture fx;
            fx.init(K, S, 0x17B00001ull);

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            // 64 scattered repairs -> triggers Regime C subproduct merge!
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            Workspace dec_ws_1t(FountainDecoder::required_workspace_bytes(K, S, mt_cfg, 1u));
            FountainDecoder dec;
            REQUIRE(dec.reset(K, S, dec_ws_1t, mt_cfg) == Status::Ok);
            for (uint32_t i = 64u; i < K; ++i) {
                REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
            }
            std::vector<uint8_t> rbuf(max_w);
            for (uint32_t j = 0u; j < 64u; ++j) {
                const uint32_t ridx = (600u + j * 13u) * T + j - T;
                size_t wlen = 0u;
                emit_ws.reset();
                REQUIRE(enc.emit_repair(ridx, rbuf.data(), emit_ws, &wlen) == Status::Ok);
                REQUIRE(dec.add_packet(FountainEncoder::repair_packet_id(K, ridx),
                                       rbuf.data(), wlen) == Status::Ok);
            }
            std::vector<uint8_t> out(static_cast<size_t>(K) * S);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + i * S;
            REQUIRE(dec.decode(out_ptrs.data(), pfn) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }
    }
}

// ============================================================================
// Test 7: API Error Handling, Duplicate Rejection, Surplus Packets, Move,
//         Null Survivor Outputs, Repeated decode(), and Framing Header
// ============================================================================
void test_api_contracts_and_error_handling() {
    using namespace serval;
    std::printf("[Test 7] API contracts, duplicate rejection, surplus packets & framing...\n");

    // 7a. Packet framing header round-trip + #102 Test Gap #4 (LE bytes, short span, make() checks)
    {
        FountainPacketHeader h{};
        REQUIRE(FountainPacketHeader::make(0x12345678u, 0x00010203u, 1000u, 1408u, h));
        uint8_t raw[FountainPacketHeader::kEncodedBytes]{};
        h.serialize(raw);
        // Exact little-endian wire layout verification
        const uint8_t expected_le[16] = {
            0x78u, 0x56u, 0x34u, 0x12u,
            0x03u, 0x02u, 0x01u, 0x00u,
            0xE8u, 0x03u, 0x00u, 0x00u,
            0x80u, 0x05u, 0x00u, 0x00u,
        };
        REQUIRE(std::memcmp(raw, expected_le, 16u) == 0);
        const auto h2 = FountainPacketHeader::deserialize(raw);
        REQUIRE(h2.block_id == h.block_id);
        REQUIRE(h2.packet_id == h.packet_id);
        REQUIRE(h2.k == h.k);
        REQUIRE(h2.payload_bytes == h.payload_bytes);

        FountainPacketHeader h3{};
        REQUIRE(FountainPacketHeader::deserialize(ConstByteSpan{raw, 16u}, h3));
        REQUIRE(h3.block_id == 0x12345678u && h3.packet_id == 0x00010203u &&
                h3.k == 1000u && h3.payload_bytes == 1408u);
        REQUIRE(!FountainPacketHeader::deserialize(ConstByteSpan{raw, 15u}, h3));
        REQUIRE(h3.block_id == 0x12345678u && h3.packet_id == 0x00010203u &&
                h3.k == 1000u && h3.payload_bytes == 1408u);
        REQUIRE(!FountainPacketHeader::deserialize(ConstByteSpan{}, h3));
        REQUIRE(h3.block_id == 0x12345678u && h3.packet_id == 0x00010203u &&
                h3.k == 1000u && h3.payload_bytes == 1408u);

        // Invalid make() inputs + domain boundary checks
        REQUIRE(!FountainPacketHeader::make(0u, 0u, 0u, 16u, h3));
        REQUIRE(!FountainPacketHeader::make(0u, 0u, 16u, 0u, h3));
        REQUIRE(!FountainPacketHeader::make(0u, 0u, kMaxDomainSize, 16u, h3));
        if constexpr (sizeof(size_t) > 4u) {
            REQUIRE(!FountainPacketHeader::make(0u, 0u, 16u, size_t{1u} << 32u, h3));
        }
        // Full 2^32 horizon domain boundary checks:
        //   - Shortened K = 3 (T = 4): max_repair_count = 2^32 - 4, last valid packet_id = 0xFFFFFFFE (coord 0xFFFFFFFF).
        //   - Power-of-two K = 256 (T = 256): packet_id = 0xFFFFFFFF (coord 0xFFFFFFFF) IS valid!
        const uint32_t last_valid_pid_k3 = 0xFFFFFFFEu;
        REQUIRE(FountainPacketHeader::make(1u, last_valid_pid_k3, 3u, 16u, h3));
        REQUIRE(!FountainPacketHeader::make(1u, 0xFFFFFFFFu, 3u, 16u, h3));
        REQUIRE(FountainPacketHeader::make(1u, 0xFFFFFFFFu, 256u, 16u, h3));
        REQUIRE(FountainEncoder::kMaxRepairableK == FountainEncoder::kMaxK);
        REQUIRE(FountainEncoder::max_repair_count(1u) == 0xFFFFFFFFu);
        REQUIRE(FountainEncoder::max_repair_count(FountainEncoder::kMaxK) ==
                static_cast<uint32_t>(FountainEncoder::kMaxCoordCount - kMaxDomainSize));
        REQUIRE(FountainEncoder::max_repair_count(FountainEncoder::kMaxK + 1u) == 0u);
        REQUIRE(FountainEncoder::repair_packet_id(1u, 0xFFFFFFFEu) == 0xFFFFFFFFu);
        REQUIRE(FountainEncoder::repair_coord(1u, 0xFFFFFFFEu) == 0xFFFFFFFFu);
        REQUIRE(FountainEncoder::repair_packet_id(1u, 0xFFFFFFFFu) == 0u);
        REQUIRE(FountainEncoder::repair_coord(1u, 0xFFFFFFFFu) == 0u);
        REQUIRE(FountainEncoder::packet_id_to_coord64(3u, 0xFFFFFFFEu) == 0xFFFFFFFFull);
        REQUIRE(FountainEncoder::packet_id_to_coord64(3u, 0xFFFFFFFFu) ==
                FountainEncoder::kInvalidCoord);
        REQUIRE(FountainEncoder::is_valid_packet_id(256u, 0xFFFFFFFFu));
        REQUIRE(!FountainEncoder::is_valid_packet_id(3u, 0xFFFFFFFFu));
    }

    // 7b. Invalid reset & workspace too small
    {
        Workspace small_ws(64u);
        FountainDecoder dec;
        REQUIRE(dec.reset(0u, 100u, small_ws) == Status::InvalidArgument);
        REQUIRE(dec.reset(16u, 0u, small_ws) == Status::InvalidArgument);
        REQUIRE(dec.reset(FountainDecoder::kMaxK + 1u, 16u, small_ws) == Status::InvalidArgument);
        REQUIRE(dec.reset(16u, 100u, small_ws) == Status::WorkspaceTooSmall);
        REQUIRE(!dec.initialized());
        REQUIRE(!dec.can_decode());
        REQUIRE(FountainDecoder::required_workspace_bytes(0u, 16u) == 0u);
        REQUIRE(FountainDecoder::required_workspace_bytes(16u, 0u) == 0u);

        // #52 P0 #1 regression: unrepresentable rounded parallel_min_slab_bytes == SIZE_MAX
        // must be rejected cleanly without dividing by zero!
        FountainConfig bad_cfg{};
        bad_cfg.parallel_min_slab_bytes = ~size_t{0u};
        REQUIRE(FountainDecoder::required_workspace_bytes(16u, 100u, bad_cfg) == 0u);
        REQUIRE(dec.reset(16u, 100u, small_ws, bad_cfg) == Status::InvalidArgument);

        // #74 P1 #1 regression: 64-bit size_t overflow in tier_merge_bytes / scratch sizing
        // must return 0u (never wrap or collapse via std::max)!
        if constexpr (sizeof(size_t) == 8u) {
            const size_t huge_s = size_t{1u} << 58u;
            REQUIRE(FountainDecoder::required_workspace_bytes(9u, huge_s, {}, 1u) == 0u);
            REQUIRE(FountainDecoder::required_workspace_bytes(9u, huge_s, {}, 128u) == 0u);
            REQUIRE(dec.reset(9u, huge_s, small_ws) == Status::InvalidSize);
        }
    }

    // 7c. Duplicate rejection, invalid wire size, capacity exceeded, surplus packets,
    //     late source packet lowering tier, null out_src_ptrs[survivor], move, repeat decode!
    {
        const uint32_t K = 16u;
        const size_t S = 13u;  // odd S -> align_up(13, 4) = 16
        BlockFixture fx;
        fx.init(K, S, 0xE7707u);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        REQUIRE(max_w == 16u);

        std::vector<uint8_t> r_t1(max_w), r_t2(max_w), r_t3(max_w);
        size_t l_t1 = 0u, l_t2 = 0u, l_t3 = 0u;
        emit_ws.reset();
        REQUIRE(enc.emit_repair(0u, r_t1.data(), emit_ws, &l_t1) == Status::Ok);       // coord 16 (T1)
        emit_ws.reset();
        REQUIRE(enc.emit_repair(240u, r_t2.data(), emit_ws, &l_t2) == Status::Ok);     // coord 256 (T2)
        emit_ws.reset();
        REQUIRE(enc.emit_repair(70000u, r_t3.data(), emit_ws, &l_t3) == Status::Ok);   // coord 70016 (T3)
        REQUIRE(l_t1 == 13u);
        REQUIRE(l_t2 == 16u);
        REQUIRE(l_t3 == 16u);

        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
        REQUIRE(dec.initialized());
        REQUIRE(!dec.can_decode());

        // Null pointer & bad size checks
        REQUIRE(dec.add_packet(0u, nullptr, S) == Status::InvalidArgument);
        REQUIRE(dec.add_packet(0u, fx.src_ptrs[0], S - 1u) == Status::InvalidSize);
        REQUIRE(dec.add_packet(0u, fx.src_ptrs[0], S + 1u) == Status::InvalidSize);
        // Tier 2 & Tier 3 repairs truncated to S = 13 MUST be rejected!
        REQUIRE(dec.add_packet(FountainEncoder::repair_packet_id(K, 240u),
                               r_t2.data(), S) == Status::InvalidSize);
        REQUIRE(dec.add_packet(FountainEncoder::repair_packet_id(K, 70000u),
                               r_t3.data(), S) == Status::InvalidSize);
        // Full 2^32 horizon boundary checks on add_packet:
        //   - Shortened K = 3 (T = 4): last_pid = 0xFFFFFFFE (coord 0xFFFFFFFF) accepted + dup rejected;
        //     0xFFFFFFFF (coord 2^32) MUST return CapacityExceeded!
        //   - Shortened K = 1000 (T = 1024): 0xFFFFFFE7 accepted; 0xFFFFFFE8 & 0xFFFFFFFF -> CapacityExceeded!
        //   - Power-of-two K = 16 (T = 16): packet_id = 0xFFFFFFFF (coord 0xFFFFFFFF) accepted + dup rejected!
        {
            const uint8_t dummy_rep[8]{};
            Workspace wlast(FountainDecoder::required_workspace_bytes(3u, 5u));
            FountainDecoder dlast;
            REQUIRE(dlast.reset(3u, 5u, wlast) == Status::Ok);
            REQUIRE(dlast.add_packet(0xFFFFFFFEu, dummy_rep, 8u) == Status::Ok);
            REQUIRE(dlast.add_packet(0xFFFFFFFEu, dummy_rep, 8u) == Status::DuplicatePacket);
            REQUIRE(dlast.add_packet(0xFFFFFFFFu, dummy_rep, 8u) == Status::CapacityExceeded);

            Workspace w1000(FountainDecoder::required_workspace_bytes(1000u, 5u));
            FountainDecoder d1000;
            REQUIRE(d1000.reset(1000u, 5u, w1000) == Status::Ok);
            REQUIRE(d1000.add_packet(0xFFFFFFE7u, dummy_rep, 8u) == Status::Ok);
            REQUIRE(d1000.add_packet(0xFFFFFFE8u, dummy_rep, 8u) == Status::CapacityExceeded);
            REQUIRE(d1000.add_packet(0xFFFFFFFFu, dummy_rep, 8u) == Status::CapacityExceeded);

            Workspace w16(FountainDecoder::required_workspace_bytes(16u, 5u));
            FountainDecoder d16;
            REQUIRE(d16.reset(16u, 5u, w16) == Status::Ok);
            REQUIRE(d16.add_packet(0xFFFFFFFFu, dummy_rep, 8u) == Status::Ok);
            REQUIRE(d16.add_packet(0xFFFFFFFFu, dummy_rep, 8u) == Status::DuplicatePacket);

            // Exact K = 255 (T = 256): last valid packet_id is 0xFFFFFFFE (coord 0xFFFFFFFF);
            // 0xFFFFFFFF maps to coord 2^32 and MUST be rejected cleanly.
            REQUIRE(FountainEncoder::is_valid_packet_id(255u, 0xFFFFFFFEu));
            REQUIRE(FountainEncoder::packet_id_to_coord64(255u, 0xFFFFFFFEu) == 0xFFFFFFFFull);
            REQUIRE(!FountainEncoder::is_valid_packet_id(255u, 0xFFFFFFFFu));
            REQUIRE(FountainEncoder::packet_id_to_coord64(255u, 0xFFFFFFFFu) ==
                    FountainEncoder::kInvalidCoord);
            Workspace w255(FountainDecoder::required_workspace_bytes(255u, 5u));
            FountainDecoder d255;
            REQUIRE(d255.reset(255u, 5u, w255) == Status::Ok);
            REQUIRE(d255.add_packet(0xFFFFFFFEu, dummy_rep, 8u) == Status::Ok);
            REQUIRE(d255.add_packet(0xFFFFFFFEu, dummy_rep, 8u) == Status::DuplicatePacket);
            REQUIRE(d255.add_packet(0xFFFFFFFFu, dummy_rep, 8u) == Status::CapacityExceeded);

            // Exact kMaxK (2^24 - 1, T = 2^24) coordinate-helper boundary assertions.
            constexpr uint32_t kMaxK = FountainEncoder::kMaxK;
            REQUIRE(FountainEncoder::max_repair_count(kMaxK) == 0xFF000000u);
            REQUIRE(FountainEncoder::is_valid_packet_id(kMaxK, 0xFFFFFFFEu));
            REQUIRE(FountainEncoder::packet_id_to_coord64(kMaxK, 0xFFFFFFFEu) == 0xFFFFFFFFull);
            REQUIRE(!FountainEncoder::is_valid_packet_id(kMaxK, 0xFFFFFFFFu));
            REQUIRE(FountainEncoder::packet_id_to_coord64(kMaxK, 0xFFFFFFFFu) ==
                    FountainEncoder::kInvalidCoord);
        }

        // Add 14 source packets (indices 2..15), plus duplicate check
        for (uint32_t i = 2u; i < K; ++i) {
            REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
        }
        REQUIRE(dec.add_packet(2u, fx.src_ptrs[2], S) == Status::DuplicatePacket);
        REQUIRE(dec.received_source_count() == 14u);
        REQUIRE(dec.missing_source_count() == 2u);
        REQUIRE(!dec.can_decode());

        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + i * S;
        REQUIRE(dec.decode(out_ptrs.data()) == Status::NeedMorePackets);

        // Add Tier 3 repair (70000) and Tier 1 repair (0) -> now 16 packets total!
        const uint32_t pid_t3 = FountainEncoder::repair_packet_id(K, 70000u);
        const uint32_t pid_t1 = FountainEncoder::repair_packet_id(K, 0u);
        const uint32_t pid_t2 = FountainEncoder::repair_packet_id(K, 240u);
        REQUIRE(dec.add_packet(pid_t3, r_t3.data(), l_t3) == Status::Ok);
        REQUIRE(dec.add_packet(pid_t3, r_t3.data(), l_t3) == Status::DuplicatePacket);
        REQUIRE(dec.add_packet(pid_t1, r_t1.data(), l_t1) == Status::Ok);
        REQUIRE(dec.add_packet(pid_t1, r_t1.data(), l_t1) == Status::DuplicatePacket);
        REQUIRE(dec.can_decode());

        // Surplus lower-coord Tier 2 repair (coord 256 < 70016) after can_decode() is accepted
        // into an idle repair slot so decode() automatically downgrades from Tier 3 to Tier 2!
        REQUIRE(dec.add_packet(pid_t2, r_t2.data(), l_t2) == Status::Ok);
        // Surplus higher-coord repair (coord > 70016) after can_decode() is ignored in O(1).
        const uint32_t pid_t3_hi = FountainEncoder::repair_packet_id(K, 80000u);
        REQUIRE(dec.add_packet(pid_t3_hi, r_t3.data(), l_t3) == Status::Ok);

        // Move constructor & move assignment preserve state cleanly!
        FountainDecoder dec2(std::move(dec));
        REQUIRE(!dec.initialized());
        REQUIRE(dec2.initialized());
        REQUIRE(dec2.can_decode());
        FountainDecoder dec3;
        dec3 = std::move(dec2);
        REQUIRE(!dec2.initialized());
        REQUIRE(dec3.can_decode());

        // Passing nullptr for a lost source output MUST fail; nullptr for surviving sources is OK!
        std::vector<uint8_t*> partial_ptrs(K, nullptr);
        partial_ptrs[0] = out_ptrs[0];
        // partial_ptrs[1] is nullptr even though source 1 is lost -> InvalidArgument!
        REQUIRE(dec3.decode(partial_ptrs.data()) == Status::InvalidArgument);

        partial_ptrs[1] = out_ptrs[1];
        REQUIRE(dec3.decode(partial_ptrs.data()) == Status::Ok);
        REQUIRE(std::memcmp(out_ptrs[0], fx.src_ptrs[0], S) == 0);
        REQUIRE(std::memcmp(out_ptrs[1], fx.src_ptrs[1], S) == 0);
        // Automatically selected lowest-coord repairs {16, 256} -> Tier 2 (downgraded from Tier 3)!
        REQUIRE(dec3.active_tier() == Tier::Tier16);

        // Now add late source packet 1 -> e_0 drops to 1, and lowest-coord repair (pid_t1, Tier 1!)
        // is automatically selected, lowering decode tier from Tier 3 down to Tier 1!!
        REQUIRE(dec3.add_packet(1u, fx.src_ptrs[1], S) == Status::Ok);
        std::memset(out.data(), 0xEE, out.size());
        REQUIRE(dec3.decode(out_ptrs.data()) == Status::Ok);
        REQUIRE(dec3.active_tier() == Tier::Tier8);
        REQUIRE(dec3.last_stats().lost_source_count == 1u);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }

        // Calling decode() a second time is idempotent!
        std::memset(out.data(), 0x11, out.size());
        REQUIRE(dec3.decode(out_ptrs.data()) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }

        // #74 P1 #2 regression: failed reset() MUST be transactional and preserve live decoder!
        {
            Workspace tiny_ws(64u);
            FountainConfig bad_cfg{};
            bad_cfg.parallel_min_slab_bytes = ~size_t{0u};
            const uint32_t prev_k = dec3.source_count();
            const uint32_t prev_src = dec3.received_source_count();
            const uint32_t prev_rep = dec3.received_repair_count();
            const size_t prev_slab = dec3.config().parallel_min_slab_bytes;

            REQUIRE(dec3.reset(0u, S, tiny_ws) == Status::InvalidArgument);
            REQUIRE(dec3.reset(K, S, tiny_ws, bad_cfg) == Status::InvalidArgument);
            REQUIRE(dec3.reset(K, S, tiny_ws) == Status::WorkspaceTooSmall);

            REQUIRE(dec3.initialized());
            REQUIRE(dec3.can_decode());
            REQUIRE(dec3.source_count() == prev_k);
            REQUIRE(dec3.received_source_count() == prev_src);
            REQUIRE(dec3.received_repair_count() == prev_rep);
            REQUIRE(dec3.config().parallel_min_slab_bytes == prev_slab);
            std::memset(out.data(), 0x22, out.size());
            REQUIRE(dec3.decode(out_ptrs.data()) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }

        // #74 P2 QoI: out-of-order surplus repair lowering tier (Tier 3 arrives before Tier 1)!
        {
            Workspace ooo_ws(FountainDecoder::required_workspace_bytes(K, S));
            FountainDecoder ooo_dec;
            REQUIRE(ooo_dec.reset(K, S, ooo_ws) == Status::Ok);
            for (uint32_t i = 1u; i < K; ++i) {
                REQUIRE(ooo_dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
            }
            // Tier 3 repair arrives first -> satisfies can_decode() at Tier 3.
            REQUIRE(ooo_dec.add_packet(pid_t3, r_t3.data(), l_t3) == Status::Ok);
            REQUIRE(ooo_dec.can_decode());
            // Lower-coord Tier 1 surplus repair arrives after can_decode() -> accepted into idle slot!
            REQUIRE(ooo_dec.add_packet(pid_t1, r_t1.data(), l_t1) == Status::Ok);
            REQUIRE(ooo_dec.add_packet(pid_t1, r_t1.data(), l_t1) == Status::DuplicatePacket);
            std::memset(out.data(), 0x44, out.size());
            REQUIRE(ooo_dec.decode(out_ptrs.data()) == Status::Ok);
            REQUIRE(ooo_dec.active_tier() == Tier::Tier8);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }

        // #102 P1 #3: Full-eviction out-of-order surplus repair tier downgrade when
        // received_repair_count_ == K (e_0 == K, K Tier-3 repairs arrive BEFORE K Tier-1 repairs)!
        {
            const uint32_t K4 = 4u;
            const size_t S4 = 13u;
            BlockFixture fx4;
            fx4.init(K4, S4, 0xE71C7000ull);
            Workspace ews4(FountainEncoder::required_workspace_bytes(K4, S4));
            Workspace sws4(FountainEncoder::required_emit_scratch_bytes(K4, S4));
            FountainEncoder enc4;
            REQUIRE(enc4.reset(K4, S4, ews4) == Status::Ok);
            REQUIRE(enc4.encode_block(fx4.src_ptrs.data()) == Status::Ok);

            Workspace dws4(FountainDecoder::required_workspace_bytes(K4, S4));
            FountainDecoder dec4;
            REQUIRE(dec4.reset(K4, S4, dws4) == Status::Ok);

            // Feed 4 Tier-3 repairs first -> fills all K4 = 4 repair slots!
            std::vector<uint8_t> rbuf(FountainEncoder::max_repair_wire_bytes(S4));
            for (uint32_t i = 0u; i < K4; ++i) {
                const uint32_t ridx = 70000u + i;
                size_t wlen = 0u;
                sws4.reset();
                REQUIRE(enc4.emit_repair(ridx, rbuf.data(), sws4, &wlen) == Status::Ok);
                REQUIRE(dec4.add_packet(FountainEncoder::repair_packet_id(K4, ridx),
                                        rbuf.data(), wlen) == Status::Ok);
            }
            REQUIRE(dec4.received_repair_count() == K4);
            REQUIRE(dec4.can_decode());

            // Now feed 4 Tier-1 repairs -> each evicts a Tier-3 repair via Knuth Alg R!
            for (uint32_t i = 0u; i < K4; ++i) {
                size_t wlen = 0u;
                sws4.reset();
                REQUIRE(enc4.emit_repair(i, rbuf.data(), sws4, &wlen) == Status::Ok);
                const uint32_t pid = FountainEncoder::repair_packet_id(K4, i);
                REQUIRE(dec4.add_packet(pid, rbuf.data(), wlen) == Status::Ok);
                REQUIRE(dec4.add_packet(pid, rbuf.data(), wlen) == Status::DuplicatePacket);
            }
            REQUIRE(dec4.received_repair_count() == K4);

            std::vector<uint8_t> out4(K4 * S4, 0xCCu);
            std::vector<uint8_t*> out4_ptrs(K4);
            for (uint32_t i = 0u; i < K4; ++i) out4_ptrs[i] = out4.data() + i * S4;
            REQUIRE(dec4.decode(out4_ptrs.data()) == Status::Ok);
            // All 4 Tier-3 repairs were evicted -> decoded purely in Tier 1 (GF(2^8))!
            REQUIRE(dec4.active_tier() == Tier::Tier8);
            for (uint32_t i = 0u; i < K4; ++i) {
                REQUIRE(std::memcmp(out4_ptrs[i], fx4.src_ptrs[i], S4) == 0);
            }

            // Knuth Algorithm R cyclic backward-shift wraparound regression (K = 4, hash_cap = 16,
            // mask = 15): all IDs {71, 46, 30, 22, 16} AND Tier-3 ID 70013 hash to bucket 15!
            // Inserting 4 keys fills buckets {15, 0, 1, 2}; evicting bucket 15 forces wraparound
            // backward-shift across the 15 -> 0 boundary!
            {
                const uint32_t wrap_ids[4] = {71u, 46u, 30u, 22u};
                dws4.reset();
                FountainDecoder wdec;
                REQUIRE(wdec.reset(K4, S4, dws4) == Status::Ok);
                for (uint32_t pid : wrap_ids) {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(pid - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(pid, rbuf.data(), wlen) == Status::Ok);
                }
                // Insert 16 (also bucket 15): evicts 71 from bucket 15 -> cyclic wraparound!
                {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(16u - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(16u, rbuf.data(), wlen) == Status::Ok);
                }
                // Every retained key {46, 30, 22, 16} MUST still report DuplicatePacket!
                for (uint32_t pid : {46u, 30u, 22u, 16u}) {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(pid - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(pid, rbuf.data(), wlen) == Status::DuplicatePacket);
                }
                // Replaying evicted key 71 returns Ok (ignored surplus, coord 71 > max_rep_coord 46).
                {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(71u - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(71u, rbuf.data(), wlen) == Status::Ok);
                    REQUIRE(wdec.received_repair_count() == K4);
                }
                std::memset(out4.data(), 0xDD, out4.size());
                REQUIRE(wdec.decode(out4_ptrs.data()) == Status::Ok);
                REQUIRE(wdec.active_tier() == Tier::Tier8);
                for (uint32_t i = 0u; i < K4; ++i) {
                    REQUIRE(std::memcmp(out4_ptrs[i], fx4.src_ptrs[i], S4) == 0);
                }

                // Same bucket-15 wraparound with replacement ID 5 (home bucket 14 != 15!):
                // bucket 15 is NOT refilled by inserting 5, proving Alg R genuinely shifted 46
                // backward across the 15 -> 0 wrap boundary so {46, 30, 22} remain reachable!
                {
                    dws4.reset();
                    REQUIRE(wdec.reset(K4, S4, dws4) == Status::Ok);
                    for (uint32_t pid : wrap_ids) {
                        size_t wlen = 0u;
                        sws4.reset();
                        REQUIRE(enc4.emit_repair(pid - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                        REQUIRE(wdec.add_packet(pid, rbuf.data(), wlen) == Status::Ok);
                    }
                    {
                        size_t wlen = 0u;
                        sws4.reset();
                        REQUIRE(enc4.emit_repair(5u - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                        REQUIRE(wdec.add_packet(5u, rbuf.data(), wlen) == Status::Ok);
                    }
                    for (uint32_t pid : {46u, 30u, 22u, 5u}) {
                        size_t wlen = 0u;
                        sws4.reset();
                        REQUIRE(enc4.emit_repair(pid - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                        REQUIRE(wdec.add_packet(pid, rbuf.data(), wlen) == Status::DuplicatePacket);
                    }
                    std::memset(out4.data(), 0xCC, out4.size());
                    REQUIRE(wdec.decode(out4_ptrs.data()) == Status::Ok);
                    for (uint32_t i = 0u; i < K4; ++i) {
                        REQUIRE(std::memcmp(out4_ptrs[i], fx4.src_ptrs[i], S4) == 0);
                    }
                }

                // Same bucket-15 wraparound with Tier-3 max key 70013: verify active_tier()
                // drops immediately to Tier8 BEFORE decode() is called!
                const uint32_t wrap_t3[4] = {70013u, 46u, 30u, 22u};
                dws4.reset();
                REQUIRE(wdec.reset(K4, S4, dws4) == Status::Ok);
                for (uint32_t pid : wrap_t3) {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(pid - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(pid, rbuf.data(), wlen) == Status::Ok);
                }
                REQUIRE(wdec.active_tier() == Tier::Tier32);
                {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(16u - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(16u, rbuf.data(), wlen) == Status::Ok);
                }
                // Immediate pre-decode tier refresh on eviction!
                REQUIRE(wdec.active_tier() == Tier::Tier8);
                for (uint32_t pid : {46u, 30u, 22u, 16u}) {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(pid - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(pid, rbuf.data(), wlen) == Status::DuplicatePacket);
                }
                {
                    size_t wlen = 0u;
                    sws4.reset();
                    REQUIRE(enc4.emit_repair(70013u - K4, rbuf.data(), sws4, &wlen) == Status::Ok);
                    REQUIRE(wdec.add_packet(70013u, rbuf.data(), wlen) == Status::Ok);
                    REQUIRE(wdec.active_tier() == Tier::Tier8);
                }
                std::memset(out4.data(), 0xEE, out4.size());
                REQUIRE(wdec.decode(out4_ptrs.data()) == Status::Ok);
                REQUIRE(wdec.active_tier() == Tier::Tier8);
                for (uint32_t i = 0u; i < K4; ++i) {
                    REQUIRE(std::memcmp(out4_ptrs[i], fx4.src_ptrs[i], S4) == 0);
                }
            }
        }

        // Shared Workspace (encoder + decoder in same Workspace) & decode_block(packet_lens=nullptr)!
        {
            const size_t total_ws = FountainEncoder::required_workspace_bytes(K, S) +
                                    FountainDecoder::required_workspace_bytes(K, S) + 4096u;
            Workspace shared_ws(total_ws);
            FountainEncoder sh_enc;
            REQUIRE(sh_enc.reset(K, S, shared_ws) == Status::Ok);
            REQUIRE(sh_enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            std::vector<uint32_t> pids;
            std::vector<const uint8_t*> pptrs;
            for (uint32_t i = 3u; i < K; ++i) {
                pids.push_back(i);
                pptrs.push_back(fx.src_ptrs[i]);
            }
            // Mix Tier 1, Tier 2, Tier 3 repairs with packet_lens == nullptr!
            pids.push_back(pid_t1);
            pptrs.push_back(r_t1.data());
            pids.push_back(pid_t2);
            pptrs.push_back(r_t2.data());
            pids.push_back(pid_t3);
            pptrs.push_back(r_t3.data());

            std::memset(out.data(), 0x77, out.size());
            FountainDecoder sh_dec;
            REQUIRE(sh_dec.decode_block(K, S, pids.data(), pptrs.data(), nullptr,
                                        static_cast<uint32_t>(pids.size()),
                                        out_ptrs.data(), shared_ws) == Status::Ok);
            REQUIRE(sh_dec.active_tier() == Tier::Tier32);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }

        // Reusing decoder across consecutive blocks after ws.reset() (0 heap allocs)!
        const uint64_t allocs0 = shared_ws.heap_allocations();
        shared_ws.reset();
        REQUIRE(sh_dec.decode_block(K, S, pids.data(), pptrs.data(), nullptr,
                                    static_cast<uint32_t>(pids.size()),
                                    out_ptrs.data(), shared_ws) == Status::Ok);
        REQUIRE(shared_ws.heap_allocations() == allocs0);

        // #49 Fix #2 regression: source & Tier-1 repair passed with len == align_up(S, 4)
        // and non-zero 0xFF slack in [S, align_up(S, 4)) MUST ignore slack and escalate cleanly!
        {
            std::vector<uint8_t> poisoned_src(max_w, 0xFFu);
            std::vector<uint8_t> poisoned_t1(max_w, 0xFFu);
            std::memcpy(poisoned_t1.data(), r_t1.data(), S);

            shared_ws.reset();
            FountainDecoder slack_dec;
            REQUIRE(slack_dec.reset(K, S, shared_ws) == Status::Ok);
            for (uint32_t i = 3u; i < K; ++i) {
                std::memset(poisoned_src.data(), 0xFF, max_w);
                std::memcpy(poisoned_src.data(), fx.src_ptrs[i], S);
                REQUIRE(slack_dec.add_packet(i, poisoned_src.data(), max_w) == Status::Ok);
            }
            REQUIRE(slack_dec.add_packet(pid_t1, poisoned_t1.data(), max_w) == Status::Ok);
            REQUIRE(slack_dec.add_packet(pid_t2, r_t2.data(), l_t2) == Status::Ok);
            REQUIRE(slack_dec.add_packet(pid_t3, r_t3.data(), l_t3) == Status::Ok);
            std::memset(out.data(), 0x33, out.size());
            REQUIRE(slack_dec.decode(out_ptrs.data()) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }

            // #52 P0 #3 exact vector: K=2, S=1, zero sources, coords 2 (Tier 1) & 256 (Tier 2)
            // with 1 non-zero slack byte in padded Tier-1 repair -> MUST decode to exact {0, 0}!
            Workspace ws2(FountainDecoder::required_workspace_bytes(2u, 1u));
            FountainDecoder d2;
            REQUIRE(d2.reset(2u, 1u, ws2) == Status::Ok);
            const uint8_t rep_c2[4] = {0x00u, 0x01u, 0x00u, 0x00u};    // coord 2 (Tier 1), non-zero slack!
            const uint8_t rep_c256[4] = {0x00u, 0x00u, 0x00u, 0x00u};  // coord 256 (Tier 2)
            REQUIRE(d2.add_packet(2u, rep_c2, 4u) == Status::Ok);      // repair_idx 0 -> coord 2
            REQUIRE(d2.add_packet(256u, rep_c256, 4u) == Status::Ok);  // repair_idx 254 -> coord 256
            uint8_t z0 = 0xAAu, z1 = 0xBBu;
            uint8_t* zptrs[2] = {&z0, &z1};
            REQUIRE(d2.decode(zptrs) == Status::Ok);
            REQUIRE(z0 == 0x00u && z1 == 0x00u);
        }
        }
    }
}

// ============================================================================
// Test 8: Exp 4 / Exp 6 Thresholds Wiring & Zen-5 Anti-Alias Row Strides
// ============================================================================
void test_empirical_thresholds_and_anti_alias_strides() {
    using namespace serval;
    std::printf("[Test 8] Exp 4/6 empirical thresholds & Zen-5 alias-free row strides...\n");

    // Zen-5 1KB set-conflict-free row stride verification
    REQUIRE(fountain_plane_row_stride(4096u) == 1088u);    // L=1024 -> +64B anti-alias!
    REQUIRE(fountain_plane_row_stride(65536u) == 16448u);  // L=16384 -> +64B anti-alias!
    REQUIRE(fountain_plane_row_stride(1408u) == 384u);     // L=352 -> 384 (not 1KB multiple)

    // Large S = 65536 B roundtrip on anti-alias stride (16448 B) with ThreadPool + max_parallel_threads!
    {
        const uint32_t K = 64u;
        const size_t S = 65536u;
        BlockFixture fx;
        fx.init(K, S, 0x65536000ull);
        ThreadPool pool(4u);

        std::vector<uint8_t> lost(K, 0u);
        std::vector<uint32_t> reps;
        for (uint32_t i = 0u; i < 20u; ++i) {
            lost[i * 3u] = 1u;
            reps.push_back(i);
        }

        // Default auto config + ThreadPool (S=65536 exercises 16448B anti-alias stride)
        const auto s_auto = run_roundtrip(fx, lost, reps, {}, pool.parallel_for_fn());
        REQUIRE(s_auto.regime == FountainDecodeRegime::RegimeA_Residual);

        // Explicit max_parallel_threads cap: observe dispatched chunk count <= 2!
        ObservingParallelFor obs_cap;
        obs_cap.pool = &pool;
        obs_cap.advertised_threads = 64u;
        FountainConfig cfg_cap{};
        cfg_cap.max_parallel_threads = 2u;
        cfg_cap.residual_fastpath_max_erasures = 0u;
        const auto s_cap = run_roundtrip(fx, lost, reps, cfg_cap, obs_cap.fn());
        REQUIRE(s_cap.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(obs_cap.calls.load() > 0u);
        REQUIRE(obs_cap.max_count.load() <= 2u);
    }

    // Exp 6 payload-footprint CCD cap regression: K=512, S=16384 (8 MiB < 16 MiB 2-CCD cliff)
    // with 64-thread pool MUST cap Compact Pure-B dispatches at <= 8 (1 CCD), NOT 32!
    {
        const uint32_t K = 512u;
        const size_t S = 16384u;
        BlockFixture fx;
        fx.init(K, S, 0xE6083886ull);
        ThreadPool pool(4u);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        const uint32_t e0 = 100u;
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        std::vector<uint8_t> reps_buf(static_cast<size_t>(e0) * max_w);
        std::vector<uint8_t*> rep_ptrs(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            rep_ptrs[i] = reps_buf.data() + static_cast<size_t>(i) * max_w;
        }
        emit_ws.reset();
        REQUIRE(enc.emit_repair_batch(0u, e0, rep_ptrs.data(), emit_ws) == Status::Ok);

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;

        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 64u));
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, dec_ws, cfg) == Status::Ok);
        for (uint32_t i = e0; i < K; ++i) {
            REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, i);
            REQUIRE(dec.add_packet(pid, rep_ptrs[i], FountainEncoder::packet_wire_bytes(S, K, pid)) ==
                    Status::Ok);
        }

        ObservingParallelFor obs_ccd;
        obs_ccd.pool = &pool;
        obs_ccd.advertised_threads = 64u;
        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0xCCu);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

        REQUIRE(dec.decode(out_ptrs.data(), obs_ccd.fn()) == Status::Ok);
        REQUIRE(dec.last_stats().regime == FountainDecodeRegime::RegimeB_Dense);
        // Compact Pure-B (1 fused dispatch + 1 pack dispatch == 2), capped at <= 8 (1 CCD for 8 MiB)!
        REQUIRE(obs_ccd.calls.load() == 2u);
        REQUIRE(obs_ccd.max_count.load() <= 8u);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }

        // Exp 6 < 256 KiB -> 1T floor under default FountainConfig (K=512, S=256 = 128 KiB):
        // even though transform est_work > 256 KiB, resident payload < 256 KiB MUST stay 1T!
        {
            const uint32_t Ks = 512u;
            const size_t Ss = 256u;
            const uint32_t es = 100u;
            BlockFixture fxs;
            fxs.init(Ks, Ss, 0xE6128000ull);
            Workspace ews(FountainEncoder::required_workspace_bytes(Ks, Ss));
            Workspace sws(FountainEncoder::required_emit_scratch_bytes(Ks, Ss));
            FountainEncoder encs;
            REQUIRE(encs.reset(Ks, Ss, ews) == Status::Ok);
            REQUIRE(encs.encode_block(fxs.src_ptrs.data()) == Status::Ok);
            const size_t mw = FountainEncoder::max_repair_wire_bytes(Ss);
            std::vector<uint8_t> rb(static_cast<size_t>(es) * mw);
            std::vector<uint8_t*> rp(es);
            for (uint32_t i = 0u; i < es; ++i) rp[i] = rb.data() + static_cast<size_t>(i) * mw;
            sws.reset();
            REQUIRE(encs.emit_repair_batch(0u, es, rp.data(), sws) == Status::Ok);

            FountainConfig cfg_def{};
            cfg_def.direct_cauchy_max_erasures = 0u;
            cfg_def.residual_fastpath_max_erasures = 0u;
            cfg_def.dense_block_min_packets = 1u;
            Workspace dws(FountainDecoder::required_workspace_bytes(Ks, Ss, cfg_def, 64u));
            FountainDecoder decs;
            REQUIRE(decs.reset(Ks, Ss, dws, cfg_def) == Status::Ok);
            for (uint32_t i = es; i < Ks; ++i) {
                REQUIRE(decs.add_packet(i, fxs.src_ptrs[i], Ss) == Status::Ok);
            }
            for (uint32_t i = 0u; i < es; ++i) {
                const uint32_t pid = FountainEncoder::repair_packet_id(Ks, i);
                REQUIRE(decs.add_packet(pid, rp[i], FountainEncoder::packet_wire_bytes(Ss, Ks, pid)) ==
                        Status::Ok);
            }
            ObservingParallelFor obs_small;
            obs_small.pool = &pool;
            obs_small.advertised_threads = 64u;
            std::vector<uint8_t> outs(static_cast<size_t>(Ks) * Ss, 0xBBu);
            std::vector<uint8_t*> outsp(Ks);
            for (uint32_t i = 0u; i < Ks; ++i) outsp[i] = outs.data() + static_cast<size_t>(i) * Ss;
            REQUIRE(decs.decode(outsp.data(), obs_small.fn()) == Status::Ok);
            REQUIRE(obs_small.calls.load() == 0u);  // Stayed 1T (< 256 KiB payload floor)!
            for (uint32_t i = 0u; i < Ks; ++i) {
                REQUIRE(std::memcmp(outsp[i], fxs.src_ptrs[i], Ss) == 0);
            }
        }
    }

    // Verify Exp 4 auto thresholds at K = 1024 across ISAs (tau_direct=8, tau_residual=128/96)!
    {
        const uint32_t K = 1024u;
        const size_t S = 128u;
        BlockFixture fx;
        fx.init(K, S, 0xE4102400ull);

        for (IsaLevel isa : {IsaLevel::Scalar, IsaLevel::Neon, IsaLevel::Ssse3, IsaLevel::Avx128,
                             IsaLevel::Avx2, IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni}) {
            if (!isa_supported(isa)) continue;
            ScopedIsaOverride guard(isa);
            const uint32_t td = thresholds::mode1_tau_direct(K, S, isa);
            const uint32_t tr = thresholds::mode1_tau_residual(K, isa);

            // e_0 == td -> RegimeA_Direct
            {
                std::vector<uint8_t> lost(K, 0u);
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < td; ++i) {
                    lost[i] = 1u;
                    reps.push_back(i);
                }
                REQUIRE(run_roundtrip(fx, lost, reps).regime ==
                        FountainDecodeRegime::RegimeA_Direct);
            }
            // e_0 == tr -> RegimeA_Residual
            {
                std::vector<uint8_t> lost(K, 0u);
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < tr; ++i) {
                    lost[i] = 1u;
                    reps.push_back(i);
                }
                REQUIRE(run_roundtrip(fx, lost, reps).regime ==
                        FountainDecodeRegime::RegimeA_Residual);
            }
            // e_0 == tr + 1 -> RegimeB_Dense
            {
                std::vector<uint8_t> lost(K, 0u);
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < tr + 1u; ++i) {
                    lost[i] = 1u;
                    reps.push_back(i);
                }
                REQUIRE(run_roundtrip(fx, lost, reps).regime ==
                        FountainDecodeRegime::RegimeB_Dense);
            }
        }
    }
}

// ============================================================================
// Test 9: Full 2^32 Rateless Horizon (coord = 0xFFFFFFFF, packet_id > 3B)
//   Verifies full 32-dim GF(2^32) Cantor basis decoding up to coord = 4,294,967,295:
//     - K = 1 at exact packet_id = 0xFFFFFFFF (all 4 regimes + hash-table eviction)
//     - K = 256 (K == T): 100% scattered Regime C, complete final block ending at 0xFFFFFFFF,
//       2-block Regime B ending at 0xFFFFFFFF, duplicate/eviction of 0xFFFFFFFF, decode_block
//     - K = 1000 (shortened T = 1024): 99.9% scattered Regime C & Hybrid B+C to coord = 0xFFFFFFFF
//     - K = 262,144 @ 99% loss (e_0 = 259,523): 16 dense blocks + 8 sparse across >3B..0xFFFFFFFF
// ============================================================================
void test_full_2pow32_horizon() {
    using namespace serval;
    std::printf("[Test 9] Full 2^32 rateless horizon (coord up to 0xFFFFFFFF, K=1/256/1000/262144 @ 99%%)...\n");

    // 9a. Algebraic sanity at exact top coordinate 0xFFFFFFFF (top byte 0xFF != 0).
    {
        const uint32_t w_max = omega32(0xFFFFFFFFu);
        REQUIRE(w_max != 0u);
        REQUIRE((w_max >> 24u) != 0u);
        REQUIRE(omega32_index(w_max) == 0xFFFFFFFFu);
        REQUIRE(eval_s_omega(0u, 0xFFFFFFFFu) == w_max);
        REQUIRE(eval_s_omega(8u, 0xFFFFFFFFu) == eval_s_gf32(8u, w_max));
        REQUIRE(eval_s_omega(8u, 0xFFFFFFFFu) != 0u);
        REQUIRE(eval_s_omega(18u, 0xFFFFFFFFu) == eval_s_gf32(18u, w_max));
        REQUIRE(eval_s_omega(18u, 0xFFFFFFFFu) != 0u);
        REQUIRE(eval_s_omega(24u, 0xFFFFFFFFu) == (w_max >> 24u));
        REQUIRE(eval_s_omega(24u, 0xFFFFFFFFu) != 0u);
    }

    // 9b. K = 1 at exact packet_id = 0xFFFFFFFF (coord = 0xFFFFFFFF, repair_idx = 0xFFFFFFFE)
    //     across ALL 4 decode regimes + Knuth Alg R eviction of 0xFFFFFFFF!
    {
        const uint32_t K = 1u;
        const size_t S = 13u;
        BlockFixture fx;
        fx.init(K, S, 0xFFFFFFFF0001ull);
        const std::vector<uint8_t> lost = {1u};
        const std::vector<uint32_t> reps = {0xFFFFFFFEu};  // packet_id = 0xFFFFFFFF, coord = 0xFFFFFFFF
        REQUIRE(FountainEncoder::repair_packet_id(K, reps[0]) == 0xFFFFFFFFu);
        REQUIRE(FountainEncoder::repair_coord(K, reps[0]) == 0xFFFFFFFFu);

        const auto s_dir = run_roundtrip(fx, lost, reps);
        REQUIRE(s_dir.regime == FountainDecodeRegime::RegimeA_Direct);
        REQUIRE(s_dir.active_tier == Tier::Tier32);
        REQUIRE(s_dir.max_coord == 0xFFFFFFFFu);

        FountainConfig cfg_res{};
        cfg_res.direct_cauchy_max_erasures = 0u;
        cfg_res.residual_fastpath_max_erasures = 4u;
        REQUIRE(run_roundtrip(fx, lost, reps, cfg_res).regime ==
                FountainDecodeRegime::RegimeA_Residual);

        FountainConfig cfg_b{};
        cfg_b.direct_cauchy_max_erasures = 0u;
        cfg_b.residual_fastpath_max_erasures = 0u;
        cfg_b.dense_block_min_packets = 1u;
        REQUIRE(run_roundtrip(fx, lost, reps, cfg_b).regime ==
                FountainDecodeRegime::RegimeB_Dense);

        FountainConfig cfg_c{};
        cfg_c.direct_cauchy_max_erasures = 0u;
        cfg_c.residual_fastpath_max_erasures = 0u;
        cfg_c.dense_block_min_packets = 2u;
        cfg_c.sparse_direct_max_count = 0u;
        REQUIRE(run_roundtrip(fx, lost, reps, cfg_c).regime ==
                FountainDecodeRegime::RegimeC_Sparse);

        // Knuth Alg R eviction of packet_id = 0xFFFFFFFF when Tier-1 repair arrives!
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        std::vector<uint8_t> r_max(FountainEncoder::max_repair_wire_bytes(S));
        std::vector<uint8_t> r_low(FountainEncoder::max_repair_wire_bytes(S));
        size_t w_max = 0u, w_low = 0u;
        emit_ws.reset();
        REQUIRE(enc.emit_repair(0xFFFFFFFEu, r_max.data(), emit_ws, &w_max) == Status::Ok);
        emit_ws.reset();
        REQUIRE(enc.emit_repair(0u, r_low.data(), emit_ws, &w_low) == Status::Ok);

        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
        REQUIRE(dec.add_packet(0xFFFFFFFFu, r_max.data(), w_max) == Status::Ok);
        REQUIRE(dec.active_tier() == Tier::Tier32);
        REQUIRE(dec.add_packet(0xFFFFFFFFu, r_max.data(), w_max) == Status::DuplicatePacket);
        REQUIRE(dec.can_decode());
        // Lower-coord Tier-1 repair evicts 0xFFFFFFFF cleanly and refreshes active_tier() BEFORE decode!
        REQUIRE(dec.add_packet(1u, r_low.data(), w_low) == Status::Ok);
        REQUIRE(dec.active_tier() == Tier::Tier8);
        REQUIRE(dec.add_packet(1u, r_low.data(), w_low) == Status::DuplicatePacket);
        std::vector<uint8_t> out(S, 0xCCu);
        uint8_t* out_p = out.data();
        REQUIRE(dec.decode(&out_p) == Status::Ok);
        REQUIRE(dec.active_tier() == Tier::Tier8);
        REQUIRE(std::memcmp(out.data(), fx.src_ptrs[0], S) == 0);
    }

    // 9c. K = 256 (K == T, S = 137 odd):
    //     (i) 100% scattered Regime C spanning >3,000,000,000 up to exact packet_id = 0xFFFFFFFF
    //     (ii) Complete final repair block [0xFFFFFF00 .. 0xFFFFFFFF] (emit_repair_batch + fastpath)
    //     (iii) 2-block full Regime B ending at 0xFFFFFFFF + decode_block(packet_lens=nullptr)
    //     (iv) Full-slot eviction of packet_id = 0xFFFFFFFF!
    {
        const uint32_t K = 256u;
        const uint32_t T = 256u;
        const size_t S = 137u;
        BlockFixture fx;
        fx.init(K, S, 0xFFFF0256ull);
        const std::vector<uint8_t> all_lost(K, 1u);

        // (i) 100% scattered Regime C reaching exact coord = packet_id = 0xFFFFFFFF
        {
            std::vector<uint32_t> reps;
            reps.reserve(K);
            // Blocks from 12,000,000 (~3.07B) up to exact final block 0x00FFFFFF (0xFFFFFF00..0xFFFFFFFF).
            for (uint32_t i = 0u; i < K - 1u; ++i) {
                const uint32_t blk = 12000000u + i * 18500u;
                const uint32_t coord = (blk << 8u) | ((i * 37u) & 0xFFu);
                reps.push_back(coord - T);
            }
            reps.push_back(0xFFFFFFFFu - T);  // exact coord = packet_id = 0xFFFFFFFF!
            REQUIRE(FountainEncoder::repair_packet_id(K, reps.front()) > 3000000000u);
            REQUIRE(FountainEncoder::repair_packet_id(K, reps.back()) == 0xFFFFFFFFu);

            const auto stats = run_roundtrip(fx, all_lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(stats.sparse_repair_count == K);
            REQUIRE(stats.max_coord == 0xFFFFFFFFu);
        }

        // (ii) Complete final block [0xFFFFFF00 .. 0xFFFFFFFF] (tests final-block emit_repair_batch!)
        {
            std::vector<uint32_t> reps(K);
            for (uint32_t i = 0u; i < K; ++i) {
                reps[i] = (0xFFFFFF00u + i) - T;
            }
            REQUIRE(FountainEncoder::repair_packet_id(K, reps.back()) == 0xFFFFFFFFu);
            const auto stats = run_roundtrip(fx, all_lost, reps, {}, {}, true, /*use_decode_block=*/true);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(stats.dense_block_count == 1u);
            REQUIRE(stats.max_coord == 0xFFFFFFFFu);
        }

        // (iii) 2-block full Regime B ending at exact coord = 0xFFFFFFFF (C_b^-2 on top byte 0xFF!)
        {
            std::vector<uint32_t> reps;
            reps.reserve(K);
            for (uint32_t i = 0u; i < 128u; ++i) {
                reps.push_back((0xC0000000u + i * 2u) - T);
            }
            for (uint32_t i = 0u; i < 128u; ++i) {
                reps.push_back((0xFFFFFF00u + i * 2u + 1u) - T);  // last = 0xFFFFFFFF - T!
            }
            REQUIRE(FountainEncoder::repair_packet_id(K, reps.back()) == 0xFFFFFFFFu);
            const auto stats = run_roundtrip(fx, all_lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(stats.dense_block_count == 2u);
            REQUIRE(stats.max_coord == 0xFFFFFFFFu);
        }

        // (iv) Full-slot eviction of packet_id = 0xFFFFFFFF when received_repair_count == K
        //      and decode_block(..., packet_lens = nullptr) containing 0xFFFFFFFF!
        {
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> final_blk(static_cast<size_t>(K) * max_w);
            std::vector<uint8_t*> final_ptrs(K);
            std::vector<const uint8_t*> final_cptrs(K);
            std::vector<uint32_t> final_pids(K);
            for (uint32_t i = 0u; i < K; ++i) {
                final_ptrs[i] = final_blk.data() + static_cast<size_t>(i) * max_w;
                final_cptrs[i] = final_ptrs[i];
                final_pids[i] = 0xFFFFFF00u + i;
            }
            emit_ws.reset();
            REQUIRE(enc.emit_repair_batch(0xFFFFFF00u - T, K, final_ptrs.data(), emit_ws) == Status::Ok);

            // decode_block with packet_lens == nullptr including packet_id = 0xFFFFFFFF
            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x55u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, final_pids.data(), final_cptrs.data(), nullptr, K,
                                     out_ptrs.data(), dec_ws) == Status::Ok);
            REQUIRE(dec.last_stats().max_coord == 0xFFFFFFFFu);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }

            // Now verify duplicate rejection & Knuth Alg R eviction of 0xFFFFFFFF at K = 256!
            dec_ws.reset();
            REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(dec.add_packet(final_pids[i], final_ptrs[i], max_w) == Status::Ok);
            }
            REQUIRE(dec.received_repair_count() == K);
            REQUIRE(dec.add_packet(0xFFFFFFFFu, final_ptrs[K - 1u], max_w) ==
                    Status::DuplicatePacket);
            // Feed a lower-coord repair (coord = 256, packet_id = 256) -> evicts 0xFFFFFFFF!
            std::vector<uint8_t> low_rep(max_w);
            size_t low_len = 0u;
            emit_ws.reset();
            REQUIRE(enc.emit_repair(0u, low_rep.data(), emit_ws, &low_len) == Status::Ok);
            REQUIRE(dec.add_packet(256u, low_rep.data(), low_len) == Status::Ok);
            REQUIRE(dec.add_packet(256u, low_rep.data(), low_len) == Status::DuplicatePacket);
            std::memset(out.data(), 0x77, out.size());
            REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
            REQUIRE(dec.last_stats().max_coord == 0xFFFFFFFEu);  // 0xFFFFFFFF was evicted!
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }
    }

    // 9d. K = 1000 (shortened T = 1024, S = 257 odd):
    //     99.9% scattered 1-per-block Regime C spanning >3,000,000,000 up to exact coord = 0xFFFFFFFF
    //     (packet_id = 0xFFFFFFE7), PLUS Hybrid B+C ending in final block [0xFFFFFC00 .. 0xFFFFFFFF]!
    {
        const uint32_t K = 1000u;
        const uint32_t T = 1024u;
        const size_t S = 257u;
        BlockFixture fx;
        fx.init(K, S, 0xFFFF1000ull);

        std::vector<uint8_t> lost(K, 1u);
        lost[500] = 0u;  // 99.9% loss (e_0 = 999)

        // (i) Pure 99.9% scattered Regime C reaching exact coord = 0xFFFFFFFF (packet_id = 0xFFFFFFE7)
        {
            std::vector<uint32_t> reps;
            reps.reserve(999u);
            for (uint32_t i = 0u; i < 998u; ++i) {
                const uint32_t blk = 3000000u + i * 1190u;  // 3.07B .. 4.28B
                const uint32_t coord = (blk << 10u) | ((i * 73u) & (T - 1u));
                reps.push_back(coord - T);
            }
            reps.push_back(0xFFFFFFFFu - T);  // exact coord = 0xFFFFFFFF, packet_id = 0xFFFFFFE7!
            REQUIRE(FountainEncoder::repair_packet_id(K, reps.front()) > 3000000000u);
            REQUIRE(FountainEncoder::repair_packet_id(K, reps.back()) == 0xFFFFFFE7u);
            REQUIRE(FountainEncoder::repair_coord(K, reps.back()) == 0xFFFFFFFFu);

            const auto stats = run_roundtrip(fx, lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeC_Sparse);
            REQUIRE(stats.dense_block_count == 0u);
            REQUIRE(stats.sparse_repair_count == 999u);
            REQUIRE(stats.max_coord == 0xFFFFFFFFu);
        }

        // (ii) Hybrid B+C with dense repairs in final block [0xFFFFFC00 .. 0xFFFFFFFF]
        //      + sparse repairs across >3B!
        {
            std::vector<uint32_t> reps;
            reps.reserve(999u);
            for (uint32_t i = 0u; i < 80u; ++i) {
                const uint32_t blk = 3100000u + i * 10000u;
                const uint32_t coord = (blk << 10u) | ((i * 19u) & (T - 1u));
                reps.push_back(coord - T);
            }
            // 919 contiguous repairs in final block ending at exact coord = 0xFFFFFFFF!
            for (uint32_t i = 0u; i < 919u; ++i) {
                const uint32_t coord = (0xFFFFFFFFu - 918u) + i;
                reps.push_back(coord - T);
            }
            REQUIRE(FountainEncoder::repair_coord(K, reps.back()) == 0xFFFFFFFFu);
            const auto stats = run_roundtrip(fx, lost, reps);
            REQUIRE(stats.active_tier == Tier::Tier32);
            REQUIRE(stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
            REQUIRE(stats.dense_block_count == 1u);
            REQUIRE(stats.sparse_repair_count == 80u);
            REQUIRE(stats.max_coord == 0xFFFFFFFFu);
        }
    }

    // 9e. K = 262,144 (T = 262,144, S = 4) @ 99% loss (e_0 = 259,523) spanning >3,000,000,000
    //     to exact coord = packet_id = 0xFFFFFFFF (16 dense blocks + 8 sparse singletons ->
    //     exercises multi-block C_b^-2 + Hybrid B+C + 2D Cauchy tiling at num_dst = 259,523!).
    {
        const uint32_t K = 262144u;
        const uint32_t T = 262144u;
        const size_t S = 4u;
        const uint32_t e0 = 259523u;  // 99.0% loss (2,621 survivors)
        BlockFixture fx;
        fx.init(K, S, 0xFFFF262144ull);

        std::vector<uint8_t> lost(K, 1u);
        for (uint32_t s = 0u; s < (K - e0); ++s) {
            lost[(s * 97u) % K] = 0u;
        }
        uint32_t actual_e0 = 0u;
        for (uint8_t v : lost) actual_e0 += v;
        REQUIRE(actual_e0 == e0);

        std::vector<uint32_t> reps;
        reps.reserve(e0);
        // 15 dense blocks (blk = 11445 + d*320, blk % 10 == 5) x 16,210 contiguous repairs = 243,150
        for (uint32_t d = 0u; d < 15u; ++d) {
            const uint32_t blk = 11445u + d * 320u;
            const uint32_t base_coord = blk << 18u;  // > 3,000,238,080
            for (uint32_t i = 0u; i < 16210u; ++i) {
                reps.push_back((base_coord + i) - T);
            }
        }
        // 8 disjoint scattered singleton sparse blocks (blk = 11501 + j*300, blk % 10 == 1)
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t blk = 11501u + j * 300u;
            const uint32_t coord = (blk << 18u) | ((j * 4099u) & (T - 1u));
            reps.push_back(coord - T);
        }
        // Final dense block (blk = 16383, [0xFFFC0000 .. 0xFFFFFFFF]): 16,365 contiguous repairs
        // ending at exact coord = packet_id = 0xFFFFFFFF!
        const uint32_t tail_count = e0 - static_cast<uint32_t>(reps.size());
        REQUIRE(tail_count == 16365u);
        const uint32_t tail_start_coord = 0xFFFFFFFFu - (tail_count - 1u);
        for (uint32_t i = 0u; i < tail_count; ++i) {
            reps.push_back((tail_start_coord + i) - T);
        }
        REQUIRE(reps.size() == e0);
        REQUIRE(FountainEncoder::repair_packet_id(K, reps.front()) > 3000000000u);
        REQUIRE(FountainEncoder::repair_packet_id(K, reps.back()) == 0xFFFFFFFFu);

        const auto stats = run_roundtrip(fx, lost, reps);
        REQUIRE(stats.active_tier == Tier::Tier32);
        REQUIRE(stats.regime == FountainDecodeRegime::RegimeBC_Hybrid);
        REQUIRE(stats.dense_block_count == 16u);
        REQUIRE(stats.sparse_repair_count == 8u);
        REQUIRE(stats.lost_source_count == e0);
        REQUIRE(stats.max_coord == 0xFFFFFFFFu);
    }
}

// ============================================================================
// Test 10: Rank #2b Mask-Geometry Cost Selector & Rank #5b Pure-B Compact Fusion
//   10a. 99% scattered multi-block loss (K=4096, 100 blocks x ~40 repairs):
//        auto selector routes to pure Regime C2; explicit dense_block_min_packets
//        override forces Regime B — both decode 100% bit-identically!
//   10b. Mask-geometry sensitivity at IDENTICAL (K=4096, 16 blocks, m=128/blk):
//        prefix-packed [0..127] -> RegimeB_Dense; scattered j*32 -> RegimeC_Sparse!
//   10c. Pure-B compact per-worker column-slab fusion + fused post_scale across
//        Tier 1/2/3, 1T & ThreadPool(4), use_fft_targets (e0*4 < T) & full fft
//        (e0*4 >= T), pow2 & shortened K, odd S = 16,389 B & large S = 65,536 B!
// ============================================================================
void test_mask_geometry_and_compact_pure_b() {
    using namespace serval;
    std::printf("[Test 10] Rank #2b mask-geometry selector & Rank #5b Pure-B compact fusion...\n");

    // 10a. K = 4096, S = 137 (odd), 99% scattered across 100 blocks (~1% per block)
    {
        const uint32_t K = 4096u;
        const uint32_t T = 4096u;
        const size_t S = 137u;
        const uint32_t e0 = 4055u;  // 99.0% loss (41 survivors)
        BlockFixture fx;
        fx.init(K, S, 0x2B994096ull);

        std::vector<uint8_t> lost(K, 1u);
        for (uint32_t s = 0u; s < (K - e0); ++s) {
            lost[(s * 97u) % K] = 0u;
        }
        uint32_t actual_e0 = 0u;
        for (uint8_t v : lost) actual_e0 += v;
        REQUIRE(actual_e0 == e0);

        std::vector<uint32_t> reps;
        reps.reserve(e0);
        uint32_t rem = e0;
        for (uint32_t b = 1u; b <= 100u; ++b) {
            const uint32_t cnt = rem / (101u - b);
            rem -= cnt;
            // Uniformly scattered across [0, 4096) in block b (stride ~100).
            const uint32_t step = T / std::max<uint32_t>(1u, cnt);
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint32_t off = (j * step + ((b * 17u) % step)) & (T - 1u);
                reps.push_back((b * T + off) - T);
            }
        }
        REQUIRE(reps.size() == e0);

        // Auto cost selector MUST route all 100 scattered 1% blocks to pure Regime C2!
        const auto s_auto = run_roundtrip(fx, lost, reps);
        REQUIRE(s_auto.active_tier == Tier::Tier32);
        REQUIRE(s_auto.regime == FountainDecodeRegime::RegimeC_Sparse);
        REQUIRE(s_auto.dense_block_count == 0u);
        REQUIRE(s_auto.sparse_repair_count == e0);

        // Explicit dense_block_min_packets override MUST still force Regime B (bit-exact parity)!
        FountainConfig cfg_override{};
        cfg_override.dense_block_min_packets = 8u;
        const auto s_ovr = run_roundtrip(fx, lost, reps, cfg_override);
        REQUIRE(s_ovr.active_tier == Tier::Tier32);
        REQUIRE(s_ovr.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(s_ovr.dense_block_count == 100u);
        REQUIRE(s_ovr.sparse_repair_count == 0u);
    }

    // 10b. Mask-geometry discrimination at identical (K=4096, 16 blocks, 128 repairs/blk):
    //      prefix-packed offsets [0..127] -> RegimeB_Dense; scattered j*32 -> RegimeC_Sparse!
    {
        const uint32_t K = 4096u;
        const uint32_t T = 4096u;
        const size_t S = 64u;
        const uint32_t nblk = 16u;
        const uint32_t m = 128u;
        const uint32_t e0 = nblk * m;  // 2048 (50% loss)
        BlockFixture fx;
        fx.init(K, S, 0x2B6E0300ull);

        std::vector<uint8_t> lost(K, 0u);
        for (uint32_t i = 0u; i < e0; ++i) lost[i] = 1u;

        std::vector<uint32_t> reps_prefix;
        std::vector<uint32_t> reps_scattered;
        reps_prefix.reserve(e0);
        reps_scattered.reserve(e0);
        for (uint32_t b = 0u; b < nblk; ++b) {
            const uint32_t blk = 20u + b;  // Tier 3 (coord >= 81,920)
            for (uint32_t j = 0u; j < m; ++j) {
                reps_prefix.push_back((blk * T + j) - T);
                reps_scattered.push_back((blk * T + j * 32u) - T);
            }
        }

        const auto s_pref = run_roundtrip(fx, lost, reps_prefix);
        REQUIRE(s_pref.active_tier == Tier::Tier32);
        REQUIRE(s_pref.regime == FountainDecodeRegime::RegimeB_Dense);
        REQUIRE(s_pref.dense_block_count == nblk);

        const auto s_scat = run_roundtrip(fx, lost, reps_scattered);
        REQUIRE(s_scat.active_tier == Tier::Tier32);
        REQUIRE(s_scat.regime == FountainDecodeRegime::RegimeC_Sparse);
        REQUIRE(s_scat.sparse_repair_count == e0);
    }

    // 10c. Rank #5b Pure-B Compact Per-Worker Column-Slab Fusion + Fused post_scale:
    //      Exercises Tier 1/2/3, 1T & 4T, use_fft_targets (e0*4 < T) & full fft (e0*4 >= T),
    //      pow2 & shortened K, num_sys > 0 & num_sys == 0 (2-blk 100% loss), odd S = 16,389 B
    //      (partial final sub-slab w < w_slab!) & large S = 65,536 B (anti-alias stride 16,448 B)!
    {
        ThreadPool pool(4u);
        ParallelForFn pfn = pool.parallel_for_fn();

        struct CompactCase {
            uint32_t K;
            size_t S;
            uint32_t e0;
            uint32_t blk_start;
            uint32_t num_blks;
            Tier expected_tier;
        };
        const CompactCase cases[] = {
            // Tier 1 (GF8), odd S=16389 -> multi-sub-slab + partial final sub-slab, use_fft_targets=true
            {120u,  16389u,  24u,   1u, 1u, Tier::Tier8},
            // Tier 1 (GF8), S=65536, 50% loss -> use_fft_targets=false (in-place fft + fused post_scale)
            {128u,  65536u,  64u,   1u, 1u, Tier::Tier8},
            // Tier 2 (GF16), shortened K=1000, odd S=16389, 15% loss -> use_fft_targets=true (150*4 < 1024)
            {1000u, 16389u, 150u,   1u, 1u, Tier::Tier16},
            // Tier 2 (GF16), K=1024, S=65536, 50% loss -> w_slab=128B (100% L2 + DTLB hit!), 128 sub-slabs!
            {1024u, 65536u, 512u,   1u, 2u, Tier::Tier16},
            // Tier 2 (GF16), K=512, odd S=16389, 100% loss (num_sys==0) across 2 dense blocks!
            {512u,  16389u, 512u,   1u, 2u, Tier::Tier16},
            // Tier 3 (GF32), shortened K=300, odd S=16389, 15% loss (use_fft_targets=true, blk=200 > 65536)
            {300u,  16389u,  48u, 200u, 1u, Tier::Tier32},
            // Tier 3 (GF32), K=512, S=65536, 50% loss across 2 high Tier-3 blocks (incl. top byte != 0!)
            {512u,  65536u, 256u, 0x007FFFFEu, 2u, Tier::Tier32},
        };

        FountainConfig cfg{};
        cfg.direct_cauchy_max_erasures = 0u;
        cfg.residual_fastpath_max_erasures = 0u;
        cfg.dense_block_min_packets = 1u;  // Pin Pure Regime B across all 7 compact-slab cases
        cfg.parallel_min_work_bytes = 1024u;

        for (size_t ci = 0u; ci < std::size(cases); ++ci) {
            const auto& c = cases[ci];
            const uint32_t T = next_pow2(c.K);
            BlockFixture fx;
            fx.init(c.K, c.S, 0x5BC00000ull + ci * 1337u);

            std::vector<uint8_t> lost(c.K, 0u);
            if (c.e0 == c.K) {
                std::fill(lost.begin(), lost.end(), uint8_t{1u});
            } else {
                for (uint32_t i = 0u; i < c.e0; ++i) {
                    lost[(i * c.K) / c.e0] = 1u;
                }
            }
            uint32_t actual_e0 = 0u;
            for (uint8_t v : lost) actual_e0 += v;
            REQUIRE(actual_e0 == c.e0);

            std::vector<uint32_t> reps;
            reps.reserve(c.e0);
            for (uint32_t b = 0u; b < c.num_blks; ++b) {
                const uint32_t cnt = (c.e0 / c.num_blks) + (b < (c.e0 % c.num_blks) ? 1u : 0u);
                const uint32_t blk = c.blk_start + b;
                const uint32_t base_coord = blk * T;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    const uint32_t off = (j * T) / cnt;
                    reps.push_back((base_coord + off) - T);
                }
            }

            // 1T compact Pure-B (verifies 0 heap allocs + exact output)
            const auto s1 = run_roundtrip(fx, lost, reps, cfg);
            REQUIRE(s1.active_tier == c.expected_tier);
            REQUIRE(s1.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(s1.dense_block_count == c.num_blks);

            // 4T compact Pure-B (verifies race-free per-worker compact slabs + exact output)
            const auto s4 = run_roundtrip(fx, lost, reps, cfg, pfn);
            REQUIRE(s4.active_tier == c.expected_tier);
            REQUIRE(s4.regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(s4.dense_block_count == c.num_blks);
        }

        // Exact 4*e0 == T boundary (K=512, S=16389 odd with per-output canaries) + compact-path
        // dispatch observer (calls == 2 proves compact fusion ran, NOT full-stride >= 5!) +
        // uneven multi-index ParallelForFn partition!
        for (uint32_t e0_bnd : {127u, 128u}) {
            const uint32_t K = 512u;
            const size_t S = 16389u;
            BlockFixture fx;
            fx.init(K, S, 0x4E0B0000ull + e0_bnd);

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> rbuf(static_cast<size_t>(e0_bnd) * max_w);
            std::vector<uint8_t*> rptrs(e0_bnd);
            for (uint32_t i = 0u; i < e0_bnd; ++i) {
                rptrs[i] = rbuf.data() + static_cast<size_t>(i) * max_w;
            }
            emit_ws.reset();
            REQUIRE(enc.emit_repair_batch(0u, e0_bnd, rptrs.data(), emit_ws) == Status::Ok);

            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 8u));
            FountainDecoder dec;
            REQUIRE(dec.reset(K, S, dec_ws, cfg) == Status::Ok);
            for (uint32_t i = e0_bnd; i < K; ++i) {
                REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
            }
            for (uint32_t i = 0u; i < e0_bnd; ++i) {
                const uint32_t pid = FountainEncoder::repair_packet_id(K, i);
                REQUIRE(dec.add_packet(pid, rptrs[i],
                                       FountainEncoder::packet_wire_bytes(S, K, pid)) == Status::Ok);
            }

            constexpr size_t kCanary = 16u;
            const size_t out_stride = S + kCanary;
            std::vector<uint8_t> out(static_cast<size_t>(K) * out_stride, 0xA5u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_ptrs[i] = out.data() + static_cast<size_t>(i) * out_stride;
            }

            ObservingParallelFor obs_uneven;
            obs_uneven.advertised_threads = 8u;
            obs_uneven.uneven_multi_index = true;
            REQUIRE(dec.decode(out_ptrs.data(), obs_uneven.fn()) == Status::Ok);
            REQUIRE(dec.last_stats().regime == FountainDecodeRegime::RegimeB_Dense);
            // Exactly 2 dispatches (1 fused Compact Pure-B + 1 pack_outputs) proves no fallback!
            REQUIRE(obs_uneven.calls.load() == 2u);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
                for (size_t c = 0u; c < kCanary; ++c) {
                    REQUIRE(out_ptrs[i][S + c] == 0xA5u);
                }
            }
        }

        // Carbon P1 #2 narrow-slab w_slab clamp regression: parallel_min_slab_bytes = 64,
        // S = 1024 (simd_bytes = 256 -> 4 slabs of 64 B across 8T -> actively binds w_slab = 64 B!)
        // and S = 4096 (4 slabs of 256 B) in tight 1T-sized workspace MUST stay Compact Pure-B!
        for (size_t narrow_s : {size_t{1024u}, size_t{4096u}}) {
            const uint32_t K = 1024u;
            const size_t S = narrow_s;
            const uint32_t e0 = 200u;
            BlockFixture fx;
            fx.init(K, S, 0xC4B00000ull + S);

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> rbuf(static_cast<size_t>(e0) * max_w);
            std::vector<uint8_t*> rptrs(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                rptrs[i] = rbuf.data() + static_cast<size_t>(i) * max_w;
            }
            emit_ws.reset();
            REQUIRE(enc.emit_repair_batch(0u, e0, rptrs.data(), emit_ws) == Status::Ok);

            FountainConfig cfg_narrow = cfg;
            cfg_narrow.parallel_min_slab_bytes = 64u;
            cfg_narrow.max_parallel_threads = 8u;
            Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg_narrow, 1u));
            FountainDecoder dec;
            REQUIRE(dec.reset(K, S, dec_ws, cfg_narrow) == Status::Ok);
            for (uint32_t i = e0; i < K; ++i) {
                REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
            }
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t pid = FountainEncoder::repair_packet_id(K, i);
                REQUIRE(dec.add_packet(pid, rptrs[i],
                                       FountainEncoder::packet_wire_bytes(S, K, pid)) == Status::Ok);
            }
            ObservingParallelFor obs_narrow;
            obs_narrow.pool = &pool;
            obs_narrow.advertised_threads = 8u;
            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0xA5u);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

            REQUIRE(dec.decode(out_ptrs.data(), obs_narrow.fn()) == Status::Ok);
            REQUIRE(dec.last_stats().regime == FountainDecodeRegime::RegimeB_Dense);
            REQUIRE(obs_narrow.calls.load() == 2u);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }
    }

    // 10d. Astra P1 #4 C1-cutoff selector test (K = T = 512, e_0 = 33, strided L_0 across [0, 512)):
    //      blk 1 = {0} (1 pkt), blk 2 = {0, 16, ..., 496} (32 pkts), tau_c1 = 32.
    //      Ratio sort puts blk 2 first, but {blk 1 dense, blk 2 sparse} qualifies for C1 (4428 < 4938)!
    {
        const uint32_t K = 512u;
        const uint32_t T = 512u;
        const size_t S = 64u;
        BlockFixture fx;
        fx.init(K, S, 0xC1C070FFull);

        std::vector<uint8_t> lost(K, 0u);
        for (uint32_t i = 0u; i < 33u; ++i) {
            lost[i * 15u] = 1u;
        }
        std::vector<uint32_t> reps;
        reps.push_back(0u);  // blk 1, offset 0 (coord 512)
        for (uint32_t i = 0u; i < 32u; ++i) {
            reps.push_back((2u * T + i * 16u) - T);  // blk 2, offsets {0, 16, ..., 496}
        }

        FountainConfig cfg_c1{};
        cfg_c1.direct_cauchy_max_erasures = 0u;
        cfg_c1.residual_fastpath_max_erasures = 0u;
        cfg_c1.sparse_direct_max_count = 32u;

        const auto st = run_roundtrip(fx, lost, reps, cfg_c1);
        REQUIRE(st.active_tier == Tier::Tier16);
        REQUIRE(st.regime == FountainDecodeRegime::RegimeBC_Hybrid);
        REQUIRE(st.dense_block_count == 1u);
        REQUIRE(st.sparse_repair_count == 32u);
    }

    // 10e. C2 out_r_tree borrowing vs forced 1A/1B locator fallback across Tier 2 & Tier 3!
    {
        // (i) Direct poly verification: scattered (>= 3 blocks) exports valid out_r_tree and
        //     build_sparse_payload_tree_from_tree matches build_sparse_payload_tree bit-for-bit;
        //     1-2 block Path 1A (e_0 = 64 >= min_e0_1a) returns valid locators with invalid
        //     out_r_tree (triggering C2 coordinate-based fallback rebuild).
        {
            const uint32_t T = 512u;
            const uint32_t e0 = 64u;
            std::vector<uint32_t> L0(e0);
            std::vector<uint32_t> reps_scat(e0);
            std::vector<uint32_t> reps_2blk(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                L0[i] = i * 7u;
                reps_scat[i] = ((3u + i) << 9u) | ((i * 17u) & (T - 1u));
                const uint32_t blk = (i < 32u) ? 1u : 2u;
                reps_2blk[i] = (blk << 9u) | ((i % 32u) * 13u);
            }

            Workspace ws(poly::swap_ratio_locators_workspace_bytes(Tier::Tier32, T, e0) +
                         poly::sparse_payload_tree_workspace_bytes(Tier::Tier32, e0) * 3u + 65536u);

            // Tier 2 (GF16) scattered borrow
            poly::SwapRatioLocators<uint16_t> loc16{};
            poly::SubproductTree<uint16_t> r_tree16{};
            REQUIRE(poly::compute_swap_ratio_locators_gf16(T, L0.data(), reps_scat.data(), e0,
                                                           loc16, ws, &r_tree16));
            REQUIRE(r_tree16.valid());
            poly::SparsePayloadTree<uint16_t> sp_borrowed16{};
            poly::SparsePayloadTree<uint16_t> sp_fresh16{};
            REQUIRE(poly::build_sparse_payload_tree_from_tree_gf16(r_tree16, sp_borrowed16, ws));
            REQUIRE(poly::build_sparse_payload_tree_gf16(reps_scat.data(), e0, sp_fresh16, ws));
            REQUIRE(sp_borrowed16.A_sp_len() == sp_fresh16.A_sp_len());
            REQUIRE(std::memcmp(sp_borrowed16.A_sp_poly(), sp_fresh16.A_sp_poly(),
                                sp_fresh16.A_sp_len() * sizeof(uint16_t)) == 0);

            // Tier 2 (GF16) 2-block Path 1A -> out_r_tree stays invalid (forces C2 rebuild)
            ws.reset();
            poly::SwapRatioLocators<uint16_t> loc16_2b{};
            poly::SubproductTree<uint16_t> r_tree16_2b{};
            REQUIRE(poly::compute_swap_ratio_locators_gf16(T, L0.data(), reps_2blk.data(), e0,
                                                           loc16_2b, ws, &r_tree16_2b));
            REQUIRE(!r_tree16_2b.valid());

            // Tier 3 (GF32) scattered borrow vs 2-block Path 1A
            std::vector<uint32_t> reps_scat32(e0);
            std::vector<uint32_t> reps_2blk32(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                reps_scat32[i] = ((200u + i) << 9u) | ((i * 17u) & (T - 1u));
                const uint32_t blk = (i < 32u) ? 200u : 201u;
                reps_2blk32[i] = (blk << 9u) | ((i % 32u) * 13u);
            }
            ws.reset();
            poly::SwapRatioLocators<uint32_t> loc32{};
            poly::SubproductTree<uint32_t> r_tree32{};
            REQUIRE(poly::compute_swap_ratio_locators_gf32(T, L0.data(), reps_scat32.data(), e0,
                                                           loc32, ws, &r_tree32));
            REQUIRE(r_tree32.valid());
            poly::SparsePayloadTree<uint32_t> sp_borrowed32{};
            poly::SparsePayloadTree<uint32_t> sp_fresh32{};
            REQUIRE(poly::build_sparse_payload_tree_from_tree_gf32(r_tree32, sp_borrowed32, ws));
            REQUIRE(poly::build_sparse_payload_tree_gf32(reps_scat32.data(), e0, sp_fresh32, ws));
            REQUIRE(sp_borrowed32.A_sp_len() == sp_fresh32.A_sp_len());
            REQUIRE(std::memcmp(sp_borrowed32.A_sp_poly(), sp_fresh32.A_sp_poly(),
                                sp_fresh32.A_sp_len() * sizeof(uint32_t)) == 0);

            ws.reset();
            poly::SwapRatioLocators<uint32_t> loc32_2b{};
            poly::SubproductTree<uint32_t> r_tree32_2b{};
            REQUIRE(poly::compute_swap_ratio_locators_gf32(T, L0.data(), reps_2blk32.data(), e0,
                                                           loc32_2b, ws, &r_tree32_2b));
            REQUIRE(!r_tree32_2b.valid());
        }

        // (ii) End-to-end FountainDecoder forced C2 on 2-block Path 1A (rebuild path) AND
        //      scattered >= 3-block (borrowed out_r_tree path) across Tier 2 & Tier 3!
        {
            const uint32_t K = 512u;
            const uint32_t T = 512u;
            const size_t S = 137u;
            const uint32_t e0 = 64u;
            BlockFixture fx;
            fx.init(K, S, 0xC2F411B0ull);

            std::vector<uint8_t> lost(K, 0u);
            for (uint32_t i = 0u; i < e0; ++i) lost[i * 7u] = 1u;

            FountainConfig cfg_c2{};
            cfg_c2.direct_cauchy_max_erasures = 0u;
            cfg_c2.residual_fastpath_max_erasures = 0u;
            cfg_c2.dense_block_min_packets = T + 1u;  // Force pure Regime C
            cfg_c2.sparse_direct_max_count = 0u;      // Force C2 subproduct-tree merge

            // 2-block Tier 2 & Tier 3 (Path 1A -> !r_tree.valid() -> fallback rebuild)
            for (uint32_t b0 : {1u, 200u}) {
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < e0; ++i) {
                    const uint32_t blk = (i < 32u) ? b0 : (b0 + 1u);
                    reps.push_back(((blk << 9u) | ((i % 32u) * 13u)) - T);
                }
                const auto st = run_roundtrip(fx, lost, reps, cfg_c2);
                REQUIRE(st.regime == FountainDecodeRegime::RegimeC_Sparse);
                REQUIRE(st.sparse_repair_count == e0);
                REQUIRE(st.active_tier == (b0 == 1u ? Tier::Tier16 : Tier::Tier32));
            }
            // Scattered Tier 2 & Tier 3 (Path 2 -> r_tree.valid() -> direct borrow)
            for (uint32_t b0 : {3u, 200u}) {
                std::vector<uint32_t> reps;
                for (uint32_t i = 0u; i < e0; ++i) {
                    reps.push_back((((b0 + i) << 9u) | ((i * 17u) & (T - 1u))) - T);
                }
                const auto st = run_roundtrip(fx, lost, reps, cfg_c2);
                REQUIRE(st.regime == FountainDecodeRegime::RegimeC_Sparse);
                REQUIRE(st.sparse_repair_count == e0);
                REQUIRE(st.active_tier == (b0 == 3u ? Tier::Tier16 : Tier::Tier32));
            }
        }
    }
}

// ============================================================================
// Test 11: Rank #5a FountainEncoder::emit_repair_set & required_emit_set_scratch_bytes
//   Permanent CTest coverage verifying bit-exact parity against emit_repair across:
//     - Unsorted, sparse, duplicate, and cross-tier (Tier 8 + 16 + 32 in one call) indices
//     - Odd S wire lengths (S vs align_up(S, 4)) with per-output canary sentinels
//     - K = 1 (incl. repair_idx = 0xFFFFFFFE -> coord 0xFFFFFFFF)
//     - Multi-source coord = 0xFFFFFFFF (K = 256 pow2 & K = 1000 shortened)
//     - Unaligned Workspace::from_external starting offsets {0, 17, 63}
//     - ThreadPool(4) & uneven multi-index ParallelForFn
//     - Low-scratch T/2-row fallback (required_emit_scratch_bytes)
//     - API contract & error handling without mutating encoder state
// ============================================================================
void test_emit_repair_set() {
    using namespace serval;
    std::printf("[Test 11] Rank #5a FountainEncoder::emit_repair_set permanent CTest suite...\n");

    ThreadPool pool(4u);

    auto verify_set_parity = [&](uint32_t K,
                                 size_t S,
                                 const std::vector<uint32_t>& indices,
                                 ParallelForFn pfn,
                                 size_t ext_offset,
                                 bool use_low_scratch_fallback) {
        BlockFixture fx;
        fx.init(K, S, 0x5AE00000ull ^ (uint64_t{K} << 16u) ^ S ^ ext_offset);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        const uint32_t count = static_cast<uint32_t>(indices.size());
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        constexpr size_t kCanary = 16u;
        const size_t slot_stride = max_w + kCanary;

        // Reference outputs via single-repair emit_repair
        Workspace ref_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
        std::vector<uint8_t> ref_buf(static_cast<size_t>(count) * max_w, 0x00u);
        std::vector<size_t> ref_lens(count, 0u);
        for (uint32_t i = 0u; i < count; ++i) {
            ref_ws.reset();
            size_t written = 0u;
            REQUIRE(enc.emit_repair(indices[i], ref_buf.data() + static_cast<size_t>(i) * max_w,
                                    ref_ws, &written) == Status::Ok);
            const size_t expected_w = FountainEncoder::repair_wire_bytes_for_index(S, K, indices[i]);
            REQUIRE(written == expected_w);
            ref_lens[i] = written;
        }

        // Re-encode fresh encoder for clean tier & emitted_repairs tracking
        enc_ws.reset();
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        const uint32_t threads = pfn.enabled() ? pfn.num_threads : 1u;
        const size_t scratch_req =
            use_low_scratch_fallback
                ? FountainEncoder::required_emit_scratch_bytes(K, S, 1u)
                : FountainEncoder::required_emit_set_scratch_bytes(K, S, count, threads);
        if (K > 1u) {
            REQUIRE(scratch_req > 0u);
        }

        // Exercise unaligned external backing buffers at starting offsets {0, 17, 63}.
        std::vector<uint8_t> raw_scratch(scratch_req + ext_offset + 128u, 0x5Au);
        Workspace set_ws = Workspace::from_external(raw_scratch.data() + ext_offset,
                                                    scratch_req + 64u);

        std::vector<uint8_t> set_buf(static_cast<size_t>(count) * slot_stride, 0xA5u);
        std::vector<uint8_t*> set_ptrs(count);
        for (uint32_t i = 0u; i < count; ++i) {
            set_ptrs[i] = set_buf.data() + static_cast<size_t>(i) * slot_stride;
        }

        REQUIRE(enc.emit_repair_set(indices.data(), count, set_ptrs.data(), set_ws, pfn) ==
                Status::Ok);
        REQUIRE(enc.emitted_repairs() == count);
        REQUIRE(set_ws.used() == 0u);

        for (uint32_t i = 0u; i < count; ++i) {
            const size_t wlen = ref_lens[i];
            REQUIRE(std::memcmp(set_ptrs[i], ref_buf.data() + static_cast<size_t>(i) * max_w,
                                wlen) == 0);
            // Verify zero overshoot beyond exact wire_len (S for Tier 1 vs align_up(S,4) for Tier 2/3)!
            for (size_t c = wlen; c < slot_stride; ++c) {
                REQUIRE(set_ptrs[i][c] == 0xA5u);
            }
        }
    };

    // 11a. Unsorted, sparse, duplicate, cross-tier (Tier8 + Tier16 + Tier32 in ONE call!),
    //      odd S = 137 (wire_len 137 vs 140), unaligned offsets {0, 17, 63}, 1T + 4T + low-scratch!
    {
        const uint32_t K = 16u;  // T = 16: ridx < 240 -> Tier8; 240..65519 -> Tier16; >= 65520 -> Tier32
        const size_t S = 137u;
        const std::vector<uint32_t> cross_tier = {
            70005u,      // Tier 3 (blk 4376)
            3u,          // Tier 1 (blk 1)
            240u,        // Tier 2 exact boundary (coord 256)
            70005u,      // Duplicate Tier 3!
            239u,        // Tier 1 exact boundary (coord 255)
            0xFFFFFFEFu, // Exact coord 0xFFFFFFFF!
            65520u,      // Tier 3 exact boundary (coord 65536)
            3u,          // Duplicate Tier 1!
            65519u,      // Tier 2 exact boundary (coord 65535)
            240u,        // Duplicate Tier 2!
            70000u,      // Same Tier 3 block as 70005
            15u,         // Tier 1 (blk 1)
        };
        for (size_t off : {size_t{0u}, size_t{17u}, size_t{63u}}) {
            verify_set_parity(K, S, cross_tier, {}, off, /*low_scratch=*/false);
        }
        verify_set_parity(K, S, cross_tier, pool.parallel_for_fn(), 17u, /*low_scratch=*/false);
        verify_set_parity(K, S, cross_tier, {}, 63u, /*low_scratch=*/true);
    }

    // 11b. K = 1 (zero-scratch fastpath) with unsorted, duplicate, cross-tier & coord 0xFFFFFFFF!
    {
        const std::vector<uint32_t> k1_indices = {0xFFFFFFFEu, 0u, 255u, 65535u, 0xFFFFFFFEu, 254u, 0u};
        REQUIRE(FountainEncoder::repair_coord(1u, 0xFFFFFFFEu) == 0xFFFFFFFFu);
        verify_set_parity(1u, 13u, k1_indices, {}, 0u, false);
        verify_set_parity(1u, 13u, k1_indices, pool.parallel_for_fn(), 17u, false);
    }

    // 11c. Multi-source K = 256 (pow2) & K = 1000 (shortened T = 1024) reaching coord = 0xFFFFFFFF,
    //      with ThreadPool(4), uneven multi-index ParallelForFn, low-scratch fallback, AND full decode!
    {
        for (uint32_t K : {256u, 1000u}) {
            const uint32_t T = next_pow2(K);
            const size_t S = 257u;
            std::vector<uint32_t> idx;
            idx.reserve(64u);
            for (uint32_t i = 0u; i < 20u; ++i) {
                idx.push_back((10u + (19u - i)) * T + ((i * 31u) & (T - 1u)) - T);
            }
            for (uint32_t i = 0u; i < 20u; ++i) {
                idx.push_back((0x00100000u + (i % 4u)) * T + ((i * 53u) & (T - 1u)) - T);
            }
            idx.push_back(0xFFFFFFFFu - T);  // exact coord 0xFFFFFFFF!
            idx.push_back(idx[5]);           // duplicate!
            idx.push_back(0u);               // blk 1

            ObservingParallelFor obs_uneven;
            obs_uneven.advertised_threads = 4u;
            obs_uneven.uneven_multi_index = true;

            verify_set_parity(K, S, idx, pool.parallel_for_fn(), 17u, false);
            verify_set_parity(K, S, idx, obs_uneven.fn(), 63u, false);
            verify_set_parity(K, S, idx, {}, 0u, /*low_scratch=*/true);
        }

        // End-to-end encode -> emit_repair_set (unsorted cross-tier) -> FountainDecoder decode!
        const uint32_t K = 64u;
        const size_t S = 137u;
        const uint32_t e0 = 20u;
        BlockFixture fx;
        fx.init(K, S, 0x5ADEC0DEull);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        std::vector<uint32_t> ridx;
        ridx.reserve(e0);
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t base = (i % 3u == 0u) ? 0u : ((i % 3u == 1u) ? 300u : 70000u);
            ridx.push_back(base + (e0 - 1u - i));
        }

        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_w, 0xCCu);
        std::vector<uint8_t*> rep_ptrs(e0);
        for (uint32_t i = 0u; i < e0; ++i) rep_ptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_w;

        Workspace set_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0, 4u));
        REQUIRE(enc.emit_repair_set(ridx.data(), e0, rep_ptrs.data(), set_ws,
                                    pool.parallel_for_fn()) == Status::Ok);

        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
        for (uint32_t i = e0; i < K; ++i) {
            REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
        }
        for (uint32_t i = 0u; i < e0; ++i) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
            REQUIRE(dec.add_packet(pid, rep_ptrs[i],
                                   FountainEncoder::packet_wire_bytes(S, K, pid)) == Status::Ok);
        }
        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x55u);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
        REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }
    }

    // 11d. Error handling & atomic state preservation on emit_repair_set
    {
        const uint32_t K = 3u;  // T = 4, max_repair_count = 0xFFFFFFFC
        const size_t S = 17u;
        BlockFixture fx;
        fx.init(K, S, 0x5AE22022ull);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace set_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);

        // Unfinalized encoder MUST reject even count == 0
        REQUIRE(enc.emit_repair_set(nullptr, 0u, nullptr, set_ws) == Status::InvalidArgument);

        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
        // Finalized encoder accepts empty set with null arrays
        REQUIRE(enc.emit_repair_set(nullptr, 0u, nullptr, set_ws) == Status::Ok);
        REQUIRE(enc.emitted_repairs() == 0u);
        REQUIRE(enc.active_tier() == Tier::Tier8);

        uint8_t out_slot[24]{};
        uint8_t out_slot2[24]{};
        uint8_t* ptrs[2] = {out_slot, nullptr};
        const uint32_t ok_idx[2] = {0u, 1u};
        const uint32_t oob_idx[2] = {70000u, 0xFFFFFFFCu};  // 2nd is coord 2^32 (OOB)!

        REQUIRE(enc.emit_repair_set(nullptr, 1u, ptrs, set_ws) == Status::InvalidArgument);
        REQUIRE(enc.emit_repair_set(ok_idx, 1u, nullptr, set_ws) == Status::InvalidArgument);
        REQUIRE(enc.emit_repair_set(ok_idx, 2u, ptrs, set_ws) == Status::InvalidArgument);
        ptrs[1] = out_slot2;
        // Out-of-range index MUST return CapacityExceeded without escalating tier or count!
        REQUIRE(enc.emit_repair_set(oob_idx, 2u, ptrs, set_ws) == Status::CapacityExceeded);
        REQUIRE(enc.active_tier() == Tier::Tier8);
        REQUIRE(enc.emitted_repairs() == 0u);
        REQUIRE(set_ws.used() == 0u);
    }
}

// ============================================================================
// Test 12: Wave-1 K=1024 Speedup & Zero-Staging Borrowed decode_block() Suite
// ============================================================================
void test_k1024_speedup_and_borrowed_decode_block() {
    using namespace serval;
    std::printf("[Test 12] Wave-1 K=1024 speedup, borrowed decode_block(), log-Cauchy & Dual-Group Tier16...\n");

    ThreadPool pool(4u);

    auto run_borrowed_vs_staged = [&](uint32_t K,
                                      size_t S,
                                      const std::vector<uint32_t>& keep_src,
                                      const std::vector<uint32_t>& ridx,
                                      const FountainConfig& cfg,
                                      FountainDecodeRegime expect_regime,
                                      Tier expect_tier,
                                      ParallelForFn pfn_enc,
                                      ParallelForFn pfn_dec,
                                      bool check_aliases,
                                      uint64_t seed) {
        BlockFixture fx;
        fx.init(K, S, seed);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws, cfg) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data(), pfn_enc) == Status::Ok);

        const uint32_t n_rep = static_cast<uint32_t>(ridx.size());
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        std::vector<uint8_t> rep_buf(static_cast<size_t>(n_rep) * max_w, 0xCCu);
        std::vector<uint8_t*> rep_ptrs(n_rep);
        for (uint32_t i = 0u; i < n_rep; ++i) {
            rep_ptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_w;
        }
        if (n_rep > 0u) {
            Workspace set_ws(FountainEncoder::required_emit_set_scratch_bytes(
                K, S, n_rep, pfn_enc.enabled() ? pfn_enc.num_threads : 1u));
            REQUIRE(enc.emit_repair_set(ridx.data(), n_rep, rep_ptrs.data(), set_ws, pfn_enc) ==
                    Status::Ok);
        }

        std::vector<uint32_t> ids;
        std::vector<const uint8_t*> ptrs;
        std::vector<size_t> lens;
        ids.reserve(keep_src.size() + n_rep);
        ptrs.reserve(keep_src.size() + n_rep);
        lens.reserve(keep_src.size() + n_rep);
        for (uint32_t m : keep_src) {
            ids.push_back(m);
            ptrs.push_back(fx.src_ptrs[m]);
            lens.push_back(S);
        }
        for (uint32_t i = 0u; i < n_rep; ++i) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
            ids.push_back(pid);
            ptrs.push_back(rep_ptrs[i]);
            lens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
        }

        const uint32_t dec_threads = pfn_dec.enabled() ? pfn_dec.num_threads : 1u;
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, dec_threads));
        FountainDecoder dec;

        // (1) Borrowed one-shot decode_block() with 16-byte 0xA5 tail canaries per packet.
        constexpr size_t kCanary = 16u;
        const size_t stride = S + kCanary;
        std::vector<uint8_t> out_b(static_cast<size_t>(K) * stride, 0xA5u);
        std::vector<uint8_t*> out_b_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_b_ptrs[i] = out_b.data() + static_cast<size_t>(i) * stride;
        }
        dec_ws.reset();
        REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(),
                                 static_cast<uint32_t>(ids.size()), out_b_ptrs.data(),
                                 dec_ws, pfn_dec, cfg) == Status::Ok);
        const FountainDecodeStats st_b = dec.last_stats();
        if (expect_regime != FountainDecodeRegime::None) {
            REQUIRE(st_b.regime == expect_regime);
        }
        REQUIRE(st_b.active_tier == expect_tier);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_b_ptrs[i], fx.src_ptrs[i], S) == 0);
            for (size_t c = S; c < stride; ++c) {
                REQUIRE(out_b_ptrs[i][c] == 0xA5u);
            }
        }

        // (2) Staged add_packet() + decode() parity (stats + bit-exact output).
        std::vector<uint8_t> out_s(static_cast<size_t>(K) * stride, 0x5Au);
        std::vector<uint8_t*> out_s_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_s_ptrs[i] = out_s.data() + static_cast<size_t>(i) * stride;
        }
        dec_ws.reset();
        REQUIRE(dec.reset(K, S, dec_ws, cfg) == Status::Ok);
        for (size_t i = 0u; i < ids.size(); ++i) {
            REQUIRE(dec.add_packet(ids[i], ptrs[i], lens[i]) == Status::Ok);
        }
        REQUIRE(dec.decode(out_s_ptrs.data(), pfn_dec) == Status::Ok);
        const FountainDecodeStats st_s = dec.last_stats();
        REQUIRE(st_s.regime == st_b.regime);
        REQUIRE(st_s.active_tier == st_b.active_tier);
        REQUIRE(st_s.lost_source_count == st_b.lost_source_count);
        REQUIRE(st_s.dense_block_count == st_b.dense_block_count);
        REQUIRE(st_s.sparse_repair_count == st_b.sparse_repair_count);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_s_ptrs[i], fx.src_ptrs[i], S) == 0);
            for (size_t c = S; c < stride; ++c) {
                REQUIRE(out_s_ptrs[i][c] == 0x5Au);
            }
        }

        if (check_aliases) {
            std::vector<uint8_t> is_kept(K, 0u);
            for (uint32_t m : keep_src) is_kept[m] = 1u;

            // (3) In-place survivor aliasing (out_src_ptrs[m] == packet_ptrs[j] for m in S_0).
            std::vector<uint8_t> alias_buf(static_cast<size_t>(K) * stride, 0xC3u);
            std::vector<uint8_t*> alias_out(K);
            std::vector<const uint8_t*> alias_in = ptrs;
            for (uint32_t i = 0u; i < K; ++i) {
                alias_out[i] = alias_buf.data() + static_cast<size_t>(i) * stride;
                if (is_kept[i] != 0u) {
                    std::memcpy(alias_out[i], fx.src_ptrs[i], S);
                }
            }
            for (size_t j = 0u; j < keep_src.size(); ++j) {
                alias_in[j] = alias_out[keep_src[j]];
            }
            dec_ws.reset();
            REQUIRE(dec.decode_block(K, S, ids.data(), alias_in.data(), nullptr,
                                     static_cast<uint32_t>(ids.size()), alias_out.data(),
                                     dec_ws, pfn_dec, cfg) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(alias_out[i], fx.src_ptrs[i], S) == 0);
                for (size_t c = S; c < stride; ++c) {
                    REQUIRE(alias_out[i][c] == 0xC3u);
                }
            }

            // (4) Lost-only egress (out_src_ptrs[m] == nullptr for all surviving m in S_0).
            std::vector<uint8_t> lost_buf(static_cast<size_t>(K) * stride, 0x3Cu);
            std::vector<uint8_t*> lost_out(K, nullptr);
            for (uint32_t i = 0u; i < K; ++i) {
                if (is_kept[i] == 0u) {
                    lost_out[i] = lost_buf.data() + static_cast<size_t>(i) * stride;
                }
            }
            dec_ws.reset();
            REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(),
                                     static_cast<uint32_t>(ids.size()), lost_out.data(),
                                     dec_ws, pfn_dec, cfg) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                if (is_kept[i] == 0u) {
                    REQUIRE(std::memcmp(lost_out[i], fx.src_ptrs[i], S) == 0);
                    for (size_t c = S; c < stride; ++c) {
                        REQUIRE(lost_out[i][c] == 0x3Cu);
                    }
                }
            }

            // (5) Lost source with nullptr out_src_ptrs[l] MUST return InvalidArgument cleanly
            //     AND roll back workspace + decoder state without modifying any output sentinel!
            if (keep_src.size() < K) {
                std::fill(lost_buf.begin(), lost_buf.end(), uint8_t{0x7Du});
                for (uint32_t i = 0u; i < K; ++i) {
                    if (is_kept[i] == 0u) {
                        lost_out[i] = nullptr;
                        break;
                    }
                }
                dec_ws.reset();
                const size_t used_before = dec_ws.used();
                REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(),
                                         static_cast<uint32_t>(ids.size()), lost_out.data(),
                                         dec_ws, pfn_dec, cfg) == Status::InvalidArgument);
                REQUIRE(dec_ws.used() == used_before);
                REQUIRE(!dec.initialized());
                REQUIRE(!dec.can_decode());
                REQUIRE(dec.last_stats().regime == FountainDecodeRegime::None);
                for (uint8_t b : lost_buf) {
                    REQUIRE(b == 0x7Du);
                }
            }
        }
    };

    // 12a. All 7 regimes + all 3 tiers + odd S via borrowed decode_block() (with aliasing & nullptr checks).
    {
        FountainConfig def{};

        // ZeroLoss (K=64, odd S=137)
        {
            std::vector<uint32_t> keep(64u);
            std::iota(keep.begin(), keep.end(), 0u);
            run_borrowed_vs_staged(64u, 137u, keep, {}, def,
                                   FountainDecodeRegime::ZeroLoss, Tier::Tier8,
                                   {}, {}, true, 0x12A00001ull);
        }

        // RegA_Direct (odd S=137 + 4B-aligned zero-copy direct_wire_out for e0=1 & e0=8 at K=1024, S=1408)
        {
            std::vector<uint32_t> keep, ridx;
            for (uint32_t i = 8u; i < 128u; ++i) keep.push_back(i);
            for (uint32_t i = 0u; i < 8u; ++i) ridx.push_back(i * 3u);
            run_borrowed_vs_staged(128u, 137u, keep, ridx, def,
                                   FountainDecodeRegime::RegimeA_Direct, Tier::Tier8,
                                   {}, {}, true, 0x12A00002ull);

            for (uint32_t e_dir : {1u, 8u}) {
                std::vector<uint32_t> k1024, r1024;
                for (uint32_t i = e_dir; i < 1024u; ++i) k1024.push_back(i);
                for (uint32_t i = 0u; i < e_dir; ++i) r1024.push_back(i);
                run_borrowed_vs_staged(1024u, 1408u, k1024, r1024, def,
                                       FountainDecodeRegime::RegimeA_Direct, Tier::Tier16,
                                       {}, {}, true, 0x12A00080ull ^ e_dir);
            }
        }

        // RegA_Residual 1-block & 2-block (Tier8 odd S=137 & Tier16 K=1024 S=1408/1409) & num_sys==0
        {
            FountainConfig res_cfg{};
            res_cfg.direct_cauchy_max_erasures = 8u;
            res_cfg.residual_fastpath_max_erasures = 128u;
            // 2-block Tier 8 (K=128, e0=40 split across blk 1 & blk 2? Actually blk 1 = 0..127, blk 2 = 128..255 -> Tier16)
            std::vector<uint32_t> keep, ridx;
            for (uint32_t i = 40u; i < 128u; ++i) keep.push_back(i);
            for (uint32_t i = 0u; i < 20u; ++i) ridx.push_back(i);
            for (uint32_t i = 0u; i < 20u; ++i) ridx.push_back(128u + i);
            run_borrowed_vs_staged(128u, 137u, keep, ridx, res_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier16,
                                   {}, {}, true, 0x12A00003ull);

            // num_sys == 0 (100% loss, K=64, e0=64, 2 blocks, odd S=137 AND even S=1408)
            std::vector<uint32_t> ridx64;
            for (uint32_t i = 0u; i < 32u; ++i) ridx64.push_back(i);
            for (uint32_t i = 0u; i < 32u; ++i) ridx64.push_back(64u + i);
            run_borrowed_vs_staged(64u, 137u, {}, ridx64, res_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier8,
                                   {}, {}, true, 0x12A00004ull);
            run_borrowed_vs_staged(64u, 1408u, {}, ridx64, res_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier8,
                                   {}, {}, true, 0x12A00005ull);
        }

        // FastFullCoset (K=1, 2, 16, 1024; odd S & even S; Tier 1/2/3; both direct_wire & staged Dual-Group)
        {
            FountainConfig fc_cfg{};
            fc_cfg.direct_cauchy_max_erasures = 0u;
            fc_cfg.residual_fastpath_max_erasures = 0u;
            for (size_t s : {size_t{1u}, size_t{3u}, size_t{13u}}) {
                run_borrowed_vs_staged(1u, s, {}, {0u}, fc_cfg,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier8,
                                       {}, {}, true, 0x12A00010ull ^ s);
                run_borrowed_vs_staged(1u, s, {}, {0xFFFFFFFEu}, fc_cfg,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                       {}, {}, true, 0x12A00020ull ^ s);
                run_borrowed_vs_staged(2u, s, {}, {0u, 1u}, fc_cfg,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier8,
                                       {}, {}, true, 0x12A00030ull ^ s);
            }
            std::vector<uint32_t> full16(16u);
            std::iota(full16.begin(), full16.end(), 0u);
            run_borrowed_vs_staged(16u, 137u, {}, full16, fc_cfg,
                                   FountainDecodeRegime::RegimeB_Dense, Tier::Tier8,
                                   {}, {}, true, 0x12A00040ull);
            std::vector<uint32_t> full1024(1024u);
            std::iota(full1024.begin(), full1024.end(), 0u);
            run_borrowed_vs_staged(1024u, 1408u, {}, full1024, def,
                                   FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                   {}, {}, true, 0x12A00041ull);
            run_borrowed_vs_staged(1024u, 1409u, {}, full1024, def,
                                   FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                   {}, {}, true, 0x12A00042ull);
        }

        // RegB_Dense across ALL 3 tiers (Tier8, Dual-Group Tier16, Tier32) + odd S sweep
        {
            FountainConfig regb_cfg{};
            regb_cfg.direct_cauchy_max_erasures = 0u;
            regb_cfg.residual_fastpath_max_erasures = 0u;

            // Tier 8 (K=128, e0=64, blk 1)
            std::vector<uint32_t> keep128, ridx64;
            for (uint32_t i = 0u; i < 128u; i += 2u) keep128.push_back(i);
            for (uint32_t i = 0u; i < 64u; ++i) ridx64.push_back(i * 2u);
            run_borrowed_vs_staged(128u, 137u, keep128, ridx64, regb_cfg,
                                   FountainDecodeRegime::RegimeB_Dense, Tier::Tier8,
                                   {}, {}, true, 0x12A00050ull);

            // Tier 32 (K=128, e0=64, blk 600 -> coord >= 76800)
            std::vector<uint32_t> ridx64_t3;
            for (uint32_t i = 0u; i < 64u; ++i) ridx64_t3.push_back(600u * 128u + i * 2u);
            run_borrowed_vs_staged(128u, 137u, keep128, ridx64_t3, regb_cfg,
                                   FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                   {}, {}, true, 0x12A00051ull);

            // Odd S guard sweep across Tier 1, Dual-Group Tier 2, and Tier 3
            const size_t odd_sizes[] = {1u, 2u, 3u, 5u, 7u, 15u, 16u, 17u, 31u, 32u, 33u,
                                        63u, 64u, 65u, 1407u, 1408u, 1409u};
            std::vector<uint32_t> k64_keep, r32_t1, r32_t2, r32_t3;
            for (uint32_t i = 0u; i < 64u; i += 2u) k64_keep.push_back(i);
            for (uint32_t i = 0u; i < 32u; ++i) {
                r32_t1.push_back(i);
                r32_t2.push_back(5u * 64u + i);
                r32_t3.push_back(1100u * 64u + i);
            }
            for (size_t s : odd_sizes) {
                run_borrowed_vs_staged(64u, s, k64_keep, r32_t1, regb_cfg,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier8,
                                       {}, {}, false, 0x12A01000ull ^ s);
                run_borrowed_vs_staged(64u, s, k64_keep, r32_t2, regb_cfg,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                       {}, {}, false, 0x12A02000ull ^ s);
                run_borrowed_vs_staged(64u, s, k64_keep, r32_t3, regb_cfg,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier32,
                                       {}, {}, false, 0x12A03000ull ^ s);
            }
        }

        // RegC_Sparse & RegBC_Hybrid via borrowed decode_block() (verifying materialize_borrowed_planes!)
        {
            std::vector<uint32_t> keep128, sp64;
            for (uint32_t i = 64u; i < 128u; ++i) keep128.push_back(i);
            for (uint32_t i = 0u; i < 64u; ++i) sp64.push_back(5000000u + i * 257u);
            run_borrowed_vs_staged(128u, 137u, keep128, sp64, def,
                                   FountainDecodeRegime::RegimeC_Sparse, Tier::Tier32,
                                   {}, {}, true, 0x12A00060ull);

            std::vector<uint32_t> keep256, hyb100;
            for (uint32_t i = 100u; i < 256u; ++i) keep256.push_back(i);
            for (uint32_t i = 0u; i < 80u; ++i) hyb100.push_back(i);
            for (uint32_t i = 0u; i < 20u; ++i) hyb100.push_back(70000u + i * 513u);
            run_borrowed_vs_staged(256u, 137u, keep256, hyb100, def,
                                   FountainDecodeRegime::RegimeBC_Hybrid, Tier::Tier32,
                                   {}, {}, true, 0x12A00061ull);
        }
    }

    // 12b. Odd-S 0xFF slack poisoning + surplus eviction (Knuth Alg R tier downgrade) +
    //      error contracts + recovery reuse + post-decode_block staged-API guard!
    {
        const uint32_t K = 64u;
        const size_t S = 137u;
        const size_t aligned_s = align_up(S, size_t{4u});
        REQUIRE(aligned_s == 140u);

        BlockFixture fx;
        fx.init(K, S, 0x12B00001ull);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        // Emit 32 Tier-3 repairs, 32 Tier-2 repairs, and 32 Tier-1 repairs!
        const uint32_t n_each = 32u;
        std::vector<uint32_t> ridx;
        for (uint32_t i = 0u; i < n_each; ++i) ridx.push_back(70000u + i);  // Tier 3
        for (uint32_t i = 0u; i < n_each; ++i) ridx.push_back(5u * 64u + i);  // Tier 2
        for (uint32_t i = 0u; i < n_each; ++i) ridx.push_back(i);  // Tier 1

        std::vector<uint8_t> rep_buf(ridx.size() * aligned_s, 0xFFu);
        std::vector<uint8_t*> rep_ptrs(ridx.size());
        for (size_t i = 0u; i < ridx.size(); ++i) rep_ptrs[i] = rep_buf.data() + i * aligned_s;
        Workspace set_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, static_cast<uint32_t>(ridx.size())));
        REQUIRE(enc.emit_repair_set(ridx.data(), static_cast<uint32_t>(ridx.size()), rep_ptrs.data(), set_ws) == Status::Ok);

        // Poison trailing [S, aligned_s) slack bytes with 0xFF on surviving sources AND Tier-1 repairs!
        std::vector<uint8_t> poisoned_src(32u * aligned_s, 0xFFu);
        for (uint32_t i = 0u; i < 32u; ++i) {
            std::memcpy(poisoned_src.data() + i * aligned_s, fx.src_ptrs[i], S);
        }
        for (uint32_t i = 0u; i < n_each; ++i) {
            for (size_t b = S; b < aligned_s; ++b) {
                rep_ptrs[2u * n_each + i][b] = 0xFFu;
            }
        }

        // Feed 32 poisoned-slack sources + 32 Tier-3 + 32 Tier-2 + 32 Tier-1 (128 > K=64 ->
        // triggers Knuth Alg R eviction & tier downgrade Tier32 -> Tier16 -> Tier8!).
        std::vector<uint32_t> ids;
        std::vector<const uint8_t*> ptrs;
        std::vector<size_t> lens;
        for (uint32_t i = 0u; i < 32u; ++i) {
            ids.push_back(i);
            ptrs.push_back(poisoned_src.data() + i * aligned_s);
            lens.push_back(aligned_s);  // aligned_s with 0xFF slack!
        }
        for (size_t i = 0u; i < ridx.size(); ++i) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
            ids.push_back(pid);
            ptrs.push_back(rep_ptrs[i]);
            lens.push_back(aligned_s);  // aligned_s even on Tier-1 repairs with 0xFF slack!
        }

        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
        FountainDecoder dec;
        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x00u);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

        // Test error paths first (NeedMorePackets, DuplicatePacket, InvalidSize, CapacityExceeded)
        // verifying transactional rollback (ws.used() rewound, !initialized(), !can_decode(), untouched sentinels):
        std::fill(out.begin(), out.end(), uint8_t{0xA5u});
        dec_ws.reset();
        REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(),
                                 K - 1u, out_ptrs.data(), dec_ws) == Status::NeedMorePackets);
        REQUIRE(dec_ws.used() == 0u);
        REQUIRE(!dec.initialized());
        REQUIRE(!dec.can_decode());
        for (uint8_t b : out) REQUIRE(b == 0xA5u);

        {
            std::vector<uint32_t> dup_ids = {0u, 0u};
            std::vector<const uint8_t*> dup_ptrs = {ptrs[0], ptrs[0]};
            std::vector<size_t> dup_lens = {S, S};
            dec_ws.reset();
            REQUIRE(dec.decode_block(K, S, dup_ids.data(), dup_ptrs.data(), dup_lens.data(),
                                     2u, out_ptrs.data(), dec_ws) == Status::DuplicatePacket);
            REQUIRE(dec_ws.used() == 0u);
            REQUIRE(!dec.initialized());
        }
        {
            std::vector<uint32_t> bad_ids = {0u};
            std::vector<const uint8_t*> bad_ptrs = {ptrs[0]};
            std::vector<size_t> bad_lens = {S - 1u};
            dec_ws.reset();
            REQUIRE(dec.decode_block(K, S, bad_ids.data(), bad_ptrs.data(), bad_lens.data(),
                                     1u, out_ptrs.data(), dec_ws) == Status::InvalidSize);
            REQUIRE(dec_ws.used() == 0u);
            REQUIRE(!dec.initialized());
        }
        {
            const uint32_t K3 = 3u;  // T=4 -> max valid repair pid = 0xFFFFFFFE (0xFFFFFFFF is coord 2^32!)
            const uint32_t oob_id = 0xFFFFFFFFu;
            const uint8_t* p = ptrs[0];
            uint8_t o3[3][140]{};
            uint8_t* o3_ptrs[3] = {o3[0], o3[1], o3[2]};
            Workspace ws3(FountainDecoder::required_workspace_bytes(K3, S));
            REQUIRE(dec.decode_block(K3, S, &oob_id, &p, nullptr, 1u, o3_ptrs, ws3) ==
                    Status::CapacityExceeded);
            REQUIRE(ws3.used() == 0u);
            REQUIRE(!dec.initialized());
        }

        // Test pre-reset() AND post-reset() decode_block() failures starting from an ALREADY-DECODED
        // ready staged decoder with non-zero counts, non-None stats, non-default config, and a
        // NONZERO workspace mark -> verify EVERY failure rewinds ws back to the exact nonzero mark,
        // resets decoder to uninitialized with zeroed counts/stats & default config(), and leaves
        // caller output sentinels + prefix guard bytes 100% untouched!
        {
            FountainConfig custom_cfg{};
            custom_cfg.direct_cauchy_max_erasures = 12u;
            Workspace ready_ws(FountainDecoder::required_workspace_bytes(K, S, custom_cfg) + 1024u);
            std::vector<uint8_t> ready_out(static_cast<size_t>(K) * S, 0u);
            std::vector<uint8_t*> ready_out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                ready_out_ptrs[i] = ready_out.data() + static_cast<size_t>(i) * S;
            }
            auto make_ready_decoder = [&]() {
                ready_ws.reset();
                REQUIRE(dec.reset(K, S, ready_ws, custom_cfg) == Status::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
                }
                REQUIRE(dec.decode(ready_out_ptrs.data()) == Status::Ok);
                REQUIRE(dec.initialized());
                REQUIRE(dec.can_decode());
                REQUIRE(dec.source_count() == K);
                REQUIRE(dec.received_count() == K);
                REQUIRE(dec.last_stats().regime == FountainDecodeRegime::ZeroLoss);
                REQUIRE(dec.last_stats().k == K);
                REQUIRE(dec.last_stats().domain_t == next_pow2(K));
                REQUIRE(dec.config().direct_cauchy_max_erasures == 12u);
            };
            auto assert_fully_rolled_back = [&]() {
                REQUIRE(!dec.initialized());
                REQUIRE(!dec.can_decode());
                REQUIRE(dec.source_count() == 0u);
                REQUIRE(dec.received_count() == 0u);
                REQUIRE(dec.last_stats().regime == FountainDecodeRegime::None);
                REQUIRE(dec.last_stats().k == 0u);
                REQUIRE(dec.last_stats().domain_t == 0u);
                REQUIRE(dec.config().direct_cauchy_max_erasures == FountainConfig::kAutoThreshold);
            };

            Workspace scratch_test_ws(FountainDecoder::required_workspace_bytes(K, S) + 4096u);
            // Reserve a nonzero prefix in scratch_test_ws so rewind verifies exact nonzero mark!
            auto* prefix_guard = scratch_test_ws.alloc<uint8_t>(256u);
            REQUIRE(prefix_guard != nullptr);
            std::memset(prefix_guard, 0x5Eu, 256u);
            const size_t nonzero_mark = scratch_test_ws.used();
            REQUIRE(nonzero_mark >= 256u);

            // (a) Early pre-reset() failure: out_src_ptrs == nullptr from a ready decoded decoder!
            make_ready_decoder();
            REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(), K, nullptr,
                                     scratch_test_ws) == Status::InvalidArgument);
            REQUIRE(scratch_test_ws.used() == nonzero_mark);
            assert_fully_rolled_back();

            // (b) reset() failure (WorkspaceTooSmall) from a ready decoded decoder!
            make_ready_decoder();
            Workspace tiny_ws(64u);
            auto* tiny_pref = tiny_ws.alloc<uint8_t>(16u);
            REQUIRE(tiny_pref != nullptr);
            const size_t tiny_mark = tiny_ws.used();
            std::fill(out.begin(), out.end(), uint8_t{0xA5u});
            REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(), K, out_ptrs.data(),
                                     tiny_ws) == Status::WorkspaceTooSmall);
            REQUIRE(tiny_ws.used() == tiny_mark);
            assert_fully_rolled_back();
            for (uint8_t b : out) REQUIRE(b == 0xA5u);

            // (c) Post-reset() failure (NeedMorePackets) from a ready decoded decoder on nonzero_mark!
            make_ready_decoder();
            std::fill(out.begin(), out.end(), uint8_t{0xA5u});
            REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(), K - 1u,
                                     out_ptrs.data(), scratch_test_ws, {}, custom_cfg) ==
                    Status::NeedMorePackets);
            REQUIRE(scratch_test_ws.used() == nonzero_mark);
            assert_fully_rolled_back();
            for (uint8_t b : out) REQUIRE(b == 0xA5u);
            for (size_t i = 0u; i < 256u; ++i) REQUIRE(prefix_guard[i] == 0x5Eu);
        }

        // Cross-tier 0xFF slack-poisoning verification:
        // (i) Asymmetric K=2, S=1 borrowed decode_block() across Tier-2 (coord=256) AND Tier-3
        //     (coord=65536 and coord=1<<24 where x=u*v directly maps 4th-byte p*u*v onto byte 0!),
        //     testing BOTH all-slack poison {0xA3,0xFF,0xFF,0xFF} AND 4th-byte-only {0xA3,0,0,0xFF}
        //     under BOTH genuine RegimeA_Direct AND genuine RegimeB_Dense!
        {
            const uint32_t K2 = 2u;
            const size_t S1 = 1u;
            const uint8_t poison_patterns[2][4] = {
                {0xA3u, 0xFFu, 0xFFu, 0xFFu},  // All 3 slack bytes [1..4) poisoned
                {0xA3u, 0x00u, 0x00u, 0xFFu},  // 4th byte [3] only (hits byte 0 at coord = 1<<24!)
            };
            const uint8_t src1_raw[1] = {0x5Cu};
            const uint8_t* s2_ptrs[2] = {poison_patterns[0], src1_raw};

            Workspace e2_ws(FountainEncoder::required_workspace_bytes(K2, S1));
            FountainEncoder enc2;
            REQUIRE(enc2.reset(K2, S1, e2_ws) == Status::Ok);
            REQUIRE(enc2.encode_block(s2_ptrs) == Status::Ok);

            Workspace d2_ws(FountainDecoder::required_workspace_bytes(K2, S1));
            FountainDecoder dec2;
            Workspace em2_ws(FountainEncoder::required_emit_scratch_bytes(K2, S1));
            for (uint32_t target_coord : {256u, 65536u, (uint32_t{1u} << 24u)}) {
                const uint32_t ridx2 = target_coord - 2u;  // T=2 -> coord = 2 + ridx2
                uint8_t rep_wire[4]{};
                size_t rw = 0u;
                em2_ws.reset();
                REQUIRE(enc2.emit_repair(ridx2, rep_wire, em2_ws, &rw) == Status::Ok);
                REQUIRE(rw == 4u);

                for (uint32_t pat = 0u; pat < 2u; ++pat) {
                    // Test BOTH genuine RegimeA_Direct AND genuine forced RegimeB_Dense!
                    for (uint32_t mode = 0u; mode < 2u; ++mode) {
                        FountainConfig c2{};
                        c2.direct_cauchy_max_erasures =
                            (mode == 0u) ? FountainConfig::kAutoThreshold : uint32_t{0u};
                        c2.residual_fastpath_max_erasures = 0u;
                        if (mode == 1u) {
                            c2.dense_block_min_packets = 1u;
                        }
                        const uint32_t pids2[2] = {0u, FountainEncoder::repair_packet_id(K2, ridx2)};
                        const uint8_t* pptrs2[2] = {poison_patterns[pat], rep_wire};
                        const size_t plens2[2] = {4u, 4u};  // source 0 passed with 4B length + slack!
                        uint8_t o0[16], o1[16];
                        std::memset(o0, 0xA5, sizeof(o0));
                        std::memset(o1, 0xA5, sizeof(o1));
                        uint8_t* optrs2[2] = {o0, o1};
                        d2_ws.reset();
                        REQUIRE(dec2.decode_block(K2, S1, pids2, pptrs2, plens2, 2u, optrs2, d2_ws,
                                                  {}, c2) == Status::Ok);
                        REQUIRE(dec2.last_stats().active_tier ==
                                ((target_coord >= 65536u) ? Tier::Tier32 : Tier::Tier16));
                        REQUIRE(dec2.last_stats().regime ==
                                ((mode == 0u) ? FountainDecodeRegime::RegimeA_Direct
                                              : FountainDecodeRegime::RegimeB_Dense));
                        REQUIRE(o0[0] == poison_patterns[pat][0]);
                        REQUIRE(o1[0] == src1_raw[0]);
                        for (size_t c = 1u; c < sizeof(o0); ++c) {
                            REQUIRE(o0[c] == 0xA5u);
                            REQUIRE(o1[c] == 0xA5u);
                        }
                    }
                }
            }
        }

        // (ii) Multi-packet K=64, S=137 cross-tier 0xFF slack-poisoning (sentinel-refilled per tier!)
        for (uint32_t hi_tier_off : {uint32_t{n_each}, uint32_t{0u}}) {
            std::vector<uint32_t> m_ids;
            std::vector<const uint8_t*> m_ptrs;
            std::vector<size_t> m_lens;
            for (uint32_t i = 0u; i < 32u; ++i) {
                m_ids.push_back(i);
                m_ptrs.push_back(poisoned_src.data() + i * aligned_s);
                m_lens.push_back(aligned_s);  // 0xFF slack!
            }
            // 16 Tier-1 repairs (with 0xFF slack!) + 16 Tier-2 or Tier-3 repairs!
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t pid1 = FountainEncoder::repair_packet_id(K, ridx[2u * n_each + i]);
                m_ids.push_back(pid1);
                m_ptrs.push_back(rep_ptrs[2u * n_each + i]);
                m_lens.push_back(aligned_s);
                const uint32_t pid_hi = FountainEncoder::repair_packet_id(K, ridx[hi_tier_off + i]);
                m_ids.push_back(pid_hi);
                m_ptrs.push_back(rep_ptrs[hi_tier_off + i]);
                m_lens.push_back(aligned_s);
            }
            std::fill(out.begin(), out.end(), uint8_t{0xA5u});
            dec_ws.reset();
            REQUIRE(dec.decode_block(K, S, m_ids.data(), m_ptrs.data(), m_lens.data(),
                                     static_cast<uint32_t>(m_ids.size()), out_ptrs.data(),
                                     dec_ws) == Status::Ok);
            REQUIRE(dec.last_stats().active_tier ==
                    ((hi_tier_off == 0u) ? Tier::Tier32 : Tier::Tier16));
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }

        // Descending surplus heap stress (4*K = 256 strictly descending repairs -> O(log K) rep_heap!):
        // verified in BOTH decode_block() AND staged add_packet()+decode()!
        {
            const uint32_t n_desc = 4u * K;
            std::vector<uint32_t> desc_ridx(n_desc);
            for (uint32_t i = 0u; i < n_desc; ++i) {
                // Descending from Tier 3 (70000+) -> Tier 2 (500+) -> Tier 1 (0..63)
                if (i < K) {
                    desc_ridx[i] = 70000u + (K - 1u - i);
                } else if (i < 3u * K) {
                    desc_ridx[i] = 400u + (3u * K - 1u - i);
                } else {
                    desc_ridx[i] = (4u * K - 1u - i);
                }
            }
            std::vector<uint8_t> d_rep(static_cast<size_t>(n_desc) * aligned_s, 0xFFu);
            std::vector<uint8_t*> d_rptrs(n_desc);
            for (uint32_t i = 0u; i < n_desc; ++i) d_rptrs[i] = d_rep.data() + i * aligned_s;
            Workspace d_set_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, n_desc));
            REQUIRE(enc.emit_repair_set(desc_ridx.data(), n_desc, d_rptrs.data(), d_set_ws) ==
                    Status::Ok);

            std::vector<uint32_t> d_ids(n_desc);
            std::vector<const uint8_t*> d_ptrs(n_desc);
            std::vector<size_t> d_lens(n_desc);
            for (uint32_t i = 0u; i < n_desc; ++i) {
                d_ids[i] = FountainEncoder::repair_packet_id(K, desc_ridx[i]);
                d_ptrs[i] = d_rptrs[i];
                d_lens[i] = FountainEncoder::packet_wire_bytes(S, K, d_ids[i]);
            }

            // (a) Borrowed decode_block() with 4*K descending repairs -> evicts down to Tier 1!
            dec_ws.reset();
            REQUIRE(dec.decode_block(K, S, d_ids.data(), d_ptrs.data(), d_lens.data(),
                                     n_desc, out_ptrs.data(), dec_ws) == Status::Ok);
            REQUIRE(dec.last_stats().active_tier == Tier::Tier8);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }

            // (b) Staged add_packet() + decode() with 4*K descending repairs -> evicts down to Tier 1!
            dec_ws.reset();
            REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
            for (uint32_t i = 0u; i < n_desc; ++i) {
                REQUIRE(dec.add_packet(d_ids[i], d_ptrs[i], d_lens[i]) == Status::Ok);
            }
            REQUIRE(dec.active_tier() == Tier::Tier8);
            REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
            REQUIRE(dec.last_stats().active_tier == Tier::Tier8);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }

        // Now run the full 128-packet surplus-eviction + 0xFF-slack decode_block()!
        dec_ws.reset();
        REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(),
                                 static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                                 dec_ws) == Status::Ok);
        // Active tier MUST have downgraded cleanly to Tier8 after evicting Tier32/Tier16!
        REQUIRE(dec.last_stats().active_tier == Tier::Tier8);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }

        // Post-borrowed decode_block() guard: can_decode() MUST be false, and calling
        // add_packet() or decode() without reset() MUST return Status::InvalidArgument
        // (planes were intentionally unpopulated, while diagnostics remain inspectable!).
        REQUIRE(!dec.can_decode());
        REQUIRE(dec.initialized());
        REQUIRE(dec.received_count() >= K);
        REQUIRE(dec.add_packet(FountainEncoder::repair_packet_id(K, 500u), rep_ptrs[n_each], aligned_s) ==
                Status::InvalidArgument);
        REQUIRE(dec.decode(out_ptrs.data()) == Status::InvalidArgument);

        // Calling reset() restores full staged add_packet() + decode() functionality!
        dec_ws.reset();
        REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(dec.add_packet(i, fx.src_ptrs[i], S) == Status::Ok);
        }
        REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }
    }

    // 12b2. Cross-survivor overlap ({A, B} -> {B, A}, cyclic K-rotation, partial self-overlap)
    //       in ZeroLoss AND e0 > 0 (both serial and parallel ThreadPool(4))!
    {
        // (i) ZeroLoss K=2 swap: out = {B, A}
        {
            const uint32_t K = 2u;
            const size_t S = 137u;
            BlockFixture fx;
            fx.init(K, S, 0x12B20001ull);
            std::vector<uint8_t> bufA(fx.src_ptrs[0], fx.src_ptrs[0] + S);
            std::vector<uint8_t> bufB(fx.src_ptrs[1], fx.src_ptrs[1] + S);
            const uint32_t ids[2] = {0u, 1u};
            const uint8_t* in_ptrs[2] = {bufA.data(), bufB.data()};
            uint8_t* out_ptrs[2] = {bufB.data(), bufA.data()};
            Workspace ws(FountainDecoder::required_workspace_bytes(K, S));
            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, ids, in_ptrs, nullptr, 2u, out_ptrs, ws) == Status::Ok);
            REQUIRE(std::memcmp(out_ptrs[0], fx.src_ptrs[0], S) == 0);
            REQUIRE(std::memcmp(out_ptrs[1], fx.src_ptrs[1], S) == 0);
        }

        // (ii) Parallel K=512 S=1408 cyclic survivor rotation + partial self-overlap (out = in + 1)!
        {
            const uint32_t K = 512u;
            const size_t S = 1408u;
            BlockFixture fx;
            fx.init(K, S, 0x12B20002ull);
            std::vector<uint8_t> slab(static_cast<size_t>(K) * S);
            std::memcpy(slab.data(), fx.src_storage.data(), slab.size());
            std::vector<uint32_t> ids(K);
            std::vector<const uint8_t*> in_ptrs(K);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                ids[i] = i;
                in_ptrs[i] = slab.data() + static_cast<size_t>(i) * S;
                out_ptrs[i] = slab.data() + static_cast<size_t>((i + 1u) % K) * S;
            }
            Workspace ws(FountainDecoder::required_workspace_bytes(K, S, {}, 4u));
            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, ids.data(), in_ptrs.data(), nullptr, K, out_ptrs.data(),
                                     ws, pool.parallel_for_fn()) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }

            // Partial self-overlap: shift every packet right by 1 byte inside one slab!
            std::vector<uint8_t> shift_slab(static_cast<size_t>(K) * S + 16u, 0xEEu);
            std::memcpy(shift_slab.data(), fx.src_storage.data(), static_cast<size_t>(K) * S);
            for (uint32_t i = 0u; i < K; ++i) {
                in_ptrs[i] = shift_slab.data() + static_cast<size_t>(i) * S;
                out_ptrs[i] = shift_slab.data() + static_cast<size_t>(i) * S + 1u;
            }
            ws.reset();
            REQUIRE(dec.decode_block(K, S, ids.data(), in_ptrs.data(), nullptr, K, out_ptrs.data(),
                                     ws, pool.parallel_for_fn()) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }

        // (iii) Mixed-loss (e0 > 0) survivor-swap + lost-row egress across BOTH direct-wire RegB_Dense
        //       AND staged-fallback RegBC_Hybrid (pack_lost_outputs + copy_borrowed_survivors)!
        for (bool hybrid : {false, true}) {
            const uint32_t K = 256u;
            const size_t S = 1409u;  // odd S!
            const uint32_t e0 = 100u;
            const uint32_t num_sys = K - e0;
            BlockFixture fx;
            fx.init(K, S, hybrid ? 0x12B20010ull : 0x12B20011ull);

            Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ews) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            std::vector<uint32_t> ridx;
            ridx.reserve(e0);
            if (hybrid) {
                for (uint32_t i = 0u; i < 80u; ++i) ridx.push_back(i);
                for (uint32_t i = 0u; i < 20u; ++i) ridx.push_back(70000u + i * 513u);
            } else {
                for (uint32_t i = 0u; i < e0; ++i) ridx.push_back(i);
            }
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> rep_buf(static_cast<size_t>(e0) * max_w, 0xCCu);
            std::vector<uint8_t*> rptrs(e0);
            for (uint32_t i = 0u; i < e0; ++i) rptrs[i] = rep_buf.data() + static_cast<size_t>(i) * max_w;
            Workspace sws(FountainEncoder::required_emit_set_scratch_bytes(K, S, e0));
            REQUIRE(enc.emit_repair_set(ridx.data(), e0, rptrs.data(), sws) == Status::Ok);

            // Surviving sources live in `surv_slab` and their outputs are cyclically rotated inside
            // `surv_slab`, while lost outputs live in a disjoint `lost_slab`!
            std::vector<uint8_t> surv_slab(static_cast<size_t>(num_sys) * S);
            std::vector<uint8_t> lost_slab(static_cast<size_t>(e0) * S, 0x5Au);
            std::vector<uint32_t> ids;
            std::vector<const uint8_t*> in_ptrs;
            std::vector<size_t> in_lens;
            std::vector<uint8_t*> out_ptrs(K, nullptr);
            for (uint32_t i = 0u; i < num_sys; ++i) {
                const uint32_t m = e0 + i;
                std::memcpy(surv_slab.data() + static_cast<size_t>(i) * S, fx.src_ptrs[m], S);
                ids.push_back(m);
                in_ptrs.push_back(surv_slab.data() + static_cast<size_t>(i) * S);
                in_lens.push_back(S);
                out_ptrs[m] = surv_slab.data() + static_cast<size_t>((i + 1u) % num_sys) * S;
            }
            for (uint32_t a = 0u; a < e0; ++a) {
                const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[a]);
                ids.push_back(pid);
                in_ptrs.push_back(rptrs[a]);
                in_lens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
                out_ptrs[a] = lost_slab.data() + static_cast<size_t>(a) * S;
            }

            FountainConfig dcfg{};
            dcfg.direct_cauchy_max_erasures = 0u;
            dcfg.residual_fastpath_max_erasures = 0u;
            dcfg.parallel_min_work_bytes = 0u;  // Force parallel execution of BOTH survivor-staging passes!
            Workspace dws(FountainDecoder::required_workspace_bytes(K, S, dcfg, 4u));
            FountainDecoder dec;
            REQUIRE(dec.decode_block(K, S, ids.data(), in_ptrs.data(), in_lens.data(), K,
                                     out_ptrs.data(), dws, pool.parallel_for_fn(), dcfg) == Status::Ok);
            REQUIRE(dec.last_stats().regime ==
                    (hybrid ? FountainDecodeRegime::RegimeBC_Hybrid
                            : FountainDecodeRegime::RegimeB_Dense));
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }
    }

#if defined(__linux__)
    // 12b3. OS mmap + mprotect(PROT_NONE) tail guard-page direct-wire overread/overwrite test!
    //       Places EVERY input packet AND EVERY output packet ending at the EXACT last byte before
    //       a PROT_NONE guard page across odd S in {1, 2, 3, 5, 17, 137, 1409} (Tiers 1/2/3)
    //       AND aligned-S RegA_Direct (e0 = 1 & 8, S = 64 & 1408)!
    {
        const size_t pg = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        REQUIRE(pg >= 4096u);
        struct GuardedPool {
            size_t pg = 0u;
            std::vector<void*> maps;
            std::vector<uint8_t*> ptrs;
            GuardedPool() = default;
            GuardedPool(const GuardedPool&) = delete;
            GuardedPool& operator=(const GuardedPool&) = delete;
            GuardedPool(GuardedPool&& o) noexcept
                : pg(o.pg), maps(std::move(o.maps)), ptrs(std::move(o.ptrs)) {
                o.maps.clear();
                o.ptrs.clear();
                o.pg = 0u;
            }
            GuardedPool& operator=(GuardedPool&& o) noexcept {
                if (this != &o) {
                    release();
                    pg = o.pg;
                    maps = std::move(o.maps);
                    ptrs = std::move(o.ptrs);
                    o.maps.clear();
                    o.ptrs.clear();
                    o.pg = 0u;
                }
                return *this;
            }
            void release() noexcept {
                for (void* m : maps) {
                    ::munmap(m, 2u * pg);
                }
                maps.clear();
                ptrs.clear();
            }
            ~GuardedPool() { release(); }
        };
        auto make_guarded_slots = [&](uint32_t count, const std::vector<size_t>& slot_lens) {
            GuardedPool pool_g;
            pool_g.pg = pg;
            pool_g.maps.reserve(count);
            pool_g.ptrs.reserve(count);
            for (uint32_t i = 0u; i < count; ++i) {
                void* mem = ::mmap(nullptr, 2u * pg, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                REQUIRE(mem != MAP_FAILED);
                REQUIRE(::mprotect(static_cast<uint8_t*>(mem) + pg, pg, PROT_NONE) == 0);
                pool_g.maps.push_back(mem);
                pool_g.ptrs.push_back(static_cast<uint8_t*>(mem) + pg - slot_lens[i]);
            }
            return pool_g;
        };

        const size_t guard_sizes[] = {1u, 2u, 3u, 5u, 17u, 137u, 1409u};
        const uint32_t K = 32u;
        FountainConfig regb_cfg{};
        regb_cfg.direct_cauchy_max_erasures = 0u;
        regb_cfg.residual_fastpath_max_erasures = 0u;
        for (size_t s : guard_sizes) {
            BlockFixture fx;
            fx.init(K, s, 0x12B30000ull ^ s);
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, s));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, s, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            // Test Tier 1 (blk 1), Tier 2 Dual-Group (blk 10), and Tier 3 (blk 2100)!
            for (uint32_t blk_base : {0u, 10u * K, 2100u * K}) {
                const uint32_t e0 = 16u;
                std::vector<uint32_t> ridx(e0);
                for (uint32_t i = 0u; i < e0; ++i) ridx[i] = blk_base + i;

                std::vector<size_t> in_lens(K);
                std::vector<uint32_t> ids(K);
                for (uint32_t i = 0u; i < K - e0; ++i) {
                    ids[i] = i;
                    in_lens[i] = s;
                }
                for (uint32_t i = 0u; i < e0; ++i) {
                    const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
                    ids[K - e0 + i] = pid;
                    in_lens[K - e0 + i] = FountainEncoder::packet_wire_bytes(s, K, pid);
                }
                GuardedPool in_pool = make_guarded_slots(K, in_lens);
                for (uint32_t i = 0u; i < K - e0; ++i) {
                    std::memcpy(in_pool.ptrs[i], fx.src_ptrs[i], s);
                }
                std::vector<uint8_t*> rep_dsts(e0);
                for (uint32_t i = 0u; i < e0; ++i) rep_dsts[i] = in_pool.ptrs[K - e0 + i];
                Workspace set_ws(FountainEncoder::required_emit_set_scratch_bytes(K, s, e0));
                REQUIRE(enc.emit_repair_set(ridx.data(), e0, rep_dsts.data(), set_ws) == Status::Ok);

                std::vector<size_t> out_lens(K, s);
                GuardedPool out_pool = make_guarded_slots(K, out_lens);
                std::vector<const uint8_t*> c_in_ptrs(in_pool.ptrs.begin(), in_pool.ptrs.end());

                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, s, regb_cfg));
                FountainDecoder dec;
                REQUIRE(dec.decode_block(K, s, ids.data(), c_in_ptrs.data(), in_lens.data(),
                                         K, out_pool.ptrs.data(), dec_ws, {}, regb_cfg) == Status::Ok);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(std::memcmp(out_pool.ptrs[i], fx.src_ptrs[i], s) == 0);
                }
            }
        }

        // Guarded aligned-S RegA_Direct (e0 = 1 & 8, S = 64 & 1408) -> zero-copy direct_wire_out!
        for (size_t s : {size_t{64u}, size_t{1408u}}) {
            BlockFixture fx;
            fx.init(K, s, 0x12B3D100ull ^ s);
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, s));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, s, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            for (uint32_t e0 : {1u, 8u}) {
                std::vector<uint32_t> ridx(e0);
                for (uint32_t i = 0u; i < e0; ++i) ridx[i] = i;
                std::vector<size_t> in_lens(K, s);
                std::vector<uint32_t> ids(K);
                for (uint32_t i = 0u; i < K - e0; ++i) ids[i] = e0 + i;
                for (uint32_t i = 0u; i < e0; ++i) {
                    ids[K - e0 + i] = FountainEncoder::repair_packet_id(K, ridx[i]);
                }
                GuardedPool in_pool = make_guarded_slots(K, in_lens);
                for (uint32_t i = 0u; i < K - e0; ++i) {
                    std::memcpy(in_pool.ptrs[i], fx.src_ptrs[e0 + i], s);
                }
                std::vector<uint8_t*> rep_dsts(e0);
                for (uint32_t i = 0u; i < e0; ++i) rep_dsts[i] = in_pool.ptrs[K - e0 + i];
                Workspace set_ws(FountainEncoder::required_emit_set_scratch_bytes(K, s, e0));
                REQUIRE(enc.emit_repair_set(ridx.data(), e0, rep_dsts.data(), set_ws) == Status::Ok);

                std::vector<size_t> out_lens(K, s);
                GuardedPool out_pool = make_guarded_slots(K, out_lens);
                std::vector<const uint8_t*> c_in_ptrs(in_pool.ptrs.begin(), in_pool.ptrs.end());

                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, s));
                FountainDecoder dec;
                REQUIRE(dec.decode_block(K, s, ids.data(), c_in_ptrs.data(), in_lens.data(),
                                         K, out_pool.ptrs.data(), dec_ws) == Status::Ok);
                REQUIRE(dec.last_stats().regime == FountainDecodeRegime::RegimeA_Direct);
                for (uint32_t i = 0u; i < K; ++i) {
                    REQUIRE(std::memcmp(out_pool.ptrs[i], fx.src_ptrs[i], s) == 0);
                }
            }
        }
    }
#endif

    // 12c. Direct log-domain Cauchy inverse matrix parity (TRUE GF8 K=128 + GF16 K=1024,
    //      E in {1, 2, 17, 57, 128, 256}, plus E=257 > 256 multi-tile Cauchy fallback) vs RegB_Dense!
    {
        FountainConfig log_cfg{};
        log_cfg.direct_cauchy_max_erasures = 0u;
        log_cfg.residual_fastpath_max_erasures = 300u;
        FountainConfig ref_cfg{};
        ref_cfg.direct_cauchy_max_erasures = 0u;
        ref_cfg.residual_fastpath_max_erasures = 0u;

        // TRUE GF8 (K=128, T=128 -> repair coords 128..255 strictly < 256 -> Tier8!)
        for (uint32_t E : {1u, 2u, 17u, 64u, 128u}) {
            std::vector<uint32_t> keep, ridx;
            for (uint32_t i = E; i < 128u; ++i) keep.push_back(i);
            for (uint32_t i = 0u; i < E; ++i) ridx.push_back(i);
            run_borrowed_vs_staged(128u, 137u, keep, ridx, log_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier8,
                                   {}, {}, false, 0x12C00000ull ^ E);
        }

        // Constrained-arena E <= 256 fallback test (#369 P2 #4): cap Step-3 arena at 24 KiB on
        // E = 128 GF16 (mat_rm needs 32 KiB -> FAILS -> log_mat_scope rewinds -> CauchyBurstWeights
        // + dynamically shrunken run_tiled_cauchy_matmul SUCCEEDS!) + exact rem == 128 B 1x1 tile
        // test (#369 P2 #3)!
        {
            struct ScopedTestCaps {
                ScopedTestCaps() noexcept {
                    detail::fountain_diag_reset();
                    detail::fountain_diag_set_enabled(true);
                }
                ~ScopedTestCaps() noexcept {
                    detail::fountain_set_test_residual_step3_cap(0u);
                    detail::fountain_set_test_cauchy_matmul_cap(0u);
                    detail::fountain_diag_set_enabled(false);
                }
            } cap_guard;

            // (i) E = 128 <= 256 constrained to 24 KiB -> forces log-direct failure -> tiled fallback!
            std::vector<uint32_t> keep128, ridx128;
            for (uint32_t i = 128u; i < 512u; ++i) keep128.push_back(i);
            for (uint32_t i = 0u; i < 128u; ++i) ridx128.push_back(i);
            detail::fountain_diag_reset();
            detail::fountain_set_test_residual_step3_cap(size_t{24u * 1024u});
            run_borrowed_vs_staged(512u, 17u, keep128, ridx128, log_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier16,
                                   {}, {}, false, 0x12C00128ull);
            detail::fountain_set_test_residual_step3_cap(0u);
            REQUIRE(detail::fountain_diag_get(kDiagResidualLogDirect) == 0u);
            REQUIRE(detail::fountain_diag_get(kDiagResidualTiledFallback) == 2u);

            // (ii) Exact rem == 128 B on 64B-aligned cursor -> 1x1 GF32 tile (2 * 64B = 128B) MUST succeed!
            std::vector<uint32_t> keep_t3, ridx_t3;
            for (uint32_t i = 4u; i < 32u; ++i) keep_t3.push_back(i);
            for (uint32_t i = 0u; i < 4u; ++i) ridx_t3.push_back(70000u + i);
            FountainConfig dir_cfg{};
            dir_cfg.direct_cauchy_max_erasures = 8u;
            detail::fountain_set_test_cauchy_matmul_cap(size_t{128u});
            run_borrowed_vs_staged(32u, 16u, keep_t3, ridx_t3, dir_cfg,
                                   FountainDecodeRegime::RegimeA_Direct, Tier::Tier32,
                                   {}, {}, false, 0x12C00128ull ^ 32u);
            detail::fountain_set_test_cauchy_matmul_cap(0u);
        }

        // E = 257 > 256 (K=512, S=17): bypasses log-direct (E > 256) AND exceeds kMaxCauchyTileElems
        // (257^2 = 66,049 > 65,536), genuinely exercising 2D multi-tile run_tiled_cauchy_matmul!
        {
            std::vector<uint32_t> keep, ridx;
            for (uint32_t i = 257u; i < 512u; ++i) keep.push_back(i);
            for (uint32_t i = 0u; i < 200u; ++i) ridx.push_back(i);
            for (uint32_t i = 0u; i < 57u; ++i) ridx.push_back(512u + i);
            run_borrowed_vs_staged(512u, 17u, keep, ridx, log_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier16,
                                   {}, {}, true, 0x12C00257ull);
        }

        // GF16 (K=1024, S=1408, E in {1, 2, 17, 57, 128, 256} — 1-block & 2-block)
        // plus cross-check against forced RegB_Dense (ref_cfg)!
        for (uint32_t E : {1u, 2u, 17u, 57u, 128u, 256u}) {
            std::vector<uint32_t> keep, ridx;
            for (uint32_t i = E; i < 1024u; ++i) keep.push_back(i);
            for (uint32_t i = 0u; i < E; ++i) ridx.push_back(i);
            run_borrowed_vs_staged(1024u, 1408u, keep, ridx, log_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier16,
                                   {}, {}, false, 0x12C10000ull ^ E);
            if (E == 57u || E == 256u) {
                run_borrowed_vs_staged(1024u, 1408u, keep, ridx, ref_cfg,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                       {}, {}, false, 0x12C10000ull ^ E);
            }
        }
    }

    // 12d. K=1024 S=1408B (5% e0=57, 50% e0=507, exact 16-vs-17 leaf-occupancy boundary,
    //      forced full-stride Pure-B wave) & K=4096 S=1408B 50%: identical wire replay across ALL
    //      host ISAs AND asymmetric T_enc != T_dec (4T -> 1T, 1T -> 4T)!
    {
        const IsaLevel all_isas[] = {
            IsaLevel::Scalar, IsaLevel::Neon, IsaLevel::Ssse3, IsaLevel::Avx128,
            IsaLevel::Avx2, IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni,
        };
        const uint32_t K = 1024u;
        const size_t S = 1408u;

        // Exact 16-vs-17 16-row leaf-occupancy boundary at T = 1024 (64 leaves -> 16*4<=64 vs 17*4>64)
        // + forced full-stride Pure-B wave with explicit dispatch-counter observability (#369 P2 #7)!
        FountainConfig forced_regb{};
        forced_regb.direct_cauchy_max_erasures = 0u;
        forced_regb.residual_fastpath_max_erasures = 0u;
        {
            struct ScopedDiag {
                ScopedDiag() noexcept {
                    detail::fountain_diag_reset();
                    detail::fountain_diag_set_enabled(true);
                }
                ~ScopedDiag() noexcept { detail::fountain_diag_set_enabled(false); }
            } diag_guard;

            FountainConfig leaf_regb = forced_regb;
            leaf_regb.dense_block_min_packets = 1u;
            for (uint32_t num_leaves : {16u, 17u}) {
                std::vector<uint8_t> is_lost(K, 0u);
                std::vector<uint32_t> keep_l, ridx_l;
                for (uint32_t lf = 0u; lf < num_leaves; ++lf) {
                    is_lost[lf * 16u + (lf & 15u)] = 1u;
                    ridx_l.push_back(lf);
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    if (!is_lost[i]) keep_l.push_back(i);
                }
                detail::fountain_diag_reset();
                run_borrowed_vs_staged(K, S, keep_l, ridx_l, leaf_regb,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                       {}, {}, false, 0x12D16170ull ^ num_leaves);
                REQUIRE(detail::fountain_diag_get(kDiagRegbCompact) == 2u);
                REQUIRE(detail::fountain_diag_get(kDiagRegbFullStride) == 0u);
                if (num_leaves == 16u) {
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFftTargets) == 2u);
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFullFft) == 0u);
                } else {
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFftTargets) == 0u);
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFullFft) == 2u);
                }
            }

            // Forced full-stride Pure-B (prefer_block_wave == true: S=64, 2 dense blocks, 4T, min_work=0)
            FountainConfig wave_cfg = forced_regb;
            wave_cfg.parallel_min_work_bytes = 0u;
            std::vector<uint32_t> keep_w, ridx_w;
            for (uint32_t i = 0u; i < K; i += 2u) keep_w.push_back(i);
            for (uint32_t i = 0u; i < 256u; ++i) ridx_w.push_back(i);
            for (uint32_t i = 0u; i < 256u; ++i) ridx_w.push_back(K + i);
            detail::fountain_diag_reset();
            run_borrowed_vs_staged(K, 64u, keep_w, ridx_w, wave_cfg,
                                   FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                   pool.parallel_for_fn(), pool.parallel_for_fn(), true,
                                   0x12D0B10Cull);
            REQUIRE(detail::fountain_diag_get(kDiagRegbFullStride) == 4u);
            REQUIRE(detail::fountain_diag_get(kDiagRegbCompact) == 0u);
        }

        // Identical wire replay across ALL host ISAs + asymmetric T_enc != T_dec for K=1024 & K=4096!
        FountainConfig def{};
        auto test_identical_wire_across_isas_and_threads =
            [&](uint32_t Kp, size_t Sp, const std::vector<uint32_t>& keep_p,
                const std::vector<uint32_t>& ridx_p, const FountainConfig& cfg_p,
                FountainDecodeRegime exp_reg, uint64_t seed_p) {
                BlockFixture fx;
                fx.init(Kp, Sp, seed_p);
                const uint32_t e0 = static_cast<uint32_t>(ridx_p.size());
                const size_t max_w = FountainEncoder::max_repair_wire_bytes(Sp);

                // Encode ONCE with 1T and ONCE with 4T -> verify bit-exact wire identity (T_enc != T_dec)!
                std::vector<uint8_t> rep_1t(static_cast<size_t>(e0) * max_w, 0xCCu);
                std::vector<uint8_t> rep_4t(static_cast<size_t>(e0) * max_w, 0xDDu);
                std::vector<uint8_t*> rptrs_1t(e0), rptrs_4t(e0);
                for (uint32_t i = 0u; i < e0; ++i) {
                    rptrs_1t[i] = rep_1t.data() + static_cast<size_t>(i) * max_w;
                    rptrs_4t[i] = rep_4t.data() + static_cast<size_t>(i) * max_w;
                }
                {
                    Workspace enc_ws(FountainEncoder::required_workspace_bytes(Kp, Sp, cfg_p));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(Kp, Sp, enc_ws, cfg_p) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                    Workspace sws(FountainEncoder::required_emit_set_scratch_bytes(Kp, Sp, e0, 1u));
                    REQUIRE(enc.emit_repair_set(ridx_p.data(), e0, rptrs_1t.data(), sws) ==
                            Status::Ok);
                }
                {
                    Workspace enc_ws(FountainEncoder::required_workspace_bytes(Kp, Sp, cfg_p));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(Kp, Sp, enc_ws, cfg_p) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pool.parallel_for_fn()) ==
                            Status::Ok);
                    Workspace sws(FountainEncoder::required_emit_set_scratch_bytes(Kp, Sp, e0, 4u));
                    REQUIRE(enc.emit_repair_set(ridx_p.data(), e0, rptrs_4t.data(), sws,
                                                pool.parallel_for_fn()) == Status::Ok);
                }
                for (uint32_t i = 0u; i < e0; ++i) {
                    const size_t wl = FountainEncoder::repair_wire_bytes_for_index(Sp, Kp, ridx_p[i]);
                    REQUIRE(std::memcmp(rptrs_1t[i], rptrs_4t[i], wl) == 0);
                }

                std::vector<uint32_t> ids;
                std::vector<const uint8_t*> ptrs;
                std::vector<size_t> lens;
                for (uint32_t m : keep_p) {
                    ids.push_back(m);
                    ptrs.push_back(fx.src_ptrs[m]);
                    lens.push_back(Sp);
                }
                for (uint32_t i = 0u; i < e0; ++i) {
                    const uint32_t pid = FountainEncoder::repair_packet_id(Kp, ridx_p[i]);
                    ids.push_back(pid);
                    ptrs.push_back(rptrs_4t[i]);  // 4T-encoded wire replayed into ALL ISAs & 1T/4T dec!
                    lens.push_back(FountainEncoder::packet_wire_bytes(Sp, Kp, pid));
                }

                std::vector<uint8_t> out(static_cast<size_t>(Kp) * Sp, 0x5Au);
                std::vector<uint8_t*> out_ptrs(Kp);
                for (uint32_t i = 0u; i < Kp; ++i) {
                    out_ptrs[i] = out.data() + static_cast<size_t>(i) * Sp;
                }
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(Kp, Sp, cfg_p, 4u));
                FountainDecoder dec;

                for (IsaLevel isa : all_isas) {
                    if (!isa_supported(isa)) continue;
                    ScopedIsaOverride guard(isa);
                    REQUIRE(guard.applied());

                    // (a) 4T-encoded wire -> 1T borrowed decode_block() on EVERY host ISA!
                    for (uint32_t i = 0u; i < e0; ++i) {
                        ptrs[keep_p.size() + i] = rptrs_4t[i];
                    }
                    std::fill(out.begin(), out.end(), uint8_t{0x5Au});
                    dec_ws.reset();
                    REQUIRE(dec.decode_block(Kp, Sp, ids.data(), ptrs.data(), lens.data(), Kp,
                                             out_ptrs.data(), dec_ws, {}, cfg_p) == Status::Ok);
                    REQUIRE(dec.last_stats().regime == exp_reg);
                    REQUIRE(dec.last_stats().active_tier == Tier::Tier16);
                    for (uint32_t i = 0u; i < Kp; ++i) {
                        REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], Sp) == 0);
                    }

                    // (b) 1T-encoded wire -> 4T borrowed decode_block() on EVERY host ISA!
                    for (uint32_t i = 0u; i < e0; ++i) {
                        ptrs[keep_p.size() + i] = rptrs_1t[i];
                    }
                    std::fill(out.begin(), out.end(), uint8_t{0xA5u});
                    dec_ws.reset();
                    REQUIRE(dec.decode_block(Kp, Sp, ids.data(), ptrs.data(), lens.data(), Kp,
                                             out_ptrs.data(), dec_ws, pool.parallel_for_fn(),
                                             cfg_p) == Status::Ok);
                    REQUIRE(dec.last_stats().regime == exp_reg);
                    REQUIRE(dec.last_stats().active_tier == Tier::Tier16);
                    for (uint32_t i = 0u; i < Kp; ++i) {
                        REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], Sp) == 0);
                    }
                }
            };

        std::vector<uint32_t> keep_5, ridx_5;
        std::vector<uint8_t> lost_5(K, 0u);
        for (uint32_t i = 0u; i < 57u; ++i) {
            lost_5[(i * 17u + 3u) & 1023u] = 1u;
            ridx_5.push_back(i);
        }
        for (uint32_t i = 0u; i < K; ++i) {
            if (!lost_5[i]) keep_5.push_back(i);
        }

        std::vector<uint32_t> keep_50, ridx_50;
        SplitMix64 rng50(0x12D50500ull);
        std::vector<uint32_t> perm(K);
        std::iota(perm.begin(), perm.end(), 0u);
        for (uint32_t i = K - 1u; i > 0u; --i) {
            std::swap(perm[i], perm[rng50.next_u32() % (i + 1u)]);
        }
        for (uint32_t i = 507u; i < K; ++i) keep_50.push_back(perm[i]);
        std::sort(keep_50.begin(), keep_50.end());
        for (uint32_t i = 0u; i < 507u; ++i) ridx_50.push_back(i);

        std::vector<uint32_t> keep_4k, ridx_4k;
        for (uint32_t i = 0u; i < 4096u; i += 2u) keep_4k.push_back(i);
        for (uint32_t i = 0u; i < 2048u; ++i) ridx_4k.push_back(i);

        test_identical_wire_across_isas_and_threads(K, S, keep_5, ridx_5, def,
                                                    FountainDecodeRegime::RegimeA_Residual,
                                                    0x12D00001ull);
        test_identical_wire_across_isas_and_threads(K, S, keep_5, ridx_5, forced_regb,
                                                    FountainDecodeRegime::RegimeB_Dense,
                                                    0x12D00002ull);
        test_identical_wire_across_isas_and_threads(K, S, keep_50, ridx_50, def,
                                                    FountainDecodeRegime::RegimeB_Dense,
                                                    0x12D00003ull);
        test_identical_wire_across_isas_and_threads(4096u, 1408u, keep_4k, ridx_4k, def,
                                                    FountainDecodeRegime::RegimeB_Dense,
                                                    0x12D04096ull);
    }
}

// ============================================================================
// Test 13: C++20 ByteSpan / ConstByteSpan Helpers & 3-Arg required_workspace_bytes
// ============================================================================

void test_span_helpers_and_workspace_overloads() {
    using namespace serval;
    std::printf("[Test 13] ByteSpan/ConstByteSpan overloads & 3-arg required_workspace_bytes...\n");

    // 13a. Compile-time noexcept guarantees & FountainDecoder 3-arg required_workspace_bytes
    {
        FountainEncoder enc_decl;
        FountainDecoder dec_decl;
        Workspace ws_decl;
        size_t written_decl = 0u;
        static_assert(noexcept(enc_decl.add_source_packet(0u, ConstByteSpan{})));
        static_assert(noexcept(enc_decl.emit_repair(0u, ByteSpan{}, ws_decl)));
        static_assert(noexcept(enc_decl.emit_repair(0u, ByteSpan{}, ws_decl, &written_decl)));
        static_assert(noexcept(dec_decl.add_packet(0u, ConstByteSpan{})));
        static_assert(noexcept(FountainDecoder::required_workspace_bytes(16u, 64u, 4u)));
        static_assert(noexcept(FountainDecoder::required_workspace_bytes(16u, 64u, 4)));
        static_assert(noexcept(FountainDecoder::required_workspace_bytes(16u, 64u, size_t{4u})));
        constexpr auto accepts_req_arg = []<typename U>() constexpr {
            return requires(U x) { FountainDecoder::required_workspace_bytes(16u, 64u, x); };
        };
        static_assert(!accepts_req_arg.template operator()<bool>());
        static_assert(accepts_req_arg.template operator()<int>());
        static_assert(accepts_req_arg.template operator()<uint32_t>());
        static_assert(accepts_req_arg.template operator()<size_t>());
        (void)written_decl;

        for (uint32_t K : {1u, 16u, 256u, 1000u}) {
            for (size_t S : {size_t{1u}, size_t{13u}, size_t{1408u}, size_t{4096u}}) {
                const size_t base_2arg = FountainDecoder::required_workspace_bytes(K, S);
                REQUIRE(base_2arg > 0u);
                REQUIRE(FountainDecoder::required_workspace_bytes(K, S, 0u) == base_2arg);
                REQUIRE(FountainDecoder::required_workspace_bytes(K, S, 1u) == base_2arg);
                REQUIRE(FountainDecoder::required_workspace_bytes(K, S, {}) == base_2arg);

                for (uint32_t nt : {0u, 1u, 2u, 4u, 8u, 64u, 128u, 256u}) {
                    const size_t req_3 = FountainDecoder::required_workspace_bytes(K, S, nt);
                    const size_t req_4 =
                        FountainDecoder::required_workspace_bytes(K, S, FountainConfig{}, nt);
                    REQUIRE(req_3 == req_4);
                    REQUIRE(req_3 >= base_2arg);
                }
            }
        }

        // Verify 1T vs 4T estimates strictly separate at K=256, S=4096 (T>128, simd_bytes=1024,
        // max_slabs=4) AND untyped braced-init `{4u}` / `{}` stays bound to `const FountainConfig&`
        // (1T), never hijacked by the integral max_threads overload!
        {
            const uint32_t K_sep = 256u;
            const size_t S_sep = 4096u;
            const size_t req_1t = FountainDecoder::required_workspace_bytes(K_sep, S_sep, 1u);
            const size_t req_4t = FountainDecoder::required_workspace_bytes(K_sep, S_sep, 4u);
            REQUIRE(req_4t > req_1t);
            REQUIRE(FountainDecoder::required_workspace_bytes(K_sep, S_sep, {4u}) ==
                    FountainDecoder::required_workspace_bytes(K_sep, S_sep, FountainConfig{4u}, 1u));
            REQUIRE(FountainDecoder::required_workspace_bytes(K_sep, S_sep, {4u}) == req_1t);
            REQUIRE(FountainDecoder::required_workspace_bytes(K_sep, S_sep, {4u}) != req_4t);
            REQUIRE(FountainDecoder::required_workspace_bytes(K_sep, S_sep, {}) == req_1t);

            // Signed/wide integral clamping: <= 0 -> 0u (1T), > UINT32_MAX -> UINT32_MAX
            REQUIRE(FountainDecoder::required_workspace_bytes(K_sep, S_sep, -1) == req_1t);
            REQUIRE(FountainDecoder::required_workspace_bytes(
                        K_sep, S_sep, std::numeric_limits<int>::min()) == req_1t);
            REQUIRE(FountainDecoder::required_workspace_bytes(
                        K_sep, S_sep, std::numeric_limits<int64_t>::min()) == req_1t);
            const size_t req_max = FountainDecoder::required_workspace_bytes(
                K_sep, S_sep, FountainConfig{}, std::numeric_limits<uint32_t>::max());
            REQUIRE(req_max >= req_4t);
            REQUIRE(FountainDecoder::required_workspace_bytes(
                        K_sep, S_sep, uint64_t{1u} << 40u) == req_max);
            REQUIRE(FountainDecoder::required_workspace_bytes(
                        K_sep, S_sep, int64_t{1} << 40) == req_max);
        }

        // Verify unambiguous overload resolution for int / size_t / FountainConfig / designated init
        REQUIRE(FountainDecoder::required_workspace_bytes(256u, 4096u, 4) ==
                FountainDecoder::required_workspace_bytes(256u, 4096u, FountainConfig{}, 4u));
        REQUIRE(FountainDecoder::required_workspace_bytes(256u, 4096u, size_t{4u}) ==
                FountainDecoder::required_workspace_bytes(256u, 4096u, FountainConfig{}, 4u));
        FountainConfig custom_cfg{};
        custom_cfg.dense_block_min_packets = 8u;
        REQUIRE(FountainDecoder::required_workspace_bytes(256u, 4096u, custom_cfg) ==
                FountainDecoder::required_workspace_bytes(256u, 4096u, custom_cfg, 1u));
        REQUIRE(FountainDecoder::required_workspace_bytes(
                    256u, 4096u, {.dense_block_min_packets = 8u}) ==
                FountainDecoder::required_workspace_bytes(256u, 4096u, custom_cfg, 1u));

        // Invalid arguments / overflow return 0u through the 3-arg overload
        REQUIRE(FountainDecoder::required_workspace_bytes(0u, 64u, 4u) == 0u);
        REQUIRE(FountainDecoder::required_workspace_bytes(FountainDecoder::kMaxK + 1u, 64u, 4u) ==
                0u);
        REQUIRE(FountainDecoder::required_workspace_bytes(16u, 0u, 4u) == 0u);
        if constexpr (sizeof(size_t) == 8u) {
            REQUIRE(FountainDecoder::required_workspace_bytes(9u, size_t{1u} << 58u, 4u) == 0u);
        }
    }

    // 13b. Uninitialized & unfinalized error precedence for span overloads
    {
        FountainEncoder enc;
        FountainDecoder dec;
        Workspace scr(4096u);
        uint8_t buf[64];
        std::memset(buf, 0xCCu, sizeof(buf));
        size_t written = 0x5555u;

        // Encoder before reset() — lifecycle error takes precedence over payload size
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{buf, sizeof(buf)}) ==
                Status::InvalidArgument);
        REQUIRE(enc.emit_repair(0u, ByteSpan{buf, sizeof(buf)}, scr, &written) ==
                Status::InvalidArgument);
        REQUIRE(enc.emit_repair(0u, ByteSpan{}, scr, &written) == Status::InvalidArgument);
        REQUIRE(enc.emit_repair(std::numeric_limits<uint32_t>::max(), ByteSpan{buf, sizeof(buf)},
                                scr, &written) == Status::InvalidArgument);
        REQUIRE(written == 0x5555u);
        for (uint8_t b : buf) {
            REQUIRE(b == 0xCCu);
        }

        // Decoder before reset()
        REQUIRE(dec.add_packet(0u, ConstByteSpan{buf, 16u}) == Status::InvalidArgument);
        REQUIRE(dec.add_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
    }

    // 13c. Odd-S (S=13, align_up(S,4)=16) full span roundtrip across Tier 1 -> Tier 2 -> Tier 3
    //      + null-span, wrong-size, Tier 1->2 overrun catch, out-of-horizon & tight-scratch checks
    {
        const uint32_t K = 16u;
        const size_t S = 13u;
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        REQUIRE(max_w == 16u);

        BlockFixture fx;
        fx.init(K, S, 0x59A11316ull);

        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);

        // Pre-finalize emit_repair(ByteSpan) rejects with InvalidArgument (even for 0-len / bad idx)
        std::array<uint8_t, 24u> rep_buf{};
        rep_buf.fill(0xA5u);
        size_t written = 0x7777u;
        REQUIRE(enc.emit_repair(0u, ByteSpan{rep_buf}, emit_ws, &written) ==
                Status::InvalidArgument);
        REQUIRE(enc.emit_repair(0u, ByteSpan{rep_buf.data(), 0u}, emit_ws, &written) ==
                Status::InvalidArgument);
        REQUIRE(enc.emit_repair(0u, ByteSpan{}, emit_ws, &written) == Status::InvalidArgument);
        REQUIRE(written == 0x7777u);
        for (uint8_t b : rep_buf) {
            REQUIRE(b == 0xA5u);
        }

        // add_source_packet(ConstByteSpan) rejection & precedence checks:
        //   out-of-range idx / null data take precedence over wrong size!
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
        REQUIRE(enc.add_source_packet(K, ConstByteSpan{fx.src_ptrs[0], S - 1u}) ==
                Status::InvalidArgument);
        REQUIRE(enc.add_source_packet(K, ConstByteSpan{fx.src_ptrs[0], 0u}) ==
                Status::InvalidArgument);
        REQUIRE(enc.add_source_packet(K, ConstByteSpan{fx.src_ptrs[0], S}) ==
                Status::InvalidArgument);
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{fx.src_ptrs[0], 0u}) ==
                Status::InvalidSize);
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{fx.src_ptrs[0], S - 1u}) ==
                Status::InvalidSize);
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{rep_buf.data(), S + 1u}) ==
                Status::InvalidSize);
        REQUIRE(enc.added_source_count() == 0u);

        // Ingest all K source packets via ConstByteSpan (plus duplicate check)
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(enc.add_source_packet(i, ConstByteSpan{fx.src_ptrs[i], S}) == Status::Ok);
        }
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{fx.src_ptrs[0], S}) ==
                Status::DuplicatePacket);
        REQUIRE(enc.finalize_source() == Status::Ok);
        // Post-finalize span ingestion rejected (InvalidArgument even with wrong size!)
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{fx.src_ptrs[0], S - 1u}) ==
                Status::InvalidArgument);
        REQUIRE(enc.add_source_packet(0u, ConstByteSpan{fx.src_ptrs[0], S}) ==
                Status::InvalidArgument);

        // Reference raw-pointer encoder outputs for Tier 1 (ridx=0), Tier 2 (ridx=240), Tier 3 (ridx=70000)
        std::array<uint8_t, 16u> ref_t1{}, ref_t2{}, ref_t3{};
        size_t ref_l1 = 0u, ref_l2 = 0u, ref_l3 = 0u;
        {
            Workspace rws(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder ref_enc;
            REQUIRE(ref_enc.reset(K, S, rws) == Status::Ok);
            REQUIRE(ref_enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            emit_ws.reset();
            REQUIRE(ref_enc.emit_repair(0u, ref_t1.data(), emit_ws, &ref_l1) == Status::Ok);
            emit_ws.reset();
            REQUIRE(ref_enc.emit_repair(240u, ref_t2.data(), emit_ws, &ref_l2) == Status::Ok);
            emit_ws.reset();
            REQUIRE(ref_enc.emit_repair(70000u, ref_t3.data(), emit_ws, &ref_l3) == Status::Ok);
            REQUIRE(ref_l1 == S);
            REQUIRE(ref_l2 == max_w);
            REQUIRE(ref_l3 == max_w);
        }

        // emit_repair(ByteSpan) error precedence on finalized encoder:
        //   1. Null span -> InvalidArgument (even if repair_idx >= max_repair_count)
        const uint32_t oob_ridx = FountainEncoder::max_repair_count(K);
        REQUIRE(enc.emit_repair(0u, ByteSpan{}, emit_ws, &written) == Status::InvalidArgument);
        REQUIRE(enc.emit_repair(oob_ridx, ByteSpan{}, emit_ws, &written) ==
                Status::InvalidArgument);
        //   2. Out-of-horizon repair_idx with non-null span (even undersized) -> CapacityExceeded
        REQUIRE(enc.emit_repair(oob_ridx, ByteSpan{rep_buf.data(), 1u}, emit_ws, &written) ==
                Status::CapacityExceeded);
        //   3. Undersized non-null spans -> InvalidSize (incl. Tier 1->2/3 odd-S 3B overrun trap!)
        REQUIRE(enc.emit_repair(0u, ByteSpan{rep_buf.data(), 0u}, emit_ws, &written) ==
                Status::InvalidSize);
        REQUIRE(enc.emit_repair(0u, ByteSpan{rep_buf.data(), S - 1u}, emit_ws, &written) ==
                Status::InvalidSize);
        REQUIRE(enc.emit_repair(240u, ByteSpan{rep_buf.data(), S}, emit_ws, &written) ==
                Status::InvalidSize);
        REQUIRE(enc.emit_repair(240u, ByteSpan{rep_buf.data(), max_w - 1u}, emit_ws, &written) ==
                Status::InvalidSize);
        REQUIRE(enc.emit_repair(70000u, ByteSpan{rep_buf.data(), S}, emit_ws, &written) ==
                Status::InvalidSize);
        //   4. Undersized scratch -> WorkspaceTooSmall
        {
            Workspace zero_scr;
            REQUIRE(enc.emit_repair(0u, ByteSpan{rep_buf}, zero_scr, &written) ==
                    Status::WorkspaceTooSmall);
        }
        // None of the rejected calls modified rep_buf, written, emitted_repairs, or active_tier!
        REQUIRE(written == 0x7777u);
        REQUIRE(enc.emitted_repairs() == 0u);
        REQUIRE(enc.active_tier() == Tier::Tier8);
        for (uint8_t b : rep_buf) {
            REQUIRE(b == 0xA5u);
        }

        // Happy paths: exact-size & oversized buffers across Tier 1, Tier 2, Tier 3
        //   - Tier 1 (ridx=0, wire_len=13): 3-arg call with exact S-byte span
        std::array<uint8_t, 13u> exact_t1{};
        emit_ws.reset();
        REQUIRE(enc.emit_repair(0u, ByteSpan{exact_t1}, emit_ws) == Status::Ok);
        REQUIRE(std::memcmp(exact_t1.data(), ref_t1.data(), S) == 0);
        //   - Tier 1 with oversized 24B buffer: exact 13B written, trailing [13..23] untouched!
        std::array<uint8_t, 24u> rep_t1{};
        rep_t1.fill(0xA5u);
        emit_ws.reset();
        REQUIRE(enc.emit_repair(0u, ByteSpan{rep_t1}, emit_ws, &written) == Status::Ok);
        REQUIRE(written == S);
        REQUIRE(std::memcmp(rep_t1.data(), ref_t1.data(), S) == 0);
        for (size_t i = S; i < rep_t1.size(); ++i) {
            REQUIRE(rep_t1[i] == 0xA5u);
        }
        REQUIRE(enc.active_tier() == Tier::Tier8);

        //   - Tier 2 (ridx=240, coord=256, wire_len=16) with oversized 24B std::array (implicit ByteSpan)
        std::array<uint8_t, 24u> rep_t2{};
        rep_t2.fill(0xB6u);
        emit_ws.reset();
        REQUIRE(enc.emit_repair(240u, rep_t2, emit_ws, &written) == Status::Ok);
        REQUIRE(written == max_w);
        REQUIRE(std::memcmp(rep_t2.data(), ref_t2.data(), max_w) == 0);
        for (size_t i = max_w; i < rep_t2.size(); ++i) {
            REQUIRE(rep_t2[i] == 0xB6u);
        }
        REQUIRE(enc.active_tier() == Tier::Tier16);

        //   - Tier 3 (ridx=70000, coord=70016, wire_len=16) with std::vector<uint8_t> (implicit ByteSpan)
        std::vector<uint8_t> rep_t3(24u, 0xC7u);
        emit_ws.reset();
        REQUIRE(enc.emit_repair(70000u, rep_t3, emit_ws, &written) == Status::Ok);
        REQUIRE(written == max_w);
        REQUIRE(std::memcmp(rep_t3.data(), ref_t3.data(), max_w) == 0);
        for (size_t i = max_w; i < rep_t3.size(); ++i) {
            REQUIRE(rep_t3[i] == 0xC7u);
        }
        REQUIRE(enc.active_tier() == Tier::Tier32);
        REQUIRE(enc.emitted_repairs() == 4u);

        // FountainDecoder::add_packet(ConstByteSpan) + 3-arg required_workspace_bytes end-to-end
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, 4u));
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);

        // Rejected spans
        REQUIRE(dec.add_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
        REQUIRE(dec.add_packet(0u, ConstByteSpan{fx.src_ptrs[0], 0u}) == Status::InvalidSize);
        REQUIRE(dec.add_packet(0u, ConstByteSpan{fx.src_ptrs[0], S - 1u}) == Status::InvalidSize);
        REQUIRE(dec.add_packet(0u, ConstByteSpan{rep_t1.data(), S + 1u}) == Status::InvalidSize);
        REQUIRE(dec.add_packet(0u, ConstByteSpan{rep_t1.data(), max_w + 1u}) ==
                Status::InvalidSize);
        const uint32_t pid_t1 = FountainEncoder::repair_packet_id(K, 0u);
        const uint32_t pid_t2 = FountainEncoder::repair_packet_id(K, 240u);
        const uint32_t pid_t3 = FountainEncoder::repair_packet_id(K, 70000u);
        REQUIRE(dec.add_packet(pid_t1, ConstByteSpan{rep_t1.data(), S - 1u}) ==
                Status::InvalidSize);
        REQUIRE(dec.add_packet(pid_t2, ConstByteSpan{rep_t2.data(), S}) == Status::InvalidSize);
        REQUIRE(dec.add_packet(pid_t3, ConstByteSpan{rep_t3.data(), S}) == Status::InvalidSize);

        // Drop source packets {0, 5, 15}; feed remaining 13 sources + 3 cross-tier repairs via spans
        for (uint32_t i = 0u; i < K; ++i) {
            if (i == 0u || i == 5u || i == 15u) {
                continue;
            }
            REQUIRE(dec.add_packet(i, ConstByteSpan{fx.src_ptrs[i], S}) == Status::Ok);
        }
        REQUIRE(dec.add_packet(1u, ConstByteSpan{fx.src_ptrs[1], S}) == Status::DuplicatePacket);
        REQUIRE(!dec.can_decode());
        REQUIRE(dec.add_packet(pid_t1, ConstByteSpan{rep_t1.data(), S}) == Status::Ok);
        REQUIRE(dec.add_packet(pid_t2, ConstByteSpan{rep_t2.data(), max_w}) == Status::Ok);
        REQUIRE(dec.add_packet(pid_t3, ConstByteSpan{rep_t3.data(), max_w}) == Status::Ok);
        REQUIRE(dec.add_packet(pid_t2, ConstByteSpan{rep_t2.data(), max_w}) ==
                Status::DuplicatePacket);
        REQUIRE(dec.can_decode());

        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x3Cu);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
        }
        REQUIRE(dec.decode(out_ptrs.data()) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
        }

        // Post-decode_block() guard: staged planes not retained -> add_packet(ConstByteSpan) rejects
        {
            std::vector<uint32_t> blk_ids(K);
            std::vector<const uint8_t*> blk_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                blk_ids[i] = i;
                blk_ptrs[i] = fx.src_ptrs[i];
            }
            dec_ws.reset();
            REQUIRE(dec.decode_block(K, S, blk_ids.data(), blk_ptrs.data(), nullptr, K,
                                     out_ptrs.data(), dec_ws) == Status::Ok);
            REQUIRE(dec.add_packet(0u, ConstByteSpan{fx.src_ptrs[0], S}) ==
                    Status::InvalidArgument);
            REQUIRE(dec.add_packet(0u, ConstByteSpan{}) == Status::InvalidArgument);
        }

        // Out-of-horizon packet_id through ConstByteSpan on shortened K = 3 (T = 4)
        {
            Workspace ws_k3(FountainDecoder::required_workspace_bytes(3u, 5u, 2u));
            FountainDecoder dec_k3;
            REQUIRE(dec_k3.reset(3u, 5u, ws_k3) == Status::Ok);
            const std::array<uint8_t, 8u> dummy{};
            REQUIRE(dec_k3.add_packet(0xFFFFFFFFu, dummy) == Status::CapacityExceeded);
            REQUIRE(dec_k3.add_packet(0xFFFFFFFEu, dummy) == Status::Ok);
        }
    }

    // 13d. Constant polynomial K == 1, odd S = 13: zero-scratch emit_repair(ByteSpan) across
    //      Tier 1 -> Tier 2 boundary (coord 255 -> 256) and horizon boundary (0xFFFFFFFF)
    {
        const uint32_t K = 1u;
        const size_t S = 13u;
        const std::array<uint8_t, S> src = {
            0x10u, 0x21u, 0x32u, 0x43u, 0x54u, 0x65u, 0x76u,
            0x87u, 0x98u, 0xA9u, 0xBAu, 0xCBu, 0xDCu,
        };
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace zero_scr;  // K == 1 requires 0 runtime scratch
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.add_source_packet(0u, src) == Status::Ok);
        REQUIRE(enc.finalize_source() == Status::Ok);

        std::array<uint8_t, 16u> buf{};
        buf.fill(0xEEu);
        size_t written = 0u;
        // Tier 1 (ridx=0 -> coord=1, needs 13B)
        REQUIRE(enc.emit_repair(0u, ByteSpan{buf.data(), S - 1u}, zero_scr, &written) ==
                Status::InvalidSize);
        REQUIRE(enc.emit_repair(0u, ByteSpan{buf.data(), S}, zero_scr, &written) == Status::Ok);
        REQUIRE(written == S);
        REQUIRE(std::memcmp(buf.data(), src.data(), S) == 0);
        // Tier 2 (ridx=255 -> coord=256, needs 16B; bytes [13..15] zero-padded)
        REQUIRE(enc.emit_repair(255u, ByteSpan{buf.data(), S}, zero_scr, &written) ==
                Status::InvalidSize);
        REQUIRE(enc.emit_repair(255u, buf, zero_scr, &written) == Status::Ok);
        REQUIRE(written == 16u);
        REQUIRE(std::memcmp(buf.data(), src.data(), S) == 0);
        REQUIRE(buf[13] == 0u && buf[14] == 0u && buf[15] == 0u);
        // Out of horizon (ridx = 0xFFFFFFFF == max_repair_count(1))
        REQUIRE(enc.emit_repair(0xFFFFFFFFu, buf, zero_scr, &written) ==
                Status::CapacityExceeded);
    }
}

// ============================================================================
// Test 14: Diode Upgrade 3/3 — Additive Epoch Rebase & Persistent Dual-Group DFS
// ============================================================================

// Independent direct scalar novel-basis GF(2^32) oracle:
//   P(omega_32(coord)) = sum_{k=0}^{T-1} c_k * prod_{i: k_i=1} s_i(omega_32(coord))
// Uses zero FountainEncoder::emit_* paths, zero AdditiveRebasePlan, zero DFS, and zero SIMD.
static void eval_poly_direct_gf32_oracle(const serval::ConstQuarterPlaneView& poly,
                                         uint32_t K,
                                         uint32_t T,
                                         uint32_t log_t,
                                         size_t S,
                                         uint32_t coord,
                                         uint8_t* out) {
    using namespace serval;
    const size_t L = poly.plane_bytes;
    const size_t stride = poly.stride_bytes;
    const size_t wire_len =
        (tier_for_coord(coord) == Tier::Tier8 && T <= 256u) ? S : align_up(S, size_t{4u});
    const auto& tbl = gf16_log_exp_tables();

    // Precompute basis evaluations X_k(omega_32(coord)) by subset doubling (exact novel basis).
    std::vector<uint32_t> xk(T, 0u);
    xk[0] = 1u;
    for (uint32_t bit = 0u; bit < log_t; ++bit) {
        const uint32_t sv = eval_s_omega(bit, coord);
        const uint32_t half = uint32_t{1u} << bit;
        if (sv == 0u) {
            std::memset(xk.data() + half, 0, static_cast<size_t>(half) * sizeof(uint32_t));
        } else {
            for (uint32_t j = 0u; j < half; ++j) {
                xk[half + j] = gf32_mul_log_with_tables(xk[j], sv, tbl);
            }
        }
    }

    std::vector<uint8_t> acc0(L, 0u), acc1(L, 0u), acc2(L, 0u), acc3(L, 0u);
    for (uint32_t k = 0u; k < T; ++k) {
        const uint32_t coeff = xk[k];
        if (coeff == 0u) {
            continue;
        }
        const size_t roff = static_cast<size_t>(k) * stride;
        const uint8_t* const p0 = poly.plane[0] + roff;
        const uint8_t* const p1 = poly.plane[1] + roff;
        const uint8_t* const p2 = poly.plane[2] + roff;
        const uint8_t* const p3 = poly.plane[3] + roff;
        for (size_t c = 0u; c < L; ++c) {
            const uint32_t cv = gf32_pack4(p0[c], p1[c], p2[c], p3[c]);
            const uint32_t prod = (coeff == 1u) ? cv : gf32_mul_log_with_tables(cv, coeff, tbl);
            acc0[c] ^= static_cast<uint8_t>(prod & 0xFFu);
            acc1[c] ^= static_cast<uint8_t>((prod >> 8u) & 0xFFu);
            acc2[c] ^= static_cast<uint8_t>((prod >> 16u) & 0xFFu);
            acc3[c] ^= static_cast<uint8_t>((prod >> 24u) & 0xFFu);
        }
    }
    fountain_pack_from_planes(acc0.data(), acc1.data(), acc2.data(), acc3.data(), S, wire_len, out);
    (void)K;
}

void test_diode_additive_epoch_rebase_and_dfs() {
    using namespace serval;
    std::printf("[Test 14] Diode Upgrade 3/3: AdditiveRebasePlan, Dual-Group DFS & 2^32 parity...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };

    // Helper: verify a emitted batch [start_coord, start_coord + count) at selected probe indices
    // against direct scalar novel-basis GF(2^32) oracle (`memcmp == 0`).
    auto verify_batch_vs_oracle = [&](FountainEncoder& enc,
                                      uint32_t K,
                                      size_t S,
                                      uint32_t start_coord,
                                      uint32_t count,
                                      Workspace& scr,
                                      const std::vector<uint32_t>& check_offs,
                                      ParallelForFn pfn = {}) {
        const uint32_t T = next_pow2(K);
        const uint32_t log_t = (K <= 1u) ? 0u : ceil_log2(K);
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        const uint32_t start_ridx = start_coord - T;

        std::vector<uint8_t> out(static_cast<size_t>(count) * max_w, 0xEEu);
        std::vector<uint8_t*> optrs(count);
        for (uint32_t i = 0u; i < count; ++i) {
            optrs[i] = out.data() + static_cast<size_t>(i) * max_w;
        }
        scr.reset();
        REQUIRE(enc.emit_repair_batch(start_ridx, count, optrs.data(), scr, pfn) == Status::Ok);

        const ConstQuarterPlaneView poly = enc.polynomial_planes();
        std::vector<uint8_t> oracle_buf(max_w, 0u);
        for (uint32_t idx : check_offs) {
            if (idx >= count) {
                continue;
            }
            const uint32_t coord = start_coord + idx;
            const size_t wlen =
                FountainEncoder::repair_wire_bytes_for_index(S, K, start_ridx + idx);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, coord, oracle_buf.data());
            REQUIRE(std::memcmp(optrs[idx], oracle_buf.data(), wlen) == 0);
        }
    };

    // 14a. Exhaustive K sweep {1,2,3,128,255,256,257,1000,1024,4096,16384,65536,65537} x odd S:
    //      sequential streaming, unaligned chunks, forward/backward seeks, single-packet streak,
    //      and encode_block() cache invalidation!
    {
        struct SweepCase {
            uint32_t K;
            std::vector<size_t> sizes;
        };
        const SweepCase cases[] = {
            {1u,     {1u, 3u, 13u, 1408u, 1409u}},
            {2u,     {1u, 3u, 13u, 1408u, 1409u}},
            {3u,     {1u, 3u, 13u, 1408u, 1409u}},
            {128u,   {1u, 3u, 13u, 1408u, 1409u}},
            {255u,   {1u, 3u, 13u, 1408u, 1409u}},
            {256u,   {1u, 3u, 13u, 1408u, 1409u}},
            {257u,   {1u, 3u, 13u, 1408u, 1409u}},
            {1000u,  {1u, 3u, 13u, 1408u, 1409u}},
            {1024u,  {1u, 3u, 13u, 1408u, 1409u}},
            {4096u,  {1u, 13u, 1409u}},
            {16384u, {13u, 1409u}},
            {65536u, {13u}},
            {65537u, {13u}},
        };

        for (const auto& sc : cases) {
            const uint32_t K = sc.K;
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = (K <= 1u) ? 0u : ceil_log2(K);
            for (size_t S : sc.sizes) {
                BlockFixture fx;
                fx.init(K, S, 0xD10DE000ull ^ (uint64_t{K} << 16u) ^ S);

                Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace scr_ws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

                const std::vector<uint32_t> probes_small = {0u, 1u, 7u, 15u, 16u, 31u};
                const std::vector<uint32_t> probes_256 = {0u, 1u, 77u, 127u, 128u, 179u, 254u, 255u};

                // (i) Tier 2 (< 65536) sub-block sequential streaming when T < 65536
                if (T < 65536u) {
                    const uint32_t t2_start = std::max<uint32_t>(T, 256u);
                    verify_batch_vs_oracle(enc, K, S, t2_start, 32u, scr_ws, probes_small);
                    verify_batch_vs_oracle(enc, K, S, t2_start + 32u, 256u, scr_ws, probes_256);
                }

                // (ii) Tier 3 at id=1M (epoch 15) + unaligned id=4B+333 (epoch 61035, d_hi=31):
                //      sequential streaming across consecutive leaves + forward skip + backward seek!
                const uint32_t base_1m = 1000000u;
                verify_batch_vs_oracle(enc, K, S, base_1m, 256u, scr_ws, probes_256);
                verify_batch_vs_oracle(enc, K, S, base_1m + 256u, 256u, scr_ws, probes_256);

                const uint32_t base_4b = 4000000333u;
                verify_batch_vs_oracle(enc, K, S, base_4b, 256u, scr_ws, probes_256);
                // Sequential continuation (hits cached unaligned leaf + advances DFS!)
                verify_batch_vs_oracle(enc, K, S, base_4b + 256u, 256u, scr_ws, probes_256);
                // Forward skip within same block/epoch (+700)
                verify_batch_vs_oracle(enc, K, S, base_4b + 1212u, 64u, scr_ws, probes_small);
                // Backward seek within same block/epoch
                verify_batch_vs_oracle(enc, K, S, base_4b + 17u, 33u, scr_ws, probes_small);

                // (iii) Single-packet streak via emit_repair & emit_repair_planes:
                //       start at offset 1 so call 16 (j == 15) lands on sub_off = 16 and forces
                //       a promoted cache-refill miss; emit_repair_planes at offset 32 forces a
                //       second promoted cache-refill miss (U3-P1-1).
                if (K <= 1024u && S <= 1409u) {
                    const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
                    const ConstQuarterPlaneView poly = enc.polynomial_planes();
                    std::vector<uint8_t> single_buf(max_w, 0u);
                    std::vector<uint8_t> oracle_buf(max_w, 0u);
                    const uint32_t streak_coord = 0x12340001u;  // E = 0x1234 >= 32 (d_hi=28)
                    for (uint32_t j = 0u; j < 20u; ++j) {
                        const uint32_t c = streak_coord + j;
                        const uint32_t ridx = c - T;
                        size_t wlen = 0u;
                        scr_ws.reset();
                        REQUIRE(enc.emit_repair(ridx, single_buf.data(), scr_ws, &wlen) ==
                                Status::Ok);
                        REQUIRE(wlen == FountainEncoder::repair_wire_bytes_for_index(S, K, ridx));
                        if (j == 0u || j == 15u || j == 16u || j == 19u) {
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle_buf.data());
                            REQUIRE(std::memcmp(single_buf.data(), oracle_buf.data(), wlen) == 0);
                        }
                    }
                    // Force a promoted cache-refill miss on emit_repair_planes (offset 32 = next
                    // 16-row cache block after [16, 32)).
                    const size_t L = enc.plane_bytes();
                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                    const uint32_t c_pl = 0x12340020u;
                    scr_ws.reset();
                    REQUIRE(enc.emit_repair_planes(c_pl - T, qv, scr_ws) == Status::Ok);
                    std::vector<uint8_t> packed(max_w, 0u);
                    fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S,
                                              max_w, packed.data());
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_pl, oracle_buf.data());
                    REQUIRE(std::memcmp(packed.data(), oracle_buf.data(), max_w) == 0);
                }

                // (iv) Cache invalidation on encode_block() with completely different data!
                if (K <= 1024u && S == 13u) {
                    BlockFixture fx2;
                    fx2.init(K, S, 0xCAFEBABE0000ull ^ K);
                    REQUIRE(enc.encode_block(fx2.src_ptrs.data()) == Status::Ok);
                    verify_batch_vs_oracle(enc, K, S, base_4b, 32u, scr_ws, probes_small);
                }
            }
        }
    }

    // 14b. Exact epoch boundaries (65535->65536, 131071->131072, 2097151->2097152,
    //      0xFFFEFFFF->0xFFFF0000, and 0xFFFFFE80..0xFFFFFFFF top of 2^32 horizon)!
    {
        const uint32_t edge_ks[] = {2u, 3u, 128u, 256u, 257u, 1000u, 1024u, 16384u, 65536u, 65537u};
        for (uint32_t K : edge_ks) {
            const uint32_t T = next_pow2(K);
            const size_t S = (K <= 1024u) ? 1409u : 13u;
            BlockFixture fx;
            fx.init(K, S, 0xE90C4000ull ^ K);

            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace scr_ws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            const std::vector<uint32_t> straddle_probes = {0u, 15u, 16u, 31u, 32u, 47u};
            if (T <= 65536u - 32u) {
                // 65535 -> 65536 (E=0 -> E=1, Tier 2 -> Tier 3!)
                verify_batch_vs_oracle(enc, K, S, 65536u - 32u, 64u, scr_ws, straddle_probes);
            }
            if (T <= 131072u - 32u) {
                // 131071 -> 131072 (E=1 -> E=2)
                verify_batch_vs_oracle(enc, K, S, 131072u - 32u, 64u, scr_ws, straddle_probes);
            } else {
                // K=65537 (T=131072): E=2 -> E=3 boundary (196607 -> 196608)!
                verify_batch_vs_oracle(enc, K, S, 196608u - 32u, 64u, scr_ws, straddle_probes);
            }
            // 2097151 -> 2097152 (d_hi = 20 -> 21 stage-collapse gate boundary for K <= 256!)
            verify_batch_vs_oracle(enc, K, S, 2097152u - 32u, 64u, scr_ws, straddle_probes);
            // 0xFFFEFFFF -> 0xFFFF0000 (E=65534 -> E=65535)
            verify_batch_vs_oracle(enc, K, S, 0xFFFF0000u - 32u, 64u, scr_ws, straddle_probes);
            // Exact top of 2^32 horizon ending at 0xFFFFFFFF!
            verify_batch_vs_oracle(enc, K, S, 0xFFFFFFC0u, 64u, scr_ws,
                                   {0u, 1u, 31u, 32u, 62u, 63u});
        }
    }

    // 14c. S = 2048 anti-alias dual_stride > 2*row_stride boundary + tight half-block scratch fallback
    {
        const uint32_t K = 16u;  // M=16 -> small-M epoch scratch path + tight fallback
        const size_t S = 2048u;  // L=512 -> row_stride=512 (4*512=2048), dual_stride=1088 (2*1088=2176!)
        BlockFixture fx;
        fx.init(K, S, 0x2048A11Aull);
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace full_scr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
        verify_batch_vs_oracle(enc, K, S, 4000000333u, 48u, full_scr, {0u, 15u, 16u, 47u});

        // Tight hand-sized scratch (exactly 4 * (T/2) * row_stride): MUST still succeed via fallback!
        const size_t half_4p = size_t{4u} * (K >> 1u) * enc.plane_stride() + 256u;
        Workspace tight_scr(half_4p);
        verify_batch_vs_oracle(enc, K, S, 4000000333u, 48u, tight_scr, {0u, 15u, 16u, 47u});
    }

    // 14d. All host-supported ISAs differential parity + mid-run ScopedIsaOverride switch safety
    {
        for (uint32_t K : {3u, 128u, 256u, 1000u, 1024u}) {
            const uint32_t T = next_pow2(K);
            for (size_t S : {size_t{13u}, size_t{1409u}}) {
                const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x15A14000ull ^ (uint64_t{K} << 8u) ^ S);

                const uint32_t test_coords[] = {
                    std::max<uint32_t>(T, 256u) + 7u,
                    1000000u,
                    4000000333u,
                    0xFFFFFFC0u,
                };
                const uint32_t batch_n = 64u;

                // Scalar reference
                std::vector<std::vector<uint8_t>> scalar_ref(4u, std::vector<uint8_t>(batch_n * max_w));
                {
                    ScopedIsaOverride sg(IsaLevel::Scalar);
                    REQUIRE(sg.applied());
                    Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
                    Workspace sws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ews) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                    for (size_t ti = 0u; ti < 4u; ++ti) {
                        std::vector<uint8_t*> optrs(batch_n);
                        for (uint32_t j = 0u; j < batch_n; ++j) {
                            optrs[j] = scalar_ref[ti].data() + static_cast<size_t>(j) * max_w;
                        }
                        sws.reset();
                        REQUIRE(enc.emit_repair_batch(test_coords[ti] - T, batch_n, optrs.data(),
                                                      sws) == Status::Ok);
                    }
                }

                // Every host-supported ISA must match Scalar bit-for-bit
                for (IsaLevel isa : all_isas) {
                    if (!isa_supported(isa) || isa == IsaLevel::Scalar) {
                        continue;
                    }
                    ScopedIsaOverride ig(isa);
                    REQUIRE(ig.applied());
                    Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
                    Workspace sws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ews) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                    std::vector<uint8_t> cur_buf(batch_n * max_w, 0xAAu);
                    std::vector<uint8_t*> optrs(batch_n);
                    for (uint32_t j = 0u; j < batch_n; ++j) {
                        optrs[j] = cur_buf.data() + static_cast<size_t>(j) * max_w;
                    }
                    for (size_t ti = 0u; ti < 4u; ++ti) {
                        sws.reset();
                        REQUIRE(enc.emit_repair_batch(test_coords[ti] - T, batch_n, optrs.data(),
                                                      sws) == Status::Ok);
                        for (uint32_t j = 0u; j < batch_n; ++j) {
                            const size_t wl = FountainEncoder::repair_wire_bytes_for_index(
                                S, K, (test_coords[ti] - T) + j);
                            REQUIRE(std::memcmp(optrs[j],
                                                scalar_ref[ti].data() + static_cast<size_t>(j) * max_w,
                                                wl) == 0);
                        }
                    }
                }
            }
        }

        // Mid-run ISA switch on a LIVE cached epoch + DFS state (Scalar -> host max -> Scalar)
        {
            const uint32_t K = 1024u;
            const size_t S = 1409u;
            BlockFixture fx;
            fx.init(K, S, 0x5717C400ull);
            Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
            Workspace sws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ews) == Status::Ok);
            {
                ScopedIsaOverride sg(IsaLevel::Scalar);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                // Builds epoch_dual_ and enters DFS leaf 0 under Scalar!
                verify_batch_vs_oracle(enc, K, S, 4000000000u, 256u, sws, {0u, 127u, 255u});
            }
            // Advances DFS leaf 1 & 2 under host max ISA (e.g. AVX-512+GFNI)!
            verify_batch_vs_oracle(enc, K, S, 4000000256u, 512u, sws, {0u, 255u, 256u, 511u});
            {
                ScopedIsaOverride sg(IsaLevel::Scalar);
                // Finishes DFS leaf 3 under Scalar!
                verify_batch_vs_oracle(enc, K, S, 4000000768u, 256u, sws, {0u, 128u, 255u});
            }
        }
    }

    // 14e. Asymmetric multi-thread parity (T_enc in {1,4,8} != T_dec in {1,4,8}) + multi-block MT
    {
        ThreadPool pool4(4u);
        ThreadPool pool8(8u);
        const ParallelForFn pfs[3] = {ParallelForFn{}, pool4.parallel_for_fn(),
                                      pool8.parallel_for_fn()};
        const uint32_t t_counts[3] = {1u, 4u, 8u};

        FountainConfig mt_cfg{};
        mt_cfg.parallel_min_work_bytes = 1024u;  // Actively engage MT across all test sizes

        for (uint32_t K : {256u, 1000u, 1024u}) {
            const uint32_t T = next_pow2(K);
            for (size_t S : {size_t{13u}, size_t{1409u}, size_t{4096u}}) {
                const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x7E1C7DECull ^ (uint64_t{K} << 12u) ^ S);

                // Emit multi-block (count = 3*T, triggers MT full-block Path A) + unaligned sub-block
                // (batch = 256, triggers DFS Path A) at id=4B+333 across T_enc in {1, 4, 8}!
                const uint32_t base_coord = 4000000333u;
                const uint32_t multi_n = 3u * T;
                std::vector<std::vector<uint8_t>> multi_out(3u, std::vector<uint8_t>(multi_n * max_w));
                std::vector<std::vector<uint8_t>> sub_out(3u, std::vector<uint8_t>(512u * max_w));

                for (size_t ti = 0u; ti < 3u; ++ti) {
                    Workspace ews(FountainEncoder::required_workspace_bytes(K, S, mt_cfg));
                    Workspace sws(FountainEncoder::required_emit_scratch_bytes(K, S, t_counts[ti]));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ews, mt_cfg) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pfs[ti]) == Status::Ok);

                    std::vector<uint8_t*> mptrs(multi_n);
                    for (uint32_t j = 0u; j < multi_n; ++j) {
                        mptrs[j] = multi_out[ti].data() + static_cast<size_t>(j) * max_w;
                    }
                    sws.reset();
                    REQUIRE(enc.emit_repair_batch(base_coord - T, multi_n, mptrs.data(), sws,
                                                  pfs[ti]) == Status::Ok);

                    // Streaming 2 x 256 unaligned sub-block chunks in a fresh epoch (base_coord + 65536)
                    std::vector<uint8_t*> sptrs1(256u), sptrs2(256u);
                    for (uint32_t j = 0u; j < 256u; ++j) {
                        sptrs1[j] = sub_out[ti].data() + static_cast<size_t>(j) * max_w;
                        sptrs2[j] = sub_out[ti].data() + static_cast<size_t>(256u + j) * max_w;
                    }
                    sws.reset();
                    REQUIRE(enc.emit_repair_batch((base_coord + 65536u) - T, 256u, sptrs1.data(),
                                                  sws, pfs[ti]) == Status::Ok);
                    sws.reset();
                    REQUIRE(enc.emit_repair_batch((base_coord + 65536u + 256u) - T, 256u,
                                                  sptrs2.data(), sws, pfs[ti]) == Status::Ok);
                }

                // Bit-identical across T_enc = 1, 4, 8!
                REQUIRE(std::memcmp(multi_out[0].data(), multi_out[1].data(), multi_n * max_w) == 0);
                REQUIRE(std::memcmp(multi_out[0].data(), multi_out[2].data(), multi_n * max_w) == 0);
                REQUIRE(std::memcmp(sub_out[0].data(), sub_out[1].data(), 512u * max_w) == 0);
                REQUIRE(std::memcmp(sub_out[0].data(), sub_out[2].data(), 512u * max_w) == 0);

                // Asymmetric decode: T_enc=8 wire decoded by T_dec=1 and T_dec=4 (50% loss @ id=4B+333!)
                const uint32_t e0 = K / 2u;
                std::vector<uint32_t> pids;
                std::vector<const uint8_t*> pptrs;
                std::vector<size_t> plens;
                pids.reserve(K);
                pptrs.reserve(K);
                plens.reserve(K);
                for (uint32_t i = e0; i < K; ++i) {
                    pids.push_back(i);
                    pptrs.push_back(fx.src_ptrs[i]);
                    plens.push_back(S);
                }
                for (uint32_t i = 0u; i < e0; ++i) {
                    const uint32_t ridx = (base_coord - T) + i * 2u;
                    const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx);
                    pids.push_back(pid);
                    pptrs.push_back(multi_out[2].data() + static_cast<size_t>(i * 2u) * max_w);
                    plens.push_back(max_w);
                }

                std::vector<uint8_t> dec_out(static_cast<size_t>(K) * S, 0x5Au);
                std::vector<uint8_t*> dec_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    dec_ptrs[i] = dec_out.data() + static_cast<size_t>(i) * S;
                }
                for (size_t di : {size_t{0u}, size_t{1u}}) {
                    Workspace dws(FountainDecoder::required_workspace_bytes(K, S, mt_cfg,
                                                                            t_counts[di]));
                    FountainDecoder dec;
                    std::fill(dec_out.begin(), dec_out.end(), uint8_t{0x5Au});
                    REQUIRE(dec.decode_block(K, S, pids.data(), pptrs.data(), plens.data(), K,
                                             dec_ptrs.data(), dws, pfs[di], mt_cfg) == Status::Ok);
                    for (uint32_t i = 0u; i < K; ++i) {
                        REQUIRE(std::memcmp(dec_ptrs[i], fx.src_ptrs[i], S) == 0);
                    }
                }
            }
        }
    }

    // 14f. Move semantics preserving active epoch_dual_ + dfs_dual_ caches
    {
        const uint32_t K = 1024u;
        const size_t S = 1409u;
        BlockFixture fx;
        fx.init(K, S, 0x0000A07Eull);
        Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
        Workspace sws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        FountainEncoder e1;
        REQUIRE(e1.reset(K, S, ews) == Status::Ok);
        REQUIRE(e1.encode_block(fx.src_ptrs.data()) == Status::Ok);
        verify_batch_vs_oracle(e1, K, S, 4000000333u, 256u, sws, {0u, 128u, 255u});

        FountainEncoder e2(std::move(e1));
        REQUIRE(!e1.initialized());
        verify_batch_vs_oracle(e2, K, S, 4000000333u + 256u, 256u, sws, {0u, 128u, 255u});

        FountainEncoder e3;
        e3 = std::move(e2);
        REQUIRE(!e2.initialized());
        verify_batch_vs_oracle(e3, K, S, 4000000333u + 512u, 256u, sws, {0u, 128u, 255u});
    }

    // 14g. Targeted regressions (U3-P0-1 empty worker ranges, U3-P0-2 SIZE_MAX-63 slab,
    //      U3-P1-1 promoted cache-refill & uncached misses with dual-only tight scratch)
    {
        // (1) U3-P1-1: Dual-only tight scratch strictly smaller than 4-plane half-block proves
        //     BOTH emit_repair() and emit_repair_planes() execute the promoted epoch_dual_ path
        //     on a miss (both default 16-row cache and uncached single_emit_cache_rows == 0).
        {
            const uint32_t K = 1024u;
            const uint32_t T = 1024u;
            const uint32_t log_t = 10u;
            const size_t S = 1408u;  // L=352, row_stride=384 -> 4p half=786,432; dual_stride=704 -> 2p half=720,896
            const size_t L = quarter_plane_bytes(S);
            const size_t dual_stride = alias_free_row_stride(size_t{2u} * L, kCacheLineBytes);
            const size_t dual_half_bytes = size_t{2u} * static_cast<size_t>(T >> 1u) * dual_stride;
            const size_t plane4_half_bytes =
                size_t{4u} * static_cast<size_t>(T >> 1u) * fountain_plane_row_stride(S);
            REQUIRE(dual_half_bytes + kWorkspaceAlignment * 4u < plane4_half_bytes);

            BlockFixture fx;
            fx.init(K, S, 0xD0A10111ull);
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> single_buf(max_w, 0u);
            std::vector<uint8_t> oracle_buf(max_w, 0u);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L), packed(max_w, 0u);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            for (uint32_t cache_r : {16u, 0u}) {
                FountainConfig cfg{};
                cfg.single_emit_cache_rows = cache_r;
                Workspace ews(FountainEncoder::required_workspace_bytes(K, S, cfg));
                Workspace full_scr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                Workspace dual_only_scr(dual_half_bytes + kWorkspaceAlignment * 4u);
                REQUIRE(dual_only_scr.capacity() < plane4_half_bytes);

                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ews, cfg) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                // Calls 0..14 (pre-promotion): starts at offset 1 so call 15 (16th hit) lands on
                // 0x12340010 (fresh 16-row cache block [16, 32)), forcing a promoted miss!
                const uint32_t base_c = 0x12340001u;
                for (uint32_t j = 0u; j < 15u; ++j) {
                    size_t wlen = 0u;
                    full_scr.reset();
                    REQUIRE(enc.emit_repair((base_c + j) - T, single_buf.data(), full_scr,
                                            &wlen) == Status::Ok);
                }

                // Call 16 (j == 15): emit_repair() promoted miss with dual-only scratch!
                // 4-plane fallback would fail with WorkspaceTooSmall -> Ok proves epoch_dual_ path.
                const uint32_t c_er = base_c + 15u;  // 0x12340010 (sub_off = 16)
                size_t wlen = 0u;
                dual_only_scr.reset();
                REQUIRE(enc.emit_repair(c_er - T, single_buf.data(), dual_only_scr, &wlen) ==
                        Status::Ok);
                REQUIRE(wlen == max_w);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_er, oracle_buf.data());
                REQUIRE(std::memcmp(single_buf.data(), oracle_buf.data(), max_w) == 0);

                // Next cache block (0x12340020, sub_off = 32): emit_repair_planes() promoted miss
                // with dual-only scratch!
                const uint32_t c_pl = 0x12340020u;
                dual_only_scr.reset();
                REQUIRE(enc.emit_repair_planes(c_pl - T, qv, dual_only_scr) == Status::Ok);
                fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, max_w,
                                          packed.data());
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_pl, oracle_buf.data());
                REQUIRE(std::memcmp(packed.data(), oracle_buf.data(), max_w) == 0);
            }
        }

        // (2) U3-P0-1: Fixed-slot ParallelForFn invoking empty [chunks, chunks) and [0, 0) ranges
        //     (both serially and concurrently across 8 OS threads) on odd S=1409 under Scalar &
        //     host ISA — reproduces Astra's exact 2-leaf corruption case and verifies 0 diff.
        {
            auto serial_fixed8_dispatch = [](void* /*ctx*/, size_t begin, size_t end,
                                             ParallelRangeFn task, void* task_ctx) noexcept {
                const size_t n = (end > begin) ? (end - begin) : 0u;
                constexpr uint32_t kSlots = 8u;
                // Explicitly pass empty [begin, begin) and trailing [end, end) slots!
                task(task_ctx, 0u, begin, begin);
                for (uint32_t slot = 0u; slot < kSlots; ++slot) {
                    const size_t b = begin + std::min<size_t>(static_cast<size_t>(slot), n);
                    const size_t e = begin + std::min<size_t>(static_cast<size_t>(slot) + 1u, n);
                    task(task_ctx, slot, b, e);
                }
                if (n > kSlots) {
                    task(task_ctx, 0u, begin + kSlots, end);
                }
            };
            auto mt_fixed8_dispatch = [](void* /*ctx*/, size_t begin, size_t end,
                                         ParallelRangeFn task, void* task_ctx) noexcept {
                const size_t n = (end > begin) ? (end - begin) : 0u;
                constexpr uint32_t kSlots = 8u;
                std::thread workers[kSlots];
                for (uint32_t slot = 0u; slot < kSlots; ++slot) {
                    const size_t b = begin + std::min<size_t>(static_cast<size_t>(slot), n);
                    const size_t e = (slot + 1u == kSlots && n > kSlots)
                                         ? end
                                         : (begin + std::min<size_t>(static_cast<size_t>(slot) + 1u, n));
                    workers[slot] = std::thread([task, task_ctx, slot, b, e]() noexcept {
                        task(task_ctx, slot, b, e);
                    });
                }
                for (uint32_t slot = 0u; slot < kSlots; ++slot) {
                    workers[slot].join();
                }
            };

            const ParallelForFn fixed_pfs[2] = {
                ParallelForFn{serial_fixed8_dispatch, nullptr, 8u},
                ParallelForFn{mt_fixed8_dispatch, nullptr, 8u},
            };

            const uint32_t K = 1024u;
            const uint32_t T = 1024u;
            const uint32_t log_t = 10u;
            const size_t S = 1409u;
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x03900101ull);

            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;

            const IsaLevel test_isas[2] = {IsaLevel::Scalar, supported_isa()};
            for (IsaLevel isa : test_isas) {
                ScopedIsaOverride sg(isa);
                for (const ParallelForFn& pf : fixed_pfs) {
                    Workspace ews(FountainEncoder::required_workspace_bytes(K, S, cfg));
                    Workspace sws(FountainEncoder::required_emit_scratch_bytes(K, S, 8u));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ews, cfg) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                    const ConstQuarterPlaneView poly = enc.polynomial_planes();

                    // Two consecutive 256-packet leaves at 0x12340000 (hits ensure_epoch_dual_ +
                    // fresh DFS + advancing DFS with empty [chunks, chunks) worker slots!).
                    std::vector<uint8_t> out(512u * max_w, 0xAAu);
                    std::vector<uint8_t*> ptrs1(256u), ptrs2(256u);
                    for (uint32_t j = 0u; j < 256u; ++j) {
                        ptrs1[j] = out.data() + static_cast<size_t>(j) * max_w;
                        ptrs2[j] = out.data() + static_cast<size_t>(256u + j) * max_w;
                    }
                    sws.reset();
                    REQUIRE(enc.emit_repair_batch(0x12340000u - T, 256u, ptrs1.data(), sws, pf) ==
                            Status::Ok);
                    sws.reset();
                    REQUIRE(enc.emit_repair_batch(0x12340100u - T, 256u, ptrs2.data(), sws, pf) ==
                            Status::Ok);

                    std::vector<uint8_t> ref(max_w, 0u);
                    for (uint32_t j : {0u, 1u, 127u, 255u, 256u, 257u, 383u, 511u}) {
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, 0x12340000u + j,
                                                     ref.data());
                        REQUIRE(std::memcmp(out.data() + static_cast<size_t>(j) * max_w,
                                            ref.data(), max_w) == 0);
                    }
                }
            }
        }

        // (3) U3-P0-2: Valid boundary parallel_min_slab_bytes = SIZE_MAX - 63 with
        //     parallel_min_work_bytes = 1 and 2 workers (previously overflowed 2*min_par_dual -> 0
        //     and divided by zero in dfs_eval_leaf_!).
        {
            ThreadPool pool2(2u);
            FountainConfig max_slab_cfg{};
            max_slab_cfg.parallel_min_slab_bytes =
                std::numeric_limits<size_t>::max() - (kCacheLineBytes - 1u);
            max_slab_cfg.parallel_min_work_bytes = 1u;

            struct MaxSlabCase {
                uint32_t K;
                size_t S;
                uint32_t coord;
                uint32_t count;
            };
            const MaxSlabCase cases[] = {
                {32u, 13u, 0x00200000u, 16u},     // Exact Astra reproducer (K=32, S=13, DFS)
                {1024u, 1409u, 0x12340000u, 32u}, // Multi-leaf DFS + ensure_epoch_dual_
            };
            for (const MaxSlabCase& tc : cases) {
                const uint32_t T = next_pow2(tc.K);
                const uint32_t log_t = ceil_log2(tc.K);
                const size_t max_w = FountainEncoder::max_repair_wire_bytes(tc.S);
                BlockFixture fx;
                fx.init(tc.K, tc.S, 0x03900202ull ^ tc.K);

                Workspace ews(FountainEncoder::required_workspace_bytes(tc.K, tc.S, max_slab_cfg));
                Workspace sws(FountainEncoder::required_emit_scratch_bytes(tc.K, tc.S, 2u));
                FountainEncoder enc;
                REQUIRE(enc.reset(tc.K, tc.S, ews, max_slab_cfg) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pool2.parallel_for_fn()) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                std::vector<uint8_t> out(static_cast<size_t>(tc.count) * max_w, 0x55u);
                std::vector<uint8_t*> ptrs(tc.count);
                for (uint32_t j = 0u; j < tc.count; ++j) {
                    ptrs[j] = out.data() + static_cast<size_t>(j) * max_w;
                }
                sws.reset();
                REQUIRE(enc.emit_repair_batch(tc.coord - T, tc.count, ptrs.data(), sws,
                                              pool2.parallel_for_fn()) == Status::Ok);

                std::vector<uint8_t> ref(max_w, 0u);
                for (uint32_t j : {0u, tc.count / 2u, tc.count - 1u}) {
                    eval_poly_direct_gf32_oracle(poly, tc.K, T, log_t, tc.S, tc.coord + j,
                                                 ref.data());
                    REQUIRE(std::memcmp(ptrs[j], ref.data(), max_w) == 0);
                }
            }
        }
    }
}

void test_sequential_single_emit_dfs_promotion() {
    using namespace serval;
    std::printf("[Test 15] Sequential single-packet emit_repair()/emit_repair_planes() dfs_dual_ promotion...\n");

    const IsaLevel all_isas[] = {
        IsaLevel::Scalar,
        IsaLevel::Neon,
        IsaLevel::Ssse3,
        IsaLevel::Avx128,
        IsaLevel::Avx2,
        IsaLevel::Avx2Gfni,
        IsaLevel::Avx512,
        IsaLevel::Avx512Gfni,
    };

    // Helper: emit `count` consecutive packets starting at `start_coord` via single-packet
    // emit_repair() (and emit_repair_planes() on every 7th packet) and compare ALL `count`
    // packets byte-for-byte against a fresh emit_repair_batch() reference + direct oracle probes.
    auto verify_seq_single_run = [&](FountainEncoder& enc_single,
                                     FountainEncoder& enc_ref,
                                     uint32_t K,
                                     size_t S,
                                     uint32_t start_coord,
                                     uint32_t count,
                                     Workspace& sc_single,
                                     Workspace& sc_ref,
                                     bool mix_planes) {
        const uint32_t T = next_pow2(K);
        const uint32_t log_t = ceil_log2(K);
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        const size_t L = enc_single.plane_bytes();
        const uint32_t start_r = start_coord - T;

        std::vector<uint8_t> ref_buf(static_cast<size_t>(count) * max_w, 0xCCu);
        std::vector<uint8_t*> ref_ptrs(count);
        for (uint32_t i = 0u; i < count; ++i) {
            ref_ptrs[i] = ref_buf.data() + static_cast<size_t>(i) * max_w;
        }
        sc_ref.reset();
        REQUIRE(enc_ref.emit_repair_batch(start_r, count, ref_ptrs.data(), sc_ref) == Status::Ok);

        std::vector<uint8_t> got(max_w, 0xAAu);
        std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
        QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t ridx = start_r + i;
            const size_t expected_w = FountainEncoder::repair_wire_bytes_for_index(S, K, ridx);
            sc_single.reset();
            if (mix_planes && ((i % 7u) == 5u)) {
                REQUIRE(enc_single.emit_repair_planes(ridx, qv, sc_single) == Status::Ok);
                fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S,
                                          expected_w, got.data());
            } else {
                size_t got_w = 0u;
                REQUIRE(enc_single.emit_repair(ridx, got.data(), sc_single, &got_w) == Status::Ok);
                REQUIRE(got_w == expected_w);
            }
            REQUIRE(std::memcmp(got.data(), ref_ptrs[i], expected_w) == 0);
        }

        // Direct independent scalar GF(2^32) novel-basis oracle check on key boundary probes
        const ConstQuarterPlaneView poly = enc_single.polynomial_planes();
        std::vector<uint8_t> oracle_buf(max_w, 0u);
        const uint32_t probe_offs[] = {0u, 1u, 15u, 16u, 17u, 127u, 128u, 255u, 256u, count - 1u};
        for (uint32_t pi : probe_offs) {
            if (pi >= count) continue;
            const uint32_t c = start_coord + pi;
            const size_t expected_w = FountainEncoder::repair_wire_bytes_for_index(S, K, c - T);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle_buf.data());
            REQUIRE(std::memcmp(ref_ptrs[pi], oracle_buf.data(), expected_w) == 0);
        }
    };

    // 15a. K x S x Horizon matrix (Tier 1/2 start=0, epoch=1 65536, id=1M, id=4B+333)
    {
        const uint32_t ks[] = {1u, 16u, 32u, 64u, 128u, 256u, 1000u, 1024u, 4096u, 16384u, 65537u};
        for (uint32_t K : ks) {
            const uint32_t T = next_pow2(K);
            std::vector<size_t> ss;
            if (K <= 1024u) {
                ss = {1u, 13u, 1408u, 1409u};
            } else if (K <= 16384u) {
                ss = {13u, 1409u};
            } else {
                ss = {13u};
            }
            for (size_t S : ss) {
                BlockFixture fx;
                fx.init(K, S, 0x15A00000ull ^ (uint64_t{K} << 16u) ^ S);

                Workspace ws1(FountainEncoder::required_workspace_bytes(K, S));
                Workspace sc1(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                Workspace ws2(FountainEncoder::required_workspace_bytes(K, S));
                Workspace sc2(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                FountainEncoder enc_single, enc_ref;
                REQUIRE(enc_single.reset(K, S, ws1) == Status::Ok);
                REQUIRE(enc_ref.reset(K, S, ws2) == Status::Ok);
                REQUIRE(enc_single.encode_block(fx.src_ptrs.data()) == Status::Ok);
                REQUIRE(enc_ref.encode_block(fx.src_ptrs.data()) == Status::Ok);

                const uint32_t run_n = (K >= 16384u) ? 280u : 300u;
                // (i) start = 0 (coord = T: Tier 1->2 for K<=128, Tier 2 for K<=16384, epoch=2 for K=65537)
                verify_seq_single_run(enc_single, enc_ref, K, S, T, run_n, sc1, sc2, true);
                // (ii) epoch = 1 (65536) or epoch = 3 (196608) for K=65537
                const uint32_t ep1_c = (T <= 65536u) ? 65536u : 196608u;
                verify_seq_single_run(enc_single, enc_ref, K, S, ep1_c, run_n, sc1, sc2, true);
                // (iii) id = 1,000,000
                verify_seq_single_run(enc_single, enc_ref, K, S, 1000000u, run_n, sc1, sc2, true);
                // (iv) id = 4,000,000,333 (unaligned high epoch)
                verify_seq_single_run(enc_single, enc_ref, K, S, 4000000333u, run_n, sc1, sc2, true);
            }
        }

        // Dedicated fresh epoch-0 Tier-2 emit_repair_planes() Step 3 promotion check for
        // M <= 256 (log_m == dfs_leaf_log_): exercises ensure_epoch_dual_(0) inside
        // emit_repair_planes() with zero scratch at exact promotion offset and block boundary.
        for (uint32_t K : {32u, 64u, 128u, 256u}) {
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            const size_t S = 1409u;
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x15A90000ull ^ K);

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            Workspace zero_scr(0u);
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            const size_t L = enc.plane_bytes();
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            std::vector<uint8_t> packed(max_w), ref(max_w);

            const uint32_t start_c = 256u;
            const uint32_t start_r = start_c - T;
            const uint32_t promote_off = (T == 32u) ? 1u : 16u;
            const uint32_t total = T + 4u;
            for (uint32_t i = 0u; i < total; ++i) {
                const uint32_t ridx = start_r + i;
                const uint32_t c = start_c + i;
                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, ridx);
                if (i == 0u) {
                    sc.reset();
                    REQUIRE(enc.emit_repair_planes(ridx, qv, sc) == Status::Ok);
                } else {
                    // Calls 1..promote_off-1 hit cache_plane_ (for T>=64); call promote_off
                    // triggers Step 3 ensure_epoch_dual_(0) + dfs_eval_leaf_(0, ...); calls
                    // up to T-1 hit dfs_dual_; call T triggers Step 3 next block — ALL 0 scratch!
                    REQUIRE(enc.emit_repair_planes(ridx, qv, zero_scr) == Status::Ok);
                }
                if (i == 0u || i == promote_off || i == T - 1u || i == T || i == T + 1u) {
                    fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                              packed.data());
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, ref.data());
                    REQUIRE(std::memcmp(packed.data(), ref.data(), wl) == 0);
                }
            }
        }
    }

    // 15b. Epoch boundaries (65535->65536, 0xFFFEFFFF->0xFFFF0000) & 0xFFFFFFFF wraparound guard
    {
        const uint32_t bks[] = {32u, 64u, 128u, 256u, 1000u, 1024u, 16384u, 65537u};
        for (uint32_t K : bks) {
            const uint32_t T = next_pow2(K);
            const size_t S = (K <= 1024u) ? 1409u : 13u;
            BlockFixture fx;
            fx.init(K, S, 0x15B00000ull ^ K);

            Workspace ws1(FountainEncoder::required_workspace_bytes(K, S));
            Workspace sc1(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            Workspace ws2(FountainEncoder::required_workspace_bytes(K, S));
            Workspace sc2(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            FountainEncoder enc_single, enc_ref;
            REQUIRE(enc_single.reset(K, S, ws1) == Status::Ok);
            REQUIRE(enc_ref.reset(K, S, ws2) == Status::Ok);
            REQUIRE(enc_single.encode_block(fx.src_ptrs.data()) == Status::Ok);
            REQUIRE(enc_ref.encode_block(fx.src_ptrs.data()) == Status::Ok);

            if (T <= 65536u - 32u) {
                // Straddles 65535 -> 65536 (Tier 2 -> Tier 3 via sequential emit_repair!)
                verify_seq_single_run(enc_single, enc_ref, K, S, 65536u - 32u, 288u, sc1, sc2, true);
            }
            // Straddles 0xFFFEFFFF -> 0xFFFF0000
            verify_seq_single_run(enc_single, enc_ref, K, S, 0xFFFF0000u - 32u, 288u, sc1, sc2, true);
            // Ends at exact 0xFFFFFFFF (UINT32_MAX) — must not wrap dfs_end/cache_end/cache_blk_ + 1!
            verify_seq_single_run(enc_single, enc_ref, K, S, 0xFFFFFFD0u, 48u, sc1, sc2, true);
            // Follow-up emit_repair(0u) right after hitting 0xFFFFFFFF must remain exact!
            verify_seq_single_run(enc_single, enc_ref, K, S, T, 24u, sc1, sc2, false);
        }
    }

    // 15c. Interleaved emit_repair + emit_repair_planes + emit_repair_batch + surviving DFS leaf
    //      after random jump + warm reset/streaming finalize invalidation + move semantics
    {
        for (uint32_t K : {128u, 1000u, 1024u}) {
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            const size_t S = 1409u;
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx1, fx2;
            fx1.init(K, S, 0x15C10000ull ^ K);
            fx2.init(K, S, 0x15C20000ull ^ K);

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            Workspace zero_scr(0u);
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(enc.add_source_packet(i, fx1.src_ptrs[i]) == Status::Ok);
            }
            REQUIRE(enc.finalize_source() == Status::Ok);

            const ConstQuarterPlaneView poly1 = enc.polynomial_planes();
            const size_t L = enc.plane_bytes();
            std::vector<uint8_t> got(max_w), ref(max_w);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            auto check_one = [&](FountainEncoder& e, const ConstQuarterPlaneView& p,
                                 uint32_t coord, Workspace& use_sc) {
                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, coord - T);
                size_t gw = 0u;
                use_sc.reset();
                REQUIRE(e.emit_repair(coord - T, got.data(), use_sc, &gw) == Status::Ok);
                REQUIRE(gw == wl);
                eval_poly_direct_gf32_oracle(p, K, T, log_t, S, coord, ref.data());
                REQUIRE(std::memcmp(got.data(), ref.data(), wl) == 0);
            };
            auto check_one_planes = [&](FountainEncoder& e, const ConstQuarterPlaneView& p,
                                        uint32_t coord, Workspace& use_sc) {
                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, coord - T);
                use_sc.reset();
                REQUIRE(e.emit_repair_planes(coord - T, qv, use_sc) == Status::Ok);
                fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                          got.data());
                eval_poly_direct_gf32_oracle(p, K, T, log_t, S, coord, ref.data());
                REQUIRE(std::memcmp(got.data(), ref.data(), wl) == 0);
            };

            // (i) Interleave ALL THREE emit APIs on one encoder:
            //     active single stream -> emit_repair_batch ending right before a leaf boundary ->
            //     zero-scratch emit_repair_planes() -> zero-scratch emit_repair()!
            //     (Tier-2 Path B for K=1000/1024; Tier-3 Path A epoch=32 for K=128.)
            const uint32_t base_c = (K >= 1000u) ? T : (32u << 16u);
            const uint32_t single_len = (K >= 1000u) ? 300u : 150u;
            const uint32_t batch_len = (K >= 1000u) ? 468u : 234u;  // ends at +768 / +384 leaf edge
            const uint32_t leaf_edge = base_c + single_len + batch_len;
            for (uint32_t i = 0u; i < single_len; ++i) {
                if ((i % 7u) == 5u) {
                    check_one_planes(enc, poly1, base_c + i, sc);
                } else {
                    check_one(enc, poly1, base_c + i, sc);
                }
            }
            std::vector<uint8_t> bbuf(static_cast<size_t>(batch_len) * max_w);
            std::vector<uint8_t*> bptrs(batch_len);
            for (uint32_t i = 0u; i < batch_len; ++i) bptrs[i] = bbuf.data() + i * max_w;
            sc.reset();
            REQUIRE(enc.emit_repair_batch((base_c - T) + single_len, batch_len, bptrs.data(),
                                          sc) == Status::Ok);
            for (uint32_t bi : {uint32_t{0u}, batch_len - 1u}) {
                const uint32_t bc = base_c + single_len + bi;
                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, bc - T);
                eval_poly_direct_gf32_oracle(poly1, K, T, log_t, S, bc, ref.data());
                REQUIRE(std::memcmp(bptrs[bi], ref.data(), wl) == 0);
            }
            // Right at leaf boundary: MUST advance via Step 3 with ZERO scratch!
            check_one_planes(enc, poly1, leaf_edge, zero_scr);
            check_one(enc, poly1, leaf_edge + 1u, zero_scr);

            // (ii) Isolated random jump in Tier 3, then return to surviving cached DFS leaf
            //      with ZERO scratch (proves Step 1 DFS hit survives non-sequential Step 4 miss!).
            check_one(enc, poly1, 1000123u, sc);
            check_one(enc, poly1, leaf_edge + 2u, zero_scr);
            check_one_planes(enc, poly1, leaf_edge + 3u, zero_scr);

            // (iii) Backward seek inside same block
            check_one(enc, poly1, T + 5u, sc);

            // (iv) Move constructor & move assignment mid-sequential-DFS stream!
            for (uint32_t c = 4000000333u; c < 4000000360u; ++c) check_one(enc, poly1, c, sc);
            FountainEncoder enc2(std::move(enc));
            REQUIRE(!enc.initialized());
            for (uint32_t c = 4000000360u; c < 4000000600u; ++c) check_one(enc2, poly1, c, zero_scr);
            FountainEncoder enc3;
            enc3 = std::move(enc2);
            REQUIRE(!enc2.initialized());
            for (uint32_t c = 4000000600u; c < 4000000620u; ++c) check_one(enc3, poly1, c, zero_scr);

            // (v) Re-encode with completely different payload: encode_block() MUST invalidate!
            REQUIRE(enc3.encode_block(fx2.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly2 = enc3.polynomial_planes();
            for (uint32_t c = 4000000610u; c < 4000000640u; ++c) check_one(enc3, poly2, c, sc);
            const uint32_t probe_c = 4000000635u;
            const size_t probe_wl = FountainEncoder::repair_wire_bytes_for_index(S, K, probe_c - T);
            std::vector<uint8_t> fx2_saved(probe_wl);
            eval_poly_direct_gf32_oracle(poly2, K, T, log_t, S, probe_c, fx2_saved.data());

            // (vi) Warm reset() with caching ENABLED + streaming add_source_packet(fx1) +
            //      finalize_source(): previously cached probe_c MUST be invalidated!
            ws.reset();
            REQUIRE(enc3.reset(K, S, ws) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(enc3.add_source_packet(i, fx1.src_ptrs[i]) == Status::Ok);
            }
            REQUIRE(enc3.finalize_source() == Status::Ok);
            REQUIRE(enc3.emit_repair(probe_c - T, got.data(), zero_scr) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(enc3.emit_repair_planes(probe_c - T, qv, zero_scr) ==
                    Status::WorkspaceTooSmall);
            const ConstQuarterPlaneView poly1_re = enc3.polynomial_planes();
            check_one(enc3, poly1_re, probe_c, sc);
            REQUIRE(std::memcmp(got.data(), fx2_saved.data(), probe_wl) != 0);
        }
    }

    // 15d. Zero-scratch semantics, single_emit_cache_rows == 0 (both APIs), and SEQ-P1-1
    //      micro-cache epoch-hit accounting regression (K=65537, S=13, 8 MiB scratch)
    {
        const uint32_t K = 1024u;
        const uint32_t T = 1024u;
        const uint32_t log_t = 10u;
        const size_t S = 1408u;
        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        BlockFixture fx;
        fx.init(K, S, 0x15D00000ull);

        Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
        Workspace scr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        Workspace zero_scr(0u);
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, ews) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
        const ConstQuarterPlaneView poly = enc.polynomial_planes();
        const size_t L = enc.plane_bytes();
        std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
        QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

        std::vector<uint8_t> buf(max_w), ref(max_w);
        // Cold first call with 0-byte scratch MUST return WorkspaceTooSmall for BOTH APIs!
        REQUIRE(enc.emit_repair(0u, buf.data(), zero_scr) == Status::WorkspaceTooSmall);
        REQUIRE(enc.emit_repair_planes(0u, qv, zero_scr) == Status::WorkspaceTooSmall);
        REQUIRE(enc.emitted_repairs() == 0u);

        // Emit calls 0..15 with valid scratch (fills 16-row cache, calls 1..15 hit)
        for (uint32_t i = 0u; i < 16u; ++i) {
            scr.reset();
            REQUIRE(enc.emit_repair(i, buf.data(), scr) == Status::Ok);
        }
        // Call 16..520 (promotes into dfs_dual_ AND advances across leaf 0 -> 1 -> 2!) succeeds
        // with ZERO scratch bytes, proving 0-scratch dfs_dual_ operation!
        for (uint32_t i = 16u; i < 520u; ++i) {
            if ((i & 31u) == 0u) {
                REQUIRE(enc.emit_repair_planes(i, qv, zero_scr) == Status::Ok);
                fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, max_w,
                                          buf.data());
            } else {
                REQUIRE(enc.emit_repair(i, buf.data(), zero_scr) == Status::Ok);
            }
            if (i == 16u || i == 255u || i == 256u || i == 511u || i == 512u || i == 519u) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, ref.data());
                REQUIRE(std::memcmp(buf.data(), ref.data(), max_w) == 0);
            }
        }

        // single_emit_cache_rows == 0 disables caching completely for BOTH APIs!
        FountainConfig nocache{};
        nocache.single_emit_cache_rows = 0u;
        ews.reset();
        REQUIRE(enc.reset(K, S, ews, nocache) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
        for (uint32_t i = 0u; i < 20u; ++i) {
            scr.reset();
            REQUIRE(enc.emit_repair(i, buf.data(), scr) == Status::Ok);
        }
        REQUIRE(enc.emit_repair(20u, buf.data(), zero_scr) == Status::WorkspaceTooSmall);
        REQUIRE(enc.emit_repair_planes(20u, qv, zero_scr) == Status::WorkspaceTooSmall);

        // SEQ-P1-1 regression: K = 65537, S = 13 (T = 131072, M = 65536, dual_stride = 64B).
        // Emitting 0..15 must count all 16 hits toward last_t3_hits_ so a subsequent non-sequential
        // seek to index 32 with 8 MiB scratch takes the 4 MiB dual path instead of failing the
        // 16 MiB 4-plane fallback with WorkspaceTooSmall (tested for BOTH single APIs!).
        {
            const uint32_t K_hi = 65537u;
            const uint32_t T_hi = next_pow2(K_hi);
            const uint32_t log_t_hi = ceil_log2(K_hi);
            const size_t S_hi = 13u;
            const size_t wl_hi = FountainEncoder::max_repair_wire_bytes(S_hi);
            BlockFixture fx_hi;
            fx_hi.init(K_hi, S_hi, 0x15D65537ull);

            Workspace ws_hi(FountainEncoder::required_workspace_bytes(K_hi, S_hi));
            Workspace sc_full(FountainEncoder::required_emit_scratch_bytes(K_hi, S_hi, 1u));
            Workspace sc_8m(size_t{8u} * 1024u * 1024u);
            std::vector<uint8_t> out_hi(wl_hi), ref_hi(wl_hi);

            for (bool use_planes : {false, true}) {
                ws_hi.reset();
                FountainEncoder enc_hi;
                REQUIRE(enc_hi.reset(K_hi, S_hi, ws_hi) == Status::Ok);
                REQUIRE(enc_hi.encode_block(fx_hi.src_ptrs.data()) == Status::Ok);
                const ConstQuarterPlaneView poly_hi = enc_hi.polynomial_planes();
                const size_t L_hi = enc_hi.plane_bytes();
                std::vector<uint8_t> hp0(L_hi), hp1(L_hi), hp2(L_hi), hp3(L_hi);
                QuarterPlaneView hqv{{hp0.data(), hp1.data(), hp2.data(), hp3.data()}, L_hi, L_hi};

                for (uint32_t i = 0u; i < 16u; ++i) {
                    sc_full.reset();
                    if (use_planes) {
                        REQUIRE(enc_hi.emit_repair_planes(i, hqv, sc_full) == Status::Ok);
                    } else {
                        REQUIRE(enc_hi.emit_repair(i, out_hi.data(), sc_full) == Status::Ok);
                    }
                }
                sc_8m.reset();
                if (use_planes) {
                    REQUIRE(enc_hi.emit_repair_planes(32u, hqv, sc_8m) == Status::Ok);
                    fountain_pack_from_planes(hp0.data(), hp1.data(), hp2.data(), hp3.data(), S_hi,
                                              wl_hi, out_hi.data());
                } else {
                    REQUIRE(enc_hi.emit_repair(32u, out_hi.data(), sc_8m) == Status::Ok);
                }
                eval_poly_direct_gf32_oracle(poly_hi, K_hi, T_hi, log_t_hi, S_hi, T_hi + 32u,
                                             ref_hi.data());
                REQUIRE(std::memcmp(out_hi.data(), ref_hi.data(), wl_hi) == 0);
            }
        }
    }

    // 15e. All host ISAs + mid-run ISA switches across sequential emit_repair leaf boundaries
    {
        for (uint32_t K : {64u, 128u, 1000u, 1024u}) {
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            const size_t S = 1409u;
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x15E00000ull ^ K);

            const uint32_t starts[3] = {std::max<uint32_t>(T, 256u), 1000000u, 4000000333u};
            const uint32_t cnt = 280u;
            std::vector<std::vector<uint8_t>> scalar_ref(3u, std::vector<uint8_t>(cnt * max_w));

            {
                ScopedIsaOverride sg(IsaLevel::Scalar);
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                for (size_t si = 0u; si < 3u; ++si) {
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        sc.reset();
                        REQUIRE(enc.emit_repair((starts[si] - T) + i,
                                                scalar_ref[si].data() + i * max_w, sc) ==
                                Status::Ok);
                    }
                }
            }

            for (IsaLevel isa : all_isas) {
                if (!isa_supported(isa) || isa == IsaLevel::Scalar) continue;
                ScopedIsaOverride sg(isa);
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                std::vector<uint8_t> cur(max_w);
                for (size_t si = 0u; si < 3u; ++si) {
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t ridx = (starts[si] - T) + i;
                        const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, ridx);
                        sc.reset();
                        REQUIRE(enc.emit_repair(ridx, cur.data(), sc) == Status::Ok);
                        REQUIRE(std::memcmp(cur.data(), scalar_ref[si].data() + i * max_w, wl) ==
                                0);
                    }
                }
            }

            // Mid-run ISA switch (Scalar -> host max -> Scalar) during live sequential dfs_dual_:
            // final Scalar interval [270..529] crosses BOTH next leaf boundaries (435 high,
            // 512 aligned) with ZERO scratch, forcing Scalar to execute Step 3 dfs_eval_leaf_
            // directly on host-ISA-built right-sibling DFS state!
            if (supported_isa() != IsaLevel::Scalar && (K == 128u || K == 1024u)) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
                Workspace zero_scr(0u);
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws) == Status::Ok);
                {
                    ScopedIsaOverride sg(IsaLevel::Scalar);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                }
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                std::vector<uint8_t> cur(max_w), ref(max_w);
                for (uint32_t start_c : {std::max<uint32_t>(T, 256u), 4000000333u}) {
                    for (uint32_t i = 0u; i < 530u; ++i) {
                        const uint32_t c = start_c + i;
                        const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, c - T);
                        if (i < 40u) {
                            ScopedIsaOverride sg(IsaLevel::Scalar);
                            sc.reset();
                            REQUIRE(enc.emit_repair(c - T, cur.data(), sc) == Status::Ok);
                        } else if (i < 270u) {
                            sc.reset();
                            REQUIRE(enc.emit_repair(c - T, cur.data(), sc) == Status::Ok);
                        } else {
                            ScopedIsaOverride sg(IsaLevel::Scalar);
                            REQUIRE(enc.emit_repair(c - T, cur.data(), zero_scr) == Status::Ok);
                        }
                        if (i == 0u || i == 16u || i == 39u || i == 40u || i == 128u || i == 256u ||
                            i == 270u || i == 434u || i == 435u || i == 436u || i == 511u ||
                            i == 512u || i == 513u || i == 529u) {
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, ref.data());
                            REQUIRE(std::memcmp(cur.data(), ref.data(), wl) == 0);
                        }
                    }
                }
            }
        }
    }
}

void test_compact_framing_m1_var_and_session() {
    using namespace serval;
    std::printf("[Test 16] Mode 1 Compact Framing (M1-Var 4..16 B + M1-S4/M1-B6/M1-B8)...\n");

    // 16a. Compile-time constexpr proofs (ABI sizes, roundtrips, canonical rejections, session profiles)
    static_assert(sizeof(FountainPacketHeader) == 16u);
    static_assert(FountainPacketHeader::kEncodedBytes == 16u);
    static_assert(FountainPacketHeader::kMinCompactBytes == 4u);
    static_assert(FountainPacketHeader::kMaxCompactBytes == 16u);
    static_assert(FountainPacketHeader::kSessionId4Bytes == 4u);
    static_assert(FountainPacketHeader::kSessionBlk16Id4Bytes == 6u);
    static_assert(FountainPacketHeader::kSessionBlk32Id4Bytes == 8u);
    static_assert(FountainPacketHeader::compact_encoded_size_from_tag(0x00u) == 4u);
    static_assert(FountainPacketHeader::compact_encoded_size_from_tag(0x30u) == 0u);  // k_code == 3
    static_assert(FountainPacketHeader::compact_encoded_size_from_tag(0xEFu) == 16u);

    constexpr bool kConstexprOk = []() constexpr noexcept -> bool {
        auto rt = [](FountainPacketHeader h, size_t expect_sz) constexpr noexcept -> bool {
            if (!h.validate() || h.compact_serialized_size() != expect_sz) return false;
            uint8_t buf[20]{};
            size_t written = 0u;
            if (h.serialize_compact(ByteSpan{buf, sizeof(buf)}, written) != Status::Ok) return false;
            if (written != expect_sz) return false;
            if (FountainPacketHeader::compact_encoded_size_from_tag(buf[0]) != expect_sz) return false;
            FountainPacketHeader dec{};
            size_t consumed = 0u;
            if (FountainPacketHeader::deserialize_compact(
                    ConstByteSpan{buf, sizeof(buf)}, dec, consumed) != Status::Ok) return false;
            return consumed == expect_sz && dec.block_id == h.block_id &&
                   dec.packet_id == h.packet_id && dec.k == h.k &&
                   dec.payload_bytes == h.payload_bytes;
        };
        // 4 B min, 9 B typical MTU, 11 B 2^32 diode, 16 B max
        if (!rt(FountainPacketHeader{0u, 0u, 1u, 1u}, 4u)) return false;
        if (!rt(FountainPacketHeader{0u, 255u, 256u, 256u}, 4u)) return false;
        if (!rt(FountainPacketHeader{42u, 1024u, 1024u, 1408u}, 8u)) return false;
        if (!rt(FountainPacketHeader{500u, 1024u, 1024u, 1408u}, 9u)) return false;
        if (!rt(FountainPacketHeader{500u, 4000000333u, 1024u, 1408u}, 11u)) return false;
        if (!rt(FountainPacketHeader{0x10000u, 0x1000000u, FountainEncoder::kMaxK, 0x1000001u}, 16u)) {
            return false;
        }
        // Reject k_code == 3, non-canonical blk_code=1 with blk=0, s_m1 == UINT32_MAX
        uint8_t bad_k3[16] = {0x30u, 0u, 0u, 0u};
        FountainPacketHeader out{7u, 8u, 9u, 10u};
        size_t cons = 99u;
        if (FountainPacketHeader::deserialize_compact(ConstByteSpan{bad_k3, 16u}, out, cons) !=
            Status::InvalidArgument) return false;
        if (out.block_id != 7u || cons != 99u) return false;

        uint8_t bad_nc[16] = {0x01u, 0x00u, 0x00u, 0x00u, 0x00u};  // blk_code=1, blk=0
        if (FountainPacketHeader::deserialize_compact(ConstByteSpan{bad_nc, 16u}, out, cons) !=
            Status::InvalidArgument) return false;

        uint8_t bad_smax[16] = {0xC0u, 0x00u, 0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu};  // s_m1=UINT32_MAX
        if (FountainPacketHeader::deserialize_compact(ConstByteSpan{bad_smax, 16u}, out, cons) !=
            Status::InvalidArgument) return false;

        // Session-known profiles constexpr roundtrip
        FountainPacketHeader sh{0x1234u, 0x89ABCDEFu, 1024u, 1408u};
        uint8_t s4[4]{}, s6[6]{}, s8[8]{};
        if (sh.serialize_session_id4(ByteSpan{s4, 4u}) != Status::Ok) return false;
        if (sh.serialize_session_blk16_id4(ByteSpan{s6, 6u}) != Status::Ok) return false;
        if (sh.serialize_session_blk32_id4(ByteSpan{s8, 8u}) != Status::Ok) return false;
        FountainPacketHeader d4{}, d6{}, d8{};
        if (FountainPacketHeader::deserialize_session_id4(
                ConstByteSpan{s4, 4u}, 0x1234u, 1024u, 1408u, d4) != Status::Ok) return false;
        if (FountainPacketHeader::deserialize_session_blk16_id4(
                ConstByteSpan{s6, 6u}, 1024u, 1408u, d6) != Status::Ok) return false;
        if (FountainPacketHeader::deserialize_session_blk32_id4(
                ConstByteSpan{s8, 8u}, 1024u, 1408u, d8) != Status::Ok) return false;
        // ILP32 constexpr self-alias & wire-size overflow rejection (dependent lambda for LP64 portability)
        auto check_ilp32_ce = [](auto& ce_h) constexpr noexcept -> bool {
            if constexpr (std::is_same_v<size_t, std::remove_reference_t<decltype(ce_h.block_id)>>) {
                uint8_t ce_buf[16]{};
                if (ce_h.serialize_compact(ByteSpan{ce_buf, 16u}, ce_h.block_id) !=
                    Status::InvalidArgument) return false;
                if (ce_h.block_id != 1u || ce_h.packet_id != 2u) return false;
                const uint8_t min_wire[4] = {0x00u, 0x00u, 0x00u, 0x00u};
                if (FountainPacketHeader::deserialize_compact(
                        ConstByteSpan{min_wire, 4u}, ce_h, ce_h.packet_id) !=
                    Status::InvalidArgument) return false;
                if (ce_h.block_id != 1u || ce_h.packet_id != 2u) return false;
            }
            return true;
        };
        FountainPacketHeader ce_h{1u, 2u, 4u, 64u};
        if (!check_ilp32_ce(ce_h)) return false;
        if constexpr (sizeof(size_t) == 4u) {
            for (uint32_t bad_s : {0xFFFFFFFDu, 0xFFFFFFFEu, 0xFFFFFFFFu}) {
                FountainPacketHeader ovf_s{0u, 0u, 1u, bad_s};
                if (ovf_s.validate() || ovf_s.compact_serialized_size() != 0u) return false;
            }
        }
        return d4.packet_id == sh.packet_id && d6.block_id == sh.block_id &&
               d6.packet_id == sh.packet_id && d8.block_id == sh.block_id &&
               d8.packet_id == sh.packet_id;
    }();
    static_assert(kConstexprOk);
    REQUIRE(kConstexprOk);

    // 16b. Exhaustive 256-tag sweep of compact_encoded_size_from_tag()
    for (uint32_t t = 0u; t < 256u; ++t) {
        const uint8_t tag = static_cast<uint8_t>(t);
        const uint32_t blk_code = t & 0x03u;
        const uint32_t pid_code = (t >> 2u) & 0x03u;
        const uint32_t k_code = (t >> 4u) & 0x03u;
        const uint32_t s_code = (t >> 6u) & 0x03u;
        const size_t got = FountainPacketHeader::compact_encoded_size_from_tag(tag);
        if (k_code == 3u) {
            REQUIRE(got == 0u);
        } else {
            const size_t blk_b = (blk_code == 3u) ? 4u : blk_code;
            const size_t expect = 1u + blk_b + (pid_code + 1u) + (k_code + 1u) + (s_code + 1u);
            REQUIRE(got == expect);
            REQUIRE(got >= FountainPacketHeader::kMinCompactBytes);
            REQUIRE(got <= FountainPacketHeader::kMaxCompactBytes);
        }
    }

    // 16c. Exhaustive 4x4x3x4 width-combination & boundary sweep + bijection with make()
    {
        const uint32_t blks[] = {0u, 1u, 0xFFu, 0x100u, 0xFFFFu, 0x10000u, 0xFFFFFFFFu};
        const uint32_t ks[] = {1u, 2u, 3u, 256u, 257u, 1024u, 65536u, 65537u, FountainEncoder::kMaxK};
        std::vector<uint32_t> ss = {1u, 256u, 257u, 1408u, 65536u, 65537u, 16777216u, 16777217u,
                                    0xFFFFFFFCu};
        if (sizeof(size_t) > 4u) {
            ss.push_back(0xFFFFFFFFu);
        }
        for (uint32_t K : ks) {
            const uint32_t max_pid = K + FountainEncoder::max_repair_count(K) - 1u;
            const uint32_t pids[] = {0u, 0xFFu, 0x100u, 0xFFFFu, 0x10000u, 0xFFFFFFu, 0x1000000u,
                                     max_pid};
            for (uint32_t blk : blks) {
                for (uint32_t pid : pids) {
                    for (uint32_t S : ss) {
                        FountainPacketHeader mk{};
                        const bool made = FountainPacketHeader::make(blk, pid, K, S, mk);
                        REQUIRE(made);
                        REQUIRE(mk.validate());
                        REQUIRE(FountainEncoder::packet_wire_bytes(S, K, pid) != 0u);

                        const size_t expect_sz = mk.compact_serialized_size();
                        REQUIRE(expect_sz >= FountainPacketHeader::kMinCompactBytes);
                        REQUIRE(expect_sz <= FountainPacketHeader::kMaxCompactBytes);

                        uint8_t buf[24];
                        std::memset(buf, 0xA5, sizeof(buf));
                        size_t written = 12345u;
                        REQUIRE(mk.serialize_compact(ByteSpan{buf, sizeof(buf)}, written) ==
                                Status::Ok);
                        REQUIRE(written == expect_sz);
                        REQUIRE(FountainPacketHeader::compact_encoded_size_from_tag(buf[0]) ==
                                expect_sz);
                        // Trailing bytes past `written` MUST remain untouched
                        for (size_t i = written; i < sizeof(buf); ++i) {
                            REQUIRE(buf[i] == 0xA5u);
                        }

                        // Exact-size decode AND over-sized buffer (trailing payload bytes) decode
                        FountainPacketHeader dec{};
                        size_t consumed = 0u;
                        REQUIRE(FountainPacketHeader::deserialize_compact(
                                    ConstByteSpan{buf, expect_sz}, dec, consumed) == Status::Ok);
                        REQUIRE(consumed == expect_sz);
                        REQUIRE(dec.block_id == blk && dec.packet_id == pid && dec.k == K &&
                                dec.payload_bytes == S);

                        FountainPacketHeader dec2{};
                        size_t consumed2 = 0u;
                        REQUIRE(FountainPacketHeader::deserialize_compact(
                                    ConstByteSpan{buf, sizeof(buf)}, dec2, consumed2) ==
                                Status::Ok);
                        REQUIRE(consumed2 == expect_sz);
                        REQUIRE(dec2.block_id == blk && dec2.packet_id == pid && dec2.k == K &&
                                dec2.payload_bytes == S);

                        // Short-buffer rejection for BOTH serialize & deserialize (outputs untouched!)
                        uint8_t short_buf[16];
                        std::memset(short_buf, 0xCC, sizeof(short_buf));
                        FountainPacketHeader sentinel{11u, 22u, 33u, 44u};
                        size_t s_out = 777u;
                        REQUIRE(mk.serialize_compact(ByteSpan{short_buf, expect_sz - 1u}, s_out) ==
                                Status::InvalidSize);
                        REQUIRE(s_out == 777u);
                        for (uint8_t b : short_buf) REQUIRE(b == 0xCCu);
                        REQUIRE(FountainPacketHeader::deserialize_compact(
                                    ConstByteSpan{buf, expect_sz - 1u}, sentinel, s_out) ==
                                Status::InvalidSize);
                        REQUIRE(sentinel.block_id == 11u && sentinel.packet_id == 22u &&
                                sentinel.k == 33u && sentinel.payload_bytes == 44u &&
                                s_out == 777u);
                    }
                }
            }
        }
    }

    // 16d. Non-canonical width rejection, invalid fields, out-of-domain pids & Status precedence
    {
        auto expect_reject = [](const uint8_t* raw, size_t len, Status want) {
            FountainPacketHeader sentinel{101u, 202u, 303u, 404u};
            size_t cons = 888u;
            REQUIRE(FountainPacketHeader::deserialize_compact(
                        ConstByteSpan{raw, len}, sentinel, cons) == want);
            REQUIRE(sentinel.block_id == 101u && sentinel.packet_id == 202u &&
                    sentinel.k == 303u && sentinel.payload_bytes == 404u && cons == 888u);
        };

        // Helper to hand-craft arbitrary (possibly non-canonical) M1-Var encodings
        auto build_raw = [](uint32_t blk_c, uint32_t blk, uint32_t pid_c, uint32_t pid,
                            uint32_t k_c, uint32_t k_m1, uint32_t s_c, uint32_t s_m1,
                            uint8_t out[16]) -> size_t {
            out[0] = static_cast<uint8_t>(blk_c | (pid_c << 2u) | (k_c << 4u) | (s_c << 6u));
            size_t pos = 1u;
            auto put = [&](uint32_t v, size_t n) {
                for (size_t i = 0u; i < n; ++i) out[pos++] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            };
            put(blk, (blk_c == 3u) ? 4u : blk_c);
            put(pid, pid_c + 1u);
            put(k_m1, k_c + 1u);
            put(s_m1, s_c + 1u);
            return pos;
        };

        uint8_t raw[16]{};
        // Non-canonical block_id encodings
        expect_reject(raw, build_raw(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(2u, 0xFFu, 0u, 0u, 0u, 0u, 0u, 0u, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(3u, 0xFFFFu, 0u, 0u, 0u, 0u, 0u, 0u, raw), Status::InvalidArgument);
        // Non-canonical packet_id encodings
        expect_reject(raw, build_raw(0u, 0u, 1u, 0xFFu, 0u, 0u, 0u, 0u, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 2u, 0xFFFFu, 0u, 0u, 0u, 0u, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 3u, 0xFFFFFFu, 0u, 0u, 0u, 0u, raw), Status::InvalidArgument);
        // Non-canonical k_m1 encodings + k_m1 == 0xFFFFFF (k == kMaxDomainSize) + k_code == 3
        expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 1u, 0xFFu, 0u, 0u, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 2u, 0xFFFFu, 0u, 0u, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 2u, 0xFFFFFFu, 0u, 0u, raw), Status::InvalidArgument);
        for (uint32_t t = 0u; t < 256u; ++t) {
            if (((t >> 4u) & 3u) == 3u) {
                raw[0] = static_cast<uint8_t>(t);
                expect_reject(raw, 16u, Status::InvalidArgument);
            }
        }
        // Non-canonical s_m1 encodings + s_m1 == 0xFFFFFFFF (S wraparound)
        expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0xFFu, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 0u, 0u, 2u, 0xFFFFu, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 0u, 0u, 3u, 0xFFFFFFu, raw), Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 0u, 0u, 3u, 0xFFFFFFFFu, raw), Status::InvalidArgument);
        // Out-of-domain packet_id for non-pow2 K=3 (T=4 -> max pid=0xFFFFFFFE) & K=kMaxK
        expect_reject(raw, build_raw(0u, 0u, 3u, 0xFFFFFFFFu, 0u, 2u, 0u, 63u, raw),
                      Status::InvalidArgument);
        expect_reject(raw, build_raw(0u, 0u, 3u, 0xFFFFFFFFu, 2u, 0xFFFFFEu, 0u, 63u, raw),
                      Status::InvalidArgument);
        // On ILP32 (32-bit size_t), S in {0xFFFFFFFD..0xFFFFFFFF} overflows align_up(S, 4) ->
        // packet_wire_bytes() == 0 -> validate() and compact/session decode MUST reject!
        if constexpr (sizeof(size_t) == 4u) {
            for (uint32_t bad_ilp32_s : {0xFFFFFFFDu, 0xFFFFFFFEu, 0xFFFFFFFFu}) {
                FountainPacketHeader ih{0u, 0u, 1u, bad_ilp32_s};
                REQUIRE(!ih.validate());
                REQUIRE(ih.compact_serialized_size() == 0u);
                REQUIRE(FountainEncoder::packet_wire_bytes(bad_ilp32_s, 1u, 0u) == 0u);
                expect_reject(raw, build_raw(0u, 0u, 0u, 0u, 0u, 0u, 3u, bad_ilp32_s - 1u, raw),
                              Status::InvalidArgument);
                uint8_t z4[4]{};
                FountainPacketHeader keep_i{7u, 8u, 9u, 10u};
                REQUIRE(FountainPacketHeader::deserialize_session_id4(
                            ConstByteSpan{z4, 4u}, 0u, 1u, bad_ilp32_s, keep_i) ==
                        Status::InvalidArgument);
                REQUIRE(keep_i.block_id == 7u && keep_i.packet_id == 8u && keep_i.k == 9u &&
                        keep_i.payload_bytes == 10u);
            }
        }

        // Invalid headers on serialize_compact
        const FountainPacketHeader bad_hdrs[] = {
            FountainPacketHeader{0u, 0u, 0u, 64u},
            FountainPacketHeader{0u, 0u, kMaxDomainSize, 64u},
            FountainPacketHeader{0u, 0u, 4u, 0u},
            FountainPacketHeader{0u, 0xFFFFFFFFu, 3u, 64u},
            FountainPacketHeader{0u, 0xFFFFFFFFu, FountainEncoder::kMaxK, 64u},
        };
        uint8_t out_buf[16];
        std::memset(out_buf, 0x5Au, sizeof(out_buf));
        size_t wr = 555u;
        for (const auto& bh : bad_hdrs) {
            REQUIRE(!bh.validate());
            REQUIRE(bh.compact_serialized_size() == 0u);
            REQUIRE(bh.serialize_compact(ByteSpan{out_buf, sizeof(out_buf)}, wr) ==
                    Status::InvalidArgument);
            REQUIRE(wr == 555u);
            for (uint8_t b : out_buf) REQUIRE(b == 0x5Au);
            // Short span < 4 still returns InvalidSize before field validation (and leaves outputs untouched)
            REQUIRE(bh.serialize_compact(ByteSpan{out_buf, 3u}, wr) == Status::InvalidSize);
            REQUIRE(wr == 555u);
            for (uint8_t b : out_buf) REQUIRE(b == 0x5Au);
        }

        // Nullptr (default empty spans), short spans, pointer-range wrap (via range helper),
        // and strict-aliasing-clean overlap checks across ALL 8 helpers, verifying EVERY
        // writable output stays untouched on EVERY failure!
        FountainPacketHeader good{500u, 1024u, 1024u, 1408u};
        uint8_t valid_wire[16]{};
        size_t valid_len = 0u;
        REQUIRE(good.serialize_compact(ByteSpan{valid_wire, sizeof(valid_wire)}, valid_len) ==
                Status::Ok);
        REQUIRE(valid_len == 9u);

        auto hdr_eq = [](const FountainPacketHeader& a, const FountainPacketHeader& b) -> bool {
            return a.block_id == b.block_id && a.packet_id == b.packet_id &&
                   a.k == b.k && a.payload_bytes == b.payload_bytes;
        };
        const FountainPacketHeader kSeedHdr{1u, 2u, 3u, 4u};
        FountainPacketHeader tmp_hdr = kSeedHdr;
        size_t tmp_sz = 321u;
        auto check_untouched = [&]() {
            REQUIRE(hdr_eq(tmp_hdr, kSeedHdr));
            REQUIRE(tmp_sz == 321u);
            for (uint8_t b : out_buf) REQUIRE(b == 0x5Au);
        };

        // Nullptr (valid default-constructed empty spans with data() == nullptr) -> InvalidArgument
        const ByteSpan empty_mut{};
        const ConstByteSpan empty_const{};
        REQUIRE(good.serialize_compact(empty_mut, tmp_sz) == Status::InvalidArgument);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_compact(empty_const, tmp_hdr, tmp_sz) ==
                Status::InvalidArgument);
        check_untouched();
        REQUIRE(good.serialize_session_id4(empty_mut) == Status::InvalidArgument);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_session_id4(
                    empty_const, 0u, 1024u, 1408u, tmp_hdr) == Status::InvalidArgument);
        check_untouched();
        REQUIRE(good.serialize_session_blk16_id4(empty_mut) == Status::InvalidArgument);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_session_blk16_id4(
                    empty_const, 1024u, 1408u, tmp_hdr) == Status::InvalidArgument);
        check_untouched();
        REQUIRE(good.serialize_session_blk32_id4(empty_mut) == Status::InvalidArgument);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_session_blk32_id4(
                    empty_const, 1024u, 1408u, tmp_hdr) == Status::InvalidArgument);
        check_untouched();

        // Short spans -> InvalidSize (every writable buffer, header, and count remains untouched)
        REQUIRE(FountainPacketHeader::deserialize_compact(
                    ConstByteSpan{valid_wire, 0u}, tmp_hdr, tmp_sz) == Status::InvalidSize);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_compact(
                    ConstByteSpan{valid_wire, 3u}, tmp_hdr, tmp_sz) == Status::InvalidSize);
        check_untouched();
        REQUIRE(good.serialize_session_id4(ByteSpan{out_buf, 3u}) == Status::InvalidSize);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_session_id4(
                    ConstByteSpan{valid_wire, 3u}, 0u, 1024u, 1408u, tmp_hdr) == Status::InvalidSize);
        check_untouched();
        REQUIRE(good.serialize_session_blk16_id4(ByteSpan{out_buf, 5u}) == Status::InvalidSize);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_session_blk16_id4(
                    ConstByteSpan{valid_wire, 5u}, 1024u, 1408u, tmp_hdr) == Status::InvalidSize);
        check_untouched();
        REQUIRE(good.serialize_session_blk32_id4(ByteSpan{out_buf, 7u}) == Status::InvalidSize);
        check_untouched();
        REQUIRE(FountainPacketHeader::deserialize_session_blk32_id4(
                    ConstByteSpan{valid_wire, 7u}, 1024u, 1408u, tmp_hdr) == Status::InvalidSize);
        check_untouched();

        // Pointer wrap & defensive null checks directly via detail::fountain_check_disjoint_ranges
        // (avoids violating std::span(ptr, count) valid-range preconditions!)
        const size_t wrap_sz = std::numeric_limits<size_t>::max();
        const void* const high_ptr =
            reinterpret_cast<const void*>(std::numeric_limits<uintptr_t>::max() - uintptr_t{2u});
        REQUIRE(detail::fountain_check_disjoint_ranges(out_buf, wrap_sz, &good, sizeof(good)) ==
                Status::InvalidSize);
        REQUIRE(detail::fountain_check_disjoint_ranges(&good, sizeof(good), out_buf, wrap_sz) ==
                Status::InvalidSize);
        REQUIRE(detail::fountain_check_disjoint_ranges(high_ptr, 4u, &good, sizeof(good)) ==
                Status::InvalidSize);
        REQUIRE(detail::fountain_check_disjoint_ranges(&good, sizeof(good), high_ptr, 4u) ==
                Status::InvalidSize);
        REQUIRE(detail::fountain_check_disjoint_ranges(nullptr, 4u, &good, sizeof(good)) ==
                Status::InvalidArgument);
        REQUIRE(detail::fountain_check_disjoint_ranges(&good, sizeof(good), nullptr, 4u) ==
                Status::InvalidArgument);
        REQUIRE(detail::fountain_check_disjoint_ranges(&good, sizeof(good), &good.block_id,
                                                       sizeof(size_t)) == Status::InvalidArgument);
        REQUIRE(detail::fountain_check_disjoint_ranges(&good, sizeof(good), &good.packet_id,
                                                       sizeof(size_t)) == Status::InvalidArgument);

        // Strict-aliasing-clean & object-lifetime-clean overlap checks (including full trailing-span
        // overlap so trailing payload bytes past header width are also protected!)
        // (1) Live FountainPacketHeader viewed as bytes (legal unsigned char / uint8_t aliasing)
        FountainPacketHeader live_hdr = good;
        uint8_t* const live_bytes = reinterpret_cast<uint8_t*>(&live_hdr);
        REQUIRE(live_hdr.serialize_compact(ByteSpan{live_bytes, sizeof(live_hdr)}, tmp_sz) ==
                Status::InvalidArgument);
        REQUIRE(hdr_eq(live_hdr, good) && tmp_sz == 321u);
        REQUIRE(live_hdr.serialize_session_id4(ByteSpan{live_bytes, sizeof(live_hdr)}) ==
                Status::InvalidArgument);
        REQUIRE(hdr_eq(live_hdr, good));
        REQUIRE(live_hdr.serialize_session_blk16_id4(ByteSpan{live_bytes, sizeof(live_hdr)}) ==
                Status::InvalidArgument);
        REQUIRE(hdr_eq(live_hdr, good));
        REQUIRE(live_hdr.serialize_session_blk32_id4(ByteSpan{live_bytes, sizeof(live_hdr)}) ==
                Status::InvalidArgument);
        REQUIRE(hdr_eq(live_hdr, good));

        // (2) Trailing-span overlap on deserialize_* (valid wire in [0..8], live header in [16..31])
        {
            alignas(16) uint8_t ov_in[32];
            std::memset(ov_in, 0xEE, sizeof(ov_in));
            std::memcpy(ov_in, valid_wire, valid_len);
            FountainPacketHeader* const h_tail =
                ::new (static_cast<void*>(ov_in + 16u)) FountainPacketHeader{11u, 22u, 33u, 44u};
            const FountainPacketHeader kTailSeed{11u, 22u, 33u, 44u};
            REQUIRE(FountainPacketHeader::deserialize_compact(
                        ConstByteSpan{ov_in, sizeof(ov_in)}, *h_tail, tmp_sz) ==
                    Status::InvalidArgument);
            REQUIRE(hdr_eq(*h_tail, kTailSeed) && tmp_sz == 321u);
            REQUIRE(FountainPacketHeader::deserialize_session_id4(
                        ConstByteSpan{ov_in, sizeof(ov_in)}, 0u, 1024u, 1408u, *h_tail) ==
                    Status::InvalidArgument);
            REQUIRE(hdr_eq(*h_tail, kTailSeed));
            REQUIRE(FountainPacketHeader::deserialize_session_blk16_id4(
                        ConstByteSpan{ov_in, sizeof(ov_in)}, 1024u, 1408u, *h_tail) ==
                    Status::InvalidArgument);
            REQUIRE(hdr_eq(*h_tail, kTailSeed));
            REQUIRE(FountainPacketHeader::deserialize_session_blk32_id4(
                        ConstByteSpan{ov_in, sizeof(ov_in)}, 1024u, 1408u, *h_tail) ==
                    Status::InvalidArgument);
            REQUIRE(hdr_eq(*h_tail, kTailSeed));
        }

        // (3) Trailing-span overlap on serialize_* (writable prefix [0..15], live header in [16..31])
        {
            alignas(16) uint8_t ov_out[32];
            std::memset(ov_out, 0xDD, sizeof(ov_out));
            FountainPacketHeader* const h_out =
                ::new (static_cast<void*>(ov_out + 16u)) FountainPacketHeader(good);
            auto check_prefix_dd = [&]() {
                for (size_t i = 0u; i < 16u; ++i) REQUIRE(ov_out[i] == 0xDDu);
                REQUIRE(hdr_eq(*h_out, good));
                REQUIRE(tmp_sz == 321u);
            };
            REQUIRE(h_out->serialize_compact(ByteSpan{ov_out, sizeof(ov_out)}, tmp_sz) ==
                    Status::InvalidArgument);
            check_prefix_dd();
            REQUIRE(h_out->serialize_session_id4(ByteSpan{ov_out, sizeof(ov_out)}) ==
                    Status::InvalidArgument);
            check_prefix_dd();
            REQUIRE(h_out->serialize_session_blk16_id4(ByteSpan{ov_out, sizeof(ov_out)}) ==
                    Status::InvalidArgument);
            check_prefix_dd();
            REQUIRE(h_out->serialize_session_blk32_id4(ByteSpan{ov_out, sizeof(ov_out)}) ==
                    Status::InvalidArgument);
            check_prefix_dd();
        }

        // (4) Trailing-span overlap with live size_t out_written / out_consumed in [16..23]
        {
            alignas(16) uint8_t ov_cnt[32];
            std::memset(ov_cnt, 0xBB, sizeof(ov_cnt));
            std::memcpy(ov_cnt, valid_wire, valid_len);
            size_t* const c_tail = ::new (static_cast<void*>(ov_cnt + 16u)) size_t{999u};
            REQUIRE(FountainPacketHeader::deserialize_compact(
                        ConstByteSpan{ov_cnt, sizeof(ov_cnt)}, tmp_hdr, *c_tail) ==
                    Status::InvalidArgument);
            REQUIRE(hdr_eq(tmp_hdr, kSeedHdr) && *c_tail == 999u);

            std::memset(ov_cnt, 0xBB, 16u);
            REQUIRE(good.serialize_compact(ByteSpan{ov_cnt, sizeof(ov_cnt)}, *c_tail) ==
                    Status::InvalidArgument);
            for (size_t i = 0u; i < 16u; ++i) REQUIRE(ov_cnt[i] == 0xBBu);
            for (size_t i = 16u + sizeof(size_t); i < sizeof(ov_cnt); ++i) {
                REQUIRE(ov_cnt[i] == 0xBBu);
            }
            REQUIRE(*c_tail == 999u);
        }

        // (5) Direct ILP32 live header-member vs size_t count overlap at runtime
        auto check_ilp32_rt = [&](auto& ilp_h) {
            if constexpr (std::is_same_v<size_t, std::remove_reference_t<decltype(ilp_h.block_id)>>) {
                REQUIRE(ilp_h.serialize_compact(ByteSpan{out_buf, sizeof(out_buf)}, ilp_h.block_id) ==
                        Status::InvalidArgument);
                REQUIRE(hdr_eq(ilp_h, good));
                for (uint8_t b : out_buf) REQUIRE(b == 0x5Au);
                REQUIRE(FountainPacketHeader::deserialize_compact(
                            ConstByteSpan{valid_wire, valid_len}, ilp_h, ilp_h.packet_id) ==
                        Status::InvalidArgument);
                REQUIRE(hdr_eq(ilp_h, good));
            }
        };
        FountainPacketHeader ilp_h = good;
        check_ilp32_rt(ilp_h);

        // Session M1-B6 block_id > 0xFFFF rejection & wire byte-order checks
        FountainPacketHeader big_blk{0x10000u, 0x01020304u, 1024u, 1408u};
        std::memset(out_buf, 0x33u, sizeof(out_buf));
        REQUIRE(big_blk.serialize_session_blk16_id4(ByteSpan{out_buf, 6u}) ==
                Status::InvalidArgument);
        for (size_t i = 0u; i < 6u; ++i) REQUIRE(out_buf[i] == 0x33u);

        FountainPacketHeader exact_s{0xABCDu, 0x11223344u, 1024u, 1408u};
        uint8_t w4[4]{}, w6[6]{}, w8[8]{};
        REQUIRE(exact_s.serialize_session_id4(ByteSpan{w4, 4u}) == Status::Ok);
        REQUIRE(w4[0] == 0x44u && w4[1] == 0x33u && w4[2] == 0x22u && w4[3] == 0x11u);
        REQUIRE(exact_s.serialize_session_blk16_id4(ByteSpan{w6, 6u}) == Status::Ok);
        REQUIRE(w6[0] == 0xCDu && w6[1] == 0xABu && w6[2] == 0x44u && w6[3] == 0x33u &&
                w6[4] == 0x22u && w6[5] == 0x11u);
        REQUIRE(big_blk.serialize_session_blk32_id4(ByteSpan{w8, 8u}) == Status::Ok);
        REQUIRE(w8[0] == 0x00u && w8[1] == 0x00u && w8[2] == 0x01u && w8[3] == 0x00u &&
                w8[4] == 0x04u && w8[5] == 0x03u && w8[6] == 0x02u && w8[7] == 0x01u);
        // Session decode rejects invalid session_k / session_s / out-of-domain pid (keep untouched after EACH!)
        const FountainPacketHeader kKeepSeed{9u, 8u, 7u, 6u};
        FountainPacketHeader keep = kKeepSeed;
        REQUIRE(FountainPacketHeader::deserialize_session_id4(
                    ConstByteSpan{w4, 4u}, 0u, 0u, 1408u, keep) == Status::InvalidArgument);
        REQUIRE(hdr_eq(keep, kKeepSeed));
        REQUIRE(FountainPacketHeader::deserialize_session_blk16_id4(
                    ConstByteSpan{w6, 6u}, 1024u, 0u, keep) == Status::InvalidArgument);
        REQUIRE(hdr_eq(keep, kKeepSeed));
        uint8_t pid_ff[8] = {0x01u, 0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu};
        REQUIRE(FountainPacketHeader::deserialize_session_blk16_id4(
                    ConstByteSpan{pid_ff, 6u}, 3u, 64u, keep) == Status::InvalidArgument);
        REQUIRE(hdr_eq(keep, kKeepSeed));
        REQUIRE(FountainPacketHeader::deserialize_session_blk32_id4(
                    ConstByteSpan{w8, 8u}, 0u, 1408u, keep) == Status::InvalidArgument);
        REQUIRE(hdr_eq(keep, kKeepSeed));
    }

    // 16e. End-to-end FountainEncoder -> M1-Var / M1-S4 / M1-B6 / M1-B8 -> FountainDecoder
    {
        const uint32_t K = 100u;
        const size_t S = 1409u;  // odd S across Tier 1 -> Tier 2 -> Tier 3
        const uint32_t blk_id = 777u;
        BlockFixture fx;
        fx.init(K, S, 0x16E00000ull);

        Workspace ews(FountainEncoder::required_workspace_bytes(K, S));
        Workspace escr(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        Workspace dws(FountainDecoder::required_workspace_bytes(K, S));
        FountainEncoder enc;
        FountainDecoder dec;
        REQUIRE(enc.reset(K, S, ews) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
        REQUIRE(dec.reset(K, S, dws) == Status::Ok);

        const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
        std::vector<uint8_t> datagram(FountainPacketHeader::kMaxCompactBytes + max_w);
        // Mix 50 surviving source packets + 50 repairs spanning Tier 1, Tier 2, and Tier 3 (4B+333)
        // using all 4 framing profiles cyclically!
        for (uint32_t i = 0u; i < 50u; ++i) {
            const uint32_t pid = i * 2u;
            FountainPacketHeader h{};
            REQUIRE(FountainPacketHeader::make(blk_id, pid, K, S, h));
            size_t hlen = 0u;
            const uint32_t mode = i & 3u;
            if (mode == 0u) {
                REQUIRE(h.serialize_compact(ByteSpan{datagram.data(), datagram.size()}, hlen) ==
                        Status::Ok);
            } else if (mode == 1u) {
                REQUIRE(h.serialize_session_id4(ByteSpan{datagram.data(), datagram.size()}) ==
                        Status::Ok);
                hlen = FountainPacketHeader::kSessionId4Bytes;
            } else if (mode == 2u) {
                REQUIRE(h.serialize_session_blk16_id4(
                            ByteSpan{datagram.data(), datagram.size()}) == Status::Ok);
                hlen = FountainPacketHeader::kSessionBlk16Id4Bytes;
            } else {
                REQUIRE(h.serialize_session_blk32_id4(
                            ByteSpan{datagram.data(), datagram.size()}) == Status::Ok);
                hlen = FountainPacketHeader::kSessionBlk32Id4Bytes;
            }
            std::memcpy(datagram.data() + hlen, fx.src_ptrs[pid], S);

            FountainPacketHeader rx{};
            size_t rx_h = 0u;
            if (mode == 0u) {
                REQUIRE(FountainPacketHeader::deserialize_compact(
                            ConstByteSpan{datagram.data(), hlen + S}, rx, rx_h) == Status::Ok);
            } else if (mode == 1u) {
                REQUIRE(FountainPacketHeader::deserialize_session_id4(
                            ConstByteSpan{datagram.data(), hlen + S}, blk_id, K,
                            static_cast<uint32_t>(S), rx) == Status::Ok);
                rx_h = FountainPacketHeader::kSessionId4Bytes;
            } else if (mode == 2u) {
                REQUIRE(FountainPacketHeader::deserialize_session_blk16_id4(
                            ConstByteSpan{datagram.data(), hlen + S}, K,
                            static_cast<uint32_t>(S), rx) == Status::Ok);
                rx_h = FountainPacketHeader::kSessionBlk16Id4Bytes;
            } else {
                REQUIRE(FountainPacketHeader::deserialize_session_blk32_id4(
                            ConstByteSpan{datagram.data(), hlen + S}, K,
                            static_cast<uint32_t>(S), rx) == Status::Ok);
                rx_h = FountainPacketHeader::kSessionBlk32Id4Bytes;
            }
            REQUIRE(rx_h == hlen && rx.block_id == blk_id && rx.packet_id == pid && rx.k == K &&
                    rx.payload_bytes == S);
            const size_t wl = FountainEncoder::packet_wire_bytes(rx.payload_bytes, rx.k, rx.packet_id);
            REQUIRE(wl == S);
            REQUIRE(dec.add_packet(rx.packet_id, datagram.data() + rx_h, wl) == Status::Ok);
        }

        const uint32_t rep_bases[3] = {0u, 200u, 4000000333u - next_pow2(K)};
        for (uint32_t j = 0u; j < 50u; ++j) {
            const uint32_t ridx = rep_bases[j % 3u] + (j / 3u);
            const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx);
            FountainPacketHeader h{};
            REQUIRE(FountainPacketHeader::make(blk_id, pid, K, S, h));
            size_t hlen = 0u;
            REQUIRE(h.serialize_compact(ByteSpan{datagram.data(), datagram.size()}, hlen) ==
                    Status::Ok);
            size_t plen = 0u;
            escr.reset();
            REQUIRE(enc.emit_repair(ridx, datagram.data() + hlen, escr, &plen) == Status::Ok);

            FountainPacketHeader rx{};
            size_t rx_h = 0u;
            REQUIRE(FountainPacketHeader::deserialize_compact(
                        ConstByteSpan{datagram.data(), hlen + plen}, rx, rx_h) == Status::Ok);
            REQUIRE(rx_h == hlen && rx.packet_id == pid);
            const size_t expected_wl =
                FountainEncoder::packet_wire_bytes(rx.payload_bytes, rx.k, rx.packet_id);
            REQUIRE(expected_wl == plen);
            REQUIRE(dec.add_packet(rx.packet_id, datagram.data() + rx_h, expected_wl) ==
                    Status::Ok);
        }
        REQUIRE(dec.can_decode());
        std::vector<uint8_t> rec_buf(static_cast<size_t>(K) * S, 0u);
        std::vector<uint8_t*> rec_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) rec_ptrs[i] = rec_buf.data() + static_cast<size_t>(i) * S;
        REQUIRE(dec.decode(rec_ptrs.data()) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            REQUIRE(std::memcmp(rec_ptrs[i], fx.src_ptrs[i], S) == 0);
        }
    }
}

void test_fountain_cache_policy() {
    using namespace serval;
    std::printf("[Test 17] FountainEncoder Opt-In FountainCachePolicy (Full/NoDfs/Minimal RAM & Parity)...\n");

    // 17a. Zero sizeof / ABI growth verification across LP64, i386, and x32
    static_assert(sizeof(FountainCachePolicy) == 1u);
#if defined(__x86_64__) && !defined(__ILP32__)
    static_assert(sizeof(FountainConfig) == 48u);
    static_assert(sizeof(FountainEncoder) == 320u);
#elif defined(__i386__)
    static_assert(sizeof(FountainConfig) == 32u);
    static_assert(sizeof(FountainEncoder) == 212u);
#elif defined(__x86_64__) && defined(__ILP32__)
    static_assert(sizeof(FountainConfig) == 32u);
    static_assert(sizeof(FountainEncoder) == 216u);
#endif

    // 17b. Persistent RAM footprint reduction (including K=16,384, S=64 KiB: 3.01 -> 2.01 -> 1.004 GiB)
    {
        if constexpr (sizeof(size_t) >= 8u) {
            const size_t full_64k = FountainEncoder::required_workspace_bytes(
                16384u, 65536u, FountainCachePolicy::Full);
            const size_t def_64k = FountainEncoder::required_workspace_bytes(16384u, 65536u);
            const size_t nodfs_64k = FountainEncoder::required_workspace_bytes(
                16384u, 65536u, FountainCachePolicy::NoDfs);
            const size_t min_64k = FountainEncoder::required_workspace_bytes(
                16384u, 65536u, FountainCachePolicy::Minimal);
            REQUIRE(full_64k == def_64k);
            REQUIRE(full_64k > size_t{3000000000ull});
            REQUIRE(nodfs_64k < full_64k - size_t{1000000000ull});
            REQUIRE(min_64k < nodfs_64k - size_t{1000000000ull});
            REQUIRE(min_64k < size_t{1100000000ull});
            // >= 66% RAM savings under Minimal vs Full
            REQUIRE(min_64k * size_t{3u} <= full_64k + size_t{4u} * 1024u * 1024u);
        }

        for (uint32_t K : {1u, 16u, 32u, 64u, 1024u, 65537u}) {
            for (size_t S : {size_t{13u}, size_t{1408u}, size_t{1409u}}) {
                const size_t rf = FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::Full);
                const size_t rdef = FountainEncoder::required_workspace_bytes(K, S);
                const size_t rn = FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs);
                const size_t rm = FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::Minimal);
                REQUIRE(rf == rdef);
                REQUIRE(rm > 0u && rm <= rn && rn <= rf);
                if (K >= 32u) {
                    REQUIRE(rn < rf);
                }
                if (K >= 2u) {
                    REQUIRE(rm < rn);
                }
                const size_t sf = FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Full);
                const size_t sdef = FountainEncoder::required_emit_scratch_bytes(K, S, 1u);
                const size_t sn = FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::NoDfs);
                const size_t sm = FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Minimal);
                REQUIRE(sf == sdef);
                REQUIRE(sf == sn);
                REQUIRE(sm > 0u && sm <= sf);
            }
        }

        // Decoupling from Full's 3x persistent sum: choose (K, S) where poly_bytes fits in size_t
        // (~0.5 * SIZE_MAX) while Full's 3x sum overflows size_t -> Full returns 0, Minimal > 0,
        // and required_emit_scratch_bytes returns > 0!
        const uint32_t k_decouple = 65536u;
        const size_t s_decouple =
            (sizeof(size_t) >= 8u) ? (size_t{1u} << 47u) : (size_t{1u} << 15u);
        REQUIRE(FountainEncoder::required_workspace_bytes(
                    k_decouple, s_decouple, FountainCachePolicy::Full) == 0u);
        REQUIRE(FountainEncoder::required_workspace_bytes(
                    k_decouple, s_decouple, FountainCachePolicy::Minimal) > 0u);
        REQUIRE(FountainEncoder::required_emit_scratch_bytes(
                    k_decouple, s_decouple, 1u, FountainCachePolicy::Minimal) > 0u);
        REQUIRE(FountainEncoder::required_emit_scratch_bytes(k_decouple, s_decouple, 1u) > 0u);
        REQUIRE(FountainEncoder::required_emit_set_scratch_bytes(k_decouple, s_decouple, 16u, 1u) >
                0u);
    }

    // 17c. Invalid enum rejection, exact cache_policy() across K=1/16/1024, failed reset, and moves
    {
        const FountainCachePolicy bad_policies[] = {
            static_cast<FountainCachePolicy>(3u),
            static_cast<FountainCachePolicy>(255u),
        };
        FountainConfig cfg{};
        Workspace ws(FountainEncoder::required_workspace_bytes(64u, 1408u));
        FountainEncoder enc;
        REQUIRE(enc.cache_policy() == FountainCachePolicy::Full);

        for (FountainCachePolicy bp : bad_policies) {
            REQUIRE(FountainEncoder::required_workspace_bytes(64u, 1408u, bp) == 0u);
            REQUIRE(FountainEncoder::required_workspace_bytes(64u, 1408u, cfg, bp) == 0u);
            REQUIRE(FountainEncoder::required_emit_scratch_bytes(64u, 1408u, 1u, bp) == 0u);
            REQUIRE(FountainEncoder::required_emit_scratch_bytes(1u, 1408u, 1u, bp) == 0u);
            const Workspace::Mark m0 = ws.mark();
            REQUIRE(enc.reset(64u, 1408u, ws, bp) == Status::InvalidArgument);
            REQUIRE(enc.reset(64u, 1408u, ws, cfg, bp) == Status::InvalidArgument);
            REQUIRE(ws.mark().offset == m0.offset);
            REQUIRE(!enc.initialized());
        }

        // Exact policy retention even at K=1, K=16, and single_emit_cache_rows == 0 (no aliasing!)
        FountainConfig nocache{};
        nocache.single_emit_cache_rows = 0u;
        for (uint32_t K : {1u, 16u, 32u, 64u}) {
            for (FountainCachePolicy pol :
                 {FountainCachePolicy::Full, FountainCachePolicy::NoDfs,
                  FountainCachePolicy::Minimal}) {
                Workspace pws(FountainEncoder::required_workspace_bytes(K, 1408u, nocache, pol));
                FountainEncoder pe;
                REQUIRE(pe.reset(K, 1408u, pws, nocache, pol) == Status::Ok);
                REQUIRE(pe.cache_policy() == pol);

                // Failed reset must preserve prior initialized state, cache_policy(), and nonzero mark!
                Workspace tiny(8u);
                REQUIRE(pe.reset(K, 1408u, tiny, FountainCachePolicy::Full) ==
                        Status::WorkspaceTooSmall);
                REQUIRE(pe.initialized() && pe.cache_policy() == pol);
                const size_t live_used = pws.used();
                REQUIRE(live_used > 0u);
                REQUIRE(pe.reset(K, 1408u, pws, static_cast<FountainCachePolicy>(7u)) ==
                        Status::InvalidArgument);
                REQUIRE(pws.used() == live_used);
                REQUIRE(pe.initialized() && pe.cache_policy() == pol);

                // Move constructor & move assignment preserve cache_policy() and reset moved-from
                FountainEncoder pe2(std::move(pe));
                REQUIRE(!pe.initialized() && pe.cache_policy() == FountainCachePolicy::Full);
                REQUIRE(pe2.initialized() && pe2.cache_policy() == pol);
                FountainEncoder pe3;
                pe3 = std::move(pe2);
                REQUIRE(!pe2.initialized() && pe2.cache_policy() == FountainCachePolicy::Full);
                REQUIRE(pe3.initialized() && pe3.cache_policy() == pol);
            }
        }
    }

    // 17d. Bit-exact emission parity across Full, NoDfs, and Minimal (all tiers, all 4 emit APIs,
    //      streaming + bulk encode, odd S, 4B+333, and 4-thread parallel_for!)
    {
        ThreadPool pool(4u);
        const ParallelForFn pf = pool.parallel_for_fn();
        Workspace zero_scr(0u);

        for (uint32_t K : {1u, 16u, 32u, 64u, 128u, 256u, 1000u, 1024u}) {
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            for (size_t S : {size_t{1u}, size_t{13u}, size_t{1409u}}) {
                const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x17D00000ull ^ (uint64_t{K} << 16u) ^ S);

                Workspace ws_full(
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
                Workspace sc_full(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 4u, FountainCachePolicy::Full));
                FountainEncoder enc_full;
                REQUIRE(enc_full.reset(K, S, ws_full, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc_full.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);

                for (FountainCachePolicy pol :
                     {FountainCachePolicy::NoDfs, FountainCachePolicy::Minimal}) {
                    Workspace ws_p(FountainEncoder::required_workspace_bytes(K, S, pol));
                    Workspace sc_p(FountainEncoder::required_emit_scratch_bytes(K, S, 4u, pol));
                    FountainEncoder enc_p;
                    REQUIRE(enc_p.reset(K, S, ws_p, pol) == Status::Ok);
                    REQUIRE(enc_p.cache_policy() == pol);

                    // Streaming add_source_packet + finalize_source for NoDfs, bulk encode_block for Minimal
                    if (pol == FountainCachePolicy::NoDfs) {
                        for (uint32_t i = 0u; i < K; ++i) {
                            REQUIRE(enc_p.add_source_packet(i, fx.src_ptrs[i]) == Status::Ok);
                        }
                        REQUIRE(enc_p.finalize_source(pf) == Status::Ok);
                    } else {
                        REQUIRE(enc_p.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                    }

                    // (1) emit_repair & emit_repair_planes (direct 4-plane compare against Full!)
                    const size_t L = enc_p.plane_bytes();
                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    std::vector<uint8_t> rp0(L), rp1(L), rp2(L), rp3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                    QuarterPlaneView qv_ref{{rp0.data(), rp1.data(), rp2.data(), rp3.data()}, L, L};
                    std::vector<uint8_t> got(max_w), ref(max_w), oracle(max_w);

                    const uint32_t starts[] = {T, 65536u - 4u, 1000000u, 4000000333u};
                    for (uint32_t sc0 : starts) {
                        if (sc0 < T) continue;
                        const uint32_t r0 = sc0 - T;
                        for (uint32_t i = 0u; i < 24u; ++i) {
                            const uint32_t ridx = r0 + i;
                            const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, ridx);
                            if ((i % 5u) == 3u) {
                                sc_full.reset();
                                REQUIRE(enc_full.emit_repair_planes(ridx, qv_ref, sc_full) ==
                                        Status::Ok);
                                sc_p.reset();
                                REQUIRE(enc_p.emit_repair_planes(ridx, qv, sc_p) == Status::Ok);
                                REQUIRE(std::memcmp(p0.data(), rp0.data(), L) == 0);
                                REQUIRE(std::memcmp(p1.data(), rp1.data(), L) == 0);
                                REQUIRE(std::memcmp(p2.data(), rp2.data(), L) == 0);
                                REQUIRE(std::memcmp(p3.data(), rp3.data(), L) == 0);
                            } else {
                                sc_full.reset();
                                REQUIRE(enc_full.emit_repair(ridx, ref.data(), sc_full) ==
                                        Status::Ok);
                                sc_p.reset();
                                size_t gw = 0u;
                                REQUIRE(enc_p.emit_repair(ridx, got.data(), sc_p, &gw) ==
                                        Status::Ok);
                                REQUIRE(gw == wl);
                                REQUIRE(std::memcmp(got.data(), ref.data(), wl) == 0);
                            }
                        }
                    }

                    // (2) Verify exact cache-presence contract with zero_scr at K >= 64
                    if (K >= 64u) {
                        const uint32_t probe_r = (T < 256u) ? (256u - T) : 0u;  // Tier 2
                        sc_p.reset();
                        REQUIRE(enc_p.emit_repair(probe_r, got.data(), sc_p) == Status::Ok);
                        if (pol == FountainCachePolicy::Minimal) {
                            // Minimal disables cache_plane_ and dfs_dual_ -> zero_scr fails!
                            REQUIRE(enc_p.emit_repair(probe_r + 1u, got.data(), zero_scr) ==
                                    Status::WorkspaceTooSmall);
                            REQUIRE(enc_p.emit_repair_planes(probe_r + 1u, qv, zero_scr) ==
                                    Status::WorkspaceTooSmall);
                        } else {
                            // NoDfs keeps 16-row cache_plane_ (1..15 hit zero_scr) but omits
                            // dfs_dual_ (16 needs scratch)!
                            REQUIRE(enc_p.emit_repair(probe_r + 1u, got.data(), zero_scr) ==
                                    Status::Ok);
                            REQUIRE(enc_p.emit_repair(probe_r + 16u, got.data(), zero_scr) ==
                                    Status::WorkspaceTooSmall);
                        }
                    }

                    // (3) emit_repair_batch (serial + 4-thread parallel_for, straddling epochs & 4B+333)
                    for (uint32_t bstart : {uint32_t{0u}, uint32_t{65536u - 16u - T},
                                            uint32_t{4000000333u - T}}) {
                        if (bstart > FountainEncoder::max_repair_count(K) - 272u) continue;
                        const uint32_t bcnt = 272u;
                        std::vector<uint8_t> b_ref(bcnt * max_w), b_got(bcnt * max_w);
                        std::vector<uint8_t*> bp_ref(bcnt), bp_got(bcnt);
                        for (uint32_t i = 0u; i < bcnt; ++i) {
                            bp_ref[i] = b_ref.data() + i * max_w;
                            bp_got[i] = b_got.data() + i * max_w;
                        }
                        sc_full.reset();
                        REQUIRE(enc_full.emit_repair_batch(bstart, bcnt, bp_ref.data(), sc_full,
                                                           pf) == Status::Ok);
                        sc_p.reset();
                        REQUIRE(enc_p.emit_repair_batch(bstart, bcnt, bp_got.data(), sc_p, pf) ==
                                Status::Ok);
                        for (uint32_t i = 0u; i < bcnt; ++i) {
                            const size_t wl =
                                FountainEncoder::repair_wire_bytes_for_index(S, K, bstart + i);
                            REQUIRE(std::memcmp(bp_got[i], bp_ref[i], wl) == 0);
                        }
                        // Independent GF(2^32) oracle spot check
                        eval_poly_direct_gf32_oracle(enc_p.polynomial_planes(), K, T, log_t, S,
                                                     T + bstart + 17u, oracle.data());
                        const size_t wl17 =
                            FountainEncoder::repair_wire_bytes_for_index(S, K, bstart + 17u);
                        REQUIRE(std::memcmp(bp_got[17u], oracle.data(), wl17) == 0);
                    }

                    // (4) emit_repair_set (cross-tier scattered set with duplicates, 4-thread)
                    const uint32_t set_ids[8] = {
                        0u,
                        (256u >= T) ? (256u - T) : 1u,
                        (65536u >= T) ? (65536u - T) : 2u,
                        4000000333u - T,
                        0u,
                        FountainEncoder::max_repair_count(K) - 1u,
                        1000000u - T,
                        4000000333u - T,
                    };
                    std::vector<uint8_t> s_ref(8u * max_w), s_got(8u * max_w);
                    std::vector<uint8_t*> sp_ref(8u), sp_got(8u);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        sp_ref[i] = s_ref.data() + i * max_w;
                        sp_got[i] = s_got.data() + i * max_w;
                    }
                    Workspace set_sc(FountainEncoder::required_emit_set_scratch_bytes(K, S, 8u, 4u));
                    REQUIRE(enc_full.emit_repair_set(set_ids, 8u, sp_ref.data(), set_sc, pf) ==
                            Status::Ok);
                    set_sc.reset();
                    REQUIRE(enc_p.emit_repair_set(set_ids, 8u, sp_got.data(), set_sc, pf) ==
                            Status::Ok);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const size_t wl =
                            FountainEncoder::repair_wire_bytes_for_index(S, K, set_ids[i]);
                        REQUIRE(std::memcmp(sp_got[i], sp_ref[i], wl) == 0);
                    }
                }
            }
        }

        // Large-T (T > 65,536) parity check: K = 65537, S = 13 comparing ALL 4 emit APIs across
        // Full, NoDfs, and Minimal against ONE shared Full reference + direct GF(2^32) oracle!
        {
            const uint32_t K = 65537u;
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            const size_t S = 13u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x17D65537ull);

            Workspace ws_ref(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc_ref(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full));
            FountainEncoder enc_ref;
            REQUIRE(enc_ref.reset(K, S, ws_ref, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_ref.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly_ref = enc_ref.polynomial_planes();
            const size_t L_hi = enc_ref.plane_bytes();

            const uint32_t r0 = 65536u - 16u;  // straddles epoch 2 -> epoch 3
            const uint32_t set_hi[4] = {0u, r0 + 15u, r0 + 16u, 4000000333u - T};
            std::vector<uint8_t> b_ref(32u * wl), s_ref(4u * wl), oracle(wl);
            std::vector<uint8_t*> bp_ref(32u), sp_ref(4u);
            for (uint32_t i = 0u; i < 32u; ++i) bp_ref[i] = b_ref.data() + i * wl;
            for (uint32_t i = 0u; i < 4u; ++i) sp_ref[i] = s_ref.data() + i * wl;

            sc_ref.reset();
            REQUIRE(enc_ref.emit_repair_batch(r0, 32u, bp_ref.data(), sc_ref) == Status::Ok);
            Workspace set_sc_hi(FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u, 1u));
            REQUIRE(enc_ref.emit_repair_set(set_hi, 4u, sp_ref.data(), set_sc_hi) == Status::Ok);
            std::vector<uint8_t> single_ref(wl), packed_ref(wl);
            for (uint32_t idx : {0u, 15u, 16u, 31u}) {
                eval_poly_direct_gf32_oracle(poly_ref, K, T, log_t, S, T + r0 + idx, oracle.data());
                REQUIRE(std::memcmp(bp_ref[idx], oracle.data(), wl) == 0);
                sc_ref.reset();
                REQUIRE(enc_ref.emit_repair(r0 + idx, single_ref.data(), sc_ref) == Status::Ok);
                REQUIRE(std::memcmp(single_ref.data(), oracle.data(), wl) == 0);
            }
            for (uint32_t i = 0u; i < 4u; ++i) {
                eval_poly_direct_gf32_oracle(poly_ref, K, T, log_t, S, T + set_hi[i], oracle.data());
                REQUIRE(std::memcmp(sp_ref[i], oracle.data(), wl) == 0);
            }

            std::vector<uint8_t> rp0(L_hi), rp1(L_hi), rp2(L_hi), rp3(L_hi);
            QuarterPlaneView qv_ref{{rp0.data(), rp1.data(), rp2.data(), rp3.data()}, L_hi, L_hi};
            sc_ref.reset();
            REQUIRE(enc_ref.emit_repair_planes(r0 + 16u, qv_ref, sc_ref) == Status::Ok);
            fountain_pack_from_planes(rp0.data(), rp1.data(), rp2.data(), rp3.data(), S, wl,
                                      packed_ref.data());
            eval_poly_direct_gf32_oracle(poly_ref, K, T, log_t, S, T + r0 + 16u, oracle.data());
            REQUIRE(std::memcmp(packed_ref.data(), oracle.data(), wl) == 0);

            for (FountainCachePolicy pol :
                 {FountainCachePolicy::NoDfs, FountainCachePolicy::Minimal}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

                std::vector<uint8_t> bbuf(32u * wl), sbuf(4u * wl), out(wl);
                std::vector<uint8_t*> bptrs(32u), sptrs(4u);
                for (uint32_t i = 0u; i < 32u; ++i) bptrs[i] = bbuf.data() + i * wl;
                for (uint32_t i = 0u; i < 4u; ++i) sptrs[i] = sbuf.data() + i * wl;

                // 1) emit_repair_batch vs shared Full reference
                sc.reset();
                REQUIRE(enc.emit_repair_batch(r0, 32u, bptrs.data(), sc) == Status::Ok);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    REQUIRE(std::memcmp(bptrs[i], bp_ref[i], wl) == 0);
                }
                // 2) emit_repair vs shared Full reference
                for (uint32_t idx : {0u, 15u, 16u, 31u}) {
                    sc.reset();
                    REQUIRE(enc.emit_repair(r0 + idx, out.data(), sc) == Status::Ok);
                    REQUIRE(std::memcmp(out.data(), bp_ref[idx], wl) == 0);
                }
                // 3) emit_repair_planes (all 4 planes) vs shared Full reference
                std::vector<uint8_t> p0(L_hi), p1(L_hi), p2(L_hi), p3(L_hi);
                QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L_hi, L_hi};
                sc.reset();
                REQUIRE(enc.emit_repair_planes(r0 + 16u, qv, sc) == Status::Ok);
                REQUIRE(std::memcmp(p0.data(), rp0.data(), L_hi) == 0);
                REQUIRE(std::memcmp(p1.data(), rp1.data(), L_hi) == 0);
                REQUIRE(std::memcmp(p2.data(), rp2.data(), L_hi) == 0);
                REQUIRE(std::memcmp(p3.data(), rp3.data(), L_hi) == 0);
                // 4) emit_repair_set vs shared Full reference
                set_sc_hi.reset();
                REQUIRE(enc.emit_repair_set(set_hi, 4u, sptrs.data(), set_sc_hi) == Status::Ok);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    REQUIRE(std::memcmp(sptrs[i], sp_ref[i], wl) == 0);
                }
            }
        }
    }
}

}  // namespace

int main() {
    std::printf("=== cheetah-rateless Mode 1 Fountain Test Suite (host=%s) ===\n",
                serval::isa_level_name(serval::supported_isa()));

    test_astra_cb_inv2_golden_vector();
    test_lazy_tier_escalation_boundaries();
    test_edge_k_and_odd_s();
    test_all_loss_regimes();
    test_streaming_vs_bulk_identity();
    test_isa_and_threadpool_parity();
    test_api_contracts_and_error_handling();
    test_empirical_thresholds_and_anti_alias_strides();
    test_full_2pow32_horizon();
    test_mask_geometry_and_compact_pure_b();
    test_emit_repair_set();
    test_k1024_speedup_and_borrowed_decode_block();
    test_span_helpers_and_workspace_overloads();
    test_diode_additive_epoch_rebase_and_dfs();
    test_sequential_single_emit_dfs_promotion();
    test_compact_framing_m1_var_and_session();
    test_fountain_cache_policy();

    std::printf("ALL Mode 1 Fountain tests PASSED (%llu assertions).\n",
                static_cast<unsigned long long>(g_checks.load(std::memory_order_relaxed)));
    return 0;
}
