// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Exhaustive Mode 1 FountainEncoder + FountainDecoder Verification Suite:
//   1. Astra-6.2 golden C_b^-2 regression vector (T=2, D_0=1, D_1=0, r=4 -> C_b=0xD7 under 0x11D)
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
//  23. Wave C-4 Track C4-2: A1/BUG-07 backward-seek sequential DFS continuation (wire & planes,
//      Full & NoDfs ep0 borrow, terminal 0xFFFFFFFF), A2 zero-HWM packed & strided high-stage-GF8
//      epoch_dual_ contraction across all ISAs/sub_log_n, fused 2/3-stage upper zeta rebase parity,
//      and sorted/nondecreasing/duplicate emit_repair_set bypass parity.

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
#include <utility>
#include <vector>
#if defined(_WIN32)
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#elif defined(__linux__)
# include <sys/mman.h>
# include <unistd.h>
#elif defined(__unix__) || defined(__APPLE__)
# include <unistd.h>
#endif

namespace serval::detail {
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
void fountain_diag_set_enabled(bool enabled) noexcept;
void fountain_diag_reset() noexcept;
uint64_t fountain_diag_get(uint32_t id) noexcept;
void fountain_set_test_residual_step3_cap(size_t max_bytes) noexcept;
void fountain_set_test_cauchy_matmul_cap(size_t max_bytes) noexcept;
void fountain_set_test_unsplit_grid_mode(int mode) noexcept;
void fountain_enc_diag_set_enabled(bool enabled) noexcept;
void fountain_enc_diag_reset() noexcept;
uint64_t fountain_enc_diag_get(uint32_t id) noexcept;
#endif
}  // namespace serval::detail

namespace {

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
constexpr uint32_t kDiagRegbFftTargets = 0u;
constexpr uint32_t kDiagRegbFullFft = 1u;
constexpr uint32_t kDiagRegbCompact = 2u;
constexpr uint32_t kDiagRegbFullStride = 3u;
constexpr uint32_t kDiagResidualLogDirect = 4u;
constexpr uint32_t kDiagResidualTiledFallback = 5u;
constexpr uint32_t kDiagFiberQuotient = 29u;
constexpr uint32_t kDiagOnGridAdjoint = 30u;
constexpr uint32_t kDiagUnsplitGrid = 31u;
constexpr uint32_t kDiagUnsplitGridH2 = 32u;
constexpr uint32_t kEncDiagRebaseC0 = 0u;
constexpr uint32_t kEncDiagRebaseDirect = 1u;
constexpr uint32_t kEncDiagWfRestore = 2u;
constexpr uint32_t kEncDiagWfRetwiddle = 3u;
constexpr uint32_t kEncDiagQuotKOuter = 4u;
constexpr uint32_t kEncDiagQuotMOuter = 5u;
constexpr uint32_t kEncDiagMinimalTiled = 6u;
constexpr uint32_t kEncDiagDfsRadix8 = 7u;
constexpr uint32_t kEncDiagDfsFrontierFft = 8u;
constexpr uint32_t kEncDiagIncActivateFused = 9u;
constexpr uint32_t kEncDiagIncActivateCanon = 10u;
constexpr uint32_t kEncDiagIncActivateDfs = 11u;

struct ScopedEncDiag {
    ScopedEncDiag() noexcept {
        serval::detail::fountain_enc_diag_reset();
        serval::detail::fountain_enc_diag_set_enabled(true);
    }
    ~ScopedEncDiag() noexcept { serval::detail::fountain_enc_diag_set_enabled(false); }
};

struct ScopedDecDiag {
    ScopedDecDiag() noexcept {
        serval::detail::fountain_diag_reset();
        serval::detail::fountain_diag_set_enabled(true);
    }
    ~ScopedDecDiag() noexcept { serval::detail::fountain_diag_set_enabled(false); }
};

# define REQUIRE_ENC_DIAG(cond) REQUIRE(cond)
# define REQUIRE_DEC_DIAG(cond) REQUIRE(cond)
#else
struct ScopedEncDiag {
    ScopedEncDiag() noexcept {}
    ~ScopedEncDiag() noexcept {}
};

struct ScopedDecDiag {
    ScopedDecDiag() noexcept {}
    ~ScopedDecDiag() noexcept {}
};

# define REQUIRE_ENC_DIAG(cond) \
     do {                       \
     } while (false)
# define REQUIRE_DEC_DIAG(cond) \
     do {                       \
     } while (false)
#endif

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
    std::atomic<size_t> min_count{std::numeric_limits<size_t>::max()};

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
        size_t prev_min = self->min_count.load(std::memory_order_relaxed);
        while (count < prev_min &&
               !self->min_count.compare_exchange_weak(prev_min, count, std::memory_order_relaxed)) {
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
//   omega_4 = 0x4E, C_b = s_1(0x4E) = 0xD7, R_4 = 0x4F.
//   Wrong C_b^-1 gives 0xD7; exact C_b^-2 gives 0x01!
// ============================================================================
void test_astra_cb_inv2_golden_vector() {
    using namespace serval;
    std::printf("[Test 1] Astra-6.2 golden C_b^-2 regression vector...\n");

    REQUIRE(omega8(4u) == 0x4Eu);
    REQUIRE(eval_s_omega(1u, 4u) == 0xD7u);

    BlockFixture fx;
    fx.K = 2u;
    fx.S = 1u;
    fx.src_storage = {0x01u, 0x00u};
    fx.src_ptrs = {&fx.src_storage[0], &fx.src_storage[1]};

    // Verify exact repair emission R_4 = 0x4F.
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
    REQUIRE(rep_byte == 0x4Fu);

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
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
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
#endif

            // (i) E = 128 <= 256 constrained to 24 KiB -> forces log-direct failure -> tiled fallback!
            std::vector<uint32_t> keep128, ridx128;
            for (uint32_t i = 128u; i < 512u; ++i) keep128.push_back(i);
            for (uint32_t i = 0u; i < 128u; ++i) ridx128.push_back(i);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            detail::fountain_diag_reset();
            detail::fountain_set_test_residual_step3_cap(size_t{24u * 1024u});
#endif
            run_borrowed_vs_staged(512u, 17u, keep128, ridx128, log_cfg,
                                   FountainDecodeRegime::RegimeA_Residual, Tier::Tier16,
                                   {}, {}, false, 0x12C00128ull);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            detail::fountain_set_test_residual_step3_cap(0u);
            REQUIRE(detail::fountain_diag_get(kDiagResidualLogDirect) == 0u);
            REQUIRE(detail::fountain_diag_get(kDiagResidualTiledFallback) == 2u);
#endif

            // (ii) Exact rem == 128 B on 64B-aligned cursor -> 1x1 GF32 tile (2 * 64B = 128B) MUST succeed!
            std::vector<uint32_t> keep_t3, ridx_t3;
            for (uint32_t i = 4u; i < 32u; ++i) keep_t3.push_back(i);
            for (uint32_t i = 0u; i < 4u; ++i) ridx_t3.push_back(70000u + i);
            FountainConfig dir_cfg{};
            dir_cfg.direct_cauchy_max_erasures = 8u;
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            detail::fountain_set_test_cauchy_matmul_cap(size_t{128u});
#endif
            run_borrowed_vs_staged(32u, 16u, keep_t3, ridx_t3, dir_cfg,
                                   FountainDecodeRegime::RegimeA_Direct, Tier::Tier32,
                                   {}, {}, false, 0x12C00128ull ^ 32u);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            detail::fountain_set_test_cauchy_matmul_cap(0u);
#endif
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
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            struct ScopedDiag {
                ScopedDiag() noexcept {
                    detail::fountain_diag_reset();
                    detail::fountain_diag_set_enabled(true);
                }
                ~ScopedDiag() noexcept { detail::fountain_diag_set_enabled(false); }
            } diag_guard;
#endif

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
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                detail::fountain_diag_reset();
#endif
                run_borrowed_vs_staged(K, S, keep_l, ridx_l, leaf_regb,
                                       FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                       {}, {}, false, 0x12D16170ull ^ num_leaves);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
                REQUIRE(detail::fountain_diag_get(kDiagRegbCompact) == 2u);
                REQUIRE(detail::fountain_diag_get(kDiagRegbFullStride) == 0u);
                if (num_leaves == 16u) {
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFftTargets) == 2u);
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFullFft) == 0u);
                } else {
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFftTargets) == 0u);
                    REQUIRE(detail::fountain_diag_get(kDiagRegbFullFft) == 2u);
                }
#endif
            }

            // Forced full-stride Pure-B (prefer_block_wave == true: S=64, 2 dense blocks, 4T, min_work=0)
            FountainConfig wave_cfg = forced_regb;
            wave_cfg.parallel_min_work_bytes = 0u;
            std::vector<uint32_t> keep_w, ridx_w;
            for (uint32_t i = 0u; i < K; i += 2u) keep_w.push_back(i);
            for (uint32_t i = 0u; i < 256u; ++i) ridx_w.push_back(i);
            for (uint32_t i = 0u; i < 256u; ++i) ridx_w.push_back(K + i);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            detail::fountain_diag_reset();
#endif
            run_borrowed_vs_staged(K, 64u, keep_w, ridx_w, wave_cfg,
                                   FountainDecodeRegime::RegimeB_Dense, Tier::Tier16,
                                   pool.parallel_for_fn(), pool.parallel_for_fn(), true,
                                   0x12D0B10Cull);
#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
            REQUIRE(detail::fountain_diag_get(kDiagRegbFullStride) == 4u);
            REQUIRE(detail::fountain_diag_get(kDiagRegbCompact) == 0u);
#endif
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
                ss.assign(1u, size_t{13u});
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

    // 17a. Static layout / ABI verification across LP64, i386, and x32
    //      (ILP32 FountainConfig == 36 B & FountainEncoder == 216 B per fountain.hpp)
    static_assert(sizeof(FountainCachePolicy) == 1u);
#if defined(__x86_64__) && !defined(__ILP32__)
    static_assert(sizeof(FountainConfig) == 48u);
    static_assert(sizeof(FountainEncoder) == 320u);
#elif defined(__i386__)
    static_assert(sizeof(FountainConfig) == 36u);
    static_assert(sizeof(FountainEncoder) == 216u);
#elif defined(__x86_64__) && defined(__ILP32__)
    static_assert(sizeof(FountainConfig) == 36u);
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

// ============================================================================
// Test 18: Track T4 (Reversible Wavefront DFS, Tensor-Split c==0 & Parallel
//          Direct Rebase, Mid-Run ISA Switch, Option 3B Dyadic Quotient Setup,
//          and Minimal 256 B / 128 B Column-Tiled Scratch)
// ============================================================================
void test_track_t4_wavefront_rebase_pacing_quotient_minimal() {
    using namespace serval;
    std::printf("[Test 18] Track T4: Wavefront DFS, Tensor-Split Rebase, ISA Switch, 3B Quotient & Minimal Tiling...\n");
    ThreadPool pool4(4u);
    const ParallelForFn pf4 = pool4.parallel_for_fn();
    Workspace zero_scr;

    // 18a. Reversible In-Place Wavefront DFS (NoDfs) & Out-of-Place Right-Sibling DFS (Full):
    //      - Astra #952 local_blk wraps (log_m >= 10), forward/backward seeks, partial leaves
    //      - Astra T4-P1-5 canonical restore before parallel full-M worker loop (>= 2 full T blocks)
    //      - Carbon #1009 #1 & Astra T4-P1-12 tight anti-alias scratch (Full leaf retention vs NoDfs
    //        Path C fallback + strict < half_blk tiled fallback)
    //      - Astra T4-P0-1 atomic aligned preflight (1B-misaligned 262,145 B arena -> 0 clobbered outputs)
    //      - Astra T4-P1-1 Full zero-scratch backward replay of last batch leaf (emit_repair & planes)
    {
        for (uint32_t K : {uint32_t{32u}, uint32_t{256u}, uint32_t{512u}, uint32_t{1024u},
                           uint32_t{4096u}}) {
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            for (size_t S : {size_t{13u}, size_t{1409u}}) {
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x18A0ull ^ (uint64_t(K) << 16u) ^ S);

                for (FountainCachePolicy pol :
                     {FountainCachePolicy::NoDfs, FountainCachePolicy::Full}) {
                    for (uint32_t nt : {uint32_t{1u}, uint32_t{4u}}) {
                        ParallelForFn pf = (nt == 4u) ? pf4 : ParallelForFn{};
                        Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                        Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, nt, pol));
                        FountainEncoder enc;
                        REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                        REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                        const ConstQuarterPlaneView poly = enc.polynomial_planes();

                        std::vector<uint8_t> bbuf(300u * wl), oracle(wl);
                        std::vector<uint8_t*> bptrs(300u);
                        for (uint32_t i = 0u; i < 300u; ++i) bptrs[i] = bbuf.data() + i * wl;

                        auto check_batch = [&](uint32_t coord0, uint32_t cnt) {
                            sc.reset();
                            REQUIRE(enc.emit_repair_batch(coord0 - T, cnt, bptrs.data(), sc, pf) ==
                                    Status::Ok);
                            for (uint32_t i :
                                 {uint32_t{0u}, cnt / 2u, (cnt > 0u) ? (cnt - 1u) : 0u}) {
                                const size_t wli =
                                    FountainEncoder::repair_wire_bytes_for_index(S, K,
                                                                                 (coord0 - T) + i);
                                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, coord0 + i,
                                                             oracle.data());
                                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wli) == 0);
                            }
                        };

                        // Tier 2 local_blk wraps & partial/forward/backward jumps (when T >= 512).
                        // Wave C-2.5 W-4 (1C+): NoDfs borrows idle epoch_dual_ for epoch-0 Pair6
                        // DFS (9 <= log_t <= 15), so epoch 0 incurs 0 wavefront restores/retwiddles.
                        if (T >= 512u && T < 65536u) {
                            ScopedEncDiag diag;
                            check_batch(T, 256u);            // blk 1, leaf 0
                            check_batch(T + 256u, 256u);     // blk 1, leaf 1
                            check_batch(2u * T, 256u);       // blk 2, leaf 0 (Astra wrap!)
                            check_batch(2u * T + 273u, 64u); // partial leaf
                            check_batch(4u * T + 17u, 131u); // non-contiguous blk jump + cross-leaf
                            check_batch(T + 19u, 37u);       // backward seek across local_blk!
                            if (pol == FountainCachePolicy::NoDfs) {
                                REQUIRE_ENC_DIAG(
                                    detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                                REQUIRE_ENC_DIAG(
                                    detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
                            }
                        }

                        // Tier 3 (epoch 3): local_blk wraps (NoDfs reversible wavefront witness!)
                        {
                            ScopedEncDiag diag_ep3;
                            const uint32_t e3 = 3u << 16u;
                            check_batch(e3, 256u);
                            check_batch(e3 + 256u, 17u);
                            if (T <= 4096u) {
                                check_batch(e3 + T, 256u);      // local_blk 0 -> 1 wrap!
                                check_batch(e3 + 2u * T, 19u);  // local_blk 1 -> 2 wrap!
                                check_batch(e3 + 17u, 256u);    // backward wrap 2 -> 0!
                                if (pol == FountainCachePolicy::NoDfs && T >= 1024u) {
                                    REQUIRE_ENC_DIAG(
                                        detail::fountain_enc_diag_get(kEncDiagWfRestore) > 0u);
                                    REQUIRE_ENC_DIAG(
                                        detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) > 0u);
                                }
                            }
                        }

                        // Astra P0-4 & T4-P1-5: expand wavefront on epoch 5, then run parallel
                        // full-M batch spanning head + 2 complete T blocks + tail (3*T + 113 from
                        // offset 77 so num_full64 >= 2 enters the worker loop!) + cold single read.
                        if (K >= 512u && K <= 1024u && nt == 4u) {
                            const uint32_t e5 = 5u << 16u;
                            check_batch(e5 + 31u, 64u);  // leaves wf_active on NoDfs epoch 5
                            const uint32_t span = (3u * T) + 113u;
                            std::vector<uint8_t> big_buf(static_cast<size_t>(span) * wl);
                            std::vector<uint8_t*> big_p(span);
                            for (uint32_t i = 0u; i < span; ++i) big_p[i] = big_buf.data() + i * wl;
                            ScopedEncDiag diag;
                            sc.reset();
                            REQUIRE(enc.emit_repair_batch((e5 + 77u) - T, span, big_p.data(), sc,
                                                          pf4) == Status::Ok);
                            if (pol == FountainCachePolicy::NoDfs &&
                                (static_cast<size_t>(2u) * T * S >= size_t{256u * 1024u})) {
                                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) >
                                                 0u);
                            }
                            const uint32_t probes[] = {
                                uint32_t{0u},          // head_n
                                T - 77u,               // start of complete block 1
                                (2u * T) - 77u,        // start of complete block 2
                                (3u * T) - 77u,        // tail_n start
                                span - 1u,             // tail_n end
                            };
                            for (uint32_t idx : probes) {
                                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S,
                                                             e5 + 77u + idx, oracle.data());
                                REQUIRE(std::memcmp(big_p[idx], oracle.data(), wl) == 0);
                            }
                            // Cold non-sequential single-packet read on SAME epoch 5 (wf_active!)
                            sc.reset();
                            std::vector<uint8_t> one(wl);
                            REQUIRE(enc.emit_repair((e5 + 12345u) - T, one.data(), sc) ==
                                    Status::Ok);
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e5 + 12345u,
                                                         oracle.data());
                            REQUIRE(std::memcmp(one.data(), oracle.data(), wl) == 0);
                        }
                    }
                }
            }
        }

        // Carbon #1009 #1, Astra T4-P1-12, & Wave C-2.5 W-4: T = 512, S = 2048 tight anti-alias
        // scratch:
        //   - half_blk_bytes = 524,288 B (< 2 * 256 * dual_stride(1088) = 557,056 B):
        //     Full retains leaves in dfs_dual_ across all epochs (0-scratch interior reread!);
        //     NoDfs (1C+) now ALSO retains epoch-0 leaves (c0 < 65536) in borrowed epoch_dual_
        //     with 0 scratch, while falling back cleanly to Path C on epoch >= 1 (c0 >= 65536)!
        //   - Strict < half_blk_bytes (half_tile_bytes = 262,144 B): triggers tiled wave fallback!
        {
            const uint32_t K = 512u, T = 512u, log_t = 9u;
            const size_t S = 2048u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x10090001ull);
            const size_t half_blk_bytes = size_t{4u} * (T >> 1u) * size_t{512u};   // 524,288 B
            const size_t half_tile_bytes = size_t{4u} * (T >> 1u) * size_t{256u};  // 262,144 B
            for (FountainCachePolicy pol :
                 {FountainCachePolicy::Full, FountainCachePolicy::NoDfs}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                Workspace tight_sc(half_blk_bytes);
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                const size_t L = enc.plane_bytes();
                std::vector<uint8_t> bbuf(256u * wl), oracle(wl), single(wl);
                std::vector<uint8_t*> bptrs(256u);
                for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;
                for (uint32_t c0 : {uint32_t{512u}, uint32_t{768u}, uint32_t{65536u},
                                    uint32_t{65536u + 512u}}) {
                    tight_sc.reset();
                    REQUIRE(enc.emit_repair_batch(c0 - T, 256u, bptrs.data(), tight_sc) ==
                            Status::Ok);
                    for (uint32_t i : {uint32_t{0u}, uint32_t{127u}, uint32_t{255u}}) {
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0 + i, oracle.data());
                        REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                    }
                    if (pol == FountainCachePolicy::Full || c0 < 65536u) {
                        // Prove Full (all epochs) & NoDfs ep0 retained the leaf (0 scratch)!
                        REQUIRE(enc.emit_repair((c0 + 17u) - T, single.data(), zero_scr) ==
                                Status::Ok);
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0 + 17u, oracle.data());
                        REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
                        std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                        QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                        REQUIRE(enc.emit_repair_planes((c0 + 199u) - T, qv, zero_scr) ==
                                Status::Ok);
                        fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                                  single.data());
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0 + 199u,
                                                     oracle.data());
                        REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
                    } else {
                        // NoDfs epoch >= 1 falls back cleanly to Path C (no leaf retained).
                        REQUIRE(enc.emit_repair((c0 + 17u) - T, single.data(), zero_scr) ==
                                Status::WorkspaceTooSmall);
                    }
                }
                // Strict < half_blk_bytes (exact half_tile_bytes): exercises tiled Path C fallback!
                Workspace tile_sc(half_tile_bytes);
                ScopedEncDiag diag;
                tile_sc.reset();
                // Single cold Tier-3 packet (ep_span == 1 < 16) forces Path C tiled wave on BOTH!
                REQUIRE(enc.emit_repair_batch((2u << 16u) - T, 1u, bptrs.data(), tile_sc) ==
                        Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagMinimalTiled) > 0u);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, 2u << 16u, oracle.data());
                REQUIRE(std::memcmp(bptrs[0], oracle.data(), wl) == 0);
            }
        }

        // Astra T4-P0-1: Atomic aligned scratch admission — 1B-misaligned 262,145 B scratch
        // (remaining() == 262,144 == half_tile_bytes, aligned remaining == 262,081) MUST return
        // WorkspaceTooSmall BEFORE writing ANY of the 17 outputs or mutating cache state!
        {
            const uint32_t K = 512u, T = 512u, log_t = 9u;
            const size_t S = 2048u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x04000001ull);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            const size_t half_tile_bytes = size_t{4u} * (T >> 1u) * size_t{256u};  // 262,144 B
            std::vector<uint8_t> prime_buf(256u * wl), out_buf(17u * wl, 0xA5u), oracle(wl),
                probe(wl);
            std::vector<uint8_t*> prime_p(256u), out_p(17u);
            for (uint32_t i = 0u; i < 256u; ++i) prime_p[i] = prime_buf.data() + i * wl;
            for (uint32_t i = 0u; i < 17u; ++i) out_p[i] = out_buf.data() + i * wl;

            // Prime leaf [512, 768) BEFORE the misaligned call so we also prove zero eviction of
            // previously cached valid Full DFS state on transactional rejection!
            Workspace prime_sc(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full));
            REQUIRE(enc.emit_repair_batch(0u, 256u, prime_p.data(), prime_sc) == Status::Ok);
            REQUIRE(enc.emitted_repairs() == 256u);

            void* ext_raw = aligned_alloc_bytes(half_tile_bytes + 1u, kWorkspaceAlignment);
            REQUIRE(ext_raw != nullptr);
            {
                Workspace ext_sc = Workspace::from_external(ext_raw, half_tile_bytes + 1u);
                REQUIRE(ext_sc.alloc_bytes(1u, 1u) != nullptr);
                REQUIRE(ext_sc.remaining() == half_tile_bytes);
                REQUIRE(enc.emit_repair_batch(65520u - T, 17u, out_p.data(), ext_sc) ==
                        Status::WorkspaceTooSmall);
                REQUIRE(enc.emitted_repairs() == 256u);
                // Zero bytes clobbered across all 17 output slots!
                for (uint8_t b : out_buf) {
                    REQUIRE(b == 0xA5u);
                }
                // Zero eviction of primed leaf: zero-scratch replay of index 17 MUST still hit!
                REQUIRE(enc.emit_repair(17u, probe.data(), zero_scr) == Status::Ok);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 17u, oracle.data());
                REQUIRE(std::memcmp(probe.data(), oracle.data(), wl) == 0);
                // Zero cache promotion of failed batch: zero-scratch probe of 65520 must still miss!
                REQUIRE(enc.emit_repair(65520u - T, probe.data(), zero_scr) ==
                        Status::WorkspaceTooSmall);
            }
            aligned_free_bytes(ext_raw);

            // Adding 63 bytes of alignment slack (aligned remaining == exact half_tile_bytes)
            // MUST now succeed atomically across all 17 outputs (16 Tier-2 + 1 cold Tier-3)!
            void* ok_raw = aligned_alloc_bytes(half_tile_bytes + kWorkspaceAlignment,
                                               kWorkspaceAlignment);
            REQUIRE(ok_raw != nullptr);
            {
                Workspace ok_sc =
                    Workspace::from_external(ok_raw, half_tile_bytes + kWorkspaceAlignment);
                REQUIRE(ok_sc.alloc_bytes(1u, 1u) != nullptr);
                REQUIRE(enc.emit_repair_batch(65520u - T, 17u, out_p.data(), ok_sc) == Status::Ok);
                REQUIRE(enc.emitted_repairs() == 274u);
                for (uint32_t i = 0u; i < 17u; ++i) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, 65520u + i, oracle.data());
                    REQUIRE(std::memcmp(out_p[i], oracle.data(), wl) == 0);
                }
            }
            aligned_free_bytes(ok_raw);
        }

        // Astra T4-P1-1: Full policy zero-scratch backward replay of last batch leaf (epoch 0)
        // via BOTH emit_repair and emit_repair_planes, plus sequential continuation at +256!
        {
            const uint32_t K = 1024u, T = 1024u, log_t = 10u;
            const size_t S = 1408u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x04010001ull);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            const size_t L = enc.plane_bytes();

            std::vector<uint8_t> bbuf(256u * wl), single(wl), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

            REQUIRE(enc.emit_repair_batch(0u, 256u, bptrs.data(), sc) == Status::Ok);

            // Backward zero-scratch replay of index 17 (wire + quarter-planes)
            REQUIRE(enc.emit_repair(17u, single.data(), zero_scr) == Status::Ok);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 17u, oracle.data());
            REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);

            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            REQUIRE(enc.emit_repair_planes(17u, qv, zero_scr) == Status::Ok);
            fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                      single.data());
            REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);

            // Forward zero-scratch sequential continuation into next leaf (index 256)
            REQUIRE(enc.emit_repair(256u, single.data(), zero_scr) == Status::Ok);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 256u, oracle.data());
            REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
        }
    }

    // 18b. Incremental c==0 Tensor-Split & Parallel Direct Rebase across ctz(E+1) in {0..15},
    //      Astra T4-P1-9 (> 2M unwind direct fallback on NoDfs vs 0-unwind c==0 on Full),
    //      Astra T4-P1-2 (parallel_min_slab_bytes honored), & Astra T4-P1-8 (terminal 0xFFFFFFFF)!
    {
        for (uint32_t K : {uint32_t{32u}, uint32_t{256u}, uint32_t{1024u}}) {
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            for (size_t S : {size_t{13u}, size_t{1409u}, size_t{4096u}}) {
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x18B0ull ^ (uint64_t(K) << 12u) ^ S);
                for (FountainCachePolicy pol :
                     {FountainCachePolicy::NoDfs, FountainCachePolicy::Full}) {
                    for (uint32_t nt : {uint32_t{1u}, uint32_t{4u}}) {
                        ParallelForFn pf = (nt == 4u) ? pf4 : ParallelForFn{};
                        Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                        Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, nt, pol));
                        FountainEncoder enc;
                        REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                        REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                        const ConstQuarterPlaneView poly = enc.polynomial_planes();
                        std::vector<uint8_t> bbuf(64u * wl), oracle(wl);
                        std::vector<uint8_t*> bptrs(64u);
                        for (uint32_t i = 0u; i < 64u; ++i) bptrs[i] = bbuf.data() + i * wl;

                        // Sequential E -> E+1 across ctz = 0,1,2,3,4,7,15 + final epoch 65534 -> 65535
                        const uint32_t ep_pairs[] = {0u, 1u, 2u, 3u, 7u, 15u, 127u, 32767u, 65534u};
                        ScopedEncDiag diag;
                        for (uint32_t E : ep_pairs) {
                            const uint32_t c_a = (E == 0u) ? T : (E << 16u);
                            const uint32_t c_b = (E + 1u) << 16u;
                            sc.reset();
                            REQUIRE(enc.emit_repair_batch(c_a - T, 64u, bptrs.data(), sc, pf) ==
                                    Status::Ok);
                            sc.reset();
                            REQUIRE(enc.emit_repair_batch(c_b - T, 64u, bptrs.data(), sc, pf) ==
                                    Status::Ok);
                            for (uint32_t i : {uint32_t{0u}, uint32_t{31u}, uint32_t{63u}}) {
                                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_b + i,
                                                             oracle.data());
                                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                            }
                        }
                        REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) > 0u);
                        REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) > 0u);
                    }
                }
            }
        }

        // Astra T4-P1-9: K = 4096, S = 1408 — expand all 16 leaves of local_blk 0 in even epoch 2:
        //   - NoDfs has wf_unwind_rows = 2*M (not < 2*M) -> MUST take direct rebase on epoch 2 -> 3!
        //   - Full leaves epoch_dual_ untouched (wf_unwind_rows == 0) -> MUST take c == 0 on 2 -> 3!
        {
            const uint32_t K = 4096u, T = 4096u, log_t = 12u;
            const size_t S = 1408u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x18B94096ull);
            std::vector<uint8_t> bbuf(256u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

            for (FountainCachePolicy pol :
                 {FountainCachePolicy::NoDfs, FountainCachePolicy::Full}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                for (uint32_t lf = 0u; lf < 16u; ++lf) {
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch(((2u << 16u) + lf * 256u) - T, 256u, bptrs.data(),
                                                  sc) == Status::Ok);
                }
                ScopedEncDiag diag;
                sc.reset();
                REQUIRE(enc.emit_repair_batch((3u << 16u) - T, 256u, bptrs.data(), sc) ==
                        Status::Ok);
                if (pol == FountainCachePolicy::NoDfs) {
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 0u);
                } else {
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 0u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                }
                for (uint32_t i : {uint32_t{0u}, uint32_t{127u}, uint32_t{255u}}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (3u << 16u) + i,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                }
            }
        }

        // Astra T4-P1-2 & T4R2-P1-2/3/4/7: Parallel slab-floor enforcement across ALL rebase paths:
        //   1) Column-strip negative (M=512, S=4096, min_slab=16384 -> 0 dispatches)
        //   2) Column-strip positive (M=512, S=65536, min_slab=32768 -> 15-pkt prime + 1-pkt
        //      batch so pack_dual_rows makes 0 dispatches; proves BOTH Direct/C0 rebase AND DFS
        //      each dispatch strictly 2 chunks on 4T!)
        //   3) Epoch-0 packing (NoDfs/Full, K=512, S=1409, min_slab=SIZE_MAX-63 -> 0 dispatches!)
        //   4) Row-parallel whole-block & whole-row floor (Full, K=1024, S=1408, min_slab=480576 ->
        //      blocks 2/2 & postscale 512/511, NEVER 3 chunks!)
        //   5) Dual-strip Zeta actual-width floor (Scalar, Full, K=512, S=1409, min_slab=768 ->
        //      dual_wb=706 < 768 keeps top Zeta strictly serial: 2 calls total, not 3!)
        {
            const uint32_t K = 512u, T = 512u, log_t = 9u;
            for (size_t S : {size_t{4096u}, size_t{65536u}}) {
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                FountainConfig cfg{};
                cfg.parallel_min_slab_bytes = (S == 4096u) ? size_t{16384u} : size_t{32768u};
                BlockFixture fx;
                fx.init(K, S, 0x18B20000ull ^ S);
                Workspace ws(
                    FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Full));
                Workspace sc(
                    FountainEncoder::required_emit_scratch_bytes(K, S, 4u, FountainCachePolicy::Full));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                std::vector<uint8_t> bbuf(16u * wl), oracle(wl);
                std::vector<uint8_t*> bptrs(16u);
                for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl;

                ObservingParallelFor obs{&pool4, 4u};
                const ParallelForFn obs_pf = obs.fn();
                ScopedEncDiag diag;
                // Epoch 2 (Direct) then Epoch 3 (c == 0)
                for (uint32_t ep : {uint32_t{2u}, uint32_t{3u}}) {
                    if (S == 4096u) {
                        obs.calls.store(0u, std::memory_order_relaxed);
                        obs.max_count.store(0u, std::memory_order_relaxed);
                        obs.min_count.store(std::numeric_limits<size_t>::max(),
                                            std::memory_order_relaxed);
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch((ep << 16u) - T, 16u, bptrs.data(), sc,
                                                      obs_pf) == Status::Ok);
                        REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (ep << 16u) + 7u,
                                                     oracle.data());
                        REQUIRE(std::memcmp(bptrs[7u], oracle.data(), wl) == 0);
                    } else {
                        // Prime 15 cold hits serially (Path C, last_t3_hits_ == 15 < 16), then
                        // trigger rebase + DFS with a 1-packet batch (n_out == 1 < 4 -> 0 packing
                        // dispatches!). With L=16384 and min_slab=32768 (min_par_cols=8192,
                        // min_par_dual=16384), BOTH rebase and DFS MUST dispatch exactly 2 chunks!
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch((ep << 16u) - T, 15u, bptrs.data(), sc) ==
                                Status::Ok);
                        obs.calls.store(0u, std::memory_order_relaxed);
                        obs.max_count.store(0u, std::memory_order_relaxed);
                        obs.min_count.store(std::numeric_limits<size_t>::max(),
                                            std::memory_order_relaxed);
                        sc.reset();
                        uint8_t* one_ptr = bptrs[15u];
                        REQUIRE(enc.emit_repair_batch(((ep << 16u) + 15u) - T, 1u, &one_ptr, sc,
                                                      obs_pf) == Status::Ok);
                        REQUIRE(obs.calls.load(std::memory_order_relaxed) == 2u);
                        REQUIRE(obs.min_count.load(std::memory_order_relaxed) == 2u);
                        REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 2u);
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (ep << 16u) + 15u,
                                                     oracle.data());
                        REQUIRE(std::memcmp(one_ptr, oracle.data(), wl) == 0);
                    }
                }
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 1u);
            }

            // T4R2-P1-2: Epoch-0 packing & fused pack+expand MUST honor min_slab = SIZE_MAX - 63!
            {
                const size_t S = 1409u;
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                FountainConfig cfg{};
                cfg.parallel_min_slab_bytes = std::numeric_limits<size_t>::max() - size_t{63u};
                BlockFixture fx;
                fx.init(K, S, 0x18B20E00ull);
                std::vector<uint8_t> bbuf(16u * wl), oracle(wl);
                std::vector<uint8_t*> bptrs(16u);
                for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl;
                for (FountainCachePolicy pol :
                     {FountainCachePolicy::NoDfs, FountainCachePolicy::Full}) {
                    Workspace ws(FountainEncoder::required_workspace_bytes(K, S, cfg, pol));
                    Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 4u, pol));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, cfg, pol) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                    const ConstQuarterPlaneView poly = enc.polynomial_planes();
                    ObservingParallelFor obs{&pool4, 4u};
                    const ParallelForFn obs_pf = obs.fn();
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch(0u, 16u, bptrs.data(), sc, obs_pf) == Status::Ok);
                    REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 9u, oracle.data());
                    REQUIRE(std::memcmp(bptrs[9u], oracle.data(), wl) == 0);
                }
            }

            // T4R2-P1-3: Row-parallel Direct & c == 0 enforce floor on smallest whole-block/row!
            {
                const uint32_t K3 = 1024u, T3 = 1024u, log_t3 = 10u;
                const size_t S3 = 1408u;
                const size_t wl3 = FountainEncoder::max_repair_wire_bytes(S3);
                FountainConfig cfg{};
                cfg.parallel_min_slab_bytes = 480576u;
                BlockFixture fx;
                fx.init(K3, S3, 0x18B20300ull);
                Workspace ws(
                    FountainEncoder::required_workspace_bytes(K3, S3, cfg, FountainCachePolicy::Full));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K3, S3, 4u, FountainCachePolicy::Full));
                FountainEncoder enc;
                REQUIRE(enc.reset(K3, S3, ws, cfg, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                std::vector<uint8_t> bbuf(16u * wl3), oracle(wl3);
                std::vector<uint8_t*> bptrs(16u);
                for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl3;
                ObservingParallelFor obs{&pool4, 4u};
                const ParallelForFn obs_pf = obs.fn();
                ScopedEncDiag diag;
                for (uint32_t ep : {uint32_t{2u}, uint32_t{3u}}) {
                    obs.calls.store(0u, std::memory_order_relaxed);
                    obs.max_count.store(0u, std::memory_order_relaxed);
                    obs.min_count.store(std::numeric_limits<size_t>::max(),
                                        std::memory_order_relaxed);
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch((ep << 16u) - T3, 16u, bptrs.data(), sc,
                                                  obs_pf) == Status::Ok);
                    // Both blocks (4 -> 2/2) and postscale (1023/1022 -> 2 chunks) MUST cap at 2!
                    REQUIRE(obs.calls.load(std::memory_order_relaxed) == 2u);
                    REQUIRE(obs.min_count.load(std::memory_order_relaxed) == 2u);
                    REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 2u);
                    eval_poly_direct_gf32_oracle(poly, K3, T3, log_t3, S3, (ep << 16u) + 11u,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[11u], oracle.data(), wl3) == 0);
                }
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 1u);
            }

            // T4R2-P1-4: Dual-strip Zeta uses actual `dual_wb` (706 < 768 on Scalar -> serial)!
            {
                ScopedIsaOverride scalar_guard(IsaLevel::Scalar);
                REQUIRE(scalar_guard.applied());
                REQUIRE(active_isa() == IsaLevel::Scalar);
                const size_t S4 = 1409u;
                const size_t wl4 = FountainEncoder::max_repair_wire_bytes(S4);
                FountainConfig cfg{};
                cfg.parallel_min_slab_bytes = 768u;
                BlockFixture fx;
                fx.init(K, S4, 0x18B20400ull);
                Workspace ws(
                    FountainEncoder::required_workspace_bytes(K, S4, cfg, FountainCachePolicy::Full));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S4, 4u, FountainCachePolicy::Full));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S4, ws, cfg, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                std::vector<uint8_t> bbuf(16u * wl4), oracle(wl4);
                std::vector<uint8_t*> bptrs(16u);
                for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl4;
                ObservingParallelFor obs{&pool4, 4u};
                const ParallelForFn obs_pf = obs.fn();
                ScopedEncDiag diag;
                for (uint32_t ep : {uint32_t{2u}, uint32_t{3u}}) {
                    obs.calls.store(0u, std::memory_order_relaxed);
                    obs.max_count.store(0u, std::memory_order_relaxed);
                    obs.min_count.store(std::numeric_limits<size_t>::max(),
                                        std::memory_order_relaxed);
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch((ep << 16u) - T, 16u, bptrs.data(), sc,
                                                  obs_pf) == Status::Ok);
                    // Only Step 1 (blocks) + Step 3 (postscale) dispatch; top Zeta stays serial!
                    REQUIRE(obs.calls.load(std::memory_order_relaxed) == 2u);
                    if (ep == 2u) {
                        REQUIRE(obs.min_count.load(std::memory_order_relaxed) == 4u);
                        REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 4u);
                    } else {
                        REQUIRE(obs.min_count.load(std::memory_order_relaxed) == 2u);
                        REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 4u);
                    }
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S4, (ep << 16u) + 5u,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[5u], oracle.data(), wl4) == 0);
                }
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 1u);
            }
        }

        // Astra T4-P1-8: Terminal epoch 65535 exact 0xFFFFFF00..0xFFFFFFFF leaf under Full K=1024!
        {
            const uint32_t K = 1024u, T = 1024u, log_t = 10u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0xFFFFFF00ull);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc(
                FountainEncoder::required_emit_scratch_bytes(K, S, 4u, FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            std::vector<uint8_t> bbuf(256u * wl), single(wl), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

            const uint32_t term_base = 0xFFFFFF00u;
            sc.reset();
            REQUIRE(enc.emit_repair_batch(term_base - T, 256u, bptrs.data(), sc, pf4) ==
                    Status::Ok);
            for (uint32_t i : {uint32_t{0u}, uint32_t{128u}, uint32_t{255u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, term_base + i, oracle.data());
                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
            }
            // Zero-scratch replay of exact 0xFFFFFFFF from persistent dfs_dual_!
            REQUIRE(enc.emit_repair(0xFFFFFFFFu - T, single.data(), zero_scr) == Status::Ok);
            REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
        }
    }

    // 18c. Mid-Run ISA Switching During Active Wavefront (NoDfs) & Out-of-Place DFS (Full)
    //      + T > 65536 (outer_h == 2) Epoch Transitions (Astra T4-P0-4 & P2-3: odd L=2049,
    //      inline byte verification at leaves 144, 145, 154, 155)!
    {
        struct IsaStreamCase { uint32_t K; size_t S; };
        const IsaStreamCase icases[] = {
            {1024u, 1409u},  // odd S (L = 353)
            {1024u, 8192u},  // aligned large S (L = 2048)
            {1024u, 8193u},  // odd L = 2049 (Astra P2-3)
        };
        const IsaLevel orig_isa = active_isa();
        ScopedIsaOverride restore_guard(orig_isa);
        for (const auto& ic : icases) {
            const uint32_t K = ic.K, T = next_pow2(K), log_t = ceil_log2(K);
            const size_t S = ic.S;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x18C0ull ^ S);
            for (FountainCachePolicy pol :
                 {FountainCachePolicy::NoDfs, FountainCachePolicy::Full}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 4u, pol));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                std::vector<uint8_t> bbuf(256u * wl), oracle(wl);
                std::vector<uint8_t*> bptrs(256u);
                for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

                // Switch ISA mid-stream at leaf 145 -> Scalar and back at leaf 155 -> orig_isa,
                // verifying EVERY transition leaf (144, 145, 154, 155) inline against oracle!
                for (uint32_t lf = 140u; lf <= 160u; ++lf) {
                    if (lf == 145u) {
                        REQUIRE(set_forced_isa(IsaLevel::Scalar));
                        REQUIRE(active_isa() == IsaLevel::Scalar);
                    } else if (lf == 155u) {
                        REQUIRE(set_forced_isa(orig_isa));
                        REQUIRE(active_isa() == orig_isa);
                    }
                    const uint32_t leaf_coord = (1u << 16u) + lf * 256u;
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch(leaf_coord - T, 256u, bptrs.data(), sc,
                                                  (lf & 1u) ? pf4 : ParallelForFn{}) == Status::Ok);
                    if (lf == 144u || lf == 145u || lf == 154u || lf == 155u) {
                        for (uint32_t i : {uint32_t{0u}, uint32_t{111u}, uint32_t{255u}}) {
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, leaf_coord + i,
                                                         oracle.data());
                            REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                        }
                    }
                }
                REQUIRE(set_forced_isa(orig_isa));
                // Transition to epoch 2 (Direct) and epoch 3 (c == 0) and verify bytes!
                for (uint32_t ep : {uint32_t{2u}, uint32_t{3u}}) {
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch((ep << 16u) - T, 256u, bptrs.data(), sc, pf4) ==
                            Status::Ok);
                    for (uint32_t i : {uint32_t{0u}, uint32_t{111u}, uint32_t{255u}}) {
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (ep << 16u) + i,
                                                     oracle.data());
                        REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                    }
                }
            }
        }
        REQUIRE(set_forced_isa(orig_isa));

        // T > 65536 (outer_h == 2): K = 65537, S = 13 epoch 2 -> epoch 3 on BOTH Full & NoDfs
        // (must use Direct rebase since log_t_ > 16!).
        {
            const uint32_t K = 65537u, T = next_pow2(K), log_t = ceil_log2(K);
            const size_t S = 13u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x18C65537ull);
            std::vector<uint8_t> bbuf(256u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

            for (FountainCachePolicy pol :
                 {FountainCachePolicy::Full, FountainCachePolicy::NoDfs}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                ScopedEncDiag diag;
                sc.reset();
                REQUIRE(enc.emit_repair_batch((2u << 16u) - T, 256u, bptrs.data(), sc) ==
                        Status::Ok);
                sc.reset();
                REQUIRE(enc.emit_repair_batch((3u << 16u) - T, 256u, bptrs.data(), sc) ==
                        Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 2u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 0u);
                for (uint32_t i : {uint32_t{0u}, uint32_t{128u}, uint32_t{255u}}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (3u << 16u) + i,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                }
            }
        }
    }

    // 18d. Option 3B V1-Wire-Exact Non-Pow2 Dyadic Quotient Setup Fastpath:
    //      - Coefficient bit-identity vs out-of-order streaming + zero trailing padding
    //      - Astra T4-P1-10: {4352, 8192} (256 * 2112 = 540,672 B > 512 KiB) proven via whitebox
    //        kEncDiagQuotMOuter > 0 (and kEncDiagQuotKOuter > 0 on L2-hot cases)!
    //      - Astra T4-P1-11: K=65538 (p=16 full upper GF32), K=131073 (p=17 lower GF32), AND
    //        source-anchored FountainDecoder roundtrips recovering original unencoded sources!
    {
        struct QuotCase { uint32_t K; size_t S; bool expect_m_outer; };
        const QuotCase qcases[] = {
            {1025u,   1u,    false},
            {1027u,   13u,   false},
            {1152u,   1409u, false},  // r == T_2 / 8 boundary (q_log == p - 3)
            {4097u,   1409u, false},
            {4352u,   8192u, true},   // Astra T4-P1-10: 256 * 2112 = 540,672 B > 512 KiB -> m-outer!
            {16385u,  13u,   false},
            {65537u,  13u,   false},
            {65538u,  13u,   false},  // Astra T4-P1-11: p=16 full upper GF32 (q_log=1)
            {65636u,  13u,   false},
            {131073u, 13u,   false},  // Astra T4-P1-11: p=17 lower GF32 transform
        };
        for (const auto& qc : qcases) {
            const uint32_t K = qc.K, T = next_pow2(K);
            const size_t S = qc.S;
            BlockFixture fx;
            fx.init(K, S, 0x18D0ull ^ (uint64_t(K) << 16u) ^ S);

            // Reference via streaming add_source_packet (out-of-order: evens descending, then odds)
            Workspace ws_stream(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
            FountainEncoder enc_stream;
            REQUIRE(enc_stream.reset(K, S, ws_stream, FountainCachePolicy::Minimal) == Status::Ok);
            for (uint32_t i = K; i-- > 0u;) {
                if ((i & 1u) == 0u) {
                    REQUIRE(enc_stream.add_source_packet(i, fx.src_ptrs[i]) == Status::Ok);
                }
            }
            for (uint32_t i = 1u; i < K; i += 2u) {
                REQUIRE(enc_stream.add_source_packet(i, fx.src_ptrs[i]) == Status::Ok);
            }
            REQUIRE(enc_stream.finalize_source(pf4) == Status::Ok);
            const ConstQuarterPlaneView p_ref = enc_stream.polynomial_planes();
            const size_t L = enc_stream.plane_bytes();
            const size_t rs = p_ref.stride_bytes;

            for (uint32_t nt : {uint32_t{1u}, uint32_t{4u}}) {
                ParallelForFn pf = (nt == 4u) ? pf4 : ParallelForFn{};
                Workspace ws_bulk(
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
                FountainEncoder enc_bulk;
                REQUIRE(enc_bulk.reset(K, S, ws_bulk, FountainCachePolicy::Minimal) == Status::Ok);
                ScopedEncDiag diag;
                REQUIRE(enc_bulk.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                if (qc.expect_m_outer) {
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagQuotMOuter) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagQuotKOuter) == 0u);
                } else {
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagQuotKOuter) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagQuotMOuter) == 0u);
                }
                const ConstQuarterPlaneView p_got = enc_bulk.polynomial_planes();
                REQUIRE(p_got.plane_bytes == L);
                REQUIRE(p_got.stride_bytes == rs);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    REQUIRE(p_got.plane[q] != nullptr);
                    for (uint32_t r = 0u; r < T; ++r) {
                        const size_t off = static_cast<size_t>(r) * rs;
                        REQUIRE(std::memcmp(p_got.plane[q] + off, p_ref.plane[q] + off, L) == 0);
                        for (size_t b = L; b < rs; ++b) {
                            REQUIRE(p_got.plane[q][off + b] == 0u);
                        }
                    }
                }
            }
        }

        // Astra T4-P1-11: Source-anchored FountainDecoder end-to-end recovery back to original
        // unencoded source bytes for r > 1 & GF32 Option 3B quotient cases!
        struct DecAnchorCase { uint32_t K; size_t S; };
        const DecAnchorCase dcases[] = {
            {1152u,   1409u},
            {4352u,   1409u},
            {65538u,  13u},
            {65636u,  13u},
            {131073u, 13u},
        };
        for (const auto& dc : dcases) {
            BlockFixture fx;
            fx.init(dc.K, dc.S, 0x18DAull ^ (uint64_t(dc.K) << 8u) ^ dc.S);
            std::vector<uint8_t> lost(dc.K, 0u);
            const uint32_t p2 = next_pow2(dc.K) >> 1u;
            const uint32_t drop_idx[] = {0u, 1u, 17u, p2 - 1u, p2, dc.K - 1u};
            uint32_t e0 = 0u;
            for (uint32_t idx : drop_idx) {
                if (idx < dc.K && !lost[idx]) {
                    lost[idx] = 1u;
                    ++e0;
                }
            }
            std::vector<uint32_t> reps(e0);
            for (uint32_t i = 0u; i < e0; ++i) {
                reps[i] = i;
            }
            const auto stats = run_roundtrip(fx, lost, reps, FountainConfig{}, pf4, true, false);
            REQUIRE(stats.lost_source_count == e0);
            REQUIRE(stats.repair_used_count == e0);
        }
    }

    // 18e. Minimal 256 B / 128 B Column-Tiled Scratch:
    //      Exact RAM drop, LP64/ILP32-safe overflow & sm <= sf grid (Astra T4-P1-4),
    //      K=65536 S=513 128 B cap execution + K=1 zero-scratch vs source + 4T ObservingParallelFor
    //      (Astra T4-P1-13), odd-S Tier-1 overrun canaries (Astra T4-P1-14), across
    //      emit_repair / emit_repair_planes / emit_repair_batch (Astra P2-4)!
    {
        // Exact RAM reduction bounds (Astra T4-P1-4: handle LP64 vs ILP32 overflow sentinels cleanly)
        const size_t sc_min_1t = FountainEncoder::required_emit_scratch_bytes(
            16384u, 65536u, 1u, FountainCachePolicy::Minimal);
        const size_t sc_full_1t = FountainEncoder::required_emit_scratch_bytes(
            16384u, 65536u, 1u, FountainCachePolicy::Full);
        REQUIRE(sc_min_1t > 0u);
        REQUIRE(sc_min_1t <= size_t{17u} * 1024u * 1024u);  // 16 MiB + 256 B vs 1,028 MiB Full!
        REQUIRE(sc_min_1t * 60u < sc_full_1t);

        const size_t sc_min_65k_8t = FountainEncoder::required_emit_scratch_bytes(
            65537u, 65536u, 8u, FountainCachePolicy::Minimal);
#if SIZE_MAX > UINT32_MAX
        REQUIRE(sc_min_65k_8t > 0u);
        REQUIRE(sc_min_65k_8t <= size_t{513u} * 1024u * 1024u);  // 512 MiB vs 65,792 MiB!
#else
        // On ILP32, 4 * T(131072) * row_stride(16448) > UINT32_MAX -> overflow sentinel 0!
        REQUIRE(sc_min_65k_8t == 0u);
#endif

        // Unconditional Minimal <= Full scratch invariant across broad (K, S, N) grid
        for (uint32_t K : {uint32_t{1u}, uint32_t{2u}, uint32_t{17u}, uint32_t{256u},
                           uint32_t{512u}, uint32_t{1025u}, uint32_t{16384u}, uint32_t{65537u}}) {
            for (size_t S : {size_t{1u}, size_t{13u}, size_t{1001u}, size_t{1409u}, size_t{2048u},
                             size_t{65536u}}) {
                for (uint32_t N : {uint32_t{0u}, uint32_t{1u}, uint32_t{4u}, uint32_t{8u}}) {
                    const size_t sm = FountainEncoder::required_emit_scratch_bytes(
                        K, S, N, FountainCachePolicy::Minimal);
                    const size_t sn = FountainEncoder::required_emit_scratch_bytes(
                        K, S, N, FountainCachePolicy::NoDfs);
                    const size_t sf = FountainEncoder::required_emit_scratch_bytes(
                        K, S, N, FountainCachePolicy::Full);
                    REQUIRE(sn == sf);
#if SIZE_MAX > UINT32_MAX
                    REQUIRE(sm > 0u);
                    REQUIRE(sf > 0u);
                    REQUIRE(sm <= sf);
#else
                    if (K == 16384u && S == 65536u && N >= 4u) {
                        REQUIRE(sf == 0u);
                        REQUIRE(sm > 0u);
                    } else if (sf > 0u) {
                        REQUIRE(sm > 0u);
                        REQUIRE(sm <= sf);
                    }
#endif
                }
            }
        }

        // Astra T4-P1-13: Minimal K = 1 zero-scratch emit_repair / emit_repair_planes /
        // emit_repair_batch compared directly against original source bytes!
        {
            const uint32_t K = 1u;
            const size_t S = 1409u;
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x18E00001ull);
            Workspace ws(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const size_t L = enc.plane_bytes();

            // Tier-1 single (coord=1, exact S bytes) with canary check
            std::vector<uint8_t> single(wl_max, 0xCDu);
            size_t gw = 0u;
            REQUIRE(enc.emit_repair(0u, single.data(), zero_scr, &gw) == Status::Ok);
            REQUIRE(gw == S);
            REQUIRE(std::memcmp(single.data(), fx.src_ptrs[0], S) == 0);
            for (size_t b = S; b < wl_max; ++b) {
                REQUIRE(single[b] == 0xCDu);
            }

            // Tier-1 batch (coords 1..4) with zero scratch + canary check
            std::vector<uint8_t> bbuf(4u * wl_max, 0xCDu);
            std::vector<uint8_t*> bptrs(4u);
            for (uint32_t i = 0u; i < 4u; ++i) bptrs[i] = bbuf.data() + i * wl_max;
            REQUIRE(enc.emit_repair_batch(0u, 4u, bptrs.data(), zero_scr) == Status::Ok);
            for (uint32_t i = 0u; i < 4u; ++i) {
                REQUIRE(std::memcmp(bptrs[i], fx.src_ptrs[0], S) == 0);
                for (size_t b = S; b < wl_max; ++b) {
                    REQUIRE(bptrs[i][b] == 0xCDu);
                }
            }

            // Quarter-planes with zero scratch
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            REQUIRE(enc.emit_repair_planes(0u, qv, zero_scr) == Status::Ok);
            fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, S,
                                      single.data());
            REQUIRE(std::memcmp(single.data(), fx.src_ptrs[0], S) == 0);
        }

        // Bit-exact Minimal column-tiled parity across Tier 1 (odd S with canary overrun guards!),
        // Tier 2, Tier 3, 1T & 4T (with ObservingParallelFor multi-worker assertion)!
        struct MinCase { uint32_t K; size_t S; };
        const MinCase mcases[] = {
            {17u,   1001u},  // Tier 1 odd S (L=251 -> 1 tile) + Tier 2/3
            {17u,   1409u},  // Tier 1 odd S (L=353 -> 2 tiles: 256 + 97, clamps odd tail!)
            {512u,  4099u},  // Tier 2/3 odd S (L=1025 -> 5 tiles: 4x256 + 1!)
            {1025u, 8192u},  // Tier 2/3 large S (L=2048 -> 8 tiles, parallel column-tile 4T!)
        };
        for (const auto& mc : mcases) {
            const uint32_t K = mc.K, T = next_pow2(K), log_t = ceil_log2(K);
            const size_t S = mc.S;
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x18E0ull ^ (uint64_t(K) << 16u) ^ S);

            for (uint32_t nt : {uint32_t{1u}, uint32_t{4u}}) {
                ObservingParallelFor obs{&pool4, 4u};
                ParallelForFn pf = (nt == 4u) ? obs.fn() : ParallelForFn{};
                Workspace ws(
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, nt, FountainCachePolicy::Minimal));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Minimal) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), (nt == 4u) ? pf4 : ParallelForFn{}) ==
                        Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                const size_t L = enc.plane_bytes();

                std::vector<uint8_t> bbuf(64u * wl_max), oracle(wl_max), single(wl_max);
                std::vector<uint8_t*> bptrs(64u);
                for (uint32_t i = 0u; i < 64u; ++i) bptrs[i] = bbuf.data() + i * wl_max;

                // Batch across Tier 1 (if T<256), Tier 2, Tier 3, and 4B+333
                for (uint32_t c0 : {T, (T < 256u) ? uint32_t{256u} : (2u * T), uint32_t{65536u},
                                    uint32_t{4000000333u}}) {
                    // Astra T4-P1-14: prefill all slots with 0xCD canary to catch Tier-1 overruns!
                    std::fill(bbuf.begin(), bbuf.end(), uint8_t{0xCDu});
                    obs.calls.store(0u, std::memory_order_relaxed);
                    obs.max_count.store(0u, std::memory_order_relaxed);
                    ScopedEncDiag diag;
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch(c0 - T, 64u, bptrs.data(), sc, pf) == Status::Ok);
                    if (L > 256u) {
                        REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagMinimalTiled) > 0u);
                    }
                    if (nt == 4u && K == 1025u && S == 8192u) {
                        // Astra T4-P1-13: prove 4T tiled emission actually dispatched >= 2 workers!
                        REQUIRE(obs.calls.load(std::memory_order_relaxed) > 0u);
                        REQUIRE(obs.max_count.load(std::memory_order_relaxed) >= 2u);
                    }
                    for (uint32_t i : {uint32_t{0u}, uint32_t{31u}, uint32_t{63u}}) {
                        const size_t wli =
                            FountainEncoder::repair_wire_bytes_for_index(S, K, (c0 - T) + i);
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0 + i, oracle.data());
                        REQUIRE(std::memcmp(bptrs[i], oracle.data(), wli) == 0);
                        for (size_t b = wli; b < wl_max; ++b) {
                            REQUIRE(bptrs[i][b] == 0xCDu);
                        }
                    }
                    // Single emit_repair with canary guard + emit_repair_planes
                    std::fill(single.begin(), single.end(), uint8_t{0xCDu});
                    sc.reset();
                    size_t gw = 0u;
                    REQUIRE(enc.emit_repair(c0 - T, single.data(), sc, &gw) == Status::Ok);
                    const size_t w0 = FountainEncoder::repair_wire_bytes_for_index(S, K, c0 - T);
                    REQUIRE(gw == w0);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0, oracle.data());
                    REQUIRE(std::memcmp(single.data(), oracle.data(), w0) == 0);
                    for (size_t b = w0; b < wl_max; ++b) {
                        REQUIRE(single[b] == 0xCDu);
                    }

                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                    sc.reset();
                    REQUIRE(enc.emit_repair_planes(c0 - T, qv, sc) == Status::Ok);
                    fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, w0,
                                              single.data());
                    REQUIRE(std::memcmp(single.data(), oracle.data(), w0) == 0);
                }
                // zero_scr still strictly rejected for K > 1
                REQUIRE(enc.emit_repair(0u, single.data(), zero_scr) == Status::WorkspaceTooSmall);
                REQUIRE(enc.emit_repair_batch(0u, 8u, bptrs.data(), zero_scr, pf) ==
                        Status::WorkspaceTooSmall);
            }
        }

        // Astra T4-P1-13: Minimal K = 65536, S = 513 (row_stride = 192 > 128 -> binds the 128 B
        // tile cap!) executed for batch, packed single, and quarter-planes at exact advertised ws!
        {
            const uint32_t K = 65536u, T = 65536u, log_t = 16u;
            const size_t S = 513u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x18E65536ull);
            const size_t ws_req =
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal);
            const size_t sc_req = FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::Minimal);
            // Advertised scratch uses 128 B cap: 4 * 65536 * 128 + 256 = 33,554,688 B (< 48 MiB)
            REQUIRE(sc_req <= size_t{34u} * 1024u * 1024u);
            Workspace ws(ws_req);
            Workspace sc(sc_req);
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            const size_t L = enc.plane_bytes();

            std::vector<uint8_t> bbuf(16u * wl), single(wl), oracle(wl);
            std::vector<uint8_t*> bptrs(16u);
            for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl;

            ScopedEncDiag diag;
            sc.reset();
            REQUIRE(enc.emit_repair_batch(0u, 16u, bptrs.data(), sc) == Status::Ok);
            for (uint32_t i : {uint32_t{0u}, uint32_t{7u}, uint32_t{15u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, oracle.data());
                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
            }
            sc.reset();
            size_t gw = 0u;
            REQUIRE(enc.emit_repair(9u, single.data(), sc, &gw) == Status::Ok);
            REQUIRE(gw == wl);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 9u, oracle.data());
            REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);

            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            sc.reset();
            REQUIRE(enc.emit_repair_planes(9u, qv, sc) == Status::Ok);
            fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                      single.data());
            REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
            REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagMinimalTiled) >= 3u);
        }

        // Code P2-3 regression: Minimal K = 512, S = 2049 (L = 513 = 2*256 + 1B tail tile) on 4T
        // absorbs the 1-byte tail tile into the last worker so every worker runs >= 256 B!
        {
            const uint32_t K = 512u, T = 512u, log_t = 9u;
            const size_t S = 2049u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x18E02049ull);
            Workspace ws(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 4u, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            std::vector<uint8_t> bbuf(16u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(16u);
            for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl;
            ObservingParallelFor obs{&pool4, 4u};
            const ParallelForFn obs_pf = obs.fn();
            sc.reset();
            REQUIRE(enc.emit_repair_batch((2u << 16u) - T, 16u, bptrs.data(), sc, obs_pf) ==
                    Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 1u);
            REQUIRE(obs.min_count.load(std::memory_order_relaxed) == 2u);
            REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 2u);
            for (uint32_t i : {uint32_t{0u}, uint32_t{7u}, uint32_t{15u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (2u << 16u) + i, oracle.data());
                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
            }
        }
    }
}

// ============================================================================
// Test 19: Wave B-2D (R2-U2) Multi-Radix R8/R4/R2 DFS, L3 Frontier Checkpoint,
//          Zero-Scratch All-Resident Replay, Carbon #1151 & Astra #1154 Contracts
// ============================================================================
void test_wave_b2d_r2_u2_multi_radix_dfs_and_frontier() {
    using namespace serval;
    std::printf("[Test 19] Wave B-2D (R2-U2): Multi-Radix DFS, L3 Frontier, Guardrails & P2-1...\n");
    ThreadPool pool4(4u);
    const ParallelForFn pf4 = pool4.parallel_for_fn();
    Workspace zero_scr;

    // 19a. Exhaustive log_m in [9..16] multi-radix schedule parity (R2/R4/R8, tiny-S NoDfs R2-root,
    //      Epoch 0 Pair6 pack+butterfly, Epoch 2 Direct, Epoch 3 c==0, bulk frontier, adaptive
    //      sequential streaming frontier, cold short-burst zero-tax, and backward/mid seeks).
    {
        struct SchedCase {
            uint32_t K;
            size_t S;
            bool check_4t;
            bool check_ep0;
            bool expect_r8_full;
            bool expect_r8_nodfs;
        };
        const SchedCase scases[] = {
            // log_m=9 (outer=1: [1])
            {512u,   64u,   true,  true,  false, false},
            {512u,   1409u, true,  true,  false, false},
            // log_m=10 (outer=2: Full=[2], NoDfs S=64=[1,1] + root frontier, NoDfs S=1409=[2])
            {1024u,  64u,   true,  true,  false, false},
            {1024u,  1409u, true,  true,  false, false},
            {1024u,  8193u, true,  false, false, false},
            // log_m=11 (outer=3: Full=[3], NoDfs S=64=[1,2], NoDfs S=1409=[3])
            {2048u,  64u,   true,  true,  true,  false},
            {2048u,  1409u, true,  true,  true,  true},
            // log_m=12 (outer=4: Full=[2,2], NoDfs S=64=[1,3] (R8!), NoDfs S=1409=[2,2])
            {4096u,  64u,   true,  true,  false, true},
            {4096u,  1409u, true,  true,  false, false},
            {4096u,  8193u, true,  false, false, false},
            // log_m=13 (outer=5: [2,3])
            {8192u,  64u,   true,  true,  true,  true},
            {8192u,  1409u, true,  true,  true,  true},
            // log_m=14 (outer=6: [3,3])
            {16384u, 64u,   true,  true,  true,  true},
            {16384u, 1409u, true,  true,  true,  true},
            // log_m=15 (outer=7: [2,2,3], incl. Epoch 0 Pair6 M=32768!)
            {32768u, 64u,   true,  true,  true,  true},
            {32768u, 1409u, false, true,  true,  true},
            // log_m=16 (outer=8: [2,3,3])
            {65536u, 64u,   true,  false, true,  true},
        };

        for (const auto& tc : scases) {
            const uint32_t K = tc.K;
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            const size_t S = tc.S;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x19A00000ull ^ (uint64_t(K) << 16u) ^ S);

            for (FountainCachePolicy pol :
                 {FountainCachePolicy::Full, FountainCachePolicy::NoDfs}) {
                const uint32_t max_nt = tc.check_4t ? 4u : 1u;
                for (uint32_t nt = 1u; nt <= max_nt; nt += 3u) {
                    const ParallelForFn pf = (nt == 4u) ? pf4 : ParallelForFn{};
                    Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                    Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, nt, pol));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                    const ConstQuarterPlaneView poly = enc.polynomial_planes();

                    const uint32_t bulk_n = std::min<uint32_t>(T, 2048u);
                    std::vector<uint8_t> bbuf(static_cast<size_t>(bulk_n) * wl);
                    std::vector<uint8_t*> bptrs(bulk_n);
                    for (uint32_t i = 0u; i < bulk_n; ++i) bptrs[i] = bbuf.data() + i * wl;
                    std::vector<uint8_t> oracle(wl);

                    auto verify_pts = [&](uint32_t c0, uint32_t cnt) {
                        const uint32_t pts[] = {
                            0u,
                            (cnt > 256u) ? 255u : (cnt - 1u),
                            (cnt > 256u) ? 256u : (cnt / 2u),
                            cnt - 1u,
                        };
                        uint32_t prev = ~uint32_t{0u};
                        for (uint32_t i : pts) {
                            if (i == prev || i >= cnt) continue;
                            prev = i;
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0 + i,
                                                         oracle.data());
                            REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                        }
                    };

                    // (1) Epoch 0 (Pair6 rad=1/2/3 + canonical M=1024/2048 root frontier)
                    if (tc.check_ep0 && T < 65536u) {
                        const uint32_t ep0_n = std::min<uint32_t>(256u, T - 1u);
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch(0u, ep0_n, bptrs.data(), sc, pf) ==
                                Status::Ok);
                        verify_pts(T, ep0_n);
                        // Second leaf in Epoch 0 (promotes sequential frontier on Full for T>=4096)
                        if (T >= 1024u) {
                            sc.reset();
                            REQUIRE(enc.emit_repair_batch(256u, 256u, bptrs.data(), sc, pf) ==
                                    Status::Ok);
                            verify_pts(T + 256u, 256u);
                        }
                        // Mid-frontier backward seek on Epoch 0
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch(37u, 64u, bptrs.data(), sc, pf) ==
                                Status::Ok);
                        verify_pts(T + 37u, 64u);
                    }

                    // (2) Epoch 2 (Direct): cold short-burst (zero frontier tax on Full!) +
                    //     sequential streaming promotion + backward/mid-frontier seek + R8 witness
                    {
                        const uint32_t e2 = 2u << 16u;
                        ScopedEncDiag diag;
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch(e2 - T, 16u, bptrs.data(), sc, pf) ==
                                Status::Ok);
                        verify_pts(e2, 16u);
                        if (pol == FountainCachePolicy::Full) {
                            // Cold 16-pkt burst must NEVER pay speculative frontier FFT tax!
                            REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) ==
                                             0u);
                        }
                        if (pol == FountainCachePolicy::Full) {
                            if (tc.expect_r8_full) {
                                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsRadix8) >
                                                 0u);
                            } else {
                                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsRadix8) ==
                                                 0u);
                            }
                        } else {
                            if (tc.expect_r8_nodfs) {
                                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsRadix8) >
                                                 0u);
                            } else {
                                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsRadix8) ==
                                                 0u);
                            }
                        }

                        // Stream through leaf 0 -> next frontier boundary (verifies sequential
                        // frontier promotion under Full for T >= 4096!)
                        const uint32_t stream_leaves = std::min<uint32_t>(T >> 8u, 9u);
                        for (uint32_t lf = 0u; lf < stream_leaves; ++lf) {
                            const uint32_t c0 = e2 + (lf << 8u);
                            sc.reset();
                            REQUIRE(enc.emit_repair_batch(c0 - T, 256u, bptrs.data(), sc, pf) ==
                                    Status::Ok);
                            if (lf == 0u || lf == 4u || lf == stream_leaves - 1u) {
                                verify_pts(c0, 256u);
                            }
                        }
                        if (pol == FountainCachePolicy::Full && T >= 4096u) {
                            // Adaptive sequential frontier MUST engage at leaf 4 (1K) or leaf 8 (2K)!
                            REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) >
                                             0u);
                        }

                        // B2D-P1-2: Probe distant root children & dfs_leaf_eval[1..3] words at
                        // M = 65,536 (leaves 64, 129, 255 -> offsets 16384, 33024, 65280) +
                        // 0-scratch backward replay under Full!
                        if (T == 65536u) {
                            for (uint32_t dist_lf : {uint32_t{64u}, uint32_t{129u}, uint32_t{255u}}) {
                                const uint32_t dc0 = e2 + (dist_lf << 8u);
                                sc.reset();
                                REQUIRE(enc.emit_repair_batch(dc0 - T, 256u, bptrs.data(), sc,
                                                              pf) == Status::Ok);
                                verify_pts(dc0, 256u);
                            }
                            if (pol == FountainCachePolicy::Full) {
                                // Backward 0-scratch replay across words [1], [2], [3]
                                for (uint32_t dist_lf :
                                     {uint32_t{64u}, uint32_t{129u}, uint32_t{255u}}) {
                                    const uint32_t dc0 = e2 + (dist_lf << 8u) + 19u;
                                    REQUIRE(enc.emit_repair_batch(dc0 - T, 32u, bptrs.data(),
                                                                  zero_scr, pf) == Status::Ok);
                                    verify_pts(dc0, 32u);
                                }
                            }
                        }

                        // Backward + random mid-frontier seek inside Epoch 2
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch((e2 + 333u) - T, 97u, bptrs.data(), sc, pf) ==
                                Status::Ok);
                        verify_pts(e2 + 333u, 97u);
                    }

                    // (3) Epoch 3 (c == 0): bulk frontier (rem >= f_rows) witness + parity
                    {
                        const uint32_t e3 = 3u << 16u;
                        ScopedEncDiag diag;
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch(e3 - T, bulk_n, bptrs.data(), sc, pf) ==
                                Status::Ok);
                        verify_pts(e3, bulk_n);
                        if (T >= 1024u) {
                            REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) >
                                             0u);
                        }
                        // Second block wrap (when T < 65536)
                        if (T <= 16384u) {
                            const uint32_t c_blk1 = e3 + T;
                            sc.reset();
                            REQUIRE(enc.emit_repair_batch(c_blk1 - T, bulk_n, bptrs.data(), sc,
                                                          pf) == Status::Ok);
                            verify_pts(c_blk1, bulk_n);
                        }
                    }
                }
            }
        }
    }

    // 19b. Carbon #1151 (#1-#4) & Astra #1154 (P0 #1-#5) Contracts:
    {
        // (1) Zero workspace growth + strict policy RAM ordering (ws_min < ws_nodfs < ws_full,
        //     ws_min * 2 < ws_full) across (K, S) grid.
        for (uint32_t K : {uint32_t{256u}, uint32_t{512u}, uint32_t{1024u}, uint32_t{4096u},
                           uint32_t{16384u}, uint32_t{65536u}}) {
            for (size_t S : {size_t{64u}, size_t{1408u}, size_t{1409u}, size_t{8193u}}) {
                const size_t ws_min =
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal);
                const size_t ws_nodfs =
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs);
                const size_t ws_full =
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full);
                REQUIRE(ws_min > 0u);
                REQUIRE(ws_min < ws_nodfs);
                REQUIRE(ws_nodfs < ws_full);
                if (S > size_t{128u}) {
                    REQUIRE(ws_min * 2u < ws_full);
                }
                const size_t base_planes =
                    static_cast<size_t>(next_pow2(K)) * 4u *
                    align_up((S + 3u) / 4u, size_t{64u});
                // Verify zero hidden workspace growth above policy budgets (allowing stride anti-alias)
                REQUIRE(ws_min <= base_planes + (base_planes / 2u) + size_t{65536u});
                REQUIRE(ws_nodfs <= (base_planes * 2u) + base_planes + size_t{131072u});
                REQUIRE(ws_full <= (base_planes * 3u) + (base_planes * 3u / 2u) + size_t{262144u});
            }
        }

        // (2) Astra P0-1 / Carbon #1: NoDfs multi-radix `< 2*M` c==0 unwind cutoff on
        //     K=4096 S=1409 ([2,2]), K=4096 S=64 ([1,3]), and K=16384 S=64 ([3,3]).
        struct CutoffCase { uint32_t K; size_t S; };
        for (const auto& cc : {CutoffCase{4096u, 1409u}, CutoffCase{4096u, 64u},
                               CutoffCase{16384u, 64u}}) {
            const uint32_t K = cc.K, T = next_pow2(K), log_t = ceil_log2(K);
            const size_t S = cc.S;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x19B10000ull ^ (uint64_t(K) << 8u) ^ S);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::NoDfs));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            std::vector<uint8_t> bbuf(256u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

            // Partial epoch (1 leaf on Epoch 2): wf_unwind_rows < 2*M -> Epoch 3 uses c==0!
            sc.reset();
            REQUIRE(enc.emit_repair_batch((2u << 16u) - T, 256u, bptrs.data(), sc) == Status::Ok);
            {
                ScopedEncDiag diag;
                sc.reset();
                REQUIRE(enc.emit_repair_batch((3u << 16u) - T, 256u, bptrs.data(), sc) ==
                        Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 0u);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (3u << 16u) + 77u,
                                             oracle.data());
                REQUIRE(std::memcmp(bptrs[77u], oracle.data(), wl) == 0);
            }

            // Full block via 256-pkt leaves on Epoch 4: wf_unwind_rows == 2*M (NOT < 2*M) ->
            // Epoch 5 skips restore and runs Direct rebase!
            const uint32_t num_leaves = T >> 8u;
            for (uint32_t lf = 0u; lf < num_leaves; ++lf) {
                sc.reset();
                REQUIRE(enc.emit_repair_batch(((4u << 16u) + (lf << 8u)) - T, 256u, bptrs.data(),
                                              sc) == Status::Ok);
            }
            {
                ScopedEncDiag diag;
                sc.reset();
                REQUIRE(enc.emit_repair_batch((5u << 16u) - T, 256u, bptrs.data(), sc) ==
                        Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 0u);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (5u << 16u) + 199u,
                                             oracle.data());
                REQUIRE(std::memcmp(bptrs[199u], oracle.data(), wl) == 0);
            }
        }

        // (3) Astra P0-2 / Carbon #2: NoDfs M in {1024, 2048} root transient frontier ->
        //     local_blk switch MUST NOT spuriously retwiddle unexpanded canonical epoch_dual_!
        for (uint32_t K : {uint32_t{1024u}, uint32_t{2048u}}) {
            for (size_t S : {size_t{64u}, size_t{1409u}}) {
                const uint32_t T = K, log_t = ceil_log2(K);
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x19B20000ull ^ (uint64_t(K) << 8u) ^ S);
                Workspace ws(
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::NoDfs));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();
                std::vector<uint8_t> bbuf(static_cast<size_t>(T) * wl), oracle(wl);
                std::vector<uint8_t*> bptrs(T);
                for (uint32_t i = 0u; i < T; ++i) bptrs[i] = bbuf.data() + i * wl;

                const uint32_t e2 = 2u << 16u;
                // Step A: Full M-row transient root frontier at local_blk = 0 (wf_lvl_mask[0]==0!)
                {
                    ScopedEncDiag diag;
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch(e2 - T, T, bptrs.data(), sc) == Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 1u);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e2 + T - 1u, oracle.data());
                    REQUIRE(std::memcmp(bptrs[T - 1u], oracle.data(), wl) == 0);
                }
                // Step B: Leaf 0 of local_blk = 1 (must NOT retwiddle unexpanded root!)
                {
                    ScopedEncDiag diag;
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch((e2 + T) - T, 256u, bptrs.data(), sc) ==
                            Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e2 + T + 111u,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[111u], oracle.data(), wl) == 0);
                }
                // Step C: Leaf 0 of local_blk = 2 (NOW root IS expanded -> retwiddles cleanly!)
                {
                    ScopedEncDiag diag;
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch((e2 + 2u * T) - T, 256u, bptrs.data(), sc) ==
                            Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 1u);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e2 + 2u * T + 222u,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[222u], oracle.data(), wl) == 0);
                }
            }
        }

        // (4) Astra P0-3: Full M in {1024, 2048} root frontier canonical bypass (Epoch 2)
        //     + Epoch 0 Path-B per-leaf parity
        for (uint32_t K : {uint32_t{1024u}, uint32_t{2048u}}) {
            const uint32_t T = K, log_t = ceil_log2(K);
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x19B30000ull ^ K);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 4u, FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            std::vector<uint8_t> bbuf(static_cast<size_t>(T) * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(T);
            for (uint32_t i = 0u; i < T; ++i) bptrs[i] = bbuf.data() + i * wl;

            // Epoch 2 (coord = 2<<16 .. +T): Path A bulk root frontier (last_lvl == 0) bypasses
            // Level-0 fft_gf8 directly on canonical epoch_dual_!
            {
                ScopedEncDiag diag;
                sc.reset();
                REQUIRE(enc.emit_repair_batch((2u << 16u) - T, T, bptrs.data(), sc, pf4) ==
                        Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsRadix8) == 0u);
                for (uint32_t i : {uint32_t{0u}, T / 2u, T - 1u}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, (2u << 16u) + i,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                }
            }
            // Epoch 0 Path B (ep_span < T): uses per-leaf DFS on local_blk = 1 cleanly.
            sc.reset();
            REQUIRE(enc.emit_repair_batch(0u, 256u, bptrs.data(), sc, pf4) == Status::Ok);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 255u, oracle.data());
            REQUIRE(std::memcmp(bptrs[255u], oracle.data(), wl) == 0);
        }

        // (5) Astra P0-4 & P0-5: Full 0-scratch all-resident emit_repair_batch + mixed 0-scratch
        //     atomicity + sequential emit_repair across speculative frontier leaves into leaf 4
        //     + backward replay non-regression + terminal 0xFFFFFF00..0xFFFFFFFF + NoDfs tight
        //     rewindable scratch frontier fallback!
        {
            const uint32_t K = 4096u, T = 4096u, log_t = 12u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x19B40000ull);

            // (5a) Full policy checks
            {
                Workspace ws(
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 4u, FountainCachePolicy::Full));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                std::vector<uint8_t> bbuf(1024u * wl), oracle(wl), single(wl);
                std::vector<uint8_t*> bptrs(1024u);
                for (uint32_t i = 0u; i < 1024u; ++i) bptrs[i] = bbuf.data() + i * wl;

                const uint32_t e2 = 2u << 16u;
                // Evaluate frontier 0 (leaves 0..3 = 1024 rows) via bulk frontier
                sc.reset();
                REQUIRE(enc.emit_repair_batch(e2 - T, 1024u, bptrs.data(), sc, pf4) == Status::Ok);

                // All-resident 0-scratch emit_repair_batch replay (arbitrary sub-range [17..900))
                std::fill(bbuf.begin(), bbuf.end(), uint8_t{0xCDu});
                const uint64_t before_em = enc.emitted_repairs();
                REQUIRE(enc.emit_repair_batch((e2 + 17u) - T, 883u, bptrs.data(), zero_scr, pf4) ==
                        Status::Ok);
                REQUIRE(enc.emitted_repairs() == before_em + 883u);
                for (uint32_t i : {uint32_t{0u}, uint32_t{400u}, uint32_t{882u}}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e2 + 17u + i, oracle.data());
                    REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                }

                // Mixed resident + non-resident batch ([900..1100)) with 0 scratch ->
                // MUST return WorkspaceTooSmall, zero bytes clobbered, emitted_repairs unchanged,
                // and frontier 0 still 100% resident!
                std::fill(bbuf.begin(), bbuf.end(), uint8_t{0xCDu});
                const uint64_t before_fail = enc.emitted_repairs();
                REQUIRE(enc.emit_repair_batch((e2 + 900u) - T, 200u, bptrs.data(), zero_scr, pf4) ==
                        Status::WorkspaceTooSmall);
                REQUIRE(enc.emitted_repairs() == before_fail);
                for (size_t i = 0u; i < 200u * wl; ++i) {
                    REQUIRE(bbuf[i] == 0xCDu);
                }
                // B2D-P1-3: Full frontier 0 ([0..1024), leaves 0..3) still 100% resident, AND
                // rejected leaf 4 ([1024..1040)) is NOT resident under 0 scratch!
                std::fill(bbuf.begin(), bbuf.end(), uint8_t{0xCDu});
                REQUIRE(enc.emit_repair_batch(e2 - T, 1024u, bptrs.data(), zero_scr) == Status::Ok);
                for (uint32_t idx :
                     {uint32_t{0u}, uint32_t{256u}, uint32_t{512u}, uint32_t{768u},
                      uint32_t{1023u}}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e2 + idx, oracle.data());
                    REQUIRE(std::memcmp(bptrs[idx], oracle.data(), wl) == 0);
                }
                REQUIRE(enc.emit_repair_batch((e2 + 1024u) - T, 16u, bptrs.data(), zero_scr) ==
                        Status::WorkspaceTooSmall);

                // B2D-P1-1: Single-packet replay (emit_repair & emit_repair_planes) updates
                // aux->dfs_last_leaf so a subsequent non-sequential batch at leaf 4 does NOT
                // speculatively fire a 1,024-row frontier FFT!
                {
                    REQUIRE(enc.emit_repair(e2 - T, single.data(), zero_scr) == Status::Ok);
                    ScopedEncDiag diag;
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch((e2 + 1024u) - T, 16u, bptrs.data(), sc) ==
                            Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 0u);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e2 + 1024u, oracle.data());
                    REQUIRE(std::memcmp(bptrs[0u], oracle.data(), wl) == 0);

                    // Same check via emit_repair_planes() backward replay before leaf 8!
                    sc.reset();
                    REQUIRE(enc.emit_repair_batch((e2 + 1024u) - T, 1024u, bptrs.data(), sc) ==
                            Status::Ok);
                    const size_t L_p = enc.plane_bytes();
                    std::vector<uint8_t> pl0(L_p), pl1(L_p), pl2(L_p), pl3(L_p);
                    QuarterPlaneView qv{{pl0.data(), pl1.data(), pl2.data(), pl3.data()}, L_p, L_p};
                    REQUIRE(enc.emit_repair_planes(e2 - T, qv, zero_scr) == Status::Ok);
                    {
                        ScopedEncDiag diag2;
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch((e2 + 2048u) - T, 16u, bptrs.data(), sc) ==
                                Status::Ok);
                        REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) ==
                                         0u);
                    }
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, e2 + 2048u, oracle.data());
                    REQUIRE(std::memcmp(bptrs[0u], oracle.data(), wl) == 0);
                }

                // Astra P0-5: On a fresh epoch (e4), prime frontier 0 (leaves 0..3) then promote
                // sequential frontier 1 at leaf 4 (speculatively evaluates leaves 4..7 while
                // serving ONLY leaf 4 so dfs_next_leaf_ == 5!), step via 0-scratch single
                // emit_repair across leaves 5, 6, 7 -> backward replay leaf 4 (must NOT regress
                // dfs_next_leaf_!) -> step into unevaluated leaf 8 with 0 scratch!
                const uint32_t e4 = 4u << 16u;
                sc.reset();
                REQUIRE(enc.emit_repair_batch(e4 - T, 1024u, bptrs.data(), sc) == Status::Ok);
                sc.reset();
                REQUIRE(enc.emit_repair_batch((e4 + 1024u) - T, 256u, bptrs.data(), sc) ==
                        Status::Ok);
                for (uint32_t lf : {uint32_t{5u}, uint32_t{6u}, uint32_t{7u}, uint32_t{4u},
                                    uint32_t{8u}}) {
                    const uint32_t c = e4 + (lf << 8u);
                    REQUIRE(enc.emit_repair(c - T, single.data(), zero_scr) == Status::Ok);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle.data());
                    REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
                }

                // B2D-P1-4: Terminal 64-bit dfs_end continuation across 0xFFFFFE00 -> unevaluated
                // 0xFFFFFF00 -> 0xFFFFFFFF (dfs_end reaches 1ULL << 32 with zero 32-bit wrap!)
                sc.reset();
                REQUIRE(enc.emit_repair_batch(0xFFFFFE00u - T, 256u, bptrs.data(), sc, pf4) ==
                        Status::Ok);
                // Backward replay resident 0xFFFFFE00 (must NOT regress dfs_next_leaf_)
                REQUIRE(enc.emit_repair(0xFFFFFE00u - T, single.data(), zero_scr) == Status::Ok);
                // Advance via 0-scratch emit_repair into UNEVALUATED terminal leaf 0xFFFFFF00!
                REQUIRE(enc.emit_repair(0xFFFFFF00u - T, single.data(), zero_scr) == Status::Ok);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, 0xFFFFFF00u, oracle.data());
                REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
                // Replay final coordinate 0xFFFFFFFF with 0 scratch (both single and batch!)
                REQUIRE(enc.emit_repair(0xFFFFFFFFu - T, single.data(), zero_scr) == Status::Ok);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, 0xFFFFFFFFu, oracle.data());
                REQUIRE(std::memcmp(single.data(), oracle.data(), wl) == 0);
                std::fill(bbuf.begin(), bbuf.end(), uint8_t{0xCDu});
                REQUIRE(enc.emit_repair_batch(0xFFFFFFF0u - T, 16u, bptrs.data(), zero_scr) ==
                        Status::Ok);
                REQUIRE(std::memcmp(bptrs[15u], oracle.data(), wl) == 0);
            }

            // (5b) NoDfs tight-scratch rewindable frontier fallback (leaf fits, frontier does NOT!)
            {
                // At K=2048, S=1409 (f_rows=2048): half_blk = 4*1024*rs; leaf(256) + frontier(2048)
                // > half_blk + 256 B, so exact `half_blk + 256 B` passes preflight & leaf_scope,
                // while frontier_scope cleanly rewinds and falls back to per-leaf wavefront!
                const uint32_t K1 = 2048u, T1 = 2048u, log_t1 = 11u;
                BlockFixture fx1;
                fx1.init(K1, S, 0x19B50000ull);
                Workspace ws1(
                    FountainEncoder::required_workspace_bytes(K1, S, FountainCachePolicy::NoDfs));
                FountainEncoder enc1;
                REQUIRE(enc1.reset(K1, S, ws1, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc1.encode_block(fx1.src_ptrs.data()) == Status::Ok);
                const ConstQuarterPlaneView poly1 = enc1.polynomial_planes();
                const size_t rs1 = poly1.stride_bytes;
                const size_t tight_cap = (size_t{4u} * (T1 >> 1u) * rs1) + size_t{256u};
                Workspace tight_sc(tight_cap);

                std::vector<uint8_t> bbuf(T1 * wl), oracle(wl);
                std::vector<uint8_t*> bptrs(T1);
                for (uint32_t i = 0u; i < T1; ++i) bptrs[i] = bbuf.data() + i * wl;

                ScopedEncDiag diag;
                tight_sc.reset();
                REQUIRE(enc1.emit_repair_batch((2u << 16u) - T1, T1, bptrs.data(), tight_sc) ==
                        Status::Ok);
                // B2D-P1-5: Frontier alloc rewound cleanly -> 0 frontier FFTs, >0 per-leaf R8
                // wavefront calls (proving `[3]` per-leaf path ran!), and exact 0 bytes used!
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 0u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsRadix8) > 0u);
                REQUIRE(tight_sc.used() == 0u);
                for (uint32_t i : {uint32_t{0u}, uint32_t{512u}, T1 - 1u}) {
                    eval_poly_direct_gf32_oracle(poly1, K1, T1, log_t1, S, (2u << 16u) + i,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                }
            }
        }
    }

    // 19c. Astra #1154 P1-1: Mid-Run Multi-ISA Switching During Active Multi-Radix Wavefront
    //      (NoDfs) & Out-of-Place DFS (Full) Across Epoch 0 AND Epoch 2 -> Epoch 3 (c == 0)
    //      including tiny-S (S=64), odd S=1409, and large odd S=8193!
    {
        const IsaLevel orig_isa = active_isa();
        ScopedIsaOverride restore_guard(orig_isa);
        std::vector<IsaLevel> host_isas;
        for (IsaLevel lv : {IsaLevel::Scalar, IsaLevel::Neon, IsaLevel::Ssse3, IsaLevel::Avx128,
                            IsaLevel::Avx2, IsaLevel::Avx2Gfni, IsaLevel::Avx512,
                            IsaLevel::Avx512Gfni}) {
            if (set_forced_isa(lv) && active_isa() == lv) {
                host_isas.push_back(lv);
            }
        }
        REQUIRE(set_forced_isa(orig_isa));
        REQUIRE(!host_isas.empty());
        // B2D-P1-6: Prove host's max supported ISA is exercised (and >= 2 ISAs on SIMD hosts).
        REQUIRE(std::find(host_isas.begin(), host_isas.end(), supported_isa()) != host_isas.end());
        if (supported_isa() != IsaLevel::Scalar) {
            REQUIRE(host_isas.size() >= size_t{2u});
        }

        struct IsaCase { uint32_t K; size_t S; };
        for (const auto& ic : {IsaCase{2048u, 64u}, IsaCase{2048u, 1409u},
                               IsaCase{4096u, 64u}, IsaCase{4096u, 1409u},
                               IsaCase{4096u, 8193u}}) {
            const uint32_t K = ic.K, T = next_pow2(K), log_t = ceil_log2(K);
            const size_t S = ic.S;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x19C00000ull ^ (uint64_t(K) << 8u) ^ S);
            std::vector<uint8_t> bbuf(256u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

            for (FountainCachePolicy pol :
                 {FountainCachePolicy::NoDfs, FountainCachePolicy::Full}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 4u, pol));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                // Cycle through EVERY supported ISA mid-stream in Epoch 0 AND Epoch 2 -> Epoch 3!
                size_t isa_idx = 0u;
                for (uint32_t ep_base : {T, uint32_t{2u} << 16u, uint32_t{3u} << 16u}) {
                    const uint32_t num_steps = std::min<uint32_t>(
                        static_cast<uint32_t>(host_isas.size()) + 1u, (T >> 8u));
                    for (uint32_t lf = 0u; lf < num_steps; ++lf) {
                        const IsaLevel next_lv = host_isas[isa_idx % host_isas.size()];
                        ++isa_idx;
                        REQUIRE(set_forced_isa(next_lv));
                        REQUIRE(active_isa() == next_lv);
                        const uint32_t c0 = ep_base + (lf << 8u);
                        sc.reset();
                        REQUIRE(enc.emit_repair_batch(c0 - T, 256u, bptrs.data(), sc,
                                                      (lf & 1u) ? pf4 : ParallelForFn{}) ==
                                Status::Ok);
                        for (uint32_t i : {uint32_t{0u}, uint32_t{127u}, uint32_t{255u}}) {
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0 + i,
                                                         oracle.data());
                            REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                        }
                    }
                }
            }
        }
        REQUIRE(set_forced_isa(orig_isa));
    }

    // 19d. Astra #1140 P2-1: pack_task_outputs honors parallel_min_slab_bytes via
    //      row_parallel_chunks (differential witness across two floors: 131072 B -> 4 workers vs
    //      262144 B -> <= 2 workers on K=512, S=1024, 4T, Minimal)!
    {
        const uint32_t K = 512u, T = 512u, log_t = 9u;
        const size_t S = 1024u;
        const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
        BlockFixture fx;
        fx.init(K, S, 0x19D00000ull);
        std::vector<uint8_t> bbuf(512u * wl), oracle(wl);
        std::vector<uint8_t*> bptrs(512u);
        for (uint32_t i = 0u; i < 512u; ++i) bptrs[i] = bbuf.data() + i * wl;

        for (size_t slab_floor : {size_t{131072u}, size_t{262144u}}) {
            FountainConfig cfg{};
            cfg.parallel_min_slab_bytes = slab_floor;
            Workspace ws(
                FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 4u, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            ObservingParallelFor obs{&pool4, 4u};
            sc.reset();
            REQUIRE(enc.emit_repair_batch(0u, 512u, bptrs.data(), sc, obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) >= 1u);
            if (slab_floor == size_t{131072u}) {
                REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 4u);
            } else {
                REQUIRE(obs.max_count.load(std::memory_order_relaxed) <= 2u);
            }
            for (uint32_t i : {uint32_t{0u}, uint32_t{255u}, uint32_t{511u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, oracle.data());
                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
            }
        }
    }
}

// ============================================================================
// 20. Wave B-3D: Lock-Free Concurrent `const` FountainEncoder Repair Emission
//     - required_const_emit_scratch_bytes bounds, sentinels & policy independence
//     - Bit-exact parity across Full/NoDfs/Minimal, odd/large S, all 3 tiers & 0xFFFFFFFF
//     - Zero mutation of active_tier()/emitted_repairs()/DFS/epoch caches + resume parity
//     - CPP-P1-1 empty-set bookkeeping & mixed-tier emit_repair_set atomic preflight
//     - 8-thread Clang TSan concurrent stress (1T/thread AND shared 4T ThreadPool)
// ============================================================================
void test_wave_b3d_const_concurrent_emit() {
    using namespace serval;
    std::printf("[20/20] Wave B-3D lock-free concurrent const FountainEncoder emit...\n");

    // 20a. required_const_emit_scratch_bytes contract, sentinels, compactness & monotonicity.
    {
        REQUIRE(FountainEncoder::required_const_emit_scratch_bytes(0u, 1408u, 1u) == 0u);
        REQUIRE(FountainEncoder::required_const_emit_scratch_bytes(
                    FountainEncoder::kMaxK + 1u, 1408u, 1u) == 0u);
        REQUIRE(FountainEncoder::required_const_emit_scratch_bytes(64u, 0u, 1u) == 0u);
        REQUIRE(FountainEncoder::required_const_emit_scratch_bytes(
                    64u, std::numeric_limits<size_t>::max(), 1u) == 0u);

        // Valid K == 1 always returns kWorkspaceAlignment (64 B) sentinel.
        for (size_t S : {size_t{1u}, size_t{37u}, size_t{1408u}, size_t{65536u}}) {
            REQUIRE(FountainEncoder::required_const_emit_scratch_bytes(1u, S, 1u) ==
                    kWorkspaceAlignment);
            REQUIRE(FountainEncoder::required_const_emit_scratch_bytes(1u, S, 8u) ==
                    kWorkspaceAlignment);
        }

        // Exact equivalence with Minimal scratch and <= Full scratch across (K, S, max_threads).
        for (uint32_t K : {uint32_t{2u}, uint32_t{17u}, uint32_t{256u}, uint32_t{1024u},
                           uint32_t{4096u}, uint32_t{16384u}}) {
            for (size_t S : {size_t{1u}, size_t{37u}, size_t{1408u}, size_t{65536u}}) {
                const size_t c0 = FountainEncoder::required_const_emit_scratch_bytes(K, S, 0u);
                const size_t c1 = FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u);
                const size_t c4 = FountainEncoder::required_const_emit_scratch_bytes(K, S, 4u);
                const size_t c128 = FountainEncoder::required_const_emit_scratch_bytes(K, S, 128u);
                const size_t c256 = FountainEncoder::required_const_emit_scratch_bytes(K, S, 256u);
                REQUIRE(c1 > 0u);
                REQUIRE(c0 == c1);
                REQUIRE(c1 == FountainEncoder::required_emit_scratch_bytes(
                                  K, S, 1u, FountainCachePolicy::Minimal));
                REQUIRE(c4 == FountainEncoder::required_emit_scratch_bytes(
                                  K, S, 4u, FountainCachePolicy::Minimal));
                REQUIRE(c128 == FountainEncoder::required_emit_scratch_bytes(
                                    K, S, 128u, FountainCachePolicy::Minimal));
                REQUIRE(c128 == c256);
                if (c4 > 0u) {
                    REQUIRE(c4 >= c1);
                }
                if (c128 > 0u) {
                    REQUIRE(c4 > 0u);
                    REQUIRE(c128 >= c4);
                }
                const size_t full1 = FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Full);
                if (full1 > 0u) {
                    REQUIRE(c1 <= full1);
                }
            }
        }
        // B3D-P1-6: Unconditional strict monotonicity + 128/256 clamp on a representable (K, S)
        // (guaranteed nonzero on both ILP32 and LP64).
        {
            const size_t sc1 = FountainEncoder::required_const_emit_scratch_bytes(256u, 1408u, 1u);
            const size_t sc4 = FountainEncoder::required_const_emit_scratch_bytes(256u, 1408u, 4u);
            const size_t sc128 =
                FountainEncoder::required_const_emit_scratch_bytes(256u, 1408u, 128u);
            const size_t sc256 =
                FountainEncoder::required_const_emit_scratch_bytes(256u, 1408u, 256u);
            REQUIRE(sc1 > 0u && sc1 <= sc4 && sc4 <= sc128 && sc128 == sc256);
            REQUIRE(sc128 == FountainEncoder::required_emit_scratch_bytes(
                                 256u, 1408u, 128u, FountainCachePolicy::Minimal));
        }
        // Compact 1 GiB-block const scratch stays <= 20 MiB/thread (vs > 1 GiB Full!).
        const size_t c_1g = FountainEncoder::required_const_emit_scratch_bytes(16384u, 65536u, 1u);
        REQUIRE(c_1g > 0u && c_1g <= size_t{20u} * 1024u * 1024u);
    }

    ThreadPool pool4(4u);
    const ParallelForFn pf4 = pool4.parallel_for_fn();

    // Helper: create an exact-byte-capacity external Workspace (zero 64B reserve() rounding slack!).
    auto make_exact_ws = [](std::vector<uint8_t>& backing, size_t exact_cap) -> Workspace {
        backing.assign(exact_cap + kWorkspaceAlignment, uint8_t{0xCCu});
        const uintptr_t raw = reinterpret_cast<uintptr_t>(backing.data());
        const uintptr_t aligned =
            (raw + (kWorkspaceAlignment - 1u)) & ~(kWorkspaceAlignment - 1u);
        Workspace ws = Workspace::from_external(reinterpret_cast<void*>(aligned), exact_cap);
        REQUIRE(ws.capacity() == exact_cap);
        return ws;
    };

    // 20b. Bit-exact parity across Full/NoDfs/Minimal, edge K & odd/large S, all 3 tiers &
    //      0xFFFFFFFF horizon, using compact required_const_emit_scratch_bytes even on Full/NoDfs,
    //      verifying zero mutation of active_tier()/emitted_repairs()/scratch canary/warm caches.
    {
        struct ParityCase { uint32_t K; size_t S; };
        const ParityCase cases[] = {
            {1u, 1u},      {1u, 37u},     {2u, 3u},       {17u, 17u},
            {256u, 37u},   {256u, 1409u}, {1024u, 1409u}, {1024u, 65536u},
            {4096u, 1408u},
        };
        for (const auto& tc : cases) {
            const uint32_t K = tc.K;
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t log_t = FountainEncoder::domain_log2(K);
            const size_t S = tc.S;
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            const size_t L = quarter_plane_bytes(S);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);

            BlockFixture fx;
            fx.init(K, S, 0x20B00000ull ^ (uint64_t(K) << 12u) ^ S);

            // Reference mutable encoder (Full policy) for ground-truth bytes.
            Workspace ref_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace ref_sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            FountainEncoder ref_enc;
            REQUIRE(ref_enc.reset(K, S, ref_ws) == Status::Ok);
            REQUIRE(ref_enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            // Pick repair indices spanning Tier 1 (when reachable), Tier 2, Tier 3, and 0xFFFFFFFF!
            std::vector<uint32_t> test_ridxs;
            test_ridxs.push_back(0u);
            if (T < 256u) {
                test_ridxs.push_back(255u - T);       // last Tier-1 coord (255)
                test_ridxs.push_back(256u - T);       // first Tier-2 coord (256)
            }
            if (T < 65536u) {
                test_ridxs.push_back(65535u - T);     // last Tier-2 coord (65535)
                test_ridxs.push_back(65536u - T);     // first Tier-3 coord (65536)
            }
            test_ridxs.push_back(max_r - 1u);         // horizon coord 0xFFFFFFFF

            std::vector<std::vector<uint8_t>> ref_wire(test_ridxs.size());
            std::vector<std::array<std::vector<uint8_t>, 4>> ref_planes(test_ridxs.size());
            for (size_t i = 0u; i < test_ridxs.size(); ++i) {
                const uint32_t r = test_ridxs[i];
                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, r);
                ref_wire[i].assign(wl, uint8_t{0xA5u});
                size_t written = 0u;
                ref_sc.reset();
                REQUIRE(ref_enc.emit_repair(r, ref_wire[i].data(), ref_sc, &written) == Status::Ok);
                REQUIRE(written == wl);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    ref_planes[i][q].assign(L, uint8_t{0xA5u});
                }
                QuarterPlaneView pv{{ref_planes[i][0].data(), ref_planes[i][1].data(),
                                     ref_planes[i][2].data(), ref_planes[i][3].data()},
                                    L};
                ref_sc.reset();
                REQUIRE(ref_enc.emit_repair_planes(r, pv, ref_sc) == Status::Ok);
            }

            // Consecutive batch spanning Tier boundary (or starting near 65536).
            const uint32_t batch_cnt = (K <= 1024u) ? 40u : 20u;
            const uint32_t batch_start =
                (T <= 256u) ? (256u - T - std::min<uint32_t>(8u, 256u - T))
                            : ((T < 65536u) ? (65536u - T - 8u) : 5u);
            std::vector<uint8_t> ref_batch_buf(batch_cnt * wl_max, uint8_t{0xA5u});
            std::vector<uint8_t*> ref_batch_ptrs(batch_cnt);
            for (uint32_t i = 0u; i < batch_cnt; ++i) {
                ref_batch_ptrs[i] = ref_batch_buf.data() + i * wl_max;
            }
            ref_sc.reset();
            REQUIRE(ref_enc.emit_repair_batch(batch_start, batch_cnt, ref_batch_ptrs.data(),
                                              ref_sc) == Status::Ok);

            // Arbitrary set: unsorted + cross-tier + duplicates (+ >= 16 blocks for sparse eval).
            // B3D-P1-3: Build ground truth INDEPENDENTLY via per-index `ref_enc.emit_repair` (NOT
            // `ref_enc.emit_repair_set` which shares `emit_repair_set_impl_`) + GF32 oracle below!
            std::vector<uint32_t> set_ridxs;
            set_ridxs.reserve(28u);
            for (uint32_t b = 0u; b < 20u; ++b) {
                const uint32_t c = (uint32_t{65536u} + b * std::max<uint32_t>(T, 64u) +
                                    ((b * 13u) & (T - 1u)));
                if (c >= T) {
                    set_ridxs.push_back(c - T);
                }
            }
            for (uint32_t r : test_ridxs) {
                set_ridxs.push_back(r);
            }
            set_ridxs.push_back(test_ridxs.front());  // duplicate!
            set_ridxs.push_back(test_ridxs.back());   // duplicate at horizon!
            const uint32_t set_cnt = static_cast<uint32_t>(set_ridxs.size());
            std::vector<uint8_t> ref_set_buf(set_cnt * wl_max, uint8_t{0xA5u});
            std::vector<uint8_t*> ref_set_ptrs(set_cnt);
            for (uint32_t i = 0u; i < set_cnt; ++i) {
                ref_set_ptrs[i] = ref_set_buf.data() + i * wl_max;
                size_t wlen_chk = 0u;
                ref_sc.reset();
                REQUIRE(ref_enc.emit_repair(set_ridxs[i], ref_set_ptrs[i], ref_sc, &wlen_chk) ==
                        Status::Ok);
                REQUIRE(wlen_chk ==
                        FountainEncoder::repair_wire_bytes_for_index(S, K, set_ridxs[i]));
            }

            // B3D-P1-3: Horizon-ending batch reference (final packet lands at coord 0xFFFFFFFF!).
            const uint32_t h_cnt = (K == 1u) ? 4u : 12u;
            const uint32_t h_start = max_r - h_cnt;
            std::vector<uint8_t> ref_h_buf(h_cnt * wl_max, uint8_t{0xA5u});
            std::vector<uint8_t*> ref_h_ptrs(h_cnt);
            for (uint32_t i = 0u; i < h_cnt; ++i) {
                ref_h_ptrs[i] = ref_h_buf.data() + i * wl_max;
                ref_sc.reset();
                REQUIRE(ref_enc.emit_repair(h_start + i, ref_h_ptrs[i], ref_sc) == Status::Ok);
            }

            // Verify EVERY cache policy (Full, NoDfs, Minimal) with ONLY compact const scratch!
            for (FountainCachePolicy pol :
                 {FountainCachePolicy::Full, FountainCachePolicy::NoDfs,
                  FountainCachePolicy::Minimal}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

                const FountainEncoder& cenc = std::as_const(enc);
                const Tier init_tier = cenc.active_tier();
                REQUIRE(init_tier == cenc.base_tier());
                REQUIRE(cenc.emitted_repairs() == 0u);

                // Compact const scratch + 128 B canary below entry mark (must stay untouched!).
                const size_t c_sc_bytes =
                    FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u);
                const size_t canary_len = 128u;
                Workspace c_sc(canary_len + c_sc_bytes);
                uint8_t* const canary = static_cast<uint8_t*>(c_sc.alloc_bytes(canary_len, 16u));
                REQUIRE(canary != nullptr);
                std::memset(canary, 0x5A, canary_len);
                const size_t entry_mark = c_sc.used();

                auto check_canary_and_immutability = [&]() {
                    REQUIRE(c_sc.used() == entry_mark);
                    for (size_t b = 0u; b < canary_len; ++b) {
                        REQUIRE(canary[b] == uint8_t{0x5Au});
                    }
                    REQUIRE(cenc.active_tier() == init_tier);
                    REQUIRE(cenc.emitted_repairs() == 0u);
                };

                // 1. const emit_repair (raw + ByteSpan) & emit_repair_planes across all tiers!
                ScopedEncDiag diag;
                for (size_t i = 0u; i < test_ridxs.size(); ++i) {
                    const uint32_t r = test_ridxs[i];
                    const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, r);
                    std::vector<uint8_t> out(wl + 7u, uint8_t{0xC3u});
                    size_t written = 0xDEADu;
                    REQUIRE(cenc.emit_repair(r, out.data(), c_sc, &written) == Status::Ok);
                    REQUIRE(written == wl);
                    REQUIRE(std::memcmp(out.data(), ref_wire[i].data(), wl) == 0);
                    for (size_t t = wl; t < out.size(); ++t) {
                        REQUIRE(out[t] == uint8_t{0xC3u});
                    }
                    check_canary_and_immutability();

                    std::fill(out.begin(), out.end(), uint8_t{0x3Cu});
                    written = 0xBEEFu;
                    REQUIRE(cenc.emit_repair(r, ByteSpan{out.data(), wl}, c_sc, &written) ==
                            Status::Ok);
                    REQUIRE(written == wl);
                    REQUIRE(std::memcmp(out.data(), ref_wire[i].data(), wl) == 0);
                    for (size_t t = wl; t < out.size(); ++t) {
                        REQUIRE(out[t] == uint8_t{0x3Cu});
                    }
                    check_canary_and_immutability();

                    std::array<std::vector<uint8_t>, 4> pl_out;
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        pl_out[q].assign(L + 5u, uint8_t{0xE7u});
                    }
                    QuarterPlaneView pv{
                        {pl_out[0].data(), pl_out[1].data(), pl_out[2].data(), pl_out[3].data()},
                        L};
                    REQUIRE(cenc.emit_repair_planes(r, pv, c_sc) == Status::Ok);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        REQUIRE(std::memcmp(pl_out[q].data(), ref_planes[i][q].data(), L) == 0);
                        for (size_t t = L; t < pl_out[q].size(); ++t) {
                            REQUIRE(pl_out[q][t] == uint8_t{0xE7u});
                        }
                    }
                    check_canary_and_immutability();
                }

                // On Full encoder with large S (w_tile < row_stride), prove tiled path engaged!
                if (pol == FountainCachePolicy::Full && K >= 256u && S >= 1408u) {
                    REQUIRE_ENC_DIAG(serval::detail::fountain_enc_diag_get(kEncDiagMinimalTiled) >=
                                     1u);
                }

                // 2. const emit_repair_batch (1T with compact scratch + half-scratch allow_full=false).
                std::vector<uint8_t> cb_buf(batch_cnt * wl_max, uint8_t{0xA5u});
                std::vector<uint8_t*> cb_ptrs(batch_cnt);
                for (uint32_t i = 0u; i < batch_cnt; ++i) {
                    cb_ptrs[i] = cb_buf.data() + i * wl_max;
                }
                REQUIRE(cenc.emit_repair_batch(batch_start, batch_cnt, cb_ptrs.data(), c_sc) ==
                        Status::Ok);
                for (uint32_t i = 0u; i < batch_cnt; ++i) {
                    const size_t wl =
                        FountainEncoder::repair_wire_bytes_for_index(S, K, batch_start + i);
                    REQUIRE(std::memcmp(cb_ptrs[i], ref_batch_ptrs[i], wl) == 0);
                    // B3D-P1-3: Odd-S Tier-8 trailing slot bytes [wl, wl_max) MUST stay untouched!
                    for (size_t t = wl; t < wl_max; ++t) {
                        REQUIRE(cb_ptrs[i][t] == uint8_t{0xA5u});
                    }
                }
                check_canary_and_immutability();

                // B3D-P1-3: Horizon-ending const emit_repair_batch landing on coord 0xFFFFFFFF!
                {
                    std::vector<uint8_t> hb_buf(h_cnt * wl_max, uint8_t{0xD2u});
                    std::vector<uint8_t*> hb_ptrs(h_cnt);
                    for (uint32_t i = 0u; i < h_cnt; ++i) hb_ptrs[i] = hb_buf.data() + i * wl_max;
                    REQUIRE(cenc.emit_repair_batch(h_start, h_cnt, hb_ptrs.data(), c_sc) ==
                            Status::Ok);
                    for (uint32_t i = 0u; i < h_cnt; ++i) {
                        const size_t wl =
                            FountainEncoder::repair_wire_bytes_for_index(S, K, h_start + i);
                        REQUIRE(std::memcmp(hb_ptrs[i], ref_h_ptrs[i], wl) == 0);
                    }
                    check_canary_and_immutability();
                }

                if (T >= 2u) {
                    // Half-block scratch exercises allow_full_block == false cleanly!
                    const size_t half_sc_bytes = (c_sc_bytes / 2u) + kWorkspaceAlignment * 4u;
                    Workspace half_sc(half_sc_bytes);
                    std::fill(cb_buf.begin(), cb_buf.end(), uint8_t{0x5Au});
                    REQUIRE(cenc.emit_repair_batch(batch_start, batch_cnt, cb_ptrs.data(),
                                                   half_sc) == Status::Ok);
                    REQUIRE(half_sc.used() == 0u);
                    for (uint32_t i = 0u; i < batch_cnt; ++i) {
                        const size_t wl =
                            FountainEncoder::repair_wire_bytes_for_index(S, K, batch_start + i);
                        REQUIRE(std::memcmp(cb_ptrs[i], ref_batch_ptrs[i], wl) == 0);
                        for (size_t t = wl; t < wl_max; ++t) {
                            REQUIRE(cb_ptrs[i][t] == uint8_t{0x5Au});
                        }
                    }
                    REQUIRE(cenc.active_tier() == init_tier);
                    REQUIRE(cenc.emitted_repairs() == 0u);
                }

                // 3. const emit_repair_batch with 4T ThreadPool + B3D-P1-2 exact-remaining
                //    unaligned-entry sufficiency (pfx = 63 B for 1T, pfx = 13 B for 4T on Full/NoDfs)!
                const size_t c_sc_mt_bytes =
                    FountainEncoder::required_const_emit_scratch_bytes(K, S, 4u);
                const size_t unal_mt_pfx = 13u;
                std::vector<uint8_t> mt_backing;
                Workspace c_sc_mt = make_exact_ws(mt_backing, unal_mt_pfx + c_sc_mt_bytes);
                uint8_t* const mt_canary =
                    static_cast<uint8_t*>(c_sc_mt.alloc_bytes(unal_mt_pfx, 1u));
                REQUIRE(mt_canary != nullptr);
                std::memset(mt_canary, 0x5A, unal_mt_pfx);
                REQUIRE(c_sc_mt.used() == unal_mt_pfx);
                REQUIRE(c_sc_mt.remaining() == c_sc_mt_bytes);
                std::fill(cb_buf.begin(), cb_buf.end(), uint8_t{0x99u});
                REQUIRE(cenc.emit_repair_batch(batch_start, batch_cnt, cb_ptrs.data(), c_sc_mt,
                                               pf4) == Status::Ok);
                REQUIRE(c_sc_mt.used() == unal_mt_pfx);
                for (size_t b = 0u; b < unal_mt_pfx; ++b) {
                    REQUIRE(mt_canary[b] == uint8_t{0x5Au});
                }
                for (uint32_t i = 0u; i < batch_cnt; ++i) {
                    const size_t wl =
                        FountainEncoder::repair_wire_bytes_for_index(S, K, batch_start + i);
                    REQUIRE(std::memcmp(cb_ptrs[i], ref_batch_ptrs[i], wl) == 0);
                    for (size_t t = wl; t < wl_max; ++t) {
                        REQUIRE(cb_ptrs[i][t] == uint8_t{0x99u});
                    }
                }
                REQUIRE(cenc.active_tier() == init_tier);
                REQUIRE(cenc.emitted_repairs() == 0u);

                // B3D-P1-2: Exact-remaining worst-case unaligned entry (pfx = 63 B -> remaining ==
                // required_const_emit_scratch_bytes(K, S, 1u) with ZERO extra slack!) across
                // emit_repair, emit_repair_planes, and emit_repair_batch on Full & NoDfs!
                if (pol != FountainCachePolicy::Minimal) {
                    constexpr size_t kUnalPfx = 63u;
                    std::vector<uint8_t> unal_backing;
                    Workspace unal_sc = make_exact_ws(unal_backing, kUnalPfx + c_sc_bytes);
                    uint8_t* const u_can =
                        static_cast<uint8_t*>(unal_sc.alloc_bytes(kUnalPfx, 1u));
                    REQUIRE(u_can != nullptr);
                    std::memset(u_can, 0x5A, kUnalPfx);
                    REQUIRE(unal_sc.used() == kUnalPfx);
                    REQUIRE(unal_sc.remaining() == c_sc_bytes);

                    const uint32_t ur = test_ridxs.back();
                    const size_t uwl = FountainEncoder::repair_wire_bytes_for_index(S, K, ur);
                    std::vector<uint8_t> uout(uwl, uint8_t{0xA5u});
                    REQUIRE(cenc.emit_repair(ur, uout.data(), unal_sc) == Status::Ok);
                    REQUIRE(unal_sc.used() == kUnalPfx);
                    REQUIRE(std::memcmp(uout.data(), ref_wire.back().data(), uwl) == 0);

                    std::array<std::vector<uint8_t>, 4> upl;
                    for (uint32_t q = 0u; q < 4u; ++q) upl[q].assign(L, uint8_t{0xA5u});
                    QuarterPlaneView upv{
                        {upl[0].data(), upl[1].data(), upl[2].data(), upl[3].data()}, L};
                    REQUIRE(cenc.emit_repair_planes(ur, upv, unal_sc) == Status::Ok);
                    REQUIRE(unal_sc.used() == kUnalPfx);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        REQUIRE(std::memcmp(upl[q].data(), ref_planes.back()[q].data(), L) == 0);
                    }

                    std::fill(cb_buf.begin(), cb_buf.end(), uint8_t{0x77u});
                    REQUIRE(cenc.emit_repair_batch(batch_start, batch_cnt, cb_ptrs.data(),
                                                   unal_sc) == Status::Ok);
                    REQUIRE(unal_sc.used() == kUnalPfx);
                    for (size_t b = 0u; b < kUnalPfx; ++b) {
                        REQUIRE(u_can[b] == uint8_t{0x5Au});
                    }
                    for (uint32_t i = 0u; i < batch_cnt; ++i) {
                        const size_t wl =
                            FountainEncoder::repair_wire_bytes_for_index(S, K, batch_start + i);
                        REQUIRE(std::memcmp(cb_ptrs[i], ref_batch_ptrs[i], wl) == 0);
                        for (size_t t = wl; t < wl_max; ++t) {
                            REQUIRE(cb_ptrs[i][t] == uint8_t{0x77u});
                        }
                    }
                }

                // 4. const emit_repair_set (1T & 4T) verified against independent per-index ref!
                Workspace c_set_sc(
                    canary_len +
                    FountainEncoder::required_emit_set_scratch_bytes(K, S, set_cnt, 4u));
                uint8_t* const set_canary =
                    static_cast<uint8_t*>(c_set_sc.alloc_bytes(canary_len, 16u));
                REQUIRE(set_canary != nullptr);
                std::memset(set_canary, 0x6B, canary_len);
                const size_t set_entry = c_set_sc.used();

                std::vector<uint8_t> cs_buf(set_cnt * wl_max, uint8_t{0xA5u});
                std::vector<uint8_t*> cs_ptrs(set_cnt);
                for (uint32_t i = 0u; i < set_cnt; ++i) {
                    cs_ptrs[i] = cs_buf.data() + i * wl_max;
                }
                REQUIRE(cenc.emit_repair_set(set_ridxs.data(), set_cnt, cs_ptrs.data(), c_set_sc,
                                             pf4) == Status::Ok);
                REQUIRE(c_set_sc.used() == set_entry);
                for (size_t b = 0u; b < canary_len; ++b) {
                    REQUIRE(set_canary[b] == uint8_t{0x6Bu});
                }
                for (uint32_t i = 0u; i < set_cnt; ++i) {
                    const size_t wl =
                        FountainEncoder::repair_wire_bytes_for_index(S, K, set_ridxs[i]);
                    REQUIRE(std::memcmp(cs_ptrs[i], ref_set_ptrs[i], wl) == 0);
                    // B3D-P1-3: Odd-S Tier-8 trailing slot bytes [wl, wl_max) MUST stay 0xA5!
                    for (size_t t = wl; t < wl_max; ++t) {
                        REQUIRE(cs_ptrs[i][t] == uint8_t{0xA5u});
                    }
                }
                REQUIRE(cenc.active_tier() == init_tier);
                REQUIRE(cenc.emitted_repairs() == 0u);

                // 5. Direct scalar GF(2^32) oracle cross-check on horizon 0xFFFFFFFF & set outputs!
                if (K <= 1024u && S <= 1409u) {
                    std::vector<uint8_t> oracle(wl_max, uint8_t{0u});
                    for (uint32_t idx_chk : {uint32_t{0u}, set_cnt - 2u, set_cnt - 1u}) {
                        const uint32_t r = set_ridxs[idx_chk];
                        const uint32_t coord = T + r;
                        const size_t wl = FountainEncoder::repair_wire_bytes_for_index(S, K, r);
                        eval_poly_direct_gf32_oracle(cenc.polynomial_planes(), K, T, log_t, S,
                                                     coord, oracle.data());
                        REQUIRE(std::memcmp(cs_ptrs[idx_chk], oracle.data(), wl) == 0);
                    }
                }
            }
        }

        // 20b-resume: Warm Full encoder DFS cache -> run interleaved const emits on different
        //             epochs -> verify active_tier()/emitted_repairs() unchanged -> resume
        //             non-const DFS hit with 0-byte scratch!
        {
            const uint32_t K = 1024u, T = 1024u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x20B2E500ull);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace full_sc(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full));
            Workspace const_sc(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            // Warm Epoch 2 DFS leaf 0 (coords 131072..131327) via non-const batch.
            const uint32_t ep2_r0 = (uint32_t{2u} << 16u) - T;
            std::vector<uint8_t> warm_buf(64u * wl, uint8_t{0u});
            std::vector<uint8_t*> warm_ptrs(64u);
            for (uint32_t i = 0u; i < 64u; ++i) warm_ptrs[i] = warm_buf.data() + i * wl;
            REQUIRE(enc.emit_repair_batch(ep2_r0, 64u, warm_ptrs.data(), full_sc) == Status::Ok);
            const Tier snap_tier = enc.active_tier();
            const uint64_t snap_emitted = enc.emitted_repairs();
            REQUIRE(snap_tier == Tier::Tier32);
            REQUIRE(snap_emitted == 64u);

            // Run ALL const emit methods on completely different epochs (Epoch 0, Epoch 5, horizon)
            // — NEVER touching Epoch 2 with const emits before the zero-scratch mutable check!
            const FountainEncoder& cenc = std::as_const(enc);
            const size_t L_res = quarter_plane_bytes(S);
            std::vector<uint8_t> cbuf(wl, uint8_t{0xA5u});
            REQUIRE(cenc.emit_repair(0u, cbuf.data(), const_sc) == Status::Ok);
            REQUIRE(cenc.emit_repair((uint32_t{5u} << 16u) - T + 77u, cbuf.data(), const_sc) ==
                    Status::Ok);
            REQUIRE(cenc.emit_repair(FountainEncoder::max_repair_count(K) - 1u, cbuf.data(),
                                     const_sc) == Status::Ok);
            std::array<std::vector<uint8_t>, 4> cpl;
            for (uint32_t q = 0u; q < 4u; ++q) cpl[q].assign(L_res, uint8_t{0u});
            QuarterPlaneView cpv{{cpl[0].data(), cpl[1].data(), cpl[2].data(), cpl[3].data()},
                                 L_res};
            REQUIRE(cenc.emit_repair_planes((uint32_t{4u} << 16u) - T + 5u, cpv, const_sc) ==
                    Status::Ok);
            std::vector<uint8_t> cbbuf(8u * wl, uint8_t{0u});
            std::vector<uint8_t*> cbptrs(8u);
            for (uint32_t i = 0u; i < 8u; ++i) cbptrs[i] = cbbuf.data() + i * wl;
            REQUIRE(cenc.emit_repair_batch((uint32_t{6u} << 16u) - T, 8u, cbptrs.data(),
                                           const_sc) == Status::Ok);
            const uint32_t cset_ids[4] = {0u, (uint32_t{3u} << 16u) - T + 1u,
                                          (uint32_t{7u} << 16u) - T + 9u,
                                          FountainEncoder::max_repair_count(K) - 1u};
            Workspace const_set_sc(
                FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u, 1u));
            REQUIRE(cenc.emit_repair_set(cset_ids, 4u, cbptrs.data(), const_set_sc) == Status::Ok);
            REQUIRE(enc.active_tier() == snap_tier);
            REQUIRE(enc.emitted_repairs() == snap_emitted);

            // B3D-P0-1: Mutable zero-scratch emit on Epoch 2 leaf 0 MUST be the VERY FIRST return
            // to Epoch 2, compared directly against saved `warm_ptrs[17]` (zero chance of masking
            // DFS eviction)!
            Workspace zero_sc;
            std::vector<uint8_t> hit_buf(wl, uint8_t{0xCCu});
            REQUIRE(enc.emit_repair(ep2_r0 + 17u, hit_buf.data(), zero_sc) == Status::Ok);
            REQUIRE(std::memcmp(hit_buf.data(), warm_ptrs[17], wl) == 0);
            REQUIRE(enc.emitted_repairs() == snap_emitted + 1u);
        }
    }

    // 20c. Error precedence, K==1 zero-scratch, CPP-P1-1 empty-set bookkeeping & mixed-tier
    //      emit_repair_set atomic preflight (Astra #1221 P2-5 / #1241 exact witness).
    {
        // Uninitialized & unfinalized checks across ALL 5 const methods + non-const empty set.
        FountainEncoder uninit;
        const FountainEncoder& cuninit = std::as_const(uninit);
        Workspace sc(4096u);
        uint8_t buf[64];
        std::memset(buf, 0xA5, sizeof(buf));
        size_t out_b = 0xDEADu;
        uint8_t* ptrs[1] = {buf};
        uint32_t r0 = 0u;
        QuarterPlaneView pv{{buf, buf + 16u, buf + 32u, buf + 48u}, 16u};

        REQUIRE(cuninit.emit_repair(0u, buf, sc, &out_b) == Status::InvalidArgument);
        REQUIRE(cuninit.emit_repair(0u, ByteSpan{buf, sizeof(buf)}, sc, &out_b) ==
                Status::InvalidArgument);
        REQUIRE(cuninit.emit_repair_planes(0u, pv, sc) == Status::InvalidArgument);
        REQUIRE(cuninit.emit_repair_batch(0u, 0u, nullptr, sc) == Status::InvalidArgument);
        REQUIRE(cuninit.emit_repair_set(nullptr, 0u, nullptr, sc) == Status::InvalidArgument);
        REQUIRE(uninit.emit_repair_set(nullptr, 0u, nullptr, sc) == Status::InvalidArgument);
        REQUIRE(out_b == 0xDEADu);
        for (uint8_t v : buf) REQUIRE(v == uint8_t{0xA5u});

        // Unfinalized streaming encoder rejects all const emits & count == 0.
        Workspace ws16(FountainEncoder::required_workspace_bytes(16u, 37u));
        FountainEncoder enc16;
        REQUIRE(enc16.reset(16u, 37u, ws16) == Status::Ok);
        const FountainEncoder& cenc16 = std::as_const(enc16);
        REQUIRE(cenc16.emit_repair(0u, buf, sc, &out_b) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair(0u, ByteSpan{buf, sizeof(buf)}, sc, &out_b) ==
                Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_planes(0u, pv, sc) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_batch(0u, 0u, nullptr, sc) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_set(nullptr, 0u, nullptr, sc) == Status::InvalidArgument);
        REQUIRE(enc16.emit_repair_set(nullptr, 0u, nullptr, sc) == Status::InvalidArgument);

        // Finalize enc16 (K=16, odd S=37, base_tier=Tier8).
        BlockFixture fx16;
        fx16.init(16u, 37u, 0x20C16000ull);
        REQUIRE(enc16.encode_block(fx16.src_ptrs.data()) == Status::Ok);

        // CPP-P1-1: empty-set calls return Ok without mutating active_tier_ or emitted_repairs_.
        REQUIRE(cenc16.emit_repair_batch(0u, 0u, nullptr, sc) == Status::Ok);
        REQUIRE(cenc16.emit_repair_set(nullptr, 0u, nullptr, sc) == Status::Ok);
        REQUIRE(enc16.emit_repair_set(nullptr, 0u, nullptr, sc) == Status::Ok);
        REQUIRE(enc16.active_tier() == Tier::Tier8);
        REQUIRE(enc16.emitted_repairs() == 0u);

        // Validation precedence on const overloads (out & out_bytes untouched on every error!).
        const uint32_t max_r16 = FountainEncoder::max_repair_count(16u);
        REQUIRE(cenc16.emit_repair(0u, static_cast<uint8_t*>(nullptr), sc, &out_b) ==
                Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair(max_r16, buf, sc, &out_b) == Status::CapacityExceeded);
        // ByteSpan odd-S Tier 1 -> Tier 2 buffer shortfall (S=37 vs align_up(37,4)=40 at coord 256).
        REQUIRE(cenc16.emit_repair(256u - 16u, ByteSpan{buf, 37u}, sc, &out_b) ==
                Status::InvalidSize);
        REQUIRE(cenc16.emit_repair(max_r16, ByteSpan{buf, 1u}, sc, &out_b) ==
                Status::CapacityExceeded);
        // QuarterPlaneView errors.
        QuarterPlaneView pv_small{{buf, buf, buf, buf}, quarter_plane_bytes(37u) - 1u};
        QuarterPlaneView pv_null{{buf, nullptr, buf, buf}, quarter_plane_bytes(37u)};
        REQUIRE(cenc16.emit_repair_planes(0u, pv_small, sc) == Status::InvalidSize);
        REQUIRE(cenc16.emit_repair_planes(0u, pv_null, sc) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_planes(max_r16, pv, sc) == Status::CapacityExceeded);
        // Batch / set errors (B3D-P1-5: properly sized 2-element ptrs2 + multi-output rollback!).
        uint8_t buf2[64];
        std::memset(buf2, 0xA5, sizeof(buf2));
        uint8_t* ptrs2[2] = {buf, buf2};
        uint8_t* null_ptrs[1] = {nullptr};
        REQUIRE(cenc16.emit_repair_batch(0u, 1u, nullptr, sc) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_batch(0u, 1u, null_ptrs, sc) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_batch(max_r16 - 1u, 2u, ptrs2, sc) == Status::CapacityExceeded);
        REQUIRE(cenc16.emit_repair_set(nullptr, 1u, ptrs, sc) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_set(&r0, 1u, nullptr, sc) == Status::InvalidArgument);
        REQUIRE(cenc16.emit_repair_set(&r0, 1u, null_ptrs, sc) == Status::InvalidArgument);
        const uint32_t bad_r = max_r16;
        REQUIRE(cenc16.emit_repair_set(&bad_r, 1u, ptrs, sc) == Status::CapacityExceeded);
        // Tiny scratch (with 16 B 0x5A prefix canary) -> WorkspaceTooSmall, leaving ALL outputs
        // (including multi-output batch ptrs2[0..1]), out_bytes, tiny_sc.used(), prefix canary,
        // active_tier(), and emitted_repairs() 100% untouched!
        Workspace tiny_sc(80u);
        uint8_t* const tiny_can = static_cast<uint8_t*>(tiny_sc.alloc_bytes(16u, 16u));
        REQUIRE(tiny_can != nullptr);
        std::memset(tiny_can, 0x5A, 16u);
        const size_t tiny_mark = tiny_sc.used();
        REQUIRE(cenc16.emit_repair(0u, buf, tiny_sc, &out_b) == Status::WorkspaceTooSmall);
        REQUIRE(cenc16.emit_repair_planes(0u, pv, tiny_sc) == Status::WorkspaceTooSmall);
        REQUIRE(cenc16.emit_repair_batch(0u, 2u, ptrs2, tiny_sc) == Status::WorkspaceTooSmall);
        REQUIRE(cenc16.emit_repair_set(&r0, 1u, ptrs, tiny_sc) == Status::WorkspaceTooSmall);
        REQUIRE(tiny_sc.used() == tiny_mark);
        for (size_t b = 0u; b < 16u; ++b) REQUIRE(tiny_can[b] == uint8_t{0x5Au});
        REQUIRE(out_b == 0xDEADu);
        for (uint8_t v : buf) REQUIRE(v == uint8_t{0xA5u});
        for (uint8_t v : buf2) REQUIRE(v == uint8_t{0xA5u});
        REQUIRE(enc16.active_tier() == Tier::Tier8);
        REQUIRE(enc16.emitted_repairs() == 0u);

        // K == 1: 0-byte scratch works on ALL 5 const methods (incl. emit_repair_planes!) AND
        // CPP-P1-1 non-const K==1 Tier-3 + non-default empty-set bookkeeping!
        BlockFixture fx1;
        fx1.init(1u, 17u, 0x20C01000ull);
        Workspace ws1(FountainEncoder::required_workspace_bytes(1u, 17u));
        FountainEncoder enc1;
        REQUIRE(enc1.reset(1u, 17u, ws1) == Status::Ok);
        REQUIRE(enc1.encode_block(fx1.src_ptrs.data()) == Status::Ok);
        const FountainEncoder& cenc1 = std::as_const(enc1);
        Workspace empty_sc;
        uint8_t out1[20];
        uint8_t* p1[1] = {out1};
        const uint32_t r1_t3 = 65536u;
        size_t w1 = 0u;
        REQUIRE(cenc1.emit_repair(r1_t3, out1, empty_sc, &w1) == Status::Ok);
        REQUIRE(w1 == 20u);
        REQUIRE(cenc1.emit_repair(FountainEncoder::max_repair_count(1u) - 1u,
                                  ByteSpan{out1, 20u}, empty_sc, &w1) == Status::Ok);
        REQUIRE(cenc1.emit_repair(FountainEncoder::max_repair_count(1u), out1, empty_sc) ==
                Status::CapacityExceeded);
        // B3D-P1-4: K == 1 zero-scratch emit_repair_planes!
        {
            const size_t L1 = quarter_plane_bytes(17u);
            std::array<std::vector<uint8_t>, 4> pl1;
            for (uint32_t q = 0u; q < 4u; ++q) pl1[q].assign(L1, uint8_t{0xA5u});
            QuarterPlaneView pv1{
                {pl1[0].data(), pl1[1].data(), pl1[2].data(), pl1[3].data()}, L1};
            REQUIRE(cenc1.emit_repair_planes(0u, pv1, empty_sc) == Status::Ok);
            const ConstQuarterPlaneView poly1 = cenc1.polynomial_planes();
            for (uint32_t q = 0u; q < 4u; ++q) {
                REQUIRE(std::memcmp(pl1[q].data(), poly1.plane[q], L1) == 0);
            }
        }
        REQUIRE(cenc1.emit_repair_batch(r1_t3, 1u, p1, empty_sc) == Status::Ok);
        REQUIRE(cenc1.emit_repair_set(&r1_t3, 1u, p1, empty_sc) == Status::Ok);
        REQUIRE(enc1.active_tier() == Tier::Tier8);
        REQUIRE(enc1.emitted_repairs() == 0u);
        // Non-const K == 1 emit_repair_set MUST commit req_tier (Tier32) and emitted_repairs (1)!
        REQUIRE(enc1.emit_repair_set(&r1_t3, 1u, p1, empty_sc) == Status::Ok);
        REQUIRE(enc1.active_tier() == Tier::Tier32);
        REQUIRE(enc1.emitted_repairs() == 1u);
        // B3D-P1-4: Non-default CPP-P1-1 empty-set check while active_tier()==Tier32 & emitted==1!
        REQUIRE(enc1.emit_repair_set(nullptr, 0u, nullptr, empty_sc) == Status::Ok);
        REQUIRE(enc1.active_tier() == Tier::Tier32);
        REQUIRE(enc1.emitted_repairs() == 1u);

        // Mixed-tier emit_repair_set atomic preflight (Astra #1221 P2-5 / #1241 exact witness):
        // K = 32, S = 4: 1 Tier-8 target (coord 32 -> r = 0) + 32 Tier-32 singletons
        // (coords 65536 + 32*i -> r = 65504 + 32*i).
        // Metadata fits in ~1.6 KiB; Tier-8 T/2 fallback needs 16*64*1 = 1024 B; Tier-32 T/2
        // fallback needs 16*64*4 = 4096 B. With aligned remaining in [1024, 4096), emit_repair_set
        // MUST fail atomically with WorkspaceTooSmall leaving ALL 33 outputs (incl. Tier-8!)
        // untouched 0xA5, and MUST succeed once aligned remaining reaches 4096 B!
        {
            const uint32_t Km = 32u, Tm = 32u;
            const size_t Sm = 4u;
            BlockFixture fxm;
            fxm.init(Km, Sm, 0x20C32000ull);
            Workspace wsm(FountainEncoder::required_workspace_bytes(Km, Sm));
            FountainEncoder encm;
            REQUIRE(encm.reset(Km, Sm, wsm) == Status::Ok);
            REQUIRE(encm.encode_block(fxm.src_ptrs.data()) == Status::Ok);

            std::vector<uint32_t> rmix;
            rmix.push_back(0u);  // coord 32 (Tier 8)
            for (uint32_t i = 0u; i < 32u; ++i) {
                rmix.push_back((65536u + i * Tm) - Tm);  // 32 distinct Tier-32 blocks!
            }
            const uint32_t nmix = static_cast<uint32_t>(rmix.size());

            // Reference outputs with full scratch.
            Workspace ref_mix_sc(FountainEncoder::required_emit_set_scratch_bytes(Km, Sm, nmix, 1u));
            std::vector<uint8_t> ref_mix(nmix * Sm, uint8_t{0u});
            std::vector<uint8_t*> ref_mix_ptrs(nmix);
            for (uint32_t i = 0u; i < nmix; ++i) ref_mix_ptrs[i] = ref_mix.data() + i * Sm;
            REQUIRE(std::as_const(encm).emit_repair_set(rmix.data(), nmix, ref_mix_ptrs.data(),
                                                        ref_mix_sc) == Status::Ok);

            // Compute exact metadata footprint of emit_repair_set's 5 64B-aligned alloc<T>(nmix)
            // calls (EmitSetReqItem=12B, 3x uint32_t=4B, EmitSetBlockGroup=20B).
            const size_t meta_aligned =
                align_up(nmix * size_t{12u}, kWorkspaceAlignment) +
                align_up(nmix * size_t{4u}, kWorkspaceAlignment) * 3u +
                align_up(nmix * size_t{20u}, kWorkspaceAlignment);
            // Supply metadata + 3072 B (>= 3x Tier-8's 1024 B, strictly < 4096 B Tier-32 need!).
            const size_t under_bytes = meta_aligned + 3072u;
            // Exact to-the-byte Tier-32 T/2 low-scratch boundary (meta_aligned + 4096 B)!
            const size_t exact_bytes = meta_aligned + 4096u;

            std::vector<uint8_t> out_mix(nmix * Sm, uint8_t{0xA5u});
            std::vector<uint8_t*> out_mix_ptrs(nmix);
            for (uint32_t i = 0u; i < nmix; ++i) out_mix_ptrs[i] = out_mix.data() + i * Sm;

            for (bool use_const : {true, false}) {
                // B3D-P1-4: Test BOTH under_bytes (3072 B) AND exact -1 B boundary (4095 B =
                // min_half_overall - 1) at BOTH aligned offset 0 AND unaligned offset 13 B using
                // exact-byte external Workspace (zero 64B reserve() rounding slack!).
                std::vector<uint8_t> mix_backing;
                for (size_t fail_cap : {under_bytes, exact_bytes - size_t{1u}}) {
                    for (size_t pre_off : {size_t{0u}, size_t{13u}}) {
                        const size_t pad =
                            (pre_off == 0u) ? size_t{0u} : align_up(pre_off, kWorkspaceAlignment);
                        Workspace under_sc = make_exact_ws(mix_backing, fail_cap + pad);
                        uint8_t* pfx_can = nullptr;
                        if (pre_off > 0u) {
                            pfx_can = static_cast<uint8_t*>(under_sc.alloc_bytes(pre_off, 1u));
                            REQUIRE(pfx_can != nullptr);
                            std::memset(pfx_can, 0x5A, pre_off);
                        }
                        const size_t emark = under_sc.used();
                        std::fill(out_mix.begin(), out_mix.end(), uint8_t{0xA5u});
                        const Status st_under =
                            use_const
                                ? std::as_const(encm).emit_repair_set(
                                      rmix.data(), nmix, out_mix_ptrs.data(), under_sc)
                                : encm.emit_repair_set(rmix.data(), nmix, out_mix_ptrs.data(),
                                                       under_sc);
                        REQUIRE(st_under == Status::WorkspaceTooSmall);
                        REQUIRE(under_sc.used() == emark);
                        for (size_t b = 0u; b < pre_off; ++b) {
                            REQUIRE(pfx_can[b] == uint8_t{0x5Au});
                        }
                        // EVERY output byte (including Tier-8 index 0!) MUST remain untouched 0xA5!
                        for (uint8_t v : out_mix) {
                            REQUIRE(v == uint8_t{0xA5u});
                        }
                        REQUIRE(encm.active_tier() == Tier::Tier8);
                        REQUIRE(encm.emitted_repairs() == 0u);
                    }
                }

                // Exact-boundary low-scratch fit (4096 B) at both aligned (0) & unaligned (13) offsets!
                for (size_t pre_off : {size_t{0u}, size_t{13u}}) {
                    const size_t pad =
                        (pre_off == 0u) ? size_t{0u} : align_up(pre_off, kWorkspaceAlignment);
                    Workspace ok_sc = make_exact_ws(mix_backing, exact_bytes + pad);
                    uint8_t* pfx_can = nullptr;
                    if (pre_off > 0u) {
                        pfx_can = static_cast<uint8_t*>(ok_sc.alloc_bytes(pre_off, 1u));
                        REQUIRE(pfx_can != nullptr);
                        std::memset(pfx_can, 0x5A, pre_off);
                    }
                    const size_t emark = ok_sc.used();
                    std::fill(out_mix.begin(), out_mix.end(), uint8_t{0x5Au});
                    const Status st_ok =
                        use_const
                            ? std::as_const(encm).emit_repair_set(rmix.data(), nmix,
                                                                  out_mix_ptrs.data(), ok_sc)
                            : encm.emit_repair_set(rmix.data(), nmix, out_mix_ptrs.data(), ok_sc);
                    REQUIRE(st_ok == Status::Ok);
                    REQUIRE(ok_sc.used() == emark);
                    for (size_t b = 0u; b < pre_off; ++b) {
                        REQUIRE(pfx_can[b] == uint8_t{0x5Au});
                    }
                    REQUIRE(std::memcmp(out_mix.data(), ref_mix.data(), nmix * Sm) == 0);
                }
                if (use_const) {
                    REQUIRE(encm.active_tier() == Tier::Tier8);
                    REQUIRE(encm.emitted_repairs() == 0u);
                } else {
                    REQUIRE(encm.active_tier() == Tier::Tier32);
                    REQUIRE(encm.emitted_repairs() == uint64_t{2u} * nmix);
                }
            }
        }
    }

    // 20d. Multi-thread Clang TSan concurrent stress on ONE shared `const FountainEncoder&`:
    //      (1) 8 concurrent threads x 1T per-thread scratch across all 5 const emit methods,
    //          polynomial_planes(), and const accessors (Full policy, Tier 1/2/3, odd S);
    //      (2) 8 concurrent threads sharing BOTH one const FountainEncoder& AND one 4T ThreadPool!
    {
        auto run_concurrent_stress = [&](uint32_t K, size_t S, FountainCachePolicy pol,
                                         bool share_pool) {
            const uint32_t T = FountainEncoder::domain_size(K);
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            const size_t L = quarter_plane_bytes(S);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);

            BlockFixture fx;
            fx.init(K, S, 0x20D00000ull ^ (uint64_t(K) << 12u) ^ S ^ (share_pool ? 1ull : 0ull));

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            // Build sequential reference outputs on a separate encoder so `enc` has 0 prior emits.
            Workspace ref_ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace ref_sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            FountainEncoder ref_enc;
            REQUIRE(ref_enc.reset(K, S, ref_ws) == Status::Ok);
            REQUIRE(ref_enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            const std::array<uint32_t, 5> single_ridxs = {
                0u,
                (T < 256u) ? (255u - T) : 7u,
                (T < 256u) ? (256u - T) : (T - 1u),
                (T < 65536u) ? (65536u - T + 3u) : 19u,
                max_r - 1u,
            };
            std::vector<std::vector<uint8_t>> ref_single(single_ridxs.size());
            std::vector<std::array<std::vector<uint8_t>, 4>> ref_pl(single_ridxs.size());
            for (size_t i = 0u; i < single_ridxs.size(); ++i) {
                const size_t wl =
                    FountainEncoder::repair_wire_bytes_for_index(S, K, single_ridxs[i]);
                ref_single[i].resize(wl);
                ref_sc.reset();
                REQUIRE(ref_enc.emit_repair(single_ridxs[i], ref_single[i].data(), ref_sc) ==
                        Status::Ok);
                for (uint32_t q = 0u; q < 4u; ++q) ref_pl[i][q].resize(L);
                QuarterPlaneView pv{{ref_pl[i][0].data(), ref_pl[i][1].data(),
                                     ref_pl[i][2].data(), ref_pl[i][3].data()},
                                    L};
                ref_sc.reset();
                REQUIRE(ref_enc.emit_repair_planes(single_ridxs[i], pv, ref_sc) == Status::Ok);
            }

            const uint32_t b_cnt = 24u;
            const uint32_t b_start = (T < 65536u) ? (65536u - T - 8u) : 3u;
            std::vector<uint8_t> ref_b(b_cnt * wl_max);
            std::vector<uint8_t*> ref_b_ptrs(b_cnt);
            for (uint32_t i = 0u; i < b_cnt; ++i) ref_b_ptrs[i] = ref_b.data() + i * wl_max;
            ref_sc.reset();
            REQUIRE(ref_enc.emit_repair_batch(b_start, b_cnt, ref_b_ptrs.data(), ref_sc) ==
                    Status::Ok);

            std::vector<uint32_t> s_ridxs;
            for (uint32_t g = 0u; g < 18u; ++g) {
                s_ridxs.push_back((65536u + g * std::max<uint32_t>(T, 64u) + (g & (T - 1u))) - T);
            }
            s_ridxs.push_back(0u);
            s_ridxs.push_back(s_ridxs[0]);  // duplicate!
            const uint32_t s_cnt = static_cast<uint32_t>(s_ridxs.size());
            Workspace ref_s_sc(FountainEncoder::required_emit_set_scratch_bytes(K, S, s_cnt, 1u));
            std::vector<uint8_t> ref_s(s_cnt * wl_max);
            std::vector<uint8_t*> ref_s_ptrs(s_cnt);
            for (uint32_t i = 0u; i < s_cnt; ++i) ref_s_ptrs[i] = ref_s.data() + i * wl_max;
            REQUIRE(ref_enc.emit_repair_set(s_ridxs.data(), s_cnt, ref_s_ptrs.data(), ref_s_sc) ==
                    Status::Ok);

            // Reference polynomial_planes checksum (first min(T, 64) rows across all 4 planes).
            const uint32_t poly_chk_rows = std::min<uint32_t>(T, 64u);
            const ConstQuarterPlaneView ref_poly = std::as_const(enc).polynomial_planes();
            uint64_t ref_poly_sum = 0u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                for (uint32_t r = 0u; r < poly_chk_rows; ++r) {
                    const uint8_t* row = ref_poly.plane[q] + static_cast<size_t>(r) * ref_poly.stride_bytes;
                    for (size_t b = 0u; b < L; ++b) ref_poly_sum += row[b];
                }
            }

            // Publish finalized encoder as `const FountainEncoder&` across 8 concurrent threads!
            // B3D-P1-6: Wrap shared pool4 with atomic ObservingParallelFor to prove dispatch fires!
            const FountainEncoder& cenc = std::as_const(enc);
            constexpr uint32_t kThreads = 8u;
            constexpr uint32_t kIters = 5u;  // Every thread hits all 5 roles!
            const uint32_t par_t = share_pool ? 4u : 1u;
            ObservingParallelFor shared_obs{&pool4, 4u};
            const ParallelForFn worker_pf = share_pool ? shared_obs.fn() : ParallelForFn{};

            std::atomic<uint32_t> ready{0u};
            std::atomic<bool> go{false};
            std::vector<std::thread> workers;
            workers.reserve(kThreads);

            for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    const size_t sc_b =
                        std::max(FountainEncoder::required_const_emit_scratch_bytes(K, S, par_t),
                                 FountainEncoder::required_emit_set_scratch_bytes(K, S, s_cnt, par_t));
                    Workspace local_sc(64u + sc_b);
                    REQUIRE(local_sc.alloc_bytes(64u, 64u) != nullptr);
                    const size_t emark = local_sc.used();

                    ready.fetch_add(1u, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }

                    for (uint32_t it = 0u; it < kIters; ++it) {
                        // Concurrent read of const accessors + polynomial_planes().
                        REQUIRE(cenc.finalized());
                        REQUIRE(cenc.source_count() == K);
                        REQUIRE(cenc.active_tier() == cenc.base_tier());
                        REQUIRE(cenc.emitted_repairs() == 0u);
                        REQUIRE(cenc.cache_policy() == pol);

                        const uint32_t role = (tid + it) % 5u;
                        if (role == 0u) {
                            // const emit_repair (raw uint8_t*).
                            for (size_t i = 0u; i < single_ridxs.size(); ++i) {
                                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(
                                    S, K, single_ridxs[i]);
                                std::vector<uint8_t> out(wl, uint8_t{0xA5u});
                                size_t w = 0u;
                                REQUIRE(cenc.emit_repair(single_ridxs[i], out.data(), local_sc,
                                                         &w) == Status::Ok);
                                REQUIRE(w == wl);
                                REQUIRE(local_sc.used() == emark);
                                REQUIRE(std::memcmp(out.data(), ref_single[i].data(), wl) == 0);
                            }
                        } else if (role == 1u) {
                            // const emit_repair (ByteSpan) + polynomial_planes() read check.
                            const ConstQuarterPlaneView poly = cenc.polynomial_planes();
                            uint64_t psum = 0u;
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                for (uint32_t r = 0u; r < poly_chk_rows; ++r) {
                                    const uint8_t* row =
                                        poly.plane[q] + static_cast<size_t>(r) * poly.stride_bytes;
                                    for (size_t b = 0u; b < L; ++b) psum += row[b];
                                }
                            }
                            REQUIRE(psum == ref_poly_sum);
                            for (size_t i = 0u; i < single_ridxs.size(); ++i) {
                                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(
                                    S, K, single_ridxs[i]);
                                std::vector<uint8_t> out(wl, uint8_t{0x5Au});
                                size_t w = 0u;
                                REQUIRE(cenc.emit_repair(single_ridxs[i], ByteSpan{out.data(), wl},
                                                         local_sc, &w) == Status::Ok);
                                REQUIRE(w == wl);
                                REQUIRE(local_sc.used() == emark);
                                REQUIRE(std::memcmp(out.data(), ref_single[i].data(), wl) == 0);
                            }
                        } else if (role == 2u) {
                            // const emit_repair_planes.
                            for (size_t i = 0u; i < single_ridxs.size(); ++i) {
                                std::array<std::vector<uint8_t>, 4> pl;
                                for (uint32_t q = 0u; q < 4u; ++q) pl[q].assign(L, uint8_t{0xC3u});
                                QuarterPlaneView pv{
                                    {pl[0].data(), pl[1].data(), pl[2].data(), pl[3].data()}, L};
                                REQUIRE(cenc.emit_repair_planes(single_ridxs[i], pv, local_sc) ==
                                        Status::Ok);
                                REQUIRE(local_sc.used() == emark);
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    REQUIRE(std::memcmp(pl[q].data(), ref_pl[i][q].data(), L) == 0);
                                }
                            }
                        } else if (role == 3u) {
                            // const emit_repair_batch (with 1T or shared 4T ThreadPool!).
                            std::vector<uint8_t> bbuf(b_cnt * wl_max, uint8_t{0xA5u});
                            std::vector<uint8_t*> bptrs(b_cnt);
                            for (uint32_t i = 0u; i < b_cnt; ++i) {
                                bptrs[i] = bbuf.data() + i * wl_max;
                            }
                            REQUIRE(cenc.emit_repair_batch(b_start, b_cnt, bptrs.data(), local_sc,
                                                           worker_pf) == Status::Ok);
                            REQUIRE(local_sc.used() == emark);
                            for (uint32_t i = 0u; i < b_cnt; ++i) {
                                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(
                                    S, K, b_start + i);
                                REQUIRE(std::memcmp(bptrs[i], ref_b_ptrs[i], wl) == 0);
                            }
                        } else {
                            // const emit_repair_set (sparse + cross-tier + duplicate, 1T or shared 4T!).
                            std::vector<uint8_t> sbuf(s_cnt * wl_max, uint8_t{0xA5u});
                            std::vector<uint8_t*> sptrs(s_cnt);
                            for (uint32_t i = 0u; i < s_cnt; ++i) {
                                sptrs[i] = sbuf.data() + i * wl_max;
                            }
                            REQUIRE(cenc.emit_repair_set(s_ridxs.data(), s_cnt, sptrs.data(),
                                                         local_sc, worker_pf) == Status::Ok);
                            REQUIRE(local_sc.used() == emark);
                            for (uint32_t i = 0u; i < s_cnt; ++i) {
                                const size_t wl = FountainEncoder::repair_wire_bytes_for_index(
                                    S, K, s_ridxs[i]);
                                REQUIRE(std::memcmp(sptrs[i], ref_s_ptrs[i], wl) == 0);
                            }
                        }
                    }
                });
            }

            while (ready.load(std::memory_order_acquire) < kThreads) {
                std::this_thread::yield();
            }
            go.store(true, std::memory_order_release);
            for (auto& th : workers) {
                th.join();
            }
            if (share_pool) {
                REQUIRE(shared_obs.calls.load(std::memory_order_relaxed) > 0u);
            }
            REQUIRE(enc.active_tier() == enc.base_tier());
            REQUIRE(enc.emitted_repairs() == 0u);
        };

        // (1) 8 concurrent threads, 1T per thread: Full small-K Tier1/2/3 odd-S AND Full K=1024 tiled odd-S.
        run_concurrent_stress(64u, 37u, FountainCachePolicy::Full, false);
        run_concurrent_stress(1024u, 1409u, FountainCachePolicy::Full, false);
        run_concurrent_stress(256u, 1409u, FountainCachePolicy::Minimal, false);

        // (2) 8 concurrent threads sharing ONE const FountainEncoder& AND ONE 4T ThreadPool!
        run_concurrent_stress(512u, 4097u, FountainCachePolicy::Full, true);
    }
}

// ============================================================================
// Test 21: Wave C-2.5 W-4 (1C+) — NoDfs Epoch-0 Pair6 Role-Sharing on Idle
//          epoch_dual_ (+0 B RAM, all 3 #1358/#1360/#1364 Guardrails)
// ============================================================================

void test_wave_c25_nodfs_ep0_pair6_role_sharing() {
    using namespace serval;
    std::printf("[Test 21] Wave C-2.5 W-4 (1C+): NoDfs epoch-0 Pair6 role-sharing...\n");

#if defined(__x86_64__) && !defined(__ILP32__)
    static_assert(sizeof(FountainEncoder) == 320u,
                  "W-4 (1C+) MUST preserve sizeof(FountainEncoder) == 320 B on x86-64 LP64");
    REQUIRE(sizeof(FountainEncoder) == 320u);
#endif

    ThreadPool pool4(4u);
    const ParallelForFn pf4 = pool4.parallel_for_fn();
    Workspace zero_scr;

    // 21a. Positive epoch-0 Pair6 witness, exact +0 B RAM pinning, frontier guard (num_levels >= 2),
    //      0-scratch resident replay, sequential single streaming across local_blk wraps,
    //      boundary verification at log_t = 8 (K=256) and log_t = 16 (K=65536), and move/re-encode.
    {
        // P1-7: Pin exact pre-track NoDfs required_workspace_bytes AND aligned reset() ws.used()
        // across representative configs (default, shortened K, disabled micro-cache, K=4096).
        {
            const FountainConfig cfg_def{};
            FountainConfig cfg_nocache{};
            cfg_nocache.single_emit_cache_rows = 0u;

            // K = 1024, S = 1409 (T = 1024, row_stride = 384, dual_stride = 768):
            //   poly = 1,572,864; mask+aux = 1,152; cache16 = 24,576; epoch = 1,572,864; slack = 640
            const size_t req_1024_def = FountainEncoder::required_workspace_bytes(
                1024u, 1409u, cfg_def, FountainCachePolicy::NoDfs);
            const size_t req_1024_nc = FountainEncoder::required_workspace_bytes(
                1024u, 1409u, cfg_nocache, FountainCachePolicy::NoDfs);
            const size_t req_513_def = FountainEncoder::required_workspace_bytes(
                513u, 1409u, cfg_def, FountainCachePolicy::NoDfs);
            const size_t req_4096_1408 = FountainEncoder::required_workspace_bytes(
                4096u, 1408u, cfg_def, FountainCachePolicy::NoDfs);
            REQUIRE(req_1024_def == size_t{3172096u});
            REQUIRE(req_1024_nc == size_t{3147520u});
            REQUIRE(req_513_def == size_t{3171648u});
            REQUIRE(req_4096_1408 == size_t{12088064u});

            // Pin exact ws.used() on a 64B-aligned arena after reset() (zero hidden allocation!).
            void* raw_ws = aligned_alloc_bytes(req_1024_def, kWorkspaceAlignment);
            REQUIRE(raw_ws != nullptr);
            {
                Workspace ws_ext = Workspace::from_external(raw_ws, req_1024_def);
                FountainEncoder enc_pin;
                REQUIRE(enc_pin.reset(1024u, 1409u, ws_ext, cfg_def, FountainCachePolicy::NoDfs) ==
                        Status::Ok);
                REQUIRE(ws_ext.used() == size_t{3171456u});

                ws_ext.reset();
                REQUIRE(enc_pin.reset(1024u, 1409u, ws_ext, cfg_nocache,
                                      FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(ws_ext.used() == size_t{3146880u});

                ws_ext.reset();
                REQUIRE(enc_pin.reset(513u, 1409u, ws_ext, cfg_def, FountainCachePolicy::NoDfs) ==
                        Status::Ok);
                REQUIRE(ws_ext.used() == size_t{3171008u});
            }
            aligned_free_bytes(raw_ws);

            for (uint32_t K : {uint32_t{512u}, uint32_t{1024u}, uint32_t{4096u}, uint32_t{32768u}}) {
                const size_t S = 1409u;
                const size_t ws_nodfs =
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs);
                const size_t ws_full =
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full);
                const size_t ws_min =
                    FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal);
                REQUIRE(ws_nodfs > ws_min);
                REQUIRE(ws_full > ws_nodfs);
            }
        }

        // (1) K = 1024, S = 1409 (log_t = 10, sched.num_levels == 1):
        //     - 0-scratch resident batch replay & emit_repair/emit_repair_planes hits on ep0
        //     - Zero wavefront restore/retwiddle, zero frontier FFT (num_levels == 1 guard!)
        //     - Sequential single-packet streaming across local_blk wrap (0..1055) matches Full
        {
            const uint32_t K = 1024u, T = 1024u, log_t = 10u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x21A01024ull);

            Workspace ws_nd(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::NoDfs));
            Workspace ws_fl(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::Full));
            Workspace sc_nd(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::NoDfs));
            Workspace sc_fl(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::Full));

            FountainEncoder enc_nd, enc_fl;
            REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc_fl.reset(K, S, ws_fl, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_nd.encode_block(fx.src_ptrs.data()) == Status::Ok);
            REQUIRE(enc_fl.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc_nd.polynomial_planes();
            const size_t L = enc_nd.plane_bytes();

            std::vector<uint8_t> bbuf(256u * wl), oracle(wl), got(wl), ref(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;

            {
                ScopedEncDiag diag;
                sc_nd.reset();
                REQUIRE(enc_nd.emit_repair_batch(0u, 16u, bptrs.data(), sc_nd) == Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 0u);
            }
            // Immediate 0-scratch resident Pair6 batch replay of the rest of leaf 0 (16..255)!
            REQUIRE(enc_nd.emit_repair_batch(16u, 240u, bptrs.data() + 16u, zero_scr) ==
                    Status::Ok);
            for (uint32_t i : {uint32_t{0u}, uint32_t{16u}, uint32_t{127u}, uint32_t{255u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, oracle.data());
                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
            }
            // Immediate 0-scratch emit_repair & emit_repair_planes hits inside leaf 0!
            REQUIRE(enc_nd.emit_repair(199u, got.data(), zero_scr) == Status::Ok);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 199u, oracle.data());
            REQUIRE(std::memcmp(got.data(), oracle.data(), wl) == 0);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            REQUIRE(enc_nd.emit_repair_planes(200u, qv, zero_scr) == Status::Ok);
            fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                      got.data());
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 200u, oracle.data());
            REQUIRE(std::memcmp(got.data(), oracle.data(), wl) == 0);

            // Fresh sequential single-packet emit_repair(0..1055) crossing local_blk 1 -> 2!
            ws_nd.reset();
            ws_fl.reset();
            REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc_fl.reset(K, S, ws_fl, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_nd.encode_block(fx.src_ptrs.data()) == Status::Ok);
            REQUIRE(enc_fl.encode_block(fx.src_ptrs.data()) == Status::Ok);
            for (uint32_t r = 0u; r < 1056u; ++r) {
                sc_nd.reset();
                sc_fl.reset();
                REQUIRE(enc_nd.emit_repair(r, got.data(), sc_nd) == Status::Ok);
                REQUIRE(enc_fl.emit_repair(r, ref.data(), sc_fl) == Status::Ok);
                REQUIRE(std::memcmp(got.data(), ref.data(), wl) == 0);
            }
            // Sequential crossing of epoch 0 -> epoch 1 boundary (coord 65520..65560)!
            for (uint32_t c = 65520u; c < 65560u; ++c) {
                const uint32_t r = c - T;
                sc_nd.reset();
                sc_fl.reset();
                REQUIRE(enc_nd.emit_repair(r, got.data(), sc_nd) == Status::Ok);
                REQUIRE(enc_fl.emit_repair(r, ref.data(), sc_fl) == Status::Ok);
                REQUIRE(std::memcmp(got.data(), ref.data(), wl) == 0);
            }
        }

        // (2) K = 2048, S = 1409 (log_t = 11, sched.num_levels == 1):
        //     Verify zero frontier FFT and zero wavefront restores on epoch 0 for single-level
        //     schedules (here rem = 1024 < 2048 already precludes a 2048-row bulk root frontier,
        //     while the explicit `(ep >= 1u || sched.num_levels >= 2u)` guard provides defense-
        //     in-depth against any `last_lvl == 0` frontier invocation at epoch 0).
        {
            const uint32_t K = 2048u, T = 2048u, log_t = 11u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x21A02048ull);
            Workspace ws_nd(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::NoDfs));
            Workspace sc_nd(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::NoDfs));
            FountainEncoder enc_nd;
            REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc_nd.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc_nd.polynomial_planes();

            std::vector<uint8_t> bbuf(1024u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(1024u);
            for (uint32_t i = 0u; i < 1024u; ++i) bptrs[i] = bbuf.data() + i * wl;

            ScopedEncDiag diag;
            sc_nd.reset();
            REQUIRE(enc_nd.emit_repair_batch(0u, 1024u, bptrs.data(), sc_nd) == Status::Ok);
            REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 0u);
            REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
            REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
            for (uint32_t i : {uint32_t{0u}, uint32_t{255u}, uint32_t{512u}, uint32_t{1023u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, oracle.data());
                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
            }
            // All 4 leaves (0..3) are now resident in borrowed epoch_dual_ (0-scratch replay!).
            std::vector<uint8_t> replay(1024u * wl, uint8_t{0xA5u});
            std::vector<uint8_t*> rptrs(1024u);
            for (uint32_t i = 0u; i < 1024u; ++i) rptrs[i] = replay.data() + i * wl;
            REQUIRE(enc_nd.emit_repair_batch(0u, 1024u, rptrs.data(), zero_scr) == Status::Ok);
            REQUIRE(std::memcmp(bbuf.data(), replay.data(), 1024u * wl) == 0);
        }

        // (3) K = 4096, S = 1409 (log_t = 12, sched.num_levels == 2, f_rows = 1024):
        //     Positive L3 frontier FFT witness on epoch 0 under NoDfs (BOTH bulk AND seq_frontier)
        //     + immediate 0-scratch resident replay of all 4 frontier leaves!
        {
            const uint32_t K = 4096u, T = 4096u, log_t = 12u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x21A04096ull);
            Workspace ws_nd(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::NoDfs));
            Workspace sc_nd(FountainEncoder::required_emit_scratch_bytes(
                K, S, 4u, FountainCachePolicy::NoDfs));
            FountainEncoder enc_nd;
            REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc_nd.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc_nd.polynomial_planes();

            std::vector<uint8_t> bbuf(1024u * wl), replay(1024u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(1024u), rptrs(1024u);
            for (uint32_t i = 0u; i < 1024u; ++i) {
                bptrs[i] = bbuf.data() + i * wl;
                rptrs[i] = replay.data() + i * wl;
            }

            // Bulk aligned clean L3 frontier FFT on epoch 0 (f_idx = 0, coords T..T+1023).
            {
                ScopedEncDiag diag;
                sc_nd.reset();
                REQUIRE(enc_nd.emit_repair_batch(0u, 1024u, bptrs.data(), sc_nd, pf4) ==
                        Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
            }
            for (uint32_t i : {uint32_t{0u}, uint32_t{311u}, uint32_t{777u}, uint32_t{1023u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, oracle.data());
                REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
            }
            REQUIRE(enc_nd.emit_repair_batch(0u, 1024u, rptrs.data(), zero_scr, pf4) == Status::Ok);
            REQUIRE(std::memcmp(bbuf.data(), replay.data(), 1024u * wl) == 0);

            // Sequential streaming aligned clean L3 frontier FFT (f_idx = 1, leaf 4 == last+1).
            {
                ScopedEncDiag diag;
                sc_nd.reset();
                REQUIRE(enc_nd.emit_repair_batch(1024u, 256u, bptrs.data(), sc_nd, pf4) ==
                        Status::Ok);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 1u);
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
            }
            // Leaves 5..7 (768 pkts) were fused into borrowed epoch_dual_ -> 0-scratch replay!
            REQUIRE(enc_nd.emit_repair_batch(1280u, 768u, rptrs.data(), zero_scr, pf4) ==
                    Status::Ok);
            for (uint32_t i : {uint32_t{0u}, uint32_t{255u}, uint32_t{512u}, uint32_t{767u}}) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 1280u + i, oracle.data());
                REQUIRE(std::memcmp(rptrs[i], oracle.data(), wl) == 0);
            }
        }

        // (4) Boundary non-borrowing domains: K = 256 (log_t = 8, below 9) & K = 65536 (log_t = 16)
        {
            const uint32_t K = 256u, T = 256u, log_t = 8u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x21A00256ull);
            Workspace ws_nd(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::NoDfs));
            Workspace sc_nd(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::NoDfs));
            FountainEncoder enc_nd;
            REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc_nd.encode_block(fx.src_ptrs.data()) == Status::Ok);
            std::vector<uint8_t> got(wl), oracle(wl);
            sc_nd.reset();
            REQUIRE(enc_nd.emit_repair(0u, got.data(), sc_nd) == Status::Ok);
            REQUIRE(enc_nd.emit_repair(16u, got.data(), zero_scr) == Status::WorkspaceTooSmall);
            sc_nd.reset();
            REQUIRE(enc_nd.emit_repair(16u, got.data(), sc_nd) == Status::Ok);
            eval_poly_direct_gf32_oracle(enc_nd.polynomial_planes(), K, T, log_t, S, T + 16u,
                                         oracle.data());
            REQUIRE(std::memcmp(got.data(), oracle.data(), wl) == 0);
            // K = 256 does NOT borrow epoch_dual_ for ep0 -> leaf row 17 is in 16-row cache_plane_,
            // whereas row 32 (next 16-row coset) MUST fail zero_scr!
            REQUIRE(enc_nd.emit_repair(17u, got.data(), zero_scr) == Status::Ok);
            REQUIRE(enc_nd.emit_repair(32u, got.data(), zero_scr) == Status::WorkspaceTooSmall);
        }
        {
            const uint32_t K = 65536u;
            const size_t S = 17u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x21A10000ull);
            Workspace ws_nd(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::NoDfs));
            Workspace ws_fl(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::Full));
            Workspace sc_nd(FountainEncoder::required_emit_scratch_bytes(
                K, S, 4u, FountainCachePolicy::NoDfs));
            Workspace sc_fl(FountainEncoder::required_emit_scratch_bytes(
                K, S, 4u, FountainCachePolicy::Full));
            FountainEncoder enc_nd, enc_fl;
            REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc_fl.reset(K, S, ws_fl, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_nd.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            REQUIRE(enc_fl.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            std::vector<uint8_t> bnd(64u * wl), bfl(64u * wl);
            std::vector<uint8_t*> pnd(64u), pfl(64u);
            for (uint32_t i = 0u; i < 64u; ++i) {
                pnd[i] = bnd.data() + i * wl;
                pfl[i] = bfl.data() + i * wl;
            }
            sc_nd.reset();
            sc_fl.reset();
            REQUIRE(enc_nd.emit_repair_batch(0u, 64u, pnd.data(), sc_nd, pf4) == Status::Ok);
            REQUIRE(enc_fl.emit_repair_batch(0u, 64u, pfl.data(), sc_fl, pf4) == Status::Ok);
            REQUIRE(std::memcmp(bnd.data(), bfl.data(), 64u * wl) == 0);
        }
    }

    // 21b. Guardrail 1 & 3(b): Full-parity cache_plane_ clearing on promotion + pure aligned
    //      preflight with ZERO scratch.high_water_mark() inflation (emit_repair & planes).
    {
        const uint32_t K = 1024u, T = 1024u, log_t = 10u;
        const size_t S = 1409u;
        const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
        BlockFixture fx;
        fx.init(K, S, 0x21B01024ull);

        // (1) Exact Full-parity cache_plane_ clearing sequence on BOTH Full and NoDfs!
        for (FountainCachePolicy pol :
             {FountainCachePolicy::Full, FountainCachePolicy::NoDfs}) {
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, pol));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u, pol));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const size_t L = enc.plane_bytes();

            std::vector<uint8_t> one(wl), bbuf(16u * wl);
            std::vector<uint8_t*> bptrs(16u);
            for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl;

            // emit_repair: 0 -> 16 (promotes & clears [0..15] cache_plane_) -> batch(1024, 16)
            // -> BOTH repair 1 (cached in [0..15] before promotion!) AND repair 17 MUST fail!
            sc.reset();
            REQUIRE(enc.emit_repair(0u, one.data(), sc) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair(16u, one.data(), sc) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_batch(1024u, 16u, bptrs.data(), sc) == Status::Ok);
            REQUIRE(enc.emit_repair(1u, one.data(), zero_scr) == Status::WorkspaceTooSmall);
            REQUIRE(enc.emit_repair(17u, one.data(), zero_scr) == Status::WorkspaceTooSmall);

            // emit_repair_planes: identical clearing parity (probe BOTH 1 and 17)!
            ws.reset();
            REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            sc.reset();
            REQUIRE(enc.emit_repair_planes(0u, qv, sc) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_planes(16u, qv, sc) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_batch(1024u, 16u, bptrs.data(), sc) == Status::Ok);
            REQUIRE(enc.emit_repair_planes(1u, qv, zero_scr) == Status::WorkspaceTooSmall);
            REQUIRE(enc.emit_repair_planes(17u, qv, zero_scr) == Status::WorkspaceTooSmall);

            // Negative control (no promotion at 16): cache_plane_ stays valid across batch(1024,16)
            ws.reset();
            REQUIRE(enc.reset(K, S, ws, pol) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair(0u, one.data(), sc) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_batch(1024u, 16u, bptrs.data(), sc) == Status::Ok);
            REQUIRE(enc.emit_repair(1u, one.data(), zero_scr) == Status::Ok);
        }

        // (2) Guardrail 1 & P1-4: Pure aligned-capacity preflight on NoDfs — exact -1B,
        //     nonzero-mark 1B-misaligned (raw remaining() == N, aligned remaining == N - 63),
        //     and nonzero-mark exact-fit (N + 64 with 1B consumed -> aligned remaining == N)
        //     MUST leave outputs untouched on rejection and NEVER inflate high_water_mark()!
        const size_t min_single_scratch =
            size_t{4u} * static_cast<size_t>(T >> 1u) * fountain_plane_row_stride(S);
        void* const ext_backing =
            aligned_alloc_bytes(min_single_scratch + kWorkspaceAlignment, kWorkspaceAlignment);
        REQUIRE(ext_backing != nullptr);

        for (bool use_planes : {false, true}) {
            Workspace ws(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::NoDfs));
            Workspace sc_cold(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::NoDfs));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            const size_t L = enc.plane_bytes();

            std::vector<uint8_t> one(wl), oracle(wl);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            auto poison_out = [&]() noexcept {
                std::fill(one.begin(), one.end(), uint8_t{0xA5u});
                std::fill(p0.begin(), p0.end(), uint8_t{0xA5u});
                std::fill(p1.begin(), p1.end(), uint8_t{0xA5u});
                std::fill(p2.begin(), p2.end(), uint8_t{0xA5u});
                std::fill(p3.begin(), p3.end(), uint8_t{0xA5u});
            };
            auto check_out_poisoned = [&]() {
                for (uint8_t b : one) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p0) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p1) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p2) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p3) REQUIRE(b == uint8_t{0xA5u});
            };

            auto do_emit = [&](uint32_t ridx, Workspace& scr) noexcept -> Status {
                if (use_planes) {
                    const Status st = enc.emit_repair_planes(ridx, qv, scr);
                    if (st == Status::Ok) {
                        fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                                  one.data());
                    }
                    return st;
                }
                return enc.emit_repair(ridx, one.data(), scr);
            };

            // Cold fill of 16-row cache_plane_ at repair 0.
            sc_cold.reset();
            REQUIRE(do_emit(0u, sc_cold) == Status::Ok);

            // Exact -1 B aligned external scratch -> WorkspaceTooSmall, sentinels intact, ZERO HWM!
            Workspace under_sc = Workspace::from_external(ext_backing, min_single_scratch - 1u);
            poison_out();
            REQUIRE(do_emit(16u, under_sc) == Status::WorkspaceTooSmall);
            check_out_poisoned();
            REQUIRE(under_sc.used() == 0u);
            REQUIRE(under_sc.high_water_mark() == 0u);

            // P1-4: Nonzero-mark 1B-misaligned scratch (`N + 1` with 1 byte allocated):
            // raw `remaining() == N` while `workspace_aligned_remaining(sc, 64) == N - 63 < N`!
            // Catches any faulty raw `remaining() >= N` check!
            Workspace misalign_sc = Workspace::from_external(ext_backing, min_single_scratch + 1u);
            REQUIRE(misalign_sc.alloc_bytes(1u, 1u) != nullptr);
            REQUIRE(misalign_sc.remaining() == min_single_scratch);
            poison_out();
            REQUIRE(do_emit(16u, misalign_sc) == Status::WorkspaceTooSmall);
            check_out_poisoned();
            REQUIRE(misalign_sc.used() == 1u);
            REQUIRE(misalign_sc.high_water_mark() == 1u);

            // Failed preflight MUST NOT clear cache_plane_ (repair 1 still hits zero_scr!).
            REQUIRE(do_emit(1u, zero_scr) == Status::Ok);

            // Nonzero-mark exact-fit (`N + 64` with 1 byte allocated -> aligned remaining == N):
            // MUST succeed with ZERO HWM inflation (`used() == 1u && high_water_mark() == 1u`)!
            Workspace tight_pass_sc =
                Workspace::from_external(ext_backing, min_single_scratch + kWorkspaceAlignment);
            REQUIRE(tight_pass_sc.alloc_bytes(1u, 1u) != nullptr);
            REQUIRE(do_emit(16u, tight_pass_sc) == Status::Ok);
            REQUIRE(tight_pass_sc.used() == 1u);
            REQUIRE(tight_pass_sc.high_water_mark() == 1u);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 16u, oracle.data());
            REQUIRE(std::memcmp(one.data(), oracle.data(), wl) == 0);

            // Resident Pair6 leaf 0 hit succeeds with zero_scr!
            REQUIRE(do_emit(17u, zero_scr) == Status::Ok);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 17u, oracle.data());
            REQUIRE(std::memcmp(one.data(), oracle.data(), wl) == 0);

            // Next sequential leaf miss (repair 256) also obeys pure preflight & zero HWM!
            Workspace exact_sc = Workspace::from_external(ext_backing, min_single_scratch);
            poison_out();
            REQUIRE(do_emit(256u, under_sc) == Status::WorkspaceTooSmall);
            check_out_poisoned();
            REQUIRE(under_sc.high_water_mark() == 0u);
            REQUIRE(do_emit(256u, exact_sc) == Status::Ok);
            REQUIRE(exact_sc.used() == 0u);
            REQUIRE(exact_sc.high_water_mark() == 0u);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 256u, oracle.data());
            REQUIRE(std::memcmp(one.data(), oracle.data(), wl) == 0);
        }
        aligned_free_bytes(ext_backing);
    }

    // 21c. Guardrail 2 & 3(c): Epoch 0 -> 2 -> 0 -> 3 (+ 4 -> 5 c==0 rebase + interleaved const)
    //      bit-exact differential transitions across K in {512, 1024, 2048, 4096, 32768},
    //      odd S, 1T & 4T. Proves:
    //        - 0 -> 2 runs Direct Rebase (0 unwind)
    //        - 2 -> 0 discards ep2 wavefront with 0 unwind (kEncDiagWfRestore == 0)
    //        - 0 -> 3 runs Direct Rebase (kEncDiagRebaseDirect == 1, kEncDiagRebaseC0 == 0!),
    //          blocking a corrupt incremental c==0 rebase despite stale epoch_cache_epoch_ == 2!
    //        - 4 -> 5 without ep0 detour still uses fast c==0 rebase (kEncDiagRebaseC0 == 1)!
    {
        struct Case21c {
            uint32_t K;
            size_t S;
        };
        const Case21c cases[] = {
            {512u, 13u},
            {512u, 1409u},
            {1024u, 13u},
            {1024u, 1409u},
            {2048u, 1409u},
            {4096u, 13u},
            {4096u, 1409u},
            {32768u, 13u},
            {32768u, 109u},
        };
        for (const Case21c& tc : cases) {
            const uint32_t K = tc.K;
            const uint32_t T = next_pow2(K);
            const uint32_t log_t = ceil_log2(K);
            const size_t S = tc.S;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x21C00000ull ^ (uint64_t(K) << 16u) ^ S);

            for (uint32_t nt : {uint32_t{1u}, uint32_t{4u}}) {
                ParallelForFn pf = (nt == 4u) ? pf4 : ParallelForFn{};
                Workspace ws_nd(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs));
                Workspace ws_fl(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::Full));
                Workspace sc_nd(FountainEncoder::required_emit_scratch_bytes(
                    K, S, nt, FountainCachePolicy::NoDfs));
                Workspace sc_fl(FountainEncoder::required_emit_scratch_bytes(
                    K, S, nt, FountainCachePolicy::Full));
                Workspace sc_const(FountainEncoder::required_const_emit_scratch_bytes(K, S, nt));

                FountainEncoder enc_nd, enc_fl;
                REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc_fl.reset(K, S, ws_fl, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc_nd.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                REQUIRE(enc_fl.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                const ConstQuarterPlaneView poly = enc_nd.polynomial_planes();
                const size_t L = enc_nd.plane_bytes();

                const uint32_t kBatch = 272u;
                std::vector<uint8_t> bnd(kBatch * wl), bfl(kBatch * wl), oracle(wl);
                std::vector<uint8_t*> pnd(kBatch), pfl(kBatch);
                for (uint32_t i = 0u; i < kBatch; ++i) {
                    pnd[i] = bnd.data() + i * wl;
                    pfl[i] = bfl.data() + i * wl;
                }

                auto verify_pair = [&](uint32_t rstart, uint32_t cnt) {
                    sc_nd.reset();
                    sc_fl.reset();
                    REQUIRE(enc_nd.emit_repair_batch(rstart, cnt, pnd.data(), sc_nd, pf) ==
                            Status::Ok);
                    REQUIRE(enc_fl.emit_repair_batch(rstart, cnt, pfl.data(), sc_fl, pf) ==
                            Status::Ok);
                    REQUIRE(std::memcmp(bnd.data(), bfl.data(), static_cast<size_t>(cnt) * wl) ==
                            0);
                    if (K <= 4096u) {
                        for (uint32_t i : {uint32_t{0u}, cnt / 2u, cnt - 1u}) {
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + rstart + i,
                                                         oracle.data());
                            REQUIRE(std::memcmp(pnd[i], oracle.data(), wl) == 0);
                        }
                    }
                };

                // Step 1: Epoch 0 (NoDfs borrows epoch_dual_ for Pair6 DFS)
                {
                    ScopedEncDiag diag;
                    verify_pair(0u, kBatch);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
                }
                // Interleaved const emit on epoch 7 MUST NOT disturb borrowed ep0 Pair6 state!
                {
                    std::vector<uint8_t> c_out(wl), r_out(wl);
                    const uint32_t r_ep7 = (7u << 16u) - T + 19u;
                    sc_const.reset();
                    REQUIRE(std::as_const(enc_nd).emit_repair(r_ep7, c_out.data(), sc_const) ==
                            Status::Ok);
                    sc_fl.reset();
                    REQUIRE(enc_fl.emit_repair(r_ep7, r_out.data(), sc_fl) == Status::Ok);
                    REQUIRE(std::memcmp(c_out.data(), r_out.data(), wl) == 0);
                    // Borrowed ep0 leaf 0 STILL hits zero_scr!
                    REQUIRE(enc_nd.emit_repair(13u, c_out.data(), zero_scr) == Status::Ok);
                    REQUIRE(std::memcmp(c_out.data(), bnd.data() + size_t{13u} * wl, wl) == 0);
                }

                // Step 2: Transition 0 -> 2 (Direct Rebase, zero unwind!)
                const uint32_t r_ep2 = (2u << 16u) - T;
                {
                    ScopedEncDiag diag;
                    verify_pair(r_ep2, kBatch);
                    // Both enc_nd and enc_fl ran Direct Rebase on epoch 2 -> total == 2u, c0 == 0u
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 2u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 0u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                }
                // Mutate epoch 2 wavefront (leaves aux->wf_active == true, epoch_cache_epoch_ == 2)
                if (T <= 32768u) {
                    verify_pair(r_ep2 + T, 64u);
                }

                // Step 3: Transition 2 -> 0 (zero-unwind discard of ep2 wavefront!)
                const uint32_t r_ep0_b2 = (T <= 16384u) ? T : 512u;
                {
                    ScopedEncDiag diag;
                    verify_pair(r_ep0_b2, kBatch);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
                }
                // Single-packet emit_repair & emit_repair_planes on borrowed ep0!
                {
                    std::vector<uint8_t> s_nd(wl), s_fl(wl);
                    REQUIRE(enc_nd.emit_repair(r_ep0_b2 + 19u, s_nd.data(), zero_scr) ==
                            Status::Ok);
                    sc_fl.reset();
                    REQUIRE(enc_fl.emit_repair(r_ep0_b2 + 19u, s_fl.data(), sc_fl) == Status::Ok);
                    REQUIRE(std::memcmp(s_nd.data(), s_fl.data(), wl) == 0);

                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                    REQUIRE(enc_nd.emit_repair_planes(r_ep0_b2 + 271u, qv, zero_scr) == Status::Ok);
                    fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S, wl,
                                              s_nd.data());
                    REQUIRE(std::memcmp(s_nd.data(), bfl.data() + size_t{271u} * wl, wl) == 0);
                }

                // Step 4: Transition 0 -> 3!
                // enc_nd MUST take Direct Rebase (epoch_valid_ was cleared on ep0 borrow, even
                // though stale epoch_cache_epoch_ == 2 and ctz(3) == 0!), while enc_fl takes c==0
                // rebase from its intact epoch-2 epoch_dual_!
                const uint32_t r_ep3 = (3u << 16u) - T;
                {
                    ScopedEncDiag diag;
                    sc_nd.reset();
                    REQUIRE(enc_nd.emit_repair_batch(r_ep3, kBatch, pnd.data(), sc_nd, pf) ==
                            Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 0u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                }
                sc_fl.reset();
                REQUIRE(enc_fl.emit_repair_batch(r_ep3, kBatch, pfl.data(), sc_fl, pf) ==
                        Status::Ok);
                REQUIRE(std::memcmp(bnd.data(), bfl.data(), static_cast<size_t>(kBatch) * wl) == 0);
                if (K <= 4096u) {
                    for (uint32_t i : {uint32_t{0u}, uint32_t{135u}, kBatch - 1u}) {
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + r_ep3 + i,
                                                     oracle.data());
                        REQUIRE(std::memcmp(pnd[i], oracle.data(), wl) == 0);
                    }
                }

                // Step 5: Transition 4 -> 5 (NO ep0 detour -> NoDfs STILL uses fast c==0 rebase!)
                const uint32_t r_ep4 = (4u << 16u) - T;
                const uint32_t r_ep5 = (5u << 16u) - T;
                verify_pair(r_ep4, 64u);
                {
                    ScopedEncDiag diag;
                    sc_nd.reset();
                    REQUIRE(enc_nd.emit_repair_batch(r_ep5, 64u, pnd.data(), sc_nd, pf) ==
                            Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 0u);
                }
                sc_fl.reset();
                REQUIRE(enc_fl.emit_repair_batch(r_ep5, 64u, pfl.data(), sc_fl, pf) == Status::Ok);
                REQUIRE(std::memcmp(bnd.data(), bfl.data(), size_t{64u} * wl) == 0);
            }
        }

        // P1-5: Separate frontier ownership transition branch at K = 4096 (fountain_encoder.cpp
        //       frontier invalidation): ep 2 (partial batch -> wf_active) -> ep 0 (aligned 1,024-
        //       row bulk frontier batch -> DfsFrontierFft == 1, WfRestore == 0, 0-scratch replay)
        //       -> ep 3 (RebaseDirect == 1, RebaseC0 == 0 + scalar GF(2^32) oracle parity!).
        {
            const uint32_t K = 4096u, T = 4096u, log_t = 12u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x21C54096ull);

            for (uint32_t nt : {uint32_t{1u}, uint32_t{4u}}) {
                ParallelForFn pf = (nt == 4u) ? pf4 : ParallelForFn{};
                Workspace ws_nd(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs));
                Workspace sc_nd(FountainEncoder::required_emit_scratch_bytes(
                    K, S, nt, FountainCachePolicy::NoDfs));
                FountainEncoder enc_nd;
                REQUIRE(enc_nd.reset(K, S, ws_nd, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc_nd.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                const ConstQuarterPlaneView poly = enc_nd.polynomial_planes();

                std::vector<uint8_t> bbuf(1024u * wl), replay(1024u * wl), oracle(wl);
                std::vector<uint8_t*> bptrs(1024u), rptrs(1024u);
                for (uint32_t i = 0u; i < 1024u; ++i) {
                    bptrs[i] = bbuf.data() + i * wl;
                    rptrs[i] = replay.data() + i * wl;
                }

                // 1. Activate epoch-2 wavefront (`epoch_valid_ = true`, `wf_active = true`,
                //    `epoch_cache_epoch_ = 2`).
                const uint32_t r_ep2 = (2u << 16u) - T;
                sc_nd.reset();
                REQUIRE(enc_nd.emit_repair_batch(r_ep2, 64u, bptrs.data(), sc_nd, pf) ==
                        Status::Ok);

                // 2. Borrow epoch 0 directly via aligned 1,024-row frontier batch (hits the
                //    separate `bulk_frontier` invalidation branch, bypassing `dfs_eval_leaf_`!).
                {
                    ScopedEncDiag diag;
                    sc_nd.reset();
                    REQUIRE(enc_nd.emit_repair_batch(0u, 1024u, bptrs.data(), sc_nd, pf) ==
                            Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagDfsFrontierFft) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRetwiddle) == 0u);
                }
                for (uint32_t i : {uint32_t{0u}, uint32_t{333u}, uint32_t{777u}, uint32_t{1023u}}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, oracle.data());
                    REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                }
                // All 1,024 rows resident for 0-scratch replay!
                REQUIRE(enc_nd.emit_repair_batch(0u, 1024u, rptrs.data(), zero_scr, pf) ==
                        Status::Ok);
                REQUIRE(std::memcmp(bbuf.data(), replay.data(), 1024u * wl) == 0);

                // 3. Request epoch 3: MUST run Direct Rebase (`RebaseDirect == 1, RebaseC0 == 0`),
                //    proving the frontier branch cleared `epoch_valid_` despite stale `ep == 2`!
                const uint32_t r_ep3 = (3u << 16u) - T;
                {
                    ScopedEncDiag diag;
                    sc_nd.reset();
                    REQUIRE(enc_nd.emit_repair_batch(r_ep3, 64u, bptrs.data(), sc_nd, pf) ==
                            Status::Ok);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseDirect) == 1u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagRebaseC0) == 0u);
                    REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagWfRestore) == 0u);
                }
                for (uint32_t i : {uint32_t{0u}, uint32_t{31u}, uint32_t{63u}}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + r_ep3 + i,
                                                 oracle.data());
                    REQUIRE(std::memcmp(bptrs[i], oracle.data(), wl) == 0);
                }
            }
        }
    }

    // 21d. P1-6: Single-call mixed ep 0 -> ep 1 crossing (`start = 65536 - T - 16, count = 32`)
    //      at K = 512, S = 2048 (1T & 4T) across ample, tight (524,288 B & 262,144 B), and
    //      under-minimum (< 262,144 B & 1B-misaligned) scratch, verifying all 32 outputs against
    //      the scalar GF(2^32) oracle AND which cache survives via zero-scratch batch replay!
    {
        const uint32_t K = 512u, T = 512u, log_t = 9u;
        const size_t S = 2048u;
        const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
        const uint32_t r_cross = 65536u - T - 16u;  // coords [65520, 65552)
        const size_t half_blk_bytes = size_t{4u} * (T >> 1u) * size_t{512u};   // 524,288 B
        const size_t half_tile_bytes = size_t{4u} * (T >> 1u) * size_t{256u};  // 262,144 B
        BlockFixture fx;
        fx.init(K, S, 0x21D00512ull);

        for (uint32_t nt : {uint32_t{1u}, uint32_t{4u}}) {
            ParallelForFn pf = (nt == 4u) ? pf4 : ParallelForFn{};
            std::vector<uint8_t> out_buf(32u * wl), replay_buf(16u * wl), oracle(wl);
            std::vector<uint8_t*> out_p(32u), replay_p(16u);
            for (uint32_t i = 0u; i < 32u; ++i) out_p[i] = out_buf.data() + i * wl;
            for (uint32_t i = 0u; i < 16u; ++i) replay_p[i] = replay_buf.data() + i * wl;

            auto check_all_32_oracle = [&](const ConstQuarterPlaneView& poly) {
                for (uint32_t i = 0u; i < 32u; ++i) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, 65520u + i, oracle.data());
                    REQUIRE(std::memcmp(out_p[i], oracle.data(), wl) == 0);
                }
            };

            // (1) Ample scratch (>= 557,056 B): ep1 reclaims epoch_dual_ -> ep0 tail 0-scratch
            //     batch replay MUST fail!
            {
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, nt, FountainCachePolicy::NoDfs));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                std::fill(out_buf.begin(), out_buf.end(), uint8_t{0xA5u});
                REQUIRE(enc.emit_repair_batch(r_cross, 32u, out_p.data(), sc, pf) == Status::Ok);
                check_all_32_oracle(enc.polynomial_planes());
                REQUIRE(enc.emit_repair_batch(r_cross, 16u, replay_p.data(), zero_scr, pf) ==
                        Status::WorkspaceTooSmall);
            }

            // (2) Tight scratch (524,288 B full-row Path C AND 262,144 B tiled Path C):
            //     ep1 falls back to Path C without reclaiming -> ep0 tail 0-scratch batch replay
            //     MUST succeed and match all 16 scalar oracle outputs!
            for (size_t tight_cap : {half_blk_bytes, half_tile_bytes}) {
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs));
                void* tight_raw = aligned_alloc_bytes(tight_cap, kWorkspaceAlignment);
                REQUIRE(tight_raw != nullptr);
                {
                    Workspace tight_sc = Workspace::from_external(tight_raw, tight_cap);
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                    // Bitwise-invert every destination byte so even 1 skipped byte fails oracle!
                    for (uint8_t& b : out_buf) b ^= uint8_t{0xFFu};
                    REQUIRE(enc.emit_repair_batch(r_cross, 32u, out_p.data(), tight_sc, pf) ==
                            Status::Ok);
                    const ConstQuarterPlaneView poly = enc.polynomial_planes();
                    check_all_32_oracle(poly);

                    for (size_t i = 0u; i < replay_buf.size(); ++i) {
                        replay_buf[i] = static_cast<uint8_t>(out_buf[i] ^ uint8_t{0xFFu});
                    }
                    REQUIRE(enc.emit_repair_batch(r_cross, 16u, replay_p.data(), zero_scr, pf) ==
                            Status::Ok);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, 65520u + i,
                                                     oracle.data());
                        REQUIRE(std::memcmp(replay_p[i], oracle.data(), wl) == 0);
                    }
                }
                aligned_free_bytes(tight_raw);
            }

            // (3) Under-minimum scratch (< 262,144 B AND 1B-misaligned 262,144 B):
            //     whole-call atomic rejection -> canaries intact, emitted_repairs() unchanged,
            //     and previously primed ep0 leaf still replays with zero_scr!
            {
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs));
                Workspace prime_sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, nt, FountainCachePolicy::NoDfs));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                std::vector<uint8_t> prime_buf(256u * wl);
                std::vector<uint8_t*> prime_p(256u);
                for (uint32_t i = 0u; i < 256u; ++i) prime_p[i] = prime_buf.data() + i * wl;
                REQUIRE(enc.emit_repair_batch(0u, 256u, prime_p.data(), prime_sc, pf) ==
                        Status::Ok);
                REQUIRE(enc.emitted_repairs() == 256u);

                void* small_raw = aligned_alloc_bytes(half_tile_bytes + 1u, kWorkspaceAlignment);
                REQUIRE(small_raw != nullptr);
                {
                    // Case A: exact -1 B
                    Workspace under_sc =
                        Workspace::from_external(small_raw, half_tile_bytes - 1u);
                    std::fill(out_buf.begin(), out_buf.end(), uint8_t{0xA5u});
                    REQUIRE(enc.emit_repair_batch(r_cross, 32u, out_p.data(), under_sc, pf) ==
                            Status::WorkspaceTooSmall);
                    for (uint8_t b : out_buf) REQUIRE(b == uint8_t{0xA5u});
                    REQUIRE(enc.emitted_repairs() == 256u);

                    // Case B: 1B-misaligned (raw remaining() == half_tile_bytes, aligned < it)
                    Workspace mis_sc = Workspace::from_external(small_raw, half_tile_bytes + 1u);
                    REQUIRE(mis_sc.alloc_bytes(1u, 1u) != nullptr);
                    REQUIRE(mis_sc.remaining() == half_tile_bytes);
                    std::fill(out_buf.begin(), out_buf.end(), uint8_t{0xA5u});
                    REQUIRE(enc.emit_repair_batch(r_cross, 32u, out_p.data(), mis_sc, pf) ==
                            Status::WorkspaceTooSmall);
                    for (uint8_t b : out_buf) REQUIRE(b == uint8_t{0xA5u});
                    REQUIRE(enc.emitted_repairs() == 256u);
                    REQUIRE(mis_sc.used() == 1u);
                    REQUIRE(mis_sc.high_water_mark() == 1u);

                    // Prior ep0 residency preserved!
                    std::fill(replay_buf.begin(), replay_buf.end(), uint8_t{0u});
                    REQUIRE(enc.emit_repair_batch(0u, 16u, replay_p.data(), zero_scr, pf) ==
                            Status::Ok);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + i, oracle.data());
                        REQUIRE(std::memcmp(replay_p[i], oracle.data(), wl) == 0);
                    }
                }
                aligned_free_bytes(small_raw);
            }
        }
    }

    // 21e. Lifecycle polish: move-construct, move-assign, and same-instance `encode_block`
    //      re-encode (without `reset()`) while a borrowed NoDfs epoch-0 Pair6 leaf is live.
    {
        const uint32_t K = 1024u, T = 1024u, log_t = 10u;
        const size_t S = 1409u;
        const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
        BlockFixture fx1, fx2;
        fx1.init(K, S, 0x21E11024ull);
        fx2.init(K, S, 0x21E21024ull);

        Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
        Workspace sc(FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, FountainCachePolicy::NoDfs));
        FountainEncoder enc1;
        REQUIRE(enc1.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
        REQUIRE(enc1.encode_block(fx1.src_ptrs.data()) == Status::Ok);

        std::vector<uint8_t> bbuf(16u * wl), got(wl), oracle(wl);
        std::vector<uint8_t*> bptrs(16u);
        for (uint32_t i = 0u; i < 16u; ++i) bptrs[i] = bbuf.data() + i * wl;

        // Warm borrowed ep0 Pair6 leaf 0 on Block 1.
        REQUIRE(enc1.emit_repair_batch(0u, 16u, bptrs.data(), sc) == Status::Ok);

        // Move-construct preserves live borrowed ep0 leaf (0-scratch hit matches Block 1).
        FountainEncoder enc2(std::move(enc1));
        REQUIRE(enc2.emit_repair(199u, got.data(), zero_scr) == Status::Ok);
        eval_poly_direct_gf32_oracle(enc2.polynomial_planes(), K, T, log_t, S, T + 199u,
                                     oracle.data());
        REQUIRE(std::memcmp(got.data(), oracle.data(), wl) == 0);
        const std::vector<uint8_t> block1_199 = got;

        // Move-assign preserves live borrowed ep0 leaf (0-scratch hit matches Block 1).
        FountainEncoder enc3;
        enc3 = std::move(enc2);
        REQUIRE(enc3.emit_repair(200u, got.data(), zero_scr) == Status::Ok);
        eval_poly_direct_gf32_oracle(enc3.polynomial_planes(), K, T, log_t, S, T + 200u,
                                     oracle.data());
        REQUIRE(std::memcmp(got.data(), oracle.data(), wl) == 0);

        // Same-instance Block 2 encode_block() without reset() MUST invalidate Block-1 borrowed
        // leaf (0-scratch fails) and match an independent fresh Block-2 encoder (distinct from B1)!
        Workspace ws_ref(FountainEncoder::required_workspace_bytes(
            K, S, FountainCachePolicy::Full));
        Workspace sc_ref(FountainEncoder::required_emit_scratch_bytes(
            K, S, 1u, FountainCachePolicy::Full));
        FountainEncoder enc_b2_ref;
        REQUIRE(enc_b2_ref.reset(K, S, ws_ref, FountainCachePolicy::Full) == Status::Ok);
        REQUIRE(enc_b2_ref.encode_block(fx2.src_ptrs.data()) == Status::Ok);
        std::vector<uint8_t> block2_ref_199(wl);
        REQUIRE(enc_b2_ref.emit_repair(199u, block2_ref_199.data(), sc_ref) == Status::Ok);
        REQUIRE(std::memcmp(block2_ref_199.data(), block1_199.data(), wl) != 0);

        REQUIRE(enc3.encode_block(fx2.src_ptrs.data()) == Status::Ok);
        REQUIRE(enc3.emit_repair(199u, got.data(), zero_scr) == Status::WorkspaceTooSmall);
        sc.reset();
        REQUIRE(enc3.emit_repair_batch(0u, 16u, bptrs.data(), sc) == Status::Ok);
        std::fill(got.begin(), got.end(), uint8_t{0xA5u});
        REQUIRE(enc3.emit_repair(199u, got.data(), zero_scr) == Status::Ok);
        REQUIRE(std::memcmp(got.data(), block1_199.data(), wl) != 0);
        REQUIRE(std::memcmp(got.data(), block2_ref_199.data(), wl) == 0);
        eval_poly_direct_gf32_oracle(enc3.polynomial_planes(), K, T, log_t, S, T + 199u,
                                     oracle.data());
        REQUIRE(std::memcmp(got.data(), oracle.data(), wl) == 0);
    }
}

// ============================================================================
// Test 22: Wave C-2.5 Track W-1 — Cand 1b/1d Zero-Scratch eval_point,
//          Cand P5 <=16-Row Streaming Subcoset Fill, & Cand 2 ParallelForFn
// ============================================================================

// Direct 4-quarter-plane novel-basis GF(2^32) oracle (`o0..o3` are exact `L`-byte planes
// including padded Tier-8 tail bytes, and `out_wire` is exact packed `wire_len` bytes).
static void eval_poly_direct_planes_oracle(const serval::ConstQuarterPlaneView& poly,
                                           uint32_t T,
                                           uint32_t log_t,
                                           size_t S,
                                           uint32_t coord,
                                           std::vector<uint8_t>& o0,
                                           std::vector<uint8_t>& o1,
                                           std::vector<uint8_t>& o2,
                                           std::vector<uint8_t>& o3,
                                           uint8_t* out_wire) {
    using namespace serval;
    const size_t L = poly.plane_bytes;
    const size_t stride = poly.stride_bytes;
    const size_t wire_len =
        (tier_for_coord(coord) == Tier::Tier8 && T <= 256u) ? S : align_up(S, size_t{4u});
    const auto& tbl = gf16_log_exp_tables();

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

    o0.assign(L, uint8_t{0u});
    o1.assign(L, uint8_t{0u});
    o2.assign(L, uint8_t{0u});
    o3.assign(L, uint8_t{0u});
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
            o0[c] ^= static_cast<uint8_t>(prod & 0xFFu);
            o1[c] ^= static_cast<uint8_t>((prod >> 8u) & 0xFFu);
            o2[c] ^= static_cast<uint8_t>((prod >> 16u) & 0xFFu);
            o3[c] ^= static_cast<uint8_t>((prod >> 24u) & 0xFFu);
        }
    }
    if (out_wire != nullptr) {
        fountain_pack_from_planes(o0.data(), o1.data(), o2.data(), o3.data(), S, wire_len,
                                  out_wire);
    }
}

void test_wave_c25_w1_eval_point_p5_and_cand2() {
    using namespace serval;
    std::printf("[Test 22] Wave C-2.5 Track W-1: Cand 1b/1d eval_point, Cand P5 & Cand 2 ParallelForFn...\n");

#if defined(__x86_64__) && !defined(__ILP32__)
    static_assert(sizeof(FountainEncoder) == 320u,
                  "Track W-1 MUST preserve sizeof(FountainEncoder) == 320 B on x86-64 LP64");
    static_assert(sizeof(FountainConfig) == 48u, "FountainConfig LP64 ABI size");
    static_assert(sizeof(FountainDecoder) == 128u, "FountainDecoder LP64 ABI size");
    REQUIRE(sizeof(FountainEncoder) == 320u);
#endif
    static_assert(sizeof(FountainDecodeStats) == 32u, "FountainDecodeStats ABI size");

    ThreadPool pool3(3u);
    ThreadPool pool4(4u);
    ThreadPool pool8(8u);
    ThreadPool pool16(16u);
    const ParallelForFn pf4 = pool4.parallel_for_fn();
    Workspace zero_scr;

    // Host-portability predicate: GFNI ISAs take zero-scratch Track W-1 on 1T/MT `eval_point`,
    // MT / shortened-1d `P5_planes`, and `epoch_dual_` (`eff_rows <= 2048` / low-offset / MT).
    const bool zero_hwm_ep_host =
        (active_isa() == IsaLevel::Avx512Gfni) || (active_isa() == IsaLevel::Avx2Gfni);

    auto poison_wire = [](std::vector<uint8_t>& dst, const uint8_t* oracle_wire, size_t wl,
                          uint8_t canary) noexcept {
        for (size_t i = 0u; i < wl; ++i) {
            dst[i] = static_cast<uint8_t>(oracle_wire[i] ^ uint8_t{0xFFu});
        }
        for (size_t i = wl; i < dst.size(); ++i) {
            dst[i] = canary;
        }
    };
    auto check_wire_and_canary = [](const std::vector<uint8_t>& dst, const uint8_t* oracle_wire,
                                    size_t wl, uint8_t canary) noexcept {
        REQUIRE(std::memcmp(dst.data(), oracle_wire, wl) == 0);
        for (size_t i = wl; i < dst.size(); ++i) {
            REQUIRE(dst[i] == canary);
        }
    };
    auto poison_planes = [](std::vector<uint8_t>& p0, std::vector<uint8_t>& p1,
                            std::vector<uint8_t>& p2, std::vector<uint8_t>& p3,
                            const std::vector<uint8_t>& o0, const std::vector<uint8_t>& o1,
                            const std::vector<uint8_t>& o2,
                            const std::vector<uint8_t>& o3) noexcept {
        for (size_t i = 0u; i < o0.size(); ++i) {
            p0[i] = static_cast<uint8_t>(o0[i] ^ uint8_t{0xFFu});
            p1[i] = static_cast<uint8_t>(o1[i] ^ uint8_t{0xFFu});
            p2[i] = static_cast<uint8_t>(o2[i] ^ uint8_t{0xFFu});
            p3[i] = static_cast<uint8_t>(o3[i] ^ uint8_t{0xFFu});
        }
    };
    auto check_planes = [](const std::vector<uint8_t>& p0, const std::vector<uint8_t>& p1,
                           const std::vector<uint8_t>& p2, const std::vector<uint8_t>& p3,
                           const std::vector<uint8_t>& o0, const std::vector<uint8_t>& o1,
                           const std::vector<uint8_t>& o2,
                           const std::vector<uint8_t>& o3) noexcept {
        REQUIRE(std::memcmp(p0.data(), o0.data(), o0.size()) == 0);
        REQUIRE(std::memcmp(p1.data(), o1.data(), o1.size()) == 0);
        REQUIRE(std::memcmp(p2.data(), o2.data(), o2.size()) == 0);
        REQUIRE(std::memcmp(p3.data(), o3.data(), o3.size()) == 0);
    };

    // ------------------------------------------------------------------------
    // 22a. Cand 1b & Cand 1d: Zero-scratch single-point evaluation across all
    //      3 tiers, endpoints K={1,2,3,4,5}, dyadic & shortened K (incl. q=1,
    //      q=0 K=16385, shortened Tier-8 L2 blocked q<m & q>=m, and q=13>12
    //      fallback K=12289), odd-S tail canaries, per-byte complement poison,
    //      direct 4*L plane checks, aligned preflight, and unsorted/interleaved
    //      emit_repair_set singleton blocks + duplicates across const & mutable!
    // ------------------------------------------------------------------------
    {
        struct Case1bd {
            uint32_t K;
            size_t S;
        };
        const Case1bd cases[] = {
            {1u, 1u},       {1u, 13u},      {2u, 3u},       {3u, 13u},
            {4u, 13u},      {5u, 64u},      {128u, 13u},    {129u, 13u},
            {256u, 353u},   {66u, 8193u},   {96u, 8193u},  // Tier-8 shortened L2 (q=1<m & q=5>=m)
            {1024u, 1409u}, {1025u, 1409u}, {1026u, 353u}, // q=1 shortened!
            {1280u, 353u},  {1536u, 1409u}, {128u, 4097u},  {256u, 16385u},
            {8193u, 64u},   {12288u, 64u},  {12289u, 64u}, // K=12289: T=16384, q=13 > 12 -> full fallback!
            {16385u, 64u},                                 // K=16385: T=32768, q=0 shortened!
        };

        for (const Case1bd& tc : cases) {
            const uint32_t K = tc.K;
            const size_t S = tc.S;
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t log_t = floor_log2(T);
            const size_t L = quarter_plane_bytes(S);
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            const uint32_t max_r = FountainEncoder::max_repair_count(K);

            BlockFixture fx;
            fx.init(K, S, 0x22A00000ull ^ (uint64_t(K) << 16u) ^ S);

            FountainConfig cfg_nc{};
            cfg_nc.single_emit_cache_rows = 0u;

            Workspace ws_min(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::Minimal));
            Workspace ws_full_nc(FountainEncoder::required_workspace_bytes(
                K, S, cfg_nc, FountainCachePolicy::Full));
            FountainEncoder enc_min, enc_full_nc;
            REQUIRE(enc_min.reset(K, S, ws_min, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_full_nc.reset(K, S, ws_full_nc, cfg_nc, FountainCachePolicy::Full) ==
                    Status::Ok);
            REQUIRE(enc_min.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            REQUIRE(enc_full_nc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc_min.polynomial_planes();

            const size_t sc_bytes = std::max(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full),
                FountainEncoder::required_emit_set_scratch_bytes(K, S, 12u, 1u));
            Workspace sc(64u + sc_bytes);
            REQUIRE(sc.alloc_bytes(64u, 64u) != nullptr);
            const size_t emark = sc.used();
            const Workspace::Mark emark_m = sc.mark();

            std::vector<uint32_t> probe_coords;
            if (T < 256u) {
                probe_coords.push_back(T);
                probe_coords.push_back(255u);
            }
            if (T < 65536u) {
                probe_coords.push_back(std::max<uint32_t>(T, 256u));
                probe_coords.push_back(std::max<uint32_t>(T, 65535u));
            }
            probe_coords.push_back(std::max<uint32_t>(T, 65536u));
            probe_coords.push_back(std::max<uint32_t>(T, 0x00051237u));
            probe_coords.push_back(std::max<uint32_t>(T, 0x12345679u));
            probe_coords.push_back(0xFFFFFFFFu);

            std::vector<uint8_t> got(wl_max + 8u, uint8_t{0xC3u});
            std::vector<uint8_t> oracle(wl_max, uint8_t{0u});
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            for (uint32_t coord : probe_coords) {
                const uint32_t ridx = coord - T;
                REQUIRE(ridx < max_r);
                const size_t wl = FountainEncoder::packet_wire_bytes(S, K, K + ridx);
                const bool is_tier8 = (T <= 256u) && (coord < 256u);
                if (is_tier8) {
                    REQUIRE(wl == S);
                } else {
                    REQUIRE(wl == align_up(S, size_t{4u}));
                }
                eval_poly_direct_planes_oracle(poly, T, log_t, S, coord, o0, o1, o2, o3,
                                               oracle.data());

                // K == 1 (T == 1): MUST succeed with zero_scr on wire & planes (mutable & const)!
                if (K == 1u) {
                    poison_wire(got, oracle.data(), wl, uint8_t{0x71u});
                    size_t wb0 = size_t{0xDEADBEEFull};
                    REQUIRE(enc_min.emit_repair(ridx, got.data(), zero_scr, &wb0) == Status::Ok);
                    REQUIRE(wb0 == wl);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x71u});

                    poison_wire(got, oracle.data(), wl, uint8_t{0x72u});
                    wb0 = size_t{0xDEADBEEFull};
                    REQUIRE(std::as_const(enc_full_nc).emit_repair(ridx, got.data(), zero_scr, &wb0) ==
                            Status::Ok);
                    REQUIRE(wb0 == wl);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x72u});

                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(enc_min.emit_repair_planes(ridx, qv, zero_scr) == Status::Ok);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(std::as_const(enc_full_nc).emit_repair_planes(ridx, qv, zero_scr) ==
                            Status::Ok);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    continue;
                }

                // (1) Mutable Minimal emit_repair (with Tier-8 odd-S tail canary!)
                poison_wire(got, oracle.data(), wl, uint8_t{0xC3u});
                size_t wb = size_t{0xDEADBEEFull};
                sc.rewind(emark_m);
                REQUIRE(enc_min.emit_repair(ridx, got.data(), sc, &wb) == Status::Ok);
                REQUIRE(wb == wl);
                REQUIRE(sc.used() == emark);
                if (zero_hwm_ep_host) {
                    REQUIRE(sc.high_water_mark() == emark);
                }
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xC3u});

                // (2) Mutable Full (cache_rows=0) emit_repair
                poison_wire(got, oracle.data(), wl, uint8_t{0x5Au});
                wb = size_t{0xDEADBEEFull};
                sc.rewind(emark_m);
                REQUIRE(enc_full_nc.emit_repair(ridx, got.data(), sc, &wb) == Status::Ok);
                REQUIRE(wb == wl);
                REQUIRE(sc.used() == emark);
                if (zero_hwm_ep_host) {
                    REQUIRE(sc.high_water_mark() == emark);
                }
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x5Au});

                // (3) const emit_repair (ByteSpan)
                poison_wire(got, oracle.data(), wl, uint8_t{0x3Cu});
                wb = size_t{0xDEADBEEFull};
                sc.rewind(emark_m);
                REQUIRE(std::as_const(enc_full_nc)
                            .emit_repair(ridx, ByteSpan{got.data(), wl}, sc, &wb) == Status::Ok);
                REQUIRE(wb == wl);
                REQUIRE(sc.used() == emark);
                if (zero_hwm_ep_host) {
                    REQUIRE(sc.high_water_mark() == emark);
                }
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x3Cu});

                // (4) Mutable Minimal & const emit_repair_planes (verify ALL 4*L plane bytes directly!)
                poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                sc.rewind(emark_m);
                REQUIRE(enc_min.emit_repair_planes(ridx, qv, sc) == Status::Ok);
                REQUIRE(sc.used() == emark);
                if (zero_hwm_ep_host) {
                    REQUIRE(sc.high_water_mark() == emark);
                }
                check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

                poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                sc.rewind(emark_m);
                REQUIRE(std::as_const(enc_full_nc).emit_repair_planes(ridx, qv, sc) == Status::Ok);
                REQUIRE(sc.used() == emark);
                if (zero_hwm_ep_host) {
                    REQUIRE(sc.high_water_mark() == emark);
                }
                check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            }

            // (5) Unsorted/interleaved emit_repair_set with singleton blocks + separated duplicates
            //     across BOTH const (verifying immutability!) and mutable (verifying emitted_repairs()!).
            if (T >= 4u) {
                std::vector<uint32_t> set_r;
                const uint32_t r_t3a = std::max<uint32_t>(T, 0x00030000u) + 7u - T;
                const uint32_t r_t3max = 0xFFFFFFFFu - T;
                set_r.push_back(r_t3max);
                if (T < 65536u) {
                    set_r.push_back(std::max<uint32_t>(T, 256u) + 3u - T);
                }
                set_r.push_back(r_t3a);
                if (T < 256u) {
                    set_r.push_back(0u);
                }
                set_r.push_back(r_t3a);  // separated duplicate of Tier-32 singleton
                if (T < 256u) {
                    set_r.push_back(0u);  // separated duplicate of Tier-8 singleton
                }
                set_r.push_back(r_t3max);  // separated duplicate of max-horizon Tier-32

                const uint32_t nset = static_cast<uint32_t>(set_r.size());
                std::vector<std::vector<uint8_t>> oracles(nset, std::vector<uint8_t>(wl_max));
                std::vector<size_t> wls(nset);
                for (uint32_t i = 0u; i < nset; ++i) {
                    const uint32_t c = T + set_r[i];
                    wls[i] = FountainEncoder::packet_wire_bytes(S, K, K + set_r[i]);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracles[i].data());
                }

                std::vector<std::vector<uint8_t>> sbufs(nset, std::vector<uint8_t>(wl_max + 8u));
                std::vector<uint8_t*> sptrs(nset);
                for (uint32_t i = 0u; i < nset; ++i) {
                    sptrs[i] = sbufs[i].data();
                    poison_wire(sbufs[i], oracles[i].data(), wls[i],
                                static_cast<uint8_t>(0xA0u + i));
                }

                // const overload: caller order + odd-S canaries + const immutability!
                const uint64_t emitted_before_const = enc_full_nc.emitted_repairs();
                const Tier tier_before_const = enc_full_nc.active_tier();
                sc.rewind(emark_m);
                REQUIRE(std::as_const(enc_full_nc)
                            .emit_repair_set(set_r.data(), nset, sptrs.data(), sc) == Status::Ok);
                REQUIRE(enc_full_nc.emitted_repairs() == emitted_before_const);
                REQUIRE(enc_full_nc.active_tier() == tier_before_const);
                for (uint32_t i = 0u; i < nset; ++i) {
                    check_wire_and_canary(sbufs[i], oracles[i].data(), wls[i],
                                          static_cast<uint8_t>(0xA0u + i));
                }

                // mutable overload: caller order + odd-S canaries + emitted_repairs() += nset!
                for (uint32_t i = 0u; i < nset; ++i) {
                    poison_wire(sbufs[i], oracles[i].data(), wls[i],
                                static_cast<uint8_t>(0xB0u + i));
                }
                const uint64_t emitted_before_mut = enc_min.emitted_repairs();
                sc.rewind(emark_m);
                REQUIRE(enc_min.emit_repair_set(set_r.data(), nset, sptrs.data(), sc) ==
                        Status::Ok);
                REQUIRE(enc_min.emitted_repairs() == emitted_before_mut + nset);
                for (uint32_t i = 0u; i < nset; ++i) {
                    check_wire_and_canary(sbufs[i], oracles[i].data(), wls[i],
                                          static_cast<uint8_t>(0xB0u + i));
                }
            }
        }

        // Dedicated emit_repair_set singleton column-slab & tight-scratch test exercising
        // branch 1b `emit_group_slab_direct` `uniq_count == 1` across Tier 8, Tier 16, Tier 32!
        {
            const uint32_t K = 128u, T = 128u, log_t = 7u;
            const size_t S = 8193u;  // L=2049 -> ColumnSlab256, 5 slabs >= 4T -> branch 1b!
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x22A58193ull);
            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;
            Workspace ws(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            // Unsorted cross-tier singletons + separated duplicates across Tier 8, 16, 32.
            const uint32_t set_r[5] = {
                0x00030005u - T,  // Tier 32 singleton
                259u - T,         // Tier 16 singleton
                0u,               // Tier 8 singleton (coord 128, odd S canary!)
                0x00030005u - T,  // duplicate Tier 32
                0u,               // duplicate Tier 8
            };
            std::vector<std::vector<uint8_t>> oracles(5u, std::vector<uint8_t>(wl_max));
            std::vector<size_t> wls(5u);
            for (uint32_t i = 0u; i < 5u; ++i) {
                wls[i] = FountainEncoder::packet_wire_bytes(S, K, K + set_r[i]);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + set_r[i], oracles[i].data());
            }
            std::vector<std::vector<uint8_t>> bufs(5u, std::vector<uint8_t>(wl_max + 8u));
            uint8_t* ptrs[5] = {bufs[0].data(), bufs[1].data(), bufs[2].data(), bufs[3].data(),
                                bufs[4].data()};

            // (a) Per-group column-slab parallel fastpath (branch 1b: exact 3 dispatches for
            //     Tier 8, Tier 16, Tier 32 -> proves `emit_group_slab_direct` `uniq_count==1`!)
            {
                Workspace sc_par(FountainEncoder::required_emit_set_scratch_bytes(K, S, 5u, 4u));
                for (uint32_t i = 0u; i < 5u; ++i) {
                    poison_wire(bufs[i], oracles[i].data(), wls[i],
                                static_cast<uint8_t>(0xD0u + i));
                }
                ObservingParallelFor obs_set{&pool4, 4u};
                REQUIRE(std::as_const(enc).emit_repair_set(set_r, 5u, ptrs, sc_par,
                                                           obs_set.fn()) == Status::Ok);
                REQUIRE(obs_set.calls.load(std::memory_order_relaxed) == 3u);
                REQUIRE(obs_set.min_count.load(std::memory_order_relaxed) == 4u);
                REQUIRE(obs_set.max_count.load(std::memory_order_relaxed) == 4u);
                for (uint32_t i = 0u; i < 5u; ++i) {
                    check_wire_and_canary(bufs[i], oracles[i].data(), wls[i],
                                          static_cast<uint8_t>(0xD0u + i));
                }
            }
            // (b) Tight-scratch low-memory fallback (fits min_half_overall, < fastpath work_buf!)
            {
                // Metadata ~5 * 44 B + alignment + T/2 * 64 * 4 = 16 KiB + metadata -> 24 KiB fits
                // low-scratch fallback while forcing fast_path_ok/rem check to take low-scratch path!
                const size_t tight_sz = size_t{24u} * size_t{1024u};
                Workspace sc_tight(tight_sz);
                for (uint32_t i = 0u; i < 5u; ++i) {
                    poison_wire(bufs[i], oracles[i].data(), wls[i],
                                static_cast<uint8_t>(0xE0u + i));
                }
                REQUIRE(std::as_const(enc).emit_repair_set(set_r, 5u, ptrs, sc_tight) ==
                        Status::Ok);
                for (uint32_t i = 0u; i < 5u; ++i) {
                    check_wire_and_canary(bufs[i], oracles[i].data(), wls[i],
                                          static_cast<uint8_t>(0xE0u + i));
                }
            }
        }

        // Branch-equivalent alignment-aware scratch rejection (-1B & N+1 misaligned) + kEncDiagMinimalTiled
        {
            const uint32_t K = 1025u, T = 2048u, log_t = 11u;
            const size_t S = 1409u;
            const size_t rs = fountain_plane_row_stride(S);
            const size_t w_tile = 256u;
            REQUIRE(w_tile < rs);
            const size_t min_tiled = size_t{4u} * static_cast<size_t>(T >> 1u) * w_tile;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x22A11025ull);
            Workspace ws_min(FountainEncoder::required_workspace_bytes(
                K, S, FountainCachePolicy::Minimal));
            FountainEncoder enc_min;
            REQUIRE(enc_min.reset(K, S, ws_min, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_min.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);

            std::vector<uint8_t> oracle(wl);
            eval_poly_direct_gf32_oracle(enc_min.polynomial_planes(), K, T, log_t, S, T + 5u,
                                         oracle.data());

            void* const backing = aligned_alloc_bytes(min_tiled + kWorkspaceAlignment, kWorkspaceAlignment);
            REQUIRE(backing != nullptr);
            std::vector<uint8_t> out(wl + 8u, uint8_t{0xA5u});

            // Exact -1 B -> WorkspaceTooSmall, output untouched, HWM == 0.
            Workspace under = Workspace::from_external(backing, min_tiled - 1u);
            REQUIRE(enc_min.emit_repair(5u, out.data(), under) == Status::WorkspaceTooSmall);
            for (uint8_t b : out) REQUIRE(b == uint8_t{0xA5u});
            REQUIRE(under.high_water_mark() == 0u);

            // Nonzero-mark 1B-misaligned (N + 1 with 1B used -> raw remaining == N, aligned < N).
            Workspace mis = Workspace::from_external(backing, min_tiled + 1u);
            REQUIRE(mis.alloc_bytes(1u, 1u) != nullptr);
            REQUIRE(mis.remaining() == min_tiled);
            REQUIRE(std::as_const(enc_min).emit_repair(5u, out.data(), mis) ==
                    Status::WorkspaceTooSmall);
            for (uint8_t b : out) REQUIRE(b == uint8_t{0xA5u});
            REQUIRE(mis.high_water_mark() == 1u);

            // Exact aligned fit (N + 64 with 1B used) -> Ok, output bit-exact, kEncDiagMinimalTiled incremented!
            Workspace exact = Workspace::from_external(backing, min_tiled + kWorkspaceAlignment);
            REQUIRE(exact.alloc_bytes(1u, 1u) != nullptr);
            poison_wire(out, oracle.data(), wl, uint8_t{0x4Cu});
            size_t wb_ex = size_t{0xDEADBEEFull};
            {
                ScopedEncDiag diag;
                REQUIRE(std::as_const(enc_min).emit_repair(5u, out.data(), exact, &wb_ex) ==
                        Status::Ok);
                REQUIRE(wb_ex == wl);
                REQUIRE(exact.used() == 1u);
                if (zero_hwm_ep_host) {
                    REQUIRE(exact.high_water_mark() == 1u);
                }
                check_wire_and_canary(out, oracle.data(), wl, uint8_t{0x4Cu});
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagMinimalTiled) == 1u);
            }
            aligned_free_bytes(backing);
        }
    }

    // ------------------------------------------------------------------------
    // 22b. Cand P5: <=16-row zero-scratch subcoset fill, 1d+P5 gating (c_log <= q
    //      vs c_log > q trap!), cache_rows_ in {1, 4, 8, 16, 32, 64}, cold-result
    //      verification BEFORE replay, warm epoch_dual_ (both dual_only < tiled
    //      AND L=321 with kEncDiagMinimalTiled==0, z16==0 zero-weight block skip,
    //      and >1 MiB nonzero-shift blocked), plus wide Tier-8 blocked GF8 P5!
    // ------------------------------------------------------------------------
    {
        // (1) K = 16385, S = 1409 (T = 32768, q = 0 < c_log = 4 -> mandatory full fallback!).
        //     Verify cold emit_repair & emit_repair_planes BEFORE replay, then all 16 rows hit zero_scr!
        {
            const uint32_t K = 16385u, T = 32768u, log_t = 15u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            const size_t L = quarter_plane_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x22B16385ull);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
            Workspace sc(64u + FountainEncoder::required_emit_scratch_bytes(
                                   K, S, 1u, FountainCachePolicy::NoDfs));
            REQUIRE(sc.alloc_bytes(64u, 64u) != nullptr);
            const size_t emark = sc.used();

            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> got(wl + 8u), oracle(wl);
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            // Cold Tier-2 fill at repair 0: verify cold output BEFORE zero_scr replay!
            eval_poly_direct_planes_oracle(poly, T, log_t, S, T, o0, o1, o2, o3, oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0x21u});
            size_t wb = size_t{0xDEADBEEFull};
            REQUIRE(enc.emit_repair(0u, got.data(), sc, &wb, pf4) == Status::Ok);
            REQUIRE(wb == wl);
            REQUIRE(sc.used() == emark);
            if (zero_hwm_ep_host) {
                REQUIRE(sc.high_water_mark() == emark);
            }
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x21u});

            for (uint32_t j = 0u; j < 16u; ++j) {
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + j, oracle.data());
                poison_wire(got, oracle.data(), wl, uint8_t{0x22u});
                REQUIRE(enc.emit_repair(j, got.data(), zero_scr) == Status::Ok);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x22u});
            }

            // Cold Tier-3 high-epoch fill via emit_repair_planes: verify cold planes BEFORE replay!
            const uint32_t r_hi = 0x12348000u - T;
            eval_poly_direct_planes_oracle(poly, T, log_t, S, T + r_hi, o0, o1, o2, o3,
                                           oracle.data());
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(enc.emit_repair_planes(r_hi, qv, sc, pf4) == Status::Ok);
            REQUIRE(sc.used() == emark);
            if (zero_hwm_ep_host) {
                REQUIRE(sc.high_water_mark() == emark);
            }
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

            for (uint32_t j = 0u; j < 16u; ++j) {
                eval_poly_direct_planes_oracle(poly, T, log_t, S, T + r_hi + j, o0, o1, o2, o3,
                                               oracle.data());
                poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                REQUIRE(enc.emit_repair_planes(r_hi + j, qv, zero_scr) == Status::Ok);
                check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            }
        }

        // (2) Gated 1d+P5 boundary sweep + cache_rows in {32, 64} non-zero scratch fallback proof!
        {
            struct P5CfgCase {
                uint32_t K;
                uint32_t cache_rows;
                bool expect_zero_hwm;
            };
            const P5CfgCase p5_cases[] = {
                {1028u, 4u, true},   {1028u, 16u, true}, {1040u, 16u, true},
                {2064u, 16u, true},  {3072u, 16u, true},
                {1024u, 1u, true},   {1024u, 8u, true},  {1024u, 32u, false},
                {1024u, 64u, false},
            };
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            const size_t L = quarter_plane_bytes(S);
            std::vector<uint8_t> got(wl + 8u), oracle(wl);
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            for (const P5CfgCase& tc : p5_cases) {
                const uint32_t T = FountainEncoder::domain_size(tc.K);
                const uint32_t log_t = floor_log2(T);
                BlockFixture fx;
                fx.init(tc.K, S, 0x22B20000ull ^ (uint64_t(tc.K) << 8u) ^ tc.cache_rows);

                FountainConfig cfg{};
                cfg.single_emit_cache_rows = tc.cache_rows;
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    tc.K, S, cfg, FountainCachePolicy::Full));
                FountainEncoder enc;
                REQUIRE(enc.reset(tc.K, S, ws, cfg, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                const size_t sc_cap = 64u + FountainEncoder::required_emit_scratch_bytes(
                                                tc.K, S, 1u, FountainCachePolicy::Full);

                // Non-zero sub_offset cold miss in Tier 2 (fresh scratch so HWM is exact!).
                {
                    Workspace sc_t2(sc_cap);
                    REQUIRE(sc_t2.alloc_bytes(64u, 64u) != nullptr);
                    const size_t emark = sc_t2.used();
                    const uint32_t base_r_t2 = tc.cache_rows;
                    eval_poly_direct_planes_oracle(poly, T, log_t, S, T + base_r_t2, o0, o1, o2, o3,
                                                   oracle.data());
                    poison_wire(got, oracle.data(), wl, uint8_t{0x31u});
                    size_t wb = size_t{0xDEADBEEFull};
                    REQUIRE(enc.emit_repair(base_r_t2, got.data(), sc_t2, &wb, pf4) == Status::Ok);
                    REQUIRE(wb == wl);
                    REQUIRE(sc_t2.used() == emark);
                    if (tc.expect_zero_hwm) {
                        if (zero_hwm_ep_host) {
                            REQUIRE(sc_t2.high_water_mark() == emark);
                        }
                    } else {
                        // cache_rows in {32, 64} MUST take legacy fft_subcoset scratch fallback!
                        REQUIRE(sc_t2.high_water_mark() > emark);
                    }
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x31u});

                    for (uint32_t j = 0u; j < tc.cache_rows; ++j) {
                        eval_poly_direct_gf32_oracle(poly, tc.K, T, log_t, S, T + base_r_t2 + j,
                                                     oracle.data());
                        poison_wire(got, oracle.data(), wl, uint8_t{0x32u});
                        REQUIRE(enc.emit_repair(base_r_t2 + j, got.data(), zero_scr) == Status::Ok);
                        check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x32u});
                    }
                }

                // Cold miss in Tier 3 high-epoch via emit_repair_planes (fresh scratch!).
                {
                    Workspace sc_t3(sc_cap);
                    REQUIRE(sc_t3.alloc_bytes(64u, 64u) != nullptr);
                    const size_t emark = sc_t3.used();
                    const uint32_t base_c_t3 = 0x00420000u + 3u * tc.cache_rows;
                    const uint32_t base_r_t3 = base_c_t3 - T;
                    eval_poly_direct_planes_oracle(poly, T, log_t, S, base_c_t3, o0, o1, o2, o3,
                                                   oracle.data());
                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(enc.emit_repair_planes(base_r_t3, qv, sc_t3, pf4) == Status::Ok);
                    REQUIRE(sc_t3.used() == emark);
                    if (tc.expect_zero_hwm) {
                        if (zero_hwm_ep_host) {
                            REQUIRE(sc_t3.high_water_mark() == emark);
                        }
                    } else {
                        REQUIRE(sc_t3.high_water_mark() > emark);
                    }
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

                    for (uint32_t j = 0u; j < tc.cache_rows; ++j) {
                        eval_poly_direct_planes_oracle(poly, T, log_t, S, base_c_t3 + j, o0, o1, o2,
                                                       o3, oracle.data());
                        poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                        REQUIRE(enc.emit_repair_planes(base_r_t3 + j, qv, zero_scr) == Status::Ok);
                        check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    }
                }
            }
        }

        // (3) Small-domain epoch rebase boundary:
        //     - K = 16 (domain_t < 64 -> cache_rows_ == 0, e = 32 -> eval_point_epoch_dual_to_planes!)
        //     - K = 64 (domain_t == 64 -> cache_rows_ == 16 = T/4, e = 32 -> eval_subcoset_p5_epoch_dual!)
        {
            const size_t S = 13u;
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            std::vector<uint8_t> got(wl_max + 8u), oracle(wl_max);

            for (uint32_t K : {uint32_t{16u}, uint32_t{64u}}) {
                const uint32_t T = K;
                const uint32_t log_t = floor_log2(T);
                BlockFixture fx;
                fx.init(K, S, 0x22B30000ull ^ K);
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::Full));
                Workspace sc(64u + FountainEncoder::required_emit_scratch_bytes(
                                       K, S, 1u, FountainCachePolicy::Full));
                REQUIRE(sc.alloc_bytes(64u, 64u) != nullptr);
                const size_t emark = sc.used();

                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                // Prime epoch 32 (should_use_epoch_rebase(log_t, 32) == true!) with 17 scattered hits.
                // Use a fresh `sc_warm` on the 17th hit (`h == 16`) so `K = 64` proves 0 HWM on
                // warm `eval_subcoset_p5_epoch_dual` across both Avx512Gfni & Avx2Gfni!
                Workspace sc_warm(64u + FountainEncoder::required_emit_scratch_bytes(
                                            K, S, 1u, FountainCachePolicy::Full));
                REQUIRE(sc_warm.alloc_bytes(64u, 64u) != nullptr);
                const size_t emark_warm = sc_warm.used();
                const uint32_t ep32 = 32u << 16u;
                for (uint32_t h = 0u; h < 17u; ++h) {
                    const uint32_t c = ep32 + h * 128u;
                    Workspace& cur_sc = (h == 16u) ? sc_warm : sc;
                    const size_t cur_mark = (h == 16u) ? emark_warm : emark;
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle.data());
                    poison_wire(got, oracle.data(), wl_max, uint8_t{0x41u});
                    REQUIRE(enc.emit_repair(c - T, got.data(), cur_sc) == Status::Ok);
                    REQUIRE(cur_sc.used() == cur_mark);
                    if ((K == 16u || h == 16u) && zero_hwm_ep_host) {
                        REQUIRE(cur_sc.high_water_mark() == cur_mark);
                    }
                    check_wire_and_canary(got, oracle.data(), wl_max, uint8_t{0x41u});
                }
                if (K == 64u) {
                    // K = 64 has cache_rows_ == 16: all 16 rows in the last coset hit zero_scr!
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint32_t c = ep32 + 16u * 128u + j;
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle.data());
                        poison_wire(got, oracle.data(), wl_max, uint8_t{0x42u});
                        REQUIRE(enc.emit_repair(c - T, got.data(), zero_scr) == Status::Ok);
                        check_wire_and_canary(got, oracle.data(), wl_max, uint8_t{0x42u});
                    }
                    // Non-sequential jump (j = 32) is NOT cached and NOT seq-next -> zero_scr fails!
                    REQUIRE(enc.emit_repair(ep32 + 16u * 128u + 32u - T, got.data(), zero_scr) ==
                            Status::WorkspaceTooSmall);
                }
            }
        }

        // (4) Warm epoch_dual_ with unaligned L (S=517 L=130 where dual_only < min_tiled == full,
        //     AND S=1281 L=321 with ScopedEncDiag asserting kEncDiagMinimalTiled == 0):
        //     tests cache_rows=16 (z16==0 zero-weight skip + nonzero shift) & cache_rows=0,
        //     plus > 1 MiB nonzero-shift L2-blocked epoch_dual_ (K=2048, S=1409) and wide Tier-8
        //     L2-blocked P5 GF8 arm (K=128, S=36865)!
        {
            for (size_t S : {size_t{517u}, size_t{1281u}}) {
                const uint32_t K = 1024u, T = 1024u, log_t = 10u;
                const size_t L = quarter_plane_bytes(S);
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                const size_t rs = fountain_plane_row_stride(S);
                const size_t dual_stride = align_up(size_t{2u} * L, kCacheLineBytes);
                const size_t dual_only_bytes =
                    size_t{2u} * static_cast<size_t>(T >> 1u) * dual_stride;
                const size_t four_plane_bytes = size_t{4u} * static_cast<size_t>(T >> 1u) * rs;
                REQUIRE(dual_only_bytes < four_plane_bytes);
                if (S == 517u) {
                    // rs == 192 <= 256 -> min_tiled == four_plane_bytes -> dual_only < min_tiled!
                    REQUIRE(rs <= size_t{256u});
                }

                BlockFixture fx;
                fx.init(K, S, 0x22B41024ull ^ S);

                void* const dual_backing =
                    aligned_alloc_bytes(dual_only_bytes, kWorkspaceAlignment);
                REQUIRE(dual_backing != nullptr);

                for (uint32_t cache_r : {uint32_t{16u}, uint32_t{0u}}) {
                    FountainConfig cfg{};
                    cfg.single_emit_cache_rows = cache_r;
                    Workspace ws(FountainEncoder::required_workspace_bytes(
                        K, S, cfg, FountainCachePolicy::NoDfs));
                    Workspace full_sc(FountainEncoder::required_emit_scratch_bytes(
                        K, S, 1u, FountainCachePolicy::NoDfs));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                    const ConstQuarterPlaneView poly = enc.polynomial_planes();

                    std::vector<uint8_t> got(wl + 8u), oracle(wl);
                    std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

                    // Prime epoch 3 with 15 hits (below 16 so 16th hit triggers use_epoch_single),
                    // verifying every cold priming output & canary directly against the oracle!
                    const uint32_t ep3 = 3u << 16u;
                    for (uint32_t h = 0u; h < 15u; ++h) {
                        const uint32_t c = ep3 + h * 64u + 3u;
                        const uint8_t can = static_cast<uint8_t>(0x50u + h);
                        eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle.data());
                        poison_wire(got, oracle.data(), wl, can);
                        REQUIRE(enc.emit_repair(c - T, got.data(), full_sc) == Status::Ok);
                        check_wire_and_canary(got, oracle.data(), wl, can);
                    }

                    // 16th hit at local_blk == 0, local_sub_off == 0 (z16 == 0 zero-weight block skip!)
                    Workspace dual_sc = Workspace::from_external(dual_backing, dual_only_bytes);
                    {
                        ScopedEncDiag diag;
                        eval_poly_direct_planes_oracle(poly, T, log_t, S, ep3, o0, o1, o2, o3,
                                                       oracle.data());
                        poison_wire(got, oracle.data(), wl, uint8_t{0x51u});
                        REQUIRE(enc.emit_repair(ep3 - T, got.data(), dual_sc, nullptr, pf4) ==
                                Status::Ok);
                        REQUIRE(dual_sc.used() == 0u);
                        if (zero_hwm_ep_host) {
                            REQUIRE(dual_sc.high_water_mark() == 0u);
                        }
                        check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x51u});
                        REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagMinimalTiled) == 0u);
                    }
                    if (cache_r == 16u) {
                        for (uint32_t j = 1u; j < 16u; ++j) {
                            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, ep3 + j,
                                                         oracle.data());
                            poison_wire(got, oracle.data(), wl, uint8_t{0x52u});
                            REQUIRE(enc.emit_repair(ep3 + j - T, got.data(), zero_scr) ==
                                    Status::Ok);
                            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x52u});
                        }
                    }

                    // Non-zero local_blk on warm epoch 3 via emit_repair_planes + low-u stage collapse (u=7)!
                    for (uint32_t c_pl : {ep3 + 7u, ep3 + 25u * 64u}) {
                        ScopedEncDiag diag;
                        eval_poly_direct_planes_oracle(poly, T, log_t, S, c_pl, o0, o1, o2, o3,
                                                       oracle.data());
                        poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                        REQUIRE(enc.emit_repair_planes(c_pl - T, qv, dual_sc, pf4) == Status::Ok);
                        REQUIRE(dual_sc.used() == 0u);
                        if (zero_hwm_ep_host) {
                            REQUIRE(dual_sc.high_water_mark() == 0u);
                        }
                        check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                        REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagMinimalTiled) == 0u);
                    }

                    // P2-1: Non-native ISA (`Ssse3`) legacy `fft_subcoset_gf16` collapsed `eff_log`
                    // fallback on warm `epoch_dual_` down to `u = 1` (`leg_log = 1`) and `u = 7` (`leg_log = 3`).
                    if (cache_r == 0u && isa_supported(IsaLevel::Ssse3)) {
                        ScopedIsaOverride ssse3_guard(IsaLevel::Ssse3);
                        for (uint32_t u_lo : {uint32_t{1u}, uint32_t{7u}}) {
                            const uint32_t c_lo = ep3 + u_lo;
                            eval_poly_direct_planes_oracle(poly, T, log_t, S, c_lo, o0, o1, o2, o3,
                                                           oracle.data());
                            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                            REQUIRE(enc.emit_repair_planes(c_lo - T, qv, dual_sc) == Status::Ok);
                            REQUIRE(dual_sc.used() == 0u);
                            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                        }
                    }
                }
                aligned_free_bytes(dual_backing);
            }

            // (4a-hi) P1-2 `avx512gfni_1t_hi_legacy` crossover witness on warm `epoch_dual_`
            //         (K=4096, S=517, cache_r=0, 1T): high offset (`u=4000`, `eff_rows=4096`) routes
            //         to legacy `fft_subcoset_gf16` on Avx512Gfni while low offset (`u=7`) stays 0-HWM!
            {
                const uint32_t K = 4096u, T = 4096u, log_t = 12u;
                const size_t S = 517u;
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22B4A4096ull);
                FountainConfig cfg{};
                cfg.single_emit_cache_rows = 0u;
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::NoDfs));
                const size_t sc_cap = 64u + FountainEncoder::required_emit_scratch_bytes(
                                                K, S, 1u, FountainCachePolicy::NoDfs);
                Workspace sc_prime(sc_cap), sc_hi(sc_cap), sc_lo(sc_cap);
                REQUIRE(sc_hi.alloc_bytes(64u, 64u) != nullptr);
                REQUIRE(sc_lo.alloc_bytes(64u, 64u) != nullptr);
                const size_t emark_hi = sc_hi.used();
                const size_t emark_lo = sc_lo.used();

                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                std::vector<uint8_t> got(wl + 8u), oracle(wl);
                const uint32_t ep5 = 5u << 16u;
                for (uint32_t h = 0u; h < 16u; ++h) {
                    const uint32_t c = ep5 + h * 64u;
                    const uint8_t can = static_cast<uint8_t>(0x70u + h);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle.data());
                    poison_wire(got, oracle.data(), wl, can);
                    REQUIRE(enc.emit_repair(c - T, got.data(), sc_prime) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, can);
                }
                const uint32_t c_hi = ep5 + 4000u;
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_hi, oracle.data());
                poison_wire(got, oracle.data(), wl, uint8_t{0x81u});
                REQUIRE(enc.emit_repair(c_hi - T, got.data(), sc_hi) == Status::Ok);
                REQUIRE(sc_hi.used() == emark_hi);
                if (active_isa() == IsaLevel::Avx512Gfni) {
                    REQUIRE(sc_hi.high_water_mark() > emark_hi);
                }
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x81u});

                const uint32_t c_lo = ep5 + 7u;
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_lo, oracle.data());
                poison_wire(got, oracle.data(), wl, uint8_t{0x82u});
                REQUIRE(enc.emit_repair(c_lo - T, got.data(), sc_lo) == Status::Ok);
                REQUIRE(sc_lo.used() == emark_lo);
                if (zero_hwm_ep_host) {
                    REQUIRE(sc_lo.high_water_mark() == emark_lo);
                }
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x82u});
            }

            // (4b) > 1 MiB nonzero-shift L2-blocked `eval_subcoset_p5_epoch_dual` (K=2048, S=1409)
            {
                const uint32_t K = 2048u, T = 2048u, log_t = 11u;
                const size_t S = 1409u;
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22B4B2048ull);
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs));
                const size_t sc_cap = 64u + FountainEncoder::required_emit_scratch_bytes(
                                                K, S, 1u, FountainCachePolicy::NoDfs);
                Workspace sc(sc_cap), sc_probe(sc_cap);
                REQUIRE(sc_probe.alloc_bytes(64u, 64u) != nullptr);
                const size_t emark_probe = sc_probe.used();
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                std::vector<uint8_t> got(wl + 8u), oracle(wl);
                const uint32_t ep4 = 4u << 16u;
                for (uint32_t h = 0u; h < 16u; ++h) {
                    const uint32_t c = ep4 + h * 64u;
                    const uint8_t can = static_cast<uint8_t>(0x60u + h);
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c, oracle.data());
                    poison_wire(got, oracle.data(), wl, can);
                    REQUIRE(enc.emit_repair(c - T, got.data(), sc) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, can);
                }
                // Nonzero shift (local_blk = 3, local_sub_off = 16) on 1T -> active_b = 1.5 MiB > 1 MiB!
                const uint32_t c_blk = ep4 + 3u * T + 16u;
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_blk, oracle.data());
                poison_wire(got, oracle.data(), wl, uint8_t{0x61u});
                REQUIRE(enc.emit_repair(c_blk - T, got.data(), sc_probe) == Status::Ok);
                REQUIRE(sc_probe.used() == emark_probe);
                if (zero_hwm_ep_host) {
                    REQUIRE(sc_probe.high_water_mark() == emark_probe);
                }
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x61u});
                for (uint32_t j = 1u; j < 16u; ++j) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_blk + j, oracle.data());
                    poison_wire(got, oracle.data(), wl, uint8_t{0x62u});
                    REQUIRE(enc.emit_repair(c_blk + j - T, got.data(), zero_scr) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x62u});
                }
            }

            // (4c) Wide Tier-8 shortened L2-blocked P5 (`eval_subcoset_p5_l2_blocked_group` GF8 arm):
            //      K=80 (T=128, q=4==sub_log_n -> 1d+P5 short_active!), S=65537 -> L=16385,
            //      active_b = 80 * 16448 = 1.31 MiB > 1 MiB, Tier 8 odd-S canary!
            {
                const uint32_t K = 80u, T = 128u, log_t = 7u;
                const size_t S = 65537u;
                const size_t L = quarter_plane_bytes(S);
                const size_t wl_t1 = FountainEncoder::packet_wire_bytes(S, K, K + 0u);
                REQUIRE(wl_t1 == S);
                BlockFixture fx;
                fx.init(K, S, 0x22B4C080ull);
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, FountainCachePolicy::NoDfs));
                Workspace sc(64u + FountainEncoder::required_emit_scratch_bytes(
                                       K, S, 1u, FountainCachePolicy::NoDfs));
                REQUIRE(sc.alloc_bytes(64u, 64u) != nullptr);
                const size_t emark = sc.used();
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                std::vector<uint8_t> got(wl_t1 + 8u), oracle(wl_t1);
                std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
                eval_poly_direct_planes_oracle(poly, T, log_t, S, T, o0, o1, o2, o3, oracle.data());
                poison_wire(got, oracle.data(), wl_t1, uint8_t{0x77u});
                size_t wb = size_t{0xDEADBEEFull};
                REQUIRE(enc.emit_repair(0u, got.data(), sc, &wb) == Status::Ok);
                REQUIRE(wb == S);
                REQUIRE(sc.used() == emark);
                if (active_isa() == IsaLevel::Avx512Gfni || active_isa() == IsaLevel::Avx512) {
                    REQUIRE(sc.high_water_mark() == emark);
                }
                check_wire_and_canary(got, oracle.data(), S, uint8_t{0x77u});
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + 15u, oracle.data());
                poison_wire(got, oracle.data(), wl_t1, uint8_t{0x78u});
                REQUIRE(enc.emit_repair(15u, got.data(), zero_scr) == Status::Ok);
                check_wire_and_canary(got, oracle.data(), S, uint8_t{0x78u});
            }
        }
    }

    // ------------------------------------------------------------------------
    // 22c. Cand 2: Full compile-time overload resolution, error precedence &
    //      P1-1 overlap rejection, Step-3 DFS ParallelForFn forwarding,
    //      Row-Split / Column-Split with exact worker counts & P1-2/P1-3 caps
    //      across all 6 parallel paths, empty-range safety, and 8T TSan stress!
    // ------------------------------------------------------------------------
    {
        // (1) Compile-time overload checks, independent per-call poisoning, error precedence &
        //     P1-1 pairwise-disjoint `out_planes.plane[0..3]` rejection!
        {
            const uint32_t K = 64u, T = 64u, log_t = 6u;
            const size_t S = 37u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl_t1 = FountainEncoder::packet_wire_bytes(S, K, K + 0u);
            REQUIRE(wl_t1 == S);
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x22C10064ull);

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
            Workspace sc(64u + FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
            REQUIRE(sc.alloc_bytes(64u, 64u) != nullptr);
            const size_t sc_mark = sc.used();

            FountainEncoder enc;
            std::vector<uint8_t> buf(wl_max + 8u, uint8_t{0xA5u}), oracle(wl_max);
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L, uint8_t{0xA5u}), p1(L, uint8_t{0xA5u}),
                p2(L, uint8_t{0xA5u}), p3(L, uint8_t{0xA5u});
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            size_t wb = size_t{0xDEADBEEFull};

            auto check_sentinels = [&]() noexcept {
                REQUIRE(wb == size_t{0xDEADBEEFull});
                REQUIRE(sc.used() == sc_mark);
                for (uint8_t b : buf) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p0) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p1) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p2) REQUIRE(b == uint8_t{0xA5u});
                for (uint8_t b : p3) REQUIRE(b == uint8_t{0xA5u});
            };

            // (a) Uninitialized across ALL 6 new ParallelForFn overloads -> InvalidArgument
            REQUIRE(enc.emit_repair(0u, buf.data(), sc, &wb, pf4) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair(0u, buf.data(), sc, &wb, pf4) ==
                    Status::InvalidArgument);
            REQUIRE(enc.emit_repair(0u, ByteSpan{buf.data(), wl_max}, sc, &wb, pf4) ==
                    Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair(0u, ByteSpan{buf.data(), wl_max}, sc, &wb,
                                                   pf4) == Status::InvalidArgument);
            REQUIRE(enc.emit_repair_planes(0u, qv, sc, pf4) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair_planes(0u, qv, sc, pf4) ==
                    Status::InvalidArgument);
            check_sentinels();

            // (b) Reset but unfinalized across ALL 6 new overloads -> InvalidArgument
            REQUIRE(enc.reset(K, S, ws) == Status::Ok);
            REQUIRE(enc.emit_repair(0u, buf.data(), sc, &wb, pf4) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair(0u, buf.data(), sc, &wb, pf4) ==
                    Status::InvalidArgument);
            REQUIRE(enc.emit_repair(0u, ByteSpan{buf.data(), wl_max}, sc, &wb, pf4) ==
                    Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair(0u, ByteSpan{buf.data(), wl_max}, sc, &wb,
                                                   pf4) == Status::InvalidArgument);
            REQUIRE(enc.emit_repair_planes(0u, qv, sc, pf4) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair_planes(0u, qv, sc, pf4) ==
                    Status::InvalidArgument);
            check_sentinels();

            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const uint32_t oob_r = FountainEncoder::max_repair_count(K);

            // (c) Error precedence & sentinels across ALL 6 new overloads!
            REQUIRE(enc.emit_repair(0u, static_cast<uint8_t*>(nullptr), sc, &wb, pf4) ==
                    Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair(0u, static_cast<uint8_t*>(nullptr), sc, &wb,
                                                   pf4) == Status::InvalidArgument);
            // ByteSpan{} + OOR -> InvalidArgument (null precedes OOR)
            REQUIRE(enc.emit_repair(oob_r, ByteSpan{}, sc, &wb, pf4) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair(oob_r, ByteSpan{}, sc, &wb, pf4) ==
                    Status::InvalidArgument);
            // Undersized non-null ByteSpan + OOR -> CapacityExceeded (OOR precedes size)
            REQUIRE(enc.emit_repair(oob_r, ByteSpan{buf.data(), wl_t1 - 1u}, sc, &wb, pf4) ==
                    Status::CapacityExceeded);
            REQUIRE(std::as_const(enc).emit_repair(oob_r, ByteSpan{buf.data(), wl_t1 - 1u}, sc,
                                                   &wb, pf4) == Status::CapacityExceeded);
            // Valid buffers + OOR across all 6 -> CapacityExceeded
            REQUIRE(enc.emit_repair(oob_r, buf.data(), sc, &wb, pf4) == Status::CapacityExceeded);
            REQUIRE(std::as_const(enc).emit_repair(oob_r, buf.data(), sc, &wb, pf4) ==
                    Status::CapacityExceeded);
            REQUIRE(enc.emit_repair(oob_r, ByteSpan{buf.data(), wl_max}, sc, &wb, pf4) ==
                    Status::CapacityExceeded);
            REQUIRE(std::as_const(enc).emit_repair(oob_r, ByteSpan{buf.data(), wl_max}, sc, &wb,
                                                   pf4) == Status::CapacityExceeded);
            REQUIRE(enc.emit_repair_planes(oob_r, qv, sc, pf4) == Status::CapacityExceeded);
            REQUIRE(std::as_const(enc).emit_repair_planes(oob_r, qv, sc, pf4) ==
                    Status::CapacityExceeded);
            // Undersized valid index -> InvalidSize
            REQUIRE(enc.emit_repair(0u, ByteSpan{buf.data(), wl_t1 - 1u}, sc, &wb, pf4) ==
                    Status::InvalidSize);
            REQUIRE(std::as_const(enc).emit_repair(0u, ByteSpan{buf.data(), wl_t1 - 1u}, sc, &wb,
                                                   pf4) == Status::InvalidSize);
            QuarterPlaneView bad_sz_qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L - 1u, L - 1u};
            REQUIRE(enc.emit_repair_planes(0u, bad_sz_qv, sc, pf4) == Status::InvalidSize);
            REQUIRE(std::as_const(enc).emit_repair_planes(0u, bad_sz_qv, sc, pf4) ==
                    Status::InvalidSize);
            // Null plane[q] -> InvalidArgument
            for (uint32_t q = 0u; q < 4u; ++q) {
                QuarterPlaneView null_qv = qv;
                null_qv.plane[q] = nullptr;
                REQUIRE(enc.emit_repair_planes(0u, null_qv, sc, pf4) == Status::InvalidArgument);
                REQUIRE(std::as_const(enc).emit_repair_planes(0u, null_qv, sc, pf4) ==
                        Status::InvalidArgument);
            }
            // P1-1: Exact overlapping out_planes (p[1] == p[0]) -> InvalidArgument
            {
                QuarterPlaneView dup_qv{{p0.data(), p0.data(), p2.data(), p3.data()}, L, L};
                REQUIRE(enc.emit_repair_planes(0u, dup_qv, sc, pf4) == Status::InvalidArgument);
                REQUIRE(std::as_const(enc).emit_repair_planes(0u, dup_qv, sc, pf4) ==
                        Status::InvalidArgument);
            }
            // Insufficient scratch across ALL 6 new overloads -> WorkspaceTooSmall
            REQUIRE(enc.emit_repair(0u, buf.data(), zero_scr, &wb, pf4) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(std::as_const(enc).emit_repair(0u, buf.data(), zero_scr, &wb, pf4) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(enc.emit_repair(0u, ByteSpan{buf.data(), wl_max}, zero_scr, &wb, pf4) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(std::as_const(enc).emit_repair(0u, ByteSpan{buf.data(), wl_max}, zero_scr, &wb,
                                                   pf4) == Status::WorkspaceTooSmall);
            REQUIRE(enc.emit_repair_planes(0u, qv, zero_scr, pf4) == Status::WorkspaceTooSmall);
            REQUIRE(std::as_const(enc).emit_repair_planes(0u, qv, zero_scr, pf4) ==
                    Status::WorkspaceTooSmall);
            REQUIRE(enc.emitted_repairs() == 0u);
            check_sentinels();

            // (d) Compile-time ambiguity-freedom (nullptr, literal 0, &wb, with & without pf4)
            //     AND independent per-byte complement poisoning BEFORE EACH successful call!
            eval_poly_direct_planes_oracle(enc.polynomial_planes(), T, log_t, S, T, o0, o1, o2, o3,
                                           oracle.data());

            // Pointer overloads (mutable & const, 3-arg, nullptr, literal 0, &wb, nullptr+pf4, 0+pf4, &wb+pf4)
            auto check_wire_call = [&](Status st, bool expect_wb, uint8_t canary) noexcept {
                REQUIRE(st == Status::Ok);
                if (expect_wb) {
                    REQUIRE(wb == wl_t1);
                } else {
                    REQUIRE(wb == size_t{0xDEADBEEFull});
                }
                check_wire_and_canary(buf, oracle.data(), wl_t1, canary);
            };
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x81u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, buf.data(), sc), false, uint8_t{0x81u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x82u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, buf.data(), sc, nullptr), false, uint8_t{0x82u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x83u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, buf.data(), sc, 0), false, uint8_t{0x83u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x84u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, buf.data(), sc, &wb), true, uint8_t{0x84u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x85u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, buf.data(), sc, nullptr, pf4), false, uint8_t{0x85u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x86u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, buf.data(), sc, 0, pf4), false, uint8_t{0x86u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x87u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, buf.data(), sc, &wb, pf4), true, uint8_t{0x87u});

            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x91u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, buf.data(), sc), false, uint8_t{0x91u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x92u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, buf.data(), sc, nullptr), false,
                            uint8_t{0x92u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x93u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, buf.data(), sc, 0), false,
                            uint8_t{0x93u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x94u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, buf.data(), sc, &wb), true,
                            uint8_t{0x94u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x95u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, buf.data(), sc, nullptr, pf4), false,
                            uint8_t{0x95u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x96u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, buf.data(), sc, 0, pf4), false,
                            uint8_t{0x96u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0x97u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, buf.data(), sc, &wb, pf4), true,
                            uint8_t{0x97u});

            // ByteSpan overloads (mutable & const, 3-arg, nullptr, literal 0, &wb, nullptr+pf4, 0+pf4, &wb+pf4)
            const ByteSpan sp{buf.data(), wl_t1};
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xA1u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, sp, sc), false, uint8_t{0xA1u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xA2u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, sp, sc, nullptr), false, uint8_t{0xA2u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xA3u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, sp, sc, 0), false, uint8_t{0xA3u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xA4u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, sp, sc, &wb), true, uint8_t{0xA4u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xA5u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, sp, sc, nullptr, pf4), false, uint8_t{0xA5u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xA6u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, sp, sc, 0, pf4), false, uint8_t{0xA6u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xA7u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(enc.emit_repair(0u, sp, sc, &wb, pf4), true, uint8_t{0xA7u});

            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xB1u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, sp, sc), false, uint8_t{0xB1u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xB2u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, sp, sc, nullptr), false,
                            uint8_t{0xB2u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xB3u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, sp, sc, 0), false, uint8_t{0xB3u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xB4u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, sp, sc, &wb), true, uint8_t{0xB4u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xB5u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, sp, sc, nullptr, pf4), false,
                            uint8_t{0xB5u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xB6u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, sp, sc, 0, pf4), false,
                            uint8_t{0xB6u});
            poison_wire(buf, oracle.data(), wl_t1, uint8_t{0xB7u});
            wb = size_t{0xDEADBEEFull};
            check_wire_call(std::as_const(enc).emit_repair(0u, sp, sc, &wb, pf4), true,
                            uint8_t{0xB7u});

            // Plane overloads (mutable & const, 3-arg & 4-arg, verifying ALL 4*L bytes directly!)
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(enc.emit_repair_planes(0u, qv, sc) == Status::Ok);
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(enc.emit_repair_planes(0u, qv, sc, pf4) == Status::Ok);
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(std::as_const(enc).emit_repair_planes(0u, qv, sc) == Status::Ok);
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(std::as_const(enc).emit_repair_planes(0u, qv, sc, pf4) == Status::Ok);
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
        }

        // (1b) P1-1 Shifted partial overlap rejection under column-split Cand 2 (K=512, S=4096, 4T,
        //      plane[1] == plane[0] + 256) AND K=1 exact + shifted overlap rejection -> InvalidArgument,
        //      0 pool dispatches, buffers untouched!
        {
            const uint32_t K = 512u;
            const size_t S = 4096u;
            const size_t L = quarter_plane_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x22C1B512ull);
            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;
            Workspace ws(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::Minimal));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);

            std::vector<uint8_t> shared(size_t{4u} * L, uint8_t{0x6Bu});
            QuarterPlaneView ov{{shared.data(), shared.data() + 256u, shared.data() + size_t{2u} * L,
                                 shared.data() + size_t{3u} * L},
                                L, L};
            ObservingParallelFor obs{&pool4, 4u};
            REQUIRE(enc.emit_repair_planes(0u, ov, sc, obs.fn()) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc).emit_repair_planes(0u, ov, sc, obs.fn()) ==
                    Status::InvalidArgument);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
            REQUIRE(enc.emitted_repairs() == 0u);
            for (uint8_t b : shared) REQUIRE(b == uint8_t{0x6Bu});

            // K == 1 (log_t == 0) also rejects BOTH exact and shifted overlapping out_planes!
            BlockFixture fx1;
            fx1.init(1u, 13u, 0x22C1B001ull);
            Workspace ws1(FountainEncoder::required_workspace_bytes(1u, 13u));
            FountainEncoder enc1;
            REQUIRE(enc1.reset(1u, 13u, ws1) == Status::Ok);
            REQUIRE(enc1.encode_block(fx1.src_ptrs.data()) == Status::Ok);
            const size_t L1 = quarter_plane_bytes(13u);
            std::vector<uint8_t> b1(size_t{4u} * L1, uint8_t{0x5Cu});
            QuarterPlaneView ov1_exact{{b1.data(), b1.data() + L1, b1.data(), b1.data() + 3u * L1},
                                       L1, L1};
            QuarterPlaneView ov1_shift{
                {b1.data(), b1.data() + L1, b1.data() + 1u, b1.data() + 3u * L1}, L1, L1};
            REQUIRE(enc1.emit_repair_planes(0u, ov1_exact, zero_scr) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc1).emit_repair_planes(0u, ov1_exact, zero_scr) ==
                    Status::InvalidArgument);
            REQUIRE(enc1.emit_repair_planes(0u, ov1_shift, zero_scr) == Status::InvalidArgument);
            REQUIRE(std::as_const(enc1).emit_repair_planes(0u, ov1_shift, zero_scr) ==
                    Status::InvalidArgument);
            for (uint8_t b : b1) REQUIRE(b == uint8_t{0x5Cu});
        }

        // (1c) Step-3 sequential DFS promotion `ParallelForFn` forwarding on Full (`K=1024, S=1409`):
        //      Prime 16-row cache with repair 0 -> emit repair 16 with `zero_scr` + fresh observer
        //      proves `ParallelForFn` forwarded for BOTH `emit_repair` (wire) & `emit_repair_planes`,
        //      followed by resident hit at repair 17 with `zero_scr` & 0 pool dispatches!
        {
            const uint32_t K = 1024u, T = 1024u, log_t = 10u;
            const size_t S = 1409u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x22C1C1024ull);

            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = 64u;
            std::vector<uint8_t> got(wl + 8u), oracle(wl);
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            for (int mode = 0; mode < 2; ++mode) {
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::Full));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Full));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                const ConstQuarterPlaneView poly = enc.polynomial_planes();

                // Prime 16-row cache_plane_ with repair 0.
                REQUIRE(enc.emit_repair(0u, got.data(), sc) == Status::Ok);

                // Step-3 sequential promotion at repair 16 with zero_scr + fresh observer!
                ObservingParallelFor obs{&pool4, 4u};
                eval_poly_direct_planes_oracle(poly, T, log_t, S, T + 16u, o0, o1, o2, o3,
                                               oracle.data());
                if (mode == 0) {
                    poison_wire(got, oracle.data(), wl, uint8_t{0x33u});
                    size_t wb = size_t{0xDEADBEEFull};
                    REQUIRE(enc.emit_repair(16u, got.data(), zero_scr, &wb, obs.fn()) ==
                            Status::Ok);
                    REQUIRE(wb == wl);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x33u});
                } else {
                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(enc.emit_repair_planes(16u, qv, zero_scr, obs.fn()) == Status::Ok);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                }
                REQUIRE(obs.calls.load(std::memory_order_relaxed) > 0u);

                // Subsequent resident hit at repair 17 with zero_scr -> 0 pool dispatches!
                ObservingParallelFor obs_hit{&pool4, 4u};
                eval_poly_direct_planes_oracle(poly, T, log_t, S, T + 17u, o0, o1, o2, o3,
                                               oracle.data());
                if (mode == 0) {
                    poison_wire(got, oracle.data(), wl, uint8_t{0x34u});
                    REQUIRE(enc.emit_repair(17u, got.data(), zero_scr, nullptr, obs_hit.fn()) ==
                            Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x34u});
                } else {
                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(enc.emit_repair_planes(17u, qv, zero_scr, obs_hit.fn()) == Status::Ok);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                }
                REQUIRE(obs_hit.calls.load(std::memory_order_relaxed) == 0u);
            }
        }

        // (2) Row-Split (L <= 384) & Column-Split (L > 384) across dyadic + shortened 2A/2B
        //     (inline tail & parallel tail!), Tier 1/2/3, uneven_multi_index, exact worker counts,
        //     P1-2 thread-cap proofs, P1-3 min_slab proofs (all 6 parallel paths!), & empty-range PF!
        struct Cand2Case {
            uint32_t K;
            size_t S;
            uint32_t coord;
            uint32_t threads;
            bool uneven;
            size_t expect_exact_workers;  // 0 = only require >= 2 && <= threads
        };
        const Cand2Case cand2_cases[] = {
            // Row-Split dyadic (Tier 8, Tier 16, Tier 32 high-epoch, small S=64 & MTU odd S=1409)
            {128u, 13u, 131u, 4u, false, 4u},            // Tier 8 odd-S row-split + tail canary!
            {128u, 64u, 300u, 4u, true, 4u},             // Tier 16 row-split uneven
            {1024u, 64u, 0x00123457u, 8u, false, 8u},    // Tier 32 high-epoch row-split 8T
            {1024u, 1409u, 0x00123457u, 8u, true, 8u},   // Tier 32 MTU odd-S row-split 8T uneven
            {1024u, 1409u, 2049u, 3u, false, 3u},        // 3T real ThreadPool(3) + P1-2 cap == 3!
            // Row-Split shortened Subcase 2B (q < m): BOTH parallel tail (5) & inline tail (4/8)!
            {17u, 64u, 37u, 8u, false, 5u},              // p_h=4 < 8T -> exact 5 parallel chunks!
            {65u, 13u, 135u, 4u, false, 4u},             // Tier 8 shortened odd-S row-split!
            {1025u, 1409u, 2051u, 4u, false, 4u},        // q=0, p_h=4 >= 4T -> exact 4 + inline tail!
            {1025u, 1409u, 0x00071235u, 8u, true, 8u},   // q=0, p_h=8 >= 8T -> exact 8 + inline tail!
            {16385u, 1409u, 0x00090011u, 8u, false, 8u}, // K=16385, q=0, 8 chunks + inline tail!
            // Row-Split shortened Subcase 2A (q >= m): overlap weight reuse (k_q=2 & k_q=4)!
            {24u, 64u, 37u, 8u, false, 6u},              // 4 main + 2 overlap -> exact 6 workers!
            {1536u, 1409u, 2053u, 4u, false, 4u},        // 6 logical chunks capped to exact 4 workers!
            {1536u, 1409u, 0x00110023u, 8u, true, 8u},   // 12 logical chunks capped to exact 8 workers!
            {1536u, 1409u, 0x00110029u, 12u, false, 12u},// 12 logical chunks with 12T -> exact 12!
            // Column-Split (L > 384): Tier 8 odd-S canary, Tier 2, Tier 3, shortened 1d!
            {128u, 4097u, 140u, 4u, false, 4u},          // Tier 8 odd-S col-split (L=1025, canary!)
            {512u, 65536u, 1025u, 8u, false, 8u},        // Tier 2 64KiB col-split 8T
            {512u, 65536u, 0x00050009u, 8u, true, 8u},   // Tier 3 64KiB col-split 8T uneven
            {1025u, 4097u, 0x00040013u, 8u, false, 8u},  // Shortened 1d Tier 3 col-split 8T
        };

        for (const Cand2Case& tc : cand2_cases) {
            const uint32_t K = tc.K;
            const size_t S = tc.S;
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t log_t = floor_log2(T);
            const size_t L = quarter_plane_bytes(S);
            const uint32_t ridx = tc.coord - T;
            const size_t wl = FountainEncoder::packet_wire_bytes(S, K, K + ridx);
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x22C20000ull ^ (uint64_t(K) << 12u) ^ S ^ tc.coord);

            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;  // Force parallel dispatch even on tiny K/S!
            cfg.parallel_min_slab_bytes = 64u;
            cfg.max_parallel_threads = tc.threads;

            Workspace ws_min(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::Minimal));
            Workspace ws_full(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::Full));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::Full));

            FountainEncoder enc_min, enc_full;
            REQUIRE(enc_min.reset(K, S, ws_min, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_full.reset(K, S, ws_full, cfg, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_min.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            REQUIRE(enc_full.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc_min.polynomial_planes();

            std::vector<uint8_t> oracle(wl_max), got(wl_max + 8u, uint8_t{0xB7u});
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            eval_poly_direct_planes_oracle(poly, T, log_t, S, tc.coord, o0, o1, o2, o3,
                                           oracle.data());

            ThreadPool& pool = (tc.threads <= 3u)
                                   ? pool3
                                   : ((tc.threads <= 4u) ? pool4
                                                         : ((tc.threads <= 8u) ? pool8 : pool16));
            ObservingParallelFor obs{&pool, static_cast<uint32_t>(pool.num_threads()), tc.uneven};
            const ParallelForFn pf_obs = obs.fn();

            // const emit_repair (wire) -> MUST dispatch parallel workers & match exact count/oracle!
            poison_wire(got, oracle.data(), wl, uint8_t{0xB7u});
            size_t wb = size_t{0xDEADBEEFull};
            REQUIRE(std::as_const(enc_min).emit_repair(ridx, got.data(), sc, &wb, pf_obs) ==
                    Status::Ok);
            REQUIRE(wb == wl);
            if (active_isa() != IsaLevel::Ssse3 && active_isa() != IsaLevel::Avx128 &&
                active_isa() != IsaLevel::Neon) {
                REQUIRE(obs.calls.load(std::memory_order_relaxed) > 0u);
                const size_t mc = obs.max_count.load(std::memory_order_relaxed);
                REQUIRE(mc >= size_t{2u});
                REQUIRE(mc <= static_cast<size_t>(tc.threads));
                if (tc.expect_exact_workers != 0u) {
                    REQUIRE(mc == tc.expect_exact_workers);
                }
            }
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xB7u});

            // const emit_repair_planes -> MUST match ALL 4*L oracle plane bytes directly!
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(std::as_const(enc_min).emit_repair_planes(ridx, qv, sc, pf_obs) == Status::Ok);
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

            // Mutable Full (Cand P5 with ParallelForFn) -> MUST match scalar oracle!
            poison_wire(got, oracle.data(), wl, uint8_t{0x6Du});
            wb = size_t{0xDEADBEEFull};
            REQUIRE(enc_full.emit_repair(ridx, got.data(), sc, &wb, pf_obs) == Status::Ok);
            REQUIRE(wb == wl);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x6Du});
        }

        // (2b) P1-2 Explicit `max_parallel_threads` & AUTO 1-CCD cap proofs on larger pools!
        {
            // (i) K=1024, S=1409, cap=3 on pool8 -> max_count == 3 (NOT 4!)
            // (ii) K=1536, S=1409, cap=4 on pool8 -> max_count == 4 (NOT 6!)
            // (iii) K=6144, S=1408, cap=0 (AUTO 8.65 MiB < 16 MiB -> 1-CCD 8T) on pool16 -> max_count == 8 (NOT 12!)
            struct CapCase {
                uint32_t K;
                size_t S;
                uint32_t cap;
                uint32_t pool_t;
                size_t expect_max;
            };
            const CapCase cap_cases[] = {
                {1024u, 1409u, 3u, 8u, 3u},
                {1536u, 1409u, 4u, 8u, 4u},
                {6144u, 1408u, 0u, 16u, 8u},
            };
            for (const CapCase& cc : cap_cases) {
                const uint32_t T = FountainEncoder::domain_size(cc.K);
                const uint32_t log_t = floor_log2(T);
                const size_t wl = FountainEncoder::max_repair_wire_bytes(cc.S);
                BlockFixture fx;
                fx.init(cc.K, cc.S, 0x22C2B000ull ^ cc.K);
                FountainConfig cfg{};
                cfg.parallel_min_work_bytes = 1u;
                cfg.parallel_min_slab_bytes = 64u;
                cfg.max_parallel_threads = cc.cap;
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    cc.K, cc.S, cfg, FountainCachePolicy::Minimal));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    cc.K, cc.S, 1u, FountainCachePolicy::Minimal));
                FountainEncoder enc;
                REQUIRE(enc.reset(cc.K, cc.S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);

                std::vector<uint8_t> got(wl + 8u), oracle(wl);
                eval_poly_direct_gf32_oracle(enc.polynomial_planes(), cc.K, T, log_t, cc.S, T + 5u,
                                             oracle.data());
                poison_wire(got, oracle.data(), wl, uint8_t{0xC1u});
                ThreadPool& pool = (cc.pool_t <= 8u) ? pool8 : pool16;
                ObservingParallelFor obs{&pool, cc.pool_t};
                REQUIRE(std::as_const(enc).emit_repair(5u, got.data(), sc, nullptr, obs.fn()) ==
                        Status::Ok);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xC1u});
                if (active_isa() != IsaLevel::Ssse3 && active_isa() != IsaLevel::Avx128 &&
                    active_isa() != IsaLevel::Neon) {
                    REQUIRE(obs.calls.load(std::memory_order_relaxed) == 1u);
                    REQUIRE(obs.max_count.load(std::memory_order_relaxed) == cc.expect_max);
                }
            }
        }

        // (2c) P1-3 `parallel_min_slab_bytes` enforcement across ALL 6 parallel paths
        //      (both realistic `16384` AND extreme `SIZE_MAX - 63` wrap-safety proof)!
        {
            const size_t extreme_min_slab =
                std::numeric_limits<size_t>::max() - (kCacheLineBytes - 1u);

            // (i) Col-split wire, Col-split planes, & P5 planes (K=512, S=4096, 4T, min_slab in {16384, SIZE_MAX-63})
            for (size_t ms : {size_t{16384u}, extreme_min_slab}) {
                const uint32_t K = 512u, T = 512u, log_t = 9u;
                const size_t S = 4096u, L = quarter_plane_bytes(S);
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22C2C001ull ^ ms);
                FountainConfig cfg{};
                cfg.parallel_min_work_bytes = 1u;
                cfg.parallel_min_slab_bytes = ms;
                Workspace ws_min(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::Minimal));
                Workspace ws_full(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::Full));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Full));
                FountainEncoder enc_min, enc_full;
                REQUIRE(enc_min.reset(K, S, ws_min, cfg, FountainCachePolicy::Minimal) ==
                        Status::Ok);
                REQUIRE(enc_full.reset(K, S, ws_full, cfg, FountainCachePolicy::Full) ==
                        Status::Ok);
                REQUIRE(enc_min.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                REQUIRE(enc_full.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);

                std::vector<uint8_t> got(wl + 8u), oracle(wl);
                std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
                std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                eval_poly_direct_planes_oracle(enc_min.polynomial_planes(), T, log_t, S, T + 3u,
                                               o0, o1, o2, o3, oracle.data());

                // Path 1: col-split wire -> 0 pool dispatches!
                ObservingParallelFor obs1{&pool4, 4u};
                poison_wire(got, oracle.data(), wl, uint8_t{0xD1u});
                REQUIRE(std::as_const(enc_min).emit_repair(3u, got.data(), sc, nullptr,
                                                           obs1.fn()) == Status::Ok);
                REQUIRE(obs1.calls.load(std::memory_order_relaxed) == 0u);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD1u});

                // Path 2: col-split planes -> 0 pool dispatches!
                ObservingParallelFor obs2{&pool4, 4u};
                poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                REQUIRE(std::as_const(enc_min).emit_repair_planes(3u, qv, sc, obs2.fn()) ==
                        Status::Ok);
                REQUIRE(obs2.calls.load(std::memory_order_relaxed) == 0u);
                check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

                // Path 3: P5 planes (mutable Full cold miss) -> 0 pool dispatches!
                ObservingParallelFor obs3{&pool4, 4u};
                poison_wire(got, oracle.data(), wl, uint8_t{0xD2u});
                REQUIRE(enc_full.emit_repair(3u, got.data(), sc, nullptr, obs3.fn()) == Status::Ok);
                REQUIRE(obs3.calls.load(std::memory_order_relaxed) == 0u);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD2u});
            }

            // (i-b) Path 3b: direct `eval_subcoset_p5_planes` `min_slab` suppression on
            //       shortened `1d+P5` (`K=1040, S=1408, 4T, min_slab in {16384, SIZE_MAX-63}` -> 0 dispatches!)
            for (size_t ms : {size_t{16384u}, extreme_min_slab}) {
                const uint32_t K = 1040u, T = 2048u, log_t = 11u;
                const size_t S = 1408u, wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22C2C1040ull ^ ms);
                FountainConfig cfg{};
                cfg.parallel_min_work_bytes = 1u;
                cfg.parallel_min_slab_bytes = ms;
                Workspace ws_full(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::Full));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Full));
                FountainEncoder enc_full;
                REQUIRE(enc_full.reset(K, S, ws_full, cfg, FountainCachePolicy::Full) == Status::Ok);
                REQUIRE(enc_full.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                std::vector<uint8_t> got(wl + 8u), oracle(wl);
                eval_poly_direct_gf32_oracle(enc_full.polynomial_planes(), K, T, log_t, S, T + 3u,
                                             oracle.data());
                ObservingParallelFor obs3b{&pool4, 4u};
                poison_wire(got, oracle.data(), wl, uint8_t{0xDAu});
                REQUIRE(enc_full.emit_repair(3u, got.data(), sc, nullptr, obs3b.fn()) ==
                        Status::Ok);
                REQUIRE(obs3b.calls.load(std::memory_order_relaxed) == 0u);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xDAu});
            }

            // (ii) Row-split (`K=1024, S=1408, 8T`, min_slab in {1 MiB, SIZE_MAX-63} -> 0 dispatches!)
            //      + Subcase 2B tail gate (`K=17, S=64, 8T`, min_slab=256 -> tail folded inline -> exact 4 workers!)
            for (size_t ms : {size_t{1024u} * size_t{1024u}, extreme_min_slab}) {
                const uint32_t K = 1024u, T = 1024u, log_t = 10u;
                const size_t S = 1408u, wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22C2C002ull ^ ms);
                FountainConfig cfg{};
                cfg.parallel_min_work_bytes = 1u;
                cfg.parallel_min_slab_bytes = ms;
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::Minimal));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Minimal));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                std::vector<uint8_t> got(wl + 8u), oracle(wl);
                eval_poly_direct_gf32_oracle(enc.polynomial_planes(), K, T, log_t, S, T + 5u,
                                             oracle.data());
                ObservingParallelFor obs{&pool8, 8u};
                poison_wire(got, oracle.data(), wl, uint8_t{0xD3u});
                REQUIRE(std::as_const(enc).emit_repair(5u, got.data(), sc, nullptr, obs.fn()) ==
                        Status::Ok);
                REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD3u});
            }
            {
                // K=17, S=64, 8T, min_slab=256: 4 main chunks (4*64=256 >= 256) run in parallel,
                // while tail (2*1*64=128 < 256) is folded inline -> exact 4 workers instead of 5!
                const uint32_t K = 17u, T = 32u, log_t = 5u;
                const size_t S = 64u, wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22C2C017ull);
                FountainConfig cfg{};
                cfg.parallel_min_work_bytes = 1u;
                cfg.parallel_min_slab_bytes = 256u;
                cfg.max_parallel_threads = 8u;
                Workspace ws(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::Minimal));
                Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                    K, S, 1u, FountainCachePolicy::Minimal));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                std::vector<uint8_t> got(wl + 8u), oracle(wl);
                eval_poly_direct_gf32_oracle(enc.polynomial_planes(), K, T, log_t, S, 37u,
                                             oracle.data());
                ObservingParallelFor obs{&pool8, 8u};
                poison_wire(got, oracle.data(), wl, uint8_t{0xD4u});
                REQUIRE(std::as_const(enc).emit_repair(37u - T, got.data(), sc, nullptr,
                                                       obs.fn()) == Status::Ok);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD4u});
                if (active_isa() != IsaLevel::Ssse3 && active_isa() != IsaLevel::Avx128 &&
                    active_isa() != IsaLevel::Neon) {
                    REQUIRE(obs.calls.load(std::memory_order_relaxed) == 1u);
                    REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 4u);
                }
            }
            {
                // P1-6: Dyadic row-split `min_slab` chunk-count decrement & suppression:
                // K=128, S=512 (L=128 <= 384, row=512B), 8T:
                // - min_slab=16384 -> 8 chunks (8192B) < 16384 -> decrements to 4 chunks (16384B)!
                // - min_slab=65536 -> even 2 chunks (32768B) < 65536 -> 0 dispatches (serial)!
                const uint32_t K = 128u, T = 128u, log_t = 7u;
                const size_t S = 512u, wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22C2C128ull);
                for (size_t ms : {size_t{16384u}, size_t{65536u}}) {
                    FountainConfig cfg{};
                    cfg.parallel_min_work_bytes = 1u;
                    cfg.parallel_min_slab_bytes = ms;
                    cfg.max_parallel_threads = 8u;
                    Workspace ws(FountainEncoder::required_workspace_bytes(
                        K, S, cfg, FountainCachePolicy::Minimal));
                    Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                        K, S, 1u, FountainCachePolicy::Minimal));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                    std::vector<uint8_t> got(wl + 8u), oracle(wl);
                    eval_poly_direct_gf32_oracle(enc.polynomial_planes(), K, T, log_t, S, 300u,
                                                 oracle.data());
                    ObservingParallelFor obs{&pool8, 8u};
                    poison_wire(got, oracle.data(), wl, uint8_t{0xD6u});
                    REQUIRE(std::as_const(enc).emit_repair(300u - T, got.data(), sc, nullptr,
                                                           obs.fn()) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD6u});
                    if (ms == size_t{65536u}) {
                        REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
                    } else if (active_isa() != IsaLevel::Ssse3 &&
                               active_isa() != IsaLevel::Avx128 &&
                               active_isa() != IsaLevel::Neon) {
                        REQUIRE(obs.calls.load(std::memory_order_relaxed) == 1u);
                        REQUIRE(obs.max_count.load(std::memory_order_relaxed) == 4u);
                    }
                }
            }
            // P1-1 Witness A (`Avx2`): row-split `min_slab` suppression falls through to legacy
            // `eval_single_point_legacy_to_{wire,planes}` with strictly 0 dispatches!
            if (isa_supported(IsaLevel::Avx2)) {
                ScopedIsaOverride avx2_guard(IsaLevel::Avx2);
                const uint32_t K = 1024u, T = 1024u, log_t = 10u;
                const size_t S = 512u, L = quarter_plane_bytes(S);
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22C2CA02ull);
                for (size_t ms : {size_t{1024u} * size_t{1024u}, extreme_min_slab}) {
                    FountainConfig cfg{};
                    cfg.parallel_min_work_bytes = 1u;
                    cfg.parallel_min_slab_bytes = ms;
                    Workspace ws(FountainEncoder::required_workspace_bytes(
                        K, S, cfg, FountainCachePolicy::Minimal));
                    Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                        K, S, 1u, FountainCachePolicy::Minimal));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                    std::vector<uint8_t> got(wl + 8u), oracle(wl);
                    std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                    eval_poly_direct_planes_oracle(enc.polynomial_planes(), T, log_t, S, T + 0u,
                                                   o0, o1, o2, o3, oracle.data());
                    ObservingParallelFor obs_w{&pool4, 4u}, obs_p{&pool4, 4u};
                    poison_wire(got, oracle.data(), wl, uint8_t{0xD7u});
                    REQUIRE(std::as_const(enc).emit_repair(0u, got.data(), sc, nullptr,
                                                           obs_w.fn()) == Status::Ok);
                    REQUIRE(obs_w.calls.load(std::memory_order_relaxed) == 0u);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD7u});
                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(std::as_const(enc).emit_repair_planes(0u, qv, sc, obs_p.fn()) ==
                            Status::Ok);
                    REQUIRE(obs_p.calls.load(std::memory_order_relaxed) == 0u);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                }
                // P1-2 regression lock (`Avx2`): `single_emit_cache_rows=1` (`sub_log_n=0`) with
                // qualifying MT (`K=1024, S=512, 4T, min_slab=256`) MUST select zero-scratch MT W-1!
                {
                    FountainConfig cfg{};
                    cfg.parallel_min_work_bytes = 1u;
                    cfg.single_emit_cache_rows = 1u;
                    Workspace ws(FountainEncoder::required_workspace_bytes(
                        K, S, cfg, FountainCachePolicy::Full));
                    Workspace sc(64u + FountainEncoder::required_emit_scratch_bytes(
                                           K, S, 1u, FountainCachePolicy::Full));
                    REQUIRE(sc.alloc_bytes(64u, 64u) != nullptr);
                    const size_t emark = sc.used();
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Full) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                    std::vector<uint8_t> got(wl + 8u), oracle(wl);
                    eval_poly_direct_gf32_oracle(enc.polynomial_planes(), K, T, log_t, S, T + 3u,
                                                 oracle.data());
                    ObservingParallelFor obs_p12{&pool4, 4u};
                    poison_wire(got, oracle.data(), wl, uint8_t{0xDCu});
                    REQUIRE(enc.emit_repair(3u, got.data(), sc, nullptr, obs_p12.fn()) ==
                            Status::Ok);
                    REQUIRE(sc.used() == emark);
                    REQUIRE(sc.high_water_mark() == emark);
                    REQUIRE(obs_p12.calls.load(std::memory_order_relaxed) == 1u);
                    REQUIRE(obs_p12.max_count.load(std::memory_order_relaxed) == 2u);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xDCu});
                }
            }
            // P1-1 / P1-3 Witness B (`Ssse3`): non-native SIMD ISA routes P5 & single-point fallback
            // through `eval_subcoset_planes` -> `parallel_for_plane_slabs`. Use `S=512` (`L=128`,
            // `row_stride <= 256` -> `admit_stride == row_stride` on `const` too!) so all 3 overloads
            // reach `parallel_for_plane_slabs`: positive control (`min_slab=64` -> `calls > 0`) AND
            // strict suppression (`16384`, `SIZE_MAX-63` -> `calls == 0`).
            if (isa_supported(IsaLevel::Ssse3)) {
                ScopedIsaOverride ssse3_guard(IsaLevel::Ssse3);
                const uint32_t K = 512u, T = 512u, log_t = 9u;
                const size_t S = 512u, L = quarter_plane_bytes(S);
                const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
                BlockFixture fx;
                fx.init(K, S, 0x22C2CB03ull);
                for (size_t ms : {size_t{64u}, size_t{16384u}, extreme_min_slab}) {
                    FountainConfig cfg{};
                    cfg.parallel_min_work_bytes = 1u;
                    cfg.parallel_min_slab_bytes = ms;
                    Workspace ws_full(FountainEncoder::required_workspace_bytes(
                        K, S, cfg, FountainCachePolicy::Full));
                    Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                        K, S, 1u, FountainCachePolicy::Full));
                    FountainEncoder enc_full;
                    REQUIRE(enc_full.reset(K, S, ws_full, cfg, FountainCachePolicy::Full) ==
                            Status::Ok);
                    REQUIRE(enc_full.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
                    std::vector<uint8_t> got(wl + 8u), oracle(wl);
                    std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
                    eval_poly_direct_planes_oracle(enc_full.polynomial_planes(), T, log_t, S,
                                                   T + 3u, o0, o1, o2, o3, oracle.data());
                    ObservingParallelFor obs1{&pool4, 4u}, obs2{&pool4, 4u}, obs3{&pool4, 4u};
                    poison_wire(got, oracle.data(), wl, uint8_t{0xD8u});
                    REQUIRE(std::as_const(enc_full).emit_repair(3u, got.data(), sc, nullptr,
                                                                obs1.fn()) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD8u});
                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(std::as_const(enc_full).emit_repair_planes(3u, qv, sc, obs2.fn()) ==
                            Status::Ok);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    poison_wire(got, oracle.data(), wl, uint8_t{0xD9u});
                    REQUIRE(enc_full.emit_repair(3u, got.data(), sc, nullptr, obs3.fn()) ==
                            Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD9u});
                    if (ms == size_t{64u}) {
                        REQUIRE(obs1.calls.load(std::memory_order_relaxed) > 0u);
                        REQUIRE(obs2.calls.load(std::memory_order_relaxed) > 0u);
                        REQUIRE(obs3.calls.load(std::memory_order_relaxed) > 0u);
                    } else {
                        REQUIRE(obs1.calls.load(std::memory_order_relaxed) == 0u);
                        REQUIRE(obs2.calls.load(std::memory_order_relaxed) == 0u);
                        REQUIRE(obs3.calls.load(std::memory_order_relaxed) == 0u);
                    }
                }
                // P1-1 logical `plane_bytes` vs SIMD-padded `work_bytes` boundary witness (`Ssse3`):
                // S=32764 -> L=8191 (2*8191=16382 < 16384, work_bytes=8192) -> 0 dispatches!
                // S=32765 -> L=8192 (2*8192=16384 >= 16384) -> positive control (> 0 dispatches)!
                for (size_t S_edge : {size_t{32764u}, size_t{32765u}}) {
                    const size_t wl_e = FountainEncoder::max_repair_wire_bytes(S_edge);
                    BlockFixture fx_e;
                    fx_e.init(K, S_edge, 0x22C2CB11ull ^ S_edge);
                    FountainConfig cfg{};
                    cfg.parallel_min_work_bytes = 1u;
                    cfg.parallel_min_slab_bytes = 16384u;
                    Workspace ws_e(FountainEncoder::required_workspace_bytes(
                        K, S_edge, cfg, FountainCachePolicy::Full));
                    Workspace sc_e(FountainEncoder::required_emit_scratch_bytes(
                        K, S_edge, 1u, FountainCachePolicy::Full));
                    FountainEncoder enc_e;
                    REQUIRE(enc_e.reset(K, S_edge, ws_e, cfg, FountainCachePolicy::Full) ==
                            Status::Ok);
                    REQUIRE(enc_e.encode_block(fx_e.src_ptrs.data(), pf4) == Status::Ok);
                    std::vector<uint8_t> got_e(wl_e + 8u), oracle_e(wl_e);
                    eval_poly_direct_gf32_oracle(enc_e.polynomial_planes(), K, T, log_t, S_edge,
                                                 T + 3u, oracle_e.data());
                    ObservingParallelFor obs_e{&pool4, 4u};
                    poison_wire(got_e, oracle_e.data(), wl_e, uint8_t{0xDDu});
                    REQUIRE(enc_e.emit_repair(3u, got_e.data(), sc_e, nullptr, obs_e.fn()) ==
                            Status::Ok);
                    check_wire_and_canary(got_e, oracle_e.data(), wl_e, uint8_t{0xDDu});
                    if (S_edge == size_t{32764u}) {
                        REQUIRE(obs_e.calls.load(std::memory_order_relaxed) == 0u);
                    } else {
                        REQUIRE(obs_e.calls.load(std::memory_order_relaxed) > 0u);
                    }
                }
            }

            // (iii) Warm `epoch_dual_` P5 (cache_rows=16) & 1b (cache_rows=0) -> 0 pool dispatches!
            for (size_t ms : {size_t{16384u}, extreme_min_slab}) {
                for (uint32_t cache_r : {uint32_t{16u}, uint32_t{0u}}) {
                    const uint32_t K = 1024u, T = 1024u, log_t = 10u;
                    const size_t S = 1408u, wl = FountainEncoder::max_repair_wire_bytes(S);
                    BlockFixture fx;
                    fx.init(K, S, 0x22C2C003ull ^ ms ^ cache_r);
                    FountainConfig cfg{};
                    cfg.parallel_min_work_bytes = 1u;
                    cfg.parallel_min_slab_bytes = ms;
                    cfg.single_emit_cache_rows = cache_r;
                    Workspace ws(FountainEncoder::required_workspace_bytes(
                        K, S, cfg, FountainCachePolicy::NoDfs));
                    Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                        K, S, 1u, FountainCachePolicy::NoDfs));
                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
                    REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);

                    std::vector<uint8_t> got(wl + 8u), oracle(wl);
                    const uint32_t ep3 = 3u << 16u;
                    for (uint32_t h = 0u; h < 16u; ++h) {
                        REQUIRE(enc.emit_repair(ep3 + h * 64u - T, got.data(), sc) == Status::Ok);
                    }
                    const uint32_t c_probe = ep3 + 20u * 64u;
                    eval_poly_direct_gf32_oracle(enc.polynomial_planes(), K, T, log_t, S, c_probe,
                                                 oracle.data());
                    ObservingParallelFor obs{&pool8, 8u};
                    poison_wire(got, oracle.data(), wl, uint8_t{0xD5u});
                    REQUIRE(enc.emit_repair(c_probe - T, got.data(), sc, nullptr, obs.fn()) ==
                            Status::Ok);
                    REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD5u});
                }
            }
        }

        // Empty-subrange ParallelForFn safety (asserts empty-range task(c, c) actually invoked > 0!)
        {
            const uint32_t K = 1025u, T = 2048u, log_t = 11u;
            const size_t S = 1409u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x22C31025ull);
            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = 64u;
            Workspace ws(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::Minimal));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);

            struct EmptyObs {
                std::atomic<size_t> empty_calls{0u};
                std::atomic<size_t> real_calls{0u};
            } empty_obs{};
            auto empty_dispatch = [](void* uctx, size_t begin, size_t end,
                                     ParallelRangeFn task, void* tctx) noexcept {
                auto* eo = static_cast<EmptyObs*>(uctx);
                eo->empty_calls.fetch_add(1u, std::memory_order_relaxed);
                task(tctx, 0u, begin, begin);
                if (end > begin) {
                    const size_t mid = begin + (end - begin) / 2u;
                    eo->real_calls.fetch_add(1u, std::memory_order_relaxed);
                    task(tctx, 0u, begin, mid);
                    eo->empty_calls.fetch_add(1u, std::memory_order_relaxed);
                    task(tctx, 1u, mid, mid);
                    eo->real_calls.fetch_add(1u, std::memory_order_relaxed);
                    task(tctx, 1u, mid, end);
                }
                eo->empty_calls.fetch_add(1u, std::memory_order_relaxed);
                task(tctx, 2u, end, end);
            };
            ParallelForFn pf_empty{empty_dispatch, &empty_obs, 4u};
            std::vector<uint8_t> got(wl + 8u), oracle(wl);
            eval_poly_direct_gf32_oracle(enc.polynomial_planes(), K, T, log_t, S, T + 7u,
                                         oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0x55u});
            REQUIRE(std::as_const(enc).emit_repair(7u, got.data(), sc, nullptr, pf_empty) ==
                    Status::Ok);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x55u});
            if (active_isa() != IsaLevel::Ssse3 && active_isa() != IsaLevel::Avx128 &&
                active_isa() != IsaLevel::Neon) {
                REQUIRE(empty_obs.empty_calls.load(std::memory_order_relaxed) >= size_t{3u});
                REQUIRE(empty_obs.real_calls.load(std::memory_order_relaxed) >= size_t{2u});
            }
        }

        // (3) 8-thread Clang TSan concurrent stress on ONE shared `const FountainEncoder&`
        //     calling the new Cand 2 `ParallelForFn` overloads (Row-Split S=1409 & Column-Split
        //     S=4097 on shortened K=1025, sharing ONE 4T ThreadPool) with per-iteration poisoning!
        for (size_t S : {size_t{1409u}, size_t{4097u}}) {
            const uint32_t K = 1025u, T = 2048u, log_t = 11u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x22C40000ull ^ S);

            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = 64u;
            Workspace ws(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            constexpr uint32_t kThreads = 8u;
            const uint32_t coords[kThreads] = {
                T + 0u,      T + 17u,     T + 511u,    T + 2047u,
                0x00010005u, 0x00021234u, 0x00150077u, 0x12345679u,
            };
            std::vector<std::vector<uint8_t>> oracles(kThreads, std::vector<uint8_t>(wl));
            std::vector<std::vector<uint8_t>> op0(kThreads), op1(kThreads), op2(kThreads),
                op3(kThreads);
            for (uint32_t i = 0u; i < kThreads; ++i) {
                eval_poly_direct_planes_oracle(poly, T, log_t, S, coords[i], op0[i], op1[i], op2[i],
                                               op3[i], oracles[i].data());
            }

            ObservingParallelFor shared_obs{&pool4, 4u};
            const ParallelForFn shared_pf = shared_obs.fn();
            std::atomic<uint32_t> ready{0u};
            std::atomic<bool> go{false};
            std::vector<std::thread> threads;
            threads.reserve(kThreads);

            for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                threads.emplace_back([&, tid]() {
                    Workspace local_sc(64u + FountainEncoder::required_const_emit_scratch_bytes(
                                                 K, S, 1u));
                    REQUIRE(local_sc.alloc_bytes(64u, 64u) != nullptr);
                    const size_t emark = local_sc.used();
                    std::vector<uint8_t> out(wl + 8u);
                    std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                    QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

                    ready.fetch_add(1u, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }

                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t ci = (tid + it) % kThreads;
                        const uint32_t ridx = coords[ci] - T;
                        if (it == 0u) {
                            poison_wire(out, oracles[ci].data(), wl, uint8_t{0xE1u});
                            size_t wb = size_t{0xDEADBEEFull};
                            REQUIRE(std::as_const(enc).emit_repair(ridx, out.data(), local_sc, &wb,
                                                                   shared_pf) == Status::Ok);
                            REQUIRE(wb == wl);
                            check_wire_and_canary(out, oracles[ci].data(), wl, uint8_t{0xE1u});
                        } else if (it == 1u) {
                            poison_wire(out, oracles[ci].data(), wl, uint8_t{0xE2u});
                            REQUIRE(std::as_const(enc).emit_repair(
                                        ridx, ByteSpan{out.data(), wl}, local_sc, nullptr,
                                        shared_pf) == Status::Ok);
                            check_wire_and_canary(out, oracles[ci].data(), wl, uint8_t{0xE2u});
                        } else {
                            poison_planes(p0, p1, p2, p3, op0[ci], op1[ci], op2[ci], op3[ci]);
                            REQUIRE(std::as_const(enc).emit_repair_planes(ridx, qv, local_sc,
                                                                          shared_pf) == Status::Ok);
                            check_planes(p0, p1, p2, p3, op0[ci], op1[ci], op2[ci], op3[ci]);
                        }
                        REQUIRE(local_sc.used() == emark);
                        if (zero_hwm_ep_host) {
                            REQUIRE(local_sc.high_water_mark() == emark);
                        }
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) < kThreads) {
                std::this_thread::yield();
            }
            go.store(true, std::memory_order_release);
            for (auto& th : threads) {
                th.join();
            }
            if (active_isa() != IsaLevel::Ssse3 && active_isa() != IsaLevel::Avx128 &&
                active_isa() != IsaLevel::Neon) {
                REQUIRE(shared_obs.calls.load(std::memory_order_relaxed) > 0u);
            }
            REQUIRE(enc.active_tier() == enc.base_tier());
            REQUIRE(enc.emitted_repairs() == 0u);
        }
    }

    // ------------------------------------------------------------------------
    // 22d. Differential ISA parity across ALL supported host ISAs (Scalar,
    //      SSSE3, AVX128, AVX2, AVX2+GFNI, AVX512, AVX512+GFNI) using RAII
    //      ScopedIsaOverride for Cand 1b, Cand 1d, Cand P5 (1d+P5 & c_log > q
    //      fallback), and Cand 2 (Row-Split & Column-Split) + legacy crossover!
    // ------------------------------------------------------------------------
    {
        const IsaLevel all_isas[] = {
            IsaLevel::Scalar,   IsaLevel::Neon,   IsaLevel::Ssse3,  IsaLevel::Avx128,
            IsaLevel::Avx2,     IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni,
        };
        struct IsaCase {
            uint32_t K;
            size_t S;
            uint32_t coord;
        };
        const IsaCase isa_cases[] = {
            {128u, 13u, 128u},            // Tier 8 odd-S canary + Cand 1b + P5 + Row-Split
            {128u, 13u, 0x00020010u},     // Tier 32 odd-S + Cand 1b + P5 + Row-Split
            {1040u, 1409u, 2064u},        // Tier 16 shortened q=4 -> gated 1d+P5 + Row-Split!
            {1040u, 1409u, 0x00150030u},  // Tier 32 shortened q=4 -> gated 1d+P5 + Row-Split!
            {1025u, 4097u, 0x00030020u},  // Tier 32 shortened q=0 -> c_log>q fallback + Col-Split!
        };

        for (const IsaCase& tc : isa_cases) {
            const uint32_t K = tc.K;
            const size_t S = tc.S;
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t log_t = floor_log2(T);
            const uint32_t ridx = tc.coord - T;
            const size_t wl = FountainEncoder::packet_wire_bytes(S, K, K + ridx);
            const size_t wl15 = FountainEncoder::packet_wire_bytes(S, K, K + ridx + 15u);
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x22D00000ull ^ (uint64_t(K) << 12u) ^ S ^ tc.coord);

            FountainConfig cfg{};
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = 64u;
            Workspace ws(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::NoDfs));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 1u, FountainCachePolicy::NoDfs));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> oracle0(wl_max), oracle15(wl_max), got(wl_max + 8u);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, tc.coord, oracle0.data());
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, tc.coord + 15u, oracle15.data());

            for (IsaLevel isa : all_isas) {
                if (!isa_supported(isa)) {
                    continue;
                }
                serval::ScopedIsaOverride isa_guard(isa);
                REQUIRE(active_isa() == isa);

                // (1) Cand 1b/1d 1T const (exercises both W-1 & legacy crossover per ISA!)
                poison_wire(got, oracle0.data(), wl, uint8_t{0xC5u});
                size_t wb0 = size_t{0xDEADBEEFull};
                REQUIRE(std::as_const(enc).emit_repair(ridx, got.data(), sc, &wb0) == Status::Ok);
                REQUIRE(wb0 == wl);
                check_wire_and_canary(got, oracle0.data(), wl, uint8_t{0xC5u});

                // (2) Cand 2 4T const (Row-Split or Column-Split, or legacy on Ssse3/Avx128/Neon)
                poison_wire(got, oracle0.data(), wl, uint8_t{0x5Cu});
                wb0 = size_t{0xDEADBEEFull};
                REQUIRE(std::as_const(enc).emit_repair(ridx, got.data(), sc, &wb0, pf4) ==
                        Status::Ok);
                REQUIRE(wb0 == wl);
                check_wire_and_canary(got, oracle0.data(), wl, uint8_t{0x5Cu});

                // (3) Cand P5 cold 16-row fill + suffix checks on BOTH ridx AND ridx+15!
                Workspace ws_p5(FountainEncoder::required_workspace_bytes(
                    K, S, cfg, FountainCachePolicy::NoDfs));
                FountainEncoder enc_p5;
                REQUIRE(enc_p5.reset(K, S, ws_p5, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
                REQUIRE(enc_p5.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);

                poison_wire(got, oracle0.data(), wl, uint8_t{0x3Au});
                wb0 = size_t{0xDEADBEEFull};
                REQUIRE(enc_p5.emit_repair(ridx, got.data(), sc, &wb0) == Status::Ok);
                REQUIRE(wb0 == wl);
                check_wire_and_canary(got, oracle0.data(), wl, uint8_t{0x3Au});

                poison_wire(got, oracle15.data(), wl15, uint8_t{0xA3u});
                size_t wb15 = size_t{0xDEADBEEFull};
                REQUIRE(enc_p5.emit_repair(ridx + 15u, got.data(), zero_scr, &wb15) == Status::Ok);
                REQUIRE(wb15 == wl15);
                check_wire_and_canary(got, oracle15.data(), wl15, uint8_t{0xA3u});
            }
        }
    }
}

// ============================================================================
// Test 23: Wave C-4 Track C4-2 — A1/BUG-07 Backward-Seek Seq DFS, A2 Packed
//          & Strided High-Stage-GF8 Epoch-Dual P5, Fused 2/3-Stage Upper Zeta
//          Rebase Parity, and Sorted-Set Bypass in emit_repair_set
// ============================================================================
void test_wave_c4_m1_encoder_regressions() {
    using namespace serval;
    std::printf("[23] Wave C-4 Track C4-2 (BUG-07 DFS, A2 packed P5, fused zeta, sorted-set)...\n");

    ThreadPool pool4(4u);
    const ParallelForFn pf4 = pool4.parallel_for_fn();
    Workspace zero_scr;

    const IsaLevel all_isas[] = {
        IsaLevel::Avx512Gfni, IsaLevel::Avx512, IsaLevel::Avx2Gfni, IsaLevel::Avx2,
        IsaLevel::Avx128,     IsaLevel::Ssse3,  IsaLevel::Neon,     IsaLevel::Scalar,
    };

    auto poison_wire = [](std::vector<uint8_t>& dst, const uint8_t* oracle_wire, size_t wl,
                          uint8_t canary) noexcept {
        for (size_t i = 0u; i < wl; ++i) {
            dst[i] = static_cast<uint8_t>(oracle_wire[i] ^ uint8_t{0xFFu});
        }
        for (size_t i = wl; i < dst.size(); ++i) {
            dst[i] = canary;
        }
    };
    auto check_wire_and_canary = [](const std::vector<uint8_t>& dst, const uint8_t* oracle_wire,
                                    size_t wl, uint8_t canary) noexcept {
        REQUIRE(std::memcmp(dst.data(), oracle_wire, wl) == 0);
        for (size_t i = wl; i < dst.size(); ++i) {
            REQUIRE(dst[i] == canary);
        }
    };
    auto poison_planes = [](std::vector<uint8_t>& p0, std::vector<uint8_t>& p1,
                            std::vector<uint8_t>& p2, std::vector<uint8_t>& p3,
                            const std::vector<uint8_t>& o0, const std::vector<uint8_t>& o1,
                            const std::vector<uint8_t>& o2,
                            const std::vector<uint8_t>& o3) noexcept {
        for (size_t i = 0u; i < o0.size(); ++i) {
            p0[i] = static_cast<uint8_t>(o0[i] ^ uint8_t{0xFFu});
            p1[i] = static_cast<uint8_t>(o1[i] ^ uint8_t{0xFFu});
            p2[i] = static_cast<uint8_t>(o2[i] ^ uint8_t{0xFFu});
            p3[i] = static_cast<uint8_t>(o3[i] ^ uint8_t{0xFFu});
        }
    };
    auto check_planes = [](const std::vector<uint8_t>& p0, const std::vector<uint8_t>& p1,
                           const std::vector<uint8_t>& p2, const std::vector<uint8_t>& p3,
                           const std::vector<uint8_t>& o0, const std::vector<uint8_t>& o1,
                           const std::vector<uint8_t>& o2,
                           const std::vector<uint8_t>& o3) noexcept {
        REQUIRE(std::memcmp(p0.data(), o0.data(), o0.size()) == 0);
        REQUIRE(std::memcmp(p1.data(), o1.data(), o1.size()) == 0);
        REQUIRE(std::memcmp(p2.data(), o2.data(), o2.size()) == 0);
        REQUIRE(std::memcmp(p3.data(), o3.data(), o3.size()) == 0);
    };

    // ------------------------------------------------------------------------
    // 23a. A1 / BUG-07: Backward-seek sequential DFS continuation in BOTH
    //      emit_repair and emit_repair_planes, preserving high-water frontier
    //      continuation, NoDfs epoch-0 borrow/reclaim, and terminal 0xFFFFFFFF.
    // ------------------------------------------------------------------------
    {
        // (i) Minimal a63-1 witness: K=1024, S=1408, Full, ep2:
        //     (a) batch leaf 3 -> backward batch leaf 0 -> 0-scratch sequential emit at
        //         unevaluated leaf 1 & leaf 2 -> backward hit leaf 0 -> 0-scratch old high-water
        //         leaf 4 MUST STILL succeed;
        //     (b) isolated batch 0 -> batch 3 -> resident single hit leaf 0 -> 0-scratch unseen
        //         single leaf 1 (proves single-hit dfs_last_leaf update enables seq continuation).
        {
            const uint32_t K = 1024u, T = 1024u, log_t = 10u;
            const size_t S = 1408u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x23A10400ull);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u,
                                                                      FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> bbuf(256u * wl), got(wl + 8u), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            const uint32_t ep2 = 2u << 16u;
            sc.reset();
            REQUIRE(enc.emit_repair_batch((ep2 + 3u * 256u) - T, 256u, bptrs.data(), sc) ==
                    Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_batch(ep2 - T, 256u, bptrs.data(), sc) == Status::Ok);

            // Unevaluated leaf 1 (ep2 + 256) promoted with 0 scratch via emit_repair!
            const uint32_t c_lf1 = ep2 + 256u;
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_lf1, oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0xA1u});
            REQUIRE(enc.emit_repair(c_lf1 - T, got.data(), zero_scr) == Status::Ok);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xA1u});

            // Unevaluated leaf 2 (ep2 + 512) promoted with 0 scratch via emit_repair_planes!
            const uint32_t c_lf2 = ep2 + 512u;
            eval_poly_direct_planes_oracle(poly, T, log_t, S, c_lf2, o0, o1, o2, o3, oracle.data());
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(enc.emit_repair_planes(c_lf2 - T, qv, zero_scr) == Status::Ok);
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

            // Backward replay resident leaf 0 (ep2 + 7), then continue at OLD high-water frontier
            // leaf 4 (ep2 + 1024 = next local_blk leaf 0) with 0 scratch!
            REQUIRE(enc.emit_repair((ep2 + 7u) - T, got.data(), zero_scr) == Status::Ok);
            const uint32_t c_lf4 = ep2 + 4u * 256u;
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_lf4, oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0xA2u});
            REQUIRE(enc.emit_repair(c_lf4 - T, got.data(), zero_scr) == Status::Ok);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xA2u});

            // Isolated resident-single backward-hit continuation on fresh epoch 5:
            // batch leaf 0 -> batch leaf 3 (dfs_next_leaf_==4) -> resident single leaf 0
            // (sets dfs_last_leaf=0) -> 0-scratch unseen single leaf 1!
            const uint32_t ep5 = 5u << 16u;
            sc.reset();
            REQUIRE(enc.emit_repair_batch(ep5 - T, 256u, bptrs.data(), sc) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_batch((ep5 + 3u * 256u) - T, 256u, bptrs.data(), sc) ==
                    Status::Ok);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, ep5 + 19u, oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0xA3u});
            REQUIRE(enc.emit_repair((ep5 + 19u) - T, got.data(), zero_scr) == Status::Ok);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xA3u});
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, ep5 + 256u, oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0xA4u});
            REQUIRE(enc.emit_repair((ep5 + 256u) - T, got.data(), zero_scr) == Status::Ok);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xA4u});
        }

        // (ii) Exact BUG-07 repair_gen witness: K=16384 at S=1408 & odd S=1409, ep=15258:
        //      warm leaf 63 -> backward seek to leaf 10 -> zero-scratch sequential continuation
        //      across unevaluated leaves 11..14 via BOTH emit_repair & emit_repair_planes, then
        //      backward-hit leaf 10 -> zero-scratch advance at high-water leaf 64 (local_blk 1)!
        for (size_t S : {size_t{1408u}, size_t{1409u}}) {
            const uint32_t K = 16384u, T = 16384u, log_t = 14u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x23A16384ull ^ S);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u,
                                                                      FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> bbuf(256u * wl), got(wl + 8u), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            const uint32_t ep_1b = 1000000000u & ~0xFFFFu;  // ep = 15258, local_blk = 0
            // Warm leaf 63 (sets dfs_next_leaf_ = 64)
            sc.reset();
            REQUIRE(enc.emit_repair_batch((ep_1b + 63u * 256u) - T, 256u, bptrs.data(), sc, pf4) ==
                    Status::Ok);
            // Backward seek to leaf 10 (sets dfs_last_leaf = 10 while dfs_next_leaf_ stays 64)
            sc.reset();
            REQUIRE(enc.emit_repair_batch((ep_1b + 10u * 256u) - T, 256u, bptrs.data(), sc, pf4) ==
                    Status::Ok);

            // Step sequentially through UNEVALUATED leaves 11..14 using 0 scratch!
            for (uint32_t lf = 11u; lf <= 14u; ++lf) {
                const uint32_t c_start = ep_1b + (lf << 8u);
                const uint32_t c_end = c_start + 255u;
                ScopedEncDiag diag;
                if ((lf & 1u) != 0u) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_start, oracle.data());
                    poison_wire(got, oracle.data(), wl, static_cast<uint8_t>(0xB0u + lf));
                    REQUIRE(enc.emit_repair(c_start - T, got.data(), zero_scr) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, static_cast<uint8_t>(0xB0u + lf));
                    // Verify tail row of promoted leaf hits resident DFS with 0 scratch too
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_end, oracle.data());
                    poison_wire(got, oracle.data(), wl, static_cast<uint8_t>(0xC0u + lf));
                    REQUIRE(enc.emit_repair(c_end - T, got.data(), zero_scr) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, static_cast<uint8_t>(0xC0u + lf));
                } else {
                    eval_poly_direct_planes_oracle(poly, T, log_t, S, c_start, o0, o1, o2, o3,
                                                   oracle.data());
                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(enc.emit_repair_planes(c_start - T, qv, zero_scr) == Status::Ok);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                }
                REQUIRE_ENC_DIAG(detail::fountain_enc_diag_get(kEncDiagMinimalTiled) == 0u);
            }

            // Backward-hit resident leaf 10 via emit_repair_planes -> old high-water leaf 64
            // (ep_1b + 16384 = local_blk 1 leaf 0) STILL promotes with 0 scratch!
            REQUIRE(enc.emit_repair_planes((ep_1b + 10u * 256u) - T, qv, zero_scr) == Status::Ok);
            const uint32_t c_hw = ep_1b + 64u * 256u;
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c_hw, oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0xD4u});
            REQUIRE(enc.emit_repair(c_hw - T, got.data(), zero_scr) == Status::Ok);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xD4u});
        }

        // (iii) NoDfs epoch-0 borrow & epoch-1 reclaim (K=1024, S=1408 & odd S=1409, blk=1)
        for (size_t S : {size_t{1408u}, size_t{1409u}}) {
            const uint32_t K = 1024u, T = 1024u, log_t = 10u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x23A0E000ull ^ S);
            Workspace ws(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
            Workspace sc(64u + FountainEncoder::required_emit_scratch_bytes(
                                   K, S, 1u, FountainCachePolicy::NoDfs));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> bbuf(256u * wl), got(wl + 8u), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            const uint32_t blk1 = T;  // epoch 0, local_blk 1 (coords 1024..2047)
            sc.reset();
            REQUIRE(enc.emit_repair_batch((blk1 + 3u * 256u) - T, 256u, bptrs.data(), sc) ==
                    Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_batch(blk1 - T, 256u, bptrs.data(), sc) == Status::Ok);

            Workspace sc_probe(64u + FountainEncoder::required_emit_scratch_bytes(
                                         K, S, 1u, FountainCachePolicy::NoDfs));
            REQUIRE(sc_probe.alloc_bytes(64u, 64u) != nullptr);
            const size_t mark = sc_probe.used();

            // Unevaluated leaf 1 (blk1 + 256) via emit_repair: 0 bytes allocated (HWM == mark)!
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, blk1 + 256u, oracle.data());
            poison_wire(got, oracle.data(), wl, uint8_t{0xE1u});
            REQUIRE(enc.emit_repair((blk1 + 256u) - T, got.data(), sc_probe) == Status::Ok);
            REQUIRE(sc_probe.high_water_mark() == mark);
            check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xE1u});

            // Unevaluated leaf 2 (blk1 + 512) via emit_repair_planes: 0 bytes allocated!
            eval_poly_direct_planes_oracle(poly, T, log_t, S, blk1 + 512u, o0, o1, o2, o3,
                                           oracle.data());
            poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            REQUIRE(enc.emit_repair_planes((blk1 + 512u) - T, qv, sc_probe) == Status::Ok);
            REQUIRE(sc_probe.high_water_mark() == mark);
            check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

            // Reclaim epoch_dual_ cleanly for Tier-3 epoch 1 after epoch-0 borrow!
            const uint32_t ep1_c = (1u << 16u) + 512u;
            sc.reset();
            REQUIRE(enc.emit_repair_batch(ep1_c - T, 256u, bptrs.data(), sc) == Status::Ok);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, ep1_c + 123u, oracle.data());
            REQUIRE(std::memcmp(bptrs[123u], oracle.data(), wl) == 0);
        }

        // (iv) Terminal 0xFFFFFFFF wrap-free backward-seek continuation (wire & planes!)
        {
            const uint32_t K = 1024u, T = 1024u, log_t = 10u;
            const size_t S = 1408u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x23AFFFFFull);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u,
                                                                      FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> bbuf(256u * wl), got(wl + 8u), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            // Warm leaf 2 (0xFFFFFE00) -> backward seek leaf 0 (0xFFFFFC00) -> 0-scratch seq
            // through leaf 1 (0xFFFFFD00), leaf 2 (0xFFFFFE00), leaf 3 (0xFFFFFF00), 0xFFFFFFFF!
            sc.reset();
            REQUIRE(enc.emit_repair_batch(0xFFFFFE00u - T, 256u, bptrs.data(), sc) == Status::Ok);
            sc.reset();
            REQUIRE(enc.emit_repair_batch(0xFFFFFC00u - T, 256u, bptrs.data(), sc) == Status::Ok);
            for (uint32_t c : {uint32_t{0xFFFFFD00u}, uint32_t{0xFFFFFE00u}, uint32_t{0xFFFFFF00u},
                               uint32_t{0xFFFFFFFFu}}) {
                eval_poly_direct_planes_oracle(poly, T, log_t, S, c, o0, o1, o2, o3, oracle.data());
                poison_wire(got, oracle.data(), wl, uint8_t{0xF9u});
                REQUIRE(enc.emit_repair(c - T, got.data(), zero_scr) == Status::Ok);
                check_wire_and_canary(got, oracle.data(), wl, uint8_t{0xF9u});
                poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                REQUIRE(enc.emit_repair_planes(c - T, qv, zero_scr) == Status::Ok);
                check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
            }
            REQUIRE(enc.emit_repair(FountainEncoder::max_repair_count(K), got.data(), zero_scr) ==
                    Status::CapacityExceeded);
            REQUIRE(enc.emit_repair_planes(FountainEncoder::max_repair_count(K), qv, zero_scr) ==
                    Status::CapacityExceeded);
        }
    }

    // ------------------------------------------------------------------------
    // 23b. A2: Zero-HWM high-stage-GF8 packed & strided eval_subcoset_p5_epoch_dual
    //      across K in {64, 256, 1024, 4096, 16384} (plus K=16 epoch=32 boundary),
    //      S in {256, 1408, 1409, 6016, 6144, 16384, 16385}, ALL cache_rows in
    //      {1, 2, 4, 8, 16}, BOTH emit_repair & emit_repair_planes,
    //      ObservingParallelFor MT dispatch, exact use_w1_p5_epoch_dual HWM parity,
    //      and ALL host-supported ISAs!
    // ------------------------------------------------------------------------
    {
        // P2-A tiny-K epoch_dual_ boundary (K=16, T=16 < 64 -> cache_rows_==0, epoch=32):
        for (size_t S : {size_t{1u}, size_t{63u}, size_t{1408u}, size_t{1409u}}) {
            const uint32_t K = 16u, T = 16u, log_t = 4u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x23B00016ull ^ S);
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::NoDfs));
            const size_t sc_cap = 64u + FountainEncoder::required_emit_scratch_bytes(
                                            K, S, 1u, FountainCachePolicy::NoDfs);
            Workspace sc_prime(sc_cap);
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();
            std::vector<uint8_t> got(wl + 8u), oracle(wl);
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};
            const uint32_t ep32 = 32u << 16u;
            for (uint32_t h = 0u; h < 16u; ++h) {
                sc_prime.reset();
                REQUIRE(enc.emit_repair(ep32 + h * 128u - T, got.data(), sc_prime) == Status::Ok);
            }
            for (uint32_t c : {ep32, ep32 + 9u, ep32 + 4096u + 5u}) {
                eval_poly_direct_planes_oracle(poly, T, log_t, S, c, o0, o1, o2, o3, oracle.data());
                for (IsaLevel isa : all_isas) {
                    if (!isa_supported(isa)) continue;
                    serval::ScopedIsaOverride isa_guard(isa);
                    sc_prime.reset();
                    poison_wire(got, oracle.data(), wl, uint8_t{0x61u});
                    REQUIRE(enc.emit_repair(c - T, got.data(), sc_prime) == Status::Ok);
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x61u});
                    sc_prime.reset();
                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(enc.emit_repair_planes(c - T, qv, sc_prime) == Status::Ok);
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                }
            }
        }

        struct A2Case {
            uint32_t K;
            size_t S;
            uint32_t cache_rows;
            bool use_mt;
        };
        const A2Case a2_cases[] = {
            {64u, 1408u, 16u, false},   // packed MTU, nz_a_cnt==1, sub_log_n==4 (hi_bits==0)
            {64u, 256u, 1u, false},     // P1-1: cache_rows=1 (sub_log_n=0, nz_u_cnt <= 64 batched!)
            {256u, 1408u, 2u, false},   // packed MTU, nz_a_cnt==1, sub_log_n==1 (nz_u_cnt <= 128)
            {256u, 1409u, 4u, false},   // P1-1: cache_rows=4 (sub_log_n=2), strided odd-S
            {1024u, 1408u, 16u, false}, // packed MTU, nz_a_cnt > 1 (4 blocks)
            {1024u, 6016u, 16u, false}, // true max packed stride: dual_bytes==dual_stride==3008<=3072
            {1024u, 6144u, 8u, false},  // alias-padded past packed cap: dual_stride==3136 -> range
            {1024u, 16385u, 4u, false}, // wide odd-S 2-chunk serial tail (L=4097 = 4096 + 1)
            {1024u, 16384u, 16u, true}, // wide MT column-parallel (ObservingParallelFor)
            {4096u, 1408u, 16u, false}, // packed MTU, nz_a_cnt > 8 (tests AVX2 gf8_batch=8)
            {4096u, 1409u, 16u, true},  // strided odd-S MT (ObservingParallelFor, nz_a_cnt > 8)
            {16384u, 1408u, 16u, false}, // packed MTU, nz_a_cnt <= 64 > 16 (AVX-512 gf8_batch=16!)
        };

        auto expect_epoch_dual_p5 = [](IsaLevel isa, uint32_t epoch_rows, size_t plane_bytes,
                                       bool mt_active) noexcept -> bool {
            if (isa == IsaLevel::Neon || isa == IsaLevel::Avx128 || isa == IsaLevel::Ssse3) {
                return false;
            }
            if (isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx2Gfni) {
                return true;
            }
            if (mt_active || plane_bytes >= size_t{1024u}) {
                return true;
            }
            if (isa == IsaLevel::Avx2 || isa == IsaLevel::Avx512) {
                return epoch_rows >= uint32_t{16384u};
            }
            return false;  // Scalar 1T small/MTU -> legacy fft_subcoset_gf16
        };

        for (const A2Case& tc : a2_cases) {
            const uint32_t K = tc.K;
            const size_t S = tc.S;
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t log_t = floor_log2(T);
            const uint32_t epoch_rows = std::min<uint32_t>(T, uint32_t{65536u});
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x23B00000ull ^ (uint64_t(K) << 16u) ^ S ^ tc.cache_rows);

            FountainConfig cfg{};
            cfg.single_emit_cache_rows = tc.cache_rows;
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = 64u;

            Workspace ws(
                FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::NoDfs));
            const size_t sc_cap = 64u + FountainEncoder::required_emit_scratch_bytes(
                                            K, S, 1u, FountainCachePolicy::NoDfs);
            Workspace sc_prime(sc_cap);
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> got(wl + 8u), oracle(wl), oracle_tail(wl);
            std::vector<uint8_t> o0(L), o1(L), o2(L), o3(L);
            std::vector<uint8_t> ot0(L), ot1(L), ot2(L), ot3(L);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            const uint32_t ep = 15258u << 16u;
            // Warm epoch_dual_ with 16 scattered hits
            for (uint32_t h = 0u; h < 16u; ++h) {
                const uint32_t c = ep + h * 128u + 1u;
                sc_prime.reset();
                REQUIRE(enc.emit_repair(c - T, got.data(), sc_prime) == Status::Ok);
            }

            // Probe coords: z16 == 0 (offset 0), mid-block nonzero, and multi-block high offset!
            const uint32_t probe_coords[] = {
                ep + 0u,
                ep + (T / 2u) + 17u,
                ep + 37123u,
            };

            for (uint32_t c : probe_coords) {
                eval_poly_direct_planes_oracle(poly, T, log_t, S, c, o0, o1, o2, o3, oracle.data());
                const uint32_t c_tail = (c & ~(tc.cache_rows - 1u)) + (tc.cache_rows - 1u);
                eval_poly_direct_planes_oracle(poly, T, log_t, S, c_tail, ot0, ot1, ot2, ot3,
                                               oracle_tail.data());

                for (IsaLevel isa : all_isas) {
                    if (!isa_supported(isa)) {
                        continue;
                    }
                    serval::ScopedIsaOverride isa_guard(isa);
                    const bool expect_p5 = expect_epoch_dual_p5(isa, epoch_rows, L, tc.use_mt);

                    // (1) Probe emit_repair (wire + tail canary + exact HWM + MT observer + zero_scr)
                    const uint32_t evict_c = ep + 51200u;
                    sc_prime.reset();
                    REQUIRE(enc.emit_repair(evict_c - T, got.data(), sc_prime) == Status::Ok);

                    Workspace sc_probe(sc_cap);
                    REQUIRE(sc_probe.alloc_bytes(64u, 64u) != nullptr);
                    const size_t mark = sc_probe.used();

                    ObservingParallelFor obs{&pool4, 4u};
                    const ParallelForFn pf_call = tc.use_mt ? obs.fn() : ParallelForFn{};

                    poison_wire(got, oracle.data(), wl, uint8_t{0x6Au});
                    REQUIRE(enc.emit_repair(c - T, got.data(), sc_probe, nullptr, pf_call) ==
                            Status::Ok);
                    REQUIRE(sc_probe.used() == mark);
                    if (expect_p5) {
                        REQUIRE(sc_probe.high_water_mark() == mark);
                        if (tc.use_mt) {
                            REQUIRE(obs.calls.load(std::memory_order_relaxed) >= 1u);
                            REQUIRE(obs.max_count.load(std::memory_order_relaxed) >= size_t{2u});
                        }
                    } else {
                        REQUIRE(sc_probe.high_water_mark() > mark);
                    }
                    check_wire_and_canary(got, oracle.data(), wl, uint8_t{0x6Au});

                    poison_wire(got, oracle_tail.data(), wl, uint8_t{0x6Bu});
                    REQUIRE(enc.emit_repair(c_tail - T, got.data(), zero_scr) == Status::Ok);
                    check_wire_and_canary(got, oracle_tail.data(), wl, uint8_t{0x6Bu});

                    // (2) Probe emit_repair_planes (re-evict micro-cache, fresh marked scratch,
                    //     complement-poison all 4*L plane bytes, exact HWM + MT observer + zero_scr!)
                    sc_prime.reset();
                    REQUIRE(enc.emit_repair(evict_c - T, got.data(), sc_prime) == Status::Ok);

                    Workspace sc_probe_pl(sc_cap);
                    REQUIRE(sc_probe_pl.alloc_bytes(64u, 64u) != nullptr);
                    const size_t mark_pl = sc_probe_pl.used();

                    ObservingParallelFor obs_pl{&pool4, 4u};
                    const ParallelForFn pf_call_pl = tc.use_mt ? obs_pl.fn() : ParallelForFn{};

                    poison_planes(p0, p1, p2, p3, o0, o1, o2, o3);
                    REQUIRE(enc.emit_repair_planes(c - T, qv, sc_probe_pl, pf_call_pl) ==
                            Status::Ok);
                    REQUIRE(sc_probe_pl.used() == mark_pl);
                    if (expect_p5) {
                        REQUIRE(sc_probe_pl.high_water_mark() == mark_pl);
                        if (tc.use_mt) {
                            REQUIRE(obs_pl.calls.load(std::memory_order_relaxed) >= 1u);
                            REQUIRE(obs_pl.max_count.load(std::memory_order_relaxed) >= size_t{2u});
                        }
                    } else {
                        REQUIRE(sc_probe_pl.high_water_mark() > mark_pl);
                    }
                    check_planes(p0, p1, p2, p3, o0, o1, o2, o3);

                    poison_planes(p0, p1, p2, p3, ot0, ot1, ot2, ot3);
                    REQUIRE(enc.emit_repair_planes(c_tail - T, qv, zero_scr) == Status::Ok);
                    check_planes(p0, p1, p2, p3, ot0, ot1, ot2, ot3);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 23c. Fused 2/3-Stage Upper Zeta Rebase Oracle Parity:
    //      compact stride <= 4096 (S=1408, odd S=1409) & wide stride > 4096
    //      (S=16384), across K in {1024, 4096, 16384}, direct & carry-0 C0
    //      differential rebase (2->3, 14->15), 1T & 4T (pf4), and diverse
    //      active-bit counts covering num_active % 3 in {0, 1, 2}.
    // ------------------------------------------------------------------------
    {
        struct ZetaCase {
            uint32_t K;
            size_t S;
            bool use_mt;
        };
        const ZetaCase z_cases[] = {
            {1024u, 1408u, false},
            {1024u, 1409u, true},
            {4096u, 1408u, false},
            {4096u, 1409u, true},
            {4096u, 16384u, false},  // wide stride > 4096 -> 1-stage fallback
            {16384u, 1408u, false},  // 3-stage inner tiles + 2-stage outer stages!
            {16384u, 1408u, true},   // 4T row-parallel + dual-zeta parallel
        };
        // Epochs with diverse active-bit counts & carry-0 differential transitions (2->3, 14->15)
        const uint32_t epochs[] = {1u, 2u, 3u, 7u, 14u, 15u, 31u, 0x3B5Au};

        for (const ZetaCase& tc : z_cases) {
            const uint32_t K = tc.K;
            const size_t S = tc.S;
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t log_t = floor_log2(T);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x23C00000ull ^ (uint64_t(K) << 12u) ^ S);

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(K, S, 1u,
                                                                      FountainCachePolicy::Full));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf4) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            std::vector<uint8_t> bbuf(256u * wl), oracle(wl);
            std::vector<uint8_t*> bptrs(256u);
            for (uint32_t i = 0u; i < 256u; ++i) bptrs[i] = bbuf.data() + i * wl;
            const ParallelForFn pf_call = tc.use_mt ? pf4 : ParallelForFn{};

            for (uint32_t ep : epochs) {
                const uint32_t c0 = (ep << 16u) + 512u;
                sc.reset();
                REQUIRE(enc.emit_repair_batch(c0 - T, 256u, bptrs.data(), sc, pf_call) ==
                        Status::Ok);
                for (uint32_t off : {uint32_t{0u}, uint32_t{137u}, uint32_t{255u}}) {
                    eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, c0 + off, oracle.data());
                    REQUIRE(std::memcmp(bptrs[off], oracle.data(), wl) == 0);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 23d. Sorted-Set Bypass in emit_repair_set:
    //      full independent direct oracle & per-slot complement-canary proof on
    //      EVERY distinct index and EVERY duplicate slot (both separate & aliased
    //      final duplicate pointers, incl. Tier-8 trailing bytes on S=37), plus
    //      count={0,1}, all-equal duplicates, MT & const parity, and exact-byte
    //      mixed-tier tight-scratch boundary (8831 B fail / 8832 B pass)!
    // ------------------------------------------------------------------------
    {
        struct SetCase {
            uint32_t K;
            size_t S;
            std::vector<uint32_t> asc_indices;
        };

        std::vector<uint32_t> set_507;
        for (uint32_t i = 0u; i < 512u; ++i) {
            if ((i & 1u) == 0u || i == 1u) set_507.push_back(i);
        }
        for (uint32_t i = 512u; i < 1012u && set_507.size() < 507u; i += 2u) {
            set_507.push_back(i);
        }

        std::vector<uint32_t> set_sparse;
        for (uint32_t b = 0u; b < 20u; ++b) {
            set_sparse.push_back(b * 1024u + (b * 17u) % 1024u);
            set_sparse.push_back(b * 1024u + (b * 17u + 500u) % 1024u);
        }
        std::sort(set_sparse.begin(), set_sparse.end());

        std::vector<uint32_t> set_mixed = {
            0u, 3u, 63u, 191u,           // Tier 8 (coords 64..255, wl=37 < wl_max=40!)
            192u, 255u, 4096u, 65471u,   // Tier 16 (coords 256..65535)
            65472u, 131072u, 0xFFFFFFFFu - 64u,  // Tier 32 (up to 0xFFFFFFFF!)
        };

        const SetCase set_cases[] = {
            {1024u, 1408u, set_507},
            {1024u, 1409u, set_sparse},
            {64u, 37u, set_mixed},
        };

        for (const SetCase& tc : set_cases) {
            const uint32_t K = tc.K;
            const size_t S = tc.S;
            const uint32_t T = FountainEncoder::domain_size(K);
            const uint32_t log_t = floor_log2(T);
            const size_t wl_max = FountainEncoder::max_repair_wire_bytes(S);
            const size_t slot_stride = wl_max + size_t{8u};
            BlockFixture fx;
            fx.init(K, S, 0x23D00000ull ^ (uint64_t(K) << 12u) ^ S);

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            // Precompute direct independent oracle & exact wire length for EVERY distinct index!
            const uint32_t n = static_cast<uint32_t>(tc.asc_indices.size());
            std::vector<std::vector<uint8_t>> oracles(n, std::vector<uint8_t>(wl_max));
            std::vector<size_t> wls(n);
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t ridx = tc.asc_indices[i];
                wls[i] = FountainEncoder::packet_wire_bytes(S, K, K + ridx);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + ridx, oracles[i].data());
            }

            auto poison_slots = [&](std::vector<uint8_t>& slab,
                                    const std::vector<uint32_t>& oracle_map,
                                    uint8_t base_can) noexcept {
                for (size_t s = 0u; s < oracle_map.size(); ++s) {
                    const uint32_t oi = oracle_map[s];
                    const size_t wl = wls[oi];
                    const uint8_t can = static_cast<uint8_t>(base_can ^ static_cast<uint8_t>(s));
                    uint8_t* const dst = slab.data() + s * slot_stride;
                    for (size_t b = 0u; b < wl; ++b) {
                        dst[b] = static_cast<uint8_t>(oracles[oi][b] ^ uint8_t{0xFFu});
                    }
                    for (size_t b = wl; b < slot_stride; ++b) {
                        dst[b] = can;
                    }
                }
            };
            auto verify_slots = [&](const std::vector<uint8_t>& slab,
                                    const std::vector<uint32_t>& oracle_map,
                                    uint8_t base_can) noexcept {
                for (size_t s = 0u; s < oracle_map.size(); ++s) {
                    const uint32_t oi = oracle_map[s];
                    const size_t wl = wls[oi];
                    const uint8_t can = static_cast<uint8_t>(base_can ^ static_cast<uint8_t>(s));
                    const uint8_t* const dst = slab.data() + s * slot_stride;
                    REQUIRE(std::memcmp(dst, oracles[oi].data(), wl) == 0);
                    // Verifies Tier-8 trailing slack bytes [wl, wl_max) AND 8B guard canary!
                    for (size_t b = wl; b < slot_stride; ++b) {
                        REQUIRE(dst[b] == can);
                    }
                }
            };

            Workspace sc(FountainEncoder::required_emit_set_scratch_bytes(K, S, n + 4u, 4u));

            // 1. Strictly ascending (mutable 1T, const 1T, mutable 4T, const 4T),
            //    reversed, and adjacent-swap — EVERY slot verified against direct oracle + canary!
            std::vector<uint32_t> id_map(n), rev_map(n), swap_map(n);
            std::vector<uint32_t> rev_idx(n), swap_idx = tc.asc_indices;
            for (uint32_t i = 0u; i < n; ++i) {
                id_map[i] = i;
                rev_map[i] = n - 1u - i;
                rev_idx[i] = tc.asc_indices[n - 1u - i];
                swap_map[i] = i;
            }
            std::swap(swap_idx[n - 2u], swap_idx[n - 1u]);
            std::swap(swap_map[n - 2u], swap_map[n - 1u]);

            std::vector<uint8_t> slab(n * slot_stride);
            std::vector<uint8_t*> ptrs(n);
            for (uint32_t i = 0u; i < n; ++i) ptrs[i] = slab.data() + i * slot_stride;

            // (a) Strictly ascending mutable 1T
            poison_slots(slab, id_map, uint8_t{0x11u});
            sc.reset();
            REQUIRE(enc.emit_repair_set(tc.asc_indices.data(), n, ptrs.data(), sc) == Status::Ok);
            verify_slots(slab, id_map, uint8_t{0x11u});

            // (b) Strictly ascending const 1T
            poison_slots(slab, id_map, uint8_t{0x22u});
            sc.reset();
            REQUIRE(std::as_const(enc).emit_repair_set(tc.asc_indices.data(), n, ptrs.data(), sc) ==
                    Status::Ok);
            verify_slots(slab, id_map, uint8_t{0x22u});

            // (c) Strictly ascending mutable 4T & const 4T
            poison_slots(slab, id_map, uint8_t{0x33u});
            sc.reset();
            REQUIRE(enc.emit_repair_set(tc.asc_indices.data(), n, ptrs.data(), sc, pf4) ==
                    Status::Ok);
            verify_slots(slab, id_map, uint8_t{0x33u});

            poison_slots(slab, id_map, uint8_t{0x44u});
            sc.reset();
            REQUIRE(std::as_const(enc).emit_repair_set(tc.asc_indices.data(), n, ptrs.data(), sc,
                                                       pf4) == Status::Ok);
            verify_slots(slab, id_map, uint8_t{0x44u});

            // (d) Reversed order (forces full std::sort)
            poison_slots(slab, rev_map, uint8_t{0x55u});
            sc.reset();
            REQUIRE(enc.emit_repair_set(rev_idx.data(), n, ptrs.data(), sc) == Status::Ok);
            verify_slots(slab, rev_map, uint8_t{0x55u});

            // (e) Adjacent-swap only at final pair (breaks order at index n-1)
            poison_slots(slab, swap_map, uint8_t{0x66u});
            sc.reset();
            REQUIRE(enc.emit_repair_set(swap_idx.data(), n, ptrs.data(), sc) == Status::Ok);
            verify_slots(slab, swap_map, uint8_t{0x66u});

            // 2. Nondecreasing with duplicates (start, middle, end): verify EVERY SINGLE physical
            //    slot (all `nd` slots!) for BOTH separate destination buffers AND aliased tail ptr!
            std::vector<uint32_t> dup_idx, dup_map;
            dup_idx.push_back(tc.asc_indices.front());
            dup_map.push_back(0u);
            for (uint32_t i = 0u; i < n; ++i) {
                dup_idx.push_back(tc.asc_indices[i]);
                dup_map.push_back(i);
                if (i == n / 2u) {
                    dup_idx.push_back(tc.asc_indices[i]);
                    dup_map.push_back(i);
                }
            }
            dup_idx.push_back(tc.asc_indices.back());
            dup_map.push_back(n - 1u);
            const uint32_t nd = static_cast<uint32_t>(dup_idx.size());

            // (a) All `nd` separate physical buffers — check every single slot 0..nd-1!
            std::vector<uint8_t> dup_slab(nd * slot_stride);
            std::vector<uint8_t*> p_dup(nd);
            for (uint32_t i = 0u; i < nd; ++i) p_dup[i] = dup_slab.data() + i * slot_stride;
            poison_slots(dup_slab, dup_map, uint8_t{0x77u});
            sc.reset();
            REQUIRE(enc.emit_repair_set(dup_idx.data(), nd, p_dup.data(), sc) == Status::Ok);
            verify_slots(dup_slab, dup_map, uint8_t{0x77u});

            // (b) Aliased final duplicate (`p_dup[nd - 1] == p_dup[nd - 2]`) — check all 0..nd-2!
            std::vector<uint32_t> dup_map_alias(dup_map.begin(), dup_map.end() - 1);
            poison_slots(dup_slab, dup_map_alias, uint8_t{0x88u});
            p_dup[nd - 1u] = p_dup[nd - 2u];
            sc.reset();
            REQUIRE(enc.emit_repair_set(dup_idx.data(), nd, p_dup.data(), sc) == Status::Ok);
            verify_slots(dup_slab, dup_map_alias, uint8_t{0x88u});

            // 3. Edge counts: count == 0, count == 1, and all-equal duplicates [r0, r0, r0, r0]
            REQUIRE(enc.emit_repair_set(nullptr, 0u, nullptr, zero_scr) == Status::Ok);
            std::vector<uint32_t> one_map = {n / 2u};
            std::vector<uint8_t> one_slab(slot_stride);
            uint8_t* one_ptr = one_slab.data();
            poison_slots(one_slab, one_map, uint8_t{0x99u});
            sc.reset();
            REQUIRE(enc.emit_repair_set(&tc.asc_indices[n / 2u], 1u, &one_ptr, sc) == Status::Ok);
            verify_slots(one_slab, one_map, uint8_t{0x99u});

            const uint32_t eq_r = tc.asc_indices[0u];
            const uint32_t eq_idx[4] = {eq_r, eq_r, eq_r, eq_r};
            std::vector<uint32_t> eq_map = {0u, 0u, 0u, 0u};
            std::vector<uint8_t> eq_slab(4u * slot_stride);
            uint8_t* eq_ptrs[4] = {eq_slab.data(), eq_slab.data() + slot_stride,
                                   eq_slab.data() + 2u * slot_stride,
                                   eq_slab.data() + 3u * slot_stride};
            poison_slots(eq_slab, eq_map, uint8_t{0xAAu});
            sc.reset();
            REQUIRE(enc.emit_repair_set(eq_idx, 4u, eq_ptrs, sc) == Status::Ok);
            verify_slots(eq_slab, eq_map, uint8_t{0xAAu});

            // 4. Tight-scratch atomic non-mutation parity on strictly ascending vs unsorted,
            //    plus exact-byte boundary (8831 B fail / 8832 B pass) on mixed-tier K=64 S=37!
            Workspace tiny_sc(size_t{256u});
            std::vector<uint8_t> sentinel(n * slot_stride, uint8_t{0x5Cu});
            std::vector<uint8_t*> p_sent(n);
            for (uint32_t i = 0u; i < n; ++i) p_sent[i] = sentinel.data() + i * slot_stride;
            REQUIRE(enc.emit_repair_set(tc.asc_indices.data(), n, p_sent.data(), tiny_sc) ==
                    Status::WorkspaceTooSmall);
            for (uint8_t b : sentinel) REQUIRE(b == uint8_t{0x5Cu});
            REQUIRE(enc.emit_repair_set(rev_idx.data(), n, p_sent.data(), tiny_sc) ==
                    Status::WorkspaceTooSmall);
            for (uint8_t b : sentinel) REQUIRE(b == uint8_t{0x5Cu});

            if (K == 64u && S == 37u && n == 11u) {
                // Exact mixed-tier minimum: metadata (192+64+64+64+256 = 640 B) +
                // min_half_overall (32 * 64 * 4 = 8192 B) == 8832 B!
                // Use Workspace::from_external so capacity is exact (unrounded) 8831 vs 8832 B.
                alignas(kWorkspaceAlignment) std::array<uint8_t, 8832u> exact_buf{};
                Workspace exact_fail = Workspace::from_external(exact_buf.data(), size_t{8831u});
                REQUIRE(exact_fail.capacity() == size_t{8831u});
                REQUIRE(enc.emit_repair_set(tc.asc_indices.data(), n, p_sent.data(), exact_fail) ==
                        Status::WorkspaceTooSmall);
                for (uint8_t b : sentinel) REQUIRE(b == uint8_t{0x5Cu});
                exact_fail.reset();
                REQUIRE(enc.emit_repair_set(rev_idx.data(), n, p_sent.data(), exact_fail) ==
                        Status::WorkspaceTooSmall);
                for (uint8_t b : sentinel) REQUIRE(b == uint8_t{0x5Cu});

                Workspace exact_pass = Workspace::from_external(exact_buf.data(), size_t{8832u});
                REQUIRE(exact_pass.capacity() == size_t{8832u});
                poison_slots(slab, id_map, uint8_t{0xBBu});
                REQUIRE(enc.emit_repair_set(tc.asc_indices.data(), n, ptrs.data(), exact_pass) ==
                        Status::Ok);
                verify_slots(slab, id_map, uint8_t{0xBBu});
                exact_pass.reset();
                poison_slots(slab, rev_map, uint8_t{0xCCu});
                REQUIRE(enc.emit_repair_set(rev_idx.data(), n, ptrs.data(), exact_pass) ==
                        Status::Ok);
                verify_slots(slab, rev_map, uint8_t{0xCCu});
            }
        }
    }
}

// ============================================================================
// Test 24: Pass-2 Surgical Closure Regressions
//   - 24a (a63-2 P1-01): parallel_min_slab_bytes enforcement across ALL 3
//       FountainEncoder parallel dispatch sites (flush_coset_wave_stateless
//       non-tiled + tiled + multi-coset grouping, finalize_source streaming
//       butterflies, and emit_repair_batch multi-block epoch dispatch), plus
//       positive multi-worker dispatch controls when min_slab is satisfied.
//   - 24b (a63-4 P1-C2): zero caller output pointer bit-patterns left inside
//       external Workspace scratch after emit_repair_set across ALL 4 pointer-
//       table paths (1c single-worker, 1a multi-block parallel, 1b column-slab
//       parallel, and sparse Tier-2/Tier-3 try_emit_chunk_sparse normal +
//       tight-scratch early-return fallback).
//   - 24c (a63-2 P2-06 / P2-15): warm P5 maximum simultaneous contraction
//       (num_hi = 256 && num_mid = 256) at K=65535, S in {128 packed, 65
//       strided}, NoDfs, single_emit_cache_rows=1, repair_idx=0xFFFEFFFF
//       (coord 0xFFFFFFFF), both emit_repair & emit_repair_planes with
//       micro-cache eviction between them, complement poisoning, tail canaries,
//       direct GF(2^32) oracle, and exact scratch HWM across host ISAs.
// ============================================================================

static void test_pass2_p1_and_p2_regressions() {
    std::printf(
        "[Test 24] Pass-2 regressions (P1-01 min_slab x3, P1-C2 scratch ptr zeroing, P2-15 max-P5)...\n");

    using serval::ConstQuarterPlaneView;
    using serval::FountainCachePolicy;
    using serval::FountainConfig;
    using serval::FountainEncoder;
    using serval::IsaLevel;
    using serval::ParallelForFn;
    using serval::QuarterPlaneView;
    using serval::Status;
    using serval::ThreadPool;
    using serval::Workspace;
    using serval::floor_log2;
    using serval::isa_supported;
    using serval::quarter_plane_bytes;

    ThreadPool pool2(2u);
    ThreadPool pool4(4u);

    auto reset_obs = [](ObservingParallelFor& obs) noexcept {
        obs.calls.store(0u, std::memory_order_relaxed);
        obs.max_count.store(0u, std::memory_order_relaxed);
        obs.min_count.store(std::numeric_limits<size_t>::max(), std::memory_order_relaxed);
    };

    // ------------------------------------------------------------------------
    // 24a. P1-01: parallel_min_slab_bytes across all 3 encoder dispatch sites
    // ------------------------------------------------------------------------
    {
        // (1) flush_coset_wave_stateless: non-tiled (K=64, S=64) AND tiled (K=64, S=2048)
        for (size_t S : {size_t{64u}, size_t{2048u}}) {
            const uint32_t K = 64u;
            const uint32_t start_ridx = 65472u;  // coord = 65536 (Tier 3)
            const uint32_t count = 128u;         // 2 full 64-row cosets
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x24A10000ull ^ S);

            // 1T ground-truth reference
            Workspace ws_ref(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
            Workspace sc_ref(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Minimal));
            FountainEncoder enc_ref;
            REQUIRE(enc_ref.reset(K, S, ws_ref, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_ref.encode_block(fx.src_ptrs.data()) == Status::Ok);
            std::vector<uint8_t> ref_buf(count * wl);
            std::vector<uint8_t*> ref_ptrs(count);
            for (uint32_t i = 0u; i < count; ++i) ref_ptrs[i] = ref_buf.data() + i * wl;
            REQUIRE(enc_ref.emit_repair_batch(start_ridx, count, ref_ptrs.data(), sc_ref) ==
                    Status::Ok);

            // (a) Negative check: min_slab = 1 MiB >> 4 KiB / 128 KiB per coset -> strictly serial!
            FountainConfig cfg_hi{};
            cfg_hi.max_parallel_threads = 2u;
            cfg_hi.parallel_min_work_bytes = 1u;
            cfg_hi.parallel_min_slab_bytes = size_t{1u} << 20u;

            Workspace ws_hi(FountainEncoder::required_workspace_bytes(
                K, S, cfg_hi, FountainCachePolicy::Minimal));
            Workspace sc_hi(FountainEncoder::required_emit_scratch_bytes(
                K, S, 2u, FountainCachePolicy::Minimal));
            FountainEncoder enc_hi;
            REQUIRE(enc_hi.reset(K, S, ws_hi, cfg_hi, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_hi.encode_block(fx.src_ptrs.data()) == Status::Ok);

            std::vector<uint8_t> got_buf(count * wl, uint8_t{0xC3u});
            std::vector<uint8_t*> got_ptrs(count);
            for (uint32_t i = 0u; i < count; ++i) got_ptrs[i] = got_buf.data() + i * wl;

            ObservingParallelFor obs{&pool2, 2u};
            sc_hi.reset();
            REQUIRE(enc_hi.emit_repair_batch(start_ridx, count, got_ptrs.data(), sc_hi,
                                             obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);

            // Const overload must also stay strictly serial!
            std::fill(got_buf.begin(), got_buf.end(), uint8_t{0xC4u});
            reset_obs(obs);
            sc_hi.reset();
            REQUIRE(std::as_const(enc_hi).emit_repair_batch(
                        start_ridx, count, got_ptrs.data(), sc_hi, obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);

            // (b) Positive check: min_slab = K * S (exact 1 coset payload = 4 KiB / 128 KiB)
            //     forces max_slabs == 1 < eff_coset_threads(2) -> try_coset_parallel == true,
            //     disables Column-Tile Branch 2 and pack_pf fallback, guaranteeing ONLY
            //     plan_coset_wave_workers (calls == 1, max_count == 2) fires on BOTH
            //     non-tiled (S=64) and tiled (S=2048) paths (mutable & const)!
            FountainConfig cfg_lo = cfg_hi;
            cfg_lo.parallel_min_slab_bytes = static_cast<size_t>(K) * S;
            Workspace ws_lo(FountainEncoder::required_workspace_bytes(
                K, S, cfg_lo, FountainCachePolicy::Minimal));
            Workspace sc_lo(FountainEncoder::required_emit_scratch_bytes(
                K, S, 2u, FountainCachePolicy::Minimal));
            FountainEncoder enc_lo;
            REQUIRE(enc_lo.reset(K, S, ws_lo, cfg_lo, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_lo.encode_block(fx.src_ptrs.data()) == Status::Ok);

            std::fill(got_buf.begin(), got_buf.end(), uint8_t{0xC5u});
            reset_obs(obs);
            sc_lo.reset();
            REQUIRE(enc_lo.emit_repair_batch(start_ridx, count, got_ptrs.data(), sc_lo,
                                             obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 1u);
            REQUIRE(obs.max_count.load(std::memory_order_relaxed) == size_t{2u});
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);

            std::fill(got_buf.begin(), got_buf.end(), uint8_t{0xC6u});
            reset_obs(obs);
            sc_lo.reset();
            REQUIRE(std::as_const(enc_lo).emit_repair_batch(
                        start_ridx, count, got_ptrs.data(), sc_lo, obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 1u);
            REQUIRE(obs.max_count.load(std::memory_order_relaxed) == size_t{2u});
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);
        }

        // (1c) flush_coset_wave_stateless contiguous grouping: 4 cosets x 4 KiB = 16 KiB,
        //      min_slab = 8 KiB, 4T -> MUST group into EXACTLY 2 workers (not 4), mutable & const!
        {
            const uint32_t K = 64u;
            const size_t S = 64u;
            const uint32_t start_ridx = 65472u;
            const uint32_t count = 256u;  // 4 cosets x 4,096 B
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x24A1C05Eull);

            FountainConfig cfg{};
            cfg.max_parallel_threads = 4u;
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = size_t{8192u};  // 2 cosets per worker

            Workspace ws(FountainEncoder::required_workspace_bytes(
                K, S, cfg, FountainCachePolicy::Minimal));
            Workspace sc(FountainEncoder::required_emit_scratch_bytes(
                K, S, 4u, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

            std::vector<uint8_t> ref_buf(count * wl), got_buf(count * wl, uint8_t{0xD1u});
            std::vector<uint8_t*> ref_ptrs(count), got_ptrs(count);
            for (uint32_t i = 0u; i < count; ++i) {
                ref_ptrs[i] = ref_buf.data() + i * wl;
                got_ptrs[i] = got_buf.data() + i * wl;
            }
            sc.reset();
            REQUIRE(enc.emit_repair_batch(start_ridx, count, ref_ptrs.data(), sc) == Status::Ok);

            ObservingParallelFor obs4{&pool4, 4u};
            sc.reset();
            REQUIRE(enc.emit_repair_batch(start_ridx, count, got_ptrs.data(), sc, obs4.fn()) ==
                    Status::Ok);
            REQUIRE(obs4.calls.load(std::memory_order_relaxed) == 1u);
            REQUIRE(obs4.max_count.load(std::memory_order_relaxed) == size_t{2u});
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);

            std::fill(got_buf.begin(), got_buf.end(), uint8_t{0xD2u});
            reset_obs(obs4);
            sc.reset();
            REQUIRE(std::as_const(enc).emit_repair_batch(
                        start_ridx, count, got_ptrs.data(), sc, obs4.fn()) == Status::Ok);
            REQUIRE(obs4.calls.load(std::memory_order_relaxed) == 1u);
            REQUIRE(obs4.max_count.load(std::memory_order_relaxed) == size_t{2u});
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);
        }

        // (2) FountainEncoder::finalize_source streaming butterflies: K=3, S=64, Full, 2T
        {
            const uint32_t K = 3u;
            const size_t S = 64u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x24A20003ull);

            // Bulk encode_block reference
            Workspace ws_ref(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc_ref(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full));
            FountainEncoder enc_ref;
            REQUIRE(enc_ref.reset(K, S, ws_ref, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_ref.encode_block(fx.src_ptrs.data()) == Status::Ok);
            std::vector<uint8_t> ref_rep(8u * wl);
            std::vector<uint8_t*> ref_ptrs(8u);
            for (uint32_t i = 0u; i < 8u; ++i) ref_ptrs[i] = ref_rep.data() + i * wl;
            REQUIRE(enc_ref.emit_repair_batch(0u, 8u, ref_ptrs.data(), sc_ref) == Status::Ok);

            // (a) Negative check: min_slab = 1 MiB -> finalize_source stays strictly serial!
            FountainConfig cfg_hi{};
            cfg_hi.max_parallel_threads = 2u;
            cfg_hi.parallel_min_work_bytes = 1u;
            cfg_hi.parallel_min_slab_bytes = size_t{1u} << 20u;

            Workspace ws_hi(
                FountainEncoder::required_workspace_bytes(K, S, cfg_hi, FountainCachePolicy::Full));
            FountainEncoder enc_hi;
            REQUIRE(enc_hi.reset(K, S, ws_hi, cfg_hi, FountainCachePolicy::Full) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(enc_hi.add_source_packet(i, fx.src_ptrs[i]) == Status::Ok);
            }
            ObservingParallelFor obs{&pool2, 2u};
            REQUIRE(enc_hi.finalize_source(obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);

            std::vector<uint8_t> got_rep(8u * wl, uint8_t{0xE1u});
            std::vector<uint8_t*> got_ptrs(8u);
            for (uint32_t i = 0u; i < 8u; ++i) got_ptrs[i] = got_rep.data() + i * wl;
            sc_ref.reset();
            REQUIRE(enc_hi.emit_repair_batch(0u, 8u, got_ptrs.data(), sc_ref) == Status::Ok);
            REQUIRE(std::memcmp(got_rep.data(), ref_rep.data(), 8u * wl) == 0);

            // (b) Positive check: min_slab = 64 B -> stage st=1 (half=2) dispatches 2 workers!
            FountainConfig cfg_lo = cfg_hi;
            cfg_lo.parallel_min_slab_bytes = size_t{64u};
            Workspace ws_lo(
                FountainEncoder::required_workspace_bytes(K, S, cfg_lo, FountainCachePolicy::Full));
            FountainEncoder enc_lo;
            REQUIRE(enc_lo.reset(K, S, ws_lo, cfg_lo, FountainCachePolicy::Full) == Status::Ok);
            for (uint32_t i = 0u; i < K; ++i) {
                REQUIRE(enc_lo.add_source_packet(i, fx.src_ptrs[i]) == Status::Ok);
            }
            reset_obs(obs);
            REQUIRE(enc_lo.finalize_source(obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) >= 1u);
            REQUIRE(obs.max_count.load(std::memory_order_relaxed) == size_t{2u});

            std::fill(got_rep.begin(), got_rep.end(), uint8_t{0xE2u});
            sc_ref.reset();
            REQUIRE(enc_lo.emit_repair_batch(0u, 8u, got_ptrs.data(), sc_ref) == Status::Ok);
            REQUIRE(std::memcmp(got_rep.data(), ref_rep.data(), 8u * wl) == 0);
        }

        // (3) FountainEncoder::emit_repair_batch multi-block epoch dispatch:
        //     K=1024, S=64, repair_idx=64512 (coord=65536), count=2048 (2 M-blocks x 64 KiB)
        {
            const uint32_t K = 1024u;
            const size_t S = 64u;
            const uint32_t start_ridx = 64512u;
            const uint32_t count = 2048u;
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);

            BlockFixture fx;
            fx.init(K, S, 0x24A31024ull);

            // 1T reference
            Workspace ws_ref(
                FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Full));
            Workspace sc_ref(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::Full));
            FountainEncoder enc_ref;
            REQUIRE(enc_ref.reset(K, S, ws_ref, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_ref.encode_block(fx.src_ptrs.data()) == Status::Ok);
            std::vector<uint8_t> ref_buf(count * wl);
            std::vector<uint8_t*> ref_ptrs(count);
            for (uint32_t i = 0u; i < count; ++i) ref_ptrs[i] = ref_buf.data() + i * wl;
            REQUIRE(enc_ref.emit_repair_batch(start_ridx, count, ref_ptrs.data(), sc_ref) ==
                    Status::Ok);

            // (a) Negative check: min_slab = 1 MiB >> 64 KiB/M-block -> strictly serial!
            FountainConfig cfg_hi{};
            cfg_hi.max_parallel_threads = 2u;
            cfg_hi.parallel_min_work_bytes = 1u;
            cfg_hi.parallel_min_slab_bytes = size_t{1u} << 20u;

            Workspace ws_hi(
                FountainEncoder::required_workspace_bytes(K, S, cfg_hi, FountainCachePolicy::Full));
            Workspace sc_hi(
                FountainEncoder::required_emit_scratch_bytes(K, S, 2u, FountainCachePolicy::Full));
            FountainEncoder enc_hi;
            REQUIRE(enc_hi.reset(K, S, ws_hi, cfg_hi, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_hi.encode_block(fx.src_ptrs.data()) == Status::Ok);

            std::vector<uint8_t> got_buf(count * wl, uint8_t{0xF1u});
            std::vector<uint8_t*> got_ptrs(count);
            for (uint32_t i = 0u; i < count; ++i) got_ptrs[i] = got_buf.data() + i * wl;

            ObservingParallelFor obs{&pool2, 2u};
            sc_hi.reset();
            REQUIRE(enc_hi.emit_repair_batch(start_ridx, count, got_ptrs.data(), sc_hi,
                                             obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) == 0u);
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);

            // (b) Positive check: min_slab = 65536 B == 1 M-block -> 2 workers STILL dispatch!
            FountainConfig cfg_lo = cfg_hi;
            cfg_lo.parallel_min_slab_bytes = size_t{65536u};
            Workspace ws_lo(
                FountainEncoder::required_workspace_bytes(K, S, cfg_lo, FountainCachePolicy::Full));
            Workspace sc_lo(
                FountainEncoder::required_emit_scratch_bytes(K, S, 2u, FountainCachePolicy::Full));
            FountainEncoder enc_lo;
            REQUIRE(enc_lo.reset(K, S, ws_lo, cfg_lo, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(enc_lo.encode_block(fx.src_ptrs.data()) == Status::Ok);

            std::fill(got_buf.begin(), got_buf.end(), uint8_t{0xF2u});
            reset_obs(obs);
            sc_lo.reset();
            REQUIRE(enc_lo.emit_repair_batch(start_ridx, count, got_ptrs.data(), sc_lo,
                                             obs.fn()) == Status::Ok);
            REQUIRE(obs.calls.load(std::memory_order_relaxed) >= 1u);
            REQUIRE(obs.max_count.load(std::memory_order_relaxed) >= size_t{2u});
            REQUIRE(std::memcmp(got_buf.data(), ref_buf.data(), count * wl) == 0);
        }
    }

    // ------------------------------------------------------------------------
    // 24b. P1-C2: Zero caller output pointer bit-patterns retained in external
    //      Workspace scratch after emit_repair_set across ALL 4 pointer paths!
    // ------------------------------------------------------------------------
    {
        // Check every sizeof(uintptr_t)-aligned slot against the exact staged caller
        // output pointers (all q_off + 64B-slab offsets), avoiding ILP32 range false
        // positives while also rejecting any LP64 in-slab pointer bit-pattern.
        auto assert_zero_caller_ptrs = [](const uint8_t* scratch_buf,
                                          size_t scratch_len,
                                          uint8_t* const* out_ptrs,
                                          size_t out_count,
                                          size_t plane_bytes,
                                          const uint8_t* out_slab_begin,
                                          size_t out_slab_bytes) noexcept {
            std::vector<uintptr_t> staged;
            staged.reserve(out_count * size_t{4u});
            for (size_t i = 0u; i < out_count; ++i) {
                const uintptr_t base = reinterpret_cast<uintptr_t>(out_ptrs[i]);
                for (size_t q = 0u; q < size_t{4u}; ++q) {
                    const uintptr_t qp = base + q * plane_bytes;
                    for (size_t sb = 0u; sb < plane_bytes; sb += size_t{64u}) {
                        staged.push_back(qp + sb);
                    }
                }
            }
            std::sort(staged.begin(), staged.end());
            staged.erase(std::unique(staged.begin(), staged.end()), staged.end());

            const uintptr_t lo = reinterpret_cast<uintptr_t>(out_slab_begin);
            const uintptr_t hi = lo + out_slab_bytes;
            REQUIRE(hi > lo);
            for (size_t off = 0u; off + sizeof(uintptr_t) <= scratch_len;
                 off += sizeof(uintptr_t)) {
                uintptr_t w = 0u;
                std::memcpy(&w, scratch_buf + off, sizeof(uintptr_t));
                REQUIRE(!std::binary_search(staged.begin(), staged.end(), w));
                if constexpr (sizeof(uintptr_t) >= size_t{8u}) {
                    REQUIRE(!(w >= lo && w < hi));
                }
            }
        };

        auto make_aligned_ext_buf = [](size_t bytes,
                                       std::vector<uint8_t>& backing,
                                       uint8_t*& aligned_ptr) noexcept {
            backing.assign(bytes + size_t{128u}, uint8_t{0xA5u});
            uintptr_t p = reinterpret_cast<uintptr_t>(backing.data());
            const uintptr_t aligned = (p + uintptr_t{63u}) & ~uintptr_t{63u};
            aligned_ptr = reinterpret_cast<uint8_t*>(aligned);
            std::memset(aligned_ptr, 0xA5, bytes);
        };

        // Path 1c (single-worker fastpath target_ptrs) + Path 1a (multi-block parallel ptr_arr)
        {
            const uint32_t K = 64u, T = 64u, log_t = 6u;
            const size_t S = 128u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x24B10064ull);

            FountainConfig cfg{};
            cfg.max_parallel_threads = 4u;
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = 64u;

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            // 8 distinct Tier-2 blocks x 3 repairs each = 24 repairs (max_blk_unique = 3 > 1)
            std::vector<uint32_t> idxs;
            for (uint32_t b = 4u; b < 12u; ++b) {
                idxs.push_back(b * T + 1u);
                idxs.push_back(b * T + 7u);
                idxs.push_back(b * T + 29u);
            }
            const uint32_t n = static_cast<uint32_t>(idxs.size());
            std::vector<uint8_t> out_slab(n * wl, uint8_t{0x5Au});
            std::vector<uint8_t*> out_ptrs(n);
            for (uint32_t i = 0u; i < n; ++i) out_ptrs[i] = out_slab.data() + i * wl;

            const size_t sc_bytes = FountainEncoder::required_emit_set_scratch_bytes(K, S, n, 4u);
            std::vector<uint8_t> backing;
            uint8_t* ext_ptr = nullptr;

            // 1c: single-worker mutable & const
            for (int is_const = 0; is_const < 2; ++is_const) {
                make_aligned_ext_buf(sc_bytes, backing, ext_ptr);
                Workspace ext_ws = Workspace::from_external(ext_ptr, sc_bytes);
                std::fill(out_slab.begin(), out_slab.end(), uint8_t{0x5Au});
                const Status st = is_const
                    ? std::as_const(enc).emit_repair_set(idxs.data(), n, out_ptrs.data(), ext_ws)
                    : enc.emit_repair_set(idxs.data(), n, out_ptrs.data(), ext_ws);
                REQUIRE(st == Status::Ok);
                assert_zero_caller_ptrs(ext_ptr, sc_bytes, out_ptrs.data(), n, L, out_slab.data(),
                                        out_slab.size());
                std::vector<uint8_t> oracle(wl);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + idxs[n - 1u], oracle.data());
                REQUIRE(std::memcmp(out_ptrs[n - 1u], oracle.data(), wl) == 0);
            }

            // 1a: multi-block parallel (calls == 1 && max_count == 4 uniquely proves Branch 1a!)
            make_aligned_ext_buf(sc_bytes, backing, ext_ptr);
            Workspace ext_ws = Workspace::from_external(ext_ptr, sc_bytes);
            ObservingParallelFor obs4{&pool4, 4u};
            std::fill(out_slab.begin(), out_slab.end(), uint8_t{0x5Bu});
            REQUIRE(enc.emit_repair_set(idxs.data(), n, out_ptrs.data(), ext_ws, obs4.fn()) ==
                    Status::Ok);
            REQUIRE(obs4.calls.load(std::memory_order_relaxed) == 1u);
            REQUIRE(obs4.max_count.load(std::memory_order_relaxed) == size_t{4u});
            assert_zero_caller_ptrs(ext_ptr, sc_bytes, out_ptrs.data(), n, L, out_slab.data(),
                                    out_slab.size());
        }

        // Path 1b (per-group column-slab parallel ptr_arr): single block, wide S=16384, 4T
        {
            const uint32_t K = 64u, T = 64u, log_t = 6u;
            const size_t S = 16384u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x24B20064ull);

            FountainConfig cfg{};
            cfg.max_parallel_threads = 4u;
            cfg.parallel_min_work_bytes = 1u;
            cfg.parallel_min_slab_bytes = 64u;

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            const uint32_t idxs[4] = {4u * T + 1u, 4u * T + 9u, 4u * T + 21u, 4u * T + 45u};
            std::vector<uint8_t> out_slab(4u * wl, uint8_t{0x6Au});
            uint8_t* out_ptrs[4] = {out_slab.data(), out_slab.data() + wl,
                                    out_slab.data() + 2u * wl, out_slab.data() + 3u * wl};

            const size_t sc_bytes = FountainEncoder::required_emit_set_scratch_bytes(K, S, 4u, 4u);
            std::vector<uint8_t> backing;
            uint8_t* ext_ptr = nullptr;
            make_aligned_ext_buf(sc_bytes, backing, ext_ptr);
            Workspace ext_ws = Workspace::from_external(ext_ptr, sc_bytes);

            ObservingParallelFor obs4{&pool4, 4u};
            REQUIRE(enc.emit_repair_set(idxs, 4u, out_ptrs, ext_ws, obs4.fn()) == Status::Ok);
            REQUIRE(obs4.calls.load(std::memory_order_relaxed) == 1u);
            REQUIRE(obs4.max_count.load(std::memory_order_relaxed) == size_t{4u});
            assert_zero_caller_ptrs(ext_ptr, sc_bytes, out_ptrs, 4u, L, out_slab.data(),
                                    out_slab.size());
            std::vector<uint8_t> oracle(wl);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + idxs[3], oracle.data());
            REQUIRE(std::memcmp(out_ptrs[3], oracle.data(), wl) == 0);
        }

        // Path Sparse (try_emit_chunk_sparse tptrs[0..pg_count-1]): Tier 2 (pg_count=2) &
        // Tier 3 (pg_count=1), across S=128 AND S=4096 (plane_bytes=1024 -> zero-scratch
        // eval_point fallback across ALL SIMD ISAs, proving early-return tptrs wipe cannot be
        // masked by subsequent legacy FFT scratch writes!), BOTH full-scratch AND tight fallback!
        for (size_t S : {size_t{128u}, size_t{4096u}}) {
            const uint32_t K = 512u, T = 512u, log_t = 9u;
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            BlockFixture fx;
            fx.init(K, S, 0x24B30512ull ^ S);

            Workspace ws(FountainEncoder::required_workspace_bytes(K, S));
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            for (uint32_t base_ridx : {uint32_t{0u}, uint32_t{65536u}}) {
                const uint32_t n = 32u;  // 32 scattered blocks -> should_use_sparse_emit == true!
                std::vector<uint32_t> idxs(n);
                for (uint32_t b = 0u; b < n; ++b) {
                    idxs[b] = base_ridx + b * T + ((b * 13u + 5u) & (T - 1u));
                }
                std::vector<uint8_t> out_slab(n * wl, uint8_t{0x7Au});
                std::vector<uint8_t*> out_ptrs(n);
                for (uint32_t i = 0u; i < n; ++i) out_ptrs[i] = out_slab.data() + i * wl;

                // (a) Full scratch: try_emit_chunk_sparse succeeds
                const size_t full_sc =
                    FountainEncoder::required_emit_set_scratch_bytes(K, S, n, 1u);
                std::vector<uint8_t> backing;
                uint8_t* ext_ptr = nullptr;
                make_aligned_ext_buf(full_sc, backing, ext_ptr);
                Workspace ext_ws = Workspace::from_external(ext_ptr, full_sc);
                REQUIRE(enc.emit_repair_set(idxs.data(), n, out_ptrs.data(), ext_ws) ==
                        Status::Ok);
                assert_zero_caller_ptrs(ext_ptr, full_sc, out_ptrs.data(), n, L, out_slab.data(),
                                        out_slab.size());
                std::vector<uint8_t> oracle(wl);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + idxs[0], oracle.data());
                REQUIRE(std::memcmp(out_ptrs[0], oracle.data(), wl) == 0);
                eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, T + idxs[n - 1u], oracle.data());
                REQUIRE(std::memcmp(out_ptrs[n - 1u], oracle.data(), wl) == 0);

                // (b) Tight scratch: enough for metadata + min_half_overall + coords + tptrs[pg],
                //     forcing early `return false` inside try_emit_chunk_sparse -> per-block fallback!
                //     Metadata <= 2 KiB, min_half_overall = 256 * 64 * 4 = 64 KiB, coords+tptrs <= 1 KiB.
                const size_t tight_sc = size_t{72u} * size_t{1024u};
                REQUIRE(tight_sc < full_sc);
                make_aligned_ext_buf(tight_sc, backing, ext_ptr);
                Workspace tight_ws = Workspace::from_external(ext_ptr, tight_sc);
                std::fill(out_slab.begin(), out_slab.end(), uint8_t{0x7Bu});
                REQUIRE(enc.emit_repair_set(idxs.data(), n, out_ptrs.data(), tight_ws) ==
                        Status::Ok);
                assert_zero_caller_ptrs(ext_ptr, tight_sc, out_ptrs.data(), n, L, out_slab.data(),
                                        out_slab.size());
                REQUIRE(std::memcmp(out_ptrs[n - 1u], oracle.data(), wl) == 0);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 24c. P2-15 (a63-2 P2-06): Warm P5 simultaneous maximum contraction
    //      (epoch_log_rows=16, sub_log_n=0, hi_bits=8, mid_bits=8 ->
    //       num_hi == 256 && num_mid == 256) at K=65535, S in {128, 65},
    //      NoDfs, single_emit_cache_rows=1, repair_idx=0xFFFEFFFF (coord 0xFFFFFFFF)!
    // ------------------------------------------------------------------------
    {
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
        auto expect_max_p5 = [](IsaLevel isa) noexcept -> bool {
            // epoch_rows == 65536 >= 16384, 1T, plane_bytes in {17, 32} < 1024
            return isa == IsaLevel::Avx512Gfni || isa == IsaLevel::Avx2Gfni ||
                   isa == IsaLevel::Avx512 || isa == IsaLevel::Avx2;
        };

        const uint32_t K = 65535u;
        const uint32_t T = 65536u;
        const uint32_t log_t = 16u;
        const uint32_t target_ridx = 0xFFFEFFFFu;
        const uint32_t target_coord = 0xFFFFFFFFu;
        const uint32_t evict_ridx = 0xFFFE0101u;
        constexpr size_t kCanaryBytes = 16u;

        for (size_t S : {size_t{128u}, size_t{65u}}) {
            const size_t L = quarter_plane_bytes(S);
            const size_t wl = FountainEncoder::max_repair_wire_bytes(S);
            REQUIRE(wl == size_t{4u} * L);

            BlockFixture fx;
            fx.init(K, S, 0x24C0FFFFull ^ S);

            FountainConfig cfg{};
            cfg.single_emit_cache_rows = 1u;

            Workspace ws(
                FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::NoDfs));
            const size_t sc_cap = 64u + FountainEncoder::required_emit_scratch_bytes(
                                            K, S, 1u, FountainCachePolicy::NoDfs);
            Workspace sc_prime(sc_cap);
            FountainEncoder enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pool4.parallel_for_fn()) == Status::Ok);
            const ConstQuarterPlaneView poly = enc.polynomial_planes();

            // Direct GF(2^32) oracle for coord 0xFFFFFFFF (Tier 3 wire = [P0|P1|P2|P3])
            std::vector<uint8_t> oracle(wl);
            eval_poly_direct_gf32_oracle(poly, K, T, log_t, S, target_coord, oracle.data());

            std::vector<uint8_t> got(wl + kCanaryBytes);
            // Prime epoch 65535 with 16 scattered emissions starting at 0xFFFE0000 spaced 128 apart
            for (uint32_t h = 0u; h < 16u; ++h) {
                sc_prime.reset();
                REQUIRE(enc.emit_repair(0xFFFE0000u + h * 128u, got.data(), sc_prime) ==
                        Status::Ok);
            }

            std::vector<uint8_t> p0(L + kCanaryBytes), p1(L + kCanaryBytes),
                p2(L + kCanaryBytes), p3(L + kCanaryBytes);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L, L};

            for (IsaLevel isa : all_isas) {
                if (!isa_supported(isa)) {
                    continue;
                }
                serval::ScopedIsaOverride isa_guard(isa);
                const bool expect_p5 = expect_max_p5(isa);

                // (1) Evict micro-cache -> test emit_repair at 0xFFFEFFFF (coord 0xFFFFFFFF)
                sc_prime.reset();
                REQUIRE(enc.emit_repair(evict_ridx, got.data(), sc_prime) == Status::Ok);

                Workspace sc_wire(sc_cap);
                REQUIRE(sc_wire.alloc_bytes(64u, 64u) != nullptr);
                const size_t mark_w = sc_wire.used();

                for (size_t b = 0u; b < wl; ++b) {
                    got[b] = static_cast<uint8_t>(oracle[b] ^ uint8_t{0xFFu});
                }
                for (size_t b = wl; b < wl + kCanaryBytes; ++b) {
                    got[b] = uint8_t{0x9Du};
                }
                REQUIRE(enc.emit_repair(target_ridx, got.data(), sc_wire) == Status::Ok);
                REQUIRE(sc_wire.used() == mark_w);
                if (expect_p5) {
                    REQUIRE(sc_wire.high_water_mark() == mark_w);
                } else {
                    REQUIRE(sc_wire.high_water_mark() > mark_w);
                }
                REQUIRE(std::memcmp(got.data(), oracle.data(), wl) == 0);
                for (size_t b = wl; b < wl + kCanaryBytes; ++b) {
                    REQUIRE(got[b] == uint8_t{0x9Du});
                }

                // (2) Re-evict micro-cache -> test emit_repair_planes at 0xFFFEFFFF!
                sc_prime.reset();
                REQUIRE(enc.emit_repair(evict_ridx, got.data(), sc_prime) == Status::Ok);

                Workspace sc_pl(sc_cap);
                REQUIRE(sc_pl.alloc_bytes(64u, 64u) != nullptr);
                const size_t mark_p = sc_pl.used();

                std::vector<uint8_t>* const pvecs[4] = {&p0, &p1, &p2, &p3};
                for (uint32_t q = 0u; q < 4u; ++q) {
                    for (size_t b = 0u; b < L; ++b) {
                        (*pvecs[q])[b] = static_cast<uint8_t>(oracle[q * L + b] ^ uint8_t{0xFFu});
                    }
                    for (size_t b = L; b < L + kCanaryBytes; ++b) {
                        (*pvecs[q])[b] = static_cast<uint8_t>(0xB0u + q);
                    }
                }
                REQUIRE(enc.emit_repair_planes(target_ridx, qv, sc_pl) == Status::Ok);
                REQUIRE(sc_pl.used() == mark_p);
                if (expect_p5) {
                    REQUIRE(sc_pl.high_water_mark() == mark_p);
                } else {
                    REQUIRE(sc_pl.high_water_mark() > mark_p);
                }
                for (uint32_t q = 0u; q < 4u; ++q) {
                    REQUIRE(std::memcmp(pvecs[q]->data(), oracle.data() + q * L, L) == 0);
                    for (size_t b = L; b < L + kCanaryBytes; ++b) {
                        REQUIRE((*pvecs[q])[b] == static_cast<uint8_t>(0xB0u + q));
                    }
                }
            }
        }
    }
}

void test_wave_d_f3_alt_and_f2_a() {
    using namespace serval;
    std::printf("[Test 25] Wave D Track D-1: F3-Alt Incremental Epoch Rebase & F2-A FountainRandomRepairIndex...\n");

    // 25a. F3-Alt default-off +0 B persistent RAM invariant & Minimal policy guard.
    {
        FountainConfig def_cfg{};
        REQUIRE(def_cfg.incremental_epoch_rebase == false);
        FountainConfig inc_cfg{};
        inc_cfg.incremental_epoch_rebase = true;

        for (uint32_t K : {1u, 17u, 512u, 16384u, 65536u}) {
            for (size_t S : {size_t{1u}, size_t{65u}, size_t{1408u}, size_t{1409u}}) {
                for (FountainCachePolicy pol : {FountainCachePolicy::Full,
                                                FountainCachePolicy::NoDfs,
                                                FountainCachePolicy::Minimal}) {
                    const size_t r_def = FountainEncoder::required_workspace_bytes(K, S, def_cfg, pol);
                    const size_t r_pol = FountainEncoder::required_workspace_bytes(K, S, pol);
                    REQUIRE(r_def == r_pol);
                }
                // Minimal has no epoch_dual_ => incremental_epoch_rebase adds +0 B persistent RAM!
                const size_t r_min_off =
                    FountainEncoder::required_workspace_bytes(K, S, def_cfg, FountainCachePolicy::Minimal);
                const size_t r_min_on =
                    FountainEncoder::required_workspace_bytes(K, S, inc_cfg, FountainCachePolicy::Minimal);
                REQUIRE(r_min_on == r_min_off);

                if (K >= 2u) {
                    const size_t r_full_off =
                        FountainEncoder::required_workspace_bytes(K, S, def_cfg, FountainCachePolicy::Full);
                    const size_t r_full_on =
                        FountainEncoder::required_workspace_bytes(K, S, inc_cfg, FountainCachePolicy::Full);
                    REQUIRE(r_full_on > r_full_off);
                }
            }
        }
    }

    // 25b. F3-Alt multi-epoch bit-exact streaming across Full, NoDfs, Minimal, odd-S,
    //      epoch 0->1 & prepared 1->2 straddles, K=16K Full epoch-3 TDM/use_c0_oop,
    //      K=32,769 fused_fft_in_next + in-place c==0 + mid-Phase-3 early jump, K=65,537 outer_h=2,
    //      wide_col_strip (S=65536), NoDfs sequential single-packet across epoch boundary (P1-3),
    //      mid-epoch move ctor/assign + streaming finalize_source vs independent fresh encoder,
    //      backward/random seek, 0xFFFFFFFF horizon, and activation counter proofs!
    {
        ThreadPool pool(4u);
        ObservingParallelFor obs{};
        obs.pool = &pool;
        obs.advertised_threads = 4u;
        const ParallelForFn pf = obs.fn();

        struct IncSpec {
            uint32_t K;
            size_t S;
            FountainCachePolicy pol;
            uint32_t n_ep;
            bool check_early_p3_jump;
        };
        const IncSpec specs[] = {
            {1u, 13u, FountainCachePolicy::Full, 0u, false},
            {64u, 65u, FountainCachePolicy::Full, 3u, false},
            {512u, 1408u, FountainCachePolicy::Full, 3u, false},
            {512u, 1409u, FountainCachePolicy::NoDfs, 3u, false},
            {1024u, 1408u, FountainCachePolicy::Minimal, 3u, false},
            // K=16,384 Full: n_ep=3 activates epoch 3 (use_c0_oop + TDM reb_len=5632)!
            {16384u, 1408u, FountainCachePolicy::Full, 3u, false},
            {16384u, 1409u, FountainCachePolicy::NoDfs, 3u, false},
            // K=32,769 Full (log_t=16): 5 epochs -> fused_fft_in_next + use_epoch_dual_for_rebase
            // + in-place c==0 (epoch 4->5) + mid-Phase-3 early epoch jump!
            {32769u, 69u, FountainCachePolicy::Full, 5u, true},
            // K=65,537 Full (log_t=17): multi-chunk outer_h=2 + fused_fft_in_next!
            {65537u, 69u, FountainCachePolicy::Full, 3u, false},
        };

        for (const IncSpec& sp : specs) {
            BlockFixture fx;
            fx.init(sp.K, sp.S, 0xD1F30001ull ^ (uint64_t(sp.K) << 12u) ^ sp.S ^ uint64_t(sp.pol));

            FountainConfig cfg{};
            cfg.incremental_epoch_rebase = true;
            const size_t ws_bytes = FountainEncoder::required_workspace_bytes(sp.K, sp.S, cfg, sp.pol);
            const size_t sc_bytes = std::max(
                FountainEncoder::required_emit_scratch_bytes(sp.K, sp.S, 4u, sp.pol),
                FountainEncoder::required_const_emit_scratch_bytes(sp.K, sp.S, 4u));
            Workspace ws(ws_bytes);
            Workspace sc(sc_bytes);
            FountainEncoder enc;
            REQUIRE(enc.reset(sp.K, sp.S, ws, cfg, sp.pol) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data(), pf) == Status::Ok);
            const FountainEncoder& cenc = enc;
            const uint32_t T = enc.domain_size();
            const uint32_t max_r = FountainEncoder::max_repair_count(sp.K);
            const size_t max_wl = (sp.S + 3u) & ~size_t{3u};

            constexpr uint32_t kBatch = 256u;
            std::vector<uint8_t> out_buf(size_t{kBatch} * max_wl);
            std::vector<uint8_t*> out_ptrs(kBatch);
            for (uint32_t i = 0u; i < kBatch; ++i) {
                out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * max_wl;
            }
            std::vector<uint8_t> ref_pkt(max_wl);
            std::vector<uint8_t> got_pkt(max_wl);

            auto verify_pkt = [&](uint32_t ridx, const uint8_t* got) {
                size_t ref_len = 0u;
                REQUIRE(cenc.emit_repair(ridx, ref_pkt.data(), sc, &ref_len) == Status::Ok);
                REQUIRE(ref_len == FountainEncoder::repair_wire_bytes_for_index(sp.S, sp.K, ridx));
                REQUIRE(std::memcmp(got, ref_pkt.data(), ref_len) == 0);
            };

            if (sp.n_ep > 0u) {
                // Stream across epoch 0 -> 1 boundary straddling 65536 (when T < 65536)
                const uint32_t straddle_coord = 65536u - 100u;
                if (straddle_coord >= T) {
                    const uint32_t sr = straddle_coord - T;
                    REQUIRE(enc.emit_repair_batch(sr, kBatch, out_ptrs.data(), sc, pf) == Status::Ok);
                    verify_pkt(sr, out_ptrs[0]);
                    verify_pkt(sr + 99u, out_ptrs[99]);
                    verify_pkt(sr + 100u, out_ptrs[100]);
                    verify_pkt(sr + 255u, out_ptrs[255]);
                }

                // Stream sp.n_ep complete Tier-3 epochs and prove incremental activations occurred!
                const uint32_t ep0 = std::max<uint32_t>(1u, T >> 16u);
                {
                    ScopedEncDiag diag;
                    for (uint32_t e = 0u; e < sp.n_ep; ++e) {
                        const uint32_t ec = (ep0 + e) << 16u;
                        for (uint32_t b = 0u; b < 256u; ++b) {
                            const uint32_t ridx = (ec + b * kBatch) - T;
                            REQUIRE(enc.emit_repair_batch(ridx, kBatch, out_ptrs.data(), sc) == Status::Ok);
                            if (b == 0u || b == 64u || b == 128u || b == 192u || b == 255u) {
                                verify_pkt(ridx, out_ptrs[0]);
                                verify_pkt(ridx + 255u, out_ptrs[255]);
                            }
                        }
                    }
                    if (sp.pol != FountainCachePolicy::Minimal && T >= 512u) {
                        if (sp.pol == FountainCachePolicy::Full && T >= 65536u) {
                            REQUIRE_ENC_DIAG(
                                serval::detail::fountain_enc_diag_get(kEncDiagIncActivateFused) >=
                                static_cast<uint64_t>(sp.n_ep - 1u));
                        } else {
                            REQUIRE_ENC_DIAG(
                                serval::detail::fountain_enc_diag_get(kEncDiagIncActivateCanon) >=
                                static_cast<uint64_t>(sp.n_ep - 1u));
                            if (sp.pol == FountainCachePolicy::Full && T >= 512u && T < 65536u) {
                                REQUIRE_ENC_DIAG(
                                    serval::detail::fountain_enc_diag_get(kEncDiagIncActivateDfs) >=
                                    uint64_t{4u});
                            }
                        }
                    }
                }

                // Prepared Tier-3 intra-batch straddle across (ep0 + n_ep) -> (ep0 + n_ep + 1):
                // stream last half of epoch (ep0 + n_ep - 1) is already done; cross cleanly via straddle!
                if (sp.K == 512u || sp.K == 16384u) {
                    const uint32_t ep_str = ep0 + sp.n_ep;
                    const uint32_t ec_pre = (ep_str - 1u) << 16u;
                    for (uint32_t b = 0u; b < 255u; ++b) {
                        const uint32_t ridx = (ec_pre + b * kBatch) - T;
                        REQUIRE(enc.emit_repair_batch(ridx, kBatch, out_ptrs.data(), sc) == Status::Ok);
                    }
                    const uint32_t sr = ((ep_str << 16u) - 100u) - T;
                    REQUIRE(enc.emit_repair_batch(sr, kBatch, out_ptrs.data(), sc) == Status::Ok);
                    verify_pkt(sr, out_ptrs[0]);
                    verify_pkt(sr + 99u, out_ptrs[99]);
                    verify_pkt(sr + 100u, out_ptrs[100]);
                    verify_pkt(sr + 255u, out_ptrs[255]);
                }

                // Mid-Phase-3 early epoch jump (wrote_canonical_to_epoch_dual && !rebase_ready):
                if (sp.check_early_p3_jump) {
                    const uint32_t ep_mid = ep0 + sp.n_ep;
                    const uint32_t ec_mid = ep_mid << 16u;
                    for (uint32_t b = 0u; b < 180u; ++b) {
                        const uint32_t ridx = (ec_mid + b * kBatch) - T;
                        REQUIRE(enc.emit_repair_batch(ridx, kBatch, out_ptrs.data(), sc) == Status::Ok);
                    }
                    // Jump straight to next epoch while Phase-3 FFT is partway through next_dual!
                    const uint32_t jump_r = ((ep_mid + 1u) << 16u) - T;
                    REQUIRE(enc.emit_repair_batch(jump_r, kBatch, out_ptrs.data(), sc) == Status::Ok);
                    verify_pkt(jump_r, out_ptrs[0]);
                    verify_pkt(jump_r + 255u, out_ptrs[255]);
                }

                // Mid-epoch start (off = 1000)
                const uint32_t mid_c = ((ep0 + sp.n_ep + 2u) << 16u) + 1000u;
                REQUIRE(enc.emit_repair_batch(mid_c - T, kBatch, out_ptrs.data(), sc) == Status::Ok);
                verify_pkt(mid_c - T, out_ptrs[0]);
                verify_pkt(mid_c - T + 255u, out_ptrs[255]);

                // Mixed single-packet emit_repair + emit_repair_batch (tests NoDfs wf_active safety!)
                const uint32_t mix_ep = (ep0 + sp.n_ep + 3u) << 16u;
                size_t got_len = 0u;
                REQUIRE(enc.emit_repair(mix_ep - T, got_pkt.data(), sc, &got_len) == Status::Ok);
                REQUIRE(got_len == FountainEncoder::repair_wire_bytes_for_index(sp.S, sp.K, mix_ep - T));
                verify_pkt(mix_ep - T, got_pkt.data());
                REQUIRE(enc.emit_repair_batch(mix_ep - T + 1u, kBatch, out_ptrs.data(), sc) == Status::Ok);
                verify_pkt(mix_ep - T + 1u, out_ptrs[0]);
                verify_pkt(mix_ep - T + 256u, out_ptrs[255]);

                // Backward seek & random epoch jump recovery
                const uint32_t back_r = ((ep0 << 16u) + 512u) - T;
                REQUIRE(enc.emit_repair_batch(back_r, kBatch, out_ptrs.data(), sc) == Status::Ok);
                verify_pkt(back_r, out_ptrs[0]);
                verify_pkt(back_r + 17u, out_ptrs[17]);

                // Terminal 0xFFFFFFFF horizon (cur_epoch == 0xFFFF must not wrap!)
                const uint32_t horiz_start = max_r - kBatch;
                REQUIRE(enc.emit_repair_batch(horiz_start, kBatch, out_ptrs.data(), sc) == Status::Ok);
                verify_pkt(horiz_start, out_ptrs[0]);
                verify_pkt(max_r - 1u, out_ptrs[kBatch - 1u]);
            }

            // (2) Mid-epoch move ctor + move assignment BEFORE re-encode, then streaming
            //     add_source_packet() + finalize_source() + batch=1 sequential emit_repair &
            //     emit_repair_planes compared against an INDEPENDENT fresh encoder!
            if (sp.K == 512u && sp.pol == FountainCachePolicy::Full) {
                // Build independent fresh oracle for fx
                Workspace ref_ws1(FountainEncoder::required_workspace_bytes(sp.K, sp.S, FountainCachePolicy::Minimal));
                FountainEncoder ref_enc1;
                REQUIRE(ref_enc1.reset(sp.K, sp.S, ref_ws1, FountainCachePolicy::Minimal) == Status::Ok);
                REQUIRE(ref_enc1.encode_block(fx.src_ptrs.data()) == Status::Ok);
                const FountainEncoder& cref1 = ref_enc1;

                // Stream 128 batches into epoch 10 (mid-flight incremental rebase!), move-construct,
                // stream 64 batches, move-assign, finish epoch 10 & cross into epoch 11!
                const uint32_t m_ep = 10u;
                const uint32_t m_ec = m_ep << 16u;
                ScopedEncDiag diag_mv;
                for (uint32_t b = 0u; b < 128u; ++b) {
                    REQUIRE(enc.emit_repair_batch((m_ec + b * kBatch) - T, kBatch, out_ptrs.data(), sc) == Status::Ok);
                }
                FountainEncoder mv1(std::move(enc));
                REQUIRE(!enc.initialized());
                for (uint32_t b = 128u; b < 192u; ++b) {
                    const uint32_t ridx = (m_ec + b * kBatch) - T;
                    REQUIRE(mv1.emit_repair_batch(ridx, kBatch, out_ptrs.data(), sc) == Status::Ok);
                    if (b == 128u) {
                        size_t rl = 0u;
                        REQUIRE(cref1.emit_repair(ridx, ref_pkt.data(), sc, &rl) == Status::Ok);
                        REQUIRE(std::memcmp(out_ptrs[0], ref_pkt.data(), rl) == 0);
                    }
                }
                FountainEncoder moved_enc;
                moved_enc = std::move(mv1);
                REQUIRE(!mv1.initialized());
                for (uint32_t b = 192u; b < 256u; ++b) {
                    const uint32_t ridx = (m_ec + b * kBatch) - T;
                    REQUIRE(moved_enc.emit_repair_batch(ridx, kBatch, out_ptrs.data(), sc) == Status::Ok);
                    if (b == 192u) {
                        size_t rl = 0u;
                        REQUIRE(cref1.emit_repair(ridx, ref_pkt.data(), sc, &rl) == Status::Ok);
                        REQUIRE(std::memcmp(out_ptrs[0], ref_pkt.data(), rl) == 0);
                    }
                }
                const uint32_t next_r = ((m_ep + 1u) << 16u) - T;
                REQUIRE(moved_enc.emit_repair_batch(next_r, kBatch, out_ptrs.data(), sc) == Status::Ok);
                REQUIRE_ENC_DIAG(serval::detail::fountain_enc_diag_get(kEncDiagIncActivateCanon) >= 1u);
                for (uint32_t ci : {0u, 17u, 255u}) {
                    size_t rl = 0u;
                    REQUIRE(cref1.emit_repair(next_r + ci, ref_pkt.data(), sc, &rl) == Status::Ok);
                    REQUIRE(std::memcmp(out_ptrs[ci], ref_pkt.data(), rl) == 0);
                }

                // Streaming add_source_packet() + finalize_source() re-encode with new payload fx2
                BlockFixture fx2;
                fx2.init(sp.K, sp.S, 0xBEEFCAFE5120001ull);
                Workspace ref_ws2(FountainEncoder::required_workspace_bytes(sp.K, sp.S, FountainCachePolicy::Minimal));
                FountainEncoder ref_enc2;
                REQUIRE(ref_enc2.reset(sp.K, sp.S, ref_ws2, FountainCachePolicy::Minimal) == Status::Ok);
                REQUIRE(ref_enc2.encode_block(fx2.src_ptrs.data()) == Status::Ok);
                const FountainEncoder& cref2 = ref_enc2;

                // Re-reset moved_enc into ws and populate via streaming add_source_packet + finalize_source
                ws.reset();
                REQUIRE(moved_enc.reset(sp.K, sp.S, ws, cfg, sp.pol) == Status::Ok);
                for (uint32_t i = 0u; i < sp.K; ++i) {
                    REQUIRE(moved_enc.add_source_packet(i, fx2.src_ptrs[i]) == Status::Ok);
                }
                REQUIRE(moved_enc.finalize_source() == Status::Ok);

                // Batch=1 sequential emit_repair AND emit_repair_planes across full epoch 1 -> 2!
                const size_t L = moved_enc.plane_bytes();
                std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
                QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L};
                const uint32_t ep1 = 65536u;
                ScopedEncDiag diag_seq;
                for (uint32_t off = 0u; off < 65536u + 512u; ++off) {
                    const uint32_t ridx = (ep1 + off) - T;
                    if ((off & 1u) == 0u) {
                        size_t wl_out = 0u;
                        REQUIRE(moved_enc.emit_repair(ridx, got_pkt.data(), sc, &wl_out) == Status::Ok);
                        if (off == 0u || off == 65534u || off == 65536u || off == 65536u + 510u) {
                            size_t rl = 0u;
                            REQUIRE(cref2.emit_repair(ridx, ref_pkt.data(), sc, &rl) == Status::Ok);
                            REQUIRE(wl_out == rl);
                            REQUIRE(std::memcmp(got_pkt.data(), ref_pkt.data(), rl) == 0);
                        }
                    } else {
                        REQUIRE(moved_enc.emit_repair_planes(ridx, qv, sc) == Status::Ok);
                        if (off == 1u || off == 65535u || off == 65537u || off == 65536u + 511u) {
                            size_t rl = 0u;
                            REQUIRE(cref2.emit_repair(ridx, ref_pkt.data(), sc, &rl) == Status::Ok);
                            REQUIRE(std::memcmp(p0.data(), ref_pkt.data(), L) == 0);
                            REQUIRE(std::memcmp(p1.data(), ref_pkt.data() + L, L) == 0);
                            REQUIRE(std::memcmp(p2.data(), ref_pkt.data() + 2u * L, L) == 0);
                            REQUIRE(std::memcmp(p3.data(), ref_pkt.data() + 3u * L, L) == 0);
                        }
                    }
                }
                REQUIRE_ENC_DIAG(serval::detail::fountain_enc_diag_get(kEncDiagIncActivateCanon) >= 1u);
            }
        }

        // (3) P1-3 Regression: NoDfs sequential single-packet emit_repair / emit_repair_planes
        //     with cache_plane_ hits (single_emit_cache_rows = 64) must step incremental rebase
        //     on every Step-2 hit and activate epoch 2 cleanly at off == 65536!
        {
            const uint32_t K = 512u;
            const size_t S = 69u;
            BlockFixture fx;
            fx.init(K, S, 0xD1F30053ull);
            FountainConfig cfg{};
            cfg.incremental_epoch_rebase = true;
            cfg.single_emit_cache_rows = 64u;
            Workspace ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::NoDfs));
            Workspace ref_ws(FountainEncoder::required_workspace_bytes(K, S, FountainCachePolicy::Minimal));
            Workspace sc(std::max(
                FountainEncoder::required_emit_scratch_bytes(K, S, 1u, FountainCachePolicy::NoDfs),
                FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u)));
            FountainEncoder enc, ref_enc;
            REQUIRE(enc.reset(K, S, ws, cfg, FountainCachePolicy::NoDfs) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            REQUIRE(ref_enc.reset(K, S, ref_ws, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(ref_enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const FountainEncoder& cref = ref_enc;
            const uint32_t T = enc.domain_size();
            const size_t L = enc.plane_bytes();
            const size_t wl = (S + 3u) & ~size_t{3u};
            std::vector<uint8_t> got(wl), ref(wl), p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L};

            ScopedEncDiag diag_nodfs_seq;
            for (uint32_t off = 0u; off < 65536u + 128u; ++off) {
                const uint32_t ridx = (65536u + off) - T;
                if ((off & 1u) == 0u) {
                    size_t gl = 0u;
                    REQUIRE(enc.emit_repair(ridx, got.data(), sc, &gl) == Status::Ok);
                    if (off == 0u || off == 65534u || off == 65536u || off == 65536u + 126u) {
                        size_t rl = 0u;
                        REQUIRE(cref.emit_repair(ridx, ref.data(), sc, &rl) == Status::Ok);
                        REQUIRE(gl == rl && std::memcmp(got.data(), ref.data(), rl) == 0);
                    }
                } else {
                    REQUIRE(enc.emit_repair_planes(ridx, qv, sc) == Status::Ok);
                    if (off == 1u || off == 65535u || off == 65537u || off == 65536u + 127u) {
                        size_t rl = 0u;
                        REQUIRE(cref.emit_repair(ridx, ref.data(), sc, &rl) == Status::Ok);
                        REQUIRE(std::memcmp(p0.data(), ref.data(), L) == 0);
                        REQUIRE(std::memcmp(p1.data(), ref.data() + L, L) == 0);
                        REQUIRE(std::memcmp(p2.data(), ref.data() + 2u * L, L) == 0);
                        REQUIRE(std::memcmp(p3.data(), ref.data() + 3u * L, L) == 0);
                    }
                }
            }
            REQUIRE_ENC_DIAG(serval::detail::fountain_enc_diag_get(kEncDiagIncActivateCanon) >= 1u);
        }

        // (4) Wide column-strip incremental rebase & fused FFT (S = 65,536, L = 16,384, 512B strips)
        //     plus wide_rows (M = 16,384, ds >= 4096):
        //     - Streams via add_source_packet() + finalize_source() using ONE reusable packet buffer
        //       (zero multi-GiB source-block allocation and strict C++20 byte-buffer lifetime).
        //     - Runs <= 2 GiB cases unconditionally on all 64-bit hosts/CI ({512, 65536, Full/NoDfs}
        //       and {16384, 8192, Full} ~640 MiB), and gates multi-GiB entries ({16384, 65536, Full}
        //       & {65537, 65536, Full}) on >= 4x physical RAM or SERVAL_TEST_LARGE_MEM.
        if constexpr (sizeof(size_t) >= 8u) {
            auto query_phys_ram_bytes = []() noexcept -> uint64_t {
#if defined(_WIN32)
                MEMORYSTATUSEX st{};
                st.dwLength = sizeof(st);
                return GlobalMemoryStatusEx(&st) ? static_cast<uint64_t>(st.ullTotalPhys) : uint64_t{0u};
#elif defined(__unix__) || defined(__APPLE__)
                const long pages = sysconf(_SC_PHYS_PAGES);
                const long page_sz = sysconf(_SC_PAGE_SIZE);
                if (pages > 0 && page_sz > 0) {
                    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
                }
                return uint64_t{0u};
#else
                return uint64_t{0u};
#endif
            };
            auto force_large_mem = []() noexcept -> bool {
#if defined(_MSC_VER)
                char* val = nullptr;
                size_t len = 0u;
                if (_dupenv_s(&val, &len, "SERVAL_TEST_LARGE_MEM") == 0 && val != nullptr) {
                    const bool set = (val[0] != '\0');
                    std::free(val);
                    return set;
                }
                return false;
#else
                const char* const val = std::getenv("SERVAL_TEST_LARGE_MEM");
                return (val != nullptr) && (val[0] != '\0');
#endif
            };
            const uint64_t phys_ram = query_phys_ram_bytes();
            const bool allow_large_env = force_large_mem();
            constexpr size_t kAlwaysRunMaxWsBytes = size_t{2u} * 1024u * 1024u * 1024u;

            struct WideSpec {
                uint32_t K;
                size_t S;
                FountainCachePolicy pol;
            };
            const WideSpec wide_specs[] = {
                {512u, 65536u, FountainCachePolicy::Full},
                {512u, 65536u, FountainCachePolicy::NoDfs},
                {16384u, 8192u, FountainCachePolicy::Full},
                {16384u, 65536u, FountainCachePolicy::Full},
                {65537u, 65536u, FountainCachePolicy::Full},
            };
            for (const WideSpec& wsp : wide_specs) {
                FountainConfig cfg{};
                cfg.incremental_epoch_rebase = true;
                const size_t ws_b =
                    FountainEncoder::required_workspace_bytes(wsp.K, wsp.S, cfg, wsp.pol);
                const size_t sc_b = std::max(
                    FountainEncoder::required_emit_scratch_bytes(wsp.K, wsp.S, 1u, wsp.pol),
                    FountainEncoder::required_const_emit_scratch_bytes(wsp.K, wsp.S, 1u));
                if (ws_b > kAlwaysRunMaxWsBytes && !allow_large_env) {
                    const uint64_t need_ram =
                        (static_cast<uint64_t>(ws_b) > (std::numeric_limits<uint64_t>::max() / 4u))
                            ? std::numeric_limits<uint64_t>::max()
                            : (uint64_t{4u} * static_cast<uint64_t>(ws_b));
                    if (phys_ram < need_ram) {
                        std::printf("  [Test 25b] skipping large wide_col_strip K=%u S=%zu (ws=%.2f GiB, phys_ram=%.2f GiB; set SERVAL_TEST_LARGE_MEM=1 to force)\n",
                                    wsp.K, wsp.S,
                                    static_cast<double>(ws_b) / (1024.0 * 1024.0 * 1024.0),
                                    static_cast<double>(phys_ram) / (1024.0 * 1024.0 * 1024.0));
                        continue;
                    }
                }
                Workspace ws(ws_b);
                Workspace sc(sc_b);
                REQUIRE(ws.capacity() >= ws_b);
                REQUIRE(sc.capacity() >= sc_b);

                // Stream all K source packets from a single reusable uint8_t buffer via memcpy
                // (zero multi-GiB source-block RSS & strict C++20 byte-array lifetime!).
                FountainEncoder enc;
                REQUIRE(enc.reset(wsp.K, wsp.S, ws, cfg, wsp.pol) == Status::Ok);
                std::vector<uint8_t> pkt_buf(wsp.S);
                SplitMix64 wrng(0x91DE0001ull ^ (uint64_t(wsp.K) << 12u) ^ wsp.S ^ uint64_t(wsp.pol));
                for (uint32_t i = 0u; i < wsp.K; ++i) {
                    for (size_t off = 0u; off < wsp.S; off += sizeof(uint64_t)) {
                        const uint64_t w = wrng.next();
                        const size_t take = std::min<size_t>(sizeof(uint64_t), wsp.S - off);
                        std::memcpy(pkt_buf.data() + off, &w, take);
                    }
                    REQUIRE(enc.add_source_packet(i, pkt_buf.data()) == Status::Ok);
                }
                REQUIRE(enc.finalize_source(pf) == Status::Ok);
                const FountainEncoder& cenc = enc;
                const uint32_t T = enc.domain_size();
                constexpr uint32_t kBatch = 256u;
                std::vector<uint8_t> out_buf(size_t{kBatch} * wsp.S);
                std::vector<uint8_t*> out_ptrs(kBatch);
                for (uint32_t i = 0u; i < kBatch; ++i) {
                    out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * wsp.S;
                }
                std::vector<uint8_t> ref_pkt(wsp.S);

                const uint32_t ep0 = std::max<uint32_t>(1u, T >> 16u);
                ScopedEncDiag diag_wide;
                // Stream 1 complete Tier-3 epoch (ep0) to finish preparing (ep0 + 1), then activate
                // (ep0 + 1) on batch 0 and verify bit-exact!
                for (uint32_t b = 0u; b < 256u; ++b) {
                    const uint32_t ridx = ((ep0 << 16u) + b * kBatch) - T;
                    REQUIRE(enc.emit_repair_batch(ridx, kBatch, out_ptrs.data(), sc) == Status::Ok);
                }
                const uint32_t act_r = ((ep0 + 1u) << 16u) - T;
                REQUIRE(enc.emit_repair_batch(act_r, kBatch, out_ptrs.data(), sc) == Status::Ok);
                for (uint32_t ci : {0u, 17u, 255u}) {
                    size_t rl = 0u;
                    REQUIRE(cenc.emit_repair(act_r + ci, ref_pkt.data(), sc, &rl) == Status::Ok);
                    REQUIRE(rl == wsp.S && std::memcmp(out_ptrs[ci], ref_pkt.data(), wsp.S) == 0);
                }
                if (wsp.pol == FountainCachePolicy::Full && T >= 65536u) {
                    REQUIRE_ENC_DIAG(
                        serval::detail::fountain_enc_diag_get(kEncDiagIncActivateFused) >= 1u);
                } else {
                    REQUIRE_ENC_DIAG(
                        serval::detail::fountain_enc_diag_get(kEncDiagIncActivateCanon) >= 1u);
                    if (wsp.pol == FountainCachePolicy::Full) {
                        REQUIRE_ENC_DIAG(
                            serval::detail::fountain_enc_diag_get(kEncDiagIncActivateDfs) >= 4u);
                    }
                }
            }
        }
    }

    // 25c. F2-A FountainRandomRepairIndex exactness across all 3 modes, RAM monotonicity
    //      (Compact < Balanced < Fast across log_t = 9..16), full log_t = 9..16 & non-pow2 K
    //      coverage (incl. m=512 k=8 fold, r_max in {3,4}, K=65,536, K=65,537 all 3 modes),
    //      odd-S, explicit rational poles, 0xFFFFFFFF, immutable-Scalar cross-ISA parity,
    //      and MT init/emit (including verified idx2 1T-scratch fallback)!
    {
        // RAM monotonicity check: Compact < Balanced < Fast for every log_t in [9, 16] at S=1408.
        for (uint32_t log_t = 9u; log_t <= 16u; ++log_t) {
            const uint32_t K = uint32_t{1u} << log_t;
            const size_t r_cmp = FountainRandomRepairIndex::required_workspace_bytes(
                K, 1408u, RandomRepairIndexMode::Compact);
            const size_t r_bal = FountainRandomRepairIndex::required_workspace_bytes(
                K, 1408u, RandomRepairIndexMode::Balanced);
            const size_t r_fst = FountainRandomRepairIndex::required_workspace_bytes(
                K, 1408u, RandomRepairIndexMode::Fast);
            REQUIRE(r_cmp > 0u && r_cmp < r_bal && r_bal < r_fst);
        }

        ThreadPool pool(4u);
        ObservingParallelFor obs{};
        obs.pool = &pool;
        obs.advertised_threads = 4u;
        obs.uneven_multi_index = true;
        const ParallelForFn pf_uneven = obs.fn();

        const uint32_t ks[] = {
            1u, 17u, 256u, 512u, 1024u, 1500u, 4096u, 5000u,
            16384u, 16385u, 32769u, 65536u, 65537u,
        };
        const RandomRepairIndexMode modes[] = {
            RandomRepairIndexMode::Balanced,
            RandomRepairIndexMode::Fast,
            RandomRepairIndexMode::Compact,
        };

        // Deterministically find explicit Tier-3 coordinates that hit a TRUE rational pole
        // (B1[1] != 0 and A(r0) != 0 after gcd cancellation -> hits bi == ord_finite reciprocal
        // infinity P_b(u) branch!) AND a non-pole Tier-3 coordinate (B1[1] == 0).
        auto find_pole_coords = [](uint32_t T, uint32_t max_r,
                                   uint32_t& out_pole_ridx, uint32_t& out_nonpole_ridx) {
            out_pole_ridx = 0u;
            out_nonpole_ridx = 0u;
            bool got_pole = false, got_nonpole = false;
            auto is_true_pole = [](uint32_t coord, uint32_t s_shift) -> bool {
                const uint32_t z = omega32(coord);
                if ((z >> 16u) == 0u) return false;
                const uint32_t y = eval_s_gf32(s_shift, z);
                const uint32_t z2 = gf32_square(z);
                const uint32_t z3 = gf32_mul(z2, z);
                const uint32_t zy = gf32_mul(z, y);
                uint8_t aug[4][6]{};
                const uint32_t cols[6] = {1u, z, z2, z3, y, zy};
                for (uint32_t c = 0u; c < 6u; ++c) {
                    aug[0][c] = static_cast<uint8_t>(cols[c] & 0xFFu);
                    aug[1][c] = static_cast<uint8_t>((cols[c] >> 8u) & 0xFFu);
                    aug[2][c] = static_cast<uint8_t>((cols[c] >> 16u) & 0xFFu);
                    aug[3][c] = static_cast<uint8_t>((cols[c] >> 24u) & 0xFFu);
                }
                for (uint32_t c = 0u; c < 4u; ++c) {
                    uint32_t piv = c;
                    while (piv < 4u && aug[piv][c] == 0u) ++piv;
                    if (piv >= 4u) return false;
                    if (piv != c) {
                        for (uint32_t j = c; j < 6u; ++j) std::swap(aug[c][j], aug[piv][j]);
                    }
                    const uint8_t invp = gf8_inv(aug[c][c]);
                    for (uint32_t j = c; j < 6u; ++j) aug[c][j] = gf8_mul(aug[c][j], invp);
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (r != c && aug[r][c] != 0u) {
                            const uint8_t f = aug[r][c];
                            for (uint32_t j = c; j < 6u; ++j) aug[r][j] ^= gf8_mul(f, aug[c][j]);
                        }
                    }
                }
                if (aug[3][4] == 0u) return false;
                uint8_t A[3]{}, B1[2]{};
                if (aug[3][5] == 0u) {
                    B1[0] = 0u; B1[1] = 1u;
                    A[0] = aug[0][5]; A[1] = aug[1][5]; A[2] = aug[2][5];
                } else {
                    B1[0] = aug[3][5]; B1[1] = aug[3][4];
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        A[k] = static_cast<uint8_t>(gf8_mul(B1[0], aug[k][4]) ^
                                                    gf8_mul(B1[1], aug[k][5]));
                    }
                }
                const uint8_t r0 = gf8_mul(B1[0], gf8_inv(B1[1]));
                const uint8_t val = static_cast<uint8_t>(
                    A[0] ^ gf8_mul(A[1], r0) ^ gf8_mul(A[2], gf8_mul(r0, r0)));
                return val != 0u;
            };
            for (uint32_t k = 1u; k < 1024u && (!got_pole || !got_nonpole); ++k) {
                const uint32_t c_hi = 0x01000000u + k * 0x00010003u;
                if (!got_pole && c_hi >= T && (c_hi - T) < max_r) {
                    bool all_shifts = true;
                    for (uint32_t sh = 3u; sh <= 8u; ++sh) {
                        if (!is_true_pole(c_hi, sh)) {
                            all_shifts = false;
                            break;
                        }
                    }
                    if (all_shifts) {
                        out_pole_ridx = c_hi - T;
                        got_pole = true;
                    }
                }
                const uint32_t c_lo = 0x00020000u + k * 17u;
                if (!got_nonpole && c_lo >= T && (c_lo - T) < max_r && !is_true_pole(c_lo, 7u)) {
                    out_nonpole_ridx = c_lo - T;
                    got_nonpole = true;
                }
            }
            REQUIRE(got_pole && got_nonpole);
        };

        for (uint32_t K : ks) {
            const bool compact_only_s =
                (K == 1500u || K == 5000u || K == 16385u || K == 32769u || K == 65536u);
            const size_t s_list[2] = {size_t{65u}, size_t{1409u}};
            for (size_t S : s_list) {
                if (compact_only_s && S != 65u) {
                    continue;
                }
                if ((K == 16384u || K == 65537u) && S != 1409u) {
                    continue;
                }
                BlockFixture fx;
                fx.init(K, S, 0xF2A00001ull ^ (uint64_t(K) << 14u) ^ S);

                FountainConfig cfg{};
                Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
                FountainEncoder enc;
                REQUIRE(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
                REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
                const FountainEncoder& cenc = enc;
                const uint32_t T = enc.domain_size();
                const uint32_t max_r = FountainEncoder::max_repair_count(K);
                const size_t L = enc.plane_bytes();
                const size_t max_wl = (S + 3u) & ~size_t{3u};

                uint32_t pole_r = 0u, nonpole_r = 0u;
                if (T >= 512u && T <= 65536u) {
                    find_pole_coords(T, max_r, pole_r, nonpole_r);
                }

                std::vector<uint32_t> rids = {0u, 1u, 17u, 255u, 256u, 0x10000u, 0x12345678u,
                                              max_r - 2u, max_r - 1u};
                if (T >= 512u && T <= 65536u) {
                    rids.push_back(pole_r);
                    rids.push_back(nonpole_r);
                }
                SplitMix64 rng(0xABCD0000ull ^ K ^ S);
                const int n_rand = (K >= 32769u) ? 4 : 10;
                for (int i = 0; i < n_rand; ++i) {
                    rids.push_back(rng.next_u32() % max_r);
                }

                Workspace ref_sc(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
                std::vector<uint8_t> ref_out(max_wl);
                std::vector<uint8_t> got_out(max_wl + 32u);
                std::vector<uint8_t> p0(L + 16u), p1(L + 16u), p2(L + 16u), p3(L + 16u);

                for (RandomRepairIndexMode m : modes) {
                    const size_t iws_b = FountainRandomRepairIndex::required_workspace_bytes(K, S, m);
                    const size_t isc_b = FountainRandomRepairIndex::required_init_scratch_bytes(K, S, m, 4u);
                    const size_t esc_b = FountainRandomRepairIndex::required_emit_scratch_bytes(K, S, m, 4u);
                    REQUIRE(iws_b > 0u);
                    REQUIRE(isc_b > 0u);
                    REQUIRE(esc_b > 0u);
                    REQUIRE(FountainRandomRepairIndex::required_init_scratch_bytes(K, S, m, 0u) ==
                            FountainRandomRepairIndex::required_init_scratch_bytes(K, S, m, 1u));
                    REQUIRE(FountainRandomRepairIndex::required_emit_scratch_bytes(K, S, m, 0u) ==
                            FountainRandomRepairIndex::required_emit_scratch_bytes(K, S, m, 1u));

                    Workspace iws(iws_b);
                    Workspace isc(isc_b);
                    Workspace esc(esc_b);
                    FountainRandomRepairIndex idx;
                    REQUIRE(idx.init(cenc, iws, isc, m, pf_uneven) == Status::Ok);
                    REQUIRE(isc.used() == 0u);
                    REQUIRE(idx.initialized());
                    REQUIRE(idx.source_count() == K);
                    REQUIRE(idx.domain_size() == T);
                    REQUIRE(idx.packet_bytes() == S);
                    REQUIRE(idx.plane_bytes() == L);
                    REQUIRE(idx.mode() == m);

                    // Graceful 1T-sized init_scratch with 4T ParallelForFn: verify bit-exact emission!
                    if (K == 512u && m == RandomRepairIndexMode::Balanced) {
                        Workspace iws2(iws_b);
                        Workspace isc1(FountainRandomRepairIndex::required_init_scratch_bytes(K, S, m, 1u));
                        FountainRandomRepairIndex idx2;
                        REQUIRE(idx2.init(cenc, iws2, isc1, m, pf_uneven) == Status::Ok);
                        REQUIRE(isc1.used() == 0u);
                        for (uint32_t cr : {0u, pole_r, max_r - 1u}) {
                            size_t rl2 = 0u, gl2 = 0u;
                            REQUIRE(cenc.emit_repair(cr, ref_out.data(), ref_sc, &rl2) == Status::Ok);
                            REQUIRE(idx2.emit_repair(cr, got_out.data(), esc, &gl2) == Status::Ok);
                            REQUIRE(gl2 == rl2 && std::memcmp(got_out.data(), ref_out.data(), rl2) == 0);
                        }
                    }

                    for (uint32_t ridx : rids) {
                        if (ridx >= max_r) {
                            continue;
                        }
                        size_t ref_len = 0u;
                        REQUIRE(cenc.emit_repair(ridx, ref_out.data(), ref_sc, &ref_len) == Status::Ok);

                        // Raw emit_repair + tail canary
                        std::memset(got_out.data(), 0xA5, got_out.size());
                        size_t got_len = 0u;
                        REQUIRE(idx.emit_repair(ridx, got_out.data(), esc, &got_len) == Status::Ok);
                        REQUIRE(esc.used() == 0u);
                        REQUIRE(got_len == ref_len);
                        REQUIRE(std::memcmp(got_out.data(), ref_out.data(), ref_len) == 0);
                        for (size_t b = ref_len; b < got_out.size(); ++b) {
                            REQUIRE(got_out[b] == uint8_t{0xA5u});
                        }

                        // ByteSpan overload + MT ParallelForFn
                        std::memset(got_out.data(), 0x5A, got_out.size());
                        got_len = 0u;
                        REQUIRE(idx.emit_repair(ridx, ByteSpan{got_out.data(), ref_len}, esc,
                                                &got_len, pf_uneven) == Status::Ok);
                        REQUIRE(esc.used() == 0u);
                        REQUIRE(got_len == ref_len);
                        REQUIRE(std::memcmp(got_out.data(), ref_out.data(), ref_len) == 0);

                        // emit_repair_planes + tail canaries
                        std::memset(p0.data(), 0xC1, p0.size());
                        std::memset(p1.data(), 0xC2, p1.size());
                        std::memset(p2.data(), 0xC3, p2.size());
                        std::memset(p3.data(), 0xC4, p3.size());
                        QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L};
                        REQUIRE(idx.emit_repair_planes(ridx, qv, esc) == Status::Ok);
                        REQUIRE(esc.used() == 0u);
                        std::vector<uint8_t> packed(ref_len);
                        fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S,
                                                  ref_len, packed.data());
                        REQUIRE(std::memcmp(packed.data(), ref_out.data(), ref_len) == 0);
                        for (size_t b = L; b < L + 16u; ++b) {
                            REQUIRE(p0[b] == uint8_t{0xC1u});
                            REQUIRE(p1[b] == uint8_t{0xC2u});
                            REQUIRE(p2[b] == uint8_t{0xC3u});
                            REQUIRE(p3[b] == uint8_t{0xC4u});
                        }
                    }
                }
            }
        }

        // Cross-ISA differential parity against an IMMUTABLE Scalar reference captured BEFORE
        // the ISA loop (catches common-mode SIMD bugs across all 7 host ISAs!).
        {
            const uint32_t K = 1024u;
            const size_t S = 1409u;
            BlockFixture fx;
            fx.init(K, S, 0x15A15A00F2Aull);
            FountainConfig cfg{};
            Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
            FountainEncoder enc;
            const IsaLevel orig_isa = active_isa();
            const IsaLevel host_isa = supported_isa();

            // Capture immutable Scalar reference packets ONCE before switching ISAs!
            REQUIRE(set_forced_isa(IsaLevel::Scalar));
            REQUIRE(active_isa() == IsaLevel::Scalar);
            REQUIRE(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            const FountainEncoder& cenc = enc;
            const size_t L = enc.plane_bytes();
            const size_t wl = (S + 3u) & ~size_t{3u};
            Workspace ref_sc(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
            const uint32_t check_rids[4] = {0u, 0x10000u, 0x12345678u,
                                            FountainEncoder::max_repair_count(K) - 1u};
            std::vector<uint8_t> scalar_refs[4];
            size_t scalar_lens[4]{};
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                scalar_refs[ri].resize(wl);
                REQUIRE(cenc.emit_repair(check_rids[ri], scalar_refs[ri].data(), ref_sc,
                                         &scalar_lens[ri]) == Status::Ok);
            }

            std::vector<uint8_t> got_out(wl);
            std::vector<uint8_t> p0(L), p1(L), p2(L), p3(L);
            QuarterPlaneView qv{{p0.data(), p1.data(), p2.data(), p3.data()}, L};
            for (uint8_t iv = 0u; iv <= static_cast<uint8_t>(host_isa); ++iv) {
                const IsaLevel isa = static_cast<IsaLevel>(iv);
                if (!isa_supported(isa)) {
                    continue;
                }
                REQUIRE(set_forced_isa(isa));
                REQUIRE(active_isa() == isa);
                for (RandomRepairIndexMode m : modes) {
                    Workspace iws(FountainRandomRepairIndex::required_workspace_bytes(K, S, m));
                    Workspace isc(FountainRandomRepairIndex::required_init_scratch_bytes(K, S, m, 1u));
                    Workspace esc(FountainRandomRepairIndex::required_emit_scratch_bytes(K, S, m, 1u));
                    FountainRandomRepairIndex idx;
                    REQUIRE(idx.init(cenc, iws, isc, m) == Status::Ok);
                    for (uint32_t ri = 0u; ri < 4u; ++ri) {
                        size_t gl = 0u;
                        REQUIRE(idx.emit_repair(check_rids[ri], got_out.data(), esc, &gl) == Status::Ok);
                        REQUIRE(gl == scalar_lens[ri]);
                        REQUIRE(std::memcmp(got_out.data(), scalar_refs[ri].data(), gl) == 0);
                        REQUIRE(idx.emit_repair_planes(check_rids[ri], qv, esc) == Status::Ok);
                        std::vector<uint8_t> packed(gl);
                        fountain_pack_from_planes(p0.data(), p1.data(), p2.data(), p3.data(), S,
                                                  gl, packed.data());
                        REQUIRE(std::memcmp(packed.data(), scalar_refs[ri].data(), gl) == 0);
                    }
                }
            }
            REQUIRE(set_forced_isa(orig_isa));
        }
    }

    // 25d. F2-A API contract, error precedence, cross-encoder failed re-init aliasing (P1-1),
    //      self-move, non-zero entry scratch mark preservation, and synchronized 8-thread
    //      concurrent read-only + inner ParallelForFn slab stress (TSan!).
    {
        // Default-constructed state accessors
        FountainRandomRepairIndex empty_idx;
        REQUIRE(!empty_idx.initialized());
        REQUIRE(empty_idx.source_count() == 0u);
        REQUIRE(empty_idx.domain_size() == 0u);
        REQUIRE(empty_idx.packet_bytes() == 0u);
        REQUIRE(empty_idx.plane_bytes() == 0u);
        REQUIRE(empty_idx.mode() == RandomRepairIndexMode::Balanced);

        // Static sizing invalid arguments & overflow
        const auto bad_mode = static_cast<RandomRepairIndexMode>(3u);
        REQUIRE(FountainRandomRepairIndex::required_workspace_bytes(0u, 1408u) == 0u);
        REQUIRE(FountainRandomRepairIndex::required_workspace_bytes(FountainRandomRepairIndex::kMaxK + 1u, 1408u) == 0u);
        REQUIRE(FountainRandomRepairIndex::required_workspace_bytes(512u, 0u) == 0u);
        REQUIRE(FountainRandomRepairIndex::required_workspace_bytes(512u, std::numeric_limits<size_t>::max()) == 0u);
        REQUIRE(FountainRandomRepairIndex::required_workspace_bytes(512u, 1408u, bad_mode) == 0u);
        REQUIRE(FountainRandomRepairIndex::required_init_scratch_bytes(512u, 1408u, bad_mode) == 0u);
        REQUIRE(FountainRandomRepairIndex::required_emit_scratch_bytes(512u, 1408u, bad_mode) == 0u);

        // Emit on uninitialized index
        Workspace tiny_sc(256u);
        uint8_t dummy_buf[64]{};
        size_t dummy_len = 999u;
        REQUIRE(empty_idx.emit_repair(0u, dummy_buf, tiny_sc, &dummy_len) == Status::InvalidArgument);
        REQUIRE(empty_idx.emit_repair(0u, ByteSpan{dummy_buf, 64u}, tiny_sc, &dummy_len) == Status::InvalidArgument);
        QuarterPlaneView dummy_qv{{dummy_buf, dummy_buf + 16, dummy_buf + 32, dummy_buf + 48}, 16u};
        REQUIRE(empty_idx.emit_repair_planes(0u, dummy_qv, tiny_sc) == Status::InvalidArgument);
        REQUIRE(dummy_len == 999u);

        // Init errors & atomic rewind
        const uint32_t K = 512u;
        const size_t S = 4096u;
        BlockFixture fx;
        fx.init(K, S, 0xA11A5001ull);
        FountainConfig cfg{};
        cfg.parallel_min_work_bytes = 1u;
        cfg.parallel_min_slab_bytes = 64u;
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg, FountainCachePolicy::Minimal));
        FountainEncoder enc;
        const size_t iws_b = FountainRandomRepairIndex::required_workspace_bytes(K, S, RandomRepairIndexMode::Balanced);
        const size_t isc_b = FountainRandomRepairIndex::required_init_scratch_bytes(K, S, RandomRepairIndexMode::Balanced, 1u);
        const size_t esc_b = FountainRandomRepairIndex::required_emit_scratch_bytes(K, S, RandomRepairIndexMode::Balanced, 1u);
        Workspace iws(iws_b + 128u);
        Workspace isc(isc_b + 128u);
        Workspace esc(esc_b + 128u);

        // Uninitialized encoder -> InvalidArgument
        REQUIRE(empty_idx.init(enc, iws, isc) == Status::InvalidArgument);
        REQUIRE(iws.used() == 0u && isc.used() == 0u);
        // Initialized but unfinalized encoder -> InvalidArgument
        REQUIRE(enc.reset(K, S, enc_ws, cfg, FountainCachePolicy::Minimal) == Status::Ok);
        REQUIRE(empty_idx.init(enc, iws, isc) == Status::InvalidArgument);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        // Invalid mode -> InvalidArgument
        REQUIRE(empty_idx.init(enc, iws, isc, bad_mode) == Status::InvalidArgument);
        // Same workspace for ws and init_scratch -> InvalidArgument
        REQUIRE(empty_idx.init(enc, iws, iws) == Status::InvalidArgument);
        // Overlapping external workspaces -> InvalidArgument
        std::vector<uint8_t> shared_ext(iws_b + isc_b + 256u);
        Workspace ext_a = Workspace::from_external(shared_ext.data(), shared_ext.size());
        Workspace ext_b = Workspace::from_external(shared_ext.data() + 64u, shared_ext.size() - 64u);
        REQUIRE(empty_idx.init(enc, ext_a, ext_b) == Status::InvalidArgument);
        // Overlapping ws with encoder planes -> InvalidArgument
        Workspace enc_alias = Workspace::from_external(enc_ws.data(), enc_ws.capacity());
        REQUIRE(empty_idx.init(enc, enc_alias, isc) == Status::InvalidArgument);

        // Valid init into iws & isc starting from non-zero unaligned marks!
        REQUIRE(iws.alloc_bytes(7u, 1u) != nullptr);
        const size_t iws_mark0 = iws.used();
        REQUIRE(isc.alloc_bytes(11u, 1u) != nullptr);
        const size_t isc_mark0 = isc.used();
        REQUIRE(empty_idx.init(enc, iws, isc, RandomRepairIndexMode::Balanced) == Status::Ok);
        REQUIRE(empty_idx.initialized());
        REQUIRE(isc.used() == isc_mark0);
        isc.reset();

        // Undersized ws / init_scratch on ALREADY initialized index -> WorkspaceTooSmall,
        // rewinds ws & init_scratch, leaves `empty_idx` intact and functional!
        Workspace small_ws(256u);
        REQUIRE(small_ws.alloc_bytes(13u, 1u) != nullptr);
        const size_t sw_mark = small_ws.used();
        REQUIRE(empty_idx.init(enc, small_ws, isc, RandomRepairIndexMode::Balanced) == Status::WorkspaceTooSmall);
        REQUIRE(small_ws.used() == sw_mark);
        REQUIRE(isc.used() == 0u);
        REQUIRE(empty_idx.initialized());

        Workspace fresh_ws(iws_b);
        Workspace small_isc(64u);
        REQUIRE(empty_idx.init(enc, fresh_ws, small_isc, RandomRepairIndexMode::Balanced) == Status::WorkspaceTooSmall);
        REQUIRE(fresh_ws.used() == 0u);
        REQUIRE(small_isc.used() == 0u);
        REQUIRE(empty_idx.initialized());

        // Move constructor, move assignment, and self-move assignment
        FountainRandomRepairIndex idx_moved(std::move(empty_idx));
        REQUIRE(!empty_idx.initialized());
        REQUIRE(idx_moved.initialized());
        FountainRandomRepairIndex idx_assigned;
        idx_assigned = std::move(idx_moved);
        REQUIRE(!idx_moved.initialized());
        REQUIRE(idx_assigned.initialized());
        FountainRandomRepairIndex* const self_ptr = &idx_assigned;
        idx_assigned = std::move(*self_ptr);
        REQUIRE(idx_assigned.initialized());

        // Non-zero entry scratch mark preserved by emit_repair & emit_repair_planes
        const uint32_t max_r = FountainEncoder::max_repair_count(K);
        const size_t L = enc.plane_bytes();
        std::vector<uint8_t> out(S, 0xEEu);
        std::vector<uint8_t> pl_buf(4u * L);
        QuarterPlaneView q_ok{{pl_buf.data(), pl_buf.data() + L, pl_buf.data() + 2u * L, pl_buf.data() + 3u * L}, L};
        size_t ob = 777u;
        REQUIRE(esc.alloc_bytes(19u, 1u) != nullptr);
        const size_t esc_mark0 = esc.used();
        REQUIRE(idx_assigned.emit_repair(0u, out.data(), esc, &ob) == Status::Ok);
        REQUIRE(esc.used() == esc_mark0);
        REQUIRE(idx_assigned.emit_repair_planes(0u, q_ok, esc) == Status::Ok);
        REQUIRE(esc.used() == esc_mark0);
        esc.reset();

        // emit_repair / ByteSpan / emit_repair_planes error precedence & aliasing
        std::fill(out.begin(), out.end(), uint8_t{0xEEu});
        ob = 777u;
        REQUIRE(idx_assigned.emit_repair(0u, static_cast<uint8_t*>(nullptr), esc, &ob) == Status::InvalidArgument);
        REQUIRE(idx_assigned.emit_repair(max_r, out.data(), esc, &ob) == Status::CapacityExceeded);
        REQUIRE(idx_assigned.emit_repair(max_r, ByteSpan{out.data(), 1u}, esc, &ob) == Status::CapacityExceeded);
        REQUIRE(idx_assigned.emit_repair(0u, ByteSpan{out.data(), S - 1u}, esc, &ob) == Status::InvalidSize);
        // out vs out_bytes overlap -> InvalidArgument
        REQUIRE(idx_assigned.emit_repair(0u, out.data(), esc, reinterpret_cast<size_t*>(out.data())) == Status::InvalidArgument);
        // out inside scratch -> InvalidArgument
        REQUIRE(idx_assigned.emit_repair(0u, esc.data(), esc, &ob) == Status::InvalidArgument);
        // out inside index ws -> InvalidArgument
        REQUIRE(idx_assigned.emit_repair(0u, iws.data() + iws_mark0, esc, &ob) == Status::InvalidArgument);
        // out inside encoder planes -> InvalidArgument
        REQUIRE(idx_assigned.emit_repair(0u, enc_ws.data(), esc, &ob) == Status::InvalidArgument);
        // undersized scratch -> WorkspaceTooSmall, out & ob untouched!
        Workspace tiny_esc(16u);
        REQUIRE(idx_assigned.emit_repair(0u, out.data(), tiny_esc, &ob) == Status::WorkspaceTooSmall);
        REQUIRE(ob == 777u);
        REQUIRE(out[0] == 0xEEu && out[S - 1u] == 0xEEu);

        // emit_repair_planes error precedence & pairwise disjointness
        QuarterPlaneView q_small{{pl_buf.data(), pl_buf.data() + L, pl_buf.data() + 2u * L, pl_buf.data() + 3u * L}, L - 1u};
        REQUIRE(idx_assigned.emit_repair_planes(0u, q_small, esc) == Status::InvalidSize);
        QuarterPlaneView q_null{{pl_buf.data(), nullptr, pl_buf.data() + 2u * L, pl_buf.data() + 3u * L}, L};
        REQUIRE(idx_assigned.emit_repair_planes(0u, q_null, esc) == Status::InvalidArgument);
        QuarterPlaneView q_overlap{{pl_buf.data(), pl_buf.data() + L - 1u, pl_buf.data() + 2u * L, pl_buf.data() + 3u * L}, L};
        REQUIRE(idx_assigned.emit_repair_planes(0u, q_overlap, esc) == Status::InvalidArgument);
        REQUIRE(idx_assigned.emit_repair_planes(max_r, q_ok, esc) == Status::CapacityExceeded);
        REQUIRE(idx_assigned.emit_repair_planes(0u, q_ok, tiny_esc) == Status::WorkspaceTooSmall);

        // P1-1 Regression: failed cross-encoder re-init aliasing into existing index's backing
        // encoder storage must return InvalidArgument BEFORE writing a single byte!
        {
            BlockFixture fx_a, fx_b;
            fx_a.init(1u, 1408u, 0xAAAA1111ull);
            fx_b.init(1u, 64u, 0xBBBB2222ull);
            Workspace ws_a(FountainEncoder::required_workspace_bytes(1u, 1408u, FountainCachePolicy::Minimal));
            Workspace ws_b(FountainEncoder::required_workspace_bytes(1u, 64u, FountainCachePolicy::Minimal));
            FountainEncoder enc_a, enc_b;
            REQUIRE(enc_a.reset(1u, 1408u, ws_a, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_a.encode_block(fx_a.src_ptrs.data()) == Status::Ok);
            REQUIRE(enc_b.reset(1u, 64u, ws_b, FountainCachePolicy::Minimal) == Status::Ok);
            REQUIRE(enc_b.encode_block(fx_b.src_ptrs.data()) == Status::Ok);

            Workspace idx_a_ws(FountainRandomRepairIndex::required_workspace_bytes(1u, 1408u));
            Workspace idx_a_sc(FountainRandomRepairIndex::required_init_scratch_bytes(1u, 1408u));
            FountainRandomRepairIndex idx_a;
            REQUIRE(idx_a.init(enc_a, idx_a_ws, idx_a_sc) == Status::Ok);

            // Snapshot enc_a's workspace bytes and reference output before hostile re-init
            std::vector<uint8_t> snap_a(ws_a.data(), ws_a.data() + ws_a.used());
            Workspace em_sc(FountainRandomRepairIndex::required_emit_scratch_bytes(1u, 1408u));
            std::vector<uint8_t> ref_a(1408u), got_a(1408u);
            size_t la = 0u;
            REQUIRE(idx_a.emit_repair(0u, ref_a.data(), em_sc, &la) == Status::Ok);

            Workspace ws_over_a = Workspace::from_external(ws_a.data(), ws_a.capacity());
            Workspace empty_sc(0u);
            Workspace valid_sc_b(FountainRandomRepairIndex::required_init_scratch_bytes(1u, 64u));
            REQUIRE(idx_a.init(enc_b, ws_over_a, empty_sc) == Status::InvalidArgument);
            REQUIRE(idx_a.init(enc_b, ws_over_a, valid_sc_b) == Status::InvalidArgument);
            REQUIRE(valid_sc_b.used() == 0u);
            Workspace idx_b_ws(FountainRandomRepairIndex::required_workspace_bytes(1u, 64u));
            REQUIRE(idx_a.init(enc_b, idx_b_ws, ws_over_a) == Status::InvalidArgument);
            REQUIRE(idx_b_ws.used() == 0u);

            // enc_a's workspace and idx_a's output must be 100% untouched!
            REQUIRE(std::memcmp(ws_a.data(), snap_a.data(), snap_a.size()) == 0);
            REQUIRE(idx_a.initialized() && idx_a.packet_bytes() == 1408u);
            la = 0u;
            REQUIRE(idx_a.emit_repair(0u, got_a.data(), em_sc, &la) == Status::Ok);
            REQUIRE(la == 1408u && std::memcmp(got_a.data(), ref_a.data(), 1408u) == 0);
        }

        // Synchronized 8-thread lock-free concurrent read-only emission stress (TSan!)
        // with ready/go start latch + inner ParallelForFn slab concurrency on 4 of the 8 threads!
        {
            const FountainRandomRepairIndex& shared_idx = idx_assigned;
            const FountainEncoder& shared_enc = enc;
            const size_t esc_b_2t = FountainRandomRepairIndex::required_emit_scratch_bytes(
                K, S, RandomRepairIndexMode::Balanced, 2u);
            std::atomic<uint32_t> ready_cnt{0u};
            std::atomic<bool> go{false};
            std::atomic<uint32_t> bad_threads{0u};
            std::atomic<uint64_t> inner_slab_dispatches{0u};
            std::vector<std::thread> workers;
            for (uint32_t t = 0u; t < 8u; ++t) {
                workers.emplace_back([&, t]() {
                    const bool do_inner_par = ((t & 1u) != 0u);
                    Workspace t_esc(do_inner_par ? esc_b_2t : esc_b);
                    Workspace t_ref(FountainEncoder::required_const_emit_scratch_bytes(K, S, 1u));
                    std::vector<uint8_t> t_got(S), t_ref_out(S);
                    std::vector<uint8_t> tp(4u * L);
                    QuarterPlaneView tqv{{tp.data(), tp.data() + L, tp.data() + 2u * L, tp.data() + 3u * L}, L};
                    SplitMix64 trng(0x75A40000ull + t);
                    std::unique_ptr<ThreadPool> local_pool;
                    ObservingParallelFor local_obs{};
                    ParallelForFn use_pf{};
                    if (do_inner_par) {
                        local_pool = std::make_unique<ThreadPool>(2u);
                        local_obs.pool = local_pool.get();
                        local_obs.advertised_threads = 2u;
                        use_pf = local_obs.fn();
                    }

                    ready_cnt.fetch_add(1u, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }

                    for (uint32_t q = 0u; q < 64u; ++q) {
                        const uint32_t ridx = trng.next_u32() % max_r;
                        size_t rl = 0u, gl = 0u;
                        if (shared_enc.emit_repair(ridx, t_ref_out.data(), t_ref, &rl) != Status::Ok ||
                            shared_idx.emit_repair(ridx, t_got.data(), t_esc, &gl, use_pf) != Status::Ok ||
                            gl != rl || std::memcmp(t_got.data(), t_ref_out.data(), rl) != 0) {
                            bad_threads.fetch_add(1u, std::memory_order_relaxed);
                            return;
                        }
                        if (shared_idx.emit_repair_planes(ridx, tqv, t_esc, use_pf) != Status::Ok ||
                            std::memcmp(tp.data(), t_ref_out.data(), 4u * L) != 0) {
                            bad_threads.fetch_add(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                    if (do_inner_par) {
                        inner_slab_dispatches.fetch_add(local_obs.calls.load(std::memory_order_relaxed),
                                                        std::memory_order_relaxed);
                    }
                });
            }
            while (ready_cnt.load(std::memory_order_acquire) < 8u) {
                std::this_thread::yield();
            }
            go.store(true, std::memory_order_release);
            for (auto& th : workers) {
                th.join();
            }
            REQUIRE(bad_threads.load() == 0u);
            REQUIRE(inner_slab_dispatches.load() >= 4u * 64u * 2u);
        }

        // Full + incremental_epoch_rebase=true encoder workspace tail aliasing checks
        // (guards cache_plane_, present_mask_+aux, epoch_dual_, dfs_dual_, inc_state, next_dual/next_dfs_dual).
        {
            FountainConfig inc_cfg{};
            inc_cfg.incremental_epoch_rebase = true;
            const size_t full_ws_b =
                FountainEncoder::required_workspace_bytes(K, S, inc_cfg, FountainCachePolicy::Full);
            Workspace full_enc_ws(full_ws_b);
            alignas(64) FountainEncoder full_enc;
            REQUIRE(full_enc.reset(K, S, full_enc_ws, inc_cfg, FountainCachePolicy::Full) == Status::Ok);
            REQUIRE(full_enc.encode_block(fx.src_ptrs.data()) == Status::Ok);
            // Tail slice inside `full_enc_ws` where inc_state / next_dual / next_dfs_dual reside.
            const size_t tail_off = full_enc_ws.used() - std::min<size_t>(full_enc_ws.used(), size_t{4096u});
            Workspace tail_alias = Workspace::from_external(full_enc_ws.data() + tail_off,
                                                            full_enc_ws.capacity() - tail_off);
            alignas(64) FountainRandomRepairIndex full_idx;
            REQUIRE(full_idx.init(full_enc, tail_alias, isc, RandomRepairIndexMode::Balanced) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.init(full_enc, fresh_ws, tail_alias, RandomRepairIndexMode::Balanced) ==
                    Status::InvalidArgument);
            REQUIRE(fresh_ws.used() == 0u);
            REQUIRE(full_idx.init(full_enc, fresh_ws, isc, RandomRepairIndexMode::Balanced) ==
                    Status::Ok);
            REQUIRE(full_idx.emit_repair(0u, full_enc_ws.data() + tail_off, esc, &ob) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.emit_repair(0u, out.data(), tail_alias, &ob) ==
                    Status::InvalidArgument);
            // Control-object & live-state aliasing guards (this, &ws, &scratch, &encoder, live state_).
            Workspace live_ws_alias =
                Workspace::from_external(fresh_ws.data(), fresh_ws.capacity());
            REQUIRE(live_ws_alias.capacity() > 0u);
            REQUIRE(full_idx.init(full_enc, live_ws_alias, isc, RandomRepairIndexMode::Balanced) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.init(full_enc, iws, live_ws_alias, RandomRepairIndexMode::Balanced) ==
                    Status::InvalidArgument);
            Workspace this_alias = Workspace::from_external(
                reinterpret_cast<uint8_t*>(&full_idx), sizeof(full_idx));
            REQUIRE(this_alias.capacity() == sizeof(full_idx));
            REQUIRE(full_idx.init(full_enc, this_alias, isc, RandomRepairIndexMode::Balanced) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.emit_repair(0u, out.data(), this_alias, &ob) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.emit_repair_planes(0u, q_ok, this_alias) ==
                    Status::InvalidArgument);
            Workspace enc_obj_alias = Workspace::from_external(
                reinterpret_cast<uint8_t*>(&full_enc), sizeof(full_enc));
            REQUIRE(enc_obj_alias.capacity() == sizeof(full_enc));
            REQUIRE(full_idx.init(full_enc, enc_obj_alias, isc, RandomRepairIndexMode::Balanced) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.emit_repair(0u, out.data(), enc_obj_alias, &ob) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.emit_repair(0u, out.data(), esc,
                                         reinterpret_cast<size_t*>(&full_idx)) ==
                    Status::InvalidArgument);
            REQUIRE(full_idx.emit_repair(0u, out.data(), esc,
                                         reinterpret_cast<size_t*>(&esc)) ==
                    Status::InvalidArgument);
        }
    }
}

// ============================================================================
// Test 26: Next Wave NW-4 — R2-1A Mechanism 2A (On-Grid Adjoint Interpolation
//          Weights in Midpoint 2-Way & Ragged Dyadic) and Mechanism 2B
//          (Subspace-Fiber Quotient Interpolation across Tier8/16/32, pow2 &
//          shortened K<T, Case A Cauchy & Case B Midpoint+On-Grid, b=4..256,
//          all 3 entry points, odd S, 0xA5 exact WS, negative rejection, 7-ISA, 8T).
// ============================================================================
void test_nw4_ongrid_and_subspace_fiber() {
    using namespace serval;
    std::printf("[Test 26] Next Wave NW-4: R2-1A 2A On-Grid Adjoint & 2B Subspace-Fiber Quotient...\n");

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
    std::vector<IsaLevel> active_isas;
    for (IsaLevel isa : all_isas) {
        if (isa_supported(isa)) {
            active_isas.push_back(isa);
        }
    }
    REQUIRE(!active_isas.empty());

    ThreadPool pool8(8u);

    auto encode_pkts = [&](const BlockFixture& fx,
                           const std::vector<uint32_t>& keep_src,
                           const std::vector<uint32_t>& ridx,
                           std::vector<uint32_t>& ids,
                           std::vector<uint8_t>& storage,
                           std::vector<const uint8_t*>& ptrs,
                           std::vector<size_t>& lens) {
        const uint32_t K = fx.K;
        const size_t S = fx.S;
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data(), pool8.parallel_for_fn()) == Status::Ok);

        ids.clear();
        storage.clear();
        ptrs.clear();
        lens.clear();
        ids.reserve(keep_src.size() + ridx.size());
        ptrs.reserve(keep_src.size() + ridx.size());
        lens.reserve(keep_src.size() + ridx.size());

        for (uint32_t s : keep_src) {
            ids.push_back(s);
            ptrs.push_back(fx.src_ptrs[s]);
            lens.push_back(S);
        }
        if (!ridx.empty()) {
            const uint32_t rc = static_cast<uint32_t>(ridx.size());
            const size_t max_w = FountainEncoder::max_repair_wire_bytes(S);
            REQUIRE(max_w > 0u && max_w <= (size_t{1u} << 24u));
            storage.assign(static_cast<size_t>(rc) * max_w, 0xCCu);
            std::vector<uint8_t*> rptrs(rc);
            for (uint32_t i = 0u; i < rc; ++i) {
                rptrs[i] = storage.data() + static_cast<size_t>(i) * max_w;
            }
            Workspace emit_ws(FountainEncoder::required_emit_set_scratch_bytes(K, S, rc, 8u));
            REQUIRE(enc.emit_repair_set(ridx.data(), rc, rptrs.data(), emit_ws,
                                        pool8.parallel_for_fn()) == Status::Ok);
            for (uint32_t i = 0u; i < rc; ++i) {
                const uint32_t pid = FountainEncoder::repair_packet_id(K, ridx[i]);
                ids.push_back(pid);
                ptrs.push_back(storage.data() + static_cast<size_t>(i) * max_w);
                lens.push_back(FountainEncoder::packet_wire_bytes(S, K, pid));
            }
        }
    };

    // ------------------------------------------------------------------------
    // Part A: R2-1A Mechanism 2A — End-to-end On-Grid Adjoint in Mode 1
    //         FountainDecoder (stateless + member) & FountainDecodePlan (2-way
    //         Midpoint + 3/4-way Ragged Dyadic), incl. pow2/non-pow2 & 0xFFFFFFFF.
    // ------------------------------------------------------------------------
    {
        struct OnGridMode1Case {
            uint32_t K;
            size_t S;
            uint32_t loss_pct;
            bool top32;
        };
        const OnGridMode1Case cases[] = {
            {64u,   137u,  100u, true},
            {127u,  257u,   99u, false},
            {128u,   65u,   99u, true},
            {255u,  513u,   99u, false},
            {256u, 1408u,  100u, true},
            {257u, 1409u,   99u, true},
            {1000u, 1408u,  99u, true},
            {1024u, 1408u,  99u, true},
            {4096u,  256u,  99u, true},
            {4097u,  128u,  99u, false},
        };
        for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const OnGridMode1Case& tc = cases[ci];
            const uint32_t K = tc.K;
            const size_t S = tc.S;
            const uint32_t T = next_pow2(K);
            const uint32_t num_sys = (tc.loss_pct >= 100u) ? 0u : std::max<uint32_t>(1u, K / 100u);

            BlockFixture fx;
            fx.init(K, S, 0x2A000000ull ^ (uint64_t{K} << 16u) ^ S);
            std::vector<uint32_t> keep_src;
            keep_src.reserve(num_sys);
            for (uint32_t i = 0u; i < num_sys; ++i) {
                keep_src.push_back((i * 19u) % K);
            }
            std::sort(keep_src.begin(), keep_src.end());
            keep_src.erase(std::unique(keep_src.begin(), keep_src.end()), keep_src.end());
            const uint32_t real_e0 = K - static_cast<uint32_t>(keep_src.size());

            // 1-per-block scattered Tier 3 repairs (avoiding aligned fibers)
            std::vector<uint32_t> ridx;
            ridx.reserve(real_e0);
            const uint32_t base_blk = std::max<uint32_t>(200u, (65536u / T) + 2u);
            for (uint32_t r = 0u; r < real_e0; ++r) {
                const uint32_t blk = base_blk + r * 3u;
                const uint32_t off = (r * 37u + 1u) & (T - 1u);
                const uint32_t coord = (tc.top32 && r == real_e0 - 1u)
                                           ? 0xFFFFFFFFu
                                           : (blk * T + off);
                ridx.push_back(coord - T);
            }

            std::vector<uint32_t> ids;
            std::vector<uint8_t> rep_store;
            std::vector<const uint8_t*> ptrs;
            std::vector<size_t> lens;
            encode_pkts(fx, keep_src, ridx, ids, rep_store, ptrs, lens);

            const FountainConfig cfg{};
            const size_t req1 = FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 1u);
            const size_t req8 = FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 8u);
            std::vector<uint8_t> raw1(req1 + 128u, 0xA5u);
            std::vector<uint8_t> raw8(req8 + 128u, 0xA5u);
            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

            // Stateless 1T + 8T with exact 0xA5-poisoned workspace
            for (uint32_t nt : {1u, 8u}) {
                auto& raw = (nt == 1u) ? raw1 : raw8;
                const size_t req = (nt == 1u) ? req1 : req8;
                std::memset(raw.data(), 0xA5, raw.size());
                Workspace ws = Workspace::from_external(raw.data() + 64u, req);
                std::memset(out.data(), 0x5A, out.size());
                FountainDecodeStats st{};
                const ParallelForFn pf = (nt > 1u) ? pool8.parallel_for_fn() : ParallelForFn{};
                {
                    ScopedDecDiag diag;
                    REQUIRE(FountainDecoder::decode_block_stateless(
                                K, S, ids.data(), ptrs.data(), lens.data(),
                                static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                                ws, pf, cfg, &st) == Status::Ok);
                    REQUIRE(st.active_tier == Tier::Tier32);
                    REQUIRE(st.regime == FountainDecodeRegime::RegimeC_Sparse);
                    REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagOnGridAdjoint) >= 1u);
                    REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 0u);
                }
                REQUIRE(ws.used() == 0u);
                REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
                for (size_t g = 0u; g < 64u; ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                    REQUIRE(raw[64u + req + g] == 0xA5u);
                }
            }

            // FountainDecodePlan::init + decode_stripe (exercises 2-way & 3/4-way Ragged Dyadic!)
            if (K <= 1024u) {
                const uint32_t pkt_cnt = static_cast<uint32_t>(ids.size());
                const size_t pws_b = FountainDecodePlan::required_workspace_bytes(
                    K, ids.data(), pkt_cnt, cfg);
                const size_t init_b = FountainDecodePlan::required_init_scratch_bytes(
                    K, ids.data(), pkt_cnt, cfg, 8u);
                const size_t str_b = FountainDecodePlan::required_stripe_scratch_bytes(K, S, cfg, 8u);
                Workspace pws(pws_b), iws(init_b), sws(str_b);
                FountainDecodePlan plan;
                {
                    ScopedDecDiag diag;
                    REQUIRE(plan.init(K, ids.data(), pkt_cnt, cfg, pws, iws,
                                      pool8.parallel_for_fn()) == Status::Ok);
                    REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagOnGridAdjoint) >= 1u);
                }
                std::memset(out.data(), 0x5A, out.size());
                REQUIRE(plan.decode_stripe(S, ptrs.data(), out_ptrs.data(), sws,
                                           pool8.parallel_for_fn(), lens.data()) == Status::Ok);
                REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
            }

            // 7-ISA parity on K=257 (shortened) and K=1024 (pow2)
            if (K == 257u || K == 1024u) {
                for (IsaLevel isa : active_isas) {
                    ScopedIsaOverride guard(isa);
                    std::memset(raw1.data(), 0xA5, raw1.size());
                    Workspace ws = Workspace::from_external(raw1.data() + 64u, req1);
                    std::memset(out.data(), 0x5A, out.size());
                    ScopedDecDiag diag;
                    REQUIRE(FountainDecoder::decode_block_stateless(
                                K, S, ids.data(), ptrs.data(), lens.data(),
                                static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                                ws, ParallelForFn{}, cfg) == Status::Ok);
                    REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagOnGridAdjoint) >= 1u);
                    REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
                }
            }
        }

        // Part A-2: 4-way Ragged Dyadic regressions (P1-1 tight custom init_scratch & P1-4 max_parallel_threads=2)
        {
            // (i) P1-1 exact counterexample: K=41, T=64, 8 sys + 33 Tier32 repairs -> partition (16,16,8,1),
            //     tight 1,728 B custom init_scratch must still succeed via clean dg_at_l0 rewind fallback!
            const uint32_t K41 = 41u;
            const uint32_t T64 = 64u;
            const size_t S41 = 64u;
            BlockFixture fx41;
            fx41.init(K41, S41, 0x41414141ull);
            std::vector<uint32_t> keep41 = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
            std::vector<uint32_t> ridx41;
            ridx41.reserve(33u);
            for (uint32_t r = 0u; r < 33u; ++r) {
                ridx41.push_back((1024u + r) * T64 + (r & 63u) - T64);
            }
            std::vector<uint32_t> ids41;
            std::vector<uint8_t> rep41;
            std::vector<const uint8_t*> ptrs41;
            std::vector<size_t> lens41;
            encode_pkts(fx41, keep41, ridx41, ids41, rep41, ptrs41, lens41);

            const FountainConfig cfg41{};
            const uint32_t cnt41 = static_cast<uint32_t>(ids41.size());
            const size_t pws41_b =
                FountainDecodePlan::required_workspace_bytes(K41, ids41.data(), cnt41, cfg41);
            const size_t sws41_b = FountainDecodePlan::required_stripe_scratch_bytes(K41, S41, cfg41, 1u);
            std::vector<uint8_t> out41(static_cast<size_t>(K41) * S41, 0x5Au);
            std::vector<uint8_t*> out41_ptrs(K41);
            for (uint32_t i = 0u; i < K41; ++i) out41_ptrs[i] = out41.data() + static_cast<size_t>(i) * S41;

            // Test BOTH tight 1,728 B custom init_scratch (fallback after dg_at_l0 rewind) AND full init_scratch!
            const size_t full_iws41_b =
                FountainDecodePlan::required_init_scratch_bytes(K41, ids41.data(), cnt41, cfg41, 1u);
            for (size_t iws_cap : {size_t{1728u}, full_iws41_b}) {
                Workspace pws(pws41_b);
                Workspace sws(sws41_b);
                std::vector<uint8_t> iraw(iws_cap + 128u, 0xA5u);
                Workspace iws = Workspace::from_external(iraw.data() + 64u, iws_cap);
                FountainDecodePlan plan;
                REQUIRE(plan.init(K41, ids41.data(), cnt41, cfg41, pws, iws) == Status::Ok);
                REQUIRE(iws.used() == 0u);
                std::memset(out41.data(), 0x5A, out41.size());
                REQUIRE(plan.decode_stripe(S41, ptrs41.data(), out41_ptrs.data(), sws,
                                           ParallelForFn{}, lens41.data()) == Status::Ok);
                REQUIRE(std::memcmp(out41.data(), fx41.src_storage.data(), out41.size()) == 0);
                for (size_t g = 0u; g < 64u; ++g) {
                    REQUIRE(iraw[g] == 0xA5u);
                    REQUIRE(iraw[64u + iws_cap + g] == 0xA5u);
                }
            }

            // (ii) P1-4 exact counterexample: K=1664 (m=4 ragged dyadic), max_parallel_threads=2 on 8T pool!
            const uint32_t K1664 = 1664u;
            const uint32_t T2048 = 2048u;
            const size_t S1664 = 64u;
            BlockFixture fx1664;
            fx1664.init(K1664, S1664, 0x16641664ull);
            std::vector<uint32_t> keep1664;
            for (uint32_t i = 0u; i < 16u; ++i) keep1664.push_back(i * 100u);
            std::vector<uint32_t> ridx1664;
            const uint32_t e1664 = K1664 - static_cast<uint32_t>(keep1664.size());
            ridx1664.reserve(e1664);
            for (uint32_t r = 0u; r < e1664; ++r) {
                ridx1664.push_back((40u + r * 3u) * T2048 + ((r * 37u + 1u) & (T2048 - 1u)) - T2048);
            }
            std::vector<uint32_t> ids1664;
            std::vector<uint8_t> rep1664;
            std::vector<const uint8_t*> ptrs1664;
            std::vector<size_t> lens1664;
            encode_pkts(fx1664, keep1664, ridx1664, ids1664, rep1664, ptrs1664, lens1664);

            FountainConfig cfg_cap2{};
            cfg_cap2.max_parallel_threads = 2u;
            ObservingParallelFor obs2{};
            obs2.pool = &pool8;
            obs2.advertised_threads = 8u;
            const uint32_t cnt1664 = static_cast<uint32_t>(ids1664.size());
            Workspace pws2(FountainDecodePlan::required_workspace_bytes(K1664, ids1664.data(), cnt1664, cfg_cap2));
            Workspace iws2(FountainDecodePlan::required_init_scratch_bytes(K1664, ids1664.data(), cnt1664, cfg_cap2, 8u));
            Workspace sws2(FountainDecodePlan::required_stripe_scratch_bytes(K1664, S1664, cfg_cap2, 8u));
            FountainDecodePlan plan2;
            {
                ScopedDecDiag diag;
                REQUIRE(plan2.init(K1664, ids1664.data(), cnt1664, cfg_cap2, pws2, iws2, obs2.fn()) ==
                        Status::Ok);
                REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagOnGridAdjoint) >= 1u);
            }
            REQUIRE(obs2.calls.load() > 0u);
            REQUIRE(obs2.max_count.load() <= 2u);
            std::vector<uint8_t> out1664(static_cast<size_t>(K1664) * S1664, 0x5Au);
            std::vector<uint8_t*> out1664_ptrs(K1664);
            for (uint32_t i = 0u; i < K1664; ++i) out1664_ptrs[i] = out1664.data() + static_cast<size_t>(i) * S1664;
            REQUIRE(plan2.decode_stripe(S1664, ptrs1664.data(), out1664_ptrs.data(), sws2,
                                        obs2.fn(), lens1664.data()) == Status::Ok);
            REQUIRE(obs2.max_count.load() <= 2u);
            REQUIRE(std::memcmp(out1664.data(), fx1664.src_storage.data(), out1664.size()) == 0);

            // (iii) R2 P1-1 witness: Tier16 4-way ragged legacy fallback (K=265, T=512, partition (128,128,8,1))
            //       with dense_block_min_packets=266, max_parallel_threads=2 on 8T pool -> caps wave to <= 2!
            const uint32_t K265 = 265u;
            const size_t S265 = 64u;
            BlockFixture fx265;
            fx265.init(K265, S265, 0x26526526ull);
            std::vector<uint32_t> keep265;
            std::vector<uint32_t> ridx265(K265);
            for (uint32_t r = 0u; r < K265; ++r) ridx265[r] = r;  // coords 512..776 (Tier16!)
            std::vector<uint32_t> ids265;
            std::vector<uint8_t> rep265;
            std::vector<const uint8_t*> ptrs265;
            std::vector<size_t> lens265;
            encode_pkts(fx265, keep265, ridx265, ids265, rep265, ptrs265, lens265);

            FountainConfig cfg265{};
            cfg265.dense_block_min_packets = K265 + 1u;
            cfg265.max_parallel_threads = 2u;
            ObservingParallelFor obs265{};
            obs265.pool = &pool8;
            obs265.advertised_threads = 8u;
            Workspace pws265(FountainDecodePlan::required_workspace_bytes(K265, ids265.data(), K265, cfg265));
            Workspace iws265(FountainDecodePlan::required_init_scratch_bytes(K265, ids265.data(), K265, cfg265, 8u));
            Workspace sws265(FountainDecodePlan::required_stripe_scratch_bytes(K265, S265, cfg265, 8u));
            FountainDecodePlan plan265;
            REQUIRE(plan265.init(K265, ids265.data(), K265, cfg265, pws265, iws265, obs265.fn()) ==
                    Status::Ok);
            REQUIRE(obs265.calls.load() > 0u);
            REQUIRE(obs265.max_count.load() <= 2u);
            std::vector<uint8_t> out265(static_cast<size_t>(K265) * S265, 0x5Au);
            std::vector<uint8_t*> out265_ptrs(K265);
            for (uint32_t i = 0u; i < K265; ++i) out265_ptrs[i] = out265.data() + static_cast<size_t>(i) * S265;
            REQUIRE(plan265.decode_stripe(S265, ptrs265.data(), out265_ptrs.data(), sws265,
                                          obs265.fn(), lens265.data()) == Status::Ok);
            REQUIRE(obs265.max_count.load() <= 2u);
            REQUIRE(std::memcmp(out265.data(), fx265.src_storage.data(), out265.size()) == 0);
        }
    }

    // ------------------------------------------------------------------------
    // Part B: R2-1A Mechanism 2B — Subspace-Fiber Quotient Interpolation
    //         Covers Tier8/Tier16/Tier32, b in {4,8,16,32,64,128,256},
    //         Case A (C<=32 direct Cauchy) & Case B (C>32 midpoint+on-grid),
    //         pow2 K & shortened K<T (b|K), 100% loss & mixed surviving fibers,
    //         odd & large S (multi-chunk horizontal tiling), all 3 entry points,
    //         negative near-miss / override rejection, 7-ISA & 8T parity!
    // ------------------------------------------------------------------------
    {
        struct FiberCase {
            uint32_t K;
            size_t S;
            uint32_t b;
            uint32_t keep_fibers;  // surviving aligned fibers in Block 0
            uint32_t blk_base;     // starting block index >= 1 for repair fibers
            uint32_t blk_stride;   // block stride between consecutive repair fibers
            Tier exp_tier;
            bool include_top32;
            bool test_all_isas;
            bool test_staged;
        };
        const FiberCase fcases[] = {
            // Tier 8 (max_coord < 256): b=4 & b=8, 100% loss & mixed
            {32u,    17u,   4u, 0u,   1u,  1u, Tier::Tier8,  false, true,  true},
            {32u,    65u,   4u, 2u,   1u,  1u, Tier::Tier8,  false, false, true},
            {64u,   137u,   8u, 0u,   1u,  1u, Tier::Tier8,  false, false, false},
            // Tier 16 (256 <= max_coord < 65536): Case A (C<=32) & Case B (C>32), pow2 & shortened!
            {64u,     3u,   4u, 4u,   5u,  3u, Tier::Tier16, false, false, true},
            {256u,  137u,  16u, 0u,   2u,  3u, Tier::Tier16, false, true,  true},
            {192u,  257u,  16u, 3u,   2u,  5u, Tier::Tier16, false, true,  true},   // shortened K=192 (T=256), b=16
            {768u, 1409u,  64u, 4u,   1u,  2u, Tier::Tier16, false, false, false},  // shortened K=768 (T=1024), b=64
            {1024u, 128u,  16u, 1u,   1u,  1u, Tier::Tier16, false, false, false},  // Case B C=64 > 32 in Tier16 (blk 1..63 <= 65535)!
            // Tier 32 (max_coord >= 65536): ALL b in {4, 8, 16, 32, 64, 128, 256}, pow2 & shortened & top32
            // plus prefix-escaping shortened cases (K=272, 132, 260, 50000) & S in {2, 65536}!
            {256u,    1u,   4u, 0u, 300u,  5u, Tier::Tier32, true,  false, true},   // Case B C=64, S=1, 0xFFFFFFFF!
            {132u,    2u,   4u, 4u, 300u,  3u, Tier::Tier32, true,  false, true},   // shortened C=33 midpoint boundary, S=2!
            {260u, 1408u,   4u, 8u, 200u,  3u, Tier::Tier32, true,  true,  false},  // shortened prefix-escape K=260, C=65 (L_Y=94>=C)!
            {272u,  137u,  16u, 3u, 200u,  3u, Tier::Tier32, false, false, true},   // shortened prefix-escape K=272, C=17!
            {256u,  513u,   8u, 8u, 300u,  7u, Tier::Tier32, false, false, false},  // C=32 boundary, mixed
            {256u, 65536u, 16u, 4u, 300u,  5u, Tier::Tier32, false, false, false},  // large S=65536 multi-strip!
            {512u, 1408u,  32u, 4u, 200u,  9u, Tier::Tier32, true,  false, false},  // b=32, C=16, mixed, top32
            {1024u, 1408u, 16u, 0u, 100u,  3u, Tier::Tier32, true,  true,  false},  // Case B C=64 (on-grid adjoint!)
            {1024u, 1408u, 64u, 0u, 100u,  5u, Tier::Tier32, false, true,  true},   // Case A C=16
            {1024u, 4096u, 128u, 2u, 100u, 7u, Tier::Tier32, false, false, false},  // b=128, C=8, mixed, large S
            {1024u, 16384u, 256u, 0u, 100u, 11u, Tier::Tier32, true, true, false},  // b=256, C=4, multi-chunk S=16K!
            {3072u, 1408u, 64u, 12u, 100u, 3u, Tier::Tier32, true,  true,  false},  // shortened K=3072 (T=4096), Case B C=48!
            {4096u, 1408u, 256u, 0u,  50u, 5u, Tier::Tier32, true,  false, false},  // K=4096, b=256, C=16
            {50000u,  64u,  16u, 100u,  1u, 1u, Tier::Tier32, true, false, false},  // shortened prefix-escape K=50000, C=3125!
        };

        for (size_t ci = 0u; ci < sizeof(fcases) / sizeof(fcases[0]); ++ci) {
            const FiberCase& fc = fcases[ci];
            const uint32_t K = fc.K;
            const size_t S = fc.S;
            const uint32_t T = next_pow2(K);
            const uint32_t b = fc.b;
            REQUIRE((K % b) == 0u);
            const uint32_t C = K / b;
            REQUIRE(fc.keep_fibers < C);
            const uint32_t rep_fibers = C - fc.keep_fibers;

            BlockFixture fx;
            fx.init(K, S, 0x2B000000ull ^ (uint64_t{K} << 16u) ^ (uint64_t{b} << 8u) ^ S);

            // Pick surviving source fibers (spread non-contiguously across [0, C) when keep_fibers > 0)
            std::vector<uint32_t> keep_src;
            keep_src.reserve(static_cast<size_t>(fc.keep_fibers) * b);
            for (uint32_t f = 0u; f < fc.keep_fibers; ++f) {
                const uint32_t f_idx = (f * 2u) % C;
                for (uint32_t off = 0u; off < b; ++off) {
                    keep_src.push_back(f_idx * b + off);
                }
            }
            std::sort(keep_src.begin(), keep_src.end());

            // Build aligned repair fibers (each is a complete V_j-coset [coord_base, coord_base + b))
            std::vector<uint32_t> ridx;
            ridx.reserve(static_cast<size_t>(rep_fibers) * b);
            for (uint32_t f = 0u; f < rep_fibers; ++f) {
                uint32_t base_coord = 0u;
                if (fc.include_top32 && f == rep_fibers - 1u) {
                    base_coord = 0xFFFFFFFFu - (b - 1u);
                } else {
                    const uint32_t blk = fc.blk_base + f * fc.blk_stride;
                    const uint32_t sub = ((f * 5u + 1u) % (T / b)) * b;
                    base_coord = blk * T + sub;
                }
                REQUIRE((base_coord & (b - 1u)) == 0u);
                REQUIRE(base_coord >= T);
                for (uint32_t off = 0u; off < b; ++off) {
                    ridx.push_back((base_coord + off) - T);
                }
            }
            // Note: for Tier 8 (e.g. K=32, b=4, C=8), ensure all coords stay < 256!
            if (fc.exp_tier == Tier::Tier8) {
                ridx.clear();
                for (uint32_t f = 0u; f < rep_fibers; ++f) {
                    // Place fibers in distinct blocks [1..7] when possible (staying < 256).
                    const uint32_t max_blks = (256u / T) - 1u;
                    const uint32_t blk = 1u + (f % max_blks);
                    const uint32_t slot = (f / max_blks) * b;
                    const uint32_t base_coord = blk * T + slot;
                    REQUIRE(base_coord + b <= 256u);
                    for (uint32_t off = 0u; off < b; ++off) {
                        ridx.push_back((base_coord + off) - T);
                    }
                }
            }

            std::vector<uint32_t> ids;
            std::vector<uint8_t> rep_store;
            std::vector<const uint8_t*> ptrs;
            std::vector<size_t> lens;
            encode_pkts(fx, keep_src, ridx, ids, rep_store, ptrs, lens);

            const FountainConfig cfg{};
            const size_t req1 = FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 1u);
            const size_t req8 = FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg, 8u);
            std::vector<uint8_t> raw1(req1 + 128u, 0xA5u);
            std::vector<uint8_t> raw8(req8 + 128u, 0xA5u);
            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

            // (i) Stateless 1T & 8T with exact 0xA5-poisoned workspace
            for (uint32_t nt : {1u, 8u}) {
                auto& raw = (nt == 1u) ? raw1 : raw8;
                const size_t req = (nt == 1u) ? req1 : req8;
                std::memset(raw.data(), 0xA5, raw.size());
                Workspace ws = Workspace::from_external(raw.data() + 64u, req);
                std::memset(out.data(), 0x5A, out.size());
                FountainDecodeStats st{};
                const ParallelForFn pf = (nt > 1u) ? pool8.parallel_for_fn() : ParallelForFn{};
                {
                    ScopedDecDiag diag;
                    REQUIRE(FountainDecoder::decode_block_stateless(
                                K, S, ids.data(), ptrs.data(), lens.data(),
                                static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                                ws, pf, cfg, &st) == Status::Ok);
                    REQUIRE(st.active_tier == fc.exp_tier);
                    // Only assert fiber trigger when total_blocks >= 4 or num_dense_blocks == 0
                    // (Tier8 K=64 has only 3 blocks [64..255], which is a 3-block dense Regime B trace).
                    if (fc.exp_tier != Tier::Tier8 || K == 32u) {
                        REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 1u);
                        // For eligible Tier32 Case B (C > 32, Tb >= 4, deg_l/deg_r <= Tb/2),
                        // verify On-Grid Adjoint ALSO fired inside Fiber Quotient!
                        if (fc.exp_tier == Tier::Tier32 && C > 32u) {
                            REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagOnGridAdjoint) >= 1u);
                        }
                    }
                }
                REQUIRE(ws.used() == 0u);
                REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
                for (size_t g = 0u; g < 64u; ++g) {
                    REQUIRE(raw[g] == 0xA5u);
                    REQUIRE(raw[64u + req + g] == 0xA5u);
                }
            }

            // (ii) Member decode_block() + staged add_packet()/decode() with explicit kDiagFiberQuotient == 1!
            if (fc.test_staged) {
                Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S, cfg, 8u));
                FountainDecoder dec;
                std::memset(out.data(), 0x5A, out.size());
                {
                    ScopedDecDiag diag;
                    REQUIRE(dec.decode_block(K, S, ids.data(), ptrs.data(), lens.data(),
                                             static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                                             dec_ws, pool8.parallel_for_fn(), cfg) == Status::Ok);
                    if (fc.exp_tier != Tier::Tier8 || K == 32u) {
                        REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 1u);
                    }
                }
                REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);

                dec_ws.reset();
                REQUIRE(dec.reset(K, S, dec_ws, cfg) == Status::Ok);
                for (size_t p = 0u; p < ids.size(); ++p) {
                    REQUIRE(dec.add_packet(ids[p], ptrs[p], lens[p]) == Status::Ok);
                }
                std::memset(out.data(), 0x5A, out.size());
                {
                    ScopedDecDiag diag;
                    REQUIRE(dec.decode(out_ptrs.data(), pool8.parallel_for_fn()) == Status::Ok);
                    if (fc.exp_tier != Tier::Tier8 || K == 32u) {
                        REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 1u);
                    }
                }
                REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
            }

            // (iii) 7-ISA parity across all host-supported ISAs
            if (fc.test_all_isas) {
                for (IsaLevel isa : active_isas) {
                    ScopedIsaOverride guard(isa);
                    std::memset(raw1.data(), 0xA5, raw1.size());
                    Workspace ws = Workspace::from_external(raw1.data() + 64u, req1);
                    std::memset(out.data(), 0x5A, out.size());
                    ScopedDecDiag diag;
                    REQUIRE(FountainDecoder::decode_block_stateless(
                                K, S, ids.data(), ptrs.data(), lens.data(),
                                static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                                ws, ParallelForFn{}, cfg) == Status::Ok);
                    REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 1u);
                    REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
                }
            }
        }

        // Negative / rejection checks:
        // (1) Near-miss unaligned fiber (1 repair shifted off fiber boundary) -> kDiagFiberQuotient == 0, bit-exact!
        // (2) K not divisible by 4 (K = 102) -> kDiagFiberQuotient == 0, bit-exact!
        // (3) Explicit cfg.dense_block_min_packets > 0 override -> respects caller (kDiagFiberQuotient == 0), bit-exact!
        {
            const uint32_t K = 256u;
            const size_t S = 137u;
            const uint32_t b = 16u;
            BlockFixture fx;
            fx.init(K, S, 0x2B4E6A71ull);
            std::vector<uint32_t> keep_src;
            std::vector<uint32_t> ridx;
            for (uint32_t f = 0u; f < K / b; ++f) {
                const uint32_t base_coord = (200u + f * 3u) * K;
                for (uint32_t off = 0u; off < b; ++off) {
                    ridx.push_back((base_coord + off) - K);
                }
            }
            // Shift the very last repair packet by +16 (off its fiber!) -> breaks alignment!
            std::vector<uint32_t> ridx_nearmiss = ridx;
            ridx_nearmiss.back() += 16u;

            std::vector<uint32_t> ids;
            std::vector<uint8_t> rep_store;
            std::vector<const uint8_t*> ptrs;
            std::vector<size_t> lens;
            encode_pkts(fx, keep_src, ridx_nearmiss, ids, rep_store, ptrs, lens);

            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

            Workspace ws(FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S));
            {
                ScopedDecDiag diag;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            K, S, ids.data(), ptrs.data(), lens.data(),
                            static_cast<uint32_t>(ids.size()), out_ptrs.data(), ws) == Status::Ok);
                REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 0u);
            }
            REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);

            // Explicit dense_block_min_packets override on aligned fibers MUST bypass Fiber Quotient!
            encode_pkts(fx, keep_src, ridx, ids, rep_store, ptrs, lens);
            FountainConfig cfg_override{};
            cfg_override.dense_block_min_packets = K + 1u;
            cfg_override.sparse_direct_max_count = 0u;
            Workspace ws_ov(FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S, cfg_override));
            std::memset(out.data(), 0x5A, out.size());
            {
                ScopedDecDiag diag;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            K, S, ids.data(), ptrs.data(), lens.data(),
                            static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                            ws_ov, ParallelForFn{}, cfg_override) == Status::Ok);
                REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 0u);
            }
            REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
        }
        {
            // K = 102 (4 does not divide K) -> Fiber Quotient never fires; decodes bit-exact!
            const uint32_t K = 102u;
            const uint32_t T = 128u;
            const size_t S = 65u;
            BlockFixture fx;
            fx.init(K, S, 0x2B102102ull);
            std::vector<uint32_t> keep_src;
            std::vector<uint32_t> ridx;
            for (uint32_t i = 0u; i < K; ++i) {
                ridx.push_back((200u + (i / 16u) * 3u) * T + (i % 16u) - T);
            }
            std::vector<uint32_t> ids;
            std::vector<uint8_t> rep_store;
            std::vector<const uint8_t*> ptrs;
            std::vector<size_t> lens;
            encode_pkts(fx, keep_src, ridx, ids, rep_store, ptrs, lens);
            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
            Workspace ws(FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S));
            {
                ScopedDecDiag diag;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            K, S, ids.data(), ptrs.data(), lens.data(),
                            static_cast<uint32_t>(ids.size()), out_ptrs.data(), ws) == Status::Ok);
                REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 0u);
            }
            REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
        }

        // Part B-2: Fiber step-down (P1-3 b=256->128 in tight scratch), >16 MiB Q_all shrink (P1-2),
        //           max_parallel_threads=2 cap, and exact in-place survivor aliasing (Case A & Case B)!
        {
            // (i) P1-3 exact counterexample: K=1024, S=64, Tier32, b=256 aligned fibers inside tight
            //     150 KiB custom workspace (~45,824 B scratch remaining: b=256 needs ~70,528 B and fails,
            //     while stepped-down b=128 fits in ~42,304 B and succeeds!).
            const uint32_t K = 1024u;
            const size_t S = 64u;
            const uint32_t b = 256u;
            BlockFixture fx;
            fx.init(K, S, 0x2B256128ull);
            std::vector<uint32_t> keep_src;
            std::vector<uint32_t> ridx;
            for (uint32_t f = 0u; f < K / b; ++f) {
                const uint32_t base_coord = (100u + f * 3u) * K;
                for (uint32_t off = 0u; off < b; ++off) {
                    ridx.push_back((base_coord + off) - K);
                }
            }
            std::vector<uint32_t> ids;
            std::vector<uint8_t> rep_store;
            std::vector<const uint8_t*> ptrs;
            std::vector<size_t> lens;
            encode_pkts(fx, keep_src, ridx, ids, rep_store, ptrs, lens);

            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;

            // Choose tight workspace where decoder header + fiber b=256 exceeds remaining scratch,
            // while stepped-down b=128 succeeds!
            const size_t tight_cap = size_t{150u} * 1024u;
            std::vector<uint8_t> raw(tight_cap + 128u, 0xA5u);
            Workspace ws = Workspace::from_external(raw.data() + 64u, tight_cap);
            {
                ScopedDecDiag diag;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            K, S, ids.data(), ptrs.data(), lens.data(),
                            static_cast<uint32_t>(ids.size()), out_ptrs.data(), ws) == Status::Ok);
                REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 1u);
            }
            REQUIRE(ws.used() == 0u);
            REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
            for (size_t g = 0u; g < 64u; ++g) {
                REQUIRE(raw[g] == 0xA5u);
                REQUIRE(raw[64u + tight_cap + g] == 0xA5u);
            }
        }
        {
            // (ii) Exact in-place survivor aliasing (out_ptrs[s] == pkt_ptrs[idx]) + max_parallel_threads=2 cap
            //      on BOTH Case A (K=256, b=16, C=16) and Case B (K=1024, b=16, C=64)!
            for (uint32_t K : {256u, 1024u}) {
                const uint32_t b = 16u;
                const size_t S = (K == 256u) ? 137u : 1408u;
                const uint32_t C = K / b;
                const uint32_t keep_f = C / 4u;
                BlockFixture fx;
                fx.init(K, S, 0xA11A5000ull ^ K);

                std::vector<uint32_t> keep_src;
                for (uint32_t f = 0u; f < keep_f; ++f) {
                    const uint32_t fi = f * 2u;
                    for (uint32_t off = 0u; off < b; ++off) keep_src.push_back(fi * b + off);
                }
                std::vector<uint32_t> ridx;
                for (uint32_t f = 0u; f < C - keep_f; ++f) {
                    const uint32_t base_coord = (300u + f * 3u) * K;
                    for (uint32_t off = 0u; off < b; ++off) ridx.push_back((base_coord + off) - K);
                }
                std::vector<uint32_t> ids;
                std::vector<uint8_t> rep_store;
                std::vector<const uint8_t*> ptrs;
                std::vector<size_t> lens;
                encode_pkts(fx, keep_src, ridx, ids, rep_store, ptrs, lens);

                // Allocate output buffer with surviving packets pre-populated in place and aliased!
                std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
                std::vector<uint8_t*> out_ptrs(K);
                for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
                for (size_t i = 0u; i < ids.size(); ++i) {
                    if (ids[i] < K) {
                        std::memcpy(out_ptrs[ids[i]], ptrs[i], S);
                        ptrs[i] = out_ptrs[ids[i]];  // exact in-place survivor alias!
                    }
                }

                FountainConfig cfg_cap2{};
                cfg_cap2.max_parallel_threads = 2u;
                ObservingParallelFor obs2{};
                obs2.pool = &pool8;
                obs2.advertised_threads = 8u;
                Workspace ws(FountainDecoder::required_disjoint_decode_block_workspace_bytes(
                    K, S, cfg_cap2, 8u));
                {
                    ScopedDecDiag diag;
                    REQUIRE(FountainDecoder::decode_block_stateless(
                                K, S, ids.data(), ptrs.data(), lens.data(),
                                static_cast<uint32_t>(ids.size()), out_ptrs.data(),
                                ws, obs2.fn(), cfg_cap2) == Status::Ok);
                    REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 1u);
                }
                REQUIRE(obs2.max_count.load() <= 2u);
                REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
            }
        }
        {
            // (iii) P1-2 / P2-4 >16 MiB Q_all shrink witness: Tier32 K=65540, b=4, S=249 (L=63):
            //       initial w=63 -> Q_all = 4 * 16385 * 256 = 16,778,240 B (>16 MiB) rejected by
            //       check_fiber_fit, cleanly shrinking to w=31 -> Q_all = 8,389,120 B (<=16 MiB)!
            const uint32_t K = 65540u;
            const uint32_t T = 131072u;
            const size_t S = 249u;
            const uint32_t b = 4u;
            const uint32_t C = K / b;  // 16385
            const uint32_t rep_f = 10u;  // e0 = 40 > 32 across 10 distinct blocks
            const uint32_t keep_f = C - rep_f;
            BlockFixture fx;
            fx.init(K, S, 0x65540249ull);
            std::vector<uint32_t> keep_src;
            keep_src.reserve(static_cast<size_t>(keep_f) * b);
            for (uint32_t f = rep_f; f < C; ++f) {
                for (uint32_t off = 0u; off < b; ++off) keep_src.push_back(f * b + off);
            }
            std::vector<uint32_t> ridx;
            ridx.reserve(static_cast<size_t>(rep_f) * b);
            for (uint32_t f = 0u; f < rep_f; ++f) {
                const uint32_t base_coord = (10u + f * 3u) * T + f * b;
                for (uint32_t off = 0u; off < b; ++off) ridx.push_back((base_coord + off) - T);
            }
            std::vector<uint32_t> ids;
            std::vector<uint8_t> rep_store;
            std::vector<const uint8_t*> ptrs;
            std::vector<size_t> lens;
            encode_pkts(fx, keep_src, ridx, ids, rep_store, ptrs, lens);

            std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
            Workspace ws(FountainDecoder::required_disjoint_decode_block_workspace_bytes(K, S));
            {
                ScopedDecDiag diag;
                REQUIRE(FountainDecoder::decode_block_stateless(
                            K, S, ids.data(), ptrs.data(), lens.data(),
                            static_cast<uint32_t>(ids.size()), out_ptrs.data(), ws) == Status::Ok);
                REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagFiberQuotient) == 1u);
                REQUIRE_DEC_DIAG(detail::fountain_diag_get(kDiagOnGridAdjoint) >= 1u);
            }
            REQUIRE(ws.used() == 0u);
            REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);
        }
    }
}

void test_p0_plan_unordered_k1024() {
    using namespace serval;
    std::printf("[Test 27] P0-SERVAL-PLAN-1024: Unordered K={1023,1024,1025} FountainDecodePlan scan\n");
    const size_t S = 64u;
    const FountainConfig cfg{};

    for (uint32_t K : {1023u, 1024u, 1025u}) {
        BlockFixture fx;
        fx.init(K, S, 0x10240000ULL ^ K);
        FountainEncoder enc;
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S, cfg));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S, 1u));
        REQUIRE(enc.reset(K, S, enc_ws, cfg) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        // Case 1: 100% repairs (K + 96 surplus repairs) in reversed + interleaved order.
        // At K == 1024, repair_hash_capacity(1024) == 4096, exercising the full hash table
        // plus max-heap eviction (h_erase + h_insert) in plan_scan_packet_ids_noheap.
        const uint32_t extra = 96u;
        const uint32_t total = K + extra;
        std::vector<uint32_t> ids;
        ids.reserve(total);
        for (uint32_t i = 0u; i < total; ++i) {
            const uint32_t ridx = (total - 1u - i) * 3u + 7u;
            ids.push_back(FountainEncoder::repair_packet_id(K, ridx));
        }
        // Deterministic Fisher-Yates shuffle so packet_ids are strictly non-monotonic.
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ K;
        for (uint32_t i = total - 1u; i > 0u; --i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const uint32_t j = static_cast<uint32_t>((rng >> 33u) % (i + 1u));
            std::swap(ids[i], ids[j]);
        }

        const size_t max_rep_b = FountainEncoder::max_repair_wire_bytes(S);
        std::vector<uint8_t> rep_store(static_cast<size_t>(total) * max_rep_b, 0u);
        std::vector<const uint8_t*> ptrs(total);
        std::vector<size_t> lens(total);
        for (uint32_t i = 0u; i < total; ++i) {
            const uint32_t ridx = ids[i] - K;
            uint8_t* dst = rep_store.data() + static_cast<size_t>(i) * max_rep_b;
            size_t written = 0u;
            emit_ws.reset();
            REQUIRE(enc.emit_repair(ridx, dst, emit_ws, &written) == Status::Ok);
            ptrs[i] = dst;
            lens[i] = written;
        }

        const size_t pws_b = FountainDecodePlan::required_workspace_bytes(K, ids.data(), total, cfg);
        const size_t iws_b = FountainDecodePlan::required_init_scratch_bytes(K, ids.data(), total, cfg, 1u);
        const size_t sws_b = FountainDecodePlan::required_stripe_scratch_bytes(K, S, cfg, 1u);
        REQUIRE(pws_b > 0u);
        REQUIRE(iws_b > 0u);
        REQUIRE(sws_b > 0u);

        Workspace pws(pws_b), iws(iws_b), sws(sws_b);
        FountainDecodePlan plan;
        REQUIRE(plan.init(K, ids.data(), total, cfg, pws, iws) == Status::Ok);

        std::vector<uint8_t> out(static_cast<size_t>(K) * S, 0x5Au);
        std::vector<uint8_t*> out_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            out_ptrs[i] = out.data() + static_cast<size_t>(i) * S;
        }
        REQUIRE(plan.decode_stripe(S, ptrs.data(), out_ptrs.data(), sws, ParallelForFn{}, lens.data()) == Status::Ok);
        REQUIRE(std::memcmp(out.data(), fx.src_storage.data(), out.size()) == 0);

        // Case 2: Duplicate repair inside unordered K-packet set must return DuplicatePacket cleanly.
        std::vector<uint32_t> dup_ids(ids.begin(), ids.begin() + K);
        dup_ids[K - 1u] = dup_ids[K / 2u];
        REQUIRE(FountainDecodePlan::required_workspace_bytes(K, dup_ids.data(), K, cfg) == 0u);
        REQUIRE(plan.init(K, dup_ids.data(), K, cfg, pws, iws) == Status::DuplicatePacket);
    }
}

}  // namespace

// ============================================================================
// [Test 28] SV-T3-CORE: Unsplit Narrow-q Contraction + Single/Two-Run Aligned
// Repair-ID Grid (Experiment A + closed-form equal-2-run Experiment B):
//   - 7,168 field equivalence checks of closed-form h=2 transport vs V^{-T} G
//   - Exhaustive e = 1..128 byte-exactness (K=256, shortened K=513, Tier16/32)
//   - Partial grid coverage, last legal 0xFFFFFFFF IDs, all-erased tail chunk
//   - All 7 x86 ISAs (Scalar..AVX512_GFNI) parity on stateless & stateful APIs
//   - Dispatch guardrails: odd S, scattered fallback, stateful 64 KiB gate,
//     missing-only output, invalid-output rejection, and +0 B workspace safety.
// ============================================================================
void test_sv_t3_core_unsplit_and_two_run() {
    using namespace serval;
    std::printf("[Test 28] SV-T3-CORE unsplit single/two-run aligned grid (e=1..128, 7 ISAs, gates)...\n");

    // 1. 7,168 closed-form h=2 transport algebraic checks in GF(2^32) (0x11D).
    {
        uint64_t rng_s = 0x573B2026ull;
        auto next_u32 = [&]() noexcept -> uint32_t {
            rng_s += 0x9E3779B97F4A7C15ull;
            uint64_t z = rng_s;
            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
            return static_cast<uint32_t>(z ^ (z >> 31u));
        };
        for (uint32_t t = 0u; t < 7168u; ++t) {
            const uint32_t a = next_u32();
            uint32_t b = next_u32();
            if (b == a) b ^= 1u;
            const uint32_t diff = a ^ b;
            const uint32_t idiff = gf32_inv_log(diff);
            // General V = [[1, a], [1, b]], V^{-1} = idiff * [[b, a], [1, 1]], G = [[0, 1], [1, 1]]:
            // push = diag(diff, diff) * V^{-T} * G == [[1, b^1], [1, a^1]]!
            const uint32_t vinv[2][2] = {
                {gf32_mul_log(b, idiff), gf32_mul_log(a, idiff)},
                {idiff, idiff},
            };
            const uint32_t gmat[2][2] = {{0u, 1u}, {1u, 1u}};
            for (uint32_t i = 0u; i < 2u; ++i) {
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t z = gf32_mul_log(vinv[0][i], gmat[0][j]) ^
                                       gf32_mul_log(vinv[1][i], gmat[1][j]);
                    const uint32_t got = gf32_mul_log(z, diff);
                    const uint32_t want = (j == 0u) ? 1u : ((i == 0u) ? (b ^ 1u) : (a ^ 1u));
                    REQUIRE(got == want);
                }
            }
            const uint32_t y0 = next_u32();
            const uint32_t y1 = next_u32();
            const uint32_t j1 = gf32_mul_log(y0 ^ y1, idiff);
            const uint32_t j0 = y0 ^ gf32_mul_log(a, j1);
            REQUIRE(j0 == (gf32_mul_log(vinv[0][0], y0) ^ gf32_mul_log(vinv[0][1], y1)));
            REQUIRE(j1 == (gf32_mul_log(vinv[1][0], y0) ^ gf32_mul_log(vinv[1][1], y1)));
        }
    }

    auto verify_stateless = [](const BlockFixture& fx,
                               const std::vector<uint8_t>& lost,
                               const std::vector<uint32_t>& rep_indices,
                               bool missing_only_out,
                               FountainDecodeStats* out_stats = nullptr) {
        const uint32_t K = fx.K;
        const size_t S = fx.S;
        const uint32_t e = static_cast<uint32_t>(rep_indices.size());
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(K, S));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(K, S));
        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx.src_ptrs.data()) == Status::Ok);

        const size_t rep_wire = ((S + size_t{3u}) / size_t{4u}) * size_t{4u};
        std::vector<uint8_t> rep_buf(static_cast<size_t>(e) * rep_wire);
        std::vector<uint32_t> pkt_ids;
        std::vector<const uint8_t*> pkt_ptrs;
        std::vector<size_t> pkt_lens;
        pkt_ids.reserve(K);
        pkt_ptrs.reserve(K);
        pkt_lens.reserve(K);
        for (uint32_t i = 0u; i < K; ++i) {
            if (!lost[i]) {
                pkt_ids.push_back(i);
                pkt_ptrs.push_back(fx.src_ptrs[i]);
                pkt_lens.push_back(S);
            }
        }
        for (uint32_t r = 0u; r < e; ++r) {
            uint8_t* const dst = rep_buf.data() + static_cast<size_t>(r) * rep_wire;
            size_t wr = 0u;
            REQUIRE(enc.emit_repair(rep_indices[r], dst, emit_ws, &wr) == Status::Ok);
            REQUIRE(wr == rep_wire);
            pkt_ids.push_back(K + rep_indices[r]);
            pkt_ptrs.push_back(dst);
            pkt_lens.push_back(wr);
        }

        std::vector<uint8_t> out_buf(static_cast<size_t>(K) * S, uint8_t{0xA5u});
        std::vector<uint8_t*> out_ptrs(K, nullptr);
        for (uint32_t i = 0u; i < K; ++i) {
            if (!missing_only_out || lost[i]) {
                out_ptrs[i] = out_buf.data() + static_cast<size_t>(i) * S;
            }
        }
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(K, S));
        FountainDecodeStats st{};
        REQUIRE(FountainDecoder::decode_block_stateless(
                    K, S, pkt_ids.data(), pkt_ptrs.data(), pkt_lens.data(),
                    static_cast<uint32_t>(pkt_ids.size()), out_ptrs.data(), dec_ws,
                    ParallelForFn{}, FountainConfig{}, &st) == Status::Ok);
        for (uint32_t i = 0u; i < K; ++i) {
            if (!missing_only_out || lost[i]) {
                REQUIRE(std::memcmp(out_ptrs[i], fx.src_ptrs[i], S) == 0);
            }
        }
        if (out_stats != nullptr) *out_stats = st;
    };

#if defined(CHEETAH_RATELESS_ENABLE_TEST_HOOKS) && CHEETAH_RATELESS_ENABLE_TEST_HOOKS
    struct ScopedGridMode {
        explicit ScopedGridMode(int m) noexcept { detail::fountain_set_test_unsplit_grid_mode(m); }
        ~ScopedGridMode() noexcept { detail::fountain_set_test_unsplit_grid_mode(0); }
    };

    // 2. Exhaustive e = 1..128 across K=256 (Tier16 partial) and shortened K=513 (Tier32 partial + erased tail 512)!
    {
        ScopedDecDiag diag_guard;
        ScopedGridMode force_h1(1);
        BlockFixture fx256, fx513;
        fx256.init(256u, 64u, 0x57310001ull);
        fx513.init(513u, 64u, 0x57310002ull);
        for (uint32_t e = 1u; e <= 128u; ++e) {
            std::vector<uint8_t> lost256(256u, 0u);
            for (uint32_t j = 0u; j < e; ++j) lost256[(j * 7u + 3u) & 255u] = 1u;
            std::vector<uint32_t> reps256(e);
            for (uint32_t j = 0u; j < e; ++j) {
                reps256[j] = (e >= 3u && j + 1u == e) ? (5000u + j) : j;
            }
            detail::fountain_diag_reset();
            verify_stateless(fx256, lost256, reps256, (e & 1u) != 0u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);

            std::vector<uint8_t> lost513(513u, 0u);
            lost513[512u] = 1u;
            for (uint32_t j = 1u; j < e; ++j) lost513[(j * 11u) % 512u] = 1u;
            std::vector<uint32_t> reps513(e);
            for (uint32_t j = 0u; j < e; ++j) {
                reps513[j] = 131072u + ((j % 8u == 7u) ? (4096u + j) : j);
            }
            detail::fountain_diag_reset();
            verify_stateless(fx513, lost513, reps513, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);
        }
    }

    // 2b. Forced h=2 (Tier16 & Tier32, full/partial/unequal occupancy, mixed-tier coords) + S=4 & multi-tile tails!
    {
        ScopedDecDiag diag_guard;
        // Forced h=2 across Tier16 (K=512) and Tier32 (K=513, mixed-tier run0<65536 + run1>=65536)
        {
            ScopedGridMode force_h2(2);
            BlockFixture fx512_s4, fx513_s4;
            fx512_s4.init(512u, 4u, 0x5731B001ull);
            fx513_s4.init(513u, 4u, 0x5731B002ull);
            const uint32_t e_vals[] = {2u, 8u, 9u, 16u, 33u, 64u, 128u};
            for (uint32_t e : e_vals) {
                uint32_t q = 2u;
                while (q < e) q <<= 1u;
                const uint32_t m2 = q >> 1u;
                const uint32_t c0 = (e == 2u) ? 1u : m2;
                const uint32_t c1 = (e == 2u) ? 1u : (e - c0 > 2u ? e - c0 - 1u : e - c0);
                const uint32_t rem = e - c0 - c1;

                // Tier16 (K=512, S=4 minimum aligned): full grid (rem==0) or unequal partial (rem>0)
                std::vector<uint8_t> lost16(512u, 0u);
                for (uint32_t j = 0u; j < e; ++j) lost16[(j * 3u + 1u) & 511u] = 1u;
                std::vector<uint32_t> reps16;
                for (uint32_t j = 0u; j < c0; ++j) reps16.push_back(4096u + j);
                for (uint32_t j = 0u; j < c1; ++j) reps16.push_back(8192u + j);
                for (uint32_t j = 0u; j < rem; ++j) reps16.push_back(20000u + j * 17u);
                detail::fountain_diag_reset();
                verify_stateless(fx512_s4, lost16, reps16, (e & 1u) != 0u);
                REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
                REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 1u);

                // Tier32 (K=513, S=4, mixed-tier: run 0 in Tier16 [4096..], run 1 in Tier32 [131072..])
                std::vector<uint8_t> lost32(513u, 0u);
                lost32[512u] = 1u;
                for (uint32_t j = 1u; j < e; ++j) lost32[(j * 5u) % 512u] = 1u;
                std::vector<uint32_t> reps32;
                for (uint32_t j = 0u; j < c0; ++j) reps32.push_back(4096u - 1024u + j);
                for (uint32_t j = 0u; j < c1; ++j) reps32.push_back(131072u - 1024u + j);
                for (uint32_t j = 0u; j < rem; ++j) reps32.push_back(200000u + j * 29u);
                detail::fountain_diag_reset();
                verify_stateless(fx513_s4, lost32, reps32, false);
                REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
                REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 1u);
            }
        }
        // Multi-tile tail (S=5000 -> L=1250 > w_tile=1024 -> 2 tiles 1024 + 226) + S=4 h=1 + nominal regime check (A-03)
        {
            BlockFixture fx_mt16, fx_mt32, fx_reg;
            fx_mt16.init(512u, 5000u, 0x5731C001ull);
            fx_mt32.init(513u, 5000u, 0x5731C002ull);
            std::vector<uint8_t> lost32(512u, 0u);
            for (uint32_t j = 0u; j < 32u; ++j) lost32[j * 16u + 3u] = 1u;
            std::vector<uint32_t> reps_h1_full(32u);
            for (uint32_t j = 0u; j < 32u; ++j) reps_h1_full[j] = j;
            std::vector<uint32_t> reps_h2_unequal;
            for (uint32_t j = 0u; j < 16u; ++j) reps_h2_unequal.push_back(4096u + j);
            for (uint32_t j = 0u; j < 13u; ++j) reps_h2_unequal.push_back(8192u + j);
            for (uint32_t j = 0u; j < 3u; ++j)  reps_h2_unequal.push_back(16384u + j * 37u);
            detail::fountain_diag_reset();
            verify_stateless(fx_mt16, lost32, reps_h1_full, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);
            detail::fountain_diag_reset();
            verify_stateless(fx_mt16, lost32, reps_h2_unequal, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 1u);

            std::vector<uint8_t> lost513(513u, 0u);
            for (uint32_t j = 0u; j < 32u; ++j) lost513[j * 16u + 5u] = 1u;
            std::vector<uint32_t> reps32_h2;
            for (uint32_t j = 0u; j < 16u; ++j) reps32_h2.push_back(0x00100000u - 1024u + j);
            for (uint32_t j = 0u; j < 13u; ++j) reps32_h2.push_back(0x00200000u - 1024u + j);
            for (uint32_t j = 0u; j < 3u; ++j)  reps32_h2.push_back(0x00300000u + j * 41u);
            detail::fountain_diag_reset();
            verify_stateless(fx_mt32, lost513, reps32_h2, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 1u);

            // A-03 nominal regime classification invariance (K=1024, S=1408, e=8 -> nominal RegimeA_Direct)
            fx_reg.init(1024u, 1408u, 0x5731D001ull);
            std::vector<uint8_t> lost8(1024u, 0u);
            for (uint32_t j = 0u; j < 8u; ++j) lost8[j * 127u] = 1u;
            std::vector<uint32_t> reps8(8u);
            for (uint32_t j = 0u; j < 8u; ++j) reps8[j] = j;
            FountainDecodeStats st_nom{};
            detail::fountain_diag_reset();
            verify_stateless(fx_reg, lost8, reps8, false, &st_nom);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);
            REQUIRE(st_nom.regime == FountainDecodeRegime::RegimeA_Direct);
            detail::fountain_diag_reset();
            const auto st_stateful_nom = run_roundtrip(fx_reg, lost8, reps8, FountainConfig{});
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);
            REQUIRE(st_stateful_nom.regime == FountainDecodeRegime::RegimeA_Direct);
        }
    }

    // 3. Closed-form h=2 two-run (Tier16 & Tier32, partial & full) + all supported ISAs parity (stateless & stateful)!
    std::string executed_isas;
    {
        const IsaLevel isas[] = {
            IsaLevel::Scalar, IsaLevel::Ssse3, IsaLevel::Avx128, IsaLevel::Avx2,
            IsaLevel::Avx2Gfni, IsaLevel::Avx512, IsaLevel::Avx512Gfni,
        };
        BlockFixture fx;
        fx.init(513u, 1408u, 0x57320001ull);
        std::vector<uint8_t> lost(513u, 0u);
        for (uint32_t j = 0u; j < 64u; ++j) lost[j * 8u] = 1u;

        // (a) Single-run with 4 residual repairs (Tier16, h=1)
        std::vector<uint32_t> reps_h1(64u);
        for (uint32_t j = 0u; j < 60u; ++j) reps_h1[j] = j;
        for (uint32_t j = 60u; j < 64u; ++j) reps_h1[j] = 4096u + j * 13u;

        // (b) Two distant aligned runs with 4 residual repairs (Tier16, h=2, unequal 32 + 28 + 4)
        std::vector<uint32_t> reps_h2_t16;
        for (uint32_t j = 0u; j < 32u; ++j) reps_h2_t16.push_back(4096u - 1024u + j);
        for (uint32_t j = 0u; j < 28u; ++j) reps_h2_t16.push_back(8192u - 1024u + j);
        for (uint32_t j = 0u; j < 4u; ++j)  reps_h2_t16.push_back(16384u + j * 19u);

        // (c) Two distant aligned runs with 4 residual repairs (Tier32, h=2)
        std::vector<uint32_t> reps_h2_t32;
        for (uint32_t j = 0u; j < 30u; ++j) reps_h2_t32.push_back(0x00100000u - 1024u + j);
        for (uint32_t j = 0u; j < 30u; ++j) reps_h2_t32.push_back(0x00200000u - 1024u + j);
        for (uint32_t j = 0u; j < 4u; ++j)  reps_h2_t32.push_back(0x00300000u + j * 7919u);

        // (d) Last legal 2^32 repair IDs (e=127, K=512, T=512 -> max_id = 0xFFFFFFFF)
        BlockFixture fx512;
        fx512.init(512u, 1408u, 0x57320002ull);
        std::vector<uint8_t> lost127(512u, 0u);
        for (uint32_t j = 0u; j < 127u; ++j) lost127[j * 4u + 1u] = 1u;
        std::vector<uint32_t> reps127(127u);
        for (uint32_t j = 0u; j < 127u; ++j) reps127[j] = (0xFFFFFFFFu - 512u) - 126u + j;

        ScopedDecDiag diag_guard;
        for (IsaLevel isa : isas) {
            if (!isa_supported(isa)) continue;
            if (!executed_isas.empty()) executed_isas += ",";
            executed_isas += isa_level_name(isa);
            ScopedIsaOverride guard(isa);
            detail::fountain_diag_reset();
            verify_stateless(fx, lost, reps_h1, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);

            detail::fountain_diag_reset();
            verify_stateless(fx, lost, reps_h2_t16, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 1u);

            detail::fountain_diag_reset();
            verify_stateless(fx, lost, reps_h2_t32, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 1u);

            detail::fountain_diag_reset();
            verify_stateless(fx512, lost127, reps127, false);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);

            // Stateful add_packet() + decode() at S=1408 B MUST engage auto grid!
            detail::fountain_diag_reset();
            const auto st_stat = run_roundtrip(fx, lost, reps_h1, FountainConfig{});
            REQUIRE(st_stat.lost_source_count == 64u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 1u);
            REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);
        }
    }

    // 4. Guardrails: odd S, scattered fallback, stateful 64 KiB gated OFF, invalid-output rejection!
    {
        ScopedDecDiag diag_guard;

        // (a) Odd S=1407 -> cleanly declines (hits=0) & recovers bit-exact
        BlockFixture fx_odd;
        fx_odd.init(512u, 1407u, 0x57330001ull);
        std::vector<uint8_t> lost64(512u, 0u);
        for (uint32_t j = 0u; j < 64u; ++j) lost64[j * 8u] = 1u;
        std::vector<uint32_t> reps64(64u);
        for (uint32_t j = 0u; j < 64u; ++j) reps64[j] = j;
        detail::fountain_diag_reset();
        verify_stateless(fx_odd, lost64, reps64, false);
        REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
        REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);

        // (b) Scattered high repair IDs -> cleanly declines (hits=0) in auto mode
        BlockFixture fx_scat;
        fx_scat.init(512u, 1408u, 0x57330002ull);
        std::vector<uint32_t> reps_scat(64u);
        for (uint32_t j = 0u; j < 64u; ++j) reps_scat[j] = 65536u + j * 7919u;
        detail::fountain_diag_reset();
        verify_stateless(fx_scat, lost64, reps_scat, false);
        REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
        REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);

        // (c) Stateful 64 KiB -> gated OFF (hits=0) in auto mode & recovers bit-exact
        BlockFixture fx64k;
        fx64k.init(256u, 65536u, 0x57330003ull);
        std::vector<uint8_t> lost32(256u, 0u);
        for (uint32_t j = 0u; j < 32u; ++j) lost32[j * 8u] = 1u;
        std::vector<uint32_t> reps32(32u);
        for (uint32_t j = 0u; j < 32u; ++j) reps32[j] = j;
        detail::fountain_diag_reset();
        const auto st64k = run_roundtrip(fx64k, lost32, reps32, FountainConfig{});
        REQUIRE(st64k.lost_source_count == 32u);
        REQUIRE(detail::fountain_diag_get(kDiagUnsplitGrid) == 0u);
        REQUIRE(detail::fountain_diag_get(kDiagUnsplitGridH2) == 0u);

        // (d) Invalid-output rejection (nullptr on lost slot -> Status::InvalidArgument, 0 writes)
        std::vector<uint32_t> pkt_ids;
        std::vector<const uint8_t*> pkt_ptrs;
        std::vector<size_t> pkt_lens;
        for (uint32_t i = 0u; i < 512u; ++i) {
            if (!lost64[i]) {
                pkt_ids.push_back(i);
                pkt_ptrs.push_back(fx_scat.src_ptrs[i]);
                pkt_lens.push_back(1408u);
            }
        }
        Workspace enc_ws(FountainEncoder::required_workspace_bytes(512u, 1408u));
        Workspace emit_ws(FountainEncoder::required_emit_scratch_bytes(512u, 1408u));
        FountainEncoder enc;
        REQUIRE(enc.reset(512u, 1408u, enc_ws) == Status::Ok);
        REQUIRE(enc.encode_block(fx_scat.src_ptrs.data()) == Status::Ok);
        std::vector<uint8_t> rbuf(64u * 1408u);
        for (uint32_t r = 0u; r < 64u; ++r) {
            size_t wr = 0u;
            REQUIRE(enc.emit_repair(r, rbuf.data() + static_cast<size_t>(r) * 1408u, emit_ws, &wr) == Status::Ok);
            pkt_ids.push_back(512u + r);
            pkt_ptrs.push_back(rbuf.data() + static_cast<size_t>(r) * 1408u);
            pkt_lens.push_back(1408u);
        }
        std::vector<uint8_t> canary(512u * 1408u, uint8_t{0x5Cu});
        std::vector<uint8_t*> bad_out(512u);
        for (uint32_t i = 0u; i < 512u; ++i) bad_out[i] = canary.data() + static_cast<size_t>(i) * 1408u;
        bad_out[0] = nullptr;  // lost slot 0 is nullptr -> MUST reject!
        Workspace dec_ws(FountainDecoder::required_workspace_bytes(512u, 1408u));
        REQUIRE(FountainDecoder::decode_block_stateless(
                    512u, 1408u, pkt_ids.data(), pkt_ptrs.data(), pkt_lens.data(),
                    static_cast<uint32_t>(pkt_ids.size()), bad_out.data(), dec_ws) ==
                Status::InvalidArgument);
        for (uint8_t b : canary) REQUIRE(b == uint8_t{0x5Cu});
    }
    std::printf("  -> PASS (SV-T3-CORE: 7,168 h=2 checks, e=1..128 h1, forced h2 T16+T32, S=4 & 5000 tails, ISAs=[%s])\n",
                executed_isas.c_str());
#else
    std::printf("  -> PASS (SV-T3-CORE: 7,168 h=2 checks)\n");
#endif
}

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
    test_track_t4_wavefront_rebase_pacing_quotient_minimal();
    test_wave_b2d_r2_u2_multi_radix_dfs_and_frontier();
    test_wave_b3d_const_concurrent_emit();
    test_wave_c25_nodfs_ep0_pair6_role_sharing();
    test_wave_c25_w1_eval_point_p5_and_cand2();
    test_wave_c4_m1_encoder_regressions();
    test_pass2_p1_and_p2_regressions();
    test_wave_d_f3_alt_and_f2_a();
    test_nw4_ongrid_and_subspace_fiber();
    test_p0_plan_unordered_k1024();
    test_sv_t3_core_unsplit_and_two_run();

    std::printf("ALL Mode 1 Fountain tests PASSED (%llu assertions).\n",
                static_cast<unsigned long long>(g_checks.load(std::memory_order_relaxed)));
    return 0;
}
