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
#include "cheetah_rateless/fountain.hpp"
#include "cheetah_rateless/thread_pool.hpp"
#ifdef CHEETAH_RATELESS_VERIFY_MODE2
#include "cheetah_rateless/stream.hpp"
#endif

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

// ============================================================================
// Mode 1 Differential Helper:
//   Runs identical encode + repair emission + decode across a list of
//   (IsaLevel, ParallelForFn) configurations, asserting bit-exact equality
//   of EVERY emitted repair packet, EVERY recovered source byte, and decode stats!
// ============================================================================

struct Mode1TrialSpec {
    uint32_t K = 0u;
    size_t S = 0u;
    uint64_t seed = 0u;
    std::vector<uint8_t> lost_mask;
    std::vector<uint32_t> repair_indices;  // 0-based repair_idx (coord = T + repair_idx)
    FountainConfig cfg{};
    bool use_batch_emit = false;
    bool use_repair_set = false;
    bool verify_zero_alloc = true;
};

struct Mode1RunConfig {
    IsaLevel isa = IsaLevel::Scalar;
    ParallelForFn pfor{};
    uint32_t max_threads = 1u;
};

void run_mode1_differential(const Mode1TrialSpec& spec, const std::vector<Mode1RunConfig>& runs) {
    const uint32_t K = spec.K;
    const size_t S = spec.S;
    const size_t wire_4l = FountainEncoder::max_repair_wire_bytes(S);
    REQUIRE(spec.lost_mask.size() == K);

    std::vector<uint8_t> src_storage(static_cast<size_t>(K) * S);
    {
        SplitMix64 rng(spec.seed);
        fill_random_bytes(src_storage.data(), src_storage.size(), rng);
    }
    std::vector<const uint8_t*> src_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        src_ptrs[i] = src_storage.data() + static_cast<size_t>(i) * S;
    }

    // Reference outputs from runs[0] (typically Scalar 1T).
    uint64_t ref_repair_hash = 0u;
    std::vector<uint8_t> ref_first_repair;
    std::vector<uint8_t> ref_last_repair;
    FountainDecodeRegime ref_regime = FountainDecodeRegime::None;
    Tier ref_tier = Tier::Tier8;

    const size_t num_reps = spec.repair_indices.size();
    std::vector<uint8_t> rep_flat(num_reps * wire_4l);
    std::vector<size_t> rep_lens(num_reps);
    std::vector<uint8_t> out_storage(static_cast<size_t>(K) * S);
    std::vector<uint8_t*> out_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        out_ptrs[i] = out_storage.data() + static_cast<size_t>(i) * S;
    }

    Workspace enc_ws;
    Workspace scr_ws;
    Workspace dec_ws;

    for (size_t ri = 0u; ri < runs.size(); ++ri) {
        const Mode1RunConfig& rc = runs[ri];
        if (!isa_supported(rc.isa)) {
            continue;
        }
        ScopedIsaOverride guard(rc.isa);
        REQUIRE(guard.applied());

        const size_t need_enc = FountainEncoder::required_workspace_bytes(K, S, spec.cfg);
        size_t need_scr = FountainEncoder::required_emit_scratch_bytes(K, S, rc.max_threads);
        if (spec.use_repair_set && num_reps > 0u) {
            const size_t set_scr = FountainEncoder::required_emit_set_scratch_bytes(
                K, S, static_cast<uint32_t>(num_reps), rc.max_threads);
            if (set_scr > need_scr) {
                need_scr = set_scr;
            }
        }
        const size_t need_dec = FountainDecoder::required_workspace_bytes(K, S, spec.cfg, rc.max_threads);

        enc_ws.reset();
        scr_ws.reset();
        dec_ws.reset();
        REQUIRE(enc_ws.reserve(need_enc));
        REQUIRE(scr_ws.reserve(need_scr));
        REQUIRE(dec_ws.reserve(need_dec));

        const uint64_t enc_allocs_before = enc_ws.heap_allocations();
        const uint64_t scr_allocs_before = scr_ws.heap_allocations();
        const uint64_t dec_allocs_before = dec_ws.heap_allocations();

        FountainEncoder enc;
        REQUIRE(enc.reset(K, S, enc_ws, spec.cfg) == Status::Ok);
        REQUIRE(enc.encode_block(src_ptrs.data(), rc.pfor) == Status::Ok);

        // Check if repair_indices are strictly contiguous so batch emit can be exercised.
        bool is_contiguous = (num_reps > 1u);
        for (size_t j = 1u; j < num_reps && is_contiguous; ++j) {
            if (spec.repair_indices[j] != spec.repair_indices[j - 1u] + 1u) {
                is_contiguous = false;
            }
        }

        if (num_reps > 0u) {
            if (spec.use_repair_set) {
                std::vector<uint8_t*> rptrs(num_reps);
                for (size_t j = 0u; j < num_reps; ++j) {
                    rptrs[j] = rep_flat.data() + j * wire_4l;
                    rep_lens[j] = FountainEncoder::repair_wire_bytes_for_index(
                        S, K, spec.repair_indices[j]);
                }
                scr_ws.reset();
                REQUIRE(enc.emit_repair_set(spec.repair_indices.data(),
                                            static_cast<uint32_t>(num_reps),
                                            rptrs.data(), scr_ws, rc.pfor) == Status::Ok);
            } else if (spec.use_batch_emit && is_contiguous) {
                std::vector<uint8_t*> rptrs(num_reps);
                for (size_t j = 0u; j < num_reps; ++j) {
                    rptrs[j] = rep_flat.data() + j * wire_4l;
                    rep_lens[j] = FountainEncoder::repair_wire_bytes_for_index(
                        S, K, spec.repair_indices[j]);
                }
                scr_ws.reset();
                REQUIRE(enc.emit_repair_batch(spec.repair_indices[0],
                                              static_cast<uint32_t>(num_reps),
                                              rptrs.data(), scr_ws, rc.pfor) == Status::Ok);
            } else {
                for (size_t j = 0u; j < num_reps; ++j) {
                    uint8_t* dst = rep_flat.data() + j * wire_4l;
                    size_t wlen = 0u;
                    scr_ws.reset();
                    REQUIRE(enc.emit_repair(spec.repair_indices[j], dst, scr_ws, &wlen) == Status::Ok);
                    rep_lens[j] = wlen;
                }
            }
        }

        // Hash ALL emitted repairs + capture first & last repair bytes for exact bit comparison.
        uint64_t cur_hash = 0xCBF29CE484222325ull;
        for (size_t j = 0u; j < num_reps; ++j) {
            cur_hash = fnv1a_hash(rep_flat.data() + j * wire_4l, rep_lens[j], cur_hash);
        }

        // Decode.
        FountainDecoder dec;
        REQUIRE(dec.reset(K, S, dec_ws, spec.cfg) == Status::Ok);
        for (uint32_t m = 0u; m < K; ++m) {
            if (!spec.lost_mask[m]) {
                REQUIRE(dec.add_packet(m, src_ptrs[m], S) == Status::Ok);
            }
        }
        for (size_t j = 0u; j < num_reps; ++j) {
            const uint32_t pid = FountainEncoder::repair_packet_id(K, spec.repair_indices[j]);
            const Status st = dec.add_packet(pid, rep_flat.data() + j * wire_4l, rep_lens[j]);
            const bool is_dup = (std::find(spec.repair_indices.begin(),
                                           spec.repair_indices.begin() + static_cast<std::ptrdiff_t>(j),
                                           spec.repair_indices[j]) !=
                                 spec.repair_indices.begin() + static_cast<std::ptrdiff_t>(j));
            REQUIRE(st == (is_dup ? Status::DuplicatePacket : Status::Ok));
        }
        REQUIRE(dec.can_decode());

        std::memset(out_storage.data(), 0x5Au, out_storage.size());
        REQUIRE(dec.decode(out_ptrs.data(), rc.pfor) == Status::Ok);
        REQUIRE(std::memcmp(out_storage.data(), src_storage.data(), src_storage.size()) == 0);

        if (spec.verify_zero_alloc) {
            REQUIRE(enc_ws.heap_allocations() == enc_allocs_before);
            REQUIRE(scr_ws.heap_allocations() == scr_allocs_before);
            REQUIRE(dec_ws.heap_allocations() == dec_allocs_before);
        }

        if (ri == 0u) {
            ref_repair_hash = cur_hash;
            ref_regime = dec.last_regime_used();
            ref_tier = dec.active_tier();
            if (num_reps > 0u) {
                ref_first_repair.assign(rep_flat.data(), rep_flat.data() + rep_lens[0]);
                const size_t last = num_reps - 1u;
                ref_last_repair.assign(rep_flat.data() + last * wire_4l,
                                       rep_flat.data() + last * wire_4l + rep_lens[last]);
            }
        } else {
            REQUIRE(cur_hash == ref_repair_hash);
            if (spec.cfg.direct_cauchy_max_erasures != FountainConfig::kAutoThreshold &&
                spec.cfg.residual_fastpath_max_erasures != FountainConfig::kAutoThreshold) {
                REQUIRE(dec.last_regime_used() == ref_regime);
            }
            REQUIRE(dec.active_tier() == ref_tier);
            if (num_reps > 0u) {
                REQUIRE(std::memcmp(rep_flat.data(), ref_first_repair.data(), rep_lens[0]) == 0);
                const size_t last = num_reps - 1u;
                REQUIRE(std::memcmp(rep_flat.data() + last * wire_4l,
                                    ref_last_repair.data(), rep_lens[last]) == 0);
            }
        }
    }
}

// Build exact loss & repair patterns required by the verification matrix.
enum class Mode1LossKind {
    ZeroLoss,         // 0%
    OnePercent,       // 1% (min 1)
    FiftyPercent,     // 50%
    NinetyNinePct,    // 99% uniform (dense multi-block)
    Scattered9995,    // 99.95% 1-per-block scattered reaching packet_id = 5,000,000
    Scattered2e32,    // Full 2^32 horizon [2^24, 0xFFFFFFFF] via unsorted emit_repair_set
    AllSysLost,       // e_0 == K (100% systematic loss)
};

Mode1TrialSpec make_mode1_trial(uint32_t K, size_t S, Mode1LossKind kind, uint64_t seed) {
    Mode1TrialSpec spec{};
    spec.K = K;
    spec.S = S;
    spec.seed = seed;
    spec.lost_mask.assign(K, 0u);
    SplitMix64 rng(seed ^ 0xA5A5A5A5ull);
    const uint32_t T = FountainEncoder::domain_size(K);

    switch (kind) {
        case Mode1LossKind::ZeroLoss: {
            break;
        }
        case Mode1LossKind::OnePercent: {
            const uint32_t e0 = std::max<uint32_t>(1u, K / 100u);
            std::vector<uint32_t> perm(K);
            std::iota(perm.begin(), perm.end(), 0u);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t j = i + rng.uniform(K - i);
                std::swap(perm[i], perm[j]);
                spec.lost_mask[perm[i]] = 1u;
            }
            spec.repair_indices.resize(e0);
            const uint32_t start = rng.uniform(std::min<uint32_t>(T, 64u));
            for (uint32_t i = 0u; i < e0; ++i) {
                spec.repair_indices[i] = start + i;
            }
            spec.use_batch_emit = true;
            break;
        }
        case Mode1LossKind::FiftyPercent: {
            const uint32_t e0 = std::max<uint32_t>(1u, (K + 1u) / 2u);
            std::vector<uint32_t> perm(K);
            std::iota(perm.begin(), perm.end(), 0u);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t j = i + rng.uniform(K - i);
                std::swap(perm[i], perm[j]);
                spec.lost_mask[perm[i]] = 1u;
            }
            spec.repair_indices.resize(e0);
            // Put repairs across block 1 and block 2 (testing C_b != 1!).
            for (uint32_t i = 0u; i < e0; ++i) {
                spec.repair_indices[i] = T + i;  // coord = 2*T + i (block 2)
            }
            spec.use_batch_emit = true;
            break;
        }
        case Mode1LossKind::NinetyNinePct: {
            const uint32_t e0 = (K <= 1u) ? 1u : std::max<uint32_t>(1u, K - std::max<uint32_t>(1u, K / 100u));
            std::vector<uint32_t> perm(K);
            std::iota(perm.begin(), perm.end(), 0u);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t j = i + rng.uniform(K - i);
                std::swap(perm[i], perm[j]);
                spec.lost_mask[perm[i]] = 1u;
            }
            spec.repair_indices.reserve(e0);
            // Spread across 3 dense blocks (including C_b != 1).
            const uint32_t per_blk = (e0 + 2u) / 3u;
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t blk = i / per_blk;  // 0, 1, 2 -> coord blocks 1, 2, 3
                const uint32_t off = i % per_blk;
                spec.repair_indices.push_back(blk * T + off);
            }
            spec.use_batch_emit = false;
            break;
        }
        case Mode1LossKind::Scattered9995: {
            // Simulate 99.95% loss (1 surviving packet per ~2000 sent, 1-per-block scattered up to packet_id = 5,000,000).
            // Cap sparse count at 64 for very large K so 1-per-block emit stays fast while always hitting
            // Regime C SubproductTree (e_0 > 32) and packet_id = 5,000,000!
            const uint32_t target_e0 = (K <= 64u) ? K : std::min<uint32_t>(K, 48u);
            std::vector<uint32_t> perm(K);
            std::iota(perm.begin(), perm.end(), 0u);
            for (uint32_t i = 0u; i < target_e0; ++i) {
                const uint32_t j = i + rng.uniform(K - i);
                std::swap(perm[i], perm[j]);
                spec.lost_mask[perm[i]] = 1u;
            }
            // Disable micro-coset cache so 1-per-block emit uses O(T) single-point w^1 folding.
            spec.cfg.single_emit_cache_rows = 0u;

            // Target final packet_id == 5,000,000 (repair_idx = 5,000,000 - K, coord = T + 5,000,000 - K).
            const uint32_t max_ridx = (5000000u > K) ? (5000000u - K) : 0u;
            const uint32_t max_blk = (T + max_ridx) / T;  // >= 1
            spec.repair_indices.reserve(target_e0);
            if (target_e0 == 1u) {
                spec.repair_indices.push_back(max_ridx);
            } else {
                // Strictly distinct blocks, 1 repair per block, ending at packet_id = 5,000,000!
                const uint32_t usable_blks = (max_blk > 1u) ? (max_blk - 1u) : 1u;
                uint32_t prev_blk = 0u;
                for (uint32_t i = 0u; i + 1u < target_e0; ++i) {
                    uint32_t blk = 1u + static_cast<uint32_t>(
                        (static_cast<uint64_t>(i) * usable_blks) / target_e0);
                    if (blk <= prev_blk) blk = prev_blk + 1u;
                    if (blk >= max_blk) {
                        // Fallback if T is huge (e.g. K=131072 -> max_blk=38): use higher blocks past 5M.
                        blk = prev_blk + 1u;
                    }
                    prev_blk = blk;
                    const uint32_t off = rng.uniform(T);
                    const uint32_t coord = blk * T + off;
                    if (coord >= T && coord < kMaxDomainSize) {
                        spec.repair_indices.push_back(coord - T);
                    }
                }
                // Ensure exact packet_id = 5,000,000 is included (unless duplicate block, then shift +T).
                uint32_t last_ridx = max_ridx;
                while (std::find(spec.repair_indices.begin(), spec.repair_indices.end(), last_ridx) !=
                       spec.repair_indices.end()) {
                    last_ridx += T;
                }
                spec.repair_indices.push_back(last_ridx);
            }
            spec.use_batch_emit = false;
            break;
        }
        case Mode1LossKind::Scattered2e32: {
            // Full 2^32 rateless horizon: 1-per-block scattered repairs spanning [2^24, 2^32 - 1],
            // explicitly including coord == 0xFFFFFFFF, emitted in shuffled order via emit_repair_set!
            const uint32_t target_e0 = (K <= 48u) ? K : std::min<uint32_t>(K, 44u);
            std::vector<uint32_t> perm(K);
            std::iota(perm.begin(), perm.end(), 0u);
            for (uint32_t i = 0u; i < target_e0; ++i) {
                const uint32_t j = i + rng.uniform(K - i);
                std::swap(perm[i], perm[j]);
                spec.lost_mask[perm[i]] = 1u;
            }
            spec.cfg.single_emit_cache_rows = 0u;
            const uint32_t max_ridx = FountainEncoder::max_repair_count(K) - 1u;  // coord == 0xFFFFFFFF!
            const uint64_t total_blks = kMaxCoordCount / T;
            const uint64_t min_hi_blk = std::max<uint64_t>(1u, (uint64_t{1u} << 24u) / T);
            const uint64_t span_blks = (total_blks > min_hi_blk + 1u) ? (total_blks - min_hi_blk - 1u) : 1u;

            spec.repair_indices.reserve(target_e0);
            if (target_e0 == 1u) {
                spec.repair_indices.push_back(max_ridx);
            } else {
                uint64_t prev_blk = min_hi_blk - 1u;
                for (uint32_t i = 0u; i + 1u < target_e0; ++i) {
                    uint64_t blk = min_hi_blk + (static_cast<uint64_t>(i) * span_blks) / target_e0;
                    if (blk <= prev_blk) blk = prev_blk + 1u;
                    if (blk >= total_blks - 1u) blk = total_blks - 2u;
                    prev_blk = blk;
                    const uint32_t off = rng.uniform(T);
                    const uint64_t coord = blk * T + off;
                    spec.repair_indices.push_back(static_cast<uint32_t>(coord - T));
                }
                spec.repair_indices.push_back(max_ridx);
                // Shuffle order so emit_repair_set exercises unsorted > 2^24 grouping!
                for (size_t i = spec.repair_indices.size(); i > 1u; --i) {
                    const size_t j = rng.uniform(static_cast<uint32_t>(i));
                    std::swap(spec.repair_indices[i - 1u], spec.repair_indices[j]);
                }
            }
            spec.use_repair_set = true;
            break;
        }
        case Mode1LossKind::AllSysLost: {
            std::fill(spec.lost_mask.begin(), spec.lost_mask.end(), uint8_t{1u});
            spec.repair_indices.resize(K);
            // Start in block 1 or block 2 (C_b != 1).
            const uint32_t base = (K <= 256u) ? T : 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                spec.repair_indices[i] = base + i;
            }
            spec.use_batch_emit = true;
            break;
        }
    }
    return spec;
}

void test_mode1_differential_matrix(ThreadPool& pool8, ThreadPool& pool32, ThreadPool& pool64) {
    const auto isas = available_isas();
    std::vector<Mode1RunConfig> isa_runs;
    for (IsaLevel isa : isas) {
        isa_runs.push_back(Mode1RunConfig{isa, ParallelForFn{}, 1u});
    }

    // 1. Edge K in {1, 2, 3, 127, 255, 256, 257} x odd S in {1, 3, 17, 1408} x ALL 7 loss patterns
    //    (incl. 2^32 horizon emit_repair_set up to 0xFFFFFFFF) across ALL host ISAs!
    const std::array<uint32_t, 7> small_ks = {1u, 2u, 3u, 127u, 255u, 256u, 257u};
    const std::array<size_t, 4> small_ss = {1u, 3u, 17u, 1408u};
    const std::array<Mode1LossKind, 7> all_losses = {
        Mode1LossKind::ZeroLoss,
        Mode1LossKind::OnePercent,
        Mode1LossKind::FiftyPercent,
        Mode1LossKind::NinetyNinePct,
        Mode1LossKind::Scattered9995,
        Mode1LossKind::Scattered2e32,
        Mode1LossKind::AllSysLost,
    };

    uint64_t seed_counter = 0xF0010000ull;
    for (uint32_t K : small_ks) {
        for (size_t S : small_ss) {
            for (Mode1LossKind lk : all_losses) {
                auto spec = make_mode1_trial(K, S, lk, ++seed_counter);
                run_mode1_differential(spec, isa_runs);
            }
        }
    }
    std::printf("[PASS] Mode 1 edge K={1,2,3,127,255,256,257} x S={1,3,17,1408} x 7 loss patterns incl. 2^32 (%zu-ISA parity)\n",
                isas.size());

    // 2. Large S = 32768 across K in {1, 2, 3, 127, 255, 256, 257} (all host ISAs + 1/8/32/64T parity!).
    {
        std::vector<Mode1RunConfig> mt_runs = {
            {IsaLevel::Scalar,     ParallelForFn{}, 1u},
            {IsaLevel::Ssse3,      ParallelForFn{}, 1u},
            {IsaLevel::Avx128,     ParallelForFn{}, 1u},
            {IsaLevel::Avx2,       ParallelForFn{}, 1u},
            {IsaLevel::Avx2,       pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx2,       pool64.parallel_for_fn(), 64u},
            {IsaLevel::Avx2Gfni,   ParallelForFn{}, 1u},
            {IsaLevel::Avx2Gfni,   pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx2Gfni,   pool32.parallel_for_fn(), 32u},
            {IsaLevel::Avx2Gfni,   pool64.parallel_for_fn(), 64u},
            {IsaLevel::Avx512,     ParallelForFn{}, 1u},
            {IsaLevel::Avx512,     pool32.parallel_for_fn(), 32u},
            {IsaLevel::Avx512Gfni, ParallelForFn{}, 1u},
            {IsaLevel::Avx512Gfni, pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx512Gfni, pool32.parallel_for_fn(), 32u},
            {IsaLevel::Avx512Gfni, pool64.parallel_for_fn(), 64u},
        };
        for (uint32_t K : {1u, 3u, 127u, 255u, 256u, 257u}) {
            auto spec = make_mode1_trial(K, 32768u, Mode1LossKind::FiftyPercent, ++seed_counter);
            run_mode1_differential(spec, (K == 257u) ? mt_runs : isa_runs);
        }
        // Also test 99.95% scattered up to 5M, full 2^32 horizon up to 0xFFFFFFFF, and e_0=K at S=32768 across 1/8/32/64T!
        run_mode1_differential(
            make_mode1_trial(256u, 32768u, Mode1LossKind::Scattered9995, ++seed_counter), mt_runs);
        run_mode1_differential(
            make_mode1_trial(256u, 32768u, Mode1LossKind::Scattered2e32, ++seed_counter), mt_runs);
        run_mode1_differential(
            make_mode1_trial(256u, 32768u, Mode1LossKind::AllSysLost, ++seed_counter), mt_runs);
    }
    std::printf("[PASS] Mode 1 S=32768 + 1/8/32/64-core ThreadPool parity across all %zu host ISAs (incl. 2^32 horizon)\n",
                isas.size());

    // 3. Large K in {4096, 4097, 16384} across odd S in {1, 3, 17, 1408} + all loss patterns + 1/8/32/64T parity!
    {
        for (uint32_t K : {4096u, 4097u}) {
            for (size_t S : {size_t{1u}, size_t{3u}, size_t{17u}, size_t{1408u}}) {
                for (Mode1LossKind lk : all_losses) {
                    if (S == 1408u && (lk == Mode1LossKind::FiftyPercent || lk == Mode1LossKind::AllSysLost)) {
                        std::vector<Mode1RunConfig> runs = {
                            {IsaLevel::Scalar,     ParallelForFn{}, 1u},
                            {IsaLevel::Ssse3,      pool8.parallel_for_fn(), 8u},
                            {IsaLevel::Avx128,     pool8.parallel_for_fn(), 8u},
                            {IsaLevel::Avx2,       ParallelForFn{}, 1u},
                            {IsaLevel::Avx2,       pool8.parallel_for_fn(), 8u},
                            {IsaLevel::Avx2Gfni,   ParallelForFn{}, 1u},
                            {IsaLevel::Avx2Gfni,   pool32.parallel_for_fn(), 32u},
                            {IsaLevel::Avx512,     pool8.parallel_for_fn(), 8u},
                            {IsaLevel::Avx512Gfni, ParallelForFn{}, 1u},
                            {IsaLevel::Avx512Gfni, pool8.parallel_for_fn(), 8u},
                            {IsaLevel::Avx512Gfni, pool32.parallel_for_fn(), 32u},
                            {IsaLevel::Avx512Gfni, pool64.parallel_for_fn(), 64u},
                        };
                        run_mode1_differential(make_mode1_trial(K, S, lk, ++seed_counter), runs);
                    } else {
                        run_mode1_differential(make_mode1_trial(K, S, lk, ++seed_counter), isa_runs);
                    }
                }
            }
        }

        // K = 16384 across S in {17, 1408} + all loss patterns + 1/8/32/64T parity!
        for (Mode1LossKind lk : all_losses) {
            run_mode1_differential(make_mode1_trial(16384u, 17u, lk, ++seed_counter), isa_runs);
        }
        {
            std::vector<Mode1RunConfig> mt16k = {
                {IsaLevel::Scalar,     ParallelForFn{}, 1u},
                {IsaLevel::Ssse3,      pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx128,     pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx2,       pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx2Gfni,   pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx512,     pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx512Gfni, ParallelForFn{}, 1u},
                {IsaLevel::Avx512Gfni, pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx512Gfni, pool32.parallel_for_fn(), 32u},
                {IsaLevel::Avx512Gfni, pool64.parallel_for_fn(), 64u},
            };
            run_mode1_differential(
                make_mode1_trial(16384u, 1408u, Mode1LossKind::FiftyPercent, ++seed_counter), mt16k);
            run_mode1_differential(
                make_mode1_trial(16384u, 1408u, Mode1LossKind::Scattered2e32, ++seed_counter), mt16k);
        }
        // K = 4096, S = 32768 (128 MiB) 1/8/32/64T parity across AVX2 / AVX2+GFNI / AVX-512 / AVX-512+GFNI!
        {
            std::vector<Mode1RunConfig> mt128m = {
                {IsaLevel::Avx2,       pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx2Gfni,   ParallelForFn{}, 1u},
                {IsaLevel::Avx2Gfni,   pool32.parallel_for_fn(), 32u},
                {IsaLevel::Avx512,     pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx512Gfni, ParallelForFn{}, 1u},
                {IsaLevel::Avx512Gfni, pool8.parallel_for_fn(), 8u},
                {IsaLevel::Avx512Gfni, pool32.parallel_for_fn(), 32u},
                {IsaLevel::Avx512Gfni, pool64.parallel_for_fn(), 64u},
            };
            run_mode1_differential(
                make_mode1_trial(4096u, 32768u, Mode1LossKind::FiftyPercent, ++seed_counter), mt128m);
        }
    }
    std::printf("[PASS] Mode 1 K={4096,4097,16384} x odd S & 32768 x 7 loss patterns + 1/8/32/64T parity (%zu ISAs)\n",
                isas.size());

    // 4. Smoke checks at K = 65536 and K = 131072 (native Tier 3!) across all host ISAs + MT!
    {
        std::vector<Mode1RunConfig> smoke_runs = {
            {IsaLevel::Scalar,     pool8.parallel_for_fn(), 8u},
            {IsaLevel::Ssse3,      pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx128,     pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx2,       pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx2Gfni,   pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx512,     pool8.parallel_for_fn(), 8u},
            {IsaLevel::Avx512Gfni, ParallelForFn{}, 1u},
            {IsaLevel::Avx512Gfni, pool32.parallel_for_fn(), 32u},
        };
        for (uint32_t K : {65536u, 131072u}) {
            const size_t S = (K == 65536u) ? 17u : 5u;
            run_mode1_differential(make_mode1_trial(K, S, Mode1LossKind::OnePercent, ++seed_counter), smoke_runs);
            run_mode1_differential(make_mode1_trial(K, S, Mode1LossKind::FiftyPercent, ++seed_counter), smoke_runs);
            run_mode1_differential(make_mode1_trial(K, S, Mode1LossKind::Scattered2e32, ++seed_counter), smoke_runs);
        }
    }
    std::printf("[PASS] Mode 1 Tier-3 smoke checks at K=65536 & K=131072 (%zu-ISA + 2^32 + MT parity)\n",
                isas.size());

    // 5. Randomized Seeded Fuzzing (60 trials across random K, odd S, loss regimes, configs, Hybrid B+C)!
    {
        SplitMix64 fuzzer(0xD1FF00222026ull);
        for (int trial = 0; trial < 60; ++trial) {
            const uint32_t K = 1u + fuzzer.uniform(400u);
            const uint32_t T = FountainEncoder::domain_size(K);
            const size_t S = 1u + static_cast<size_t>(fuzzer.uniform(1536u));

            Mode1TrialSpec spec{};
            spec.K = K;
            spec.S = S;
            spec.seed = fuzzer.next();
            spec.lost_mask.assign(K, 0u);

            // Randomize config thresholds to fuzz EVERY regime & crossover boundary!
            spec.cfg.direct_cauchy_max_erasures = fuzzer.uniform(48u);
            spec.cfg.residual_fastpath_max_erasures = (fuzzer.next_u32() & 1u) ? (spec.cfg.direct_cauchy_max_erasures + fuzzer.uniform(64u)) : 0u;
            spec.cfg.dense_block_min_packets = fuzzer.uniform(16u);
            spec.cfg.sparse_direct_max_count = fuzzer.uniform(32u);
            spec.cfg.single_emit_cache_rows = (fuzzer.next_u32() & 1u) ? 16u : 0u;

            const uint32_t e0 = fuzzer.uniform(K + 1u);
            std::vector<uint32_t> perm(K);
            std::iota(perm.begin(), perm.end(), 0u);
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t j = i + fuzzer.uniform(K - i);
                std::swap(perm[i], perm[j]);
                spec.lost_mask[perm[i]] = 1u;
            }

            // Pick a mix of dense + sparse repairs spanning Tier 1, Tier 2, and full 2^32 Tier 3!
            const uint32_t mode = fuzzer.uniform(5u);
            const uint32_t surplus = fuzzer.uniform(5u);
            const uint32_t total_rep = e0 + surplus;
            const uint32_t max_rep_cnt = FountainEncoder::max_repair_count(K);
            std::vector<uint32_t> chosen;
            chosen.reserve(total_rep + 2u);

            auto add_unique = [&](uint32_t ridx) {
                if (ridx < max_rep_cnt &&
                    std::find(chosen.begin(), chosen.end(), ridx) == chosen.end()) {
                    chosen.push_back(ridx);
                }
            };

            if (mode == 0u) {
                // Contiguous dense block (possibly straddling 256 / 65536 / 2^24!).
                const uint32_t sel = fuzzer.uniform(3u);
                const uint32_t base = (sel == 0u) ? fuzzer.uniform(300u)
                                    : (sel == 1u) ? (65530u > T ? 65530u - T : 0u)
                                                  : ((uint32_t{1u} << 24u) - T - 2u);
                for (uint32_t i = 0u; i < total_rep; ++i) add_unique(base + i);
                spec.use_batch_emit = true;
            } else if (mode == 1u) {
                // Multi-block dense (blocks 0, 1, 2, >65536, and >2^24).
                const uint32_t blks[4] = {0u, 1u, (65536u / T) + 2u, ((uint32_t{1u} << 24u) / T) + 5u};
                for (uint32_t i = 0u; i < total_rep; ++i) {
                    const uint32_t b = blks[i & 3u];
                    const uint32_t off = (i >> 2u) % T;
                    add_unique(b * T + off);
                }
            } else if (mode == 2u) {
                // Scattered sparse up to packet_id = 5,000,000.
                spec.cfg.single_emit_cache_rows = 0u;
                for (uint32_t i = 0u; i < total_rep; ++i) {
                    const uint32_t ridx = (i + 1u == total_rep && 5000000u > K)
                                              ? (5000000u - K)
                                              : fuzzer.uniform(5000000u);
                    add_unique(ridx);
                }
            } else if (mode == 3u) {
                // Hybrid: half dense in block 2 (C_b != 1) + half scattered in full 2^32 Tier 3!
                const uint32_t half = total_rep / 2u;
                for (uint32_t i = 0u; i < half; ++i) add_unique(T + (i % T));
                for (uint32_t i = half; i < total_rep; ++i) {
                    const uint32_t hi = fuzzer.next_u32() % max_rep_cnt;
                    add_unique(hi);
                }
            } else {
                // Full 2^32 horizon [2^24, 0xFFFFFFFF] via unsorted emit_repair_set (with duplicates!).
                spec.cfg.single_emit_cache_rows = 0u;
                spec.use_repair_set = true;
                if (total_rep > 0u) add_unique(max_rep_cnt - 1u);  // coord == 0xFFFFFFFF!
                while (chosen.size() < total_rep) {
                    const uint32_t ridx = (uint32_t{1u} << 24u) + (fuzzer.next_u32() % (max_rep_cnt - (uint32_t{1u} << 24u)));
                    add_unique(ridx);
                }
                if (!chosen.empty()) {
                    // Add an intentional duplicate at 0xFFFFFFFF to exercise emit_repair_set dedup!
                    chosen.push_back(chosen[0]);
                }
            }
            while (chosen.size() < e0) {
                add_unique(fuzzer.uniform(100000u));
            }
            spec.repair_indices = std::move(chosen);
            run_mode1_differential(spec, isa_runs);
        }
    }
    std::printf("[PASS] Mode 1 randomized 60-trial differential fuzz suite (%zu-ISA parity incl. 2^32 emit_repair_set)\n",
                isas.size());

    // 5. Strict Asymmetric Thread-Count (T_enc != T_dec) & Cross-ISA (enc_isa != dec_isa)
    //    Independence Matrix + decode_block() (separate + in-place aliased survivors) parity!
    {
        ThreadPool pool3(3u, AffinityPolicy::None);
        ThreadPool pool7(7u, AffinityPolicy::None);
        ThreadPool pool13(13u, AffinityPolicy::None);
        ThreadPool pool16(16u, AffinityPolicy::None);

        const IsaLevel max_isa = isas.back();
        struct AsymRun {
            IsaLevel enc_isa;
            ParallelForFn enc_pfor;
            uint32_t enc_threads;
            IsaLevel dec_isa;
            ParallelForFn dec_pfor;
            uint32_t dec_threads;
        };
        std::vector<AsymRun> asym_runs = {
            // Baseline reference: Scalar 1T -> Scalar 1T
            {IsaLevel::Scalar, ParallelForFn{}, 1u, IsaLevel::Scalar, ParallelForFn{}, 1u},
            // Asymmetric thread counts T_enc != T_dec on host max ISA
            {max_isa, ParallelForFn{}, 1u, max_isa, pool64.parallel_for_fn(), 64u},
            {max_isa, pool64.parallel_for_fn(), 64u, max_isa, ParallelForFn{}, 1u},
            {max_isa, pool7.parallel_for_fn(), 7u, max_isa, pool13.parallel_for_fn(), 13u},
            {max_isa, pool13.parallel_for_fn(), 13u, max_isa, pool7.parallel_for_fn(), 7u},
            {max_isa, pool3.parallel_for_fn(), 3u, max_isa, pool16.parallel_for_fn(), 16u},
            {max_isa, pool32.parallel_for_fn(), 32u, max_isa, ParallelForFn{}, 1u},
            // Cross-ISA + asymmetric thread counts simultaneously!
            {max_isa, pool16.parallel_for_fn(), 16u, IsaLevel::Scalar, ParallelForFn{}, 1u},
            {IsaLevel::Scalar, ParallelForFn{}, 1u, max_isa, pool16.parallel_for_fn(), 16u},
            {IsaLevel::Avx512Gfni, pool7.parallel_for_fn(), 7u, IsaLevel::Ssse3, pool3.parallel_for_fn(), 3u},
            {IsaLevel::Avx2Gfni, pool13.parallel_for_fn(), 13u, IsaLevel::Avx128, pool7.parallel_for_fn(), 7u},
            {IsaLevel::Avx512, pool3.parallel_for_fn(), 3u, IsaLevel::Avx2, pool13.parallel_for_fn(), 13u},
            {IsaLevel::Ssse3, ParallelForFn{}, 1u, IsaLevel::Avx512Gfni, pool8.parallel_for_fn(), 8u},
        };

        struct AsymCase {
            uint32_t K;
            size_t S;
            uint32_t loss_pct;
            bool use_2e32;
            uint64_t seed;
        };
        const std::array<AsymCase, 6> cases = {{
            {257u,  1409u,  5u, false, 0xA5100001ull},   // odd S + non-pow2 K, RegA_Residual
            {257u,  1409u, 50u, false, 0xA5100002ull},   // odd S + non-pow2 K, RegB_Dense
            {1024u, 1408u,  5u, false, 0xA5100003ull},   // K=1024 1408B 5% (RegA_Residual)
            {1024u, 1408u, 50u, false, 0xA5100004ull},   // K=1024 1408B 50% (RegB_Dense)
            {1024u, 1409u, 50u, false, 0xA5100005ull},   // K=1024 odd S=1409B Tier-2 704B dual-group
            {4096u, 32768u, 50u, true, 0xA5100006ull},   // 4096 x 32KB + 2^32 horizon MT slab stress
        }};

        Workspace enc_ws, scr_ws, dec_ws;
        for (const AsymCase& ac : cases) {
            const uint32_t K = ac.K;
            const size_t S = ac.S;
            const size_t wire_4l = FountainEncoder::max_repair_wire_bytes(S);
            const uint32_t max_rep_cnt = FountainEncoder::max_repair_count(K);

            std::vector<uint8_t> src_storage(static_cast<size_t>(K) * S);
            SplitMix64 rng(ac.seed);
            fill_random_bytes(src_storage.data(), src_storage.size(), rng);
            std::vector<const uint8_t*> src_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                src_ptrs[i] = src_storage.data() + static_cast<size_t>(i) * S;
            }

            const uint32_t e0 = std::max<uint32_t>(1u, (K * ac.loss_pct) / 100u);
            std::vector<uint8_t> lost_mask(K, 0u);
            std::vector<uint32_t> perm(K);
            for (uint32_t i = 0u; i < K; ++i) perm[i] = i;
            for (uint32_t i = 0u; i < e0; ++i) {
                const uint32_t j = i + rng.uniform(K - i);
                std::swap(perm[i], perm[j]);
                lost_mask[perm[i]] = 1u;
            }

            std::vector<uint32_t> rep_indices;
            rep_indices.reserve(e0);
            if (ac.use_2e32) {
                // Mix block-1 dense repairs with high 2^32 horizon repairs (incl. 0xFFFFFFFF)!
                const uint32_t hi_cnt = std::min<uint32_t>(32u, e0);
                for (uint32_t i = 0u; i < e0 - hi_cnt; ++i) {
                    rep_indices.push_back(i * 2u + 1u);
                }
                for (uint32_t i = 0u; i < hi_cnt; ++i) {
                    rep_indices.push_back(max_rep_cnt - 1u - i * 131u);
                }
            } else {
                for (uint32_t i = 0u; i < e0; ++i) {
                    rep_indices.push_back(i + (ac.loss_pct == 5u ? 0u : 2u));
                }
            }

            std::vector<uint8_t> rep_flat(static_cast<size_t>(e0) * wire_4l);
            std::vector<uint8_t*> rep_ptrs(e0);
            std::vector<size_t> rep_lens(e0);
            for (uint32_t j = 0u; j < e0; ++j) {
                rep_ptrs[j] = rep_flat.data() + static_cast<size_t>(j) * wire_4l;
                rep_lens[j] = FountainEncoder::repair_wire_bytes_for_index(S, K, rep_indices[j]);
            }

            std::vector<uint32_t> blk_ids;
            std::vector<const uint8_t*> blk_ptrs;
            std::vector<size_t> blk_lens;
            blk_ids.reserve(K);
            blk_ptrs.reserve(K);
            blk_lens.reserve(K);
            for (uint32_t m = 0u; m < K; ++m) {
                if (!lost_mask[m]) {
                    blk_ids.push_back(m);
                    blk_ptrs.push_back(src_ptrs[m]);
                    blk_lens.push_back(S);
                }
            }
            for (uint32_t j = 0u; j < e0; ++j) {
                blk_ids.push_back(FountainEncoder::repair_packet_id(K, rep_indices[j]));
                blk_ptrs.push_back(rep_ptrs[j]);
                blk_lens.push_back(rep_lens[j]);
            }

            std::vector<uint8_t> out_storage(static_cast<size_t>(K) * S);
            std::vector<uint8_t*> out_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                out_ptrs[i] = out_storage.data() + static_cast<size_t>(i) * S;
            }
            std::vector<uint8_t> alias_storage(static_cast<size_t>(K) * S);
            std::vector<uint8_t*> alias_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                alias_ptrs[i] = alias_storage.data() + static_cast<size_t>(i) * S;
            }

            uint64_t ref_wire_hash = 0u;
            bool has_ref = false;

            for (const AsymRun& ar : asym_runs) {
                if (!isa_supported(ar.enc_isa) || !isa_supported(ar.dec_isa)) continue;
                // Keep 4096 x 32KB fast on Scalar by skipping Scalar-only for the huge S=32KB block
                // while still exercising cross-ISA (max_isa <-> Scalar) on K=257/1024 and all SIMD ISAs on 4096x32KB.
                if (ac.S >= 32768u && (ar.enc_isa == IsaLevel::Scalar || ar.dec_isa == IsaLevel::Scalar)) {
                    continue;
                }

                // 1. Encode under (ar.enc_isa, ar.enc_threads).
                {
                    ScopedIsaOverride enc_guard(ar.enc_isa);
                    REQUIRE(enc_guard.applied());
                    const size_t need_enc = FountainEncoder::required_workspace_bytes(K, S);
                    const size_t need_scr = FountainEncoder::required_emit_set_scratch_bytes(
                        K, S, e0, ar.enc_threads);
                    enc_ws.reset();
                    scr_ws.reset();
                    REQUIRE(enc_ws.reserve(need_enc));
                    REQUIRE(scr_ws.reserve(need_scr));
                    const uint64_t e_ha0 = enc_ws.heap_allocations();
                    const uint64_t s_ha0 = scr_ws.heap_allocations();

                    FountainEncoder enc;
                    REQUIRE(enc.reset(K, S, enc_ws) == Status::Ok);
                    REQUIRE(enc.encode_block(src_ptrs.data(), ar.enc_pfor) == Status::Ok);
                    scr_ws.reset();
                    REQUIRE(enc.emit_repair_set(rep_indices.data(), e0, rep_ptrs.data(), scr_ws, ar.enc_pfor) == Status::Ok);
                    REQUIRE(enc_ws.heap_allocations() == e_ha0);
                    REQUIRE(scr_ws.heap_allocations() == s_ha0);
                }

                uint64_t wire_hash = 0xCBF29CE484222325ull;
                for (uint32_t j = 0u; j < e0; ++j) {
                    wire_hash = fnv1a_hash(rep_ptrs[j], rep_lens[j], wire_hash);
                }
                if (!has_ref) {
                    ref_wire_hash = wire_hash;
                    has_ref = true;
                } else {
                    REQUIRE(wire_hash == ref_wire_hash);
                }

                // 2. Decode under (ar.dec_isa, ar.dec_threads) across ALL 3 decode APIs:
                //    (a) add_packet() + decode()
                //    (b) decode_block() into separate poisoned buffers
                //    (c) decode_block() with in-place aliased surviving source pointers!
                {
                    ScopedIsaOverride dec_guard(ar.dec_isa);
                    REQUIRE(dec_guard.applied());
                    const size_t need_dec = FountainDecoder::required_workspace_bytes(K, S, {}, ar.dec_threads);
                    dec_ws.reset();
                    REQUIRE(dec_ws.reserve(need_dec));
                    const uint64_t d_ha0 = dec_ws.heap_allocations();

                    // (a) Streaming add_packet() + decode()
                    FountainDecoder dec;
                    REQUIRE(dec.reset(K, S, dec_ws) == Status::Ok);
                    for (uint32_t i = 0u; i < K; ++i) {
                        REQUIRE(dec.add_packet(blk_ids[i], blk_ptrs[i], blk_lens[i]) == Status::Ok);
                    }
                    std::memset(out_storage.data(), 0x5Au, out_storage.size());
                    REQUIRE(dec.decode(out_ptrs.data(), ar.dec_pfor) == Status::Ok);
                    REQUIRE(std::memcmp(out_storage.data(), src_storage.data(), src_storage.size()) == 0);

                    // (b) One-shot decode_block() into separate poisoned output buffers
                    dec_ws.reset();
                    std::memset(out_storage.data(), 0xA5u, out_storage.size());
                    REQUIRE(dec.decode_block(K, S, blk_ids.data(), blk_ptrs.data(), blk_lens.data(),
                                             K, out_ptrs.data(), dec_ws, ar.dec_pfor) == Status::Ok);
                    REQUIRE(std::memcmp(out_storage.data(), src_storage.data(), src_storage.size()) == 0);

                    // (c) One-shot decode_block() with in-place aliased surviving source packets!
                    std::memset(alias_storage.data(), 0xCCu, alias_storage.size());
                    std::vector<const uint8_t*> alias_in_ptrs = blk_ptrs;
                    for (uint32_t i = 0u; i < K; ++i) {
                        if (blk_ids[i] < K) {
                            const uint32_t m = blk_ids[i];
                            std::memcpy(alias_ptrs[m], src_ptrs[m], S);
                            alias_in_ptrs[i] = alias_ptrs[m];  // out_src_ptrs[m] == packet_ptrs[i]!
                        }
                    }
                    dec_ws.reset();
                    REQUIRE(dec.decode_block(K, S, blk_ids.data(), alias_in_ptrs.data(), blk_lens.data(),
                                             K, alias_ptrs.data(), dec_ws, ar.dec_pfor) == Status::Ok);
                    REQUIRE(std::memcmp(alias_storage.data(), src_storage.data(), src_storage.size()) == 0);

                    REQUIRE(dec_ws.heap_allocations() == d_ha0);
                }
            }
            REQUIRE(has_ref);
        }
    }
    std::printf("[PASS] Mode 1 asymmetric T_enc!=T_dec (1/3/7/13/16/32/64T) & cross-ISA + aliased decode_block parity\n");
}

#ifdef CHEETAH_RATELESS_VERIFY_MODE2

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

#endif  // CHEETAH_RATELESS_VERIFY_MODE2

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

    test_mode1_differential_matrix(pool8, pool32, pool64);
#ifdef CHEETAH_RATELESS_VERIFY_MODE2
    test_mode2_differential_fuzz(pool8, pool32, pool64);
#endif

    std::printf("ALL DIFFERENTIAL ISA & MULTI-CORE FUZZ TESTS PASSED (%llu assertions across %zu ISAs).\n",
                static_cast<unsigned long long>(g_checks.load()),
                isas.size());
    return 0;
}
