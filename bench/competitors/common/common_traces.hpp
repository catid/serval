#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace serval_bench {

// ============================================================================
// Deterministic Cross-Platform PRNG (SplitMix64 + Xoshiro256**)
// Zero dependency on std::mt19937 or std::uniform_* implementation details.
// ============================================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

struct Xoshiro256ss {
    uint64_t s[4];

    explicit Xoshiro256ss(uint64_t seed) {
        SplitMix64 sm(seed);
        s[0] = sm.next();
        s[1] = sm.next();
        s[2] = sm.next();
        s[3] = sm.next();
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next() {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // Uniform double in [0, 1) with 53-bit precision
    inline double next_unit() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Uniform integer in [0, bound)
    inline uint64_t next_bounded(uint64_t bound) {
        if (bound <= 1) return 0;
        uint64_t threshold = (-bound) % bound;
        for (;;) {
            uint64_t r = next();
            if (r >= threshold) return r % bound;
        }
    }
};

// Canonical benchmark seeds (frozen for reproducibility with serval)
static constexpr uint64_t kSeedPayloadBase  = 0x53455256414C5041ULL; // "SERVALPA"
static constexpr uint64_t kSeedMode1Base    = 0x53455256414C4D31ULL; // "SERVALM1"
static constexpr uint64_t kSeedMonteCarlo   = 0x53455256414C4D43ULL; // "SERVALMC"
static constexpr uint64_t kSeedMode2Base    = 0x53455256414C4D32ULL; // "SERVALM2"
static constexpr uint64_t kSeedFixedBase    = 0x53455256414C4658ULL; // "SERVALFX"

inline uint64_t mix_seed(uint64_t a, uint64_t b, uint64_t c = 0, uint64_t d = 0) {
    SplitMix64 sm(a ^ (b * 0x9e3779b97f4a7c15ULL));
    uint64_t h = sm.next() ^ (c * 0xbf58476d1ce4e5b9ULL);
    h = SplitMix64(h ^ (d * 0x94d049bb133111ebULL)).next();
    return h;
}

// Fill buffer with deterministic pseudo-random bytes for a given packet/block index
inline void fill_deterministic_bytes(uint8_t* dst, size_t bytes, uint64_t base_seed, uint64_t index) {
    Xoshiro256ss rng(mix_seed(base_seed, index, bytes));
    size_t i = 0;
    while (i + 8 <= bytes) {
        uint64_t v = rng.next();
        std::memcpy(dst + i, &v, 8);
        i += 8;
    }
    if (i < bytes) {
        uint64_t v = rng.next();
        std::memcpy(dst + i, &v, bytes - i);
    }
}

// ============================================================================
// Mode 1 (Block Fountain) Deterministic Loss Trace
// ============================================================================
struct Mode1Trace {
    uint32_t K = 0;
    double loss_rate = 0.0;
    uint32_t horizon_start_id = 0;
    uint32_t systematic_received = 0;
    uint32_t systematic_erased = 0;
    // Ordered list of arriving packet IDs (length = K + extra_packets)
    // Systematic packets have ID in [0, K), repair packets have ID >= K.
    std::vector<uint32_t> received_ids;
};

// Generates a deterministic Bernoulli(1 - loss_rate) stream of arriving packet IDs.
// When horizon_start_id == 0:
//   Scans packet IDs 0, 1, 2, ... keeping each with probability (1 - loss_rate)
//   until `K + extra_packets` packets are collected.
//   To avoid pathological 0-loss / 100%-systematic degenerate traces at small K & 5% loss,
//   if loss_rate > 0 and K >= 2 and systematic_erased == 0, forces at least 1 erasure
//   deterministically (index determined by RNG) so decode work is always exercised.
// When horizon_start_id > 0:
//   Tests horizon-free operation beyond packet ID `horizon_start_id` (e.g., 1,000,000):
//   all systematic packets are dropped, and repair packets are sampled starting at
//   `horizon_start_id` with 50% drop rate until `K + extra_packets` IDs are collected.
inline Mode1Trace generate_mode1_trace(
    uint32_t K,
    double loss_rate,
    uint32_t extra_packets,
    uint32_t horizon_start_id = 0,
    uint64_t salt = 0)
{
    Mode1Trace trace;
    trace.K = K;
    trace.loss_rate = loss_rate;
    trace.horizon_start_id = horizon_start_id;
    const uint32_t target = K + extra_packets;
    trace.received_ids.reserve(target);

    const uint64_t loss_bits = static_cast<uint64_t>(std::llround(loss_rate * 10000.0));
    Xoshiro256ss rng(mix_seed(kSeedMode1Base, K, loss_bits, (static_cast<uint64_t>(horizon_start_id) << 16) ^ salt));

    if (horizon_start_id > 0) {
        uint32_t id = std::max<uint32_t>(horizon_start_id, K);
        while (trace.received_ids.size() < target) {
            if (rng.next_unit() >= 0.5) {
                trace.received_ids.push_back(id);
            }
            ++id;
        }
        trace.systematic_received = 0;
        trace.systematic_erased = K;
        return trace;
    }

    uint32_t id = 0;
    while (trace.received_ids.size() < target) {
        bool survived = (rng.next_unit() >= loss_rate);
        if (survived) {
            trace.received_ids.push_back(id);
            if (id < K) {
                ++trace.systematic_received;
            }
        }
        ++id;
        // Safety cap against extreme RNG streaks (cannot happen for loss_rate <= 0.999)
        if (id == UINT32_MAX) break;
    }

    // Ensure at least 1 systematic erasure when loss_rate > 0 so decoder must actually solve
    if (loss_rate > 0.0 && trace.systematic_received == K && K >= 2) {
        uint32_t drop_pos = static_cast<uint32_t>(rng.next_bounded(K));
        trace.received_ids.erase(trace.received_ids.begin() + drop_pos);
        --trace.systematic_received;
        while (trace.received_ids.size() < target) {
            if (rng.next_unit() >= loss_rate) {
                trace.received_ids.push_back(id);
            }
            ++id;
        }
    }

    trace.systematic_erased = K - trace.systematic_received;
    return trace;
}

// Deterministic Monte Carlo trial packet sequence (for 10,000-trial exact-K / K+1 / K+2 audit).
// Produces `K + max_overhead` distinct arriving packet IDs at given `loss_rate` (default 50%).
inline std::vector<uint32_t> generate_mode1_mc_trial(
    uint32_t K,
    double loss_rate,
    uint32_t max_overhead,
    uint64_t trial_idx)
{
    std::vector<uint32_t> ids;
    const uint32_t target = K + max_overhead;
    ids.reserve(target);
    const uint64_t loss_bits = static_cast<uint64_t>(std::llround(loss_rate * 10000.0));
    Xoshiro256ss rng(mix_seed(kSeedMonteCarlo, K, loss_bits, trial_idx));

    uint32_t id = 0;
    uint32_t sys_kept = 0;
    while (ids.size() < target) {
        if (rng.next_unit() >= loss_rate) {
            ids.push_back(id);
            if (id < K) ++sys_kept;
        }
        ++id;
    }
    // Guarantee non-trivial decoding (at least 1 systematic loss)
    if (loss_rate > 0.0 && sys_kept == K && K >= 2) {
        uint32_t drop_pos = static_cast<uint32_t>(rng.next_bounded(K));
        ids.erase(ids.begin() + drop_pos);
        while (ids.size() < target) {
            if (rng.next_unit() >= loss_rate) {
                ids.push_back(id);
            }
            ++id;
        }
    }
    return ids;
}

// ============================================================================
// Mode 2 (Causal Sliding-Window Streaming) Deterministic Trace
// ============================================================================
enum class Mode2LossKind {
    Uniform = 0,
    Burst   = 1,
};

struct Mode2Event {
    bool is_repair = false;     // false => source packet seq; true => repair packet repair_idx
    uint32_t seq = 0;           // source sequence number OR repair sequence number
    bool dropped = false;       // true => lost in channel (not delivered to decoder)
    uint32_t window_end_seq = 0;// latest source seq added before this repair (for repair events)
};

struct Mode2Trace {
    uint32_t W = 0;
    double repair_rate = 0.0;   // 0.10 or 0.25
    Mode2LossKind loss_kind = Mode2LossKind::Uniform;
    uint32_t loss_param = 0;    // uniform: drop_pct (e.g., 5 or 15); burst: burst_len E (32/256/1024)
    uint32_t num_source_pkts = 0;
    uint32_t num_repair_pkts = 0;
    uint32_t dropped_source_pkts = 0;
    uint32_t burst_start_seq = 0;
    uint32_t burst_end_seq = 0; // exclusive
    std::vector<Mode2Event> events;
    std::vector<uint8_t> source_dropped; // 1 if source seq i was dropped
};

// Generates a deterministic causal sliding-window event stream.
// - Periodic repair cadence: emits 1 repair every `round(1/repair_rate)` source packets
//   (10% => 1 per 10 source packets, 25% => 1 per 4 source packets).
// - Uniform pattern: drops source packets independently at `uniform_drop_rate`
//   (default: 5% for 10% repair rate, 15% for 25% repair rate), keeping repairs intact
//   and ensuring tail flush repairs after the last source packet so all losses are recoverable.
// - Burst pattern: after warming up the window (`warmup = W` source packets), drops a
//   contiguous burst of `E` source packets `[burst_start, burst_start + E)` AND drops
//   repairs during the burst interval (modeling a real link blackout of E packets!).
//   Then resumes normal transmission for at least `tail_pkts` so repairs recover the burst.
//   If `E > floor(W * r / (1 + r))` (steady-state window capacity exceeded for a single burst),
//   the caller checks feasibility; for open-loop burst-solver microbenchmarking we also allow
//   `extra_tail_repairs` while keeping window <= W.
inline Mode2Trace generate_mode2_trace(
    uint32_t W,
    double repair_rate,
    Mode2LossKind kind,
    uint32_t loss_param,
    uint32_t num_source_pkts,
    uint64_t salt = 0)
{
    Mode2Trace tr;
    tr.W = W;
    tr.repair_rate = repair_rate;
    tr.loss_kind = kind;
    tr.loss_param = loss_param;
    tr.num_source_pkts = num_source_pkts;
    tr.source_dropped.assign(num_source_pkts, 0);

    const uint32_t cadence = (repair_rate >= 0.20) ? 4u : 10u; // 25% => 1/4, 10% => 1/10
    const uint64_t rate_bits = static_cast<uint64_t>(std::llround(repair_rate * 1000.0));
    Xoshiro256ss rng(mix_seed(kSeedMode2Base, W, (rate_bits << 32) | loss_param,
                              (static_cast<uint64_t>(kind) << 16) ^ salt));

    if (kind == Mode2LossKind::Uniform) {
        const double drop_prob = static_cast<double>(loss_param) / 100.0;
        // Guard the final `cadence * 2` source packets from drops so trailing repairs can finish cleanly
        const uint32_t safe_end = (num_source_pkts > cadence * 4) ? (num_source_pkts - cadence * 4) : num_source_pkts;
        for (uint32_t s = 0; s < num_source_pkts; ++s) {
            bool drop = (s < safe_end) && (rng.next_unit() < drop_prob);
            tr.source_dropped[s] = drop ? 1 : 0;
            if (drop) ++tr.dropped_source_pkts;
        }
        // Ensure at least 1 drop for non-trivial verification
        if (tr.dropped_source_pkts == 0 && safe_end > 4) {
            uint32_t s = std::min(W / 2, safe_end - 1);
            tr.source_dropped[s] = 1;
            tr.dropped_source_pkts = 1;
        }
    } else {
        // Burst of E consecutive source packets starting right after window warmup (seq = W)
        const uint32_t E = loss_param;
        tr.burst_start_seq = std::min(W, num_source_pkts > E ? (num_source_pkts - E) / 2 : 0u);
        tr.burst_end_seq = std::min(num_source_pkts, tr.burst_start_seq + E);
        for (uint32_t s = tr.burst_start_seq; s < tr.burst_end_seq; ++s) {
            tr.source_dropped[s] = 1;
            ++tr.dropped_source_pkts;
        }
    }

    tr.events.reserve(num_source_pkts + (num_source_pkts / cadence) + 16);
    uint32_t repair_seq = 0;
    for (uint32_t s = 0; s < num_source_pkts; ++s) {
        Mode2Event src_ev;
        src_ev.is_repair = false;
        src_ev.seq = s;
        src_ev.dropped = (tr.source_dropped[s] != 0);
        src_ev.window_end_seq = s;
        tr.events.push_back(src_ev);

        if (((s + 1) % cadence) == 0) {
            Mode2Event rep_ev;
            rep_ev.is_repair = true;
            rep_ev.seq = repair_seq++;
            // During a burst blackout, repairs emitted inside the burst interval are also lost!
            rep_ev.dropped = (kind == Mode2LossKind::Burst) &&
                             (s >= tr.burst_start_seq && s < tr.burst_end_seq);
            rep_ev.window_end_seq = s;
            tr.events.push_back(rep_ev);
        }
    }
    tr.num_repair_pkts = repair_seq;
    return tr;
}

// ============================================================================
// Shared Mode 1 Streaming-File & Scattered-Random Trace Generators (B7)
//   Single source of truth used by serval, wirehair, and raptorq so 20% burst
//   erasure counts, late-join coordinates, and scattered random repair IDs
//   match bit-for-bit across all codecs.
// ============================================================================

inline Mode1Trace generate_mode1_burst_trace(uint32_t K, double burst_frac, uint32_t extra_packets = 0) {
    Mode1Trace tr;
    tr.K = K;
    tr.loss_rate = (burst_frac < 0.0) ? 0.0 : ((burst_frac > 1.0) ? 1.0 : burst_frac);
    tr.horizon_start_id = 0;
    uint32_t burst_len = 0u;
    if (K > 0u && tr.loss_rate > 0.0) {
        const double raw = std::ceil(static_cast<double>(K) * tr.loss_rate);
        burst_len = (raw >= static_cast<double>(K))
                        ? K
                        : std::max<uint32_t>(1u, static_cast<uint32_t>(raw));
    }
    const uint32_t max_start = K - burst_len;
    const uint32_t burst_start = std::min<uint32_t>(K / 4u, max_start);
    const uint32_t burst_end = burst_start + burst_len;

    tr.systematic_received = K - burst_len;
    tr.systematic_erased = burst_len;
    const uint64_t target64 = static_cast<uint64_t>(K) + static_cast<uint64_t>(extra_packets);
    tr.received_ids.reserve(static_cast<size_t>(target64));
    for (uint32_t id = 0; id < K; ++id) {
        if (id < burst_start || id >= burst_end) {
            tr.received_ids.push_back(id);
        }
    }
    uint64_t repair_id = K;
    while (tr.received_ids.size() < target64 && repair_id <= uint64_t{0xFFFFFFFFu}) {
        tr.received_ids.push_back(static_cast<uint32_t>(repair_id++));
    }
    return tr;
}

inline Mode1Trace generate_mode1_late_join_trace(uint32_t K, uint32_t start_id, uint32_t extra_packets = 0) {
    Mode1Trace tr;
    tr.K = K;
    tr.loss_rate = 1.0;
    tr.horizon_start_id = start_id;
    tr.systematic_received = 0u;
    tr.systematic_erased = K;
    const uint64_t target64 = static_cast<uint64_t>(K) + static_cast<uint64_t>(extra_packets);
    const uint64_t first_id = std::max<uint64_t>(K, start_id);
    if (first_id > uint64_t{0xFFFFFFFFu}) return tr;
    const uint64_t avail = (uint64_t{0xFFFFFFFFu} - first_id) + 1ULL;
    const uint64_t emit_n = std::min<uint64_t>(target64, avail);
    tr.received_ids.reserve(static_cast<size_t>(emit_n));
    for (uint64_t i = 0; i < emit_n; ++i) {
        tr.received_ids.push_back(static_cast<uint32_t>(first_id + i));
    }
    return tr;
}

// Deterministic scattered non-contiguous repair packet IDs strictly in [lo, lo + eff_span),
// where lo = max(K, start_id) and eff_span = min(span, 2^32 - lo).
// Guarantees:
//   - Strictly pairwise-distinct IDs in [lo, lo + eff_span) (never overflows or escapes span).
//   - When eff_span >= 2 * count, EVERY pair of output IDs differs by >= 2 (zero adjacent IDs).
inline std::vector<uint32_t> generate_mode1_random_repair_ids(
    uint32_t K,
    uint32_t start_id,
    uint32_t count,
    uint32_t span = 65536u,
    uint64_t salt = 0u)
{
    std::vector<uint32_t> out;
    if (count == 0u || span == 0u) return out;
    const uint64_t base = std::max<uint64_t>(K, start_id);
    if (base > uint64_t{0xFFFFFFFFu}) return out;
    const uint64_t max_span = (uint64_t{0x100000000ULL}) - base;
    const uint64_t eff_span = std::min<uint64_t>(span, max_span);
    const uint64_t eff_count = std::min<uint64_t>(count, eff_span);
    if (eff_count == 0u) return out;

    Xoshiro256ss rng(mix_seed(kSeedMode1Base, K, base,
                              (static_cast<uint64_t>(eff_count) << 16) ^ salt ^ 0x52414E44ULL));
    out.reserve(static_cast<size_t>(eff_count));

    if (eff_span >= eff_count * 2ULL) {
        // Disjoint buckets of width b >= 2; restrict each draw to [0, b - 2] so every pair
        // across distinct buckets satisfies |x_a - x_b| >= 2 (zero adjacent/consecutive IDs!).
        const uint64_t bucket = eff_span / eff_count;
        const uint64_t usable = bucket - 1ULL; // >= 1
        std::vector<uint32_t> order(static_cast<size_t>(eff_count));
        for (uint64_t i = 0; i < eff_count; ++i) order[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        for (uint64_t i = eff_count; i > 1ULL; --i) {
            const uint64_t j = rng.next_bounded(i);
            std::swap(order[static_cast<size_t>(i - 1ULL)], order[static_cast<size_t>(j)]);
        }
        for (uint64_t i = 0; i < eff_count; ++i) {
            const uint64_t bi = order[static_cast<size_t>(i)];
            const uint64_t off = (usable > 1ULL) ? rng.next_bounded(usable) : 0ULL;
            out.push_back(static_cast<uint32_t>(base + bi * bucket + off));
        }
    } else {
        // Dense case (eff_span < 2 * eff_count): exact Fisher-Yates draw strictly in [base, base + eff_span).
        std::vector<uint32_t> pool(static_cast<size_t>(eff_span));
        for (uint64_t i = 0; i < eff_span; ++i) {
            pool[static_cast<size_t>(i)] = static_cast<uint32_t>(base + i);
        }
        for (uint64_t i = 0; i < eff_count; ++i) {
            const uint64_t j = i + rng.next_bounded(eff_span - i);
            std::swap(pool[static_cast<size_t>(i)], pool[static_cast<size_t>(j)]);
            out.push_back(pool[static_cast<size_t>(i)]);
        }
    }
    return out;
}

// Unified tier-aligned scattered random repair coordinate generator shared across
// Serval, Wirehair, and RaptorQ (B7 / P1-4).
// Guarantees:
//   - All returned IDs are 100% pairwise distinct and strictly inside the target tier/epoch
//     window [win_lo, warm_coord) (Tier 1 [64, 240) for K<=64 & start_id<256; Tier 2
//     [max(T,256), 65280); Tier 3 [epoch_lo, epoch_lo + 65280)).
//   - Every ID satisfies (id & 15) != 0 and every consecutive pair (including wraparound)
//     lies in distinct T-blocks (and distinct 64-row blocks & 16-row sub-cosets in Tier 1).
inline std::vector<uint32_t> generate_mode1_tier_random_repair_ids(
    uint32_t K,
    uint32_t target_coord,
    uint32_t count,
    uint64_t salt = 0u)
{
    std::vector<uint32_t> out;
    if (count == 0u || K == 0u || K > (1u << 31u)) return out;

    uint64_t T64 = 1ULL;
    uint32_t log_t = 0u;
    while (T64 < static_cast<uint64_t>(K)) {
        T64 <<= 1ULL;
        ++log_t;
    }
    const uint32_t T = static_cast<uint32_t>(T64);

    const bool is_tier1 = (K <= 64u && target_coord < 256u);
    const bool is_tier3 = (!is_tier1 && target_coord >= 65536u);
    Xoshiro256ss rng(mix_seed(kSeedMode1Base, K, target_coord, salt ^ 0x52414E44u));

    if (is_tier1) {
        // Tier 1 [64, 240): 3 disjoint 64-row blocks (subs 0..3, 4..7, 8..10) x 15 non-zero
        // offsets => 60 + 60 + 45 = 165 strictly distinct IDs. Round-robin across the 3 shuffled
        // block pools guarantees 100% distinctness (64/64) and consecutive block separation.
        static constexpr uint32_t kLo[3] = {0u, 4u, 8u};
        static constexpr uint32_t kCnt[3] = {4u, 4u, 3u};
        std::vector<uint32_t> pools[3];
        for (uint32_t b = 0u; b < 3u; ++b) {
            pools[b].reserve(kCnt[b] * 15u);
            for (uint32_t s = 0u; s < kCnt[b]; ++s) {
                const uint32_t sub = kLo[b] + s;
                for (uint32_t off15 = 1u; off15 <= 15u; ++off15) {
                    pools[b].push_back(64u + (sub << 4u) + off15);
                }
            }
            for (size_t i = pools[b].size(); i > 1u; --i) {
                const size_t j = static_cast<size_t>(rng.next_bounded(i));
                std::swap(pools[b][i - 1u], pools[b][j]);
            }
        }
        uint32_t blk_order[3] = {0u, 1u, 2u};
        for (uint32_t i = 3u; i > 1u; --i) {
            const uint32_t j = static_cast<uint32_t>(rng.next_bounded(i));
            std::swap(blk_order[i - 1u], blk_order[j]);
        }
        size_t cursor[3] = {0u, 0u, 0u};
        const uint32_t eff_count = std::min<uint32_t>(count, 165u);
        out.reserve(eff_count);
        for (uint32_t r = 0u; out.size() < eff_count; ++r) {
            const uint32_t b = blk_order[r % 3u];
            if (cursor[b] < pools[b].size()) {
                out.push_back(pools[b][cursor[b]++]);
            }
        }
        if (out.size() >= 3u && ((out.back() >> 6u) == (out.front() >> 6u))) {
            std::swap(out[out.size() - 2u], out[out.size() - 1u]);
        }
        return out;
    }

    const uint32_t win_lo = is_tier3 ? ((target_coord >> 16u) << 16u) : std::max<uint32_t>(T, 256u);
    const uint32_t win_hi = is_tier3 ? (win_lo + 65536u) : 65536u;
    const uint32_t warm_coord = win_hi - 256u;
    if (win_lo >= warm_coord) return out;

    const uint32_t blk_shift = (log_t > 8u) ? log_t : 8u;
    const uint32_t stride_blk = 1u << blk_shift;
    const uint32_t num_blks = (warm_coord - win_lo + stride_blk - 1u) >> blk_shift;
    std::vector<std::vector<uint32_t>> buckets(num_blks);
    uint32_t total_leaves = 0u;
    for (uint32_t leaf_base = win_lo; leaf_base < warm_coord; leaf_base += 256u) {
        const uint32_t bi = (leaf_base - win_lo) / stride_blk;
        buckets[bi].push_back(leaf_base);
        ++total_leaves;
    }
    std::vector<uint32_t> blk_order(num_blks);
    for (uint32_t bi = 0u; bi < num_blks; ++bi) {
        blk_order[bi] = bi;
        auto& vec = buckets[bi];
        for (size_t i = vec.size(); i > 1u; --i) {
            const size_t k = static_cast<size_t>(rng.next_bounded(i));
            std::swap(vec[i - 1u], vec[k]);
        }
    }
    for (size_t i = blk_order.size(); i > 1u; --i) {
        const size_t k = static_cast<size_t>(rng.next_bounded(i));
        std::swap(blk_order[i - 1u], blk_order[k]);
    }

    const uint32_t eff_count = std::min<uint32_t>(count, total_leaves);
    out.reserve(eff_count);
    std::vector<size_t> cursor(num_blks, 0u);
    size_t round_idx = 0u;
    while (out.size() < eff_count) {
        const uint32_t bi = blk_order[round_idx % num_blks];
        ++round_idx;
        if (cursor[bi] >= buckets[bi].size()) continue;
        const uint32_t leaf_base = buckets[bi][cursor[bi]++];
        const uint32_t sub = static_cast<uint32_t>(rng.next() & 15u);
        const uint32_t off15 = 1u + static_cast<uint32_t>(rng.next_bounded(15u));
        out.push_back(leaf_base + (sub << 4u) + off15);
    }
    if (num_blks >= 3u && out.size() >= 3u && ((out.back() >> log_t) == (out.front() >> log_t))) {
        std::swap(out[out.size() - 2u], out[out.size() - 1u]);
    }
    return out;
}

// ============================================================================
// Shared Mode 2 Progressive Causal Recovery Traces (B5 / Gap 3)
//   Both the single-hole (E=1) cold-singleton trace AND the staggered 3-burst
//   mid-stream trace are shared verbatim across serval, siamese, and ccat.
// ============================================================================

struct Mode2SingleHoleTrace {
    Mode2Trace trace;
    uint32_t target_seq = 0u;
    uint32_t trigger_repair_seq = 0u;
};

// Warm steady-state window [0..W+3], drop single packet `target_seq = W + 4`,
// deliver one trailing source packet `W + 5`, then emit repair 0 (plus backup
// repair 1 in case GF(256) RLC hits its 1/256 zero coefficient).
inline Mode2SingleHoleTrace generate_mode2_single_hole_trace(uint32_t W) {
    Mode2SingleHoleTrace sh;
    Mode2Trace& tr = sh.trace;
    tr.W = W;
    tr.repair_rate = 0.25;
    tr.loss_kind = Mode2LossKind::Burst;
    tr.loss_param = 1u;

    sh.target_seq = W + 4u;
    sh.trigger_repair_seq = 0u;
    tr.num_source_pkts = W + 6u;
    tr.burst_start_seq = sh.target_seq;
    tr.burst_end_seq = sh.target_seq + 1u;
    tr.dropped_source_pkts = 1u;
    tr.source_dropped.assign(tr.num_source_pkts, 0u);
    tr.source_dropped[sh.target_seq] = 1u;

    tr.events.reserve(tr.num_source_pkts + 2u);
    for (uint32_t s = 0u; s < tr.num_source_pkts; ++s) {
        Mode2Event ev;
        ev.is_repair = false;
        ev.seq = s;
        ev.dropped = (s == sh.target_seq);
        ev.window_end_seq = s;
        tr.events.push_back(ev);
    }
    for (uint32_t r = 0u; r < 2u; ++r) {
        Mode2Event rep;
        rep.is_repair = true;
        rep.seq = r;
        rep.dropped = false;
        rep.window_end_seq = tr.num_source_pkts - 1u;
        tr.events.push_back(rep);
    }
    tr.num_repair_pkts = 2u;
    return sh;
}

struct Mode2ThreeBurstTrace {
    Mode2Trace trace;
    uint32_t burst_e = 0u;
    uint32_t burst_starts[3] = {0u, 0u, 0u};
};

// Staggered 3-burst progressive trace (all 3 bursts strictly inside sliding window W,
// spaced apart so each burst recovers causally while the window slides).
inline Mode2ThreeBurstTrace generate_mode2_three_burst_trace(uint32_t W, double repair_rate) {
    Mode2ThreeBurstTrace tb;
    Mode2Trace& tr = tb.trace;
    const uint32_t cad = (repair_rate >= 0.20) ? 4u : 10u;
    const uint32_t steady_cap =
        static_cast<uint32_t>(std::floor((static_cast<double>(W) * repair_rate) / (1.0 + repair_rate)));
    const uint32_t e_each = std::min<uint32_t>(
        std::min<uint32_t>(16u, std::max<uint32_t>(4u, W / 16u)),
        std::max<uint32_t>(1u, steady_cap));

    tb.burst_e = e_each;
    const uint32_t gap = std::max<uint32_t>(W / 2u, e_each * cad + 32u);
    tb.burst_starts[0] = W;
    tb.burst_starts[1] = tb.burst_starts[0] + gap;
    tb.burst_starts[2] = tb.burst_starts[1] + gap;

    tr.W = W;
    tr.repair_rate = repair_rate;
    tr.loss_kind = Mode2LossKind::Burst;
    tr.loss_param = e_each;
    tr.num_source_pkts = tb.burst_starts[2] + e_each + std::max<uint32_t>(e_each * cad + 32u, W / 2u);
    tr.source_dropped.assign(tr.num_source_pkts, 0u);
    for (int b = 0; b < 3; ++b) {
        for (uint32_t s = tb.burst_starts[b]; s < tb.burst_starts[b] + e_each; ++s) {
            tr.source_dropped[s] = 1u;
            ++tr.dropped_source_pkts;
        }
    }
    tr.burst_start_seq = tb.burst_starts[0];
    tr.burst_end_seq = tb.burst_starts[0] + e_each;

    tr.events.reserve(tr.num_source_pkts + (tr.num_source_pkts / cad) + 16u);
    uint32_t rseq = 0u;
    for (uint32_t s = 0u; s < tr.num_source_pkts; ++s) {
        const bool dr = (tr.source_dropped[s] != 0u);
        Mode2Event sev;
        sev.is_repair = false;
        sev.seq = s;
        sev.dropped = dr;
        sev.window_end_seq = s;
        tr.events.push_back(sev);
        if (((s + 1u) % cad) == 0u) {
            Mode2Event rev;
            rev.is_repair = true;
            rev.seq = rseq++;
            rev.dropped = dr;
            rev.window_end_seq = s;
            tr.events.push_back(rev);
        }
    }
    tr.num_repair_pkts = rseq;
    return tb;
}

// Deterministic 64-bit FNV-1a fingerprints for trace parity auditing
inline uint64_t mode1_trace_fingerprint(const std::vector<uint32_t>& ids) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t id : ids) {
        h ^= static_cast<uint64_t>(id);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t mode2_trace_fingerprint(const Mode2Trace& tr) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(tr.W);
    mix(tr.num_source_pkts);
    mix(tr.num_repair_pkts);
    mix(tr.dropped_source_pkts);
    for (const auto& ev : tr.events) {
        mix((static_cast<uint64_t>(ev.seq) << 2) | (ev.is_repair ? 2ULL : 0ULL) | (ev.dropped ? 1ULL : 0ULL));
    }
    return h;
}

// ============================================================================
// Fixed-Rate MDS Deterministic Erasure Trace
// ============================================================================
struct FixedRateTrace {
    uint32_t K = 0;
    uint32_t R = 0;
    uint32_t erased_originals = 0;
    std::vector<uint8_t> original_present; // size K (1=present, 0=erased)
    std::vector<uint8_t> recovery_present; // size R (1=present, 0=erased)
    std::vector<uint32_t> erased_indices;  // sorted ascending
};

// Deterministically erases `num_erasures` (<= R) original shards uniformly at random
// without replacement, keeping all R recovery shards present (worst-case MDS recovery
// when num_erasures == R).
inline FixedRateTrace generate_fixed_trace(uint32_t K, uint32_t R, uint32_t num_erasures, uint64_t salt = 0) {
    FixedRateTrace tr;
    tr.K = K;
    tr.R = R;
    const uint32_t actual_e = std::min(num_erasures, std::min(K, R));
    tr.erased_originals = actual_e;
    tr.original_present.assign(K, 1);
    tr.recovery_present.assign(R, 1);

    if (actual_e == K) {
        tr.original_present.assign(K, 0);
        tr.erased_indices.resize(K);
        for (uint32_t i = 0; i < K; ++i) tr.erased_indices[i] = i;
        return tr;
    }

    // Fisher-Yates partial shuffle for exact uniform subset of size actual_e
    std::vector<uint32_t> perm(K);
    for (uint32_t i = 0; i < K; ++i) perm[i] = i;
    Xoshiro256ss rng(mix_seed(kSeedFixedBase, K, R, (static_cast<uint64_t>(actual_e) << 16) ^ salt));
    for (uint32_t i = 0; i < actual_e; ++i) {
        uint32_t j = i + static_cast<uint32_t>(rng.next_bounded(K - i));
        std::swap(perm[i], perm[j]);
        tr.original_present[perm[i]] = 0;
    }
    tr.erased_indices.assign(perm.begin(), perm.begin() + actual_e);
    std::sort(tr.erased_indices.begin(), tr.erased_indices.end());
    return tr;
}

inline uint32_t fixed_rate_r_10pct(uint32_t K) {
    return std::max<uint32_t>(1u, static_cast<uint32_t>(std::llround(0.1 * static_cast<double>(K))));
}

} // namespace serval_bench
