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
