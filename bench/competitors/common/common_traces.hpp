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
};

// Canonical benchmark seeds (frozen for reproducibility with serval)
static constexpr uint64_t kSeedPayloadBase  = 0x53455256414C5041ULL; // "SERVALPA"
static constexpr uint64_t kSeedMode2Base    = 0x53455256414C4D32ULL; // "SERVALM2"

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

} // namespace serval_bench
