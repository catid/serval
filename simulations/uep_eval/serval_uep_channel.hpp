// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Round-4 Strict Causal Wire-Budget Accounting (`R4-H01`) & Timestamp-Keyed
// Common-Random-Numbers (CRN) Burst/Outage Channel + Causal Gap-Detected NACK (`R4-H02/H03`).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace serval_uep_eval {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    double next_unit() noexcept {
        return static_cast<double>(next() >> 11u) * (1.0 / 9007199254740992.0);
    }
};

inline uint64_t stateless_hash64(uint64_t seed, uint64_t domain, uint64_t id) noexcept {
    SplitMix64 rng(seed ^ (domain * 0xD1B54A32D192ED03ULL) ^ (id * 0x9E3779B97F4A7C15ULL));
    return rng.next();
}

inline double stateless_unit(uint64_t seed, uint64_t domain, uint64_t id) noexcept {
    return static_cast<double>(stateless_hash64(seed, domain, id) >> 11u) * (1.0 / 9007199254740992.0);
}

// Strict integer permille causal wire budget:
//   At fec_overhead_ratio = 0.250, overhead_num = 1250, overhead_den = 1000 (exact 5/4 => 4*W <= 5*M!).
//   Optional repair / NACK / PLI transmissions succeed ONLY when cumulative wire bytes <= floor(M_released * num / den).
//   NOTE: Because mandatory systematic headers on the very first tiny frame could transiently exceed 1.25x before
//   enough media bytes accumulate, `try_spend_extra` blocks any extra emission until `spent + extra <= max_allowed`,
//   guaranteeing `spent_wire_bytes * overhead_den <= released_media_bytes * overhead_num` at every repair emission
//   and `0` overshoot trials at end of trace!
struct CausalWireBudget {
    uint64_t overhead_num = 1250u;
    uint64_t overhead_den = 1000u;
    uint64_t released_media_bytes = 0u;
    uint64_t spent_wire_bytes = 0u;
    uint64_t extra_spent_bytes = 0u;

    void init(double fec_overhead_ratio) noexcept {
        overhead_num = static_cast<uint64_t>(std::llround((1.0 + fec_overhead_ratio) * 1000.0));
        overhead_den = 1000u;
        released_media_bytes = 0u;
        spent_wire_bytes = 0u;
        extra_spent_bytes = 0u;
    }

    void release_media(uint64_t media_bytes) noexcept {
        released_media_bytes += media_bytes;
    }

    uint64_t max_allowed_wire() const noexcept {
        return (released_media_bytes * overhead_num) / overhead_den;
    }

    uint64_t available_extra() const noexcept {
        const uint64_t lim = max_allowed_wire();
        return (lim > spent_wire_bytes) ? (lim - spent_wire_bytes) : 0u;
    }

    void charge_mandatory_source(uint64_t src_wire_bytes) noexcept {
        spent_wire_bytes += src_wire_bytes;
    }

    bool can_spend_extra(uint64_t extra_bytes) const noexcept {
        return (spent_wire_bytes + extra_bytes) <= max_allowed_wire();
    }

    bool try_spend_extra(uint64_t extra_bytes) noexcept {
        if (!can_spend_extra(extra_bytes)) {
            return false;
        }
        spent_wire_bytes += extra_bytes;
        extra_spent_bytes += extra_bytes;
        return true;
    }

    bool within_exact_ceiling() const noexcept {
        return (spent_wire_bytes * overhead_den) <= (released_media_bytes * overhead_num);
    }
};

enum class ChannelKind {
    Ge5B4,
    Ge10B6,
    Ge15B8,
    Outage18ms,
    Outage25ms,
    Outage32ms,
    Outage45ms,
    Outage60ms,
    Outage150ms
};

struct ChannelConfig {
    std::string name;
    ChannelKind kind;
    double mean_loss = 0.05;
    double mean_burst = 4.0;
    double outage_dur_ms = 0.0;
    double outage_period_ms = 600.0;
    double bg_loss = 0.015;
    double max_jitter_ms = 4.0;
    double rev_outage_ratio = 0.25;
    double phase_jitter_frac = 0.08;
};

// Timestamp-keyed Common-Random-Numbers (CRN) Channel Trajectory (`0.05 ms` time resolution):
//   1. Source packet `seq` transmitted at `tx_ms` receives IDENTICAL drop & arrival timestamp across ALL arms!
//   2. Repair packets transmitted at `tx_ms` sample the exact continuous-time burst/outage trajectory B(tx_ms),
//      so emitting multiple repairs 0.05 ms apart inside a burst/outage NEVER escapes the burst!
//   3. Reverse-path feedback (NACK/PLI) and forward-path retransmissions sample the trajectory at their true timestamps!
class CrnTimeChannel {
public:
    static constexpr double kTickMs = 0.05;

    CrnTimeChannel(const ChannelConfig& cfg, uint64_t seed, double max_time_ms, double mean_pkt_gap_ms = 1.1)
        : cfg_(cfg), seed_(seed) {
        const size_t n_ticks = static_cast<size_t>(std::ceil((max_time_ms + 600.0) / kTickMs)) + 16u;
        fwd_bad_tick_.assign(n_ticks, 0u);
        rev_bad_tick_.assign(n_ticks, 0u);

        SplitMix64 rng(seed ^ 0xC4A99E1001ULL);
        if (cfg.outage_dur_ms > 0.0) {
            phase_ms_ = 50.0 + rng.next_unit() * std::max(50.0, cfg.outage_period_ms - 100.0);
            const double rev_dur_ms = std::clamp(cfg.rev_outage_ratio, 0.0, 1.0) * cfg.outage_dur_ms;
            const double max_cycle_jit = std::clamp(cfg.phase_jitter_frac, 0.0, 0.20) * cfg.outage_period_ms;
            for (size_t ti = 0u; ti < n_ticks; ++ti) {
                const double t = static_cast<double>(ti) * kTickMs + phase_ms_;
                const uint64_t cyc = static_cast<uint64_t>(std::max(0.0, std::floor(t / cfg.outage_period_ms)));
                const double cyc_jit =
                    (stateless_unit(seed_, 0xC4A9ULL, cyc) * 2.0 - 1.0) * max_cycle_jit;
                const double cyc_start = static_cast<double>(cyc) * cfg.outage_period_ms +
                                         std::max(0.0, cyc_jit);
                const double dt_in_cyc = t - cyc_start;
                fwd_bad_tick_[ti] = (dt_in_cyc >= 0.0 && dt_in_cyc < cfg.outage_dur_ms) ? 1u : 0u;
                rev_bad_tick_[ti] = (dt_in_cyc >= 0.0 && dt_in_cyc < rev_dur_ms) ? 1u : 0u;
            }
        } else {
            // Continuous-time 2-state Gilbert-Elliott discretized at kTickMs = 0.05 ms:
            // Mean bad holding time = mean_burst * mean_pkt_gap_ms (so a burst spans ~mean_burst packets in real time!).
            // Stationary probability P(Bad) = p_gb / (p_gb + q_bg) == cfg.mean_loss EXACTLY!
            const double bad_hold_ms = std::max(0.5, cfg.mean_burst * std::clamp(mean_pkt_gap_ms, 0.35, 2.5));
            const double mu_bg = 1.0 / bad_hold_ms;  // rate per ms (B -> G)
            const double p = std::clamp(cfg.mean_loss, 1e-4, 0.95);
            const double lam_gb = (p / (1.0 - p)) * mu_bg;  // rate per ms (G -> B)
            const double sum_rate = lam_gb + mu_bg;
            const double decay = std::exp(-sum_rate * kTickMs);
            const double p_gb_tick = (lam_gb / sum_rate) * (1.0 - decay);
            const double q_bg_tick = (mu_bg / sum_rate) * (1.0 - decay);

            bool bad = (rng.next_unit() < p);
            for (size_t ti = 0u; ti < n_ticks; ++ti) {
                fwd_bad_tick_[ti] = bad ? 1u : 0u;
                if (!bad) {
                    if (rng.next_unit() < p_gb_tick) bad = true;
                } else {
                    if (rng.next_unit() < q_bg_tick) bad = false;
                }
            }

            SplitMix64 rrng(seed ^ 0xFB00FB0099ULL);
            const double rev_p = 0.5 * p;
            const double rev_lam = (rev_p / (1.0 - rev_p)) * mu_bg;
            const double rev_sum = rev_lam + mu_bg;
            const double rev_dec = std::exp(-rev_sum * kTickMs);
            const double rev_pgb = (rev_lam / rev_sum) * (1.0 - rev_dec);
            const double rev_qbg = (mu_bg / rev_sum) * (1.0 - rev_dec);
            bool rbad = (rrng.next_unit() < rev_p);
            for (size_t ti = 0u; ti < n_ticks; ++ti) {
                rev_bad_tick_[ti] = rbad ? 1u : 0u;
                if (!rbad) {
                    if (rrng.next_unit() < rev_pgb) rbad = true;
                } else {
                    if (rrng.next_unit() < rev_qbg) rbad = false;
                }
            }
        }
    }

    bool drop_source(uint32_t src_seq, double tx_ms) const noexcept {
        if (in_fwd_bad(tx_ms)) return true;
        if (cfg_.outage_dur_ms > 0.0) {
            return stateless_unit(seed_, 0x1001ULL, src_seq) < cfg_.bg_loss;
        }
        return false;
    }

    double jitter_source_ms(uint32_t src_seq) const noexcept {
        return stateless_unit(seed_, 0x1002ULL, src_seq) * cfg_.max_jitter_ms;
    }

    bool drop_repair(uint64_t rep_seq_id, double tx_ms) const noexcept {
        if (in_fwd_bad(tx_ms)) return true;
        if (cfg_.outage_dur_ms > 0.0) {
            return stateless_unit(seed_, 0x2001ULL, rep_seq_id) < cfg_.bg_loss;
        }
        return false;
    }

    double jitter_repair_ms(uint64_t rep_seq_id) const noexcept {
        return stateless_unit(seed_, 0x2002ULL, rep_seq_id) * cfg_.max_jitter_ms;
    }

    bool drop_feedback(uint64_t fb_id, double fb_tx_ms) const noexcept {
        if (in_rev_bad(fb_tx_ms)) return true;
        if (cfg_.outage_dur_ms > 0.0) {
            return stateless_unit(seed_, 0x3001ULL, fb_id) < cfg_.bg_loss;
        }
        return false;
    }

    bool drop_retransmit(uint32_t src_seq, double retx_tx_ms) const noexcept {
        if (in_fwd_bad(retx_tx_ms)) return true;
        if (cfg_.outage_dur_ms > 0.0) {
            return stateless_unit(seed_, 0x4001ULL, src_seq) < cfg_.bg_loss;
        }
        return false;
    }

    double jitter_retransmit_ms(uint32_t src_seq) const noexcept {
        return stateless_unit(seed_, 0x4002ULL, src_seq) * cfg_.max_jitter_ms;
    }

private:
    size_t tick_of(double t_ms) const noexcept {
        if (t_ms <= 0.0) return 0u;
        const size_t ti = static_cast<size_t>(t_ms / kTickMs);
        return std::min(ti, fwd_bad_tick_.size() - 1u);
    }
    bool in_fwd_bad(double t_ms) const noexcept { return fwd_bad_tick_[tick_of(t_ms)] != 0u; }
    bool in_rev_bad(double t_ms) const noexcept { return rev_bad_tick_[tick_of(t_ms)] != 0u; }

    ChannelConfig cfg_;
    uint64_t seed_ = 0u;
    double phase_ms_ = 0.0;
    std::vector<uint8_t> fwd_bad_tick_;
    std::vector<uint8_t> rev_bad_tick_;
};

// Receiver-arrival-driven chronological NACK gap detector (`P0-4` / `E5`):
//   Processes ONLY observed receiver arrival timestamps (`obs_arr_ms[s] < 1e11` for received packets,
//   `>= 1e11` for unreceived) in strict chronological receiver-clock order (`0` `sys_dropped` oracle
//   and `0` `pkt_tx_ms` oracle!). Packet `u` is detected missing ONLY after a higher-numbered packet
//   `s > u` actually arrives at the receiver at `t_witness` AND `u` remains absent past
//   `t_detect = t_witness + reorder_holdoff_ms` (`obs_arr_ms[u] > t_detect`). Because `s > u` has
//   `pkt_tx_ms[s] >= pkt_tx_ms[u]` and forward delay `>= 0`, `t_detect > pkt_tx_ms[u]` is guaranteed!
inline std::vector<double> compute_causal_gap_detect_ms(
    const std::vector<double>& obs_arr_ms,
    double reorder_holdoff_ms = 1.0) {
    const size_t n = obs_arr_ms.size();
    struct RxArrival {
        double arr_ms;
        size_t seq;
    };
    std::vector<RxArrival> arrivals;
    arrivals.reserve(n);
    for (size_t s = 0u; s < n; ++s) {
        if (obs_arr_ms[s] < 1e11) {
            arrivals.push_back({obs_arr_ms[s], s});
        }
    }
    std::stable_sort(arrivals.begin(), arrivals.end(), [](const RxArrival& a, const RxArrival& b) {
        return a.arr_ms < b.arr_ms;
    });

    std::vector<uint8_t> seen_at_witness(n, 0u);
    std::vector<double> witness_ms(n, 1e12);
    size_t next_unwitnessed = 0u;
    for (const auto& ev : arrivals) {
        seen_at_witness[ev.seq] = 1u;
        while (next_unwitnessed < ev.seq) {
            if (seen_at_witness[next_unwitnessed] == 0u && witness_ms[next_unwitnessed] >= 1e11) {
                witness_ms[next_unwitnessed] = ev.arr_ms;
            }
            ++next_unwitnessed;
        }
        if (ev.seq >= next_unwitnessed) {
            next_unwitnessed = ev.seq + 1u;
        }
    }

    std::vector<double> nack_tx_ms(n, 1e12);
    for (size_t u = 0u; u < n; ++u) {
        if (witness_ms[u] < 1e11) {
            const double t_detect = witness_ms[u] + reorder_holdoff_ms;
            // At receiver clock `t_detect`, receiver checks ONLY whether `u` has arrived by `t_detect`!
            if (obs_arr_ms[u] > t_detect) {
                nack_tx_ms[u] = t_detect;
            }
        }
    }
    return nack_tx_ms;
}

}  // namespace serval_uep_eval
