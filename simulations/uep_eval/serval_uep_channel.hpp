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
#include <cstdlib>
#include <string>
#include <utility>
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

// Strict integer permille chronological causal wire budget (`R4-H01`, `R43-P1-4`):
//   At fec_overhead_ratio = 0.250, overhead_num = 1250, overhead_den = 1000 (exact 5/4 => 4*W(t) <= 5*M(t)!).
//   Maintains a sorted chronological ledger `events_` of every mandatory source/media release (`is_extra = 0`)
//   and every optional repair / duplicate / RTCP NACK / retransmission / RTCP PLI transmission (`is_extra = 1`).
//   Optional transmissions at timestamp `t_ms` succeed ONLY when cumulative wire bytes satisfy
//   `(W(tau) + reserve_b) * overhead_den <= M(tau) * overhead_num` at `tau = t_ms` AND at every already-recorded
//   event timestamp `tau >= t_ms`, preventing future media releases from ever financing earlier feedback or repairs!
struct CausalWireBudget {
    struct LedgerEvent {
        double t_ms = 0.0;
        uint8_t is_extra = 0u;  // 0 = mandatory source+media release; 1 = optional extra wire spend
        uint64_t media_b = 0u;
        uint64_t wire_b = 0u;
        uint64_t cum_media = 0u;
        uint64_t cum_wire = 0u;
    };

    uint64_t overhead_num = 1250u;
    uint64_t overhead_den = 1000u;
    uint64_t released_media_bytes = 0u;
    uint64_t spent_wire_bytes = 0u;
    uint64_t extra_spent_bytes = 0u;
    bool has_last_event_ = false;
    double last_event_t_ms_ = -1e18;
    uint8_t last_event_is_extra_ = 0u;
    uint64_t backdated_events = 0u;
    std::vector<LedgerEvent> events_;

    void init(double fec_overhead_ratio) noexcept {
        overhead_num = static_cast<uint64_t>(std::llround((1.0 + fec_overhead_ratio) * 1000.0));
        overhead_den = 1000u;
        released_media_bytes = 0u;
        spent_wire_bytes = 0u;
        extra_spent_bytes = 0u;
        has_last_event_ = false;
        last_event_t_ms_ = -1e18;
        last_event_is_extra_ = 0u;
        backdated_events = 0u;
        events_.clear();
        events_.reserve(2048u);
    }

    double last_event_time_ms() const noexcept {
        return has_last_event_ ? last_event_t_ms_ : 0.0;
    }

    static bool event_less(double a_t, uint8_t a_ex, const LedgerEvent& b) noexcept {
        if (a_t != b.t_ms) return a_t < b.t_ms;
        return a_ex < b.is_extra;
    }

    size_t find_insert_pos(double t_ms, uint8_t is_extra) const noexcept {
        if (events_.empty() || !event_less(t_ms, is_extra, events_.back())) {
            return events_.size();
        }
        size_t lo = 0u;
        size_t hi = events_.size();
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1u);
            if (event_less(t_ms, is_extra, events_[mid])) {
                hi = mid;
            } else {
                lo = mid + 1u;
            }
        }
        return lo;
    }

    void insert_event(double t_ms, uint8_t is_extra, uint64_t media_b, uint64_t wire_b) {
        const size_t pos = find_insert_pos(t_ms, is_extra);
        const uint64_t prev_m = (pos > 0u) ? events_[pos - 1u].cum_media : 0u;
        const uint64_t prev_w = (pos > 0u) ? events_[pos - 1u].cum_wire : 0u;
        const LedgerEvent ev{t_ms, is_extra, media_b, wire_b, prev_m + media_b, prev_w + wire_b};
        if (pos == events_.size()) {
            events_.push_back(ev);
        } else {
            events_.insert(events_.begin() + static_cast<std::ptrdiff_t>(pos), ev);
            for (size_t j = pos + 1u; j < events_.size(); ++j) {
                events_[j].cum_media += media_b;
                events_[j].cum_wire += wire_b;
            }
        }
    }

    void release_source_at(double t_ms, uint64_t media_bytes, uint64_t src_wire_bytes) {
        if (has_last_event_ && (t_ms + 1e-9 < last_event_t_ms_)) {
            backdated_events += 1u;
            std::abort();
        }
        if (has_last_event_ && t_ms < last_event_t_ms_) {
            t_ms = last_event_t_ms_;
        }
        if (!events_.empty() && event_less(t_ms, 0u, events_.back())) {
            backdated_events += 1u;
            std::abort();
        }
        has_last_event_ = true;
        last_event_t_ms_ = t_ms;
        last_event_is_extra_ = 0u;
        released_media_bytes += media_bytes;
        spent_wire_bytes += src_wire_bytes;
        insert_event(t_ms, 0u, media_bytes, src_wire_bytes);
    }

    uint64_t max_allowed_wire() const noexcept {
        return (released_media_bytes * overhead_num) / overhead_den;
    }

    uint64_t available_extra_at(double t_ms) const noexcept {
        const size_t pos = find_insert_pos(t_ms, 1u);
        const uint64_t base_m = (pos > 0u) ? events_[pos - 1u].cum_media : 0u;
        const uint64_t base_w = (pos > 0u) ? events_[pos - 1u].cum_wire : 0u;
        const uint64_t base_lim = (base_m * overhead_num) / overhead_den;
        if (base_lim <= base_w) return 0u;
        uint64_t min_avail = base_lim - base_w;
        for (size_t j = pos; j < events_.size(); ++j) {
            const uint64_t lim_j = (events_[j].cum_media * overhead_num) / overhead_den;
            if (lim_j <= events_[j].cum_wire) return 0u;
            const uint64_t av_j = lim_j - events_[j].cum_wire;
            if (av_j < min_avail) min_avail = av_j;
        }
        return min_avail;
    }

    uint64_t available_extra() const noexcept {
        const uint64_t lim = max_allowed_wire();
        return (lim > spent_wire_bytes) ? (lim - spent_wire_bytes) : 0u;
    }

    bool can_spend_extra_at(double t_ms, uint64_t extra_bytes, uint64_t reserve_bytes = 0u) const noexcept {
        const size_t pos = find_insert_pos(t_ms, 1u);
        const uint64_t base_m = (pos > 0u) ? events_[pos - 1u].cum_media : 0u;
        const uint64_t base_w = (pos > 0u) ? events_[pos - 1u].cum_wire : 0u;
        if ((base_w + extra_bytes + reserve_bytes) * overhead_den > base_m * overhead_num) {
            return false;
        }
        for (size_t j = pos; j < events_.size(); ++j) {
            if ((events_[j].cum_wire + extra_bytes + reserve_bytes) * overhead_den >
                events_[j].cum_media * overhead_num) {
                return false;
            }
        }
        return true;
    }

    bool try_spend_extra_at(double t_ms, uint64_t extra_bytes, uint64_t reserve_bytes = 0u) {
        if (has_last_event_ && (t_ms + 1e-9 < last_event_t_ms_)) {
            backdated_events += 1u;
            std::abort();
        }
        if (has_last_event_ && t_ms < last_event_t_ms_) {
            t_ms = last_event_t_ms_;
        }
        if (!events_.empty() && event_less(t_ms, 1u, events_.back())) {
            backdated_events += 1u;
            std::abort();
        }
        if (!can_spend_extra_at(t_ms, extra_bytes, reserve_bytes)) {
            return false;
        }
        has_last_event_ = true;
        last_event_t_ms_ = t_ms;
        last_event_is_extra_ = 1u;
        spent_wire_bytes += extra_bytes;
        extra_spent_bytes += extra_bytes;
        insert_event(t_ms, 1u, 0u, extra_bytes);
        return true;
    }

    uint64_t compute_max_chronological_extra_excess_bytes() const noexcept {
        uint64_t max_excess = 0u;
        bool seen_extra = false;
        for (const auto& ev : events_) {
            if (ev.is_extra != 0u) seen_extra = true;
            if (!seen_extra) continue;
            const uint64_t lim = (ev.cum_media * overhead_num) / overhead_den;
            if (ev.cum_wire > lim) {
                const uint64_t ex = ev.cum_wire - lim;
                if (ex > max_excess) max_excess = ex;
            }
        }
        return max_excess;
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

// Two-stage chronological causal NACK scheduler (`R43-P1-4`):
//   1. Receiver RTCP NACK feedback (`rtcp_cost_b`) is debited and reverse-channel-tested at its actual
//      receiver transmission timestamp `nack_tx_ms` (`gap_detect_ms[s]`), NEVER deferred to `sender_rx_ms`!
//   2. Surviving NACKs arrive at the sender at `sender_rx_ms = nack_tx_ms + 0.5 * rtt_ms`, where sender-side
//      tier/deadline filtering and forward retransmission debiting (`retx_cost_b`) occur chronologically.
class CausalNackScheduler {
public:
    struct SchedItem {
        double t_ms = 0.0;
        uint32_t seq = 0u;
    };

    CausalNackScheduler(
        bool enabled,
        const std::vector<double>& pkt_tx_ms,
        const std::vector<uint8_t>& pkt_tier,
        const std::vector<double>& pkt_deadline_ms,
        const std::vector<double>& gap_detect_ms,
        double rtt_ms,
        uint64_t rtcp_cost_b,
        uint8_t max_nack_tier)
        : enabled_(enabled),
          pkt_tier_(pkt_tier),
          pkt_deadline_ms_(pkt_deadline_ms),
          rtt_ms_(rtt_ms),
          rtcp_cost_b_(rtcp_cost_b),
          max_nack_tier_(max_nack_tier) {
        if (!enabled_) return;
        const size_t n = gap_detect_ms.size();
        pending_tx_.reserve(n / 4u + 8u);
        pending_rx_.reserve(n / 4u + 8u);
        for (uint32_t s = 0u; s < static_cast<uint32_t>(n); ++s) {
            const double t_tx = gap_detect_ms[s];
            if (t_tx >= 1e11) continue;
            if (t_tx <= pkt_tx_ms[s] || (t_tx + 0.5 * rtt_ms_) <= pkt_tx_ms[s]) {
                std::abort();
            }
            pending_tx_.push_back({t_tx, s});
        }
        std::stable_sort(pending_tx_.begin(), pending_tx_.end(), [](const SchedItem& a, const SchedItem& b) {
            if (a.t_ms != b.t_ms) return a.t_ms < b.t_ms;
            return a.seq < b.seq;
        });
    }

    double peek_next_time_ms() const noexcept {
        if (!enabled_) return 1e18;
        double best = 1e18;
        if (tx_head_ < pending_tx_.size() && pending_tx_[tx_head_].t_ms < best) {
            best = pending_tx_[tx_head_].t_ms;
        }
        if (rx_head_ < pending_rx_.size() && pending_rx_[rx_head_].t_ms < best) {
            best = pending_rx_[rx_head_].t_ms;
        }
        return best;
    }

    template <typename GuardFn, typename CostFn, typename OnRetxFn>
    void step_one(
        CausalWireBudget& budget,
        const CrnTimeChannel& ch,
        GuardFn&& guard_at_fn,
        uint64_t& nack_sent_count,
        uint64_t& retx_sent_count,
        uint64_t& retx_wire_bytes,
        CostFn&& get_retx_cost,
        OnRetxFn&& on_retx) {
        if (!enabled_) return;
        const bool has_tx = (tx_head_ < pending_tx_.size());
        const bool has_rx = (rx_head_ < pending_rx_.size());
        if (!has_tx && !has_rx) return;

        if (has_tx && (!has_rx || pending_tx_[tx_head_].t_ms <= pending_rx_[rx_head_].t_ms)) {
            const SchedItem item = pending_tx_[tx_head_++];
            const double eff_t = std::max(item.t_ms, budget.last_event_time_ms());
            if (!budget.try_spend_extra_at(item.t_ms, rtcp_cost_b_, guard_at_fn(eff_t))) {
                return;
            }
            nack_sent_count += 1u;
            if (ch.drop_feedback(item.seq, eff_t)) {
                return;
            }
            pending_rx_.push_back({item.t_ms + 0.5 * rtt_ms_, item.seq});
        } else {
            const SchedItem item = pending_rx_[rx_head_++];
            const double eff_t = std::max(item.t_ms, budget.last_event_time_ms());
            if (pkt_tier_[item.seq] > max_nack_tier_ ||
                (eff_t + 0.5 * rtt_ms_ + 2.0) > pkt_deadline_ms_[item.seq]) {
                return;
            }
            const uint64_t retx_cost = static_cast<uint64_t>(get_retx_cost(item.seq));
            if (retx_cost == 0u) {
                std::abort();
            }
            if (!budget.try_spend_extra_at(item.t_ms, retx_cost, guard_at_fn(eff_t))) {
                return;
            }
            retx_sent_count += 1u;
            retx_wire_bytes += retx_cost;
            on_retx(item.seq, eff_t);
        }
    }

    template <typename CostFn, typename OnRetxFn>
    void advance_up_to(
        double now_ms,
        CausalWireBudget& budget,
        const CrnTimeChannel& ch,
        uint64_t reserve_b,
        uint64_t& nack_sent_count,
        uint64_t& retx_sent_count,
        uint64_t& retx_wire_bytes,
        CostFn&& get_retx_cost,
        OnRetxFn&& on_retx) {
        if (!enabled_) return;
        while (peek_next_time_ms() <= now_ms) {
            step_one(
                budget, ch, [&](double) noexcept { return reserve_b; },
                nack_sent_count, retx_sent_count, retx_wire_bytes,
                get_retx_cost, on_retx);
        }
    }

private:
    bool enabled_ = false;
    const std::vector<uint8_t>& pkt_tier_;
    const std::vector<double>& pkt_deadline_ms_;
    double rtt_ms_ = 60.0;
    uint64_t rtcp_cost_b_ = 16u;
    uint8_t max_nack_tier_ = 0u;
    std::vector<SchedItem> pending_tx_;
    std::vector<SchedItem> pending_rx_;
    size_t tx_head_ = 0u;
    size_t rx_head_ = 0u;
};

}  // namespace serval_uep_eval
