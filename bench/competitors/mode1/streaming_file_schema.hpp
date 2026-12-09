#pragma once

#include "common_traces.hpp"
#include "csv_schema.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace serval_bench {

// Canonical CSV row for "File-Over-Time Streaming Delivery" competitor baselines:
//   1) kind="setup"       -> encoder setup latency (us) & throughput (GB/s) per file size
//   2) kind="emit_symbol" -> pure per-symbol repair emission (us/symbol, Mpps, GB/s)
//   3) kind="recovery"    -> decode recovery speed across real-world loss patterns
struct StreamingFileRow {
    std::string codec;
    std::string variant;
    std::string isa;
    std::string kind;          // setup | emit_symbol | recovery
    uint32_t K = 0;
    uint32_t S = 0;
    uint64_t file_bytes = 0;
    std::string scenario;      // cold_setup | reuse_setup | plan_gen | with_plan |
                               // tier1 | tier2 | tier3 | horizon_1b |
                               // random_1pct | random_5pct | burst_20pct | random_50pct |
                               // random_99pct | late_join_1m | late_join_1b
    uint32_t start_id = 0;
    std::string status = "ok"; // ok | unsupported_K | unsupported_horizon | error
    double latency_p50_us = 0.0;
    double latency_p99_us = 0.0;
    double us_per_symbol = 0.0;
    double mpps = 0.0;
    double gbps = 0.0;
    uint32_t overhead_pkts = 0;
    size_t samples = 0;
    int verified = 0;
    std::string notes;

    static const char* header() {
        return "codec,variant,isa,kind,K,S,file_bytes,scenario,start_id,status,"
               "latency_p50_us,latency_p99_us,us_per_symbol,mpps,gbps,"
               "overhead_pkts,samples,verified,notes";
    }

    std::string to_csv() const {
        std::ostringstream oss;
        oss << csv_escape(codec) << ','
            << csv_escape(variant) << ','
            << csv_escape(isa) << ','
            << csv_escape(kind) << ','
            << K << ','
            << S << ','
            << file_bytes << ','
            << csv_escape(scenario) << ','
            << start_id << ','
            << csv_escape(status) << ','
            << fmt_dbl(latency_p50_us, 3) << ','
            << fmt_dbl(latency_p99_us, 3) << ','
            << fmt_dbl(us_per_symbol, 4) << ','
            << fmt_dbl(mpps, 4) << ','
            << fmt_dbl(gbps, 4) << ','
            << overhead_pkts << ','
            << samples << ','
            << verified << ','
            << csv_escape(notes);
        return oss.str();
    }
};

// Deterministic 20% contiguous systematic burst loss trace:
// drops [K/4 .. K/4 + burst_len) systematic packets, keeps remaining systematic packets,
// and appends repairs starting at `K` up to `K + extra_packets`.
inline Mode1Trace generate_mode1_burst_trace(uint32_t K, double burst_frac, uint32_t extra_packets) {
    Mode1Trace tr;
    tr.K = K;
    tr.loss_rate = burst_frac;
    tr.horizon_start_id = 0;
    const uint32_t burst_len = std::max<uint32_t>(
        1u, std::min<uint32_t>(K, static_cast<uint32_t>(std::ceil(static_cast<double>(K) * burst_frac))));
    const uint32_t burst_start = (K > burst_len) ? std::min<uint32_t>(K / 4u, K - burst_len) : 0u;
    const uint32_t burst_end = burst_start + burst_len;

    const uint32_t target = K + extra_packets;
    tr.received_ids.reserve(target);
    for (uint32_t i = 0; i < K; ++i) {
        if (i < burst_start || i >= burst_end) {
            tr.received_ids.push_back(i);
            ++tr.systematic_received;
        }
    }
    tr.systematic_erased = K - tr.systematic_received;
    uint32_t next_id = K;
    while (tr.received_ids.size() < target) {
        tr.received_ids.push_back(next_id++);
    }
    return tr;
}

// Deterministic 100% late-join trace: zero systematic packets, contiguous repairs starting at start_id.
inline Mode1Trace generate_mode1_late_join_trace(uint32_t K, uint32_t start_id, uint32_t extra_packets) {
    Mode1Trace tr;
    tr.K = K;
    tr.loss_rate = 1.0;
    tr.horizon_start_id = start_id;
    tr.systematic_received = 0;
    tr.systematic_erased = K;
    const uint32_t target = K + extra_packets;
    tr.received_ids.reserve(target);
    uint32_t base = std::max<uint32_t>(start_id, K);
    for (uint32_t i = 0; i < target; ++i) {
        tr.received_ids.push_back(base + i);
    }
    return tr;
}

} // namespace serval_bench
