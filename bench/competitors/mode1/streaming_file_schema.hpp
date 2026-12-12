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
//   1) kind="setup"              -> encoder setup latency (us) & throughput (GB/s) per file size
//   2) kind="emit_symbol"        -> sequential per-symbol repair emission (us/symbol, Mpps, GB/s)
//   3) kind="emit_symbol_random" -> isolated scattered random-ID repair emission (B7)
//   4) kind="recovery"           -> decode recovery speed across real-world loss patterns
struct StreamingFileRow {
    std::string codec;
    std::string variant;
    std::string isa;
    std::string kind;          // setup | emit_symbol | emit_symbol_random | recovery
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
    uint32_t effective_S = 0;  // actual symbol size encoded (e.g. 65528 for RaptorQ at nominal S=65536)
    std::string notes;

    static const char* header() {
        return "codec,variant,isa,kind,K,S,file_bytes,scenario,start_id,status,"
               "latency_p50_us,latency_p99_us,us_per_symbol,mpps,gbps,"
               "overhead_pkts,samples,verified,effective_S,notes";
    }

    std::string to_csv() const {
        const uint32_t eff_s = (effective_S > 0u) ? effective_S : S;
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
            << eff_s << ','
            << csv_escape(notes);
        return oss.str();
    }
};

// Note: generate_mode1_burst_trace() and generate_mode1_late_join_trace() are
// defined in common_traces.hpp so serval, wirehair, and raptorq share a single
// deterministic implementation (B7).

} // namespace serval_bench
